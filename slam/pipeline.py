"""
SlamPipeline: Homework 2 stages on top of the Homework 1 VIO output.

    vio        HW1 VIOPipeline (ORB/Hamming stereo VO + error-state EKF) -> results/vio/
    keyframes  KeyframeManager on the Fusion (EKF) poses                  -> results/keyframes/
    depth      Depth Anything V2 + stereo calibration + back-projection    -> results/depth/, cache/
    loops      LoopClosureDetector (retrieval + PnP verification)          -> results/loops/
    graph      PoseGraph (all frames) + PoseGraphOptimizer (LM, Huber)     -> results/graph/
    maps       DenseMapper with VIO poses and with optimised poses         -> results/maps/

Ground truth is NOT used in any of these stages (only by slam/evaluation.py and the viewer's
display). Each stage reads the previous stage's files, so stages can be re-run separately.
"""
from __future__ import annotations

import json
import os
import pickle
import time
from typing import List

import numpy as np

from vio.config import vo_config
from vio.dataset_reader import DatasetReader
from vio.frame_state import load_frame_history_csv, save_trajectory_csv
from vio.stereo_vo import StereoVisualOdometry

from .config import depth_config, graph_config, keyframe_config, loop_config, map_config
from .dense_mapper import DenseMapper, backproject
from .keyframes import KeyframeManager
from .loop_closure import LoopClosureDetector
from .pose_graph import LOOP, PoseGraph, PoseGraphOptimizer, sqrt_info_from_sigmas
from .se3 import pose_distance, se3_inv, se3_log


def _json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def save_poses_csv(path, t_ns, t_s, T, extra=None):
    """timestamp_ns, t, x, y, z, qw, qx, qy, qz  (same layout as the HW1 trajectory CSVs)."""
    from scipy.spatial.transform import Rotation
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    q = Rotation.from_matrix(T[:, :3, :3]).as_quat()
    hdr = "timestamp_ns,t,x,y,z,qw,qx,qy,qz" + ("," + ",".join(extra[0]) if extra else "")
    with open(path, "w") as f:
        f.write(hdr + "\n")
        for k in range(len(T)):
            row = [str(int(t_ns[k])), f"{t_s[k]:.6f}", *[f"{x:.9f}" for x in T[k, :3, 3]],
                   *[f"{x:.9f}" for x in (q[k, 3], q[k, 0], q[k, 1], q[k, 2])]]
            if extra:
                row += [f"{v:.6g}" if isinstance(v, (float, np.floating)) else str(v) for v in extra[1][k]]
            f.write(",".join(row) + "\n")


def load_poses_csv(path):
    from scipy.spatial.transform import Rotation
    d = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding=None)
    t_ns = np.array([int(x) for x in d["timestamp_ns"]], np.int64)
    T = np.tile(np.eye(4), (len(d), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(np.column_stack([d["qx"], d["qy"], d["qz"], d["qw"]])).as_matrix()
    T[:, :3, 3] = np.column_stack([d["x"], d["y"], d["z"]])
    return t_ns, np.asarray(d["t"], float), T


class SlamPipeline:
    def __init__(self, ds: DatasetReader, cfg: dict, out: str = "results", cache: str = "cache", log=print):
        self.ds, self.cfg, self.out, self.cache, self.log = ds, cfg, out, cache, log
        self.T_BC = ds.rect.T_B_C0rect                       # rectified cam0 -> body
        self.K = ds.rect.K_rect
        self.f, self.B = float(self.K[0, 0]), float(ds.rect.baseline)
        self.p = {k: os.path.join(out, k) for k in ("vio", "keyframes", "depth", "loops", "graph", "maps")}

    # ------------------------------------------------------------------ inputs
    def vio_frames(self):
        return load_frame_history_csv(os.path.join(self.p["vio"], "frame_history.csv"))

    def keyframes(self):
        return KeyframeManager.load_csv(os.path.join(self.p["keyframes"], "keyframes.csv"))

    # ------------------------------------------------------------------ 1. keyframes
    def stage_keyframes(self):
        frames = self.vio_frames()
        km = KeyframeManager(keyframe_config(self.cfg))
        kfs = km.select(frames)
        KeyframeManager.save_csv(kfs, os.path.join(self.p["keyframes"], "keyframes.csv"))
        st = KeyframeManager.stats(kfs)
        st["criterion"] = vars(km.cfg)
        _json(os.path.join(self.p["keyframes"], "keyframe_stats.json"), st)
        # VIO trajectory (all frames) in the HW2 format, for completeness
        T = np.array([f.pose_fusion for f in frames])
        save_poses_csv(os.path.join(self.p["graph"], "trajectory_vio.csv"),
                       [f.timestamp_ns for f in frames], [f.t for f in frames], T)
        self.log(f"keyframes: {st['num_keyframes']} selected ({st['reasons']}), "
                 f"mean interval {st['mean_interval_s']:.2f} s")
        return kfs

    # ------------------------------------------------------------------ 2. depth
    def stage_depth(self):
        from .depth import DepthEstimator, StereoDepthCalibrator
        dcfg = depth_config(self.cfg)
        kfs = self.keyframes()
        est = DepthEstimator(dcfg)
        cal = StereoDepthCalibrator(self.f, self.B, dcfg)
        vo = StereoVisualOdometry(self.ds.rect, np.eye(4), vo_config(self.cfg))
        os.makedirs(os.path.join(self.cache, "depth"), exist_ok=True)
        feats, clouds, gdesc, rows = [], [], [], []
        tic = time.time()
        t_net = 0.0
        for kf in kfs:
            L, R = self.ds.load_stereo_pair(kf.frame_id)
            ft = LoopClosureDetector.features_from_vo(vo, L, R, kf.kf_id)
            feats.append(ft)
            t0 = time.time()
            r, g = est.predict(L)
            t_net += time.time() - t0
            gdesc.append(g)
            np.save(os.path.join(self.cache, "depth", f"r_{kf.kf_id:04d}.npy"), r.astype(np.float16))
            c = cal.fit(r, ft.pix3d, ft.pts3d[:, 2])
            row = {"kf_id": kf.kf_id, "frame_id": kf.frame_id, "timestamp_ns": kf.timestamp_ns,
                   **{k: v for k, v in vars(c).items()}}
            if c.ok:
                D, valid = cal.metric_depth(r, c)
                kc = backproject(D, valid, L, self.K, dcfg.pixel_stride, kf.kf_id)
                clouds.append(kc)
                row["valid_pixel_fraction"] = float(valid.mean())
                row["cloud_points"] = len(kc.points_c)
            rows.append(row)
            if kf.kf_id % 25 == 0:
                self.log(f"  depth kf {kf.kf_id:3d}/{len(kfs)}  stereo pts {c.n_points:4d}  inl {c.n_inliers:4d} "
                         f"rmse {c.rmse_px:.2f}px  cv-rel-err {100 * c.cv_rel_err:.1f}%  z_lim {c.z_limit:.1f} m  "
                         f"{c.message}")
        with open(os.path.join(self.cache, "kf_features.pkl"), "wb") as f:
            pickle.dump(feats, f)
        np.save(os.path.join(self.cache, "global_desc.npy"), np.array(gdesc))
        DenseMapper.save_clouds(clouds, os.path.join(self.cache, "kf_clouds.npz"))
        import csv
        os.makedirs(self.p["depth"], exist_ok=True)
        keys = list(rows[0].keys()) + ["valid_pixel_fraction", "cloud_points"]
        keys = list(dict.fromkeys(keys))
        with open(os.path.join(self.p["depth"], "calibration.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r_ in rows:
                w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r_.items()})
        ok = [r_ for r_ in rows if r_["ok"]]
        summ = {"model": dcfg.model, "device": est.device, "keyframes": len(kfs), "calibrated": len(ok),
                "net_ms_per_image": 1000 * t_net / len(kfs), "stage_time_s": time.time() - tic,
                "median_stereo_points": float(np.median([r_["n_points"] for r_ in rows])),
                "median_inlier_ratio": float(np.median([r_["n_inliers"] / max(1, r_["n_points"]) for r_ in ok])),
                "median_rmse_px": float(np.median([r_["rmse_px"] for r_ in ok])),
                "median_sigma_d_px": float(np.median([r_["sigma_d_px"] for r_ in ok])),
                "median_cv_rel_depth_err": float(np.median([r_["cv_rel_err"] for r_ in ok])),
                "median_z_limit_m": float(np.median([r_["z_limit"] for r_ in ok])),
                "median_valid_pixel_fraction": float(np.median([r_["valid_pixel_fraction"] for r_ in ok])),
                "total_cloud_points": int(sum(r_["cloud_points"] for r_ in ok)),
                "config": vars(dcfg)}
        _json(os.path.join(self.p["depth"], "depth_summary.json"), summ)
        self.log(f"depth: {len(ok)}/{len(kfs)} keyframes calibrated, median disparity RMSE "
                 f"{summ['median_rmse_px']:.2f} px, CV rel. depth error {100 * summ['median_cv_rel_depth_err']:.1f} %, "
                 f"{summ['net_ms_per_image']:.0f} ms/image on {est.device}")
        return summ

    def load_depth_cache(self):
        with open(os.path.join(self.cache, "kf_features.pkl"), "rb") as f:
            feats = pickle.load(f)
        gdesc = np.load(os.path.join(self.cache, "global_desc.npy"))
        clouds = DenseMapper.load_clouds(os.path.join(self.cache, "kf_clouds.npz"))
        return feats, gdesc, clouds

    # ------------------------------------------------------------------ 3. loops
    def stage_loops(self):
        lcfg = loop_config(self.cfg)
        kfs = self.keyframes()
        feats, gdesc, _ = self.load_depth_cache()
        det = LoopClosureDetector(self.K, self.T_BC, self.ds.cam0.resolution, lcfg)
        times = np.array([k.t for k in kfs])
        tic = time.time()
        cands, S = det.retrieve(feats, times, gdesc if lcfg.learned_top_k > 0 else None,
                                progress=lambda j, n, c: self.log(f"  retrieval kf {j}/{n}: {c} candidates"))
        t_ret = time.time() - tic
        cl = []
        for (i, j), cd in sorted(cands.items(), key=lambda x: (x[0][1], x[0][0])):
            Z_vio = se3_inv(kfs[i].T_WB) @ kfs[j].T_WB
            cl.append(det.verify(cd, feats[i], feats[j], Z_vio))
        # keep the best `max_loops_per_keyframe` accepted loops per current keyframe
        by_j = {}
        for cd in cl:
            if cd.accepted:
                by_j.setdefault(cd.kf_j, []).append(cd)
        for j, lst in by_j.items():
            lst.sort(key=lambda c: -c.n_inliers)
            for cd in lst[lcfg.max_loops_per_keyframe:]:
                cd.accepted, cd.reason = False, "redundant (more loops for this keyframe)"
        acc = LoopClosureDetector.save(cl, kfs, self.p["loops"])
        np.save(os.path.join(self.p["loops"], "orb_score_matrix.npy"), S)
        reasons = {}
        for cd in cl:
            key = cd.reason.split(" (")[0].split(" <")[0].split(" >")[0]
            key = "".join(ch for ch in key if not ch.isdigit()).replace(".", "").strip()
            reasons[key] = reasons.get(key, 0) + 1
        span = np.array([kfs[c.kf_j].t - kfs[c.kf_i].t for c in acc])
        summ = {"keyframes": len(kfs), "candidates": len(cl), "accepted": len(acc),
                "rejected": len(cl) - len(acc), "outcomes": reasons,
                "by_retrieval": {r: {"candidates": sum(c.retrieval == r for c in cl),
                                     "accepted": sum(c.retrieval == r for c in acc)}
                                 for r in ("orb", "learned", "orb+learned")},
                "accepted_stats": {
                    "median_inliers": float(np.median([c.n_inliers for c in acc])) if acc else 0,
                    "median_inlier_ratio": float(np.median([c.inlier_ratio for c in acc])) if acc else 0,
                    "median_rmse_px": float(np.median([c.rmse_px for c in acc])) if acc else 0,
                    "median_time_span_s": float(np.median(span)) if acc else 0,
                    "max_time_span_s": float(span.max()) if acc else 0,
                    "median_vio_discrepancy_m": float(np.median([c.drift_trans_m for c in acc])) if acc else 0,
                    "median_vio_discrepancy_deg": float(np.median([c.drift_rot_deg for c in acc])) if acc else 0,
                    "max_vio_discrepancy_m": float(np.max([c.drift_trans_m for c in acc])) if acc else 0,
                    "median_sigma_rot_deg": float(np.median([c.sigma_rot_deg for c in acc])) if acc else 0,
                    "median_sigma_trans_m": float(np.median([c.sigma_trans_m for c in acc])) if acc else 0},
                "drift_rate_estimate": self._drift_rate(acc, kfs),
                "time_s": {"retrieval": t_ret, "total": time.time() - tic},
                "config": vars(lcfg)}
        _json(os.path.join(self.p["loops"], "loop_summary.json"), summ)
        self.log(f"loops: {len(cl)} candidates -> {len(acc)} accepted; outcomes {reasons}")
        return summ

    @staticmethod
    def _drift_rate(acc, kfs):
        """GT-free consistency diagnostic: discrepancy between each loop measurement and the
        VIO relative pose, D = Log(Z_loop^-1 Z_vio), as a random walk in time:
        E|D_rot|^2 ~ 3 q_rot^2 dt,  E|D_trans|^2 ~ 3 q_trans^2 dt  (median estimator)."""
        if not acc:
            return {}
        qr, qt = [], []
        for c in acc:
            dt = kfs[c.kf_j].t - kfs[c.kf_i].t
            D = se3_log(se3_inv(c.Z) @ se3_inv(kfs[c.kf_i].T_WB) @ kfs[c.kf_j].T_WB)
            qr.append(np.sum(D[:3] ** 2) / (3 * dt))
            qt.append(np.sum(D[3:] ** 2) / (3 * dt))
        return {"q_rot_deg_per_sqrt_s": float(np.degrees(np.sqrt(np.median(qr)))),
                "q_trans_m_per_sqrt_s": float(np.sqrt(np.median(qt))), "n_loops": len(acc)}

    # ------------------------------------------------------------------ 4. graph
    def build_graph(self, T_vio, t_s, frame_of_kf, loops, gcfg, with_loops=True) -> PoseGraph:
        n = len(T_vio)
        g = PoseGraph(n)
        g.add_prior(0, T_vio[0], sqrt_info_from_sigmas(np.radians(gcfg.prior_sigma_rot_deg), gcfg.prior_sigma_trans_m))
        dt = np.diff(t_s)
        for k in range(n - 1):
            Z = se3_inv(T_vio[k]) @ T_vio[k + 1]                            # Z_k,k+1 from VIO
            sq = np.sqrt(max(dt[k], 1e-3))
            g.add_between(k, k + 1, Z, sqrt_info_from_sigmas(np.radians(gcfg.odo_sigma_rot_deg_per_sqrt_s) * sq,
                                                             gcfg.odo_sigma_trans_m_per_sqrt_s * sq))
        if with_loops:
            for lp in loops:
                g.add_between(frame_of_kf[lp["kf_i"]], frame_of_kf[lp["kf_j"]], lp["Z"],
                              sqrt_info_from_sigmas(np.radians(lp["sigma_rot_deg"]), lp["sigma_trans_m"]),
                              kind=LOOP, huber_k=gcfg.loop_huber_k, loop_id=int(lp["loop_id"]),
                              kf_i=lp["kf_i"], kf_j=lp["kf_j"])
        return g

    def stage_graph(self):
        gcfg = graph_config(self.cfg)
        frames = self.vio_frames()
        kfs = self.keyframes()
        T_vio = np.array([f.pose_fusion for f in frames])
        t_ns = np.array([f.timestamp_ns for f in frames], np.int64)
        t_s = np.array([f.t for f in frames])
        frame_of_kf = {k.kf_id: k.frame_id for k in kfs}
        loops = LoopClosureDetector.load_constraints(os.path.join(self.p["loops"], "loop_constraints.csv"))
        opt = PoseGraphOptimizer(gcfg.max_iterations, gcfg.lambda_init)
        rep = {"config": vars(gcfg)}

        # (a) sanity check: odometry + prior only -> must reproduce the VIO trajectory
        g0 = self.build_graph(T_vio, t_s, frame_of_kf, loops, gcfg, with_loops=False)
        r0 = opt.optimize(g0, T_vio)
        dp0, dr0 = pose_distance(T_vio, r0.poses)
        rep["sanity_no_loops"] = {"counts": g0.counts(), "initial_cost": r0.initial_cost,
                                  "final_cost": r0.final_cost, "iterations": r0.iterations,
                                  "max_pose_change_m": float(dp0.max()), "max_pose_change_deg": float(dr0.max()),
                                  "message": r0.message}
        self.log(f"graph sanity (no loops): cost {r0.initial_cost['total']:.3e} -> {r0.final_cost['total']:.3e}, "
                 f"max pose change {dp0.max():.2e} m / {dr0.max():.2e} deg")

        # (b) with loops, robust Huber; (c) switch off loops that remain inconsistent, re-optimise
        g1 = self.build_graph(T_vio, t_s, frame_of_kf, loops, gcfg, with_loops=True)
        r1 = opt.optimize(g1, T_vio)
        loop_idx = [k for k, f in enumerate(g1.factors) if f.kind == LOOP]
        bad = [k for k in loop_idx if r1.final_chi2[k] > gcfg.loop_reject_chi2]
        rep["pass1"] = {"counts": g1.counts(), "initial_cost": r1.initial_cost, "final_cost": r1.final_cost,
                        "iterations": r1.iterations, "time_s": r1.time_s, "rejected_loops": len(bad)}
        if bad:
            g2 = g1.copy_without(drop_ids=bad)
            r2 = opt.optimize(g2, T_vio)
            g_final, r_final = g2, r2
        else:
            g_final, r_final = g1, r1
        rejected_ids = [g1.factors[k].tag["loop_id"] for k in bad]
        self.log(f"graph pass 1: {g1.counts()}, cost {r1.initial_cost['total']:.4g} -> {r1.final_cost['total']:.4g} "
                 f"({r1.iterations} it), loops rejected by chi2: {len(bad)}")
        X = r_final.poses
        dp, dr = pose_distance(T_vio, X)
        loop_chi2 = [float(r_final.final_chi2[k]) for k, f in enumerate(g_final.factors) if f.kind == LOOP]
        # initial loop chi2 (VIO poses) on the final graph
        c_init = opt.cost(g_final, T_vio)
        loop_chi2_init = [float(c_init["_chi2"][k]) for k, f in enumerate(g_final.factors) if f.kind == LOOP]
        rep["final"] = {"counts": g_final.counts(), "initial_cost": r_final.initial_cost,
                        "final_cost": r_final.final_cost, "iterations": r_final.iterations,
                        "converged": r_final.converged, "message": r_final.message, "time_s": r_final.time_s,
                        "history": r_final.history,
                        "loops_verified": len(loops), "loops_used": g_final.counts()[LOOP],
                        "loops_rejected_by_optimizer": rejected_ids,
                        "loop_chi2_initial_median": float(np.median(loop_chi2_init)) if loop_chi2_init else 0,
                        "loop_chi2_final_median": float(np.median(loop_chi2)) if loop_chi2 else 0,
                        "loop_chi2_final_max": float(np.max(loop_chi2)) if loop_chi2 else 0,
                        "corrections": {"mean_m": float(dp.mean()), "max_m": float(dp.max()),
                                        "final_m": float(dp[-1]), "mean_deg": float(dr.mean()),
                                        "max_deg": float(dr.max()), "final_deg": float(dr[-1])}}
        _json(os.path.join(self.p["graph"], "optimization_report.json"), rep)
        save_poses_csv(os.path.join(self.p["graph"], "trajectory_optimized.csv"), t_ns, t_s, X)
        save_poses_csv(os.path.join(self.p["graph"], "trajectory_vio.csv"), t_ns, t_s, T_vio)
        with open(os.path.join(self.p["graph"], "pose_corrections.csv"), "w") as f:
            f.write("frame_id,timestamp_ns,t,correction_m,correction_deg,is_keyframe\n")
            kfset = set(frame_of_kf.values())
            for k in range(len(X)):
                f.write(f"{k},{t_ns[k]},{t_s[k]:.6f},{dp[k]:.6f},{dr[k]:.5f},{int(k in kfset)}\n")
        kf_frames = [k.frame_id for k in kfs]
        save_poses_csv(os.path.join(self.p["graph"], "keyframes_optimized.csv"), t_ns[kf_frames], t_s[kf_frames],
                       X[kf_frames], extra=(["kf_id", "frame_id"], [(k.kf_id, k.frame_id) for k in kfs]))
        with open(os.path.join(self.p["graph"], "loop_chi2.csv"), "w") as f:
            f.write("loop_id,kf_i,kf_j,chi2_initial,chi2_final\n")
            li = [f_ for f_ in g_final.factors if f_.kind == LOOP]
            for f_, a, b in zip(li, loop_chi2_init, loop_chi2):
                f.write(f"{f_.tag['loop_id']},{f_.tag['kf_i']},{f_.tag['kf_j']},{a:.4f},{b:.4f}\n")
        self.log(f"graph final: {g_final.counts()}, cost {r_final.initial_cost['total']:.4g} -> "
                 f"{r_final.final_cost['total']:.4g} in {r_final.iterations} it ({r_final.time_s:.1f} s); "
                 f"corrections mean {dp.mean():.3f} m, max {dp.max():.3f} m, max {dr.max():.2f} deg")
        return rep

    def optimized_poses(self):
        return load_poses_csv(os.path.join(self.p["graph"], "trajectory_optimized.csv"))

    # ------------------------------------------------------------------ 5. maps
    def stage_maps(self):
        mcfg = map_config(self.cfg)
        kfs = self.keyframes()
        _, _, clouds = self.load_depth_cache()
        _, _, X = self.optimized_poses()
        mapper = DenseMapper(self.T_BC, mcfg)
        poses_vio = {k.kf_id: k.T_WB for k in kfs}
        poses_opt = {k.kf_id: X[k.frame_id] for k in kfs}
        out = {}
        for name, poses in (("original", poses_vio), ("optimized", poses_opt)):
            pcd, st = mapper.build(clouds, poses)
            DenseMapper.save_ply(pcd, os.path.join(self.p["maps"], f"map_{name}.ply"))
            out[name] = st
            self.log(f"map {name}: {st}")
        out["config"] = vars(mcfg)
        _json(os.path.join(self.p["maps"], "map_stats.json"), out)
        return out

    def run(self, stages: List[str]):
        for s in stages:
            tic = time.time()
            self.log(f"=== stage {s} ===")
            getattr(self, f"stage_{s}")()
            self.log(f"=== stage {s} done in {time.time() - tic:.1f} s ===")
