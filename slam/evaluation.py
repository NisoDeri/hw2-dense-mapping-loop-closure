"""
Homework 2 evaluation (assignment section 4): VIO vs pose-graph-optimised trajectory against
ground truth, and comparison of the two dense maps.

Runs AFTER all estimation stages and never feeds anything back. Ground truth is used for:
  * one rigid SE(3) alignment per trajectory (Umeyama, NO scale) on the SAME timestamps;
  * the maps: the Leica reference scan (mav0/pointcloud0, same world frame as the GT) is
    compared with each map after applying that trajectory's own alignment.

Trajectory metrics (both trajectories, identical frames):
  ATE RMSE / mean / max / final error, running RMSE, orientation RMSE, coverage,
  RPE at 1 s and 10 s:
    * "body" RPE (standard, as in HW1):  E = (G_i^-1 G_j)^-1 (T_i^-1 T_j)
    * "world" RPE (offset-free diagnostic): relative displacement and relative rotation
      expressed in the world frame after the alignment,
          e_t = || R_a (p_j - p_i) - (g_j - g_i) ||,   e_R = angle( (G_j G_i^T)^T R_a T_j T_i^T R_a^T )
      It is insensitive to a constant rotation between our body frame and the GT body frame
      (we measured ~5 deg, see README), which inflates the body RPE of BOTH trajectories.
Map metrics:
  point counts (raw / voxel / outlier removal), occupied 5 cm voxels, alignment of revisited
  structures at every accepted loop (GT-free: distance between the two keyframes' clouds),
  accuracy w.r.t. the reference scan, identical-viewpoint renders and wall slices.
"""
from __future__ import annotations

import json
import os

import numpy as np

from vio.evaluation import align_se3, associate, load_ground_truth

from .keyframes import KeyframeManager
from .loop_closure import LoopClosureDetector
from .se3 import so3_log

COL = {"vio": "tab:green", "optimized": "tab:purple", "gt": "black", "loop": "tab:red"}
LAB = {"vio": "VIO (HW1 Fusion EKF, incremental)", "optimized": "Pose-graph optimised (offline)",
       "gt": "Ground Truth"}


def _ang(R):
    return np.degrees(np.linalg.norm(so3_log(R), axis=-1))


# ================================================================== trajectories
class TrajectoryEvaluator:
    def __init__(self, gt, rpe_deltas_s=(1.0, 10.0)):
        self.gt = gt
        self.deltas = list(rpe_deltas_s)

    def evaluate(self, name, t_ns, t_s, T):
        gt = self.gt
        idx = associate(np.asarray(t_ns, np.int64), gt)
        m = idx >= 0
        Te, ts, ig = np.asarray(T)[m], np.asarray(t_s)[m], idx[m]
        pe, pg = Te[:, :3, 3], gt.p[ig]
        Ra, ta = align_se3(pe, pg)
        pa = (Ra @ pe.T).T + ta
        exyz = pa - pg
        e = np.linalg.norm(exyz, axis=1)
        run = np.sqrt(np.cumsum(e ** 2) / np.arange(1, len(e) + 1))
        Re = np.einsum("ij,njk->nik", Ra, Te[:, :3, :3])
        Rg = gt.R[ig]
        rot = _ang(np.einsum("nji,njk->nik", Rg, Re))
        Tg = np.tile(np.eye(4), (len(ig), 1, 1)); Tg[:, :3, :3] = Rg; Tg[:, :3, 3] = pg
        rpe = {}
        for d in self.deltas:
            i0, j0 = [], []
            for i in range(len(ts)):
                j = int(np.searchsorted(ts, ts[i] + d))
                if j < len(ts) and abs(ts[j] - ts[i] - d) < 0.03:
                    i0.append(i); j0.append(j)
            i0, j0 = np.array(i0), np.array(j0)
            dE = np.linalg.inv(Te[i0]) @ Te[j0]
            dG = np.linalg.inv(Tg[i0]) @ Tg[j0]
            D = np.linalg.inv(dG) @ dE
            bt, br = np.linalg.norm(D[:, :3, 3], axis=1), _ang(D[:, :3, :3])
            wt = np.linalg.norm((pa[j0] - pa[i0]) - (pg[j0] - pg[i0]), axis=1)
            RwE = np.einsum("nij,nkj->nik", Re[j0], Re[i0])            # R_a R_j R_i^T R_a^T
            RwG = np.einsum("nij,nkj->nik", Rg[j0], Rg[i0])
            wr = _ang(np.einsum("nji,njk->nik", RwG, RwE))
            key = f"{d:g}s"
            rpe[key] = {"body_trans_rmse_m": float(np.sqrt(np.mean(bt ** 2))),
                        "body_rot_rmse_deg": float(np.sqrt(np.mean(br ** 2))),
                        "world_trans_rmse_m": float(np.sqrt(np.mean(wt ** 2))),
                        "world_rot_rmse_deg": float(np.sqrt(np.mean(wr ** 2))), "pairs": int(len(i0))}
        n_all = len(T)
        return {"name": name, "t": ts, "p_aligned": pa, "p_gt": pg, "err_xyz": exyz, "err": e,
                "running_rmse": run, "rot_err_deg": rot, "R_align": Ra, "t_align": ta,
                "metrics": {"frames": int(n_all), "frames_with_gt": int(m.sum()),
                            "coverage_frames": float(m.sum() / n_all),
                            "coverage_time": float((ts[-1] - ts[0]) / (np.asarray(t_s)[-1] - np.asarray(t_s)[0])),
                            "ATE_RMSE_m": float(run[-1]), "mean_err_m": float(e.mean()),
                            "median_err_m": float(np.median(e)), "max_err_m": float(e.max()),
                            "final_err_m": float(e[-1]),
                            "orientation_rmse_deg": float(np.sqrt(np.mean(rot ** 2))),
                            "orientation_mean_deg": float(rot.mean()), "RPE": rpe,
                            "path_length_m": float(np.sum(np.linalg.norm(np.diff(pe, axis=0), axis=1)))}}


# ========================================================================= maps
def _crop_box(P, lo, hi):
    return np.all((P >= lo) & (P <= hi), axis=1)


class MapEvaluator:
    def __init__(self, ds, T_BC, out_dir, cache_dir=None):
        self.ds, self.T_BC, self.out = ds, T_BC, out_dir
        self.cache = cache_dir

    def load_reference(self, lo, hi, voxel=0.02):
        import open3d as o3d
        path = os.path.join(self.ds.root, "pointcloud0", "data.ply")
        if not os.path.isfile(path):
            return None
        from .ply_io import read_ply
        P, _ = read_ply(path)
        P = P[_crop_box(P, lo, hi)]
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
        return np.asarray(pc.voxel_down_sample(voxel).points)

    @staticmethod
    def accuracy(P_map, P_ref, tree_ref=None):
        from scipy.spatial import cKDTree
        tree = tree_ref or cKDTree(P_ref)
        d, _ = tree.query(P_map, k=1, workers=-1)
        return {"median_m": float(np.median(d)), "mean_m": float(d.mean()),
                "rmse_trunc_0.3m": float(np.sqrt(np.mean(np.minimum(d, 0.3) ** 2))),
                "within_5cm": float(np.mean(d < 0.05)), "within_10cm": float(np.mean(d < 0.10)),
                "p90_m": float(np.percentile(d, 90))}, d

    @staticmethod
    def completeness(P_ref_seen, P_map, thr=0.10):
        from scipy.spatial import cKDTree
        d, _ = cKDTree(P_map).query(P_ref_seen, k=1, workers=-1)
        return float(np.mean(d < thr))

    def loop_overlap(self, clouds_by_kf, mapper, poses, loops, sub=3, cutoff=0.25):
        """Revisited structures: for every loop (i,j), distances from kf j's points to the
        nearest point of kf i's cloud (both in W with the given poses), on the overlap
        (< cutoff). GT-free map-consistency measure."""
        from scipy.spatial import cKDTree
        meds, fr3 = [], []
        for lp in loops:
            ci, cj = clouds_by_kf.get(lp["kf_i"]), clouds_by_kf.get(lp["kf_j"])
            if ci is None or cj is None:
                continue
            Pi = mapper.world_cloud(ci, poses[lp["kf_i"]])[::sub]
            Pj = mapper.world_cloud(cj, poses[lp["kf_j"]])[::sub]
            d, _ = cKDTree(Pi).query(Pj, k=1, workers=-1)
            d = d[d < cutoff]
            if len(d) < 200:
                continue
            meds.append(np.median(d)); fr3.append(np.mean(d < 0.03))
        return {"loops_evaluated": len(meds), "median_of_median_nn_m": float(np.median(meds)),
                "mean_of_median_nn_m": float(np.mean(meds)), "mean_fraction_within_3cm": float(np.mean(fr3))}, meds


# ===================================================================== plotting
def _plot_trajectories(res, kf_xy, loops, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = res["vio"]["p_gt"]
    lo, hi = g.min(0) - 0.4, g.max(0) + 0.4
    fig = plt.figure(figsize=(15, 6.5))
    a3 = fig.add_subplot(1, 2, 1, projection="3d")
    a2 = fig.add_subplot(1, 2, 2)
    a3.plot(*g.T, color="k", lw=1.2, label=LAB["gt"])
    a2.plot(g[:, 0], g[:, 1], color="k", lw=1.2, label=LAB["gt"])
    for k in ("vio", "optimized"):
        p = res[k]["p_aligned"]
        lab = f"{LAB[k]} (ATE {res[k]['metrics']['ATE_RMSE_m']:.3f} m)"
        a3.plot(*p.T, color=COL[k], lw=1.0, label=lab)
        a2.plot(p[:, 0], p[:, 1], color=COL[k], lw=1.0, label=lab)
    if kf_xy is not None:
        for (a, b) in loops:
            a2.plot([kf_xy[a][0], kf_xy[b][0]], [kf_xy[a][1], kf_xy[b][1]], color=COL["loop"], lw=0.5, alpha=0.6)
        a2.plot([], [], color=COL["loop"], lw=0.8, label=f"loop edges ({len(loops)}, optimised poses)")
    a3.set_xlim(lo[0], hi[0]); a3.set_ylim(lo[1], hi[1]); a3.set_zlim(lo[2] - 0.5, hi[2] + 0.5)
    a3.set_xlabel("x [m]"); a3.set_ylabel("y [m]"); a3.set_zlabel("z [m]")
    a3.set_title("3D trajectories vs Ground Truth (one SE(3) alignment each)")
    a2.set_aspect("equal"); a2.grid(alpha=.3); a2.set_xlabel("x [m]"); a2.set_ylabel("y [m]")
    a2.set_title("Top view (XY)"); a2.legend(loc="upper left", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "trajectories_3d_xy.png"), dpi=120); plt.close(fig)

    fig, ax = plt.subplots(3, 1, figsize=(12, 9.5), sharex=True)
    for k in ("vio", "optimized"):
        r = res[k]
        ax[0].plot(r["t"], r["err"], color=COL[k], lw=1.0, label=f"{LAB[k]}")
        ax[1].plot(r["t"], r["running_rmse"], color=COL[k], lw=1.4, label=f"{LAB[k]} (final {r['running_rmse'][-1]:.3f} m)")
        ax[2].plot(r["t"], r["rot_err_deg"], color=COL[k], lw=0.9, label=LAB[k])
    for a, t in zip(ax, ("position error after SE(3) alignment", "running RMSE", "orientation error")):
        a.grid(alpha=.3); a.legend(loc="upper left", fontsize=8); a.set_title(t)
    ax[0].set_ylabel("[m]"); ax[1].set_ylabel("[m]"); ax[2].set_ylabel("[deg]"); ax[2].set_xlabel("time [s]")
    fig.tight_layout(); fig.savefig(os.path.join(out, "position_error_vs_time.png"), dpi=120); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    labels = []
    for frame in ("body", "world"):
        for d in res["vio"]["metrics"]["RPE"]:
            labels.append((frame, d))
    x = np.arange(len(labels))
    for i, k in enumerate(("vio", "optimized")):
        R = res[k]["metrics"]["RPE"]
        ax[0].bar(x + (i - 0.5) * 0.38, [R[d][f"{f}_trans_rmse_m"] for f, d in labels], 0.38, color=COL[k], label=LAB[k])
        ax[1].bar(x + (i - 0.5) * 0.38, [R[d][f"{f}_rot_rmse_deg"] for f, d in labels], 0.38, color=COL[k], label=LAB[k])
    for a, t in zip(ax, ("translational RPE [m]", "rotational RPE [deg]")):
        a.set_xticks(x); a.set_xticklabels([f"{d}\n{f} frame" for f, d in labels]); a.set_title(t)
        a.grid(alpha=.3, axis="y"); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "rpe.png"), dpi=120); plt.close(fig)


def _plot_maps(maps, ref, out, gt_xy=None):
    """Identical viewpoints: top view, side view, horizontal wall slice."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(maps)
    allP = np.vstack([maps[n] for n in names])
    lo, hi = np.percentile(allP, 0.5, axis=0), np.percentile(allP, 99.5, axis=0)
    rng = np.random.default_rng(0)

    def sub(P, n=120000):
        return P[rng.choice(len(P), min(n, len(P)), replace=False)]

    views = [("top", (0, 1), "x [m]", "y [m]"), ("side", (0, 2), "x [m]", "z [m]")]
    for vname, (a, b), la, lb in views:
        fig, ax = plt.subplots(1, len(names), figsize=(7 * len(names), 6.5 if vname == "top" else 3.8))
        for axx, n in zip(np.atleast_1d(ax), names):
            P = sub(maps[n])
            axx.scatter(P[:, a], P[:, b], s=0.15, c=P[:, 2], cmap="viridis", vmin=lo[2], vmax=hi[2], linewidths=0)
            axx.set_xlim(lo[a], hi[a]); axx.set_ylim(lo[b], hi[b]); axx.set_aspect("equal")
            axx.set_xlabel(la); axx.set_ylabel(lb); axx.set_title(f"{n} map ({len(maps[n])} points)")
        fig.tight_layout(); fig.savefig(os.path.join(out, f"map_compare_{vname}.png"), dpi=130); plt.close(fig)


def run_evaluation(ds, cfg, out="results", cache=None, log=print):
    import matplotlib
    matplotlib.use("Agg")
    from .pipeline import load_poses_csv
    ev_dir = os.path.join(out, "evaluation")
    os.makedirs(ev_dir, exist_ok=True)
    gt = load_ground_truth(ds.root)
    deltas = (cfg.get("slam_evaluation", {}) or {}).get("rpe_deltas_s", [1.0, 10.0])
    te = TrajectoryEvaluator(gt, deltas)
    res = {}
    for k in ("vio", "optimized"):
        t_ns, t_s, T = load_poses_csv(os.path.join(out, "graph", f"trajectory_{k}.csv"))
        res[k] = te.evaluate(k, t_ns, t_s, T)
    summary = {"trajectories": {k: res[k]["metrics"] for k in res}}
    for k in res:
        r = res[k]
        np.savetxt(os.path.join(ev_dir, f"errors_{k}.csv"),
                   np.column_stack([r["t"], r["p_aligned"], r["p_gt"], r["err_xyz"], r["err"], r["running_rmse"],
                                    r["rot_err_deg"]]), delimiter=",", fmt="%.6f",
                   header="t,x_est_al,y_est_al,z_est_al,x_gt,y_gt,z_gt,ex,ey,ez,err,running_rmse,rot_err_deg",
                   comments="")
    # loop edges at the optimised keyframe positions, in the aligned frame of the optimised trajectory
    kfs = KeyframeManager.load_csv(os.path.join(out, "keyframes", "keyframes.csv"))
    loops = LoopClosureDetector.load_constraints(os.path.join(out, "loops", "loop_constraints.csv"))
    _, _, Xo = load_poses_csv(os.path.join(out, "graph", "trajectory_optimized.csv"))
    Ra, ta = res["optimized"]["R_align"], res["optimized"]["t_align"]
    kf_xy = {k.kf_id: Ra @ Xo[k.frame_id][:3, 3] + ta for k in kfs}
    _plot_trajectories(res, kf_xy, [(lp["kf_i"], lp["kf_j"]) for lp in loops], ev_dir)

    # ---------------------------------------------------------------- maps
    import open3d as o3d
    from .dense_mapper import DenseMapper
    maps_dir = os.path.join(out, "maps")
    from .ply_io import read_ply
    maps = {n: read_ply(os.path.join(maps_dir, f"map_{n}.ply"))[0] for n in ("original", "optimized")}
    with open(os.path.join(maps_dir, "map_stats.json")) as f:
        mstats = json.load(f)
    mev = {"point_counts": {n: {k: v for k, v in mstats[n].items()} for n in maps}}
    for vs in (0.05, 0.10):
        mev[f"occupied_voxels_{int(vs * 100)}cm"] = {n: int(len(np.unique(np.floor(P / vs).astype(np.int64), axis=0)))
                                                     for n, P in maps.items()}
    # revisited structures (GT-free)
    cache = cache or "cache"
    try:
        clouds = DenseMapper.load_clouds(os.path.join(cache, "kf_clouds.npz"))
        mapper = DenseMapper(ds.rect.T_B_C0rect)
        cb = {c.kf_id: c for c in clouds}
        pv = {k.kf_id: k.T_WB for k in kfs}
        po = {k.kf_id: Xo[k.frame_id] for k in kfs}
        mev["revisit_alignment"] = {}
        for n, poses in (("original", pv), ("optimized", po)):
            s_, meds = MapEvaluator(ds, None, maps_dir).loop_overlap(cb, mapper, poses, loops)
            mev["revisit_alignment"][n] = s_
            np.savetxt(os.path.join(ev_dir, f"revisit_nn_{n}.csv"), np.array(meds), fmt="%.5f")
    except FileNotFoundError:
        log("  (keyframe-cloud cache not found: revisit alignment skipped; run the depth stage)")

    # reference scan (evaluation only): each map with its own trajectory alignment
    gp = gt.p
    lo, hi = gp.min(0) - [3.0, 3.0, 1.5], gp.max(0) + [3.0, 3.0, 2.5]
    ref = MapEvaluator(ds, None, maps_dir).load_reference(lo, hi)
    aligned = {}
    if ref is not None:
        from scipy.spatial import cKDTree
        tree = cKDTree(ref)
        mev["reference_scan"] = {"points_2cm": int(len(ref)), "crop_lo": lo.tolist(), "crop_hi": hi.tolist()}
        seen = None
        for n, tk in (("original", "vio"), ("optimized", "optimized")):
            A, b = res[tk]["R_align"], res[tk]["t_align"]
            Pa = (A @ maps[n].T).T + b
            aligned[n] = Pa
            acc, d = MapEvaluator.accuracy(Pa, ref, tree)
            mev["reference_scan"][n] = acc
        # completeness on the part of the scan observed by either map (within 10 cm of the union)
        U = np.vstack(list(aligned.values()))
        dref, _ = cKDTree(U).query(ref, k=1, workers=-1)
        seen = ref[dref < 0.25]
        for n in aligned:
            mev["reference_scan"][n]["completeness_10cm_of_observed"] = MapEvaluator.completeness(seen, aligned[n])
    summary["maps"] = mev
    _plot_maps(aligned if aligned else maps, ref, ev_dir)
    _plot_slices(aligned if aligned else maps, ref, ev_dir, gp)

    with open(os.path.join(ev_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    md = summary_markdown(summary, os.path.join(out, "graph", "optimization_report.json"))
    with open(os.path.join(ev_dir, "summary.md"), "w") as f:
        f.write(md)
    log(md)
    return summary


def _plot_slices(maps, ref, out, gt_p):
    """Horizontal slice through the walls (identical for both maps): thin walls = consistent
    map, doubled walls = duplicated surfaces. The reference scan is drawn in grey."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z0 = float(np.median(gt_p[:, 2]))
    names = list(maps)
    fig, ax = plt.subplots(1, len(names), figsize=(7 * len(names), 6.5))
    allP = np.vstack([maps[n] for n in names])
    lo, hi = np.percentile(allP, 0.5, axis=0), np.percentile(allP, 99.5, axis=0)
    for axx, n in zip(np.atleast_1d(ax), names):
        if ref is not None:
            R = ref[np.abs(ref[:, 2] - z0) < 0.05]
            axx.scatter(R[:, 0], R[:, 1], s=0.3, c="0.6", linewidths=0, label="reference scan (Leica)")
        P = maps[n][np.abs(maps[n][:, 2] - z0) < 0.05]
        axx.scatter(P[:, 0], P[:, 1], s=0.5, c="tab:purple" if n == "optimized" else "tab:green",
                    linewidths=0, label=f"{n} map slice ({len(P)} pts)")
        axx.set_xlim(lo[0], hi[0]); axx.set_ylim(lo[1], hi[1]); axx.set_aspect("equal"); axx.grid(alpha=.3)
        axx.set_title(f"{n} map: horizontal slice z = {z0:.2f} +- 0.05 m"); axx.legend(loc="upper left", markerscale=10)
        axx.set_xlabel("x [m]"); axx.set_ylabel("y [m]")
    fig.tight_layout(); fig.savefig(os.path.join(out, "map_compare_slice.png"), dpi=130); plt.close(fig)


def summary_markdown(s, graph_report_path=None) -> str:
    L = ["# Homework 2 evaluation summary\n"]
    if graph_report_path and os.path.isfile(graph_report_path):
        g = json.load(open(graph_report_path))
        f = g["final"]
        c = f["counts"]
        L += ["## Pose graph (cost is NOT a ground-truth error)\n",
              f"Nodes {c['nodes']}, factors {c['factors']} (prior {c['prior']}, odometry {c['odometry']}, "
              f"loop {c['loop']}); verified loops {f['loops_verified']}, used {f['loops_used']}, "
              f"rejected by the optimiser {len(f['loops_rejected_by_optimizer'])}.  ",
              f"Cost of the same graph: initial {f['initial_cost']['total']:.2f} -> final {f['final_cost']['total']:.2f} "
              f"({f['iterations']} LM iterations, {f['time_s']:.2f} s).  ",
              f"Sanity run without loops: cost {g['sanity_no_loops']['initial_cost']['total']:.2e} -> "
              f"{g['sanity_no_loops']['final_cost']['total']:.2e}, max pose change "
              f"{g['sanity_no_loops']['max_pose_change_m']:.1e} m.  ",
              f"Pose corrections: mean {f['corrections']['mean_m']:.3f} m, max {f['corrections']['max_m']:.3f} m, "
              f"max {f['corrections']['max_deg']:.2f} deg.\n"]
    L += ["## Trajectories vs ground truth (one SE(3) alignment each, no scale)\n",
          "| Trajectory | ATE RMSE [m] | max [m] | final [m] | orient. RMSE [deg] | RPE 1 s body [m / deg] | "
          "RPE 10 s body [m / deg] | RPE 1 s world [m / deg] | RPE 10 s world [m / deg] | coverage |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, m in s["trajectories"].items():
        R = m["RPE"]
        L.append(f"| {LAB[k]} | {m['ATE_RMSE_m']:.3f} | {m['max_err_m']:.3f} | {m['final_err_m']:.3f} | "
                 f"{m['orientation_rmse_deg']:.2f} | {R['1s']['body_trans_rmse_m']:.4f} / {R['1s']['body_rot_rmse_deg']:.3f} | "
                 f"{R['10s']['body_trans_rmse_m']:.3f} / {R['10s']['body_rot_rmse_deg']:.2f} | "
                 f"{R['1s']['world_trans_rmse_m']:.4f} / {R['1s']['world_rot_rmse_deg']:.3f} | "
                 f"{R['10s']['world_trans_rmse_m']:.3f} / {R['10s']['world_rot_rmse_deg']:.2f} | "
                 f"{100 * m['coverage_frames']:.1f} % frames |")
    mp = s.get("maps", {})
    if mp:
        L += ["\n## Dense maps (same depth maps, keyframes and filters; only the keyframe poses differ)\n",
              "| Map | raw points | after 3 cm voxel | after outlier removal | occupied 5 cm voxels |"
              " revisit NN median [mm] | within 3 cm | ref. median [mm] | ref. within 5 cm | completeness |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for n in ("original", "optimized"):
            pc = mp["point_counts"][n]
            ra = mp.get("revisit_alignment", {}).get(n, {})
            rf = mp.get("reference_scan", {}).get(n, {})
            L.append(f"| {n} | {pc['raw_points']} | {pc['after_voxel']} | {pc['after_outlier_removal']} | "
                     f"{mp['occupied_voxels_5cm'][n]} | {1000 * ra.get('median_of_median_nn_m', np.nan):.1f} | "
                     f"{100 * ra.get('mean_fraction_within_3cm', np.nan):.1f} % | "
                     f"{1000 * rf.get('median_m', np.nan):.1f} | {100 * rf.get('within_5cm', np.nan):.1f} % | "
                     f"{100 * rf.get('completeness_10cm_of_observed', np.nan):.1f} % |")
    return "\n".join(L) + "\n"
