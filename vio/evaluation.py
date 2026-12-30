"""
TrajectoryEvaluator: comparison with ground truth (assignment section 4).

This is the ONLY module (together with the viewer's GT display) that reads ground truth.
It runs after estimation and never feeds anything back to the estimators.

Alignment: one rigid SE(3) transform per trajectory (Umeyama/Horn closed form with SVD,
NO scale), as permitted by the assignment.

Metrics
    position_error[k] = || p_est[k] - p_GT[k] ||_2               (after alignment)
    running_RMSE[k]   = sqrt( mean( position_error[0:k+1]^2 ) )
    ATE RMSE          = running_RMSE[last]
    orientation error = angle of  R_GT^T (R_align R_est)          [deg]
    RPE               = error of the relative motion over a fixed interval
                        (1 s and 5 m of travelled distance); alignment-free
    successful-frame rate = frames with a successful visual estimate / all frames
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from scipy.spatial.transform import Rotation

TRAJ_COLORS = {"imu": "tab:red", "vision": "tab:blue", "fusion": "tab:green", "gt": "black"}
TRAJ_LABELS = {"imu": "IMU-only", "vision": "Vision-only", "fusion": "Fusion (EKF)", "gt": "Ground Truth"}


# ----------------------------------------------------------------------------- GT
@dataclass
class GroundTruth:
    t_ns: np.ndarray        # (N,) int64
    p: np.ndarray           # (N,3) body position in the GT world frame [m]
    R: np.ndarray           # (N,3,3) body orientation (body -> GT world)

    def pose(self, i: int) -> np.ndarray:
        T = np.eye(4); T[:3, :3] = self.R[i]; T[:3, 3] = self.p[i]
        return T


def load_ground_truth(dataset_root: str) -> GroundTruth:
    root = os.path.abspath(os.path.expanduser(dataset_root))
    cands = [os.path.join(root, "state_groundtruth_estimate0", "data.csv"),
             os.path.join(root, "mav0", "state_groundtruth_estimate0", "data.csv")]
    for sub in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        cands.append(os.path.join(root, sub, "mav0", "state_groundtruth_estimate0", "data.csv"))
    path = next((c for c in cands if os.path.isfile(c)), None)
    if path is None:
        raise FileNotFoundError("ground-truth data.csv not found under " + root)
    d = np.loadtxt(path, delimiter=",", comments="#")
    t = np.loadtxt(path, delimiter=",", comments="#", usecols=0, dtype=np.int64)
    q_wxyz = d[:, 4:8]
    R = Rotation.from_quat(q_wxyz[:, [1, 2, 3, 0]]).as_matrix()
    return GroundTruth(t, d[:, 1:4], R)


def associate(t_est_ns: np.ndarray, gt: GroundTruth, max_dt_ns: int = 3_000_000) -> np.ndarray:
    """For each estimate timestamp, index of the nearest GT sample (or -1)."""
    t_est_ns = np.asarray(t_est_ns, np.int64)
    idx = np.searchsorted(gt.t_ns, t_est_ns)
    idx = np.clip(idx, 1, len(gt.t_ns) - 1)
    left, right = gt.t_ns[idx - 1], gt.t_ns[idx]
    idx = np.where(np.abs(t_est_ns - left) <= np.abs(right - t_est_ns), idx - 1, idx)
    ok = np.abs(gt.t_ns[idx] - t_est_ns) <= max_dt_ns
    return np.where(ok, idx, -1)


def align_se3(p_est: np.ndarray, p_gt: np.ndarray):
    """Rigid alignment (rotation + translation, no scale) minimising
    sum || p_gt - (R p_est + t) ||^2   (Umeyama 1991, SVD solution)."""
    mu_e, mu_g = p_est.mean(0), p_gt.mean(0)
    H = (p_est - mu_e).T @ (p_gt - mu_g)
    U, _, Vt = np.linalg.svd(H)
    S = np.eye(3)
    if np.linalg.det(Vt.T @ U.T) < 0:      # avoid a reflection
        S[2, 2] = -1
    R = Vt.T @ S @ U.T
    t = mu_g - R @ mu_e
    return R, t


def _rot_angle_deg(R: np.ndarray) -> np.ndarray:
    return np.degrees(np.linalg.norm(Rotation.from_matrix(R).as_rotvec(), axis=-1))


# ------------------------------------------------------------------------ errors
@dataclass
class TrajectoryErrors:
    name: str
    t: np.ndarray
    p_est_aligned: np.ndarray
    p_gt: np.ndarray
    err_xyz: np.ndarray
    err: np.ndarray
    running_rmse: np.ndarray
    ate_rmse: float
    rot_err_deg: np.ndarray
    R_align: np.ndarray
    t_align: np.ndarray
    rpe_time: dict
    rpe_dist: dict
    drift: dict = None


def _rpe(T_est: np.ndarray, T_gt: np.ndarray, pairs) -> dict:
    """Relative pose error over the given (i, j) index pairs."""
    if len(pairs) == 0:
        return {"trans_rmse_m": float("nan"), "rot_rmse_deg": float("nan"), "n": 0}
    et, er = [], []
    for i, j in pairs:
        dE = np.linalg.inv(T_est[i]) @ T_est[j]
        dG = np.linalg.inv(T_gt[i]) @ T_gt[j]
        D = np.linalg.inv(dG) @ dE
        et.append(np.linalg.norm(D[:3, 3]))
        er.append(_rot_angle_deg(D[:3, :3]))
    et, er = np.array(et), np.array(er)
    return {"trans_rmse_m": float(np.sqrt(np.mean(et ** 2))), "trans_mean_m": float(et.mean()),
            "rot_rmse_deg": float(np.sqrt(np.mean(er ** 2))), "n": int(len(pairs))}


def evaluate_trajectory(name, t_est_ns, t_est_s, T_est, gt: GroundTruth,
                        rpe_delta_s=1.0, rpe_delta_m=5.0) -> TrajectoryErrors:
    T_est = np.asarray(T_est)
    idx = associate(t_est_ns, gt)
    m = idx >= 0
    Te, ts = T_est[m], np.asarray(t_est_s)[m]
    pe, pg = Te[:, :3, 3], gt.p[idx[m]]
    Ra, ta = align_se3(pe, pg)
    pa = (Ra @ pe.T).T + ta
    exyz = pa - pg
    e = np.linalg.norm(exyz, axis=1)
    run = np.sqrt(np.cumsum(e ** 2) / np.arange(1, len(e) + 1))
    Re = np.einsum("ij,njk->nik", Ra, Te[:, :3, :3])
    Rd = np.einsum("nji,njk->nik", gt.R[idx[m]], Re)
    rot = _rot_angle_deg(Rd)

    Tg = np.array([gt.pose(i) for i in idx[m]])
    # RPE over a fixed time interval
    pairs_t = []
    for i in range(len(ts)):
        j = int(np.searchsorted(ts, ts[i] + rpe_delta_s))
        if j < len(ts) and abs(ts[j] - ts[i] - rpe_delta_s) < 0.03:
            pairs_t.append((i, j))
    # RPE over a fixed travelled (GT) distance
    dist = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pg, axis=0), axis=1))])
    pairs_d = []
    for i in range(0, len(ts), 10):
        j = int(np.searchsorted(dist, dist[i] + rpe_delta_m))
        if j < len(ts):
            pairs_d.append((i, j))
    return TrajectoryErrors(name, ts, pa, pg, exyz, e, run, float(run[-1]), rot, Ra, ta,
                            _rpe(Te, Tg, pairs_t), _rpe(Te, Tg, pairs_d))


def anchored_drift(t_est_ns, t_est_s, T_est, gt: GroundTruth) -> dict:
    """Dead-reckoning drift: align ONLY the first associated pose (no fitting over the
    whole trajectory). This shows how fast an unaided estimate leaves the truth."""
    idx = associate(t_est_ns, gt)
    m = idx >= 0
    Te, ts, ig = np.asarray(T_est)[m], np.asarray(t_est_s)[m], idx[m]
    A = gt.pose(ig[0]) @ np.linalg.inv(Te[0])
    p = (A[:3, :3] @ Te[:, :3, 3].T).T + A[:3, 3]
    e = np.linalg.norm(p - gt.p[ig], axis=1)
    out = {"t": ts, "err": e}
    for thr in (0.1, 1.0, 10.0, 100.0):
        k = np.argmax(e > thr) if np.any(e > thr) else None
        out[f"time_to_{thr:g}m_s"] = float(ts[k] - ts[0]) if k is not None else float("nan")
    for dt in (1.0, 5.0, 10.0, 30.0):
        k = np.searchsorted(ts, ts[0] + dt)
        out[f"err_after_{dt:g}s_m"] = float(e[min(k, len(e) - 1)])
    out["final_err_m"] = float(e[-1])
    return out


# --------------------------------------------------------------------- evaluator
class TrajectoryEvaluator:
    def __init__(self, gt: GroundTruth, rpe_delta_s: float = 1.0, rpe_delta_m: float = 5.0):
        self.gt = gt
        self.rpe_delta_s = rpe_delta_s
        self.rpe_delta_m = rpe_delta_m

    def evaluate(self, frames: List, names=("imu", "vision", "fusion")) -> Dict[str, TrajectoryErrors]:
        out = {}
        t_ns = np.array([f.timestamp_ns for f in frames], np.int64)
        t_s = np.array([f.t for f in frames])
        for n in names:
            T = [f.pose(n) for f in frames]
            if any(x is None for x in T):
                continue
            out[n] = evaluate_trajectory(n, t_ns, t_s, np.array(T), self.gt,
                                         self.rpe_delta_s, self.rpe_delta_m)
            out[n].drift = anchored_drift(t_ns, t_s, np.array(T), self.gt)
        return out

    # ---------------------------------------------------------------- summary
    @staticmethod
    def summary(results: Dict[str, TrajectoryErrors], frames: List) -> dict:
        n = len(frames)
        ok = sum(1 for f in frames if f.success)
        upd = sum(1 for f in frames if f.visual_update)
        s = {"frames": n, "successful_frame_rate": ok / n, "visual_update_rate": upd / n,
             "mean_orb_features": float(np.mean([f.num_orb_features for f in frames])),
             "mean_valid_matches": float(np.mean([f.num_matches for f in frames[1:]])),
             "mean_pnp_inliers": float(np.mean([f.num_pnp_inliers for f in frames[1:]])),
             "trajectories": {}}
        for k, r in results.items():
            s["trajectories"][k] = {
                "ATE_RMSE_m": r.ate_rmse, "max_error_m": float(r.err.max()),
                "final_error_m": float(r.err[-1]),
                "orientation_error_mean_deg": float(r.rot_err_deg.mean()),
                "orientation_error_rmse_deg": float(np.sqrt(np.mean(r.rot_err_deg ** 2))),
                "RPE_1s": r.rpe_time, "RPE_5m": r.rpe_dist,
                "anchored_drift": {k: v for k, v in r.drift.items() if k not in ("t", "err")}}
        gt_len = float(np.sum(np.linalg.norm(np.diff(next(iter(results.values())).p_gt, axis=0), axis=1)))
        s["gt_path_length_m"] = gt_len
        return s

    @staticmethod
    def summary_markdown(s: dict) -> str:
        lines = [f"# Evaluation summary\n",
                 f"Frames: {s['frames']}, GT path length: {s['gt_path_length_m']:.1f} m  ",
                 f"Successful-frame rate (visual tracking): {100*s['successful_frame_rate']:.2f} %  ",
                 f"Frames with a visual EKF update: {100*s['visual_update_rate']:.2f} %  ",
                 f"Mean ORB features / valid matches / PnP inliers: {s['mean_orb_features']:.0f} / "
                 f"{s['mean_valid_matches']:.0f} / {s['mean_pnp_inliers']:.0f}\n",
                 "| Trajectory | ATE RMSE [m] | max err [m] | final err [m] | orient. err mean [deg] "
                 "| RPE 1 s trans [m] | RPE 1 s rot [deg] | RPE 5 m trans [m] |",
                 "|---|---|---|---|---|---|---|---|"]
        for k, v in s["trajectories"].items():
            lines.append(f"| {TRAJ_LABELS[k]} | {v['ATE_RMSE_m']:.3f} | {v['max_error_m']:.3f} | "
                         f"{v['final_error_m']:.3f} | {v['orientation_error_mean_deg']:.2f} | "
                         f"{v['RPE_1s']['trans_rmse_m']:.4f} | {v['RPE_1s']['rot_rmse_deg']:.3f} | "
                         f"{v['RPE_5m']['trans_rmse_m']:.3f} |")
        lines.append("\nAlignment: one rigid SE(3) transform per trajectory (no scale), "
                     "computed after estimation.\n")
        lines.append("Dead-reckoning drift (only the first pose anchored to GT):\n")
        lines.append("| Trajectory | err after 1 s | 5 s | 10 s | 30 s | final | time to 1 m | time to 10 m |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for k, v in s["trajectories"].items():
            d = v["anchored_drift"]
            lines.append(f"| {TRAJ_LABELS[k]} | {d['err_after_1s_m']:.3f} | {d['err_after_5s_m']:.3f} | "
                         f"{d['err_after_10s_m']:.3f} | {d['err_after_30s_m']:.2f} | {d['final_err_m']:.2f} | "
                         f"{d['time_to_1m_s']:.1f} s | {d['time_to_10m_s']:.1f} s |")
        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------------ files
    def save(self, results, frames, out_dir: str):
        os.makedirs(out_dir, exist_ok=True)
        s = self.summary(results, frames)
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump(s, f, indent=2)
        with open(os.path.join(out_dir, "summary.md"), "w") as f:
            f.write(self.summary_markdown(s))
        for k, r in results.items():
            arr = np.column_stack([r.t, r.p_est_aligned, r.p_gt, r.err_xyz, r.err, r.running_rmse, r.rot_err_deg])
            np.savetxt(os.path.join(out_dir, f"errors_{k}.csv"), arr, delimiter=",", fmt="%.6f",
                       header="t,x_est_al,y_est_al,z_est_al,x_gt,y_gt,z_gt,ex,ey,ez,err,running_rmse,rot_err_deg",
                       comments="")
        self.plot(results, out_dir)
        return s

    def plot(self, results: Dict[str, TrajectoryErrors], out_dir: str):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        any_r = next(iter(results.values()))
        gt_p = any_r.p_gt
        lo, hi = gt_p.min(0), gt_p.max(0)
        pad = 0.25 * (hi - lo).max()

        # --- 3D + top view (IMU-only clipped to the room so the others stay readable)
        fig = plt.figure(figsize=(15, 6.5))
        ax3 = fig.add_subplot(1, 2, 1, projection="3d")
        ax2 = fig.add_subplot(1, 2, 2)
        ax3.plot(*gt_p.T, color="k", lw=1.4, label=TRAJ_LABELS["gt"])
        ax2.plot(gt_p[:, 0], gt_p[:, 1], color="k", lw=1.4, label=TRAJ_LABELS["gt"])
        for k in ("imu", "vision", "fusion"):
            if k not in results:
                continue
            p = results[k].p_est_aligned
            lab = f"{TRAJ_LABELS[k]} (ATE {results[k].ate_rmse:.3f} m)"
            if k == "imu":
                inside = np.all((p >= lo - pad) & (p <= hi + pad), axis=1)
                p = np.where(inside[:, None], p, np.nan)
                lab += " - clipped to room"
            ax3.plot(*p.T, color=TRAJ_COLORS[k], lw=1, label=lab)
            ax2.plot(p[:, 0], p[:, 1], color=TRAJ_COLORS[k], lw=1, label=lab)
        ax3.set_xlim(lo[0] - pad, hi[0] + pad); ax3.set_ylim(lo[1] - pad, hi[1] + pad)
        ax3.set_zlim(lo[2] - pad, hi[2] + pad)
        ax3.set_xlabel("x [m]"); ax3.set_ylabel("y [m]"); ax3.set_zlabel("z [m]")
        ax3.set_title("3D trajectories vs Ground Truth (SE(3)-aligned)")
        ax2.set_xlim(lo[0] - pad, hi[0] + pad); ax2.set_ylim(lo[1] - pad, hi[1] + pad)
        ax2.set_aspect("equal"); ax2.grid(alpha=.3); ax2.set_xlabel("x [m]"); ax2.set_ylabel("y [m]")
        ax2.set_title("Top view (XY)"); ax2.legend(loc="upper left", fontsize=8)
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, "trajectories_3d_xy.png"), dpi=120)
        plt.close(fig)

        # --- error over time (components) per trajectory
        names = [k for k in ("vision", "fusion", "imu") if k in results]
        fig, axes = plt.subplots(len(names), 1, figsize=(12, 3.2 * len(names)), sharex=True)
        axes = np.atleast_1d(axes)
        for ax, k in zip(axes, names):
            r = results[k]
            ax.plot(r.t, r.err, color=TRAJ_COLORS[k], lw=1.4, label="|error|")
            for i, (c, col) in enumerate(zip("xyz", ("tab:orange", "tab:purple", "tab:brown"))):
                ax.plot(r.t, r.err_xyz[:, i], color=col, lw=.7, label=f"e_{c}")
            ax.plot(r.t, r.running_rmse, "k--", lw=1, label="running RMSE")
            ax.set_ylabel("[m]"); ax.grid(alpha=.3); ax.legend(loc="upper left", ncol=5, fontsize=8)
            ax.set_title(f"{TRAJ_LABELS[k]}: position error (ATE RMSE {r.ate_rmse:.3f} m)")
            if k == "imu":
                ax.cla()
                ax.plot(r.drift["t"], r.drift["err"], color=TRAJ_COLORS[k], lw=1.4)
                ax.set_yscale("log"); ax.grid(alpha=.3, which="both"); ax.set_ylabel("[m]")
                ax.set_title("IMU-only: dead-reckoning drift from the start pose (log scale; "
                             "SE(3) fitting is meaningless for a diverging trajectory)")
        axes[-1].set_xlabel("time [s]")
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, "position_error_vs_time.png"), dpi=120)
        plt.close(fig)

        # --- running RMSE + orientation error, all trajectories
        fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
        for k in names:
            r = results[k]
            ax[0].plot(r.t, r.running_rmse, color=TRAJ_COLORS[k], label=TRAJ_LABELS[k])
            ax[1].plot(r.t, r.rot_err_deg, color=TRAJ_COLORS[k], lw=.8, label=TRAJ_LABELS[k])
        ax[0].set_yscale("log"); ax[0].set_title("Running RMSE (log scale)"); ax[0].set_ylabel("[m]")
        ax[1].set_title("Orientation error after alignment"); ax[1].set_ylabel("[deg]")
        for a in ax:
            a.set_xlabel("time [s]"); a.grid(alpha=.3, which="both"); a.legend()
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, "running_rmse_orientation.png"), dpi=120)
        plt.close(fig)


def gt_in_world_for_display(gt: GroundTruth, T_W_B0: np.ndarray):
    """Ground truth expressed in our world frame W, FOR DISPLAY ONLY (viewer).
    Anchors the first GT pose to the initial body pose T_W_B0 (the rig is static at
    the start). It is never given to an estimator."""
    T_W_G = T_W_B0 @ np.linalg.inv(gt.pose(0))
    p = (T_W_G[:3, :3] @ gt.p.T).T + T_W_G[:3, 3]
    return gt.t_ns, p
