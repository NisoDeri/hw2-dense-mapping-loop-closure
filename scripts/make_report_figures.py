"""
Generate the figures of the PDF report from the saved results (and the dataset images).

    python scripts/make_report_figures.py --data /path/to/VIO_Homework1_Data
Requires results/frame_history.csv (python main.py run) and, for figure 4,
results/experiments/camera_dropout (scripts/dropout_experiment.py).
Output: results/report_figures/*.png
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vio.config import load_config  # noqa: E402
from vio.dataset_reader import DatasetReader  # noqa: E402
from vio.evaluation import (TRAJ_COLORS, TRAJ_LABELS, anchored_drift,  # noqa: E402
                            evaluate_trajectory, load_ground_truth)
from vio.frame_state import load_frame_history_csv  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "legend.fontsize": 7.5})


# --------------------------------------------------------------------------- 1
def fig_system(out):
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    ax.set_xlim(-2, 102); ax.set_ylim(-3, 40); ax.axis("off")

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fc, ec="0.3", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7)

    def arrow(x0, y0, x1, y1, txt=None):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8,
                                     lw=0.8, color="0.25"))
        if txt:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 1.2, txt, fontsize=6, ha="center", color="0.25")

    cv, im, ek, ou = "#dbe9f6", "#fde2d2", "#d9f0d3", "#eeeeee"
    # vision row
    box(0, 29, 11, 8, "cam0 + cam1\n20 Hz", cv)
    box(14, 29, 12, 8, "rectification\n(given calib.)", cv)
    box(29, 29, 13, 8, "ORB + grid\nbucketing", cv)
    box(45, 29, 15, 8, "stereo Hamming\nmatch + sub-pixel\n+ triangulation", cv)
    box(63, 29, 17, 8, "local-map guided\nHamming match\nPnP RANSAC + LM", cv)
    box(83, 29, 16, 8, "Vision-only\npose T_WB", ou)
    for a, b in ((11, 14), (26, 29), (42, 45), (60, 63), (80, 83)):
        arrow(a + 0.5, 33, b - 0.5, 33)
    # IMU row
    box(0, 2, 11, 8, "IMU\n200 Hz", im)
    box(14, 2, 14, 8, "static init (1 s):\nb_g, roll/pitch,\nworld frame W", im)
    box(31, 2, 14, 8, "strapdown\nintegration", im)
    box(83, 2, 16, 8, "IMU-only\npose T_WB", ou)
    arrow(11.5, 6, 13.5, 6); arrow(28.5, 6, 30.5, 6); arrow(45.5, 6, 82.5, 6)
    # EKF row
    box(48, 15.5, 15, 8, "EKF prediction\nx = Fx + Bu\nP = FPF' + Q", ek)
    box(66, 15.5, 14, 8, "EKF update\nposition + yaw\nK, Joseph, chi2", ek)
    box(83, 15.5, 16, 8, "Fusion\npose T_WB", ou)
    arrow(5.5, 10.5, 47.5, 18)
    ax.text(20, 16.5, "IMU samples  t(k-1) < t <= t(k)", fontsize=6, color="0.25", rotation=9)
    arrow(63.5, 19.5, 65.5, 19.5); arrow(80.5, 19.5, 82.5, 19.5)
    arrow(72, 28.5, 73, 24)
    ax.text(74, 26, "VO pose, #inliers", fontsize=6, color="0.25")
    ax.text(50, -1.5, "Every frame: FrameState (pose x3, ORB features, matches, PnP inliers, "
            "visual-update flag) -> live viewer and CSV.  Ground truth is read only by the evaluator.",
            ha="center", fontsize=6.3, style="italic")
    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(out, "fig1_system.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- 2
def fig_matches(ds, cfg, out, frame=900):
    """Stereo matches (left|right) and temporal PnP inliers on one frame."""
    import cv2
    from vio.pipeline import VIOPipeline
    pipe = VIOPipeline(ds, cfg)
    while pipe.k <= frame:
        pipe.step()
    vo = pipe.vo
    L, R = ds.load_stereo_pair(frame)
    kl, dl = vo.detect(L); kr, dr = vo.detect(R)
    il, ir = vo.match_stereo(kl, dl, kr, dr)
    r = pipe.last_vo

    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.35), gridspec_kw={"width_ratios": [2, 1]})
    both = np.hstack([L, R])
    ax[0].imshow(both, cmap="gray"); ax[0].axis("off")
    w = L.shape[1]
    sel = np.random.default_rng(1).choice(len(il), size=min(70, len(il)), replace=False)
    for i in sel:
        p, q = kl[il[i]].pt, kr[ir[i]].pt
        ax[0].plot([p[0], q[0] + w], [p[1], q[1]], lw=0.5, color="lime")
    ax[0].set_title(f"(a) stereo ORB/Hamming matches, same rectified row ({len(il)}, 70 shown)")
    ax[1].imshow(L, cmap="gray"); ax[1].axis("off")
    for a, b in zip(r.inlier_prev_pixels, r.inlier_pixels):
        ax[1].plot([a[0], b[0]], [a[1], b[1]], lw=0.5, color="yellow")
    ax[1].scatter(r.inlier_pixels[:, 0], r.inlier_pixels[:, 1], s=2, c="red")
    ax[1].set_title(f"(b) PnP inliers {r.num_inliers}/{r.num_candidates}")
    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(out, "fig2_matches.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- 3
def fig_results(frames, gt, out):
    t_ns = np.array([f.timestamp_ns for f in frames]); t_s = np.array([f.t for f in frames])
    res = {k: evaluate_trajectory(k, t_ns, t_s, np.array([f.pose(k) for f in frames]), gt)
           for k in ("vision", "fusion", "imu")}
    fig = plt.figure(figsize=(7.2, 3.1))
    a0 = fig.add_axes([0.05, 0.12, 0.33, 0.80])
    g = res["vision"].p_gt
    a0.plot(g[:, 0], g[:, 1], "k", lw=1.1, label="Ground Truth")
    lo, hi = g.min(0) - 0.6, g.max(0) + 0.6
    for k in ("imu", "vision", "fusion"):
        p = res[k].p_est_aligned.copy()
        if k == "imu":
            p[~np.all((p[:, :2] >= lo[:2]) & (p[:, :2] <= hi[:2]), axis=1)] = np.nan
        a0.plot(p[:, 0], p[:, 1], color=TRAJ_COLORS[k], lw=2.2 if k == "vision" else 0.9,
                alpha=0.45 if k == "vision" else 1, label=TRAJ_LABELS[k] + (" (leaves the room)" if k == "imu" else ""))
    a0.set_xlim(lo[0], hi[0]); a0.set_ylim(lo[1], hi[1]); a0.set_aspect("equal")
    a0.set_xlabel("x [m]"); a0.set_ylabel("y [m]"); a0.grid(alpha=.3)
    a0.set_title("(a) top view after SE(3) alignment")
    fig.legend(*a0.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.02, -0.13), ncol=2, fontsize=6.3, frameon=False)

    a1 = fig.add_axes([0.47, 0.12, 0.51, 0.80])
    rf, rv = res["fusion"], res["vision"]
    for i, (c, col) in enumerate(zip("xyz", ("tab:orange", "tab:purple", "tab:brown"))):
        a1.plot(rf.t, rf.err_xyz[:, i], color=col, lw=0.6, label=f"Fusion e_{c}")
    a1.plot(rv.t, rv.err, color=TRAJ_COLORS["vision"], lw=2.2, alpha=0.45,
            label=f"Vision |e| (ATE {rv.ate_rmse:.3f} m)")
    a1.plot(rf.t, rf.err, color=TRAJ_COLORS["fusion"], lw=1.0, label=f"Fusion |e| (ATE {rf.ate_rmse:.3f} m)")
    a1.plot(rf.t, rf.running_rmse, "k--", lw=1, label="Fusion running RMSE")
    a1.set_xlabel("time [s]"); a1.set_ylabel("position error [m]"); a1.grid(alpha=.3)
    a1.set_title("(b) position error vs time")
    a1.legend(ncol=2, fontsize=6.3, loc="lower left")
    fig.savefig(os.path.join(out, "fig3_results.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    return res


# --------------------------------------------------------------------------- 4
def fig_imu_dropout(frames, gt, out, dropout_dir):
    t_ns = np.array([f.timestamp_ns for f in frames]); t_s = np.array([f.t for f in frames])
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.2))
    for k in ("imu", "vision", "fusion"):
        d = anchored_drift(t_ns, t_s, np.array([f.pose(k) for f in frames]), gt)
        ax[0].plot(d["t"], np.maximum(d["err"], 1e-3), color=TRAJ_COLORS[k], lw=1, label=TRAJ_LABELS[k])
    ax[0].set_yscale("log"); ax[0].grid(alpha=.3, which="both"); ax[0].legend(fontsize=6.5)
    ax[0].set_xlabel("time [s]"); ax[0].set_ylabel("error [m]")
    ax[0].set_title("(a) drift from the start pose (no fitting)")
    js = os.path.join(dropout_dir, "dropout_results.json")
    if os.path.isfile(js):
        rows = json.load(open(js))
        dur = [r["duration_s"] for r in rows]
        gap = [100 * r["position_gap_vs_normal_run_m"] for r in rows]
        sig = [100 * r["sigma_p_at_end_m"] for r in rows]
        x = np.arange(len(rows))
        ax[1].bar(x - 0.18, gap, 0.36, color="tab:green", label="fusion drift during outage")
        ax[1].bar(x + 0.18, sig, 0.36, color="tab:purple", alpha=.6, label="EKF |sigma_p| at the end")
        ax[1].set_xticks(x); ax[1].set_xticklabels([f"{d:g} s" for d in dur])
        ax[1].set_yscale("log"); ax[1].set_ylabel("[cm]"); ax[1].grid(alpha=.3, axis="y", which="both")
        ax[1].set_xlabel("simulated camera outage"); ax[1].legend(fontsize=6.5)
        ax[1].set_title("(b) camera outages bridged by the IMU")
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(out, "fig4_imu_dropout.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    out = os.path.join(args.results, "report_figures")
    os.makedirs(out, exist_ok=True)
    ds = DatasetReader(args.data)
    gt = load_ground_truth(ds.root)
    frames = load_frame_history_csv(os.path.join(args.results, "frame_history.csv"))
    fig_system(out); print("fig1")
    fig_results(frames, gt, out); print("fig3")
    fig_imu_dropout(frames, gt, out, os.path.join(args.results, "experiments", "camera_dropout")); print("fig4")
    fig_matches(ds, load_config(), out); print("fig2")
    print("saved to", out)


if __name__ == "__main__":
    main()
