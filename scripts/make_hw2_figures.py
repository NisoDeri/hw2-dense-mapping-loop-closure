"""
Figures of the Homework 2 PDF report (from the saved results + dataset images).

    python scripts/make_hw2_figures.py --data /path/to/VIO_Homework1_Data [--cache cache]
Requires `python main.py slam ... --evaluate` to have been run.
Output: results/report_figures/*.png
"""
import argparse
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from slam.depth import DepthConfig, StereoDepthCalibrator  # noqa: E402
from slam.evaluation import COL, TrajectoryEvaluator  # noqa: E402
from slam.keyframes import KeyframeManager  # noqa: E402
from slam.loop_closure import LoopClosureDetector  # noqa: E402
from slam.pipeline import load_poses_csv  # noqa: E402
from vio.dataset_reader import DatasetReader  # noqa: E402
from vio.evaluation import load_ground_truth  # noqa: E402

plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9, "legend.fontsize": 7.2})


# ------------------------------------------------------------------------------ 1
def fig_system(out):
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    ax.set_xlim(-1, 101); ax.set_ylim(-4, 41); ax.axis("off")

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec="0.3", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.6)

    def arrow(x0, y0, x1, y1, txt=None, dy=1.2):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.8, color="0.25"))
        if txt:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, txt, fontsize=5.8, ha="center", color="0.25")

    hw1, kf, ai, lc, pg, ou = "#eeeeee", "#fff3c4", "#dbe9f6", "#fde2d2", "#d9f0d3", "#e8dcf3"
    box(0, 29, 15, 9, "HW1 VIO\nORB/Hamming stereo VO\n+ error-state EKF", hw1)
    box(19, 29, 15, 9, "KeyframeManager\n0.30 m / 15 deg / 2 s\n(201 keyframes)", kf)
    box(38, 29, 17, 9, "DepthEstimator\nDepth Anything V2-B\nrelative inverse depth", ai)
    box(59, 29, 17, 9, "StereoDepthCalibrator\nd_stereo = a r + b\n(RANSAC, no GT)", ai)
    box(80, 29, 20, 9, "DenseMapper\nback-project, T_WB T_BC P_C\nvoxel + outlier filter", ai)
    box(19, 14, 15, 9, "keyframe ORB features\n+ stereo 3D points\n(HW1 front end)", lc)
    box(38, 14, 17, 9, "LoopClosureDetector\nORB score (+ DINOv2)\nretrieval, gap >= 15 s", lc)
    box(59, 14, 17, 9, "verification\nPnP-RANSAC + LM, 7 checks\nZ_ij = T_BC T_CiCj T_CB", lc)
    box(19, -1, 36, 9, "PoseGraph: 2912 SE(3) nodes, prior + 2911 odometry\n+ loop factors (Huber); "
        "own sparse Levenberg-Marquardt", pg)
    box(59, -1, 17, 9, "optimised trajectory\n+ pose corrections", ou)
    box(80, -1, 20, 9, "original + optimised\ndense maps (PLY),\nevaluation, viewer", ou)
    arrow(15.3, 33.5, 18.7, 33.5, "T_WB(t)", 1.4)
    arrow(34.3, 33.5, 37.7, 33.5); arrow(55.3, 33.5, 58.7, 33.5, "r(u,v)", 1.4); arrow(76.3, 33.5, 79.7, 33.5, "D(u,v)", 1.4)
    arrow(26.5, 28.7, 26.5, 23.3); arrow(34.3, 18.5, 37.7, 18.5); arrow(55.3, 18.5, 58.7, 18.5, "candidates", 1.4)
    arrow(67.5, 13.7, 50, 8.3, "loop factors", 0.0)
    arrow(7.5, 28.7, 22, 8.3, "odometry Z_k,k+1", 0.0)
    arrow(46.5, 28.7, 46.5, 23.3); ax.text(47.3, 25.8, "global\ndescriptor", fontsize=5.6, color="0.25")
    arrow(66.5, 28.7, 66.5, 23.3); ax.text(67.3, 25.8, "stereo\npoints", fontsize=5.6, color="0.25")
    arrow(55.3, 3.5, 58.7, 3.5); arrow(76.3, 3.5, 79.7, 3.5); arrow(90, 28.7, 90, 8.3, "same depth,\nnew poses", 0)
    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(out, "fig1_system.png"), dpi=220, bbox_inches="tight"); plt.close(fig)


# ------------------------------------------------------------------------------ 2
def fig_depth(ds, res, cache, out, kf_id=None):
    """Keyframe with the median cross-validated error (typical case), using the calibration
    stored by the pipeline (results/depth/calibration.csv)."""
    from slam.depth import DepthCalibration
    from vio.config import load_config, vo_config
    from vio.stereo_vo import StereoVisualOdometry
    kfs = KeyframeManager.load_csv(os.path.join(res, "keyframes", "keyframes.csv"))
    rows = list(csv.DictReader(open(os.path.join(res, "depth", "calibration.csv"))))
    if kf_id is None:
        ok_rows = sorted([x for x in rows if x["ok"] == "True"], key=lambda x: float(x["cv_rel_err"]))
        kf_id = int(ok_rows[len(ok_rows) // 2]["kf_id"])
    kf = kfs[kf_id]
    L, R = ds.load_stereo_pair(kf.frame_id)
    vo = StereoVisualOdometry(ds.rect, np.eye(4), vo_config(load_config()))
    ft = LoopClosureDetector.features_from_vo(vo, L, R, kf_id)
    r = np.load(os.path.join(cache, "depth", f"r_{kf_id:04d}.npy")).astype(np.float32)
    f, B = ds.rect.K_rect[0, 0], ds.rect.baseline
    cal = StereoDepthCalibrator(f, B, DepthConfig())
    row = next(x for x in rows if int(x["kf_id"]) == kf_id)
    c = DepthCalibration(True, float(row["a"]), float(row["b"]), int(row["n_points"]), int(row["n_inliers"]),
                         float(row["rmse_px"]), float(row["sigma_d_px"]), float(row["cv_rel_err"]),
                         float(row["z_limit"]), "ok")
    D, valid = cal.metric_depth(r, c)
    fig = plt.figure(figsize=(7.4, 4.3))
    a = [fig.add_axes([0.0 + 0.333 * i, 0.50, 0.325, 0.44]) for i in range(3)]
    a[0].imshow(L, cmap="gray"); a[0].scatter(ft.pix3d[:, 0], ft.pix3d[:, 1], s=2, c="lime")
    a[0].set_title(f"(a) rectified cam0, keyframe {kf_id}\n+ {len(ft.pix3d)} stereo points (green)")
    a[1].imshow(r, cmap="magma"); a[1].set_title("(b) Depth Anything V2 output r(u,v)\nrelative inverse depth (unitless)")
    im = a[2].imshow(np.where(valid, D, np.nan), cmap="turbo", vmin=0.5, vmax=6)
    a[2].set_title(f"(c) metric depth D = fB/(a r + b) [m]\n{100 * valid.mean():.0f} % pixels valid after filtering")
    for x in a:
        x.axis("off")
    cb = fig.colorbar(im, ax=a[2], fraction=0.04, pad=0.01); cb.ax.tick_params(labelsize=6)
    b1 = fig.add_axes([0.07, 0.08, 0.40, 0.34])
    rs = StereoDepthCalibrator.sample(r, ft.pix3d)
    d = f * B / ft.pts3d[:, 2]
    inl = np.abs(c.a * rs + c.b - d) < DepthConfig().ransac_thresh_px
    b1.scatter(rs[~inl], d[~inl], s=4, c="tab:red", label="RANSAC outliers")
    b1.scatter(rs[inl], d[inl], s=4, c="tab:blue", label="inliers")
    xx = np.linspace(rs.min(), rs.max(), 10)
    b1.plot(xx, c.a * xx + c.b, "k-", lw=1, label=f"d = {c.a:.2f} r + {c.b:.2f}")
    b1.set_xlabel("network output r at the stereo points"); b1.set_ylabel("stereo disparity d = fB/Z [px]")
    b1.set_title(f"(d) affine fit of this keyframe\nRMSE {c.rmse_px:.2f} px, CV depth error {100 * c.cv_rel_err:.1f} %")
    b1.legend(loc="upper left"); b1.grid(alpha=.3)
    b2 = fig.add_axes([0.57, 0.08, 0.41, 0.34])
    ok = [x for x in rows if x["ok"] == "True"]
    t = [kfs[int(x["kf_id"])].t for x in ok]
    b2.plot(t, [100 * float(x["cv_rel_err"]) for x in ok], ".", ms=3, color="tab:blue", label="CV rel. depth error [%]")
    b2.plot(t, [float(x["rmse_px"]) for x in ok], ".", ms=3, color="tab:orange", label="disparity RMSE [px]")
    b2.set_xlabel("time [s]"); b2.grid(alpha=.3); b2.legend(loc="upper left")
    b2.set_title(f"(e) all keyframes: {len(ok)}/{len(rows)} calibrated\nmedian CV depth error "
                 f"{100 * np.median([float(x['cv_rel_err']) for x in ok]):.1f} %")
    fig.savefig(os.path.join(out, "fig2_depth.png"), dpi=220, bbox_inches="tight"); plt.close(fig)


# ------------------------------------------------------------------------------ 3
def fig_loops(ds, res, out, n_examples=2):
    loops = LoopClosureDetector.load_constraints(os.path.join(res, "loops", "loop_constraints.csv"))
    M = dict(np.load(os.path.join(res, "loops", "loop_matches.npz")))
    span = np.array([l["t_j"] - l["t_i"] for l in loops])
    # representative examples: the longest-span loop and a median one
    picks = [int(np.argmax(span)), int(np.argsort(span)[len(span) // 2])][:n_examples]
    fig = plt.figure(figsize=(7.4, 5.0))
    w = ds.cam0.resolution[0]
    for row, li in enumerate(picks):
        lp = loops[li]
        ax = fig.add_axes([0.0, 0.53 - 0.5 * row, 0.70, 0.43])
        ax.imshow(np.hstack([ds.load_image(lp["frame_i"]), ds.load_image(lp["frame_j"])]), cmap="gray")
        m = M[f"{lp['kf_i']}_{lp['kf_j']}"]
        inl = m[:, 4] > 0.5
        for (u0, v0, u1, v1, _), good in zip(m, inl):
            ax.plot([u0, u1 + w], [v0, v1], lw=0.5 if good else 0.4, color="lime" if good else "red",
                    alpha=1 if good else 0.7)
        ax.axis("off")
        ax.set_title(f"({'ab'[row]}) keyframe {lp['kf_i']} (t={lp['t_i']:.1f} s) -> keyframe {lp['kf_j']} "
                     f"(t={lp['t_j']:.1f} s): {lp['n_inliers']}/{lp['n_matches']} inliers (green), "
                     f"RMSE {lp['rmse_px']:.2f} px", fontsize=7.5)
    S = np.load(os.path.join(res, "loops", "orb_score_matrix.npy")).astype(float)
    ax = fig.add_axes([0.73, 0.30, 0.26, 0.62])
    ax.imshow(np.where(S > 0, S, np.nan), cmap="viridis", vmax=np.percentile(S[S > 0], 99))
    ax.scatter([l["kf_j"] for l in loops], [l["kf_i"] for l in loops], s=5, facecolors="none", edgecolors="red", lw=0.6)
    ax.set_xlabel("keyframe j (current)"); ax.set_ylabel("keyframe i (earlier)")
    ax.set_title("(c) ORB retrieval score,\naccepted loops (red), gap >= 15 s", fontsize=7.5)
    ax2 = fig.add_axes([0.76, 0.04, 0.22, 0.17])
    ax2.hist(span, bins=15, color="tab:red", alpha=.7)
    ax2.set_xlabel("loop time span [s]"); ax2.set_ylabel("loops")
    fig.savefig(os.path.join(out, "fig3_loops.png"), dpi=220, bbox_inches="tight"); plt.close(fig)


# ------------------------------------------------------------------------------ 4
def fig_graph(res, out):
    rep = json.load(open(os.path.join(res, "graph", "optimization_report.json")))
    d = np.genfromtxt(os.path.join(res, "graph", "pose_corrections.csv"), delimiter=",", names=True)
    loops = LoopClosureDetector.load_constraints(os.path.join(res, "loops", "loop_constraints.csv"))
    chi = np.genfromtxt(os.path.join(res, "graph", "loop_chi2.csv"), delimiter=",", names=True)
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.2), gridspec_kw={"width_ratios": [2.2, 1, 1]})
    ax[0].plot(d["t"], 100 * d["correction_m"], color="tab:purple", lw=1, label="translation [cm]")
    ax[0].plot(d["t"], d["correction_deg"], color="tab:orange", lw=1, label="rotation [deg]")
    for l in loops:
        ax[0].axvline(l["t_j"], color="tab:red", lw=0.3, alpha=0.5)
    ax[0].set_xlabel("time [s]"); ax[0].grid(alpha=.3); ax[0].legend(loc="upper left")
    ax[0].set_title("(a) pose correction |T_vio^-1 T_opt| (red: loop closed)")
    h = rep["final"]["history"]
    ax[1].semilogy([x["iter"] for x in h], [x["cost"] for x in h], "o-", ms=3, color="tab:green")
    ax[1].set_xlabel("LM iteration"); ax[1].set_title("(b) graph cost (with loops)"); ax[1].grid(alpha=.3, which="both")
    ax[2].hist(np.sqrt(chi["chi2_initial"]), bins=20, alpha=.6, color="tab:green", label="VIO poses")
    ax[2].hist(np.sqrt(chi["chi2_final"]), bins=20, alpha=.6, color="tab:purple", label="optimised")
    ax[2].axvline(3.0, color="k", ls="--", lw=0.8, label="Huber k=3")
    ax[2].set_xlabel("loop Mahalanobis distance"); ax[2].set_title("(c) loop residuals"); ax[2].legend()
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(out, "fig4_graph.png"), dpi=220, bbox_inches="tight"); plt.close(fig)


# ------------------------------------------------------------------------------ 5
def fig_traj(ds, res, out):
    gt = load_ground_truth(ds.root)
    te = TrajectoryEvaluator(gt, (1.0, 10.0))
    R = {}
    for k in ("vio", "optimized"):
        R[k] = te.evaluate(k, *load_poses_csv(os.path.join(res, "graph", f"trajectory_{k}.csv")))
    fig = plt.figure(figsize=(7.4, 3.1))
    a0 = fig.add_axes([0.04, 0.12, 0.33, 0.82])
    g = R["vio"]["p_gt"]
    a0.plot(g[:, 0], g[:, 1], "k", lw=1.0, label="Ground Truth")
    for k, lab in (("vio", "VIO (HW1 EKF)"), ("optimized", "optimised")):
        a0.plot(*R[k]["p_aligned"][:, :2].T, color=COL[k], lw=0.9, label=f"{lab}, ATE {R[k]['metrics']['ATE_RMSE_m']:.3f} m")
    a0.set_aspect("equal"); a0.grid(alpha=.3); a0.set_xlabel("x [m]"); a0.set_ylabel("y [m]")
    a0.set_title("(a) top view after SE(3) alignment"); a0.legend(loc="lower left", bbox_to_anchor=(0, -0.42), fontsize=6.5)
    a1 = fig.add_axes([0.46, 0.12, 0.53, 0.82])
    for k, lab in (("vio", "VIO"), ("optimized", "optimised")):
        a1.plot(R[k]["t"], R[k]["err"], color=COL[k], lw=0.9, label=f"{lab} |e|")
        a1.plot(R[k]["t"], R[k]["running_rmse"], color=COL[k], lw=1.2, ls="--", label=f"{lab} running RMSE")
    a1.set_xlabel("time [s]"); a1.set_ylabel("position error [m]"); a1.grid(alpha=.3); a1.legend(ncol=2)
    a1.set_title("(b) position error vs time (same timestamps, one SE(3) alignment each)")
    fig.savefig(os.path.join(out, "fig5_trajectories.png"), dpi=220, bbox_inches="tight"); plt.close(fig)
    # local accuracy: fraction of 1 s windows in which the optimised relative motion is worse
    stats = {}
    for d in (1.0, 10.0):
        ts = R["vio"]["t"]
        out_ = []
        for k in ("vio", "optimized"):
            pa, pg = R[k]["p_aligned"], R[k]["p_gt"]
            e = []
            for i in range(len(ts)):
                j = int(np.searchsorted(ts, ts[i] + d))
                if j < len(ts) and abs(ts[j] - ts[i] - d) < 0.03:
                    e.append(np.linalg.norm((pa[j] - pa[i]) - (pg[j] - pg[i])))
            out_.append(np.array(e))
        stats[f"{d:g}s_fraction_windows_optimised_worse"] = float(np.mean(out_[1] > out_[0]))
        stats[f"{d:g}s_fraction_windows_optimised_worse_by_1cm"] = float(np.mean(out_[1] > out_[0] + 0.01))
    json.dump(stats, open(os.path.join(res, "evaluation", "local_rpe_windows.json"), "w"), indent=2)
    print("local RPE windows", stats)


# ------------------------------------------------------------------------------ 6
def fig_maps(ds, res, out):
    from slam.ply_io import read_ply
    gt = load_ground_truth(ds.root)
    te = TrajectoryEvaluator(gt, (1.0,))
    maps, align = {}, {"original": "vio", "optimized": "optimized"}
    for n, k in align.items():
        r = te.evaluate(k, *load_poses_csv(os.path.join(res, "graph", f"trajectory_{k}.csv")))
        P = read_ply(os.path.join(res, "maps", f"map_{n}.ply"))[0]
        maps[n] = (r["R_align"] @ P.T).T + r["t_align"]
    from slam.evaluation import MapEvaluator
    gp = gt.p
    ref = MapEvaluator(ds, None, "").load_reference(gp.min(0) - [3, 3, 1.5], gp.max(0) + [3, 3, 2.5])
    rng = np.random.default_rng(0)
    allP = np.vstack(list(maps.values()))
    lo, hi = np.percentile(allP, 0.5, axis=0), np.percentile(allP, 99.5, axis=0)
    z0 = float(np.median(gp[:, 2]))
    fig, ax = plt.subplots(2, 2, figsize=(7.4, 7.0))
    for c, n in enumerate(("original", "optimized")):
        P = maps[n]
        S = P[rng.choice(len(P), min(150000, len(P)), replace=False)]
        a = ax[0, c]
        a.scatter(S[:, 0], S[:, 1], s=0.08, c=S[:, 2], cmap="viridis", vmin=lo[2], vmax=hi[2], linewidths=0)
        a.set_xlim(lo[0], hi[0]); a.set_ylim(lo[1], hi[1]); a.set_aspect("equal")
        a.set_title(f"({'ab'[c]}) {n} map, top view ({len(P) / 1e6:.2f} M points)")
        a = ax[1, c]
        Rs = ref[np.abs(ref[:, 2] - z0) < 0.03]
        Ps = P[np.abs(P[:, 2] - z0) < 0.03]
        a.scatter(Ps[:, 0], Ps[:, 1], s=0.25, c=COL["vio" if n == "original" else "optimized"], linewidths=0,
                  label=f"{n} map")
        a.scatter(Rs[:, 0], Rs[:, 1], s=0.08, c="k", linewidths=0, label="Leica reference scan")
        a.set_xlim(1.5, hi[0]); a.set_ylim(-3.8, 0.5); a.set_aspect("equal"); a.grid(alpha=.3)
        a.set_title(f"({'cd'[c]}) slice z = {z0:.2f} +- 0.03 m (zoom, east walls)")
        a.legend(loc="upper left", markerscale=12, fontsize=6.5)
        for x in (ax[0, c], ax[1, c]):
            x.set_xlabel("x [m]"); x.set_ylabel("y [m]")
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(out, "fig6_maps.png"), dpi=220, bbox_inches="tight"); plt.close(fig)


# ------------------------------------------------------------------------------ 7
def fig_viewer_maps(res, out):
    """3D panel of the viewer screenshots of the original and the optimised map (same viewpoint)."""
    import matplotlib.image as mpimg
    names = [("viewer_3_original_map.png", "(a) original map (VIO poses)"),
             ("viewer_4_optimised_map.png", "(b) optimised map (pose-graph poses)")]
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 3.0))
    for a, (fn, title) in zip(ax, names):
        im = mpimg.imread(os.path.join(res, "media", fn))
        h, w = im.shape[:2]
        a.imshow(im[int(0.13 * h):int(0.86 * h), int(0.02 * w):int(0.55 * w)])
        a.set_title(title); a.axis("off")
    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(out, "fig7_viewer_maps.png"), dpi=220, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    out = os.path.join(args.results, "report_figures")
    os.makedirs(out, exist_ok=True)
    ds = DatasetReader(args.data)
    todo = args.only.split(",") if args.only else ["system", "depth", "loops", "graph", "traj", "maps"]
    if "system" in todo: fig_system(out); print("fig1")
    if "depth" in todo: fig_depth(ds, args.results, args.cache, out); print("fig2")
    if "loops" in todo: fig_loops(ds, args.results, out); print("fig3")
    if "graph" in todo: fig_graph(args.results, out); print("fig4")
    if "traj" in todo: fig_traj(ds, args.results, out); print("fig5")
    if "maps" in todo: fig_maps(ds, args.results, out); print("fig6")
    if "viewer" in todo or not args.only:
        if os.path.isfile(os.path.join(args.results, "media", "viewer_4_optimised_map.png")):
            fig_viewer_maps(args.results, out); print("fig7")
    print("saved to", out)


if __name__ == "__main__":
    main()
