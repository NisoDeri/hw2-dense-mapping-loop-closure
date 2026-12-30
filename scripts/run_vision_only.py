"""
Run the stereo visual odometry (vision only) over the sequence and evaluate it.

Usage:
    python scripts/run_vision_only.py --data /path/to/VIO_Homework1_Data [--max-frames N]
Outputs: results/vision_only/{frame_history.csv, vision_trajectory.csv, *.png}
"""
import argparse
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vio.dataset_reader import DatasetReader, invert_se3  # noqa: E402
from vio.frame_state import (FrameState, TrackingStatus, save_frame_history_csv,  # noqa: E402
                             save_trajectory_csv, trajectory_array)
from vio.stereo_vo import StereoVisualOdometry, VOConfig  # noqa: E402
from vio.world_frame import gravity_aligned_world, static_initialisation  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results/vision_only")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="override VOConfig fields, e.g. --set subpixel=False kf_min_inliers=80")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ds = DatasetReader(args.data)
    T_B_C = ds.rect.T_B_C0rect
    T_C_B = invert_se3(T_B_C)

    # world frame from the static IMU period (gravity direction only)
    init = static_initialisation(ds.accel, ds.gyro, ds.imu_calib.rate_hz, 1.0)
    T_W_B0 = gravity_aligned_world(T_B_C, init.up_B)
    T_W_C0 = T_W_B0 @ T_B_C

    cfg = VOConfig()
    for kv in args.set:
        k, v = kv.split("=")
        old = getattr(cfg, k)
        setattr(cfg, k, (v.lower() in ("1", "true", "yes")) if isinstance(old, bool) else type(old)(v))
    print("VOConfig overrides:", args.set or "none")
    vo = StereoVisualOdometry(ds.rect, T_W_C0, cfg)
    n = len(ds) if args.max_frames <= 0 else min(len(ds), args.start + args.max_frames)
    frames = []
    tic = time.time()
    for k in range(args.start, n):
        L, R = ds.load_stereo_pair(k)
        r = vo.process(L, R)
        fs = FrameState(frame_id=k, timestamp_ns=int(ds.frame_timestamps[k]), t=ds.frame_time(k),
                        pose_vision=vo.T_W_C @ T_C_B,
                        tracking_status=(TrackingStatus.INIT if k == args.start else
                                         TrackingStatus.OK if r.success else TrackingStatus.LOST),
                        num_orb_features=r.num_features, num_matches=r.num_candidates,
                        num_pnp_inliers=r.num_inliers)
        fs.extra.update(num_stereo=r.num_stereo, reproj_rmse=r.reproj_rmse, msg=r.message)
        frames.append(fs)
        if k % 250 == 0:
            p = fs.position("vision")
            print(f"[{k:4d}] t={fs.t:6.2f}s  feat={r.num_features:4d} stereo={r.num_stereo:4d} "
                  f"cand={r.num_candidates:4d} inl={r.num_inliers:4d} rmse={r.reproj_rmse:.2f}px  "
                  f"pos={np.round(p, 2)}  {r.message}", flush=True)
    dt = time.time() - tic
    print(f"\nprocessed {len(frames)} frames in {dt:.1f}s ({1000*dt/len(frames):.1f} ms/frame)")

    print(f"keyframes created: {vo.num_keyframes}")
    lost = sum(f.tracking_status == TrackingStatus.LOST for f in frames)
    print(f"successful frames: {100*(1-lost/len(frames)):.1f}%  (lost {lost})")
    for key, name in (("num_orb_features", "ORB features"), ("num_stereo", "stereo 3D points"),
                      ("num_matches", "temporal candidates"), ("num_pnp_inliers", "PnP inliers")):
        vals = [getattr(f, key) if hasattr(f, key) else f.extra[key] for f in frames[1:]]
        print(f"  {name:20s}: mean {np.mean(vals):7.1f}  min {np.min(vals):5d}")

    save_frame_history_csv(frames, os.path.join(args.out, "frame_history.csv"))
    save_trajectory_csv(frames, "vision", os.path.join(args.out, "vision_trajectory.csv"))

    if args.no_eval:
        return
    from vio.evaluation import evaluate_trajectory, load_ground_truth  # evaluation only
    gt = load_ground_truth(ds.root)
    ts_ns = np.array([f.timestamp_ns for f in frames])
    ev = evaluate_trajectory("vision", ts_ns, [f.t for f in frames],
                             np.array([f.pose_vision for f in frames]), gt)
    print(f"\nVision-only ATE RMSE: {ev.ate_rmse:.3f} m   max err {ev.err.max():.3f} m   "
          f"mean rot err {ev.rot_err_deg.mean():.2f} deg   path length GT "
          f"{np.sum(np.linalg.norm(np.diff(ev.p_gt, axis=0), axis=1)):.1f} m")

    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    ax[0].plot(ev.p_gt[:, 0], ev.p_gt[:, 1], "k", lw=1.2, label="Ground Truth")
    ax[0].plot(ev.p_est_aligned[:, 0], ev.p_est_aligned[:, 1], "tab:blue", lw=1, label="Vision-only")
    ax[0].set_aspect("equal"); ax[0].set_xlabel("x [m]"); ax[0].set_ylabel("y [m]")
    ax[0].set_title("Top view (XY) after SE(3) alignment"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(ev.t, ev.err, label="|error|")
    for i, c in enumerate("xyz"):
        ax[1].plot(ev.t, ev.err_xyz[:, i], lw=.7, label=f"e_{c}")
    ax[1].plot(ev.t, ev.running_rmse, "k--", label="running RMSE")
    ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("[m]"); ax[1].grid(alpha=.3); ax[1].legend()
    ax[1].set_title(f"Vision-only position error (ATE RMSE {ev.ate_rmse:.3f} m)")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "vision_only_eval.png"), dpi=110)


if __name__ == "__main__":
    main()
