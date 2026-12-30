"""
Step 1 check: load the dataset, verify synchronisation, and visualise the raw data.

Usage:
    python scripts/step1_inspect_dataset.py --data /path/to/VIO_Homework1_Data
Outputs go to results/step1/.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vio.dataset_reader import DatasetReader  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset folder (contains mav0/)")
    ap.add_argument("--out", default="results/step1")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    ds = DatasetReader(args.data)
    print(ds.summary())

    # ---- 1. Synchronisation: how many IMU samples fall between consecutive frames?
    counts = []
    for k in range(1, len(ds)):
        t, _, _ = ds.imu_between(ds.frame_timestamps[k - 1], ds.frame_timestamps[k])
        counts.append(len(t))
    counts = np.array(counts)
    exact = np.isin(ds.frame_timestamps, ds.imu_timestamps).mean() * 100
    print(f"\nIMU samples per frame interval: mean {counts.mean():.2f}, "
          f"min {counts.min()}, max {counts.max()}")
    print(f"Frames whose timestamp equals an IMU timestamp exactly: {exact:.1f}%")
    print(f"IMU starts {(ds.frame_timestamps[0]-ds.imu_timestamps[0])*1e-9:+.4f} s before first frame")

    # ---- 2. Gravity check on the first second (the platform is at rest)
    n_static = int(ds.imu_calib.rate_hz * 1.0)
    a_mean = ds.accel[:n_static].mean(axis=0)
    w_mean = ds.gyro[:n_static].mean(axis=0)
    print(f"\nFirst 1 s mean accel  [m/s^2]: {np.round(a_mean, 3)}  |a| = {np.linalg.norm(a_mean):.3f}")
    print(f"First 1 s mean gyro   [rad/s]: {np.round(w_mean, 4)}")
    print(f"First 1 s accel std   [m/s^2]: {np.round(ds.accel[:n_static].std(axis=0), 3)}")

    # ---- 3. Extrinsics: where are the cameras relative to the IMU/body?
    for cam in (ds.cam0, ds.cam1):
        print(f"{cam.name} position in body frame [m]: {np.round(cam.T_BC[:3, 3], 4)}")

    # ---- Figure A: IMU signals
    t = ds.to_seconds(ds.imu_timestamps)
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for i, c in enumerate("xyz"):
        ax[0].plot(t, ds.gyro[:, i], lw=0.6, label=f"ω_{c}")
        ax[1].plot(t, ds.accel[:, i], lw=0.6, label=f"a_{c}")
    ax[1].plot(t, np.linalg.norm(ds.accel, axis=1), "k", lw=0.6, label="|a|")
    ax[0].set_ylabel("gyro [rad/s]"); ax[1].set_ylabel("accel [m/s²]"); ax[1].set_xlabel("time [s]")
    for a in ax:
        a.legend(loc="upper right", ncol=4); a.grid(alpha=0.3)
    ax[0].set_title("Raw IMU measurements (IMU/body frame)")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "imu_signals.png"), dpi=120)

    # ---- Figure B: raw vs rectified stereo pair with horizontal lines
    k = 300
    raw0, raw1 = ds.load_stereo_pair(k, rectified=False)
    r0, r1 = ds.load_stereo_pair(k, rectified=True)
    def with_lines(a, b):
        im = cv2.cvtColor(np.hstack([a, b]), cv2.COLOR_GRAY2BGR)
        for v in range(20, im.shape[0], 40):
            cv2.line(im, (0, v), (im.shape[1] - 1, v), (0, 255, 0), 1)
        return im[:, :, ::-1]
    fig, ax = plt.subplots(2, 1, figsize=(12, 8))
    ax[0].imshow(with_lines(raw0, raw1)); ax[0].set_title("Raw cam0 | cam1 (distorted, not row-aligned)")
    ax[1].imshow(with_lines(r0, r1)); ax[1].set_title("Rectified cam0 | cam1 (same point -> same row)")
    for a in ax:
        a.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "stereo_rectification.png"), dpi=110)
    print(f"\nFigures saved to {args.out}/")


if __name__ == "__main__":
    main()
