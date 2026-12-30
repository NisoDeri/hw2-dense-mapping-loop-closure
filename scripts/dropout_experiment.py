"""
Experiment: what happens to the fusion estimate when camera updates disappear?
(IMU lecture, slide 88: "What if camera measurements disappear? Which covariance terms
increase and why?")

The EKF receives NO visual update inside the given windows; it keeps predicting with the
IMU (with the biases it has estimated so far). We measure how far the fusion estimate
moves away from the normal run by the end of each outage, and the growth of the filter's
own position uncertainty sigma_p. No ground truth is needed.

Usage:
    python scripts/dropout_experiment.py --data <dataset> [--windows 30:31 60:62 90:95]
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vio.config import load_config  # noqa: E402
from vio.dataset_reader import DatasetReader  # noqa: E402
from vio.frame_state import load_frame_history_csv  # noqa: E402
from vio.pipeline import VIOPipeline  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--baseline", default="results/frame_history.csv",
                    help="frame history of the normal run (for comparison)")
    ap.add_argument("--windows", nargs="*", default=["30:31", "60:62", "90:95"])
    ap.add_argument("--out", default="results/experiments/camera_dropout")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    wins = [tuple(float(x) for x in w.split(":")) for w in args.windows]

    cfg = load_config(None, [])
    cfg["experiment"] = {"camera_dropout": [list(w) for w in wins]}
    ds = DatasetReader(args.data)
    last = int(np.searchsorted(ds.frame_timestamps, ds.t_origin_ns + int((max(b for _, b in wins) + 1.0) * 1e9)))
    pipe = VIOPipeline(ds, cfg)
    while pipe.k < min(last, len(ds)):
        pipe.step()
    frames = pipe.frames
    base = load_frame_history_csv(args.baseline)[:len(frames)]

    t = np.array([f.t for f in frames])
    sig = np.array([np.linalg.norm(f.extra["sigma_p"]) for f in frames])
    p_drop = np.array([f.position("fusion") for f in frames])
    p_base = np.array([f.position("fusion") for f in base])

    # extra error = distance between the fusion estimate with the outage and the fusion
    # estimate of the normal run, at the end of each outage
    rows = []
    for a, b in wins:
        ia = int(np.searchsorted(t, a)) - 1          # last frame with a camera update
        ib = int(np.searchsorted(t, b)) - 1          # last frame inside the outage
        gap = np.linalg.norm(p_drop[ib] - p_base[ib])
        rows.append({"window_s": [a, b], "duration_s": b - a,
                     "position_gap_vs_normal_run_m": float(gap),
                     "sigma_p_before_m": float(sig[ia]), "sigma_p_at_end_m": float(sig[ib])})
    with open(os.path.join(args.out, "dropout_results.json"), "w") as f:
        json.dump(rows, f, indent=2)
    for r in rows:
        print(f"outage {r['window_s'][0]:5.1f}-{r['window_s'][1]:5.1f} s ({r['duration_s']:.1f} s): "
              f"fusion drifts {100*r['position_gap_vs_normal_run_m']:.1f} cm from the normal run; "
              f"EKF sigma_p {100*r['sigma_p_before_m']:.1f} -> {100*r['sigma_p_at_end_m']:.1f} cm")

    fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    ax[0].plot(t, np.linalg.norm(p_drop - p_base, axis=1) * 100, "tab:green")
    ax[0].set_ylabel("fusion gap to normal run [cm]")
    ax[1].plot(t, sig * 100, "tab:purple"); ax[1].set_ylabel("EKF |sigma_p| [cm]")
    ax[1].set_yscale("log"); ax[1].set_xlabel("time [s]")
    for a in ax:
        for w0, w1 in wins:
            a.axvspan(w0, w1, color="0.85")
        a.grid(alpha=.3)
    ax[0].set_title("Simulated camera outages (grey): IMU-only prediction inside the EKF")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "camera_dropout.png"), dpi=120)
    print("saved", args.out)


if __name__ == "__main__":
    main()
