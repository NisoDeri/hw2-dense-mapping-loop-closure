"""
GT-free study of the depth-conversion model (justifies the choice in slam/depth.py).

For every calibrated keyframe, the stereo points of the HW1 front end are split into
5 folds; each model is fitted (RANSAC + LS) on 4 folds and its metric depth is compared with
the held-out stereo depth:  err = |D - Z_stereo| / Z_stereo  (median per keyframe).
No ground truth is used.

Models on the relative network (Depth-Anything-V2-Base, output r = relative inverse depth):
    affine in disparity   d = a r + b          (chosen: matches the affine-invariant training)
    scale-only disparity  d = a r
    quadratic disparity   d = a r^2 + b r + c
    affine in depth       Z = a / r + b
Metric network (Depth-Anything-V2-Metric-Indoor-Base, trained on Hypersim, output metres):
    raw (no calibration), and scale-only  Z = s D_metric

    python scripts/depth_model_study.py --data /path/to/VIO_Homework1_Data --cache cache [--every 4]
Output: results/experiments/depth_model_study.{md,json}
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from slam.depth import DepthConfig, DepthEstimator, StereoDepthCalibrator  # noqa: E402
from slam.keyframes import KeyframeManager  # noqa: E402
from vio.dataset_reader import DatasetReader  # noqa: E402

rng = np.random.default_rng(0)


def fit_robust(X, y, thr, iters=300):
    n, p = X.shape
    best = None
    for _ in range(iters):
        idx = rng.choice(n, p, replace=False)
        try:
            w = np.linalg.solve(X[idx], y[idx])
        except np.linalg.LinAlgError:
            continue
        inl = np.abs(X @ w - y) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    for _ in range(2):
        w = np.linalg.lstsq(X[best], y[best], rcond=None)[0]
        best = np.abs(X @ w - y) < thr
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--every", type=int, default=4, help="metric model on every N-th keyframe")
    ap.add_argument("--metric-model", default="depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf")
    args = ap.parse_args()
    ds = DatasetReader(args.data)
    f, B = ds.rect.K_rect[0, 0], ds.rect.baseline
    kfs = KeyframeManager.load_csv(os.path.join(args.results, "keyframes", "keyframes.csv"))
    feats = pickle.load(open(os.path.join(args.cache, "kf_features.pkl"), "rb"))
    disp = {"affine disparity  d = a r + b (chosen)": lambda r: np.column_stack([r, np.ones_like(r)]),
            "scale-only disparity  d = a r": lambda r: r[:, None],
            "quadratic disparity  d = a r^2 + b r + c": lambda r: np.column_stack([r ** 2, r, np.ones_like(r)])}
    names = list(disp) + ["affine depth  Z = a / r + b", "metric-indoor network, raw [m]",
                          "metric-indoor network, scale-only  Z = s D"]
    per = {n: [] for n in names}
    metric = DepthEstimator(DepthConfig(model=args.metric_model))
    for ft in feats:
        if len(ft.pix3d) < 60:
            continue
        r = StereoDepthCalibrator.sample(np.load(os.path.join(args.cache, "depth", f"r_{ft.kf_id:04d}.npy"))
                                         .astype(np.float32), ft.pix3d)
        Z = ft.pts3d[:, 2]
        d = f * B / Z
        folds = rng.permutation(len(d)) % 5
        errs = {n: [] for n in names}
        use_metric = ft.kf_id % args.every == 0
        if use_metric:
            Dm, _ = metric.predict(ds.load_image(kfs[ft.kf_id].frame_id))
            dm = StereoDepthCalibrator.sample(Dm, ft.pix3d)
            per["metric-indoor network, raw [m]"].append(float(np.median(np.abs(dm - Z) / Z)))
        for k in range(5):
            tr, te = folds != k, folds == k
            for n, fx in disp.items():
                w = fit_robust(fx(r[tr]), d[tr], 1.0)
                dp = fx(r[te]) @ w
                e = np.ones(te.sum())
                ok = dp > 0.5
                e[ok] = np.abs(f * B / dp[ok] - Z[te][ok]) / Z[te][ok]
                errs[n].append(e)
            w = fit_robust(np.column_stack([1 / np.maximum(r[tr], 1e-3), np.ones(tr.sum())]), Z[tr], 0.05)
            Zp = np.column_stack([1 / np.maximum(r[te], 1e-3), np.ones(te.sum())]) @ w
            errs["affine depth  Z = a / r + b"].append(np.abs(Zp - Z[te]) / Z[te])
            if use_metric:
                s = np.median(Z[tr] / dm[tr])
                errs["metric-indoor network, scale-only  Z = s D"].append(np.abs(s * dm[te] - Z[te]) / Z[te])
        for n in names:
            if errs[n]:
                per[n].append(float(np.median(np.concatenate(errs[n]))))
    rows = []
    for n in names:
        v = np.array(per[n])
        rows.append({"model": n, "keyframes": int(len(v)), "median_rel_err": float(np.median(v)),
                     "mean_rel_err": float(np.mean(v)), "p90_rel_err": float(np.percentile(v, 90))})
        print(f"{n:45s} median {100 * np.median(v):6.2f} %  mean {100 * np.mean(v):6.2f} %  "
              f"p90 {100 * np.percentile(v, 90):6.2f} %  ({len(v)} keyframes)")
    out = os.path.join(args.results, "experiments")
    os.makedirs(out, exist_ok=True)
    json.dump(rows, open(os.path.join(out, "depth_model_study.json"), "w"), indent=2)
    with open(os.path.join(out, "depth_model_study.md"), "w") as fh:
        fh.write("# Depth conversion models: 5-fold CV against held-out stereo points (no GT)\n\n"
                 "| model | keyframes | median rel. depth error | mean | 90th percentile |\n|---|---|---|---|---|\n")
        for r_ in rows:
            fh.write(f"| {r_['model']} | {r_['keyframes']} | {100 * r_['median_rel_err']:.2f} % | "
                     f"{100 * r_['mean_rel_err']:.2f} % | {100 * r_['p90_rel_err']:.2f} % |\n")


if __name__ == "__main__":
    main()
