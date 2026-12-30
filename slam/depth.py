"""
DepthEstimator + StereoDepthCalibrator: AI monocular depth made metric with the stereo rig
(assignment section 1.2).

Model
-----
Depth Anything V2 (Yang et al., NeurIPS 2024), pretrained, no training. Default checkpoint
"depth-anything/Depth-Anything-V2-Base-hf" (97.5 M parameters, DINOv2-B encoder + DPT head,
Apache-2.0 licence) loaded with Hugging Face `transformers`.

  input   : the RECTIFIED cam0 image (752x480, 8-bit grey) replicated to 3 channels,
            resized with bicubic interpolation keeping the aspect ratio so that the short
            side is 518 px and both sides are multiples of 14 (ViT patch size) -> 812x518,
            scaled to [0,1] and normalised with the ImageNet mean/std.
  output  : a RELATIVE INVERSE-DEPTH (disparity-like) map, affine-invariant: the network
            was trained with a scale-and-shift-invariant loss on disparity, so
                 r(u,v) ~ s * (1 / Z(u,v)) + t        with an unknown s > 0, t per image.
            Larger r = closer. It is NOT metric depth. We upsample it bilinearly back to
            the 752x480 rectified image, so the rectified intrinsics K_rect apply.

Metric calibration (no ground truth)
------------------------------------
The rectified stereo pair gives metric disparities d = f B / Z at the ORB stereo matches
of the HW1 front end (sub-pixel refined, ratio/Hamming/epipolar checks, 0.3-8 m).
Because r is affine in inverse depth, we fit per keyframe
        d_stereo  ~=  a * r + b          (a > 0)          [pixels]
with RANSAC (2-point minimal sets, inlier threshold `ransac_thresh_px`) followed by a
least-squares refit on the inliers. The metric depth of every pixel is then
        D(u,v) = f B / (a r(u,v) + b).
Quality per keyframe: inlier ratio, disparity RMSE and a 5-fold cross-validated relative
depth error against held-out stereo points (calibration.csv).

Invalid-depth filtering (DenseMapper uses the returned mask)
  * calibrated disparity a r + b must be > f B / max_depth  (also removes negatives)
  * min_depth <= D <= max_depth
  * uncertainty cut: sigma_D / D = D sigma_d / (f B) <= max_rel_depth_std, with sigma_d the
    robust (MAD) disparity residual of the keyframe's fit  -> per-keyframe depth limit
  * flying pixels at depth discontinuities: max |log D(p) - log D(q)| over the 4-neighbours
    <= edge_log_threshold
  * image border of `border_px` pixels
  * keyframes whose calibration failed (too few points / inliers) are skipped
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class DepthConfig:
    model: str = "depth-anything/Depth-Anything-V2-Base-hf"
    device: str = "auto"                 # auto | cuda | cpu
    input_short_side: int = 518
    # calibration
    ransac_thresh_px: float = 1.0
    ransac_iterations: int = 300
    min_calib_points: int = 60
    min_inlier_ratio: float = 0.5
    # filtering
    min_depth: float = 0.3
    max_depth: float = 6.0
    max_rel_depth_std: float = 0.10
    edge_log_threshold: float = 0.05
    border_px: int = 8
    pixel_stride: int = 3


# ============================================================================ network
class DepthEstimator:
    """Wraps the pretrained network. predict() returns the relative inverse depth at the
    input resolution and a global image descriptor (DINOv2 CLS + mean patch token of the
    encoder's last layer) that the loop-closure detector can use for learned retrieval."""

    def __init__(self, cfg: DepthConfig = None):
        import torch
        from transformers import AutoModelForDepthEstimation
        self.cfg = cfg or DepthConfig()
        self.torch = torch
        dev = self.cfg.device
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = dev
        self.model = AutoModelForDepthEstimation.from_pretrained(self.cfg.model).to(dev).eval()
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)

    def _preprocess(self, gray: np.ndarray):
        h, w = gray.shape
        s = self.cfg.input_short_side / min(h, w)
        nh = int(round(h * s / 14.0)) * 14
        nw = int(round(w * s / 14.0)) * 14
        img = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
        rgb = np.repeat(img[..., None], 3, axis=2)
        rgb = (rgb - self.mean) / self.std
        x = self.torch.from_numpy(rgb.transpose(2, 0, 1)[None].copy()).to(self.device)
        return x, (nh, nw)

    def predict(self, gray: np.ndarray):
        torch = self.torch
        x, _ = self._preprocess(gray)
        with torch.no_grad():
            out = self.model(pixel_values=x, output_hidden_states=True)
            pred = out.predicted_depth                      # (1, nh, nw) relative inverse depth
            pred = torch.nn.functional.interpolate(pred[:, None], size=gray.shape, mode="bilinear",
                                                   align_corners=False)[0, 0]
            hs = out.hidden_states[-1][0]                   # (1+N, C) last encoder layer
            desc = torch.cat([hs[0], hs[1:].mean(0)])
            desc = desc / desc.norm()
        return pred.float().cpu().numpy(), desc.float().cpu().numpy()


# ======================================================================= calibration
@dataclass
class DepthCalibration:
    ok: bool
    a: float = float("nan")              # d = a r + b   [px per unit of r]
    b: float = float("nan")              # [px]
    n_points: int = 0
    n_inliers: int = 0
    rmse_px: float = float("nan")        # disparity RMSE on inliers
    sigma_d_px: float = float("nan")     # robust (MAD) disparity residual, all points
    cv_rel_err: float = float("nan")     # 5-fold CV median |D - Z_stereo| / Z_stereo
    z_limit: float = float("nan")        # per-keyframe max depth from the uncertainty cut
    message: str = ""


class StereoDepthCalibrator:
    def __init__(self, f: float, baseline: float, cfg: DepthConfig = None, seed: int = 0):
        self.f, self.B = float(f), float(baseline)
        self.cfg = cfg or DepthConfig()
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def sample(r: np.ndarray, pix: np.ndarray) -> np.ndarray:
        """Bilinear sampling of the network map at sub-pixel locations (N,2)=(u,v)."""
        m = cv2.remap(r.astype(np.float32), pix[:, 0].astype(np.float32).reshape(-1, 1),
                      pix[:, 1].astype(np.float32).reshape(-1, 1), cv2.INTER_LINEAR)
        return m.ravel().astype(np.float64)

    def _ransac(self, r, d):
        c = self.cfg
        n = len(r)
        best = None
        for _ in range(c.ransac_iterations):
            i, j = self.rng.choice(n, 2, replace=False)
            if abs(r[i] - r[j]) < 1e-6:
                continue
            a = (d[i] - d[j]) / (r[i] - r[j])
            if a <= 0:
                continue
            b = d[i] - a * r[i]
            inl = np.abs(a * r + b - d) < c.ransac_thresh_px
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < 2:
            return None
        for _ in range(2):                                  # LS refit on inliers, re-select
            A = np.column_stack([r[best], np.ones(best.sum())])
            a, b = np.linalg.lstsq(A, d[best], rcond=None)[0]
            new = np.abs(a * r + b - d) < c.ransac_thresh_px
            if new.sum() < 2:
                break
            best = new
        return float(a), float(b), best

    def fit(self, r_map: np.ndarray, pix: np.ndarray, Z_stereo: np.ndarray) -> DepthCalibration:
        c = self.cfg
        r = self.sample(r_map, pix)
        d = self.f * self.B / Z_stereo
        n = len(d)
        if n < c.min_calib_points:
            return DepthCalibration(False, n_points=n, message="too few stereo points")
        res = self._ransac(r, d)
        if res is None:
            return DepthCalibration(False, n_points=n, message="RANSAC failed")
        a, b, inl = res
        if a <= 0 or inl.mean() < c.min_inlier_ratio:
            return DepthCalibration(False, a, b, n, int(inl.sum()), message="too few inliers / a<=0")
        resid = a * r + b - d
        rmse = float(np.sqrt(np.mean(resid[inl] ** 2)))
        sigma_d = float(1.4826 * np.median(np.abs(resid - np.median(resid))))
        # 5-fold cross validation of the metric depth on held-out stereo points
        folds = self.rng.permutation(n) % 5
        errs = []
        for k in range(5):
            tr, te = folds != k, folds == k
            rr = self._ransac(r[tr], d[tr])
            if rr is None:
                continue
            ak, bk, _ = rr
            dz = ak * r[te] + bk
            ok = dz > 0
            Zp = self.f * self.B / dz[ok]
            errs.append(np.abs(Zp - Z_stereo[te][ok]) / Z_stereo[te][ok])
        cv = float(np.median(np.concatenate(errs))) if errs else float("nan")
        z_lim = min(c.max_depth, c.max_rel_depth_std * self.f * self.B / max(sigma_d, 1e-3))
        return DepthCalibration(True, a, b, n, int(inl.sum()), rmse, sigma_d, cv, z_lim, "ok")

    # ------------------------------------------------------------------ metric
    def metric_depth(self, r_map: np.ndarray, cal: DepthCalibration):
        """Metric depth map D [m] and validity mask (all filters of the module docstring)."""
        c = self.cfg
        dcal = cal.a * r_map.astype(np.float64) + cal.b
        valid = dcal > self.f * self.B / c.max_depth
        D = np.where(valid, self.f * self.B / np.maximum(dcal, 1e-6), 0.0)
        valid &= (D >= c.min_depth) & (D <= min(c.max_depth, cal.z_limit))
        # flying pixels: large log-depth jump to any 4-neighbour
        logD = np.log(np.maximum(D, 1e-3))
        jump = np.zeros_like(logD)
        jump[:, 1:] = np.maximum(jump[:, 1:], np.abs(np.diff(logD, axis=1)))
        jump[:, :-1] = np.maximum(jump[:, :-1], np.abs(np.diff(logD, axis=1)))
        jump[1:, :] = np.maximum(jump[1:, :], np.abs(np.diff(logD, axis=0)))
        jump[:-1, :] = np.maximum(jump[:-1, :], np.abs(np.diff(logD, axis=0)))
        valid &= jump <= c.edge_log_threshold
        bp = c.border_px
        if bp > 0:
            valid[:bp, :] = valid[-bp:, :] = False
            valid[:, :bp] = valid[:, -bp:] = False
        return D.astype(np.float32), valid
