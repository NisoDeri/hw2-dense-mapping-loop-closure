"""
KeyframeManager: motion/time-based keyframe selection on the VIO trajectory (section 1.1).

Criterion (documented, GT-free; evaluated on the Fusion (EKF) body poses T_WB of HW1):
    a frame becomes a new keyframe if visual tracking succeeded on it AND
        * it moved >= max_translation_m from the last keyframe, OR
        * it rotated >= max_rotation_deg from the last keyframe, OR
        * >= max_interval_s passed since the last keyframe (temporal fallback, e.g. hovering).
The first frame is always keyframe 0.

Every keyframe keeps its frame index, image timestamp (int64 ns) and the VIO pose, so the
mapping keyframe-id <-> image timestamp <-> trajectory pose is explicit (keyframes.csv).
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from typing import List

import numpy as np
from scipy.spatial.transform import Rotation

from .se3 import pose_distance


@dataclass
class KeyframeConfig:
    max_translation_m: float = 0.30
    max_rotation_deg: float = 15.0
    max_interval_s: float = 2.0
    require_tracking: bool = True


@dataclass
class Keyframe:
    kf_id: int
    frame_id: int
    timestamp_ns: int
    t: float
    T_WB: np.ndarray          # VIO (fusion) body pose at selection time
    reason: str


class KeyframeManager:
    def __init__(self, cfg: KeyframeConfig = None):
        self.cfg = cfg or KeyframeConfig()
        self.keyframes: List[Keyframe] = []

    def select(self, frames) -> List[Keyframe]:
        """frames: list of vio.frame_state.FrameState (pose_fusion used)."""
        c = self.cfg
        self.keyframes = []
        last = None
        for fs in frames:
            T = fs.pose_fusion
            if T is None:
                continue
            if last is None:
                reason = "first frame"
            else:
                if c.require_tracking and not fs.success:
                    continue
                dt = fs.t - last.t
                dp, dr = pose_distance(last.T_WB, T)
                if dp >= c.max_translation_m:
                    reason = f"translation {dp:.2f} m"
                elif dr >= c.max_rotation_deg:
                    reason = f"rotation {dr:.1f} deg"
                elif dt >= c.max_interval_s:
                    reason = f"time {dt:.1f} s"
                else:
                    continue
            last = Keyframe(len(self.keyframes), fs.frame_id, fs.timestamp_ns, fs.t, T.copy(), reason)
            self.keyframes.append(last)
        return self.keyframes

    # ------------------------------------------------------------------- io
    @staticmethod
    def save_csv(kfs: List[Keyframe], path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["kf_id", "frame_id", "timestamp_ns", "t", "x", "y", "z", "qw", "qx", "qy", "qz", "reason"])
            for k in kfs:
                qx, qy, qz, qw = Rotation.from_matrix(k.T_WB[:3, :3]).as_quat()
                w.writerow([k.kf_id, k.frame_id, k.timestamp_ns, f"{k.t:.6f}", *k.T_WB[:3, 3], qw, qx, qy, qz, k.reason])

    @staticmethod
    def load_csv(path: str) -> List[Keyframe]:
        out = []
        with open(path, "r") as f:
            for r in csv.DictReader(f):
                T = np.eye(4)
                T[:3, :3] = Rotation.from_quat([float(r["qx"]), float(r["qy"]), float(r["qz"]), float(r["qw"])]).as_matrix()
                T[:3, 3] = [float(r["x"]), float(r["y"]), float(r["z"])]
                out.append(Keyframe(int(r["kf_id"]), int(r["frame_id"]), int(r["timestamp_ns"]), float(r["t"]), T, r["reason"]))
        return out

    @staticmethod
    def stats(kfs: List[Keyframe]) -> dict:
        reasons = {}
        for k in kfs[1:]:
            key = k.reason.split()[0]
            reasons[key] = reasons.get(key, 0) + 1
        gaps = np.diff([k.t for k in kfs]) if len(kfs) > 1 else np.zeros(1)
        return {"num_keyframes": len(kfs), "reasons": reasons,
                "mean_interval_s": float(gaps.mean()), "max_interval_s": float(gaps.max())}
