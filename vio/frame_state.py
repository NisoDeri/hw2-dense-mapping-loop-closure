"""
FrameState: per-frame record of the estimation process (assignment section 1.5).

One FrameState per processed stereo frame. It holds the three estimated trajectories
(vision-only, IMU-only, fusion) so the viewer can show them synchronously, plus the
processing status shown in the viewer status line and used for the evaluation.

Poses are stored as 4x4 homogeneous matrices T_W_B (body -> world).
Ground truth is intentionally NOT stored here (it belongs to the evaluator only).
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional

import numpy as np
from scipy.spatial.transform import Rotation


class TrackingStatus(str, Enum):
    INIT = "INIT"    # first frame: world frame defined, no motion estimate yet
    OK = "OK"        # PnP succeeded with enough inliers
    LOST = "LOST"    # visual odometry failed on this frame (no visual update)


TRAJECTORIES = ("vision", "imu", "fusion")


@dataclass
class FrameState:
    frame_id: int
    timestamp_ns: int
    t: float                                   # seconds since dataset start

    pose_vision: Optional[np.ndarray] = None   # 4x4 T_W_B from vision only
    pose_imu: Optional[np.ndarray] = None      # 4x4 T_W_B from IMU only
    pose_fusion: Optional[np.ndarray] = None   # 4x4 T_W_B from the Kalman filter

    tracking_status: TrackingStatus = TrackingStatus.INIT
    num_orb_features: int = 0                  # ORB keypoints detected in cam0
    num_matches: int = 0                       # valid ORB/Hamming matches after filtering
    num_pnp_inliers: int = 0                   # RANSAC inliers of PnP
    visual_update: bool = False                # did the EKF apply a camera update?

    extra: dict = field(default_factory=dict)  # optional diagnostics (e.g. trace(P))

    # ------------------------------------------------------------------ helpers
    def pose(self, name: str) -> Optional[np.ndarray]:
        return getattr(self, f"pose_{name}")

    def position(self, name: str) -> Optional[np.ndarray]:
        T = self.pose(name)
        return None if T is None else T[:3, 3].copy()

    @property
    def success(self) -> bool:
        return self.tracking_status in (TrackingStatus.OK, TrackingStatus.INIT)


# --------------------------------------------------------------------------
# CSV export
# --------------------------------------------------------------------------
def _pose_to_row(T: Optional[np.ndarray]) -> list:
    """4x4 -> [x, y, z, qw, qx, qy, qz]  (NaN if missing)."""
    if T is None:
        return [float("nan")] * 7
    qx, qy, qz, qw = Rotation.from_matrix(T[:3, :3]).as_quat()  # scipy order: x,y,z,w
    return [*T[:3, 3].tolist(), qw, qx, qy, qz]


def save_frame_history_csv(frames: List[FrameState], path: str) -> None:
    """All frames, all trajectories and status fields in one CSV."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    header = ["frame_id", "timestamp_ns", "t", "tracking_status", "num_orb_features",
              "num_matches", "num_pnp_inliers", "visual_update"]
    for name in TRAJECTORIES:
        header += [f"{name}_{c}" for c in ("x", "y", "z", "qw", "qx", "qy", "qz")]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for fs in frames:
            row = [fs.frame_id, fs.timestamp_ns, f"{fs.t:.6f}", fs.tracking_status.value,
                   fs.num_orb_features, fs.num_matches, fs.num_pnp_inliers, int(fs.visual_update)]
            for name in TRAJECTORIES:
                row += _pose_to_row(fs.pose(name))
            w.writerow(row)


def save_trajectory_csv(frames: List[FrameState], name: str, path: str) -> None:
    """One trajectory: timestamp_ns, t, x, y, z, qw, qx, qy, qz."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp_ns", "t", "x", "y", "z", "qw", "qx", "qy", "qz"])
        for fs in frames:
            T = fs.pose(name)
            if T is not None:
                w.writerow([fs.timestamp_ns, f"{fs.t:.6f}", *_pose_to_row(T)])


def trajectory_array(frames: List[FrameState], name: str):
    """Return (t [N], positions [N,3], rotations [N,3,3]) for frames that have this pose."""
    ts, ps, Rs = [], [], []
    for fs in frames:
        T = fs.pose(name)
        if T is not None:
            ts.append(fs.t); ps.append(T[:3, 3]); Rs.append(T[:3, :3])
    return np.array(ts), np.array(ps).reshape(-1, 3), np.array(Rs).reshape(-1, 3, 3)


def load_frame_history_csv(path: str) -> List[FrameState]:
    """Read back a frame_history.csv written by save_frame_history_csv."""
    frames = []
    with open(path, "r") as f:
        for row in csv.DictReader(f):
            fs = FrameState(frame_id=int(row["frame_id"]), timestamp_ns=int(row["timestamp_ns"]),
                            t=float(row["t"]), tracking_status=TrackingStatus(row["tracking_status"]),
                            num_orb_features=int(row["num_orb_features"]), num_matches=int(row["num_matches"]),
                            num_pnp_inliers=int(row["num_pnp_inliers"]), visual_update=bool(int(row["visual_update"])))
            for name in TRAJECTORIES:
                v = [float(row[f"{name}_{c}"]) for c in ("x", "y", "z", "qw", "qx", "qy", "qz")]
                if not np.isnan(v[0]):
                    T = np.eye(4)
                    T[:3, :3] = Rotation.from_quat([v[4], v[5], v[6], v[3]]).as_matrix()
                    T[:3, 3] = v[:3]
                    setattr(fs, f"pose_{name}", T)
            frames.append(fs)
    return frames
