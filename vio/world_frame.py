"""
World-frame definition and static initialisation (no ground truth used).

World frame W (assignment section 3):
    * origin    = position of the (rectified) cam0 optical centre at the first frame
    * z axis    = "up", opposite to gravity, estimated from the accelerometer while
                  the rig is still at the start of the sequence
    * x axis    = horizontal projection of the first camera viewing direction
    * y axis    = z x x   (right-handed)

Why gravity-aligned:  a z-up frame makes the 3D viewer intuitive, and the IMU / fusion
estimators need the gravity vector g_W = [0, 0, -9.81] in a known frame.  The vision-only
estimator uses this frame only as its fixed starting orientation (a convention); it never
receives IMU corrections afterwards.

At rest the accelerometer measures the specific force  f_B = R_BW (a_W - g_W) = -R_BW g_W,
i.e. a vector of length |g| pointing UP, expressed in the body frame (IMU lecture, slide 52).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GRAVITY = 9.81


@dataclass
class StaticInit:
    up_B: np.ndarray            # unit "up" vector in body frame
    gravity_norm: float         # measured |f| at rest  [m/s^2]
    gyro_bias: np.ndarray       # mean gyro at rest     [rad/s]
    accel_mean: np.ndarray      # mean specific force   [m/s^2]
    n_samples: int


def static_initialisation(accel: np.ndarray, gyro: np.ndarray, rate_hz: float,
                          duration_s: float = 1.0) -> StaticInit:
    """Average the first `duration_s` seconds of IMU data (rig standing still)."""
    n = max(1, int(round(rate_hz * duration_s)))
    a = accel[:n].mean(axis=0)
    w = gyro[:n].mean(axis=0)
    return StaticInit(up_B=a / np.linalg.norm(a), gravity_norm=float(np.linalg.norm(a)),
                      gyro_bias=w, accel_mean=a, n_samples=n)


def gravity_aligned_world(T_B_C: np.ndarray, up_B: np.ndarray) -> np.ndarray:
    """Return T_W_B0, the body pose at the first frame in the world frame W."""
    z_B = up_B / np.linalg.norm(up_B)                 # W z-axis expressed in B
    view_B = T_B_C[:3, 2]                             # camera optical axis in B
    x_B = view_B - np.dot(view_B, z_B) * z_B          # remove vertical component
    x_B /= np.linalg.norm(x_B)
    y_B = np.cross(z_B, x_B)
    R_W_B = np.vstack([x_B, y_B, z_B])                # rows = W axes expressed in B
    # Camera centre must be at the origin:  p_W_C = R_W_B t_B_C + p_W_B = 0
    T = np.eye(4)
    T[:3, :3] = R_W_B
    T[:3, 3] = -R_W_B @ T_B_C[:3, 3]
    return T
