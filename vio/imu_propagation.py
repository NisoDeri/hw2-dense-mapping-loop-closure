"""
IMUPropagation: strapdown inertial integration (IMU lecture, parts 2 and 4).

Navigation state (all in world frame W, z up):
    p   position of the body (IMU) origin              [m]
    v   velocity                                        [m/s]
    R   orientation body -> world  (R_WB)              3x3
    b_a accelerometer bias (body frame)                 [m/s^2]
    b_g gyroscope bias     (body frame)                 [rad/s]

One integration step over dt (IMU lecture slides 38-43):
    w     = w_m - b_g                     bias-corrected angular rate
    f     = f_m - b_a                     bias-corrected specific force
    a_W   = R f + g_W ,  g_W = [0,0,-g]   rotate to world, restore gravity (slide 40)
    p    += v dt + 1/2 a_W dt^2            (slide 43)
    v    += a_W dt                         (slide 42)
    R     = R Exp(w dt)                    (slide 38)
The measurements of two consecutive samples are averaged (mid-point rule), which is
more accurate than using only the first sample of the interval.

Initialisation WITHOUT ground truth (section 1.3):
    * the rig stands still for the first second (verified from the IMU data itself);
    * gyro bias  b_g = mean(w_m) over that second (slide 28);
    * roll/pitch from the mean specific force (gravity direction, slides 30-33);
      yaw is not observable from gravity -> fixed by the world-frame convention;
    * accelerometer bias: one static pose cannot separate bias from tilt (slide 34),
      so only the component along gravity is initialised:  b_a = (|f| - g) * up_B;
    * p = position defined by the world frame, v = 0 (at rest).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .so3 import exp_so3, orthonormalize


@dataclass
class NavState:
    p: np.ndarray
    v: np.ndarray
    R: np.ndarray
    b_a: np.ndarray = field(default_factory=lambda: np.zeros(3))
    b_g: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def copy(self) -> "NavState":
        return NavState(self.p.copy(), self.v.copy(), self.R.copy(), self.b_a.copy(), self.b_g.copy())

    def pose(self) -> np.ndarray:
        T = np.eye(4)
        T[:3, :3] = self.R
        T[:3, 3] = self.p
        return T


def integrate(s: NavState, w_m: np.ndarray, f_m: np.ndarray, dt: float, g: float):
    """One strapdown step. Returns (new_state, w_corrected, f_corrected)."""
    w = w_m - s.b_g
    f = f_m - s.b_a
    a_W = s.R @ f + np.array([0.0, 0.0, -g])
    n = s.copy()
    n.p = s.p + s.v * dt + 0.5 * a_W * dt * dt
    n.v = s.v + a_W * dt
    n.R = orthonormalize(s.R @ exp_so3(w * dt))
    return n, w, f


def initial_nav_state(T_W_B0: np.ndarray, gyro_bias: np.ndarray, accel_mean: np.ndarray,
                      g: float) -> NavState:
    up_B = accel_mean / np.linalg.norm(accel_mean)
    b_a = (np.linalg.norm(accel_mean) - g) * up_B
    return NavState(p=T_W_B0[:3, 3].copy(), v=np.zeros(3), R=T_W_B0[:3, :3].copy(),
                    b_a=b_a, b_g=gyro_bias.copy())


class IMUPropagation:
    """IMU-only dead reckoning (no camera corrections ever)."""

    def __init__(self, state0: NavState, gravity: float = 9.81):
        self.state = state0.copy()
        self.g = gravity
        self._last = None            # (t, w, f) of the last processed sample

    def reset_sample(self, t: float, w: np.ndarray, f: np.ndarray):
        self._last = (float(t), np.asarray(w, float), np.asarray(f, float))

    def propagate(self, ts: np.ndarray, gyro: np.ndarray, accel: np.ndarray):
        """Integrate all given samples (strictly after the last processed one)."""
        for t, w, f in zip(ts, gyro, accel):
            if self._last is None:
                self.reset_sample(t, w, f)
                continue
            t0, w0, f0 = self._last
            dt = float(t) - t0
            if dt <= 0:
                continue
            self.state, _, _ = integrate(self.state, 0.5 * (w0 + w), 0.5 * (f0 + f), dt, self.g)
            self._last = (float(t), w, f)

    def pose(self) -> np.ndarray:
        return self.state.pose()
