"""
KalmanFusion: loosely-coupled visual-inertial EKF (error-state formulation).

Course mapping
--------------
* Prediction  x^- = F x^+ + B u ,  P^- = F P F^T + Q    (Kalman Part 2, IMU lecture slides 50-56)
  - the IMU is the INPUT u of the motion model (IMU-prediction lecture, "Method B")
  - Q = G R_a G^T with G = [1/2 dt^2 ; dt] for position/velocity (IMU lecture slide 56)
* Update      S = H P H^T + R ,  K = P H^T S^-1 ,  x += K (z - h(x)),
              P = (I-KH) P (I-KH)^T + K R K^T   (Joseph form, IMU lecture slide 82)
* EKF: the motion model is nonlinear in the orientation, so F is the JACOBIAN of the
  motion model, evaluated at the current estimate (EKF lecture: Taylor linearisation).

State
-----
Nominal (full) state : p, v, R (body->world), b_a, b_g        (see imu_propagation.py)
Error state (15)     : dx = [dp, dv, dtheta, db_a, db_g]
    true = nominal "+" error :  p+dp, v+dv, R Exp(dtheta), b_a+db_a, b_g+db_g
The orientation error is a small rotation vector, so all Kalman algebra is on a
plain 15-vector even though R itself is a 3x3 rotation matrix.

Error-state Jacobian (continuous time, A), with w = w_m - b_g, f = f_m - b_a:
    d(dp)/dt     = dv
    d(dv)/dt     = -R [f]x dtheta - R db_a        - R n_a
    d(dtheta)/dt = -[w]x dtheta  - db_g           - n_g
    d(db_a)/dt   =  n_ba ,   d(db_g)/dt = n_bg   (random walks)
Discrete: F = I + A dt.

Camera measurement (loose coupling)
-----------------------------------
The stereo VO delivers a metric body pose T_W_B^vo (camera pose converted with the
extrinsics). Measurement z = (p^vo, R^vo):
    position residual     r_p     = p^vo - p                 H_p = [ I 0 0 0 0 ]
    orientation residual  r_theta = Log(R^T R^vo)            H_t = [ 0 0 I 0 0 ]
    yaw residual (default)  r_psi   = [Log(R^vo R^T)]_z         H_y = [ 0 0 e_z^T R 0 0 ]
Roll/pitch are NOT taken from vision by default: the IMU observes them absolutely
through gravity, while the VO tilt slowly drifts; fusing both made the filter reject
the camera. Yaw is unobservable from gravity, so it comes from vision.
Noise R = diag(sigma_p^2 I, sigma_psi^2), scaled by the number of PnP inliers
(fewer inliers -> less trust). A chi-square test on the innovation (NIS) rejects
outliers; after 10 consecutive rejections the update is forced with an inflated R so
the filter cannot lock itself out.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .imu_propagation import NavState, integrate
from .so3 import exp_so3, log_so3, orthonormalize, skew

I3 = np.eye(3)


@dataclass
class FusionConfig:
    gravity: float = 9.81
    # continuous-time IMU noise densities. 'None' -> measured from the static period:
    # the rig vibrates (motors), which is far above the datasheet white noise.
    accel_noise_density: float = None      # [m/s^2/sqrt(Hz)]
    gyro_noise_density: float = None       # [rad/s/sqrt(Hz)]
    accel_random_walk: float = 3.0e-3      # [m/s^3/sqrt(Hz)]   datasheet (sensor.yaml)
    gyro_random_walk: float = 1.9393e-5    # [rad/s^2/sqrt(Hz)] datasheet (sensor.yaml)
    # initial uncertainty (1 sigma)
    init_sigma_p: float = 0.001            # [m]   world origin is defined at the start
    init_sigma_v: float = 0.01             # [m/s] rig at rest
    init_sigma_rollpitch: float = 0.05     # [rad] tilt vs. accel-bias ambiguity (~0.5 m/s^2 / g)
    init_sigma_yaw: float = 0.001          # [rad] yaw fixed by the world-frame convention
    init_sigma_ba: float = 0.3             # [m/s^2]
    init_sigma_bg: float = 0.005           # [rad/s] static gyro average is accurate
    # camera (VO pose) measurement noise for `ref_inliers` PnP inliers
    meas_sigma_p: float = 0.03             # [m]
    meas_sigma_theta_deg: float = 1.0      # [deg]
    ref_inliers: int = 150
    # which part of the VO orientation is fused:
    #   "none" : position only
    #   "yaw"  : position + heading. Roll/pitch come from IMU+gravity, which observe them
    #            absolutely, while VO tilt slowly drifts; gravity says nothing about yaw.
    #   "full" : position + full orientation
    orientation_mode: str = "yaw"
    chi2_prob: float = 0.999               # chi-square gate probability
    max_consecutive_rejections: int = 10   # 0.5 s; then force a soft re-sync (inflated R)


class KalmanFusion:
    N = 15

    def __init__(self, state0: NavState, cfg: FusionConfig, accel_noise: float, gyro_noise: float):
        self.cfg = cfg
        self.x = state0.copy()
        self.sa = cfg.accel_noise_density if cfg.accel_noise_density else accel_noise
        self.sg = cfg.gyro_noise_density if cfg.gyro_noise_density else gyro_noise
        self.sba, self.sbg = cfg.accel_random_walk, cfg.gyro_random_walk

        # initial covariance; roll/pitch/yaw uncertainty expressed in the world frame
        # then rotated to the body-frame error dtheta (R_true = R Exp(dtheta)).
        P = np.zeros((15, 15))
        P[0:3, 0:3] = cfg.init_sigma_p ** 2 * I3
        P[3:6, 3:6] = cfg.init_sigma_v ** 2 * I3
        Sw = np.diag([cfg.init_sigma_rollpitch ** 2, cfg.init_sigma_rollpitch ** 2, cfg.init_sigma_yaw ** 2])
        P[6:9, 6:9] = self.x.R.T @ Sw @ self.x.R
        P[9:12, 9:12] = cfg.init_sigma_ba ** 2 * I3
        P[12:15, 12:15] = cfg.init_sigma_bg ** 2 * I3
        self.P = P
        self._last = None
        self.last_nis = float("nan")
        self.last_K_norm = float("nan")
        self.n_updates = 0
        self.n_rejected = 0
        self.n_forced = 0
        self.n_consecutive_rejections = 0

    # ------------------------------------------------------------- prediction
    def reset_sample(self, t, w, f):
        self._last = (float(t), np.asarray(w, float), np.asarray(f, float))

    def predict(self, ts, gyro, accel):
        """Kalman prediction with every IMU sample (IMU = input u)."""
        for t, w1, f1 in zip(ts, gyro, accel):
            if self._last is None:
                self.reset_sample(t, w1, f1)
                continue
            t0, w0, f0 = self._last
            dt = float(t) - t0
            if dt <= 0:
                continue
            w_m, f_m = 0.5 * (w0 + w1), 0.5 * (f0 + f1)
            R_prev = self.x.R
            self.x, w, f = integrate(self.x, w_m, f_m, dt, self.cfg.gravity)   # mean
            self.P = self._propagate_cov(self.P, R_prev, w, f, dt)             # covariance
            self._last = (float(t), w1, f1)

    def _propagate_cov(self, P, R, w, f, dt):
        A = np.zeros((15, 15))
        A[0:3, 3:6] = I3
        A[3:6, 6:9] = -R @ skew(f)
        A[3:6, 9:12] = -R
        A[6:9, 6:9] = -skew(w)
        A[6:9, 12:15] = -I3
        F = np.eye(15) + A * dt                                   # Jacobian, first order

        # Process noise.  Accelerometer white noise enters like the IMU input in the
        # lecture: Q = G R_a G^T, G = [1/2 dt^2 I ; dt I], R_a = sigma_a^2 / dt (discrete).
        Q = np.zeros((15, 15))
        G = np.vstack([0.5 * dt * dt * I3, dt * I3])
        Q[0:6, 0:6] = G @ ((self.sa ** 2 / dt) * I3) @ G.T
        Q[6:9, 6:9] = self.sg ** 2 * dt * I3
        Q[9:12, 9:12] = self.sba ** 2 * dt * I3
        Q[12:15, 12:15] = self.sbg ** 2 * dt * I3
        P = F @ P @ F.T + Q
        return 0.5 * (P + P.T)

    # ------------------------------------------------------------------ update
    def update_pose(self, T_W_B_meas: np.ndarray, num_inliers: int) -> dict:
        """Visual measurement update with the VO body pose."""
        from scipy.stats import chi2
        c = self.cfg
        scale = np.sqrt(c.ref_inliers / max(num_inliers, 1))
        sp = c.meas_sigma_p * scale
        st = np.radians(c.meas_sigma_theta_deg) * scale

        rows_r, rows_H, var = [], [], []
        # position:  r_p = p_vo - p ,  H = [I 0 0 0 0]
        Hp = np.zeros((3, 15)); Hp[:, 0:3] = I3
        rows_r.append(T_W_B_meas[:3, 3] - self.x.p); rows_H.append(Hp); var += [sp ** 2] * 3
        if c.orientation_mode == "full":
            # r_theta = Log(R^T R_vo)  (body-frame error),  H = [0 0 I 0 0]
            Ht = np.zeros((3, 15)); Ht[:, 6:9] = I3
            rows_r.append(log_so3(self.x.R.T @ T_W_B_meas[:3, :3])); rows_H.append(Ht); var += [st ** 2] * 3
        elif c.orientation_mode == "yaw":
            # world-frame rotation error  dtheta_W = R dtheta ; keep its z (yaw) component
            e_W = log_so3(T_W_B_meas[:3, :3] @ self.x.R.T)
            Hy = np.zeros((1, 15)); Hy[0, 6:9] = self.x.R[2, :]          # e_z^T R
            rows_r.append(np.array([e_W[2]])); rows_H.append(Hy); var += [st ** 2]
        r = np.concatenate(rows_r)
        H = np.vstack(rows_H)
        Rm = np.diag(var)

        S = H @ self.P @ H.T + Rm                    # innovation covariance
        Sinv = np.linalg.inv(S)
        nis = float(r @ Sinv @ r)                    # normalised innovation squared
        self.last_nis = nis
        gate = float(chi2.ppf(c.chi2_prob, df=len(r)))
        forced = False
        if nis > gate:                               # chi-square outlier rejection
            self.n_consecutive_rejections += 1
            if self.n_consecutive_rejections <= c.max_consecutive_rejections:
                self.n_rejected += 1
                return {"applied": False, "nis": nis}
            # The camera has disagreed for too long: the FILTER is probably wrong
            # (over-confident). Re-sync softly: inflate R so the innovation is at the gate.
            Rm = Rm * (nis / gate)
            S = H @ self.P @ H.T + Rm
            Sinv = np.linalg.inv(S)
            forced = True
            self.n_forced += 1
        self.n_consecutive_rejections = 0

        K = self.P @ H.T @ Sinv                      # Kalman gain
        dx = K @ r                                   # error-state correction
        IKH = np.eye(15) - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ Rm @ K.T  # Joseph form
        self.P = 0.5 * (self.P + self.P.T)
        self._inject(dx)
        self.n_updates += 1
        self.last_K_norm = float(np.linalg.norm(K))
        return {"applied": True, "nis": nis, "forced": forced,
                "dx_norm_p": float(np.linalg.norm(dx[0:3]))}

    def _inject(self, dx):
        """Add the estimated error to the nominal state (then the error mean is zero)."""
        self.x.p = self.x.p + dx[0:3]
        self.x.v = self.x.v + dx[3:6]
        self.x.R = orthonormalize(self.x.R @ exp_so3(dx[6:9]))
        self.x.b_a = self.x.b_a + dx[9:12]
        self.x.b_g = self.x.b_g + dx[12:15]

    # ------------------------------------------------------------------ access
    def pose(self) -> np.ndarray:
        return self.x.pose()

    def position_sigma(self) -> np.ndarray:
        return np.sqrt(np.diag(self.P)[0:3])
