"""
VIOPipeline: runs the three estimators side by side, ONE FRAME AT A TIME.

For stereo frame k (timestamp t_k):
    1. IMU samples with t_{k-1} < t <= t_k  (DatasetReader.imu_between)
         -> IMU-only propagation          (IMUPropagation, never corrected)
         -> EKF prediction                (KalmanFusion.predict)
    2. Stereo VO on the rectified pair    (StereoVisualOdometry.process) -> vision-only pose
    3. If VO succeeded: EKF visual update with the VO body pose -> fusion pose
    4. A FrameState with the three poses and the processing status is returned.

The pipeline never touches ground truth.  `step()` is called by the batch runner and by
the interactive viewer, so the viewer really shows trajectories growing as they are
estimated (no precomputed trajectory).
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from .dataset_reader import DatasetReader, invert_se3
from .frame_state import FrameState, TrackingStatus
from .imu_propagation import IMUPropagation, initial_nav_state
from .kalman_fusion import KalmanFusion
from .config import fusion_config, vo_config
from .stereo_vo import StereoVisualOdometry, VOResult
from .world_frame import gravity_aligned_world, static_initialisation


class VIOPipeline:
    def __init__(self, ds: DatasetReader, cfg: dict):
        self.ds = ds
        self.cfg = cfg
        self.vo_cfg = vo_config(cfg)
        self.fu_cfg = fusion_config(cfg)
        # optional experiment: time windows [start_s, end_s) in which the EKF receives no
        # camera update (simulated camera outage; IMU lecture slide 88)
        self.dropouts = [tuple(w) for w in (cfg.get("experiment", {}) or {}).get("camera_dropout", []) or []]
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self):
        ds = self.ds
        dur = float(self.cfg.get("init", {}).get("static_duration_s", 1.0))
        self.init = static_initialisation(ds.accel, ds.gyro, ds.imu_calib.rate_hz, dur)
        self.T_B_C = ds.rect.T_B_C0rect                 # rectified cam0 -> body
        self.T_C_B = invert_se3(self.T_B_C)
        self.T_W_B0 = gravity_aligned_world(self.T_B_C, self.init.up_B)

        g = self.fu_cfg.gravity
        s0 = initial_nav_state(self.T_W_B0, self.init.gyro_bias, self.init.accel_mean, g)
        self.imu = IMUPropagation(s0, g)

        # IMU white-noise level measured in the static period (vibration included):
        # density = std(sample) / sqrt(rate)
        n = self.init.n_samples
        rate = ds.imu_calib.rate_hz
        acc_nd = max(float(np.mean(ds.accel[:n].std(0))) / np.sqrt(rate), ds.imu_calib.accel_noise_density)
        gyr_nd = max(float(np.mean(ds.gyro[:n].std(0))) / np.sqrt(rate), ds.imu_calib.gyro_noise_density)
        self.ekf = KalmanFusion(s0, self.fu_cfg, acc_nd, gyr_nd)

        self.vo = StereoVisualOdometry(ds.rect, self.T_W_B0 @ self.T_B_C, self.vo_cfg)
        self.k = 0
        self.frames: List[FrameState] = []
        self.last_vo: Optional[VOResult] = None
        self.last_left = None

    def summary(self) -> str:
        e = self.ekf
        return (f"static init: |f|={self.init.gravity_norm:.3f} m/s^2, gyro bias="
                f"{np.round(self.init.gyro_bias, 4)} rad/s, b_a0={np.round(self.imu.state.b_a, 3)}\n"
                f"EKF IMU noise densities: accel {e.sa:.4f} m/s^2/sqrtHz, gyro {e.sg:.5f} rad/s/sqrtHz")

    # ------------------------------------------------------------------- step
    @property
    def done(self) -> bool:
        return self.k >= len(self.ds)

    def step(self) -> Optional[FrameState]:
        if self.done:
            return None
        ds, k = self.ds, self.k
        t_ns = int(ds.frame_timestamps[k])

        # ---- 1. IMU: samples up to this image timestamp
        if k == 0:
            i0 = int(np.searchsorted(ds.imu_timestamps, t_ns, side="right")) - 1
            i0 = max(i0, 0)
            t0 = float(ds.to_seconds(ds.imu_timestamps[i0]))
            self.imu.reset_sample(t0, ds.gyro[i0], ds.accel[i0])
            self.ekf.reset_sample(t0, ds.gyro[i0], ds.accel[i0])
        else:
            ts, gy, ac = ds.imu_between(int(ds.frame_timestamps[k - 1]), t_ns)
            self.imu.propagate(ts, gy, ac)
            self.ekf.predict(ts, gy, ac)

        # ---- 2. vision
        L, R = ds.load_stereo_pair(k)
        r = self.vo.process(L, R)
        T_W_B_vo = self.vo.T_W_C @ self.T_C_B

        # ---- 3. Kalman update with the visual measurement
        upd = {"applied": False, "nis": float("nan")}
        dropped = any(a <= ds.frame_time(k) < b for a, b in self.dropouts)
        if k > 0 and r.success and not dropped:
            upd = self.ekf.update_pose(T_W_B_vo, r.num_inliers)

        status = (TrackingStatus.INIT if k == 0 else
                  TrackingStatus.OK if r.success else TrackingStatus.LOST)
        fs = FrameState(frame_id=k, timestamp_ns=t_ns, t=ds.frame_time(k),
                        pose_vision=T_W_B_vo, pose_imu=self.imu.pose(), pose_fusion=self.ekf.pose(),
                        tracking_status=status, num_orb_features=r.num_features,
                        num_matches=r.num_candidates, num_pnp_inliers=r.num_inliers,
                        visual_update=bool(upd["applied"]))
        fs.extra.update(dropout=dropped, num_stereo=r.num_stereo, reproj_rmse=r.reproj_rmse, vo_msg=r.message,
                        nis=upd["nis"], sigma_p=self.ekf.position_sigma().tolist(),
                        trace_P=float(np.trace(self.ekf.P)),
                        b_a=self.ekf.x.b_a.tolist(), b_g=self.ekf.x.b_g.tolist())
        self.frames.append(fs)
        self.last_vo = r
        self.last_left = L
        self.k += 1
        return fs
