"""Unit tests of the core math (no dataset needed).   python -m pytest tests/   or   python tests/test_core.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vio.evaluation import align_se3  # noqa: E402
from vio.imu_propagation import IMUPropagation, NavState, initial_nav_state  # noqa: E402
from vio.kalman_fusion import FusionConfig, KalmanFusion  # noqa: E402
from vio.so3 import exp_so3, log_so3  # noqa: E402
from vio.world_frame import gravity_aligned_world  # noqa: E402

rng = np.random.default_rng(0)


def test_so3_exp_log_roundtrip():
    for _ in range(100):
        phi = rng.normal(size=3) * rng.uniform(0, 3)
        R = exp_so3(phi)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-10) and np.isclose(np.linalg.det(R), 1.0)
        assert np.allclose(exp_so3(log_so3(R)), R, atol=1e-9)


def test_align_se3_recovers_rigid_transform():
    P = rng.normal(size=(200, 3))
    R, t = exp_so3(np.array([0.3, -0.2, 1.1])), np.array([1.0, -2.0, 0.5])
    Q = (R @ P.T).T + t
    Ra, ta = align_se3(P, Q)
    assert np.allclose(Ra, R, atol=1e-9) and np.allclose(ta, t, atol=1e-9)


def test_stereo_triangulation_formula():
    """Z = f B / d for rectified cameras (same formula as StereoVisualOdometry.triangulate)."""
    import cv2
    f, cx, cy, B = 436.0, 364.0, 257.0, 0.11
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    P0 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P1 = K @ np.hstack([np.eye(3), np.array([[-B], [0], [0]])])
    X = np.array([[0.4, -0.3, 3.0], [-1.0, 0.2, 6.0], [0.1, 0.1, 1.0]])
    def proj(P, X):
        x = (P @ np.hstack([X, np.ones((len(X), 1))]).T)
        return (x[:2] / x[2])
    Xh = cv2.triangulatePoints(P0, P1, proj(P0, X), proj(P1, X))
    assert np.allclose((Xh[:3] / Xh[3]).T, X, atol=1e-6)
    d = proj(P0, X)[0] - proj(P1, X)[0]
    assert np.allclose(f * B / d, X[:, 2])


def _static_imu(up_B, n=400, g=9.81, bg=np.array([0.001, 0.02, 0.08])):
    acc = np.tile(up_B * g, (n, 1))
    gyr = np.tile(bg, (n, 1))
    t = np.arange(n) * 0.005
    return t, gyr, acc


def test_imu_static_stays_at_rest():
    up_B = np.array([1.0, 0.0, 0.0])                       # like the dataset: x points up
    T_B_C = np.eye(4); T_B_C[:3, :3] = exp_so3(np.array([0, 0, np.pi / 2]))
    T_W_B0 = gravity_aligned_world(T_B_C, up_B)
    assert np.allclose(T_W_B0[:3, :3] @ up_B, [0, 0, 1])   # body "up" maps to world z
    t, gyr, acc = _static_imu(up_B)
    s0 = initial_nav_state(T_W_B0, gyr.mean(0), acc.mean(0), 9.81)
    imu = IMUPropagation(s0, 9.81)
    imu.propagate(t, gyr, acc)
    assert np.linalg.norm(imu.state.p - s0.p) < 1e-9 and np.linalg.norm(imu.state.v) < 1e-9


def test_ekf_static_with_position_updates():
    up_B = np.array([0.0, 0.0, 1.0])
    s0 = NavState(np.zeros(3), np.zeros(3), np.eye(3), np.zeros(3), np.zeros(3))
    ekf = KalmanFusion(s0, FusionConfig(), accel_noise=0.03, gyro_noise=0.003)
    t, gyr, acc = _static_imu(up_B, n=2001, bg=np.zeros(3))
    acc = acc + np.array([0.05, 0.0, 0.0])                  # unknown accelerometer bias
    ekf.reset_sample(t[0], gyr[0], acc[0])
    for k in range(1, 2001, 10):
        ekf.predict(t[k:k + 10], gyr[k:k + 10], acc[k:k + 10])
        ekf.update_pose(np.eye(4), num_inliers=150)            # camera says: not moving
    assert np.linalg.norm(ekf.x.p) < 0.02
    P_before = np.trace(ekf.P)
    ekf.predict(t[:1] + 20, gyr[:1], acc[:1])                  # pure prediction grows P
    assert np.trace(ekf.P) >= P_before


def test_kalman_gain_lecture_example():
    """IMU-prediction lecture slides 18-20: prior 8 (P=4), sensor 10 (R=1) -> 9.6."""
    P, R, x, z = 4.0, 1.0, 8.0, 10.0
    K = P / (P + R)
    assert np.isclose(x + K * (z - x), 9.6) and np.isclose((1 - K) * P, 0.8)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
