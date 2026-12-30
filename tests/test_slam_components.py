"""Unit tests of the HW2 components that need no dataset / network.
    python -m pytest tests/      or      python tests/test_slam_components.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from slam.dense_mapper import DenseMapper, backproject  # noqa: E402
from slam.depth import DepthConfig, StereoDepthCalibrator  # noqa: E402
from slam.keyframes import KeyframeConfig, KeyframeManager  # noqa: E402
from slam.se3 import se3_exp, se3_inv  # noqa: E402
from vio.frame_state import FrameState, TrackingStatus  # noqa: E402

rng = np.random.default_rng(3)
K = np.array([[436.0, 0, 364.0], [0, 436.0, 257.0], [0, 0, 1.0]])
f, B = 436.0, 0.11


def test_depth_calibration_recovers_affine_model():
    """Network output r = (d - b)/a (+ noise, + 15 % outliers) -> fit recovers a, b."""
    h, w = 480, 752
    Ztrue = 1.0 + 4.0 * rng.random((h, w))                      # 1-5 m
    d = f * B / Ztrue
    a, b = 1.7, 6.0
    r_map = ((d - b) / a).astype(np.float32)
    pix = np.column_stack([rng.uniform(20, w - 20, 400), rng.uniform(20, h - 20, 400)])
    Zs = f * B / (StereoDepthCalibrator.sample(r_map, pix) * a + b) + rng.normal(0, 0.003, 400)
    out = rng.random(400) < 0.15
    Zs[out] *= rng.uniform(0.5, 1.5, out.sum())                 # stereo mismatches
    cal = StereoDepthCalibrator(f, B, DepthConfig())
    c = cal.fit(r_map, pix, Zs)
    assert c.ok and abs(c.a - a) < 0.05 and abs(c.b - b) < 0.2, (c.a, c.b)
    assert c.cv_rel_err < 0.01
    D, valid = cal.metric_depth(r_map, c)
    m = valid & (Ztrue < 4.5)
    assert np.median(np.abs(D[m] - Ztrue[m]) / Ztrue[m]) < 0.01


def test_flying_pixels_and_range_are_filtered():
    h, w = 120, 160
    r = np.full((h, w), 10.0, np.float32)
    r[:, 80:] = 1.0                                             # depth step (foreground/background)
    cal = StereoDepthCalibrator(f, B, DepthConfig(border_px=2))
    from slam.depth import DepthCalibration
    c = DepthCalibration(True, a=2.0, b=1.0, sigma_d_px=0.3, z_limit=6.0)
    D, valid = cal.metric_depth(r, c)
    assert not valid[:, 79:81].any()                            # discontinuity removed
    assert valid[10:-10, 10:70].all()


def test_backprojection_and_world_transform():
    D = np.full((48, 64), 2.0, np.float32)
    valid = np.ones_like(D, bool)
    gray = np.full(D.shape, 128, np.uint8)
    kc = backproject(D, valid, gray, K, stride=4, kf_id=0)
    uv = (K @ kc.points_c.T).T
    uv = uv[:, :2] / uv[:, 2:]
    assert np.allclose(uv, kc.pixels, atol=1e-4) and np.allclose(kc.points_c[:, 2], 2.0)
    T_BC = se3_exp(np.array([0.1, -0.2, 0.3, 0.05, 0.0, -0.02]))
    T_WB = se3_exp(np.array([0.0, 0.0, 1.0, 1.0, 2.0, 0.5]))
    P = DenseMapper(T_BC).world_cloud(kc, T_WB)
    Ph = (T_WB @ T_BC @ np.vstack([kc.points_c.T, np.ones(len(kc.points_c))]))[:3].T
    assert np.allclose(P, Ph, atol=1e-6)


def test_loop_measurement_body_frame_direction():
    """Z_ij = T_BC T_CiCj T_CB equals inverse(T_WB(i)) T_WB(j) for exact data, and NOT its inverse."""
    T_BC = se3_exp(rng.normal(size=6) * 0.3)
    Twi = se3_exp(rng.normal(size=6))
    Twj = Twi @ se3_exp(np.array([0.1, 0.2, -0.3, 0.8, -0.4, 0.2]))
    T_WCi, T_WCj = Twi @ T_BC, Twj @ T_BC
    T_CjCi = se3_inv(T_WCj) @ T_WCi                             # what PnP returns (points Ci -> Cj)
    Z = T_BC @ se3_inv(T_CjCi) @ se3_inv(T_BC)
    assert np.allclose(Z, se3_inv(Twi) @ Twj, atol=1e-10)
    assert not np.allclose(se3_inv(Z), se3_inv(Twi) @ Twj, atol=1e-3)


def test_keyframe_selection_criterion():
    frames = []
    for k in range(100):
        T = np.eye(4)
        T[:3, 3] = [0.02 * k, 0, 0]                              # 2 cm per frame
        frames.append(FrameState(k, 1000 * k, 0.05 * k, pose_fusion=T,
                                 tracking_status=TrackingStatus.OK if k else TrackingStatus.INIT))
    kfs = KeyframeManager(KeyframeConfig(max_translation_m=0.30, max_rotation_deg=15, max_interval_s=100)).select(frames)
    assert [k.frame_id for k in kfs][:4] == [0, 15, 30, 45]
    frames[60].tracking_status = TrackingStatus.LOST           # lost frames never become keyframes
    kfs = KeyframeManager(KeyframeConfig(max_interval_s=100)).select(frames)
    assert 60 not in [k.frame_id for k in kfs]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
