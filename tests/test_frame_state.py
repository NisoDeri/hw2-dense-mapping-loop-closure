"""Basic tests for FrameState and its CSV export.  Run:  python -m pytest tests/  (or python tests/test_frame_state.py)"""
import csv
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vio.frame_state import (FrameState, TrackingStatus, save_frame_history_csv,  # noqa: E402
                             save_trajectory_csv, trajectory_array)


def _make_frames():
    frames = []
    for k in range(3):
        T = np.eye(4); T[:3, 3] = [k, 2 * k, 0.5]
        frames.append(FrameState(frame_id=k, timestamp_ns=1000 + k, t=0.05 * k,
                                 pose_vision=T, pose_fusion=T.copy(),
                                 tracking_status=TrackingStatus.OK if k else TrackingStatus.INIT,
                                 num_matches=100 + k, visual_update=bool(k)))
    frames[2].tracking_status = TrackingStatus.LOST
    frames[2].pose_vision = None
    return frames


def test_csv_roundtrip():
    frames = _make_frames()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "history.csv")
        save_frame_history_csv(frames, p)
        rows = list(csv.DictReader(open(p)))
        assert len(rows) == 3
        assert float(rows[1]["fusion_x"]) == 1.0 and float(rows[1]["fusion_qw"]) == 1.0
        assert rows[2]["vision_x"] == "nan" and rows[2]["tracking_status"] == "LOST"
        save_trajectory_csv(frames, "vision", os.path.join(d, "vision.csv"))
        assert len(list(csv.reader(open(os.path.join(d, "vision.csv"))))) == 1 + 2


def test_trajectory_array_and_success():
    frames = _make_frames()
    t, p, R = trajectory_array(frames, "vision")
    assert p.shape == (2, 3) and R.shape == (2, 3, 3)
    assert [f.success for f in frames] == [True, True, False]


if __name__ == "__main__":
    test_csv_roundtrip(); test_trajectory_array_and_success(); print("all tests passed")
