"""Smoke test of the interactive viewer without a screen (needs the dataset).
    VIO_DATA=/path/to/VIO_Homework1_Data python tests/test_viewer_headless.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vio.config import load_config  # noqa: E402
from vio.dataset_reader import DatasetReader  # noqa: E402
from vio.viewer import TrajectoryViewer  # noqa: E402


def test_viewer_controls():
    root = os.environ.get("VIO_DATA")
    if not root:
        print("VIO_DATA not set - skipped"); return
    v = TrajectoryViewer(DatasetReader(root), load_config(), max_frames=30)
    v._build(interactive=True)
    v._advance(1)
    v._on_play(None); assert v.playing
    v._on_timer(); v._on_timer()                     # two ticks while playing
    k = v.pipe.k
    v.sld.set_val(3); assert v.speed == 3
    v._on_timer(); assert v.pipe.k == k + 3
    v._on_play(None); assert not v.playing
    v._advance(1)                                    # Step
    v.chk.set_active(0)                              # hide IMU-only
    assert not v.visible["imu"]
    v._on_restart(None); assert v.pipe.k == 1 and len(v.pipe.frames) == 1
    v.fig.canvas.draw()
    print("viewer controls ok")


if __name__ == "__main__":
    test_viewer_controls()
