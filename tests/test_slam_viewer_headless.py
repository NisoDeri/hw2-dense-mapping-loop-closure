"""Smoke test of the HW2 viewer controls without a screen (needs the dataset and the results).
    VIO_DATA=/path/to/VIO_Homework1_Data [SLAM_CACHE=cache] python tests/test_slam_viewer_headless.py
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vio.config import load_config  # noqa: E402
from vio.dataset_reader import DatasetReader  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_slam_viewer_controls():
    root = os.environ.get("VIO_DATA")
    if not root or not os.path.isfile(os.path.join(ROOT, "results", "graph", "trajectory_optimized.csv")):
        print("VIO_DATA not set or results missing - skipped"); return
    from slam.viewer import SlamViewer
    v = SlamViewer(DatasetReader(root), load_config(), results=os.path.join(ROOT, "results"),
                   cache=os.environ.get("SLAM_CACHE", os.path.join(ROOT, "cache")))
    v._build(interactive=True)
    v._draw()
    v._on_play(None); assert v.playing
    v._on_timer(); assert v.k == v.speed
    v._on_play(None); assert not v.playing
    v._on_mode(None); assert v.mode == "keyframe"
    kf0 = v.current_kf(); v._advance(1); assert v.current_kf() == kf0 + 1     # keyframe playback
    v._jump_loop(+1); assert v.k == v.loops[0]["frame_j"]                    # loop browsing
    v.chk.set_active(v.chk_keys.index("map_opt")); assert v.visible["map_opt"]
    v.chk.set_active(v.chk_keys.index("loops")); assert not v.visible["loops"]
    v._on_restart(None); assert v.k == 0
    v.fig.canvas.draw()
    print("slam viewer controls ok")


if __name__ == "__main__":
    test_slam_viewer_controls()
