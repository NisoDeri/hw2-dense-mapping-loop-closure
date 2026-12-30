"""
Screenshots of the interactive HW2 viewer (same widgets as `python main.py slam-view`),
rendered headless for the submission.

    python scripts/make_viewer_screenshots.py --data /path/to/VIO_Homework1_Data [--cache cache]
Output: results/media/viewer_*.png
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from slam.viewer import SlamViewer  # noqa: E402
from vio.config import load_config  # noqa: E402
from vio.dataset_reader import DatasetReader  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--results", default="results")
    ap.add_argument("--cache", default="cache")
    args = ap.parse_args()
    out = os.path.join(args.results, "media")
    os.makedirs(out, exist_ok=True)
    v = SlamViewer(DatasetReader(args.data), load_config(), results=args.results, cache=args.cache)
    v._build(interactive=True)
    span = [l["t_j"] - l["t_i"] for l in v.loops]
    long_loop = v.loops[int(np.argmax(span))]
    shots = [
        ("viewer_1_playback.png", 1200, {}, 30, -60, None),
        ("viewer_2_loop_closure.png", long_loop["frame_j"], {"kfs": True}, 35, -120, long_loop),
        ("viewer_3_original_map.png", v.N - 1, {"map_orig": True, "map_opt": False, "gt": False, "kfs": False}, 55, -100, None),
        ("viewer_4_optimised_map.png", v.N - 1, {"map_orig": False, "map_opt": True}, 55, -100, None),
        ("viewer_5_top_view_gt.png", v.N - 1, {"map_orig": False, "map_opt": False, "gt": True, "loops": True,
                                              "kfs": True}, 89, -90, None),
    ]
    for name, k, vis, elev, azim, loop in shots:
        v.screenshot(os.path.join(out, name), k, vis, elev, azim, loop)
        print("saved", name)


if __name__ == "__main__":
    main()
