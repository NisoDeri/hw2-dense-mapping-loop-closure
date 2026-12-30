"""
Homework 1 (VIO) + Homework 2 (dense mapping, loop closure, pose graph) - entry point.

Homework 1
    python main.py run      --data <dataset> --out results/vio   # VIO: estimate all frames, save CSVs, evaluate
    python main.py evaluate --data <dataset>      # re-evaluate saved results/frame_history.csv
    python main.py view   --data <dataset>        # interactive viewer, estimation runs live
    python main.py record --data <dataset>        # headless: render the viewer to a video
Homework 2
    python main.py slam          --data <dataset> [--stages vio,keyframes,depth,loops,graph,maps] [--evaluate]
    python main.py slam-evaluate --data <dataset>  # GT evaluation of both trajectories + map comparison
    python main.py slam-view     --data <dataset>  # interactive viewer of the HW2 results
    python main.py slam-record   --data <dataset>  # headless video of the HW2 viewer

Common options:
    --config config/default.yaml   configuration file
    --set vo.max_depth=10 ...      override any configuration value
    --out results                  output folder
    --max-frames N                 process only the first N frames
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vio.config import load_config  # noqa: E402
from vio.dataset_reader import DatasetReader  # noqa: E402


def _common(ap):
    ap.add_argument("--data", default=None, help="dataset folder (contains mav0/)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="SECTION.KEY=VALUE")
    ap.add_argument("--out", default="results")
    ap.add_argument("--max-frames", type=int, default=0)


def _dataset(args, cfg):
    root = args.data or cfg.get("data_root") or os.environ.get("VIO_DATA")
    if not root:
        sys.exit("Please give the dataset folder with --data (or VIO_DATA / data_root in the config).")
    return DatasetReader(root)


def cmd_run(args):
    import numpy as np
    from vio.frame_state import save_frame_history_csv, save_trajectory_csv
    from vio.pipeline import VIOPipeline

    cfg = load_config(args.config, args.set)
    ds = _dataset(args, cfg)
    pipe = VIOPipeline(ds, cfg)
    print(ds.summary()); print(pipe.summary())
    n = len(ds) if args.max_frames <= 0 else min(args.max_frames, len(ds))
    tic = time.time()
    while pipe.k < n:
        fs = pipe.step()
        if fs.frame_id % 250 == 0 or fs.frame_id == n - 1:
            print(f"[{fs.frame_id:4d}] t={fs.t:6.2f}s {fs.tracking_status.value:4s} "
                  f"ORB={fs.num_orb_features:4d} matches={fs.num_matches:4d} inl={fs.num_pnp_inliers:4d} "
                  f"upd={int(fs.visual_update)}  fusion p={np.round(fs.position('fusion'), 2)} "
                  f"sigma_p={np.round(fs.extra['sigma_p'], 3)}", flush=True)
    dt = time.time() - tic
    print(f"\nprocessed {pipe.k} frames in {dt:.1f} s ({1000 * dt / pipe.k:.1f} ms/frame); "
          f"keyframes {pipe.vo.num_keyframes}; EKF updates {pipe.ekf.n_updates}, "
          f"rejected by chi2 gate {pipe.ekf.n_rejected}, forced re-syncs {pipe.ekf.n_forced}")
    print(f"final EKF biases: b_a={np.round(pipe.ekf.x.b_a, 3)}  b_g={np.round(pipe.ekf.x.b_g, 4)}")

    out = args.out
    os.makedirs(out, exist_ok=True)
    save_frame_history_csv(pipe.frames, os.path.join(out, "frame_history.csv"))
    for name in ("imu", "vision", "fusion"):
        save_trajectory_csv(pipe.frames, name, os.path.join(out, f"trajectory_{name}.csv"))

    if args.no_eval:
        return
    from vio.evaluation import TrajectoryEvaluator, load_ground_truth   # evaluation only
    ev_cfg = cfg.get("evaluation", {})
    ev = TrajectoryEvaluator(load_ground_truth(ds.root), ev_cfg.get("rpe_delta_s", 1.0),
                             ev_cfg.get("rpe_delta_m", 5.0))
    res = ev.evaluate(pipe.frames)
    s = ev.save(res, pipe.frames, os.path.join(out, "evaluation"))
    print("\n" + TrajectoryEvaluator.summary_markdown(s))


def cmd_evaluate(args):
    """Re-run only the evaluation from a saved frame_history.csv."""
    from vio.evaluation import TrajectoryEvaluator, load_ground_truth
    from vio.frame_state import load_frame_history_csv
    cfg = load_config(args.config, args.set)
    ds = _dataset(args, cfg)
    frames = load_frame_history_csv(os.path.join(args.out, "frame_history.csv"))
    ev_cfg = cfg.get("evaluation", {})
    ev = TrajectoryEvaluator(load_ground_truth(ds.root), ev_cfg.get("rpe_delta_s", 1.0),
                             ev_cfg.get("rpe_delta_m", 5.0))
    s = ev.save(ev.evaluate(frames), frames, os.path.join(args.out, "evaluation"))
    print(TrajectoryEvaluator.summary_markdown(s))


def cmd_view(args, record=False):
    from vio.viewer import TrajectoryViewer
    cfg = load_config(args.config, args.set)
    ds = _dataset(args, cfg)
    v = TrajectoryViewer(ds, cfg, max_frames=args.max_frames, show_gt=not args.no_gt)
    if record:
        v.record(args.video, every=args.every, fps=args.fps)
    else:
        v.show()


def cmd_slam(args):
    """Homework 2 stages (keyframes, depth, loops, graph, maps), optionally the HW1 VIO first."""
    from slam.pipeline import SlamPipeline
    cfg = load_config(args.config, args.set)
    ds = _dataset(args, cfg)
    stages = [s for s in args.stages.split(",") if s]
    if "vio" in stages:
        stages.remove("vio")
        a = argparse.Namespace(**vars(args)); a.out = os.path.join(args.out, "vio"); a.no_eval = False
        cmd_run(a)
    SlamPipeline(ds, cfg, args.out, args.cache).run(stages)
    if args.evaluate:
        cmd_slam_evaluate(args)


def cmd_slam_evaluate(args):
    """Ground-truth evaluation of the VIO and optimised trajectories + map comparison."""
    from slam.evaluation import run_evaluation
    cfg = load_config(args.config, args.set)
    ds = _dataset(args, cfg)
    run_evaluation(ds, cfg, args.out, cache=getattr(args, "cache", "cache"))


def cmd_slam_view(args, record=False):
    """HW2 interactive viewer (or headless video / screenshots) of the saved results."""
    from slam.viewer import SlamViewer
    cfg = load_config(args.config, args.set)
    ds = _dataset(args, cfg)
    v = SlamViewer(ds, cfg, results=args.out, cache=args.cache, show_gt=not args.no_gt)
    if record:
        v.record(args.video, every=args.every, fps=args.fps)
    else:
        v.show()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run", help="batch estimation + evaluation"); _common(a)
    a.add_argument("--no-eval", action="store_true")
    a = sub.add_parser("evaluate", help="evaluate a saved frame_history.csv against GT"); _common(a)
    a = sub.add_parser("view", help="interactive viewer (live estimation)"); _common(a)
    a.add_argument("--no-gt", action="store_true", help="hide ground truth in the viewer")
    a = sub.add_parser("record", help="render the viewer to a video file"); _common(a)
    a.add_argument("--no-gt", action="store_true")
    a.add_argument("--video", default="results/demo.mp4")
    a.add_argument("--every", type=int, default=2, help="render every N-th frame")
    a.add_argument("--fps", type=int, default=20)
    a = sub.add_parser("slam", help="HW2: keyframes, AI depth, loops, pose graph, dense maps"); _common(a)
    a.add_argument("--stages", default="keyframes,depth,loops,graph,maps",
                   help="comma-separated subset of vio,keyframes,depth,loops,graph,maps")
    a.add_argument("--cache", default="cache", help="folder for depth maps / features (not submitted)")
    a.add_argument("--evaluate", action="store_true", help="run slam-evaluate afterwards")
    a = sub.add_parser("slam-evaluate", help="HW2: GT evaluation of both trajectories + map comparison"); _common(a)
    a.add_argument("--cache", default="cache")
    a = sub.add_parser("slam-view", help="HW2 interactive viewer of the saved results"); _common(a)
    a.add_argument("--cache", default="cache"); a.add_argument("--no-gt", action="store_true")
    a = sub.add_parser("slam-record", help="HW2 viewer rendered to a video file"); _common(a)
    a.add_argument("--cache", default="cache"); a.add_argument("--no-gt", action="store_true")
    a.add_argument("--video", default="results/media/slam_viewer.mp4")
    a.add_argument("--every", type=int, default=6, help="render every N-th frame")
    a.add_argument("--fps", type=int, default=12)
    args = ap.parse_args()
    {"slam-view": cmd_slam_view, "slam-record": lambda a: cmd_slam_view(a, record=True), "slam": cmd_slam, "slam-evaluate": cmd_slam_evaluate, "run": cmd_run, "evaluate": cmd_evaluate, "view": cmd_view, "record": lambda a: cmd_view(a, record=True)}[args.cmd](args)


if __name__ == "__main__":
    main()
