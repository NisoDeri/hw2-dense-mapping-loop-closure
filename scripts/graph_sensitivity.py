"""
Sensitivity of the pose-graph result to its noise model and structure (ANALYSIS ONLY).

The configuration in config/default.yaml was fixed WITHOUT ground truth (odometry density
from the loop-vs-VIO discrepancy, loop noise from the PnP covariance). This script varies
one choice at a time and reports the GT errors afterwards, to discuss robustness; the
results are not used to select parameters.

Variants: no loops (= VIO), final, odometry sigmas x0.5 / x2, loop sigmas x0.5 / x2,
no robust kernel, and a KEYFRAME-ONLY graph (201 nodes) whose corrections are propagated
to the other frames rigidly from the preceding keyframe:
    T_opt(f) = T_opt(kf) T_vio(kf)^-1 T_vio(f)      for kf <= f < next keyframe

    python scripts/graph_sensitivity.py --data /path/to/VIO_Homework1_Data
Output: results/experiments/graph_sensitivity.{md,json}
"""
import argparse
import copy
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from slam.config import graph_config  # noqa: E402
from slam.evaluation import TrajectoryEvaluator  # noqa: E402
from slam.keyframes import KeyframeManager  # noqa: E402
from slam.loop_closure import LoopClosureDetector  # noqa: E402
from slam.pipeline import SlamPipeline, load_poses_csv  # noqa: E402
from slam.pose_graph import LOOP, PoseGraph, PoseGraphOptimizer, sqrt_info_from_sigmas  # noqa: E402
from slam.se3 import se3_inv  # noqa: E402
from vio.config import load_config  # noqa: E402
from vio.dataset_reader import DatasetReader  # noqa: E402
from vio.evaluation import load_ground_truth  # noqa: E402


def keyframe_graph(T_vio, t_s, kfs, loops, g):
    """Nodes = keyframes; odometry between consecutive keyframes (sigma ~ sqrt(dt))."""
    fid = [k.frame_id for k in kfs]
    G = PoseGraph(len(kfs))
    G.add_prior(0, T_vio[fid[0]], sqrt_info_from_sigmas(np.radians(g.prior_sigma_rot_deg), g.prior_sigma_trans_m))
    for a in range(len(kfs) - 1):
        dt = t_s[fid[a + 1]] - t_s[fid[a]]
        G.add_between(a, a + 1, se3_inv(T_vio[fid[a]]) @ T_vio[fid[a + 1]],
                      sqrt_info_from_sigmas(np.radians(g.odo_sigma_rot_deg_per_sqrt_s) * np.sqrt(dt),
                                            g.odo_sigma_trans_m_per_sqrt_s * np.sqrt(dt)))
    for lp in loops:
        G.add_between(lp["kf_i"], lp["kf_j"], lp["Z"], sqrt_info_from_sigmas(np.radians(lp["sigma_rot_deg"]),
                                                                             lp["sigma_trans_m"]),
                      kind=LOOP, huber_k=g.loop_huber_k)
    return G, fid


def propagate(T_vio, fid, X_kf):
    X = T_vio.copy()
    bounds = list(fid) + [len(T_vio)]
    for a in range(len(fid)):
        C = X_kf[a] @ se3_inv(T_vio[fid[a]])
        X[bounds[a]:bounds[a + 1]] = C @ T_vio[bounds[a]:bounds[a + 1]]
    X[:fid[0]] = X_kf[0] @ se3_inv(T_vio[fid[0]]) @ T_vio[:fid[0]]
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    cfg = load_config()
    ds = DatasetReader(args.data)
    pipe = SlamPipeline(ds, cfg, args.results, log=lambda *a: None)
    t_ns, t_s, T_vio = load_poses_csv(os.path.join(args.results, "graph", "trajectory_vio.csv"))
    kfs = KeyframeManager.load_csv(os.path.join(args.results, "keyframes", "keyframes.csv"))
    loops = LoopClosureDetector.load_constraints(os.path.join(args.results, "loops", "loop_constraints.csv"))
    f_of_kf = {k.kf_id: k.frame_id for k in kfs}
    g0 = graph_config(cfg)
    ev = TrajectoryEvaluator(load_ground_truth(ds.root), (1.0, 10.0))
    opt = PoseGraphOptimizer(g0.max_iterations, g0.lambda_init)

    def scaled_loops(s):
        out = copy.deepcopy(loops)
        for lp in out:
            lp["sigma_rot_deg"] *= s; lp["sigma_trans_m"] *= s
        return out

    def g_with(**kw):
        g = copy.deepcopy(g0)
        for k, v in kw.items():
            setattr(g, k, v)
        return g

    variants = [
        ("VIO only (no loop factors)", g0, loops, False, "all"),
        ("final configuration", g0, loops, True, "all"),
        ("odometry sigmas x0.5", g_with(odo_sigma_rot_deg_per_sqrt_s=g0.odo_sigma_rot_deg_per_sqrt_s / 2,
                                        odo_sigma_trans_m_per_sqrt_s=g0.odo_sigma_trans_m_per_sqrt_s / 2), loops, True, "all"),
        ("odometry sigmas x2", g_with(odo_sigma_rot_deg_per_sqrt_s=g0.odo_sigma_rot_deg_per_sqrt_s * 2,
                                      odo_sigma_trans_m_per_sqrt_s=g0.odo_sigma_trans_m_per_sqrt_s * 2), loops, True, "all"),
        ("loop sigmas x0.5", g0, scaled_loops(0.5), True, "all"),
        ("loop sigmas x2", g0, scaled_loops(2.0), True, "all"),
        ("no robust kernel (plain least squares)", g_with(loop_huber_k=np.inf), loops, True, "all"),
        ("keyframe-only graph + rigid propagation", g0, loops, True, "kf"),
    ]
    rows = []
    for name, g, lps, with_loops, kind in variants:
        if kind == "all":
            G = pipe.build_graph(T_vio, t_s, f_of_kf, lps, g, with_loops=with_loops)
            r = opt.optimize(G, T_vio)
            X = r.poses
            nodes = G.n
        else:
            G, fid = keyframe_graph(T_vio, t_s, kfs, lps, g)
            r = opt.optimize(G, T_vio[fid])
            X = propagate(T_vio, fid, r.poses)
            nodes = G.n
        m = ev.evaluate(name, t_ns, t_s, X)["metrics"]
        R = m["RPE"]
        rows.append({"variant": name, "nodes": nodes, "cost_initial": r.initial_cost["total"],
                     "cost_final": r.final_cost["total"], "ATE_RMSE_m": m["ATE_RMSE_m"], "max_err_m": m["max_err_m"],
                     "final_err_m": m["final_err_m"], "RPE1s_body_m": R["1s"]["body_trans_rmse_m"],
                     "RPE10s_body_m": R["10s"]["body_trans_rmse_m"], "RPE1s_world_m": R["1s"]["world_trans_rmse_m"],
                     "RPE10s_world_m": R["10s"]["world_trans_rmse_m"], "RPE10s_world_deg": R["10s"]["world_rot_rmse_deg"]})
        print(f"{name:45s} ATE {m['ATE_RMSE_m']:.3f}  final {m['final_err_m']:.3f}  "
              f"RPE1s {R['1s']['body_trans_rmse_m']:.4f}  RPE10s-world {R['10s']['world_trans_rmse_m']:.3f}")
    out = os.path.join(args.results, "experiments")
    os.makedirs(out, exist_ok=True)
    json.dump(rows, open(os.path.join(out, "graph_sensitivity.json"), "w"), indent=2)
    with open(os.path.join(out, "graph_sensitivity.md"), "w") as f:
        f.write("# Pose-graph sensitivity (analysis only; the configuration was fixed without GT)\n\n")
        f.write("| variant | nodes | graph cost init -> final | ATE [m] | max [m] | final [m] | RPE 1 s body [m] | "
                "RPE 10 s body [m] | RPE 1 s world [m] | RPE 10 s world [m / deg] |\n|---|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['variant']} | {r['nodes']} | {r['cost_initial']:.1f} -> {r['cost_final']:.1f} | "
                    f"{r['ATE_RMSE_m']:.3f} | {r['max_err_m']:.3f} | {r['final_err_m']:.3f} | {r['RPE1s_body_m']:.4f} | "
                    f"{r['RPE10s_body_m']:.3f} | {r['RPE1s_world_m']:.4f} | {r['RPE10s_world_m']:.3f} / "
                    f"{r['RPE10s_world_deg']:.2f} |\n")
    print("saved", os.path.join(out, "graph_sensitivity.md"))


if __name__ == "__main__":
    main()
