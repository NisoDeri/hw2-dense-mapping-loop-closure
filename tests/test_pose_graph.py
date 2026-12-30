"""Unit tests of the SE(3) helpers and the pose-graph optimiser (no dataset needed).
    python -m pytest tests/      or      python tests/test_pose_graph.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from slam.pose_graph import LOOP, PoseGraph, PoseGraphOptimizer, sqrt_info_from_sigmas  # noqa: E402
from slam.se3 import (adjoint, jr_inv, se3_exp, se3_inv, se3_log, so3_exp,  # noqa: E402
                      so3_log)

rng = np.random.default_rng(7)


def _rand_T(scale_r=1.0, scale_t=2.0):
    return se3_exp(np.concatenate([rng.normal(size=3) * scale_r, rng.normal(size=3) * scale_t]))


def test_so3_se3_exp_log_roundtrip():
    for _ in range(200):
        phi = rng.normal(size=3) * rng.uniform(0, 3.0)
        assert np.allclose(so3_exp(so3_log(so3_exp(phi))), so3_exp(phi), atol=1e-9)
        xi = np.concatenate([phi, rng.normal(size=3)])
        T = se3_exp(xi)
        assert np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-10)
        assert np.allclose(se3_exp(se3_log(T)), T, atol=1e-8)
    # batched == single
    X = rng.normal(size=(50, 6))
    assert np.allclose(se3_exp(X)[7], se3_exp(X[7]))
    assert np.allclose(se3_log(se3_exp(X))[3], se3_log(se3_exp(X[3])))


def test_adjoint_identity():
    """T Exp(xi) T^-1 == Exp(Ad(T) xi)."""
    T, xi = _rand_T(), rng.normal(size=6) * 0.3
    assert np.allclose(T @ se3_exp(xi) @ se3_inv(T), se3_exp(adjoint(T) @ xi), atol=1e-10)


def test_between_jacobians_numerically():
    """Analytic Jacobians of r = Log(Z^-1 Ti^-1 Tj) w.r.t. right perturbations."""
    Ti, Tj = _rand_T(), _rand_T()
    Z = se3_inv(Ti) @ Tj @ se3_exp(rng.normal(size=6) * 0.05)       # slightly inconsistent
    Zi = se3_inv(Z)

    def r(Ti_, Tj_):
        return se3_log(Zi @ se3_inv(Ti_) @ Tj_)

    r0 = r(Ti, Tj)
    Jj = jr_inv(r0)
    Ji = -jr_inv(r0) @ adjoint(se3_inv(Tj) @ Ti)
    h = 1e-6
    Ni, Nj = np.zeros((6, 6)), np.zeros((6, 6))
    for k in range(6):
        d = np.zeros(6); d[k] = h
        Ni[:, k] = (r(Ti @ se3_exp(d), Tj) - r(Ti @ se3_exp(-d), Tj)) / (2 * h)
        Nj[:, k] = (r(Ti, Tj @ se3_exp(d)) - r(Ti, Tj @ se3_exp(-d))) / (2 * h)
    assert np.allclose(Ni, Ji, atol=2e-4), np.abs(Ni - Ji).max()
    assert np.allclose(Nj, Jj, atol=2e-4), np.abs(Nj - Jj).max()


def _drifting_square(n=80, loop_every=20):
    """Ground-truth circle trajectory, odometry with drift, and exact loop closures."""
    gt = []
    for k in range(n):
        a = 2 * np.pi * k / n
        gt.append(se3_exp(np.array([0, 0, a + np.pi / 2, 0, 0, 0])) @ np.eye(4))
        gt[-1][:3, 3] = [3 * np.cos(a), 3 * np.sin(a), 0.1 * np.sin(3 * a)]
    gt = np.array(gt)
    odo = [se3_inv(gt[k]) @ gt[k + 1] @ se3_exp(np.array([0, 0, 0.004, 0.003, 0, 0]) +
                                                 rng.normal(size=6) * 1e-3) for k in range(n - 1)]
    vio = [gt[0]]
    for Z in odo:
        vio.append(vio[-1] @ Z)
    vio = np.array(vio)
    loops = [(k, k + n // 2) for k in range(0, n // 2, loop_every // 2)]
    return gt, vio, odo, loops


def _graph(vio, odo, gt, loops, huber=3.0):
    g = PoseGraph(len(vio))
    g.add_prior(0, vio[0], sqrt_info_from_sigmas(1e-4, 1e-4))
    for k, Z in enumerate(odo):
        g.add_between(k, k + 1, Z, sqrt_info_from_sigmas(0.003, 0.004))
    for i, j in loops:
        g.add_between(i, j, se3_inv(gt[i]) @ gt[j], sqrt_info_from_sigmas(0.002, 0.01), kind=LOOP, huber_k=huber)
    return g


def test_no_loop_graph_keeps_vio_poses():
    """Sanity check of the assignment: without loop factors the optimum is the VIO chain."""
    gt, vio, odo, _ = _drifting_square()
    g = _graph(vio, odo, gt, [])
    res = PoseGraphOptimizer().optimize(g, vio)
    assert res.initial_cost["total"] < 1e-12
    assert np.abs(res.poses - vio).max() < 1e-8


def test_loops_reduce_drift_and_cost():
    gt, vio, odo, loops = _drifting_square()
    g = _graph(vio, odo, gt, loops)
    res = PoseGraphOptimizer().optimize(g, vio)
    assert res.converged and res.final_cost["total"] < 0.1 * res.initial_cost["total"]
    e0 = np.linalg.norm(vio[:, :3, 3] - gt[:, :3, 3], axis=1).mean()
    e1 = np.linalg.norm(res.poses[:, :3, 3] - gt[:, :3, 3], axis=1).mean()
    assert e1 < 0.3 * e0, (e0, e1)


def test_matches_scipy_least_squares():
    """Same optimum as SciPy's trust-region solver (Huber on the loop factors)."""
    from scipy.optimize import least_squares
    gt, vio, odo, loops = _drifting_square(n=40, loop_every=10)
    loops = loops + [(3, 25)]                                     # one wrong loop
    g = _graph(vio, odo, gt, loops, huber=2.0)
    bad = g.factors[-1]
    bad.Z = bad.Z @ se3_exp(np.array([0.2, 0, 0, 0.5, 0.3, 0]))
    opt = PoseGraphOptimizer(max_iterations=200)
    res = opt.optimize(g, vio)

    def fun(x):
        X = vio @ se3_exp(x.reshape(-1, 6))
        out = []
        for f in g.factors:
            if f.kind == "prior":
                r = se3_log(se3_inv(f.Z) @ X[f.i])
            else:
                r = se3_log(se3_inv(f.Z) @ se3_inv(X[f.i]) @ X[f.j])
            e = f.L @ r
            s = e @ e
            if np.isfinite(f.huber_k) and np.sqrt(s) > f.huber_k:     # Huber as scaled residual
                e = e * np.sqrt((2 * f.huber_k * np.sqrt(s) - f.huber_k ** 2) / s)
            out.append(e)
        return np.concatenate(out)

    ls = least_squares(fun, np.zeros(6 * len(vio)), method="trf", xtol=1e-12, ftol=1e-12, gtol=1e-12)
    F_scipy = 0.5 * float(fun(ls.x) @ fun(ls.x))
    assert abs(res.final_cost["total"] - F_scipy) <= 1e-3 * F_scipy + 1e-9, (res.final_cost["total"], F_scipy)
    # the wrong loop is down-weighted: its Mahalanobis distance stays large
    assert res.final_chi2[-1] > 2.0 ** 2


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
