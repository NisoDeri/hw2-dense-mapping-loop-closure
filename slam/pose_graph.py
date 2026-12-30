"""
PoseGraph + PoseGraphOptimizer: SE(3) factor-graph optimisation with Levenberg-Marquardt
(assignment section 1.4; course: SLAM optimisation lecture - Gauss-Newton / LM).

Nodes      : body poses T_i = T_WB(i) in SE(3)   (here: every VIO frame).
Factors    : * prior on the first pose        r_0  = Log( Z_0^-1 T_0 )
             * odometry (consecutive VIO)     r_ij = Log( Z_ij^-1 T_i^-1 T_j ),  Z_ij = T_WB(i)^-1 T_WB(j)
             * loop closures (visual PnP)     same residual, robust Huber kernel
Cost       : F = 1/2 [ ||r_0||^2_Om + sum_odo ||r||^2_Om + sum_loop rho(||r||^2_Om) ]
             rho = Huber on the Mahalanobis distance s = r^T Om r:
                   rho(s) = s                 if sqrt(s) <= k
                          = 2 k sqrt(s) - k^2 otherwise
Solver     : iteratively re-weighted Gauss-Newton with Levenberg-Marquardt damping
                 (J^T W J + lambda diag(J^T W J)) delta = -J^T W e
             on the whitened residuals e = L r (Om = L^T L), sparse Cholesky-like solve
             (SuperLU), update on the right  T_i <- T_i Exp(delta_i).  A step is accepted
             only if the true (robust) cost decreases; otherwise lambda is increased.

GTSAM has no wheels for Windows / Python 3.11, so this optimiser is implemented here and
verified against finite differences and SciPy's least_squares in tests/test_pose_graph.py.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .se3 import adjoint, jr_inv, se3_exp, se3_inv, se3_log

ODOMETRY, LOOP, PRIOR = "odometry", "loop", "prior"


def sqrt_info_from_sigmas(sig_rot: float, sig_trans: float) -> np.ndarray:
    """Diagonal square-root information L = diag(1/sigma) for xi = [phi; rho]."""
    return np.diag(1.0 / np.array([sig_rot] * 3 + [sig_trans] * 3, dtype=np.float64))


@dataclass
class Factor:
    kind: str                     # prior | odometry | loop
    i: int                        # first node (prior: the node)
    j: int                        # second node (prior: -1)
    Z: np.ndarray                 # 4x4 measurement
    L: np.ndarray                 # 6x6 square-root information (Om = L^T L)
    huber_k: float = np.inf       # robust kernel threshold on the Mahalanobis distance
    tag: dict = field(default_factory=dict)


class PoseGraph:
    def __init__(self, n_nodes: int):
        self.n = int(n_nodes)
        self.factors: List[Factor] = []

    # --------------------------------------------------------------- building
    def add_prior(self, i: int, Z: np.ndarray, L: np.ndarray, **tag):
        self.factors.append(Factor(PRIOR, i, -1, np.asarray(Z, float), np.asarray(L, float), np.inf, tag))

    def add_between(self, i: int, j: int, Z: np.ndarray, L: np.ndarray, kind: str = ODOMETRY,
                    huber_k: float = np.inf, **tag):
        assert 0 <= i < self.n and 0 <= j < self.n and i != j
        self.factors.append(Factor(kind, int(i), int(j), np.asarray(Z, float), np.asarray(L, float),
                                   float(huber_k), tag))

    def copy_without(self, kinds=(), drop_ids=()) -> "PoseGraph":
        """New graph without factors of the given kinds / indices (same nodes)."""
        g = PoseGraph(self.n)
        drop = set(drop_ids)
        g.factors = [f for k, f in enumerate(self.factors) if f.kind not in kinds and k not in drop]
        return g

    def counts(self) -> Dict[str, int]:
        c = {"nodes": self.n, PRIOR: 0, ODOMETRY: 0, LOOP: 0}
        for f in self.factors:
            c[f.kind] += 1
        c["factors"] = len(self.factors)
        return c


@dataclass
class OptimizationResult:
    poses: np.ndarray
    initial_cost: dict
    final_cost: dict
    iterations: int
    history: list
    converged: bool
    message: str
    time_s: float
    final_chi2: np.ndarray        # per factor Mahalanobis distance^2 at the solution


class PoseGraphOptimizer:
    def __init__(self, max_iterations: int = 100, lambda_init: float = 1e-4,
                 rel_cost_tol: float = 1e-10, step_tol: float = 1e-10, verbose: bool = False):
        self.max_iterations = max_iterations
        self.lambda_init = lambda_init
        self.rel_cost_tol = rel_cost_tol
        self.step_tol = step_tol
        self.verbose = verbose

    # ------------------------------------------------------------ vectorise
    @staticmethod
    def _pack(graph: PoseGraph):
        fs = graph.factors
        pri = [f for f in fs if f.kind == PRIOR]
        btw = [f for f in fs if f.kind != PRIOR]
        P = {"i": np.array([f.i for f in pri], int),
             "Zinv": se3_inv(np.array([f.Z for f in pri]).reshape(-1, 4, 4)),
             "L": np.array([f.L for f in pri]).reshape(-1, 6, 6),
             "idx": np.array([k for k, f in enumerate(fs) if f.kind == PRIOR], int)}
        B = {"i": np.array([f.i for f in btw], int), "j": np.array([f.j for f in btw], int),
             "Zinv": se3_inv(np.array([f.Z for f in btw]).reshape(-1, 4, 4)),
             "L": np.array([f.L for f in btw]).reshape(-1, 6, 6),
             "k": np.array([f.huber_k for f in btw], float),
             "kind": np.array([f.kind for f in btw]),
             "idx": np.array([k for k, f in enumerate(fs) if f.kind != PRIOR], int)}
        return P, B

    @staticmethod
    def _residuals(P, B, X):
        """Raw residuals r (6) for priors and between factors."""
        rp = se3_log(P["Zinv"] @ X[P["i"]]) if len(P["i"]) else np.zeros((0, 6))
        if len(B["i"]):
            E = B["Zinv"] @ se3_inv(X[B["i"]]) @ X[B["j"]]
            rb = se3_log(E)
        else:
            rb = np.zeros((0, 6))
        return rp, rb

    @staticmethod
    def _robust(s, k):
        """Huber on the Mahalanobis distance: cost rho(s) and IRLS weight rho'(s)."""
        d = np.sqrt(np.maximum(s, 0.0))
        robust = np.isfinite(k)
        kk = np.where(robust, k, 0.0)
        inl = ~robust | (d <= kk)
        rho = np.where(inl, s, 2.0 * kk * d - kk * kk)
        w = np.where(inl, 1.0, kk / np.maximum(d, 1e-12))
        return rho, w

    def cost(self, graph: PoseGraph, X: np.ndarray, _packed=None) -> dict:
        P, B = _packed or self._pack(graph)
        rp, rb = self._residuals(P, B, X)
        ep = np.einsum("nij,nj->ni", P["L"], rp)
        eb = np.einsum("nij,nj->ni", B["L"], rb)
        sp_ = (ep ** 2).sum(1)
        sb = (eb ** 2).sum(1)
        rho_b, _ = self._robust(sb, B["k"])
        out = {"prior": 0.5 * float(sp_.sum()), "odometry": 0.0, "loop": 0.0}
        for kind in (ODOMETRY, LOOP):
            m = B["kind"] == kind
            out[kind] = 0.5 * float(rho_b[m].sum())
        out["total"] = out["prior"] + out["odometry"] + out["loop"]
        chi2 = np.zeros(len(graph.factors))
        chi2[P["idx"]] = sp_
        chi2[B["idx"]] = sb
        out["_chi2"] = chi2
        return out

    # ------------------------------------------------------------ linearise
    def _linearize(self, P, B, X):
        n = len(X)
        rp, rb = self._residuals(P, B, X)
        rows, cols, vals, e_all = [], [], [], []
        r0 = 0
        blk_r = np.repeat(np.arange(6), 6)          # row offsets inside a 6x6 block
        blk_c = np.tile(np.arange(6), 6)
        if len(P["i"]):
            Jp = np.einsum("nij,njk->nik", P["L"], jr_inv(rp))            # (m,6,6)
            ep = np.einsum("nij,nj->ni", P["L"], rp)
            m = len(P["i"])
            rr = r0 + 6 * np.arange(m)[:, None] + blk_r[None]
            cc = 6 * P["i"][:, None] + blk_c[None]
            rows.append(rr.ravel()); cols.append(cc.ravel()); vals.append(Jp.reshape(m, 36).ravel())
            e_all.append(ep.ravel()); r0 += 6 * m
        if len(B["i"]):
            m = len(B["i"])
            Jinv = jr_inv(rb)
            Ad = adjoint(se3_inv(X[B["j"]]) @ X[B["i"]])
            Jj = np.einsum("nij,njk->nik", B["L"], Jinv)
            Ji = -np.einsum("nij,njk->nik", Jj, Ad)
            eb = np.einsum("nij,nj->ni", B["L"], rb)
            s = (eb ** 2).sum(1)
            _, w = self._robust(s, B["k"])
            sw = np.sqrt(w)[:, None]
            Ji, Jj, eb = Ji * sw[:, :, None], Jj * sw[:, :, None], eb * sw
            rr = r0 + 6 * np.arange(m)[:, None] + blk_r[None]
            for J, nodes in ((Ji, B["i"]), (Jj, B["j"])):
                cc = 6 * nodes[:, None] + blk_c[None]
                rows.append(rr.ravel()); cols.append(cc.ravel()); vals.append(J.reshape(m, 36).ravel())
            e_all.append(eb.ravel()); r0 += 6 * m
        J = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(r0, 6 * n)).tocsr()
        return J, np.concatenate(e_all)

    # ------------------------------------------------------------- optimise
    def optimize(self, graph: PoseGraph, X0: np.ndarray) -> OptimizationResult:
        tic = time.time()
        X = np.array(X0, dtype=np.float64).copy()
        packed = self._pack(graph)
        c0 = self.cost(graph, X, packed)
        F = c0["total"]
        lam = self.lambda_init
        hist = [{"iter": 0, "cost": F, "lambda": lam, "step": 0.0}]
        converged, msg, it = False, "max iterations", 0
        for it in range(1, self.max_iterations + 1):
            J, e = self._linearize(*packed, X)
            H = (J.T @ J).tocsc()
            g = J.T @ e
            dH = H.diagonal()
            accepted = False
            while lam < 1e12:
                A = H + sp.diags(lam * np.maximum(dH, 1e-9), format="csc")
                delta = spla.spsolve(A, -g)
                Xn = X @ se3_exp(delta.reshape(-1, 6))
                cn = self.cost(graph, Xn, packed)
                if cn["total"] < F:
                    accepted = True
                    break
                lam *= 10.0
            if not accepted:
                converged, msg = True, "no cost decrease possible (local minimum)"
                break
            step = float(np.linalg.norm(delta))
            rel = (F - cn["total"]) / max(F, 1e-300)
            X, F = Xn, cn["total"]
            lam = max(lam / 10.0, 1e-12)
            hist.append({"iter": it, "cost": F, "lambda": lam, "step": step})
            if self.verbose:
                print(f"  LM it {it:3d}  cost {F:.6e}  lambda {lam:.1e}  |delta| {step:.3e}")
            if rel < self.rel_cost_tol or step < self.step_tol:
                converged, msg = True, "converged (relative cost decrease / step below tolerance)"
                break
        cf = self.cost(graph, X, packed)
        chi2 = cf.pop("_chi2")
        c0.pop("_chi2", None)
        return OptimizationResult(X, c0, cf, it, hist, converged, msg, time.time() - tic, chi2)
