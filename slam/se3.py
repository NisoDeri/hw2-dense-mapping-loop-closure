"""
SE(3) Lie-group helpers for the pose graph (batched NumPy implementation).

Conventions (documented in README, "Coordinate conventions"):
  * T_AB is the 4x4 rigid transform that maps coordinates from frame B into frame A:
        p_A = T_AB p_B   (homogeneous).  T_WB(k) = body pose of frame k in the world W.
  * Tangent vector xi = [phi; rho] in R^6: phi = rotation part (rad), rho = translation part (m).
    The rotation-first ordering is the same as GTSAM's Pose3, so the noise sigmas are given as
    (rot, rot, rot, trans, trans, trans).
  * Exp: se(3) -> SE(3),   Exp([phi; rho]) = [[Exp(phi), V(phi) rho], [0, 1]]
    Log: SE(3) -> se(3)    (exact inverse, uses V^-1)
  * Perturbations are applied on the RIGHT:  T <- T Exp(delta)   (delta in the body frame).

Jacobians used by the optimiser (right perturbation, r = Log(E)):
    Log(E Exp(d))           ~= r + Jr^-1(r) d
    Jr^-1(xi)               ~= I + 1/2 ad(xi) + 1/12 ad(xi)^2        (series, |xi| small)
    Ad(T) = [[R, 0], [t^ R, R]]  for xi = [phi; rho]
    ad(xi) = [[phi^, 0], [rho^, phi^]]
"""
from __future__ import annotations

import numpy as np

_EPS = 1e-10


# ----------------------------------------------------------------------------- SO(3)
def hat(w: np.ndarray) -> np.ndarray:
    """Batched skew matrix: (...,3) -> (...,3,3) with hat(w) v = w x v."""
    w = np.asarray(w, dtype=np.float64)
    O = np.zeros(w.shape[:-1] + (3, 3))
    O[..., 0, 1], O[..., 0, 2] = -w[..., 2], w[..., 1]
    O[..., 1, 0], O[..., 1, 2] = w[..., 2], -w[..., 0]
    O[..., 2, 0], O[..., 2, 1] = -w[..., 1], w[..., 0]
    return O


def so3_exp(phi: np.ndarray) -> np.ndarray:
    """Rodrigues formula, batched: (...,3) -> (...,3,3)."""
    phi = np.asarray(phi, dtype=np.float64)
    th = np.linalg.norm(phi, axis=-1)[..., None, None]
    K = hat(phi)
    K2 = K @ K
    small = th < 1e-6
    ths = np.where(small, 1.0, th)
    a = np.where(small, 1.0 - th ** 2 / 6.0, np.sin(ths) / ths)
    b = np.where(small, 0.5 - th ** 2 / 24.0, (1.0 - np.cos(ths)) / ths ** 2)
    return np.eye(3) + a * K + b * K2


def so3_log(R: np.ndarray) -> np.ndarray:
    """Inverse of so3_exp, batched: (...,3,3) -> (...,3). Robust near 0 and near pi."""
    R = np.asarray(R, dtype=np.float64)
    single = R.ndim == 2
    R = R.reshape(-1, 3, 3)
    tr = np.clip((np.trace(R, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    th = np.arccos(tr)
    vee = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], axis=1)
    out = np.empty((len(R), 3))
    small = th < 1e-6
    near_pi = (np.pi - th) < 1e-4
    reg = ~small & ~near_pi
    out[small] = 0.5 * vee[small] * (1.0 + th[small, None] ** 2 / 6.0)
    out[reg] = (th[reg] / (2.0 * np.sin(th[reg])))[:, None] * vee[reg]
    for i in np.where(near_pi)[0]:                 # rare: axis from the diagonal
        k = int(np.argmax(np.diag(R[i])))
        v = R[i][:, k] + np.eye(3)[k]
        v /= np.linalg.norm(v)
        out[i] = th[i] * v
    return out[0] if single else out


def _V(phi: np.ndarray) -> np.ndarray:
    """Left Jacobian of SO(3) (the 'V' matrix of SE(3) Exp), batched."""
    th = np.linalg.norm(phi, axis=-1)[..., None, None]
    K = hat(phi)
    small = th < 1e-6
    ths = np.where(small, 1.0, th)
    b = np.where(small, 0.5 - th ** 2 / 24.0, (1.0 - np.cos(ths)) / ths ** 2)
    c = np.where(small, 1.0 / 6.0 - th ** 2 / 120.0, (ths - np.sin(ths)) / ths ** 3)
    return np.eye(3) + b * K + c * (K @ K)


def _V_inv(phi: np.ndarray) -> np.ndarray:
    th = np.linalg.norm(phi, axis=-1)[..., None, None]
    K = hat(phi)
    small = th < 1e-6
    ths = np.where(small, 1.0, th)
    # coefficient of K^2: (1/th^2) (1 - th sin th / (2 (1 - cos th)))  -> 1/12 as th -> 0
    d = np.where(small, 1.0 / 12.0 + th ** 2 / 720.0,
                 (1.0 - ths * np.sin(ths) / (2.0 * (1.0 - np.cos(ths)))) / ths ** 2)
    return np.eye(3) - 0.5 * K + d * (K @ K)


# ----------------------------------------------------------------------------- SE(3)
def se3_exp(xi: np.ndarray) -> np.ndarray:
    """xi = [phi; rho] (...,6) -> T (...,4,4)."""
    xi = np.asarray(xi, dtype=np.float64)
    phi, rho = xi[..., :3], xi[..., 3:]
    T = np.zeros(xi.shape[:-1] + (4, 4))
    T[..., :3, :3] = so3_exp(phi)
    T[..., :3, 3] = np.einsum("...ij,...j->...i", _V(phi), rho)
    T[..., 3, 3] = 1.0
    return T


def se3_log(T: np.ndarray) -> np.ndarray:
    """T (...,4,4) -> xi = [phi; rho] (...,6), exact inverse of se3_exp."""
    T = np.asarray(T, dtype=np.float64)
    phi = so3_log(T[..., :3, :3])
    rho = np.einsum("...ij,...j->...i", _V_inv(phi), T[..., :3, 3])
    return np.concatenate([phi, rho], axis=-1)


def se3_inv(T: np.ndarray) -> np.ndarray:
    """[R t]^-1 = [R^T, -R^T t], batched."""
    T = np.asarray(T, dtype=np.float64)
    Ti = np.zeros_like(T)
    Rt = np.swapaxes(T[..., :3, :3], -1, -2)
    Ti[..., :3, :3] = Rt
    Ti[..., :3, 3] = -np.einsum("...ij,...j->...i", Rt, T[..., :3, 3])
    Ti[..., 3, 3] = 1.0
    return Ti


def adjoint(T: np.ndarray) -> np.ndarray:
    """Ad(T) for xi = [phi; rho]:  Ad = [[R, 0], [t^ R, R]],  T Exp(xi) T^-1 = Exp(Ad xi)."""
    T = np.asarray(T, dtype=np.float64)
    R, t = T[..., :3, :3], T[..., :3, 3]
    A = np.zeros(T.shape[:-2] + (6, 6))
    A[..., :3, :3] = R
    A[..., 3:, 3:] = R
    A[..., 3:, :3] = hat(t) @ R
    return A


def ad(xi: np.ndarray) -> np.ndarray:
    """Small adjoint ad(xi) = [[phi^, 0], [rho^, phi^]]."""
    xi = np.asarray(xi, dtype=np.float64)
    A = np.zeros(xi.shape[:-1] + (6, 6))
    P = hat(xi[..., :3])
    A[..., :3, :3] = P
    A[..., 3:, 3:] = P
    A[..., 3:, :3] = hat(xi[..., 3:])
    return A


def jr_inv(xi: np.ndarray) -> np.ndarray:
    """Inverse right Jacobian of SE(3), second-order series (accurate for |xi| << 1)."""
    A = ad(xi)
    return np.eye(6) + 0.5 * A + (A @ A) / 12.0


# ----------------------------------------------------------------------------- misc
def make_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.ravel(t)
    return T


def rot_angle_deg(R: np.ndarray) -> np.ndarray:
    """Rotation angle(s) of rotation matrix/matrices in degrees."""
    return np.degrees(np.linalg.norm(so3_log(R), axis=-1))


def pose_distance(Ta: np.ndarray, Tb: np.ndarray):
    """(translation distance [m], rotation angle [deg]) between poses (batched)."""
    D = se3_inv(Ta) @ Tb
    return np.linalg.norm(D[..., :3, 3], axis=-1), rot_angle_deg(D[..., :3, :3])
