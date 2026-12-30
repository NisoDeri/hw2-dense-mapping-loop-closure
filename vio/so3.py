"""Small SO(3) helpers (rotation matrices, lecture VIO1 + IMU lecture slide 38)."""
import numpy as np


def skew(w: np.ndarray) -> np.ndarray:
    """[w]x : the 3x3 matrix with [w]x v = w x v."""
    x, y, z = w
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def exp_so3(phi: np.ndarray) -> np.ndarray:
    """Rotation-matrix exponential Exp(phi) (Rodrigues formula).
    Used for R_{k+1} = R_k Exp((w - b_g) dt): rotations do not commute, so we never
    add Euler angles."""
    th = float(np.linalg.norm(phi))
    if th < 1e-10:
        return np.eye(3) + skew(phi)
    a = phi / th
    A = skew(a)
    return np.eye(3) + np.sin(th) * A + (1.0 - np.cos(th)) * (A @ A)


def log_so3(R: np.ndarray) -> np.ndarray:
    """Inverse of exp_so3: rotation vector phi with Exp(phi) = R."""
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-10:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - th < 1e-6:                       # near 180 deg
        k = int(np.argmax(np.diag(R)))
        v = R[:, k] + np.eye(3)[k]
        v /= np.linalg.norm(v)
        return th * v
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return th / (2.0 * np.sin(th)) * w


def orthonormalize(R: np.ndarray) -> np.ndarray:
    """Project a nearly-orthogonal matrix back onto SO(3) (keeps det = +1)."""
    U, _, Vt = np.linalg.svd(R)
    Rn = U @ Vt
    if np.linalg.det(Rn) < 0:
        U[:, -1] *= -1
        Rn = U @ Vt
    return Rn
