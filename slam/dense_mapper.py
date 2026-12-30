"""
DenseMapper: back-projection of the calibrated AI depth maps and fusion of the keyframe
point clouds into one global map (assignment section 1.2).

Per keyframe k (camera C = rectified cam0, intrinsics K_rect of the rectified 752x480 image):
    Z = D(u,v),  X = (u - cx) Z / fx,  Y = (v - cy) Z / fy          (valid pixels only,
                                                                       every `stride` pixel)
    P_W = T_WB(k) T_BC P_C        (T_BC = rectified cam0 -> body, from the calibration)
The grey value of the pixel is kept as the point colour.

Global map = concatenation of all keyframe clouds, then (identical settings for the
original and the optimised map):
    1. voxel down-sampling (`voxel_size`, Open3D, colours averaged in each voxel)
    2. statistical outlier removal (`sor_neighbors`, `sor_std_ratio`)
The camera-frame clouds are computed once and cached, so the optimised map is rebuilt from
the SAME depth maps, keyframes and filters with the optimised keyframe poses (each keyframe
gets its own corrected pose: this is not one rigid transform of the whole map).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass
class MapConfig:
    voxel_size: float = 0.03
    sor_neighbors: int = 20
    sor_std_ratio: float = 2.0


@dataclass
class KeyframeCloud:
    kf_id: int
    points_c: np.ndarray        # (M,3) float32, camera frame [m]
    intensity: np.ndarray       # (M,) uint8 grey value
    pixels: np.ndarray          # (M,2) int16 (u,v) – for diagnostics


def backproject(D: np.ndarray, valid: np.ndarray, gray: np.ndarray, K: np.ndarray, stride: int,
                kf_id: int = -1) -> KeyframeCloud:
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    v, u = np.mgrid[0:D.shape[0]:stride, 0:D.shape[1]:stride]
    m = valid[v, u]
    u, v = u[m], v[m]
    Z = D[v, u].astype(np.float64)
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy
    return KeyframeCloud(kf_id, np.column_stack([X, Y, Z]).astype(np.float32), gray[v, u].astype(np.uint8),
                         np.column_stack([u, v]).astype(np.int16))


def transform_points(T: np.ndarray, P: np.ndarray) -> np.ndarray:
    return (T[:3, :3] @ P.T).T + T[:3, 3]


class DenseMapper:
    def __init__(self, T_BC: np.ndarray, cfg: MapConfig = None):
        self.T_BC = np.asarray(T_BC, float)
        self.cfg = cfg or MapConfig()

    def world_cloud(self, kc: KeyframeCloud, T_WB: np.ndarray) -> np.ndarray:
        """P_W = T_WB(k) T_BC P_C."""
        return transform_points(T_WB @ self.T_BC, kc.points_c.astype(np.float64))

    def build(self, clouds: List[KeyframeCloud], poses: Dict[int, np.ndarray]):
        """Merge keyframe clouds with the given keyframe poses {kf_id: T_WB}; returns an
        Open3D point cloud and point-count statistics."""
        import open3d as o3d
        P, C = [], []
        for kc in clouds:
            if kc.kf_id not in poses or len(kc.points_c) == 0:
                continue
            P.append(self.world_cloud(kc, poses[kc.kf_id]))
            C.append(kc.intensity)
        P = np.vstack(P)
        g = np.concatenate(C).astype(np.float64) / 255.0
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
        pcd.colors = o3d.utility.Vector3dVector(np.repeat(g[:, None], 3, axis=1))
        n_raw = len(P)
        pcd = pcd.voxel_down_sample(self.cfg.voxel_size)
        n_vox = len(pcd.points)
        pcd, _ = pcd.remove_statistical_outlier(self.cfg.sor_neighbors, self.cfg.sor_std_ratio)
        stats = {"keyframes": len(C), "raw_points": int(n_raw), "after_voxel": int(n_vox),
                 "after_outlier_removal": int(len(pcd.points)), "voxel_size_m": self.cfg.voxel_size}
        return pcd, stats

    @staticmethod
    def save_ply(pcd, path: str):
        """Binary PLY (x, y, z float32 + grey value as RGB); NumPy writer, see ply_io.py."""
        from .ply_io import write_ply
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        write_ply(path, np.asarray(pcd.points), np.asarray(pcd.colors))

    # --------------------------------------------------------------- cache io
    @staticmethod
    def save_clouds(clouds: List[KeyframeCloud], path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez_compressed(path,
                            kf_ids=np.array([c.kf_id for c in clouds]),
                            sizes=np.array([len(c.points_c) for c in clouds]),
                            points=np.vstack([c.points_c for c in clouds]).astype(np.float32),
                            intensity=np.concatenate([c.intensity for c in clouds]),
                            pixels=np.vstack([c.pixels for c in clouds]))

    @staticmethod
    def load_clouds(path: str) -> List[KeyframeCloud]:
        z = np.load(path)
        P, I, U = z["points"], z["intensity"], z["pixels"]          # decompress once
        out, s = [], 0
        for k, n in zip(z["kf_ids"], z["sizes"]):
            out.append(KeyframeCloud(int(k), P[s:s + n], I[s:s + n], U[s:s + n]))
            s += n
        return out
