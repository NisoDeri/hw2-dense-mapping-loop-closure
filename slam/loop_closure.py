"""
LoopClosureDetector: visual loop closures between NON-consecutive keyframes
(assignment section 1.3).

1. Keyframe features (HW1 front end, StereoVisualOdometry._stereo_frame): ORB on the
   rectified left image (grid bucketing), stereo Hamming matching on the epipolar row,
   sub-pixel disparity, triangulation -> 3D points in the keyframe camera frame + their
   ORB descriptors.

2. Candidate retrieval for the current keyframe j among earlier keyframes i with
   t_j - t_i >= min_time_gap_s (temporally nearby keyframes are excluded):
     * baseline (ORB/Hamming): score(i,j) = number of descriptor matches between the 3D
       points of i and the ORB features of j that pass the ratio test and the Hamming
       limit; the `orb_top_k` best i with score >= min_orb_score are candidates.
     * learned (optional supplement): cosine similarity of the DINOv2 global descriptors
       produced by the depth network's encoder (no extra model); `learned_top_k` best i
       with similarity >= min_learned_sim are added.
   Every candidate, whatever the retrieval, goes through the SAME geometric verification.

3. Geometric verification: mutual Hamming matching (ratio, max distance) of the 3D points
   of the EARLIER keyframe i with the 2D features of the current keyframe j, then
   PnP-RANSAC (P3P minimal sets) and Levenberg-Marquardt refinement on the inliers:
        T_CjCi  (maps points from camera i into camera j).
   Accepted only if ALL hold:  #inliers, inlier ratio, reprojection RMSE, positive depth of
   all inliers in both cameras, image coverage of the inliers, plausible relative motion,
   forward/backward (two-way PnP) consistency and a drift gate against the VIO relative
   pose (the loop must be closer to the VIO motion than to its inverse: direction check).

4. Measurement for the pose graph, in the BODY frame (T_BC = rectified cam0 -> body):
        Z_ij = T_BiBj = T_BC  T_CiCj  T_CB ,   T_CiCj = T_CjCi^-1
   so that Z_ij is comparable with inverse(T_WB(i)) T_WB(j) (same direction as odometry).
   Noise: isotropic rot/trans sigmas from the PnP Gauss-Newton covariance
   sigma_px^2 (J^T J)^-1, inflated and floored (README, "Factor noise").
"""
from __future__ import annotations

import csv
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import cv2
import numpy as np

from .se3 import make_T, pose_distance, se3_inv


@dataclass
class LoopConfig:
    min_time_gap_s: float = 15.0
    # retrieval
    orb_top_k: int = 3
    min_orb_score: int = 25
    learned_top_k: int = 3            # 0 = ORB baseline only
    min_learned_sim: float = 0.80
    # descriptor matching
    ratio: float = 0.8
    max_hamming: int = 64
    min_matches: int = 30
    # PnP
    pnp_reproj_err: float = 2.0
    pnp_iterations: int = 1000
    pnp_confidence: float = 0.999
    # validation
    min_inliers: int = 40
    min_inlier_ratio: float = 0.30
    max_rmse_px: float = 1.2
    min_coverage_cells: int = 6       # occupied cells of a 4x6 image grid
    max_translation_m: float = 3.0
    max_rotation_deg: float = 60.0
    max_two_way_trans_m: float = 0.05
    max_two_way_rot_deg: float = 1.0
    max_drift_trans_m: float = 1.0    # |loop - VIO relative pose| (VIO drift is < this)
    max_drift_rot_deg: float = 10.0
    max_loops_per_keyframe: int = 2
    # factor noise
    cov_inflation: float = 3.0
    sigma_rot_floor_deg: float = 0.2
    sigma_trans_floor_m: float = 0.02


@dataclass
class KFFeatures:
    kf_id: int
    kps: np.ndarray            # (N,2) all ORB keypoints of the left image
    des: np.ndarray            # (N,32)
    pts3d: np.ndarray          # (M,3) stereo points, camera frame
    des3d: np.ndarray          # (M,32)
    pix3d: np.ndarray          # (M,2)
    pix3d_kp_idx: Optional[np.ndarray] = None


@dataclass
class LoopCandidate:
    kf_i: int
    kf_j: int
    retrieval: str
    orb_score: int = 0
    learned_sim: float = float("nan")
    accepted: bool = False
    reason: str = ""
    n_matches: int = 0
    n_inliers: int = 0
    inlier_ratio: float = 0.0
    rmse_px: float = float("nan")
    coverage_cells: int = 0
    rel_trans_m: float = float("nan")
    rel_rot_deg: float = float("nan")
    two_way_trans_m: float = float("nan")
    two_way_rot_deg: float = float("nan")
    drift_trans_m: float = float("nan")      # |Z_loop vs Z_vio|
    drift_rot_deg: float = float("nan")
    inverse_trans_m: float = float("nan")    # |inv(Z_loop) vs Z_vio|  (direction check)
    sigma_rot_deg: float = float("nan")
    sigma_trans_m: float = float("nan")
    Z: Optional[np.ndarray] = field(default=None, repr=False)          # T_BiBj
    T_CjCi: Optional[np.ndarray] = field(default=None, repr=False)
    pix_i: Optional[np.ndarray] = field(default=None, repr=False)      # matched pixels in i
    pix_j: Optional[np.ndarray] = field(default=None, repr=False)      # matched pixels in j
    inlier_mask: Optional[np.ndarray] = field(default=None, repr=False)


class LoopClosureDetector:
    def __init__(self, K: np.ndarray, T_BC: np.ndarray, image_size, cfg: LoopConfig = None):
        self.K = np.asarray(K, float)
        self.T_BC = np.asarray(T_BC, float)
        self.T_CB = se3_inv(self.T_BC)
        self.w, self.h = image_size
        self.cfg = cfg or LoopConfig()
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    # ------------------------------------------------------------ features
    @staticmethod
    def features_from_vo(vo, L, R, kf_id) -> KFFeatures:
        fr = vo._stereo_frame(L, R)
        kps = np.array([k.pt for k in fr.kps_left], np.float64).reshape(-1, 2)
        return KFFeatures(kf_id, kps, fr.des_left, fr.points3d.astype(np.float64), fr.des3d, fr.pix3d.astype(np.float64))

    # ------------------------------------------------------------ matching
    def _ratio_matches(self, d_query, d_train):
        if len(d_query) < 2 or len(d_train) < 2:
            return []
        out = []
        for m in self.matcher.knnMatch(d_query, d_train, k=2):
            if len(m) == 2 and m[0].distance <= self.cfg.max_hamming and m[0].distance < self.cfg.ratio * m[1].distance:
                out.append(m[0])
        return out

    def orb_score(self, fi: KFFeatures, fj: KFFeatures) -> int:
        return len(self._ratio_matches(fi.des3d, fj.des))

    def _mutual_matches(self, d_query, d_train):
        fwd = self._ratio_matches(d_query, d_train)
        if not fwd:
            return np.zeros(0, int), np.zeros(0, int)
        bwd = {m.queryIdx: m.trainIdx for m in self.matcher.match(d_train, d_query)}
        q, t = [], []
        for m in fwd:
            if bwd.get(m.trainIdx) == m.queryIdx:
                q.append(m.queryIdx); t.append(m.trainIdx)
        return np.array(q, int), np.array(t, int)

    # ------------------------------------------------------------ retrieval
    def retrieve(self, feats: List[KFFeatures], times: np.ndarray, gdesc: Optional[np.ndarray] = None,
                 progress=None):
        """Return {(i,j): LoopCandidate} and the ORB score matrix (for figures)."""
        c = self.cfg
        n = len(feats)
        S = np.zeros((n, n), np.int32)
        sim = (gdesc @ gdesc.T) if (gdesc is not None and c.learned_top_k > 0) else None
        cands: Dict[tuple, LoopCandidate] = {}
        for j in range(n):
            prev = np.where(times[j] - times[:j] >= c.min_time_gap_s)[0]
            if len(prev) == 0:
                continue
            for i in prev:
                S[i, j] = S[j, i] = self.orb_score(feats[i], feats[j])
            order = prev[np.argsort(-S[prev, j], kind="stable")]
            for i in order[:c.orb_top_k]:
                if S[i, j] >= c.min_orb_score:
                    cands[(i, j)] = LoopCandidate(int(i), int(j), "orb", int(S[i, j]))
            if sim is not None:
                order = prev[np.argsort(-sim[prev, j], kind="stable")]
                for i in order[:c.learned_top_k]:
                    if sim[i, j] >= c.min_learned_sim:
                        if (i, j) in cands:
                            cands[(i, j)].retrieval = "orb+learned"
                        else:
                            cands[(i, j)] = LoopCandidate(int(i), int(j), "learned", int(S[i, j]))
                        cands[(i, j)].learned_sim = float(sim[i, j])
            if sim is not None:
                for (a, b), cd in cands.items():
                    if b == j and np.isnan(cd.learned_sim):
                        cd.learned_sim = float(sim[a, b])
            if progress and j % 50 == 0:
                progress(j, n, len(cands))
        return cands, S

    # ------------------------------------------------------------ PnP
    def _pnp(self, obj, img):
        c = self.cfg
        cv2.setRNGSeed(0)
        ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, self.K, None, iterationsCount=c.pnp_iterations,
                                                 reprojectionError=c.pnp_reproj_err, confidence=c.pnp_confidence,
                                                 flags=cv2.SOLVEPNP_AP3P)
        if not ok or inl is None or len(inl) < 6:
            return None
        inl = inl.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], self.K, None, rvec, tvec)
        proj, _ = cv2.projectPoints(obj, rvec, tvec, self.K, None)
        err = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)
        mask = err < c.pnp_reproj_err                         # inliers of the refined pose
        if mask.sum() < 6:
            return None
        rvec, tvec = cv2.solvePnPRefineLM(obj[mask], img[mask], self.K, None, rvec, tvec)
        proj, J = cv2.projectPoints(obj, rvec, tvec, self.K, None)
        err = np.linalg.norm(proj.reshape(-1, 2) - img, axis=1)
        mask = err < c.pnp_reproj_err
        R, _ = cv2.Rodrigues(rvec)
        T = make_T(R, tvec)
        rmse = float(np.sqrt(np.mean(err[mask] ** 2)))
        # Gauss-Newton covariance of (rvec, tvec): sigma^2 (J^T J)^-1 on the inliers
        Jm = J.reshape(-1, 2, J.shape[-1])[mask][:, :, :6].reshape(-1, 6)
        try:
            cov = max(rmse, 0.3) ** 2 * np.linalg.inv(Jm.T @ Jm)
        except np.linalg.LinAlgError:
            cov = np.full((6, 6), np.nan)
        return T, mask, rmse, cov

    def verify(self, cand: LoopCandidate, fi: KFFeatures, fj: KFFeatures, Z_vio: np.ndarray) -> LoopCandidate:
        """Geometric verification of candidate (i earlier, j current)."""
        c = self.cfg
        qi, tj = self._mutual_matches(fi.des3d, fj.des)
        cand.n_matches = len(qi)
        if len(qi) < c.min_matches:
            cand.reason = "too few descriptor matches"
            return cand
        obj, img = fi.pts3d[qi], fj.kps[tj]
        cand.pix_i, cand.pix_j = fi.pix3d[qi], img
        r = self._pnp(obj, img)
        if r is None:
            cand.reason = "PnP-RANSAC failed"
            return cand
        T_CjCi, mask, rmse, cov = r
        cand.inlier_mask = mask
        cand.n_inliers = int(mask.sum())
        cand.inlier_ratio = cand.n_inliers / max(1, len(qi))
        cand.rmse_px = rmse
        Xj = (T_CjCi[:3, :3] @ obj[mask].T).T + T_CjCi[:3, 3]
        gi = np.floor(img[mask] / [self.w / 6.0, self.h / 4.0]).astype(int)
        cand.coverage_cells = len({(a, b) for a, b in gi})
        T_CiCj = se3_inv(T_CjCi)
        cand.rel_trans_m, cand.rel_rot_deg = [float(x) for x in pose_distance(np.eye(4), T_CiCj)]
        Z = self.T_BC @ T_CiCj @ self.T_CB                         # T_BiBj
        cand.Z, cand.T_CjCi = Z, T_CjCi
        dt, dr = pose_distance(Z_vio, Z)
        it, ir = pose_distance(Z_vio, se3_inv(Z))
        cand.drift_trans_m, cand.drift_rot_deg = float(dt), float(dr)
        cand.inverse_trans_m = float(it)
        # noise: isotropic sigmas from the PnP covariance, inflated and floored
        sr = np.degrees(np.sqrt(np.nanmean(np.diag(cov)[:3]))) * c.cov_inflation
        st = np.sqrt(np.nanmean(np.diag(cov)[3:])) * c.cov_inflation
        cand.sigma_rot_deg = float(max(sr, c.sigma_rot_floor_deg)) if np.isfinite(sr) else c.sigma_rot_floor_deg
        cand.sigma_trans_m = float(max(st, c.sigma_trans_floor_m)) if np.isfinite(st) else c.sigma_trans_floor_m

        # --- validation, in order (first failing check is the reason)
        checks = [
            (cand.n_inliers >= c.min_inliers, f"inliers {cand.n_inliers} < {c.min_inliers}"),
            (cand.inlier_ratio >= c.min_inlier_ratio, f"inlier ratio {cand.inlier_ratio:.2f} < {c.min_inlier_ratio}"),
            (rmse <= c.max_rmse_px, f"RMSE {rmse:.2f} px > {c.max_rmse_px}"),
            (bool(np.all(Xj[:, 2] > 0.1)) and bool(np.all(obj[mask][:, 2] > 0.1)), "negative depth"),
            (cand.coverage_cells >= c.min_coverage_cells, f"coverage {cand.coverage_cells} cells < {c.min_coverage_cells}"),
            (cand.rel_trans_m <= c.max_translation_m and cand.rel_rot_deg <= c.max_rotation_deg,
             "implausible relative motion"),
        ]
        for ok, why in checks:
            if not ok:
                cand.reason = why
                return cand
        # two-way consistency: PnP of j's 3D points in image i must give the inverse motion
        qj, ti = self._mutual_matches(fj.des3d, fi.des)
        if len(qj) >= c.min_matches:
            r2 = self._pnp(fj.pts3d[qj], fi.kps[ti])
            if r2 is not None:
                cand.two_way_trans_m, cand.two_way_rot_deg = [float(x) for x in pose_distance(T_CjCi, se3_inv(r2[0]))]
        if not (cand.two_way_trans_m <= c.max_two_way_trans_m and cand.two_way_rot_deg <= c.max_two_way_rot_deg):
            cand.reason = "two-way PnP inconsistent / failed"
            return cand
        if not (dt <= c.max_drift_trans_m and dr <= c.max_drift_rot_deg):
            cand.reason = f"drift gate ({dt:.2f} m, {dr:.1f} deg vs VIO)"
            return cand
        if not dt < it:
            cand.reason = "direction check failed"
            return cand
        cand.accepted = True
        cand.reason = "accepted"
        return cand

    # ------------------------------------------------------------ io
    @staticmethod
    def candidate_rows(cands: List[LoopCandidate]):
        skip = {"Z", "T_CjCi", "pix_i", "pix_j", "inlier_mask"}
        return [{k: v for k, v in asdict(cd).items() if k not in skip} for cd in cands]

    @staticmethod
    def save(cands: List[LoopCandidate], kf_table, out_dir: str):
        """loop_candidates.csv (all), loop_constraints.csv (accepted, with Z and timestamps),
        loop_matches.npz (matched pixels + inlier masks, for figures and the viewer)."""
        from scipy.spatial.transform import Rotation
        os.makedirs(out_dir, exist_ok=True)
        rows = LoopClosureDetector.candidate_rows(cands)
        with open(os.path.join(out_dir, "loop_candidates.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["kf_i"])
            w.writeheader()
            for r in rows:
                w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
        acc = [cd for cd in cands if cd.accepted]
        hdr = ["loop_id", "kf_i", "kf_j", "frame_i", "frame_j", "timestamp_i_ns", "timestamp_j_ns", "t_i", "t_j",
               "retrieval", "orb_score", "learned_sim", "n_matches", "n_inliers", "inlier_ratio", "rmse_px",
               "coverage_cells", "two_way_trans_m", "two_way_rot_deg", "drift_trans_m", "drift_rot_deg",
               "Z_x", "Z_y", "Z_z", "Z_qw", "Z_qx", "Z_qy", "Z_qz", "sigma_rot_deg", "sigma_trans_m"]
        with open(os.path.join(out_dir, "loop_constraints.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(hdr)
            for k, cd in enumerate(acc):
                ki, kj = kf_table[cd.kf_i], kf_table[cd.kf_j]
                qx, qy, qz, qw = Rotation.from_matrix(cd.Z[:3, :3]).as_quat()
                w.writerow([k, cd.kf_i, cd.kf_j, ki.frame_id, kj.frame_id, ki.timestamp_ns, kj.timestamp_ns,
                            f"{ki.t:.3f}", f"{kj.t:.3f}", cd.retrieval, cd.orb_score, f"{cd.learned_sim:.4f}",
                            cd.n_matches, cd.n_inliers, f"{cd.inlier_ratio:.3f}", f"{cd.rmse_px:.3f}",
                            cd.coverage_cells, f"{cd.two_way_trans_m:.4f}", f"{cd.two_way_rot_deg:.3f}",
                            f"{cd.drift_trans_m:.4f}", f"{cd.drift_rot_deg:.3f}",
                            *[f"{x:.6f}" for x in cd.Z[:3, 3]], f"{qw:.8f}", f"{qx:.8f}", f"{qy:.8f}", f"{qz:.8f}",
                            f"{cd.sigma_rot_deg:.4f}", f"{cd.sigma_trans_m:.4f}"])
        np.savez_compressed(os.path.join(out_dir, "loop_matches.npz"),
                            **{f"{cd.kf_i}_{cd.kf_j}": np.column_stack([cd.pix_i, cd.pix_j, cd.inlier_mask])
                               for cd in acc})
        return acc

    @staticmethod
    def load_constraints(path: str):
        from scipy.spatial.transform import Rotation
        out = []
        with open(path, "r") as f:
            for r in csv.DictReader(f):
                Z = np.eye(4)
                Z[:3, :3] = Rotation.from_quat([float(r["Z_qx"]), float(r["Z_qy"]), float(r["Z_qz"]),
                                                float(r["Z_qw"])]).as_matrix()
                Z[:3, 3] = [float(r["Z_x"]), float(r["Z_y"]), float(r["Z_z"])]
                d = dict(r)
                d["Z"] = Z
                for k in ("kf_i", "kf_j", "frame_i", "frame_j", "n_inliers", "n_matches"):
                    d[k] = int(d[k])
                for k in ("sigma_rot_deg", "sigma_trans_m", "t_i", "t_j", "rmse_px", "inlier_ratio",
                          "drift_trans_m", "drift_rot_deg"):
                    d[k] = float(d[k])
                out.append(d)
        return out
