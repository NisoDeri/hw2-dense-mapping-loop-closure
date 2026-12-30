"""
StereoVisualOdometry: ORB features, Hamming matching, stereo triangulation, PnP + RANSAC.

Per frame k (all images rectified; camera frame C = rectified cam0):

  1. ORB detection on left and right images, spread over the image with grid bucketing.
  2. Stereo matching (left_k <-> right_k) with Hamming distance, restricted to the
     epipolar row band; ratio test; max-distance test; positive disparity.
     Sub-pixel refinement of the disparity along the row.
  3. Triangulation of the stereo matches -> 3D points in metres (Z = f B / d).
  4. Temporal matching: descriptors of the 3D points of the LOCAL MAP (the last 3
     keyframes, in world coordinates; with local_map_keyframes=1 only the current
     KEYFRAME) against the
     ORB keypoints of frame k. Guided by projecting the keyframe points with a
     constant-velocity predicted pose; ratio test + mutual (cross) check.
  5. PnP + RANSAC (world points <-> pixels) -> absolute pose T_W_Ck, refined with
     Levenberg-Marquardt on the inliers (SLAM optimisation lecture).
  6. Sanity check of the motion since the previous frame; keyframe management.

Why keyframes: chaining frame-to-frame motions adds a small error every 50 ms. Tracking
against a fixed keyframe for as long as it is well observed reduces the number of chained
links (drift), exactly like a short local map.

Matching thresholds (documented as required in section 1.2):
  * ratio test 0.8     : best match must be clearly better than the 2nd best (Lowe);
                         rejects ambiguous matches on repetitive texture.
  * Hamming <= 64/256  : unrelated descriptors differ in ~128 bits; 64 keeps close ones.
  * |v_L - v_R| <= 2px : after rectification the same point lies on the same row.
  * disparity >= 1 px  : point must be in front of the cameras and not at infinity.
  * depth <= 8 m       : depth std grows with Z^2 (sigma_Z = Z^2 sigma_d / fB ~ 0.4 m at 8 m).
  * guided radius 40px : search window around the predicted projection.
  * mutual check       : temporal match must be the best match in both directions.
  * RANSAC 1.5 px      : ~2x the typical inlier reprojection RMSE (~0.8 px).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from .dataset_reader import StereoRectification


@dataclass
class VOConfig:
    # ORB detection
    n_detect: int = 4000          # keypoints requested from ORB before bucketing
    fast_threshold: int = 10
    scale_factor: float = 1.2
    n_levels: int = 8
    grid_rows: int = 6
    grid_cols: int = 8
    max_per_cell: int = 30        # -> at most 6*8*30 = 1440 keypoints per image
    # matching
    ratio_stereo: float = 0.8
    ratio_temporal: float = 0.8
    max_hamming: int = 64
    max_row_diff: float = 2.0
    min_disparity: float = 1.0
    max_disparity: float = 160.0
    min_depth: float = 0.3
    max_depth: float = 8.0         # depth std grows as Z^2: sigma_Z = Z^2 sigma_d / (f B)
    # PnP
    pnp_reproj_err: float = 1.5    # ~2x the inlier reprojection RMSE (~0.8 px)
    pnp_iterations: int = 300
    pnp_confidence: float = 0.999
    min_inliers: int = 20
    max_translation: float = 0.5  # [m]   per frame (20 Hz -> 10 m/s)
    max_rotation_deg: float = 20.0  # per frame
    # keyframes: track against a fixed keyframe instead of the previous frame
    use_keyframes: bool = True
    kf_min_inliers: int = 120       # new keyframe when tracking gets weaker than this
    kf_min_inlier_ratio: float = 0.5  # ... or fewer than 50% of the keyframe's points
    kf_max_translation: float = 0.5   # [m] distance from the keyframe
    kf_max_rotation_deg: float = 15.0
    local_map_keyframes: int = 1    # match against the points of the last N keyframes
    # guided matching: search only near the predicted projection
    guided_radius_px: float = 40.0
    # sub-pixel disparity refinement
    subpixel: bool = True
    subpixel_half_window: int = 5
    subpixel_search: int = 3


@dataclass
class StereoFrameData:
    kps_left: list
    des_left: np.ndarray
    points3d: np.ndarray          # (M,3) in this frame's camera coordinates
    des3d: np.ndarray             # (M,32) descriptors of the left keypoints with 3D
    pix3d: np.ndarray             # (M,2) left pixels of those points
    n_right: int = 0
    points_w: Optional[np.ndarray] = None   # (M,3) same points in world coordinates
    T_W_C: Optional[np.ndarray] = None      # pose of this frame when it was stored


@dataclass
class VOResult:
    success: bool
    T_curr_prev: Optional[np.ndarray]     # 4x4 motion  X_curr = T X_prev
    num_features: int = 0                 # ORB keypoints in the left image
    num_stereo: int = 0                   # valid stereo matches (3D points)
    num_candidates: int = 0               # temporal matches passed to PnP
    num_inliers: int = 0                  # PnP RANSAC inliers
    reproj_rmse: float = float("nan")     # pixels, on inliers
    keypoints: list = field(default_factory=list)
    inlier_pixels: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    inlier_prev_pixels: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    message: str = ""
    extra_T_W_C: Optional[np.ndarray] = None   # absolute camera pose from PnP


def _se3(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.ravel(t)
    return T


def _inv(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return _se3(R.T, -R.T @ t)


class StereoVisualOdometry:
    def __init__(self, rect: StereoRectification, T_W_C0: np.ndarray, config: VOConfig = None):
        self.cfg = config or VOConfig()
        self.rect = rect
        self.K = rect.K_rect
        self.f = float(self.K[0, 0])
        self.cx, self.cy = float(self.K[0, 2]), float(self.K[1, 2])
        self.baseline = rect.baseline

        c = self.cfg
        self.orb = cv2.ORB_create(nfeatures=c.n_detect, scaleFactor=c.scale_factor,
                                  nlevels=c.n_levels, fastThreshold=c.fast_threshold)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        self.T_W_C = T_W_C0.copy()                 # current camera pose in world
        self.prev: Optional[StereoFrameData] = None
        self.kf: Optional[StereoFrameData] = None  # current keyframe
        self.kf_history: list = []                 # last N keyframes (local map)
        self.last_motion = np.eye(4)               # for constant-velocity prediction
        self.num_keyframes = 0

    # ================================================================ public
    def process(self, img_left: np.ndarray, img_right: np.ndarray) -> VOResult:
        """Process one rectified stereo pair; updates self.T_W_C.

        res.T_curr_prev is the camera motion since the previous frame (None if failed);
        res.success tells the fusion filter whether a visual update is available."""
        curr = self._stereo_frame(img_left, img_right)

        if self.prev is None:                      # first frame defines the world origin
            self._store(curr, self.T_W_C)
            self.prev = self.kf = curr
            self.kf_history = [curr]
            self.num_keyframes = 1
            return VOResult(True, np.eye(4), len(curr.kps_left), len(curr.points3d),
                            keypoints=curr.kps_left, message="init")

        T_W_C_prev = self.T_W_C
        T_W_C_pred = T_W_C_prev @ _inv(self.last_motion)    # constant-velocity prediction

        ref = self._local_map() if self.cfg.use_keyframes else self.prev
        res = self._track(ref, curr, T_W_C_pred, T_W_C_prev)
        fallback = False
        if not res.success and ref is not self.prev:          # retry against previous frame
            res2 = self._track(self.prev, curr, T_W_C_pred, T_W_C_prev)
            if res2.success:
                res2.message = "ok (fallback prev frame)"
                res = res2
                fallback = True

        if res.success:
            T_W_C_new = res.extra_T_W_C
            self.last_motion = _inv(T_W_C_new) @ T_W_C_prev   # T_Ck,Ck-1
            res.T_curr_prev = self.last_motion
        else:
            # Vision failed: keep the trajectory continuous with a constant-velocity guess.
            # The fusion filter will NOT receive a visual update for this frame.
            T_W_C_new = T_W_C_pred
            res.T_curr_prev = None
        self.T_W_C = T_W_C_new
        self._store(curr, T_W_C_new)

        # keyframe management
        if self.cfg.use_keyframes and (not res.success or fallback or
                                       self._need_new_keyframe(res, T_W_C_new)):
            self.kf = curr
            self.kf_history = (self.kf_history + [curr])[-max(1, self.cfg.local_map_keyframes):]
            self.num_keyframes += 1
        self.prev = curr
        return res

    def _local_map(self) -> StereoFrameData:
        """Union of the 3D points of the last N keyframes (N=1: the current keyframe)."""
        if len(self.kf_history) <= 1:
            return self.kf
        h = self.kf_history
        return StereoFrameData(self.kf.kps_left, self.kf.des_left,
                               np.vstack([k.points3d for k in h]), np.vstack([k.des3d for k in h]),
                               np.vstack([k.pix3d for k in h]), points_w=np.vstack([k.points_w for k in h]),
                               T_W_C=self.kf.T_W_C)

    def _store(self, fr: StereoFrameData, T_W_C: np.ndarray):
        fr.T_W_C = T_W_C.copy()
        fr.points_w = (T_W_C[:3, :3] @ fr.points3d.T).T + T_W_C[:3, 3]

    def _need_new_keyframe(self, res: VOResult, T_W_C: np.ndarray) -> bool:
        c = self.cfg
        if res.num_inliers < c.kf_min_inliers:
            return True
        if res.num_inliers < c.kf_min_inlier_ratio * max(1, len(self.kf.points3d)):
            return True
        T_rel = _inv(self.kf.T_W_C) @ T_W_C
        ang = np.degrees(np.linalg.norm(cv2.Rodrigues(T_rel[:3, :3])[0]))
        return np.linalg.norm(T_rel[:3, 3]) > c.kf_max_translation or ang > c.kf_max_rotation_deg

    # ======================================================= 1. ORB + bucketing
    def detect(self, img: np.ndarray):
        kps = self.orb.detect(img, None)
        kps = self._bucket(kps, img.shape)
        kps, des = self.orb.compute(img, kps)
        if des is None:
            return [], np.zeros((0, 32), np.uint8)
        return kps, des

    def _bucket(self, kps, shape):
        """Keep at most `max_per_cell` strongest keypoints in each grid cell so the
        features cover the whole image (better conditioned PnP)."""
        h, w = shape[:2]
        c = self.cfg
        cells = {}
        for kp in kps:
            r = min(int(kp.pt[1] * c.grid_rows / h), c.grid_rows - 1)
            q = min(int(kp.pt[0] * c.grid_cols / w), c.grid_cols - 1)
            cells.setdefault((r, q), []).append(kp)
        out = []
        for lst in cells.values():
            lst.sort(key=lambda k: k.response, reverse=True)
            out.extend(lst[:c.max_per_cell])
        return out

    # ============================================ 2.+3. stereo match + triangulate
    def _stereo_frame(self, img_l, img_r) -> StereoFrameData:
        kl, dl = self.detect(img_l)
        kr, dr = self.detect(img_r)
        il, ir = self.match_stereo(kl, dl, kr, dr)
        if len(il) == 0:
            return StereoFrameData(kl, dl, np.zeros((0, 3)), np.zeros((0, 32), np.uint8),
                                   np.zeros((0, 2)), len(kr))
        pl = np.float32([kl[i].pt for i in il])
        pr = np.float32([kr[j].pt for j in ir])
        if self.cfg.subpixel:
            pr, good = self._refine_disparity(img_l, img_r, pl, pr)
            il, pl, pr = il[good], pl[good], pr[good]
        X = self.triangulate(pl, pr)
        ok = (X[:, 2] > self.cfg.min_depth) & (X[:, 2] < self.cfg.max_depth)
        return StereoFrameData(kl, dl, X[ok], dl[il][ok], pl[ok], len(kr))

    def match_stereo(self, kl, dl, kr, dr):
        if len(kl) < 2 or len(kr) < 2:
            return np.array([], int), np.array([], int)
        c = self.cfg
        ul = np.array([k.pt[0] for k in kl]); vl = np.array([k.pt[1] for k in kl])
        ur = np.array([k.pt[0] for k in kr]); vr = np.array([k.pt[1] for k in kr])
        disp = ul[:, None] - ur[None, :]
        # epipolar constraint (same row) + valid disparity range -> search mask
        mask = ((np.abs(vl[:, None] - vr[None, :]) <= c.max_row_diff) &
                (disp >= c.min_disparity) & (disp <= c.max_disparity)).astype(np.uint8)
        knn = self.matcher.knnMatch(dl, dr, k=2, mask=mask)
        il, ir, used = [], [], set()
        for m in knn:
            if len(m) == 0:
                continue
            best = m[0]
            if best.distance > c.max_hamming:
                continue
            if len(m) == 2 and best.distance >= c.ratio_stereo * m[1].distance:
                continue                            # ambiguous
            if best.trainIdx in used:               # one right point per left point
                continue
            used.add(best.trainIdx)
            il.append(best.queryIdx); ir.append(best.trainIdx)
        return np.array(il, int), np.array(ir, int)

    def _refine_disparity(self, img_l, img_r, pl, pr):
        """Sub-pixel refinement of the right x-coordinate along the (rectified) row.

        ORB keypoints found on coarse pyramid levels are quantised to ~1.2^level pixels,
        and since Z = f B / d, a 1 px disparity error at 3 m depth is ~6% depth error.
        We slide the left patch along the same row of the right image (+-3 px), take the
        best SSD position and fit a parabola through the three best scores."""
        h, s = self.cfg.subpixel_half_window, self.cfg.subpixel_search
        H, W = img_r.shape
        out = pr.copy()
        good = np.ones(len(pl), bool)
        for i, ((ul, vl), (ur, _)) in enumerate(zip(pl, pr)):
            v = int(round(vl)); u0 = int(round(ur))
            if v - h < 0 or v + h >= H or u0 - s - h < 0 or u0 + s + h >= W or \
               ul - h < 0 or ul + h >= W - 1:
                continue
            patch = cv2.getRectSubPix(img_l, (2 * h + 1, 2 * h + 1), (float(ul), float(v)))
            strip = img_r[v - h:v + h + 1, u0 - s - h:u0 + s + h + 1]
            sc = cv2.matchTemplate(strip, patch, cv2.TM_SQDIFF_NORMED).ravel()
            j = int(np.argmin(sc))
            if j == 0 or j == len(sc) - 1:          # minimum on the border -> unreliable
                good[i] = False
                continue
            a, b, c = sc[j - 1], sc[j], sc[j + 1]
            den = a - 2 * b + c
            off = 0.5 * (a - c) / den if den > 1e-9 else 0.0
            out[i, 0] = u0 - s + j + off
            # vertical offset: patch taken at the rounded row of the left point
            out[i, 1] = vl
        ok = good & ((pl[:, 0] - out[:, 0]) >= self.cfg.min_disparity)
        return out, ok

    def triangulate(self, pl: np.ndarray, pr: np.ndarray) -> np.ndarray:
        """Linear (DLT/SVD) triangulation with the rectified projection matrices
        P0 = K[I|0], P1 = K[I|-B e_x].  For rectified images this equals
        Z = f B / d,  X = (u - cx) Z / f,  Y = (v - cy) Z / f."""
        Xh = cv2.triangulatePoints(self.rect.P0, self.rect.P1, pl.T.astype(np.float64),
                                   pr.T.astype(np.float64))
        return (Xh[:3] / Xh[3]).T

    # ========================================== 4.+5. temporal match + PnP RANSAC
    def match_temporal(self, des_ref, des_curr, mask=None):
        """Hamming matching reference -> current with ratio test, max distance and a
        mutual (cross) check.  `mask` (optional, uint8 [n_ref, n_curr]) restricts the
        search to geometrically plausible candidates (guided matching)."""
        c = self.cfg
        if len(des_ref) < 2 or len(des_curr) < 2:
            return np.array([], int), np.array([], int)
        if mask is None:
            fwd = self.matcher.knnMatch(des_ref, des_curr, k=2)
            bwd = self.matcher.match(des_curr, des_ref)
        else:
            fwd = self.matcher.knnMatch(des_ref, des_curr, k=2, mask=mask)
            bwd = [m[0] for m in self.matcher.knnMatch(des_curr, des_ref, k=1,
                                                       mask=np.ascontiguousarray(mask.T)) if m]
        back = {m.queryIdx: m.trainIdx for m in bwd}
        ip, ic = [], []
        for m in fwd:
            if len(m) == 0:
                continue
            a = m[0]
            if a.distance > c.max_hamming:
                continue
            if len(m) == 2 and a.distance >= c.ratio_temporal * m[1].distance:
                continue                              # ambiguous
            if back.get(a.trainIdx) != a.queryIdx:   # mutual / cross check
                continue
            ip.append(a.queryIdx); ic.append(a.trainIdx)
        return np.array(ip, int), np.array(ic, int)

    def _guided_mask(self, points_w, T_W_C_pred, kps):
        """Project reference 3D points with the predicted pose; allow only current
        keypoints within `guided_radius_px` of the predicted pixel."""
        T_C_W = _inv(T_W_C_pred)
        Xc = (T_C_W[:3, :3] @ points_w.T).T + T_C_W[:3, 3]
        front = Xc[:, 2] > 0.1
        uv = (self.K @ Xc.T).T
        uv = uv[:, :2] / np.maximum(uv[:, 2:3], 1e-6)
        kp = np.array([k.pt for k in kps])
        d2 = ((uv[:, None, :] - kp[None, :, :]) ** 2).sum(-1)
        return ((d2 <= self.cfg.guided_radius_px ** 2) & front[:, None]).astype(np.uint8)

    def _track(self, ref: StereoFrameData, curr: StereoFrameData,
               T_W_C_pred: np.ndarray, T_W_C_prev: np.ndarray) -> VOResult:
        """Absolute PnP: 3D points of the reference frame (world coordinates) + their
        pixels in the current image  ->  T_C_W of the current frame."""
        c = self.cfg
        res = VOResult(False, None, len(curr.kps_left), len(curr.points3d), keypoints=curr.kps_left)
        if len(ref.points_w) < 6 or len(curr.kps_left) < 6:
            res.message = "too few features"
            return res

        mask = self._guided_mask(ref.points_w, T_W_C_pred, curr.kps_left)
        ip, ic = self.match_temporal(ref.des3d, curr.des_left, mask)
        if len(ip) < 2 * c.min_inliers:                       # prediction poor -> unguided
            ip2, ic2 = self.match_temporal(ref.des3d, curr.des_left)
            if len(ip2) > len(ip):
                ip, ic = ip2, ic2
        res.num_candidates = len(ip)
        if len(ip) < max(c.min_inliers, 6):
            res.message = "too few temporal matches"
            return res

        obj = ref.points_w[ip].astype(np.float64)
        img = np.float64([curr.kps_left[i].pt for i in ic])

        T_C_W_pred = _inv(T_W_C_pred)                          # initial guess
        rvec0, _ = cv2.Rodrigues(T_C_W_pred[:3, :3])
        tvec0 = T_C_W_pred[:3, 3].reshape(3, 1).copy()
        ok, rvec, tvec, inl = cv2.solvePnPRansac(
            obj, img, self.K, None, rvec0.copy(), tvec0.copy(), useExtrinsicGuess=True,
            iterationsCount=c.pnp_iterations, reprojectionError=c.pnp_reproj_err,
            confidence=c.pnp_confidence, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or inl is None or len(inl) < c.min_inliers:
            res.num_inliers = 0 if inl is None else len(inl)
            res.message = "PnP failed / too few inliers"
            return res
        inl = inl.ravel()
        # Levenberg-Marquardt refinement on inliers only (SLAM optimisation lecture)
        rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], self.K, None, rvec, tvec)

        R, _ = cv2.Rodrigues(rvec)
        T_W_C = _inv(_se3(R, tvec))
        proj, _ = cv2.projectPoints(obj[inl], rvec, tvec, self.K, None)
        err = np.linalg.norm(proj.reshape(-1, 2) - img[inl], axis=1)

        res.num_inliers = len(inl)
        res.reproj_rmse = float(np.sqrt(np.mean(err ** 2)))
        res.inlier_pixels = img[inl]
        res.inlier_prev_pixels = ref.pix3d[ip][inl]

        # sanity check: motion since the PREVIOUS frame (50 ms) must be plausible
        T_rel = _inv(T_W_C) @ T_W_C_prev
        ang = np.degrees(np.linalg.norm(cv2.Rodrigues(T_rel[:3, :3])[0]))
        dist = np.linalg.norm(T_rel[:3, 3])
        if dist > c.max_translation or ang > c.max_rotation_deg:
            res.message = f"implausible motion ({dist:.2f} m, {ang:.1f} deg)"
            return res
        res.success = True
        res.extra_T_W_C = T_W_C
        res.message = "ok"
        return res
