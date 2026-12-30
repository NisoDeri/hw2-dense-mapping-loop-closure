"""
DatasetReader: loads the EuRoC-format visual-inertial dataset (VIO_Homework1_Data).

Reads ONLY sensor data and calibration:
    cam0 / cam1 images + timestamps, IMU (gyro + accel), intrinsics, distortion,
    sensor-to-body extrinsics, IMU noise parameters.

It deliberately does NOT read the ground truth (state_groundtruth_estimate0 / vicon0).
Ground truth is loaded only by the evaluation module (vio/evaluation.py), so the
estimator can never access it (assignment section 4, "strict separation").

Units and conventions (from the dataset's sensor.yaml / data.csv headers):
    timestamps  : int64 nanoseconds (kept as int64 to avoid float precision loss)
    gyro        : rad/s, expressed in the IMU frame S
    accel       : m/s^2, specific force (includes the reaction to gravity), IMU frame S
    T_BS        : 4x4 homogeneous transform  sensor -> body,  p_B = T_BS @ p_S
    Body frame B: identical to the IMU frame (IMU T_BS = identity in this dataset)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import cv2
import numpy as np
import yaml


# ----------------------------------------------------------------------------
# Calibration containers
# ----------------------------------------------------------------------------
@dataclass
class CameraCalibration:
    name: str
    K: np.ndarray            # 3x3 intrinsic matrix [[fx,0,cx],[0,fy,cy],[0,0,1]]
    dist: np.ndarray         # radial-tangential distortion (k1, k2, p1, p2)
    resolution: tuple        # (width, height) in pixels
    T_BC: np.ndarray         # 4x4 camera -> body transform
    rate_hz: float


@dataclass
class IMUCalibration:
    T_BS: np.ndarray                 # 4x4 IMU -> body (identity here)
    rate_hz: float
    gyro_noise_density: float        # rad/s/sqrt(Hz)      (white noise)
    gyro_random_walk: float          # rad/s^2/sqrt(Hz)    (bias drift)
    accel_noise_density: float       # m/s^2/sqrt(Hz)      (white noise)
    accel_random_walk: float         # m/s^3/sqrt(Hz)      (bias drift)


@dataclass
class StereoRectification:
    """Output of cv2.stereoRectify for the cam0/cam1 pair.

    After rectification both images share the same intrinsics and are row-aligned:
    a 3D point appears on the SAME image row v in both images, and its depth is
        Z = f * B / d ,   d = u_left - u_right  (disparity).
    """
    R0: np.ndarray        # 3x3 rotation: original cam0 -> rectified cam0
    R1: np.ndarray
    P0: np.ndarray        # 3x4 projection matrix of rectified cam0  = K_rect [I | 0]
    P1: np.ndarray        # 3x4 projection matrix of rectified cam1  = K_rect [I | -B e_x]
    Q: np.ndarray         # 4x4 disparity-to-depth matrix
    maps0: tuple          # undistort+rectify remap tables for cam0
    maps1: tuple
    K_rect: np.ndarray    # 3x3 common intrinsics after rectification
    baseline: float       # metres
    T_B_C0rect: np.ndarray = field(default=None)  # rectified-cam0 -> body


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def _load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def _matrix_from_yaml(entry: dict) -> np.ndarray:
    return np.array(entry["data"], dtype=np.float64).reshape(entry["rows"], entry["cols"])


def invert_se3(T: np.ndarray) -> np.ndarray:
    """Inverse of a rigid transform: [R t]^-1 = [R^T  -R^T t]  (R^-1 = R^T, lecture VIO1)."""
    R, t = T[:3, :3], T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ t
    return Ti


# ----------------------------------------------------------------------------
# DatasetReader
# ----------------------------------------------------------------------------
class DatasetReader:
    def __init__(self, dataset_root: str):
        self.root = self._find_mav0(dataset_root)

        self.cam0 = self._load_camera_calibration("cam0")
        self.cam1 = self._load_camera_calibration("cam1")
        self.imu_calib = self._load_imu_calibration()

        # --- image streams --------------------------------------------------
        t0, f0 = self._load_image_list("cam0")
        t1, f1 = self._load_image_list("cam1")
        self.frame_timestamps, self.frame_files0, self.frame_files1 = \
            self._pair_stereo(t0, f0, t1, f1)

        # --- IMU stream -----------------------------------------------------
        self.imu_timestamps, self.gyro, self.accel = self._load_imu()

        # Common time origin for converting ns -> seconds (float64 is exact
        # for differences of a few minutes but NOT for absolute 1.4e18 ns values).
        self.t_origin_ns = int(min(self.frame_timestamps[0], self.imu_timestamps[0]))

        # Stereo rectification from the supplied calibration (no re-calibration)
        self.rect = self._compute_rectification()

    # ------------------------------------------------------------------ paths
    @staticmethod
    def _find_mav0(root: str) -> str:
        root = os.path.abspath(os.path.expanduser(root))
        for cand in (root, os.path.join(root, "mav0")):
            if os.path.isdir(os.path.join(cand, "cam0")) and os.path.isdir(os.path.join(cand, "imu0")):
                return cand
        # one level deeper (e.g. VIO_Homework1_Data/V1_01_easy/mav0)
        for sub in sorted(os.listdir(root)):
            cand = os.path.join(root, sub, "mav0")
            if os.path.isdir(os.path.join(cand, "cam0")):
                return cand
        raise FileNotFoundError(f"Could not find a 'mav0' folder with cam0/imu0 under {root}")

    # ------------------------------------------------------------ calibration
    def _load_camera_calibration(self, cam: str) -> CameraCalibration:
        y = _load_yaml(os.path.join(self.root, cam, "sensor.yaml"))
        fx, fy, cx, cy = y["intrinsics"]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
        return CameraCalibration(
            name=cam,
            K=K,
            dist=np.array(y["distortion_coefficients"], dtype=np.float64),
            resolution=tuple(y["resolution"]),
            T_BC=_matrix_from_yaml(y["T_BS"]),
            rate_hz=float(y["rate_hz"]),
        )

    def _load_imu_calibration(self) -> IMUCalibration:
        y = _load_yaml(os.path.join(self.root, "imu0", "sensor.yaml"))
        return IMUCalibration(
            T_BS=_matrix_from_yaml(y["T_BS"]),
            rate_hz=float(y["rate_hz"]),
            gyro_noise_density=float(y["gyroscope_noise_density"]),
            gyro_random_walk=float(y["gyroscope_random_walk"]),
            accel_noise_density=float(y["accelerometer_noise_density"]),
            accel_random_walk=float(y["accelerometer_random_walk"]),
        )

    def _compute_rectification(self) -> StereoRectification:
        # Relative pose cam0 -> cam1 from the two camera-to-body extrinsics:
        #   T_C1C0 = T_C1B @ T_BC0 = inv(T_BC1) @ T_BC0
        T_C1C0 = invert_se3(self.cam1.T_BC) @ self.cam0.T_BC
        R = np.ascontiguousarray(T_C1C0[:3, :3])
        T = np.ascontiguousarray(T_C1C0[:3, 3]).reshape(3, 1)  # column vector
        size = self.cam0.resolution  # (w, h)

        R0, R1, P0, P1, Q, _, _ = cv2.stereoRectify(
            self.cam0.K, self.cam0.dist, self.cam1.K, self.cam1.dist,
            size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)

        maps0 = cv2.initUndistortRectifyMap(self.cam0.K, self.cam0.dist, R0, P0, size, cv2.CV_32FC1)
        maps1 = cv2.initUndistortRectifyMap(self.cam1.K, self.cam1.dist, R1, P1, size, cv2.CV_32FC1)

        # P1[0,3] = -f * B  ->  B = -P1[0,3] / f
        baseline = -P1[0, 3] / P1[0, 0]

        # Rectified cam0 differs from the original cam0 by the rotation R0:
        #   x_rect = R0 x_cam0   ->  T_C0_C0rect has rotation R0^T
        T_C0_C0rect = np.eye(4)
        T_C0_C0rect[:3, :3] = R0.T
        T_B_C0rect = self.cam0.T_BC @ T_C0_C0rect

        return StereoRectification(R0=R0, R1=R1, P0=P0, P1=P1, Q=Q,
                                   maps0=maps0, maps1=maps1, K_rect=P0[:3, :3].copy(),
                                   baseline=float(baseline), T_B_C0rect=T_B_C0rect)

    # ---------------------------------------------------------------- streams
    def _load_image_list(self, cam: str):
        csv_path = os.path.join(self.root, cam, "data.csv")
        ts, files = [], []
        with open(csv_path, "r") as f:
            for line in f:
                if line.startswith("#") or not line.strip():
                    continue
                t, fn = line.strip().split(",")
                ts.append(int(t))
                files.append(os.path.join(self.root, cam, "data", fn.strip()))
        return np.array(ts, dtype=np.int64), files

    @staticmethod
    def _pair_stereo(t0, f0, t1, f1, tol_ns: int = 1_000_000):
        """Keep only frames that exist in BOTH cameras (timestamps equal within 1 ms)."""
        idx1 = {int(t): i for i, t in enumerate(t1)}
        ts, a, b = [], [], []
        for i, t in enumerate(t0):
            j = idx1.get(int(t))
            if j is None:  # fall back to nearest neighbour within tolerance
                k = int(np.argmin(np.abs(t1 - t)))
                if abs(int(t1[k]) - int(t)) > tol_ns:
                    continue
                j = k
            ts.append(int(t)); a.append(f0[i]); b.append(f1[j])
        return np.array(ts, dtype=np.int64), a, b

    def _load_imu(self):
        data = np.loadtxt(os.path.join(self.root, "imu0", "data.csv"),
                          delimiter=",", comments="#", dtype=np.float64)
        # timestamps re-read as int64 to keep exact nanoseconds
        ts = np.loadtxt(os.path.join(self.root, "imu0", "data.csv"),
                        delimiter=",", comments="#", usecols=0, dtype=np.int64)
        gyro = data[:, 1:4]   # w_RS_S  [rad/s]
        accel = data[:, 4:7]  # a_RS_S  [m/s^2]
        return ts, gyro, accel

    # ------------------------------------------------------------- accessors
    def __len__(self) -> int:
        return len(self.frame_timestamps)

    def to_seconds(self, t_ns) -> np.ndarray:
        """Nanosecond timestamps -> seconds relative to the dataset start."""
        return (np.asarray(t_ns, dtype=np.int64) - self.t_origin_ns) * 1e-9

    def frame_time(self, k: int) -> float:
        return float(self.to_seconds(self.frame_timestamps[k]))

    def load_image(self, k: int, cam: int = 0, rectified: bool = True) -> np.ndarray:
        path = self.frame_files0[k] if cam == 0 else self.frame_files1[k]
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise IOError(f"Cannot read image {path}")
        if rectified:
            mx, my = self.rect.maps0 if cam == 0 else self.rect.maps1
            img = cv2.remap(img, mx, my, cv2.INTER_LINEAR)
        return img

    def load_stereo_pair(self, k: int, rectified: bool = True):
        return self.load_image(k, 0, rectified), self.load_image(k, 1, rectified)

    def imu_between(self, t_start_ns: int, t_end_ns: int):
        """IMU samples with  t_start < t <= t_end  (synchronisation rule:
        'apply IMU samples up to each image timestamp').

        Returns (t_seconds, gyro, accel).  The caller integrates from t_start
        to t_end; the last sample time equals t_end when the clocks are aligned.
        """
        i0 = np.searchsorted(self.imu_timestamps, t_start_ns, side="right")
        i1 = np.searchsorted(self.imu_timestamps, t_end_ns, side="right")
        return (self.to_seconds(self.imu_timestamps[i0:i1]),
                self.gyro[i0:i1], self.accel[i0:i1])

    def summary(self) -> str:
        dt_img = np.diff(self.frame_timestamps) * 1e-9
        dt_imu = np.diff(self.imu_timestamps) * 1e-9
        lines = [
            f"Dataset root          : {self.root}",
            f"Stereo frames         : {len(self)}  (cam0 rate {self.cam0.rate_hz:.0f} Hz)",
            f"  image dt [s]        : mean {dt_img.mean():.4f}, min {dt_img.min():.4f}, max {dt_img.max():.4f}",
            f"  duration [s]        : {(self.frame_timestamps[-1]-self.frame_timestamps[0])*1e-9:.2f}",
            f"IMU samples           : {len(self.imu_timestamps)}  (rate {self.imu_calib.rate_hz:.0f} Hz)",
            f"  imu dt [s]          : mean {dt_imu.mean():.5f}, min {dt_imu.min():.5f}, max {dt_imu.max():.5f}",
            f"Image resolution      : {self.cam0.resolution}",
            f"cam0 K                :\n{np.array2string(self.cam0.K, precision=3)}",
            f"Rectified K           :\n{np.array2string(self.rect.K_rect, precision=3)}",
            f"Stereo baseline [m]   : {self.rect.baseline:.4f}",
        ]
        return "\n".join(lines)
