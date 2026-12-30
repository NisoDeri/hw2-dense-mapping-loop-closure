# Homework 2 – AI-based dense 3D mapping, loop closure and factor-graph optimisation

Course: Navigation, Mapping and Localization Algorithms (3680 27 A01), University of Haifa.

This project extends our **Homework 1 VIO** (stereo ORB/Hamming visual odometry + IMU +
error-state EKF, package `vio/`, unchanged) into an offline SLAM back end (package `slam/`):

1. **Keyframes** selected on the HW1 Fusion (EKF) trajectory (0.30 m / 15° / 2 s).
2. **AI depth**: pretrained *Depth Anything V2* (relative inverse depth) on every keyframe,
   made metric with the calibrated stereo rig (per-keyframe affine fit in disparity, no GT),
   back-projected into a **dense 3D point cloud**.
3. **Visual loop closure**: ORB/Hamming retrieval (+ optional learned global descriptor) between
   non-consecutive keyframes, PnP-RANSAC + LM verification with 3D stereo points of the earlier
   keyframe, conversion to a body-frame relative-pose measurement.
4. **Pose graph** over all 2912 VIO body poses (prior + odometry + robust loop factors), solved
   with our own sparse SE(3) **Levenberg–Marquardt**.
5. **Dense map rebuilt** with the optimised poses, **evaluation** against ground truth (trajectories)
   and the Leica reference scan (maps), and an **interactive viewer**.

Ground truth is used **only** by `slam/evaluation.py` / `vio/evaluation.py` (and as a display-only
line in the viewers). It is never used for initialisation, depth calibration, loop selection,
optimisation or parameter tuning.

## Results (V1_01_easy, 2912 stereo frames, 145.6 s, 58.6 m path)

| Trajectory (one SE(3) alignment each, no scale, same 2871 timestamps) | ATE RMSE | max | final | orient. RMSE | RPE 1 s (body) | RPE 10 s (body) | RPE 10 s (world, offset-free) |
|---|---|---|---|---|---|---|---|
| VIO – HW1 Fusion EKF (incremental) | 0.147 m | 0.261 m | 0.248 m | 6.46° | 0.0478 m / 0.48° | 0.265 m / 3.33° | 0.113 m / 4.51° |
| **Pose-graph optimised** (offline) | **0.049 m** | **0.151 m** | **0.116 m** | 5.69° | 0.0467 m / 0.48° | 0.259 m / 3.30° | **0.078 m / 1.91°** |

| Dense map (same depth maps, keyframes, filters) | points (raw → 3 cm voxel → SOR) | occupied 5 cm voxels | revisited structures: median NN distance (GT-free) | vs. Leica scan: median distance / within 5 cm |
|---|---|---|---|---|
| original (VIO poses) | 7.25 M → 1.35 M → 1.29 M | 380 822 | 77.5 mm | 116 mm / 23.3 % |
| optimised | 7.25 M → 1.20 M → 1.15 M | 343 162 (−10 %) | 49.1 mm | 83 mm / 32.8 % |

* Keyframes: 201 (195 with a valid depth calibration); depth calibration: median disparity RMSE
  0.39 px, cross-validated relative depth error 1.9 % against held-out stereo points.
* Loop closure: 800 candidates → **65 accepted loops** (median 70 inliers, 1.0 px RMSE, spans 18–102 s).
* Graph: 2912 nodes, 2977 factors (1 prior, 2911 odometry, 65 loops); cost of the same graph
  2504.9 → 38.2 in 8 LM iterations (0.9 s); sanity run without loops leaves the VIO unchanged
  (max pose change 3·10⁻¹⁵ m). No loop rejected by the χ² re-check.
* Full tables: `results/evaluation/summary.md`; graph: `results/graph/optimization_report.json`.

The HW1 baseline was re-run here with OpenCV 4.13 (ATE 0.147 m); the HW1 report quotes 0.185 m
obtained with OpenCV 5.0 – the difference comes from ORB/RANSAC implementation details of the
two OpenCV versions, the code is identical (`vio/`).

## Installation

Python 3.9+ (tested 3.11.9 on Windows 11, NVIDIA RTX GPU; CPU also works, ~10× slower depth stage).

```bash
cd slam_project
python -m venv .venv && .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
# GPU (optional): install the CUDA build of PyTorch first, e.g.
# pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Tested with NumPy 2.3.5, SciPy 1.17.1, OpenCV 4.13.0, Matplotlib 3.10.8, PyYAML 6.0.3,
PyTorch 2.5.1+cu121, transformers 4.47.1 (transformers 5.x requires PyTorch ≥ 2.6), Open3D 0.20.0.
`ffmpeg` is optional (H.264 re-encoding of the demo video).

### Model weights (not included)

`depth-anything/Depth-Anything-V2-Base-hf` (97.5 M parameters, ~390 MB, Apache-2.0) is downloaded
automatically from the Hugging Face Hub on the first run into the Hugging Face cache
(`~/.cache/huggingface`, or `HF_HOME`). Offline machines: run
`huggingface-cli download depth-anything/Depth-Anything-V2-Base-hf` once elsewhere and copy the
cache. A smaller model can be selected with `--set depth.model=depth-anything/Depth-Anything-V2-Small-hf`.
The depth-model study additionally uses `depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf`.

### Dataset (not included)

The course dataset `VIO_Homework1_Data` (EuRoC `V1_01_easy`). Pass the folder that contains `mav0/`
with `--data` (or set `VIO_DATA`). The map evaluation also uses `mav0/pointcloud0/data.ply`
(Leica scan, same world frame as the ground truth) if present.

## Reproducing the results

```bash
# 0. HW1 VIO baseline -> results/vio/ (frame_history.csv, trajectory_*.csv)          ~6.5 min
python main.py run  --data <path>/VIO_Homework1_Data --out results/vio

# 1. HW2 stages -> results/{keyframes,depth,loops,graph,maps}, cache/ (depth maps, features)
python main.py slam --data <path>/VIO_Homework1_Data --stages keyframes,depth,loops,graph,maps --evaluate
#    (equivalently --stages vio,keyframes,depth,loops,graph,maps to include step 0)
#    times on an RTX 3500 Ada: keyframes <1 s, depth 75 s, loops 15 s, graph 1.5 s, maps 11 s, evaluation ~30 s

# 2. evaluation only (trajectories vs GT + map comparison)          -> results/evaluation/
python main.py slam-evaluate --data <path>/VIO_Homework1_Data

# 3. interactive viewer / headless video / screenshots
python main.py slam-view   --data <path>/VIO_Homework1_Data
python main.py slam-record --data <path>/VIO_Homework1_Data --video results/media/slam_viewer.mp4
python scripts/make_viewer_screenshots.py --data <path>/VIO_Homework1_Data

# 4. report figures, studies, report
python scripts/make_hw2_figures.py   --data <path>/VIO_Homework1_Data
python scripts/depth_model_study.py  --data <path>/VIO_Homework1_Data      # GT-free model selection
python scripts/graph_sensitivity.py  --data <path>/VIO_Homework1_Data      # analysis only
python report/build_report.py                                              # -> report/HW2_Report.pdf (names only)
python report/build_report.py --with-ids --out ../HW2_Report.pdf          # Moodle copy with student IDs (not in git)
python tools/make_submission_zip.py --report ../HW2_Report.pdf            # -> ../HW2_Dense_Mapping_Loop_Closure_submission.zip

# 5. tests (21; the viewer test needs VIO_DATA and the results)
python -m pytest tests -q
```

Any configuration value can be overridden, e.g. `--set loops.min_inliers=30 graph.loop_huber_k=2`.
`--cache <dir>` moves the cache (depth maps, keyframe features/clouds, ~250 MB) elsewhere.
Results are deterministic (fixed RANSAC seeds).

## Folder structure

```
slam_project/
├── main.py                    run | evaluate | view | record (HW1)   slam | slam-evaluate | slam-view | slam-record (HW2)
├── config/default.yaml        all parameters (HW1 sections + keyframes, depth, mapping, loops, graph)
├── vio/                       HW1 package (unchanged): DatasetReader, StereoVisualOdometry, KalmanFusion, ...
├── slam/
│   ├── keyframes.py           KeyframeManager
│   ├── depth.py               DepthEstimator (Depth Anything V2), StereoDepthCalibrator
│   ├── dense_mapper.py        DenseMapper (back-projection, merge, voxel + outlier filter, PLY)
│   ├── loop_closure.py        LoopClosureDetector (retrieval, PnP verification, body-frame conversion)
│   ├── se3.py                 SE(3) Exp/Log/adjoints (batched)
│   ├── pose_graph.py          PoseGraph, PoseGraphOptimizer (sparse LM, Huber)
│   ├── pipeline.py            SlamPipeline (stages, files)
│   ├── evaluation.py          TrajectoryEvaluator, MapEvaluator, plots (only GT reader of HW2)
│   ├── viewer.py              SlamViewer (interactive, extends the HW1 viewer)
│   ├── ply_io.py              NumPy PLY reader/writer
│   └── config.py              YAML sections -> dataclasses
├── scripts/                   HW2: make_hw2_figures, make_viewer_screenshots, depth_model_study,
│                              graph_sensitivity;  HW1: make_report_figures, dropout_experiment, ...
├── tests/                     unit tests (SE(3), Jacobians, LM vs SciPy, depth calibration, frames, ...)
├── report/                    build_report.py, HW2_Report.pdf
├── tools/make_submission_zip.py
└── results/
    ├── vio/                   HW1 output: frame_history.csv, trajectory_{imu,vision,fusion}.csv, evaluation/
    ├── keyframes/             keyframes.csv (kf_id, frame_id, timestamp_ns, VIO pose), keyframe_stats.json
    ├── depth/                 calibration.csv (a, b, inliers, RMSE, CV error per keyframe), depth_summary.json
    ├── loops/                 loop_constraints.csv (accepted: ids, timestamps, Z_ij, statistics, sigmas),
    │                          loop_candidates.csv (all, with rejection reason), loop_matches.npz, loop_summary.json
    ├── graph/                 trajectory_vio.csv, trajectory_optimized.csv, keyframes_optimized.csv,
    │                          pose_corrections.csv, loop_chi2.csv, optimization_report.json
    ├── maps/                  map_original.ply, map_optimized.ply, map_stats.json
    ├── evaluation/            summary.md/json, errors_*.csv, trajectory/RPE/map comparison figures
    ├── experiments/           depth_model_study.md, graph_sensitivity.md
    ├── report_figures/        figures of the PDF report
    └── media/                 slam_viewer.mp4, viewer_*.png
```

## Classes

| Class | Responsibility |
|---|---|
| `KeyframeManager` | selects keyframes on the VIO poses (motion/time criterion), keeps keyframe id ↔ frame ↔ timestamp ↔ pose |
| `DepthEstimator` | Depth Anything V2 inference (pre-processing, relative inverse depth, global descriptor) |
| `StereoDepthCalibrator` | per-keyframe RANSAC fit `d_stereo = a r + b`, cross-validation, metric depth + validity mask |
| `DenseMapper` | back-projection, `P_W = T_WB T_BC P_C`, merging, voxel + statistical outlier filter, PLY |
| `LoopClosureDetector` | candidate retrieval, Hamming matching, PnP-RANSAC + LM, validation, `Z_ij` in the body frame |
| `PoseGraph`, `PoseGraphOptimizer` | factors (prior/odometry/loop), robust cost, sparse Levenberg–Marquardt on SE(3) |
| `SlamPipeline` | runs the stages and writes all result files |
| `TrajectoryEvaluator`, `MapEvaluator` | GT metrics (ATE, RPE, …), map counts, revisit alignment, reference-scan accuracy |
| `SlamViewer` | interactive viewer / video / screenshots |

## Coordinate conventions

* `T_AB` maps coordinates from frame B into frame A: `p_A = T_AB p_B` (homogeneous 4×4).
* **B** body = IMU frame (`T_BS = I`); **C** = rectified cam0 (x right, y down, z forward),
  `T_BC = T_B_C0 · [R0ᵀ | 0]` with `R0` from `cv2.stereoRectify` (HW1). Rectified intrinsics
  `K_rect` (f = 436.2 px, cx = 364.4, cy = 256.9) for the 752×480 rectified image; baseline 0.1101 m.
* **W** world = the local frame of HW1: origin at the first rectified-camera position, z up (gravity
  from the static accelerometer), x along the first horizontal viewing direction; metres.
* Trajectories are stored as `T_WB(k)` (body → world) with int64 ns timestamps
  (`timestamp_ns,t,x,y,z,qw,qx,qy,qz`).
* Tangent vectors `ξ = [φ; ρ]` (rotation first, as GTSAM's Pose3), perturbations on the right
  `T ← T Exp(δ)`.
* Relative pose `Z_ij = T_WB(i)⁻¹ T_WB(j)` (pose of body j in body i); loop measurement from PnP
  `T_CjCi` → `Z_ij = T_BC T_CjCi⁻¹ T_CB`.

## AI depth estimation and metric calibration

* **Model**: Depth Anything V2 Base (Yang et al., *Depth Anything V2*, NeurIPS 2024), Hugging Face
  `transformers` `AutoModelForDepthEstimation`, inference only.
* **Input**: rectified cam0 (grey, replicated to RGB), bicubic resize keeping the aspect ratio to
  518 px short side, both sides multiples of 14 (812×518), scaled to [0,1], ImageNet mean/std.
* **Output**: *relative inverse depth* r(u,v) (disparity-like, affine-invariant: r ≈ s/Z + t with
  unknown s, t per image; not metric), bilinearly upsampled to 752×480 so `K_rect` applies.
* **Calibration (no GT)**: at the HW1 stereo ORB points (sub-pixel disparity, ratio/Hamming/row
  checks, 0.3–8 m), stereo disparity `d = fB/Z` is fitted per keyframe as **`d = a r + b`** with
  RANSAC (2-point sets, 1.0 px inlier threshold, 300 iterations) + least-squares refit;
  metric depth **`D = fB / (a r + b)`**. A keyframe is rejected with < 60 stereo points, inlier
  ratio < 0.5 or a ≤ 0 (6 of 201 keyframes).
* **Model choice** (`results/experiments/depth_model_study.md`, 5-fold CV against held-out stereo
  points, no GT): affine disparity 1.89 % median error; scale-only 21.1 % (a shift is required);
  quadratic 1.78 % (marginal gain, unstable extrapolation outside the calibrated range); affine in
  depth 3.62 %; Depth Anything V2 **Metric-Indoor** raw 12.1 % (scale-only corrected 2.97 %) –
  the "metric" network is not reliable metric depth here, hence the stereo calibration.
* **Invalid-depth filtering**: `a r + b > fB/6 m`; 0.3 m ≤ D ≤ min(6 m, per-keyframe limit);
  per-keyframe limit from the uncertainty `σ_D/D = D σ_d/(fB) ≤ 10 %` (σ_d = MAD of the fit
  residuals); flying pixels with a 4-neighbour |Δ log D| > 0.05; 8 px border.
* **Dense map**: every 3rd pixel back-projected, `Z = D(u,v), X = (u−cx)Z/fx, Y = (v−cy)Z/fy`,
  grey value kept; `P_W = T_WB(k) T_BC P_C`; merged, 3 cm voxel grid (colours averaged),
  statistical outlier removal (20 neighbours, 2σ); PLY. The optimised map is rebuilt from the same
  cached camera-frame clouds with each keyframe's optimised pose (not one rigid transform).

## Loop closure: thresholds

| Step | Threshold | Reason |
|---|---|---|
| temporal exclusion | t_j − t_i ≥ 15 s | only non-consecutive revisits; VIO drift over < 15 s is small |
| ORB retrieval | top-3 by score, score ≥ 25 ratio-test matches | baseline appearance retrieval |
| learned retrieval | top-3 by DINOv2 cosine similarity ≥ 0.80 | supplement (encoder of the depth network, no extra model) |
| descriptor matching | Lowe ratio 0.8, Hamming ≤ 64/256, mutual check, ≥ 30 matches | rejects ambiguous matches (repetitive floor/mats) |
| PnP-RANSAC | AP3P, 1000 iterations, 2.0 px, conf. 0.999, then LM on inliers | larger viewpoint change than VO (1.5 px) |
| inliers / ratio | ≥ 40 and ≥ 30 % | enough independent support |
| reprojection RMSE | ≤ 1.2 px | ~ VO inlier RMSE |
| positive depth | all inliers Z > 0.1 m in both cameras | cheirality |
| coverage | inliers in ≥ 6 cells of a 4×6 grid | avoids degenerate, clustered geometry |
| relative motion | ≤ 3 m, ≤ 60° | same room, overlapping views |
| two-way consistency | PnP j→i vs inverse of i→j: ≤ 5 cm, ≤ 1° | independent re-estimate |
| drift gate + direction | ‖Z_loop vs Z_VIO‖ ≤ 1 m / 10° and closer to Z_VIO than to its inverse | VIO drift is far below; verifies the direction of Z_ij |
| per keyframe | at most 2 loops (most inliers) | avoids over-weighting one view |

Learned retrieval proposed 559 candidates; the 41 accepted loops it found were all also in the
ORB top-3 (24 more came from ORB only), i.e. on this sequence the learned descriptor confirmed but
did not add loops.

## Factor noise and optimisation settings

| Factor | σ (rot, trans) | Origin |
|---|---|---|
| prior on T_0 | 0.001°, 0.1 mm | fixes the gauge to the HW1 world frame |
| odometry (k, k+1) | 0.25°/√s · √Δt, 0.02 m/√s · √Δt → 0.056°, 4.5 mm per 50 ms frame | random-walk drift model; densities rounded from the **GT-free** loop-vs-VIO discrepancy estimate (0.265°/√s, 0.020 m/√s, `loop_summary.json`) |
| loop (i, j) | max(3 × PnP σ, 0.2°), max(3 × PnP σ, 2 cm); median 0.25°, 2 cm | PnP Gauss–Newton covariance `σ_px² (JᵀJ)⁻¹`, inflated ×3 for the unmodelled stereo-depth noise of the 3D points |

* Residual `r_ij = Log(Z_ij⁻¹ T_i⁻¹ T_j)` (6-D), cost `½[‖r₀‖²_Ω + Σ_odo ‖r‖²_Ω + Σ_loop ρ(‖r‖²_Ω)]`,
  Ω = diag(σ⁻²) (radians, metres).
* Robust loss: Huber on the Mahalanobis distance, k = 3 (ρ(s) = s for √s ≤ 3, 2k√s − k² else);
  after convergence loops with χ² > 22.46 (6 dof, 99.9 %) would be switched off and the graph
  re-optimised (none were).
* Solver: own sparse Levenberg–Marquardt (Marquardt scaling `λ diag(JᵀWJ)`, λ₀ = 10⁻⁴, ÷10 on
  success, ×10 on failure, step accepted only if the robust cost decreases), SuperLU solve,
  ≤ 100 iterations, relative cost tolerance 10⁻¹⁰. Analytic Jacobians
  `∂r/∂δ_j = J_r⁻¹(r)`, `∂r/∂δ_i = −J_r⁻¹(r) Ad(T_j⁻¹ T_i)`, verified numerically; the optimum
  matches SciPy's `least_squares` (tests). GTSAM has no wheels for Windows/Python 3.11.
* All 2912 poses are nodes, so no correction propagation is needed. (A keyframe-only graph with
  rigid propagation `T_opt(f) = T_opt(kf) T_vio(kf)⁻¹ T_vio(f)` gives the same ATE, see
  `results/experiments/graph_sensitivity.md`.)

## Interactive viewer (`python main.py slam-view`)

Left: 3D world frame (orbit = left-drag, zoom = wheel/right-drag) with the VIO trajectory
(green, drawn incrementally as estimated online), the optimised trajectory (purple, offline result),
original map (green tint, grows keyframe by keyframe with VIO poses), optimised map (purple tint),
loop edges (red, appear when the loop is closed), keyframes, camera frusta (VIO + optimised), GT
(display only, anchored at the start). Every layer has a toggle. Controls: Play/Pause, Step,
Restart, **Mode: frame / keyframe** playback, speed, **< loop / loop >** (jump between loops).
Right: synchronised rectified cam0 image and the metric AI depth of the current keyframe, the
latest (or selected) loop match with PnP inliers (green) and rejected matches (red), status line
(frame, time, keyframe, VIO and optimised position, correction, tracking statistics, depth
calibration, loops). Video: `results/media/slam_viewer.mp4`, screenshots `results/media/viewer_*.png`.

## Limitations

* **Offline** global optimisation: the online VIO is not corrected during the run.
* Pose graph only (no bundle adjustment, no IMU pre-integration factors); odometry factors are
  modelled as independent, although the loosely-coupled VIO poses are temporally correlated.
* The monocular depth is affine-calibrated per keyframe; the network is not exactly affine
  (quadratic residual curvature at near range), errors grow with depth (≈ 4 cm at 1–2 m, ≈ 8 cm
  at 4–6 m vs. the reference scan) and textureless walls rely on the network prior only.
* A ~5° constant rotation between our body-frame estimate and the GT body frame (already seen in
  HW1) inflates the *body-frame* RPE and the orientation RMSE of both trajectories; the world-frame
  RPE is reported as an offset-free diagnostic.
* Learned retrieval did not add loops on this sequence; with strong appearance changes it might.
* Tested on V1_01_easy only.

## Auxiliary tools and attribution

Pretrained model: Depth Anything V2 (L. Yang et al., 2024; Apache-2.0) via Hugging Face
`transformers`. Libraries: OpenCV (ORB, BFMatcher, stereoRectify, triangulatePoints,
solvePnPRansac, solvePnPRefineLM, projectPoints), NumPy, SciPy (sparse LU, cKDTree, rotations),
PyTorch, Open3D (voxel grid, statistical outlier removal), Matplotlib, PyYAML, ReportLab (report),
ffmpeg (video encoding). An AI coding assistant (Claude) was used to help write code and
documentation; all design choices, results and their interpretation were checked by the group.
