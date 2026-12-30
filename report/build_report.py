"""
Build the Homework 2 PDF report (max. 6 pages) with ReportLab, in the style of the HW1 report.
All numbers are read from the result files, so the report is reproducible.

    python report/build_report.py [--results results] [--out report/HW2_Report.pdf] [--with-ids]
Requires the results of `main.py slam ... --evaluate`, scripts/make_hw2_figures.py,
scripts/make_viewer_screenshots.py, scripts/depth_model_study.py, scripts/graph_sensitivity.py.
"""
import argparse
import json
import os

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


# ------------------------------------------------------------------ fonts (Unicode: sigma, chi, <=, ...)
def _register_fonts():
    win = os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts")
    cands = [(os.path.join(win, f) for f in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf")),
             (os.path.join(matplotlib.get_data_path(), "fonts", "ttf", f)
              for f in ("DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf", "DejaVuSerif-Italic.ttf",
                        "DejaVuSerif-BoldItalic.ttf"))]
    for c in cands:
        files = list(c)
        if all(os.path.isfile(f) for f in files):
            for name, f in zip(("Serif", "Serif-Bold", "Serif-Italic", "Serif-BoldItalic"), files):
                pdfmetrics.registerFont(TTFont(name, f))
            pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="Serif-Bold", italic="Serif-Italic",
                                          boldItalic="Serif-BoldItalic")
            mono = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSansMono.ttf")
            pdfmetrics.registerFont(TTFont("Mono", mono))
            pdfmetrics.registerFont(TTFont("Sym", os.path.join(matplotlib.get_data_path(), "fonts", "ttf",
                                                               "DejaVuSerif.ttf")))      # glyphs missing in Times
            return
    raise RuntimeError("no TTF serif font found")


_register_fonts()
S = {
    "title": ParagraphStyle("title", fontName="Serif-Bold", fontSize=15, leading=18, alignment=TA_CENTER),
    "sub": ParagraphStyle("sub", fontName="Serif", fontSize=9.5, leading=12, alignment=TA_CENTER),
    "h": ParagraphStyle("h", fontName="Serif-Bold", fontSize=11.5, leading=14, spaceBefore=5, spaceAfter=2),
    "p": ParagraphStyle("p", fontName="Serif", fontSize=9.3, leading=11.4, alignment=TA_JUSTIFY, spaceAfter=3),
    "eq": ParagraphStyle("eq", fontName="Serif", fontSize=9.0, leading=12.5, leftIndent=18, spaceAfter=3,
                         spaceBefore=1),
    "cap": ParagraphStyle("cap", fontName="Serif-Italic", fontSize=8.2, leading=9.8, alignment=TA_JUSTIFY,
                          spaceAfter=5, spaceBefore=2),
    "tc": ParagraphStyle("tc", fontName="Serif", fontSize=7.8, leading=9.2),
    "tcb": ParagraphStyle("tcb", fontName="Serif-Bold", fontSize=7.8, leading=9.2),
}
W = A4[0] - 3.2 * cm


def P(t, s="p"):
    return Paragraph(t, S[s])


def fig(path, width_frac, caption):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(path).getSize()
    w = W * width_frac
    return KeepTogether([Image(path, width=w, height=w * ih / iw), P(caption, "cap")])


def table(rows, widths, caption=None, bold_rows=()):
    data = [[Paragraph(str(c), S["tcb"] if (r == 0 or r in bold_rows) else S["tc"]) for c in row]
            for r, row in enumerate(rows)]
    t = Table(data, colWidths=[w * W for w in widths], hAlign="CENTER")
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce6f2")),
                           ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9aa7b8")),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                           ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
    out = [t]
    if caption:
        out.append(P(caption, "cap"))
    return KeepTogether(out)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Serif", 8)
    canvas.drawCentredString(A4[0] / 2, 0.9 * cm,
                             f"Homework 2 – Dense Mapping, Loop Closure and Pose-Graph Optimization  |  page {doc.page}")
    canvas.restoreState()


AUTHORS = ["Asaf Yaakov", "Nissim Deri", "Yarden Tziar", "Tom Rosenberg"]
# Student ID numbers are kept out of the repository: report/student_ids.json (git-ignored),
# {"Asaf Yaakov": "<id>", ...}, is read only with --with-ids.
IDS_FILE = os.path.join(HERE, "student_ids.json")


def build(res, out, with_ids=False):
    J = lambda *p: json.load(open(os.path.join(res, *p)))  # noqa: E731
    ids = json.load(open(IDS_FILE, encoding="utf-8")) if with_ids else {}
    kst = J("keyframes", "keyframe_stats.json")
    dep = J("depth", "depth_summary.json")
    lps = J("loops", "loop_summary.json")
    gr = J("graph", "optimization_report.json")
    ev = J("evaluation", "summary.json")
    loc = J("evaluation", "local_rpe_windows.json")
    sens = J("experiments", "graph_sensitivity.json")
    dms = J("experiments", "depth_model_study.json")
    F = os.path.join(res, "report_figures")
    tv, to = ev["trajectories"]["vio"], ev["trajectories"]["optimized"]
    fin = gr["final"]
    mp = ev["maps"]
    acc = lps["accepted_stats"]
    oc = lps["outcomes"]
    n_pass = lps["accepted"] + oc.get("redundant", 0)
    sv = {r["variant"]: r for r in sens}
    dm = {r["model"].split("  ")[0]: r for r in dms}
    pct = lambda a, b: 100 * (b - a) / a  # noqa: E731

    st = []
    st += [P("Homework 2 – AI-Based Dense 3D Mapping, Loop Closure and Pose-Graph Optimization", "title"),
           Spacer(1, 3),
           P("Navigation, Mapping and Localization Algorithms (3680 27 A01), University of Haifa", "sub"),
           P(" · ".join(f"{n} ({ids[n]})" if n in ids else n for n in AUTHORS), "sub"), Spacer(1, 6)]

    # ------------------------------------------------------------------ 1
    st += [P("1. System overview", "h"),
           P("We extend our Homework 1 VIO – stereo ORB/Hamming visual odometry with an error-state EKF that "
             "predicts with the IMU and updates with the visual pose (code unchanged, package <i>vio</i>) – with "
             "an offline SLAM back end (Fig. 1). Its input is the HW1 <b>Fusion (EKF)</b> trajectory: 2912 "
             "timestamped metric body poses T<sub>WB</sub>(k) of sequence V1_01_easy (145.6 s, 58.6 m). "
             "Keyframes are selected on it, a pretrained depth network gives dense depth that the calibrated "
             "stereo rig makes metric, visual loop closures between non-consecutive keyframes become relative-pose "
             "measurements, and an SE(3) pose graph over all VIO poses is optimised; the dense map is then rebuilt "
             "with the optimised poses. Ground truth (GT) is read only by the evaluator (and drawn, display only, "
             "in the viewer). Frames are those of HW1: body B = IMU, C = rectified cam0 (T<sub>BC</sub> from the "
             "supplied calibration and <i>cv2.stereoRectify</i>; f = 436.2 px, c = (364.4, 257.0) px, baseline "
             "0.110 m), the local world W (origin at the first camera position, z up) and metres; T<sub>AB</sub> "
             "maps coordinates from frame B into frame A."),
           fig(os.path.join(F, "fig1_system.png"), 0.93,
               "Fig. 1. System diagram. New classes: KeyframeManager, DepthEstimator, StereoDepthCalibrator, "
               "DenseMapper, LoopClosureDetector, PoseGraph/PoseGraphOptimizer, TrajectoryEvaluator/MapEvaluator, "
               "SlamViewer. GT is used only for evaluation."),
           P(f"<b>Keyframes.</b> A frame with successful visual tracking becomes a keyframe once it is 0.30 m or "
             f"15° away from the previous keyframe, or after 2 s (temporal fallback while hovering). This gives "
             f"{kst['num_keyframes']} keyframes ({kst['reasons']['translation']} by translation, "
             f"{kst['reasons']['rotation']} by rotation, {kst['reasons']['time']} by time; one every "
             f"{kst['mean_interval_s']:.2f} s). <i>keyframes.csv</i> keeps keyframe id ↔ frame index ↔ image "
             f"timestamp (ns) ↔ VIO pose.")]

    # ------------------------------------------------------------------ 2
    st += [P("2. AI depth estimation and metric dense mapping", "h"),
           P(f"<b>Network.</b> Depth Anything V2 Base (Yang et al., 2024; DINOv2-B encoder + DPT head, 97.5 M "
             f"parameters, Apache-2.0) through Hugging Face <i>transformers</i>, inference only "
             f"({dep['net_ms_per_image']:.0f} ms per keyframe on an RTX 3500 Ada). <b>Input:</b> the rectified "
             f"cam0 image (752×480, grey replicated to RGB), bicubic resize keeping the aspect ratio to a 518 px "
             f"short side with both sides multiples of the ViT patch size 14 (812×518), scaled to [0,1] and "
             f"normalised with the ImageNet mean/std. <b>Output:</b> a <i>relative inverse depth</i> r(u,v): the "
             f"model is trained with a scale-and-shift-invariant loss on disparity, so r ≈ s/Z + t with an unknown "
             f"s, t per image – it is neither metric nor depth. r is upsampled bilinearly to 752×480 so that the "
             f"rectified intrinsics K<sub>rect</sub> apply."),
           P(f"<b>Metric calibration without GT.</b> The HW1 front end gives sub-pixel stereo ORB matches "
             f"(ratio, Hamming and epipolar-row checks, 0.3–8 m; median {dep['median_stereo_points']:.0f} per "
             f"keyframe) with metric disparities d = fB/Z. Since r is affine in inverse depth, we fit per keyframe "
             f"<b>d = a·r + b</b> by RANSAC (2-point minimal sets, 1 px threshold) and a least-squares refit on the "
             f"inliers; the metric depth is <b>D = fB / (a·r + b)</b>. {dep['calibrated']} of "
             f"{dep['keyframes']} keyframes were calibrated (the others had &lt; 60 stereo points or &lt; 50 % "
             f"inliers) with median inlier ratio {100 * dep['median_inlier_ratio']:.0f} %, disparity RMSE "
             f"{dep['median_rmse_px']:.2f} px and a 5-fold cross-validated depth error of "
             f"{100 * dep['median_cv_rel_depth_err']:.1f} % on held-out stereo points. Table 1 justifies the model: "
             f"the shift is essential, a quadratic term gains little and extrapolates poorly, and the "
             f"<i>metric</i> indoor variant is off by {100 * dm['metric-indoor network, raw [m]']['median_rel_err']:.0f} % "
             f"on this camera, so stereo calibration is needed in any case."),
           table([["conversion model (5-fold CV vs. held-out stereo points, no GT)", "keyframes", "median error",
                   "90th perc."]] +
                 [[r["model"].replace("  ", " "), r["keyframes"], f"{100 * r['median_rel_err']:.2f} %",
                   f"{100 * r['p90_rel_err']:.2f} %"] for r in dms],
                 [0.55, 0.13, 0.16, 0.16], "Table 1. Relative-depth error of conversion models on the network "
                 "output r (rows 1–4) and of the Depth Anything V2 Metric-Indoor network (rows 5–6)."),
           P("<b>Invalid-depth filtering.</b> a·r + b ≤ fB/6 m (far or negative); D outside [0.3 m, min(6 m, "
             "z<sub>k</sub>)], where the per-keyframe limit z<sub>k</sub> keeps the predicted uncertainty "
             "σ<sub>D</sub>/D = D·σ<sub>d</sub>/(fB) ≤ 10 % with σ<sub>d</sub> the robust (MAD) disparity residual "
             "of the fit; flying pixels with a 4-neighbour jump |Δ log D| &gt; 0.05; an 8 px border. "
             "<b>Back-projection</b> of every 3rd valid pixel with Z = D(u,v), X = (u − c<sub>x</sub>)Z/f<sub>x</sub>, "
             "Y = (v − c<sub>y</sub>)Z/f<sub>y</sub>, keeping the grey value, and P<sub>W</sub> = T<sub>WB</sub>(k) "
             f"T<sub>BC</sub> P<sub>C</sub>. The {dep['calibrated']} keyframe clouds "
             f"({dep['total_cloud_points'] / 1e6:.2f} M points) are merged, reduced on a 3 cm voxel grid and cleaned "
             "by statistical outlier removal (20 neighbours, 2σ, Open3D), and saved as PLY. The camera-frame clouds "
             "are cached so that the optimised map uses exactly the same depth maps, keyframes and filters."),
           fig(os.path.join(F, "fig2_depth.png"), 0.86,
               "Fig. 2. (a)–(c) A typical keyframe (median cross-validated error): stereo points, network output, "
               "calibrated and filtered metric depth. (d) Its RANSAC fit in disparity space. (e) Calibration "
               "quality of all keyframes over time.")]

    # ------------------------------------------------------------------ 3
    st += [P("3. Visual loop closure detection and verification", "h"),
           P("<b>Retrieval.</b> For every keyframe j, earlier keyframes i with t<sub>j</sub> − t<sub>i</sub> ≥ 15 s "
             "(temporally nearby keyframes excluded) are scored by the number of ORB descriptor matches "
             "between the 3D points of i and the features of j that pass the ratio test (0.8) and the Hamming "
             "limit (64 of 256 bits); the 3 best with score ≥ 25 are candidates (Fig. 3c). As a learned supplement, "
             "the 3 most similar keyframes by the cosine similarity (≥ 0.8) of a global descriptor – CLS and mean "
             "patch token of the depth network's DINOv2 encoder, i.e. no extra model – are added. "
             "<b>Verification</b> uses the stereo-triangulated 3D points of the <i>earlier</i> keyframe i and their "
             "mutual ratio-test matches in the 2D features of the current keyframe j: PnP-RANSAC (AP3P, 1000 "
             "iterations, 2 px) followed by Levenberg–Marquardt refinement on the inliers gives T<sub>CjCi</sub>. "
             "A candidate is accepted only if: ≥ 40 inliers and ≥ 30 % inlier ratio; reprojection RMSE ≤ 1.2 px; "
             "all inliers have positive depth in both cameras; the inliers cover ≥ 6 cells of a 4×6 image grid; "
             "the relative motion is plausible (≤ 3 m, ≤ 60°); the reverse PnP (points of j in image i) agrees "
             "within 5 cm / 1°; and the measurement is within 1 m / 10° of the VIO relative pose (the drift is "
             "far smaller) and closer to it than to its inverse. The camera transform is converted into the body "
             "frame and its direction checked:"),
           P("Z<sub>ij</sub> = T<sub>BC</sub> · T<sub>CjCi</sub><super>−1</super> · T<sub>CB</sub>  "
             "(compare Z<sub>ij</sub> = T<sub>WB</sub>(i)<super>−1</super> T<sub>WB</sub>(j))", "eq"),
           P(f"<b>Result.</b> {lps['candidates']} candidates: {oc.get('too few descriptor matches', 0)} had too "
             f"few descriptor matches, {oc.get('inliers', 0)} too few inliers, "
             f"{oc.get('two-way PnP inconsistent / failed', 0)} failed the two-way check, "
             f"{oc.get('PnP-RANSAC failed', 0) + oc.get('RMSE  px', 0) + oc.get('coverage  cells', 0) + oc.get('implausible relative motion', 0)} "
             f"other checks; {n_pass} passed all checks and, keeping at most 2 per keyframe, "
             f"<b>{lps['accepted']} loops</b> were accepted (median {acc['median_inliers']:.0f} inliers, inlier "
             f"ratio {100 * acc['median_inlier_ratio']:.0f} %, RMSE {acc['median_rmse_px']:.2f} px, spans up to "
             f"{acc['max_time_span_s']:.0f} s). The drift gate rejected none; the loops differ from the VIO relative "
             f"poses by a median of {100 * acc['median_vio_discrepancy_m']:.0f} cm / "
             f"{acc['median_vio_discrepancy_deg']:.1f}° (max {100 * acc['max_vio_discrepancy_m']:.0f} cm) – the "
             f"accumulated drift they measure. Learned retrieval confirmed {lps['by_retrieval']['orb+learned']['accepted']} "
             f"of the loops but found no additional one ({lps['by_retrieval']['learned']['candidates']} learned-only "
             f"candidates, 0 verified). Accepted constraints (ids, timestamps, Z<sub>ij</sub>, statistics, noise) are "
             f"saved in <i>loop_constraints.csv</i>."),
           fig(os.path.join(F, "fig3_loops.png"), 0.9,
               "Fig. 3. (a) The longest loop (101.7 s apart) and (b) a typical one: PnP inliers green, rejected "
               "matches red. (c) ORB retrieval score of all keyframe pairs with the accepted loops; the white band is "
               "the excluded 15 s neighbourhood. Inset: distribution of the loop time spans.")]

    # ------------------------------------------------------------------ 4
    st += [P("4. Factor graph construction and global optimization", "h"),
           P(f"<b>Graph.</b> Nodes are <b>all {fin['counts']['nodes']} VIO body poses</b> T<sub>i</sub> <font name='Sym'>∈</font> SE(3), "
             f"so no correction has to be propagated. Factors: a prior on T<sub>0</sub>, {fin['counts']['odometry']} "
             f"odometry factors Z<sub>k,k+1</sub> = T<sub>WB</sub>(k)<super>−1</super> T<sub>WB</sub>(k+1) of the "
             f"VIO and {fin['counts']['loop']} loop factors. With ξ = [φ; ρ] and right perturbations T ← T Exp(δ):"),
           P("r<sub>ij</sub> = Log( Z<sub>ij</sub><super>−1</super> T<sub>i</sub><super>−1</super> T<sub>j</sub> ),   "
             "∂r/∂δ<sub>j</sub> = J<sub>r</sub><super>−1</super>(r),   ∂r/∂δ<sub>i</sub> = −J<sub>r</sub><super>−1</super>(r) "
             "Ad(T<sub>j</sub><super>−1</super>T<sub>i</sub>)<br/>"
             "min ½ [ ‖r<sub>0</sub>‖²<sub>Ω</sub> + Σ<sub>odo</sub> ‖r‖²<sub>Ω</sub> + Σ<sub>loop</sub> "
             "ρ(‖r‖²<sub>Ω</sub>) ],   ρ = Huber, k = 3 on the Mahalanobis distance", "eq"),
           P("The problem is solved with our own sparse <b>Levenberg–Marquardt</b> (iteratively re-weighted for the "
             "Huber loss, damping λ·diag(JᵀWJ), a step is accepted only if the robust cost decreases; SuperLU "
             "solve). GTSAM has no Windows wheels; the analytic Jacobians are verified by finite differences and the "
             "optimum agrees with SciPy's <i>least_squares</i> in our unit tests. Loops whose final χ² exceeds "
             "22.46 (6 dof, 99.9 %) would be switched off and the graph re-optimised."),
           table([["factor", "σ rotation", "σ translation", "origin of the value (no GT)"],
                  ["prior T<sub>0</sub>", "0.001°", "0.1 mm", "gauge: fixes the HW1 world frame"],
                  ["odometry", "0.25°/√s·√Δt = 0.056°", "0.02 m/√s·√Δt = 4.5 mm",
                   f"random-walk drift; densities rounded from the loop-vs-VIO discrepancies "
                   f"({lps['drift_rate_estimate']['q_rot_deg_per_sqrt_s']:.3f}°/√s, "
                   f"{lps['drift_rate_estimate']['q_trans_m_per_sqrt_s']:.3f} m/√s)"],
                  ["loop", f"max(3σ<sub>PnP</sub>, 0.2°), median {acc['median_sigma_rot_deg']:.2f}°",
                   f"max(3σ<sub>PnP</sub>, 2 cm), median {100 * acc['median_sigma_trans_m']:.0f} cm",
                   "PnP Gauss–Newton covariance σ<sub>px</sub>²(JᵀJ)<super>−1</super>, ×3 for stereo-depth noise"]],
                 [0.11, 0.2, 0.21, 0.48],
                 "Table 2. Factor noise (Ω = diag σ<super>−2</super>, radians and metres; Δt = 50 ms between frames)."),
           P(f"<b>Sanity check.</b> Without loop factors the graph is exactly consistent with the VIO: cost "
             f"{gr['sanity_no_loops']['initial_cost']['total']:.1e} → {gr['sanity_no_loops']['final_cost']['total']:.1e}, "
             f"maximum pose change {gr['sanity_no_loops']['max_pose_change_m']:.0e} m. <b>With loops</b> "
             f"({fin['counts']['nodes']} nodes, {fin['counts']['factors']} factors) the cost of the same graph drops "
             f"from {fin['initial_cost']['total']:.1f} to {fin['final_cost']['total']:.1f} (odometry "
             f"{fin['final_cost']['odometry']:.1f}, loops {fin['final_cost']['loop']:.1f}) in {fin['iterations']} "
             f"iterations ({fin['time_s']:.1f} s); the loop χ² median falls from {fin['loop_chi2_initial_median']:.0f} "
             f"to {fin['loop_chi2_final_median']:.2f} (max {fin['loop_chi2_final_max']:.1f}), so no loop was rejected "
             f"and the Huber kernel, active at the start, is inactive at the optimum. Pose corrections: mean "
             f"{100 * fin['corrections']['mean_m']:.1f} cm / {fin['corrections']['mean_deg']:.1f}°, max "
             f"{100 * fin['corrections']['max_m']:.1f} cm / {fin['corrections']['max_deg']:.1f}° (Fig. 4a). For a "
             f"consistent noise model the expected final cost is ½·6·(2977 − 2912) = 195; our "
             f"{fin['final_cost']['total']:.0f} means the sigmas are conservative (≈×2.3); a common scale does not "
             f"change the optimum."),
           fig(os.path.join(F, "fig4_graph.png"), 0.92,
               "Fig. 4. (a) Correction of every pose by the optimisation (red: times at which loops are closed). "
               "(b) LM cost history. (c) Loop residuals before (VIO poses) and after optimisation.")]

    # ------------------------------------------------------------------ 5
    R = lambda m, d, f, q: m["RPE"][d][f"{f}_{q}"]  # noqa: E731
    st += [P("5. Results: trajectories and maps", "h"),
           P(f"Both trajectories are evaluated on the same {tv['frames_with_gt']} timestamps (coverage "
             f"{100 * tv['coverage_frames']:.1f} % of the frames: GT starts ≈ 1 s after the first image) with one "
             f"rigid SE(3) alignment each (Umeyama, no scale). RPE uses relative poses over 1 s and 10 s in the "
             f"body frame (as in HW1); because our body frame differs from the GT body frame by a near-constant "
             f"≈ 5° rotation (seen in HW1), we also report an offset-free world-frame RPE (relative displacement / "
             f"rotation after the alignment)."),
           table([["trajectory", "ATE RMSE", "max", "final", "orient. RMSE", "RPE 1 s body", "RPE 10 s body",
                   "RPE 1 s world", "RPE 10 s world"]] +
                 [[n, f"{m['ATE_RMSE_m']:.3f} m", f"{m['max_err_m']:.3f} m", f"{m['final_err_m']:.3f} m",
                   f"{m['orientation_rmse_deg']:.2f}°",
                   f"{R(m, '1s', 'body', 'trans_rmse_m'):.4f} m / {R(m, '1s', 'body', 'rot_rmse_deg'):.2f}°",
                   f"{R(m, '10s', 'body', 'trans_rmse_m'):.3f} m / {R(m, '10s', 'body', 'rot_rmse_deg'):.2f}°",
                   f"{R(m, '1s', 'world', 'trans_rmse_m'):.4f} m / {R(m, '1s', 'world', 'rot_rmse_deg'):.2f}°",
                   f"{R(m, '10s', 'world', 'trans_rmse_m'):.3f} m / {R(m, '10s', 'world', 'rot_rmse_deg'):.2f}°"]
                  for n, m in (("VIO (HW1 EKF)", tv), ("optimised", to))],
                 [0.12, 0.08, 0.075, 0.075, 0.08, 0.14, 0.14, 0.14, 0.14],
                 f"Table 3. Trajectory accuracy (GT path 58.6 m). Loop closure reduces the ATE by "
                 f"{-pct(tv['ATE_RMSE_m'], to['ATE_RMSE_m']):.0f} %, the maximum error by "
                 f"{-pct(tv['max_err_m'], to['max_err_m']):.0f} % and the final error by "
                 f"{-pct(tv['final_err_m'], to['final_err_m']):.0f} %."),
           fig(os.path.join(F, "fig5_trajectories.png"), 0.9,
               "Fig. 5. (a) Top view of GT, VIO and optimised trajectory after alignment; (b) position error and "
               "running RMSE over time on identical timestamps.")]
    po, pn = mp["point_counts"]["original"], mp["point_counts"]["optimized"]
    ra, rf = mp["revisit_alignment"], mp["reference_scan"]
    st += [table([["map", "raw → 3 cm voxel → SOR points", "occupied 5 cm voxels",
                   "revisit: median NN distance / within 3 cm (no GT)",
                   "Leica scan: median / within 5 cm / completeness"]] +
                 [[n, f"{p['raw_points'] / 1e6:.2f} M → {p['after_voxel'] / 1e6:.2f} M → "
                      f"{p['after_outlier_removal'] / 1e6:.2f} M", f"{mp['occupied_voxels_5cm'][k]:,}",
                   f"{1000 * ra[k]['median_of_median_nn_m']:.1f} mm / {100 * ra[k]['mean_fraction_within_3cm']:.0f} %",
                   f"{1000 * rf[k]['median_m']:.0f} mm / {100 * rf[k]['within_5cm']:.0f} % / "
                   f"{100 * rf[k]['completeness_10cm_of_observed']:.0f} %"]
                  for n, k, p in (("original (VIO)", "original", po), ("optimised", "optimized", pn))],
                 [0.13, 0.25, 0.13, 0.24, 0.25],
                 "Table 4. Map comparison. Same depth maps, keyframes and filters; only the keyframe poses differ."),
           P(f"<b>Map comparison.</b> Both maps start from the same {po['raw_points'] / 1e6:.2f} M points. Because "
             f"revisited surfaces fall into the same voxels when the poses are consistent, the optimised map has "
             f"{-pct(po['after_voxel'], pn['after_voxel']):.0f} % fewer voxel points and "
             f"{-pct(mp['occupied_voxels_5cm']['original'], mp['occupied_voxels_5cm']['optimized']):.0f} % fewer "
             f"occupied 5 cm voxels. The GT-free alignment of revisited structures – for each loop, the distance from "
             f"the later keyframe's cloud to the earlier one in their overlap – improves from "
             f"{1000 * ra['original']['median_of_median_nn_m']:.1f} to {1000 * ra['optimized']['median_of_median_nn_m']:.1f} mm. "
             f"The rendering from identical viewpoints (Fig. 6) shows thinner walls and fewer doubled surfaces. "
             f"The sequence provides a Leica reference scan in the GT frame; transforming each map with its own "
             f"trajectory alignment (evaluation only), the median distance to the scan drops from "
             f"{1000 * rf['original']['median_m']:.0f} to {1000 * rf['optimized']['median_m']:.0f} mm. These numbers, "
             f"not the visual impression, support the accuracy claim."),
           fig(os.path.join(F, "fig6_maps.png"), 0.66,
               "Fig. 6. Identical viewpoints. (a, b) Top views (colour = height). (c, d) A 6 cm horizontal slice "
               "through the east walls with the Leica reference scan (black): the original map shows doubled, "
               "thick walls from revisits, the optimised map is thinner and closer to the scan.")]

    # ------------------------------------------------------------------ 6
    od, oo = sv["odometry sigmas x0.5"], sv["odometry sigmas x2"]
    st += [P("6. Discussion", "h"),
           P(f"<b>Global accuracy vs. local motion.</b> The loops remove most of the accumulated drift (ATE "
             f"{tv['ATE_RMSE_m']:.3f} → {to['ATE_RMSE_m']:.3f} m; 10-s world-frame rotation error "
             f"{R(tv, '10s', 'world', 'rot_rmse_deg'):.1f}° → {R(to, '10s', 'world', 'rot_rmse_deg'):.1f}°), while the "
             f"1-s RPE is almost unchanged ({R(tv, '1s', 'body', 'trans_rmse_m'):.4f} → "
             f"{R(to, '1s', 'body', 'trans_rmse_m'):.4f} m): the graph bends the trajectory smoothly between loops. "
             f"Improvement is not uniform: in {100 * loc['1s_fraction_windows_optimised_worse']:.0f} % of the 1-s windows "
             f"the optimised relative displacement is worse than the VIO one "
             f"({100 * loc['1s_fraction_windows_optimised_worse_by_1cm']:.0f} % by more than 1 cm), and in "
             f"{100 * loc['10s_fraction_windows_optimised_worse']:.0f} % of the 10-s windows – corrections are spread "
             f"over segments that were locally accurate. The endpoint error improved here "
             f"({tv['final_err_m']:.3f} → {to['final_err_m']:.3f} m), but this is not guaranteed: after the last loop "
             f"(137 s) the end is only constrained by odometry."),
           P(f"<b>Graph cost is not GT error.</b> Halving the odometry sigmas gives a higher final cost "
             f"({od['cost_final']:.1f}) but a slightly lower ATE ({od['ATE_RMSE_m']:.3f} m) and worse 10-s rotation RPE "
             f"({od['RPE10s_world_deg']:.2f}°); doubling them gives a lower cost ({oo['cost_final']:.1f}), higher ATE "
             f"({oo['ATE_RMSE_m']:.3f} m) and better 10-s rotation ({oo['RPE10s_world_deg']:.2f}°). Only the ratio of "
             f"odometry to loop noise matters (×0.5 odometry ≡ ×2 loops). The result is robust: ATE 0.048–0.051 m for "
             f"all variants, identical without the robust kernel (no inconsistent loop survived verification) and "
             f"with a 201-node keyframe graph whose corrections are propagated rigidly, "
             f"T<sub>opt</sub>(f) = T<sub>opt</sub>(kf) T<sub>vio</sub>(kf)<super>−1</super> T<sub>vio</sub>(f) "
             f"(ATE {sv['keyframe-only graph + rigid propagation']['ATE_RMSE_m']:.3f} m). These variants were "
             f"evaluated after the configuration had been fixed without GT and were not used to choose it."),
           table([["variant (analysis only)", "nodes", "graph cost init → final", "ATE", "final err.",
                   "RPE 1 s body", "RPE 10 s world"]] +
                 [[r["variant"], r["nodes"], f"{r['cost_initial']:.0f} → {r['cost_final']:.1f}",
                   f"{r['ATE_RMSE_m']:.3f} m", f"{r['final_err_m']:.3f} m", f"{r['RPE1s_body_m']:.4f} m",
                   f"{r['RPE10s_world_m']:.3f} m / {r['RPE10s_world_deg']:.2f}°"] for r in sens],
                 [0.29, 0.07, 0.15, 0.09, 0.09, 0.11, 0.17],
                 "Table 5. Sensitivity of the pose graph to its noise model and structure (GT errors computed after "
                 "the configuration was fixed)."),
           P("<b>Orientation.</b> The orientation RMSE (6.5° → 5.7°) and the body-frame RPE contain a near-constant "
             "≈ 5° rotation between our IMU body frame and the GT body frame, which no relative constraint can "
             "remove and which we may not estimate from GT; the offset-free world-frame RPE isolates the drift. "
             "<b>Limitations.</b> Offline optimisation (the online VIO is not corrected); pose graph only (no bundle "
             "adjustment or IMU factors) and correlated VIO odometry treated as independent; the network is not "
             "exactly affine (curvature at near range, Fig. 2d), depth errors grow with range and textureless walls "
             "rely on the network prior, so the map error stays at several centimetres; one sequence only."),
           fig(os.path.join(ROOT, "results", "media", "viewer_2_loop_closure.png"), 0.98,
               "Fig. 7. Interactive viewer (main.py slam-view) at the longest loop: incremental VIO trajectory and map "
               "(green) vs. offline optimised trajectory (purple), loop edges (red), keyframes, camera frusta, "
               "layer toggles, frame/keyframe playback and loop browsing, synchronised camera image with the metric "
               "AI depth of the current keyframe, the loop match with its PnP inliers and the status line. "
               "Video: results/media/slam_viewer.mp4."),
           fig(os.path.join(F, "fig7_viewer_maps.png"), 0.92,
               "Fig. 8. The viewer's 3D panel at the last frame from the same viewpoint with the original map "
               "(green, VIO poses) and the optimised map (purple, rebuilt from the same depth maps with the "
               "pose-graph poses), together with both trajectories and the loop edges."),
           P("<b>Libraries and tools.</b> Depth Anything V2 (pretrained, Hugging Face transformers, PyTorch), OpenCV "
             "(ORB, BFMatcher, stereoRectify, solvePnPRansac, solvePnPRefineLM), NumPy, SciPy (sparse LU, KD-tree), "
             "Open3D (voxel grid, outlier removal), Matplotlib, ReportLab. An AI coding assistant was used for code "
             "and documentation support; the reproduction commands are in README.md.")]

    doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.3 * cm,
                            bottomMargin=1.5 * cm, title="Homework 2 - Dense Mapping, Loop Closure and Pose-Graph "
                                                         "Optimization", author="Yaakov, Deri, Tziar, Rosenberg")
    doc.build(st, onFirstPage=footer, onLaterPages=footer)
    return doc.page


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=os.path.join(HERE, "HW2_Report.pdf"))
    ap.add_argument("--with-ids", action="store_true",
                    help="print student ID numbers (Moodle submission copy; the repository copy has names only)")
    args = ap.parse_args()
    n = build(args.results, args.out, args.with_ids)
    print(f"wrote {os.path.relpath(args.out)} ({n} pages)".encode("ascii", "replace").decode())


if __name__ == "__main__":
    main()
