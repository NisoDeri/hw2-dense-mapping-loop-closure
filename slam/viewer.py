"""
SlamViewer: interactive 3D viewer of the Homework 2 results (assignment section 3).
Extends the HW1 TrajectoryViewer (same layout, controls and colours).

3D view (world frame W of HW1, metres, z up; orbit = left-drag, zoom = wheel/right-drag)
  * VIO trajectory (HW1 Fusion EKF, green) - drawn INCREMENTALLY up to the current frame,
    exactly as it was estimated online
  * pose-graph optimised trajectory (purple) - OFFLINE result (computed after the whole
    run), drawn complete and faint, with the part up to the current frame highlighted
  * original dense map (green tint) - grows keyframe by keyframe with the VIO poses
  * optimised dense map (purple tint) - offline, rebuilt with the optimised poses
  * loop edges (red) - appear when the later keyframe of the loop is reached
  * keyframes, current camera pose (frustum + body axes) for VIO and optimised pose
  * ground truth (black, display only, anchored at the start pose as in HW1)
  every layer has a visibility toggle.
Controls: Play/Pause, Step, Restart, Frame/Keyframe playback mode, speed slider,
          Prev/Next loop (jumps to the loop and shows its match).
Panels:   synchronised rectified cam0 image + calibrated AI depth of the current keyframe;
          loop match of the latest loop (inliers green, rejected matches red);
          status line (frame, time, keyframe, poses, correction, tracking, depth calibration,
          loop statistics).
"""
from __future__ import annotations

import csv
import os

import numpy as np

from vio.frame_state import load_frame_history_csv

from .dense_mapper import DenseMapper
from .keyframes import KeyframeManager
from .loop_closure import LoopClosureDetector
from .pipeline import load_poses_csv
from .se3 import pose_distance

COLORS = {"vio": "tab:green", "opt": "tab:purple", "gt": "black", "loop": "tab:red", "kf": "tab:orange"}
LABELS = {"vio": "VIO trajectory (incremental, HW1 EKF)", "opt": "Optimised trajectory (offline)",
          "gt": "Ground Truth (display only)", "map_orig": "Original map (VIO poses, incremental)",
          "map_opt": "Optimised map (offline)", "loops": "Loop edges", "kfs": "Keyframes"}
BASE = {"map_orig": np.array([0.17, 0.63, 0.17]), "map_opt": np.array([0.58, 0.40, 0.74])}
FRUSTUM = 0.4


class SlamViewer:
    def __init__(self, ds, cfg, results="results", cache="cache", show_gt=True, pts_per_kf=200,
                 opt_map_points=30000, limits=((-4.5, 4.5), (-4.5, 4.5), (-1.0, 3.5))):
        self.ds, self.cfg, self.res, self.cache = ds, cfg, results, cache
        self.limits = limits
        self.T_BC = ds.rect.T_B_C0rect
        self.K = ds.rect.K_rect
        # ---- results
        self.t_ns, self.t_s, self.X_vio = load_poses_csv(os.path.join(results, "graph", "trajectory_vio.csv"))
        _, _, self.X_opt = load_poses_csv(os.path.join(results, "graph", "trajectory_optimized.csv"))
        self.N = len(self.X_vio)
        self.frames = load_frame_history_csv(os.path.join(results, "vio", "frame_history.csv"))
        self.kfs = KeyframeManager.load_csv(os.path.join(results, "keyframes", "keyframes.csv"))
        self.kf_frames = np.array([k.frame_id for k in self.kfs])
        self.loops = LoopClosureDetector.load_constraints(os.path.join(results, "loops", "loop_constraints.csv"))
        self.loops.sort(key=lambda l: l["frame_j"])
        mfile = os.path.join(results, "loops", "loop_matches.npz")
        self.matches = dict(np.load(mfile)) if os.path.isfile(mfile) else {}
        self.calib = {}
        cpath = os.path.join(results, "depth", "calibration.csv")
        if os.path.isfile(cpath):
            with open(cpath) as f:
                for r in csv.DictReader(f):
                    self.calib[int(r["kf_id"])] = r
        dp, dr = pose_distance(self.X_vio, self.X_opt)
        self.corr_m, self.corr_deg = dp, dr
        # ---- maps: per-keyframe clouds (incremental original map) + optimised map
        rng = np.random.default_rng(0)
        self.kf_pts = {}
        mapper = DenseMapper(self.T_BC)
        try:
            clouds = DenseMapper.load_clouds(os.path.join(cache, "kf_clouds.npz"))
            for c in clouds:
                sel = rng.choice(len(c.points_c), min(pts_per_kf, len(c.points_c)), replace=False)
                c.points_c, c.intensity = c.points_c[sel], c.intensity[sel]
                P = mapper.world_cloud(c, self.kfs[c.kf_id].T_WB)
                self.kf_pts[c.kf_id] = (P, c.intensity)
        except FileNotFoundError:
            pass
        self.static_orig = None
        if not self.kf_pts:                       # no cache: use the saved original map
            self.static_orig = self._ply(os.path.join(results, "maps", "map_original.ply"), 25000, rng)
        self.map_opt = self._ply(os.path.join(results, "maps", "map_optimized.ply"), opt_map_points, rng)
        # ---- ground truth for display only (anchored at the first pose, as in HW1)
        self.gt = None
        if show_gt:
            try:
                from vio.evaluation import load_ground_truth
                gt = load_ground_truth(ds.root)
                A = self.X_vio[0] @ np.linalg.inv(gt.pose(0))
                self.gt = (gt.t_ns, (A[:3, :3] @ gt.p.T).T + A[:3, 3])
            except FileNotFoundError:
                pass
        self.visible = {"vio": True, "opt": True, "gt": False, "map_orig": True, "map_opt": False,
                        "loops": True, "kfs": False}
        self.k = 0
        self.mode = "frame"
        self.speed = 5
        self.playing = False
        self._last_kf_drawn = None
        self.loop_cursor = -1

    @staticmethod
    def _ply(path, n, rng):
        from .ply_io import read_ply
        if not os.path.isfile(path):
            return None
        P, C = read_ply(path)
        g = C[:, 0] if C is not None else np.full(len(P), 150, np.uint8)
        sel = rng.choice(len(P), min(n, len(P)), replace=False)
        return P[sel], g[sel]

    # ================================================================ helpers
    def current_kf(self, k=None):
        k = self.k if k is None else k
        i = int(np.searchsorted(self.kf_frames, k, side="right")) - 1
        return max(i, 0)

    def loops_until(self, k):
        return [l for l in self.loops if l["frame_j"] <= k]

    # ================================================================ figure
    def _build(self, interactive: bool):
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
        from matplotlib.widgets import Button, CheckButtons, Slider
        self.plt = plt
        fig = plt.figure(figsize=(17, 9.5))
        self.fig = fig
        if getattr(fig.canvas, "manager", None):
            fig.canvas.manager.set_window_title("Homework 2 - dense mapping, loop closure, pose graph")
        self.ax3 = fig.add_axes([0.0, 0.12, 0.56, 0.86], projection="3d")
        self.axcam = fig.add_axes([0.565, 0.64, 0.215, 0.32])
        self.axdep = fig.add_axes([0.785, 0.64, 0.205, 0.32])
        self.axloop = fig.add_axes([0.565, 0.33, 0.425, 0.28])
        self.axtxt = fig.add_axes([0.565, 0.115, 0.425, 0.20]); self.axtxt.axis("off")
        ax = self.ax3
        (x0, x1), (y0, y1), (z0, z1) = self.limits
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_zlim(z0, z1)
        ax.set_box_aspect((x1 - x0, y1 - y0, z1 - z0))
        ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.set_zlabel("Z [m]")
        ax.set_title("World frame W of HW1 (origin = first camera position, z up)", fontsize=10)
        ax.scatter([0], [0], [0], color="k", s=25)
        for v, c in zip(np.eye(3), ("r", "g", "b")):
            ax.plot([0, v[0]], [0, v[1]], [0, v[2]], color=c, lw=2)
        self.ln = {}
        (self.ln["opt_full"],) = ax.plot(*self.X_opt[:, :3, 3].T, color=COLORS["opt"], lw=0.8, alpha=0.25)
        (self.ln["opt"],) = ax.plot([], [], [], color=COLORS["opt"], lw=1.6, label=LABELS["opt"])
        (self.ln["vio"],) = ax.plot([], [], [], color=COLORS["vio"], lw=1.4, label=LABELS["vio"])
        (self.ln["gt"],) = ax.plot([], [], [], color=COLORS["gt"], lw=1.0, label=LABELS["gt"] + ", anchored at start")
        self.sc_orig = None
        self.sc_opt = None
        self.sc_kf = ax.scatter([], [], [], color=COLORS["kf"], s=10, depthshade=False)
        self.loop_lines = [ax.plot([], [], [], color=COLORS["loop"], lw=0.9)[0]]
        ax.plot([], [], color=COLORS["loop"], lw=1, label=LABELS["loops"])
        ax.scatter([], [], [], color=BASE["map_orig"], s=8, label=LABELS["map_orig"])
        ax.scatter([], [], [], color=BASE["map_opt"], s=8, label=LABELS["map_opt"])
        ax.legend(loc="upper left", fontsize=8)
        self.fr = {n: [ax.plot([], [], [], color=COLORS[n], lw=1.2)[0] for _ in range(8)] for n in ("vio", "opt")}
        self.body_axes = [ax.plot([], [], [], color=c, lw=2)[0] for c in ("r", "g", "b")]
        # camera + depth panels
        w, h = self.ds.cam0.resolution
        self.im = self.axcam.imshow(np.zeros((h, w)), cmap="gray", vmin=0, vmax=255)
        self.axcam.set_title("cam0 (rectified), current frame", fontsize=9); self.axcam.axis("off")
        self.kp_sc = self.axcam.scatter([], [], s=4, c="lime", linewidths=0)
        self.dep = self.axdep.imshow(np.zeros((h, w)), cmap="turbo", vmin=0.3, vmax=6.0)
        self.axdep.set_title("AI depth of current keyframe [m] (metric)", fontsize=9); self.axdep.axis("off")
        fig.colorbar(self.dep, ax=self.axdep, fraction=0.035, pad=0.01)
        self.limg = self.axloop.imshow(np.zeros((h, 2 * w)), cmap="gray", vmin=0, vmax=255)
        self.axloop.axis("off")
        self.l_in = LineCollection([], colors="lime", linewidths=0.6)
        self.l_out = LineCollection([], colors="red", linewidths=0.4, alpha=0.6)
        self.axloop.add_collection(self.l_out); self.axloop.add_collection(self.l_in)
        self.status = self.axtxt.text(0, 1, "", va="top", family="monospace", fontsize=9)
        if interactive:
            self.btn_play = Button(fig.add_axes([0.01, 0.03, 0.06, 0.045]), "Play")
            self.btn_step = Button(fig.add_axes([0.075, 0.03, 0.06, 0.045]), "Step")
            self.btn_restart = Button(fig.add_axes([0.14, 0.03, 0.06, 0.045]), "Restart")
            self.btn_mode = Button(fig.add_axes([0.205, 0.03, 0.08, 0.045]), "Mode: frame")
            self.btn_prev = Button(fig.add_axes([0.29, 0.03, 0.06, 0.045]), "< loop")
            self.btn_next = Button(fig.add_axes([0.355, 0.03, 0.06, 0.045]), "loop >")
            self.sld = Slider(fig.add_axes([0.46, 0.04, 0.09, 0.025]), "speed", 1, 20, valinit=self.speed, valstep=1)
            keys = list(LABELS)
            self.chk_keys = keys
            self.chk = CheckButtons(fig.add_axes([0.565, 0.005, 0.20, 0.105]), [LABELS[k] for k in keys],
                                    [self.visible[k] for k in keys])
            for lbl in self.chk.labels:
                lbl.set_fontsize(7.5)
            self.btn_play.on_clicked(self._on_play)
            self.btn_step.on_clicked(lambda e: self._advance(1))
            self.btn_restart.on_clicked(self._on_restart)
            self.btn_mode.on_clicked(self._on_mode)
            self.btn_prev.on_clicked(lambda e: self._jump_loop(-1))
            self.btn_next.on_clicked(lambda e: self._jump_loop(+1))
            self.sld.on_changed(lambda v: setattr(self, "speed", int(v)))
            self.chk.on_clicked(self._on_toggle)
            fig.canvas.mpl_connect("scroll_event", self._on_scroll)
            self.timer = fig.canvas.new_timer(interval=40)
            self.timer.add_callback(self._on_timer)
            self.timer.start()
            fig.text(0.78, 0.02, "orbit: left-drag   zoom: wheel / right-drag\nspeed = frames (or keyframes) per tick",
                     fontsize=8, color="0.4")

    # ============================================================== callbacks
    def _on_play(self, _):
        self.playing = not self.playing
        self.btn_play.label.set_text("Pause" if self.playing else "Play")

    def _on_restart(self, _):
        self.k, self.playing, self._last_kf_drawn, self.loop_cursor = 0, False, None, -1
        self.btn_play.label.set_text("Play")
        self._draw()

    def _on_mode(self, _):
        self.mode = "keyframe" if self.mode == "frame" else "frame"
        self.btn_mode.label.set_text(f"Mode: {self.mode}")

    def _on_toggle(self, label):
        key = {v: k for k, v in LABELS.items()}[label]
        self.visible[key] = not self.visible[key]
        self._last_kf_drawn = None
        self._draw()

    def _on_scroll(self, ev):
        f = 0.85 if ev.button == "up" else 1 / 0.85
        for get, setl in ((self.ax3.get_xlim3d, self.ax3.set_xlim3d), (self.ax3.get_ylim3d, self.ax3.set_ylim3d),
                          (self.ax3.get_zlim3d, self.ax3.set_zlim3d)):
            a, b = get(); c = 0.5 * (a + b); h = 0.5 * (b - a) * f
            setl(c - h, c + h)
        self.fig.canvas.draw_idle()

    def _on_timer(self):
        if self.playing:
            self._advance(self.speed)
            if self.k >= self.N - 1:
                self.playing = False
                self.btn_play.label.set_text("Play")

    def _jump_loop(self, step):
        if not self.loops:
            return
        self.loop_cursor = int(np.clip(self.loop_cursor + step, 0, len(self.loops) - 1))
        self.k = self.loops[self.loop_cursor]["frame_j"]
        self._draw(loop=self.loops[self.loop_cursor])

    def set_frame(self, k):
        self.k = int(np.clip(k, 0, self.N - 1))
        self._draw()

    def _advance(self, n):
        if self.mode == "keyframe":
            i = self.current_kf()
            j = min(i + n, len(self.kfs) - 1)
            self.k = int(self.kf_frames[j]) if j > i else self.N - 1
        else:
            self.k = min(self.k + n, self.N - 1)
        self._draw()

    # ================================================================ drawing
    def _scatter(self, old, P, inten, base):
        if old is not None:
            old.remove()
        if P is None or len(P) == 0:
            return None
        g = (0.35 + 0.65 * inten.astype(float) / 255.0)[:, None]
        return self.ax3.scatter(P[:, 0], P[:, 1], P[:, 2], s=0.7, c=np.clip(g * base, 0, 1), depthshade=False,
                                linewidths=0)

    def _frustum(self, lines, T_WB):
        T_WC = T_WB @ self.T_BC
        w, h = self.ds.cam0.resolution
        rays = np.linalg.inv(self.K) @ np.array([[0, w, w, 0], [0, 0, h, h], [1, 1, 1, 1]], float)
        pts = (T_WC[:3, :3] @ (rays * FRUSTUM)).T + T_WC[:3, 3]
        c = T_WC[:3, 3]
        segs = [(c, pts[i]) for i in range(4)] + [(pts[i], pts[(i + 1) % 4]) for i in range(4)]
        for ln, (a, b) in zip(lines, segs):
            ln.set_data_3d([a[0], b[0]], [a[1], b[1]], [a[2], b[2]])

    def _loop_panel(self, lp):
        w = self.ds.cam0.resolution[0]
        if lp is None:
            self.limg.set_data(np.zeros_like(self.limg.get_array()))
            self.l_in.set_segments([]); self.l_out.set_segments([])
            self.axloop.set_title("loop match: no loop closed yet", fontsize=9)
            return
        Ii = self.ds.load_image(lp["frame_i"])
        Ij = self.ds.load_image(lp["frame_j"])
        self.limg.set_data(np.hstack([Ii, Ij]))
        m = self.matches.get(f"{lp['kf_i']}_{lp['kf_j']}")
        if m is not None:
            pi, pj, inl = m[:, :2], m[:, 2:4] + [w, 0], m[:, 4] > 0.5
            self.l_in.set_segments([np.array([a, b]) for a, b in zip(pi[inl], pj[inl])])
            self.l_out.set_segments([np.array([a, b]) for a, b in zip(pi[~inl], pj[~inl])])
        self.axloop.set_title(f"loop {lp['loop_id']}: keyframe {lp['kf_i']} (t={lp['t_i']:.1f} s, stereo 3D) -> "
                              f"keyframe {lp['kf_j']} (t={lp['t_j']:.1f} s, 2D): {lp['n_inliers']}/{lp['n_matches']} "
                              f"PnP inliers (green), RMSE {lp['rmse_px']:.2f} px", fontsize=9)

    def _draw(self, loop=None):
        k = self.k
        ikf = self.current_kf()
        kf = self.kfs[ikf]
        # trajectories
        P = self.X_vio[:k + 1, :3, 3]
        self.ln["vio"].set_data_3d(*P.T) if self.visible["vio"] else self.ln["vio"].set_data_3d([], [], [])
        Q = self.X_opt[:k + 1, :3, 3]
        if self.visible["opt"]:
            self.ln["opt"].set_data_3d(*Q.T)
            self.ln["opt_full"].set_visible(True)
        else:
            self.ln["opt"].set_data_3d([], [], []); self.ln["opt_full"].set_visible(False)
        if self.gt is not None and self.visible["gt"]:
            m = self.gt[0] <= self.t_ns[k]
            self.ln["gt"].set_data_3d(*self.gt[1][m].T)
        else:
            self.ln["gt"].set_data_3d([], [], [])
        # maps (redrawn only when the keyframe or a toggle changes)
        if self._last_kf_drawn != ikf:
            if self.visible["map_orig"]:
                if self.kf_pts:
                    ids = [i for i in range(ikf + 1) if i in self.kf_pts]
                    Pm = np.vstack([self.kf_pts[i][0] for i in ids]) if ids else None
                    Im = np.concatenate([self.kf_pts[i][1] for i in ids]) if ids else None
                else:
                    Pm, Im = self.static_orig if self.static_orig else (None, None)
                self.sc_orig = self._scatter(self.sc_orig, Pm, Im, BASE["map_orig"])
            else:
                self.sc_orig = self._scatter(self.sc_orig, None, None, None)
            if self.visible["map_opt"] and self.map_opt is not None:
                if self.sc_opt is None:
                    self.sc_opt = self._scatter(None, *self.map_opt, BASE["map_opt"])
            elif self.sc_opt is not None:
                self.sc_opt = self._scatter(self.sc_opt, None, None, None)
            kp = np.array([self.X_opt[f][:3, 3] for f in self.kf_frames[:ikf + 1]])
            e = np.zeros(0)
            self.sc_kf._offsets3d = tuple(kp.T) if self.visible["kfs"] else (e, e, e)
            self._last_kf_drawn = ikf
            # depth panel of the current keyframe
            rpath = os.path.join(self.cache, "depth", f"r_{kf.kf_id:04d}.npy")
            c = self.calib.get(kf.kf_id)
            if os.path.isfile(rpath) and c is not None and c["ok"] == "True":
                r = np.load(rpath).astype(np.float32)
                d = float(c["a"]) * r + float(c["b"])
                D = np.where(d > 1e-3, self.ds.rect.K_rect[0, 0] * self.ds.rect.baseline / np.maximum(d, 1e-3), np.nan)
                self.dep.set_data(np.where((D > 0.3) & (D < 6.0), D, np.nan))
            else:                                  # keyframe without a valid calibration
                self.dep.set_data(np.full(self.dep.get_array().shape, np.nan))
        # loops closed so far
        done = self.loops_until(k)
        segs = []
        if self.visible["loops"]:
            for l in done:
                a, b = self.X_opt[l["frame_i"], :3, 3], self.X_opt[l["frame_j"], :3, 3]
                segs.append((a, b))
        while len(self.loop_lines) < len(segs):
            self.loop_lines.append(self.ax3.plot([], [], [], color=COLORS["loop"], lw=0.9)[0])
        for i, ln in enumerate(self.loop_lines):
            if i < len(segs):
                a, b = segs[i]
                ln.set_data_3d([a[0], b[0]], [a[1], b[1]], [a[2], b[2]])
            else:
                ln.set_data_3d([], [], [])
        # current poses
        for n, X in (("vio", self.X_vio), ("opt", self.X_opt)):
            if self.visible[n]:
                self._frustum(self.fr[n], X[k])
            else:
                for ln in self.fr[n]:
                    ln.set_data_3d([], [], [])
        T = self.X_opt[k] if self.visible["opt"] else self.X_vio[k]
        for i, ln in enumerate(self.body_axes):
            e, o = T[:3, i] * 0.3, T[:3, 3]
            ln.set_data_3d([o[0], o[0] + e[0]], [o[1], o[1] + e[1]], [o[2], o[2] + e[2]])
        # camera panel
        img = self.ds.load_image(k)
        self.im.set_data(img)
        is_kf = k == kf.frame_id
        self.axcam.set_title(f"cam0 (rectified), frame {k}" + ("  [KEYFRAME]" if is_kf else ""), fontsize=9)
        # loop panel: requested loop, else the latest loop closed so far
        lp = loop if loop is not None else (done[-1] if done else None)
        self._loop_panel(lp)
        # status
        fs = self.frames[k]
        pv, po = self.X_vio[k, :3, 3], self.X_opt[k, :3, 3]
        c = self.calib.get(kf.kf_id, {})
        cal = (f"a={float(c['a']):.1f} b={float(c['b']):.2f} rmse={float(c['rmse_px']):.2f}px "
               f"cv={100 * float(c['cv_rel_err']):.1f}%") if c and c.get("ok") == "True" else "not calibrated"
        self.status.set_text(
            f"frame {k:4d}/{self.N - 1}   t = {self.t_s[k]:7.2f} s   keyframe {kf.kf_id}/{len(self.kfs) - 1} "
            f"(frame {kf.frame_id})   mode: {self.mode}\n"
            f"tracking {fs.tracking_status.value:4s}  ORB {fs.num_orb_features:4d}  matches {fs.num_matches:4d}  "
            f"PnP inliers {fs.num_pnp_inliers:4d}\n"
            f"VIO  (incremental) X {pv[0]:6.3f} Y {pv[1]:6.3f} Z {pv[2]:6.3f} m\n"
            f"Optimised (offline) X {po[0]:6.3f} Y {po[1]:6.3f} Z {po[2]:6.3f} m\n"
            f"pose-graph correction here: {100 * self.corr_m[k]:5.1f} cm  {self.corr_deg[k]:4.2f} deg\n"
            f"AI depth calibration (kf {kf.kf_id}): {cal}\n"
            f"loops closed so far: {len(done)}/{len(self.loops)}"
            + (f"   latest: kf {lp['kf_i']} <-> kf {lp['kf_j']}, {lp['n_inliers']} inliers" if lp else ""))
        self.fig.canvas.draw_idle()

    # ================================================================== modes
    def show(self):
        self._build(interactive=True)
        self._draw()
        self.plt.show()

    def screenshot(self, path, k, visible=None, elev=30, azim=-60, loop=None):
        import matplotlib
        matplotlib.use("Agg")
        if not hasattr(self, "fig"):
            self._build(interactive=True)
        if visible:
            self.visible.update(visible)
            for i, key in enumerate(self.chk_keys):
                if self.chk.get_status()[i] != self.visible[key]:
                    self.chk.eventson = False
                    self.chk.set_active(i)
                    self.chk.eventson = True
            self._last_kf_drawn = None
        self.ax3.view_init(elev=elev, azim=azim)
        self.k = k
        self._draw(loop=loop)
        self.fig.savefig(path, dpi=100)

    def record(self, path, every=6, fps=12):
        """Headless video: playback of the whole sequence, then the optimised map."""
        import cv2
        import matplotlib
        matplotlib.use("Agg")
        self._build(interactive=False)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        writer = None

        def grab():
            nonlocal writer
            self.fig.canvas.draw()
            img = np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3]
            if writer is None:
                h, w = img.shape[:2]
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

        azim = -60.0
        for k in list(range(0, self.N, every)) + [self.N - 1]:
            self.ax3.view_init(elev=32, azim=azim)
            azim += 0.25
            self.k = k
            self._draw()
            grab()
            if k % 300 < every:
                print(f"  rendered frame {k}/{self.N}", flush=True)
        # final: original vs optimised map, orbiting
        for phase in ({"map_orig": True, "map_opt": False}, {"map_orig": False, "map_opt": True}):
            self.visible.update(phase)
            self._last_kf_drawn = None
            for _ in range(36):
                self.ax3.view_init(elev=32, azim=azim)
                azim += 2.0
                self._draw()
                grab()
        writer.release()
        print(f"video saved to {path}")
