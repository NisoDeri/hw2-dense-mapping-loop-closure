"""
TrajectoryViewer: interactive 3D viewer + synchronised camera panel (assignment section 3).

The estimation runs LIVE inside the viewer: every tick calls VIOPipeline.step() for the
next frame(s) and only then draws the new pose, so the trajectories grow one estimated
pose per processed frame (nothing is precomputed or shown in advance).

3D view
  * fixed X/Y/Z axes in metres, marked origin with the world axes (x red, y green, z blue),
    reference grid on the floor plane
  * current camera pose as a frustum + local body axes (fusion estimate)
  * IMU-only, Vision-only, Fusion and Ground Truth in different colours, each toggleable
  * orbit (left-drag), zoom (right-drag or mouse wheel)
Controls
  * Play/Pause, Step (one frame), Restart, playback speed slider (frames per tick)
Status line
  * frame / time, X/Y/Z, visual-update status, ORB features, valid matches, PnP inliers
Camera panel
  * current rectified cam0 image with ORB keypoints (green) and PnP inliers (red) and
    their motion from the reference keyframe (yellow lines)

Ground truth is shown only for visual comparison (anchored to the initial pose, see
evaluation.gt_in_world_for_display) and is never passed to the estimator.
"""
from __future__ import annotations

import numpy as np

from .evaluation import TRAJ_COLORS, TRAJ_LABELS
from .pipeline import VIOPipeline

FRUSTUM_SCALE = 0.25


class TrajectoryViewer:
    def __init__(self, ds, cfg, max_frames: int = 0, show_gt: bool = True,
                 limits=((-4, 4), (-4, 4), (-1.5, 3.0))):
        self.ds = ds
        self.cfg = cfg
        self.pipe = VIOPipeline(ds, cfg)
        self.n_frames = len(ds) if max_frames <= 0 else min(max_frames, len(ds))
        self.limits = limits
        self.playing = False
        self.speed = 1
        self.visible = {"imu": True, "vision": True, "fusion": True, "gt": show_gt}
        self.gt = None
        if show_gt:
            try:   # display only
                from .evaluation import gt_in_world_for_display, load_ground_truth
                self.gt = gt_in_world_for_display(load_ground_truth(ds.root), self.pipe.T_W_B0)
            except FileNotFoundError:
                self.visible["gt"] = False
        self._paths = {k: [] for k in ("imu", "vision", "fusion")}

    # ================================================================ figure
    def _build(self, interactive: bool):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, CheckButtons, Slider

        self.plt = plt
        fig = plt.figure(figsize=(16, 9))
        self.fig = fig
        fig.canvas.manager.set_window_title("VIO Homework 1 - live trajectory viewer") \
            if getattr(fig.canvas, "manager", None) else None
        self.ax3 = fig.add_axes([0.01, 0.10, 0.55, 0.84], projection="3d")
        self.axim = fig.add_axes([0.57, 0.40, 0.42, 0.53])
        self.axtxt = fig.add_axes([0.57, 0.12, 0.42, 0.26]); self.axtxt.axis("off")

        ax = self.ax3
        (x0, x1), (y0, y1), (z0, z1) = self.limits
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_zlim(z0, z1)
        ax.set_box_aspect((x1 - x0, y1 - y0, z1 - z0))
        ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.set_zlabel("Z [m]")
        ax.set_title("World frame W (origin = first camera position, z up)")
        # floor grid (1 m) at z = z0
        for g in np.arange(np.ceil(x0), x1 + 1e-6, 1.0):
            ax.plot([g, g], [y0, y1], [z0, z0], color="0.85", lw=0.5)
        for g in np.arange(np.ceil(y0), y1 + 1e-6, 1.0):
            ax.plot([x0, x1], [g, g], [z0, z0], color="0.85", lw=0.5)
        # origin + world axes (1 m)
        ax.scatter([0], [0], [0], color="k", s=30)
        ax.text(0, 0, 0.1, "O", fontsize=9)
        for v, c in zip(np.eye(3), ("r", "g", "b")):
            ax.plot([0, v[0]], [0, v[1]], [0, v[2]], color=c, lw=2)
        self.lines = {}
        style = {"gt": dict(lw=1.2, alpha=0.9), "imu": dict(lw=1.4, alpha=0.9),
                 "vision": dict(lw=3.0, alpha=0.45), "fusion": dict(lw=1.3, alpha=1.0)}
        for k in ("gt", "imu", "vision", "fusion"):     # fusion drawn on top of the wider vision line
            lab = TRAJ_LABELS[k] + (" (display only, anchored at start)" if k == "gt" else "")
            (self.lines[k],) = ax.plot([], [], [], color=TRAJ_COLORS[k], label=lab, **style[k])
        ax.legend(loc="upper left", fontsize=8)
        self.frustum = [ax.plot([], [], [], color="tab:green", lw=1.2)[0] for _ in range(8)]
        self.body_axes = [ax.plot([], [], [], color=c, lw=2)[0] for c in ("r", "g", "b")]

        self.im = self.axim.imshow(np.zeros((480, 752)), cmap="gray", vmin=0, vmax=255)
        self.axim.set_title("cam0 (rectified): ORB keypoints (green), PnP inliers (red),\n"
                            "inlier motion since the reference keyframe (yellow)", fontsize=10)
        self.axim.axis("off")
        self.kp_scatter = self.axim.scatter([], [], s=6, c="lime", linewidths=0)
        self.inl_scatter = self.axim.scatter([], [], s=10, c="red", linewidths=0)
        from matplotlib.collections import LineCollection
        self.flow = LineCollection([], colors="yellow", linewidths=0.7)
        self.axim.add_collection(self.flow)
        self.status = self.axtxt.text(0, 1, "", va="top", family="monospace", fontsize=10)

        if interactive:
            self.btn_play = Button(fig.add_axes([0.03, 0.03, 0.08, 0.05]), "Play")
            self.btn_step = Button(fig.add_axes([0.12, 0.03, 0.08, 0.05]), "Step")
            self.btn_restart = Button(fig.add_axes([0.21, 0.03, 0.08, 0.05]), "Restart")
            self.sld = Slider(fig.add_axes([0.36, 0.045, 0.18, 0.025]), "speed\n(frames/tick)", 1, 10,
                              valinit=1, valstep=1)
            labels = [TRAJ_LABELS[k] for k in ("imu", "vision", "fusion", "gt")]
            self.chk = CheckButtons(fig.add_axes([0.57, 0.01, 0.17, 0.10]), labels,
                                    [self.visible[k] for k in ("imu", "vision", "fusion", "gt")])
            self.btn_play.on_clicked(self._on_play)
            self.btn_step.on_clicked(lambda e: self._advance(1))
            self.btn_restart.on_clicked(self._on_restart)
            self.sld.on_changed(lambda v: setattr(self, "speed", int(v)))
            self.chk.on_clicked(self._on_toggle)
            fig.canvas.mpl_connect("scroll_event", self._on_scroll)
            self.timer = fig.canvas.new_timer(interval=30)
            self.timer.add_callback(self._on_timer)
            self.timer.start()
            fig.text(0.75, 0.03, "orbit: left-drag   zoom: wheel / right-drag", fontsize=9, color="0.4")

    # ============================================================== callbacks
    def _on_play(self, _):
        self.playing = not self.playing
        self.btn_play.label.set_text("Pause" if self.playing else "Play")

    def _on_restart(self, _):
        self.pipe.reset()
        self._paths = {k: [] for k in ("imu", "vision", "fusion")}
        self.playing = False
        self.btn_play.label.set_text("Play")
        self._advance(1)

    def _on_toggle(self, label):
        key = {v: k for k, v in TRAJ_LABELS.items()}[label]
        self.visible[key] = not self.visible[key]
        self._draw()

    def _on_scroll(self, ev):
        f = 0.85 if ev.button == "up" else 1.0 / 0.85
        for get, setl in ((self.ax3.get_xlim3d, self.ax3.set_xlim3d), (self.ax3.get_ylim3d, self.ax3.set_ylim3d),
                          (self.ax3.get_zlim3d, self.ax3.set_zlim3d)):
            a, b = get(); c = 0.5 * (a + b); h = 0.5 * (b - a) * f
            setl(c - h, c + h)
        self.fig.canvas.draw_idle()

    def _on_timer(self):
        if self.playing:
            self._advance(self.speed)
            if self.pipe.k >= self.n_frames:
                self.playing = False
                self.btn_play.label.set_text("Play")

    # ============================================================== core loop
    def _advance(self, n: int):
        for _ in range(n):
            if self.pipe.k >= self.n_frames:
                break
            fs = self.pipe.step()                # <-- live estimation of ONE frame
            for k in self._paths:
                self._paths[k].append(fs.position(k))
        self._draw()

    def _masked(self, P):
        """Hide points outside the fixed axes (IMU-only leaves the room quickly)."""
        (x0, x1), (y0, y1), (z0, z1) = self.ax3.get_xlim3d(), self.ax3.get_ylim3d(), self.ax3.get_zlim3d()
        inside = (P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1) & \
                 (P[:, 2] >= z0) & (P[:, 2] <= z1)
        Q = P.copy(); Q[~inside] = np.nan
        return Q

    def _draw(self):
        if not self.pipe.frames:
            return
        fs = self.pipe.frames[-1]
        for k in ("imu", "vision", "fusion"):
            P = np.array(self._paths[k]).reshape(-1, 3)
            if self.visible[k] and len(P):
                Q = self._masked(P)
                self.lines[k].set_data_3d(Q[:, 0], Q[:, 1], Q[:, 2])
            else:
                self.lines[k].set_data_3d([], [], [])
        if self.gt is not None and self.visible["gt"]:
            t_ns, p = self.gt
            m = t_ns <= fs.timestamp_ns            # GT only up to the current time
            self.lines["gt"].set_data_3d(p[m, 0], p[m, 1], p[m, 2])
        else:
            self.lines["gt"].set_data_3d([], [], [])

        # camera frustum + body axes at the current fusion pose
        T_W_B = fs.pose_fusion
        T_W_C = T_W_B @ self.pipe.T_B_C
        K = self.pipe.ds.rect.K_rect
        w, h = self.pipe.ds.cam0.resolution
        corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
        rays = np.linalg.inv(K) @ np.vstack([corners.T, np.ones(4)])
        pts = (T_W_C[:3, :3] @ (rays * FRUSTUM_SCALE)).T + T_W_C[:3, 3]
        c = T_W_C[:3, 3]
        segs = [(c, pts[i]) for i in range(4)] + [(pts[i], pts[(i + 1) % 4]) for i in range(4)]
        for ln, (a, b) in zip(self.frustum, segs):
            ln.set_data_3d([a[0], b[0]], [a[1], b[1]], [a[2], b[2]])
        for i, ln in enumerate(self.body_axes):
            e = T_W_B[:3, i] * 0.3
            o = T_W_B[:3, 3]
            ln.set_data_3d([o[0], o[0] + e[0]], [o[1], o[1] + e[1]], [o[2], o[2] + e[2]])

        # camera panel
        r = self.pipe.last_vo
        self.im.set_data(self.pipe.last_left)
        kp = np.array([k.pt for k in r.keypoints]).reshape(-1, 2) if r and r.keypoints else np.zeros((0, 2))
        self.kp_scatter.set_offsets(kp)
        inl = r.inlier_pixels if r is not None else np.zeros((0, 2))
        self.inl_scatter.set_offsets(inl.reshape(-1, 2))
        if r is not None and len(r.inlier_prev_pixels) == len(inl):
            self.flow.set_segments([np.array([a, b]) for a, b in zip(r.inlier_prev_pixels, inl)])
        else:
            self.flow.set_segments([])

        pf, pv, pi = fs.position("fusion"), fs.position("vision"), fs.position("imu")
        sp = fs.extra.get("sigma_p", [np.nan] * 3)
        self.status.set_text(
            f"frame {fs.frame_id:4d} / {self.n_frames - 1}     t = {fs.t:7.2f} s\n"
            f"tracking: {fs.tracking_status.value:4s}     visual update: {'YES' if fs.visual_update else 'no '}\n"
            f"ORB features {fs.num_orb_features:4d}   valid matches {fs.num_matches:4d}   "
            f"PnP inliers {fs.num_pnp_inliers:4d}\n\n"
            f"Fusion  X {pf[0]:7.3f}  Y {pf[1]:7.3f}  Z {pf[2]:7.3f} m\n"
            f"Vision  X {pv[0]:7.3f}  Y {pv[1]:7.3f}  Z {pv[2]:7.3f} m\n"
            f"IMU     X {pi[0]:7.1f}  Y {pi[1]:7.1f}  Z {pi[2]:7.1f} m\n"
            f"EKF 1-sigma position  {sp[0]:.3f} {sp[1]:.3f} {sp[2]:.3f} m")
        self.fig.canvas.draw_idle()

    # ================================================================== modes
    def show(self):
        self._build(interactive=True)
        self._advance(1)                         # show the first frame, wait for Play
        self.plt.show()

    def record(self, path: str, every: int = 2, fps: int = 20):
        """Headless rendering of the same viewer into a video (for the submission)."""
        import os
        import matplotlib
        matplotlib.use("Agg")
        import cv2
        self._build(interactive=False)
        self.ax3.view_init(elev=35, azim=-60)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        writer = None
        while self.pipe.k < self.n_frames:
            self._advance(every)
            self.fig.canvas.draw()
            img = np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3]
            if writer is None:
                h, w = img.shape[:2]
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            if self.pipe.k % 200 < every:
                print(f"  rendered frame {self.pipe.k}/{self.n_frames}", flush=True)
        writer.release()
        snap = os.path.splitext(path)[0] + "_last_frame.png"
        self.fig.savefig(snap, dpi=100)
        print(f"video saved to {path}; last frame to {snap}")
