"""Zero-dependency real-time interactive 3D viewer driven by the native NVRTC ``GpuPbrCamera``.

``FlexGraphViewer`` needs only ``tkinter`` + ``PIL`` (no OpenGL / GLFW / MuJoCo): every frame is path-traced on the
GPU into a ``[1, H, W, 3]`` tensor and blitted to a Tk canvas.  ``headless=True`` runs the exact same pipeline
(camera, picking, perturbation, stepping) with no window for servers / CI, and ``record_mp4`` encodes frames with
``imageio``.

Controls: left-drag orbit, right-drag pan, scroll zoom, ``Space`` pause / resume, ``R`` reset, ``S`` single step,
``Shift`` + left-drag grabs the clicked robot body with a 3D spring (force applied directly to the body's solver
state), ``Esc`` / ``Q`` quit.  Every handler is a plain method (``on_press`` / ``on_drag`` / ``on_release`` /
``on_scroll`` / ``on_key``) so scripted tests drive the identical code path.
"""
from __future__ import annotations

import math
import time
from typing import Any, Sequence

import numpy as np
import torch

from flexgraph.render.pbr_camera_gpu import (
    GpuPbrCamera,
    LinkVisualSpec,
    PbrCameraCfg,
    build_robot_visuals_from_graph,
    look_at_pose,
)

__all__ = ['FlexGraphViewer']

_JOINT_FREE = 0


def _quat_rot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    u = q[:3]
    t = 2.0 * np.cross(u, v)
    return v + q[3] * t + np.cross(u, t)


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q / max(float(np.linalg.norm(q)), 1e-12)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


class FlexGraphViewer:
    """Interactive (or headless) orbit / pan / zoom viewer with Shift+drag 3D spring perturbation."""

    def __init__(
        self,
        graph: Any = None,
        solver: Any = None,
        *,
        world: Any = None,
        mesh: Any = None,
        visuals: Sequence[LinkVisualSpec] | None = None,
        cfg: PbrCameraCfg | None = None,
        env_index: int = 0,
        width: int = 960,
        height: int = 540,
        headless: bool = False,
        steps_per_frame: int = 4,
        target: Sequence[float] | None = None,
        distance: float | None = None,
        yaw_deg: float = 35.0,
        pitch_deg: float = 22.0,
        spring_hz: float = 1.2,
        spring_damping_ratio: float = 0.7,
        max_force_per_kg: float = 40.0,
        title: str = 'FlexGraph',
        backend: str = 'cuda',
    ) -> None:
        if solver is None and graph is None:
            raise ValueError('FlexGraphViewer needs a solver and/or a graph')
        self.solver = solver
        self.graph = graph if graph is not None else getattr(solver, 'graph', None)
        self.world = world if world is not None else getattr(solver, 'world', None)
        self.mesh = mesh
        self.env_index = int(env_index)
        self.headless = bool(headless)
        self.steps_per_frame = max(int(steps_per_frame), 1)
        self.title = title
        self.device = torch.device('cuda')

        tree = getattr(solver, 'tree', None)
        if visuals is None:
            if self.graph is None:
                raise ValueError('visuals or a RigidFlexGraph is required')
            visuals = build_robot_visuals_from_graph(self.graph, tree=tree)
        self.visuals = list(visuals)
        self.cfg = cfg if cfg is not None else PbrCameraCfg.quality(int(width), int(height))
        self.cfg.width, self.cfg.height = int(width), int(height)
        self.backend = str(backend).lower()
        use_gl = False
        if self.backend in ('gl', 'auto'):
            from flexgraph.render.gl_pbr_camera import GlPbrCamera, is_gl_pbr_available
            if is_gl_pbr_available():
                use_gl = True
            elif self.backend == 'gl':
                raise RuntimeError('OpenGL 4.3+ Core backend requested but unavailable')
        if use_gl:
            self.camera = GlPbrCamera(self.cfg, self.visuals, world=self.world, mesh=self.mesh, batch=1, device=self.device)
        else:
            self.camera = GpuPbrCamera(self.cfg, self.visuals, world=self.world, mesh=self.mesh, batch=1, device=self.device)
        self.width, self.height = int(width), int(height)

        self._static_x: torch.Tensor | None = None
        if solver is None:
            rows = [list(b.rest_pose_7d) for b in self.graph.bodies]
            for bm in getattr(self.graph, 'beams', ()):
                n_int = (int(bm.n_elem) - 1) if bm.body_b >= 0 else int(bm.n_elem)
                for j in range(1, n_int + 1):
                    rows.append(list(bm.node_poses_7d[j]))
            self._static_x = torch.tensor([rows], device=self.device, dtype=torch.float32)

        # orbit camera state
        pos = self._body_positions()
        self.target = np.asarray(target if target is not None else pos.mean(axis=0), dtype=np.float64)
        extent = float(np.linalg.norm(pos.max(axis=0) - pos.min(axis=0))) if pos.shape[0] > 1 else 0.5
        self.distance = float(distance) if distance is not None else max(1.6 * extent, 0.6)
        self.yaw = math.radians(yaw_deg)
        self.pitch = math.radians(pitch_deg)

        # sim / interaction state
        self.paused = False
        self.frame_index = 0
        self._drag_mode: str | None = None
        self._last_xy = (0, 0)
        self.perturb_active = False
        self.perturb_body: int = -1
        self.perturb_local = np.zeros(3)
        self.perturb_depth = 1.0
        self.perturb_target = np.zeros(3)
        self.last_force = np.zeros(3)
        self.last_perturb_point = np.zeros(3)
        self._prev_point: np.ndarray | None = None
        self.spring_hz = float(spring_hz)
        self.spring_zeta = float(spring_damping_ratio)
        self.max_force_per_kg = float(max_force_per_kg)
        self._total_mass = self._compute_total_mass()
        self._fps = 0.0
        self._root: Any = None
        self._photo: Any = None

    # ------------------------------------------------------------------
    # State access
    # ------------------------------------------------------------------
    def body_x(self) -> torch.Tensor:
        """Pose rows ``[1, D, 7]`` of the viewed environment (zero-copy slice of the solver state)."""
        if self.solver is not None:
            return self.solver.x[self.env_index:self.env_index + 1]
        assert self._static_x is not None
        return self._static_x

    def set_static_poses(self, body_x: torch.Tensor) -> None:
        """Replace the displayed pose rows when running without a solver."""
        self._static_x = body_x.reshape(1, -1, 7).to(self.device, torch.float32)

    def _body_positions(self) -> np.ndarray:
        return self.body_x()[0, :, :3].detach().float().cpu().numpy().astype(np.float64)

    def _compute_total_mass(self) -> float:
        tree = getattr(self.solver, 'tree', None)
        if tree is not None:
            return float(sum(tree.mass))
        if self.graph is not None:
            return float(sum(b.mass_kg for b in self.graph.bodies))
        return 1.0

    # ------------------------------------------------------------------
    # Camera
    # ------------------------------------------------------------------
    def camera_eye(self) -> np.ndarray:
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        off = np.array([cp * math.cos(self.yaw), cp * math.sin(self.yaw), sp]) * self.distance
        return self.target + off

    def _camera_axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        f = self.target - self.camera_eye()
        f = f / max(float(np.linalg.norm(f)), 1e-12)
        left = np.cross(np.array([0.0, 0.0, 1.0]), f)
        left = left / max(float(np.linalg.norm(left)), 1e-12)
        up = np.cross(f, left)
        return f, left, up

    def camera_pose(self) -> torch.Tensor:
        return look_at_pose(self.camera_eye(), self.target, device=self.device)

    def orbit(self, dx_px: float, dy_px: float) -> None:
        self.yaw -= 0.006 * dx_px
        self.pitch = float(np.clip(self.pitch + 0.006 * dy_px, math.radians(-85.0), math.radians(88.0)))

    def pan(self, dx_px: float, dy_px: float) -> None:
        scale = 2.0 * self.distance * math.tan(0.5 * math.radians(self.cfg.fov_y_deg)) / max(self.height, 1)
        _, left, up = self._camera_axes()
        self.target = self.target + left * (dx_px * scale) + up * (dy_px * scale)

    def zoom(self, steps: float) -> None:
        self.distance = float(np.clip(self.distance * (0.9 ** steps), 0.05, 200.0))

    def pixel_ray(self, px: float, py: float) -> tuple[np.ndarray, np.ndarray]:
        """World ray (origin, unit direction) through pixel ``(px, py)`` (robotics convention)."""
        fy = 0.5 * self.height / math.tan(0.5 * math.radians(self.cfg.fov_y_deg))
        xn, yn = (px - 0.5 * self.width) / fy, (py - 0.5 * self.height) / fy
        f, left, up = self._camera_axes()
        d = f - left * xn - up * yn
        return self.camera_eye(), d / float(np.linalg.norm(d))

    def project(self, point_w: np.ndarray) -> tuple[float, float] | None:
        """Pixel coordinates of a world point (``None`` when behind the camera)."""
        fy = 0.5 * self.height / math.tan(0.5 * math.radians(self.cfg.fov_y_deg))
        f, left, up = self._camera_axes()
        rel = np.asarray(point_w, dtype=np.float64) - self.camera_eye()
        z = float(rel @ f)
        if z <= 1e-6:
            return None
        return (0.5 * self.width - fy * float(rel @ left) / z, 0.5 * self.height - fy * float(rel @ up) / z)

    # ------------------------------------------------------------------
    # Simulation control
    # ------------------------------------------------------------------
    def reset(self) -> None:
        if self.solver is not None:
            self.solver.reset()
        self.end_perturb()
        self.frame_index = 0

    def toggle_pause(self) -> None:
        self.paused = not self.paused

    def step_sim(self, n_steps: int | None = None) -> None:
        if self.solver is None:
            return
        n = self.steps_per_frame if n_steps is None else int(n_steps)
        if self.perturb_active:
            dt = float(getattr(self.solver, 'dt', 0.005)) * n
            self._apply_spring(dt)
        self.solver.step(None, steps=n)

    def single_step(self) -> None:
        self.step_sim(self.steps_per_frame)

    # ------------------------------------------------------------------
    # Picking + 3D spring perturbation
    # ------------------------------------------------------------------
    def pick(self, px: int, py: int) -> tuple[int, np.ndarray, float] | None:
        """Return ``(pose_row, world_point, depth)`` of the robot link under pixel ``(px, py)`` or ``None``."""
        px = int(np.clip(px, 0, self.width - 1))
        py = int(np.clip(py, 0, self.height - 1))
        seg = int(self.camera.seg_id[0, py, px].item())
        if seg <= 0:
            return None
        depth = float(self.camera.depth[0, py, px].item())
        o, d = self.pixel_ray(px + 0.5, py + 0.5)
        f, _, _ = self._camera_axes()
        t = depth / max(float(d @ f), 1e-6)
        return seg - 1, o + d * t, depth

    def begin_perturb(self, px: int, py: int) -> bool:
        """Grab the link under the pixel (uses the latest rendered frame). Returns ``True`` on success."""
        hit = self.pick(px, py)
        if hit is None:
            return False
        row, pt, depth = hit
        x = self.body_x()[0, row].detach().float().cpu().numpy().astype(np.float64)
        rot = _quat_to_mat(x[3:7])
        self.perturb_body = int(row)
        self.perturb_local = rot.T @ (pt - x[:3])
        self.perturb_depth = depth
        self.perturb_target = pt.copy()
        self.last_perturb_point = pt.copy()
        self._prev_point = pt.copy()
        self.perturb_active = True
        return True

    def update_perturb(self, px: float, py: float) -> None:
        """Move the spring target to the cursor on the camera-parallel plane through the grabbed point."""
        if not self.perturb_active:
            return
        o, d = self.pixel_ray(px, py)
        f, _, _ = self._camera_axes()
        t = self.perturb_depth / max(float(d @ f), 1e-6)
        self.perturb_target = o + d * t

    def end_perturb(self) -> None:
        self.perturb_active = False
        self.perturb_body = -1
        self._prev_point = None
        self.last_force = np.zeros(3)

    def _attach_point(self) -> np.ndarray:
        x = self.body_x()[0, self.perturb_body].detach().float().cpu().numpy().astype(np.float64)
        return x[:3] + _quat_to_mat(x[3:7]) @ self.perturb_local

    def _apply_spring(self, dt: float) -> None:
        p = self._attach_point()
        v = (p - self._prev_point) / max(dt, 1e-9) if self._prev_point is not None else np.zeros(3)
        self._prev_point = p.copy()
        m = max(self._total_mass, 1e-3)
        w0 = 2.0 * math.pi * self.spring_hz
        k = m * w0 * w0
        c = 2.0 * self.spring_zeta * m * w0
        force = k * (self.perturb_target - p) - c * v
        fmax = self.max_force_per_kg * m
        fn = float(np.linalg.norm(force))
        if fn > fmax:
            force = force * (fmax / fn)
        self.last_force = force
        self.last_perturb_point = p
        self.apply_body_force(self.perturb_body, p, force, dt)

    def apply_body_force(self, body_row: int, point_w: np.ndarray, force_w: np.ndarray, dt: float) -> None:
        """Apply ``force_w`` (N) at world ``point_w`` on pose row ``body_row`` for ``dt`` seconds (impulse).

        Articulated-tree solvers (``FeatherstoneGpuSolver``): the impulse ``J = F dt`` is resolved against the whole
        articulated system's composite mass + inertia and written into the floating-base twist
        (``qd``); other solvers get a direct velocity impulse on the clicked body.
        """
        s = self.solver
        if s is None:
            return
        J = np.asarray(force_w, dtype=np.float64) * float(dt)
        env = self.env_index
        tree = getattr(s, 'tree', None)
        if tree is not None and hasattr(s, 'qd'):
            roots = [b for b in range(tree.n_bodies) if tree.joint_type[b] == _JOINT_FREE]
            if not roots:
                return
            t2g = list(tree.tree_to_graph_body)
            g2t = list(tree.graph_to_tree_body)
            if 0 <= body_row < len(g2t):
                tb_clicked = int(g2t[body_row])
                sub_root = int(tree.subtree_root[tb_clicked])
                root = sub_root if tree.joint_type[sub_root] == _JOINT_FREE else roots[0]
            else:
                root = roots[0]
            sub_bodies = [i for i in range(tree.n_bodies) if int(tree.subtree_root[i]) == root]
            if not sub_bodies:
                sub_bodies = list(range(tree.n_bodies))
            xs = s.x[env, :tree.n_bodies].detach().float().cpu().numpy().astype(np.float64)
            m = np.array([float(tree.mass[i]) for i in sub_bodies], dtype=np.float64)
            com_w = np.zeros((len(sub_bodies), 3))
            Iw = np.zeros((len(sub_bodies), 3, 3))
            for k_i, ti in enumerate(sub_bodies):
                gi = int(t2g[ti])
                Ri = _quat_to_mat(xs[gi, 3:7])
                com_w[k_i] = xs[gi, :3] + Ri @ np.asarray(tree.com[ti], dtype=np.float64)
                Iw[k_i] = Ri @ np.asarray(tree.I_body[ti], dtype=np.float64).reshape(3, 3) @ Ri.T
            M = float(m.sum())
            com = (m[:, None] * com_w).sum(axis=0) / M
            I_tot = np.zeros((3, 3))
            for k_i in range(len(sub_bodies)):
                r = com_w[k_i] - com
                I_tot += Iw[k_i] + m[k_i] * (float(r @ r) * np.eye(3) - np.outer(r, r))
            r_app = np.asarray(point_w, dtype=np.float64) - com
            dw = np.linalg.solve(I_tot + 1e-9 * np.eye(3), np.cross(r_app, J))
            g_root = int(t2g[root])
            dv_com = J / M
            dv_origin = dv_com + np.cross(dw, xs[g_root, :3] - com)
            Rr = _quat_to_mat(xs[g_root, 3:7])
            vo = int(tree.v_offset[root])
            delta = torch.tensor(
                np.concatenate([Rr.T @ dw, Rr.T @ dv_origin]), device=s.qd.device, dtype=s.qd.dtype,
            )
            s.qd[env, vo:vo + 6] += delta
            return
        # Generic velocity-impulse fallback (per-body twist ``v [B, D, 6]`` = linear, angular)
        if hasattr(s, 'v') and self.graph is not None and body_row < len(self.graph.bodies):
            mb = max(float(self.graph.bodies[body_row].mass_kg), 1e-6)
            dv = torch.tensor(J / mb, device=s.v.device, dtype=s.v.dtype)
            s.v[env, body_row, 0:3] += dv

    # ------------------------------------------------------------------
    # Input handlers (shared by Tk events and scripted/headless drivers)
    # ------------------------------------------------------------------
    def on_press(self, x: float, y: float, button: int = 1, shift: bool = False) -> None:
        self._last_xy = (x, y)
        if button == 1 and shift:
            if self.begin_perturb(int(x), int(y)):
                self._drag_mode = 'perturb'
                return
            self._drag_mode = 'orbit'
        elif button == 1:
            self._drag_mode = 'orbit'
        elif button in (2, 3):
            self._drag_mode = 'pan'

    def on_drag(self, x: float, y: float) -> None:
        dx, dy = x - self._last_xy[0], y - self._last_xy[1]
        self._last_xy = (x, y)
        if self._drag_mode == 'orbit':
            self.orbit(dx, dy)
        elif self._drag_mode == 'pan':
            self.pan(dx, dy)
        elif self._drag_mode == 'perturb':
            self.update_perturb(x, y)

    def on_release(self, x: float = 0.0, y: float = 0.0) -> None:
        if self._drag_mode == 'perturb':
            self.end_perturb()
        self._drag_mode = None

    def on_scroll(self, delta: float) -> None:
        self.zoom(delta)

    def on_key(self, key: str) -> None:
        k = key.lower()
        if k in ('space', ' '):
            self.toggle_pause()
        elif k == 'r':
            self.reset()
        elif k == 's':
            self.single_step()
        elif k in ('escape', 'q') and self._root is not None:
            self._root.destroy()

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def render_frame(self, *, overlay: bool = True) -> np.ndarray:
        """Render the current state to a ``[H, W, 3]`` uint8 NumPy image."""
        self.camera.render(self.body_x(), self.camera_pose())
        if hasattr(self.camera, 'rgb_uint8_numpy'):
            img = self.camera.rgb_uint8_numpy().copy()
        else:
            img = self.camera.rgb_uint8()[0].cpu().numpy()
        if overlay:
            img = self._draw_overlay(img)
        return img

    def _draw_overlay(self, img: np.ndarray) -> np.ndarray:
        from PIL import Image, ImageDraw

        pil = Image.fromarray(img)
        dr = ImageDraw.Draw(pil)
        if self.perturb_active:
            a = self.project(self.last_perturb_point if self.last_perturb_point.any() else self.perturb_target)
            b = self.project(self.perturb_target)
            if a is not None and b is not None:
                dr.line([a, b], fill=(255, 190, 40), width=2)
                dr.ellipse([a[0] - 4, a[1] - 4, a[0] + 4, a[1] + 4], outline=(255, 255, 255), width=2)
                dr.ellipse([b[0] - 5, b[1] - 5, b[0] + 5, b[1] + 5], fill=(255, 190, 40))
        label = f'{self._fps:4.0f} fps' + ('  paused' if self.paused else '')
        dr.rectangle([6, 6, 6 + 8 * len(label) + 8, 24], fill=(0, 0, 0))
        dr.text((10, 9), label, fill=(235, 235, 235))
        return np.asarray(pil)

    def step_frame(self) -> np.ndarray:
        """One viewer tick: advance the simulation (unless paused) then render."""
        if not self.paused:
            self.step_sim()
        self.frame_index += 1
        return self.render_frame()

    def record_mp4(
        self, path: str, n_frames: int = 90, *, fps: int = 30, orbit_deg_per_frame: float = 0.0,
        simulate: bool = True,
    ) -> str:
        """Render ``n_frames`` (optionally orbiting and stepping the sim) and encode an H.264 MP4 via ``imageio``."""
        import imageio

        writer = imageio.get_writer(path, fps=fps, codec='libx264', quality=8, macro_block_size=1)
        try:
            for _ in range(int(n_frames)):
                if simulate and not self.paused:
                    self.step_sim()
                self.yaw += math.radians(orbit_deg_per_frame)
                writer.append_data(self.render_frame(overlay=False))
                self.frame_index += 1
        finally:
            writer.close()
        return path

    # ------------------------------------------------------------------
    # Tk GUI
    # ------------------------------------------------------------------
    def run(self) -> None:
        """Open the interactive window (blocks until closed). No-op error in headless mode."""
        if self.headless:
            raise RuntimeError('run() opens a window; use step_frame() / record_mp4() when headless=True')
        import tkinter as tk

        from PIL import Image, ImageTk

        root = tk.Tk()
        root.title(self.title)
        self._root = root
        canvas = tk.Canvas(root, width=self.width, height=self.height, highlightthickness=0, bg='black')
        canvas.pack()
        item = canvas.create_image(0, 0, anchor='nw')

        def shift(ev: Any) -> bool:
            return bool(ev.state & 0x0001)

        canvas.bind('<ButtonPress-1>', lambda ev: self.on_press(ev.x, ev.y, 1, shift(ev)))
        canvas.bind('<B1-Motion>', lambda ev: self.on_drag(ev.x, ev.y))
        canvas.bind('<ButtonRelease-1>', lambda ev: self.on_release(ev.x, ev.y))
        canvas.bind('<ButtonPress-3>', lambda ev: self.on_press(ev.x, ev.y, 3, False))
        canvas.bind('<B3-Motion>', lambda ev: self.on_drag(ev.x, ev.y))
        canvas.bind('<ButtonRelease-3>', lambda ev: self.on_release(ev.x, ev.y))
        canvas.bind('<MouseWheel>', lambda ev: self.on_scroll(ev.delta / 120.0))
        canvas.bind('<Button-4>', lambda ev: self.on_scroll(1.0))
        canvas.bind('<Button-5>', lambda ev: self.on_scroll(-1.0))
        root.bind('<Key>', lambda ev: self.on_key('space' if ev.keysym == 'space' else ev.keysym))
        canvas.focus_set()

        last = time.perf_counter()

        def tick() -> None:
            nonlocal last
            frame = self.step_frame()
            now = time.perf_counter()
            self._fps = 0.9 * self._fps + 0.1 / max(now - last, 1e-6) if self._fps else 1.0 / max(now - last, 1e-6)
            last = now
            self._photo = ImageTk.PhotoImage(Image.fromarray(frame))
            canvas.itemconfigure(item, image=self._photo)
            root.after(1, tick)

        root.after(1, tick)
        root.mainloop()
        self._root = None


def main(argv: Sequence[str] | None = None) -> None:
    """``python -m flexgraph.render.interactive_viewer --robot go2 [--headless --record out.mp4]``."""
    import argparse

    from flexgraph.featherstone import FeatherstoneGpuSolver
    from flexgraph.featherstone.tree import build_go2_rigid_quadruped_graph, build_rigid_humanoid_graph
    from flexgraph.gpu_nvrtc import FlexGraphGpuSolver
    from flexgraph.graph import build_quadruped_flex_spine_graph, build_serpworm_graph
    from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument('--robot', default='go2', choices=('go2', 'flexspine', 'humanoid', 'serpworm'))
    ap.add_argument('--headless', action='store_true')
    ap.add_argument('--record', default='')
    ap.add_argument('--frames', type=int, default=120)
    ap.add_argument('--width', type=int, default=960)
    ap.add_argument('--height', type=int, default=540)
    args = ap.parse_args(argv)
    world = ComposableSDFWorld(primitives=[HeightFieldSDF()])
    if args.robot == 'flexspine':
        graph = build_quadruped_flex_spine_graph()
        solver: Any = FeatherstoneGpuSolver(graph, world, batch=1)
        dist, tgt = 0.75, (-0.09, 0.0, 0.09)
    elif args.robot == 'humanoid':
        graph = build_rigid_humanoid_graph(include_arms=True)
        solver = FeatherstoneGpuSolver(graph, world, batch=1)
        dist, tgt = 2.4, (0.0, 0.0, 0.85)
    elif args.robot == 'serpworm':
        graph = build_serpworm_graph(n_segments=3, elements_per_strip=8)
        solver = FlexGraphGpuSolver(graph, world, batch=1, dtype=torch.float32)
        dist, tgt = 0.9, (-0.25, 0.0, 0.08)
    else:
        graph = build_go2_rigid_quadruped_graph()
        solver = FeatherstoneGpuSolver(graph, world, batch=1)
        dist, tgt = 1.4, (0.0, 0.0, 0.2)
    viewer = FlexGraphViewer(
        graph, solver, world=world, width=args.width, height=args.height, headless=args.headless or bool(args.record),
        distance=dist, target=tgt,
    )
    if args.record:
        viewer.record_mp4(args.record, args.frames, orbit_deg_per_frame=1.5)
    elif args.headless:
        viewer.step_frame()
    else:
        viewer.run()


if __name__ == '__main__':
    main()
