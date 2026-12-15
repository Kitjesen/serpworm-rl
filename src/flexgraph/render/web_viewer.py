"""Zero-dependency browser-based live 3D viewer (`flexgraph.render.web_viewer`).

Serves live GPU-rendered RGB frames and body/object transforms over Python's
standard-library ``http.server.ThreadingHTTPServer`` to a lightweight HTML5
Canvas client with interactive mouse orbit/pan/zoom and play/pause/step/reset
controls.

Supports:
- ``FlexGraphViewer`` instances (wrapping ``FeatherstoneGpuSolver``,
  ``ConstrainedFeatherstoneGpuSolver``, or ``FlexGraphGpuSolver``)
- ``UnifiedGpuWorld`` instances directly (rendering robot links + dynamic rigid objects)
- Headless HTTP API + MJPEG/PNG/JPEG frame streaming (with ``port=0`` support
  for deterministic, non-blocking automated tests)
"""
from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import struct
import threading
import time
from typing import Any, Sequence
from urllib.parse import parse_qs, urlparse
import zlib

import numpy as np
import torch

from flexgraph.render.pbr_camera_gpu import (
    GpuPbrCamera,
    LinkVisualSpec,
    PbrCameraCfg,
    build_robot_visuals_from_graph,
    look_at_pose,
)

__all__ = ['FlexGraphWebViewer']


# ---------------------------------------------------------------------------
# Pure-stdlib PNG fallback + fast PIL JPEG/PNG encoder
# ---------------------------------------------------------------------------
def _encode_png_stdlib(rgb_u8: np.ndarray) -> bytes:
    """Zero-dependency valid 24-bit RGB PNG encoder using stdlib ``zlib`` + ``struct``."""
    arr = np.ascontiguousarray(rgb_u8, dtype=np.uint8)
    h, w, c = arr.shape
    if c != 3:
        raise ValueError(f'Expected [H, W, 3] RGB array, got shape {arr.shape}')

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag)
        crc = zlib.crc32(payload, crc) & 0xFFFFFFFF
        return struct.pack('>I', len(payload)) + tag + payload + struct.pack('>I', crc)

    raw_rows = bytearray()
    for y in range(h):
        raw_rows.append(0)  # filter type 0 (None)
        raw_rows.extend(arr[y].tobytes())
    compressed = zlib.compress(bytes(raw_rows), level=1)
    ihdr = struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)
    return (
        b'\x89PNG\r\n\x1a\n'
        + _chunk(b'IHDR', ihdr)
        + _chunk(b'IDAT', compressed)
        + _chunk(b'IEND', b'')
    )


def _encode_image(rgb_u8: np.ndarray, fmt: str = 'jpeg', quality: int = 85) -> tuple[bytes, str]:
    fmt_l = fmt.lower().strip()
    if fmt_l in ('jpg', 'jpeg'):
        try:
            from PIL import Image

            buf = io.BytesIO()
            Image.fromarray(rgb_u8).save(buf, format='JPEG', quality=int(quality))
            return buf.getvalue(), 'image/jpeg'
        except Exception:
            return _encode_png_stdlib(rgb_u8), 'image/png'
    try:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(rgb_u8).save(buf, format='PNG', compress_level=1)
        return buf.getvalue(), 'image/png'
    except Exception:
        return _encode_png_stdlib(rgb_u8), 'image/png'


# ---------------------------------------------------------------------------
# Lightweight Self-Contained HTML5 Interactive 3D Client
# ---------------------------------------------------------------------------
_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>__TITLE__</title>
<style>
  :root {
    --bg: #0f1318;
    --panel: #171d26;
    --border: #2a3444;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #3b82f6;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    display: flex; flex-direction: column; height: 100vh; overflow: hidden;
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 8px 14px; background: var(--panel); border-bottom: 1px solid var(--border);
    gap: 12px; flex-wrap: wrap;
  }
  .brand { font-weight: 600; font-size: 14px; letter-spacing: 0.02em; }
  .controls { display: flex; align-items: center; gap: 8px; }
  button {
    background: #232c3b; color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 5px 12px; font-size: 12px; cursor: pointer;
  }
  button:hover { border-color: var(--accent); }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  .stats { font-size: 12px; color: var(--muted); font-variant-numeric: tabular-nums; }
  main {
    flex: 1; display: flex; align-items: center; justify-content: center;
    padding: 12px; overflow: hidden; position: relative;
  }
  #viewport {
    max-width: 100%; max-height: 100%; border-radius: 8px;
    border: 1px solid var(--border); background: #090c10; cursor: grab;
    user-select: none; display: block;
  }
  #viewport:active { cursor: grabbing; }
</style>
</head>
<body>
<header>
  <div class="brand">__TITLE__</div>
  <div class="controls">
    <button id="btnPlay" class="primary">Play</button>
    <button id="btnPause">Pause</button>
    <button id="btnStep">Step</button>
    <button id="btnReset">Reset</button>
    <button id="btnCamReset">Reset View</button>
  </div>
  <div class="stats" id="stats">Step 0 | 0.0 FPS</div>
</header>
<main>
  <canvas id="viewport" width="__WIDTH__" height="__HEIGHT__"></canvas>
</main>
<script>
(() => {
  const canvas = document.getElementById('viewport');
  const ctx = canvas.getContext('2d');
  const statsEl = document.getElementById('stats');
  let dragging = null;
  let lastX = 0, lastY = 0;
  let inflight = false;

  async function postJson(path, body = {}) {
    const r = await fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    return r.json();
  }

  async function refreshFrame() {
    if (inflight) return;
    inflight = true;
    try {
      const resp = await fetch('/frame.jpg?t=' + Date.now(), { cache: 'no-store' });
      if (resp.ok) {
        const blob = await resp.blob();
        const bmp = await createImageBitmap(blob);
        if (canvas.width !== bmp.width || canvas.height !== bmp.height) {
          canvas.width = bmp.width;
          canvas.height = bmp.height;
        }
        ctx.drawImage(bmp, 0, 0);
        bmp.close();
      }
      const st = await fetch('/api/state', { cache: 'no-store' }).then(r => r.json());
      statsEl.textContent = `Step ${st.step_count} | ${st.sim_time_s.toFixed(2)}s | ${st.fps.toFixed(1)} FPS | ${st.paused ? 'Paused' : 'Running'}`;
    } catch (_) {
    } finally {
      inflight = false;
    }
  }

  document.getElementById('btnPlay').onclick = () => postJson('/api/play').then(refreshFrame);
  document.getElementById('btnPause').onclick = () => postJson('/api/pause').then(refreshFrame);
  document.getElementById('btnStep').onclick = () => postJson('/api/step', { steps: 1 }).then(refreshFrame);
  document.getElementById('btnReset').onclick = () => postJson('/api/reset').then(refreshFrame);
  document.getElementById('btnCamReset').onclick = () => postJson('/api/camera', { reset: true }).then(refreshFrame);

  canvas.addEventListener('contextmenu', e => e.preventDefault());
  canvas.addEventListener('mousedown', e => {
    dragging = (e.button === 2 || e.shiftKey) ? 'pan' : 'orbit';
    lastX = e.clientX; lastY = e.clientY;
  });
  window.addEventListener('mouseup', () => { dragging = null; });
  window.addEventListener('mousemove', e => {
    if (!dragging) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX; lastY = e.clientY;
    if (dragging === 'orbit') {
      postJson('/api/camera', { d_yaw_deg: -dx * 0.45, d_pitch_deg: dy * 0.35 });
    } else {
      postJson('/api/camera', { pan_dx: dx, pan_dy: dy });
    }
  });
  canvas.addEventListener('wheel', e => {
    e.preventDefault();
    const factor = e.deltaY > 0 ? 1.12 : 0.89;
    postJson('/api/camera', { zoom_factor: factor });
  }, { passive: false });

  setInterval(refreshFrame, 66);
  refreshFrame();
})();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Web 3D Live Viewer Server
# ---------------------------------------------------------------------------
class FlexGraphWebViewer:
    """Zero-dependency HTTP + HTML5 Canvas live 3D viewer for FlexGraph worlds & solvers."""

    def __init__(
        self,
        *,
        viewer: Any = None,
        unified_world: Any = None,
        graph: Any = None,
        solver: Any = None,
        world: Any = None,
        mesh: Any = None,
        visuals: Sequence[LinkVisualSpec] | None = None,
        cfg: PbrCameraCfg | None = None,
        env_index: int = 0,
        width: int = 640,
        height: int = 360,
        steps_per_frame: int = 4,
        yaw_deg: float = 35.0,
        pitch_deg: float = 22.0,
        distance: float | None = None,
        target: Sequence[float] | None = None,
        host: str = '127.0.0.1',
        port: int = 8765,
        title: str = 'FlexGraph 3D Viewer',
        paused: bool = True,
        jpeg_quality: int = 85,
    ) -> None:
        self.host = str(host)
        self.requested_port = int(port)
        self.title = str(title)
        self.env_index = int(env_index)
        self.steps_per_frame = max(1, int(steps_per_frame))
        self.jpeg_quality = int(jpeg_quality)
        self.device = torch.device('cuda', torch.cuda.current_device()) if torch.cuda.is_available() else torch.device('cuda')

        self._lock = threading.RLock()
        self._tls = threading.local()
        self._viewer = viewer
        self._unified_world = unified_world
        self._solver = solver
        self._graph = graph
        self._camera: GpuPbrCamera | None = None
        self._has_obj_x = False

        if viewer is not None:
            self.width = int(viewer.width)
            self.height = int(viewer.height)
            self._camera = viewer.camera
            self._solver = getattr(viewer, 'solver', None)
            self._graph = getattr(viewer, 'graph', None)
            self.target = np.asarray(viewer.target, dtype=np.float64).copy()
            self.distance = float(viewer.distance)
            self.yaw_deg = float(math.degrees(viewer.yaw))
            self.pitch_deg = float(math.degrees(viewer.pitch))
            self._dt = float(getattr(self._solver, 'dt', 0.005))
        elif unified_world is not None:
            self.width = int(width)
            self.height = int(height)
            self._dt = float(getattr(unified_world, 'dt', 0.005))
            link_vis: list[LinkVisualSpec] = []
            if visuals is not None:
                link_vis = list(visuals)
            elif getattr(unified_world, 'n_robots', 0) > 0:
                r0 = unified_world.scene.robots[0]
                self._graph = getattr(r0, 'graph', None) or getattr(r0.tree, 'source_graph', None)
                if self._graph is not None:
                    link_vis = build_robot_visuals_from_graph(self._graph, tree=r0.tree)
            cam_kwargs: dict[str, Any] = {}
            try:
                from flexgraph.render.pbr_camera_gpu import build_object_visuals

                obj_specs = getattr(unified_world, 'object_specs', ())
                if obj_specs:
                    cam_kwargs['object_visuals'] = build_object_visuals(obj_specs)
                    self._has_obj_x = True
            except Exception:
                pass
            cam_cfg = cfg if cfg is not None else PbrCameraCfg.fast(self.width, self.height)
            cam_cfg.width, cam_cfg.height = self.width, self.height
            self._camera = GpuPbrCamera(
                cam_cfg,
                link_vis,
                world=getattr(unified_world, 'sdf_world', world),
                mesh=getattr(unified_world, 'bvh', mesh),
                batch=1,
                device=self.device,
                **cam_kwargs,
            )
            pts = self._collect_positions_np()
            self.target = np.asarray(target if target is not None else pts.mean(axis=0), dtype=np.float64)
            extent = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))) if pts.shape[0] > 1 else 0.6
            self.distance = float(distance) if distance is not None else max(1.8 * extent, 0.8)
            self.yaw_deg = float(yaw_deg)
            self.pitch_deg = float(pitch_deg)
        else:
            from flexgraph.render.interactive_viewer import FlexGraphViewer

            v = FlexGraphViewer(
                graph,
                solver,
                world=world,
                mesh=mesh,
                visuals=visuals,
                cfg=cfg,
                env_index=env_index,
                width=width,
                height=height,
                headless=True,
                steps_per_frame=steps_per_frame,
                target=target,
                distance=distance,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                title=title,
            )
            self._viewer = v
            self.width = int(v.width)
            self.height = int(v.height)
            self._camera = v.camera
            self._solver = v.solver
            self._graph = v.graph
            self.target = np.asarray(v.target, dtype=np.float64).copy()
            self.distance = float(v.distance)
            self.yaw_deg = float(math.degrees(v.yaw))
            self.pitch_deg = float(math.degrees(v.pitch))
            self._dt = float(getattr(self._solver, 'dt', 0.005))

        self._init_camera = (
            self.target.copy(),
            float(self.distance),
            float(self.yaw_deg),
            float(self.pitch_deg),
        )

        self.paused = bool(paused)
        self.step_count = 0
        self.frame_count = 0
        self.fps = 0.0
        self._last_frame_ts = time.perf_counter()

        self._server: ThreadingHTTPServer | None = None
        self._server_thread: threading.Thread | None = None
        self._actual_port: int = self.requested_port

    # ------------------------------------------------------------------
    # Public Properties & Lifecycle
    # ------------------------------------------------------------------
    @property
    def port(self) -> int:
        return int(self._actual_port)

    @property
    def url(self) -> str:
        return f'http://{self.host}:{self._actual_port}/'

    def _collect_positions_np(self) -> np.ndarray:
        pts: list[np.ndarray] = []
        if self._unified_world is not None:
            if getattr(self._unified_world, 'n_bodies', 0) > 0:
                pts.append(self._unified_world.x[self.env_index, :, :3].detach().float().cpu().numpy())
            if getattr(self._unified_world, 'n_objects', 0) > 0:
                pts.append(self._unified_world.obj_x[self.env_index, :, :3].detach().float().cpu().numpy())
        elif self._viewer is not None:
            pts.append(self._viewer.body_x()[0, :, :3].detach().float().cpu().numpy())
        if not pts:
            return np.zeros((1, 3), dtype=np.float64)
        return np.concatenate(pts, axis=0).astype(np.float64)

    def _camera_eye(self) -> np.ndarray:
        yaw = math.radians(self.yaw_deg)
        pitch = math.radians(self.pitch_deg)
        cp, sp = math.cos(pitch), math.sin(pitch)
        return self.target + np.array([cp * math.cos(yaw), cp * math.sin(yaw), sp], dtype=np.float64) * self.distance

    def _sync_viewer_camera(self) -> None:
        if self._viewer is not None:
            self._viewer.target = self.target.copy()
            self._viewer.distance = float(self.distance)
            self._viewer.yaw = math.radians(self.yaw_deg)
            self._viewer.pitch = math.radians(self.pitch_deg)

    def update_camera(self, params: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if params.get('reset'):
                t0, d0, y0, p0 = self._init_camera
                self.target = t0.copy()
                self.distance = float(d0)
                self.yaw_deg = float(y0)
                self.pitch_deg = float(p0)
            if 'yaw_deg' in params:
                self.yaw_deg = float(params['yaw_deg'])
            if 'd_yaw_deg' in params:
                self.yaw_deg += float(params['d_yaw_deg'])
            if 'pitch_deg' in params:
                self.pitch_deg = float(params['pitch_deg'])
            if 'd_pitch_deg' in params:
                self.pitch_deg += float(params['d_pitch_deg'])
            self.pitch_deg = max(-85.0, min(85.0, self.pitch_deg))

            if 'distance' in params:
                self.distance = max(0.15, min(50.0, float(params['distance'])))
            if 'zoom_factor' in params:
                self.distance = max(0.15, min(50.0, self.distance * float(params['zoom_factor'])))
            if 'target' in params and len(params['target']) == 3:
                self.target = np.asarray(params['target'], dtype=np.float64)
            if 'pan_dx' in params or 'pan_dy' in params:
                dx = float(params.get('pan_dx', 0.0))
                dy = float(params.get('pan_dy', 0.0))
                eye = self._camera_eye()
                fwd = self.target - eye
                fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-12)
                left = np.cross(np.array([0.0, 0.0, 1.0]), fwd)
                left = left / max(float(np.linalg.norm(left)), 1e-12)
                up = np.cross(fwd, left)
                scale = 0.002 * self.distance
                self.target = self.target + left * (dx * scale) + up * (dy * scale)
            self._sync_viewer_camera()
            return self.camera_dict()

    def camera_dict(self) -> dict[str, Any]:
        return {
            'yaw_deg': round(self.yaw_deg, 3),
            'pitch_deg': round(self.pitch_deg, 3),
            'distance': round(self.distance, 4),
            'target': [round(float(v), 4) for v in self.target.tolist()],
        }

    def _ensure_cuda_ctx(self) -> None:
        """Bind CUDA primary context on newly spawned HTTP worker threads (prevents CUDA error 201)."""
        if self.device.type != 'cuda':
            return
        if not getattr(self._tls, 'cuda_bound', False):
            torch.cuda.set_device(self.device)
            # Touch CUDA runtime once on this thread so CUcontext is bound for cuLaunchKernel
            _ = torch.empty((1,), device=self.device, dtype=torch.float32)
            self._tls.cuda_bound = True

    def step_sim(self, steps: int | None = None) -> dict[str, Any]:
        n = max(1, int(self.steps_per_frame if steps is None else steps))
        with self._lock:
            self._ensure_cuda_ctx()
            if self._unified_world is not None:
                self._unified_world.step(steps=n)
            elif self._viewer is not None:
                if self._viewer.solver is not None:
                    self._viewer.solver.step(steps=n)
            self.step_count += n
            return self.get_state_dict()

    def reset_sim(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_cuda_ctx()
            if self._unified_world is not None:
                self._unified_world.reset()
            elif self._viewer is not None and self._viewer.solver is not None:
                self._viewer.solver.reset()
            self.step_count = 0
            return self.get_state_dict()

    def render_rgb_u8(self) -> np.ndarray:
        """Render current scene frame to ``[H, W, 3] uint8`` RGB (advances physics if unpaused)."""
        with self._lock:
            self._ensure_cuda_ctx()
            if not self.paused:
                if self._unified_world is not None:
                    self._unified_world.step(steps=self.steps_per_frame)
                elif self._viewer is not None and self._viewer.solver is not None:
                    self._viewer.solver.step(steps=self.steps_per_frame)
                self.step_count += self.steps_per_frame

            if self._viewer is not None:
                self._sync_viewer_camera()
                img = self._viewer.render_frame(overlay=False)
            else:
                assert self._camera is not None and self._unified_world is not None
                eye = self._camera_eye()
                cp = look_at_pose(eye.tolist(), self.target.tolist(), device=self.device)
                bx = (
                    self._unified_world.x[self.env_index : self.env_index + 1]
                    if getattr(self._unified_world, 'n_bodies', 0) > 0
                    else torch.zeros((1, 0, 7), device=self.device, dtype=torch.float32)
                )
                if self._has_obj_x and getattr(self._unified_world, 'n_objects', 0) > 0:
                    ox = self._unified_world.obj_x[self.env_index : self.env_index + 1]
                    out = self._camera.render(bx, cp, obj_x=ox)
                else:
                    out = self._camera.render(bx, cp)
                img = (out.rgb[0].clamp(0.0, 1.0) * 255.0).to(torch.uint8).cpu().numpy()

            now = time.perf_counter()
            dt_f = max(now - self._last_frame_ts, 1e-6)
            self._last_frame_ts = now
            self.fps = 0.8 * self.fps + 0.2 * (1.0 / dt_f) if self.frame_count > 0 else (1.0 / dt_f)
            self.frame_count += 1
            return np.ascontiguousarray(img, dtype=np.uint8)

    def get_state_dict(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_cuda_ctx()
            bodies_list: list[list[float]] = []
            objects_list: list[list[float]] = []
            if self._unified_world is not None:
                if getattr(self._unified_world, 'n_bodies', 0) > 0:
                    bodies_list = self._unified_world.x[self.env_index].detach().float().cpu().numpy().round(5).tolist()
                if getattr(self._unified_world, 'n_objects', 0) > 0:
                    objects_list = self._unified_world.obj_x[self.env_index].detach().float().cpu().numpy().round(5).tolist()
            elif self._viewer is not None:
                bodies_list = self._viewer.body_x()[0].detach().float().cpu().numpy().round(5).tolist()
            return {
                'title': self.title,
                'paused': bool(self.paused),
                'step_count': int(self.step_count),
                'frame_count': int(self.frame_count),
                'sim_time_s': round(self.step_count * self._dt, 4),
                'width': int(self.width),
                'height': int(self.height),
                'fps': round(float(self.fps), 2),
                'camera': self.camera_dict(),
                'n_bodies': len(bodies_list),
                'n_objects': len(objects_list),
                'bodies': bodies_list,
                'objects': objects_list,
            }

    def _make_handler_class(self) -> type[BaseHTTPRequestHandler]:
        owner = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
                body = json.dumps(payload).encode('utf-8')
                self.send_response(int(status))
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json_body(self) -> dict[str, Any]:
                n = int(self.headers.get('Content-Length', '0') or '0')
                if n <= 0:
                    return {}
                raw = self.rfile.read(n)
                return json.loads(raw.decode('utf-8')) if raw else {}

            def do_GET(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                path = parsed.path
                qs = parse_qs(parsed.query)

                if path in ('/', '/index.html'):
                    html = (
                        _HTML_PAGE.replace('__TITLE__', owner.title)
                        .replace('__WIDTH__', str(owner.width))
                        .replace('__HEIGHT__', str(owner.height))
                    ).encode('utf-8')
                    self.send_response(int(HTTPStatus.OK))
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.send_header('Content-Length', str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                    return

                if path == '/api/state':
                    self._send_json(owner.get_state_dict())
                    return

                if path in ('/frame.jpg', '/frame.jpeg', '/frame.png', '/api/frame'):
                    fmt = 'png' if path.endswith('.png') else qs.get('format', ['jpeg'])[0]
                    rgb = owner.render_rgb_u8()
                    data, ctype = _encode_image(rgb, fmt=fmt, quality=owner.jpeg_quality)
                    self.send_response(int(HTTPStatus.OK))
                    self.send_header('Content-Type', ctype)
                    self.send_header('Cache-Control', 'no-store')
                    self.send_header('Content-Length', str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

                if path == '/stream.mjpg':
                    max_frames = int(qs.get('max_frames', ['0'])[0] or '0')
                    boundary = b'flexgraphframe'
                    self.send_response(int(HTTPStatus.OK))
                    self.send_header('Content-Type', f'multipart/x-mixed-replace; boundary={boundary.decode()}')
                    self.send_header('Cache-Control', 'no-store')
                    self.end_headers()
                    sent = 0
                    try:
                        while max_frames <= 0 or sent < max_frames:
                            rgb = owner.render_rgb_u8()
                            data, ctype = _encode_image(rgb, fmt='jpeg', quality=owner.jpeg_quality)
                            part = (
                                b'--' + boundary + b'\r\n'
                                + f'Content-Type: {ctype}\r\nContent-Length: {len(data)}\r\n\r\n'.encode('ascii')
                                + data
                                + b'\r\n'
                            )
                            self.wfile.write(part)
                            self.wfile.flush()
                            sent += 1
                            if max_frames <= 0:
                                time.sleep(0.03)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass
                    return

                self._send_json({'error': f'Not found: {path}'}, status=HTTPStatus.NOT_FOUND)

            def do_POST(self) -> None:  # noqa: N802
                parsed = urlparse(self.path)
                path = parsed.path
                try:
                    body = self._read_json_body()
                except Exception as exc:
                    self._send_json({'error': f'Invalid JSON: {exc}'}, status=HTTPStatus.BAD_REQUEST)
                    return

                if path == '/api/camera':
                    self._send_json({'camera': owner.update_camera(body)})
                    return
                if path == '/api/play':
                    with owner._lock:
                        owner.paused = False
                    self._send_json(owner.get_state_dict())
                    return
                if path == '/api/pause':
                    with owner._lock:
                        owner.paused = True
                    self._send_json(owner.get_state_dict())
                    return
                if path == '/api/step':
                    steps = body.get('steps', owner.steps_per_frame)
                    self._send_json(owner.step_sim(int(steps)))
                    return
                if path == '/api/reset':
                    self._send_json(owner.reset_sim())
                    return

                self._send_json({'error': f'Not found: {path}'}, status=HTTPStatus.NOT_FOUND)

        return _Handler

    def start(self, *, background: bool = True) -> str:
        """Bind HTTP socket and start serving (non-blocking if ``background=True``)."""
        if self._server is not None:
            return self.url
        handler_cls = self._make_handler_class()
        self._server = ThreadingHTTPServer((self.host, self.requested_port), handler_cls)
        self._server.daemon_threads = True
        self._actual_port = int(self._server.server_address[1])
        if background:
            self._server_thread = threading.Thread(
                target=self._server.serve_forever,
                kwargs={'poll_interval': 0.1},
                name=f'FlexGraphWebViewer-{self._actual_port}',
                daemon=True,
            )
            self._server_thread.start()
            return self.url
        try:
            self._server.serve_forever(poll_interval=0.2)
        finally:
            self.stop()
        return self.url

    def stop(self) -> None:
        """Stop HTTP server cleanly and release socket."""
        srv = self._server
        self._server = None
        if srv is not None:
            try:
                srv.shutdown()
            except Exception:
                pass
            try:
                srv.server_close()
            except Exception:
                pass
        thr = self._server_thread
        self._server_thread = None
        if thr is not None and thr.is_alive():
            thr.join(timeout=2.0)

    def __enter__(self) -> FlexGraphWebViewer:
        self.start(background=True)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
