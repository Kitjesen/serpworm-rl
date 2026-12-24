"""Cinema-Grade HDRI PBR + 2-Bounce GI 4-Terrain Real-Interaction Renderer.

Renders the authentic 5-segment, 10-plate, 40-spring-steel-strip, 20-ratchet-wheel CAD SerpWorm
crawling across all 4 wide open natural terrains from ``runs/demos/four_terrains/*.npz``:
  1. Dry Loose Quartz Sand (continuous wind-rippled desert expanse + twin sculpted wheel ruts)
  2. Cohesive Wet Loam Soil (matte tilled farmland loam + 3D soil clods + deep compressed tracks)
  3. Discrete 3D Movable Gravel / Pebbles (~46,000 touching 3D river cobbles wall-to-wall + live DEM)
  4. Living Compliant Grass & Root-Mat Turf (150,000+ lush multi-tone wild meadow blades edge-to-edge)

Visual realism upgrades:
  * Sleek satin anodized-black circular CAD plates & wheel drop struts.
  * Black-oxide tempered 65Mn spring-steel ribbons (UVs isolated strictly inside Band 1) +
    dark titanium-gunmetal servos.
  * Complete 3D machined 304 stainless-steel hex-socket screws, washers & hex nuts in EVERY
    front/back plate bore, servo bracket, central hub, wheel axle & strut clamp.
  * Zero wooden curbs, zero concrete slabs, zero rectangular pit boundaries.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from flexgraph.render.mesh_textures import (
    PbrTextureSet,
    TextureAtlas,
    TriangleMeshAsset,
    _height_to_normal,
    _periodic_fbm,
    _periodic_value_noise,
    compute_face_tangents,
    make_beveled_box_mesh,
    make_lathe_mesh,
    make_matte_rubber_texture,
    make_outdoor_daylight_hdri,
)
from flexgraph.render import create_pbr_camera
from flexgraph.render.pbr_camera_gpu import (
    DeformableMeshSpec,
    LinkVisualSpec,
    MeshVisualSpec,
    ParticleCloudVisualSpec,
    PbrCameraCfg,
    PbrMaterial,
    look_at_pose,
)
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from record_serpworm_deformable_videos import (
    MESH_DIR,
    _find_ffmpeg,
    _quat_xyzw_to_mat_batch,
    _save_keyframe_strip,
    build_ribbons_and_tendons_topology,
    compute_ribbons_and_tendons_verts,
    load_binary_stl,
)
from record_terramechanics_videos import (
    _resample_grid_bilinear,
    _smooth_hf_2d,
    build_tiled_heightfield_topology,
    compute_sand_uvs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
V2_MANIFEST_PATH = REPO_ROOT / 'assets' / 'cad' / 'meshes' / 'integrated_head_v2' / 'manifest.json'
DEFAULT_TRAJ_DIR = REPO_ROOT / 'runs' / 'demos' / 'four_terrains_v2'
_V2_STL_CACHE: dict[tuple[str, float], TriangleMeshAsset] = {}
DEFAULT_ARTIFACT_DIR = Path(
    os.environ.get('SERPWORM_ARTIFACT_DIR', str(REPO_ROOT / 'runs' / 'artifacts'))
)


_NVENC_OK: bool | None = None


def _has_h264_nvenc() -> bool:
    """Probe once whether ffmpeg h264_nvenc hardware encoding works on this GPU."""
    global _NVENC_OK
    if _NVENC_OK is not None:
        return _NVENC_OK
    try:
        r = subprocess.run(
            [_find_ffmpeg(), '-hide_banner', '-loglevel', 'error', '-f', 'lavfi',
             '-i', 'color=c=black:s=128x128:d=0.04:r=25', '-frames:v', '1',
             '-c:v', 'h264_nvenc', '-f', 'null', '-'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8,
        )
        _NVENC_OK = (r.returncode == 0)
    except Exception:
        _NVENC_OK = False
    return _NVENC_OK


def _open_ffmpeg_writer(out_mp4: Path, width: int, height: int, fps: int) -> subprocess.Popen:
    """Launch ffmpeg video encoder preferring hardware h264_nvenc (libx264 fallback)."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if _has_h264_nvenc():
        vcodec_args = ['-c:v', 'h264_nvenc', '-preset', 'p4', '-rc', 'vbr', '-cq', '17', '-b:v', '0']
    else:
        vcodec_args = ['-c:v', 'libx264', '-crf', '15', '-preset', 'medium']
    cmd = [
        _find_ffmpeg(), '-y', '-nostats', '-loglevel', 'error',
        '-f', 'rawvideo', '-vcodec', 'rawvideo',
        '-s', f'{width}x{height}', '-pix_fmt', 'rgb24', '-r', str(fps),
        '-i', '-',
        *vcodec_args, '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
        str(out_mp4),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


class _AsyncVideoWriter:
    """4-slot pinned-memory async ring writer supporting direct GPU BT.709 NV12 -> h264_nvenc."""

    def __init__(
        self,
        out_mp4: Path,
        width: int,
        height: int,
        fps: int,
        *,
        use_nv12: bool = True,
        n_slots: int = 4,
    ) -> None:
        self.out_mp4 = Path(out_mp4)
        self.out_mp4.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.use_nv12 = bool(use_nv12 and torch.cuda.is_available() and (self.width & 3) == 0 and (self.height & 1) == 0)
        self.n_slots = max(2, int(n_slots))

        if _has_h264_nvenc():
            vcodec_args = ['-c:v', 'h264_nvenc', '-preset', 'p4', '-rc', 'vbr', '-cq', '17', '-b:v', '0']
        else:
            vcodec_args = ['-c:v', 'libx264', '-crf', '15', '-preset', 'medium']

        if self.use_nv12:
            pix_args = [
                '-pix_fmt', 'nv12', '-s', f'{self.width}x{self.height}', '-r', str(fps),
                '-color_primaries', 'bt709', '-color_trc', 'bt709', '-colorspace', 'bt709', '-color_range', 'tv',
            ]
        else:
            pix_args = ['-pix_fmt', 'rgb24', '-s', f'{self.width}x{self.height}', '-r', str(fps)]

        cmd = [
            _find_ffmpeg(), '-y', '-nostats', '-loglevel', 'error',
            '-f', 'rawvideo', '-vcodec', 'rawvideo',
            *pix_args, '-i', '-',
            *vcodec_args, '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
            str(self.out_mp4),
        ]
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            bufsize=8 * 1024 * 1024,
        )
        assert self._proc.stdin is not None
        self._stdin = self._proc.stdin
        self._slot_sem = threading.Semaphore(self.n_slots)
        self._write_q: queue.Queue[int | None] = queue.Queue()
        self._err: list[BaseException] = []
        self._next_slot = 0

        if self.use_nv12:
            nv12_shape = (self.height * 3 // 2, self.width)
            self._pinned = [torch.empty(nv12_shape, device='cpu', dtype=torch.uint8, pin_memory=True) for _ in range(self.n_slots)]
            self._mvs = [memoryview(t.numpy()) for t in self._pinned]
            self._ev_render = [torch.cuda.Event() for _ in range(self.n_slots)]
            self._ev_copy = [torch.cuda.Event() for _ in range(self.n_slots)]
            self._copy_stream = torch.cuda.Stream()
        else:
            self._pinned = [np.empty((self.height, self.width, 3), dtype=np.uint8) for _ in range(self.n_slots)]
            self._mvs = [memoryview(a) for a in self._pinned]
            self._ev_render = []
            self._ev_copy = []
            self._copy_stream = None

        self._thr = threading.Thread(target=self._writer_loop, daemon=True)
        self._thr.start()

    def _writer_loop(self) -> None:
        while True:
            item = self._write_q.get()
            if item is None:
                return
            try:
                if self.use_nv12:
                    self._ev_copy[item].synchronize()
                self._stdin.write(self._mvs[item])
            except BaseException as exc:
                self._err.append(exc)
            finally:
                self._slot_sem.release()

    def write_nv12_gpu(self, nv12_gpu: torch.Tensor) -> None:
        self._slot_sem.acquire()
        if self._err:
            self._slot_sem.release()
            raise self._err[0]
        slot = self._next_slot
        self._next_slot = (slot + 1) % self.n_slots
        default_stream = torch.cuda.current_stream(nv12_gpu.device)
        self._ev_render[slot].record(default_stream)
        assert self._copy_stream is not None
        with torch.cuda.stream(self._copy_stream):
            self._copy_stream.wait_event(self._ev_render[slot])
            self._pinned[slot].copy_(nv12_gpu, non_blocking=True)
            nv12_gpu.record_stream(self._copy_stream)
            self._ev_copy[slot].record(self._copy_stream)
        self._write_q.put(slot)

    def write_rgb(self, rgb_u8: np.ndarray) -> None:
        self._slot_sem.acquire()
        if self._err:
            self._slot_sem.release()
            raise self._err[0]
        slot = self._next_slot
        self._next_slot = (slot + 1) % self.n_slots
        np.copyto(self._pinned[slot], rgb_u8)
        self._write_q.put(slot)

    def finish(self, keyframes: list[np.ndarray], kf_p: Path, label: str) -> None:
        self._write_q.put(None)
        self._thr.join()
        if self._err:
            self._stdin.close()
            self._proc.wait()
            raise self._err[0]
        self._stdin.close()
        rc = self._proc.wait()
        if rc != 0:
            raise RuntimeError(f'ffmpeg failed for {label}: rc={rc}')
        _save_keyframe_strip(keyframes, kf_p, cols=3)

    def abort(self) -> None:
        self._write_q.put(None)
        self._thr.join(timeout=5.0)
        try:
            self._stdin.close()
        except Exception:
            pass
        try:
            self._proc.wait(timeout=5.0)
        except Exception:
            pass


def _make_pbr_camera(renderer: str, cfg: PbrCameraCfg, visuals: list[LinkVisualSpec], **kwargs: Any) -> Any:
    return create_pbr_camera(cfg, visuals, backend=renderer, **kwargs)


def _grab_rgb_u8(cam: Any) -> np.ndarray:
    if hasattr(cam, 'rgb_uint8_numpy'):
        return cam.rgb_uint8_numpy()
    return cam.rgb_uint8()[0].cpu().numpy()


def _close_camera(cam: Any) -> None:
    if hasattr(cam, 'close'):
        cam.close()


def _smooth_hf_2d_gpu(hf: torch.Tensor, passes: int = 2) -> torch.Tensor:
    """Fast GPU 3x3 binomial smoothing matching ``_smooth_hf_2d``."""
    x = hf.unsqueeze(0).unsqueeze(0)
    k = hf.new_tensor([[0.0625, 0.125, 0.0625], [0.125, 0.25, 0.125], [0.0625, 0.125, 0.0625]]).view(1, 1, 3, 3)
    for _ in range(int(passes)):
        x = torch.nn.functional.conv2d(torch.nn.functional.pad(x, (1, 1, 1, 1), mode='replicate'), k)
    return x[0, 0]


def _swept_footprint_mask_gpu(
    grid_xy_flat: torch.Tensor,
    x_hist_t: torch.Tensor,
    fi: int,
    n_plates: int,
    *,
    r_inner: float = 0.065,
    r_outer: float = 0.145,
) -> torch.Tensor:
    idxs = torch.linspace(0, max(0, fi), min(16, max(1, fi + 1)), device=grid_xy_flat.device).round().long().unique()
    pts = x_hist_t[idxs, :n_plates, :2].reshape(-1, 2)
    head_ext = x_hist_t[idxs, n_plates - 1, :2] + grid_xy_flat.new_tensor([[-0.04, 0.0]])
    tail_ext = x_hist_t[idxs, 0, :2] + grid_xy_flat.new_tensor([[0.04, 0.0]])
    pts_all = torch.cat((pts, head_ext, tail_ext), dim=0)
    d = torch.cdist(grid_xy_flat, pts_all).amin(dim=1)
    t = 1.0 - ((d - float(r_inner)) / max(float(r_outer - r_inner), 1e-4)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _compute_unified_ground_uvs_gpu(gx: torch.Tensor, gy: torch.Tensor, compaction: torch.Tensor) -> torch.Tensor:
    tw = 1.0 - ((gy * 2.0 + gx * 0.20).remainder(2.0) - 1.0).abs()
    u0 = 0.285 + 0.360 * tw
    v0 = gx * 2.2
    c = compaction.clamp(0.0, 1.0)
    blend = (c * 4.0).clamp(0.0, 1.0)
    u = (1.0 - blend) * u0 + blend * (0.675 + 0.295 * c)
    return torch.stack((u.clamp(0.275, 0.98), v0), dim=-1)


def _compute_groove_intensity_gpu(hf: torch.Tensor, hf0: torch.Tensor, terrain_kind: str) -> torch.Tensor:
    dh = hf - hf0
    dh_rel = dh - torch.median(dh, dim=1, keepdim=True).values
    if terrain_kind == 'mud':
        return ((-dh_rel - 0.00014) / 0.0014).clamp(0.0, 1.0)
    if terrain_kind == 'soil':
        return ((-dh_rel - 0.00020) / 0.0016).clamp(0.0, 1.0)
    return ((-dh_rel - 0.00018) / 0.0015).clamp(0.0, 1.0)


def _finish_ffmpeg_writer(
    proc: subprocess.Popen,
    keyframes: list[np.ndarray],
    kf_p: Path,
    label: str,
) -> None:
    """Close stdin cleanly, check exit code, and save the 2x3 keyframe strip."""
    assert proc.stdin is not None
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f'ffmpeg failed for {label}: rc={rc}')
    _save_keyframe_strip(keyframes, kf_p, cols=3)


# ---------------------------------------------------------------------------
# Clean Steel-Ribbon UV Mapping + Black Plate + 3D Machined Fastener Builders
# ---------------------------------------------------------------------------
def _build_clean_ribbons_and_tendons_topology_n(
    n_strips: int = 40,
    n_nodes_per_strip: int = 17,
    n_tendons: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep all steel ribbons strictly inside Band 1 [0.105, 0.235] (zero terrain bleed!)."""
    faces, uvs = build_ribbons_and_tendons_topology(
        n_strips=int(n_strips),
        n_nodes_per_strip=int(n_nodes_per_strip),
        n_tendons=int(n_tendons),
    )
    n_ribbon_verts = int(n_strips) * int(n_nodes_per_strip) * 2
    uvs = uvs.copy()
    uvs[:n_ribbon_verts, 0] = np.where(uvs[:n_ribbon_verts, 0] < 0.24, 0.105, 0.235).astype(np.float32)
    return faces, uvs


def _build_clean_ribbons_and_tendons_topology() -> tuple[np.ndarray, np.ndarray]:
    return _build_clean_ribbons_and_tendons_topology_n(40, 17, 20)


def _quat_mul_xyzw(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    """Multiply two ``(4,)`` xyzw quaternions ``qa * qb``."""
    ax, ay, az, aw = (float(c) for c in qa)
    bx, by, bz, bw = (float(c) for c in qb)
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], dtype=np.float32)


def _append_tendon_tube(
    out: np.ndarray,
    v_off: int,
    pt_a: np.ndarray,
    pt_b: np.ndarray,
    radius: float,
    angles: tuple[float, ...],
) -> int:
    d = pt_b - pt_a
    dl = float(np.linalg.norm(d))
    ex = d / max(dl, 1e-9) if dl > 1e-9 else np.array([1.0, 0.0, 0.0])
    up = np.array([0.0, 0.0, 1.0]) if abs(ex[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u1 = np.cross(up, ex)
    u1 /= max(float(np.linalg.norm(u1)), 1e-9)
    u2 = np.cross(ex, u1)
    for j, ang in enumerate(angles):
        off = radius * (math.cos(ang) * u1 + math.sin(ang) * u2)
        out[v_off + j] = (pt_a + off).astype(np.float32)
        out[v_off + 3 + j] = (pt_b + off).astype(np.float32)
    return v_off + 6


def _compute_ribbons_and_tendons_verts_n(
    x_row: np.ndarray,
    strip_nodes: np.ndarray,
    transforms: np.ndarray,
    anchors: np.ndarray,
    guides: np.ndarray,
    *,
    n_segments: int = 5,
    half_width_m: float = 0.0102,
    tendon_radius_m: float = 0.0014,
    q_tendon_deg: np.ndarray | None = None,
    horn_radius_m: float = 0.0235,
) -> np.ndarray:
    """Vectorized 3D vertex builder for flexing spring-steel ribbons & tendon cable spans."""
    n_seg = int(n_segments)
    n_plates = 2 * n_seg
    p_plates = x_row[:n_plates, :3].astype(np.float64)
    R_plates = _quat_xyzw_to_mat_batch(x_row[:n_plates, 3:7])

    n_strips, n_pts = strip_nodes.shape
    n_tendon_spans = (8 if q_tendon_deg is not None else 4) * n_seg
    out = np.empty((n_strips * n_pts * 2 + n_tendon_spans * 6, 3), dtype=np.float32)

    # Vectorized spring-steel ribbons across all strips at once
    pts = x_row[strip_nodes, :3].astype(np.float64).copy()  # [S, P, 3]
    p_front = strip_nodes[:, 0]
    p_back = strip_nodes[:, -1]
    pts[:, 0] = p_plates[p_front] + np.einsum('sij,sj->si', R_plates[p_front], transforms[:, 0, 0, :3])
    pts[:, -1] = p_plates[p_back] + np.einsum('sij,sj->si', R_plates[p_back], transforms[:, -1, 1, :3])
    seg_center = 0.5 * (p_plates[p_front] + p_plates[p_back])[:, None, :]

    tang = np.empty_like(pts)
    tang[:, 0] = pts[:, 1] - pts[:, 0]
    tang[:, -1] = pts[:, -1] - pts[:, -2]
    tang[:, 1:-1] = pts[:, 2:] - pts[:, :-2]
    ex = tang / np.maximum(np.linalg.norm(tang, axis=-1, keepdims=True), 1e-9)

    rad = pts - seg_center
    ez = rad - np.sum(rad * ex, axis=-1, keepdims=True) * ex
    ez_len = np.linalg.norm(ez, axis=-1, keepdims=True)
    ez = np.where(ez_len > 1e-6, ez / np.maximum(ez_len, 1e-9), np.array([[[0.0, 0.0, 1.0]]]))

    ey = np.cross(ez, ex)
    ey /= np.maximum(np.linalg.norm(ey, axis=-1, keepdims=True), 1e-9)
    # Continuous sign flip along each strip
    dots = np.sum(ey[:, 1:] * ey[:, :-1], axis=-1)
    signs = np.cumprod(np.where(dots < 0.0, -1.0, 1.0), axis=1)
    ey[:, 1:] *= signs[..., None]

    rib_v = out[:n_strips * n_pts * 2].reshape(n_strips, n_pts, 2, 3)
    rib_v[:, :, 0, :] = (pts - half_width_m * ey).astype(np.float32)
    rib_v[:, :, 1, :] = (pts + half_width_m * ey).astype(np.float32)
    v_off = n_strips * n_pts * 2

    angles = (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0)
    for seg in range(n_seg):
        pa, pb = 2 * seg, 2 * seg + 1
        for k in range(4):
            a = p_plates[pa] + R_plates[pa] @ anchors[k]
            b = p_plates[pb] + R_plates[pb] @ guides[k]
            v_off = _append_tendon_tube(out, v_off, a, b, tendon_radius_m, angles)

    if q_tendon_deg is not None:
        for seg in range(n_seg):
            pb = 2 * seg + 1
            for k in range(4):
                side = 0 if k < 2 else 1
                h_loc = np.array([-0.01625, 0.028451 if side == 0 else -0.028549, 0.001225], dtype=np.float64)
                theta = math.radians(float(q_tendon_deg[2 * seg + side]))
                phi = -theta if side == 0 else theta
                cp, sp = math.cos(phi), math.sin(phi)
                R_rel = np.array([
                    [0.0, 0.0, 1.0],
                    [sp, cp, 0.0],
                    [-cp, sp, 0.0],
                ], dtype=np.float64)
                tip_sign = -1.0 if float(guides[k, 2]) >= 0.0 else 1.0
                tip_loc = h_loc + R_rel @ np.array([tip_sign * horn_radius_m, 0.0, 0.0025], dtype=np.float64)
                p_guide_w = p_plates[pb] + R_plates[pb] @ guides[k]
                p_tip_w = p_plates[pb] + R_plates[pb] @ tip_loc
                v_off = _append_tendon_tube(out, v_off, p_guide_w, p_tip_w, tendon_radius_m, angles)

    return out


def make_anodized_black_plate_texture(size: int = 1024) -> PbrTextureSet:
    """Deep satin anodized-black brushed metal texture for all 10 SerpWorm CAD plates."""
    S = int(size)
    rng = np.random.default_rng(1408)
    n_streak = _periodic_value_noise(S, period_x=256, period_y=28, rng=rng)
    n_fine = _periodic_fbm(S, base_px=64, base_py=64, octaves=3, rng=rng, persistence=0.55)

    g = 0.86 + 0.24 * n_streak + 0.08 * (n_fine - 0.5)
    albedo = np.stack([
        np.clip(0.032 * g, 0.014, 0.095),
        np.clip(0.035 * g, 0.016, 0.100),
        np.clip(0.041 * g, 0.018, 0.112),
    ], axis=-1).astype(np.float32)
    rough = np.clip(0.34 + 0.09 * n_streak + 0.04 * (n_fine - 0.5), 0.26, 0.48).astype(np.float32)
    metal = np.full((S, S), 0.26, dtype=np.float32)
    height = (0.30 * n_streak + 0.15 * n_fine).astype(np.float32)
    normal = _height_to_normal(height, strength=0.35)
    return PbrTextureSet(
        name='anodized_black',
        albedo=np.ascontiguousarray(albedo, dtype=np.float32),
        roughness=np.ascontiguousarray(rough, dtype=np.float32),
        normal=np.ascontiguousarray(normal, dtype=np.float32),
        metallic=np.ascontiguousarray(metal, dtype=np.float32),
    )


_FRONT_HOLE_HALF_SPECS: list[tuple[float, float, float, float, float, float, float, float, str]] = [
    (0.04811,  0.01710, -0.01650, -0.01350, 0.00275, 0.0026, 0.00305, 0.0022, 'shcs'),
    (0.04428,  0.02633, -0.01650, -0.01350, 0.00275, 0.0026, 0.00305, 0.0022, 'shcs'),
    (0.02375,  0.04686, -0.01650, -0.01350, 0.00275, 0.0026, 0.00305, 0.0022, 'shcs'),
    (0.01451,  0.05069, -0.01650, -0.01350, 0.00275, 0.0026, 0.00305, 0.0022, 'shcs'),
    (0.01451, -0.04553, -0.01650, -0.01350, 0.00275, 0.0026, 0.00305, 0.0022, 'shcs'),
    (0.02375, -0.04170, -0.01650, -0.01350, 0.00275, 0.0026, 0.00305, 0.0022, 'shcs'),
    (0.04428, -0.02117, -0.01650, -0.01350, 0.00275, 0.0026, 0.00305, 0.0022, 'shcs'),
    (0.04811, -0.01193, -0.01650, -0.01350, 0.00275, 0.0026, 0.00305, 0.0022, 'shcs'),
    (0.03627,  0.03735, -0.01650, -0.01350, 0.00275, 0.0026, 0.00305, 0.0022, 'shcs'),
    (0.03627, -0.03219, -0.01650, -0.01150, 0.00275, 0.0026, 0.00305, 0.0022, 'shcs'),
    (0.00865, -0.01721, -0.03000,  0.01000, 0.00225, 0.0022, 0.00260, 0.0018, 'shcs'),
    (0.00865,  0.02209, -0.03000,  0.01000, 0.00225, 0.0022, 0.00260, 0.0018, 'shcs'),
    (0.01700, -0.01142, -0.01950, -0.01350, 0.00380, 0.0032, 0.00420, 0.0027, 'shcs'),
    (0.01700,  0.00258, -0.01950, -0.01350, 0.00380, 0.0032, 0.00420, 0.0027, 'shcs'),
    (0.01700,  0.01658, -0.01950, -0.01350, 0.00380, 0.0032, 0.00420, 0.0027, 'shcs'),
    (0.03013, -0.03600, -0.01650, -0.01350, 0.00240, 0.0014, 0.00240, 0.0014, 'bushing'),
    (0.03013,  0.04117, -0.01650, -0.01350, 0.00240, 0.0014, 0.00240, 0.0014, 'bushing'),
]

_BACK_HOLE_HALF_SPECS: list[tuple[float, float, float, float, float, float, float, float, str]] = [
    (0.04811,  0.01605, -0.00300, 0.00000, 0.00275, 0.0026, 0.00305, 0.0022, 'shcs'),
    (0.04428,  0.02529, -0.00300, 0.00000, 0.00275, 0.0026, 0.00305, 0.0022, 'shcs'),
    (0.02375,  0.04582, -0.00300, 0.00000, 0.00275, 0.0026, 0.00305, 0.0022, 'shcs'),
    (0.01451,  0.04964, -0.00300, 0.00000, 0.00275, 0.0026, 0.00305, 0.0022, 'shcs'),
    (0.01451, -0.04657, -0.00300, 0.00000, 0.00275, 0.0026, 0.00305, 0.0022, 'shcs'),
    (0.02375, -0.04275, -0.00300, 0.00000, 0.00275, 0.0026, 0.00305, 0.0022, 'shcs'),
    (0.04428, -0.02222, -0.00300, 0.00000, 0.00275, 0.0026, 0.00305, 0.0022, 'shcs'),
    (0.04811, -0.01298, -0.00300, 0.00000, 0.00275, 0.0026, 0.00305, 0.0022, 'shcs'),
    (0.03627, -0.03324, -0.00300, 0.00200, 0.00275, 0.0026, 0.00305, 0.0022, 'shcs'),
    (0.03263,  0.03683, -0.00670, 0.00000, 0.00275, 0.0026, 0.00305, 0.0022, 'shcs'),
    (0.01500, -0.03046, -0.02900, 0.00000, 0.00225, 0.0022, 0.00260, 0.0018, 'shcs'),
    (0.01500,  0.03354, -0.02900, 0.00000, 0.00225, 0.0022, 0.00260, 0.0018, 'shcs'),
    (0.03350, -0.01469, -0.00670, 0.00000, 0.00320, 0.0028, 0.00360, 0.0023, 'shcs'),
    (0.02350, -0.01469, -0.00670, 0.00000, 0.00320, 0.0028, 0.00360, 0.0023, 'shcs'),
    (0.02350,  0.03481, -0.00670, 0.00000, 0.00320, 0.0028, 0.00360, 0.0023, 'shcs'),
    (0.03013, -0.03705, -0.00300, 0.00000, 0.00240, 0.0014, 0.00240, 0.0014, 'bushing'),
    (0.03013,  0.04012, -0.00550, 0.00000, 0.00240, 0.0014, 0.00240, 0.0014, 'bushing'),
]


def _append_faceted_x_frustum(
    verts: list[tuple[float, float, float]],
    norms: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
    yc: float,
    zc: float,
    x0: float,
    x1: float,
    r0: float,
    r1: float,
    n_sides: int,
    *,
    cap_x0: bool = False,
    cap_x1: bool = True,
) -> None:
    """Append a crisp flat-faceted X-oriented frustum/cylinder with sharp machined normals."""
    if x1 < x0:
        x0, x1 = x1, x0
        r0, r1 = r1, r0
        cap_x0, cap_x1 = cap_x1, cap_x0
    ang = np.linspace(0.0, 2.0 * math.pi, n_sides, endpoint=False)
    cy = np.cos(ang)
    sz = np.sin(ang)
    dx = max(x1 - x0, 1e-6)
    dr = r0 - r1
    n_len = math.hypot(dx, dr)
    nx_slope = dr / n_len
    nr_slope = dx / n_len

    for k in range(n_sides):
        kn = (k + 1) % n_sides
        y0k, z0k = yc + r0 * float(cy[k]), zc + r0 * float(sz[k])
        y0n, z0n = yc + r0 * float(cy[kn]), zc + r0 * float(sz[kn])
        y1k, z1k = yc + r1 * float(cy[k]), zc + r1 * float(sz[k])
        y1n, z1n = yc + r1 * float(cy[kn]), zc + r1 * float(sz[kn])
        if n_sides <= 6:
            am = float(ang[k]) + math.pi / n_sides
            fn = (nx_slope, nr_slope * math.cos(am), nr_slope * math.sin(am))
            nk = nn = fn
        else:
            nk = (nx_slope, nr_slope * float(cy[k]), nr_slope * float(sz[k]))
            nn = (nx_slope, nr_slope * float(cy[kn]), nr_slope * float(sz[kn]))
        base = len(verts)
        verts.extend([(x0, y0k, z0k), (x0, y0n, z0n), (x1, y1n, z1n), (x1, y1k, z1k)])
        norms.extend([nk, nn, nn, nk])
        faces.append((base, base + 1, base + 2))
        faces.append((base, base + 2, base + 3))

    if cap_x1 and r1 > 1e-6:
        c_idx = len(verts)
        verts.append((x1, yc, zc))
        norms.append((1.0, 0.0, 0.0))
        ring_base = len(verts)
        for k in range(n_sides):
            verts.append((x1, yc + r1 * float(cy[k]), zc + r1 * float(sz[k])))
            norms.append((1.0, 0.0, 0.0))
        for k in range(n_sides):
            kn = (k + 1) % n_sides
            faces.append((c_idx, ring_base + k, ring_base + kn))

    if cap_x0 and r0 > 1e-6:
        c_idx = len(verts)
        verts.append((x0, yc, zc))
        norms.append((-1.0, 0.0, 0.0))
        ring_base = len(verts)
        for k in range(n_sides):
            verts.append((x0, yc + r0 * float(cy[k]), zc + r0 * float(sz[k])))
            norms.append((-1.0, 0.0, 0.0))
        for k in range(n_sides):
            kn = (k + 1) % n_sides
            faces.append((c_idx, ring_base + kn, ring_base + k))


def _build_plate_fasteners_mesh(
    half_specs: list[tuple[float, float, float, float, float, float, float, float, str]],
    *,
    head_on_xlo: bool,
    name: str,
) -> TriangleMeshAsset:
    """Build ONE merged 3D machined 304-stainless fastener mesh covering all 34 bores per plate."""
    verts: list[tuple[float, float, float]] = []
    norms: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []

    for ay, hz, x_lo, x_hi, r_head, h_head, r_nut, h_nut, kind in half_specs:
        for sy in (+ay, -ay):
            if kind == 'bushing':
                _append_faceted_x_frustum(
                    verts, norms, faces, sy, hz, x_lo - h_head, x_lo + 0.0002,
                    0.82 * r_head, r_head, 10, cap_x0=True, cap_x1=False,
                )
                _append_faceted_x_frustum(
                    verts, norms, faces, sy, hz, x_hi - 0.0002, x_hi + h_head,
                    r_head, 0.82 * r_head, 10, cap_x0=False, cap_x1=True,
                )
                continue

            if head_on_xlo:
                w_x0, w_x1 = x_lo - 0.00055, x_lo + 0.0001
                c_x0, c_x1 = x_lo - h_head + 0.00045, w_x0
                b_x0, b_x1 = x_lo - h_head, c_x0
                _append_faceted_x_frustum(
                    verts, norms, faces, sy, hz, w_x0, w_x1, 1.18 * r_head, 1.18 * r_head, 10,
                    cap_x0=True, cap_x1=False,
                )
                _append_faceted_x_frustum(
                    verts, norms, faces, sy, hz, c_x0, c_x1, r_head, r_head, 12, cap_x0=False, cap_x1=False,
                )
                _append_faceted_x_frustum(
                    verts, norms, faces, sy, hz, b_x0, b_x1, 0.78 * r_head, r_head, 12, cap_x0=True, cap_x1=False,
                )
                _append_faceted_x_frustum(
                    verts, norms, faces, sy, hz, x_hi - 0.0001, x_hi + 0.00055, 1.14 * r_nut, 1.14 * r_nut, 10,
                    cap_x0=False, cap_x1=True,
                )
                _append_faceted_x_frustum(
                    verts, norms, faces, sy, hz, x_hi + 0.00055, x_hi + 0.00055 + h_nut, r_nut, 0.96 * r_nut, 6,
                    cap_x0=False, cap_x1=True,
                )
                _append_faceted_x_frustum(
                    verts, norms, faces, sy, hz, x_hi + 0.00055 + h_nut, x_hi + 0.00055 + h_nut + 0.0012,
                    0.54 * r_head, 0.48 * r_head, 8, cap_x0=False, cap_x1=True,
                )
            else:
                w_x0, w_x1 = x_hi - 0.0001, x_hi + 0.00055
                c_x0, c_x1 = w_x1, x_hi + h_head - 0.00045
                b_x0, b_x1 = c_x1, x_hi + h_head
                _append_faceted_x_frustum(
                    verts, norms, faces, sy, hz, w_x0, w_x1, 1.18 * r_head, 1.18 * r_head, 10,
                    cap_x0=False, cap_x1=True,
                )
                _append_faceted_x_frustum(
                    verts, norms, faces, sy, hz, c_x0, c_x1, r_head, r_head, 12, cap_x0=False, cap_x1=False,
                )
                _append_faceted_x_frustum(
                    verts, norms, faces, sy, hz, b_x0, b_x1, r_head, 0.78 * r_head, 12, cap_x0=False, cap_x1=True,
                )
                _append_faceted_x_frustum(
                    verts, norms, faces, sy, hz, x_lo - 0.00055, x_lo + 0.0001, 1.14 * r_nut, 1.14 * r_nut, 10,
                    cap_x0=True, cap_x1=False,
                )
                _append_faceted_x_frustum(
                    verts, norms, faces, sy, hz, x_lo - 0.00055 - h_nut, x_lo - 0.00055, 0.96 * r_nut, r_nut, 6,
                    cap_x0=True, cap_x1=False,
                )
                _append_faceted_x_frustum(
                    verts, norms, faces, sy, hz, x_lo - 0.00055 - h_nut - 0.0012, x_lo - 0.00055 - h_nut,
                    0.48 * r_head, 0.54 * r_head, 8, cap_x0=True, cap_x1=False,
                )

    v_arr = np.asarray(verts, dtype=np.float32)
    n_arr = np.asarray(norms, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int32)
    uv_arr = np.stack([v_arr[:, 1] * 25.0, v_arr[:, 2] * 25.0], axis=-1).astype(np.float32)
    return TriangleMeshAsset(
        name=name,
        vertices=np.ascontiguousarray(v_arr),
        faces=np.ascontiguousarray(f_arr),
        normals=np.ascontiguousarray(n_arr),
        uvs=np.ascontiguousarray(uv_arr),
    )


def _front34_camera_pose(
    xr_plates: np.ndarray,
    z_surf: float,
    travel_dx: float,
    *,
    mode: str = 'closeup',
    look_prev: np.ndarray | None = None,
    n_plates: int = 10,
    is_v2: bool = False,
) -> tuple[tuple[float, float, float], tuple[float, float, float], np.ndarray]:
    """Balanced front-3/4 establishing view centered on full body + LiDAR nose + trailing wake."""
    fwd_sign = -1.0 if travel_dx < 0.0 else +1.0
    com = xr_plates[:int(n_plates), :3].mean(axis=0).astype(np.float64)
    if is_v2:
        if mode == 'video':
            tgt = np.array([com[0] + 0.02 * fwd_sign, com[1], max(z_surf + 0.052, com[2] - 0.022)], dtype=np.float64)
            look = 0.85 * look_prev + 0.15 * tgt if look_prev is not None else tgt
            eye = (float(look[0] + 0.94 * fwd_sign), float(look[1] - 1.26), float(look[2] + 0.66))
        else:
            tgt = np.array([com[0] + 0.02 * fwd_sign, com[1] + 0.01, max(z_surf + 0.055, com[2] - 0.020)], dtype=np.float64)
            look = tgt
            eye = (float(look[0] + 0.82 * fwd_sign), float(look[1] - 1.12), float(look[2] + 0.56))
    elif mode == 'video':
        tgt = np.array([com[0] + 0.01 * fwd_sign, com[1], max(z_surf + 0.058, com[2] - 0.025)], dtype=np.float64)
        look = 0.85 * look_prev + 0.15 * tgt if look_prev is not None else tgt
        eye = (float(look[0] + 0.76 * fwd_sign), float(look[1] - 1.02), float(look[2] + 0.56))
    else:
        tgt = np.array([com[0] + 0.01 * fwd_sign, com[1] + 0.01, max(z_surf + 0.062, com[2] - 0.025)], dtype=np.float64)
        look = tgt
        eye = (float(look[0] + 0.64 * fwd_sign), float(look[1] - 0.86), float(look[2] + 0.48))
    return eye, (float(look[0]), float(look[1]), float(look[2])), look


def _compute_smooth_video_camera_rail(
    x_610: np.ndarray,
    z_surf: float,
    travel_dx: float,
    *,
    n_plates: int = 10,
    is_v2: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-phase Gaussian-smoothed horizontal camera rail with locked height (zero bounce)."""
    fwd_sign = -1.0 if travel_dx < 0.0 else +1.0
    com_xy = x_610[:, :int(n_plates), :2].mean(axis=1).astype(np.float64)
    T_len = int(com_xy.shape[0])
    if T_len >= 3:
        sigma = 8.0
        radius = 24
        offs = np.arange(-radius, radius + 1, dtype=np.float64)
        kern = np.exp(-0.5 * (offs / sigma) ** 2)
        kern /= kern.sum()
        pad_xy = np.pad(com_xy, ((radius, radius), (0, 0)), mode='edge')
        sm_x = np.convolve(pad_xy[:, 0], kern, mode='valid')
        sm_y = np.convolve(pad_xy[:, 1], kern, mode='valid')
    else:
        sm_x, sm_y = com_xy[:, 0], com_xy[:, 1]
    z_look = float(z_surf) + (0.055 if is_v2 else 0.060)
    if is_v2:
        tx = sm_x + 0.02 * fwd_sign
        ty = sm_y
        tz = np.full(T_len, z_look, dtype=np.float64)
        ex = tx + 0.94 * fwd_sign
        ey = ty - 1.26
        ez = tz + 0.66
    else:
        tx = sm_x + 0.01 * fwd_sign
        ty = sm_y
        tz = np.full(T_len, z_look, dtype=np.float64)
        ex = tx + 0.76 * fwd_sign
        ey = ty - 1.02
        ez = tz + 0.56
    eyes = np.stack((ex, ey, ez), axis=-1)
    tgts = np.stack((tx, ty, tz), axis=-1)
    return eyes, tgts


def _append_front_lidar_visuals(
    link_vis: list[LinkVisualSpec],
    mesh_vis: list[MeshVisualSpec],
    m_stainless: PbrMaterial,
    m_servo: PbrMaterial,
    m_cnc_blk: PbrMaterial,
    m_cable: PbrMaterial,
) -> None:
    """Mount compact 3D hemispherical LiDAR & CNC clevis turret on leading head plate p=9 (-X forward)."""
    p_head = 9
    seg = p_head + 1
    m_lidar_body = PbrMaterial((0.068, 0.074, 0.084), metallic=0.82, roughness=0.24)
    m_lidar_glass = PbrMaterial((0.010, 0.016, 0.028), metallic=0.14, roughness=0.04)
    m_bezel = PbrMaterial((0.76, 0.79, 0.84), metallic=0.94, roughness=0.16)
    m_lidar_cap = PbrMaterial((0.032, 0.035, 0.042), metallic=0.45, roughness=0.32)
    m_led_teal = PbrMaterial((0.04, 0.90, 0.78), metallic=0.0, roughness=0.20, emissive=1.6)

    # 1. CNC forward nose clamp straddling p=9 clevis (x in [-0.068, -0.003], y in [-0.010, +0.010])
    for sy in (-0.014, +0.014):
        link_vis.append(
            LinkVisualSpec.box(p_head, (-0.042, sy, +0.004), (0.025, 0.0035, 0.015), m_cnc_blk, seg_id=seg)
        )
    for bx in (-0.056, -0.026):
        for bz in (-0.004, +0.012):
            link_vis.append(
                LinkVisualSpec.cylinder(p_head, (bx, 0.0, bz), 0.0026, 0.0195, m_stainless, axis='y', seg_id=seg)
            )

    riser_mesh = make_beveled_box_mesh((0.020, 0.017, 0.009), bevel=0.0022, segments=2, name='lidar_riser')
    mesh_vis.append(
        MeshVisualSpec.for_body(p_head, riser_mesh, m_cnc_blk, local_pos=(-0.066, 0.0, +0.013), seg_id=seg)
    )

    pedestal_mesh = make_lathe_mesh(
        [
            (0.0, 0.0), (0.0335, 0.0), (0.0355, 0.0018),
            (0.0355, 0.0055), (0.0340, 0.0070), (0.0, 0.0070),
        ],
        radial_segs=48, name='lidar_pedestal',
    )
    mesh_vis.append(
        MeshVisualSpec.for_body(p_head, pedestal_mesh, m_cnc_blk, local_pos=(-0.072, 0.0, +0.018), seg_id=seg)
    )

    # Twin diagonal CNC bracing struts to upper disc shoulder
    for sy_a, sy_b in ((-0.022, -0.025), (+0.022, +0.025)):
        pa = (-0.004, sy_a, +0.041)
        pb = (-0.056, sy_b, +0.021)
        link_vis.append(LinkVisualSpec.capsule(p_head, pa, pb, 0.0030, m_cnc_blk, seg_id=seg))
        link_vis.append(LinkVisualSpec.cylinder(p_head, pa, 0.0032, 0.0038, m_stainless, axis='x', seg_id=seg))
        link_vis.append(LinkVisualSpec.cylinder(p_head, pb, 0.0032, 0.0024, m_stainless, axis='z', seg_id=seg))

    # Protective forward brush/impact tubular guard ring at z = +0.019
    guard_pts = [
        (-0.072, -0.034, +0.019),
        (-0.102, -0.026, +0.019),
        (-0.111,  0.000, +0.019),
        (-0.102, +0.026, +0.019),
        (-0.072, +0.034, +0.019),
    ]
    for g0, g1 in zip(guard_pts[:-1], guard_pts[1:]):
        link_vis.append(LinkVisualSpec.capsule(p_head, g0, g1, 0.0026, m_servo, seg_id=seg))
    for gp in guard_pts[1:-1]:
        link_vis.append(LinkVisualSpec.sphere(p_head, gp, 0.0026, m_servo, seg_id=seg))

    # 2. 3D Hemispherical LiDAR Sensor (O 62 mm x H 60.5 mm at (-0.072, 0, +0.025))
    lidar_origin = (-0.072, 0.0, +0.025)
    heatsink_mesh = make_lathe_mesh(
        [
            (0.0, 0.0), (0.0338, 0.0), (0.0338, 0.0032), (0.0305, 0.0038),
            (0.0305, 0.0052), (0.0328, 0.0056), (0.0328, 0.0074), (0.0305, 0.0078),
            (0.0305, 0.0092), (0.0328, 0.0096), (0.0328, 0.0114), (0.0305, 0.0118),
            (0.0305, 0.0132), (0.0328, 0.0136), (0.0328, 0.0154), (0.0305, 0.0158),
            (0.0305, 0.0172), (0.0328, 0.0176), (0.0328, 0.0190), (0.0260, 0.0190),
            (0.0, 0.0190),
        ],
        radial_segs=48, name='lidar_heatsink',
    )
    bezel_lo_mesh = make_lathe_mesh(
        [
            (0.0270, 0.0190), (0.0314, 0.0190), (0.0318, 0.0202),
            (0.0314, 0.0215), (0.0270, 0.0215), (0.0270, 0.0190),
        ],
        radial_segs=48, name='lidar_bezel_lo',
    )
    glass_mesh = make_lathe_mesh(
        [
            (0.0260, 0.0215), (0.0308, 0.0215), (0.0304, 0.0340),
            (0.0298, 0.0465), (0.0260, 0.0465), (0.0260, 0.0215),
        ],
        radial_segs=48, name='lidar_glass',
    )
    bezel_hi_mesh = make_lathe_mesh(
        [
            (0.0260, 0.0465), (0.0304, 0.0465), (0.0308, 0.0478),
            (0.0302, 0.0490), (0.0260, 0.0490), (0.0260, 0.0465),
        ],
        radial_segs=48, name='lidar_bezel_hi',
    )
    cap_mesh = make_lathe_mesh(
        [
            (0.0, 0.0490), (0.0300, 0.0490), (0.0300, 0.0525),
            (0.0276, 0.0565), (0.0215, 0.0600), (0.0160, 0.0605), (0.0, 0.0605),
        ],
        radial_segs=48, name='lidar_cap',
    )
    for asset, mat in (
        (heatsink_mesh, m_lidar_body),
        (bezel_lo_mesh, m_bezel),
        (glass_mesh, m_lidar_glass),
        (bezel_hi_mesh, m_bezel),
        (cap_mesh, m_lidar_cap),
    ):
        mesh_vis.append(MeshVisualSpec.for_body(p_head, asset, mat, local_pos=lidar_origin, seg_id=seg))

    # 4 base M3 flange bolts + 4 recessed top M2.5 cap screws + teal status LED
    for ang in (0.7854, 2.3562, -2.3562, -0.7854):
        ca, sa = math.cos(ang), math.sin(ang)
        link_vis.append(
            LinkVisualSpec.cylinder(
                p_head, (-0.072 + 0.0322 * ca, 0.0322 * sa, +0.0285),
                0.0019, 0.0020, m_stainless, axis='z', seg_id=seg,
            )
        )
        link_vis.append(
            LinkVisualSpec.cylinder(
                p_head, (-0.072 + 0.0185 * ca, 0.0185 * sa, +0.0853),
                0.0016, 0.0009, m_stainless, axis='z', seg_id=seg,
            )
        )
    link_vis.append(
        LinkVisualSpec.sphere(p_head, (-0.072 - 0.0226, -0.0226, +0.0452), 0.0022, m_led_teal, seg_id=seg)
    )

    # Rear M12 aviation connector & strain-relieved harness routing cleanly into head disc p=9
    link_vis.append(
        LinkVisualSpec.cylinder(p_head, (-0.039, -0.010, +0.034), 0.0044, 0.0060, m_stainless, axis='x', seg_id=seg)
    )
    c_pts = [(-0.034, -0.010, +0.034), (-0.018, -0.012, +0.032), (-0.002, -0.012, +0.026)]
    for c0, c1 in zip(c_pts[:-1], c_pts[1:]):
        link_vis.append(LinkVisualSpec.capsule(p_head, c0, c1, 0.0026, m_cable, seg_id=seg))
    link_vis.append(LinkVisualSpec.sphere(p_head, c_pts[1], 0.0026, m_cable, seg_id=seg))


def _append_battery_system_visuals(
    link_vis: list[LinkVisualSpec],
    mesh_vis: list[MeshVisualSpec],
    m_stainless: PbrMaterial,
    m_cnc_blk: PbrMaterial,
    m_cable: PbrMaterial,
) -> None:
    """Mount 3x distributed low-CG under-chassis 3S battery pods (p=0,2,4) + tail PDU/BMS (p=0)."""
    m_bat_cell = PbrMaterial((0.055, 0.060, 0.072), metallic=0.14, roughness=0.46)
    m_bat_accent = PbrMaterial((0.88, 0.56, 0.05), metallic=0.08, roughness=0.38)
    m_xt60 = PbrMaterial((0.92, 0.68, 0.06), metallic=0.05, roughness=0.35)
    m_led_red = PbrMaterial((0.76, 0.09, 0.08), metallic=0.05, roughness=0.42)
    m_led_green = PbrMaterial((0.08, 0.88, 0.25), metallic=0.0, roughness=0.20, emissive=1.4)
    m_kill = PbrMaterial((0.72, 0.07, 0.06), metallic=0.25, roughness=0.32)

    pack_mesh = make_beveled_box_mesh((0.016, 0.033, 0.012), bevel=0.0025, segments=2, name='battery_pack_3s')
    for p in (0, 2, 4):
        seg = p + 1
        # Hardcase 3S pack suspended cleanly under the yaw-bay bridge (unoccluded in 3/4 view)
        mesh_vis.append(
            MeshVisualSpec.for_body(p, pack_mesh, m_bat_cell, local_pos=(+0.016, 0.0, -0.071), seg_id=seg)
        )
        link_vis.append(
            LinkVisualSpec.box(p, (+0.016, 0.0, -0.071), (0.0166, 0.024, 0.0032), m_bat_accent, seg_id=seg)
        )
        # Upper CNC bridge anchored into front2_Link lower leg shoulders (|y| in [0.042, 0.055])
        link_vis.append(
            LinkVisualSpec.box(p, (+0.001, 0.0, -0.0555), (0.0170, 0.047, 0.0026), m_cnc_blk, seg_id=seg)
        )
        for sy in (-0.045, +0.045):
            link_vis.append(
                LinkVisualSpec.cylinder(p, (-0.014, sy, -0.0555), 0.0028, 0.0042, m_stainless, axis='x', seg_id=seg)
            )
        # Twin machined aluminum U-straps & bottom skid rails + corner fasteners
        for sy in (-0.020, +0.020):
            link_vis.append(
                LinkVisualSpec.box(p, (+0.016, sy, -0.0840), (0.0185, 0.0024, 0.0018), m_cnc_blk, seg_id=seg)
            )
            for sx in (0.000, +0.032):
                link_vis.append(
                    LinkVisualSpec.box(p, (sx, sy, -0.070), (0.0016, 0.0024, 0.0145), m_cnc_blk, seg_id=seg)
                )
                link_vis.append(
                    LinkVisualSpec.cylinder(p, (sx, sy, -0.0832), 0.0017, 0.0026, m_stainless, axis='z', seg_id=seg)
                )
        # Camera-facing yellow XT60 plug + braided twin power leads up into spine
        link_vis.append(
            LinkVisualSpec.box(p, (+0.016, -0.0362, -0.070), (0.0052, 0.0040, 0.0046), m_xt60, seg_id=seg)
        )
        link_vis.append(
            LinkVisualSpec.capsule(p, (+0.018, -0.034, -0.065), (-0.006, -0.029, -0.040), 0.0017, m_led_red, seg_id=seg)
        )
        link_vis.append(
            LinkVisualSpec.capsule(p, (+0.014, -0.034, -0.065), (-0.006, -0.025, -0.040), 0.0017, m_cable, seg_id=seg)
        )

    # Tail BMS / Power Distribution & Cut-off Switch on empty rear face (+X) of p=0
    pdu_mesh = make_beveled_box_mesh((0.015, 0.027, 0.022), bevel=0.0025, segments=2, name='tail_pdu_box')
    mesh_vis.append(
        MeshVisualSpec.for_body(0, pdu_mesh, m_cnc_blk, local_pos=(+0.012, 0.0, +0.002), seg_id=1)
    )
    for py in (-0.021, +0.021):
        for pz in (-0.014, +0.018):
            link_vis.append(
                LinkVisualSpec.cylinder(0, (+0.0275, py, pz), 0.0017, 0.0012, m_stainless, axis='x', seg_id=1)
            )
    for lx in (+0.008, +0.014, +0.020):
        link_vis.append(LinkVisualSpec.sphere(0, (lx, -0.0272, +0.014), 0.0016, m_led_green, seg_id=1))
    link_vis.append(
        LinkVisualSpec.cylinder(0, (+0.008, -0.0274, -0.002), 0.0052, 0.0022, m_kill, axis='y', seg_id=1)
    )
    link_vis.append(
        LinkVisualSpec.capsule(0, (+0.015, -0.018, -0.018), (+0.016, -0.024, -0.058), 0.0024, m_cable, seg_id=1)
    )


def build_serpworm_black_bolted_visuals(
    mounts: np.ndarray,
    atlas: TextureAtlas,
) -> tuple[list[LinkVisualSpec], list[MeshVisualSpec]]:
    """Build sleek satin-black SerpWorm CAD plates, servos, front LiDAR & distributed battery pods."""
    blk_tid = atlas.texture_id('anodized_black')
    rub_tid = atlas.texture_id('matte_rubber')

    front_mesh = load_binary_stl(MESH_DIR / 'front2_Link.STL', name='plate_front_blk')
    back_mesh = load_binary_stl(MESH_DIR / 'back2_Link.STL', name='plate_back_blk')
    wheel_mesh = load_binary_stl(MESH_DIR / 'w2-1_Link.STL', name='wheel_mesh_4t')
    front_bolts_mesh = _build_plate_fasteners_mesh(
        _FRONT_HOLE_HALF_SPECS, head_on_xlo=True, name='front_plate_bolts',
    )
    back_bolts_mesh = _build_plate_fasteners_mesh(
        _BACK_HOLE_HALF_SPECS, head_on_xlo=False, name='back_plate_bolts',
    )

    m_front = PbrMaterial((1.0, 1.0, 1.0), metallic=0.26, roughness=0.36).with_texture(
        blk_tid, uv_scale=(1.6, 1.6), normal_strength=0.45, albedo_tint=(1.0, 1.0, 1.0),
    )
    m_back = PbrMaterial((0.88, 0.88, 0.92), metallic=0.26, roughness=0.38).with_texture(
        blk_tid, uv_scale=(1.6, 1.6), normal_strength=0.40, albedo_tint=(0.88, 0.88, 0.92),
    )
    m_wheel = PbrMaterial((0.14, 0.15, 0.16), metallic=0.0, roughness=0.82).with_texture(
        rub_tid, uv_scale=(3.0, 3.0), normal_strength=0.85, albedo_tint=(0.14, 0.15, 0.16),
    )
    m_servo = PbrMaterial((0.070, 0.074, 0.084), metallic=0.58, roughness=0.28)
    m_strut = PbrMaterial((0.042, 0.045, 0.052), metallic=0.34, roughness=0.36)
    m_bearing = PbrMaterial((0.78, 0.80, 0.84), metallic=0.92, roughness=0.14)
    m_stainless = PbrMaterial((0.87, 0.89, 0.92), metallic=0.95, roughness=0.14)
    m_cnc_blk = PbrMaterial((0.046, 0.050, 0.058), metallic=0.68, roughness=0.30)
    m_cable = PbrMaterial((0.025, 0.026, 0.028), metallic=0.05, roughness=0.72)

    link_vis: list[LinkVisualSpec] = []
    mesh_vis: list[MeshVisualSpec] = []

    for p in range(10):
        seg = p + 1
        is_front = (p % 2 == 0)
        mesh_vis.append(
            MeshVisualSpec.for_body(
                p, front_mesh if is_front else back_mesh,
                m_front if is_front else m_back,
                seg_id=seg,
            )
        )
        mesh_vis.append(
            MeshVisualSpec.for_body(
                p, front_bolts_mesh if is_front else back_bolts_mesh,
                m_stainless,
                seg_id=seg,
            )
        )
        if not is_front:
            for sy in (+0.0285, -0.0285):
                link_vis.append(
                    LinkVisualSpec.box(p, (0.018, sy, 0.0), (0.017, 0.0102, 0.0088), m_servo, seg_id=seg)
                )
        elif p > 0:
            link_vis.append(
                LinkVisualSpec.box(p, (0.004, 0.0, -0.003), (0.015, 0.0098, 0.0088), m_servo, seg_id=seg)
            )
        for s in range(2):
            mx, my, mz = (float(c) for c in mounts[p, s])
            strut_top = -0.064
            strut_mid_z = 0.5 * (strut_top + mz)
            strut_half = max(0.005, 0.5 * abs(strut_top - mz))
            link_vis.append(
                LinkVisualSpec.box(p, (mx, my, strut_mid_z), (0.005, 0.0035, strut_half), m_strut, seg_id=seg)
            )
            mesh_vis.append(
                MeshVisualSpec.for_body(p, wheel_mesh, m_wheel, local_pos=(mx, my, mz), seg_id=seg)
            )
            link_vis.append(
                LinkVisualSpec.cylinder(p, (mx, my, mz), 0.0085, 0.0086, m_bearing, axis='y', seg_id=seg)
            )
            y_out = my + (0.0098 if my >= 0.0 else -0.0098)
            y_in = my - (0.0096 if my >= 0.0 else -0.0096)
            link_vis.append(
                LinkVisualSpec.cylinder(p, (mx, y_out, mz), 0.0038, 0.0020, m_stainless, axis='y', seg_id=seg)
            )
            link_vis.append(
                LinkVisualSpec.cylinder(p, (mx, y_in, mz), 0.0040, 0.0018, m_stainless, axis='y', seg_id=seg)
            )
            link_vis.append(
                LinkVisualSpec.cylinder(p, (mx, my, -0.0615), 0.0019, 0.0053, m_stainless, axis='x', seg_id=seg)
            )

    _append_front_lidar_visuals(link_vis, mesh_vis, m_stainless, m_servo, m_cnc_blk, m_cable)
    _append_battery_system_visuals(link_vis, mesh_vis, m_stainless, m_cnc_blk, m_cable)
    return link_vis, mesh_vis


def build_integrated_head_v2_visuals(
    manifest_path: Path,
    atlas: TextureAtlas,
    *,
    animate_horns: bool = False,
) -> tuple[list[LinkVisualSpec], list[MeshVisualSpec]]:
    """Build exact 6-segment, 12-plate, 12-wheel integrated-head CAD meshes from ``manifest.json``."""
    v2_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))

    blk_tid = atlas.texture_id('anodized_black')
    rub_tid = atlas.texture_id('matte_rubber')

    roles: dict[str, PbrMaterial] = {
        'plate_blk': PbrMaterial((1.0, 1.0, 1.0), metallic=0.28, roughness=0.35).with_texture(
            blk_tid, uv_scale=(1.6, 1.6), normal_strength=0.45, albedo_tint=(1.0, 1.0, 1.0),
        ),
        'carbon_fiber': PbrMaterial((0.70, 0.72, 0.78), metallic=0.18, roughness=0.40).with_texture(
            blk_tid, uv_scale=(2.2, 2.2), normal_strength=0.55, albedo_tint=(0.70, 0.72, 0.78),
        ),
        'servo_violet': PbrMaterial((0.11, 0.08, 0.16), metallic=0.55, roughness=0.28),
        'alu_silver': PbrMaterial((0.76, 0.79, 0.83), metallic=0.90, roughness=0.22),
        'brass': PbrMaterial((0.82, 0.62, 0.22), metallic=0.92, roughness=0.20),
        'stainless': PbrMaterial((0.84, 0.86, 0.90), metallic=0.94, roughness=0.16),
        'rubber': PbrMaterial((0.14, 0.15, 0.16), metallic=0.0, roughness=0.82).with_texture(
            rub_tid, uv_scale=(3.0, 3.0), normal_strength=0.85, albedo_tint=(0.14, 0.15, 0.16),
        ),
        'battery': PbrMaterial((0.06, 0.08, 0.11), metallic=0.10, roughness=0.42),
        'strap': PbrMaterial((0.03, 0.032, 0.036), metallic=0.02, roughness=0.78),
        'pcb_rdk': PbrMaterial((0.05, 0.16, 0.11), metallic=0.22, roughness=0.38),
        'mid360_body': PbrMaterial((0.58, 0.61, 0.66), metallic=0.82, roughness=0.24),
        'mid360_dome': PbrMaterial((0.015, 0.022, 0.034), metallic=0.16, roughness=0.05),
        'pa12_nylon': PbrMaterial((0.068, 0.072, 0.078), metallic=0.04, roughness=0.62),
        'spacer_blk': PbrMaterial((0.045, 0.048, 0.054), metallic=0.35, roughness=0.42),
        'cy15a_housing': PbrMaterial((0.78, 0.81, 0.85), metallic=0.92, roughness=0.22),
        'cy15a_ball': PbrMaterial((0.92, 0.94, 0.97), metallic=0.98, roughness=0.06),
    }

    mesh_cache: dict[str, TriangleMeshAsset] = {}

    def _get_mesh(stl_name: str) -> TriangleMeshAsset:
        if stl_name not in mesh_cache:
            full_path = str((v2_dir / stl_name).resolve())
            ck = (full_path, 1e-5)
            if ck not in _V2_STL_CACHE:
                _V2_STL_CACHE[ck] = load_binary_stl(v2_dir / stl_name, weld_tol=1e-5, name=Path(stl_name).stem)
            mesh_cache[stl_name] = _V2_STL_CACHE[ck]
        return mesh_cache[stl_name]

    mesh_vis: list[MeshVisualSpec] = []
    link_vis: list[LinkVisualSpec] = []

    wheel_body_base = 36 if animate_horns else 24

    def _emit_list(
        body_id: int,
        items: list[dict[str, Any]],
        seg_id: int,
        *,
        skip_single_horns: bool = False,
        skip_dual_horns: bool = False,
        skip_wheels: bool = False,
    ) -> None:
        for item in items:
            if skip_single_horns and item['stl'] == 'horn_single.stl':
                continue
            if skip_dual_horns and item['stl'] == 'horn_dual_25t.stl':
                continue
            if skip_wheels and item['stl'] == 'wheel.stl':
                continue
            mat = roles[item['role']]
            mesh_vis.append(
                MeshVisualSpec.for_body(
                    body_id,
                    _get_mesh(item['stl']),
                    mat,
                    local_pos=tuple(float(c) for c in item['pos']),
                    local_quat=tuple(float(c) for c in item['quat']),
                    seg_id=seg_id,
                )
            )

    inter_gap_m = float(manifest.get('inter_gap_m', 0.0745))
    dual_horn_items = [it for it in manifest['plate_even_parts'] if it['stl'] == 'horn_dual_25t.stl']
    n_plates = int(manifest.get('num_plates', 12))
    n_segs = int(manifest.get('num_segments', 6))
    for p in range(n_plates):
        seg = p + 1
        if p == 0:
            _emit_list(0, manifest['plate_even_tail_parts'], seg)
            _emit_list(0, manifest['tail_parts'], seg)
        elif p % 2 == 0:
            _emit_list(p, manifest['plate_even_parts'], seg, skip_dual_horns=True)
        elif p < n_plates - 1:
            _emit_list(p, manifest['plate_odd_parts'], seg, skip_single_horns=animate_horns)
            for h_it in dual_horn_items:
                hp = h_it['pos']
                mesh_vis.append(
                    MeshVisualSpec.for_body(
                        p,
                        _get_mesh(h_it['stl']),
                        roles[h_it['role']],
                        local_pos=(float(hp[0]) - inter_gap_m, float(hp[1]), float(hp[2])),
                        local_quat=tuple(float(c) for c in h_it['quat']),
                        seg_id=seg,
                    )
                )
        else:
            _emit_list(p, manifest['plate_odd_head_parts'], seg, skip_single_horns=animate_horns)
            _emit_list(p, manifest['head_parts'], seg)

    wheel_mesh = _get_mesh('wheel.stl')
    for s in range(n_segs):
        _emit_list(12 + 2 * s, manifest['wheel_hub_left'], 100 + 2 * s + 1, skip_wheels=True)
        _emit_list(12 + 2 * s + 1, manifest['wheel_hub_right'], 100 + 2 * s + 2, skip_wheels=True)
        mesh_vis.append(
            MeshVisualSpec.for_body(
                wheel_body_base + 2 * s,
                wheel_mesh,
                roles['rubber'],
                local_pos=(0.0, 0.0, 0.0),
                local_quat=(0.0, 0.0, 0.0, 1.0),
                seg_id=100 + 2 * s + 1,
            )
        )
        mesh_vis.append(
            MeshVisualSpec.for_body(
                wheel_body_base + 2 * s + 1,
                wheel_mesh,
                roles['rubber'],
                local_pos=(0.0, 0.0, 0.0),
                local_quat=(0.0, 0.0, 0.0, 1.0),
                seg_id=100 + 2 * s + 2,
            )
        )

    if animate_horns:
        horn_mesh = _get_mesh('horn_single.stl')
        for s in range(n_segs):
            for side in range(2):
                mesh_vis.append(
                    MeshVisualSpec.for_body(
                        24 + 2 * s + side,
                        horn_mesh,
                        roles['alu_silver'],
                        local_pos=(0.0, 0.0, 0.0),
                        local_quat=(0.0, 0.0, 0.0, 1.0),
                        seg_id=200 + 2 * s + side + 1,
                    )
                )

    return link_vis, mesh_vis


def _make_robot_visuals_and_deform_setup(
    robot: str,
    data: Any,
    mounts: np.ndarray,
    strip_nodes: np.ndarray,
    transforms: np.ndarray,
    anchors: np.ndarray,
    guides: np.ndarray,
    atlas: TextureAtlas,
) -> dict[str, Any]:
    """Resolve v1 vs integrated_head_v2 visual builders, ribbon topology & body-pose packer."""
    model_tag = str(data['robot_model']) if 'robot_model' in data else 'v1'
    if robot == 'integrated_head_v2':
        is_v2 = True
    elif robot == 'auto' and model_tag == 'integrated_head_v2':
        is_v2 = True
    else:
        is_v2 = False
    if is_v2:
        if 'q_tendon' in data:
            q_tendon_arr = np.asarray(data['q_tendon'], dtype=np.float32)
        elif 'servo_angles' in data:
            q_tendon_arr = np.degrees(np.asarray(data['servo_angles'], dtype=np.float32)).astype(np.float32)
        else:
            q_tendon_arr = None
    else:
        q_tendon_arr = None

    wheel_spin_poses: np.ndarray | None = None
    wheel_body_base = 36
    if is_v2:
        n_plates = int(np.asarray(data['num_plates']).item()) if 'num_plates' in data else 12
        n_segments = n_plates // 2
        animate_horns = q_tendon_arr is not None
        wheel_body_base = 36 if animate_horns else 24
        n_bodies = 48 if animate_horns else 36
        wheel_poses = np.asarray(data['wheel_poses'], dtype=np.float32) if 'wheel_poses' in data else None
        assert wheel_poses is not None and wheel_poses.shape[1] == 12, 'v2 trajectory must contain wheel_poses [T, 12, 7]'
        manifest_v2 = json.loads(V2_MANIFEST_PATH.read_text(encoding='utf-8'))
        wheel_r_v2 = float(manifest_v2.get('wheel_radius_m', 0.0115))
        w_loc_pos = []
        w_loc_quat = []
        for hub_key in ('wheel_hub_left', 'wheel_hub_right'):
            w_item = next(it for it in manifest_v2[hub_key] if it['stl'] == 'wheel.stl')
            w_loc_pos.append(np.asarray(w_item['pos'], dtype=np.float64))
            q_it = np.asarray(w_item['quat'], dtype=np.float64)
            w_loc_quat.append(q_it / max(float(np.linalg.norm(q_it)), 1e-9))
        T_w = int(wheel_poses.shape[0])
        wheel_spin_poses = np.empty((T_w, 12, 7), dtype=np.float32)
        theta_w = np.zeros(12, dtype=np.float64)
        for fi_w in range(T_w):
            R_hubs = _quat_xyzw_to_mat_batch(wheel_poses[fi_w, :, 3:7])
            for k in range(12):
                R_h = R_hubs[k]
                if fi_w > 0:
                    dp = (wheel_poses[fi_w, k, :3] - wheel_poses[fi_w - 1, k, :3]).astype(np.float64)
                    ds_fwd = float(np.dot(dp, -R_h[:, 0]))
                    theta_w[k] -= max(ds_fwd, 0.0) / wheel_r_v2
                side = k & 1
                p_hub = wheel_poses[fi_w, k, :3].astype(np.float64)
                q_hub = wheel_poses[fi_w, k, 3:7].astype(np.float64)
                q_hub = q_hub / max(float(np.linalg.norm(q_hub)), 1e-9)
                q_spin = np.array([0.0, 0.0, math.sin(0.5 * theta_w[k]), math.cos(0.5 * theta_w[k])], dtype=np.float64)
                wheel_spin_poses[fi_w, k, :3] = (p_hub + R_h @ w_loc_pos[side]).astype(np.float32)
                wheel_spin_poses[fi_w, k, 3:7] = _quat_mul_xyzw(_quat_mul_xyzw(q_hub, w_loc_quat[side]), q_spin)
        link_vis, mesh_vis = build_integrated_head_v2_visuals(
            V2_MANIFEST_PATH, atlas, animate_horns=animate_horns,
        )
        half_w = 0.0100
    else:
        n_plates = 10
        n_segments = 5
        animate_horns = False
        n_bodies = 10
        wheel_poses = None
        link_vis, mesh_vis = build_serpworm_black_bolted_visuals(mounts, atlas)
        half_w = 0.0102

    n_strips, n_nodes_per_strip = strip_nodes.shape
    n_tendons_topo = (8 * n_segments) if animate_horns else (4 * n_segments)
    rib_faces, rib_uvs = _build_clean_ribbons_and_tendons_topology_n(
        n_strips=int(n_strips),
        n_nodes_per_strip=int(n_nodes_per_strip),
        n_tendons=n_tendons_topo,
    )

    s45 = math.sqrt(0.5)

    def _fill_body_t(body_t: torch.Tensor, xr: np.ndarray, fi: int) -> None:
        if is_v2:
            assert wheel_poses is not None
            body_t[0, :n_plates].copy_(torch.from_numpy(xr[:n_plates]))
            body_t[0, n_plates:24].copy_(torch.from_numpy(wheel_poses[fi]))
            if animate_horns and q_tendon_arr is not None:
                p_pl = xr[:n_plates, :3].astype(np.float64)
                R_pl = _quat_xyzw_to_mat_batch(xr[:n_plates, 3:7])
                q_ten = q_tendon_arr[fi]
                horn_poses = np.empty((12, 7), dtype=np.float32)
                for s in range(n_segments):
                    pb = 2 * s + 1
                    q_pb = xr[pb, 3:7].astype(np.float64)
                    for side in range(2):
                        h_loc = np.array(
                            [-0.01625, 0.028451 if side == 0 else -0.028549, 0.001225],
                            dtype=np.float64,
                        )
                        theta = math.radians(float(q_ten[2 * s + side]))
                        phi = -theta if side == 0 else theta
                        sz, cz = math.sin(0.5 * phi), math.cos(0.5 * phi)
                        q_rel = np.array([s45 * sz, s45 * cz, s45 * sz, s45 * cz], dtype=np.float64)
                        idx = 2 * s + side
                        horn_poses[idx, :3] = (p_pl[pb] + R_pl[pb] @ h_loc).astype(np.float32)
                        horn_poses[idx, 3:7] = _quat_mul_xyzw(q_pb, q_rel)
                body_t[0, 24:36].copy_(torch.from_numpy(horn_poses))
            if wheel_spin_poses is not None:
                body_t[0, wheel_body_base:wheel_body_base + 12].copy_(torch.from_numpy(wheel_spin_poses[fi]))
        else:
            body_t[0].copy_(torch.from_numpy(xr[:n_plates]))

    def _eval_ribs(xr: np.ndarray, fi: int = 0) -> np.ndarray:
        qt_fi = q_tendon_arr[fi] if (animate_horns and q_tendon_arr is not None) else None
        return _compute_ribbons_and_tendons_verts_n(
            xr, strip_nodes, transforms, anchors, guides,
            n_segments=n_segments,
            half_width_m=half_w,
            tendon_radius_m=0.0017 if qt_fi is not None else 0.0014,
            q_tendon_deg=qt_fi,
        )

    return {
        'is_v2': is_v2,
        'n_plates': n_plates,
        'n_segments': n_segments,
        'n_bodies': n_bodies,
        'link_vis': link_vis,
        'mesh_vis': mesh_vis,
        'rib_faces': rib_faces,
        'rib_uvs': rib_uvs,
        'fill_body_t': _fill_body_t,
        'eval_ribs': _eval_ribs,
    }


# ---------------------------------------------------------------------------
# Bespoke Multi-Material Textures (Black-Oxide 65Mn Steel + 4 Realistic Grounds)
# ---------------------------------------------------------------------------
def _fill_tendon_and_steel_bands(
    albedo: np.ndarray,
    rough: np.ndarray,
    metal: np.ndarray,
    height: np.ndarray,
    uu: np.ndarray,
    vv: np.ndarray,
    n_streak: np.ndarray,
    g_soft: np.ndarray,
) -> None:
    """Populate Band 0 (braided silver pull cables) and Band 1 (black-oxide 65Mn spring steel)."""
    m0 = uu < 0.075
    braid = 0.5 + 0.5 * np.sin((uu * 110.0 + vv * 110.0) * math.pi)
    albedo[m0] = np.stack([
        0.68 + 0.16 * braid[m0], 0.72 + 0.16 * braid[m0], 0.78 + 0.14 * braid[m0],
    ], axis=-1)
    rough[m0] = 0.36
    metal[m0] = 0.42
    height[m0] = 0.25 * braid[m0]

    # Deep black-oxide / carbon-black tempered 65Mn spring steel
    m1 = (uu >= 0.075) & (uu < 0.265)
    steel_g = 0.86 + 0.24 * n_streak[m1] + 0.16 * g_soft[m1]
    albedo[m1] = np.stack([
        np.clip(0.030 * steel_g, 0.0, 1.0),
        np.clip(0.033 * steel_g, 0.0, 1.0),
        np.clip(0.040 * steel_g, 0.0, 1.0),
    ], axis=-1)
    rough[m1] = np.clip(0.22 + 0.08 * n_streak[m1], 0.17, 0.34)
    metal[m1] = 0.78
    height[m1] = 0.12 * n_streak[m1]


def make_serpworm_sand_4t_multimat_texture(size: int = 1024) -> PbrTextureSet:
    """Black-oxide 65Mn steel bands + natural dry quartz desert dune sand."""
    S = int(size)
    rng = np.random.default_rng(1709)
    n_dune = _periodic_value_noise(S, period_x=24, period_y=24, rng=rng) - 0.5
    n_fine = _periodic_fbm(S, base_px=64, base_py=64, octaves=3, rng=rng, persistence=0.55)
    n_streak = _periodic_value_noise(S, period_x=128, period_y=12, rng=rng)
    g_micro = rng.normal(0.0, 1.0, size=(S, S)).astype(np.float32)
    g_soft = np.clip(g_micro, -2.2, 2.2) * 0.040
    glint_mask = rng.random((S, S), dtype=np.float32) > 0.945
    dark_quartz = rng.random((S, S), dtype=np.float32) < 0.030

    u = (np.arange(S, dtype=np.float32) + 0.5) / float(S)
    v = (np.arange(S, dtype=np.float32) + 0.5) / float(S)
    uu, vv = np.meshgrid(u, v, indexing='xy')

    albedo = np.zeros((S, S, 3), dtype=np.float32)
    rough = np.full((S, S), 0.88, dtype=np.float32)
    metal = np.zeros((S, S), dtype=np.float32)
    height = np.zeros((S, S), dtype=np.float32)
    _fill_tendon_and_steel_bands(albedo, rough, metal, height, uu, vv, n_streak, g_soft)

    m2 = uu >= 0.265
    c_comp = np.clip((uu[m2] - 0.665) / 0.315, 0.0, 1.0)
    r_base = 0.68 - 0.16 * c_comp
    g_base = 0.46 - 0.12 * c_comp
    b_base = 0.21 - 0.06 * c_comp
    grain_mod = 0.96 + 0.08 * (n_fine[m2] - 0.5) + g_soft[m2] - 0.16 * dark_quartz[m2]
    warm_tint = 1.0 + 0.30 * g_soft[m2]
    albedo[m2] = np.stack([
        np.clip(r_base * grain_mod * warm_tint, 0.04, 0.94),
        np.clip(g_base * grain_mod, 0.04, 0.88),
        np.clip(b_base * grain_mod * (2.0 - warm_tint), 0.02, 0.78),
    ], axis=-1)
    r_sand = np.clip(0.90 - 0.08 * c_comp + 0.45 * g_soft[m2], 0.76, 0.96)
    rough[m2] = np.where(glint_mask[m2], 0.28, r_sand)
    height[m2] = 0.50 + 5.2 * g_soft[m2] + 0.18 * n_fine[m2]

    normal = _height_to_normal(height, strength=1.85)
    return PbrTextureSet(
        name='serpworm_sand_4t',
        albedo=np.ascontiguousarray(albedo, dtype=np.float32),
        roughness=np.ascontiguousarray(rough, dtype=np.float32),
        normal=np.ascontiguousarray(normal, dtype=np.float32),
        metallic=np.ascontiguousarray(metal, dtype=np.float32),
    )


def make_serpworm_loam_multimat_texture(size: int = 1024) -> PbrTextureSet:
    """Black-oxide 65Mn steel bands + matte granular tilled topsoil loam."""
    S = int(size)
    rng = np.random.default_rng(2048)
    n_clod = _periodic_fbm(S, base_px=24, base_py=24, octaves=4, rng=rng, persistence=0.60)
    n_fine = _periodic_fbm(S, base_px=96, base_py=96, octaves=3, rng=rng, persistence=0.58)
    n_streak = _periodic_value_noise(S, period_x=128, period_y=12, rng=rng)
    g_micro = np.clip(rng.normal(0.0, 1.0, (S, S)).astype(np.float32), -2.4, 2.4) * 0.045
    pale_grit = rng.random((S, S), dtype=np.float32) > 0.974

    u = (np.arange(S, dtype=np.float32) + 0.5) / float(S)
    v = (np.arange(S, dtype=np.float32) + 0.5) / float(S)
    uu, vv = np.meshgrid(u, v, indexing='xy')

    albedo = np.zeros((S, S, 3), dtype=np.float32)
    rough = np.full((S, S), 0.92, dtype=np.float32)
    metal = np.zeros((S, S), dtype=np.float32)
    height = np.zeros((S, S), dtype=np.float32)
    _fill_tendon_and_steel_bands(albedo, rough, metal, height, uu, vv, n_streak, g_micro)

    m2 = uu >= 0.265
    c_comp = np.clip((uu[m2] - 0.665) / 0.315, 0.0, 1.0)
    # Matte granular dry/moist loam -> damp compressed rut track (ZERO glossy plastic!)
    r_loam = 0.15 - 0.085 * c_comp
    g_loam = 0.095 - 0.055 * c_comp
    b_loam = 0.052 - 0.030 * c_comp
    crumb = 0.66 + 0.44 * n_clod[m2] + 0.22 * n_fine[m2] + 0.95 * g_micro[m2]
    grit_add = 0.16 * pale_grit[m2].astype(np.float32) * (1.0 - 0.7 * c_comp)
    albedo[m2] = np.stack([
        np.clip(r_loam * crumb + grit_add, 0.025, 0.55),
        np.clip(g_loam * crumb + 0.88 * grit_add, 0.018, 0.48),
        np.clip(b_loam * crumb + 0.72 * grit_add, 0.010, 0.38),
    ], axis=-1)
    rough[m2] = np.clip(0.92 - 0.26 * (c_comp ** 0.85) + 0.05 * (n_fine[m2] - 0.5), 0.62, 0.97)
    height[m2] = (1.0 - 0.60 * c_comp) * (0.55 * n_clod[m2] + 0.40 * n_fine[m2]) + 0.22 * n_fine[m2] + 0.3 * pale_grit[m2]
    normal = _height_to_normal(height, strength=2.40)
    return PbrTextureSet(
        name='serpworm_loam',
        albedo=np.ascontiguousarray(albedo, dtype=np.float32),
        roughness=np.ascontiguousarray(rough, dtype=np.float32),
        normal=np.ascontiguousarray(normal, dtype=np.float32),
        metallic=np.ascontiguousarray(metal, dtype=np.float32),
    )


def make_serpworm_mud_multimat_texture(size: int = 1024) -> PbrTextureSet:
    """Black-oxide 65Mn steel bands + glossy wet viscoplastic clay-silt mud & water sheen."""
    S = int(size)
    rng = np.random.default_rng(2560)
    n_puddle = _periodic_fbm(S, base_px=14, base_py=14, octaves=4, rng=rng, persistence=0.58)
    n_silt = _periodic_fbm(S, base_px=56, base_py=56, octaves=3, rng=rng, persistence=0.56)
    n_streak = _periodic_value_noise(S, period_x=128, period_y=12, rng=rng)
    g_micro = np.clip(rng.normal(0.0, 1.0, (S, S)).astype(np.float32), -2.2, 2.2) * 0.032

    u = (np.arange(S, dtype=np.float32) + 0.5) / float(S)
    v = (np.arange(S, dtype=np.float32) + 0.5) / float(S)
    uu, vv = np.meshgrid(u, v, indexing='xy')

    albedo = np.zeros((S, S, 3), dtype=np.float32)
    rough = np.full((S, S), 0.38, dtype=np.float32)
    metal = np.zeros((S, S), dtype=np.float32)
    height = np.zeros((S, S), dtype=np.float32)
    _fill_tendon_and_steel_bands(albedo, rough, metal, height, uu, vv, n_streak, g_micro)

    m2 = uu >= 0.265
    c_comp = np.clip((uu[m2] - 0.665) / 0.315, 0.0, 1.0)
    puddle = np.clip((0.53 - n_puddle[m2]) / 0.17, 0.0, 1.0)
    wet_film = np.clip(0.35 * puddle + 0.85 * c_comp, 0.0, 1.0)

    tone = 0.78 + 0.34 * n_silt[m2] + 0.65 * g_micro[m2]
    dark_wet = 1.0 - 0.36 * puddle - 0.34 * c_comp
    r_mud = (0.088 * dark_wet * tone).clip(0.018, 0.26)
    g_mud = (0.064 * dark_wet * tone).clip(0.014, 0.21)
    b_mud = (0.042 * dark_wet * (0.96 + 0.14 * puddle) * tone).clip(0.010, 0.16)
    albedo[m2] = np.stack([r_mud, g_mud, b_mud], axis=-1)

    r_field = 0.54 - 0.34 * puddle + 0.06 * (n_silt[m2] - 0.5)
    rough[m2] = np.clip((1.0 - c_comp) * r_field + c_comp * (0.14 + 0.08 * n_silt[m2]), 0.14, 0.58)
    height[m2] = (1.0 - 0.78 * wet_film) * (0.45 * n_puddle[m2] + 0.30 * n_silt[m2]) + 0.08 * n_silt[m2]
    normal = _height_to_normal(height, strength=1.55)
    return PbrTextureSet(
        name='serpworm_mud',
        albedo=np.ascontiguousarray(albedo, dtype=np.float32),
        roughness=np.ascontiguousarray(rough, dtype=np.float32),
        normal=np.ascontiguousarray(normal, dtype=np.float32),
        metallic=np.ascontiguousarray(metal, dtype=np.float32),
    )


def make_serpworm_gravel_multimat_texture(size: int = 1024) -> PbrTextureSet:
    """Black-oxide 65Mn steel bands + 5 natural crushed/river stone mineral bands."""
    S = int(size)
    rng = np.random.default_rng(3072)
    n_rock = _periodic_fbm(S, base_px=36, base_py=36, octaves=4, rng=rng, persistence=0.60)
    n_speck = _periodic_fbm(S, base_px=128, base_py=128, octaves=3, rng=rng, persistence=0.55)
    n_streak = _periodic_value_noise(S, period_x=128, period_y=12, rng=rng)
    g_micro = np.clip(rng.normal(0.0, 1.0, (S, S)).astype(np.float32), -2.2, 2.2) * 0.045

    u = (np.arange(S, dtype=np.float32) + 0.5) / float(S)
    v = (np.arange(S, dtype=np.float32) + 0.5) / float(S)
    uu, vv = np.meshgrid(u, v, indexing='xy')

    albedo = np.zeros((S, S, 3), dtype=np.float32)
    rough = np.full((S, S), 0.80, dtype=np.float32)
    metal = np.zeros((S, S), dtype=np.float32)
    height = np.zeros((S, S), dtype=np.float32)
    _fill_tendon_and_steel_bands(albedo, rough, metal, height, uu, vv, n_streak, g_micro)

    rock_bands = [
        (0.27, 0.41, (0.14, 0.13, 0.12), 0.84),  # dark damp basalt
        (0.41, 0.56, (0.26, 0.24, 0.22), 0.78),  # weathered river granite
        (0.56, 0.71, (0.36, 0.30, 0.23), 0.80),  # warm tan sandstone
        (0.71, 0.85, (0.42, 0.31, 0.20), 0.82),  # ochre/terracotta river rock
        (0.85, 1.01, (0.52, 0.48, 0.42), 0.76),  # speckled cream-quartz pebble
    ]
    for u0, u1, (rb, gb, bb), rg in rock_bands:
        mk = (uu >= u0) & (uu < u1)
        speck = 0.80 + 0.32 * n_rock[mk] + 0.18 * (n_speck[mk] - 0.5) + 0.55 * g_micro[mk]
        albedo[mk] = np.stack([
            np.clip(rb * speck, 0.03, 0.90),
            np.clip(gb * speck, 0.03, 0.88),
            np.clip(bb * speck, 0.02, 0.84),
        ], axis=-1)
        rough[mk] = np.clip(rg + 0.10 * (n_speck[mk] - 0.5), 0.60, 0.95)
        height[mk] = 0.55 * n_rock[mk] + 0.45 * n_speck[mk]

    normal = _height_to_normal(height, strength=1.55)
    return PbrTextureSet(
        name='serpworm_gravel',
        albedo=np.ascontiguousarray(albedo, dtype=np.float32),
        roughness=np.ascontiguousarray(rough, dtype=np.float32),
        normal=np.ascontiguousarray(normal, dtype=np.float32),
        metallic=np.ascontiguousarray(metal, dtype=np.float32),
    )


def make_serpworm_grass_multimat_texture(size: int = 1024) -> PbrTextureSet:
    """Black-oxide 65Mn steel bands + dark woodland root humus + natural wild-grass blades."""
    S = int(size)
    rng = np.random.default_rng(4096)
    n_soil = _periodic_fbm(S, base_px=32, base_py=32, octaves=4, rng=rng, persistence=0.60)
    n_vein = _periodic_value_noise(S, period_x=192, period_y=8, rng=rng)
    n_streak = _periodic_value_noise(S, period_x=128, period_y=12, rng=rng)
    g_micro = np.clip(rng.normal(0.0, 1.0, (S, S)).astype(np.float32), -2.2, 2.2) * 0.04

    u = (np.arange(S, dtype=np.float32) + 0.5) / float(S)
    v = (np.arange(S, dtype=np.float32) + 0.5) / float(S)
    uu, vv = np.meshgrid(u, v, indexing='xy')

    albedo = np.zeros((S, S, 3), dtype=np.float32)
    rough = np.full((S, S), 0.72, dtype=np.float32)
    metal = np.zeros((S, S), dtype=np.float32)
    height = np.zeros((S, S), dtype=np.float32)
    _fill_tendon_and_steel_bands(albedo, rough, metal, height, uu, vv, n_streak, g_micro)

    ms = (uu >= 0.265) & (uu < 0.50)
    cs = np.clip((uu[ms] - 0.28) / 0.20, 0.0, 1.0)
    tex_s = 0.78 + 0.32 * n_soil[ms] + 0.5 * g_micro[ms]
    albedo[ms] = np.stack([
        np.clip((0.045 - 0.018 * cs) * tex_s, 0.012, 0.25),
        np.clip((0.056 - 0.022 * cs) * tex_s, 0.015, 0.28),
        np.clip((0.021 - 0.008 * cs) * tex_s, 0.008, 0.16),
    ], axis=-1)
    rough[ms] = np.clip(0.90 - 0.22 * cs, 0.64, 0.96)
    height[ms] = 0.55 * n_soil[ms] * (1.0 - 0.5 * cs)

    # Living wild meadow blades (u >= 0.50), with ~12% dry olive-straw accent tips for realism
    mg = uu >= 0.50
    h_frac = vv[mg]
    rib = 0.5 + 0.5 * np.sin(uu[mg] * 380.0 * math.pi)
    hue_var = np.clip((uu[mg] - 0.52) / 0.38, 0.0, 1.0)
    dry_mix = np.clip((uu[mg] - 0.90) / 0.05, 0.0, 1.0)
    r_fresh = (0.040 + 0.125 * (h_frac ** 1.15) + 0.040 * hue_var) * (0.88 + 0.16 * rib + 0.10 * n_vein[mg])
    g_fresh = (0.115 + 0.250 * (h_frac ** 0.90) - 0.020 * hue_var) * (0.90 + 0.14 * rib + 0.10 * n_vein[mg])
    b_fresh = (0.018 + 0.030 * (h_frac ** 1.10) - 0.005 * hue_var) * (0.90 + 0.12 * n_vein[mg])
    r_dry = (0.16 + 0.22 * (h_frac ** 1.0)) * (0.90 + 0.12 * rib)
    g_dry = (0.15 + 0.17 * (h_frac ** 1.0)) * (0.90 + 0.12 * rib)
    b_dry = (0.05 + 0.04 * h_frac) * (0.90 + 0.10 * rib)
    albedo[mg] = np.stack([
        np.clip((1.0 - dry_mix) * r_fresh + dry_mix * r_dry, 0.01, 0.72),
        np.clip((1.0 - dry_mix) * g_fresh + dry_mix * g_dry, 0.03, 0.80),
        np.clip((1.0 - dry_mix) * b_fresh + dry_mix * b_dry, 0.01, 0.38),
    ], axis=-1)
    rough[mg] = np.clip(0.56 - 0.08 * h_frac + 0.06 * rib + 0.12 * dry_mix, 0.40, 0.76)
    height[mg] = 0.22 * rib + 0.12 * n_vein[mg]

    normal = _height_to_normal(height, strength=0.95)
    return PbrTextureSet(
        name='serpworm_grass',
        albedo=np.ascontiguousarray(albedo, dtype=np.float32),
        roughness=np.ascontiguousarray(rough, dtype=np.float32),
        normal=np.ascontiguousarray(normal, dtype=np.float32),
        metallic=np.ascontiguousarray(metal, dtype=np.float32),
    )


def _voronoi_packed_gravel_tile(size: int, n_cells: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate seamless periodic Voronoi packed river-pebble texture arrays [S, S]."""
    S = int(size)
    C = int(n_cells)
    pts_x = (np.arange(C, dtype=np.float32)[:, None] + rng.uniform(0.16, 0.84, (C, C))).astype(np.float32)
    pts_y = (np.arange(C, dtype=np.float32)[None, :] + rng.uniform(0.16, 0.84, (C, C))).astype(np.float32)
    tone_id = rng.integers(0, 5, size=(C, C), dtype=np.int32)
    shade_jit = rng.uniform(0.82, 1.18, size=(C, C)).astype(np.float32)

    if S >= 256 and torch.cuda.is_available():
        dev_g = torch.device('cuda')
        px_t = torch.from_numpy(pts_x).to(dev_g)
        py_t = torch.from_numpy(pts_y).to(dev_g)
        tone_t = torch.from_numpy(tone_id).to(dev_g)
        jit_t = torch.from_numpy(shade_jit).to(dev_g)
        u_t = (torch.arange(S, device=dev_g, dtype=torch.float32) + 0.5) * (float(C) / float(S))
        ci_t = torch.floor(u_t).to(torch.long)
        gx_t = u_t[:, None]
        gy_t = u_t[None, :]
        ii_t = ci_t[:, None]
        jj_t = ci_t[None, :]
        half_c = 0.5 * float(C)
        d1_t = torch.full((S, S), 1e9, device=dev_g, dtype=torch.float32)
        d2_t = torch.full((S, S), 1e9, device=dev_g, dtype=torch.float32)
        bt_t = torch.zeros((S, S), device=dev_g, dtype=torch.int32)
        bj_t = torch.ones((S, S), device=dev_g, dtype=torch.float32)
        for di in (-1, 0, 1):
            ni = (ii_t + di) % C
            for dj in (-1, 0, 1):
                nj = (jj_t + dj) % C
                cx = px_t[ni, nj]
                cy = py_t[ni, nj]
                dx = gx_t - cx
                dx = torch.where(dx > half_c, dx - C, torch.where(dx < -half_c, dx + C, dx))
                dy = gy_t - cy
                dy = torch.where(dy > half_c, dy - C, torch.where(dy < -half_c, dy + C, dy))
                d = torch.sqrt(dx * dx + dy * dy)
                m1 = d < d1_t
                m2 = (~m1) & (d < d2_t)
                d2_t = torch.where(m1, d1_t, torch.where(m2, d, d2_t))
                d1_t = torch.where(m1, d, d1_t)
                bt_t = torch.where(m1, tone_t[ni, nj], bt_t)
                bj_t = torch.where(m1, jit_t[ni, nj], bj_t)
        edge_t = ((d2_t - d1_t) * 1.9).clamp(0.0, 1.0)
        dome_t = (1.0 - 0.65 * d1_t).clamp(0.15, 1.0) * (0.20 + 0.80 * (edge_t / 0.25).clamp(0.0, 1.0))
        return dome_t.cpu().numpy(), bt_t.cpu().numpy(), bj_t.cpu().numpy()

    u = (np.arange(S, dtype=np.float32) + 0.5) / float(S) * float(C)
    ci = np.floor(u).astype(np.int32)
    gx = u[:, None]
    gy = u[None, :]
    ii = ci[:, None]
    jj = ci[None, :]

    d1 = np.full((S, S), 1e9, dtype=np.float32)
    d2 = np.full((S, S), 1e9, dtype=np.float32)
    best_tone = np.zeros((S, S), dtype=np.int32)
    best_jit = np.ones((S, S), dtype=np.float32)

    for di in (-1, 0, 1):
        ni = (ii + di) % C
        px = pts_x[ni, 0] if C == 1 else None
        _ = px
        for dj in (-1, 0, 1):
            nj = (jj + dj) % C
            cx = pts_x[ni, nj]
            cy = pts_y[ni, nj]
            # Wrap shortest periodic distance cleanly
            dx = gx - cx
            dx = np.where(dx > 0.5 * C, dx - C, np.where(dx < -0.5 * C, dx + C, dx))
            dy = gy - cy
            dy = np.where(dy > 0.5 * C, dy - C, np.where(dy < -0.5 * C, dy + C, dy))
            d = np.sqrt(dx * dx + dy * dy)
            m1 = d < d1
            m2 = (~m1) & (d < d2)
            d2 = np.where(m1, d1, np.where(m2, d, d2))
            d1 = np.where(m1, d, d1)
            best_tone = np.where(m1, tone_id[ni, nj], best_tone)
            best_jit = np.where(m1, shade_jit[ni, nj], best_jit)

    edge = np.clip((d2 - d1) * 1.9, 0.0, 1.0)
    dome = np.clip(1.0 - 0.65 * d1, 0.15, 1.0) * (0.20 + 0.80 * np.clip(edge / 0.25, 0.0, 1.0))
    return dome.astype(np.float32), best_tone, best_jit


def make_wide_ground_texture(kind: str, size: int = 1024) -> PbrTextureSet:
    """Seamless periodic [0, 1]^2 outdoor ground texture matching live center albedo & finish."""
    S = int(size)
    rng = np.random.default_rng({'sand': 5001, 'soil': 5002, 'gravel': 5003, 'grass': 5004, 'mud': 5005}[kind])
    n_coarse = _periodic_fbm(S, base_px=12, base_py=12, octaves=4, rng=rng, persistence=0.58)
    n_med = _periodic_fbm(S, base_px=36, base_py=36, octaves=4, rng=rng, persistence=0.56)
    n_fine = _periodic_fbm(S, base_px=96, base_py=96, octaves=3, rng=rng, persistence=0.55)
    g_micro = np.clip(rng.normal(0.0, 1.0, (S, S)).astype(np.float32), -2.4, 2.4) * 0.042

    if kind == 'sand':
        # Matches undisturbed dune sand (0.68, 0.46, 0.21)
        grain = 0.96 + 0.08 * (n_fine - 0.5) + 0.04 * (n_coarse - 0.5) + g_micro
        dark_q = rng.random((S, S), dtype=np.float32) < 0.030
        grain = grain - 0.16 * dark_q
        warm = 1.0 + 0.30 * g_micro
        albedo = np.stack([
            np.clip(0.68 * grain * warm, 0.04, 0.94),
            np.clip(0.46 * grain, 0.04, 0.88),
            np.clip(0.21 * grain * (2.0 - warm), 0.02, 0.78),
        ], axis=-1)
        glint = rng.random((S, S), dtype=np.float32) > 0.945
        rough = np.where(glint, 0.28, np.clip(0.90 + 0.45 * g_micro, 0.76, 0.96)).astype(np.float32)
        height = 0.50 + 5.2 * g_micro + 0.18 * n_fine + 0.06 * n_coarse
        norm_s = 1.85
    elif kind == 'soil':
        # Matches matte granular tilled loam (0.15, 0.095, 0.052)
        crumb = 0.66 + 0.44 * n_med + 0.22 * n_fine + 0.95 * g_micro + 0.08 * (n_coarse - 0.5)
        grit = rng.random((S, S), dtype=np.float32) > 0.974
        ga = 0.16 * grit.astype(np.float32)
        albedo = np.stack([
            np.clip(0.150 * crumb + ga, 0.025, 0.55),
            np.clip(0.095 * crumb + 0.88 * ga, 0.018, 0.48),
            np.clip(0.052 * crumb + 0.72 * ga, 0.010, 0.38),
        ], axis=-1)
        rough = np.clip(0.92 + 0.05 * (n_fine - 0.5), 0.82, 0.97).astype(np.float32)
        height = 0.55 * n_med + 0.40 * n_fine + 0.22 * n_fine + 0.3 * grit
        norm_s = 2.40
    elif kind == 'mud':
        puddle = np.clip((0.53 - n_coarse) / 0.17, 0.0, 1.0)
        tone = 0.78 + 0.34 * n_med + 0.65 * g_micro
        dark_wet = 1.0 - 0.36 * puddle
        albedo = np.stack([
            np.clip(0.088 * dark_wet * tone, 0.018, 0.26),
            np.clip(0.064 * dark_wet * tone, 0.014, 0.21),
            np.clip(0.042 * dark_wet * (0.96 + 0.14 * puddle) * tone, 0.010, 0.16),
        ], axis=-1)
        rough = np.clip(0.54 - 0.34 * puddle + 0.06 * (n_med - 0.5), 0.14, 0.58).astype(np.float32)
        height = (1.0 - 0.65 * puddle) * (0.45 * n_coarse + 0.30 * n_med) + 0.08 * n_fine
        norm_s = 1.55
    elif kind == 'gravel':
        # True Voronoi packed-pebble sub-base (zero flat blurry slab!)
        dome, tone_idx, jit = _voronoi_packed_gravel_tile(S, n_cells=34, rng=rng)
        pal = np.array([
            [0.14, 0.13, 0.12],
            [0.26, 0.24, 0.22],
            [0.36, 0.30, 0.23],
            [0.42, 0.31, 0.20],
            [0.52, 0.48, 0.42],
        ], dtype=np.float32)
        base_c = pal[tone_idx]
        crev = (0.28 + 0.72 * np.clip(dome / 0.55, 0.0, 1.0)) * jit * (0.85 + 0.28 * n_fine)
        albedo = np.clip(base_c * crev[..., None], 0.02, 0.88).astype(np.float32)
        rough = np.clip(0.84 + 0.10 * (n_fine - 0.5), 0.65, 0.95).astype(np.float32)
        height = dome + 0.18 * n_fine
        norm_s = 3.00
    else:
        # Dark mossy woodland root humus so gaps beneath tall grass blades look rich and dark
        tex = 0.76 + 0.34 * n_med + 0.20 * n_fine + 0.4 * g_micro
        moss = np.clip((n_coarse - 0.40) / 0.45, 0.0, 1.0)
        r_b = 0.048 * (1.0 - moss) + 0.036 * moss
        g_b = 0.044 * (1.0 - moss) + 0.078 * moss
        b_b = 0.022 * (1.0 - moss) + 0.018 * moss
        albedo = np.stack([
            np.clip(r_b * tex, 0.012, 0.30),
            np.clip(g_b * tex, 0.015, 0.35),
            np.clip(b_b * tex, 0.008, 0.22),
        ], axis=-1)
        rough = np.clip(0.88 - 0.08 * moss + 0.06 * (n_fine - 0.5), 0.72, 0.96).astype(np.float32)
        height = 0.55 * n_fine + 0.35 * n_med
        norm_s = 1.25

    normal = _height_to_normal(height, strength=norm_s)
    return PbrTextureSet(
        name=f'{kind}_wide',
        albedo=np.ascontiguousarray(albedo, dtype=np.float32),
        roughness=np.ascontiguousarray(rough, dtype=np.float32),
        normal=np.ascontiguousarray(normal, dtype=np.float32),
        metallic=np.zeros((S, S), dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# Continuous Micro-Relief, Borderless Terrain Aprons & Instanced 3D Meshes
# ---------------------------------------------------------------------------
def _tri_wave(x: np.ndarray) -> np.ndarray:
    """Continuous symmetric triangle wave in [0, 1] with zero wrap seam."""
    return 1.0 - np.abs(((x % 2.0) - 1.0))


def _compute_unified_ground_uvs(gx: np.ndarray, gy: np.ndarray, compaction: np.ndarray) -> np.ndarray:
    """Unified isotropic world-space UV mapping across live heightfield AND wide apron."""
    u0 = 0.285 + 0.360 * _tri_wave(gy * 2.0 + gx * 0.20)
    v0 = gx * 2.2
    c = np.clip(compaction.astype(np.float32), 0.0, 1.0)
    blend = np.clip(c * 4.0, 0.0, 1.0)
    u = (1.0 - blend) * u0 + blend * (0.675 + 0.295 * c)
    return np.stack([np.clip(u, 0.275, 0.98), v0], axis=-1).reshape(-1, 2).astype(np.float32)


def _swept_footprint_mask(
    gx: np.ndarray,
    gy: np.ndarray,
    x_hist: np.ndarray,
    n_plates: int,
    *,
    r_inner: float = 0.065,
    r_outer: float = 0.145,
) -> np.ndarray:
    """Smooth C1 mask in [0, 1] gating surface delta strictly to robot's traversed corridor."""
    fi_last = int(x_hist.shape[0]) - 1
    idxs = np.unique(np.append(np.linspace(0, max(0, fi_last), min(16, max(1, fi_last + 1)), dtype=int), fi_last))
    pts = x_hist[idxs, :n_plates, :2].reshape(-1, 2)
    head_ext = x_hist[idxs, n_plates - 1, :2] + np.array([[-0.04, 0.0]], dtype=np.float32)
    tail_ext = x_hist[idxs, 0, :2] + np.array([[0.04, 0.0]], dtype=np.float32)
    pts_all = np.concatenate([pts, head_ext, tail_ext], axis=0)
    dx = gx[..., None] - pts_all[None, None, :, 0]
    dy = gy[..., None] - pts_all[None, None, :, 1]
    dist = np.sqrt(np.min(dx * dx + dy * dy, axis=-1))
    t = 1.0 - np.clip((dist - float(r_inner)) / max(float(r_outer - r_inner), 1e-4), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _sand_wind_ripples(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Continuous aeolian desert wind-ripple relief (~10 cm wavelength, +-2.0 mm)."""
    phase = (gx + 0.22 * gy) * (2.0 * math.pi / 0.105) + 0.60 * np.sin(gy * 3.2)
    return (0.0017 * (np.sin(phase) + 0.28 * np.sin(2.0 * phase - 0.60))).astype(np.float32)


def _soil_micro_relief(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Continuous organic tilled-earth micro-clod unevenness (+-3.0 mm)."""
    return (
        0.0014 * np.sin(gx * 8.7 + 0.50 * np.sin(gy * 4.8))
        + 0.0010 * np.cos(gy * 11.2 - 0.55 * gx + 0.35 * np.sin(gx * 4.1))
        + 0.0006 * np.sin(gx * 21.0 + gy * 17.5)
    ).astype(np.float32)


def _mud_micro_relief(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Smooth viscous mudflow humps & shallow water-puddle depressions (+-2.4 mm)."""
    return (
        0.0012 * np.sin(gx * 5.2 + 0.40 * np.cos(gy * 3.9))
        + 0.0008 * np.cos(gy * 6.8 - 0.35 * gx)
        + 0.0004 * np.sin(gx * 13.0 - gy * 11.0)
    ).astype(np.float32)


def _edge_feather_weight(
    gx: np.ndarray,
    gy: np.ndarray,
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    margin: float = 0.075,
) -> np.ndarray:
    """Smooth C1 feather in [0, 1] welding live field edges cleanly into surrounding ground."""
    d = np.minimum(np.minimum(gx - x0, x1 - gx), np.minimum(gy - y0, y1 - gy))
    t = np.clip(d / max(float(margin), 1e-4), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def _build_wide_open_ground_ring(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z_seam: float,
    kind: str,
    *,
    outer_half_x: float = 16.0,
    outer_half_y: float = 16.0,
    edge_xs: np.ndarray | None = None,
    edge_ys: np.ndarray | None = None,
) -> TriangleMeshAsset:
    """Build 32 m x 32 m seamless open terrain apron with continuous near-field relief."""
    x_mid = 0.5 * (float(x0) + float(x1))
    xa, xb = x_mid - outer_half_x, x_mid + outer_half_x
    ya, yb = -outer_half_y, +outer_half_y

    # Match exact boundary cell width across first 4 outer rings for C1 shading continuity.
    if edge_xs is not None and len(edge_xs) >= 2:
        dx_e = max(abs(float(edge_xs[1] - edge_xs[0])), 1e-4)
        x_l1 = x0 - 4.0 * dx_e
        x_l0 = min(x0 - 0.5, x_l1 - dx_e)
        x_r1 = x1 + 4.0 * dx_e
        x_r0 = max(x1 + 0.5, x_r1 + dx_e)
        xl = np.unique(np.concatenate([
            np.linspace(xa, x0 - 4.2, 56, endpoint=False),
            np.linspace(x0 - 4.2, x_l0, 128, endpoint=False),
            np.linspace(x_l0, x_l1, 64, endpoint=False),
            np.array([x0 - k * dx_e for k in range(4, 0, -1)], dtype=np.float64),
        ]))
        xr = np.unique(np.concatenate([
            np.array([x1 + k * dx_e for k in range(1, 5)], dtype=np.float64),
            np.linspace(x_r1, x_r0, 64, endpoint=False),
            np.linspace(x_r0, x1 + 2.2, 56, endpoint=False),
            np.linspace(x1 + 2.2, xb, 72, endpoint=True),
        ]))
    else:
        xl = np.unique(np.concatenate([
            np.linspace(xa, x0 - 4.2, 56, endpoint=False),
            np.linspace(x0 - 4.2, x0 - 0.5, 128, endpoint=False),
            np.linspace(x0 - 0.5, x0, 64, endpoint=True),
        ]))
        xr = np.unique(np.concatenate([
            np.linspace(x1, x1 + 0.5, 64, endpoint=False),
            np.linspace(x1 + 0.5, x1 + 2.2, 56, endpoint=False),
            np.linspace(x1 + 2.2, xb, 72, endpoint=True),
        ]))
    xm = np.asarray(edge_xs, dtype=np.float64) if edge_xs is not None else np.linspace(x0, x1, 84, endpoint=True)
    xs = np.unique(np.concatenate([xl, xm, xr])).astype(np.float64)

    if edge_ys is not None and len(edge_ys) >= 2:
        dy_e = max(abs(float(edge_ys[1] - edge_ys[0])), 1e-4)
        y_l1 = y0 - 4.0 * dy_e
        y_l0 = min(y0 - 0.5, y_l1 - dy_e)
        y_r1 = y1 + 4.0 * dy_e
        y_r0 = max(y1 + 0.5, y_r1 + dy_e)
        yl = np.unique(np.concatenate([
            np.linspace(ya, y0 - 2.0, 78, endpoint=False),
            np.linspace(y0 - 2.0, y_l0, 56, endpoint=False),
            np.linspace(y_l0, y_l1, 64, endpoint=False),
            np.array([y0 - k * dy_e for k in range(4, 0, -1)], dtype=np.float64),
        ]))
        yr = np.unique(np.concatenate([
            np.array([y1 + k * dy_e for k in range(1, 5)], dtype=np.float64),
            np.linspace(y_r1, y_r0, 64, endpoint=False),
            np.linspace(y_r0, y1 + 4.2, 128, endpoint=False),
            np.linspace(y1 + 4.2, yb, 56, endpoint=True),
        ]))
    else:
        yl = np.unique(np.concatenate([
            np.linspace(ya, y0 - 2.0, 78, endpoint=False),
            np.linspace(y0 - 2.0, y0 - 0.5, 56, endpoint=False),
            np.linspace(y0 - 0.5, y0, 64, endpoint=True),
        ]))
        yr = np.unique(np.concatenate([
            np.linspace(y1, y1 + 0.5, 64, endpoint=False),
            np.linspace(y1 + 0.5, y1 + 4.2, 128, endpoint=False),
            np.linspace(y1 + 4.2, yb, 56, endpoint=True),
        ]))
    ym = np.asarray(edge_ys, dtype=np.float64) if edge_ys is not None else np.linspace(y0, y1, 34, endpoint=True)
    ys = np.unique(np.concatenate([yl, ym, yr])).astype(np.float64)

    gx, gy = np.meshgrid(xs, ys, indexing='ij')
    dx_out = np.maximum(0.0, np.maximum(x0 - gx, gx - x1))
    dy_out = np.maximum(0.0, np.maximum(y0 - gy, gy - y1))
    d_out = np.hypot(dx_out, dy_out)
    t_near = np.clip(d_out / 0.45, 0.0, 1.0)
    ramp_near = t_near * t_near * (3.0 - 2.0 * t_near)
    t_far = np.clip((d_out - 0.8) / 4.5, 0.0, 1.0)
    ramp_far = t_far * t_far * (3.0 - 2.0 * t_far)
    t_micro_fade = np.clip((d_out - 2.6) / 1.4, 0.0, 1.0)
    micro_keep = 1.0 - t_micro_fade * t_micro_fade * (3.0 - 2.0 * t_micro_fade)

    if kind == 'sand':
        dune = 0.030 * np.sin(gx * 0.55 + 0.4 * gy) * np.cos(gy * 0.45 - 0.2 * gx)
        gz = z_seam + micro_keep * _sand_wind_ripples(gx, gy) + ramp_far * dune
    elif kind == 'soil':
        swell = 0.024 * np.sin(gx * 0.48 - 0.3) * np.cos(gy * 0.52 + 0.4)
        gz = z_seam + micro_keep * _soil_micro_relief(gx, gy) + ramp_far * swell
    elif kind == 'mud':
        swell = 0.018 * np.sin(gx * 0.42 + 0.3) * np.cos(gy * 0.45 - 0.2)
        gz = z_seam + micro_keep * _mud_micro_relief(gx, gy) + ramp_far * swell
    elif kind == 'gravel':
        undul = 0.0015 * np.sin(gx * 4.5 + gy * 4.0)
        gz = z_seam + ramp_near * undul - 0.003 * ramp_far
    else:
        meadow = 0.0025 * np.sin(gx * 3.8 + 0.5 * gy) * np.cos(gy * 4.1)
        gz = z_seam + ramp_near * meadow - 0.003 * ramp_far

    nx, ny = gx.shape
    welded = (edge_xs is not None and edge_ys is not None)
    if kind in ('sand', 'soil', 'mud'):
        if not welded:
            d_in = np.maximum(0.0, np.minimum(np.minimum(gx - x0, x1 - gx), np.minimum(gy - y0, y1 - gy)))
            in_box = (gx > x0) & (gx < x1) & (gy > y0) & (gy < y1)
            gz = np.where(in_box, gz - 0.0015 * np.clip(d_in / 0.025, 0.0, 1.0), gz)
        uvs = _compute_unified_ground_uvs(gx, gy, np.zeros_like(gx, dtype=np.float32))
    else:
        uv_freq = 1.8
        uvs = np.stack([gx * uv_freq, gy * uv_freq], axis=-1).reshape(-1, 2).astype(np.float32)

    verts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3).astype(np.float32)
    xc = 0.5 * (gx[:-1, :-1] + gx[1:, 1:])
    yc = 0.5 * (gy[:-1, :-1] + gy[1:, 1:])
    pad_cut = 1e-5 if (welded or kind not in ('sand', 'soil', 'mud')) else 0.025
    inside_cutout = (xc > x0 + pad_cut) & (xc < x1 - pad_cut) & (yc > y0 + pad_cut) & (yc < y1 - pad_cut)
    if kind == 'gravel':
        inside_cutout = np.zeros_like(inside_cutout, dtype=bool)

    ii = np.arange(nx - 1, dtype=np.int32)[:, None]
    jj = np.arange(ny - 1, dtype=np.int32)[None, :]
    keep = ~inside_cutout
    ik = ii + np.zeros_like(jj)
    jk = jj + np.zeros_like(ii)
    i_s = ik[keep]
    j_s = jk[keep]
    a = i_s * ny + j_s
    b = (i_s + 1) * ny + j_s
    c = (i_s + 1) * ny + (j_s + 1)
    d = i_s * ny + (j_s + 1)
    f_arr = np.ascontiguousarray(np.concatenate([np.stack((a, b, c), axis=-1), np.stack((a, c, d), axis=-1)], axis=0), dtype=np.int32)
    t_arr = compute_face_tangents(verts, f_arr, uvs)
    return TriangleMeshAsset(
        name=f'{kind}_wide_ring',
        vertices=verts,
        faces=f_arr,
        uvs=uvs,
        tangents=t_arr,
    )


def _build_natural_cobble_template() -> tuple[np.ndarray, np.ndarray]:
    """12-vertex, 20-triangle unit tumbled icosahedral stone template (rounded organic facets)."""
    phi = 0.5 * (1.0 + math.sqrt(5.0))
    verts = np.array([
        [-1.0,  phi, 0.0], [ 1.0,  phi, 0.0], [-1.0, -phi, 0.0], [ 1.0, -phi, 0.0],
        [ 0.0, -1.0,  phi], [ 0.0,  1.0,  phi], [ 0.0, -1.0, -phi], [ 0.0,  1.0, -phi],
        [ phi, 0.0, -1.0], [ phi, 0.0,  1.0], [-phi, 0.0, -1.0], [-phi, 0.0,  1.0],
    ], dtype=np.float32)
    verts /= float(math.sqrt(1.0 + phi * phi))
    faces = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ], dtype=np.int32)
    return verts, faces


def _pack_cobble_tile_mesh(
    lx: float,
    ly: float,
    z_top: float,
    *,
    pitch_xy: float = 0.0185,
    radius_range: tuple[float, float] = (0.0072, 0.0102),
    n_layers: int = 2,
    band_centers: np.ndarray | None = None,
    seed: int = 8842,
    name: str = 'cobble_tile',
) -> TriangleMeshAsset:
    """Build ONE dense HCP-packed multi-layer 3D cobble patch for fast GPU BVH instancing."""
    rng = np.random.default_rng(seed)
    tmpl_v, tmpl_f = _build_natural_cobble_template()
    if band_centers is None:
        band_centers = np.array([0.34, 0.485, 0.635, 0.78, 0.92], dtype=np.float32)

    pts_list: list[np.ndarray] = []
    hx, hy = 0.5 * float(lx) + 0.018, 0.5 * float(ly) + 0.018
    for layer in range(n_layers):
        ox = 0.5 * pitch_xy if (layer % 2 == 1) else 0.0
        oy = 0.5 * pitch_xy if (layer % 2 == 1) else 0.0
        xs = np.arange(-hx + ox, hx + 1e-5, pitch_xy, dtype=np.float32)
        ys = np.arange(-hy + oy, hy + 1e-5, pitch_xy, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys, indexing='ij')
        lxy = np.column_stack([gx.reshape(-1), gy.reshape(-1)])
        lxy[:, 0] += rng.uniform(-0.26 * pitch_xy, 0.26 * pitch_xy, size=lxy.shape[0]).astype(np.float32)
        lxy[:, 1] += rng.uniform(-0.26 * pitch_xy, 0.26 * pitch_xy, size=lxy.shape[0]).astype(np.float32)
        z_l = float(z_top) - (n_layers - 1 - layer) * 0.011 + rng.uniform(-0.0018, 0.0018, size=lxy.shape[0]).astype(np.float32)
        pts_list.append(np.column_stack([lxy, z_l]))

    pos = np.concatenate(pts_list, axis=0).astype(np.float32)
    N = int(pos.shape[0])
    radii = rng.uniform(radius_range[0], radius_range[1], size=N).astype(np.float32)
    scales = rng.uniform(0.84, 1.32, size=(N, 3)).astype(np.float32)
    scales[:, 2] *= 0.78
    scales /= np.prod(scales, axis=-1, keepdims=True) ** (1.0 / 3.0)
    scales *= radii[:, None] * 1.14

    yaw = rng.uniform(0.0, 2.0 * math.pi, size=N).astype(np.float32)
    pitch = rng.uniform(-0.45, 0.45, size=N).astype(np.float32)
    cy, sy_r = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    R = np.zeros((N, 3, 3), dtype=np.float32)
    R[:, 0, 0] = cy * cp
    R[:, 0, 1] = -sy_r
    R[:, 0, 2] = cy * sp
    R[:, 1, 0] = sy_r * cp
    R[:, 1, 1] = cy
    R[:, 1, 2] = sy_r * sp
    R[:, 2, 0] = -sp
    R[:, 2, 2] = cp

    loc = tmpl_v[None, :, :] * scales[:, None, :]
    loc += rng.uniform(-0.07, 0.07, size=loc.shape).astype(np.float32) * radii[:, None, None]
    verts = (np.einsum('kij,kvj->kvi', R, loc) + pos[:, None, :]).reshape(-1, 3)

    bands = rng.integers(0, len(band_centers), size=N)
    uvs = np.empty((N, 12, 2), dtype=np.float32)
    uc = band_centers[bands][:, None]
    uvs[:, :, 0] = np.clip(uc + 0.045 * np.sign(tmpl_v[None, :, 0]), 0.28, 0.99)
    uvs[:, :, 1] = 0.5 + 0.42 * tmpl_v[None, :, 2]

    faces = (tmpl_f[None, :, :] + (np.arange(N, dtype=np.int32) * 12)[:, None, None]).reshape(-1, 3)
    return TriangleMeshAsset(
        name=name,
        vertices=np.ascontiguousarray(verts, dtype=np.float32),
        faces=np.ascontiguousarray(faces, dtype=np.int32),
        uvs=np.ascontiguousarray(uvs.reshape(-1, 2), dtype=np.float32),
    )


def _build_cobble_collar_mesh(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z_top: float,
    *,
    spacing: float = 0.0168,
    radius_range: tuple[float, float] = (0.0062, 0.0082),
    seed: int = 8845,
) -> TriangleMeshAsset:
    """Organic wavy collar bridging live DEM bed edges seamlessly onto outer cobble tiles."""
    rng = np.random.default_rng(seed)
    tmpl_v, tmpl_f = _build_natural_cobble_template()
    band_centers = np.array([0.34, 0.485, 0.635, 0.78, 0.92], dtype=np.float32)

    pts_xy: list[np.ndarray] = []
    # Top/bottom edges along Y = y0, y1
    xs = np.arange(x0 - 0.015, x1 + 0.015, spacing, dtype=np.float32)
    for yb in (y0, y1):
        for off in (-0.016, 0.0, 0.016):
            jitter_y = yb + off + 0.012 * np.sin(xs * 9.0 + yb * 4.0) + rng.uniform(-0.008, 0.008, size=xs.shape)
            jitter_x = xs + rng.uniform(-0.007, 0.007, size=xs.shape)
            pts_xy.append(np.column_stack([jitter_x, jitter_y]))
    # Left/right edges along X = x0, x1
    ys = np.arange(y0, y1, spacing, dtype=np.float32)
    for xb in (x0, x1):
        for off in (-0.016, 0.0, 0.016):
            jitter_x = xb + off + 0.012 * np.sin(ys * 9.0 + xb * 4.0) + rng.uniform(-0.008, 0.008, size=ys.shape)
            jitter_y = ys + rng.uniform(-0.007, 0.007, size=ys.shape)
            pts_xy.append(np.column_stack([jitter_x, jitter_y]))

    xy = np.concatenate(pts_xy, axis=0).astype(np.float32)
    N = int(xy.shape[0])
    pos = np.column_stack([xy, np.full(N, z_top, dtype=np.float32) + rng.uniform(-0.0018, 0.0018, size=N).astype(np.float32)])
    radii = rng.uniform(radius_range[0], radius_range[1], size=N).astype(np.float32)
    scales = rng.uniform(0.84, 1.32, size=(N, 3)).astype(np.float32)
    scales[:, 2] *= 0.78
    scales /= np.prod(scales, axis=-1, keepdims=True) ** (1.0 / 3.0)
    scales *= radii[:, None] * 1.14

    yaw = rng.uniform(0.0, 2.0 * math.pi, size=N).astype(np.float32)
    pitch = rng.uniform(-0.45, 0.45, size=N).astype(np.float32)
    cy, sy_r = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    R = np.zeros((N, 3, 3), dtype=np.float32)
    R[:, 0, 0], R[:, 0, 1], R[:, 0, 2] = cy * cp, -sy_r, cy * sp
    R[:, 1, 0], R[:, 1, 1], R[:, 1, 2] = sy_r * cp, cy, sy_r * sp
    R[:, 2, 0], R[:, 2, 2] = -sp, cp

    loc = tmpl_v[None, :, :] * scales[:, None, :]
    verts = (np.einsum('kij,kvj->kvi', R, loc) + pos[:, None, :]).reshape(-1, 3)

    bands = rng.integers(0, len(band_centers), size=N)
    uvs = np.empty((N, 12, 2), dtype=np.float32)
    uc = band_centers[bands][:, None]
    uvs[:, :, 0] = np.clip(uc + 0.045 * np.sign(tmpl_v[None, :, 0]), 0.28, 0.99)
    uvs[:, :, 1] = 0.5 + 0.42 * tmpl_v[None, :, 2]

    faces = (tmpl_f[None, :, :] + (np.arange(N, dtype=np.int32) * 12)[:, None, None]).reshape(-1, 3)
    return TriangleMeshAsset(
        name='cobble_collar',
        vertices=np.ascontiguousarray(verts, dtype=np.float32),
        faces=np.ascontiguousarray(faces, dtype=np.int32),
        uvs=np.ascontiguousarray(uvs.reshape(-1, 2), dtype=np.float32),
    )


def _tuft_xy_to_blade_mesh(
    tuft_xy: np.ndarray,
    z_top: float,
    rng: np.random.Generator,
    name: str,
    *,
    length_range: tuple[float, float] = (0.056, 0.092),
    width_range: tuple[float, float] = (0.0042, 0.0062),
) -> TriangleMeshAsset:
    """Expand 2D tuft root centers into upright 3-blade natural meadow geometry matching live Cosserat turf."""
    num_tufts = int(tuft_xy.shape[0])
    n_blades = num_tufts * 3
    r_off = np.concatenate([
        np.zeros(num_tufts, dtype=np.float32),
        rng.uniform(0.004, 0.011, size=2 * num_tufts).astype(np.float32),
    ])
    a_off = rng.uniform(0.0, 2.0 * math.pi, size=n_blades).astype(np.float32)
    base_xy = np.tile(tuft_xy, (3, 1)).astype(np.float32)
    bxy = np.column_stack([base_xy[:, 0] + r_off * np.cos(a_off), base_xy[:, 1] + r_off * np.sin(a_off)])

    bz = np.full(n_blades, float(z_top) - 0.001, dtype=np.float32)
    yaw = rng.uniform(0.0, 2.0 * math.pi, size=n_blades).astype(np.float32)
    l_lo, l_hi = float(length_range[0]), float(length_range[1])
    blen_base = rng.uniform(l_lo, l_hi, size=n_blades).astype(np.float32)
    # Match live 3-blade scale distribution (1.0, 0.78, 0.90)
    scale_3 = np.concatenate([
        np.ones(num_tufts, dtype=np.float32),
        np.full(num_tufts, 0.78, dtype=np.float32),
        np.full(num_tufts, 0.90, dtype=np.float32),
    ])
    blen = blen_base * scale_3
    bwid = rng.uniform(float(width_range[0]), float(width_range[1]), size=n_blades).astype(np.float32)
    droop = rng.uniform(0.08, 0.32, size=n_blades).astype(np.float32)

    side = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)], axis=-1)
    fwd = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], axis=-1)
    p0 = np.stack([bxy[:, 0], bxy[:, 1], bz], axis=-1)
    p1 = p0 + 0.50 * blen[:, None] * (0.14 * droop[:, None] * fwd + np.array([[0.0, 0.0, 0.985]], dtype=np.float32))
    p2 = p0 + blen[:, None] * (0.42 * droop[:, None] * fwd + np.array([[0.0, 0.0, 0.955]], dtype=np.float32))

    v = np.empty((n_blades, 5, 3), dtype=np.float32)
    hw0 = (0.5 * bwid)[:, None]
    hw1 = (0.34 * bwid)[:, None]
    v[:, 0, :] = p0 - hw0 * side
    v[:, 1, :] = p0 + hw0 * side
    v[:, 2, :] = p1 - hw1 * side
    v[:, 3, :] = p1 + hw1 * side
    v[:, 4, :] = p2

    u_band = rng.uniform(0.53, 0.97, size=n_blades).astype(np.float32)
    uv = np.empty((n_blades, 5, 2), dtype=np.float32)
    uv[:, 0, 0] = u_band - 0.012
    uv[:, 1, 0] = u_band + 0.012
    uv[:, 2, 0] = u_band - 0.008
    uv[:, 3, 0] = u_band + 0.008
    uv[:, 4, 0] = u_band
    uv[:, 0:2, 1] = 0.05
    uv[:, 2:4, 1] = 0.54
    uv[:, 4, 1] = 0.98

    t_local = np.array([[0, 1, 3], [0, 3, 2], [2, 3, 4]], dtype=np.int32)
    faces = (t_local[None, :, :] + (np.arange(n_blades, dtype=np.int32) * 5)[:, None, None]).reshape(-1, 3)

    return TriangleMeshAsset(
        name=name,
        vertices=np.ascontiguousarray(v.reshape(-1, 3), dtype=np.float32),
        faces=np.ascontiguousarray(faces, dtype=np.int32),
        uvs=np.ascontiguousarray(uv.reshape(-1, 2), dtype=np.float32),
    )


def _pack_grass_tuft_tile_mesh(
    lx: float,
    ly: float,
    z_top: float,
    *,
    num_tufts: int = 3700,
    length_range: tuple[float, float] = (0.056, 0.092),
    width_range: tuple[float, float] = (0.0042, 0.0062),
    seed: int = 9931,
    name: str = 'grass_tile',
) -> TriangleMeshAsset:
    """Build ONE density-matched 3-blade wild-grass meadow tile for instanced BVH rendering."""
    rng = np.random.default_rng(seed)
    tuft_xy = np.column_stack([
        rng.uniform(-0.51 * lx, 0.51 * lx, size=num_tufts),
        rng.uniform(-0.51 * ly, 0.51 * ly, size=num_tufts),
    ]).astype(np.float32)
    return _tuft_xy_to_blade_mesh(tuft_xy, z_top, rng, name, length_range=length_range, width_range=width_range)


def _build_grass_collar_mesh(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z_top: float,
    *,
    num_tufts: int = 520,
    seed: int = 9945,
) -> TriangleMeshAsset:
    """Scatter upright meadow tufts organically along [x0, x1] x [y0, y1] edges to dissolve seam."""
    rng = np.random.default_rng(seed)
    pts: list[np.ndarray] = []
    n_y = max(60, int(0.36 * num_tufts))
    n_x = max(40, int(0.14 * num_tufts))
    for yb in (y0, y1):
        xs = rng.uniform(x0 - 0.02, x1 + 0.02, size=n_y).astype(np.float32)
        ys = (yb + 0.014 * np.sin(xs * 8.5 + yb * 4.0) + rng.uniform(-0.026, 0.026, size=n_y)).astype(np.float32)
        pts.append(np.column_stack([xs, ys]))
    for xb in (x0, x1):
        ys = rng.uniform(y0, y1, size=n_x).astype(np.float32)
        xs = (xb + 0.014 * np.sin(ys * 8.5 + xb * 4.0) + rng.uniform(-0.026, 0.026, size=n_x)).astype(np.float32)
        pts.append(np.column_stack([xs, ys]))
    return _tuft_xy_to_blade_mesh(np.concatenate(pts, axis=0), z_top, rng, 'grass_collar')


def _surrounding_tile_instances(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    sq_tile: TriangleMeshAsset,
    end_tile: TriangleMeshAsset,
    mat: PbrMaterial,
    *,
    tile_sz: float = 0.90,
) -> list[MeshVisualSpec]:
    """Instantiate square + endcap tiles around [x0, x1] x [y0, y1] covering entire visible frustum."""
    q_rots = (
        (0.0, 0.0, 0.0, 1.0),
        (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)),
        (0.0, 0.0, 1.0, 0.0),
        (0.0, 0.0, -math.sqrt(0.5), math.sqrt(0.5)),
    )
    out: list[MeshVisualSpec] = []
    n_x_neg = int(math.ceil(8.6 / tile_sz))
    n_x_pos = int(math.ceil(9.2 / tile_sz))
    x_cols = [x0 + (k - n_x_neg + 0.5) * tile_sz for k in range(n_x_neg + n_x_pos + 3)]
    n_y_neg = int(math.ceil(4.2 / tile_sz))
    n_y_pos = int(math.ceil(9.6 / tile_sz))
    y_rows = (
        [y0 - (i + 0.5) * tile_sz for i in range(n_y_neg)]
        + [y1 + (i + 0.5) * tile_sz for i in range(n_y_pos)]
    )
    for ci, xc in enumerate(x_cols):
        for ri, yc in enumerate(y_rows):
            out.append(
                MeshVisualSpec.static(
                    sq_tile, mat, world_pos=(float(xc), float(yc), 0.0),
                    world_quat=q_rots[(ci * 3 + ri * 7) % 4], seg_id=0,
                )
            )
    yc_mid = 0.5 * (y0 + y1)
    n_end = int(math.ceil(8.6 / tile_sz))
    end_xs = (
        [x0 - (i + 0.5) * tile_sz for i in range(n_end)]
        + [x1 + (i + 0.5) * tile_sz for i in range(n_end)]
    )
    for ei, xc in enumerate(end_xs):
        out.append(
            MeshVisualSpec.static(
                end_tile, mat, world_pos=(float(xc), float(yc_mid), 0.0),
                world_quat=(0.0, 0.0, 0.0, 1.0) if (ei % 2 == 0) else (0.0, 0.0, 1.0, 0.0), seg_id=0,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Heightfield Terrains: Dry Sand & Cohesive Wet Loam Soil
# ---------------------------------------------------------------------------
def _compute_groove_intensity(hf: np.ndarray, hf0: np.ndarray, terrain_kind: str) -> np.ndarray:
    """Isolate twin wheel grooves from cross-track baseline heave/noise."""
    dh = hf - hf0
    dh_rel = dh - np.median(dh, axis=1, keepdims=True)
    if terrain_kind == 'mud':
        return np.clip((-dh_rel - 0.00014) / 0.0014, 0.0, 1.0)
    if terrain_kind == 'soil':
        return np.clip((-dh_rel - 0.00020) / 0.0016, 0.0, 1.0)
    return np.clip((-dh_rel - 0.00018) / 0.0015, 0.0, 1.0)


def _render_heightfield_terrain(
    traj_npz: Path,
    *,
    terrain_kind: str,  # 'sand' | 'soil' | 'mud'
    out_dir: Path,
    width: int,
    height: int,
    supersample: int,
    video_size: tuple[int, int] = (960, 540),
    render_videos: bool = True,
    render_closeup: bool = True,
    robot: str = 'auto',
    device: str = 'cuda',
    renderer: str = 'auto',
) -> dict[str, Any]:
    dev = torch.device(device)
    data = np.load(traj_npz)
    x_610 = np.asarray(data['x_610'], dtype=np.float32)
    strip_nodes = np.asarray(data['strip_nodes'], dtype=np.int64)
    transforms = np.asarray(data['transforms'], dtype=np.float64)
    anchors = np.asarray(data['anchors'], dtype=np.float64)
    guides = np.asarray(data['guides'], dtype=np.float64)
    mounts = np.asarray(data['wheel_mounts'], dtype=np.float64)
    fps = int(round(float(np.asarray(data['fps']).item()))) if 'fps' in data else 30

    sand_hf_raw = np.asarray(data['sand_hf'], dtype=np.float32)
    sb = np.asarray(data['sand_bounds'], dtype=np.float64).reshape(-1)
    sb_lo = np.array([sb[0], sb[2], sb[4]], dtype=np.float64)
    hf_x_raw = np.asarray(data['sand_hf_x'], dtype=np.float32)
    hf_y_raw = np.asarray(data['sand_hf_y'], dtype=np.float32)

    T = int(x_610.shape[0])
    tex_fn = {
        'sand': make_serpworm_sand_4t_multimat_texture,
        'soil': make_serpworm_loam_multimat_texture,
        'mud': make_serpworm_mud_multimat_texture,
    }[terrain_kind]
    mat_rough, mat_norm, cam_exp = {
        'sand': (0.88, 0.85, 1.00),
        'soil': (0.90, 0.95, 1.08),
        'mud': (0.34, 0.72, 1.04),
    }[terrain_kind]
    wide_tex = make_wide_ground_texture(terrain_kind, size=1024)
    live_tex = tex_fn(size=1024)
    atlas = TextureAtlas(
        textures=[
            make_anodized_black_plate_texture(size=1024),
            make_matte_rubber_texture(size=1024),
            wide_tex,
            live_tex,
        ],
        tex_size=1024,
    )
    tid_live = atlas.texture_id(live_tex.name)
    tid_wide = atlas.texture_id(wide_tex.name)
    comb_mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.0, roughness=mat_rough).with_texture(
        tid_live, uv_scale=(1.0, 1.0), normal_strength=mat_norm,
    )
    wide_mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.0, roughness=mat_rough).with_texture(
        tid_wide, uv_scale=(1.0, 1.0), normal_strength=mat_norm,
    )

    hdri = make_outdoor_daylight_hdri(
        width=256, height=128, sun_azimuth_deg=114.0, sun_elevation_deg=24.0, intensity=1.18,
    )
    rsetup = _make_robot_visuals_and_deform_setup(
        robot, data, mounts, strip_nodes, transforms, anchors, guides, atlas,
    )
    is_v2 = rsetup['is_v2']
    n_plates = rsetup['n_plates']
    n_bodies = rsetup['n_bodies']
    link_vis, mesh_vis = rsetup['link_vis'], rsetup['mesh_vis']

    x0_hf, x1_hf = float(hf_x_raw[0]), float(hf_x_raw[-1])
    y0_hf, y1_hf = float(hf_y_raw[0]), float(hf_y_raw[-1])
    floor_z = float(sb_lo[2]) - 0.004
    nom_top = float(np.median(sand_hf_raw[0]))

    wide_ring = _build_wide_open_ground_ring(
        x0_hf, x1_hf, y0_hf, y1_hf, nom_top, terrain_kind,
        edge_xs=hf_x_raw, edge_ys=hf_y_raw,
    )
    # Match wide apron shader & texture 1:1 with live center heightfield
    static_meshes = [MeshVisualSpec.static(wide_ring, comb_mat, seg_id=0)]

    rib_faces, rib_uvs = rsetup['rib_faces'], rsetup['rib_uvs']
    V_rib = int(rib_uvs.shape[0])
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=floor_z - 0.25, mat_id=0)])

    p0_mean = x_610[0, :n_plates, :3].mean(axis=0)
    pT_mean = x_610[-1, :n_plates, :3].mean(axis=0)
    travel_dx = float(pT_mean[0] - p0_mean[0])

    mp4_p = out_dir / f'terrain_{terrain_kind}_demo.mp4'
    kf_p = out_dir / f'terrain_{terrain_kind}_keyframes.png'
    cu_p = out_dir / f'terrain_{terrain_kind}_closeup.png'

    def _compose_hf(
        hf_np: np.ndarray,
        hf_base_s: np.ndarray,
        gx: np.ndarray,
        gy: np.ndarray,
        w_edge: np.ndarray,
        w_swept: np.ndarray,
    ) -> np.ndarray:
        dh = np.clip(_smooth_hf_2d(hf_np, passes=2) - hf_base_s, -0.028, 0.010)
        if terrain_kind == 'mud':
            rel = _mud_micro_relief(gx, gy)
        elif terrain_kind == 'soil':
            rel = _soil_micro_relief(gx, gy)
        else:
            rel = _sand_wind_ripples(gx, gy)
        return (nom_top + rel + (w_edge * w_swept) * dh).astype(np.float32)

    # 1. Optional 150-frame Video + 6 keyframes
    if render_videos:
        vw, vh = video_size
        nx_r, ny_r = int(sand_hf_raw.shape[1]), int(sand_hf_raw.shape[2])
        xs = hf_x_raw.astype(np.float32)
        ys = hf_y_raw.astype(np.float32)
        gx, gy = np.meshgrid(xs, ys, indexing='ij')
        hf_xy = np.stack([gx, gy], axis=-1).reshape(-1, 2)
        hf_faces = build_tiled_heightfield_topology(nx_r, ny_r)
        hf_base_r = _smooth_hf_2d(sand_hf_raw[0], passes=2)
        w_edge_r = _edge_feather_weight(gx, gy, x0_hf, x1_hf, y0_hf, y1_hf, margin=0.075)
        uv_hf0 = _compute_unified_ground_uvs(gx, gy, np.zeros_like(hf_base_r))

        deform_v = DeformableMeshSpec(
            faces=np.ascontiguousarray(np.concatenate([rib_faces, hf_faces + V_rib], axis=0), dtype=np.int32),
            num_vertices=V_rib + nx_r * ny_r,
            material=comb_mat,
            uvs=np.ascontiguousarray(np.concatenate([rib_uvs, uv_hf0], axis=0), dtype=np.float32),
            seg_id=2000,
            two_sided=True,
        )
        cfg_v = PbrCameraCfg(
            width=vw, height=vh, fov_y_deg=38.0, supersample=2,
            shadow_samples=4, ao_samples=6, ao_radius=0.14, sun_angular_deg=2.2,
            sun_azimuth_deg=114.0, sun_elevation_deg=24.0,
            sun_intensity=3.45, sun_color=(1.0, 0.92, 0.78),
            fill_intensity=0.18, fill_color=(0.72, 0.80, 0.95),
            ambient_scale=0.46, exposure=cam_exp, fog_density=0.002,
        )
        cam_v = _make_pbr_camera(
            renderer, cfg_v, link_vis, mesh_visuals=mesh_vis + static_meshes,
            deformable_mesh=deform_v, texture_atlas=atlas, hdri=hdri, world=world, batch=1, device=dev,
        )
        writer = _AsyncVideoWriter(mp4_p, vw, vh, fps, use_nv12=bool(getattr(cam_v, '_nv12_capable', False) and hasattr(cam_v, 'rgb_nv12')))
        deform_t = torch.zeros((1, V_rib + nx_r * ny_r, 3), device=dev, dtype=torch.float32)
        body_t = torch.zeros((1, n_bodies, 7), device=dev, dtype=torch.float32)

        # Preload heightfield sequence + static grids on GPU (eliminates ~53 ms/frame CPU stall!)
        sand_hf_t = torch.from_numpy(sand_hf_raw).to(dev)
        x_hist_t = torch.from_numpy(x_610).to(dev)
        gx_t = torch.from_numpy(gx).to(dev)
        gy_t = torch.from_numpy(gy).to(dev)
        grid_xy_flat_t = torch.stack((gx_t, gy_t), dim=-1).reshape(-1, 2).contiguous()
        deform_t[0, V_rib:, :2].copy_(grid_xy_flat_t)
        hf_base_t = _smooth_hf_2d_gpu(sand_hf_t[0], passes=2)
        w_edge_t = torch.from_numpy(w_edge_r).to(dev)
        if terrain_kind == 'mud':
            rel_t = torch.from_numpy(_mud_micro_relief(gx, gy)).to(dev)
        elif terrain_kind == 'soil':
            rel_t = torch.from_numpy(_soil_micro_relief(gx, gy)).to(dev)
        else:
            rel_t = torch.from_numpy(_sand_wind_ripples(gx, gy)).to(dev)

        key_indices = set(np.linspace(0, max(T - 1, 0), 6, dtype=int).tolist())
        keyframes: list[np.ndarray] = []
        eyes_v, tgts_v = _compute_smooth_video_camera_rail(
            x_610, nom_top, travel_dx, n_plates=n_plates, is_v2=is_v2,
        )
        hf_vis_t: torch.Tensor | None = None

        try:
            for fi in range(T):
                xr = x_610[fi]
                rsetup['fill_body_t'](body_t, xr, fi)
                deform_t[0, :V_rib].copy_(torch.from_numpy(rsetup['eval_ribs'](xr, fi)))
                hf_sm_t = _smooth_hf_2d_gpu(sand_hf_t[fi], passes=2)
                hf_vis_t = hf_sm_t if hf_vis_t is None else (0.55 * hf_sm_t + 0.45 * hf_vis_t)
                w_sw_t = _swept_footprint_mask_gpu(grid_xy_flat_t, x_hist_t, fi, n_plates).view(nx_r, ny_r)
                w_m = w_edge_t * w_sw_t
                dh_vis_t = (hf_vis_t - hf_base_t).clamp(-0.028, 0.010)
                hf_b_t = nom_top + rel_t + w_m * dh_vis_t
                deform_t[0, V_rib:, 2].copy_(hf_b_t.reshape(-1))
                if cam_v._def_uvs is not None:
                    rut_t = w_m * _compute_groove_intensity_gpu(hf_vis_t, hf_base_t, terrain_kind)
                    cam_v._def_uvs[V_rib:].copy_(_compute_unified_ground_uvs_gpu(gx_t, gy_t, rut_t).reshape(-1, 2))

                eye = tuple(float(v) for v in eyes_v[fi])
                tgt_t = tuple(float(v) for v in tgts_v[fi])
                cp = look_at_pose(eye, tgt_t, device=dev).reshape(1, 7)
                cam_v.render(body_t, cp, deform_verts=deform_t, readback=('nv12' if writer.use_nv12 else 'none'))
                if writer.use_nv12:
                    writer.write_nv12_gpu(cam_v.rgb_nv12()[0])
                    if fi in key_indices:
                        keyframes.append(_grab_rgb_u8(cam_v).copy())
                else:
                    rgb = _grab_rgb_u8(cam_v)
                    writer.write_rgb(rgb)
                    if fi in key_indices:
                        keyframes.append(rgb.copy())
            writer.finish(keyframes, kf_p, terrain_kind)
        except BaseException:
            writer.abort()
            raise
        _close_camera(cam_v)
        del cam_v
        torch.cuda.empty_cache()

    # 2. Hero 1280x720 2x2 SSAA Establishing Closeup
    if render_closeup:
        fi_cu = min(T - 1, int(round(0.90 * (T - 1))))
        nx_hi, ny_hi = int(sand_hf_raw.shape[1]), int(sand_hf_raw.shape[2])
        gx_hi, gy_hi = np.meshgrid(hf_x_raw, hf_y_raw, indexing='ij')
        hf_base_hi = _smooth_hf_2d(sand_hf_raw[0], passes=2)
        w_edge_hi = _edge_feather_weight(gx_hi, gy_hi, x0_hf, x1_hf, y0_hf, y1_hf, margin=0.075)
        w_swept_cu = _swept_footprint_mask(gx_hi, gy_hi, x_610[:fi_cu + 1], n_plates)
        hf_cu = _compose_hf(sand_hf_raw[fi_cu], hf_base_hi, gx_hi, gy_hi, w_edge_hi, w_swept_cu)
        rut_hi = (w_edge_hi * w_swept_cu) * _compute_groove_intensity(_smooth_hf_2d(sand_hf_raw[fi_cu], passes=2), hf_base_hi, terrain_kind)
        uv_hi = _compute_unified_ground_uvs(gx_hi, gy_hi, rut_hi)
        hf_faces_hi = build_tiled_heightfield_topology(nx_hi, ny_hi)

        deform_hi = DeformableMeshSpec(
            faces=np.ascontiguousarray(np.concatenate([rib_faces, hf_faces_hi + V_rib], axis=0), dtype=np.int32),
            num_vertices=V_rib + nx_hi * ny_hi,
            material=comb_mat,
            uvs=np.ascontiguousarray(np.concatenate([rib_uvs, uv_hi], axis=0), dtype=np.float32),
            seg_id=2000,
            two_sided=True,
        )
        cfg_cu = PbrCameraCfg(
            width=width, height=height, fov_y_deg=37.0, supersample=supersample,
            shadow_samples=4, ao_samples=4, ao_radius=0.16, sun_angular_deg=2.4,
            sun_azimuth_deg=114.0, sun_elevation_deg=24.0,
            sun_intensity=3.45, sun_color=(1.0, 0.92, 0.78),
            fill_intensity=0.18, fill_color=(0.72, 0.80, 0.95),
            ambient_scale=0.52, exposure=cam_exp, fog_density=0.002,
            indirect_bounces=0, gi_samples=0,
        )
        cam_cu = _make_pbr_camera(
            renderer, cfg_cu, link_vis, mesh_visuals=mesh_vis + static_meshes,
            deformable_mesh=deform_hi, texture_atlas=atlas, hdri=hdri, world=world, batch=1, device=dev,
        )
        xr_cu = x_610[fi_cu]
        v_cu = np.empty((V_rib + nx_hi * ny_hi, 3), dtype=np.float32)
        v_cu[:V_rib] = rsetup['eval_ribs'](xr_cu, fi_cu)
        v_cu[V_rib:, :2] = np.stack([gx_hi, gy_hi], axis=-1).reshape(-1, 2)
        v_cu[V_rib:, 2] = hf_cu.reshape(-1)
        cu_eye, cu_tgt, _ = _front34_camera_pose(
            xr_cu, nom_top, travel_dx, mode='closeup', n_plates=n_plates, is_v2=is_v2,
        )
        cp_cu = look_at_pose(cu_eye, cu_tgt, device=dev).reshape(1, 7)
        body_cu = torch.zeros((1, n_bodies, 7), device=dev, dtype=torch.float32)
        rsetup['fill_body_t'](body_cu, xr_cu, fi_cu)
        cam_cu.render(
            body_cu, cp_cu,
            deform_verts=torch.from_numpy(v_cu).to(dev).unsqueeze(0),
        )
        Image.fromarray(_grab_rgb_u8(cam_cu), mode='RGB').save(cu_p)
        _close_camera(cam_cu)
        del cam_cu
        torch.cuda.empty_cache()
    return {'mp4': str(mp4_p), 'keyframes': str(kf_p), 'closeup': str(cu_p)}


# ---------------------------------------------------------------------------
# Terrain 3: Discrete 3D Movable Pebbles / Gravel COBBLES (All-Over Ground!)
# ---------------------------------------------------------------------------
def _render_gravel_terrain(
    traj_npz: Path,
    *,
    out_dir: Path,
    width: int,
    height: int,
    supersample: int,
    video_size: tuple[int, int] = (960, 540),
    render_videos: bool = True,
    render_closeup: bool = True,
    robot: str = 'auto',
    device: str = 'cuda',
    renderer: str = 'auto',
) -> dict[str, Any]:
    dev = torch.device(device)
    data = np.load(traj_npz)
    x_610 = np.asarray(data['x_610'], dtype=np.float32)
    stone_pos = np.asarray(data['stone_pos'], dtype=np.float32)
    stone_quat = np.asarray(data['stone_quat'], dtype=np.float32)
    stone_radii = np.asarray(data['stone_radii'], dtype=np.float32)
    strip_nodes = np.asarray(data['strip_nodes'], dtype=np.int64)
    transforms = np.asarray(data['transforms'], dtype=np.float64)
    anchors = np.asarray(data['anchors'], dtype=np.float64)
    guides = np.asarray(data['guides'], dtype=np.float64)
    mounts = np.asarray(data['wheel_mounts'], dtype=np.float64)
    fps = int(round(float(np.asarray(data['fps']).item()))) if 'fps' in data else 30
    bb = np.asarray(data['bed_bounds'], dtype=np.float64)
    x0, x1, y0, y1, z_bot = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]), float(bb[4])

    T, Ns, _ = stone_pos.shape
    k_mesh = Ns
    top_idx = np.arange(Ns, dtype=np.int64)
    deep_idx = np.empty(0, dtype=np.int64)

    wide_tex = make_wide_ground_texture('gravel', size=1024)
    gravel_tex = make_serpworm_gravel_multimat_texture(size=1024)
    atlas = TextureAtlas(
        textures=[
            make_anodized_black_plate_texture(size=1024),
            make_matte_rubber_texture(size=1024),
            wide_tex,
            gravel_tex,
        ],
        tex_size=1024,
    )
    gravel_tid = atlas.texture_id(gravel_tex.name)
    wide_tid = atlas.texture_id(wide_tex.name)
    hdri = make_outdoor_daylight_hdri(
        width=256, height=128, sun_azimuth_deg=114.0, sun_elevation_deg=24.0, intensity=1.18,
    )
    rsetup = _make_robot_visuals_and_deform_setup(
        robot, data, mounts, strip_nodes, transforms, anchors, guides, atlas,
    )
    is_v2 = rsetup['is_v2']
    n_plates = rsetup['n_plates']
    n_bodies = rsetup['n_bodies']
    link_vis, mesh_vis = rsetup['link_vis'], rsetup['mesh_vis']

    rib_faces, rib_uvs = rsetup['rib_faces'], rsetup['rib_uvs']
    V_rib = int(rib_uvs.shape[0])

    # Build exact DEM cobble geometry & mineral UV distribution FIRST so surrounding
    # tiles are cloned directly from settled undisturbed DEM cobbles (100% identical look).
    tmpl_v, tmpl_f = _build_natural_cobble_template()
    rng_s = np.random.default_rng(771)
    scales_raw = rng_s.uniform(0.84, 1.32, size=(k_mesh, 3)).astype(np.float32)
    scales_raw[:, 2] *= 0.78
    geom_mean = np.prod(scales_raw, axis=-1, keepdims=True) ** (1.0 / 3.0)
    stone_scales = (scales_raw / geom_mean) * stone_radii[top_idx, None] * 1.14
    local_v = (tmpl_v[None, :, :] * stone_scales[:, None, :]).astype(np.float32)
    local_v += rng_s.uniform(-0.07, 0.07, size=local_v.shape).astype(np.float32) * stone_radii[top_idx, None, None]

    # Natural flat-side-up base orientation
    yaw0 = rng_s.uniform(0.0, 2.0 * math.pi, size=k_mesh).astype(np.float32)
    pitch0 = rng_s.uniform(-0.45, 0.45, size=k_mesh).astype(np.float32)
    cy0, sy0 = np.cos(yaw0), np.sin(yaw0)
    cp0, sp0 = np.cos(pitch0), np.sin(pitch0)
    R_flat0_np = np.zeros((k_mesh, 3, 3), dtype=np.float32)
    R_flat0_np[:, 0, 0], R_flat0_np[:, 0, 1], R_flat0_np[:, 0, 2] = cy0 * cp0, -sy0, cy0 * sp0
    R_flat0_np[:, 1, 0], R_flat0_np[:, 1, 1], R_flat0_np[:, 1, 2] = sy0 * cp0, cy0, sy0 * sp0
    R_flat0_np[:, 2, 0], R_flat0_np[:, 2, 2] = -sp0, cp0

    band_centers = np.array([0.34, 0.485, 0.635, 0.78, 0.92], dtype=np.float32)
    stone_bands = rng_s.integers(0, len(band_centers), size=k_mesh)
    stone_uvs = np.empty((k_mesh, 12, 2), dtype=np.float32)
    uc_live = band_centers[stone_bands][:, None]
    stone_uvs[:, :, 0] = np.clip(uc_live + 0.045 * np.sign(tmpl_v[None, :, 0]), 0.28, 0.99)
    stone_uvs[:, :, 1] = 0.5 + 0.42 * tmpl_v[None, :, 2]

    fi_ref = min(T - 1, int(round(0.90 * (T - 1))))
    sp_ref = stone_pos[fi_ref]
    verts_ref_all = (np.einsum('kij,kvj->kvi', R_flat0_np, local_v) + sp_ref[:, None, :]).astype(np.float32)

    def _crop_dem_tile(mask: np.ndarray, cx: float, cy: float, name: str) -> TriangleMeshAsset:
        sel = np.flatnonzero(mask)
        n_sel = int(sel.size)
        v_sel = verts_ref_all[sel].copy()
        v_sel[:, :, 0] -= float(cx)
        v_sel[:, :, 1] -= float(cy)
        uv_sel = stone_uvs[sel].reshape(-1, 2).astype(np.float32)
        f_sel = (tmpl_f[None, :, :] + (np.arange(n_sel, dtype=np.int32) * 12)[:, None, None]).reshape(-1, 3)
        return TriangleMeshAsset(
            name=name,
            vertices=np.ascontiguousarray(v_sel.reshape(-1, 3), dtype=np.float32),
            faces=np.ascontiguousarray(f_sel, dtype=np.int32),
            uvs=np.ascontiguousarray(uv_sel, dtype=np.float32),
        )

    # Extract 0.72 m x 0.72 m untouched settled DEM patch from tail-behind zone [x0+0.04, x0+0.76]
    x_lo_c, x_hi_c = x0 + 0.04, x0 + 0.76
    cx_tile = 0.5 * (x_lo_c + x_hi_c)
    sq_mask = (sp_ref[:, 0] >= x_lo_c) & (sp_ref[:, 0] <= x_hi_c) & (sp_ref[:, 1] >= -0.36) & (sp_ref[:, 1] <= 0.36)
    end_mask = (sp_ref[:, 0] >= x_lo_c) & (sp_ref[:, 0] <= x_hi_c)
    sq_tile = _crop_dem_tile(sq_mask, cx_tile, 0.0, 'cobble_sq_tile')
    end_tile = _crop_dem_tile(end_mask, cx_tile, 0.5 * (y0 + y1), 'cobble_end_tile')

    # Single continuous pebble-fines sub-base at z_bot - 0.002 under BOTH live bed and outer tiles
    wide_ring = _build_wide_open_ground_ring(x0, x1, y0, y1, z_bot - 0.002, 'gravel')
    wide_mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.0, roughness=0.86).with_texture(
        wide_tid, uv_scale=(1.0, 1.0), normal_strength=1.25,
    )
    cobble_mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.0, roughness=0.78).with_texture(
        gravel_tid, uv_scale=(1.0, 1.0), normal_strength=1.05,
    )
    static_meshes = [
        MeshVisualSpec.static(wide_ring, wide_mat, seg_id=0),
    ] + _surrounding_tile_instances(x0, x1, y0, y1, sq_tile, end_tile, cobble_mat, tile_sz=0.725)

    stone_faces = (tmpl_f[None, :, :] + (np.arange(k_mesh, dtype=np.int32) * 12)[:, None, None]).reshape(-1, 3)
    comb_faces = np.ascontiguousarray(np.concatenate([rib_faces, stone_faces + V_rib], axis=0), dtype=np.int32)
    comb_uvs = np.ascontiguousarray(np.concatenate([rib_uvs, stone_uvs.reshape(-1, 2)], axis=0), dtype=np.float32)
    V_tot = V_rib + k_mesh * 12

    local_v_t = torch.from_numpy(local_v).to(dev)
    top_idx_t = torch.from_numpy(top_idx.astype(np.int64)).to(dev)
    R_flat0_t = torch.from_numpy(R_flat0_np).to(dev)
    sp_ref_t = torch.from_numpy(sp_ref).to(dev)[top_idx_t]
    ref_xy_t = sp_ref_t[:, :2].contiguous()
    q0_t = torch.from_numpy(stone_quat[0]).to(dev)[top_idx_t]
    q0_conj_t = torch.stack((-q0_t[:, 0], -q0_t[:, 1], -q0_t[:, 2], q0_t[:, 3]), dim=-1)

    def _quat_mul_t(qa: torch.Tensor, qb: torch.Tensor) -> torch.Tensor:
        return torch.stack((
            qa[:, 3] * qb[:, 0] + qa[:, 0] * qb[:, 3] + qa[:, 1] * qb[:, 2] - qa[:, 2] * qb[:, 1],
            qa[:, 3] * qb[:, 1] - qa[:, 0] * qb[:, 2] + qa[:, 1] * qb[:, 3] + qa[:, 2] * qb[:, 0],
            qa[:, 3] * qb[:, 2] + qa[:, 0] * qb[:, 1] - qa[:, 1] * qb[:, 0] + qa[:, 2] * qb[:, 3],
            qa[:, 3] * qb[:, 3] - qa[:, 0] * qb[:, 0] - qa[:, 1] * qb[:, 1] - qa[:, 2] * qb[:, 2],
        ), dim=-1)

    def _swept_stone_weights(x_hist: np.ndarray) -> torch.Tensor:
        fi_last = int(x_hist.shape[0]) - 1
        stride = max(1, fi_last // 48)
        idxs = np.unique(np.append(np.arange(0, fi_last + 1, stride, dtype=int), fi_last))
        pts = x_hist[idxs, :n_plates, :2].reshape(-1, 2)
        pts_all = torch.from_numpy(np.ascontiguousarray(pts)).to(dev)
        d2 = torch.cdist(ref_xy_t, pts_all, p=2.0).min(dim=1).values
        t = 1.0 - torch.clamp((d2 - 0.075) / 0.040, 0.0, 1.0)
        return (t * t * (3.0 - 2.0 * t)).unsqueeze(-1)

    def _xform_stones_gpu(pos_np: np.ndarray, q_np: np.ndarray, x_hist: np.ndarray) -> torch.Tensor:
        w_sw = _swept_stone_weights(x_hist)
        p_live = torch.from_numpy(pos_np).to(dev)[top_idx_t]
        p_t = w_sw * p_live + (1.0 - w_sw) * sp_ref_t

        q_live = torch.from_numpy(q_np).to(dev)[top_idx_t]
        q_rel = _quat_mul_t(q_live, q0_conj_t)
        q_rel = torch.where(q_rel[:, 3:4] < 0.0, -q_rel, q_rel)
        q_id = torch.tensor((0.0, 0.0, 0.0, 1.0), device=dev, dtype=torch.float32).expand_as(q_rel)
        q_blend = w_sw * q_rel + (1.0 - w_sw) * q_id
        q_blend = q_blend / q_blend.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        qx, qy, qz, qw = q_blend[:, 0], q_blend[:, 1], q_blend[:, 2], q_blend[:, 3]
        xx, yy, zz = qx * qx, qy * qy, qz * qz
        xy, xz, yz = qx * qy, qx * qz, qy * qz
        wx, wy, wz = qw * qx, qw * qy, qw * qz
        R_rel = torch.stack((
            torch.stack((1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)), dim=-1),
            torch.stack((2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)), dim=-1),
            torch.stack((2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)), dim=-1),
        ), dim=-2)
        R = torch.bmm(R_rel, R_flat0_t)
        world_v = torch.einsum('kij,kvj->kvi', R, local_v_t) + p_t[:, None, :]
        return world_v.reshape(-1, 3)

    deform_spec = DeformableMeshSpec(
        faces=comb_faces, num_vertices=V_tot, material=cobble_mat, uvs=comb_uvs, seg_id=2000, two_sided=True,
    )
    nom_top = float(np.quantile(stone_pos[0, :, 2] + stone_radii, 0.90))
    part_spec = None
    if deep_idx.size > 0:
        part_spec = ParticleCloudVisualSpec(
            max_particles=int(deep_idx.size),
            radius=float(np.mean(stone_radii)) * 0.76,
            material=PbrMaterial((0.34, 0.32, 0.29), metallic=0.0, roughness=0.92),
            grid_min=(x0 - 0.02, y0 - 0.02, z_bot - 0.01),
            grid_max=(x1 + 0.02, y1 + 0.02, nom_top + 0.04),
            grid_dims=(88, 36, 8),
            max_per_cell=32,
            color_jitter=0.14,
            seg_id=3000,
        )

    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=z_bot - 0.25, mat_id=4)])
    p0_mean = x_610[0, :n_plates, :3].mean(axis=0)
    pT_mean = x_610[-1, :n_plates, :3].mean(axis=0)
    travel_dx = float(pT_mean[0] - p0_mean[0])

    mp4_p = out_dir / 'terrain_gravel_demo.mp4'
    kf_p = out_dir / 'terrain_gravel_keyframes.png'
    cu_p = out_dir / 'terrain_gravel_closeup.png'
    deform_t = torch.zeros((1, V_tot, 3), device=dev, dtype=torch.float32)
    part_t = torch.zeros((1, int(deep_idx.size), 3), device=dev, dtype=torch.float32) if part_spec is not None else None

    if render_videos:
        vw, vh = video_size
        cfg_v = PbrCameraCfg(
            width=vw, height=vh, fov_y_deg=38.0, supersample=2,
            shadow_samples=4, ao_samples=6, ao_radius=0.14, sun_angular_deg=2.2,
            sun_azimuth_deg=114.0, sun_elevation_deg=24.0,
            sun_intensity=3.45, sun_color=(1.0, 0.92, 0.78),
            fill_intensity=0.18, fill_color=(0.72, 0.80, 0.95),
            ambient_scale=0.46, exposure=1.02, fog_density=0.002,
        )
        cam_v = _make_pbr_camera(
            renderer, cfg_v, link_vis, mesh_visuals=mesh_vis + static_meshes,
            deformable_mesh=deform_spec, particle_visual=part_spec,
            texture_atlas=atlas, hdri=hdri, world=world, batch=1, device=dev,
        )
        writer = _AsyncVideoWriter(mp4_p, vw, vh, fps, use_nv12=bool(getattr(cam_v, '_nv12_capable', False) and hasattr(cam_v, 'rgb_nv12')))
        body_t = torch.zeros((1, n_bodies, 7), device=dev, dtype=torch.float32)
        key_indices = set(np.linspace(0, max(T - 1, 0), 6, dtype=int).tolist())
        keyframes: list[np.ndarray] = []

        eyes_v, tgts_v = _compute_smooth_video_camera_rail(
            x_610, nom_top, travel_dx, n_plates=n_plates, is_v2=is_v2,
        )

        try:
            for fi in range(T):
                xr = x_610[fi]
                rsetup['fill_body_t'](body_t, xr, fi)
                deform_t[0, :V_rib].copy_(torch.from_numpy(rsetup['eval_ribs'](xr, fi)))
                deform_t[0, V_rib:].copy_(_xform_stones_gpu(stone_pos[fi], stone_quat[fi], x_610[:fi + 1]))
                if part_t is not None:
                    part_t[0].copy_(torch.from_numpy(stone_pos[fi, deep_idx]))

                eye = tuple(float(v) for v in eyes_v[fi])
                tgt_t = tuple(float(v) for v in tgts_v[fi])
                cp = look_at_pose(eye, tgt_t, device=dev).reshape(1, 7)
                cam_v.render(body_t, cp, deform_verts=deform_t, particle_pos=part_t, readback=('nv12' if writer.use_nv12 else 'none'))
                if writer.use_nv12:
                    writer.write_nv12_gpu(cam_v.rgb_nv12()[0])
                    if fi in key_indices:
                        keyframes.append(_grab_rgb_u8(cam_v).copy())
                else:
                    rgb = _grab_rgb_u8(cam_v)
                    writer.write_rgb(rgb)
                    if fi in key_indices:
                        keyframes.append(rgb.copy())
            writer.finish(keyframes, kf_p, 'gravel')
        except BaseException:
            writer.abort()
            raise
        _close_camera(cam_v)
        del cam_v
        torch.cuda.empty_cache()

    # 2. Hero 1280x720 2x2 SSAA Closeup
    if render_closeup:
        fi_cu = min(T - 1, int(round(0.90 * (T - 1))))
        cfg_cu = PbrCameraCfg(
            width=width, height=height, fov_y_deg=37.0, supersample=supersample,
            shadow_samples=4, ao_samples=4, ao_radius=0.16, sun_angular_deg=2.4,
            sun_azimuth_deg=114.0, sun_elevation_deg=24.0,
            sun_intensity=3.45, sun_color=(1.0, 0.92, 0.78),
            fill_intensity=0.18, fill_color=(0.72, 0.80, 0.95),
            ambient_scale=0.52, exposure=1.02, fog_density=0.002,
            indirect_bounces=0, gi_samples=0,
        )
        cam_cu = _make_pbr_camera(
            renderer, cfg_cu, link_vis, mesh_visuals=mesh_vis + static_meshes,
            deformable_mesh=deform_spec, particle_visual=part_spec,
            texture_atlas=atlas, hdri=hdri, world=world, batch=1, device=dev,
        )
        xr_cu = x_610[fi_cu]
        deform_t[0, :V_rib].copy_(torch.from_numpy(rsetup['eval_ribs'](xr_cu, fi_cu)))
        deform_t[0, V_rib:].copy_(_xform_stones_gpu(stone_pos[fi_cu], stone_quat[fi_cu], x_610[:fi_cu + 1]))
        if part_t is not None:
            part_t[0].copy_(torch.from_numpy(stone_pos[fi_cu, deep_idx]))
        cu_eye, cu_tgt, _ = _front34_camera_pose(
            xr_cu, nom_top, travel_dx, mode='closeup', n_plates=n_plates, is_v2=is_v2,
        )
        cp_cu = look_at_pose(cu_eye, cu_tgt, device=dev).reshape(1, 7)
        body_cu = torch.zeros((1, n_bodies, 7), device=dev, dtype=torch.float32)
        rsetup['fill_body_t'](body_cu, xr_cu, fi_cu)
        cam_cu.render(body_cu, cp_cu, deform_verts=deform_t, particle_pos=part_t)
        Image.fromarray(_grab_rgb_u8(cam_cu), mode='RGB').save(cu_p)
        _close_camera(cam_cu)
        del cam_cu
        torch.cuda.empty_cache()
    return {'mp4': str(mp4_p), 'keyframes': str(kf_p), 'closeup': str(cu_p)}


# ---------------------------------------------------------------------------
# Terrain 4: Living Compliant Grass + Root-Mat Turf (150,000+ Meadow Blades!)
# ---------------------------------------------------------------------------
def _render_grass_terrain(
    traj_npz: Path,
    *,
    out_dir: Path,
    width: int,
    height: int,
    supersample: int,
    video_size: tuple[int, int] = (960, 540),
    render_videos: bool = True,
    render_closeup: bool = True,
    robot: str = 'auto',
    device: str = 'cuda',
    renderer: str = 'auto',
) -> dict[str, Any]:
    from flexgraph.continuum.grass_gpu import GrassTurfGpuSolver

    dev = torch.device(device)
    data = np.load(traj_npz)
    x_610 = np.asarray(data['x_610'], dtype=np.float32)
    blade_dpsi = np.asarray(data['blade_dpsi'], dtype=np.float32)
    soil_hf = np.asarray(data['soil_hf'], dtype=np.float32)
    soil_pl = np.asarray(data['soil_pl'], dtype=np.float32)
    root_xy = np.asarray(data['root_xy'], dtype=np.float32)
    blade_len = np.asarray(data['blade_len'], dtype=np.float32)
    blade_width = np.asarray(data['blade_width'], dtype=np.float32)
    blade_yaw = np.asarray(data['blade_yaw'], dtype=np.float32)
    M = int(np.asarray(data['num_grass_segments'] if 'num_grass_segments' in data else data['num_segments']).item())
    strip_nodes = np.asarray(data['strip_nodes'], dtype=np.int64)
    transforms = np.asarray(data['transforms'], dtype=np.float64)
    anchors = np.asarray(data['anchors'], dtype=np.float64)
    guides = np.asarray(data['guides'], dtype=np.float64)
    mounts = np.asarray(data['wheel_mounts'], dtype=np.float64)
    fps = int(round(float(np.asarray(data['fps']).item()))) if 'fps' in data else 30

    bb = np.asarray(data['bed_bounds'], dtype=np.float64)
    x0, x1, y0, y1, z_bot, z0 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]), float(bb[4]), float(bb[5])
    T, N_b, _, _ = blade_dpsi.shape

    wide_tex = make_wide_ground_texture('grass', size=1024)
    grass_tex = make_serpworm_grass_multimat_texture(size=1024)
    atlas = TextureAtlas(
        textures=[
            make_anodized_black_plate_texture(size=1024),
            make_matte_rubber_texture(size=1024),
            wide_tex,
            grass_tex,
        ],
        tex_size=1024,
    )
    grass_tid = atlas.texture_id(grass_tex.name)
    wide_tid = atlas.texture_id(wide_tex.name)
    hdri = make_outdoor_daylight_hdri(
        width=256, height=128, sun_azimuth_deg=114.0, sun_elevation_deg=24.0, intensity=1.18,
    )
    rsetup = _make_robot_visuals_and_deform_setup(
        robot, data, mounts, strip_nodes, transforms, anchors, guides, atlas,
    )
    is_v2 = rsetup['is_v2']
    n_plates = rsetup['n_plates']
    n_bodies = rsetup['n_bodies']
    link_vis, mesh_vis = rsetup['link_vis'], rsetup['mesh_vis']

    dens_live = float(N_b) / max((x1 - x0) * (y1 - y0), 1e-6)
    bl_range = (float(blade_len.min()), float(blade_len.max()))
    bw_range = (1.15 * float(blade_width.min()), 1.40 * float(blade_width.max()))
    wide_ring = _build_wide_open_ground_ring(x0, x1, y0, y1, z0, 'grass')
    sq_grass = _pack_grass_tuft_tile_mesh(
        0.90, 0.90, z0, num_tufts=int(round(dens_live * 0.90 * 0.90)),
        length_range=bl_range, width_range=bw_range, seed=9931, name='grass_sq_tile',
    )
    end_grass = _pack_grass_tuft_tile_mesh(
        0.90, float(y1 - y0), z0, num_tufts=int(round(dens_live * 0.90 * float(y1 - y0))),
        length_range=bl_range, width_range=bw_range, seed=9932, name='grass_end_tile',
    )
    collar_grass = _build_grass_collar_mesh(x0, x1, y0, y1, z0, num_tufts=460, seed=9945)
    wide_mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.0, roughness=0.88).with_texture(
        wide_tid, uv_scale=(1.0, 1.0), normal_strength=1.0,
    )
    comb_mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.0, roughness=0.56).with_texture(
        grass_tid, uv_scale=(1.0, 1.0), normal_strength=0.80,
    )
    static_meshes = [
        MeshVisualSpec.static(wide_ring, wide_mat, seg_id=0),
        MeshVisualSpec.static(collar_grass, comb_mat, seg_id=0),
    ] + _surrounding_tile_instances(x0, x1, y0, y1, sq_grass, end_grass, comb_mat)

    rib_faces, rib_uvs = rsetup['rib_faces'], rsetup['rib_uvs']
    V_rib = int(rib_uvs.shape[0])

    nx_s_r, ny_s_r = 104, 44
    xs_s = np.linspace(x0, x1, nx_s_r, dtype=np.float32)
    ys_s = np.linspace(y0, y1, ny_s_r, dtype=np.float32)
    gxs, gys = np.meshgrid(xs_s, ys_s, indexing='ij')
    w_edge_s = _edge_feather_weight(gxs, gys, x0, x1, y0, y1, margin=0.06)
    soil_xy = np.stack([gxs, gys], axis=-1).reshape(-1, 2)
    soil_faces = build_tiled_heightfield_topology(nx_s_r, ny_s_r)
    V_soil = nx_s_r * ny_s_r
    soil_uvs0 = np.stack([
        np.full(V_soil, 0.30, dtype=np.float32),
        0.05 + 0.90 * (0.5 + 0.5 * np.sin(soil_xy[:, 0] * 14.0)),
    ], axis=-1).astype(np.float32)

    nx_sim, ny_sim = int(soil_hf.shape[1]), int(soil_hf.shape[2])
    inv_dx_s = 1.0 / max((x1 - x0) / float(nx_sim), 1e-9)
    inv_dy_s = 1.0 / max((y1 - y0) / float(ny_sim), 1e-9)

    def _make_live_tufts(mult: int):
        rng_g = np.random.default_rng(2027)
        xy_list = [root_xy]
        len_list = [blade_len]
        wid_list = [1.35 * blade_width]
        yaw_list = [blade_yaw]
        for k_m, sc_l, y_deg in ((1, 0.78, +58.0), (2, 0.90, -58.0))[:mult - 1]:
            _ = k_m
            rr = rng_g.uniform(0.004, 0.011, size=N_b).astype(np.float32)
            aa = rng_g.uniform(0.0, 2.0 * math.pi, size=N_b).astype(np.float32)
            xy_k = np.stack([
                np.clip(root_xy[:, 0] + rr * np.cos(aa), x0 + 0.004, x1 - 0.004),
                np.clip(root_xy[:, 1] + rr * np.sin(aa), y0 + 0.004, y1 - 0.004),
            ], axis=-1)
            xy_list.append(xy_k)
            len_list.append(sc_l * blade_len)
            wid_list.append(1.25 * blade_width)
            yaw_list.append((blade_yaw + math.radians(y_deg) + rng_g.uniform(-0.22, 0.22, size=N_b)).astype(np.float32))

        rxy_v = np.concatenate(xy_list, axis=0)
        blen_v = np.concatenate(len_list, axis=0)
        bwid_v = np.concatenate(wid_list, axis=0)
        byaw_v = np.concatenate(yaw_list, axis=0)
        N_vis = mult * N_b

        droop_v = np.zeros((N_vis, M, 2), dtype=np.float32)
        if mult > 1:
            amp_side = rng_g.uniform(0.05, 0.09, size=(mult - 1) * N_b).astype(np.float32)
            y_side = byaw_v[N_b:]
            seg_w = np.linspace(0.6, 1.3, M, dtype=np.float32)[None, :]
            droop_v[N_b:, :, 0] = (amp_side * np.cos(y_side))[:, None] * seg_w
            droop_v[N_b:, :, 1] = (amp_side * np.sin(y_side))[:, None] * seg_w

        droop_v_t = torch.from_numpy(droop_v).to(dev)
        b_faces, b_uvs = GrassTurfGpuSolver.build_blade_mesh_topology(N_vis, M, u_band=(0.53, 0.97), seed=2026)
        root_t = torch.from_numpy(rxy_v).to(dev)
        l_seg_t = torch.from_numpy(blen_v / float(M)).to(dev).view(N_vis, 1, 1)
        bw_t = torch.from_numpy(bwid_v).to(dev)
        yaw_t = torch.from_numpy(byaw_v).to(dev)
        side_t = torch.stack((-torch.sin(yaw_t), torch.cos(yaw_t), torch.zeros_like(yaw_t)), dim=-1)

        fx_r = ((root_t[:, 0] - x0) * inv_dx_s).clamp(0.0, float(nx_sim - 1))
        fy_r = ((root_t[:, 1] - y0) * inv_dy_s).clamp(0.0, float(ny_sim - 1))
        i0_r = torch.floor(fx_r).long()
        j0_r = torch.floor(fy_r).long()
        i1_r = (i0_r + 1).clamp_max(nx_sim - 1)
        j1_r = (j0_r + 1).clamp_max(ny_sim - 1)
        wx_r = fx_r - i0_r.float()
        wy_r = fy_r - j0_r.float()

        def _eval(dpsi_np: np.ndarray, soil_np: np.ndarray) -> torch.Tensor:
            dp = torch.from_numpy(dpsi_np).to(dev).repeat(mult, 1, 1) + droop_v_t
            sz_t = torch.from_numpy(soil_np).to(dev)
            rz = (
                (1.0 - wx_r) * ((1.0 - wy_r) * sz_t[i0_r, j0_r] + wy_r * sz_t[i0_r, j1_r])
                + wx_r * ((1.0 - wy_r) * sz_t[i1_r, j0_r] + wy_r * sz_t[i1_r, j1_r])
            )
            psi = torch.cumsum(dp, dim=1)
            phi = torch.linalg.vector_norm(psi, dim=-1).clamp_min(1e-12)
            sinc = torch.where(phi < 1e-3, 1.0 - (phi * phi) / 6.0, torch.sin(phi) / phi)
            tang = torch.stack((sinc * psi[..., 0], sinc * psi[..., 1], torch.cos(phi)), dim=-1)
            p0 = torch.stack((root_t[:, 0], root_t[:, 1], rz), dim=-1).unsqueeze(1)
            nodes = torch.cat((p0, p0 + torch.cumsum(tang * l_seg_t, dim=1)), dim=1)
            cols = []
            for m in range(M):
                taper = max(0.18, 1.0 - 0.72 * ((float(m) / float(M)) ** 1.35))
                hw = (0.5 * taper * bw_t).unsqueeze(-1)
                pm = nodes[:, m, :]
                cols.append(pm - hw * side_t)
                cols.append(pm + hw * side_t)
            cols.append(nodes[:, M, :])
            return torch.stack(cols, dim=1).reshape(-1, 3)

        return N_vis * (2 * M + 1), b_faces, b_uvs, _eval

    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=z_bot - 0.25, mat_id=2)])
    p0_mean = x_610[0, :n_plates, :3].mean(axis=0)
    pT_mean = x_610[-1, :n_plates, :3].mean(axis=0)
    travel_dx = float(pT_mean[0] - p0_mean[0])

    mp4_p = out_dir / 'terrain_grass_demo.mp4'
    kf_p = out_dir / 'terrain_grass_keyframes.png'
    cu_p = out_dir / 'terrain_grass_closeup.png'
    soil_xy_t = torch.from_numpy(soil_xy).to(dev)

    # 1. Video + Keyframes
    if render_videos:
        V_b2, bf2, buv2, eval_b2 = _make_live_tufts(3)
        V_tot_v = V_rib + V_soil + V_b2
        comb_faces_v = np.ascontiguousarray(np.concatenate([rib_faces, soil_faces + V_rib, bf2 + (V_rib + V_soil)], axis=0), dtype=np.int32)
        comb_uvs_v = np.ascontiguousarray(np.concatenate([rib_uvs, soil_uvs0, buv2], axis=0), dtype=np.float32)
        deform_v = DeformableMeshSpec(faces=comb_faces_v, num_vertices=V_tot_v, material=comb_mat, uvs=comb_uvs_v, seg_id=2000, two_sided=True)
        vw, vh = video_size
        cfg_v = PbrCameraCfg(
            width=vw, height=vh, fov_y_deg=38.0, supersample=2,
            shadow_samples=4, ao_samples=6, ao_radius=0.14, sun_angular_deg=2.2,
            sun_azimuth_deg=114.0, sun_elevation_deg=24.0,
            sun_intensity=3.45, sun_color=(1.0, 0.92, 0.78),
            fill_intensity=0.18, fill_color=(0.74, 0.82, 0.96),
            ambient_scale=0.46, exposure=1.04, fog_density=0.002,
        )
        cam_v = _make_pbr_camera(
            renderer, cfg_v, link_vis, mesh_visuals=mesh_vis + static_meshes,
            deformable_mesh=deform_v, texture_atlas=atlas, hdri=hdri, world=world, batch=1, device=dev,
        )
        writer = _AsyncVideoWriter(mp4_p, vw, vh, fps, use_nv12=bool(getattr(cam_v, '_nv12_capable', False) and hasattr(cam_v, 'rgb_nv12')))
        body_t = torch.zeros((1, n_bodies, 7), device=dev, dtype=torch.float32)
        deform_t = torch.zeros((1, V_tot_v, 3), device=dev, dtype=torch.float32)
        deform_t[0, V_rib:V_rib + V_soil, :2].copy_(soil_xy_t)
        key_indices = set(np.linspace(0, max(T - 1, 0), 6, dtype=int).tolist())
        keyframes: list[np.ndarray] = []

        # Preload soil grids onto GPU for fast bilinear resampling & swept footprint mask
        soil_hf_t = torch.from_numpy(soil_hf).to(dev)
        soil_pl_t = torch.from_numpy(soil_pl).to(dev)
        x_hist_t = torch.from_numpy(x_610).to(dev)
        w_edge_st = torch.from_numpy(w_edge_s).to(dev)
        eyes_v, tgts_v = _compute_smooth_video_camera_rail(
            x_610, z0, travel_dx, n_plates=n_plates, is_v2=is_v2,
        )

        try:
            for fi in range(T):
                xr = x_610[fi]
                rsetup['fill_body_t'](body_t, xr, fi)
                deform_t[0, :V_rib].copy_(torch.from_numpy(rsetup['eval_ribs'](xr, fi)))
                w_sw_g = _swept_footprint_mask_gpu(soil_xy_t, x_hist_t, fi, n_plates).view(nx_s_r, ny_s_r)
                w_mg = w_edge_st * w_sw_g
                shf_res = torch.nn.functional.interpolate(
                    soil_hf_t[fi].unsqueeze(0).unsqueeze(0), size=(nx_s_r, ny_s_r), mode='bilinear', align_corners=True
                )[0, 0]
                spl_res = torch.nn.functional.interpolate(
                    soil_pl_t[fi].unsqueeze(0).unsqueeze(0), size=(nx_s_r, ny_s_r), mode='bilinear', align_corners=True
                )[0, 0]
                shf_t = z0 + w_mg * (shf_res - z0)
                spl_t = w_mg * spl_res
                deform_t[0, V_rib:V_rib + V_soil, 2].copy_(shf_t.reshape(-1))
                deform_t[0, V_rib + V_soil:].copy_(eval_b2(blade_dpsi[fi], soil_hf[fi]))

                if cam_v._def_uvs is not None:
                    comp_st = (torch.maximum(spl_t, z0 - shf_t) / 0.004).clamp(0.0, 1.0).reshape(-1)
                    cam_v._def_uvs[V_rib:V_rib + V_soil, 0].copy_(0.28 + 0.19 * comp_st)

                eye = tuple(float(v) for v in eyes_v[fi])
                tgt_t = tuple(float(v) for v in tgts_v[fi])
                cp = look_at_pose(eye, tgt_t, device=dev).reshape(1, 7)
                cam_v.render(body_t, cp, deform_verts=deform_t, readback=('nv12' if writer.use_nv12 else 'none'))
                if writer.use_nv12:
                    writer.write_nv12_gpu(cam_v.rgb_nv12()[0])
                    if fi in key_indices:
                        keyframes.append(_grab_rgb_u8(cam_v).copy())
                else:
                    rgb = _grab_rgb_u8(cam_v)
                    writer.write_rgb(rgb)
                    if fi in key_indices:
                        keyframes.append(rgb.copy())
            writer.finish(keyframes, kf_p, 'grass')
        except BaseException:
            writer.abort()
            raise
        _close_camera(cam_v)
        del cam_v, deform_t
        torch.cuda.empty_cache()

    # 2. Hero 1280x720 2x2 SSAA Closeup
    if render_closeup:
        fi_cu = min(T - 1, int(round(0.90 * (T - 1))))
        V_b3, bf3, buv3, eval_b3 = _make_live_tufts(3)
        V_tot_cu = V_rib + V_soil + V_b3
        comb_faces_cu = np.ascontiguousarray(np.concatenate([rib_faces, soil_faces + V_rib, bf3 + (V_rib + V_soil)], axis=0), dtype=np.int32)
        comb_uvs_cu = np.ascontiguousarray(np.concatenate([rib_uvs, soil_uvs0, buv3], axis=0), dtype=np.float32)
        deform_cu = DeformableMeshSpec(faces=comb_faces_cu, num_vertices=V_tot_cu, material=comb_mat, uvs=comb_uvs_cu, seg_id=2000, two_sided=True)

        cfg_cu = PbrCameraCfg(
            width=width, height=height, fov_y_deg=37.0, supersample=supersample,
            shadow_samples=4, ao_samples=4, ao_radius=0.16, sun_angular_deg=2.4,
            sun_azimuth_deg=114.0, sun_elevation_deg=24.0,
            sun_intensity=3.45, sun_color=(1.0, 0.92, 0.78),
            fill_intensity=0.18, fill_color=(0.74, 0.82, 0.96),
            ambient_scale=0.52, exposure=1.04, fog_density=0.002,
            indirect_bounces=0, gi_samples=0,
        )
        cam_cu = _make_pbr_camera(
            renderer, cfg_cu, link_vis, mesh_visuals=mesh_vis + static_meshes,
            deformable_mesh=deform_cu, texture_atlas=atlas, hdri=hdri, world=world, batch=1, device=dev,
        )
        xr_cu = x_610[fi_cu]
        deform_t_cu = torch.zeros((1, V_tot_cu, 3), device=dev, dtype=torch.float32)
        deform_t_cu[0, :V_rib].copy_(torch.from_numpy(rsetup['eval_ribs'](xr_cu, fi_cu)))
        w_swept_gcu = _swept_footprint_mask(gxs, gys, x_610[:fi_cu + 1], n_plates)
        shf_cu = z0 + (w_edge_s * w_swept_gcu) * (_resample_grid_bilinear(soil_hf[fi_cu], nx_s_r, ny_s_r) - z0)
        spl_cu = (w_edge_s * w_swept_gcu) * _resample_grid_bilinear(soil_pl[fi_cu], nx_s_r, ny_s_r)
        deform_t_cu[0, V_rib:V_rib + V_soil, :2].copy_(soil_xy_t)
        deform_t_cu[0, V_rib:V_rib + V_soil, 2].copy_(torch.from_numpy(shf_cu.reshape(-1)).to(dev))
        deform_t_cu[0, V_rib + V_soil:].copy_(eval_b3(blade_dpsi[fi_cu], soil_hf[fi_cu]))
        if cam_cu._def_uvs is not None:
            comp_s = np.clip((np.maximum(spl_cu, z0 - shf_cu)) / 0.004, 0.0, 1.0).reshape(-1)
            cam_cu._def_uvs[V_rib:V_rib + V_soil, 0].copy_(torch.from_numpy((0.28 + 0.19 * comp_s).astype(np.float32)).to(dev))

        cu_eye, cu_tgt, _ = _front34_camera_pose(
            xr_cu, z0, travel_dx, mode='closeup', n_plates=n_plates, is_v2=is_v2,
        )
        cp_cu = look_at_pose(cu_eye, cu_tgt, device=dev).reshape(1, 7)
        body_cu = torch.zeros((1, n_bodies, 7), device=dev, dtype=torch.float32)
        rsetup['fill_body_t'](body_cu, xr_cu, fi_cu)
        cam_cu.render(body_cu, cp_cu, deform_verts=deform_t_cu)
        Image.fromarray(_grab_rgb_u8(cam_cu), mode='RGB').save(cu_p)
        _close_camera(cam_cu)
        del cam_cu
        torch.cuda.empty_cache()
    return {'mp4': str(mp4_p), 'keyframes': str(kf_p), 'closeup': str(cu_p)}


def _load_font(candidates: list[Path], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fp in candidates:
        if fp.is_file():
            try:
                return ImageFont.truetype(str(fp), size)
            except OSError:
                continue
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# 2x2 Labeled 4-Terrain Real-Interaction Composite Showcase
# ---------------------------------------------------------------------------
def build_four_terrain_showcase(
    closeups: dict[str, Path],
    summaries: dict[str, Any],
    out_png: Path,
    copy_artifact_dir: Path | None = DEFAULT_ARTIFACT_DIR,
    *,
    is_v2: bool = False,
) -> Path:
    W_cell, H_cell = 960, 540
    hdr_h = 56
    canvas = Image.new('RGB', (2 * W_cell, 2 * H_cell + hdr_h), (16, 20, 28))
    draw = ImageDraw.Draw(canvas)

    bold_cands = [
        REPO_ROOT / 'assets' / 'fonts' / 'msyhbd.ttc',
        Path(r'C:\Windows\Fonts\msyhbd.ttc'),
        Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'),
    ]
    reg_cands = [
        REPO_ROOT / 'assets' / 'fonts' / 'msyh.ttc',
        Path(r'C:\Windows\Fonts\msyh.ttc'),
        Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'),
    ]
    font_title = _load_font(bold_cands, 24)
    font_card = _load_font(bold_cands, 18)
    font_sub = _load_font(reg_cands, 14)

    header_title = (
        'PA12一体打印头架六节刚柔耦合机器人四类开阔地形仿真'
        if is_v2
        else '带前置激光雷达与分布式底置电池的刚柔耦合机器人四类开阔地形仿真'
    )
    draw.text((24, 13), header_title, fill=(248, 250, 252), font=font_title)

    grass_lbl = '④ 弹性草地与根系层 (7,200 株活体软草 + 绵延草场)' if is_v2 else '④ 弹性草地与根系层 (6,000 株活体软草 + 绵延草场)'
    soil_lbl = '② 湿润黏性土地 (开阔农田软土 · c=0.60 kPa)' if is_v2 else '② 湿润黏性土地 (开阔农田软土 · c=0.18 kPa)'
    specs = [
        ('sand', 0, 0, '① 干燥松散沙地 (开阔沙地 · 连续介质塑性)', (245, 158, 11)),
        ('soil', 1, 0, soil_lbl, (217, 119, 6)),
        ('gravel', 0, 1, '③ 离散 3D 石子地面 (全域 3D 碎石滩 · 离散元滚动)', (59, 130, 246)),
        ('grass', 1, 1, grass_lbl, (16, 185, 129)),
    ]

    for key, col, row, title, accent in specs:
        img = Image.open(closeups[key]).convert('RGB').resize((W_cell, H_cell), Image.Resampling.LANCZOS)
        ox, oy = col * W_cell, hdr_h + row * H_cell
        canvas.paste(img, (ox, oy))
        draw.rectangle([ox, oy, ox + W_cell, oy + 52], fill=(12, 16, 24))
        draw.rectangle([ox, oy, ox + 6, oy + 52], fill=accent)
        draw.text((ox + 16, oy + 6), title, fill=(248, 250, 252), font=font_card)

        s = summaries.get(key, {})
        fz = float(s.get('mean_total_fz_n', 0.0))
        mg = float(s.get('robot_weight_n', 37.0 if is_v2 else 26.86))
        dist = float(s.get('forward_distance_m', 0.0)) * 100.0
        err_p = float(s.get('fz_rel_err', 0.0)) * 100.0
        if key == 'sand':
            extra = f'车辙深 {float(s.get("rut_depth_mm", 0.0)):.1f} mm | {int(s.get("n_particles", 0)):,} 沙粒'
        elif key == 'soil':
            extra = f'槽深 {float(s.get("rut_depth_mm", 0.0)):.1f} mm | {int(s.get("n_particles", 0)):,} 泥土颗粒'
        elif key == 'gravel':
            extra = f'石子位移>5mm: {int(s.get("n_stones_moved_gt_5mm", 0)):,} 颗 | 平均旋转 {float(s.get("mean_stone_rot_deg", 0.0)):.1f}°'
        else:
            extra = f'轮迹弯折 {float(s.get("wheel_track_bend_deg", 0.0)):.1f}° | 尾部回弹 {float(s.get("wake_elastic_recovery_pct", 0.0)):.1f}%'
        sub = f'全支撑反力 Fz={fz:.2f}/{mg:.2f}N (误差 {err_p:.2f}%) | 前移 +{dist:.1f} cm | {extra}'
        draw.text((ox + 16, oy + 30), sub, fill=(203, 213, 225), font=font_sub)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    if copy_artifact_dir is not None and copy_artifact_dir.resolve() != out_png.parent.resolve():
        copy_artifact_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_png, copy_artifact_dir / out_png.name)
    return out_png


def build_five_terrain_showcase(
    closeups: dict[str, Path],
    summaries: dict[str, Any],
    out_png: Path,
    copy_artifact_dir: Path | None = DEFAULT_ARTIFACT_DIR,
    *,
    is_v2: bool = True,
) -> Path:
    """Assemble 3x2 5-terrain PBR closeups + Min-CoT/±29° quantitative card (zero lecturing)."""
    W_cell, H_cell = 640, 360
    hdr_h = 58
    canvas = Image.new('RGB', (3 * W_cell, 2 * H_cell + hdr_h), (15, 20, 29))
    draw = ImageDraw.Draw(canvas)

    bold_cands = [
        REPO_ROOT / 'assets' / 'fonts' / 'msyhbd.ttc',
        Path(r'C:\Windows\Fonts\msyhbd.ttc'),
        Path('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'),
    ]
    reg_cands = [
        REPO_ROOT / 'assets' / 'fonts' / 'msyh.ttc',
        Path(r'C:\Windows\Fonts\msyh.ttc'),
        Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'),
    ]
    font_title = _load_font(bold_cands, 23)
    font_card = _load_font(bold_cands, 16)
    font_sub = _load_font(reg_cands, 13)
    font_tbl = _load_font(bold_cands, 14)

    has_rl = any(str(summaries.get(k, {}).get('control_mode', '')) == 'rl_min_cot' for k in summaries)
    header_title = (
        'PA12 一体头架六节机器人 · ±29° 最小 CoT 闭环五类地形高精度仿真'
        if (is_v2 and has_rl)
        else 'PA12 一体打印头架六节刚柔耦合机器人五类开阔地形仿真'
    )
    draw.text((22, 14), header_title, fill=(248, 250, 252), font=font_title)

    grass_n = int(summaries.get('grass', {}).get('n_blades', 9600))
    specs = [
        ('sand', 0, 0, '① 干燥松散沙地 (MPM)', (245, 158, 11)),
        ('soil', 1, 0, '② 湿润黏性农田 (MPM c=0.60 kPa)', (217, 119, 6)),
        ('mud', 2, 0, '③ 饱和粘塑性泥巴地 (MPM)', (146, 102, 68)),
        ('gravel', 0, 1, '④ 全域 3D 碎石滩 (DEM)', (59, 130, 246)),
        ('grass', 1, 1, f'⑤ {grass_n:,} 株活体草场 (Cosserat)', (16, 185, 129)),
    ]

    for key, col, row, title, accent in specs:
        img = Image.open(closeups[key]).convert('RGB').resize((W_cell, H_cell), Image.Resampling.LANCZOS)
        ox, oy = col * W_cell, hdr_h + row * H_cell
        canvas.paste(img, (ox, oy))
        draw.rectangle([ox, oy, ox + W_cell, oy + 46], fill=(12, 16, 24))
        draw.rectangle([ox, oy, ox + 5, oy + 46], fill=accent)
        draw.text((ox + 13, oy + 5), title, fill=(248, 250, 252), font=font_card)

        s = summaries.get(key, {})
        fz = float(s.get('mean_total_fz_n', 0.0))
        mg = float(s.get('robot_weight_n', 37.0))
        dist = float(s.get('forward_distance_m', 0.0)) * 100.0
        cot = s.get('cot', None)
        yaw_pk = float(s.get('max_actual_yaw_deg', 0.0))
        cot_txt = f'CoT {float(cot):.2f} | ' if cot is not None else ''
        sub = f'+{dist:.1f} cm | {cot_txt}偏航 {yaw_pk:.1f}° | Fz {fz:.1f}/{mg:.1f}N'
        draw.text((ox + 13, oy + 26), sub, fill=(203, 213, 225), font=font_sub)

    # Tile (2, 1): Crisp Quantitative Multi-Terrain CoT & Coordination Card
    cx0, cy0 = 2 * W_cell, hdr_h + H_cell
    draw.rectangle([cx0, cy0, cx0 + W_cell, cy0 + H_cell], fill=(20, 27, 40))
    draw.rectangle([cx0, cy0, cx0 + W_cell, cy0 + 46], fill=(12, 16, 24))
    draw.rectangle([cx0, cy0, cx0 + 5, cy0 + 46], fill=(56, 189, 248))
    draw.text((cx0 + 13, cy0 + 12), '⑥ 五地形能耗 CoT 与蛇-蠕闭环协同指标', fill=(248, 250, 252), font=font_card)

    headers = ['地形', '距离', 'CoT', '功率', '最大偏航', '|ΔFz|']
    col_x = [cx0 + 18, cx0 + 150, cx0 + 255, cx0 + 345, cx0 + 440, cx0 + 545]
    hy = cy0 + 62
    for hx_i, h_txt in zip(col_x, headers):
        draw.text((hx_i, hy), h_txt, fill=(148, 163, 184), font=font_sub)
    draw.line([(cx0 + 16, hy + 22), (cx0 + W_cell - 16, hy + 22)], fill=(51, 65, 85), width=1)

    t_labels = {
        'sand': ('干燥沙地', (245, 158, 11)),
        'soil': ('黏性农田', (217, 119, 6)),
        'mud': ('饱和泥巴', (180, 125, 82)),
        'gravel': ('3D 碎石', (59, 130, 246)),
        'grass': ('弹性草场', (16, 185, 129)),
    }
    ry = hy + 30
    cots: list[float] = []
    dists: list[float] = []
    for key in ('sand', 'soil', 'mud', 'gravel', 'grass'):
        s = summaries.get(key, {})
        lbl, clr = t_labels[key]
        d_cm = float(s.get('forward_distance_m', 0.0)) * 100.0
        cot_v = float(s.get('cot', 0.0))
        pw = float(s.get('mean_power_w', 0.0))
        yw_v = float(s.get('max_actual_yaw_deg', 0.0))
        fz_e = float(s.get('fz_rel_err', 0.0)) * 100.0
        dists.append(d_cm)
        if cot_v > 0:
            cots.append(cot_v)
        draw.rectangle([cx0 + 16, ry + 3, cx0 + 22, ry + 19], fill=clr)
        draw.text((col_x[0] + 10, ry), lbl, fill=(241, 245, 249), font=font_tbl)
        draw.text((col_x[1], ry), f'+{d_cm:.1f} cm', fill=(248, 250, 252), font=font_sub)
        draw.text((col_x[2], ry), f'{cot_v:.2f}', fill=(56, 189, 248), font=font_tbl)
        draw.text((col_x[3], ry), f'{pw:.2f} W', fill=(226, 232, 240), font=font_sub)
        draw.text((col_x[4], ry), f'{yw_v:.1f}°', fill=(226, 232, 240), font=font_sub)
        draw.text((col_x[5], ry), f'{fz_e:.2f}%', fill=(52, 211, 153), font=font_sub)
        ry += 40

    mean_cot = float(np.mean(cots)) if cots else 0.0
    mean_dist = float(np.mean(dists)) if dists else 0.0
    draw.rectangle([cx0 + 16, cy0 + H_cell - 62, cx0 + W_cell - 16, cy0 + H_cell - 14], fill=(15, 23, 42))
    draw.text(
        (cx0 + 28, cy0 + H_cell - 48),
        f'5地形均值: 位移 +{mean_dist:.1f} cm  |  Min-CoT = {mean_cot:.2f}  |  ±29° 安全限位内',
        fill=(125, 211, 252),
        font=font_tbl,
    )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    if copy_artifact_dir is not None and copy_artifact_dir.resolve() != out_png.parent.resolve():
        copy_artifact_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_png, copy_artifact_dir / out_png.name)
    return out_png


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description='Render cinema PBR closeups, keyframes & videos for all 5 terrains.')
    ap.add_argument('--traj-dir', type=Path, default=DEFAULT_TRAJ_DIR)
    ap.add_argument('--out-dir', type=Path, default=DEFAULT_TRAJ_DIR)
    ap.add_argument('--artifact-dir', type=Path, default=DEFAULT_ARTIFACT_DIR)
    ap.add_argument('--robot', choices=('auto', 'v1', 'integrated_head_v2'), default='auto')
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--supersample', type=int, default=2)
    ap.add_argument('--closeups-only', action='store_true', help='Render only hero closeups + showcase.')
    ap.add_argument('--videos-only', action='store_true', help='Render only tracking videos + keyframe strips.')
    ap.add_argument('--terrains', type=str, default='sand,soil,mud,gravel,grass', help='Comma-separated terrain subset.')
    ap.add_argument('--renderer', choices=('auto', 'gl', 'cuda'), default='auto', help='Rendering backend.')
    args = ap.parse_args(argv)

    if args.closeups_only and args.videos_only:
        raise ValueError('Cannot pass both --closeups-only and --videos-only')

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.artifact_dir.mkdir(parents=True, exist_ok=True)

    summ_file = args.traj_dir / 'serpworm_4terrain_summaries.json'
    summaries = json.loads(summ_file.read_text(encoding='utf-8')) if summ_file.is_file() else {}
    rv = not bool(args.closeups_only)
    rc = not bool(args.videos_only)
    selected = [t.strip().lower() for t in args.terrains.split(',') if t.strip()]

    t0 = time.perf_counter()
    results: dict[str, dict[str, Any]] = {}
    if 'sand' in selected:
        print('[Render] Wide Dry Sand PBR...', flush=True)
        results['sand'] = _render_heightfield_terrain(
            args.traj_dir / 'serpworm_dry_sand_traj.npz', terrain_kind='sand',
            out_dir=args.out_dir, width=args.width, height=args.height,
            supersample=args.supersample, render_videos=rv, render_closeup=rc, robot=args.robot,
            renderer=args.renderer,
        )
    if 'soil' in selected:
        print('[Render] Wide Cohesive Wet Loam Soil PBR...', flush=True)
        results['soil'] = _render_heightfield_terrain(
            args.traj_dir / 'serpworm_cohesive_soil_traj.npz', terrain_kind='soil',
            out_dir=args.out_dir, width=args.width, height=args.height,
            supersample=args.supersample, render_videos=rv, render_closeup=rc, robot=args.robot,
            renderer=args.renderer,
        )
    if 'mud' in selected:
        print('[Render] Wide Viscoplastic Saturated Mud PBR...', flush=True)
        results['mud'] = _render_heightfield_terrain(
            args.traj_dir / 'serpworm_mud_traj.npz', terrain_kind='mud',
            out_dir=args.out_dir, width=args.width, height=args.height,
            supersample=args.supersample, render_videos=rv, render_closeup=rc, robot=args.robot,
            renderer=args.renderer,
        )
    if 'gravel' in selected:
        print('[Render] Wide All-Over 3D Gravel DEM PBR...', flush=True)
        results['gravel'] = _render_gravel_terrain(
            args.traj_dir / 'serpworm_gravel_dem_traj.npz',
            out_dir=args.out_dir, width=args.width, height=args.height,
            supersample=args.supersample, render_videos=rv, render_closeup=rc, robot=args.robot,
            renderer=args.renderer,
        )
    if 'grass' in selected:
        print('[Render] Wide All-Over Living Grass Turf PBR...', flush=True)
        results['grass'] = _render_grass_terrain(
            args.traj_dir / 'serpworm_grass_turf_traj.npz',
            out_dir=args.out_dir, width=args.width, height=args.height,
            supersample=args.supersample, render_videos=rv, render_closeup=rc, robot=args.robot,
            renderer=args.renderer,
        )

    is_v2_showcase = (args.robot == 'integrated_head_v2') or any(
        isinstance(v, dict) and v.get('robot_model') == 'integrated_head_v2' for v in summaries.values()
    )
    closeups4 = {k: args.out_dir / f'terrain_{k}_closeup.png' for k in ('sand', 'soil', 'gravel', 'grass')}
    if rc and all(p.is_file() for p in closeups4.values()):
        showcase4 = build_four_terrain_showcase(
            closeups4, summaries, args.out_dir / 'four_terrain_interaction_showcase.png',
            args.artifact_dir, is_v2=is_v2_showcase,
        )
        print(f'[4-Terrain Showcase Updated] -> {showcase4}', flush=True)

    closeups5 = {k: args.out_dir / f'terrain_{k}_closeup.png' for k in ('sand', 'soil', 'mud', 'gravel', 'grass')}
    if rc and all(p.is_file() for p in closeups5.values()):
        showcase5 = build_five_terrain_showcase(
            closeups5, summaries, args.out_dir / 'five_terrain_interaction_showcase.png',
            args.artifact_dir, is_v2=is_v2_showcase,
        )
        print(f'[5-Terrain Showcase Updated] -> {showcase5}', flush=True)

    keys_to_copy: list[str] = []
    if rc:
        keys_to_copy.append('closeup')
    if rv:
        keys_to_copy.append('keyframes')
    if args.artifact_dir.resolve() != args.out_dir.resolve():
        for r in results.values():
            for k in keys_to_copy:
                if Path(r[k]).is_file():
                    shutil.copy2(r[k], args.artifact_dir / Path(r[k]).name)

    print(f'[Selected Terrains ({",".join(selected)}) Complete in {time.perf_counter() - t0:.1f}s]', flush=True)


if __name__ == '__main__':
    main()
