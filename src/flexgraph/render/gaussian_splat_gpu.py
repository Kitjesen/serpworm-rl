"""Native Zero-``nvcc`` NVRTC Batched GPU 3D Gaussian Splatting (``flexgraph.render``).

Implements a standalone & ``GpuPbrCamera``-composable 3D Gaussian Splatting (3DGS) engine
compiled natively via ``serpworm.physics.rom_nvrtc.NvrtcModule`` for ``sm_120`` (Blackwell)
and older CUDA GPUs with zero host sync and full ``torch.cuda.CUDAGraph`` compatibility:

- ``GaussianCloud``: positions, scales, rotations (xyzw), opacities, spherical harmonics
  (``sh0`` + optional degree-1 ``sh_rest``), standard Inria/gsplat binary & ASCII ``.ply``
  loader/writer (``load_gaussian_ply``, ``save_gaussian_ply``), and procedural studio/outdoor
  3DGS scene generators (``make_procedural_studio_3dgs``, ``make_procedural_outdoor_3dgs``).
- ``GpuGaussianSplatRenderer``: exact EWA 3D-to-2D Jacobian covariance projection matching
  ``GpuPbrCamera``'s pinhole intrinsics & pose conventions (``robotics``, ``opencv``, ``opengl``),
  GPU CUB radix depth sort, and a fused ``16x16`` shared-memory tile rasterizer with exact
  per-pixel z-buffer occlusion and front-to-back alpha compositing over ``GpuPbrCamera``
  RGB-D buffers (plus optional robot contact-shadow modulation).
"""
from __future__ import annotations

import ctypes
import hashlib
import itertools
import math
from dataclasses import dataclass, field
from pathlib import Path
import struct
from typing import Any, NamedTuple

import numpy as np
import torch

from serpworm.physics.rom_nvrtc import NvrtcModule, is_nvrtc_available

__all__ = [
    'GaussianCloud',
    'GaussianSplatCfg',
    'GaussianSplatResult',
    'GaussianSplatGraph',
    'GpuGaussianSplatRenderer',
    'load_gaussian_ply',
    'save_gaussian_ply',
    'make_procedural_studio_3dgs',
    'make_procedural_outdoor_3dgs',
    'is_gaussian_splat_available',
]

_NEXT_GS_UID = itertools.count(1)
_GS_MOD_CACHE: dict[str, NvrtcModule] = {}
_SH_C0 = 0.28209479177387814


def is_gaussian_splat_available() -> bool:
    return bool(is_nvrtc_available())


def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
    if t is None or t.numel() == 0:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(int(t.data_ptr()))


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_c = np.clip(x.astype(np.float64), -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-x_c))).astype(np.float32)


def _logit_np(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p.astype(np.float64), 1e-5, 1.0 - 1e-5)
    return np.log(p_c / (1.0 - p_c)).astype(np.float32)


# ---------------------------------------------------------------------------
# GaussianCloud Data Asset + Standard Binary/ASCII .ply I/O
# ---------------------------------------------------------------------------
@dataclass
class GaussianCloud:
    """3D Gaussian Splatting scene representation (world frame, xyzw rotations, linear scales)."""

    means: np.ndarray                     # [N, 3] float32 world positions
    scales: np.ndarray                    # [N, 3] float32 positive std-dev scales (m)
    quats: np.ndarray                     # [N, 4] float32 unit quaternions (xyzw)
    opacities: np.ndarray                 # [N] float32 in (0, 1)
    sh0: np.ndarray                       # [N, 3] float32 DC SH coefficients (rgb = clamp(0.5 + C0*sh0))
    sh_rest: np.ndarray | None = None     # [N, 3, 3] float32 optional degree-1 SH coeffs
    name: str = 'gaussian_cloud'
    uid: int = field(default_factory=lambda: next(_NEXT_GS_UID))
    _gpu_cache: dict[str, dict[str, torch.Tensor]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.means = np.ascontiguousarray(self.means, dtype=np.float32)
        self.scales = np.maximum(np.ascontiguousarray(self.scales, dtype=np.float32), 1e-5)
        q = np.ascontiguousarray(self.quats, dtype=np.float32)
        q_norm = np.linalg.norm(q, axis=-1, keepdims=True)
        ident = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        self.quats = np.where(q_norm > 1e-8, q / np.maximum(q_norm, 1e-8), ident).astype(np.float32)
        self.opacities = np.clip(np.ascontiguousarray(self.opacities, dtype=np.float32).reshape(-1), 0.0, 1.0)
        self.sh0 = np.ascontiguousarray(self.sh0, dtype=np.float32)
        n = int(self.means.shape[0])
        if self.means.shape != (n, 3) or self.scales.shape != (n, 3) or self.quats.shape != (n, 4):
            raise ValueError('GaussianCloud means/scales/quats shapes mismatch')
        if self.opacities.shape != (n,) or self.sh0.shape != (n, 3):
            raise ValueError('GaussianCloud opacities/sh0 shapes mismatch')
        if self.sh_rest is not None:
            sr = np.ascontiguousarray(self.sh_rest, dtype=np.float32)
            if sr.ndim == 2 and sr.shape[1] >= 9:
                # Standard PLY ordering stores 3 channels of K coeffs or Kx3; take first 3 degree-1 terms
                sr = sr[:, :9].reshape(n, 3, 3)
            if sr.shape != (n, 3, 3):
                raise ValueError(f'sh_rest must have shape ({n}, 3, 3), got {sr.shape}')
            self.sh_rest = np.ascontiguousarray(sr, dtype=np.float32)

    @property
    def num_gaussians(self) -> int:
        return int(self.means.shape[0])

    @classmethod
    def from_rgb(
        cls,
        means: np.ndarray,
        scales: np.ndarray,
        quats: np.ndarray,
        opacities: np.ndarray,
        rgb: np.ndarray,
        *,
        sh_rest: np.ndarray | None = None,
        name: str = 'gaussian_cloud',
    ) -> 'GaussianCloud':
        rgb_c = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
        sh0 = (rgb_c - 0.5) / _SH_C0
        return cls(means=means, scales=scales, quats=quats, opacities=opacities, sh0=sh0, sh_rest=sh_rest, name=name)

    def rgb_dc(self) -> np.ndarray:
        return np.clip(0.5 + _SH_C0 * self.sh0, 0.0, 1.0).astype(np.float32)

    def to_gpu(self, device: str | torch.device = 'cuda') -> dict[str, torch.Tensor]:
        dev = torch.device(device)
        key = str(dev)
        cached = self._gpu_cache.get(key)
        if cached is not None:
            return cached
        d: dict[str, torch.Tensor] = {
            'means': torch.from_numpy(self.means).to(dev).contiguous(),
            'scales': torch.from_numpy(self.scales).to(dev).contiguous(),
            'quats': torch.from_numpy(self.quats).to(dev).contiguous(),
            'opacities': torch.from_numpy(self.opacities).to(dev).contiguous(),
            'sh0': torch.from_numpy(self.sh0).to(dev).contiguous(),
            'sh_rest': (
                torch.from_numpy(self.sh_rest).to(dev).contiguous()
                if self.sh_rest is not None
                else torch.zeros((1,), device=dev, dtype=torch.float32)
            ),
        }
        self._gpu_cache[key] = d
        return d


_PLY_TYPE_MAP = {
    'char': ('i1', 1), 'int8': ('i1', 1),
    'uchar': ('u1', 1), 'uint8': ('u1', 1),
    'short': ('<i2', 2), 'int16': ('<i2', 2),
    'ushort': ('<u2', 2), 'uint16': ('<u2', 2),
    'int': ('<i4', 4), 'int32': ('<i4', 4),
    'uint': ('<u4', 4), 'uint32': ('<u4', 4),
    'float': ('<f4', 4), 'float32': ('<f4', 4),
    'double': ('<f8', 8), 'float64': ('<f8', 8),
}


def save_gaussian_ply(cloud: GaussianCloud, path: str | Path, *, binary: bool = True) -> Path:
    """Write ``GaussianCloud`` in standard Inria 3DGS ``.ply`` format (binary little-endian or ASCII)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = cloud.num_gaussians
    has_rest = cloud.sh_rest is not None

    props = [
        'x', 'y', 'z',
        'nx', 'ny', 'nz',
        'f_dc_0', 'f_dc_1', 'f_dc_2',
    ]
    if has_rest:
        props.extend([f'f_rest_{k}' for k in range(9)])
    props.extend(['opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3'])

    fmt = 'binary_little_endian 1.0' if binary else 'ascii 1.0'
    header_lines = ['ply', f'format {fmt}', f'element vertex {n}']
    for pr in props:
        header_lines.append(f'property float {pr}')
    header_lines.append('end_header\n')
    header_bytes = '\n'.join(header_lines).encode('ascii')

    # Convert xyzw -> standard 3DGS PLY wxyz, scales -> log_scales, opacity -> logit
    q_wxyz = np.stack([cloud.quats[:, 3], cloud.quats[:, 0], cloud.quats[:, 1], cloud.quats[:, 2]], axis=-1)
    log_s = np.log(np.maximum(cloud.scales, 1e-6)).astype(np.float32)
    op_logit = _logit_np(cloud.opacities)[:, None]
    zeros3 = np.zeros((n, 3), dtype=np.float32)

    cols = [cloud.means, zeros3, cloud.sh0]
    if has_rest and cloud.sh_rest is not None:
        cols.append(cloud.sh_rest.reshape(n, 9))
    cols.extend([op_logit, log_s, q_wxyz])
    table = np.ascontiguousarray(np.concatenate(cols, axis=1), dtype='<f4')

    if binary:
        with p.open('wb') as f:
            f.write(header_bytes)
            f.write(table.tobytes())
    else:
        with p.open('w', encoding='ascii') as f:
            f.write(header_bytes.decode('ascii'))
            for row in table:
                f.write(' '.join(f'{float(v):.6g}' for v in row) + '\n')
    return p


def load_gaussian_ply(path: str | Path, *, name: str | None = None) -> GaussianCloud:
    """Load standard Inria/gsplat binary little-endian or ASCII ``.ply`` into ``GaussianCloud``."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f'3DGS PLY file not found: {p}')

    fmt = 'binary_little_endian'
    n_verts = 0
    in_vertex = False
    props: list[tuple[str, str]] = []

    with p.open('rb') as f:
        while True:
            line_b = f.readline()
            if not line_b:
                raise ValueError('Malformed PLY: missing end_header')
            line = line_b.decode('ascii', errors='ignore').strip()
            if line == 'end_header':
                break
            toks = line.split()
            if not toks:
                continue
            if toks[0] == 'format' and len(toks) >= 2:
                fmt = toks[1]
            elif toks[0] == 'element' and len(toks) >= 3:
                in_vertex = (toks[1] == 'vertex')
                if in_vertex:
                    n_verts = int(toks[2])
            elif toks[0] == 'property' and in_vertex and len(toks) >= 3 and toks[1] != 'list':
                props.append((toks[2], toks[1]))
        payload = f.read()

    if n_verts <= 0:
        raise ValueError(f'PLY file has zero vertices: {p}')

    prop_names = [nm for nm, _ in props]
    if fmt == 'ascii':
        lines = payload.decode('ascii', errors='ignore').splitlines()
        vals = np.zeros((n_verts, len(props)), dtype=np.float32)
        for i in range(n_verts):
            parts = lines[i].split()
            for j in range(len(props)):
                vals[i, j] = float(parts[j])
        data = {nm: vals[:, j] for j, nm in enumerate(prop_names)}
    elif fmt == 'binary_little_endian':
        dt_fields = []
        for nm, ty in props:
            if ty not in _PLY_TYPE_MAP:
                raise ValueError(f'Unsupported PLY property type {ty!r}')
            dt_fields.append((nm, _PLY_TYPE_MAP[ty][0]))
        rec_dt = np.dtype(dt_fields)
        arr = np.frombuffer(payload, dtype=rec_dt, count=n_verts)
        data = {nm: arr[nm].astype(np.float32) for nm in prop_names}
    else:
        raise ValueError(f'Unsupported PLY format {fmt!r}')

    means = np.stack([data['x'], data['y'], data['z']], axis=-1).astype(np.float32)
    if 'scale_0' in data:
        scales = np.exp(np.stack([data['scale_0'], data['scale_1'], data['scale_2']], axis=-1)).astype(np.float32)
    else:
        scales = np.full((n_verts, 3), 0.02, dtype=np.float32)

    if 'rot_0' in data:
        # Standard Inria 3DGS PLY stores wxyz -> convert to internal xyzw
        quats = np.stack([data['rot_1'], data['rot_2'], data['rot_3'], data['rot_0']], axis=-1).astype(np.float32)
    else:
        quats = np.zeros((n_verts, 4), dtype=np.float32)
        quats[:, 3] = 1.0

    if 'opacity' in data:
        opacities = _sigmoid_np(data['opacity'])
    else:
        opacities = np.full((n_verts,), 0.9, dtype=np.float32)

    if 'f_dc_0' in data:
        sh0 = np.stack([data['f_dc_0'], data['f_dc_1'], data['f_dc_2']], axis=-1).astype(np.float32)
    elif 'red' in data:
        rgb = np.stack([data['red'], data['green'], data['blue']], axis=-1)
        if float(rgb.max()) > 1.5:
            rgb = rgb / 255.0
        sh0 = (rgb - 0.5) / _SH_C0
    else:
        sh0 = np.zeros((n_verts, 3), dtype=np.float32)

    sh_rest: np.ndarray | None = None
    if all(f'f_rest_{k}' in data for k in range(9)):
        sr = np.stack([data[f'f_rest_{k}'] for k in range(9)], axis=-1).reshape(n_verts, 3, 3)
        sh_rest = sr.astype(np.float32)

    return GaussianCloud(
        means=means, scales=scales, quats=quats, opacities=opacities,
        sh0=sh0, sh_rest=sh_rest, name=name or p.stem,
    )


# ---------------------------------------------------------------------------
# Procedural Realistic 3DGS Scene Builders (Robotics Lab & Outdoor Courtyard)
# ---------------------------------------------------------------------------
def _append_box_splats(
    rng: np.random.Generator,
    lists: dict[str, list[np.ndarray]],
    center: tuple[float, float, float],
    half_extents: tuple[float, float, float],
    n_pts: int,
    base_rgb: tuple[float, float, float],
    *,
    color_jitter: float = 0.06,
    scale_mul: float = 1.0,
    opacity: float = 0.92,
) -> None:
    """Sample anisotropic surface-aligned Gaussians over the 6 faces of an axis-aligned box."""
    cx, cy, cz = center
    hx, hy, hz = half_extents
    areas = np.array([hy * hz, hy * hz, hx * hz, hx * hz, hx * hy, hx * hy], dtype=np.float64)
    probs = areas / np.sum(areas)
    face_ids = rng.choice(6, size=n_pts, p=probs)
    u = rng.uniform(-1.0, 1.0, size=n_pts)
    v = rng.uniform(-1.0, 1.0, size=n_pts)

    pos = np.empty((n_pts, 3), dtype=np.float32)
    scl = np.empty((n_pts, 3), dtype=np.float32)
    base_sp = float(scale_mul) * math.sqrt(float(np.sum(areas) * 4.0) / max(n_pts, 1)) * 0.72
    flat = max(base_sp * 0.22, 0.004)

    for fid in range(6):
        m = face_ids == fid
        if not np.any(m):
            continue
        k = int(np.sum(m))
        if fid in (0, 1):
            sgn = 1.0 if fid == 0 else -1.0
            pos[m, 0] = cx + sgn * hx
            pos[m, 1] = cy + u[m] * hy
            pos[m, 2] = cz + v[m] * hz
            scl[m] = np.array([flat, base_sp, base_sp], dtype=np.float32)
        elif fid in (2, 3):
            sgn = 1.0 if fid == 2 else -1.0
            pos[m, 0] = cx + u[m] * hx
            pos[m, 1] = cy + sgn * hy
            pos[m, 2] = cz + v[m] * hz
            scl[m] = np.array([base_sp, flat, base_sp], dtype=np.float32)
        else:
            sgn = 1.0 if fid == 4 else -1.0
            pos[m, 0] = cx + u[m] * hx
            pos[m, 1] = cy + v[m] * hy
            pos[m, 2] = cz + sgn * hz
            scl[m] = np.array([base_sp, base_sp, flat], dtype=np.float32)
        _ = k

    q = np.zeros((n_pts, 4), dtype=np.float32)
    q[:, 3] = 1.0
    rgb = np.asarray(base_rgb, dtype=np.float32)[None, :] + rng.uniform(-color_jitter, color_jitter, size=(n_pts, 3)).astype(np.float32)
    # Subtle ambient shading gradient along z
    z_shade = np.clip(0.86 + 0.22 * (pos[:, 2] - (cz - hz)) / max(2.0 * hz, 0.05), 0.72, 1.12)
    rgb = np.clip(rgb * z_shade[:, None], 0.02, 0.98)
    op = np.full((n_pts,), float(opacity), dtype=np.float32)

    lists['means'].append(pos)
    lists['scales'].append(scl)
    lists['quats'].append(q)
    lists['opacities'].append(op)
    lists['rgb'].append(rgb)


def make_procedural_studio_3dgs(num_gaussians: int = 10000, *, seed: int = 42) -> GaussianCloud:
    """Build a rich procedural robotics studio/lab 3DGS cloud with floor, backdrop, props & foreground plants."""
    rng = np.random.default_rng(seed)
    lists: dict[str, list[np.ndarray]] = {'means': [], 'scales': [], 'quats': [], 'opacities': [], 'rgb': []}
    n_tot = max(int(num_gaussians), 1000)
    # Tighten splat radii cleanly as density grows so high-res studio scenes stay sharp
    d_scale = max(0.58, min(1.05, math.sqrt(10000.0 / float(n_tot))))

    # 1. Warm oak-wood / slate-tile studio floor (z = -0.008 so robot feet at z=0 sit cleanly on top!)
    n_flr = int(0.32 * n_tot)
    fx = rng.uniform(-2.6, 2.8, size=n_flr).astype(np.float32)
    fy = rng.uniform(-2.4, 2.6, size=n_flr).astype(np.float32)
    fz = np.full((n_flr,), -0.010, dtype=np.float32)
    # Checker/plank pattern on the studio floor
    plank = ((np.floor(fx * 2.0).astype(np.int32) + np.floor(fy * 2.0).astype(np.int32)) & 1).astype(np.float32)
    grain = 0.5 + 0.5 * np.sin(fy * 26.0 + 1.5 * np.sin(fx * 3.0))
    flr_rgb = np.stack([
        0.34 + 0.08 * plank + 0.05 * grain,
        0.33 + 0.07 * plank + 0.04 * grain,
        0.31 + 0.06 * plank + 0.03 * grain,
    ], axis=-1).astype(np.float32)
    flr_rgb = np.clip(flr_rgb + rng.uniform(-0.02, 0.02, size=(n_flr, 3)).astype(np.float32), 0.05, 0.95)
    f_scl = np.tile(np.array([[0.052 * d_scale, 0.052 * d_scale, 0.005]], dtype=np.float32), (n_flr, 1))
    f_q = np.zeros((n_flr, 4), dtype=np.float32); f_q[:, 3] = 1.0
    lists['means'].append(np.stack([fx, fy, fz], axis=-1))
    lists['scales'].append(f_scl)
    lists['quats'].append(f_q)
    lists['opacities'].append(np.full((n_flr,), 0.94, dtype=np.float32))
    lists['rgb'].append(flr_rgb)

    # 2. Architectural studio back wall & side acoustic slat wall
    _append_box_splats(rng, lists, (-1.85, 0.10, 1.15), (0.04, 2.60, 1.15), int(0.18 * n_tot), (0.64, 0.67, 0.72), color_jitter=0.03, scale_mul=1.05 * d_scale)
    _append_box_splats(rng, lists, (0.30, 1.95, 1.15), (2.20, 0.04, 1.15), int(0.14 * n_tot), (0.58, 0.52, 0.44), color_jitter=0.04, scale_mul=1.05 * d_scale)

    # 3. Studio workbench, warm timber bookshelf, blue/amber lab equipment crates behind robot
    _append_box_splats(rng, lists, (-1.25, 0.95, 0.42), (0.38, 0.65, 0.42), int(0.08 * n_tot), (0.52, 0.34, 0.20), color_jitter=0.05, scale_mul=0.95 * d_scale)
    _append_box_splats(rng, lists, (-1.22, -0.78, 0.28), (0.28, 0.32, 0.28), int(0.05 * n_tot), (0.16, 0.36, 0.62), color_jitter=0.04, scale_mul=0.92 * d_scale)
    _append_box_splats(rng, lists, (-1.20, -0.78, 0.68), (0.20, 0.22, 0.14), int(0.03 * n_tot), (0.86, 0.44, 0.12), color_jitter=0.04, scale_mul=0.92 * d_scale)
    # Tall monitor / telemetry screen on workbench
    _append_box_splats(rng, lists, (-1.30, 0.95, 1.05), (0.04, 0.42, 0.24), int(0.04 * n_tot), (0.10, 0.22, 0.34), color_jitter=0.03, scale_mul=0.90 * d_scale)
    # Overhead studio softbox panels (warm glowing ceiling strips)
    _append_box_splats(rng, lists, (0.0, 0.0, 2.25), (0.95, 0.35, 0.03), int(0.03 * n_tot), (0.98, 0.96, 0.92), color_jitter=0.01, scale_mul=1.10 * d_scale)

    # 4. Potted studio ficus plant (terracotta pot + organic anisotropic green foliage splats!)
    _append_box_splats(rng, lists, (-0.95, 1.48, 0.20), (0.16, 0.16, 0.20), int(0.03 * n_tot), (0.68, 0.32, 0.18), color_jitter=0.05, scale_mul=0.90 * d_scale)
    n_leaf = max(int(0.06 * n_tot), 120)
    ang = rng.uniform(0.0, 2.0 * math.pi, size=n_leaf)
    rad = np.sqrt(rng.uniform(0.0, 1.0, size=n_leaf)) * 0.34
    lz = 0.45 + rng.uniform(0.0, 0.55, size=n_leaf)
    lpos = np.stack([-0.95 + rad * np.cos(ang), 1.48 + rad * np.sin(ang), lz], axis=-1).astype(np.float32)
    lscl = rng.uniform(0.018 * d_scale, 0.044 * d_scale, size=(n_leaf, 3)).astype(np.float32)
    lscl[:, 2] *= 0.45
    lq = rng.normal(size=(n_leaf, 4)).astype(np.float32)
    lq /= np.maximum(np.linalg.norm(lq, axis=-1, keepdims=True), 1e-6)
    lrgb = np.stack([
        rng.uniform(0.08, 0.22, size=n_leaf),
        rng.uniform(0.32, 0.56, size=n_leaf),
        rng.uniform(0.10, 0.20, size=n_leaf),
    ], axis=-1).astype(np.float32)
    lists['means'].append(lpos)
    lists['scales'].append(lscl)
    lists['quats'].append(lq)
    lists['opacities'].append(np.full((n_leaf,), 0.88, dtype=np.float32))
    lists['rgb'].append(lrgb)

    # 5. Low foreground calibration bollard/planter to the side (demonstrates exact foreground-vs-robot z-occlusion!)
    rem = max(n_tot - sum(m.shape[0] for m in lists['means']), 100)
    _append_box_splats(rng, lists, (0.62, -0.52, 0.12), (0.09, 0.09, 0.12), rem, (0.78, 0.34, 0.16), color_jitter=0.04, scale_mul=0.82 * d_scale)

    means = np.concatenate(lists['means'], axis=0)
    scales = np.concatenate(lists['scales'], axis=0)
    quats = np.concatenate(lists['quats'], axis=0)
    opacities = np.concatenate(lists['opacities'], axis=0)
    rgb = np.concatenate(lists['rgb'], axis=0)
    return GaussianCloud.from_rgb(means, scales, quats, opacities, rgb, name='studio_lab_3dgs')


def make_procedural_outdoor_3dgs(num_gaussians: int = 12000, *, seed: int = 7) -> GaussianCloud:
    """Build a sunlit outdoor courtyard/garden 3DGS scene with stone pathway, wall & foliage."""
    rng = np.random.default_rng(seed)
    lists: dict[str, list[np.ndarray]] = {'means': [], 'scales': [], 'quats': [], 'opacities': [], 'rgb': []}
    n_tot = max(int(num_gaussians), 1000)

    # Stone path + flanking lawn grass
    n_gnd = int(0.45 * n_tot)
    gx = rng.uniform(-3.0, 3.5, size=n_gnd).astype(np.float32)
    gy = rng.uniform(-2.8, 2.8, size=n_gnd).astype(np.float32)
    gz = np.full((n_gnd,), -0.012, dtype=np.float32)
    on_path = np.abs(gy) < 0.95
    stone_v = 0.44 + 0.08 * np.sin(gx * 4.5) * np.cos(gy * 4.5)
    g_rgb = np.where(
        on_path[:, None],
        np.stack([stone_v * 1.04, stone_v * 0.99, stone_v * 0.92], axis=-1),
        np.stack([
            rng.uniform(0.14, 0.24, size=n_gnd),
            rng.uniform(0.36, 0.54, size=n_gnd),
            rng.uniform(0.10, 0.18, size=n_gnd),
        ], axis=-1),
    ).astype(np.float32)
    g_scl = np.tile(np.array([[0.065, 0.065, 0.008]], dtype=np.float32), (n_gnd, 1))
    g_q = np.zeros((n_gnd, 4), dtype=np.float32); g_q[:, 3] = 1.0
    lists['means'].append(np.stack([gx, gy, gz], axis=-1))
    lists['scales'].append(g_scl)
    lists['quats'].append(g_q)
    lists['opacities'].append(np.full((n_gnd,), 0.92, dtype=np.float32))
    lists['rgb'].append(np.clip(g_rgb, 0.02, 0.98))

    # Sandstone courtyard wall & pillars
    _append_box_splats(rng, lists, (-2.0, 1.3, 0.55), (0.18, 2.2, 0.55), int(0.20 * n_tot), (0.68, 0.60, 0.48), color_jitter=0.05)
    _append_box_splats(rng, lists, (-1.8, -1.2, 0.85), (0.24, 0.24, 0.85), int(0.10 * n_tot), (0.72, 0.66, 0.56), color_jitter=0.04)

    # Lush bushes/hedges made of anisotropic foliage splats
    n_fol = max(n_tot - sum(m.shape[0] for m in lists['means']), 200)
    cx_b = rng.choice([-1.4, -0.2, 1.1], size=n_fol)
    cy_b = np.where(cx_b < 0.0, 1.65, 1.55)
    ang = rng.uniform(0.0, 2.0 * math.pi, size=n_fol)
    rad = np.sqrt(rng.uniform(0.0, 1.0, size=n_fol)) * 0.65
    fpos = np.stack([cx_b + rad * np.cos(ang), cy_b + rad * np.sin(ang), rng.uniform(0.12, 1.15, size=n_fol)], axis=-1).astype(np.float32)
    fscl = rng.uniform(0.04, 0.09, size=(n_fol, 3)).astype(np.float32)
    fq = rng.normal(size=(n_fol, 4)).astype(np.float32)
    fq /= np.maximum(np.linalg.norm(fq, axis=-1, keepdims=True), 1e-6)
    frgb = np.stack([
        rng.uniform(0.10, 0.24, size=n_fol),
        rng.uniform(0.34, 0.58, size=n_fol),
        rng.uniform(0.10, 0.20, size=n_fol),
    ], axis=-1).astype(np.float32)
    lists['means'].append(fpos)
    lists['scales'].append(fscl)
    lists['quats'].append(fq)
    lists['opacities'].append(np.full((n_fol,), 0.86, dtype=np.float32))
    lists['rgb'].append(frgb)

    return GaussianCloud.from_rgb(
        np.concatenate(lists['means'], axis=0),
        np.concatenate(lists['scales'], axis=0),
        np.concatenate(lists['quats'], axis=0),
        np.concatenate(lists['opacities'], axis=0),
        np.concatenate(lists['rgb'], axis=0),
        name='outdoor_courtyard_3dgs',
    )


# ---------------------------------------------------------------------------
# Config & Result Structs
# ---------------------------------------------------------------------------
@dataclass
class GaussianSplatCfg:
    """Pinhole 3DGS rasterizer configuration (exact match with ``PbrCameraCfg``)."""

    width: int = 64
    height: int = 64
    fov_y_deg: float = 60.0
    min_depth: float = 0.05
    max_depth: float = 30.0
    convention: str = 'robotics'  # 'robotics' | 'opencv' | 'opengl'
    bg_color: tuple[float, float, float] = (0.14, 0.17, 0.22)
    max_radius_px: float = 96.0


class GaussianSplatResult(NamedTuple):
    rgb: torch.Tensor      # [B, H, W, 3] float32 in [0, 1]
    depth: torch.Tensor    # [B, H, W] float32 planar depth (m)
    alpha: torch.Tensor    # [B, H, W] float32 accumulated splat opacity in [0, 1]


@dataclass
class GaussianSplatGraph:
    """Captured ``torch.cuda.CUDAGraph`` of 3DGS projection + sort + tiled compositing."""

    graph: torch.cuda.CUDAGraph
    result: GaussianSplatResult
    cam_pose: torch.Tensor
    bg_rgb: torch.Tensor | None = None
    occ_depth: torch.Tensor | None = None
    shadow_mask: torch.Tensor | None = None

    def replay(self) -> GaussianSplatResult:
        self.graph.replay()
        return self.result


# ---------------------------------------------------------------------------
# Native NVRTC sm_120 3DGS Kernels (ZERO capturing lambdas, ZERO dynamic alloc)
# ---------------------------------------------------------------------------
_GS_CUDA_SRC = r"""
struct GsParams {
    int B, N, H, W;
    int conv, has_sh_rest, has_bg, has_occ;
    int has_shadow, pad1, pad2, pad3;
    float fx, fy, cx, cy;
    float min_depth, max_depth, max_rad_px, bg_r;
    float bg_g, bg_b, pad4, pad5;
};

struct GV3 { float x, y, z; };
__device__ __forceinline__ GV3 gv(float x, float y, float z) { GV3 r; r.x = x; r.y = y; r.z = z; return r; }
__device__ __forceinline__ GV3 operator+(GV3 a, GV3 b) { return gv(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ GV3 operator-(GV3 a, GV3 b) { return gv(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ GV3 operator*(GV3 a, float s) { return gv(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ float gdot(GV3 a, GV3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ GV3 gcross(GV3 a, GV3 b) {
    return gv(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ float gsat(float x) { return fminf(fmaxf(x, 0.0f), 1.0f); }

__device__ __forceinline__ GV3 gq_rot(const float* q, GV3 v) {
    GV3 u = gv(q[0], q[1], q[2]);
    GV3 t = gcross(u, v) * 2.0f;
    return v + t * q[3] + gcross(u, t);
}
__device__ __forceinline__ GV3 gq_rot_inv(const float* q, GV3 v) {
    GV3 u = gv(-q[0], -q[1], -q[2]);
    GV3 t = gcross(u, v) * 2.0f;
    return v + t * q[3] + gcross(u, t);
}
__device__ __forceinline__ void gq_norm(float* q) {
    float n = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (n > 1e-12f && isfinite(n)) {
        float inv = 1.0f / n;
        q[0] *= inv; q[1] *= inv; q[2] *= inv; q[3] *= inv;
    } else {
        q[0] = 0.0f; q[1] = 0.0f; q[2] = 0.0f; q[3] = 1.0f;
    }
}

// Kernel 1: Project all N 3D Gaussians per batch env via exact EWA Jacobian -> 2D conic + depth key
extern "C" __global__ void gs_project_kernel(
    GsParams P,
    const float* __restrict__ cam,
    const float* __restrict__ means,
    const float* __restrict__ scales,
    const float* __restrict__ quats,
    const float* __restrict__ opacities,
    const float* __restrict__ sh0,
    const float* __restrict__ sh_rest,
    float* __restrict__ proj,
    float* __restrict__ depth_keys
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P.B * P.N) return;
    int b = idx / P.N;
    int g = idx - b * P.N;

    float* out = proj + (size_t)idx * 12;
    depth_keys[idx] = 1e9f;
    out[11] = 0.0f;

    const float* cp = cam + b * 7;
    GV3 cam_o = gv(cp[0], cp[1], cp[2]);
    float cq[4] = {cp[3], cp[4], cp[5], cp[6]};
    gq_norm(cq);

    GV3 mw = gv(means[g * 3 + 0], means[g * 3 + 1], means[g * 3 + 2]);
    GV3 rel_w = mw - cam_o;
    GV3 pc = gq_rot_inv(cq, rel_w);

    float z_cam = 0.0f, ux = 0.0f, uy = 0.0f;
    float j00 = 0.0f, j01 = 0.0f, j02 = 0.0f;
    float j10 = 0.0f, j11 = 0.0f, j12 = 0.0f;
    if (P.conv == 0) {
        // robotics: +X fwd, +Y left, +Z up
        z_cam = pc.x;
        if (z_cam < P.min_depth || z_cam > P.max_depth || !isfinite(z_cam)) return;
        float inv_z = 1.0f / z_cam;
        float inv_z2 = inv_z * inv_z;
        ux = P.cx - P.fx * pc.y * inv_z;
        uy = P.cy - P.fy * pc.z * inv_z;
        j00 = P.fx * pc.y * inv_z2; j01 = -P.fx * inv_z; j02 = 0.0f;
        j10 = P.fy * pc.z * inv_z2; j11 = 0.0f;          j12 = -P.fy * inv_z;
    } else if (P.conv == 1) {
        // opencv: +Z fwd, +X right, +Y down
        z_cam = pc.z;
        if (z_cam < P.min_depth || z_cam > P.max_depth || !isfinite(z_cam)) return;
        float inv_z = 1.0f / z_cam;
        float inv_z2 = inv_z * inv_z;
        ux = P.cx + P.fx * pc.x * inv_z;
        uy = P.cy + P.fy * pc.y * inv_z;
        j00 = P.fx * inv_z; j01 = 0.0f;        j02 = -P.fx * pc.x * inv_z2;
        j10 = 0.0f;         j11 = P.fy * inv_z; j12 = -P.fy * pc.y * inv_z2;
    } else {
        // opengl: -Z fwd, +X right, +Y up
        z_cam = -pc.z;
        if (z_cam < P.min_depth || z_cam > P.max_depth || !isfinite(z_cam)) return;
        float inv_z = 1.0f / z_cam;
        float inv_z2 = inv_z * inv_z;
        ux = P.cx + P.fx * pc.x * inv_z;
        uy = P.cy - P.fy * pc.y * inv_z;
        j00 = P.fx * inv_z; j01 = 0.0f;         j02 = P.fx * pc.x * inv_z2;
        j10 = 0.0f;         j11 = -P.fy * inv_z; j12 = -P.fy * pc.y * inv_z2;
    }

    float gq[4] = {quats[g * 4 + 0], quats[g * 4 + 1], quats[g * 4 + 2], quats[g * 4 + 3]};
    gq_norm(gq);
    float sx = scales[g * 3 + 0], sy = scales[g * 3 + 1], sz = scales[g * 3 + 2];

    // Columns of M_c = R_c^T * R_g * diag(s)
    GV3 c0 = gq_rot_inv(cq, gq_rot(gq, gv(sx, 0.0f, 0.0f)));
    GV3 c1 = gq_rot_inv(cq, gq_rot(gq, gv(0.0f, sy, 0.0f)));
    GV3 c2 = gq_rot_inv(cq, gq_rot(gq, gv(0.0f, 0.0f, sz)));

    // 2x3 matrix T = J * M_c -> Sigma_2D = T * T^T + 0.3 * I (strictly positive definite)
    float t00 = j00 * c0.x + j01 * c0.y + j02 * c0.z;
    float t01 = j00 * c1.x + j01 * c1.y + j02 * c1.z;
    float t02 = j00 * c2.x + j01 * c2.y + j02 * c2.z;
    float t10 = j10 * c0.x + j11 * c0.y + j12 * c0.z;
    float t11 = j10 * c1.x + j11 * c1.y + j12 * c1.z;
    float t12 = j10 * c2.x + j11 * c2.y + j12 * c2.z;

    float cov_a = t00 * t00 + t01 * t01 + t02 * t02 + 0.3f;
    float cov_b = t00 * t10 + t01 * t11 + t02 * t12;
    float cov_c = t10 * t10 + t11 * t11 + t12 * t12 + 0.3f;
    float det = cov_a * cov_c - cov_b * cov_b;
    if (det <= 1e-6f || !isfinite(det)) return;

    float mid = 0.5f * (cov_a + cov_c);
    float disc = sqrtf(fmaxf(0.01f, mid * mid - det));
    float rad = fminf(ceilf(3.0f * sqrtf(mid + disc)), P.max_rad_px);

    // Frustum culling against full viewport
    if (ux + rad < 0.0f || ux - rad > (float)P.W || uy + rad < 0.0f || uy - rad > (float)P.H) return;
    float alpha = opacities[g];
    if (alpha <= 0.004f) return;

    // Evaluate SH0 (+ optional degree-1 view-dependent SH)
    const float C0 = 0.28209479177387814f;
    float cr = 0.5f + C0 * sh0[g * 3 + 0];
    float cg = 0.5f + C0 * sh0[g * 3 + 1];
    float cb = 0.5f + C0 * sh0[g * 3 + 2];
    if (P.has_sh_rest != 0 && sh_rest != nullptr) {
        float rl = sqrtf(gdot(rel_w, rel_w));
        if (rl > 1e-6f) {
            float dx = rel_w.x / rl, dy = rel_w.y / rl, dz = rel_w.z / rl;
            const float C1 = 0.4886025119029199f;
            const float* sr = sh_rest + (size_t)g * 9;
            cr += C1 * (-dy * sr[0] + dz * sr[3] - dx * sr[6]);
            cg += C1 * (-dy * sr[1] + dz * sr[4] - dx * sr[7]);
            cb += C1 * (-dy * sr[2] + dz * sr[5] - dx * sr[8]);
        }
    }

    float inv_det = 1.0f / det;
    out[0] = ux;
    out[1] = uy;
    out[2] = z_cam;
    out[3] = cov_c * inv_det;
    out[4] = -cov_b * inv_det;
    out[5] = cov_a * inv_det;
    out[6] = gsat(cr);
    out[7] = gsat(cg);
    out[8] = gsat(cb);
    out[9] = gsat(alpha);
    out[10] = rad;
    out[11] = 1.0f;
    depth_keys[idx] = z_cam;
}

// Kernel 2: Fused 16x16 shared-memory tile rasterizer with exact front-to-back order & z-buffer occlusion
extern "C" __global__ void gs_tile_raster_kernel(
    GsParams P,
    const float* __restrict__ proj,
    const long long* __restrict__ order,
    const float* __restrict__ bg_rgb,
    const float* __restrict__ occ_depth,
    const float* __restrict__ shadow_mask,
    float* __restrict__ out_rgb,
    float* __restrict__ out_depth,
    float* __restrict__ out_alpha
) {
    int tx = blockIdx.x;
    int ty = blockIdx.y;
    int b = blockIdx.z;
    if (b >= P.B) return;

    int lx = threadIdx.x;
    int ly = threadIdx.y;
    int tid = ly * 16 + lx;
    int px = tx * 16 + lx;
    int py = ty * 16 + ly;
    bool inside = (px < P.W) && (py < P.H);
    int HW = P.H * P.W;
    int pix_idx = b * HW + py * P.W + px;

    float my_occ = P.max_depth;
    if (inside && P.has_occ != 0 && occ_depth != nullptr) {
        my_occ = occ_depth[pix_idx];
    }

    // Tile bounds + max occluder depth across tile (early skip Gaussians behind entire tile!)
    __shared__ float s_zmax[256];
    s_zmax[tid] = inside ? my_occ : 0.0f;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_zmax[tid] = fmaxf(s_zmax[tid], s_zmax[tid + s]);
        __syncthreads();
    }
    float tile_max_z = s_zmax[0];

    float tile_x0 = (float)(tx * 16);
    float tile_y0 = (float)(ty * 16);
    float tile_x1 = (float)(tx * 16 + 16);
    float tile_y1 = (float)(ty * 16 + 16);

    __shared__ int s_scan[256];
    __shared__ int s_tmp[256];
    __shared__ float s_ux[256], s_uy[256], s_z[256], s_ia[256], s_ib[256], s_ic[256];
    __shared__ float s_r[256], s_g[256], s_b[256], s_a[256];

    const float* proj_b = proj + (size_t)b * P.N * 12;
    const long long* ord_b = order + (size_t)b * P.N;

    float acc_r = 0.0f, acc_g = 0.0f, acc_b = 0.0f;
    float T = 1.0f;
    float z_num = 0.0f, z_den = 0.0f;
    float fpx = (float)px + 0.5f;
    float fpy = (float)py + 0.5f;

    for (int base = 0; base < P.N; base += 256) {
        int slot = base + tid;
        int keep = 0;
        float gx = 0.0f, gy = 0.0f, gz = 1e9f, gia = 0.0f, gib = 0.0f, gic = 0.0f;
        float gr = 0.0f, gg = 0.0f, gb = 0.0f, ga = 0.0f;
        if (slot < P.N) {
            int g = (int)ord_b[slot];
            const float* gp = proj_b + (size_t)g * 12;
            if (gp[11] > 0.5f) {
                gx = gp[0]; gy = gp[1]; gz = gp[2];
                float rad = gp[10];
                if (gz <= tile_max_z && (gx + rad >= tile_x0) && (gx - rad <= tile_x1) &&
                    (gy + rad >= tile_y0) && (gy - rad <= tile_y1)) {
                    keep = 1;
                    gia = gp[3]; gib = gp[4]; gic = gp[5];
                    gr = gp[6]; gg = gp[7]; gb = gp[8]; ga = gp[9];
                }
            }
        }
        // Early stop if chunk starts strictly behind the farthest occluder in tile
        s_scan[tid] = keep;
        __syncthreads();

        // Inclusive prefix sum (Hillis-Steele, 8 steps, preserves exact front-to-back order)
        for (int off = 1; off < 256; off <<= 1) {
            int v = s_scan[tid];
            if (tid >= off) v += s_scan[tid - off];
            s_tmp[tid] = v;
            __syncthreads();
            s_scan[tid] = s_tmp[tid];
            __syncthreads();
        }
        int k_cnt = s_scan[255];
        if (keep != 0) {
            int pos = s_scan[tid] - 1;
            s_ux[pos] = gx; s_uy[pos] = gy; s_z[pos] = gz;
            s_ia[pos] = gia; s_ib[pos] = gib; s_ic[pos] = gic;
            s_r[pos] = gr; s_g[pos] = gg; s_b[pos] = gb; s_a[pos] = ga;
        }
        __syncthreads();

        if (inside && k_cnt > 0 && T >= 0.004f) {
            for (int j = 0; j < k_cnt; ++j) {
                float zj = s_z[j];
                if (zj >= my_occ) continue;
                float dx = fpx - s_ux[j];
                float dy = fpy - s_uy[j];
                float power = -0.5f * (s_ia[j] * dx * dx + 2.0f * s_ib[j] * dx * dy + s_ic[j] * dy * dy);
                if (power > 0.0f || power < -6.5f) continue;
                float a = fminf(0.99f, s_a[j] * expf(power));
                if (a < 0.004f) continue;
                float w = T * a;
                acc_r += w * s_r[j];
                acc_g += w * s_g[j];
                acc_b += w * s_b[j];
                z_num += w * zj;
                z_den += w;
                T *= (1.0f - a);
                if (T < 0.004f) break;
            }
        }
        if (__syncthreads_and(!inside || T < 0.004f)) break;
    }

    if (inside) {
        if (P.has_shadow != 0 && shadow_mask != nullptr) {
            float sh = shadow_mask[pix_idx];
            acc_r *= sh; acc_g *= sh; acc_b *= sh;
        }
        float bgr = P.bg_r, bgg = P.bg_g, bgb = P.bg_b;
        if (P.has_bg != 0 && bg_rgb != nullptr) {
            bgr = bg_rgb[pix_idx * 3 + 0];
            bgg = bg_rgb[pix_idx * 3 + 1];
            bgb = bg_rgb[pix_idx * 3 + 2];
        }
        out_rgb[pix_idx * 3 + 0] = gsat(acc_r + T * bgr);
        out_rgb[pix_idx * 3 + 1] = gsat(acc_g + T * bgg);
        out_rgb[pix_idx * 3 + 2] = gsat(acc_b + T * bgb);
        float gs_alpha = 1.0f - T;
        out_alpha[pix_idx] = gs_alpha;
        float gs_d = (z_den > 0.05f) ? (z_num / z_den) : P.max_depth;
        if (P.has_occ != 0 && my_occ < P.max_depth) {
            out_depth[pix_idx] = (gs_alpha > 0.5f && gs_d < my_occ) ? gs_d : my_occ;
        } else {
            out_depth[pix_idx] = gs_d;
        }
    }
}
"""


class _GsParams(ctypes.Structure):
    _fields_ = [
        ('B', ctypes.c_int), ('N', ctypes.c_int), ('H', ctypes.c_int), ('W', ctypes.c_int),
        ('conv', ctypes.c_int), ('has_sh_rest', ctypes.c_int), ('has_bg', ctypes.c_int), ('has_occ', ctypes.c_int),
        ('has_shadow', ctypes.c_int), ('pad1', ctypes.c_int), ('pad2', ctypes.c_int), ('pad3', ctypes.c_int),
        ('fx', ctypes.c_float), ('fy', ctypes.c_float), ('cx', ctypes.c_float), ('cy', ctypes.c_float),
        ('min_depth', ctypes.c_float), ('max_depth', ctypes.c_float), ('max_rad_px', ctypes.c_float),
        ('bg_r', ctypes.c_float), ('bg_g', ctypes.c_float), ('bg_b', ctypes.c_float),
        ('pad4', ctypes.c_float), ('pad5', ctypes.c_float),
    ]


def _get_gs_module() -> NvrtcModule:
    key = hashlib.sha256(_GS_CUDA_SRC.encode('utf-8')).hexdigest()[:14]
    mod = _GS_MOD_CACHE.get(key)
    if mod is None:
        mod = NvrtcModule(_GS_CUDA_SRC, f'fg_3dgs_{key}', extra_opts=(), use_cache=True)
        mod.func('gs_project_kernel')
        mod.func('gs_tile_raster_kernel')
        _GS_MOD_CACHE[key] = mod
    return mod


# ---------------------------------------------------------------------------
# GpuGaussianSplatRenderer
# ---------------------------------------------------------------------------
class GpuGaussianSplatRenderer:
    """Zero-host-sync, ``CUDAGraph``-capturable NVRTC 3DGS renderer & PBR z-buffer compositor."""

    def __init__(
        self,
        cloud: GaussianCloud,
        cfg: GaussianSplatCfg | None = None,
        *,
        batch: int = 1,
        device: str | torch.device = 'cuda',
    ) -> None:
        if not is_gaussian_splat_available():
            raise RuntimeError('CUDA GPU + NVRTC required for GpuGaussianSplatRenderer')
        self.cloud = cloud
        self.cfg = cfg if cfg is not None else GaussianSplatCfg()
        if self.cfg.convention not in ('robotics', 'opencv', 'opengl'):
            raise ValueError(f'Unsupported camera convention {self.cfg.convention!r}')
        self.uid: int = next(_NEXT_GS_UID)
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            self.device = torch.device('cuda')
        self.batch = int(batch)
        self.height = int(self.cfg.height)
        self.width = int(self.cfg.width)
        self.num_gaussians = int(cloud.num_gaussians)

        dev = self.device
        self._gpu = cloud.to_gpu(dev)
        self._mod = _get_gs_module()

        B, N, H, W = self.batch, self.num_gaussians, self.height, self.width
        self._proj = torch.zeros((B, N, 12), device=dev, dtype=torch.float32)
        self._depth_keys = torch.full((B, N), 1e9, device=dev, dtype=torch.float32)
        self.rgb = torch.zeros((B, H, W, 3), device=dev, dtype=torch.float32)
        self.depth = torch.zeros((B, H, W), device=dev, dtype=torch.float32)
        self.alpha = torch.zeros((B, H, W), device=dev, dtype=torch.float32)
        self.result = GaussianSplatResult(self.rgb, self.depth, self.alpha)

        fy = 0.5 * H / math.tan(0.5 * math.radians(self.cfg.fov_y_deg))
        self.fx = fy
        self.fy = fy
        self.cx = 0.5 * W
        self.cy = 0.5 * H

        p = _GsParams()
        p.B, p.N, p.H, p.W = B, N, H, W
        p.conv = {'robotics': 0, 'opencv': 1, 'opengl': 2}[self.cfg.convention]
        p.has_sh_rest = 1 if cloud.sh_rest is not None else 0
        p.has_bg = 0
        p.has_occ = 0
        p.has_shadow = 0
        p.fx, p.fy, p.cx, p.cy = self.fx, self.fy, self.cx, self.cy
        p.min_depth = float(self.cfg.min_depth)
        p.max_depth = float(self.cfg.max_depth)
        p.max_rad_px = float(self.cfg.max_radius_px)
        p.bg_r, p.bg_g, p.bg_b = (float(c) for c in self.cfg.bg_color)
        self._params = p

    def render(
        self,
        cam_pose: torch.Tensor,
        *,
        bg_rgb: torch.Tensor | None = None,
        occ_depth: torch.Tensor | None = None,
        shadow_mask: torch.Tensor | None = None,
    ) -> GaussianSplatResult:
        """Render 3DGS cloud (standalone or z-occluded/composited over ``bg_rgb`` + ``occ_depth``). Zero sync."""
        B, N, H, W = self.batch, self.num_gaussians, self.height, self.width
        if cam_pose.shape != (B, 7):
            raise ValueError(f'cam_pose must have shape ({B}, 7), got {tuple(cam_pose.shape)}')
        cam = (
            cam_pose
            if (cam_pose.device == self.device and cam_pose.dtype == torch.float32 and cam_pose.is_contiguous())
            else cam_pose.to(device=self.device, dtype=torch.float32).contiguous()
        )
        bg = (
            None if bg_rgb is None else (
                bg_rgb if (bg_rgb.device == self.device and bg_rgb.dtype == torch.float32 and bg_rgb.is_contiguous())
                else bg_rgb.to(device=self.device, dtype=torch.float32).contiguous()
            )
        )
        occ = (
            None if occ_depth is None else (
                occ_depth if (occ_depth.device == self.device and occ_depth.dtype == torch.float32 and occ_depth.is_contiguous())
                else occ_depth.to(device=self.device, dtype=torch.float32).contiguous()
            )
        )
        sh = (
            None if shadow_mask is None else (
                shadow_mask if (shadow_mask.device == self.device and shadow_mask.dtype == torch.float32 and shadow_mask.is_contiguous())
                else shadow_mask.to(device=self.device, dtype=torch.float32).contiguous()
            )
        )

        self._params.has_bg = 1 if bg is not None else 0
        self._params.has_occ = 1 if occ is not None else 0
        self._params.has_shadow = 1 if sh is not None else 0

        blk = 128
        self._mod.launch(
            'gs_project_kernel', ((B * N + blk - 1) // blk, 1, 1), (blk, 1, 1),
            [
                self._params, _ptr(cam),
                _ptr(self._gpu['means']), _ptr(self._gpu['scales']), _ptr(self._gpu['quats']),
                _ptr(self._gpu['opacities']), _ptr(self._gpu['sh0']), _ptr(self._gpu['sh_rest']),
                _ptr(self._proj), _ptr(self._depth_keys),
            ],
        )
        # GPU CUB radix sort per batch env (zero host sync, CUDAGraph-capturable!)
        order = torch.argsort(self._depth_keys, dim=-1, stable=False)
        tx = (W + 15) // 16
        ty = (H + 15) // 16
        self._mod.launch(
            'gs_tile_raster_kernel', (tx, ty, B), (16, 16, 1),
            [
                self._params, _ptr(self._proj), _ptr(order),
                _ptr(bg), _ptr(occ), _ptr(sh),
                _ptr(self.rgb), _ptr(self.depth), _ptr(self.alpha),
            ],
        )
        return self.result

    def composite_with_pbr(
        self,
        pbr_result: Any,
        cam_pose: torch.Tensor,
        *,
        shadow_mask: torch.Tensor | None = None,
        exclude_floor_seg0: bool = False,
    ) -> GaussianSplatResult:
        """Composite 3DGS with ``GpuPbrCamera`` output using exact z-buffer occlusion.

        When ``exclude_floor_seg0=True``, static floor hits (``seg_id == 0``) are treated as
        transparent background so the 3DGS floor shows through while robot/object pixels
        (``seg_id > 0``) occlude 3DGS cleanly and optional ``shadow_mask`` casts grounded robot
        shadows onto the 3DGS floor!
        """
        if exclude_floor_seg0:
            fg_mask = pbr_result.seg_id > 0
            occ = torch.where(fg_mask, pbr_result.depth, torch.full_like(pbr_result.depth, float(self.cfg.max_depth)))
            # Keep robot/object RGB where foreground hit, and PBR sky where sky hit
            bg = pbr_result.rgb
            return self.render(cam_pose, bg_rgb=bg, occ_depth=occ, shadow_mask=shadow_mask)
        return self.render(cam_pose, bg_rgb=pbr_result.rgb, occ_depth=pbr_result.depth, shadow_mask=shadow_mask)

    def capture_graph(
        self,
        cam_pose: torch.Tensor,
        *,
        bg_rgb: torch.Tensor | None = None,
        occ_depth: torch.Tensor | None = None,
        shadow_mask: torch.Tensor | None = None,
        warmup: int = 2,
    ) -> GaussianSplatGraph:
        """Capture 3DGS projection + GPU sort + tiled rasterization into a ``torch.cuda.CUDAGraph``."""
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(max(int(warmup), 0)):
                self.render(cam_pose, bg_rgb=bg_rgb, occ_depth=occ_depth, shadow_mask=shadow_mask)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            res = self.render(cam_pose, bg_rgb=bg_rgb, occ_depth=occ_depth, shadow_mask=shadow_mask)
        return GaussianSplatGraph(
            graph=graph, result=res, cam_pose=cam_pose,
            bg_rgb=bg_rgb, occ_depth=occ_depth, shadow_mask=shadow_mask,
        )
