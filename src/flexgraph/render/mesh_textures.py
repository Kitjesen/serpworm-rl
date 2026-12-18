"""Procedural PBR Material Textures, Panoramic HDRI IBL, and UV-Mapped Mesh Assets.

Pure-NumPy (+ optional Pillow for external PNG/image loading) asset builders feeding
``flexgraph.render.pbr_camera_gpu.GpuPbrCamera`` with zero MuJoCo / OpenGL dependencies:

- ``PbrTextureSet`` & ``TextureAtlas``: seamless tileable linear albedo, roughness, tangent-space
  normal, and metallic textures packed into contiguous ``[N_tex, T, T, 4]`` CUDA buffers (zero UV
  atlas gutter bleed, seamless periodic bilinear sampling).
- ``HdriEnvMap``: equirectangular HDR environment maps with 3 prefiltered GGX specular roughness
  mip levels plus exact solid-angle-weighted cosine diffuse irradiance.
- ``TriangleMeshAsset``: smooth-normal, UV-mapped, tangent-attributed triangle meshes (beveled
  boxes/tabletops, hollow ceramic mug with curved handle, sculpted carbon-fiber Go2 canopy,
  sculpted robotic arm links, and general surfaces of revolution).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from flexgraph.sensors.bvh import GpuTriangleBVH

__all__ = [
    'PbrTextureSet',
    'TextureAtlas',
    'HdriEnvMap',
    'TriangleMeshAsset',
    'make_brushed_aluminum_texture',
    'make_oak_wood_texture',
    'make_carbon_fiber_texture',
    'make_architectural_concrete_texture',
    'make_ceramic_tile_texture',
    'make_matte_rubber_texture',
    'make_checkerboard_texture',
    'make_glazed_ceramic_texture',
    'load_pbr_texture_from_png',
    'build_default_texture_atlas',
    'make_studio_softbox_hdri',
    'make_outdoor_daylight_hdri',
    'load_hdri_image',
    'compute_vertex_normals',
    'compute_face_tangents',
    'make_beveled_box_mesh',
    'make_ceramic_mug_mesh',
    'make_sculpted_go2_shell_mesh',
    'make_sculpted_link_mesh',
    'make_lathe_mesh',
]

_NEXT_ATLAS_UID = itertools.count(1)
_NEXT_HDRI_UID = itertools.count(1)
_NEXT_MESH_UID = itertools.count(1)


# ---------------------------------------------------------------------------
# Tileable 2D procedural noise & normal-map synthesis (pure NumPy)
# ---------------------------------------------------------------------------
def _srgb_to_linear(img: np.ndarray) -> np.ndarray:
    x = np.clip(img.astype(np.float32, copy=False), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _periodic_value_noise(
    size: int, period_x: int, period_y: int, rng: np.random.Generator,
) -> np.ndarray:
    """Seamless periodic quintic-interpolated value noise in [0, 1] of shape ``(size, size)``."""
    px = max(int(period_x), 1)
    py = max(int(period_y), 1)
    grid = rng.random((py, px), dtype=np.float32)

    if size >= 256 and torch.cuda.is_available():
        dev = torch.device('cuda')
        gt = torch.from_numpy(grid).to(dev)
        ar = torch.arange(size, device=dev, dtype=torch.float32) / float(size)
        ux = ar * float(px)
        uy = ar * float(py)
        fx = ux - torch.floor(ux)
        fy = uy - torch.floor(uy)
        x0 = torch.floor(ux).to(torch.long) % px
        y0 = torch.floor(uy).to(torch.long) % py
        x1 = (x0 + 1) % px
        y1 = (y0 + 1) % py
        sx = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
        sy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
        row0 = gt.index_select(0, y0)
        row1 = gt.index_select(0, y1)
        c00 = row0.index_select(1, x0)
        c10 = row0.index_select(1, x1)
        c01 = row1.index_select(1, x0)
        c11 = row1.index_select(1, x1)
        top = c00 + (c10 - c00) * sx[None, :]
        bot = c01 + (c11 - c01) * sx[None, :]
        return (top + (bot - top) * sy[:, None]).cpu().numpy()

    ux = (np.arange(size, dtype=np.float32) / float(size)) * float(px)
    uy = (np.arange(size, dtype=np.float32) / float(size)) * float(py)

    x0 = np.floor(ux).astype(np.int32) % px
    y0 = np.floor(uy).astype(np.int32) % py
    x1 = (x0 + 1) % px
    y1 = (y0 + 1) % py

    fx = ux - np.floor(ux)
    fy = uy - np.floor(uy)
    sx = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    sy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)

    c00 = grid[np.ix_(y0, x0)]
    c10 = grid[np.ix_(y0, x1)]
    c01 = grid[np.ix_(y1, x0)]
    c11 = grid[np.ix_(y1, x1)]

    top = c00 + (c10 - c00) * sx[None, :]
    bot = c01 + (c11 - c01) * sx[None, :]
    return (top + (bot - top) * sy[:, None]).astype(np.float32)


def _periodic_fbm(
    size: int,
    base_px: int,
    base_py: int,
    octaves: int,
    rng: np.random.Generator,
    persistence: float = 0.5,
) -> np.ndarray:
    px, py = max(int(base_px), 1), max(int(base_py), 1)
    if size >= 256 and torch.cuda.is_available():
        dev = torch.device('cuda')
        acc = torch.zeros((size, size), device=dev, dtype=torch.float32)
        ar = torch.arange(size, device=dev, dtype=torch.float32) / float(size)
        amp = 1.0
        norm = 0.0
        for _ in range(max(int(octaves), 1)):
            grid = rng.random((py, px), dtype=np.float32)
            gt = torch.from_numpy(grid).to(dev)
            ux = ar * float(px)
            uy = ar * float(py)
            fx = ux - torch.floor(ux)
            fy = uy - torch.floor(uy)
            x0 = torch.floor(ux).to(torch.long) % px
            y0 = torch.floor(uy).to(torch.long) % py
            x1 = (x0 + 1) % px
            y1 = (y0 + 1) % py
            sx = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
            sy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
            row0 = gt.index_select(0, y0)
            row1 = gt.index_select(0, y1)
            top = row0.index_select(1, x0) + (row0.index_select(1, x1) - row0.index_select(1, x0)) * sx[None, :]
            bot = row1.index_select(1, x0) + (row1.index_select(1, x1) - row1.index_select(1, x0)) * sx[None, :]
            acc.add_(top + (bot - top) * sy[:, None], alpha=amp)
            norm += amp
            amp *= float(persistence)
            px = min(px * 2, size)
            py = min(py * 2, size)
        return (acc / max(norm, 1e-8)).cpu().numpy()

    acc = np.zeros((size, size), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    for _ in range(max(int(octaves), 1)):
        acc += amp * _periodic_value_noise(size, px, py, rng)
        norm += amp
        amp *= float(persistence)
        px = min(px * 2, size)
        py = min(py * 2, size)
    return (acc / max(norm, 1e-8)).astype(np.float32)


def _height_to_normal(height: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Periodic central-difference heightfield -> unit tangent-space normal ``[H, W, 3]``."""
    h = np.asarray(height, dtype=np.float32)
    if h.ndim == 2 and h.shape[0] >= 256 and torch.cuda.is_available():
        ht = torch.from_numpy(np.ascontiguousarray(h)).to(torch.device('cuda'))
        dx = 0.5 * (torch.roll(ht, -1, dims=1) - torch.roll(ht, 1, dims=1)) * float(strength)
        dy = 0.5 * (torch.roll(ht, -1, dims=0) - torch.roll(ht, 1, dims=0)) * float(strength)
        inv = torch.rsqrt((dx * dx + dy * dy + 1.0).clamp_min(1e-12))
        return torch.stack((-dx * inv, -dy * inv, inv), dim=-1).cpu().numpy()
    dx = 0.5 * (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * float(strength)
    dy = 0.5 * (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * float(strength)
    nx = -dx
    ny = -dy
    nz = np.ones_like(h, dtype=np.float32)
    inv = 1.0 / np.sqrt(np.maximum(nx * nx + ny * ny + nz * nz, 1e-12))
    return np.stack([nx * inv, ny * inv, nz * inv], axis=-1).astype(np.float32)


def _resize_array_2d(arr: np.ndarray, size: int) -> np.ndarray:
    """Bilinear resize of ``[H, W]`` or ``[H, W, C]`` float32 array to ``(size, size[, C])``."""
    if arr.shape[0] == size and arr.shape[1] == size:
        return np.ascontiguousarray(arr, dtype=np.float32)
    t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
    if t.ndim == 2:
        out = torch.nn.functional.interpolate(
            t[None, None], size=(size, size), mode='bilinear', align_corners=False,
        )[0, 0]
    else:
        out = torch.nn.functional.interpolate(
            t.permute(2, 0, 1)[None], size=(size, size), mode='bilinear', align_corners=False,
        )[0].permute(1, 2, 0)
    return out.contiguous().numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# PBR Material Texture Sets & TextureAtlas
# ---------------------------------------------------------------------------
@dataclass
class PbrTextureSet:
    """One tileable PBR texture set (linear albedo, roughness, tangent normal, metallic)."""

    name: str
    albedo: np.ndarray     # [H, W, 3] float32 linear RGB in [0, 1]
    roughness: np.ndarray  # [H, W] float32 in [0.04, 1.0]
    normal: np.ndarray     # [H, W, 3] float32 unit tangent-space normal (nz > 0)
    metallic: np.ndarray   # [H, W] float32 in [0, 1]

    def __post_init__(self) -> None:
        self.albedo = np.clip(np.asarray(self.albedo, dtype=np.float32), 0.0, 1.0)
        self.roughness = np.clip(np.asarray(self.roughness, dtype=np.float32), 0.04, 1.0)
        n = np.asarray(self.normal, dtype=np.float32)
        nlen = np.sqrt(np.maximum(np.sum(n * n, axis=-1, keepdims=True), 1e-12))
        self.normal = (n / nlen).astype(np.float32)
        self.metallic = np.clip(np.asarray(self.metallic, dtype=np.float32), 0.0, 1.0)

    def resized(self, size: int) -> 'PbrTextureSet':
        if self.albedo.shape[0] == size and self.albedo.shape[1] == size:
            return self
        return PbrTextureSet(
            name=self.name,
            albedo=_resize_array_2d(self.albedo, size),
            roughness=_resize_array_2d(self.roughness, size),
            normal=_resize_array_2d(self.normal, size),
            metallic=_resize_array_2d(self.metallic, size),
        )


def make_brushed_aluminum_texture(
    size: int = 256,
    *,
    tint: tuple[float, float, float] = (0.80, 0.83, 0.87),
    roughness: float = 0.25,
    metallic: float = 0.92,
    seed: int = 101,
    name: str = 'brushed_aluminum',
) -> PbrTextureSet:
    """Anisotropic CNC-machined brushed aluminum with fine directional streaks."""
    rng = np.random.default_rng(seed)
    fine = _periodic_fbm(size, base_px=4, base_py=96, octaves=3, rng=rng, persistence=0.55)
    micro = _periodic_value_noise(size, period_x=8, period_y=min(size, 192), rng=rng)
    macro = _periodic_fbm(size, base_px=2, base_py=8, octaves=2, rng=rng, persistence=0.5)
    grain = 0.55 * fine + 0.30 * micro + 0.15 * macro

    base = np.asarray(tint, dtype=np.float32)[None, None, :]
    mod = (0.87 + 0.24 * grain)[..., None]
    albedo = np.clip(base * mod, 0.0, 1.0)
    rough = np.clip(float(roughness) + 0.11 * (0.5 - grain), 0.08, 0.60)
    metal = np.full((size, size), float(metallic), dtype=np.float32)
    normal = _height_to_normal(grain, strength=0.65)
    return PbrTextureSet(name=name, albedo=albedo, roughness=rough, normal=normal, metallic=metal)


def make_oak_wood_texture(
    size: int = 256,
    *,
    warm_tint: tuple[float, float, float] = (0.56, 0.35, 0.17),
    roughness: float = 0.42,
    planks: int = 4,
    seed: int = 202,
    name: str = 'oak_wood',
) -> PbrTextureSet:
    """Seamless warm European oak wood grain with cathedral rings, pores, and plank seams."""
    rng = np.random.default_rng(seed)
    u = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[:, None]

    # Plank variation across V
    n_planks = max(int(planks), 1)
    pv = v * float(n_planks)
    plank_id = np.floor(pv).astype(np.int32)
    plank_f = pv - np.floor(pv)
    edge = np.minimum(plank_f, 1.0 - plank_f)
    seam = np.clip(1.0 - edge / 0.022, 0.0, 1.0) ** 2

    plank_shifts = rng.uniform(0.0, 1.0, size=n_planks).astype(np.float32)
    plank_tones = rng.uniform(0.88, 1.12, size=n_planks).astype(np.float32)
    shift_v = plank_shifts[plank_id]
    tone_v = plank_tones[plank_id]

    warp = _periodic_fbm(size, base_px=3, base_py=6, octaves=4, rng=rng, persistence=0.55)
    pores = _periodic_fbm(size, base_px=8, base_py=96, octaves=3, rng=rng, persistence=0.55)
    fine_grain = _periodic_value_noise(size, period_x=16, period_y=min(size, 160), rng=rng)

    ring_phase = (v * 9.0 + shift_v * 3.0 + 0.45 * np.sin(2.0 * math.pi * (u + shift_v)) + 2.6 * warp) * 2.0 * math.pi
    rings = 0.5 + 0.5 * np.sin(ring_phase)
    rings = np.power(rings, 0.65)

    dark_wood = np.asarray(warm_tint, dtype=np.float32) * np.array([0.46, 0.40, 0.34], dtype=np.float32)
    light_wood = np.asarray(warm_tint, dtype=np.float32) * np.array([1.22, 1.18, 1.08], dtype=np.float32)
    col = dark_wood[None, None, :] * (1.0 - rings[..., None]) + light_wood[None, None, :] * rings[..., None]
    col *= (0.86 + 0.24 * pores - 0.08 * (1.0 - fine_grain))[..., None]
    col *= tone_v[..., None]
    # Darken plank seams
    seam_col = np.array([0.07, 0.045, 0.025], dtype=np.float32)[None, None, :]
    albedo = np.clip(col * (1.0 - 0.85 * seam[..., None]) + seam_col * (0.85 * seam[..., None]), 0.0, 1.0)

    rough = np.clip(
        float(roughness) + 0.16 * (1.0 - rings) + 0.12 * (1.0 - pores) + 0.35 * seam,
        0.18,
        0.95,
    )
    metal = np.zeros((size, size), dtype=np.float32)
    height = 0.35 * rings + 0.25 * pores + 0.12 * fine_grain - 0.90 * seam
    normal = _height_to_normal(height, strength=1.25)
    return PbrTextureSet(name=name, albedo=albedo, roughness=rough, normal=normal, metallic=metal)


def make_carbon_fiber_texture(
    size: int = 256,
    *,
    repeats: int = 16,
    roughness: float = 0.20,
    seed: int = 303,
    name: str = 'carbon_fiber',
) -> PbrTextureSet:
    """Authentic 2x2 twill woven carbon-fiber composite with clearcoat sheen."""
    rng = np.random.default_rng(seed)
    rep = max(int(repeats), 4)
    gu = (np.arange(size, dtype=np.float32) / float(size)) * float(rep) * 2.0
    gv = (np.arange(size, dtype=np.float32) / float(size)) * float(rep) * 2.0
    uu, vv = np.meshgrid(gu, gv, indexing='xy')

    iu = np.floor(uu).astype(np.int32)
    iv = np.floor(vv).astype(np.int32)
    fu = uu - np.floor(uu)
    fv = vv - np.floor(vv)

    # 2x2 twill pattern: diagonal step by 1 every row
    twill = ((iu + iv) % 4) < 2  # True = horizontal warp tow, False = vertical weft tow

    # Smooth domed height across each tow + fine filament striations
    arch_u = np.sin(math.pi * fu)
    arch_v = np.sin(math.pi * fv)
    dome_warp = np.power(np.clip(arch_v, 0.0, 1.0), 0.7) * (0.65 + 0.35 * np.sin(math.pi * fu))
    dome_weft = np.power(np.clip(arch_u, 0.0, 1.0), 0.7) * (0.65 + 0.35 * np.sin(math.pi * fv))
    dome = np.where(twill, dome_warp, dome_weft)

    fil_warp = 0.5 + 0.5 * np.sin(2.0 * math.pi * fv * 6.0)
    fil_weft = 0.5 + 0.5 * np.sin(2.0 * math.pi * fu * 6.0)
    fil = np.where(twill, fil_warp, fil_weft)
    micro = _periodic_value_noise(size, period_x=32, period_y=32, rng=rng)

    # Anisotropic directional tonal contrast between warp & weft tows
    dir_tint = np.where(twill, 1.18, 0.78).astype(np.float32)
    lum = (0.022 + 0.088 * dome * dir_tint) * (0.90 + 0.16 * fil) * (0.94 + 0.12 * micro)
    albedo = np.stack([lum * 0.96, lum * 1.00, lum * 1.08], axis=-1)
    albedo = np.clip(albedo, 0.0, 1.0).astype(np.float32)

    rough = np.clip(float(roughness) + 0.14 * (1.0 - dome) + 0.05 * (1.0 - fil), 0.10, 0.55)
    metal = np.clip(0.10 + 0.24 * dome, 0.0, 0.45).astype(np.float32)
    height = 0.85 * dome + 0.12 * fil
    normal = _height_to_normal(height, strength=1.55)
    return PbrTextureSet(name=name, albedo=albedo, roughness=rough, normal=normal, metallic=metal)


def make_architectural_concrete_texture(
    size: int = 256,
    *,
    tint: tuple[float, float, float] = (0.48, 0.47, 0.45),
    roughness: float = 0.80,
    seed: int = 404,
    name: str = 'architectural_concrete',
) -> PbrTextureSet:
    """Board-formed troweled architectural concrete with mineral mottling & pores."""
    rng = np.random.default_rng(seed)
    macro = _periodic_fbm(size, base_px=4, base_py=4, octaves=4, rng=rng, persistence=0.55)
    fine = _periodic_fbm(size, base_px=24, base_py=24, octaves=3, rng=rng, persistence=0.60)
    pits = np.clip((_periodic_value_noise(size, 64, 64, rng) - 0.84) / 0.16, 0.0, 1.0)

    # Subtle 2x2 architectural formwork joints
    u = np.linspace(0.0, 2.0, size, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 2.0, size, endpoint=False, dtype=np.float32)[:, None]
    fu = u - np.floor(u)
    fv = v - np.floor(v)
    edge = np.minimum(np.minimum(fu, 1.0 - fu), np.minimum(fv, 1.0 - fv))
    seam = np.clip(1.0 - edge / 0.014, 0.0, 1.0) ** 2

    base = np.asarray(tint, dtype=np.float32)[None, None, :]
    tone = (0.80 + 0.30 * macro + 0.14 * (fine - 0.5) - 0.22 * pits) * (1.0 - 0.45 * seam)
    albedo = np.clip(base * tone[..., None], 0.0, 1.0)
    rough = np.clip(float(roughness) + 0.12 * (fine - 0.5) + 0.10 * pits + 0.12 * seam, 0.45, 0.98)
    metal = np.zeros((size, size), dtype=np.float32)
    height = 0.40 * macro + 0.35 * fine - 0.55 * pits - 0.65 * seam
    normal = _height_to_normal(height, strength=1.10)
    return PbrTextureSet(name=name, albedo=albedo, roughness=rough, normal=normal, metallic=metal)


def make_ceramic_tile_texture(
    size: int = 256,
    *,
    glaze_color: tuple[float, float, float] = (0.84, 0.86, 0.88),
    grout_color: tuple[float, float, float] = (0.20, 0.21, 0.23),
    tiles: int = 4,
    roughness: float = 0.14,
    seed: int = 505,
    name: str = 'ceramic_tile',
) -> PbrTextureSet:
    """Glossy chamfered studio ceramic tiles with recessed matte grout."""
    rng = np.random.default_rng(seed)
    nt = max(int(tiles), 1)
    u = np.linspace(0.0, float(nt), size, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0.0, float(nt), size, endpoint=False, dtype=np.float32)[:, None]
    iu = np.floor(u).astype(np.int32)
    iv = np.floor(v).astype(np.int32)
    fu = u - np.floor(u)
    fv = v - np.floor(v)

    edge = np.minimum(np.minimum(fu, 1.0 - fu), np.minimum(fv, 1.0 - fv))
    grout = np.clip(1.0 - edge / 0.032, 0.0, 1.0)
    grout = grout * grout * (3.0 - 2.0 * grout)
    bevel = np.clip(edge / 0.085, 0.0, 1.0)
    bevel = bevel * bevel * (3.0 - 2.0 * bevel)

    tile_var = 0.94 + 0.12 * rng.random((nt, nt), dtype=np.float32)
    tv = tile_var[iv % nt, iu % nt]
    glaze_ripple = _periodic_fbm(size, base_px=8, base_py=8, octaves=3, rng=rng)

    gc = np.asarray(glaze_color, dtype=np.float32)[None, None, :] * tv[..., None] * (0.96 + 0.08 * glaze_ripple[..., None])
    grc = np.asarray(grout_color, dtype=np.float32)[None, None, :]
    albedo = np.clip(gc * (1.0 - grout[..., None]) + grc * grout[..., None], 0.0, 1.0)
    rough = np.clip(float(roughness) * (1.0 - grout) + 0.94 * grout, 0.06, 0.98)
    metal = np.zeros((size, size), dtype=np.float32)
    height = 0.75 * bevel + 0.06 * glaze_ripple - 0.55 * grout
    normal = _height_to_normal(height, strength=1.35)
    return PbrTextureSet(name=name, albedo=albedo, roughness=rough, normal=normal, metallic=metal)


def make_matte_rubber_texture(
    size: int = 256,
    *,
    tint: tuple[float, float, float] = (0.040, 0.043, 0.048),
    roughness: float = 0.88,
    seed: int = 606,
    name: str = 'matte_rubber',
) -> PbrTextureSet:
    """Micro-pebbled vulcanized elastomer / industrial robotic grip rubber."""
    rng = np.random.default_rng(seed)
    pebble = _periodic_fbm(size, base_px=40, base_py=40, octaves=3, rng=rng, persistence=0.60)
    macro = _periodic_fbm(size, base_px=6, base_py=6, octaves=2, rng=rng, persistence=0.50)
    base = np.asarray(tint, dtype=np.float32)[None, None, :]
    albedo = np.clip(base * ((0.82 + 0.36 * pebble) * (0.92 + 0.16 * macro))[..., None], 0.0, 1.0)
    rough = np.clip(float(roughness) + 0.08 * (0.5 - pebble), 0.70, 0.98)
    metal = np.zeros((size, size), dtype=np.float32)
    normal = _height_to_normal(pebble, strength=1.20)
    return PbrTextureSet(name=name, albedo=albedo, roughness=rough, normal=normal, metallic=metal)


def make_checkerboard_texture(
    size: int = 256,
    *,
    cells: int = 8,
    color_a: tuple[float, float, float] = (0.86, 0.86, 0.84),
    color_b: tuple[float, float, float] = (0.09, 0.10, 0.12),
    roughness: float = 0.38,
    name: str = 'checkerboard',
) -> PbrTextureSet:
    """Crisp calibration / tabletop checkerboard texture."""
    nc = max(int(cells), 2)
    u = np.linspace(0.0, float(nc), size, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0.0, float(nc), size, endpoint=False, dtype=np.float32)[:, None]
    parity = ((np.floor(u).astype(np.int32) + np.floor(v).astype(np.int32)) & 1).astype(np.float32)
    ca = np.asarray(color_a, dtype=np.float32)[None, None, :]
    cb = np.asarray(color_b, dtype=np.float32)[None, None, :]
    albedo = ca * (1.0 - parity[..., None]) + cb * parity[..., None]
    rough = np.full((size, size), float(roughness), dtype=np.float32)
    metal = np.zeros((size, size), dtype=np.float32)
    normal = _height_to_normal(parity, strength=0.18)
    return PbrTextureSet(name=name, albedo=albedo, roughness=rough, normal=normal, metallic=metal)


def make_glazed_ceramic_texture(
    size: int = 256,
    *,
    glaze_color: tuple[float, float, float] = (0.09, 0.36, 0.54),
    accent_color: tuple[float, float, float] = (0.19, 0.54, 0.68),
    roughness: float = 0.11,
    seed: int = 707,
    name: str = 'glazed_ceramic',
) -> PbrTextureSet:
    """Artisan kiln-glazed stoneware ceramic with wheel-thrown ridges and glossy specular sheen."""
    rng = np.random.default_rng(seed)
    v = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[:, None]
    mottle = _periodic_fbm(size, base_px=6, base_py=6, octaves=4, rng=rng, persistence=0.55)
    speckle = np.clip((_periodic_value_noise(size, 64, 64, rng) - 0.88) / 0.12, 0.0, 1.0)
    # Subtle horizontal potter's wheel ridges
    ridges = 0.5 + 0.5 * np.sin(2.0 * math.pi * v * 18.0 + 0.8 * mottle)
    grad = np.clip(0.35 + 0.55 * v + 0.25 * (mottle - 0.5), 0.0, 1.0)

    c0 = np.asarray(glaze_color, dtype=np.float32)[None, None, :]
    c1 = np.asarray(accent_color, dtype=np.float32)[None, None, :]
    albedo = c0 * (1.0 - grad[..., None]) + c1 * grad[..., None]
    albedo *= (0.94 + 0.10 * ridges)[..., None]
    # Kiln mineral iron flecks
    fleck_col = np.array([0.05, 0.04, 0.035], dtype=np.float32)[None, None, :]
    albedo = np.clip(albedo * (1.0 - 0.70 * speckle[..., None]) + fleck_col * (0.70 * speckle[..., None]), 0.0, 1.0)

    rough = np.clip(float(roughness) + 0.06 * (1.0 - mottle) + 0.15 * speckle, 0.05, 0.45)
    metal = np.full((size, size), 0.04, dtype=np.float32)
    height = 0.22 * ridges + 0.18 * mottle - 0.15 * speckle
    normal = _height_to_normal(height, strength=0.45)
    return PbrTextureSet(name=name, albedo=albedo, roughness=rough, normal=normal, metallic=metal)


def load_pbr_texture_from_png(
    albedo_path: str | Path,
    *,
    roughness_path: str | Path | None = None,
    normal_path: str | Path | None = None,
    metallic_path: str | Path | None = None,
    default_roughness: float = 0.45,
    default_metallic: float = 0.0,
    size: int = 256,
    name: str | None = None,
) -> PbrTextureSet:
    """Load an external PNG/JPG PBR material set (sRGB albedo -> linear RGB) via Pillow."""
    from PIL import Image

    ap = Path(albedo_path)
    if not ap.is_file():
        raise FileNotFoundError(f'Albedo texture not found: {ap}')
    tex_name = name or ap.stem

    img_a = Image.open(ap).convert('RGB').resize((size, size), Image.Resampling.BILINEAR)
    albedo = _srgb_to_linear(np.asarray(img_a, dtype=np.float32) / 255.0)

    if roughness_path is not None:
        img_r = Image.open(roughness_path).convert('L').resize((size, size), Image.Resampling.BILINEAR)
        rough = np.clip(np.asarray(img_r, dtype=np.float32) / 255.0, 0.04, 1.0)
    else:
        rough = np.full((size, size), float(default_roughness), dtype=np.float32)

    if metallic_path is not None:
        img_m = Image.open(metallic_path).convert('L').resize((size, size), Image.Resampling.BILINEAR)
        metal = np.clip(np.asarray(img_m, dtype=np.float32) / 255.0, 0.0, 1.0)
    else:
        metal = np.full((size, size), float(default_metallic), dtype=np.float32)

    if normal_path is not None:
        img_n = Image.open(normal_path).convert('RGB').resize((size, size), Image.Resampling.BILINEAR)
        n = (np.asarray(img_n, dtype=np.float32) / 255.0) * 2.0 - 1.0
        n[..., 2] = np.maximum(n[..., 2], 0.05)
        n /= np.sqrt(np.maximum(np.sum(n * n, axis=-1, keepdims=True), 1e-12))
    else:
        # Derive subtle micro-bump normal from luminance if no explicit normal map provided
        lum = 0.2126 * albedo[..., 0] + 0.7152 * albedo[..., 1] + 0.0722 * albedo[..., 2]
        n = _height_to_normal(lum, strength=0.35)

    return PbrTextureSet(name=tex_name, albedo=albedo, roughness=rough, normal=n, metallic=metal)


class TextureAtlas:
    """Stacked GPU PBR texture atlas ``([N, T, T, 4] albedo+rough, [N, T, T, 4] normal+metal)``."""

    def __init__(self, tex_size: int = 256, textures: Sequence[PbrTextureSet] = ()) -> None:
        self.uid: int = next(_NEXT_ATLAS_UID)
        self.tex_size: int = int(tex_size)
        self._textures: list[PbrTextureSet] = []
        self._name_to_id: dict[str, int] = {}
        self._gpu_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for t in textures:
            self.add(t)

    def add(self, tex: PbrTextureSet) -> int:
        idx = len(self._textures)
        self._textures.append(tex.resized(self.tex_size))
        self._name_to_id[tex.name] = idx
        self._gpu_cache.clear()
        self.uid = next(_NEXT_ATLAS_UID)
        return idx

    def texture_id(self, name: str) -> int:
        if name not in self._name_to_id:
            raise KeyError(f'Unknown texture {name!r}; available: {list(self._name_to_id)}')
        return self._name_to_id[name]

    def __len__(self) -> int:
        return len(self._textures)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(t.name for t in self._textures)

    def to_gpu(self, device: str | torch.device = 'cuda') -> tuple[torch.Tensor, torch.Tensor]:
        dev = torch.device(device)
        key = str(dev)
        cached = self._gpu_cache.get(key)
        if cached is not None:
            return cached
        n = len(self._textures)
        t = self.tex_size
        if n == 0:
            ar = torch.zeros((1, 1, 1, 4), device=dev, dtype=torch.float32)
            nm = torch.zeros((1, 1, 1, 4), device=dev, dtype=torch.float32)
            nm[..., 2] = 1.0
            self._gpu_cache[key] = (ar, nm)
            return ar, nm
        ar_np = np.empty((n, t, t, 4), dtype=np.float32)
        nm_np = np.empty((n, t, t, 4), dtype=np.float32)
        for i, tex in enumerate(self._textures):
            ar_np[i, :, :, 0:3] = tex.albedo
            ar_np[i, :, :, 3] = tex.roughness
            nm_np[i, :, :, 0:3] = tex.normal
            nm_np[i, :, :, 3] = tex.metallic
        ar = torch.from_numpy(ar_np).to(device=dev, dtype=torch.float32).contiguous()
        nm = torch.from_numpy(nm_np).to(device=dev, dtype=torch.float32).contiguous()
        self._gpu_cache[key] = (ar, nm)
        return ar, nm


def build_default_texture_atlas(size: int = 256) -> TextureAtlas:
    """Default 8-material PBR atlas (brushed aluminum, oak wood, carbon fiber, concrete, ceramic, rubber, checker, glaze)."""
    return TextureAtlas(
        tex_size=size,
        textures=(
            make_brushed_aluminum_texture(size=size),
            make_oak_wood_texture(size=size),
            make_carbon_fiber_texture(size=size),
            make_architectural_concrete_texture(size=size),
            make_ceramic_tile_texture(size=size),
            make_matte_rubber_texture(size=size),
            make_checkerboard_texture(size=size),
            make_glazed_ceramic_texture(size=size),
        ),
    )


# ---------------------------------------------------------------------------
# Panoramic HDRI / Studio Sky-Dome IBL
# ---------------------------------------------------------------------------
def _blur_equirect(img: np.ndarray, sigma_px: float) -> np.ndarray:
    """Separable circular-azimuth / clamped-elevation Gaussian filter over ``[H, W, 3]`` HDR map."""
    if sigma_px <= 0.25:
        return np.ascontiguousarray(img, dtype=np.float32)
    rad = max(1, int(math.ceil(2.5 * sigma_px)))
    k = np.arange(-rad, rad + 1, dtype=np.float32)
    w = np.exp(-0.5 * (k / float(sigma_px)) ** 2)
    w /= np.sum(w)

    # Horizontal (azimuth: periodic wrap)
    tmp = np.zeros_like(img, dtype=np.float32)
    for off, wt in zip(k.astype(np.int32), w):
        tmp += float(wt) * np.roll(img, int(off), axis=1)

    # Vertical (elevation: edge-clamped)
    h = img.shape[0]
    out = np.zeros_like(img, dtype=np.float32)
    idx_base = np.arange(h, dtype=np.int32)
    for off, wt in zip(k.astype(np.int32), w):
        ii = np.clip(idx_base + int(off), 0, h - 1)
        out += float(wt) * tmp[ii]
    return np.ascontiguousarray(out, dtype=np.float32)


def _compute_diffuse_irradiance(
    env_hdr: np.ndarray, irr_w: int = 64, irr_h: int = 32,
) -> np.ndarray:
    """Exact solid-angle-weighted cosine-hemisphere diffuse irradiance ``[irr_h, irr_w, 3]``."""
    # Downsample source map to 32x16 for fast exact hemisphere integration (< 15 ms in NumPy)
    src_w, src_h = 32, 16
    src = _resize_array_2d(env_hdr, src_h) if env_hdr.shape[1] == env_hdr.shape[0] else None
    if src is None:
        t = torch.from_numpy(np.ascontiguousarray(env_hdr, dtype=np.float32)).permute(2, 0, 1)[None]
        src = torch.nn.functional.interpolate(
            t, size=(src_h, src_w), mode='bilinear', align_corners=False,
        )[0].permute(1, 2, 0).numpy().astype(np.float32)

    theta_s = (np.arange(src_h, dtype=np.float32) + 0.5) * (math.pi / float(src_h))
    phi_s = ((np.arange(src_w, dtype=np.float32) + 0.5) / float(src_w) - 0.5) * (2.0 * math.pi)
    ts, ps = np.meshgrid(theta_s, phi_s, indexing='ij')
    ds = np.stack([np.sin(ts) * np.cos(ps), np.sin(ts) * np.sin(ps), np.cos(ts)], axis=-1).reshape(-1, 3)
    domega = (np.sin(ts) * (math.pi / float(src_h)) * (2.0 * math.pi / float(src_w))).reshape(-1, 1)
    weighted_L = src.reshape(-1, 3) * domega  # [M, 3]

    theta_n = (np.arange(irr_h, dtype=np.float32) + 0.5) * (math.pi / float(irr_h))
    phi_n = ((np.arange(irr_w, dtype=np.float32) + 0.5) / float(irr_w) - 0.5) * (2.0 * math.pi)
    tn, pn = np.meshgrid(theta_n, phi_n, indexing='ij')
    dn = np.stack([np.sin(tn) * np.cos(pn), np.sin(tn) * np.sin(pn), np.cos(tn)], axis=-1).reshape(-1, 3)

    ndotl = np.maximum(dn @ ds.T, 0.0)  # [N_irr, M]
    irr = (ndotl @ weighted_L) * (1.0 / math.pi)
    return irr.reshape(irr_h, irr_w, 3).astype(np.float32)


@dataclass
class HdriEnvMap:
    """Equirectangular HDR environment map with 3 roughness specular mips + diffuse irradiance."""

    name: str
    env_mips: np.ndarray    # [3, H, W, 3] float32 linear HDR radiance
    irradiance: np.ndarray  # [H_irr, W_irr, 3] float32 cosine-weighted diffuse irradiance
    intensity: float = 1.0
    uid: int = field(default_factory=lambda: next(_NEXT_HDRI_UID))
    _gpu_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict, repr=False)

    @property
    def height(self) -> int:
        return int(self.env_mips.shape[1])

    @property
    def width(self) -> int:
        return int(self.env_mips.shape[2])

    @property
    def irr_height(self) -> int:
        return int(self.irradiance.shape[0])

    @property
    def irr_width(self) -> int:
        return int(self.irradiance.shape[1])

    @classmethod
    def from_equirect(cls, env_hdr: np.ndarray, *, name: str = 'hdri', intensity: float = 1.0) -> 'HdriEnvMap':
        hdr = np.maximum(np.asarray(env_hdr, dtype=np.float32), 0.0)
        h = hdr.shape[0]
        mip0 = np.ascontiguousarray(hdr, dtype=np.float32)
        mip1 = _blur_equirect(hdr, sigma_px=max(2.0, 0.045 * h))
        mip2 = _blur_equirect(hdr, sigma_px=max(5.0, 0.145 * h))
        mips = np.stack([mip0, mip1, mip2], axis=0).astype(np.float32)
        irr = _compute_diffuse_irradiance(hdr, irr_w=64, irr_h=32)
        return cls(name=name, env_mips=mips, irradiance=irr, intensity=float(intensity))

    def to_gpu(self, device: str | torch.device = 'cuda') -> tuple[torch.Tensor, torch.Tensor]:
        dev = torch.device(device)
        key = str(dev)
        cached = self._gpu_cache.get(key)
        if cached is not None:
            return cached
        spec = torch.from_numpy(np.ascontiguousarray(self.env_mips, dtype=np.float32)).to(dev).contiguous()
        irr = torch.from_numpy(np.ascontiguousarray(self.irradiance, dtype=np.float32)).to(dev).contiguous()
        self._gpu_cache[key] = (spec, irr)
        return spec, irr


def make_studio_softbox_hdri(
    width: int = 256,
    height: int = 128,
    *,
    intensity: float = 1.25,
    name: str = 'studio_softbox',
) -> HdriEnvMap:
    """High-contrast automotive/robotics studio cyclorama HDRI with warm key & cool rim softboxes."""
    theta = (np.arange(height, dtype=np.float32) + 0.5) * (math.pi / float(height))
    phi = ((np.arange(width, dtype=np.float32) + 0.5) / float(width) - 0.5) * (2.0 * math.pi)
    tt, pp = np.meshgrid(theta, phi, indexing='ij')
    dx = np.sin(tt) * np.cos(pp)
    dy = np.sin(tt) * np.sin(pp)
    dz = np.cos(tt)

    # Smooth studio cyclorama gradient (rich slate-blue zenith, soft warm-neutral horizon, dark studio floor)
    up_t = np.clip(dz, 0.0, 1.0)
    dn_t = np.clip(-dz, 0.0, 1.0)
    zen = np.array([0.14, 0.17, 0.23], dtype=np.float32)[None, None, :]
    hor = np.array([0.30, 0.32, 0.36], dtype=np.float32)[None, None, :]
    flr = np.array([0.10, 0.10, 0.11], dtype=np.float32)[None, None, :]
    hdr = np.where(
        dz[..., None] >= 0.0,
        hor * (1.0 - np.sqrt(up_t)[..., None]) + zen * np.sqrt(up_t)[..., None],
        hor * (1.0 - np.sqrt(dn_t)[..., None]) + flr * np.sqrt(dn_t)[..., None],
    ).astype(np.float32)

    def add_softbox(az_deg: float, el_deg: float, half_az: float, half_el: float, color: tuple[float, float, float]) -> None:
        az0 = math.radians(az_deg)
        el0 = math.radians(el_deg)
        el = 0.5 * math.pi - tt
        d_az = np.abs(np.arctan2(np.sin(pp - az0), np.cos(pp - az0)))
        d_el = np.abs(el - el0)
        # Smooth superellipse softbox mask with soft edge feather
        rx = np.clip(1.0 - np.maximum(d_az - math.radians(half_az) * 0.72, 0.0) / max(math.radians(half_az) * 0.38, 1e-4), 0.0, 1.0)
        ry = np.clip(1.0 - np.maximum(d_el - math.radians(half_el) * 0.72, 0.0) / max(math.radians(half_el) * 0.38, 1e-4), 0.0, 1.0)
        m = (rx * rx * (3.0 - 2.0 * rx)) * (ry * ry * (3.0 - 2.0 * ry))
        hdr[:] += m[..., None] * np.asarray(color, dtype=np.float32)[None, None, :]

    # Main overhead studio diffuser softbox
    add_softbox(25.0, 66.0, 48.0, 18.0, (5.2, 5.0, 4.7))
    # Warm right-front key light bank
    add_softbox(-42.0, 32.0, 26.0, 16.0, (4.4, 3.9, 3.2))
    # Cool cyan-blue left rim strip (makes metallic edges & carbon fiber pop)
    add_softbox(135.0, 22.0, 16.0, 24.0, (2.1, 3.2, 4.8))
    # High back kicker strip
    add_softbox(-148.0, 46.0, 24.0, 10.0, (2.8, 2.9, 3.2))
    # Subtle warm studio bounce card near horizon
    add_softbox(45.0, 8.0, 34.0, 8.0, (0.65, 0.62, 0.56))

    # Ensure dx/dy used cleanly (no lint warning)
    _ = dx, dy
    return HdriEnvMap.from_equirect(hdr, name=name, intensity=intensity)


def make_outdoor_daylight_hdri(
    width: int = 256,
    height: int = 128,
    *,
    sun_azimuth_deg: float = 38.0,
    sun_elevation_deg: float = 48.0,
    intensity: float = 1.15,
    name: str = 'outdoor_daylight',
) -> HdriEnvMap:
    """Physically-inspired outdoor Rayleigh/Mie sky dome with bright sun disc & clouds."""
    theta = (np.arange(height, dtype=np.float32) + 0.5) * (math.pi / float(height))
    phi = ((np.arange(width, dtype=np.float32) + 0.5) / float(width) - 0.5) * (2.0 * math.pi)
    tt, pp = np.meshgrid(theta, phi, indexing='ij')
    dx = np.sin(tt) * np.cos(pp)
    dy = np.sin(tt) * np.sin(pp)
    dz = np.cos(tt)

    az = math.radians(sun_azimuth_deg)
    el = math.radians(sun_elevation_deg)
    sx, sy, sz = math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)
    cos_sun = np.clip(dx * sx + dy * sy + dz * sz, -1.0, 1.0)

    up_t = np.clip(dz, 0.0, 1.0)
    dn_t = np.clip(-dz, 0.0, 1.0)
    zen = np.array([0.16, 0.42, 0.96], dtype=np.float32)[None, None, :]
    hor = np.array([0.78, 0.86, 0.96], dtype=np.float32)[None, None, :]
    gnd = np.array([0.22, 0.20, 0.17], dtype=np.float32)[None, None, :]
    hdr = np.where(
        dz[..., None] >= 0.0,
        hor * (1.0 - np.power(up_t, 0.55)[..., None]) + zen * np.power(up_t, 0.55)[..., None],
        hor * (1.0 - np.power(dn_t, 0.40)[..., None]) + gnd * np.power(dn_t, 0.40)[..., None],
    ).astype(np.float32)

    # Soft high cumulus clouds in upper hemisphere
    rng = np.random.default_rng(909)
    cloud_n = _periodic_fbm(height, base_px=4, base_py=4, octaves=4, rng=rng)
    cloud_n = _resize_array_2d(cloud_n, height)
    # Tile horizontally to match width
    t_cloud = torch.from_numpy(cloud_n)[None, None]
    cloud_w = torch.nn.functional.interpolate(t_cloud, size=(height, width), mode='bilinear', align_corners=False)[0, 0].numpy()
    cloud_mask = np.clip((cloud_w - 0.56) / 0.28, 0.0, 1.0) * np.clip((dz - 0.08) / 0.30, 0.0, 1.0) * np.clip(1.0 - dz * 0.4, 0.0, 1.0)
    hdr += cloud_mask[..., None] * np.array([0.75, 0.78, 0.82], dtype=np.float32)[None, None, :]

    # Solar aureole + crisp bright sun disc
    aureole = np.power(np.clip(cos_sun, 0.0, 1.0), 28.0) * 1.4
    disc = np.power(np.clip(cos_sun, 0.0, 1.0), 700.0) * 14.0
    sun_col = np.array([1.0, 0.94, 0.82], dtype=np.float32)[None, None, :]
    hdr += (aureole + disc)[..., None] * sun_col

    return HdriEnvMap.from_equirect(hdr, name=name, intensity=intensity)


def load_hdri_image(
    path: str | Path,
    *,
    width: int = 256,
    height: int = 128,
    exposure: float = 1.0,
    intensity: float = 1.0,
    name: str | None = None,
) -> HdriEnvMap:
    """Load an equirectangular PNG/JPG sky image into an ``HdriEnvMap`` with specular/diffuse IBL."""
    from PIL import Image

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f'HDRI image not found: {p}')
    img = Image.open(p).convert('RGB').resize((width, height), Image.Resampling.BILINEAR)
    lin = _srgb_to_linear(np.asarray(img, dtype=np.float32) / 255.0) * float(exposure)
    return HdriEnvMap.from_equirect(lin, name=name or p.stem, intensity=intensity)


# ---------------------------------------------------------------------------
# UV-Mapped Smooth-Normal TriangleMeshAsset Builders
# ---------------------------------------------------------------------------
def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted smooth per-vertex normals ``[V, 3]`` float32."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)  # magnitude = 2 * area
    vn = np.zeros_like(v, dtype=np.float64)
    np.add.at(vn, f[:, 0], fn)
    np.add.at(vn, f[:, 1], fn)
    np.add.at(vn, f[:, 2], fn)
    lens = np.linalg.norm(vn, axis=-1, keepdims=True)
    fallback = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
    vn = np.where(lens > 1e-12, vn / np.maximum(lens, 1e-12), fallback)
    return vn.astype(np.float32)


def compute_face_tangents(
    vertices: np.ndarray, faces: np.ndarray, uvs: np.ndarray,
) -> np.ndarray:
    """Per-triangle unit tangent + handedness sign ``[F, 4]`` float32 for normal-map shading."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    uv = np.asarray(uvs, dtype=np.float64)

    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0
    fn = np.cross(e1, e2)
    fn_len = np.linalg.norm(fn, axis=-1, keepdims=True)
    fn = np.where(fn_len > 1e-12, fn / np.maximum(fn_len, 1e-12), np.array([[0.0, 0.0, 1.0]]))

    du1 = uv[f[:, 1], 0] - uv[f[:, 0], 0]
    dv1 = uv[f[:, 1], 1] - uv[f[:, 0], 1]
    du2 = uv[f[:, 2], 0] - uv[f[:, 0], 0]
    dv2 = uv[f[:, 2], 1] - uv[f[:, 0], 1]
    det = du1 * dv2 - du2 * dv1

    good = np.abs(det) > 1e-10
    inv_det = np.where(good, 1.0 / np.where(good, det, 1.0), 0.0)
    t_raw = (e1 * dv2[:, None] - e2 * dv1[:, None]) * inv_det[:, None]
    b_raw = (e2 * du1[:, None] - e1 * du2[:, None]) * inv_det[:, None]

    # Gram-Schmidt orthogonalize T against geometric normal
    t_ortho = t_raw - fn * np.sum(fn * t_raw, axis=-1, keepdims=True)
    t_len = np.linalg.norm(t_ortho, axis=-1, keepdims=True)

    # Orthonormal fallback when UV is degenerate
    alt = np.where(np.abs(fn[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]))
    t_fb = np.cross(alt, fn)
    t_fb /= np.maximum(np.linalg.norm(t_fb, axis=-1, keepdims=True), 1e-12)

    valid_t = good[:, None] & (t_len > 1e-9)
    t_unit = np.where(valid_t, t_ortho / np.maximum(t_len, 1e-12), t_fb)
    sign = np.where(np.sum(np.cross(fn, t_unit) * b_raw, axis=-1) < 0.0, -1.0, 1.0)
    sign = np.where(valid_t[:, 0], sign, 1.0)
    return np.concatenate([t_unit, sign[:, None]], axis=-1).astype(np.float32)


@dataclass
class TriangleMeshAsset:
    """UV-mapped, smooth-normal triangle mesh asset with cached GPU BVH & per-face attributes."""

    name: str
    vertices: np.ndarray            # [V, 3] float32
    faces: np.ndarray               # [F, 3] int32
    normals: np.ndarray | None = None   # [V, 3] float32
    uvs: np.ndarray | None = None       # [V, 2] float32
    tangents: np.ndarray | None = None  # [F, 4] float32
    uid: int = field(default_factory=lambda: next(_NEXT_MESH_UID))
    _bvh_cache: dict[str, GpuTriangleBVH] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.vertices = np.ascontiguousarray(self.vertices, dtype=np.float32)
        self.faces = np.ascontiguousarray(self.faces, dtype=np.int32)
        if self.normals is None:
            self.normals = compute_vertex_normals(self.vertices, self.faces)
        else:
            n = np.asarray(self.normals, dtype=np.float32)
            n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
            self.normals = np.ascontiguousarray(n, dtype=np.float32)
        if self.uvs is None:
            # Default planar XY UVs
            v = self.vertices
            span = np.maximum(v.max(axis=0) - v.min(axis=0), 1e-4)
            u = (v[:, 0] - v[:, 0].min()) / span[0]
            w = (v[:, 1] - v[:, 1].min()) / span[1]
            self.uvs = np.stack([u, w], axis=-1).astype(np.float32)
        else:
            self.uvs = np.ascontiguousarray(self.uvs, dtype=np.float32)
        if self.tangents is None:
            self.tangents = compute_face_tangents(self.vertices, self.faces, self.uvs)
        else:
            self.tangents = np.ascontiguousarray(self.tangents, dtype=np.float32)

    @property
    def num_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def num_triangles(self) -> int:
        return int(self.faces.shape[0])

    def bounding_sphere(self) -> tuple[tuple[float, float, float], float]:
        lo = self.vertices.min(axis=0)
        hi = self.vertices.max(axis=0)
        ctr = 0.5 * (lo + hi)
        rad = float(np.linalg.norm(self.vertices - ctr[None, :], axis=-1).max())
        return (float(ctr[0]), float(ctr[1]), float(ctr[2])), max(rad, 1e-5)

    def build_bvh(self, device: str | torch.device = 'cuda') -> GpuTriangleBVH:
        dev = torch.device(device)
        key = str(dev)
        bvh = self._bvh_cache.get(key)
        if bvh is None:
            bvh = GpuTriangleBVH(self.vertices, self.faces, device=dev)
            self._bvh_cache[key] = bvh
        return bvh

    def pack_tri_attrs(self) -> np.ndarray:
        """Pack original-face attributes ``[F, 28] float32`` for GPU barycentric interpolation.

        Layout per face:
          0..2: v0, 3..5: e1, 6..8: e2,
          9..11: n0, 12..14: n1, 15..17: n2,
          18..19: uv0, 20..21: uv1, 22..23: uv2,
          24..26: tangent, 27: bitangent_sign.
        """
        f = self.faces
        v0 = self.vertices[f[:, 0]]
        v1 = self.vertices[f[:, 1]]
        v2 = self.vertices[f[:, 2]]
        out = np.empty((f.shape[0], 28), dtype=np.float32)
        out[:, 0:3] = v0
        out[:, 3:6] = v1 - v0
        out[:, 6:9] = v2 - v0
        out[:, 9:12] = self.normals[f[:, 0]]
        out[:, 12:15] = self.normals[f[:, 1]]
        out[:, 15:18] = self.normals[f[:, 2]]
        out[:, 18:20] = self.uvs[f[:, 0]]
        out[:, 20:22] = self.uvs[f[:, 1]]
        out[:, 22:24] = self.uvs[f[:, 2]]
        out[:, 24:28] = self.tangents
        return out


def make_beveled_box_mesh(
    half_extents: tuple[float, float, float] = (0.05, 0.05, 0.05),
    *,
    bevel: float = 0.006,
    segments: int = 3,
    uv_scale: float = 1.0,
    name: str = 'beveled_box',
) -> TriangleMeshAsset:
    """Watertight chamfered/filleted box with smooth rounded bevels & clean box-projected UVs."""
    hx, hy, hz = (float(c) for c in half_extents)
    r = min(float(bevel), 0.45 * min(hx, hy, hz))
    r = max(r, 1e-5)
    seg = max(int(segments), 1)
    ix, iy, iz = hx - r, hy - r, hz - r

    # Build 6 subdivided faces projected onto the rounded-box offset surface (clean per-face UV seams!)
    verts_list: list[np.ndarray] = []
    norms_list: list[np.ndarray] = []
    uvs_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    v_offset = 0

    # Grid parameter coordinates concentrating subdivisions on the beveled border regions
    def axis_coords(half_len: float, rad: float) -> np.ndarray:
        inner = max(half_len - rad, 0.0)
        # Bevel edge strips + middle span
        b_neg = np.linspace(-half_len, -inner, seg + 1, dtype=np.float64)
        b_pos = np.linspace(inner, half_len, seg + 1, dtype=np.float64)
        if inner > 1e-7:
            mid = np.linspace(-inner, inner, 3, dtype=np.float64)[1:-1]
            return np.concatenate([b_neg, mid, b_pos])
        return np.concatenate([b_neg[:-1], b_pos])

    # Face definitions: (normal_axis, sign, u_axis, v_axis)
    face_specs = [
        (0, +1.0, 1, 2),
        (0, -1.0, 1, 2),
        (1, +1.0, 0, 2),
        (1, -1.0, 0, 2),
        (2, +1.0, 0, 1),
        (2, -1.0, 0, 1),
    ]
    he_arr = np.array([hx, hy, hz], dtype=np.float64)
    in_arr = np.array([ix, iy, iz], dtype=np.float64)

    for n_ax, sgn, u_ax, v_ax in face_specs:
        us = axis_coords(he_arr[u_ax], r)
        vs = axis_coords(he_arr[v_ax], r)
        nu, nv = len(us), len(vs)
        uu, vv = np.meshgrid(us, vs, indexing='xy')  # [nv, nu]

        pts = np.zeros((nv, nu, 3), dtype=np.float64)
        pts[..., u_ax] = uu
        pts[..., v_ax] = vv
        pts[..., n_ax] = sgn * he_arr[n_ax]

        # Project onto rounded-box surface: core + r * normalize(pts - core)
        core = np.clip(pts, -in_arr[None, None, :], in_arr[None, None, :])
        diff = pts - core
        dlen = np.linalg.norm(diff, axis=-1, keepdims=True)
        nrm = np.where(dlen > 1e-12, diff / np.maximum(dlen, 1e-12), 0.0)
        # On strictly flat center points, set exact face normal
        flat_mask = dlen[..., 0] <= 1e-12
        if np.any(flat_mask):
            nrm[flat_mask, n_ax] = sgn
        v_pos = core + r * nrm

        # Clean world-metric UVs scaled by uv_scale
        uv = np.stack([
            (v_pos[..., u_ax] + he_arr[u_ax]) * float(uv_scale),
            (v_pos[..., v_ax] + he_arr[v_ax]) * float(uv_scale),
        ], axis=-1)

        verts_list.append(v_pos.reshape(-1, 3))
        norms_list.append(nrm.reshape(-1, 3))
        uvs_list.append(uv.reshape(-1, 2))

        # Check handedness of (u_axis x v_axis) vs sgn * n_axis to guarantee outward CCW winding
        eu = np.zeros(3); eu[u_ax] = 1.0
        ev = np.zeros(3); ev[v_ax] = 1.0
        en = np.zeros(3); en[n_ax] = sgn
        flip_wind = float(np.dot(np.cross(eu, ev), en)) < 0.0

        f_local = []
        for j in range(nv - 1):
            for i in range(nu - 1):
                i00 = v_offset + j * nu + i
                i10 = i00 + 1
                i01 = i00 + nu
                i11 = i01 + 1
                if not flip_wind:
                    f_local.append((i00, i10, i11))
                    f_local.append((i00, i11, i01))
                else:
                    f_local.append((i00, i11, i10))
                    f_local.append((i00, i01, i11))
        faces_list.append(np.asarray(f_local, dtype=np.int32))
        v_offset += nu * nv

    verts = np.concatenate(verts_list, axis=0).astype(np.float32)
    norms = np.concatenate(norms_list, axis=0).astype(np.float32)
    uvs = np.concatenate(uvs_list, axis=0).astype(np.float32)
    faces = np.concatenate(faces_list, axis=0).astype(np.int32)
    return TriangleMeshAsset(name=name, vertices=verts, faces=faces, normals=norms, uvs=uvs)


def make_lathe_mesh(
    profile_rz: Sequence[tuple[float, float]],
    *,
    radial_segs: int = 40,
    uv_v_scale: float = 1.0,
    name: str = 'lathe',
) -> TriangleMeshAsset:
    """Surface of revolution around +Z from an ordered 2D ``(radius, z)`` profile with smooth normals."""
    prof = np.asarray(profile_rz, dtype=np.float64)
    if prof.ndim != 2 or prof.shape[1] != 2 or prof.shape[0] < 2:
        raise ValueError('profile_rz must have shape (K >= 2, 2)')
    k_pts = prof.shape[0]
    n_seg = max(int(radial_segs), 8)

    # Arc length along profile for distortion-free V coordinates
    seg_len = np.linalg.norm(np.diff(prof, axis=0), axis=-1)
    arc = np.concatenate([[0.0], np.cumsum(seg_len)])
    total_arc = max(float(arc[-1]), 1e-6)
    v_coord = (arc / total_arc) * float(uv_v_scale)

    # Analytical 2D profile normals (outward to the right of increasing profile index: (+dz, -dr))
    dr = np.zeros(k_pts, dtype=np.float64)
    dz = np.zeros(k_pts, dtype=np.float64)
    for k in range(k_pts):
        if k == 0:
            dr[k] = prof[1, 0] - prof[0, 0]
            dz[k] = prof[1, 1] - prof[0, 1]
        elif k == k_pts - 1:
            dr[k] = prof[k, 0] - prof[k - 1, 0]
            dz[k] = prof[k, 1] - prof[k - 1, 1]
        else:
            dr[k] = prof[k + 1, 0] - prof[k - 1, 0]
            dz[k] = prof[k + 1, 1] - prof[k - 1, 1]
    nr = dz
    nz = -dr
    nlen = np.sqrt(np.maximum(nr * nr + nz * nz, 1e-16))
    nr /= nlen
    nz /= nlen

    # Duplicate seam column (n_seg + 1 columns) for seamless cylindrical U in [0, 1]
    thetas = np.linspace(0.0, 2.0 * math.pi, n_seg + 1, dtype=np.float64)
    ct = np.cos(thetas)
    st = np.sin(thetas)

    verts = np.empty((k_pts, n_seg + 1, 3), dtype=np.float64)
    norms = np.empty((k_pts, n_seg + 1, 3), dtype=np.float64)
    uvs = np.empty((k_pts, n_seg + 1, 2), dtype=np.float64)

    for k in range(k_pts):
        r, z = prof[k, 0], prof[k, 1]
        verts[k, :, 0] = r * ct
        verts[k, :, 1] = r * st
        verts[k, :, 2] = z
        if r < 1e-6:
            # Pole vertex normal along +/-Z
            norms[k, :, 0] = 0.0
            norms[k, :, 1] = 0.0
            norms[k, :, 2] = 1.0 if nz[k] >= 0.0 else -1.0
        else:
            norms[k, :, 0] = nr[k] * ct
            norms[k, :, 1] = nr[k] * st
            norms[k, :, 2] = nz[k]
        uvs[k, :, 0] = thetas / (2.0 * math.pi)
        uvs[k, :, 1] = v_coord[k]

    stride = n_seg + 1
    faces: list[tuple[int, int, int]] = []
    for k in range(k_pts - 1):
        r0 = prof[k, 0]
        r1 = prof[k + 1, 0]
        for s in range(n_seg):
            i00 = k * stride + s
            i01 = i00 + 1
            i10 = (k + 1) * stride + s
            i11 = i10 + 1
            if r0 > 1e-7:
                faces.append((i00, i01, i11))
            if r1 > 1e-7:
                faces.append((i00, i11, i10))

    return TriangleMeshAsset(
        name=name,
        vertices=verts.reshape(-1, 3).astype(np.float32),
        faces=np.asarray(faces, dtype=np.int32),
        normals=norms.reshape(-1, 3).astype(np.float32),
        uvs=uvs.reshape(-1, 2).astype(np.float32),
    )


def make_ceramic_mug_mesh(
    radius: float = 0.042,
    height: float = 0.095,
    wall: float = 0.0055,
    *,
    radial_segs: int = 44,
    handle_segs: int = 22,
    name: str = 'ceramic_mug',
) -> TriangleMeshAsset:
    """High-detail hollow ceramic mug (outer wall, rounded lip, concave interior, ergonomic handle)."""
    R = float(radius)
    H = float(height)
    w = min(float(wall), 0.30 * R)
    R_bot = 0.93 * R
    R_in = R - w
    z_in_bot = max(1.6 * w, 0.008)

    # Closed outward-normal profile (bottom center -> outer bevel -> outer wall -> rounded lip -> inner cavity -> inner floor center)
    profile: list[tuple[float, float]] = [
        (0.0, 0.0),
        (R_bot - 0.004, 0.0),
        (R_bot - 0.001, 0.0015),
        (R_bot, 0.0045),
    ]
    # Tapered outer wall (smooth slight organic curve)
    for t in np.linspace(0.08, 0.95, 10):
        z = float(t) * (H - 0.5 * w)
        r = R_bot + (R - R_bot) * (0.25 * float(t) + 0.75 * float(t) ** 0.7)
        profile.append((r, z))
    # Smooth semicircular top lip rim
    lip_r_mid = 0.5 * (R + R_in)
    lip_rad = 0.5 * w
    lip_z = H - lip_rad
    for ang in np.linspace(0.0, math.pi, 7):
        profile.append((lip_r_mid + lip_rad * math.cos(float(ang)), lip_z + lip_rad * math.sin(float(ang))))
    # Concave inner wall descending to inner floor
    for t in np.linspace(0.92, 0.08, 8):
        z = z_in_bot + float(t) * (lip_z - z_in_bot)
        r = (R_bot - w) + (R_in - (R_bot - w)) * float(t)
        profile.append((r, z))
    # Smooth inner bottom fillet + inner center
    profile.extend([
        (R_bot - w - 0.0025, z_in_bot + 0.0018),
        (R_bot - w - 0.006, z_in_bot),
        (0.0, z_in_bot),
    ])

    body = make_lathe_mesh(profile, radial_segs=radial_segs, uv_v_scale=1.6, name=f'{name}_body')

    # Ergonomic D-shaped curved handle along +X (cubic Bezier spine + elliptical tube sweep)
    p0 = np.array([R - 0.5 * w, 0.0, 0.77 * H], dtype=np.float64)
    p1 = np.array([R + 0.036, 0.0, 0.80 * H], dtype=np.float64)
    p2 = np.array([R + 0.034, 0.0, 0.22 * H], dtype=np.float64)
    p3 = np.array([R_bot - 0.5 * w, 0.0, 0.24 * H], dtype=np.float64)

    ns = max(int(handle_segs), 10)
    nt = 14
    ts = np.linspace(0.0, 1.0, ns + 1, dtype=np.float64)
    one = 1.0 - ts
    spine = (
        (one ** 3)[:, None] * p0
        + (3.0 * one ** 2 * ts)[:, None] * p1
        + (3.0 * one * ts ** 2)[:, None] * p2
        + (ts ** 3)[:, None] * p3
    )
    tang = (
        (3.0 * one ** 2)[:, None] * (p1 - p0)
        + (6.0 * one * ts)[:, None] * (p2 - p1)
        + (3.0 * ts ** 2)[:, None] * (p3 - p2)
    )
    tang /= np.maximum(np.linalg.norm(tang, axis=-1, keepdims=True), 1e-12)
    # Spine lies in XZ plane -> binormal is constant +Y!
    binorm = np.broadcast_to(np.array([[0.0, 1.0, 0.0]], dtype=np.float64), tang.shape)
    norm_s = np.cross(binorm, tang)
    norm_s /= np.maximum(np.linalg.norm(norm_s, axis=-1, keepdims=True), 1e-12)

    rx_h = max(0.0046, 0.85 * w)  # thickness in XZ plane
    ry_h = max(0.0068, 1.25 * w)  # width in Y (comfortable flat strap profile)
    angs = np.linspace(0.0, 2.0 * math.pi, nt + 1, dtype=np.float64)
    ca, sa = np.cos(angs), np.sin(angs)

    h_verts = np.empty((ns + 1, nt + 1, 3), dtype=np.float64)
    h_norms = np.empty((ns + 1, nt + 1, 3), dtype=np.float64)
    h_uvs = np.empty((ns + 1, nt + 1, 2), dtype=np.float64)
    for i in range(ns + 1):
        # Slight flare where handle meets mug wall
        flare = 1.0 + 0.16 * (1.0 - math.sin(math.pi * float(ts[i])))
        off = (rx_h * flare) * ca[:, None] * norm_s[i][None, :] + (ry_h * flare) * sa[:, None] * binorm[i][None, :]
        n_v = (ca[:, None] / rx_h) * norm_s[i][None, :] + (sa[:, None] / ry_h) * binorm[i][None, :]
        n_v /= np.maximum(np.linalg.norm(n_v, axis=-1, keepdims=True), 1e-12)
        h_verts[i] = spine[i][None, :] + off
        h_norms[i] = n_v
        h_uvs[i, :, 0] = angs / (2.0 * math.pi)
        h_uvs[i, :, 1] = float(ts[i]) * 0.8

    v_off = body.num_vertices
    stride = nt + 1
    h_faces: list[tuple[int, int, int]] = []
    for i in range(ns):
        for j in range(nt):
            i00 = v_off + i * stride + j
            i01 = i00 + 1
            i10 = v_off + (i + 1) * stride + j
            i11 = i10 + 1
            h_faces.append((i00, i10, i11))
            h_faces.append((i00, i11, i01))

    verts = np.concatenate([body.vertices, h_verts.reshape(-1, 3).astype(np.float32)], axis=0)
    norms = np.concatenate([body.normals, h_norms.reshape(-1, 3).astype(np.float32)], axis=0)
    uvs = np.concatenate([body.uvs, h_uvs.reshape(-1, 2).astype(np.float32)], axis=0)
    faces = np.concatenate([body.faces, np.asarray(h_faces, dtype=np.int32)], axis=0)
    return TriangleMeshAsset(name=name, vertices=verts, faces=faces, normals=norms, uvs=uvs)


def make_sculpted_go2_shell_mesh(
    length: float = 0.39,
    width: float = 0.114,
    height: float = 0.092,
    *,
    name: str = 'go2_carbon_shell',
) -> TriangleMeshAsset:
    """Aerodynamic chamfered quadruped torso canopy (sloped nose, shoulder flares, top deck)."""
    L = float(length)
    W = float(width)
    H = float(height)

    # Cross-section stations along X: (x_frac, y_scale, z_top_frac, z_bot_frac)
    stations = [
        (-0.50, 0.56, 0.28, -0.22),
        (-0.44, 0.84, 0.48, -0.34),
        (-0.30, 0.98, 0.56, -0.44),
        (-0.10, 1.02, 0.58, -0.46),
        (+0.12, 1.02, 0.58, -0.46),
        (+0.32, 0.96, 0.54, -0.42),
        (+0.45, 0.78, 0.38, -0.30),
        (+0.52, 0.46, 0.18, -0.18),
    ]
    n_ring = 24
    angs = np.linspace(0.0, 2.0 * math.pi, n_ring + 1, dtype=np.float64)
    # Superellipse cross section (n=3.4 gives sleek industrial chamfered corners!)
    ca = np.cos(angs)
    sa = np.sin(angs)
    sy = np.sign(ca) * np.power(np.abs(ca), 2.0 / 3.4)
    sz = np.sign(sa) * np.power(np.abs(sa), 2.0 / 3.4)

    n_st = len(stations)
    verts = np.empty((n_st, n_ring + 1, 3), dtype=np.float64)
    uvs = np.empty((n_st, n_ring + 1, 2), dtype=np.float64)
    for i, (xf, ys, zt, zb) in enumerate(stations):
        x = xf * L
        zc = 0.5 * (zt + zb) * H
        zh = 0.5 * (zt - zb) * H
        yh = 0.5 * W * ys
        verts[i, :, 0] = x
        verts[i, :, 1] = yh * sy
        verts[i, :, 2] = zc + zh * sz
        # Continuous metric-scaled UVs for crisp twill carbon fiber weave
        uvs[i, :, 0] = (xf + 0.5) * 1.4
        uvs[i, :, 1] = (angs / (2.0 * math.pi)) * 1.1

    stride = n_ring + 1
    faces: list[tuple[int, int, int]] = []
    for i in range(n_st - 1):
        for j in range(n_ring):
            i00 = i * stride + j
            i01 = i00 + 1
            i10 = (i + 1) * stride + j
            i11 = i10 + 1
            faces.append((i00, i01, i11))
            faces.append((i00, i11, i10))

    # End caps (rear & front nose)
    v_flat = verts.reshape(-1, 3)
    uv_flat = uvs.reshape(-1, 2)
    rear_ctr = np.array([[-0.515 * L, 0.0, 0.03 * H]], dtype=np.float64)
    front_ctr = np.array([[+0.535 * L, 0.0, 0.00 * H]], dtype=np.float64)
    rear_idx = v_flat.shape[0]
    front_idx = rear_idx + 1
    v_all = np.concatenate([v_flat, rear_ctr, front_ctr], axis=0)
    uv_all = np.concatenate([uv_flat, np.array([[0.0, 0.5], [1.4, 0.5]], dtype=np.float64)], axis=0)
    for j in range(n_ring):
        faces.append((rear_idx, j + 1, j))
        base_f = (n_st - 1) * stride
        faces.append((front_idx, base_f + j, base_f + j + 1))

    f_arr = np.asarray(faces, dtype=np.int32)
    return TriangleMeshAsset(
        name=name,
        vertices=v_all.astype(np.float32),
        faces=f_arr,
        normals=compute_vertex_normals(v_all, f_arr),
        uvs=uv_all.astype(np.float32),
    )


def make_sculpted_link_mesh(
    radius_a: float = 0.056,
    radius_b: float = 0.044,
    length: float = 0.22,
    *,
    radial_segs: int = 32,
    name: str = 'sculpted_link',
) -> TriangleMeshAsset:
    """Tapered chamfered CNC robotic arm housing aligned along +Z from ``0`` to ``length``."""
    ra = float(radius_a)
    rb = float(radius_b)
    L = float(length)
    ch = min(0.008, 0.14 * min(ra, rb), 0.12 * L)
    profile: list[tuple[float, float]] = [
        (0.0, 0.0),
        (ra - ch, 0.0),
        (ra - 0.3 * ch, 0.3 * ch),
        (ra, ch),
        (ra, 0.16 * L),
        (0.5 * (ra + rb) * 0.94, 0.50 * L),
        (rb, 0.84 * L),
        (rb, L - ch),
        (rb - 0.3 * ch, L - 0.3 * ch),
        (rb - ch, L),
        (0.0, L),
    ]
    return make_lathe_mesh(profile, radial_segs=radial_segs, uv_v_scale=1.2, name=name)
