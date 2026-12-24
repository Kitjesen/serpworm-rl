"""Clean HD 1280x720 Studio Video Renderer for SerpWorm Coupled Deformable Multi-Physics.

Renders full-bleed 1280x720 30 fps studio videos (ZERO HUD banners, ZERO text overlays)
of our 5-segment 40-spring-steel-ribbon SerpWorm robot using FlexGraph's native NVRTC GPU
PBR raytracer (`GpuPbrCamera`):

  * Exact CAD STLs (`front2_Link.STL`, `back2_Link.STL`, `w2-1_Link.STL`) instanced via
    local-space `GpuTriangleBVH` (`MeshVisualSpec.for_body`), brushed aluminum / anodized
    slate / matte rubber PBR materials, 20 wheel struts, 20 axle bearings, and dual
    metallic-purple 25 kg servos.
  * All 40 gleaming cold-rolled 65Mn spring-steel ribbons rendered as continuous 20 mm-wide
    curved metallic surfaces bolted to exact CAD screw-clamp endpoints (`x_610` + `transforms`),
    plus all 20 millimeter-exact braided tendon cords.
  * Video 1 (`serpworm_mpm_sand_crawl.mp4`): SerpWorm crawling across 25k-40k live 3D
    Drucker-Prager granular MPM sand particles (`ParticleCloudVisualSpec` 3D DDA) carving
    permanent sunken wheel ruts & belly wave trails under raking studio sunlight.
  * Video 2 (`serpworm_deformable_squeeze.mp4`): SerpWorm crawling through narrow live
    Neo-Hookean `SoftTet` elastomer foam squeeze walls and brushing aside a hanging
    `ClothShell` curtain, rendered with distinct multi-material UV PBR shading (gleaming
    cold-rolled steel, warm coral elastomer foam, architectural teal woven cloth).
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / 'src'))

from flexgraph.render.mesh_textures import (
    PbrTextureSet,
    TextureAtlas,
    TriangleMeshAsset,
    _height_to_normal,
    _periodic_value_noise,
    build_default_texture_atlas,
    compute_vertex_normals,
    make_beveled_box_mesh,
    make_outdoor_daylight_hdri,
    make_studio_softbox_hdri,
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
from serpworm.paths import ASSETS_DIR

MESH_DIR = ASSETS_DIR / 'cad' / 'meshes' / 'longworm2'
DEFAULT_ARTIFACT_DIR = Path(
    os.environ.get('SERPWORM_ARTIFACT_DIR', str(REPO_ROOT / 'runs' / 'artifacts'))
)


# ---------------------------------------------------------------------------
# Pure-NumPy Binary STL Loader -> Smooth UV-Mapped TriangleMeshAsset
# ---------------------------------------------------------------------------
def load_binary_stl(path: str | Path, *, weld_tol: float = 1e-5, name: str | None = None) -> TriangleMeshAsset:
    """Load a binary CAD STL file into a smooth-normal, welded ``TriangleMeshAsset``."""
    p = Path(path)
    raw = p.read_bytes()
    if len(raw) < 84:
        raise ValueError(f'Invalid binary STL file: {p}')
    n_tri = struct.unpack('<I', raw[80:84])[0]
    expected = 84 + 50 * n_tri
    if len(raw) != expected:
        raise ValueError(f'STL {p} size mismatch ({len(raw)} != {expected}); ASCII STL unsupported')

    tri_dtype = np.dtype([
        ('n', '<f4', (3,)),
        ('v', '<f4', (3, 3)),
        ('attr', '<u2'),
    ])
    arr = np.frombuffer(raw, dtype=tri_dtype, offset=84, count=n_tri)
    raw_v = arr['v'].reshape(-1, 3).astype(np.float64)

    # Weld coincident vertices cleanly so CAD fillets get silky smooth normals
    inv_tol = 1.0 / max(float(weld_tol), 1e-8)
    keys_c = np.ascontiguousarray(np.round(raw_v * inv_tol), dtype=np.int64)
    keys_v = keys_c.view(np.dtype((np.void, keys_c.dtype.itemsize * 3))).ravel()
    _, unique_idx, inv_idx = np.unique(keys_v, return_index=True, return_inverse=True)
    verts = raw_v[unique_idx].astype(np.float32)
    faces = inv_idx.reshape(n_tri, 3).astype(np.int32)

    # Drop degenerate zero-area triangles
    e1 = verts[faces[:, 1]] - verts[faces[:, 0]]
    e2 = verts[faces[:, 2]] - verts[faces[:, 0]]
    area2 = np.linalg.norm(np.cross(e1, e2), axis=-1)
    faces = np.ascontiguousarray(faces[area2 > 1e-12])

    normals = compute_vertex_normals(verts, faces)
    # Triplanar-friendly CAD UVs (scaled to meters -> crisp brushed-metal striations)
    uvs = np.stack([verts[:, 0] * 12.0 + verts[:, 2] * 6.0, verts[:, 1] * 12.0], axis=-1).astype(np.float32)
    return TriangleMeshAsset(
        name=name or p.stem,
        vertices=np.ascontiguousarray(verts, dtype=np.float32),
        faces=faces,
        normals=normals,
        uvs=np.ascontiguousarray(uvs, dtype=np.float32),
    )


def _quat_xyzw_to_mat_batch(q: np.ndarray) -> np.ndarray:
    """Convert ``(..., 4)`` xyzw quaternions to ``(..., 3, 3)`` rotation matrices."""
    q = np.asarray(q, dtype=np.float64)
    n = np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    q = q / n
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    out = np.empty(q.shape[:-1] + (3, 3), dtype=np.float64)
    out[..., 0, 0] = 1.0 - 2.0 * (yy + zz)
    out[..., 0, 1] = 2.0 * (xy - wz)
    out[..., 0, 2] = 2.0 * (xz + wy)
    out[..., 1, 0] = 2.0 * (xy + wz)
    out[..., 1, 1] = 1.0 - 2.0 * (xx + zz)
    out[..., 1, 2] = 2.0 * (yz - wx)
    out[..., 2, 0] = 2.0 * (xz - wy)
    out[..., 2, 1] = 2.0 * (yz + wx)
    out[..., 2, 2] = 1.0 - 2.0 * (xx + yy)
    return out


# ---------------------------------------------------------------------------
# 4-Band Multi-Material Texture for DeformableMeshSpec (Tendon | Steel | Foam | Cloth)
# ---------------------------------------------------------------------------
def make_serpworm_multimat_texture(size: int = 512) -> PbrTextureSet:
    """Build a 4-band PBR material texture for ``DeformableMeshSpec``:

    * Band 0 (``u in [0.00, 0.08]``): dark braided graphite Dyneema tendons
    * Band 1 (``u in [0.10, 0.38]``): gleaming cold-rolled 65Mn blue-silver spring steel
    * Band 2 (``u in [0.42, 0.68]``): warm coral-amber Neo-Hookean open-cell elastomer foam
    * Band 3 (``u in [0.72, 1.00]``): architectural slate-teal woven drape cloth
    """
    S = int(size)
    rng = np.random.default_rng(709)
    n_fine = _periodic_value_noise(S, period_x=64, period_y=64, rng=rng)
    n_med = _periodic_value_noise(S, period_x=24, period_y=24, rng=rng)
    n_streak = _periodic_value_noise(S, period_x=128, period_y=12, rng=rng)

    u = (np.arange(S, dtype=np.float32) + 0.5) / float(S)
    v = (np.arange(S, dtype=np.float32) + 0.5) / float(S)
    uu, vv = np.meshgrid(u, v, indexing='xy')

    albedo = np.zeros((S, S, 3), dtype=np.float32)
    rough = np.full((S, S), 0.5, dtype=np.float32)
    metal = np.zeros((S, S), dtype=np.float32)
    height = np.zeros((S, S), dtype=np.float32)

    # Band 0: Dark braided Dyneema tendons
    m0 = uu < 0.09
    braid = 0.5 + 0.5 * np.sin((uu * 90.0 + vv * 90.0) * math.pi)
    albedo[m0] = np.stack([0.07 + 0.03 * braid[m0], 0.08 + 0.03 * braid[m0], 0.10 + 0.04 * braid[m0]], axis=-1)
    rough[m0] = 0.55
    metal[m0] = 0.08
    height[m0] = 0.25 * braid[m0]

    # Band 1: Gleaming cold-rolled 65Mn blue-silver spring steel (high metallic, low roughness!)
    m1 = (uu >= 0.09) & (uu < 0.40)
    grain = 0.90 + 0.14 * n_streak[m1] + 0.04 * n_fine[m1]
    albedo[m1] = np.stack([
        np.clip(0.46 * grain, 0.0, 1.0),
        np.clip(0.58 * grain, 0.0, 1.0),
        np.clip(0.70 * grain, 0.0, 1.0),
    ], axis=-1)
    rough[m1] = np.clip(0.15 + 0.06 * n_streak[m1], 0.10, 0.28)
    metal[m1] = 0.90
    height[m1] = 0.18 * n_streak[m1]

    # Band 2: Warm coral-terracotta open-cell Neo-Hookean elastomer foam
    m2 = (uu >= 0.40) & (uu < 0.70)
    pore = 0.88 + 0.16 * n_fine[m2] + 0.08 * n_med[m2]
    albedo[m2] = np.stack([
        np.clip(0.86 * pore, 0.0, 1.0),
        np.clip(0.38 * pore, 0.0, 1.0),
        np.clip(0.20 * pore, 0.0, 1.0),
    ], axis=-1)
    rough[m2] = np.clip(0.76 + 0.12 * n_fine[m2], 0.65, 0.92)
    metal[m2] = 0.0
    height[m2] = 0.55 * n_fine[m2] + 0.25 * n_med[m2]

    # Band 3: Architectural slate-teal woven drape cloth
    m3 = uu >= 0.70
    warp = np.sin(uu[m3] * 140.0 * math.pi)
    weft = np.sin(vv[m3] * 140.0 * math.pi)
    weave = 0.5 + 0.5 * (warp * weft)
    tint = 0.86 + 0.18 * weave + 0.06 * n_med[m3]
    albedo[m3] = np.stack([
        np.clip(0.16 * tint, 0.0, 1.0),
        np.clip(0.50 * tint, 0.0, 1.0),
        np.clip(0.60 * tint, 0.0, 1.0),
    ], axis=-1)
    rough[m3] = np.clip(0.82 + 0.08 * (1.0 - weave), 0.70, 0.95)
    metal[m3] = 0.0
    height[m3] = 0.45 * weave

    normal = _height_to_normal(height, strength=0.8)
    return PbrTextureSet(
        name='serpworm_multimat',
        albedo=np.ascontiguousarray(albedo, dtype=np.float32),
        roughness=np.ascontiguousarray(rough, dtype=np.float32),
        normal=np.ascontiguousarray(normal, dtype=np.float32),
        metallic=np.ascontiguousarray(metal, dtype=np.float32),
    )


def make_serpworm_sand_multimat_texture(size: int = 1024) -> PbrTextureSet:
    """Build a 1024x1024 3-band PBR texture for the fine-sand SerpWorm video:

    * Band 0 (``u in [0.00, 0.09]``): dark braided graphite Dyneema tendons
    * Band 1 (``u in [0.09, 0.37]``): gleaming cold-rolled 65Mn blue-silver spring steel
    * Band 2 (``u in [0.37, 1.00]``): sub-millimeter quartz/silica dune sand (~0.55-0.95 mm/texel)
      with individual micro-grains, subtle mineral flecks, crisp micro-bump normal map, and
      matte mineral roughness with subtle quartz facet micro-glints.
    """
    S = int(size)
    rng = np.random.default_rng(1709)
    n_streak = _periodic_value_noise(S, period_x=128, period_y=12, rng=rng)
    n_med = _periodic_value_noise(S, period_x=32, period_y=32, rng=rng)
    n_fine = _periodic_value_noise(S, period_x=128, period_y=128, rng=rng)
    n_micro = _periodic_value_noise(S, period_x=256, period_y=256, rng=rng)

    u = (np.arange(S, dtype=np.float32) + 0.5) / float(S)
    v = (np.arange(S, dtype=np.float32) + 0.5) / float(S)
    uu, vv = np.meshgrid(u, v, indexing='xy')

    albedo = np.zeros((S, S, 3), dtype=np.float32)
    rough = np.full((S, S), 0.5, dtype=np.float32)
    metal = np.zeros((S, S), dtype=np.float32)
    height = np.zeros((S, S), dtype=np.float32)

    # Band 0: Dark braided Dyneema tendons
    m0 = uu < 0.09
    braid = 0.5 + 0.5 * np.sin((uu * 90.0 + vv * 90.0) * math.pi)
    albedo[m0] = np.stack([0.07 + 0.03 * braid[m0], 0.08 + 0.03 * braid[m0], 0.10 + 0.04 * braid[m0]], axis=-1)
    rough[m0] = 0.55
    metal[m0] = 0.08
    height[m0] = 0.05 * braid[m0]

    # Band 1: Gleaming cold-rolled 65Mn blue-silver spring steel (silky low normal perturbation)
    m1 = (uu >= 0.09) & (uu < 0.37)
    grain_st = 0.90 + 0.14 * n_streak[m1] + 0.04 * n_fine[m1]
    albedo[m1] = np.stack([
        np.clip(0.46 * grain_st, 0.0, 1.0),
        np.clip(0.58 * grain_st, 0.0, 1.0),
        np.clip(0.70 * grain_st, 0.0, 1.0),
    ], axis=-1)
    rough[m1] = np.clip(0.15 + 0.06 * n_streak[m1], 0.10, 0.28)
    metal[m1] = 0.90
    height[m1] = 0.03 * n_streak[m1]

    # Band 2: Sub-millimeter fine quartz/silica dune sand (zero seams along periodic v!)
    m2 = uu >= 0.37
    # Pixel-scale individual quartz & mineral grains + subtle soft aeolian micro-variation
    pix_grain = rng.normal(0.0, 1.0, size=(S, S)).astype(np.float32)
    speck_u = rng.random((S, S), dtype=np.float32)
    # 10% brighter cream-quartz grains, 6% warm amber ochre grains, 3.5% dark feldspar/biotite specks
    bright_q = (speck_u > 0.90).astype(np.float32)
    amber_q = ((speck_u > 0.84) & (speck_u <= 0.90)).astype(np.float32)
    dark_q = (speck_u < 0.035).astype(np.float32)
    glint_q = (speck_u > 0.972).astype(np.float32)

    tone = (
        0.93
        + 0.07 * (n_med - 0.5)
        + 0.08 * (n_fine - 0.5)
        + 0.10 * (n_micro - 0.5)
        + 0.055 * np.clip(pix_grain, -2.2, 2.2)
    )
    r_s = np.clip(0.875 * tone + 0.085 * bright_q + 0.045 * amber_q - 0.22 * dark_q, 0.22, 0.99)
    g_s = np.clip(0.730 * tone + 0.080 * bright_q - 0.010 * amber_q - 0.20 * dark_q, 0.18, 0.96)
    b_s = np.clip(0.495 * tone + 0.065 * bright_q - 0.060 * amber_q - 0.16 * dark_q, 0.10, 0.88)
    albedo[m2] = np.stack([r_s[m2], g_s[m2], b_s[m2]], axis=-1)
    # Matte mineral sand with tiny sparkling quartz micro-facets
    rough_s = np.clip(0.87 + 0.07 * (n_micro - 0.5) + 0.04 * np.clip(pix_grain, -1.5, 1.5), 0.78, 0.96)
    rough_s = np.where(glint_q > 0.5, 0.24, rough_s)
    rough[m2] = rough_s[m2]
    metal[m2] = 0.0
    # Strong sub-millimeter granular heightfield for crisp raking-sun micro-shadows
    h_sand = (
        0.38 * n_micro
        + 0.24 * n_fine
        + 0.12 * n_med
        + 0.26 * np.clip(0.5 + 0.30 * pix_grain, 0.0, 1.0)
        + 0.14 * bright_q
    )
    height[m2] = h_sand[m2]

    normal = _height_to_normal(height, strength=3.0)
    return PbrTextureSet(
        name='serpworm_sand_multimat',
        albedo=np.ascontiguousarray(albedo, dtype=np.float32),
        roughness=np.ascontiguousarray(rough, dtype=np.float32),
        normal=np.ascontiguousarray(normal, dtype=np.float32),
        metallic=np.ascontiguousarray(metal, dtype=np.float32),
    )


def build_serpworm_texture_atlas(size: int = 256, *, include_fine_sand: bool = False) -> TextureAtlas:
    """Build default atlas plus the multi-material deformable tile(s)."""
    base = build_default_texture_atlas(size=size)
    multimat = make_serpworm_multimat_texture(size=size)
    base.add(multimat)
    if include_fine_sand:
        base.add(make_serpworm_sand_multimat_texture(size=size))
    return base


def build_tiled_sand_mesh_topology(
    hx: np.ndarray,
    hy: np.ndarray,
    *,
    u_min: float = 0.40,
    u_max: float = 0.97,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a spatially-tiled continuous fine-sand surface mesh (2x4 quad tiles = 16 tris/chunk).

    Grouping every 2x4 quad patch into 16 contiguous triangles aligns 1-to-1 with
    ``GpuPbrCamera``'s 16-triangle chunk AABBs so ray-tracing a ~27k-triangle fine sand bed
    stays blazing fast while preserving razor-sharp sculpted tire ruts and lateral berms.
    """
    nx = int(hx.shape[0])
    ny = int(hy.shape[0])
    gx, gy = np.meshgrid(hx.astype(np.float32), hy.astype(np.float32), indexing='ij')
    base_xy = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=-1).astype(np.float32)

    # Map narrow Y (0.56 m) -> u in [0.40, 0.97] (~0.94 mm/texel @ 1024px)
    # Map long X (1.92 m) -> periodic v wrapping every 0.56 m (~0.55 mm/texel @ 1024px, zero seams!)
    y_span = max(float(hy[-1] - hy[0]), 1e-4)
    u_col = u_min + (u_max - u_min) * np.clip((gy - float(hy[0])) / y_span, 0.0, 1.0)
    v_col = (gx - float(hx[0])) / y_span
    top_uvs = np.stack([u_col.reshape(-1), v_col.reshape(-1)], axis=-1).astype(np.float32)

    # Spatially tiled triangle order: 2 (along X) x 4 (along Y) quads = 16 tris per GPU chunk
    faces_list: list[tuple[int, int, int]] = []
    for i0 in range(0, nx - 1, 2):
        i1 = min(i0 + 2, nx - 1)
        for j0 in range(0, ny - 1, 4):
            j1 = min(j0 + 4, ny - 1)
            for i in range(i0, i1):
                row0 = i * ny
                row1 = (i + 1) * ny
                for j in range(j0, j1):
                    v00 = row0 + j
                    v10 = row1 + j
                    v01 = row0 + j + 1
                    v11 = row1 + j + 1
                    faces_list.append((v00, v10, v11))
                    faces_list.append((v00, v11, v01))

    # Add perimeter vertical skirt ring down to sandbox floor so zero edge gaps ever appear
    top_n = nx * ny
    perim_ids: list[int] = []
    for j in range(ny):
        perim_ids.append(j)
    for i in range(1, nx):
        perim_ids.append(i * ny + (ny - 1))
    for j in range(ny - 2, -1, -1):
        perim_ids.append((nx - 1) * ny + j)
    for i in range(nx - 2, 0, -1):
        perim_ids.append(i * ny)
    perim_arr = np.asarray(perim_ids, dtype=np.int32)
    P = int(perim_arr.shape[0])
    skirt_uvs = top_uvs[perim_arr].copy()
    for k in range(P):
        k_next = (k + 1) % P
        t0 = int(perim_arr[k])
        t1 = int(perim_arr[k_next])
        b0 = top_n + k
        b1 = top_n + k_next
        faces_list.append((t0, b0, b1))
        faces_list.append((t0, b1, t1))

    uvs = np.ascontiguousarray(np.concatenate([top_uvs, skirt_uvs], axis=0), dtype=np.float32)
    faces = np.ascontiguousarray(np.asarray(faces_list, dtype=np.int32))
    return faces, uvs, base_xy, perim_arr


def _compute_sand_hf_from_particles_gpu(
    mpm_p_frame: np.ndarray,
    sb_lo: np.ndarray,
    sb_hi: np.ndarray,
    nx: int,
    ny: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fallback GPU heightfield reconstruction if loading a legacy `.npz` without `sand_hf`."""
    pts = torch.from_numpy(mpm_p_frame.astype(np.float32, copy=False)).to(device)
    x0, y0, z0 = float(sb_lo[0]), float(sb_lo[1]), float(sb_lo[2])
    x1, y1 = float(sb_hi[0]), float(sb_hi[1])
    dx = (x1 - x0) / float(nx)
    dy = (y1 - y0) / float(ny)
    ix = ((pts[:, 0] - x0) / dx).floor().long().clamp(0, nx - 1)
    iy = ((pts[:, 1] - y0) / dy).floor().long().clamp(0, ny - 1)
    lin = ix * ny + iy
    sentinel = z0 - 1.0
    hf = torch.full((nx * ny,), sentinel, device=device, dtype=torch.float32)
    hf.scatter_reduce_(0, lin, pts[:, 2], reduce='amax', include_self=True)
    hf2 = hf.view(1, 1, nx, ny)
    valid = (hf2 > sentinel + 0.5).float()
    vals = torch.where(valid > 0.5, hf2, torch.zeros_like(hf2))
    k3 = torch.tensor(
        [[0.0625, 0.125, 0.0625], [0.125, 0.25, 0.125], [0.0625, 0.125, 0.0625]],
        device=device, dtype=torch.float32,
    ).view(1, 1, 3, 3)
    for _ in range(4):
        if bool((valid > 0.5).all().item()):
            break
        num = torch.nn.functional.conv2d(torch.nn.functional.pad(vals, (1, 1, 1, 1), mode='replicate'), k3)
        den = torch.nn.functional.conv2d(torch.nn.functional.pad(valid, (1, 1, 1, 1), mode='replicate'), k3)
        fill = (valid < 0.5) & (den > 1e-6)
        vals = torch.where(fill, num / den.clamp_min(1e-6), vals)
        valid = torch.where(fill, torch.ones_like(valid), valid)
    vals = torch.where(valid > 0.5, vals, torch.full_like(vals, z0))
    smooth = torch.nn.functional.conv2d(torch.nn.functional.pad(vals, (1, 1, 1, 1), mode='replicate'), k3)
    out = (0.35 * vals + 0.65 * smooth).squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
    hx = np.linspace(x0 + 0.5 * dx, x1 - 0.5 * dx, nx, dtype=np.float32)
    hy = np.linspace(y0 + 0.5 * dy, y1 - 0.5 * dy, ny, dtype=np.float32)
    return out, hx, hy


# ---------------------------------------------------------------------------
# SerpWorm CAD Plates + Wheels + Servos + 40 Continuous Flexing Steel Ribbons
# ---------------------------------------------------------------------------
def build_serpworm_cad_visuals(
    mounts: np.ndarray,
    atlas: TextureAtlas,
) -> tuple[list[LinkVisualSpec], list[MeshVisualSpec]]:
    """Build exact 5-segment SerpWorm CAD plate STLs, rubber wheels, struts, bearings & servos."""
    alu_tid = atlas.texture_id('brushed_aluminum')
    rub_tid = atlas.texture_id('matte_rubber')

    front_mesh = load_binary_stl(MESH_DIR / 'front2_Link.STL', name='plate_front')
    back_mesh = load_binary_stl(MESH_DIR / 'back2_Link.STL', name='plate_back')
    wheel_mesh = load_binary_stl(MESH_DIR / 'w2-1_Link.STL', name='wheel_mesh')

    m_front = PbrMaterial((0.86, 0.90, 0.95), metallic=0.62, roughness=0.22).with_texture(
        alu_tid, uv_scale=(1.5, 1.5), normal_strength=0.55,
    )
    m_back = PbrMaterial((0.36, 0.40, 0.46), metallic=0.52, roughness=0.30).with_texture(
        alu_tid, uv_scale=(1.5, 1.5), normal_strength=0.50,
    )
    m_wheel = PbrMaterial((0.18, 0.19, 0.21), metallic=0.0, roughness=0.78).with_texture(
        rub_tid, uv_scale=(3.0, 3.0), normal_strength=0.85,
    )
    m_servo = PbrMaterial((0.46, 0.22, 0.68), metallic=0.45, roughness=0.26)
    m_strut = PbrMaterial((0.52, 0.56, 0.62), metallic=0.75, roughness=0.28)
    m_bearing = PbrMaterial((0.78, 0.80, 0.84), metallic=0.92, roughness=0.14)

    link_vis: list[LinkVisualSpec] = []
    mesh_vis: list[MeshVisualSpec] = []

    for p in range(10):
        seg = p + 1
        mesh_vis.append(
            MeshVisualSpec.for_body(
                p, front_mesh if (p % 2 == 0) else back_mesh,
                m_front if (p % 2 == 0) else m_back,
                seg_id=seg,
            )
        )
        # Dual metallic-purple 25 kg tendon servos (rear plates) or yaw servo (front plates)
        if p % 2 == 1:
            for sy in (+0.0285, -0.0285):
                link_vis.append(
                    LinkVisualSpec.box(p, (0.018, sy, 0.0), (0.017, 0.0102, 0.0088), m_servo, seg_id=seg)
                )
        else:
            link_vis.append(
                LinkVisualSpec.box(p, (0.004, 0.0, -0.003), (0.015, 0.0098, 0.0088), m_servo, seg_id=seg)
            )
        # 2 CAD rubber wheels + wheel drop struts + machined axle bearings per plate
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
    return link_vis, mesh_vis


def build_ribbons_and_tendons_topology(
    n_strips: int = 40,
    n_nodes_per_strip: int = 17,
    n_tendons: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Static triangle topology & UVs for 40 continuous curved steel ribbons + 20 braided tendons.

    * Each ribbon: ``17 x 2 = 34`` vertices, ``16 x 2 = 32`` triangles (Band 1 steel UVs).
    * Each tendon: 3-sided prism (``6`` vertices, ``6`` triangles, Band 0 graphite UVs).
    Total: ``1,480`` vertices, ``1,400`` triangles.
    """
    faces: list[tuple[int, int, int]] = []
    uvs: list[tuple[float, float]] = []

    # 1. 40 gleaming cold-rolled 65Mn spring-steel ribbons (Band 1: u in [0.14, 0.34])
    for sid in range(n_strips):
        v_base = len(uvs)
        for e in range(n_nodes_per_strip):
            v_frac = e / max(n_nodes_per_strip - 1, 1)
            uvs.append((0.14, 0.04 + 0.92 * v_frac))
            uvs.append((0.34, 0.04 + 0.92 * v_frac))
        for e in range(n_nodes_per_strip - 1):
            a0 = v_base + 2 * e
            a1 = a0 + 1
            b0 = a0 + 2
            b1 = a0 + 3
            faces.append((a0, b0, b1))
            faces.append((a0, b1, a1))

    # 2. 20 braided tendon cords (3-sided prism tubes, Band 0: u in [0.02, 0.06])
    for _ in range(n_tendons):
        v_base = len(uvs)
        for k in range(3):
            uvs.append((0.02 + 0.02 * k, 0.05))
        for k in range(3):
            uvs.append((0.02 + 0.02 * k, 0.95))
        for k in range(3):
            kn = (k + 1) % 3
            faces.append((v_base + k, v_base + kn, v_base + 3 + kn))
            faces.append((v_base + k, v_base + 3 + kn, v_base + 3 + k))

    return (
        np.ascontiguousarray(faces, dtype=np.int32),
        np.ascontiguousarray(uvs, dtype=np.float32),
    )


def compute_ribbons_and_tendons_verts(
    x_row: np.ndarray,        # (610, 7)
    strip_nodes: np.ndarray,  # (40, 17)
    transforms: np.ndarray,   # (40, 16, 2, 7)
    anchors: np.ndarray,      # (4, 3)
    guides: np.ndarray,       # (4, 3)
    half_width_m: float = 0.0102,
    tendon_radius_m: float = 0.0014,
) -> np.ndarray:
    """Compute exact 3D vertices ``[1480, 3]`` for all 40 flexing spring-steel ribbons & 20 tendons."""
    p_plates = x_row[:10, :3].astype(np.float64)
    R_plates = _quat_xyzw_to_mat_batch(x_row[:10, 3:7])

    n_strips, n_pts = strip_nodes.shape
    out = np.empty((n_strips * n_pts * 2 + 20 * 6, 3), dtype=np.float32)

    # 1. 40 continuous ribbons clamped to exact CAD plate holes
    v_off = 0
    for sid in range(n_strips):
        nodes = strip_nodes[sid]
        pts = x_row[nodes, :3].astype(np.float64).copy()
        p_front, p_back = int(nodes[0]), int(nodes[-1])
        pts[0] = p_plates[p_front] + R_plates[p_front] @ transforms[sid, 0, 0, :3]
        pts[-1] = p_plates[p_back] + R_plates[p_back] @ transforms[sid, -1, 1, :3]
        seg_center = 0.5 * (p_plates[p_front] + p_plates[p_back])

        # Tangents along the strip via central differences
        tang = np.empty_like(pts)
        tang[0] = pts[1] - pts[0]
        tang[-1] = pts[-1] - pts[-2]
        tang[1:-1] = pts[2:] - pts[:-2]
        t_len = np.maximum(np.linalg.norm(tang, axis=-1, keepdims=True), 1e-9)
        ex = tang / t_len

        rad = pts - seg_center[None, :]
        ez = rad - np.sum(rad * ex, axis=-1, keepdims=True) * ex
        ez_len = np.linalg.norm(ez, axis=-1, keepdims=True)
        ez = np.where(ez_len > 1e-6, ez / np.maximum(ez_len, 1e-9), np.array([[0.0, 0.0, 1.0]]))

        ey = np.cross(ez, ex)
        ey /= np.maximum(np.linalg.norm(ey, axis=-1, keepdims=True), 1e-9)
        # Keep consistent ribbon frame orientation along the entire arc (zero twist!)
        for e in range(1, n_pts):
            if float(np.dot(ey[e], ey[e - 1])) < 0.0:
                ey[e] = -ey[e]

        left = pts - half_width_m * ey
        right = pts + half_width_m * ey
        out[v_off : v_off + 2 * n_pts : 2] = left.astype(np.float32)
        out[v_off + 1 : v_off + 2 * n_pts : 2] = right.astype(np.float32)
        v_off += 2 * n_pts

    # 2. 20 exact braided tendon prism cords
    angles = (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0)
    for seg in range(5):
        pa, pb = 2 * seg, 2 * seg + 1
        for k in range(4):
            a = p_plates[pa] + R_plates[pa] @ anchors[k]
            b = p_plates[pb] + R_plates[pb] @ guides[k]
            d = b - a
            dl = float(np.linalg.norm(d))
            ex = d / max(dl, 1e-9) if dl > 1e-9 else np.array([1.0, 0.0, 0.0])
            up = np.array([0.0, 0.0, 1.0]) if abs(ex[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
            u1 = np.cross(up, ex)
            u1 /= max(float(np.linalg.norm(u1)), 1e-9)
            u2 = np.cross(ex, u1)
            for j, ang in enumerate(angles):
                off = tendon_radius_m * (math.cos(ang) * u1 + math.sin(ang) * u2)
                out[v_off + j] = (a + off).astype(np.float32)
                out[v_off + 3 + j] = (b + off).astype(np.float32)
            v_off += 6

    return out


# ---------------------------------------------------------------------------
# Video & Keyframe Strip Utilities (Zero HUD / Zero Black Bars)
# ---------------------------------------------------------------------------
def _find_ffmpeg() -> str:
    exe = shutil.which('ffmpeg')
    if exe is not None:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _open_ffmpeg_writer(out_mp4: Path, width: int, height: int, fps: int) -> subprocess.Popen:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        _find_ffmpeg(), '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo',
        '-s', f'{width}x{height}', '-pix_fmt', 'rgb24', '-r', str(fps),
        '-i', '-',
        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '17',
        '-preset', 'fast', '-movflags', '+faststart',
        str(out_mp4),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def _save_keyframe_strip(frames: list[np.ndarray], out_png: Path, cols: int = 3) -> Path:
    """Assemble 6 clean keyframes into a 2x3 inspection strip (zero text clutter)."""
    n = len(frames)
    rows = max(1, (n + cols - 1) // cols)
    h, w, _ = frames[0].shape
    tw, th = w // 2, h // 2  # 640x360 per tile -> 1920x720 crisp 2x3 strip
    gap = 4
    canvas = Image.new('RGB', (cols * tw + (cols - 1) * gap, rows * th + (rows - 1) * gap), (20, 24, 30))
    for i, fr in enumerate(frames):
        r, c = divmod(i, cols)
        tile = Image.fromarray(fr, mode='RGB').resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(tile, (c * (tw + gap), r * (th + gap)))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return out_png


def _extract_traj_fields(data: Any) -> dict[str, np.ndarray]:
    """Normalize Track 1 ``.npz`` key names cleanly."""
    x_610 = np.asarray(data['x_610'] if 'x_610' in data else data['x'], dtype=np.float32)
    if x_610.ndim == 4:
        x_610 = x_610[:, 0]
    strip_nodes = np.asarray(data['strip_nodes'], dtype=np.int64)
    transforms = np.asarray(data['transforms'], dtype=np.float64)
    anchors = np.asarray(data['anchors'], dtype=np.float64)
    guides = np.asarray(data['guides'], dtype=np.float64)
    mounts = np.asarray(data['wheel_mounts'] if 'wheel_mounts' in data else data['mounts'], dtype=np.float64)
    fps = int(np.asarray(data['fps']).item()) if 'fps' in data else 30
    out: dict[str, Any] = {
        'x_610': x_610,
        'strip_nodes': strip_nodes,
        'transforms': transforms,
        'anchors': anchors,
        'guides': guides,
        'mounts': mounts,
        'fps': fps,
    }
    for k in ('mpm_particles', 'sand_hf', 'sand_hf_x', 'sand_hf_y',
              'soft_verts', 'soft_faces', 'cloth_verts', 'cloth_faces',
              'sand_bounds', 'wall_centers', 'wall_half_extents'):
        if k in data:
            out[k] = np.asarray(data[k])
    return out


# ---------------------------------------------------------------------------
# Video 1: SerpWorm Crawling Across Dense 3D Drucker-Prager MPM Sand Bed
# ---------------------------------------------------------------------------
def render_serpworm_mpm_sand_video(
    traj_npz: Path,
    out_mp4: Path,
    keyframes_png: Path,
    *,
    width: int = 1280,
    height: int = 720,
    supersample: int = 2,
    device: str = 'cuda',
) -> dict[str, Any]:
    """Render clean full-bleed 1280x720 30 fps HD video of SerpWorm on fine sculpted MPM sand.

    Combines a high-resolution MPM-sculpted continuous silica sand surface mesh (1024x1024
    sub-millimeter quartz micro-grain albedo + crisp micro-bump normal + sparkle roughness)
    with ultra-fine loose displaced MPM sand micro-grains (r = 1.9 mm) tumbling along the
    carved wheel ruts and lateral berms — ZERO big spherical beads, ZERO HUD clutter.
    """
    dev = torch.device(device)
    d = _extract_traj_fields(np.load(traj_npz))
    x_610 = d['x_610']                 # (T, 610, 7)
    mpm_p = d['mpm_particles']         # (T, Np, 3)
    T = int(x_610.shape[0])
    Np = int(mpm_p.shape[1])
    fps = int(d['fps'])

    # 1024x1024 atlas gives sub-millimeter (~0.55-0.94 mm/texel) real silica sand grain detail!
    atlas = build_serpworm_texture_atlas(size=1024, include_fine_sand=True)
    sand_mm_tid = atlas.texture_id('serpworm_sand_multimat')
    oak_tid = atlas.texture_id('oak_wood')
    hdri = make_outdoor_daylight_hdri(
        width=256, height=128, sun_azimuth_deg=24.0, sun_elevation_deg=34.0, intensity=1.18,
    )

    link_vis, mesh_vis = build_serpworm_cad_visuals(d['mounts'], atlas)
    rib_faces, rib_uvs = build_ribbons_and_tendons_topology()
    V_rib = int(rib_uvs.shape[0])

    # Tight sand bed bounds from true initial sand_bounds
    if 'sand_bounds' in d and d['sand_bounds'].shape == (2, 3):
        sb_lo = d['sand_bounds'][0].astype(np.float64)
        sb_hi = d['sand_bounds'][1].astype(np.float64)
    else:
        sb_lo = np.quantile(mpm_p[0], 0.005, axis=0)
        sb_hi = np.quantile(mpm_p[0], 0.995, axis=0)

    # Load or reconstruct per-frame continuous MPM sculpted sand heightfield (T, nx, ny)
    if 'sand_hf' in d and 'sand_hf_x' in d and 'sand_hf_y' in d:
        sand_hf = d['sand_hf'].astype(np.float32)
        shx = d['sand_hf_x'].astype(np.float32)
        shy = d['sand_hf_y'].astype(np.float32)
    else:
        hf_list = []
        shx, shy = None, None
        for fi in range(T):
            hfi, shx, shy = _compute_sand_hf_from_particles_gpu(mpm_p[fi], sb_lo, sb_hi, 160, 64, dev)
            hf_list.append(hfi)
        sand_hf = np.stack(hf_list, axis=0)
        assert shx is not None and shy is not None

    # Enforce natural dry-sand angle-of-repose smoothness (eliminating tiny 1-cell spikes while keeping crisp ruts)
    from scipy.ndimage import gaussian_filter
    sand_hf_clean = np.empty_like(sand_hf)
    for fi in range(T):
        # Clamp isolated single-cell upward spikes to +22 mm above nominal rest before gentle repose smoothing
        h_raw = np.minimum(sand_hf[fi], float(np.quantile(sand_hf[0], 0.95)) + 0.022)
        h_sm = gaussian_filter(h_raw, sigma=(1.05, 0.95), mode='nearest')
        sand_hf_clean[fi] = (0.20 * h_raw + 0.80 * h_sm).astype(np.float32)
    sand_hf = sand_hf_clean

    floor_z = float(sb_lo[2]) - 0.005
    # Pad outer heightfield border smoothly to exact sandbox walls so zero edge gap shows
    shx_pad = shx.copy()
    shy_pad = shy.copy()
    shx_pad[0] = float(sb_lo[0]) - 0.006
    shx_pad[-1] = float(sb_hi[0]) + 0.006
    shy_pad[0] = float(sb_lo[1]) - 0.006
    shy_pad[-1] = float(sb_hi[1]) + 0.006

    sand_faces, sand_uvs, sand_xy, perim_arr = build_tiled_sand_mesh_topology(shx_pad, shy_pad)
    V_sand_top = int(sand_xy.shape[0])
    V_sand_skirt = int(perim_arr.shape[0])
    V_sand = V_sand_top + V_sand_skirt

    # Subtle natural wind-ripple relief (0.40 mm) on undisturbed sand, fading cleanly to 0 in carved ruts
    gx_m, gy_m = np.meshgrid(shx_pad, shy_pad, indexing='ij')
    wind_ripple = (
        0.00032 * np.sin(gx_m * 42.0 + 0.55 * np.sin(gy_m * 14.0))
        + 0.00018 * np.sin(gx_m * 85.0 - gy_m * 19.0)
    ).astype(np.float32)
    hf0 = sand_hf[0].copy()

    # Combine [ribbons+tendons | fine sculpted sand mesh] in ONE multi-material DeformableMeshSpec
    comb_faces = np.ascontiguousarray(np.concatenate([rib_faces, sand_faces + V_rib], axis=0), dtype=np.int32)
    comb_uvs = np.ascontiguousarray(np.concatenate([rib_uvs, sand_uvs], axis=0), dtype=np.float32)
    V_tot = V_rib + V_sand

    comb_mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.0, roughness=0.85).with_texture(
        sand_mm_tid, uv_scale=(1.0, 1.0), normal_strength=0.95,
    )
    deform_spec = DeformableMeshSpec(
        faces=comb_faces,
        num_vertices=V_tot,
        material=comb_mat,
        uvs=comb_uvs,
        seg_id=2000,
        two_sided=True,
    )

    # Ultra-fine loose displaced micro-sand grains (r = 1.05 mm = 2.1 mm fine specks — 6.9x finer!)
    # rendered strictly along disturbed wheel ruts & rolling tire berms (zero pebble scatter on flat sand!)
    grain_r = 0.00105
    max_loose = 28000
    g_min = (float(sb_lo[0]) - 0.04, float(sb_lo[1]) - 0.04, floor_z - 0.005)
    g_max = (float(sb_hi[0]) + 0.04, float(sb_hi[1]) + 0.04, float(sb_hi[2]) + 0.045)
    span_x = g_max[0] - g_min[0]
    span_y = g_max[1] - g_min[1]
    gx = max(32, min(140, int(round(span_x / 0.014))))
    gy = max(20, min(52, int(round(span_y / 0.014))))
    gz = 10

    # Precompute deterministic per-particle micro-jitter so displaced grains stay temporally coherent!
    rng_g = np.random.default_rng(2026)
    jitter_a = rng_g.normal(0.0, 0.0022, size=(Np, 3)).astype(np.float32)
    jitter_a[:, 2] = np.abs(jitter_a[:, 2]) * 0.25 + 0.0003
    jitter_b = rng_g.normal(0.0, 0.0026, size=(Np, 3)).astype(np.float32)
    jitter_b[:, 2] = np.abs(jitter_b[:, 2]) * 0.25 + 0.0002
    p_init = mpm_p[0].astype(np.float32)
    z_rest_top = float(np.quantile(hf0, 0.90))
    ambient_ids = np.empty((0,), dtype=np.int64)

    # Low sleek oak timber sandbox curb rising cleanly from floor_z to +7 mm above nominal sand
    bx_mid = 0.5 * (float(sb_lo[0]) + float(sb_hi[0]))
    by_mid = 0.5 * (float(sb_lo[1]) + float(sb_hi[1]))
    bx_half = 0.5 * (float(sb_hi[0]) - float(sb_lo[0])) + 0.014
    by_half = 0.5 * (float(sb_hi[1]) - float(sb_lo[1])) + 0.014
    curb_top = max(float(sb_hi[2]), z_rest_top) + 0.007
    curb_half_h = max(0.014, 0.5 * (curb_top - floor_z))
    curb_cz = floor_z + curb_half_h
    m_curb = PbrMaterial((0.88, 0.84, 0.78), metallic=0.0, roughness=0.58).with_texture(
        oak_tid, uv_scale=(2.0, 2.0), normal_strength=0.85,
    )
    rail_long = make_beveled_box_mesh((bx_half + 0.028, 0.016, curb_half_h), bevel=0.004, segments=2, uv_scale=2.0)
    rail_end = make_beveled_box_mesh((0.016, by_half + 0.012, curb_half_h), bevel=0.004, segments=2, uv_scale=2.0)
    static_meshes = [
        MeshVisualSpec.static(rail_long, m_curb, world_pos=(bx_mid, by_mid + by_half + 0.015, curb_cz), seg_id=101),
        MeshVisualSpec.static(rail_long, m_curb, world_pos=(bx_mid, by_mid - by_half - 0.015, curb_cz), seg_id=101),
        MeshVisualSpec.static(rail_end, m_curb, world_pos=(bx_mid + bx_half + 0.015, by_mid, curb_cz), seg_id=102),
        MeshVisualSpec.static(rail_end, m_curb, world_pos=(bx_mid - bx_half - 0.015, by_mid, curb_cz), seg_id=102),
    ]

    sand_spec = ParticleCloudVisualSpec(
        max_particles=max_loose,
        radius=grain_r,
        material=PbrMaterial((0.86, 0.70, 0.45), metallic=0.0, roughness=0.90),
        grid_min=g_min,
        grid_max=g_max,
        grid_dims=(gx, gy, gz),
        max_per_cell=32,
        color_jitter=0.16,
        seg_id=3000,
    )
    cfg = PbrCameraCfg(
        width=width, height=height, fov_y_deg=37.0, supersample=supersample,
        shadow_samples=4, ao_samples=4, sun_azimuth_deg=118.0, sun_elevation_deg=26.0,
        sun_intensity=3.25, fill_intensity=0.28, ambient_scale=0.58, exposure=0.98, fog_density=0.002,
    )
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=floor_z, mat_id=0)])
    cam = create_pbr_camera(
        cfg, link_vis, backend='auto', mesh_visuals=mesh_vis + static_meshes,
        deformable_mesh=deform_spec, particle_visual=sand_spec,
        texture_atlas=atlas, hdri=hdri, world=world, batch=1, device=dev,
    )

    # Inviting 3/4 behind-side angle showcasing gleaming 40 steel ribbons + crisp sculpted fine-sand ruts
    p0_mean = x_610[0, :10, :3].mean(axis=0)
    pT_mean = x_610[-1, :10, :3].mean(axis=0)
    travel_dx = float(pT_mean[0] - p0_mean[0])
    cam_dx = -0.50 if travel_dx >= 0.0 else +0.50
    cam_dy = -0.76
    cam_dz = 0.48

    key_indices = set(np.linspace(0, max(T - 1, 0), 6, dtype=int).tolist())
    keyframes: list[np.ndarray] = []

    proc = _open_ffmpeg_writer(out_mp4, width, height, fps)
    body_x_t = torch.zeros((1, 10, 7), device=dev, dtype=torch.float32)
    deform_t = torch.zeros((1, V_tot, 3), device=dev, dtype=torch.float32)
    part_t = torch.zeros((1, max_loose, 3), device=dev, dtype=torch.float32)

    sand_verts_np = np.empty((V_sand, 3), dtype=np.float32)
    sand_verts_np[:V_sand_top, :2] = sand_xy
    sand_verts_np[V_sand_top:, :2] = sand_xy[perim_arr]
    sand_verts_np[V_sand_top:, 2] = float(floor_z)

    loose_buf = np.empty((max_loose, 3), dtype=np.float32)
    offscreen_pt = np.array([0.0, 0.0, float(floor_z) - 2.0], dtype=np.float32)

    look_smooth = p0_mean.astype(np.float64).copy()
    look_smooth[2] = max(0.08, float(look_smooth[2]) - 0.02)

    t_start = time.perf_counter()
    for fi in range(T):
        xr = x_610[fi]
        body_x_t[0].copy_(torch.from_numpy(xr[:10]))
        rv = compute_ribbons_and_tendons_verts(
            xr, d['strip_nodes'], d['transforms'], d['anchors'], d['guides'],
        )
        # Update continuous fine-sand surface mesh vertices from live MPM heightfield
        hfi = sand_hf[fi]
        disturb = np.clip(np.abs(hfi - hf0) / 0.0025, 0.0, 1.0)
        z_surf = hfi + (1.0 - disturb) * wind_ripple
        sand_verts_np[:V_sand_top, 2] = z_surf.reshape(-1)
        deform_t[0, :V_rib].copy_(torch.from_numpy(rv))
        deform_t[0, V_rib:].copy_(torch.from_numpy(sand_verts_np))

        # Select fine loose displaced MPM grains along carved rut edges & wheel berms + sparse ambient grains
        pf = mpm_p[fi].astype(np.float32, copy=False)
        disp_sq = ((pf - p_init) ** 2).sum(axis=1)
        # Displaced surface/berm grains (tightly grounded along carved ruts & wheel rims)
        is_disturbed = (disp_sq > (0.0075 ** 2)) & (pf[:, 2] >= z_rest_top - 0.010) & (pf[:, 2] <= z_rest_top + 0.022)
        dist_ids = np.flatnonzero(is_disturbed)
        loose_buf[:] = offscreen_pt
        cursor = 0
        if ambient_ids.size > 0:
            ap = pf[ambient_ids] + jitter_a[ambient_ids] * 0.45
            ap[:, 2] = np.minimum(ap[:, 2], z_rest_top + 0.0018)
            n_a = min(int(ap.shape[0]), max_loose)
            loose_buf[:n_a] = ap[:n_a]
            cursor = n_a
        if dist_ids.size > 0 and cursor < max_loose:
            rem = max_loose - cursor
            # Split each disturbed MPM particle into 2 fine coherent micro-grains (~1.9 mm radius)
            cap_src = min(int(dist_ids.size), rem // 2)
            if cap_src > 0:
                if dist_ids.size > cap_src:
                    stride = max(1, int(dist_ids.size // cap_src))
                    sel = dist_ids[::stride][:cap_src]
                else:
                    sel = dist_ids
                n_s = int(sel.size)
                loose_buf[cursor : cursor + n_s] = pf[sel] + jitter_a[sel]
                cursor += n_s
                loose_buf[cursor : cursor + n_s] = pf[sel] + jitter_b[sel]
                cursor += n_s
        part_t[0].copy_(torch.from_numpy(loose_buf))

        com = xr[:10, :3].mean(axis=0).astype(np.float64)
        wake_bias = -0.06 if travel_dx >= 0.0 else +0.06
        tgt = np.array([com[0] + wake_bias, com[1], max(0.085, com[2] - 0.015)], dtype=np.float64)
        look_smooth = 0.86 * look_smooth + 0.14 * tgt if fi > 0 else tgt
        eye = (float(look_smooth[0] + cam_dx), float(look_smooth[1] + cam_dy), float(look_smooth[2] + cam_dz))
        cp = look_at_pose(eye, tuple(float(c) for c in look_smooth), device=dev).reshape(1, 7)

        res = cam.render(body_x_t, cp, deform_verts=deform_t, particle_pos=part_t)
        rgb_u8 = cam.rgb_uint8()[0].cpu().numpy()
        assert proc.stdin is not None
        proc.stdin.write(rgb_u8.tobytes())
        if fi in key_indices:
            keyframes.append(rgb_u8.copy())

    assert proc.stdin is not None
    proc.stdin.close()
    err = proc.stderr.read().decode('utf-8', errors='replace') if proc.stderr else ''
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f'ffmpeg failed ({rc}): {err[-400:]}')
    _save_keyframe_strip(keyframes, keyframes_png, cols=3)
    elapsed = time.perf_counter() - t_start
    return {
        'mp4': str(out_mp4),
        'keyframes': str(keyframes_png),
        'frames': T,
        'fps': fps,
        'particles': Np,
        'sand_mesh_tris': int(sand_faces.shape[0]),
        'loose_grain_r_mm': round(grain_r * 1000.0, 2),
        'size_kb': round(out_mp4.stat().st_size / 1024.0, 1),
        'render_sec': round(elapsed, 2),
    }


# ---------------------------------------------------------------------------
# Video 2: SerpWorm Crawling Through SoftTet Foam Squeeze Corridor + Cloth Curtain
# ---------------------------------------------------------------------------
def render_serpworm_soft_squeeze_video(
    traj_npz: Path,
    out_mp4: Path,
    keyframes_png: Path,
    *,
    width: int = 1280,
    height: int = 720,
    supersample: int = 2,
    device: str = 'cuda',
) -> dict[str, Any]:
    """Render clean full-bleed 1280x720 30 fps HD video of SerpWorm in SoftTet squeeze + Cloth."""
    dev = torch.device(device)
    d = _extract_traj_fields(np.load(traj_npz))
    x_610 = d['x_610']                         # (T, 610, 7)
    soft_v = d['soft_verts'].astype(np.float32)  # (T, Vs, 3)
    soft_f = d['soft_faces'].astype(np.int32)    # (Fs, 3)
    has_cloth = ('cloth_verts' in d and 'cloth_faces' in d and d['cloth_verts'].size > 0)
    cloth_v = d['cloth_verts'].astype(np.float32) if has_cloth else None
    cloth_f = d['cloth_faces'].astype(np.int32) if has_cloth else None
    T = int(x_610.shape[0])
    fps = int(d['fps'])

    atlas = build_serpworm_texture_atlas(size=256)
    mm_tid = atlas.texture_id('serpworm_multimat')
    alu_tid = atlas.texture_id('brushed_aluminum')
    hdri = make_studio_softbox_hdri(width=256, height=128, intensity=1.22)

    link_vis, mesh_vis = build_serpworm_cad_visuals(d['mounts'], atlas)

    # Combine [ribbons+tendons | SoftTet walls | optional Cloth curtain] into ONE multi-material DeformableMeshSpec!
    rib_faces, rib_uvs = build_ribbons_and_tendons_topology()
    V_rib = int(rib_uvs.shape[0])
    V_soft = int(soft_v.shape[1])

    # Assign Band 2 UVs (warm coral-amber elastomer foam: u in [0.44, 0.66]) to SoftTet vertices
    s0 = soft_v[0]
    s_span_x = max(float(s0[:, 0].max() - s0[:, 0].min()), 1e-4)
    s_span_z = max(float(s0[:, 2].max() - s0[:, 2].min()), 1e-4)
    su = 0.44 + 0.22 * np.clip((s0[:, 0] - s0[:, 0].min()) / s_span_x, 0.0, 1.0)
    sv = 0.05 + 0.90 * np.clip((s0[:, 2] - s0[:, 2].min()) / s_span_z, 0.0, 1.0)
    soft_uvs = np.stack([su, sv], axis=-1).astype(np.float32)

    faces_parts = [rib_faces, soft_f + V_rib]
    uv_parts = [rib_uvs, soft_uvs]
    V_tot = V_rib + V_soft

    if has_cloth and cloth_v is not None and cloth_f is not None:
        c0 = cloth_v[0]
        c_span_y = max(float(c0[:, 1].max() - c0[:, 1].min()), 1e-4)
        c_span_z = max(float(c0[:, 2].max() - c0[:, 2].min()), 1e-4)
        cu = 0.74 + 0.22 * np.clip((c0[:, 1] - c0[:, 1].min()) / c_span_y, 0.0, 1.0)
        cv = 0.05 + 0.90 * np.clip((c0[:, 2] - c0[:, 2].min()) / c_span_z, 0.0, 1.0)
        cloth_uvs = np.stack([cu, cv], axis=-1).astype(np.float32)
        faces_parts.append(cloth_f + V_tot)
        uv_parts.append(cloth_uvs)
        V_tot += int(cloth_v.shape[1])

    comb_faces = np.ascontiguousarray(np.concatenate(faces_parts, axis=0), dtype=np.int32)
    comb_uvs = np.ascontiguousarray(np.concatenate(uv_parts, axis=0), dtype=np.float32)

    comb_mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.0, roughness=0.5).with_texture(
        mm_tid, uv_scale=(1.0, 1.0), normal_strength=0.65,
    )
    deform_spec = DeformableMeshSpec(
        faces=comb_faces,
        num_vertices=V_tot,
        material=comb_mat,
        uvs=comb_uvs,
        seg_id=2000,
        two_sided=True,
    )

    # Subtle architectural dark-aluminum base backing plates behind the outer edges of the foam walls + cloth gantry
    static_meshes: list[MeshVisualSpec] = []
    m_rail = PbrMaterial((0.28, 0.30, 0.34), metallic=0.72, roughness=0.30).with_texture(
        alu_tid, uv_scale=(2.0, 2.0), normal_strength=0.45,
    )
    s_xmin, s_xmax = float(s0[:, 0].min()), float(s0[:, 0].max())
    s_ymin, s_ymax = float(s0[:, 1].min()), float(s0[:, 1].max())
    s_zmax = float(s0[:, 2].max())
    wx_mid = 0.5 * (s_xmin + s_xmax)
    wx_half = 0.5 * (s_xmax - s_xmin) + 0.015
    rail_mesh = make_beveled_box_mesh((wx_half, 0.014, 0.018), bevel=0.003, segments=2, uv_scale=2.0)
    # Place low sleek mounting curbs strictly along outer wall footprints (never occluding robot or deformation!)
    static_meshes.append(MeshVisualSpec.static(rail_mesh, m_rail, world_pos=(wx_mid, s_ymax + 0.014, 0.018), seg_id=101))
    static_meshes.append(MeshVisualSpec.static(rail_mesh, m_rail, world_pos=(wx_mid, s_ymin - 0.014, 0.018), seg_id=101))
    if has_cloth and cloth_v is not None:
        cx_bar = float(cloth_v[0, :, 0].mean())
        cy_lo, cy_hi = float(cloth_v[0, :, 1].min()), float(cloth_v[0, :, 1].max())
        cz_top = float(cloth_v[0, :, 2].max()) + 0.010
        bar_half_y = 0.5 * (cy_hi - cy_lo) + 0.035
        crossbar = make_beveled_box_mesh((0.012, bar_half_y, 0.012), bevel=0.003, segments=2, uv_scale=2.0)
        post = make_beveled_box_mesh((0.012, 0.012, 0.5 * cz_top), bevel=0.003, segments=2, uv_scale=2.0)
        static_meshes.append(MeshVisualSpec.static(crossbar, m_rail, world_pos=(cx_bar, 0.5 * (cy_lo + cy_hi), cz_top), seg_id=103))
        static_meshes.append(MeshVisualSpec.static(post, m_rail, world_pos=(cx_bar, cy_hi + 0.030, 0.5 * cz_top), seg_id=103))
        static_meshes.append(MeshVisualSpec.static(post, m_rail, world_pos=(cx_bar, cy_lo - 0.030, 0.5 * cz_top), seg_id=103))

    cfg = PbrCameraCfg(
        width=width, height=height, fov_y_deg=38.0, supersample=supersample,
        shadow_samples=4, ao_samples=4, sun_azimuth_deg=34.0, sun_elevation_deg=52.0,
        sun_intensity=2.9, fill_intensity=0.28, ambient_scale=0.62, exposure=0.98, fog_density=0.002,
    )
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0, mat_id=0)])
    cam = create_pbr_camera(
        cfg, link_vis, backend='auto', mesh_visuals=mesh_vis + static_meshes,
        deformable_mesh=deform_spec, texture_atlas=atlas, hdri=hdri,
        world=world, batch=1, device=dev,
    )

    # Elevated 3/4 front-oblique camera looking cleanly down into the squeeze channel (~43 deg elevation)
    # so BOTH deforming coral walls, ALL 40 flexing spring-steel ribbons, and the teal cloth curtain stay framed!
    p0_mean = x_610[0, :10, :3].mean(axis=0)
    pT_mean = x_610[-1, :10, :3].mean(axis=0)
    travel_dx = float(pT_mean[0] - p0_mean[0])
    cam_dx = +0.56 if travel_dx >= 0.0 else -0.56
    cam_dy = -0.92
    cam_dz = max(0.80, s_zmax + 0.56)

    key_indices = set(np.linspace(0, max(T - 1, 0), 6, dtype=int).tolist())
    keyframes: list[np.ndarray] = []

    proc = _open_ffmpeg_writer(out_mp4, width, height, fps)
    body_x_t = torch.zeros((1, 10, 7), device=dev, dtype=torch.float32)
    deform_t = torch.zeros((1, V_tot, 3), device=dev, dtype=torch.float32)
    v_buf = np.empty((V_tot, 3), dtype=np.float32)

    look_smooth = np.array([0.55 * float(p0_mean[0]) + 0.45 * wx_mid, float(p0_mean[1]), 0.11], dtype=np.float64)

    t_start = time.perf_counter()
    for fi in range(T):
        xr = x_610[fi]
        body_x_t[0].copy_(torch.from_numpy(xr[:10]))
        v_buf[:V_rib] = compute_ribbons_and_tendons_verts(
            xr, d['strip_nodes'], d['transforms'], d['anchors'], d['guides'],
        )
        v_buf[V_rib : V_rib + V_soft] = soft_v[fi]
        if has_cloth and cloth_v is not None:
            v_buf[V_rib + V_soft :] = cloth_v[fi]
        deform_t[0].copy_(torch.from_numpy(v_buf))

        com = xr[:10, :3].mean(axis=0).astype(np.float64)
        # Keep both the full squeeze corridor + cloth curtain AND the entire gleaming robot comfortably in frame
        tgt = np.array([0.55 * com[0] + 0.45 * wx_mid, com[1], 0.11], dtype=np.float64)
        look_smooth = 0.88 * look_smooth + 0.12 * tgt if fi > 0 else tgt
        eye = (float(look_smooth[0] + cam_dx), float(look_smooth[1] + cam_dy), float(look_smooth[2] + cam_dz))
        cp = look_at_pose(eye, tuple(float(c) for c in look_smooth), device=dev).reshape(1, 7)

        res = cam.render(body_x_t, cp, deform_verts=deform_t)
        rgb_u8 = cam.rgb_uint8()[0].cpu().numpy()
        assert proc.stdin is not None
        proc.stdin.write(rgb_u8.tobytes())
        if fi in key_indices:
            keyframes.append(rgb_u8.copy())

    assert proc.stdin is not None
    proc.stdin.close()
    err = proc.stderr.read().decode('utf-8', errors='replace') if proc.stderr else ''
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f'ffmpeg failed ({rc}): {err[-400:]}')
    _save_keyframe_strip(keyframes, keyframes_png, cols=3)
    elapsed = time.perf_counter() - t_start
    return {
        'mp4': str(out_mp4),
        'keyframes': str(keyframes_png),
        'frames': T,
        'fps': fps,
        'soft_verts': V_soft,
        'has_cloth': has_cloth,
        'size_kb': round(out_mp4.stat().st_size / 1024.0, 1),
        'render_sec': round(elapsed, 2),
    }


def _run_cad_self_test(out_png: Path) -> None:
    """Render a 1-frame 1280x720 studio hero check of live SerpWorm CAD STLs + 40 ribbons."""
    from serpworm.physics.gpu_core import GPUCore

    dev = torch.device('cuda')
    core = GPUCore(count=5, batch=1, device=dev)
    x0 = core.x[0].detach().cpu().numpy().astype(np.float32)
    mounts = core.mounts.detach().cpu().numpy()
    sn = core.nodes.detach().cpu().numpy()
    transforms = core.transforms.detach().cpu().numpy()
    anchors = core.anchors.detach().cpu().numpy()
    guides = core.guides.detach().cpu().numpy()

    atlas = build_serpworm_texture_atlas(size=256)
    mm_tid = atlas.texture_id('serpworm_multimat')
    hdri = make_studio_softbox_hdri(width=256, height=128, intensity=1.20)
    link_vis, mesh_vis = build_serpworm_cad_visuals(mounts, atlas)
    rib_faces, rib_uvs = build_ribbons_and_tendons_topology()
    rib_mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.88, roughness=0.16).with_texture(mm_tid)
    deform_spec = DeformableMeshSpec(
        faces=rib_faces, num_vertices=int(rib_uvs.shape[0]),
        material=rib_mat, uvs=rib_uvs, seg_id=2000, two_sided=True,
    )
    cfg = PbrCameraCfg(
        width=1280, height=720, fov_y_deg=38.0, supersample=2,
        shadow_samples=4, ao_samples=4, sun_azimuth_deg=35.0, sun_elevation_deg=48.0,
        sun_intensity=3.0, fill_intensity=0.26, ambient_scale=0.60, exposure=0.98, fog_density=0.002,
    )
    cam = create_pbr_camera(
        cfg, link_vis, backend='auto', mesh_visuals=mesh_vis, deformable_mesh=deform_spec,
        texture_atlas=atlas, hdri=hdri,
        world=ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0, mat_id=0)]),
        batch=1, device=dev,
    )
    try:
        rv = compute_ribbons_and_tendons_verts(x0, sn, transforms, anchors, guides)
        bx = torch.from_numpy(x0[:10]).to(dev).unsqueeze(0)
        dv = torch.from_numpy(rv).to(dev).unsqueeze(0)
        com = x0[:10, :3].mean(axis=0)
        cp = look_at_pose(
            (float(com[0] + 0.55), float(com[1] - 0.85), 0.48),
            (float(com[0]), float(com[1]), 0.11),
            device=dev,
        ).reshape(1, 7)
        t0 = time.perf_counter()
        res = cam.render(bx, cp, deform_verts=dv)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        rgb_u8 = cam.rgb_uint8()[0].cpu().numpy()
        out_png.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb_u8, mode='RGB').save(out_png)
        print(f'[CAD Self-Test] saved={out_png} | 1280x720 2x2 SSAA render={ms:.1f} ms | ribbon_px={int((res.seg_id[0]==2000).sum())}')
    finally:
        cam.close()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description='Render clean HD 1280x720 studio videos of SerpWorm deformable physics.')
    ap.add_argument('--sand-npz', type=Path, default=None, help='Path to SerpWormMpmSandTask trajectory .npz')
    ap.add_argument('--squeeze-npz', type=Path, default=None, help='Path to SerpWormSoftSqueezeTask trajectory .npz')
    ap.add_argument('--out-dir', type=Path, default=DEFAULT_ARTIFACT_DIR)
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--supersample', type=int, default=2)
    ap.add_argument('--self-test-png', type=Path, default=None)
    args = ap.parse_args(argv)

    if args.self_test_png is not None:
        _run_cad_self_test(args.self_test_png)
        return

    if args.sand_npz is None and args.squeeze_npz is None:
        ap.error('Provide --sand-npz, --squeeze-npz, or --self-test-png')

    if args.sand_npz is not None:
        st = render_serpworm_mpm_sand_video(
            args.sand_npz,
            args.out_dir / 'serpworm_mpm_sand_crawl.mp4',
            args.out_dir / 'serpworm_mpm_sand_keyframes.png',
            width=args.width, height=args.height, supersample=args.supersample,
        )
        print('[MPM Sand Video]', st)

    if args.squeeze_npz is not None:
        st = render_serpworm_soft_squeeze_video(
            args.squeeze_npz,
            args.out_dir / 'serpworm_deformable_squeeze.mp4',
            args.out_dir / 'serpworm_deformable_squeeze_keyframes.png',
            width=args.width, height=args.height, supersample=args.supersample,
        )
        print('[Soft Squeeze Video]', st)


if __name__ == '__main__':
    main()
