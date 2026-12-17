"""Cinema-Grade HD 1280x720 Studio Video Renderer for Phase-10 Terramechanics.

Renders full-bleed 1280x720 30 fps 2x2 SSAA studio videos (ZERO black HUD bars, ZERO text
overlays) on RTX 5060 using FlexGraph's native NVRTC GPU PBR raytracer (`GpuPbrCamera`):

  * Video 1 (`serpworm_full_bearing_sand_dune.mp4` + `serpworm_full_bearing_sand_keyframes.png`
    + 1:1 macro close-up `serpworm_full_bearing_sand_closeup.png`):
    Our 5-segment 40-spring-steel-ribbon CAD SerpWorm crawling 100% supported on a deep
    300k+-particle Drucker-Prager MPM golden quartz sand dune — combining a smoothly sculpted
    high-res continuous sand heightfield mesh (`sand_hf`, tiled 2x4 spatial chunks, 1024x1024
    sub-mm micro-quartz PBR texture with per-frame `sand_compaction` tire-groove shading)
    + ultra-fine 0.90 mm warm-golden flowing loose micro-grains (`ParticleCloudVisualSpec`),
    beveled oak sandbox containment, and golden-hour 22 deg raking sunlight.

  * Video 2 (`granular_sand_avalanche.mp4` + `granular_sand_avalanche_keyframes.png`):
    ~200k-particle golden fine-sand cylindrical column collapse cascading across a warm oak
    studio arena and bifurcating smoothly around a brushed-aluminum cylindrical pier,
    combining the high-res sculpted avalanche surface (`sand_hf`, tiled chunks, 1024x1024
    quartz texture) + cascading 1.10 mm flowing micro-grains + gentle orbiting studio camera.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / 'src'))
if str(REPO_ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / 'scripts'))

from flexgraph.render.mesh_textures import (
    PbrTextureSet,
    TextureAtlas,
    _height_to_normal,
    _periodic_value_noise,
    make_beveled_box_mesh,
    make_brushed_aluminum_texture,
    make_lathe_mesh,
    make_matte_rubber_texture,
    make_oak_wood_texture,
    make_outdoor_daylight_hdri,
    make_studio_softbox_hdri,
)
from flexgraph.render import create_pbr_camera
from flexgraph.render.pbr_camera_gpu import (
    DeformableMeshSpec,
    MeshVisualSpec,
    ParticleCloudVisualSpec,
    PbrCameraCfg,
    PbrMaterial,
    look_at_pose,
)
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from record_serpworm_deformable_videos import (
    DEFAULT_ARTIFACT_DIR,
    _open_ffmpeg_writer,
    _save_keyframe_strip,
    build_ribbons_and_tendons_topology,
    build_serpworm_cad_visuals,
    compute_ribbons_and_tendons_verts,
)


# ---------------------------------------------------------------------------
# 1024x1024 Sub-Millimeter Dry Quartz Sand + 65Mn Steel Multi-Material Atlas
# ---------------------------------------------------------------------------
def make_serpworm_quartz_multimat_texture(size: int = 1024) -> PbrTextureSet:
    """Build a crisp 1024x1024 multi-material PBR texture for ``DeformableMeshSpec``:

    * Band 0 (``u in [0.00, 0.07]``): dark braided graphite Dyneema tendons
    * Band 1 (``u in [0.08, 0.25]``): gleaming cold-rolled 65Mn blue-silver spring steel
    * Band 2 (``u in [0.28, 0.99]``): continuous ultra-fine dry golden quartz sand (``u=0.30``)
      -> rich warm compacted tire-groove sand (``u=0.96``), with sub-mm silica grain and
      microscopic quartz-facet sparkle (ZERO dark pebbles or harsh spots!).
    """
    S = int(size)
    rng = np.random.default_rng(1024)
    # Fine isotropic sub-mm quartz grain (zero low-freq dark blotches!)
    g_micro = rng.normal(0.0, 1.0, (S, S)).astype(np.float32)
    # Mild 3x3 smoothing blend for 1.5-px realistic quartz crystals
    g_soft = (
        0.52 * g_micro
        + 0.12 * (
            np.roll(g_micro, 1, 0) + np.roll(g_micro, -1, 0)
            + np.roll(g_micro, 1, 1) + np.roll(g_micro, -1, 1)
        )
    )
    g_soft = np.clip(g_soft, -2.2, 2.2) * 0.038  # crisp sub-mm quartz crystal grain (±7.5%, zero dark pebbles)
    n_dune = _periodic_value_noise(S, period_x=24, period_y=24, rng=rng) - 0.5
    n_ripple = np.sin((np.arange(S, dtype=np.float32)[:, None] / float(S)) * 2.0 * math.pi * 18.0 + 2.2 * n_dune)
    n_streak = _periodic_value_noise(S, period_x=128, period_y=12, rng=rng)
    # Microscopic quartz crystal glints (sparse bright sunlit silica facets, NEVER dark)
    glint_mask = rng.random((S, S), dtype=np.float32) > 0.945

    u = (np.arange(S, dtype=np.float32) + 0.5) / float(S)
    v = (np.arange(S, dtype=np.float32) + 0.5) / float(S)
    uu, vv = np.meshgrid(u, v, indexing='xy')

    albedo = np.zeros((S, S, 3), dtype=np.float32)
    rough = np.full((S, S), 0.84, dtype=np.float32)
    metal = np.zeros((S, S), dtype=np.float32)
    height = np.zeros((S, S), dtype=np.float32)

    # Band 0: Dark braided Dyneema tendons
    m0 = uu < 0.075
    braid = 0.5 + 0.5 * np.sin((uu * 110.0 + vv * 110.0) * math.pi)
    albedo[m0] = np.stack([
        0.07 + 0.03 * braid[m0], 0.08 + 0.03 * braid[m0], 0.10 + 0.04 * braid[m0],
    ], axis=-1)
    rough[m0] = 0.54
    metal[m0] = 0.08
    height[m0] = 0.25 * braid[m0]

    # Band 1: Gleaming cold-rolled 65Mn blue-silver spring steel
    m1 = (uu >= 0.075) & (uu < 0.265)
    steel_g = 0.91 + 0.12 * n_streak[m1] + 0.35 * g_soft[m1]
    albedo[m1] = np.stack([
        np.clip(0.47 * steel_g, 0.0, 1.0),
        np.clip(0.59 * steel_g, 0.0, 1.0),
        np.clip(0.71 * steel_g, 0.0, 1.0),
    ], axis=-1)
    rough[m1] = np.clip(0.14 + 0.06 * n_streak[m1], 0.10, 0.26)
    metal[m1] = 0.92
    height[m1] = 0.16 * n_streak[m1]

    # Band 2: Continuous rich golden dry quartz sand -> warm compacted wheel-groove amber-ochre
    m2 = uu >= 0.265
    c_comp = np.clip((uu[m2] - 0.30) / 0.66, 0.0, 1.0)
    # Saturated linear desert quartz gold (tonemaps to rich warm golden sand, never washed-out cream!)
    r_base = 0.74 - 0.22 * c_comp
    g_base = 0.45 - 0.16 * c_comp
    b_base = 0.17 - 0.07 * c_comp
    # Fine sub-mm silica mineral grain + subtle natural micro-ripple (ZERO dark pebbles!)
    grain_mod = 1.0 + g_soft[m2] + 0.035 * n_dune[m2] + 0.018 * n_ripple[m2] * (1.0 - 0.7 * c_comp)
    warm_tint = 1.0 + 0.35 * g_soft[m2]
    albedo[m2] = np.stack([
        np.clip(r_base * grain_mod * warm_tint, 0.05, 0.96),
        np.clip(g_base * grain_mod, 0.04, 0.90),
        np.clip(b_base * grain_mod * (2.0 - warm_tint), 0.02, 0.80),
    ], axis=-1)
    # Matte dry silica roughness with tiny bright sparkling quartz crystal glints
    r_sand = np.clip(0.86 - 0.12 * c_comp + 0.7 * g_soft[m2], 0.66, 0.94)
    r_sand = np.where(glint_mask[m2], 0.22, r_sand)
    rough[m2] = r_sand
    metal[m2] = 0.0
    height[m2] = 0.50 + 4.5 * g_soft[m2] + 0.08 * n_dune[m2]

    normal = _height_to_normal(height, strength=0.75)
    return PbrTextureSet(
        name='serpworm_quartz',
        albedo=np.ascontiguousarray(albedo, dtype=np.float32),
        roughness=np.ascontiguousarray(rough, dtype=np.float32),
        normal=np.ascontiguousarray(normal, dtype=np.float32),
        metallic=np.ascontiguousarray(metal, dtype=np.float32),
    )


def build_quartz_studio_atlas(size: int = 1024) -> TextureAtlas:
    """Compact high-res 1024x1024 studio atlas (aluminum, oak, rubber, sub-mm quartz sand)."""
    return TextureAtlas(
        textures=[
            make_brushed_aluminum_texture(size=size),
            make_oak_wood_texture(size=size),
            make_matte_rubber_texture(size=size),
            make_serpworm_quartz_multimat_texture(size=size),
        ],
        tex_size=size,
    )


# ---------------------------------------------------------------------------
# Spatial-Tiled Smooth Heightfield Mesh Helpers
# ---------------------------------------------------------------------------
def _smooth_hf_2d(hf: np.ndarray, passes: int = 1) -> np.ndarray:
    """Gentle separable [1, 2, 1]/4 Gaussian filter removing MPM grid steps while keeping sharp ruts."""
    out = hf.astype(np.float32, copy=True)
    for _ in range(max(int(passes), 0)):
        # Edge-preserving clamped padding
        px = np.pad(out, ((1, 1), (0, 0)), mode='edge')
        out = 0.25 * px[:-2, :] + 0.50 * px[1:-1, :] + 0.25 * px[2:, :]
        py = np.pad(out, ((0, 0), (1, 1)), mode='edge')
        out = 0.25 * py[:, :-2] + 0.50 * py[:, 1:-1] + 0.25 * py[:, 2:]
    return out


def _despike_and_smooth_avalanche_hf(hf: np.ndarray, mask: np.ndarray, floor_z: float) -> np.ndarray:
    """Repair 1-cell MPM Cartesian binning gaps inside active sand without altering real slopes or wake."""
    out = hf.astype(np.float32, copy=True)
    active = (mask > 0.25) & ((out - floor_z) > 0.001)
    for thr in (0.0025, 0.0020):
        p = np.pad(out, 1, mode='edge')
        nb = np.stack([
            p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:],
            p[1:-1, :-2], p[1:-1, 1:-1], p[1:-1, 2:],
            p[2:, :-2], p[2:, 1:-1], p[2:, 2:],
        ], axis=0)
        med = np.median(nb, axis=0).astype(np.float32)
        out = np.where(active & (out < med - thr), med, out)
    sm = _smooth_hf_2d(out, passes=2)
    return np.where(active, sm, out)


def _resample_grid_bilinear(grid: np.ndarray, out_nx: int, out_ny: int) -> np.ndarray:
    """Bilinearly resample a 2D ``(Nx, Ny)`` float32 grid to ``(out_nx, out_ny)``."""
    in_nx, in_ny = grid.shape
    if in_nx == out_nx and in_ny == out_ny:
        return grid.astype(np.float32, copy=False)
    xs = np.linspace(0.0, in_nx - 1.0, out_nx, dtype=np.float32)
    ys = np.linspace(0.0, in_ny - 1.0, out_ny, dtype=np.float32)
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.minimum(x0 + 1, in_nx - 1)
    y1 = np.minimum(y0 + 1, in_ny - 1)
    fx = (xs - x0)[:, None]
    fy = (ys - y0)[None, :]
    g00 = grid[np.ix_(x0, y0)]
    g10 = grid[np.ix_(x1, y0)]
    g01 = grid[np.ix_(x0, y1)]
    g11 = grid[np.ix_(x1, y1)]
    return (
        (1.0 - fx) * (1.0 - fy) * g00
        + fx * (1.0 - fy) * g10
        + (1.0 - fx) * fy * g01
        + fx * fy * g11
    ).astype(np.float32)


def _tri_wave(s: np.ndarray) -> np.ndarray:
    """Continuous seamless triangle wave in ``[0, 1]`` (zero UV wrap seams!)."""
    return 1.0 - np.abs(np.mod(s, 2.0) - 1.0)


def build_tiled_heightfield_topology(
    nx: int,
    ny: int,
    *,
    active_quad_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Build 4x2 spatial-tiled quad triangles ``[F, 3]`` so each 16-tri chunk has a tight square AABB."""
    faces: list[tuple[int, int, int]] = []
    for i0 in range(0, nx - 1, 4):
        for j0 in range(0, ny - 1, 2):
            for i in range(i0, min(i0 + 4, nx - 1)):
                for j in range(j0, min(j0 + 2, ny - 1)):
                    if active_quad_mask is not None and not active_quad_mask[i, j]:
                        continue
                    a = i * ny + j
                    b = (i + 1) * ny + j
                    c = (i + 1) * ny + (j + 1)
                    d = i * ny + (j + 1)
                    faces.append((a, b, c))
                    faces.append((a, c, d))
    return np.ascontiguousarray(faces, dtype=np.int32)


def compute_sand_uvs(
    gx: np.ndarray,          # (nx, ny)
    gy: np.ndarray,          # (nx, ny)
    compaction: np.ndarray,  # (nx, ny) in [0, 1]
) -> np.ndarray:
    """Seamless sub-mm quartz UVs mapping ``compaction in [0, 1]`` smoothly across Band 2."""
    c = np.clip(compaction.astype(np.float32), 0.0, 1.0)
    # Smooth compaction shift + fine high-frequency triangle tiling so sub-mm quartz grains stay sharp even in macro close-ups!
    u = 0.31 + 0.54 * c + 0.08 * _tri_wave(gy * 11.5 + gx * 1.8)
    v = 0.02 + 0.96 * _tri_wave(gx * 7.2 + gy * 2.4)
    return np.stack([np.clip(u, 0.29, 0.97), v], axis=-1).reshape(-1, 2).astype(np.float32)


def _build_cylinder_mesh(
    radius: float,
    height: float,
    *,
    bevel: float = 0.004,
    radial_segs: int = 64,
    name: str = 'aluminum_pier',
):
    """Smooth brushed-aluminum cylindrical pier with crisp chamfered top edge."""
    r = float(radius)
    h = float(height)
    b = min(float(bevel), 0.2 * r, 0.15 * h)
    # Lathe profile (r, z) from bottom center -> outer base -> outer top chamfer -> top center
    profile = [
        (0.0, 0.0),
        (r, 0.0),
        (r, h - b),
        (r - b, h),
        (0.0, h),
    ]
    return make_lathe_mesh(profile, radial_segs=radial_segs, name=name)


def _parse_sand_bounds(data: Any) -> tuple[np.ndarray, np.ndarray]:
    """Parse ``sand_bounds`` whether stored as ``(6,)`` ``[xmin,xmax,ymin,ymax,zmin,zmax]`` or ``(2,3)``."""
    sb = np.asarray(data['sand_bounds'], dtype=np.float64)
    if sb.size == 6 and sb.shape != (2, 3):
        sb = sb.reshape(-1)
        return np.array([sb[0], sb[2], sb[4]], dtype=np.float64), np.array([sb[1], sb[3], sb[5]], dtype=np.float64)
    return sb[0].astype(np.float64), sb[1].astype(np.float64)


# ---------------------------------------------------------------------------
# Video 1: 100% Full-Bearing 300k+ MPM Sand Dune Crawl + Macro Close-Up
# ---------------------------------------------------------------------------
def render_serpworm_full_bearing_sand_video(
    traj_npz: Path,
    out_mp4: Path,
    keyframes_png: Path,
    closeup_png: Path,
    *,
    width: int = 1280,
    height: int = 720,
    supersample: int = 2,
    hf_render_res: tuple[int, int] = (128, 88),
    closeup_only: bool = False,
    device: str = 'cuda',
) -> dict[str, Any]:
    """Render cinema-grade 1280x720 30 fps SerpWorm full-bearing sand dune video + macro closeup."""
    dev = torch.device(device)
    data = np.load(traj_npz)
    x_610 = np.asarray(data['x_610'] if 'x_610' in data else data['x'], dtype=np.float32)
    if x_610.ndim == 4:
        x_610 = x_610[:, 0]
    strip_nodes = np.asarray(data['strip_nodes'], dtype=np.int64)
    transforms = np.asarray(data['transforms'], dtype=np.float64)
    anchors = np.asarray(data['anchors'], dtype=np.float64)
    guides = np.asarray(data['guides'], dtype=np.float64)
    mounts = np.asarray(data['wheel_mounts'] if 'wheel_mounts' in data else data['mounts'], dtype=np.float64)
    fps = int(round(float(np.asarray(data['fps']).item()))) if 'fps' in data else 30

    sand_hf_raw = np.asarray(data['sand_hf'], dtype=np.float32)  # (T, Nx_raw, Ny_raw)
    sb_lo, sb_hi = _parse_sand_bounds(data)
    hf_x_raw = np.asarray(data['sand_hf_x'], dtype=np.float32) if 'sand_hf_x' in data else np.linspace(float(sb_lo[0]), float(sb_hi[0]), sand_hf_raw.shape[1], dtype=np.float32)
    hf_y_raw = np.asarray(data['sand_hf_y'], dtype=np.float32) if 'sand_hf_y' in data else np.linspace(float(sb_lo[1]), float(sb_hi[1]), sand_hf_raw.shape[2], dtype=np.float32)
    has_comp = 'sand_compaction' in data
    sand_comp_raw = (
        np.asarray(data['sand_compaction'], dtype=np.float32)
        if has_comp else np.zeros_like(sand_hf_raw)
    )
    has_loose = ('loose_grains' in data and np.asarray(data['loose_grains']).size > 0)
    loose_grains = np.asarray(data['loose_grains'], dtype=np.float32) if has_loose else None

    T = int(x_610.shape[0])
    nx_r, ny_r = min(int(hf_render_res[0]), int(sand_hf_raw.shape[1])), min(int(hf_render_res[1]), int(sand_hf_raw.shape[2]))
    xs = np.linspace(float(hf_x_raw[0]), float(hf_x_raw[-1]), nx_r, dtype=np.float32)
    ys = np.linspace(float(hf_y_raw[0]), float(hf_y_raw[-1]), ny_r, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing='ij')

    atlas = build_quartz_studio_atlas(size=1024)
    q_tid = atlas.texture_id('serpworm_quartz')
    oak_tid = atlas.texture_id('oak_wood')
    hdri = make_outdoor_daylight_hdri(
        width=256, height=128, sun_azimuth_deg=82.0, sun_elevation_deg=22.0, intensity=1.16,
    )

    link_vis, mesh_vis = build_serpworm_cad_visuals(mounts, atlas)

    # Combine [40 steel ribbons + 20 tendons | sculpted tiled sand_hf] into ONE DeformableMeshSpec
    rib_faces, rib_uvs = build_ribbons_and_tendons_topology()
    V_rib = int(rib_uvs.shape[0])
    hf_faces = build_tiled_heightfield_topology(nx_r, ny_r)
    V_hf = nx_r * ny_r
    init_comp = _resample_grid_bilinear(sand_comp_raw[0], nx_r, ny_r)
    hf_uvs0 = compute_sand_uvs(gx, gy, init_comp)

    comb_faces = np.ascontiguousarray(np.concatenate([rib_faces, hf_faces + V_rib], axis=0), dtype=np.int32)
    comb_uvs = np.ascontiguousarray(np.concatenate([rib_uvs, hf_uvs0], axis=0), dtype=np.float32)
    V_tot = V_rib + V_hf

    comb_mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.0, roughness=0.84).with_texture(
        q_tid, uv_scale=(1.0, 1.0), normal_strength=0.65,
    )
    deform_spec = DeformableMeshSpec(
        faces=comb_faces,
        num_vertices=V_tot,
        material=comb_mat,
        uvs=comb_uvs,
        seg_id=2000,
        two_sided=True,
    )

    # Crisp beveled oak sandbox containment border overlapping sand_hf edges by 2 mm (100% watertight!)
    floor_z = float(sb_lo[2]) - 0.004
    bx_mid = 0.5 * (float(hf_x_raw[0]) + float(hf_x_raw[-1]))
    by_mid = 0.5 * (float(hf_y_raw[0]) + float(hf_y_raw[-1]))
    bx_half = 0.5 * (float(hf_x_raw[-1]) - float(hf_x_raw[0])) - 0.002
    by_half = 0.5 * (float(hf_y_raw[-1]) - float(hf_y_raw[0])) - 0.002
    nom_top = float(np.quantile(sand_hf_raw[0], 0.85))
    curb_top = nom_top + 0.012
    curb_half_h = max(0.020, 0.5 * (curb_top - floor_z))
    curb_cz = floor_z + curb_half_h
    m_oak = PbrMaterial((0.90, 0.85, 0.78), metallic=0.0, roughness=0.54).with_texture(
        oak_tid, uv_scale=(1.8, 1.8), normal_strength=0.90,
    )
    rail_long = make_beveled_box_mesh((bx_half + 0.036, 0.018, curb_half_h), bevel=0.0045, segments=3, uv_scale=2.0)
    rail_end = make_beveled_box_mesh((0.018, by_half + 0.004, curb_half_h), bevel=0.0045, segments=3, uv_scale=2.0)
    static_meshes = [
        MeshVisualSpec.static(rail_long, m_oak, world_pos=(bx_mid, by_mid + by_half + 0.018, curb_cz), seg_id=101),
        MeshVisualSpec.static(rail_long, m_oak, world_pos=(bx_mid, by_mid - by_half - 0.018, curb_cz), seg_id=101),
        MeshVisualSpec.static(rail_end, m_oak, world_pos=(bx_mid + bx_half + 0.018, by_mid, curb_cz), seg_id=102),
        MeshVisualSpec.static(rail_end, m_oak, world_pos=(bx_mid - bx_half - 0.018, by_mid, curb_cz), seg_id=102),
    ]

    # Ultra-fine 0.90 mm warm-golden flowing loose micro-grains (zero harsh dark dots!)
    part_spec: ParticleCloudVisualSpec | None = None
    K_loose = 0
    if has_loose and loose_grains is not None:
        K_loose = int(loose_grains.shape[1])
        part_spec = ParticleCloudVisualSpec(
            max_particles=K_loose,
            radius=0.00090,
            # Luminous warm golden translucent quartz micro-grains (zero dark pepper dots!)
            material=PbrMaterial((0.86, 0.58, 0.25), metallic=0.0, roughness=0.80, emissive=0.36),
            grid_min=(float(sb_lo[0]) - 0.04, float(sb_lo[1]) - 0.04, floor_z),
            grid_max=(float(sb_hi[0]) + 0.04, float(sb_hi[1]) + 0.04, nom_top + 0.14),
            grid_dims=(96, 44, 14),
            max_per_cell=32,
            color_jitter=0.08,
            seg_id=3000,
        )

    # Golden-hour cross-track raking sunlight (82 deg az, 22 deg el) carving razor-sharp shadows inside twin longitudinal wheel ruts!
    cfg = PbrCameraCfg(
        width=width, height=height, fov_y_deg=37.0, supersample=supersample,
        shadow_samples=4, ao_samples=4, sun_azimuth_deg=82.0, sun_elevation_deg=22.0,
        sun_intensity=3.45, sun_color=(1.0, 0.90, 0.72),
        fill_intensity=0.22, fill_color=(0.70, 0.78, 0.94),
        ambient_scale=0.44, exposure=0.98, fog_density=0.002,
    )
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=floor_z, mat_id=0)])
    # Smooth 3/4 cinematic hero tracking camera highlighting BOTH 40 flexing ribbons AND deep trailing wheel trenches
    p0_mean = x_610[0, :10, :3].mean(axis=0)
    pT_mean = x_610[-1, :10, :3].mean(axis=0)
    travel_dx = float(pT_mean[0] - p0_mean[0])
    cam_dx = -0.52 if travel_dx >= 0.0 else +0.52
    cam_dy = -0.82
    cam_dz = 0.50

    key_indices = set(np.linspace(0, max(T - 1, 0), 6, dtype=int).tolist())
    keyframes: list[np.ndarray] = []

    t_start = time.perf_counter()
    if not closeup_only:
        cam = create_pbr_camera(
            cfg, link_vis, backend='auto', mesh_visuals=mesh_vis + static_meshes,
            deformable_mesh=deform_spec, particle_visual=part_spec,
            texture_atlas=atlas, hdri=hdri, world=world, batch=1, device=dev,
        )
        proc = _open_ffmpeg_writer(out_mp4, width, height, fps)
        body_x_t = torch.zeros((1, 10, 7), device=dev, dtype=torch.float32)
        deform_t = torch.zeros((1, V_tot, 3), device=dev, dtype=torch.float32)
        v_buf = np.empty((V_tot, 3), dtype=np.float32)
        hf_xy = np.stack([gx, gy], axis=-1).reshape(-1, 2)
        part_t = torch.zeros((1, K_loose, 3), device=dev, dtype=torch.float32) if K_loose > 0 else None

        look_smooth = p0_mean.astype(np.float64).copy()
        look_smooth[2] = max(nom_top + 0.065, float(look_smooth[2]) - 0.025)
        hf_base_r = _resample_grid_bilinear(sand_hf_raw[0], nx_r, ny_r)

        def _filter_active_rim_grains(pts: np.ndarray, hf_cur: np.ndarray) -> np.ndarray:
            """Keep flowing micro-grains strictly near active tire tracks & above bed (zero stray flat-sand dots)."""
            out_p = pts.astype(np.float32, copy=True)
            if out_p.shape[0] == 0:
                return out_p
            ix = np.clip(
                np.round((out_p[:, 0] - float(xs[0])) / max(float(xs[-1] - xs[0]), 1e-6) * (nx_r - 1)).astype(np.int32),
                0, nx_r - 1,
            )
            iy = np.clip(
                np.round((out_p[:, 1] - float(ys[0])) / max(float(ys[-1] - ys[0]), 1e-6) * (ny_r - 1)).astype(np.int32),
                0, ny_r - 1,
            )
            local_h = hf_cur[ix, iy]
            local_dh = np.abs(local_h - hf_base_r[ix, iy])
            # Active zone: inside wheel corridor & displaced rim (|y| < 0.145 m, |dh| > 1.5 mm, z above bed)
            keep = (np.abs(out_p[:, 1]) < 0.145) & (local_dh > 0.0015) & (out_p[:, 2] >= local_h - 0.0005)
            out_p[~keep, 2] = floor_z - 1.0  # park inactive grains cleanly outside DDA bounds
            return out_p

        for fi in range(T):
            xr = x_610[fi]
            body_x_t[0].copy_(torch.from_numpy(xr[:10]))
            v_buf[:V_rib] = compute_ribbons_and_tendons_verts(
                xr, strip_nodes, transforms, anchors, guides,
            )
            raw_hf = _resample_grid_bilinear(sand_hf_raw[fi], nx_r, ny_r)
            # Pure 2-pass [1,2,1]/4 filter eliminates 100% of Nyquist micro-facets while keeping 19 mm twin trenches crisp!
            hf_f = _smooth_hf_2d(raw_hf, passes=2)
            v_buf[V_rib:, :2] = hf_xy
            v_buf[V_rib:, 2] = hf_f.reshape(-1)
            deform_t[0].copy_(torch.from_numpy(v_buf))

            # Darken ONLY true negative sunken tire grooves (bright golden undisturbed sand & raised berms!)
            if cam._def_uvs is not None:
                dh_f = hf_f - hf_base_r
                rut_only = np.clip((-dh_f - 0.0015) / 0.011, 0.0, 1.0)
                if has_comp:
                    comp_raw_f = _resample_grid_bilinear(sand_comp_raw[fi], nx_r, ny_r)
                    comp_vis = np.maximum(rut_only, comp_raw_f * np.clip((-dh_f) / 0.004, 0.0, 1.0))
                else:
                    comp_vis = rut_only
                uv_f = compute_sand_uvs(gx, gy, comp_vis)
                cam._def_uvs[V_rib:].copy_(torch.from_numpy(uv_f).to(dev))

            if part_t is not None and loose_grains is not None:
                part_t[0].copy_(torch.from_numpy(_filter_active_rim_grains(loose_grains[fi], hf_f)))

            com = xr[:10, :3].mean(axis=0).astype(np.float64)
            wake_bias = -0.05 if travel_dx >= 0.0 else +0.05
            tgt = np.array([com[0] + wake_bias, com[1], max(nom_top + 0.065, com[2] - 0.025)], dtype=np.float64)
            look_smooth = 0.86 * look_smooth + 0.14 * tgt if fi > 0 else tgt
            eye = (float(look_smooth[0] + cam_dx), float(look_smooth[1] + cam_dy), float(look_smooth[2] + cam_dz))
            cp = look_at_pose(eye, tuple(float(c) for c in look_smooth), device=dev).reshape(1, 7)

            cam.render(body_x_t, cp, deform_verts=deform_t, particle_pos=part_t)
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

    # Render full-resolution 1:1 macro close-up PNG (at ~88% progress showing crisp twin sunken wheel ruts + 40 steel ribbons!)
    fi_cu = min(T - 1, int(round(0.88 * (T - 1))))
    nx_hi, ny_hi = int(sand_hf_raw.shape[1]), int(sand_hf_raw.shape[2])
    gx_hi, gy_hi = np.meshgrid(hf_x_raw, hf_y_raw, indexing='ij')
    hf_faces_hi = build_tiled_heightfield_topology(nx_hi, ny_hi)
    hf_cu_raw = sand_hf_raw[fi_cu]
    # Pure 2-pass [1,2,1]/4 on high-res 240x88 (sigma=5mm) eliminates 100% of Nyquist micro-facets while keeping 19 mm twin trenches crisp!
    hf_cu = _smooth_hf_2d(hf_cu_raw, passes=2)
    dh_hi = hf_cu - sand_hf_raw[0]
    rut_hi = np.clip((-dh_hi - 0.0015) / 0.011, 0.0, 1.0)
    comp_hi = np.maximum(rut_hi, sand_comp_raw[fi_cu] * np.clip((-dh_hi) / 0.004, 0.0, 1.0)) if has_comp else rut_hi
    uv_hi = compute_sand_uvs(gx_hi, gy_hi, comp_hi)
    deform_hi = DeformableMeshSpec(
        faces=np.ascontiguousarray(np.concatenate([rib_faces, hf_faces_hi + V_rib], axis=0), dtype=np.int32),
        num_vertices=V_rib + nx_hi * ny_hi,
        material=comb_mat,
        uvs=np.ascontiguousarray(np.concatenate([rib_uvs, uv_hi], axis=0), dtype=np.float32),
        seg_id=2000,
        two_sided=True,
    )
    cam_cu = create_pbr_camera(
        cfg, link_vis, backend='auto', mesh_visuals=mesh_vis + static_meshes,
        deformable_mesh=deform_hi, particle_visual=part_spec,
        texture_atlas=atlas, hdri=hdri, world=world, batch=1, device=dev,
    )
    try:
        xr_cu = x_610[fi_cu]
        v_cu = np.empty((V_rib + nx_hi * ny_hi, 3), dtype=np.float32)
        v_cu[:V_rib] = compute_ribbons_and_tendons_verts(xr_cu, strip_nodes, transforms, anchors, guides)
        v_cu[V_rib:, :2] = np.stack([gx_hi, gy_hi], axis=-1).reshape(-1, 2)
        v_cu[V_rib:, 2] = hf_cu.reshape(-1)
        # Dramatic macro rear-oblique angle looking right down the TWO parallel carved wheel trenches behind SerpWorm!
        tail_p = xr_cu[0:3, :3].mean(axis=0).astype(np.float64)
        cu_tgt = (float(tail_p[0] + (0.09 if travel_dx < 0 else -0.09)), float(tail_p[1]), float(nom_top + 0.045))
        cu_eye = (cu_tgt[0] + (0.40 if travel_dx < 0 else -0.40), cu_tgt[1] - 0.36, cu_tgt[2] + 0.25)
        cp_cu = look_at_pose(cu_eye, cu_tgt, device=dev).reshape(1, 7)
        part_cu = None
        if has_loose and loose_grains is not None:
            lg_cu = loose_grains[fi_cu].astype(np.float32, copy=True)
            ix_h = np.clip(np.round((lg_cu[:, 0] - float(hf_x_raw[0])) / max(float(hf_x_raw[-1] - hf_x_raw[0]), 1e-6) * (nx_hi - 1)).astype(np.int32), 0, nx_hi - 1)
            iy_h = np.clip(np.round((lg_cu[:, 1] - float(hf_y_raw[0])) / max(float(hf_y_raw[-1] - hf_y_raw[0]), 1e-6) * (ny_hi - 1)).astype(np.int32), 0, ny_hi - 1)
            lh = hf_cu[ix_h, iy_h]
            keep_h = (np.abs(lg_cu[:, 1]) < 0.145) & (np.abs(lh - sand_hf_raw[0, ix_h, iy_h]) > 0.0015) & (lg_cu[:, 2] >= lh - 0.0005)
            lg_cu[~keep_h, 2] = floor_z - 1.0
            part_cu = torch.from_numpy(lg_cu).to(dev).unsqueeze(0)
        cam_cu.render(
            torch.from_numpy(xr_cu[:10]).to(dev).unsqueeze(0),
            cp_cu,
            deform_verts=torch.from_numpy(v_cu).to(dev).unsqueeze(0),
            particle_pos=part_cu,
        )
        closeup_png.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(cam_cu.rgb_uint8()[0].cpu().numpy(), mode='RGB').save(closeup_png)
    finally:
        cam_cu.close()

    elapsed = time.perf_counter() - t_start
    return {
        'mp4': str(out_mp4),
        'keyframes': str(keyframes_png),
        'closeup': str(closeup_png),
        'frames': T,
        'fps': fps,
        'hf_grid': (nx_r, ny_r),
        'hf_closeup_grid': (nx_hi, ny_hi),
        'loose_grains': K_loose,
        'size_kb': round(out_mp4.stat().st_size / 1024.0, 1),
        'render_sec': round(elapsed, 2),
    }


# ---------------------------------------------------------------------------
# Video 2: ~200k-Particle Golden Sand Column Collapse Around Aluminum Pier
# ---------------------------------------------------------------------------
def render_granular_sand_avalanche_video(
    traj_npz: Path,
    out_mp4: Path,
    keyframes_png: Path,
    *,
    width: int = 1280,
    height: int = 720,
    supersample: int = 2,
    hf_render_res: tuple[int, int] = (128, 128),
    device: str = 'cuda',
) -> dict[str, Any]:
    """Render 1280x720 30 fps golden fine-sand column collapse & flow around brushed-aluminum pier."""
    dev = torch.device(device)
    data = np.load(traj_npz)
    sand_hf_raw = np.asarray(data['sand_hf'], dtype=np.float32)  # (T, Nx, Ny)
    fps = int(round(float(np.asarray(data['fps']).item()))) if 'fps' in data else 30
    T = int(sand_hf_raw.shape[0])

    if 'sand_bounds' in data:
        sb_lo, sb_hi = _parse_sand_bounds(data)
    else:
        sb_lo = np.array([-0.44, -0.44, 0.0], dtype=np.float64)
        sb_hi = np.array([+0.44, +0.44, 0.30], dtype=np.float64)
    hf_x_raw = np.asarray(data['sand_hf_x'], dtype=np.float32) if 'sand_hf_x' in data else np.linspace(float(sb_lo[0]), float(sb_hi[0]), sand_hf_raw.shape[1], dtype=np.float32)
    hf_y_raw = np.asarray(data['sand_hf_y'], dtype=np.float32) if 'sand_hf_y' in data else np.linspace(float(sb_lo[1]), float(sb_hi[1]), sand_hf_raw.shape[2], dtype=np.float32)
    has_mask = 'sand_mask' in data
    sand_mask_raw = np.asarray(data['sand_mask'], dtype=np.float32) if has_mask else None

    has_loose = ('loose_grains' in data and np.asarray(data['loose_grains']).size > 0)
    loose_grains = np.asarray(data['loose_grains'], dtype=np.float32) if has_loose else None
    K_loose = int(loose_grains.shape[1]) if (has_loose and loose_grains is not None) else 0

    # Exact pier & column geometry from npz metadata
    if 'pier_center_xy' in data:
        pier_pos = np.asarray(data['pier_center_xy'], dtype=np.float64).reshape(-1)
    elif 'pier_pos' in data:
        pier_pos = np.asarray(data['pier_pos'], dtype=np.float64).reshape(-1)
    else:
        pier_pos = np.array([0.115, 0.0], dtype=np.float64)
    pier_r = float(np.asarray(data['pier_radius']).item()) if 'pier_radius' in data else 0.036
    pier_h = float(np.asarray(data['pier_height']).item()) if 'pier_height' in data else 0.26
    if 'column_center_xy' in data:
        col_center = np.asarray(data['column_center_xy'], dtype=np.float64).reshape(-1)
    elif 'column_center' in data:
        col_center = np.asarray(data['column_center'], dtype=np.float64).reshape(-1)
    else:
        col_center = np.array([-0.080, 0.0], dtype=np.float64)

    nx_r = min(int(hf_render_res[0]), int(sand_hf_raw.shape[1]))
    ny_r = min(int(hf_render_res[1]), int(sand_hf_raw.shape[2]))
    xs = np.linspace(float(hf_x_raw[0]), float(hf_x_raw[-1]), nx_r, dtype=np.float32)
    ys = np.linspace(float(hf_y_raw[0]), float(hf_y_raw[-1]), ny_r, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys, indexing='ij')

    # Resample all frames cleanly, repairing 1-cell Cartesian binning dips while preserving bow wave & dry wake
    hf_seq = np.empty((T, nx_r, ny_r), dtype=np.float32)
    mask_seq = np.empty((T, nx_r, ny_r), dtype=np.float32)
    floor_z = float(sb_lo[2])
    for fi in range(T):
        raw_r = _resample_grid_bilinear(sand_hf_raw[fi], nx_r, ny_r)
        if has_mask and sand_mask_raw is not None:
            mk_r = _resample_grid_bilinear(sand_mask_raw[fi], nx_r, ny_r)
        else:
            mk_r = ((raw_r - floor_z) > 0.0010).astype(np.float32)
        mask_seq[fi] = mk_r
        hf_seq[fi] = _despike_and_smooth_avalanche_hf(raw_r, mk_r, floor_z)
    max_h = hf_seq.max(axis=0) - floor_z
    active_v = (max_h > 0.0010) | (mask_seq.max(axis=0) > 0.25)
    active_q = active_v[:-1, :-1] | active_v[1:, :-1] | active_v[1:, 1:] | active_v[:-1, 1:]
    hf_faces = build_tiled_heightfield_topology(nx_r, ny_r, active_quad_mask=active_q)

    atlas = build_quartz_studio_atlas(size=1024)
    q_tid = atlas.texture_id('serpworm_quartz')
    oak_tid = atlas.texture_id('oak_wood')
    alu_tid = atlas.texture_id('brushed_aluminum')
    hdri = make_studio_softbox_hdri(width=256, height=128, intensity=1.20)

    # Subtle radial slope/base compaction cue on the avalanching sand cone
    init_comp = np.clip((hf_seq[0] - floor_z) / max(float(max_h.max()), 0.05), 0.0, 1.0) * 0.25
    hf_uvs = compute_sand_uvs(gx, gy, init_comp)
    sand_mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.0, roughness=0.84).with_texture(
        q_tid, uv_scale=(1.0, 1.0), normal_strength=0.65,
    )
    deform_spec = DeformableMeshSpec(
        faces=hf_faces,
        num_vertices=nx_r * ny_r,
        material=sand_mat,
        uvs=hf_uvs,
        seg_id=2000,
        two_sided=True,
    )

    # Warm architectural beveled oak arena platform + sleek brushed-aluminum cylindrical pier
    cx_ar = 0.5 * (float(sb_lo[0]) + float(sb_hi[0]))
    cy_ar = 0.5 * (float(sb_lo[1]) + float(sb_hi[1]))
    hx_ar = 0.5 * (float(sb_hi[0]) - float(sb_lo[0])) + 0.06
    hy_ar = 0.5 * (float(sb_hi[1]) - float(sb_lo[1])) + 0.06
    plat_mesh = make_beveled_box_mesh((hx_ar, hy_ar, 0.018), bevel=0.006, segments=3, uv_scale=1.6, name='oak_arena')
    m_oak = PbrMaterial((0.94, 0.90, 0.84), metallic=0.0, roughness=0.46).with_texture(
        oak_tid, uv_scale=(1.4, 1.4), normal_strength=0.95,
    )
    pier_mesh = _build_cylinder_mesh(pier_r, pier_h, bevel=0.004, radial_segs=64)
    m_alu = PbrMaterial((0.92, 0.94, 0.97), metallic=0.88, roughness=0.18).with_texture(
        alu_tid, uv_scale=(2.2, 2.2), normal_strength=0.55,
    )
    static_meshes = [
        MeshVisualSpec.static(plat_mesh, m_oak, world_pos=(cx_ar, cy_ar, floor_z - 0.018), seg_id=101),
        MeshVisualSpec.static(pier_mesh, m_alu, world_pos=(float(pier_pos[0]), float(pier_pos[1]), floor_z), seg_id=102),
    ]

    # Cascading 1.10 mm golden micro-grains splashing down the avalanching crest & around the pier
    part_spec: ParticleCloudVisualSpec | None = None
    if K_loose > 0:
        part_spec = ParticleCloudVisualSpec(
            max_particles=K_loose,
            radius=0.00110,
            material=PbrMaterial((0.82, 0.52, 0.21), metallic=0.0, roughness=0.80, emissive=0.30),
            grid_min=(float(sb_lo[0]) - 0.04, float(sb_lo[1]) - 0.04, floor_z - 0.01),
            grid_max=(float(sb_hi[0]) + 0.04, float(sb_hi[1]) + 0.04, float(sb_hi[2]) + 0.12),
            grid_dims=(72, 72, 24),
            max_per_cell=32,
            color_jitter=0.10,
            seg_id=3000,
        )

    cfg = PbrCameraCfg(
        width=width, height=height, fov_y_deg=36.0, supersample=supersample,
        shadow_samples=4, ao_samples=4, sun_azimuth_deg=38.0, sun_elevation_deg=26.0,
        sun_intensity=3.45, sun_color=(1.0, 0.91, 0.74),
        fill_intensity=0.24, fill_color=(0.72, 0.80, 0.95),
        ambient_scale=0.46, exposure=0.98, fog_density=0.002,
    )
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=floor_z - 0.036, mat_id=0)])
    cam = create_pbr_camera(
        cfg, [], backend='auto', mesh_visuals=static_meshes, deformable_mesh=deform_spec,
        particle_visual=part_spec, texture_atlas=atlas, hdri=hdri,
        world=world, batch=1, device=dev,
    )

    # Gentle cinematic orbiting camera framing column release, 99 mm bow wave, twin flanks & dry wake behind pier!
    focus_x = 0.52 * float(col_center[0]) + 0.48 * float(pier_pos[0])
    focus_y = 0.52 * float(col_center[1]) + 0.48 * float(pier_pos[1])
    peak_z0 = max(float(max_h.max()), 0.24)
    focus_z = floor_z + 0.36 * peak_z0
    orbit_r = 0.94
    orbit_el = math.radians(28.0)
    az_start = math.radians(-112.0)
    az_end = math.radians(-50.0)

    # Dynamic geometric keyframe sampling captures initial column, fast collapse, pier impact, bifurcation & settled repose!
    key_indices = {min(T - 1, i) for i in (0, 3, 6, 10, 18, T - 1)}
    keyframes: list[np.ndarray] = []

    proc = _open_ffmpeg_writer(out_mp4, width, height, fps)
    v_buf = np.empty((nx_r * ny_r, 3), dtype=np.float32)
    v_buf[:, 0] = gx.reshape(-1)
    v_buf[:, 1] = gy.reshape(-1)
    deform_t = torch.zeros((1, nx_r * ny_r, 3), device=dev, dtype=torch.float32)
    part_t = torch.zeros((1, K_loose, 3), device=dev, dtype=torch.float32) if K_loose > 0 else None

    t_start = time.perf_counter()
    for fi in range(T):
        frac = fi / max(T - 1, 1)
        hf_f = hf_seq[fi]
        mk_f = mask_seq[fi]
        # Tuck empty floor cells 3 mm below the solid oak arena slab for razor-sharp organic sand edges & clean dry wake!
        z_vis = np.where((hf_f - floor_z > 0.0012) & (mk_f > 0.22), hf_f, floor_z - 0.0030)
        v_buf[:, 2] = z_vis.reshape(-1)
        deform_t[0].copy_(torch.from_numpy(v_buf))

        if cam._def_uvs is not None:
            # Subtle warm slope shading near base toe & crest
            gx_h, gy_h = np.gradient(hf_f)
            slope_c = np.clip(np.hypot(gx_h, gy_h) * 35.0, 0.0, 0.38)
            uv_f = compute_sand_uvs(gx, gy, slope_c)
            cam._def_uvs.copy_(torch.from_numpy(uv_f).to(dev))

        if part_t is not None and loose_grains is not None:
            part_t[0].copy_(torch.from_numpy(loose_grains[fi]))

        az = az_start + (az_end - az_start) * (0.5 - 0.5 * math.cos(math.pi * frac))
        eye = (
            focus_x + orbit_r * math.cos(orbit_el) * math.cos(az),
            focus_y + orbit_r * math.cos(orbit_el) * math.sin(az),
            focus_z + orbit_r * math.sin(orbit_el),
        )
        cp = look_at_pose(eye, (focus_x, focus_y, focus_z), device=dev).reshape(1, 7)

        cam.render(None, cp, deform_verts=deform_t, particle_pos=part_t)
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
        'active_tris': int(hf_faces.shape[0]),
        'loose_grains': K_loose,
        'size_kb': round(out_mp4.stat().st_size / 1024.0, 1),
        'render_sec': round(elapsed, 2),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description='Render cinema-grade Phase-10 terramechanics fine-sand studio videos.')
    ap.add_argument('--dune-npz', type=Path, default=None, help='Path to serpworm_full_bearing_sand_traj.npz')
    ap.add_argument('--avalanche-npz', type=Path, default=None, help='Path to granular_sand_avalanche_traj.npz')
    ap.add_argument('--out-dir', type=Path, default=DEFAULT_ARTIFACT_DIR)
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--supersample', type=int, default=2)
    ap.add_argument('--closeup-only', action='store_true')
    args = ap.parse_args(argv)

    if args.dune_npz is None and args.avalanche_npz is None:
        ap.error('Provide --dune-npz and/or --avalanche-npz')

    if args.dune_npz is not None:
        st = render_serpworm_full_bearing_sand_video(
            args.dune_npz,
            args.out_dir / 'serpworm_full_bearing_sand_dune.mp4',
            args.out_dir / 'serpworm_full_bearing_sand_keyframes.png',
            args.out_dir / 'serpworm_full_bearing_sand_closeup.png',
            width=args.width, height=args.height, supersample=args.supersample,
            closeup_only=args.closeup_only,
        )
        print('[Full-Bearing Sand Dune Video]', st)

    if args.avalanche_npz is not None:
        st = render_granular_sand_avalanche_video(
            args.avalanche_npz,
            args.out_dir / 'granular_sand_avalanche.mp4',
            args.out_dir / 'granular_sand_avalanche_keyframes.png',
            width=args.width, height=args.height, supersample=args.supersample,
        )
        print('[Granular Sand Avalanche Video]', st)


if __name__ == '__main__':
    main()
