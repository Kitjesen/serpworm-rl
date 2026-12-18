"""Render 15-Second (450-Frame) Continuous 4-Terrain Adaptive RL Traversal PBR Video.

Builds a single unified multi-material PBR scene containing:
  1. Seamless Sand -> Organic Wavy Transition -> Cohesive Wet Loam Soil heightfield + wide apron
  2. Continuous 3D DEM Movable River Cobble belt (live corridor + cloned settled-DEM outer tiles)
  3. Continuous Living Cosserat Grass Meadow (live parted blades + matching wide meadow tiles)
  4. Full 6-segment ``integrated_head_v2`` CAD robot with LiDAR, twin front support rollers,
     flexible black-oxide 65Mn spring-steel strips, and clean Chinese top telemetry HUD.

Outputs:
  - ``multiterrain_rl_hero.png`` (1280x720 2x2 SSAA hero frame)
  - ``multiterrain_rl_traversal_15s.mp4`` (960x540 2x2 SSAA, 4 shadow, 6 AO, 30 fps, CRF 15)
  - ``multiterrain_rl_keyframes.png`` (2x4 8-frame traversal storyboard across all 4 terrains)
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from flexgraph.continuum.grass_gpu import GrassTurfGpuSolver
from flexgraph.render.mesh_textures import (
    PbrTextureSet,
    TextureAtlas,
    TriangleMeshAsset,
    _height_to_normal,
    _periodic_fbm,
    _periodic_value_noise,
    compute_face_tangents,
    make_matte_rubber_texture,
    make_outdoor_daylight_hdri,
)
from flexgraph.render.pbr_camera_gpu import (
    DeformableMeshSpec,
    MeshVisualSpec,
    PbrCameraCfg,
    PbrMaterial,
    look_at_pose,
)
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from record_4terrain_interaction import (
    DEFAULT_ARTIFACT_DIR,
    V2_MANIFEST_PATH,
    _build_natural_cobble_template,
    _close_camera,
    _compute_ribbons_and_tendons_verts_n,
    _fill_tendon_and_steel_bands,
    _finish_ffmpeg_writer,
    _front34_camera_pose,
    _grab_rgb_u8,
    _load_font,
    _make_pbr_camera,
    _make_robot_visuals_and_deform_setup,
    _open_ffmpeg_writer,
    _sand_wind_ripples,
    _soil_micro_relief,
    _tri_wave,
    _tuft_xy_to_blade_mesh,
    _voronoi_packed_gravel_tile,
    make_anodized_black_plate_texture,
)
from record_terramechanics_videos import (
    _resample_grid_bilinear,
    _save_keyframe_strip,
    _smooth_hf_2d,
    build_tiled_heightfield_topology,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def make_unified_4terrain_multimat_texture(size: int = 2048) -> PbrTextureSet:
    """Single contiguous PBR atlas covering steel ribbons + Sand + Soil + Cobbles + Grass."""
    S = int(size)
    rng = np.random.default_rng(7711)
    n_coarse = _periodic_fbm(S, base_px=24, base_py=24, octaves=4, rng=rng, persistence=0.60)
    n_med = _periodic_fbm(S, base_px=64, base_py=64, octaves=4, rng=rng, persistence=0.58)
    n_fine = _periodic_fbm(S, base_px=160, base_py=160, octaves=3, rng=rng, persistence=0.55)
    n_streak = _periodic_value_noise(S, period_x=192, period_y=16, rng=rng)
    n_vein = _periodic_value_noise(S, period_x=256, period_y=12, rng=rng)
    g_raw = np.clip(rng.normal(0.0, 1.0, (S, S)).astype(np.float32), -2.4, 2.4)
    g_soft = g_raw * 0.040
    glint = rng.random((S, S), dtype=np.float32) > 0.945
    dark_q = rng.random((S, S), dtype=np.float32) < 0.030
    pale_grit = rng.random((S, S), dtype=np.float32) > 0.974

    u = (np.arange(S, dtype=np.float32) + 0.5) / float(S)
    v = (np.arange(S, dtype=np.float32) + 0.5) / float(S)
    uu, vv = np.meshgrid(u, v, indexing='xy')

    albedo = np.zeros((S, S, 3), dtype=np.float32)
    rough = np.full((S, S), 0.85, dtype=np.float32)
    metal = np.zeros((S, S), dtype=np.float32)
    height = np.zeros((S, S), dtype=np.float32)

    # Bands 0..1: Dyneema tendons & 65Mn black-oxide spring steel (matches u in [0, 0.25])
    _fill_tendon_and_steel_bands(albedo, rough, metal, height, uu, vv, n_streak, g_soft)

    # Re-partition u >= 0.265 cleanly without any cross-band jump on rut transitions:
    # Sand Rut [0.265, 0.305] | Sand Loose [0.305, 0.355] | Blend [0.355, 0.375] | Soil Loose [0.375, 0.425] | Soil Rut [0.425, 0.465]
    # Gravel fines [0.468, 0.515] | 5 Cobble bands [0.518, 0.778] | Grass humus [0.780, 0.850] | Grass blades [0.850, 1.000]
    m_sand_soil = (uu >= 0.265) & (uu < 0.466)
    u_ss = uu[m_sand_soil]
    # Soil fraction 0 in Sand -> 1 in Soil smoothly over [0.352, 0.378]
    w_soil = np.clip((u_ss - 0.352) / 0.026, 0.0, 1.0)
    w_soil = w_soil * w_soil * (3.0 - 2.0 * w_soil)
    # Compaction: 1 inside [0.265..0.305] (sand rut) and [0.425..0.465] (soil rut)
    c_sand = np.clip((0.308 - u_ss) / 0.028, 0.0, 1.0)
    c_soil = np.clip((u_ss - 0.422) / 0.028, 0.0, 1.0)

    sand_grain = 0.96 + 0.08 * (n_fine[m_sand_soil] - 0.5) + g_soft[m_sand_soil] - 0.16 * dark_q[m_sand_soil]
    warm_s = 1.0 + 0.30 * g_soft[m_sand_soil]
    r_sand = np.clip((0.68 - 0.16 * c_sand) * sand_grain * warm_s, 0.04, 0.94)
    g_sand = np.clip((0.46 - 0.12 * c_sand) * sand_grain, 0.04, 0.88)
    b_sand = np.clip((0.21 - 0.06 * c_sand) * sand_grain * (2.0 - warm_s), 0.02, 0.78)
    rg_sand = np.where(glint[m_sand_soil], 0.28, np.clip(0.90 - 0.08 * c_sand + 0.45 * g_soft[m_sand_soil], 0.76, 0.96))
    h_sand = 0.50 + 5.2 * g_soft[m_sand_soil] + 0.18 * n_fine[m_sand_soil]

    crumb = 0.66 + 0.44 * n_coarse[m_sand_soil] + 0.22 * n_fine[m_sand_soil] + 0.95 * g_soft[m_sand_soil]
    grit_add = 0.16 * pale_grit[m_sand_soil].astype(np.float32) * (1.0 - 0.7 * c_soil)
    r_soil = np.clip((0.15 - 0.085 * c_soil) * crumb + grit_add, 0.025, 0.55)
    g_soil = np.clip((0.095 - 0.055 * c_soil) * crumb + 0.88 * grit_add, 0.018, 0.48)
    b_soil = np.clip((0.052 - 0.030 * c_soil) * crumb + 0.72 * grit_add, 0.010, 0.38)
    rg_soil = np.clip(0.92 - 0.26 * (c_soil ** 0.85) + 0.05 * (n_fine[m_sand_soil] - 0.5), 0.62, 0.97)
    h_soil = (1.0 - 0.60 * c_soil) * (0.55 * n_coarse[m_sand_soil] + 0.40 * n_fine[m_sand_soil]) + 0.22 * n_fine[m_sand_soil] + 0.3 * pale_grit[m_sand_soil]

    albedo[m_sand_soil] = np.stack([
        (1.0 - w_soil) * r_sand + w_soil * r_soil,
        (1.0 - w_soil) * g_sand + w_soil * g_soil,
        (1.0 - w_soil) * b_sand + w_soil * b_soil,
    ], axis=-1)
    rough[m_sand_soil] = (1.0 - w_soil) * rg_sand + w_soil * rg_soil
    height[m_sand_soil] = (1.0 - w_soil) * h_sand + w_soil * h_soil

    # Gravel Fines Sub-Base [0.466, 0.516]
    m_gf = (uu >= 0.466) & (uu < 0.516)
    dome, tone_idx, jit = _voronoi_packed_gravel_tile(S, n_cells=34, rng=rng)
    pal = np.array([
        [0.14, 0.13, 0.12],
        [0.26, 0.24, 0.22],
        [0.36, 0.30, 0.23],
        [0.42, 0.31, 0.20],
        [0.52, 0.48, 0.42],
    ], dtype=np.float32)
    crev = (0.28 + 0.72 * np.clip(dome / 0.55, 0.0, 1.0)) * jit * (0.85 + 0.28 * n_fine)
    gf_col = np.clip(0.52 * pal[tone_idx] * crev[..., None], 0.015, 0.45)
    albedo[m_gf] = gf_col[m_gf]
    rough[m_gf] = np.clip(0.84 + 0.10 * (n_fine[m_gf] - 0.5), 0.65, 0.95)
    height[m_gf] = dome[m_gf] + 0.18 * n_fine[m_gf]

    # 5 River Cobble Bands [0.516, 0.780]
    rock_bands = [
        (0.516, 0.569, (0.14, 0.13, 0.12), 0.84),
        (0.569, 0.622, (0.26, 0.24, 0.22), 0.78),
        (0.622, 0.675, (0.36, 0.30, 0.23), 0.80),
        (0.675, 0.728, (0.42, 0.31, 0.20), 0.82),
        (0.728, 0.780, (0.52, 0.48, 0.42), 0.76),
    ]
    for u0, u1, (rb, gb, bb), rg in rock_bands:
        mk = (uu >= u0) & (uu < u1)
        speck = 0.80 + 0.32 * n_med[mk] + 0.18 * (n_fine[mk] - 0.5) + 0.55 * g_soft[mk]
        albedo[mk] = np.stack([
            np.clip(rb * speck, 0.03, 0.90),
            np.clip(gb * speck, 0.03, 0.88),
            np.clip(bb * speck, 0.02, 0.84),
        ], axis=-1)
        rough[mk] = np.clip(rg + 0.10 * (n_fine[mk] - 0.5), 0.60, 0.95)
        height[mk] = 0.55 * n_med[mk] + 0.45 * n_fine[mk]

    # Woodland Root Humus [0.780, 0.852]
    m_hum = (uu >= 0.780) & (uu < 0.852)
    ch = np.clip((uu[m_hum] - 0.785) / 0.060, 0.0, 1.0)
    tex_h = 0.78 + 0.32 * n_med[m_hum] + 0.5 * g_soft[m_hum]
    albedo[m_hum] = np.stack([
        np.clip((0.045 - 0.018 * ch) * tex_h, 0.012, 0.25),
        np.clip((0.056 - 0.022 * ch) * tex_h, 0.015, 0.28),
        np.clip((0.021 - 0.008 * ch) * tex_h, 0.008, 0.16),
    ], axis=-1)
    rough[m_hum] = np.clip(0.90 - 0.20 * ch, 0.65, 0.96)
    height[m_hum] = 0.55 * n_med[m_hum] * (1.0 - 0.5 * ch)

    # Lush Living Meadow Blades [0.852, 1.000]
    m_gr = uu >= 0.852
    h_frac = vv[m_gr]
    rib = 0.5 + 0.5 * np.sin(uu[m_gr] * 600.0 * math.pi)
    hue_var = np.clip((uu[m_gr] - 0.860) / 0.110, 0.0, 1.0)
    dry_mix = np.clip((uu[m_gr] - 0.970) / 0.025, 0.0, 1.0)
    r_fr = (0.040 + 0.125 * (h_frac ** 1.15) + 0.040 * hue_var) * (0.88 + 0.16 * rib + 0.10 * n_vein[m_gr])
    g_fr = (0.115 + 0.250 * (h_frac ** 0.90) - 0.020 * hue_var) * (0.90 + 0.14 * rib + 0.10 * n_vein[m_gr])
    b_fr = (0.018 + 0.030 * (h_frac ** 1.10) - 0.005 * hue_var) * (0.90 + 0.12 * n_vein[m_gr])
    r_dr = (0.16 + 0.22 * h_frac) * (0.90 + 0.12 * rib)
    g_dr = (0.15 + 0.17 * h_frac) * (0.90 + 0.12 * rib)
    b_dr = (0.05 + 0.04 * h_frac) * (0.90 + 0.10 * rib)
    albedo[m_gr] = np.stack([
        np.clip((1.0 - dry_mix) * r_fr + dry_mix * r_dr, 0.01, 0.72),
        np.clip((1.0 - dry_mix) * g_fr + dry_mix * g_dr, 0.03, 0.80),
        np.clip((1.0 - dry_mix) * b_fr + dry_mix * b_dr, 0.01, 0.38),
    ], axis=-1)
    rough[m_gr] = np.clip(0.56 - 0.08 * h_frac + 0.06 * rib + 0.12 * dry_mix, 0.40, 0.76)
    height[m_gr] = 0.22 * rib + 0.12 * n_vein[m_gr]

    normal = _height_to_normal(height, strength=1.75)
    return PbrTextureSet(
        name='unified_4t',
        albedo=np.ascontiguousarray(albedo, dtype=np.float32),
        roughness=np.ascontiguousarray(rough, dtype=np.float32),
        normal=np.ascontiguousarray(normal, dtype=np.float32),
        metallic=np.ascontiguousarray(metal, dtype=np.float32),
    )


def _compute_continuous_surface_uvs(
    gx: np.ndarray,
    gy: np.ndarray,
    xb1: float,
    xb2: float,
    xb3: float,
    rut_depth_m: np.ndarray,
) -> np.ndarray:
    """Continuous seamless world-space UVs across Sand -> Soil -> Gravel Sub-Base -> Grass Humus."""
    xb1_w = xb1 + 0.018 * np.sin(gy * 11.0)
    xb2_w = xb2 + 0.016 * np.cos(gy * 12.0)
    xb3_w = xb3 + 0.016 * np.sin(gy * 10.0 + 1.2)

    wave = _tri_wave(gy * 1.8 + gx * 0.20)
    comp = np.clip((-rut_depth_m - 0.0004) / 0.0032, 0.0, 1.0)

    # Sand loose [0.308..0.348] <-> rut [0.270..0.300]
    u_sand = (1.0 - comp) * (0.308 + 0.040 * wave) + comp * (0.298 - 0.028 * comp)
    # Soil loose [0.382..0.422] <-> rut [0.428..0.460]
    u_soil = (1.0 - comp) * (0.382 + 0.040 * wave) + comp * (0.428 + 0.030 * comp)
    # Gravel sub-base [0.472..0.510]
    u_grav = 0.472 + 0.038 * wave
    # Dark moist woodland humus adjacent to moist soil band [0.435..0.457]
    u_hum = 0.435 + 0.022 * wave

    t_1 = np.clip((xb1_w - gx + 0.035) / 0.070, 0.0, 1.0)
    t_1 = t_1 * t_1 * (3.0 - 2.0 * t_1)
    t_2 = np.clip((xb2_w - gx + 0.035) / 0.070, 0.0, 1.0)
    t_2 = t_2 * t_2 * (3.0 - 2.0 * t_2)
    t_3 = np.clip((xb3_w - gx + 0.035) / 0.070, 0.0, 1.0)
    t_3 = t_3 * t_3 * (3.0 - 2.0 * t_3)

    u_s12 = (1.0 - t_1) * u_sand + t_1 * u_soil
    u_123 = (1.0 - t_2) * u_s12 + t_2 * u_grav
    u = (1.0 - t_3) * u_123 + t_3 * u_hum
    v = gx * 1.5 + gy * 1.5
    return np.stack([u, v], axis=-1).reshape(-1, 2).astype(np.float32)


def _continuous_surface_height(
    gx: np.ndarray,
    gy: np.ndarray,
    xb1: float,
    xb2: float,
    xb3: float,
    d_out: np.ndarray,
    gx0: float | None = None,
    gx1: float | None = None,
) -> np.ndarray:
    """Analytical continuous relief across Sand -> Soil -> Gravel bed -> Grass root floor."""
    xb1_w = xb1 + 0.018 * np.sin(gy * 11.0)
    t_1 = np.clip((xb1_w - gx + 0.045) / 0.090, 0.0, 1.0)
    t_1 = t_1 * t_1 * (3.0 - 2.0 * t_1)

    t_fade = np.clip((d_out - 2.5) / 1.5, 0.0, 1.0)
    micro_k = 1.0 - t_fade * t_fade * (3.0 - 2.0 * t_fade)

    h_ss = micro_k * ((1.0 - t_1) * _sand_wind_ripples(gx, gy) + t_1 * _soil_micro_relief(gx, gy))
    g_lo = xb3 - 0.10 if gx0 is None else float(gx0)
    g_hi = xb2 + 0.10 if gx1 is None else float(gx1)
    g_lo_w = g_lo + 0.016 * np.sin(gy * 10.0 + 1.2)
    g_hi_w = g_hi + 0.016 * np.cos(gy * 12.0)
    t_g_in = np.clip((g_hi_w - gx + 0.025) / 0.050, 0.0, 1.0)
    t_g_out = np.clip((gx - g_lo_w + 0.025) / 0.050, 0.0, 1.0)
    w_grav = (t_g_in * t_g_in * (3.0 - 2.0 * t_g_in)) * (t_g_out * t_g_out * (3.0 - 2.0 * t_g_out))

    t_grass = np.clip((g_lo_w - gx + 0.025) / 0.050, 0.0, 1.0)
    t_grass = t_grass * t_grass * (3.0 - 2.0 * t_grass)

    h_base = (1.0 - t_grass) * h_ss + t_grass * (-0.002 + 0.0015 * np.sin(gx * 3.2) * np.cos(gy * 3.5))
    return (h_base - 0.021 * w_grav).astype(np.float32)


def _overlay_chinese_hud(
    rgb: np.ndarray,
    t_s: float,
    dist_cm: float,
    vx_cm_s: float,
    freq_hz: float,
    amp_deg: float,
    yaw_rms_deg: float,
    tid: int,
    font_title: Any,
    font_sub: Any,
) -> np.ndarray:
    img = Image.fromarray(rgb, mode='RGB').convert('RGBA')
    overlay = Image.new('RGBA', img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    labels = [
        ('当前地形：干燥松散沙地', (245, 158, 11)),
        ('当前地形：湿润黏性土地', (217, 119, 6)),
        ('当前地形：离散 3D 石子地', (96, 165, 250)),
        ('当前地形：弹性草地', (52, 211, 153)),
    ]
    lbl, dot_c = labels[int(max(0, min(3, tid)))]
    sub_txt = (
        f'自适应 RL 闭环   前移 +{dist_cm:5.1f} cm   速度 {vx_cm_s:4.1f} cm/s   '
        f'主频 {freq_hz:4.2f} Hz   收缩 {amp_deg:4.1f}°   蛇摆 {yaw_rms_deg:4.1f}°'
    )
    bb = draw.textbbox((26, 44), sub_txt, font=font_sub)
    box_r = max(690, int(bb[2]) + 22)
    draw.rounded_rectangle([14, 12, box_r, 68], radius=10, fill=(10, 15, 24, 188))
    draw.ellipse([26, 22, 38, 34], fill=dot_c + (255,))
    draw.text((46, 17), f'{lbl}    |    时间 {t_s:4.1f} s', fill=(248, 250, 252, 255), font=font_title)
    draw.text((26, 44), sub_txt, fill=(203, 213, 225, 255), font=font_sub)
    out = Image.alpha_composite(img, overlay).convert('RGB')
    return np.asarray(out, dtype=np.uint8)


def render_multiterrain_rl_video(
    traj_npz: Path,
    *,
    out_dir: Path,
    hero_only: bool = False,
    show_hud: bool = False,
    device: str = 'cuda',
    renderer: str = 'auto',
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    data = np.load(traj_npz)

    x_610 = np.asarray(data['x_610'], dtype=np.float32)
    t_arr = np.asarray(data['t'], dtype=np.float32)
    tid_arr = np.asarray(data['terrain_id'], dtype=np.int32)
    vx_arr = np.asarray(data['vx_fwd'], dtype=np.float32)
    xcom_arr = np.asarray(data['x_com'], dtype=np.float32)
    qten_arr = np.asarray(data['q_tendon'], dtype=np.float32)
    qyaw_arr = np.asarray(data['q_yaw'], dtype=np.float32)
    fps = int(round(float(np.asarray(data['fps']).item())))
    T = int(x_610.shape[0])

    zone_bounds = np.asarray(data['zone_bounds_x'], dtype=np.float32)
    xb1, xb2, xb3 = float(zone_bounds[0]), float(zone_bounds[1]), float(zone_bounds[2])

    strip_nodes = np.asarray(data['strip_nodes'], dtype=np.int64)
    transforms = np.asarray(data['transforms'], dtype=np.float64)
    anchors = np.asarray(data['anchors'], dtype=np.float64)
    guides = np.asarray(data['guides'], dtype=np.float64)
    mounts = np.asarray(data['wheel_mounts'], dtype=np.float64)

    # Terrain deformation payloads
    ss_hf = np.asarray(data['sand_soil_hf'], dtype=np.float32)
    ss_hx = np.asarray(data['sand_soil_hf_x'], dtype=np.float32)
    ss_hy = np.asarray(data['sand_soil_hf_y'], dtype=np.float32)

    g_pos = np.asarray(data['gravel_pos'], dtype=np.float32)
    g_quat = np.asarray(data['gravel_quat'], dtype=np.float32)
    g_rad = np.asarray(data['gravel_radii'], dtype=np.float32)
    g_bb = np.asarray(data['gravel_bounds'], dtype=np.float32)

    gr_dpsi = np.asarray(data['grass_blade_dpsi'], dtype=np.float32)
    gr_hf = np.asarray(data['grass_soil_hf'], dtype=np.float32)
    gr_root = np.asarray(data['grass_root_xy'], dtype=np.float32)
    gr_len = np.asarray(data['grass_blade_len'], dtype=np.float32)
    gr_wid = np.asarray(data['grass_blade_width'], dtype=np.float32)
    gr_yaw = np.asarray(data['grass_blade_yaw'], dtype=np.float32)
    gr_bb = np.asarray(data['grass_bounds'], dtype=np.float32)
    M_gr = int(np.asarray(data['grass_num_segments']).item())

    # Unified 2048px atlas for steel ribbons + all 4 terrains
    u_tex = make_unified_4terrain_multimat_texture(size=2048)
    atlas = TextureAtlas(
        textures=[
            make_anodized_black_plate_texture(size=1024),
            make_matte_rubber_texture(size=1024),
            u_tex,
        ],
        tex_size=2048,
    )
    u_tid = atlas.texture_id(u_tex.name)
    hdri = make_outdoor_daylight_hdri(
        width=256, height=128, sun_azimuth_deg=114.0, sun_elevation_deg=25.0, intensity=1.18,
    )
    rsetup = _make_robot_visuals_and_deform_setup(
        'integrated_head_v2', data, mounts, strip_nodes, transforms, anchors, guides, atlas,
    )
    n_plates = rsetup['n_plates']
    n_bodies = rsetup['n_bodies']
    link_vis, mesh_vis = rsetup['link_vis'], rsetup['mesh_vis']
    rib_faces, rib_uvs = rsetup['rib_faces'], rsetup['rib_uvs']
    V_rib = int(rib_uvs.shape[0])

    unified_mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.0, roughness=0.72).with_texture(
        u_tid, uv_scale=(1.0, 1.0), normal_strength=0.95,
    )

    # --- A. Static Wide Ground Mesh Welded Edge-to-Edge Around Sand/Soil Live HF ---
    x0_hf, x1_hf = float(ss_hx[0]), float(ss_hx[-1])
    y0_hf, y1_hf = float(ss_hy[0]), float(ss_hy[-1])
    xa, xb_w = min(float(gr_bb[0]) - 14.0, -20.0), x1_hf + 14.0
    ya_w, yb_w = min(-20.0, y0_hf - 14.0), max(+20.0, y1_hf + 14.0)
    xs_w = np.unique(np.concatenate([
        np.linspace(xa, xb3 - 2.0, 56, endpoint=False),
        np.linspace(xb3 - 2.0, x0_hf, 128, endpoint=False),
        ss_hx.astype(np.float64),
        np.linspace(x1_hf, x1_hf + 1.8, 48, endpoint=False),
        np.linspace(x1_hf + 1.8, xb_w, 36, endpoint=True),
    ])).astype(np.float64)
    ys_w = np.unique(np.concatenate([
        np.linspace(ya_w, y0_hf - 2.2, 42, endpoint=False),
        np.linspace(y0_hf - 2.2, y0_hf, 64, endpoint=False),
        ss_hy.astype(np.float64),
        np.linspace(y1_hf, y1_hf + 2.2, 64, endpoint=False),
        np.linspace(y1_hf + 2.2, yb_w, 42, endpoint=True),
    ])).astype(np.float64)
    gx_w, gy_w = np.meshgrid(xs_w, ys_w, indexing='ij')
    d_out_w = np.hypot(np.maximum(0.0, np.maximum(x0_hf - gx_w, gx_w - x1_hf)), np.maximum(0.0, np.maximum(y0_hf - gy_w, gy_w - y1_hf)))
    gx0, gx1, gy0, gy1 = float(g_bb[0]), float(g_bb[1]), float(g_bb[2]), float(g_bb[3])
    gz_w = _continuous_surface_height(gx_w, gy_w, xb1, xb2, xb3, d_out_w, gx0=gx0, gx1=gx1)
    uv_w = _compute_continuous_surface_uvs(gx_w, gy_w, xb1, xb2, xb3, np.zeros_like(gz_w))
    v_w = np.stack([gx_w, gy_w, gz_w], axis=-1).reshape(-1, 3).astype(np.float32)
    xc_w = 0.5 * (gx_w[:-1, :-1] + gx_w[1:, 1:])
    yc_w = 0.5 * (gy_w[:-1, :-1] + gy_w[1:, 1:])
    inside_hf = (xc_w > x0_hf + 1e-5) & (xc_w < x1_hf - 1e-5) & (yc_w > y0_hf + 1e-5) & (yc_w < y1_hf - 1e-5)
    nx_w, ny_w = gx_w.shape
    f_w_list = []
    for i in range(nx_w - 1):
        for j in range(ny_w - 1):
            if inside_hf[i, j]:
                continue
            a, b, c_i, d_i = i * ny_w + j, (i + 1) * ny_w + j, (i + 1) * ny_w + (j + 1), i * ny_w + (j + 1)
            f_w_list.append((a, b, c_i))
            f_w_list.append((a, c_i, d_i))
    f_w_arr = np.ascontiguousarray(f_w_list, dtype=np.int32)
    wide_ground = TriangleMeshAsset(
        name='wide_4terrain_base', vertices=v_w, faces=f_w_arr, uvs=uv_w,
        tangents=compute_face_tangents(v_w, f_w_arr, uv_w),
    )
    static_meshes: list[MeshVisualSpec] = [MeshVisualSpec.static(wide_ground, unified_mat, seg_id=0)]

    # --- B. Live Deformable Sand/Soil HF Geometry ---
    nx_hf, ny_hf = int(ss_hf.shape[1]), int(ss_hf.shape[2])
    gx_hf, gy_hf = np.meshgrid(ss_hx, ss_hy, indexing='ij')
    hf_xy = np.stack([gx_hf, gy_hf], axis=-1).reshape(-1, 2).astype(np.float32)
    hf_faces = build_tiled_heightfield_topology(nx_hf, ny_hf)
    hf_base_z = _continuous_surface_height(gx_hf, gy_hf, xb1, xb2, xb3, np.zeros_like(gx_hf), gx0=gx0, gx1=gx1)
    V_hf = nx_hf * ny_hf

    # Edge feather weight to guarantee C1 0.000 mm stitch onto wide_ground along Sand/Soil perimeter
    d_ed = np.minimum(np.minimum(gx_hf - x0_hf, x1_hf - gx_hf), np.minimum(gy_hf - y0_hf, y1_hf - gy_hf))
    te = np.clip(d_ed / 0.06, 0.0, 1.0)
    w_edge_hf = (te * te * (3.0 - 2.0 * te)).astype(np.float32)

    # --- C. Zone 3: 3D DEM Cobbles + Cloned Seamless Cobble Strip Tiles across Y ---
    tmpl_v, tmpl_f = _build_natural_cobble_template()
    Ns = int(g_pos.shape[1])
    rng_s = np.random.default_rng(771)
    scales_raw = rng_s.uniform(0.84, 1.32, size=(Ns, 3)).astype(np.float32)
    scales_raw[:, 2] *= 0.78
    scales_raw /= np.prod(scales_raw, axis=-1, keepdims=True) ** (1.0 / 3.0)
    stone_scales = scales_raw * g_rad[:, None] * 1.14
    loc_v_s = (tmpl_v[None, :, :] * stone_scales[:, None, :]).astype(np.float32)
    loc_v_s += rng_s.uniform(-0.07, 0.07, size=loc_v_s.shape).astype(np.float32) * g_rad[:, None, None]

    yaw0 = rng_s.uniform(0.0, 2.0 * math.pi, size=Ns).astype(np.float32)
    pitch0 = rng_s.uniform(-0.45, 0.45, size=Ns).astype(np.float32)
    cy0, sy0, cp0, sp0 = np.cos(yaw0), np.sin(yaw0), np.cos(pitch0), np.sin(pitch0)
    R_flat0_np = np.zeros((Ns, 3, 3), dtype=np.float32)
    R_flat0_np[:, 0, 0], R_flat0_np[:, 0, 1], R_flat0_np[:, 0, 2] = cy0 * cp0, -sy0, cy0 * sp0
    R_flat0_np[:, 1, 0], R_flat0_np[:, 1, 1], R_flat0_np[:, 1, 2] = sy0 * cp0, cy0, sy0 * sp0
    R_flat0_np[:, 2, 0], R_flat0_np[:, 2, 2] = -sp0, cp0

    # Place stone mineral bands strictly in [0.525, 0.770] inside unified_4t atlas
    band_c = np.array([0.542, 0.595, 0.648, 0.701, 0.754], dtype=np.float32)
    sbands = rng_s.integers(0, len(band_c), size=Ns)
    stone_uvs = np.empty((Ns, 12, 2), dtype=np.float32)
    stone_uvs[:, :, 0] = np.clip(band_c[sbands][:, None] + 0.018 * np.sign(tmpl_v[None, :, 0]), 0.520, 0.776)
    stone_uvs[:, :, 1] = 0.5 + 0.42 * tmpl_v[None, :, 2]

    sp_ref = g_pos[0]
    cy_g = 0.5 * (gy0 + gy1)
    span_y = gy1 - gy0
    side_mask = (sp_ref[:, 1] >= gy0 + 0.015) & (sp_ref[:, 1] <= gy1 - 0.015)
    sel_side = np.flatnonzero(side_mask)
    v_side = (np.einsum('kij,kvj->kvi', R_flat0_np[sel_side], loc_v_s[sel_side]) + sp_ref[sel_side, None, :]).astype(np.float32)
    cx_g = 0.5 * (gx0 + gx1)
    v_side[:, :, 0] -= cx_g
    v_side[:, :, 1] -= cy_g
    f_side = (tmpl_f[None, :, :] + (np.arange(sel_side.size, dtype=np.int32) * 12)[:, None, None]).reshape(-1, 3)
    cobble_strip_tile = TriangleMeshAsset(
        name='cobble_side_tile',
        vertices=np.ascontiguousarray(v_side.reshape(-1, 3), dtype=np.float32),
        faces=np.ascontiguousarray(f_side, dtype=np.int32),
        uvs=np.ascontiguousarray(stone_uvs[sel_side].reshape(-1, 2), dtype=np.float32),
    )
    tile_dy = max(0.40, span_y - 0.032)
    for k_y in range(1, 10):
        for sgn_y in (-1.0, 1.0):
            static_meshes.append(
                MeshVisualSpec.static(
                    cobble_strip_tile, unified_mat,
                    world_pos=(cx_g, cy_g + sgn_y * k_y * tile_dy, 0.0),
                    world_quat=(0.0, 0.0, 0.0, 1.0) if (k_y % 2 == 0) else (0.0, 0.0, 1.0, 0.0),
                    seg_id=0,
                )
            )

    stone_faces = (tmpl_f[None, :, :] + (np.arange(Ns, dtype=np.int32) * 12)[:, None, None]).reshape(-1, 3)
    V_stones = Ns * 12

    # --- D. Zone 4: Living Cosserat Grass Blades + Matching Wide Meadow Tiles ---
    gr_x0, gr_x1, gr_y0, gr_y1 = float(gr_bb[0]), float(gr_bb[1]), float(gr_bb[2]), float(gr_bb[3])
    Nb = int(gr_root.shape[0])
    dens_gr = float(Nb) / max((gr_x1 - gr_x0) * (gr_y1 - gr_y0), 1e-6)
    # Use multi-blade visual multiplier 2 around robot for crisp lush turf at interactive speed
    mult_gr = 2
    rng_g = np.random.default_rng(9102)
    rxy_v = np.concatenate([
        gr_root,
        np.column_stack([
            np.clip(gr_root[:, 0] + rng_g.uniform(-0.009, 0.009, size=Nb), gr_x0 + 0.004, gr_x1 - 0.004),
            np.clip(gr_root[:, 1] + rng_g.uniform(-0.009, 0.009, size=Nb), gr_y0 + 0.004, gr_y1 - 0.004),
        ]).astype(np.float32),
    ], axis=0)
    blen_v = np.concatenate([gr_len, 0.84 * gr_len], axis=0)
    bwid_v = np.concatenate([1.35 * gr_wid, 1.25 * gr_wid], axis=0)
    byaw_v = np.concatenate([gr_yaw, gr_yaw + 1.05], axis=0)
    N_gvis = mult_gr * Nb
    gr_faces, gr_uvs = GrassTurfGpuSolver.build_blade_mesh_topology(N_gvis, M_gr, u_band=(0.858, 0.992), seed=2026)
    V_grass = N_gvis * (2 * M_gr + 1)

    # Surround Zone 4 grass corridor seamlessly across y and -x horizon
    n_tufts_sq = max(400, int(round(dens_gr * 0.90 * 0.90)))
    xy_sq = np.column_stack([
        rng_g.uniform(-0.46, 0.46, size=n_tufts_sq),
        rng_g.uniform(-0.46, 0.46, size=n_tufts_sq),
    ]).astype(np.float32)
    grass_sq = _tuft_xy_to_blade_mesh(
        xy_sq, 0.0, rng_g, 'grass_sq_uni',
        length_range=(float(gr_len.min()), float(gr_len.max())),
        width_range=(1.15 * float(gr_wid.min()), 1.40 * float(gr_wid.max())),
    )
    # Remap template UVs [0.53, 0.97] -> unified atlas grass blades [0.858, 0.992]
    assert grass_sq.uvs is not None
    t_gu = (grass_sq.uvs[:, 0] - 0.53) / (0.97 - 0.53)
    grass_sq.uvs[:, 0] = np.clip(0.858 + t_gu * (0.992 - 0.858), 0.856, 0.996).astype(np.float32)

    q_rots = ((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, -math.sqrt(0.5), math.sqrt(0.5)))
    n_x_g = max(13, int(math.ceil((gr_x1 - (gr_x0 - 11.0)) / 0.90)))
    x_cols_g = [gr_x1 - (i + 0.5) * 0.90 for i in range(n_x_g)]
    y_rows_g = [gr_y0 - (k + 0.5) * 0.90 for k in range(12)] + [gr_y1 + (k + 0.5) * 0.90 for k in range(12)]
    for ci, xcg in enumerate(x_cols_g):
        for ri, ycg in enumerate(y_rows_g):
            static_meshes.append(MeshVisualSpec.static(grass_sq, unified_mat, world_pos=(float(xcg), float(ycg), 0.0), world_quat=q_rots[(ci * 3 + ri) % 4], seg_id=0))
    n_yc_g = max(2, int(math.ceil((gr_y1 - gr_y0) / 0.86)))
    y_center_g = np.linspace(gr_y0 + 0.43, gr_y1 - 0.43, n_yc_g)
    for k_x in range(12):
        xcg = gr_x0 - (k_x + 0.5) * 0.90
        for ri, ycg in enumerate(y_center_g):
            static_meshes.append(MeshVisualSpec.static(grass_sq, unified_mat, world_pos=(float(xcg), float(ycg), 0.0), world_quat=q_rots[(k_x + ri) % 4], seg_id=0))

    # --- Combine ALL dynamic vertices: Ribbons + Sand/Soil HF + 3D Stones + Grass Blades ---
    V_tot = V_rib + V_hf + V_stones + V_grass
    comb_faces = np.ascontiguousarray(np.concatenate([
        rib_faces,
        hf_faces + V_rib,
        stone_faces + (V_rib + V_hf),
        gr_faces + (V_rib + V_hf + V_stones),
    ], axis=0), dtype=np.int32)
    uv_hf0 = _compute_continuous_surface_uvs(gx_hf, gy_hf, xb1, xb2, xb3, np.zeros_like(ss_hf[0]))
    comb_uvs = np.ascontiguousarray(np.concatenate([
        rib_uvs, uv_hf0, stone_uvs.reshape(-1, 2), gr_uvs,
    ], axis=0), dtype=np.float32)

    deform_spec = DeformableMeshSpec(
        faces=comb_faces, num_vertices=V_tot, material=unified_mat, uvs=comb_uvs, seg_id=2000, two_sided=True,
    )
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=-0.25, mat_id=0)])

    # Pre-upload GPU transform helpers
    loc_v_t = torch.from_numpy(loc_v_s).to(dev)
    R_flat0_t = torch.from_numpy(R_flat0_np).to(dev)
    q0_g_t = torch.from_numpy(g_quat[0]).to(dev)
    sp_ref_t = torch.from_numpy(sp_ref).to(dev)
    q0_g_conj = torch.stack((-q0_g_t[:, 0], -q0_g_t[:, 1], -q0_g_t[:, 2], q0_g_t[:, 3]), dim=-1)
    d_wall = torch.minimum(sp_ref_t[:, 1] - gy0, gy1 - sp_ref_t[:, 1])
    t_wall = torch.clamp((d_wall - 0.010) / 0.025, 0.0, 1.0)
    w_wall = (t_wall * t_wall * (3.0 - 2.0 * t_wall)).unsqueeze(-1)
    q_id_s = torch.tensor((0.0, 0.0, 0.0, 1.0), device=dev, dtype=torch.float32).expand_as(q0_g_t)

    def _quat_mul_g(qa: torch.Tensor, qb: torch.Tensor) -> torch.Tensor:
        return torch.stack((
            qa[:, 3] * qb[:, 0] + qa[:, 0] * qb[:, 3] + qa[:, 1] * qb[:, 2] - qa[:, 2] * qb[:, 1],
            qa[:, 3] * qb[:, 1] - qa[:, 0] * qb[:, 2] + qa[:, 1] * qb[:, 3] + qa[:, 2] * qb[:, 0],
            qa[:, 3] * qb[:, 2] + qa[:, 0] * qb[:, 1] - qa[:, 1] * qb[:, 0] + qa[:, 2] * qb[:, 3],
            qa[:, 3] * qb[:, 3] - qa[:, 0] * qb[:, 0] - qa[:, 1] * qb[:, 1] - qa[:, 2] * qb[:, 2],
        ), dim=-1)

    def _eval_stones(fi: int) -> torch.Tensor:
        # Render physical DEM stone motion directly; lock only the 2.5 cm perimeter flush to static side tiles
        p_live = torch.from_numpy(g_pos[fi]).to(dev)
        p_t = w_wall * p_live + (1.0 - w_wall) * sp_ref_t
        q_t = torch.from_numpy(g_quat[fi]).to(dev)
        q_rel = _quat_mul_g(q_t, q0_g_conj)
        q_rel = torch.where(q_rel[:, 3:4] < 0.0, -q_rel, q_rel)
        qb = w_wall * q_rel + (1.0 - w_wall) * q_id_s
        qb = qb / qb.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        qx, qy, qz, qw = qb[:, 0], qb[:, 1], qb[:, 2], qb[:, 3]
        xx, yy, zz = qx * qx, qy * qy, qz * qz
        xy, xz, yz = qx * qy, qx * qz, qy * qz
        wx, wy, wz = qw * qx, qw * qy, qw * qz
        R = torch.bmm(torch.stack((
            torch.stack((1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)), dim=-1),
            torch.stack((2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)), dim=-1),
            torch.stack((2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)), dim=-1),
        ), dim=-2), R_flat0_t)
        return (torch.einsum('kij,kvj->kvi', R, loc_v_t) + p_t[:, None, :]).reshape(-1, 3)

    # Grass GPU evaluator
    root_t = torch.from_numpy(rxy_v).to(dev)
    l_seg_t = torch.from_numpy(blen_v / float(M_gr)).to(dev).view(N_gvis, 1, 1)
    bw_t = torch.from_numpy(bwid_v).to(dev)
    yaw_t = torch.from_numpy(byaw_v).to(dev)
    side_t = torch.stack((-torch.sin(yaw_t), torch.cos(yaw_t), torch.zeros_like(yaw_t)), dim=-1)
    nx_gs, ny_gs = int(gr_hf.shape[1]), int(gr_hf.shape[2])
    fx_r = ((root_t[:, 0] - gr_x0) / max((gr_x1 - gr_x0) / nx_gs, 1e-6)).clamp(0.0, float(nx_gs - 1))
    fy_r = ((root_t[:, 1] - gr_y0) / max((gr_y1 - gr_y0) / ny_gs, 1e-6)).clamp(0.0, float(ny_gs - 1))
    i0_r = torch.floor(fx_r).long()
    j0_r = torch.floor(fy_r).long()
    i1_r = (i0_r + 1).clamp_max(nx_gs - 1)
    j1_r = (j0_r + 1).clamp_max(ny_gs - 1)
    wx_r = fx_r - i0_r.float()
    wy_r = fy_r - j0_r.float()

    def _eval_grass(fi: int) -> torch.Tensor:
        dp = torch.from_numpy(gr_dpsi[fi]).to(dev).repeat(mult_gr, 1, 1)
        sz_t = torch.from_numpy(gr_hf[fi]).to(dev)
        rz = ((1.0 - wx_r) * ((1.0 - wy_r) * sz_t[i0_r, j0_r] + wy_r * sz_t[i0_r, j1_r])
              + wx_r * ((1.0 - wy_r) * sz_t[i1_r, j0_r] + wy_r * sz_t[i1_r, j1_r]))
        psi = torch.cumsum(dp, dim=1)
        phi = torch.linalg.vector_norm(psi, dim=-1).clamp_min(1e-12)
        sinc = torch.where(phi < 1e-3, 1.0 - (phi * phi) / 6.0, torch.sin(phi) / phi)
        tang = torch.stack((sinc * psi[..., 0], sinc * psi[..., 1], torch.cos(phi)), dim=-1)
        p0 = torch.stack((root_t[:, 0], root_t[:, 1], rz - 0.001), dim=-1).unsqueeze(1)
        nodes = torch.cat((p0, p0 + torch.cumsum(tang * l_seg_t, dim=1)), dim=1)
        cols = []
        for m in range(M_gr):
            taper = max(0.18, 1.0 - 0.72 * ((float(m) / float(M_gr)) ** 1.35))
            hw = (0.5 * taper * bw_t).unsqueeze(-1)
            pm = nodes[:, m, :]
            cols.append(pm - hw * side_t)
            cols.append(pm + hw * side_t)
        cols.append(nodes[:, M_gr, :])
        return torch.stack(cols, dim=1).reshape(-1, 3)

    if show_hud:
        # Instantaneous smooth Hann-windowed gait frequency/amp/snake-yaw per frame for HUD
        from plot_rl_terrain_adaptation import _sliding_gait_curves
        hud_freq, hud_amp = _sliding_gait_curves(qten_arr, t_arr, win_s=3.2)
        hud_yaw_rms = np.zeros(T, dtype=np.float32)
        hw_win = max(12, int(round(1.5 * fps)))
        for fi in range(T):
            i_a, i_b = max(0, fi - hw_win), min(T, fi + hw_win)
            hud_yaw_rms[fi] = float(np.sqrt(np.mean(np.square(qyaw_arr[i_a:i_b]))))

        font_title = _load_font([REPO_ROOT / 'assets' / 'fonts' / 'msyhbd.ttc', Path(r'C:\Windows\Fonts\msyhbd.ttc')], 17)
        font_sub = _load_font([REPO_ROOT / 'assets' / 'fonts' / 'msyh.ttc', Path(r'C:\Windows\Fonts\msyh.ttc')], 13)
    else:
        hud_freq = hud_amp = hud_yaw_rms = font_title = font_sub = None

    hf_xy_t = torch.from_numpy(hf_xy).to(dev)
    deform_t = torch.zeros((1, V_tot, 3), device=dev, dtype=torch.float32)
    body_t = torch.zeros((1, n_bodies, 7), device=dev, dtype=torch.float32)

    # 1. Hero 1280x720 Closeup near the wide Soil -> Gravel boundary inside live corridor
    hero_p = out_dir / 'multiterrain_rl_hero.png'
    in_corr = (x_610[:, :n_plates, 1].min(axis=1) >= gy0 + 0.12) & (x_610[:, :n_plates, 1].max(axis=1) <= gy1 - 0.12)
    cands = np.flatnonzero((np.abs(xcom_arr - xb2) <= 0.30) & in_corr)
    if len(cands) == 0:
        cands = np.flatnonzero(np.abs(xcom_arr - xb2) <= 0.25)
    if len(cands) > 0:
        fi_h = int(cands[int(np.argmax(np.abs(qyaw_arr[cands]).mean(axis=1)))])
    else:
        i0_h, i1_h = max(0, int(round(0.40 * (T - 1)))), min(T, int(round(0.65 * (T - 1))) + 1)
        fi_h = i0_h + int(np.argmax(np.abs(qyaw_arr[i0_h:i1_h]).mean(axis=1)))
    cfg_h = PbrCameraCfg(
        width=1280, height=720, fov_y_deg=37.0, supersample=2,
        shadow_samples=4, ao_samples=6, ao_radius=0.14, sun_angular_deg=2.2,
        sun_azimuth_deg=114.0, sun_elevation_deg=25.0,
        sun_intensity=3.45, sun_color=(1.0, 0.92, 0.78),
        fill_intensity=0.18, fill_color=(0.72, 0.80, 0.95),
        ambient_scale=0.50, exposure=1.02, fog_density=0.002,
    )
    cam_h = _make_pbr_camera(
        renderer,
        cfg_h, link_vis, mesh_visuals=mesh_vis + static_meshes,
        deformable_mesh=deform_spec, texture_atlas=atlas, hdri=hdri, world=world, batch=1, device=dev,
    )
    xr_h = x_610[fi_h]
    rsetup['fill_body_t'](body_t, xr_h, fi_h)
    deform_t[0, :V_rib].copy_(torch.from_numpy(rsetup['eval_ribs'](xr_h, fi_h)))
    deform_t[0, V_rib:V_rib + V_hf, :2].copy_(hf_xy_t)
    deform_t[0, V_rib:V_rib + V_hf, 2].copy_(torch.from_numpy((hf_base_z + w_edge_hf * ss_hf[fi_h]).reshape(-1)).to(dev))
    deform_t[0, V_rib + V_hf:V_rib + V_hf + V_stones].copy_(_eval_stones(fi_h))
    deform_t[0, V_rib + V_hf + V_stones:].copy_(_eval_grass(fi_h))
    if cam_h._def_uvs is not None:
        uv_h = _compute_continuous_surface_uvs(gx_hf, gy_hf, xb1, xb2, xb3, w_edge_hf * ss_hf[fi_h])
        cam_h._def_uvs[V_rib:V_rib + V_hf].copy_(torch.from_numpy(uv_h).to(dev))
    eye_h, tgt_h, _ = _front34_camera_pose(xr_h, 0.0, -1.0, mode='closeup', n_plates=n_plates, is_v2=True)
    cam_h.render(body_t, look_at_pose(eye_h, tgt_h, device=dev).reshape(1, 7), deform_verts=deform_t)
    rgb_h = _grab_rgb_u8(cam_h).copy()
    if show_hud:
        assert hud_freq is not None and hud_amp is not None and hud_yaw_rms is not None
        rgb_h = _overlay_chinese_hud(
            rgb_h,
            float(t_arr[fi_h]), float(xcom_arr[0] - xcom_arr[fi_h]) * 100.0,
            float(vx_arr[fi_h]) * 100.0, float(hud_freq[fi_h]), float(hud_amp[fi_h]),
            float(hud_yaw_rms[fi_h]), int(tid_arr[fi_h]), font_title, font_sub,
        )
    Image.fromarray(rgb_h, mode='RGB').save(hero_p)
    _close_camera(cam_h)
    del cam_h
    torch.cuda.empty_cache()

    dur_tag = int(round(float(t_arr[-1])))
    mp4_p = out_dir / f'multiterrain_rl_traversal_{dur_tag}s.mp4'
    kf_p = out_dir / 'multiterrain_rl_keyframes.png'

    if not hero_only:
        vw, vh = 960, 540
        cfg_v = PbrCameraCfg(
            width=vw, height=vh, fov_y_deg=38.0, supersample=2,
            shadow_samples=4, ao_samples=6, ao_radius=0.14, sun_angular_deg=2.2,
            sun_azimuth_deg=114.0, sun_elevation_deg=25.0,
            sun_intensity=3.45, sun_color=(1.0, 0.92, 0.78),
            fill_intensity=0.18, fill_color=(0.72, 0.80, 0.95),
            ambient_scale=0.50, exposure=1.02, fog_density=0.002,
        )
        cam_v = _make_pbr_camera(
            renderer,
            cfg_v, link_vis, mesh_visuals=mesh_vis + static_meshes,
            deformable_mesh=deform_spec, texture_atlas=atlas, hdri=hdri, world=world, batch=1, device=dev,
        )
        proc = _open_ffmpeg_writer(mp4_p, vw, vh, fps)
        key_indices = set(np.linspace(0, max(T - 1, 0), 8, dtype=int).tolist())
        keyframes: list[np.ndarray] = []
        look_smooth = None

        for fi in range(T):
            xr = x_610[fi]
            rsetup['fill_body_t'](body_t, xr, fi)
            deform_t[0, :V_rib].copy_(torch.from_numpy(rsetup['eval_ribs'](xr, fi)))
            deform_t[0, V_rib:V_rib + V_hf, :2].copy_(hf_xy_t)
            deform_t[0, V_rib:V_rib + V_hf, 2].copy_(torch.from_numpy((hf_base_z + w_edge_hf * ss_hf[fi]).reshape(-1)).to(dev))
            deform_t[0, V_rib + V_hf:V_rib + V_hf + V_stones].copy_(_eval_stones(fi))
            deform_t[0, V_rib + V_hf + V_stones:].copy_(_eval_grass(fi))
            if cam_v._def_uvs is not None:
                uv_f = _compute_continuous_surface_uvs(gx_hf, gy_hf, xb1, xb2, xb3, w_edge_hf * ss_hf[fi])
                cam_v._def_uvs[V_rib:V_rib + V_hf].copy_(torch.from_numpy(uv_f).to(dev))
            eye, tgt_t, look_smooth = _front34_camera_pose(xr, 0.0, -1.0, mode='video', look_prev=look_smooth, n_plates=n_plates, is_v2=True)
            cam_v.render(body_t, look_at_pose(eye, tgt_t, device=dev).reshape(1, 7), deform_verts=deform_t)
            rgb = _grab_rgb_u8(cam_v).copy()
            if show_hud:
                assert hud_freq is not None and hud_amp is not None and hud_yaw_rms is not None
                rgb = _overlay_chinese_hud(
                    rgb,
                    float(t_arr[fi]), float(xcom_arr[0] - xcom_arr[fi]) * 100.0,
                    float(vx_arr[fi]) * 100.0, float(hud_freq[fi]), float(hud_amp[fi]),
                    float(hud_yaw_rms[fi]), int(tid_arr[fi]), font_title, font_sub,
                )
            assert proc.stdin is not None
            proc.stdin.write(rgb.tobytes())
            if fi in key_indices:
                keyframes.append(rgb.copy())

        assert proc.stdin is not None
        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f'ffmpeg failed for multiterrain_rl: rc={rc}')
        _save_keyframe_strip(keyframes, kf_p, cols=4)
        _close_camera(cam_v)
        del cam_v
        torch.cuda.empty_cache()

    for p in (hero_p, kf_p):
        if p.is_file() and sys.platform == 'win32':
            DEFAULT_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, DEFAULT_ARTIFACT_DIR / p.name)

    return {'hero': str(hero_p), 'mp4': str(mp4_p), 'keyframes': str(kf_p)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--traj-npz', type=str, default='runs/demos/rl_multiterrain/v2_rl_traversal_traj.npz')
    ap.add_argument('--out-dir', type=str, default='runs/demos/rl_multiterrain')
    ap.add_argument('--hero-only', action='store_true')
    ap.add_argument('--hud', action='store_true')
    ap.add_argument('--device', type=str, default='cuda')
    ap.add_argument('--renderer', choices=('auto', 'gl', 'cuda'), default='auto')
    args = ap.parse_args()
    render_multiterrain_rl_video(
        Path(args.traj_npz),
        out_dir=Path(args.out_dir),
        hero_only=args.hero_only,
        show_hud=args.hud,
        device=args.device,
        renderer=args.renderer,
    )


if __name__ == '__main__':
    main()
