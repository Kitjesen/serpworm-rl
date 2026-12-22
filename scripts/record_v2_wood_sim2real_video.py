"""Render a 32.0 s OpenGL 4.6 PBR studio wood-board showcase video for ``integrated_head_v2`` (2026-12-04).

Renders the authentic 6-segment, 12-plate, 48-ribbon, 12-wheel + twin CY-15A caster PA12 LiDAR
robot running pure open-loop wood-board dynamics (zero replay), overlaid against the held-out
real 5-segment optical marker ghost & trails with a synchronized XY + mid-body gyro console.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / 'src'))
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from flexgraph.engine.integrated_head_v2 import V2_MESH_DIR, _load_v2_assets
from flexgraph.render import create_pbr_camera
from flexgraph.render.mesh_textures import (
    PbrTextureSet,
    TextureAtlas,
    TriangleMeshAsset,
    _height_to_normal,
    make_beveled_box_mesh,
    make_matte_rubber_texture,
    make_outdoor_daylight_hdri,
)
from flexgraph.render.pbr_camera_gpu import (
    DeformableMeshSpec,
    LinkVisualSpec,
    MeshVisualSpec,
    PbrCameraCfg,
    PbrMaterial,
    look_at_pose,
)
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from record_4terrain_interaction import (
    _AsyncVideoWriter,
    _close_camera,
    _grab_rgb_u8,
    _make_robot_visuals_and_deform_setup,
    make_anodized_black_plate_texture,
)
from record_v5_wood_sim2real_video import (
    _configure_cjk_mpl,
    _hex_to_rgb,
    _load_pil_font,
    aligned_to_world_xy,
    load_rep_5point_aligned,
)
from serpworm.physics.gpu_core import GPUCore
from serpworm.sim2real.dataset import (
    ENV_DT,
    GAIT_COLORS,
    GAIT_FREQ_HZ,
    GAIT_ORDER,
    load_real_dataset_v5,
    resolve_dataset_zip,
)
from serpworm.sim2real.dynamics import FIXED_TAU_S
from serpworm.sim2real.dynamics_v2 import (
    V2_ELS,
    V2_IMU_PLATE_OFFSET,
    V2_MARKER_PLATE_OFFSET,
    V2_SIM_DT,
    V2_SUBSTEPS_PER_FRAME,
    _BusServoChainV2,
    _apply_v2_uniform_params,
    _reset_v2_core_state,
    build_v2_openloop_command_params,
    compute_v2_wheel_poses,
    configure_v2_wood_core,
    make_v2_wood_base_hw,
)

V2_DIR = REPO_ROOT / 'runs' / 'v2_wood_sim2real'
REPORT_PATH = V2_DIR / 'calibration_report_v2_wood.json'
DS_CACHE_PATH = REPO_ROOT / 'runs' / 'real5seg_sim2real_v5' / 'dataset_cache_v5.npz'
MC_CACHE_PATH = V2_DIR / 'mc_rollout_cache_v2_wood.npz'
OUT_MP4 = V2_DIR / 'v2_pa12_wood_sim2real_4gait_showcase.mp4'
OUT_KEYFRAMES = V2_DIR / 'v2_pa12_wood_video_keyframes.png'
_env_art = os.environ.get('SERPWORM_ARTIFACT_DIR', '').strip()
ARTIFACT_DIR: Path | None = Path(_env_art) if _env_art else None

VID_W = 1280
SCENE_H = 620
PANEL_H = 260
TOTAL_H = SCENE_H + PANEL_H  # 880
FPS = 25
FRAME_STRIDE = 4  # 100 Hz / 4 = 25 fps real-time
ACTIVE_S = 8.0
ACTIVE_ENV_FRAMES = int(round(ACTIVE_S / ENV_DT))  # 800
WARMUP_ENV_FRAMES = int(round(1.0 / ENV_DT))       # 100
N_VID_PER_GAIT = ACTIVE_ENV_FRAMES // FRAME_STRIDE  # 200 -> 32.0 s total
MAX_TRAIL_SEGS = N_VID_PER_GAIT - 1                 # 199

GAIT_TITLE_ZH = {
    'F30': '直线 30° · 跨日留出',
    'F40': '直线 40° · 时序留出',
    'L30': '左转 30° · 时序留出',
    'R30': '右转 30° · 零样本镜像',
}
GAIT_SHORT_ZH = {
    'F30': '直线 30°',
    'F40': '直线 40°',
    'L30': '左转 30°',
    'R30': '右转 30°',
}
SIM_BAND_U = {
    'F30': 0.51,   # blue #1F6FEB
    'F40': 0.66,   # teal #0D9488
    'L30': 0.81,   # burnt orange #C2410C
    'R30': 0.94,   # crimson #DC2626
}


def make_birch_wood_texture(size: int = 1024) -> PbrTextureSet:
    """Warm laboratory birch/plywood surface matching the real 81-trial wood board."""
    rng = np.random.default_rng(20261204)
    y = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)[None, :]
    warp = (
        0.022 * np.sin(2.0 * math.pi * (x * 1.0 + 0.14))
        + 0.010 * np.sin(2.0 * math.pi * (x * 2.0 + 0.42))
        + 0.005 * np.cos(2.0 * math.pi * (y * 3.0))
    )
    g1 = np.sin(2.0 * math.pi * ((y + warp) * 16.0))
    g2 = np.sin(2.0 * math.pi * ((y + 0.6 * warp) * 41.0 + 1.1))
    g3 = np.sin(2.0 * math.pi * ((y + 0.3 * warp) * 95.0 + 2.3))
    grain = 0.50 * g1 + 0.32 * g2 + 0.18 * g3
    band = 0.5 + 0.5 * np.sin(2.0 * math.pi * y * 2.0)
    fine = rng.normal(0.0, 1.0, (size, size)).astype(np.float32)
    fine_s = 0.50 * fine + 0.25 * np.roll(fine, 1, axis=1) + 0.25 * np.roll(fine, -1, axis=1)
    seam = np.exp(-((np.minimum(y, 1.0 - y) * size) ** 2) / 2.2) + np.exp(-(((y - 0.5) * size) ** 2) / 2.2)

    # Linear-space warm birch albedo
    base = np.array([0.48, 0.33, 0.18], dtype=np.float32)[None, None, :]
    delta = np.array([0.075, 0.056, 0.036], dtype=np.float32)[None, None, :]
    albedo = base + (0.45 * grain + 0.22 * (band - 0.5) + 0.14 * fine_s)[..., None] * delta
    albedo -= (0.10 * seam)[..., None]
    albedo = np.clip(albedo, 0.04, 0.90).astype(np.float32)
    rough = np.clip(0.50 + 0.07 * (0.5 - grain) + 0.12 * seam, 0.38, 0.78).astype(np.float32)
    metal = np.zeros((size, size), dtype=np.float32)
    height = 0.18 * grain + 0.06 * fine_s - 0.45 * seam
    normal = _height_to_normal(height, strength=0.45)
    return PbrTextureSet(name='lab_birch_wood', albedo=albedo, roughness=rough, normal=normal, metallic=metal)


def make_v2_ribbon_and_trail_texture(size: int = 512) -> PbrTextureSet:
    """7-band deformable texture: braided cable, 65Mn steel, amber real, and 4 gait sim colors."""
    u = (np.arange(size, dtype=np.float32) + 0.5) / float(size)
    v = (np.arange(size, dtype=np.float32) + 0.5) / float(size)
    uu, vv = np.meshgrid(u, v, indexing='xy')

    albedo = np.zeros((size, size, 3), dtype=np.float32)
    rough = np.full((size, size), 0.34, dtype=np.float32)
    metal = np.zeros((size, size), dtype=np.float32)
    height = np.zeros((size, size), dtype=np.float32)

    # Band 0: braided silver tendon cable
    m0 = uu < 0.075
    braid = 0.5 + 0.5 * np.sin((uu * 90.0 + vv * 90.0) * math.pi)
    albedo[m0] = np.stack([0.66 + 0.14 * braid[m0], 0.70 + 0.14 * braid[m0], 0.76 + 0.14 * braid[m0]], axis=-1)
    rough[m0] = 0.34
    metal[m0] = 0.48

    # Band 1: tempered dark gunmetal 65Mn spring-steel ribbons (clean metallic glint on warm birch!)
    m1 = (uu >= 0.075) & (uu < 0.265)
    streak = 0.90 + 0.12 * np.sin(vv * 40.0 * math.pi)
    albedo[m1] = np.stack([0.075 * streak[m1], 0.082 * streak[m1], 0.098 * streak[m1]], axis=-1)
    rough[m1] = 0.22
    metal[m1] = 0.88

    # Linear colors for vivid non-metallic ground/marker ribbons (sRGB -> linear approx)
    bands = [
        (0.28, 0.43, (0.88, 0.34, 0.01)),  # Band 2: amber gold #F59E0B (real markers & trail)
        (0.45, 0.57, (0.015, 0.16, 0.82)), # Band 3: F30 blue #1F6FEB
        (0.60, 0.72, (0.005, 0.29, 0.24)), # Band 4: F40 teal #0D9488
        (0.75, 0.87, (0.20, 0.04, 0.85)),  # Band 5: L30 vivid violet #7C3AED (high contrast vs amber)
        (0.89, 1.01, (0.68, 0.02, 0.02)),  # Band 6: R30 crimson #DC2626
    ]
    for lo_u, hi_u, rgb_lin in bands:
        mk = (uu >= lo_u) & (uu < hi_u)
        albedo[mk] = rgb_lin
        rough[mk] = 0.42
        metal[mk] = 0.0

    normal = _height_to_normal(height, strength=0.25)
    return PbrTextureSet(name='v2_ribbon_trails', albedo=albedo, roughness=rough, normal=normal, metallic=metal)


def _make_wood_floor_mesh(x0: float = -6.0, x1: float = 2.0, y0: float = -3.2, y1: float = 3.2, tile_m: float = 0.75) -> TriangleMeshAsset:
    verts = np.array([
        [x0, y0, 0.0],
        [x1, y0, 0.0],
        [x1, y1, 0.0],
        [x0, y1, 0.0],
    ], dtype=np.float32)
    norms = np.array([[0.0, 0.0, 1.0]] * 4, dtype=np.float32)
    uvs = np.array([
        [x0 / tile_m, y0 / tile_m],
        [x1 / tile_m, y0 / tile_m],
        [x1 / tile_m, y1 / tile_m],
        [x0 / tile_m, y1 / tile_m],
    ], dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return TriangleMeshAsset(name='wood_floor', vertices=verts, faces=faces, normals=norms, uvs=uvs)


def _build_overlay_topology(v_rib: int) -> tuple[np.ndarray, np.ndarray, int, dict[str, slice]]:
    """Append 5 drop lines + 4 spine segments + real/sim ground trail ribbon quads to deformable mesh."""
    n_drop = 5
    n_spine = 4
    n_quads = n_drop + n_spine + 2 * MAX_TRAIL_SEGS
    v_extra = 4 * n_quads
    faces = np.empty((2 * n_quads, 3), dtype=np.int32)
    uvs = np.empty((v_extra, 2), dtype=np.float32)

    q_drop = slice(0, n_drop)
    q_spine = slice(n_drop, n_drop + n_spine)
    q_real = slice(n_drop + n_spine, n_drop + n_spine + MAX_TRAIL_SEGS)
    q_sim = slice(n_drop + n_spine + MAX_TRAIL_SEGS, n_quads)

    for q in range(n_quads):
        vb = v_rib + 4 * q
        faces[2 * q] = (vb, vb + 1, vb + 2)
        faces[2 * q + 1] = (vb, vb + 2, vb + 3)
        u_val = 0.35 if q < q_sim.start else SIM_BAND_U['F30']
        uvs[4 * q:4 * q + 4, 0] = u_val
        uvs[4 * q:4 * q + 4, 1] = 0.5

    slices = {
        'drop': slice(v_rib + 4 * q_drop.start, v_rib + 4 * q_drop.stop),
        'spine': slice(v_rib + 4 * q_spine.start, v_rib + 4 * q_spine.stop),
        'real_trail': slice(v_rib + 4 * q_real.start, v_rib + 4 * q_real.stop),
        'sim_trail': slice(v_rib + 4 * q_sim.start, v_rib + 4 * q_sim.stop),
    }
    return faces, uvs, v_extra, slices


def _write_ribbon_quads_xy(
    out: np.ndarray,
    a_xy: np.ndarray,  # [K, 2]
    b_xy: np.ndarray,  # [K, 2]
    z: float,
    half_w: float,
) -> None:
    d = b_xy - a_xy
    ln = np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-6)
    nx = -d[:, 1:2] / ln * half_w
    ny = d[:, 0:1] / ln * half_w
    n_vec = np.concatenate((nx, ny), axis=-1)
    k = a_xy.shape[0]
    out[:4 * k:4, :2] = a_xy - n_vec
    out[1:4 * k:4, :2] = a_xy + n_vec
    out[2:4 * k:4, :2] = b_xy + n_vec
    out[3:4 * k:4, :2] = b_xy - n_vec
    out[:4 * k, 2] = z


def _fill_overlay_verts(
    dst: np.ndarray,
    v_rib: int,
    slices: dict[str, slice],
    real_pts_w: np.ndarray,      # [5, 2]
    real_trail_w: np.ndarray,    # [L, 2]
    sim_trail_w: np.ndarray,     # [L, 2]
) -> None:
    z_mk = 0.178
    # 5 vertical amber drop-line ribbons (facing camera X/Y cross)
    drop_buf = dst[slices['drop']]
    for s in range(5):
        px, py = float(real_pts_w[s, 0]), float(real_pts_w[s, 1])
        hw = 0.0018
        drop_buf[4 * s:4 * s + 4] = np.array([
            [px - hw, py + hw, 0.002],
            [px + hw, py - hw, 0.002],
            [px + hw, py - hw, z_mk],
            [px - hw, py + hw, z_mk],
        ], dtype=np.float32)

    # 4 amber spine ribbons connecting S1..S5 markers
    _write_ribbon_quads_xy(dst[slices['spine']], real_pts_w[:-1], real_pts_w[1:], z_mk, 0.0055)

    # Real & sim wood-board COM trail ribbons (park unused segments below floor z=-0.05)
    for key, pts, z_h in (('real_trail', real_trail_w, 0.0026), ('sim_trail', sim_trail_w, 0.0038)):
        buf = dst[slices[key]]
        buf.fill(-0.05)
        buf[:, :2] = 0.0
        n_seg = min(MAX_TRAIL_SEGS, max(0, len(pts) - 1))
        if n_seg > 0:
            _write_ribbon_quads_xy(buf[:4 * n_seg], pts[:n_seg], pts[1:n_seg + 1], z_h, 0.0068)


def rollout_v2_wood_4gait_full(report: dict[str, Any]) -> dict[str, Any]:
    """Run batched FP64 GPUCore (count=6, B=4, dt=0.0005, els=8) on calibrated ``integrated_head_v2``."""
    t0 = time.perf_counter()
    manifest, _ = _load_v2_assets()
    x_nom = np.asarray(report['calibrated_params']['params15'], dtype=np.float64)
    hw = make_v2_wood_base_hw(
        wheel_mu=float(x_nom[0]),
        wheel_mu_lat_ratio=float(x_nom[1]),
        wheel_rolling=float(x_nom[2]),
        wheel_clutch_drag_nm=float(x_nom[3]),
        wheel_patch_radius_m=float(x_nom[4]),
        yaw_kp=float(x_nom[5]),
        yaw_kd=float(x_nom[6]),
        yaw_torque_limit_nm=float(x_nom[7]),
        yaw_speed_limit_rad_s=float(x_nom[8]),
        servo_neutral_deg=float(x_nom[9]),
        manifest=manifest,
    )
    core = GPUCore(
        count=6, batch=4, dt=V2_SIM_DT, device='cuda', dtype=torch.float64,
        ground_contact=True, plate_solver='fused_cuda', inputs_dir=V2_MESH_DIR,
        hardware=hw, elements_per_strip=V2_ELS,
    )
    configure_v2_wood_core(core, manifest, hw)
    _reset_v2_core_state(core, math.radians(float(x_nom[9])))
    _apply_v2_uniform_params(core, np.repeat(x_nom[None, :], 4, axis=0), wave_amp=0.0, slope_y=0.0)
    core.wheel_pivot_mu = float(x_nom[0])
    core.advance_steps(int(round(0.25 / V2_SIM_DT)))

    rest_nodes = core.rest[0].detach().cpu().numpy().copy()
    P_rest = core.x[:, V2_MARKER_PLATE_OFFSET:12:2, :2].cpu().numpy()
    strip_nodes = core.nodes.cpu().numpy().copy()
    transforms = core.transforms.cpu().numpy().copy()
    mounts = core.mounts.cpu().numpy().copy()
    anchors = core.anchors.cpu().numpy().copy()
    guides = core.guides.cpu().numpy().copy()

    amp_deg = np.zeros((4, 5), dtype=np.float64)
    bias_deg = np.zeros((4, 5), dtype=np.float64)
    for gi, g in enumerate(GAIT_ORDER):
        cmd = build_v2_openloop_command_params(
            g, float(x_nom[11]), float(x_nom[12]), float(x_nom[13]), float(x_nom[14]),
        )
        amp_deg[gi] = cmd['amp_deg']
        bias_deg[gi] = cmd['bias5_deg']
    dphi = np.array([0.0, 60.0, 120.0, 180.0, 240.0], dtype=np.float64)[None, :]
    amp_t = torch.deg2rad(torch.as_tensor(amp_deg, device=core.device, dtype=core.dtype))
    phi_t = torch.deg2rad(torch.as_tensor(float(x_nom[10]) + dphi, device=core.device, dtype=core.dtype))
    bias_t = torch.deg2rad(torch.as_tensor(bias_deg, device=core.device, dtype=core.dtype))

    servo = _BusServoChainV2(4, core.device, core.dtype, core.yaw_kp, core.yaw_kd, tau_s=FIXED_TAU_S)
    w = 2.0 * math.pi * GAIT_FREQ_HZ
    X_rec, WZ_rec, SV_rec = [], [], []
    for k in range(WARMUP_ENV_FRAMES + ACTIVE_ENV_FRAMES):
        core.yaw.copy_(servo.step(amp_t * torch.sin(w * (k * ENV_DT) + phi_t) + bias_t))
        core.advance_steps(V2_SUBSTEPS_PER_FRAME)
        if k >= WARMUP_ENV_FRAMES:
            X_rec.append(core.x.cpu().numpy())
            WZ_rec.append(core.v[:, V2_IMU_PLATE_OFFSET:12:2, 5].cpu().numpy())
            SV_rec.append(core.servo.cpu().numpy())

    del core
    torch.cuda.empty_cache()

    X_act = np.stack(X_rec, axis=0)   # [800, 4, D, 7]
    WZ_act = np.stack(WZ_rec, axis=0) # [800, 4, 6]
    SV_act = np.stack(SV_rec, axis=0) # [800, 4, 12]
    wheel_poses = compute_v2_wheel_poses(X_act, rest_nodes, strip_nodes, manifest)

    L_rest = -(P_rest[:, 1:, :] - P_rest[:, :-1, :])
    hdg_rest = np.arctan2(L_rest[..., 1], L_rest[..., 0]).mean(axis=1)
    P_act = X_act[:, :, V2_MARKER_PLATE_OFFSET:12:2, :2]
    com_act = P_act.mean(axis=2)
    com0 = com_act[0]

    sim_al = np.empty_like(com_act)
    com_rt = np.empty_like(com_act)
    for gi in range(4):
        h0 = float(hdg_rest[gi])
        x0, y0 = float(com0[gi, 0]), float(com0[gi, 1])
        xr = -(com_act[:, gi, 0] - x0)
        yr = -(com_act[:, gi, 1] - y0)
        cn, sn = math.cos(-h0), math.sin(-h0)
        cp, sp = math.cos(h0), math.sin(h0)
        xa = cn * xr - sn * yr
        ya = sn * xr + cn * yr
        sim_al[:, gi, 0] = xa
        sim_al[:, gi, 1] = ya
        com_rt[:, gi, 0] = x0 - (cp * xa - sp * ya)
        com_rt[:, gi, 1] = y0 - (sp * xa + cp * ya)
    rt_err = float(np.max(np.abs(com_rt - com_act)))
    assert rt_err < 1e-11, f'Coordinate roundtrip failed: {rt_err:.3e} m'

    print(f'[V2 Video] FP64 6-seg rollout done in {time.perf_counter() - t0:.1f}s (roundtrip {rt_err:.2e} m)', flush=True)
    return {
        'x_act': X_act,
        'wheel_poses': wheel_poses,
        'servo_angles': SV_act,
        'wz_s3': WZ_act[:, :, 2],
        'hdg_rest': hdg_rest,
        'com0': com0,
        'sim_al': sim_al,
        'strip_nodes': strip_nodes,
        'transforms': transforms,
        'mounts': mounts,
        'anchors': anchors,
        'guides': guides,
    }


def _render_gait_panel_bg(
    g: str,
    data: dict[str, Any],
    mc_z: Any,
    report: dict[str, Any],
    real_rep_com: np.ndarray,
    real_rep_wz: np.ndarray,
    sim_com_al: np.ndarray,
    sim_wz_s3: np.ndarray,
) -> tuple[Image.Image, dict[str, Any]]:
    scale = 2
    dpi = 100 * scale
    fig = plt.figure(figsize=(VID_W / 100.0, PANEL_H / 100.0), dpi=dpi, facecolor='white')
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.38], left=0.055, right=0.980, top=0.83, bottom=0.19, wspace=0.19)

    c = '#7C3AED' if g == 'L30' else GAIT_COLORS[g]
    te_tr = data['gaits'][g]['test_trials']
    mg = report['metrics'][g]
    mc_x = mc_z[f'{g}_mc_x'][:, :ACTIVE_ENV_FRAMES]
    mc_y = mc_z[f'{g}_mc_y'][:, :ACTIVE_ENV_FRAMES]
    mc_w = mc_z[f'{g}_mc_wz_t'][:, :ACTIVE_ENV_FRAMES]
    t_s = np.arange(ACTIVE_ENV_FRAMES, dtype=np.float64) * ENV_DT

    ax_xy = fig.add_subplot(gs[0, 0])
    for tr in te_tr:
        ax_xy.plot(tr['x'][:ACTIVE_ENV_FRAMES], tr['y'][:ACTIVE_ENV_FRAMES], color='#9CA3AF', lw=0.75, alpha=0.45, zorder=1)
    ax_xy.plot(mc_x.mean(axis=0), mc_y.mean(axis=0), color=c, lw=1.2, ls=':', alpha=0.65, zorder=2, label='64次均值')
    ax_xy.plot(real_rep_com[:, 0], real_rep_com[:, 1], color='#F59E0B', lw=1.0, alpha=0.35, zorder=2)
    ax_xy.plot(sim_com_al[:, 0], sim_com_al[:, 1], color=c, lw=1.0, alpha=0.35, zorder=2)
    all_x = np.concatenate([mc_x.ravel(), sim_com_al[:, 0], real_rep_com[:, 0]] + [t['x'][:ACTIVE_ENV_FRAMES] for t in te_tr])
    all_y = np.concatenate([mc_y.ravel(), sim_com_al[:, 1], real_rep_com[:, 1]] + [t['y'][:ACTIVE_ENV_FRAMES] for t in te_tr])
    x0, x1 = float(np.min(all_x)) - 0.12, float(np.max(all_x)) + 0.14
    ym = 0.5 * (float(np.min(all_y)) + float(np.max(all_y)))
    half_y = max(0.38, 0.58 * (float(np.max(all_y)) - float(np.min(all_y))))
    ax_xy.set_xlim(x0, x1)
    ax_xy.set_ylim(ym - half_y, ym + half_y)
    ax_xy.set_xlabel('前向位移 $x$ (m)', fontsize=8.5)
    ax_xy.set_ylabel('横向位移 $y$ (m)', fontsize=8.5)
    ax_xy.set_title(
        f"{GAIT_SHORT_ZH[g]} 平面轨迹（6节PA12 vs 5节实测 · 速度误差 {mg['test_v_err_pct']:.1f}%）",
        fontsize=9.1, fontweight='bold', color='#111827', pad=5,
    )
    ax_xy.grid(True, color='#E5E7EB', lw=0.6)
    ax_xy.tick_params(labelsize=7.5)
    ax_xy.legend(loc='upper left', fontsize=7.0, frameon=True, facecolor='white', framealpha=0.88)

    ax_w = fig.add_subplot(gs[0, 1])
    wm = mc_w.mean(axis=0)
    ws = mc_w.std(axis=0, ddof=1)
    ax_w.fill_between(t_s, wm - 2.0 * ws, wm + 2.0 * ws, color=c, alpha=0.14, zorder=1, label='仿真 ±2σ')
    ax_w.plot(t_s, real_rep_wz[:ACTIVE_ENV_FRAMES], color='#D97706', lw=1.1, alpha=0.55, zorder=2, label='实测参考')
    ax_w.plot(t_s, sim_wz_s3[:ACTIVE_ENV_FRAMES], color=c, lw=1.1, ls='--', alpha=0.65, zorder=3, label='纯开环仿真')
    ymin = float(min(np.min(wm - 2.0 * ws), np.min(real_rep_wz[:ACTIVE_ENV_FRAMES]), np.min(sim_wz_s3[:ACTIVE_ENV_FRAMES])))
    ymax = float(max(np.max(wm + 2.0 * ws), np.max(real_rep_wz[:ACTIVE_ENV_FRAMES]), np.max(sim_wz_s3[:ACTIVE_ENV_FRAMES])))
    pad_w = 0.14 * max(1.0, ymax - ymin)
    ax_w.set_xlim(0.0, ACTIVE_S)
    ax_w.set_ylim(ymin - pad_w, ymax + pad_w)
    ax_w.set_xlabel('时间 $t$ (s)', fontsize=8.5)
    ax_w.set_ylabel('中间节角速度 (rad/s)', fontsize=8.5)
    wf = mg['wave_all_test']
    ax_w.set_title(
        f"中间节角速度同步曲线（相关 $r$={wf['wz_r_mean']:.3f} · 三次谐波 {mg['real_test_w3_S3_mean']:.2f} / {mg['mc_w3_S3_mean']:.2f}）",
        fontsize=9.1, fontweight='bold', color='#111827', pad=5,
    )
    ax_w.grid(True, color='#E5E7EB', lw=0.6)
    ax_w.tick_params(labelsize=7.5)
    ax_w.legend(loc='upper right', ncol=3, fontsize=7.0, frameon=True, facecolor='white', framealpha=0.88)

    fig.canvas.draw()
    fig_h_px = fig.canvas.get_width_height()[1]

    def _make_mapper(ax: plt.Axes) -> tuple[float, float, float, float, float, float]:
        p0 = ax.transData.transform((0.0, 0.0))
        p1 = ax.transData.transform((1.0, 1.0))
        sx = (p1[0] - p0[0]) / scale
        bx = p0[0] / scale
        sy = ((fig_h_px - p1[1]) - (fig_h_px - p0[1])) / scale
        by = (fig_h_px - p0[1]) / scale
        bbox = ax.get_window_extent()
        return sx, bx, sy, by, (fig_h_px - bbox.y1) / scale, (fig_h_px - bbox.y0) / scale

    mappers = {'xy': _make_mapper(ax_xy), 'w': _make_mapper(ax_w)}
    buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return Image.fromarray(buf).resize((VID_W, PANEL_H), resample=Image.Resampling.LANCZOS), mappers


def _draw_panel_overlay(
    bg_img: Image.Image,
    mappers: dict[str, Any],
    env_idx: int,
    real_com: np.ndarray,
    sim_com: np.ndarray,
    real_wz: np.ndarray,
    sim_wz: np.ndarray,
    sim_rgb: tuple[int, int, int],
) -> np.ndarray:
    im = bg_img.copy()
    dr = ImageDraw.Draw(im, 'RGBA')
    sx, bx, sy, by, _, _ = mappers['xy']
    r_pts = [(sx * float(x) + bx, sy * float(y) + by) for x, y in real_com[:env_idx + 1:2]]
    s_pts = [(sx * float(x) + bx, sy * float(y) + by) for x, y in sim_com[:env_idx + 1:2]]
    if len(r_pts) >= 2:
        dr.line(r_pts, fill=(217, 119, 6, 235), width=3)
    if len(s_pts) >= 2:
        dr.line(s_pts, fill=(*sim_rgb, 245), width=3)
    rx, ry = sx * float(real_com[env_idx, 0]) + bx, sy * float(real_com[env_idx, 1]) + by
    px, py = sx * float(sim_com[env_idx, 0]) + bx, sy * float(sim_com[env_idx, 1]) + by
    dr.ellipse((rx - 5, ry - 5, rx + 5, ry + 5), fill=(245, 158, 11, 255), outline=(255, 255, 255, 255), width=2)
    dr.ellipse((px - 5, py - 5, px + 5, py + 5), fill=(*sim_rgb, 255), outline=(255, 255, 255, 255), width=2)

    wsx, wbx, wsy, wby, wy_top, wy_bot = mappers['w']
    cx = wsx * (env_idx * ENV_DT) + wbx
    dr.line([(cx, wy_top), (cx, wy_bot)], fill=(17, 24, 39, 150), width=2)
    ry_w = wsy * float(real_wz[env_idx]) + wby
    sy_w = wsy * float(sim_wz[env_idx]) + wby
    dr.ellipse((cx - 4.5, ry_w - 4.5, cx + 4.5, ry_w + 4.5), fill=(245, 158, 11, 255), outline=(255, 255, 255, 255), width=2)
    dr.ellipse((cx - 4.5, sy_w - 4.5, cx + 4.5, sy_w + 4.5), fill=(*sim_rgb, 255), outline=(255, 255, 255, 255), width=2)
    return np.asarray(im)


def _draw_scene_hud(
    rgb: np.ndarray,
    g: str,
    t_cur: float,
    v_nom: float,
    yr_nom: float,
    accent_rgb: tuple[int, int, int],
    font_title: ImageFont.FreeTypeFont,
    font_meta: ImageFont.FreeTypeFont,
) -> np.ndarray:
    im = Image.fromarray(rgb)
    dr = ImageDraw.Draw(im, 'RGBA')
    dr.rounded_rectangle((18, 16, 486, 84), radius=10, fill=(255, 255, 255, 224), outline=(209, 213, 219, 225), width=1)
    dr.rounded_rectangle((28, 28, 34, 72), radius=3, fill=(*accent_rgb, 255))
    dr.text((46, 22), GAIT_TITLE_ZH[g], fill=(17, 24, 39, 255), font=font_title)
    dr.text((46, 52), f'六节一体头架  |  {t_cur:04.1f} s  |  速度 {v_nom:.3f} m/s  |  偏航 {yr_nom:+.2f} °/s', fill=(55, 65, 81, 255), font=font_meta)

    dr.rounded_rectangle((954, 16, 1262, 74), radius=10, fill=(255, 255, 255, 224), outline=(209, 213, 219, 225), width=1)
    dr.ellipse((970, 29, 982, 41), fill=(31, 41, 55, 255), outline=(107, 114, 128, 255), width=1)
    dr.text((990, 25), '六节样机：开环仿真', fill=(17, 24, 39, 255), font=font_meta)
    dr.ellipse((970, 50, 982, 62), fill=(245, 158, 11, 255), outline=(146, 64, 14, 255), width=1)
    dr.text((990, 46), '琥珀标点：五节实测参考', fill=(17, 24, 39, 255), font=font_meta)
    return np.asarray(im)


def main() -> None:
    t_all = time.perf_counter()
    _configure_cjk_mpl()
    report = json.loads(REPORT_PATH.read_text(encoding='utf-8'))
    data = load_real_dataset_v5(cache_path=DS_CACHE_PATH)
    mc_z = np.load(MC_CACHE_PATH, allow_pickle=False)
    rep_ids = {g: data['gaits'][g]['rep']['id'] for g in GAIT_ORDER}
    print(f'[V2 Video] held-out rep trials: {rep_ids}', flush=True)

    real_5pt_al = load_rep_5point_aligned(resolve_dataset_zip(), rep_ids)
    sim = rollout_v2_wood_4gait_full(report)
    start_head_x = float(sim['x_act'][0, 0, 11, 0])

    # Build OpenGL 4.6 Core PBR scene with authentic Dec-4 integrated_head_v2 CAD STLs
    wood_tex = make_birch_wood_texture(size=1024)
    rib_tex = make_v2_ribbon_and_trail_texture(size=512)
    atlas = TextureAtlas(
        textures=[
            make_anodized_black_plate_texture(size=1024),
            make_matte_rubber_texture(size=1024),
            wood_tex,
            rib_tex,
        ],
        tex_size=1024,
    )
    tid_wood = atlas.texture_id(wood_tex.name)
    tid_rib = atlas.texture_id(rib_tex.name)
    wood_mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.0, roughness=0.52).with_texture(
        tid_wood, uv_scale=(1.0, 1.0), normal_strength=0.45,
    )
    rib_mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.0, roughness=0.32).with_texture(
        tid_rib, uv_scale=(1.0, 1.0), normal_strength=0.25,
    )
    m_amber_sphere = PbrMaterial((0.92, 0.36, 0.02), metallic=0.08, roughness=0.22, emissive=0.25)
    m_start_line = PbrMaterial((0.68, 0.04, 0.04), metallic=0.0, roughness=0.50)
    m_tick = PbrMaterial((0.14, 0.09, 0.05), metallic=0.0, roughness=0.68)

    # Static warm birch wood board + flush crimson start line + 0.5 m tick marks
    static_meshes = [
        MeshVisualSpec.static(_make_wood_floor_mesh(), wood_mat, seg_id=0),
        MeshVisualSpec.static(
            make_beveled_box_mesh((0.005, 2.8, 0.0007), bevel=0.0003, segments=1),
            m_start_line,
            world_pos=(start_head_x, 0.0, 0.0006),
            seg_id=0,
        ),
    ]
    for k in range(1, 9):
        static_meshes.append(
            MeshVisualSpec.static(
                make_beveled_box_mesh((0.0032 if k % 2 == 0 else 0.0020, 2.8, 0.0005), bevel=0.0002, segments=1),
                m_tick,
                world_pos=(start_head_x - 0.5 * k, 0.0, 0.0004),
                seg_id=0,
            )
        )

    dev = torch.device('cuda')
    hdri = make_outdoor_daylight_hdri(
        width=256, height=128, sun_azimuth_deg=124.0, sun_elevation_deg=38.0, intensity=1.22,
    )
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=-0.25, mat_id=0)])

    cfg_cam = PbrCameraCfg(
        width=VID_W, height=SCENE_H, fov_y_deg=38.0, supersample=2,
        shadow_samples=4, ao_samples=6, ao_radius=0.14, sun_angular_deg=2.2,
        sun_azimuth_deg=124.0, sun_elevation_deg=38.0,
        sun_intensity=3.20, sun_color=(1.0, 0.96, 0.90),
        fill_intensity=0.28, fill_color=(0.76, 0.84, 0.96),
        ambient_scale=0.62, exposure=1.06, fog_density=0.0,
    )

    font_title = _load_pil_font(22, bold=True)
    font_meta = _load_pil_font(15, bold=False)
    keyframes: list[np.ndarray] = []
    kf_starts: list[np.ndarray] = []

    writer = _AsyncVideoWriter(OUT_MP4, VID_W, TOTAL_H, FPS, use_nv12=False)

    try:
        for gi, g in enumerate(GAIT_ORDER):
            # Pack single-gait data dict so _make_robot_visuals_and_deform_setup spins wheels strictly per gait!
            g_data = {
                'robot_model': 'integrated_head_v2',
                'num_plates': np.int32(12),
                'wheel_poses': sim['wheel_poses'][:, gi],
                'servo_angles': sim['servo_angles'][:, gi],
            }
            rsetup = _make_robot_visuals_and_deform_setup(
                'integrated_head_v2', g_data,
                sim['mounts'], sim['strip_nodes'], sim['transforms'], sim['anchors'], sim['guides'],
                atlas,
            )
            link_vis = list(rsetup['link_vis'])
            mesh_vis = list(rsetup['mesh_vis'])
            n_bodies_robot = int(rsetup['n_bodies'])  # 48 (12 plates + 12 hubs + 12 horns + 12 spinning wheels)
            for s in range(5):
                link_vis.append(
                    LinkVisualSpec.sphere(n_bodies_robot + s, (0.0, 0.0, 0.0), 0.015, m_amber_sphere, seg_id=300 + s)
                )

            rib_faces, rib_uvs = rsetup['rib_faces'], rsetup['rib_uvs']
            v_rib = int(rib_uvs.shape[0])
            ov_faces, ov_uvs, v_extra, ov_slices = _build_overlay_topology(v_rib)
            sim_q_start = 9 + MAX_TRAIL_SEGS
            ov_uvs[4 * sim_q_start:, 0] = SIM_BAND_U[g]

            deform_spec = DeformableMeshSpec(
                faces=np.ascontiguousarray(np.concatenate([rib_faces, ov_faces], axis=0), dtype=np.int32),
                num_vertices=v_rib + v_extra,
                material=rib_mat,
                uvs=np.ascontiguousarray(np.concatenate([rib_uvs, ov_uvs], axis=0), dtype=np.float32),
                seg_id=2000,
                two_sided=True,
            )
            cam = create_pbr_camera(
                cfg_cam, link_vis, mesh_visuals=mesh_vis + static_meshes,
                deformable_mesh=deform_spec, texture_atlas=atlas, hdri=hdri, world=world,
                batch=1, device=dev, backend='gl',
            )
            body_t = torch.zeros((1, n_bodies_robot + 5, 7), device=dev, dtype=torch.float32)
            body_t[0, n_bodies_robot:, 6] = 1.0  # identity quat on marker spheres
            deform_np = np.zeros((v_rib + v_extra, 3), dtype=np.float32)
            deform_t = torch.zeros((1, v_rib + v_extra, 3), device=dev, dtype=torch.float32)

            mg = report['metrics'][g]
            c_rgb = _hex_to_rgb('#7C3AED' if g == 'L30' else GAIT_COLORS[g])
            rep = data['gaits'][g]['rep']
            real_wz = rep['wz_t']
            real_p_al = real_5pt_al[g]
            real_com_al = real_p_al.mean(axis=1)
            sim_com_al = sim['sim_al'][:, gi]
            sim_wz = sim['wz_s3'][:, gi]
            com0 = sim['com0'][gi]
            h0 = float(sim['hdg_rest'][gi])
            real_p_w = aligned_to_world_xy(real_p_al, com0, h0)
            real_com_w = real_p_w.mean(axis=1)
            sim_com_w = sim['x_act'][:, gi, V2_MARKER_PLATE_OFFSET:12:2, :2].mean(axis=1)

            bg_img, mappers = _render_gait_panel_bg(
                g, data, mc_z, report, real_com_al, real_wz, sim_com_al, sim_wz,
            )

            init_mid = 0.5 * (sim_com_w[0] + real_com_w[0])
            look_s = np.array([float(init_mid[0]), float(init_mid[1]), 0.085], dtype=np.float64)
            # Smooth 3/4 elevated view from (+x, -y) looking (-x, +y) so robot travels cleanly Left->Right!
            az_s = math.radians(-118.0)
            dist = 1.62
            elev = math.radians(33.0)

            for fi in range(N_VID_PER_GAIT):
                ei = fi * FRAME_STRIDE
                xr = sim['x_act'][ei, gi].astype(np.float32)
                rsetup['fill_body_t'](body_t[:, :n_bodies_robot], xr, ei)
                for s in range(5):
                    body_t[0, n_bodies_robot + s, 0] = float(real_p_w[ei, s, 0])
                    body_t[0, n_bodies_robot + s, 1] = float(real_p_w[ei, s, 1])
                    body_t[0, n_bodies_robot + s, 2] = 0.178

                deform_np[:v_rib] = rsetup['eval_ribs'](xr, ei)
                tslice = slice(0, ei + 1, FRAME_STRIDE)
                _fill_overlay_verts(
                    deform_np, v_rib, ov_slices,
                    real_p_w[ei].astype(np.float32),
                    real_com_w[tslice].astype(np.float32),
                    sim_com_w[tslice].astype(np.float32),
                )
                deform_t[0].copy_(torch.from_numpy(deform_np))

                mid_xy = 0.5 * (sim_com_w[ei] + real_com_w[ei])
                look_tgt = np.array([float(mid_xy[0]), float(mid_xy[1]), 0.085], dtype=np.float64)
                look_s = 0.88 * look_s + 0.12 * look_tgt
                if gi == 0 and (ei * ENV_DT) < 2.0:
                    # 2.0 s opening close-up hero sweep showing PA12 head, LiDAR, RDK X5 & flexing steel strips
                    u = (ei * ENV_DT) / 2.0
                    s_u = u * u * (3.0 - 2.0 * u)
                    d_cur = 0.95 + (dist - 0.95) * s_u
                    el_cur = math.radians(21.0) + (elev - math.radians(21.0)) * s_u
                else:
                    d_cur = dist
                    el_cur = elev
                eye = (
                    float(look_s[0] - d_cur * math.cos(el_cur) * math.cos(az_s)),
                    float(look_s[1] - d_cur * math.cos(el_cur) * math.sin(az_s)),
                    float(look_s[2] + d_cur * math.sin(el_cur)),
                )
                cp = look_at_pose(eye, tuple(float(v) for v in look_s), device=dev).reshape(1, 7)
                cam.render(body_t, cp, deform_verts=deform_t)
                scene_rgb = _grab_rgb_u8(cam)
                scene_rgb = _draw_scene_hud(
                    scene_rgb, g, ei * ENV_DT, float(mg['nom_v']), float(mg['nom_yr']), c_rgb, font_title, font_meta,
                )
                panel_rgb = _draw_panel_overlay(
                    bg_img, mappers, ei, real_com_al, sim_com_al, real_wz, sim_wz, c_rgb,
                )
                frame = np.concatenate([scene_rgb, panel_rgb], axis=0)
                if fi == 6:
                    kf_starts.append(frame.copy())
                if fi == N_VID_PER_GAIT // 2 + 25:
                    keyframes.append(frame.copy())
                writer.write_rgb(frame)

            _close_camera(cam)
            del cam
            torch.cuda.empty_cache()
            print(f'[V2 Video] finished gait {g} ({N_VID_PER_GAIT} frames)', flush=True)

        # Save 2x4 verification contact sheet (start row + mid/end row)
        OUT_KEYFRAMES.parent.mkdir(parents=True, exist_ok=True)
        tw, th = VID_W // 2, TOTAL_H // 2
        sheet = Image.new('RGB', (VID_W * 2, TOTAL_H), (255, 255, 255))
        for i in range(min(4, len(keyframes))):
            sheet.paste(Image.fromarray(kf_starts[i]).resize((tw, th), Image.Resampling.LANCZOS), (i * tw, 0))
            sheet.paste(Image.fromarray(keyframes[i]).resize((tw, th), Image.Resampling.LANCZOS), (i * tw, th))
        # Close async writer cleanly before writing custom 2x4 verification sheet
        writer._write_q.put(None)
        writer._thr.join()
        if writer._err:
            writer._stdin.close()
            writer._proc.wait()
            raise writer._err[0]
        writer._stdin.close()
        rc = writer._proc.wait()
        if rc != 0:
            raise RuntimeError(f'ffmpeg failed for v2_pa12_wood: rc={rc}')
        sheet.save(OUT_KEYFRAMES)
    except BaseException:
        writer.abort()
        raise

    if ARTIFACT_DIR is not None and ARTIFACT_DIR.is_dir():
        shutil.copy2(OUT_MP4, ARTIFACT_DIR / OUT_MP4.name)
        shutil.copy2(OUT_KEYFRAMES, ARTIFACT_DIR / OUT_KEYFRAMES.name)

    print(
        f'[V2 Video Done] {OUT_MP4} ({OUT_MP4.stat().st_size / (1024 * 1024):.2f} MiB) | '
        f'keyframes={OUT_KEYFRAMES} | elapsed={time.perf_counter() - t_all:.1f}s',
        flush=True,
    )


if __name__ == '__main__':
    main()
