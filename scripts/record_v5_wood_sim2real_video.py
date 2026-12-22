"""Render a 32.0 s studio-lit wood-board Real-vs-Sim 3D comparison video for v5.2.

Drives the full 5-segment CAD robot (40 deforming FP64 spring-steel ribbons + 20 tendons)
strictly with ``HardwareConfig.v5_wood_calibrated()`` pure open-loop commands (zero replay),
overlays the held-out real 5-segment marker ghost & ground trails directly on the warm wood
board, and attaches a synchronized dual-subplot XY + S3 gyro console (1280x880 @ 25 fps).
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any
import zipfile

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / 'src'))

from serpworm.config import HardwareConfig
from serpworm.paths import ASSETS_DIR
from serpworm.physics.gpu_core import GPUCore
from serpworm.probes.render_mujoco import _add_robot_strips_and_tendons, _quat_xyzw_to_wxyz
from serpworm.sim2real.dataset import (
    ENV_DT,
    GAIT_COLORS,
    GAIT_FREQ_HZ,
    GAIT_ORDER,
    ZIP_ROOT,
    load_real_dataset_v5,
    resolve_dataset_zip,
)
from serpworm.sim2real.dynamics import (
    FIXED_TAU_S,
    IMU_PLATE_OFFSET,
    MARKER_PLATE_OFFSET,
    SIM_DT,
    SUBSTEPS_PER_FRAME,
    _BusServoChainV5,
    _apply_uniform_params,
    _reset_core_state,
    build_openloop_command_params,
)

V5_DIR = REPO_ROOT / 'runs' / 'real5seg_sim2real_v5'
REPORT_PATH = V5_DIR / 'calibration_report_v5.json'
DS_CACHE_PATH = V5_DIR / 'dataset_cache_v5.npz'
MC_CACHE_PATH = V5_DIR / 'mc_rollout_cache_v5.npz'
WOOD_TEX_PATH = V5_DIR / 'wood_board_tex.png'
OUT_MP4 = V5_DIR / 'v5_wood_sim2real_4gait_showcase.mp4'
OUT_KEYFRAMES = V5_DIR / 'v5_wood_video_keyframes.png'
_env_art = os.environ.get('SERPWORM_ARTIFACT_DIR', '').strip()
ARTIFACT_DIR: Path | None = Path(_env_art) if _env_art else None
MESH_DIR = ASSETS_DIR / 'cad' / 'meshes' / 'longworm2'

VID_W = 1280
SCENE_H = 620
PANEL_H = 260
TOTAL_H = SCENE_H + PANEL_H  # 880
FPS = 25
FRAME_STRIDE = 4  # 100 Hz / 4 = 25 fps real-time
ACTIVE_S = 8.0
ACTIVE_ENV_FRAMES = int(round(ACTIVE_S / ENV_DT))  # 800
WARMUP_ENV_FRAMES = int(round(1.0 / ENV_DT))       # 100
N_VID_PER_GAIT = ACTIVE_ENV_FRAMES // FRAME_STRIDE  # 200 -> 8.0 s/gait, 32.0 s total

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


def _hex_to_rgba(hx: str, alpha: float = 1.0) -> np.ndarray:
    hx = hx.lstrip('#')
    return np.array(
        [int(hx[0:2], 16) / 255.0, int(hx[2:4], 16) / 255.0, int(hx[4:6], 16) / 255.0, alpha],
        dtype=np.float32,
    )


def _hex_to_rgb(hx: str) -> tuple[int, int, int]:
    hx = hx.lstrip('#')
    return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))


def _load_pil_font(size_px: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        [r'C:\Windows\Fonts\msyhbd.ttc', r'C:\Windows\Fonts\msyh.ttc']
        if bold
        else [r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\msyhbd.ttc']
    )
    for p in candidates:
        if Path(p).is_file():
            return ImageFont.truetype(p, size_px)
    return ImageFont.load_default()


def _configure_cjk_mpl() -> None:
    for fp in (REPO_ROOT / 'assets' / 'fonts' / 'msyh.ttc', Path(r'C:\Windows\Fonts\msyh.ttc')):
        if fp.is_file():
            try:
                font_manager.fontManager.addfont(str(fp))
                prop = font_manager.FontProperties(fname=str(fp))
                plt.rcParams['font.sans-serif'] = [prop.get_name(), 'DejaVu Sans']
                break
            except Exception:
                continue
    plt.rcParams['axes.unicode_minus'] = False


def ensure_wood_board_texture(out_path: Path) -> Path:
    """Synthesize a warm mid-tone birch/plywood lab-board texture (512x512, cached)."""
    if out_path.is_file():
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sz = 512
    rng = np.random.default_rng(20261221)
    y = np.linspace(0.0, 1.0, sz, endpoint=False)[:, None]
    x = np.linspace(0.0, 1.0, sz, endpoint=False)[None, :]

    # Periodic wavy birch grain running along X (direction of travel)
    warp = (
        0.025 * np.sin(2.0 * math.pi * (x * 1.0 + 0.15))
        + 0.012 * np.sin(2.0 * math.pi * (x * 2.0 + 0.42))
        + 0.006 * np.cos(2.0 * math.pi * (y * 3.0))
    )
    g1 = np.sin(2.0 * math.pi * ((y + warp) * 18.0))
    g2 = np.sin(2.0 * math.pi * ((y + 0.6 * warp) * 43.0 + 1.1))
    g3 = np.sin(2.0 * math.pi * ((y + 0.3 * warp) * 97.0 + 2.3))
    grain = 0.50 * g1 + 0.32 * g2 + 0.18 * g3

    # Subtle plank variation & fine fiber micro-texture
    band = 0.5 + 0.5 * np.sin(2.0 * math.pi * y * 2.0)
    fine = rng.normal(0.0, 1.0, (sz, sz))
    fine_smooth = (
        0.50 * fine
        + 0.25 * np.roll(fine, 1, axis=1)
        + 0.25 * np.roll(fine, -1, axis=1)
    )
    # Faint horizontal plywood seam at y=0 / y=0.5
    seam = np.exp(-((np.minimum(y, 1.0 - y) * sz) ** 2) / 1.8) + np.exp(-(((y - 0.5) * sz) ** 2) / 1.8)

    base = np.array([186.0, 151.0, 110.0], dtype=np.float64)[None, None, :]
    dark_delta = np.array([-20.0, -18.0, -15.0], dtype=np.float64)[None, None, :]
    rgb = base + (0.45 * grain + 0.22 * (band - 0.5) + 0.16 * fine_smooth)[..., None] * (-dark_delta)
    rgb -= (26.0 * seam)[..., None]
    rgb = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(rgb, mode='RGB').save(out_path)
    return out_path


def load_rep_5point_aligned(zip_path: Path, rep_ids: dict[str, str]) -> dict[str, np.ndarray]:
    """Extract aligned 5-segment XY marker trajectories [ACTIVE_ENV_FRAMES, 5, 2] for 4 rep trials."""
    target_set = set(rep_ids.values())
    found: dict[str, np.ndarray] = {}
    with zipfile.ZipFile(zip_path, 'r') as z:
        rows = list(csv.DictReader(io.StringIO(z.read(ZIP_ROOT + '试次索引.csv').decode('utf-8-sig'))))
        for r in rows:
            tid = r['包内编号']
            if tid not in target_set:
                continue
            arows = list(csv.DictReader(io.StringIO(z.read(ZIP_ROOT + r['对齐表']).decode('utf-8-sig'))))
            seg_t: dict[int, list[float]] = {s: [] for s in range(1, 6)}
            seg_p: dict[int, list[list[float]]] = {s: [] for s in range(1, 6)}
            for row in arows:
                s = int(row['frontend_segment'])
                if row['px_m'] not in ('', 'nan', 'NaN'):
                    seg_t[s].append(float(row['time_s']))
                    seg_p[s].append([float(row['px_m']), float(row['py_m'])])
            t0_all = max(min(seg_t[s]) for s in range(1, 6))
            t1_all = min(max(seg_t[s]) for s in range(1, 6))
            tu = np.arange(max(-2.0, t0_all), t1_all, ENV_DT)
            Pu = np.zeros((len(tu), 5, 2), dtype=np.float64)
            for s in range(1, 6):
                ta = np.asarray(seg_t[s], dtype=np.float64)
                pa = np.asarray(seg_p[s], dtype=np.float64)
                Pu[:, s - 1, 0] = np.interp(tu, ta, pa[:, 0])
                Pu[:, s - 1, 1] = np.interp(tu, ta, pa[:, 1])

            m_rest = (tu >= -1.5) & (tu <= -0.2)
            L_all = Pu[:, 1:, :] - Pu[:, :-1, :]
            ang_all = np.unwrap(np.arctan2(L_all[..., 1], L_all[..., 0]), axis=0)
            com = Pu.mean(axis=1)
            spd_all = np.linalg.norm(np.gradient(com, ENV_DT, axis=0), axis=1)
            act = np.where((tu >= 1.0) & (spd_all > 0.06))[0]
            i0 = int(act[0])
            i1 = min(int(act[-1]), i0 + 1000)
            hdg_all = ang_all.mean(axis=1)
            hdg_rest = float(np.median(hdg_all[m_rest])) if m_rest.sum() > 10 else float(hdg_all[i0])

            c0, s0 = math.cos(-hdg_rest), math.sin(-hdg_rest)
            dxy = Pu[i0:i1] - com[i0:i0 + 1, None, :]
            P_al = np.empty_like(dxy)
            P_al[..., 0] = c0 * dxy[..., 0] - s0 * dxy[..., 1]
            P_al[..., 1] = s0 * dxy[..., 0] + c0 * dxy[..., 1]
            if len(P_al) < ACTIVE_ENV_FRAMES:
                pad = np.repeat(P_al[-1:], ACTIVE_ENV_FRAMES - len(P_al), axis=0)
                P_al = np.concatenate([P_al, pad], axis=0)
            found[tid] = P_al[:ACTIVE_ENV_FRAMES]

    out: dict[str, np.ndarray] = {}
    for g, tid in rep_ids.items():
        if tid not in found:
            raise KeyError(f'Representative trial {tid} for {g} not found in ZIP')
        out[g] = found[tid]
    return out


def rollout_v5_4gait_full(report: dict[str, Any]) -> dict[str, Any]:
    """Run exact batched FP64 GPUCore (B=4, dt=0.0005, els=16) for 4 gaits with v5.2 open-loop params."""
    t0 = time.perf_counter()
    cal = report['calibrated_params']
    x_nom = np.asarray(cal['params15'], dtype=np.float64)
    hw = HardwareConfig.v5_wood_calibrated(report_path=REPORT_PATH)
    core = GPUCore(
        count=5, batch=4, dt=SIM_DT, device='cuda', dtype=torch.float64,
        ground_contact=True, plate_solver='fused_cuda', hardware=hw,
        elements_per_strip=16,
    )
    _reset_core_state(core, math.radians(float(x_nom[9])))
    _apply_uniform_params(core, np.repeat(x_nom[None, :], 4, axis=0), wave_amp=0.0, slope_y=0.0)
    core.wheel_pivot_mu = float(x_nom[0])
    core.advance_steps(int(round(0.25 / SIM_DT)))

    P_rest = core.x[:, MARKER_PLATE_OFFSET:10:2, :2].cpu().numpy()
    strip_nodes = core.nodes.cpu().numpy().copy()
    transforms = core.transforms.cpu().numpy().copy()
    mounts = core.mounts.cpu().numpy().copy()
    anchors = core.anchors.cpu().numpy().copy()
    guides = core.guides.cpu().numpy().copy()

    amp_deg = np.zeros((4, 4), dtype=np.float64)
    bias_deg = np.zeros((4, 4), dtype=np.float64)
    for gi, g in enumerate(GAIT_ORDER):
        cmd = build_openloop_command_params(
            g, float(x_nom[11]), float(x_nom[12]), float(x_nom[13]), float(x_nom[14]),
        )
        amp_deg[gi] = cmd['amp_deg']
        bias_deg[gi] = cmd['bias4_deg']
    dphi = np.array([0.0, 60.0, 120.0, 180.0], dtype=np.float64)[None, :]
    amp_t = torch.deg2rad(torch.as_tensor(amp_deg, device=core.device, dtype=core.dtype))
    phi_t = torch.deg2rad(torch.as_tensor(float(x_nom[10]) + dphi, device=core.device, dtype=core.dtype))
    bias_t = torch.deg2rad(torch.as_tensor(bias_deg, device=core.device, dtype=core.dtype))

    servo = _BusServoChainV5(4, core.device, core.dtype, core.yaw_kp, core.yaw_kd, tau_s=FIXED_TAU_S)
    w = 2.0 * math.pi * GAIT_FREQ_HZ
    total_frames = WARMUP_ENV_FRAMES + ACTIVE_ENV_FRAMES
    X_rec: list[np.ndarray] = []
    WZ_rec: list[np.ndarray] = []
    for k in range(total_frames):
        core.yaw.copy_(servo.step(amp_t * torch.sin(w * (k * ENV_DT) + phi_t) + bias_t))
        core.advance_steps(SUBSTEPS_PER_FRAME)
        if k >= WARMUP_ENV_FRAMES:
            X_rec.append(core.x.cpu().numpy())
            WZ_rec.append(core.v[:, IMU_PLATE_OFFSET:10:2, 5].cpu().numpy())

    del core
    torch.cuda.empty_cache()

    X_act = np.stack(X_rec, axis=0)      # [800, 4, 610, 7]
    WZ_act = np.stack(WZ_rec, axis=0)    # [800, 4, 5]
    # Static rest heading & active start COM per gait (exact inverse of dynamics.py:322-339)
    L_rest = -(P_rest[:, 1:, :] - P_rest[:, :-1, :])
    hdg_rest = np.arctan2(L_rest[..., 1], L_rest[..., 0]).mean(axis=1)  # [4]
    P_act = X_act[:, :, MARKER_PLATE_OFFSET:10:2, :2]  # [800, 4, 5, 2]
    com_act = P_act.mean(axis=2)                       # [800, 4, 2]
    com0 = com_act[0]                                  # [4, 2]

    # Exact forward-inverse roundtrip assertion (< 1e-11 m)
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
        xr_rt = cp * xa - sp * ya
        yr_rt = sp * xa + cp * ya
        com_rt[:, gi, 0] = x0 - xr_rt
        com_rt[:, gi, 1] = y0 - yr_rt
    rt_err = float(np.max(np.abs(com_rt - com_act)))
    assert rt_err < 1e-11, f'Coordinate roundtrip failed: {rt_err:.3e} m'

    print(f'[Video] FP64 4-gait rollout done in {time.perf_counter() - t0:.1f}s (coord roundtrip {rt_err:.2e} m)', flush=True)
    return {
        'x_act': X_act,
        'wz_s3': WZ_act[:, :, 2],
        'p_rest': P_rest,
        'hdg_rest': hdg_rest,
        'com0': com0,
        'sim_al': sim_al,
        'strip_nodes': strip_nodes,
        'transforms': transforms,
        'mounts': mounts,
        'anchors': anchors,
        'guides': guides,
    }


def aligned_to_world_xy(p_al: np.ndarray, com0: np.ndarray, h0: float) -> np.ndarray:
    """Exact inverse of dynamics.py static-rest alignment."""
    cp, sp = math.cos(h0), math.sin(h0)
    xr = cp * p_al[..., 0] - sp * p_al[..., 1]
    yr = sp * p_al[..., 0] + cp * p_al[..., 1]
    out = np.empty_like(p_al)
    out[..., 0] = float(com0[0]) - xr
    out[..., 1] = float(com0[1]) - yr
    return out


def _build_wood_mjcf(mounts: np.ndarray, start_head_x: float, wood_tex: Path) -> str:
    mesh_dir = MESH_DIR.resolve().as_posix()
    tex_path = wood_tex.resolve().as_posix()
    bodies = []
    for p in range(10):
        mesh_name = 'plate_front' if p % 2 == 0 else 'plate_back'
        mat_name = 'mat_plate_front' if p % 2 == 0 else 'mat_plate_back'
        w_geoms = []
        for s in range(2):
            mx, my, mz = mounts[p, s]
            strut_top = -0.064
            strut_mid_z = 0.5 * (strut_top + mz)
            strut_half = max(0.005, 0.5 * abs(strut_top - mz))
            w_geoms.append(
                f'<geom type="box" pos="{mx:.5f} {my:.5f} {strut_mid_z:.5f}" '
                f'size="0.005 0.0035 {strut_half:.5f}" material="mat_strut" contype="0" conaffinity="0"/>'
            )
            w_geoms.append(
                f'<geom type="mesh" mesh="wheel_mesh" pos="{mx:.5f} {my:.5f} {mz:.5f}" '
                f'material="mat_wheel" contype="0" conaffinity="0"/>'
            )
            w_geoms.append(
                f'<geom type="cylinder" pos="{mx:.5f} {my:.5f} {mz:.5f}" euler="1.5708 0 0" '
                f'size="0.0085 0.0086" material="mat_bearing" contype="0" conaffinity="0"/>'
            )
        if p % 2 == 1:
            servo_geoms = [
                f'<geom type="box" pos="0.018 {sy:+.4f} 0.000" size="0.017 0.0102 0.0088" '
                f'material="mat_servo_purple" contype="0" conaffinity="0"/>'
                for sy in (+0.0285, -0.0285)
            ]
        else:
            servo_geoms = [
                '<geom type="box" pos="0.004 0 -0.003" size="0.015 0.0098 0.0088" '
                'material="mat_servo_purple" contype="0" conaffinity="0"/>'
            ]
        bodies.append(
            f'    <body name="r0_p{p}" mocap="true" pos="0 0 0.13">\n'
            f'      <geom type="mesh" mesh="{mesh_name}" material="{mat_name}" contype="0" conaffinity="0"/>\n'
            + '\n'.join(f'      {g}' for g in servo_geoms) + '\n'
            + '\n'.join(f'      {g}' for g in w_geoms) + '\n'
            f'    </body>'
        )

    # Flush walnut-dark meter ticks + crimson start line along -x travel axis
    markers = [
        f'    <geom name="start_line" type="box" pos="{start_head_x:.4f} 0.0 0.0007" '
        f'size="0.0045 2.4 0.0007" rgba="0.80 0.18 0.16 0.85" contype="0" conaffinity="0"/>'
    ]
    for k in range(1, 8):
        tx = start_head_x - 0.5 * k
        alpha = 0.52 if k % 2 == 0 else 0.34
        width = 0.0032 if k % 2 == 0 else 0.0020
        markers.append(
            f'    <geom name="tick_{k}" type="box" pos="{tx:.4f} 0.0 0.0005" '
            f'size="{width:.4f} 2.4 0.0005" rgba="0.30 0.20 0.12 {alpha:.2f}" contype="0" conaffinity="0"/>'
        )

    return f"""<mujoco model="serpworm_v5_wood_studio">
  <compiler angle="radian" meshdir="{mesh_dir}" autolimits="true"/>
  <visual>
    <global offwidth="{VID_W}" offheight="{SCENE_H}" fovy="40"/>
    <quality shadowsize="2048" offsamples="4"/>
    <map znear="0.05" zfar="24.0" shadowclip="3.0"/>
    <headlight ambient="0.24 0.23 0.22" diffuse="0.16 0.16 0.15" specular="0.08 0.08 0.08"/>
    <rgba haze="0.82 0.80 0.77 1"/>
  </visual>
  <asset>
    <mesh name="plate_front" file="front2_Link.STL"/>
    <mesh name="plate_back"  file="back2_Link.STL"/>
    <mesh name="wheel_mesh"  file="w2-1_Link.STL"/>
    <texture name="skybox" type="skybox" builtin="gradient" rgb1="0.86 0.84 0.80" rgb2="0.72 0.76 0.82" width="512" height="512"/>
    <texture name="wood_tex" type="2d" file="{tex_path}"/>
    <material name="mat_wood"         texture="wood_tex" texrepeat="1.2 1.2" texuniform="true" reflectance="0.02" shininess="0.16" specular="0.10"/>
    <material name="mat_plate_front"  rgba="0.80 0.84 0.89 0.78" specular="0.85" shininess="0.80" reflectance="0.10"/>
    <material name="mat_plate_back"   rgba="0.32 0.36 0.42 1.0"  specular="0.65" shininess="0.60" reflectance="0.08"/>
    <material name="mat_servo_purple" rgba="0.44 0.23 0.64 1.0"  specular="0.82" shininess="0.78" reflectance="0.12"/>
    <material name="mat_strut"        rgba="0.44 0.48 0.53 1.0"  specular="0.58" shininess="0.52"/>
    <material name="mat_wheel"        rgba="0.13 0.14 0.16 1.0"  specular="0.22" shininess="0.20"/>
    <material name="mat_bearing"      rgba="0.60 0.62 0.66 1.0"  specular="0.85" shininess="0.82"/>
  </asset>
  <worldbody>
    <light name="key"  directional="true" pos="0 0 4.0" dir="0.32 -0.38 -0.87" diffuse="0.58 0.56 0.52" specular="0.85 0.85 0.82" castshadow="true"/>
    <light name="rim"  directional="true" pos="0 0 3.0" dir="-0.55 0.40 -0.73" diffuse="0.18 0.20 0.23" specular="0.78 0.80 0.84" castshadow="false"/>
    <light name="fill" directional="true" pos="0 0 2.8" dir="-0.15 -0.68 -0.72" diffuse="0.16 0.17 0.19" specular="0.15 0.15 0.18" castshadow="false"/>
    <geom name="floor" type="plane" pos="-1.8 0 0" size="12 12 0.1" material="mat_wood"/>
{chr(10).join(markers)}
{chr(10).join(bodies)}
  </worldbody>
</mujoco>
"""


def _add_real_ghost_and_trails(
    scene: mujoco.MjvScene,
    real_pts_w: np.ndarray,      # [5, 2]
    real_trail_w: np.ndarray,    # [K, 2]
    sim_trail_w: np.ndarray,     # [K, 2]
    sim_rgba: np.ndarray,
) -> None:
    amber_dot = np.array([0.96, 0.62, 0.06, 0.96], dtype=np.float32)
    amber_spine = np.array([0.96, 0.62, 0.06, 0.72], dtype=np.float32)
    amber_drop = np.array([0.96, 0.62, 0.06, 0.30], dtype=np.float32)
    amber_trail = np.array([0.92, 0.56, 0.04, 0.88], dtype=np.float32)
    z_mk = 0.172
    rot_id = np.eye(3, dtype=np.float64).reshape(9)

    def _capsule(a: np.ndarray, b: np.ndarray, r: float, rgba: np.ndarray) -> None:
        if scene.ngeom >= scene.maxgeom or float(np.linalg.norm(b - a)) < 1e-5:
            return
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, int(mujoco.mjtGeom.mjGEOM_CAPSULE), np.zeros(3), np.zeros(3), rot_id, rgba)
        mujoco.mjv_connector(g, int(mujoco.mjtGeom.mjGEOM_CAPSULE), float(r), a, b)
        g.matid = -1
        g.shininess = 0.6
        g.specular = 0.4
        scene.ngeom += 1

    # 5 glowing amber optical marker spheres + drop hairlines + 4 spine segments
    pts3 = np.column_stack([real_pts_w, np.full(5, z_mk)])
    for s in range(5):
        if scene.ngeom < scene.maxgeom:
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(
                g, int(mujoco.mjtGeom.mjGEOM_SPHERE),
                np.array([0.016, 0.016, 0.016], dtype=np.float64), pts3[s], rot_id, amber_dot,
            )
            g.matid = -1
            g.shininess = 0.85
            g.specular = 0.90
            scene.ngeom += 1
        _capsule(np.array([real_pts_w[s, 0], real_pts_w[s, 1], 0.002]), pts3[s], 0.0014, amber_drop)
    for s in range(4):
        _capsule(pts3[s], pts3[s + 1], 0.0046, amber_spine)

    # Decimated wood-board COM trails
    for i in range(1, len(real_trail_w)):
        a = np.array([real_trail_w[i - 1, 0], real_trail_w[i - 1, 1], 0.0025])
        b = np.array([real_trail_w[i, 0], real_trail_w[i, 1], 0.0025])
        _capsule(a, b, 0.0048, amber_trail)
    for i in range(1, len(sim_trail_w)):
        a = np.array([sim_trail_w[i - 1, 0], sim_trail_w[i - 1, 1], 0.0036])
        b = np.array([sim_trail_w[i, 0], sim_trail_w[i, 1], 0.0036])
        _capsule(a, b, 0.0048, sim_rgba)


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
    """Pre-render crisp 2x SSAA 1280x260 dual-subplot background and return exact data->pixel mapping."""
    scale = 2
    dpi = 100 * scale
    fig = plt.figure(figsize=(VID_W / 100.0, PANEL_H / 100.0), dpi=dpi, facecolor='white')
    gs = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.38], left=0.055, right=0.980, top=0.83, bottom=0.19, wspace=0.19)

    c = GAIT_COLORS[g]
    te_tr = data['gaits'][g]['test_trials']
    mg = report['metrics'][g]
    mc_x = mc_z[f'{g}_mc_x'][:, :ACTIVE_ENV_FRAMES]
    mc_y = mc_z[f'{g}_mc_y'][:, :ACTIVE_ENV_FRAMES]
    mc_w = mc_z[f'{g}_mc_wz_t'][:, :ACTIVE_ENV_FRAMES]
    t_s = np.arange(ACTIVE_ENV_FRAMES, dtype=np.float64) * ENV_DT

    # Left: Equal-aspect XY trajectory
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
        f"{GAIT_SHORT_ZH[g]} 平面轨迹（2D 覆盖 {mg['cov_2d_xy9_pct']:.0f}% · 速度误差 {mg['test_v_err_pct']:.1f}%）",
        fontsize=9.2, fontweight='bold', color='#111827', pad=5,
    )
    ax_xy.grid(True, color='#E5E7EB', lw=0.6)
    ax_xy.tick_params(labelsize=7.5)
    ax_xy.legend(loc='upper left', fontsize=7.0, frameon=True, facecolor='white', framealpha=0.88)

    # Right: S3 wz waveform
    ax_w = fig.add_subplot(gs[0, 1])
    wm = mc_w.mean(axis=0)
    ws = mc_w.std(axis=0, ddof=1)
    ax_w.fill_between(t_s, wm - 2.0 * ws, wm + 2.0 * ws, color=c, alpha=0.14, zorder=1, label='仿真 ±2σ')
    ax_w.plot(t_s, real_rep_wz[:ACTIVE_ENV_FRAMES], color='#D97706', lw=1.1, alpha=0.55, zorder=2, label='真机实测')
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
        fontsize=9.2, fontweight='bold', color='#111827', pad=5,
    )
    ax_w.grid(True, color='#E5E7EB', lw=0.6)
    ax_w.tick_params(labelsize=7.5)
    ax_w.legend(loc='upper right', ncol=3, fontsize=7.0, frameon=True, facecolor='white', framealpha=0.88)

    fig.canvas.draw()
    fig_h_px = fig.canvas.get_width_height()[1]

    def _make_mapper(ax: plt.Axes) -> tuple[float, float, float, float, float, float]:
        # Transform two data corners directly into final 1280x260 top-down pixel coordinates
        p0 = ax.transData.transform((0.0, 0.0))
        p1 = ax.transData.transform((1.0, 1.0))
        sx = (p1[0] - p0[0]) / scale
        bx = p0[0] / scale
        sy = ((fig_h_px - p1[1]) - (fig_h_px - p0[1])) / scale
        by = (fig_h_px - p0[1]) / scale
        bbox = ax.get_window_extent()
        y_top = (fig_h_px - bbox.y1) / scale
        y_bot = (fig_h_px - bbox.y0) / scale
        return sx, bx, sy, by, y_top, y_bot

    mappers = {'xy': _make_mapper(ax_xy), 'w': _make_mapper(ax_w)}
    buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    bg_img = Image.fromarray(buf).resize((VID_W, PANEL_H), resample=Image.Resampling.LANCZOS)
    return bg_img, mappers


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
    t_cur = env_idx * ENV_DT
    cx = wsx * t_cur + wbx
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
    # Minimal top-left rounded pill
    dr.rounded_rectangle((18, 16, 476, 80), radius=10, fill=(255, 255, 255, 218), outline=(209, 213, 219, 220), width=1)
    dr.rounded_rectangle((28, 28, 34, 68), radius=3, fill=(*accent_rgb, 255))
    dr.text((46, 22), f'{GAIT_TITLE_ZH[g]}', fill=(17, 24, 39, 255), font=font_title)
    dr.text((46, 51), f'{t_cur:04.1f} s  |  速度 {v_nom:.3f} m/s  |  偏航 {yr_nom:+.2f} °/s', fill=(55, 65, 81, 255), font=font_meta)

    # Minimal top-right legend pill
    dr.rounded_rectangle((968, 16, 1262, 72), radius=10, fill=(255, 255, 255, 218), outline=(209, 213, 219, 220), width=1)
    dr.ellipse((984, 28, 996, 40), fill=(156, 163, 175, 255), outline=(55, 65, 81, 255), width=1)
    dr.text((1004, 24), '银色样机：开环仿真', fill=(17, 24, 39, 255), font=font_meta)
    dr.ellipse((984, 49, 996, 61), fill=(245, 158, 11, 255), outline=(146, 64, 14, 255), width=1)
    dr.text((1004, 45), '琥珀标点：真机实测', fill=(17, 24, 39, 255), font=font_meta)
    return np.asarray(im)


def main() -> None:
    t_all = time.perf_counter()
    _configure_cjk_mpl()
    report = json.loads(REPORT_PATH.read_text(encoding='utf-8'))
    data = load_real_dataset_v5(cache_path=DS_CACHE_PATH)
    mc_z = np.load(MC_CACHE_PATH, allow_pickle=False)
    rep_ids = {g: data['gaits'][g]['rep']['id'] for g in GAIT_ORDER}
    print(f'[Video] rep trials (held-out): {rep_ids}', flush=True)

    real_5pt_al = load_rep_5point_aligned(resolve_dataset_zip(), rep_ids)
    sim = rollout_v5_4gait_full(report)
    wood_tex = ensure_wood_board_texture(WOOD_TEX_PATH)

    start_head_x = float(sim['x_act'][0, 0, 9, 0])
    xml = _build_wood_mjcf(sim['mounts'], start_head_x, wood_tex)
    model = mujoco.MjModel.from_xml_string(xml)
    mj_data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=SCENE_H, width=VID_W)
    mocap_ids = [model.body_mocapid[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f'r0_p{p}')] for p in range(10)]

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 1.56
    cam.elevation = -34.0

    ffmpeg_exe = shutil.which('ffmpeg')
    if ffmpeg_exe is None:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    OUT_MP4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg_exe, '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo',
        '-s', f'{VID_W}x{TOTAL_H}', '-pix_fmt', 'rgb24', '-r', str(FPS),
        '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18',
        '-preset', 'fast', '-movflags', '+faststart',
        str(OUT_MP4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    font_title = _load_pil_font(22, bold=True)
    font_meta = _load_pil_font(15, bold=False)
    keyframes: list[np.ndarray] = []
    kf_idx = N_VID_PER_GAIT // 2 + 12  # ~4.5 s mid-motion

    for gi, g in enumerate(GAIT_ORDER):
        mg = report['metrics'][g]
        c_hex = GAIT_COLORS[g]
        c_rgb = _hex_to_rgb(c_hex)
        c_rgba = _hex_to_rgba(c_hex, 0.90)
        rep = data['gaits'][g]['rep']
        real_wz = rep['wz_t']
        real_p_al = real_5pt_al[g]                 # [800, 5, 2]
        real_com_al = real_p_al.mean(axis=1)       # [800, 2]
        sim_com_al = sim['sim_al'][:, gi]          # [800, 2]
        sim_wz = sim['wz_s3'][:, gi]               # [800]
        com0 = sim['com0'][gi]
        h0 = float(sim['hdg_rest'][gi])
        real_p_w = aligned_to_world_xy(real_p_al, com0, h0)
        real_com_w = real_p_w.mean(axis=1)
        sim_com_w = sim['x_act'][:, gi, MARKER_PLATE_OFFSET:10:2, :2].mean(axis=1)

        bg_img, mappers = _render_gait_panel_bg(
            g, data, mc_z, report, real_com_al, real_wz, sim_com_al, sim_wz,
        )

        # Reset smooth camera for each gait (robot moves in -x -> az=-112 places camera at +x,+y looking -x,-y -> Left-to-Right!)
        init_mid = 0.5 * (sim_com_w[0] + real_com_w[0])
        look_s = np.array([float(init_mid[0]), float(init_mid[1]), 0.085], dtype=np.float64)
        az_s = -112.0
        for fi in range(N_VID_PER_GAIT):
            ei = fi * FRAME_STRIDE
            xr = sim['x_act'][ei, gi]
            for p in range(10):
                mid_id = mocap_ids[p]
                mj_data.mocap_pos[mid_id] = xr[p, :3].astype(np.float64)
                mj_data.mocap_quat[mid_id] = _quat_xyzw_to_wxyz(xr[p, 3:7])

            # Smooth tracking camera following midpoint of sim & real COM + gentle yaw follow
            mid_xy = 0.5 * (sim_com_w[ei] + real_com_w[ei])
            tgt_look = np.array([float(mid_xy[0]), float(mid_xy[1]), 0.085], dtype=np.float64)
            look_s = 0.86 * look_s + 0.14 * tgt_look
            p_head = xr[9, :2]
            p_tail = xr[0, :2]
            hdg_deg_w = math.degrees(math.atan2(float(p_head[1] - p_tail[1]), float(p_head[0] - p_tail[0])))
            # At hdg=180 (-x), target az = -112. Add subtle 45% yaw tracking so curves stay open.
            hdg_delta = ((hdg_deg_w - 180.0 + 180.0) % 360.0) - 180.0
            az_tgt = -112.0 + 0.45 * hdg_delta
            az_s = 0.90 * az_s + 0.10 * az_tgt

            mujoco.mj_forward(model, mj_data)
            cam.lookat[:] = look_s
            cam.azimuth = az_s
            renderer.update_scene(mj_data, camera=cam)

            _add_robot_strips_and_tendons(
                renderer.scene, xr, 0.0,
                sim['strip_nodes'], sim['transforms'], sim['anchors'], sim['guides'],
            )
            trail_slice = slice(0, ei + 1, FRAME_STRIDE)
            _add_real_ghost_and_trails(
                renderer.scene, real_p_w[ei], real_com_w[trail_slice], sim_com_w[trail_slice], c_rgba,
            )

            scene_rgb = renderer.render()
            scene_rgb = _draw_scene_hud(
                scene_rgb, g, ei * ENV_DT, float(mg['nom_v']), float(mg['nom_yr']), c_rgb, font_title, font_meta,
            )
            panel_rgb = _draw_panel_overlay(
                bg_img, mappers, ei, real_com_al, sim_com_al, real_wz, sim_wz, c_rgb,
            )
            frame = np.concatenate([scene_rgb, panel_rgb], axis=0)
            if fi == kf_idx:
                keyframes.append(frame.copy())
            proc.stdin.write(frame.tobytes())

        print(f'[Video] finished gait {g} ({N_VID_PER_GAIT} frames)', flush=True)

    proc.stdin.close()
    err = proc.stderr.read().decode('utf-8', errors='replace')
    rc = proc.wait()
    renderer.close()
    if rc != 0:
        raise RuntimeError(f'ffmpeg failed ({rc}): {err[-500:]}')

    # 2x2 verification contact sheet
    half_w, half_h = VID_W // 2, TOTAL_H // 2
    sheet = Image.new('RGB', (VID_W, TOTAL_H), (255, 255, 255))
    for i, kf in enumerate(keyframes[:4]):
        tile = Image.fromarray(kf).resize((half_w, half_h), resample=Image.Resampling.LANCZOS)
        sheet.paste(tile, ((i % 2) * half_w, (i // 2) * half_h))
    sheet.save(OUT_KEYFRAMES)

    if ARTIFACT_DIR is not None and ARTIFACT_DIR.is_dir():
        shutil.copy2(OUT_MP4, ARTIFACT_DIR / OUT_MP4.name)
        shutil.copy2(OUT_KEYFRAMES, ARTIFACT_DIR / OUT_KEYFRAMES.name)

    print(
        f'[Video Done] {OUT_MP4} ({OUT_MP4.stat().st_size / (1024 * 1024):.2f} MiB) | '
        f'keyframes={OUT_KEYFRAMES} | elapsed={time.perf_counter() - t_all:.1f}s',
        flush=True,
    )


if __name__ == '__main__':
    main()
