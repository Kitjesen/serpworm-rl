"""Ultra-Fast Fused GPU Go2 Training, Evaluation, Throughput Benchmark & Studio MuJoCo Video Renderer.

Trains a Unitree Go2 rigid quadruped trotting policy from scratch on GPU using
``FusedGo2QuadrupedEnv`` (Featherstone NVRTC engine + single fused post-step/obs/reward/reset kernel)
and ``FastGpuPPO`` (native ``torch.cuda.CUDAGraph`` rollout + PPO update with Z2 symmetry),
evaluates deterministic trotting metrics over 5-6 seconds, and renders a studio-lit MuJoCo 3.5+
showcase MP4 video + 2x4 keyframe contact sheet.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

_SKILL_SCRIPTS_DIR = Path(
    os.environ.get(
        'MUJOCO_STUDIO_VIDEO_SCRIPTS',
        str(Path.home() / '.gemini' / 'config' / 'skills' / 'mujoco-studio-video' / 'scripts'),
    )
)
if _SKILL_SCRIPTS_DIR.is_dir() and str(_SKILL_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SKILL_SCRIPTS_DIR))

from scene_builder import (  # type: ignore[import-not-found]
    add_courtyard_ground,
    inject_studio_lighting_and_assets,
)

DEFAULT_ARTIFACT_DIR = Path(
    os.environ.get('SERPWORM_ARTIFACT_DIR', str(Path(__file__).resolve().parents[1] / 'runs' / 'artifacts'))
)
DEFAULT_CKPT_PATH = Path('runs/go2_fast/go2_fast_policy.pt')

# Exact Go2 dimensions matching flexgraph.featherstone.tree.build_go2_rigid_quadruped_graph()
GO2_HALF_WB = 0.1934
GO2_HALF_HIP_Y = 0.0465
GO2_ABD_OFF_Y = 0.0955
GO2_L_THIGH = 0.213
GO2_L_CALF = 0.213
GO2_R_FOOT = 0.022
GO2_LEGS = (
    ('FL', +1.0, +1.0),
    ('FR', +1.0, -1.0),
    ('RL', -1.0, +1.0),
    ('RR', -1.0, -1.0),
)


# ---------------------------------------------------------------------------
# Studio-Lit MuJoCo 3.5+ Unitree Go2 Visual XML Builder
# ---------------------------------------------------------------------------
def build_go2_studio_mjcf_xml(
    *,
    width: int = 960,
    height: int = 540,
    cast_shadow: bool = True,
    terrain: str = 'flat',
    track_length_m: float = 14.0,
) -> str:
    """Build a crisp studio-lit MuJoCo 3.5+ XML with exact Go2 proportions & architectural courtyard."""
    root = ET.Element('mujoco', model='go2_studio_showcase')
    ET.SubElement(root, 'compiler', angle='radian', coordinate='local', autolimits='true')
    ET.SubElement(root, 'option', timestep='0.005', gravity='0 0 -9.81')

    asset = ET.SubElement(root, 'asset')
    wb = ET.SubElement(root, 'worldbody')

    # Balanced 3-point daylight studio lighting + procedural terrazzo/concrete textures
    inject_studio_lighting_and_assets(root, width=width, height=height, cast_shadow=cast_shadow)

    # Go2 authentic industrial materials (matte pearl white, anodized graphite, safety amber, glossy visor)
    ET.SubElement(
        asset, 'material', name='mat_go2_white',
        rgba='0.93 0.94 0.96 1', reflectance='0.06', shininess='0.35', specular='0.28',
    )
    ET.SubElement(
        asset, 'material', name='mat_go2_dark',
        rgba='0.15 0.17 0.20 1', reflectance='0.08', shininess='0.45', specular='0.35',
    )
    ET.SubElement(
        asset, 'material', name='mat_go2_carbon',
        rgba='0.24 0.26 0.30 1', reflectance='0.05', shininess='0.30', specular='0.25',
    )
    ET.SubElement(
        asset, 'material', name='mat_go2_amber',
        rgba='0.88 0.56 0.14 1', reflectance='0.16', shininess='0.65', specular='0.55',
    )
    ET.SubElement(
        asset, 'material', name='mat_go2_visor',
        rgba='0.06 0.08 0.11 1', reflectance='0.22', shininess='0.90', specular='0.85',
    )
    ET.SubElement(
        asset, 'material', name='mat_go2_led',
        rgba='0.18 0.80 0.96 1', emission='0.35', shininess='0.60', specular='0.50',
    )
    ET.SubElement(
        asset, 'material', name='mat_go2_rubber',
        rgba='0.11 0.12 0.14 1', reflectance='0.0', shininess='0.10', specular='0.08',
    )

    # Architectural courtyard terrazzo floor
    add_courtyard_ground(wb, 'ground_plane')

    # Far-side (+Y only!) architectural curb & 1-meter pacing bollards (100% open -Y camera side!)
    y_curb = 1.85
    x_mid = 0.5 * track_length_m - 1.0
    ET.SubElement(
        wb, 'geom', name='vis_far_curb', type='box',
        pos=f'{x_mid:.3f} {y_curb:.3f} 0.055',
        size=f'{0.5 * track_length_m + 1.5:.3f} 0.09 0.055',
        material='mat_cheek', contype='0', conaffinity='0',
    )
    ET.SubElement(
        wb, 'geom', name='vis_far_curb_cap', type='box',
        pos=f'{x_mid:.3f} {y_curb:.3f} 0.114',
        size=f'{0.5 * track_length_m + 1.5:.3f} 0.096 0.006',
        material='mat_landing', contype='0', conaffinity='0',
    )
    for mx in range(-1, int(track_length_m) + 1):
        ET.SubElement(
            wb, 'geom', name=f'vis_post_{mx + 2}', type='cylinder',
            fromto=f'{float(mx):.3f} {y_curb:.3f} 0.12 {float(mx):.3f} {y_curb:.3f} 0.58',
            size='0.022', material='mat_steel', contype='0', conaffinity='0',
        )
        ET.SubElement(
            wb, 'geom', name=f'vis_post_cap_{mx + 2}', type='cylinder',
            fromto=f'{float(mx):.3f} {y_curb:.3f} 0.54 {float(mx):.3f} {y_curb:.3f} 0.57',
            size='0.024', material='mat_go2_amber', contype='0', conaffinity='0',
        )
        # Subtle recessed courtyard distance tick flush on floor (visual-only)
        ET.SubElement(
            wb, 'geom', name=f'vis_tick_{mx + 2}', type='box',
            pos=f'{float(mx):.3f} 0.95 0.0005', size='0.012 0.22 0.0005',
            material='mat_shadow_lip', contype='0', conaffinity='0',
        )

    # Go2 articulated tree (exact kinematic chain matching build_go2_rigid_quadruped_graph)
    z0 = GO2_L_THIGH * math.cos(0.80) + GO2_L_CALF * math.cos(0.80 - 1.50) + GO2_R_FOOT
    torso = ET.SubElement(wb, 'body', name='torso', pos=f'0 0 {z0:.6f}')
    ET.SubElement(torso, 'freejoint', name='root_free')
    ET.SubElement(torso, 'inertial', pos='0 0 0', mass='6.92', diaginertia='0.0244 0.0981 0.1077')

    # Sculpted Go2 torso chassis (all visual-only contype=0)
    ET.SubElement(
        torso, 'geom', name='torso_core', type='box', pos='0 0 -0.012',
        size='0.185 0.056 0.036', material='mat_go2_dark', contype='0', conaffinity='0',
    )
    ET.SubElement(
        torso, 'geom', name='torso_shell_mid', type='box', pos='-0.004 0 0.024',
        size='0.160 0.056 0.030', material='mat_go2_white', contype='0', conaffinity='0',
    )
    ET.SubElement(
        torso, 'geom', name='torso_shell_front', type='capsule',
        fromto='0.115 0 0.020 0.212 0 0.010', size='0.047',
        material='mat_go2_white', contype='0', conaffinity='0',
    )
    ET.SubElement(
        torso, 'geom', name='torso_shell_rear', type='capsule',
        fromto='-0.120 0 0.022 -0.212 0 0.014', size='0.044',
        material='mat_go2_white', contype='0', conaffinity='0',
    )
    for side_lbl, ys in (('L', +1.0), ('R', -1.0)):
        ET.SubElement(
            torso, 'geom', name=f'torso_flank_{side_lbl}', type='capsule',
            fromto=f'-0.155 {ys * 0.054:.4f} 0.014 0.155 {ys * 0.054:.4f} 0.014',
            size='0.022', material='mat_go2_white', contype='0', conaffinity='0',
        )
        ET.SubElement(
            torso, 'geom', name=f'torso_stripe_{side_lbl}', type='box',
            pos=f'0.0 {ys * 0.075:.4f} 0.014', size='0.120 0.003 0.006',
            material='mat_go2_amber', contype='0', conaffinity='0',
        )
    ET.SubElement(
        torso, 'geom', name='torso_top_deck', type='box', pos='-0.008 0 0.055',
        size='0.115 0.036 0.009', material='mat_go2_carbon', contype='0', conaffinity='0',
    )
    # Front sensor visor, chin 4D LiDAR dome, and LED bar
    ET.SubElement(
        torso, 'geom', name='torso_visor', type='ellipsoid', pos='0.240 0 -0.003',
        size='0.038 0.043 0.030', material='mat_go2_visor', contype='0', conaffinity='0',
    )
    ET.SubElement(
        torso, 'geom', name='torso_lidar_housing', type='cylinder',
        fromto='0.248 0 -0.046 0.248 0 -0.014', size='0.025',
        material='mat_go2_dark', contype='0', conaffinity='0',
    )
    ET.SubElement(
        torso, 'geom', name='torso_lidar_ring', type='cylinder',
        fromto='0.248 0 -0.034 0.248 0 -0.027', size='0.0265',
        material='mat_go2_amber', contype='0', conaffinity='0',
    )
    ET.SubElement(
        torso, 'geom', name='torso_led_bar', type='box', pos='0.258 0 0.016',
        size='0.005 0.030 0.004', material='mat_go2_led', contype='0', conaffinity='0',
    )

    for leg_lbl, xs, ys in GO2_LEGS:
        hip = ET.SubElement(
            torso, 'body', name=f'{leg_lbl}_hip',
            pos=f'{xs * GO2_HALF_WB:.6f} {ys * GO2_HALF_HIP_Y:.6f} 0',
        )
        ET.SubElement(hip, 'joint', name=f'{leg_lbl}_hip_joint', type='hinge', axis='1 0 0', range='-1.0472 1.0472')
        ET.SubElement(hip, 'inertial', pos=f'0 {ys * 0.02:.4f} 0', mass='0.68', diaginertia='0.00048 0.00088 0.00048')
        ET.SubElement(
            hip, 'geom', name=f'{leg_lbl}_hip_motor', type='cylinder',
            fromto='-0.044 0 0 0.044 0 0', size='0.040',
            material='mat_go2_dark', contype='0', conaffinity='0',
        )
        ET.SubElement(
            hip, 'geom', name=f'{leg_lbl}_hip_ring', type='cylinder',
            fromto=f'{xs * 0.038:.4f} 0 0 {xs * 0.046:.4f} 0 0', size='0.0415',
            material='mat_go2_amber', contype='0', conaffinity='0',
        )
        ET.SubElement(
            hip, 'geom', name=f'{leg_lbl}_hip_yoke', type='capsule',
            fromto=f'0 0 0 0 {ys * (GO2_ABD_OFF_Y - 0.010):.4f} 0', size='0.025',
            material='mat_go2_white', contype='0', conaffinity='0',
        )

        thigh = ET.SubElement(
            hip, 'body', name=f'{leg_lbl}_thigh',
            pos=f'0 {ys * GO2_ABD_OFF_Y:.6f} 0',
        )
        ET.SubElement(thigh, 'joint', name=f'{leg_lbl}_thigh_joint', type='hinge', axis='0 1 0', range='-1.57 3.49')
        ET.SubElement(thigh, 'inertial', pos='0 0 -0.08', mass='1.15', diaginertia='0.0058 0.0058 0.0012')
        ET.SubElement(
            thigh, 'geom', name=f'{leg_lbl}_thigh_drum', type='cylinder',
            fromto='0 -0.022 0 0 0.022 0', size='0.043',
            material='mat_go2_dark', contype='0', conaffinity='0',
        )
        ET.SubElement(
            thigh, 'geom', name=f'{leg_lbl}_thigh_cap', type='cylinder',
            fromto=f'0 {ys * 0.020:.4f} 0 0 {ys * 0.026:.4f} 0', size='0.031',
            material='mat_go2_amber', contype='0', conaffinity='0',
        )
        ET.SubElement(
            thigh, 'geom', name=f'{leg_lbl}_thigh_shell', type='capsule',
            fromto=f'0.005 {ys * 0.007:.4f} -0.022 0.004 {ys * 0.003:.4f} -0.186', size='0.023',
            material='mat_go2_white', contype='0', conaffinity='0',
        )
        ET.SubElement(
            thigh, 'geom', name=f'{leg_lbl}_thigh_spar', type='capsule',
            fromto=f'-0.007 {-ys * 0.004:.4f} -0.012 -0.003 0 -0.205', size='0.016',
            material='mat_go2_dark', contype='0', conaffinity='0',
        )
        ET.SubElement(
            thigh, 'geom', name=f'{leg_lbl}_knee_hub', type='cylinder',
            fromto=f'0 -0.018 {-GO2_L_THIGH:.6f} 0 0.018 {-GO2_L_THIGH:.6f}', size='0.021',
            material='mat_go2_dark', contype='0', conaffinity='0',
        )

        calf = ET.SubElement(
            thigh, 'body', name=f'{leg_lbl}_calf',
            pos=f'0 0 {-GO2_L_THIGH:.6f}',
        )
        ET.SubElement(calf, 'joint', name=f'{leg_lbl}_calf_joint', type='hinge', axis='0 1 0', range='-2.7227 -0.8377')
        ET.SubElement(calf, 'inertial', pos='0 0 -0.1065', mass='0.154', diaginertia='0.0011 0.0011 0.00012')
        ET.SubElement(
            calf, 'geom', name=f'{leg_lbl}_calf_upper', type='capsule',
            fromto='0 0 -0.012 0 0 -0.095', size='0.016',
            material='mat_go2_carbon', contype='0', conaffinity='0',
        )
        ET.SubElement(
            calf, 'geom', name=f'{leg_lbl}_calf_lower', type='capsule',
            fromto='0 0 -0.090 0 0 -0.202', size='0.0115',
            material='mat_go2_dark', contype='0', conaffinity='0',
        )
        ET.SubElement(
            calf, 'geom', name=f'{leg_lbl}_ankle_collar', type='cylinder',
            fromto='0 0 -0.180 0 0 -0.191', size='0.014',
            material='mat_go2_amber', contype='0', conaffinity='0',
        )
        ET.SubElement(
            calf, 'geom', name=f'{leg_lbl}_foot_geom', type='sphere',
            pos=f'0 0 {-GO2_L_CALF:.6f}', size=f'{GO2_R_FOOT:.4f}',
            material='mat_go2_rubber', contype='0', conaffinity='0',
        )
        ET.SubElement(calf, 'site', name=f'{leg_lbl}_foot_site', pos=f'0 0 {-GO2_L_CALF:.6f}', size='0.005')

    return ET.tostring(root, encoding='unicode')


def _load_hud_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ('C:/Windows/Fonts/segoeuib.ttf', 'C:/Windows/Fonts/arialbd.ttf')
        if bold
        else ('C:/Windows/Fonts/segoeui.ttf', 'C:/Windows/Fonts/arial.ttf')
    )
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size)
            except OSError:
                pass
    return ImageFont.load_default()


def _draw_telemetry_hud(
    frame_rgb: np.ndarray,
    *,
    t_s: float,
    vx_m_s: float,
    cmd_vx_m_s: float,
    height_m: float,
    tilt_deg: float,
    foot_contacts: np.ndarray,
    title: str = 'Go2 Quadruped Trot',
) -> np.ndarray:
    """Overlay crisp minimalist telemetry badge and 4-foot diagonal gait indicator."""
    im = Image.fromarray(frame_rgb).convert('RGBA')
    overlay = Image.new('RGBA', im.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    W, H = im.size
    sc = W / 960.0

    font_title = _load_hud_font(max(14, int(round(19 * sc))), bold=True)
    font_val = _load_hud_font(max(12, int(round(15 * sc))), bold=False)
    font_small = _load_hud_font(max(11, int(round(13 * sc))), bold=True)

    # Top-left clean telemetry card
    pad = int(round(16 * sc))
    box_w = int(round(470 * sc))
    box_h = int(round(68 * sc))
    draw.rounded_rectangle(
        (pad, pad, pad + box_w, pad + box_h),
        radius=int(round(10 * sc)),
        fill=(18, 22, 28, 200),
        outline=(255, 255, 255, 42),
        width=1,
    )
    # Amber accent bar on left edge
    draw.rounded_rectangle(
        (pad + int(round(8 * sc)), pad + int(round(10 * sc)),
         pad + int(round(12 * sc)), pad + box_h - int(round(10 * sc))),
        radius=2,
        fill=(228, 152, 42, 255),
    )
    tx = pad + int(round(22 * sc))
    draw.text((tx, pad + int(round(9 * sc))), title, fill=(244, 246, 250, 255), font=font_title)
    metrics_str = (
        f'Speed {vx_m_s:.2f} / {cmd_vx_m_s:.2f} m/s   |   '
        f'Height {height_m:.2f} m   |   '
        f'Tilt {tilt_deg:.1f} deg   |   '
        f'{t_s:.2f} s'
    )
    draw.text((tx, pad + int(round(37 * sc))), metrics_str, fill=(210, 218, 228, 255), font=font_val)

    # Top-right compact 4-foot stance gait badge
    g_w = int(round(182 * sc))
    g_h = int(round(52 * sc))
    gx0 = W - pad - g_w
    draw.rounded_rectangle(
        (gx0, pad, gx0 + g_w, pad + g_h),
        radius=int(round(10 * sc)),
        fill=(18, 22, 28, 200),
        outline=(255, 255, 255, 42),
        width=1,
    )
    labels = ('FL', 'FR', 'RL', 'RR')
    r_dot = int(round(7 * sc))
    for i, lbl in enumerate(labels):
        cx = gx0 + int(round((28 + i * 42) * sc))
        cy = pad + int(round(19 * sc))
        active = bool(foot_contacts[i] > 0.5)
        fill_c = (232, 156, 44, 255) if active else (56, 62, 72, 180)
        out_c = (255, 210, 120, 255) if active else (130, 140, 155, 190)
        draw.ellipse((cx - r_dot, cy - r_dot, cx + r_dot, cy + r_dot), fill=fill_c, outline=out_c, width=2)
        draw.text((cx - int(round(9 * sc)), pad + int(round(31 * sc))), lbl, fill=(220, 226, 234, 255), font=font_small)

    out = Image.alpha_composite(im, overlay).convert('RGB')
    return np.asarray(out, dtype=np.uint8)


def render_go2_studio_video(
    traj: dict[str, np.ndarray],
    mp4_path: Path,
    keyframes_path: Path,
    *,
    width: int = 960,
    height: int = 540,
    fps: int = 25,
    render_every: int = 2,
    cast_shadow: bool = True,
) -> dict[str, Any]:
    """Render studio-lit MuJoCo 3.5+ H.264 MP4 + 2x4 keyframe contact sheet from a Go2 rollout trajectory."""
    import imageio.v2 as imageio
    import mujoco

    q_hist = traj['q']                 # [T, 19] ([px,py,pz,qx,qy,qz,qw, q_j(12)])
    vx_hist = traj['vx']               # [T]
    cmd_vx_hist = traj['cmd_vx']       # [T]
    h_hist = traj['height']            # [T]
    tilt_hist = traj['tilt_deg']       # [T]
    fc_hist = traj['foot_contact']     # [T, 4]
    dt_step = float(traj['step_dt'])
    T = int(q_hist.shape[0])

    max_x = float(np.max(q_hist[:, 0])) + 3.0
    xml_str = build_go2_studio_mjcf_xml(
        width=width,
        height=height,
        cast_shadow=cast_shadow,
        track_length_m=max(10.0, max_x),
    )
    model = mujoco.MjModel.from_xml_string(xml_str)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=height, width=width)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    # Open -Y side, front-quarter tracking angle showing visor, all 4 legs, and crisp terrazzo shadows
    cam.azimuth = 122.0
    cam.elevation = -16.5
    cam.distance = 1.62
    look = np.array([float(q_hist[0, 0]) + 0.12, float(q_hist[0, 1]), 0.27], dtype=np.float64)

    mp4_path = Path(mp4_path)
    keyframes_path = Path(keyframes_path)
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    keyframes_path.parent.mkdir(parents=True, exist_ok=True)

    frames: list[np.ndarray] = []
    frame_times: list[float] = []
    with imageio.get_writer(
        str(mp4_path),
        fps=fps,
        codec='libx264',
        quality=8,
        macro_block_size=16,
    ) as writer:
        for t in range(0, T, max(1, int(render_every))):
            qt = q_hist[t]
            data.qpos[0:3] = qt[0:3]
            # Featherstone xyzw -> MuJoCo wxyz
            data.qpos[3] = qt[6]
            data.qpos[4:7] = qt[3:6]
            data.qpos[7:19] = qt[7:19]
            mujoco.mj_forward(model, data)

            target_look = np.array([float(qt[0]) + 0.14, float(qt[1]), 0.27], dtype=np.float64)
            look = 0.85 * look + 0.15 * target_look
            cam.lookat[:] = look

            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
            hud_rgb = _draw_telemetry_hud(
                rgb,
                t_s=t * dt_step,
                vx_m_s=float(vx_hist[t]),
                cmd_vx_m_s=float(cmd_vx_hist[t]),
                height_m=float(h_hist[t]),
                tilt_deg=float(tilt_hist[t]),
                foot_contacts=fc_hist[t],
            )
            writer.append_data(hud_rgb)
            frames.append(hud_rgb)
            frame_times.append(t * dt_step)

    renderer.close()

    # Build crisp 2x4 keyframe contact sheet (8 evenly spaced mid-trot frames)
    n_fr = len(frames)
    if n_fr >= 8:
        idxs = np.linspace(max(1, int(0.07 * n_fr)), n_fr - 1, 8).round().astype(int).tolist()
    else:
        idxs = [min(i, max(n_fr - 1, 0)) for i in range(8)]

    tw, th = 480, 270
    gap = 8
    sheet = Image.new('RGB', (4 * tw + 5 * gap, 2 * th + 3 * gap), (20, 24, 30))
    for k, fi in enumerate(idxs):
        r, c = divmod(k, 4)
        tile = Image.fromarray(frames[fi]).resize((tw, th), Image.Resampling.LANCZOS)
        sheet.paste(tile, (gap + c * (tw + gap), gap + r * (th + gap)))
    sheet.save(keyframes_path)

    return {
        'mp4_path': str(mp4_path),
        'keyframes_path': str(keyframes_path),
        'num_frames': n_fr,
        'duration_s': float((T - 1) * dt_step),
        'resolution': f'{width}x{height}',
        'fps': fps,
    }


# ---------------------------------------------------------------------------
# Deterministic Go2 Rollout Evaluation & Gait Diagnostics
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_go2_policy(
    model: torch.nn.Module,
    *,
    cmd_vx: float = 1.0,
    cmd_vy: float = 0.0,
    cmd_wz: float = 0.0,
    duration_s: float = 6.0,
    terrain: str = 'flat',
    use_height_scan: bool = False,
    device: str = 'cuda',
    seed: int = 0,
    num_eval_envs: int = 16,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """Run deterministic policy rollout and compute tracking, posture, gait air-time, and fall metrics."""
    from flexgraph.lab.fast_quadruped import FusedGo2QuadrupedEnv, Go2CommandRanges

    eval_env = FusedGo2QuadrupedEnv(
        num_envs=num_eval_envs,
        terrain=terrain,
        dt=0.005,
        decimation=4,
        episode_length_s=max(duration_s + 2.0, 10.0),
        use_height_scan=use_height_scan,
        enable_dr=False,
        enable_pushes=False,
        obs_noise=False,
        command_ranges=Go2CommandRanges(
            lin_vel_x=(cmd_vx, cmd_vx),
            lin_vel_y=(cmd_vy, cmd_vy),
            ang_vel_z=(cmd_wz, cmd_wz),
        ),
        device=device,
        seed=seed,
    )
    eval_env.reset(randomize_pose=False)
    eval_env.set_commands(cmd_vx, cmd_vy, cmd_wz)

    steps = int(round(duration_s / eval_env.step_dt))
    q_hist = np.zeros((steps, 19), dtype=np.float32)
    vx_hist = np.zeros((steps,), dtype=np.float32)
    cmd_hist = np.full((steps,), float(cmd_vx), dtype=np.float32)
    h_hist = np.zeros((steps,), dtype=np.float32)
    tilt_hist = np.zeros((steps,), dtype=np.float32)
    fc_hist = np.zeros((steps, 4), dtype=np.float32)

    falls_any = torch.zeros((num_eval_envs,), device=eval_env.device, dtype=torch.bool)
    vx_all: list[float] = []
    vx_err_all: list[float] = []
    h_all: list[float] = []
    tilt_all: list[float] = []
    air_samples: list[float] = []
    foot_contact_fracs: list[np.ndarray] = []

    prev_contact = np.ones((num_eval_envs, 4), dtype=bool)
    cur_air = np.zeros((num_eval_envs, 4), dtype=np.float32)
    swing_events = 0

    model.eval()
    for t in range(steps):
        act = model.act_inference(eval_env.obs_buf)
        eval_env.step_inplace(act)
        falls_any |= eval_env.term_buf

        # Read telemetry from solver state
        q_now = eval_env.solver.q.detach().cpu().numpy()       # [B, 19]
        qd_now = eval_env.solver.qd.detach().cpu().numpy()     # [B, 18]
        fc_now = eval_env.solver.foot_contact_forces.detach().cpu().numpy()  # [B, 4, 3]
        f_mag = np.linalg.norm(fc_now, axis=-1)                # [B, 4]
        in_c = f_mag > 1.0

        # Track genuine cyclic foot air times across all eval envs
        first_c = in_c & (~prev_contact)
        if t > int(0.5 / eval_env.step_dt):
            for bi in range(num_eval_envs):
                for fi in range(4):
                    if first_c[bi, fi] and cur_air[bi, fi] >= eval_env.step_dt:
                        air_samples.append(float(cur_air[bi, fi]))
                        swing_events += 1
        cur_air = np.where(in_c, 0.0, cur_air + eval_env.step_dt)
        prev_contact = in_c

        # Roll/pitch tilt from projected gravity gz = 2*(qx^2 + qy^2) - 1
        qx = q_now[:, 3]
        qy = q_now[:, 4]
        cos_tilt = np.clip(1.0 - 2.0 * (qx * qx + qy * qy), -1.0, 1.0)
        tilt_deg = np.degrees(np.arccos(cos_tilt))

        vx_b = qd_now[:, 3]
        z_b = q_now[:, 2]

        # Record env 0 trajectory for video
        q_hist[t] = q_now[0]
        vx_hist[t] = float(vx_b[0])
        h_hist[t] = float(z_b[0])
        tilt_hist[t] = float(tilt_deg[0])
        fc_hist[t] = in_c[0].astype(np.float32)

        # Steady-state stats after 0.6 s acceleration ramp
        if t >= int(0.6 / eval_env.step_dt):
            vx_all.append(float(np.mean(vx_b)))
            vx_err_all.append(float(np.mean(np.abs(vx_b - cmd_vx))))
            h_all.append(float(np.mean(z_b)))
            tilt_all.append(float(np.mean(tilt_deg)))
            foot_contact_fracs.append(in_c.mean(axis=0))

    # Diagonal trot correlation: corr(FL, RR) & corr(FR, RL) vs anti-phase corr(FL, FR)
    ss_start = int(0.6 / eval_env.step_dt)
    fc0 = fc_hist[ss_start:]
    diag_agree = float(0.5 * (np.mean(fc0[:, 0] == fc0[:, 3]) + np.mean(fc0[:, 1] == fc0[:, 2])))
    lr_anti = float(0.5 * (np.mean(fc0[:, 0] != fc0[:, 1]) + np.mean(fc0[:, 2] != fc0[:, 3])))
    mean_duty = float(np.mean(foot_contact_fracs)) if foot_contact_fracs else 1.0

    metrics = {
        'cmd_vx_m_s': float(cmd_vx),
        'mean_vx_m_s': float(np.mean(vx_all)) if vx_all else 0.0,
        'env0_vx_m_s': float(np.mean(vx_hist[ss_start:])),
        'vx_mae_m_s': float(np.mean(vx_err_all)) if vx_err_all else 99.0,
        'distance_x_m': float(q_hist[-1, 0] - q_hist[0, 0]),
        'mean_height_m': float(np.mean(h_all)) if h_all else 0.0,
        'min_height_m': float(np.min(h_hist[ss_start:])),
        'mean_tilt_deg': float(np.mean(tilt_all)) if tilt_all else 90.0,
        'max_tilt_deg': float(np.max(tilt_hist[ss_start:])),
        'mean_air_time_s': float(np.mean(air_samples)) if air_samples else 0.0,
        'swing_events_per_leg_s': float(swing_events) / max(num_eval_envs * 4 * (duration_s - 0.5), 1e-6),
        'mean_duty_factor': mean_duty,
        'diag_trot_sync': diag_agree,
        'lr_antiphase_frac': lr_anti,
        'falls': int(falls_any.sum().item()),
        'num_eval_envs': int(num_eval_envs),
        'eval_duration_s': float(duration_s),
    }
    traj = {
        'q': q_hist,
        'vx': vx_hist,
        'cmd_vx': cmd_hist,
        'height': h_hist,
        'tilt_deg': tilt_hist,
        'foot_contact': fc_hist,
        'step_dt': np.float32(eval_env.step_dt),
    }
    return metrics, traj


# ---------------------------------------------------------------------------
# Main Training + Benchmark + Showcase CLI
# ---------------------------------------------------------------------------
def train_go2_fast(args: argparse.Namespace) -> dict[str, Any]:
    from flexgraph.lab.fast_ppo import FastGpuPPO, FastPPOConfig
    from flexgraph.lab.fast_quadruped import FusedGo2QuadrupedEnv, Go2CommandRanges

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    env = FusedGo2QuadrupedEnv(
        num_envs=args.num_envs,
        terrain=args.terrain,
        dt=0.005,
        decimation=4,
        episode_length_s=20.0,
        use_height_scan=args.height_scan,
        pgs_iters=args.pgs_iters,
        enable_dr=not args.no_dr,
        enable_pushes=not args.no_pushes,
        obs_noise=not args.no_noise,
        command_ranges=Go2CommandRanges(
            lin_vel_x=(args.cmd_vx_min, args.cmd_vx_max),
            lin_vel_y=(-0.25, 0.25),
            ang_vel_z=(-0.6, 0.6),
        ),
        device=device,
        seed=args.seed,
    )

    ppo_cfg = FastPPOConfig(
        horizon=args.horizon,
        epochs=args.epochs,
        num_minibatches=args.minibatches,
        lr=args.lr,
        min_lr=args.min_lr,
        desired_kl=args.desired_kl,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        entropy_coef=args.entropy_coef,
        sym_coef=args.sym_coef,
        initial_std=args.initial_std,
        min_std=0.12,
        actor_hidden_dims=(512, 256, 128),
        critic_hidden_dims=(512, 256, 128),
        activation=args.activation,
        use_cuda_graph=not args.no_cuda_graph,
        capture_rollout_graph=not args.no_cuda_graph,
        amp_bf16=not args.no_amp,
        symmetry_aug=not args.no_sym,
        seed=args.seed,
    )
    trainer = FastGpuPPO(env, ppo_cfg)

    # 1. Measure pure rollout throughput (act + 4-substep Featherstone + fused obs/rew/reset)
    for _ in range(5):
        trainer.step_rollout_once()
    if device == 'cuda':
        torch.cuda.synchronize()
    bench_steps = 80
    t_b0 = time.perf_counter()
    for _ in range(bench_steps):
        trainer.step_rollout_once()
    if device == 'cuda':
        torch.cuda.synchronize()
    t_b1 = time.perf_counter()
    rollout_policy_sps = (bench_steps * args.num_envs) / max(t_b1 - t_b0, 1e-9)
    rollout_substep_sps = rollout_policy_sps * env.decimation
    print(
        f'[Bench B={args.num_envs}] policy_sps={rollout_policy_sps:,.0f} steps/s '
        f'| physics_substeps={rollout_substep_sps:,.0f} substeps/s '
        f'| cg_step={trainer.cg_step is not None} cg_rollout={trainer.cg_rollout is not None} '
        f'cg_ppo={trainer.cg_ppo is not None}',
        flush=True,
    )

    # Reset cleanly before training timer starts
    env.reset()

    def _on_log(m: dict[str, float]) -> None:
        it = int(m['iteration'])
        print(
            f'iter {it:4d}/{args.iterations} | steps={int(m["total_steps"]):8,d} '
            f'| rew={m["mean_reward"]:+.4f} | term={m["term_rate"]*100:.2f}% '
            f'| kl={m["kl"]:.4f} | std={m["mean_std"]:.3f} | lr={m["lr"]:.2e} '
            f'| sps={m["sps"]:,.0f}',
            flush=True,
        )

    train_res = trainer.train(
        args.iterations,
        log_interval=args.log_interval,
        callback=_on_log,
    )
    print(
        f'[Train Done] {train_res["steps"]:,d} steps in {train_res["wall_s"]:.2f}s '
        f'-> end-to-end PPO sps={train_res["sps"]:,.0f} steps/s',
        flush=True,
    )

    ckpt_path = Path(args.checkpoint)
    trainer.save(ckpt_path, extra={'terrain': args.terrain, 'train_res': train_res})

    # 2. Deterministic evaluation rollout
    eval_metrics, traj = evaluate_go2_policy(
        trainer.model,
        cmd_vx=args.eval_vx,
        duration_s=args.eval_duration,
        terrain=args.terrain,
        use_height_scan=args.height_scan,
        device=device,
        seed=args.seed + 100,
    )
    print('[Eval Metrics]', json.dumps(eval_metrics, indent=2), flush=True)

    render_info: dict[str, Any] = {}
    if not args.no_video:
        out_dir = Path(args.artifact_dir)
        mp4_path = out_dir / 'go2_flexgraph_trot.mp4'
        kf_path = out_dir / 'go2_flexgraph_keyframes.png'
        render_info = render_go2_studio_video(
            traj,
            mp4_path,
            kf_path,
            width=args.video_width,
            height=args.video_height,
            fps=25,
            render_every=2,
            cast_shadow=True,
        )
        print('[Studio Video]', json.dumps(render_info, indent=2), flush=True)

    summary = {
        'num_envs': args.num_envs,
        'rollout_policy_sps': rollout_policy_sps,
        'physics_substeps_sps': rollout_substep_sps,
        'ppo_sps': train_res['sps'],
        'train_wall_s': train_res['wall_s'],
        'train_steps': train_res['steps'],
        'eval': eval_metrics,
        'video': render_info,
        'checkpoint': str(ckpt_path),
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description='Train & render Go2 quadruped via Fused Featherstone + CUDAGraph PPO')
    ap.add_argument('--num-envs', type=int, default=4096)
    ap.add_argument('--terrain', type=str, default='flat', choices=('flat', 'rough', 'stairs'))
    ap.add_argument('--height-scan', action='store_true')
    ap.add_argument('--iterations', type=int, default=200)
    ap.add_argument('--horizon', type=int, default=24)
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--minibatches', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--min-lr', type=float, default=3e-4)
    ap.add_argument('--desired-kl', type=float, default=0.015)
    ap.add_argument('--entropy-coef', type=float, default=0.005)
    ap.add_argument('--sym-coef', type=float, default=0.10)
    ap.add_argument('--initial-std', type=float, default=0.80)
    ap.add_argument('--activation', type=str, default='elu')
    ap.add_argument('--pgs-iters', type=int, default=8)
    ap.add_argument('--cmd-vx-min', type=float, default=0.6)
    ap.add_argument('--cmd-vx-max', type=float, default=1.3)
    ap.add_argument('--eval-vx', type=float, default=1.0)
    ap.add_argument('--eval-duration', type=float, default=6.0)
    ap.add_argument('--log-interval', type=int, default=20)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--checkpoint', type=str, default=str(DEFAULT_CKPT_PATH))
    ap.add_argument('--artifact-dir', type=str, default=str(DEFAULT_ARTIFACT_DIR))
    ap.add_argument('--video-width', type=int, default=960)
    ap.add_argument('--video-height', type=int, default=544)
    ap.add_argument('--no-dr', action='store_true')
    ap.add_argument('--no-pushes', action='store_true')
    ap.add_argument('--no-noise', action='store_true')
    ap.add_argument('--no-sym', action='store_true')
    ap.add_argument('--no-cuda-graph', action='store_true')
    ap.add_argument('--no-amp', action='store_true')
    ap.add_argument('--no-video', action='store_true')
    args = ap.parse_args()
    train_go2_fast(args)


if __name__ == '__main__':
    main()
