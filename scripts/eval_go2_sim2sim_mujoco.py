"""Zero-Shot Sim2Sim Validation of FlexGraph-Trained Go2 Policy in Independent MuJoCo 4.1+ Physics.

Builds an authentic MuJoCo MJCF rigid-body Go2 physics model directly from
``build_go2_rigid_quadruped_graph()`` (exact masses, COMs, inertia tensors, joint transforms,
joint axes/limits, rubber sphere feet r=0.022 m mu=1.0, limb capsules, dt=0.005 s, decimation=4,
explicit speed-derated PD torque actuators -> real ``mj_step`` dynamics, zero kinematic replay),
verifies convention parity against ``FeatherstoneGpuSolver``, evaluates the zero-shot policy
``runs/go2_fast/go2_fast_policy.pt`` across 4 locomotion commands side-by-side against FlexGraph,
and renders a studio-lit MuJoCo showcase video + 2x4 keyframe contact sheet.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
from typing import Any
import xml.etree.ElementTree as ET

import mujoco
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
    inject_studio_lighting_and_assets,
)

from flexgraph.featherstone import (
    FeatherstoneGpuSolver,
    build_go2_rigid_quadruped_graph,
    compile_articulation_tree,
)
from flexgraph.lab.fast_ppo import AsymmetricActorCritic
from flexgraph.lab.fast_quadruped import FusedGo2QuadrupedEnv, Go2CommandRanges

DEFAULT_CKPT_PATH = Path('runs/go2_fast/go2_fast_policy.pt')
DEFAULT_ARTIFACT_DIR = Path(
    os.environ.get('SERPWORM_ARTIFACT_DIR', str(Path(__file__).resolve().parents[1] / 'runs' / 'artifacts'))
)
GO2_LEGS = (
    ('FL', +1.0, +1.0),
    ('FR', +1.0, -1.0),
    ('RL', -1.0, +1.0),
    ('RR', -1.0, -1.0),
)


# ---------------------------------------------------------------------------
# 1. Exact Programmatic MuJoCo Go2 Physics + Studio Visual MJCF Builder
# ---------------------------------------------------------------------------
def build_go2_mujoco_physics_xml(
    *,
    dt: float = 0.005,
    integrator: str = 'implicitfast',
    with_studio_visuals: bool = True,
    width: int = 960,
    height: int = 544,
    cast_shadow: bool = True,
    track_length_m: float = 14.0,
) -> tuple[str, dict[str, Any]]:
    """Build exact MuJoCo MJCF directly from ``build_go2_rigid_quadruped_graph()``."""
    graph = build_go2_rigid_quadruped_graph()
    tree = compile_articulation_tree(graph)

    root = ET.Element('mujoco', model='go2_sim2sim_physics')
    ET.SubElement(root, 'compiler', angle='radian', coordinate='local', autolimits='true')
    ET.SubElement(
        root, 'option',
        timestep=f'{float(dt):.6f}',
        gravity=f'{graph.gravity[0]:.6f} {graph.gravity[1]:.6f} {graph.gravity[2]:.6f}',
        integrator=str(integrator),
        iterations='50',
        tolerance='1e-8',
    )

    asset = ET.SubElement(root, 'asset')
    wb = ET.SubElement(root, 'worldbody')

    if with_studio_visuals:
        inject_studio_lighting_and_assets(root, width=width, height=height, cast_shadow=cast_shadow)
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

    # World ground plane: contype=2 conaffinity=1 (collides with all robot geoms contype=1 conaffinity=2;
    # robot geoms do not self-collide, matching FeatherstoneGpuSolver's world-SDF contact topology exactly).
    # Ground friction is set low (0.01) so MuJoCo's max-combine uses each collider's exact mu (foot=1.0, limb=0.6)!
    g_kw: dict[str, str] = {
        'name': 'ground_plane',
        'type': 'plane',
        'size': '45 45 0.1',
        'pos': '0 0 0',
        'contype': '2',
        'conaffinity': '1',
        'condim': '3',
        'friction': '0.01 0.005 0.0001',
    }
    if with_studio_visuals:
        g_kw['material'] = 'mat_floor'
    ET.SubElement(wb, 'geom', **g_kw)

    if with_studio_visuals:
        # Far-side (+Y only, contype=0) architectural curb & 1-meter pacing bollards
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
            ET.SubElement(
                wb, 'geom', name=f'vis_tick_{mx + 2}', type='box',
                pos=f'{float(mx):.3f} 0.95 0.0005', size='0.012 0.22 0.0005',
                material='mat_shadow_lip', contype='0', conaffinity='0',
            )

    # Index colliders by tree body_id
    caps_by_body: dict[int, list[Any]] = {}
    for col in tree.colliders:
        caps_by_body.setdefault(int(col.body_id), []).append(col)

    def _add_body_colliders(elem: ET.Element, tb: int) -> None:
        for col in caps_by_body.get(tb, ()):
            if col.is_sphere:
                ET.SubElement(
                    elem, 'geom',
                    name=f'{col.name}_col',
                    type='sphere',
                    pos=f'{col.p_a[0]:.6f} {col.p_a[1]:.6f} {col.p_a[2]:.6f}',
                    size=f'{col.radius_m:.6f}',
                    contype='1', conaffinity='2', condim='3',
                    friction=f'{col.mu:.4f} 0.005 0.0001',
                    rgba='0.11 0.12 0.14 1' if col.is_foot else '0.3 0.3 0.3 0',
                    group='0' if col.is_foot else '3',
                )
            else:
                ET.SubElement(
                    elem, 'geom',
                    name=f'{col.name}_col',
                    type='capsule',
                    fromto=(
                        f'{col.p_a[0]:.6f} {col.p_a[1]:.6f} {col.p_a[2]:.6f} '
                        f'{col.p_b[0]:.6f} {col.p_b[1]:.6f} {col.p_b[2]:.6f}'
                    ),
                    size=f'{col.radius_m:.6f}',
                    contype='1', conaffinity='2', condim='3',
                    friction=f'{col.mu:.4f} 0.005 0.0001',
                    rgba='0.3 0.3 0.3 0',
                    group='3',
                )

    def _add_inertial(elem: ET.Element, tb: int) -> None:
        cx, cy, cz = tree.com[tb]
        ib = tree.I_body[tb]
        # Fullinertia order in MuJoCo: Ixx Iyy Izz Ixy Ixz Iyz
        ET.SubElement(
            elem, 'inertial',
            pos=f'{cx:.6f} {cy:.6f} {cz:.6f}',
            mass=f'{tree.mass[tb]:.6f}',
            fullinertia=f'{ib[0]:.8f} {ib[4]:.8f} {ib[8]:.8f} {ib[1]:.8f} {ib[2]:.8f} {ib[5]:.8f}',
        )

    # Body 0: Torso (floating base)
    z0 = float(tree.q_default[2])
    torso = ET.SubElement(wb, 'body', name='torso', pos=f'0 0 {z0:.6f}')
    ET.SubElement(torso, 'freejoint', name='root_free')
    _add_inertial(torso, 0)
    _add_body_colliders(torso, 0)

    if with_studio_visuals:
        ET.SubElement(
            torso, 'geom', name='vis_torso_core', type='box', pos='0 0 -0.012',
            size='0.185 0.056 0.036', material='mat_go2_dark', contype='0', conaffinity='0',
        )
        ET.SubElement(
            torso, 'geom', name='vis_torso_shell_mid', type='box', pos='-0.004 0 0.024',
            size='0.160 0.056 0.030', material='mat_go2_white', contype='0', conaffinity='0',
        )
        ET.SubElement(
            torso, 'geom', name='vis_torso_shell_front', type='capsule',
            fromto='0.115 0 0.020 0.212 0 0.010', size='0.047',
            material='mat_go2_white', contype='0', conaffinity='0',
        )
        ET.SubElement(
            torso, 'geom', name='vis_torso_shell_rear', type='capsule',
            fromto='-0.120 0 0.022 -0.212 0 0.014', size='0.044',
            material='mat_go2_white', contype='0', conaffinity='0',
        )
        for side_lbl, ys in (('L', +1.0), ('R', -1.0)):
            ET.SubElement(
                torso, 'geom', name=f'vis_torso_flank_{side_lbl}', type='capsule',
                fromto=f'-0.155 {ys * 0.054:.4f} 0.014 0.155 {ys * 0.054:.4f} 0.014',
                size='0.022', material='mat_go2_white', contype='0', conaffinity='0',
            )
            ET.SubElement(
                torso, 'geom', name=f'vis_torso_stripe_{side_lbl}', type='box',
                pos=f'0.0 {ys * 0.075:.4f} 0.014', size='0.120 0.003 0.006',
                material='mat_go2_amber', contype='0', conaffinity='0',
            )
        ET.SubElement(
            torso, 'geom', name='vis_torso_top_deck', type='box', pos='-0.008 0 0.055',
            size='0.115 0.036 0.009', material='mat_go2_carbon', contype='0', conaffinity='0',
        )
        ET.SubElement(
            torso, 'geom', name='vis_torso_visor', type='ellipsoid', pos='0.240 0 -0.003',
            size='0.038 0.043 0.030', material='mat_go2_visor', contype='0', conaffinity='0',
        )
        ET.SubElement(
            torso, 'geom', name='vis_torso_lidar_housing', type='cylinder',
            fromto='0.248 0 -0.046 0.248 0 -0.014', size='0.025',
            material='mat_go2_dark', contype='0', conaffinity='0',
        )
        ET.SubElement(
            torso, 'geom', name='vis_torso_lidar_ring', type='cylinder',
            fromto='0.248 0 -0.034 0.248 0 -0.027', size='0.0265',
            material='mat_go2_amber', contype='0', conaffinity='0',
        )
        ET.SubElement(
            torso, 'geom', name='vis_torso_led_bar', type='box', pos='0.258 0 0.016',
            size='0.005 0.030 0.004', material='mat_go2_led', contype='0', conaffinity='0',
        )

    actuator = ET.SubElement(root, 'actuator')
    body_elems: dict[int, ET.Element] = {0: torso}
    leg_meta = {lbl: (xs, ys) for lbl, xs, ys in GO2_LEGS}
    L_thigh = float(graph.metadata['thigh_length_m'])
    L_calf = float(graph.metadata['calf_length_m'])
    abd_off_y = 0.0955

    for tb in range(1, tree.n_bodies):
        p_tb = tree.parent[tb]
        px, py, pz = tree.X_T_pos[tb]
        bname = tree.body_names[tb]
        be = ET.SubElement(body_elems[p_tb], 'body', name=bname, pos=f'{px:.6f} {py:.6f} {pz:.6f}')
        body_elems[tb] = be

        ax = tree.axis_local[tb]
        arm = float(tree.armature[tree.v_offset[tb]])
        j_kw: dict[str, str] = {
            'name': tree.joint_names[tb],
            'type': 'hinge',
            'axis': f'{ax[0]:.6f} {ax[1]:.6f} {ax[2]:.6f}',
            'armature': f'{arm:.6f}',
            'damping': '0.0',  # explicit PD damping applied in control law matching Featherstone exactly
        }
        if tree.has_limits[tb]:
            j_kw['limited'] = 'true'
            j_kw['range'] = f'{tree.q_min[tb]:.6f} {tree.q_max[tb]:.6f}'
        ET.SubElement(be, 'joint', **j_kw)
        _add_inertial(be, tb)
        _add_body_colliders(be, tb)

        # Motor actuator matching exact torque limits
        tlim = float(tree.tau_max[tb])
        ET.SubElement(
            actuator, 'motor',
            name=f'{tree.joint_names[tb]}_motor',
            joint=tree.joint_names[tb],
            gear='1',
            ctrllimited='true',
            ctrlrange=f'{-tlim:.6f} {tlim:.6f}',
        )

        # Studio visual shell geoms (strictly contype=0 conaffinity=0 -> zero physics interference)
        leg_lbl = bname.split('_')[0]
        xs, ys = leg_meta[leg_lbl]
        if bname.endswith('_hip') and with_studio_visuals:
            ET.SubElement(
                be, 'geom', name=f'vis_{leg_lbl}_hip_motor', type='cylinder',
                fromto='-0.044 0 0 0.044 0 0', size='0.040',
                material='mat_go2_dark', contype='0', conaffinity='0',
            )
            ET.SubElement(
                be, 'geom', name=f'vis_{leg_lbl}_hip_ring', type='cylinder',
                fromto=f'{xs * 0.038:.4f} 0 0 {xs * 0.046:.4f} 0 0', size='0.0415',
                material='mat_go2_amber', contype='0', conaffinity='0',
            )
            ET.SubElement(
                be, 'geom', name=f'vis_{leg_lbl}_hip_yoke', type='capsule',
                fromto=f'0 0 0 0 {ys * (abd_off_y - 0.010):.4f} 0', size='0.025',
                material='mat_go2_white', contype='0', conaffinity='0',
            )
        elif bname.endswith('_thigh') and with_studio_visuals:
            ET.SubElement(
                be, 'geom', name=f'vis_{leg_lbl}_thigh_drum', type='cylinder',
                fromto='0 -0.022 0 0 0.022 0', size='0.043',
                material='mat_go2_dark', contype='0', conaffinity='0',
            )
            ET.SubElement(
                be, 'geom', name=f'vis_{leg_lbl}_thigh_cap', type='cylinder',
                fromto=f'0 {ys * 0.020:.4f} 0 0 {ys * 0.026:.4f} 0', size='0.031',
                material='mat_go2_amber', contype='0', conaffinity='0',
            )
            ET.SubElement(
                be, 'geom', name=f'vis_{leg_lbl}_thigh_shell', type='capsule',
                fromto=f'0.005 {ys * 0.007:.4f} -0.022 0.004 {ys * 0.003:.4f} -0.186', size='0.023',
                material='mat_go2_white', contype='0', conaffinity='0',
            )
            ET.SubElement(
                be, 'geom', name=f'vis_{leg_lbl}_thigh_spar', type='capsule',
                fromto=f'-0.007 {-ys * 0.004:.4f} -0.012 -0.003 0 -0.205', size='0.016',
                material='mat_go2_dark', contype='0', conaffinity='0',
            )
            ET.SubElement(
                be, 'geom', name=f'vis_{leg_lbl}_knee_hub', type='cylinder',
                fromto=f'0 -0.018 {-L_thigh:.6f} 0 0.018 {-L_thigh:.6f}', size='0.021',
                material='mat_go2_dark', contype='0', conaffinity='0',
            )
        elif bname.endswith('_calf'):
            ET.SubElement(be, 'site', name=f'{leg_lbl}_foot_site', pos=f'0 0 {-L_calf:.6f}', size='0.005')
            if with_studio_visuals:
                ET.SubElement(
                    be, 'geom', name=f'vis_{leg_lbl}_calf_upper', type='capsule',
                    fromto='0 0 -0.012 0 0 -0.095', size='0.016',
                    material='mat_go2_carbon', contype='0', conaffinity='0',
                )
                ET.SubElement(
                    be, 'geom', name=f'vis_{leg_lbl}_calf_lower', type='capsule',
                    fromto='0 0 -0.090 0 0 -0.202', size='0.0115',
                    material='mat_go2_dark', contype='0', conaffinity='0',
                )
                ET.SubElement(
                    be, 'geom', name=f'vis_{leg_lbl}_ankle_collar', type='cylinder',
                    fromto='0 0 -0.180 0 0 -0.191', size='0.014',
                    material='mat_go2_amber', contype='0', conaffinity='0',
                )

    specs = {
        'q_default': np.asarray(tree.q_default, dtype=np.float64),
        'kp': np.asarray([tree.kp[tree.body_of_act[a]] for a in range(12)], dtype=np.float64),
        'kd': np.asarray([tree.kd[tree.body_of_act[a]] for a in range(12)], dtype=np.float64),
        'tau_max': np.asarray([tree.tau_max[tree.body_of_act[a]] for a in range(12)], dtype=np.float64),
        'omega_max': np.asarray([tree.omega_max[tree.body_of_act[a]] for a in range(12)], dtype=np.float64),
        'joint_names': [tree.joint_names[tree.body_of_act[a]] for a in range(12)],
        'total_mass_kg': float(sum(tree.mass)),
    }
    return ET.tostring(root, encoding='unicode'), specs


def load_trained_go2_policy(ckpt_path: Path | str, device: str = 'cpu') -> tuple[AsymmetricActorCritic, dict[str, Any]]:
    """Load trained ``FastGpuPPO`` checkpoint into an eval-mode ``AsymmetricActorCritic``."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get('cfg', {})
    model = AsymmetricActorCritic(
        obs_dim=int(ckpt['obs_dim']),
        critic_obs_dim=int(ckpt['critic_obs_dim']),
        action_dim=int(ckpt['action_dim']),
        actor_hidden_dims=tuple(cfg.get('actor_hidden_dims', (512, 256, 128))),
        critic_hidden_dims=tuple(cfg.get('critic_hidden_dims', (512, 256, 128))),
        activation=str(cfg.get('activation', 'elu')),
        initial_std=float(cfg.get('initial_std', 0.8)),
        min_std=float(cfg.get('min_std', 0.12)),
        max_std=float(cfg.get('max_std', 1.5)),
        normalize_obs=bool(cfg.get('normalize_obs', True)),
        obs_clip=float(cfg.get('obs_clip', 10.0)),
    ).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model, ckpt


# ---------------------------------------------------------------------------
# 2. Convention Parity Verification (MuJoCo vs FeatherstoneGpuSolver)
# ---------------------------------------------------------------------------
def _extract_mujoco_obs_and_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    torso_id: int,
    q_default_j: np.ndarray,
    cmd: np.ndarray,
    last_action: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Extract exact 48D FlexGraph Go2 proprioceptive observation from MuJoCo state."""
    # R_wb maps body -> world; R_bw = R_wb.T maps world -> body
    R_wb = data.xmat[torso_id].reshape(3, 3)
    R_bw = R_wb.T

    # MuJoCo freejoint qvel[0:3] = world linear vel of body frame; qvel[3:6] = body-frame angular vel
    v_lin_b = R_bw @ data.qvel[0:3]
    w_ang_b = data.qvel[3:6].copy()
    g_b = R_bw @ np.array([0.0, 0.0, -1.0], dtype=np.float64)

    q_j = data.qpos[7:19]
    qd_j = data.qvel[6:18]
    q_rel = q_j - q_default_j

    obs = np.empty(48, dtype=np.float32)
    obs[0:3] = v_lin_b * 2.0
    obs[3:6] = w_ang_b * 0.25
    obs[6:9] = g_b
    obs[9] = cmd[0] * 2.0
    obs[10] = cmd[1] * 2.0
    obs[11] = cmd[2] * 0.25
    obs[12:24] = q_rel
    obs[24:36] = qd_j * 0.05
    obs[36:48] = last_action

    # Quaternion wxyz -> xyzw for unified telemetry
    qw, qx, qy, qz = data.qpos[3:7]
    cos_tilt = float(np.clip(-g_b[2], -1.0, 1.0))
    tilt_deg = float(math.degrees(math.acos(cos_tilt)))

    state = {
        'pos': data.qpos[0:3].copy(),
        'quat_xyzw': np.array([qx, qy, qz, qw], dtype=np.float64),
        'v_lin_b': v_lin_b,
        'w_ang_b': w_ang_b,
        'g_b': g_b,
        'tilt_deg': tilt_deg,
    }
    return obs, state


def verify_convention_parity(dt: float = 0.005) -> dict[str, float]:
    """Verify exact mass, FK, velocity-frame, obs, and passive settle parity vs FeatherstoneGpuSolver."""
    xml_str, specs = build_go2_mujoco_physics_xml(dt=dt, with_studio_visuals=False)
    mj_model = mujoco.MjModel.from_xml_string(xml_str)
    mj_data = mujoco.MjData(mj_model)
    torso_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, 'torso')

    # 1. Total mass check
    mj_mass = float(mj_model.body_mass.sum())
    mass_diff = abs(mj_mass - specs['total_mass_kg'])

    # 2. Non-trivial rotated/moving state obs & FK parity vs FusedGo2QuadrupedEnv
    env = FusedGo2QuadrupedEnv(
        num_envs=1, terrain='flat', dt=dt, decimation=4,
        enable_dr=False, enable_pushes=False, obs_noise=False, randomize_pose=False,
    )
    env.reset(randomize_pose=False)
    env.set_commands(1.0, -0.2, 0.4)

    # Set nontrivial rolled/pitched/yawed pose + body velocities + joint offsets
    q_test = specs['q_default'].copy()
    q_test[0:3] = [0.4, -0.2, 0.36]
    # Unit quaternion (xyzw) representing roll=0.15, pitch=-0.12, yaw=0.6
    r, p, y = 0.15, -0.12, 0.60
    cr, sr = math.cos(r / 2), math.sin(r / 2)
    cp, sp = math.cos(p / 2), math.sin(p / 2)
    cy, sy = math.cos(y / 2), math.sin(y / 2)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    q_test[3:7] = [qx, qy, qz, qw]
    q_test[7:19] += np.array([0.1, 0.2, -0.25, -0.12, -0.15, 0.2, 0.08, 0.18, -0.15, -0.09, -0.1, 0.12])

    # Set MuJoCo qpos (wxyz) and qvel (world lin vel, body ang vel)
    mj_data.qpos[0:3] = q_test[0:3]
    mj_data.qpos[3:7] = [qw, qx, qy, qz]
    mj_data.qpos[7:19] = q_test[7:19]
    mujoco.mj_forward(mj_model, mj_data)
    R_wb = mj_data.xmat[torso_id].reshape(3, 3)

    v_b_test = np.array([1.1, -0.25, 0.08], dtype=np.float64)
    w_b_test = np.array([0.3, -0.4, 0.55], dtype=np.float64)
    qd_j_test = np.linspace(-1.5, 1.5, 12)
    mj_data.qvel[0:3] = R_wb @ v_b_test
    mj_data.qvel[3:6] = w_b_test
    mj_data.qvel[6:18] = qd_j_test
    mujoco.mj_forward(mj_model, mj_data)

    # Verify MuJoCo's own mj_objectVelocity on geometric body frame (mjOBJ_XBODY) confirms qvel[3:6] is local ang vel
    vel6_local = np.zeros(6, dtype=np.float64)
    mujoco.mj_objectVelocity(mj_model, mj_data, mujoco.mjtObj.mjOBJ_XBODY, torso_id, vel6_local, 1)
    # mj_objectVelocity returns [ang(3), lin(3)] in local body frame when flg_local=1
    ang_vel_conv_err = float(np.max(np.abs(vel6_local[:3] - w_b_test)))
    lin_vel_conv_err = float(np.max(np.abs(vel6_local[3:] - v_b_test)))

    # Put identical state into FeatherstoneGpuSolver and compare FK foot positions + 48D obs
    env.solver.st_q_soa[:19, 0].copy_(torch.tensor(q_test, device=env.device, dtype=torch.float32))
    qd_fs = np.concatenate([w_b_test, v_b_test, qd_j_test])
    env.solver.st_qd_soa[:18, 0].copy_(torch.tensor(qd_fs, device=env.device, dtype=torch.float32))
    env.solver.sync_fk()
    env._cmd_timer_buf.fill_(100)
    env.last_action_buf.zero_()
    env.prev_action_buf.zero_()
    env.launch_post_step(randomize_pose=False)

    obs_fs = env.obs_buf[0].detach().cpu().numpy()
    obs_mj, _ = _extract_mujoco_obs_and_state(
        mj_model, mj_data, torso_id, specs['q_default'][7:19],
        np.array([1.0, -0.2, 0.4]), np.zeros(12),
    )
    obs_diff = float(np.max(np.abs(obs_fs - obs_mj)))

    # Foot FK parity
    x_fs = env.solver.x[0].detach().cpu().numpy()
    max_fk_diff = 0.0
    for i, (lbl, _, _) in enumerate(GO2_LEGS):
        cid = 3 + 3 * i
        pc, qc = x_fs[cid, :3], x_fs[cid, 3:7]
        v_off = np.array([0.0, 0.0, -0.213])
        t = 2.0 * np.cross(qc[:3], v_off)
        p_fs = pc + v_off + qc[3] * t + np.cross(qc[:3], t)
        sid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, f'{lbl}_foot_site')
        p_mj = mj_data.site_xpos[sid]
        max_fk_diff = max(max_fk_diff, float(np.linalg.norm(p_fs - p_mj)))

    # 3. Passive standing settle height (1.0 s, zero action -> default PD targets kp=25, kd=0.5)
    mj_data.qpos[0:3] = specs['q_default'][0:3]
    mj_data.qpos[3:7] = [specs['q_default'][6], specs['q_default'][3], specs['q_default'][4], specs['q_default'][5]]
    mj_data.qpos[7:19] = specs['q_default'][7:19]
    mj_data.qvel[:] = 0.0
    mujoco.mj_forward(mj_model, mj_data)

    q_tgt = specs['q_default'][7:19].copy()
    kp, kd, tmax, wmax = specs['kp'], specs['kd'], specs['tau_max'], specs['omega_max']
    for _ in range(int(round(1.0 / dt))):
        qj = mj_data.qpos[7:19]
        qdj = mj_data.qvel[6:18]
        tp = kp * (q_tgt - qj) - kd * qdj
        tc = np.where(tp * qdj > 0.0, tmax * np.clip(1.0 - np.abs(qdj) / wmax, 0.0, 1.0), tmax)
        mj_data.ctrl[:] = np.clip(tp, -tc, tc)
        mujoco.mj_step(mj_model, mj_data)
    mj_settle_z = float(mj_data.qpos[2])

    # Check active foot friction in MuJoCo contact list
    foot_geom_ids = {mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, f'{lbl}_foot_col') for lbl, _, _ in GO2_LEGS}
    foot_mu_seen = []
    for ci in range(mj_data.ncon):
        c = mj_data.contact[ci]
        if c.geom1 in foot_geom_ids or c.geom2 in foot_geom_ids:
            foot_mu_seen.append(float(c.friction[0]))

    # Featherstone passive settle
    fs_solver = FeatherstoneGpuSolver(
        build_go2_rigid_quadruped_graph(), None, batch=1, dt=dt, device='cuda', dtype=torch.float32, pgs_iters=8,
    )
    fs_solver.reset()
    fs_solver.step(steps=int(round(1.0 / dt)))
    fs_settle_z = float(fs_solver.q[0, 2].item())

    return {
        'mass_diff_kg': mass_diff,
        'ang_vel_conv_err': ang_vel_conv_err,
        'lin_vel_conv_err': lin_vel_conv_err,
        'obs_48d_max_diff': obs_diff,
        'foot_fk_max_diff_m': max_fk_diff,
        'mj_passive_settle_z_m': mj_settle_z,
        'fs_passive_settle_z_m': fs_settle_z,
        'passive_settle_diff_m': abs(mj_settle_z - fs_settle_z),
        'mj_foot_contact_mu': float(np.mean(foot_mu_seen)) if foot_mu_seen else 0.0,
    }


# ---------------------------------------------------------------------------
# 3. Zero-Shot MuJoCo Real `mj_step` Rollout Evaluator
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_mujoco_sim2sim_rollout(
    model: AsymmetricActorCritic,
    *,
    cmd: tuple[float, float, float] = (1.0, 0.0, 0.0),
    duration_s: float = 6.0,
    dt: float = 0.005,
    decimation: int = 4,
    action_scale: float = 0.30,
    clip_actions: float = 5.0,
    integrator: str = 'implicitfast',
    with_studio_visuals: bool = False,
    width: int = 960,
    height: int = 544,
    record_frames: bool = False,
    render_every: int = 2,
    cast_shadow: bool = True,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Run real MuJoCo ``mj_step`` zero-shot evaluation (no kinematic replay!)."""
    step_dt = dt * decimation
    steps = int(round(duration_s / step_dt))
    cmd_arr = np.asarray(cmd, dtype=np.float64)

    xml_str, specs = build_go2_mujoco_physics_xml(
        dt=dt,
        integrator=integrator,
        with_studio_visuals=with_studio_visuals or record_frames,
        width=width,
        height=height,
        cast_shadow=cast_shadow,
        track_length_m=max(10.0, abs(cmd[0]) * duration_s + 4.0),
    )
    mj_model = mujoco.MjModel.from_xml_string(xml_str)
    mj_data = mujoco.MjData(mj_model)
    torso_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, 'torso')
    foot_geom_ids = [
        mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, f'{lbl}_foot_col')
        for lbl, _, _ in GO2_LEGS
    ]

    # Exact default standing initialization
    q_def = specs['q_default']
    q_def_j = q_def[7:19].copy()
    mj_data.qpos[0:3] = q_def[0:3]
    mj_data.qpos[3:7] = [q_def[6], q_def[3], q_def[4], q_def[5]]
    mj_data.qpos[7:19] = q_def_j
    mj_data.qvel[:] = 0.0
    mujoco.mj_forward(mj_model, mj_data)

    kp, kd, tmax, wmax = specs['kp'], specs['kd'], specs['tau_max'], specs['omega_max']
    last_action = np.zeros(12, dtype=np.float32)

    renderer = mujoco.Renderer(mj_model, height=height, width=width) if record_frames else None
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = 122.0
    cam.elevation = -16.5
    cam.distance = 1.62
    look = np.array([float(mj_data.qpos[0]) + 0.12, float(mj_data.qpos[1]), 0.27], dtype=np.float64)

    vx_hist = np.zeros(steps, dtype=np.float32)
    vy_hist = np.zeros(steps, dtype=np.float32)
    wz_hist = np.zeros(steps, dtype=np.float32)
    h_hist = np.zeros(steps, dtype=np.float32)
    tilt_hist = np.zeros(steps, dtype=np.float32)
    fc_hist = np.zeros((steps, 4), dtype=np.float32)
    pos_hist = np.zeros((steps, 3), dtype=np.float32)
    frames: list[np.ndarray] = []

    prev_contact = np.ones(4, dtype=bool)
    cur_air = np.zeros(4, dtype=np.float32)
    air_samples: list[float] = []
    swing_events = 0
    fell = False
    device = next(model.parameters()).device

    f6_buf = np.zeros(6, dtype=np.float64)
    ss_start = int(round(0.6 / step_dt))

    for t in range(steps):
        obs_np, _ = _extract_mujoco_obs_and_state(mj_model, mj_data, torso_id, q_def_j, cmd_arr, last_action)
        obs_t = torch.from_numpy(obs_np).to(device=device, dtype=torch.float32).unsqueeze(0)
        act_raw = model.act_inference(obs_t)[0].detach().cpu().numpy()
        act_cl = np.clip(act_raw, -clip_actions, clip_actions).astype(np.float32)
        last_action = act_cl
        q_tgt = q_def_j + action_scale * act_cl.astype(np.float64)

        # Real MuJoCo physics: decimation=4 substeps of dt=0.005s with explicit PD torque law
        for _ in range(decimation):
            qj = mj_data.qpos[7:19]
            qdj = mj_data.qvel[6:18]
            tau_pred = kp * (q_tgt - qj) - kd * qdj
            tcap = np.where(
                tau_pred * qdj > 0.0,
                tmax * np.clip(1.0 - np.abs(qdj) / wmax, 0.0, 1.0),
                tmax,
            )
            mj_data.ctrl[:] = np.clip(tau_pred, -tcap, tcap)
            mujoco.mj_step(mj_model, mj_data)

        # Measure post-step state & foot contact forces from MuJoCo contact list
        _, st = _extract_mujoco_obs_and_state(mj_model, mj_data, torso_id, q_def_j, cmd_arr, last_action)
        foot_f = np.zeros(4, dtype=np.float64)
        for ci in range(mj_data.ncon):
            c = mj_data.contact[ci]
            for fi, gid in enumerate(foot_geom_ids):
                if c.geom1 == gid or c.geom2 == gid:
                    mujoco.mj_contactForce(mj_model, mj_data, ci, f6_buf)
                    foot_f[fi] += float(np.linalg.norm(f6_buf[:3]))
        in_c = foot_f > 1.0

        first_c = in_c & (~prev_contact)
        if t >= int(round(0.5 / step_dt)):
            for fi in range(4):
                if first_c[fi] and cur_air[fi] >= step_dt:
                    air_samples.append(float(cur_air[fi]))
                    swing_events += 1
        cur_air = np.where(in_c, 0.0, cur_air + step_dt)
        prev_contact = in_c

        vx_hist[t] = float(st['v_lin_b'][0])
        vy_hist[t] = float(st['v_lin_b'][1])
        wz_hist[t] = float(st['w_ang_b'][2])
        h_hist[t] = float(st['pos'][2])
        tilt_hist[t] = float(st['tilt_deg'])
        fc_hist[t] = in_c.astype(np.float32)
        pos_hist[t] = st['pos'].astype(np.float32)

        if st['pos'][2] < 0.14 or st['tilt_deg'] > 60.0 or not np.all(np.isfinite(mj_data.qpos)):
            fell = True

        if renderer is not None and (t % max(1, int(render_every)) == 0):
            target_look = np.array([float(st['pos'][0]) + 0.14, float(st['pos'][1]), 0.27], dtype=np.float64)
            look = 0.85 * look + 0.15 * target_look
            cam.lookat[:] = look
            renderer.update_scene(mj_data, camera=cam)
            rgb = renderer.render()
            hud_rgb = _draw_sim2sim_hud(
                rgb,
                t_s=t * step_dt,
                vx_m_s=float(st['v_lin_b'][0]),
                cmd_vx_m_s=float(cmd[0]),
                height_m=float(st['pos'][2]),
                tilt_deg=float(st['tilt_deg']),
                foot_contacts=fc_hist[t],
            )
            frames.append(hud_rgb)

    if renderer is not None:
        renderer.close()

    fc_ss = fc_hist[ss_start:]
    diag_sync = float(0.5 * (np.mean(fc_ss[:, 0] == fc_ss[:, 3]) + np.mean(fc_ss[:, 1] == fc_ss[:, 2])))
    lr_anti = float(0.5 * (np.mean(fc_ss[:, 0] != fc_ss[:, 1]) + np.mean(fc_ss[:, 2] != fc_ss[:, 3])))

    metrics = {
        'cmd_vx': float(cmd[0]),
        'cmd_vy': float(cmd[1]),
        'cmd_wz': float(cmd[2]),
        'mean_vx': float(np.mean(vx_hist[ss_start:])),
        'mean_vy': float(np.mean(vy_hist[ss_start:])),
        'mean_wz': float(np.mean(wz_hist[ss_start:])),
        'vx_mae': float(np.mean(np.abs(vx_hist[ss_start:] - cmd[0]))),
        'vy_mae': float(np.mean(np.abs(vy_hist[ss_start:] - cmd[1]))),
        'wz_mae': float(np.mean(np.abs(wz_hist[ss_start:] - cmd[2]))),
        'mean_height': float(np.mean(h_hist[ss_start:])),
        'min_height': float(np.min(h_hist[ss_start:])),
        'mean_tilt_deg': float(np.mean(tilt_hist[ss_start:])),
        'max_tilt_deg': float(np.max(tilt_hist[ss_start:])),
        'diag_trot_sync': diag_sync,
        'lr_antiphase': lr_anti,
        'mean_air_time': float(np.mean(air_samples)) if air_samples else 0.0,
        'swings_per_leg_s': float(swing_events) / max(4.0 * (duration_s - 0.5), 1e-6),
        'mean_duty': float(np.mean(fc_ss)),
        'dist_x': float(pos_hist[-1, 0] - pos_hist[0, 0]),
        'dist_y': float(pos_hist[-1, 1] - pos_hist[0, 1]),
        'falls': int(fell),
    }
    return metrics, {'frames': frames, 'step_dt': step_dt, 'steps': steps, 'mujoco_version': str(mujoco.__version__)}


@torch.no_grad()
def run_flexgraph_eval(
    model: AsymmetricActorCritic,
    *,
    cmd: tuple[float, float, float] = (1.0, 0.0, 0.0),
    duration_s: float = 6.0,
    dt: float = 0.005,
    decimation: int = 4,
    device: str = 'cuda',
) -> dict[str, float]:
    """Run matching deterministic 6.0 s evaluation in ``FusedGo2QuadrupedEnv`` for side-by-side comparison."""
    env = FusedGo2QuadrupedEnv(
        num_envs=1,
        terrain='flat',
        dt=dt,
        decimation=decimation,
        episode_length_s=max(duration_s + 2.0, 10.0),
        enable_dr=False,
        enable_pushes=False,
        obs_noise=False,
        randomize_pose=False,
        command_ranges=Go2CommandRanges(
            lin_vel_x=(cmd[0], cmd[0]),
            lin_vel_y=(cmd[1], cmd[1]),
            ang_vel_z=(cmd[2], cmd[2]),
        ),
        device=device,
        seed=0,
    )
    env.reset(randomize_pose=False)
    env.set_commands(cmd[0], cmd[1], cmd[2])
    step_dt = env.step_dt
    steps = int(round(duration_s / step_dt))
    ss_start = int(round(0.6 / step_dt))

    vx_h = np.zeros(steps, dtype=np.float32)
    vy_h = np.zeros(steps, dtype=np.float32)
    wz_h = np.zeros(steps, dtype=np.float32)
    h_h = np.zeros(steps, dtype=np.float32)
    tilt_h = np.zeros(steps, dtype=np.float32)
    fc_h = np.zeros((steps, 4), dtype=np.float32)
    pos_h = np.zeros((steps, 3), dtype=np.float32)

    prev_c = np.ones(4, dtype=bool)
    cur_air = np.zeros(4, dtype=np.float32)
    air_samples: list[float] = []
    swings = 0
    fell = False

    model_dev = model.to(device)
    model_dev.eval()
    for t in range(steps):
        act = model_dev.act_inference(env.obs_buf)
        env.step_inplace(act)
        if bool(env.term_buf[0].item()):
            fell = True
        q = env.solver.q[0].detach().cpu().numpy()
        qd = env.solver.qd[0].detach().cpu().numpy()
        fc = env.solver.foot_contact_forces[0].detach().cpu().numpy()
        in_c = np.linalg.norm(fc, axis=-1) > 1.0

        first_c = in_c & (~prev_c)
        if t >= int(round(0.5 / step_dt)):
            for fi in range(4):
                if first_c[fi] and cur_air[fi] >= step_dt:
                    air_samples.append(float(cur_air[fi]))
                    swings += 1
        cur_air = np.where(in_c, 0.0, cur_air + step_dt)
        prev_c = in_c

        cos_t = float(np.clip(1.0 - 2.0 * (q[3] * q[3] + q[4] * q[4]), -1.0, 1.0))
        vx_h[t] = float(qd[3])
        vy_h[t] = float(qd[4])
        wz_h[t] = float(qd[2])
        h_h[t] = float(q[2])
        tilt_h[t] = float(math.degrees(math.acos(cos_t)))
        fc_h[t] = in_c.astype(np.float32)
        pos_h[t] = q[0:3]

    fc_ss = fc_h[ss_start:]
    diag_sync = float(0.5 * (np.mean(fc_ss[:, 0] == fc_ss[:, 3]) + np.mean(fc_ss[:, 1] == fc_ss[:, 2])))
    lr_anti = float(0.5 * (np.mean(fc_ss[:, 0] != fc_ss[:, 1]) + np.mean(fc_ss[:, 2] != fc_ss[:, 3])))
    return {
        'cmd_vx': float(cmd[0]),
        'cmd_vy': float(cmd[1]),
        'cmd_wz': float(cmd[2]),
        'mean_vx': float(np.mean(vx_h[ss_start:])),
        'mean_vy': float(np.mean(vy_h[ss_start:])),
        'mean_wz': float(np.mean(wz_h[ss_start:])),
        'vx_mae': float(np.mean(np.abs(vx_h[ss_start:] - cmd[0]))),
        'vy_mae': float(np.mean(np.abs(vy_h[ss_start:] - cmd[1]))),
        'wz_mae': float(np.mean(np.abs(wz_h[ss_start:] - cmd[2]))),
        'mean_height': float(np.mean(h_h[ss_start:])),
        'min_height': float(np.min(h_h[ss_start:])),
        'mean_tilt_deg': float(np.mean(tilt_h[ss_start:])),
        'max_tilt_deg': float(np.max(tilt_h[ss_start:])),
        'diag_trot_sync': diag_sync,
        'lr_antiphase': lr_anti,
        'mean_air_time': float(np.mean(air_samples)) if air_samples else 0.0,
        'swings_per_leg_s': float(swings) / max(4.0 * (duration_s - 0.5), 1e-6),
        'mean_duty': float(np.mean(fc_ss)),
        'dist_x': float(pos_h[-1, 0] - pos_h[0, 0]),
        'dist_y': float(pos_h[-1, 1] - pos_h[0, 1]),
        'falls': int(fell),
    }


# ---------------------------------------------------------------------------
# 4. Minimalist Studio HUD & MP4 + 2x4 Keyframe Writer
# ---------------------------------------------------------------------------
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


def _draw_sim2sim_hud(
    frame_rgb: np.ndarray,
    *,
    t_s: float,
    vx_m_s: float,
    cmd_vx_m_s: float,
    height_m: float,
    tilt_deg: float,
    foot_contacts: np.ndarray,
    title: str = 'Go2 Zero-Shot Sim2Sim Trot',
) -> np.ndarray:
    im = Image.fromarray(frame_rgb).convert('RGBA')
    overlay = Image.new('RGBA', im.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    W, _ = im.size
    sc = W / 960.0

    font_title = _load_hud_font(max(14, int(round(19 * sc))), bold=True)
    font_val = _load_hud_font(max(12, int(round(15 * sc))), bold=False)
    font_small = _load_hud_font(max(11, int(round(13 * sc))), bold=True)

    pad = int(round(16 * sc))
    box_w = int(round(480 * sc))
    box_h = int(round(68 * sc))
    draw.rounded_rectangle(
        (pad, pad, pad + box_w, pad + box_h),
        radius=int(round(10 * sc)),
        fill=(18, 22, 28, 200),
        outline=(255, 255, 255, 42),
        width=1,
    )
    draw.rounded_rectangle(
        (pad + int(round(8 * sc)), pad + int(round(10 * sc)),
         pad + int(round(12 * sc)), pad + box_h - int(round(10 * sc))),
        radius=2,
        fill=(48, 196, 141, 255),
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
        fill_c = (48, 196, 141, 255) if active else (56, 62, 72, 180)
        out_c = (140, 240, 200, 255) if active else (130, 140, 155, 190)
        draw.ellipse((cx - r_dot, cy - r_dot, cx + r_dot, cy + r_dot), fill=fill_c, outline=out_c, width=2)
        draw.text((cx - int(round(9 * sc)), pad + int(round(31 * sc))), lbl, fill=(220, 226, 234, 255), font=font_small)

    return np.asarray(Image.alpha_composite(im, overlay).convert('RGB'), dtype=np.uint8)


def save_video_and_keyframes(
    frames: list[np.ndarray],
    mp4_path: Path,
    keyframes_path: Path,
    *,
    fps: int = 25,
) -> dict[str, Any]:
    import imageio.v2 as imageio

    mp4_path = Path(mp4_path)
    keyframes_path = Path(keyframes_path)
    mp4_path.parent.mkdir(parents=True, exist_ok=True)
    keyframes_path.parent.mkdir(parents=True, exist_ok=True)

    with imageio.get_writer(
        str(mp4_path),
        fps=fps,
        codec='libx264',
        quality=8,
        macro_block_size=16,
    ) as writer:
        for fr in frames:
            writer.append_data(fr)

    n_fr = len(frames)
    idxs = (
        np.linspace(max(1, int(0.07 * n_fr)), n_fr - 1, 8).round().astype(int).tolist()
        if n_fr >= 8
        else [min(i, max(n_fr - 1, 0)) for i in range(8)]
    )
    tw, th, gap = 480, 272, 8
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
        'fps': fps,
        'mp4_bytes': mp4_path.stat().st_size,
        'keyframes_bytes': keyframes_path.stat().st_size,
    }


# ---------------------------------------------------------------------------
# 5. Main CLI: Parity + 4-Command Side-by-Side Table + Studio Sim2Sim Video
# ---------------------------------------------------------------------------
def main() -> None:
    mj_ver = str(mujoco.__version__)
    ap = argparse.ArgumentParser(description=f'Zero-Shot Go2 Sim2Sim Validation in MuJoCo {mj_ver}')
    ap.add_argument('--checkpoint', type=str, default=str(DEFAULT_CKPT_PATH))
    ap.add_argument('--duration', type=float, default=6.0)
    ap.add_argument('--integrator', type=str, default='implicitfast')
    ap.add_argument('--artifact-dir', type=str, default=str(DEFAULT_ARTIFACT_DIR))
    ap.add_argument('--no-video', action='store_true')
    args = ap.parse_args()

    print(f'=== 1. Convention & Passive Physics Parity (MuJoCo {mj_ver} vs FeatherstoneGpuSolver) ===', flush=True)
    parity = verify_convention_parity(dt=0.005)
    print(json.dumps(parity, indent=2), flush=True)

    model_cpu, _ = load_trained_go2_policy(args.checkpoint, device='cpu')
    model_gpu, _ = load_trained_go2_policy(args.checkpoint, device='cuda' if torch.cuda.is_available() else 'cpu')

    scenarios = (
        ('fast_trot', (1.0, 0.0, 0.0)),
        ('med_trot', (0.6, 0.0, 0.0)),
        ('turn_trot', (0.8, 0.0, 0.5)),
        ('sidestep', (0.0, 0.25, 0.0)),
    )

    print(f'\n=== 2. Zero-Shot 6.0s Sim2Sim Evaluation: FlexGraph vs MuJoCo {mj_ver} (Real mj_step) ===', flush=True)
    hdr = (
        f'{"Scenario":<10} {"Engine":<10} {"cmd":<14} '
        f'{"vx":>6} {"vy":>6} {"wz":>6} {"MAE":>6} '
        f'{"h(m)":>6} {"tilt":>6} {"sync":>6} {"air":>6} {"distX":>6} {"fall":>4}'
    )
    print(hdr, flush=True)
    print('-' * len(hdr), flush=True)

    results: dict[str, dict[str, Any]] = {}
    video_frames: list[np.ndarray] = []

    for name, cmd in scenarios:
        fg_m = run_flexgraph_eval(model_gpu, cmd=cmd, duration_s=args.duration, device='cuda')
        rec = (name == 'fast_trot') and (not args.no_video)
        mj_m, mj_extra = run_mujoco_sim2sim_rollout(
            model_cpu,
            cmd=cmd,
            duration_s=args.duration,
            integrator=args.integrator,
            record_frames=rec,
            width=960,
            height=544,
            render_every=2,
            cast_shadow=True,
        )
        if rec:
            video_frames = mj_extra['frames']

        results[name] = {'flexgraph': fg_m, 'mujoco': mj_m}
        cmd_s = f'({cmd[0]:.1f},{cmd[1]:.2f},{cmd[2]:+.1f})'
        for eng_lbl, m in (('FlexGraph', fg_m), (f'MuJoCo{mj_ver[:3]}', mj_m)):
            # Primary tracking MAE for the commanded axis(es)
            mae = m['vx_mae'] if abs(cmd[0]) >= abs(cmd[1]) else m['vy_mae']
            print(
                f'{name:<10} {eng_lbl:<10} {cmd_s:<14} '
                f'{m["mean_vx"]:6.3f} {m["mean_vy"]:6.3f} {m["mean_wz"]:6.3f} {mae:6.3f} '
                f'{m["mean_height"]:6.3f} {m["mean_tilt_deg"]:5.2f}d {m["diag_trot_sync"]*100:5.1f}% '
                f'{m["mean_air_time"]:6.3f} {m["dist_x"]:6.2f} {m["falls"]:4d}',
                flush=True,
            )

    if video_frames:
        out_dir = Path(args.artifact_dir)
        vinfo = save_video_and_keyframes(
            video_frames,
            out_dir / 'go2_sim2sim_mujoco.mp4',
            out_dir / 'go2_sim2sim_mujoco_keyframes.png',
            fps=25,
        )
        print('\n=== 3. Studio MuJoCo Sim2Sim Video ===', flush=True)
        print(json.dumps(vinfo, indent=2), flush=True)


if __name__ == '__main__':
    main()
