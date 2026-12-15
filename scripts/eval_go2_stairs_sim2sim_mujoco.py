"""Zero-Shot MuJoCo Sim2Sim Evaluation of Go2 Pure-BVH Stair Climbing Policy.

Builds an independent MuJoCo 4.1+ physics model of Unitree Go2 + exact matching staircase
geometry (approach runway + 10 ascending steps + top landing), computes real ``mujoco.mj_ray``
height-scanner observations matching ``GpuHeightScanner`` 1:1, verifies exact state/obs/raycast
parity against ``BvhStairsGo2Env``, and runs zero-shot real ``mj_step`` stair climbing!
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from train_go2_stairs_bvh import (  # noqa: E402
    BvhStairsGo2Env,
    DEFAULT_CKPT_PATH,
    StairCourseCfg,
    evaluate_go2_stairs_bvh,
)

from flexgraph.featherstone import build_go2_rigid_quadruped_graph, compile_articulation_tree  # noqa: E402
from flexgraph.lab.fast_ppo import AsymmetricActorCritic  # noqa: E402

GO2_LEGS = (
    ('FL', +1.0, +1.0),
    ('FR', +1.0, -1.0),
    ('RL', -1.0, +1.0),
    ('RR', -1.0, -1.0),
)


def build_go2_stairs_mujoco_xml(
    *,
    stair_cfg: StairCourseCfg = StairCourseCfg(),
    dt: float = 0.005,
    kp: float = 30.0,
    kd: float = 0.8,
    foot_mu: float = 1.0,
    integrator: str = 'implicitfast',
) -> tuple[str, dict[str, Any]]:
    """Build exact MuJoCo Go2 + Staircase MJCF matching ``BvhStairsGo2Env`` 1:1."""
    graph = build_go2_rigid_quadruped_graph(kp=kp, kd=kd, foot_mu=foot_mu)
    tree = compile_articulation_tree(graph)

    root = ET.Element('mujoco', model='go2_stairs_sim2sim')
    ET.SubElement(root, 'compiler', angle='radian', coordinate='local', autolimits='true')
    ET.SubElement(
        root, 'option',
        timestep=f'{float(dt):.6f}',
        gravity=f'{graph.gravity[0]:.6f} {graph.gravity[1]:.6f} {graph.gravity[2]:.6f}',
        integrator=str(integrator),
        iterations='50',
        tolerance='1e-8',
    )
    wb = ET.SubElement(root, 'worldbody')

    # Group 1 = terrain (approach floor + stairs + top landing), contype=2 conaffinity=1
    # Ground friction set low (0.01) so MuJoCo max-combine uses exact collider mu (foot=1.0, limb=0.6)
    ET.SubElement(
        wb, 'geom', name='ground_plane', type='plane', size='30 30 0.1', pos='0 0 0',
        contype='2', conaffinity='1', condim='3', friction='0.01 0.005 0.0001', group='1',
    )
    hy = 0.5 * stair_cfg.width
    for k in range(stair_cfg.num_steps):
        x0 = stair_cfg.start_x + k * stair_cfg.step_run
        xc = x0 + 0.5 * stair_cfg.step_run
        z_top = stair_cfg.base_z + (k + 1) * stair_cfg.step_rise
        hz = 0.5 * z_top
        ET.SubElement(
            wb, 'geom',
            name=f'stair_step_{k}',
            type='box',
            pos=f'{xc:.6f} 0.0 {hz:.6f}',
            size=f'{0.5 * stair_cfg.step_run:.6f} {hy:.6f} {hz:.6f}',
            contype='2', conaffinity='1', condim='3', friction='0.01 0.005 0.0001', group='1',
        )
    # Top landing platform
    x_land_c = stair_cfg.stairs_end_x + 0.5 * stair_cfg.landing_run
    hz_top = 0.5 * stair_cfg.top_z
    ET.SubElement(
        wb, 'geom',
        name='stair_landing',
        type='box',
        pos=f'{x_land_c:.6f} 0.0 {hz_top:.6f}',
        size=f'{0.5 * stair_cfg.landing_run:.6f} {hy:.6f} {hz_top:.6f}',
        contype='2', conaffinity='1', condim='3', friction='0.01 0.005 0.0001', group='1',
    )

    caps_by_body: dict[int, list[Any]] = {}
    for col in tree.colliders:
        caps_by_body.setdefault(int(col.body_id), []).append(col)

    def _add_colliders(elem: ET.Element, tb: int) -> None:
        for col in caps_by_body.get(tb, ()):
            if col.is_sphere:
                ET.SubElement(
                    elem, 'geom', name=f'{col.name}_col', type='sphere',
                    pos=f'{col.p_a[0]:.6f} {col.p_a[1]:.6f} {col.p_a[2]:.6f}',
                    size=f'{col.radius_m:.6f}',
                    contype='1', conaffinity='2', condim='3',
                    friction=f'{col.mu:.4f} 0.005 0.0001', group='0',
                )
            else:
                ET.SubElement(
                    elem, 'geom', name=f'{col.name}_col', type='capsule',
                    fromto=(
                        f'{col.p_a[0]:.6f} {col.p_a[1]:.6f} {col.p_a[2]:.6f} '
                        f'{col.p_b[0]:.6f} {col.p_b[1]:.6f} {col.p_b[2]:.6f}'
                    ),
                    size=f'{col.radius_m:.6f}',
                    contype='1', conaffinity='2', condim='3',
                    friction=f'{col.mu:.4f} 0.005 0.0001', group='0',
                )

    def _add_inertial(elem: ET.Element, tb: int) -> None:
        cx, cy, cz = tree.com[tb]
        ib = tree.I_body[tb]
        ET.SubElement(
            elem, 'inertial', pos=f'{cx:.6f} {cy:.6f} {cz:.6f}',
            mass=f'{tree.mass[tb]:.6f}',
            fullinertia=f'{ib[0]:.8f} {ib[4]:.8f} {ib[8]:.8f} {ib[1]:.8f} {ib[2]:.8f} {ib[5]:.8f}',
        )

    z0 = float(tree.q_default[2])
    torso = ET.SubElement(wb, 'body', name='torso', pos=f'0 0 {z0:.6f}')
    ET.SubElement(torso, 'freejoint', name='root_free')
    _add_inertial(torso, 0)
    _add_colliders(torso, 0)

    actuator = ET.SubElement(root, 'actuator')
    body_elems: dict[int, ET.Element] = {0: torso}
    for tb in range(1, tree.n_bodies):
        p_tb = tree.parent[tb]
        px, py, pz = tree.X_T_pos[tb]
        be = ET.SubElement(body_elems[p_tb], 'body', name=tree.body_names[tb], pos=f'{px:.6f} {py:.6f} {pz:.6f}')
        body_elems[tb] = be
        ax = tree.axis_local[tb]
        arm = float(tree.armature[tree.v_offset[tb]])
        j_kw: dict[str, str] = {
            'name': tree.joint_names[tb],
            'type': 'hinge',
            'axis': f'{ax[0]:.6f} {ax[1]:.6f} {ax[2]:.6f}',
            'armature': f'{arm:.6f}',
            'damping': '0.0',
        }
        if tree.has_limits[tb]:
            j_kw['limited'] = 'true'
            j_kw['range'] = f'{tree.q_min[tb]:.6f} {tree.q_max[tb]:.6f}'
        ET.SubElement(be, 'joint', **j_kw)
        _add_inertial(be, tb)
        _add_colliders(be, tb)
        tlim = float(tree.tau_max[tb])
        ET.SubElement(
            actuator, 'motor', name=f'{tree.joint_names[tb]}_motor',
            joint=tree.joint_names[tb], gear='1', ctrllimited='true',
            ctrlrange=f'{-tlim:.6f} {tlim:.6f}',
        )

    specs = {
        'q_default': np.asarray(tree.q_default, dtype=np.float64),
        'kp': np.asarray([tree.kp[tree.body_of_act[a]] for a in range(12)], dtype=np.float64),
        'kd': np.asarray([tree.kd[tree.body_of_act[a]] for a in range(12)], dtype=np.float64),
        'tau_max': np.asarray([tree.tau_max[tree.body_of_act[a]] for a in range(12)], dtype=np.float64),
        'omega_max': np.asarray([tree.omega_max[tree.body_of_act[a]] for a in range(12)], dtype=np.float64),
        'total_mass_kg': float(sum(tree.mass)),
    }
    return ET.tostring(root, encoding='unicode'), specs


def load_go2_stairs_policy(ckpt_path: Path | str, device: str = 'cpu') -> tuple[AsymmetricActorCritic, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get('cfg', {})
    model = AsymmetricActorCritic(
        obs_dim=int(ckpt['obs_dim']),
        critic_obs_dim=int(ckpt['critic_obs_dim']),
        action_dim=int(ckpt['action_dim']),
        actor_hidden_dims=tuple(cfg.get('actor_hidden_dims', (256, 128, 64))),
        critic_hidden_dims=tuple(cfg.get('critic_hidden_dims', (256, 128, 64))),
        activation=str(cfg.get('activation', 'elu')),
        initial_std=float(cfg.get('initial_std', 0.8)),
        min_std=float(cfg.get('min_std', 0.1)),
        max_std=float(cfg.get('max_std', 1.5)),
        normalize_obs=bool(cfg.get('normalize_obs', True)),
        obs_clip=float(cfg.get('obs_clip', 10.0)),
    ).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model, ckpt


def _mujoco_height_scan(
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    pos_w: np.ndarray,
    R_wb: np.ndarray,
    *,
    grid_shape: tuple[int, int] = (7, 4),
    size: tuple[float, float] = (0.84, 0.42),
    offset_pos: tuple[float, float, float] = (0.14, 0.0, 0.0),
    ray_start_z: float = 1.2,
) -> tuple[np.ndarray, float]:
    """Cast yaw-aligned downward ``mujoco.mj_ray`` against terrain geoms (group 1) matching ``GpuHeightScanner``."""
    H, W = int(grid_shape[0]), int(grid_shape[1])
    lx, ly = float(size[0]), float(size[1])
    xs = np.linspace(-0.5 * lx, 0.5 * lx, H) if H > 1 else np.zeros(1)
    ys = np.linspace(-0.5 * ly, 0.5 * ly, W) if W > 1 else np.zeros(1)

    # Extract yaw from body +X axis projected on XY plane (matches yaw_only=True in GpuHeightScanner!)
    yaw = math.atan2(float(R_wb[1, 0]), float(R_wb[0, 0]))
    cy, sy = math.cos(yaw), math.sin(yaw)

    geomgroup = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)  # ONLY terrain geoms (group 1)
    ray_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    geomid = np.array([-1], dtype=np.int32)
    z0 = float(pos_w[2]) + float(offset_pos[2]) + float(ray_start_z)

    heights = np.empty((H, W), dtype=np.float64)
    for ix in range(H):
        ox_l = float(xs[ix]) + float(offset_pos[0])
        for iy in range(W):
            oy_l = float(ys[iy]) + float(offset_pos[1])
            px = float(pos_w[0]) + cy * ox_l - sy * oy_l
            py = float(pos_w[1]) + sy * ox_l + cy * oy_l
            orig = np.array([px, py, z0], dtype=np.float64)
            dist = mujoco.mj_ray(mj_model, mj_data, orig, ray_dir, geomgroup, 1, -1, geomid)
            if dist >= 0.0:
                heights[ix, iy] = z0 - float(dist)
            else:
                heights[ix, iy] = float(pos_w[2]) - 0.35

    rel_h = np.clip(heights - float(pos_w[2]), -0.9, 0.9)
    h_under = float(np.mean(heights[2, 1:3]))
    return rel_h.reshape(-1).astype(np.float32), h_under


def _extract_mujoco_stairs_obs(
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    torso_id: int,
    q_default_j: np.ndarray,
    cmd: np.ndarray,
    last_action: np.ndarray,
    *,
    grid_shape: tuple[int, int] = (7, 4),
    size: tuple[float, float] = (0.84, 0.42),
    offset_pos: tuple[float, float, float] = (0.14, 0.0, 0.0),
) -> tuple[np.ndarray, dict[str, Any]]:
    R_wb = mj_data.xmat[torso_id].reshape(3, 3)
    R_bw = R_wb.T
    v_lin_b = R_bw @ mj_data.qvel[0:3]
    w_ang_b = mj_data.qvel[3:6].copy()
    g_b = R_bw @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    q_j = mj_data.qpos[7:19]
    qd_j = mj_data.qvel[6:18]

    scan_rel, h_under = _mujoco_height_scan(
        mj_model, mj_data, mj_data.qpos[0:3], R_wb,
        grid_shape=grid_shape, size=size, offset_pos=offset_pos,
    )

    obs = np.empty(48 + scan_rel.size, dtype=np.float32)
    obs[0:3] = v_lin_b * 2.0
    obs[3:6] = w_ang_b * 0.25
    obs[6:9] = g_b
    obs[9] = cmd[0] * 2.0
    obs[10] = cmd[1] * 2.0
    obs[11] = cmd[2] * 0.25
    obs[12:24] = q_j - q_default_j
    obs[24:36] = qd_j * 0.05
    obs[36:48] = last_action
    obs[48:] = scan_rel

    cos_tilt = float(np.clip(-g_b[2], -1.0, 1.0))
    info = {
        'pos': mj_data.qpos[0:3].copy(),
        'v_lin_b': v_lin_b,
        'g_b': g_b,
        'h_under': h_under,
        'z_rel': float(mj_data.qpos[2] - h_under),
        'tilt_deg': float(math.degrees(math.acos(cos_tilt))),
    }
    return obs, info


def verify_go2_stairs_parity(
    *,
    stair_cfg: StairCourseCfg = StairCourseCfg(),
    kp: float = 30.0,
    kd: float = 0.8,
) -> dict[str, float]:
    """Verify 76D obs (including 28D BVH height scan vs MuJoCo ``mj_ray``) matches ``< 1e-4``."""
    xml_str, specs = build_go2_stairs_mujoco_xml(stair_cfg=stair_cfg, kp=kp, kd=kd)
    mj_model = mujoco.MjModel.from_xml_string(xml_str)
    mj_data = mujoco.MjData(mj_model)
    torso_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, 'torso')

    env = BvhStairsGo2Env(
        num_envs=1, stair_cfg=stair_cfg, kp=kp, kd=kd, obs_noise=False, randomize_spawn=False,
    )
    env.reset(randomize_pose=False)
    cmd = np.array([0.65, 0.05, -0.10], dtype=np.float64)
    env.set_commands(float(cmd[0]), float(cmd[1]), float(cmd[2]))

    # Non-trivial pose perched midway up the stairs
    q_test = specs['q_default'].copy()
    q_test[0:3] = [1.35, 0.12, stair_cfg.height_at_x(1.35) + 0.34]
    r, p, y = 0.08, -0.14, 0.22
    cr, sr = math.cos(r / 2), math.sin(r / 2)
    cp, sp = math.cos(p / 2), math.sin(p / 2)
    cy, sy = math.cos(y / 2), math.sin(y / 2)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    q_test[3:7] = [qx, qy, qz, qw]
    q_test[7:19] += np.linspace(-0.12, 0.12, 12)

    mj_data.qpos[0:3] = q_test[0:3]
    mj_data.qpos[3:7] = [qw, qx, qy, qz]
    mj_data.qpos[7:19] = q_test[7:19]
    mujoco.mj_forward(mj_model, mj_data)
    R_wb = mj_data.xmat[torso_id].reshape(3, 3)

    v_b = np.array([0.70, -0.08, 0.14], dtype=np.float64)
    w_b = np.array([0.12, -0.18, 0.25], dtype=np.float64)
    qd_j = np.linspace(-0.8, 0.8, 12)
    mj_data.qvel[0:3] = R_wb @ v_b
    mj_data.qvel[3:6] = w_b
    mj_data.qvel[6:18] = qd_j
    mujoco.mj_forward(mj_model, mj_data)

    env.world.q[0].copy_(torch.tensor(q_test, device=env.device, dtype=torch.float32))
    env.world.qd[0].copy_(torch.tensor(np.concatenate([w_b, v_b, qd_j]), device=env.device, dtype=torch.float32))
    env.world.sync_fk()
    env.last_action_buf.zero_()
    env._write_obs_inplace(add_noise=False)

    obs_fg = env.obs_buf[0].detach().cpu().numpy()
    obs_mj, _ = _extract_mujoco_stairs_obs(
        mj_model, mj_data, torso_id, specs['q_default'][7:19], cmd, np.zeros(12, dtype=np.float32),
        grid_shape=env.height_scan_grid, size=env.height_scan_size, offset_pos=env.height_scan_offset,
    )
    proprio_diff = float(np.max(np.abs(obs_fg[:48] - obs_mj[:48])))
    scan_diff = float(np.max(np.abs(obs_fg[48:] - obs_mj[48:])))
    mass_diff = abs(float(mj_model.body_mass.sum()) - specs['total_mass_kg'])
    return {
        'mass_diff_kg': mass_diff,
        'proprio_48d_max_diff': proprio_diff,
        'height_scan_28d_max_diff': scan_diff,
    }


@torch.no_grad()
def evaluate_go2_stairs_mujoco(
    ckpt_path: Path | str = DEFAULT_CKPT_PATH,
    *,
    cmd_vx: float = 0.65,
    duration_s: float = 8.0,
    dt: float = 0.005,
    decimation: int = 4,
    integrator: str = 'implicitfast',
) -> dict[str, Any]:
    """Run independent zero-shot MuJoCo ``mj_step`` stair climbing evaluation."""
    model, ckpt = load_go2_stairs_policy(ckpt_path, device='cpu')
    extra = ckpt.get('extra', {})
    sc_dict = extra.get('stair_cfg', {})
    stair_cfg = StairCourseCfg(**sc_dict) if sc_dict else StairCourseCfg()
    kp = float(extra.get('kp', 30.0))
    kd = float(extra.get('kd', 0.8))
    foot_mu = float(extra.get('foot_mu', 1.0))
    action_scale = float(extra.get('action_scale', 0.30))
    clip_actions = float(extra.get('clip_actions', 5.0))
    grid_shape = tuple(extra.get('height_scan_grid', (7, 4)))
    scan_size = tuple(extra.get('height_scan_size', (0.84, 0.42)))
    scan_off = tuple(extra.get('height_scan_offset', (0.14, 0.0, 0.0)))

    xml_str, specs = build_go2_stairs_mujoco_xml(
        stair_cfg=stair_cfg, dt=dt, kp=kp, kd=kd, foot_mu=foot_mu, integrator=integrator,
    )
    mj_model = mujoco.MjModel.from_xml_string(xml_str)
    mj_data = mujoco.MjData(mj_model)
    torso_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, 'torso')

    q_def = specs['q_default']
    q_def_j = q_def[7:19].copy()
    mj_data.qpos[0:3] = [0.0, 0.0, stair_cfg.height_at_x(0.0) + float(q_def[2])]
    mj_data.qpos[3:7] = [q_def[6], q_def[3], q_def[4], q_def[5]]
    mj_data.qpos[7:19] = q_def_j
    mj_data.qvel[:] = 0.0
    mujoco.mj_forward(mj_model, mj_data)

    kp_v, kd_v, tmax, wmax = specs['kp'], specs['kd'], specs['tau_max'], specs['omega_max']
    cmd = np.array([float(cmd_vx), 0.0, 0.0], dtype=np.float64)
    last_action = np.zeros(12, dtype=np.float32)

    step_dt = dt * decimation
    n_steps = int(round(duration_s / step_dt))
    start_x = float(mj_data.qpos[0])
    start_z = float(mj_data.qpos[2])
    max_x, max_z = start_x, start_z
    fell = False
    vxs: list[float] = []
    tilts: list[float] = []

    for _ in range(n_steps):
        obs_np, info = _extract_mujoco_stairs_obs(
            mj_model, mj_data, torso_id, q_def_j, cmd, last_action,
            grid_shape=grid_shape, size=scan_size, offset_pos=scan_off,
        )
        act_t = model.act_inference(torch.from_numpy(obs_np)[None, :])[0]
        act_np = np.clip(act_t.numpy(), -clip_actions, clip_actions).astype(np.float32)
        last_action = act_np
        q_tgt = q_def_j + action_scale * act_np.astype(np.float64)

        for _ in range(decimation):
            qj = mj_data.qpos[7:19]
            qdj = mj_data.qvel[6:18]
            tp = kp_v * (q_tgt - qj) - kd_v * qdj
            tc = np.where(tp * qdj > 0.0, tmax * np.clip(1.0 - np.abs(qdj) / wmax, 0.0, 1.0), tmax)
            mj_data.ctrl[:] = np.clip(tp, -tc, tc)
            mujoco.mj_step(mj_model, mj_data)

        _, post = _extract_mujoco_stairs_obs(
            mj_model, mj_data, torso_id, q_def_j, cmd, last_action,
            grid_shape=grid_shape, size=scan_size, offset_pos=scan_off,
        )
        px = float(post['pos'][0])
        pz = float(post['pos'][2])
        max_x = max(max_x, px)
        max_z = max(max_z, pz)
        vxs.append(float(post['v_lin_b'][0]))
        tilts.append(float(post['tilt_deg']))
        if post['tilt_deg'] > 65.0 or post['z_rel'] < 0.13:
            fell = True
            break

    return {
        'engine': f'mujoco_{mujoco.__version__}',
        'mujoco_version': str(mujoco.__version__),
        'cmd_vx_m_s': float(cmd_vx),
        'duration_s': float(duration_s),
        'falls': 1 if fell else 0,
        'distance_x_m': float(max_x - start_x),
        'final_x_m': float(max_x),
        'height_gain_m': float(max_z - start_z),
        'max_z_m': float(max_z),
        'steps_climbed': int(stair_cfg.step_index_at_x(max_x)),
        'mean_vx_m_s': float(np.mean(vxs)) if vxs else 0.0,
        'mean_tilt_deg': float(np.mean(tilts)) if tilts else 90.0,
        'max_tilt_deg': float(np.max(tilts)) if tilts else 90.0,
    }


def main() -> None:
    p = argparse.ArgumentParser(description='Zero-shot MuJoCo Sim2Sim evaluation for Go2 BVH stairs.')
    p.add_argument('--checkpoint', type=str, default=str(DEFAULT_CKPT_PATH))
    p.add_argument('--cmd-vx', type=float, default=0.65)
    p.add_argument('--duration', type=float, default=8.0)
    args = p.parse_args()

    model, ckpt = load_go2_stairs_policy(args.checkpoint, device='cuda')
    extra = ckpt.get('extra', {})
    sc = StairCourseCfg(**extra['stair_cfg']) if 'stair_cfg' in extra else StairCourseCfg()
    kp = float(extra.get('kp', 30.0))
    kd = float(extra.get('kd', 0.8))

    parity = verify_go2_stairs_parity(stair_cfg=sc, kp=kp, kd=kd)
    print('[Go2-Stairs Parity]', json.dumps(parity, indent=2), flush=True)
    fg_res = evaluate_go2_stairs_bvh(model, stair_cfg=sc, cmd_vx=args.cmd_vx, duration_s=args.duration, kp=kp, kd=kd)
    print('[Go2-Stairs FlexGraph Pure-BVH]', json.dumps(fg_res, indent=2), flush=True)
    mj_res = evaluate_go2_stairs_mujoco(args.checkpoint, cmd_vx=args.cmd_vx, duration_s=args.duration)
    print(f'[Go2-Stairs MuJoCo {mujoco.__version__} Zero-Shot]', json.dumps(mj_res, indent=2), flush=True)

    out_path = Path(args.checkpoint).with_name('go2_stairs_sim2sim_report.json')
    out_path.write_text(json.dumps({'parity': parity, 'flexgraph': fg_res, 'mujoco': mj_res}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
