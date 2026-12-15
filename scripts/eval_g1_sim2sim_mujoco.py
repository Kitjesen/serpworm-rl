"""Zero-Shot MuJoCo Sim2Sim Validation for 23-DoF Unitree G1 Humanoid Bipedal Walking.

Builds an independent MuJoCo 4.1+ MJCF directly from FlexGraph's compiled ``ArticulationTree``
for ``unitree_g1`` (exact link masses, COMs, full inertia tensors, exact ``X_T_quat`` transforms,
joint axes/limits/armature, foot contact spheres & limb capsules, speed-derated PD torque control),
verifies exact convention & FK parity against ``G1HumanoidWalkEnv``, and evaluates the trained
checkpoint zero-shot via real ``mujoco.mj_step`` dynamics!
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

from train_g1_fast import (  # noqa: E402
    DEFAULT_G1_CKPT_PATH,
    G1HumanoidWalkEnv,
    evaluate_g1_flexgraph,
)

from flexgraph.assets_zoo import load_zoo_robot  # noqa: E402
from flexgraph.featherstone import compile_articulation_tree  # noqa: E402
from flexgraph.lab.fast_ppo import AsymmetricActorCritic  # noqa: E402


def build_g1_mujoco_physics_xml(
    *,
    dt: float = 0.005,
    integrator: str = 'implicitfast',
) -> tuple[str, dict[str, Any]]:
    """Build exact MuJoCo MJCF directly from ``unitree_g1`` ``ArticulationTree``."""
    bundle = load_zoo_robot('unitree_g1')
    graph = bundle.graph
    tree = compile_articulation_tree(graph)

    root = ET.Element('mujoco', model='unitree_g1_sim2sim')
    ET.SubElement(root, 'compiler', angle='radian', coordinate='local', autolimits='true')
    ET.SubElement(
        root, 'option',
        timestep=f'{float(dt):.6f}',
        gravity=f'{graph.gravity[0]:.6f} {graph.gravity[1]:.6f} {graph.gravity[2]:.6f}',
        integrator=str(integrator),
        iterations='60',
        tolerance='1e-8',
    )
    wb = ET.SubElement(root, 'worldbody')

    # Floor plane: contype=2 conaffinity=1, low mu so MuJoCo max-combine uses collider's exact mu
    ET.SubElement(
        wb, 'geom', name='ground_plane', type='plane', size='35 35 0.1', pos='0 0 0',
        contype='2', conaffinity='1', condim='3', friction='0.01 0.005 0.0001',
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
                    friction=f'{col.mu:.4f} 0.005 0.0001',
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
                    friction=f'{col.mu:.4f} 0.005 0.0001',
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
    pelvis = ET.SubElement(wb, 'body', name=tree.body_names[0], pos=f'0 0 {z0:.6f}')
    ET.SubElement(pelvis, 'freejoint', name='pelvis_free')
    _add_inertial(pelvis, 0)
    _add_colliders(pelvis, 0)

    actuator = ET.SubElement(root, 'actuator')
    body_elems: dict[int, ET.Element] = {0: pelvis}
    for tb in range(1, tree.n_bodies):
        p_tb = tree.parent[tb]
        px, py, pz = tree.X_T_pos[tb]
        qx, qy, qz, qw = tree.X_T_quat[tb]
        be = ET.SubElement(
            body_elems[p_tb], 'body', name=tree.body_names[tb],
            pos=f'{px:.6f} {py:.6f} {pz:.6f}',
            quat=f'{qw:.10f} {qx:.10f} {qy:.10f} {qz:.10f}',
        )
        body_elems[tb] = be
        ax = tree.axis_local[tb]
        arm = float(tree.armature[tree.v_offset[tb]])
        j_kw: dict[str, str] = {
            'name': tree.joint_names[tb],
            'type': 'hinge',
            'axis': f'{ax[0]:.8f} {ax[1]:.8f} {ax[2]:.8f}',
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

    n_act = int(tree.n_act)
    specs = {
        'n_act': n_act,
        'q_default': np.asarray(tree.q_default, dtype=np.float64),
        'kp': np.asarray([tree.kp[tree.body_of_act[a]] for a in range(n_act)], dtype=np.float64),
        'kd': np.asarray([tree.kd[tree.body_of_act[a]] for a in range(n_act)], dtype=np.float64),
        'tau_max': np.asarray([tree.tau_max[tree.body_of_act[a]] for a in range(n_act)], dtype=np.float64),
        'omega_max': np.asarray([tree.omega_max[tree.body_of_act[a]] for a in range(n_act)], dtype=np.float64),
        'joint_names': [tree.joint_names[tree.body_of_act[a]] for a in range(n_act)],
        'total_mass_kg': float(sum(tree.mass)),
    }
    return ET.tostring(root, encoding='unicode'), specs


def load_g1_policy(ckpt_path: Path | str, device: str = 'cpu') -> tuple[AsymmetricActorCritic, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get('cfg', {})
    model = AsymmetricActorCritic(
        obs_dim=int(ckpt['obs_dim']),
        critic_obs_dim=int(ckpt['critic_obs_dim']),
        action_dim=int(ckpt['action_dim']),
        actor_hidden_dims=tuple(cfg.get('actor_hidden_dims', (512, 256, 128))),
        critic_hidden_dims=tuple(cfg.get('critic_hidden_dims', (512, 256, 128))),
        activation=str(cfg.get('activation', 'elu')),
        initial_std=float(cfg.get('initial_std', 0.75)),
        min_std=float(cfg.get('min_std', 0.1)),
        max_std=float(cfg.get('max_std', 1.5)),
        normalize_obs=bool(cfg.get('normalize_obs', True)),
        obs_clip=float(cfg.get('obs_clip', 10.0)),
    ).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model, ckpt


def _extract_g1_mujoco_obs(
    mj_data: mujoco.MjData,
    pelvis_id: int,
    q_default_j: np.ndarray,
    cmd: np.ndarray,
    phase: float,
    last_action: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    n_act = q_default_j.size
    R_wb = mj_data.xmat[pelvis_id].reshape(3, 3)
    R_bw = R_wb.T
    v_lin_b = R_bw @ mj_data.qvel[0:3]
    w_ang_b = mj_data.qvel[3:6].copy()
    g_b = R_bw @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    q_j = mj_data.qpos[7: 7 + n_act]
    qd_j = mj_data.qvel[6: 6 + n_act]

    ang = 2.0 * math.pi * float(phase)
    obs = np.empty(14 + 3 * n_act, dtype=np.float32)
    obs[0:3] = v_lin_b * 2.0
    obs[3:6] = w_ang_b * 0.25
    obs[6:9] = g_b
    obs[9] = cmd[0] * 2.0
    obs[10] = cmd[1] * 2.0
    obs[11] = cmd[2] * 0.25
    obs[12] = math.sin(ang)
    obs[13] = math.cos(ang)
    obs[14: 14 + n_act] = q_j - q_default_j
    obs[14 + n_act: 14 + 2 * n_act] = qd_j * 0.05
    obs[14 + 2 * n_act:] = last_action

    cos_tilt = float(np.clip(-g_b[2], -1.0, 1.0))
    info = {
        'pos': mj_data.qpos[0:3].copy(),
        'v_lin_b': v_lin_b,
        'tilt_deg': float(math.degrees(math.acos(cos_tilt))),
    }
    return obs, info


def verify_g1_parity(dt: float = 0.005) -> dict[str, float]:
    """Verify exact mass, foot FK, and 83D observation parity between FlexGraph G1 and MuJoCo."""
    xml_str, specs = build_g1_mujoco_physics_xml(dt=dt)
    mj_model = mujoco.MjModel.from_xml_string(xml_str)
    mj_data = mujoco.MjData(mj_model)
    pelvis_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, 'pelvis')
    lf_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, 'left_ankle_roll_link')
    rf_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, 'right_ankle_roll_link')

    env = G1HumanoidWalkEnv(num_envs=1, dt=dt, enable_dr=False, obs_noise=False, randomize_pose=False)
    env.reset(randomize_pose=False)
    cmd = np.array([0.70, -0.05, 0.15], dtype=np.float64)
    phase = 0.37
    env.set_commands(float(cmd[0]), float(cmd[1]), float(cmd[2]))
    env.phase_buf.fill_(phase)

    n_act = specs['n_act']
    q_test = specs['q_default'].copy()
    q_test[0:3] = [0.25, -0.10, 0.78]
    r, p, y = 0.06, -0.09, 0.35
    cr, sr = math.cos(r / 2), math.sin(r / 2)
    cp, sp = math.cos(p / 2), math.sin(p / 2)
    cy, sy = math.cos(y / 2), math.sin(y / 2)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    q_test[3:7] = [qx, qy, qz, qw]
    q_test[7:] += np.linspace(-0.15, 0.15, n_act)

    mj_data.qpos[0:3] = q_test[0:3]
    mj_data.qpos[3:7] = [qw, qx, qy, qz]
    mj_data.qpos[7:] = q_test[7:]
    mujoco.mj_forward(mj_model, mj_data)
    R_wb = mj_data.xmat[pelvis_id].reshape(3, 3)

    v_b = np.array([0.72, -0.08, 0.03], dtype=np.float64)
    w_b = np.array([0.10, -0.14, 0.22], dtype=np.float64)
    qd_j = np.linspace(-0.7, 0.7, n_act)
    mj_data.qvel[0:3] = R_wb @ v_b
    mj_data.qvel[3:6] = w_b
    mj_data.qvel[6:] = qd_j
    mujoco.mj_forward(mj_model, mj_data)

    env.solver.st_q_soa[: env.tree.n_q, 0].copy_(torch.tensor(q_test, device=env.device, dtype=torch.float32))
    env.solver.st_qd_soa[: env.tree.n_v, 0].copy_(
        torch.tensor(np.concatenate([w_b, v_b, qd_j]), device=env.device, dtype=torch.float32)
    )
    env.solver.sync_fk()
    env.last_action_buf.zero_()
    env._write_obs_inplace(add_noise=False)

    obs_fg = env.obs_buf[0].detach().cpu().numpy()
    obs_mj, _ = _extract_g1_mujoco_obs(
        mj_data, pelvis_id, specs['q_default'][7:], cmd, phase, np.zeros(n_act, dtype=np.float32),
    )
    obs_diff = float(np.max(np.abs(obs_fg - obs_mj)))
    x_fg = env.solver.x[0].detach().cpu().numpy()
    lf_diff = float(np.linalg.norm(x_fg[env.left_foot_bid, :3] - mj_data.xpos[lf_id]))
    rf_diff = float(np.linalg.norm(x_fg[env.right_foot_bid, :3] - mj_data.xpos[rf_id]))
    mass_diff = abs(float(mj_model.body_mass.sum()) - specs['total_mass_kg'])
    return {
        'mass_diff_kg': mass_diff,
        'obs_83d_max_diff': obs_diff,
        'foot_fk_max_diff_m': max(lf_diff, rf_diff),
    }


@torch.no_grad()
def evaluate_g1_mujoco(
    ckpt_path: Path | str = DEFAULT_G1_CKPT_PATH,
    *,
    cmd_vx: float = 0.70,
    duration_s: float = 6.0,
    dt: float = 0.005,
    decimation: int = 4,
    integrator: str = 'implicitfast',
) -> dict[str, Any]:
    """Run independent zero-shot MuJoCo ``mj_step`` evaluation of trained Unitree G1 policy."""
    model, ckpt = load_g1_policy(ckpt_path, device='cpu')
    extra = ckpt.get('extra', {})
    gait_freq_hz = float(extra.get('gait_freq_hz', 1.35))
    action_scale = float(extra.get('action_scale', 0.25))
    clip_actions = float(extra.get('clip_actions', 4.0))

    xml_str, specs = build_g1_mujoco_physics_xml(dt=dt, integrator=integrator)
    mj_model = mujoco.MjModel.from_xml_string(xml_str)
    mj_data = mujoco.MjData(mj_model)
    pelvis_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, 'pelvis')
    lf_geoms = {
        mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, f'left_foot_{k}_col') for k in range(4)
    }
    rf_geoms = {
        mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, f'right_foot_{k}_col') for k in range(4)
    }

    q_def = specs['q_default']
    q_def_j = q_def[7:].copy()
    n_act = specs['n_act']
    mj_data.qpos[0:3] = q_def[0:3]
    mj_data.qpos[3:7] = [q_def[6], q_def[3], q_def[4], q_def[5]]
    mj_data.qpos[7:] = q_def_j
    mj_data.qvel[:] = 0.0
    mujoco.mj_forward(mj_model, mj_data)

    kp, kd, tmax, wmax = specs['kp'], specs['kd'], specs['tau_max'], specs['omega_max']
    cmd = np.array([float(cmd_vx), 0.0, 0.0], dtype=np.float64)
    last_action = np.zeros(n_act, dtype=np.float32)

    step_dt = dt * decimation
    n_steps = int(round(duration_s / step_dt))
    ss_start = int(round(0.8 / step_dt))
    phase = 0.0
    start_x = float(mj_data.qpos[0])
    fell = False
    vxs, heights, tilts, lr_alt = [], [], [], []

    for t in range(n_steps):
        obs_np, _ = _extract_g1_mujoco_obs(mj_data, pelvis_id, q_def_j, cmd, phase, last_action)
        act_t = model.act_inference(torch.from_numpy(obs_np)[None, :])[0]
        act_np = np.clip(act_t.numpy(), -clip_actions, clip_actions).astype(np.float32)
        last_action = act_np
        q_tgt = q_def_j + action_scale * act_np.astype(np.float64)

        for _ in range(decimation):
            qj = mj_data.qpos[7:]
            qdj = mj_data.qvel[6:]
            tp = kp * (q_tgt - qj) - kd * qdj
            tc = np.where(tp * qdj > 0.0, tmax * np.clip(1.0 - np.abs(qdj) / wmax, 0.0, 1.0), tmax)
            mj_data.ctrl[:] = np.clip(tp, -tc, tc)
            mujoco.mj_step(mj_model, mj_data)

        phase = (phase + gait_freq_hz * step_dt) % 1.0
        _, post = _extract_g1_mujoco_obs(mj_data, pelvis_id, q_def_j, cmd, phase, last_action)
        if post['tilt_deg'] > 48.0 or post['pos'][2] < 0.45:
            fell = True
            break
        if t >= ss_start:
            vxs.append(float(post['v_lin_b'][0]))
            heights.append(float(post['pos'][2]))
            tilts.append(float(post['tilt_deg']))
            cl, cr = False, False
            for ci in range(mj_data.ncon):
                c = mj_data.contact[ci]
                if c.geom1 in lf_geoms or c.geom2 in lf_geoms:
                    cl = True
                if c.geom1 in rf_geoms or c.geom2 in rf_geoms:
                    cr = True
            lr_alt.append(1.0 if (cl != cr) else 0.0)

    end_x = float(mj_data.qpos[0])
    return {
        'engine': f'mujoco_{mujoco.__version__}',
        'mujoco_version': str(mujoco.__version__),
        'cmd_vx_m_s': float(cmd_vx),
        'duration_s': float(duration_s),
        'falls': 1 if fell else 0,
        'distance_x_m': float(end_x - start_x),
        'mean_vx_m_s': float(np.mean(vxs)) if vxs else 0.0,
        'vx_mae_m_s': float(np.mean(np.abs(np.asarray(vxs) - cmd_vx))) if vxs else 99.0,
        'mean_pelvis_z_m': float(np.mean(heights)) if heights else 0.0,
        'mean_tilt_deg': float(np.mean(tilts)) if tilts else 90.0,
        'max_tilt_deg': float(np.max(tilts)) if tilts else 90.0,
        'single_support_frac': float(np.mean(lr_alt)) if lr_alt else 0.0,
    }


def main() -> None:
    p = argparse.ArgumentParser(description='Zero-shot MuJoCo Sim2Sim validation for Unitree G1.')
    p.add_argument('--checkpoint', type=str, default=str(DEFAULT_G1_CKPT_PATH))
    p.add_argument('--cmd-vx', type=float, default=0.70)
    p.add_argument('--duration', type=float, default=6.0)
    args = p.parse_args()

    model, ckpt = load_g1_policy(args.checkpoint, device='cuda')
    extra = ckpt.get('extra', {})
    gait_freq = float(extra.get('gait_freq_hz', 1.35))
    act_scale = float(extra.get('action_scale', 0.25))

    parity = verify_g1_parity()
    print('[G1 Parity]', json.dumps(parity, indent=2), flush=True)
    fg_res = evaluate_g1_flexgraph(
        model, cmd_vx=args.cmd_vx, duration_s=args.duration, gait_freq_hz=gait_freq, action_scale=act_scale,
    )
    print('[G1 FlexGraph Eval]', json.dumps(fg_res, indent=2), flush=True)
    mj_res = evaluate_g1_mujoco(args.checkpoint, cmd_vx=args.cmd_vx, duration_s=args.duration)
    print(f'[G1 MuJoCo {mujoco.__version__} Zero-Shot]', json.dumps(mj_res, indent=2), flush=True)

    out_path = Path(args.checkpoint).with_name('g1_sim2sim_report.json')
    out_path.write_text(json.dumps({'parity': parity, 'flexgraph': fg_res, 'mujoco': mj_res}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
