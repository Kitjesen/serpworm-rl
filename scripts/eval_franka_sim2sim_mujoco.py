"""Independent MuJoCo Sim2Sim Verification of Franka Panda Contact-Rich Cube Grasp & Lift.

Builds an independent MuJoCo 4.1+ MJCF of ``franka_panda`` + tabletop + dynamic 3.6 cm cube
directly from FlexGraph's compiled ``ArticulationTree`` (matching link masses, full inertia
tensors, exact ``X_T_quat`` transforms, ``<equality><joint>`` mimic jaw constraint, ``condim=4``
torsional friction ``friction="1.2 0.02 0.0005"``, and speed-derated PD torque actuators),
verifies exact 41D observation & EE FK parity against ``FrankaCubeGraspEnv``, and cross-validates
the trained closed-loop neural grasp policy zero-shot in real ``mujoco.mj_step`` dynamics!
"""
from __future__ import annotations

import argparse
import json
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

from train_franka_grasp import (  # noqa: E402
    CUBE_HALF,
    CUBE_MASS_KG,
    CUBE_MU,
    CUBE_REST_Z,
    CUBE_TORSIONAL_MU,
    DEFAULT_FRANKA_CKPT_PATH,
    FRANKA_READY_Q,
    FrankaCubeGraspEnv,
    LIFT_GOAL_Z,
    PAD_LOCAL,
    TABLE_HALF,
    TABLE_POS,
    evaluate_franka_grasp_flexgraph,
)

from flexgraph.assets_zoo import load_zoo_robot  # noqa: E402
from flexgraph.featherstone import compile_articulation_tree  # noqa: E402
from flexgraph.lab.fast_ppo import AsymmetricActorCritic  # noqa: E402


def build_franka_grasp_mujoco_xml(
    *,
    cube_xy: tuple[float, float] = (0.33, 0.0),
    dt: float = 0.002,
    condim: int = 4,
    torsional_mu: float = CUBE_TORSIONAL_MU,
    integrator: str = 'implicitfast',
) -> tuple[str, dict[str, Any]]:
    """Build exact MuJoCo MJCF of Franka Panda + table + dynamic cube matching ``FrankaCubeGraspEnv``."""
    bundle = load_zoo_robot('franka_panda')
    graph = bundle.graph
    tree = compile_articulation_tree(graph)

    root = ET.Element('mujoco', model='franka_grasp_sim2sim')
    ET.SubElement(root, 'compiler', angle='radian', coordinate='local', autolimits='true')
    ET.SubElement(
        root, 'option',
        timestep=f'{float(dt):.6f}',
        gravity=f'{graph.gravity[0]:.6f} {graph.gravity[1]:.6f} {graph.gravity[2]:.6f}',
        integrator=str(integrator),
        iterations='80',
        tolerance='1e-9',
        noslip_iterations='6',
    )
    wb = ET.SubElement(root, 'worldbody')

    # Tabletop (contype=2, conaffinity=4 -> collides with dynamic cube)
    ET.SubElement(
        wb, 'geom', name='table_geom', type='box',
        pos=f'{TABLE_POS[0]:.6f} {TABLE_POS[1]:.6f} {TABLE_POS[2]:.6f}',
        size=f'{TABLE_HALF[0]:.6f} {TABLE_HALF[1]:.6f} {TABLE_HALF[2]:.6f}',
        contype='2', conaffinity='4', condim=str(int(condim)),
        friction=f'0.8 {torsional_mu:.6f} 0.0005',
    )

    # Dynamic grasp cube (contype=4, conaffinity=3 -> collides with robot & table)
    cx, cy = float(cube_xy[0]), float(cube_xy[1])
    cube_body = ET.SubElement(wb, 'body', name='grasp_cube', pos=f'{cx:.6f} {cy:.6f} {CUBE_REST_Z:.6f}')
    ET.SubElement(cube_body, 'freejoint', name='cube_free')
    # Solid box inertia: I = m/12 * (b^2 + c^2)
    hx, hy, hz = CUBE_HALF
    ix = CUBE_MASS_KG * ((2.0 * hy) ** 2 + (2.0 * hz) ** 2) / 12.0
    iy = CUBE_MASS_KG * ((2.0 * hx) ** 2 + (2.0 * hz) ** 2) / 12.0
    iz = CUBE_MASS_KG * ((2.0 * hx) ** 2 + (2.0 * hy) ** 2) / 12.0
    ET.SubElement(
        cube_body, 'inertial', pos='0 0 0', mass=f'{CUBE_MASS_KG:.6f}',
        diaginertia=f'{ix:.10f} {iy:.10f} {iz:.10f}',
    )
    ET.SubElement(
        cube_body, 'geom', name='grasp_cube_geom', type='box',
        size=f'{hx:.6f} {hy:.6f} {hz:.6f}',
        contype='4', conaffinity='3', condim=str(int(condim)),
        friction=f'{CUBE_MU:.4f} {torsional_mu:.6f} 0.0005',
    )

    # Index colliders from graph metadata (including box finger pads!)
    box_cols_by_body: dict[int, list[dict[str, Any]]] = {}
    for bc in graph.metadata.get('box_colliders', ()):
        box_cols_by_body.setdefault(int(bc['body_id']), []).append(bc)
    cap_cols_by_body: dict[int, list[Any]] = {}
    for col in tree.colliders:
        cap_cols_by_body.setdefault(int(col.body_id), []).append(col)

    def _add_inertial(elem: ET.Element, tb: int) -> None:
        c = tree.com[tb]
        ib = tree.I_body[tb]
        ET.SubElement(
            elem, 'inertial', pos=f'{c[0]:.8f} {c[1]:.8f} {c[2]:.8f}',
            mass=f'{tree.mass[tb]:.8f}',
            fullinertia=f'{ib[0]:.10f} {ib[4]:.10f} {ib[8]:.10f} {ib[1]:.10f} {ib[2]:.10f} {ib[5]:.10f}',
        )

    def _add_robot_geoms(elem: ET.Element, tb: int) -> None:
        gb = int(tree.tree_to_graph_body[tb])
        bname = tree.body_names[tb]
        for bc in box_cols_by_body.get(gb, ()):
            lp = bc['local_pos']
            he = bc['half_extents']
            mu = CUBE_MU if 'finger' in bname else float(bc.get('mu', 0.8))
            ET.SubElement(
                elem, 'geom', name=f'{bc["name"]}_col', type='box',
                pos=f'{lp[0]:.6f} {lp[1]:.6f} {lp[2]:.6f}',
                size=f'{he[0]:.6f} {he[1]:.6f} {he[2]:.6f}',
                contype='1', conaffinity='4', condim=str(int(condim)),
                friction=f'{mu:.4f} {torsional_mu:.6f} 0.0005',
            )
        for col in cap_cols_by_body.get(tb, ()):
            if col.is_sphere:
                ET.SubElement(
                    elem, 'geom', name=f'{col.name}_col', type='sphere',
                    pos=f'{col.p_a[0]:.6f} {col.p_a[1]:.6f} {col.p_a[2]:.6f}',
                    size=f'{col.radius_m:.6f}',
                    contype='1', conaffinity='4', condim=str(int(condim)),
                    friction=f'{col.mu:.4f} {torsional_mu:.6f} 0.0005',
                )
            else:
                ET.SubElement(
                    elem, 'geom', name=f'{col.name}_col', type='capsule',
                    fromto=(
                        f'{col.p_a[0]:.6f} {col.p_a[1]:.6f} {col.p_a[2]:.6f} '
                        f'{col.p_b[0]:.6f} {col.p_b[1]:.6f} {col.p_b[2]:.6f}'
                    ),
                    size=f'{col.radius_m:.6f}',
                    contype='1', conaffinity='4', condim=str(int(condim)),
                    friction=f'{col.mu:.4f} {torsional_mu:.6f} 0.0005',
                )
        if bname in ('panda_leftfinger', 'panda_rightfinger'):
            ET.SubElement(
                elem, 'site', name=f'{bname}_pad_site',
                pos=f'{PAD_LOCAL[0]:.6f} {PAD_LOCAL[1]:.6f} {PAD_LOCAL[2]:.6f}', size='0.004',
            )

    # Fixed base link0
    p0 = tree.X_T_pos[0]
    q0 = tree.X_T_quat[0]
    link0 = ET.SubElement(
        wb, 'body', name=tree.body_names[0],
        pos=f'{p0[0]:.6f} {p0[1]:.6f} {p0[2]:.6f}',
        quat=f'{q0[3]:.10f} {q0[0]:.10f} {q0[1]:.10f} {q0[2]:.10f}',
    )
    _add_inertial(link0, 0)
    _add_robot_geoms(link0, 0)

    actuator = ET.SubElement(root, 'actuator')
    body_elems: dict[int, ET.Element] = {0: link0}
    for tb in range(1, tree.n_bodies):
        p_tb = tree.parent[tb]
        px, py, pz = tree.X_T_pos[tb]
        qx, qy, qz, qw = tree.X_T_quat[tb]
        be = ET.SubElement(
            body_elems[p_tb], 'body', name=tree.body_names[tb],
            pos=f'{px:.8f} {py:.8f} {pz:.8f}',
            quat=f'{qw:.10f} {qx:.10f} {qy:.10f} {qz:.10f}',
        )
        body_elems[tb] = be
        if tree.n_v_body[tb] > 0:
            ax = tree.axis_local[tb]
            jtype = 'slide' if tree.joint_type[tb] == 3 else 'hinge'
            arm = float(tree.armature[tree.v_offset[tb]])
            j_kw: dict[str, str] = {
                'name': tree.joint_names[tb],
                'type': jtype,
                'axis': f'{ax[0]:.8f} {ax[1]:.8f} {ax[2]:.8f}',
                'armature': f'{arm:.6f}',
                'damping': '0.0',
            }
            if tree.has_limits[tb]:
                j_kw['limited'] = 'true'
                j_kw['range'] = f'{tree.q_min[tb]:.6f} {tree.q_max[tb]:.6f}'
            ET.SubElement(be, 'joint', **j_kw)
            if tree.act_idx_of_body[tb] >= 0:
                tlim = float(tree.tau_max[tb])
                ET.SubElement(
                    actuator, 'motor', name=f'{tree.joint_names[tb]}_motor',
                    joint=tree.joint_names[tb], gear='1', ctrllimited='true',
                    ctrlrange=f'{-tlim:.6f} {tlim:.6f}',
                )
        _add_inertial(be, tb)
        _add_robot_geoms(be, tb)

    # Exact <mimic> equality constraint: panda_finger_joint2 == panda_finger_joint1
    eq = ET.SubElement(root, 'equality')
    ET.SubElement(
        eq, 'joint', name='mimic_finger2',
        joint1='panda_finger_joint2', joint2='panda_finger_joint1',
        polycoef='0 1 0 0 0',
        solref='0.002 1.0', solimp='0.99 0.999 0.0001',
    )

    n_act = int(tree.n_act)
    specs = {
        'n_act': n_act,
        'kp': np.asarray([tree.kp[tree.body_of_act[a]] for a in range(n_act)], dtype=np.float64),
        'kd': np.asarray([tree.kd[tree.body_of_act[a]] for a in range(n_act)], dtype=np.float64),
        'tau_max': np.asarray([tree.tau_max[tree.body_of_act[a]] for a in range(n_act)], dtype=np.float64),
        'omega_max': np.asarray([tree.omega_max[tree.body_of_act[a]] for a in range(n_act)], dtype=np.float64),
        'q_min': np.asarray([tree.q_min[tree.body_of_act[a]] for a in range(n_act)], dtype=np.float64),
        'q_max': np.asarray([tree.q_max[tree.body_of_act[a]] for a in range(n_act)], dtype=np.float64),
        'joint_names': [tree.joint_names[tb] for tb in range(tree.n_bodies) if tree.n_v_body[tb] > 0],
    }
    return ET.tostring(root, encoding='unicode'), specs


def load_franka_grasp_policy(ckpt_path: Path | str, device: str = 'cpu') -> tuple[AsymmetricActorCritic, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get('cfg', {})
    model = AsymmetricActorCritic(
        obs_dim=int(ckpt['obs_dim']),
        critic_obs_dim=int(ckpt['critic_obs_dim']),
        action_dim=int(ckpt['action_dim']),
        actor_hidden_dims=tuple(cfg.get('actor_hidden_dims', (256, 128, 64))),
        critic_hidden_dims=tuple(cfg.get('critic_hidden_dims', (256, 128, 64))),
        activation=str(cfg.get('activation', 'elu')),
        initial_std=float(cfg.get('initial_std', 0.45)),
        min_std=float(cfg.get('min_std', 0.05)),
        max_std=float(cfg.get('max_std', 1.5)),
        normalize_obs=bool(cfg.get('normalize_obs', True)),
        obs_clip=float(cfg.get('obs_clip', 10.0)),
    ).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model, ckpt


def _extract_franka_mujoco_obs(
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    q_idx: np.ndarray,
    v_idx: np.ndarray,
    cube_q_adr: int,
    cube_v_adr: int,
    lf_site_id: int,
    rf_site_id: int,
    q_ready: np.ndarray,
    goal_pos: np.ndarray,
    last_action: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    q_j = mj_data.qpos[q_idx]
    qd_j = mj_data.qvel[v_idx]
    p_ee = 0.5 * (mj_data.site_xpos[lf_site_id] + mj_data.site_xpos[rf_site_id])
    p_cube = mj_data.qpos[cube_q_adr: cube_q_adr + 3].copy()
    v_cube = mj_data.qvel[cube_v_adr: cube_v_adr + 3].copy()

    obs = np.concatenate([
        q_j - q_ready,
        qd_j * 0.2,
        p_ee,
        p_cube,
        p_cube - p_ee,
        goal_pos - p_cube,
        v_cube,
        last_action,
    ]).astype(np.float32)
    info = {
        'p_ee': p_ee.copy(),
        'p_cube': p_cube.copy(),
        'mimic_err': abs(float(q_j[8] - q_j[7])),
    }
    return obs, info


def verify_franka_grasp_parity(cube_xy: tuple[float, float] = (0.33, 0.015)) -> dict[str, float]:
    """Verify exact EE FK and 41D obs parity between ``FrankaCubeGraspEnv`` and MuJoCo."""
    xml_str, specs = build_franka_grasp_mujoco_xml(cube_xy=cube_xy)
    mj_model = mujoco.MjModel.from_xml_string(xml_str)
    mj_data = mujoco.MjData(mj_model)

    q_idx = np.array([mj_model.jnt_qposadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, nm)] for nm in specs['joint_names']])
    v_idx = np.array([mj_model.jnt_dofadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, nm)] for nm in specs['joint_names']])
    cube_j = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, 'cube_free')
    cube_q_adr = int(mj_model.jnt_qposadr[cube_j])
    cube_v_adr = int(mj_model.jnt_dofadr[cube_j])
    lf_site = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, 'panda_leftfinger_pad_site')
    rf_site = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, 'panda_rightfinger_pad_site')

    env = FrankaCubeGraspEnv(num_envs=1, randomize_cube=False, obs_noise=False)
    env.reset(randomize_cube=False, fixed_cube_xy=cube_xy)

    q_ready = np.asarray(FRANKA_READY_Q, dtype=np.float64)
    q_test = q_ready + np.array([0.08, -0.10, 0.05, 0.12, -0.06, 0.07, -0.09, -0.012, -0.012])
    qd_test = np.linspace(-0.4, 0.4, 9)
    mj_data.qpos[q_idx] = q_test
    mj_data.qvel[v_idx] = qd_test
    mj_data.qpos[cube_q_adr: cube_q_adr + 3] = [cube_xy[0], cube_xy[1], CUBE_REST_Z + 0.04]
    mj_data.qpos[cube_q_adr + 3: cube_q_adr + 7] = [1.0, 0.0, 0.0, 0.0]
    mj_data.qvel[cube_v_adr: cube_v_adr + 3] = [0.02, -0.01, 0.05]
    mujoco.mj_forward(mj_model, mj_data)

    env.world.q[0].copy_(torch.tensor(q_test, device=env.device, dtype=torch.float32))
    env.world.qd[0].copy_(torch.tensor(qd_test, device=env.device, dtype=torch.float32))
    env.world.obj_x[0, env.cube_oid, :3].copy_(torch.tensor([cube_xy[0], cube_xy[1], CUBE_REST_Z + 0.04], device=env.device))
    env.world.obj_v[0, env.cube_oid, :3].copy_(torch.tensor([0.02, -0.01, 0.05], device=env.device))
    env.world.sync_fk()
    env.last_action_buf.zero_()
    env._write_obs_inplace(add_noise=False)

    goal = np.array([cube_xy[0], cube_xy[1], LIFT_GOAL_Z], dtype=np.float64)
    obs_fg = env.obs_buf[0].detach().cpu().numpy()
    obs_mj, info_mj = _extract_franka_mujoco_obs(
        mj_model, mj_data, q_idx, v_idx, cube_q_adr, cube_v_adr, lf_site, rf_site,
        q_ready, goal, np.zeros(8, dtype=np.float32),
    )
    p_ee_fg = env._ee_pad_positions()[0][0].detach().cpu().numpy()
    return {
        'obs_41d_max_diff': float(np.max(np.abs(obs_fg - obs_mj))),
        'ee_fk_diff_m': float(np.linalg.norm(p_ee_fg - info_mj['p_ee'])),
    }


@torch.no_grad()
def evaluate_franka_grasp_mujoco(
    ckpt_path: Path | str = DEFAULT_FRANKA_CKPT_PATH,
    *,
    cube_xy: tuple[float, float] = (0.33, 0.0),
    duration_s: float = 2.4,
    dt: float = 0.002,
    decimation: int = 10,
    condim: int = 4,
    torsional_mu: float = CUBE_TORSIONAL_MU,
    integrator: str = 'implicitfast',
) -> dict[str, Any]:
    """Run independent zero-shot MuJoCo ``mj_step`` verification of trained Franka grasp policy."""
    model, ckpt = load_franka_grasp_policy(ckpt_path, device='cpu')
    extra = ckpt.get('extra', {})
    arm_scale = float(extra.get('arm_scale', 0.45))
    clip_actions = float(extra.get('clip_actions', 1.0))
    q_ready = np.asarray(extra.get('q_ready', list(FRANKA_READY_Q)), dtype=np.float64)

    xml_str, specs = build_franka_grasp_mujoco_xml(
        cube_xy=cube_xy, dt=dt, condim=condim, torsional_mu=torsional_mu, integrator=integrator,
    )
    mj_model = mujoco.MjModel.from_xml_string(xml_str)
    mj_data = mujoco.MjData(mj_model)

    q_idx = np.array([mj_model.jnt_qposadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, nm)] for nm in specs['joint_names']])
    v_idx = np.array([mj_model.jnt_dofadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, nm)] for nm in specs['joint_names']])
    cube_j = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, 'cube_free')
    cube_q_adr = int(mj_model.jnt_qposadr[cube_j])
    cube_v_adr = int(mj_model.jnt_dofadr[cube_j])
    lf_site = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, 'panda_leftfinger_pad_site')
    rf_site = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, 'panda_rightfinger_pad_site')

    mj_data.qpos[q_idx] = q_ready
    mj_data.qvel[:] = 0.0
    mj_data.qpos[cube_q_adr: cube_q_adr + 3] = [float(cube_xy[0]), float(cube_xy[1]), CUBE_REST_Z]
    mj_data.qpos[cube_q_adr + 3: cube_q_adr + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(mj_model, mj_data)

    kp, kd, tmax, wmax = specs['kp'], specs['kd'], specs['tau_max'], specs['omega_max']
    q_lo, q_hi = specs['q_min'], specs['q_max']
    goal_pos = np.array([float(cube_xy[0]), float(cube_xy[1]), LIFT_GOAL_Z], dtype=np.float64)
    last_action = np.zeros(8, dtype=np.float32)

    step_dt = dt * decimation
    n_steps = int(round(duration_s / step_dt))
    z0 = float(mj_data.qpos[cube_q_adr + 2])
    max_z = z0
    max_mimic = 0.0

    for _ in range(n_steps):
        obs_np, _ = _extract_franka_mujoco_obs(
            mj_model, mj_data, q_idx, v_idx, cube_q_adr, cube_v_adr, lf_site, rf_site,
            q_ready, goal_pos, last_action,
        )
        act_t = model.act_inference(torch.from_numpy(obs_np)[None, :])[0]
        act_np = np.clip(act_t.numpy(), -clip_actions, clip_actions).astype(np.float32)
        last_action = act_np

        arm_t = np.clip(q_ready[:7] + arm_scale * act_np[:7].astype(np.float64), q_lo[:7], q_hi[:7])
        jaw_t = np.clip(0.022 + 0.018 * float(act_np[7]), 0.006, 0.040)
        q_tgt = np.concatenate([arm_t, [jaw_t]])

        for _ in range(decimation):
            qj_act = mj_data.qpos[q_idx[:8]]
            qdj_act = mj_data.qvel[v_idx[:8]]
            tp = kp * (q_tgt - qj_act) - kd * qdj_act
            tc = np.where(tp * qdj_act > 0.0, tmax * np.clip(1.0 - np.abs(qdj_act) / wmax, 0.0, 1.0), tmax)
            mj_data.ctrl[:] = np.clip(tp, -tc, tc)
            mujoco.mj_step(mj_model, mj_data)

        _, post = _extract_franka_mujoco_obs(
            mj_model, mj_data, q_idx, v_idx, cube_q_adr, cube_v_adr, lf_site, rf_site,
            q_ready, goal_pos, last_action,
        )
        max_z = max(max_z, float(post['p_cube'][2]))
        max_mimic = max(max_mimic, float(post['mimic_err']))

    _, final_info = _extract_franka_mujoco_obs(
        mj_model, mj_data, q_idx, v_idx, cube_q_adr, cube_v_adr, lf_site, rf_site,
        q_ready, goal_pos, last_action,
    )
    z_final = float(final_info['p_cube'][2])
    ee_cube_err_mm = float(np.linalg.norm(final_info['p_cube'] - final_info['p_ee']) * 1e3)
    return {
        'engine': f'mujoco_{mujoco.__version__}_condim{condim}',
        'mujoco_version': str(mujoco.__version__),
        'cube_xy': list(cube_xy),
        'z_cube_init_m': z0,
        'z_cube_final_m': z_final,
        'z_cube_max_m': max_z,
        'lift_final_m': z_final - z0,
        'lift_max_m': max_z - z0,
        'ee_cube_err_mm': ee_cube_err_mm,
        'max_mimic_err_rad': max_mimic,
        'success': bool((z_final - z0) > 0.12 and ee_cube_err_mm < 30.0),
    }


def main() -> None:
    p = argparse.ArgumentParser(description='Zero-shot MuJoCo verification for Franka Panda cube grasp.')
    p.add_argument('--checkpoint', type=str, default=str(DEFAULT_FRANKA_CKPT_PATH))
    p.add_argument('--duration', type=float, default=2.4)
    p.add_argument('--condim', type=int, default=4)
    args = p.parse_args()

    model, _ = load_franka_grasp_policy(args.checkpoint, device='cuda')
    parity = verify_franka_grasp_parity()
    print('[Franka-Grasp Parity]', json.dumps(parity, indent=2), flush=True)

    cases = [(0.33, 0.0), (0.35, 0.025), (0.34, -0.015), (0.32, 0.015), (0.32, -0.010)]
    fg_res = [evaluate_franka_grasp_flexgraph(model, cube_xy=xy, duration_s=args.duration, condim=args.condim) for xy in cases]
    mj_res = [evaluate_franka_grasp_mujoco(args.checkpoint, cube_xy=xy, duration_s=args.duration, condim=args.condim) for xy in cases]
    print('[Franka-Grasp FlexGraph]', json.dumps(fg_res, indent=2), flush=True)
    print(f'[Franka-Grasp MuJoCo {mujoco.__version__} Zero-Shot]', json.dumps(mj_res, indent=2), flush=True)

    out_path = Path(args.checkpoint).with_name('franka_sim2sim_report.json')
    out_path.write_text(json.dumps({'parity': parity, 'flexgraph': fg_res, 'mujoco': mj_res}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
