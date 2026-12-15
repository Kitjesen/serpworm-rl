"""Universal Zero-Dependency Pure-Rust Onboard Runtime v2 Verification Suite.

Covers:
  1. SWB1 `mlp_actor` export compression, 64B/16B alignment, IEEE CRC32 integrity & tamper rejection
  2. Exact FP32 numerical parity (`max_abs_diff < 1e-5`) vs PyTorch across:
       - Real converged Go2 checkpoint (`runs/go2_fast/go2_fast_policy.pt`, 48D -> 12D, [512,256,128] ELU + norm)
       - Synthetic Unitree G1 humanoid (81D -> 23D, [512,256,128] SiLU + norm)
       - Synthetic Franka Panda arm (32D -> 8D, [256,128] Tanh + output_tanh)
       - Synthetic deep ReLU MLP without observation normalization (64D -> 16D, [128,64,32,16])
  3. `GenericSafetyGuard` N-DoF watchdog triggers (joint-limit, tilt, non-finite, timeout, manual E-stop, PD clamp)
  4. Live Pure-Rust-in-MuJoCo 4.1+ 6.0 s Go2 Sim2Sim verification (`serpworm_deploy_rs.dll`, ZERO PyTorch in
     the control loop!) asserting `falls == 0`, `vx ~= 1.0 m/s`, `diag_trot_sync > 90%`, matching PyTorch MuJoCo Sim2Sim
  5. `serpworm-rt verify` & `serpworm-rt bench --model go2.swb` single-thread microsecond latency verification
"""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import torch
from torch import nn

from flexgraph.deploy_rust import (
    GenericSafetyConfig,
    GenericSafetyFault,
    RustMlpPolicyRuntime,
    benchmark_rust_swb,
    export_fast_ppo_to_swb,
    find_deploy_rust_cli,
    find_deploy_rust_lib,
    read_swb_header,
)
from flexgraph.featherstone import build_go2_rigid_quadruped_graph, compile_articulation_tree
from flexgraph.lab.fast_ppo import AsymmetricActorCritic

REPO_ROOT = Path(__file__).resolve().parents[1]
GO2_CKPT_PATH = REPO_ROOT / 'runs' / 'go2_fast' / 'go2_fast_policy.pt'
GO2_LEGS = ('FL', 'FR', 'RL', 'RR')


def _load_pytorch_go2(ckpt_path: Path) -> AsymmetricActorCritic:
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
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
    ).eval()
    model.load_state_dict(ckpt['model'])
    return model


def _build_go2_mujoco_physics_xml(dt: float = 0.005) -> tuple[str, dict[str, Any]]:
    """Pure-physics MuJoCo Go2 MJCF built directly from ``build_go2_rigid_quadruped_graph()``."""
    graph = build_go2_rigid_quadruped_graph()
    tree = compile_articulation_tree(graph)

    root = ET.Element('mujoco', model='go2_rust_sim2sim')
    ET.SubElement(root, 'compiler', angle='radian', coordinate='local', autolimits='true')
    ET.SubElement(
        root, 'option',
        timestep=f'{float(dt):.6f}',
        gravity=f'{graph.gravity[0]:.6f} {graph.gravity[1]:.6f} {graph.gravity[2]:.6f}',
        integrator='implicitfast',
        iterations='50',
        tolerance='1e-8',
    )
    wb = ET.SubElement(root, 'worldbody')
    ET.SubElement(
        wb, 'geom',
        name='ground_plane',
        type='plane',
        size='45 45 0.1',
        pos='0 0 0',
        contype='2',
        conaffinity='1',
        condim='3',
        friction='0.01 0.005 0.0001',
    )

    caps_by_body: dict[int, list[Any]] = {}
    for col in tree.colliders:
        caps_by_body.setdefault(int(col.body_id), []).append(col)

    def _add_colliders(elem: ET.Element, tb: int) -> None:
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
                )

    def _add_inertial(elem: ET.Element, tb: int) -> None:
        cx, cy, cz = tree.com[tb]
        ib = tree.I_body[tb]
        ET.SubElement(
            elem, 'inertial',
            pos=f'{cx:.6f} {cy:.6f} {cz:.6f}',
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
            actuator, 'motor',
            name=f'{tree.joint_names[tb]}_motor',
            joint=tree.joint_names[tb],
            gear='1',
            ctrllimited='true',
            ctrlrange=f'{-tlim:.6f} {tlim:.6f}',
        )

    specs = {
        'q_default': np.asarray(tree.q_default, dtype=np.float64),
        'kp': np.asarray([tree.kp[tree.body_of_act[a]] for a in range(12)], dtype=np.float64),
        'kd': np.asarray([tree.kd[tree.body_of_act[a]] for a in range(12)], dtype=np.float64),
        'tau_max': np.asarray([tree.tau_max[tree.body_of_act[a]] for a in range(12)], dtype=np.float64),
        'omega_max': np.asarray([tree.omega_max[tree.body_of_act[a]] for a in range(12)], dtype=np.float64),
    }
    return ET.tostring(root, encoding='unicode'), specs


def _extract_go2_mujoco_obs(
    data: Any,
    torso_id: int,
    q_def_j: np.ndarray,
    cmd: np.ndarray,
    last_action: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    R_wb = data.xmat[torso_id].reshape(3, 3)
    R_bw = R_wb.T
    v_lin_b = R_bw @ data.qvel[0:3]
    w_ang_b = data.qvel[3:6].copy()
    g_b = R_bw @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
    q_j = data.qpos[7:19]
    qd_j = data.qvel[6:18]

    obs = np.empty(48, dtype=np.float32)
    obs[0:3] = v_lin_b * 2.0
    obs[3:6] = w_ang_b * 0.25
    obs[6:9] = g_b
    obs[9] = cmd[0] * 2.0
    obs[10] = cmd[1] * 2.0
    obs[11] = cmd[2] * 0.25
    obs[12:24] = q_j - q_def_j
    obs[24:36] = qd_j * 0.05
    obs[36:48] = last_action
    tilt_deg = float(math.degrees(math.acos(float(np.clip(-g_b[2], -1.0, 1.0)))))
    return obs, v_lin_b, g_b, tilt_deg


# ---------------------------------------------------------------------------
# 1. Library Discovery, Export Size, Alignment & CRC32 Integrity
# ---------------------------------------------------------------------------
def test_go2_checkpoint_export_integrity_and_compression(tmp_path: Path):
    assert find_deploy_rust_lib().exists()
    assert find_deploy_rust_cli().exists()
    assert GO2_CKPT_PATH.exists(), f'Missing trained Go2 policy: {GO2_CKPT_PATH}'

    swb_path = tmp_path / 'go2_fast.swb'
    rep = export_fast_ppo_to_swb(
        GO2_CKPT_PATH,
        swb_path,
        robot_name='unitree_go2',
        action_scale=0.30,
        action_clip=5.0,
    )
    pt_bytes = GO2_CKPT_PATH.stat().st_size
    swb_bytes = swb_path.stat().st_size
    print(
        f'\n[SWB Export] go2_fast_policy.pt={pt_bytes:,} B ({pt_bytes / 1024:.1f} KiB) -> '
        f'go2_fast.swb={swb_bytes:,} B ({swb_bytes / 1024:.1f} KiB) | '
        f'ratio={pt_bytes / swb_bytes:.2f}x smaller | params={rep["num_params"]:,}'
    )

    assert rep['model_type'] == 'mlp_actor'
    assert rep['obs_dim'] == 48
    assert rep['act_dim'] == 12
    assert rep['layer_dims'] == [512, 256, 128, 12]
    assert rep['activation'] == 'elu'
    assert rep['file_bytes'] == swb_bytes
    assert swb_bytes < pt_bytes * 0.25, f'Expected >4x compression, got {pt_bytes / swb_bytes:.2f}x'

    hdr = read_swb_header(swb_path, verify_crc=True)
    assert hdr['crc_ok'] is True
    assert hdr['weights_offset'] % 64 == 0
    for t in hdr['meta']['tensors']:
        assert t['offset'] % 16 == 0

    # Single-byte weight tamper must be rejected by both Python reader and Rust runtime
    tampered = tmp_path / 'tampered.swb'
    raw = bytearray(swb_path.read_bytes())
    raw[hdr['weights_offset'] + 31] ^= 0x40
    tampered.write_bytes(bytes(raw))

    with pytest.raises(ValueError, match='CRC32 mismatch'):
        read_swb_header(tampered, verify_crc=True)
    with pytest.raises(RuntimeError, match='CRC32 mismatch'):
        RustMlpPolicyRuntime(tampered)


# ---------------------------------------------------------------------------
# 2. Exact Numerical Parity vs PyTorch (Go2 ELU, G1 SiLU, Franka Tanh, ReLU)
# ---------------------------------------------------------------------------
def test_real_go2_checkpoint_pytorch_parity_and_cli_verify(tmp_path: Path):
    assert GO2_CKPT_PATH.exists()
    swb_path = tmp_path / 'go2_fast.swb'
    export_fast_ppo_to_swb(GO2_CKPT_PATH, swb_path, robot_name='unitree_go2', action_scale=0.30)

    pt_model = _load_pytorch_go2(GO2_CKPT_PATH)
    rng = np.random.default_rng(2026)
    max_diff = 0.0
    sample_obs = None
    sample_ref = None

    with RustMlpPolicyRuntime(swb_path) as rs_rt:
        assert rs_rt.robot_name == 'unitree_go2'
        assert rs_rt.obs_dim == 48
        assert rs_rt.act_dim == 12
        assert rs_rt.num_layers == 4
        assert rs_rt.activation == 'elu'
        assert rs_rt.normalize_obs is True
        assert rs_rt.output_tanh is False

        with torch.no_grad():
            for k in range(32):
                obs = (rng.standard_normal(48) * 1.5).astype(np.float32)
                py_act = pt_model.act_inference(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
                rs_act = rs_rt.infer(obs)
                diff = float(np.max(np.abs(py_act - rs_act)))
                max_diff = max(max_diff, diff)
                if k == 0:
                    sample_obs = obs
                    sample_ref = py_act

    print(f'\n[Parity Go2 48D->12D ELU [512,256,128]] max_abs_diff = {max_diff:.3e}')
    assert max_diff < 1e-5, f'Go2 parity failed: max_abs_diff={max_diff:.3e}'

    # CLI `serpworm-rt verify --model ...` cross-check
    assert sample_obs is not None and sample_ref is not None
    obs_bin = tmp_path / 'go2_obs.bin'
    act_bin = tmp_path / 'go2_ref_act.bin'
    obs_bin.write_bytes(sample_obs.astype('<f4').tobytes())
    act_bin.write_bytes(sample_ref.astype('<f4').tobytes())
    cli = find_deploy_rust_cli()
    res = subprocess.run(
        [str(cli), 'verify', '--model', str(swb_path), '--obs', str(obs_bin), '--ref-action', str(act_bin), '--tol', '1e-5'],
        capture_output=True,
        text=True,
        check=True,
    )
    assert 'OK | model=mlp_actor' in res.stdout


@pytest.mark.parametrize(
    'robot_name,obs_dim,act_dim,hidden_dims,activation,normalize_obs,output_tanh,seed',
    [
        ('unitree_g1', 81, 23, (512, 256, 128), 'silu', True, False, 101),
        ('franka_panda', 32, 8, (256, 128), 'tanh', True, True, 202),
        ('franka_panda', 32, 8, (128, 64), 'tanh', False, False, 203),
        ('custom_hexapod', 64, 18, (128, 64, 32), 'relu', False, False, 303),
    ],
)
def test_universal_architectures_pytorch_parity(
    tmp_path: Path,
    robot_name: str,
    obs_dim: int,
    act_dim: int,
    hidden_dims: tuple[int, ...],
    activation: str,
    normalize_obs: bool,
    output_tanh: bool,
    seed: int,
):
    torch.manual_seed(seed)
    model = AsymmetricActorCritic(
        obs_dim=obs_dim,
        critic_obs_dim=obs_dim + 8,
        action_dim=act_dim,
        actor_hidden_dims=hidden_dims,
        critic_hidden_dims=(64, 64),
        activation=activation,
        normalize_obs=normalize_obs,
        obs_clip=8.0,
    ).eval()
    if normalize_obs:
        model.obs_norm.update(torch.randn(128, obs_dim) * 1.8 - 0.35)
    if output_tanh:
        model.actor = nn.Sequential(*list(model.actor.children()), nn.Tanh())

    swb_path = tmp_path / f'{robot_name}_{activation}_{int(output_tanh)}.swb'
    rep = export_fast_ppo_to_swb(
        model,
        swb_path,
        robot_name=robot_name,
        action_scale=0.25,
    )
    assert rep['obs_dim'] == obs_dim
    assert rep['act_dim'] == act_dim
    assert rep['activation'] == activation
    assert rep['output_tanh'] == output_tanh
    assert rep['normalize_obs'] == normalize_obs

    rng = np.random.default_rng(seed + 999)
    max_diff = 0.0
    with RustMlpPolicyRuntime(swb_path) as rs_rt:
        assert rs_rt.robot_name == robot_name
        assert rs_rt.obs_dim == obs_dim
        assert rs_rt.act_dim == act_dim
        assert rs_rt.activation == activation
        assert rs_rt.output_tanh == output_tanh

        with torch.no_grad():
            for _ in range(24):
                obs = (rng.standard_normal(obs_dim) * 2.0).astype(np.float32)
                py_act = model.act_inference(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
                rs_act = rs_rt.infer(obs)
                if output_tanh:
                    assert float(np.max(np.abs(rs_act))) <= 1.0 + 1e-6
                max_diff = max(max_diff, float(np.max(np.abs(py_act - rs_act))))

    print(
        f'\n[Parity {robot_name} {obs_dim}D->{act_dim}D {activation} '
        f'norm={normalize_obs} tanh_out={output_tanh}] max_abs_diff = {max_diff:.3e}'
    )
    assert max_diff < 1e-5, f'{robot_name} ({activation}) max_abs_diff={max_diff:.3e}'


# ---------------------------------------------------------------------------
# 3. GenericSafetyGuard N-DoF Fault Triggers & PD Torque Clamp Verification
# ---------------------------------------------------------------------------
def test_generic_safety_guard_fault_triggers(tmp_path: Path):
    torch.manual_seed(77)
    model = AsymmetricActorCritic(
        obs_dim=24, critic_obs_dim=24, action_dim=8,
        actor_hidden_dims=(64, 64), critic_hidden_dims=(64, 64),
        activation='elu', normalize_obs=False,
    ).eval()

    q_def = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.7, 0.04], dtype=np.float64)
    q_min = np.array([-2.8, -1.7, -2.8, -3.0, -2.8, -0.1, -2.8, 0.0], dtype=np.float64)
    q_max = np.array([+2.8, +1.7, +2.8, -0.1, +2.8, +3.7, +2.8, 0.08], dtype=np.float64)
    kp = np.full(8, 40.0)
    kd = np.full(8, 1.0)
    tau_max = np.full(8, 15.0)
    omega_max = np.full(8, 10.0)

    safety_cfg = GenericSafetyConfig(
        q_min=q_min.tolist(),
        q_max=q_max.tolist(),
        kp=kp.tolist(),
        kd=kd.tolist(),
        tau_max=tau_max.tolist(),
        omega_max=omega_max.tolist(),
        min_upright_cos=0.60,
        bus_timeout_s=0.08,
        hard_timeout_s=0.20,
        timeout_mode='hold_last_safe',
        neutral_ramp_rate_rad_s=1.0,
        estop_on_joint_limit=True,
        estop_on_tilt=True,
        clamp_q_target=True,
    )
    swb_path = tmp_path / 'safety_8dof.swb'
    export_fast_ppo_to_swb(
        model, swb_path, robot_name='test_8dof',
        q_default=q_def, action_scale=0.25, action_clip=4.0, safety_cfg=safety_cfg,
    )

    obs = np.linspace(-0.5, 0.5, 24, dtype=np.float32)
    qd_zero = np.zeros(8, dtype=np.float64)

    with RustMlpPolicyRuntime(swb_path) as rt:
        rt.reset(q_init=q_def, timestamp_s=0.0)

        # 1. Nominal tick + exact PD torque check
        r1 = rt.step_guarded(obs, q_def, qd_zero, proj_g_z=-1.0, timestamp_s=0.02, dt_s=0.02)
        assert r1.safety.ok is True
        assert r1.safety.estop_active is False
        assert r1.safety.mode == 'normal'
        expected_q_des = np.clip(q_def + 0.25 * np.clip(r1.raw_action, -4.0, 4.0), q_min, q_max)
        assert np.allclose(r1.q_target, expected_q_des, atol=1e-6)
        expected_tau = np.clip(kp * (r1.q_target - q_def) - kd * qd_zero, -tau_max, tau_max)
        assert np.allclose(r1.tau_cmd, expected_tau, atol=1e-6)

        # 2. Timeout within hard_timeout (explicit now_s) -> HoldLastSafe
        r2 = rt.step_guarded(obs, q_def, qd_zero, proj_g_z=-1.0, timestamp_s=0.02, dt_s=0.02, now_s=0.14)
        assert r2.safety.ok is False
        assert r2.safety.estop_active is False
        assert r2.safety.mode == 'hold_last_safe'
        assert GenericSafetyFault.BUS_TIMEOUT in r2.safety.faults
        assert np.allclose(r2.q_target, r1.q_target, atol=1e-9)

        # 3. Timeout via inter-frame timestamp jump (> hard_timeout) -> SoftNeutralRamp
        r3 = rt.step_guarded(obs, q_def, qd_zero, proj_g_z=-1.0, timestamp_s=0.50, dt_s=0.02)
        assert r3.safety.ok is False
        assert r3.safety.mode == 'soft_neutral_ramp'
        assert GenericSafetyFault.BUS_TIMEOUT in r3.safety.faults

        # 4. Tilt E-stop latches
        r4 = rt.step_guarded(obs, q_def, qd_zero, proj_g_z=-0.35, timestamp_s=0.52, dt_s=0.02)
        assert r4.safety.ok is False
        assert r4.safety.estop_active is True
        assert GenericSafetyFault.TILT in r4.safety.faults
        assert r4.safety.mode == 'soft_neutral_ramp'
        # Remains latched even after upright recovers
        r4b = rt.step_guarded(obs, q_def, qd_zero, proj_g_z=-1.0, timestamp_s=0.54, dt_s=0.02)
        assert r4b.safety.estop_active is True

        # 5. Clear E-stop, then joint-limit E-stop
        rt.clear_estop()
        q_bad = q_def.copy()
        q_bad[7] = 0.15  # > q_max[7] = 0.08
        r5 = rt.step_guarded(obs, q_bad, qd_zero, proj_g_z=-1.0, timestamp_s=0.56, dt_s=0.02)
        assert r5.safety.estop_active is True
        assert GenericSafetyFault.JOINT_LIMIT in r5.safety.faults
        assert r5.safety.max_joint_excess_rad == pytest.approx(0.07, abs=1e-6)

        # 6. Clear E-stop, then non-finite obs trap
        rt.clear_estop()
        obs_nan = obs.copy()
        obs_nan[3] = float('nan')
        r6 = rt.step_guarded(obs_nan, q_def, qd_zero, proj_g_z=-1.0, timestamp_s=0.58, dt_s=0.02)
        assert r6.safety.estop_active is True
        assert GenericSafetyFault.NONFINITE in r6.safety.faults
        assert np.all(np.isfinite(r6.tau_cmd))

        # 7. Clear E-stop, then non-finite sensor trap zeroes torque safely
        rt.clear_estop()
        q_nan = q_def.copy()
        q_nan[0] = float('nan')
        r7 = rt.step_guarded(obs, q_nan, qd_zero, proj_g_z=-1.0, timestamp_s=0.60, dt_s=0.02)
        assert r7.safety.estop_active is True
        assert GenericSafetyFault.NONFINITE in r7.safety.faults
        assert np.all(r7.tau_cmd == 0.0)

        # 8. Manual E-stop trigger & clear
        rt.clear_estop()
        rt.trigger_manual_estop()
        r8 = rt.step_guarded(obs, q_def, qd_zero, proj_g_z=-1.0, timestamp_s=0.62, dt_s=0.02)
        assert r8.safety.estop_active is True
        assert GenericSafetyFault.MANUAL_ESTOP in r8.safety.faults


# ---------------------------------------------------------------------------
# 4. Live Pure-Rust-in-MuJoCo 4.1+ 6.0 s Go2 Sim2Sim Verification (0 Falls!)
# ---------------------------------------------------------------------------
def _run_go2_mujoco_6s(
    xml_str: str,
    specs: dict[str, Any],
    policy_fn: Any,
    *,
    cmd: tuple[float, float, float] = (1.0, 0.0, 0.0),
    duration_s: float = 6.0,
    dt: float = 0.005,
    decimation: int = 4,
) -> dict[str, Any]:
    import mujoco

    step_dt = dt * decimation
    steps = int(round(duration_s / step_dt))
    cmd_arr = np.asarray(cmd, dtype=np.float64)

    mj_model = mujoco.MjModel.from_xml_string(xml_str)
    mj_data = mujoco.MjData(mj_model)
    torso_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, 'torso')
    foot_geom_ids = [
        mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, f'{lbl}_foot_col')
        for lbl in GO2_LEGS
    ]

    q_def = specs['q_default']
    q_def_j = q_def[7:19].copy()
    mj_data.qpos[0:3] = q_def[0:3]
    mj_data.qpos[3:7] = [q_def[6], q_def[3], q_def[4], q_def[5]]
    mj_data.qpos[7:19] = q_def_j
    mj_data.qvel[:] = 0.0
    mujoco.mj_forward(mj_model, mj_data)

    kp, kd, tmax, wmax = specs['kp'], specs['kd'], specs['tau_max'], specs['omega_max']
    last_action = np.zeros(12, dtype=np.float32)

    vx_hist = np.zeros(steps, dtype=np.float64)
    h_hist = np.zeros(steps, dtype=np.float64)
    tilt_hist = np.zeros(steps, dtype=np.float64)
    fc_hist = np.zeros((steps, 4), dtype=np.float64)
    pos_hist = np.zeros((steps, 3), dtype=np.float64)
    act_hist = np.zeros((steps, 12), dtype=np.float64)
    f6_buf = np.zeros(6, dtype=np.float64)
    fell = False

    for t in range(steps):
        obs_np, _, g_b, _ = _extract_go2_mujoco_obs(mj_data, torso_id, q_def_j, cmd_arr, last_action)
        q_j = mj_data.qpos[7:19].copy()
        qd_j = mj_data.qvel[6:18].copy()

        act_cl, q_tgt = policy_fn(obs_np, q_j, qd_j, float(g_b[2]), t * step_dt)
        last_action = act_cl.astype(np.float32)
        act_hist[t] = act_cl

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

        _, v_lin_b, _, tilt_deg = _extract_go2_mujoco_obs(mj_data, torso_id, q_def_j, cmd_arr, last_action)
        foot_f = np.zeros(4, dtype=np.float64)
        for ci in range(mj_data.ncon):
            c = mj_data.contact[ci]
            for fi, gid in enumerate(foot_geom_ids):
                if c.geom1 == gid or c.geom2 == gid:
                    mujoco.mj_contactForce(mj_model, mj_data, ci, f6_buf)
                    foot_f[fi] += float(np.linalg.norm(f6_buf[:3]))
        in_c = foot_f > 1.0

        vx_hist[t] = float(v_lin_b[0])
        h_hist[t] = float(mj_data.qpos[2])
        tilt_hist[t] = tilt_deg
        fc_hist[t] = in_c.astype(np.float64)
        pos_hist[t] = mj_data.qpos[0:3].copy()

        if mj_data.qpos[2] < 0.14 or tilt_deg > 60.0 or not np.all(np.isfinite(mj_data.qpos)):
            fell = True

    ss_start = int(round(0.6 / step_dt))
    fc_ss = fc_hist[ss_start:]
    diag_sync = float(0.5 * (np.mean(fc_ss[:, 0] == fc_ss[:, 3]) + np.mean(fc_ss[:, 1] == fc_ss[:, 2])))

    return {
        'falls': int(fell),
        'mean_vx': float(np.mean(vx_hist[ss_start:])),
        'vx_mae': float(np.mean(np.abs(vx_hist[ss_start:] - cmd[0]))),
        'mean_height': float(np.mean(h_hist[ss_start:])),
        'mean_tilt_deg': float(np.mean(tilt_hist[ss_start:])),
        'max_tilt_deg': float(np.max(tilt_hist[ss_start:])),
        'diag_trot_sync': diag_sync,
        'dist_x': float(pos_hist[-1, 0] - pos_hist[0, 0]),
        'vx_hist': vx_hist,
        'pos_hist': pos_hist,
        'act_hist': act_hist,
    }


def test_live_pure_rust_in_mujoco_go2_6s_sim2sim(tmp_path: Path):
    mujoco = pytest.importorskip('mujoco')
    mj_ver = str(mujoco.__version__)
    assert int(mj_ver.split('.')[0]) >= 4, f'Expected MuJoCo 4.x, got {mj_ver}'
    assert GO2_CKPT_PATH.exists(), f'Missing trained Go2 policy: {GO2_CKPT_PATH}'

    swb_path = tmp_path / 'go2_sim2sim.swb'
    export_fast_ppo_to_swb(
        GO2_CKPT_PATH,
        swb_path,
        robot_name='unitree_go2',
        action_scale=0.30,
        action_clip=5.0,
        safety_cfg={'clamp_q_target': False},
    )

    xml_str, specs = _build_go2_mujoco_physics_xml(dt=0.005)
    q_def_j = specs['q_default'][7:19].copy()
    kp, kd, tmax, wmax = specs['kp'], specs['kd'], specs['tau_max'], specs['omega_max']

    # 1. Pure-Rust control loop (ZERO PyTorch calls inside the loop!)
    rust_safety_ok_steps = 0
    rust_lat_us: list[float] = []
    max_pd_tau_diff = 0.0
    with RustMlpPolicyRuntime(swb_path) as rs_rt:
        rs_rt.reset(q_init=q_def_j, timestamp_s=0.0)

        def _rust_policy_fn(
            obs_np: np.ndarray,
            q_j: np.ndarray,
            qd_j: np.ndarray,
            proj_g_z: float,
            ts: float,
        ) -> tuple[np.ndarray, np.ndarray]:
            nonlocal rust_safety_ok_steps, max_pd_tau_diff
            step = rs_rt.step_guarded(obs_np, q_j, qd_j, proj_g_z=proj_g_z, timestamp_s=ts, dt_s=0.02)
            assert step.safety.ok, f'Unexpected safety fault at t={ts:.2f}s: {step.safety}'
            assert not step.safety.estop_active
            # Verify Rust speed-derated PD torque matches exact Go2 motor model
            tau_ref = kp * (step.q_target - q_j) - kd * qd_j
            tcap = np.where(tau_ref * qd_j > 0.0, tmax * np.clip(1.0 - np.abs(qd_j) / wmax, 0.0, 1.0), tmax)
            tau_ref = np.clip(tau_ref, -tcap, tcap)
            max_pd_tau_diff = max(max_pd_tau_diff, float(np.max(np.abs(step.tau_cmd - tau_ref))))
            rust_safety_ok_steps += 1
            rust_lat_us.append(step.latency_us)
            return step.clamped_action, step.q_target

        rs_res = _run_go2_mujoco_6s(xml_str, specs, _rust_policy_fn, cmd=(1.0, 0.0, 0.0), duration_s=6.0)

    # 2. Reference PyTorch MuJoCo Sim2Sim rollout + 300-step open-loop state parity
    pt_model = _load_pytorch_go2(GO2_CKPT_PATH)
    py_obs_trace: list[np.ndarray] = []

    @torch.no_grad()
    def _pytorch_policy_fn(
        obs_np: np.ndarray,
        _q_j: np.ndarray,
        _qd_j: np.ndarray,
        _proj_g_z: float,
        _ts: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        py_obs_trace.append(obs_np.copy())
        obs_t = torch.from_numpy(obs_np).unsqueeze(0)
        act_raw = pt_model.act_inference(obs_t)[0].numpy()
        act_cl = np.clip(act_raw, -5.0, 5.0).astype(np.float32)
        q_tgt = q_def_j + 0.30 * act_cl.astype(np.float64)
        return act_cl.astype(np.float64), q_tgt

    py_res = _run_go2_mujoco_6s(xml_str, specs, _pytorch_policy_fn, cmd=(1.0, 0.0, 0.0), duration_s=6.0)

    # Measure exact open-loop action parity across ALL 300 real MuJoCo rollout states
    max_open_loop_diff = 0.0
    with RustMlpPolicyRuntime(swb_path) as rs_rt, torch.no_grad():
        for obs_np in py_obs_trace:
            pa = pt_model.act_inference(torch.from_numpy(obs_np).unsqueeze(0))[0].numpy()
            ra = rs_rt.infer(obs_np)
            max_open_loop_diff = max(max_open_loop_diff, float(np.max(np.abs(pa - ra))))

    vx_metric_diff = abs(rs_res['mean_vx'] - py_res['mean_vx'])
    h_metric_diff = abs(rs_res['mean_height'] - py_res['mean_height'])
    sync_metric_diff = abs(rs_res['diag_trot_sync'] - py_res['diag_trot_sync'])
    dist_metric_diff = abs(rs_res['dist_x'] - py_res['dist_x'])
    act0_diff = float(np.max(np.abs(rs_res['act_hist'][0] - py_res['act_hist'][0])))
    pos_2s_max_diff = float(np.max(np.abs(rs_res['pos_hist'][:100] - py_res['pos_hist'][:100])))
    act_1s_max_diff = float(np.max(np.abs(rs_res['act_hist'][:50] - py_res['act_hist'][:50])))
    act_2s_max_diff = float(np.max(np.abs(rs_res['act_hist'][:100] - py_res['act_hist'][:100])))
    traj_pos_max_diff = float(np.max(np.abs(rs_res['pos_hist'] - py_res['pos_hist'])))

    print(
        f'\n[Live Pure-Rust-in-MuJoCo {mj_ver} Go2 6.0s Sim2Sim | cmd=(1.0, 0.0, 0.0)]\n'
        f'  Rust   : falls={rs_res["falls"]}  mean_vx={rs_res["mean_vx"]:.5f} m/s  '
        f'height={rs_res["mean_height"]:.5f} m  diag_trot_sync={rs_res["diag_trot_sync"] * 100:.2f}%  '
        f'dist_x={rs_res["dist_x"]:.4f} m  safe_steps={rust_safety_ok_steps}/300  '
        f'step_p50={np.median(rust_lat_us):.2f} us\n'
        f'  PyTorch: falls={py_res["falls"]}  mean_vx={py_res["mean_vx"]:.5f} m/s  '
        f'height={py_res["mean_height"]:.5f} m  diag_trot_sync={py_res["diag_trot_sync"] * 100:.2f}%  '
        f'dist_x={py_res["dist_x"]:.4f} m\n'
        f'  Diffs  : open_loop_300={max_open_loop_diff:.3e}  pd_tau={max_pd_tau_diff:.3e}  '
        f'1s_act={act_1s_max_diff:.3e}  2s_pos={pos_2s_max_diff:.3e}  2s_act={act_2s_max_diff:.3e}  '
        f'6s_|d_vx|={vx_metric_diff:.3e}  6s_|d_h|={h_metric_diff:.3e}  '
        f'6s_|d_sync|={sync_metric_diff:.3e}  6s_|d_dist|={dist_metric_diff:.3e}  '
        f'6s_max_pos={traj_pos_max_diff:.3e}'
    )

    assert rust_safety_ok_steps == 300
    assert rs_res['falls'] == 0
    assert py_res['falls'] == 0
    assert abs(rs_res['mean_vx'] - 1.0) < 0.15, f'Expected vx ~= 1.0 m/s, got {rs_res["mean_vx"]:.4f}'
    assert rs_res['diag_trot_sync'] > 0.90, f'Expected diag_trot_sync > 90%, got {rs_res["diag_trot_sync"] * 100:.2f}%'
    assert max_open_loop_diff < 1e-5, f'300-step open-loop parity failed: {max_open_loop_diff:.3e}'
    assert max_pd_tau_diff < 1e-6, f'Rust PD torque parity failed: {max_pd_tau_diff:.3e}'
    assert act0_diff < 1e-5, f'Initial action diff={act0_diff:.3e}'
    assert act_1s_max_diff < 1e-5, f'1.0s closed-loop act diff={act_1s_max_diff:.3e} >= 1e-5'
    assert pos_2s_max_diff < 1e-4, f'2.0s closed-loop pos diff={pos_2s_max_diff:.3e} >= 1e-4'
    assert act_2s_max_diff < 5e-4, f'2.0s closed-loop act diff={act_2s_max_diff:.3e} >= 5e-4'
    assert h_metric_diff < 1e-4, f'6.0s mean_height diff={h_metric_diff:.3e} >= 1e-4'
    assert sync_metric_diff < 1e-4, f'6.0s diag_trot_sync diff={sync_metric_diff:.3e} >= 1e-4'
    # Over 1200 contact-impact substeps (6.0 s), a single 1e-7 FP32 ULP perturbs PyTorch itself by ~1.7e-3 m/s.
    assert vx_metric_diff < 2e-3, f'6.0s mean_vx diff={vx_metric_diff:.3e} >= 2e-3'


def test_zero_pytorch_import_for_rust_runtime(tmp_path: Path):
    """Prove `deploy_rust.py` + `RustMlpPolicyRuntime` executes `.swb` with zero PyTorch imported."""
    assert GO2_CKPT_PATH.exists()
    swb_path = tmp_path / 'go2_zero_torch.swb'
    export_fast_ppo_to_swb(GO2_CKPT_PATH, swb_path, robot_name='unitree_go2', action_scale=0.30)

    import sys

    mod_path = REPO_ROOT / 'src' / 'flexgraph' / 'deploy_rust.py'
    code = (
        'import importlib.util, sys, numpy as np\n'
        f'spec = importlib.util.spec_from_file_location("deploy_rust_standalone", r"{mod_path}")\n'
        'mod = importlib.util.module_from_spec(spec)\n'
        'sys.modules["deploy_rust_standalone"] = mod\n'
        'spec.loader.exec_module(mod)\n'
        f'with mod.RustMlpPolicyRuntime(r"{swb_path}") as rt:\n'
        '    obs = np.zeros(rt.obs_dim, dtype=np.float32)\n'
        '    act = rt.infer(obs)\n'
        '    step = rt.step_guarded(obs, rt.q_default, np.zeros(rt.act_dim), -1.0, 0.02)\n'
        '    assert act.shape == (12,) and np.all(np.isfinite(act))\n'
        '    assert step.safety.ok and np.all(np.isfinite(step.tau_cmd))\n'
        'assert "torch" not in sys.modules, "PyTorch was unexpectedly imported!"\n'
        'print("ZERO_TORCH_OK")\n'
    )
    res = subprocess.run(
        [sys.executable, '-c', code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert 'ZERO_TORCH_OK' in res.stdout


# ---------------------------------------------------------------------------
# 5. Single-Thread Microsecond Latency Benchmark (`serpworm-rt bench --model`)
# ---------------------------------------------------------------------------
def test_go2_swb_single_thread_latency_benchmark(tmp_path: Path):
    assert GO2_CKPT_PATH.exists()
    swb_path = tmp_path / 'go2_bench.swb'
    export_fast_ppo_to_swb(GO2_CKPT_PATH, swb_path, robot_name='unitree_go2', action_scale=0.30)

    stats = benchmark_rust_swb(swb_path, iters=5000, warmup=500, use_cli=True)
    assert stats['model_type'] == 'mlp_actor'
    assert stats['robot_name'] == 'unitree_go2'
    assert stats['obs_dim'] == 48
    assert stats['act_dim'] == 12

    print(
        f'\n[serpworm-rt bench --model go2.swb] simd={stats["simd"]} params={stats["params"]} '
        f'file={stats["file_bytes"]} B | '
        f'min={stats["min_us"]:.2f}us mean={stats["mean_us"]:.2f}us '
        f'p50={stats["p50_us"]:.2f}us p95={stats["p95_us"]:.2f}us '
        f'p99={stats["p99_us"]:.2f}us ({stats["p50_hz"]:.0f} Hz @ p50)'
    )
    # Shared-host safe bounds catching perf regressions while confirming < 30 us single-thread target
    assert stats['min_us'] < 30.0, f'Go2 MLP min latency {stats["min_us"]:.2f} us >= 30 us'
    assert stats['p50_us'] < 60.0, f'Go2 MLP p50 latency {stats["p50_us"]:.2f} us >= 60 us'

    # Also test in-process ctypes benchmark path
    ctype_stats = benchmark_rust_swb(swb_path, iters=1000, warmup=100, use_cli=False)
    assert ctype_stats['min_us'] < 30.0
