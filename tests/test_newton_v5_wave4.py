"""End-to-end Wave 4 verification tests for FlexGraph-Newton v5 C-ABI & Python bridges."""
from __future__ import annotations

import copy
import csv
import math
from pathlib import Path
from typing import Any

import flexgraph
from flexgraph.newton_bridge import (
    calibrate_strip_modulus_from_utm_csv,
    fit_sysid_from_experimental_log,
)
from flexgraph.newton_rust import (
    get_newton_v5_report,
    is_newton_v5_available,
    newton_gpu_v4_bench_rust,
    newton_kamino_step_rust,
    newton_sysid_series_fit_rust,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _v3(x: float, y: float, z: float) -> list[float]:
    return [float(x), float(y), float(z)]


def _q_id() -> list[float]:
    return [0.0, 0.0, 0.0, 1.0]


def _se3(pos: list[float], rot: list[float] | None = None) -> dict[str, Any]:
    return {'pos': list(pos), 'rot': _q_id() if rot is None else list(rot)}


def _box_inertia(mass: float, half_extents: list[float]) -> list[float]:
    hx, hy, hz = half_extents
    return [
        mass * (hy * hy + hz * hz) / 3.0,
        mass * (hx * hx + hz * hz) / 3.0,
        mass * (hx * hx + hy * hy) / 3.0,
    ]


def _pipeline_material(
    mu_fwd: float = 0.6,
    mu_lat: float = 0.6,
    mu_torsion: float = 0.01,
    restitution: float = 0.0,
) -> dict[str, Any]:
    return {
        'mu_fwd': float(mu_fwd),
        'mu_lat': float(mu_lat),
        'mu_torsion': float(mu_torsion),
        'restitution': float(restitution),
        'solref': [0.02, 1.0],
        'solimp': [0.9, 0.95, 0.001, 0.5, 2.0],
    }


def _pipeline_collider(
    body_id: int,
    shape: dict[str, Any],
    *,
    material_id: int = 0,
    is_static: bool = False,
    margin: float = 0.0,
    friction_axis_local: list[float] | None = None,
) -> dict[str, Any]:
    return {
        'body_id': int(body_id),
        'world_id': 0,
        'shape': shape,
        'local_pose': _se3(_v3(0.0, 0.0, 0.0)),
        'filter': {'contype': 1, 'conaffinity': 1, 'group': 0},
        'material_id': int(material_id),
        'is_static': bool(is_static),
        'margin': float(margin),
        'friction_axis_local': (
            None if friction_axis_local is None else [float(v) for v in friction_axis_local]
        ),
    }


def _body_spec(
    name: str,
    mass: float,
    i_body: list[float],
    initial_pose: dict[str, Any] | None = None,
    *,
    initial_vel: list[float] | None = None,
    is_static: bool = False,
) -> dict[str, Any]:
    return {
        'world_id': 0,
        'name': name,
        'mass': float(mass),
        'i_body': [float(v) for v in i_body],
        'initial_pose': _se3(_v3(0.0, 0.0, 0.0)) if initial_pose is None else initial_pose,
        'initial_vel': [0.0] * 6 if initial_vel is None else [float(v) for v in initial_vel],
        'is_static': bool(is_static),
        'linear_damping': 0.0,
        'angular_damping': 0.0,
    }


def _joint_spec(
    name: str,
    kind: str,
    body_a: int,
    body_b: int,
    *,
    local_anchor_a: list[float],
    local_anchor_b: list[float],
    local_axis_a: list[float],
    local_axis_b: list[float],
    motor_kp: float = 0.0,
    motor_kd: float = 0.0,
    motor_max_force: float = 0.0,
) -> dict[str, Any]:
    return {
        'world_id': 0,
        'name': name,
        'kind': kind,
        'body_a': int(body_a),
        'body_b': int(body_b),
        'local_anchor_a': list(local_anchor_a),
        'local_anchor_b': list(local_anchor_b),
        'local_axis_a': list(local_axis_a),
        'local_axis_b': list(local_axis_b),
        'local_rot_a': _q_id(),
        'local_rot_b': _q_id(),
        'target_distance': 0.0,
        'limit_lower': None,
        'limit_upper': None,
        'motor_kp': float(motor_kp),
        'motor_kd': float(motor_kd),
        'motor_max_force': float(motor_max_force),
        'erp': 0.2,
        'cfm': 0.0,
    }


def _build_rigid_model_and_state(
    gravity: list[float],
    *,
    materials: list[dict[str, Any]],
    bodies: list[dict[str, Any]],
    joints: list[dict[str, Any]] | None = None,
    colliders: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    p_bodies = copy.deepcopy(bodies)
    p_joints = [] if joints is None else copy.deepcopy(joints)
    p_colliders = [] if colliders is None else copy.deepcopy(colliders)

    model: dict[str, Any] = {
        'world_gravity': [list(gravity)],
        'world_body_ranges': [[0, len(p_bodies)]],
        'world_joint_ranges': [[0, len(p_joints)]],
        'world_collider_ranges': [[0, len(p_colliders)]],
        'world_cable_ranges': [[0, 0]],
        'world_mpm_ranges': [[0, 0]],
        'materials': copy.deepcopy(materials),
        'colliders': p_colliders,
        'sdf_terrains': [],
        'exclude_pairs': [],
        'pair_overrides': [],
        'bodies': p_bodies,
        'joints': p_joints,
        'cables': [],
        'mpm_clouds': [],
        'cable_vertex_offsets': [0],
        'cable_edge_offsets': [0],
        'total_cable_vertices': 0,
        'total_cable_edges': 0,
        'mpm_particle_offsets': [0],
        'total_mpm_particles': 0,
        'particle_init_pos': [],
        'particle_mass': [],
        'particle_vol': [],
        'particle_cloud_id': [],
        'particle_world_id': [],
        'cable_init_pos': [],
        'cable_vertex_mass': [],
        'cable_vertex_radius': [],
        'cable_vertex_pinned': [],
        'cable_edge_rest_len': [],
        'cable_edge_pairs': [],
        'cable_rest_curvature': [],
    }
    state: dict[str, Any] = {
        'body_pose': [copy.deepcopy(b['initial_pose']) for b in p_bodies],
        'body_vel': [list(b['initial_vel']) for b in p_bodies],
        'body_ext_wrench': [[0.0] * 6 for _ in p_bodies],
        'particle_pos': [],
        'particle_vel': [],
        'particle_f': [],
        'particle_c': [],
        'particle_jp': [],
        'particle_vc': [],
        'cable_pos': [],
        'cable_vel': [],
        'cable_edge_quat': [],
        'cable_edge_omega': [],
        'time': 0.0,
        'step_count': 0,
    }
    return model, state


def _kamino_tight_cfg() -> dict[str, Any]:
    return {
        'substeps': 2,
        'max_iters': 200,
        'rho': 1e-2,
        'alpha_overrelax': 1.6,
        'tol_primal': 1e-10,
        'tol_dual': 1e-10,
        'erp': 0.2,
        'cfm': 1e-8,
        'adaptive_rho': True,
        'use_gyroscopic': True,
    }


def _slider_and_hinge_model(mu_val: float, kp_val: float) -> tuple[dict[str, Any], dict[str, Any]]:
    half_extents = [0.15, 0.15, 0.10]
    return _build_rigid_model_and_state(
        _v3(0.0, 0.0, -9.81),
        materials=[_pipeline_material(mu_fwd=mu_val, mu_lat=mu_val, restitution=0.0)],
        bodies=[
            _body_spec('ground', 0.0, [0.0, 0.0, 0.0], is_static=True),
            _body_spec(
                'slider',
                1.0,
                _box_inertia(1.0, half_extents),
                _se3(_v3(0.0, 0.0, half_extents[2] - 0.0005)),
                # Slide along +Y so default t1 = EX x EZ = -EY engages mu_fwd directly.
                initial_vel=[0.0, 1.5, 0.0, 0.0, 0.0, 0.0],
            ),
            _body_spec('arm', 1.0, [0.05, 0.05, 0.05], _se3(_v3(0.25, 0.0, 1.0))),
        ],
        joints=[
            _joint_spec(
                'motor_hinge',
                'Revolute',
                0,
                2,
                local_anchor_a=_v3(0.0, 0.0, 1.0),
                local_anchor_b=_v3(-0.25, 0.0, 0.0),
                local_axis_a=_v3(0.0, 1.0, 0.0),
                local_axis_b=_v3(0.0, 1.0, 0.0),
                motor_kp=kp_val,
                motor_kd=2.0,
                motor_max_force=80.0,
            )
        ],
        colliders=[
            _pipeline_collider(
                0, {'Plane': {'normal': _v3(0.0, 0.0, 1.0), 'offset': 0.0}}, is_static=True, margin=0.005
            ),
            _pipeline_collider(1, {'Box': {'half_extents': half_extents}}, margin=0.005),
        ],
    )


def _flat_slider_model(
    mu_val: float,
    *,
    init_xy: tuple[float, float] = (0.0, 0.0),
    init_vel_xy: tuple[float, float] = (0.0, 1.5),
) -> tuple[dict[str, Any], dict[str, Any]]:
    half_extents = [0.15, 0.15, 0.10]
    return _build_rigid_model_and_state(
        _v3(0.0, 0.0, -9.81),
        materials=[_pipeline_material(mu_fwd=mu_val, mu_lat=mu_val, restitution=0.0)],
        bodies=[
            _body_spec('ground', 0.0, [0.0, 0.0, 0.0], is_static=True),
            _body_spec(
                'slider',
                1.0,
                _box_inertia(1.0, half_extents),
                _se3(_v3(init_xy[0], init_xy[1], half_extents[2] - 0.0005)),
                initial_vel=[init_vel_xy[0], init_vel_xy[1], 0.0, 0.0, 0.0, 0.0],
            ),
        ],
        colliders=[
            _pipeline_collider(
                0, {'Plane': {'normal': _v3(0.0, 0.0, 1.0), 'offset': 0.0}}, is_static=True, margin=0.005
            ),
            _pipeline_collider(1, {'Box': {'half_extents': half_extents}}, margin=0.005),
        ],
    )


# ---------------------------------------------------------------------------
# 1. All 31 C-ABI symbols & lazy package exports
# ---------------------------------------------------------------------------

def test_newton_v5_report_all_31_symbols() -> None:
    report = get_newton_v5_report()
    assert report['available'] is True, f'Newton v5 Wave 4 symbols missing: {report}'
    assert report['symbol_count'] >= 31
    assert report['symbols']['fg_newton_sysid_series_fit_json'] is True
    assert report['symbols']['fg_newton_gpu_v4_bench_json'] is True
    assert is_newton_v5_available() is True

    assert flexgraph.newton_sysid_series_fit_rust is newton_sysid_series_fit_rust
    assert flexgraph.newton_gpu_v4_bench_rust is newton_gpu_v4_bench_rust
    assert (
        flexgraph.calibrate_strip_modulus_from_utm_csv
        is calibrate_strip_modulus_from_utm_csv
    )


# ---------------------------------------------------------------------------
# 2. Wave 4 GPU sparse-MPM + shared-VRAM closed loop via C-ABI
# ---------------------------------------------------------------------------

def test_gpu_v4_sparse_mpm_and_shared_vram_closed_loop_via_ffi() -> None:
    report = newton_gpu_v4_bench_rust(
        n_particles=512,
        n_cables=16,
        iters=15,
        fp64=True,
    )
    assert report['all_ok'] is True, f'GPU v4 benchmark failed: {report}'
    assert report['fp64'] is True
    assert report['n_particles'] == 512
    assert report['n_cables'] == 16
    assert report['iters'] == 15
    assert report['sparse_mpm_ok'] is True
    assert report['sparse_lin_err'] < 1e-11
    assert report['sparse_ang_err'] < 1e-11
    assert report['sparse_active_nodes'] > 0
    assert report['sparse_overflow'] == 0
    assert report['vram_loop_ok'] is True
    assert report['host_bytes_per_step'] == 0
    assert report['cable_tension_n'] > 0.0
    assert report['mpm_dv_norm'] > 0.0
    assert report['loop_graph_parity'] < 1e-12
    assert report['loop_steps_per_sec'] > 0.0


# ---------------------------------------------------------------------------
# 3. Joint multi-timestamp series SysID recovery via C-ABI
# ---------------------------------------------------------------------------

def test_multi_timestamp_series_sysid_via_ffi() -> None:
    mu_true, mu_init = 0.35, 0.15
    kp_true, kp_init = 30.0, 12.0
    dt = 0.01
    checkpoint_steps = (5, 10, 15, 20)
    kamino_cfg = _kamino_tight_cfg()

    true_model, init_state = _slider_and_hinge_model(mu_true, kp_true)
    ctrl: dict[str, Any] = {
        'joint_target_pos': [0.8],
        'joint_target_vel': [0.0],
        'joint_torque_ff': [0.0],
        'body_wrench_ext': [[0.0] * 6 for _ in range(3)],
    }

    state = copy.deepcopy(init_state)
    checkpoints: list[list[Any]] = []
    for step in range(1, max(checkpoint_steps) + 1):
        resp = newton_kamino_step_rust(
            {
                'model': true_model,
                'state': state,
                'control': ctrl,
                'config': kamino_cfg,
                'cell_size': 0.5,
                'dt': dt,
                'steps': 1,
            }
        )
        state = resp['state']
        if step in checkpoint_steps:
            checkpoints.append([
                step,
                {
                    'body_pos_targets': [
                        [1, list(state['body_pose'][1]['pos'])],
                        [2, list(state['body_pose'][2]['pos'])],
                    ],
                    'body_vel_targets': [
                        [1, list(state['body_vel'][1][:3])],
                        [2, list(state['body_vel'][2][:3])],
                    ],
                    'cable_pos_targets': [],
                    'mpm_com_target': None,
                    'w_body_pos': 100.0,
                    'w_body_vel': 10.0,
                    'w_cable_pos': 0.0,
                    'w_mpm_com': 0.0,
                },
            ])

    init_model, _ = _slider_and_hinge_model(mu_init, kp_init)
    res = newton_sysid_series_fit_rust(
        {
            'model': init_model,
            'state': init_state,
            'controls': [ctrl],
            'solver_spec': {'cell_size': 0.5, 'kamino': kamino_cfg},
            'params': [
                {'MaterialMuFwd': {'material_id': 0}},
                {'JointMotorKp': {'joint_id': 0}},
            ],
            'checkpoints': checkpoints,
            'dt': dt,
            'config': {
                'lr': 0.15,
                'max_iters': 50,
                'fd_eps': 1e-4,
                'param_bounds': [[0.01, 2.0], [1.0, 200.0]],
                'use_log_space': True,
                'tol_loss': 1e-12,
            },
        }
    )

    mu_rec = float(res['recovered_params'][0])
    kp_rec = float(res['recovered_params'][1])
    mu_err = abs(mu_rec - mu_true) / mu_true
    kp_err = abs(kp_rec - kp_true) / kp_true
    loss_drop = float(res['initial_loss']) - float(res['final_loss'])
    assert len(res['loss_history']) == int(res['iters_run']) + 1
    assert loss_drop > 0.99 * float(res['initial_loss'])
    assert mu_err < 0.02, f'recovered mu_fwd={mu_rec:.6f} vs true={mu_true:.6f}, rel={mu_err:.3%}'
    assert kp_err < 0.02, f'recovered motor_kp={kp_rec:.6f} vs true={kp_true:.6f}, rel={kp_err:.3%}'


# ---------------------------------------------------------------------------
# 4. Real workspace telemetry CSV + synthetic mission-format CSV recovery
# ---------------------------------------------------------------------------

def test_fit_sysid_from_real_workspace_telemetry_csv(tmp_path: Path) -> None:
    real_csv = (
        _REPO_ROOT
        / 'runs'
        / 'thesis_assets'
        / 'integrated_mission'
        / 'data_csv'
        / 'integrated_mission_telemetry.csv'
    )
    assert real_csv.is_file(), f'Missing real telemetry CSV: {real_csv}'

    with real_csv.open('r', encoding='utf-8-sig', newline='') as fh:
        first_row = next(csv.DictReader(fh))
    init_x = float(first_row['body_x_m'])
    init_y = float(first_row['body_y_m'])

    real_model, real_state = _flat_slider_model(
        0.68, init_xy=(init_x, init_y), init_vel_xy=(0.0, 0.05)
    )
    real_kamino_cfg = {
        'substeps': 1,
        'max_iters': 60,
        'rho': 1e-2,
        'alpha_overrelax': 1.6,
        'tol_primal': 1e-6,
        'tol_dual': 1e-6,
        'erp': 0.2,
        'cfm': 1e-8,
        'adaptive_rho': True,
        'use_gyroscopic': True,
    }
    real_res = fit_sysid_from_experimental_log(
        real_csv,
        real_model,
        real_state,
        controls=[],
        solver_spec={'cell_size': 0.5, 'kamino': real_kamino_cfg},
        dt=0.10,
        param_specs=[{'MaterialMuFwd': {'material_id': 0}}],
        body_id=1,
        use_series=True,
        max_checkpoints=6,
        w_body_pos=1.0,
        sysid_cfg={
            'lr': 0.1,
            'max_iters': 4,
            'fd_eps': 1e-3,
            'param_bounds': [[0.05, 2.0]],
            'use_log_space': True,
            'tol_loss': 1e-12,
        },
    )
    assert real_res['log_points_loaded'] == 1150
    assert real_res['checkpoints_used'] >= 2
    assert real_res['steps_fitted'] == 1149
    assert real_res['loss_drop'] >= 0.0
    assert math.isfinite(float(real_res['recovered_params'][0]))
    assert float(real_res['recovered_params'][0]) > 0.0

    # Synthetic mission-format CSV (t_s, body_x_m, body_y_m only: no body_id, no z).
    mu_true, mu_init = 0.30, 0.10
    dt = 0.004
    steps = 12
    kamino_cfg = _kamino_tight_cfg()
    true_model, init_state = _flat_slider_model(mu_true)
    syn_csv = tmp_path / 'mission_format_slider.csv'
    state = copy.deepcopy(init_state)
    with syn_csv.open('w', encoding='utf-8', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(['t_s', 'body_x_m', 'body_y_m'])
        writer.writerow([f'{0.0:.6f}', f"{state['body_pose'][1]['pos'][0]:.12e}", f"{state['body_pose'][1]['pos'][1]:.12e}"])
        for s in range(1, steps + 1):
            resp = newton_kamino_step_rust(
                {
                    'model': true_model,
                    'state': state,
                    'control': None,
                    'config': kamino_cfg,
                    'cell_size': 0.5,
                    'dt': dt,
                    'steps': 1,
                }
            )
            state = resp['state']
            px, py, _ = state['body_pose'][1]['pos']
            writer.writerow([f'{s * dt:.6f}', f'{px:.12e}', f'{py:.12e}'])

    init_model, _ = _flat_slider_model(mu_init)
    syn_res = fit_sysid_from_experimental_log(
        syn_csv,
        init_model,
        init_state,
        controls=[],
        solver_spec={'cell_size': 0.5, 'kamino': kamino_cfg},
        dt=dt,
        param_specs=[{'MaterialMuFwd': {'material_id': 0}}],
        body_id=1,
        use_series=True,
        max_checkpoints=6,
        w_body_pos=1.0e4,
        sysid_cfg={
            'lr': 0.35,
            'max_iters': 60,
            'fd_eps': 1e-4,
            'param_bounds': [[0.02, 1.0]],
            'use_log_space': True,
            'tol_loss': 1e-12,
        },
    )
    mu_rec = float(syn_res['recovered_params'][0])
    rel_err = abs(mu_rec - mu_true) / mu_true
    assert syn_res['log_points_loaded'] == steps + 1
    assert syn_res['checkpoints_used'] == 6
    assert syn_res['steps_fitted'] == steps
    # Mission-format CSVs omit `z` (filled from initial z=0.0995 while Baumgarte lifts
    # the slider to z=0.1000), leaving a tiny irreducible Z-floor (~0.00548) even at exact mu_true.
    assert syn_res['loss_drop'] > 0.90 * float(syn_res['initial_loss'])
    assert rel_err < 0.02, f'recovered mu_fwd={mu_rec:.6f} vs true={mu_true:.6f}, rel={rel_err:.3%}'


# ---------------------------------------------------------------------------
# 5. Real capstan UTM force-compression CSV -> strip modulus calibration
# ---------------------------------------------------------------------------

def test_calibrate_strip_modulus_from_real_capstan_csv() -> None:
    capstan_csv = _REPO_ROOT / 'runs' / 'capstan_1seg_formal' / 'capstan_1seg_formal_timeseries.csv'
    assert capstan_csv.is_file(), f'Missing real capstan CSV: {capstan_csv}'

    res = calibrate_strip_modulus_from_utm_csv(capstan_csv)
    assert res['csv_path'] == str(capstan_csv)
    assert res['samples_used'] >= 4
    assert math.isfinite(float(res['recovered_youngs_pa']))
    assert float(res['recovered_youngs_pa']) > 0.0
    assert math.isfinite(float(res['effective_stiffness_n_m']))
    assert float(res['effective_stiffness_n_m']) > 0.0
    assert float(res['loss_drop']) > 0.0
    assert float(res['final_loss']) < float(res['initial_loss'])
    assert math.isfinite(float(res['r2_fit']))
