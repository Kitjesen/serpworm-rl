"""End-to-end Wave 3 verification tests for FlexGraph-Newton v5 C-ABI & Python bridges."""
from __future__ import annotations

import copy
import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from flexgraph.newton_bridge import (
    NewtonGlRenderBridge,
    NewtonV2RLEnv,
    fit_sysid_from_experimental_log,
    load_asset_to_newton_model,
    newton_kamino_rollout_torch,
)
from flexgraph.newton_rust import (
    RustNewtonV2BatchEnv,
    RustNewtonWorld,
    get_newton_v5_report,
    newton_gpu_full_step_rust,
    newton_kamino_step_rust,
)


def _v3(x: float, y: float, z: float) -> list[float]:
    return [float(x), float(y), float(z)]


def _q_id() -> list[float]:
    return [0.0, 0.0, 0.0, 1.0]


def _q_normalize(q: list[float]) -> list[float]:
    n = math.sqrt(sum(c * c for c in q))
    if n <= 1e-15:
        return _q_id()
    return [c / n for c in q]


def _q_from_axis_angle(axis: list[float], angle_rad: float) -> list[float]:
    ax = np.asarray(axis, dtype=np.float64)
    u = ax / float(np.linalg.norm(ax))
    half = 0.5 * float(angle_rad)
    s = math.sin(half)
    return _q_normalize([float(u[0] * s), float(u[1] * s), float(u[2] * s), math.cos(half)])


def _q_rotate(q: list[float], v: list[float]) -> list[float]:
    qx, qy, qz, qw = q
    tx = 2.0 * (qy * v[2] - qz * v[1])
    ty = 2.0 * (qz * v[0] - qx * v[2])
    tz = 2.0 * (qx * v[1] - qy * v[0])
    return [
        v[0] + qw * tx + (qy * tz - qz * ty),
        v[1] + qw * ty + (qz * tx - qx * tz),
        v[2] + qw * tz + (qx * ty - qy * tx),
    ]


def _q_from_two_unit_vectors(a: np.ndarray, b: np.ndarray) -> list[float]:
    c = float(np.dot(a, b))
    if c < -1.0 + 1e-12:
        ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        ortho = np.cross(ref, a)
        ortho /= np.linalg.norm(ortho)
        return [float(ortho[0]), float(ortho[1]), float(ortho[2]), 0.0]
    cr = np.cross(a, b)
    return _q_normalize([float(cr[0]), float(cr[1]), float(cr[2]), 1.0 + c])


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
        'friction_axis_local': None if friction_axis_local is None else [float(v) for v in friction_axis_local],
    }


def _body_spec(
    name: str,
    mass: float,
    i_body: list[float],
    initial_pose: dict[str, Any] | None = None,
    *,
    initial_vel: list[float] | None = None,
    is_static: bool = False,
    linear_damping: float = 0.0,
    angular_damping: float = 0.0,
) -> dict[str, Any]:
    return {
        'world_id': 0,
        'name': name,
        'mass': float(mass),
        'i_body': [float(v) for v in i_body],
        'initial_pose': _se3(_v3(0.0, 0.0, 0.0)) if initial_pose is None else initial_pose,
        'initial_vel': [0.0] * 6 if initial_vel is None else [float(v) for v in initial_vel],
        'is_static': bool(is_static),
        'linear_damping': float(linear_damping),
        'angular_damping': float(angular_damping),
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


def _build_model_and_state(
    gravity: list[float],
    *,
    materials: list[dict[str, Any]] | None = None,
    bodies: list[dict[str, Any]] | None = None,
    joints: list[dict[str, Any]] | None = None,
    colliders: list[dict[str, Any]] | None = None,
    cables: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    p_bodies = [] if bodies is None else copy.deepcopy(bodies)
    p_joints = [] if joints is None else copy.deepcopy(joints)
    p_colliders = [] if colliders is None else copy.deepcopy(colliders)
    p_cables = [] if cables is None else copy.deepcopy(cables)

    cable_vertex_offsets = [0]
    cable_edge_offsets = [0]
    cable_init_pos: list[list[float]] = []
    cable_vertex_mass: list[float] = []
    cable_vertex_radius: list[float] = []
    cable_vertex_pinned: list[bool] = []
    cable_edge_rest_len: list[float] = []
    cable_edge_pairs: list[list[int]] = []
    cable_rest_curvature: list[bool] = []
    for cab in p_cables:
        v_base = len(cable_init_pos)
        verts = cab['vertices']
        nv = len(verts)
        r = float(cab['radius'])
        lin_density = float(cab['density']) * math.pi * r * r
        cable_init_pos.extend([list(v) for v in verts])
        cable_vertex_mass.extend([0.0] * nv)
        cable_vertex_radius.extend([r] * nv)
        cable_vertex_pinned.extend([False] * nv)
        for pv in cab.get('pinned_vertices', ()):
            cable_vertex_pinned[v_base + int(pv)] = True
        for i in range(nv - 1):
            v0 = v_base + i
            v1 = v_base + i + 1
            p0 = np.asarray(verts[i], dtype=np.float64)
            p1 = np.asarray(verts[i + 1], dtype=np.float64)
            rest_len = float(np.linalg.norm(p1 - p0))
            half_m = 0.5 * lin_density * rest_len
            cable_vertex_mass[v0] += half_m
            cable_vertex_mass[v1] += half_m
            cable_edge_rest_len.append(rest_len)
            cable_edge_pairs.append([v0, v1])
        cable_vertex_offsets.append(len(cable_init_pos))
        cable_edge_offsets.append(len(cable_edge_pairs))
        cable_rest_curvature.append(bool(cab.get('rest_curvature', False)))

    total_cv = len(cable_init_pos)
    total_ce = len(cable_edge_pairs)
    model: dict[str, Any] = {
        'world_gravity': [list(gravity)],
        'world_body_ranges': [[0, len(p_bodies)]],
        'world_joint_ranges': [[0, len(p_joints)]],
        'world_collider_ranges': [[0, len(p_colliders)]],
        'world_cable_ranges': [[0, len(p_cables)]],
        'world_mpm_ranges': [[0, 0]],
        'materials': [] if materials is None else copy.deepcopy(materials),
        'colliders': p_colliders,
        'sdf_terrains': [],
        'exclude_pairs': [],
        'pair_overrides': [],
        'bodies': p_bodies,
        'joints': p_joints,
        'cables': p_cables,
        'mpm_clouds': [],
        'cable_vertex_offsets': cable_vertex_offsets,
        'cable_edge_offsets': cable_edge_offsets,
        'total_cable_vertices': total_cv,
        'total_cable_edges': total_ce,
        'mpm_particle_offsets': [0],
        'total_mpm_particles': 0,
        'particle_init_pos': [],
        'particle_mass': [],
        'particle_vol': [],
        'particle_cloud_id': [],
        'particle_world_id': [],
        'cable_init_pos': cable_init_pos,
        'cable_vertex_mass': cable_vertex_mass,
        'cable_vertex_radius': cable_vertex_radius,
        'cable_vertex_pinned': cable_vertex_pinned,
        'cable_edge_rest_len': cable_edge_rest_len,
        'cable_edge_pairs': cable_edge_pairs,
        'cable_rest_curvature': cable_rest_curvature,
    }

    ex = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    edge_quats: list[list[float]] = []
    for v0, v1 in cable_edge_pairs:
        d = np.asarray(cable_init_pos[v1], dtype=np.float64) - np.asarray(
            cable_init_pos[v0], dtype=np.float64
        )
        n = float(np.linalg.norm(d))
        tangent = d / n if n > 1e-15 else ex
        edge_quats.append(_q_from_two_unit_vectors(ex, tangent))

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
        'cable_pos': [list(p) for p in cable_init_pos],
        'cable_vel': [_v3(0.0, 0.0, 0.0) for _ in range(total_cv)],
        'cable_edge_quat': edge_quats,
        'cable_edge_omega': [_v3(0.0, 0.0, 0.0) for _ in range(total_ce)],
        'time': 0.0,
        'step_count': 0,
    }
    return model, state


def _kamino_tight_cfg() -> dict[str, Any]:
    return {
        'substeps': 2,
        'max_iters': 300,
        'rho': 1e-2,
        'alpha_overrelax': 1.6,
        'tol_primal': 1e-11,
        'tol_dual': 1e-11,
        'erp': 0.2,
        'cfm': 1e-8,
        'adaptive_rho': True,
        'use_gyroscopic': True,
    }


def _vbd_cfg() -> dict[str, Any]:
    return {
        'substeps': 2,
        'vbd_iters': 20,
        'chebyshev_rho': 0.7,
        'contact_k': 1.0e4,
        'contact_c': 20.0,
        'contact_mu': 0.5,
        'self_collision': False,
        'ground_z': 0.0,
        'enable_twist': False,
        'enforce_ground': True,
        'max_speed': 50.0,
        'attach_k': 5.0e5,
    }


def _ramp_model_and_state(mu_fwd: float) -> tuple[dict[str, Any], dict[str, Any]]:
    slope_rad = math.radians(25.0)
    q_slope = _q_from_axis_angle([0.0, 1.0, 0.0], slope_rad)
    normal = _q_rotate(q_slope, [0.0, 0.0, 1.0])
    downhill = _q_rotate(q_slope, [1.0, 0.0, 0.0])
    half_extents = [0.30, 0.20, 0.10]
    mass = 2.0
    slider_pos = [c * (half_extents[2] - 0.0005) for c in normal]
    slider_lin_vel = [downhill[0] * 0.25, downhill[1] * 0.25, downhill[2] * 0.25]
    return _build_model_and_state(
        _v3(0.0, 0.0, -9.81),
        materials=[_pipeline_material(mu_fwd=mu_fwd, mu_lat=0.25, restitution=0.0)],
        bodies=[
            _body_spec('ramp', 0.0, [0.0, 0.0, 0.0], _se3(_v3(0.0, 0.0, 0.0), q_slope), is_static=True),
            _body_spec(
                'slider',
                mass,
                _box_inertia(mass, half_extents),
                _se3(slider_pos, q_slope),
                initial_vel=slider_lin_vel + [0.0, 0.0, 0.0],
            ),
        ],
        colliders=[
            _pipeline_collider(0, {'Plane': {'normal': _v3(0.0, 0.0, 1.0), 'offset': 0.0}}, is_static=True, margin=0.005),
            _pipeline_collider(
                1,
                {'Box': {'half_extents': half_extents}},
                margin=0.005,
                friction_axis_local=[1.0, 0.0, 0.0],
            ),
        ],
    )


# ---------------------------------------------------------------------------
# 1. Zero-copy world views + step_raw parity with JSON step
# ---------------------------------------------------------------------------

def test_zerocopy_world_views_and_step_raw_parity() -> None:
    report = get_newton_v5_report()
    assert report['available'] is True, f'Newton v5 Wave 3 symbols missing: {report}'
    assert report['symbol_count'] >= 29

    model, _ = _build_model_and_state(
        _v3(0.0, 0.0, -9.81),
        materials=[_pipeline_material()],
        bodies=[
            _body_spec('anchor', 0.0, [0.0, 0.0, 0.0], is_static=True),
            _body_spec('arm', 1.0, [0.05, 0.05, 0.05], _se3(_v3(0.25, 0.0, 0.5))),
        ],
        joints=[
            _joint_spec(
                'hinge',
                'Revolute',
                0,
                1,
                local_anchor_a=_v3(0.0, 0.0, 0.5),
                local_anchor_b=_v3(-0.25, 0.0, 0.0),
                local_axis_a=_v3(0.0, 1.0, 0.0),
                local_axis_b=_v3(0.0, 1.0, 0.0),
                motor_kp=25.0,
                motor_kd=1.5,
                motor_max_force=50.0,
            )
        ],
        cables=[
            {
                'world_id': 0,
                'name': 'hang',
                'vertices': [_v3(0.1 * i, 0.0, 1.0) for i in range(5)],
                'radius': 0.005,
                'density': 1200.0,
                'youngs_modulus': 2.0e7,
                'shear_modulus': 8.0e6,
                'damping': 2.0,
                'pinned_vertices': [0],
                'body_attachments': [],
            }
        ],
    )
    solver_cfg = {
        'cell_size': 0.25,
        'kamino': _kamino_tight_cfg(),
        'vbd_cable': _vbd_cfg(),
    }

    with RustNewtonWorld(model, solver_cfg) as w_raw, RustNewtonWorld(model, solver_cfg) as w_json:
        assert w_raw.dims() == (2, 5, 0)
        assert w_raw.body_poses_view.shape == (2, 7)
        assert w_raw.body_vels_view.shape == (2, 6)
        assert w_raw.cable_pos_view.shape == (5, 3)
        assert w_raw.particle_pos_view.shape == (0, 3)
        assert w_raw.body_poses_view.flags.writeable is False
        assert w_raw.body_vels_view.flags.writeable is False
        assert w_raw.cable_pos_view.flags.writeable is False
        assert w_raw.particle_pos_view.flags.writeable is False

        dt = 0.004
        for step_idx in range(5):
            target_q = 0.35 * math.sin(0.5 * step_idx + 0.2)
            wrench = np.array([[0.0] * 6, [0.5, 0.0, -0.2, 0.0, 0.1, 0.0]], dtype=np.float64)
            w_raw.step_raw(
                dt,
                joint_target_pos=np.array([target_q], dtype=np.float64),
                body_wrench_ext=wrench,
            )
            w_json.step(
                {
                    'joint_target_pos': [target_q],
                    'joint_target_vel': [0.0],
                    'joint_torque_ff': [0.0],
                    'body_wrench_ext': wrench.tolist(),
                },
                dt,
            )

        json_state = w_json.get_state()
        ref_poses = np.array(
            [p['pos'] + p['rot'] for p in json_state['body_pose']], dtype=np.float64
        )
        ref_vels = np.asarray(json_state['body_vel'], dtype=np.float64)
        ref_cable = np.asarray(json_state['cable_pos'], dtype=np.float64)

        assert np.max(np.abs(w_raw.body_poses_view - ref_poses)) < 1e-12
        assert np.max(np.abs(w_raw.body_vels_view - ref_vels)) < 1e-12
        assert np.max(np.abs(w_raw.cable_pos_view - ref_cable)) < 1e-12


# ---------------------------------------------------------------------------
# 2. Mixed-terrain batch env & NewtonV2RLEnv history + LiDAR + reset mask
# ---------------------------------------------------------------------------

def test_v2_batch_env_and_rl_env_mixed_terrains() -> None:
    plate_terrains = ['RigidFloor'] * 6 + ['DrySand'] * 6
    configs = [
        {
            'terrain': 'RigidFloor',
            'plate_terrains': plate_terrains,
            'actuator_lag_tau_s': 0.015,
            'actuator_delay_steps': 2,
            'enable_lidar': True,
        },
        {
            'terrain': 'DrySand',
            'mpm_dx': 0.03,
            'mpm_bed_layers': 2,
            'enable_lidar': True,
        },
        {
            'terrain': {'GravelHeightfield': {'amplitude_m': 0.006, 'seed': 7}},
            'enable_lidar': True,
        },
        {
            'terrain': {
                'CurvedPipe': {
                    'radius_m': 0.12,
                    'bend_radius_m': 0.90,
                    'bend_angle_deg': 35.0,
                }
            },
            'enable_lidar': True,
        },
    ]

    with NewtonV2RLEnv(configs, history_len=8, device='cpu') as env:
        assert env.dims(0)[0] == 4
        assert env.dims(1)[3] > 0  # DrySand has MPM particles
        obs_hist = env.reset()
        assert obs_hist.shape == (4, 8, 71)
        assert torch.all(torch.isfinite(obs_hist))
        assert float(torch.abs(obs_hist).max().item()) > 1e-6
        assert torch.allclose(obs_hist[:, 0, :], obs_hist[:, -1, :])

        actions = torch.zeros((4, 17), dtype=torch.float32)
        actions[:, 0] = 0.2
        actions[:, 1] = -0.2
        for _ in range(4):
            obs_hist, rew, done, info = env.step(actions, dt=0.004, v_cmd=0.25)
            assert obs_hist.shape == (4, 8, 71)
            assert rew.shape == (4,)
            assert done.shape == (4,)
            assert info['telemetry'].shape == (4, 8)
            assert torch.all(torch.isfinite(obs_hist))
            assert torch.all(torch.isfinite(rew))
            assert torch.all(torch.isfinite(info['telemetry']))

        lidar = env.get_lidar_batch()
        assert lidar.shape == (4, 12, 8)
        assert torch.all(torch.isfinite(lidar))

        # Reset only lanes [0, 2]; reset lanes tile fresh live obs while lanes [1, 3] keep history.
        prev_lane1 = obs_hist[1].clone()
        obs_after = env.reset([0, 2])
        assert torch.all(torch.isfinite(obs_after))
        assert float(torch.abs(obs_after[0]).max().item()) > 1e-6
        assert float(torch.abs(obs_after[2]).max().item()) > 1e-6
        assert torch.allclose(obs_after[0, 0, :], obs_after[0, -1, :])
        assert torch.allclose(obs_after[2, 0, :], obs_after[2, -1, :])
        assert torch.allclose(obs_after[1], prev_lane1)


# ---------------------------------------------------------------------------
# 3. PyTorch autograd NewtonKaminoFunction VJP vs central FD
# ---------------------------------------------------------------------------

def test_pytorch_autograd_kamino_vjp_matches_fd() -> None:
    slope_rad = math.radians(25.0)
    q_slope = _q_from_axis_angle([1.0, 0.0, 0.0], -slope_rad)
    normal = _q_rotate(q_slope, [0.0, 0.0, 1.0])
    downhill = _q_rotate(q_slope, [0.0, 1.0, 0.0])
    half_extents = [0.30, 0.20, 0.10]
    mass = 2.0
    slider_pos = [c * (half_extents[2] - 0.0005) for c in normal]
    slider_lin_vel = [downhill[0] * 0.25 + 0.05, downhill[1] * 0.25, downhill[2] * 0.25]

    model, init_state = _build_model_and_state(
        _v3(0.0, 0.0, -9.81),
        materials=[_pipeline_material(mu_fwd=0.15, mu_lat=0.25, restitution=0.0)],
        bodies=[
            _body_spec('ramp', 0.0, [0.0, 0.0, 0.0], _se3(_v3(0.0, 0.0, 0.0), q_slope), is_static=True),
            _body_spec(
                'slider',
                mass,
                _box_inertia(mass, half_extents),
                _se3(slider_pos, q_slope),
                initial_vel=slider_lin_vel + [0.0, 0.0, 0.0],
            ),
            _body_spec('arm', 1.0, [0.05, 0.05, 0.05], _se3(_v3(1.25, 0.0, 0.5))),
        ],
        joints=[
            _joint_spec(
                'motor_hinge',
                'Revolute',
                0,
                2,
                local_anchor_a=_v3(1.0, 0.0, 0.5),
                local_anchor_b=_v3(-0.25, 0.0, 0.0),
                local_axis_a=_v3(0.0, 1.0, 0.0),
                local_axis_b=_v3(0.0, 1.0, 0.0),
                motor_kp=20.0,
                motor_kd=1.5,
                motor_max_force=50.0,
            )
        ],
        colliders=[
            _pipeline_collider(0, {'Plane': {'normal': _v3(0.0, 0.0, 1.0), 'offset': 0.0}}, is_static=True, margin=0.005),
            _pipeline_collider(
                1,
                {'Box': {'half_extents': half_extents}},
                margin=0.005,
                friction_axis_local=[1.0, 0.0, 0.0],
            ),
        ],
    )
    # Keep anchor world point aligned on static ramp rotated by q_slope.
    model['joints'][0]['local_anchor_a'] = _q_rotate(
        [-q_slope[0], -q_slope[1], -q_slope[2], q_slope[3]], _v3(1.0, 0.0, 0.5)
    )
    model['joints'][0]['local_axis_a'] = _q_rotate(
        [-q_slope[0], -q_slope[1], -q_slope[2], q_slope[3]], _v3(0.0, 1.0, 0.0)
    )

    kamino_cfg = _kamino_tight_cfg()
    param_specs = [
        {'MaterialMuFwd': {'material_id': 0}},
        {'JointMotorKp': {'joint_id': 0}},
        {'JointMotorKd': {'joint_id': 0}},
    ]
    loss_spec = {
        'body_pos_targets': [[1, _v3(0.0, 0.0, 0.0)], [2, _v3(1.1, 0.0, 0.65)]],
        'body_vel_targets': [[1, _v3(0.0, 0.0, 0.0)], [2, _v3(0.0, 0.0, 0.0)]],
        'w_body_pos': 1.0,
        'w_body_vel': 1.0,
    }
    p_init = [0.15, 20.0, 1.5]
    u_init = [[0.5], [0.8]]
    dt = 0.01

    p_t = torch.tensor(p_init, dtype=torch.float64, requires_grad=True)
    u_t = torch.tensor(u_init, dtype=torch.float64, requires_grad=True)
    loss = newton_kamino_rollout_torch(
        model,
        init_state,
        param_specs,
        p_t,
        u_t,
        joint_ids=[0],
        kamino_cfg=kamino_cfg,
        cell_size=0.5,
        dt=dt,
        steps=2,
        loss_spec=loss_spec,
    )
    loss.backward()
    assert p_t.grad is not None and u_t.grad is not None

    def _eval_loss(pv: list[float], uv: list[list[float]]) -> float:
        with torch.no_grad():
            return float(
                newton_kamino_rollout_torch(
                    model,
                    init_state,
                    param_specs,
                    torch.tensor(pv, dtype=torch.float64),
                    torch.tensor(uv, dtype=torch.float64),
                    joint_ids=[0],
                    kamino_cfg=kamino_cfg,
                    cell_size=0.5,
                    dt=dt,
                    steps=2,
                    loss_spec=loss_spec,
                ).item()
            )

    for i, val in enumerate(p_init):
        eps = 1e-5 * max(1.0, abs(val))
        p_plus, p_minus = list(p_init), list(p_init)
        p_plus[i] += eps
        p_minus[i] -= eps
        g_fd = (_eval_loss(p_plus, u_init) - _eval_loss(p_minus, u_init)) / (2.0 * eps)
        g_vjp = float(p_t.grad[i].item())
        assert abs(g_fd) > 1e-6, f'near-zero FD grad for param {param_specs[i]}: {g_fd}'
        rel_err = abs(g_vjp - g_fd) / max(abs(g_fd), 1e-12)
        assert rel_err < 1e-4, f'param {param_specs[i]} VJP={g_vjp:.10e} FD={g_fd:.10e} rel={rel_err:.3e}'

    for t in range(2):
        eps = 1e-5
        u_plus, u_minus = copy.deepcopy(u_init), copy.deepcopy(u_init)
        u_plus[t][0] += eps
        u_minus[t][0] -= eps
        g_fd = (_eval_loss(p_init, u_plus) - _eval_loss(p_init, u_minus)) / (2.0 * eps)
        g_vjp = float(u_t.grad[t, 0].item())
        assert abs(g_fd) > 1e-6, f'near-zero FD grad for control step {t}: {g_fd}'
        rel_err = abs(g_vjp - g_fd) / max(abs(g_fd), 1e-12)
        assert rel_err < 1e-4, f'control[{t}] VJP={g_vjp:.10e} FD={g_fd:.10e} rel={rel_err:.3e}'


# ---------------------------------------------------------------------------
# 4. Asset import (URDF & OpenUSD .usda) -> live RustNewtonWorld
# ---------------------------------------------------------------------------

def test_asset_import_urdf_and_usda_into_newton_world(tmp_path: Path) -> None:
    urdf_text = """<?xml version="1.0"?>
<robot name="mini_arm">
  <link name="base_link">
    <inertial>
      <mass value="1.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
    <collision>
      <geometry><box size="0.1 0.1 0.05"/></geometry>
    </collision>
  </link>
  <link name="arm_link">
    <inertial>
      <origin xyz="0.15 0 0"/>
      <mass value="0.5"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
    <collision>
      <origin xyz="0.15 0 0"/>
      <geometry><box size="0.3 0.04 0.04"/></geometry>
    </collision>
  </link>
  <joint name="shoulder" type="revolute">
    <parent link="base_link"/>
    <child link="arm_link"/>
    <origin xyz="0 0 0.2"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.5" upper="1.5" effort="20" velocity="5"/>
  </joint>
</robot>
"""
    urdf_path = tmp_path / 'mini_arm.urdf'
    urdf_path.write_text(urdf_text, encoding='utf-8')
    urdf_model = load_asset_to_newton_model(urdf_path, fixed_base=True)
    with RustNewtonWorld(urdf_model, {'cell_size': 0.25, 'kamino': _kamino_tight_cfg()}) as world:
        nb, _, _ = world.dims()
        assert nb == 3  # ground + base_link + arm_link
        for _ in range(5):
            world.step_raw(0.004, joint_target_pos=np.array([0.2], dtype=np.float64))
        assert np.all(np.isfinite(world.body_poses_view))
        assert np.all(np.isfinite(world.body_vels_view))

    usda_text = """#usda 1.0
(
    defaultPrim = "MiniUsdArm"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "MiniUsdArm" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
)
{
    def Xform "base_link" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        double3 xformOp:translate = (0, 0, 0.2)
        quatf xformOp:orient = (1, 0, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]
        bool physics:kinematicEnabled = true
        float physics:mass = 1.0
        float3 physics:diagonalInertia = (0.01, 0.01, 0.01)

        def Cube "base_col" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.1
        }
    }

    def Xform "arm_link" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        double3 xformOp:translate = (0.15, 0, 0.2)
        quatf xformOp:orient = (1, 0, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]
        float physics:mass = 0.5
        float3 physics:diagonalInertia = (0.005, 0.01, 0.01)

        def Sphere "tip_col" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 0.04
            double3 xformOp:translate = (0.1, 0, 0)
            uniform token[] xformOpOrder = ["xformOp:translate"]
        }
    }

    def PhysicsRevoluteJoint "shoulder" (
        prepend apiSchemas = ["PhysicsDriveAPI:angular"]
    )
    {
        rel physics:body0 = </MiniUsdArm/base_link>
        rel physics:body1 = </MiniUsdArm/arm_link>
        uniform token physics:axis = "Y"
        point3f physics:localPos0 = (0, 0, 0)
        point3f physics:localPos1 = (-0.15, 0, 0)
        float drive:angular:physics:stiffness = 20.0
        float drive:angular:physics:damping = 1.0
        float drive:angular:physics:maxForce = 30.0
    }
}
"""
    usda_path = tmp_path / 'mini_arm.usda'
    usda_path.write_text(usda_text, encoding='utf-8')
    usda_model = load_asset_to_newton_model(usda_path, fixed_base=True)
    with RustNewtonWorld(usda_model, {'cell_size': 0.25, 'kamino': _kamino_tight_cfg()}) as world:
        nb, _, _ = world.dims()
        assert nb == 3
        for _ in range(5):
            world.step_raw(0.004, joint_target_pos=np.array([0.25], dtype=np.float64))
        assert np.all(np.isfinite(world.body_poses_view))
        assert np.all(np.isfinite(world.body_vels_view))


# ---------------------------------------------------------------------------
# 5. Live GL render bridge visual extraction (+ render if headless GL ready)
# ---------------------------------------------------------------------------

def test_gl_render_bridge_extracts_visuals() -> None:
    bridge = NewtonGlRenderBridge()

    model, _ = _build_model_and_state(
        _v3(0.0, 0.0, -9.81),
        materials=[_pipeline_material()],
        bodies=[
            _body_spec('floor', 0.0, [0.0, 0.0, 0.0], is_static=True),
            _body_spec('box_a', 1.0, [0.01, 0.01, 0.01], _se3(_v3(0.0, 0.0, 0.2))),
        ],
        colliders=[
            _pipeline_collider(0, {'Plane': {'normal': _v3(0.0, 0.0, 1.0), 'offset': 0.0}}, is_static=True),
            _pipeline_collider(1, {'Box': {'half_extents': [0.05, 0.05, 0.05]}}),
        ],
        cables=[
            {
                'world_id': 0,
                'name': 'strip',
                'vertices': [_v3(0.05 * i, 0.0, 0.35) for i in range(4)],
                'radius': 0.004,
                'density': 1200.0,
                'youngs_modulus': 2.0e7,
                'shear_modulus': 8.0e6,
                'damping': 1.0,
                'pinned_vertices': [0],
                'body_attachments': [],
            }
        ],
    )
    with RustNewtonWorld(model, {'cell_size': 0.25, 'kamino': _kamino_tight_cfg(), 'vbd_cable': _vbd_cfg()}) as world:
        specs, pt_spec, poses, cable_pos, _ = bridge.build_visuals(
            world, body_shapes=model['colliders']
        )
        assert poses.shape == (2, 7)
        assert cable_pos.shape == (4, 3)
        assert pt_spec is None
        # 1 body box (plane skipped) + 3 cable segments
        assert len(specs) == 4

    with RustNewtonV2BatchEnv([{'terrain': 'DrySand', 'mpm_dx': 0.03, 'mpm_bed_layers': 2}]) as batch:
        v2_specs, v2_pt_spec, v2_poses, v2_cable, v2_pts = bridge.build_visuals(batch, env_idx=0)
        assert v2_poses.shape[0] >= 12
        assert v2_cable.shape[0] > 0
        assert v2_pts.shape[0] > 0
        assert len(v2_specs) >= v2_poses.shape[0]
        assert v2_pt_spec is not None and v2_pt_spec.max_particles == v2_pts.shape[0]

        from flexgraph.render.gl_pbr_camera import GlPbrCamera, is_gl_pbr_available
        from flexgraph.render.pbr_camera_gpu import PbrCameraCfg

        if is_gl_pbr_available():
            cam = GlPbrCamera(
                PbrCameraCfg.fast(width=64, height=48),
                mesh_visuals=v2_specs,
                particle_visual=v2_pt_spec,
            )
            try:
                out = bridge.render_frame(cam, batch, env_idx=0)
                assert out.rgb.shape == (1, 48, 64, 3)
                assert torch.all(torch.isfinite(out.rgb))
            finally:
                cam.close()


# ---------------------------------------------------------------------------
# 6. Experimental CSV trajectory log -> SysID recovery (< 2% error)
# ---------------------------------------------------------------------------

def test_fit_sysid_from_csv_experimental_log(tmp_path: Path) -> None:
    mu_true = 0.30
    mu_init = 0.10
    dt = 0.004
    steps = 10
    kamino_cfg = _kamino_tight_cfg()

    true_model, init_state = _ramp_model_and_state(mu_true)
    csv_path = tmp_path / 'exp_slider_log.csv'
    state = init_state
    with csv_path.open('w', encoding='utf-8', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(['step', 'body_id', 'x', 'y', 'z'])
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
            px, py, pz = state['body_pose'][1]['pos']
            writer.writerow([s, 1, f'{px:.12e}', f'{py:.12e}', f'{pz:.12e}'])

    init_model, _ = _ramp_model_and_state(mu_init)
    res = fit_sysid_from_experimental_log(
        csv_path,
        init_model,
        init_state,
        controls=[],
        solver_spec={'cell_size': 0.5, 'kamino': kamino_cfg},
        dt=dt,
        param_specs=[{'MaterialMuFwd': {'material_id': 0}}],
        w_body_pos=1.0e4,
        sysid_cfg={
            'lr': 0.25,
            'max_iters': 30,
            'fd_eps': 1e-4,
            'param_bounds': [[0.02, 1.0]],
            'use_log_space': True,
            'tol_loss': 1e-12,
        },
    )
    mu_rec = float(res['recovered_params'][0])
    rel_err = abs(mu_rec - mu_true) / mu_true
    assert res['log_points_loaded'] == steps
    assert res['steps_fitted'] == steps
    assert res['loss_drop'] > 0.99 * res['initial_loss']
    assert rel_err < 0.02, f'recovered mu_fwd={mu_rec:.6f} vs true={mu_true:.6f}, rel={rel_err:.3%}'


# ---------------------------------------------------------------------------
# 7. Full GPU step benchmark: 4096 worlds + general MPM conservation
# ---------------------------------------------------------------------------

def test_gpu_full_step_4096_worlds_and_general_mpm() -> None:
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable for 4096-world GPU full step test')
    report = newton_gpu_full_step_rust(
        n_worlds=4096,
        n_particles=512,
        n_cables=32,
        iters=20,
        fp64=True,
    )
    assert report['all_ok'] is True, f'GPU full step failed: {report}'
    assert report['ratchet_asym_ok'] is True
    assert report['mpm_general_ok'] is True
    assert report['mpm_general_lin_err'] < 1e-11
    assert report['mpm_general_ang_err'] < 1e-11
    assert report['n_worlds'] == 4096
