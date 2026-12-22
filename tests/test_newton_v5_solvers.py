"""End-to-end C-ABI and physics verification tests for FlexGraph-Newton v5 solvers."""
from __future__ import annotations

import copy
import ctypes
import math
import pickle
from typing import Any

import numpy as np
import pytest

from flexgraph.newton_rust import (
    RustNewtonWorld,
    _get_newton_v5_fns,
    get_newton_v5_report,
    is_newton_v5_available,
    newton_coupled_step_rust,
    newton_implicit_mpm_step_rust,
    newton_kamino_step_rust,
    newton_pipeline_collide_rust,
    newton_vbd_cable_step_rust,
)

_SQRT_2_3 = math.sqrt(2.0 / 3.0)
_EXPECTED_SYMBOLS = (
    'fg_newton_pipeline_collide_json',
    'fg_newton_kamino_step_json',
    'fg_newton_implicit_mpm_step_json',
    'fg_newton_vbd_cable_step_json',
    'fg_newton_coupled_step_json',
    'fg_newton_world_create_json',
    'fg_newton_world_step',
    'fg_newton_world_get_state_json',
    'fg_newton_world_free',
)


# ---------------------------------------------------------------------------
# Pure-Python helpers mirroring fg-math / NewtonModelBuilder JSON schemas
# ---------------------------------------------------------------------------


def _v3(x: float, y: float, z: float) -> list[float]:
    return [float(x), float(y), float(z)]


def _q_id() -> list[float]:
    return [0.0, 0.0, 0.0, 1.0]


def _se3(pos: list[float], rot: list[float] | None = None) -> dict[str, Any]:
    return {'pos': list(pos), 'rot': _q_id() if rot is None else list(rot)}


def _mat3_id() -> list[list[float]]:
    return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _mat3_zero() -> list[list[float]]:
    return [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]


def _q_normalize(q: list[float]) -> list[float]:
    n = math.sqrt(sum(c * c for c in q))
    if n <= 1e-15:
        return _q_id()
    return [c / n for c in q]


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


def _transform_point(pose: dict[str, Any], local_pt: list[float]) -> np.ndarray:
    r = _q_rotate(pose['rot'], local_pt)
    return np.array(pose['pos'], dtype=np.float64) + np.array(r, dtype=np.float64)


def _lame_from_e_nu(e: float, nu: float) -> tuple[float, float]:
    mu = e / (2.0 * (1.0 + nu))
    lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return mu, lam


def _alpha_dp(phi_deg: float) -> float:
    s = math.sin(math.radians(phi_deg))
    return _SQRT_2_3 * (2.0 * s) / (3.0 - s)


def _mpm_mat_drucker_prager(
    e: float,
    nu: float,
    friction_angle_deg: float,
    cohesion_c: float,
) -> dict[str, Any]:
    mu, lam = _lame_from_e_nu(e, nu)
    return {
        'kind': 'DruckerPrager',
        'youngs_modulus': float(e),
        'poisson_ratio': float(nu),
        'mu': float(mu),
        'lam': float(lam),
        'friction_angle_deg': float(friction_angle_deg),
        'alpha_dp': float(_alpha_dp(friction_angle_deg)),
        'cohesion_c': float(cohesion_c),
        'snow_theta_c': 2.5e-2,
        'snow_theta_s': 7.5e-3,
        'snow_hardening': 10.0,
        'yield_stress_pa': 2500.0,
        'fluid_bulk': 20000.0,
        'fluid_gamma': 7.0,
        'fluid_visc': 0.05,
    }


def _mpm_mat_corotated(e: float, nu: float) -> dict[str, Any]:
    mu, lam = _lame_from_e_nu(e, nu)
    return {
        'kind': 'Corotated',
        'youngs_modulus': float(e),
        'poisson_ratio': float(nu),
        'mu': float(mu),
        'lam': float(lam),
        'friction_angle_deg': 34.0,
        'alpha_dp': float(_alpha_dp(34.0)),
        'cohesion_c': 0.0,
        'snow_theta_c': 2.5e-2,
        'snow_theta_s': 7.5e-3,
        'snow_hardening': 10.0,
        'yield_stress_pa': 2500.0,
        'fluid_bulk': 20000.0,
        'fluid_gamma': 7.0,
        'fluid_visc': 0.05,
    }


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
    world_id: int,
    shape: dict[str, Any],
    *,
    material_id: int = 0,
    is_static: bool = False,
    margin: float = 0.0,
    local_pose: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        'body_id': int(body_id),
        'world_id': int(world_id),
        'shape': shape,
        'local_pose': _se3(_v3(0.0, 0.0, 0.0)) if local_pose is None else local_pose,
        'filter': {'contype': 1, 'conaffinity': 1, 'group': 0},
        'material_id': int(material_id),
        'is_static': bool(is_static),
        'margin': float(margin),
    }


def _body_spec(
    world_id: int,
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
        'world_id': int(world_id),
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
    world_id: int,
    name: str,
    kind: str,
    body_a: int,
    body_b: int | None,
    *,
    local_anchor_a: list[float] | None = None,
    local_anchor_b: list[float] | None = None,
    local_axis_a: list[float] | None = None,
    local_axis_b: list[float] | None = None,
    erp: float = 0.2,
    cfm: float = 0.0,
) -> dict[str, Any]:
    return {
        'world_id': int(world_id),
        'name': name,
        'kind': kind,
        'body_a': int(body_a),
        'body_b': None if body_b is None else int(body_b),
        'local_anchor_a': _v3(0.0, 0.0, 0.0) if local_anchor_a is None else local_anchor_a,
        'local_anchor_b': _v3(0.0, 0.0, 0.0) if local_anchor_b is None else local_anchor_b,
        'local_axis_a': _v3(0.0, 0.0, 1.0) if local_axis_a is None else local_axis_a,
        'local_axis_b': _v3(0.0, 0.0, 1.0) if local_axis_b is None else local_axis_b,
        'local_rot_a': _q_id(),
        'local_rot_b': _q_id(),
        'target_distance': 0.0,
        'limit_lower': None,
        'limit_upper': None,
        'motor_kp': 0.0,
        'motor_kd': 0.0,
        'motor_max_force': 0.0,
        'erp': float(erp),
        'cfm': float(cfm),
    }


def _cable_spec(
    world_id: int,
    name: str,
    vertices: list[list[float]],
    *,
    radius: float = 0.005,
    density: float = 1200.0,
    youngs_modulus: float = 2.0e7,
    shear_modulus: float = 8.0e6,
    damping: float = 0.01,
    pinned_vertices: list[int] | None = None,
    body_attachments: list[list[Any]] | None = None,
) -> dict[str, Any]:
    return {
        'world_id': int(world_id),
        'name': name,
        'vertices': [list(v) for v in vertices],
        'radius': float(radius),
        'density': float(density),
        'youngs_modulus': float(youngs_modulus),
        'shear_modulus': float(shear_modulus),
        'damping': float(damping),
        'pinned_vertices': [] if pinned_vertices is None else [int(i) for i in pinned_vertices],
        'body_attachments': [] if body_attachments is None else body_attachments,
    }


def _mpm_cloud_spec(
    world_id: int,
    name: str,
    positions: list[list[float]],
    volumes: list[float],
    density: float,
    material: dict[str, Any],
) -> dict[str, Any]:
    return {
        'world_id': int(world_id),
        'name': name,
        'positions': [list(p) for p in positions],
        'volumes': [float(v) for v in volumes],
        'density': float(density),
        'material': material,
    }


def _partition_by_world(
    items: list[dict[str, Any]],
    n_worlds: int,
) -> tuple[list[dict[str, Any]], list[list[int]], list[int]]:
    counts = [0] * n_worlds
    for item in items:
        counts[int(item['world_id'])] += 1
    ranges: list[list[int]] = []
    cursors: list[int] = []
    offset = 0
    for c in counts:
        ranges.append([offset, offset + c])
        cursors.append(offset)
        offset += c
    slots: list[dict[str, Any] | None] = [None] * len(items)
    old_to_new = [0] * len(items)
    for old_idx, item in enumerate(items):
        w = int(item['world_id'])
        dst = cursors[w]
        cursors[w] += 1
        old_to_new[old_idx] = dst
        slots[dst] = copy.deepcopy(item)
    return [s for s in slots if s is not None], ranges, old_to_new


def _build_model_and_state(
    world_gravity: list[list[float]],
    *,
    materials: list[dict[str, Any]] | None = None,
    bodies: list[dict[str, Any]] | None = None,
    joints: list[dict[str, Any]] | None = None,
    colliders: list[dict[str, Any]] | None = None,
    cables: list[dict[str, Any]] | None = None,
    mpm_clouds: list[dict[str, Any]] | None = None,
    exclude_pairs: list[list[int]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    n_worlds = len(world_gravity)
    mats = [] if materials is None else copy.deepcopy(materials)
    raw_bodies = [] if bodies is None else bodies
    raw_joints = [] if joints is None else joints
    raw_colliders = [] if colliders is None else colliders
    raw_cables = [] if cables is None else cables
    raw_clouds = [] if mpm_clouds is None else mpm_clouds

    p_bodies, w_body_ranges, body_map = _partition_by_world(raw_bodies, n_worlds)
    p_joints, w_joint_ranges, _ = _partition_by_world(raw_joints, n_worlds)
    p_colliders, w_col_ranges, _ = _partition_by_world(raw_colliders, n_worlds)
    p_cables, w_cable_ranges, _ = _partition_by_world(raw_cables, n_worlds)
    p_clouds, w_mpm_ranges, _ = _partition_by_world(raw_clouds, n_worlds)

    for j in p_joints:
        j['body_a'] = body_map[j['body_a']]
        if j['body_b'] is not None:
            j['body_b'] = body_map[j['body_b']]
    for col in p_colliders:
        col['body_id'] = body_map[col['body_id']]
    for cab in p_cables:
        for att in cab['body_attachments']:
            att[1] = body_map[att[1]]

    excl: list[list[int]] = []
    for a, b in (exclude_pairs or []):
        ma, mb = body_map[int(a)], body_map[int(b)]
        excl.append([ma, mb] if ma <= mb else [mb, ma])

    cable_vertex_offsets = [0]
    cable_edge_offsets = [0]
    cable_init_pos: list[list[float]] = []
    cable_vertex_mass: list[float] = []
    cable_vertex_radius: list[float] = []
    cable_vertex_pinned: list[bool] = []
    cable_edge_rest_len: list[float] = []
    cable_edge_pairs: list[list[int]] = []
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
        for pv in cab['pinned_vertices']:
            cable_vertex_pinned[v_base + pv] = True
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

    mpm_particle_offsets = [0]
    particle_init_pos: list[list[float]] = []
    particle_mass: list[float] = []
    particle_vol: list[float] = []
    particle_cloud_id: list[int] = []
    particle_world_id: list[int] = []
    for cid, cloud in enumerate(p_clouds):
        rho = float(cloud['density'])
        wid = int(cloud['world_id'])
        for pos, vol in zip(cloud['positions'], cloud['volumes']):
            particle_init_pos.append(list(pos))
            particle_vol.append(float(vol))
            particle_mass.append(rho * float(vol))
            particle_cloud_id.append(cid)
            particle_world_id.append(wid)
        mpm_particle_offsets.append(len(particle_init_pos))

    total_cv = len(cable_init_pos)
    total_ce = len(cable_edge_pairs)
    total_p = len(particle_init_pos)

    model: dict[str, Any] = {
        'world_gravity': [list(g) for g in world_gravity],
        'world_body_ranges': w_body_ranges,
        'world_joint_ranges': w_joint_ranges,
        'world_collider_ranges': w_col_ranges,
        'world_cable_ranges': w_cable_ranges,
        'world_mpm_ranges': w_mpm_ranges,
        'materials': mats,
        'colliders': p_colliders,
        'exclude_pairs': excl,
        'pair_overrides': [],
        'bodies': p_bodies,
        'joints': p_joints,
        'cables': p_cables,
        'mpm_clouds': p_clouds,
        'cable_vertex_offsets': cable_vertex_offsets,
        'cable_edge_offsets': cable_edge_offsets,
        'total_cable_vertices': total_cv,
        'total_cable_edges': total_ce,
        'mpm_particle_offsets': mpm_particle_offsets,
        'total_mpm_particles': total_p,
        'particle_init_pos': particle_init_pos,
        'particle_mass': particle_mass,
        'particle_vol': particle_vol,
        'particle_cloud_id': particle_cloud_id,
        'particle_world_id': particle_world_id,
        'cable_init_pos': cable_init_pos,
        'cable_vertex_mass': cable_vertex_mass,
        'cable_vertex_radius': cable_vertex_radius,
        'cable_vertex_pinned': cable_vertex_pinned,
        'cable_edge_rest_len': cable_edge_rest_len,
        'cable_edge_pairs': cable_edge_pairs,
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
        'particle_pos': [list(p) for p in particle_init_pos],
        'particle_vel': [_v3(0.0, 0.0, 0.0) for _ in range(total_p)],
        'particle_f': [_mat3_id() for _ in range(total_p)],
        'particle_c': [_mat3_zero() for _ in range(total_p)],
        'particle_jp': [1.0] * total_p,
        'particle_vc': [0.0] * total_p,
        'cable_pos': [list(p) for p in cable_init_pos],
        'cable_vel': [_v3(0.0, 0.0, 0.0) for _ in range(total_cv)],
        'cable_edge_quat': edge_quats,
        'cable_edge_omega': [_v3(0.0, 0.0, 0.0) for _ in range(total_ce)],
        'time': 0.0,
        'step_count': 0,
    }
    return model, state


def _default_kamino_cfg() -> dict[str, Any]:
    return {
        'substeps': 4,
        'max_iters': 80,
        'rho': 1e-2,
        'alpha_overrelax': 1.6,
        'tol_primal': 1e-6,
        'tol_dual': 1e-6,
        'erp': 0.2,
        'cfm': 1e-8,
        'adaptive_rho': True,
        'use_gyroscopic': True,
    }


def _default_vbd_cfg(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        'substeps': 4,
        'vbd_iters': 20,
        'chebyshev_rho': 0.7,
        'contact_k': 1e4,
        'contact_c': 20.0,
        'contact_mu': 0.5,
        'self_collision': True,
        'ground_z': 0.0,
        'enable_twist': True,
        'enforce_ground': True,
        'max_speed': 50.0,
        'attach_k': 5e5,
    }
    cfg.update(overrides)
    return cfg


def _state_is_finite(state: dict[str, Any]) -> bool:
    for key, val in state.items():
        if key == 'step_count':
            continue
        arr = np.asarray(
            [item['pos'] + item['rot'] for item in val] if key == 'body_pose' else val,
            dtype=np.float64,
        )
        if not np.all(np.isfinite(arr)):
            return False
    return True


def _segment_segment_distance(
    p0: np.ndarray,
    p1: np.ndarray,
    q0: np.ndarray,
    q1: np.ndarray,
) -> float:
    """Exact minimum Euclidean distance between two 3D line segments (Ericson §5.1.9)."""
    d1 = p1 - p0
    d2 = q1 - q0
    r = p0 - q0
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))
    eps = 1e-15
    if a <= eps and e <= eps:
        return float(np.linalg.norm(p0 - q0))
    if a <= eps:
        s = 0.0
        t = min(1.0, max(0.0, f / e))
    else:
        c = float(np.dot(d1, r))
        if e <= eps:
            t = 0.0
            s = min(1.0, max(0.0, -c / a))
        else:
            b = float(np.dot(d1, d2))
            denom = a * e - b * b
            if denom != 0.0:
                s = min(1.0, max(0.0, (b * f - c * e) / denom))
            else:
                s = 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = min(1.0, max(0.0, -c / a))
            elif t > 1.0:
                t = 1.0
                s = min(1.0, max(0.0, (b - c) / a))
    c1 = p0 + d1 * s
    c2 = q0 + d2 * t
    return float(np.linalg.norm(c1 - c2))


def _build_four_bar_model() -> tuple[dict[str, Any], dict[str, Any]]:
    l1 = 0.30
    l2 = 0.40
    ang = math.radians(60.0)
    c = math.cos(ang)
    s = math.sin(ang)
    o2 = np.array([0.0, 0.0, 0.0])
    a = np.array([l1 * c, 0.0, -l1 * s])
    b = np.array([l2 + l1 * c, 0.0, -l1 * s])
    o4 = np.array([l2, 0.0, 0.0])

    half_crank = (a - o2) * 0.5
    half_coupler = (b - a) * 0.5
    half_rocker = (o4 - b) * 0.5

    bodies = [
        _body_spec(0, 'ground', 0.0, [0.0, 0.0, 0.0], is_static=True),
        _body_spec(
            0,
            'crank',
            1.0,
            [0.01, 0.01, 0.01],
            _se3(((o2 + a) * 0.5).tolist()),
            linear_damping=0.01,
            angular_damping=0.01,
        ),
        _body_spec(
            0,
            'coupler',
            1.0,
            [0.01, 0.01, 0.01],
            _se3(((a + b) * 0.5).tolist()),
            linear_damping=0.01,
            angular_damping=0.01,
        ),
        _body_spec(
            0,
            'rocker',
            1.0,
            [0.01, 0.01, 0.01],
            _se3(((b + o4) * 0.5).tolist()),
            linear_damping=0.01,
            angular_damping=0.01,
        ),
    ]
    ey = _v3(0.0, 1.0, 0.0)
    joints = [
        _joint_spec(
            0,
            'j_o2',
            'Revolute',
            0,
            1,
            local_anchor_a=o2.tolist(),
            local_anchor_b=(-half_crank).tolist(),
            local_axis_a=ey,
            local_axis_b=ey,
        ),
        _joint_spec(
            0,
            'j_a',
            'Revolute',
            1,
            2,
            local_anchor_a=half_crank.tolist(),
            local_anchor_b=(-half_coupler).tolist(),
            local_axis_a=ey,
            local_axis_b=ey,
        ),
        _joint_spec(
            0,
            'j_b',
            'Revolute',
            2,
            3,
            local_anchor_a=half_coupler.tolist(),
            local_anchor_b=(-half_rocker).tolist(),
            local_axis_a=ey,
            local_axis_b=ey,
        ),
        _joint_spec(
            0,
            'j_o4',
            'Revolute',
            3,
            0,
            local_anchor_a=half_rocker.tolist(),
            local_anchor_b=o4.tolist(),
            local_axis_a=ey,
            local_axis_b=ey,
        ),
    ]
    return _build_model_and_state([_v3(0.0, 0.0, -9.81)], bodies=bodies, joints=joints)


# ---------------------------------------------------------------------------
# 1. C-ABI Symbol Report
# ---------------------------------------------------------------------------


def test_newton_v5_report_all_9_symbols() -> None:
    report = get_newton_v5_report()
    assert report['available'] is True, f'Newton v5 FFI unavailable: {report}'
    assert report['lib_path'] is not None
    assert report['symbol_count'] >= 9
    assert is_newton_v5_available() is True
    for sym in _EXPECTED_SYMBOLS:
        assert report['symbols'][sym] is True, f'Missing symbol: {sym}'


# ---------------------------------------------------------------------------
# 2. Multi-world collision pipeline isolation
# ---------------------------------------------------------------------------


def test_newton_pipeline_multi_world_isolation() -> None:
    req = {
        'n_worlds': 2,
        'cell_size': 0.25,
        'materials': [_pipeline_material()],
        'colliders': [
            # World 0: ground plane + 3 spheres at overlapping raw XYZ coordinates.
            _pipeline_collider(0, 0, {'Plane': {'normal': _v3(0.0, 0.0, 1.0), 'offset': 0.0}}, is_static=True),
            _pipeline_collider(1, 0, {'Sphere': {'radius': 0.05}}, margin=0.002),
            _pipeline_collider(2, 0, {'Sphere': {'radius': 0.05}}, margin=0.002),
            _pipeline_collider(3, 0, {'Sphere': {'radius': 0.05}}, margin=0.002),
            # World 1: independent ground plane + 1 sphere placed directly on top of world 0's sphere 1.
            _pipeline_collider(4, 1, {'Plane': {'normal': _v3(0.0, 0.0, 1.0), 'offset': 0.0}}, is_static=True),
            _pipeline_collider(5, 1, {'Sphere': {'radius': 0.05}}, margin=0.002),
        ],
        'exclude_pairs': [[1, 3]],
        'body_poses': [
            _se3(_v3(0.0, 0.0, 0.0)),
            _se3(_v3(0.0, 0.0, 0.04)),
            _se3(_v3(0.06, 0.0, 0.04)),
            _se3(_v3(0.0, 0.05, 0.04)),
            _se3(_v3(0.0, 0.0, 0.0)),
            _se3(_v3(0.0, 0.0, 0.04)),
        ],
    }

    resp = newton_pipeline_collide_rust(req)
    assert len(resp['world_ranges']) == 2
    contacts = resp['contacts']

    s0, e0 = resp['world_ranges'][0]
    s1, e1 = resp['world_ranges'][1]
    w0_contacts = contacts[s0:e0]
    w1_contacts = contacts[s1:e1]

    assert len(w0_contacts) > 0
    assert len(w1_contacts) == 1

    w0_pairs = set()
    for c in w0_contacts:
        assert c['world_id'] == 0
        assert c['body_a'] in {0, 1, 2, 3}
        assert c['body_b'] in {0, 1, 2, 3}
        w0_pairs.add((min(c['body_a'], c['body_b']), max(c['body_a'], c['body_b'])))
    assert (1, 3) not in w0_pairs, 'Excluded pair (1, 3) should not emit contacts'
    assert (1, 2) in w0_pairs, 'Overlapping spheres (1, 2) in world 0 must collide'

    c1 = w1_contacts[0]
    assert c1['world_id'] == 1
    assert {c1['body_a'], c1['body_b']} == {4, 5}
    assert math.isclose(c1['penetration'], 0.01, abs_tol=1e-9)


# ---------------------------------------------------------------------------
# 3. Kamino closed-loop 4-bar linkage
# ---------------------------------------------------------------------------


def test_newton_kamino_four_bar_closed_loop() -> None:
    model, state = _build_four_bar_model()
    init_coupler_x = state['body_pose'][2]['pos'][0]
    max_anchor_err = 0.0
    max_swing_dx = 0.0
    cfg = _default_kamino_cfg()

    for _ in range(8):
        resp = newton_kamino_step_rust(
            {
                'model': model,
                'state': state,
                'control': None,
                'config': cfg,
                'cell_size': 0.5,
                'dt': 0.005,
                'steps': 50,
            }
        )
        state = resp['state']
        stats = resp['stats']
        assert math.isfinite(stats['kinetic_energy'])
        assert _state_is_finite(state)
        for j in model['joints']:
            pa = _transform_point(state['body_pose'][j['body_a']], j['local_anchor_a'])
            pb = _transform_point(state['body_pose'][j['body_b']], j['local_anchor_b'])
            max_anchor_err = max(max_anchor_err, float(np.linalg.norm(pb - pa)))
        max_swing_dx = max(max_swing_dx, abs(state['body_pose'][2]['pos'][0] - init_coupler_x))

    assert max_swing_dx > 0.1, f'4-bar linkage did not swing: max_swing_dx={max_swing_dx}'
    assert max_anchor_err < 1e-4, f'4-bar loop anchor error too large: {max_anchor_err}'


# ---------------------------------------------------------------------------
# 4. Implicit MLS-MPM: CFL > 4 stability + zero-G two-way momentum conservation
# ---------------------------------------------------------------------------


def test_newton_implicit_mpm_cfl_gt_4_and_momentum() -> None:
    # Part A: CFL > 4 stability under gravity on flat floor
    e = 5.0e5
    nu = 0.25
    rho = 1600.0
    dx = 0.02
    dt = 0.005
    mu, lam = _lame_from_e_nu(e, nu)
    c_p = math.sqrt((lam + 2.0 * mu) / rho)
    cfl = c_p * dt / dx
    assert cfl > 4.0, f'Expected CFL > 4, got {cfl}'

    positions = [
        _v3(0.02 + ix * 0.01, 0.02 + iy * 0.01, 0.02 + iz * 0.01)
        for ix in range(3)
        for iy in range(3)
        for iz in range(8)
    ]
    model_a, state_a = _build_model_and_state(
        [_v3(0.0, 0.0, -9.81)],
        materials=[_pipeline_material()],
        mpm_clouds=[
            _mpm_cloud_spec(
                0,
                'soil_col',
                positions,
                [0.01**3] * len(positions),
                rho,
                _mpm_mat_drucker_prager(e, nu, 32.0, 0.005),
            )
        ],
    )
    resp_a = newton_implicit_mpm_step_rust(
        {
            'model': model_a,
            'state': state_a,
            'control': None,
            'config': {
                'dx': dx,
                'substeps': 1,
                'newton_iters': 3,
                'pcg_iters': 25,
                'pcg_tol': 1e-6,
                'damping': 0.5,
                'ground_z': 0.0,
                'ground_mu': 0.6,
                'rigid_mu': 0.5,
                'max_active_nodes': 500_000,
                'enforce_ground': True,
                'advance_rigid_poses': False,
            },
            'cell_size': 0.1,
            'dt': dt,
            'steps': 20,
        }
    )
    out_a = resp_a['state']
    assert math.isfinite(resp_a['stats']['primal_residual'])
    assert _state_is_finite(out_a)
    zs = [p[2] for p in out_a['particle_pos']]
    assert min(zs) >= -1e-9, f'Column penetrated floor: min_z={min(zs)}'
    assert 0.02 < max(zs) < 0.25, f'Column height out of bounds: max_z={max(zs)}'

    # Part B: Zero-G equal-and-opposite two-way rigid-MPM momentum conservation
    m_body = 2.0
    radius = 0.06
    inertia = 0.4 * m_body * radius * radius
    cluster = [
        _v3(0.025 + ix * 0.01, 0.020 + iy * 0.008, -0.010 + iz * 0.008)
        for ix in range(3)
        for iy in range(3)
        for iz in range(3)
    ]
    model_b, state_b = _build_model_and_state(
        [_v3(0.0, 0.0, 0.0)],
        materials=[_pipeline_material()],
        bodies=[_body_spec(0, 'sphere', m_body, [inertia, inertia, inertia])],
        colliders=[_pipeline_collider(0, 0, {'Sphere': {'radius': radius}})],
        mpm_clouds=[
            _mpm_cloud_spec(
                0,
                'cluster',
                cluster,
                [0.01**3] * len(cluster),
                1200.0,
                _mpm_mat_corotated(5.0e4, 0.30),
            )
        ],
    )
    state_b['particle_vel'] = [_v3(-2.0, 0.35, -0.15) for _ in cluster]

    resp_b = newton_implicit_mpm_step_rust(
        {
            'model': model_b,
            'state': state_b,
            'control': None,
            'config': {
                'dx': 0.02,
                'substeps': 1,
                'newton_iters': 2,
                'pcg_iters': 25,
                'pcg_tol': 1e-8,
                'damping': 0.0,
                'ground_z': -10.0,
                'ground_mu': 0.0,
                'rigid_mu': 0.5,
                'max_active_nodes': 500_000,
                'enforce_ground': False,
                'advance_rigid_poses': False,
            },
            'cell_size': 0.1,
            'dt': 0.002,
            'steps': 1,
        }
    )
    assert resp_b['stats']['n_contacts'] > 0
    bvel = np.asarray(resp_b['state']['body_vel'][0], dtype=np.float64)
    assert np.linalg.norm(bvel[:3]) > 1e-4
    assert np.linalg.norm(bvel[3:]) > 1e-4

    p_before, l_before = (np.asarray(v, dtype=np.float64) for v in resp_b['momentum_before'])
    p_after, l_after = (np.asarray(v, dtype=np.float64) for v in resp_b['momentum_after'])
    assert float(np.linalg.norm(p_after - p_before)) < 1e-10
    assert float(np.linalg.norm(l_after - l_before)) < 1e-10


# ---------------------------------------------------------------------------
# 5. VBD unified cable: E=2e9 Euler-Bernoulli cantilever + self-collision
# ---------------------------------------------------------------------------


def test_newton_vbd_cable_cantilever_and_self_collision() -> None:
    # Part A: Small-deflection Euler-Bernoulli cantilever (E = 2e9 Pa)
    l_tot = 0.5
    n_seg = 16
    h = l_tot / n_seg
    r = 0.005
    e_mod = 2.0e9
    rho = 1200.0
    g = 9.81
    verts = [_v3(i * h, 0.0, 1.0) for i in range(n_seg + 1)]
    model_a, state_a = _build_model_and_state(
        [_v3(0.0, 0.0, -g)],
        cables=[
            _cable_spec(
                0,
                'cantilever',
                verts,
                radius=r,
                density=rho,
                youngs_modulus=e_mod,
                shear_modulus=e_mod / 2.6,
                damping=60.0,
                pinned_vertices=[0, 1],
            )
        ],
    )
    resp_a = newton_vbd_cable_step_rust(
        {
            'model': model_a,
            'state': state_a,
            'control': None,
            'config': _default_vbd_cfg(
                substeps=4,
                vbd_iters=40,
                chebyshev_rho=0.8,
                self_collision=False,
                enforce_ground=False,
                enable_twist=False,
            ),
            'cell_size': 0.1,
            'dt': 0.002,
            'steps': 150,
        }
    )
    assert resp_a['stats']['converged'] is True
    area = math.pi * r * r
    i_area = math.pi * (r**4) * 0.25
    q_load = rho * area * g
    l_eff = (n_seg - 0.5) * h
    w_ana = q_load * (l_eff**4) / (8.0 * e_mod * i_area)
    w_sim = 1.0 - resp_a['state']['cable_pos'][n_seg][2]
    rel_err = abs(w_sim - w_ana) / w_ana
    assert rel_err < 0.05, f'Cantilever mismatch: sim={w_sim:.6f}, ana={w_ana:.6f}, rel={rel_err:.2%}'

    # Part B: Orthogonal crossing cables with self-collision
    r_sc = 0.01
    n_sc = 6
    cable_a_verts = [_v3(-0.3 + 0.6 * i / n_sc, 0.0, 0.515) for i in range(n_sc + 1)]
    cable_b_verts = [_v3(0.0, -0.3 + 0.6 * i / n_sc, 0.485) for i in range(n_sc + 1)]
    model_b, state_b = _build_model_and_state(
        [_v3(0.0, 0.0, -25.0)],
        cables=[
            _cable_spec(
                0,
                'cable_x',
                cable_a_verts,
                radius=r_sc,
                density=1200.0,
                youngs_modulus=2.0e7,
                shear_modulus=8.0e6,
                damping=6.0,
            ),
            _cable_spec(
                0,
                'cable_y',
                cable_b_verts,
                radius=r_sc,
                density=1200.0,
                youngs_modulus=2.0e7,
                shear_modulus=8.0e6,
                damping=6.0,
                pinned_vertices=[0, n_sc],
            ),
        ],
    )
    vbd_sc_cfg = _default_vbd_cfg(
        substeps=8,
        vbd_iters=25,
        chebyshev_rho=0.7,
        contact_k=2.0e4,
        contact_c=40.0,
        contact_mu=0.4,
        self_collision=True,
        enforce_ground=False,
        enable_twist=True,
    )
    r_sum = 2.0 * r_sc
    min_dist_seen = float('inf')
    for _ in range(24):
        resp_b = newton_vbd_cable_step_rust(
            {
                'model': model_b,
                'state': state_b,
                'control': None,
                'config': vbd_sc_cfg,
                'cell_size': 0.1,
                'dt': 0.002,
                'steps': 5,
            }
        )
        assert resp_b['stats']['converged'] is True
        state_b = resp_b['state']
        pos = np.asarray(state_b['cable_pos'], dtype=np.float64)
        for ea in range(n_sc):
            a0, a1 = model_b['cable_edge_pairs'][ea]
            for eb in range(n_sc, 2 * n_sc):
                b0, b1 = model_b['cable_edge_pairs'][eb]
                d = _segment_segment_distance(pos[a0], pos[a1], pos[b0], pos[b1])
                if d < min_dist_seen:
                    min_dist_seen = d

    assert min_dist_seen < 1.15 * r_sum, f'Cables never made contact: {min_dist_seen:.6f}'
    assert min_dist_seen >= 0.85 * r_sum, f'Cables penetrated excessively: {min_dist_seen:.6f}'
    assert state_b['cable_pos'][n_sc // 2][2] > state_b['cable_pos'][n_sc + 1 + n_sc // 2][2]


# ---------------------------------------------------------------------------
# 6. Coupled heterogeneous two-world simulation
# ---------------------------------------------------------------------------


def test_newton_coupled_heterogeneous_two_worlds() -> None:
    # World 0: rigid pendulum with revolute joint to static anchor.
    # World 1: rigid payload attached to a VBD cable + free MPM cloud.
    bodies = [
        _body_spec(0, 'w0_anchor', 0.0, [0.0, 0.0, 0.0], _se3(_v3(0.0, 0.0, 1.0)), is_static=True),
        _body_spec(0, 'w0_bob', 1.0, [0.02, 0.02, 0.02], _se3(_v3(0.3, 0.0, 1.0))),
        _body_spec(1, 'w1_payload', 1.0, [0.01, 0.01, 0.01], _se3(_v3(0.0, 0.0, 0.5))),
    ]
    joints = [
        _joint_spec(
            0,
            'w0_hinge',
            'Revolute',
            0,
            1,
            local_anchor_a=_v3(0.0, 0.0, 0.0),
            local_anchor_b=_v3(-0.3, 0.0, 0.0),
            local_axis_a=_v3(0.0, 1.0, 0.0),
            local_axis_b=_v3(0.0, 1.0, 0.0),
        )
    ]
    colliders = [
        _pipeline_collider(1, 0, {'Sphere': {'radius': 0.05}}),
        _pipeline_collider(2, 1, {'Sphere': {'radius': 0.05}}),
    ]
    cable_verts = [_v3(0.0, 0.0, 1.0 - 0.125 * i) for i in range(5)]
    cables = [
        _cable_spec(
            1,
            'w1_tether',
            cable_verts,
            radius=0.005,
            density=1200.0,
            youngs_modulus=5.0e7,
            shear_modulus=2.0e7,
            damping=4.0,
            pinned_vertices=[0],
            body_attachments=[[4, 2, _v3(0.0, 0.0, 0.0)]],
        )
    ]
    mpm_positions = [
        _v3(0.4 + ix * 0.01, 0.0 + iy * 0.01, 0.04 + iz * 0.01)
        for ix in range(2)
        for iy in range(2)
        for iz in range(2)
    ]
    mpm_clouds = [
        _mpm_cloud_spec(
            1,
            'w1_sand',
            mpm_positions,
            [0.01**3] * len(mpm_positions),
            1600.0,
            _mpm_mat_drucker_prager(2.0e5, 0.25, 32.0, 0.005),
        )
    ]

    model, state = _build_model_and_state(
        [_v3(0.0, 0.0, -9.81), _v3(0.0, 0.0, -9.81)],
        materials=[_pipeline_material()],
        bodies=bodies,
        joints=joints,
        colliders=colliders,
        cables=cables,
        mpm_clouds=mpm_clouds,
    )
    init_bob_z = state['body_pose'][1]['pos'][2]
    init_cloud_z = float(np.mean([p[2] for p in state['particle_pos']]))

    resp = newton_coupled_step_rust(
        {
            'model': model,
            'state': state,
            'control': None,
            'cell_size': 0.25,
            'kamino': _default_kamino_cfg(),
            'implicit_mpm': {
                'dx': 0.02,
                'substeps': 1,
                'newton_iters': 2,
                'pcg_iters': 20,
                'pcg_tol': 1e-6,
                'damping': 0.5,
                'ground_z': 0.0,
                'ground_mu': 0.6,
                'rigid_mu': 0.5,
                'max_active_nodes': 500_000,
                'enforce_ground': True,
                'advance_rigid_poses': False,
            },
            'vbd_cable': _default_vbd_cfg(substeps=4, vbd_iters=15, self_collision=False),
            'dt': 0.004,
            'steps': 25,
        }
    )

    out = resp['state']
    stats_list = resp['stats']
    assert len(stats_list) == 3
    assert _state_is_finite(out)
    assert out['step_count'] == 25
    assert math.isclose(out['time'], 25 * 0.004, rel_tol=1e-9, abs_tol=1e-12)

    # World 0 pendulum dropped under gravity while maintaining revolute anchor constraint.
    assert out['body_pose'][1]['pos'][2] < init_bob_z - 0.01
    pa = _transform_point(out['body_pose'][0], joints[0]['local_anchor_a'])
    pb = _transform_point(out['body_pose'][1], joints[0]['local_anchor_b'])
    assert float(np.linalg.norm(pb - pa)) < 1e-3

    # World 1 cable stayed pinned at top, attached to payload at tip, and MPM cloud fell toward floor.
    assert float(np.linalg.norm(np.asarray(out['cable_pos'][0]) - np.asarray(cable_verts[0]))) < 1e-9
    tip_err = np.linalg.norm(np.asarray(out['cable_pos'][4]) - np.asarray(out['body_pose'][2]['pos']))
    assert float(tip_err) < 0.02
    final_cloud_z = float(np.mean([p[2] for p in out['particle_pos']]))
    assert final_cloud_z < init_cloud_z
    assert min(p[2] for p in out['particle_pos']) >= -1e-9


# ---------------------------------------------------------------------------
# 7. Stateful RustNewtonWorld lifecycle and safety invariants
# ---------------------------------------------------------------------------


def test_newton_world_lifecycle_and_safety() -> None:
    model, _ = _build_four_bar_model()

    # Context manager with NULL solver_cfg_json and NULL control_json defaults
    with RustNewtonWorld(model, solver_cfg=None) as world:
        assert world.closed is False
        assert world.handle != 0

        with pytest.raises(TypeError):
            copy.copy(world)
        with pytest.raises(TypeError):
            copy.deepcopy(world)
        with pytest.raises(TypeError):
            pickle.dumps(world)

        with pytest.raises(ValueError, match='NUL'):
            world.step('{"joint_target_pos": []}\x00', dt=0.002)
        with pytest.raises(UnicodeDecodeError):
            world.step(b'\xff\xfe', dt=0.002)

        for bad_dt in (0.0, -0.001, float('nan'), float('inf'), float('-inf')):
            with pytest.raises(ValueError):
                world.step(None, dt=bad_dt)
        with pytest.raises(TypeError):
            world.step(None, dt=True)  # type: ignore[arg-type]

        step_resp = world.step(control=None, dt=0.005)
        assert step_resp['step_count'] == 1
        assert math.isclose(step_resp['time'], 0.005, rel_tol=1e-9, abs_tol=1e-12)
        assert len(step_resp['stats']) >= 1

        st = world.get_state()
        assert st['step_count'] == 1
        assert math.isclose(st['time'], 0.005, rel_tol=1e-9, abs_tol=1e-12)
        assert _state_is_finite(st)

    # Post-close invariants and idempotent close
    assert world.closed is True
    world.close()
    with pytest.raises(RuntimeError):
        _ = world.handle
    with pytest.raises(RuntimeError):
        world.step(None, dt=0.005)
    with pytest.raises(RuntimeError):
        world.get_state()
    with pytest.raises(RuntimeError):
        world.detach()

    # NUL byte rejected at construction and unary call boundaries
    with pytest.raises(ValueError, match='NUL'):
        RustNewtonWorld('{"world_gravity": []}\x00')
    with pytest.raises(ValueError, match='NUL'):
        newton_kamino_step_rust('{"x": 1}\x00')

    # detach() ownership transfer + manual free (no double-free)
    w_det = RustNewtonWorld(
        model,
        solver_cfg={
            'cell_size': 0.5,
            'kamino': _default_kamino_cfg(),
            'implicit_mpm': None,
            'vbd_cable': None,
        },
    )
    raw_ptr = w_det.detach()
    assert isinstance(raw_ptr, int) and raw_ptr != 0
    assert w_det.closed is True
    with pytest.raises(RuntimeError):
        w_det.step(None, dt=0.005)
    with pytest.raises(RuntimeError):
        w_det.detach()
    fns = _get_newton_v5_fns()
    assert fns.world_free is not None
    fns.world_free(ctypes.c_void_p(raw_ptr))
    w_det.close()
