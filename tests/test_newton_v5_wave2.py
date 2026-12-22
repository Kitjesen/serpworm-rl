"""End-to-end C-ABI verification tests for FlexGraph-Newton v5 Wave 2 exports."""
from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np

from flexgraph.newton_rust import (
    get_newton_v5_report,
    is_newton_v5_available,
    newton_diff_grad_rust,
    newton_gpu_bench_rust,
    newton_implicit_mpm_step_rust,
    newton_serpworm_v2_hetero_batch_rust,
    newton_serpworm_v2_run_rust,
    newton_sysid_fit_rust,
    newton_vbd_cable_step_rust,
)

_SQRT_2_3 = math.sqrt(2.0 / 3.0)
_EXPECTED_14_SYMBOLS: tuple[str, ...] = (
    'fg_newton_pipeline_collide_json',
    'fg_newton_kamino_step_json',
    'fg_newton_implicit_mpm_step_json',
    'fg_newton_vbd_cable_step_json',
    'fg_newton_coupled_step_json',
    'fg_newton_world_create_json',
    'fg_newton_world_step',
    'fg_newton_world_get_state_json',
    'fg_newton_world_free',
    'fg_newton_serpworm_v2_run_json',
    'fg_newton_serpworm_v2_hetero_batch_json',
    'fg_newton_diff_grad_json',
    'fg_newton_sysid_fit_json',
    'fg_newton_gpu_bench_json',
)


# ---------------------------------------------------------------------------
# Pure-Python helpers mirroring fg-math / NewtonModelBuilder JSON schemas
# ---------------------------------------------------------------------------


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
    n = float(np.linalg.norm(ax))
    if n <= 1e-15:
        return _q_id()
    u = ax / n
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


def _mat3_id() -> list[list[float]]:
    return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _mat3_zero() -> list[list[float]]:
    return [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]


def _lame_from_e_nu(e: float, nu: float) -> tuple[float, float]:
    mu = e / (2.0 * (1.0 + nu))
    lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return mu, lam


def _alpha_dp(phi_deg: float) -> float:
    s = math.sin(math.radians(phi_deg))
    return _SQRT_2_3 * (2.0 * s) / (3.0 - s)


def _box_inertia(mass: float, half_extents: list[float]) -> list[float]:
    hx, hy, hz = half_extents
    return [
        mass * (hy * hy + hz * hz) / 3.0,
        mass * (hx * hx + hz * hz) / 3.0,
        mass * (hx * hx + hy * hy) / 3.0,
    ]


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


def _cable_spec(
    world_id: int,
    name: str,
    vertices: list[list[float]],
    *,
    radius: float = 0.005,
    density: float = 1200.0,
    youngs_modulus: float = 2.0e9,
    shear_modulus: float = 2.0e9 / 2.6,
    damping: float = 40.0,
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


def _build_model_and_state(
    world_gravity: list[list[float]],
    *,
    materials: list[dict[str, Any]] | None = None,
    bodies: list[dict[str, Any]] | None = None,
    colliders: list[dict[str, Any]] | None = None,
    cables: list[dict[str, Any]] | None = None,
    mpm_clouds: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    n_worlds = len(world_gravity)
    p_bodies = [] if bodies is None else copy.deepcopy(bodies)
    p_colliders = [] if colliders is None else copy.deepcopy(colliders)
    p_cables = [] if cables is None else copy.deepcopy(cables)
    p_clouds = [] if mpm_clouds is None else copy.deepcopy(mpm_clouds)

    def _ranges(items: list[dict[str, Any]]) -> list[list[int]]:
        counts = [0] * n_worlds
        for item in items:
            counts[int(item['world_id'])] += 1
        out: list[list[int]] = []
        off = 0
        for c in counts:
            out.append([off, off + c])
            off += c
        return out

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
        'world_body_ranges': _ranges(p_bodies),
        'world_joint_ranges': [[0, 0] for _ in range(n_worlds)],
        'world_collider_ranges': _ranges(p_colliders),
        'world_cable_ranges': _ranges(p_cables),
        'world_mpm_ranges': _ranges(p_clouds),
        'materials': [] if materials is None else copy.deepcopy(materials),
        'colliders': p_colliders,
        'exclude_pairs': [],
        'pair_overrides': [],
        'bodies': p_bodies,
        'joints': [],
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


def _zero_control(model: dict[str, Any]) -> dict[str, Any]:
    nj = len(model['joints'])
    nb = len(model['bodies'])
    return {
        'joint_target_pos': [0.0] * nj,
        'joint_target_vel': [0.0] * nj,
        'joint_torque_ff': [0.0] * nj,
        'body_wrench_ext': [[0.0] * 6 for _ in range(nb)],
    }


def _default_vbd_cfg(**overrides: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        'substeps': 4,
        'vbd_iters': 40,
        'chebyshev_rho': 0.8,
        'contact_k': 1.0e4,
        'contact_c': 20.0,
        'contact_mu': 0.5,
        'self_collision': False,
        'ground_z': 0.0,
        'enable_twist': False,
        'enforce_ground': False,
        'max_speed': 50.0,
        'attach_k': 5.0e5,
    }
    cfg.update(overrides)
    return cfg


# ---------------------------------------------------------------------------
# 1. C-ABI Symbol Report (14/14)
# ---------------------------------------------------------------------------


def test_newton_v5_report_all_14_symbols() -> None:
    report = get_newton_v5_report()
    assert report['available'] is True, f'Newton v5 FFI unavailable: {report}'
    assert report['lib_path'] is not None
    assert report['symbol_count'] >= 14
    assert is_newton_v5_available() is True
    for sym in _EXPECTED_14_SYMBOLS:
        assert report['symbols'][sym] is True, f'Missing symbol: {sym}'


# ---------------------------------------------------------------------------
# 2. SerpWorm V2 neutral zero preload + DrySand coupled MPM via FFI
# ---------------------------------------------------------------------------


def test_serpworm_v2_neutral_and_dry_sand_via_ffi() -> None:
    neutral_resp = newton_serpworm_v2_run_rust(
        {
            'config': {
                'terrain': 'RigidFloor',
                'rope_amp_deg': 0.0,
                'yaw_amp_deg': 0.0,
            },
            'steps': 20,
            'dt': 0.004,
        }
    )
    n_summary = neutral_resp['summary']
    n_tele = neutral_resp['telemetry']
    assert n_summary['n_plates'] == 12
    assert n_summary['n_mpm_particles'] == 0
    assert abs(n_summary['live_weight_n'] - 36.76) < 0.25
    assert n_tele['is_finite'] is True
    assert n_tele['max_tendon_tension_n'] == 0.0
    assert n_tele['min_plate_z'] > -0.02

    sand_resp = newton_serpworm_v2_run_rust(
        {
            'config': {
                'terrain': 'DrySand',
                'rope_amp_deg': 35.0,
                'yaw_amp_deg': 12.0,
            },
            'steps': 20,
            'dt': 0.004,
        }
    )
    s_summary = sand_resp['summary']
    s_tele = sand_resp['telemetry']
    assert s_summary['n_mpm_particles'] > 0
    assert s_tele['is_finite'] is True
    assert s_tele['n_mpm_particles'] > 0
    assert s_tele['min_plate_z'] > -0.06
    assert math.isfinite(s_tele['cot']) and 0.0 <= s_tele['cot'] < 1e4
    assert s_tele['cum_tendon_work_j'] > 0.0


# ---------------------------------------------------------------------------
# 3. Heterogeneous parallel three-terrain SerpWorm V2 batch via FFI
# ---------------------------------------------------------------------------


def test_serpworm_v2_hetero_three_terrains_batch_via_ffi() -> None:
    resp = newton_serpworm_v2_hetero_batch_rust(
        {
            'configs': [
                {'terrain': 'RigidFloor'},
                {'terrain': 'DrySand'},
                {'terrain': 'SoftMud'},
            ],
            'steps': 12,
            'dt': 0.004,
        }
    )
    results = resp['results']
    assert len(results) == 3
    for idx, tele in enumerate(results):
        assert tele['is_finite'] is True, f'world {idx} became non-finite'
        assert tele['min_plate_z'] > -0.06, f'world {idx} sank: {tele["min_plate_z"]}'
    assert results[0]['n_mpm_particles'] == 0
    assert results[1]['n_mpm_particles'] > 0
    assert results[2]['n_mpm_particles'] > 0


# ---------------------------------------------------------------------------
# 4. Kamino active-set IFT vs central FD gradient parity via FFI
# ---------------------------------------------------------------------------


def test_kamino_ift_vs_fd_via_ffi() -> None:
    slope_rad = math.radians(25.0)
    q_slope = _q_from_axis_angle([1.0, 0.0, 0.0], -slope_rad)
    normal = _q_rotate(q_slope, [0.0, 0.0, 1.0])
    downhill = _q_rotate(q_slope, [0.0, 1.0, 0.0])
    half_extents = [0.30, 0.20, 0.10]
    mass = 2.0

    slider_pos = [c * (half_extents[2] - 0.0005) for c in normal]
    slider_lin_vel = [downhill[0] * 0.25 + 0.05, downhill[1] * 0.25, downhill[2] * 0.25]

    model, state = _build_model_and_state(
        [_v3(0.0, 0.0, -9.81)],
        materials=[_pipeline_material(mu_fwd=0.15, mu_lat=0.25, restitution=0.0)],
        bodies=[
            _body_spec(
                0,
                'ramp',
                0.0,
                [0.0, 0.0, 0.0],
                _se3(_v3(0.0, 0.0, 0.0), q_slope),
                is_static=True,
            ),
            _body_spec(
                0,
                'slider',
                mass,
                _box_inertia(mass, half_extents),
                _se3(slider_pos, q_slope),
                initial_vel=slider_lin_vel + [0.0, 0.0, 0.0],
            ),
        ],
        colliders=[
            _pipeline_collider(
                0,
                0,
                {'Plane': {'normal': _v3(0.0, 0.0, 1.0), 'offset': 0.0}},
                material_id=0,
                is_static=True,
                margin=0.005,
            ),
            _pipeline_collider(
                1,
                0,
                {'Box': {'half_extents': half_extents}},
                material_id=0,
                margin=0.005,
            ),
        ],
    )
    ctrl = _zero_control(model)
    kamino_cfg = {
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
    solver_spec = {'cell_size': 0.5, 'kamino': kamino_cfg}
    params = [
        {'MaterialMuFwd': {'material_id': 0}},
        {'BodyMass': {'body_id': 1}},
    ]
    loss = {
        'body_pos_targets': [[1, _v3(0.0, 0.0, 0.0)]],
        'body_vel_targets': [[1, _v3(0.0, 0.0, 0.0)]],
        'w_body_pos': 1.0,
        'w_body_vel': 1.0,
    }

    ift = newton_diff_grad_rust(
        {
            'mode': 'ift',
            'model': model,
            'state': state,
            'control': ctrl,
            'solver_spec': solver_spec,
            'params': params,
            'loss': loss,
            'dt': 0.01,
            'steps': 1,
            'rel_eps': 1e-4,
        }
    )
    fd = newton_diff_grad_rust(
        {
            'mode': 'fd',
            'model': model,
            'state': state,
            'controls': [ctrl],
            'solver_spec': solver_spec,
            'params': params,
            'loss': loss,
            'dt': 0.01,
            'steps': 1,
            'rel_eps': 1e-4,
        }
    )

    assert ift['mode'] == 'ift'
    assert fd['mode'] == 'fd'
    assert ift['active_contacts'] is not None and ift['active_contacts'] >= 1
    assert abs(ift['loss'] - fd['loss']) < 1e-10
    assert len(ift['grads']) == len(params)
    assert len(fd['grads']) == len(params)
    for param, g_ift, g_fd in zip(params, ift['grads'], fd['grads']):
        if 'BodyMass' in param and abs(g_fd) <= 1e-6:
            # Galileo equivalence: flat sliding under uniform gravity has dL/dm ~= 0.
            assert abs(g_ift - g_fd) < 1e-6, (
                f'ramp BodyMass IFT vs FD mismatch: ift={g_ift:.10e}, fd={g_fd:.10e}'
            )
            continue
        assert abs(g_fd) > 1e-6, f'near-zero FD gradient for {param}: {g_fd}'
        rel_err = abs(g_ift - g_fd) / max(abs(g_fd), 1e-12)
        assert rel_err < 1e-4, (
            f'IFT vs FD mismatch for {param}: ift={g_ift:.10e}, fd={g_fd:.10e}, rel={rel_err:.3e}'
        )


# ---------------------------------------------------------------------------
# 5. VBD cable Young's modulus SysID recovery via FFI
# ---------------------------------------------------------------------------


def test_vbd_cable_sysid_recovery_via_ffi() -> None:
    l_tot = 0.5
    n_seg = 10
    h = l_tot / n_seg
    e_true = 2.0e9
    e_init = 1.0e9
    verts = [_v3(i * h, 0.0, 1.0) for i in range(n_seg + 1)]
    vbd_cfg = _default_vbd_cfg()
    dt = 0.002
    steps = 40

    def _build(e_mod: float) -> tuple[dict[str, Any], dict[str, Any]]:
        return _build_model_and_state(
            [_v3(0.0, 0.0, -9.81)],
            cables=[
                _cable_spec(
                    0,
                    'cantilever',
                    verts,
                    radius=0.005,
                    density=1200.0,
                    youngs_modulus=e_mod,
                    shear_modulus=e_true / 2.6,
                    damping=40.0,
                    pinned_vertices=[0, 1],
                )
            ],
        )

    true_model, init_state = _build(e_true)
    true_resp = newton_vbd_cable_step_rust(
        {
            'model': true_model,
            'state': init_state,
            'control': None,
            'config': vbd_cfg,
            'cell_size': 0.25,
            'dt': dt,
            'steps': steps,
        }
    )
    tip_ref = true_resp['state']['cable_pos'][n_seg]

    base_model, _ = _build(e_init)
    res = newton_sysid_fit_rust(
        {
            'model': base_model,
            'state': init_state,
            'controls': [],
            'solver_spec': {'cell_size': 0.25, 'vbd_cable': vbd_cfg},
            'params': [{'CableYoungsModulus': {'cable_id': 0}}],
            'targets': {
                'cable_pos_targets': [[n_seg, tip_ref]],
                'w_cable_pos': 1.0e4,
            },
            'dt': dt,
            'steps': steps,
            'config': {
                'lr': 0.15,
                'max_iters': 30,
                'fd_eps': 1e-3,
                'param_bounds': [[1.0e8, 2.0e10]],
                'use_log_space': True,
                'tol_loss': 1e-10,
            },
        }
    )
    e_rec = res['recovered_params'][0]
    rel_err = abs(e_rec - e_true) / e_true
    assert res['final_loss'] < 0.01 * res['initial_loss']
    assert rel_err < 0.02, f'recovered E={e_rec:.4e} vs true={e_true:.4e}, rel={rel_err:.3%}'


# ---------------------------------------------------------------------------
# 6. Implicit MLS-MPM sand modulus SysID recovery via FFI
# ---------------------------------------------------------------------------


def test_implicit_mpm_sand_sysid_via_ffi() -> None:
    e_true = 4.0e5
    e_init = 2.0e5
    nu = 0.25
    rho = 1800.0
    dx = 0.04
    spacing = 0.02
    positions = [
        _v3(0.03 + ix * spacing, 0.03 + iy * spacing, 0.01 + iz * spacing)
        for ix in range(2)
        for iy in range(2)
        for iz in range(6)
    ]
    vol_each = spacing**3
    mpm_cfg = {
        'dx': dx,
        'substeps': 1,
        'newton_iters': 4,
        'pcg_iters': 40,
        'pcg_tol': 1e-10,
        'damping': 140.0,
        'ground_z': 0.0,
        'ground_mu': 0.6,
        'rigid_mu': 0.5,
        'max_active_nodes': 500_000,
        'enforce_ground': True,
        'advance_rigid_poses': False,
    }
    dt = 0.004
    steps = 12

    def _build(e_mod: float) -> tuple[dict[str, Any], dict[str, Any]]:
        return _build_model_and_state(
            [_v3(0.0, 0.0, -9.81)],
            mpm_clouds=[
                _mpm_cloud_spec(
                    0,
                    'sand_bed',
                    positions,
                    [vol_each] * len(positions),
                    rho,
                    _mpm_mat_drucker_prager(e_mod, nu, 32.0, 0.005),
                )
            ],
        )

    true_model, init_state = _build(e_true)
    true_resp = newton_implicit_mpm_step_rust(
        {
            'model': true_model,
            'state': init_state,
            'control': None,
            'config': mpm_cfg,
            'cell_size': 0.25,
            'dt': dt,
            'steps': steps,
        }
    )
    com_ref = np.mean(np.asarray(true_resp['state']['particle_pos'], dtype=np.float64), axis=0).tolist()

    base_model, _ = _build(e_init)
    res = newton_sysid_fit_rust(
        {
            'model': base_model,
            'state': init_state,
            'controls': [],
            'solver_spec': {'cell_size': 0.25, 'implicit_mpm': mpm_cfg},
            'params': [{'MpmYoungsModulus': {'cloud_id': 0}}],
            'targets': {
                'mpm_com_target': com_ref,
                'w_mpm_com': 1.0e8,
            },
            'dt': dt,
            'steps': steps,
            'config': {
                'lr': 0.15,
                'max_iters': 30,
                'fd_eps': 1e-3,
                'param_bounds': [[5.0e4, 2.0e6]],
                'use_log_space': True,
                'tol_loss': 1e-10,
            },
        }
    )
    e_rec = res['recovered_params'][0]
    rel_err = abs(e_rec - e_true) / e_true
    assert res['final_loss'] < 0.05 * res['initial_loss'], (
        f'expected >95% loss drop: init={res["initial_loss"]}, final={res["final_loss"]}'
    )
    assert rel_err < 0.05, f'recovered MPM E={e_rec:.4e} vs true={e_true:.4e}, rel={rel_err:.3%}'


# ---------------------------------------------------------------------------
# 7. GPU coupled MPM + VBD CUDA-Graph benchmark via FFI
# ---------------------------------------------------------------------------


def test_newton_gpu_bench_via_ffi() -> None:
    report = newton_gpu_bench_rust(
        {
            'n_particles': 512,
            'n_cables': 32,
            'iters': 10,
            'fp64': True,
        }
    )
    assert 'gpu_available' in report
    assert 'all_ok' in report
    assert report['fp64'] is True
    if report['gpu_available']:
        assert report['all_ok'] is True, f'GPU bench failed checks: {report}'
        assert report['mpm_momentum_lin_err'] < 1e-10
        assert report['mpm_momentum_ang_err'] < 1e-10
        assert report['vbd_graph_max_diff'] < 1e-12
        assert report['mpm_particles'] == 512
        assert report['vbd_cables'] == 32
        assert report['mpm_steps_per_s'] > 0.0
        assert report['vbd_graph_steps_per_s'] > 0.0
