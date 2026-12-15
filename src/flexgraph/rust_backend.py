"""Unified Native Rust FFI Bridge (``fg_ffi``) & Solver Factory for FlexGraph.

Single-source-of-truth adapter connecting ``flexgraph``'s Python ``RigidFlexGraph`` /
``ComposableSDFWorld`` IR to the pure-Rust ``flexgraph_rs`` wrapper classes
(``FlexGraphRsSolver``, ``FlexGraphRsBatchSolver``, ``FlexGraphRsRomSolver``,
``FlexGraphRsRomBatchSolver``), with graceful fallback to FP64 ``GraphSchurSolver`` and
routing to NVRTC GPU ``FlexGraphGpuSolver`` (``backend='gpu_nvrtc'``).
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import importlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from flexgraph.contact import ContactState
from flexgraph.graph import RigidFlexGraph
from flexgraph.sdf_world import (
    BoxObstacleSDF,
    CapsuleSDF,
    ComposableSDFWorld,
    CylinderSDF,
    DifferenceSDF,
    HeightFieldSDF,
    IntersectionSDF,
    SmoothUnionSDF,
    SphereSDF,
    SplineTubeSDF,
    UnionSDF,
    VoxelGridSDF,
)
from flexgraph.solver import GraphSchurSolver
from flexgraph_rs import (
    AdjointGradResult,
    EnergyMomentum,
    FgEnergyMomentum,
    FgStepDiag,
    FgWorldInfo,
    FlexGraphRsBatchSolver,
    FlexGraphRsRomBatchSolver,
    FlexGraphRsRomSolver,
    FlexGraphRsSolver,
    StepDiag,
    WorldInfo,
)
from flexgraph_rs._ffi import (
    abi_version as _rs_abi_version,
    check_native_library_staleness as _rs_check_staleness,
    configure_cdll_bindings as _rs_configure_cdll_bindings,
    discover_native_candidates as _rs_discover_native_candidates,
)

__all__ = [
    'ALL_V2_C_ABI_SYMBOLS',
    'AdjointGradResult',
    'EnergyMomentum',
    'FFIBindings',
    'FgEnergyMomentum',
    'FgStepDiag',
    'FgWorldInfo',
    'FlexGraphRsBatchSolver',
    'FlexGraphRsRomBatchSolver',
    'FlexGraphRsRomSolver',
    'FlexGraphRsSolver',
    'OPTIONAL_C_ABI_SYMBOLS',
    'REQUIRED_BATCH_C_ABI_SYMBOLS',
    'REQUIRED_C_ABI_SYMBOLS',
    'REQUIRED_WORLD_C_ABI_SYMBOLS',
    'ROM_C_ABI_SYMBOLS',
    'RustGraphSolverBackend',
    'StepDiag',
    'V2_C_ABI_SYMBOLS',
    'WAVE2B_C_ABI_SYMBOLS',
    'WorldInfo',
    'benchmark_backend_parity',
    'create_native_world',
    'create_solver',
    'create_world_from_mjcf',
    'create_world_from_ros_urdf',
    'create_world_with_corrugated_pipe_mesh',
    'discover_ffi_candidates',
    'graph_to_rust_ir_dict',
    'graph_to_rust_ir_json',
    'load_flexgraph_ffi',
    'world_to_ffi_config_dict',
    'world_to_ffi_config_json',
]

REQUIRED_BATCH_C_ABI_SYMBOLS: tuple[str, ...] = (
    'fg_batch_create_from_json_with_config',
    'fg_batch_dims',
    'fg_batch_size',
    'fg_batch_total_nodes',
    'fg_batch_reset_mask',
    'fg_batch_step_into',
    'fg_batch_get_all_nodes_into',
    'fg_batch_destroy',
)

REQUIRED_WORLD_C_ABI_SYMBOLS: tuple[str, ...] = (
    'fg_world_create_from_json',
    'fg_world_reset',
    'fg_world_set_targets',
    'fg_world_step',
    'fg_world_get_state',
    'fg_world_get_info',
    'fg_world_free',
)

REQUIRED_C_ABI_SYMBOLS: tuple[str, ...] = REQUIRED_BATCH_C_ABI_SYMBOLS

V2_C_ABI_SYMBOLS: tuple[str, ...] = (
    'fg_world_create_from_ros_urdf',
    'fg_world_create_from_mjcf',
    'fg_world_create_with_corrugated_pipe_mesh',
    'fg_world_adjoint_grad',
    'fg_world_get_diff_param',
    'fg_world_set_diff_param',
)

OPTIONAL_C_ABI_SYMBOLS: tuple[str, ...] = (
    'fg_last_error',
    'fg_string_free',
    'fg_batch_create_from_json',
    'fg_batch_create_archetype',
    'fg_world_create_from_yaml',
    'fg_world_create_from_urdf_flex',
    'fg_world_create_archetype',
    'fg_world_set_tendon_targets',
    'fg_world_set_joint_targets',
    'fg_world_poses_ptr',
    'fg_world_vels_ptr',
    'fg_world_tensions_ptr',
    'fg_world_contact_normals_ptr',
    'fg_world_get_energy_momentum',
    'fg_world_export_graph_json',
) + V2_C_ABI_SYMBOLS

# Exact 36-symbol v2 core contract (preserved for parity checks).
ALL_V2_C_ABI_SYMBOLS: tuple[str, ...] = tuple(
    sorted(set(REQUIRED_BATCH_C_ABI_SYMBOLS) | set(REQUIRED_WORLD_C_ABI_SYMBOLS) | set(OPTIONAL_C_ABI_SYMBOLS))
)

ROM_C_ABI_SYMBOLS: tuple[str, ...] = (
    'fg_rom_world_create_archetype',
    'fg_rom_world_create_from_json',
    'fg_rom_world_export_rom_json',
    'fg_rom_world_telemetry_dims',
    'fg_rom_world_dims',
    'fg_rom_world_reset',
    'fg_rom_world_set_targets',
    'fg_rom_world_step',
    'fg_rom_world_poses_ptr',
    'fg_rom_world_vels_ptr',
    'fg_rom_world_contact_normals_ptr',
    'fg_rom_world_free',
    'fg_rom_batch_create_from_world',
    'fg_rom_batch_telemetry_dims',
    'fg_rom_batch_reset_mask',
    'fg_rom_batch_step_into',
    'fg_rom_batch_free',
    'fg_rom_batch_set_state',
    'fg_rom_batch_set_env_params',
    'fg_rom_batch_get_telemetry_into',
    'fg_rom_batch_get_telemetry_checked_into',
    'fg_rom_batch_get_extra_telemetry_into',
    'fg_rom_world_get_param',
    'fg_rom_world_set_param',
    'fg_rom_world_adjoint_grad',
    'fg_rom_world_online_sysid',
)

WAVE2B_C_ABI_SYMBOLS: tuple[str, ...] = (
    'fg_ffi_abi_version',
    'fg_world_set_targets_by_actuator_id',
    'fg_world_get_act_state_into',
    'fg_world_get_contact_summary_into',
    'fg_batch_get_site_normals_into',
) + ROM_C_ABI_SYMBOLS


@dataclass(frozen=True)
class FFIBindings:
    """Resolved native ``fg_ffi`` binding handle and diagnostic metadata."""

    available: bool
    mode: str  # 'cdylib' | 'pyo3' | 'cdylib_incomplete' | 'unavailable'
    library_path: Path | None = None
    abi_version: int | None = None
    exported_symbols: tuple[str, ...] = ()
    missing_symbols: tuple[str, ...] = ()
    supports_batch_handle: bool = False
    supports_world_handle: bool = False
    supports_v2: bool = False
    reason: str = ''
    cdll: Any = None
    pyo3_module: Any = None
    extended_symbols: tuple[str, ...] = ()
    stale_warning: str | None = None

    def last_error(self) -> str:
        if self.cdll is not None and hasattr(self.cdll, 'fg_last_error'):
            try:
                raw = self.cdll.fg_last_error()
                return raw.decode('utf-8', errors='replace') if raw else ''
            except Exception:
                return ''
        return ''

    def summary_dict(self) -> dict[str, Any]:
        return {
            'available': self.available,
            'mode': self.mode,
            'library_path': str(self.library_path) if self.library_path is not None else None,
            'abi_version': self.abi_version,
            'supports_batch_handle': self.supports_batch_handle,
            'supports_world_handle': self.supports_world_handle,
            'supports_v2': self.supports_v2,
            'exported_symbols': list(self.exported_symbols),
            'missing_symbols': list(self.missing_symbols),
            'reason': self.reason,
        }


def discover_ffi_candidates(extra_paths: list[str | Path] | None = None) -> list[Path]:
    """Return ordered candidate paths where compiled ``fg_ffi`` shared libraries may live."""
    return _rs_discover_native_candidates(extra_paths=extra_paths)


def _rs_resolve_optional_v2(lib: Any, name: str) -> Any | None:
    """Resolve and bind optional v2 C-ABI symbols gracefully without altering ALL_V2_C_ABI_SYMBOLS."""
    if lib is None:
        return None
    fn = getattr(lib, name, None)
    if fn is None:
        return None
    if not getattr(fn, '_fg_v2_argtypes_bound', False):
        if name == 'fg_world_set_env_params_v2':
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_uint8,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.c_uint8,
                ctypes.c_double,
                ctypes.c_double,
            ]
            fn.restype = ctypes.c_int
        elif name in ('fg_batch_set_env_params_v2', 'fg_rom_batch_set_env_params_v2'):
            p_f64 = ctypes.POINTER(ctypes.c_double)
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint8),
                p_f64,
                p_f64,
                p_f64,
                p_f64,
                p_f64,
                p_f64,
                p_f64,
                p_f64,
                p_f64,
            ]
            fn.restype = ctypes.c_int
        elif name == 'fg_rom_batch_is_generic':
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = ctypes.c_int
        fn._fg_v2_argtypes_bound = True
    return fn


def _rs_opt_f64_ptr(arr: np.ndarray | None, keepalive: list[np.ndarray]) -> Any:
    if arr is None:
        return None
    c_arr = np.ascontiguousarray(arr, dtype=np.float64)
    keepalive.append(c_arr)
    return c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _rs_call_checked(lib: Any, rc: int, fn_name: str) -> None:
    if rc == 0:
        return
    msg = ''
    err_fn = getattr(lib, 'fg_last_error', None)
    if err_fn is not None:
        try:
            raw = err_fn()
            if raw:
                msg = raw.decode('utf-8', errors='replace') if isinstance(raw, bytes) else str(raw)
        except Exception:
            msg = ''
    raise RuntimeError(f'{fn_name} failed (rc={rc}): {msg}' if msg else f'{fn_name} failed (rc={rc})')


def load_flexgraph_ffi(
    lib_path: str | Path | None = None,
    *,
    prefer_pyo3: bool = True,
) -> FFIBindings:
    """Discover and load native Rust ``fg_ffi`` bindings with zero-crash fallback metadata."""
    if lib_path is None and prefer_pyo3:
        for mod_name in ('flexgraph_rs', 'fg_ffi'):
            try:
                mod = importlib.import_module(mod_name)
            except Exception:
                continue
            world_cls = (
                getattr(mod, 'FlexGraphBatchWorld', None)
                or getattr(mod, 'FlexGraphWorld', None)
                or getattr(mod, 'RustWorld', None)
            )
            if world_cls is not None:
                abi_v = getattr(mod, 'ABI_VERSION', None)
                mod_file = getattr(mod, '__file__', None)
                return FFIBindings(
                    available=True,
                    mode='pyo3',
                    library_path=Path(mod_file).resolve() if mod_file else None,
                    abi_version=int(abi_v) if abi_v is not None else None,
                    exported_symbols=(world_cls.__name__,),
                    missing_symbols=(),
                    supports_batch_handle=hasattr(mod, 'FlexGraphBatchWorld'),
                    supports_world_handle=True,
                    supports_v2=bool(abi_v and int(abi_v) >= 2),
                    reason='',
                    pyo3_module=mod,
                )

    candidates = [Path(lib_path)] if lib_path is not None else discover_ffi_candidates()
    existing = [p for p in candidates if p.is_file()]
    if not existing:
        searched = ', '.join(str(p) for p in candidates[:4])
        return FFIBindings(
            available=False,
            mode='unavailable',
            library_path=None,
            missing_symbols=REQUIRED_C_ABI_SYMBOLS,
            reason=f'No compiled fg_ffi shared library found (searched: {searched})',
        )

    all_known = set(ALL_V2_C_ABI_SYMBOLS)
    last_reason = ''
    for cand in existing:
        try:
            cdll = ctypes.CDLL(str(cand))
        except OSError as exc:
            last_reason = f'Failed loading {cand}: {exc}'
            continue

        all_bound = _rs_configure_cdll_bindings(cdll)
        exported_set = {sym for sym in all_known if sym in all_bound or hasattr(cdll, sym)}
        extended_set = {sym for sym in WAVE2B_C_ABI_SYMBOLS if sym in all_bound or hasattr(cdll, sym)}

        batch_missing = tuple(s for s in REQUIRED_BATCH_C_ABI_SYMBOLS if s not in exported_set)
        world_missing = tuple(s for s in REQUIRED_WORLD_C_ABI_SYMBOLS if s not in exported_set)
        has_batch = len(batch_missing) == 0
        has_world = len(world_missing) == 0
        has_v2 = all(s in exported_set for s in V2_C_ABI_SYMBOLS)
        resolved_cand = cand.resolve()
        stale_warn = _rs_check_staleness(resolved_cand)
        detected_abi = _rs_abi_version(cdll)

        if has_batch or has_world:
            return FFIBindings(
                available=True,
                mode='cdylib',
                library_path=resolved_cand,
                abi_version=max(detected_abi, 2) if has_v2 else detected_abi,
                exported_symbols=tuple(sorted(exported_set)),
                missing_symbols=(),
                supports_batch_handle=has_batch,
                supports_world_handle=has_world,
                supports_v2=has_v2,
                reason='',
                cdll=cdll,
                extended_symbols=tuple(sorted(extended_set)),
                stale_warning=stale_warn,
            )

        last_reason = (
            f'Loaded {cand.name} but required C-ABI symbols are missing '
            f'(missing batch: {", ".join(batch_missing)})'
        )
        return FFIBindings(
            available=False,
            mode='cdylib_incomplete',
            library_path=resolved_cand,
            exported_symbols=tuple(sorted(exported_set)),
            missing_symbols=batch_missing,
            supports_batch_handle=False,
            supports_world_handle=False,
            supports_v2=False,
            reason=last_reason,
            cdll=cdll,
            extended_symbols=tuple(sorted(extended_set)),
            stale_warning=stale_warn,
        )

    return FFIBindings(
        available=False,
        mode='unavailable',
        library_path=existing[0].resolve(),
        missing_symbols=REQUIRED_C_ABI_SYMBOLS,
        reason=last_reason or 'Unable to load candidate fg_ffi shared library',
    )


# ---------------------------------------------------------------------------
# Python RigidFlexGraph -> Rust fg-ir JSON & FfiConfigJson Serializers
# ---------------------------------------------------------------------------
def _pose7_to_se3_dict(p7: tuple[float, ...]) -> dict[str, list[float]]:
    return {
        'pos': [float(p7[0]), float(p7[1]), float(p7[2])],
        'rot': [float(p7[3]), float(p7[4]), float(p7[5]), float(p7[6])],
    }


def _flat9_or_diag_to_mat3(
    inertia_mat3: tuple[float, ...] | None,
    inertia_diag: tuple[float, float, float],
) -> list[list[float]]:
    if inertia_mat3 is not None and len(inertia_mat3) == 9:
        m = [float(v) for v in inertia_mat3]
        return [m[0:3], m[3:6], m[6:9]]
    return [[float(inertia_diag[0]), 0.0, 0.0], [0.0, float(inertia_diag[1]), 0.0], [0.0, 0.0, float(inertia_diag[2])]]


def _rom_order_to_nl_basis(order: str, symmetry: str) -> str:
    o = str(order).lower().strip()
    if o in ('linear_k0', 'isotropic_linear'):
        return 'isotropic_linear'
    if o in ('axisymmetric_cubic', 'axisymmetric'):
        return 'axisymmetric_cubic'
    if o in ('planar_leaf_bending', 'planar'):
        return 'planar_leaf_bending'
    if o in ('z2_bow31', 'z2'):
        return 'z2_bow31'
    s = str(symmetry).lower().strip()
    if 'axisymmetric' in s:
        return 'axisymmetric_cubic'
    if 'planar' in s:
        return 'planar_leaf_bending'
    return 'z2_bow31'


def graph_to_rust_ir_dict(
    graph: RigidFlexGraph,
    world: ComposableSDFWorld | None = None,
    *,
    dt: float = 0.001,
) -> dict[str, Any]:
    """Serialize a Python ``RigidFlexGraph`` into the exact Rust ``fg-ir`` serde JSON schema."""
    gravity = (
        list(world.gravity_m_s2)
        if world is not None
        else [float(v) for v in getattr(graph, 'gravity', (0.0, 0.0, -9.81))]
    )
    default_alpha = float(graph.beams[0].rayleigh_alpha) if graph.beams else 0.05
    default_beta = float(graph.beams[0].rayleigh_beta) if graph.beams else 0.002

    bodies = [
        {
            'id': idx,
            'name': b.name,
            'is_fixed': bool(b.fixed),
            'mass': float(b.mass_kg),
            'inertia': _flat9_or_diag_to_mat3(getattr(b, 'inertia_mat3', None), b.inertia_diag),
            'com_local': [float(v) for v in getattr(b, 'com_local', (0.0, 0.0, 0.0))],
            'rest_pose': _pose7_to_se3_dict(b.rest_pose_7d),
            'collision_radius': float(b.collision_radius_m),
            'rayleigh_alpha': float(getattr(b, 'rayleigh_alpha', default_alpha)),
            'tags': [str(t) for t in getattr(b, 'tags', ())],
        }
        for idx, b in enumerate(graph.bodies)
    ]

    beams = []
    for sid, b in enumerate(graph.beams):
        if b.section_type == 'rect':
            sec: dict[str, Any] = {'kind': 'rectangular', 'width': float(b.width_m), 'thickness': float(b.thickness_m)}
        elif b.section_type == 'circle':
            sec = {'kind': 'circular', 'radius': float(b.radius_m)}
        else:
            sec = {
                'kind': 'general',
                'area': float(b.area_m2 or 1e-6),
                'iy': float(b.iy_m4 or 1e-12),
                'iz': float(b.iz_m4 or 1e-12),
                'j_torsion': float(b.j_m4 or 1e-12),
                'shear_ky': float(getattr(b, 'shear_ky', 5.0 / 6.0)),
                'shear_kz': float(getattr(b, 'shear_kz', 5.0 / 6.0)),
            }
        formulation = str(getattr(b, 'formulation', 'corotational_euler_bernoulli'))
        if formulation not in ('corotational_euler_bernoulli', 'corotational_timoshenko', 'discrete_elastic_rod'):
            formulation = 'corotational_euler_bernoulli'
        beams.append(
            {
                'id': sid,
                'name': b.name,
                'body_a': int(b.body_a),
                'clamp_a': _pose7_to_se3_dict(b.clamp_a_7d),
                'body_b': None if int(b.body_b) < 0 else int(b.body_b),
                'clamp_b': None if int(b.body_b) < 0 else _pose7_to_se3_dict(b.clamp_b_7d),
                'n_elements': int(b.n_elem),
                'formulation': formulation,
                'section': sec,
                'material': {
                    'youngs_modulus': float(b.youngs_modulus_pa),
                    'poisson_ratio': float(b.poisson_ratio),
                    'density': float(b.density_kg_m3),
                    'rayleigh_alpha': float(b.rayleigh_alpha),
                    'rayleigh_beta': float(b.rayleigh_beta),
                },
                'thin_shell_compat': bool(b.thin_shell_compat),
                'prestress_frac': float(b.prestress_frac),
                'centerline_rest_poses': [_pose7_to_se3_dict(p) for p in b.node_poses_7d],
                'element_lengths': [float(x) for x in b.element_lengths_m],
                'element_transforms': None,
                'interior_node_contact_radius': float(b.contact_node_radius_m) if b.enable_node_contact else None,
                'enable_self_contact': bool(getattr(b, 'enable_self_contact', False)),
            }
        )

    tendons = []
    for tid, ten in enumerate(graph.tendons):
        if ten.drive_mode == 'crank':
            dmode: dict[str, Any] = {'mode': 'eccentric_crank', 'horn_radius': float(ten.horn_radius_m), 'guide_dist': float(ten.guide_dist_m)}
        elif ten.drive_mode == 'legacy_wrap':
            dmode = {'mode': 'legacy_wrap', 'horn_radius': float(ten.horn_radius_m), 'guide_dist': float(ten.guide_dist_m)}
        elif ten.drive_mode == 'capstan':
            dmode = {'mode': 'capstan', 'drum_radius': float(ten.horn_radius_m)}
        else:
            dmode = {'mode': 'linear'}

        wrap_angles = getattr(ten, 'wrap_angles', None)
        act_meta = graph.actuators[ten.actuator_idx] if 0 <= ten.actuator_idx < len(graph.actuators) else None
        ten_al = getattr(ten, 'angle_limits', (0.0, float(np.pi)))
        angle_limits = (
            [float(act_meta.min_cmd), float(act_meta.max_cmd)]
            if (act_meta is not None and tuple(ten_al) == (0.0, float(np.pi)))
            else [float(ten_al[0]), float(ten_al[1])]
        )
        ten_dict: dict[str, Any] = {
            'id': tid,
            'name': ten.name,
            'actuator_id': int(ten.actuator_idx),
            'waypoints': [
                {
                    'body_id': int(bi),
                    'local_pos': [float(v) for v in lp],
                    'wrap_angle_rad': float(wrap_angles[wi]) if (wrap_angles is not None and wi < len(wrap_angles)) else 0.0,
                }
                for wi, (bi, lp) in enumerate(ten.waypoints)
            ],
            'drive_mode': dmode,
            'rest_length': float(ten.rest_length_m),
            'slack': float(ten.slack_m),
            'stiffness': float(ten.stiffness_n_m),
            'damping': float(ten.damping_ns_m),
            'capstan_mu_theta': float(ten.capstan_mu_theta),
            'stick_slip_enabled': bool(getattr(ten, 'stick_slip_enabled', float(ten.capstan_mu_theta) > 0.0)),
            'servo_torque_limit': float(ten.torque_limit_nm),
            'servo_speed_limit': float(ten.speed_limit_rad_s),
            'servo_deadband': float(ten.deadband_rad),
            'angle_limits': angle_limits,
        }
        if getattr(ten, 'solref_imp', None) is not None:
            ten_dict['solref_imp'] = dict(ten.solref_imp)
        tendons.append(ten_dict)

    joints = []
    for jid, jt in enumerate(graph.joints):
        jt_kind = str(jt.joint_type).lower().strip()
        anchor_b = [float(v) for v in getattr(jt, 'anchor_b', (0.0, 0.0, 0.0))]
        if jt_kind == 'stop_gap':
            ax_stop = [float(v) for v in jt.axis_local] if tuple(jt.axis_local) != (0.0, 0.0, 1.0) else [-1.0, 0.0, 0.0]
            jtype: dict[str, Any] = {'kind': 'axial_stop_gap', 'axis_local_a': ax_stop, 'min_gap': float(jt.stop_gap_m), 'stiffness': float(jt.k_stop)}
        elif jt_kind == 'prismatic':
            jtype = {
                'kind': 'prismatic',
                'axis_local_a': [float(v) for v in jt.axis_local],
                'anchor_a': [float(v) for v in jt.anchor_a],
                'anchor_b': anchor_b,
                'perp_stiffness': float(jt.k_pos),
                'perp_damping': float(jt.c_pos),
            }
        elif jt_kind == 'spherical':
            jtype = {
                'kind': 'spherical',
                'anchor_a': [float(v) for v in jt.anchor_a],
                'anchor_b': anchor_b,
                'pos_stiffness': float(jt.k_pos),
                'pos_damping': float(jt.c_pos),
            }
        elif jt_kind == 'weld':
            jtype = {
                'kind': 'weld',
                'rel_pose': {
                    'pos': [float(v) for v in jt.anchor_a],
                    'rot': [float(v) for v in getattr(jt, 'rel_pose_quat', (0.0, 0.0, 0.0, 1.0))],
                },
                'pos_stiffness': float(jt.k_pos),
                'rot_stiffness': float(jt.k_align),
            }
        elif jt_kind == 'cable_spring':
            jtype = {
                'kind': 'cable_spring',
                'anchor_a': [float(v) for v in jt.anchor_a],
                'anchor_b': anchor_b,
                'rest_length': float(jt.stop_gap_m),
                'stiffness': float(jt.k_stop),
                'damping': float(jt.c_pos),
                'compression_allowed': bool(getattr(jt, 'compression_allowed', False)),
            }
        else:
            jtype = {
                'kind': 'revolute',
                'axis_local_a': [float(v) for v in jt.axis_local],
                'anchor_a': [float(v) for v in jt.anchor_a],
                'anchor_b': anchor_b,
                'pos_stiffness': float(jt.k_pos),
                'pos_damping': float(jt.c_pos),
                'align_stiffness': float(jt.k_align),
                'align_damping': float(jt.c_align),
            }
        j_limits = getattr(jt, 'limits', None)
        jt_dict: dict[str, Any] = {
            'id': jid,
            'name': jt.name,
            'body_a': int(jt.body_a),
            'body_b': int(jt.body_b),
            'joint_type': jtype,
            'actuator_id': None if int(jt.actuator_idx) < 0 else int(jt.actuator_idx),
            'kp': float(jt.kp),
            'kd': float(jt.kd),
            'torque_limit': float(jt.tau_max),
            'speed_limit': float(jt.omega_max),
            'static_friction': float(jt.tau_static_fric),
            'deadband': float(getattr(jt, 'deadband', 0.0)),
            'limits': [float(j_limits[0]), float(j_limits[1])] if j_limits is not None else None,
            'implicit_coupling': bool(jt.implicit_coupling),
        }
        if getattr(jt, 'solref_imp', None) is not None:
            jt_dict['solref_imp'] = dict(jt.solref_imp)
        joints.append(jt_dict)

    contact_sites = []
    for cid, s in enumerate(graph.contact_sites):
        if s.contact_mode == 'ratchet_wheel':
            cmode: dict[str, Any] = {
                'mode': 'ratchet_wheel',
                'wheel_mass': float(s.wheel_mass_kg),
                'rolling_resistance': float(s.rolling),
                'clutch_drag_nm': float(getattr(s, 'clutch_drag_nm', 0.0)),
                'backlash_rad': float(s.backlash_rad),
                'pivot_mu': float(s.pivot_mu),
                'mu_fwd': float(s.mu_fwd),
                'mu_lat_ratio': float(s.mu_lat) / max(float(s.mu_fwd), 1e-9),
                'static_mu_ratio': float(s.static_mu_ratio),
                'axle_axis_local': [float(v) for v in s.axle_local],
            }
        elif s.contact_mode == 'anisotropic_scale':
            cmode = {
                'mode': 'anisotropic_scale',
                'mu_fwd': float(s.mu_fwd),
                'mu_rev': float(s.mu_rev),
                'mu_lat': float(s.mu_lat),
                'pivot_mu': float(s.pivot_mu),
                'static_mu_ratio': float(s.static_mu_ratio),
                'fwd_axis_local': [float(v) for v in s.fwd_local],
            }
        else:
            cmode = {
                'mode': 'isotropic_pad',
                'mu': float(s.mu_fwd),
                'pivot_mu': float(s.pivot_mu),
                'static_mu_ratio': float(s.static_mu_ratio),
                'sdf_only': bool(getattr(s, 'sdf_only', False)),
            }
        attach: dict[str, Any] = (
            {
                'attach_type': 'beam_interior_node',
                'beam_id': int(getattr(s, 'beam_idx', 0)),
                'node_local_idx': int(getattr(s, 'node_local_idx', 0)),
            }
            if str(getattr(s, 'attachment_kind', 'rigid_body')) == 'beam_interior'
            else {'attach_type': 'rigid_body', 'body_id': int(s.owner_body)}
        )
        cs_dict: dict[str, Any] = {
            'id': cid,
            'name': s.name,
            'attachment': attach,
            'local_pos': [float(v) for v in s.local_pos],
            'local_frame': [float(v) for v in getattr(s, 'local_frame_quat', (0.0, 0.0, 0.0, 1.0))],
            'radius': float(s.radius_m),
            'patch_radius': float(s.patch_radius_m),
            'mode': cmode,
            'material_profile_id': int(getattr(s, 'material_profile_id', 0)),
        }
        if getattr(s, 'solref_imp', None) is not None:
            cs_dict['solref_imp'] = dict(s.solref_imp)
        contact_sites.append(cs_dict)

    sym_dict: dict[str, Any] = {'kind': 'trivial', 'elements': []}
    if graph.symmetry is not None:
        sname = graph.symmetry.name.lower()
        if 'z2xz2' in sname:
            skind: Any = 'z2x_z2_bidirectional'
        elif 'z2' in sname:
            skind = 'z2_bilateral'
        elif 'd4' in sname:
            skind = 'd4_dihedral'
        elif 'c4' in sname:
            skind = 'c4_cyclic'
        else:
            skind = {'custom': graph.symmetry.name}
        sym_dict = {
            'kind': skind,
            'elements': [
                {
                    'name': f'g{idx}',
                    'obs_perm': list(graph.symmetry.obs_perms[idx]) if idx < len(graph.symmetry.obs_perms) else [],
                    'obs_sign': [float(v) for v in graph.symmetry.obs_signs[idx]] if idx < len(graph.symmetry.obs_signs) else [],
                    'act_perm': list(ap),
                    'act_sign': [float(v) for v in asg],
                    'est_perm': list(graph.symmetry.est_perms[idx]) if idx < len(graph.symmetry.est_perms) else [],
                    'est_sign': [float(v) for v in graph.symmetry.est_signs[idx]] if idx < len(graph.symmetry.est_signs) else [],
                }
                for idx, (ap, asg) in enumerate(zip(graph.symmetry.act_perms, graph.symmetry.act_signs))
            ],
        }

    out: dict[str, Any] = {
        'name': graph.name,
        'gravity': [float(v) for v in gravity],
        'bodies': bodies,
        'beams': beams,
        'tendons': tendons,
        'joints': joints,
        'contact_sites': contact_sites,
        'symmetry': sym_dict,
        'solver_hints': {
            'preferred_dt': float(dt),
            'rayleigh_alpha': default_alpha,
            'rayleigh_beta': default_beta,
            'force_route': None,
        },
    }

    diff_params = getattr(graph, 'diff_params', None) or []
    if diff_params:
        out['diff_params'] = [
            {
                'name': str(dp.name),
                'kind': str(dp.kind),
                'target_ids': [int(i) for i in dp.target_ids],
                'bounds': [float(dp.bounds[0]), float(dp.bounds[1])] if dp.bounds is not None else None,
                'scale': float(dp.scale),
            }
            for dp in diff_params
        ]

    mesh_colliders = getattr(graph, 'mesh_colliders', None) or []
    if mesh_colliders:
        serialized_mcs = []
        for mid, mc in enumerate(mesh_colliders):
            gt = str(mc.geom_type).lower().strip()
            dims = [float(x) for x in mc.dims]
            d0 = dims[0] if dims else 0.02
            if gt == 'box':
                geom: dict[str, Any] = {'shape': 'box', 'half_extents': [d0, dims[1] if len(dims) > 1 else d0, dims[2] if len(dims) > 2 else d0]}
            elif gt in ('capsule', 'cylinder'):
                geom = {'shape': gt, 'radius': d0, 'half_height': dims[1] if len(dims) > 1 else 0.05}
            else:
                geom = {'shape': 'sphere', 'radius': d0}
            serialized_mcs.append(
                {
                    'id': mid,
                    'name': str(mc.name),
                    'body_id': None if int(mc.body_id) < 0 else int(mc.body_id),
                    'local_pose': _pose7_to_se3_dict(mc.local_pose_7d),
                    'geometry': geom,
                }
            )
        out['mesh_colliders'] = serialized_mcs

    rom_groups = [rg for rg in (getattr(graph, 'rom_groups', None) or []) if getattr(rg, 'enabled', True)]
    if rom_groups:
        bundles = [
            {
                'name': str(rg.name),
                'beam_ids': [int(bi) for bi in rg.beam_indices],
                'nl_basis': _rom_order_to_nl_basis(rg.order, rg.symmetry),
                'enable_bow_contact': len(getattr(rg, 'contact_sample_uv', ())) > 0,
                'bow_contact_radius_m': float(getattr(rg, 'bow_radius_m', 0.002)),
                'calibration_samples': int(getattr(rg, 'fit_samples', 32)),
            }
            for rg in rom_groups
        ]
        out['rom_hints'] = {
            'default_basis': bundles[0]['nl_basis'],
            'bundles': bundles,
            'fit_samples': max((int(getattr(rg, 'fit_samples', 32)) for rg in rom_groups), default=32),
        }

    return out


def graph_to_rust_ir_json(
    graph: RigidFlexGraph,
    world: ComposableSDFWorld | None = None,
    *,
    dt: float = 0.001,
) -> str:
    return json.dumps(graph_to_rust_ir_dict(graph, world=world, dt=dt), separators=(',', ':'))


def _serialize_sdf_primitive(p: Any) -> dict[str, Any]:
    """Serialize any Python `SDFPrimitive` / CSG tree into `fg-ffi` `FfiSdfPrimitiveSpec` JSON."""
    if isinstance(p, HeightFieldSDF):
        return {
            'kind': 'height_field',
            'slope_x': float(p.slope_x),
            'slope_y': float(p.slope_y),
            'wave_amp': float(p.wave_amp_m),
            'wave_kx': float(p.wave_kx),
            'wave_ky': float(p.wave_ky),
            'z_offset': float(getattr(p, 'z_offset_m', 0.0)),
            'mat_id': int(p.mat_id),
        }
    if isinstance(p, SplineTubeSDF):
        return {
            'kind': 'spline_tube',
            'control_points': [[float(v) for v in row] for row in p._pts.detach().cpu().tolist()],
            'radii': [float(r) for r in p._r.detach().cpu().tolist()],
            'funnel_len': float(p.funnel_len_m),
            'funnel_flare': float(p.funnel_flare_m),
            'mat_id': int(p.mat_id),
            'interior': True,
            'samples': 1,
        }
    if isinstance(p, BoxObstacleSDF):
        return {
            'kind': 'box',
            'center': [float(v) for v in p.center.detach().cpu().tolist()],
            'rot': [0.0, 0.0, 0.0, 1.0],
            'half_extents': [float(v) for v in p.half_extents.detach().cpu().tolist()],
            'rounding': 0.0,
            'mat_id': int(p.mat_id),
        }
    if isinstance(p, SphereSDF):
        return {
            'kind': 'sphere',
            'center': [float(v) for v in p.center.detach().cpu().tolist()],
            'radius': float(p.radius_m),
            'mat_id': int(p.mat_id),
            'interior': bool(getattr(p, 'interior', False)),
        }
    if isinstance(p, CapsuleSDF):
        return {
            'kind': 'capsule',
            'point_a': [float(v) for v in p.a.detach().cpu().tolist()],
            'point_b': [float(v) for v in (p.a + p.ab).detach().cpu().tolist()],
            'radius': float(p.radius_m),
            'mat_id': int(p.mat_id),
        }
    if isinstance(p, CylinderSDF):
        return {
            'kind': 'cylinder',
            'center': [float(v) for v in p.center.detach().cpu().tolist()],
            'axis': [float(v) for v in p.axis.detach().cpu().tolist()],
            'radius': float(p.radius_m),
            'half_height': float(p.half_height_m),
            'mat_id': int(p.mat_id),
            'interior': False,
        }
    if isinstance(p, UnionSDF):
        return {'kind': 'union', 'children': [_serialize_sdf_primitive(c) for c in p.primitives]}
    if isinstance(p, SmoothUnionSDF):
        return {'kind': 'smooth_union', 'a': _serialize_sdf_primitive(p.prim_a), 'b': _serialize_sdf_primitive(p.prim_b), 'k': float(p.k)}
    if isinstance(p, DifferenceSDF):
        return {'kind': 'difference', 'base': _serialize_sdf_primitive(p.base), 'cut': _serialize_sdf_primitive(p.cut)}
    if isinstance(p, IntersectionSDF):
        return {'kind': 'intersection', 'a': _serialize_sdf_primitive(p.prim_a), 'b': _serialize_sdf_primitive(p.prim_b)}
    if isinstance(p, VoxelGridSDF):
        raise ValueError(
            'VoxelGridSDF cannot yet be serialized directly into JSON world_sdf_spec; '
            'pass analytical/CSG SDF primitives or world_sdf_override'
        )
    raise ValueError(f'Unsupported SDFPrimitive type for Rust serialization: {type(p).__name__}')


def _serialize_world_sdf_spec(
    world: ComposableSDFWorld,
    *,
    use_kelvin_normal: bool = False,
) -> dict[str, Any]:
    mats = []
    for mid, m in enumerate(getattr(world, 'materials', ()) or ()):
        entry: dict[str, Any] = {
            'id': mid,
            'rolling_resistance': m.rolling_override,
            'rut_lat_k': float(m.rut_lat_k),
            'wall_stiffness': None,
            'mu_scale': float(m.mu_scale),
            'hc_k': float(m.hc_k),
            'hc_alpha': float(m.hc_alpha),
            'soil_exp': float(m.soil_exp),
            'unload_ratio': float(m.unload_ratio),
            'rut_relax_m': float(m.rut_relax_m),
        }
        if use_kelvin_normal:
            entry['kn'] = float(m.linear_kn)
            entry['cn'] = float(m.linear_cn)
        mats.append(entry)
    return {'materials': mats, 'primitives': [_serialize_sdf_primitive(p) for p in world.primitives]}


def world_to_ffi_config_dict(
    world: ComposableSDFWorld | None = None,
    *,
    implicit_contact: bool = True,
    use_kelvin_normal: bool = False,
    enable_self_contact: bool = False,
    self_contact_stiffness: float | None = None,
    enable_body_collision: bool = False,
    body_collision_k: float | None = None,
    body_collision_c: float | None = None,
    body_collision_mu: float | None = None,
    solver_preset: str | None = None,
    lcp_solver: str | None = None,
    sparse_backend: str | None = None,
    use_tight_inclusion_ccd: bool | None = None,
    world_sdf_override: str | None = None,
    use_strain_jacobian: bool = False,
    world_fixed_inertia: bool = True,
    use_geometric_stiffness: bool | None = None,
    project_corot_hessian_spd: bool | None = None,
    rho_inf: float | None = None,
    newton_max_iters: int | None = None,
    newton_tol: float | None = None,
) -> dict[str, Any]:
    """Serialize solver & world SDF configuration into exact v2+ ``FfiConfigJson``."""
    preset = solver_preset if solver_preset is not None else ('serpworm_kelvin_parity' if use_kelvin_normal else 'default')
    cfg: dict[str, Any] = {
        'solver_preset': preset,
        'implicit_contact': bool(implicit_contact),
        'use_strain_jacobian': bool(use_strain_jacobian),
        'world_fixed_inertia': bool(world_fixed_inertia),
        'enable_self_contact': bool(enable_self_contact),
        'enable_body_collision': bool(enable_body_collision),
    }
    if lcp_solver is not None:
        cfg['lcp_solver'] = str(lcp_solver)
    elif not use_kelvin_normal and preset != 'delassus_socp':
        cfg['contact'] = {'backend': 'arpc', 'implicit': bool(implicit_contact)}

    for key, val, cast in (
        ('self_contact_stiffness', self_contact_stiffness, float),
        ('sparse_backend', sparse_backend, str),
        ('use_tight_inclusion_ccd', use_tight_inclusion_ccd, bool),
        ('use_geometric_stiffness', use_geometric_stiffness, bool),
        ('project_corot_hessian_spd', project_corot_hessian_spd, bool),
        ('rho_inf', rho_inf, float),
        ('newton_max_iters', newton_max_iters, int),
        ('newton_tol', newton_tol, float),
        ('body_collision_k', body_collision_k, float),
        ('body_collision_c', body_collision_c, float),
        ('body_collision_mu', body_collision_mu, float),
    ):
        if val is not None:
            cfg[key] = cast(val)

    if world_sdf_override is not None:
        cfg['world_sdf'] = str(world_sdf_override)
        return cfg
    if world is None:
        cfg['world_sdf'] = 'kelvin_floor' if use_kelvin_normal else 'flat_ground'
        cfg['ground_mat_id'] = 0
        return cfg
    if len(world.primitives) == 0:
        cfg['world_sdf'] = 'empty'
        return cfg

    if len(world.primitives) == 1:
        p0 = world.primitives[0]
        if isinstance(p0, SplineTubeSDF):
            cfg['world_sdf'] = 'custom_spec'
            cfg['world_sdf_spec'] = _serialize_world_sdf_spec(world, use_kelvin_normal=use_kelvin_normal)
            return cfg
        if isinstance(p0, HeightFieldSDF):
            sx, sy = float(p0.slope_x), float(p0.slope_y)
            amp, kx, ky = float(p0.wave_amp_m), float(p0.wave_kx), float(p0.wave_ky)
            z_off = float(getattr(p0, 'z_offset_m', 0.0))
            mat_id = int(p0.mat_id)
            is_flat = sx == 0.0 and sy == 0.0 and amp == 0.0 and abs(z_off) < 1e-12
            if use_kelvin_normal and is_flat and mat_id == 0:
                cfg['world_sdf'] = 'kelvin_floor'
            elif is_flat:
                cfg['world_sdf'] = 'flat_ground'
                cfg['ground_mat_id'] = mat_id
            else:
                cfg['world_sdf'] = 'heightfield'
                cfg['ground_geom'] = [sx, sy, amp, kx, ky]
                cfg['ground_mat_id'] = mat_id
                if abs(z_off) >= 1e-12:
                    cfg['world_sdf_spec'] = _serialize_world_sdf_spec(
                        world, use_kelvin_normal=use_kelvin_normal
                    )
            return cfg

    cfg['world_sdf'] = 'custom_spec'
    cfg['world_sdf_spec'] = _serialize_world_sdf_spec(world, use_kelvin_normal=use_kelvin_normal)
    return cfg


def world_to_ffi_config_json(world: ComposableSDFWorld | None = None, **kwargs: Any) -> str:
    return json.dumps(world_to_ffi_config_dict(world, **kwargs), separators=(',', ':'))


# ---------------------------------------------------------------------------
# Unified Rust / Python Solver Bridge (delegating C-ABI to flexgraph_rs.solver)
# ---------------------------------------------------------------------------
class RustGraphSolverBackend:
    """Drop-in solver bridge wrapping ``flexgraph_rs`` solvers with safe ``GraphSchurSolver`` fallback."""

    def __init__(
        self,
        graph: RigidFlexGraph,
        world: ComposableSDFWorld | None = None,
        *,
        batch: int = 1,
        dt: float = 0.001,
        device: str | torch.device = 'cpu',
        dtype: torch.dtype = torch.float64,
        implicit_contact: bool = True,
        use_kelvin_normal: bool = False,
        enable_self_contact: bool = False,
        self_contact_stiffness: float = 1500.0,
        backend: str = 'auto',
        strict_rust: bool = False,
        lib_path: str | Path | None = None,
        num_threads: int = 0,
        solver_preset: str | None = None,
        lcp_solver: str | None = None,
        sparse_backend: str | None = None,
        use_tight_inclusion_ccd: bool | None = None,
        world_sdf_override: str | None = None,
        use_strain_jacobian: bool = False,
        world_fixed_inertia: bool | None = None,
        use_geometric_stiffness: bool | None = None,
        project_corot_hessian_spd: bool | None = None,
        rho_inf: float | None = None,
        newton_max_iters: int | None = None,
        newton_tol: float | None = None,
        solver_mode: str = 'full',
        rom_fit_samples: int = 32,
        enable_body_collision: bool = False,
        body_collision_k: float = 2500.0,
        body_collision_c: float = 12.0,
        body_collision_mu: float = 0.40,
    ):
        backend_norm = str(backend).lower().strip()
        if backend_norm not in ('auto', 'python', 'rust'):
            raise ValueError(f"backend must be 'auto', 'python', or 'rust'; got {backend!r}")
        solver_mode_norm = str(solver_mode).lower().strip()
        if solver_mode_norm not in ('full', 'rom'):
            raise ValueError(f"solver_mode must be 'full' or 'rom'; got {solver_mode!r}")

        self.graph = graph
        self.world = world if world is not None else ComposableSDFWorld(primitives=[HeightFieldSDF()])
        self.batch = int(batch)
        self.dt = float(dt)
        self.device = torch.device(device)
        self.dtype = dtype
        self.implicit_contact = bool(implicit_contact)
        self.use_kelvin_normal = bool(use_kelvin_normal)
        self.enable_self_contact = bool(enable_self_contact) or any(
            getattr(b, 'enable_self_contact', False) for b in graph.beams
        )
        self.self_contact_stiffness = float(self_contact_stiffness)
        self.enable_body_collision = bool(enable_body_collision)
        self.body_collision_k = float(body_collision_k)
        self.body_collision_c = float(body_collision_c)
        self.body_collision_mu = float(body_collision_mu)
        self.num_threads = int(num_threads)
        self.solver_preset = solver_preset
        self.lcp_solver = lcp_solver
        self.sparse_backend = sparse_backend
        self.use_tight_inclusion_ccd = use_tight_inclusion_ccd
        self.world_sdf_override = world_sdf_override
        self.use_strain_jacobian = bool(use_strain_jacobian)
        has_nonuniform_inertia = any(
            (getattr(b, 'inertia_mat3', None) is not None)
            or (tuple(getattr(b, 'com_local', (0.0, 0.0, 0.0))) != (0.0, 0.0, 0.0))
            for b in graph.bodies
        )
        if world_fixed_inertia is not None:
            self.world_fixed_inertia = bool(world_fixed_inertia)
        else:
            default_wfi = (graph.metadata.get('archetype') == 'serpworm') and (not has_nonuniform_inertia)
            self.world_fixed_inertia = bool(graph.metadata.get('world_fixed_inertia', default_wfi))
        self.use_geometric_stiffness = use_geometric_stiffness
        self.project_corot_hessian_spd = project_corot_hessian_spd
        self.rho_inf = rho_inf
        self.newton_max_iters = newton_max_iters
        self.newton_tol = newton_tol
        self.solver_mode = solver_mode_norm
        self.rom_fit_samples = int(rom_fit_samples)
        self.requested_backend = backend_norm
        self.strict_rust = bool(strict_rust)
        self.active_backend: str = 'python'
        self.fallback_reason: str = ''
        self.ffi_info: FFIBindings = FFIBindings(available=False, mode='unavailable', reason='python requested')

        self._py_solver: GraphSchurSolver | None = None
        self._batch_solver: FlexGraphRsBatchSolver | None = None
        self._world_solvers: list[FlexGraphRsSolver] = []
        self._pyo3_handles: list[Any] = []
        self._native_mode: str = 'none'
        self._rom_world: FlexGraphRsRomSolver | None = None
        self._rom_batch: FlexGraphRsRomBatchSolver | None = None
        self._adj_world: Any = None
        self._np_poses: np.ndarray | None = None
        self._np_vels: np.ndarray | None = None
        self._np_act3: np.ndarray | None = None
        self._np_summary: np.ndarray | None = None
        self._np_site_normals: np.ndarray | None = None
        self._np_failed_u8: np.ndarray | None = None
        self._np_targets: np.ndarray | None = None

        self.sparsity = graph.analyze_sparsity()
        self.route = self.sparsity.recommended_route
        self.P = len(graph.bodies)
        self.n_actuators = len(graph.actuators)
        self.n_sites = len(graph.contact_sites)
        self.fixed_mask = torch.tensor([b.fixed for b in graph.bodies], device=self.device, dtype=torch.bool)
        self.free_body_ids = torch.where(~self.fixed_mask)[0]
        self.n_free = int(self.free_body_ids.numel())
        self.last_contact_summary: torch.Tensor | None = None
        self.failed_mask = torch.zeros((self.batch,), device=self.device, dtype=torch.bool)

        # Canonical global actuator_id-ordered slot table matching BatchActuatorMap::from_world
        t_ids = sorted({t.actuator_idx for t in graph.tendons})
        self._tendon_act_groups: list[list[int]] = [
            [tid for tid, t in enumerate(graph.tendons) if t.actuator_idx == aid] for aid in t_ids
        ]
        j_pairs = sorted(
            ((jt.actuator_idx, jid) for jid, jt in enumerate(graph.joints) if jt.actuator_idx >= 0),
            key=lambda p: p[0],
        )
        self._joint_act_indices: list[int] = [jid for _, jid in j_pairs]
        slots: list[tuple[int, int, str, Any]] = [
            *((int(aid), 0, 'tendon', members) for aid, members in zip(t_ids, self._tendon_act_groups)),
            *((int(aid), 1, 'joint', jid) for aid, jid in j_pairs),
        ]
        slots.sort(key=lambda item: (item[0], item[1]))
        self._act_slots: list[tuple[int, str, Any]] = [(aid, kind, data) for aid, _, kind, data in slots]
        self._legacy_act_ids: list[int] = [int(a) for a in t_ids] + [int(a) for a, _ in j_pairs]

        if backend_norm in ('auto', 'rust'):
            if self.device.type != 'cpu':
                self.fallback_reason = (
                    f'Rust fg_ffi backend runs on CPU; using batched PyTorch GraphSchurSolver on {self.device}'
                )
            else:
                self.ffi_info = load_flexgraph_ffi(lib_path=lib_path)
                if self.ffi_info.available:
                    ok, err = self._try_init_native()
                    if ok:
                        self.active_backend = 'rust'
                    else:
                        self.fallback_reason = err
                else:
                    self.fallback_reason = self.ffi_info.reason

            if self.active_backend != 'rust' and backend_norm == 'rust' and self.strict_rust:
                raise RuntimeError(f'Rust fg_ffi backend unavailable: {self.fallback_reason}')

        if self.active_backend != 'rust':
            self._py_solver = GraphSchurSolver(
                graph,
                world=self.world,
                batch=self.batch,
                dt=self.dt,
                device=self.device,
                dtype=self.dtype,
                implicit_contact=self.implicit_contact,
                use_kelvin_normal=self.use_kelvin_normal,
                enable_self_contact=self.enable_self_contact,
                self_contact_stiffness=self_contact_stiffness,
                enable_body_collision=self.enable_body_collision,
                body_collision_k=self.body_collision_k,
                body_collision_c=self.body_collision_c,
                body_collision_mu=self.body_collision_mu,
                world_fixed_inertia=self.world_fixed_inertia,
            )
            self._mirror_python_attrs()

    @property
    def supports_v2(self) -> bool:
        return bool(self.ffi_info.supports_v2)

    def _ffi_config_dict(self) -> dict[str, Any]:
        return world_to_ffi_config_dict(
            self.world,
            implicit_contact=self.implicit_contact,
            use_kelvin_normal=self.use_kelvin_normal,
            enable_self_contact=self.enable_self_contact,
            self_contact_stiffness=self.self_contact_stiffness,
            enable_body_collision=self.enable_body_collision,
            body_collision_k=self.body_collision_k,
            body_collision_c=self.body_collision_c,
            body_collision_mu=self.body_collision_mu,
            solver_preset=self.solver_preset,
            lcp_solver=self.lcp_solver,
            sparse_backend=self.sparse_backend,
            use_tight_inclusion_ccd=self.use_tight_inclusion_ccd,
            world_sdf_override=self.world_sdf_override,
            use_strain_jacobian=self.use_strain_jacobian,
            world_fixed_inertia=self.world_fixed_inertia,
            use_geometric_stiffness=self.use_geometric_stiffness,
            project_corot_hessian_spd=self.project_corot_hessian_spd,
            rho_inf=self.rho_inf,
            newton_max_iters=self.newton_max_iters,
            newton_tol=self.newton_tol,
        )

    def _mirror_python_attrs(self) -> None:
        assert self._py_solver is not None
        py = self._py_solver
        self.D = py.D
        self.rest = py.rest
        self.x = py.x
        self.v = py.v
        self.act_state = py.act_state
        self.act_target = py.act_target
        self.tendon_tensions = py.tendon_tensions
        self.joint_torques = py.joint_torques
        self.contact_state = py.contact_state
        self.last_site_normal = py.last_site_normal
        self.last_self_contact_energy = py.last_self_contact_energy
        self.failed = py.failed
        self.failed_mask = py.failed_mask
        self.last_contact_summary = None

    def _try_init_native(self) -> tuple[bool, str]:
        graph_str = graph_to_rust_ir_json(self.graph, world=self.world, dt=self.dt)
        cfg_dict = self._ffi_config_dict()
        cfg_str = json.dumps(cfg_dict, separators=(',', ':'))
        self.D = self.P + self.sparsity.n_beam_interior_nodes

        try:
            if self.solver_mode == 'rom':
                lib = self.ffi_info.cdll
                if self.ffi_info.library_path is None or lib is None or not hasattr(lib, 'fg_rom_world_create_from_json'):
                    return False, 'Loaded fg_ffi cdylib does not export fg_rom_world_create_from_json'
                self._rom_world = FlexGraphRsRomSolver.from_json(
                    graph_str,
                    config=cfg_str,
                    fit_samples=self.rom_fit_samples,
                    lib_path=self.ffi_info.library_path,
                )
                self._rom_batch = self._rom_world.make_batch(self.batch, num_threads=self.num_threads)
                self._native_mode = 'cdylib_rom_batch'
            elif self.ffi_info.mode == 'cdylib' and self.ffi_info.cdll is not None:
                lib = self.ffi_info.cdll
                if self.ffi_info.supports_batch_handle:
                    bs = FlexGraphRsBatchSolver.from_json(
                        graph_str,
                        batch_size=self.batch,
                        dt=self.dt,
                        num_threads=self.num_threads,
                        config=cfg_str,
                        cdll=lib,
                    )
                    if bs.num_bodies != self.P or bs.num_actuators != self.n_actuators or bs.total_nodes < self.P:
                        dims = (bs.num_bodies, bs.num_actuators, bs.total_nodes)
                        bs.close()
                        return (
                            False,
                            f'Rust FgBatchHandle dimension mismatch (rust nb={dims[0]}, na={dims[1]}, D={dims[2]} '
                            f'vs py P={self.P}, N_act={self.n_actuators})',
                        )
                    self.D = bs.total_nodes
                    self._batch_solver = bs
                    self._native_mode = 'cdylib_batch'
                elif self.ffi_info.supports_world_handle:
                    worlds: list[FlexGraphRsSolver] = []
                    try:
                        for _ in range(self.batch):
                            worlds.append(FlexGraphRsSolver.from_json(graph_str, config=cfg_str, cdll=lib))
                    except Exception:
                        for w in worlds:
                            w.close()
                        raise
                    info = worlds[0].info
                    if info.num_bodies != self.P or info.num_total_actuators != self.n_actuators:
                        for w in worlds:
                            w.close()
                        return False, 'Rust FgWorldHandle dimension mismatch'
                    self.D = info.total_nodes
                    self._world_solvers = worlds
                    self._native_mode = 'cdylib_world'
                else:
                    return False, 'Loaded cdylib supports neither FgBatchHandle nor FgWorldHandle'
            elif self.ffi_info.mode == 'pyo3' and self.ffi_info.pyo3_module is not None:
                mod = self.ffi_info.pyo3_module
                batch_cls = getattr(mod, 'FlexGraphBatchWorld', None)
                if batch_cls is not None:
                    self._pyo3_handles = [batch_cls.from_json(graph_str, cfg_str, self.dt, self.batch)]
                    self._native_mode = 'pyo3_batched'
                else:
                    world_cls = getattr(mod, 'FlexGraphWorld', None) or getattr(mod, 'RustWorld', None)
                    self._pyo3_handles = [world_cls.from_json(graph_str, cfg_str, self.dt) for _ in range(self.batch)]
                    self._native_mode = 'pyo3'
            else:
                return False, f'Unsupported FFI mode: {self.ffi_info.mode}'
        except Exception as exc:
            self.close()
            return False, f'Native fg_ffi world initialization failed: {exc}'

        self._np_poses = np.zeros((self.batch, self.D, 7), dtype=np.float64)
        self._np_vels = np.zeros((self.batch, self.D, 6), dtype=np.float64)
        self._np_act3 = np.zeros((self.batch, max(1, self.n_actuators), 3), dtype=np.float64)
        self._np_summary = np.zeros((self.batch, 7), dtype=np.float64)
        self._np_site_normals = np.zeros((self.batch, max(1, self.n_sites)), dtype=np.float64)
        self._np_failed_u8 = np.zeros((self.batch,), dtype=np.uint8)
        self._np_targets = np.zeros((self.batch, max(1, self.n_actuators)), dtype=np.float64)

        self.x = torch.zeros((self.batch, self.D, 7), device=self.device, dtype=self.dtype)
        self.x[..., 6] = 1.0
        self.v = torch.zeros((self.batch, self.D, 6), device=self.device, dtype=self.dtype)
        self.act_state = torch.zeros((self.batch, self.n_actuators), device=self.device, dtype=self.dtype)
        self.act_target = torch.zeros((self.batch, self.n_actuators), device=self.device, dtype=self.dtype)
        self.tendon_tensions = torch.zeros((self.batch, len(self.graph.tendons)), device=self.device, dtype=self.dtype)
        self.joint_torques = torch.zeros((self.batch, len(self.graph.joints)), device=self.device, dtype=self.dtype)
        self.contact_state = ContactState.zeros(self.batch, self.n_sites, self.device, self.dtype)
        self.last_site_normal = torch.zeros((self.batch, self.n_sites), device=self.device, dtype=self.dtype)
        self.last_self_contact_energy = torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
        self.last_contact_summary = (
            None
            if self._native_mode == 'cdylib_rom_batch'
            else torch.zeros((self.batch, 7), device=self.device, dtype=self.dtype)
        )
        self.failed = torch.zeros((), device=self.device, dtype=torch.bool)
        self.failed_mask = torch.zeros((self.batch,), device=self.device, dtype=torch.bool)

        self._sync_from_native(refresh_batch_snapshot=True)
        self.rest = self.x.clone()
        return True, ''

    def _pack_targets_for_slots(self, tgt_np: np.ndarray, *, legacy_order: bool = False) -> None:
        assert self._np_targets is not None
        if self.n_actuators == 0:
            return
        if legacy_order:
            for col, aid in enumerate(self._legacy_act_ids):
                if aid < tgt_np.shape[1] and col < self._np_targets.shape[1]:
                    self._np_targets[:, col] = tgt_np[:, aid]
        elif len(self._act_slots) == tgt_np.shape[1]:
            for slot, (aid, _, _) in enumerate(self._act_slots):
                if aid < tgt_np.shape[1] and slot < self._np_targets.shape[1]:
                    self._np_targets[:, slot] = tgt_np[:, aid]
        else:
            n_copy = min(self.n_actuators, tgt_np.shape[1])
            np.copyto(self._np_targets[:, :n_copy], tgt_np[:, :n_copy])

    def _unpack_act_slots(self, np_act3: np.ndarray, *, skip_tendon_tensions: bool = False) -> None:
        if self.n_actuators == 0:
            return
        pos_arr, loads = np_act3[:, :, 0], np_act3[:, :, 2]
        for slot, (aid, kind, data) in enumerate(self._act_slots):
            if slot >= pos_arr.shape[1]:
                break
            if aid < self.n_actuators:
                self.act_state[:, aid].copy_(torch.from_numpy(pos_arr[:, slot]).to(device=self.device, dtype=self.dtype))
            if not skip_tendon_tensions and kind == 'tendon' and data and self.tendon_tensions.numel() > 0:
                per_cord = loads[:, slot] / float(len(data))
                for tid in data:
                    if tid < self.tendon_tensions.shape[1]:
                        self.tendon_tensions[:, tid].copy_(torch.from_numpy(per_cord).to(device=self.device, dtype=self.dtype))
            elif kind == 'joint' and self.joint_torques.numel() > 0 and data < self.joint_torques.shape[1]:
                self.joint_torques[:, data].copy_(torch.from_numpy(loads[:, slot]).to(device=self.device, dtype=self.dtype))

    def _mark_native_failure(self, exc: Exception) -> None:
        self.failed_mask.fill_(True)
        self.failed.fill_(True)
        self.fallback_reason = str(exc)

    def _sync_from_native(self, *, refresh_batch_snapshot: bool = False) -> None:
        if self._native_mode == 'cdylib_rom_batch':
            if self._rom_batch is None:
                return
            if refresh_batch_snapshot:
                poses, vels, failed_u8 = self._rom_batch.step(dt=self.dt, substeps=0, actions=None)
            else:
                poses, vels, failed_u8 = self._rom_batch.poses, self._rom_batch.vels, self._rom_batch.failed
            self.x[:, : self.P].copy_(torch.from_numpy(poses[:, : self.P]).to(device=self.device, dtype=self.dtype))
            self.v[:, : self.P].copy_(torch.from_numpy(vels[:, : self.P]).to(device=self.device, dtype=self.dtype))
            try:
                tel = self._rom_batch.get_telemetry()
                sv, ten, yt = tel['servo'], tel['tension'].reshape(self.batch, -1), tel['yaw_torque']
                ya = None
                if self._joint_act_indices and hasattr(self._rom_batch, 'get_extra_telemetry'):
                    try:
                        extra = self._rom_batch.get_extra_telemetry()
                        ya = extra.get('yaw_angles')
                    except Exception:
                        ya = None
                sv_col = 0
                jt_col = 0
                for aid, kind, data in self._act_slots:
                    if kind == 'tendon':
                        if sv.size > 0 and sv_col < sv.shape[1] and aid < self.n_actuators:
                            self.act_state[:, aid].copy_(
                                torch.from_numpy(sv[:, sv_col]).to(device=self.device, dtype=self.dtype)
                            )
                        sv_col += 1
                    elif kind == 'joint':
                        if ya is not None and ya.size > 0 and jt_col < ya.shape[1] and aid < self.n_actuators:
                            self.act_state[:, aid].copy_(
                                torch.from_numpy(ya[:, jt_col]).to(device=self.device, dtype=self.dtype)
                            )
                        if yt.size > 0 and jt_col < yt.shape[1] and data < self.joint_torques.shape[1]:
                            self.joint_torques[:, data].copy_(
                                torch.from_numpy(yt[:, jt_col]).to(device=self.device, dtype=self.dtype)
                            )
                        jt_col += 1
                if ten.size > 0 and self.tendon_tensions.numel() > 0:
                    n_t = min(ten.shape[1], self.tendon_tensions.shape[1])
                    self.tendon_tensions[:, :n_t].copy_(torch.from_numpy(ten[:, :n_t]).to(device=self.device, dtype=self.dtype))
                sup = tel['support'].reshape(self.batch, -1)
                if sup.size > 0 and self.last_site_normal.numel() > 0:
                    n_s = min(sup.shape[1], self.n_sites)
                    self.last_site_normal[:, :n_s].copy_(torch.from_numpy(sup[:, :n_s]).to(device=self.device, dtype=self.dtype))
            except Exception:
                pass
            self.failed_mask.copy_(torch.from_numpy(failed_u8 != 0).to(device=self.device, dtype=torch.bool))
            self.failed.fill_(bool(self.failed_mask.any().item()) or (not bool(torch.isfinite(self.x[:, : self.P]).all().item())))
            return

        assert self._np_poses is not None and self._np_vels is not None
        assert self._np_act3 is not None and self._np_summary is not None and self._np_failed_u8 is not None

        if self._native_mode == 'cdylib_batch' and self._batch_solver is not None:
            bs = self._batch_solver
            try:
                if refresh_batch_snapshot:
                    bs.step(substeps=0, actions=None)
                bs.get_all_nodes_into(self._np_poses, self._np_vels)
            except RuntimeError as exc:
                self._mark_native_failure(exc)
                return
            self.x.copy_(torch.from_numpy(self._np_poses).to(device=self.device, dtype=self.dtype))
            self.v.copy_(torch.from_numpy(self._np_vels).to(device=self.device, dtype=self.dtype))
            self._unpack_act_slots(bs.act_state)
            if self.n_sites > 0 and self._np_site_normals is not None and bs.get_site_normals_into(self._np_site_normals[:, : self.n_sites]):
                self.last_site_normal.copy_(
                    torch.from_numpy(self._np_site_normals[:, : self.n_sites]).to(device=self.device, dtype=self.dtype)
                )
            assert self.last_contact_summary is not None
            self.last_contact_summary.copy_(torch.from_numpy(bs.contact_summary).to(device=self.device, dtype=self.dtype))
            self.failed_mask.copy_(torch.from_numpy(bs.failed != 0).to(device=self.device, dtype=torch.bool))
            self.failed.fill_(bool(self.failed_mask.any().item()) or (not bool(torch.isfinite(self.x).all().item())))
            return

        if self._native_mode == 'cdylib_world' and self._world_solvers:
            lib = self.ffi_info.cdll
            n_ten = len(self.graph.tendons)
            has_tptr = hasattr(lib, 'fg_world_tensions_ptr')
            has_nptr = hasattr(lib, 'fg_world_contact_normals_ptr')
            has_act = hasattr(lib, 'fg_world_get_act_state_into') and self.n_actuators > 0
            has_sum = hasattr(lib, 'fg_world_get_contact_summary_into')
            try:
                for b, ws in enumerate(self._world_solvers):
                    ws.get_state_into(self._np_poses[b], self._np_vels[b])
                    self._np_failed_u8[b] = 1 if ws.info.failed else 0
                    if has_act:
                        ws.get_act_state_into(self._np_act3[b, : self.n_actuators])
                    if has_sum:
                        ws.get_contact_summary_into(self._np_summary[b])
                    if has_tptr and n_ten > 0:
                        self.tendon_tensions[b].copy_(torch.from_numpy(np.array(ws.tensions, copy=False)).to(device=self.device, dtype=self.dtype))
                    if has_nptr and self.n_sites > 0:
                        self.last_site_normal[b].copy_(torch.from_numpy(np.array(ws.contact_normals, copy=False)).to(device=self.device, dtype=self.dtype))
            except RuntimeError as exc:
                self._mark_native_failure(exc)
                return
            if has_act:
                self._unpack_act_slots(self._np_act3, skip_tendon_tensions=bool(has_tptr and n_ten > 0))
            if has_sum and self.last_contact_summary is not None:
                self.last_contact_summary.copy_(torch.from_numpy(self._np_summary).to(device=self.device, dtype=self.dtype))
            self.x.copy_(torch.from_numpy(self._np_poses).to(device=self.device, dtype=self.dtype))
            self.v.copy_(torch.from_numpy(self._np_vels).to(device=self.device, dtype=self.dtype))
            self.failed_mask.copy_(torch.from_numpy(self._np_failed_u8 != 0).to(device=self.device, dtype=torch.bool))
            self.failed.fill_(bool(self.failed_mask.any().item()) or (not bool(torch.isfinite(self.x).all().item())))
            return

        if self._native_mode in ('pyo3_batched', 'pyo3') and self._pyo3_handles:
            for b, h in enumerate(self._pyo3_handles):
                if self._native_mode == 'pyo3_batched':
                    self._np_poses[:] = np.asarray(h.get_poses(), dtype=np.float64).reshape(self.batch, self.D, 7)
                    self._np_vels[:] = np.asarray(h.get_vels(), dtype=np.float64).reshape(self.batch, self.D, 6)
                else:
                    self._np_poses[b] = np.asarray(h.get_poses(), dtype=np.float64).reshape(self.D, 7)
                    self._np_vels[b] = np.asarray(h.get_vels(), dtype=np.float64).reshape(self.D, 6)
            self.x.copy_(torch.from_numpy(self._np_poses).to(device=self.device, dtype=self.dtype))
            self.v.copy_(torch.from_numpy(self._np_vels).to(device=self.device, dtype=self.dtype))
            self.failed.fill_(not bool(torch.isfinite(self.x).all().item()))

    def reset(self) -> None:
        if self._py_solver is not None:
            self._py_solver.reset()
            self._mirror_python_attrs()
            return
        self.act_target.zero_()
        self.failed_mask.zero_()
        self.failed.zero_()
        try:
            if self._native_mode == 'cdylib_rom_batch' and self._rom_batch is not None:
                self._rom_batch.reset_mask(None)
                self._sync_from_native(refresh_batch_snapshot=True)
            elif self._native_mode == 'cdylib_batch' and self._batch_solver is not None:
                self._batch_solver.reset_mask(None)
                self._sync_from_native(refresh_batch_snapshot=True)
            elif self._native_mode == 'cdylib_world' and self._world_solvers:
                for ws in self._world_solvers:
                    ws.reset()
                self.act_state.zero_()
                self._sync_from_native()
            elif self._native_mode in ('pyo3', 'pyo3_batched'):
                for h in self._pyo3_handles:
                    h.reset()
                self._sync_from_native()
        except RuntimeError as exc:
            self._mark_native_failure(exc)

    def reset_envs(self, env_mask: torch.Tensor) -> None:
        """Reset only the subset of batch environments where ``env_mask`` is True."""
        mask = env_mask.to(device=self.device, dtype=torch.bool)
        if not bool(mask.any().item()):
            return
        if bool(mask.all().item()):
            self.reset()
            return
        if self._py_solver is not None:
            self._py_solver.reset_envs(mask)
            self._mirror_python_attrs()
            return

        self.act_target[mask] = 0.0
        try:
            if self._native_mode == 'cdylib_rom_batch' and self._rom_batch is not None:
                self._rom_batch.reset_mask(mask.detach().cpu().numpy())
                self._sync_from_native(refresh_batch_snapshot=True)
            elif self._native_mode == 'cdylib_batch' and self._batch_solver is not None:
                self._batch_solver.reset_mask(mask.detach().cpu().numpy())
                self._sync_from_native(refresh_batch_snapshot=True)
            elif self._native_mode == 'cdylib_world' and self._world_solvers:
                for b in torch.where(mask)[0].cpu().tolist():
                    self._world_solvers[b].reset()
                self.act_state[mask] = 0.0
                self._sync_from_native()
            elif self._native_mode == 'pyo3_batched' and self._pyo3_handles:
                if hasattr(self._pyo3_handles[0], 'reset_envs'):
                    self._pyo3_handles[0].reset_envs(torch.where(mask)[0].cpu().tolist())
                self._sync_from_native()
            elif self._native_mode == 'pyo3':
                for b in torch.where(mask)[0].cpu().tolist():
                    self._pyo3_handles[b].reset()
                self._sync_from_native()
        except RuntimeError as exc:
            self._mark_native_failure(exc)

    def apply_domain_rand(
        self,
        env_mask: torch.Tensor | np.ndarray | list[bool],
        *,
        mass_scale: torch.Tensor | np.ndarray | list[float] | float | None = None,
        mu_scale: torch.Tensor | np.ndarray | list[float] | float | None = None,
        rolling_scale: torch.Tensor | np.ndarray | list[float] | float | None = None,
        clutch_drag: torch.Tensor | np.ndarray | list[float] | float | None = None,
        beam_stiffness_scale: torch.Tensor | np.ndarray | list[float] | float | None = None,
        tendon_stiffness_scale: torch.Tensor | np.ndarray | list[float] | float | None = None,
        tendon_slack_delta: torch.Tensor | np.ndarray | list[float] | float | None = None,
        joint_kp_scale: torch.Tensor | np.ndarray | list[float] | float | None = None,
        joint_kd_scale: torch.Tensor | np.ndarray | list[float] | float | None = None,
    ) -> None:
        """Apply per-environment domain randomization across Python, FFI full-order, and FFI ROM backends."""
        if self._py_solver is not None:
            self._py_solver.apply_domain_rand(
                env_mask,
                mass_scale=mass_scale,
                mu_scale=mu_scale,
                rolling_scale=rolling_scale,
                clutch_drag=clutch_drag,
                beam_stiffness_scale=beam_stiffness_scale,
                tendon_stiffness_scale=tendon_stiffness_scale,
                tendon_slack_delta=tendon_slack_delta,
                joint_kp_scale=joint_kp_scale,
                joint_kd_scale=joint_kd_scale,
            )
            self._mirror_python_attrs()
            return

        mask_np = (
            env_mask.detach().cpu().numpy().astype(bool, copy=False)
            if isinstance(env_mask, torch.Tensor)
            else np.asarray(env_mask, dtype=bool)
        ).reshape(-1)
        if mask_np.shape != (self.batch,):
            raise ValueError(f'env_mask shape {mask_np.shape} != {(self.batch,)}')
        if not bool(np.any(mask_np)):
            return

        n_sel = int(np.sum(mask_np))

        def _expand_1d(val: Any, default_fill: float) -> np.ndarray | None:
            if val is None:
                return None
            if isinstance(val, torch.Tensor):
                arr = val.detach().cpu().numpy().astype(np.float64, copy=False).reshape(-1)
            elif np.isscalar(val):
                return np.full((self.batch,), float(val), dtype=np.float64)
            else:
                arr = np.asarray(val, dtype=np.float64).reshape(-1)
            if arr.shape[0] == self.batch:
                return np.ascontiguousarray(arr, dtype=np.float64)
            if arr.shape[0] == n_sel:
                out = np.full((self.batch,), float(default_fill), dtype=np.float64)
                out[mask_np] = arr
                return out
            raise ValueError(f'DR array length {arr.shape[0]} matches neither batch {self.batch} nor masked {n_sel}')

        ms_np = _expand_1d(mass_scale, 1.0)
        mu_np = _expand_1d(mu_scale, 1.0)
        rl_np = _expand_1d(rolling_scale, 1.0)
        cd_np = _expand_1d(clutch_drag, 0.0)
        bs_np = _expand_1d(beam_stiffness_scale, 1.0)
        ts_np = _expand_1d(tendon_stiffness_scale, 1.0)
        sd_np = _expand_1d(tendon_slack_delta, 0.0)
        kp_np = _expand_1d(joint_kp_scale, 1.0)
        kd_np = _expand_1d(joint_kd_scale, 1.0)

        try:
            if self._native_mode == 'cdylib_batch' and self._batch_solver is not None:
                lib = getattr(self._batch_solver, '_lib', None) or self.ffi_info.cdll
                v2_fn = _rs_resolve_optional_v2(lib, 'fg_batch_set_env_params_v2')
                if v2_fn is not None and getattr(self._batch_solver, '_handle', None) is not None:
                    keepalive: list[np.ndarray] = []
                    m_u8 = np.ascontiguousarray(mask_np.astype(np.uint8, copy=False))
                    keepalive.append(m_u8)
                    rc = v2_fn(
                        ctypes.c_void_p(int(self._batch_solver._handle)),
                        m_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        _rs_opt_f64_ptr(ms_np, keepalive),
                        _rs_opt_f64_ptr(mu_np, keepalive),
                        _rs_opt_f64_ptr(rl_np, keepalive),
                        _rs_opt_f64_ptr(cd_np, keepalive),
                        _rs_opt_f64_ptr(bs_np, keepalive),
                        _rs_opt_f64_ptr(ts_np, keepalive),
                        _rs_opt_f64_ptr(sd_np, keepalive),
                        _rs_opt_f64_ptr(kp_np, keepalive),
                        _rs_opt_f64_ptr(kd_np, keepalive),
                    )
                    _rs_call_checked(lib, rc, 'fg_batch_set_env_params_v2')
                else:
                    self._batch_solver.set_env_params(
                        mask=mask_np,
                        mass_scale=ms_np,
                        mu_scale=mu_np,
                        rolling_scale=rl_np,
                        clutch_drag_nm=cd_np,
                    )
            elif self._native_mode == 'cdylib_world' and self._world_solvers:
                lib = self.ffi_info.cdll or getattr(self._world_solvers[0], '_lib', None)
                v2_fn = _rs_resolve_optional_v2(lib, 'fg_world_set_env_params_v2')
                for b in np.where(mask_np)[0].tolist():
                    ws = self._world_solvers[int(b)]
                    if v2_fn is not None and getattr(ws, '_handle', None) is not None:
                        rc = v2_fn(
                            ctypes.c_void_p(int(ws._handle)),
                            float(ms_np[b]) if ms_np is not None else -1.0,
                            float(mu_np[b]) if mu_np is not None else -1.0,
                            float(rl_np[b]) if rl_np is not None else -1.0,
                            float(cd_np[b]) if cd_np is not None else 0.0,
                            1 if cd_np is not None else 0,
                            float(bs_np[b]) if bs_np is not None else -1.0,
                            float(ts_np[b]) if ts_np is not None else -1.0,
                            float(sd_np[b]) if sd_np is not None else 0.0,
                            1 if sd_np is not None else 0,
                            float(kp_np[b]) if kp_np is not None else -1.0,
                            float(kd_np[b]) if kd_np is not None else -1.0,
                        )
                        _rs_call_checked(lib, rc, 'fg_world_set_env_params_v2')
                    else:
                        ws.set_env_params(
                            mass_scale=float(ms_np[b]) if ms_np is not None else None,
                            mu_scale=float(mu_np[b]) if mu_np is not None else None,
                            rolling_scale=float(rl_np[b]) if rl_np is not None else None,
                            clutch_drag_nm=float(cd_np[b]) if cd_np is not None else None,
                        )
            elif self._native_mode == 'cdylib_rom_batch' and self._rom_batch is not None:
                lib = getattr(self._rom_batch, '_lib', None) or self.ffi_info.cdll
                is_gen_fn = _rs_resolve_optional_v2(lib, 'fg_rom_batch_is_generic')
                rom_h = getattr(self._rom_batch, '_handle', None)
                if is_gen_fn is not None and rom_h is not None:
                    is_gen_rc = int(is_gen_fn(ctypes.c_void_p(int(rom_h))))
                    if is_gen_rc in (0, 1):
                        is_serpworm = (is_gen_rc == 0)
                    else:
                        is_serpworm = (not bool(getattr(self.graph, 'rom_groups', ()))) and (
                            self.graph.metadata.get('archetype') == 'serpworm'
                        )
                else:
                    is_serpworm = (not bool(getattr(self.graph, 'rom_groups', ()))) and (
                        self.graph.metadata.get('archetype') == 'serpworm'
                    )
                rom_v2_fn = _rs_resolve_optional_v2(lib, 'fg_rom_batch_set_env_params_v2')
                if rom_v2_fn is not None and rom_h is not None:
                    keepalive = []
                    m_u8 = np.ascontiguousarray(mask_np.astype(np.uint8, copy=False))
                    keepalive.append(m_u8)
                    rc = rom_v2_fn(
                        ctypes.c_void_p(int(rom_h)),
                        m_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        _rs_opt_f64_ptr(ms_np, keepalive),
                        _rs_opt_f64_ptr(mu_np, keepalive),
                        _rs_opt_f64_ptr(rl_np, keepalive),
                        _rs_opt_f64_ptr(cd_np, keepalive),
                        _rs_opt_f64_ptr(bs_np, keepalive),
                        _rs_opt_f64_ptr(ts_np, keepalive),
                        _rs_opt_f64_ptr(sd_np, keepalive),
                        _rs_opt_f64_ptr(kp_np, keepalive),
                        _rs_opt_f64_ptr(kd_np, keepalive),
                    )
                    _rs_call_checked(lib, rc, 'fg_rom_batch_set_env_params_v2')
                else:
                    if is_serpworm:
                        s0 = self.graph.contact_sites[0] if self.graph.contact_sites else None
                        base_mu = float(s0.mu_fwd) if s0 is not None else 0.80
                        base_roll = float(s0.rolling) if s0 is not None else 0.06
                        wmu = (base_mu * mu_np).reshape(self.batch, 1) if mu_np is not None else None
                        env_terrain = None
                        if rl_np is not None:
                            m0 = self.world.materials[0] if getattr(self.world, 'materials', None) else None
                            lat_r = float(s0.mu_lat) / max(base_mu, 1e-9) if s0 is not None else 1.0
                            env_terrain = np.zeros((self.batch, 5), dtype=np.float64)
                            env_terrain[:, 0] = base_roll * rl_np
                            env_terrain[:, 1] = float(m0.hc_k) if m0 is not None else 15000.0
                            env_terrain[:, 2] = float(m0.unload_ratio) if m0 is not None else 1.0
                            env_terrain[:, 3] = float(m0.rut_lat_k) if m0 is not None else 0.0
                            env_terrain[:, 4] = lat_r
                        env_dynamics = None
                        if cd_np is not None:
                            t0 = self.graph.tendons[0] if self.graph.tendons else None
                            j_act = next((j for j in self.graph.joints if j.actuator_idx >= 0), None)
                            env_dynamics = np.zeros((self.batch, 8), dtype=np.float64)
                            env_dynamics[:, 0] = float(s0.backlash_rad) if s0 is not None else 0.0
                            env_dynamics[:, 1] = float(s0.static_mu_ratio) if s0 is not None else 1.0
                            env_dynamics[:, 2] = float(s0.patch_radius_m) if s0 is not None else 0.0
                            env_dynamics[:, 3] = float(t0.capstan_mu_theta) if t0 is not None else 0.0
                            env_dynamics[:, 4] = float(t0.slack_m) if t0 is not None else 0.0
                            env_dynamics[:, 5] = float(j_act.tau_static_fric) if j_act is not None else 0.0
                            env_dynamics[:, 6] = float(t0.deadband_rad) if t0 is not None else 0.0
                            env_dynamics[:, 7] = cd_np
                    else:
                        wmu = mu_np.reshape(self.batch, 1) if mu_np is not None else None
                        env_terrain = None
                        if rl_np is not None:
                            env_terrain = np.zeros((self.batch, 5), dtype=np.float64)
                            env_terrain[:, 0] = rl_np
                        env_dynamics = None
                        if cd_np is not None:
                            env_dynamics = np.zeros((self.batch, 8), dtype=np.float64)
                            env_dynamics[:, 7] = cd_np
                    self._rom_batch.set_env_params(
                        mask=mask_np,
                        wheel_mu=wmu,
                        mass_scale=ms_np,
                        env_terrain=env_terrain,
                        env_dynamics=env_dynamics,
                    )
        except RuntimeError as exc:
            self._mark_native_failure(exc)

    def step(self, targets: torch.Tensor | None = None, steps: int = 1) -> None:
        if self._py_solver is not None:
            self._py_solver.step(targets, steps=steps)
            self._mirror_python_attrs()
            return

        if targets is not None:
            tgt = torch.as_tensor(targets, device=self.device, dtype=self.dtype)
            if tgt.ndim == 1:
                tgt = tgt[None].expand(self.batch, -1)
            self.act_target.copy_(tgt)

        assert self._np_targets is not None
        tgt_np = self.act_target.detach().cpu().numpy().astype(np.float64, copy=False)
        n_steps = int(steps)

        try:
            if self._native_mode == 'cdylib_rom_batch' and self._rom_batch is not None:
                self._pack_targets_for_slots(tgt_np, legacy_order=True)
                act_arg = self._np_targets[:, : self._rom_batch.num_actuators] if self._rom_batch.num_actuators > 0 else None
                self._rom_batch.step(dt=self.dt, substeps=n_steps, actions=act_arg)
                self._sync_from_native(refresh_batch_snapshot=False)
            elif self._native_mode == 'cdylib_batch' and self._batch_solver is not None:
                self._pack_targets_for_slots(tgt_np, legacy_order=False)
                act_arg = self._np_targets[:, : self.n_actuators] if self.n_actuators > 0 else None
                self._batch_solver.step(substeps=n_steps, actions=act_arg)
                self._sync_from_native(refresh_batch_snapshot=False)
            elif self._native_mode == 'cdylib_world' and self._world_solvers:
                use_by_id = hasattr(self.ffi_info.cdll, 'fg_world_set_targets_by_actuator_id')
                self._pack_targets_for_slots(tgt_np, legacy_order=not use_by_id)
                for b, ws in enumerate(self._world_solvers):
                    if self.n_actuators > 0:
                        row = self._np_targets[b, : self.n_actuators]
                        if use_by_id:
                            ws.set_targets_by_actuator_id(row)
                        else:
                            ws.set_targets(row)
                    ws.step(dt=self.dt, steps=n_steps)
                self._sync_from_native()
            elif self._native_mode == 'pyo3_batched' and self._pyo3_handles:
                self._pack_targets_for_slots(tgt_np, legacy_order=False)
                h = self._pyo3_handles[0]
                if hasattr(h, 'step_batch_into'):
                    h.step_batch_into(self._np_targets, self._np_poses, self._np_vels, self._np_act3, n_steps)
                else:
                    h.step_batch(self._np_targets, n_steps)
                self._sync_from_native()
            elif self._native_mode == 'pyo3':
                for b, h in enumerate(self._pyo3_handles):
                    h.step(tgt_np[b, : self.n_actuators].tolist(), n_steps)
                self._sync_from_native()
        except RuntimeError as exc:
            self._mark_native_failure(exc)

    def _ensure_single_diff_solver(self, *, force_rom: bool = False) -> Any:
        use_rom = force_rom or (self.solver_mode == 'rom')
        if use_rom and self._rom_world is not None:
            return self._rom_world
        if self._adj_world is not None and (not force_rom or isinstance(self._adj_world, FlexGraphRsRomSolver)):
            return self._adj_world
        if self._adj_world is not None:
            self._adj_world.close()
        g_json = graph_to_rust_ir_json(self.graph, world=self.world, dt=self.dt)
        c_cfg = self._ffi_config_dict()
        lib_path = self.ffi_info.library_path
        if use_rom:
            self._adj_world = FlexGraphRsRomSolver.from_json(
                g_json, config=c_cfg, fit_samples=self.rom_fit_samples, lib_path=lib_path
            )
        else:
            self._adj_world = FlexGraphRsSolver.from_json(g_json, config=c_cfg, lib_path=lib_path)
        return self._adj_world

    def adjoint_grad(
        self,
        controls: np.ndarray,
        target_poses: np.ndarray,
        *,
        dt: float | None = None,
        weight_pos: float = 1.0,
        weight_rot: float = 0.0,
        weight_ctrl: float = 0.0,
        params: list[dict[str, Any]] | str | None = None,
    ) -> Any:
        """Compute exact Rust IFT reverse-mode gradients for this graph (full or ROM)."""
        s = self._ensure_single_diff_solver()
        step_dt = self.dt if dt is None else float(dt)
        kw = dict(weight_pos=weight_pos, weight_rot=weight_rot, weight_ctrl=weight_ctrl)
        if isinstance(s, FlexGraphRsRomSolver):
            return s.adjoint_grad(controls, step_dt, target_poses, params=params, **kw)
        return s.adjoint_grad(controls, step_dt, target_poses, diff_params=params, **kw)

    def online_sysid(
        self,
        controls: np.ndarray,
        obs_poses: np.ndarray,
        params: list[dict[str, Any]] | str,
        *,
        dt: float | None = None,
        weight_pos: float = 5000.0,
        weight_rot: float = 20.0,
        max_iters: int = 40,
        lr: float = 0.08,
    ) -> dict[str, Any]:
        """Run online system identification on the ROM world associated with this graph."""
        rom_w = self._ensure_single_diff_solver(force_rom=True)
        return rom_w.online_sysid(
            controls,
            self.dt if dt is None else float(dt),
            obs_poses,
            params,
            weight_pos=weight_pos,
            weight_rot=weight_rot,
            max_iters=max_iters,
            lr=lr,
        )

    def get_diff_param(self, param_spec: dict[str, Any] | str) -> float:
        s = self._ensure_single_diff_solver()
        if isinstance(s, FlexGraphRsRomSolver):
            key = param_spec if isinstance(param_spec, str) else str(param_spec.get('kind', ''))
            return s.get_param(key)
        return s.get_diff_param(param_spec)

    def set_diff_param(self, param_spec: dict[str, Any] | str, value: float, clamp_bounds: bool = False) -> None:
        s = self._ensure_single_diff_solver()
        if isinstance(s, FlexGraphRsRomSolver):
            key = param_spec if isinstance(param_spec, str) else str(param_spec.get('kind', ''))
            s.set_param(key, float(value))
            return
        s.set_diff_param(param_spec, float(value), clamp_bounds=clamp_bounds)

    def close(self) -> None:
        for attr in ('_rom_batch', '_rom_world', '_adj_world', '_batch_solver'):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
                setattr(self, attr, None)
        for ws in getattr(self, '_world_solvers', ()):
            try:
                ws.close()
            except Exception:
                pass
        self._world_solvers = []
        self._pyo3_handles = []
        self._native_mode = 'none'

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


_FEATHERSTONE_ONLY_KWARGS: tuple[str, ...] = (
    'pgs_iters',
    'erp',
    'cfm',
    'speculative_margin',
    'max_contacts',
    'max_baumgarte_vel',
    'bvh',
)


def _is_auto_gpu_featherstone_eligible(graph: RigidFlexGraph, kwargs: dict[str, Any]) -> bool:
    """Return True when ``graph`` and solver options cleanly qualify for ``FeatherstoneGpuSolver``."""
    from flexgraph.featherstone import is_featherstone_compatible

    ok, _ = is_featherstone_compatible(graph)
    if not ok:
        return False
    # Require an articulated kinematic tree (at least 1 kinematic joint) so unjointed beam meshes stay on maximal-coord GPU.
    if not graph.joints:
        return False
    # Specialized ARPC contact modes (ratchet_wheel / anisotropic_scale) belong to FlexGraphGpuSolver.
    for site in graph.contact_sites:
        if str(getattr(site, 'contact_mode', 'isotropic_pad')).lower().strip() != 'isotropic_pad':
            return False
    if bool(kwargs.get('enable_self_contact', False)) or bool(kwargs.get('use_kelvin_normal', False)):
        return False
    return True


def create_solver(
    graph: RigidFlexGraph,
    world: ComposableSDFWorld | None = None,
    *,
    backend: str = 'auto',
    strict_rust: bool = False,
    lib_path: str | Path | None = None,
    **kwargs: Any,
) -> Any:
    """Factory returning ``GraphSchurSolver`` (``'python'``), ``FlexGraphGpuSolver`` (``'gpu_nvrtc'``), ``FeatherstoneGpuSolver`` (``'featherstone'`` / ``'auto_gpu'``), or ``RustGraphSolverBackend``."""
    b = str(backend).lower().strip()
    if b == 'python':
        solver_mode = str(kwargs.pop('solver_mode', 'full')).lower().strip()
        kwargs.pop('rom_fit_samples', None)
        kwargs.pop('use_cuda_graph', None)
        for k in _FEATHERSTONE_ONLY_KWARGS:
            kwargs.pop(k, None)
        if solver_mode != 'full':
            raise ValueError(f"solver_mode={solver_mode!r} requires Rust backend, not 'python'")
        return GraphSchurSolver(graph, world=world, **kwargs)
    if b in ('gpu_nvrtc', 'nvrtc', 'gpu'):
        from flexgraph.gpu_nvrtc import FlexGraphGpuSolver

        solver_mode = str(kwargs.pop('solver_mode', 'full')).lower().strip()
        kwargs.pop('rom_fit_samples', None)
        for k in _FEATHERSTONE_ONLY_KWARGS:
            kwargs.pop(k, None)
        if solver_mode != 'full':
            raise ValueError(f"solver_mode={solver_mode!r} requires Rust backend, not 'gpu_nvrtc'")
        return FlexGraphGpuSolver(graph, world=world, **kwargs)
    if b in ('featherstone', 'featherstone_gpu', 'fs_gpu'):
        from flexgraph.featherstone import FeatherstoneGpuSolver

        solver_mode = str(kwargs.pop('solver_mode', 'full')).lower().strip()
        kwargs.pop('rom_fit_samples', None)
        if solver_mode != 'full':
            raise ValueError(f"solver_mode={solver_mode!r} requires Rust backend, not 'featherstone'")
        return FeatherstoneGpuSolver(graph, world=world, **kwargs)
    if b in ('featherstone_ref', 'fs_ref'):
        from flexgraph.featherstone import FeatherstoneRefSolver

        solver_mode = str(kwargs.pop('solver_mode', 'full')).lower().strip()
        if solver_mode != 'full':
            raise ValueError(f"solver_mode={solver_mode!r} requires Rust backend, not 'featherstone_ref'")
        ref_allowed = (
            'dt',
            'pgs_iters',
            'erp',
            'cfm',
            'speculative_margin',
            'max_contacts',
            'max_baumgarte_vel',
            'device',
            'dtype',
        )
        ref_kw = {k: kwargs[k] for k in ref_allowed if k in kwargs}
        return FeatherstoneRefSolver(graph, world=world, **ref_kw)
    if b in ('auto_gpu', 'gpu_auto'):
        from flexgraph.featherstone import FeatherstoneGpuSolver, is_featherstone_gpu_available
        from flexgraph.gpu_nvrtc import FlexGraphGpuSolver, is_gpu_nvrtc_available

        solver_mode = str(kwargs.pop('solver_mode', 'full')).lower().strip()
        kwargs.pop('rom_fit_samples', None)
        if solver_mode != 'full':
            raise ValueError(f"solver_mode={solver_mode!r} requires Rust backend, not 'auto_gpu'")
        req_dev = str(kwargs.get('device', 'cuda')).lower().strip()
        if req_dev != 'cpu':
            if is_featherstone_gpu_available() and _is_auto_gpu_featherstone_eligible(graph, kwargs):
                return FeatherstoneGpuSolver(graph, world=world, **kwargs)
            if is_gpu_nvrtc_available():
                for k in _FEATHERSTONE_ONLY_KWARGS:
                    kwargs.pop(k, None)
                return FlexGraphGpuSolver(graph, world=world, **kwargs)
        kwargs.pop('use_cuda_graph', None)
        for k in _FEATHERSTONE_ONLY_KWARGS:
            kwargs.pop(k, None)
        return GraphSchurSolver(graph, world=world, **kwargs)
    kwargs.pop('use_cuda_graph', None)
    for k in _FEATHERSTONE_ONLY_KWARGS:
        kwargs.pop(k, None)
    return RustGraphSolverBackend(
        graph,
        world=world,
        backend=b,
        strict_rust=strict_rust,
        lib_path=lib_path,
        **kwargs,
    )


def benchmark_backend_parity(
    graph: RigidFlexGraph,
    world: ComposableSDFWorld | None = None,
    *,
    steps: int = 15,
    dt: float = 0.001,
    targets: torch.Tensor | None = None,
    batch: int = 1,
    lib_path: str | Path | None = None,
    use_kelvin_normal: bool = False,
    implicit_contact: bool = True,
) -> dict[str, Any]:
    """Benchmark Python ``GraphSchurSolver`` vs ``RustGraphSolverBackend`` and measure FP64 parity."""
    w = world if world is not None else ComposableSDFWorld(primitives=[HeightFieldSDF()])
    common_kw = dict(
        world=w,
        batch=batch,
        dt=dt,
        device='cpu',
        dtype=torch.float64,
        implicit_contact=implicit_contact,
        use_kelvin_normal=use_kelvin_normal,
    )
    py_sim = GraphSchurSolver(graph, **common_kw)
    rs_sim = RustGraphSolverBackend(graph, backend='auto', strict_rust=False, lib_path=lib_path, **common_kw)

    if targets is None:
        n_act = len(graph.actuators)
        lo = torch.tensor([a.min_cmd for a in graph.actuators], dtype=torch.float64)
        hi = torch.tensor([a.max_cmd for a in graph.actuators], dtype=torch.float64)
        tgt = (0.5 * (lo + hi) + 0.15 * (hi - lo))[None].expand(batch, n_act).contiguous()
    else:
        tgt = torch.as_tensor(targets, dtype=torch.float64)

    t0 = time.perf_counter()
    py_sim.step(tgt, steps=steps)
    py_s = max(time.perf_counter() - t0, 1e-9)

    t1 = time.perf_counter()
    rs_sim.step(tgt, steps=steps)
    rs_s = max(time.perf_counter() - t1, 1e-9)

    report = {
        'graph': graph.name,
        'route': py_sim.route,
        'steps': int(steps),
        'batch': int(batch),
        'dt': float(dt),
        'native_rust_available': rs_sim.active_backend == 'rust',
        'active_backend': rs_sim.active_backend,
        'fallback_reason': rs_sim.fallback_reason,
        'ffi': rs_sim.ffi_info.summary_dict(),
        'python_ms': round(py_s * 1000.0, 3),
        'backend_ms': round(rs_s * 1000.0, 3),
        'speedup_vs_python': round(py_s / rs_s, 3),
        'max_pos_err_m': float((py_sim.x[..., :3] - rs_sim.x[..., :3]).abs().max().item()),
        'max_vel_err': float((py_sim.v - rs_sim.v).abs().max().item()),
        'max_act_err': (
            float((py_sim.act_state - rs_sim.act_state).abs().max().item()) if py_sim.act_state.numel() > 0 else 0.0
        ),
        'python_failed': bool(py_sim.failed.item()),
        'backend_failed': bool(rs_sim.failed.item()),
    }
    rs_sim.close()
    return report


# ---------------------------------------------------------------------------
# Unified FlexGraph-RS v2 Single-World Factories (All 36/36 C-ABI Symbols)
# ---------------------------------------------------------------------------
def _require_rs_solver_and_lib(lib_path: str | Path | None = None, *, require_v2: bool = False) -> Path:
    ffi = load_flexgraph_ffi(lib_path=lib_path, prefer_pyo3=False)
    if not ffi.available or ffi.library_path is None:
        raise RuntimeError(f'Native fg_ffi library unavailable: {ffi.reason}')
    if require_v2 and not ffi.supports_v2:
        missing_v2 = [s for s in V2_C_ABI_SYMBOLS if s not in ffi.exported_symbols]
        raise RuntimeError(f'Loaded fg_ffi library does not export v2 symbols: {missing_v2}')
    return ffi.library_path


def create_world_from_ros_urdf(
    urdf_xml: str,
    config: dict[str, Any] | str | None = None,
    *,
    lib_path: str | Path | None = None,
) -> FlexGraphRsSolver:
    """Create a native FlexGraph-RS v2 world from standard ROS URDF XML."""
    return FlexGraphRsSolver.from_ros_urdf(urdf_xml, config=config, lib_path=_require_rs_solver_and_lib(lib_path, require_v2=True))


def create_world_from_mjcf(
    mjcf_xml: str,
    config: dict[str, Any] | str | None = None,
    *,
    lib_path: str | Path | None = None,
) -> FlexGraphRsSolver:
    """Create a native FlexGraph-RS v2 world from MuJoCo MJCF XML."""
    return FlexGraphRsSolver.from_mjcf(mjcf_xml, config=config, lib_path=_require_rs_solver_and_lib(lib_path, require_v2=True))


def create_world_with_corrugated_pipe_mesh(
    graph_or_json: RigidFlexGraph | str,
    config: dict[str, Any] | str | None = None,
    *,
    length: float = 1.0,
    r_mean: float = 0.08,
    corrugation_amp: float = 0.006,
    n_waves: float = 8.0,
    origin: tuple[float, float, float] = (0.15, 0.0, 0.08),
    dt: float = 0.001,
    lib_path: str | Path | None = None,
) -> FlexGraphRsSolver:
    """Mount a ``RigidFlexGraph`` or JSON IR inside a Parry3D corrugated pipe mesh."""
    resolved = _require_rs_solver_and_lib(lib_path, require_v2=True)
    g_json = graph_to_rust_ir_json(graph_or_json, dt=dt) if isinstance(graph_or_json, RigidFlexGraph) else str(graph_or_json)
    return FlexGraphRsSolver.with_corrugated_pipe_mesh(
        g_json,
        config=config,
        length=length,
        r_mean=r_mean,
        corrugation_amp=corrugation_amp,
        n_waves=n_waves,
        origin=origin,
        lib_path=resolved,
    )


def create_native_world(
    graph_or_archetype: RigidFlexGraph | str,
    world: ComposableSDFWorld | None = None,
    *,
    config: dict[str, Any] | str | None = None,
    dt: float = 0.001,
    lib_path: str | Path | None = None,
    **v2_cfg_kwargs: Any,
) -> FlexGraphRsSolver:
    """Create a native Rust ``FlexGraphRsSolver`` from a Python ``RigidFlexGraph`` or Rust archetype name."""
    resolved = _require_rs_solver_and_lib(lib_path, require_v2=False)
    cfg_payload: dict[str, Any] | str | None = config
    if cfg_payload is None and (world is not None or v2_cfg_kwargs):
        cfg_payload = world_to_ffi_config_dict(world, **v2_cfg_kwargs)
    if isinstance(graph_or_archetype, RigidFlexGraph):
        return FlexGraphRsSolver.from_json(
            graph_to_rust_ir_json(graph_or_archetype, world=world, dt=dt),
            config=cfg_payload,
            lib_path=resolved,
        )
    return FlexGraphRsSolver.from_archetype(str(graph_or_archetype), config=cfg_payload, lib_path=resolved)
