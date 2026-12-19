"""Typed Python ``ctypes`` bridge for migrated FlexGraph Wave 1-16 Rust C-ABI modules.

Covers both CPU/Rayon (`wave_abi.rs`) and zero-Python Rust NVRTC + CUDA Graph (`wave_gpu_abi.rs`)
exports from ``fg_ffi`` while reusing ``load_rust_core_ffi`` and helpers from
``flexgraph.rust_core`` without mutating unrelated symbols on ``rust_core``.
"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import threading
from typing import Any, Sequence

import numpy as np

from flexgraph.rust_core import (
    _current_torch_stream_ptr,
    _default_torch_lib_dirs,
    _f64_ptr,
    _last_error,
    _take_rust_json_str,
    load_rust_core_ffi,
    tree_to_rust_json,
)

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]

__all__ = [
    'FgCosseratRodGpuStepParams',
    'FgTerramechGpuStepParams',
    'FgVbdTetGpuStepParams',
    'FgWaveCcdCapsuleBoxParams',
    'FgWaveCcdCapsulePlaneParams',
    'FgWaveCcdCapsuleSphereParams',
    'FgWaveCcdSphereBoxParams',
    'FgWaveCcdSphereMeshParams',
    'FgWaveCcdSpherePairParams',
    'FgWaveCcdSpherePlaneParams',
    'FgWaveCcdSphereSdfParams',
    'RustCosseratRodSolver',
    'RustDfsphSolver',
    'RustGridHeightField',
    'RustTerramechTerrain',
    'RustVbdTetSolver',
    'RustWaveGpuCcd',
    'RustWaveGpuCosserat',
    'RustWaveGpuTerramech',
    'RustWaveGpuVbd',
    'ccd_solve_batch_rust',
    'ccd_sphere_plane_rust',
    'ccd_sphere_sphere_rust',
    'control_body_jacobian_rust',
    'control_diff_ik_batch_rust',
    'control_osc_torque_rust',
    'control_rnea_rust',
    'ft_eval_batch_rust',
    'imu_eval_batch_rust',
    'is_rust_wave_available',
    'is_rust_wave_gpu_available',
    'mpm_cuda_source_rust',
    'mpm_eval_stress_batch_rust',
    'muscle_curves_rust',
    'muscle_dynamics_rust',
    'muscle_step_batch_rust',
    'parse_mjcf_extensions_rust',
    'probe_wave_gpu_compile_rust',
    'sensor_bank_eval_rust',
]


# ============================================================================
# #[repr(C)] GPU Parameter Blocks (exact match to wave_gpu_abi.rs)
# ============================================================================


class FgTerramechGpuStepParams(ctypes.Structure):
    """Exact C-ABI mirror of ``fg_solver::FgTerramechGpuStepParams`` (440 B, align 8)."""

    _fields_ = [
        ('batch', ctypes.c_int32),
        ('m_contacts', ctypes.c_int32),
        ('nx', ctypes.c_int32),
        ('ny', ctypes.c_int32),
        ('base_batched', ctypes.c_int32),
        ('update_terrain', ctypes.c_int32),
        ('has_r_arr', ctypes.c_int32),
        ('r_batched', ctypes.c_int32),
        ('has_w_arr', ctypes.c_int32),
        ('w_batched', ctypes.c_int32),
        ('has_mu_arr', ctypes.c_int32),
        ('mu_batched', ctypes.c_int32),
        ('has_fwd', ctypes.c_int32),
        ('erodible_base', ctypes.c_int32),
        ('avalanche_iters', ctypes.c_int32),
        ('_pad', ctypes.c_int32),
        ('x0', ctypes.c_double),
        ('x1', ctypes.c_double),
        ('y0', ctypes.c_double),
        ('y1', ctypes.c_double),
        ('dx', ctypes.c_double),
        ('dy', ctypes.c_double),
        ('dt', ctypes.c_double),
        ('r_scalar', ctypes.c_double),
        ('w_scalar', ctypes.c_double),
        ('k_c', ctypes.c_double),
        ('k_phi', ctypes.c_double),
        ('n_exp', ctypes.c_double),
        ('k_unload', ctypes.c_double),
        ('k_slip_sink', ctypes.c_double),
        ('cohesion_pa', ctypes.c_double),
        ('tan_phi', ctypes.c_double),
        ('k_shear_m', ctypes.c_double),
        ('mu_fwd', ctypes.c_double),
        ('mu_rev', ctypes.c_double),
        ('mu_lat', ctypes.c_double),
        ('k_bulldoze', ctypes.c_double),
        ('damping_ns_m3', ctypes.c_double),
        ('rim_fraction', ctypes.c_double),
        ('rho_soil', ctypes.c_double),
        ('gravity', ctypes.c_double),
        ('rankine_kp', ctypes.c_double),
        ('max_rut_depth', ctypes.c_double),
        ('j_decay_hz', ctypes.c_double),
        ('v_stick', ctypes.c_double),
        ('slump_rate', ctypes.c_double),
        ('base_h', ctypes.c_uint64),
        ('pos_w', ctypes.c_uint64),
        ('vel_w', ctypes.c_uint64),
        ('fwd_w', ctypes.c_uint64),
        ('r_arr', ctypes.c_uint64),
        ('w_arr', ctypes.c_uint64),
        ('mu_arr', ctypes.c_uint64),
        ('rut_grid', ctypes.c_uint64),
        ('rim_grid', ctypes.c_uint64),
        ('slip_j', ctypes.c_uint64),
        ('out_force', ctypes.c_uint64),
        ('out_normal', ctypes.c_uint64),
        ('out_pen', ctypes.c_uint64),
        ('out_sink', ctypes.c_uint64),
        ('out_fn', ctypes.c_uint64),
        ('out_tau', ctypes.c_uint64),
        ('out_active', ctypes.c_uint64),
    ]


class FgVbdTetGpuStepParams(ctypes.Structure):
    """Exact C-ABI mirror of ``fg_solver::FgVbdTetGpuStepParams`` (304 B, align 8)."""

    _fields_ = [
        ('batch', ctypes.c_int32),
        ('n_verts', ctypes.c_int32),
        ('n_colors', ctypes.c_int32),
        ('max_color_count', ctypes.c_int32),
        ('n_sub', ctypes.c_int32),
        ('vbd_iters', ctypes.c_int32),
        ('has_pins', ctypes.c_int32),
        ('has_ext_f', ctypes.c_int32),
        ('use_cheb', ctypes.c_int32),
        ('_pad', ctypes.c_int32),
        ('dt_sub', ctypes.c_double),
        ('gx', ctypes.c_double),
        ('gy', ctypes.c_double),
        ('gz', ctypes.c_double),
        ('rayleigh_alpha', ctypes.c_double),
        ('max_speed', ctypes.c_double),
        ('mu', ctypes.c_double),
        ('lam_snh', ctypes.c_double),
        ('alpha_snh', ctypes.c_double),
        ('kelvin_beta', ctypes.c_double),
        ('sdf_k', ctypes.c_double),
        ('sdf_c', ctypes.c_double),
        ('sdf_mu', ctypes.c_double),
        ('vertex_radius', ctypes.c_double),
        ('vbd_cheb_rho', ctypes.c_double),
        ('v_color_offsets', ctypes.c_uint64),
        ('v_color_ids', ctypes.c_uint64),
        ('v2t_ptr', ctypes.c_uint64),
        ('v2t_tet', ctypes.c_uint64),
        ('v2t_loc', ctypes.c_uint64),
        ('tets', ctypes.c_uint64),
        ('bm', ctypes.c_uint64),
        ('v0', ctypes.c_uint64),
        ('m_v', ctypes.c_uint64),
        ('pin_mask', ctypes.c_uint64),
        ('pin_pos', ctypes.c_uint64),
        ('ext_f', ctypes.c_uint64),
        ('sdf_buf', ctypes.c_uint64),
        ('x_prev_glb', ctypes.c_uint64),
        ('x_tilde_glb', ctypes.c_uint64),
        ('x_cheb_glb', ctypes.c_uint64),
        ('x', ctypes.c_uint64),
        ('v', ctypes.c_uint64),
    ]


class FgCosseratRodGpuStepParams(ctypes.Structure):
    """Exact C-ABI mirror of ``fg_solver::FgCosseratRodGpuStepParams`` (304 B, align 8)."""

    _fields_ = [
        ('batch', ctypes.c_int32),
        ('n_nodes', ctypes.c_int32),
        ('n_elems', ctypes.c_int32),
        ('n_joints', ctypes.c_int32),
        ('n_sub', ctypes.c_int32),
        ('xpbd_iters', ctypes.c_int32),
        ('has_node_pins', ctypes.c_int32),
        ('has_elem_pins', ctypes.c_int32),
        ('has_ext_f', ctypes.c_int32),
        ('has_ext_tau', ctypes.c_int32),
        ('dt_sub', ctypes.c_double),
        ('gx', ctypes.c_double),
        ('gy', ctypes.c_double),
        ('gz', ctypes.c_double),
        ('rayleigh_alpha', ctypes.c_double),
        ('ang_damping', ctypes.c_double),
        ('max_speed', ctypes.c_double),
        ('max_ang_speed', ctypes.c_double),
        ('ea', ctypes.c_double),
        ('ga', ctypes.c_double),
        ('strain_damping', ctypes.c_double),
        ('ei_x', ctypes.c_double),
        ('ei_y', ctypes.c_double),
        ('gj_t', ctypes.c_double),
        ('bend_damping', ctypes.c_double),
        ('xpbd_omega', ctypes.c_double),
        ('radius', ctypes.c_double),
        ('sdf_mu', ctypes.c_double),
        ('rest_len', ctypes.c_uint64),
        ('rest_phi', ctypes.c_uint64),
        ('inv_m_node', ctypes.c_uint64),
        ('inv_i_elem', ctypes.c_uint64),
        ('node_pin_mask', ctypes.c_uint64),
        ('node_pin_pos', ctypes.c_uint64),
        ('elem_pin_mask', ctypes.c_uint64),
        ('elem_pin_quat', ctypes.c_uint64),
        ('ext_f', ctypes.c_uint64),
        ('ext_tau', ctypes.c_uint64),
        ('sdf_buf', ctypes.c_uint64),
        ('x', ctypes.c_uint64),
        ('v', ctypes.c_uint64),
        ('u', ctypes.c_uint64),
        ('w', ctypes.c_uint64),
    ]


class FgWaveCcdSpherePairParams(ctypes.Structure):
    """Exact C-ABI mirror of ``FgWaveCcdSpherePairParams`` (104 B, align 8)."""

    _fields_ = [
        ('n', ctypes.c_int32),
        ('_pad', ctypes.c_int32),
        ('ra_scalar', ctypes.c_double),
        ('rb_scalar', ctypes.c_double),
        ('a0', ctypes.c_uint64),
        ('a1', ctypes.c_uint64),
        ('ra_buf', ctypes.c_uint64),
        ('b0', ctypes.c_uint64),
        ('b1', ctypes.c_uint64),
        ('rb_buf', ctypes.c_uint64),
        ('out_hit', ctypes.c_uint64),
        ('out_toi', ctypes.c_uint64),
        ('out_pt', ctypes.c_uint64),
        ('out_n', ctypes.c_uint64),
    ]


class FgWaveCcdSpherePlaneParams(ctypes.Structure):
    """Exact C-ABI mirror of ``FgWaveCcdSpherePlaneParams`` (104 B, align 8)."""

    _fields_ = [
        ('n', ctypes.c_int32),
        ('_pad', ctypes.c_int32),
        ('r_scalar', ctypes.c_double),
        ('plane_normal', ctypes.c_double * 3),
        ('plane_offset', ctypes.c_double),
        ('a0', ctypes.c_uint64),
        ('a1', ctypes.c_uint64),
        ('r_buf', ctypes.c_uint64),
        ('out_hit', ctypes.c_uint64),
        ('out_toi', ctypes.c_uint64),
        ('out_pt', ctypes.c_uint64),
        ('out_n', ctypes.c_uint64),
    ]


class FgWaveCcdSphereBoxParams(ctypes.Structure):
    """Exact C-ABI mirror of ``FgWaveCcdSphereBoxParams`` (144 B, align 8)."""

    _fields_ = [
        ('n', ctypes.c_int32),
        ('max_steps', ctypes.c_int32),
        ('q_wxyz', ctypes.c_int32),
        ('_pad', ctypes.c_int32),
        ('r_scalar', ctypes.c_double),
        ('h_scalar', ctypes.c_double * 3),
        ('s0', ctypes.c_uint64),
        ('s1', ctypes.c_uint64),
        ('r_buf', ctypes.c_uint64),
        ('bx0', ctypes.c_uint64),
        ('bq0', ctypes.c_uint64),
        ('bx1', ctypes.c_uint64),
        ('bq1', ctypes.c_uint64),
        ('h_buf', ctypes.c_uint64),
        ('out_hit', ctypes.c_uint64),
        ('out_toi', ctypes.c_uint64),
        ('out_pt', ctypes.c_uint64),
        ('out_n', ctypes.c_uint64),
    ]


class FgWaveCcdCapsulePlaneParams(ctypes.Structure):
    """Exact C-ABI mirror of ``FgWaveCcdCapsulePlaneParams`` (120 B, align 8)."""

    _fields_ = [
        ('n', ctypes.c_int32),
        ('_pad', ctypes.c_int32),
        ('r_scalar', ctypes.c_double),
        ('plane_normal', ctypes.c_double * 3),
        ('plane_offset', ctypes.c_double),
        ('a0', ctypes.c_uint64),
        ('b0', ctypes.c_uint64),
        ('a1', ctypes.c_uint64),
        ('b1', ctypes.c_uint64),
        ('r_buf', ctypes.c_uint64),
        ('out_hit', ctypes.c_uint64),
        ('out_toi', ctypes.c_uint64),
        ('out_pt', ctypes.c_uint64),
        ('out_n', ctypes.c_uint64),
    ]


class FgWaveCcdCapsuleSphereParams(ctypes.Structure):
    """Exact C-ABI mirror of ``FgWaveCcdCapsuleSphereParams`` (120 B, align 8)."""

    _fields_ = [
        ('n', ctypes.c_int32),
        ('max_steps', ctypes.c_int32),
        ('rcap_scalar', ctypes.c_double),
        ('rsph_scalar', ctypes.c_double),
        ('a0', ctypes.c_uint64),
        ('b0', ctypes.c_uint64),
        ('a1', ctypes.c_uint64),
        ('b1', ctypes.c_uint64),
        ('rcap_buf', ctypes.c_uint64),
        ('s0', ctypes.c_uint64),
        ('s1', ctypes.c_uint64),
        ('rsph_buf', ctypes.c_uint64),
        ('out_hit', ctypes.c_uint64),
        ('out_toi', ctypes.c_uint64),
        ('out_pt', ctypes.c_uint64),
        ('out_n', ctypes.c_uint64),
    ]


class FgWaveCcdCapsuleBoxParams(ctypes.Structure):
    """Exact C-ABI mirror of ``FgWaveCcdCapsuleBoxParams`` (160 B, align 8)."""

    _fields_ = [
        ('n', ctypes.c_int32),
        ('max_steps', ctypes.c_int32),
        ('q_wxyz', ctypes.c_int32),
        ('_pad', ctypes.c_int32),
        ('r_scalar', ctypes.c_double),
        ('h_scalar', ctypes.c_double * 3),
        ('a0', ctypes.c_uint64),
        ('b0', ctypes.c_uint64),
        ('a1', ctypes.c_uint64),
        ('b1', ctypes.c_uint64),
        ('r_buf', ctypes.c_uint64),
        ('bx0', ctypes.c_uint64),
        ('bq0', ctypes.c_uint64),
        ('bx1', ctypes.c_uint64),
        ('bq1', ctypes.c_uint64),
        ('h_buf', ctypes.c_uint64),
        ('out_hit', ctypes.c_uint64),
        ('out_toi', ctypes.c_uint64),
        ('out_pt', ctypes.c_uint64),
        ('out_n', ctypes.c_uint64),
    ]


class FgWaveCcdSphereMeshParams(ctypes.Structure):
    """Exact C-ABI mirror of ``FgWaveCcdSphereMeshParams`` (88 B, align 8)."""

    _fields_ = [
        ('n', ctypes.c_int32),
        ('_pad', ctypes.c_int32),
        ('r_scalar', ctypes.c_double),
        ('x0', ctypes.c_uint64),
        ('x1', ctypes.c_uint64),
        ('r_buf', ctypes.c_uint64),
        ('bvh_nodes', ctypes.c_uint64),
        ('bvh_tris', ctypes.c_uint64),
        ('out_hit', ctypes.c_uint64),
        ('out_toi', ctypes.c_uint64),
        ('out_pt', ctypes.c_uint64),
        ('out_n', ctypes.c_uint64),
    ]


class FgWaveCcdSphereSdfParams(ctypes.Structure):
    """Exact C-ABI mirror of ``FgWaveCcdSphereSdfParams`` (88 B, align 8)."""

    _fields_ = [
        ('n', ctypes.c_int32),
        ('max_steps', ctypes.c_int32),
        ('step_scale', ctypes.c_double),
        ('r_scalar', ctypes.c_double),
        ('x0', ctypes.c_uint64),
        ('x1', ctypes.c_uint64),
        ('r_buf', ctypes.c_uint64),
        ('sdf_buf', ctypes.c_uint64),
        ('out_hit', ctypes.c_uint64),
        ('out_toi', ctypes.c_uint64),
        ('out_pt', ctypes.c_uint64),
        ('out_n', ctypes.c_uint64),
    ]


assert ctypes.sizeof(FgTerramechGpuStepParams) == 440
assert ctypes.alignment(FgTerramechGpuStepParams) == 8
assert ctypes.sizeof(FgVbdTetGpuStepParams) == 304
assert ctypes.alignment(FgVbdTetGpuStepParams) == 8
assert ctypes.sizeof(FgCosseratRodGpuStepParams) == 304
assert ctypes.alignment(FgCosseratRodGpuStepParams) == 8
assert ctypes.sizeof(FgWaveCcdSpherePairParams) == 104
assert ctypes.alignment(FgWaveCcdSpherePairParams) == 8
assert ctypes.sizeof(FgWaveCcdSpherePlaneParams) == 104
assert ctypes.alignment(FgWaveCcdSpherePlaneParams) == 8
assert ctypes.sizeof(FgWaveCcdSphereBoxParams) == 144
assert ctypes.alignment(FgWaveCcdSphereBoxParams) == 8
assert ctypes.sizeof(FgWaveCcdCapsulePlaneParams) == 120
assert ctypes.alignment(FgWaveCcdCapsulePlaneParams) == 8
assert ctypes.sizeof(FgWaveCcdCapsuleSphereParams) == 120
assert ctypes.alignment(FgWaveCcdCapsuleSphereParams) == 8
assert ctypes.sizeof(FgWaveCcdCapsuleBoxParams) == 160
assert ctypes.alignment(FgWaveCcdCapsuleBoxParams) == 8
assert ctypes.sizeof(FgWaveCcdSphereMeshParams) == 88
assert ctypes.alignment(FgWaveCcdSphereMeshParams) == 8
assert ctypes.sizeof(FgWaveCcdSphereSdfParams) == 88
assert ctypes.alignment(FgWaveCcdSphereSdfParams) == 8


# ============================================================================
# Per-library Symbol Binding Cache (never mutates rust_core attributes)
# ============================================================================


class _WaveFns:
    """Bound ``ctypes`` entry points for Wave 1-16 symbols on a specific ``CDLL`` instance."""

    def __init__(self, lib: ctypes.CDLL) -> None:
        self.lib = lib
        c_void_p = ctypes.c_void_p
        c_char_p = ctypes.c_char_p
        c_int = ctypes.c_int
        c_uint8 = ctypes.c_uint8
        c_uint32 = ctypes.c_uint32
        c_size_t = ctypes.c_size_t
        c_double = ctypes.c_double
        p_double = ctypes.POINTER(c_double)
        p_uint8 = ctypes.POINTER(c_uint8)
        p_int32 = ctypes.POINTER(ctypes.c_int32)
        p_size_t = ctypes.POINTER(c_size_t)

        def bind(name: str, argtypes: list[Any], restype: Any) -> Any:
            fn = getattr(lib, name, None)
            if fn is None:
                return None
            fn.argtypes = argtypes
            fn.restype = restype
            return fn

        # MJCF extensions
        self.mjcf_parse_extensions_json = bind('fg_mjcf_parse_extensions_json', [c_char_p], c_void_p)

        # Hill-type muscle
        self.muscle_curves = bind(
            'fg_muscle_curves',
            [c_double, c_double, c_double, c_double, c_double, c_double, p_double],
            c_int,
        )
        self.muscle_dynamics_eval = bind(
            'fg_muscle_dynamics_eval',
            [c_double, c_double, c_double, c_double, c_double, p_double],
            c_int,
        )
        self.muscle_step_batch = bind(
            'fg_muscle_step_batch',
            [c_char_p, c_size_t, c_double, p_double, p_double, p_double, p_double, p_double],
            c_int,
        )

        # MPM multi-material
        self.mpm_cuda_source_utf8 = bind('fg_mpm_cuda_source_utf8', [], c_void_p)
        self.mpm_eval_stress_batch = bind(
            'fg_mpm_eval_stress_batch',
            [c_char_p, c_size_t, p_double, p_double, p_double, p_double, p_double, p_double],
            c_int,
        )

        # CCD / TOI
        self.ccd_sphere_plane_toi = bind(
            'fg_ccd_sphere_plane_toi',
            [p_double, p_double, c_double, p_double, c_double, p_double],
            c_int,
        )
        self.ccd_sphere_sphere_toi = bind(
            'fg_ccd_sphere_sphere_toi',
            [p_double, p_double, c_double, p_double, p_double, c_double, p_double],
            c_int,
        )
        self.ccd_solve_batch_json = bind('fg_ccd_solve_batch_json', [c_char_p], c_void_p)

        # GridHeightFieldSdf
        self.grid_hf_create_json = bind('fg_grid_hf_create_json', [c_char_p], c_void_p)
        self.grid_hf_sample_batch = bind(
            'fg_grid_hf_sample_batch',
            [c_void_p, p_double, c_size_t, p_double, p_double],
            c_int,
        )
        self.grid_hf_free = bind('fg_grid_hf_free', [c_void_p], None)

        # Control (RNEA, CRBA, Jacobian, Diff-IK, OSC)
        self.control_rnea_json = bind('fg_control_rnea_json', [c_char_p, c_char_p], c_void_p)
        self.control_body_jacobian_json = bind(
            'fg_control_body_jacobian_json', [c_char_p, c_char_p], c_void_p
        )
        self.control_diff_ik_batch_json = bind(
            'fg_control_diff_ik_batch_json', [c_char_p, c_char_p], c_void_p
        )
        self.control_osc_torque_json = bind(
            'fg_control_osc_torque_json', [c_char_p, c_char_p], c_void_p
        )

        # Sensors (IMU, FT, MjcfSensorBank)
        self.imu_eval_batch_json = bind('fg_imu_eval_batch_json', [c_char_p], c_void_p)
        self.ft_eval_batch_json = bind('fg_ft_eval_batch_json', [c_char_p], c_void_p)
        self.sensor_bank_eval_json = bind(
            'fg_sensor_bank_eval_json', [c_char_p, c_char_p], c_void_p
        )

        # Terramechanics CPU
        self.terramech_presets_json = bind('fg_terramech_presets_json', [], c_void_p)
        self.terramech_create = bind('fg_terramech_create', [c_char_p, p_double, c_size_t], c_void_p)
        self.terramech_step_contacts = bind(
            'fg_terramech_step_contacts',
            [c_void_p, p_double, c_size_t, c_double, c_uint32, c_size_t, p_double],
            c_int,
        )
        self.terramech_step_batched = bind(
            'fg_terramech_step_batched',
            [c_void_p, p_double, c_size_t, c_size_t, c_double, c_uint32, c_size_t, p_double],
            c_int,
        )
        self.terramech_reset_envs = bind('fg_terramech_reset_envs', [c_void_p, p_uint8, c_size_t], c_int)
        self.terramech_get_heights = bind(
            'fg_terramech_get_heights', [c_void_p, c_size_t, p_double, p_double, p_double], c_int
        )
        self.terramech_sample = bind(
            'fg_terramech_sample', [c_void_p, c_size_t, c_double, c_double, p_double], c_int
        )
        self.terramech_fit_from_mpm_json = bind('fg_terramech_fit_from_mpm_json', [c_char_p], c_void_p)
        self.terramech_free = bind('fg_terramech_free', [c_void_p], None)

        # VBD Tet FEM CPU
        self.vbd_create_box = bind(
            'fg_vbd_create_box',
            [c_size_t, c_size_t, c_size_t, p_double, p_double, c_char_p],
            c_void_p,
        )
        self.vbd_step = bind('fg_vbd_step', [c_void_p, c_double, c_size_t, p_double], c_int)
        self.vbd_get_positions = bind('fg_vbd_get_positions', [c_void_p, p_double, c_size_t], c_int)
        self.vbd_metrics = bind('fg_vbd_metrics', [c_void_p, p_double], c_int)
        self.vbd_free = bind('fg_vbd_free', [c_void_p], None)

        # DFSPH Fluid CPU
        self.dfsph_create_json = bind('fg_dfsph_create_json', [c_char_p], c_void_p)
        self.dfsph_step = bind('fg_dfsph_step', [c_void_p, c_double, c_size_t, c_uint32], c_int)
        self.dfsph_get_positions = bind('fg_dfsph_get_positions', [c_void_p, p_double, c_size_t], c_int)
        self.dfsph_count = bind('fg_dfsph_count', [c_void_p], c_size_t)
        self.dfsph_free = bind('fg_dfsph_free', [c_void_p], None)

        # Cosserat Elastic Rod CPU
        self.cosserat_create_straight = bind(
            'fg_cosserat_create_straight',
            [c_size_t, c_double, p_double, p_double, c_double, c_uint32, c_char_p],
            c_void_p,
        )
        self.cosserat_step = bind(
            'fg_cosserat_step', [c_void_p, c_double, c_size_t, p_double, p_double], c_int
        )
        self.cosserat_get_state = bind(
            'fg_cosserat_get_state', [c_void_p, p_double, c_size_t, p_double, c_size_t], c_int
        )
        self.cosserat_free = bind('fg_cosserat_free', [c_void_p], None)

        # GPU probe + wavegpu execution engines
        self.wave_gpu_compile_probe = bind(
            'fg_wave_gpu_compile_probe', [c_uint32, c_int, c_char_p], c_int
        )

        self.wavegpu_ccd_create = bind('fg_wavegpu_ccd_create', [c_uint32, c_int, c_char_p], c_void_p)
        self.wavegpu_ccd_solve_sphere_pair = bind(
            'fg_wavegpu_ccd_solve_sphere_pair',
            [c_void_p, ctypes.POINTER(FgWaveCcdSpherePairParams), c_void_p],
            c_int,
        )
        self.wavegpu_ccd_solve_sphere_plane = bind(
            'fg_wavegpu_ccd_solve_sphere_plane',
            [c_void_p, ctypes.POINTER(FgWaveCcdSpherePlaneParams), c_void_p],
            c_int,
        )
        self.wavegpu_ccd_solve_sphere_box = bind(
            'fg_wavegpu_ccd_solve_sphere_box',
            [c_void_p, ctypes.POINTER(FgWaveCcdSphereBoxParams), c_void_p],
            c_int,
        )
        self.wavegpu_ccd_solve_capsule_plane = bind(
            'fg_wavegpu_ccd_solve_capsule_plane',
            [c_void_p, ctypes.POINTER(FgWaveCcdCapsulePlaneParams), c_void_p],
            c_int,
        )
        self.wavegpu_ccd_solve_capsule_sphere = bind(
            'fg_wavegpu_ccd_solve_capsule_sphere',
            [c_void_p, ctypes.POINTER(FgWaveCcdCapsuleSphereParams), c_void_p],
            c_int,
        )
        self.wavegpu_ccd_solve_capsule_box = bind(
            'fg_wavegpu_ccd_solve_capsule_box',
            [c_void_p, ctypes.POINTER(FgWaveCcdCapsuleBoxParams), c_void_p],
            c_int,
        )
        self.wavegpu_ccd_solve_sphere_mesh = bind(
            'fg_wavegpu_ccd_solve_sphere_mesh',
            [c_void_p, ctypes.POINTER(FgWaveCcdSphereMeshParams), c_void_p],
            c_int,
        )
        self.wavegpu_ccd_solve_sphere_sdf = bind(
            'fg_wavegpu_ccd_solve_sphere_sdf',
            [c_void_p, ctypes.POINTER(FgWaveCcdSphereSdfParams), c_void_p],
            c_int,
        )
        self.wavegpu_ccd_free = bind('fg_wavegpu_ccd_free', [c_void_p], None)

        self.wavegpu_terramech_create = bind(
            'fg_wavegpu_terramech_create', [c_uint32, c_int, c_char_p], c_void_p
        )
        self.wavegpu_terramech_step_many = bind(
            'fg_wavegpu_terramech_step_many',
            [c_void_p, ctypes.POINTER(FgTerramechGpuStepParams), c_size_t, c_void_p],
            c_int,
        )
        self.wavegpu_terramech_relax_avalanche = bind(
            'fg_wavegpu_terramech_relax_avalanche',
            [c_void_p, ctypes.POINTER(FgTerramechGpuStepParams), c_int, c_void_p],
            c_int,
        )
        self.wavegpu_terramech_invalidate_graph = bind(
            'fg_wavegpu_terramech_invalidate_graph', [c_void_p], c_int
        )
        self.wavegpu_terramech_free = bind('fg_wavegpu_terramech_free', [c_void_p], None)

        self.wavegpu_vbd_create = bind('fg_wavegpu_vbd_create', [c_uint32, c_int, c_char_p], c_void_p)
        self.wavegpu_vbd_step_many = bind(
            'fg_wavegpu_vbd_step_many',
            [c_void_p, ctypes.POINTER(FgVbdTetGpuStepParams), c_size_t, c_void_p],
            c_int,
        )
        self.wavegpu_vbd_step_many_sdf_len = bind(
            'fg_wavegpu_vbd_step_many_sdf_len',
            [c_void_p, ctypes.POINTER(FgVbdTetGpuStepParams), c_size_t, c_size_t, c_void_p],
            c_int,
        )
        self.wavegpu_vbd_step_multi_kernel = bind(
            'fg_wavegpu_vbd_step_multi_kernel',
            [
                c_void_p,
                ctypes.POINTER(FgVbdTetGpuStepParams),
                p_int32,
                p_int32,
                c_size_t,
                ctypes.c_uint64,
                c_void_p,
            ],
            c_int,
        )
        self.wavegpu_vbd_mega_smem_bytes = bind(
            'fg_wavegpu_vbd_mega_smem_bytes',
            [c_void_p, ctypes.POINTER(FgVbdTetGpuStepParams), p_size_t],
            c_int,
        )
        self.wavegpu_vbd_invalidate_graph = bind(
            'fg_wavegpu_vbd_invalidate_graph', [c_void_p], c_int
        )
        self.wavegpu_vbd_free = bind('fg_wavegpu_vbd_free', [c_void_p], None)

        self.wavegpu_cosserat_create = bind(
            'fg_wavegpu_cosserat_create', [c_uint32, c_int, c_char_p], c_void_p
        )
        self.wavegpu_cosserat_step_many = bind(
            'fg_wavegpu_cosserat_step_many',
            [c_void_p, ctypes.POINTER(FgCosseratRodGpuStepParams), c_size_t, c_void_p],
            c_int,
        )
        self.wavegpu_cosserat_step_many_sdf_len = bind(
            'fg_wavegpu_cosserat_step_many_sdf_len',
            [c_void_p, ctypes.POINTER(FgCosseratRodGpuStepParams), c_size_t, c_size_t, c_void_p],
            c_int,
        )
        self.wavegpu_cosserat_mega_smem_bytes = bind(
            'fg_wavegpu_cosserat_mega_smem_bytes',
            [c_void_p, ctypes.POINTER(FgCosseratRodGpuStepParams), p_size_t],
            c_int,
        )
        self.wavegpu_cosserat_invalidate_graph = bind(
            'fg_wavegpu_cosserat_invalidate_graph', [c_void_p], c_int
        )
        self.wavegpu_cosserat_free = bind('fg_wavegpu_cosserat_free', [c_void_p], None)

    def has_cpu_wave(self) -> bool:
        return all(
            fn is not None
            for fn in (
                self.mjcf_parse_extensions_json,
                self.muscle_curves,
                self.muscle_dynamics_eval,
                self.muscle_step_batch,
                self.mpm_cuda_source_utf8,
                self.mpm_eval_stress_batch,
                self.ccd_sphere_plane_toi,
                self.ccd_sphere_sphere_toi,
                self.ccd_solve_batch_json,
                self.grid_hf_create_json,
                self.grid_hf_sample_batch,
                self.grid_hf_free,
                self.control_rnea_json,
                self.control_body_jacobian_json,
                self.control_diff_ik_batch_json,
                self.control_osc_torque_json,
                self.imu_eval_batch_json,
                self.ft_eval_batch_json,
                self.sensor_bank_eval_json,
                self.terramech_presets_json,
                self.terramech_create,
                self.terramech_step_contacts,
                self.terramech_step_batched,
                self.terramech_reset_envs,
                self.terramech_get_heights,
                self.terramech_sample,
                self.terramech_fit_from_mpm_json,
                self.terramech_free,
                self.vbd_create_box,
                self.vbd_step,
                self.vbd_get_positions,
                self.vbd_metrics,
                self.vbd_free,
                self.dfsph_create_json,
                self.dfsph_step,
                self.dfsph_get_positions,
                self.dfsph_count,
                self.dfsph_free,
                self.cosserat_create_straight,
                self.cosserat_step,
                self.cosserat_get_state,
                self.cosserat_free,
            )
        )

    def has_gpu_wave(self) -> bool:
        return all(
            fn is not None
            for fn in (
                self.wavegpu_ccd_create,
                self.wavegpu_ccd_solve_sphere_plane,
                self.wavegpu_terramech_create,
                self.wavegpu_terramech_step_many,
                self.wavegpu_vbd_create,
                self.wavegpu_vbd_step_many,
                self.wavegpu_cosserat_create,
                self.wavegpu_cosserat_step_many,
            )
        )


_WAVE_LOCK = threading.RLock()
_WAVE_CACHE: dict[str, tuple[ctypes.CDLL, _WaveFns]] = {}


def _wave_lib_key(lib: ctypes.CDLL) -> str:
    name = getattr(lib, '_name', None)
    if isinstance(name, (str, os.PathLike)) and str(name):
        try:
            return os.path.normcase(str(Path(name).resolve()))
        except OSError:
            return os.path.normcase(str(name))
    return f'id:{id(lib)}'


def _get_wave_fns(lib_path: str | Path | None = None) -> _WaveFns:
    lib = load_rust_core_ffi(lib_path)
    key = _wave_lib_key(lib)
    with _WAVE_LOCK:
        cached = _WAVE_CACHE.get(key)
        if cached is not None and cached[0] is lib:
            return cached[1]
        fns = _WaveFns(lib)
        _WAVE_CACHE[key] = (lib, fns)
        return fns


def _require_fn(fn: Any, name: str) -> Any:
    if fn is None:
        raise RuntimeError(f'{name} is not exported by the loaded fg_ffi library')
    return fn


def _check_rc(lib: ctypes.CDLL, rc: int, context: str) -> None:
    if rc != 0:
        raise RuntimeError(f'{context} failed ({rc}): {_last_error(lib)}')


def _search_dirs_bytes(extra_search_dirs: Sequence[str | Path] | None = None) -> bytes | None:
    dirs = _default_torch_lib_dirs()
    if extra_search_dirs:
        dirs.extend(str(Path(d)) for d in extra_search_dirs)
    seen: list[str] = []
    for d in dirs:
        if d and d not in seen:
            seen.append(d)
    return json.dumps(seen).encode('utf-8') if seen else None


def _encode_tree_json(tree_or_json: Any) -> bytes:
    if isinstance(tree_or_json, bytes):
        return tree_or_json
    if isinstance(tree_or_json, str):
        return tree_or_json.encode('utf-8')
    if isinstance(tree_or_json, dict):
        return json.dumps(tree_or_json).encode('utf-8')
    return tree_to_rust_json(tree_or_json).encode('utf-8')


def _as_vec3_f64(val: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(val, dtype=np.float64).reshape(-1)
    if arr.size != 3:
        raise ValueError(f'Expected 3-element vector, got shape {arr.shape}')
    return arr


def _normalize_enum_variant(val: str, mapping: dict[str, str], label: str) -> str:
    key = val.strip().lower().replace('_', '').replace('-', '')
    if key in mapping:
        return mapping[key]
    raise ValueError(f'Unknown {label} {val!r}; expected one of {tuple(mapping.values())}')


def _normalize_ik_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    if not cfg:
        return {}
    out = dict(cfg)
    if 'command_type' in out and isinstance(out['command_type'], str):
        out['command_type'] = _normalize_enum_variant(
            out['command_type'], {'pose': 'Pose', 'position': 'Position'}, 'command_type'
        )
    if 'ik_method' in out and isinstance(out['ik_method'], str):
        out['ik_method'] = _normalize_enum_variant(
            out['ik_method'],
            {'dls': 'Dls', 'pinv': 'Pinv', 'svd': 'Svd', 'trans': 'Transpose', 'transpose': 'Transpose'},
            'ik_method',
        )
    return out


def _normalize_osc_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    if not cfg:
        return {}
    out = dict(cfg)
    if 'command_type' in out and isinstance(out['command_type'], str):
        out['command_type'] = _normalize_enum_variant(
            out['command_type'], {'pose': 'Pose', 'position': 'Position'}, 'command_type'
        )
    return out


def _normalize_ft_cfg(cfg: dict[str, Any] | None) -> dict[str, Any]:
    if not cfg:
        return {}
    out = dict(cfg)
    if 'wrench_order' in out and isinstance(out['wrench_order'], str):
        out['wrench_order'] = _normalize_enum_variant(
            out['wrench_order'],
            {'forcetorque': 'ForceTorque', 'torqueforce': 'TorqueForce'},
            'wrench_order',
        )
    return out


def _normalize_quat_order(order: str) -> str:
    return _normalize_enum_variant(order, {'wxyz': 'Wxyz', 'xyzw': 'Xyzw'}, 'quat_order')


def _normalize_wrench_frame(frame: str) -> str:
    return _normalize_enum_variant(
        frame, {'local': 'Local', 'body': 'Body', 'world': 'World'}, 'wrench_frame'
    )


def _tensor_ptr(t: Any) -> int:
    if t is None:
        return 0
    if isinstance(t, int):
        return int(t)
    if torch is not None and isinstance(t, torch.Tensor):
        return int(t.data_ptr()) if t.numel() > 0 else 0
    raise TypeError(f'Expected CUDA tensor, device pointer int, or None; got {type(t)!r}')


# ============================================================================
# Availability Probes
# ============================================================================


def is_rust_wave_available(lib_path: str | Path | None = None) -> bool:
    """Return True if ``fg_ffi`` is built and exports all Wave 1-16 CPU C-ABI symbols.

    Returns ``False`` only when the native library file is missing; binding/symbol
    errors propagate so broken libraries are not silently masked.
    """
    try:
        fns = _get_wave_fns(lib_path)
    except FileNotFoundError:
        return False
    return fns.has_cpu_wave()


def is_rust_wave_gpu_available(lib_path: str | Path | None = None) -> bool:
    """Return True if ``fg_ffi`` exports the zero-Python ``fg_wavegpu_*`` CUDA engine symbols.

    Returns ``False`` only when the native library file is missing; binding/symbol
    errors propagate so broken libraries are not silently masked.
    """
    try:
        fns = _get_wave_fns(lib_path)
    except FileNotFoundError:
        return False
    return fns.has_gpu_wave()


def probe_wave_gpu_compile_rust(
    *,
    is_fp64: bool = True,
    device_ordinal: int = 0,
    extra_search_dirs: Sequence[str | Path] | None = None,
    lib_path: str | Path | None = None,
) -> None:
    """Compile all four standalone Wave 8/13A/16 NVRTC CUDA kernels via ``fg_ffi``."""
    fns = _get_wave_fns(lib_path)
    fn = _require_fn(fns.wave_gpu_compile_probe, 'fg_wave_gpu_compile_probe')
    dirs_b = _search_dirs_bytes(extra_search_dirs)
    rc = fn(1 if is_fp64 else 0, int(device_ordinal), dirs_b)
    _check_rc(fns.lib, rc, 'fg_wave_gpu_compile_probe')


# ============================================================================
# MJCF Extensions (Waves 1/2/3/6/10)
# ============================================================================


def parse_mjcf_extensions_rust(xml: str, *, lib_path: str | Path | None = None) -> dict[str, Any]:
    """Parse ``<hfield>``, ``<keyframe>``, ``<contact>``, ``<muscle>``, and ``<sensor>`` XML."""
    fns = _get_wave_fns(lib_path)
    fn = _require_fn(fns.mjcf_parse_extensions_json, 'fg_mjcf_parse_extensions_json')
    ptr = fn(xml.encode('utf-8'))
    return json.loads(_take_rust_json_str(fns.lib, ptr, 'fg_mjcf_parse_extensions_json'))


# ============================================================================
# GridHeightFieldSdf (Waves 1/2)
# ============================================================================


class RustGridHeightField:
    """Opaque handle wrapping Rust ``GridHeightFieldSdf`` (bilinear/bicubic heightfield SDF)."""

    def __init__(self, fns: _WaveFns, handle: int) -> None:
        self._fns = fns
        self._handle: int | None = int(handle)

    @classmethod
    def _create(cls, spec: dict[str, Any], lib_path: str | Path | None = None) -> 'RustGridHeightField':
        fns = _get_wave_fns(lib_path)
        fn = _require_fn(fns.grid_hf_create_json, 'fg_grid_hf_create_json')
        ptr = fn(json.dumps(spec).encode('utf-8'))
        if not ptr:
            raise RuntimeError(f'fg_grid_hf_create_json failed: {_last_error(fns.lib)}')
        return cls(fns, ptr)

    @classmethod
    def from_stairs(
        cls,
        nx: int,
        ny: int,
        x_range: Sequence[float],
        y_range: Sequence[float],
        step_width: float,
        step_height: float,
        *,
        flat_start_x: float = 0.0,
        ascending: bool = True,
        mat_id: int = 0,
        lib_path: str | Path | None = None,
    ) -> 'RustGridHeightField':
        return cls._create(
            {
                'kind': 'stairs',
                'nx': int(nx),
                'ny': int(ny),
                'x_range': [float(x_range[0]), float(x_range[1])],
                'y_range': [float(y_range[0]), float(y_range[1])],
                'step_width': float(step_width),
                'step_height': float(step_height),
                'flat_start_x': float(flat_start_x),
                'ascending': bool(ascending),
                'mat_id': int(mat_id),
            },
            lib_path=lib_path,
        )

    @classmethod
    def from_perlin(
        cls,
        nx: int,
        ny: int,
        x_range: Sequence[float],
        y_range: Sequence[float],
        amplitude: float,
        octaves: int = 3,
        freq: float = 1.0,
        *,
        seed: int = 0,
        interp: str = 'bicubic',
        mat_id: int = 0,
        lib_path: str | Path | None = None,
    ) -> 'RustGridHeightField':
        return cls._create(
            {
                'kind': 'perlin',
                'nx': int(nx),
                'ny': int(ny),
                'x_range': [float(x_range[0]), float(x_range[1])],
                'y_range': [float(y_range[0]), float(y_range[1])],
                'amplitude': float(amplitude),
                'octaves': int(octaves),
                'freq': float(freq),
                'seed': int(seed),
                'interp': str(interp).lower(),
                'mat_id': int(mat_id),
            },
            lib_path=lib_path,
        )

    @classmethod
    def from_stepping_stones(
        cls,
        nx: int,
        ny: int,
        x_range: Sequence[float],
        y_range: Sequence[float],
        stone_size: float,
        gap_width: float,
        pit_depth: float,
        *,
        height_jitter: float = 0.0,
        seed: int = 0,
        mat_id: int = 0,
        lib_path: str | Path | None = None,
    ) -> 'RustGridHeightField':
        return cls._create(
            {
                'kind': 'stepping_stones',
                'nx': int(nx),
                'ny': int(ny),
                'x_range': [float(x_range[0]), float(x_range[1])],
                'y_range': [float(y_range[0]), float(y_range[1])],
                'stone_size': float(stone_size),
                'gap_width': float(gap_width),
                'pit_depth': float(pit_depth),
                'height_jitter': float(height_jitter),
                'seed': int(seed),
                'mat_id': int(mat_id),
            },
            lib_path=lib_path,
        )

    @classmethod
    def from_grid(
        cls,
        heights: Sequence[float] | np.ndarray,
        nx: int,
        ny: int,
        x_range: Sequence[float],
        y_range: Sequence[float],
        *,
        z_offset: float = 0.0,
        interp: str = 'bilinear',
        mat_id: int = 0,
        mat_ids: Sequence[int] | np.ndarray | None = None,
        lib_path: str | Path | None = None,
    ) -> 'RustGridHeightField':
        h_list = np.asarray(heights, dtype=np.float64).reshape(-1).tolist()
        spec: dict[str, Any] = {
            'kind': 'grid',
            'heights': h_list,
            'nx': int(nx),
            'ny': int(ny),
            'x_range': [float(x_range[0]), float(x_range[1])],
            'y_range': [float(y_range[0]), float(y_range[1])],
            'z_offset': float(z_offset),
            'interp': str(interp).lower(),
            'mat_id': int(mat_id),
        }
        if mat_ids is not None:
            spec['mat_ids'] = [int(v) for v in np.asarray(mat_ids).reshape(-1).tolist()]
        return cls._create(spec, lib_path=lib_path)

    @classmethod
    def from_mjcf_hfield(
        cls,
        heights_norm: Sequence[float] | np.ndarray,
        nrow: int,
        ncol: int,
        size: Sequence[float],
        *,
        pos: Sequence[float] = (0.0, 0.0, 0.0),
        flip_rows: bool = True,
        interp: str = 'bilinear',
        mat_id: int = 0,
        lib_path: str | Path | None = None,
    ) -> 'RustGridHeightField':
        return cls._create(
            {
                'kind': 'mjcf_hfield',
                'heights_norm': np.asarray(heights_norm, dtype=np.float64).reshape(-1).tolist(),
                'nrow': int(nrow),
                'ncol': int(ncol),
                'size': [float(size[i]) for i in range(4)],
                'pos': [float(pos[i]) for i in range(3)],
                'flip_rows': bool(flip_rows),
                'interp': str(interp).lower(),
                'mat_id': int(mat_id),
            },
            lib_path=lib_path,
        )

    def sample_batch(
        self,
        xy: Sequence[Sequence[float]] | np.ndarray,
        *,
        want_phi: bool = True,
        want_height: bool = True,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Sample ``(phi_n [N, 4], h_n [N, 4])`` at query coordinates ``xy [N, 2]``."""
        if not self._handle:
            raise RuntimeError('RustGridHeightField handle is closed')
        pts = np.ascontiguousarray(xy, dtype=np.float64).reshape(-1, 2)
        n = int(pts.shape[0])
        if n == 0:
            phi_empty = np.zeros((0, 4), dtype=np.float64) if want_phi else None
            h_empty = np.zeros((0, 4), dtype=np.float64) if want_height else None
            return phi_empty, h_empty
        phi_out = np.empty((n, 4), dtype=np.float64) if want_phi else None
        h_out = np.empty((n, 4), dtype=np.float64) if want_height else None
        fn = _require_fn(self._fns.grid_hf_sample_batch, 'fg_grid_hf_sample_batch')
        rc = fn(
            ctypes.c_void_p(self._handle),
            _f64_ptr(pts),
            n,
            _f64_ptr(phi_out),
            _f64_ptr(h_out),
        )
        _check_rc(self._fns.lib, rc, 'fg_grid_hf_sample_batch')
        return phi_out, h_out

    def close(self) -> None:
        h = getattr(self, '_handle', None)
        if h:
            self._handle = None
            if self._fns.grid_hf_free is not None:
                self._fns.grid_hf_free(ctypes.c_void_p(h))

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> 'RustGridHeightField':
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


# ============================================================================
# Hill-Type Muscle Actuators (Wave 6)
# ============================================================================


def muscle_curves_rust(
    norm_len: float,
    norm_vel: float,
    *,
    lmin: float = 0.5,
    lmax: float = 1.6,
    fvmax: float = 1.2,
    fpmax: float = 1.3,
    lib_path: str | Path | None = None,
) -> tuple[float, float, float]:
    """Evaluate MuJoCo 4.1 ``(fl, fv, fp)`` muscle curves in FP64 Rust."""
    fns = _get_wave_fns(lib_path)
    fn = _require_fn(fns.muscle_curves, 'fg_muscle_curves')
    out = np.empty(3, dtype=np.float64)
    rc = fn(
        float(norm_len),
        float(norm_vel),
        float(lmin),
        float(lmax),
        float(fvmax),
        float(fpmax),
        _f64_ptr(out),
    )
    _check_rc(fns.lib, rc, 'fg_muscle_curves')
    return float(out[0]), float(out[1]), float(out[2])


def muscle_dynamics_rust(
    ctrl: float,
    act: float,
    *,
    tau_act: float = 0.01,
    tau_deact: float = 0.04,
    tau_smooth: float = 0.0,
    lib_path: str | Path | None = None,
) -> float:
    """Evaluate exact MuJoCo ``mju_muscleDynamics`` activation derivative ``d(act)/dt``."""
    fns = _get_wave_fns(lib_path)
    fn = _require_fn(fns.muscle_dynamics_eval, 'fg_muscle_dynamics_eval')
    out = np.empty(1, dtype=np.float64)
    rc = fn(
        float(ctrl),
        float(act),
        float(tau_act),
        float(tau_deact),
        float(tau_smooth),
        _f64_ptr(out),
    )
    _check_rc(fns.lib, rc, 'fg_muscle_dynamics_eval')
    return float(out[0])


def muscle_step_batch_rust(
    length: Sequence[float] | np.ndarray,
    velocity: Sequence[float] | np.ndarray,
    ctrl: Sequence[float] | np.ndarray,
    act: Sequence[float] | np.ndarray,
    dt: float,
    *,
    cfg: dict[str, Any] | Sequence[dict[str, Any]] | None = None,
    lib_path: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Step a batch of ``n`` Hill-type muscles returning ``(act_next [n], raw_force [n])``.

    ``raw_force`` equals ``gain * act_next + bias``; actuator torque is ``gear * raw_force``.
    """
    fns = _get_wave_fns(lib_path)
    fn = _require_fn(fns.muscle_step_batch, 'fg_muscle_step_batch')
    len_arr = np.ascontiguousarray(length, dtype=np.float64).reshape(-1)
    vel_arr = np.ascontiguousarray(velocity, dtype=np.float64).reshape(-1)
    ctrl_arr = np.ascontiguousarray(ctrl, dtype=np.float64).reshape(-1)
    act_arr = np.ascontiguousarray(act, dtype=np.float64).reshape(-1).copy()
    n = int(len_arr.size)
    if vel_arr.size != n or ctrl_arr.size != n or act_arr.size != n:
        raise ValueError(
            f'Mismatched batch lengths: len={n}, vel={vel_arr.size}, ctrl={ctrl_arr.size}, act={act_arr.size}'
        )
    out_force = np.empty(n, dtype=np.float64)
    cfg_bytes = json.dumps(cfg).encode('utf-8') if cfg is not None else None
    rc = fn(
        cfg_bytes,
        n,
        float(dt),
        _f64_ptr(len_arr) if n > 0 else _f64_ptr(None),
        _f64_ptr(vel_arr) if n > 0 else _f64_ptr(None),
        _f64_ptr(ctrl_arr) if n > 0 else _f64_ptr(None),
        _f64_ptr(act_arr) if n > 0 else _f64_ptr(None),
        _f64_ptr(out_force) if n > 0 else _f64_ptr(None),
    )
    _check_rc(fns.lib, rc, 'fg_muscle_step_batch')
    return act_arr, out_force


# ============================================================================
# Multi-Material MLS-MPM Constitutive Stress Return (Wave 7)
# ============================================================================


def mpm_cuda_source_rust(*, lib_path: str | Path | None = None) -> str:
    """Return the Wave 7 MLS-MPM CUDA C++ stress-return device source emitted by Rust."""
    fns = _get_wave_fns(lib_path)
    fn = _require_fn(fns.mpm_cuda_source_utf8, 'fg_mpm_cuda_source_utf8')
    ptr = fn()
    return _take_rust_json_str(fns.lib, ptr, 'fg_mpm_cuda_source_utf8')


def mpm_eval_stress_batch_rust(
    f_mats: np.ndarray,
    *,
    cfg: dict[str, Any] | None = None,
    c_mats: np.ndarray | None = None,
    vc: Sequence[float] | np.ndarray | None = None,
    want_tau: bool = True,
    want_cauchy: bool = True,
    want_f_new: bool = True,
    lib_path: str | Path | None = None,
) -> dict[str, np.ndarray | None]:
    """Evaluate Wave 7 MLS-MPM stress return mapping for ``n`` deformation gradients ``[n, 3, 3]``."""
    fns = _get_wave_fns(lib_path)
    fn = _require_fn(fns.mpm_eval_stress_batch, 'fg_mpm_eval_stress_batch')
    f_arr = np.ascontiguousarray(f_mats, dtype=np.float64)
    if f_arr.ndim == 2 and f_arr.shape == (3, 3):
        f_arr = f_arr[None, :, :]
    if f_arr.ndim == 3 and f_arr.shape[1:] == (3, 3):
        n = int(f_arr.shape[0])
        f_flat = f_arr.reshape(n, 9)
    elif f_arr.ndim == 2 and f_arr.shape[1] == 9:
        n = int(f_arr.shape[0])
        f_flat = f_arr
    else:
        raise ValueError(f'Expected f_mats shape (n, 3, 3) or (n, 9), got {f_arr.shape}')

    c_flat: np.ndarray | None = None
    if c_mats is not None:
        c_arr = np.ascontiguousarray(c_mats, dtype=np.float64)
        if c_arr.ndim == 2 and c_arr.shape == (3, 3):
            c_arr = c_arr[None, :, :]
        c_flat = c_arr.reshape(n, 9)

    vc_buf = (
        np.ascontiguousarray(vc, dtype=np.float64).reshape(-1).copy()
        if vc is not None
        else None
    )
    if vc_buf is not None and vc_buf.size != n:
        raise ValueError(f'vc length {vc_buf.size} != n ({n})')

    tau_out = np.empty((n, 3, 3), dtype=np.float64) if want_tau else None
    cauchy_out = np.empty((n, 3, 3), dtype=np.float64) if want_cauchy else None
    f_new_out = np.empty((n, 3, 3), dtype=np.float64) if want_f_new else None
    cfg_bytes = json.dumps(cfg).encode('utf-8') if cfg is not None else None

    rc = fn(
        cfg_bytes,
        n,
        _f64_ptr(f_flat) if n > 0 else _f64_ptr(None),
        _f64_ptr(c_flat) if c_flat is not None and n > 0 else _f64_ptr(None),
        _f64_ptr(vc_buf) if vc_buf is not None and n > 0 else _f64_ptr(None),
        _f64_ptr(tau_out),
        _f64_ptr(cauchy_out),
        _f64_ptr(f_new_out),
    )
    _check_rc(fns.lib, rc, 'fg_mpm_eval_stress_batch')
    return {
        'tau': tau_out,
        'cauchy': cauchy_out,
        'f_new': f_new_out,
        'vc': vc_buf,
    }


# ============================================================================
# Continuous Collision Detection / TOI (Wave 8)
# ============================================================================


def ccd_sphere_plane_rust(
    a0: Sequence[float] | np.ndarray,
    a1: Sequence[float] | np.ndarray,
    radius: float,
    plane_normal: Sequence[float] | np.ndarray,
    plane_offset: float,
    *,
    lib_path: str | Path | None = None,
) -> tuple[bool, float, np.ndarray, np.ndarray]:
    """Closed-form swept sphere-vs-plane TOI returning ``(hit, toi, point[3], normal[3])``."""
    fns = _get_wave_fns(lib_path)
    fn = _require_fn(fns.ccd_sphere_plane_toi, 'fg_ccd_sphere_plane_toi')
    p0 = _as_vec3_f64(a0)
    p1 = _as_vec3_f64(a1)
    n = _as_vec3_f64(plane_normal)
    out = np.empty(8, dtype=np.float64)
    rc = fn(_f64_ptr(p0), _f64_ptr(p1), float(radius), _f64_ptr(n), float(plane_offset), _f64_ptr(out))
    _check_rc(fns.lib, rc, 'fg_ccd_sphere_plane_toi')
    return bool(out[0] != 0.0), float(out[1]), out[2:5].copy(), out[5:8].copy()


def ccd_sphere_sphere_rust(
    a0: Sequence[float] | np.ndarray,
    a1: Sequence[float] | np.ndarray,
    ra: float,
    b0: Sequence[float] | np.ndarray,
    b1: Sequence[float] | np.ndarray,
    rb: float,
    *,
    lib_path: str | Path | None = None,
) -> tuple[bool, float, np.ndarray, np.ndarray]:
    """Closed-form swept sphere-vs-sphere TOI returning ``(hit, toi, point[3], normal[3])``."""
    fns = _get_wave_fns(lib_path)
    fn = _require_fn(fns.ccd_sphere_sphere_toi, 'fg_ccd_sphere_sphere_toi')
    pa0 = _as_vec3_f64(a0)
    pa1 = _as_vec3_f64(a1)
    pb0 = _as_vec3_f64(b0)
    pb1 = _as_vec3_f64(b1)
    out = np.empty(8, dtype=np.float64)
    rc = fn(
        _f64_ptr(pa0),
        _f64_ptr(pa1),
        float(ra),
        _f64_ptr(pb0),
        _f64_ptr(pb1),
        float(rb),
        _f64_ptr(out),
    )
    _check_rc(fns.lib, rc, 'fg_ccd_sphere_sphere_toi')
    return bool(out[0] != 0.0), float(out[1]), out[2:5].copy(), out[5:8].copy()


def ccd_solve_batch_rust(
    queries: Sequence[dict[str, Any]],
    *,
    lib_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Solve a polymorphic batch of ``CcdToiQuery`` descriptors via Rust Rayon dispatch."""
    fns = _get_wave_fns(lib_path)
    fn = _require_fn(fns.ccd_solve_batch_json, 'fg_ccd_solve_batch_json')
    ptr = fn(json.dumps(list(queries)).encode('utf-8'))
    return json.loads(_take_rust_json_str(fns.lib, ptr, 'fg_ccd_solve_batch_json'))


# ============================================================================
# Control: RNEA, CRBA, Body Jacobian, Diff-IK, OSC (Wave 9)
# ============================================================================


def control_rnea_rust(
    tree: Any,
    q: Sequence[float] | np.ndarray,
    *,
    qd: Sequence[float] | np.ndarray | None = None,
    qdd: Sequence[float] | np.ndarray | None = None,
    mass_scale: float = 1.0,
    include_mass_matrix: bool = False,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate exact RNEA inverse dynamics and optional CRBA mass matrix in FP64 Rust."""
    fns = _get_wave_fns(lib_path)
    fn = _require_fn(fns.control_rnea_json, 'fg_control_rnea_json')
    req: dict[str, Any] = {
        'q': [float(v) for v in np.asarray(q, dtype=np.float64).reshape(-1).tolist()],
        'mass_scale': float(mass_scale),
        'include_mass_matrix': bool(include_mass_matrix),
    }
    if qd is not None:
        req['qd'] = [float(v) for v in np.asarray(qd, dtype=np.float64).reshape(-1).tolist()]
    if qdd is not None:
        req['qdd'] = [float(v) for v in np.asarray(qdd, dtype=np.float64).reshape(-1).tolist()]
    ptr = fn(_encode_tree_json(tree), json.dumps(req).encode('utf-8'))
    resp = json.loads(_take_rust_json_str(fns.lib, ptr, 'fg_control_rnea_json'))
    out: dict[str, Any] = {
        'tau': np.asarray(resp['tau'], dtype=np.float64),
        'n_v': int(resp['n_v']),
    }
    if 'mass_matrix' in resp and resp['mass_matrix'] is not None:
        nv = out['n_v']
        out['mass_matrix'] = np.asarray(resp['mass_matrix'], dtype=np.float64).reshape(nv, nv)
    return out


def control_body_jacobian_rust(
    tree: Any,
    q: Sequence[float] | np.ndarray,
    body_idx: int,
    *,
    local_offset: Sequence[float] = (0.0, 0.0, 0.0),
    is_graph_body: bool = False,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate body FK ``(pos, quat_xyzw)`` and analytical ``6 x n_v`` geometric Jacobian."""
    fns = _get_wave_fns(lib_path)
    fn = _require_fn(fns.control_body_jacobian_json, 'fg_control_body_jacobian_json')
    req = {
        'q': [float(v) for v in np.asarray(q, dtype=np.float64).reshape(-1).tolist()],
        'body_idx': int(body_idx),
        'local_offset': [float(local_offset[i]) for i in range(3)],
        'is_graph_body': bool(is_graph_body),
    }
    ptr = fn(_encode_tree_json(tree), json.dumps(req).encode('utf-8'))
    resp = json.loads(_take_rust_json_str(fns.lib, ptr, 'fg_control_body_jacobian_json'))
    rows = int(resp['rows'])
    cols = int(resp['cols'])
    return {
        'pos': np.asarray(resp['pos'], dtype=np.float64),
        'quat_xyzw': np.asarray(resp['quat_xyzw'], dtype=np.float64),
        'jacobian': np.asarray(resp['jacobian'], dtype=np.float64).reshape(rows, cols),
        'rows': rows,
        'cols': cols,
    }


def control_diff_ik_batch_rust(
    tree: Any,
    q_batch: np.ndarray,
    body_idx: int,
    targets: Sequence[dict[str, Any]],
    *,
    config: dict[str, Any] | None = None,
    q_nominal_batch: np.ndarray | None = None,
    joint_mask: Sequence[float] | np.ndarray | None = None,
    lib_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Run Rayon-batched differential IK returning one result dict per environment."""
    fns = _get_wave_fns(lib_path)
    fn = _require_fn(fns.control_diff_ik_batch_json, 'fg_control_diff_ik_batch_json')
    norm_targets = [
        {
            'pos': [float(v) for v in t['pos']],
            'quat_xyzw': [float(v) for v in t.get('quat_xyzw', (0.0, 0.0, 0.0, 1.0))],
        }
        for t in targets
    ]
    req: dict[str, Any] = {
        'q_batch': np.asarray(q_batch, dtype=np.float64).reshape(-1).tolist(),
        'body_idx': int(body_idx),
        'targets': norm_targets,
        'config': _normalize_ik_cfg(config),
    }
    if q_nominal_batch is not None:
        req['q_nominal_batch'] = np.asarray(q_nominal_batch, dtype=np.float64).reshape(-1).tolist()
    if joint_mask is not None:
        req['joint_mask'] = np.asarray(joint_mask, dtype=np.float64).reshape(-1).tolist()
    ptr = fn(_encode_tree_json(tree), json.dumps(req).encode('utf-8'))
    raw = json.loads(_take_rust_json_str(fns.lib, ptr, 'fg_control_diff_ik_batch_json'))
    return [
        {
            'q_des': np.asarray(item['q_des'], dtype=np.float64),
            'dq': np.asarray(item['dq'], dtype=np.float64),
            'pos_err_norm': float(item['pos_err_norm']),
            'rot_err_norm': float(item['rot_err_norm']),
        }
        for item in raw
    ]


def control_osc_torque_rust(
    tree: Any | None,
    req: dict[str, Any],
    *,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate Operational Space Control torques in either state mode or matrix mode."""
    fns = _get_wave_fns(lib_path)
    fn = _require_fn(fns.control_osc_torque_json, 'fg_control_osc_torque_json')
    payload = dict(req)
    if 'config' in payload and isinstance(payload['config'], dict):
        payload['config'] = _normalize_osc_cfg(payload['config'])
    for key in ('m_mat', 'c_bias', 'j_task', 'a_task_des', 'tau_null', 'j_dot_qd', 'q', 'qd', 'q_nominal'):
        if key in payload and payload[key] is not None:
            payload[key] = np.asarray(payload[key], dtype=np.float64).reshape(-1).tolist()
    tree_bytes = _encode_tree_json(tree) if tree is not None else None
    ptr = fn(tree_bytes, json.dumps(payload).encode('utf-8'))
    resp = json.loads(_take_rust_json_str(fns.lib, ptr, 'fg_control_osc_torque_json'))
    task_dim = int(resp['task_dim'])
    tau = np.asarray(resp['tau'], dtype=np.float64)
    nv = int(tau.size)
    return {
        'tau': tau,
        'lambda': np.asarray(resp['lambda'], dtype=np.float64).reshape(task_dim, task_dim),
        'j_bar': np.asarray(resp['j_bar'], dtype=np.float64).reshape(nv, task_dim),
        'n_t': np.asarray(resp['n_t'], dtype=np.float64).reshape(nv, nv),
        'f_task': np.asarray(resp['f_task'], dtype=np.float64),
        'a_task_des': np.asarray(resp['a_task_des'], dtype=np.float64),
        'task_dim': task_dim,
    }


# ============================================================================
# Sensors: IMU, 6-Axis Force/Torque, and MjcfSensorBank (Wave 10)
# ============================================================================


def imu_eval_batch_rust(
    inputs: Sequence[dict[str, Any]],
    dt: float,
    *,
    cfg: dict[str, Any] | None = None,
    states: Sequence[dict[str, Any]] | None = None,
    add_noise: bool = False,
    reset_first: bool = False,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate a Rayon-parallel batch of Sim2Real 6/9-axis IMUs in FP64 Rust."""
    fns = _get_wave_fns(lib_path)
    fn = _require_fn(fns.imu_eval_batch_json, 'fg_imu_eval_batch_json')
    req: dict[str, Any] = {
        'inputs': list(inputs),
        'dt': float(dt),
        'add_noise': bool(add_noise),
        'reset_first': bool(reset_first),
    }
    if cfg is not None:
        req['cfg'] = cfg
    if states is not None:
        req['states'] = list(states)
    ptr = fn(json.dumps(req).encode('utf-8'))
    return json.loads(_take_rust_json_str(fns.lib, ptr, 'fg_imu_eval_batch_json'))


def ft_eval_batch_rust(
    wrenches: Sequence[Sequence[float]] | np.ndarray,
    body_quats_xyzw: Sequence[Sequence[float]] | np.ndarray,
    dt: float,
    *,
    cfg: dict[str, Any] | None = None,
    states: Sequence[dict[str, Any]] | None = None,
    frame: str = 'Body',
    add_noise: bool = False,
    tare: bool = False,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate a batch of 6-axis Force/Torque sensors with gravity comp, LPF, and tare."""
    fns = _get_wave_fns(lib_path)
    fn = _require_fn(fns.ft_eval_batch_json, 'fg_ft_eval_batch_json')
    w_arr = np.asarray(wrenches, dtype=np.float64).reshape(-1, 6)
    q_arr = np.asarray(body_quats_xyzw, dtype=np.float64).reshape(-1, 4)
    req: dict[str, Any] = {
        'wrenches': w_arr.tolist(),
        'body_quats_xyzw': q_arr.tolist(),
        'dt': float(dt),
        'frame': _normalize_wrench_frame(frame),
        'add_noise': bool(add_noise),
        'tare': bool(tare),
    }
    if cfg is not None:
        req['cfg'] = _normalize_ft_cfg(cfg)
    if states is not None:
        req['states'] = list(states)
    ptr = fn(json.dumps(req).encode('utf-8'))
    return json.loads(_take_rust_json_str(fns.lib, ptr, 'fg_ft_eval_batch_json'))


def sensor_bank_eval_rust(
    tree: Any,
    sensors: Sequence[dict[str, Any]],
    *,
    quat_order: str = 'Xyzw',
    seed: int = 0,
    batch: int = 1,
    q_batch: np.ndarray | Sequence[float] | None = None,
    qd_batch: np.ndarray | Sequence[float] | None = None,
    qdd_batch: np.ndarray | Sequence[float] | None = None,
    ctrl_batch: np.ndarray | Sequence[float] | None = None,
    touch_forces: np.ndarray | Sequence[float] | None = None,
    body_wrenches_world: np.ndarray | Sequence[Sequence[float]] | None = None,
    sim_time: float = 0.0,
    apply_noise: bool = False,
    rng_step: int = 0,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compile and evaluate a Rust ``MjcfSensorBank`` returning ``data [batch, total_dim]``."""
    fns = _get_wave_fns(lib_path)
    fn = _require_fn(fns.sensor_bank_eval_json, 'fg_sensor_bank_eval_json')
    req: dict[str, Any] = {
        'sensors': list(sensors),
        'quat_order': _normalize_quat_order(quat_order),
        'seed': int(seed),
        'batch': int(batch),
        'sim_time': float(sim_time),
        'apply_noise': bool(apply_noise),
        'rng_step': int(rng_step),
    }
    if q_batch is not None:
        req['q_batch'] = np.asarray(q_batch, dtype=np.float64).reshape(-1).tolist()
    if qd_batch is not None:
        req['qd_batch'] = np.asarray(qd_batch, dtype=np.float64).reshape(-1).tolist()
    if qdd_batch is not None:
        req['qdd_batch'] = np.asarray(qdd_batch, dtype=np.float64).reshape(-1).tolist()
    if ctrl_batch is not None:
        req['ctrl_batch'] = np.asarray(ctrl_batch, dtype=np.float64).reshape(-1).tolist()
    if touch_forces is not None:
        req['touch_forces'] = np.asarray(touch_forces, dtype=np.float64).reshape(-1).tolist()
    if body_wrenches_world is not None:
        req['body_wrenches_world'] = np.asarray(body_wrenches_world, dtype=np.float64).reshape(-1, 6).tolist()
    ptr = fn(_encode_tree_json(tree), json.dumps(req).encode('utf-8'))
    resp = json.loads(_take_rust_json_str(fns.lib, ptr, 'fg_sensor_bank_eval_json'))
    b = int(resp['batch'])
    d = int(resp['total_dim'])
    return {
        'batch': b,
        'total_dim': d,
        'n_touch': int(resp['n_touch']),
        'sensor_names': list(resp['sensor_names']),
        'data': np.asarray(resp['data'], dtype=np.float64).reshape(b, d),
    }


# ============================================================================
# Deformable Terramechanics Heightfield CPU (Wave 16)
# ============================================================================


class RustTerramechTerrain:
    """Opaque handle wrapping Rust ``DeformableTerrainRs`` (Bekker-Wong + Janosi-Hanamoto)."""

    def __init__(
        self,
        cfg: dict[str, Any] | None = None,
        base_heights: np.ndarray | Sequence[float] | None = None,
        *,
        lib_path: str | Path | None = None,
    ) -> None:
        self._fns = _get_wave_fns(lib_path)
        fn = _require_fn(self._fns.terramech_create, 'fg_terramech_create')
        self.cfg = dict(cfg) if cfg is not None else {}
        self.nx = int(self.cfg.get('nx', 64))
        self.ny = int(self.cfg.get('ny', 64))
        self.batch = int(self.cfg.get('batch', 1))
        cfg_bytes = json.dumps(self.cfg).encode('utf-8') if cfg is not None else None
        base_arr = (
            np.ascontiguousarray(base_heights, dtype=np.float64).reshape(-1)
            if base_heights is not None
            else None
        )
        handle = fn(
            cfg_bytes,
            _f64_ptr(base_arr) if base_arr is not None else _f64_ptr(None),
            int(base_arr.size) if base_arr is not None else 0,
        )
        if not handle:
            raise RuntimeError(f'fg_terramech_create failed: {_last_error(self._fns.lib)}')
        self._handle: int | None = int(handle)

    @staticmethod
    def presets(*, lib_path: str | Path | None = None) -> dict[str, dict[str, float]]:
        fns = _get_wave_fns(lib_path)
        fn = _require_fn(fns.terramech_presets_json, 'fg_terramech_presets_json')
        ptr = fn()
        pairs = json.loads(_take_rust_json_str(fns.lib, ptr, 'fg_terramech_presets_json'))
        return {str(name): dict(cfg) for name, cfg in pairs}

    @staticmethod
    def fit_from_mpm(req: dict[str, Any], *, lib_path: str | Path | None = None) -> dict[str, float]:
        fns = _get_wave_fns(lib_path)
        fn = _require_fn(fns.terramech_fit_from_mpm_json, 'fg_terramech_fit_from_mpm_json')
        ptr = fn(json.dumps(req).encode('utf-8'))
        return json.loads(_take_rust_json_str(fns.lib, ptr, 'fg_terramech_fit_from_mpm_json'))

    def step_contacts(
        self,
        bodies_pos_vel_rw: Sequence[Sequence[float]] | np.ndarray,
        dt: float,
        *,
        update_soil: bool = True,
        avalanche_iters: int = 0,
    ) -> np.ndarray:
        """Step ``n_bodies`` contacts in env 0 returning ``[n_bodies, 9]``:
        ``[fx, fy, fz, nx, ny, nz, penetration, sinkage, normal_force]``.
        """
        if not self._handle:
            raise RuntimeError('RustTerramechTerrain handle is closed')
        packed = np.ascontiguousarray(bodies_pos_vel_rw, dtype=np.float64).reshape(-1, 8)
        n_bodies = int(packed.shape[0])
        out = np.empty((n_bodies, 9), dtype=np.float64)
        fn = _require_fn(self._fns.terramech_step_contacts, 'fg_terramech_step_contacts')
        rc = fn(
            ctypes.c_void_p(self._handle),
            _f64_ptr(packed),
            n_bodies,
            float(dt),
            1 if update_soil else 0,
            int(avalanche_iters),
            _f64_ptr(out),
        )
        _check_rc(self._fns.lib, rc, 'fg_terramech_step_contacts')
        return out

    def step_batched(
        self,
        bodies_packed: np.ndarray,
        dt: float,
        *,
        update_terrain: bool = True,
        avalanche_iters: int = 0,
    ) -> np.ndarray:
        """Step all envs in parallel with ``bodies_packed [B, M, 8]`` returning ``[B, M, 12]``:
        ``[fx, fy, fz, nx, ny, nz, pen, sink, fn, shear_stress_pa, slip_j, in_contact]``.
        """
        if not self._handle:
            raise RuntimeError('RustTerramechTerrain handle is closed')
        packed = np.ascontiguousarray(bodies_packed, dtype=np.float64)
        if packed.ndim != 3 or packed.shape[2] != 8:
            raise ValueError(f'Expected bodies_packed shape (B, M, 8), got {packed.shape}')
        n_envs, contacts_per_env, _ = (int(packed.shape[0]), int(packed.shape[1]), 8)
        out = np.empty((n_envs, contacts_per_env, 12), dtype=np.float64)
        fn = _require_fn(self._fns.terramech_step_batched, 'fg_terramech_step_batched')
        rc = fn(
            ctypes.c_void_p(self._handle),
            _f64_ptr(packed),
            n_envs,
            contacts_per_env,
            float(dt),
            1 if update_terrain else 0,
            int(avalanche_iters),
            _f64_ptr(out),
        )
        _check_rc(self._fns.lib, rc, 'fg_terramech_step_batched')
        return out

    def reset_envs(self, mask: Sequence[bool | int] | np.ndarray | None = None) -> None:
        if not self._handle:
            raise RuntimeError('RustTerramechTerrain handle is closed')
        fn = _require_fn(self._fns.terramech_reset_envs, 'fg_terramech_reset_envs')
        if mask is None:
            rc = fn(ctypes.c_void_p(self._handle), ctypes.POINTER(ctypes.c_uint8)(), 0)
        else:
            m = np.ascontiguousarray(mask, dtype=np.uint8).reshape(-1)
            rc = fn(
                ctypes.c_void_p(self._handle),
                m.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                int(m.size),
            )
        _check_rc(self._fns.lib, rc, 'fg_terramech_reset_envs')

    def get_heights(
        self,
        env_idx: int = 0,
        *,
        want_eff: bool = True,
        want_rut: bool = True,
        want_rim: bool = True,
    ) -> dict[str, np.ndarray | None]:
        if not self._handle:
            raise RuntimeError('RustTerramechTerrain handle is closed')
        eff = np.empty((self.nx, self.ny), dtype=np.float64) if want_eff else None
        rut = np.empty((self.nx, self.ny), dtype=np.float64) if want_rut else None
        rim = np.empty((self.nx, self.ny), dtype=np.float64) if want_rim else None
        fn = _require_fn(self._fns.terramech_get_heights, 'fg_terramech_get_heights')
        rc = fn(
            ctypes.c_void_p(self._handle),
            int(env_idx),
            _f64_ptr(eff),
            _f64_ptr(rut),
            _f64_ptr(rim),
        )
        _check_rc(self._fns.lib, rc, 'fg_terramech_get_heights')
        return {'eff': eff, 'rut': rut, 'rim': rim}

    def sample(self, px: float, py: float, *, env_idx: int = 0) -> tuple[float, np.ndarray]:
        if not self._handle:
            raise RuntimeError('RustTerramechTerrain handle is closed')
        out = np.empty(4, dtype=np.float64)
        fn = _require_fn(self._fns.terramech_sample, 'fg_terramech_sample')
        rc = fn(ctypes.c_void_p(self._handle), int(env_idx), float(px), float(py), _f64_ptr(out))
        _check_rc(self._fns.lib, rc, 'fg_terramech_sample')
        return float(out[0]), out[1:4].copy()

    def close(self) -> None:
        h = getattr(self, '_handle', None)
        if h:
            self._handle = None
            if self._fns.terramech_free is not None:
                self._fns.terramech_free(ctypes.c_void_p(h))

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> 'RustTerramechTerrain':
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


# ============================================================================
# VBD Tetrahedral FEM, DFSPH Fluid, and Cosserat Elastic Rod CPU (Waves 4/5/11)
# ============================================================================


class RustVbdTetSolver:
    """Opaque handle wrapping Rust ``VbdTetSolverRs`` (Stable Neo-Hookean VBD FEM)."""

    def __init__(
        self,
        nx: int,
        ny: int,
        nz: int,
        size: Sequence[float] = (0.1, 0.1, 0.1),
        *,
        origin: Sequence[float] | None = None,
        cfg: dict[str, Any] | None = None,
        lib_path: str | Path | None = None,
    ) -> None:
        self._fns = _get_wave_fns(lib_path)
        fn = _require_fn(self._fns.vbd_create_box, 'fg_vbd_create_box')
        size_arr = _as_vec3_f64(size)
        orig_arr = _as_vec3_f64(origin) if origin is not None else None
        cfg_bytes = json.dumps(cfg).encode('utf-8') if cfg is not None else None
        handle = fn(
            int(nx),
            int(ny),
            int(nz),
            _f64_ptr(size_arr),
            _f64_ptr(orig_arr),
            cfg_bytes,
        )
        if not handle:
            raise RuntimeError(f'fg_vbd_create_box failed: {_last_error(self._fns.lib)}')
        self._handle: int | None = int(handle)
        self.n_verts = (int(nx) + 1) * (int(ny) + 1) * (int(nz) + 1)

    def step(
        self,
        dt: float = 0.0,
        *,
        substeps: int = 0,
        ext_forces: np.ndarray | None = None,
    ) -> None:
        if not self._handle:
            raise RuntimeError('RustVbdTetSolver handle is closed')
        ef_arr = (
            np.ascontiguousarray(ext_forces, dtype=np.float64).reshape(self.n_verts, 3)
            if ext_forces is not None
            else None
        )
        fn = _require_fn(self._fns.vbd_step, 'fg_vbd_step')
        rc = fn(ctypes.c_void_p(self._handle), float(dt), int(substeps), _f64_ptr(ef_arr))
        _check_rc(self._fns.lib, rc, 'fg_vbd_step')

    def get_positions(self) -> np.ndarray:
        if not self._handle:
            raise RuntimeError('RustVbdTetSolver handle is closed')
        out = np.empty((self.n_verts, 3), dtype=np.float64)
        fn = _require_fn(self._fns.vbd_get_positions, 'fg_vbd_get_positions')
        rc = fn(ctypes.c_void_p(self._handle), _f64_ptr(out), self.n_verts)
        _check_rc(self._fns.lib, rc, 'fg_vbd_get_positions')
        return out

    def metrics(self) -> tuple[float, float]:
        """Return ``(min_z, min_det_F)``."""
        if not self._handle:
            raise RuntimeError('RustVbdTetSolver handle is closed')
        out = np.empty(2, dtype=np.float64)
        fn = _require_fn(self._fns.vbd_metrics, 'fg_vbd_metrics')
        rc = fn(ctypes.c_void_p(self._handle), _f64_ptr(out))
        _check_rc(self._fns.lib, rc, 'fg_vbd_metrics')
        return float(out[0]), float(out[1])

    def close(self) -> None:
        h = getattr(self, '_handle', None)
        if h:
            self._handle = None
            if self._fns.vbd_free is not None:
                self._fns.vbd_free(ctypes.c_void_p(h))

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> 'RustVbdTetSolver':
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class RustDfsphSolver:
    """Opaque handle wrapping Rust ``DfsphFluidSolverRs`` (incompressible DFSPH + buoyant bodies)."""

    def __init__(self, spec: dict[str, Any], *, lib_path: str | Path | None = None) -> None:
        self._fns = _get_wave_fns(lib_path)
        fn = _require_fn(self._fns.dfsph_create_json, 'fg_dfsph_create_json')
        handle = fn(json.dumps(spec).encode('utf-8'))
        if not handle:
            raise RuntimeError(f'fg_dfsph_create_json failed: {_last_error(self._fns.lib)}')
        self._handle: int | None = int(handle)
        self.n_particles = int(_require_fn(self._fns.dfsph_count, 'fg_dfsph_count')(ctypes.c_void_p(handle)))

    def step(self, dt: float = 0.0, *, substeps: int = 0, integrate_bodies: bool = True) -> None:
        if not self._handle:
            raise RuntimeError('RustDfsphSolver handle is closed')
        fn = _require_fn(self._fns.dfsph_step, 'fg_dfsph_step')
        rc = fn(ctypes.c_void_p(self._handle), float(dt), int(substeps), 1 if integrate_bodies else 0)
        _check_rc(self._fns.lib, rc, 'fg_dfsph_step')

    def get_positions(self) -> np.ndarray:
        if not self._handle:
            raise RuntimeError('RustDfsphSolver handle is closed')
        out = np.empty((self.n_particles, 3), dtype=np.float64)
        fn = _require_fn(self._fns.dfsph_get_positions, 'fg_dfsph_get_positions')
        rc = fn(ctypes.c_void_p(self._handle), _f64_ptr(out), self.n_particles)
        _check_rc(self._fns.lib, rc, 'fg_dfsph_get_positions')
        return out

    def count(self) -> int:
        if not self._handle:
            return 0
        return int(_require_fn(self._fns.dfsph_count, 'fg_dfsph_count')(ctypes.c_void_p(self._handle)))

    def close(self) -> None:
        h = getattr(self, '_handle', None)
        if h:
            self._handle = None
            if self._fns.dfsph_free is not None:
                self._fns.dfsph_free(ctypes.c_void_p(h))

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> 'RustDfsphSolver':
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class RustCosseratRodSolver:
    """Opaque handle wrapping Rust ``CosseratRodSolverRs`` (quaternion-framed XPBD rod)."""

    def __init__(
        self,
        n_nodes: int,
        length: float,
        *,
        axis: Sequence[float] = (1.0, 0.0, 0.0),
        origin: Sequence[float] = (0.0, 0.0, 0.5),
        twist_rad: float = 0.0,
        pin_root: bool = True,
        cfg: dict[str, Any] | None = None,
        lib_path: str | Path | None = None,
    ) -> None:
        self._fns = _get_wave_fns(lib_path)
        fn = _require_fn(self._fns.cosserat_create_straight, 'fg_cosserat_create_straight')
        ax = _as_vec3_f64(axis)
        orig = _as_vec3_f64(origin)
        cfg_bytes = json.dumps(cfg).encode('utf-8') if cfg is not None else None
        handle = fn(
            int(n_nodes),
            float(length),
            _f64_ptr(ax),
            _f64_ptr(orig),
            float(twist_rad),
            1 if pin_root else 0,
            cfg_bytes,
        )
        if not handle:
            raise RuntimeError(f'fg_cosserat_create_straight failed: {_last_error(self._fns.lib)}')
        self._handle: int | None = int(handle)
        self.n_nodes = int(n_nodes)
        self.n_elems = self.n_nodes - 1

    def step(
        self,
        dt: float = 0.0,
        *,
        substeps: int = 0,
        ext_forces: np.ndarray | None = None,
        ext_torques: np.ndarray | None = None,
    ) -> None:
        if not self._handle:
            raise RuntimeError('RustCosseratRodSolver handle is closed')
        ef_arr = (
            np.ascontiguousarray(ext_forces, dtype=np.float64).reshape(self.n_nodes, 3)
            if ext_forces is not None
            else None
        )
        et_arr = (
            np.ascontiguousarray(ext_torques, dtype=np.float64).reshape(self.n_elems, 3)
            if ext_torques is not None
            else None
        )
        fn = _require_fn(self._fns.cosserat_step, 'fg_cosserat_step')
        rc = fn(
            ctypes.c_void_p(self._handle),
            float(dt),
            int(substeps),
            _f64_ptr(ef_arr),
            _f64_ptr(et_arr),
        )
        _check_rc(self._fns.lib, rc, 'fg_cosserat_step')

    def get_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(positions [N, 3], quats_xyzw [N-1, 4])``."""
        if not self._handle:
            raise RuntimeError('RustCosseratRodSolver handle is closed')
        pos = np.empty((self.n_nodes, 3), dtype=np.float64)
        quat = np.empty((self.n_elems, 4), dtype=np.float64)
        fn = _require_fn(self._fns.cosserat_get_state, 'fg_cosserat_get_state')
        rc = fn(
            ctypes.c_void_p(self._handle),
            _f64_ptr(pos),
            self.n_nodes,
            _f64_ptr(quat),
            self.n_elems,
        )
        _check_rc(self._fns.lib, rc, 'fg_cosserat_get_state')
        return pos, quat

    def close(self) -> None:
        h = getattr(self, '_handle', None)
        if h:
            self._handle = None
            if self._fns.cosserat_free is not None:
                self._fns.cosserat_free(ctypes.c_void_p(h))

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> 'RustCosseratRodSolver':
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


# ============================================================================
# Zero-Python Rust NVRTC + CUDA Graph Wave Engines (`fg_wavegpu_*`)
# ============================================================================


class _RustWaveGpuBase:
    _PREFIX: str = ''

    def __init__(
        self,
        *,
        is_fp64: bool = True,
        device_ordinal: int = 0,
        extra_search_dirs: Sequence[str | Path] | None = None,
        lib_path: str | Path | None = None,
    ) -> None:
        self._fns = _get_wave_fns(lib_path)
        self.is_fp64 = bool(is_fp64)
        self.device_ordinal = int(device_ordinal)
        create_fn = _require_fn(getattr(self._fns, f'{self._PREFIX}_create'), f'fg_{self._PREFIX}_create')
        dirs_b = _search_dirs_bytes(extra_search_dirs)
        handle = create_fn(1 if self.is_fp64 else 0, self.device_ordinal, dirs_b)
        if not handle:
            raise RuntimeError(f'fg_{self._PREFIX}_create failed: {_last_error(self._fns.lib)}')
        self._handle: int | None = int(handle)
        self._free_fn = getattr(self._fns, f'{self._PREFIX}_free')

    def _stream_ptr(self, device: Any) -> ctypes.c_void_p:
        return ctypes.c_void_p(_current_torch_stream_ptr(device) if device is not None else 0)

    def close(self) -> None:
        h = getattr(self, '_handle', None)
        if h:
            self._handle = None
            if self._free_fn is not None:
                self._free_fn(ctypes.c_void_p(h))

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> Any:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class RustWaveGpuCcd(_RustWaveGpuBase):
    """Zero-Python Rust NVRTC CCD / TOI GPU engine (``fg_wavegpu_ccd_*``)."""

    _PREFIX = 'wavegpu_ccd'

    def launch_sphere_pair(self, params: FgWaveCcdSpherePairParams, device: Any = None) -> None:
        if not self._handle:
            raise RuntimeError('RustWaveGpuCcd handle is closed')
        fn = _require_fn(self._fns.wavegpu_ccd_solve_sphere_pair, 'fg_wavegpu_ccd_solve_sphere_pair')
        _check_rc(self._fns.lib, fn(ctypes.c_void_p(self._handle), ctypes.byref(params), self._stream_ptr(device)), 'fg_wavegpu_ccd_solve_sphere_pair')

    def launch_sphere_plane(self, params: FgWaveCcdSpherePlaneParams, device: Any = None) -> None:
        if not self._handle:
            raise RuntimeError('RustWaveGpuCcd handle is closed')
        fn = _require_fn(self._fns.wavegpu_ccd_solve_sphere_plane, 'fg_wavegpu_ccd_solve_sphere_plane')
        _check_rc(self._fns.lib, fn(ctypes.c_void_p(self._handle), ctypes.byref(params), self._stream_ptr(device)), 'fg_wavegpu_ccd_solve_sphere_plane')

    def launch_sphere_box(self, params: FgWaveCcdSphereBoxParams, device: Any = None) -> None:
        if not self._handle:
            raise RuntimeError('RustWaveGpuCcd handle is closed')
        fn = _require_fn(self._fns.wavegpu_ccd_solve_sphere_box, 'fg_wavegpu_ccd_solve_sphere_box')
        _check_rc(self._fns.lib, fn(ctypes.c_void_p(self._handle), ctypes.byref(params), self._stream_ptr(device)), 'fg_wavegpu_ccd_solve_sphere_box')

    def launch_capsule_plane(self, params: FgWaveCcdCapsulePlaneParams, device: Any = None) -> None:
        if not self._handle:
            raise RuntimeError('RustWaveGpuCcd handle is closed')
        fn = _require_fn(self._fns.wavegpu_ccd_solve_capsule_plane, 'fg_wavegpu_ccd_solve_capsule_plane')
        _check_rc(self._fns.lib, fn(ctypes.c_void_p(self._handle), ctypes.byref(params), self._stream_ptr(device)), 'fg_wavegpu_ccd_solve_capsule_plane')

    def launch_capsule_sphere(self, params: FgWaveCcdCapsuleSphereParams, device: Any = None) -> None:
        if not self._handle:
            raise RuntimeError('RustWaveGpuCcd handle is closed')
        fn = _require_fn(self._fns.wavegpu_ccd_solve_capsule_sphere, 'fg_wavegpu_ccd_solve_capsule_sphere')
        _check_rc(self._fns.lib, fn(ctypes.c_void_p(self._handle), ctypes.byref(params), self._stream_ptr(device)), 'fg_wavegpu_ccd_solve_capsule_sphere')

    def launch_capsule_box(self, params: FgWaveCcdCapsuleBoxParams, device: Any = None) -> None:
        if not self._handle:
            raise RuntimeError('RustWaveGpuCcd handle is closed')
        fn = _require_fn(self._fns.wavegpu_ccd_solve_capsule_box, 'fg_wavegpu_ccd_solve_capsule_box')
        _check_rc(self._fns.lib, fn(ctypes.c_void_p(self._handle), ctypes.byref(params), self._stream_ptr(device)), 'fg_wavegpu_ccd_solve_capsule_box')

    def launch_sphere_mesh(self, params: FgWaveCcdSphereMeshParams, device: Any = None) -> None:
        if not self._handle:
            raise RuntimeError('RustWaveGpuCcd handle is closed')
        fn = _require_fn(self._fns.wavegpu_ccd_solve_sphere_mesh, 'fg_wavegpu_ccd_solve_sphere_mesh')
        _check_rc(self._fns.lib, fn(ctypes.c_void_p(self._handle), ctypes.byref(params), self._stream_ptr(device)), 'fg_wavegpu_ccd_solve_sphere_mesh')

    def launch_sphere_sdf(self, params: FgWaveCcdSphereSdfParams, device: Any = None) -> None:
        if not self._handle:
            raise RuntimeError('RustWaveGpuCcd handle is closed')
        fn = _require_fn(self._fns.wavegpu_ccd_solve_sphere_sdf, 'fg_wavegpu_ccd_solve_sphere_sdf')
        _check_rc(self._fns.lib, fn(ctypes.c_void_p(self._handle), ctypes.byref(params), self._stream_ptr(device)), 'fg_wavegpu_ccd_solve_sphere_sdf')

    def solve_sphere_plane(
        self,
        a0: Any,
        a1: Any = None,
        radius: float | Any = 0.0,
        plane_normal: Sequence[float] = (0.0, 0.0, 1.0),
        plane_offset: float = 0.0,
        *,
        device: Any = None,
    ) -> Any:
        """Launch swept sphere-vs-plane CCD from either a ``FgWaveCcdSpherePlaneParams`` block
        or CUDA/array inputs ``(a0 [N,3], a1 [N,3], radius, plane_normal, plane_offset)``.
        """
        if isinstance(a0, FgWaveCcdSpherePlaneParams):
            self.launch_sphere_plane(a0, device=device)
            return None
        if torch is None or not torch.cuda.is_available():
            raise RuntimeError('solve_sphere_plane with tensors requires PyTorch CUDA')
        dtype = torch.float64 if self.is_fp64 else torch.float32
        dev = torch.device(device) if device is not None else torch.device(f'cuda:{self.device_ordinal}')
        ta0 = torch.as_tensor(a0, device=dev, dtype=dtype).reshape(-1, 3).contiguous()
        ta1 = torch.as_tensor(a1, device=dev, dtype=dtype).reshape(-1, 3).contiguous()
        n = int(ta0.shape[0])
        if ta1.shape != (n, 3):
            raise ValueError(f'Expected a1 shape ({n}, 3), got {tuple(ta1.shape)}')
        if isinstance(radius, torch.Tensor):
            tr = radius.to(device=dev, dtype=dtype).reshape(n).contiguous()
            r_buf = _tensor_ptr(tr)
            r_scalar = 0.0
        else:
            r_buf = 0
            r_scalar = float(radius)
        out_hit = torch.empty((n,), device=dev, dtype=torch.uint8)
        out_toi = torch.empty((n,), device=dev, dtype=dtype)
        out_pt = torch.empty((n, 3), device=dev, dtype=dtype)
        out_n = torch.empty((n, 3), device=dev, dtype=dtype)
        params = FgWaveCcdSpherePlaneParams(
            n=n,
            _pad=0,
            r_scalar=r_scalar,
            plane_normal=(ctypes.c_double * 3)(
                float(plane_normal[0]), float(plane_normal[1]), float(plane_normal[2])
            ),
            plane_offset=float(plane_offset),
            a0=_tensor_ptr(ta0),
            a1=_tensor_ptr(ta1),
            r_buf=r_buf,
            out_hit=_tensor_ptr(out_hit),
            out_toi=_tensor_ptr(out_toi),
            out_pt=_tensor_ptr(out_pt),
            out_n=_tensor_ptr(out_n),
        )
        self.launch_sphere_plane(params, device=dev)
        return out_hit.bool(), out_toi, out_pt, out_n


class RustWaveGpuTerramech(_RustWaveGpuBase):
    """Zero-Python Rust NVRTC + CUDA Graph deformable terramechanics engine."""

    _PREFIX = 'wavegpu_terramech'

    def step_many(self, params: FgTerramechGpuStepParams, n_steps: int = 1, device: Any = None) -> None:
        if not self._handle:
            raise RuntimeError('RustWaveGpuTerramech handle is closed')
        fn = _require_fn(self._fns.wavegpu_terramech_step_many, 'fg_wavegpu_terramech_step_many')
        rc = fn(ctypes.c_void_p(self._handle), ctypes.byref(params), int(n_steps), self._stream_ptr(device))
        _check_rc(self._fns.lib, rc, 'fg_wavegpu_terramech_step_many')

    def relax_avalanche(self, params: FgTerramechGpuStepParams, n_iters: int = 1, device: Any = None) -> None:
        if not self._handle:
            raise RuntimeError('RustWaveGpuTerramech handle is closed')
        fn = _require_fn(
            self._fns.wavegpu_terramech_relax_avalanche, 'fg_wavegpu_terramech_relax_avalanche'
        )
        rc = fn(ctypes.c_void_p(self._handle), ctypes.byref(params), int(n_iters), self._stream_ptr(device))
        _check_rc(self._fns.lib, rc, 'fg_wavegpu_terramech_relax_avalanche')

    def invalidate_graph(self) -> None:
        if self._handle:
            fn = _require_fn(
                self._fns.wavegpu_terramech_invalidate_graph, 'fg_wavegpu_terramech_invalidate_graph'
            )
            _check_rc(self._fns.lib, fn(ctypes.c_void_p(self._handle)), 'fg_wavegpu_terramech_invalidate_graph')


class RustWaveGpuVbd(_RustWaveGpuBase):
    """Zero-Python Rust NVRTC + CUDA Graph Stable Neo-Hookean Tet FEM VBD engine."""

    _PREFIX = 'wavegpu_vbd'

    def step_many(
        self,
        params: FgVbdTetGpuStepParams,
        n_steps: int = 1,
        *,
        sdf_buf_len: int | None = None,
        device: Any = None,
    ) -> None:
        if not self._handle:
            raise RuntimeError('RustWaveGpuVbd handle is closed')
        if sdf_buf_len is not None:
            fn = _require_fn(
                self._fns.wavegpu_vbd_step_many_sdf_len, 'fg_wavegpu_vbd_step_many_sdf_len'
            )
            rc = fn(
                ctypes.c_void_p(self._handle),
                ctypes.byref(params),
                int(n_steps),
                int(sdf_buf_len),
                self._stream_ptr(device),
            )
            _check_rc(self._fns.lib, rc, 'fg_wavegpu_vbd_step_many_sdf_len')
        else:
            fn = _require_fn(self._fns.wavegpu_vbd_step_many, 'fg_wavegpu_vbd_step_many')
            rc = fn(ctypes.c_void_p(self._handle), ctypes.byref(params), int(n_steps), self._stream_ptr(device))
            _check_rc(self._fns.lib, rc, 'fg_wavegpu_vbd_step_many')

    def step_multi_kernel(
        self,
        params: FgVbdTetGpuStepParams,
        color_starts: Sequence[int] | np.ndarray,
        color_counts: Sequence[int] | np.ndarray,
        x_k_scratch: int | Any,
        device: Any = None,
    ) -> None:
        if not self._handle:
            raise RuntimeError('RustWaveGpuVbd handle is closed')
        starts = np.ascontiguousarray(color_starts, dtype=np.int32).reshape(-1)
        counts = np.ascontiguousarray(color_counts, dtype=np.int32).reshape(-1)
        if starts.size != counts.size:
            raise ValueError(f'color_starts ({starts.size}) != color_counts ({counts.size})')
        fn = _require_fn(self._fns.wavegpu_vbd_step_multi_kernel, 'fg_wavegpu_vbd_step_multi_kernel')
        rc = fn(
            ctypes.c_void_p(self._handle),
            ctypes.byref(params),
            starts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(starts.size),
            ctypes.c_uint64(_tensor_ptr(x_k_scratch)),
            self._stream_ptr(device),
        )
        _check_rc(self._fns.lib, rc, 'fg_wavegpu_vbd_step_multi_kernel')

    def mega_smem_bytes(self, params: FgVbdTetGpuStepParams) -> int:
        if not self._handle:
            raise RuntimeError('RustWaveGpuVbd handle is closed')
        out = ctypes.c_size_t(0)
        fn = _require_fn(self._fns.wavegpu_vbd_mega_smem_bytes, 'fg_wavegpu_vbd_mega_smem_bytes')
        rc = fn(ctypes.c_void_p(self._handle), ctypes.byref(params), ctypes.byref(out))
        _check_rc(self._fns.lib, rc, 'fg_wavegpu_vbd_mega_smem_bytes')
        return int(out.value)

    def invalidate_graph(self) -> None:
        if self._handle:
            fn = _require_fn(self._fns.wavegpu_vbd_invalidate_graph, 'fg_wavegpu_vbd_invalidate_graph')
            _check_rc(self._fns.lib, fn(ctypes.c_void_p(self._handle)), 'fg_wavegpu_vbd_invalidate_graph')


class RustWaveGpuCosserat(_RustWaveGpuBase):
    """Zero-Python Rust NVRTC + CUDA Graph Cosserat elastic rod XPBD engine."""

    _PREFIX = 'wavegpu_cosserat'

    def step_many(
        self,
        params: FgCosseratRodGpuStepParams,
        n_steps: int = 1,
        *,
        sdf_buf_len: int | None = None,
        device: Any = None,
    ) -> None:
        if not self._handle:
            raise RuntimeError('RustWaveGpuCosserat handle is closed')
        if sdf_buf_len is not None:
            fn = _require_fn(
                self._fns.wavegpu_cosserat_step_many_sdf_len, 'fg_wavegpu_cosserat_step_many_sdf_len'
            )
            rc = fn(
                ctypes.c_void_p(self._handle),
                ctypes.byref(params),
                int(n_steps),
                int(sdf_buf_len),
                self._stream_ptr(device),
            )
            _check_rc(self._fns.lib, rc, 'fg_wavegpu_cosserat_step_many_sdf_len')
        else:
            fn = _require_fn(self._fns.wavegpu_cosserat_step_many, 'fg_wavegpu_cosserat_step_many')
            rc = fn(ctypes.c_void_p(self._handle), ctypes.byref(params), int(n_steps), self._stream_ptr(device))
            _check_rc(self._fns.lib, rc, 'fg_wavegpu_cosserat_step_many')

    def mega_smem_bytes(self, params: FgCosseratRodGpuStepParams) -> int:
        if not self._handle:
            raise RuntimeError('RustWaveGpuCosserat handle is closed')
        out = ctypes.c_size_t(0)
        fn = _require_fn(self._fns.wavegpu_cosserat_mega_smem_bytes, 'fg_wavegpu_cosserat_mega_smem_bytes')
        rc = fn(ctypes.c_void_p(self._handle), ctypes.byref(params), ctypes.byref(out))
        _check_rc(self._fns.lib, rc, 'fg_wavegpu_cosserat_mega_smem_bytes')
        return int(out.value)

    def invalidate_graph(self) -> None:
        if self._handle:
            fn = _require_fn(
                self._fns.wavegpu_cosserat_invalidate_graph, 'fg_wavegpu_cosserat_invalidate_graph'
            )
            _check_rc(self._fns.lib, fn(ctypes.c_void_p(self._handle)), 'fg_wavegpu_cosserat_invalidate_graph')
