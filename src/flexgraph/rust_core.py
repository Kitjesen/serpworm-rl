"""Unified Native Rust Core Bridge (`fg_ffi`) for FlexGraph Phase-6.

Exposes zero-build-dependency `ctypes` bindings over `rust/flexgraph-rs` (`fg_ffi.dll` /
`libfg_ffi.so`) for:
  1. Native Rust Zero-Fill Branching Sparse L^T D L Topology Compiler (`compile_topology_rust`)
  2. Native Rust FP64/FP32 Generalized-Coordinate Featherstone + 4D/6D Torsional-Rolling Delassus
     PGS + Split-Impulse + Joint `frictionloss` + Persistent Warm-Start Solver
     (`RustFeatherstoneSolver`) and Rayon Parallel Multi-Env Batch Pool
     (`RustFeatherstoneBatchSolver`)
  3. Native Rust Zero-`nvcc` Dynamic NVRTC + CUDA Driver API Runtime (`RustNvrtcRuntime`,
     `RustCudaModule`, `compile_cuda_kernel_rust`, `run_rust_nvrtc_selftest`)
"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import sys
import threading
from typing import Any, Sequence

import numpy as np

try:
    import torch
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from flexgraph.featherstone.tree import (
    ArticulationTree,
    CapsuleColliderSpec,
    compile_articulation_tree,
    resolve_frictionloss_for_tree,
)
from flexgraph.graph import RigidFlexGraph
from flexgraph.sdf_world import ComposableSDFWorld

__all__ = [
    'RustCudaModule',
    'RustDemGpuDriver',
    'RustFeatherstoneBatchSolver',
    'RustFeatherstoneSolver',
    'RustGrassGpuDriver',
    'RustMpmGpuDriver',
    'RustNvrtcRuntime',
    'compile_cuda_kernel_rust',
    'compile_topology_rust',
    'find_flexgraph_ffi_lib',
    'graph_to_topology_input_dict',
    'is_rust_core_available',
    'is_rust_terrain_gpu_available',
    'load_rust_core_ffi',
    'probe_rust_nvrtc',
    'run_rust_nvrtc_selftest',
    'tree_to_rust_json',
]

_LIB_CACHE_LOCK = threading.RLock()
_CDLL_CACHE: dict[str, ctypes.CDLL] = {}
_CACHED_LIB_PATH: Path | None = None
_CACHED_CDLL: ctypes.CDLL | None = None


class _FgFsDims(ctypes.Structure):
    _fields_ = [
        ('n_bodies', ctypes.c_uint32),
        ('n_q', ctypes.c_uint32),
        ('n_v', ctypes.c_uint32),
        ('n_act', ctypes.c_uint32),
        ('n_feet', ctypes.c_uint32),
        ('n_colliders', ctypes.c_uint32),
        ('nnz_ltdl', ctypes.c_uint32),
        ('is_f32', ctypes.c_uint32),
    ]


class _FgFsStepDiag(ctypes.Structure):
    _fields_ = [
        ('active_contacts', ctypes.c_size_t),
        ('warm_start_hits', ctypes.c_size_t),
        ('max_penetration_m', ctypes.c_double),
        ('total_normal_impulse', ctypes.c_double),
    ]


class _FgGrassGpuStepParams(ctypes.Structure):
    _fields_ = [
        ('batch', ctypes.c_int32),
        ('n_blades', ctypes.c_int32),
        ('nx_s', ctypes.c_int32),
        ('ny_s', ctypes.c_int32),
        ('n_sub', ctypes.c_int32),
        ('include_rootmat', ctypes.c_uint32),
        ('has_ext_tip', ctypes.c_uint32),
        ('soil_flat', ctypes.c_uint32),
        ('_pad_g', ctypes.c_uint32),
        ('n_b', ctypes.c_int32),
        ('n_c', ctypes.c_int32),
        ('n_box', ctypes.c_int32),
        ('has_aniso', ctypes.c_int32),
        ('n_sc', ctypes.c_int32),
        ('dt_sub', ctypes.c_double),
        ('dt_wrench', ctypes.c_double),
        ('ox_s', ctypes.c_double),
        ('oy_s', ctypes.c_double),
        ('dx_s', ctypes.c_double),
        ('dy_s', ctypes.c_double),
        ('inv_dx_s', ctypes.c_double),
        ('inv_dy_s', ctypes.c_double),
        ('soil_z0', ctypes.c_double),
        ('bw_k', ctypes.c_double),
        ('bw_n', ctypes.c_double),
        ('soil_damp', ctypes.c_double),
        ('soil_col_mass_per_m2', ctypes.c_double),
        ('mat_k_restore', ctypes.c_double),
        ('mat_damp', ctypes.c_double),
        ('plastic_yield_m', ctypes.c_double),
        ('plastic_ratio', ctypes.c_double),
        ('max_sink_m', ctypes.c_double),
        ('soil_mu', ctypes.c_double),
        ('strip_mu', ctypes.c_double),
        ('blade_radius', ctypes.c_double),
        ('blade_mass_kg', ctypes.c_double),
        ('hinge_damp_ratio', ctypes.c_double),
        ('k_contact', ctypes.c_double),
        ('c_contact', ctypes.c_double),
        ('mu_stem', ctypes.c_double),
        ('plastic_yield_rad', ctypes.c_double),
        ('plastic_gain', ctypes.c_double),
        ('plastic_max_frac', ctypes.c_double),
        ('max_tilt_rad', ctypes.c_double),
        ('ext_tip_force', ctypes.c_uint64),
        ('root_xy', ctypes.c_uint64),
        ('blade_len', ctypes.c_uint64),
        ('blade_ei', ctypes.c_uint64),
        ('dpsi_nat', ctypes.c_uint64),
        ('soil_z', ctypes.c_uint64),
        ('soil_vz', ctypes.c_uint64),
        ('soil_pl', ctypes.c_uint64),
        ('dpsi', ctypes.c_uint64),
        ('dpsi_dot', ctypes.c_uint64),
        ('dpsi_pl', ctypes.c_uint64),
        ('body_x', ctypes.c_uint64),
        ('body_v', ctypes.c_uint64),
        ('body_r', ctypes.c_uint64),
        ('cap_a', ctypes.c_uint64),
        ('cap_b', ctypes.c_uint64),
        ('cap_r', ctypes.c_uint64),
        ('cap_owner', ctypes.c_uint64),
        ('box_p', ctypes.c_uint64),
        ('box_q', ctypes.c_uint64),
        ('box_h', ctypes.c_uint64),
        ('box_owner', ctypes.c_uint64),
        ('box_aniso_mu', ctypes.c_uint64),
        ('box_aabb', ctypes.c_uint64),
        ('sc_a', ctypes.c_uint64),
        ('sc_b', ctypes.c_uint64),
        ('sc_r', ctypes.c_uint64),
        ('sc_oa', ctypes.c_uint64),
        ('sc_ob', ctypes.c_uint64),
        ('sc_u0', ctypes.c_uint64),
        ('sc_u1', ctypes.c_uint64),
        ('strip_aabb', ctypes.c_uint64),
        ('body_wrench', ctypes.c_uint64),
    ]


class _FgDemGpuStepParams(ctypes.Structure):
    _fields_ = [
        ('batch', ctypes.c_int32),
        ('n_particles', ctypes.c_int32),
        ('m_buckets', ctypes.c_int32),
        ('n_sub', ctypes.c_int32),
        ('hash_interval', ctypes.c_int32),
        ('enable_sleep', ctypes.c_int32),
        ('sleep_calm_ticks', ctypes.c_int32),
        ('n_b', ctypes.c_int32),
        ('n_c', ctypes.c_int32),
        ('n_box', ctypes.c_int32),
        ('has_aniso', ctypes.c_int32),
        ('n_sc', ctypes.c_int32),
        ('dt_sub', ctypes.c_double),
        ('dt_wrench', ctypes.c_double),
        ('inv_cell_size', ctypes.c_double),
        ('gx', ctypes.c_double),
        ('gy', ctypes.c_double),
        ('gz', ctypes.c_double),
        ('e_star', ctypes.c_double),
        ('g_star', ctypes.c_double),
        ('beta_e', ctypes.c_double),
        ('mu_pp', ctypes.c_double),
        ('mu_roll', ctypes.c_double),
        ('e_star_wall', ctypes.c_double),
        ('mu_wall', ctypes.c_double),
        ('sleep_wake_v', ctypes.c_double),
        ('linear_damp', ctypes.c_double),
        ('angular_damp', ctypes.c_double),
        ('max_speed', ctypes.c_double),
        ('sleep_v', ctypes.c_double),
        ('sleep_w', ctypes.c_double),
        ('sleep_a', ctypes.c_double),
        ('body_mu', ctypes.c_double),
        ('body_restitution', ctypes.c_double),
        ('body_k', ctypes.c_double),
        ('body_c', ctypes.c_double),
        ('strip_mu', ctypes.c_double),
        ('radii', ctypes.c_uint64),
        ('mass', ctypes.c_uint64),
        ('x', ctypes.c_uint64),
        ('sleep_ref_x', ctypes.c_uint64),
        ('v', ctypes.c_uint64),
        ('omega', ctypes.c_uint64),
        ('q', ctypes.c_uint64),
        ('f_buf', ctypes.c_uint64),
        ('tau_buf', ctypes.c_uint64),
        ('cell_head', ctypes.c_uint64),
        ('cell_next', ctypes.c_uint64),
        ('cell_coord', ctypes.c_uint64),
        ('awake', ctypes.c_uint64),
        ('wake_next', ctypes.c_uint64),
        ('calm_steps', ctypes.c_uint64),
        ('sdf_buf', ctypes.c_uint64),
        ('body_x', ctypes.c_uint64),
        ('body_v', ctypes.c_uint64),
        ('body_r', ctypes.c_uint64),
        ('body_m', ctypes.c_uint64),
        ('cap_a', ctypes.c_uint64),
        ('cap_b', ctypes.c_uint64),
        ('cap_r', ctypes.c_uint64),
        ('cap_owner', ctypes.c_uint64),
        ('box_p', ctypes.c_uint64),
        ('box_q', ctypes.c_uint64),
        ('box_h', ctypes.c_uint64),
        ('box_owner', ctypes.c_uint64),
        ('box_aniso_mu', ctypes.c_uint64),
        ('sc_a', ctypes.c_uint64),
        ('sc_b', ctypes.c_uint64),
        ('sc_r', ctypes.c_uint64),
        ('sc_oa', ctypes.c_uint64),
        ('sc_ob', ctypes.c_uint64),
        ('sc_u0', ctypes.c_uint64),
        ('sc_u1', ctypes.c_uint64),
        ('strip_aabb', ctypes.c_uint64),
        ('body_wrench', ctypes.c_uint64),
    ]


class _FgMpmGpuStepParams(ctypes.Structure):
    _fields_ = [
        ('batch', ctypes.c_int32),
        ('n_particles', ctypes.c_int32),
        ('nx', ctypes.c_int32),
        ('ny', ctypes.c_int32),
        ('nz', ctypes.c_int32),
        ('n_sub', ctypes.c_int32),
        ('enable_domain_walls', ctypes.c_int32),
        ('use_g2p2g', ctypes.c_int32),
        ('n_b', ctypes.c_int32),
        ('n_c', ctypes.c_int32),
        ('n_box', ctypes.c_int32),
        ('has_aniso', ctypes.c_int32),
        ('n_sc', ctypes.c_int32),
        ('use_sparse', ctypes.c_int32),
        ('ox', ctypes.c_double),
        ('oy', ctypes.c_double),
        ('oz', ctypes.c_double),
        ('dx', ctypes.c_double),
        ('inv_dx', ctypes.c_double),
        ('dt_sub', ctypes.c_double),
        ('dt_wrench', ctypes.c_double),
        ('p_mass', ctypes.c_double),
        ('p_vol0', ctypes.c_double),
        ('mu', ctypes.c_double),
        ('lam', ctypes.c_double),
        ('alpha_dp', ctypes.c_double),
        ('cohesion', ctypes.c_double),
        ('gx', ctypes.c_double),
        ('gy', ctypes.c_double),
        ('gz', ctypes.c_double),
        ('grid_damp', ctypes.c_double),
        ('sdf_mu', ctypes.c_double),
        ('sdf_margin', ctypes.c_double),
        ('body_mu', ctypes.c_double),
        ('body_restitution', ctypes.c_double),
        ('body_k', ctypes.c_double),
        ('body_c', ctypes.c_double),
        ('strip_mu', ctypes.c_double),
        ('x', ctypes.c_uint64),
        ('v', ctypes.c_uint64),
        ('c_mat', ctypes.c_uint64),
        ('f_mat', ctypes.c_uint64),
        ('vc', ctypes.c_uint64),
        ('grid_m_a', ctypes.c_uint64),
        ('grid_v_a', ctypes.c_uint64),
        ('grid_m_b', ctypes.c_uint64),
        ('grid_v_b', ctypes.c_uint64),
        ('grid_mv_a', ctypes.c_uint64),
        ('grid_mv_b', ctypes.c_uint64),
        ('active_cells_a', ctypes.c_uint64),
        ('active_cells_b', ctypes.c_uint64),
        ('active_count_a', ctypes.c_uint64),
        ('active_count_b', ctypes.c_uint64),
        ('diag_counters', ctypes.c_uint64),
        ('sdf_buf', ctypes.c_uint64),
        ('body_x', ctypes.c_uint64),
        ('body_v', ctypes.c_uint64),
        ('body_r', ctypes.c_uint64),
        ('body_m', ctypes.c_uint64),
        ('cap_a', ctypes.c_uint64),
        ('cap_b', ctypes.c_uint64),
        ('cap_r', ctypes.c_uint64),
        ('cap_owner', ctypes.c_uint64),
        ('box_p', ctypes.c_uint64),
        ('box_q', ctypes.c_uint64),
        ('box_h', ctypes.c_uint64),
        ('box_owner', ctypes.c_uint64),
        ('box_aniso_mu', ctypes.c_uint64),
        ('box_aabb', ctypes.c_uint64),
        ('sc_a', ctypes.c_uint64),
        ('sc_b', ctypes.c_uint64),
        ('sc_r', ctypes.c_uint64),
        ('sc_oa', ctypes.c_uint64),
        ('sc_ob', ctypes.c_uint64),
        ('sc_u0', ctypes.c_uint64),
        ('sc_u1', ctypes.c_uint64),
        ('strip_aabb', ctypes.c_uint64),
        ('body_wrench', ctypes.c_uint64),
    ]


def _default_torch_lib_dirs() -> list[str]:
    dirs: list[str] = []
    if torch is not None:
        try:
            tlib = Path(torch.__file__).resolve().parent / 'lib'
            if tlib.is_dir():
                dirs.append(str(tlib))
        except Exception:
            pass
    return dirs


def find_flexgraph_ffi_lib(extra_paths: Sequence[str | Path] | None = None) -> Path | None:
    """Locate the compiled `fg_ffi` shared library (`.dll` / `.so` / `.dylib`)."""
    if sys.platform.startswith('win'):
        lib_names = ('fg_ffi.dll',)
    elif sys.platform == 'darwin':
        lib_names = ('libfg_ffi.dylib',)
    else:
        lib_names = ('libfg_ffi.so',)

    candidates: list[Path] = []
    if extra_paths:
        for p in extra_paths:
            pp = Path(p)
            if pp.is_file():
                candidates.append(pp)
            elif pp.is_dir():
                for nm in lib_names:
                    candidates.append(pp / nm)

    env_p = os.environ.get('FLEXGRAPH_FFI_PATH')
    if env_p:
        ep = Path(env_p)
        if ep.is_file():
            candidates.append(ep)
        elif ep.is_dir():
            for nm in lib_names:
                candidates.append(ep / nm)

    # Repo-relative target/release and target/debug
    repo_root = Path(__file__).resolve().parents[2]
    for profile in ('release', 'debug'):
        for nm in lib_names:
            candidates.append(repo_root / 'rust' / 'flexgraph-rs' / 'target' / profile / nm)

    # Installed flexgraph_rs package candidates if present
    try:
        from flexgraph_rs._ffi import discover_native_candidates

        candidates.extend(discover_native_candidates())
    except Exception:
        pass

    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def _bind_rust_core_symbols(lib: ctypes.CDLL) -> ctypes.CDLL:
    c_void_p = ctypes.c_void_p
    c_char_p = ctypes.c_char_p
    c_int = ctypes.c_int
    c_uint8 = ctypes.c_uint8
    c_uint32 = ctypes.c_uint32
    c_size_t = ctypes.c_size_t
    c_double = ctypes.c_double
    p_double = ctypes.POINTER(c_double)
    p_uint8 = ctypes.POINTER(c_uint8)
    p_size_t = ctypes.POINTER(c_size_t)
    p_dims = ctypes.POINTER(_FgFsDims)
    p_diag = ctypes.POINTER(_FgFsStepDiag)

    lib.fg_ffi_abi_version.argtypes = []
    lib.fg_ffi_abi_version.restype = c_uint32
    lib.fg_last_error.argtypes = []
    lib.fg_last_error.restype = c_char_p
    lib.fg_string_free.argtypes = [c_void_p]
    lib.fg_string_free.restype = None
    lib.fg_bytes_free.argtypes = [c_void_p, c_size_t]
    lib.fg_bytes_free.restype = None

    # Topology compiler
    lib.fg_topo_compile_json.argtypes = [c_char_p]
    lib.fg_topo_compile_json.restype = c_void_p

    # Single Featherstone solver
    lib.fg_fs_create_from_json.argtypes = [c_char_p, c_char_p, c_char_p, c_uint8]
    lib.fg_fs_create_from_json.restype = c_void_p
    lib.fg_fs_free.argtypes = [c_void_p]
    lib.fg_fs_free.restype = None
    lib.fg_fs_dims.argtypes = [c_void_p, p_dims]
    lib.fg_fs_dims.restype = c_int
    lib.fg_fs_reset.argtypes = [c_void_p]
    lib.fg_fs_reset.restype = c_int
    lib.fg_fs_set_state.argtypes = [c_void_p, p_double, c_size_t, p_double, c_size_t]
    lib.fg_fs_set_state.restype = c_int
    lib.fg_fs_set_targets.argtypes = [c_void_p, p_double, c_size_t]
    lib.fg_fs_set_targets.restype = c_int
    lib.fg_fs_set_scales.argtypes = [c_void_p, c_double, c_double, c_double, c_double]
    lib.fg_fs_set_scales.restype = c_int
    lib.fg_fs_step.argtypes = [c_void_p, c_size_t, c_double, p_diag]
    lib.fg_fs_step.restype = c_int
    lib.fg_fs_get_state.argtypes = [
        c_void_p,
        p_double,
        p_double,
        p_double,
        p_double,
        p_double,
        p_double,
        p_double,
    ]
    lib.fg_fs_get_state.restype = c_int
    lib.fg_fs_eval_dynamics.argtypes = [c_void_p, p_double, p_double, p_double, p_double]
    lib.fg_fs_eval_dynamics.restype = c_int

    # Rayon Featherstone batch pool
    lib.fg_fs_batch_create_from_json.argtypes = [c_char_p, c_char_p, c_char_p, c_size_t, c_uint8]
    lib.fg_fs_batch_create_from_json.restype = c_void_p
    lib.fg_fs_batch_free.argtypes = [c_void_p]
    lib.fg_fs_batch_free.restype = None
    lib.fg_fs_batch_dims.argtypes = [c_void_p, p_size_t, p_dims]
    lib.fg_fs_batch_dims.restype = c_int
    lib.fg_fs_batch_reset_mask.argtypes = [c_void_p, p_uint8, c_size_t]
    lib.fg_fs_batch_reset_mask.restype = c_int
    lib.fg_fs_batch_set_states.argtypes = [c_void_p, p_double, p_double]
    lib.fg_fs_batch_set_states.restype = c_int
    lib.fg_fs_batch_step_parallel.argtypes = [
        c_void_p,
        p_double,
        c_size_t,
        c_size_t,
        p_double,
        p_double,
        p_double,
    ]
    lib.fg_fs_batch_step_parallel.restype = c_int

    # Native Rust NVRTC + CUDA Driver API
    lib.fg_nvrtc_probe_json.argtypes = [c_char_p]
    lib.fg_nvrtc_probe_json.restype = c_void_p
    lib.fg_nvrtc_compile_cached_json.argtypes = [
        c_char_p,
        c_char_p,
        c_char_p,
        c_char_p,
        c_char_p,
        c_char_p,
        c_uint8,
        ctypes.POINTER(c_void_p),
        p_size_t,
    ]
    lib.fg_nvrtc_compile_cached_json.restype = c_void_p
    lib.fg_nvrtc_run_selftest_json.argtypes = [c_size_t, c_char_p, c_char_p]
    lib.fg_nvrtc_run_selftest_json.restype = c_void_p
    lib.fg_nvrtc_module_load.argtypes = [p_uint8, c_size_t, c_char_p]
    lib.fg_nvrtc_module_load.restype = c_void_p
    lib.fg_nvrtc_module_free.argtypes = [c_void_p]
    lib.fg_nvrtc_module_free.restype = None
    lib.fg_nvrtc_module_launch.argtypes = [
        c_void_p,
        c_char_p,
        c_uint32,
        c_uint32,
        c_uint32,
        c_uint32,
        c_uint32,
        c_uint32,
        c_uint32,
        c_void_p,
        ctypes.POINTER(c_void_p),
        c_size_t,
        c_uint8,
    ]
    lib.fg_nvrtc_module_launch.restype = c_int

    # Native Rust CUDA Graph Terrain Engines (v3; guarded for older DLL compatibility)
    if hasattr(lib, 'fg_gpu_grass_create'):
        lib.fg_gpu_grass_create.argtypes = [c_char_p, c_char_p, c_uint32, c_int, c_char_p]
        lib.fg_gpu_grass_create.restype = c_void_p
        lib.fg_gpu_grass_step_many.argtypes = [
            c_void_p,
            ctypes.POINTER(_FgGrassGpuStepParams),
            c_size_t,
            c_void_p,
        ]
        lib.fg_gpu_grass_step_many.restype = c_int
        lib.fg_gpu_grass_invalidate_graph.argtypes = [c_void_p]
        lib.fg_gpu_grass_invalidate_graph.restype = c_int
        lib.fg_gpu_grass_free.argtypes = [c_void_p]
        lib.fg_gpu_grass_free.restype = None

    if hasattr(lib, 'fg_gpu_dem_create'):
        lib.fg_gpu_dem_create.argtypes = [c_char_p, c_char_p, c_uint32, c_int, c_char_p]
        lib.fg_gpu_dem_create.restype = c_void_p
        lib.fg_gpu_dem_step_many.argtypes = [
            c_void_p,
            ctypes.POINTER(_FgDemGpuStepParams),
            c_size_t,
            c_void_p,
        ]
        lib.fg_gpu_dem_step_many.restype = c_int
        lib.fg_gpu_dem_invalidate_graph.argtypes = [c_void_p]
        lib.fg_gpu_dem_invalidate_graph.restype = c_int
        lib.fg_gpu_dem_free.argtypes = [c_void_p]
        lib.fg_gpu_dem_free.restype = None

    if hasattr(lib, 'fg_gpu_mpm_create'):
        lib.fg_gpu_mpm_create.argtypes = [c_char_p, c_char_p, c_uint32, c_int, c_char_p]
        lib.fg_gpu_mpm_create.restype = c_void_p
        lib.fg_gpu_mpm_step_many.argtypes = [
            c_void_p,
            ctypes.POINTER(_FgMpmGpuStepParams),
            c_size_t,
            c_void_p,
        ]
        lib.fg_gpu_mpm_step_many.restype = c_int
        lib.fg_gpu_mpm_invalidate_graph.argtypes = [c_void_p]
        lib.fg_gpu_mpm_invalidate_graph.restype = c_int
        lib.fg_gpu_mpm_free.argtypes = [c_void_p]
        lib.fg_gpu_mpm_free.restype = None

    return lib


def _norm_lib_key(path: Path) -> str:
    return os.path.normcase(str(path.resolve()))


def load_rust_core_ffi(lib_path: str | Path | None = None) -> ctypes.CDLL:
    """Load and bind the native `fg_ffi` shared library (thread-safe path-keyed cache)."""
    global _CACHED_LIB_PATH, _CACHED_CDLL
    with _LIB_CACHE_LOCK:
        if lib_path is None and _CACHED_CDLL is not None:
            return _CACHED_CDLL

        resolved = Path(lib_path).resolve() if lib_path is not None else find_flexgraph_ffi_lib()
        if resolved is None or not resolved.is_file():
            raise FileNotFoundError(
                'Could not locate fg_ffi native library. Build with `cargo build --release -p fg-ffi`.'
            )

        key = _norm_lib_key(resolved)
        cached = _CDLL_CACHE.get(key)
        if cached is not None:
            if lib_path is None:
                _CACHED_LIB_PATH = resolved
                _CACHED_CDLL = cached
            return cached

        cdll = ctypes.CDLL(str(resolved))
        _bind_rust_core_symbols(cdll)
        _CDLL_CACHE[key] = cdll
        if lib_path is None:
            _CACHED_LIB_PATH = resolved
            _CACHED_CDLL = cdll
        return cdll


def is_rust_core_available(lib_path: str | Path | None = None) -> bool:
    """Return True if `fg_ffi` is built and exports Phase-6 Rust Core symbols."""
    try:
        load_rust_core_ffi(lib_path)
        return True
    except Exception:
        return False


def _last_error(lib: ctypes.CDLL) -> str:
    raw = lib.fg_last_error()
    return raw.decode('utf-8', errors='replace') if raw else ''


def _take_rust_json_str(lib: ctypes.CDLL, ptr: int | None, context: str) -> str:
    if not ptr:
        raise RuntimeError(f'{context} failed: {_last_error(lib)}')
    try:
        raw = ctypes.cast(ptr, ctypes.c_char_p).value
        if raw is None:
            raise RuntimeError(f'{context} returned empty UTF-8 string')
        return raw.decode('utf-8')
    finally:
        lib.fg_string_free(ctypes.c_void_p(ptr))


def _f64_ptr(arr: np.ndarray | None) -> Any:
    if arr is None:
        return ctypes.POINTER(ctypes.c_double)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


# ============================================================================
# Graph / Tree / World Serialization Helpers
# ============================================================================


def graph_to_topology_input_dict(
    graph: RigidFlexGraph,
    *,
    box_colliders: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Convert a Python ``RigidFlexGraph`` into Rust ``GraphTopologyInput`` JSON schema."""
    bodies: list[dict[str, Any]] = []
    for bd in graph.bodies:
        imat3 = getattr(bd, 'inertia_mat3', None)
        bodies.append(
            {
                'name': str(bd.name),
                'mass_kg': float(bd.mass_kg),
                'inertia_diag': [float(v) for v in bd.inertia_diag],
                'inertia_mat3': [float(v) for v in imat3] if imat3 is not None and len(imat3) == 9 else None,
                'rest_pose_7d': [float(v) for v in bd.rest_pose_7d],
                'fixed': bool(bd.fixed),
                'collision_radius_m': float(bd.collision_radius_m),
                'com_local': [float(v) for v in getattr(bd, 'com_local', (0.0, 0.0, 0.0))],
                'rayleigh_alpha': float(getattr(bd, 'rayleigh_alpha', 0.05)),
            }
        )

    joints: list[dict[str, Any]] = []
    for jt in graph.joints:
        joints.append(
            {
                'name': str(jt.name),
                'body_a': int(jt.body_a),
                'body_b': int(jt.body_b),
                'joint_type': str(jt.joint_type),
                'anchor_a': [float(v) for v in jt.anchor_a],
                'anchor_b': [float(v) for v in getattr(jt, 'anchor_b', (0.0, 0.0, 0.0))],
                'axis_local': [float(v) for v in jt.axis_local],
                'rel_pose_quat': [float(v) for v in getattr(jt, 'rel_pose_quat', (0.0, 0.0, 0.0, 1.0))],
                'actuator_idx': int(jt.actuator_idx),
                'kp': float(jt.kp),
                'kd': float(jt.kd),
                'tau_max': float(jt.tau_max),
                'omega_max': float(jt.omega_max),
                'limits': [float(jt.limits[0]), float(jt.limits[1])] if jt.limits is not None else None,
            }
        )

    actuators = [{'name': str(a.name)} for a in graph.actuators]
    beams = [{'body_a': int(b.body_a), 'body_b': int(b.body_b)} for b in graph.beams]

    # Collect unshifted capsule colliders in graph body frame when present
    caps: list[dict[str, Any]] = []
    meta_caps = graph.metadata.get('capsule_colliders')
    if meta_caps:
        site_by_name = {s.name: idx for idx, s in enumerate(graph.contact_sites)}
        for idx, item in enumerate(meta_caps):
            if isinstance(item, CapsuleColliderSpec):
                sidx = item.site_idx if item.site_idx >= 0 else site_by_name.get(item.name, -1)
                caps.append(
                    {
                        'body_id': int(item.body_id),
                        'p_a': [float(v) for v in item.p_a],
                        'p_b': [float(v) for v in item.p_b],
                        'radius_m': float(item.radius_m),
                        'mu': float(item.mu),
                        'restitution': float(item.restitution),
                        'is_foot': bool(item.is_foot),
                        'name': str(item.name or f'col_{idx}'),
                        'site_idx': int(sidx),
                    }
                )
            elif isinstance(item, dict):
                pa = [float(v) for v in item['p_a']]
                pb = [float(v) for v in item.get('p_b', pa)]
                cname = str(item.get('name', f'col_{idx}'))
                sidx = int(item.get('site_idx', -1))
                if sidx < 0 and cname in site_by_name:
                    sidx = site_by_name[cname]
                caps.append(
                    {
                        'body_id': int(item['body_id']),
                        'p_a': pa,
                        'p_b': pb,
                        'radius_m': float(item['radius_m']),
                        'mu': float(item.get('mu', 0.8)),
                        'restitution': float(item.get('restitution', 0.0)),
                        'is_foot': bool(item.get('is_foot', False)),
                        'name': cname,
                        'site_idx': sidx,
                    }
                )

    return {
        'name': str(graph.name),
        'gravity': [float(v) for v in graph.gravity],
        'bodies': bodies,
        'joints': joints,
        'actuators': actuators,
        'beams': beams,
        'capsule_colliders': caps,
        'box_colliders': list(box_colliders) if box_colliders is not None else [],
        'default_joint_pos': {str(k): float(v) for k, v in graph.metadata.get('default_joint_pos', {}).items()},
        'joint_armature': {str(k): float(v) for k, v in graph.metadata.get('joint_armature', {}).items()},
        'default_armature': float(graph.metadata.get('default_armature', 0.0)),
        'joint_frictionloss': {str(k): float(v) for k, v in graph.metadata.get('joint_frictionloss', {}).items()},
        'default_frictionloss': float(graph.metadata.get('default_frictionloss', 0.0)),
    }


def tree_to_rust_json(
    tree: ArticulationTree,
    *,
    box_colliders: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Serialize a compiled Python ``ArticulationTree`` into Rust ``ArticulationTreeRs`` JSON."""
    payload = {
        'name': str(tree.name),
        'n_bodies': int(tree.n_bodies),
        'n_q': int(tree.n_q),
        'n_v': int(tree.n_v),
        'n_act': int(tree.n_act),
        'n_roots': int(tree.n_roots),
        'n_feet': int(tree.n_feet),
        'n_colliders': int(tree.n_colliders),
        'body_names': [str(s) for s in tree.body_names],
        'tree_to_graph_body': [int(v) for v in tree.tree_to_graph_body],
        'graph_to_tree_body': [int(v) for v in tree.graph_to_tree_body],
        'parent': [int(v) for v in tree.parent],
        'subtree_root': [int(v) for v in tree.subtree_root],
        'joint_type': [int(v) for v in tree.joint_type],
        'joint_names': [str(s) for s in tree.joint_names],
        'q_offset': [int(v) for v in tree.q_offset],
        'v_offset': [int(v) for v in tree.v_offset],
        'n_q_body': [int(v) for v in tree.n_q_body],
        'n_v_body': [int(v) for v in tree.n_v_body],
        'X_T_pos': [[float(x) for x in p] for p in tree.X_T_pos],
        'X_T_quat': [[float(x) for x in q] for q in tree.X_T_quat],
        'anchor_b': [[float(x) for x in a] for a in tree.anchor_b],
        'axis_local': [[float(x) for x in a] for a in tree.axis_local],
        'mass': [float(v) for v in tree.mass],
        'com': [[float(x) for x in c] for c in tree.com],
        'I_body': [[float(x) for x in m] for m in tree.I_body],
        'rayleigh_alpha': [float(v) for v in tree.rayleigh_alpha],
        'armature': [float(v) for v in tree.armature],
        'frictionloss': [float(v) for v in tree.frictionloss],
        'act_idx_of_body': [int(v) for v in tree.act_idx_of_body],
        'body_of_act': [int(v) for v in tree.body_of_act],
        'q_idx_of_act': [int(v) for v in tree.q_idx_of_act],
        'v_idx_of_act': [int(v) for v in tree.v_idx_of_act],
        'joint_idx_of_body': [int(v) for v in tree.joint_idx_of_body],
        'kp': [float(v) for v in tree.kp],
        'kd': [float(v) for v in tree.kd],
        'tau_max': [float(v) for v in tree.tau_max],
        'omega_max': [float(v) for v in tree.omega_max],
        'has_limits': [bool(v) for v in tree.has_limits],
        'q_min': [float(v) for v in tree.q_min],
        'q_max': [float(v) for v in tree.q_max],
        'q_default': [float(v) for v in tree.q_default],
        'act_default': [float(v) for v in tree.act_default],
        'act_names': [str(s) for s in tree.act_names],
        'dof_parent': [int(v) for v in tree.dof_parent],
        'ancestor_masks': [int(v) & ((1 << 64) - 1) for v in tree.ancestor_masks],
        'ltdl_row_ptr': [int(v) for v in tree.ltdl_row_ptr],
        'ltdl_col_idx': [int(v) for v in tree.ltdl_col_idx],
        'ltdl_pairs': [[int(a), int(b)] for (a, b) in tree.ltdl_pairs],
        'body_ancestors': [[int(x) for x in ch] for ch in tree.body_ancestors],
        'colliders': [
            {
                'body_id': int(c.body_id),
                'p_a': [float(x) for x in c.p_a],
                'p_b': [float(x) for x in c.p_b],
                'radius_m': float(c.radius_m),
                'mu': float(c.mu),
                'restitution': float(c.restitution),
                'is_foot': bool(c.is_foot),
                'name': str(c.name),
                'site_idx': int(c.site_idx),
            }
            for c in tree.colliders
        ],
        'box_colliders': list(box_colliders) if box_colliders is not None else [],
        'foot_collider_ids': [int(v) for v in tree.foot_collider_ids],
        'foot_names': [str(s) for s in tree.foot_names],
        'gravity': [float(v) for v in tree.gravity],
    }
    return json.dumps(payload)


def _serialize_sdf_primitive(prim: Any) -> dict[str, Any] | None:
    from flexgraph.sdf_world import (
        BoxObstacleSDF,
        CapsuleSDF,
        CylinderSDF,
        DifferenceSDF,
        HeightFieldSDF,
        IntersectionSDF,
        SmoothUnionSDF,
        SphereSDF,
        UnionSDF,
    )

    if isinstance(prim, HeightFieldSDF):
        return {
            'kind': 'height_field',
            'slope_x': float(prim.slope_x),
            'slope_y': float(prim.slope_y),
            'wave_amp': float(prim.wave_amp_m),
            'wave_kx': float(prim.wave_kx),
            'wave_ky': float(prim.wave_ky),
            'z_offset': float(prim.z_offset_m),
            'mat_id': int(prim.mat_id),
        }
    if isinstance(prim, SphereSDF):
        c = prim.center.detach().cpu().tolist()
        return {
            'kind': 'sphere',
            'center': [float(v) for v in c],
            'radius': float(prim.radius_m),
            'mat_id': int(prim.mat_id),
            'interior': bool(prim.interior),
        }
    if isinstance(prim, BoxObstacleSDF):
        c = prim.center.detach().cpu().tolist()
        he = prim.half_extents.detach().cpu().tolist()
        q = getattr(prim, 'quat', None)
        rot = [float(v) for v in q.detach().cpu().tolist()] if q is not None else [0.0, 0.0, 0.0, 1.0]
        return {
            'kind': 'box',
            'center': [float(v) for v in c],
            'rot': rot,
            'half_extents': [float(v) for v in he],
            'rounding': float(getattr(prim, 'rounding_m', 0.0)),
            'mat_id': int(prim.mat_id),
        }
    if isinstance(prim, CapsuleSDF):
        pa = prim.a.detach().cpu().tolist()
        pb = (prim.a + prim.ab).detach().cpu().tolist()
        return {
            'kind': 'capsule',
            'point_a': [float(v) for v in pa],
            'point_b': [float(v) for v in pb],
            'radius': float(prim.radius_m),
            'mat_id': int(prim.mat_id),
        }
    if isinstance(prim, CylinderSDF):
        c = prim.center.detach().cpu().tolist()
        ax = prim.axis.detach().cpu().tolist()
        return {
            'kind': 'cylinder',
            'center': [float(v) for v in c],
            'axis': [float(v) for v in ax],
            'radius': float(prim.radius_m),
            'half_height': float(prim.half_height_m),
            'mat_id': int(prim.mat_id),
            'interior': False,
        }
    if isinstance(prim, UnionSDF):
        ch = [_serialize_sdf_primitive(p) for p in prim.primitives]
        if all(x is not None for x in ch):
            return {'kind': 'union', 'children': ch}
    if isinstance(prim, SmoothUnionSDF):
        a = _serialize_sdf_primitive(prim.prim_a)
        b = _serialize_sdf_primitive(prim.prim_b)
        if a is not None and b is not None:
            return {'kind': 'smooth_union', 'a': a, 'b': b, 'k': float(prim.k)}
    if isinstance(prim, DifferenceSDF):
        a = _serialize_sdf_primitive(prim.base)
        b = _serialize_sdf_primitive(prim.cut)
        if a is not None and b is not None:
            return {'kind': 'difference', 'base': a, 'cut': b}
    if isinstance(prim, IntersectionSDF):
        a = _serialize_sdf_primitive(prim.prim_a)
        b = _serialize_sdf_primitive(prim.prim_b)
        if a is not None and b is not None:
            return {'kind': 'intersection', 'a': a, 'b': b}
    return None


def _world_to_rust_sdf_json(world: ComposableSDFWorld | None) -> tuple[bytes | None, list[float]]:
    if world is None:
        return None, [1.0, 0.225, 0.70, 1.125, 0.95]
    mu_scales = [float(m.mu_scale) for m in world.materials] if world.materials else [1.0]
    if world.primitives:
        prims = [_serialize_sdf_primitive(p) for p in world.primitives]
        if all(p is not None for p in prims):
            return json.dumps({'materials': [], 'primitives': prims}).encode('utf-8'), mu_scales
    try:
        from flexgraph.rust_backend import world_to_ffi_config_dict

        cfg_dict = world_to_ffi_config_dict(world)
        spec = cfg_dict.get('world_sdf_spec')
        if spec is not None:
            return json.dumps(spec).encode('utf-8'), mu_scales
    except Exception:
        pass
    return None, mu_scales


# ============================================================================
# 1. Native Rust Zero-Fill Branching Sparse L^T D L Topology Compiler
# ============================================================================


def compile_topology_rust(
    graph: RigidFlexGraph,
    *,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compile a ``RigidFlexGraph`` into zero-fill sparse L^T D L IR in pure Rust."""
    lib = load_rust_core_ffi(lib_path)
    payload = json.dumps(graph_to_topology_input_dict(graph)).encode('utf-8')
    ptr = lib.fg_topo_compile_json(payload)
    return json.loads(_take_rust_json_str(lib, ptr, 'fg_topo_compile_json'))


# ============================================================================
# 2. Native Rust Featherstone Single & Rayon Batch Solvers
# ============================================================================


class RustFeatherstoneSolver:
    """Native pure-Rust FP64/FP32 Featherstone + Sparse L^T D L + Delassus PGS Solver.

    Supports both single-environment (`batch=1`, default) and Rayon multi-environment parallel
    execution (`batch > 1`).
    """

    def __init__(
        self,
        graph_or_tree: RigidFlexGraph | ArticulationTree,
        world: ComposableSDFWorld | None = None,
        *,
        batch: int = 1,
        dt: float = 0.005,
        pgs_iters: int = 8,
        erp: float = 0.25,
        cfm: float = 1e-6,
        speculative_margin: float = 0.002,
        max_contacts: int = 24,
        max_baumgarte_vel: float = 2.0,
        condim: int = 3,
        torsional_mu: float = 0.0,
        rolling_mu: float = 0.0,
        split_impulse: bool = False,
        warm_start_factor: float = 0.0,
        warm_match_dist: float = 0.025,
        enable_body_body_contacts: bool = False,
        frictionloss: float | Sequence[float] | dict[str, float] | None = None,
        box_colliders: Sequence[dict[str, Any]] | None = None,
        precision: str = 'f64',
        lib_path: str | Path | None = None,
    ) -> None:
        if precision not in ('f64', 'f32'):
            raise ValueError(f"precision must be 'f64' or 'f32', got {precision!r}")
        if int(batch) < 1:
            raise ValueError(f'batch must be >= 1, got {batch}')
        self._lib = load_rust_core_ffi(lib_path)
        self.precision = precision
        self.batch = int(batch)
        self.tree = (
            graph_or_tree
            if isinstance(graph_or_tree, ArticulationTree)
            else compile_articulation_tree(graph_or_tree)
        )
        self.act_default = np.asarray(self.tree.act_default, dtype=np.float64)
        self.dt = float(dt)
        self._batch_delegate: RustFeatherstoneBatchSolver | None = None

        if self.batch > 1:
            self._batch_delegate = RustFeatherstoneBatchSolver(
                self.tree,
                world=world,
                batch_size=self.batch,
                dt=dt,
                pgs_iters=pgs_iters,
                erp=erp,
                cfm=cfm,
                speculative_margin=speculative_margin,
                max_contacts=max_contacts,
                max_baumgarte_vel=max_baumgarte_vel,
                condim=condim,
                torsional_mu=torsional_mu,
                rolling_mu=rolling_mu,
                split_impulse=split_impulse,
                warm_start_factor=warm_start_factor,
                warm_match_dist=warm_match_dist,
                enable_body_body_contacts=enable_body_body_contacts,
                frictionloss=frictionloss,
                box_colliders=box_colliders,
                precision=precision,
                lib_path=lib_path,
            )
            self._handle = ctypes.c_void_p(0)
            self.n_bodies = self._batch_delegate.n_bodies
            self.n_q = self._batch_delegate.n_q
            self.n_v = self._batch_delegate.n_v
            self.n_act = self._batch_delegate.n_act
            self.n_feet = int(self.tree.n_feet)
            self.n_colliders = int(self.tree.n_colliders)
            self.nnz_ltdl = len(self.tree.ltdl_pairs)
            self.q = self._batch_delegate.q
            self.qd = self._batch_delegate.qd
            self.x = self._batch_delegate.x
            self.v = np.zeros((self.batch, self.n_bodies, 6), dtype=np.float64)
            self.foot_contact_forces = np.zeros((self.batch, self.n_feet, 3), dtype=np.float64)
            self.body_contact_forces = np.zeros((self.batch, self.n_bodies, 3), dtype=np.float64)
            self.joint_torque = np.zeros((self.batch, self.n_act), dtype=np.float64)
            return

        fl_resolved = resolve_frictionloss_for_tree(self.tree, frictionloss)

        world_bytes, mu_scales = _world_to_rust_sdf_json(world)
        cfg_dict = {
            'dt': float(dt),
            'pgs_iters': int(pgs_iters),
            'erp': float(erp),
            'cfm': float(cfm),
            'speculative_margin': float(speculative_margin),
            'max_contacts': int(max_contacts),
            'max_baumgarte_vel': float(max_baumgarte_vel),
            'condim': int(condim),
            'torsional_mu': float(torsional_mu),
            'rolling_mu': float(rolling_mu),
            'split_impulse': bool(split_impulse),
            'warm_start_factor': float(warm_start_factor),
            'warm_match_dist': float(warm_match_dist),
            'enable_body_body_contacts': bool(enable_body_body_contacts),
            'frictionloss': [float(v) for v in fl_resolved],
            'mat_mu_scales': mu_scales,
        }

        tree_bytes = tree_to_rust_json(self.tree, box_colliders=box_colliders).encode('utf-8')
        cfg_bytes = json.dumps(cfg_dict).encode('utf-8')
        use_f32 = 1 if precision == 'f32' else 0

        handle = self._lib.fg_fs_create_from_json(tree_bytes, world_bytes, cfg_bytes, use_f32)
        if not handle:
            raise RuntimeError(f'fg_fs_create_from_json failed: {_last_error(self._lib)}')
        self._handle = ctypes.c_void_p(handle)

        dims = _FgFsDims()
        rc = self._lib.fg_fs_dims(self._handle, ctypes.byref(dims))
        if rc != 0:
            self.close()
            raise RuntimeError(f'fg_fs_dims failed ({rc}): {_last_error(self._lib)}')

        self.n_bodies = int(dims.n_bodies)
        self.n_q = int(dims.n_q)
        self.n_v = int(dims.n_v)
        self.n_act = int(dims.n_act)
        self.n_feet = int(dims.n_feet)
        self.n_colliders = int(dims.n_colliders)
        self.nnz_ltdl = int(dims.nnz_ltdl)

        # Pre-allocated contiguous NumPy state buffers
        self.q = np.zeros(self.n_q, dtype=np.float64)
        self.qd = np.zeros(self.n_v, dtype=np.float64)
        self.x = np.zeros((self.n_bodies, 7), dtype=np.float64)
        self.v = np.zeros((self.n_bodies, 6), dtype=np.float64)
        self.foot_contact_forces = np.zeros((self.n_feet, 3), dtype=np.float64)
        self.body_contact_forces = np.zeros((self.n_bodies, 3), dtype=np.float64)
        self.joint_torque = np.zeros(self.n_act, dtype=np.float64)
        self._pull_state()

    def _pull_state(self) -> None:
        if self._batch_delegate is not None:
            return
        rc = self._lib.fg_fs_get_state(
            self._handle,
            _f64_ptr(self.q),
            _f64_ptr(self.qd),
            _f64_ptr(self.x),
            _f64_ptr(self.v),
            _f64_ptr(self.foot_contact_forces) if self.n_feet > 0 else _f64_ptr(None),
            _f64_ptr(self.body_contact_forces),
            _f64_ptr(self.joint_torque) if self.n_act > 0 else _f64_ptr(None),
        )
        if rc != 0:
            raise RuntimeError(f'fg_fs_get_state failed ({rc}): {_last_error(self._lib)}')

    def reset(self, env_mask: Sequence[bool | int] | np.ndarray | None = None) -> None:
        if self._batch_delegate is not None:
            self._batch_delegate.reset(env_mask)
            return
        rc = self._lib.fg_fs_reset(self._handle)
        if rc != 0:
            raise RuntimeError(f'fg_fs_reset failed ({rc}): {_last_error(self._lib)}')
        self._pull_state()

    def set_state(self, q: Sequence[float] | np.ndarray, qd: Sequence[float] | np.ndarray) -> None:
        if self._batch_delegate is not None:
            self._batch_delegate.set_states(np.asarray(q, dtype=np.float64), np.asarray(qd, dtype=np.float64))
            return
        q_arr = np.ascontiguousarray(q, dtype=np.float64).reshape(-1)
        qd_arr = np.ascontiguousarray(qd, dtype=np.float64).reshape(-1)
        rc = self._lib.fg_fs_set_state(
            self._handle, _f64_ptr(q_arr), q_arr.size, _f64_ptr(qd_arr), qd_arr.size
        )
        if rc != 0:
            raise RuntimeError(f'fg_fs_set_state failed ({rc}): {_last_error(self._lib)}')
        self._pull_state()

    def set_targets(self, targets: Sequence[float] | np.ndarray) -> None:
        if self.n_act == 0 or self._batch_delegate is not None:
            return
        t_arr = np.ascontiguousarray(targets, dtype=np.float64).reshape(-1)
        rc = self._lib.fg_fs_set_targets(self._handle, _f64_ptr(t_arr), t_arr.size)
        if rc != 0:
            raise RuntimeError(f'fg_fs_set_targets failed ({rc}): {_last_error(self._lib)}')

    def set_scales(
        self,
        *,
        mass_scale: float = 1.0,
        mu_scale: float = 1.0,
        kp_scale: float = 1.0,
        kd_scale: float = 1.0,
    ) -> None:
        if self._batch_delegate is not None:
            return
        rc = self._lib.fg_fs_set_scales(
            self._handle,
            float(mass_scale),
            float(mu_scale),
            float(kp_scale),
            float(kd_scale),
        )
        if rc != 0:
            raise RuntimeError(f'fg_fs_set_scales failed ({rc}): {_last_error(self._lib)}')

    def step(
        self,
        targets: Sequence[float] | np.ndarray | None = None,
        steps: int = 1,
        *,
        dt: float | None = None,
    ) -> dict[str, Any]:
        if self._batch_delegate is not None:
            t_arr = np.asarray(targets, dtype=np.float64) if targets is not None else None
            if t_arr is not None and t_arr.ndim == 1 and self.n_act > 0 and t_arr.size == self.n_act:
                t_arr = np.broadcast_to(t_arr[None, :], (self.batch, self.n_act)).copy()
            self._batch_delegate.step(t_arr, steps=steps)
            return {'batch': self.batch, 'steps': int(steps)}
        if targets is not None:
            self.set_targets(targets)
        diag = _FgFsStepDiag()
        dt_arg = float(dt) if dt is not None else -1.0
        rc = self._lib.fg_fs_step(self._handle, int(steps), dt_arg, ctypes.byref(diag))
        if rc != 0:
            raise RuntimeError(f'fg_fs_step failed ({rc}): {_last_error(self._lib)}')
        self._pull_state()
        return {
            'active_contacts': int(diag.active_contacts),
            'warm_start_hits': int(diag.warm_start_hits),
            'max_penetration_m': float(diag.max_penetration_m),
            'total_normal_impulse': float(diag.total_normal_impulse),
        }

    def eval_dynamics(self) -> dict[str, np.ndarray]:
        """Evaluate RNEA `c_bias`, CRBA `M`, and sparse `L^T D L` factors at current `(q, qd)`."""
        if self._batch_delegate is not None:
            raise RuntimeError('eval_dynamics() is only supported for single-env batch=1 solvers')
        c_bias = np.zeros(self.n_v, dtype=np.float64)
        m_mat = np.zeros((self.n_v, self.n_v), dtype=np.float64)
        l_vals = np.zeros(self.nnz_ltdl, dtype=np.float64)
        d_vec = np.zeros(self.n_v, dtype=np.float64)
        rc = self._lib.fg_fs_eval_dynamics(
            self._handle,
            _f64_ptr(c_bias),
            _f64_ptr(m_mat),
            _f64_ptr(l_vals) if self.nnz_ltdl > 0 else _f64_ptr(None),
            _f64_ptr(d_vec),
        )
        if rc != 0:
            raise RuntimeError(f'fg_fs_eval_dynamics failed ({rc}): {_last_error(self._lib)}')
        return {'c_bias': c_bias, 'M': m_mat, 'L_vals': l_vals, 'D_vec': d_vec}

    def close(self) -> None:
        if getattr(self, '_batch_delegate', None) is not None:
            self._batch_delegate.close()  # type: ignore[union-attr]
            self._batch_delegate = None
        if getattr(self, '_handle', None) and self._handle.value:
            self._lib.fg_fs_free(self._handle)
            self._handle = ctypes.c_void_p(0)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> 'RustFeatherstoneSolver':
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class RustFeatherstoneBatchSolver:
    """Rayon-parallel multi-environment Rust Featherstone CPU batch solver."""

    def __init__(
        self,
        graph_or_tree: RigidFlexGraph | ArticulationTree,
        world: ComposableSDFWorld | None = None,
        *,
        batch_size: int = 16,
        dt: float = 0.005,
        pgs_iters: int = 8,
        erp: float = 0.25,
        cfm: float = 1e-6,
        speculative_margin: float = 0.002,
        max_contacts: int = 24,
        max_baumgarte_vel: float = 2.0,
        condim: int = 3,
        torsional_mu: float = 0.0,
        rolling_mu: float = 0.0,
        split_impulse: bool = False,
        warm_start_factor: float = 0.8,
        warm_match_dist: float = 0.025,
        enable_body_body_contacts: bool = False,
        frictionloss: float | Sequence[float] | dict[str, float] | None = None,
        box_colliders: Sequence[dict[str, Any]] | None = None,
        precision: str = 'f64',
        lib_path: str | Path | None = None,
    ) -> None:
        if precision not in ('f64', 'f32'):
            raise ValueError(f"precision must be 'f64' or 'f32', got {precision!r}")
        self._lib = load_rust_core_ffi(lib_path)
        self.precision = precision
        self.tree = (
            graph_or_tree
            if isinstance(graph_or_tree, ArticulationTree)
            else compile_articulation_tree(graph_or_tree)
        )
        fl_resolved = resolve_frictionloss_for_tree(self.tree, frictionloss)
        world_bytes, mu_scales = _world_to_rust_sdf_json(world)
        cfg_dict = {
            'dt': float(dt),
            'pgs_iters': int(pgs_iters),
            'erp': float(erp),
            'cfm': float(cfm),
            'speculative_margin': float(speculative_margin),
            'max_contacts': int(max_contacts),
            'max_baumgarte_vel': float(max_baumgarte_vel),
            'condim': int(condim),
            'torsional_mu': float(torsional_mu),
            'rolling_mu': float(rolling_mu),
            'split_impulse': bool(split_impulse),
            'warm_start_factor': float(warm_start_factor),
            'warm_match_dist': float(warm_match_dist),
            'enable_body_body_contacts': bool(enable_body_body_contacts),
            'frictionloss': [float(v) for v in fl_resolved],
            'mat_mu_scales': mu_scales,
        }
        tree_bytes = tree_to_rust_json(self.tree, box_colliders=box_colliders).encode('utf-8')
        cfg_bytes = json.dumps(cfg_dict).encode('utf-8')
        use_f32 = 1 if precision == 'f32' else 0

        handle = self._lib.fg_fs_batch_create_from_json(
            tree_bytes, world_bytes, cfg_bytes, int(batch_size), use_f32
        )
        if not handle:
            raise RuntimeError(f'fg_fs_batch_create_from_json failed: {_last_error(self._lib)}')
        self._handle = ctypes.c_void_p(handle)

        bsz = ctypes.c_size_t()
        dims = _FgFsDims()
        rc = self._lib.fg_fs_batch_dims(self._handle, ctypes.byref(bsz), ctypes.byref(dims))
        if rc != 0:
            self.close()
            raise RuntimeError(f'fg_fs_batch_dims failed ({rc}): {_last_error(self._lib)}')

        self.batch_size = int(bsz.value)
        self.n_bodies = int(dims.n_bodies)
        self.n_q = int(dims.n_q)
        self.n_v = int(dims.n_v)
        self.n_act = int(dims.n_act)
        self.dt = float(dt)

        self.q = np.zeros((self.batch_size, self.n_q), dtype=np.float64)
        self.qd = np.zeros((self.batch_size, self.n_v), dtype=np.float64)
        self.x = np.zeros((self.batch_size, self.n_bodies, 7), dtype=np.float64)

    def reset(self, env_mask: Sequence[bool | int] | np.ndarray | None = None) -> None:
        if env_mask is None:
            mask = np.ones(self.batch_size, dtype=np.uint8)
        else:
            mask = np.ascontiguousarray(env_mask, dtype=np.uint8).reshape(-1)
        rc = self._lib.fg_fs_batch_reset_mask(
            self._handle,
            mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            mask.size,
        )
        if rc != 0:
            raise RuntimeError(f'fg_fs_batch_reset_mask failed ({rc}): {_last_error(self._lib)}')

    def set_states(self, q_batch: np.ndarray, qd_batch: np.ndarray) -> None:
        qb = np.ascontiguousarray(q_batch, dtype=np.float64)
        qdb = np.ascontiguousarray(qd_batch, dtype=np.float64)
        if qb.shape != (self.batch_size, self.n_q) or qdb.shape != (self.batch_size, self.n_v):
            raise ValueError(
                f'Expected q {(self.batch_size, self.n_q)} & qd {(self.batch_size, self.n_v)}, '
                f'got {qb.shape} & {qdb.shape}'
            )
        rc = self._lib.fg_fs_batch_set_states(self._handle, _f64_ptr(qb), _f64_ptr(qdb))
        if rc != 0:
            raise RuntimeError(f'fg_fs_batch_set_states failed ({rc}): {_last_error(self._lib)}')

    def step(
        self,
        targets: np.ndarray | None = None,
        steps: int = 1,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Step all environments in parallel via Rayon and return `(q, qd, x)` views."""
        if targets is not None and self.n_act > 0:
            t_arr = np.ascontiguousarray(targets, dtype=np.float64).reshape(-1)
            t_ptr = _f64_ptr(t_arr)
            t_len = t_arr.size
        else:
            t_ptr = _f64_ptr(None)
            t_len = 0
        rc = self._lib.fg_fs_batch_step_parallel(
            self._handle,
            t_ptr,
            t_len,
            int(steps),
            _f64_ptr(self.q),
            _f64_ptr(self.qd),
            _f64_ptr(self.x),
        )
        if rc != 0:
            raise RuntimeError(f'fg_fs_batch_step_parallel failed ({rc}): {_last_error(self._lib)}')
        return self.q, self.qd, self.x

    def close(self) -> None:
        if getattr(self, '_handle', None):
            self._lib.fg_fs_batch_free(self._handle)
            self._handle = ctypes.c_void_p(0)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> 'RustFeatherstoneBatchSolver':
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


# ============================================================================
# 3. Native Rust Zero-`nvcc` Dynamic NVRTC + CUDA Driver API Bridge
# ============================================================================


class RustCudaModule:
    """CUDA module loaded by pure-Rust `cuModuleLoadData` and launchable via `cuLaunchKernel`."""

    def __init__(self, lib: ctypes.CDLL, handle: int) -> None:
        self._lib = lib
        self._handle = ctypes.c_void_p(handle)

    def launch(
        self,
        fn_name: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: Sequence[Any],
        *,
        shared_mem_bytes: int = 0,
        stream: int = 0,
        sync: bool = False,
    ) -> None:
        """Launch a kernel with ctypes scalars / pointers or PyTorch CUDA tensors."""
        kept: list[Any] = []
        for item in args:
            if torch is not None and isinstance(item, torch.Tensor):
                kept.append(ctypes.c_uint64(int(item.data_ptr())))
            elif isinstance(item, ctypes._SimpleCData):
                kept.append(item)
            elif isinstance(item, int):
                kept.append(ctypes.c_int32(item))
            elif isinstance(item, float):
                kept.append(ctypes.c_double(item))
            else:
                raise TypeError(f'Unsupported CUDA kernel arg type: {type(item)!r}')

        param_ptrs = (ctypes.c_void_p * len(kept))()
        for idx, obj in enumerate(kept):
            param_ptrs[idx] = ctypes.addressof(obj)

        rc = self._lib.fg_nvrtc_module_launch(
            self._handle,
            fn_name.encode('utf-8'),
            int(grid[0]),
            int(grid[1]),
            int(grid[2]),
            int(block[0]),
            int(block[1]),
            int(block[2]),
            int(shared_mem_bytes),
            ctypes.c_void_p(int(stream)),
            param_ptrs,
            len(kept),
            1 if sync else 0,
        )
        if rc != 0:
            raise RuntimeError(f'fg_nvrtc_module_launch({fn_name!r}) failed ({rc}): {_last_error(self._lib)}')

    def close(self) -> None:
        if getattr(self, '_handle', None):
            self._lib.fg_nvrtc_module_free(self._handle)
            self._handle = ctypes.c_void_p(0)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> 'RustCudaModule':
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class RustNvrtcRuntime:
    """High-level interface to the pure-Rust NVRTC compiler, SHA-256 disk cache, and CUDA driver."""

    def __init__(
        self,
        *,
        extra_search_dirs: Sequence[str | Path] | None = None,
        lib_path: str | Path | None = None,
    ) -> None:
        self._lib = load_rust_core_ffi(lib_path)
        dirs = [str(p) for p in (extra_search_dirs or ())] + _default_torch_lib_dirs()
        self._search_dirs_json = json.dumps(dirs).encode('utf-8') if dirs else None

    def probe(self) -> dict[str, Any]:
        ptr = self._lib.fg_nvrtc_probe_json(self._search_dirs_json)
        return json.loads(_take_rust_json_str(self._lib, ptr, 'fg_nvrtc_probe_json'))

    def compile_cached(
        self,
        source: str,
        name: str,
        *,
        arch: str | None = None,
        flags: Sequence[str] = (),
        cache_dir: str | Path | None = None,
        use_cache: bool = True,
    ) -> tuple[dict[str, Any], bytes]:
        bin_ptr = ctypes.c_void_p()
        bin_len = ctypes.c_size_t()
        flags_bytes = json.dumps(list(flags)).encode('utf-8') if flags else None
        cache_bytes = str(cache_dir).encode('utf-8') if cache_dir is not None else None
        arch_bytes = arch.encode('utf-8') if arch else None

        meta_ptr = self._lib.fg_nvrtc_compile_cached_json(
            source.encode('utf-8'),
            name.encode('utf-8'),
            arch_bytes,
            flags_bytes,
            cache_bytes,
            self._search_dirs_json,
            1 if use_cache else 0,
            ctypes.byref(bin_ptr),
            ctypes.byref(bin_len),
        )
        try:
            meta = json.loads(_take_rust_json_str(self._lib, meta_ptr, 'fg_nvrtc_compile_cached_json'))
            if bin_ptr.value and bin_len.value > 0:
                binary = ctypes.string_at(bin_ptr.value, bin_len.value)
            else:
                binary = b''
            return meta, binary
        finally:
            if bin_ptr.value:
                self._lib.fg_bytes_free(bin_ptr, bin_len.value)

    def load_module(self, binary: bytes) -> RustCudaModule:
        if not binary:
            raise ValueError('binary must be non-empty')
        buf = (ctypes.c_uint8 * len(binary)).from_buffer_copy(binary)
        handle = self._lib.fg_nvrtc_module_load(buf, len(binary), self._search_dirs_json)
        if not handle:
            raise RuntimeError(f'fg_nvrtc_module_load failed: {_last_error(self._lib)}')
        return RustCudaModule(self._lib, handle)

    def run_selftest(
        self,
        n_elements: int = 16384,
        *,
        cache_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        cache_bytes = str(cache_dir).encode('utf-8') if cache_dir is not None else None
        ptr = self._lib.fg_nvrtc_run_selftest_json(
            int(n_elements), cache_bytes, self._search_dirs_json
        )
        return json.loads(_take_rust_json_str(self._lib, ptr, 'fg_nvrtc_run_selftest_json'))


def probe_rust_nvrtc(
    *,
    extra_search_dirs: Sequence[str | Path] | None = None,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    return RustNvrtcRuntime(extra_search_dirs=extra_search_dirs, lib_path=lib_path).probe()


def compile_cuda_kernel_rust(
    source: str,
    name: str,
    *,
    arch: str | None = None,
    flags: Sequence[str] = (),
    cache_dir: str | Path | None = None,
    use_cache: bool = True,
    extra_search_dirs: Sequence[str | Path] | None = None,
    lib_path: str | Path | None = None,
) -> tuple[dict[str, Any], bytes]:
    return RustNvrtcRuntime(extra_search_dirs=extra_search_dirs, lib_path=lib_path).compile_cached(
        source,
        name,
        arch=arch,
        flags=flags,
        cache_dir=cache_dir,
        use_cache=use_cache,
    )


def run_rust_nvrtc_selftest(
    n_elements: int = 16384,
    *,
    cache_dir: str | Path | None = None,
    extra_search_dirs: Sequence[str | Path] | None = None,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    return RustNvrtcRuntime(extra_search_dirs=extra_search_dirs, lib_path=lib_path).run_selftest(
        n_elements=n_elements,
        cache_dir=cache_dir,
    )


def is_rust_terrain_gpu_available(lib_path: str | Path | None = None) -> bool:
    """Return True if the loaded `fg_ffi` library exports native Rust CUDA Graph terrain engines."""
    try:
        lib = load_rust_core_ffi(lib_path=lib_path)
        return (
            hasattr(lib, 'fg_gpu_grass_create')
            and hasattr(lib, 'fg_gpu_dem_create')
            and hasattr(lib, 'fg_gpu_mpm_create')
        )
    except Exception:
        return False


def _search_dirs_json_bytes(extra_search_dirs: Sequence[str | Path] | None = None) -> bytes | None:
    dirs = _default_torch_lib_dirs()
    if extra_search_dirs:
        dirs.extend(str(Path(d)) for d in extra_search_dirs)
    seen: list[str] = []
    for d in dirs:
        if d and d not in seen:
            seen.append(d)
    return json.dumps(seen).encode('utf-8') if seen else None


def _current_torch_stream_ptr(device: Any) -> int:
    if torch is not None and torch.cuda.is_available():
        try:
            return int(torch.cuda.current_stream(device).cuda_stream)
        except Exception:
            return 0
    return 0


class _RustTerrainGpuDriverBase:
    _FN_PREFIX: str = ''
    _PARAMS_CLS: type[ctypes.Structure]

    def __init__(
        self,
        source: str,
        name: str,
        *,
        is_fp64: bool = False,
        device_ordinal: int = 0,
        extra_search_dirs: Sequence[str | Path] | None = None,
        lib_path: str | Path | None = None,
    ):
        self._lib = load_rust_core_ffi(lib_path=lib_path)
        create_fn = getattr(self._lib, f'{self._FN_PREFIX}_create', None)
        if create_fn is None:
            raise RuntimeError(f'{self._FN_PREFIX}_create not exported by fg_ffi')
        dirs_b = _search_dirs_json_bytes(extra_search_dirs)
        handle = create_fn(
            source.encode('utf-8'),
            name.encode('utf-8'),
            1 if is_fp64 else 0,
            int(device_ordinal),
            dirs_b,
        )
        if not handle:
            raise RuntimeError(f'{self._FN_PREFIX}_create failed: {_last_error(self._lib)}')
        self._handle: int | None = int(handle)
        self._step_fn = getattr(self._lib, f'{self._FN_PREFIX}_step_many')
        self._inv_fn = getattr(self._lib, f'{self._FN_PREFIX}_invalidate_graph')
        self._free_fn = getattr(self._lib, f'{self._FN_PREFIX}_free')

    def step_many(self, params: ctypes.Structure, n_steps: int, device: Any = None) -> None:
        if not self._handle:
            raise RuntimeError(f'{self._FN_PREFIX} handle is closed')
        stream_ptr = _current_torch_stream_ptr(device) if device is not None else 0
        rc = self._step_fn(
            self._handle,
            ctypes.byref(params),
            int(n_steps),
            ctypes.c_void_p(stream_ptr),
        )
        if rc != 0:
            raise RuntimeError(f'{self._FN_PREFIX}_step_many failed ({rc}): {_last_error(self._lib)}')

    def invalidate_graph(self) -> None:
        if self._handle:
            rc = self._inv_fn(self._handle)
            if rc != 0:
                raise RuntimeError(
                    f'{self._FN_PREFIX}_invalidate_graph failed ({rc}): {_last_error(self._lib)}'
                )

    def close(self) -> None:
        h = getattr(self, '_handle', None)
        if h:
            self._handle = None
            try:
                self._free_fn(h)
            except Exception:
                pass

    def __del__(self) -> None:
        self.close()


class RustGrassGpuDriver(_RustTerrainGpuDriverBase):
    _FN_PREFIX = 'fg_gpu_grass'
    _PARAMS_CLS = _FgGrassGpuStepParams


class RustDemGpuDriver(_RustTerrainGpuDriverBase):
    _FN_PREFIX = 'fg_gpu_dem'
    _PARAMS_CLS = _FgDemGpuStepParams


class RustMpmGpuDriver(_RustTerrainGpuDriverBase):
    _FN_PREFIX = 'fg_gpu_mpm'
    _PARAMS_CLS = _FgMpmGpuStepParams
