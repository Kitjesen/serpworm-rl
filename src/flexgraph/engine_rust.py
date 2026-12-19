"""Unified Rust-first backend facade for FlexGraph.

Consolidates the native Rust bridge modules behind one consistent
selection and reporting API:
  * ``flexgraph.rust_backend`` (``fg_ffi`` graph/world/ROM C-ABI & solver factory)
  * ``flexgraph.rust_core`` (``fg_ffi`` Featherstone CPU/Rayon, topology & NVRTC)
  * ``flexgraph.rust_wave`` (``fg_ffi`` Wave 1-16 CPU/Rayon & GPU C-ABI modules)
  * ``core_v4_abi.rs`` lazy ``ctypes`` wrappers (narrowphase, mesh decomp, glTF/USDA
    string and file loaders, electro-mechanical BLDC actuator, torque SysID,
    canonical L0 SceneModel/SimState JSON + ``FGST`` binary validation, and
    packed SAH BVH raycasting / LiDAR heightmap / Visuo-Tactile pad eval)
"""
from __future__ import annotations

import ctypes
import json
import operator
import os
from pathlib import Path
import threading
from typing import Any, Literal, Sequence

import numpy as np

from flexgraph.rust_backend import (
    AdjointGradResult,
    EnergyMomentum,
    FFIBindings,
    FlexGraphRsBatchSolver,
    FlexGraphRsRomBatchSolver,
    FlexGraphRsRomSolver,
    FlexGraphRsSolver,
    RustGraphSolverBackend,
    StepDiag,
    WorldInfo,
    benchmark_backend_parity,
    create_native_world,
    create_solver,
    create_world_from_mjcf,
    create_world_from_ros_urdf,
    create_world_with_corrugated_pipe_mesh,
    discover_ffi_candidates,
    graph_to_rust_ir_dict,
    graph_to_rust_ir_json,
    load_flexgraph_ffi,
    world_to_ffi_config_dict,
    world_to_ffi_config_json,
)
from flexgraph.rust_core import (
    RustCudaModule,
    RustDemGpuDriver,
    RustFeatherstoneBatchSolver,
    RustFeatherstoneSolver,
    RustGrassGpuDriver,
    RustMpmGpuDriver,
    RustNvrtcRuntime,
    _f64_ptr,
    _last_error,
    _take_rust_json_str,
    compile_cuda_kernel_rust,
    compile_topology_rust,
    find_flexgraph_ffi_lib,
    is_rust_core_available,
    is_rust_terrain_gpu_available,
    load_rust_core_ffi,
    probe_rust_nvrtc,
    run_rust_nvrtc_selftest,
    tree_to_rust_json,
)
from flexgraph.rust_wave import (
    RustCosseratRodSolver,
    RustDfsphSolver,
    RustGridHeightField,
    RustTerramechTerrain,
    RustVbdTetSolver,
    RustWaveGpuCcd,
    RustWaveGpuCosserat,
    RustWaveGpuTerramech,
    RustWaveGpuVbd,
    ccd_solve_batch_rust,
    ccd_sphere_plane_rust,
    ccd_sphere_sphere_rust,
    control_body_jacobian_rust,
    control_diff_ik_batch_rust,
    control_osc_torque_rust,
    control_rnea_rust,
    ft_eval_batch_rust,
    imu_eval_batch_rust,
    is_rust_wave_available,
    is_rust_wave_gpu_available,
    mpm_cuda_source_rust,
    mpm_eval_stress_batch_rust,
    muscle_curves_rust,
    muscle_dynamics_rust,
    muscle_step_batch_rust,
    parse_mjcf_extensions_rust,
    probe_wave_gpu_compile_rust,
    sensor_bank_eval_rust,
)
from flexgraph.shared_kernels import (
    SHARED_KERNELS_DIR,
    get_shared_kernels_dir,
    list_shared_kernels,
)

RustBackendMode = Literal['auto', 'rust', 'python']
ResolvedBackend = Literal['rust', 'python']
BackendRequirement = Literal['any', 'ffi', 'core', 'wave', 'wave_gpu', 'terrain_gpu']

VALID_BACKEND_MODES: tuple[str, ...] = ('auto', 'rust', 'python')
_BACKEND_ENV_VAR = 'FLEXGRAPH_BACKEND'
_VALID_REQUIREMENTS: tuple[str, ...] = ('any', 'ffi', 'core', 'wave', 'wave_gpu', 'terrain_gpu')

__all__ = [
    # Mode & resolution API
    'BackendRequirement',
    'ResolvedBackend',
    'RustBackendMode',
    'VALID_BACKEND_MODES',
    'create_unified_solver',
    'get_rust_backend_report',
    'normalize_backend_mode',
    'resolve_backend',
    # rust_backend re-exports
    'AdjointGradResult',
    'EnergyMomentum',
    'FFIBindings',
    'FlexGraphRsBatchSolver',
    'FlexGraphRsRomBatchSolver',
    'FlexGraphRsRomSolver',
    'FlexGraphRsSolver',
    'RustGraphSolverBackend',
    'StepDiag',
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
    # rust_core re-exports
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
    'is_rust_core_available',
    'is_rust_terrain_gpu_available',
    'load_rust_core_ffi',
    'probe_rust_nvrtc',
    'run_rust_nvrtc_selftest',
    'tree_to_rust_json',
    # rust_wave re-exports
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
    # core_v4_abi.rs wrappers
    'RustTriMeshBvh',
    'bvh_create_rust',
    'bvh_free_raw_ptr_unsafe',
    'bvh_free_rust',
    'bvh_raycast_batch_rust',
    'electromech_step_batch_rust',
    'gltf_load_file_to_graph_rust',
    'gltf_to_graph_rust',
    'lidar_sample_analytic_batch_rust',
    'lidar_sample_bvh_batch_rust',
    'mesh_decompose_rust',
    'narrowphase_detect_batch_rust',
    'scene_model_validate_rust',
    'sim_state_alloc_rust',
    'sim_state_validate_bytes_rust',
    'sysid_identify_rust',
    'usda_load_file_to_graph_rust',
    'usda_to_graph_rust',
    'visuotactile_eval_bvh_rust',
]


# ============================================================================
# Lazy-Cached C-ABI Wrappers for fg-ffi/src/core_v4_abi.rs
# ============================================================================


class _CoreV4Fns:
    """Lazily bound C-ABI symbols from ``fg-ffi/src/core_v4_abi.rs``."""

    def __init__(self, lib: ctypes.CDLL) -> None:
        self.lib = lib
        c_char_p = ctypes.c_char_p
        c_double = ctypes.c_double
        c_int = ctypes.c_int
        c_size_t = ctypes.c_size_t
        c_uint32 = ctypes.c_uint32
        c_uint64 = ctypes.c_uint64
        c_void_p = ctypes.c_void_p
        c_double_p = ctypes.POINTER(ctypes.c_double)
        c_uint8_p = ctypes.POINTER(ctypes.c_uint8)
        c_uint32_p = ctypes.POINTER(ctypes.c_uint32)

        def bind(name: str, argtypes: list[Any], restype: Any) -> Any:
            fn = getattr(lib, name, None)
            if fn is None:
                return None
            fn.argtypes = argtypes
            fn.restype = restype
            return fn

        # Use c_void_p for heap-allocated *mut c_char returns so _take_rust_json_str
        # reads UTF-8 and frees the original pointer with fg_string_free.
        self.narrowphase_detect_batch_json = bind(
            'fg_narrowphase_detect_batch_json', [c_char_p], c_void_p
        )
        self.mesh_decompose_json = bind('fg_mesh_decompose_json', [c_char_p], c_void_p)
        self.gltf_to_graph_json = bind('fg_gltf_to_graph_json', [c_char_p], c_void_p)
        self.usda_to_graph_json = bind('fg_usda_to_graph_json', [c_char_p], c_void_p)
        self.electromech_step_batch_json = bind(
            'fg_electromech_step_batch_json', [c_char_p], c_void_p
        )
        self.sysid_identify_json = bind('fg_sysid_identify_json', [c_char_p], c_void_p)
        self.scene_model_validate_json = bind('fg_scene_model_validate_json', [c_char_p], c_int)
        self.sim_state_alloc_json = bind('fg_sim_state_alloc_json', [c_char_p], c_void_p)
        self.sim_state_validate_bytes = bind(
            'fg_sim_state_validate_bytes', [c_char_p, c_uint8_p, c_size_t], c_int
        )
        self.gltf_load_file_to_graph_json = bind(
            'fg_gltf_load_file_to_graph_json', [c_char_p], c_void_p
        )
        self.usda_load_file_to_graph_json = bind(
            'fg_usda_load_file_to_graph_json', [c_char_p], c_void_p
        )
        self.bvh_create = bind(
            'fg_bvh_create', [c_double_p, c_size_t, c_uint32_p, c_size_t], c_void_p
        )
        self.bvh_raycast_batch = bind(
            'fg_bvh_raycast_batch',
            [c_void_p, c_double_p, c_double_p, c_size_t, c_double, c_double_p],
            c_int,
        )
        self.bvh_free = bind('fg_bvh_free', [c_void_p], None)
        self.lidar_sample_bvh_batch = bind(
            'fg_lidar_sample_bvh_batch',
            [c_void_p, c_double_p, c_size_t, c_char_p, c_double_p, c_size_t],
            c_int,
        )
        self.lidar_sample_analytic_batch = bind(
            'fg_lidar_sample_analytic_batch',
            [
                c_double_p,
                c_double_p,
                c_double_p,
                c_double_p,
                c_size_t,
                c_char_p,
                c_uint32,
                c_uint64,
                c_double_p,
                c_size_t,
            ],
            c_int,
        )
        self.visuotactile_eval_bvh_json = bind(
            'fg_visuotactile_eval_bvh_json', [c_void_p, c_char_p], c_void_p
        )
        self.lib_key = _lib_cache_key(lib)

    def symbol_status(self) -> dict[str, bool]:
        return {
            'narrowphase_detect_batch_json': self.narrowphase_detect_batch_json is not None,
            'mesh_decompose_json': self.mesh_decompose_json is not None,
            'gltf_to_graph_json': self.gltf_to_graph_json is not None,
            'usda_to_graph_json': self.usda_to_graph_json is not None,
            'electromech_step_batch_json': self.electromech_step_batch_json is not None,
            'sysid_identify_json': self.sysid_identify_json is not None,
            'scene_model_validate_json': self.scene_model_validate_json is not None,
            'sim_state_alloc_json': self.sim_state_alloc_json is not None,
            'sim_state_validate_bytes': self.sim_state_validate_bytes is not None,
            'gltf_load_file_to_graph_json': self.gltf_load_file_to_graph_json is not None,
            'usda_load_file_to_graph_json': self.usda_load_file_to_graph_json is not None,
            'bvh_create': self.bvh_create is not None,
            'bvh_raycast_batch': self.bvh_raycast_batch is not None,
            'bvh_free': self.bvh_free is not None,
            'lidar_sample_bvh_batch': self.lidar_sample_bvh_batch is not None,
            'lidar_sample_analytic_batch': self.lidar_sample_analytic_batch is not None,
            'visuotactile_eval_bvh_json': self.visuotactile_eval_bvh_json is not None,
        }


_CORE_V4_LOCK = threading.RLock()
_CORE_V4_CACHE: dict[str, tuple[ctypes.CDLL, _CoreV4Fns]] = {}


def _lib_cache_key(lib: ctypes.CDLL) -> str:
    name = getattr(lib, '_name', None)
    if isinstance(name, (str, os.PathLike)) and str(name):
        try:
            return os.path.normcase(str(Path(name).resolve()))
        except OSError:
            return os.path.normcase(str(name))
    return f'id:{id(lib)}'


def _get_core_v4_fns(lib_path: str | Path | None = None) -> _CoreV4Fns:
    lib = load_rust_core_ffi(lib_path)
    key = _lib_cache_key(lib)
    with _CORE_V4_LOCK:
        cached = _CORE_V4_CACHE.get(key)
        if cached is not None and cached[0] is lib:
            return cached[1]
        fns = _CoreV4Fns(lib)
        _CORE_V4_CACHE[key] = (lib, fns)
        return fns


def _require_core_v4_fn(fn: Any, name: str) -> Any:
    if fn is None:
        raise RuntimeError(f'{name} is not exported by the loaded fg_ffi library')
    return fn


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f'Object of type {type(obj).__name__} is not JSON serializable')


def _encode_cstr(val: str | bytes | bytearray | memoryview, name: str) -> bytes:
    """Encode a strict UTF-8 C string and reject embedded NUL bytes."""
    if isinstance(val, str):
        raw = val.encode('utf-8', errors='strict')
    elif isinstance(val, (bytes, bytearray, memoryview)):
        raw = bytes(val)
        raw.decode('utf-8', errors='strict')
    else:
        raise TypeError(f'{name} must be str or bytes-like, got {type(val).__name__}')
    if b'\x00' in raw:
        raise ValueError(f'{name} must not contain embedded NUL bytes')
    return raw


def _encode_json_payload(obj: Any) -> bytes:
    if isinstance(obj, (bytes, bytearray, memoryview, str)):
        return _encode_cstr(obj, 'json_payload')
    return _encode_cstr(json.dumps(obj, default=_json_default), 'json_payload')


def _validate_mesh_indices(
    faces: Sequence[Sequence[int]] | np.ndarray,
    n_verts: int,
    *,
    require_u32: bool = False,
) -> np.ndarray:
    """Validate integer triangle indices in ``[0, n_verts)`` without silent float truncation."""
    out_dtype = np.uint32 if require_u32 else np.int64
    if not isinstance(faces, np.ndarray):
        for row in faces:
            if not isinstance(row, (list, tuple, np.ndarray)) or len(row) != 3:
                raise ValueError('faces entries must be 3-element integer sequences')
            for idx in row:
                if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
                    raise ValueError(f'faces indices must be integers, got {type(idx).__name__}')
    raw = np.asarray(faces)
    if raw.size == 0:
        return np.empty((0, 3), dtype=out_dtype)
    if raw.dtype.kind not in ('i', 'u'):
        raise ValueError(f'faces indices must have integer dtype, got {raw.dtype}')
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError(f'faces must have shape (F, 3), got {raw.shape}')
    if raw.dtype.kind == 'i' and bool(np.any(raw < 0)):
        raise ValueError('faces indices must be non-negative')
    raw_u64 = raw.astype(np.uint64, copy=False)
    if bool(np.any(raw_u64 >= np.uint64(max(0, int(n_verts))))):
        raise ValueError(f'faces indices must be in [0, {n_verts})')
    if require_u32 and bool(np.any(raw_u64 > np.uint64(np.iinfo(np.uint32).max))):
        raise ValueError('faces indices exceed uint32 range')
    return np.array(raw_u64, dtype=out_dtype, order='C', copy=True)


def _validate_u64_seed(rng_seed: int) -> int:
    if isinstance(rng_seed, bool):
        raise TypeError('rng_seed must be an integer in [0, 2**64 - 1], not bool')
    seed = operator.index(rng_seed)
    if seed < 0 or seed > 0xFFFFFFFFFFFFFFFF:
        raise ValueError(f'rng_seed must be in [0, 2**64 - 1], got {seed}')
    return seed


def narrowphase_detect_batch_rust(
    pairs: Sequence[dict[str, Any]],
    filter_cfg: dict[str, Any] | None = None,
    default_margin: float = 0.0,
    *,
    lib_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Run batched Rust analytical narrowphase + collision filter (``fg_narrowphase_detect_batch_json``)."""
    fns = _get_core_v4_fns(lib_path)
    fn = _require_core_v4_fn(
        fns.narrowphase_detect_batch_json, 'fg_narrowphase_detect_batch_json'
    )
    req: dict[str, Any] = {
        'pairs': list(pairs),
        'default_margin': float(default_margin),
    }
    if filter_cfg is not None:
        req['filter'] = dict(filter_cfg)
    ptr = fn(_encode_cstr(json.dumps(req, default=_json_default), 'req_json'))
    return json.loads(_take_rust_json_str(fns.lib, ptr, 'fg_narrowphase_detect_batch_json'))


def mesh_decompose_rust(
    vertices: Sequence[Sequence[float]] | np.ndarray,
    faces: Sequence[Sequence[int]] | np.ndarray,
    config: dict[str, Any] | None = None,
    *,
    lib_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Decompose a triangle mesh into convex parts via Rust (``fg_mesh_decompose_json``)."""
    fns = _get_core_v4_fns(lib_path)
    fn = _require_core_v4_fn(fns.mesh_decompose_json, 'fg_mesh_decompose_json')
    verts_arr = _as_packed_f64(vertices, 3, 'vertices')
    verts_list = verts_arr.tolist()
    faces_arr = _validate_mesh_indices(faces, int(verts_arr.shape[0]), require_u32=False)
    faces_list = faces_arr.tolist()
    req: dict[str, Any] = {
        'vertices': verts_list,
        'faces': faces_list,
    }
    if config is not None:
        req['config'] = dict(config)
    ptr = fn(_encode_cstr(json.dumps(req, default=_json_default), 'req_json'))
    return json.loads(_take_rust_json_str(fns.lib, ptr, 'fg_mesh_decompose_json'))


def gltf_to_graph_rust(
    gltf_json: str,
    *,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Parse glTF 2.0 JSON into a serialized Rust ``RigidFlexGraph`` (``fg_gltf_to_graph_json``)."""
    fns = _get_core_v4_fns(lib_path)
    fn = _require_core_v4_fn(fns.gltf_to_graph_json, 'fg_gltf_to_graph_json')
    ptr = fn(_encode_cstr(gltf_json, 'gltf_json'))
    return json.loads(_take_rust_json_str(fns.lib, ptr, 'fg_gltf_to_graph_json'))


def usda_to_graph_rust(
    usda_str: str,
    *,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Parse OpenUSD ASCII ``.usda`` into a serialized Rust ``RigidFlexGraph`` (``fg_usda_to_graph_json``)."""
    fns = _get_core_v4_fns(lib_path)
    fn = _require_core_v4_fn(fns.usda_to_graph_json, 'fg_usda_to_graph_json')
    ptr = fn(_encode_cstr(usda_str, 'usda_utf8'))
    return json.loads(_take_rust_json_str(fns.lib, ptr, 'fg_usda_to_graph_json'))


def electromech_step_batch_rust(
    states: Sequence[dict[str, Any]],
    tau_des: Sequence[float] | np.ndarray,
    q_joint: Sequence[float] | np.ndarray,
    qd_joint: Sequence[float] | np.ndarray,
    dt: float,
    cfg: dict[str, Any] | None = None,
    *,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Step a batch of Rust BLDC electro-mechanical actuators (``fg_electromech_step_batch_json``)."""
    fns = _get_core_v4_fns(lib_path)
    fn = _require_core_v4_fn(fns.electromech_step_batch_json, 'fg_electromech_step_batch_json')
    states_list = [dict(s) for s in states]
    n_states = len(states_list)
    tau_arr = np.asarray(tau_des, dtype=np.float64).reshape(-1)
    q_arr = np.asarray(q_joint, dtype=np.float64).reshape(-1)
    qd_arr = np.asarray(qd_joint, dtype=np.float64).reshape(-1)
    if tau_arr.size != n_states:
        raise ValueError(f'tau_des length ({tau_arr.size}) != states length ({n_states})')
    if q_arr.size != n_states:
        raise ValueError(f'q_joint length ({q_arr.size}) != states length ({n_states})')
    if qd_arr.size != n_states:
        raise ValueError(f'qd_joint length ({qd_arr.size}) != states length ({n_states})')
    req: dict[str, Any] = {
        'states': states_list,
        'tau_des': tau_arr.tolist(),
        'q_joint': q_arr.tolist(),
        'qd_joint': qd_arr.tolist(),
        'dt': float(dt),
    }
    if cfg is not None:
        req['cfg'] = dict(cfg)
    ptr = fn(_encode_cstr(json.dumps(req, default=_json_default), 'req_json'))
    return json.loads(_take_rust_json_str(fns.lib, ptr, 'fg_electromech_step_batch_json'))


def sysid_identify_rust(
    tree_or_json: Any,
    samples: Sequence[dict[str, Any]],
    config: dict[str, Any] | None = None,
    *,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run Rust torque-dynamics system identification (``fg_sysid_identify_json``)."""
    fns = _get_core_v4_fns(lib_path)
    fn = _require_core_v4_fn(fns.sysid_identify_json, 'fg_sysid_identify_json')
    if isinstance(tree_or_json, bytes):
        tree_obj = json.loads(tree_or_json.decode('utf-8'))
    elif isinstance(tree_or_json, str):
        tree_obj = json.loads(tree_or_json)
    elif isinstance(tree_or_json, dict):
        tree_obj = tree_or_json
    else:
        tree_obj = json.loads(tree_to_rust_json(tree_or_json))
    req: dict[str, Any] = {
        'tree': tree_obj,
        'samples': [dict(s) for s in samples],
    }
    if config is not None:
        req['config'] = dict(config)
    ptr = fn(_encode_cstr(json.dumps(req, default=_json_default), 'req_json'))
    return json.loads(_take_rust_json_str(fns.lib, ptr, 'fg_sysid_identify_json'))


def scene_model_validate_rust(
    model_dict_or_json: dict[str, Any] | str | bytes,
    *,
    raise_on_error: bool = False,
    lib_path: str | Path | None = None,
) -> bool:
    """Validate a canonical L0 ``SceneModelRs`` payload (``fg_scene_model_validate_json``).

    Returns ``True`` if valid and ``False`` otherwise; set ``raise_on_error=True``
    to raise ``ValueError`` with the native diagnostic message instead.
    """
    fns = _get_core_v4_fns(lib_path)
    fn = _require_core_v4_fn(fns.scene_model_validate_json, 'fg_scene_model_validate_json')
    rc = int(fn(_encode_json_payload(model_dict_or_json)))
    if rc == 0:
        return True
    if raise_on_error:
        raise ValueError(f'fg_scene_model_validate_json failed ({rc}): {_last_error(fns.lib)}')
    return False


def sim_state_alloc_rust(
    model_dict_or_json: dict[str, Any] | str | bytes,
    *,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate a ``SceneModelRs`` and allocate its initial ``SimStateRs`` (``fg_sim_state_alloc_json``)."""
    fns = _get_core_v4_fns(lib_path)
    fn = _require_core_v4_fn(fns.sim_state_alloc_json, 'fg_sim_state_alloc_json')
    ptr = fn(_encode_json_payload(model_dict_or_json))
    return json.loads(_take_rust_json_str(fns.lib, ptr, 'fg_sim_state_alloc_json'))


def sim_state_validate_bytes_rust(
    model_dict_or_json: dict[str, Any] | str | bytes,
    state_bytes: bytes | bytearray | memoryview,
    *,
    raise_on_error: bool = False,
    lib_path: str | Path | None = None,
) -> bool:
    """Validate an ``FGST`` binary checkpoint against a ``SceneModelRs`` (``fg_sim_state_validate_bytes``)."""
    fns = _get_core_v4_fns(lib_path)
    fn = _require_core_v4_fn(fns.sim_state_validate_bytes, 'fg_sim_state_validate_bytes')
    # Snapshot mutable buffers (bytearray / memoryview) so Rust sees immutable bytes across GIL release.
    buf_obj = state_bytes if isinstance(state_bytes, bytes) else bytes(state_bytes)
    model_bytes = _encode_json_payload(model_dict_or_json)
    n_bytes = len(buf_obj)
    if n_bytes == 0:
        empty_buf = (ctypes.c_uint8 * 1)()
        data_ptr = ctypes.cast(empty_buf, ctypes.POINTER(ctypes.c_uint8))
        arr_keep: Any = empty_buf
    else:
        arr_keep = np.frombuffer(buf_obj, dtype=np.uint8)
        data_ptr = arr_keep.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    rc = int(fn(model_bytes, data_ptr, n_bytes))
    del arr_keep
    if rc == 0:
        return True
    if raise_on_error:
        raise ValueError(f'fg_sim_state_validate_bytes failed ({rc}): {_last_error(fns.lib)}')
    return False


def gltf_load_file_to_graph_rust(
    path: str | os.PathLike[str],
    *,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load a ``.gltf`` or binary ``.glb`` file into a ``RigidFlexGraph`` dict (``fg_gltf_load_file_to_graph_json``)."""
    fns = _get_core_v4_fns(lib_path)
    fn = _require_core_v4_fn(
        fns.gltf_load_file_to_graph_json, 'fg_gltf_load_file_to_graph_json'
    )
    ptr = fn(_encode_cstr(os.fspath(path), 'path_utf8'))
    return json.loads(_take_rust_json_str(fns.lib, ptr, 'fg_gltf_load_file_to_graph_json'))


def usda_load_file_to_graph_rust(
    path: str | os.PathLike[str],
    *,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load an OpenUSD ASCII ``.usda`` file into a ``RigidFlexGraph`` dict (``fg_usda_load_file_to_graph_json``)."""
    fns = _get_core_v4_fns(lib_path)
    fn = _require_core_v4_fn(
        fns.usda_load_file_to_graph_json, 'fg_usda_load_file_to_graph_json'
    )
    ptr = fn(_encode_cstr(os.fspath(path), 'path_utf8'))
    return json.loads(_take_rust_json_str(fns.lib, ptr, 'fg_usda_load_file_to_graph_json'))


def _snapshot_lidar_cfg(cfg: dict[str, Any] | str | bytes | None) -> tuple[bytes | None, int, int]:
    """Serialize ``cfg`` once to immutable UTF-8 bytes and parse ``(rows, cols)`` from those same bytes."""
    if cfg is None:
        return None, 12, 8
    cfg_bytes = _encode_json_payload(cfg)
    txt = cfg_bytes.decode('utf-8', errors='strict')
    parsed = json.loads(txt) if txt.strip() else {}
    if not isinstance(parsed, dict):
        raise ValueError('LidarHeightmapCfg JSON must decode to an object')
    rows_raw = parsed.get('rows', 12)
    cols_raw = parsed.get('cols', 8)
    if isinstance(rows_raw, bool) or not isinstance(rows_raw, int):
        raise ValueError(f'lidar rows must be an integer, got {rows_raw!r}')
    if isinstance(cols_raw, bool) or not isinstance(cols_raw, int):
        raise ValueError(f'lidar cols must be an integer, got {cols_raw!r}')
    if rows_raw < 0 or cols_raw < 0:
        raise ValueError(f'lidar rows and cols must be >= 0, got ({rows_raw}, {cols_raw})')
    return cfg_bytes, rows_raw, cols_raw


def _require_bvh_owner(
    handle: RustTriMeshBvh,
    lib_path: str | Path | None = None,
) -> RustTriMeshBvh:
    if not isinstance(handle, RustTriMeshBvh):
        raise TypeError(
            'Expected a RustTriMeshBvh instance (raw integer pointers are not accepted by safe BVH APIs)'
        )
    if lib_path is not None:
        expected_key = os.path.normcase(str(Path(lib_path).resolve()))
        if expected_key != handle._fns.lib_key:
            raise ValueError(
                f'lib_path {lib_path!r} conflicts with library owning this RustTriMeshBvh handle'
            )
    return handle


def _as_packed_f64(data: Sequence[Any] | np.ndarray, width: int, name: str) -> np.ndarray:
    """Return a private, C-contiguous, aligned FP64 ``(N, width)`` snapshot safe across GIL release."""
    raw = np.asarray(data, dtype=np.float64)
    if raw.size == 0:
        return np.empty((0, width), dtype=np.float64)
    if raw.size % width != 0 or (raw.ndim >= 2 and raw.shape[-1] != width):
        raise ValueError(f'{name} must have shape (N, {width}), got {raw.shape}')
    # Own copy + C-contiguous + platform alignment eliminates aliasing and unaligned slice UB.
    arr = np.require(raw.copy(order='C'), dtype=np.float64, requirements=['C', 'A', 'O'])
    return arr.reshape(-1, width)


class RustTriMeshBvh:
    """Thread-safe RAII owner for a native Rust ``FgTriMeshBvhHandle``."""

    def __init__(self, handle_ptr: int, fns: _CoreV4Fns) -> None:
        self._lock = threading.RLock()
        self._handle: int = int(handle_ptr)
        self._fns = fns

    @property
    def handle(self) -> int:
        with self._lock:
            if not self._handle:
                raise RuntimeError('RustTriMeshBvh handle has been freed or detached')
            return self._handle

    @property
    def closed(self) -> bool:
        with self._lock:
            return not self._handle

    def detach(self) -> int:
        """Transfer ownership of the raw pointer out of this wrapper (caller must call ``bvh_free_raw_ptr_unsafe``)."""
        with self._lock:
            ptr = self._handle
            if not ptr:
                raise RuntimeError('RustTriMeshBvh handle has already been freed or detached')
            self._handle = 0
            return ptr

    def __copy__(self) -> Any:
        raise TypeError('RustTriMeshBvh cannot be copied; share the instance or call detach()')

    def __deepcopy__(self, memo: Any) -> Any:
        del memo
        raise TypeError('RustTriMeshBvh cannot be deep-copied; share the instance or call detach()')

    def __reduce__(self) -> Any:
        raise TypeError('RustTriMeshBvh cannot be pickled')

    def __reduce_ex__(self, protocol: Any) -> Any:
        del protocol
        raise TypeError('RustTriMeshBvh cannot be pickled')

    def raycast_batch(
        self,
        origins: Sequence[Sequence[float]] | np.ndarray,
        dirs: Sequence[Sequence[float]] | np.ndarray,
        max_dist: float,
    ) -> np.ndarray:
        return bvh_raycast_batch_rust(self, origins, dirs, max_dist)

    def sample_lidar_heightmap_batch(
        self,
        poses_xyz_xyzw: Sequence[Sequence[float]] | np.ndarray,
        cfg: dict[str, Any] | str | bytes | None = None,
    ) -> np.ndarray:
        return lidar_sample_bvh_batch_rust(self, poses_xyz_xyzw, cfg=cfg)

    def eval_visuotactile(
        self,
        sensor_pos: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        sensor_quat_xyzw: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0, 1.0),
        cfg: dict[str, Any] | None = None,
        motion: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return visuotactile_eval_bvh_rust(
            self,
            sensor_pos=sensor_pos,
            sensor_quat_xyzw=sensor_quat_xyzw,
            cfg=cfg,
            motion=motion,
        )

    def close(self) -> None:
        with self._lock:
            ptr = self._handle
            if ptr:
                self._handle = 0
                fn = self._fns.bvh_free
                if fn is not None:
                    fn(ctypes.c_void_p(ptr))

    def __enter__(self) -> RustTriMeshBvh:
        _ = self.handle
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.close()

    def __del__(self) -> None:
        try:
            if hasattr(self, '_lock'):
                self.close()
        except Exception:
            pass


def bvh_create_rust(
    vertices: Sequence[Sequence[float]] | np.ndarray,
    faces: Sequence[Sequence[int]] | np.ndarray,
    *,
    lib_path: str | Path | None = None,
) -> RustTriMeshBvh:
    """Build a binned-SAH ``TriMeshBvh`` in Rust (``fg_bvh_create``) wrapped in ``RustTriMeshBvh``."""
    fns = _get_core_v4_fns(lib_path)
    fn = _require_core_v4_fn(fns.bvh_create, 'fg_bvh_create')
    _require_core_v4_fn(fns.bvh_free, 'fg_bvh_free')

    verts_arr = _as_packed_f64(vertices, 3, 'vertices')
    n_verts = int(verts_arr.shape[0])

    tris_arr = np.require(
        _validate_mesh_indices(faces, n_verts, require_u32=True),
        dtype=np.uint32,
        requirements=['C', 'A', 'O'],
    )
    n_tris = int(tris_arr.shape[0])

    verts_ptr = _f64_ptr(verts_arr) if n_verts > 0 else None
    tris_ptr = (
        tris_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)) if n_tris > 0 else None
    )
    ptr = fn(verts_ptr, n_verts, tris_ptr, n_tris)
    if not ptr:
        raise RuntimeError(f'fg_bvh_create failed: {_last_error(fns.lib)}')
    return RustTriMeshBvh(int(ptr), fns)


def bvh_free_raw_ptr_unsafe(
    handle_ptr: int | ctypes.c_void_p | None,
    *,
    lib_path: str | Path | None = None,
) -> None:
    """Unsafe: free a raw ``FgTriMeshBvhHandle`` pointer returned by ``detach()`` (caller must guarantee uniqueness)."""
    if handle_ptr is None:
        return
    ptr = int(handle_ptr.value or 0) if isinstance(handle_ptr, ctypes.c_void_p) else int(handle_ptr)
    if not ptr:
        return
    fns = _get_core_v4_fns(lib_path)
    fn = _require_core_v4_fn(fns.bvh_free, 'fg_bvh_free')
    fn(ctypes.c_void_p(ptr))


def bvh_free_rust(
    handle: RustTriMeshBvh | None,
    *,
    lib_path: str | Path | None = None,
) -> None:
    """Free a ``RustTriMeshBvh`` safely and idempotently (``fg_bvh_free``, null-safe)."""
    if handle is None:
        return
    owner = _require_bvh_owner(handle, lib_path=lib_path)
    owner.close()


def bvh_raycast_batch_rust(
    handle: RustTriMeshBvh,
    origins: Sequence[Sequence[float]] | np.ndarray,
    dirs: Sequence[Sequence[float]] | np.ndarray,
    max_dist: float,
    *,
    lib_path: str | Path | None = None,
) -> np.ndarray:
    """Trace rays in parallel through a Rust BVH handle (``fg_bvh_raycast_batch``).

    Returns ``(n_rays, 9)`` FP64 rows ``[hit, dist, px, py, pz, nx, ny, nz, tri_idx]``.
    """
    owner = _require_bvh_owner(handle, lib_path=lib_path)
    fns = owner._fns
    fn = _require_core_v4_fn(fns.bvh_raycast_batch, 'fg_bvh_raycast_batch')

    origins_arr = _as_packed_f64(origins, 3, 'origins')
    dirs_arr = _as_packed_f64(dirs, 3, 'dirs')
    if origins_arr.shape[0] != dirs_arr.shape[0]:
        raise ValueError(
            f'origins count ({origins_arr.shape[0]}) != dirs count ({dirs_arr.shape[0]})'
        )
    n_rays = int(origins_arr.shape[0])
    out = np.require(
        np.empty((n_rays, 9), dtype=np.float64),
        dtype=np.float64,
        requirements=['C', 'A', 'W', 'O'],
    )
    with owner._lock:
        ptr = owner._handle
        if not ptr:
            raise RuntimeError('RustTriMeshBvh handle has been freed or detached')
        rc = int(
            fn(
                ctypes.c_void_p(ptr),
                _f64_ptr(origins_arr) if n_rays > 0 else None,
                _f64_ptr(dirs_arr) if n_rays > 0 else None,
                n_rays,
                float(max_dist),
                _f64_ptr(out) if n_rays > 0 else None,
            )
        )
    if rc != 0:
        raise RuntimeError(f'fg_bvh_raycast_batch failed ({rc}): {_last_error(fns.lib)}')
    return out


def lidar_sample_bvh_batch_rust(
    handle: RustTriMeshBvh,
    poses_xyz_xyzw: Sequence[Sequence[float]] | np.ndarray,
    cfg: dict[str, Any] | str | bytes | None = None,
    *,
    lib_path: str | Path | None = None,
) -> np.ndarray:
    """Sample head-yaw-aligned local LiDAR heightmaps against a Rust BVH (``fg_lidar_sample_bvh_batch``)."""
    owner = _require_bvh_owner(handle, lib_path=lib_path)
    fns = owner._fns
    fn = _require_core_v4_fn(fns.lidar_sample_bvh_batch, 'fg_lidar_sample_bvh_batch')

    poses_arr = _as_packed_f64(poses_xyz_xyzw, 7, 'poses_xyz_xyzw')
    n_envs = int(poses_arr.shape[0])
    cfg_bytes, rows, cols = _snapshot_lidar_cfg(cfg)
    out_capacity = n_envs * rows * cols
    out = np.require(
        np.empty((n_envs, rows, cols), dtype=np.float64),
        dtype=np.float64,
        requirements=['C', 'A', 'W', 'O'],
    )
    with owner._lock:
        ptr = owner._handle
        if not ptr:
            raise RuntimeError('RustTriMeshBvh handle has been freed or detached')
        rc = int(
            fn(
                ctypes.c_void_p(ptr),
                _f64_ptr(poses_arr) if n_envs > 0 else None,
                n_envs,
                cfg_bytes,
                _f64_ptr(out) if out_capacity > 0 else None,
                out_capacity,
            )
        )
    if rc != 0:
        raise RuntimeError(f'fg_lidar_sample_bvh_batch failed ({rc}): {_last_error(fns.lib)}')
    return out


def lidar_sample_analytic_batch_rust(
    poses_xyz_xyzw: Sequence[Sequence[float]] | np.ndarray,
    ground_geoms5: Sequence[Sequence[float]] | np.ndarray,
    obs_fields16: Sequence[Sequence[float]] | np.ndarray,
    *,
    pitch_roll_bias2: Sequence[Sequence[float]] | np.ndarray | None = None,
    cfg: dict[str, Any] | str | bytes | None = None,
    noise: bool = False,
    rng_seed: int = 0,
    lib_path: str | Path | None = None,
) -> np.ndarray:
    """Sample analytic local LiDAR heightmaps in parallel via Rust (``fg_lidar_sample_analytic_batch``)."""
    fns = _get_core_v4_fns(lib_path)
    fn = _require_core_v4_fn(
        fns.lidar_sample_analytic_batch, 'fg_lidar_sample_analytic_batch'
    )
    seed_u64 = _validate_u64_seed(rng_seed)

    poses_arr = _as_packed_f64(poses_xyz_xyzw, 7, 'poses_xyz_xyzw')
    geoms_arr = _as_packed_f64(ground_geoms5, 5, 'ground_geoms5')
    obs_arr = _as_packed_f64(obs_fields16, 16, 'obs_fields16')
    n_envs = int(poses_arr.shape[0])
    if geoms_arr.shape[0] != n_envs or obs_arr.shape[0] != n_envs:
        raise ValueError(
            f'batch mismatch: poses={n_envs}, ground_geoms5={geoms_arr.shape[0]}, '
            f'obs_fields16={obs_arr.shape[0]}'
        )
    bias_arr: np.ndarray | None = None
    if pitch_roll_bias2 is not None:
        bias_arr = _as_packed_f64(pitch_roll_bias2, 2, 'pitch_roll_bias2')
        if bias_arr.shape[0] != n_envs:
            raise ValueError(
                f'pitch_roll_bias2 count ({bias_arr.shape[0]}) != poses count ({n_envs})'
            )

    cfg_bytes, rows, cols = _snapshot_lidar_cfg(cfg)
    out_capacity = n_envs * rows * cols
    out = np.require(
        np.empty((n_envs, rows, cols), dtype=np.float64),
        dtype=np.float64,
        requirements=['C', 'A', 'W', 'O'],
    )
    rc = int(
        fn(
            _f64_ptr(poses_arr) if n_envs > 0 else None,
            _f64_ptr(geoms_arr) if n_envs > 0 else None,
            _f64_ptr(obs_arr) if n_envs > 0 else None,
            _f64_ptr(bias_arr) if (bias_arr is not None and n_envs > 0) else None,
            n_envs,
            cfg_bytes,
            1 if noise else 0,
            seed_u64,
            _f64_ptr(out) if out_capacity > 0 else None,
            out_capacity,
        )
    )
    if rc != 0:
        raise RuntimeError(
            f'fg_lidar_sample_analytic_batch failed ({rc}): {_last_error(fns.lib)}'
        )
    return out


def visuotactile_eval_bvh_rust(
    handle: RustTriMeshBvh,
    sensor_pos: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
    sensor_quat_xyzw: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0, 1.0),
    cfg: dict[str, Any] | None = None,
    motion: dict[str, Any] | None = None,
    *,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate a GelSight-style tactile pad against a Rust BVH (``fg_visuotactile_eval_bvh_json``)."""
    owner = _require_bvh_owner(handle, lib_path=lib_path)
    fns = owner._fns
    fn = _require_core_v4_fn(
        fns.visuotactile_eval_bvh_json, 'fg_visuotactile_eval_bvh_json'
    )

    pos_arr = np.asarray(sensor_pos, dtype=np.float64).reshape(-1)
    if pos_arr.size != 3:
        raise ValueError(f'sensor_pos must have 3 elements, got {pos_arr.size}')
    quat_arr = np.asarray(sensor_quat_xyzw, dtype=np.float64).reshape(-1)
    if quat_arr.size != 4:
        raise ValueError(f'sensor_quat_xyzw must have 4 elements, got {quat_arr.size}')

    req: dict[str, Any] = {
        'sensor_pos': pos_arr.tolist(),
        'sensor_quat_xyzw': quat_arr.tolist(),
    }
    if cfg is not None:
        req['cfg'] = dict(cfg)
    if motion is not None:
        req['motion'] = dict(motion)
    req_bytes = _encode_cstr(json.dumps(req, default=_json_default), 'req_json')
    with owner._lock:
        ptr = owner._handle
        if not ptr:
            raise RuntimeError('RustTriMeshBvh handle has been freed or detached')
        out_ptr = fn(ctypes.c_void_p(ptr), req_bytes)
    return json.loads(_take_rust_json_str(fns.lib, out_ptr, 'fg_visuotactile_eval_bvh_json'))


def normalize_backend_mode(mode: str | None = 'auto') -> RustBackendMode:
    """Normalize a backend mode string (or env fallback when ``None``) to ``'auto' | 'rust' | 'python'``."""
    raw = os.environ.get(_BACKEND_ENV_VAR, 'auto') if mode is None else str(mode)
    norm = raw.lower().strip()
    if norm == 'auto':
        return 'auto'
    if norm == 'rust':
        return 'rust'
    if norm == 'python':
        return 'python'
    raise ValueError(
        f'Invalid Rust backend mode {mode!r}; expected one of {VALID_BACKEND_MODES}'
    )


def _safe_nvrtc_probe(lib_path: str | Path | None = None) -> dict[str, Any]:
    try:
        res = probe_rust_nvrtc(lib_path=lib_path)
        return dict(res) if isinstance(res, dict) else {'info': res}
    except Exception as exc:
        return {'available': False, 'error': str(exc)}


def get_rust_backend_report(
    *,
    lib_path: str | Path | None = None,
    prefer_pyo3: bool = True,
) -> dict[str, Any]:
    """Probe ``rust_backend``, ``rust_core``, ``rust_wave``, and shared kernels safely."""
    try:
        ffi = load_flexgraph_ffi(lib_path=lib_path, prefer_pyo3=prefer_pyo3)
        ffi_summary = ffi.summary_dict()
        if ffi.stale_warning:
            ffi_summary['stale_warning'] = ffi.stale_warning
        ffi_ok = bool(ffi.available)
    except Exception as exc:
        ffi_summary = {'available': False, 'mode': 'error', 'reason': str(exc)}
        ffi_ok = False

    core_ok = bool(is_rust_core_available(lib_path=lib_path))
    terrain_gpu_ok = bool(is_rust_terrain_gpu_available(lib_path=lib_path))
    core_lib = find_flexgraph_ffi_lib([lib_path] if lib_path is not None else None)
    nvrtc_info = _safe_nvrtc_probe(lib_path=lib_path) if core_ok else {'available': False}

    wave_ok = bool(is_rust_wave_available(lib_path=lib_path))
    wave_gpu_ok = bool(is_rust_wave_gpu_available(lib_path=lib_path))

    try:
        v4_symbols = _get_core_v4_fns(lib_path=lib_path).symbol_status()
        core_v4_ok = all(v4_symbols.values())
        core_v4_report: dict[str, Any] = {
            'available': core_v4_ok,
            'symbols': v4_symbols,
        }
    except Exception as exc:
        core_v4_ok = False
        core_v4_report = {
            'available': False,
            'symbols': {},
            'error': str(exc),
        }

    try:
        k_dir = get_shared_kernels_dir()
        k_files = list_shared_kernels()
        k_report: dict[str, Any] = {
            'exists': True,
            'dir': str(k_dir),
            'count': len(k_files),
            'kernels': list(k_files),
        }
    except Exception as exc:
        k_report = {
            'exists': False,
            'dir': str(SHARED_KERNELS_DIR),
            'count': 0,
            'kernels': [],
            'error': str(exc),
        }

    any_ok = ffi_ok or core_ok or wave_ok
    return {
        'available': any_ok,
        'full_rust_available': bool(ffi_ok and core_ok and wave_ok),
        'recommended_mode': 'rust' if core_ok else 'python',
        'rust_backend': ffi_summary,
        'rust_core': {
            'available': core_ok,
            'library_path': str(core_lib) if core_lib is not None else None,
            'terrain_gpu_available': terrain_gpu_ok,
            'nvrtc': nvrtc_info,
        },
        'rust_wave': {
            'available': wave_ok,
            'gpu_available': wave_gpu_ok,
        },
        'core_v4': core_v4_report,
        'shared_kernels': k_report,
    }


def _check_requirement(
    require: BackendRequirement,
    *,
    lib_path: str | Path | None = None,
) -> tuple[bool, str]:
    if require not in _VALID_REQUIREMENTS:
        raise ValueError(
            f'Invalid backend requirement {require!r}; expected one of {_VALID_REQUIREMENTS}'
        )
    if require == 'core':
        ok = bool(is_rust_core_available(lib_path=lib_path))
        return ok, 'fg_ffi Featherstone/core symbols'
    if require == 'wave':
        ok = bool(is_rust_wave_available(lib_path=lib_path))
        return ok, 'fg_ffi Wave 1-16 CPU/Rayon symbols'
    if require == 'wave_gpu':
        ok = bool(is_rust_wave_gpu_available(lib_path=lib_path))
        return ok, 'fg_ffi Wave GPU NVRTC symbols'
    if require == 'terrain_gpu':
        ok = bool(is_rust_terrain_gpu_available(lib_path=lib_path))
        return ok, 'fg_ffi terrain GPU NVRTC symbols'
    if require == 'ffi':
        try:
            ffi = load_flexgraph_ffi(lib_path=lib_path)
            return bool(ffi.available), ffi.reason or 'fg_ffi graph/world bindings'
        except Exception as exc:
            return False, str(exc)
    # require == 'any'
    if is_rust_core_available(lib_path=lib_path) or is_rust_wave_available(lib_path=lib_path):
        return True, 'fg_ffi'
    try:
        ffi = load_flexgraph_ffi(lib_path=lib_path)
        return bool(ffi.available), ffi.reason or 'fg_ffi'
    except Exception as exc:
        return False, str(exc)


def resolve_backend(
    mode: RustBackendMode | None = 'auto',
    *,
    require: BackendRequirement = 'any',
    lib_path: str | Path | None = None,
) -> ResolvedBackend:
    """Resolve ``mode`` (``'auto' | 'rust' | 'python'``) to ``'rust'`` or ``'python'``.

    When ``mode='rust'`` and the required native capability is unavailable,
    raises ``RuntimeError`` instead of silently falling back.
    """
    norm = normalize_backend_mode(mode)
    if norm == 'python':
        return 'python'
    ok, detail = _check_requirement(require, lib_path=lib_path)
    if norm == 'rust':
        if ok:
            return 'rust'
        raise RuntimeError(
            f"Requested backend mode='rust' (require={require!r}) but native Rust runtime "
            f'is unavailable ({detail})'
        )
    return 'rust' if ok else 'python'


def create_unified_solver(
    graph: Any,
    world: Any = None,
    *,
    mode: RustBackendMode | None = 'auto',
    lib_path: str | Path | None = None,
    **kwargs: Any,
) -> Any:
    """Construct a graph solver via ``resolve_backend(mode, require='ffi')``."""
    resolved = resolve_backend(mode, require='ffi', lib_path=lib_path)
    if resolved == 'rust':
        return create_solver(
            graph,
            world=world,
            backend='rust',
            strict_rust=(normalize_backend_mode(mode) == 'rust'),
            lib_path=lib_path,
            **kwargs,
        )
    return create_solver(graph, world=world, backend='python', **kwargs)
