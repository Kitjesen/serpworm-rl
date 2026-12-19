"""Unified Rust-first backend facade for FlexGraph.

Consolidates the native Rust bridge modules behind one consistent
selection and reporting API:
  * ``flexgraph.rust_backend`` (``fg_ffi`` graph/world/ROM C-ABI & solver factory)
  * ``flexgraph.rust_core`` (``fg_ffi`` Featherstone CPU/Rayon, topology & NVRTC)
  * ``flexgraph.rust_wave`` (``fg_ffi`` Wave 1-16 CPU/Rayon & GPU C-ABI modules)
  * ``core_v4_abi.rs`` lazy ``ctypes`` wrappers (narrowphase, mesh decomp, glTF/USDA,
    electro-mechanical BLDC actuator, torque SysID, and canonical L0 SceneModel/SimState)
"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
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
    'electromech_step_batch_rust',
    'gltf_to_graph_rust',
    'mesh_decompose_rust',
    'narrowphase_detect_batch_rust',
    'scene_model_validate_rust',
    'sim_state_alloc_rust',
    'sysid_identify_rust',
    'usda_to_graph_rust',
]


# ============================================================================
# Lazy-Cached C-ABI Wrappers for fg-ffi/src/core_v4_abi.rs
# ============================================================================


class _CoreV4Fns:
    """Lazily bound C-ABI symbols from ``fg-ffi/src/core_v4_abi.rs``."""

    def __init__(self, lib: ctypes.CDLL) -> None:
        self.lib = lib
        c_char_p = ctypes.c_char_p
        c_int = ctypes.c_int
        c_void_p = ctypes.c_void_p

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
        }


_CORE_V4_CACHE: dict[int, tuple[ctypes.CDLL, _CoreV4Fns]] = {}


def _get_core_v4_fns(lib_path: str | Path | None = None) -> _CoreV4Fns:
    lib = load_rust_core_ffi(lib_path)
    key = id(lib)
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


def _encode_json_payload(obj: Any) -> bytes:
    if isinstance(obj, bytes):
        return obj
    if isinstance(obj, str):
        return obj.encode('utf-8')
    return json.dumps(obj, default=_json_default).encode('utf-8')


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
    ptr = fn(json.dumps(req, default=_json_default).encode('utf-8'))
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
    verts_arr = np.asarray(vertices, dtype=np.float64)
    verts_list = [] if verts_arr.size == 0 else verts_arr.reshape(-1, 3).tolist()
    faces_arr = np.asarray(faces, dtype=np.int64)
    if faces_arr.size > 0 and bool(np.any(faces_arr < 0)):
        raise ValueError('faces indices must be non-negative')
    faces_list = [] if faces_arr.size == 0 else faces_arr.reshape(-1, 3).tolist()
    req: dict[str, Any] = {
        'vertices': verts_list,
        'faces': faces_list,
    }
    if config is not None:
        req['config'] = dict(config)
    ptr = fn(json.dumps(req, default=_json_default).encode('utf-8'))
    return json.loads(_take_rust_json_str(fns.lib, ptr, 'fg_mesh_decompose_json'))


def gltf_to_graph_rust(
    gltf_json: str,
    *,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Parse glTF 2.0 JSON into a serialized Rust ``RigidFlexGraph`` (``fg_gltf_to_graph_json``)."""
    fns = _get_core_v4_fns(lib_path)
    fn = _require_core_v4_fn(fns.gltf_to_graph_json, 'fg_gltf_to_graph_json')
    ptr = fn(gltf_json.encode('utf-8'))
    return json.loads(_take_rust_json_str(fns.lib, ptr, 'fg_gltf_to_graph_json'))


def usda_to_graph_rust(
    usda_str: str,
    *,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Parse OpenUSD ASCII ``.usda`` into a serialized Rust ``RigidFlexGraph`` (``fg_usda_to_graph_json``)."""
    fns = _get_core_v4_fns(lib_path)
    fn = _require_core_v4_fn(fns.usda_to_graph_json, 'fg_usda_to_graph_json')
    ptr = fn(usda_str.encode('utf-8'))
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
    req: dict[str, Any] = {
        'states': [dict(s) for s in states],
        'tau_des': np.asarray(tau_des, dtype=np.float64).reshape(-1).tolist(),
        'q_joint': np.asarray(q_joint, dtype=np.float64).reshape(-1).tolist(),
        'qd_joint': np.asarray(qd_joint, dtype=np.float64).reshape(-1).tolist(),
        'dt': float(dt),
    }
    if cfg is not None:
        req['cfg'] = dict(cfg)
    ptr = fn(json.dumps(req, default=_json_default).encode('utf-8'))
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
    ptr = fn(json.dumps(req, default=_json_default).encode('utf-8'))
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
