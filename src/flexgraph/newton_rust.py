"""Native Rust C-ABI bridge for FlexGraph-Newton v5 solvers (``newton_v5_abi.rs``).

Provides zero-build-dependency ``ctypes`` bindings over ``fg_ffi`` for all 32
``fg_newton_*`` entry points (Waves 1, 2, 3, 4, and 5):
  * ``fg_newton_pipeline_collide_json``
  * ``fg_newton_kamino_step_json``
  * ``fg_newton_implicit_mpm_step_json``
  * ``fg_newton_vbd_cable_step_json``
  * ``fg_newton_coupled_step_json``
  * ``fg_newton_world_create_json``
  * ``fg_newton_world_step``
  * ``fg_newton_world_get_state_json``
  * ``fg_newton_world_free``
  * ``fg_newton_serpworm_v2_run_json``
  * ``fg_newton_serpworm_v2_hetero_batch_json``
  * ``fg_newton_diff_grad_json``
  * ``fg_newton_sysid_fit_json``
  * ``fg_newton_gpu_bench_json``
  * ``fg_newton_world_dims``
  * ``fg_newton_world_body_poses_ptr``
  * ``fg_newton_world_body_vels_ptr``
  * ``fg_newton_world_cable_pos_ptr``
  * ``fg_newton_world_particle_pos_ptr``
  * ``fg_newton_world_step_raw``
  * ``fg_newton_v2_batch_create_json``
  * ``fg_newton_v2_batch_dims``
  * ``fg_newton_v2_batch_reset``
  * ``fg_newton_v2_batch_step_raw``
  * ``fg_newton_v2_batch_copy_render_state``
  * ``fg_newton_v2_batch_lidar``
  * ``fg_newton_v2_batch_obs_raw``
  * ``fg_newton_v2_batch_free``
  * ``fg_newton_kamino_vjp_json``
  * ``fg_newton_gpu_full_step_json``
  * ``fg_newton_sysid_series_fit_json``
  * ``fg_newton_gpu_v4_bench_json``
"""
from __future__ import annotations

import ctypes
import json
import math
import os
from pathlib import Path
import threading
from typing import Any

import numpy as np

from flexgraph.rust_core import (
    _last_error,
    _take_rust_json_str,
    find_flexgraph_ffi_lib,
    load_rust_core_ffi,
)

__all__ = [
    'RustNewtonV2BatchEnv',
    'RustNewtonWorld',
    'get_newton_v5_report',
    'is_newton_v5_available',
    'newton_coupled_step_rust',
    'newton_diff_grad_rust',
    'newton_gpu_bench_rust',
    'newton_gpu_full_step_rust',
    'newton_gpu_v4_bench_rust',
    'newton_implicit_mpm_step_rust',
    'newton_kamino_step_rust',
    'newton_kamino_vjp_rust',
    'newton_pipeline_collide_rust',
    'newton_serpworm_v2_hetero_batch_rust',
    'newton_serpworm_v2_run_rust',
    'newton_sysid_fit_rust',
    'newton_sysid_series_fit_rust',
    'newton_vbd_cable_step_rust',
]

_NEWTON_V5_SYMBOLS: tuple[str, ...] = (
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
    'fg_newton_world_dims',
    'fg_newton_world_body_poses_ptr',
    'fg_newton_world_body_vels_ptr',
    'fg_newton_world_cable_pos_ptr',
    'fg_newton_world_particle_pos_ptr',
    'fg_newton_world_step_raw',
    'fg_newton_v2_batch_create_json',
    'fg_newton_v2_batch_dims',
    'fg_newton_v2_batch_reset',
    'fg_newton_v2_batch_step_raw',
    'fg_newton_v2_batch_copy_render_state',
    'fg_newton_v2_batch_lidar',
    'fg_newton_v2_batch_obs_raw',
    'fg_newton_v2_batch_free',
    'fg_newton_kamino_vjp_json',
    'fg_newton_gpu_full_step_json',
    'fg_newton_sysid_series_fit_json',
    'fg_newton_gpu_v4_bench_json',
)


def _lib_cache_key(path: Path) -> str:
    try:
        return os.path.normcase(str(path.resolve()))
    except OSError:
        return os.path.normcase(str(path))


class _NewtonV5Fns:
    """Lazily bound C-ABI symbols from ``fg-ffi/src/newton_v5_abi.rs``."""

    def __init__(self, lib: ctypes.CDLL, lib_path: Path, lib_key: str) -> None:
        self.lib = lib
        self.lib_path = lib_path
        self.lib_key = lib_key

        c_char_p = ctypes.c_char_p
        c_double = ctypes.c_double
        c_int = ctypes.c_int
        c_size_t = ctypes.c_size_t
        c_uint8 = ctypes.c_uint8
        c_void_p = ctypes.c_void_p
        p_double = ctypes.POINTER(c_double)
        p_size_t = ctypes.POINTER(c_size_t)
        p_uint8 = ctypes.POINTER(c_uint8)

        def bind(name: str, argtypes: list[Any], restype: Any) -> Any:
            fn = getattr(lib, name, None)
            if fn is None:
                return None
            fn.argtypes = argtypes
            fn.restype = restype
            return fn

        # Use c_void_p for heap-allocated *mut c_char returns so _take_rust_json_str
        # decodes UTF-8 and frees the exact allocation via fg_string_free.
        self.pipeline_collide_json = bind(
            'fg_newton_pipeline_collide_json', [c_char_p], c_void_p
        )
        self.kamino_step_json = bind(
            'fg_newton_kamino_step_json', [c_char_p], c_void_p
        )
        self.implicit_mpm_step_json = bind(
            'fg_newton_implicit_mpm_step_json', [c_char_p], c_void_p
        )
        self.vbd_cable_step_json = bind(
            'fg_newton_vbd_cable_step_json', [c_char_p], c_void_p
        )
        self.coupled_step_json = bind(
            'fg_newton_coupled_step_json', [c_char_p], c_void_p
        )
        self.world_create_json = bind(
            'fg_newton_world_create_json', [c_char_p, c_char_p], c_void_p
        )
        self.world_step = bind(
            'fg_newton_world_step', [c_void_p, c_char_p, c_double], c_void_p
        )
        self.world_get_state_json = bind(
            'fg_newton_world_get_state_json', [c_void_p], c_void_p
        )
        self.world_free = bind('fg_newton_world_free', [c_void_p], None)
        self.serpworm_v2_run_json = bind(
            'fg_newton_serpworm_v2_run_json', [c_char_p], c_void_p
        )
        self.serpworm_v2_hetero_batch_json = bind(
            'fg_newton_serpworm_v2_hetero_batch_json', [c_char_p], c_void_p
        )
        self.diff_grad_json = bind(
            'fg_newton_diff_grad_json', [c_char_p], c_void_p
        )
        self.sysid_fit_json = bind(
            'fg_newton_sysid_fit_json', [c_char_p], c_void_p
        )
        self.gpu_bench_json = bind(
            'fg_newton_gpu_bench_json', [c_char_p], c_void_p
        )
        # Wave 3 zero-copy world views, batch RL env, adjoint VJP, and full GPU step.
        self.world_dims = bind(
            'fg_newton_world_dims', [c_void_p, p_size_t, p_size_t, p_size_t], c_int
        )
        self.world_body_poses_ptr = bind(
            'fg_newton_world_body_poses_ptr', [c_void_p], p_double
        )
        self.world_body_vels_ptr = bind(
            'fg_newton_world_body_vels_ptr', [c_void_p], p_double
        )
        self.world_cable_pos_ptr = bind(
            'fg_newton_world_cable_pos_ptr', [c_void_p], p_double
        )
        self.world_particle_pos_ptr = bind(
            'fg_newton_world_particle_pos_ptr', [c_void_p], p_double
        )
        self.world_step_raw = bind(
            'fg_newton_world_step_raw',
            [c_void_p, p_double, c_size_t, p_double, c_size_t, c_double],
            c_int,
        )
        self.v2_batch_create_json = bind(
            'fg_newton_v2_batch_create_json', [c_char_p], c_void_p
        )
        self.v2_batch_dims = bind(
            'fg_newton_v2_batch_dims',
            [c_void_p, c_size_t, p_size_t, p_size_t, p_size_t, p_size_t],
            c_int,
        )
        self.v2_batch_reset = bind(
            'fg_newton_v2_batch_reset', [c_void_p, p_uint8, c_size_t], c_int
        )
        self.v2_batch_step_raw = bind(
            'fg_newton_v2_batch_step_raw',
            [
                c_void_p,
                p_double,
                c_size_t,
                c_double,
                c_double,
                p_double,
                p_double,
                p_uint8,
                p_double,
            ],
            c_int,
        )
        self.v2_batch_copy_render_state = bind(
            'fg_newton_v2_batch_copy_render_state',
            [c_void_p, c_size_t, p_double, c_size_t, p_double, c_size_t, p_double, c_size_t],
            c_int,
        )
        self.v2_batch_lidar = bind(
            'fg_newton_v2_batch_lidar', [c_void_p, c_size_t, p_double, c_size_t], c_int
        )
        self.v2_batch_obs_raw = bind(
            'fg_newton_v2_batch_obs_raw',
            [c_void_p, c_size_t, c_double, p_double, c_size_t],
            c_int,
        )
        self.v2_batch_free = bind('fg_newton_v2_batch_free', [c_void_p], None)
        self.kamino_vjp_json = bind(
            'fg_newton_kamino_vjp_json', [c_char_p], c_void_p
        )
        self.gpu_full_step_json = bind(
            'fg_newton_gpu_full_step_json', [c_char_p], c_void_p
        )
        # Wave 4 multi-timestamp SysID series fit and sparse-MPM / shared-VRAM GPU v4 benchmark.
        self.sysid_series_fit_json = bind(
            'fg_newton_sysid_series_fit_json', [c_char_p], c_void_p
        )
        self.gpu_v4_bench_json = bind(
            'fg_newton_gpu_v4_bench_json', [c_char_p], c_void_p
        )

    def symbol_status(self) -> dict[str, bool]:
        return {
            'fg_newton_pipeline_collide_json': self.pipeline_collide_json is not None,
            'fg_newton_kamino_step_json': self.kamino_step_json is not None,
            'fg_newton_implicit_mpm_step_json': self.implicit_mpm_step_json is not None,
            'fg_newton_vbd_cable_step_json': self.vbd_cable_step_json is not None,
            'fg_newton_coupled_step_json': self.coupled_step_json is not None,
            'fg_newton_world_create_json': self.world_create_json is not None,
            'fg_newton_world_step': self.world_step is not None,
            'fg_newton_world_get_state_json': self.world_get_state_json is not None,
            'fg_newton_world_free': self.world_free is not None,
            'fg_newton_serpworm_v2_run_json': self.serpworm_v2_run_json is not None,
            'fg_newton_serpworm_v2_hetero_batch_json': self.serpworm_v2_hetero_batch_json is not None,
            'fg_newton_diff_grad_json': self.diff_grad_json is not None,
            'fg_newton_sysid_fit_json': self.sysid_fit_json is not None,
            'fg_newton_gpu_bench_json': self.gpu_bench_json is not None,
            'fg_newton_world_dims': self.world_dims is not None,
            'fg_newton_world_body_poses_ptr': self.world_body_poses_ptr is not None,
            'fg_newton_world_body_vels_ptr': self.world_body_vels_ptr is not None,
            'fg_newton_world_cable_pos_ptr': self.world_cable_pos_ptr is not None,
            'fg_newton_world_particle_pos_ptr': self.world_particle_pos_ptr is not None,
            'fg_newton_world_step_raw': self.world_step_raw is not None,
            'fg_newton_v2_batch_create_json': self.v2_batch_create_json is not None,
            'fg_newton_v2_batch_dims': self.v2_batch_dims is not None,
            'fg_newton_v2_batch_reset': self.v2_batch_reset is not None,
            'fg_newton_v2_batch_step_raw': self.v2_batch_step_raw is not None,
            'fg_newton_v2_batch_copy_render_state': self.v2_batch_copy_render_state is not None,
            'fg_newton_v2_batch_lidar': self.v2_batch_lidar is not None,
            'fg_newton_v2_batch_obs_raw': self.v2_batch_obs_raw is not None,
            'fg_newton_v2_batch_free': self.v2_batch_free is not None,
            'fg_newton_kamino_vjp_json': self.kamino_vjp_json is not None,
            'fg_newton_gpu_full_step_json': self.gpu_full_step_json is not None,
            'fg_newton_sysid_series_fit_json': self.sysid_series_fit_json is not None,
            'fg_newton_gpu_v4_bench_json': self.gpu_v4_bench_json is not None,
        }


_NEWTON_V5_LOCK = threading.RLock()
_NEWTON_V5_CACHE: dict[str, tuple[ctypes.CDLL, _NewtonV5Fns]] = {}


def _resolve_lib_path(lib_path: str | Path | None = None) -> Path:
    resolved = Path(lib_path).resolve() if lib_path is not None else find_flexgraph_ffi_lib()
    if resolved is None or not resolved.is_file():
        raise FileNotFoundError(
            'Could not locate fg_ffi native library. Build with `cargo build --release -p fg-ffi`.'
        )
    return resolved


def _get_newton_v5_fns(lib_path: str | Path | None = None) -> _NewtonV5Fns:
    resolved = _resolve_lib_path(lib_path)
    key = _lib_cache_key(resolved)
    with _NEWTON_V5_LOCK:
        cached = _NEWTON_V5_CACHE.get(key)
        if cached is not None:
            return cached[1]
        lib = load_rust_core_ffi(resolved)
        fns = _NewtonV5Fns(lib, resolved, key)
        _NEWTON_V5_CACHE[key] = (lib, fns)
        return fns


def _require_fn(fn: Any, name: str) -> Any:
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


def _encode_json_payload(obj: Any, name: str = 'json_payload') -> bytes:
    if isinstance(obj, (bytes, bytearray, memoryview, str)):
        return _encode_cstr(obj, name)
    return _encode_cstr(json.dumps(obj, default=_json_default, allow_nan=False), name)


def _validate_dt(dt: float) -> float:
    if isinstance(dt, bool):
        raise TypeError(f'dt must be a positive finite float, got bool ({dt!r})')
    dt_val = float(dt)
    if not math.isfinite(dt_val) or dt_val <= 0.0:
        raise ValueError(f'dt must be finite and > 0, got {dt!r}')
    return dt_val


def _call_json_unary(
    fn_attr: str,
    symbol: str,
    req: dict[str, Any] | str | bytes,
    *,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    fns = _get_newton_v5_fns(lib_path)
    fn = _require_fn(getattr(fns, fn_attr), symbol)
    payload = _encode_json_payload(req, 'req')
    ptr = fn(payload)
    return json.loads(_take_rust_json_str(fns.lib, ptr, symbol))


def get_newton_v5_report(lib_path: str | Path | None = None) -> dict[str, Any]:
    """Report availability and exported status of all 31 ``fg_newton_*`` C-ABI symbols."""
    resolved_str: str | None = None
    try:
        resolved = _resolve_lib_path(lib_path)
        resolved_str = str(resolved)
        fns = _get_newton_v5_fns(resolved)
    except (FileNotFoundError, OSError, AttributeError, RuntimeError):
        symbols = {sym: False for sym in _NEWTON_V5_SYMBOLS}
        return {
            'available': False,
            'lib_path': resolved_str,
            'symbol_count': 0,
            'symbols': symbols,
        }
    symbols = fns.symbol_status()
    count = sum(1 for ok in symbols.values() if ok)
    return {
        'available': count == len(_NEWTON_V5_SYMBOLS),
        'lib_path': str(fns.lib_path),
        'symbol_count': count,
        'symbols': symbols,
    }


def is_newton_v5_available(lib_path: str | Path | None = None) -> bool:
    """Return ``True`` iff ``fg_ffi`` is loadable and exports all 31 ``fg_newton_*`` symbols."""
    return bool(get_newton_v5_report(lib_path=lib_path)['available'])


def newton_pipeline_collide_rust(
    req: dict[str, Any] | str | bytes,
    *,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run multi-world collision detection via ``fg_newton_pipeline_collide_json``."""
    return _call_json_unary(
        'pipeline_collide_json',
        'fg_newton_pipeline_collide_json',
        req,
        lib_path=lib_path,
    )


def newton_kamino_step_rust(
    req: dict[str, Any] | str | bytes,
    *,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Advance a Kamino Proximal-ADMM rigid-body step via ``fg_newton_kamino_step_json``."""
    return _call_json_unary(
        'kamino_step_json',
        'fg_newton_kamino_step_json',
        req,
        lib_path=lib_path,
    )


def newton_implicit_mpm_step_rust(
    req: dict[str, Any] | str | bytes,
    *,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Advance a matrix-free implicit Newton-PCG MLS-MPM step via ``fg_newton_implicit_mpm_step_json``."""
    return _call_json_unary(
        'implicit_mpm_step_json',
        'fg_newton_implicit_mpm_step_json',
        req,
        lib_path=lib_path,
    )


def newton_vbd_cable_step_rust(
    req: dict[str, Any] | str | bytes,
    *,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Advance a unified colored VBD cable step via ``fg_newton_vbd_cable_step_json``."""
    return _call_json_unary(
        'vbd_cable_step_json',
        'fg_newton_vbd_cable_step_json',
        req,
        lib_path=lib_path,
    )


def newton_coupled_step_rust(
    req: dict[str, Any] | str | bytes,
    *,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Advance a coupled/heterogeneous multi-world step via ``fg_newton_coupled_step_json``."""
    return _call_json_unary(
        'coupled_step_json',
        'fg_newton_coupled_step_json',
        req,
        lib_path=lib_path,
    )


def newton_serpworm_v2_run_rust(
    req: dict[str, Any] | str | bytes,
    *,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run a coupled SerpWorm V2 Newton v5 rollout via ``fg_newton_serpworm_v2_run_json``."""
    return _call_json_unary(
        'serpworm_v2_run_json',
        'fg_newton_serpworm_v2_run_json',
        req,
        lib_path=lib_path,
    )


def newton_serpworm_v2_hetero_batch_rust(
    req: dict[str, Any] | str | bytes,
    *,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run a parallel heterogeneous SerpWorm V2 batch via ``fg_newton_serpworm_v2_hetero_batch_json``."""
    return _call_json_unary(
        'serpworm_v2_hetero_batch_json',
        'fg_newton_serpworm_v2_hetero_batch_json',
        req,
        lib_path=lib_path,
    )


def newton_diff_grad_rust(
    req: dict[str, Any] | str | bytes,
    *,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate IFT or central-FD trajectory gradients via ``fg_newton_diff_grad_json``."""
    return _call_json_unary(
        'diff_grad_json',
        'fg_newton_diff_grad_json',
        req,
        lib_path=lib_path,
    )


def newton_sysid_fit_rust(
    req: dict[str, Any] | str | bytes,
    *,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run projected Adam system identification via ``fg_newton_sysid_fit_json``."""
    return _call_json_unary(
        'sysid_fit_json',
        'fg_newton_sysid_fit_json',
        req,
        lib_path=lib_path,
    )


def newton_gpu_bench_rust(
    req: dict[str, Any] | str | bytes | None = None,
    *,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the Newton v5 GPU coupled MPM + VBD CUDA-Graph benchmark via ``fg_newton_gpu_bench_json``."""
    payload = {} if req is None else req
    return _call_json_unary(
        'gpu_bench_json',
        'fg_newton_gpu_bench_json',
        payload,
        lib_path=lib_path,
    )


def newton_kamino_vjp_rust(
    model: dict[str, Any],
    init_state: dict[str, Any],
    controls: list[dict[str, Any]] | None,
    kamino: dict[str, Any] | None = None,
    *,
    cell_size: float = 0.25,
    dt: float = 0.004,
    steps: int = 1,
    loss: dict[str, Any],
    params: list[dict[str, Any]],
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run reverse-mode Kamino active-set adjoint VJP via ``fg_newton_kamino_vjp_json``."""
    dt_val = _validate_dt(dt)
    cs_val = float(cell_size)
    if not math.isfinite(cs_val) or cs_val <= 0.0:
        raise ValueError(f'cell_size must be finite and > 0, got {cell_size!r}')
    if isinstance(steps, bool) or int(steps) <= 0:
        raise ValueError(f'steps must be a positive integer, got {steps!r}')
    req: dict[str, Any] = {
        'model': model,
        'init_state': init_state,
        'controls': [] if controls is None else controls,
        'cell_size': cs_val,
        'dt': dt_val,
        'steps': int(steps),
        'loss': loss,
        'params': params,
    }
    if kamino is not None:
        req['kamino'] = kamino
    return _call_json_unary(
        'kamino_vjp_json',
        'fg_newton_kamino_vjp_json',
        req,
        lib_path=lib_path,
    )


def newton_gpu_full_step_rust(
    *,
    n_worlds: int = 4096,
    n_particles: int = 512,
    n_cables: int = 32,
    iters: int = 20,
    fp64: bool = True,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the full multi-world GPU Kamino + general MLS-MPM + VBD benchmark via ``fg_newton_gpu_full_step_json``."""
    req = {
        'n_worlds': int(n_worlds),
        'n_particles': int(n_particles),
        'n_cables': int(n_cables),
        'iters': int(iters),
        'fp64': bool(fp64),
    }
    return _call_json_unary(
        'gpu_full_step_json',
        'fg_newton_gpu_full_step_json',
        req,
        lib_path=lib_path,
    )


def newton_sysid_series_fit_rust(
    req: dict[str, Any] | str | bytes,
    *,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run multi-timestamp projected Adam system identification via ``fg_newton_sysid_series_fit_json``."""
    return _call_json_unary(
        'sysid_series_fit_json',
        'fg_newton_sysid_series_fit_json',
        req,
        lib_path=lib_path,
    )


def newton_gpu_v4_bench_rust(
    *,
    n_particles: int = 512,
    n_cables: int = 16,
    iters: int = 20,
    fp64: bool = True,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the Wave 4 sparse-MPM and shared-VRAM closed-loop GPU benchmark via ``fg_newton_gpu_v4_bench_json``."""
    req = {
        'n_particles': int(n_particles),
        'n_cables': int(n_cables),
        'iters': int(iters),
        'fp64': bool(fp64),
    }
    return _call_json_unary(
        'gpu_v4_bench_json',
        'fg_newton_gpu_v4_bench_json',
        req,
        lib_path=lib_path,
    )


def _validate_finite_float(val: float, name: str) -> float:
    if isinstance(val, bool):
        raise TypeError(f'{name} must be a finite float, got bool ({val!r})')
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f'{name} must be finite, got {val!r}')
    return fval


def _empty_readonly_f64(cols: int) -> np.ndarray:
    arr = np.empty((0, cols), dtype=np.float64)
    arr.setflags(write=False)
    return arr


class _WorldHandleOwner:
    """Ref-counted owner ensuring native world memory outlives every zero-copy NumPy view."""

    __slots__ = ('handle', '_world_free', '_lock')

    def __init__(self, handle: int, world_free: Any, lock: threading.RLock) -> None:
        self.handle = int(handle)
        self._world_free = world_free
        self._lock = lock

    def detach(self) -> int:
        with self._lock:
            ptr = self.handle
            self.handle = 0
            return ptr

    def close(self) -> None:
        with self._lock:
            ptr = self.handle
            if ptr:
                self.handle = 0
                if self._world_free is not None:
                    self._world_free(ctypes.c_void_p(ptr))

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class _OwnedReadOnlyBuffer:
    """Read-only ``__array_interface__`` shim pinning ``_WorldHandleOwner`` as ``ndarray.base``."""

    __slots__ = ('_owner', '__array_interface__')

    def __init__(
        self, owner: _WorldHandleOwner, addr: int, shape: tuple[int, int]
    ) -> None:
        self._owner = owner
        self.__array_interface__ = {
            'shape': shape,
            'typestr': np.dtype(np.float64).str,
            'data': (int(addr), True),
            'version': 3,
        }


class RustNewtonWorld:
    """Thread-safe RAII owner for a stateful native Rust Newton v5 world handle."""

    def __init__(
        self,
        model: dict[str, Any] | str | bytes,
        solver_cfg: dict[str, Any] | str | bytes | None = None,
        *,
        lib_path: str | Path | None = None,
    ) -> None:
        fns = _get_newton_v5_fns(lib_path)
        create_fn = _require_fn(fns.world_create_json, 'fg_newton_world_create_json')
        _require_fn(fns.world_step, 'fg_newton_world_step')
        _require_fn(fns.world_get_state_json, 'fg_newton_world_get_state_json')
        _require_fn(fns.world_free, 'fg_newton_world_free')

        model_bytes = _encode_json_payload(model, 'model')
        cfg_bytes = (
            _encode_json_payload(solver_cfg, 'solver_cfg') if solver_cfg is not None else None
        )
        ptr = create_fn(model_bytes, cfg_bytes)
        if not ptr:
            raise RuntimeError(f'fg_newton_world_create_json failed: {_last_error(fns.lib)}')

        self._lock = threading.RLock()
        self._fns = fns
        self._owner: _WorldHandleOwner | None = _WorldHandleOwner(
            int(ptr), fns.world_free, self._lock
        )

    @property
    def _handle(self) -> int:
        owner = self._owner
        return owner.handle if owner is not None else 0

    @property
    def handle(self) -> int:
        with self._lock:
            ptr = self._handle
            if not ptr:
                raise RuntimeError('RustNewtonWorld handle has been freed or detached')
            return ptr

    @property
    def closed(self) -> bool:
        with self._lock:
            return not self._handle

    def detach(self) -> int:
        """Transfer ownership of the raw pointer out of this wrapper."""
        with self._lock:
            owner = self._owner
            if owner is None:
                raise RuntimeError('RustNewtonWorld handle has already been freed or detached')
            ptr = owner.detach()
            if not ptr:
                raise RuntimeError('RustNewtonWorld handle has already been freed or detached')
            self._owner = None
            return ptr

    def __copy__(self) -> Any:
        raise TypeError('RustNewtonWorld cannot be copied; share the instance or call detach()')

    def __deepcopy__(self, memo: Any) -> Any:
        del memo
        raise TypeError(
            'RustNewtonWorld cannot be deep-copied; share the instance or call detach()'
        )

    def __reduce__(self) -> Any:
        raise TypeError('RustNewtonWorld cannot be pickled')

    def __reduce_ex__(self, protocol: Any) -> Any:
        del protocol
        raise TypeError('RustNewtonWorld cannot be pickled')

    def step(
        self,
        control: dict[str, Any] | str | bytes | None = None,
        dt: float = 0.002,
    ) -> dict[str, Any]:
        """Advance the stateful world by ``dt`` seconds and return step diagnostics."""
        dt_val = _validate_dt(dt)
        ctrl_bytes = _encode_json_payload(control, 'control') if control is not None else None
        with self._lock:
            ptr = self._handle
            if not ptr:
                raise RuntimeError('RustNewtonWorld handle has been freed or detached')
            fn = _require_fn(self._fns.world_step, 'fg_newton_world_step')
            out_ptr = fn(ctypes.c_void_p(ptr), ctrl_bytes, dt_val)
            return json.loads(
                _take_rust_json_str(self._fns.lib, out_ptr, 'fg_newton_world_step')
            )

    def _dims_locked(self, ptr: int) -> tuple[int, int, int]:
        fn = _require_fn(self._fns.world_dims, 'fg_newton_world_dims')
        n_bodies = ctypes.c_size_t(0)
        n_cable_verts = ctypes.c_size_t(0)
        n_particles = ctypes.c_size_t(0)
        rc = fn(
            ctypes.c_void_p(ptr),
            ctypes.byref(n_bodies),
            ctypes.byref(n_cable_verts),
            ctypes.byref(n_particles),
        )
        if rc != 0:
            raise RuntimeError(
                f'fg_newton_world_dims failed (rc={rc}): {_last_error(self._fns.lib)}'
            )
        return (int(n_bodies.value), int(n_cable_verts.value), int(n_particles.value))

    def dims(self) -> tuple[int, int, int]:
        """Return ``(n_bodies, n_cable_verts, n_particles)`` for the world state buffers."""
        with self._lock:
            ptr = self._handle
            if not ptr:
                raise RuntimeError('RustNewtonWorld handle has been freed or detached')
            return self._dims_locked(ptr)

    def _readonly_view(self, dim_index: int, ptr_attr: str, symbol: str, cols: int) -> np.ndarray:
        with self._lock:
            owner = self._owner
            ptr = owner.handle if owner is not None else 0
            if not ptr or owner is None:
                raise RuntimeError('RustNewtonWorld handle has been freed or detached')
            rows = self._dims_locked(ptr)[dim_index]
            if rows == 0:
                return _empty_readonly_f64(cols)
            fn = _require_fn(getattr(self._fns, ptr_attr), symbol)
            raw_ptr = fn(ctypes.c_void_p(ptr))
            if not raw_ptr:
                raise RuntimeError(f'{symbol} returned null: {_last_error(self._fns.lib)}')
            addr = ctypes.cast(raw_ptr, ctypes.c_void_p).value
            if not addr:
                raise RuntimeError(f'{symbol} returned null address')
            view = np.array(_OwnedReadOnlyBuffer(owner, addr, (rows, cols)), copy=False)
            view.setflags(write=False)
            return view

    @property
    def body_poses_view(self) -> np.ndarray:
        """Zero-copy read-only ``(n_bodies, 7)`` FP64 view ``[px, py, pz, qx, qy, qz, qw]``."""
        return self._readonly_view(0, 'world_body_poses_ptr', 'fg_newton_world_body_poses_ptr', 7)

    @property
    def body_vels_view(self) -> np.ndarray:
        """Zero-copy read-only ``(n_bodies, 6)`` FP64 view ``[vx, vy, vz, wx, wy, wz]``."""
        return self._readonly_view(0, 'world_body_vels_ptr', 'fg_newton_world_body_vels_ptr', 6)

    @property
    def cable_pos_view(self) -> np.ndarray:
        """Zero-copy read-only ``(n_cable_verts, 3)`` FP64 cable vertex positions view."""
        return self._readonly_view(1, 'world_cable_pos_ptr', 'fg_newton_world_cable_pos_ptr', 3)

    @property
    def particle_pos_view(self) -> np.ndarray:
        """Zero-copy read-only ``(n_particles, 3)`` FP64 MPM particle positions view."""
        return self._readonly_view(
            2, 'world_particle_pos_ptr', 'fg_newton_world_particle_pos_ptr', 3
        )

    def step_raw(
        self,
        dt: float,
        joint_target_pos: np.ndarray | None = None,
        body_wrench_ext: np.ndarray | None = None,
    ) -> None:
        """Advance the stateful world without JSON serialization overhead."""
        dt_val = _validate_dt(dt)
        null_dp = ctypes.POINTER(ctypes.c_double)()

        jt_arr: np.ndarray | None = None
        jt_sentinel: ctypes.c_double | None = None
        jt_ptr = null_dp
        n_joints = 0
        if joint_target_pos is not None:
            jt_arr = np.ascontiguousarray(joint_target_pos, dtype=np.float64)
            if jt_arr.ndim != 1:
                raise ValueError(
                    f'joint_target_pos must be 1D, got shape {jt_arr.shape}'
                )
            if jt_arr.size > 0:
                if not np.all(np.isfinite(jt_arr)):
                    raise ValueError('joint_target_pos contains non-finite values')
                jt_ptr = jt_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                n_joints = int(jt_arr.shape[0])
            else:
                jt_sentinel = ctypes.c_double(0.0)
                jt_ptr = ctypes.pointer(jt_sentinel)
                n_joints = 0

        bw_arr: np.ndarray | None = None
        bw_sentinel: ctypes.c_double | None = None
        bw_ptr = null_dp
        n_bodies = 0
        if body_wrench_ext is not None:
            bw_arr = np.ascontiguousarray(body_wrench_ext, dtype=np.float64)
            if bw_arr.ndim != 2 or bw_arr.shape[1] != 6:
                raise ValueError(
                    f'body_wrench_ext must have shape (n_bodies, 6), got {bw_arr.shape}'
                )
            if bw_arr.size > 0:
                if not np.all(np.isfinite(bw_arr)):
                    raise ValueError('body_wrench_ext contains non-finite values')
                bw_ptr = bw_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
                n_bodies = int(bw_arr.shape[0])
            else:
                bw_sentinel = ctypes.c_double(0.0)
                bw_ptr = ctypes.pointer(bw_sentinel)
                n_bodies = 0

        with self._lock:
            ptr = self._handle
            if not ptr:
                raise RuntimeError('RustNewtonWorld handle has been freed or detached')
            fn = _require_fn(self._fns.world_step_raw, 'fg_newton_world_step_raw')
            rc = fn(ctypes.c_void_p(ptr), jt_ptr, n_joints, bw_ptr, n_bodies, dt_val)
            if rc != 0:
                raise RuntimeError(
                    f'fg_newton_world_step_raw failed (rc={rc}): {_last_error(self._fns.lib)}'
                )

    def get_state(self) -> dict[str, Any]:
        """Return the current serialized ``NewtonState`` snapshot as a Python dict."""
        with self._lock:
            ptr = self._handle
            if not ptr:
                raise RuntimeError('RustNewtonWorld handle has been freed or detached')
            fn = _require_fn(
                self._fns.world_get_state_json, 'fg_newton_world_get_state_json'
            )
            out_ptr = fn(ctypes.c_void_p(ptr))
            return json.loads(
                _take_rust_json_str(
                    self._fns.lib, out_ptr, 'fg_newton_world_get_state_json'
                )
            )

    def close(self) -> None:
        """Drop this wrapper's ownership reference; native memory frees once all views release."""
        with self._lock:
            self._owner = None

    def __enter__(self) -> RustNewtonWorld:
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


class RustNewtonV2BatchEnv:
    """Thread-safe RAII owner for a Rayon-parallel heterogeneous SerpWorm V2 batch handle."""

    def __init__(
        self,
        configs: list[dict[str, Any]],
        *,
        lib_path: str | Path | None = None,
    ) -> None:
        if not configs:
            raise ValueError('configs must be a non-empty list of NewtonSerpWormV2Config dicts')
        fns = _get_newton_v5_fns(lib_path)
        create_fn = _require_fn(fns.v2_batch_create_json, 'fg_newton_v2_batch_create_json')
        _require_fn(fns.v2_batch_dims, 'fg_newton_v2_batch_dims')
        _require_fn(fns.v2_batch_reset, 'fg_newton_v2_batch_reset')
        _require_fn(fns.v2_batch_step_raw, 'fg_newton_v2_batch_step_raw')
        _require_fn(fns.v2_batch_copy_render_state, 'fg_newton_v2_batch_copy_render_state')
        _require_fn(fns.v2_batch_lidar, 'fg_newton_v2_batch_lidar')
        _require_fn(fns.v2_batch_obs_raw, 'fg_newton_v2_batch_obs_raw')
        _require_fn(fns.v2_batch_free, 'fg_newton_v2_batch_free')

        cfg_bytes = _encode_json_payload(configs, 'configs')
        ptr = create_fn(cfg_bytes)
        if not ptr:
            raise RuntimeError(
                f'fg_newton_v2_batch_create_json failed: {_last_error(fns.lib)}'
            )

        self._lock = threading.RLock()
        self._fns = fns
        self._handle: int = int(ptr)
        self._n_envs: int = len(configs)

    @property
    def n_envs(self) -> int:
        return self._n_envs

    @property
    def handle(self) -> int:
        with self._lock:
            if not self._handle:
                raise RuntimeError('RustNewtonV2BatchEnv handle has been freed or detached')
            return self._handle

    @property
    def closed(self) -> bool:
        with self._lock:
            return not self._handle

    def detach(self) -> int:
        """Transfer ownership of the raw batch pointer out of this wrapper."""
        with self._lock:
            ptr = self._handle
            if not ptr:
                raise RuntimeError(
                    'RustNewtonV2BatchEnv handle has already been freed or detached'
                )
            self._handle = 0
            return ptr

    def __copy__(self) -> Any:
        raise TypeError('RustNewtonV2BatchEnv cannot be copied; share the instance or call detach()')

    def __deepcopy__(self, memo: Any) -> Any:
        del memo
        raise TypeError(
            'RustNewtonV2BatchEnv cannot be deep-copied; share the instance or call detach()'
        )

    def __reduce__(self) -> Any:
        raise TypeError('RustNewtonV2BatchEnv cannot be pickled')

    def __reduce_ex__(self, protocol: Any) -> Any:
        del protocol
        raise TypeError('RustNewtonV2BatchEnv cannot be pickled')

    def _validate_env_idx(self, env_idx: int) -> int:
        if isinstance(env_idx, bool):
            raise TypeError(f'env_idx must be an int, got bool ({env_idx!r})')
        idx = int(env_idx)
        if not (0 <= idx < self._n_envs):
            raise IndexError(f'env_idx {idx} out of range [0, {self._n_envs})')
        return idx

    def _dims_locked(self, ptr: int, env_idx: int) -> tuple[int, int, int, int]:
        fn = _require_fn(self._fns.v2_batch_dims, 'fg_newton_v2_batch_dims')
        n_envs = ctypes.c_size_t(0)
        n_bodies = ctypes.c_size_t(0)
        n_cable_verts = ctypes.c_size_t(0)
        n_particles = ctypes.c_size_t(0)
        rc = fn(
            ctypes.c_void_p(ptr),
            env_idx,
            ctypes.byref(n_envs),
            ctypes.byref(n_bodies),
            ctypes.byref(n_cable_verts),
            ctypes.byref(n_particles),
        )
        if rc != 0:
            raise RuntimeError(
                f'fg_newton_v2_batch_dims failed (rc={rc}): {_last_error(self._fns.lib)}'
            )
        return (
            int(n_envs.value),
            int(n_bodies.value),
            int(n_cable_verts.value),
            int(n_particles.value),
        )

    def dims(self, env_idx: int = 0) -> tuple[int, int, int, int]:
        """Return ``(n_envs, n_bodies, n_cable_verts, n_particles)`` for ``env_idx``."""
        idx = self._validate_env_idx(env_idx)
        with self._lock:
            ptr = self._handle
            if not ptr:
                raise RuntimeError('RustNewtonV2BatchEnv handle has been freed or detached')
            return self._dims_locked(ptr, idx)

    def reset(self, mask: np.ndarray | list[bool] | None = None) -> None:
        """Reset environments selected by boolean ``mask`` (or all when ``None``)."""
        if mask is None:
            mask_u8 = np.ones((self._n_envs,), dtype=np.uint8)
        else:
            mask_bool = np.asarray(mask, dtype=bool)
            if mask_bool.shape != (self._n_envs,):
                raise ValueError(
                    f'reset mask must have shape ({self._n_envs},), got {mask_bool.shape}'
                )
            mask_u8 = np.ascontiguousarray(mask_bool, dtype=np.uint8)

        with self._lock:
            ptr = self._handle
            if not ptr:
                raise RuntimeError('RustNewtonV2BatchEnv handle has been freed or detached')
            fn = _require_fn(self._fns.v2_batch_reset, 'fg_newton_v2_batch_reset')
            rc = fn(
                ctypes.c_void_p(ptr),
                mask_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self._n_envs,
            )
            if rc != 0:
                raise RuntimeError(
                    f'fg_newton_v2_batch_reset failed (rc={rc}): {_last_error(self._fns.lib)}'
                )

    def step_raw(
        self,
        actions_17d: np.ndarray,
        dt: float = 0.004,
        v_cmd: float = 0.25,
        *,
        return_telemetry: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Step all environments with ``(n_envs, 17)`` actions and return ``(obs, rew, done, tele)``."""
        dt_val = _validate_dt(dt)
        v_cmd_val = _validate_finite_float(v_cmd, 'v_cmd')
        acts = np.ascontiguousarray(actions_17d, dtype=np.float64)
        if acts.shape != (self._n_envs, 17):
            raise ValueError(
                f'actions_17d must have shape ({self._n_envs}, 17), got {acts.shape}'
            )
        if not np.all(np.isfinite(acts)):
            raise ValueError('actions_17d contains non-finite values')

        obs = np.empty((self._n_envs, 71), dtype=np.float64)
        rew = np.empty((self._n_envs,), dtype=np.float64)
        done_u8 = np.empty((self._n_envs,), dtype=np.uint8)
        tele = np.empty((self._n_envs, 8), dtype=np.float64) if return_telemetry else None
        p_double = ctypes.POINTER(ctypes.c_double)
        tele_ptr = tele.ctypes.data_as(p_double) if tele is not None else p_double()

        with self._lock:
            ptr = self._handle
            if not ptr:
                raise RuntimeError('RustNewtonV2BatchEnv handle has been freed or detached')
            fn = _require_fn(self._fns.v2_batch_step_raw, 'fg_newton_v2_batch_step_raw')
            rc = fn(
                ctypes.c_void_p(ptr),
                acts.ctypes.data_as(p_double),
                self._n_envs,
                dt_val,
                v_cmd_val,
                obs.ctypes.data_as(p_double),
                rew.ctypes.data_as(p_double),
                done_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                tele_ptr,
            )
            if rc != 0:
                raise RuntimeError(
                    f'fg_newton_v2_batch_step_raw failed (rc={rc}): {_last_error(self._fns.lib)}'
                )
        return obs, rew, done_u8.astype(bool), tele

    def get_render_state(self, env_idx: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Copy live ``(body_poses [N_b, 7], cable_pos [N_c, 3], particle_pos [N_p, 3])``."""
        idx = self._validate_env_idx(env_idx)
        p_double = ctypes.POINTER(ctypes.c_double)
        with self._lock:
            ptr = self._handle
            if not ptr:
                raise RuntimeError('RustNewtonV2BatchEnv handle has been freed or detached')
            _, n_bodies, n_cable_verts, n_particles = self._dims_locked(ptr, idx)
            poses = np.empty((n_bodies, 7), dtype=np.float64)
            cable = np.empty((n_cable_verts, 3), dtype=np.float64)
            particles = np.empty((n_particles, 3), dtype=np.float64)
            fn = _require_fn(
                self._fns.v2_batch_copy_render_state, 'fg_newton_v2_batch_copy_render_state'
            )
            rc = fn(
                ctypes.c_void_p(ptr),
                idx,
                poses.ctypes.data_as(p_double) if n_bodies > 0 else p_double(),
                poses.size if n_bodies > 0 else 0,
                cable.ctypes.data_as(p_double) if n_cable_verts > 0 else p_double(),
                cable.size if n_cable_verts > 0 else 0,
                particles.ctypes.data_as(p_double) if n_particles > 0 else p_double(),
                particles.size if n_particles > 0 else 0,
            )
            if rc != 0:
                raise RuntimeError(
                    f'fg_newton_v2_batch_copy_render_state failed (rc={rc}): {_last_error(self._fns.lib)}'
                )
        return poses, cable, particles

    def get_obs(self, v_cmd: float = 0.25) -> np.ndarray:
        """Read live normalized ``(n_envs, 71)`` FP64 observations without stepping."""
        v_cmd_val = _validate_finite_float(v_cmd, 'v_cmd')
        obs = np.empty((self._n_envs, 71), dtype=np.float64)
        p_double = ctypes.POINTER(ctypes.c_double)
        with self._lock:
            ptr = self._handle
            if not ptr:
                raise RuntimeError('RustNewtonV2BatchEnv handle has been freed or detached')
            fn = _require_fn(self._fns.v2_batch_obs_raw, 'fg_newton_v2_batch_obs_raw')
            rc = fn(
                ctypes.c_void_p(ptr),
                self._n_envs,
                v_cmd_val,
                obs.ctypes.data_as(p_double),
                obs.size,
            )
            if rc != 0:
                raise RuntimeError(
                    f'fg_newton_v2_batch_obs_raw failed (rc={rc}): {_last_error(self._fns.lib)}'
                )
        return obs

    def get_lidar(self, env_idx: int = 0, out_len: int = 96) -> np.ndarray:
        """Sample the forward LiDAR heightmap for ``env_idx`` (reshaped ``(12, 8)`` when ``out_len == 96``)."""
        idx = self._validate_env_idx(env_idx)
        if isinstance(out_len, bool) or int(out_len) <= 0:
            raise ValueError(f'out_len must be a positive integer, got {out_len!r}')
        length = int(out_len)
        buf = np.zeros((length,), dtype=np.float64)
        with self._lock:
            ptr = self._handle
            if not ptr:
                raise RuntimeError('RustNewtonV2BatchEnv handle has been freed or detached')
            fn = _require_fn(self._fns.v2_batch_lidar, 'fg_newton_v2_batch_lidar')
            rc = fn(
                ctypes.c_void_p(ptr),
                idx,
                buf.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                length,
            )
            if rc != 0:
                raise RuntimeError(
                    f'fg_newton_v2_batch_lidar failed (rc={rc}): {_last_error(self._fns.lib)}'
                )
        return buf.reshape(12, 8) if length == 96 else buf

    def close(self) -> None:
        """Free the native batch handle safely and idempotently."""
        with self._lock:
            ptr = self._handle
            if ptr:
                self._handle = 0
                fn = self._fns.v2_batch_free
                if fn is not None:
                    fn(ctypes.c_void_p(ptr))

    def __enter__(self) -> RustNewtonV2BatchEnv:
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
