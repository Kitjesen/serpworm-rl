"""Low-level ctypes declarations & native shared-library loader for `fg-ffi`."""
from __future__ import annotations

import ctypes
from ctypes import (
    POINTER,
    Structure,
    c_char_p,
    c_double,
    c_int,
    c_int32,
    c_size_t,
    c_uint8,
    c_uint32,
    c_uint64,
    c_void_p,
)
import os
from pathlib import Path
import sys
from typing import Optional
import warnings

EXPECTED_ABI_VERSION = 2

SCHUR_ROUTE_NAMES = {
    0: "block_diagonal_pairs",
    1: "tree_chain",
    2: "sparse_general",
}


class FgWorldInfo(Structure):
    _fields_ = [
        ("num_bodies", c_size_t),
        ("num_free_bodies", c_size_t),
        ("num_beam_nodes", c_size_t),
        ("total_nodes", c_size_t),
        ("num_beams", c_size_t),
        ("num_tendons", c_size_t),
        ("num_tendon_actuators", c_size_t),
        ("num_joint_actuators", c_size_t),
        ("num_total_actuators", c_size_t),
        ("num_contact_sites", c_size_t),
        ("schur_route", c_int32),
        ("cyclomatic_number", c_size_t),
        ("step_count", c_uint64),
        ("sim_time", c_double),
        ("failed", c_uint8),
    ]


class FgStepDiag(Structure):
    _fields_ = [
        ("step_index", c_uint64),
        ("sim_time", c_double),
        ("newton_iters", c_size_t),
        ("residual_inf", c_double),
        ("residual_l2", c_double),
        ("line_search_alpha", c_double),
        ("ccd_toi", c_double),
        ("active_site_contacts", c_size_t),
        ("active_beam_contacts", c_size_t),
        ("active_self_contacts", c_size_t),
        ("lcp_iters", c_size_t),
        ("lcp_residual", c_double),
        ("max_quat_norm_err", c_double),
        ("failed", c_uint8),
    ]


class FgEnergyMomentum(Structure):
    _fields_ = [
        ("kinetic_energy", c_double),
        ("elastic_energy", c_double),
        ("actuation_potential_energy", c_double),
        ("gravity_potential_energy", c_double),
        ("total_energy", c_double),
        ("linear_momentum", c_double * 3),
        ("angular_momentum", c_double * 3),
    ]


class FgRomStepDiag(Structure):
    _fields_ = [
        ("step_index", c_uint64),
        ("sim_time", c_double),
        ("rebuilt_tangent", c_uint8),
        ("active_wheel_contacts", c_size_t),
        ("active_bow_contacts", c_size_t),
        ("max_quat_norm_err", c_double),
        ("failed", c_uint8),
    ]


class FgRomTelemetryDims(Structure):
    _fields_ = [
        ("n_plates", c_size_t),
        ("n_segments", c_size_t),
        ("n_tendon_servos", c_size_t),
        ("n_tendons", c_size_t),
        ("n_sites", c_size_t),
        ("n_joint_actuators", c_size_t),
        ("n_total_actuators", c_size_t),
    ]


def as_c_size_t(value: int, name: str = "size") -> int:
    """Validate and convert an integer argument into a non-negative `c_size_t` value."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must not be a bool")
    try:
        ival = int(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be an integer, got {value!r}") from exc
    if isinstance(value, float):
        raise TypeError(f"{name} must be an integer, got float {value!r}")
    if ival < 0:
        raise ValueError(f"{name} must be >= 0 (got {ival})")
    return ival


def platform_lib_names() -> tuple[str, ...]:
    if sys.platform.startswith("win"):
        return ("fg_ffi.dll", "libfg_ffi.dll")
    if sys.platform == "darwin":
        return ("libfg_ffi.dylib", "fg_ffi.dylib")
    return ("libfg_ffi.so", "fg_ffi.so")


def discover_native_candidates(
    extra_paths: list[str | Path] | None = None,
) -> list[Path]:
    """Return ordered candidate paths where compiled `fg_ffi` shared libraries may live."""
    candidates: list[Path] = []
    if extra_paths:
        for p in extra_paths:
            candidates.append(Path(p))

    for env_key in ("FLEXGRAPH_FFI_LIB", "FLEXGRAPH_RS_LIB"):
        env_override = os.environ.get(env_key, "").strip()
        if env_override:
            candidates.append(Path(env_override))

    repo_root = Path(__file__).resolve().parents[2]
    rust_target = repo_root / "rust" / "flexgraph-rs" / "target"
    search_dirs = (
        rust_target / "release",
        rust_target / "release" / "deps",
        rust_target / "debug",
        rust_target / "debug" / "deps",
        Path(__file__).resolve().parent,
        repo_root / "build",
    )
    lib_names = platform_lib_names()
    for d in search_dirs:
        for name in lib_names:
            candidates.append(d / name)

    seen: set[Path] = set()
    ordered: list[Path] = []
    for c in candidates:
        rc = c.resolve() if c.exists() else c
        if rc not in seen:
            seen.add(rc)
            ordered.append(c)
    return ordered


def find_native_library(lib_path: str | Path | None = None) -> Path:
    """Locate compiled `fg_ffi` shared library (honors `FLEXGRAPH_FFI_LIB`, `FLEXGRAPH_RS_LIB`, `target/{release,debug}[/deps]`)."""
    if lib_path is not None:
        p = Path(lib_path)
        if not p.is_file():
            raise FileNotFoundError(f"fg-ffi library not found at {p}")
        return p

    for cand in discover_native_candidates():
        if cand.is_file():
            return cand

    repo_root = Path(__file__).resolve().parents[2]
    rust_target = repo_root / "rust" / "flexgraph-rs" / "target"
    raise FileNotFoundError(
        f"Could not find compiled `{platform_lib_names()[0]}` under {rust_target}. "
        f"Run `cargo build --release -p fg-ffi` in `rust/flexgraph-rs/`."
    )


def check_native_library_staleness(lib_file: Path) -> str | None:
    """Return diagnostic message if any Rust source under `rust/flexgraph-rs/crates` is newer than `lib_file`."""
    try:
        lib_mtime = lib_file.stat().st_mtime
    except OSError:
        return None
    repo_root = Path(__file__).resolve().parents[2]
    crates_dir = repo_root / "rust" / "flexgraph-rs" / "crates"
    if not crates_dir.is_dir():
        return None
    newest_src: tuple[float, Path] | None = None
    for pat in ("*.rs", "Cargo.toml"):
        for src in crates_dir.rglob(pat):
            try:
                mt = src.stat().st_mtime
            except OSError:
                continue
            if mt > lib_mtime + 1.0 and (newest_src is None or mt > newest_src[0]):
                newest_src = (mt, src)
    if newest_src is not None:
        return (
            f"Native library {lib_file.name} appears older than Rust source {newest_src[1].name}; "
            f"run `cargo build --release -p fg-ffi` in `rust/flexgraph-rs/` to rebuild."
        )
    return None


_LIB_CACHE: dict[Path, ctypes.CDLL] = {}
_WARNED_STALE: set[Path] = set()


def _bind(lib: ctypes.CDLL, sym: str, argtypes: list, restype) -> bool:
    if not hasattr(lib, sym):
        return False
    fn = getattr(lib, sym)
    fn.argtypes = argtypes
    fn.restype = restype
    return True


def configure_cdll_bindings(lib: ctypes.CDLL) -> set[str]:
    """Attach exact ctypes `argtypes`/`restype` per exported symbol and return exported symbol set."""
    exported: set[str] = set()

    def bind(sym: str, argtypes: list, restype) -> None:
        if _bind(lib, sym, argtypes, restype):
            exported.add(sym)

    # ABI metadata, errors & string utilities
    bind("fg_ffi_abi_version", [], c_uint32)
    bind("fg_last_error", [], c_char_p)
    bind("fg_string_free", [c_void_p], None)

    # Single-world lifecycle & v2 exports
    for sym in (
        "fg_world_create_from_json",
        "fg_world_create_from_yaml",
        "fg_world_create_from_urdf_flex",
        "fg_world_create_archetype",
        "fg_world_create_from_ros_urdf",
        "fg_world_create_from_mjcf",
    ):
        bind(sym, [c_char_p, c_char_p], c_void_p)

    bind(
        "fg_world_create_with_corrugated_pipe_mesh",
        [c_char_p, c_char_p, c_double, c_double, c_double, c_double, c_double, c_double, c_double],
        c_void_p,
    )
    bind("fg_world_reset", [c_void_p], c_int)
    for sym in (
        "fg_world_set_targets",
        "fg_world_set_tendon_targets",
        "fg_world_set_joint_targets",
        "fg_world_set_targets_by_actuator_id",
    ):
        bind(sym, [c_void_p, POINTER(c_double), c_size_t], c_int)

    bind("fg_world_step", [c_void_p, c_size_t, c_double, POINTER(FgStepDiag)], c_int)
    bind(
        "fg_world_get_state",
        [c_void_p, POINTER(c_double), c_size_t, POINTER(c_double), c_size_t],
        c_int,
    )
    bind("fg_world_get_act_state_into", [c_void_p, POINTER(c_double), c_size_t], c_int)
    bind("fg_world_get_contact_summary_into", [c_void_p, POINTER(c_double), c_size_t], c_int)

    for sym in (
        "fg_world_poses_ptr",
        "fg_world_vels_ptr",
        "fg_world_tensions_ptr",
        "fg_world_contact_normals_ptr",
    ):
        bind(sym, [c_void_p], POINTER(c_double))

    bind("fg_world_get_info", [c_void_p, POINTER(FgWorldInfo)], c_int)
    bind("fg_world_get_energy_momentum", [c_void_p, POINTER(FgEnergyMomentum)], c_int)
    bind("fg_world_export_graph_json", [c_void_p], c_void_p)
    bind("fg_world_set_env_params", [c_void_p, c_double, c_double, c_double, c_double, c_uint8], c_int)
    bind("fg_world_free", [c_void_p], None)
    bind(
        "fg_world_adjoint_grad",
        [
            c_void_p,
            POINTER(c_double),
            c_size_t,
            c_size_t,
            c_double,
            POINTER(c_double),
            c_size_t,
            c_double,
            c_double,
            c_double,
            c_char_p,
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            c_size_t,
        ],
        c_int,
    )
    bind("fg_world_get_diff_param", [c_void_p, c_char_p, POINTER(c_double)], c_int)
    bind("fg_world_set_diff_param", [c_void_p, c_char_p, c_double, c_uint8], c_int)

    # Vectorized Rayon batch RL API
    bind("fg_batch_create_from_json", [c_char_p, c_size_t, c_double, c_size_t], c_void_p)
    bind(
        "fg_batch_create_from_json_with_config",
        [c_char_p, c_char_p, c_size_t, c_double, c_size_t],
        c_void_p,
    )
    bind(
        "fg_batch_create_archetype",
        [c_char_p, c_char_p, c_size_t, c_double, c_size_t],
        c_void_p,
    )
    bind("fg_batch_dims", [c_void_p, POINTER(c_size_t), POINTER(c_size_t), POINTER(c_size_t)], c_int)
    bind("fg_batch_size", [c_void_p], c_size_t)
    bind("fg_batch_total_nodes", [c_void_p], c_size_t)
    bind("fg_batch_reset_mask", [c_void_p, POINTER(c_uint8)], c_int)
    bind(
        "fg_batch_step_into",
        [
            c_void_p,
            c_size_t,
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_uint8),
        ],
        c_int,
    )
    bind("fg_batch_get_all_nodes_into", [c_void_p, POINTER(c_double), POINTER(c_double)], c_int)
    bind("fg_batch_get_site_normals_into", [c_void_p, POINTER(c_double), c_size_t], c_int)
    bind("fg_batch_set_env_params", [c_void_p, POINTER(c_uint8), POINTER(c_double), POINTER(c_double), POINTER(c_double), POINTER(c_double)], c_int)
    bind("fg_batch_destroy", [c_void_p], None)

    # Pure-Rust 6-DOF ROM + GenericROM + Rayon batch exports
    bind("fg_rom_world_create_archetype", [c_char_p, c_char_p, c_char_p, c_size_t], c_void_p)
    bind("fg_rom_world_create_from_json", [c_char_p, c_char_p, c_char_p, c_size_t], c_void_p)
    bind("fg_rom_world_export_rom_json", [c_void_p], c_void_p)
    bind("fg_rom_world_telemetry_dims", [c_void_p, POINTER(FgRomTelemetryDims)], c_int)
    bind("fg_rom_world_dims", [c_void_p, POINTER(c_size_t), POINTER(c_size_t), POINTER(c_size_t)], c_int)
    bind("fg_rom_world_reset", [c_void_p], c_int)
    bind("fg_rom_world_set_targets", [c_void_p, POINTER(c_double), c_size_t], c_int)
    bind("fg_rom_world_step", [c_void_p, c_size_t, c_double, POINTER(FgRomStepDiag)], c_int)
    bind("fg_rom_world_poses_ptr", [c_void_p], POINTER(c_double))
    bind("fg_rom_world_vels_ptr", [c_void_p], POINTER(c_double))
    bind("fg_rom_world_contact_normals_ptr", [c_void_p], POINTER(c_double))
    bind("fg_rom_world_free", [c_void_p], None)

    bind("fg_rom_batch_create_from_world", [c_void_p, c_size_t, c_size_t], c_void_p)
    bind("fg_rom_batch_telemetry_dims", [c_void_p, POINTER(FgRomTelemetryDims)], c_int)
    bind("fg_rom_batch_reset_mask", [c_void_p, POINTER(c_uint8)], c_int)
    bind(
        "fg_rom_batch_step_into",
        [
            c_void_p,
            c_size_t,
            c_double,
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_uint8),
        ],
        c_int,
    )
    bind("fg_rom_batch_free", [c_void_p], None)
    bind(
        "fg_rom_batch_set_state",
        [
            c_void_p,
            POINTER(c_uint8),
            c_uint8,
            POINTER(c_double),
            c_size_t,
            POINTER(c_double),
            c_size_t,
            POINTER(c_double),
            c_size_t,
            POINTER(c_double),
            c_size_t,
            POINTER(c_double),
            c_size_t,
        ],
        c_int,
    )
    bind(
        "fg_rom_batch_set_env_params",
        [
            c_void_p,
            POINTER(c_uint8),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            c_uint8,
        ],
        c_int,
    )
    bind(
        "fg_rom_batch_get_telemetry_into",
        [
            c_void_p,
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
        ],
        c_int,
    )
    bind(
        "fg_rom_batch_get_telemetry_checked_into",
        [
            c_void_p,
            POINTER(c_double),
            c_size_t,
            POINTER(c_double),
            c_size_t,
            POINTER(c_double),
            c_size_t,
            POINTER(c_double),
            c_size_t,
            POINTER(c_double),
            c_size_t,
            POINTER(c_double),
            c_size_t,
            POINTER(c_double),
            c_size_t,
            POINTER(c_double),
            c_size_t,
        ],
        c_int,
    )
    bind(
        "fg_rom_batch_get_extra_telemetry_into",
        [
            c_void_p,
            POINTER(c_double),
            c_size_t,
            POINTER(c_double),
            c_size_t,
            POINTER(c_double),
            c_size_t,
            POINTER(c_double),
            c_size_t,
            POINTER(c_double),
            c_size_t,
            POINTER(c_double),
            c_size_t,
            POINTER(c_double),
            c_size_t,
            POINTER(c_double),
            c_size_t,
        ],
        c_int,
    )

    bind("fg_rom_world_get_param", [c_void_p, c_char_p, POINTER(c_double)], c_int)
    bind("fg_rom_world_set_param", [c_void_p, c_char_p, c_double], c_int)
    bind(
        "fg_rom_world_adjoint_grad",
        [
            c_void_p,
            POINTER(c_double),
            c_size_t,
            c_size_t,
            c_double,
            POINTER(c_double),
            c_size_t,
            c_double,
            c_double,
            c_double,
            c_char_p,
            POINTER(c_double),
            POINTER(c_double),
            POINTER(c_double),
            c_size_t,
        ],
        c_int,
    )
    bind(
        "fg_rom_world_online_sysid",
        [
            c_void_p,
            POINTER(c_double),
            c_size_t,
            c_size_t,
            c_double,
            POINTER(c_double),
            c_size_t,
            c_double,
            c_double,
            c_char_p,
            c_size_t,
            c_double,
        ],
        c_void_p,
    )
    return exported


def abi_version(lib: ctypes.CDLL) -> int:
    if hasattr(lib, "fg_ffi_abi_version"):
        try:
            return int(lib.fg_ffi_abi_version())
        except Exception:
            return 1
    return 1


def require_symbol(lib: ctypes.CDLL, sym: str):
    if not hasattr(lib, sym):
        raise RuntimeError(
            f"Loaded fg_ffi shared library is missing `{sym}`. "
            f"Run `cargo build --release -p fg-ffi` in `rust/flexgraph-rs/`."
        )
    return getattr(lib, sym)


def load_native_lib(
    lib_path: str | Path | None = None,
    *,
    warn_if_stale: bool = True,
) -> ctypes.CDLL:
    """Load and bind all C-ABI symbols of `fg-ffi`."""
    resolved = find_native_library(lib_path).resolve()
    cached = _LIB_CACHE.get(resolved)
    if cached is not None:
        return cached

    if warn_if_stale and resolved not in _WARNED_STALE:
        stale_msg = check_native_library_staleness(resolved)
        if stale_msg:
            _WARNED_STALE.add(resolved)
            warnings.warn(stale_msg, RuntimeWarning, stacklevel=2)

    lib = ctypes.CDLL(str(resolved))
    configure_cdll_bindings(lib)
    _LIB_CACHE[resolved] = lib
    return lib


def last_error_message(lib: ctypes.CDLL) -> str:
    raw = lib.fg_last_error()
    return raw.decode("utf-8", errors="replace") if raw else ""


def encode_opt_config(config: dict | str | None) -> Optional[bytes]:
    if config is None:
        return None
    if isinstance(config, str):
        return config.encode("utf-8")
    import json

    return json.dumps(config).encode("utf-8")
