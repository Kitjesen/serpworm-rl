"""Canonical single-source CUDA kernel loader shared by Python and Rust.

Resolves `.cu` / `.cuh` files from:
1. ``FLEXGRAPH_KERNELS_DIR`` environment override (when set),
2. ``rust/flexgraph-rs/crates/fg-solver/kernels/`` (editable installs / repo checkouts —
   the exact directory embedded into Rust via ``include_str!``), or
3. Packaged wheel resources under ``flexgraph/kernels`` via ``importlib.resources``.

Raw-byte file hashes (``raw_file_sha256``) are kept distinct from LF-normalized
source hashes (``normalized_source_sha256``) so checkout line-ending differences
cannot be conflated with shader source changes.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
from importlib import resources
import os
from pathlib import Path
from typing import Any, Sequence

__all__ = [
    'KNOWN_SHARED_KERNELS',
    'RUST_KERNEL_CONSTANTS',
    'SHARED_KERNELS_DIR',
    'clear_kernel_cache',
    'get_kernel_inventory',
    'get_kernel_normalized_sha256',
    'get_kernel_path',
    'get_kernel_raw_sha256',
    'get_kernel_sha256',
    'get_shared_kernels_dir',
    'list_shared_kernels',
    'load_common_cuh',
    'load_kernel_bundle',
    'load_kernel_source',
    'normalize_kernel_source',
]

_KERNELS_ENV_VAR = 'FLEXGRAPH_KERNELS_DIR'
_KERNELS_REL_PATH = Path('rust') / 'flexgraph-rs' / 'crates' / 'fg-solver' / 'kernels'
_PACKAGED_SUBDIR = 'kernels'
_ALLOWED_SUFFIXES = frozenset(('.cu', '.cuh'))

# Authoritative mapping from shared kernel filename -> Rust include_str! constant
# (fg-solver/src/kernels.rs and fg-solver/src/gpu_wave_engines.rs).
RUST_KERNEL_CONSTANTS: dict[str, str] = {
    'continuum_contact.cuh': 'CONTINUUM_CONTACT_CUH',
    'flexgraph_common.cuh': 'FLEXGRAPH_COMMON_CUH',
    'fused_physics_nvrtc.cu': 'FUSED_PHYSICS_NVRTC_SRC',
    'granular_dem_body.cu': 'GRANULAR_DEM_BODY_CU',
    'granular_mpm_body.cu': 'GRANULAR_MPM_BODY_CU',
    'grass_turf_body.cu': 'GRASS_TURF_BODY_CU',
    'newton_gpu_bridge.cu': 'NEWTON_GPU_BRIDGE_SRC',
    'newton_implicit_mpm.cu': 'NEWTON_IMPLICIT_MPM_SRC',
    'newton_kamino_gpu.cu': 'NEWTON_KAMINO_GPU_SRC',
    'newton_sparse_mpm.cu': 'NEWTON_SPARSE_MPM_SRC',
    'newton_vbd_cable.cu': 'NEWTON_VBD_CABLE_SRC',
    'v2_coupling.cu': 'V2_COUPLING_SRC',
    'wave_ccd_toi.cu': 'WAVE_CCD_TOI_SRC',
    'wave_cosserat_mega.cu': 'WAVE_COSSERAT_MEGA_SRC',
    'wave_terramech.cu': 'WAVE_TERRAMECH_SRC',
    'wave_vbd_mega.cu': 'WAVE_VBD_MEGA_SRC',
}

KNOWN_SHARED_KERNELS: tuple[str, ...] = tuple(sorted(RUST_KERNEL_CONSTANTS))


def _checkout_kernels_dir() -> Path:
    return Path(__file__).resolve().parents[2] / _KERNELS_REL_PATH


def _packaged_kernels_traversable():
    try:
        trav = resources.files('flexgraph').joinpath(_PACKAGED_SUBDIR)
        if trav.is_dir():
            return trav
    except (ModuleNotFoundError, FileNotFoundError, AttributeError):
        return None
    return None


def _default_kernels_dir() -> Path:
    checkout = _checkout_kernels_dir()
    if checkout.is_dir():
        return checkout
    packaged = _packaged_kernels_traversable()
    if packaged is not None:
        return Path(str(packaged))
    return checkout


SHARED_KERNELS_DIR: Path = _default_kernels_dir()


def _validate_kernel_name(name: str) -> str:
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise ValueError(f'Kernel name must be a bare filename, got {name!r}')
    if Path(name).suffix not in _ALLOWED_SUFFIXES:
        raise ValueError(
            f'Kernel filename must end with one of {sorted(_ALLOWED_SUFFIXES)}, got {name!r}'
        )
    return name


def _resolve_source_location() -> tuple[str, Any]:
    """Return ``(kind, root)`` where ``kind`` is ``'env'``, ``'checkout'``, or ``'package'``."""
    override = os.environ.get(_KERNELS_ENV_VAR, '').strip()
    if override:
        root = Path(override).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(
                f'Canonical shared kernel directory not found: {root} '
                f'(set {_KERNELS_ENV_VAR} to override)'
            )
        return ('env', root)
    checkout = _checkout_kernels_dir()
    if checkout.is_dir():
        return ('checkout', checkout)
    packaged = _packaged_kernels_traversable()
    if packaged is not None:
        return ('package', packaged)
    raise FileNotFoundError(
        f'Canonical shared kernel directory not found at {checkout} and packaged '
        f'flexgraph/{_PACKAGED_SUBDIR} resources are unavailable '
        f'(set {_KERNELS_ENV_VAR} to override)'
    )


def normalize_kernel_source(source: str) -> str:
    """Normalize CRLF/CR line endings to canonical LF (``\\n``)."""
    return source.replace('\r\n', '\n').replace('\r', '\n')


def get_shared_kernels_dir() -> Path:
    """Return the validated canonical shared kernel directory.

    Honors ``FLEXGRAPH_KERNELS_DIR``, then the repo-relative checkout tree
    ``rust/flexgraph-rs/crates/fg-solver/kernels/``, then packaged
    ``flexgraph/kernels`` resources.
    """
    kind, root = _resolve_source_location()
    if kind == 'package':
        path = Path(str(root))
        if not path.is_dir():
            raise FileNotFoundError(
                f'Packaged flexgraph/{_PACKAGED_SUBDIR} resource is not backed by a directory: {root}'
            )
        return path
    return root


def list_shared_kernels() -> tuple[str, ...]:
    """Return sorted filenames of all ``.cu`` / ``.cuh`` sources in the shared tree."""
    kind, root = _resolve_source_location()
    if kind == 'package':
        return tuple(
            sorted(
                entry.name
                for entry in root.iterdir()
                if entry.is_file() and Path(entry.name).suffix in _ALLOWED_SUFFIXES
            )
        )
    return tuple(
        sorted(
            p.name
            for p in root.iterdir()
            if p.is_file() and p.suffix in _ALLOWED_SUFFIXES
        )
    )


def get_kernel_path(name: str) -> Path:
    """Resolve and validate a single kernel filename inside the shared directory."""
    _validate_kernel_name(name)
    root = get_shared_kernels_dir().resolve()
    path = (root / name).resolve()
    if path.parent != root or not path.is_file():
        raise FileNotFoundError(f'Shared kernel {name!r} not found in {root}')
    return path


def _read_raw_and_location(name: str) -> tuple[str, str, bytes, tuple[int, int] | None]:
    """Return ``(kind, display_path, raw_bytes, stat_key)`` for a shared kernel."""
    _validate_kernel_name(name)
    kind, root = _resolve_source_location()
    if kind == 'package':
        trav = root.joinpath(name)
        if not trav.is_file():
            raise FileNotFoundError(f'Shared kernel {name!r} not found in packaged flexgraph/{_PACKAGED_SUBDIR}')
        raw = trav.read_bytes()
        return (kind, str(trav), raw, None)
    root_res = root.resolve()
    path = (root_res / name).resolve()
    if path.parent != root_res or not path.is_file():
        raise FileNotFoundError(f'Shared kernel {name!r} not found in {root_res}')
    st = path.stat()
    return (kind, str(path), b'', (st.st_mtime_ns, st.st_size))


@lru_cache(maxsize=64)
def _read_raw_bytes_cached(path_str: str, mtime_ns: int, size_bytes: int) -> bytes:
    del mtime_ns, size_bytes
    return Path(path_str).read_bytes()


@lru_cache(maxsize=64)
def _read_kernel_cached(path_str: str, mtime_ns: int, size_bytes: int) -> str:
    return normalize_kernel_source(_read_raw_bytes_cached(path_str, mtime_ns, size_bytes).decode('utf-8'))


@lru_cache(maxsize=64)
def _raw_sha256_cached(path_str: str, mtime_ns: int, size_bytes: int) -> str:
    return hashlib.sha256(_read_raw_bytes_cached(path_str, mtime_ns, size_bytes)).hexdigest()


@lru_cache(maxsize=64)
def _norm_sha256_cached(path_str: str, mtime_ns: int, size_bytes: int) -> str:
    text = _read_kernel_cached(path_str, mtime_ns, size_bytes)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def load_kernel_source(name: str, *, use_cache: bool = True) -> str:
    """Load LF-normalized UTF-8 source text of a canonical ``.cu`` / ``.cuh`` kernel file.

    Cache keys include ``(path, mtime_ns, size_bytes)`` so on-disk edits
    invalidate automatically.
    """
    _kind, path_str, raw, stat_key = _read_raw_and_location(name)
    if stat_key is None:
        return normalize_kernel_source(raw.decode('utf-8'))
    if not use_cache:
        return normalize_kernel_source(Path(path_str).read_bytes().decode('utf-8'))
    return _read_kernel_cached(path_str, stat_key[0], stat_key[1])


def load_common_cuh(*, use_cache: bool = True) -> str:
    """Load the canonical ``flexgraph_common.cuh`` device math & contact library."""
    return load_kernel_source('flexgraph_common.cuh', use_cache=use_cache)


def load_kernel_bundle(
    names: Sequence[str],
    *,
    separator: str = '\n\n',
    use_cache: bool = True,
) -> str:
    """Concatenate multiple canonical shared kernels in the specified order."""
    return separator.join(load_kernel_source(n, use_cache=use_cache) for n in names)


def get_kernel_raw_sha256(name: str, *, use_cache: bool = True) -> str:
    """Return raw-byte SHA-256 hex digest of a canonical kernel file (line-ending sensitive)."""
    _kind, path_str, raw, stat_key = _read_raw_and_location(name)
    if stat_key is None:
        return hashlib.sha256(raw).hexdigest()
    if not use_cache:
        return hashlib.sha256(Path(path_str).read_bytes()).hexdigest()
    return _raw_sha256_cached(path_str, stat_key[0], stat_key[1])


def get_kernel_normalized_sha256(name: str, *, use_cache: bool = True) -> str:
    """Return SHA-256 hex digest of LF-normalized UTF-8 kernel source text."""
    _kind, path_str, raw, stat_key = _read_raw_and_location(name)
    if stat_key is None:
        return hashlib.sha256(normalize_kernel_source(raw.decode('utf-8')).encode('utf-8')).hexdigest()
    if not use_cache:
        norm = normalize_kernel_source(Path(path_str).read_bytes().decode('utf-8'))
        return hashlib.sha256(norm.encode('utf-8')).hexdigest()
    return _norm_sha256_cached(path_str, stat_key[0], stat_key[1])


def get_kernel_sha256(name: str, *, use_cache: bool = True) -> str:
    """Return raw-byte SHA-256 hex digest of a canonical kernel file (alias of ``get_kernel_raw_sha256``)."""
    return get_kernel_raw_sha256(name, use_cache=use_cache)


def get_kernel_inventory() -> dict[str, dict[str, Any]]:
    """Return metadata for every ``.cu`` / ``.cuh`` file in the shared kernel tree."""
    kind, root = _resolve_source_location()
    inventory: dict[str, dict[str, Any]] = {}
    for name in list_shared_kernels():
        if kind == 'package':
            trav = root.joinpath(name)
            raw = trav.read_bytes()
            raw_sha = hashlib.sha256(raw).hexdigest()
            norm_sha = hashlib.sha256(
                normalize_kernel_source(raw.decode('utf-8')).encode('utf-8')
            ).hexdigest()
            path_str = str(trav)
            n_bytes = len(raw)
        else:
            path = root / name
            st = path.stat()
            path_str = str(path)
            n_bytes = int(st.st_size)
            raw_sha = _raw_sha256_cached(path_str, st.st_mtime_ns, st.st_size)
            norm_sha = _norm_sha256_cached(path_str, st.st_mtime_ns, st.st_size)
        inventory[name] = {
            'path': path_str,
            'bytes': n_bytes,
            'sha256': raw_sha,
            'raw_file_sha256': raw_sha,
            'normalized_source_sha256': norm_sha,
            'rust_const': RUST_KERNEL_CONSTANTS.get(name),
            'source_kind': kind,
        }
    return inventory


def clear_kernel_cache() -> None:
    """Clear cached kernel bytes, normalized text, and SHA-256 digests."""
    _read_raw_bytes_cached.cache_clear()
    _read_kernel_cached.cache_clear()
    _raw_sha256_cached.cache_clear()
    _norm_sha256_cached.cache_clear()
