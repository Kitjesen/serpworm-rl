"""Canonical single-source CUDA kernel loader shared by Python and Rust.

Resolves `.cu` / `.cuh` files directly from
``rust/flexgraph-rs/crates/fg-solver/kernels/`` (the exact directory embedded
into Rust via ``include_str!``) so Python NVRTC codegen and Rust native GPU
engines share one authoritative kernel tree.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import os
from pathlib import Path
from typing import Any, Sequence

__all__ = [
    'KNOWN_SHARED_KERNELS',
    'RUST_KERNEL_CONSTANTS',
    'SHARED_KERNELS_DIR',
    'clear_kernel_cache',
    'get_kernel_inventory',
    'get_kernel_path',
    'get_kernel_sha256',
    'get_shared_kernels_dir',
    'list_shared_kernels',
    'load_common_cuh',
    'load_kernel_bundle',
    'load_kernel_source',
]

_KERNELS_ENV_VAR = 'FLEXGRAPH_KERNELS_DIR'
_KERNELS_REL_PATH = Path('rust') / 'flexgraph-rs' / 'crates' / 'fg-solver' / 'kernels'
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
    'v2_coupling.cu': 'V2_COUPLING_SRC',
    'wave_ccd_toi.cu': 'WAVE_CCD_TOI_SRC',
    'wave_cosserat_mega.cu': 'WAVE_COSSERAT_MEGA_SRC',
    'wave_terramech.cu': 'WAVE_TERRAMECH_SRC',
    'wave_vbd_mega.cu': 'WAVE_VBD_MEGA_SRC',
}

KNOWN_SHARED_KERNELS: tuple[str, ...] = tuple(sorted(RUST_KERNEL_CONSTANTS))


def _default_kernels_dir() -> Path:
    return Path(__file__).resolve().parents[2] / _KERNELS_REL_PATH


SHARED_KERNELS_DIR: Path = _default_kernels_dir()


def get_shared_kernels_dir() -> Path:
    """Return the validated canonical shared kernel directory.

    Honors the optional ``FLEXGRAPH_KERNELS_DIR`` environment override;
    otherwise resolves ``rust/flexgraph-rs/crates/fg-solver/kernels/``.
    """
    override = os.environ.get(_KERNELS_ENV_VAR, '').strip()
    root = Path(override).expanduser().resolve() if override else SHARED_KERNELS_DIR
    if not root.is_dir():
        raise FileNotFoundError(
            f'Canonical shared kernel directory not found: {root} '
            f'(set {_KERNELS_ENV_VAR} to override)'
        )
    return root


def list_shared_kernels() -> tuple[str, ...]:
    """Return sorted filenames of all ``.cu`` / ``.cuh`` sources in the shared directory."""
    root = get_shared_kernels_dir()
    return tuple(
        sorted(
            p.name
            for p in root.iterdir()
            if p.is_file() and p.suffix in _ALLOWED_SUFFIXES
        )
    )


def get_kernel_path(name: str) -> Path:
    """Resolve and validate a single kernel filename inside the shared directory."""
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise ValueError(f'Kernel name must be a bare filename, got {name!r}')
    if Path(name).suffix not in _ALLOWED_SUFFIXES:
        raise ValueError(
            f'Kernel filename must end with one of {sorted(_ALLOWED_SUFFIXES)}, got {name!r}'
        )
    root = get_shared_kernels_dir()
    path = (root / name).resolve()
    if path.parent != root.resolve() or not path.is_file():
        raise FileNotFoundError(f'Shared kernel {name!r} not found in {root}')
    return path


@lru_cache(maxsize=64)
def _read_kernel_cached(path_str: str, mtime_ns: int, size_bytes: int) -> str:
    del mtime_ns, size_bytes
    return Path(path_str).read_text(encoding='utf-8')


@lru_cache(maxsize=64)
def _sha256_cached(path_str: str, mtime_ns: int, size_bytes: int) -> str:
    del mtime_ns, size_bytes
    return hashlib.sha256(Path(path_str).read_bytes()).hexdigest()


def load_kernel_source(name: str, *, use_cache: bool = True) -> str:
    """Load UTF-8 source text of a canonical ``.cu`` / ``.cuh`` kernel file.

    Cache keys include ``(path, mtime_ns, size_bytes)`` so on-disk edits
    invalidate automatically.
    """
    path = get_kernel_path(name)
    if not use_cache:
        return path.read_text(encoding='utf-8')
    st = path.stat()
    return _read_kernel_cached(str(path), st.st_mtime_ns, st.st_size)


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


def get_kernel_sha256(name: str, *, use_cache: bool = True) -> str:
    """Return raw-byte SHA-256 hex digest of a canonical kernel file."""
    path = get_kernel_path(name)
    if not use_cache:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    st = path.stat()
    return _sha256_cached(str(path), st.st_mtime_ns, st.st_size)


def get_kernel_inventory() -> dict[str, dict[str, Any]]:
    """Return metadata for every ``.cu`` / ``.cuh`` file in the shared kernel tree."""
    root = get_shared_kernels_dir()
    inventory: dict[str, dict[str, Any]] = {}
    for name in list_shared_kernels():
        path = root / name
        st = path.stat()
        inventory[name] = {
            'path': str(path),
            'bytes': int(st.st_size),
            'sha256': _sha256_cached(str(path), st.st_mtime_ns, st.st_size),
            'rust_const': RUST_KERNEL_CONSTANTS.get(name),
        }
    return inventory


def clear_kernel_cache() -> None:
    """Clear cached kernel text and SHA-256 digests."""
    _read_kernel_cached.cache_clear()
    _sha256_cached.cache_clear()
