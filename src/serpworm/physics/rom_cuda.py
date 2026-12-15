"""JIT loader for the persistent FP32 10-plate Reduced-Order Model (ROM) CUDA physics engine."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import torch

__all__ = ['is_available', 'get_extension']

_EXTENSION = None
_LOAD_ERROR: Exception | None = None


def is_available() -> bool:
    if not torch.cuda.is_available():
        return False
    if shutil.which('nvcc') is not None or bool(os.environ.get('CUDA_HOME')):
        return True
    from serpworm.physics.rom_nvrtc import is_nvrtc_available
    return is_nvrtc_available()


def get_extension():
    """Compile once per kernel source + active GPU arch hash and cache in build directory.

    Uses `nvcc` + PyTorch C++ extension when available, and automatically falls back to
    zero-`nvcc` NVRTC (`nvrtc64_*.dll` + `nvcuda.dll`) native CUBIN compilation otherwise.
    """
    global _EXTENSION, _LOAD_ERROR
    if _EXTENSION is not None:
        return _EXTENSION
    if _LOAD_ERROR is not None:
        raise RuntimeError(f'ROM CUDA physics extension unavailable: {_LOAD_ERROR}') from _LOAD_ERROR

    has_nvcc = shutil.which('nvcc') is not None or bool(os.environ.get('CUDA_HOME'))
    if not has_nvcc:
        try:
            from serpworm.physics.rom_nvrtc import get_rom_nvrtc_extension
            _EXTENSION = get_rom_nvrtc_extension()
            return _EXTENSION
        except Exception as exc:
            _LOAD_ERROR = exc
            raise RuntimeError(f'Failed to compile ROM CUDA physics via NVRTC: {exc}') from exc

    try:
        from torch.utils.cpp_extension import load
        if not os.environ.get('TORCH_CUDA_ARCH_LIST') and torch.cuda.is_available():
            maj, min_ = torch.cuda.get_device_capability()
            os.environ['TORCH_CUDA_ARCH_LIST'] = f'{maj}.{min_}'
        src = Path(__file__).resolve().parent / 'csrc' / 'rom_physics.cu'
        arch_tag = os.environ.get('TORCH_CUDA_ARCH_LIST', '')
        hasher = hashlib.sha256(src.read_bytes())
        hasher.update(arch_tag.encode('utf-8'))
        digest = hasher.hexdigest()[:10]
        name = f'serpworm_rom_{digest}'
        build_dir = Path(os.environ.get('SERPWORM_CUDA_CACHE', Path.home() / '.cache' / 'serpworm_cuda')) / name
        build_dir.mkdir(parents=True, exist_ok=True)
        _EXTENSION = load(
            name=name,
            sources=[str(src)],
            build_directory=str(build_dir),
            extra_cuda_cflags=['-O3', '--use_fast_math'],
            verbose=False,
        )
        return _EXTENSION
    except Exception as exc:
        # Secondary fallback to NVRTC even if nvcc exists but MSVC/ninja fails
        try:
            from serpworm.physics.rom_nvrtc import get_rom_nvrtc_extension
            _EXTENSION = get_rom_nvrtc_extension()
            return _EXTENSION
        except Exception:
            _LOAD_ERROR = exc
            raise RuntimeError(f'Failed to build ROM CUDA physics extension: {exc}') from exc
