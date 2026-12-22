"""Zero-`nvcc` NVRTC + CUDA Driver API (`nvcuda`) JIT runtime for native GPU CUDA C++ kernels.

Compiles pure CUDA C++ device kernels directly to native GPU CUBIN (e.g. Blackwell `sm_120`,
Ada `sm_89`, Ampere `sm_86`/`sm_80`) using the `nvrtc` library already bundled inside PyTorch,
caches compiled binaries on disk by SHA-256 + GPU arch, and launches them directly on PyTorch's
active CUDA stream via `cuLaunchKernel` — zero `nvcc`, zero MSVC, zero copies.
"""
from __future__ import annotations

import ctypes
import glob
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import torch

__all__ = [
    'is_nvrtc_available',
    'NvrtcModule',
    'get_rom_nvrtc_extension',
]

_NVRTC_DLL: ctypes.CDLL | None = None
_CUDA_DLL: ctypes.CDLL | None = None
_PROBE_DONE = False
_PROBE_OK = False
_MODULE_CACHE: dict[tuple[str, int, int], 'NvrtcModule'] = {}
_ROM_NVRTC_EXT: dict[tuple[int, int], '_NvrtcRomExtension'] = {}


def _resolve_device_index(device: int | torch.device | None = None) -> int:
    if device is None:
        return int(torch.cuda.current_device())
    if isinstance(device, torch.device):
        if device.type != 'cuda':
            raise ValueError(f'Expected CUDA device, got {device}')
        return int(torch.cuda.current_device()) if device.index is None else int(device.index)
    return int(device)


def _current_ctx_id(cuda_dll: ctypes.CDLL) -> int:
    if hasattr(cuda_dll, 'cuCtxGetCurrent'):
        ctx = ctypes.c_void_p()
        rc = cuda_dll.cuCtxGetCurrent(ctypes.byref(ctx))
        if rc == 0 and ctx.value is not None:
            return int(ctx.value)
    return 0


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` atomically via temp file + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(fd, 'wb') as fh:
            fh.write(data)
            fh.flush()
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def _load_nvrtc_and_driver() -> tuple[ctypes.CDLL, ctypes.CDLL]:
    global _NVRTC_DLL, _CUDA_DLL, _PROBE_DONE, _PROBE_OK
    if _NVRTC_DLL is not None and _CUDA_DLL is not None:
        return _NVRTC_DLL, _CUDA_DLL

    tlib = Path(torch.__file__).resolve().parent / 'lib'
    if sys.platform.startswith('win'):
        cuda_dll = ctypes.WinDLL('nvcuda.dll')
        cands = sorted(glob.glob(str(tlib / 'nvrtc64_*.dll')))
        # Prefer primary nvrtc64_120_0.dll over .alt.dll
        cands.sort(key=lambda p: ('.alt.' in os.path.basename(p).lower(), os.path.basename(p)))
        cands += ['nvrtc64_120_0.dll', 'nvrtc64_128_0.dll', 'nvrtc64_112_0.dll']
        loader = ctypes.WinDLL
    else:
        cuda_dll = ctypes.CDLL('libcuda.so.1')
        cands = (
            sorted(glob.glob(str(tlib / 'libnvrtc.so*')))
            + sorted(glob.glob('/usr/local/cuda*/lib64/libnvrtc.so*'))
            + sorted(glob.glob('/root/miniconda3/lib/libnvrtc.so*'))
            + sorted(glob.glob('/usr/lib/x86_64-linux-gnu/libnvrtc.so*'))
        )
        cands.sort(key=lambda p: ('.alt.' in os.path.basename(p).lower(), os.path.basename(p)))
        cands += ['libnvrtc.so', 'libnvrtc.so.12']
        loader = ctypes.CDLL

    nvrtc_dll = None
    last_err: Exception | None = None
    for cand in cands:
        try:
            dll = loader(cand)
            maj, min_ = ctypes.c_int(), ctypes.c_int()
            if dll.nvrtcVersion(ctypes.byref(maj), ctypes.byref(min_)) == 0:
                nvrtc_dll = dll
                break
        except Exception as exc:
            last_err = exc
    if nvrtc_dll is None:
        _PROBE_DONE = True
        _PROBE_OK = False
        raise RuntimeError(f'Could not load NVRTC shared library: {last_err}')

    # Configure exact argtypes/restypes for 64-bit pointer safety on Windows/Linux
    nvrtc_dll.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    nvrtc_dll.nvrtcCreateProgram.restype = ctypes.c_int
    nvrtc_dll.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    nvrtc_dll.nvrtcCompileProgram.restype = ctypes.c_int
    nvrtc_dll.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc_dll.nvrtcGetProgramLogSize.restype = ctypes.c_int
    nvrtc_dll.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc_dll.nvrtcGetProgramLog.restype = ctypes.c_int
    nvrtc_dll.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc_dll.nvrtcGetPTXSize.restype = ctypes.c_int
    nvrtc_dll.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc_dll.nvrtcGetPTX.restype = ctypes.c_int
    if hasattr(nvrtc_dll, 'nvrtcGetCUBINSize'):
        nvrtc_dll.nvrtcGetCUBINSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        nvrtc_dll.nvrtcGetCUBINSize.restype = ctypes.c_int
        nvrtc_dll.nvrtcGetCUBIN.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        nvrtc_dll.nvrtcGetCUBIN.restype = ctypes.c_int
    nvrtc_dll.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    nvrtc_dll.nvrtcDestroyProgram.restype = ctypes.c_int

    cuda_dll.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    cuda_dll.cuModuleLoadData.restype = ctypes.c_int
    cuda_dll.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    cuda_dll.cuModuleGetFunction.restype = ctypes.c_int
    cuda_dll.cuModuleGetGlobal_v2.argtypes = [
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p, ctypes.c_char_p,
    ]
    cuda_dll.cuModuleGetGlobal_v2.restype = ctypes.c_int
    cuda_dll.cuMemcpyHtoDAsync_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    cuda_dll.cuMemcpyHtoDAsync_v2.restype = ctypes.c_int
    cuda_dll.cuMemcpyDtoDAsync_v2.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p]
    cuda_dll.cuMemcpyDtoDAsync_v2.restype = ctypes.c_int
    cuda_dll.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    cuda_dll.cuFuncSetAttribute.restype = ctypes.c_int
    cuda_dll.cuLaunchKernel.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
    ]
    cuda_dll.cuLaunchKernel.restype = ctypes.c_int
    if hasattr(cuda_dll, 'cuCtxGetCurrent'):
        cuda_dll.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        cuda_dll.cuCtxGetCurrent.restype = ctypes.c_int
    if hasattr(cuda_dll, 'cuCtxGetDevice'):
        cuda_dll.cuCtxGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
        cuda_dll.cuCtxGetDevice.restype = ctypes.c_int

    _NVRTC_DLL = nvrtc_dll
    _CUDA_DLL = cuda_dll
    _PROBE_DONE = True
    _PROBE_OK = True
    return nvrtc_dll, cuda_dll


def is_nvrtc_available() -> bool:
    global _PROBE_DONE, _PROBE_OK
    if not torch.cuda.is_available():
        return False
    if _PROBE_DONE:
        return _PROBE_OK
    try:
        _load_nvrtc_and_driver()
        return True
    except Exception:
        _PROBE_DONE = True
        _PROBE_OK = False
        return False


def _ptr_val(t: torch.Tensor | None) -> ctypes.c_void_p:
    if t is None:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(int(t.data_ptr()))


def _pack_args(items: list) -> tuple[ctypes.Array, list]:
    """Pack ctypes scalars/pointers into a `void*[]` array for `cuLaunchKernel`."""
    arr = (ctypes.c_void_p * len(items))()
    for i, obj in enumerate(items):
        arr[i] = ctypes.addressof(obj)
    return arr, items


class NvrtcModule:
    """Compiled & disk-cached NVRTC CUDA module bound to PyTorch's active CUDA context."""

    @classmethod
    def get_cached(
        cls,
        source: str,
        name: str,
        *,
        extra_opts: tuple[str, ...] = ('--use_fast_math',),
        use_cache: bool = True,
        device: int | torch.device | None = None,
    ) -> 'NvrtcModule':
        """Return cached module keyed by source/options hash, CUDA device index, and context id."""
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA GPU is not available')
        torch.cuda.init()
        dev_idx = _resolve_device_index(device)
        with torch.cuda.device(dev_idx):
            _ = torch.empty(1, device=f'cuda:{dev_idx}')
            _, cuda_dll = _load_nvrtc_and_driver()
            ctx_id = _current_ctx_id(cuda_dll)
            maj, min_ = torch.cuda.get_device_capability(dev_idx)
            h = hashlib.sha256(source.encode('utf-8'))
            h.update(f'|sm_{maj}{min_}|{" ".join(extra_opts)}'.encode('utf-8'))
            mod_key = f'{name}_sm_{maj}{min_}_{h.hexdigest()[:14]}'
            cache_key = (mod_key, dev_idx, ctx_id)
            cached = _MODULE_CACHE.get(cache_key)
            if cached is not None:
                return cached
            mod = cls(source, name, extra_opts=extra_opts, use_cache=use_cache, device=dev_idx)
            _MODULE_CACHE[cache_key] = mod
            return mod

    def __init__(
        self,
        source: str,
        name: str,
        *,
        extra_opts: tuple[str, ...] = ('--use_fast_math',),
        use_cache: bool = True,
        device: int | torch.device | None = None,
    ):
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA GPU is not available')
        # Ensure PyTorch has created and bound the primary CUDA context on the requested device
        torch.cuda.init()
        dev_idx = _resolve_device_index(device)
        with torch.cuda.device(dev_idx):
            _ = torch.empty(1, device=f'cuda:{dev_idx}')
            self.device_index = dev_idx
            self._nvrtc, self._cuda = _load_nvrtc_and_driver()
            self.ctx_id = _current_ctx_id(self._cuda)

            maj, min_ = torch.cuda.get_device_capability(dev_idx)
            arch_sm = f'sm_{maj}{min_}'
            arch_ptx = f'compute_{maj}{min_}'

            h = hashlib.sha256(source.encode('utf-8'))
            h.update(f'|{arch_sm}|{" ".join(extra_opts)}'.encode('utf-8'))
            digest = h.hexdigest()[:14]
            cache_dir = Path(os.environ.get('SERPWORM_CUDA_CACHE', Path.home() / '.cache' / 'serpworm_cuda'))
            cache_path = cache_dir / f'{name}_{arch_sm}_{digest}.cubin'

            binary: bytes | None = None
            loaded_from_cache = False
            if use_cache and cache_path.is_file():
                try:
                    raw = cache_path.read_bytes()
                    if raw:
                        binary = raw
                        loaded_from_cache = True
                except OSError:
                    binary = None

            if binary is None:
                binary = self._compile(source, name, arch_sm, arch_ptx, extra_opts)
                if use_cache:
                    try:
                        _atomic_write_bytes(cache_path, binary)
                    except OSError:
                        pass

            self._binary_buf = ctypes.create_string_buffer(binary)
            self._mod = ctypes.c_void_p()
            rc = self._cuda.cuModuleLoadData(ctypes.byref(self._mod), self._binary_buf)
            if rc != 0:
                if loaded_from_cache:
                    try:
                        cache_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    # Regenerate fresh cubin cleanly before falling back to PTX
                    try:
                        binary = self._compile(source, name, arch_sm, arch_ptx, extra_opts)
                        self._binary_buf = ctypes.create_string_buffer(binary)
                        rc = self._cuda.cuModuleLoadData(ctypes.byref(self._mod), self._binary_buf)
                        if rc == 0 and use_cache:
                            try:
                                _atomic_write_bytes(cache_path, binary)
                            except OSError:
                                pass
                    except Exception:
                        rc = -1
                if rc != 0:
                    # Retry compiling to PTX if cubin still failed/incompatible
                    binary = self._compile(source, name, arch_ptx, arch_ptx, extra_opts)
                    self._binary_buf = ctypes.create_string_buffer(binary)
                    rc = self._cuda.cuModuleLoadData(ctypes.byref(self._mod), self._binary_buf)
                    if rc == 0 and use_cache:
                        try:
                            _atomic_write_bytes(cache_path, binary)
                        except OSError:
                            pass
                    if rc != 0:
                        raise RuntimeError(f'cuModuleLoadData failed for {name} (CUDA error {rc})')
            self._funcs: dict[str, ctypes.c_void_p] = {}
            self._globals: dict[str, tuple[int, int]] = {}

    def _compile(
        self,
        source: str,
        name: str,
        arch_primary: str,
        arch_fallback: str,
        extra_opts: tuple[str, ...],
    ) -> bytes:
        src_bytes = source.encode('utf-8')
        name_bytes = f'{name}.cu'.encode('utf-8')
        last_log = ''
        for arch in (arch_primary, arch_fallback):
            prog = ctypes.c_void_p()
            rc = self._nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src_bytes, name_bytes, 0, None, None)
            if rc != 0:
                raise RuntimeError(f'nvrtcCreateProgram failed ({rc})')
            try:
                opt_strs = [f'--gpu-architecture={arch}', *extra_opts]
                opts = (ctypes.c_char_p * len(opt_strs))(*[s.encode('utf-8') for s in opt_strs])
                rc = self._nvrtc.nvrtcCompileProgram(prog, len(opt_strs), opts)
                log_sz = ctypes.c_size_t()
                self._nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
                if log_sz.value > 1:
                    lbuf = ctypes.create_string_buffer(log_sz.value)
                    self._nvrtc.nvrtcGetProgramLog(prog, lbuf)
                    last_log = lbuf.value.decode('utf-8', errors='replace')
                if rc != 0:
                    continue
                sz = ctypes.c_size_t()
                if arch.startswith('sm_') and hasattr(self._nvrtc, 'nvrtcGetCUBINSize'):
                    if self._nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(sz)) == 0 and sz.value > 0:
                        buf = ctypes.create_string_buffer(sz.value)
                        assert self._nvrtc.nvrtcGetCUBIN(prog, buf) == 0
                        return buf.raw
                assert self._nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(sz)) == 0
                buf = ctypes.create_string_buffer(sz.value)
                assert self._nvrtc.nvrtcGetPTX(prog, buf) == 0
                return buf.raw
            finally:
                self._nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        raise RuntimeError(f'NVRTC failed compiling {name}:\n{last_log}')

    def func(self, fn_name: str) -> ctypes.c_void_p:
        fn = self._funcs.get(fn_name)
        if fn is None:
            fn = ctypes.c_void_p()
            rc = self._cuda.cuModuleGetFunction(ctypes.byref(fn), self._mod, fn_name.encode('utf-8'))
            if rc != 0:
                raise RuntimeError(f'cuModuleGetFunction({fn_name!r}) failed (CUDA error {rc})')
            self._funcs[fn_name] = fn
        return fn

    def set_max_dynamic_smem(self, fn_name: str, smem_bytes: int) -> None:
        # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
        fn = self.func(fn_name)
        rc = self._cuda.cuFuncSetAttribute(fn, 8, int(smem_bytes))
        if rc != 0:
            raise RuntimeError(f'cuFuncSetAttribute(MAX_DYNAMIC_SMEM={smem_bytes}) failed ({rc})')

    def copy_to_symbol_from_device(self, symbol: str, src_tensor: torch.Tensor) -> None:
        if src_tensor.is_cuda and src_tensor.device.index != self.device_index:
            raise RuntimeError(
                f'Symbol {symbol!r} belongs to cuda:{self.device_index}, got tensor on {src_tensor.device}'
            )
        with torch.cuda.device(self.device_index):
            cur_ctx = _current_ctx_id(self._cuda)
            if self.ctx_id != 0 and cur_ctx != 0 and cur_ctx != self.ctx_id:
                raise RuntimeError(
                    f'CUDA context mismatch for cuda:{self.device_index}: module ctx={self.ctx_id:#x}, current={cur_ctx:#x}'
                )
            info = self._globals.get(symbol)
            if info is None:
                dptr = ctypes.c_uint64()
                nbytes = ctypes.c_size_t()
                rc = self._cuda.cuModuleGetGlobal_v2(
                    ctypes.byref(dptr), ctypes.byref(nbytes), self._mod, symbol.encode('utf-8')
                )
                if rc != 0:
                    raise RuntimeError(f'cuModuleGetGlobal_v2({symbol!r}) failed ({rc})')
                info = (int(dptr.value), int(nbytes.value))
                self._globals[symbol] = info
            dptr_val, max_bytes = info
            src = src_tensor.contiguous()
            copy_bytes = src.numel() * src.element_size()
            if copy_bytes > max_bytes:
                raise ValueError(f'Symbol {symbol!r} size {max_bytes} B < tensor {copy_bytes} B')
            stream = ctypes.c_void_p(int(torch.cuda.current_stream(self.device_index).cuda_stream))
            rc = self._cuda.cuMemcpyDtoDAsync_v2(dptr_val, int(src.data_ptr()), copy_bytes, stream)
            if rc != 0:
                raise RuntimeError(f'cuMemcpyDtoDAsync_v2({symbol!r}) failed ({rc})')

    def launch(
        self,
        fn_name: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list,
        *,
        shared_mem_bytes: int = 0,
    ) -> None:
        with torch.cuda.device(self.device_index):
            cur_ctx = _current_ctx_id(self._cuda)
            if self.ctx_id != 0 and cur_ctx != 0 and cur_ctx != self.ctx_id:
                raise RuntimeError(
                    f'CUDA context mismatch launching {fn_name!r} on cuda:{self.device_index}: '
                    f'module ctx={self.ctx_id:#x}, current={cur_ctx:#x}'
                )
            fn = self.func(fn_name)
            packed, _keep = _pack_args(args)
            stream = ctypes.c_void_p(int(torch.cuda.current_stream(self.device_index).cuda_stream))
            rc = self._cuda.cuLaunchKernel(
                fn,
                int(grid[0]), int(grid[1]), int(grid[2]),
                int(block[0]), int(block[1]), int(block[2]),
                int(shared_mem_bytes),
                stream,
                packed,
                None,
            )
            if rc != 0:
                raise RuntimeError(f'cuLaunchKernel({fn_name!r}) failed (CUDA error {rc})')


_NVRTC_PREAMBLE = """
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
"""


def _extract_rom_physics_nvrtc_source() -> str:
    cu_path = Path(__file__).resolve().parent / 'csrc' / 'rom_physics.cu'
    lines = cu_path.read_text(encoding='utf-8').splitlines()
    start_idx = 0
    end_idx = len(lines)
    for i, line in enumerate(lines):
        if line.strip() == 'namespace {':
            start_idx = i + 1
            break
    for i in range(len(lines) - 1, start_idx, -1):
        if lines[i].strip().startswith('}  // namespace'):
            end_idx = i
            break
    body = '\n'.join(lines[start_idx:end_idx])
    # Export all 7 __global__ kernels with unmangled C linkage for cuModuleGetFunction
    body = body.replace('__global__ void ', 'extern "C" __global__ void ')
    return _NVRTC_PREAMBLE + '\n' + body + '\n'


class _NvrtcRomExtension:
    """Drop-in mirror of `rom_physics.cu`'s PYBIND11_MODULE backed by NVRTC `cuLaunchKernel`."""

    WARPS_PER_BLOCK = 4
    BLOCK_THREADS = 128

    def __init__(self) -> None:
        src = _extract_rom_physics_nvrtc_source()
        self._mod = NvrtcModule.get_cached(src, 'serpworm_rom_v1_nvrtc', extra_opts=('--use_fast_math',))
        # Pre-resolve all 7 kernel entry points
        for kname in (
            'rom_advance_steps_kernel',
            'rom_policy_step_kernel',
            'rom_eval_geom_clearance_kernel',
            'rom_post_step_kernel',
            'rom_reset_state_kernel',
            'rom_reset_finalize_kernel',
            'rom_reset_sample_v8_kernel',
        ):
            self._mod.func(kname)

    def advance_steps(
        self,
        steps, tangent_interval, dt, ground_contact, stop_gap,
        crank_mode, horn_r, guide_d, k_ten, c_ten,
        contact_model_id, implicit_contact,
        ground_kn, ground_cn, ground_hc_alpha, ground_soil_exp,
        ground_rut_relax_m, wheel_pivot_mu, rayleigh_alpha,
        strip_node_contact, wheel_mass_kg, L_rest,
        *tensors,
    ) -> None:
        # tensors[13] is x [B, 10, 7]
        B = int(tensors[13].size(0))
        blocks = (B + self.WARPS_PER_BLOCK - 1) // self.WARPS_PER_BLOCK
        args = [
            ctypes.c_int(B), ctypes.c_int(int(steps)), ctypes.c_int(int(tangent_interval)),
            ctypes.c_float(float(dt)), ctypes.c_int(1 if ground_contact else 0), ctypes.c_float(float(stop_gap)),
            ctypes.c_int(1 if crank_mode else 0), ctypes.c_float(float(horn_r)), ctypes.c_float(float(guide_d)),
            ctypes.c_float(float(k_ten)), ctypes.c_float(float(c_ten)),
            ctypes.c_int(int(contact_model_id)), ctypes.c_int(1 if implicit_contact else 0),
            ctypes.c_float(float(ground_kn)), ctypes.c_float(float(ground_cn)),
            ctypes.c_float(float(ground_hc_alpha)), ctypes.c_float(float(ground_soil_exp)),
            ctypes.c_float(float(ground_rut_relax_m)), ctypes.c_float(float(wheel_pivot_mu)),
            ctypes.c_float(float(rayleigh_alpha)),
            ctypes.c_int(1 if strip_node_contact else 0), ctypes.c_float(float(wheel_mass_kg)),
            ctypes.c_float(float(L_rest)),
            *[_ptr_val(t) for t in tensors],
        ]
        self._mod.launch('rom_advance_steps_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)

    def policy_step(
        self,
        steps_per_action, substeps_per_sensor, tangent_interval, dt, sensor_dt,
        ground_contact, stop_gap,
        crank_mode, horn_r, guide_d, k_ten, c_ten,
        contact_model_id, implicit_contact,
        ground_kn, ground_cn, ground_hc_alpha, ground_soil_exp,
        ground_rut_relax_m, wheel_pivot_mu, rayleigh_alpha,
        strip_node_contact, wheel_mass_kg, L_rest,
        *tensors,
    ) -> None:
        B = int(tensors[13].size(0))
        blocks = (B + self.WARPS_PER_BLOCK - 1) // self.WARPS_PER_BLOCK
        args = [
            ctypes.c_int(B), ctypes.c_int(int(steps_per_action)), ctypes.c_int(int(substeps_per_sensor)),
            ctypes.c_int(int(tangent_interval)), ctypes.c_float(float(dt)), ctypes.c_float(float(sensor_dt)),
            ctypes.c_int(1 if ground_contact else 0), ctypes.c_float(float(stop_gap)),
            ctypes.c_int(1 if crank_mode else 0), ctypes.c_float(float(horn_r)), ctypes.c_float(float(guide_d)),
            ctypes.c_float(float(k_ten)), ctypes.c_float(float(c_ten)),
            ctypes.c_int(int(contact_model_id)), ctypes.c_int(1 if implicit_contact else 0),
            ctypes.c_float(float(ground_kn)), ctypes.c_float(float(ground_cn)),
            ctypes.c_float(float(ground_hc_alpha)), ctypes.c_float(float(ground_soil_exp)),
            ctypes.c_float(float(ground_rut_relax_m)), ctypes.c_float(float(wheel_pivot_mu)),
            ctypes.c_float(float(rayleigh_alpha)),
            ctypes.c_int(1 if strip_node_contact else 0), ctypes.c_float(float(wheel_mass_kg)),
            ctypes.c_float(float(L_rest)),
            *[_ptr_val(t) for t in tensors],
        ]
        self._mod.launch('rom_policy_step_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)

    def eval_geom_clearance(self, compute_clearance, *tensors) -> None:
        B = int(tensors[0].size(0))
        blocks = (B + 7) // 8
        args = [
            ctypes.c_int(B),
            ctypes.c_int(1 if compute_clearance else 0),
            *[_ptr_val(t) for t in tensors],
        ]
        self._mod.launch('rom_eval_geom_clearance_kernel', (blocks, 1, 1), (256, 1, 1), args)

    def post_step(
        self,
        H_len, frame_size, priv_size,
        include_q_err, has_clutch_drag,
        episode_policy_steps, command_switch_steps,
        *tensors,
    ) -> None:
        # tensors[3] is x [B, 10, 7]; tensors[-1] is out_flags
        B = int(tensors[3].size(0))
        blocks = (B + 255) // 256
        tensors[-1].zero_()
        args = [
            ctypes.c_int(B), ctypes.c_int(int(H_len)), ctypes.c_int(int(frame_size)),
            ctypes.c_int(int(priv_size)), ctypes.c_int(1 if include_q_err else 0),
            ctypes.c_int(1 if has_clutch_drag else 0),
            ctypes.c_int64(int(episode_policy_steps)), ctypes.c_int64(int(command_switch_steps)),
            *[_ptr_val(t) for t in tensors],
        ]
        self._mod.launch('rom_post_step_kernel', (blocks, 1, 1), (256, 1, 1), args)

    def reset_state(self, servo_neutral, *tensors) -> None:
        B = int(tensors[0].size(0))
        blocks = (B + 255) // 256
        args = [
            ctypes.c_int(B),
            ctypes.c_float(float(servo_neutral)),
            *[_ptr_val(t) for t in tensors],
        ]
        self._mod.launch('rom_reset_state_kernel', (blocks, 1, 1), (256, 1, 1), args)

    def reset_finalize(
        self,
        H_len, frame_size, priv_size,
        include_q_err, has_clutch_drag,
        *tensors,
    ) -> None:
        # tensors[2] is mask [B]
        B = int(tensors[2].size(0))
        blocks = (B + 255) // 256
        args = [
            ctypes.c_int(B), ctypes.c_int(int(H_len)), ctypes.c_int(int(frame_size)),
            ctypes.c_int(int(priv_size)), ctypes.c_int(1 if include_q_err else 0),
            ctypes.c_int(1 if has_clutch_drag else 0),
            *[_ptr_val(t) for t in tensors],
        ]
        self._mod.launch('rom_reset_finalize_kernel', (blocks, 1, 1), (256, 1, 1), args)

    def reset_sample_v8(
        self,
        rng_seed, dr_active, stage, forced_regime, has_clutch_drag, use_gpipe_mode,
        *tensors,
    ) -> None:
        B = int(tensors[0].size(0))
        blocks = (B + 255) // 256
        args = [
            ctypes.c_int(B), ctypes.c_uint64(int(rng_seed) & 0xFFFFFFFFFFFFFFFF),
            ctypes.c_int(1 if dr_active else 0), ctypes.c_int(int(stage)),
            ctypes.c_int(int(forced_regime)), ctypes.c_int(1 if has_clutch_drag else 0),
            ctypes.c_int(1 if use_gpipe_mode else 0),
            *[_ptr_val(t) for t in tensors],
        ]
        self._mod.launch('rom_reset_sample_v8_kernel', (blocks, 1, 1), (256, 1, 1), args)


def get_rom_nvrtc_extension(device: int | torch.device | None = None) -> _NvrtcRomExtension:
    torch.cuda.init()
    dev_idx = _resolve_device_index(device)
    with torch.cuda.device(dev_idx):
        _ = torch.empty(1, device=f'cuda:{dev_idx}')
        _, cuda_dll = _load_nvrtc_and_driver()
        key = (dev_idx, _current_ctx_id(cuda_dll))
        ext = _ROM_NVRTC_EXT.get(key)
        if ext is None:
            ext = _NvrtcRomExtension()
            _ROM_NVRTC_EXT[key] = ext
        return ext
