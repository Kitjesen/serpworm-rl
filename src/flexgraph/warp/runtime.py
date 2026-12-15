"""NVRTC Execution Runtime, Reverse-Mode ``Tape``, PyTorch Autograd & CUDA Graph Bridge (`flexgraph.warp.runtime`).

Compiles ``@fg_kernel`` CUDA C++ sources directly via ``serpworm.physics.rom_nvrtc.NvrtcModule``
(zero ``nvcc``, disk-cached native ``sm_120`` CUBIN) and launches them on PyTorch's active
CUDA stream with zero CPU sync and zero tensor copies.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch

from flexgraph.warp.codegen import (
    CompiledSource,
    KernelDef,
    KernelParamSpec,
    compile_kernel_source,
)
from flexgraph.warp.types import (
    ArrayType,
    GpuArray,
    MatrixType,
    QuatType,
    ScalarType,
    TransformType,
    VectorType,
    WarpType,
    _CompositeHostValue,
    _ScalarHostValue,
    real_name_to_torch_dtype,
    torch_dtype_to_real_name,
)
from serpworm.physics.rom_nvrtc import NvrtcModule, is_nvrtc_available

__all__ = [
    'is_warp_available',
    'compile_kernel',
    'launch',
    'launch_backward',
    'Tape',
    'fg_autograd_op',
    'make_autograd_op',
    'CapturedGraph',
    'capture_cuda_graph',
    'clear_kernel_cache',
]


# ---------------------------------------------------------------------------
# Compiled Module Cache (Monotonic Content-Addressed Keys — Never data_ptr)
# ---------------------------------------------------------------------------
@dataclass
class _CompiledKernel:
    source: CompiledSource
    module: NvrtcModule


_MODULE_CACHE: dict[str, _CompiledKernel] = {}


def is_warp_available() -> bool:
    """Return True when CUDA + bundled NVRTC driver runtime are available."""
    return bool(is_nvrtc_available())


def clear_kernel_cache() -> None:
    """Clear the in-process compiled NVRTC module cache (disk cache remains intact)."""
    _MODULE_CACHE.clear()


def _normalize_dim(dim: int | Sequence[int]) -> tuple[int, ...]:
    if isinstance(dim, int):
        if dim < 0:
            raise ValueError(f'Launch dim must be non-negative, got {dim}')
        return (int(dim),)
    if isinstance(dim, (tuple, list)):
        if len(dim) not in (1, 2, 3):
            raise ValueError(f'Launch dim supports 1D, 2D, or 3D, got {dim!r}')
        dims = tuple(int(d) for d in dim)
        if any(d < 0 for d in dims):
            raise ValueError(f'Launch dim entries must be non-negative, got {dims}')
        return dims
    raise TypeError(f'Launch dim must be int or tuple[int, ...], got {type(dim).__name__}')


def _unwrap_tensor(arg: Any) -> torch.Tensor | None:
    if isinstance(arg, GpuArray):
        return arg.tensor
    if isinstance(arg, torch.Tensor):
        return arg
    return None


def _resolve_ordered_args(
    kernel: KernelDef,
    inputs: Sequence[Any] | dict[str, Any] | None,
    outputs: Sequence[Any] | None,
) -> list[Any]:
    if isinstance(inputs, dict):
        if outputs is not None:
            raise ValueError('Cannot combine dict `inputs` with positional `outputs`')
        ordered: list[Any] = []
        for pname in kernel.param_names:
            if pname not in inputs:
                raise ValueError(f'Missing kernel parameter {pname!r} for {kernel.name!r}')
            ordered.append(inputs[pname])
        if len(inputs) != len(kernel.param_names):
            extra = set(inputs.keys()) - set(kernel.param_names)
            raise ValueError(f'Unexpected kernel parameters for {kernel.name!r}: {sorted(extra)}')
        return ordered

    in_list = list(inputs) if inputs is not None else []
    out_list = list(outputs) if outputs is not None else []
    all_args = in_list + out_list
    if len(all_args) != len(kernel.param_names):
        raise ValueError(
            f'Kernel {kernel.name!r} expects {len(kernel.param_names)} arguments '
            f'({", ".join(kernel.param_names)}), got {len(all_args)} '
            f'({len(in_list)} inputs + {len(out_list)} outputs)'
        )
    return all_args


def _infer_real_dtype(
    kernel: KernelDef,
    ordered_args: Sequence[Any],
    explicit_dtype: Any,
) -> tuple[str, bool]:
    explicit = torch_dtype_to_real_name(explicit_dtype)
    if explicit is not None:
        return explicit, True

    seen_float_dtypes: set[torch.dtype] = set()
    for ptype, arg in zip(kernel.param_types, ordered_args):
        if isinstance(ptype, ArrayType) and ptype.dtype.is_float_based:
            t = _unwrap_tensor(arg)
            if t is not None and t.dtype in (torch.float32, torch.float64):
                seen_float_dtypes.add(t.dtype)

    if len(seen_float_dtypes) == 1:
        td = next(iter(seen_float_dtypes))
        return ('float64' if td == torch.float64 else 'float32'), True
    if len(seen_float_dtypes) > 1:
        raise TypeError(
            f'Kernel {kernel.name!r} received mixed float32 and float64 CUDA arrays in the same launch; '
            f'all floating arrays in a launch must share precision (or pass explicit dtype=...)'
        )

    # No floating arrays (e.g. integer-only kernel): check explicit float64 scalar hints
    for ptype in kernel.param_types:
        if ptype.name == 'float64':
            return 'float64', False
    return 'float32', False


def compile_kernel(
    kernel: KernelDef,
    *,
    real_dtype: str = 'float32',
    dim_ndim: int = 1,
    diff: bool | None = None,
    force_real_precision: bool = False,
) -> _CompiledKernel:
    """Compile (or retrieve from monotonic cache) a ``@fg_kernel`` into an ``NvrtcModule``."""
    use_diff = kernel.diff if diff is None else bool(diff)
    fast_math = bool(kernel.fast_math) if kernel.fast_math is not None else False
    # Fast lookup on kernel instance before re-parsing AST
    local_key = (real_dtype, dim_ndim, use_diff, force_real_precision, fast_math)
    cached_local = kernel._compiled_cache.get(local_key)
    if cached_local is not None:
        return cached_local

    cs = compile_kernel_source(
        kernel,
        real_dtype=real_dtype,
        dim_ndim=dim_ndim,
        diff=use_diff,
        force_real_precision=force_real_precision,
    )
    compiled = _MODULE_CACHE.get(cs.cache_key)
    if compiled is None:
        extra_opts = ('--use_fast_math',) if cs.fast_math else ()
        mod_name = f'fg_warp_{cs.fwd_name}'
        mod = NvrtcModule(cs.cuda_source, mod_name, extra_opts=extra_opts, use_cache=True)
        # Pre-resolve kernel entry points outside any CUDA Graph capture
        mod.func(cs.fwd_name)
        if cs.bwd_name is not None:
            mod.func(cs.bwd_name)
        compiled = _CompiledKernel(source=cs, module=mod)
        _MODULE_CACHE[cs.cache_key] = compiled

    kernel._compiled_cache[local_key] = compiled
    return compiled


def _validate_array_tensor(
    t: torch.Tensor,
    ps: KernelParamSpec,
    real_dtype: str,
    kernel_name: str,
) -> None:
    wt = ps.warp_type
    assert isinstance(wt, ArrayType)
    if not t.is_cuda:
        raise ValueError(
            f'Kernel {kernel_name!r} param {ps.name!r}: expected CUDA tensor, got device={t.device}'
        )
    if not t.is_contiguous():
        raise ValueError(
            f'Kernel {kernel_name!r} param {ps.name!r}: expected contiguous CUDA tensor (zero-copy; '
            f'call .contiguous() before launch)'
        )
    expected_td = wt.torch_dtype(real_dtype)
    if t.dtype != expected_td:
        raise TypeError(
            f'Kernel {kernel_name!r} param {ps.name!r}: expected dtype {expected_td} for {wt.name}, got {t.dtype}'
        )
    elem_shape = wt.elem_shape
    expected_ndim = wt.ndim + len(elem_shape)
    if t.ndim != expected_ndim:
        raise ValueError(
            f'Kernel {kernel_name!r} param {ps.name!r}: expected {expected_ndim}D tensor for {wt.name} '
            f'(logical {wt.ndim}D + elem {elem_shape}), got shape {tuple(t.shape)}'
        )
    if elem_shape and tuple(t.shape[wt.ndim :]) != elem_shape:
        raise ValueError(
            f'Kernel {kernel_name!r} param {ps.name!r}: expected trailing shape {elem_shape} for {wt.name}, '
            f'got {tuple(t.shape)}'
        )


def _pack_composite_value(val: Any, wt: WarpType, real_dtype: str, pname: str, kernel_name: str) -> list[Any]:
    expected_n = wt.flat_components
    if isinstance(val, _CompositeHostValue):
        flat = val.flat_values()
    elif isinstance(val, (tuple, list)):
        flat = tuple(float(v) for v in val)
    elif isinstance(val, torch.Tensor):
        if val.is_cuda:
            raise ValueError(
                f'Kernel {kernel_name!r} param {pname!r}: composite value param {wt.name} must be a host value '
                f'(e.g. vec3(...)), not a CUDA tensor (use array1d({wt.name}) for GPU buffers)'
            )
        flat = tuple(float(v) for v in val.reshape(-1).tolist())
    else:
        raise TypeError(
            f'Kernel {kernel_name!r} param {pname!r}: cannot convert {type(val).__name__} to {wt.name}'
        )
    if len(flat) != expected_n:
        raise ValueError(
            f'Kernel {kernel_name!r} param {pname!r}: {wt.name} expects {expected_n} components, got {len(flat)}'
        )
    ctype = ctypes.c_double if real_dtype == 'float64' else ctypes.c_float
    return [ctype(v) for v in flat]


def _pack_primal_args(
    compiled: _CompiledKernel,
    dim_tuple: tuple[int, ...],
    ordered_args: Sequence[Any],
) -> list[Any]:
    cs = compiled.source
    packed: list[Any] = [ctypes.c_int32(d) for d in dim_tuple]
    for ps, arg in zip(cs.params, ordered_args):
        wt = ps.warp_type
        if isinstance(wt, ArrayType):
            t = _unwrap_tensor(arg)
            if t is None:
                raise TypeError(
                    f'Kernel {cs.kernel_name!r} param {ps.name!r}: expected CUDA torch.Tensor or GpuArray, '
                    f'got {type(arg).__name__}'
                )
            _validate_array_tensor(t, ps, cs.real_dtype, cs.kernel_name)
            packed.append(ctypes.c_void_p(int(t.data_ptr()) if t.numel() > 0 else 0))
            for d in range(wt.ndim):
                packed.append(ctypes.c_int32(int(t.shape[d])))
        elif isinstance(wt, ScalarType):
            packed.append(wt.ctypes_value(arg, cs.real_dtype))
        elif isinstance(wt, (VectorType, MatrixType, QuatType, TransformType)):
            packed.extend(_pack_composite_value(arg, wt, cs.real_dtype, ps.name, cs.kernel_name))
        else:
            raise TypeError(f'Unsupported parameter type {wt}')
    return packed


def _ptr_or_null(t: torch.Tensor | None) -> ctypes.c_void_p:
    if t is None or t.numel() == 0:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(int(t.data_ptr()))


def _launch_nvrtc(
    mod: NvrtcModule,
    fn_name: str,
    total_threads: int,
    block_size: int,
    packed_args: list[Any],
    stream: torch.cuda.Stream | None,
) -> None:
    if total_threads <= 0:
        return
    grid_x = (total_threads + block_size - 1) // block_size
    if stream is None:
        mod.launch(fn_name, (grid_x, 1, 1), (block_size, 1, 1), packed_args)
    else:
        with torch.cuda.stream(stream):
            mod.launch(fn_name, (grid_x, 1, 1), (block_size, 1, 1), packed_args)


# ---------------------------------------------------------------------------
# Active Tape Stack & Reverse-Mode Multi-Step Tape
# ---------------------------------------------------------------------------
_ACTIVE_TAPES: list[Tape] = []


@dataclass
class _TapeArgRecord:
    param_idx: int
    is_array: bool
    slot_id: int | None
    read_version: int | None
    write_version: int | None
    primal_value: Any  # For arrays: live tensor or pre-overwrite snapshot; for scalars: host value
    snapshotted: bool = False


@dataclass
class _TapeLaunchRecord:
    compiled: _CompiledKernel
    dim_tuple: tuple[int, ...]
    block_size: int
    arg_records: list[_TapeArgRecord]


class Tape:
    """Reverse-mode execution tape recording ``launch()`` calls for multi-step differentiation.

    Supports:
      * Single-step and multi-step physics / simulation rollouts (BPTT)
      * Per-step buffers, ping-pong double buffers, AND in-place buffer updates (automatically
        snapshots overwritten primal buffers on-GPU with zero CPU sync!)
      * Both raw PyTorch CUDA tensors and ``GpuArray`` wrappers (populates ``GpuArray.grad``)
      * DAG fan-out / scatter-add gradients via ``atomicAdd``
    """

    def __init__(self) -> None:
        self._records: list[_TapeLaunchRecord] = []
        # Strong refs keep every recorded tensor's storage alive for the Tape's lifetime,
        # so slice identity (data_ptr, shape, dtype, dev_idx) is strictly unique with zero reuse.
        self._slice_to_slot: dict[tuple[int, tuple[int, ...], torch.dtype, int], int] = {}
        self._slot_tensors: dict[int, torch.Tensor] = {}
        self._slot_gpu_arrays: dict[int, GpuArray] = {}
        self._slot_version: dict[int, int] = {}
        self._slot_first_was_read: dict[int, bool] = {}
        self._next_slot_id: int = 0
        self._adj_by_ver: dict[tuple[int, int], torch.Tensor] = {}
        self.gradients: dict[torch.Tensor, torch.Tensor] = {}

    def __enter__(self) -> Tape:
        _ACTIVE_TAPES.append(self)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if _ACTIVE_TAPES and _ACTIVE_TAPES[-1] is self:
            _ACTIVE_TAPES.pop()
        elif self in _ACTIVE_TAPES:
            _ACTIVE_TAPES.remove(self)

    def _slice_key(self, t: torch.Tensor) -> tuple[int, tuple[int, ...], torch.dtype, int]:
        return (int(t.data_ptr()), tuple(t.shape), t.dtype, int(t.device.index or 0))

    def _get_or_register_slot(self, arg: Any) -> int:
        ga = arg if isinstance(arg, GpuArray) else None
        t = ga.tensor if ga is not None else arg
        assert isinstance(t, torch.Tensor)
        key = self._slice_key(t)
        slot = self._slice_to_slot.get(key)
        if slot is None:
            slot = self._next_slot_id
            self._next_slot_id += 1
            self._slice_to_slot[key] = slot
            self._slot_tensors[slot] = t
            self._slot_version[slot] = 0
        if ga is not None:
            self._slot_gpu_arrays[slot] = ga
        return slot

    def _snapshot_prior_uses(self, slot: int, tensor: torch.Tensor) -> torch.Tensor | None:
        """Before ``tensor`` is mutated, clone it once on GPU and redirect any un-snapshotted prior records."""
        snap: torch.Tensor | None = None
        for rec in self._records:
            for a in rec.arg_records:
                if a.is_array and a.slot_id == slot and not a.snapshotted:
                    if snap is None:
                        snap = tensor.clone()
                    a.primal_value = snap
                    a.snapshotted = True
        return snap

    def _prepare_launch(
        self,
        compiled: _CompiledKernel,
        dim_tuple: tuple[int, ...],
        block_size: int,
        ordered_args: Sequence[Any],
    ) -> _TapeLaunchRecord:
        if compiled.source.bwd_name is None:
            raise RuntimeError(
                f'Kernel {compiled.source.kernel_name!r} was compiled with diff=False and cannot be recorded on a Tape'
            )

        arg_records: list[_TapeArgRecord] = []
        # First pass: identify all slots written by this launch and snapshot any buffer
        # needed as primal input by earlier launches OR by this launch itself (read_write or aliased read_only).
        written_slots: set[int] = set()
        read_slots: set[int] = set()
        for ps, arg in zip(compiled.source.params, ordered_args):
            if isinstance(ps.warp_type, ArrayType):
                slot = self._get_or_register_slot(arg)
                if ps.access in ('write_only', 'read_write'):
                    written_slots.add(slot)
                if ps.access in ('read_only', 'read_write'):
                    read_slots.add(slot)

        pre_snaps: dict[int, torch.Tensor] = {}
        base_versions: dict[int, int] = {}
        for ps, arg in zip(compiled.source.params, ordered_args):
            if isinstance(ps.warp_type, ArrayType):
                t = _unwrap_tensor(arg)
                assert t is not None
                slot = self._get_or_register_slot(arg)
                base_versions.setdefault(slot, self._slot_version[slot])
                if slot in written_slots and slot not in pre_snaps:
                    snap = self._snapshot_prior_uses(slot, t)
                    if slot in read_slots:
                        if snap is None:
                            snap = t.clone()
                        pre_snaps[slot] = snap

        # Second pass: assign SSA versions per slot using pre-launch base_versions for all reads
        bumped_slots: dict[int, int] = {}
        for idx, (ps, arg) in enumerate(zip(compiled.source.params, ordered_args)):
            if isinstance(ps.warp_type, ArrayType):
                t = _unwrap_tensor(arg)
                assert t is not None
                slot = self._get_or_register_slot(arg)
                cur_v = base_versions[slot]
                if ps.access == 'read_only':
                    self._slot_first_was_read.setdefault(slot, True)
                    primal_t = pre_snaps.get(slot, t)
                    arg_records.append(
                        _TapeArgRecord(
                            param_idx=idx,
                            is_array=True,
                            slot_id=slot,
                            read_version=cur_v,
                            write_version=None,
                            primal_value=primal_t,
                            snapshotted=(slot in pre_snaps),
                        )
                    )
                elif ps.access == 'write_only':
                    new_v = bumped_slots.setdefault(slot, cur_v + 1)
                    self._slot_version[slot] = new_v
                    is_full_ow = bool(
                        ps.has_overwrite
                        and ps.unconditional_full_overwrite
                        and dim_tuple == tuple(t.shape[: ps.warp_type.ndim])
                    )
                    if is_full_ow:
                        self._slot_first_was_read.setdefault(slot, False)
                        arg_records.append(
                            _TapeArgRecord(
                                param_idx=idx,
                                is_array=True,
                                slot_id=slot,
                                read_version=None,
                                write_version=new_v,
                                primal_value=t,
                                snapshotted=True,  # write_only primal is never read in _bwd
                            )
                        )
                    else:
                        # Either pure atomic_add/+= OR conditional/partial overwrite:
                        # keep read_version=cur_v so un-overwritten elements pass gradients through!
                        self._slot_first_was_read.setdefault(slot, False)
                        arg_records.append(
                            _TapeArgRecord(
                                param_idx=idx,
                                is_array=True,
                                slot_id=slot,
                                read_version=cur_v,
                                write_version=new_v,
                                primal_value=t,
                                snapshotted=True,
                            )
                        )
                elif ps.access == 'read_write':
                    self._slot_first_was_read.setdefault(slot, True)
                    new_v = bumped_slots.setdefault(slot, cur_v + 1)
                    self._slot_version[slot] = new_v
                    arg_records.append(
                        _TapeArgRecord(
                            param_idx=idx,
                            is_array=True,
                            slot_id=slot,
                            read_version=cur_v,
                            write_version=new_v,
                            primal_value=pre_snaps[slot],
                            snapshotted=True,
                        )
                    )
                else:
                    # unused
                    arg_records.append(
                        _TapeArgRecord(
                            param_idx=idx,
                            is_array=True,
                            slot_id=slot,
                            read_version=None,
                            write_version=None,
                            primal_value=t,
                            snapshotted=True,
                        )
                    )
            else:
                arg_records.append(
                    _TapeArgRecord(
                        param_idx=idx,
                        is_array=False,
                        slot_id=None,
                        read_version=None,
                        write_version=None,
                        primal_value=arg,
                        snapshotted=True,
                    )
                )

        rec = _TapeLaunchRecord(
            compiled=compiled,
            dim_tuple=dim_tuple,
            block_size=block_size,
            arg_records=arg_records,
        )
        return rec

    def _commit_launch(self, rec: _TapeLaunchRecord) -> None:
        self._records.append(rec)

    def backward(
        self,
        *,
        loss: torch.Tensor | GpuArray | None = None,
        grads: dict[Any, torch.Tensor] | Sequence[tuple[Any, torch.Tensor]] | None = None,
        stream: torch.cuda.Stream | None = None,
    ) -> dict[torch.Tensor, torch.Tensor]:
        """Replay recorded kernels in reverse order to accumulate exact gradients."""
        adj_by_ver: dict[tuple[int, int], torch.Tensor] = {}

        def _seed(target: Any, g: torch.Tensor) -> None:
            t = _unwrap_tensor(target)
            if t is None:
                raise TypeError(f'Tape.backward() seed target must be torch.Tensor or GpuArray, got {type(target)}')
            key = self._slice_key(t)
            slot = self._slice_to_slot.get(key)
            if slot is None:
                raise KeyError(
                    f'Tape.backward() seed tensor (shape={tuple(t.shape)}, dtype={t.dtype}) was not recorded on this Tape'
                )
            g_cont = g.contiguous()
            if g_cont.shape != t.shape or g_cont.dtype != t.dtype or not g_cont.is_cuda:
                raise ValueError(
                    f'Seed gradient shape/dtype/device ({tuple(g_cont.shape)}, {g_cont.dtype}, {g_cont.device}) '
                    f'does not match target ({tuple(t.shape)}, {t.dtype}, {t.device})'
                )
            ver = self._slot_version[slot]
            vk = (slot, ver)
            if vk in adj_by_ver:
                adj_by_ver[vk] = adj_by_ver[vk] + g_cont
            else:
                adj_by_ver[vk] = g_cont.clone()

        if loss is not None:
            lt = _unwrap_tensor(loss)
            assert lt is not None
            _seed(loss, torch.ones_like(lt))

        if grads is not None:
            items = grads.items() if isinstance(grads, dict) else grads
            for tgt, g in items:
                _seed(tgt, g)

        # Also pick up non-zero .grad buffers on recorded GpuArrays if no explicit seed was provided
        if loss is None and grads is None:
            for slot, ga in self._slot_gpu_arrays.items():
                if ga.grad is not None:
                    ver = self._slot_version[slot]
                    adj_by_ver[(slot, ver)] = ga.grad.contiguous().clone()

        if not adj_by_ver:
            raise ValueError('Tape.backward() requires at least one upstream gradient via `loss=`, `grads=`, or GpuArray.grad')

        # Replay recorded launches in reverse order
        for rec in reversed(self._records):
            cs = rec.compiled.source
            assert cs.bwd_name is not None
            primal_ordered = [a.primal_value for a in rec.arg_records]
            packed = _pack_primal_args(rec.compiled, rec.dim_tuple, primal_ordered)

            # Check first whether any output of this launch carries an active upstream gradient
            any_active_grad = False
            for ps, arec in zip(cs.params, rec.arg_records):
                if isinstance(ps.warp_type, ArrayType) and ps.warp_type.dtype.is_differentiable:
                    if ps.access in ('write_only', 'read_write') and arec.write_version is not None:
                        assert arec.slot_id is not None
                        if (arec.slot_id, arec.write_version) in adj_by_ver:
                            any_active_grad = True
                            break
            if not any_active_grad:
                continue

            post_merge_passthrough: list[tuple[tuple[int, int], torch.Tensor]] = []
            for ps, arec in zip(cs.params, rec.arg_records):
                wt = ps.warp_type
                if isinstance(wt, ArrayType):
                    if not wt.dtype.is_differentiable:
                        continue
                    slot = arec.slot_id
                    assert slot is not None
                    ref_t = self._slot_tensors[slot]
                    if ps.access == 'read_only':
                        assert arec.read_version is not None
                        vk_in = (slot, arec.read_version)
                        adj_in = adj_by_ver.get(vk_in)
                        if adj_in is None:
                            adj_in = torch.zeros_like(ref_t)
                            adj_by_ver[vk_in] = adj_in
                        packed.append(_ptr_or_null(adj_in))
                    elif ps.access == 'write_only':
                        assert arec.write_version is not None
                        vk_out = (slot, arec.write_version)
                        adj_out = adj_by_ver.get(vk_out)
                        packed.append(_ptr_or_null(adj_out))
                        if ps.has_overwrite:
                            if adj_out is not None and arec.read_version is not None:
                                # Conditional/partial overwrite: clone adj_out, clear overwritten
                                # elements inside _bwd, and merge surviving passthrough grads!
                                adj_pass = adj_out.clone()
                                packed.append(_ptr_or_null(adj_pass))
                                post_merge_passthrough.append(((slot, arec.read_version), adj_pass))
                            else:
                                packed.append(ctypes.c_void_p(0))
                        elif adj_out is not None and arec.read_version is not None and arec.read_version != arec.write_version:
                            vk_prev = (slot, arec.read_version)
                            if vk_prev not in adj_by_ver:
                                adj_by_ver[vk_prev] = adj_out.clone()
                            else:
                                adj_by_ver[vk_prev] = adj_by_ver[vk_prev] + adj_out
                    elif ps.access == 'read_write':
                        assert arec.read_version is not None and arec.write_version is not None
                        vk_in = (slot, arec.read_version)
                        vk_out = (slot, arec.write_version)
                        adj_out = adj_by_ver.get(vk_out)
                        adj_in = adj_by_ver.get(vk_in)
                        if adj_in is None:
                            adj_in = torch.zeros_like(ref_t)
                            adj_by_ver[vk_in] = adj_in
                        if adj_out is not None and not ps.has_overwrite:
                            adj_in.add_(adj_out)
                        packed.append(_ptr_or_null(adj_in))
                        packed.append(_ptr_or_null(adj_out))
                        if ps.has_overwrite:
                            is_full_ow = bool(
                                ps.unconditional_full_overwrite
                                and rec.dim_tuple == tuple(ref_t.shape[: wt.ndim])
                            )
                            if not is_full_ow and adj_out is not None:
                                adj_pass = adj_out.clone()
                                packed.append(_ptr_or_null(adj_pass))
                                post_merge_passthrough.append((vk_in, adj_pass))
                            else:
                                packed.append(ctypes.c_void_p(0))
                elif wt.is_differentiable:
                    # Scalar/struct param adjoints not tracked on Tape (nullptr)
                    packed.append(ctypes.c_void_p(0))

            total_threads = 1
            for d in rec.dim_tuple:
                total_threads *= d
            _launch_nvrtc(
                rec.compiled.module,
                cs.bwd_name,
                total_threads,
                rec.block_size,
                packed,
                stream,
            )

            for vk_prev, adj_pass in post_merge_passthrough:
                if vk_prev in adj_by_ver:
                    adj_by_ver[vk_prev].add_(adj_pass)
                else:
                    adj_by_ver[vk_prev] = adj_pass

        self._adj_by_ver = adj_by_ver
        self.gradients = {}
        for slot, orig_t in self._slot_tensors.items():
            # Prefer version 0 (initial value gradient) when the slot was ever read as input
            g = adj_by_ver.get((slot, 0))
            if g is None:
                g = adj_by_ver.get((slot, self._slot_version[slot]))
            if g is not None:
                self.gradients[orig_t] = g
                ga = self._slot_gpu_arrays.get(slot)
                if ga is not None:
                    if ga.grad is not None and ga.grad.shape == g.shape and ga.grad.dtype == g.dtype:
                        ga.grad.copy_(g)
                    else:
                        ga.grad = g
        return self.gradients

    def get_grad(self, tensor_or_array: torch.Tensor | GpuArray) -> torch.Tensor | None:
        """Retrieve accumulated gradient for a recorded tensor or ``GpuArray``."""
        t = _unwrap_tensor(tensor_or_array)
        if t is None:
            return None
        slot = self._slice_to_slot.get(self._slice_key(t))
        if slot is None:
            return None
        g = self._adj_by_ver.get((slot, 0))
        if g is not None:
            return g
        return self._adj_by_ver.get((slot, self._slot_version[slot]))

    def zero(self) -> None:
        """Zero stored gradients and any attached ``GpuArray.grad`` buffers."""
        self._adj_by_ver.clear()
        self.gradients.clear()
        for ga in self._slot_gpu_arrays.values():
            ga.zero_grad()

    def reset(self) -> None:
        """Clear all recorded kernel launches and release tensor references."""
        self._records.clear()
        self._slice_to_slot.clear()
        self._slot_tensors.clear()
        self._slot_gpu_arrays.clear()
        self._slot_version.clear()
        self._slot_first_was_read.clear()
        self._adj_by_ver.clear()
        self.gradients.clear()
        self._next_slot_id = 0


# ---------------------------------------------------------------------------
# Public Launch Entry Points
# ---------------------------------------------------------------------------
def launch(
    kernel: KernelDef,
    dim: int | Sequence[int],
    inputs: Sequence[Any] | dict[str, Any] | None = None,
    outputs: Sequence[Any] | None = None,
    *,
    stream: torch.cuda.Stream | None = None,
    block_size: int = 256,
    dtype: Any = None,
    record_tape: bool = True,
) -> None:
    """Validate contiguous CUDA tensors & launch a compiled ``@fg_kernel`` on PyTorch's active CUDA stream.

    Performs zero CPU synchronization and zero tensor copies. Safe inside ``torch.cuda.CUDAGraph``.
    """
    if not isinstance(kernel, KernelDef):
        raise TypeError(f'launch() expects a @fg_kernel KernelDef, got {type(kernel).__name__}')
    dim_tuple = _normalize_dim(dim)
    total_threads = 1
    for d in dim_tuple:
        total_threads *= d
    if total_threads == 0:
        return

    ordered_args = _resolve_ordered_args(kernel, inputs, outputs)
    real_dtype, force_prec = _infer_real_dtype(kernel, ordered_args, dtype)
    compiled = compile_kernel(
        kernel,
        real_dtype=real_dtype,
        dim_ndim=len(dim_tuple),
        diff=kernel.diff,
        force_real_precision=force_prec,
    )
    packed = _pack_primal_args(compiled, dim_tuple, ordered_args)

    tape = _ACTIVE_TAPES[-1] if (record_tape and _ACTIVE_TAPES) else None
    tape_rec = tape._prepare_launch(compiled, dim_tuple, block_size, ordered_args) if tape is not None else None

    _launch_nvrtc(compiled.module, compiled.source.fwd_name, total_threads, block_size, packed, stream)

    if tape is not None and tape_rec is not None:
        tape._commit_launch(tape_rec)


def launch_backward(
    kernel: KernelDef,
    dim: int | Sequence[int],
    *,
    inputs: Sequence[Any] | None = None,
    outputs: Sequence[Any] | None = None,
    adj_inputs: Sequence[torch.Tensor | None] | None = None,
    adj_outputs: Sequence[torch.Tensor | None] | None = None,
    stream: torch.cuda.Stream | None = None,
    block_size: int = 256,
    dtype: Any = None,
) -> None:
    """Directly invoke the auto-generated ``<name>_bwd`` adjoint kernel for a single launch."""
    dim_tuple = _normalize_dim(dim)
    total_threads = 1
    for d in dim_tuple:
        total_threads *= d
    if total_threads == 0:
        return

    in_list = list(inputs) if inputs is not None else []
    out_list = list(outputs) if outputs is not None else []
    ordered_args = in_list + out_list
    if len(ordered_args) != len(kernel.param_names):
        raise ValueError(f'Kernel {kernel.name!r} expects {len(kernel.param_names)} args, got {len(ordered_args)}')

    adj_in_list = list(adj_inputs) if adj_inputs is not None else [None] * len(in_list)
    adj_out_list = list(adj_outputs) if adj_outputs is not None else [None] * len(out_list)
    adj_all = adj_in_list + adj_out_list
    if len(adj_all) != len(kernel.param_names):
        raise ValueError('adj_inputs + adj_outputs length must match kernel parameter count')

    real_dtype, force_prec = _infer_real_dtype(kernel, ordered_args, dtype)
    compiled = compile_kernel(
        kernel,
        real_dtype=real_dtype,
        dim_ndim=len(dim_tuple),
        diff=True,
        force_real_precision=force_prec,
    )
    cs = compiled.source
    assert cs.bwd_name is not None
    packed = _pack_primal_args(compiled, dim_tuple, ordered_args)

    for ps, adj_arg in zip(cs.params, adj_all):
        wt = ps.warp_type
        t_adj = _unwrap_tensor(adj_arg) if adj_arg is not None else None
        if isinstance(wt, ArrayType):
            if not wt.dtype.is_differentiable:
                continue
            if t_adj is not None:
                _validate_array_tensor(t_adj, ps, cs.real_dtype, cs.kernel_name)
            if ps.access == 'read_only':
                packed.append(_ptr_or_null(t_adj))
            elif ps.access == 'write_only':
                packed.append(_ptr_or_null(t_adj))
                if ps.has_overwrite:
                    packed.append(ctypes.c_void_p(0))
            elif ps.access == 'read_write':
                # Single-call backward expects (adj_in, adj_out) tuple or single tensor
                if isinstance(adj_arg, tuple) and len(adj_arg) == 2:
                    packed.append(_ptr_or_null(_unwrap_tensor(adj_arg[0])))
                    packed.append(_ptr_or_null(_unwrap_tensor(adj_arg[1])))
                else:
                    packed.append(_ptr_or_null(t_adj))
                    packed.append(_ptr_or_null(t_adj))
                if ps.has_overwrite:
                    packed.append(ctypes.c_void_p(0))
        elif wt.is_differentiable:
            packed.append(_ptr_or_null(t_adj))

    _launch_nvrtc(compiled.module, cs.bwd_name, total_threads, block_size, packed, stream)


# ---------------------------------------------------------------------------
# PyTorch Autograd Function Bridge (nn.Module + loss.backward() + Adam!)
# ---------------------------------------------------------------------------
class _FgWarpAutogradFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        kernel: KernelDef,
        dim_tuple: tuple[int, ...],
        explicit_dtype: Any,
        block_size: int,
        output_shapes: tuple[tuple[int, ...], ...] | None,
        n_outputs: int,
        *inputs: Any,
    ) -> Any:
        # Ensure contiguous CUDA tensors (zero-copy no-op when already contiguous)
        in_args: list[Any] = []
        scalar_tensor_flags: list[bool] = []
        tensor_inputs_for_save: list[torch.Tensor | None] = []

        device: torch.device | None = None
        for ps_type, arg in zip(kernel.param_types[: len(inputs)], inputs):
            if isinstance(arg, GpuArray):
                arg = arg.tensor
            if isinstance(ps_type, ArrayType):
                if not isinstance(arg, torch.Tensor):
                    raise TypeError(f'fg_autograd_op: expected CUDA tensor for {ps_type.name}, got {type(arg).__name__}')
                if not arg.is_cuda:
                    raise ValueError('fg_autograd_op requires CUDA tensors')
                t = arg.contiguous()
                device = t.device
                in_args.append(t)
                scalar_tensor_flags.append(False)
                tensor_inputs_for_save.append(t)
            elif isinstance(arg, torch.Tensor):
                # Differentiable 0-D / 1-element scalar CUDA tensor parameter
                if not arg.is_cuda:
                    raise ValueError(
                        f'fg_autograd_op({kernel.name!r}): scalar tensor parameter must be on CUDA '
                        f'(got device={arg.device}); move to CUDA or pass a Python scalar'
                    )
                if not isinstance(ps_type, ScalarType) or arg.numel() != 1:
                    raise ValueError(
                        f'fg_autograd_op({kernel.name!r}): tensor input for non-array parameter {ps_type.name} '
                        f'must be a 1-element scalar CUDA tensor (got shape={tuple(arg.shape)})'
                    )
                device = arg.device
                t = arg.contiguous()
                in_args.append(t)
                scalar_tensor_flags.append(True)
                tensor_inputs_for_save.append(t)
            else:
                in_args.append(arg)
                scalar_tensor_flags.append(False)
                tensor_inputs_for_save.append(None)

        if device is None:
            device = torch.device('cuda')

        # Infer precision from inputs (using scalar tensor dtypes too if needed)
        real_dtype_opt = torch_dtype_to_real_name(explicit_dtype)
        if real_dtype_opt is None:
            seen_dts: set[torch.dtype] = set()
            for ps_type, arg in zip(kernel.param_types[: len(inputs)], in_args):
                if isinstance(arg, torch.Tensor) and ps_type.is_float_based and arg.dtype in (torch.float32, torch.float64):
                    seen_dts.add(arg.dtype)
            if len(seen_dts) == 1:
                real_dtype = 'float64' if next(iter(seen_dts)) == torch.float64 else 'float32'
                force_prec = True
            elif len(seen_dts) > 1:
                raise TypeError(f'fg_autograd_op({kernel.name!r}): mixed float32 and float64 inputs')
            else:
                real_dtype = 'float32'
                force_prec = False
        else:
            real_dtype = real_dtype_opt
            force_prec = True

        compiled = compile_kernel(
            kernel,
            real_dtype=real_dtype,
            dim_ndim=len(dim_tuple),
            diff=True,
            force_real_precision=force_prec,
        )
        cs = compiled.source
        for ps in cs.params[: len(inputs)]:
            if isinstance(ps.warp_type, ArrayType) and ps.access in ('read_write', 'write_only'):
                raise ValueError(
                    f'fg_autograd_op({kernel.name!r}): input array parameter {ps.name!r} is mutated by the kernel '
                    f'(access={ps.access!r}); fg_autograd_op requires read-only inputs and trailing output arrays '
                    f'(use Tape for in-place kernels).'
                )
        out_param_specs = cs.params[len(inputs) :]
        if len(out_param_specs) != n_outputs:
            raise ValueError(
                f'fg_autograd_op({kernel.name!r}): expected {len(out_param_specs)} outputs, got n_outputs={n_outputs}'
            )

        # Allocate zero-initialized outputs (safe for both direct store and atomic_add!)
        out_tensors: list[torch.Tensor] = []
        for idx, ps in enumerate(out_param_specs):
            wt = ps.warp_type
            if not isinstance(wt, ArrayType):
                raise TypeError(f'fg_autograd_op({kernel.name!r}): output param {ps.name!r} must be an array')
            if output_shapes is not None:
                shape = tuple(int(s) for s in output_shapes[idx])
                # Allow caller to pass either logical shape (e.g. (N,)) or full tensor shape (N, 3)
                if len(shape) == wt.ndim and wt.elem_shape:
                    shape = (*shape, *wt.elem_shape)
            else:
                if len(dim_tuple) != wt.ndim:
                    raise ValueError(
                        f'fg_autograd_op({kernel.name!r}): cannot auto-infer shape for {wt.ndim}D output '
                        f'{ps.name!r} with {len(dim_tuple)}D launch dim={dim_tuple}; pass output_shapes=...'
                    )
                shape = (*dim_tuple, *wt.elem_shape)
            out_t = torch.zeros(shape, device=device, dtype=wt.torch_dtype(cs.real_dtype))
            out_tensors.append(out_t)

        # Unwrap any 0-D scalar tensors to host values for kernel launch
        primal_args_for_launch: list[Any] = []
        for arg, is_sc_t in zip(in_args, scalar_tensor_flags):
            if is_sc_t:
                primal_args_for_launch.append(arg.detach())
            else:
                primal_args_for_launch.append(arg)
        primal_args_for_launch.extend(out_tensors)

        packed = _pack_primal_args(compiled, dim_tuple, primal_args_for_launch)
        total_threads = 1
        for d in dim_tuple:
            total_threads *= d
        _launch_nvrtc(compiled.module, cs.fwd_name, total_threads, block_size, packed, stream=None)

        ctx.compiled = compiled
        ctx.dim_tuple = dim_tuple
        ctx.block_size = block_size
        ctx.device = device
        ctx.n_inputs = len(inputs)
        ctx.scalar_tensor_flags = scalar_tensor_flags
        ctx.non_tensor_inputs = [
            None if isinstance(a, torch.Tensor) else a for a in in_args
        ]
        # Save all input tensors (and output tensors for completeness of primal signature)
        ctx.tensor_indices = [i for i, t in enumerate(tensor_inputs_for_save) if t is not None]
        saved_list = [t for t in tensor_inputs_for_save if t is not None] + out_tensors
        ctx.n_saved_inputs = len(ctx.tensor_indices)
        ctx.save_for_backward(*saved_list)

        if len(out_tensors) == 1:
            return out_tensors[0]
        return tuple(out_tensors)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Any, ...]:
        compiled: _CompiledKernel = ctx.compiled
        cs = compiled.source
        assert cs.bwd_name is not None
        dim_tuple: tuple[int, ...] = ctx.dim_tuple
        block_size: int = ctx.block_size
        n_inputs: int = ctx.n_inputs

        saved = ctx.saved_tensors
        saved_in = saved[: ctx.n_saved_inputs]
        out_tensors = saved[ctx.n_saved_inputs :]

        # Reconstruct full primal args list
        primal_in: list[Any] = list(ctx.non_tensor_inputs)
        for pos, t in zip(ctx.tensor_indices, saved_in):
            primal_in[pos] = t
        primal_all = primal_in + list(out_tensors)

        # PyTorch's needs_input_grad has 6 leading metadata args before *inputs
        needs_in_grad = ctx.needs_input_grad[6:]
        packed = _pack_primal_args(compiled, dim_tuple, primal_all)

        grad_inputs: list[torch.Tensor | None] = [None] * n_inputs
        any_grad_out = False

        # Append input adjoint pointers (first n_inputs params)
        for idx in range(n_inputs):
            ps = cs.params[idx]
            wt = ps.warp_type
            need = bool(needs_in_grad[idx])
            if isinstance(wt, ArrayType):
                if not wt.dtype.is_differentiable:
                    continue
                t_in = primal_in[idx]
                assert isinstance(t_in, torch.Tensor)
                if ps.access == 'read_only':
                    g_in = torch.zeros_like(t_in) if need else None
                    grad_inputs[idx] = g_in
                    packed.append(_ptr_or_null(g_in))
                elif ps.access == 'write_only':
                    packed.append(ctypes.c_void_p(0))
                elif ps.access == 'read_write':
                    g_in = torch.zeros_like(t_in) if need else None
                    grad_inputs[idx] = g_in
                    packed.append(_ptr_or_null(g_in))
                    packed.append(ctypes.c_void_p(0))
            elif wt.is_differentiable:
                if need and ctx.scalar_tensor_flags[idx]:
                    g_sc = torch.zeros(
                        max(1, wt.flat_components),
                        device=ctx.device,
                        dtype=real_name_to_torch_dtype(cs.real_dtype),
                    )
                    grad_inputs[idx] = g_sc
                    packed.append(_ptr_or_null(g_sc))
                else:
                    packed.append(ctypes.c_void_p(0))

        # Append output adjoint pointers (trailing n_outputs params)
        for o_idx, g_out in enumerate(grad_outputs):
            ps = cs.params[n_inputs + o_idx]
            wt = ps.warp_type
            if not (isinstance(wt, ArrayType) and wt.dtype.is_differentiable):
                continue
            g_cont = g_out.contiguous() if g_out is not None else None
            if g_cont is not None:
                any_grad_out = True
            if ps.access == 'write_only':
                packed.append(_ptr_or_null(g_cont))
                if ps.has_overwrite:
                    packed.append(ctypes.c_void_p(0))
            elif ps.access == 'read_write':
                packed.append(ctypes.c_void_p(0))
                packed.append(_ptr_or_null(g_cont))
                if ps.has_overwrite:
                    packed.append(ctypes.c_void_p(0))
            elif ps.access == 'read_only':
                packed.append(ctypes.c_void_p(0))

        if any_grad_out and any(g is not None for g in grad_inputs):
            total_threads = 1
            for d in dim_tuple:
                total_threads *= d
            _launch_nvrtc(compiled.module, cs.bwd_name, total_threads, block_size, packed, stream=None)

        # Reshape any differentiable 0-D scalar tensor grads back to original shape
        for idx in range(n_inputs):
            if grad_inputs[idx] is not None and ctx.scalar_tensor_flags[idx]:
                orig = primal_in[idx]
                grad_inputs[idx] = grad_inputs[idx].reshape(orig.shape).to(orig.dtype)

        return (None, None, None, None, None, None, *grad_inputs)


def fg_autograd_op(
    kernel: KernelDef,
    dim: int | Sequence[int],
    inputs: Sequence[Any],
    *,
    output_shapes: Sequence[tuple[int, ...]] | None = None,
    dtype: Any = None,
    block_size: int = 256,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Execute a ``@fg_kernel`` as a native PyTorch ``torch.autograd.Function``.

    Plugs any ``@fg_kernel`` directly into ``nn.Module`` forward passes, ``loss.backward()``,
    and PyTorch optimizers (Adam/SGD). The trailing ``len(kernel.param_names) - len(inputs)``
    parameters are allocated as output tensors and returned (single ``Tensor`` or tuple).
    """
    if not isinstance(kernel, KernelDef):
        raise TypeError(f'fg_autograd_op() expects a @fg_kernel KernelDef, got {type(kernel).__name__}')
    dim_tuple = _normalize_dim(dim)
    in_list = list(inputs)
    n_outputs = len(kernel.param_names) - len(in_list)
    if n_outputs <= 0:
        raise ValueError(
            f'fg_autograd_op({kernel.name!r}): kernel has {len(kernel.param_names)} params and '
            f'{len(in_list)} inputs were passed — at least 1 trailing output parameter is required'
        )
    shapes_tuple = tuple(tuple(int(d) for d in s) for s in output_shapes) if output_shapes is not None else None
    if shapes_tuple is not None and len(shapes_tuple) != n_outputs:
        raise ValueError(f'output_shapes length {len(shapes_tuple)} != n_outputs {n_outputs}')
    return _FgWarpAutogradFn.apply(
        kernel,
        dim_tuple,
        dtype,
        int(block_size),
        shapes_tuple,
        n_outputs,
        *in_list,
    )


def make_autograd_op(
    kernel: KernelDef,
    *,
    dtype: Any = None,
    block_size: int = 256,
) -> Callable[..., torch.Tensor | tuple[torch.Tensor, ...]]:
    """Create a reusable PyTorch-autograd-compatible callable for a ``@fg_kernel``."""

    def _op(
        dim: int | Sequence[int],
        *inputs: Any,
        output_shapes: Sequence[tuple[int, ...]] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        return fg_autograd_op(
            kernel,
            dim,
            inputs,
            output_shapes=output_shapes,
            dtype=dtype,
            block_size=block_size,
        )

    _op.__name__ = f'autograd_{kernel.name}'
    return _op


# ---------------------------------------------------------------------------
# CUDA Graph Capture & Replay Helper
# ---------------------------------------------------------------------------
class CapturedGraph:
    """Thin wrapper around a captured ``torch.cuda.CUDAGraph`` containing ``@fg_kernel`` launches."""

    def __init__(self, graph: torch.cuda.CUDAGraph) -> None:
        self.graph = graph

    def replay(self) -> None:
        """Replay the captured CUDA graph with zero host launch overhead."""
        self.graph.replay()


def capture_cuda_graph(
    fn: Callable[[], Any],
    *,
    warmup: int = 3,
    pool: Any = None,
) -> CapturedGraph:
    """Warm up and capture a sequence of ``@fg_kernel`` launches into a ``torch.cuda.CUDAGraph``.

    Warmup runs outside capture to guarantee NVRTC compilation and caching finish before
    stream capture begins.
    """
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available for CUDA Graph capture')
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(max(1, int(warmup))):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, pool=pool):
        fn()
    return CapturedGraph(g)
