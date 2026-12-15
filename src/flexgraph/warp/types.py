"""Typed GPU primitives, zero-copy PyTorch tensor wrappers, and device op stubs for ``flexgraph.warp``.

Provides NVIDIA Warp-style typed annotations and host-side value objects:
  * Scalars: ``float32``, ``float64``, ``int32``, ``uint32``, ``bool_``
  * Vectors / Matrices / SE(3): ``vec2``, ``vec3``, ``vec4``, ``mat33``, ``quat``, ``transform``
  * Zero-copy contiguous CUDA arrays: ``array1d(dtype)``, ``array2d(dtype)``, ``array3d(dtype)``,
    plus ``GpuArray`` / ``from_torch`` / ``zeros`` / ``empty`` helpers.
  * Device op symbols (``tid``, ``block_dim``, ``dot``, ``cross``, ``length``, ``normalize``,
    ``clamp``, ``min``, ``max``, ``abs``, ``sqrt``, ``sin``, ``cos``, ``tan``, ``exp``, ``log``,
    ``tanh``, ``pow``, ``select``, ``where``, ``quat_rotate``, ``quat_mul``, ``quat_conj``,
    ``quat_from_axis_angle``, ``mat33_mul``, ``mat33_transpose``, ``mat33_det``, ``mat33_inv``,
    ``atomic_add``, etc.) recognized by the AST -> CUDA C++ compiler.

Quaternion layout is ``[x, y, z, w]`` matching ``flexgraph.math3d`` and NVIDIA Warp.
Transform layout is ``[px, py, pz, qx, qy, qz, qw]`` (7 contiguous reals, zero padding).
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any, Sequence

import torch

__all__ = [
    # Type descriptor hierarchy
    'WarpType',
    'ScalarType',
    'VectorType',
    'MatrixType',
    'QuatType',
    'TransformType',
    'ArrayType',
    # Public scalar type annotations / host value constructors
    'float32',
    'float64',
    'int32',
    'uint32',
    'bool_',
    'real_t',
    # Public composite type annotations / host value constructors
    'vec2',
    'vec3',
    'vec4',
    'mat33',
    'quat',
    'transform',
    'vec2f',
    'vec2d',
    'vec3f',
    'vec3d',
    'vec4f',
    'vec4d',
    'mat33f',
    'mat33d',
    'quatf',
    'quatd',
    'transformf',
    'transformd',
    # Array type constructors & zero-copy wrapper
    'array1d',
    'array2d',
    'array3d',
    'GpuArray',
    'array',
    'from_torch',
    'zeros',
    'empty',
    # Device op stubs (imported into user kernels)
    'tid',
    'block_dim',
    'thread_idx',
    'block_idx',
    'dot',
    'cross',
    'length',
    'length_sq',
    'normalize',
    'clamp',
    'min',
    'max',
    'abs',
    'sign',
    'sqrt',
    'sin',
    'cos',
    'tan',
    'asin',
    'acos',
    'atan2',
    'exp',
    'log',
    'tanh',
    'pow',
    'floor',
    'ceil',
    'select',
    'where',
    'quat_identity',
    'quat_rotate',
    'quat_rotate_inv',
    'quat_mul',
    'quat_conj',
    'quat_from_axis_angle',
    'quat_to_mat33',
    'mat33_identity',
    'mat33_mul',
    'mat33_mul_vec',
    'mat33_transpose',
    'mat33_det',
    'mat33_inv',
    'transform_identity',
    'transform_point',
    'transform_vector',
    'transform_mul',
    'transform_inverse',
    'atomic_add',
    # Utilities
    'resolve_type',
    'specialize_type',
    'torch_dtype_to_real_name',
    'real_name_to_torch_dtype',
]


# ---------------------------------------------------------------------------
# Type Descriptor Hierarchy
# ---------------------------------------------------------------------------
class WarpType:
    """Base descriptor for all compile-time types in ``flexgraph.warp``."""

    name: str = 'warp_type'

    @property
    def is_float_based(self) -> bool:
        return False

    @property
    def is_polymorphic_float(self) -> bool:
        return False

    @property
    def is_differentiable(self) -> bool:
        return self.is_float_based

    @property
    def elem_shape(self) -> tuple[int, ...]:
        return ()

    @property
    def flat_components(self) -> int:
        n = 1
        for d in self.elem_shape:
            n *= d
        return n

    def cuda_type(self, real_dtype: str = 'float32') -> str:
        raise NotImplementedError

    def torch_dtype(self, real_dtype: str = 'float32') -> torch.dtype:
        raise NotImplementedError

    def cache_key(self) -> tuple:
        raise NotImplementedError


@dataclass(frozen=True)
class ScalarType(WarpType):
    kind: str  # 'float32', 'float64', 'real', 'int32', 'uint32', 'bool'

    @property
    def name(self) -> str:  # type: ignore[override]
        return self.kind

    @property
    def is_float_based(self) -> bool:
        return self.kind in ('float32', 'float64', 'real')

    @property
    def is_polymorphic_float(self) -> bool:
        return self.kind == 'real'

    @property
    def is_integer(self) -> bool:
        return self.kind in ('int32', 'uint32')

    @property
    def is_bool(self) -> bool:
        return self.kind == 'bool'

    def cuda_type(self, real_dtype: str = 'float32') -> str:
        k = real_dtype if self.kind == 'real' else self.kind
        return {
            'float32': 'float',
            'float64': 'double',
            'int32': 'int32_t',
            'uint32': 'uint32_t',
            'bool': 'bool',
        }[k]

    def torch_dtype(self, real_dtype: str = 'float32') -> torch.dtype:
        k = real_dtype if self.kind == 'real' else self.kind
        return {
            'float32': torch.float32,
            'float64': torch.float64,
            'int32': torch.int32,
            'uint32': torch.uint32,
            'bool': torch.bool,
        }[k]

    def ctypes_value(self, value: Any, real_dtype: str = 'float32') -> Any:
        if isinstance(value, _ScalarHostValue):
            value = value.value
        elif isinstance(value, torch.Tensor):
            if value.numel() != 1:
                raise ValueError(f'Expected 1-element scalar tensor for {self.kind}, got shape {tuple(value.shape)}')
            value = value.item()
        k = real_dtype if self.kind == 'real' else self.kind
        if k == 'float32':
            return ctypes.c_float(float(value))
        if k == 'float64':
            return ctypes.c_double(float(value))
        if k == 'int32':
            return ctypes.c_int32(int(value))
        if k == 'uint32':
            return ctypes.c_uint32(int(value) & 0xFFFFFFFF)
        if k == 'bool':
            return ctypes.c_bool(bool(value))
        raise TypeError(f'Unsupported scalar kind: {k}')

    def cache_key(self) -> tuple:
        return ('scalar', self.kind)


@dataclass(frozen=True)
class VectorType(WarpType):
    dim: int  # 2, 3, or 4
    precision: str | None = None  # None -> polymorphic real_t, else 'float32' / 'float64'

    @property
    def name(self) -> str:  # type: ignore[override]
        return f'vec{self.dim}' if self.precision is None else f'vec{self.dim}_{self.precision}'

    @property
    def is_float_based(self) -> bool:
        return True

    @property
    def is_polymorphic_float(self) -> bool:
        return self.precision is None

    @property
    def elem_shape(self) -> tuple[int, ...]:
        return (self.dim,)

    def cuda_type(self, real_dtype: str = 'float32') -> str:
        return f'fg_vec{self.dim}'

    def torch_dtype(self, real_dtype: str = 'float32') -> torch.dtype:
        p = self.precision or real_dtype
        return torch.float64 if p == 'float64' else torch.float32

    def cache_key(self) -> tuple:
        return ('vec', self.dim, self.precision)


@dataclass(frozen=True)
class MatrixType(WarpType):
    rows: int = 3
    cols: int = 3
    precision: str | None = None

    @property
    def name(self) -> str:  # type: ignore[override]
        return f'mat{self.rows}{self.cols}'

    @property
    def is_float_based(self) -> bool:
        return True

    @property
    def is_polymorphic_float(self) -> bool:
        return self.precision is None

    @property
    def elem_shape(self) -> tuple[int, ...]:
        return (self.rows, self.cols)

    def cuda_type(self, real_dtype: str = 'float32') -> str:
        return f'fg_mat{self.rows}{self.cols}'

    def torch_dtype(self, real_dtype: str = 'float32') -> torch.dtype:
        p = self.precision or real_dtype
        return torch.float64 if p == 'float64' else torch.float32

    def cache_key(self) -> tuple:
        return ('mat', self.rows, self.cols, self.precision)


@dataclass(frozen=True)
class QuatType(WarpType):
    precision: str | None = None

    @property
    def name(self) -> str:  # type: ignore[override]
        return 'quat'

    @property
    def is_float_based(self) -> bool:
        return True

    @property
    def is_polymorphic_float(self) -> bool:
        return self.precision is None

    @property
    def elem_shape(self) -> tuple[int, ...]:
        return (4,)

    def cuda_type(self, real_dtype: str = 'float32') -> str:
        return 'fg_quat'

    def torch_dtype(self, real_dtype: str = 'float32') -> torch.dtype:
        p = self.precision or real_dtype
        return torch.float64 if p == 'float64' else torch.float32

    def cache_key(self) -> tuple:
        return ('quat', self.precision)


@dataclass(frozen=True)
class TransformType(WarpType):
    precision: str | None = None

    @property
    def name(self) -> str:  # type: ignore[override]
        return 'transform'

    @property
    def is_float_based(self) -> bool:
        return True

    @property
    def is_polymorphic_float(self) -> bool:
        return self.precision is None

    @property
    def elem_shape(self) -> tuple[int, ...]:
        return (7,)

    def cuda_type(self, real_dtype: str = 'float32') -> str:
        return 'fg_transform'

    def torch_dtype(self, real_dtype: str = 'float32') -> torch.dtype:
        p = self.precision or real_dtype
        return torch.float64 if p == 'float64' else torch.float32

    def cache_key(self) -> tuple:
        return ('transform', self.precision)


@dataclass(frozen=True)
class ArrayType(WarpType):
    ndim: int
    dtype: WarpType

    def __post_init__(self) -> None:
        if self.ndim not in (1, 2, 3):
            raise ValueError(f'ArrayType supports ndim in (1, 2, 3), got {self.ndim}')
        if isinstance(self.dtype, ArrayType):
            raise TypeError('Nested ArrayType is not supported')

    @property
    def name(self) -> str:  # type: ignore[override]
        return f'array{self.ndim}d({self.dtype.name})'

    @property
    def is_float_based(self) -> bool:
        return self.dtype.is_float_based

    @property
    def is_polymorphic_float(self) -> bool:
        return self.dtype.is_polymorphic_float

    @property
    def elem_shape(self) -> tuple[int, ...]:
        return self.dtype.elem_shape

    def cuda_type(self, real_dtype: str = 'float32') -> str:
        return f'fg_array{self.ndim}d<{self.dtype.cuda_type(real_dtype)}>'

    def torch_dtype(self, real_dtype: str = 'float32') -> torch.dtype:
        return self.dtype.torch_dtype(real_dtype)

    def cache_key(self) -> tuple:
        return ('array', self.ndim, self.dtype.cache_key())


# Canonical descriptor singletons
FLOAT32 = ScalarType('float32')
FLOAT64 = ScalarType('float64')
REAL_T = ScalarType('real')
INT32 = ScalarType('int32')
UINT32 = ScalarType('uint32')
BOOL_ = ScalarType('bool')

VEC2 = VectorType(2, None)
VEC3 = VectorType(3, None)
VEC4 = VectorType(4, None)
MAT33 = MatrixType(3, 3, None)
QUAT = QuatType(None)
TRANSFORM = TransformType(None)

VEC2F = VectorType(2, 'float32')
VEC2D = VectorType(2, 'float64')
VEC3F = VectorType(3, 'float32')
VEC3D = VectorType(3, 'float64')
VEC4F = VectorType(4, 'float32')
VEC4D = VectorType(4, 'float64')
MAT33F = MatrixType(3, 3, 'float32')
MAT33D = MatrixType(3, 3, 'float64')
QUATF = QuatType('float32')
QUATD = QuatType('float64')
TRANSFORMF = TransformType('float32')
TRANSFORMD = TransformType('float64')


# ---------------------------------------------------------------------------
# Host Value Objects & Callable Type Symbols
# ---------------------------------------------------------------------------
class _ScalarHostValue:
    __slots__ = ('warp_type', 'value')

    def __init__(self, warp_type: ScalarType, value: Any) -> None:
        self.warp_type = warp_type
        self.value = value

    def __float__(self) -> float:
        return float(self.value)

    def __int__(self) -> int:
        return int(self.value)

    def __bool__(self) -> bool:
        return bool(self.value)

    def __repr__(self) -> str:
        return f'{self.warp_type.kind}({self.value!r})'


class _CompositeHostValue:
    __slots__ = ('warp_type', 'values')

    def __init__(self, warp_type: WarpType, values: tuple[float, ...]) -> None:
        self.warp_type = warp_type
        self.values = tuple(float(v) for v in values)

    def flat_values(self) -> tuple[float, ...]:
        return self.values

    def to_tensor(self, *, device: str | torch.device = 'cuda', dtype: torch.dtype | None = None) -> torch.Tensor:
        dt = dtype or self.warp_type.torch_dtype()
        return torch.tensor(self.values, device=device, dtype=dt).reshape(self.warp_type.elem_shape)

    def __repr__(self) -> str:
        return f'{self.warp_type.name}({", ".join(repr(v) for v in self.values)})'


class _TypeSymbol:
    """Dual-purpose symbol: valid Python type annotation AND host value constructor."""

    __slots__ = ('warp_type',)

    def __init__(self, warp_type: WarpType) -> None:
        self.warp_type = warp_type

    def __call__(self, *args: Any) -> Any:
        wt = self.warp_type
        if isinstance(wt, ScalarType):
            if len(args) == 0:
                return _ScalarHostValue(wt, False if wt.is_bool else (0 if wt.is_integer else 0.0))
            if len(args) == 1:
                return _ScalarHostValue(wt, args[0])
            raise TypeError(f'{wt.kind}() takes at most 1 argument, got {len(args)}')
        if isinstance(wt, VectorType):
            if len(args) == 0:
                return _CompositeHostValue(wt, (0.0,) * wt.dim)
            if len(args) == 1:
                a = args[0]
                if isinstance(a, (tuple, list)):
                    if len(a) != wt.dim:
                        raise ValueError(f'{wt.name}() expects {wt.dim} elements, got {len(a)}')
                    return _CompositeHostValue(wt, tuple(float(v) for v in a))
                return _CompositeHostValue(wt, (float(a),) * wt.dim)
            if len(args) == wt.dim:
                return _CompositeHostValue(wt, tuple(float(v) for v in args))
            raise TypeError(f'{wt.name}() expects 0, 1, or {wt.dim} args, got {len(args)}')
        if isinstance(wt, QuatType):
            if len(args) == 0:
                return _CompositeHostValue(wt, (0.0, 0.0, 0.0, 1.0))
            if len(args) == 1 and isinstance(args[0], (tuple, list)) and len(args[0]) == 4:
                return _CompositeHostValue(wt, tuple(float(v) for v in args[0]))
            if len(args) == 4:
                return _CompositeHostValue(wt, tuple(float(v) for v in args))
            raise TypeError(f'quat() expects 0 or 4 args (x, y, z, w), got {len(args)}')
        if isinstance(wt, MatrixType):
            if len(args) == 0:
                return _CompositeHostValue(wt, (0.0,) * 9)
            if len(args) == 1:
                a = args[0]
                if isinstance(a, (tuple, list)) and len(a) == 9:
                    return _CompositeHostValue(wt, tuple(float(v) for v in a))
                s = float(a)
                return _CompositeHostValue(wt, (s, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, s))
            if len(args) == 9:
                return _CompositeHostValue(wt, tuple(float(v) for v in args))
            raise TypeError(f'mat33() expects 0, 1, or 9 args, got {len(args)}')
        if isinstance(wt, TransformType):
            if len(args) == 0:
                return _CompositeHostValue(wt, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))
            if len(args) == 2:
                p, q = args
                pv = p.values if isinstance(p, _CompositeHostValue) else tuple(float(v) for v in p)
                qv = q.values if isinstance(q, _CompositeHostValue) else tuple(float(v) for v in q)
                if len(pv) != 3 or len(qv) != 4:
                    raise ValueError('transform(p, q) expects 3-vector p and 4-element quat q')
                return _CompositeHostValue(wt, (*pv, *qv))
            if len(args) == 7:
                return _CompositeHostValue(wt, tuple(float(v) for v in args))
            raise TypeError(f'transform() expects 0, 2 (p, q), or 7 args, got {len(args)}')
        raise TypeError(f'Cannot construct host value for {wt}')

    def __repr__(self) -> str:
        return self.warp_type.name

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _TypeSymbol):
            return self.warp_type == other.warp_type
        if isinstance(other, WarpType):
            return self.warp_type == other
        return False

    def __hash__(self) -> int:
        return hash(self.warp_type)


# Public symbols exported for both annotations and host construction
float32 = _TypeSymbol(FLOAT32)
float64 = _TypeSymbol(FLOAT64)
real_t = _TypeSymbol(REAL_T)
int32 = _TypeSymbol(INT32)
uint32 = _TypeSymbol(UINT32)
bool_ = _TypeSymbol(BOOL_)

vec2 = _TypeSymbol(VEC2)
vec3 = _TypeSymbol(VEC3)
vec4 = _TypeSymbol(VEC4)
mat33 = _TypeSymbol(MAT33)
quat = _TypeSymbol(QUAT)
transform = _TypeSymbol(TRANSFORM)

vec2f = _TypeSymbol(VEC2F)
vec2d = _TypeSymbol(VEC2D)
vec3f = _TypeSymbol(VEC3F)
vec3d = _TypeSymbol(VEC3D)
vec4f = _TypeSymbol(VEC4F)
vec4d = _TypeSymbol(VEC4D)
mat33f = _TypeSymbol(MAT33F)
mat33d = _TypeSymbol(MAT33D)
quatf = _TypeSymbol(QUATF)
quatd = _TypeSymbol(QUATD)
transformf = _TypeSymbol(TRANSFORMF)
transformd = _TypeSymbol(TRANSFORMD)


def array1d(dtype: Any) -> ArrayType:
    """Type annotation for a contiguous 1D GPU array of ``dtype``."""
    return ArrayType(1, resolve_type(dtype))


def array2d(dtype: Any) -> ArrayType:
    """Type annotation for a contiguous 2D GPU array of ``dtype``."""
    return ArrayType(2, resolve_type(dtype))


def array3d(dtype: Any) -> ArrayType:
    """Type annotation for a contiguous 3D GPU array of ``dtype``."""
    return ArrayType(3, resolve_type(dtype))


# ---------------------------------------------------------------------------
# Type Resolution & Precision Specialization
# ---------------------------------------------------------------------------
def torch_dtype_to_real_name(dt: torch.dtype | _TypeSymbol | WarpType | str | None) -> str | None:
    if dt is None:
        return None
    if dt in (torch.float32, float32, FLOAT32, 'float32', 'fp32', 'float'):
        return 'float32'
    if dt in (torch.float64, float64, FLOAT64, 'float64', 'fp64', 'double'):
        return 'float64'
    raise ValueError(f'Unsupported floating precision dtype: {dt!r} (expected float32 or float64)')


def real_name_to_torch_dtype(name: str) -> torch.dtype:
    if name == 'float32':
        return torch.float32
    if name == 'float64':
        return torch.float64
    raise ValueError(f'Unknown real dtype name: {name!r}')


def resolve_type(ann: Any) -> WarpType:
    """Resolve a Python type annotation (or string / torch.dtype / _TypeSymbol) into a ``WarpType``."""
    if isinstance(ann, WarpType):
        return ann
    if isinstance(ann, _TypeSymbol):
        return ann.warp_type
    if ann is float:
        return REAL_T
    if ann is int:
        return INT32
    if ann is bool:
        return BOOL_
    if ann is torch.float32:
        return FLOAT32
    if ann is torch.float64:
        return FLOAT64
    if ann is torch.int32:
        return INT32
    if ann is torch.uint32:
        return UINT32
    if ann is torch.bool:
        return BOOL_
    raise TypeError(f'Unsupported flexgraph.warp type annotation: {ann!r}')


def specialize_type(wt: WarpType, real_dtype: str, *, force_real_precision: bool = False) -> WarpType:
    """Specialize a ``WarpType`` to concrete ``real_dtype`` ('float32' or 'float64')."""
    if isinstance(wt, ScalarType):
        if wt.kind == 'real':
            return FLOAT64 if real_dtype == 'float64' else FLOAT32
        if force_real_precision and wt.kind in ('float32', 'float64'):
            return FLOAT64 if real_dtype == 'float64' else FLOAT32
        return wt
    if isinstance(wt, VectorType):
        prec = real_dtype if (force_real_precision or wt.precision is None) else wt.precision
        return VectorType(wt.dim, prec)
    if isinstance(wt, MatrixType):
        prec = real_dtype if (force_real_precision or wt.precision is None) else wt.precision
        return MatrixType(wt.rows, wt.cols, prec)
    if isinstance(wt, QuatType):
        prec = real_dtype if (force_real_precision or wt.precision is None) else wt.precision
        return QuatType(prec)
    if isinstance(wt, TransformType):
        prec = real_dtype if (force_real_precision or wt.precision is None) else wt.precision
        return TransformType(prec)
    if isinstance(wt, ArrayType):
        return ArrayType(wt.ndim, specialize_type(wt.dtype, real_dtype, force_real_precision=force_real_precision))
    return wt


# ---------------------------------------------------------------------------
# Zero-Copy Contiguous CUDA Array Wrapper (GpuArray)
# ---------------------------------------------------------------------------
class GpuArray:
    """Zero-copy typed wrapper over a contiguous PyTorch CUDA tensor.

    Validates CUDA placement, contiguity, rank, element trailing shape, and dtype
    without ever copying or synchronizing device memory.
    """

    __slots__ = ('tensor', 'dtype', 'ndim', 'requires_grad', 'grad')

    def __init__(
        self,
        tensor: torch.Tensor,
        dtype: Any | None = None,
        *,
        requires_grad: bool = False,
        grad: torch.Tensor | None = None,
    ) -> None:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f'GpuArray requires a torch.Tensor, got {type(tensor).__name__}')
        if not tensor.is_cuda:
            raise ValueError('GpuArray requires a CUDA tensor (zero-copy — CPU tensors are not implicitly copied)')
        if not tensor.is_contiguous():
            raise ValueError('GpuArray requires a contiguous CUDA tensor (call .contiguous() explicitly first)')

        if dtype is None:
            resolved = resolve_type(tensor.dtype)
            elem_ndim = 0
        else:
            resolved = resolve_type(dtype)
            if isinstance(resolved, ArrayType):
                resolved = resolved.dtype
            elem_shape = resolved.elem_shape
            elem_ndim = len(elem_shape)
            if elem_ndim > 0:
                if tensor.ndim <= elem_ndim or tuple(tensor.shape[-elem_ndim:]) != elem_shape:
                    raise ValueError(
                        f'Tensor shape {tuple(tensor.shape)} incompatible with element type '
                        f'{resolved.name} (expected trailing shape {elem_shape})'
                    )
            expected_td = resolved.torch_dtype(
                'float64' if tensor.dtype == torch.float64 else 'float32'
            )
            if resolved.is_polymorphic_float:
                if tensor.dtype not in (torch.float32, torch.float64):
                    raise TypeError(
                        f'Polymorphic float type {resolved.name} requires float32 or float64 tensor, got {tensor.dtype}'
                    )
            elif tensor.dtype != expected_td:
                raise TypeError(f'Tensor dtype {tensor.dtype} does not match declared {resolved.name} ({expected_td})')

        logical_ndim = tensor.ndim - elem_ndim
        if logical_ndim not in (1, 2, 3):
            raise ValueError(f'GpuArray supports 1D/2D/3D logical arrays, got logical_ndim={logical_ndim}')

        self.tensor: torch.Tensor = tensor
        self.dtype: WarpType = resolved
        self.ndim: int = logical_ndim
        self.requires_grad: bool = bool(requires_grad or tensor.requires_grad)
        self.grad: torch.Tensor | None = grad
        if self.requires_grad and self.grad is None and resolved.is_differentiable:
            self.grad = torch.zeros_like(tensor)

    @property
    def shape(self) -> tuple[int, ...]:
        elem_ndim = len(self.dtype.elem_shape)
        return tuple(self.tensor.shape[: self.tensor.ndim - elem_ndim])

    @property
    def device(self) -> torch.device:
        return self.tensor.device

    def data_ptr(self) -> int:
        return int(self.tensor.data_ptr())

    def zero_grad(self) -> None:
        if self.grad is not None:
            self.grad.zero_()

    def torch(self) -> torch.Tensor:
        """Return the underlying PyTorch tensor with zero copy."""
        return self.tensor

    def __repr__(self) -> str:
        return (
            f'GpuArray(shape={self.shape}, dtype={self.dtype.name}, '
            f'torch_dtype={self.tensor.dtype}, requires_grad={self.requires_grad})'
        )


def from_torch(
    tensor: torch.Tensor,
    dtype: Any | None = None,
    *,
    requires_grad: bool = False,
) -> GpuArray:
    """Wrap a contiguous PyTorch CUDA tensor in a zero-copy ``GpuArray``."""
    return GpuArray(tensor, dtype=dtype, requires_grad=requires_grad)


array = from_torch


def zeros(
    shape: int | Sequence[int],
    dtype: Any = float32,
    *,
    device: str | torch.device = 'cuda',
    real_dtype: Any = float32,
    requires_grad: bool = False,
) -> GpuArray:
    """Allocate a zero-initialized contiguous CUDA ``GpuArray``."""
    s = (int(shape),) if isinstance(shape, int) else tuple(int(d) for d in shape)
    wt = resolve_type(dtype)
    if isinstance(wt, ArrayType):
        wt = wt.dtype
    rn = torch_dtype_to_real_name(real_dtype) or 'float32'
    t = torch.zeros((*s, *wt.elem_shape), device=device, dtype=wt.torch_dtype(rn))
    return GpuArray(t, dtype=wt, requires_grad=requires_grad)


def empty(
    shape: int | Sequence[int],
    dtype: Any = float32,
    *,
    device: str | torch.device = 'cuda',
    real_dtype: Any = float32,
    requires_grad: bool = False,
) -> GpuArray:
    """Allocate an uninitialized contiguous CUDA ``GpuArray``."""
    s = (int(shape),) if isinstance(shape, int) else tuple(int(d) for d in shape)
    wt = resolve_type(dtype)
    if isinstance(wt, ArrayType):
        wt = wt.dtype
    rn = torch_dtype_to_real_name(real_dtype) or 'float32'
    t = torch.empty((*s, *wt.elem_shape), device=device, dtype=wt.torch_dtype(rn))
    return GpuArray(t, dtype=wt, requires_grad=requires_grad)


# ---------------------------------------------------------------------------
# Device Built-in Op Stubs (Parsed by AST Compiler; Not Executed on Host)
# ---------------------------------------------------------------------------
def _device_only(op_name: str) -> Any:
    def _stub(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(
            f'flexgraph.warp.{op_name}() is a GPU device built-in and may only be called inside '
            f'@fg_kernel or @fg_func functions.'
        )

    _stub.__name__ = op_name
    _stub._fg_builtin_name = op_name  # type: ignore[attr-defined]
    return _stub


tid = _device_only('tid')
block_dim = _device_only('block_dim')
thread_idx = _device_only('thread_idx')
block_idx = _device_only('block_idx')

dot = _device_only('dot')
cross = _device_only('cross')
length = _device_only('length')
length_sq = _device_only('length_sq')
normalize = _device_only('normalize')

clamp = _device_only('clamp')
min = _device_only('min')  # noqa: A001
max = _device_only('max')  # noqa: A001
abs = _device_only('abs')  # noqa: A001
sign = _device_only('sign')
sqrt = _device_only('sqrt')
sin = _device_only('sin')
cos = _device_only('cos')
tan = _device_only('tan')
asin = _device_only('asin')
acos = _device_only('acos')
atan2 = _device_only('atan2')
exp = _device_only('exp')
log = _device_only('log')
tanh = _device_only('tanh')
pow = _device_only('pow')  # noqa: A001
floor = _device_only('floor')
ceil = _device_only('ceil')
select = _device_only('select')
where = _device_only('where')

quat_identity = _device_only('quat_identity')
quat_rotate = _device_only('quat_rotate')
quat_rotate_inv = _device_only('quat_rotate_inv')
quat_mul = _device_only('quat_mul')
quat_conj = _device_only('quat_conj')
quat_from_axis_angle = _device_only('quat_from_axis_angle')
quat_to_mat33 = _device_only('quat_to_mat33')

mat33_identity = _device_only('mat33_identity')
mat33_mul = _device_only('mat33_mul')
mat33_mul_vec = _device_only('mat33_mul_vec')
mat33_transpose = _device_only('mat33_transpose')
mat33_det = _device_only('mat33_det')
mat33_inv = _device_only('mat33_inv')

transform_identity = _device_only('transform_identity')
transform_point = _device_only('transform_point')
transform_vector = _device_only('transform_vector')
transform_mul = _device_only('transform_mul')
transform_inverse = _device_only('transform_inverse')

atomic_add = _device_only('atomic_add')
