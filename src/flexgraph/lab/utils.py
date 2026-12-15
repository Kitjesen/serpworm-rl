"""Configuration utilities, Omniverse-free ``AppLauncher``, and SE(3)/SO(3) helpers for ``flexgraph.lab``."""
from __future__ import annotations

import argparse
import copy
import dataclasses
from enum import Enum
from pathlib import Path
from typing import Any, Callable, TypeVar, overload
import typing

import torch

from flexgraph.math3d import quat_conj, quat_mul, quat_rotate, unit

__all__ = [
    'AppLauncher',
    'MISSING',
    'configclass',
    'is_missing',
    'quat_conjugate_wxyz',
    'quat_mul_wxyz',
    'quat_rotate_inverse_wxyz',
    'quat_rotate_wxyz',
    'quat_wxyz_to_xyzw',
    'quat_xyzw_to_wxyz',
    'resolve_device',
    'resolve_dtype',
    'yaw_quat_wxyz',
]

_T = TypeVar('_T')


class _MissingType:
    """Deepcopy-safe sentinel representing an unpopulated required ``@configclass`` field."""

    _instance: '_MissingType | None' = None

    def __new__(cls) -> '_MissingType':
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return 'MISSING'

    def __bool__(self) -> bool:
        return False

    def __copy__(self) -> '_MissingType':
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> '_MissingType':
        return self


MISSING: Any = _MissingType()


def is_missing(value: Any) -> bool:
    """Return True if ``value`` is ``MISSING`` or ``dataclasses.MISSING``."""
    return (value is MISSING) or (value is dataclasses.MISSING)


def _return_missing() -> Any:
    return MISSING


_IMMUTABLE_TYPES = (
    int,
    float,
    str,
    bool,
    bytes,
    type(None),
    Enum,
    torch.dtype,
    torch.device,
)


def _is_immutable_default(val: Any) -> bool:
    if isinstance(val, _IMMUTABLE_TYPES):
        return True
    if isinstance(val, tuple):
        return all(_is_immutable_default(item) for item in val)
    if isinstance(val, frozenset):
        return all(_is_immutable_default(item) for item in val)
    if isinstance(val, type) or callable(val):
        return True
    return False


def _to_plain_value(obj: Any) -> Any:
    if is_missing(obj):
        return 'MISSING'
    if dataclasses.is_dataclass(obj):
        return {f.name: _to_plain_value(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): _to_plain_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain_value(v) for v in obj]
    if isinstance(obj, set):
        return [_to_plain_value(v) for v in sorted(obj, key=repr)]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (torch.dtype, torch.device)):
        return str(obj)
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    return obj


def _wrap_configclass_methods(cls: type[_T]) -> type[_T]:
    if not hasattr(cls, 'to_dict'):
        def to_dict(self: Any) -> dict[str, Any]:
            return {f.name: _to_plain_value(getattr(self, f.name)) for f in dataclasses.fields(self)}

        setattr(cls, 'to_dict', to_dict)

    if not hasattr(cls, 'replace'):
        def replace(self: Any, **changes: Any) -> Any:
            top_changes: dict[str, Any] = {}
            nested: dict[str, dict[str, Any]] = {}
            for key, val in changes.items():
                if '.' in key:
                    head, tail = key.split('.', 1)
                    nested.setdefault(head, {})[tail] = val
                else:
                    top_changes[key] = val
            for head, sub_changes in nested.items():
                cur = top_changes.get(head, getattr(self, head))
                if hasattr(cur, 'replace'):
                    top_changes[head] = cur.replace(**sub_changes)
                elif dataclasses.is_dataclass(cur):
                    top_changes[head] = dataclasses.replace(cur, **sub_changes)
                else:
                    raise TypeError(f'Cannot apply nested replace on non-configclass field {head!r}')
            return dataclasses.replace(self, **top_changes)

        setattr(cls, 'replace', replace)

    if not hasattr(cls, 'copy'):
        def copy_fn(self: Any) -> Any:
            return copy.deepcopy(self)

        setattr(cls, 'copy', copy_fn)

    if not hasattr(cls, 'validate'):
        def validate(self: Any) -> Any:
            for f in dataclasses.fields(self):
                val = getattr(self, f.name)
                if is_missing(val):
                    raise ValueError(f'{type(self).__name__}.{f.name} is MISSING and must be specified')
                if hasattr(val, 'validate') and dataclasses.is_dataclass(val):
                    val.validate()
                elif isinstance(val, dict):
                    for k, v in val.items():
                        if is_missing(v):
                            raise ValueError(f'{type(self).__name__}.{f.name}[{k!r}] is MISSING')
                        if hasattr(v, 'validate') and dataclasses.is_dataclass(v):
                            v.validate()
            return self

        setattr(cls, 'validate', validate)

    if not hasattr(cls, 'from_dict'):
        @classmethod
        def from_dict(klass: type[Any], data: dict[str, Any]) -> Any:
            kwargs: dict[str, Any] = {}
            field_map = {f.name: f for f in dataclasses.fields(klass)}
            for k, v in data.items():
                if k not in field_map:
                    continue
                cur_default = getattr(klass, k, MISSING)
                if isinstance(v, dict) and dataclasses.is_dataclass(cur_default):
                    kwargs[k] = type(cur_default).from_dict(v)
                else:
                    kwargs[k] = v
            return klass(**kwargs)

        setattr(cls, 'from_dict', from_dict)

    setattr(cls, '__is_configclass__', True)
    return cls


def _process_configclass(cls: type[_T], **dc_kwargs: Any) -> type[_T]:
    # Collect inherited field annotations so unannotated subclass overrides work seamlessly.
    inherited_ann: dict[str, Any] = {}
    for base in reversed(cls.__mro__[1:]):
        inherited_ann.update(getattr(base, '__annotations__', {}))
        for fname, fobj in getattr(base, '__dataclass_fields__', {}).items():
            inherited_ann.setdefault(fname, fobj.type)

    own_ann = dict(cls.__dict__.get('__annotations__', {}))
    for name, val in list(cls.__dict__.items()):
        if name.startswith('_') or isinstance(val, (staticmethod, classmethod, property)):
            continue
        if isinstance(val, type) or (callable(val) and not dataclasses.is_dataclass(val)):
            continue

        if name not in own_ann:
            if name in inherited_ann:
                own_ann[name] = inherited_ann[name]
            elif dataclasses.is_dataclass(val) or isinstance(val, (list, dict, set, dataclasses.Field)) or is_missing(val):
                own_ann[name] = Any if is_missing(val) else type(val)

        if name in own_ann:
            if isinstance(val, dataclasses.Field):
                continue
            if is_missing(val):
                setattr(cls, name, dataclasses.field(default_factory=_return_missing))
            elif not _is_immutable_default(val):
                setattr(cls, name, dataclasses.field(default_factory=lambda _v=copy.deepcopy(val): copy.deepcopy(_v)))

    cls.__annotations__ = own_ann
    dc_cls = dataclasses.dataclass(**dc_kwargs)(cls)
    return _wrap_configclass_methods(dc_cls)


@overload
def configclass(cls: type[_T]) -> type[_T]: ...


@overload
def configclass(
    cls: None = None,
    *,
    init: bool = True,
    repr: bool = True,
    eq: bool = True,
    order: bool = False,
    unsafe_hash: bool = False,
    frozen: bool = False,
    kw_only: bool = False,
) -> Callable[[type[_T]], type[_T]]: ...


@(getattr(typing, 'dataclass_transform', lambda **_: (lambda fn: fn))(
    kw_only_default=False,
    field_specifiers=(dataclasses.field, dataclasses.Field),
))
def configclass(cls: type[_T] | None = None, **kwargs: Any) -> Any:
    """IsaacLab-compatible ``@configclass`` decorator with automatic mutable default deepcopying."""
    if cls is not None:
        return _process_configclass(cls)

    def _decorator(target: type[_T]) -> type[_T]:
        return _process_configclass(target, **kwargs)

    return _decorator


class _NoOpSimulationApp:
    """Lightweight no-op stand-in for Omniverse ``SimulationApp``."""

    def __init__(self, headless: bool = True, device: str = 'cuda') -> None:
        self.headless = bool(headless)
        self.device = str(device)
        self._running = True

    def is_running(self) -> bool:
        return self._running

    def update(self) -> None:
        return None

    def close(self) -> None:
        self._running = False


class AppLauncher:
    """Headless Omniverse-free ``AppLauncher`` drop-in for ``flexgraph.lab``."""

    def __init__(
        self,
        launcher_args: argparse.Namespace | dict[str, Any] | None = None,
        *,
        headless: bool = True,
        device: str | None = None,
        physics_dtype: str = 'float32',
        **kwargs: Any,
    ) -> None:
        if isinstance(launcher_args, argparse.Namespace):
            arg_dict = vars(launcher_args)
        elif isinstance(launcher_args, dict):
            arg_dict = dict(launcher_args)
        else:
            arg_dict = {}

        self.headless: bool = bool(arg_dict.get('headless', headless))
        raw_dev = arg_dict.get('device', device)
        if raw_dev is None:
            raw_dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device: str = str(raw_dev)
        self.physics_dtype: str = str(arg_dict.get('physics_dtype', physics_dtype))
        self.extra_args: dict[str, Any] = {**arg_dict, **kwargs}
        self.app = _NoOpSimulationApp(headless=self.headless, device=self.device)

    @staticmethod
    def add_app_launcher_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
        """Register standard ``--headless``, ``--device``, and ``--physics-dtype`` CLI flags."""
        existing = {opt for action in parser._actions for opt in action.option_strings}
        if '--headless' not in existing:
            parser.add_argument('--headless', action='store_true', default=True, help='Run without GUI window.')
        if '--device' not in existing:
            parser.add_argument('--device', type=str, default=None, help='Compute device (cuda or cpu).')
        if '--physics-dtype' not in existing:
            parser.add_argument(
                '--physics-dtype',
                type=str,
                default='float32',
                choices=('float32', 'float64'),
                help='Physics precision (float32 or float64).',
            )
        return parser


# ---------------------------------------------------------------------------
# Device / Dtype & Quaternion Convention Helpers
# (FlexGraph native = [x, y, z, w]; IsaacLab standard = [w, x, y, z])
# ---------------------------------------------------------------------------
def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve requested device, falling back to CPU when CUDA is unavailable."""
    if device is None or str(device) == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dev = torch.device(device)
    if dev.type == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return dev


def resolve_dtype(physics_dtype: str | torch.dtype = 'float32') -> torch.dtype:
    """Convert ``'float32' | 'float64' | torch.dtype`` into a PyTorch floating dtype."""
    if isinstance(physics_dtype, torch.dtype):
        return physics_dtype
    norm = str(physics_dtype).lower().strip()
    if norm in ('float64', 'fp64', 'double', 'torch.float64'):
        return torch.float64
    if norm in ('float32', 'fp32', 'float', 'single', 'torch.float32'):
        return torch.float32
    raise ValueError(f'Unsupported physics_dtype: {physics_dtype!r}')


def quat_xyzw_to_wxyz(q_xyzw: torch.Tensor) -> torch.Tensor:
    """Convert FlexGraph ``[..., 4] (x, y, z, w)`` quaternion to IsaacLab ``(w, x, y, z)``."""
    return torch.cat((q_xyzw[..., 3:4], q_xyzw[..., :3]), dim=-1)


def quat_wxyz_to_xyzw(q_wxyz: torch.Tensor) -> torch.Tensor:
    """Convert IsaacLab ``[..., 4] (w, x, y, z)`` quaternion to FlexGraph ``(x, y, z, w)``."""
    return torch.cat((q_wxyz[..., 1:4], q_wxyz[..., :1]), dim=-1)


def quat_conjugate_wxyz(q_wxyz: torch.Tensor) -> torch.Tensor:
    """Conjugate of ``(w, x, y, z)`` quaternion."""
    return torch.cat((q_wxyz[..., :1], -q_wxyz[..., 1:4]), dim=-1)


def quat_mul_wxyz(q1_wxyz: torch.Tensor, q2_wxyz: torch.Tensor) -> torch.Tensor:
    """Hamilton product of ``(w, x, y, z)`` quaternions."""
    return quat_xyzw_to_wxyz(quat_mul(quat_wxyz_to_xyzw(q1_wxyz), quat_wxyz_to_xyzw(q2_wxyz)))


def quat_rotate_wxyz(q_wxyz: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector ``v`` by ``(w, x, y, z)`` quaternion."""
    return quat_rotate(quat_wxyz_to_xyzw(q_wxyz), v)


def quat_rotate_inverse_wxyz(q_wxyz: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate 3D vector ``v`` by inverse of ``(w, x, y, z)`` quaternion."""
    return quat_rotate(quat_conj(quat_wxyz_to_xyzw(q_wxyz)), v)


def yaw_quat_wxyz(q_wxyz: torch.Tensor) -> torch.Tensor:
    """Extract pure yaw quaternion ``(w, 0, 0, z)`` from ``(w, x, y, z)`` quaternion."""
    zero = torch.zeros_like(q_wxyz[..., :1])
    raw = torch.cat((q_wxyz[..., 0:1], zero, zero, q_wxyz[..., 3:4]), dim=-1)
    n = torch.linalg.vector_norm(raw, dim=-1, keepdim=True)
    ident = torch.zeros_like(raw)
    ident[..., 0] = 1.0
    return torch.where(n > 1e-9, raw / n.clamp_min(1e-9), ident)
