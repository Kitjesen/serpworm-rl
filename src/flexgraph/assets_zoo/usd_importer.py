"""Zero-Omniverse Pure-Python OpenUSD (``.usda``) Parser, Importer & Round-Trip Exporter.

Parses standard OpenUSD ASCII (``#usda 1.0``) robot & scene files directly into FlexGraph
``AssetBundle`` / ``RigidFlexGraph`` and ``UsdSceneSpec`` / ``WorldBuilder`` without any
``pxr`` / Omniverse runtime dependency.

Supported OpenUSD Prim Types & Schemas
--------------------------------------
* Geometry & Hierarchy: ``Xform``, ``Scope``, ``Mesh`` (``points``, ``faceVertexCounts``,
  ``faceVertexIndices``, ``normals``, ``primvars:st`` UVs), ``Cube``, ``Sphere``, ``Capsule``,
  ``Cylinder``.
* Transforms: ``xformOpOrder``, ``xformOp:translate``, ``xformOp:orient`` (``wxyz``),
  ``xformOp:rotateX/Y/Z``, ``xformOp:rotateXYZ/XZY/YXZ/YZX/ZXY/ZYX`` (deg),
  ``xformOp:scale``, ``xformOp:transform`` (row-vector 4x4), ``!invert!``, ``upAxis`` (Y/Z),
  ``metersPerUnit``.
* Materials & Lights: ``Material`` + ``Shader`` (``UsdPreviewSurface``: ``diffuseColor``,
  ``metallic``, ``roughness``, ``opacity``), ``material:binding``, ``DistantLight``,
  ``SphereLight``, ``DomeLight``, ``RectLight``.
* ``UsdPhysics``: ``UsdPhysicsRigidBodyAPI`` / ``PhysicsRigidBodyAPI``,
  ``UsdPhysicsMassAPI`` / ``PhysicsMassAPI``, ``UsdPhysicsCollisionAPI`` /
  ``PhysicsCollisionAPI``, ``UsdPhysicsArticulationRootAPI`` / ``PhysicsArticulationRootAPI``,
  ``PhysicsRevoluteJoint``, ``PhysicsPrismaticJoint``, ``PhysicsFixedJoint``,
  ``PhysicsDriveAPI`` (``stiffness``, ``damping``, ``maxForce``, ``targetPosition``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np
import torch

from flexgraph.assets_zoo.importers import (
    AssetBundle,
    MeshData,
    convex_hull_vertices,
    fit_bounding_capsule,
    mesh_mass_properties,
)
from flexgraph.collision.shapes import (
    BoxShape,
    CapsuleShape,
    CollisionShape,
    ConvexHullShape,
    CylinderShape,
    SphereShape,
)
from flexgraph.graph import (
    ActuatorMeta,
    ContactSiteSpec,
    JointEdgeSpec,
    MeshColliderSpec,
    RigidBodySpec,
    RigidFlexGraph,
)

__all__ = [
    'UsdLightSpec',
    'UsdMaterialSpec',
    'UsdMeshAsset',
    'UsdPrim',
    'UsdSceneSpec',
    'UsdStage',
    'export_to_usda',
    'load_usda_robot',
    'load_usda_scene',
    'parse_usda',
]

_EYE3 = np.eye(3, dtype=np.float64)
_EYE4 = np.eye(4, dtype=np.float64)


# ============================================================================
# FP64 SO(3)/SE(3) Math Helpers (Internal Quats = xyzw; USD Quats = wxyz)
# ============================================================================

def _clean_f(x: float, eps: float = 1e-12) -> float:
    v = float(x)
    return 0.0 if abs(v) < eps else v


def _clean_tuple(vals: Sequence[float], eps: float = 1e-12) -> tuple[float, ...]:
    return tuple(_clean_f(v, eps) for v in vals)


def _unit(v: np.ndarray, fallback: Sequence[float] = (0.0, 0.0, 1.0)) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-15:
        return np.asarray(fallback, dtype=np.float64)
    return np.asarray(v, dtype=np.float64) / n


def _rot_axis(axis: str, rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    if axis == 'X':
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    if axis == 'Y':
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _quat_wxyz_to_xyzw(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    arr = np.array([x, y, z, w], dtype=np.float64)
    n = float(np.linalg.norm(arr))
    return arr / n if n > 1e-15 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


def _quat_xyzw_to_wxyz(q: Sequence[float]) -> tuple[float, float, float, float]:
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-15:
        return (1.0, 0.0, 0.0, 0.0)
    return (w / n, x / n, y / n, z / n)


def _quat_to_mat(q_xyzw: Sequence[float]) -> np.ndarray:
    x, y, z, w = (float(v) for v in q_xyzw)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-15:
        return _EYE3.copy()
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    m = np.asarray(R, dtype=np.float64)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = np.array([0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s])
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = np.array([(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s])
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = np.array([(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s])
    q = q / max(float(np.linalg.norm(q)), 1e-15)
    return -q if q[3] < 0.0 else q


def _min_rot_z_to(vec: np.ndarray) -> np.ndarray:
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    d = _unit(vec)
    c = float(np.dot(z, d))
    if c > 1.0 - 1e-12:
        return _EYE3.copy()
    if c < -1.0 + 1e-12:
        return _rot_axis('X', math.pi)
    ax = _unit(np.cross(z, d))
    ang = math.acos(max(-1.0, min(1.0, c)))
    K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]], dtype=np.float64)
    return _EYE3 + math.sin(ang) * K + (1.0 - math.cos(ang)) * (K @ K)


def _decompose_mat4(M: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decompose 4x4 affine column-vector transform into ``(pos, R_ortho, scale)``."""
    pos = M[:3, 3].astype(np.float64).copy()
    A = M[:3, :3].astype(np.float64)
    sx = float(np.linalg.norm(A[:, 0]))
    sy = float(np.linalg.norm(A[:, 1]))
    sz = float(np.linalg.norm(A[:, 2]))
    scale = np.array([sx if sx > 1e-12 else 1.0, sy if sy > 1e-12 else 1.0, sz if sz > 1e-12 else 1.0])
    R = np.column_stack((A[:, 0] / scale[0], A[:, 1] / scale[1], A[:, 2] / scale[2]))
    if float(np.linalg.det(R)) < 0.0:
        scale[0] = -scale[0]
        R[:, 0] = -R[:, 0]
    # Polar re-orthogonalization via SVD for clean SO(3)
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if float(np.linalg.det(R)) < 0.0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return pos, R, scale


def _axis_token_to_vec(tok: str) -> np.ndarray:
    t = str(tok).strip().upper().strip('"\'')
    if t == 'X':
        return np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if t == 'Y':
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _axis_align_z_to_token(axis_tok: str) -> np.ndarray:
    t = str(axis_tok).strip().upper().strip('"\'')
    if t == 'X':
        return _rot_axis('Y', 0.5 * math.pi)
    if t == 'Y':
        return _rot_axis('X', -0.5 * math.pi)
    return _EYE3.copy()


def _sanitize_usd_ident(name: str, fallback: str = 'prim') -> str:
    clean = re.sub(r'[^A-Za-z0-9_]', '_', str(name or fallback))
    if not clean or clean[0].isdigit():
        clean = f'_{clean}'
    return clean


# ============================================================================
# OpenUSD AST Dataclasses
# ============================================================================

@dataclass
class UsdPrim:
    """Single prim node in a parsed OpenUSD ASCII stage."""

    specifier: str  # 'def' | 'over' | 'class'
    type_name: str  # e.g. 'Xform', 'Mesh', 'Cube', 'PhysicsRevoluteJoint', ''
    name: str
    path: str
    metadata: dict[str, Any] = field(default_factory=dict)
    properties: dict[str, Any] = field(default_factory=dict)
    prop_metadata: dict[str, dict[str, Any]] = field(default_factory=dict)
    children: list['UsdPrim'] = field(default_factory=list)
    parent: 'UsdPrim | None' = field(default=None, repr=False)

    @property
    def api_schemas(self) -> set[str]:
        raw = self.metadata.get('apiSchemas', ())
        if isinstance(raw, str):
            return {raw}
        return {str(x) for x in raw}

    def has_api(self, *names: str) -> bool:
        schemas = self.api_schemas
        for n in names:
            if n in schemas or any(s.startswith(f'{n}:') for s in schemas):
                return True
        return False

    def get_prop(self, *names: str, default: Any = None) -> Any:
        for n in names:
            if n in self.properties:
                return self.properties[n]
        return default

    def walk(self) -> list['UsdPrim']:
        out = [self]
        for ch in self.children:
            out.extend(ch.walk())
        return out


@dataclass
class UsdStage:
    """Parsed OpenUSD ASCII stage root."""

    metadata: dict[str, Any] = field(default_factory=dict)
    root_prims: list[UsdPrim] = field(default_factory=list)
    prims_by_path: dict[str, UsdPrim] = field(default_factory=dict)

    @property
    def up_axis(self) -> str:
        return str(self.metadata.get('upAxis', 'Z')).upper()

    @property
    def meters_per_unit(self) -> float:
        return float(self.metadata.get('metersPerUnit', 1.0))

    @property
    def default_prim(self) -> str:
        return str(self.metadata.get('defaultPrim', ''))

    def get_prim(self, path: str) -> UsdPrim | None:
        return self.prims_by_path.get(path)

    def all_prims(self) -> list[UsdPrim]:
        out: list[UsdPrim] = []
        for r in self.root_prims:
            out.extend(r.walk())
        return out


# ============================================================================
# Pure-Python Recursive-Descent OpenUSD ASCII (`.usda`) Lexer & Parser
# ============================================================================

_TOKEN_RE = re.compile(
    r'''
    (?P<WS>\s+)
    | (?P<COMMENT>\#[^\n]*)
    | (?P<TRIPLE_STR>"""(?:\\.|[^\\])*?"""|\'\'\'(?:\\.|[^\\])*?\'\'\')
    | (?P<STRING>"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')
    | (?P<ASSET>@@(?:[^@]|@(?!@))*@@|@[^@\n]*@)
    | (?P<PATH><[^>]*>)
    | (?P<NUMBER>[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)
    | (?P<IDENT>[A-Za-z_!][A-Za-z0-9_:.!\-]*)
    | (?P<PUNCT>[{}\[\]()=,;])
    ''',
    re.VERBOSE | re.DOTALL,
)

_MODIFIER_KEYWORDS = frozenset({'prepend', 'append', 'delete', 'add', 'reorder', 'custom', 'uniform', 'varying'})
_SPECIFIERS = frozenset({'def', 'over', 'class'})


@dataclass(slots=True)
class _Tok:
    kind: str
    val: str
    pos: int


def _tokenize_usda(text: str) -> list[_Tok]:
    tokens: list[_Tok] = []
    pos = 0
    n = len(text)
    while pos < n:
        m = _TOKEN_RE.match(text, pos)
        if m is None:
            snippet = text[pos : pos + 32].replace('\n', '\\n')
            raise SyntaxError(f'Unexpected character in .usda at offset {pos}: {snippet!r}')
        kind = m.lastgroup
        assert kind is not None
        val = m.group(0)
        pos = m.end()
        if kind in ('WS', 'COMMENT'):
            continue
        if kind == 'IDENT' and val == 'rel':
            tokens.append(_Tok('IDENT', val, m.start()))
        else:
            tokens.append(_Tok(kind, val, m.start()))
    return tokens


def _unquote(tok: _Tok) -> str:
    s = tok.val
    if tok.kind == 'TRIPLE_STR':
        return s[3:-3]
    if tok.kind == 'STRING':
        return bytes(s[1:-1], 'utf-8').decode('unicode_escape')
    if tok.kind == 'ASSET':
        return s[2:-2] if s.startswith('@@') else s[1:-1]
    if tok.kind == 'PATH':
        return s[1:-1].strip()
    return s


class _UsdaParser:
    """Recursive-descent parser for OpenUSD ASCII (``.usda``)."""

    def __init__(self, tokens: list[_Tok]) -> None:
        self.toks = tokens
        self.i = 0
        self.n = len(tokens)

    def _peek(self, off: int = 0) -> _Tok | None:
        j = self.i + off
        return self.toks[j] if j < self.n else None

    def _next(self) -> _Tok:
        if self.i >= self.n:
            raise SyntaxError('Unexpected EOF while parsing .usda')
        t = self.toks[self.i]
        self.i += 1
        return t

    def _match_punct(self, ch: str) -> bool:
        t = self._peek()
        if t is not None and t.kind == 'PUNCT' and t.val == ch:
            self.i += 1
            return True
        return False

    def _expect_punct(self, ch: str) -> None:
        t = self._next()
        if not (t.kind == 'PUNCT' and t.val == ch):
            raise SyntaxError(f'Expected {ch!r} at offset {t.pos}, got {t.val!r}')

    def parse_stage(self) -> UsdStage:
        stage = UsdStage()
        if self._peek() is not None and self._peek().kind == 'PUNCT' and self._peek().val == '(':  # type: ignore[union-attr]
            stage.metadata = self._parse_metadata_block()
        while self.i < self.n:
            t = self._peek()
            assert t is not None
            if t.kind == 'IDENT' and t.val in _SPECIFIERS:
                prim = self._parse_prim(parent_path='', parent=None)
                stage.root_prims.append(prim)
            else:
                # Skip stray top-level punctuation/statement gracefully
                self._next()
        for r in stage.root_prims:
            for p in r.walk():
                stage.prims_by_path[p.path] = p
        return stage

    def _parse_metadata_block(self) -> dict[str, Any]:
        self._expect_punct('(')
        meta: dict[str, Any] = {}
        while self.i < self.n:
            if self._match_punct(')'):
                break
            if self._match_punct(';') or self._match_punct(','):
                continue
            t = self._peek()
            assert t is not None
            # Standalone docstring inside (...)
            if t.kind in ('STRING', 'TRIPLE_STR'):
                meta['doc'] = _unquote(self._next())
                continue
            # List-op modifiers: prepend/append/add/delete/reorder
            op = None
            if t.kind == 'IDENT' and t.val in _MODIFIER_KEYWORDS:
                op = self._next().val
                t = self._peek()
                if t is None:
                    break
            key = _unquote(self._next()) if t.kind in ('STRING', 'IDENT') else self._next().val
            if self._match_punct('='):
                val = self._parse_value()
                if op in ('prepend', 'append', 'add') and key in meta and isinstance(meta[key], list) and isinstance(val, list):
                    meta[key] = (val + meta[key]) if op == 'prepend' else (meta[key] + val)
                else:
                    meta[key] = val
            else:
                meta[key] = True
        return meta

    def _parse_prim(self, parent_path: str, parent: UsdPrim | None) -> UsdPrim:
        spec = self._next().val
        t1 = self._peek()
        assert t1 is not None
        if t1.kind in ('STRING', 'TRIPLE_STR'):
            type_name = ''
            name = _unquote(self._next())
        else:
            type_name = self._next().val
            name_tok = self._next()
            name = _unquote(name_tok)

        path = f'{parent_path}/{name}' if parent_path else f'/{name}'
        meta: dict[str, Any] = {}
        if self._peek() is not None and self._peek().kind == 'PUNCT' and self._peek().val == '(':  # type: ignore[union-attr]
            meta = self._parse_metadata_block()

        prim = UsdPrim(
            specifier=spec,
            type_name=type_name,
            name=name,
            path=path,
            metadata=meta,
            parent=parent,
        )

        if self._match_punct('{'):
            while self.i < self.n:
                if self._match_punct('}'):
                    break
                if self._match_punct(';'):
                    continue
                cur = self._peek()
                assert cur is not None
                if cur.kind == 'IDENT' and cur.val in _SPECIFIERS:
                    ch = self._parse_prim(parent_path=path, parent=prim)
                    prim.children.append(ch)
                elif cur.kind == 'IDENT' and cur.val == 'variantSet':
                    # Skip variantSet blocks gracefully
                    self._next()
                    if self._peek() is not None:
                        self._next()
                    if self._match_punct('='):
                        self._skip_balanced('{', '}')
                else:
                    self._parse_property(prim)
        return prim

    def _skip_balanced(self, open_ch: str, close_ch: str) -> None:
        if not self._match_punct(open_ch):
            return
        depth = 1
        while self.i < self.n and depth > 0:
            t = self._next()
            if t.kind == 'PUNCT':
                if t.val == open_ch:
                    depth += 1
                elif t.val == close_ch:
                    depth -= 1

    def _parse_property(self, prim: UsdPrim) -> None:
        # Collect leading modifiers + type + property name up to '=', '(', ';', or '}'
        op: str | None = None
        parts: list[str] = []
        while self.i < self.n:
            t = self._peek()
            assert t is not None
            if t.kind == 'PUNCT' and t.val in ('=', '(', ';', '}'):
                break
            if t.kind == 'PUNCT' and t.val == '[':
                # Array type suffix `[]` right after type identifier (e.g. `point3f[]`)
                self._next()
                self._match_punct(']')
                if parts:
                    parts[-1] += '[]'
                continue
            tok = self._next()
            if not parts and tok.kind == 'IDENT' and tok.val in _MODIFIER_KEYWORDS:
                if tok.val in ('prepend', 'append', 'add', 'delete', 'reorder'):
                    op = tok.val
                continue
            if tok.kind == 'IDENT' and tok.val in ('uniform', 'custom', 'varying'):
                continue
            parts.append(_unquote(tok) if tok.kind in ('STRING', 'PATH') else tok.val)

        if not parts:
            # Consume stray token to prevent infinite loop
            if self.i < self.n and not (self._peek().kind == 'PUNCT' and self._peek().val == '}'):  # type: ignore[union-attr]
                self._next()
            return

        # Property name is the last token (e.g. `float3 xformOp:translate` -> `xformOp:translate`,
        # `rel physics:body0` -> `physics:body0`, `float inputs:roughness.connect` -> `inputs:roughness.connect`)
        prop_name = parts[-1]
        # Handle `.timeSamples` suffix
        is_time_samples = prop_name.endswith('.timeSamples')
        if is_time_samples:
            prop_name = prop_name[: -len('.timeSamples')]

        val: Any = None
        if self._match_punct('='):
            if is_time_samples and self._peek() is not None and self._peek().kind == 'PUNCT' and self._peek().val == '{':  # type: ignore[union-attr]
                val = self._parse_time_samples()
            else:
                val = self._parse_value()
        if self._peek() is not None and self._peek().kind == 'PUNCT' and self._peek().val == '(':  # type: ignore[union-attr]
            pmeta = self._parse_metadata_block()
            prim.prop_metadata[prop_name] = pmeta

        if val is not None:
            if op in ('prepend', 'append', 'add') and prop_name in prim.properties and isinstance(prim.properties[prop_name], list) and isinstance(val, list):
                prim.properties[prop_name] = (
                    (val + prim.properties[prop_name]) if op == 'prepend' else (prim.properties[prop_name] + val)
                )
            else:
                prim.properties[prop_name] = val

    def _parse_time_samples(self) -> Any:
        self._expect_punct('{')
        first_val: Any = None
        while self.i < self.n:
            if self._match_punct('}'):
                break
            if self._match_punct(',') or self._match_punct(';'):
                continue
            # time_key : value (lexer may merge `0:` or keep `0` `:` if ident)
            self._next()
            if self._peek() is not None and self._peek().val == ':':  # type: ignore[union-attr]
                self._next()
            v = self._parse_value()
            if first_val is None:
                first_val = v
        return first_val

    def _parse_value(self) -> Any:
        t = self._peek()
        if t is None:
            return None
        if t.kind == 'PUNCT' and t.val == '[':
            return self._parse_list()
        if t.kind == 'PUNCT' and t.val == '(':
            return self._parse_tuple()
        if t.kind == 'PUNCT' and t.val == '{':
            return self._parse_dict()
        tok = self._next()
        if tok.kind == 'NUMBER':
            s = tok.val
            if '.' in s or 'e' in s or 'E' in s:
                return float(s)
            return int(s)
        if tok.kind in ('STRING', 'TRIPLE_STR', 'ASSET', 'PATH'):
            return _unquote(tok)
        if tok.kind == 'IDENT':
            if tok.val == 'true':
                return True
            if tok.val == 'false':
                return False
            if tok.val == 'None':
                return None
            if tok.val in ('inf', '+inf'):
                return float('inf')
            if tok.val == '-inf':
                return float('-inf')
            return tok.val
        return tok.val

    def _parse_list(self) -> list[Any]:
        self._expect_punct('[')
        items: list[Any] = []
        while self.i < self.n:
            if self._match_punct(']'):
                break
            if self._match_punct(','):
                continue
            items.append(self._parse_value())
        return items

    def _parse_tuple(self) -> tuple[Any, ...]:
        self._expect_punct('(')
        items: list[Any] = []
        while self.i < self.n:
            if self._match_punct(')'):
                break
            if self._match_punct(','):
                continue
            items.append(self._parse_value())
        return tuple(items)

    def _parse_dict(self) -> dict[str, Any]:
        self._expect_punct('{')
        out: dict[str, Any] = {}
        while self.i < self.n:
            if self._match_punct('}'):
                break
            if self._match_punct(',') or self._match_punct(';'):
                continue
            # Inside USD customData dicts: optional type prefix before key
            parts: list[str] = []
            while self.i < self.n:
                tk = self._peek()
                assert tk is not None
                if tk.kind == 'PUNCT' and tk.val in ('=', '}', ';', ','):
                    break
                tok = self._next()
                parts.append(_unquote(tok) if tok.kind == 'STRING' else tok.val)
            if not parts:
                continue
            key = parts[-1]
            if self._match_punct('='):
                out[key] = self._parse_value()
            else:
                out[key] = True
        return out


def parse_usda(path_or_text: str | Path) -> UsdStage:
    """Parse an OpenUSD ASCII ``.usda`` file path or raw ``#usda`` text into a :class:`UsdStage`."""
    if isinstance(path_or_text, Path):
        text = path_or_text.read_text(encoding='utf-8')
    else:
        s = str(path_or_text)
        if '#usda' in s[:64] or '\n' in s or '{' in s:
            text = s
        else:
            p = Path(s)
            text = p.read_text(encoding='utf-8')
    tokens = _tokenize_usda(text)
    return _UsdaParser(tokens).parse_stage()


# ============================================================================
# Transform Stack Evaluation (xformOpOrder + metersPerUnit + upAxis)
# ============================================================================

def _eval_single_xform_op(op_name: str, val: Any, unit_scale: float) -> np.ndarray:
    invert = op_name.startswith('!invert!')
    base = op_name[len('!invert!') :] if invert else op_name
    M = _EYE4.copy()

    if base.startswith('xformOp:translate'):
        v = np.asarray(val, dtype=np.float64).reshape(3) * unit_scale
        M[:3, 3] = v
    elif base.startswith('xformOp:orient'):
        q_xyzw = _quat_wxyz_to_xyzw(val)
        M[:3, :3] = _quat_to_mat(q_xyzw)
    elif base.startswith('xformOp:scale'):
        sc = np.asarray(val, dtype=np.float64).reshape(3)
        M[0, 0], M[1, 1], M[2, 2] = sc[0], sc[1], sc[2]
    elif base.startswith('xformOp:transform'):
        # USD matrix4d is stored in row-vector convention (translation in row 3) -> transpose to col-vector
        raw = np.asarray(val, dtype=np.float64).reshape(4, 4)
        M = raw.T.copy()
        M[:3, 3] *= unit_scale
    elif base.startswith('xformOp:rotate'):
        suffix = base[len('xformOp:rotate') :].split(':')[0]
        if suffix in ('X', 'Y', 'Z'):
            M[:3, :3] = _rot_axis(suffix, math.radians(float(val)))
        elif len(suffix) == 3 and set(suffix).issubset({'X', 'Y', 'Z'}):
            ang = [math.radians(float(a)) for a in val]
            # USD rotateXYZ applies Rx then Ry then Rz in row-vector order -> col-vector Rz @ Ry @ Rx
            R = _EYE3.copy()
            for ax_char, rad in zip(suffix, ang):
                R = _rot_axis(ax_char, rad) @ R
            M[:3, :3] = R
    if invert:
        M = np.linalg.inv(M)
    return M


def _prim_local_matrix(prim: UsdPrim, unit_scale: float) -> np.ndarray:
    order = prim.properties.get('xformOpOrder')
    if isinstance(order, (list, tuple)) and order:
        ops = [str(o) for o in order]
    else:
        ops = [k for k in prim.properties if k.startswith('xformOp:') and k != 'xformOpOrder']
    M = _EYE4.copy()
    for op_name in ops:
        base = op_name[len('!invert!') :] if op_name.startswith('!invert!') else op_name
        if base in prim.properties:
            # USD applies xformOpOrder right-to-left on column vectors: M = M @ op_mat
            M = M @ _eval_single_xform_op(op_name, prim.properties[base], unit_scale)
    return M


def _compute_world_transforms(stage: UsdStage) -> dict[str, np.ndarray]:
    unit_scale = stage.meters_per_unit
    root_M = _EYE4.copy()
    if stage.up_axis == 'Y':
        # Rotate Y-up scene +90 deg around X -> Z-up (x' = x, y' = -z, z' = y)
        root_M[:3, :3] = _rot_axis('X', 0.5 * math.pi)
    world_M: dict[str, np.ndarray] = {}

    def _visit(p: UsdPrim, parent_M: np.ndarray) -> None:
        local_M = _prim_local_matrix(p, unit_scale)
        wM = parent_M @ local_M
        world_M[p.path] = wM
        for ch in p.children:
            _visit(ch, wM)

    for r in stage.root_prims:
        _visit(r, root_M)
    return world_M


# ============================================================================
# Scene / Material / Mesh / Light Descriptors
# ============================================================================

@dataclass
class UsdMaterialSpec:
    """PBR material extracted from ``Material`` + ``UsdPreviewSurface``."""

    name: str
    path: str
    diffuse_color: tuple[float, float, float] = (0.7, 0.7, 0.7)
    metallic: float = 0.0
    roughness: float = 0.5
    opacity: float = 1.0
    static_friction: float = 0.8
    dynamic_friction: float = 0.8
    restitution: float = 0.0


@dataclass
class UsdLightSpec:
    """Light descriptor extracted from USD light prims."""

    name: str
    path: str
    kind: str  # 'DistantLight' | 'SphereLight' | 'DomeLight' | 'RectLight'
    position: tuple[float, float, float] = (0.0, 0.0, 4.0)
    direction: tuple[float, float, float] = (0.0, 0.0, -1.0)
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    intensity: float = 1.0


@dataclass
class UsdMeshAsset:
    """Triangulated OpenUSD ``Mesh`` with optional normals, UVs, and material binding."""

    name: str
    path: str
    vertices: np.ndarray  # (N, 3) float64 world-space (or local for robot links)
    faces: np.ndarray     # (F, 3) int64
    normals: np.ndarray | None = None
    uvs: np.ndarray | None = None
    material_path: str = ''
    is_collider: bool = True

    def to_mesh_data(self) -> MeshData:
        return MeshData(name=self.name, vertices=self.vertices, faces=self.faces).fit()


@dataclass
class UsdSceneSpec:
    """Complete parsed OpenUSD scene ready to feed into :class:`WorldBuilder` or PBR rendering."""

    name: str
    up_axis: str = 'Z'
    meters_per_unit: float = 1.0
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    robots: list[AssetBundle] = field(default_factory=list)
    rigid_objects: list[Any] = field(default_factory=list)  # list[RigidObjectSpec]
    static_meshes: list[UsdMeshAsset] = field(default_factory=list)
    materials: dict[str, UsdMaterialSpec] = field(default_factory=dict)
    lights: list[UsdLightSpec] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def combined_static_bvh_mesh(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Merge all static collider meshes into one ``(verts, faces)`` pair for ``GpuTriangleBVH``."""
        v_list: list[np.ndarray] = []
        f_list: list[np.ndarray] = []
        offset = 0
        for m in self.static_meshes:
            if not m.is_collider or m.vertices.shape[0] == 0 or m.faces.shape[0] == 0:
                continue
            v_list.append(m.vertices.astype(np.float32))
            f_list.append(m.faces.astype(np.int32) + offset)
            offset += int(m.vertices.shape[0])
        if not v_list:
            return None
        return (
            torch.from_numpy(np.concatenate(v_list, axis=0)).contiguous(),
            torch.from_numpy(np.concatenate(f_list, axis=0)).contiguous(),
        )

    def to_world_builder(self, *, device: str | torch.device = 'cuda') -> Any:
        """Populate a :class:`flexgraph.engine.WorldBuilder` with all robots, objects & static BVH."""
        from flexgraph.engine import WorldBuilder
        from flexgraph.sensors.bvh import GpuTriangleBVH

        builder = WorldBuilder()
        for rob in self.robots:
            builder.add_robot(rob, name=rob.graph.name)
        for obj in self.rigid_objects:
            builder.add_rigid_object(obj)
        bvh_mesh = self.combined_static_bvh_mesh()
        if bvh_mesh is not None:
            verts, faces = bvh_mesh
            bvh = GpuTriangleBVH(verts, faces, device=device)
            builder.set_triangle_bvh(bvh)
        return builder


# ============================================================================
# Material, Mesh & Geometry Extraction Helpers
# ============================================================================

def _extract_materials(stage: UsdStage) -> dict[str, UsdMaterialSpec]:
    mats: dict[str, UsdMaterialSpec] = {}
    for prim in stage.all_prims():
        if prim.type_name != 'Material':
            continue
        spec = UsdMaterialSpec(name=prim.name, path=prim.path)
        # PhysicsMaterialAPI directly on Material prim
        if prim.get_prop('physics:staticFriction') is not None:
            spec.static_friction = float(prim.get_prop('physics:staticFriction'))
        if prim.get_prop('physics:dynamicFriction') is not None:
            spec.dynamic_friction = float(prim.get_prop('physics:dynamicFriction'))
        if prim.get_prop('physics:restitution') is not None:
            spec.restitution = float(prim.get_prop('physics:restitution'))

        for ch in prim.walk():
            if ch.type_name == 'Shader':
                sid = str(ch.get_prop('info:id', default='UsdPreviewSurface'))
                if 'PreviewSurface' in sid or 'diffuseColor' in ''.join(ch.properties):
                    dc = ch.get_prop('inputs:diffuseColor')
                    if isinstance(dc, (tuple, list)) and len(dc) >= 3:
                        spec.diffuse_color = (float(dc[0]), float(dc[1]), float(dc[2]))
                    met = ch.get_prop('inputs:metallic')
                    if met is not None:
                        spec.metallic = float(met)
                    rgh = ch.get_prop('inputs:roughness')
                    if rgh is not None:
                        spec.roughness = float(rgh)
                    op = ch.get_prop('inputs:opacity')
                    if op is not None:
                        spec.opacity = float(op)
        mats[prim.path] = spec
    return mats


def _extract_lights(stage: UsdStage, world_M: dict[str, np.ndarray]) -> list[UsdLightSpec]:
    lights: list[UsdLightSpec] = []
    for prim in stage.all_prims():
        if prim.type_name not in ('DistantLight', 'SphereLight', 'DomeLight', 'RectLight'):
            continue
        wM = world_M.get(prim.path, _EYE4)
        pos, R, _ = _decompose_mat4(wM)
        # USD lights shine along local -Z
        direction = R @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        col = prim.get_prop('inputs:color', 'color', default=(1.0, 1.0, 1.0))
        color = (float(col[0]), float(col[1]), float(col[2])) if isinstance(col, (tuple, list)) and len(col) >= 3 else (1.0, 1.0, 1.0)
        intensity = float(prim.get_prop('inputs:intensity', 'intensity', default=1.0))
        lights.append(
            UsdLightSpec(
                name=prim.name,
                path=prim.path,
                kind=prim.type_name,
                position=(float(pos[0]), float(pos[1]), float(pos[2])),
                direction=(float(direction[0]), float(direction[1]), float(direction[2])),
                color=color,
                intensity=intensity,
            )
        )
    return lights


def _extract_mesh_prim(prim: UsdPrim, unit_scale: float, transform_M: np.ndarray | None = None) -> UsdMeshAsset:
    raw_pts = prim.get_prop('points', default=[])
    verts = np.asarray(raw_pts, dtype=np.float64).reshape(-1, 3) * unit_scale if raw_pts else np.zeros((0, 3), dtype=np.float64)
    counts = prim.get_prop('faceVertexCounts', default=[])
    indices = prim.get_prop('faceVertexIndices', default=[])
    tris: list[tuple[int, int, int]] = []
    cur = 0
    for c in counts:
        ci = int(c)
        poly = [int(indices[cur + k]) for k in range(ci)]
        cur += ci
        for k in range(1, ci - 1):
            tris.append((poly[0], poly[k], poly[k + 1]))
    faces = np.asarray(tris, dtype=np.int64).reshape(-1, 3) if tris else np.zeros((0, 3), dtype=np.int64)

    normals_raw = prim.get_prop('normals')
    normals = np.asarray(normals_raw, dtype=np.float64).reshape(-1, 3) if normals_raw else None

    uvs_raw = prim.get_prop('primvars:st', 'primvars:uv')
    uvs = np.asarray(uvs_raw, dtype=np.float64).reshape(-1, 2) if uvs_raw else None

    if transform_M is not None and verts.shape[0] > 0:
        verts = verts @ transform_M[:3, :3].T + transform_M[:3, 3][None, :]
        if normals is not None and normals.shape[0] > 0:
            _, R, _ = _decompose_mat4(transform_M)
            normals = normals @ R.T

    mat_bind = prim.get_prop('material:binding', default='')
    if isinstance(mat_bind, list):
        mat_bind = mat_bind[0] if mat_bind else ''

    return UsdMeshAsset(
        name=prim.name,
        path=prim.path,
        vertices=verts,
        faces=faces,
        normals=normals,
        uvs=uvs,
        material_path=str(mat_bind or ''),
        is_collider=prim.has_api('PhysicsCollisionAPI', 'UsdPhysicsCollisionAPI') or bool(prim.get_prop('physics:collisionEnabled', default=True)),
    )


def _geom_prim_to_shape(
    prim: UsdPrim,
    scale: np.ndarray,
    unit_scale: float,
) -> tuple[CollisionShape | None, np.ndarray]:
    """Convert USD primitive (`Cube`/`Sphere`/`Capsule`/`Cylinder`/`Mesh`) to ``(CollisionShape, extra_R)``."""
    sx, sy, sz = (abs(float(scale[0])), abs(float(scale[1])), abs(float(scale[2])))
    tname = prim.type_name
    if tname == 'Cube':
        size = float(prim.get_prop('size', default=2.0)) * unit_scale
        he = (0.5 * size * sx, 0.5 * size * sy, 0.5 * size * sz)
        return BoxShape(he), _EYE3.copy()
    if tname == 'Sphere':
        r = float(prim.get_prop('radius', default=1.0)) * unit_scale * max(sx, sy, sz)
        return SphereShape(r), _EYE3.copy()
    if tname == 'Capsule':
        r = float(prim.get_prop('radius', default=0.5)) * unit_scale
        h = float(prim.get_prop('height', default=1.0)) * unit_scale
        ax = str(prim.get_prop('axis', default='Z')).upper()
        extra_R = _axis_align_z_to_token(ax)
        r_sc = r * (max(sy, sz) if ax == 'X' else (max(sx, sz) if ax == 'Y' else max(sx, sy)))
        h_sc = h * (sx if ax == 'X' else (sy if ax == 'Y' else sz))
        return CapsuleShape(radius=r_sc, half_height=0.5 * h_sc), extra_R
    if tname == 'Cylinder':
        r = float(prim.get_prop('radius', default=1.0)) * unit_scale
        h = float(prim.get_prop('height', default=2.0)) * unit_scale
        ax = str(prim.get_prop('axis', default='Z')).upper()
        extra_R = _axis_align_z_to_token(ax)
        r_sc = r * (max(sy, sz) if ax == 'X' else (max(sx, sz) if ax == 'Y' else max(sx, sy)))
        h_sc = h * (sx if ax == 'X' else (sy if ax == 'Y' else sz))
        return CylinderShape(radius=r_sc, half_height=0.5 * h_sc), extra_R
    if tname == 'Mesh':
        m = _extract_mesh_prim(prim, unit_scale, transform_M=np.diag([sx, sy, sz, 1.0]))
        if m.vertices.shape[0] >= 4:
            hv = convex_hull_vertices(m.vertices)
            return ConvexHullShape(hv), _EYE3.copy()
    return None, _EYE3.copy()


def _resolve_mu_restitution(
    prim: UsdPrim,
    materials: dict[str, UsdMaterialSpec],
    default_mu: float = 0.8,
) -> tuple[float, float]:
    cur: UsdPrim | None = prim
    while cur is not None:
        bind = cur.get_prop('material:binding:physics', 'material:binding')
        if isinstance(bind, list):
            bind = bind[0] if bind else None
        if isinstance(bind, str) and bind in materials:
            ms = materials[bind]
            return float(ms.dynamic_friction), float(ms.restitution)
        if cur.get_prop('physics:dynamicFriction') is not None or cur.get_prop('physics:staticFriction') is not None:
            mu = float(cur.get_prop('physics:dynamicFriction', 'physics:staticFriction', default=default_mu))
            rest = float(cur.get_prop('physics:restitution', default=0.0))
            return mu, rest
        cur = cur.parent
    return float(default_mu), 0.0


# ============================================================================
# Articulation Builder from UsdPhysics Prims -> AssetBundle
# ============================================================================

_JOINT_PRIM_TYPES = frozenset({
    'PhysicsRevoluteJoint',
    'UsdPhysicsRevoluteJoint',
    'PhysicsPrismaticJoint',
    'UsdPhysicsPrismaticJoint',
    'PhysicsFixedJoint',
    'UsdPhysicsFixedJoint',
})


def _build_robot_bundle_from_root(
    stage: UsdStage,
    root_prim: UsdPrim,
    world_M: dict[str, np.ndarray],
    materials: dict[str, UsdMaterialSpec],
    *,
    fixed_base: bool | None = None,
    default_kp: float = 25.0,
    default_kd: float = 0.5,
    default_mu: float = 0.8,
    default_armature: float = 0.002,
) -> AssetBundle:
    unit_scale = stage.meters_per_unit
    sub_prims = root_prim.walk()
    sub_paths = {p.path for p in sub_prims}

    # Collect joints inside subtree (or referencing bodies inside subtree)
    joint_prims: list[UsdPrim] = []
    for p in stage.all_prims():
        if p.type_name not in _JOINT_PRIM_TYPES:
            continue
        b0 = p.get_prop('physics:body0')
        b1 = p.get_prop('physics:body1')
        if isinstance(b0, list):
            b0 = b0[0] if b0 else None
        if isinstance(b1, list):
            b1 = b1[0] if b1 else None
        if p.path in sub_paths or (b0 in sub_paths) or (b1 in sub_paths):
            joint_prims.append(p)

    # Collect rigid body prims in this articulation
    rb_prims: list[UsdPrim] = []
    rb_set: set[str] = set()
    for p in sub_prims:
        if p.has_api('PhysicsRigidBodyAPI', 'UsdPhysicsRigidBodyAPI'):
            rb_prims.append(p)
            rb_set.add(p.path)
    # Also ensure every body referenced by an articulation joint is registered
    for jp in joint_prims:
        for key in ('physics:body0', 'physics:body1'):
            bp = jp.get_prop(key)
            if isinstance(bp, list):
                bp = bp[0] if bp else None
            if isinstance(bp, str) and bp in stage.prims_by_path and bp not in rb_set:
                rb_prims.append(stage.prims_by_path[bp])
                rb_set.add(bp)
    if not rb_prims:
        rb_prims.append(root_prim)
        rb_set.add(root_prim.path)

    # Identify parent/child links from joints + check fixed-to-world joints (`body0` empty or outside rb_set)
    fixed_to_world_paths: set[str] = set()
    internal_joints: list[tuple[UsdPrim, str, str]] = []
    child_has_parent: set[str] = set()
    for jp in joint_prims:
        b0 = jp.get_prop('physics:body0')
        b1 = jp.get_prop('physics:body1')
        if isinstance(b0, list):
            b0 = b0[0] if b0 else None
        if isinstance(b1, list):
            b1 = b1[0] if b1 else None
        if (not b0 or b0 not in rb_set) and (b1 in rb_set):
            if 'Fixed' in jp.type_name:
                fixed_to_world_paths.add(str(b1))
            continue
        if (b0 in rb_set) and (b1 in rb_set) and b0 != b1:
            internal_joints.append((jp, str(b0), str(b1)))
            child_has_parent.add(str(b1))

    # Order roots first so body 0 is the kinematic root
    ordered_rbs = [p for p in rb_prims if p.path not in child_has_parent] + [
        p for p in rb_prims if p.path in child_has_parent
    ]
    path_to_bid = {p.path: idx for idx, p in enumerate(ordered_rbs)}

    bodies: list[RigidBodySpec] = []
    capsule_colliders: list[dict[str, Any]] = []
    mesh_colliders: list[MeshColliderSpec] = []
    contact_sites: list[ContactSiteSpec] = []
    meshes_out: dict[str, MeshData] = {}

    for bid, bp in enumerate(ordered_rbs):
        wM = world_M.get(bp.path, _EYE4)
        pos, R_w, b_scale = _decompose_mat4(wM)
        q_xyzw = _mat_to_quat(R_w)

        # Gather direct collider geometry prims belonging to this rigid body (stop at child rigid bodies)
        geom_prims: list[UsdPrim] = []
        def _collect_geoms(cur: UsdPrim) -> None:
            if cur.path != bp.path and cur.path in rb_set:
                return
            if cur.type_name in ('Cube', 'Sphere', 'Capsule', 'Cylinder', 'Mesh'):
                geom_prims.append(cur)
            for c in cur.children:
                _collect_geoms(c)
        _collect_geoms(bp)

        body_shapes: list[tuple[UsdPrim, CollisionShape, np.ndarray, np.ndarray]] = []
        inv_bM = np.linalg.inv(wM)
        for gp in geom_prims:
            rel_M = inv_bM @ world_M.get(gp.path, wM)
            g_pos, g_R, g_scale = _decompose_mat4(rel_M)
            # Extract mesh data if Mesh prim
            if gp.type_name == 'Mesh':
                m_asset = _extract_mesh_prim(gp, unit_scale, transform_M=np.diag([abs(g_scale[0]), abs(g_scale[1]), abs(g_scale[2]), 1.0]))
                if m_asset.vertices.shape[0] > 0:
                    meshes_out[f'{bp.name}_{gp.name}'] = m_asset.to_mesh_data()
            is_col = gp.has_api('PhysicsCollisionAPI', 'UsdPhysicsCollisionAPI') or (
                bp.has_api('PhysicsCollisionAPI', 'UsdPhysicsCollisionAPI') and gp.path == bp.path
            )
            # Also treat geom children as colliders when no explicit CollisionAPI is marked anywhere on body
            if not is_col and not any(g.has_api('PhysicsCollisionAPI', 'UsdPhysicsCollisionAPI') for g in geom_prims):
                is_col = True
            if not is_col:
                continue
            shp, extra_R = _geom_prim_to_shape(gp, g_scale, unit_scale)
            if shp is not None:
                body_shapes.append((gp, shp, g_pos, g_R @ extra_R))

        # Mass & inertia from UsdPhysicsMassAPI or auto-computed from geometry
        mass_prop = bp.get_prop('physics:mass')
        com_prop = bp.get_prop('physics:centerOfMass')
        diag_I_prop = bp.get_prop('physics:diagonalInertia')
        paxes_prop = bp.get_prop('physics:principalAxes')
        density_prop = float(bp.get_prop('physics:density', default=1000.0))

        com_local = (
            np.asarray(com_prop, dtype=np.float64).reshape(3) * unit_scale
            if com_prop is not None
            else np.zeros(3, dtype=np.float64)
        )
        if mass_prop is not None:
            mass_kg = max(float(mass_prop), 1e-4)
        elif body_shapes:
            mass_kg = max(sum(s.mass_properties(density=density_prop)[0] for _, s, _, _ in body_shapes), 1e-3)
        else:
            mass_kg = 1.0

        if diag_I_prop is not None:
            dI = np.maximum(np.asarray(diag_I_prop, dtype=np.float64).reshape(3) * (unit_scale ** 2), 1e-7)
            I_mat = np.diag(dI)
            if paxes_prop is not None:
                Rp = _quat_to_mat(_quat_wxyz_to_xyzw(paxes_prop))
                I_mat = Rp @ I_mat @ Rp.T
                I_mat = 0.5 * (I_mat + I_mat.T)
        elif body_shapes:
            _, s0, _, _ = body_shapes[0]
            m_u, I_u = s0.mass_properties(density=1.0)
            I_mat = np.asarray(I_u, dtype=np.float64) * (mass_kg / max(float(m_u), 1e-12))
        else:
            I_mat = np.diag([max(1e-4, 0.01 * mass_kg)] * 3)

        is_root = bp.path not in child_has_parent
        kinematic = bool(bp.get_prop('physics:kinematicEnabled', default=False))
        if is_root and fixed_base is not None:
            is_fixed = bool(fixed_base)
        else:
            is_fixed = kinematic or (bp.path in fixed_to_world_paths)

        # Build FlexGraph capsule_colliders + mesh_colliders
        max_col_r = 0.0
        for gidx, (gp, shp, g_pos, g_R) in enumerate(body_shapes):
            mu_g, rest_g = _resolve_mu_restitution(gp, materials, default_mu=default_mu)
            is_foot = ('foot' in bp.name.lower()) or ('foot' in gp.name.lower()) or ('tip' in gp.name.lower())
            g_q = _mat_to_quat(g_R)
            if isinstance(shp, SphereShape):
                r_c = _clean_f(shp.radius)
                pa = pb = _clean_tuple(g_pos)
                max_col_r = max(max_col_r, r_c)
                capsule_colliders.append({
                    'body_id': bid, 'p_a': pa, 'p_b': pb, 'radius_m': r_c,
                    'mu': mu_g, 'restitution': rest_g, 'is_foot': is_foot, 'name': f'{bp.name}_{gp.name}',
                })
                contact_sites.append(ContactSiteSpec(
                    name=f'{bp.name}_{gp.name}', owner_body=bid, local_pos=pa,
                    radius_m=r_c, mu_fwd=mu_g, mu_rev=mu_g, mu_lat=mu_g,
                ))
            elif isinstance(shp, (CapsuleShape, CylinderShape)):
                r_c = _clean_f(shp.radius)
                hh = _clean_f(shp.half_height)
                off = g_R @ np.array([0.0, 0.0, hh], dtype=np.float64)
                pa = _clean_tuple(g_pos - off)
                pb = _clean_tuple(g_pos + off)
                max_col_r = max(max_col_r, r_c)
                capsule_colliders.append({
                    'body_id': bid, 'p_a': pa, 'p_b': pb, 'radius_m': r_c,
                    'mu': mu_g, 'restitution': rest_g, 'is_foot': is_foot, 'name': f'{bp.name}_{gp.name}',
                })
                mesh_colliders.append(MeshColliderSpec(
                    name=f'{bp.name}_mc_{gidx}', body_id=bid,
                    geom_type='cylinder' if isinstance(shp, CylinderShape) else 'capsule',
                    dims=(r_c, hh), local_pose_7d=(*_clean_tuple(g_pos), *_clean_tuple(g_q)),
                ))
            elif isinstance(shp, BoxShape):
                hx, hy, hz = _clean_tuple(shp.half_extents)
                r_c = min(hx, hy, hz)
                if hx >= hy and hx >= hz:
                    ax_v = np.array([max(hx - r_c, 0.0), 0.0, 0.0])
                elif hy >= hx and hy >= hz:
                    ax_v = np.array([0.0, max(hy - r_c, 0.0), 0.0])
                else:
                    ax_v = np.array([0.0, 0.0, max(hz - r_c, 0.0)])
                off = g_R @ ax_v
                pa = _clean_tuple(g_pos - off)
                pb = _clean_tuple(g_pos + off)
                max_col_r = max(max_col_r, r_c)
                capsule_colliders.append({
                    'body_id': bid, 'p_a': pa, 'p_b': pb, 'radius_m': r_c,
                    'mu': mu_g, 'restitution': rest_g, 'is_foot': is_foot, 'name': f'{bp.name}_{gp.name}',
                })
                mesh_colliders.append(MeshColliderSpec(
                    name=f'{bp.name}_mc_{gidx}', body_id=bid, geom_type='box',
                    dims=(hx, hy, hz), local_pose_7d=(*_clean_tuple(g_pos), *_clean_tuple(g_q)),
                ))
            elif isinstance(shp, ConvexHullShape):
                pa_v, pb_v, r_c = fit_bounding_capsule(shp.vertices)
                pa = _clean_tuple(g_pos + g_R @ pa_v)
                pb = _clean_tuple(g_pos + g_R @ pb_v)
                max_col_r = max(max_col_r, float(r_c))
                capsule_colliders.append({
                    'body_id': bid, 'p_a': pa, 'p_b': pb, 'radius_m': _clean_f(r_c),
                    'mu': mu_g, 'restitution': rest_g, 'is_foot': is_foot, 'name': f'{bp.name}_{gp.name}',
                })

        bodies.append(RigidBodySpec(
            name=bp.name,
            mass_kg=mass_kg,
            inertia_diag=(_clean_f(I_mat[0, 0]), _clean_f(I_mat[1, 1]), _clean_f(I_mat[2, 2])),
            inertia_mat3=_clean_tuple(I_mat.reshape(-1)),
            rest_pose_7d=(*_clean_tuple(pos), *_clean_tuple(q_xyzw)),
            fixed=is_fixed,
            collision_radius_m=_clean_f(max_col_r),
            com_local=_clean_tuple(com_local),
            rayleigh_alpha=0.01,
        ))

    # Build spanning-tree joints + actuators + optional mimic equalities
    joints: list[JointEdgeSpec] = []
    actuators: list[ActuatorMeta] = []
    equalities: list[Any] = []
    default_joint_pos: dict[str, float] = {}
    joint_armature: dict[str, float] = {}
    seen_children: set[int] = set()

    for jp, b0_path, b1_path in internal_joints:
        ba = path_to_bid[b0_path]
        bb = path_to_bid[b1_path]
        if bb in seen_children:
            continue
        seen_children.add(bb)

        lp0 = np.asarray(jp.get_prop('physics:localPos0', default=(0.0, 0.0, 0.0)), dtype=np.float64).reshape(3) * unit_scale
        lp1 = np.asarray(jp.get_prop('physics:localPos1', default=(0.0, 0.0, 0.0)), dtype=np.float64).reshape(3) * unit_scale
        lr0_raw = jp.get_prop('physics:localRot0', default=(1.0, 0.0, 0.0, 0.0))
        lr1_raw = jp.get_prop('physics:localRot1', default=(1.0, 0.0, 0.0, 0.0))
        R_j0 = _quat_to_mat(_quat_wxyz_to_xyzw(lr0_raw))
        R_j1 = _quat_to_mat(_quat_wxyz_to_xyzw(lr1_raw))
        # Relative rotation from child body frame to parent body frame when joint angle = 0: R_rel = R_j0 @ R_j1^T
        R_rel = R_j0 @ R_j1.T
        q_rel = _mat_to_quat(R_rel)

        axis_in_j = _axis_token_to_vec(jp.get_prop('physics:axis', default='X'))
        # Axis expressed in parent body frame (FlexGraph JointEdgeSpec.axis_local convention)
        axis_parent = _unit(R_j0 @ axis_in_j)

        if 'Fixed' in jp.type_name:
            joints.append(JointEdgeSpec(
                name=jp.name, body_a=ba, body_b=bb, joint_type='weld',
                anchor_a=_clean_tuple(lp0), anchor_b=_clean_tuple(lp1),
                axis_local=_clean_tuple(axis_parent),
                rel_pose_quat=_clean_tuple(q_rel),
                actuator_idx=-1, kp=0.0, kd=0.0, tau_max=0.0, omega_max=0.0, limits=None,
            ))
            continue

        is_prismatic = 'Prismatic' in jp.type_name
        jtype = 'prismatic' if is_prismatic else 'revolute'
        drive_pfx = 'drive:linear:physics:' if is_prismatic else 'drive:angular:physics:'

        lo_raw = jp.get_prop('physics:lowerLimit')
        hi_raw = jp.get_prop('physics:upperLimit')
        limits: tuple[float, float] | None = None
        if lo_raw is not None and hi_raw is not None and math.isfinite(float(lo_raw)) and math.isfinite(float(hi_raw)):
            if is_prismatic:
                limits = (_clean_f(float(lo_raw) * unit_scale), _clean_f(float(hi_raw) * unit_scale))
            else:
                limits = (_clean_f(math.radians(float(lo_raw))), _clean_f(math.radians(float(hi_raw))))

        kp = _clean_f(jp.get_prop(f'{drive_pfx}stiffness', 'physics:stiffness', default=default_kp))
        kd = _clean_f(jp.get_prop(f'{drive_pfx}damping', 'physics:damping', default=default_kd))
        max_f = jp.get_prop(f'{drive_pfx}maxForce', 'physics:maxForce', default=100.0)
        tau_max = _clean_f(float(max_f) if (max_f is not None and math.isfinite(float(max_f))) else 100.0)
        omega_max = _clean_f(jp.get_prop('physxJoint:maxJointVelocity', 'flexgraph:omegaMax', default=30.0))

        # Target / default joint position
        fg_def = jp.get_prop('flexgraph:defaultJointPos')
        tgt_raw = jp.get_prop(f'{drive_pfx}targetPosition')
        if fg_def is not None:
            default_joint_pos[jp.name] = _clean_f(fg_def)
        elif tgt_raw is not None:
            default_joint_pos[jp.name] = _clean_f(float(tgt_raw) * unit_scale if is_prismatic else math.radians(float(tgt_raw)))
        else:
            default_joint_pos[jp.name] = 0.0

        arm_raw = jp.get_prop('physxJoint:armature', 'flexgraph:armature')
        if arm_raw is not None:
            joint_armature[jp.name] = max(_clean_f(arm_raw), 0.0)

        actuated_flag = jp.get_prop('flexgraph:actuated', default=True)
        if actuated_flag is False:
            aid = -1
        else:
            aid = len(actuators)
            actuators.append(ActuatorMeta(
                name=jp.name, act_type='joint', segment_norm=0.5, side=0.0,
                min_cmd=limits[0] if limits is not None else -math.pi,
                max_cmd=limits[1] if limits is not None else math.pi,
                anchor_local=_clean_tuple(lp0),
                axis_local=_clean_tuple(axis_parent),
                body_id=ba, dof_role=jtype,
            ))

        mimic_src = jp.get_prop('flexgraph:mimicSource')
        if isinstance(mimic_src, str) and mimic_src:
            from flexgraph.assets_zoo.importers import EqualityDescriptor
            src_jidx = next((idx for idx, j in enumerate(joints) if j.name == mimic_src), -1)
            equalities.append(
                EqualityDescriptor(
                    kind='mimic',
                    name=f'mimic_{jp.name}',
                    body_a=joints[src_jidx].body_b if src_jidx >= 0 else ba,
                    body_b=bb,
                    joint_a=src_jidx,
                    joint_b=len(joints),
                    multiplier=float(jp.get_prop('flexgraph:mimicMult', default=1.0)),
                    offset=float(jp.get_prop('flexgraph:mimicOffset', default=0.0)),
                    joint_a_name=mimic_src,
                    joint_b_name=jp.name,
                )
            )

        joints.append(JointEdgeSpec(
            name=jp.name, body_a=ba, body_b=bb, joint_type=jtype,
            anchor_a=_clean_tuple(lp0), anchor_b=_clean_tuple(lp1),
            axis_local=_clean_tuple(axis_parent),
            rel_pose_quat=_clean_tuple(q_rel),
            actuator_idx=aid, kp=kp, kd=kd, tau_max=tau_max, omega_max=omega_max,
            limits=limits, implicit_coupling=True,
        ))

    gravity = _extract_gravity(stage)
    graph_meta: dict[str, Any] = {
        'source': 'usda',
        'capsule_colliders': capsule_colliders,
        'default_joint_pos': default_joint_pos,
        'default_armature': float(default_armature),
        'joint_armature': joint_armature,
    }
    if equalities:
        graph_meta['equalities'] = list(equalities)
        graph_meta['equality_constraints'] = list(equalities)
    graph = RigidFlexGraph(
        name=root_prim.name or stage.default_prim or 'usd_robot',
        bodies=bodies,
        beams=[],
        tendons=[],
        joints=joints,
        contact_sites=contact_sites,
        actuators=actuators,
        gravity=gravity,
        mesh_colliders=mesh_colliders,
        metadata=graph_meta,
    )
    return AssetBundle(
        graph=graph,
        equalities=equalities,
        meshes=meshes_out,
        metadata={'source': 'usda', 'root_path': root_prim.path, 'up_axis': stage.up_axis},
    )


def _extract_gravity(stage: UsdStage) -> tuple[float, float, float]:
    unit_scale = stage.meters_per_unit
    for p in stage.all_prims():
        if p.type_name in ('PhysicsScene', 'UsdPhysicsScene'):
            gdir = p.get_prop('physics:gravityDirection', default=(0.0, 0.0, -1.0))
            gmag = float(p.get_prop('physics:gravityMagnitude', default=9.81 / unit_scale)) * unit_scale
            v = _unit(np.asarray(gdir, dtype=np.float64).reshape(3)) * gmag
            if stage.up_axis == 'Y':
                v = _rot_axis('X', 0.5 * math.pi) @ v
            return (float(v[0]), float(v[1]), float(v[2]))
    return (0.0, 0.0, -9.81)


# ============================================================================
# Public Loaders: load_usda_robot & load_usda_scene
# ============================================================================

def load_usda_robot(
    path_or_text: str | Path,
    *,
    fixed_base: bool | None = None,
    default_kp: float = 25.0,
    default_kd: float = 0.5,
    default_mu: float = 0.8,
    default_armature: float = 0.002,
) -> AssetBundle:
    """Load an articulated robot from an OpenUSD ASCII ``.usda`` file or string as an :class:`AssetBundle`."""
    stage = parse_usda(path_or_text)
    world_M = _compute_world_transforms(stage)
    materials = _extract_materials(stage)

    art_roots = [
        p for p in stage.all_prims() if p.has_api('PhysicsArticulationRootAPI', 'UsdPhysicsArticulationRootAPI')
    ]
    if art_roots:
        root_prim = art_roots[0]
    elif stage.root_prims:
        # Fallback: first non-PhysicsScene / non-Material root prim
        cands = [p for p in stage.root_prims if p.type_name not in ('PhysicsScene', 'Material')]
        root_prim = cands[0] if cands else stage.root_prims[0]
    else:
        raise ValueError('OpenUSD stage contains no prims')

    return _build_robot_bundle_from_root(
        stage,
        root_prim,
        world_M,
        materials,
        fixed_base=fixed_base,
        default_kp=default_kp,
        default_kd=default_kd,
        default_mu=default_mu,
        default_armature=default_armature,
    )


def load_usda_scene(
    path_or_text: str | Path,
    *,
    default_mu: float = 0.8,
) -> UsdSceneSpec:
    """Load a full OpenUSD ASCII ``.usda`` scene (robots, rigid objects, static meshes, materials, lights)."""
    from flexgraph.engine import RigidObjectSpec

    stage = parse_usda(path_or_text)
    world_M = _compute_world_transforms(stage)
    materials = _extract_materials(stage)
    lights = _extract_lights(stage, world_M)
    gravity = _extract_gravity(stage)
    unit_scale = stage.meters_per_unit

    robots: list[AssetBundle] = []
    claimed_paths: set[str] = set()

    # 1. Articulated robots (PhysicsArticulationRootAPI)
    for p in stage.all_prims():
        if p.path in claimed_paths:
            continue
        if p.has_api('PhysicsArticulationRootAPI', 'UsdPhysicsArticulationRootAPI'):
            bundle = _build_robot_bundle_from_root(stage, p, world_M, materials, default_mu=default_mu)
            robots.append(bundle)
            for sp in p.walk():
                claimed_paths.add(sp.path)

    # 2. Standalone rigid bodies (PhysicsRigidBodyAPI outside any articulation)
    rigid_objects: list[RigidObjectSpec] = []
    for p in stage.all_prims():
        if p.path in claimed_paths:
            continue
        if not p.has_api('PhysicsRigidBodyAPI', 'UsdPhysicsRigidBodyAPI'):
            continue
        wM = world_M.get(p.path, _EYE4)
        pos, R_w, sc = _decompose_mat4(wM)
        # Find geometry either on this prim or first child geom
        geom_p: UsdPrim | None = p if p.type_name in ('Cube', 'Sphere', 'Capsule', 'Cylinder', 'Mesh') else None
        if geom_p is None:
            for ch in p.walk():
                if ch.type_name in ('Cube', 'Sphere', 'Capsule', 'Cylinder', 'Mesh'):
                    geom_p = ch
                    break
        if geom_p is None:
            continue
        gM = world_M.get(geom_p.path, wM)
        g_pos, g_R, g_sc = _decompose_mat4(gM)
        shp, extra_R = _geom_prim_to_shape(geom_p, g_sc, unit_scale)
        if shp is None:
            continue
        q_xyzw = _mat_to_quat(g_R @ extra_R)
        mu_v, rest_v = _resolve_mu_restitution(geom_p, materials, default_mu=default_mu)
        kinematic = bool(p.get_prop('physics:kinematicEnabled', default=False))
        mass_prop = p.get_prop('physics:mass')
        density_prop = float(p.get_prop('physics:density', default=1000.0))
        lin_v = p.get_prop('physics:velocity', default=(0.0, 0.0, 0.0))
        ang_v = p.get_prop('physics:angularVelocity', default=(0.0, 0.0, 0.0))
        rigid_objects.append(RigidObjectSpec(
            shape=shp,
            mass=None if kinematic else (float(mass_prop) if mass_prop is not None else None),
            density=density_prop,
            pose=(float(g_pos[0]), float(g_pos[1]), float(g_pos[2]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3])),
            mu=mu_v,
            restitution=rest_v,
            linear_velocity=(float(lin_v[0]) * unit_scale, float(lin_v[1]) * unit_scale, float(lin_v[2]) * unit_scale),
            angular_velocity=(math.radians(float(ang_v[0])), math.radians(float(ang_v[1])), math.radians(float(ang_v[2]))),
            fixed=kinematic,
            name=p.name,
        ))
        for sp in p.walk():
            claimed_paths.add(sp.path)

    # 3. Static meshes & static collision primitives (outside robots & rigid bodies)
    static_meshes: list[UsdMeshAsset] = []
    for p in stage.all_prims():
        if p.path in claimed_paths:
            continue
        if p.type_name == 'Mesh':
            wM = world_M.get(p.path, _EYE4)
            static_meshes.append(_extract_mesh_prim(p, unit_scale, transform_M=wM))
            claimed_paths.add(p.path)
        elif p.type_name in ('Cube', 'Sphere', 'Capsule', 'Cylinder') and p.has_api('PhysicsCollisionAPI', 'UsdPhysicsCollisionAPI'):
            wM = world_M.get(p.path, _EYE4)
            g_pos, g_R, g_sc = _decompose_mat4(wM)
            shp, extra_R = _geom_prim_to_shape(p, g_sc, unit_scale)
            if shp is not None:
                q_xyzw = _mat_to_quat(g_R @ extra_R)
                mu_v, rest_v = _resolve_mu_restitution(p, materials, default_mu=default_mu)
                rigid_objects.append(RigidObjectSpec(
                    shape=shp, fixed=True,
                    pose=(float(g_pos[0]), float(g_pos[1]), float(g_pos[2]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]), float(q_xyzw[3])),
                    mu=mu_v, restitution=rest_v, name=p.name,
                ))
                claimed_paths.add(p.path)

    meta_out = dict(stage.metadata)
    meta_out['source_up_axis'] = stage.up_axis
    meta_out['source_meters_per_unit'] = stage.meters_per_unit
    return UsdSceneSpec(
        name=stage.default_prim or (stage.root_prims[0].name if stage.root_prims else 'usd_scene'),
        up_axis='Z',
        meters_per_unit=1.0,
        gravity=gravity,
        robots=robots,
        rigid_objects=rigid_objects,
        static_meshes=static_meshes,
        materials=materials,
        lights=lights,
        metadata=meta_out,
    )


# ============================================================================
# Round-Trip OpenUSD ASCII (`.usda`) Exporter
# ============================================================================

def _fmt3(v: Sequence[float]) -> str:
    return f'({_clean_f(v[0]):.9g}, {_clean_f(v[1]):.9g}, {_clean_f(v[2]):.9g})'


def _fmt_quat_wxyz(q_xyzw: Sequence[float]) -> str:
    w, x, y, z = _quat_xyzw_to_wxyz(q_xyzw)
    return f'({_clean_f(w):.9g}, {_clean_f(x):.9g}, {_clean_f(y):.9g}, {_clean_f(z):.9g})'


def _emit_robot_usda(
    graph: RigidFlexGraph,
    indent: str = '    ',
    parent_path: str = '/World',
    equalities: Sequence[Any] = (),
) -> list[str]:
    rname = _sanitize_usd_ident(graph.name, 'Robot')
    rpath = f'{parent_path}/{rname}'
    lines: list[str] = [
        f'{indent}def Xform "{rname}" (',
        f'{indent}    prepend apiSchemas = ["PhysicsArticulationRootAPI"]',
        f'{indent})',
        f'{indent}{{',
    ]
    ind1 = indent + '    '
    ind2 = ind1 + '    '

    caps_by_body: dict[int, list[dict[str, Any]]] = {}
    for c in graph.metadata.get('capsule_colliders', ()):
        if isinstance(c, dict):
            caps_by_body.setdefault(int(c['body_id']), []).append(c)
        else:
            caps_by_body.setdefault(int(c.body_id), []).append({
                'body_id': int(c.body_id), 'p_a': c.p_a, 'p_b': c.p_b,
                'radius_m': float(c.radius_m), 'mu': float(c.mu), 'name': c.name,
            })

    bnames = [_sanitize_usd_ident(b.name, f'body_{i}') for i, b in enumerate(graph.bodies)]
    # Ensure unique prim names
    seen_bn: dict[str, int] = {}
    for idx, bn in enumerate(bnames):
        if bn in seen_bn:
            seen_bn[bn] += 1
            bnames[idx] = f'{bn}_{seen_bn[bn]}'
        else:
            seen_bn[bn] = 0

    for bid, bd in enumerate(graph.bodies):
        bname = bnames[bid]
        pos = bd.rest_pose_7d[:3]
        q_xyzw = bd.rest_pose_7d[3:7]
        if bd.inertia_mat3 is not None and len(bd.inertia_mat3) == 9:
            I_mat = np.asarray(bd.inertia_mat3, dtype=np.float64).reshape(3, 3)
            evals, evecs = np.linalg.eigh(0.5 * (I_mat + I_mat.T))
            if float(np.linalg.det(evecs)) < 0.0:
                evecs[:, 0] = -evecs[:, 0]
            diag_I = np.maximum(evals, 1e-8)
            q_pa = _mat_to_quat(evecs)
        else:
            diag_I = np.maximum(np.asarray(bd.inertia_diag, dtype=np.float64), 1e-8)
            q_pa = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

        lines.extend([
            f'{ind1}def Xform "{bname}" (',
            f'{ind1}    prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]',
            f'{ind1})',
            f'{ind1}{{',
            f'{ind2}double3 xformOp:translate = {_fmt3(pos)}',
            f'{ind2}quatf xformOp:orient = {_fmt_quat_wxyz(q_xyzw)}',
            f'{ind2}uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
            f'{ind2}bool physics:kinematicEnabled = {"true" if bd.fixed else "false"}',
            f'{ind2}float physics:mass = {float(bd.mass_kg):.9g}',
            f'{ind2}point3f physics:centerOfMass = {_fmt3(bd.com_local)}',
            f'{ind2}float3 physics:diagonalInertia = {_fmt3(diag_I)}',
            f'{ind2}quatf physics:principalAxes = {_fmt_quat_wxyz(q_pa)}',
        ])

        for cidx, col in enumerate(caps_by_body.get(bid, ())):
            cname = _sanitize_usd_ident(col.get('name', f'col_{cidx}'), f'col_{cidx}')
            pa = np.asarray(col['p_a'], dtype=np.float64)
            pb = np.asarray(col.get('p_b', col['p_a']), dtype=np.float64)
            r_c = float(col['radius_m'])
            mu_c = float(col.get('mu', 0.8))
            rest_c = float(col.get('restitution', 0.0))
            seg = pb - pa
            seg_len = float(np.linalg.norm(seg))
            if seg_len < 1e-9:
                lines.extend([
                    f'{ind2}def Sphere "{cname}" (',
                    f'{ind2}    prepend apiSchemas = ["PhysicsCollisionAPI"]',
                    f'{ind2})',
                    f'{ind2}{{',
                    f'{ind2}    double radius = {r_c:.9g}',
                    f'{ind2}    double3 xformOp:translate = {_fmt3(pa)}',
                    f'{ind2}    uniform token[] xformOpOrder = ["xformOp:translate"]',
                    f'{ind2}    float physics:dynamicFriction = {mu_c:.9g}',
                    f'{ind2}    float physics:restitution = {rest_c:.9g}',
                    f'{ind2}}}',
                ])
            else:
                mid = 0.5 * (pa + pb)
                q_cap = _mat_to_quat(_min_rot_z_to(seg))
                lines.extend([
                    f'{ind2}def Capsule "{cname}" (',
                    f'{ind2}    prepend apiSchemas = ["PhysicsCollisionAPI"]',
                    f'{ind2})',
                    f'{ind2}{{',
                    f'{ind2}    double radius = {r_c:.9g}',
                    f'{ind2}    double height = {seg_len:.9g}',
                    f'{ind2}    uniform token axis = "Z"',
                    f'{ind2}    double3 xformOp:translate = {_fmt3(mid)}',
                    f'{ind2}    quatf xformOp:orient = {_fmt_quat_wxyz(q_cap)}',
                    f'{ind2}    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
                    f'{ind2}    float physics:dynamicFriction = {mu_c:.9g}',
                    f'{ind2}    float physics:restitution = {rest_c:.9g}',
                    f'{ind2}}}',
                ])

        lines.append(f'{ind1}}}')

    # Joints
    dpos_map = graph.metadata.get('default_joint_pos', {})
    arm_map = graph.metadata.get('joint_armature', {})
    mimic_by_follower: dict[str, tuple[str, float, float]] = {}
    all_eqs = list(equalities) or list(
        graph.metadata.get('equalities', ()) or graph.metadata.get('equality_constraints', ()) or ()
    )
    for eq in all_eqs:
        kind = str(getattr(eq, 'kind', ''))
        if kind in ('mimic', 'joint_mimic'):
            if kind == 'mimic':
                l_name = str(getattr(eq, 'joint_a_name', '') or '')
                f_name = str(getattr(eq, 'joint_b_name', '') or '')
            else:
                f_name = str(getattr(eq, 'joint_a', '') or '')
                l_name = str(getattr(eq, 'joint_b', '') or '')
            if f_name and l_name:
                mimic_by_follower[f_name] = (
                    l_name,
                    float(getattr(eq, 'multiplier', 1.0)),
                    float(getattr(eq, 'offset', 0.0)),
                )
    for jidx, jt in enumerate(graph.joints):
        jname = _sanitize_usd_ident(jt.name, f'joint_{jidx}')
        b0_path = f'{rpath}/{bnames[int(jt.body_a)]}'
        b1_path = f'{rpath}/{bnames[int(jt.body_b)]}'
        R_rel = _quat_to_mat(getattr(jt, 'rel_pose_quat', (0.0, 0.0, 0.0, 1.0)))
        ax_p = _unit(np.asarray(jt.axis_local, dtype=np.float64))
        # Choose joint frame Z aligned with axis_local in parent frame -> R_j0 maps Z -> ax_p; R_j1 = R_rel^T @ R_j0
        R_j0 = _min_rot_z_to(ax_p)
        R_j1 = R_rel.T @ R_j0
        q_j0 = _mat_to_quat(R_j0)
        q_j1 = _mat_to_quat(R_j1)

        if jt.joint_type == 'weld':
            lines.extend([
                f'{ind1}def PhysicsFixedJoint "{jname}"',
                f'{ind1}{{',
                f'{ind2}rel physics:body0 = <{b0_path}>',
                f'{ind2}rel physics:body1 = <{b1_path}>',
                f'{ind2}point3f physics:localPos0 = {_fmt3(jt.anchor_a)}',
                f'{ind2}quatf physics:localRot0 = {_fmt_quat_wxyz(q_j0)}',
                f'{ind2}point3f physics:localPos1 = {_fmt3(getattr(jt, "anchor_b", (0.0, 0.0, 0.0)))}',
                f'{ind2}quatf physics:localRot1 = {_fmt_quat_wxyz(q_j1)}',
                f'{ind1}}}',
            ])
            continue

        is_pris = jt.joint_type == 'prismatic'
        usd_jt = 'PhysicsPrismaticJoint' if is_pris else 'PhysicsRevoluteJoint'
        drive_api = 'PhysicsDriveAPI:linear' if is_pris else 'PhysicsDriveAPI:angular'
        drive_pfx = 'drive:linear:physics:' if is_pris else 'drive:angular:physics:'
        q_def = float(dpos_map.get(jt.name, 0.0))
        tgt_usd = q_def if is_pris else math.degrees(q_def)
        arm_val = float(arm_map.get(jt.name, graph.metadata.get('default_armature', 0.0)))

        lines.extend([
            f'{ind1}def {usd_jt} "{jname}" (',
            f'{ind1}    prepend apiSchemas = ["{drive_api}"]',
            f'{ind1})',
            f'{ind1}{{',
            f'{ind2}rel physics:body0 = <{b0_path}>',
            f'{ind2}rel physics:body1 = <{b1_path}>',
            f'{ind2}uniform token physics:axis = "Z"',
            f'{ind2}point3f physics:localPos0 = {_fmt3(jt.anchor_a)}',
            f'{ind2}quatf physics:localRot0 = {_fmt_quat_wxyz(q_j0)}',
            f'{ind2}point3f physics:localPos1 = {_fmt3(getattr(jt, "anchor_b", (0.0, 0.0, 0.0)))}',
            f'{ind2}quatf physics:localRot1 = {_fmt_quat_wxyz(q_j1)}',
        ])
        if jt.limits is not None:
            lo = float(jt.limits[0]) if is_pris else math.degrees(float(jt.limits[0]))
            hi = float(jt.limits[1]) if is_pris else math.degrees(float(jt.limits[1]))
            lines.append(f'{ind2}float physics:lowerLimit = {lo:.9g}')
            lines.append(f'{ind2}float physics:upperLimit = {hi:.9g}')
        lines.extend([
            f'{ind2}float {drive_pfx}stiffness = {_clean_f(jt.kp):.9g}',
            f'{ind2}float {drive_pfx}damping = {_clean_f(jt.kd):.9g}',
            f'{ind2}float {drive_pfx}maxForce = {_clean_f(jt.tau_max):.9g}',
            f'{ind2}float {drive_pfx}targetPosition = {_clean_f(tgt_usd):.9g}',
            f'{ind2}custom double flexgraph:defaultJointPos = {_clean_f(q_def):.9g}',
            f'{ind2}custom double flexgraph:omegaMax = {_clean_f(jt.omega_max):.9g}',
            f'{ind2}custom double flexgraph:armature = {_clean_f(arm_val):.9g}',
            f'{ind2}custom bool flexgraph:actuated = {"true" if int(jt.actuator_idx) >= 0 else "false"}',
        ])
        if jt.name in mimic_by_follower:
            l_name, mult, off = mimic_by_follower[jt.name]
            lines.append(f'{ind2}custom string flexgraph:mimicSource = "{l_name}"')
            lines.append(f'{ind2}custom double flexgraph:mimicMult = {_clean_f(mult):.9g}')
            lines.append(f'{ind2}custom double flexgraph:mimicOffset = {_clean_f(off):.9g}')
        lines.append(f'{ind1}}}')

    lines.append(f'{indent}}}')
    return lines


def _emit_rigid_object_usda(obj: Any, idx: int, indent: str = '    ') -> list[str]:
    oname = _sanitize_usd_ident(getattr(obj, 'name', '') or f'object_{idx}', f'object_{idx}')
    shp = obj.shape
    pos = obj.pose[:3]
    q_xyzw = obj.pose[3:7]
    ind2 = indent + '    '
    apis = ['PhysicsRigidBodyAPI', 'PhysicsCollisionAPI']
    if not obj.fixed:
        apis.append('PhysicsMassAPI')
    api_str = ', '.join(f'"{a}"' for a in apis)

    if isinstance(shp, BoxShape):
        he = shp.half_extents
        lines = [
            f'{indent}def Cube "{oname}" (',
            f'{indent}    prepend apiSchemas = [{api_str}]',
            f'{indent})',
            f'{indent}{{',
            f'{ind2}double size = 2.0',
            f'{ind2}double3 xformOp:translate = {_fmt3(pos)}',
            f'{ind2}quatf xformOp:orient = {_fmt_quat_wxyz(q_xyzw)}',
            f'{ind2}float3 xformOp:scale = {_fmt3(he)}',
            f'{ind2}uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]',
        ]
    elif isinstance(shp, SphereShape):
        lines = [
            f'{indent}def Sphere "{oname}" (',
            f'{indent}    prepend apiSchemas = [{api_str}]',
            f'{indent})',
            f'{indent}{{',
            f'{ind2}double radius = {float(shp.radius):.9g}',
            f'{ind2}double3 xformOp:translate = {_fmt3(pos)}',
            f'{ind2}quatf xformOp:orient = {_fmt_quat_wxyz(q_xyzw)}',
            f'{ind2}uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
        ]
    elif isinstance(shp, CapsuleShape):
        lines = [
            f'{indent}def Capsule "{oname}" (',
            f'{indent}    prepend apiSchemas = [{api_str}]',
            f'{indent})',
            f'{indent}{{',
            f'{ind2}double radius = {float(shp.radius):.9g}',
            f'{ind2}double height = {2.0 * float(shp.half_height):.9g}',
            f'{ind2}uniform token axis = "Z"',
            f'{ind2}double3 xformOp:translate = {_fmt3(pos)}',
            f'{ind2}quatf xformOp:orient = {_fmt_quat_wxyz(q_xyzw)}',
            f'{ind2}uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
        ]
    elif isinstance(shp, CylinderShape):
        lines = [
            f'{indent}def Cylinder "{oname}" (',
            f'{indent}    prepend apiSchemas = [{api_str}]',
            f'{indent})',
            f'{indent}{{',
            f'{ind2}double radius = {float(shp.radius):.9g}',
            f'{ind2}double height = {2.0 * float(shp.half_height):.9g}',
            f'{ind2}uniform token axis = "Z"',
            f'{ind2}double3 xformOp:translate = {_fmt3(pos)}',
            f'{ind2}quatf xformOp:orient = {_fmt_quat_wxyz(q_xyzw)}',
            f'{ind2}uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
        ]
    else:
        lo, hi = shp.local_aabb()
        he = 0.5 * (hi - lo)
        lines = [
            f'{indent}def Cube "{oname}" (',
            f'{indent}    prepend apiSchemas = [{api_str}]',
            f'{indent})',
            f'{indent}{{',
            f'{ind2}double size = 2.0',
            f'{ind2}double3 xformOp:translate = {_fmt3(pos)}',
            f'{ind2}quatf xformOp:orient = {_fmt_quat_wxyz(q_xyzw)}',
            f'{ind2}float3 xformOp:scale = {_fmt3(he)}',
            f'{ind2}uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]',
        ]

    lines.append(f'{ind2}bool physics:kinematicEnabled = {"true" if obj.fixed else "false"}')
    if not obj.fixed and obj.mass is not None:
        lines.append(f'{ind2}float physics:mass = {float(obj.mass):.9g}')
    lines.append(f'{ind2}float physics:dynamicFriction = {float(obj.mu):.9g}')
    lines.append(f'{ind2}float physics:restitution = {float(obj.restitution):.9g}')
    lines.append(f'{indent}}}')
    return lines


def _emit_mesh_usda(mesh: UsdMeshAsset, idx: int, indent: str = '    ') -> list[str]:
    mname = _sanitize_usd_ident(mesh.name or f'mesh_{idx}', f'mesh_{idx}')
    ind2 = indent + '    '
    pts_str = ', '.join(_fmt3(v) for v in mesh.vertices)
    cnt_str = ', '.join('3' for _ in range(mesh.faces.shape[0]))
    idx_str = ', '.join(str(int(i)) for i in mesh.faces.reshape(-1))
    lines = [
        f'{indent}def Mesh "{mname}" (',
        f'{indent}    prepend apiSchemas = ["PhysicsCollisionAPI"]',
        f'{indent})',
        f'{indent}{{',
        f'{ind2}point3f[] points = [{pts_str}]',
        f'{ind2}int[] faceVertexCounts = [{cnt_str}]',
        f'{ind2}int[] faceVertexIndices = [{idx_str}]',
    ]
    if mesh.normals is not None and mesh.normals.shape[0] > 0:
        nrm_str = ', '.join(_fmt3(n) for n in mesh.normals)
        lines.append(f'{ind2}normal3f[] normals = [{nrm_str}]')
    if mesh.uvs is not None and mesh.uvs.shape[0] > 0:
        uv_str = ', '.join(f'({float(u[0]):.6g}, {float(u[1]):.6g})' for u in mesh.uvs)
        lines.append(f'{ind2}texCoord2f[] primvars:st = [{uv_str}]')
    if mesh.material_path:
        lines.append(f'{ind2}rel material:binding = <{mesh.material_path}>')
    lines.append(f'{indent}}}')
    return lines


def _emit_light_usda(light: UsdLightSpec, idx: int, indent: str = '    ') -> list[str]:
    lname = _sanitize_usd_ident(light.name or f'light_{idx}', f'light_{idx}')
    ind2 = indent + '    '
    # Align local -Z with light.direction
    R_l = _min_rot_z_to(-np.asarray(light.direction, dtype=np.float64))
    q_l = _mat_to_quat(R_l)
    kind = light.kind if light.kind in ('DistantLight', 'SphereLight', 'DomeLight', 'RectLight') else 'DistantLight'
    return [
        f'{indent}def {kind} "{lname}"',
        f'{indent}{{',
        f'{ind2}color3f inputs:color = {_fmt3(light.color)}',
        f'{ind2}float inputs:intensity = {_clean_f(light.intensity):.9g}',
        f'{ind2}double3 xformOp:translate = {_fmt3(light.position)}',
        f'{ind2}quatf xformOp:orient = {_fmt_quat_wxyz(q_l)}',
        f'{ind2}uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]',
        f'{indent}}}',
    ]


def export_to_usda(
    source: RigidFlexGraph | AssetBundle | UsdSceneSpec | dict[str, Any],
    path: str | Path | None = None,
) -> str:
    """Export a ``RigidFlexGraph``, ``AssetBundle``, ``UsdSceneSpec``, or scene dict to ``#usda 1.0`` ASCII."""
    robots: list[tuple[RigidFlexGraph, Sequence[Any]]] = []
    rigid_objects: list[Any] = []
    static_meshes: list[UsdMeshAsset] = []
    materials: dict[str, UsdMaterialSpec] = {}
    lights: list[UsdLightSpec] = []
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    scene_name = 'World'

    if isinstance(source, AssetBundle):
        robots.append((source.graph, source.equalities))
        gravity = source.graph.gravity
        scene_name = _sanitize_usd_ident(source.graph.name, 'World')
    elif isinstance(source, RigidFlexGraph):
        robots.append((source, ()))
        gravity = source.gravity
        scene_name = _sanitize_usd_ident(source.name, 'World')
    elif isinstance(source, UsdSceneSpec):
        robots.extend((r.graph, r.equalities) for r in source.robots)
        rigid_objects.extend(source.rigid_objects)
        static_meshes.extend(source.static_meshes)
        materials.update(source.materials)
        lights.extend(source.lights)
        gravity = source.gravity
        scene_name = _sanitize_usd_ident(source.name, 'World')
    elif isinstance(source, dict):
        scene_name = _sanitize_usd_ident(str(source.get('name', 'World')), 'World')
        for r in source.get('robots', ()):
            robots.append((r.graph, r.equalities) if isinstance(r, AssetBundle) else (r, ()))
        rigid_objects.extend(source.get('rigid_objects', ()))
        lights.extend(source.get('lights', ()))
        for idx, m in enumerate(source.get('static_meshes', ())):
            if isinstance(m, UsdMeshAsset):
                static_meshes.append(m)
            elif isinstance(m, tuple) and len(m) >= 2:
                v_np = np.asarray(m[0].detach().cpu() if torch.is_tensor(m[0]) else m[0], dtype=np.float64)
                f_np = np.asarray(m[1].detach().cpu() if torch.is_tensor(m[1]) else m[1], dtype=np.int64)
                static_meshes.append(UsdMeshAsset(name=f'static_mesh_{idx}', path=f'/{scene_name}/static_mesh_{idx}', vertices=v_np, faces=f_np))
    else:
        raise TypeError(f'Unsupported export_to_usda source type: {type(source).__name__}')

    gvec = np.asarray(gravity, dtype=np.float64)
    gmag = float(np.linalg.norm(gvec))
    gdir = gvec / gmag if gmag > 1e-12 else np.array([0.0, 0.0, -1.0])

    lines: list[str] = [
        '#usda 1.0',
        '(',
        f'    defaultPrim = "{scene_name}"',
        '    metersPerUnit = 1',
        '    upAxis = "Z"',
        ')',
        '',
        'def PhysicsScene "PhysicsScene"',
        '{',
        f'    vector3f physics:gravityDirection = {_fmt3(gdir)}',
        f'    float physics:gravityMagnitude = {_clean_f(gmag):.9g}',
        '}',
        '',
        f'def Xform "{scene_name}"',
        '{',
    ]

    if materials:
        lines.append('    def Scope "Looks"')
        lines.append('    {')
        for ms in materials.values():
            mname = _sanitize_usd_ident(ms.name, 'Material')
            lines.extend([
                f'        def Material "{mname}"',
                '        {',
                f'            float physics:staticFriction = {_clean_f(ms.static_friction):.9g}',
                f'            float physics:dynamicFriction = {_clean_f(ms.dynamic_friction):.9g}',
                f'            float physics:restitution = {_clean_f(ms.restitution):.9g}',
                '            def Shader "PreviewSurface"',
                '            {',
                '                uniform token info:id = "UsdPreviewSurface"',
                f'                color3f inputs:diffuseColor = {_fmt3(ms.diffuse_color)}',
                f'                float inputs:metallic = {_clean_f(ms.metallic):.9g}',
                f'                float inputs:roughness = {_clean_f(ms.roughness):.9g}',
                f'                float inputs:opacity = {_clean_f(ms.opacity):.9g}',
                '            }',
                '        }',
            ])
        lines.append('    }')

    for idx, lt in enumerate(lights):
        lines.extend(_emit_light_usda(lt, idx, indent='    '))

    for g, eqs in robots:
        lines.extend(_emit_robot_usda(g, indent='    ', parent_path=f'/{scene_name}', equalities=eqs))

    for idx, obj in enumerate(rigid_objects):
        lines.extend(_emit_rigid_object_usda(obj, idx, indent='    '))

    for idx, mesh in enumerate(static_meshes):
        lines.extend(_emit_mesh_usda(mesh, idx, indent='    '))

    lines.append('}')
    text = '\n'.join(lines) + '\n'
    if path is not None:
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text, encoding='utf-8')
    return text
