"""Industrial URDF / MJCF asset importer for FlexGraph.

Highlights
----------
* Pure-Python binary/ASCII **STL** and Wavefront **OBJ** triangle-mesh parsers (``load_mesh_file``) with
  automatic bounding-capsule and convex-hull approximations for collision.
* Exact **off-diagonal 3x3 inertia** handling: every vendor ``ixy/ixz/iyz`` product is rotated into the body
  frame and kept as a full tensor; ``diagonalize_inertia`` returns the principal moments + principal axes
  (``R diag(I) R^T == I`` to machine precision).
* Full MJCF orientation support (``quat``, ``euler`` with ``eulerseq``, ``axisangle``, ``xyaxes``, ``zaxis``),
  URDF ``<origin rpy xyz>``, MJCF ``<default>`` classes, multi-joint bodies, ``<freejoint>``, mesh assets.
* Constraint extraction: URDF ``<mimic>`` and loop joints, MJCF ``<equality>`` (``weld`` / ``connect`` /
  ``joint`` polycoef / ``distance``) -> ``EqualityDescriptor`` (field-compatible with
  ``EqualityConstraintSpec``), MJCF ``<tendon>`` (``spatial`` / ``fixed``) and ``<sensor>`` descriptors.

The produced ``RigidFlexGraph`` is always a spanning tree (loop closures are returned separately as
equalities), so it compiles directly into ``FeatherstoneGpuSolver``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import math
from pathlib import Path
import re
import struct
from typing import Any, Iterator, Sequence
import xml.etree.ElementTree as ET

import numpy as np

from flexgraph.graph import (
    ActuatorMeta,
    ContactSiteSpec,
    JointEdgeSpec,
    MeshColliderSpec,
    RigidBodySpec,
    RigidFlexGraph,
    TendonEdgeSpec,
)

__all__ = [
    'AssetBundle',
    'EqualityDescriptor',
    'MeshData',
    'SensorSpec',
    'TendonSpec',
    'diagonalize_inertia',
    'fit_bounding_capsule',
    'convex_hull_vertices',
    'graph_forward_kinematics',
    'inertia_from_principal',
    'load_industrial_mjcf',
    'load_industrial_urdf',
    'load_mesh_file',
    'mesh_mass_properties',
    'parse_mjcf_orientation',
    'write_obj',
    'write_stl_ascii',
    'write_stl_binary',
]

_EYE3 = np.eye(3, dtype=np.float64)


# ---------------------------------------------------------------------------
# Small FP64 rotation helpers (quaternions are xyzw, matching ``RigidFlexGraph``)
# ---------------------------------------------------------------------------
def _floats(s: str | None, default: Sequence[float] = ()) -> np.ndarray:
    if s is None or not str(s).strip():
        return np.asarray(default, dtype=np.float64)
    return np.asarray([float(t) for t in str(s).replace(',', ' ').split()], dtype=np.float64)


def _unit(v: np.ndarray, fallback: Sequence[float] = (0.0, 0.0, 1.0)) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-15:
        return np.asarray(fallback, dtype=np.float64)
    return np.asarray(v, dtype=np.float64) / n


def _rot_axis(axis: str, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    if axis == 'x':
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    if axis == 'y':
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _axis_angle_mat(axis: np.ndarray, angle: float) -> np.ndarray:
    a = _unit(np.asarray(axis, dtype=np.float64))
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]], dtype=np.float64)
    return _EYE3 + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def _rpy_to_mat(rpy: Sequence[float]) -> np.ndarray:
    """URDF fixed-axis roll-pitch-yaw: ``R = Rz(yaw) Ry(pitch) Rx(roll)``."""
    return _rot_axis('z', float(rpy[2])) @ _rot_axis('y', float(rpy[1])) @ _rot_axis('x', float(rpy[0]))


def _mat_to_rpy(R: np.ndarray) -> tuple[float, float, float]:
    sp = -float(R[2, 0])
    sp = max(-1.0, min(1.0, sp))
    pitch = math.asin(sp)
    if abs(sp) < 1.0 - 1e-12:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:  # gimbal lock
        roll = math.atan2(-float(R[1, 2]), float(R[1, 1]))
        yaw = 0.0
    return roll, pitch, yaw


def _quat_to_mat(q: Sequence[float]) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-15:
        return _EYE3.copy()
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _mat_to_quat(R: np.ndarray) -> np.ndarray:
    """Shepperd's method -> unit quaternion ``(x, y, z, w)`` with ``w >= 0``."""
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


def _min_rotation_z_to(v: np.ndarray) -> np.ndarray:
    """Minimal rotation matrix taking ``+Z`` onto direction ``v``."""
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    d = _unit(v)
    c = float(np.dot(z, d))
    if c > 1.0 - 1e-12:
        return _EYE3.copy()
    if c < -1.0 + 1e-12:
        return _rot_axis('x', math.pi)
    ax = np.cross(z, d)
    return _axis_angle_mat(ax, math.acos(max(-1.0, min(1.0, c))))


def parse_mjcf_orientation(
    attrib: dict[str, str],
    *,
    degrees: bool = True,
    eulerseq: str = 'xyz',
) -> np.ndarray | None:
    """Return the 3x3 rotation encoded by MJCF ``quat | axisangle | euler | xyaxes | zaxis`` (else ``None``).

    ``euler`` follows ``compiler/eulerseq``: lower-case letters rotate about the *moving* axes (intrinsic),
    upper-case letters about the *fixed* axes (extrinsic) - exactly as MuJoCo.
    """
    sc = math.pi / 180.0 if degrees else 1.0
    if 'quat' in attrib:
        w, x, y, z = _floats(attrib['quat'], (1.0, 0.0, 0.0, 0.0))[:4]
        return _quat_to_mat((x, y, z, w))
    if 'axisangle' in attrib:
        v = _floats(attrib['axisangle'], (0.0, 0.0, 1.0, 0.0))
        return _axis_angle_mat(v[:3], float(v[3]) * sc)
    if 'euler' in attrib:
        e = _floats(attrib['euler'], (0.0, 0.0, 0.0)) * sc
        R = _EYE3.copy()
        for ch, ang in zip(eulerseq, e):
            Rk = _rot_axis(ch.lower(), float(ang))
            R = R @ Rk if ch.islower() else Rk @ R
        return R
    if 'xyaxes' in attrib:
        v = _floats(attrib['xyaxes'], (1.0, 0.0, 0.0, 0.0, 1.0, 0.0))
        x = _unit(v[:3], (1.0, 0.0, 0.0))
        y = v[3:6] - x * float(np.dot(x, v[3:6]))
        y = _unit(y, (0.0, 1.0, 0.0))
        return np.column_stack((x, y, np.cross(x, y)))
    if 'zaxis' in attrib:
        return _min_rotation_z_to(_floats(attrib['zaxis'], (0.0, 0.0, 1.0)))
    return None


# ---------------------------------------------------------------------------
# Inertia utilities
# ---------------------------------------------------------------------------
def diagonalize_inertia(I3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Principal-axis decomposition of a symmetric 3x3 inertia tensor.

    Returns ``(I_diag (3,), R (3,3))`` with ``R`` a proper rotation (principal axes as columns, expressed in
    the frame of ``I3``) so that ``R @ diag(I_diag) @ R.T == I3``.
    """
    A = np.asarray(I3, dtype=np.float64).reshape(3, 3)
    A = 0.5 * (A + A.T)
    w, V = np.linalg.eigh(A)
    if np.linalg.det(V) < 0.0:
        V[:, 2] = -V[:, 2]
    return w, V


def inertia_from_principal(I_diag: Sequence[float], R: np.ndarray) -> np.ndarray:
    """Rebuild the full body-frame tensor ``R diag(I_diag) R^T`` from principal moments and axes."""
    Rm = np.asarray(R, dtype=np.float64).reshape(3, 3)
    return Rm @ np.diag(np.asarray(I_diag, dtype=np.float64)) @ Rm.T


def _shift_inertia(I_com: np.ndarray, mass: float, d: np.ndarray) -> np.ndarray:
    """Parallel-axis theorem: inertia about a point displaced by ``d`` from the COM."""
    d = np.asarray(d, dtype=np.float64)
    return I_com + mass * (float(d @ d) * _EYE3 - np.outer(d, d))


# ---------------------------------------------------------------------------
# Triangle meshes
# ---------------------------------------------------------------------------
def fit_bounding_capsule(points: np.ndarray, n_scan: int = 33) -> tuple[np.ndarray, np.ndarray, float]:
    """Smallest-volume (1-D scan) capsule ``(p_a, p_b, radius)`` that contains every point.

    The capsule axis is the first principal axis of the point cloud.
    """
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if P.shape[0] == 0:
        z = np.zeros(3)
        return z, z.copy(), 0.0
    if P.shape[0] > 40000:
        P = P[np.linspace(0, P.shape[0] - 1, 40000).astype(np.int64)]
    c = 0.5 * (P.min(axis=0) + P.max(axis=0))
    Q = P - c
    if P.shape[0] >= 3:
        cov = np.cov(Q.T)
        w, V = np.linalg.eigh(np.atleast_2d(cov))
        axis = V[:, int(np.argmax(w))]
    else:
        axis = np.array([0.0, 0.0, 1.0])
    t = Q @ axis
    t_mid = 0.5 * (float(t.max()) + float(t.min()))
    t = t - t_mid
    perp = Q - np.outer(Q @ axis, axis)
    h = float(np.max(np.abs(t)))
    best: tuple[float, float, float] | None = None
    for s in np.linspace(0.0, h, n_scan):
        dt = np.maximum(np.abs(t) - s, 0.0)
        r = float(np.sqrt(np.max(np.sum(perp * perp, axis=1) + dt * dt)))
        vol = math.pi * r * r * 2.0 * s + (4.0 / 3.0) * math.pi * r**3
        if best is None or vol < best[0]:
            best = (vol, float(s), r)
    assert best is not None
    _, s_opt, r_opt = best
    ctr = c + axis * t_mid
    return ctr - axis * s_opt, ctr + axis * s_opt, max(r_opt, 1e-6)


def convex_hull_vertices(points: np.ndarray) -> np.ndarray:
    """Convex-hull vertex subset of ``points`` (SciPy Qhull when installed; extremal-direction fallback)."""
    P = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if P.shape[0] <= 4:
        return P.copy()
    try:  # pragma: no cover - exercised when scipy is present
        from scipy.spatial import ConvexHull

        hull = ConvexHull(P)
        return P[np.sort(hull.vertices)]
    except Exception:
        dirs = []
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for k in (-1, 0, 1):
                    if i or j or k:
                        dirs.append(_unit(np.array([i, j, k], dtype=np.float64)))
        D = np.asarray(dirs)
        idx = np.unique(np.argmax(P @ D.T, axis=0))
        return P[idx]


def mesh_mass_properties(
    vertices: np.ndarray, faces: np.ndarray, density: float = 1000.0
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact polyhedral ``(mass, com, inertia_about_com)`` of a closed triangle mesh (signed tetra sums)."""
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    vol6 = np.einsum('ij,ij->i', a, np.cross(b, c))
    vol = vol6 / 6.0
    total = float(vol.sum())
    sign = -1.0 if total < 0.0 else 1.0
    vol = vol * sign
    total = abs(total)
    if total < 1e-18:
        return 0.0, V.mean(axis=0) if len(V) else np.zeros(3), np.zeros((3, 3))
    com = (vol[:, None] * (a + b + c) / 4.0).sum(axis=0) / total
    s = a + b + c
    C = np.zeros((3, 3), dtype=np.float64)
    for p in (a, b, c):
        C += np.einsum('i,ij,ik->jk', vol, p, p) / 20.0
    C += np.einsum('i,ij,ik->jk', vol, s, s) / 20.0
    I_o = density * (np.trace(C) * _EYE3 - C)
    mass = density * total
    I_com = I_o - mass * (float(com @ com) * _EYE3 - np.outer(com, com))
    return mass, com, 0.5 * (I_com + I_com.T)


@dataclass
class MeshData:
    """Triangle mesh plus automatically fitted collision proxies. Unpacks as ``(vertices, faces)``."""

    name: str
    vertices: np.ndarray
    faces: np.ndarray
    path: str = ''
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    capsule: tuple[np.ndarray, np.ndarray, float] | None = None
    hull_vertices: np.ndarray | None = None

    def __iter__(self) -> Iterator[np.ndarray]:
        yield self.vertices
        yield self.faces

    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_faces(self) -> int:
        return int(self.faces.shape[0])

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def volume(self) -> float:
        return mesh_mass_properties(self.vertices, self.faces, 1.0)[0]

    def fit(self) -> 'MeshData':
        self.capsule = fit_bounding_capsule(self.vertices)
        self.hull_vertices = convex_hull_vertices(self.vertices)
        return self

    def scaled(self, scale: Sequence[float]) -> 'MeshData':
        sc = np.broadcast_to(np.asarray(scale, dtype=np.float64), (3,))
        return MeshData(
            name=self.name,
            vertices=self.vertices * sc,
            faces=self.faces,
            path=self.path,
            scale=tuple(float(s) for s in sc),
        ).fit()


def _dedup_vertices(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge bit-identical vertices of a triangle soup ``(3*M, 3)`` -> ``(vertices, faces)``."""
    uniq, inv = np.unique(raw, axis=0, return_inverse=True)
    return uniq.astype(np.float64), inv.reshape(-1, 3).astype(np.int64)


def _parse_stl(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    if len(data) >= 84:
        n_tri = struct.unpack('<I', data[80:84])[0]
        if 84 + 50 * n_tri == len(data):  # unambiguous binary STL (even if header starts with 'solid')
            rec = np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('attr', '<u2')])
            arr = np.frombuffer(data, dtype=rec, count=n_tri, offset=84)
            return _dedup_vertices(arr['v'].reshape(-1, 3).astype(np.float64))
    text = data.decode('utf-8', errors='ignore')
    verts = re.findall(
        r'vertex\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)', text
    )
    if not verts or len(verts) % 3 != 0:
        raise ValueError('STL file has no valid triangles (neither binary nor ASCII layout)')
    return _dedup_vertices(np.asarray(verts, dtype=np.float64))


def _parse_obj(text: str) -> tuple[np.ndarray, np.ndarray]:
    verts: list[list[float]] = []
    tris: list[tuple[int, int, int]] = []
    for line in text.splitlines():
        line = line.split('#', 1)[0].strip()
        if not line:
            continue
        tok = line.split()
        if tok[0] == 'v' and len(tok) >= 4:
            verts.append([float(tok[1]), float(tok[2]), float(tok[3])])
        elif tok[0] == 'f' and len(tok) >= 4:
            idx = []
            for t in tok[1:]:
                i = int(t.split('/')[0])
                idx.append(i - 1 if i > 0 else len(verts) + i)
            for k in range(1, len(idx) - 1):  # fan triangulation of n-gons
                tris.append((idx[0], idx[k], idx[k + 1]))
    if not verts or not tris:
        raise ValueError('OBJ file has no vertices/faces')
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int64)


def load_mesh_file(
    path: str | Path,
    scale: float | Sequence[float] = 1.0,
    *,
    name: str | None = None,
    fit: bool = True,
) -> MeshData:
    """Load a binary/ASCII ``.stl`` or Wavefront ``.obj`` mesh (pure Python) and fit capsule + hull proxies."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == '.stl':
        V, F = _parse_stl(p.read_bytes())
    elif ext == '.obj':
        V, F = _parse_obj(p.read_text(encoding='utf-8', errors='ignore'))
    else:
        raise ValueError(f'unsupported mesh format {ext!r} (supported: .stl, .obj)')
    sc = np.broadcast_to(np.asarray(scale, dtype=np.float64), (3,))
    mesh = MeshData(
        name=name or p.stem,
        vertices=V * sc,
        faces=F,
        path=str(p),
        scale=tuple(float(s) for s in sc),
    )
    return mesh.fit() if fit else mesh


def write_stl_binary(path: str | Path, vertices: np.ndarray, faces: np.ndarray) -> Path:
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    tri = V[F]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-300)
    rec = np.zeros(F.shape[0], dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('attr', '<u2')]))
    rec['n'] = nrm
    rec['v'] = tri
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b'flexgraph binary stl'.ljust(80, b' ') + struct.pack('<I', F.shape[0]) + rec.tobytes())
    return out


def write_stl_ascii(path: str | Path, vertices: np.ndarray, faces: np.ndarray, name: str = 'mesh') -> Path:
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    lines = [f'solid {name}']
    for f in F:
        a, b, c = V[f[0]], V[f[1]], V[f[2]]
        n = _unit(np.cross(b - a, c - a), (0.0, 0.0, 1.0))
        lines.append(f'  facet normal {n[0]:.9e} {n[1]:.9e} {n[2]:.9e}')
        lines.append('    outer loop')
        for p in (a, b, c):
            lines.append(f'      vertex {p[0]:.9e} {p[1]:.9e} {p[2]:.9e}')
        lines.append('    endloop')
        lines.append('  endfacet')
    lines.append(f'endsolid {name}')
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return out


def write_obj(path: str | Path, vertices: np.ndarray, faces: np.ndarray) -> Path:
    lines = [f'v {v[0]:.9g} {v[1]:.9g} {v[2]:.9g}' for v in np.asarray(vertices, dtype=np.float64)]
    lines += [f'f {f[0] + 1} {f[1] + 1} {f[2] + 1}' for f in np.asarray(faces, dtype=np.int64)]
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return out


# ---------------------------------------------------------------------------
# Descriptors & bundle
# ---------------------------------------------------------------------------
@dataclass
class EqualityDescriptor:
    """Bilateral constraint descriptor; field names mirror ``EqualityConstraintSpec``.

    * ``mimic``   : ``q_joint_b = multiplier * q_joint_a + offset`` (``joint_a`` = leader, ``joint_b`` = follower)
    * ``connect`` : 3-DoF ball constraint ``R_a anchor_a + p_a == R_b anchor_b + p_b`` (``-1`` = world)
    * ``weld``    : 6-DoF pose lock (``rel_pos`` / ``rel_quat_xyzw`` = body_b pose in the body_a frame)
    * ``distance``: 1-DoF scalar distance between anchors
    * ``joint_poly``: non-linear polynomial joint coupling (``polycoef``)
    """

    kind: str
    name: str = ''
    body_a: int = -1
    body_b: int = -1
    anchor_a: tuple[float, float, float] = (0.0, 0.0, 0.0)
    anchor_b: tuple[float, float, float] = (0.0, 0.0, 0.0)
    joint_a: int = -1
    joint_b: int = -1
    multiplier: float = 1.0
    offset: float = 0.0
    distance: float = 0.0
    erp: float = 0.35
    cfm: float = 1e-7
    rel_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rel_quat_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    polycoef: tuple[float, ...] = ()
    joint_a_name: str = ''
    joint_b_name: str = ''
    body_a_name: str = ''
    body_b_name: str = ''

    @property
    def rel_quat(self) -> tuple[float, float, float, float] | None:
        return self.rel_quat_xyzw if self.kind == 'weld' else None

    def to_constraint_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dict matching ``EqualityConstraintSpec`` kwargs."""
        kind = 'mimic' if self.kind == 'joint_poly' else self.kind
        return {
            'kind': kind,
            'name': self.name,
            'body_a': self.body_a if self.body_a >= 0 else None,
            'body_b': self.body_b if self.body_b >= 0 else None,
            'anchor_a': tuple(float(v) for v in self.anchor_a),
            'anchor_b': tuple(float(v) for v in self.anchor_b),
            'joint_a': self.joint_a if self.joint_a >= 0 else None,
            'joint_b': self.joint_b if self.joint_b >= 0 else None,
            'multiplier': float(self.multiplier),
            'offset': float(self.offset),
            'distance': float(self.distance),
            'erp': float(self.erp),
            'cfm': float(self.cfm),
            'rel_quat': tuple(float(v) for v in self.rel_quat_xyzw) if kind == 'weld' else None,
        }

    def to_spec(self, spec_cls: type | None = None) -> Any:
        """Instantiate ``flexgraph.featherstone.constraints.EqualityConstraintSpec`` (field-filtered)."""
        if spec_cls is None:
            from flexgraph.featherstone.constraints import EqualityConstraintSpec as spec_cls  # type: ignore
        names = set(inspect.signature(spec_cls).parameters)
        d = self.to_constraint_dict()
        vals = {k: v for k, v in d.items() if k in names}
        return spec_cls(**vals)


@dataclass
class TendonSpec:
    name: str
    kind: str  # 'spatial' | 'fixed'
    waypoints: list[tuple[int, tuple[float, float, float]]] = field(default_factory=list)  # (body_idx, local xyz)
    joints: list[tuple[int, float]] = field(default_factory=list)  # (joint_idx, coef) for fixed tendons
    stiffness: float = 0.0
    damping: float = 0.0
    springlength: float | None = None
    range: tuple[float, float] | None = None
    limited: bool = False
    width: float = 0.003
    rest_length_m: float = 0.0


@dataclass
class SensorSpec:
    name: str
    kind: str
    dim: int
    target_kind: str = ''  # 'site' | 'body' | 'joint' | 'geom' | 'actuator' | 'tendon' | ''
    target_name: str = ''
    body_idx: int = -1
    joint_idx: int = -1
    local_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    noise: float = 0.0
    cutoff: float = 0.0
    attrs: dict[str, str] = field(default_factory=dict)


_SENSOR_DIMS = {
    'accelerometer': 3, 'gyro': 3, 'velocimeter': 3, 'magnetometer': 3, 'force': 3, 'torque': 3,
    'touch': 1, 'rangefinder': 1, 'jointpos': 1, 'jointvel': 1, 'jointlimitpos': 1, 'jointlimitvel': 1,
    'jointlimitfrc': 1, 'actuatorpos': 1, 'actuatorvel': 1, 'actuatorfrc': 1, 'tendonpos': 1, 'tendonvel': 1,
    'framepos': 3, 'framequat': 4, 'framexaxis': 3, 'frameyaxis': 3, 'framezaxis': 3, 'framelinvel': 3,
    'frameangvel': 3, 'framelinacc': 3, 'frameangacc': 3, 'subtreecom': 3, 'subtreelinvel': 3,
    'subtreeangmom': 3, 'ballquat': 4, 'ballangvel': 3, 'clock': 1, 'user': 1,
}


@dataclass
class AssetBundle:
    """Importer output: tree ``graph`` + loop/mimic ``equalities`` + ``meshes`` + ``sensors`` + ``tendons`` + ``hfields``."""

    graph: RigidFlexGraph
    equalities: list[EqualityDescriptor] = field(default_factory=list)
    meshes: dict[str, MeshData] = field(default_factory=dict)
    sensors: list[SensorSpec] = field(default_factory=list)
    tendons: list[TendonSpec] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    hfields: list[Any] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.graph.name

    @property
    def n_actuators(self) -> int:
        return len(self.graph.actuators)

    def make_sdf_world(
        self,
        extra_primitives: Sequence[Any] = (),
        *,
        include_ground_plane: bool = False,
    ) -> Any:
        """Build a ``ComposableSDFWorld`` containing any imported ``hfields`` and optional extras."""
        from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF

        prims: list[Any] = list(self.hfields)
        prims.extend(extra_primitives)
        if include_ground_plane or not prims:
            prims.append(HeightFieldSDF())
        return ComposableSDFWorld(primitives=prims, gravity_m_s2=self.graph.gravity)

    def equality_specs(self) -> list[Any]:
        return [e.to_spec() for e in self.equalities]

    def compile_tree(self) -> Any:
        from flexgraph.featherstone import compile_articulation_tree

        return compile_articulation_tree(self.graph)

    def is_featherstone_compatible(self) -> bool:
        from flexgraph.featherstone import is_featherstone_compatible

        return bool(is_featherstone_compatible(self.graph)[0])

    def joint_index(self, name: str) -> int:
        for i, j in enumerate(self.graph.joints):
            if j.name == name:
                return i
        raise KeyError(name)

    def summary(self) -> str:
        g = self.graph
        return (
            f'{g.name}: bodies={len(g.bodies)} joints={len(g.joints)} actuators={len(g.actuators)} '
            f'equalities={len(self.equalities)} meshes={len(self.meshes)} sensors={len(self.sensors)} '
            f'tendons={len(self.tendons)}'
        )


# ---------------------------------------------------------------------------
# Shared kinematic-tree assembler (used by both the URDF and MJCF front-ends)
# ---------------------------------------------------------------------------
@dataclass
class _Geom:
    kind: str  # sphere | capsule | cylinder | box | ellipsoid | mesh | plane
    name: str = ''
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    size: np.ndarray = field(default_factory=lambda: np.zeros(3))
    collides: bool = True
    mu: float = 0.8
    mesh: MeshData | None = None
    mass: float | None = None
    density: float = 1000.0
    condim: int | None = None
    solref: tuple[float, float] | None = None
    solimp: tuple[float, ...] | None = None


@dataclass
class _Body:
    name: str
    parent: int = -1
    in_joint: int = -1
    fixed: bool = False
    mass: float = 0.0
    com: np.ndarray = field(default_factory=lambda: np.zeros(3))
    I: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))  # about COM, body frame
    geoms: list[_Geom] = field(default_factory=list)
    virtual: bool = False
    has_inertia: bool = False
    root_pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    root_R: np.ndarray = field(default_factory=lambda: np.eye(3))


@dataclass
class _Joint:
    name: str
    kind: str  # revolute | prismatic | continuous | fixed | ball
    parent: int
    child: int
    anchor_a: np.ndarray
    anchor_b: np.ndarray
    R_rel: np.ndarray
    axis_parent: np.ndarray
    limits: tuple[float, float] | None = None
    effort: float = 0.0
    velocity: float = 0.0
    damping: float = 0.0
    armature: float = 0.0
    friction: float = 0.0
    ref: float = 0.0
    kp: float | None = None
    kd: float | None = None
    actuated: bool = True
    ctrlrange: tuple[float, float] | None = None
    mimic: tuple[str, float, float] | None = None


_FOOT_TOKENS = ('foot', 'toe', 'heel', 'sole')


def _geom_mass_props(g: _Geom, default_density: float = 1000.0) -> tuple[float, np.ndarray, np.ndarray]:
    """``(mass, com_in_geom_pos_frame_offset, I_about_geom_com)`` in the *body* frame."""
    rho = float(g.density if g.density > 0 else default_density)
    k = g.kind
    s = g.size
    if k == 'sphere':
        r = float(s[0])
        m = g.mass if g.mass is not None else rho * (4.0 / 3.0) * math.pi * r**3
        Il = np.eye(3) * (0.4 * m * r * r)
    elif k in ('capsule', 'cylinder'):
        r, h = float(s[0]), float(s[1]) if len(s) > 1 else float(s[0])
        v_c = math.pi * r * r * 2.0 * h
        v_s = (4.0 / 3.0) * math.pi * r**3 if k == 'capsule' else 0.0
        m = g.mass if g.mass is not None else rho * (v_c + v_s)
        vt = max(v_c + v_s, 1e-18)
        m_c, m_s = m * v_c / vt, m * v_s / vt
        ix = m_c * (3.0 * r * r + 4.0 * h * h) / 12.0 + m_s * (0.4 * r * r + h * h + 0.75 * h * r)
        iz = 0.5 * m_c * r * r + 0.4 * m_s * r * r
        Il = np.diag([ix, ix, iz])
    elif k == 'box':
        hx, hy, hz = (float(s[0]), float(s[1]), float(s[2])) if len(s) >= 3 else (float(s[0]),) * 3
        m = g.mass if g.mass is not None else rho * 8.0 * hx * hy * hz
        Il = np.diag([m * (hy**2 + hz**2) / 3.0, m * (hx**2 + hz**2) / 3.0, m * (hx**2 + hy**2) / 3.0])
    elif k == 'ellipsoid':
        a, b, c = (float(s[0]), float(s[1]), float(s[2])) if len(s) >= 3 else (float(s[0]),) * 3
        m = g.mass if g.mass is not None else rho * (4.0 / 3.0) * math.pi * a * b * c
        Il = np.diag([0.2 * m * (b * b + c * c), 0.2 * m * (a * a + c * c), 0.2 * m * (a * a + b * b)])
    elif k == 'mesh' and g.mesh is not None:
        m0, c0, I0 = mesh_mass_properties(g.mesh.vertices, g.mesh.faces, rho)
        m = g.mass if g.mass is not None else m0
        scale = (m / m0) if m0 > 1e-18 else 0.0
        com_local = c0
        Rg = g.R
        com_b = g.pos + Rg @ com_local
        return float(m), com_b, Rg @ (I0 * scale) @ Rg.T
    else:
        return 0.0, g.pos.copy(), np.zeros((3, 3))
    Rg = g.R
    return float(m), g.pos.copy(), Rg @ Il @ Rg.T


def _infer_body_inertia(body: _Body) -> None:
    items = [(_geom_mass_props(g), g) for g in body.geoms if g.kind != 'plane']
    items = [(p, g) for p, g in items if p[0] > 0.0]
    if not items:
        return
    m_tot = sum(p[0] for p, _ in items)
    com = sum((p[0] * p[1] for p, _ in items), np.zeros(3)) / m_tot
    I = np.zeros((3, 3))
    for (m, c, Ig), _ in items:
        I += _shift_inertia(Ig, m, c - com)
    body.mass, body.com, body.I, body.has_inertia = float(m_tot), com, I, True


def _capsule_proxy(g: _Geom, mesh_mode: str) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Body-frame capsule ``(p_a, p_b, radius)`` approximating a collision geom."""
    k, s = g.kind, g.size
    ax = g.R @ np.array([0.0, 0.0, 1.0])
    if k == 'sphere':
        return g.pos.copy(), g.pos.copy(), float(s[0])
    if k in ('capsule', 'cylinder'):
        r, h = float(s[0]), float(s[1]) if len(s) > 1 else float(s[0])
        seg = h if k == 'capsule' else max(h - r, 0.0)
        return g.pos - ax * seg, g.pos + ax * seg, r
    if k == 'box':
        he = np.asarray(s[:3] if len(s) >= 3 else [s[0]] * 3, dtype=np.float64)
        r = float(he.min())
        i = int(np.argmax(he))
        e = np.zeros(3)
        e[i] = max(float(he[i]) - r, 0.0)
        off = g.R @ e
        return g.pos - off, g.pos + off, r
    if k == 'ellipsoid':
        he = np.asarray(s[:3] if len(s) >= 3 else [s[0]] * 3, dtype=np.float64)
        r = float(np.cbrt(np.prod(he)))
        return g.pos.copy(), g.pos.copy(), r
    if k == 'mesh' and g.mesh is not None and mesh_mode != 'none':
        V = g.mesh.vertices
        if mesh_mode == 'sphere':
            c = 0.5 * (V.min(axis=0) + V.max(axis=0))
            r = float(np.max(np.linalg.norm(V - c, axis=1)))
            pc = g.pos + g.R @ c
            return pc, pc.copy(), max(r, 1e-6)
        pa, pb, r = g.mesh.capsule if g.mesh.capsule is not None else fit_bounding_capsule(V)
        return g.pos + g.R @ pa, g.pos + g.R @ pb, float(r)
    return None


class _Assembler:
    def __init__(self, name: str, gravity: Sequence[float], opts: dict[str, Any]) -> None:
        self.name = name
        self.gravity = tuple(float(v) for v in gravity)
        self.opts = opts
        self.bodies: list[_Body] = []
        self.joints: list[_Joint] = []
        self.body_idx: dict[str, int] = {}
        self.joint_idx: dict[str, int] = {}
        self.sites: dict[str, tuple[int, np.ndarray, np.ndarray]] = {}  # name -> (body, local pos, local R)
        self.warnings: list[str] = []
        self.static_geoms: list[dict[str, Any]] = []

    # -- construction --------------------------------------------------
    def add_body(self, body: _Body) -> int:
        idx = len(self.bodies)
        self.bodies.append(body)
        self.body_idx[body.name] = idx
        return idx

    def add_joint(self, j: _Joint) -> int:
        idx = len(self.joints)
        self.joints.append(j)
        self.joint_idx[j.name] = idx
        self.bodies[j.child].parent = j.parent
        self.bodies[j.child].in_joint = idx
        return idx

    # -- kinematics ----------------------------------------------------
    def fk(self, qval: dict[str, float]) -> tuple[list[np.ndarray], list[np.ndarray]]:
        P: list[np.ndarray] = []
        R: list[np.ndarray] = []
        for b in self.bodies:
            if b.in_joint < 0:
                P.append(b.root_pos.copy())
                R.append(b.root_R.copy())
                continue
            j = self.joints[b.in_joint]
            Pp, Rp = P[j.parent], R[j.parent]
            q = float(qval.get(j.name, 0.0))
            pj = Pp + Rp @ j.anchor_a
            if j.kind == 'prismatic':
                pj = pj + Rp @ j.axis_parent * q
                Rc = Rp @ j.R_rel
            elif j.kind in ('revolute', 'continuous'):
                Rc = Rp @ j.R_rel @ _axis_angle_mat(j.R_rel.T @ j.axis_parent, q)
            else:
                Rc = Rp @ j.R_rel
            P.append(pj - Rc @ j.anchor_b)
            R.append(Rc)
        return P, R

    # -- finalisation --------------------------------------------------
    def finalize(
        self,
        default_pos: dict[str, float],
        extra_meta: dict[str, Any],
    ) -> tuple[RigidFlexGraph, list[np.ndarray], list[np.ndarray], dict[str, Any]]:
        o = self.opts
        mesh_mode = str(o.get('mesh_collision', 'capsule'))
        # roots / subtree membership
        root_of: list[int] = []
        for i, b in enumerate(self.bodies):
            root_of.append(i if b.parent < 0 else root_of[b.parent])

        # colliders (body frame)
        colliders: list[dict[str, Any]] = []
        contact_sites: list[ContactSiteSpec] = []
        mesh_colliders: list[MeshColliderSpec] = []
        for bi, b in enumerate(self.bodies):
            if b.fixed and b.parent < 0:
                for g in b.geoms:
                    if g.kind != 'plane' and g.collides:
                        self.static_geoms.append({'body': b.name, 'kind': g.kind, 'size': g.size.tolist(), 'pos': g.pos.tolist()})
                continue
            for k, g in enumerate(b.geoms):
                if not g.collides or g.kind == 'plane':
                    continue
                cap = _capsule_proxy(g, mesh_mode)
                if cap is None:
                    continue
                pa, pb, r = cap
                gname = g.name or f'{b.name}_{g.kind}_{k}'
                is_foot = any(t in gname.lower() for t in _FOOT_TOKENS) or any(
                    t in b.name.lower() for t in _FOOT_TOKENS
                )
                colliders.append(
                    {
                        'body_id': bi,
                        'p_a': tuple(float(v) for v in pa),
                        'p_b': tuple(float(v) for v in pb),
                        'radius_m': float(r),
                        'mu': float(g.mu),
                        'restitution': 0.0,
                        'is_foot': bool(is_foot),
                        'name': gname,
                    }
                )
                if g.kind == 'sphere' and is_foot:
                    sr_imp = None
                    if g.solref is not None or g.solimp is not None:
                        sr_imp = {}
                        if g.solref is not None:
                            sr_imp['solref_0'], sr_imp['solref_1'] = float(g.solref[0]), float(g.solref[1])
                        if g.solimp is not None:
                            for idx_si, sv_si in enumerate(g.solimp):
                                sr_imp[f'solimp_{idx_si}'] = float(sv_si)
                    contact_sites.append(
                        ContactSiteSpec(
                            name=gname, owner_body=bi, local_pos=tuple(float(v) for v in g.pos),
                            contact_mode='isotropic_pad', radius_m=float(r), patch_radius_m=float(r),
                            mu_fwd=float(g.mu), mu_rev=float(g.mu), mu_lat=float(g.mu),
                            solref_imp=sr_imp,
                        )
                    )
                if g.kind in ('box', 'capsule', 'cylinder'):
                    dims = (
                        tuple(float(v) for v in g.size[:3])
                        if g.kind == 'box'
                        else (float(g.size[0]), float(g.size[1]) if len(g.size) > 1 else float(g.size[0]))
                    )
                    mesh_colliders.append(
                        MeshColliderSpec(
                            name=f'{gname}_mc', body_id=bi, geom_type=g.kind, dims=dims,
                            local_pose_7d=(*(float(v) for v in g.pos), *(float(v) for v in _mat_to_quat(g.R))),
                        )
                    )

        # default joint coordinates (clamped into limits)
        qdef: dict[str, float] = {}
        for j in self.joints:
            if j.kind in ('fixed', 'ball'):
                continue
            v = float(default_pos.get(j.name, j.ref))
            qdef[j.name] = v

        # settle floating roots on the ground
        if o.get('root_pos') is not None:
            rp = np.asarray(o['root_pos'], dtype=np.float64)
            for i, b in enumerate(self.bodies):
                if b.parent < 0:
                    b.root_pos = rp.copy()
        P, R = self.fk(qdef)
        if bool(o.get('settle_on_ground', True)) and o.get('root_pos') is None:
            clear = float(o.get('ground_clearance', 0.002))
            for ri, rb in enumerate(self.bodies):
                if rb.parent >= 0 or rb.fixed:
                    continue
                zmin = math.inf
                for c in colliders:
                    bi = int(c['body_id'])
                    if root_of[bi] != ri:
                        continue
                    for pt in (c['p_a'], c['p_b']):
                        w = P[bi] + R[bi] @ np.asarray(pt)
                        zmin = min(zmin, float(w[2]) - float(c['radius_m']))
                if math.isfinite(zmin):
                    rb.root_pos = rb.root_pos + np.array([0.0, 0.0, clear - zmin])
            P, R = self.fk(qdef)

        # bodies
        bodies: list[RigidBodySpec] = []
        frames: dict[str, dict[str, Any]] = {}
        min_mass = float(o.get('min_mass', 1e-3))
        for i, b in enumerate(self.bodies):
            m = float(b.mass)
            I = np.asarray(b.I, dtype=np.float64)
            if not b.has_inertia or m <= 0.0:
                if not (b.fixed and b.parent < 0):
                    self.warnings.append(f'body {b.name!r} has no inertial data; using min mass')
                m = max(m, min_mass)
                I = np.eye(3) * 1e-5 if float(np.abs(I).max()) <= 0.0 else I
            I = 0.5 * (I + I.T)
            w, V = diagonalize_inertia(I)
            if float(w.min()) <= 1e-12:
                self.warnings.append(f'body {b.name!r} inertia not positive definite; clamped')
                w = np.maximum(w, 1e-9)
                I = inertia_from_principal(w, V)
            frames[b.name] = {'principal': w.tolist(), 'R': V.reshape(9).tolist()}
            off = float(np.abs(I - np.diag(np.diag(I))).max())
            imat3 = tuple(float(v) for v in I.reshape(9)) if off > 1e-18 else None
            q = _mat_to_quat(R[i])
            radius = max([c['radius_m'] for c in colliders if c['body_id'] == i] or [0.02])
            bodies.append(
                RigidBodySpec(
                    name=b.name,
                    mass_kg=m,
                    inertia_diag=(float(I[0, 0]), float(I[1, 1]), float(I[2, 2])),
                    rest_pose_7d=(*(float(v) for v in P[i]), *(float(v) for v in q)),
                    fixed=bool(b.fixed and b.parent < 0),
                    collision_radius_m=float(radius),
                    inertia_mat3=imat3,
                    com_local=tuple(float(v) for v in b.com),
                    rayleigh_alpha=0.01,
                    tags=('virtual',) if b.virtual else (),
                )
            )

        # joints + actuators
        joints: list[JointEdgeSpec] = []
        actuators: list[ActuatorMeta] = []
        gains: dict[str, dict[str, float]] = dict(o.get('joint_gains') or {})
        armature: dict[str, float] = {}
        damping: dict[str, float] = {}
        friction: dict[str, float] = {}
        mimic_followers = {j.name for j in self.joints if j.mimic is not None}
        n_act_total = sum(
            1 for j in self.joints if j.kind in ('revolute', 'prismatic', 'continuous') and j.actuated
            and j.name not in mimic_followers
        )
        for j in self.joints:
            q_ax = tuple(float(v) for v in j.axis_parent)
            gj = gains.get(j.name, {})
            if j.kind == 'fixed':
                joints.append(
                    JointEdgeSpec(
                        name=j.name, body_a=j.parent, body_b=j.child,
                        joint_type='weld',
                        anchor_a=tuple(float(v) for v in j.anchor_a),
                        anchor_b=tuple(float(v) for v in j.anchor_b),
                        k_pos=20000.0, c_pos=30.0, k_align=200.0, c_align=2.0,
                        rel_pose_quat=tuple(float(v) for v in _mat_to_quat(j.R_rel)),
                        implicit_coupling=True,
                    )
                )
                continue
            if j.kind == 'ball':
                kp_b = float(gj.get('kp', j.kp if j.kp is not None else 0.0))
                kd_b = float(gj.get('kd', j.kd if j.kd is not None else 0.0))
                lim_b = j.limits if (j.limits is not None and j.limits[1] > j.limits[0]) else None
                joints.append(
                    JointEdgeSpec(
                        name=j.name, body_a=j.parent, body_b=j.child,
                        joint_type='spherical',
                        anchor_a=tuple(float(v) for v in j.anchor_a),
                        anchor_b=tuple(float(v) for v in j.anchor_b),
                        kp=kp_b, kd=kd_b,
                        k_pos=20000.0, c_pos=30.0, k_align=kp_b, c_align=kd_b,
                        tau_max=float(gj.get('effort', j.effort if j.effort > 0 else o['default_effort'])),
                        omega_max=float(j.velocity if j.velocity > 0 else o['default_velocity']),
                        limits=(float(lim_b[0]), float(lim_b[1])) if lim_b else None,
                        rel_pose_quat=tuple(float(v) for v in _mat_to_quat(j.R_rel)),
                        implicit_coupling=True,
                    )
                )
                arm_b = float(gj.get('armature', j.armature if j.armature > 0 else o['default_armature']))
                if arm_b > 0.0:
                    armature[j.name] = arm_b
                if j.damping > 0.0:
                    damping[j.name] = float(j.damping)
                if j.friction > 0.0:
                    friction[j.name] = float(j.friction)
                continue
            is_pris = j.kind == 'prismatic'
            kp = gj.get('kp', j.kp if j.kp is not None else (o['kp_prismatic'] if is_pris else o['default_kp']))
            kd = gj.get('kd', j.kd if j.kd is not None else (o['kd_prismatic'] if is_pris else o['default_kd']))
            effort = float(gj.get('effort', j.effort if j.effort > 0 else o['default_effort']))
            vel = float(j.velocity if j.velocity > 0 else o['default_velocity'])
            lim = j.limits if (j.kind != 'continuous' and j.limits is not None and j.limits[1] > j.limits[0]) else None
            aid = -1
            if j.actuated and j.name not in mimic_followers:
                aid = len(actuators)
                lo, hi = j.ctrlrange or lim or ((-math.pi, math.pi) if not is_pris else (-1.0, 1.0))
                actuators.append(
                    ActuatorMeta(
                        name=j.name, act_type='joint', segment_norm=aid / max(n_act_total, 1), side=0.0,
                        min_cmd=float(lo), max_cmd=float(hi),
                        anchor_local=tuple(float(v) for v in j.anchor_a), axis_local=q_ax,
                        body_id=j.parent, dof_role='prismatic' if is_pris else 'revolute',
                    )
                )
            joints.append(
                JointEdgeSpec(
                    name=j.name, body_a=j.parent, body_b=j.child,
                    joint_type='prismatic' if is_pris else 'connector_revolute',
                    anchor_a=tuple(float(v) for v in j.anchor_a), anchor_b=tuple(float(v) for v in j.anchor_b),
                    axis_local=q_ax, actuator_idx=aid, kp=float(kp), kd=float(kd),
                    k_pos=15000.0, c_pos=25.0, k_align=40.0, c_align=0.3,
                    tau_max=effort, omega_max=vel, limits=(float(lim[0]), float(lim[1])) if lim else None,
                    rel_pose_quat=tuple(float(v) for v in _mat_to_quat(j.R_rel)), implicit_coupling=True,
                )
            )
            arm = float(gj.get('armature', j.armature if j.armature > 0 else o['default_armature']))
            if arm > 0.0:
                armature[j.name] = arm
            if j.damping > 0.0:
                damping[j.name] = float(j.damping)
            if j.friction > 0.0:
                friction[j.name] = float(j.friction)

        meta: dict[str, Any] = {
            'source': extra_meta.get('source', 'industrial'),
            'default_joint_pos': dict(qdef),
            'joint_armature': armature,
            'joint_damping': damping,
            'joint_friction': friction,
            'inertia_frames': frames,
            'capsule_colliders': colliders,
            'static_geoms': list(self.static_geoms),
            'warnings': list(self.warnings),
        }
        roots = [i for i, b in enumerate(self.bodies) if b.parent < 0]
        if roots:
            meta['default_root_height_m'] = float(P[roots[0]][2])
        meta.update({k: v for k, v in extra_meta.items() if k != 'source'})
        graph = RigidFlexGraph(
            name=self.name, bodies=bodies, beams=[], tendons=[], joints=joints,
            contact_sites=contact_sites, actuators=actuators, mesh_colliders=mesh_colliders,
            gravity=self.gravity, metadata=meta,
        )
        return graph, P, R, meta

    # -- equality resolution -------------------------------------------
    def make_equalities(
        self, raw: list[dict[str, Any]], P: list[np.ndarray], R: list[np.ndarray]
    ) -> list[EqualityDescriptor]:
        out: list[EqualityDescriptor] = []

        def bidx(n: str | None) -> int:
            if n is None or n == 'world' or n == '':
                return -1
            if n not in self.body_idx:
                raise KeyError(f'equality references unknown body {n!r}')
            return self.body_idx[n]

        def jidx(n: str | None) -> int:
            if not n:
                return -1
            if n not in self.joint_idx:
                raise KeyError(f'equality references unknown joint {n!r}')
            return self.joint_idx[n]

        for e in raw:
            kind = e['kind']
            ba, bb = bidx(e.get('body_a')), bidx(e.get('body_b'))
            ja, jb = jidx(e.get('joint_a')), jidx(e.get('joint_b'))
            d = EqualityDescriptor(
                kind=kind, name=e.get('name', ''), body_a=ba, body_b=bb, joint_a=ja, joint_b=jb,
                multiplier=float(e.get('multiplier', 1.0)), offset=float(e.get('offset', 0.0)),
                distance=float(e.get('distance', 0.0)), polycoef=tuple(e.get('polycoef', ())),
                joint_a_name=e.get('joint_a') or '', joint_b_name=e.get('joint_b') or '',
                body_a_name=e.get('body_a') or '', body_b_name=e.get('body_b') or '',
            )
            if 'erp' in e:
                d.erp = float(e['erp'])
            if kind in ('connect', 'weld', 'distance'):
                Pa = P[ba] if ba >= 0 else np.zeros(3)
                Ra = R[ba] if ba >= 0 else np.eye(3)
                Pb = P[bb] if bb >= 0 else np.zeros(3)
                Rb = R[bb] if bb >= 0 else np.eye(3)
                a_raw, b_raw = e.get('anchor_a'), e.get('anchor_b')
                if a_raw is None and b_raw is not None:
                    pw = Pb + Rb @ np.asarray(b_raw, dtype=np.float64)
                    anc_a = Ra.T @ (pw - Pa)
                    anc_b = np.asarray(b_raw, dtype=np.float64)
                else:
                    anc_a = np.asarray(a_raw if a_raw is not None else np.zeros(3), dtype=np.float64)
                    if b_raw is not None:
                        anc_b = np.asarray(b_raw, dtype=np.float64)
                    else:
                        pw = Pa + Ra @ anc_a
                        anc_b = Rb.T @ (pw - Pb)
                d.anchor_a = tuple(float(v) for v in anc_a)
                d.anchor_b = tuple(float(v) for v in anc_b)
                if kind == 'weld':
                    rel = e.get('relpose')
                    if rel is not None:
                        d.rel_pos = tuple(float(v) for v in rel[:3])
                        w, x, y, z = (float(v) for v in rel[3:7])
                        d.rel_quat_xyzw = (x, y, z, w)
                    else:
                        d.rel_pos = tuple(float(v) for v in Ra.T @ (Pb - Pa))
                        d.rel_quat_xyzw = tuple(float(v) for v in _mat_to_quat(Ra.T @ Rb))
                if kind == 'distance' and d.distance <= 0.0:
                    d.distance = float(np.linalg.norm((Pa + Ra @ anc_a) - (Pb + Rb @ anc_b)))
            if kind in ('mimic', 'joint_poly'):
                if ba < 0 and ja >= 0:
                    d.body_a = self.joints[ja].child
                if bb < 0 and jb >= 0:
                    d.body_b = self.joints[jb].child
            out.append(d)
        return out


def graph_forward_kinematics(
    graph: RigidFlexGraph, joint_pos: dict[str, float] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """World poses ``(pos (N,3), quat_xyzw (N,4))`` of every graph body spec frame at ``joint_pos``.

    Roots use their ``rest_pose_7d``; joint values default to ``graph.metadata['default_joint_pos']``.
    """
    qv = dict(graph.metadata.get('default_joint_pos', {}))
    if joint_pos:
        qv.update(joint_pos)
    n = len(graph.bodies)
    inc: dict[int, Any] = {j.body_b: j for j in graph.joints}
    P = np.zeros((n, 3))
    Rm = [np.eye(3) for _ in range(n)]
    for i, b in enumerate(graph.bodies):
        j = inc.get(i)
        if j is None:
            P[i] = np.asarray(b.rest_pose_7d[:3])
            Rm[i] = _quat_to_mat(b.rest_pose_7d[3:7])
            continue
        Rp, Pp = Rm[j.body_a], P[j.body_a]
        Rrel = _quat_to_mat(j.rel_pose_quat)
        ax = np.asarray(j.axis_local, dtype=np.float64)
        q = float(qv.get(j.name, 0.0))
        pj = Pp + Rp @ np.asarray(j.anchor_a)
        if j.joint_type == 'prismatic':
            pj = pj + Rp @ ax * q
            Rc = Rp @ Rrel
        elif j.joint_type in ('revolute', 'connector_revolute'):
            Rc = Rp @ Rrel @ _axis_angle_mat(Rrel.T @ ax, q)
        else:
            Rc = Rp @ Rrel
        P[i] = pj - Rc @ np.asarray(j.anchor_b)
        Rm[i] = Rc
    return P, np.asarray([_mat_to_quat(r) for r in Rm])


# ---------------------------------------------------------------------------
# Common option handling / file IO
# ---------------------------------------------------------------------------
def _read_xml(xml_or_path: str | Path) -> tuple[ET.Element, Path | None]:
    if isinstance(xml_or_path, Path) or (
        isinstance(xml_or_path, str) and not xml_or_path.lstrip().startswith('<')
    ):
        p = Path(xml_or_path)
        return ET.fromstring(p.read_bytes()), p.parent
    return ET.fromstring(str(xml_or_path).strip().encode('utf-8')), None


def _make_opts(**kw: Any) -> dict[str, Any]:
    o: dict[str, Any] = {
        'default_kp': 25.0, 'default_kd': 0.5, 'kp_prismatic': 800.0, 'kd_prismatic': 40.0,
        'default_armature': 0.0, 'default_effort': 100.0, 'default_velocity': 30.0,
        'joint_gains': None, 'mesh_collision': 'capsule', 'collision_mu': 0.8,
        'settle_on_ground': True, 'root_pos': None, 'ground_clearance': 0.002, 'min_mass': 1e-3,
        'virtual_mass': 1e-3, 'virtual_inertia': 1e-6,
    }
    o.update({k: v for k, v in kw.items() if v is not None or k in ('root_pos',)})
    return o


def _resolve_mesh_path(filename: str, base_dir: Path | None, mesh_dir: str | Path | None) -> Path | None:
    fn = filename.strip()
    if fn.startswith('file://'):
        fn = fn[len('file://'):]
    rel = fn
    if fn.startswith('package://'):
        rel = fn[len('package://'):]
        parts = rel.split('/', 1)
        rel = parts[1] if len(parts) > 1 else parts[0]
    rel_p = Path(rel)
    cands: list[Path] = []
    if rel_p.is_absolute():
        cands.append(rel_p)
    dirs: list[Path] = []
    if mesh_dir is not None:
        dirs.append(Path(mesh_dir))
    if base_dir is not None:
        dirs += [base_dir, base_dir.parent]
    dirs.append(Path.cwd())
    for d in dirs:
        cands.append(d / rel_p)
        cands.append(d / rel_p.name)
        if rel_p.parts and rel_p.parts[0].lower() == 'meshes':
            cands.append(d / Path(*rel_p.parts[1:]))
    for c in cands:
        try:
            if c.is_file():
                return c
        except OSError:
            continue
    return None


def _pack_bundle(
    asm: _Assembler,
    graph: RigidFlexGraph,
    P: list[np.ndarray],
    R: list[np.ndarray],
    raw_eq: list[dict[str, Any]],
    meshes: dict[str, MeshData],
    meta: dict[str, Any],
    tendons: list[TendonSpec] | None = None,
    sensors: list[SensorSpec] | None = None,
    hfields: list[Any] | None = None,
) -> AssetBundle:
    equalities = asm.make_equalities(raw_eq, P, R)
    bmeta = dict(meta)
    bmeta['warnings'] = list(asm.warnings)
    bmeta['inertia_frames'] = graph.metadata.get('inertia_frames', {})
    bmeta['n_bodies'] = len(graph.bodies)
    graph.metadata['n_equalities'] = len(equalities)
    graph.metadata['equality_constraints'] = [e.to_constraint_dict() for e in equalities]
    graph.metadata['equalities'] = [
        {'kind': e.kind, 'name': e.name, 'joint_a': e.joint_a_name, 'joint_b': e.joint_b_name,
         'body_a': e.body_a_name, 'body_b': e.body_b_name}
        for e in equalities
    ]
    graph.metadata['warnings'] = list(asm.warnings)
    return AssetBundle(
        graph=graph, equalities=equalities, meshes=meshes, sensors=sensors or [],
        tendons=tendons or [], metadata=bmeta, hfields=hfields or [],
    )


def _topo_order(names: list[str], parent_of: dict[str, str | None]) -> list[str]:
    done: set[str] = set()
    order: list[str] = []
    remaining = list(names)
    while remaining:
        progressed = False
        nxt: list[str] = []
        for n in remaining:
            p = parent_of.get(n)
            if p is None or p in done:
                order.append(n)
                done.add(n)
                progressed = True
            else:
                nxt.append(n)
        if not progressed:
            raise ValueError(f'kinematic cycle among links {nxt[:4]}')
        remaining = nxt
    return order


# ---------------------------------------------------------------------------
# URDF front-end
# ---------------------------------------------------------------------------
def load_industrial_urdf(
    xml_or_path: str | Path,
    mesh_dir: str | Path | None = None,
    *,
    fixed_base: bool | None = None,
    default_joint_pos: dict[str, float] | None = None,
    joint_gains: dict[str, dict[str, float]] | None = None,
    **options: Any,
) -> AssetBundle:
    """Parse a vendor URDF (string or path) into an :class:`AssetBundle`.

    Extracted: link inertials with full ``ixy/ixz/iyz`` + ``<origin rpy>`` rotation, ``<mimic>`` joints,
    optional ``<loop_joint type="connect">`` loop closures, collision primitives and ``<mesh>`` geometry
    (``package://`` / ``file://`` / relative paths resolved against ``mesh_dir`` and the URDF folder).

    ``options``: ``default_kp``, ``default_kd``, ``kp_prismatic``, ``kd_prismatic``, ``default_armature``,
    ``default_effort``, ``default_velocity``, ``mesh_collision`` (``capsule|sphere|none``),
    ``collision_mu``, ``settle_on_ground``, ``root_pos``, ``ground_clearance``, ``min_mass``.
    """
    root, base_dir = _read_xml(xml_or_path)
    if root.tag != 'robot':
        raise ValueError(f'not a URDF document (root <{root.tag}>)')
    opts = _make_opts(joint_gains=joint_gains, **options)
    mu_def = float(opts['collision_mu'])
    name = root.attrib.get('name', 'urdf_robot')

    # URDF-Flex (``<beam>`` / ``<tendon>``): structural graph via the Flex loader, extras added here.
    if root.find('beam') is not None or root.find('tendon') is not None:
        return _load_flex_urdf(root, name, base_dir, mesh_dir)

    link_nodes = root.findall('link')
    joint_nodes = root.findall('joint')
    fixed_links = {el.attrib.get('link', '') for el in root.findall('fixed_base')}
    parent_of: dict[str, str | None] = {ln.attrib['name']: None for ln in link_nodes}
    jrec: dict[str, ET.Element] = {}
    child_joint: dict[str, ET.Element] = {}
    for jn in joint_nodes:
        pn, cn = jn.find('parent'), jn.find('child')
        if pn is None or cn is None:
            continue
        child_joint[cn.attrib['link']] = jn
        if jn.attrib.get('type', 'revolute').lower() == 'floating':
            continue
        parent_of[cn.attrib['link']] = pn.attrib['link']
        jrec[jn.attrib.get('name', '')] = jn
    order = _topo_order([ln.attrib['name'] for ln in link_nodes], parent_of)
    lnode_by_name = {ln.attrib['name']: ln for ln in link_nodes}

    asm = _Assembler(name, (0.0, 0.0, -9.81), opts)
    meshes: dict[str, MeshData] = {}
    missing: list[str] = []
    mesh_cache: dict[tuple[str, tuple[float, ...]], MeshData] = {}

    def load_urdf_mesh(filename: str, scale: np.ndarray) -> MeshData | None:
        key = (filename, tuple(float(s) for s in scale))
        if key in mesh_cache:
            return mesh_cache[key]
        pth = _resolve_mesh_path(filename, base_dir, mesh_dir)
        if pth is None or pth.suffix.lower() not in ('.stl', '.obj'):
            missing.append(filename)
            asm.warnings.append(f'mesh {filename!r} not found/unsupported; using sphere proxy')
            return None
        md = load_mesh_file(pth, scale, name=filename)
        mesh_cache[key] = md
        meshes[filename if filename not in meshes else f'{filename}#{len(meshes)}'] = md
        return md

    for lname in order:
        ln = lnode_by_name[lname]
        body = _Body(name=lname)
        inert = ln.find('inertial')
        if inert is not None:
            orig = inert.find('origin')
            com = _floats(orig.attrib.get('xyz') if orig is not None else None, (0, 0, 0))
            R_in = _rpy_to_mat(_floats(orig.attrib.get('rpy') if orig is not None else None, (0, 0, 0)))
            mn = inert.find('mass')
            mass = float(mn.attrib.get('value', '0')) if mn is not None else 0.0
            inn = inert.find('inertia')
            if inn is not None:
                a = {k: float(inn.attrib.get(k, '0')) for k in ('ixx', 'ixy', 'ixz', 'iyy', 'iyz', 'izz')}
                I_loc = np.array(
                    [[a['ixx'], a['ixy'], a['ixz']], [a['ixy'], a['iyy'], a['iyz']], [a['ixz'], a['iyz'], a['izz']]]
                )
                body.I = R_in @ I_loc @ R_in.T
                body.has_inertia = mass > 0.0
            body.mass, body.com = mass, np.asarray(com, dtype=np.float64)
        for k, col in enumerate(ln.findall('collision')):
            ge = col.find('geometry')
            if ge is None:
                continue
            orig = col.find('origin')
            g = _Geom(
                kind='sphere', name=col.attrib.get('name', ''),
                pos=np.asarray(_floats(orig.attrib.get('xyz') if orig is not None else None, (0, 0, 0))),
                R=_rpy_to_mat(_floats(orig.attrib.get('rpy') if orig is not None else None, (0, 0, 0))),
                mu=float(col.attrib['mu']) if 'mu' in col.attrib else mu_def,
            )
            if ge.find('sphere') is not None:
                g.kind, g.size = 'sphere', np.array([float(ge.find('sphere').attrib.get('radius', '0.02'))])
            elif ge.find('capsule') is not None:
                e = ge.find('capsule')
                g.kind = 'capsule'
                g.size = np.array([float(e.attrib.get('radius', '0.02')), 0.5 * float(e.attrib.get('length', '0.1'))])
            elif ge.find('cylinder') is not None:
                e = ge.find('cylinder')
                g.kind = 'cylinder'
                g.size = np.array([float(e.attrib.get('radius', '0.02')), 0.5 * float(e.attrib.get('length', '0.1'))])
            elif ge.find('box') is not None:
                g.kind = 'box'
                g.size = 0.5 * _floats(ge.find('box').attrib.get('size'), (0.04, 0.04, 0.04))
            elif ge.find('mesh') is not None:
                me = ge.find('mesh')
                sc = _floats(me.attrib.get('scale'), (1, 1, 1))
                sc = np.broadcast_to(sc, (3,)).copy() if sc.size in (1, 3) else np.ones(3)
                md = load_urdf_mesh(me.attrib.get('filename', ''), sc)
                if md is None:
                    g.kind, g.size = 'sphere', np.array([max(0.025 * float(np.max(np.abs(sc))), 0.005)])
                else:
                    g.kind, g.mesh = 'mesh', md
            else:
                continue
            body.geoms.append(g)
        for vis in ln.findall('visual'):
            ge = vis.find('geometry')
            me = ge.find('mesh') if ge is not None else None
            if me is not None and me.attrib.get('filename'):
                sc = _floats(me.attrib.get('scale'), (1, 1, 1))
                sc = np.broadcast_to(sc, (3,)).copy() if sc.size in (1, 3) else np.ones(3)
                load_urdf_mesh(me.attrib['filename'], sc)
        # root pose (URDF-Flex style link attributes) / fixed-ness
        if parent_of[lname] is None:
            body.root_pos = np.asarray(_floats(ln.attrib.get('xyz'), (0, 0, 0)))
            body.root_R = _rpy_to_mat(_floats(ln.attrib.get('rpy'), (0, 0, 0)))
            if lname in fixed_links:
                body.fixed = True
            elif fixed_base is not None:
                body.fixed = bool(fixed_base)
            else:
                body.fixed = lname.lower() in ('world', 'base_fixed')
        bi = asm.add_body(body)
        jn = child_joint.get(lname)
        if jn is None or parent_of[lname] is None:
            if jn is not None and jn.attrib.get('type', '').lower() == 'floating':
                o = jn.find('origin')
                body.root_pos = np.asarray(_floats(o.attrib.get('xyz') if o is not None else None, (0, 0, 0)))
                body.root_R = _rpy_to_mat(_floats(o.attrib.get('rpy') if o is not None else None, (0, 0, 0)))
                asm.warnings.append(f"floating joint on {lname!r}: treated as a free root (parent pose ignored)")
            continue
        jtype = jn.attrib.get('type', 'revolute').lower()
        o = jn.find('origin')
        xyz = np.asarray(_floats(o.attrib.get('xyz') if o is not None else None, (0, 0, 0)))
        R_rel = _rpy_to_mat(_floats(o.attrib.get('rpy') if o is not None else None, (0, 0, 0)))
        ax_el = jn.find('axis')
        axis = _unit(_floats(ax_el.attrib.get('xyz') if ax_el is not None else None, (1, 0, 0)), (1.0, 0.0, 0.0))
        lim = jn.find('limit')
        dyn = jn.find('dynamics')
        kind = {'revolute': 'revolute', 'continuous': 'continuous', 'prismatic': 'prismatic'}.get(jtype, 'fixed')
        if jtype in ('planar',):
            asm.warnings.append(f'planar joint {jn.attrib.get("name")!r} treated as fixed')
        limits = None
        if lim is not None and kind in ('revolute', 'prismatic'):
            limits = (float(lim.attrib.get('lower', '0')), float(lim.attrib.get('upper', '0')))
        mim = jn.find('mimic')
        j = _Joint(
            name=jn.attrib.get('name', f'joint_{len(asm.joints)}'), kind=kind,
            parent=asm.body_idx[parent_of[lname]], child=bi, anchor_a=xyz, anchor_b=np.zeros(3),
            R_rel=R_rel, axis_parent=R_rel @ axis, limits=limits,
            effort=float(lim.attrib.get('effort', '0')) if lim is not None else 0.0,
            velocity=float(lim.attrib.get('velocity', '0')) if lim is not None else 0.0,
            damping=float(dyn.attrib.get('damping', '0')) if dyn is not None else 0.0,
            armature=float(dyn.attrib.get('armature', '0')) if dyn is not None else 0.0,
            friction=float(dyn.attrib.get('friction', '0')) if dyn is not None else 0.0,
            kp=float(dyn.attrib['kp']) if dyn is not None and 'kp' in dyn.attrib else None,
            kd=float(dyn.attrib['kd']) if dyn is not None and 'kd' in dyn.attrib else None,
            mimic=(
                (mim.attrib['joint'], float(mim.attrib.get('multiplier', '1')), float(mim.attrib.get('offset', '0')))
                if mim is not None else None
            ),
            actuated=not (dyn is not None and _truthy(dyn.attrib.get('passive'), False)),
        )
        asm.add_joint(j)

    # constraints
    raw_eq: list[dict[str, Any]] = []
    for j in asm.joints:
        if j.mimic is not None:
            raw_eq.append(
                {'kind': 'mimic', 'name': f'mimic_{j.name}', 'joint_a': j.mimic[0], 'joint_b': j.name,
                 'multiplier': j.mimic[1], 'offset': j.mimic[2]}
            )
    for lj in root.findall('loop_joint'):
        l1, l2 = lj.find('link1'), lj.find('link2')
        if l1 is None or l2 is None:
            continue
        raw_eq.append(
            {
                'kind': lj.attrib.get('type', 'connect').lower(), 'name': lj.attrib.get('name', ''),
                'body_a': l1.attrib['link'], 'body_b': l2.attrib['link'],
                'anchor_a': _floats(l1.attrib.get('xyz'), (0, 0, 0)), 'anchor_b': _floats(l2.attrib.get('xyz'), (0, 0, 0)),
            }
        )

    dpos: dict[str, float] = {}
    dp_el = root.find('default_pose')
    if dp_el is not None:
        for je in dp_el.findall('joint'):
            dpos[je.attrib['name']] = float(je.attrib['value'])
    if default_joint_pos:
        dpos.update({k: float(v) for k, v in default_joint_pos.items()})

    meta = {'source': 'urdf', 'path': str(xml_or_path) if base_dir is not None else '', 'missing_meshes': missing,
            'n_meshes': len(meshes)}
    graph, P, R, gmeta = asm.finalize(dpos, meta)
    graph.metadata['source'] = 'urdf'
    return _pack_bundle(asm, graph, P, R, raw_eq, meshes, meta)


def _load_flex_urdf(root: ET.Element, name: str, base_dir: Path | None, mesh_dir: Any) -> AssetBundle:
    """URDF-Flex (``<beam>``/``<tendon>``): structural graph from the Flex loader + mimic/mesh extras."""
    from flexgraph.graph import load_graph_from_urdf

    graph = load_graph_from_urdf(ET.tostring(root, encoding='unicode'))
    idx = {j.name: i for i, j in enumerate(graph.joints)}
    eq: list[EqualityDescriptor] = []
    for jn in root.findall('joint'):
        mim = jn.find('mimic')
        if mim is not None and jn.attrib.get('name') in idx and mim.attrib['joint'] in idx:
            eq.append(
                EqualityDescriptor(
                    kind='mimic', name=f"mimic_{jn.attrib['name']}", joint_a=idx[mim.attrib['joint']],
                    joint_b=idx[jn.attrib['name']], multiplier=float(mim.attrib.get('multiplier', '1')),
                    offset=float(mim.attrib.get('offset', '0')), joint_a_name=mim.attrib['joint'],
                    joint_b_name=jn.attrib['name'],
                )
            )
    for k, bnode in enumerate(root.findall('beam')):
        np_attr = bnode.attrib.get('node_poses')
        if np_attr and k < len(graph.beams):
            arr = _floats(np_attr).reshape(-1, 7)
            graph.beams[k].node_poses_7d = [tuple(float(v) for v in row) for row in arr]
            graph.beams[k].n_elem = len(arr) - 1
    return AssetBundle(graph=graph, equalities=eq, metadata={'source': 'urdf_flex', 'warnings': []})


# ---------------------------------------------------------------------------
# MJCF front-end
# ---------------------------------------------------------------------------
def _truthy(s: str | None, default: bool = False) -> bool:
    if s is None:
        return default
    return s.strip().lower() in ('true', '1', 'yes')


def load_industrial_mjcf(
    xml_or_path: str | Path,
    mesh_dir: str | Path | None = None,
    *,
    default_joint_pos: dict[str, float] | None = None,
    joint_gains: dict[str, dict[str, float]] | None = None,
    default_key: str | None = 'home',
    tendons_in_graph: bool = False,
    settle_on_ground: bool | None = None,
    **options: Any,
) -> AssetBundle:
    """Parse a MuJoCo MJCF model (string or path) into an :class:`AssetBundle`.

    Supports ``<default>`` classes / ``childclass``, every orientation encoding (``quat``, ``euler`` honouring
    ``compiler/eulerseq``, ``axisangle``, ``xyaxes``, ``zaxis``), ``fullinertia`` / ``diaginertia`` with
    inertial-frame rotation, inertia inferred from geoms (incl. polyhedral meshes), multi-joint bodies
    (zero-DoF virtual links), ``<freejoint>``, ``<asset><mesh>`` (files or inline ``vertex``/``face``),
    ``<equality>`` (``connect``/``weld``/``joint``/``distance``), ``<tendon>`` (``spatial``/``fixed``),
    ``<sensor>`` and ``<keyframe>`` default poses.

    ``settle_on_ground=None`` keeps the authored root pose; ``True`` lowers a floating root until its lowest
    collider touches ``z = ground_clearance``.
    """
    root, base_dir = _read_xml(xml_or_path)
    if root.tag != 'mujoco':
        raise ValueError(f'not an MJCF document (root <{root.tag}>)')
    opts = _make_opts(joint_gains=joint_gains, settle_on_ground=bool(settle_on_ground), **options)
    name = root.attrib.get('model', 'mjcf_model')
    comp = root.find('compiler')
    degrees = not (comp is not None and comp.attrib.get('angle', 'degree') == 'radian')
    eulerseq = comp.attrib.get('eulerseq', 'xyz') if comp is not None else 'xyz'
    autolimits = _truthy(comp.attrib.get('autolimits') if comp is not None else None, True)
    infer_always = (comp is not None and comp.attrib.get('inertiafromgeom', 'auto').lower() == 'true')
    meshdir = comp.attrib.get('meshdir') if comp is not None else None
    ang = math.pi / 180.0 if degrees else 1.0
    opt = root.find('option')
    gravity = _floats(opt.attrib.get('gravity') if opt is not None else None, (0.0, 0.0, -9.81))
    mu_def = float(opts['collision_mu'])

    # ---- <default> classes ------------------------------------------------
    classes: dict[str, dict[str, dict[str, str]]] = {}

    def collect(dn: ET.Element, parent_cfg: dict[str, dict[str, str]]) -> None:
        cfg = {t: dict(a) for t, a in parent_cfg.items()}
        for ch in dn:
            if ch.tag != 'default':
                cfg.setdefault(ch.tag, {}).update(ch.attrib)
        classes[dn.attrib.get('class', '__root__')] = cfg
        for sub in dn.findall('default'):
            collect(sub, cfg)

    top_def = root.find('default')
    if top_def is not None:
        collect(top_def, {})

    def merged(el: ET.Element, cur_class: str | None, tag: str | None = None) -> dict[str, str]:
        t = tag or el.tag
        out: dict[str, str] = {}
        out.update(classes.get('__root__', {}).get(t, {}))
        if cur_class and cur_class in classes:
            out.update(classes[cur_class].get(t, {}))
        ec = el.attrib.get('class')
        if ec and ec in classes:
            out.update(classes[ec].get(t, {}))
        out.update(el.attrib)
        return out

    def orient(attrs: dict[str, str]) -> np.ndarray:
        R = parse_mjcf_orientation(attrs, degrees=degrees, eulerseq=eulerseq)
        return np.eye(3) if R is None else R

    # ---- assets -----------------------------------------------------------
    asm = _Assembler(name, tuple(gravity.tolist()), opts)
    mesh_assets: dict[str, tuple[MeshData | None, np.ndarray]] = {}
    meshes: dict[str, MeshData] = {}
    missing: list[str] = []
    eff_mesh_dir: str | Path | None = mesh_dir
    if eff_mesh_dir is None and meshdir and base_dir is not None:
        eff_mesh_dir = base_dir / meshdir
    hfield_assets: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    asset_el = root.find('asset')
    if asset_el is not None:
        for he in asset_el.findall('hfield'):
            ha = merged(he, None, 'hfield')
            hname = ha.get('name', f'hfield_{len(hfield_assets)}')
            hsize = _floats(ha.get('size'), (1.0, 1.0, 1.0, 0.1))
            if hsize.size < 4:
                hsize = np.pad(hsize, (0, 4 - hsize.size))
            h_norm: np.ndarray | None = None
            if 'elevation' in ha:
                nr = int(float(ha.get('nrow', '0')))
                nc = int(float(ha.get('ncol', '0')))
                raw_e = _floats(ha['elevation'])
                if nr > 0 and nc > 0 and raw_e.size >= nr * nc:
                    arr = raw_e[: nr * nc].reshape(nr, nc).astype(np.float64)
                    emin, emax = float(arr.min()), float(arr.max())
                    if emax - emin > 1e-12:
                        arr = (arr - emin) / (emax - emin)
                    else:
                        arr = np.zeros_like(arr)
                    # XML rows run top-to-bottom (+y to -y), MuJoCo heightfield runs -y to +y
                    h_norm = arr[::-1, :].T.copy()  # (Nx=ncol, Ny=nrow)
            elif 'file' in ha:
                pth = _resolve_mesh_path(ha['file'], base_dir, eff_mesh_dir)
                if pth is not None:
                    if pth.suffix.lower() == '.png':
                        try:
                            from PIL import Image

                            img = Image.open(pth).convert('L')
                            arr = np.asarray(img, dtype=np.float64) / 255.0
                            h_norm = arr[::-1, :].T.copy()
                        except Exception as exc:
                            asm.warnings.append(f'hfield {hname!r} PNG load failed: {exc}')
                    elif pth.suffix.lower() == '.hfield':
                        raw = pth.read_bytes()
                        if len(raw) >= 8:
                            nr, nc = struct.unpack('<ii', raw[:8])
                            arr = np.frombuffer(raw[8 : 8 + 4 * nr * nc], dtype=np.float32).reshape(nr, nc).astype(np.float64)
                            h_norm = np.clip(arr, 0.0, 1.0).T.copy()
            if h_norm is not None:
                hfield_assets[hname] = (h_norm, hsize[:4].copy())
            else:
                asm.warnings.append(f'hfield asset {hname!r} could not be loaded')
        for me in asset_el.findall('mesh'):
            ma = merged(me, None, 'mesh')
            sc = _floats(ma.get('scale'), (1, 1, 1))
            sc = np.broadcast_to(sc, (3,)).copy() if sc.size in (1, 3) else np.ones(3)
            fname = ma.get('file')
            mname = ma.get('name') or (Path(fname).stem if fname else f'mesh_{len(mesh_assets)}')
            md: MeshData | None = None
            if 'vertex' in ma and 'face' in ma:
                V = _floats(ma['vertex']).reshape(-1, 3)
                F = np.asarray(_floats(ma['face']), dtype=np.int64).reshape(-1, 3)
                md = MeshData(name=mname, vertices=V * sc, faces=F, path='<inline>').fit()
            elif fname:
                pth = _resolve_mesh_path(fname, base_dir, eff_mesh_dir)
                if pth is not None and pth.suffix.lower() in ('.stl', '.obj'):
                    md = load_mesh_file(pth, sc, name=mname)
                else:
                    missing.append(fname)
                    asm.warnings.append(f'mesh asset {mname!r} ({fname}) not found/unsupported; sphere proxy used')
            mesh_assets[mname] = (md, sc)
            if md is not None:
                meshes[mname] = md

    # ---- bodies -----------------------------------------------------------
    geom_owner: dict[str, tuple[int, np.ndarray]] = {}
    qpos_layout: list[tuple[str, str]] = []
    world_idx: list[int] = []
    flexcomps: list[dict[str, Any]] = []
    hfields: list[Any] = []

    def parse_flexcomp(fc: ET.Element, parent_name: str) -> dict[str, Any]:
        fa = merged(fc, None, 'flexcomp')
        return {
            'name': fa.get('name', f'flexcomp_{len(flexcomps)}'),
            'type': fa.get('type', 'grid'),
            'parent_body': parent_name,
            'pos': _floats(fa.get('pos'), (0.0, 0.0, 0.0)).tolist(),
            'count': [int(round(v)) for v in _floats(fa.get('count'), (2, 2, 2)).tolist()],
            'spacing': _floats(fa.get('spacing'), (0.05, 0.05, 0.05)).tolist(),
            'dim': int(float(fa.get('dim', '2'))),
            'radius': float(fa.get('radius', '0.005')),
            'mass': float(fa['mass']) if 'mass' in fa else None,
            'dof': fa.get('dof', 'full'),
        }

    def ensure_world() -> int:
        if not world_idx:
            w = _Body(name='world', fixed=True, mass=1.0, I=np.eye(3) * 1e-2, has_inertia=True)
            world_idx.append(asm.add_body(w))
        return world_idx[0]

    def parse_geom(gnode: ET.Element, cur_class: str | None, bname: str, k: int) -> _Geom | None:
        ga = merged(gnode, cur_class, 'geom')
        gtype = ga.get('type', 'sphere').lower()
        size = _floats(ga.get('size'), (0.02,))
        pos = np.asarray(_floats(ga.get('pos'), (0, 0, 0)), dtype=np.float64)
        R = orient(ga)
        if 'fromto' in ga and gtype in ('capsule', 'cylinder', 'box', 'ellipsoid'):
            ft = _floats(ga['fromto'])
            d = ft[3:6] - ft[:3]
            half = 0.5 * float(np.linalg.norm(d))
            pos = 0.5 * (ft[:3] + ft[3:6])
            R = _min_rotation_z_to(d) if gtype in ('capsule', 'cylinder') else R
            if gtype in ('capsule', 'cylinder'):
                size = np.array([float(size[0]), half])
        if gtype in ('capsule', 'cylinder') and size.size < 2:
            size = np.array([float(size[0]), 0.05])
        contype = int(float(ga.get('contype', '1')))
        conaff = int(float(ga.get('conaffinity', '1')))
        fr = _floats(ga.get('friction'), (1.0, 0.005, 0.0001))
        g_cd = int(float(ga['condim'])) if 'condim' in ga else None
        g_sr = tuple(float(v) for v in _floats(ga['solref'])[:2]) if 'solref' in ga else None
        g_si = tuple(float(v) for v in _floats(ga['solimp'])[:5]) if 'solimp' in ga else None
        g = _Geom(
            kind='sphere', name=ga.get('name', ''), pos=pos, R=R, size=size,
            collides=(contype != 0) or (conaff != 0), mu=float(fr[0]) if fr.size else mu_def,
            mass=float(ga['mass']) if 'mass' in ga else None,
            density=float(ga.get('density', '1000')),
            condim=g_cd,
            solref=g_sr if (g_sr is not None and len(g_sr) >= 2) else None,
            solimp=g_si if (g_si is not None and len(g_si) >= 1) else None,
        )
        if gtype in ('sphere', 'capsule', 'cylinder', 'box', 'ellipsoid', 'plane'):
            g.kind = gtype
            if gtype == 'sphere' and size.size < 1:
                g.size = np.array([0.02])
        elif gtype == 'mesh':
            mn = ga.get('mesh', '')
            md, _sc = mesh_assets.get(mn, (None, np.ones(3)))
            if md is None:
                g.kind, g.size = 'sphere', np.array([0.025 * float(np.max(np.abs(_sc)))])
            else:
                g.kind, g.mesh = 'mesh', md
        elif gtype == 'hfield':
            hn = ga.get('hfield', '')
            if hn in hfield_assets:
                h_norm, hsize = hfield_assets[hn]
                from flexgraph.sdf_world import GridHeightFieldSDF

                hfields.append(GridHeightFieldSDF.from_mjcf_hfield(h_norm, hsize, pos=pos))
            else:
                asm.warnings.append(f'geom references unknown hfield {hn!r}')
            return None
        else:
            asm.warnings.append(f'geom type {gtype!r} unsupported on body {bname!r}; skipped')
            return None
        return g

    def walk(bnode: ET.Element, parent_idx: int, cur_class: str | None) -> None:
        child_class = bnode.attrib.get('childclass', cur_class)
        bname = bnode.attrib.get('name', f'body_{len(asm.bodies)}')
        lpos = np.asarray(_floats(bnode.attrib.get('pos'), (0, 0, 0)), dtype=np.float64)
        R_l = orient(dict(bnode.attrib))
        free = bnode.find('freejoint') is not None or any(
            merged(j, child_class, 'joint').get('type') == 'free' for j in bnode.findall('joint')
        )
        jnodes = [j for j in bnode.findall('joint') if merged(j, child_class, 'joint').get('type') != 'free']

        body = _Body(name=bname)
        # geoms
        for k, gn in enumerate(bnode.findall('geom')):
            g = parse_geom(gn, child_class, bname, k)
            if g is not None:
                body.geoms.append(g)
        # inertia
        in_el = bnode.find('inertial')
        if in_el is not None and not infer_always:
            ia = merged(in_el, child_class, 'inertial')
            R_i = orient(ia)
            if 'fullinertia' in ia:
                f = _floats(ia['fullinertia'])
                I_loc = np.array([[f[0], f[3], f[4]], [f[3], f[1], f[5]], [f[4], f[5], f[2]]])
            else:
                I_loc = np.diag(_floats(ia.get('diaginertia'), (1e-4, 1e-4, 1e-4)))
            body.mass = float(ia.get('mass', '0'))
            body.com = np.asarray(_floats(ia.get('pos'), (0, 0, 0)), dtype=np.float64)
            body.I = R_i @ I_loc @ R_i.T
            body.has_inertia = body.mass > 0.0
        else:
            _infer_body_inertia(body)

        n_before = len(asm.bodies)
        top = parent_idx < 0
        real_idx: int
        if free:
            body.root_pos, body.root_R, body.fixed = lpos, R_l, False
            real_idx = asm.add_body(body)
            qpos_layout.append(('free', bname))
        elif not jnodes:
            if top:
                body.root_pos, body.root_R, body.fixed = lpos, R_l, True
                real_idx = asm.add_body(body)
            else:
                real_idx = asm.add_body(body)
                asm.add_joint(
                    _Joint(
                        name=f'{bname}_weld', kind='fixed', parent=parent_idx, child=real_idx,
                        anchor_a=lpos, anchor_b=np.zeros(3), R_rel=R_l, axis_parent=np.array([0.0, 0.0, 1.0]),
                        actuated=False,
                    )
                )
        else:
            cur_parent = ensure_world() if top else parent_idx
            prev_jpos = np.zeros(3)
            for k, jn in enumerate(jnodes):
                ja = merged(jn, child_class, 'joint')
                jtype = ja.get('type', 'hinge').lower()
                jpos = np.asarray(_floats(ja.get('pos'), (0, 0, 0)), dtype=np.float64)
                axis = _unit(_floats(ja.get('axis'), (0, 0, 1)))
                last = k == len(jnodes) - 1
                if last:
                    child = body
                else:
                    child = _Body(
                        name=f'{bname}__v{k}', mass=float(opts['virtual_mass']),
                        I=np.eye(3) * float(opts['virtual_inertia']), has_inertia=True, virtual=True,
                    )
                cidx = asm.add_body(child)
                if k == 0:
                    anchor_a, R_rel, axis_parent = lpos + R_l @ jpos, R_l, R_l @ axis
                else:
                    anchor_a, R_rel, axis_parent = jpos - prev_jpos, np.eye(3), axis
                kind = {'hinge': 'revolute', 'slide': 'prismatic', 'ball': 'ball'}.get(jtype, 'revolute')
                sc = 1.0 if kind == 'prismatic' else ang
                ref = float(ja.get('ref', '0')) * sc
                lim = None
                limited = ja.get('limited', 'auto').lower()
                if 'range' in ja and (limited == 'true' or (limited == 'auto' and autolimits)):
                    rv = _floats(ja['range'])
                    lim = (float(rv[0]) * sc - ref, float(rv[1]) * sc - ref)
                jname = ja.get('name') or f'{bname}_joint{k}'
                kp_stiff = float(ja['stiffness']) if 'stiffness' in ja else None
                asm.add_joint(
                    _Joint(
                        name=jname, kind=kind, parent=cur_parent, child=cidx, anchor_a=anchor_a,
                        anchor_b=jpos if last else np.zeros(3), R_rel=R_rel, axis_parent=axis_parent,
                        limits=lim, kp=kp_stiff, damping=float(ja.get('damping', '0')), armature=float(ja.get('armature', '0')),
                        friction=float(ja.get('frictionloss', '0')), ref=0.0, actuated=True,
                    )
                )
                asm.joints[-1].friction = float(ja.get('frictionloss', '0'))
                qpos_layout.append(('joint:' + kind, jname))
                if ref != 0.0:
                    asm.warnings.append(f'joint {jname!r} ref={ref:g}: tree zero is the reference configuration')
                cur_parent, prev_jpos = cidx, jpos
            real_idx = cur_parent
        # sites & geoms registry (attached to the real body)
        for sn in bnode.findall('site'):
            sa = merged(sn, child_class, 'site')
            if sa.get('name'):
                asm.sites[sa['name']] = (real_idx, np.asarray(_floats(sa.get('pos'), (0, 0, 0))), orient(sa))
        for g in body.geoms:
            if g.name:
                geom_owner[g.name] = (real_idx, g.pos.copy())
        for fc in bnode.findall('flexcomp'):
            flexcomps.append(parse_flexcomp(fc, bname))
        for _comp in bnode.findall('composite'):
            asm.warnings.append(
                f'body {bname!r}: deprecated MJCF <composite> removed in MuJoCo 4.x; migrate to <flexcomp>'
            )
        for sub in bnode.findall('body'):
            walk(sub, real_idx, child_class)
        _ = n_before

    wb = root.find('worldbody')
    if wb is not None:
        for gn in wb.findall('geom'):
            g = parse_geom(gn, None, 'world', 0)
            if g is not None:
                asm.static_geoms.append(
                    {'body': 'world', 'kind': g.kind, 'size': g.size.tolist(), 'pos': g.pos.tolist(),
                     'name': g.name}
                )
        for sn in wb.findall('site'):
            sa = merged(sn, None, 'site')
            if sa.get('name'):
                asm.sites[sa['name']] = (ensure_world(), np.asarray(_floats(sa.get('pos'), (0, 0, 0))), orient(sa))
        for fc in wb.findall('flexcomp'):
            flexcomps.append(parse_flexcomp(fc, 'world'))
        for _comp in wb.findall('composite'):
            asm.warnings.append(
                'worldbody: deprecated MJCF <composite> removed in MuJoCo 4.x; migrate to <flexcomp>'
            )
        for tb in wb.findall('body'):
            walk(tb, -1, None)

    # ---- <contact> (exclude / pair) --------------------------------------
    contact_excludes: list[tuple[str, str]] = []
    contact_pairs: list[dict[str, Any]] = []
    con_el = root.find('contact')
    if con_el is not None:
        for ce in con_el:
            if ce.tag == 'exclude':
                b1 = ce.attrib.get('body1', '').strip()
                b2 = ce.attrib.get('body2', '').strip()
                if b1 and b2:
                    contact_excludes.append((b1, b2))
            elif ce.tag == 'pair':
                ca = merged(ce, None, 'pair')
                pd: dict[str, Any] = {
                    'name': ca.get('name', ''),
                    'geom1': ca.get('geom1', ''),
                    'geom2': ca.get('geom2', ''),
                }
                if 'condim' in ca:
                    pd['condim'] = int(float(ca['condim']))
                if 'friction' in ca:
                    pd['friction'] = tuple(float(v) for v in _floats(ca['friction']))
                if 'solref' in ca:
                    pd['solref'] = tuple(float(v) for v in _floats(ca['solref']))
                if 'solimp' in ca:
                    pd['solimp'] = tuple(float(v) for v in _floats(ca['solimp']))
                contact_pairs.append(pd)

    # ---- <equality> -------------------------------------------------------
    raw_eq: list[dict[str, Any]] = []
    eq_el = root.find('equality')
    if eq_el is not None:
        for e in eq_el:
            ea = merged(e, None, e.tag)
            nm = ea.get('name', '')
            if e.tag in ('connect', 'weld'):
                b1, b2 = ea.get('body1'), ea.get('body2')
                a1: np.ndarray | None = _floats(ea['anchor']) if 'anchor' in ea else None
                a2: np.ndarray | None = None
                if 'site1' in ea and ea['site1'] in asm.sites:
                    sb, sp, _ = asm.sites[ea['site1']]
                    b1, a1 = asm.bodies[sb].name, sp
                if 'site2' in ea and ea['site2'] in asm.sites:
                    sb, sp, _ = asm.sites[ea['site2']]
                    b2, a2 = asm.bodies[sb].name, sp
                d: dict[str, Any] = {'kind': e.tag, 'name': nm, 'body_a': b1, 'body_b': b2, 'anchor_a': a1, 'anchor_b': a2}
                if e.tag == 'weld' and 'relpose' in ea:
                    d['relpose'] = _floats(ea['relpose'])
                raw_eq.append(d)
            elif e.tag == 'joint':
                coef = _floats(ea.get('polycoef'), (0, 1, 0, 0, 0))
                coef = np.concatenate([coef, np.zeros(max(0, 5 - coef.size))])
                linear = bool(np.all(np.abs(coef[2:5]) < 1e-12))
                d = {
                    'kind': 'mimic' if linear else 'joint_poly', 'name': nm,
                    'joint_a': ea.get('joint2'), 'joint_b': ea.get('joint1'),
                    'multiplier': float(coef[1]), 'offset': float(coef[0]), 'polycoef': tuple(float(c) for c in coef),
                }
                raw_eq.append(d)
                if linear and ea.get('joint1') in asm.joint_idx and ea.get('joint2'):
                    asm.joints[asm.joint_idx[ea['joint1']]].mimic = (ea['joint2'], float(coef[1]), float(coef[0]))
            elif e.tag == 'distance':
                g1, g2 = ea.get('geom1', ''), ea.get('geom2', '')
                o1, o2 = geom_owner.get(g1), geom_owner.get(g2)
                if o1 is None:
                    continue
                raw_eq.append(
                    {'kind': 'distance', 'name': nm, 'body_a': asm.bodies[o1[0]].name,
                     'body_b': asm.bodies[o2[0]].name if o2 else None, 'anchor_a': o1[1],
                     'anchor_b': o2[1] if o2 else None, 'distance': float(ea.get('distance', '0'))}
                )

    # ---- <actuator> -------------------------------------------------------
    act_el = root.find('actuator')
    muscles: list[dict[str, object]] = []
    if act_el is not None:
        listed: set[str] = set()
        for a in act_el:
            aa = merged(a, None, a.tag)
            jref = aa.get('joint')
            tref = aa.get('tendon')
            if a.tag == 'muscle':
                rng = _floats(aa.get('range'), (0.75, 1.05))
                tc = _floats(aa.get('timeconst'), (0.01, 0.04))
                gear_val = float(_floats(aa.get('gear'), (1.0,))[0])
                cr_vals = _floats(aa.get('ctrlrange'), (0.0, 1.0)) if 'ctrlrange' in aa else (0.0, 1.0)
                if 'lengthrange' in aa:
                    lr = _floats(aa['lengthrange'])
                    lr_tup = (float(lr[0]), float(lr[1]))
                elif jref and jref in asm.joint_idx and asm.joints[asm.joint_idx[jref]].limits is not None:
                    lim = asm.joints[asm.joint_idx[jref]].limits
                    assert lim is not None
                    g0 = gear_val if abs(gear_val) > 1e-12 else 1.0
                    a_lr, b_lr = g0 * lim[0], g0 * lim[1]
                    lr_tup = (float(min(a_lr, b_lr)), float(max(a_lr, b_lr)))
                else:
                    lr_tup = (-1.0, 1.0)
                force_val = float(aa.get('force', '-1'))
                muscles.append({
                    'name': aa.get('name', f'muscle_{len(muscles)}'),
                    'target_kind': 'joint' if jref else ('tendon' if tref else 'none'),
                    'target_name': jref or tref or '',
                    'range': (float(rng[0]), float(rng[1])),
                    'force': force_val,
                    'scale': float(aa.get('scale', '200')),
                    'lmin': float(aa.get('lmin', '0.5')),
                    'lmax': float(aa.get('lmax', '1.6')),
                    'vmax': float(aa.get('vmax', '1.5')),
                    'fpmax': float(aa.get('fpmax', '1.3')),
                    'fvmax': float(aa.get('fvmax', '1.2')),
                    'tau_act': float(tc[0]) if tc.size > 0 else 0.01,
                    'tau_deact': float(tc[1]) if tc.size > 1 else 0.04,
                    'tau_smooth': float(tc[2]) if tc.size > 2 else 0.0,
                    'gear': gear_val,
                    'lengthrange': lr_tup,
                    'ctrlrange': (float(cr_vals[0]), float(cr_vals[1])),
                })
                if jref and jref in asm.joint_idx:
                    j = asm.joints[asm.joint_idx[jref]]
                    listed.add(jref)
                    j.ctrlrange = (float(cr_vals[0]), float(cr_vals[1]))
                    if force_val > 0.0:
                        j.effort = max(j.effort, force_val * abs(gear_val))
                continue
            if not jref or jref not in asm.joint_idx:
                continue
            j = asm.joints[asm.joint_idx[jref]]
            listed.add(jref)
            if aa.get('ctrlrange'):
                cr = _floats(aa['ctrlrange'])
                j.ctrlrange = (float(cr[0]), float(cr[1]))
                if a.tag == 'motor' and 'forcerange' not in aa:
                    gear = float(_floats(aa.get('gear'), (1.0,))[0])
                    j.effort = max(j.effort, float(np.max(np.abs(cr))) * abs(gear))
            if aa.get('forcerange'):
                fr = _floats(aa['forcerange'])
                j.effort = float(np.max(np.abs(fr)))
            if a.tag == 'position':
                j.kp = float(aa.get('kp', '1'))
                j.kd = float(aa.get('kv', '0'))
            elif a.tag == 'velocity':
                j.kp, j.kd = 0.0, float(aa.get('kv', '1'))
            elif a.tag == 'general' and 'biasprm' in aa:
                b = _floats(aa['biasprm'])
                j.kp = float(-b[1]) if b.size > 1 else None
                j.kd = float(-b[2]) if b.size > 2 else None
        for j in asm.joints:
            if j.kind in ('revolute', 'prismatic', 'continuous') and j.name not in listed:
                j.actuated = False

    # ---- default pose (<keyframe>) ----------------------------------------
    dpos: dict[str, float] = {}
    dball: dict[str, tuple[float, float, float, float]] = {}
    key_root: tuple[str, np.ndarray, np.ndarray] | None = None
    kf = root.find('keyframe')
    if kf is not None:
        keys = kf.findall('key')
        sel = next((k for k in keys if k.attrib.get('name') == default_key), keys[0] if keys else None)
        if sel is not None and 'qpos' in sel.attrib:
            qv = _floats(sel.attrib['qpos'])
            cur = 0
            for kind, nm in qpos_layout:
                if kind == 'free':
                    pos = qv[cur:cur + 3]
                    w, x, y, z = qv[cur + 3:cur + 7]
                    key_root = (nm, pos.copy(), _quat_to_mat((x, y, z, w)))
                    cur += 7
                elif kind == 'joint:ball':
                    w, x, y, z = qv[cur:cur + 4]
                    qn_b = np.array([x, y, z, w], dtype=np.float64)
                    nq_b = float(np.linalg.norm(qn_b))
                    if nq_b > 1e-12:
                        qn_b /= nq_b
                    else:
                        qn_b = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
                    dball[nm] = (float(qn_b[0]), float(qn_b[1]), float(qn_b[2]), float(qn_b[3]))
                    cur += 4
                else:
                    sc = 1.0 if kind == 'joint:prismatic' else ang
                    dpos[nm] = float(qv[cur]) * sc
                    cur += 1
    if default_joint_pos:
        dpos.update({k: float(v) for k, v in default_joint_pos.items()})
    if key_root is not None:
        rb = asm.bodies[asm.body_idx[key_root[0]]]
        rb.root_pos, rb.root_R = key_root[1], key_root[2]
        if settle_on_ground is None:
            opts['settle_on_ground'] = False

    noslip_iterations = int(float(opt.attrib.get('noslip_iterations', '0'))) if opt is not None else 0
    cone_mode = opt.attrib.get('cone', 'pyramidal') if opt is not None else 'pyramidal'
    meta = {
        'source': 'mjcf', 'path': str(xml_or_path) if base_dir is not None else '', 'missing_meshes': missing,
        'n_meshes': len(meshes), 'timestep': float(opt.attrib.get('timestep', '0.002')) if opt is not None else 0.002,
        'noslip_iterations': noslip_iterations, 'cone': cone_mode,
        'contact_excludes': contact_excludes, 'contact_pairs': contact_pairs,
        'default_ball_quat': dball,
    }
    graph, P, R, gmeta = asm.finalize(dpos, meta)
    graph.metadata['source'] = 'mjcf'

    # ---- <tendon> ---------------------------------------------------------
    tendons: list[TendonSpec] = []
    te = root.find('tendon')
    if te is not None:
        for t in te:
            ta = merged(t, None, 'tendon')
            ts = TendonSpec(
                name=ta.get('name', f'tendon_{len(tendons)}'), kind=t.tag,
                stiffness=float(ta.get('stiffness', '0')), damping=float(ta.get('damping', '0')),
                springlength=float(_floats(ta['springlength'])[0]) if 'springlength' in ta else None,
                range=(float(_floats(ta['range'])[0]), float(_floats(ta['range'])[1])) if 'range' in ta else None,
                limited=_truthy(ta.get('limited'), False) or ('range' in ta and autolimits and ta.get('limited', 'auto') == 'auto'),
                width=float(ta.get('width', '0.003')),
            )
            if t.tag == 'spatial':
                pts: list[np.ndarray] = []
                for el in t:
                    if el.tag == 'site' and el.attrib.get('site') in asm.sites:
                        sb, sp, _ = asm.sites[el.attrib['site']]
                        ts.waypoints.append((sb, tuple(float(v) for v in sp)))
                        pts.append(P[sb] + R[sb] @ sp)
                    elif el.tag in ('geom', 'pulley'):
                        sidesite = el.attrib.get('sidesite')
                        if el.tag == 'geom' and sidesite:
                            asm.warnings.append(
                                f'tendon {ts.name!r}: <geom> wrapping with sidesite={sidesite!r} recorded '
                                '(note MuJoCo 4.x sidesite semantics)'
                            )
                        else:
                            asm.warnings.append(f'tendon {ts.name!r}: <{el.tag}> wrapping is recorded but not modelled')
                ts.rest_length_m = float(sum(np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)))
            elif t.tag == 'fixed':
                for el in t.findall('joint'):
                    jn_ = el.attrib.get('joint', '')
                    if jn_ in asm.joint_idx:
                        ts.joints.append((asm.joint_idx[jn_], float(el.attrib.get('coef', '1'))))
            tendons.append(ts)
        if tendons_in_graph:
            for ts in tendons:
                if ts.kind == 'spatial' and len(ts.waypoints) >= 2:
                    aid = len(graph.actuators)
                    graph.actuators.append(
                        ActuatorMeta(name=ts.name, act_type='tendon', segment_norm=1.0, side=0.0, min_cmd=-0.1, max_cmd=0.1)
                    )
                    graph.tendons.append(
                        TendonEdgeSpec(
                            name=ts.name, waypoints=[(b, p) for b, p in ts.waypoints], actuator_idx=aid,
                            drive_mode='linear', rest_length_m=ts.rest_length_m, slack_m=0.0,
                            stiffness_n_m=ts.stiffness or 1000.0, damping_ns_m=ts.damping or 1.0,
                        )
                    )

    # ---- <sensor> ---------------------------------------------------------
    sensors: list[SensorSpec] = []
    se = root.find('sensor')
    if se is not None:
        for s in se:
            sa = merged(s, None, s.tag)
            sp_ = SensorSpec(
                name=sa.get('name', f'{s.tag}_{len(sensors)}'), kind=s.tag, dim=_SENSOR_DIMS.get(s.tag, 1),
                noise=float(sa.get('noise', '0')), cutoff=float(sa.get('cutoff', '0')), attrs=dict(sa),
            )
            if 'site' in sa and sa['site'] in asm.sites:
                sb, lp, _ = asm.sites[sa['site']]
                sp_.target_kind, sp_.target_name, sp_.body_idx = 'site', sa['site'], sb
                sp_.local_pos = tuple(float(v) for v in lp)
            elif 'joint' in sa and sa['joint'] in asm.joint_idx:
                ji = asm.joint_idx[sa['joint']]
                sp_.target_kind, sp_.target_name, sp_.joint_idx = 'joint', sa['joint'], ji
                sp_.body_idx = asm.joints[ji].child
            elif 'objname' in sa:
                ot = sa.get('objtype', 'body')
                sp_.target_kind, sp_.target_name = ot, sa['objname']
                if ot == 'site' and sa['objname'] in asm.sites:
                    sp_.body_idx = asm.sites[sa['objname']][0]
                    sp_.local_pos = tuple(float(v) for v in asm.sites[sa['objname']][1])
                elif ot == 'body' and sa['objname'] in asm.body_idx:
                    sp_.body_idx = asm.body_idx[sa['objname']]
                elif ot == 'joint' and sa['objname'] in asm.joint_idx:
                    sp_.joint_idx = asm.joint_idx[sa['objname']]
            elif 'actuator' in sa:
                sp_.target_kind, sp_.target_name = 'actuator', sa['actuator']
            elif 'tendon' in sa:
                sp_.target_kind, sp_.target_name = 'tendon', sa['tendon']
            if s.tag in ('jointpos', 'jointvel') and sp_.joint_idx < 0:
                asm.warnings.append(f'sensor {sp_.name!r}: unknown joint {sa.get("joint")!r}')
            sensors.append(sp_)
    meta['n_sensors'] = len(sensors)
    meta['n_tendons'] = len(tendons)
    meta['flexcomps'] = flexcomps
    meta['n_flexcomps'] = len(flexcomps)
    meta['hfields'] = hfields
    meta['muscles'] = muscles
    meta['n_muscles'] = len(muscles)
    graph.metadata['muscles'] = muscles
    return _pack_bundle(asm, graph, P, R, raw_eq, meshes, meta, tendons, sensors, hfields=hfields)
