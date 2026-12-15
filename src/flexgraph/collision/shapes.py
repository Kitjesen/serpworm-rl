"""Universal collision-shape IR for the FlexGraph GPU rigid-body collision engine.

Shapes are expressed in their own local body frame (center of mass at the origin, unless noted):

- ``SphereShape(radius)``
- ``CapsuleShape(radius, half_height)``  -- segment along local ``Z`` from ``-half_height`` to ``+half_height``
- ``BoxShape(half_extents)``
- ``CylinderShape(radius, half_height)``  -- axis along local ``Z``
- ``ConvexHullShape(points | vertices+faces)`` -- polygon faces, outward planes ``n . x <= d``, edges,
  vertex adjacency (hill-climbing support), exact polyhedral mass properties; recentered on its COM
- ``CompoundShape(children)`` -- dynamic non-convex union of convex children ``(shape, local_pos, local_quat_xyzw)``
  with exact mass-weighted COM recentering and parallel-axis 3x3 inertia tensor
- ``TriangleMeshShape(vertices, faces)`` -- static world-frame triangle mesh backed by ``GpuTriangleBVH``
- ``RigidBodyCollider`` -- shape + mass / material + initial state for ``GpuRigidStackSolver``

Procedural hulls: ``make_box_hull``, ``make_prism_hull``, ``make_octahedron_hull`` and
``make_convex_hull_from_points`` (``scipy.spatial.ConvexHull`` when available, pure-numpy incremental
3D hull fallback), with coplanar triangles merged into convex polygon faces.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import numpy as np

__all__ = [
    'SHAPE_SPHERE',
    'SHAPE_CAPSULE',
    'SHAPE_BOX',
    'SHAPE_CYLINDER',
    'SHAPE_HULL',
    'SHAPE_MESH',
    'SHAPE_COMPOUND',
    'HULL_MAX_FACE_VERTS',
    'HULL_MAX_VERTS',
    'CollisionShape',
    'SphereShape',
    'CapsuleShape',
    'BoxShape',
    'CylinderShape',
    'ConvexHullShape',
    'CompoundShape',
    'TriangleMeshShape',
    'RigidBodyCollider',
    'make_box_hull',
    'make_prism_hull',
    'make_octahedron_hull',
    'make_convex_hull_from_points',
    'convex_hull_numpy',
]

SHAPE_SPHERE = 0
SHAPE_CAPSULE = 1
SHAPE_BOX = 2
SHAPE_CYLINDER = 3
SHAPE_HULL = 4
SHAPE_MESH = 5
SHAPE_COMPOUND = 6

HULL_MAX_FACE_VERTS = 20   # GPU face-clipping polygon capacity per face
HULL_MAX_VERTS = 256        # GPU linear-scan support capacity per hull


def _quat_xyzw_norm_np(q: Sequence[float]) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(arr))
    if n < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    return arr / n


def _quat_xyzw_to_mat_np(q_xyzw: Sequence[float]) -> np.ndarray:
    x, y, z, w = (float(v) for v in _quat_xyzw_norm_np(q_xyzw))
    return _quat_to_mat_np((w, x, y, z))


def _quat_xyzw_mul_np(q1: Sequence[float], q2: Sequence[float]) -> np.ndarray:
    x1, y1, z1, w1 = (float(v) for v in q1)
    x2, y2, z2, w2 = (float(v) for v in q2)
    out = np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )
    return _quat_xyzw_norm_np(out)


def _quat_to_mat_np(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = w * w + x * x + y * y + z * z
    s = 2.0 / n if n > 1e-30 else 0.0
    return np.array(
        [
            [1 - s * (y * y + z * z), s * (x * y - w * z), s * (x * z + w * y)],
            [s * (x * y + w * z), 1 - s * (x * x + z * z), s * (y * z - w * x)],
            [s * (x * z - w * y), s * (y * z + w * x), 1 - s * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


class CollisionShape:
    """Base class: every shape exposes a type code, local support mapping, AABB and mass properties."""

    type_id: int = -1

    def support(self, direction: Sequence[float]) -> np.ndarray:
        raise NotImplementedError

    def mass_properties(self, density: float = 1000.0) -> tuple[float, np.ndarray]:
        """Return ``(mass, inertia_3x3)`` about the local origin (= COM) for uniform ``density``."""
        raise NotImplementedError

    @property
    def bounding_radius(self) -> float:
        raise NotImplementedError

    def local_aabb(self) -> tuple[np.ndarray, np.ndarray]:
        lo = np.array([self.support(-np.eye(3)[k])[k] for k in range(3)])
        hi = np.array([self.support(np.eye(3)[k])[k] for k in range(3)])
        return lo, hi

    def world_vertices(self, position: Sequence[float], quat: Sequence[float]) -> np.ndarray:
        """Representative surface sample points in world frame (used by reference tests / SDF probes)."""
        R = _quat_to_mat_np(quat)
        return self.sample_points() @ R.T + np.asarray(position, dtype=np.float64)

    def sample_points(self) -> np.ndarray:
        raise NotImplementedError


@dataclass
class SphereShape(CollisionShape):
    radius: float

    type_id = SHAPE_SPHERE

    def __post_init__(self) -> None:
        if not self.radius > 0.0:
            raise ValueError('radius must be > 0')
        self.radius = float(self.radius)

    def support(self, direction: Sequence[float]) -> np.ndarray:
        d = np.asarray(direction, dtype=np.float64)
        n = np.linalg.norm(d)
        return d / n * self.radius if n > 1e-30 else np.array([0.0, 0.0, self.radius])

    def mass_properties(self, density: float = 1000.0) -> tuple[float, np.ndarray]:
        m = density * 4.0 / 3.0 * math.pi * self.radius ** 3
        return m, np.eye(3) * (0.4 * m * self.radius ** 2)

    @property
    def bounding_radius(self) -> float:
        return self.radius

    def sample_points(self) -> np.ndarray:
        return np.zeros((1, 3))


@dataclass
class CapsuleShape(CollisionShape):
    radius: float
    half_height: float

    type_id = SHAPE_CAPSULE

    def __post_init__(self) -> None:
        if not (self.radius > 0.0 and self.half_height >= 0.0):
            raise ValueError('radius > 0 and half_height >= 0 required')
        self.radius = float(self.radius)
        self.half_height = float(self.half_height)

    def support(self, direction: Sequence[float]) -> np.ndarray:
        d = np.asarray(direction, dtype=np.float64)
        n = np.linalg.norm(d)
        core = np.array([0.0, 0.0, self.half_height if d[2] >= 0.0 else -self.half_height])
        return core + (d / n * self.radius if n > 1e-30 else 0.0)

    def mass_properties(self, density: float = 1000.0) -> tuple[float, np.ndarray]:
        r, h = self.radius, 2.0 * self.half_height
        m_cyl = density * math.pi * r * r * h
        m_hemi = density * 2.0 / 3.0 * math.pi * r ** 3  # each hemisphere
        m = m_cyl + 2.0 * m_hemi
        izz = m_cyl * r * r / 2.0 + 2.0 * m_hemi * 2.0 * r * r / 5.0
        ixx = (
            m_cyl * (3.0 * r * r + h * h) / 12.0
            + 2.0 * m_hemi * (2.0 * r * r / 5.0 + h * h / 4.0 + 3.0 * h * r / 8.0)
        )
        return m, np.diag([ixx, ixx, izz])

    @property
    def bounding_radius(self) -> float:
        return self.radius + self.half_height

    def sample_points(self) -> np.ndarray:
        return np.array([[0.0, 0.0, -self.half_height], [0.0, 0.0, self.half_height]])


@dataclass
class BoxShape(CollisionShape):
    half_extents: tuple[float, float, float]

    type_id = SHAPE_BOX

    def __post_init__(self) -> None:
        h = tuple(float(v) for v in self.half_extents)
        if len(h) != 3 or min(h) <= 0.0:
            raise ValueError('half_extents must be 3 strictly positive values')
        self.half_extents = h

    def support(self, direction: Sequence[float]) -> np.ndarray:
        d = np.asarray(direction, dtype=np.float64)
        return np.where(d >= 0.0, 1.0, -1.0) * np.asarray(self.half_extents)

    def mass_properties(self, density: float = 1000.0) -> tuple[float, np.ndarray]:
        hx, hy, hz = self.half_extents
        m = density * 8.0 * hx * hy * hz
        return m, np.diag([m * (hy * hy + hz * hz) / 3.0, m * (hx * hx + hz * hz) / 3.0, m * (hx * hx + hy * hy) / 3.0])

    @property
    def bounding_radius(self) -> float:
        return float(np.linalg.norm(self.half_extents))

    def sample_points(self) -> np.ndarray:
        s = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1], indexing='ij')).reshape(3, -1).T
        return s * np.asarray(self.half_extents)


@dataclass
class CylinderShape(CollisionShape):
    radius: float
    half_height: float

    type_id = SHAPE_CYLINDER

    def __post_init__(self) -> None:
        if not (self.radius > 0.0 and self.half_height > 0.0):
            raise ValueError('radius > 0 and half_height > 0 required')
        self.radius = float(self.radius)
        self.half_height = float(self.half_height)

    def support(self, direction: Sequence[float]) -> np.ndarray:
        d = np.asarray(direction, dtype=np.float64)
        rxy = math.hypot(d[0], d[1])
        z = self.half_height if d[2] >= 0.0 else -self.half_height
        if rxy > 1e-12:
            return np.array([self.radius * d[0] / rxy, self.radius * d[1] / rxy, z])
        return np.array([0.0, 0.0, z])

    def mass_properties(self, density: float = 1000.0) -> tuple[float, np.ndarray]:
        r, h = self.radius, 2.0 * self.half_height
        m = density * math.pi * r * r * h
        ixx = m * (3.0 * r * r + h * h) / 12.0
        return m, np.diag([ixx, ixx, 0.5 * m * r * r])

    @property
    def bounding_radius(self) -> float:
        return math.hypot(self.radius, self.half_height)

    def sample_points(self, n_rim: int = 12) -> np.ndarray:
        th = 2.0 * math.pi * np.arange(n_rim) / n_rim
        rim = np.stack([self.radius * np.cos(th), self.radius * np.sin(th)], axis=-1)
        lo = np.concatenate([rim, np.full((n_rim, 1), -self.half_height)], axis=-1)
        hi = np.concatenate([rim, np.full((n_rim, 1), self.half_height)], axis=-1)
        return np.concatenate([lo, hi], axis=0)


# ---------------------------------------------------------------------------
# Convex hull construction
# ---------------------------------------------------------------------------
def convex_hull_numpy(points: np.ndarray, eps: float | None = None) -> np.ndarray:
    """Pure-numpy incremental 3D convex hull. Returns outward-oriented triangles ``[F, 3]`` (point indices)."""
    pts = np.asarray(points, dtype=np.float64)
    n = pts.shape[0]
    if n < 4:
        raise ValueError('need at least 4 points for a 3D hull')
    scale = float(np.max(np.ptp(pts, axis=0)))
    if scale <= 0.0:
        raise ValueError('degenerate point set')
    tol = (1e-10 * scale) if eps is None else float(eps)

    # Initial non-degenerate tetrahedron from extreme points
    i0 = int(np.argmin(pts[:, 0]))
    d = np.linalg.norm(pts - pts[i0], axis=1)
    i1 = int(np.argmax(d))
    ab = pts[i1] - pts[i0]
    cr = np.linalg.norm(np.cross(ab, pts - pts[i0]), axis=1)
    i2 = int(np.argmax(cr))
    nrm = np.cross(ab, pts[i2] - pts[i0])
    vol = (pts - pts[i0]) @ nrm
    i3 = int(np.argmax(np.abs(vol)))
    if cr[i2] <= tol * scale or abs(vol[i3]) <= tol * scale * scale:
        raise ValueError('degenerate (coplanar/collinear) point set')
    if vol[i3] > 0.0:
        i1, i2 = i2, i1
    faces: list[list[int]] = [[i0, i1, i2], [i0, i3, i1], [i1, i3, i2], [i2, i3, i0]]
    interior = pts[[i0, i1, i2, i3]].mean(axis=0)

    def plane(f: list[int]) -> tuple[np.ndarray, float]:
        a, b, c = pts[f[0]], pts[f[1]], pts[f[2]]
        nn = np.cross(b - a, c - a)
        ln = np.linalg.norm(nn)
        nn = nn / ln if ln > 0 else nn
        if np.dot(nn, a - interior) < 0.0:
            nn = -nn
        return nn, float(np.dot(nn, a))

    def oriented(f: list[int]) -> list[int]:
        a, b, c = pts[f[0]], pts[f[1]], pts[f[2]]
        if np.dot(np.cross(b - a, c - a), a - interior) < 0.0:
            return [f[0], f[2], f[1]]
        return f

    faces = [oriented(f) for f in faces]
    planes = [plane(f) for f in faces]
    used = {i0, i1, i2, i3}
    order = np.argsort(-np.linalg.norm(pts - interior, axis=1))
    for pi in order:
        pi = int(pi)
        if pi in used:
            continue
        p = pts[pi]
        visible = [k for k, (nn, dd) in enumerate(planes) if np.dot(nn, p) - dd > tol]
        if not visible:
            continue
        edge_count: dict[tuple[int, int], int] = {}
        for k in visible:
            f = faces[k]
            for e in range(3):
                u, v = f[e], f[(e + 1) % 3]
                key = (min(u, v), max(u, v))
                edge_count[key] = edge_count.get(key, 0) + 1
        horizon = []
        for k in visible:
            f = faces[k]
            for e in range(3):
                u, v = f[e], f[(e + 1) % 3]
                if edge_count[(min(u, v), max(u, v))] == 1:
                    horizon.append((u, v))
        vis_set = set(visible)
        faces = [f for k, f in enumerate(faces) if k not in vis_set]
        planes = [pl for k, pl in enumerate(planes) if k not in vis_set]
        for u, v in horizon:
            f = oriented([u, v, pi])
            faces.append(f)
            planes.append(plane(f))
        used.add(pi)
    return np.asarray(faces, dtype=np.int64)


def _merge_coplanar(points: np.ndarray, tris: np.ndarray, angle_tol: float = 1e-5) -> tuple[np.ndarray, list[np.ndarray]]:
    """Merge coplanar hull triangles into convex polygons; returns compact ``(vertices, faces)``."""
    pts = np.asarray(points, dtype=np.float64)
    centroid = pts[np.unique(tris)].mean(axis=0)
    scale = float(np.max(np.ptp(pts[np.unique(tris)], axis=0)))
    normals = []
    offsets = []
    for f in tris:
        a, b, c = pts[f[0]], pts[f[1]], pts[f[2]]
        nn = np.cross(b - a, c - a)
        ln = np.linalg.norm(nn)
        nn = nn / ln if ln > 0 else np.array([0.0, 0.0, 1.0])
        if np.dot(nn, a - centroid) < 0.0:
            nn = -nn
        normals.append(nn)
        offsets.append(float(np.dot(nn, a)))
    normals = np.asarray(normals)
    offsets = np.asarray(offsets)
    groups: list[list[int]] = []
    assigned = np.full(len(tris), -1)
    for i in range(len(tris)):
        if assigned[i] >= 0:
            continue
        gid = len(groups)
        groups.append([i])
        assigned[i] = gid
        for j in range(i + 1, len(tris)):
            if assigned[j] >= 0:
                continue
            if np.dot(normals[i], normals[j]) > 1.0 - angle_tol and abs(offsets[i] - offsets[j]) < 1e-7 * max(scale, 1e-12) + 1e-9:
                groups[gid].append(j)
                assigned[j] = gid
    used_vids = np.unique(tris)
    remap = {int(v): k for k, v in enumerate(used_vids)}
    verts = pts[used_vids]
    faces: list[np.ndarray] = []
    for g in groups:
        nn = normals[g].mean(axis=0)
        nn /= np.linalg.norm(nn)
        vids = np.unique(tris[g].reshape(-1))
        P = pts[vids]
        c = P.mean(axis=0)
        u = P[0] - c
        if np.linalg.norm(u) < 1e-15:
            u = np.cross(nn, [1.0, 0.0, 0.0])
        u -= nn * np.dot(nn, u)
        u /= np.linalg.norm(u)
        v = np.cross(nn, u)
        ang = np.arctan2((P - c) @ v, (P - c) @ u)
        order = np.argsort(ang)  # CCW about outward normal
        loop = [remap[int(vids[k])] for k in order]
        # Drop collinear (non-corner) points along polygon edges
        clean = []
        m = len(loop)
        for k in range(m):
            p0 = verts[loop[k - 1]]
            p1 = verts[loop[k]]
            p2 = verts[loop[(k + 1) % m]]
            if np.linalg.norm(np.cross(p1 - p0, p2 - p1)) > 1e-12 * max(scale, 1e-12) ** 2:
                clean.append(loop[k])
        if len(clean) < 3:
            clean = loop
        # Split oversize polygons into fan sub-polygons (same plane) for the GPU clip capacity
        if len(clean) > HULL_MAX_FACE_VERTS:
            step = HULL_MAX_FACE_VERTS - 2
            k = 1
            while k < len(clean) - 1:
                sub = [clean[0]] + clean[k:min(k + step + 1, len(clean))]
                faces.append(np.asarray(sub, dtype=np.int64))
                k += step
        else:
            faces.append(np.asarray(clean, dtype=np.int64))
    # Remove vertices unused after collinear cleanup
    used2 = np.unique(np.concatenate(faces))
    remap2 = -np.ones(len(verts), dtype=np.int64)
    remap2[used2] = np.arange(len(used2))
    return verts[used2], [remap2[f] for f in faces]


def make_convex_hull_from_points(points: Any, *, use_scipy: bool | None = None) -> 'ConvexHullShape':
    """Build a ``ConvexHullShape`` (recentered on its COM) from an arbitrary 3D point cloud."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if not np.all(np.isfinite(pts)):
        raise ValueError('points must be finite')
    tris = None
    if use_scipy is not False:
        try:
            from scipy.spatial import ConvexHull  # type: ignore

            tris = np.asarray(ConvexHull(pts).simplices, dtype=np.int64)
        except Exception:
            if use_scipy:
                raise
            tris = None
    if tris is None:
        tris = convex_hull_numpy(pts)
    verts, faces = _merge_coplanar(pts, tris)
    return ConvexHullShape(verts, faces)


class ConvexHullShape(CollisionShape):
    """Convex polyhedron with polygon faces, outward planes ``n . x <= d``, edges and vertex adjacency.

    The vertices are translated so that the polyhedron's center of mass is at the local origin;
    the applied shift is stored in ``com_offset`` (``original = local + com_offset``).
    """

    type_id = SHAPE_HULL

    def __init__(self, vertices: Any, faces: Sequence[Sequence[int]] | None = None, *, recenter: bool = True) -> None:
        v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
        if faces is None:
            built = make_convex_hull_from_points(v)
            v, faces = built.vertices + built.com_offset, built.faces
        faces = [np.asarray(f, dtype=np.int64).reshape(-1) for f in faces]
        if v.shape[0] < 4 or len(faces) < 4:
            raise ValueError('a convex hull needs >= 4 vertices and >= 4 faces')
        if v.shape[0] > HULL_MAX_VERTS:
            raise ValueError(f'hull has {v.shape[0]} vertices > HULL_MAX_VERTS={HULL_MAX_VERTS}')
        interior = v.mean(axis=0)
        oriented: list[np.ndarray] = []
        for f in faces:
            if f.size < 3:
                raise ValueError('every face needs >= 3 vertices')
            if f.size > HULL_MAX_FACE_VERTS:
                raise ValueError(f'face with {f.size} vertices > HULL_MAX_FACE_VERTS={HULL_MAX_FACE_VERTS}')
            P = v[f]
            nn = np.zeros(3)
            for k in range(f.size):  # Newell normal (robust for polygons)
                a, b = P[k], P[(k + 1) % f.size]
                nn += np.array([(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1])])
            if np.dot(nn, P.mean(axis=0) - interior) < 0.0:
                f = f[::-1].copy()
            oriented.append(f)
        self._raw_vertices = v
        self.faces: list[np.ndarray] = oriented
        mass, com, second = self._volume_moments(v, oriented)
        if mass <= 0.0:
            raise ValueError('hull has non-positive volume (check face winding / convexity)')
        self.volume = float(mass)
        self.com_offset = com if recenter else np.zeros(3)
        self.vertices = v - self.com_offset
        # Second moment about COM, then inertia (unit density)
        C = second - mass * (np.outer(com, com) - np.outer(com - self.com_offset, com - self.com_offset))
        self._unit_inertia = np.trace(C) * np.eye(3) - C
        planes = []
        for f in self.faces:
            P = self.vertices[f]
            nn = np.zeros(3)
            for k in range(f.size):
                a, b = P[k], P[(k + 1) % f.size]
                nn += np.array([(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]), (a[0] - b[0]) * (a[1] + b[1])])
            nn /= np.linalg.norm(nn)
            planes.append([nn[0], nn[1], nn[2], float(np.max(P @ nn))])
        self.planes = np.asarray(planes, dtype=np.float64)
        edges = set()
        for f in self.faces:
            for k in range(f.size):
                a, b = int(f[k]), int(f[(k + 1) % f.size])
                edges.add((min(a, b), max(a, b)))
        self.edges = np.asarray(sorted(edges), dtype=np.int64)
        adj: list[set[int]] = [set() for _ in range(self.vertices.shape[0])]
        for a, b in self.edges:
            adj[a].add(int(b))
            adj[b].add(int(a))
        self.adjacency: list[np.ndarray] = [np.asarray(sorted(s), dtype=np.int64) for s in adj]
        tol = 1e-6 * max(self.bounding_radius, 1e-9)
        if np.any(self.vertices @ self.planes[:, :3].T - self.planes[:, 3] > tol):
            raise ValueError('vertices lie outside face planes: input is not convex')

    @staticmethod
    def _volume_moments(v: np.ndarray, faces: Sequence[np.ndarray]) -> tuple[float, np.ndarray, np.ndarray]:
        o = v.mean(axis=0)
        vol = 0.0
        first = np.zeros(3)
        second = np.zeros((3, 3))
        for f in faces:
            for k in range(1, f.size - 1):
                a, b, c = v[f[0]], v[f[k]], v[f[k + 1]]
                dv = float(np.dot(a - o, np.cross(b - o, c - o))) / 6.0
                pts = np.stack([o, a, b, c])
                s = pts.sum(axis=0)
                vol += dv
                first += dv * s / 4.0
                second += dv / 20.0 * (pts.T @ pts + np.outer(s, s))
        com = first / vol if vol != 0.0 else o
        return vol, com, second

    @property
    def num_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def num_faces(self) -> int:
        return len(self.faces)

    def support(self, direction: Sequence[float]) -> np.ndarray:
        return self.vertices[int(np.argmax(self.vertices @ np.asarray(direction, dtype=np.float64)))]

    def support_hill_climb(self, direction: Sequence[float], start: int = 0) -> tuple[int, np.ndarray]:
        """Adjacency hill-climbing support search (O(sqrt(V)) typical); returns ``(index, vertex)``."""
        d = np.asarray(direction, dtype=np.float64)
        cur = int(start)
        best = float(self.vertices[cur] @ d)
        improved = True
        while improved:
            improved = False
            for nb in self.adjacency[cur]:
                val = float(self.vertices[nb] @ d)
                if val > best + 1e-15:
                    best, cur, improved = val, int(nb), True
        return cur, self.vertices[cur]

    def mass_properties(self, density: float = 1000.0) -> tuple[float, np.ndarray]:
        return density * self.volume, density * self._unit_inertia

    @property
    def bounding_radius(self) -> float:
        return float(np.max(np.linalg.norm(self.vertices, axis=1)))

    def sample_points(self) -> np.ndarray:
        return self.vertices.copy()

    def __repr__(self) -> str:
        return f'ConvexHullShape(verts={self.num_vertices}, faces={self.num_faces}, volume={self.volume:.6g})'


def make_box_hull(half_extents: Sequence[float]) -> ConvexHullShape:
    hx, hy, hz = (float(v) for v in half_extents)
    v = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    # index = 4*ix + 2*iy + iz
    faces = [
        [4, 6, 7, 5],  # +x
        [0, 1, 3, 2],  # -x
        [2, 3, 7, 6],  # +y
        [0, 4, 5, 1],  # -y
        [1, 5, 7, 3],  # +z
        [0, 2, 6, 4],  # -z
    ]
    return ConvexHullShape(v, faces)


def make_prism_hull(n_sides: int, radius: float, height: float) -> ConvexHullShape:
    """Regular ``n_sides``-gon right prism along ``Z`` (circumradius ``radius``, total ``height``)."""
    n = int(n_sides)
    if n < 3 or n > HULL_MAX_FACE_VERTS:
        raise ValueError(f'n_sides must be in [3, {HULL_MAX_FACE_VERTS}]')
    th = 2.0 * math.pi * np.arange(n) / n
    ring = np.stack([radius * np.cos(th), radius * np.sin(th)], axis=-1)
    hz = 0.5 * float(height)
    v = np.concatenate([np.c_[ring, np.full(n, -hz)], np.c_[ring, np.full(n, hz)]], axis=0)
    faces = [list(range(n - 1, -1, -1)), list(range(n, 2 * n))]
    for k in range(n):
        k1 = (k + 1) % n
        faces.append([k, k1, n + k1, n + k])
    return ConvexHullShape(v, faces)


def make_octahedron_hull(radius: float) -> ConvexHullShape:
    r = float(radius)
    v = np.array([[r, 0, 0], [-r, 0, 0], [0, r, 0], [0, -r, 0], [0, 0, r], [0, 0, -r]], dtype=np.float64)
    faces = []
    for sx, ix in ((1, 0), (-1, 1)):
        for sy, iy in ((1, 2), (-1, 3)):
            for sz, iz in ((1, 4), (-1, 5)):
                f = [ix, iy, iz]
                if sx * sy * sz < 0:
                    f = [ix, iz, iy]
                faces.append(f)
    return ConvexHullShape(v, faces)


class CompoundShape(CollisionShape):
    """Dynamic non-convex rigid shape composed of convex children in its local frame.

    Each child is ``(convex_shape, local_pos, local_quat_xyzw)`` where ``local_quat_xyzw``
    follows ``(x, y, z, w)`` convention. Nested ``CompoundShape`` children are flattened
    automatically. When ``recenter=True`` (default), all children are shifted into the
    exact volume/mass-weighted COM frame (recorded in ``com_offset``) and the full 3x3
    inertia tensor is computed via the exact parallel-axis theorem.
    """

    type_id = SHAPE_COMPOUND

    def __init__(
        self,
        children: Sequence[tuple[Any, ...]],
        *,
        recenter: bool = True,
    ) -> None:
        if not children:
            raise ValueError('CompoundShape requires at least one child shape')

        flat: list[tuple[CollisionShape, np.ndarray, np.ndarray]] = []

        def _flatten(
            items: Sequence[tuple[Any, ...]],
            p_parent: np.ndarray,
            q_parent: np.ndarray,
            R_parent: np.ndarray,
        ) -> None:
            for item in items:
                if not isinstance(item, (tuple, list)) or not (1 <= len(item) <= 3):
                    raise TypeError(
                        'Each CompoundShape child must be (shape,), (shape, local_pos), '
                        'or (shape, local_pos, local_quat_xyzw)'
                    )
                sh = item[0]
                p_loc = np.zeros(3, dtype=np.float64) if len(item) < 2 else np.asarray(item[1], dtype=np.float64).reshape(3)
                q_loc = (
                    np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
                    if len(item) < 3
                    else _quat_xyzw_norm_np(item[2])
                )
                p_comb = p_parent + R_parent @ p_loc
                q_comb = _quat_xyzw_mul_np(q_parent, q_loc)
                if isinstance(sh, CompoundShape):
                    _flatten(sh.children, p_comb, q_comb, _quat_xyzw_to_mat_np(q_comb))
                elif isinstance(sh, (SphereShape, CapsuleShape, BoxShape, CylinderShape, ConvexHullShape)):
                    flat.append((sh, p_comb, q_comb))
                else:
                    raise TypeError(
                        f'CompoundShape children must be convex primitives, hulls, or CompoundShape; '
                        f'got {type(sh).__name__}'
                    )

        _flatten(
            children,
            np.zeros(3, dtype=np.float64),
            np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64),
            np.eye(3, dtype=np.float64),
        )
        if not flat:
            raise ValueError('CompoundShape flattened to zero convex children')

        # 1. Exact volume/mass-weighted COM
        child_props = [sh.mass_properties(density=1.0) for sh, _, _ in flat]
        tot_vol = float(sum(m_i for m_i, _ in child_props))
        if tot_vol <= 1e-18:
            raise ValueError('CompoundShape total volume must be > 0')
        com = sum((m_i * p_i for (m_i, _), (_, p_i, _) in zip(child_props, flat)), np.zeros(3, dtype=np.float64)) / tot_vol

        if recenter:
            self.com_offset = com.copy()
            shifted = [(sh, p_i - com, q_i) for sh, p_i, q_i in flat]
        else:
            self.com_offset = np.zeros(3, dtype=np.float64)
            shifted = flat

        # 2. Exact parallel-axis theorem full 3x3 unit-density inertia tensor
        I_tot = np.zeros((3, 3), dtype=np.float64)
        eye3 = np.eye(3, dtype=np.float64)
        child_R: list[np.ndarray] = []
        norm_children: list[tuple[CollisionShape, tuple[float, float, float], tuple[float, float, float, float]]] = []
        max_rad = 0.0
        min_r = float('inf')

        for (sh, r_i, q_i), (m_i, I_i) in zip(shifted, child_props):
            R_i = _quat_xyzw_to_mat_np(q_i)
            child_R.append(R_i)
            norm_children.append(
                (
                    sh,
                    (float(r_i[0]), float(r_i[1]), float(r_i[2])),
                    (float(q_i[0]), float(q_i[1]), float(q_i[2]), float(q_i[3])),
                )
            )
            r2 = float(np.dot(r_i, r_i))
            I_rot = R_i @ I_i @ R_i.T
            I_shift = m_i * (r2 * eye3 - np.outer(r_i, r_i))
            I_tot += I_rot + I_shift

            # Tight guaranteed-conservative bounding radius from local origin
            if isinstance(sh, SphereShape):
                c_rad = float(np.linalg.norm(r_i)) + sh.radius
                c_min = sh.radius
            elif isinstance(sh, CapsuleShape):
                ax = R_i[:, 2] * sh.half_height
                c_rad = max(float(np.linalg.norm(r_i + ax)), float(np.linalg.norm(r_i - ax))) + sh.radius
                c_min = sh.radius
            elif isinstance(sh, BoxShape):
                pts = sh.sample_points() @ R_i.T + r_i
                c_rad = float(np.linalg.norm(pts, axis=1).max())
                c_min = min(sh.half_extents)
            elif isinstance(sh, ConvexHullShape):
                pts = sh.vertices @ R_i.T + r_i
                c_rad = float(np.linalg.norm(pts, axis=1).max())
                lo_h, hi_h = sh.local_aabb()
                c_min = 0.5 * float(np.min(hi_h - lo_h))
            elif isinstance(sh, CylinderShape):
                c_rad = float(np.linalg.norm(r_i)) + sh.bounding_radius
                c_min = min(sh.radius, sh.half_height)
            else:
                c_rad = float(np.linalg.norm(r_i)) + sh.bounding_radius
                c_min = sh.bounding_radius
            if c_rad > max_rad:
                max_rad = c_rad
            if c_min < min_r:
                min_r = c_min

        I_tot = 0.5 * (I_tot + I_tot.T)
        self.children: tuple[tuple[CollisionShape, tuple[float, float, float], tuple[float, float, float, float]], ...] = tuple(
            norm_children
        )
        self._child_R: list[np.ndarray] = child_R
        self._unit_mass: float = tot_vol
        self._unit_inertia: np.ndarray = I_tot
        self._bounding_radius: float = max(max_rad, 1e-6)
        self._min_child_radius: float = max(min_r, 1e-4)

    @property
    def num_children(self) -> int:
        return len(self.children)

    @property
    def bounding_radius(self) -> float:
        return self._bounding_radius

    @property
    def min_child_radius(self) -> float:
        return self._min_child_radius

    def child_rotations(self) -> list[np.ndarray]:
        """Return the precomputed 3x3 float64 local rotation matrices for all flattened children."""
        return [R.copy() for R in self._child_R]

    def support(self, direction: Sequence[float]) -> np.ndarray:
        d = np.asarray(direction, dtype=np.float64).reshape(3)
        best_val = -float('inf')
        best_pt = np.zeros(3, dtype=np.float64)
        for (sh, p_i, _), R_i in zip(self.children, self._child_R):
            pt = np.asarray(p_i, dtype=np.float64) + R_i @ sh.support(R_i.T @ d)
            val = float(np.dot(pt, d))
            if val > best_val:
                best_val = val
                best_pt = pt
        return best_pt

    def mass_properties(self, density: float = 1000.0) -> tuple[float, np.ndarray]:
        rho = float(density)
        return float(rho * self._unit_mass), (rho * self._unit_inertia).copy()

    def sample_points(self) -> np.ndarray:
        parts = [
            sh.sample_points() @ R_i.T + np.asarray(p_i, dtype=np.float64)
            for (sh, p_i, _), R_i in zip(self.children, self._child_R)
        ]
        return np.concatenate(parts, axis=0) if parts else np.zeros((0, 3), dtype=np.float64)

    def __repr__(self) -> str:
        return f'CompoundShape(num_children={len(self.children)}, bounding_radius={self._bounding_radius:.4f})'


class TriangleMeshShape(CollisionShape):
    """Static world-frame triangle mesh collider backed by ``GpuTriangleBVH`` (SAH, packed VRAM layout)."""

    type_id = SHAPE_MESH

    def __init__(self, vertices: Any, faces: Any, *, bvh: Any = None, device: Any = 'cuda', max_leaf_size: int = 4) -> None:
        import torch

        from flexgraph.sensors.bvh import GpuTriangleBVH

        v = vertices.detach().cpu().numpy() if isinstance(vertices, torch.Tensor) else np.asarray(vertices)
        f = faces.detach().cpu().numpy() if isinstance(faces, torch.Tensor) else np.asarray(faces)
        self.vertices = np.asarray(v, dtype=np.float64).reshape(-1, 3)
        self.faces = np.asarray(f, dtype=np.int64).reshape(-1, 3)
        self.bvh = bvh if bvh is not None else GpuTriangleBVH(
            self.vertices.astype(np.float32), self.faces.astype(np.int32), max_leaf_size=max_leaf_size, device=device
        )

    @classmethod
    def from_bvh(cls, bvh: Any) -> 'TriangleMeshShape':
        obj = cls.__new__(cls)
        obj.vertices = None
        obj.faces = None
        obj.bvh = bvh
        return obj

    def support(self, direction: Sequence[float]) -> np.ndarray:
        if self.vertices is None:
            raise ValueError('mesh built from_bvh has no host vertices')
        return self.vertices[int(np.argmax(self.vertices @ np.asarray(direction, dtype=np.float64)))]

    def mass_properties(self, density: float = 1000.0) -> tuple[float, np.ndarray]:
        raise TypeError('TriangleMeshShape is a static environment collider (no mass)')

    @property
    def bounding_radius(self) -> float:
        lo = np.asarray(self.bvh.bounds_min)
        hi = np.asarray(self.bvh.bounds_max)
        return float(0.5 * np.linalg.norm(hi - lo))

    def sample_points(self) -> np.ndarray:
        return self.vertices.copy() if self.vertices is not None else np.zeros((0, 3))


@dataclass
class RigidBodyCollider:
    """Rigid body = collision shape + mass/material + initial state (position = COM, quat = ``(w,x,y,z)``)."""

    shape: CollisionShape
    mass: float | None = None
    density: float = 1000.0
    friction: float = 0.6
    restitution: float = 0.0
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    orientation: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    linear_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    angular_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    fixed: bool = False
    name: str = ''
    inertia: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if isinstance(self.shape, TriangleMeshShape):
            raise TypeError('TriangleMeshShape cannot be a dynamic body; pass it as a solver mesh instead')
        m_unit, I_unit = self.shape.mass_properties(self.density)
        if self.mass is None:
            self.mass = float(m_unit)
            I = I_unit
        else:
            I = I_unit * (float(self.mass) / float(m_unit))
        if self.inertia is None:
            self.inertia = np.asarray(I, dtype=np.float64)
        q = np.asarray(self.orientation, dtype=np.float64)
        self.orientation = tuple((q / np.linalg.norm(q)).tolist())

    @property
    def inverse_mass(self) -> float:
        return 0.0 if self.fixed else 1.0 / float(self.mass)

    @property
    def inverse_inertia(self) -> np.ndarray:
        return np.zeros((3, 3)) if self.fixed else np.linalg.inv(self.inertia)
