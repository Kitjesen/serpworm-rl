"""Pure-NumPy concave triangle-mesh auto-decomposition & procedural non-convex builders.

Provides:
- ``NonConvexMesh(vertices, faces, compound)`` -- paired watertight triangle mesh and its exact
  ``CompoundShape`` decomposition in the same COM-centered local frame.
- ``decompose_concave_mesh(vertices, faces, max_parts=12, resolution=16)`` -- zero-C++-dependency
  vectorized ray-parity voxelizer + greedy maximal-inscribed-box extraction + concavity-minimizing
  convex clustering, preserving hollow cavities and concave notches.
- Procedural non-convex builders:
  * ``make_hollow_cup_mesh(...)``
  * ``make_l_bracket_mesh(...)``
  * ``make_u_channel_mesh(...)``
"""
from __future__ import annotations

import math
from typing import Any, NamedTuple, Sequence

import numpy as np

from flexgraph.collision.shapes import (
    BoxShape,
    CollisionShape,
    CompoundShape,
    ConvexHullShape,
    make_convex_hull_from_points,
    make_prism_hull,
)

__all__ = [
    'NonConvexMesh',
    'decompose_concave_mesh',
    'make_hollow_cup_mesh',
    'make_l_bracket_mesh',
    'make_u_channel_mesh',
]


class NonConvexMesh(NamedTuple):
    """Watertight non-convex triangle mesh paired with its exact ``CompoundShape`` decomposition."""

    vertices: np.ndarray  # [V, 3] float32 in local COM frame
    faces: np.ndarray     # [F, 3] int32 outward CCW triangle indices
    compound: CompoundShape


# ---------------------------------------------------------------------------
# Vectorized Exact Mesh Voxelization + Maximal-Box / Concavity Decomposition
# ---------------------------------------------------------------------------
def _voxelize_mesh_parity(
    verts: np.ndarray,
    faces: np.ndarray,
    lo: np.ndarray,
    cell: np.ndarray,
    dims: tuple[int, int, int],
) -> np.ndarray:
    """Exact Jordan-parity Z-column voxelization of a closed watertight triangle mesh."""
    nx, ny, nz = dims
    # Deterministic sub-micron jitter avoids ray hitting shared triangle edges or vertices.
    xs = lo[0] + (np.arange(nx, dtype=np.float64) + 0.5) * cell[0] + 1.37e-6 * cell[0]
    ys = lo[1] + (np.arange(ny, dtype=np.float64) + 0.5) * cell[1] + 2.91e-6 * cell[1]
    zs = lo[2] + (np.arange(nz, dtype=np.float64) + 0.5) * cell[2]

    gx, gy = np.meshgrid(xs, ys, indexing='ij')
    qx = gx.reshape(-1)  # [M]
    qy = gy.reshape(-1)
    M = qx.shape[0]

    v0 = verts[faces[:, 0]]  # [F, 3]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]

    e1x = v1[:, 0] - v0[:, 0]
    e1y = v1[:, 1] - v0[:, 1]
    e2x = v2[:, 0] - v0[:, 0]
    e2y = v2[:, 1] - v0[:, 1]
    det = e1x * e2y - e1y * e2x  # signed 2D XY area * 2

    # Drop vertical / degenerate triangles in XY projection
    valid_tri = np.abs(det) > 1e-14
    if not np.any(valid_tri):
        return np.zeros((nx, ny, nz), dtype=bool)

    v0 = v0[valid_tri]
    v1 = v1[valid_tri]
    v2 = v2[valid_tri]
    e1x = e1x[valid_tri]
    e1y = e1y[valid_tri]
    e2x = e2x[valid_tri]
    e2y = e2y[valid_tri]
    inv_det = 1.0 / det[valid_tri]
    e1z = v1[:, 2] - v0[:, 2]
    e2z = v2[:, 2] - v0[:, 2]

    tx_lo = np.minimum(np.minimum(v0[:, 0], v1[:, 0]), v2[:, 0])
    tx_hi = np.maximum(np.maximum(v0[:, 0], v1[:, 0]), v2[:, 0])
    ty_lo = np.minimum(np.minimum(v0[:, 1], v1[:, 1]), v2[:, 1])
    ty_hi = np.maximum(np.maximum(v0[:, 1], v1[:, 1]), v2[:, 1])

    # Accumulate parity of z_hit > zs[k] across chunks of triangles (memory bounded!)
    parity = np.zeros((M, nz), dtype=np.uint8)
    chunk = 256
    F = v0.shape[0]
    for f0 in range(0, F, chunk):
        f1 = min(F, f0 + chunk)
        dx = qx[:, None] - v0[None, f0:f1, 0]
        dy = qy[:, None] - v0[None, f0:f1, 1]
        in_bb = (
            (qx[:, None] >= tx_lo[None, f0:f1])
            & (qx[:, None] <= tx_hi[None, f0:f1])
            & (qy[:, None] >= ty_lo[None, f0:f1])
            & (qy[:, None] <= ty_hi[None, f0:f1])
        )
        if not np.any(in_bb):
            continue
        mi, fi_rel = np.nonzero(in_bb)
        fi = fi_rel + f0
        dx_h = dx[mi, fi_rel]
        dy_h = dy[mi, fi_rel]
        u = (dx_h * e2y[fi] - dy_h * e2x[fi]) * inv_det[fi]
        v = (e1x[fi] * dy_h - e1y[fi] * dx_h) * inv_det[fi]
        hit = (u >= -1e-12) & (v >= -1e-12) & (u + v <= 1.0 + 1e-12)
        if not np.any(hit):
            continue
        mi = mi[hit]
        fi = fi[hit]
        u = u[hit]
        v = v[hit]
        z_hit = v0[fi, 2] + u * e1z[fi] + v * e2z[fi]
        # Every hit above z_k flips parity of voxel (m, k)
        above = (z_hit[:, None] > zs[None, :]).astype(np.uint8)
        np.bitwise_xor.at(parity, mi, above)

    return (parity.reshape(nx, ny, nz) & 1).astype(bool)


def _voxelize_mesh_surface_fallback(
    verts: np.ndarray,
    faces: np.ndarray,
    lo: np.ndarray,
    cell: np.ndarray,
    dims: tuple[int, int, int],
) -> np.ndarray:
    """Fallback voxelizer for open thin shells: mark voxels intersecting any triangle."""
    nx, ny, nz = dims
    occ = np.zeros((nx, ny, nz), dtype=bool)
    for tri in faces:
        v0, v1, v2 = verts[tri[0]], verts[tri[1]], verts[tri[2]]
        # Sample barycentric points across triangle at half-voxel spacing
        edge_max = max(
            float(np.linalg.norm(v1 - v0)),
            float(np.linalg.norm(v2 - v0)),
            float(np.linalg.norm(v2 - v1)),
        )
        steps = max(2, int(math.ceil(edge_max / max(0.5 * float(np.min(cell)), 1e-9))))
        for i in range(steps + 1):
            a = i / steps
            for j in range(steps + 1 - i):
                b = j / steps
                p = v0 * (1.0 - a - b) + v1 * a + v2 * b
                idx = np.floor((p - lo) / np.maximum(cell, 1e-12)).astype(int)
                ix = min(max(int(idx[0]), 0), nx - 1)
                iy = min(max(int(idx[1]), 0), ny - 1)
                iz = min(max(int(idx[2]), 0), nz - 1)
                occ[ix, iy, iz] = True
    return occ


def _largest_rect_2d(mask: np.ndarray) -> tuple[int, int, int, int, int]:
    """Find largest solid 1-rectangle in 2D boolean mask -> (area, x0, x1, y0, y1)."""
    rows = mask.tolist()
    ny = len(rows[0]) if rows else 0
    heights = [0] * ny
    best_area = 0
    best_box = (0, 0, 0, 0)
    for x, row in enumerate(rows):
        for y in range(ny):
            heights[y] = heights[y] + 1 if row[y] else 0
        stack: list[tuple[int, int]] = []
        for y in range(ny + 1):
            h = heights[y] if y < ny else 0
            start = y
            while stack and stack[-1][1] > h:
                sy, sh = stack.pop()
                area = sh * (y - sy)
                if area > best_area:
                    best_area = area
                    best_box = (x - sh + 1, x + 1, sy, y)
                start = sy
            if h > 0:
                stack.append((start, h))
    return best_area, best_box[0], best_box[1], best_box[2], best_box[3]


def _extract_maximal_boxes(occ: np.ndarray, max_boxes: int = 48) -> tuple[list[tuple[int, int, int, int, int, int]], np.ndarray]:
    """Greedily partition boolean 3D grid into maximal solid axis-aligned boxes (capped at ``max_boxes``)."""
    rem = occ.copy()
    _, _, nz = rem.shape
    boxes: list[tuple[int, int, int, int, int, int]] = []
    while np.any(rem) and len(boxes) < max_boxes:
        best_vol = 0
        best_b = (0, 0, 0, 0, 0, 0)
        z_nonempty = np.any(rem, axis=(0, 1))
        for z0 in range(nz):
            if not z_nonempty[z0]:
                continue
            slab = rem[:, :, z0].copy()
            for z1 in range(z0 + 1, nz + 1):
                if z1 > z0 + 1:
                    if not z_nonempty[z1 - 1]:
                        break
                    slab &= rem[:, :, z1 - 1]
                if not np.any(slab):
                    break
                # Upper bound prune: even if every True cell formed one rectangle
                dz = z1 - z0
                if int(slab.sum()) * dz <= best_vol:
                    continue
                area, x0, x1, y0, y1 = _largest_rect_2d(slab)
                vol = area * dz
                if vol > best_vol:
                    best_vol = vol
                    best_b = (x0, x1, y0, y1, z0, z1)
        if best_vol <= 0:
            break
        x0, x1, y0, y1, z0, z1 = best_b
        rem[x0:x1, y0:y1, z0:z1] = False
        boxes.append(best_b)
    return boxes, rem


def _voxel_corners_world(
    voxels: np.ndarray,
    lo: np.ndarray,
    cell: np.ndarray,
) -> np.ndarray:
    """Return unique 3D corner coordinates of a set of integer voxel indices [K, 3]."""
    offs = np.array(
        [[dx, dy, dz] for dx in (0, 1) for dy in (0, 1) for dz in (0, 1)],
        dtype=np.int32,
    )
    corners_i = (voxels[:, None, :] + offs[None, :, :]).reshape(-1, 3)
    corners_i = np.unique(corners_i, axis=0)
    return lo[None, :] + corners_i.astype(np.float64) * cell[None, :]


def _aabb_fill_excess(
    vox_a: np.ndarray,
    vox_b: np.ndarray,
) -> tuple[float, float]:
    """Concavity cost of merging two voxel clusters: (extra_empty_voxels, center_dist2)."""
    lo_a = vox_a.min(axis=0)
    hi_a = vox_a.max(axis=0) + 1
    lo_b = vox_b.min(axis=0)
    hi_b = vox_b.max(axis=0) + 1
    lo_u = np.minimum(lo_a, lo_b)
    hi_u = np.maximum(hi_a, hi_b)
    vol_u = float(np.prod(hi_u - lo_u))
    n_occ = float(vox_a.shape[0] + vox_b.shape[0])
    # Penalize non-touching merges heavily so disconnected opposite walls NEVER merge across a cavity!
    gap = np.maximum(0, np.maximum(lo_a - hi_b, lo_b - hi_a))
    gap_pen = float(np.sum(gap)) * max(vol_u, 10.0) * 4.0
    excess = max(vol_u - n_occ, 0.0) + gap_pen
    ca = vox_a.mean(axis=0)
    cb = vox_b.mean(axis=0)
    dist2 = float(np.sum((ca - cb) ** 2))
    return excess, dist2


def decompose_concave_mesh(
    vertices: Any,
    faces: Any,
    *,
    max_parts: int = 12,
    resolution: int = 16,
    recenter: bool = True,
) -> CompoundShape:
    """Auto-decompose an arbitrary concave triangle mesh into a ``CompoundShape`` (pure NumPy/SciPy).

    Uses vectorized exact Jordan-parity ray voxelization followed by greedy maximal-inscribed-box
    extraction and concavity-minimizing adjacent cluster merging up to ``max_parts`` convex parts.
    Exact on axis-aligned L-brackets, U-channels, and rectangular bins; cavity-preserving on bowls
    and curved hollow cups.
    """
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if verts.shape[0] < 4 or tris.shape[0] < 4:
        raise ValueError('decompose_concave_mesh requires a valid 3D mesh (>= 4 vertices and faces)')
    res = max(int(resolution), 4)
    cap = max(int(max_parts), 1)

    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    ext = hi - lo
    max_ext = float(np.max(ext))
    if max_ext <= 1e-9:
        raise ValueError('Degenerate zero-extent mesh')

    # Choose proportional grid resolution so thin features are preserved cleanly
    dx = max_ext / float(res)
    nx = max(2, min(res, int(round(ext[0] / dx))))
    ny = max(2, min(res, int(round(ext[1] / dx))))
    nz = max(2, min(res, int(round(ext[2] / dx))))
    cell = ext / np.array([nx, ny, nz], dtype=np.float64)

    occ = _voxelize_mesh_parity(verts, tris, lo, cell, (nx, ny, nz))
    if not np.any(occ):
        occ = _voxelize_mesh_surface_fallback(verts, tris, lo, cell, (nx, ny, nz))
    if not np.any(occ):
        # Final fallback: single convex hull of input vertices
        h = make_convex_hull_from_points(verts)
        return CompoundShape([(h, tuple(h.com_offset.tolist()), (0.0, 0.0, 0.0, 1.0))], recenter=recenter)

    raw_boxes, rem_occ = _extract_maximal_boxes(occ, max_boxes=max(cap * 3, 24))

    # Represent each part with cached integer AABB & centroid for O(P^2) NumPy-vectorized merging
    parts: list[dict[str, Any]] = []
    for x0, x1, y0, y1, z0, z1 in raw_boxes:
        gx, gy, gz = np.meshgrid(
            np.arange(x0, x1, dtype=np.int32),
            np.arange(y0, y1, dtype=np.int32),
            np.arange(z0, z1, dtype=np.int32),
            indexing='ij',
        )
        vox = np.stack((gx, gy, gz), axis=-1).reshape(-1, 3)
        parts.append(
            {
                'box': (x0, x1, y0, y1, z0, z1),
                'vox': vox,
                'lo': np.array([x0, y0, z0], dtype=np.int32),
                'hi': np.array([x1, y1, z1], dtype=np.int32),
                'sum': vox.sum(axis=0).astype(np.float64),
                'cnt': int(vox.shape[0]),
            }
        )

    # Assign any leftover curved-surface voxels to their nearest existing part (zero cavity bridging!)
    if np.any(rem_occ) and parts:
        rem_idx = np.argwhere(rem_occ).astype(np.int32)
        cens = np.stack([p['sum'] / float(p['cnt']) for p in parts], axis=0)
        d2 = np.sum((rem_idx[:, None, :].astype(np.float64) - cens[None, :, :]) ** 2, axis=-1)
        owners = np.argmin(d2, axis=1)
        for pid in np.unique(owners):
            add_v = rem_idx[owners == pid]
            p = parts[int(pid)]
            merged = np.concatenate([p['vox'], add_v], axis=0)
            lo_m = np.minimum(p['lo'], add_v.min(axis=0))
            hi_m = np.maximum(p['hi'], add_v.max(axis=0) + 1)
            cnt_m = int(merged.shape[0])
            is_box = int(np.prod(hi_m - lo_m)) == cnt_m
            p['vox'] = merged
            p['lo'] = lo_m
            p['hi'] = hi_m
            p['sum'] = p['sum'] + add_v.sum(axis=0).astype(np.float64)
            p['cnt'] = cnt_m
            p['box'] = (
                (int(lo_m[0]), int(hi_m[0]), int(lo_m[1]), int(hi_m[1]), int(lo_m[2]), int(hi_m[2]))
                if is_box
                else None
            )

    # If more parts than max_parts, greedily merge the pair with smallest cavity-fill cost
    while len(parts) > cap:
        n_p = len(parts)
        los = np.stack([p['lo'] for p in parts], axis=0)         # [P, 3]
        his = np.stack([p['hi'] for p in parts], axis=0)         # [P, 3]
        cnts = np.array([p['cnt'] for p in parts], dtype=np.float64)
        cens = np.stack([p['sum'] / float(p['cnt']) for p in parts], axis=0)

        lo_u = np.minimum(los[:, None, :], los[None, :, :])      # [P, P, 3]
        hi_u = np.maximum(his[:, None, :], his[None, :, :])      # [P, P, 3]
        vol_u = np.prod((hi_u - lo_u).astype(np.float64), axis=-1)
        occ_u = cnts[:, None] + cnts[None, :]
        gap = np.maximum(0, np.maximum(los[:, None, :] - his[None, :, :], los[None, :, :] - his[:, None, :]))
        gap_sum = gap.sum(axis=-1).astype(np.float64)
        excess = np.maximum(vol_u - occ_u, 0.0) + gap_sum * np.maximum(vol_u, 10.0) * 4.0
        dist2 = np.sum((cens[:, None, :] - cens[None, :, :]) ** 2, axis=-1)
        score = excess + 1e-4 * dist2
        iu, ju = np.triu_indices(n_p, k=1)
        best_flat = int(np.argmin(score[iu, ju]))
        i, j = int(iu[best_flat]), int(ju[best_flat])

        merged_vox = np.concatenate([parts[i]['vox'], parts[j]['vox']], axis=0)
        lo_m = np.minimum(parts[i]['lo'], parts[j]['lo'])
        hi_m = np.maximum(parts[i]['hi'], parts[j]['hi'])
        cnt_m = parts[i]['cnt'] + parts[j]['cnt']
        is_exact_box = int(np.prod(hi_m - lo_m)) == cnt_m
        parts[i] = {
            'box': (int(lo_m[0]), int(hi_m[0]), int(lo_m[1]), int(hi_m[1]), int(lo_m[2]), int(hi_m[2]))
            if is_exact_box
            else None,
            'vox': merged_vox,
            'lo': lo_m,
            'hi': hi_m,
            'sum': parts[i]['sum'] + parts[j]['sum'],
            'cnt': cnt_m,
        }
        parts.pop(j)

    # Convert each finalized part into a crisp BoxShape (if solid rectangular) or ConvexHullShape
    children: list[tuple[CollisionShape, tuple[float, float, float], tuple[float, float, float, float]]] = []
    for p in parts:
        b = p['box']
        if b is not None:
            x0, x1, y0, y1, z0, z1 = b
            b_lo = lo + np.array([x0, y0, z0], dtype=np.float64) * cell
            b_hi = lo + np.array([x1, y1, z1], dtype=np.float64) * cell
            center = 0.5 * (b_lo + b_hi)
            half = np.maximum(0.5 * (b_hi - b_lo), 1e-4)
            children.append(
                (
                    BoxShape((float(half[0]), float(half[1]), float(half[2]))),
                    (float(center[0]), float(center[1]), float(center[2])),
                    (0.0, 0.0, 0.0, 1.0),
                )
            )
        else:
            pts = _voxel_corners_world(p['vox'], lo, cell)
            hull: ConvexHullShape = make_convex_hull_from_points(pts)
            children.append(
                (
                    hull,
                    (float(hull.com_offset[0]), float(hull.com_offset[1]), float(hull.com_offset[2])),
                    (0.0, 0.0, 0.0, 1.0),
                )
            )

    return CompoundShape(children, recenter=recenter)


# ---------------------------------------------------------------------------
# Watertight Extruded 2D-Polygon Helper (for L-Bracket & U-Channel Meshes)
# ---------------------------------------------------------------------------
def _extrude_xz_polygon(
    poly_xz: Sequence[tuple[float, float]],
    width_y: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight outward-CCW triangle mesh by extruding a CCW 2D (x, z) polygon along Y."""
    pts2 = np.asarray(poly_xz, dtype=np.float64)
    n = pts2.shape[0]
    hy = 0.5 * float(width_y)

    # Vertices: [0..n-1] at y = -hy (front), [n..2n-1] at y = +hy (back)
    verts = np.zeros((2 * n, 3), dtype=np.float64)
    verts[:n, 0] = pts2[:, 0]
    verts[:n, 1] = -hy
    verts[:n, 2] = pts2[:, 1]
    verts[n:, 0] = pts2[:, 0]
    verts[n:, 1] = hy
    verts[n:, 2] = pts2[:, 1]

    # Ear-clipping triangulation of CCW 2D polygon in (x, z)
    def _cross2(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    def _pt_in_tri(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
        c1 = _cross2(a, b, p)
        c2 = _cross2(b, c, p)
        c3 = _cross2(c, a, p)
        return (c1 >= -1e-12) and (c2 >= -1e-12) and (c3 >= -1e-12)

    rem = list(range(n))
    tris_2d: list[tuple[int, int, int]] = []
    guard = 0
    while len(rem) > 3 and guard < n * n:
        guard += 1
        clipped = False
        m = len(rem)
        for i in range(m):
            i0 = rem[(i - 1) % m]
            i1 = rem[i]
            i2 = rem[(i + 1) % m]
            if _cross2(pts2[i0], pts2[i1], pts2[i2]) <= 1e-12:
                continue
            inside_any = False
            for j in rem:
                if j in (i0, i1, i2):
                    continue
                if _pt_in_tri(pts2[j], pts2[i0], pts2[i1], pts2[i2]):
                    inside_any = True
                    break
            if not inside_any:
                tris_2d.append((i0, i1, i2))
                rem.pop(i)
                clipped = True
                break
        if not clipped:
            break
    if len(rem) == 3:
        tris_2d.append((rem[0], rem[1], rem[2]))

    faces: list[tuple[int, int, int]] = []
    # Note: in (x, y, z), (e_x) x (e_z) = -e_y!
    # So CCW (i0, i1, i2) in (x, z) has normal along -Y (outward on y = -hy face!).
    for i0, i1, i2 in tris_2d:
        faces.append((i0, i1, i2))                # y = -hy face, normal = (0, -1, 0)
        faces.append((n + i0, n + i2, n + i1))    # y = +hy face, normal = (0, +1, 0)

    # Perimeter side walls
    for k in range(n):
        k1 = (k + 1) % n
        # Edge from k to k1 on y=-hy, and k+n to k1+n on y=+hy.
        # Outward normal of CCW (x,z) edge (dx, 0, dz) is (dz, 0, -dx) = edge x (-e_y) = (+e_y) x (-edge).
        # Cross(v[k1]-v[k], v[k+n]-v[k]) = (dx,0,dz) x (0,2hy,0) = (-2hy*dz, 0, 2hy*dx) -> inward!
        # Reverse winding -> (k, k+n, k1+n) and (k, k1+n, k1) points outward!
        faces.append((k, n + k, n + k1))
        faces.append((k, n + k1, k1))

    return verts, np.asarray(faces, dtype=np.int32)


# ---------------------------------------------------------------------------
# Procedural Non-Convex Builders (Watertight Mesh + Exact CompoundShape)
# ---------------------------------------------------------------------------
def make_hollow_cup_mesh(
    outer_radius: float = 0.06,
    inner_radius: float = 0.048,
    height: float = 0.10,
    bottom_thickness: float = 0.014,
    n_sides: int = 8,
    *,
    recenter: bool = True,
) -> NonConvexMesh:
    """Build a watertight hollow polygonal cup mesh and its exact ``CompoundShape``.

    The cup stands upright along ``+Z`` with cavity opening at ``+Z``. Both the returned
    triangle mesh and ``CompoundShape`` share the exact same COM-centered local frame when
    ``recenter=True`` (default).
    """
    r_out = float(outer_radius)
    r_in = float(inner_radius)
    h = float(height)
    t_bot = float(bottom_thickness)
    ns = int(n_sides)
    if not (0.0 < r_in < r_out):
        raise ValueError(f'Require 0 < inner_radius < outer_radius, got {r_in}, {r_out}')
    if not (0.0 < t_bot < h):
        raise ValueError(f'Require 0 < bottom_thickness < height, got {t_bot}, {h}')
    if ns < 4 or ns > 20:
        raise ValueError(f'n_sides must be in [4, 20], got {ns}')

    dth = 2.0 * math.pi / float(ns)
    cos_half = math.cos(0.5 * dth)
    tan_half = math.tan(0.5 * dth)

    # Bottom prism: regular n_sides-gon whose flat faces have apothem r_out
    r_out_vert = r_out / cos_half
    r_in_vert = r_in / cos_half
    bottom_prism = make_prism_hull(ns, r_out_vert, t_bot)
    # Note: make_prism_hull vertices lie at angles k*dth, so flat faces are at (k+0.5)*dth!
    children: list[tuple[CollisionShape, tuple[float, float, float], tuple[float, float, float, float]]] = [
        (bottom_prism, (0.0, 0.0, 0.5 * t_bot), (0.0, 0.0, 0.0, 1.0))
    ]

    wall_h = h - t_bot
    hx_wall = 0.5 * (r_out - r_in)
    hy_wall = r_out * tan_half  # overlaps slightly at outer bevels -> zero corner gaps
    hz_wall = 0.5 * wall_h
    r_mid = 0.5 * (r_in + r_out)
    z_wall = t_bot + hz_wall
    wall_box = BoxShape((hx_wall, hy_wall, hz_wall))
    for k in range(ns):
        th = (k + 0.5) * dth
        cx = r_mid * math.cos(th)
        cy = r_mid * math.sin(th)
        qz = math.sin(0.5 * th)
        qw = math.cos(0.5 * th)
        children.append((wall_box, (cx, cy, z_wall), (0.0, 0.0, qz, qw)))

    compound = CompoundShape(children, recenter=recenter)

    # Matching watertight triangle mesh (outer/inner n_sides-gon rings)
    ang = dth * np.arange(ns, dtype=np.float64)
    ca, sa = np.cos(ang), np.sin(ang)
    # Vertex layout:
    #   0..ns-1       : outer bottom ring (z = 0)
    #   ns..2*ns-1    : outer top ring    (z = h)
    #   2*ns..3*ns-1  : inner top ring    (z = h)
    #   3*ns..4*ns-1  : inner floor ring  (z = t_bot)
    #   4*ns          : outer bottom center (0, 0, 0)
    #   4*ns + 1      : inner floor center  (0, 0, t_bot)
    verts = np.zeros((4 * ns + 2, 3), dtype=np.float64)
    verts[0:ns, 0] = r_out_vert * ca
    verts[0:ns, 1] = r_out_vert * sa
    verts[0:ns, 2] = 0.0
    verts[ns : 2 * ns, 0] = r_out_vert * ca
    verts[ns : 2 * ns, 1] = r_out_vert * sa
    verts[ns : 2 * ns, 2] = h
    verts[2 * ns : 3 * ns, 0] = r_in_vert * ca
    verts[2 * ns : 3 * ns, 1] = r_in_vert * sa
    verts[2 * ns : 3 * ns, 2] = h
    verts[3 * ns : 4 * ns, 0] = r_in_vert * ca
    verts[3 * ns : 4 * ns, 1] = r_in_vert * sa
    verts[3 * ns : 4 * ns, 2] = t_bot
    verts[4 * ns] = (0.0, 0.0, 0.0)
    verts[4 * ns + 1] = (0.0, 0.0, t_bot)

    faces: list[tuple[int, int, int]] = []
    c_bot = 4 * ns
    c_flr = 4 * ns + 1
    for k in range(ns):
        k1 = (k + 1) % ns
        # Outer bottom cap (normal -Z)
        faces.append((c_bot, k1, k))
        # Outer wall (normal outward radial)
        faces.append((k, k1, ns + k1))
        faces.append((k, ns + k1, ns + k))
        # Top rim annulus (normal +Z)
        faces.append((ns + k, ns + k1, 2 * ns + k1))
        faces.append((ns + k, 2 * ns + k1, 2 * ns + k))
        # Inner cavity wall (normal inward radial toward Z axis)
        faces.append((2 * ns + k, 2 * ns + k1, 3 * ns + k1))
        faces.append((2 * ns + k, 3 * ns + k1, 3 * ns + k))
        # Inner floor cap (normal +Z)
        faces.append((c_flr, 3 * ns + k, 3 * ns + k1))

    if recenter:
        verts = verts - compound.com_offset[None, :]

    return NonConvexMesh(
        vertices=verts.astype(np.float32),
        faces=np.asarray(faces, dtype=np.int32),
        compound=compound,
    )


def make_l_bracket_mesh(
    arm_x: float = 0.14,
    arm_z: float = 0.14,
    width_y: float = 0.06,
    thickness: float = 0.025,
    *,
    recenter: bool = True,
) -> NonConvexMesh:
    """Build a watertight L-bracket mesh and its exact 2-box ``CompoundShape``."""
    ax = float(arm_x)
    az = float(arm_z)
    wy = float(width_y)
    t = float(thickness)
    if not (0.0 < t < ax and 0.0 < t < az and wy > 0.0):
        raise ValueError(f'Invalid L-bracket dimensions: arm_x={ax}, arm_z={az}, width_y={wy}, thickness={t}')

    base_box = BoxShape((0.5 * ax, 0.5 * wy, 0.5 * t))
    up_box = BoxShape((0.5 * t, 0.5 * wy, 0.5 * (az - t)))
    compound = CompoundShape(
        [
            (base_box, (0.5 * ax, 0.0, 0.5 * t), (0.0, 0.0, 0.0, 1.0)),
            (up_box, (0.5 * t, 0.0, t + 0.5 * (az - t)), (0.0, 0.0, 0.0, 1.0)),
        ],
        recenter=recenter,
    )

    poly_xz = [
        (0.0, 0.0),
        (ax, 0.0),
        (ax, t),
        (t, t),
        (t, az),
        (0.0, az),
    ]
    verts, faces = _extrude_xz_polygon(poly_xz, wy)
    if recenter:
        verts = verts - compound.com_offset[None, :]

    return NonConvexMesh(
        vertices=verts.astype(np.float32),
        faces=faces.astype(np.int32),
        compound=compound,
    )


def make_u_channel_mesh(
    outer_x: float = 0.16,
    width_y: float = 0.08,
    wall_h: float = 0.09,
    thickness: float = 0.02,
    *,
    recenter: bool = True,
) -> NonConvexMesh:
    """Build a watertight U-channel mesh and its exact 3-box ``CompoundShape``."""
    ox = float(outer_x)
    wy = float(width_y)
    wh = float(wall_h)
    t = float(thickness)
    if not (0.0 < 2.0 * t < ox and 0.0 < t < wh and wy > 0.0):
        raise ValueError(f'Invalid U-channel dimensions: outer_x={ox}, width_y={wy}, wall_h={wh}, thickness={t}')

    hx = 0.5 * ox
    base_box = BoxShape((hx, 0.5 * wy, 0.5 * t))
    wall_box = BoxShape((0.5 * t, 0.5 * wy, 0.5 * (wh - t)))
    z_wall = t + 0.5 * (wh - t)
    compound = CompoundShape(
        [
            (base_box, (0.0, 0.0, 0.5 * t), (0.0, 0.0, 0.0, 1.0)),
            (wall_box, (-hx + 0.5 * t, 0.0, z_wall), (0.0, 0.0, 0.0, 1.0)),
            (wall_box, (hx - 0.5 * t, 0.0, z_wall), (0.0, 0.0, 0.0, 1.0)),
        ],
        recenter=recenter,
    )

    poly_xz = [
        (-hx, 0.0),
        (hx, 0.0),
        (hx, wh),
        (hx - t, wh),
        (hx - t, t),
        (-hx + t, t),
        (-hx + t, wh),
        (-hx, wh),
    ]
    verts, faces = _extrude_xz_polygon(poly_xz, wy)
    if recenter:
        verts = verts - compound.com_offset[None, :]

    return NonConvexMesh(
        vertices=verts.astype(np.float32),
        faces=faces.astype(np.int32),
        compound=compound,
    )
