"""GPU Triangle-Mesh Bounding Volume Hierarchy (BVH) & Robotics Test Mesh Generators.

Builds a Surface Area Heuristic (binned SAH) binary BVH with guaranteed bounded depth
(``max_depth < 60`` for zero-overflow fixed-stack GPU traversal), uploads compact
32-byte-aligned nodes and 48-byte-aligned reordered triangles to CUDA VRAM, and provides
NVRTC CUDA device code for iterative near-child-first BVH traversal with watertight
Möller–Trumbore ray-triangle intersection (1 thread = 1 ray, zero recursion, zero host
sync, full ``torch.cuda.CUDAGraph`` compatibility).
"""
from __future__ import annotations

import itertools
import math
from typing import Sequence

import numpy as np
import torch

__all__ = [
    'BVH_DEVICE_CUH',
    'GpuTriangleBVH',
    'make_box_mesh',
    'make_stairs_mesh',
    'make_corrugated_pipe_mesh',
    'make_rubble_field_mesh',
]

_NEXT_BVH_UID = itertools.count(1)
_AABB_PAD = 1e-6  # Conservative AABB padding for watertight boundary slab tests
_SAH_BINS = 16
_MAX_SAFE_DEPTH = 32  # Switch to balanced median split above this depth -> max_depth < 60 even for 100M tris


# ---------------------------------------------------------------------------
# CUDA Device Code: Iterative Stack-Based BVH + Watertight Moller-Trumbore
# ---------------------------------------------------------------------------
BVH_DEVICE_CUH = r"""
struct BvhHit {
    float t;
    float normal[3];
    int tri_id;
    int mat_id;
    int hit;
};

__device__ __forceinline__ bool bvh_intersect_aabb(
    float ox, float oy, float oz,
    float inv_dx, float inv_dy, float inv_dz,
    float bmin_x, float bmin_y, float bmin_z,
    float bmax_x, float bmax_y, float bmax_z,
    float t_min, float t_max,
    float& t_enter
) {
    const float tx0 = (bmin_x - ox) * inv_dx;
    const float tx1 = (bmax_x - ox) * inv_dx;
    float tmin = fminf(tx0, tx1);
    float tmax = fmaxf(tx0, tx1);

    const float ty0 = (bmin_y - oy) * inv_dy;
    const float ty1 = (bmax_y - oy) * inv_dy;
    tmin = fmaxf(tmin, fminf(ty0, ty1));
    tmax = fminf(tmax, fmaxf(ty0, ty1));

    const float tz0 = (bmin_z - oz) * inv_dz;
    const float tz1 = (bmax_z - oz) * inv_dz;
    tmin = fmaxf(tmin, fminf(tz0, tz1));
    tmax = fminf(tmax, fmaxf(tz0, tz1));

    t_enter = fmaxf(tmin, t_min);
    return (tmax >= t_enter) && (t_enter <= t_max);
}

__device__ __noinline__ BvhHit bvh_trace_ray(
    float ox, float oy, float oz,
    float dx, float dy, float dz,
    float t_min, float t_max,
    const int4* __restrict__ nodes,
    const int4* __restrict__ tris,
    int two_sided,
    int flip_backface
) {
    BvhHit out;
    out.t = t_max;
    out.normal[0] = 0.0f;
    out.normal[1] = 0.0f;
    out.normal[2] = 0.0f;
    out.tri_id = -1;
    out.mat_id = -1;
    out.hit = 0;

    if (nodes == nullptr || tris == nullptr || t_min > t_max) {
        return out;
    }

    const float inv_dx = (fabsf(dx) > 1e-18f) ? (1.0f / dx) : ((dx < 0.0f) ? -1e18f : 1e18f);
    const float inv_dy = (fabsf(dy) > 1e-18f) ? (1.0f / dy) : ((dy < 0.0f) ? -1e18f : 1e18f);
    const float inv_dz = (fabsf(dz) > 1e-18f) ? (1.0f / dz) : ((dz < 0.0f) ? -1e18f : 1e18f);

    float best_t = t_max;
    int best_ti = -1;

    // Test root AABB first
    {
        const int4 r0 = nodes[0];
        const int4 r1 = nodes[1];
        float t_root;
        if (!bvh_intersect_aabb(
                ox, oy, oz, inv_dx, inv_dy, inv_dz,
                __int_as_float(r0.x), __int_as_float(r0.y), __int_as_float(r0.z),
                __int_as_float(r1.x), __int_as_float(r1.y), __int_as_float(r1.z),
                t_min, best_t, t_root)) {
            return out;
        }
    }

    int stack_node[64];
    float stack_t[64];
    int sp = 0;
    int curr = 0;
    const float edge_eps = 1e-6f;

    while (true) {
        const int4 n0 = nodes[curr * 2 + 0];
        const int4 n1 = nodes[curr * 2 + 1];
        const int left_or_start = n0.w;
        const int right_or_neg_cnt = n1.w;

        if (right_or_neg_cnt < 0) {
            const int tri_start = left_or_start;
            const int tri_end = tri_start - right_or_neg_cnt;
            for (int ti = tri_start; ti < tri_end; ++ti) {
                const int4 t0 = tris[ti * 3 + 0];
                const int4 t1 = tris[ti * 3 + 1];
                const int4 t2 = tris[ti * 3 + 2];
                const float v0x = __int_as_float(t0.x);
                const float v0y = __int_as_float(t0.y);
                const float v0z = __int_as_float(t0.z);
                const float e1x = __int_as_float(t1.x);
                const float e1y = __int_as_float(t1.y);
                const float e1z = __int_as_float(t1.z);
                const float e2x = __int_as_float(t2.x);
                const float e2y = __int_as_float(t2.y);
                const float e2z = __int_as_float(t2.z);

                // Watertight Moller-Trumbore intersection
                const float px = dy * e2z - dz * e2y;
                const float py = dz * e2x - dx * e2z;
                const float pz = dx * e2y - dy * e2x;
                const float det = e1x * px + e1y * py + e1z * pz;
                const bool det_ok = (two_sided != 0) ? (fabsf(det) > 1e-14f) : (det > 1e-14f);
                if (det_ok) {
                    const float inv_det = 1.0f / det;
                    const float tx = ox - v0x;
                    const float ty = oy - v0y;
                    const float tz = oz - v0z;
                    const float u = (tx * px + ty * py + tz * pz) * inv_det;
                    if (u >= -edge_eps && u <= 1.0f + edge_eps) {
                        const float qx = ty * e1z - tz * e1y;
                        const float qy = tz * e1x - tx * e1z;
                        const float qz = tx * e1y - ty * e1x;
                        const float v = (dx * qx + dy * qy + dz * qz) * inv_det;
                        if (v >= -edge_eps && (u + v) <= 1.0f + edge_eps) {
                            const float t_hit = (e2x * qx + e2y * qy + e2z * qz) * inv_det;
                            if (isfinite(t_hit) && t_hit >= t_min &&
                                (t_hit < best_t || (best_ti < 0 && t_hit <= best_t))) {
                                best_t = t_hit;
                                best_ti = ti;
                            }
                        }
                    }
                }
            }
        } else {
            const int lc = left_or_start;
            const int rc = right_or_neg_cnt;
            const int4 l0 = nodes[lc * 2 + 0];
            const int4 l1 = nodes[lc * 2 + 1];
            const int4 r0 = nodes[rc * 2 + 0];
            const int4 r1 = nodes[rc * 2 + 1];
            float tl = 0.0f;
            float tr = 0.0f;
            const bool hl = bvh_intersect_aabb(
                ox, oy, oz, inv_dx, inv_dy, inv_dz,
                __int_as_float(l0.x), __int_as_float(l0.y), __int_as_float(l0.z),
                __int_as_float(l1.x), __int_as_float(l1.y), __int_as_float(l1.z),
                t_min, best_t, tl);
            const bool hr = bvh_intersect_aabb(
                ox, oy, oz, inv_dx, inv_dy, inv_dz,
                __int_as_float(r0.x), __int_as_float(r0.y), __int_as_float(r0.z),
                __int_as_float(r1.x), __int_as_float(r1.y), __int_as_float(r1.z),
                t_min, best_t, tr);
            if (hl && hr) {
                if (tl <= tr) {
                    if (sp < 64) { stack_node[sp] = rc; stack_t[sp] = tr; ++sp; }
                    curr = lc;
                } else {
                    if (sp < 64) { stack_node[sp] = lc; stack_t[sp] = tl; ++sp; }
                    curr = rc;
                }
                continue;
            } else if (hl) {
                curr = lc;
                continue;
            } else if (hr) {
                curr = rc;
                continue;
            }
        }

        bool popped = false;
        while (sp > 0) {
            --sp;
            if (stack_t[sp] <= best_t) {
                curr = stack_node[sp];
                popped = true;
                break;
            }
        }
        if (!popped) break;
    }

    if (best_ti >= 0) {
        const int4 t0 = tris[best_ti * 3 + 0];
        const int4 t1 = tris[best_ti * 3 + 1];
        const int4 t2 = tris[best_ti * 3 + 2];
        const float e1x = __int_as_float(t1.x);
        const float e1y = __int_as_float(t1.y);
        const float e1z = __int_as_float(t1.z);
        const float e2x = __int_as_float(t2.x);
        const float e2y = __int_as_float(t2.y);
        const float e2z = __int_as_float(t2.z);
        float nx = e1y * e2z - e1z * e2y;
        float ny = e1z * e2x - e1x * e2z;
        float nz = e1x * e2y - e1y * e2x;
        const float nlen = sqrtf(nx * nx + ny * ny + nz * nz);
        if (nlen > 1e-18f) {
            const float inv_n = 1.0f / nlen;
            nx *= inv_n; ny *= inv_n; nz *= inv_n;
        } else {
            nx = 0.0f; ny = 0.0f; nz = 1.0f;
        }
        if (flip_backface != 0 && (nx * dx + ny * dy + nz * dz) > 0.0f) {
            nx = -nx; ny = -ny; nz = -nz;
        }
        out.t = best_t;
        out.normal[0] = nx;
        out.normal[1] = ny;
        out.normal[2] = nz;
        out.tri_id = t0.w;
        out.mat_id = t1.w;
        out.hit = 1;
    }
    return out;
}
"""


# ---------------------------------------------------------------------------
# Built-in Watertight Robotics Test Mesh Generators
# ---------------------------------------------------------------------------
def make_box_mesh(
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    half_extents: tuple[float, float, float] = (0.5, 0.5, 0.5),
    *,
    device: str | torch.device = 'cpu',
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a watertight axis-aligned box mesh (8 vertices, 12 triangles, outward normals)."""
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    hx, hy, hz = float(half_extents[0]), float(half_extents[1]), float(half_extents[2])
    if hx <= 0.0 or hy <= 0.0 or hz <= 0.0:
        raise ValueError('half_extents must be strictly positive')
    verts = np.array(
        [
            [cx - hx, cy - hy, cz - hz],  # 0
            [cx + hx, cy - hy, cz - hz],  # 1
            [cx + hx, cy + hy, cz - hz],  # 2
            [cx - hx, cy + hy, cz - hz],  # 3
            [cx - hx, cy - hy, cz + hz],  # 4
            [cx + hx, cy - hy, cz + hz],  # 5
            [cx + hx, cy + hy, cz + hz],  # 6
            [cx - hx, cy + hy, cz + hz],  # 7
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [4, 5, 6], [4, 6, 7],  # +Z top
            [0, 2, 1], [0, 3, 2],  # -Z bottom
            [1, 2, 6], [1, 6, 5],  # +X front
            [0, 4, 7], [0, 7, 3],  # -X back
            [2, 3, 7], [2, 7, 6],  # +Y left
            [0, 1, 5], [0, 5, 4],  # -Y right
        ],
        dtype=np.int32,
    )
    return (
        torch.from_numpy(verts).to(device=device, dtype=dtype),
        torch.from_numpy(faces).to(device=device, dtype=torch.int32),
    )


def _append_subdiv_quad(
    verts: list[tuple[float, float, float]],
    faces: list[tuple[int, int, int]],
    p00: np.ndarray,
    p10: np.ndarray,
    p11: np.ndarray,
    p01: np.ndarray,
    nu: int,
    nv: int,
) -> None:
    """Append a ``(nu x nv)`` subdivided quad with outward normal aligned to ``(p10-p00) x (p01-p00)``."""
    base = len(verts)
    for iu in range(nu + 1):
        u = iu / nu
        for iv in range(nv + 1):
            v = iv / nv
            p = (1.0 - u) * (1.0 - v) * p00 + u * (1.0 - v) * p10 + u * v * p11 + (1.0 - u) * v * p01
            verts.append((float(p[0]), float(p[1]), float(p[2])))
    stride = nv + 1
    for iu in range(nu):
        for iv in range(nv):
            i00 = base + iu * stride + iv
            i10 = base + (iu + 1) * stride + iv
            i11 = base + (iu + 1) * stride + (iv + 1)
            i01 = base + iu * stride + (iv + 1)
            faces.append((i00, i10, i11))
            faces.append((i00, i11, i01))


def make_stairs_mesh(
    num_steps: int = 8,
    step_run: float = 0.25,
    step_rise: float = 0.15,
    width: float = 1.5,
    start_x: float = 0.0,
    base_z: float = 0.0,
    *,
    include_landing: bool = True,
    landing_run: float = 0.5,
    subdiv_x: int = 1,
    subdiv_y: int = 1,
    device: str | torch.device = 'cpu',
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a watertight staircase mesh ascending along ``+X`` centered at ``y = 0``.

    For ``k in 0..num_steps-1``, tread ``k`` occupies ``x in [start_x + k*step_run, start_x + (k+1)*step_run]``
    at height ``z = base_z + (k + 1) * step_rise``. If ``include_landing`` is True, an additional top
    landing extends from ``start_x + num_steps*step_run`` by ``landing_run`` at ``z = base_z + num_steps*step_rise``.
    """
    n_steps = int(num_steps)
    sx = max(1, int(subdiv_x))
    sy = max(1, int(subdiv_y))
    if n_steps < 1 or step_run <= 0.0 or step_rise <= 0.0 or width <= 0.0:
        raise ValueError('num_steps >= 1 and step_run, step_rise, width > 0 required')

    hy = 0.5 * float(width)
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []

    # Build risers, treads, and stepped side walls per step
    for k in range(n_steps):
        x0 = float(start_x) + k * float(step_run)
        x1 = float(start_x) + (k + 1) * float(step_run)
        z_lo = float(base_z) + k * float(step_rise)
        z_hi = float(base_z) + (k + 1) * float(step_rise)

        # Riser at x = x0, normal -X: (p10-p00) along +Z, (p01-p00) along +Y -> (+Z)x(+Y) = -X
        _append_subdiv_quad(
            verts, faces,
            np.array([x0, -hy, z_lo]), np.array([x0, -hy, z_hi]),
            np.array([x0, +hy, z_hi]), np.array([x0, +hy, z_lo]),
            sx, sy,
        )
        # Tread at z = z_hi, normal +Z: (+X)x(+Y) = +Z
        _append_subdiv_quad(
            verts, faces,
            np.array([x0, -hy, z_hi]), np.array([x1, -hy, z_hi]),
            np.array([x1, +hy, z_hi]), np.array([x0, +hy, z_hi]),
            sx, sy,
        )
        # Side wall column at y = +hy, normal +Y: (-X)x(+Z) = +Y
        _append_subdiv_quad(
            verts, faces,
            np.array([x1, +hy, float(base_z)]), np.array([x0, +hy, float(base_z)]),
            np.array([x0, +hy, z_hi]), np.array([x1, +hy, z_hi]),
            1, 1,
        )
        # Side wall column at y = -hy, normal -Y: (+X)x(+Z) = -Y
        _append_subdiv_quad(
            verts, faces,
            np.array([x0, -hy, float(base_z)]), np.array([x1, -hy, float(base_z)]),
            np.array([x1, -hy, z_hi]), np.array([x0, -hy, z_hi]),
            1, 1,
        )

    x_end = float(start_x) + n_steps * float(step_run)
    z_top = float(base_z) + n_steps * float(step_rise)
    if include_landing and landing_run > 0.0:
        x_land = x_end + float(landing_run)
        _append_subdiv_quad(
            verts, faces,
            np.array([x_end, -hy, z_top]), np.array([x_land, -hy, z_top]),
            np.array([x_land, +hy, z_top]), np.array([x_end, +hy, z_top]),
            sx, sy,
        )
        _append_subdiv_quad(
            verts, faces,
            np.array([x_land, +hy, float(base_z)]), np.array([x_end, +hy, float(base_z)]),
            np.array([x_end, +hy, z_top]), np.array([x_land, +hy, z_top]),
            1, 1,
        )
        _append_subdiv_quad(
            verts, faces,
            np.array([x_end, -hy, float(base_z)]), np.array([x_land, -hy, float(base_z)]),
            np.array([x_land, -hy, z_top]), np.array([x_end, -hy, z_top]),
            1, 1,
        )
        x_end = x_land

    # Back wall at x = x_end, normal +X: (+Y)x(+Z) = +X
    _append_subdiv_quad(
        verts, faces,
        np.array([x_end, -hy, float(base_z)]), np.array([x_end, +hy, float(base_z)]),
        np.array([x_end, +hy, z_top]), np.array([x_end, -hy, z_top]),
        1, 1,
    )
    # Bottom base at z = base_z, normal -Z: (+Y)x(+X) = -Z
    _append_subdiv_quad(
        verts, faces,
        np.array([float(start_x), -hy, float(base_z)]), np.array([float(start_x), +hy, float(base_z)]),
        np.array([x_end, +hy, float(base_z)]), np.array([x_end, -hy, float(base_z)]),
        1, 1,
    )

    v_arr = np.asarray(verts, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int32)
    return (
        torch.from_numpy(v_arr).to(device=device, dtype=dtype),
        torch.from_numpy(f_arr).to(device=device, dtype=torch.int32),
    )


def make_corrugated_pipe_mesh(
    length: float = 2.0,
    radius_m: float = 0.12,
    corrugation_amp_m: float = 0.015,
    corrugation_freq: float = 10.0,
    n_axial: int = 64,
    n_radial: int = 32,
    *,
    start_x: float = 0.0,
    center_yz: tuple[float, float] = (0.0, 0.0),
    inward_normals: bool = True,
    device: str | torch.device = 'cpu',
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a corrugated cylindrical pipe mesh along ``+X`` (``2 * n_axial * n_radial`` triangles)."""
    na = max(2, int(n_axial))
    nr = max(6, int(n_radial))
    if length <= 0.0 or radius_m <= abs(corrugation_amp_m):
        raise ValueError('length > 0 and radius_m > |corrugation_amp_m| required')

    s = np.linspace(0.0, float(length), na + 1, dtype=np.float64)
    r = float(radius_m) + float(corrugation_amp_m) * np.sin(
        2.0 * math.pi * float(corrugation_freq) * s / float(length)
    )
    theta = np.linspace(0.0, 2.0 * math.pi, nr, endpoint=False, dtype=np.float64)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    xs = np.repeat(float(start_x) + s, nr)
    ys = float(center_yz[0]) + (r[:, None] * cos_t[None, :]).reshape(-1)
    zs = float(center_yz[1]) + (r[:, None] * sin_t[None, :]).reshape(-1)
    verts = np.stack((xs, ys, zs), axis=-1).astype(np.float32)

    i_idx = np.arange(na, dtype=np.int32)[:, None]
    j_idx = np.arange(nr, dtype=np.int32)[None, :]
    jn_idx = (j_idx + 1) % nr
    a = (i_idx * nr + j_idx).reshape(-1)
    b = ((i_idx + 1) * nr + j_idx).reshape(-1)
    c = ((i_idx + 1) * nr + jn_idx).reshape(-1)
    d = (i_idx * nr + jn_idx).reshape(-1)

    if inward_normals:
        f1 = np.stack((a, b, c), axis=-1)
        f2 = np.stack((a, c, d), axis=-1)
    else:
        f1 = np.stack((a, c, b), axis=-1)
        f2 = np.stack((a, d, c), axis=-1)
    faces = np.concatenate((f1, f2), axis=0).astype(np.int32)
    return (
        torch.from_numpy(verts).to(device=device, dtype=dtype),
        torch.from_numpy(faces).to(device=device, dtype=torch.int32),
    )


def make_rubble_field_mesh(
    size_x: float = 4.0,
    size_y: float = 4.0,
    nx: int = 48,
    ny: int = 48,
    height_scale: float = 0.12,
    seed: int = 42,
    *,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    device: str | torch.device = 'cpu',
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate a deterministic multi-scale rough rubble terrain mesh (``2 * nx * ny`` triangles)."""
    gx = max(2, int(nx))
    gy = max(2, int(ny))
    if size_x <= 0.0 or size_y <= 0.0:
        raise ValueError('size_x and size_y must be positive')

    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    xs = np.linspace(cx - 0.5 * size_x, cx + 0.5 * size_x, gx + 1, dtype=np.float64)
    ys = np.linspace(cy - 0.5 * size_y, cy + 0.5 * size_y, gy + 1, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys, indexing='ij')

    rng = np.random.default_rng(int(seed))
    # Smooth multi-frequency harmonic undulations + discrete Gaussian rock mounds
    zz = (
        0.45 * np.sin(2.1 * xx) * np.cos(1.9 * yy)
        + 0.25 * np.sin(4.7 * xx + 0.8 * yy)
        + 0.15 * np.cos(7.3 * yy - 3.1 * xx)
    )
    n_rocks = 24
    rx = rng.uniform(cx - 0.45 * size_x, cx + 0.45 * size_x, size=n_rocks)
    ry = rng.uniform(cy - 0.45 * size_y, cy + 0.45 * size_y, size=n_rocks)
    rs = rng.uniform(0.08, 0.28, size=n_rocks)
    rh = rng.uniform(0.3, 1.0, size=n_rocks)
    for k in range(n_rocks):
        d2 = (xx - rx[k]) ** 2 + (yy - ry[k]) ** 2
        zz = zz + rh[k] * np.exp(-d2 / (2.0 * rs[k] * rs[k]))
    # Normalize height range to [0, height_scale] around cz
    z_min, z_max = float(zz.min()), float(zz.max())
    if z_max > z_min + 1e-12:
        zz = cz + float(height_scale) * (zz - z_min) / (z_max - z_min)
    else:
        zz = np.full_like(xx, cz)

    verts = np.stack((xx, yy, zz), axis=-1).reshape(-1, 3).astype(np.float32)

    i_idx = np.arange(gx, dtype=np.int32)[:, None]
    j_idx = np.arange(gy, dtype=np.int32)[None, :]
    stride = gy + 1
    v00 = (i_idx * stride + j_idx).reshape(-1)
    v10 = ((i_idx + 1) * stride + j_idx).reshape(-1)
    v11 = ((i_idx + 1) * stride + (j_idx + 1)).reshape(-1)
    v01 = (i_idx * stride + (j_idx + 1)).reshape(-1)
    f1 = np.stack((v00, v10, v11), axis=-1)
    f2 = np.stack((v00, v11, v01), axis=-1)
    faces = np.concatenate((f1, f2), axis=0).astype(np.int32)
    return (
        torch.from_numpy(verts).to(device=device, dtype=dtype),
        torch.from_numpy(faces).to(device=device, dtype=torch.int32),
    )


# ---------------------------------------------------------------------------
# Vectorized Binned-SAH BVH Builder & Compact GPU Structure
# ---------------------------------------------------------------------------
def _surface_area(bmin: np.ndarray, bmax: np.ndarray) -> float:
    e = np.maximum(bmax - bmin, 0.0)
    return float(2.0 * (e[0] * e[1] + e[1] * e[2] + e[2] * e[0]))


_LBVH_MIN_TRIS = 2048
_LBVH_MODULE: object | None = None

_LBVH_CUDA_SOURCE = r"""
__device__ __forceinline__ int lbvh_delta(
    const unsigned int* __restrict__ codes, int n, int i, int j
) {
    if (j < 0 || j >= n) return -1;
    unsigned int ci = codes[i];
    unsigned int cj = codes[j];
    if (ci != cj) {
        return __clz(ci ^ cj);
    }
    return 32 + __clz((unsigned int)i ^ (unsigned int)j);
}

extern "C" __global__ void lbvh_build_topology_kernel(
    const unsigned int* __restrict__ codes,
    int n_tris,
    int* __restrict__ left_arr,
    int* __restrict__ right_arr,
    int* __restrict__ parent_arr
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_tris - 1) return;
    if (i == 0) {
        parent_arr[0] = -1;
    }

    int d = (lbvh_delta(codes, n_tris, i, i + 1) - lbvh_delta(codes, n_tris, i, i - 1)) >= 0 ? 1 : -1;
    int delta_min = lbvh_delta(codes, n_tris, i, i - d);
    int l_max = 2;
    while (lbvh_delta(codes, n_tris, i, i + l_max * d) > delta_min) {
        l_max <<= 1;
    }
    int l = 0;
    for (int t = l_max >> 1; t >= 1; t >>= 1) {
        if (lbvh_delta(codes, n_tris, i, i + (l + t) * d) > delta_min) {
            l += t;
        }
    }
    int j = i + l * d;
    int delta_node = lbvh_delta(codes, n_tris, i, j);

    // Exact binary search for largest s in [0, l - 1] with delta(i, i + s*d) > delta_node
    int lo = 0;
    int hi = l;
    while (hi - lo > 1) {
        int m = (lo + hi) >> 1;
        if (lbvh_delta(codes, n_tris, i, i + m * d) > delta_node) {
            lo = m;
        } else {
            hi = m;
        }
    }
    int gamma = i + lo * d + (d < 0 ? -1 : 0);
    int first = (i < j) ? i : j;
    int last = (i < j) ? j : i;

    int lc = (first == gamma) ? (n_tris - 1 + gamma) : gamma;
    int rc = (last == gamma + 1) ? (n_tris - 1 + gamma + 1) : (gamma + 1);

    left_arr[i] = lc;
    right_arr[i] = rc;
    parent_arr[lc] = i;
    parent_arr[rc] = i;
}

extern "C" __global__ void lbvh_refit_aabb_kernel(
    const float* __restrict__ verts,
    const int* __restrict__ faces,
    const int* __restrict__ mat_ids,
    const int* __restrict__ tri_order,
    const int* __restrict__ left_arr,
    const int* __restrict__ right_arr,
    const int* __restrict__ parent_arr,
    int n_tris,
    float aabb_pad,
    int* __restrict__ visit_cnt,
    int* __restrict__ node_height,
    int* __restrict__ nodes,
    int* __restrict__ tris
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n_tris) return;

    int orig_id = tri_order[k];
    int i0 = faces[orig_id * 3 + 0];
    int i1 = faces[orig_id * 3 + 1];
    int i2 = faces[orig_id * 3 + 2];

    float v0x = verts[i0 * 3 + 0], v0y = verts[i0 * 3 + 1], v0z = verts[i0 * 3 + 2];
    float v1x = verts[i1 * 3 + 0], v1y = verts[i1 * 3 + 1], v1z = verts[i1 * 3 + 2];
    float v2x = verts[i2 * 3 + 0], v2y = verts[i2 * 3 + 1], v2z = verts[i2 * 3 + 2];

    float bmin_x = fminf(fminf(v0x, v1x), v2x) - aabb_pad;
    float bmin_y = fminf(fminf(v0y, v1y), v2y) - aabb_pad;
    float bmin_z = fminf(fminf(v0z, v1z), v2z) - aabb_pad;
    float bmax_x = fmaxf(fmaxf(v0x, v1x), v2x) + aabb_pad;
    float bmax_y = fmaxf(fmaxf(v0y, v1y), v2y) + aabb_pad;
    float bmax_z = fmaxf(fmaxf(v0z, v1z), v2z) + aabb_pad;

    // Pack reordered triangle [F, 12] int32 directly on GPU
    int tb = k * 12;
    tris[tb + 0] = __float_as_int(v0x);
    tris[tb + 1] = __float_as_int(v0y);
    tris[tb + 2] = __float_as_int(v0z);
    tris[tb + 3] = orig_id;
    tris[tb + 4] = __float_as_int(v1x - v0x);
    tris[tb + 5] = __float_as_int(v1y - v0y);
    tris[tb + 6] = __float_as_int(v1z - v0z);
    tris[tb + 7] = mat_ids[orig_id];
    tris[tb + 8] = __float_as_int(v2x - v0x);
    tris[tb + 9] = __float_as_int(v2y - v0y);
    tris[tb + 10] = __float_as_int(v2z - v0z);
    tris[tb + 11] = 0;

    int leaf = (n_tris - 1) + k;
    int nb = leaf * 8;
    nodes[nb + 0] = __float_as_int(bmin_x);
    nodes[nb + 1] = __float_as_int(bmin_y);
    nodes[nb + 2] = __float_as_int(bmin_z);
    nodes[nb + 3] = k;   // tri_start in reordered tris[]
    nodes[nb + 4] = __float_as_int(bmax_x);
    nodes[nb + 5] = __float_as_int(bmax_y);
    nodes[nb + 6] = __float_as_int(bmax_z);
    nodes[nb + 7] = -1;  // neg_cnt = -1 (leaf of 1 tri)
    node_height[leaf] = 0;

    volatile int* v_nodes = nodes;
    volatile int* v_height = node_height;

    int curr = parent_arr[leaf];
    while (curr >= 0) {
        __threadfence();
        int visited = atomicAdd(&visit_cnt[curr], 1);
        if (visited == 0) {
            break;
        }
        __threadfence();

        int lc = left_arr[curr];
        int rc = right_arr[curr];
        int lb = lc * 8;
        int rb = rc * 8;

        float lmin_x = __int_as_float(v_nodes[lb + 0]);
        float lmin_y = __int_as_float(v_nodes[lb + 1]);
        float lmin_z = __int_as_float(v_nodes[lb + 2]);
        float lmax_x = __int_as_float(v_nodes[lb + 4]);
        float lmax_y = __int_as_float(v_nodes[lb + 5]);
        float lmax_z = __int_as_float(v_nodes[lb + 6]);

        float rmin_x = __int_as_float(v_nodes[rb + 0]);
        float rmin_y = __int_as_float(v_nodes[rb + 1]);
        float rmin_z = __int_as_float(v_nodes[rb + 2]);
        float rmax_x = __int_as_float(v_nodes[rb + 4]);
        float rmax_y = __int_as_float(v_nodes[rb + 5]);
        float rmax_z = __int_as_float(v_nodes[rb + 6]);

        int cb = curr * 8;
        v_nodes[cb + 0] = __float_as_int(fminf(lmin_x, rmin_x));
        v_nodes[cb + 1] = __float_as_int(fminf(lmin_y, rmin_y));
        v_nodes[cb + 2] = __float_as_int(fminf(lmin_z, rmin_z));
        v_nodes[cb + 3] = lc;
        v_nodes[cb + 4] = __float_as_int(fmaxf(lmax_x, rmax_x));
        v_nodes[cb + 5] = __float_as_int(fmaxf(lmax_y, rmax_y));
        v_nodes[cb + 6] = __float_as_int(fmaxf(lmax_z, rmax_z));
        v_nodes[cb + 7] = rc;

        int hl = v_height[lc];
        int hr = v_height[rc];
        v_height[curr] = 1 + ((hl > hr) ? hl : hr);

        curr = parent_arr[curr];
    }
}
"""


def _expand_bits_10_i32(v: torch.Tensor) -> torch.Tensor:
    v = (v | (v << 16)) & 0x030000FF
    v = (v | (v << 8)) & 0x0300F00F
    v = (v | (v << 4)) & 0x030C30C3
    v = (v | (v << 2)) & 0x09249249
    return v


def _build_gpu_lbvh(
    v_gpu: torch.Tensor,
    f_gpu: torch.Tensor,
    mat_gpu: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Build Karras-2012 Morton LBVH directly on CUDA via NVRTC."""
    from serpworm.physics.rom_nvrtc import NvrtcModule

    dev = v_gpu.device
    n_tris = int(f_gpu.shape[0])
    v0 = v_gpu[f_gpu[:, 0]]
    v1 = v_gpu[f_gpu[:, 1]]
    v2 = v_gpu[f_gpu[:, 2]]
    if n_tris == 1:
        bmin = torch.minimum(torch.minimum(v0, v1), v2) - _AABB_PAD
        bmax = torch.maximum(torch.maximum(v0, v1), v2) + _AABB_PAD
        nodes = torch.empty((1, 8), device=dev, dtype=torch.int32)
        nodes[:, 0:3] = bmin.view(torch.int32)
        nodes[:, 3] = 0
        nodes[:, 4:7] = bmax.view(torch.int32)
        nodes[:, 7] = -1
        tris = torch.zeros((1, 12), device=dev, dtype=torch.int32)
        tris[:, 0:3] = v0.view(torch.int32)
        tris[:, 3] = 0
        tris[:, 4:7] = (v1 - v0).contiguous().view(torch.int32)
        tris[:, 7] = mat_gpu[0:1]
        tris[:, 8:11] = (v2 - v0).contiguous().view(torch.int32)
        return nodes, tris, 0

    tri_cent = (v0 + v1 + v2) * (1.0 / 3.0)
    cmin = tri_cent.min(dim=0).values
    cext = (tri_cent.max(dim=0).values - cmin).clamp_min(1e-9)
    q = ((tri_cent - cmin) / cext * 1023.0).clamp(0.0, 1023.0).to(torch.int32)
    morton = (_expand_bits_10_i32(q[:, 0]) << 2) | (_expand_bits_10_i32(q[:, 1]) << 1) | _expand_bits_10_i32(q[:, 2])
    sorted_codes, tri_order = torch.sort(morton)
    tri_order_i32 = tri_order.to(torch.int32).contiguous()

    n_nodes = 2 * n_tris - 1
    left_arr = torch.empty((n_tris - 1,), device=dev, dtype=torch.int32)
    right_arr = torch.empty((n_tris - 1,), device=dev, dtype=torch.int32)
    parent_arr = torch.empty((n_nodes,), device=dev, dtype=torch.int32)
    visit_cnt = torch.zeros((n_tris - 1,), device=dev, dtype=torch.int32)
    node_height = torch.empty((n_nodes,), device=dev, dtype=torch.int32)
    nodes = torch.empty((n_nodes, 8), device=dev, dtype=torch.int32)
    tris = torch.empty((n_tris, 12), device=dev, dtype=torch.int32)

    import ctypes

    mod = NvrtcModule.get_cached(_LBVH_CUDA_SOURCE, 'flexgraph_lbvh', extra_opts=('--use_fast_math',))
    blk = 256
    mod.launch(
        'lbvh_build_topology_kernel',
        ((n_tris - 1 + blk - 1) // blk, 1, 1),
        (blk, 1, 1),
        [
            ctypes.c_uint64(sorted_codes.data_ptr()),
            ctypes.c_int(n_tris),
            ctypes.c_uint64(left_arr.data_ptr()),
            ctypes.c_uint64(right_arr.data_ptr()),
            ctypes.c_uint64(parent_arr.data_ptr()),
        ],
    )
    mod.launch(
        'lbvh_refit_aabb_kernel',
        ((n_tris + blk - 1) // blk, 1, 1),
        (blk, 1, 1),
        [
            ctypes.c_uint64(v_gpu.data_ptr()),
            ctypes.c_uint64(f_gpu.data_ptr()),
            ctypes.c_uint64(mat_gpu.data_ptr()),
            ctypes.c_uint64(tri_order_i32.data_ptr()),
            ctypes.c_uint64(left_arr.data_ptr()),
            ctypes.c_uint64(right_arr.data_ptr()),
            ctypes.c_uint64(parent_arr.data_ptr()),
            ctypes.c_int(n_tris),
            ctypes.c_float(_AABB_PAD),
            ctypes.c_uint64(visit_cnt.data_ptr()),
            ctypes.c_uint64(node_height.data_ptr()),
            ctypes.c_uint64(nodes.data_ptr()),
            ctypes.c_uint64(tris.data_ptr()),
        ],
    )
    max_depth = int(node_height[0].item())
    return nodes, tris, max_depth


def _build_binned_sah_bvh(
    tri_min: np.ndarray,
    tri_max: np.ndarray,
    tri_cent: np.ndarray,
    max_leaf_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Build a binned-SAH binary BVH in DFS pre-order.

    Returns ``(node_bmin [N, 3], node_bmax [N, 3], node_meta [N, 2], tri_order [F], max_depth)``.
    """
    n_tris = int(tri_min.shape[0])
    tri_order = np.arange(n_tris, dtype=np.int32)
    max_nodes = max(2 * n_tris - 1, 1)

    node_bmin = np.empty((max_nodes, 3), dtype=np.float32)
    node_bmax = np.empty((max_nodes, 3), dtype=np.float32)
    node_meta = np.empty((max_nodes, 2), dtype=np.int32)

    node_count = 1
    max_depth = 0
    # Work stack entries: (node_idx, start, end, depth)
    stack: list[tuple[int, int, int, int]] = [(0, 0, n_tris, 0)]

    n_bins = _SAH_BINS
    inf32 = np.float32(1e30)
    ninf32 = np.float32(-1e30)

    while stack:
        nid, start, end, depth = stack.pop()
        if depth > max_depth:
            max_depth = depth
        count = end - start
        ids = tri_order[start:end]

        bmin = tri_min[ids].min(axis=0)
        bmax = tri_max[ids].max(axis=0)
        node_bmin[nid] = bmin - _AABB_PAD
        node_bmax[nid] = bmax + _AABB_PAD

        if count <= max_leaf_size:
            node_meta[nid, 0] = start
            node_meta[nid, 1] = -count
            continue

        cents = tri_cent[ids]
        cmin = cents.min(axis=0)
        cmax = cents.max(axis=0)
        cext = cmax - cmin

        best_axis = -1
        best_split_pos = 0.0
        best_cost = float('inf')

        # Skip 3-axis 16-bin SAH overhead for tiny nodes (count <= 16); use O(count) widest-axis median split
        if count > 16 and depth < _MAX_SAFE_DEPTH and float(cext.max()) > 1e-9:
            parent_sa = max(_surface_area(bmin, bmax), 1e-18)
            t_mins = tri_min[ids]
            t_maxs = tri_max[ids]

            for axis in range(3):
                ext = float(cext[axis])
                if ext <= 1e-9:
                    continue
                scale = n_bins / ext
                b_idx = np.clip(((cents[:, axis] - cmin[axis]) * scale).astype(np.int32), 0, n_bins - 1)
                counts = np.bincount(b_idx, minlength=n_bins)

                bin_min = np.full((n_bins, 3), inf32, dtype=np.float32)
                bin_max = np.full((n_bins, 3), ninf32, dtype=np.float32)
                np.minimum.at(bin_min, b_idx, t_mins)
                np.maximum.at(bin_max, b_idx, t_maxs)

                # Prefix scan (left of split k in 0..n_bins-2)
                left_min = np.minimum.accumulate(bin_min[:-1], axis=0)
                left_max = np.maximum.accumulate(bin_max[:-1], axis=0)
                left_cnt = np.cumsum(counts[:-1])

                # Suffix scan (right of split k)
                right_min = np.minimum.accumulate(bin_min[:0:-1], axis=0)[::-1]
                right_max = np.maximum.accumulate(bin_max[:0:-1], axis=0)[::-1]
                right_cnt = np.cumsum(counts[:0:-1])[::-1]

                valid = (left_cnt > 0) & (right_cnt > 0)
                if not np.any(valid):
                    continue

                le = np.maximum(left_max - left_min, 0.0)
                re = np.maximum(right_max - right_min, 0.0)
                left_sa = 2.0 * (le[:, 0] * le[:, 1] + le[:, 1] * le[:, 2] + le[:, 2] * le[:, 0])
                right_sa = 2.0 * (re[:, 0] * re[:, 1] + re[:, 1] * re[:, 2] + re[:, 2] * re[:, 0])
                costs = np.where(valid, (left_cnt * left_sa + right_cnt * right_sa) / parent_sa, np.inf)

                k_best = int(np.argmin(costs))
                c_best = float(costs[k_best])
                if c_best < best_cost:
                    best_cost = c_best
                    best_axis = axis
                    best_split_pos = float(cmin[axis]) + (k_best + 1) * (ext / n_bins)

        if best_axis >= 0:
            left_mask = cents[:, best_axis] < best_split_pos
            n_left = int(left_mask.sum())
            if 0 < n_left < count:
                tri_order[start:end] = np.concatenate((ids[left_mask], ids[~left_mask]))
                mid = start + n_left
            else:
                best_axis = -1

        if best_axis < 0:
            # Median split along widest centroid axis (or midpoint index if all centroids coincide)
            axis = int(np.argmax(cext))
            if float(cext[axis]) > 1e-12:
                order_local = np.argpartition(cents[:, axis], count // 2)
                tri_order[start:end] = ids[order_local]
            mid = start + (count // 2)

        left_id = node_count
        right_id = node_count + 1
        node_count += 2
        node_meta[nid, 0] = left_id
        node_meta[nid, 1] = right_id

        # Push right first so left is processed next (DFS pre-order locality)
        stack.append((right_id, mid, end, depth + 1))
        stack.append((left_id, start, mid, depth + 1))

    return node_bmin[:node_count], node_bmax[:node_count], node_meta[:node_count], tri_order, max_depth


class GpuTriangleBVH:
    """Compact SAH Bounding Volume Hierarchy over arbitrary triangle meshes in CUDA VRAM.

    Packing layout:
      - ``nodes_gpu``: ``[N_nodes, 8] int32`` (32 bytes / node = 2 x ``int4`` loads):
        ``[bmin.x, bmin.y, bmin.z, left_or_start, bmax.x, bmax.y, bmax.z, right_or_neg_count]``
      - ``tris_gpu``: ``[F, 12] int32`` (48 bytes / triangle = 3 x ``int4`` loads):
        ``[v0.x, v0.y, v0.z, orig_tri_id, e1.x, e1.y, e1.z, mat_id, e2.x, e2.y, e2.z, 0]``
    """

    def __init__(
        self,
        vertices: torch.Tensor | np.ndarray,
        faces: torch.Tensor | np.ndarray,
        *,
        mat_ids: torch.Tensor | np.ndarray | int = 0,
        max_leaf_size: int = 4,
        device: str | torch.device = 'cuda',
        build_mode: str = 'auto',
    ) -> None:
        if build_mode not in ('auto', 'sah', 'lbvh'):
            raise ValueError(f"build_mode must be 'auto', 'sah', or 'lbvh', got {build_mode!r}")

        dev = torch.device(device)
        n_tris = int(faces.shape[0]) if hasattr(faces, 'shape') and len(faces.shape) >= 1 else 0
        leaf_sz = max(1, int(max_leaf_size))
        use_lbvh = (
            dev.type == 'cuda'
            and torch.cuda.is_available()
            and (build_mode == 'lbvh' or (build_mode == 'auto' and n_tris >= _LBVH_MIN_TRIS))
        )

        if use_lbvh:
            v_gpu = (
                vertices.detach().to(device=dev, dtype=torch.float32).contiguous()
                if isinstance(vertices, torch.Tensor)
                else torch.as_tensor(vertices, dtype=torch.float32, device=dev).contiguous()
            )
            f_gpu = (
                faces.detach().to(device=dev, dtype=torch.int32).contiguous()
                if isinstance(faces, torch.Tensor)
                else torch.as_tensor(faces, dtype=torch.int32, device=dev).contiguous()
            )
            if v_gpu.ndim != 2 or v_gpu.shape[1] != 3 or v_gpu.shape[0] < 3:
                raise ValueError(f'vertices must have shape (V >= 3, 3), got {tuple(v_gpu.shape)}')
            if f_gpu.ndim != 2 or f_gpu.shape[1] != 3 or f_gpu.shape[0] < 1:
                raise ValueError(f'faces must have shape (F >= 1, 3), got {tuple(f_gpu.shape)}')
            if not bool(torch.isfinite(v_gpu).all().item()):
                raise ValueError('vertices must be finite (no NaN/Inf)')
            f_min = int(f_gpu.min().item())
            f_max = int(f_gpu.max().item())
            if f_min < 0 or f_max >= int(v_gpu.shape[0]):
                raise ValueError(
                    f'face indices out of range [0, {int(v_gpu.shape[0]) - 1}]: '
                    f'min={f_min}, max={f_max}'
                )
            n_tris = int(f_gpu.shape[0])
            if isinstance(mat_ids, int):
                mat_gpu = torch.full((n_tris,), int(mat_ids), dtype=torch.int32, device=dev)
            else:
                mat_gpu = (
                    mat_ids.detach().to(device=dev, dtype=torch.int32).reshape(-1).contiguous()
                    if isinstance(mat_ids, torch.Tensor)
                    else torch.as_tensor(mat_ids, dtype=torch.int32, device=dev).reshape(-1).contiguous()
                )
                if tuple(mat_gpu.shape) != (n_tris,):
                    raise ValueError(f'mat_ids shape {tuple(mat_gpu.shape)} does not match num_triangles ({n_tris},)')

            nodes_gpu, tris_gpu, max_depth = _build_gpu_lbvh(v_gpu, f_gpu, mat_gpu)
            if max_depth < 62:
                root_vals = nodes_gpu[0].cpu().view(torch.float32)
                self.uid: int = next(_NEXT_BVH_UID)
                self.device: torch.device = dev
                self.num_vertices: int = int(v_gpu.shape[0])
                self.num_triangles: int = n_tris
                self.num_nodes: int = int(nodes_gpu.shape[0])
                self.max_depth: int = int(max_depth)
                self.max_leaf_size: int = 1
                self.bounds_min: tuple[float, float, float] = (
                    float(root_vals[0].item()) + _AABB_PAD,
                    float(root_vals[1].item()) + _AABB_PAD,
                    float(root_vals[2].item()) + _AABB_PAD,
                )
                self.bounds_max: tuple[float, float, float] = (
                    float(root_vals[4].item()) - _AABB_PAD,
                    float(root_vals[5].item()) - _AABB_PAD,
                    float(root_vals[6].item()) - _AABB_PAD,
                )
                self.nodes_gpu: torch.Tensor = nodes_gpu
                self.tris_gpu: torch.Tensor = tris_gpu
                return
            # Fall back to bounded-depth CPU binned SAH if degenerate Morton tree hit depth >= 62

        v_np = (
            vertices.detach().cpu().numpy()
            if isinstance(vertices, torch.Tensor)
            else np.asarray(vertices)
        ).astype(np.float32, copy=False)
        f_np = (
            faces.detach().cpu().numpy()
            if isinstance(faces, torch.Tensor)
            else np.asarray(faces)
        ).astype(np.int32, copy=False)

        if v_np.ndim != 2 or v_np.shape[1] != 3 or v_np.shape[0] < 3:
            raise ValueError(f'vertices must have shape (V >= 3, 3), got {v_np.shape}')
        if f_np.ndim != 2 or f_np.shape[1] != 3 or f_np.shape[0] < 1:
            raise ValueError(f'faces must have shape (F >= 1, 3), got {f_np.shape}')
        if not np.all(np.isfinite(v_np)):
            raise ValueError('vertices must be finite (no NaN/Inf)')
        if int(f_np.min()) < 0 or int(f_np.max()) >= v_np.shape[0]:
            raise ValueError(
                f'face indices out of range [0, {v_np.shape[0] - 1}]: '
                f'min={int(f_np.min())}, max={int(f_np.max())}'
            )

        n_tris = int(f_np.shape[0])
        if isinstance(mat_ids, int):
            mat_np = np.full((n_tris,), int(mat_ids), dtype=np.int32)
        else:
            mat_np = (
                mat_ids.detach().cpu().numpy()
                if isinstance(mat_ids, torch.Tensor)
                else np.asarray(mat_ids)
            ).astype(np.int32, copy=False).reshape(-1)
            if mat_np.shape != (n_tris,):
                raise ValueError(f'mat_ids shape {mat_np.shape} does not match num_triangles ({n_tris},)')

        v0 = v_np[f_np[:, 0]]
        v1 = v_np[f_np[:, 1]]
        v2 = v_np[f_np[:, 2]]
        tri_min = np.minimum(np.minimum(v0, v1), v2)
        tri_max = np.maximum(np.maximum(v0, v1), v2)
        tri_cent = (v0 + v1 + v2) * np.float32(1.0 / 3.0)

        node_bmin, node_bmax, node_meta, tri_order, max_depth = _build_binned_sah_bvh(
            tri_min, tri_max, tri_cent, leaf_sz
        )
        if max_depth >= 63:
            raise RuntimeError(f'BVH depth {max_depth} exceeded GPU fixed stack capacity (64)')

        # Pack nodes into [N_nodes, 8] int32 (float bits reinterpreted as int32)
        n_nodes = int(node_bmin.shape[0])
        nodes_packed = np.empty((n_nodes, 8), dtype=np.int32)
        nodes_packed[:, 0:3] = np.ascontiguousarray(node_bmin, dtype=np.float32).view(np.int32)
        nodes_packed[:, 3] = node_meta[:, 0]
        nodes_packed[:, 4:7] = np.ascontiguousarray(node_bmax, dtype=np.float32).view(np.int32)
        nodes_packed[:, 7] = node_meta[:, 1]

        # Pack reordered triangles into [F, 12] int32
        v0_o = np.ascontiguousarray(v0[tri_order], dtype=np.float32)
        e1_o = np.ascontiguousarray(v1[tri_order] - v0_o, dtype=np.float32)
        e2_o = np.ascontiguousarray(v2[tri_order] - v0_o, dtype=np.float32)
        tris_packed = np.zeros((n_tris, 12), dtype=np.int32)
        tris_packed[:, 0:3] = v0_o.view(np.int32)
        tris_packed[:, 3] = tri_order
        tris_packed[:, 4:7] = e1_o.view(np.int32)
        tris_packed[:, 7] = mat_np[tri_order]
        tris_packed[:, 8:11] = e2_o.view(np.int32)

        self.uid: int = next(_NEXT_BVH_UID)
        self.device: torch.device = torch.device(device)
        self.num_vertices: int = int(v_np.shape[0])
        self.num_triangles: int = n_tris
        self.num_nodes: int = n_nodes
        self.max_depth: int = int(max_depth)
        self.max_leaf_size: int = leaf_sz
        self.bounds_min: tuple[float, float, float] = (
            float(tri_min[:, 0].min()),
            float(tri_min[:, 1].min()),
            float(tri_min[:, 2].min()),
        )
        self.bounds_max: tuple[float, float, float] = (
            float(tri_max[:, 0].max()),
            float(tri_max[:, 1].max()),
            float(tri_max[:, 2].max()),
        )

        self.nodes_gpu: torch.Tensor = torch.from_numpy(nodes_packed).to(device=self.device).contiguous()
        self.tris_gpu: torch.Tensor = torch.from_numpy(tris_packed).to(device=self.device).contiguous()

    def to(self, device: str | torch.device) -> 'GpuTriangleBVH':
        """Move GPU BVH buffers to ``device`` (no-op if already on ``device``)."""
        dev = torch.device(device)
        if dev != self.device:
            self.nodes_gpu = self.nodes_gpu.to(device=dev).contiguous()
            self.tris_gpu = self.tris_gpu.to(device=dev).contiguous()
            self.device = dev
        return self

    def __repr__(self) -> str:
        return (
            f'GpuTriangleBVH(uid={self.uid}, tris={self.num_triangles}, '
            f'nodes={self.num_nodes}, depth={self.max_depth}, device={self.device})'
        )
