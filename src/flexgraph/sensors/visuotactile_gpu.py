"""Native Zero-``nvcc`` NVRTC GPU Optical Visuo-Tactile Sensor (GelSight Mini / DIGIT).

Simulates a high-resolution elastomer-gel optical tactile sensor mounted on a robot fingertip
at multi-kHz batched throughput on CUDA ``sm_120`` (zero host sync, ``CUDAGraph``-capturable):

1. Orthographic depth-ray indentation through the gel pad against arbitrary dynamic scene shapes
   (``SphereShape``, ``CapsuleShape``, ``BoxShape``, ``CylinderShape``, ``CompoundShape``) AND
   arbitrary high-detail ``TriangleMeshAsset`` / ``GpuTriangleBVH`` targets (embossed bolts,
   knurled ridges, gear teeth) via inverse-transform local BVH queries (zero per-frame rebuilds).
2. Separable GPU Gaussian elastomer membrane smoothing for continuous silicone meniscus relief.
3. Finite-difference elastomer surface normals + authentic 3-LED directional grazing RGB
   photometric shading (Red/Green/Blue LEDs at 0/120/240 deg) + anti-aliased optical tracking dots.
4. 2D tangential marker-grid shear displacement field combining normal-load Poisson lateral
   expansion and relative tangential slip shear + integrated 3D tactile force estimate.
"""
from __future__ import annotations

import ctypes
import hashlib
import itertools
import math
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Sequence

import numpy as np
import torch

from flexgraph.render.mesh_textures import TriangleMeshAsset, compute_vertex_normals
from flexgraph.sensors.bvh import BVH_DEVICE_CUH, GpuTriangleBVH
from serpworm.physics.rom_nvrtc import NvrtcModule, is_nvrtc_available

__all__ = [
    'GelSightCfg',
    'TactileTargetSpec',
    'GelSightResult',
    'GelSightGraph',
    'GpuGelSightSensor',
    'make_embossed_bolt_mesh',
    'make_tactile_ridge_mesh',
    'is_visuotactile_available',
]

_NEXT_TAC_UID = itertools.count(1)
_TAC_MOD_CACHE: dict[str, NvrtcModule] = {}
_TP_STRIDE = 16  # analytic primitive row: [type, obj_id, lpx, lpy, lpz, lqx, lqy, lqz, lqw, p0, p1, p2, p3, 0, 0, 0]
_TM_STRIDE = 16  # mesh target row: [obj_id, node_off, tri_off, lpx, lpy, lpz, lqx, lqy, lqz, lqw, sx, sy, sz, bcx, bcy, bcz_r]


def is_visuotactile_available() -> bool:
    return bool(is_nvrtc_available())


def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
    if t is None or t.numel() == 0:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(int(t.data_ptr()))


# ---------------------------------------------------------------------------
# Tactile Calibration Embossed Mesh Builders
# ---------------------------------------------------------------------------
def make_embossed_bolt_mesh(
    outer_radius: float = 0.0085,
    height: float = 0.006,
    *,
    socket_radius: float = 0.0038,
    socket_depth: float = 0.0024,
    name: str = 'embossed_m6_bolt',
) -> TriangleMeshAsset:
    """High-detail M6 hex-socket cap bolt head (knurled rim + chamfer + recessed hex Allen socket).

    Oriented with its embossed top cap facing ``-Z`` (or ``+Z`` symmetric: embossed top at ``z = +height/2``
    facing ``+Z`` so a downward-facing fingertip at ``z > height/2`` presses straight onto the bolt head!).
    """
    R = float(outer_radius)
    H = float(height)
    z_bot = -0.5 * H
    z_top = +0.5 * H
    r_soc = min(float(socket_radius), 0.62 * R)
    z_soc = z_top - min(float(socket_depth), 0.7 * H)

    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []

    def add_ring(pts_2d: np.ndarray, z: float) -> int:
        start = len(verts)
        for x, y in pts_2d:
            verts.append((float(x), float(y), float(z)))
        return start

    def connect_rings(r0: int, r1: int, n: int, flip: bool = False) -> None:
        for i in range(n):
            j = (i + 1) % n
            if not flip:
                faces.append((r0 + i, r0 + j, r1 + j))
                faces.append((r0 + i, r1 + j, r1 + i))
            else:
                faces.append((r0 + i, r1 + j, r0 + j))
                faces.append((r0 + i, r1 + i, r1 + j))

    # 36-segment knurled cylindrical outer wall with 18 micro-flutes + chamfered top rim
    N = 36
    angs = np.linspace(0.0, 2.0 * math.pi, N, endpoint=False)
    knurl = R * (1.0 + 0.032 * np.cos(18.0 * angs))
    outer_pts = np.stack([knurl * np.cos(angs), knurl * np.sin(angs)], axis=-1)
    chamf_pts = np.stack([(R * 0.87) * np.cos(angs), (R * 0.87) * np.sin(angs)], axis=-1)
    # Hexagonal Allen socket boundary resampled cleanly to N=36 vertices (6 vertices per hex side!)
    hex_angs = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)
    hex_corners = np.stack([r_soc * np.cos(hex_angs), r_soc * np.sin(hex_angs)], axis=-1)
    soc_pts = np.empty((N, 2), dtype=np.float64)
    for k in range(6):
        c0 = hex_corners[k]
        c1 = hex_corners[(k + 1) % 6]
        for s in range(6):
            t = s / 6.0
            soc_pts[k * 6 + s] = (1.0 - t) * c0 + t * c1
    soc_bevel = soc_pts * 1.12

    r_bot = add_ring(outer_pts, z_bot)
    r_wall = add_ring(outer_pts, z_top - 0.0012)
    r_top_o = add_ring(chamf_pts, z_top)
    r_top_i = add_ring(soc_bevel, z_top)
    r_soc_t = add_ring(soc_pts, z_top - 0.0004)
    r_soc_b = add_ring(soc_pts * 0.92, z_soc)

    # Bottom cap center & socket floor center
    c_bot = len(verts); verts.append((0.0, 0.0, z_bot))
    c_soc = len(verts); verts.append((0.0, 0.0, z_soc))

    connect_rings(r_bot, r_wall, N)
    connect_rings(r_wall, r_top_o, N)
    connect_rings(r_top_o, r_top_i, N)
    connect_rings(r_top_i, r_soc_t, N)
    connect_rings(r_soc_t, r_soc_b, N)

    for i in range(N):
        j = (i + 1) % N
        faces.append((c_bot, r_bot + j, r_bot + i))
        faces.append((c_soc, r_soc_b + i, r_soc_b + j))

    # Add 6 raised embossed calibration pips around the bolt collar (super crisp in GelSight!)
    for k in range(6):
        pa = hex_angs[k] + math.pi / 6.0
        px = 0.66 * R * math.cos(pa)
        py = 0.66 * R * math.sin(pa)
        pr = 0.00095
        ph = 0.00075
        p_angs = np.linspace(0.0, 2.0 * math.pi, 10, endpoint=False)
        p_base = add_ring(np.stack([px + pr * np.cos(p_angs), py + pr * np.sin(p_angs)], axis=-1), z_top - 0.0001)
        p_mid = add_ring(np.stack([px + 0.65 * pr * np.cos(p_angs), py + 0.65 * pr * np.sin(p_angs)], axis=-1), z_top + ph)
        c_p = len(verts); verts.append((px, py, z_top + ph * 1.15))
        connect_rings(p_base, p_mid, 10)
        for i in range(10):
            faces.append((c_p, p_mid + i, p_mid + ((i + 1) % 10)))

    v_arr = np.asarray(verts, dtype=np.float32)
    f_arr = np.asarray(faces, dtype=np.int32)
    return TriangleMeshAsset(name=name, vertices=v_arr, faces=f_arr, normals=compute_vertex_normals(v_arr, f_arr))


def make_tactile_ridge_mesh(
    half_width: float = 0.011,
    thickness: float = 0.004,
    *,
    num_ridges: int = 5,
    ridge_height: float = 0.0014,
    grid_res: int = 44,
    name: str = 'tactile_ridge_plate',
) -> TriangleMeshAsset:
    """Precision embossed ridge & Braille-dot tactile calibration plate (top surface facing ``+Z``)."""
    hw = float(half_width)
    th = float(thickness)
    n = max(int(grid_res), 16)
    xs = np.linspace(-hw, hw, n, dtype=np.float64)
    ys = np.linspace(-hw, hw, n, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys, indexing='xy')

    # Parallel rounded sinusoidal ridges on left half + 3x2 embossed dome pips on right half
    z_top = np.full_like(xx, 0.5 * th)
    left_mask = xx < -0.0008
    ridge_wave = np.maximum(np.cos(float(num_ridges) * math.pi * yy / hw), 0.0) ** 1.4
    edge_taper = np.clip((hw - np.abs(xx)) / 0.002, 0.0, 1.0) * np.clip((-0.0008 - xx) / 0.0015, 0.0, 1.0)
    z_top += np.where(left_mask, float(ridge_height) * ridge_wave * edge_taper, 0.0)

    # Raised hemispherical tactile dots on right half
    for dx in (0.0032, 0.0074):
        for dy in (-0.0062, 0.0, 0.0062):
            r2 = (xx - dx) ** 2 + (yy - dy) ** 2
            rad = 0.0018
            dome = np.sqrt(np.maximum(rad * rad - r2, 0.0)) / rad
            z_top += (float(ridge_height) * 1.15) * dome

    verts = np.stack([xx, yy, z_top], axis=-1).reshape(-1, 3).astype(np.float32)
    faces: list[tuple[int, int, int]] = []
    for j in range(n - 1):
        for i in range(n - 1):
            i00 = j * n + i
            faces.append((i00, i00 + 1, i00 + n + 1))
            faces.append((i00, i00 + n + 1, i00 + n))
    f_arr = np.asarray(faces, dtype=np.int32)
    return TriangleMeshAsset(name=name, vertices=verts, faces=f_arr, normals=compute_vertex_normals(verts, f_arr))


# ---------------------------------------------------------------------------
# Config, Target Spec & Results
# ---------------------------------------------------------------------------
@dataclass
class GelSightCfg:
    """Configuration for ``GpuGelSightSensor`` (GelSight Mini / DIGIT optical elastomer pad)."""

    width: int = 64
    height: int = 64
    pad_width_m: float = 0.024         # 24 mm pad width (local +X)
    pad_height_m: float = 0.024        # 24 mm pad height (local +Y)
    gel_thickness_m: float = 0.0040    # 4.0 mm silicone gel layer thickness
    probe_back_m: float = 0.025        # ray start behind gel backing (handles deep indent cleanly)
    elastomer_sigma_px: float = 1.4    # Gaussian elastomer membrane smoothing radius (px)
    marker_rows: int = 7
    marker_cols: int = 7
    shear_compliance: float = 0.006    # tangential shear sensitivity (s)
    poisson_ratio: float = 0.42        # lateral elastomer bulging under normal indentation
    normal_gain: float = 2.6           # photometric slope gain
    base_albedo: tuple[float, float, float] = (0.40, 0.41, 0.43)
    draw_markers: bool = True
    marker_radius_px: float = 1.4
    stiffness_n_per_m3: float = 1.8e7  # calibrated force integration scale (N/m^3)


@dataclass
class TactileTargetSpec:
    """One tactile indenter target attached to row ``object_id`` of ``obj_x [B, M, 7]``.

    Supports analytic shapes (``'sphere'``, ``'capsule'``, ``'box'``, ``'cylinder'``),
    ``CompoundShape`` (expanded automatically), or arbitrary high-detail ``TriangleMeshAsset``!
    """

    object_id: int
    shape: Any  # CollisionShape | CompoundShape | TriangleMeshAsset | str
    local_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    local_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    name: str = ''

    @staticmethod
    def from_mesh(
        object_id: int,
        mesh: TriangleMeshAsset,
        *,
        local_pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
        local_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        scale: tuple[float, float, float] | float = (1.0, 1.0, 1.0),
        name: str = '',
    ) -> 'TactileTargetSpec':
        sc = (float(scale),) * 3 if isinstance(scale, (int, float)) else tuple(float(c) for c in scale)
        return TactileTargetSpec(object_id=int(object_id), shape=mesh, local_pos=local_pos, local_quat=local_quat, scale=sc, name=name or mesh.name)


class GelSightResult(NamedTuple):
    rgb: torch.Tensor               # [B, H, W, 3] float32 in [0, 1] (3-LED photometric RGB)
    depth: torch.Tensor             # [B, H, W] float32 smoothed indentation depth (m, >= 0)
    normals: torch.Tensor           # [B, H, W, 3] float32 local elastomer surface normals
    shear_field: torch.Tensor       # [B, H, W, 2] float32 dense 2D tangential shear displacement (m)
    marker_pos: torch.Tensor        # [B, Mr, Mc, 2] float32 displaced marker (u, v) in meters
    marker_disp: torch.Tensor       # [B, Mr, Mc, 2] float32 2D tangential marker shear (du, dv) in meters
    contact_force_est: torch.Tensor # [B, 3] float32 integrated tactile force (Fx, Fy, Fz) in N


@dataclass
class GelSightGraph:
    """Captured ``torch.cuda.CUDAGraph`` of tactile sensing; mutate inputs in place and ``replay()``."""

    graph: torch.cuda.CUDAGraph
    result: GelSightResult
    sensor_pose: torch.Tensor
    obj_x: torch.Tensor
    sensor_vel: torch.Tensor | None = None
    obj_v: torch.Tensor | None = None

    def replay(self) -> GelSightResult:
        self.graph.replay()
        return self.result


# ---------------------------------------------------------------------------
# Native NVRTC sm_120 Visuo-Tactile CUDA Kernels (ZERO capturing lambdas)
# ---------------------------------------------------------------------------
_TAC_DEVICE_CUH = r"""
struct TacParams {
    int B, H, W, Np;
    int Nm, Mr, Mc, smooth_rad;
    int draw_markers, has_svel, has_ovel, pad1;
    float pad_w, pad_h, gel_thick, probe_back;
    float sigma_px, shear_comp, poisson, normal_gain;
    float alb_r, alb_g, alb_b, marker_rad_px;
    float stiff_scale, pad2, pad3, pad4;
};

struct TV3 { float x, y, z; };
__device__ __forceinline__ TV3 tv(float x, float y, float z) { TV3 r; r.x = x; r.y = y; r.z = z; return r; }
__device__ __forceinline__ TV3 operator+(TV3 a, TV3 b) { return tv(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ TV3 operator-(TV3 a, TV3 b) { return tv(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ TV3 operator*(TV3 a, float s) { return tv(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ TV3 operator*(TV3 a, TV3 b) { return tv(a.x * b.x, a.y * b.y, a.z * b.z); }
__device__ __forceinline__ float tdot(TV3 a, TV3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ TV3 tcross(TV3 a, TV3 b) {
    return tv(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ float tlen(TV3 a) { return sqrtf(tdot(a, a)); }
__device__ __forceinline__ TV3 tnorm(TV3 a) {
    float l = tlen(a);
    return (l > 1e-20f) ? (a * (1.0f / l)) : tv(0.0f, 0.0f, 1.0f);
}
__device__ __forceinline__ float tsat(float x) { return fminf(fmaxf(x, 0.0f), 1.0f); }

__device__ __forceinline__ TV3 tq_rot(const float* q, TV3 v) {
    TV3 u = tv(q[0], q[1], q[2]);
    TV3 t = tcross(u, v) * 2.0f;
    return v + t * q[3] + tcross(u, t);
}
__device__ __forceinline__ TV3 tq_rot_inv(const float* q, TV3 v) {
    TV3 u = tv(-q[0], -q[1], -q[2]);
    TV3 t = tcross(u, v) * 2.0f;
    return v + t * q[3] + tcross(u, t);
}
__device__ __forceinline__ void tq_mul(const float* a, const float* b, float* o) {
    o[0] = a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1];
    o[1] = a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0];
    o[2] = a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3];
    o[3] = a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2];
}
__device__ __forceinline__ void tq_norm(float* q) {
    float n = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (n > 1e-12f && isfinite(n)) {
        float inv = 1.0f / n;
        q[0] *= inv; q[1] *= inv; q[2] *= inv; q[3] *= inv;
    } else {
        q[0] = 0.0f; q[1] = 0.0f; q[2] = 0.0f; q[3] = 1.0f;
    }
}

// Local-frame analytic ray intersections (returns t in [0, tmax] or -1)
__device__ __forceinline__ float tac_ray_sphere_l(TV3 o, TV3 d, float r, float tmax) {
    float b = tdot(o, d);
    float c = tdot(o, o) - r * r;
    float h = b * b - c;
    if (h < 0.0f) return -1.0f;
    h = sqrtf(h);
    float t = -b - h;
    if (t < 0.0f) t = 0.0f; // inside sphere -> immediate contact at ray start
    return (t <= tmax && (-b + h) >= 0.0f) ? t : -1.0f;
}
__device__ __forceinline__ float tac_ray_box_l(TV3 o, TV3 d, float hx, float hy, float hz, float tmax) {
    float tn = -1e30f, tf = 1e30f;
    float hs[3] = {hx, hy, hz};
    float os[3] = {o.x, o.y, o.z};
    float ds[3] = {d.x, d.y, d.z};
    for (int k = 0; k < 3; ++k) {
        if (fabsf(ds[k]) < 1e-12f) {
            if (fabsf(os[k]) > hs[k]) return -1.0f;
        } else {
            float inv = 1.0f / ds[k];
            float t0 = (-hs[k] - os[k]) * inv;
            float t1 = (hs[k] - os[k]) * inv;
            if (t0 > t1) { float s = t0; t0 = t1; t1 = s; }
            tn = fmaxf(tn, t0);
            tf = fminf(tf, t1);
        }
    }
    if (tn > tf || tf < 0.0f) return -1.0f;
    float t = (tn >= 0.0f) ? tn : 0.0f;
    return (t <= tmax) ? t : -1.0f;
}
__device__ __forceinline__ float tac_ray_cyl_l(TV3 o, TV3 d, float r, float hh, float tmax) {
    float best = -1.0f;
    float qa = d.x * d.x + d.y * d.y;
    float qb = o.x * d.x + o.y * d.y;
    float qc = o.x * o.x + o.y * o.y - r * r;
    if (qa > 1e-12f) {
        float h = qb * qb - qa * qc;
        if (h >= 0.0f) {
            float sh = sqrtf(h);
            float t0 = (-qb - sh) / qa;
            float t1 = (-qb + sh) / qa;
            if (t1 >= 0.0f) {
                float t = (t0 >= 0.0f) ? t0 : 0.0f;
                float z = o.z + t * d.z;
                if (t <= tmax && fabsf(z) <= hh) best = t;
            }
        }
    }
    if (fabsf(d.z) > 1e-10f) {
        for (int s = -1; s <= 1; s += 2) {
            float tc = ((float)s * hh - o.z) / d.z;
            if (tc >= 0.0f && tc <= tmax && (best < 0.0f || tc < best)) {
                float x = o.x + tc * d.x, y = o.y + tc * d.y;
                if (x * x + y * y <= r * r) best = tc;
            }
        }
    }
    return best;
}
__device__ __forceinline__ float tac_ray_cap_l(TV3 o, TV3 d, float r, float hh, float tmax) {
    float best = tac_ray_cyl_l(o, d, r, hh, tmax);
    float t0 = tac_ray_sphere_l(tv(o.x, o.y, o.z - hh), d, r, tmax);
    if (t0 >= 0.0f && (best < 0.0f || t0 < best)) best = t0;
    float t1 = tac_ray_sphere_l(tv(o.x, o.y, o.z + hh), d, r, tmax);
    if (t1 >= 0.0f && (best < 0.0f || t1 < best)) best = t1;
    return best;
}

// Kernel 1: Orthographic indentation depth + relative tangential slip velocity
extern "C" __global__ void gelsight_depth_kernel(
    TacParams P,
    const float* __restrict__ sen_pose,
    const float* __restrict__ sen_vel,
    const float* __restrict__ obj_x,
    const float* __restrict__ obj_v,
    int M,
    const float* __restrict__ prims,
    const float* __restrict__ meshes,
    const int4* __restrict__ bvh_nodes,
    const int4* __restrict__ bvh_tris,
    float* __restrict__ raw_depth,
    float* __restrict__ raw_slip
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int HW = P.H * P.W;
    if (idx >= P.B * HW) return;
    int b = idx / HW;
    int rem = idx - b * HW;
    int py = rem / P.W;
    int px = rem - py * P.W;

    const float* sp = sen_pose + b * 7;
    TV3 so = tv(sp[0], sp[1], sp[2]);
    float sq[4] = {sp[3], sp[4], sp[5], sp[6]};
    tq_norm(sq);

    // Local pad coordinate (u, v) in [-pad/2, +pad/2], ray shoots along sensor +Z from -probe_back
    float u = (((float)px + 0.5f) / (float)P.W - 0.5f) * P.pad_w;
    float v = (((float)py + 0.5f) / (float)P.H - 0.5f) * P.pad_h;
    TV3 sx_ax = tq_rot(sq, tv(1.0f, 0.0f, 0.0f));
    TV3 sy_ax = tq_rot(sq, tv(0.0f, 1.0f, 0.0f));
    TV3 sz_ax = tq_rot(sq, tv(0.0f, 0.0f, 1.0f));
    TV3 ray_o = so + sx_ax * u + sy_ax * v - sz_ax * P.probe_back;
    TV3 ray_d = sz_ax;
    float tmax = P.probe_back;

    float best_t = tmax + 1.0f;
    int best_oid = -1;

    // 1. Analytic & CompoundShape child primitives
    for (int p = 0; p < P.Np; ++p) {
        const float* pr = prims + p * 16;
        int ptype = (int)pr[0];
        int oid = (int)pr[1];
        const float* ox = obj_x + ((size_t)b * M + oid) * 7;
        TV3 op = tv(ox[0], ox[1], ox[2]);
        float oq[4] = {ox[3], ox[4], ox[5], ox[6]};
        tq_norm(oq);
        TV3 lp = tv(pr[2], pr[3], pr[4]);
        float lq[4] = {pr[5], pr[6], pr[7], pr[8]};
        tq_norm(lq);
        TV3 wp = op + tq_rot(oq, lp);
        float wq[4];
        tq_mul(oq, lq, wq);
        tq_norm(wq);

        TV3 ol = tq_rot_inv(wq, ray_o - wp);
        TV3 dl = tq_rot_inv(wq, ray_d);
        float t = -1.0f;
        float tlim = fminf(tmax, best_t);
        if (ptype == 0) t = tac_ray_sphere_l(ol, dl, pr[9], tlim);
        else if (ptype == 1) t = tac_ray_cap_l(ol, dl, pr[9], pr[10], tlim);
        else if (ptype == 2) t = tac_ray_box_l(ol, dl, pr[9], pr[10], pr[11], tlim);
        else if (ptype == 3) t = tac_ray_cyl_l(ol, dl, pr[9], pr[10], tlim);
        if (t >= 0.0f && t < best_t) {
            best_t = t;
            best_oid = oid;
        }
    }

    // 2. High-detail TriangleMeshAsset BVH targets
    if (P.Nm > 0 && bvh_nodes != nullptr && bvh_tris != nullptr) {
        for (int m = 0; m < P.Nm; ++m) {
            const float* ms = meshes + m * 16;
            int oid = (int)ms[0];
            int node_off = (int)ms[1];
            int tri_off = (int)ms[2];
            const float* ox = obj_x + ((size_t)b * M + oid) * 7;
            TV3 op = tv(ox[0], ox[1], ox[2]);
            float oq[4] = {ox[3], ox[4], ox[5], ox[6]};
            tq_norm(oq);
            TV3 lp = tv(ms[3], ms[4], ms[5]);
            float lq[4] = {ms[6], ms[7], ms[8], ms[9]};
            tq_norm(lq);
            TV3 wp = op + tq_rot(oq, lp);
            float wq[4];
            tq_mul(oq, lq, wq);
            tq_norm(wq);

            float isx = 1.0f / fmaxf(fabsf(ms[10]), 1e-5f);
            float isy = 1.0f / fmaxf(fabsf(ms[11]), 1e-5f);
            float isz = 1.0f / fmaxf(fabsf(ms[12]), 1e-5f);
            TV3 isc = tv(isx, isy, isz);
            TV3 ol = tq_rot_inv(wq, ray_o - wp) * isc;
            TV3 dl_un = tq_rot_inv(wq, ray_d) * isc;
            float dlen = tlen(dl_un);
            if (dlen < 1e-12f) continue;
            TV3 dl = dl_un * (1.0f / dlen);
            float tlim = fminf(tmax, best_t) * dlen;
            BvhHit bh = bvh_trace_ray(
                ol.x, ol.y, ol.z, dl.x, dl.y, dl.z,
                0.0f, tlim,
                bvh_nodes + (size_t)node_off * 2,
                bvh_tris + (size_t)tri_off * 3,
                1, 1
            );
            if (bh.hit != 0) {
                float tw = bh.t / dlen;
                if (tw >= 0.0f && tw < best_t) {
                    best_t = tw;
                    best_oid = oid;
                }
            }
        }
    }

    float indent = 0.0f;
    float su = 0.0f, sv = 0.0f;
    if (best_oid >= 0 && best_t <= tmax) {
        // z_hit in sensor frame is (best_t - probe_back) <= 0 => indent = -z_hit
        indent = fminf(fmaxf(P.probe_back - best_t, 0.0f), P.gel_thick);
        if (indent > 1e-6f && (P.has_svel != 0 || P.has_ovel != 0)) {
            TV3 hit_w = ray_o + ray_d * best_t;
            TV3 v_sen = tv(0.0f, 0.0f, 0.0f);
            if (P.has_svel != 0 && sen_vel != nullptr) {
                const float* svp = sen_vel + b * 6;
                TV3 lin = tv(svp[0], svp[1], svp[2]);
                TV3 ang = tv(svp[3], svp[4], svp[5]);
                v_sen = lin + tcross(ang, hit_w - so);
            }
            TV3 v_obj = tv(0.0f, 0.0f, 0.0f);
            if (P.has_ovel != 0 && obj_v != nullptr) {
                const float* ox = obj_x + ((size_t)b * M + best_oid) * 7;
                const float* ovp = obj_v + ((size_t)b * M + best_oid) * 6;
                TV3 lin = tv(ovp[0], ovp[1], ovp[2]);
                TV3 ang = tv(ovp[3], ovp[4], ovp[5]);
                v_obj = lin + tcross(ang, hit_w - tv(ox[0], ox[1], ox[2]));
            }
            TV3 v_rel = v_obj - v_sen;
            su = tdot(v_rel, sx_ax);
            sv = tdot(v_rel, sy_ax);
        }
    }
    raw_depth[idx] = indent;
    raw_slip[idx * 2 + 0] = su;
    raw_slip[idx * 2 + 1] = sv;
}

// Kernel 2a/2b: Separable Gaussian elastomer membrane smoothing
extern "C" __global__ void gelsight_smooth_h_kernel(
    TacParams P,
    const float* __restrict__ in_d, const float* __restrict__ in_s,
    float* __restrict__ tmp_d, float* __restrict__ tmp_s
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int HW = P.H * P.W;
    if (idx >= P.B * HW) return;
    int b = idx / HW;
    int rem = idx - b * HW;
    int py = rem / P.W;
    int px = rem - py * P.W;
    int R = P.smooth_rad;
    if (R <= 0 || P.sigma_px <= 1e-4f) {
        tmp_d[idx] = in_d[idx];
        tmp_s[idx * 2 + 0] = in_s[idx * 2 + 0];
        tmp_s[idx * 2 + 1] = in_s[idx * 2 + 1];
        return;
    }
    float inv2s2 = 0.5f / (P.sigma_px * P.sigma_px);
    float wd = 0.0f, wsu = 0.0f, wsv = 0.0f, wsum = 0.0f;
    int row_base = b * HW + py * P.W;
    for (int k = -R; k <= R; ++k) {
        int x = px + k;
        if (x < 0) x = 0;
        if (x >= P.W) x = P.W - 1;
        float w = expf(-(float)(k * k) * inv2s2);
        int ii = row_base + x;
        wd += w * in_d[ii];
        wsu += w * in_s[ii * 2 + 0];
        wsv += w * in_s[ii * 2 + 1];
        wsum += w;
    }
    float inv = 1.0f / fmaxf(wsum, 1e-8f);
    tmp_d[idx] = wd * inv;
    tmp_s[idx * 2 + 0] = wsu * inv;
    tmp_s[idx * 2 + 1] = wsv * inv;
}

extern "C" __global__ void gelsight_smooth_v_kernel(
    TacParams P,
    const float* __restrict__ tmp_d, const float* __restrict__ tmp_s,
    float* __restrict__ out_d, float* __restrict__ out_s
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int HW = P.H * P.W;
    if (idx >= P.B * HW) return;
    int b = idx / HW;
    int rem = idx - b * HW;
    int py = rem / P.W;
    int px = rem - py * P.W;
    int R = P.smooth_rad;
    if (R <= 0 || P.sigma_px <= 1e-4f) {
        out_d[idx] = tmp_d[idx];
        out_s[idx * 2 + 0] = tmp_s[idx * 2 + 0];
        out_s[idx * 2 + 1] = tmp_s[idx * 2 + 1];
        return;
    }
    float inv2s2 = 0.5f / (P.sigma_px * P.sigma_px);
    float wd = 0.0f, wsu = 0.0f, wsv = 0.0f, wsum = 0.0f;
    int b_base = b * HW;
    for (int k = -R; k <= R; ++k) {
        int y = py + k;
        if (y < 0) y = 0;
        if (y >= P.H) y = P.H - 1;
        float w = expf(-(float)(k * k) * inv2s2);
        int ii = b_base + y * P.W + px;
        wd += w * tmp_d[ii];
        wsu += w * tmp_s[ii * 2 + 0];
        wsv += w * tmp_s[ii * 2 + 1];
        wsum += w;
    }
    float inv = 1.0f / fmaxf(wsum, 1e-8f);
    out_d[idx] = wd * inv;
    out_s[idx * 2 + 0] = wsu * inv;
    out_s[idx * 2 + 1] = wsv * inv;
}

// Kernel 3: Elastomer normals + 3-LED RGB photometric shading + dense shear field + optical markers
extern "C" __global__ void gelsight_shade_kernel(
    TacParams P,
    const float* __restrict__ depth,
    const float* __restrict__ slip,
    float* __restrict__ out_rgb,
    float* __restrict__ out_nrm,
    float* __restrict__ out_shear
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int HW = P.H * P.W;
    if (idx >= P.B * HW) return;
    int b = idx / HW;
    int rem = idx - b * HW;
    int py = rem / P.W;
    int px = rem - py * P.W;

    int xm = (px > 0) ? (px - 1) : 0;
    int xp = (px + 1 < P.W) ? (px + 1) : (P.W - 1);
    int ym = (py > 0) ? (py - 1) : 0;
    int yp = (py + 1 < P.H) ? (py + 1) : (P.H - 1);

    int b_base = b * HW;
    float d0 = depth[idx];
    float dx_m = P.pad_w / (float)P.W;
    float dy_m = P.pad_h / (float)P.H;
    float gx = (depth[b_base + py * P.W + xp] - depth[b_base + py * P.W + xm]) / fmaxf((float)(xp - xm) * dx_m, 1e-7f);
    float gy = (depth[b_base + yp * P.W + px] - depth[b_base + ym * P.W + px]) / fmaxf((float)(yp - ym) * dy_m, 1e-7f);

    // Elastomer surface normal (indented pit has z = -depth, so outward normal has (+gx, +gy, 1))
    TV3 n = tnorm(tv(gx * P.normal_gain, gy * P.normal_gain, 1.0f));
    out_nrm[idx * 3 + 0] = n.x;
    out_nrm[idx * 3 + 1] = n.y;
    out_nrm[idx * 3 + 2] = n.z;

    // 2D tangential shear field: slip traction * contact weight + normal-load Poisson lateral bulge
    float c_w = tsat(d0 / fmaxf(0.18f * P.gel_thick, 1e-5f));
    float su = slip[idx * 2 + 0];
    float sv = slip[idx * 2 + 1];
    float max_sh = 0.0025f;
    float sh_u = c_w * P.shear_comp * su - P.poisson * d0 * gx * 0.35f;
    float sh_v = c_w * P.shear_comp * sv - P.poisson * d0 * gy * 0.35f;
    float sh_len = sqrtf(sh_u * sh_u + sh_v * sh_v);
    if (sh_len > max_sh) {
        float sc = max_sh / sh_len;
        sh_u *= sc; sh_v *= sc;
    }
    out_shear[idx * 2 + 0] = sh_u;
    out_shear[idx * 2 + 1] = sh_v;

    // 3-LED directional grazing RGB photometric illumination (GelSight Mini / DIGIT)
    const float el = 0.384f; // ~22 deg grazing elevation
    const float ce = cosf(el), se = sinf(el);
    TV3 L0 = tv(ce * 1.0f,          ce * 0.0f,           se); // Red LED (0 deg)
    TV3 L1 = tv(ce * (-0.5f),       ce * 0.8660254f,     se); // Green LED (120 deg)
    TV3 L2 = tv(ce * (-0.5f),       ce * (-0.8660254f),  se); // Blue LED (240 deg)
    TV3 V  = tv(0.0f, 0.0f, 1.0f);

    float nd0 = fmaxf(tdot(n, L0), 0.0f);
    float nd1 = fmaxf(tdot(n, L1), 0.0f);
    float nd2 = fmaxf(tdot(n, L2), 0.0f);
    float sp0 = powf(fmaxf(tdot(n, tnorm(L0 + V)), 0.0f), 22.0f) * 0.42f;
    float sp1 = powf(fmaxf(tdot(n, tnorm(L1 + V)), 0.0f), 22.0f) * 0.42f;
    float sp2 = powf(fmaxf(tdot(n, tnorm(L2 + V)), 0.0f), 22.0f) * 0.42f;

    float i0 = nd0 + sp0;
    float i1 = nd1 + sp1;
    float i2 = nd2 + sp2;

    float cr = P.alb_r * 0.34f + (1.00f * i0 + 0.10f * i1 + 0.12f * i2) * 0.88f;
    float cg = P.alb_g * 0.34f + (0.12f * i0 + 0.96f * i1 + 0.24f * i2) * 0.88f;
    float cb = P.alb_b * 0.34f + (0.10f * i0 + 0.18f * i1 + 1.02f * i2) * 0.88f;

    // Subtle dark indentation cavity vignette
    float vig = 1.0f - 0.16f * (d0 / fmaxf(P.gel_thick, 1e-5f));
    cr = tsat(cr * vig);
    cg = tsat(cg * vig);
    cb = tsat(cb * vig);

    // Optional anti-aliased optical tracking marker dots shifted by local shear field
    if (P.draw_markers != 0 && P.Mr > 0 && P.Mc > 0) {
        float u_m = (((float)px + 0.5f) / (float)P.W - 0.5f) * P.pad_w;
        float v_m = (((float)py + 0.5f) / (float)P.H - 0.5f) * P.pad_h;
        // Back-map displaced pixel to undeformed marker lattice
        float uu_ref = (u_m - sh_u) / P.pad_w + 0.5f;
        float vv_ref = (v_m - sh_v) / P.pad_h + 0.5f;
        float gx_c = uu_ref * (float)P.Mc - 0.5f;
        float gy_r = vv_ref * (float)P.Mr - 0.5f;
        int ic = (int)floorf(gx_c + 0.5f);
        int ir = (int)floorf(gy_r + 0.5f);
        if (ic >= 0 && ic < P.Mc && ir >= 0 && ir < P.Mr) {
            float dpx = (gx_c - (float)ic) * ((float)P.W / (float)P.Mc);
            float dpy = (gy_r - (float)ir) * ((float)P.H / (float)P.Mr);
            float dist_px = sqrtf(dpx * dpx + dpy * dpy);
            float mr = P.marker_rad_px;
            float dot_m = 1.0f - tsat((dist_px - (mr - 0.5f)) / 1.0f);
            float k_dark = 1.0f - 0.86f * dot_m;
            cr *= k_dark; cg *= k_dark; cb *= k_dark;
        }
    }

    out_rgb[idx * 3 + 0] = cr;
    out_rgb[idx * 3 + 1] = cg;
    out_rgb[idx * 3 + 2] = cb;
}

// Kernel 4: Sample discrete Mr x Mc marker grid positions & 2D shear vectors
extern "C" __global__ void gelsight_markers_kernel(
    TacParams P,
    const float* __restrict__ shear_field,
    float* __restrict__ marker_pos,
    float* __restrict__ marker_disp
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int Mtot = P.Mr * P.Mc;
    if (idx >= P.B * Mtot) return;
    int b = idx / Mtot;
    int rem = idx - b * Mtot;
    int mr = rem / P.Mc;
    int mc = rem - mr * P.Mc;

    float u_frac = ((float)mc + 0.5f) / (float)P.Mc;
    float v_frac = ((float)mr + 0.5f) / (float)P.Mr;
    int px = min(max((int)(u_frac * (float)P.W), 0), P.W - 1);
    int py = min(max((int)(v_frac * (float)P.H), 0), P.H - 1);
    int pidx = b * (P.H * P.W) + py * P.W + px;

    float du = shear_field[pidx * 2 + 0];
    float dv = shear_field[pidx * 2 + 1];
    float u0 = (u_frac - 0.5f) * P.pad_w;
    float v0 = (v_frac - 0.5f) * P.pad_h;

    marker_pos[idx * 2 + 0] = u0 + du;
    marker_pos[idx * 2 + 1] = v0 + dv;
    marker_disp[idx * 2 + 0] = du;
    marker_disp[idx * 2 + 1] = dv;
}
"""


class _TacParams(ctypes.Structure):
    _fields_ = [
        ('B', ctypes.c_int), ('H', ctypes.c_int), ('W', ctypes.c_int), ('Np', ctypes.c_int),
        ('Nm', ctypes.c_int), ('Mr', ctypes.c_int), ('Mc', ctypes.c_int), ('smooth_rad', ctypes.c_int),
        ('draw_markers', ctypes.c_int), ('has_svel', ctypes.c_int), ('has_ovel', ctypes.c_int), ('pad1', ctypes.c_int),
        ('pad_w', ctypes.c_float), ('pad_h', ctypes.c_float), ('gel_thick', ctypes.c_float), ('probe_back', ctypes.c_float),
        ('sigma_px', ctypes.c_float), ('shear_comp', ctypes.c_float), ('poisson', ctypes.c_float), ('normal_gain', ctypes.c_float),
        ('alb_r', ctypes.c_float), ('alb_g', ctypes.c_float), ('alb_b', ctypes.c_float), ('marker_rad_px', ctypes.c_float),
        ('stiff_scale', ctypes.c_float), ('pad2', ctypes.c_float), ('pad3', ctypes.c_float), ('pad4', ctypes.c_float),
    ]


def _get_tac_module() -> NvrtcModule:
    src = BVH_DEVICE_CUH + '\n' + _TAC_DEVICE_CUH
    key = hashlib.sha256(src.encode('utf-8')).hexdigest()[:14]
    mod = _TAC_MOD_CACHE.get(key)
    if mod is None:
        mod = NvrtcModule(src, f'fg_gelsight_{key}', extra_opts=(), use_cache=True)
        for fn in (
            'gelsight_depth_kernel', 'gelsight_smooth_h_kernel',
            'gelsight_smooth_v_kernel', 'gelsight_shade_kernel', 'gelsight_markers_kernel',
        ):
            mod.func(fn)
        _TAC_MOD_CACHE[key] = mod
    return mod


def _quat_mul_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.array([
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ], dtype=np.float64)


def _quat_rot_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    u = q[:3]
    t = 2.0 * np.cross(u, v)
    return v + q[3] * t + np.cross(u, t)


# ---------------------------------------------------------------------------
# GpuGelSightSensor
# ---------------------------------------------------------------------------
class GpuGelSightSensor:
    """Zero-host-sync, ``CUDAGraph``-capturable NVRTC GPU GelSight Mini / DIGIT tactile sensor."""

    BLOCK_THREADS: int = 128

    def __init__(
        self,
        cfg: GelSightCfg | None = None,
        targets: Sequence[TactileTargetSpec] = (),
        *,
        batch: int = 1,
        device: str | torch.device = 'cuda',
    ) -> None:
        if not is_visuotactile_available():
            raise RuntimeError('CUDA GPU + NVRTC required for GpuGelSightSensor')
        self.cfg = cfg if cfg is not None else GelSightCfg()
        self.uid: int = next(_NEXT_TAC_UID)
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            self.device = torch.device('cuda')
        self.batch = int(batch)
        self.height = int(self.cfg.height)
        self.width = int(self.cfg.width)

        dev = self.device
        prim_rows: list[list[float]] = []
        mesh_rows: list[list[float]] = []
        unique_meshes: dict[int, tuple[int, int]] = {}
        nodes_list: list[torch.Tensor] = []
        tris_list: list[torch.Tensor] = []
        cur_node_off = 0
        cur_tri_off = 0
        self.max_object_id = -1

        def add_analytic_shape(
            oid: int, sh: Any, lp: tuple[float, float, float], lq: tuple[float, float, float, float],
        ) -> None:
            cls_name = type(sh).__name__
            tid = int(getattr(sh, 'type_id', -1))
            if cls_name == 'CompoundShape' or tid == 6:
                lp0 = np.asarray(lp, dtype=np.float64)
                lq0 = np.asarray(lq, dtype=np.float64)
                for child_sh, c_pos, c_quat in sh.children:
                    cp_w = lp0 + _quat_rot_np(lq0, np.asarray(c_pos, dtype=np.float64))
                    cq_w = _quat_mul_np(lq0, np.asarray(c_quat, dtype=np.float64))
                    add_analytic_shape(oid, child_sh, tuple(float(c) for c in cp_w), tuple(float(c) for c in cq_w))
                return
            r = [0.0] * _TP_STRIDE
            r[1] = float(oid)
            r[2:5] = [float(c) for c in lp]
            r[5:9] = [float(c) for c in lq]
            if cls_name == 'SphereShape' or tid == 0:
                r[0] = 0.0
                r[9] = float(sh.radius)
            elif cls_name == 'CapsuleShape' or tid == 1:
                r[0] = 1.0
                r[9] = float(sh.radius)
                r[10] = float(sh.half_height)
            elif cls_name == 'BoxShape' or tid == 2:
                r[0] = 2.0
                r[9:12] = [float(c) for c in sh.half_extents]
            elif cls_name == 'CylinderShape' or tid == 3:
                r[0] = 3.0
                r[9] = float(sh.radius)
                r[10] = float(sh.half_height)
            elif hasattr(sh, 'local_aabb'):
                lo, hi = sh.local_aabb()
                ctr = tuple(float(lp[k]) + 0.5 * (float(lo[k]) + float(hi[k])) for k in range(3))
                he = tuple(max(0.5 * (float(hi[k]) - float(lo[k])), 1e-4) for k in range(3))
                r[0] = 2.0
                r[2:5] = list(ctr)
                r[9:12] = list(he)
            else:
                raise TypeError(f'Unsupported tactile target shape {type(sh).__name__}')
            prim_rows.append(r)

        for tgt in targets:
            oid = int(tgt.object_id)
            self.max_object_id = max(self.max_object_id, oid)
            sh = tgt.shape
            if isinstance(sh, TriangleMeshAsset):
                if sh.uid not in unique_meshes:
                    bvh = sh.build_bvh(device=dev)
                    unique_meshes[sh.uid] = (cur_node_off, cur_tri_off)
                    nodes_list.append(bvh.nodes_gpu)
                    tris_list.append(bvh.tris_gpu)
                    cur_node_off += int(bvh.num_nodes)
                    cur_tri_off += int(bvh.num_triangles)
                noff, toff = unique_meshes[sh.uid]
                row = [0.0] * _TM_STRIDE
                row[0], row[1], row[2] = float(oid), float(noff), float(toff)
                row[3:6] = [float(c) for c in tgt.local_pos]
                row[6:10] = [float(c) for c in tgt.local_quat]
                row[10:13] = [float(c) for c in tgt.scale]
                mesh_rows.append(row)
            else:
                add_analytic_shape(oid, sh, tgt.local_pos, tgt.local_quat)

        self.n_prims = len(prim_rows)
        self.n_meshes = len(mesh_rows)
        self._prims = (
            torch.from_numpy(np.asarray(prim_rows, dtype=np.float32).reshape(-1)).to(dev).contiguous()
            if self.n_prims else torch.zeros((1,), device=dev, dtype=torch.float32)
        )
        self._meshes = (
            torch.from_numpy(np.asarray(mesh_rows, dtype=np.float32).reshape(-1)).to(dev).contiguous()
            if self.n_meshes else torch.zeros((1,), device=dev, dtype=torch.float32)
        )
        self._bvh_nodes = torch.cat(nodes_list, dim=0).contiguous() if nodes_list else None
        self._bvh_tris = torch.cat(tris_list, dim=0).contiguous() if tris_list else None

        self._mod = _get_tac_module()
        B, H, W = self.batch, self.height, self.width
        Mr, Mc = int(self.cfg.marker_rows), int(self.cfg.marker_cols)

        self._raw_depth = torch.zeros((B, H, W), device=dev, dtype=torch.float32)
        self._raw_slip = torch.zeros((B, H, W, 2), device=dev, dtype=torch.float32)
        self._tmp_depth = torch.zeros((B, H, W), device=dev, dtype=torch.float32)
        self._tmp_slip = torch.zeros((B, H, W, 2), device=dev, dtype=torch.float32)
        self._smooth_slip = torch.zeros((B, H, W, 2), device=dev, dtype=torch.float32)

        self.rgb = torch.zeros((B, H, W, 3), device=dev, dtype=torch.float32)
        self.depth = torch.zeros((B, H, W), device=dev, dtype=torch.float32)
        self.normals = torch.zeros((B, H, W, 3), device=dev, dtype=torch.float32)
        self.shear_field = torch.zeros((B, H, W, 2), device=dev, dtype=torch.float32)
        self.marker_pos = torch.zeros((B, Mr, Mc, 2), device=dev, dtype=torch.float32)
        self.marker_disp = torch.zeros((B, Mr, Mc, 2), device=dev, dtype=torch.float32)
        self.contact_force_est = torch.zeros((B, 3), device=dev, dtype=torch.float32)
        self.result = GelSightResult(
            self.rgb, self.depth, self.normals, self.shear_field,
            self.marker_pos, self.marker_disp, self.contact_force_est,
        )

        p = _TacParams()
        p.B, p.H, p.W, p.Np = B, H, W, self.n_prims
        p.Nm, p.Mr, p.Mc = self.n_meshes, Mr, Mc
        p.smooth_rad = min(max(int(math.ceil(2.5 * float(self.cfg.elastomer_sigma_px))), 0), 6)
        p.draw_markers = 1 if self.cfg.draw_markers else 0
        p.has_svel = 0
        p.has_ovel = 0
        p.pad_w = float(self.cfg.pad_width_m)
        p.pad_h = float(self.cfg.pad_height_m)
        p.gel_thick = float(self.cfg.gel_thickness_m)
        p.probe_back = float(self.cfg.gel_thickness_m) + float(self.cfg.probe_back_m)
        p.sigma_px = float(self.cfg.elastomer_sigma_px)
        p.shear_comp = float(self.cfg.shear_compliance)
        p.poisson = float(self.cfg.poisson_ratio)
        p.normal_gain = float(self.cfg.normal_gain)
        p.alb_r, p.alb_g, p.alb_b = (float(c) for c in self.cfg.base_albedo)
        p.marker_rad_px = float(self.cfg.marker_radius_px)
        p.stiff_scale = float(self.cfg.stiffness_n_per_m3)
        self._params = p
        self._pixel_area = (p.pad_w / float(W)) * (p.pad_h / float(H))

    def sense(
        self,
        sensor_pose: torch.Tensor,
        obj_x: torch.Tensor,
        *,
        sensor_vel: torch.Tensor | None = None,
        obj_v: torch.Tensor | None = None,
    ) -> GelSightResult:
        """Compute GelSight RGB, depth, normals, marker shear field & force estimate. Zero host sync."""
        B = self.batch
        if sensor_pose.shape != (B, 7):
            raise ValueError(f'sensor_pose must have shape ({B}, 7), got {tuple(sensor_pose.shape)}')
        if obj_x.ndim != 3 or obj_x.shape[0] != B or obj_x.shape[2] != 7:
            raise ValueError(f'obj_x must have shape ({B}, M, 7), got {tuple(obj_x.shape)}')
        if self.max_object_id >= obj_x.shape[1]:
            raise ValueError(f'tactile target references object {self.max_object_id}, obj_x has {obj_x.shape[1]}')

        sp = (
            sensor_pose if (sensor_pose.device == self.device and sensor_pose.dtype == torch.float32 and sensor_pose.is_contiguous())
            else sensor_pose.to(device=self.device, dtype=torch.float32).contiguous()
        )
        ox = (
            obj_x if (obj_x.device == self.device and obj_x.dtype == torch.float32 and obj_x.is_contiguous())
            else obj_x.to(device=self.device, dtype=torch.float32).contiguous()
        )
        sv = (
            None if sensor_vel is None else (
                sensor_vel if (sensor_vel.device == self.device and sensor_vel.dtype == torch.float32 and sensor_vel.is_contiguous())
                else sensor_vel.to(device=self.device, dtype=torch.float32).contiguous()
            )
        )
        ov = (
            None if obj_v is None else (
                obj_v if (obj_v.device == self.device and obj_v.dtype == torch.float32 and obj_v.is_contiguous())
                else obj_v.to(device=self.device, dtype=torch.float32).contiguous()
            )
        )
        self._params.has_svel = 1 if sv is not None else 0
        self._params.has_ovel = 1 if ov is not None else 0

        blk = self.BLOCK_THREADS
        M = int(ox.shape[1])
        total_px = B * self.height * self.width
        grid_px = ((total_px + blk - 1) // blk, 1, 1)

        self._mod.launch(
            'gelsight_depth_kernel', grid_px, (blk, 1, 1),
            [
                self._params, _ptr(sp), _ptr(sv), _ptr(ox), _ptr(ov), ctypes.c_int(M),
                _ptr(self._prims), _ptr(self._meshes), _ptr(self._bvh_nodes), _ptr(self._bvh_tris),
                _ptr(self._raw_depth), _ptr(self._raw_slip),
            ],
        )
        self._mod.launch(
            'gelsight_smooth_h_kernel', grid_px, (blk, 1, 1),
            [self._params, _ptr(self._raw_depth), _ptr(self._raw_slip), _ptr(self._tmp_depth), _ptr(self._tmp_slip)],
        )
        self._mod.launch(
            'gelsight_smooth_v_kernel', grid_px, (blk, 1, 1),
            [self._params, _ptr(self._tmp_depth), _ptr(self._tmp_slip), _ptr(self.depth), _ptr(self._smooth_slip)],
        )
        self._mod.launch(
            'gelsight_shade_kernel', grid_px, (blk, 1, 1),
            [self._params, _ptr(self.depth), _ptr(self._smooth_slip), _ptr(self.rgb), _ptr(self.normals), _ptr(self.shear_field)],
        )
        total_mk = B * int(self.cfg.marker_rows) * int(self.cfg.marker_cols)
        if total_mk > 0:
            self._mod.launch(
                'gelsight_markers_kernel', ((total_mk + blk - 1) // blk, 1, 1), (blk, 1, 1),
                [self._params, _ptr(self.shear_field), _ptr(self.marker_pos), _ptr(self.marker_disp)],
            )
        # Zero-sync GPU force integration (normal Fz + tangential shear Fx, Fy)
        k_area = float(self.cfg.stiffness_n_per_m3) * self._pixel_area
        self.contact_force_est[:, 2].copy_(self.depth.sum(dim=(1, 2)) * k_area)
        self.contact_force_est[:, 0].copy_(self.shear_field[..., 0].sum(dim=(1, 2)) * (0.45 * k_area))
        self.contact_force_est[:, 1].copy_(self.shear_field[..., 1].sum(dim=(1, 2)) * (0.45 * k_area))
        return self.result

    def capture_graph(
        self,
        sensor_pose: torch.Tensor,
        obj_x: torch.Tensor,
        *,
        sensor_vel: torch.Tensor | None = None,
        obj_v: torch.Tensor | None = None,
        warmup: int = 2,
    ) -> GelSightGraph:
        """Capture GelSight tactile sensing into a ``torch.cuda.CUDAGraph``."""
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(max(int(warmup), 0)):
                self.sense(sensor_pose, obj_x, sensor_vel=sensor_vel, obj_v=obj_v)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            res = self.sense(sensor_pose, obj_x, sensor_vel=sensor_vel, obj_v=obj_v)
        return GelSightGraph(
            graph=graph, result=res, sensor_pose=sensor_pose, obj_x=obj_x, sensor_vel=sensor_vel, obj_v=obj_v,
        )
