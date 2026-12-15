"""Differentiable Native NVRTC GPU PBR RGB-D Renderer (``flexgraph.render.diff_pbr_gpu``).

``DiffGpuPbrCamera`` compiles native ``sm_120`` CUDA forward and exact analytical
reverse-mode backward kernels via ``serpworm.physics.rom_nvrtc.NvrtcModule`` (zero
``nvcc``, zero OpenGL, zero MuJoCo, zero host sync, ``torch.cuda.CUDAGraph`` capturable)
in both exact FP64 (for central finite-difference verification) and fast FP32.

Key features:
  * Analytic smooth-coverage soft-silhouette geometry for spheres, capsules, and
    oriented boxes (OBBs) with configurable ``sigma_px`` pixel-space edge smoothing
    and smooth grazing-safe hit depths / normals so BOTH interior shading/depth pixels
    AND silhouette boundary pixels carry smooth, non-zero, unbiased, FD-exact gradients.
  * Order-independent $C^\\infty$ smooth transmittance compositing (zero depth-sort
    order-flip discontinuities, exact front-to-back alpha blending away from seams,
    prefix/suffix product VJP with zero ``0/0`` divisions).
  * Smooth Cook-Torrance GGX PBR BRDF + hemisphere ambient + optional smooth floor
    plane + ACES filmic tone mapping.
  * Native ``torch.autograd.Function`` backpropagating ``loss(rgb, depth, alpha)``
    via ``atomicAdd`` into ``body_x [B, N_bodies, 7]`` (translation + quaternion
    rotation), per-primitive ``albedo [P, 3]`` (or ``[B, P, 3]``), and ``light_dir [3]``
    (or ``[B, 3]``), chaining directly onto ``FeatherstoneDiffGpuSolver.fk_diff(q, qd)``
    for end-to-end differentiable vision + differentiable physics.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import itertools
import math
from typing import Any, NamedTuple, Sequence

import numpy as np
import torch

from flexgraph.render.pbr_camera_gpu import (
    LinkVisualSpec,
    PBR_PALETTE,
    PbrMaterial,
    build_robot_visuals_from_graph,
    look_at_pose,
    orbit_pose,
)
from serpworm.physics.rom_nvrtc import NvrtcModule, is_nvrtc_available

__all__ = [
    'DiffPbrCameraCfg',
    'DiffPbrRenderResult',
    'DiffPbrGraph',
    'DiffGpuPbrCamera',
    'is_diff_pbr_available',
    'LinkVisualSpec',
    'PbrMaterial',
    'PBR_PALETTE',
    'look_at_pose',
    'orbit_pose',
    'build_robot_visuals_from_graph',
]

_NEXT_DIFF_PBR_UID = itertools.count(1)
_DIFF_PBR_MODULE_CACHE: dict[tuple[str, int], NvrtcModule] = {}
_DIFF_PS_STRIDE = 16
_DIFF_PW_STRIDE = 16


def is_diff_pbr_available() -> bool:
    """Return True when a CUDA GPU and bundled NVRTC runtime are available."""
    return bool(is_nvrtc_available())


# ---------------------------------------------------------------------------
# Config & Result Containers
# ---------------------------------------------------------------------------
@dataclass
class DiffPbrCameraCfg:
    """Configuration for ``DiffGpuPbrCamera``."""

    width: int = 64
    height: int = 64
    fov_y_deg: float = 60.0
    min_depth: float = 0.01
    max_depth: float = 20.0
    convention: str = 'robotics'  # 'robotics' | 'opencv' | 'opengl'
    sigma_px: float = 1.0         # analytical silhouette edge smoothing width (pixels)
    z_tau: float = 0.015          # smooth depth-ordering temperature (m)
    floor_enabled: bool = True
    floor_z: float = 0.0
    floor_albedo: tuple[float, float, float] = (0.36, 0.36, 0.35)
    floor_roughness: float = 0.78
    floor_checker_contrast: float = 0.05
    floor_checker_scale: float = 2.0
    light_dir: tuple[float, float, float] = (0.50, 0.35, 0.79)
    light_color: tuple[float, float, float] = (2.8, 2.68, 2.45)
    ambient_sky: tuple[float, float, float] = (0.32, 0.38, 0.50)
    ambient_ground: tuple[float, float, float] = (0.14, 0.13, 0.12)
    sky_zenith: tuple[float, float, float] = (0.18, 0.34, 0.72)
    sky_horizon: tuple[float, float, float] = (0.58, 0.68, 0.82)
    exposure: float = 1.0
    use_tonemap: bool = True
    dtype: torch.dtype = torch.float32


class DiffPbrRenderResult(NamedTuple):
    """Differentiable RGB-D + soft-coverage alpha render outputs."""

    rgb: torch.Tensor    # [B, H, W, 3]
    depth: torch.Tensor  # [B, H, W] planar z-depth (m)
    alpha: torch.Tensor  # [B, H, W] soft foreground coverage in [0, 1]


@dataclass
class DiffPbrGraph:
    """Captured ``torch.cuda.CUDAGraph`` for zero-overhead forward replay."""

    graph: torch.cuda.CUDAGraph
    result: DiffPbrRenderResult
    body_x: torch.Tensor
    cam_pose: torch.Tensor
    albedo: torch.Tensor
    light_dir: torch.Tensor

    def replay(self) -> DiffPbrRenderResult:
        self.graph.replay()
        return self.result


def _quat_rot_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    u = q[:3]
    t = 2.0 * np.cross(u, v)
    return v + q[3] * t + np.cross(u, t)


def _expand_diff_visuals(
    visuals: Sequence[LinkVisualSpec],
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten ``LinkVisualSpec`` list into static ``[P, 16]`` geometry and ``[P, 3]`` albedo."""
    ps_rows: list[list[float]] = []
    alb_rows: list[list[float]] = []

    for v in visuals:
        mat = v.material
        alb = [float(mat.albedo[0]), float(mat.albedo[1]), float(mat.albedo[2])]
        met = float(min(max(mat.metallic, 0.0), 1.0))
        rgh = float(min(max(mat.roughness, 0.05), 1.0))
        ems = float(max(mat.emissive, 0.0))

        ql = np.asarray(v.local_quat, dtype=np.float64)
        qn = float(np.linalg.norm(ql))
        if qn > 1e-12:
            ql = ql / qn
        else:
            ql = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

        shape = v.shape
        if shape == 'sphere':
            r = [0.0] * _DIFF_PS_STRIDE
            r[0] = 0.0
            r[1] = float(int(v.body_id))
            r[2:5] = [float(c) for c in v.local_pos]
            r[12] = max(float(v.radius), 1e-4)
            r[13], r[14], r[15] = met, rgh, ems
            ps_rows.append(r)
            alb_rows.append(alb)
        elif shape == 'capsule':
            r = [0.0] * _DIFF_PS_STRIDE
            r[0] = 1.0
            r[1] = float(int(v.body_id))
            r[2:5] = [float(c) for c in v.local_pos]
            pb = v.local_pos_b if v.local_pos_b is not None else v.local_pos
            r[5:8] = [float(c) for c in pb]
            r[12] = max(float(v.radius), 1e-4)
            r[13], r[14], r[15] = met, rgh, ems
            ps_rows.append(r)
            alb_rows.append(alb)
        elif shape == 'box':
            r = [0.0] * _DIFF_PS_STRIDE
            r[0] = 2.0
            r[1] = float(int(v.body_id))
            r[2:5] = [float(c) for c in v.local_pos]
            r[5:8] = [max(float(h), 1e-4) for h in v.half_extents]
            r[8:12] = [float(c) for c in ql]
            r[13], r[14], r[15] = met, rgh, ems
            ps_rows.append(r)
            alb_rows.append(alb)
        elif shape == 'cylinder':
            # Represent cylinder cleanly as a smooth capsule along local_quat * +Z
            c_loc = np.asarray(v.local_pos, dtype=np.float64)
            ax = _quat_rot_np(ql, np.array([0.0, 0.0, 1.0], dtype=np.float64))
            hh = max(float(v.half_height) - 0.35 * float(v.radius), 1e-4)
            pa = c_loc - ax * hh
            pb = c_loc + ax * hh
            r = [0.0] * _DIFF_PS_STRIDE
            r[0] = 1.0
            r[1] = float(int(v.body_id))
            r[2:5] = pa.tolist()
            r[5:8] = pb.tolist()
            r[12] = max(float(v.radius), 1e-4)
            r[13], r[14], r[15] = met, rgh, ems
            ps_rows.append(r)
            alb_rows.append(alb)
        elif shape == 'ribbon':
            # Approximate ribbon as a box anchored at body_id
            r = [0.0] * _DIFF_PS_STRIDE
            r[0] = 2.0
            r[1] = float(int(v.body_id))
            r[2:5] = [float(c) for c in v.local_pos]
            r[5:8] = [max(0.5 * float(v.width), 1e-3), max(0.5 * float(v.width), 1e-3), max(0.5 * float(v.thickness), 1e-3)]
            r[8:12] = [float(c) for c in ql]
            r[13], r[14], r[15] = met, rgh, ems
            ps_rows.append(r)
            alb_rows.append(alb)
        else:
            raise ValueError(f'Unsupported visual shape {shape!r} for DiffGpuPbrCamera')

    if not ps_rows:
        return np.zeros((0, _DIFF_PS_STRIDE), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    return np.asarray(ps_rows, dtype=np.float64), np.asarray(alb_rows, dtype=np.float64)


# ---------------------------------------------------------------------------
# CUDA Device Source Generator (FP64 & FP32, ZERO [&] lambdas!)
# ---------------------------------------------------------------------------
def _generate_diff_pbr_cuda_source(use_fp64: bool) -> str:
    real_def = (
        """
#define DP_FP64 1
typedef double real_t;
#define R(x) ((double)(x))
#define r_sqrt(x) sqrt(x)
#define r_exp(x) exp(x)
#define r_log(x) log(x)
#define r_abs(x) fabs(x)
#define r_cos(x) cos(x)
#define r_sin(x) sin(x)
#define r_max(a, b) fmax((a), (b))
#define r_min(a, b) fmin((a), (b))
#define r_isfinite(x) isfinite(x)
#define DP_ALPHA_CUT R(1e-13)
#define DP_EPS_D2 R(1e-12)
#define DP_EPS_N2 R(1e-12)
#define DP_EPS_OBB R(1e-10)
"""
        if use_fp64
        else """
#define DP_FP64 0
typedef float real_t;
#define R(x) ((float)(x))
#define r_sqrt(x) sqrtf(x)
#define r_exp(x) expf(x)
#define r_log(x) logf(x)
#define r_abs(x) fabsf(x)
#define r_cos(x) cosf(x)
#define r_sin(x) sinf(x)
#define r_max(a, b) fmaxf((a), (b))
#define r_min(a, b) fminf((a), (b))
#define r_isfinite(x) isfinite(x)
#define DP_ALPHA_CUT R(1e-6)
#define DP_EPS_D2 R(1e-9)
#define DP_EPS_N2 R(1e-9)
#define DP_EPS_OBB R(1e-8)
"""
    )

    return real_def + r"""
#define DP_MAX_HITS 24
#define DP_PI R(3.14159265358979323846)

// All real_t fields first (natural 8-byte alignment in FP64 & 4-byte in FP32), then ints
struct DiffPbrParams {
    real_t fx, fy, cx, cy;
    real_t min_depth, max_depth, sigma_px, z_tau;
    real_t floor_z, floor_alb0, floor_alb1, floor_alb2;
    real_t floor_rough, floor_chk_contrast, floor_chk_scale, exposure;
    real_t lc0, lc1, lc2;
    real_t asky0, asky1, asky2;
    real_t agnd0, agnd1, agnd2;
    real_t skyz0, skyz1, skyz2;
    real_t skyh0, skyh1, skyh2;
    int B, H, W, P;
    int conv, floor_on, use_tonemap, pad0;
};

struct DV3 { real_t x, y, z; };

__device__ __forceinline__ DV3 dv(real_t x, real_t y, real_t z) { DV3 r; r.x = x; r.y = y; r.z = z; return r; }
__device__ __forceinline__ DV3 operator+(DV3 a, DV3 b) { return dv(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ DV3 operator-(DV3 a, DV3 b) { return dv(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ DV3 operator*(DV3 a, real_t s) { return dv(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ DV3 operator*(real_t s, DV3 a) { return dv(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ DV3 operator*(DV3 a, DV3 b) { return dv(a.x * b.x, a.y * b.y, a.z * b.z); }
__device__ __forceinline__ real_t ddot(DV3 a, DV3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ DV3 dcross(DV3 a, DV3 b) {
    return dv(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ DV3 dload3(const real_t* p) { return dv(p[0], p[1], p[2]); }

__device__ __forceinline__ void r_atomic_add(real_t* addr, real_t val) {
    if (val != R(0.0) && r_isfinite(val)) {
        atomicAdd(addr, val);
    }
}

// ----- Smooth C-infinity scalar primitives & derivatives -----
__device__ __forceinline__ real_t sp_fwd(real_t u, real_t g, real_t& d_du) {
    real_t s = r_sqrt(u * u + g * g);
    if (u >= R(0.0)) {
        d_du = R(0.5) * (R(1.0) + u / s);
        return R(0.5) * (u + s);
    } else {
        // Rationalized form avoids catastrophic cancellation & negative sqrt in FP32
        real_t den = s - u;
        real_t g2 = g * g;
        d_du = (R(0.5) * g2) / (s * den);
        return (R(0.5) * g2) / den;
    }
}
__device__ __forceinline__ real_t sig_fwd(real_t x, real_t& ds_dx) {
    real_t xc = r_max(r_min(x, R(60.0)), R(-60.0));
    real_t s = R(1.0) / (R(1.0) + r_exp(-xc));
    ds_dx = (x > R(-60.0) && x < R(60.0)) ? (s * (R(1.0) - s)) : R(0.0);
    return s;
}
__device__ __forceinline__ real_t sclamp01_fwd(real_t x, real_t e, real_t& dy_dx) {
    real_t dlo;
    real_t lo = sp_fwd(x, e, dlo);
    real_t dhi;
    real_t hi = sp_fwd(R(1.0) - lo, e, dhi);
    dy_dx = dlo * dhi;
    return R(1.0) - hi;
}
__device__ __forceinline__ real_t sclampsym_fwd(real_t x, real_t lim, real_t e, real_t& dy_dx) {
    // Smooth clamp to [-lim, +lim]
    real_t d1;
    real_t t1 = sp_fwd(x + lim, e, d1) - lim;
    real_t d2;
    real_t t2 = lim - sp_fwd(lim - t1, e, d2);
    dy_dx = d1 * d2;
    return t2;
}
__device__ __forceinline__ DV3 v3_norm_fwd(DV3 a, real_t eps2, real_t& inv_l) {
    real_t l = r_sqrt(ddot(a, a) + eps2);
    inv_l = R(1.0) / l;
    return a * inv_l;
}
__device__ __forceinline__ DV3 v3_norm_bwd(DV3 out, real_t inv_l, DV3 bar_out) {
    real_t d = ddot(bar_out, out);
    return (bar_out - out * d) * inv_l;
}

// ----- Quaternion helpers (xyzw) with exact reverse-mode VJPs -----
__device__ __forceinline__ void dq_unit4(const real_t qin[4], real_t qout[4], real_t& inv_n) {
    real_t n2 = qin[0] * qin[0] + qin[1] * qin[1] + qin[2] * qin[2] + qin[3] * qin[3];
    if (n2 > R(1e-24) && r_isfinite(n2)) {
        inv_n = R(1.0) / r_sqrt(n2);
        qout[0] = qin[0] * inv_n; qout[1] = qin[1] * inv_n;
        qout[2] = qin[2] * inv_n; qout[3] = qin[3] * inv_n;
    } else {
        inv_n = R(0.0);
        qout[0] = R(0.0); qout[1] = R(0.0); qout[2] = R(0.0); qout[3] = R(1.0);
    }
}
__device__ __forceinline__ void dq_unit4_bwd(
    const real_t qout[4], real_t inv_n, const real_t bar_qout[4], real_t bar_qin[4]
) {
    real_t d = bar_qout[0] * qout[0] + bar_qout[1] * qout[1] + bar_qout[2] * qout[2] + bar_qout[3] * qout[3];
    bar_qin[0] += (bar_qout[0] - qout[0] * d) * inv_n;
    bar_qin[1] += (bar_qout[1] - qout[1] * d) * inv_n;
    bar_qin[2] += (bar_qout[2] - qout[2] * d) * inv_n;
    bar_qin[3] += (bar_qout[3] - qout[3] * d) * inv_n;
}
__device__ __forceinline__ void dq_mul(const real_t a[4], const real_t b[4], real_t o[4]) {
    o[0] = a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1];
    o[1] = a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0];
    o[2] = a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3];
    o[3] = a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2];
}
__device__ __forceinline__ void dq_mul_bwd_a(const real_t b[4], const real_t bar_o[4], real_t bar_a[4]) {
    bar_a[0] +=  bar_o[0] * b[3] - bar_o[1] * b[2] + bar_o[2] * b[1] - bar_o[3] * b[0];
    bar_a[1] +=  bar_o[0] * b[2] + bar_o[1] * b[3] - bar_o[2] * b[0] - bar_o[3] * b[1];
    bar_a[2] += -bar_o[0] * b[1] + bar_o[1] * b[0] + bar_o[2] * b[3] - bar_o[3] * b[2];
    bar_a[3] +=  bar_o[0] * b[0] + bar_o[1] * b[1] + bar_o[2] * b[2] + bar_o[3] * b[3];
}
__device__ __forceinline__ DV3 dq_rot(const real_t q[4], DV3 v) {
    DV3 u = dv(q[0], q[1], q[2]);
    DV3 t = dcross(u, v) * R(2.0);
    return v + t * q[3] + dcross(u, t);
}
__device__ __forceinline__ void dq_rot_bwd_q(const real_t q[4], DV3 v, DV3 bar_out, real_t bar_q[4]) {
    DV3 u = dv(q[0], q[1], q[2]);
    DV3 t = dcross(u, v) * R(2.0);
    bar_q[3] += ddot(bar_out, t);
    DV3 bar_t = bar_out * q[3] + dcross(bar_out, u);
    DV3 bar_u = dcross(t, bar_out) + dcross(v, bar_t) * R(2.0);
    bar_q[0] += bar_u.x;
    bar_q[1] += bar_u.y;
    bar_q[2] += bar_u.z;
}

// ----- Camera ray generation -----
__device__ __forceinline__ DV3 dp_cam_dir(
    const DiffPbrParams& P, const real_t q[4], real_t px, real_t py, real_t& cos_theta
) {
    real_t xn = (px - P.cx) / P.fx;
    real_t yn = (py - P.cy) / P.fy;
    DV3 lv;
    if (P.conv == 0) lv = dv(R(1.0), -xn, -yn);
    else if (P.conv == 1) lv = dv(xn, yn, R(1.0));
    else lv = dv(xn, -yn, R(-1.0));
    real_t ln = r_sqrt(ddot(lv, lv));
    cos_theta = R(1.0) / ln;
    DV3 dw = dq_rot(q, lv * cos_theta);
    real_t inv_d;
    return v3_norm_fwd(dw, R(0.0), inv_d);
}

// ----- Tone mapping (smooth ACES filmic) -----
__device__ __forceinline__ real_t dp_aces1_fwd(real_t x, real_t& dy_dx) {
    real_t dxp;
    real_t xp = sp_fwd(x, R(1e-4), dxp);
    real_t num = xp * (R(2.51) * xp + R(0.03));
    real_t den = xp * (R(2.43) * xp + R(0.59)) + R(0.14);
    real_t dnum = R(5.02) * xp + R(0.03);
    real_t dden = R(4.86) * xp + R(0.59);
    real_t y = num / den;
    real_t dy_dxp = (dnum * den - num * dden) / (den * den);
    dy_dx = dy_dxp * dxp;
    return y;
}

// ----- Smooth Cook-Torrance GGX PBR + Hemisphere Ambient (Fwd & Bwd) -----
__device__ __forceinline__ DV3 dp_shade_fwd(
    const DiffPbrParams& P, DV3 n, DV3 v, DV3 L, DV3 alb, real_t met, real_t rough, real_t emis
) {
    real_t d_dummy;
    real_t NdL_raw = ddot(n, L);
    real_t NdL = sp_fwd(NdL_raw, R(0.015), d_dummy);
    real_t NdV_raw = ddot(n, v);
    real_t NdV = sp_fwd(NdV_raw, R(0.02), d_dummy) + R(1e-3);

    real_t inv_h;
    DV3 H = v3_norm_fwd(v + L, R(1e-12), inv_h);
    real_t NdH = sp_fwd(ddot(n, H), R(0.01), d_dummy);
    real_t VdH = ddot(v, H);
    real_t fr = sp_fwd(R(1.0) - VdH, R(1e-3), d_dummy);
    real_t fr2 = fr * fr;
    real_t fr5 = fr2 * fr2 * fr;

    real_t a = r_max(rough * rough, R(0.0025));
    real_t a2 = a * a;
    real_t dd = NdH * NdH * (a2 - R(1.0)) + R(1.0);
    real_t D = a2 / (DP_PI * dd * dd);
    real_t k = (rough + R(1.0)) * (rough + R(1.0)) * R(0.125);
    real_t g_l = NdL * (R(1.0) - k) + k;
    real_t g_v = NdV * (R(1.0) - k) + k;
    real_t spec_c = (D * NdL) / (R(4.0) * g_l * g_v);

    DV3 f0 = dv(R(0.04), R(0.04), R(0.04)) * (R(1.0) - met) + alb * met;
    DV3 one = dv(R(1.0), R(1.0), R(1.0));
    DV3 F = f0 + (one - f0) * fr5;
    DV3 kd = (one - F) * (R(1.0) - met);
    DV3 diff = kd * alb * (NdL / DP_PI);
    DV3 spec = F * spec_c;
    DV3 lc = dv(P.lc0, P.lc1, P.lc2);
    DV3 direct = (diff + spec) * lc;

    DV3 asky = dv(P.asky0, P.asky1, P.asky2);
    DV3 agnd = dv(P.agnd0, P.agnd1, P.agnd2);
    real_t hz = R(0.5) + R(0.5) * n.z;
    DV3 irr = agnd + (asky - agnd) * hz;
    DV3 amb = alb * irr * (R(1.0) - R(0.5) * met) + alb * emis;
    return direct + amb;
}

__device__ __forceinline__ void dp_shade_bwd(
    const DiffPbrParams& P, DV3 n, DV3 v, DV3 L, DV3 alb, real_t met, real_t rough, real_t emis,
    DV3 bar_col,
    DV3& bar_n, DV3& bar_alb, DV3& bar_L
) {
    // Recompute forward intermediates
    real_t dNdL, dNdV, dNdH, dfr;
    real_t NdL = sp_fwd(ddot(n, L), R(0.015), dNdL);
    real_t NdV = sp_fwd(ddot(n, v), R(0.02), dNdV) + R(1e-3);

    real_t inv_h;
    DV3 H = v3_norm_fwd(v + L, R(1e-12), inv_h);
    real_t NdH = sp_fwd(ddot(n, H), R(0.01), dNdH);
    real_t VdH = ddot(v, H);
    real_t fr = sp_fwd(R(1.0) - VdH, R(1e-3), dfr);
    real_t fr2 = fr * fr;
    real_t fr4 = fr2 * fr2;
    real_t fr5 = fr4 * fr;

    real_t a = r_max(rough * rough, R(0.0025));
    real_t a2 = a * a;
    real_t dd = NdH * NdH * (a2 - R(1.0)) + R(1.0);
    real_t D = a2 / (DP_PI * dd * dd);
    real_t k = (rough + R(1.0)) * (rough + R(1.0)) * R(0.125);
    real_t g_l = NdL * (R(1.0) - k) + k;
    real_t g_v = NdV * (R(1.0) - k) + k;
    real_t inv_4glgv = R(1.0) / (R(4.0) * g_l * g_v);
    real_t spec_c = D * NdL * inv_4glgv;

    DV3 f0 = dv(R(0.04), R(0.04), R(0.04)) * (R(1.0) - met) + alb * met;
    DV3 one = dv(R(1.0), R(1.0), R(1.0));
    DV3 F = f0 + (one - f0) * fr5;
    DV3 kd = (one - F) * (R(1.0) - met);
    DV3 lc = dv(P.lc0, P.lc1, P.lc2);

    DV3 asky = dv(P.asky0, P.asky1, P.asky2);
    DV3 agnd = dv(P.agnd0, P.agnd1, P.agnd2);
    real_t hz = R(0.5) + R(0.5) * n.z;
    DV3 irr = agnd + (asky - agnd) * hz;

    // 1. Ambient + emissive backward
    real_t amb_m = R(1.0) - R(0.5) * met;
    bar_alb = bar_alb + bar_col * (irr * amb_m + dv(emis, emis, emis));
    DV3 bar_irr = bar_col * alb * amb_m;
    bar_n.z += ddot(bar_irr, asky - agnd) * R(0.5);

    // 2. Direct BRDF backward
    DV3 bar_brdf = bar_col * lc;
    DV3 bar_diff = bar_brdf;
    DV3 bar_spec = bar_brdf;

    // diff = kd * alb * (NdL / pi)
    real_t inv_pi = R(1.0) / DP_PI;
    DV3 bar_kd = bar_diff * alb * (NdL * inv_pi);
    bar_alb = bar_alb + bar_diff * kd * (NdL * inv_pi);
    real_t bar_NdL = ddot(bar_diff, kd * alb) * inv_pi;

    // spec = F * spec_c
    DV3 bar_F = bar_spec * spec_c - bar_kd * (R(1.0) - met);
    real_t bar_spec_c = ddot(bar_spec, F);

    // F = f0 + (1 - f0) * fr5
    DV3 bar_f0 = bar_F * (R(1.0) - fr5);
    real_t bar_fr5 = ddot(bar_F, one - f0);
    bar_alb = bar_alb + bar_f0 * met;

    // fr5 -> fr -> VdH -> H
    real_t bar_fr = bar_fr5 * R(5.0) * fr4;
    real_t bar_VdH = -bar_fr * dfr;

    // spec_c = D * NdL / (4 * g_l * g_v)
    real_t bar_D = bar_spec_c * (NdL * inv_4glgv);
    bar_NdL += bar_spec_c * (D * inv_4glgv) - bar_spec_c * (spec_c / g_l) * (R(1.0) - k);
    real_t bar_NdV = -bar_spec_c * (spec_c / g_v) * (R(1.0) - k);

    // D = a2 / (pi * dd^2) -> dd -> NdH
    real_t bar_dd = -R(2.0) * D / dd * bar_D;
    real_t bar_NdH = bar_dd * R(2.0) * NdH * (a2 - R(1.0));

    // Dot products & H normalization
    real_t bar_n_dot_H = bar_NdH * dNdH;
    DV3 bar_H = n * bar_n_dot_H + v * bar_VdH;
    DV3 bar_vL = v3_norm_bwd(H, inv_h, bar_H);
    bar_L = bar_L + bar_vL;

    real_t bar_n_dot_L = bar_NdL * dNdL;
    real_t bar_n_dot_V = bar_NdV * dNdV;
    bar_n = bar_n + L * bar_n_dot_L + v * bar_n_dot_V + H * bar_n_dot_H;
    bar_L = bar_L + n * bar_n_dot_L;
}

// ----- Smooth background (floor plane + sky gradient) -----
__device__ __forceinline__ void dp_background_fwd(
    const DiffPbrParams& P, DV3 o, DV3 d, real_t cos_theta, DV3 L,
    DV3& col_bg, real_t& z_bg, bool& hit_floor
) {
    hit_floor = false;
    if (P.floor_on != 0 && d.z < R(-1e-6)) {
        real_t tf = (P.floor_z - o.z) / d.z;
        real_t zf = tf * cos_theta;
        if (zf >= P.min_depth && zf <= P.max_depth) {
            hit_floor = true;
            z_bg = zf;
            DV3 pf = o + d * tf;
            real_t chk = r_cos(pf.x * P.floor_chk_scale * DP_PI) * r_cos(pf.y * P.floor_chk_scale * DP_PI);
            real_t tone = R(1.0) + P.floor_chk_contrast * chk;
            DV3 falb = dv(P.floor_alb0 * tone, P.floor_alb1 * tone, P.floor_alb2 * tone);
            col_bg = dp_shade_fwd(P, dv(R(0.0), R(0.0), R(1.0)), d * R(-1.0), L, falb, R(0.0), P.floor_rough, R(0.0));
            return;
        }
    }
    z_bg = P.max_depth;
    DV3 zen = dv(P.skyz0, P.skyz1, P.skyz2);
    DV3 hor = dv(P.skyh0, P.skyh1, P.skyh2);
    real_t tz = r_max(r_min(d.z, R(1.0)), R(0.0));
    real_t k = r_sqrt(tz);
    col_bg = hor + (zen - hor) * k;
}

__device__ __forceinline__ void dp_background_bwd(
    const DiffPbrParams& P, DV3 o, DV3 d, real_t cos_theta, DV3 L,
    DV3 bar_col_bg, DV3& bar_L
) {
    if (P.floor_on != 0 && d.z < R(-1e-6)) {
        real_t tf = (P.floor_z - o.z) / d.z;
        real_t zf = tf * cos_theta;
        if (zf >= P.min_depth && zf <= P.max_depth) {
            DV3 pf = o + d * tf;
            real_t chk = r_cos(pf.x * P.floor_chk_scale * DP_PI) * r_cos(pf.y * P.floor_chk_scale * DP_PI);
            real_t tone = R(1.0) + P.floor_chk_contrast * chk;
            DV3 falb = dv(P.floor_alb0 * tone, P.floor_alb1 * tone, P.floor_alb2 * tone);
            DV3 bn = dv(R(0.0), R(0.0), R(0.0));
            DV3 ba = dv(R(0.0), R(0.0), R(0.0));
            dp_shade_bwd(P, dv(R(0.0), R(0.0), R(1.0)), d * R(-1.0), L, falb, R(0.0), P.floor_rough, R(0.0), bar_col_bg, bn, ba, bar_L);
        }
    }
}

// =========================================================================
// Smooth Analytic Primitive Evaluators (Forward + Exact Reverse-Mode VJP)
// =========================================================================
struct PrimGeom {
    real_t s_world;
    real_t tc;
    real_t t_surf;
    DV3 n;
};

// ----- Type 0: Sphere -----
__device__ __forceinline__ void dp_sphere_fwd(const real_t* w, DV3 o, DV3 d, PrimGeom& g) {
    DV3 c = dload3(w);
    real_t r = w[15];
    DV3 co = c - o;
    real_t tc = ddot(co, d);
    DV3 delta = d * tc - co;
    real_t dp2 = ddot(delta, delta);
    real_t dperp = r_sqrt(dp2 + DP_EPS_D2);
    real_t gamma = (R(0.05) * r) * (R(0.05) * r) + DP_EPS_D2;
    real_t d_dummy;
    real_t sp = sp_fwd(r * r - dp2, gamma, d_dummy);
    real_t h = r_sqrt(sp);
    real_t inv_n;
    g.s_world = r - dperp;
    g.tc = tc;
    g.t_surf = tc - h;
    g.n = v3_norm_fwd(delta - d * h, DP_EPS_N2, inv_n);
}

__device__ __forceinline__ void dp_sphere_bwd(
    const real_t* w, DV3 o, DV3 d,
    real_t bar_sw, real_t bar_tc_in, real_t bar_tsurf, DV3 bar_n,
    real_t bar_w[16]
) {
    DV3 c = dload3(w);
    real_t r = w[15];
    DV3 co = c - o;
    real_t tc = ddot(co, d);
    DV3 delta = d * tc - co;
    real_t dp2 = ddot(delta, delta);
    real_t dperp = r_sqrt(dp2 + DP_EPS_D2);
    real_t gamma = (R(0.05) * r) * (R(0.05) * r) + DP_EPS_D2;
    real_t dsp;
    real_t sp = sp_fwd(r * r - dp2, gamma, dsp);
    real_t h = r_sqrt(sp);
    real_t inv_n;
    DV3 n = v3_norm_fwd(delta - d * h, DP_EPS_N2, inv_n);

    DV3 bar_vn = v3_norm_bwd(n, inv_n, bar_n);
    DV3 bar_delta = bar_vn;
    real_t bar_h = -ddot(bar_vn, d) - bar_tsurf;
    real_t bar_tc = bar_tc_in + bar_tsurf;

    real_t bar_sp = bar_h / (R(2.0) * h);
    real_t bar_dp2 = -bar_sp * dsp - bar_sw / (R(2.0) * dperp);
    bar_delta = bar_delta + delta * (R(2.0) * bar_dp2);

    bar_tc += ddot(bar_delta, d);
    DV3 bar_co = d * bar_tc - bar_delta;
    bar_w[0] += bar_co.x;
    bar_w[1] += bar_co.y;
    bar_w[2] += bar_co.z;
}

// ----- Type 1: Capsule -----
__device__ __forceinline__ void dp_capsule_fwd(const real_t* w, DV3 o, DV3 d, PrimGeom& g) {
    DV3 a = dload3(w), b = dload3(w + 3);
    real_t r = w[15];
    real_t gamma = (R(0.05) * r) * (R(0.05) * r) + DP_EPS_D2;
    DV3 v = b - a;
    real_t L2 = ddot(v, v) + R(1e-12);
    DV3 oa = o - a;
    real_t B = ddot(d, v);
    real_t D = ddot(d, oa);
    real_t E = ddot(v, oa);
    real_t qa = L2 - B * B;
    real_t qa_s = qa + R(1e-5) * L2;

    // 1. Exact smooth closest segment parameter u0 -> exact silhouette distance s_world
    real_t u_line = (E - B * D) / qa_s;
    real_t d_dummy;
    real_t u0 = sclamp01_fwd(u_line, R(1e-4), d_dummy);
    DV3 c0 = a + v * u0;
    real_t tc0 = ddot(c0 - o, d);
    DV3 delta0 = (o + d * tc0) - c0;
    real_t dp0 = r_sqrt(ddot(delta0, delta0) + DP_EPS_D2);
    g.s_world = r - dp0;
    g.tc = tc0;

    // 2. Smooth front hit depth from cylinder barrel + two endcaps
    DV3 c_line = a + v * u_line;
    real_t t_line = ddot(c_line - o, d);
    DV3 dl_vec = (o + d * t_line) - c_line;
    real_t dl2 = ddot(dl_vec, dl_vec);
    real_t sp_c = sp_fwd(r * r - dl2, gamma, d_dummy);
    real_t h_cyl = r_sqrt(sp_c * (L2 / qa_s));
    real_t t_cyl = t_line - h_cyl;
    real_t u_cyl = ddot((o + d * t_cyl) - a, v) / L2;

    // Endcap a
    real_t ta_c = ddot(a - o, d);
    DV3 da_vec = (o + d * ta_c) - a;
    real_t ta = ta_c - r_sqrt(sp_fwd(r * r - ddot(da_vec, da_vec), gamma, d_dummy));
    // Endcap b
    real_t tb_c = ddot(b - o, d);
    DV3 db_vec = (o + d * tb_c) - b;
    real_t tb = tb_c - r_sqrt(sp_fwd(r * r - ddot(db_vec, db_vec), gamma, d_dummy));

    real_t g_a = sig_fwd(-u_cyl / R(0.025), d_dummy);
    real_t g_b = sig_fwd((u_cyl - R(1.0)) / R(0.025), d_dummy);
    real_t g_bar = (R(1.0) - g_a) * (R(1.0) - g_b);
    real_t g_sum = g_bar + g_a + g_b;
    real_t t_surf = (g_bar * t_cyl + g_a * ta + g_b * tb) / g_sum;

    // 3. Smooth outward normal at p_surf
    DV3 p_surf = o + d * t_surf;
    real_t u_n = sclamp01_fwd(ddot(p_surf - a, v) / L2, R(1e-4), d_dummy);
    DV3 c_n = a + v * u_n;
    real_t inv_n;
    g.t_surf = t_surf;
    g.n = v3_norm_fwd(p_surf - c_n, DP_EPS_N2, inv_n);
}

__device__ __forceinline__ void dp_capsule_bwd(
    const real_t* w, DV3 o, DV3 d,
    real_t bar_sw, real_t bar_tc_in, real_t bar_tsurf_in, DV3 bar_n,
    real_t bar_w[16]
) {
    DV3 a = dload3(w), b = dload3(w + 3);
    real_t r = w[15];
    real_t gamma = (R(0.05) * r) * (R(0.05) * r) + DP_EPS_D2;
    DV3 v = b - a;
    real_t L2 = ddot(v, v) + R(1e-12);
    DV3 oa = o - a;
    real_t B = ddot(d, v);
    real_t D = ddot(d, oa);
    real_t E = ddot(v, oa);
    real_t qa = L2 - B * B;
    real_t qa_s = qa + R(1e-5) * L2;

    real_t u_line = (E - B * D) / qa_s;
    real_t du0;
    real_t u0 = sclamp01_fwd(u_line, R(1e-4), du0);
    DV3 c0 = a + v * u0;
    real_t tc0 = ddot(c0 - o, d);
    DV3 delta0 = (o + d * tc0) - c0;
    real_t dp0 = r_sqrt(ddot(delta0, delta0) + DP_EPS_D2);

    DV3 c_line = a + v * u_line;
    real_t t_line = ddot(c_line - o, d);
    DV3 dl_vec = (o + d * t_line) - c_line;
    real_t dl2 = ddot(dl_vec, dl_vec);
    real_t dsp_c;
    real_t sp_c = sp_fwd(r * r - dl2, gamma, dsp_c);
    real_t ratio_L = L2 / qa_s;
    real_t h_cyl = r_sqrt(sp_c * ratio_L);
    real_t t_cyl = t_line - h_cyl;
    DV3 pcyl = (o + d * t_cyl) - a;
    real_t u_cyl = ddot(pcyl, v) / L2;

    real_t ta_c = ddot(a - o, d);
    DV3 da_vec = (o + d * ta_c) - a;
    real_t dsp_a;
    real_t sp_a = sp_fwd(r * r - ddot(da_vec, da_vec), gamma, dsp_a);
    real_t ha = r_sqrt(sp_a);
    real_t ta = ta_c - ha;

    real_t tb_c = ddot(b - o, d);
    DV3 db_vec = (o + d * tb_c) - b;
    real_t dsp_b;
    real_t sp_b = sp_fwd(r * r - ddot(db_vec, db_vec), gamma, dsp_b);
    real_t hb = r_sqrt(sp_b);
    real_t tb = tb_c - hb;

    real_t dga, dgb;
    real_t g_a = sig_fwd(-u_cyl / R(0.025), dga);
    real_t g_b = sig_fwd((u_cyl - R(1.0)) / R(0.025), dgb);
    real_t g_bar = (R(1.0) - g_a) * (R(1.0) - g_b);
    real_t g_sum = g_bar + g_a + g_b;
    real_t t_surf = (g_bar * t_cyl + g_a * ta + g_b * tb) / g_sum;

    DV3 p_surf = o + d * t_surf;
    real_t u_n_raw = ddot(p_surf - a, v) / L2;
    real_t dun;
    real_t u_n = sclamp01_fwd(u_n_raw, R(1e-4), dun);
    DV3 c_n = a + v * u_n;
    real_t inv_n;
    DV3 n = v3_norm_fwd(p_surf - c_n, DP_EPS_N2, inv_n);

    // Accumulators w.r.t. (a, v, L2, B, D, E, qa_s, u_line)
    DV3 bar_a = dv(R(0.0), R(0.0), R(0.0));
    DV3 bar_b = dv(R(0.0), R(0.0), R(0.0));
    DV3 bar_v = dv(R(0.0), R(0.0), R(0.0));
    real_t bar_L2 = R(0.0);
    real_t bar_u_line = R(0.0);
    real_t bar_qa_s = R(0.0);

    // 3. Normal backward
    DV3 bar_vn = v3_norm_bwd(n, inv_n, bar_n);
    DV3 bar_psurf = bar_vn;
    DV3 bar_cn = bar_vn * R(-1.0);
    bar_a = bar_a + bar_cn;
    bar_v = bar_v + bar_cn * u_n;
    real_t bar_un = ddot(bar_cn, v);
    real_t bar_un_raw = bar_un * dun;
    bar_psurf = bar_psurf + v * (bar_un_raw / L2);
    bar_a = bar_a - v * (bar_un_raw / L2);
    bar_v = bar_v + (p_surf - a) * (bar_un_raw / L2);
    bar_L2 += -bar_un_raw * (u_n_raw / L2);

    real_t bar_tsurf = bar_tsurf_in + ddot(bar_psurf, d);

    // 2. Blend backward
    real_t inv_gs = R(1.0) / g_sum;
    real_t bar_gbar = bar_tsurf * (t_cyl - t_surf) * inv_gs;
    real_t bar_ga = bar_tsurf * (ta - t_surf) * inv_gs - bar_gbar * (R(1.0) - g_b);
    real_t bar_gb = bar_tsurf * (tb - t_surf) * inv_gs - bar_gbar * (R(1.0) - g_a);
    real_t bar_tcyl = bar_tsurf * (g_bar * inv_gs);
    real_t bar_ta = bar_tsurf * (g_a * inv_gs);
    real_t bar_tb = bar_tsurf * (g_b * inv_gs);

    real_t bar_ucyl = (-bar_ga * dga + bar_gb * dgb) / R(0.025);
    // u_cyl = dot((o + d * t_cyl) - a, v) / L2
    bar_tcyl += bar_ucyl * ddot(d, v) / L2;
    bar_a = bar_a - v * (bar_ucyl / L2);
    bar_v = bar_v + pcyl * (bar_ucyl / L2);
    bar_L2 += -bar_ucyl * (u_cyl / L2);

    // Endcap a backward
    {
        real_t bar_ha = -bar_ta;
        real_t bar_da2 = -(bar_ha / (R(2.0) * ha)) * dsp_a;
        DV3 bar_davec = da_vec * (R(2.0) * bar_da2);
        real_t bar_tac = bar_ta + ddot(bar_davec, d);
        bar_a = bar_a + d * bar_tac - bar_davec;
    }
    // Endcap b backward
    {
        real_t bar_hb = -bar_tb;
        real_t bar_db2 = -(bar_hb / (R(2.0) * hb)) * dsp_b;
        DV3 bar_dbvec = db_vec * (R(2.0) * bar_db2);
        real_t bar_tbc = bar_tb + ddot(bar_dbvec, d);
        bar_b = bar_b + d * bar_tbc - bar_dbvec;
    }
    // Barrel t_cyl = t_line - h_cyl backward
    {
        real_t bar_hcyl = -bar_tcyl;
        real_t bar_prod = bar_hcyl / (R(2.0) * h_cyl);
        real_t bar_spc = bar_prod * ratio_L;
        real_t bar_ratioL = bar_prod * sp_c;
        bar_L2 += bar_ratioL / qa_s;
        bar_qa_s += -bar_ratioL * (L2 / (qa_s * qa_s));

        real_t bar_dl2 = -bar_spc * dsp_c;
        DV3 bar_dlv = dl_vec * (R(2.0) * bar_dl2);
        real_t bar_tline = bar_tcyl + ddot(bar_dlv, d);
        DV3 bar_cline = d * bar_tline - bar_dlv;
        bar_a = bar_a + bar_cline;
        bar_v = bar_v + bar_cline * u_line;
        bar_u_line += ddot(bar_cline, v);
    }

    // 1. Silhouette distance backward
    {
        real_t bar_dp0 = -bar_sw;
        DV3 bar_delta0 = delta0 * (bar_dp0 / dp0);
        real_t bar_tc0 = bar_tc_in + ddot(bar_delta0, d);
        DV3 bar_c0 = d * bar_tc0 - bar_delta0;
        bar_a = bar_a + bar_c0;
        bar_v = bar_v + bar_c0 * u0;
        bar_u_line += ddot(bar_c0, v) * du0;
    }

    // Backprop through u_line = (E - B * D) / qa_s and qa_s = L2 * (1 + 1e-5) - B^2
    real_t bar_E = bar_u_line / qa_s;
    real_t bar_B = -bar_u_line * (D / qa_s);
    real_t bar_D = -bar_u_line * (B / qa_s);
    bar_qa_s += -bar_u_line * (u_line / qa_s);

    bar_L2 += bar_qa_s * (R(1.0) + R(1e-5));
    bar_B += -R(2.0) * B * bar_qa_s;

    // E = dot(v, oa), D = dot(d, oa), B = dot(d, v), L2 = dot(v, v) + 1e-12
    bar_v = bar_v + oa * bar_E + d * bar_B + v * (R(2.0) * bar_L2);
    DV3 bar_oa = v * bar_E + d * bar_D;
    bar_a = bar_a - bar_oa - bar_v;
    bar_b = bar_b + bar_v;

    bar_w[0] += bar_a.x; bar_w[1] += bar_a.y; bar_w[2] += bar_a.z;
    bar_w[3] += bar_b.x; bar_w[4] += bar_b.y; bar_w[5] += bar_b.z;
}

// ----- Type 2: Oriented Box (OBB) -----
__device__ __forceinline__ real_t dp_smin3(real_t a, real_t b, real_t c, real_t tau, real_t w[3]) {
    real_t m = r_min(a, r_min(b, c));
    real_t e0 = r_exp(-(a - m) / tau);
    real_t e1 = r_exp(-(b - m) / tau);
    real_t e2 = r_exp(-(c - m) / tau);
    real_t s = e0 + e1 + e2;
    w[0] = e0 / s; w[1] = e1 / s; w[2] = e2 / s;
    return m - tau * r_log(s);
}
__device__ __forceinline__ real_t dp_smax3(real_t a, real_t b, real_t c, real_t tau, real_t w[3]) {
    real_t m = r_max(a, r_max(b, c));
    real_t e0 = r_exp((a - m) / tau);
    real_t e1 = r_exp((b - m) / tau);
    real_t e2 = r_exp((c - m) / tau);
    real_t s = e0 + e1 + e2;
    w[0] = e0 / s; w[1] = e1 / s; w[2] = e2 / s;
    return m + tau * r_log(s);
}

__device__ __forceinline__ void dp_obb_fwd(const real_t* w, DV3 o, DV3 d, PrimGeom& g) {
    DV3 c = dload3(w), u = dload3(w + 3), v = dload3(w + 6), ww = dload3(w + 9);
    real_t h[3] = {w[12], w[13], w[14]};
    real_t min_h = r_min(h[0], r_min(h[1], h[2]));
    real_t R_box = r_sqrt(h[0] * h[0] + h[1] * h[1] + h[2] * h[2]);
    real_t R_lim = R(2.0) * R_box;

    DV3 oc = o - c;
    real_t oL[3] = {ddot(oc, u), ddot(oc, v), ddot(oc, ww)};
    real_t dL[3] = {ddot(d, u), ddot(d, v), ddot(d, ww)};
    real_t tc = -(oL[0] * dL[0] + oL[1] * dL[1] + oL[2] * dL[2]);
    real_t pc[3] = {oL[0] + tc * dL[0], oL[1] + tc * dL[1], oL[2] + tc * dL[2]};

    // 1. Exact smooth projected-zonotope silhouette signed distance
    real_t sk[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int ia = (k + 1) % 3;
        int ib = (k + 2) % 3;
        real_t nk = r_sqrt(dL[ia] * dL[ia] + dL[ib] * dL[ib] + DP_EPS_OBB);
        real_t inv_nk = R(1.0) / nk;
        real_t da = r_sqrt(dL[ia] * dL[ia] + DP_EPS_OBB);
        real_t db = r_sqrt(dL[ib] * dL[ib] + DP_EPS_OBB);
        real_t Wk = (h[ia] * db + h[ib] * da) * inv_nk;
        real_t uk = (dL[ib] * oL[ia] - dL[ia] * oL[ib]) * inv_nk;
        sk[k] = Wk - r_sqrt(uk * uk + DP_EPS_D2);
    }
    real_t sw_w[3];
    real_t tau_s = R(0.015) * min_h + R(1e-6);
    g.s_world = dp_smin3(sk[0], sk[1], sk[2], tau_s, sw_w);
    g.tc = tc;

    // 2. Smooth parallel-safe slab intersection depth
    real_t eps_d = R(1e-4);
    real_t den_eps = (eps_d * eps_d) / (R(4.0) * R_box * R_box + R(1e-12));
    real_t ce = R(0.02) * R_box + R(1e-6);
    real_t dt_in[3], dt_out[3];
    real_t d_dummy;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        real_t abs_di = r_sqrt(dL[i] * dL[i] + eps_d * eps_d);
        real_t den_i = dL[i] * dL[i] + den_eps;
        real_t raw_in = (-pc[i] * dL[i] - h[i] * abs_di) / den_i;
        real_t raw_out = (-pc[i] * dL[i] + h[i] * abs_di) / den_i;
        dt_in[i] = sclampsym_fwd(raw_in, R_lim, ce, d_dummy);
        dt_out[i] = sclampsym_fwd(raw_out, R_lim, ce, d_dummy);
    }
    real_t wi_w[3], wo_w[3];
    real_t beta_t = R(0.015) * min_h + R(1e-6);
    real_t dt_enter = dp_smax3(dt_in[0], dt_in[1], dt_in[2], beta_t, wi_w);
    real_t dt_exit = dp_smin3(dt_out[0], dt_out[1], dt_out[2], beta_t, wo_w);
    real_t dt_mid = R(0.5) * (dt_enter + dt_exit);
    real_t dt_half = R(0.5) * (dt_exit - dt_enter);
    real_t gamma_t = R(0.02) * min_h + R(1e-6);
    real_t t_surf = tc + dt_mid - sp_fwd(dt_half, gamma_t, d_dummy);
    g.t_surf = t_surf;

    // 3. Smooth outward face normal at pL = oL + t_surf * dL
    real_t pL[3] = {oL[0] + t_surf * dL[0], oL[1] + t_surf * dL[1], oL[2] + t_surf * dL[2]};
    real_t beta_n = R(0.025) * min_h + R(1e-6);
    real_t ap[3], qn[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        ap[i] = r_sqrt(pL[i] * pL[i] + DP_EPS_OBB);
        qn[i] = (ap[i] - h[i]) / beta_n;
    }
    real_t qm = r_max(qn[0], r_max(qn[1], qn[2]));
    real_t en0 = r_exp(qn[0] - qm), en1 = r_exp(qn[1] - qm), en2 = r_exp(qn[2] - qm);
    real_t es = en0 + en1 + en2;
    real_t wn[3] = {en0 / es, en1 / es, en2 / es};
    DV3 nL_raw = dv(wn[0] * (pL[0] / ap[0]), wn[1] * (pL[1] / ap[1]), wn[2] * (pL[2] / ap[2]));
    real_t inv_n;
    DV3 nL = v3_norm_fwd(nL_raw, DP_EPS_N2, inv_n);
    g.n = u * nL.x + v * nL.y + ww * nL.z;
}

__device__ __forceinline__ void dp_obb_bwd(
    const real_t* w, DV3 o, DV3 d,
    real_t bar_sw, real_t bar_tc_in, real_t bar_tsurf_in, DV3 bar_n,
    real_t bar_w[16]
) {
    DV3 c = dload3(w), u = dload3(w + 3), v = dload3(w + 6), ww = dload3(w + 9);
    real_t h[3] = {w[12], w[13], w[14]};
    real_t min_h = r_min(h[0], r_min(h[1], h[2]));
    real_t R_box = r_sqrt(h[0] * h[0] + h[1] * h[1] + h[2] * h[2]);
    real_t R_lim = R(2.0) * R_box;

    DV3 oc = o - c;
    real_t oL[3] = {ddot(oc, u), ddot(oc, v), ddot(oc, ww)};
    real_t dL[3] = {ddot(d, u), ddot(d, v), ddot(d, ww)};
    real_t tc = -(oL[0] * dL[0] + oL[1] * dL[1] + oL[2] * dL[2]);
    real_t pc[3] = {oL[0] + tc * dL[0], oL[1] + tc * dL[1], oL[2] + tc * dL[2]};

    // Forward intermediates
    real_t sk[3], nk_a[3], da_a[3], db_a[3], Wk_a[3], uk_a[3], auk_a[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int ia = (k + 1) % 3, ib = (k + 2) % 3;
        nk_a[k] = r_sqrt(dL[ia] * dL[ia] + dL[ib] * dL[ib] + DP_EPS_OBB);
        real_t inv_nk = R(1.0) / nk_a[k];
        da_a[k] = r_sqrt(dL[ia] * dL[ia] + DP_EPS_OBB);
        db_a[k] = r_sqrt(dL[ib] * dL[ib] + DP_EPS_OBB);
        Wk_a[k] = (h[ia] * db_a[k] + h[ib] * da_a[k]) * inv_nk;
        uk_a[k] = (dL[ib] * oL[ia] - dL[ia] * oL[ib]) * inv_nk;
        auk_a[k] = r_sqrt(uk_a[k] * uk_a[k] + DP_EPS_D2);
        sk[k] = Wk_a[k] - auk_a[k];
    }
    real_t sw_w[3];
    real_t tau_s = R(0.015) * min_h + R(1e-6);
    (void)dp_smin3(sk[0], sk[1], sk[2], tau_s, sw_w);

    real_t eps_d = R(1e-4);
    real_t den_eps = (eps_d * eps_d) / (R(4.0) * R_box * R_box + R(1e-12));
    real_t ce = R(0.02) * R_box + R(1e-6);
    real_t abs_d[3], den_a[3], raw_in[3], raw_out[3], dt_in[3], dt_out[3], dci[3], dco[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        abs_d[i] = r_sqrt(dL[i] * dL[i] + eps_d * eps_d);
        den_a[i] = dL[i] * dL[i] + den_eps;
        raw_in[i] = (-pc[i] * dL[i] - h[i] * abs_d[i]) / den_a[i];
        raw_out[i] = (-pc[i] * dL[i] + h[i] * abs_d[i]) / den_a[i];
        dt_in[i] = sclampsym_fwd(raw_in[i], R_lim, ce, dci[i]);
        dt_out[i] = sclampsym_fwd(raw_out[i], R_lim, ce, dco[i]);
    }
    real_t wi_w[3], wo_w[3];
    real_t beta_t = R(0.015) * min_h + R(1e-6);
    real_t dt_enter = dp_smax3(dt_in[0], dt_in[1], dt_in[2], beta_t, wi_w);
    real_t dt_exit = dp_smin3(dt_out[0], dt_out[1], dt_out[2], beta_t, wo_w);
    real_t dt_mid = R(0.5) * (dt_enter + dt_exit);
    real_t dt_half = R(0.5) * (dt_exit - dt_enter);
    real_t gamma_t = R(0.02) * min_h + R(1e-6);
    real_t dsp_h;
    real_t t_surf = tc + dt_mid - sp_fwd(dt_half, gamma_t, dsp_h);

    real_t pL[3] = {oL[0] + t_surf * dL[0], oL[1] + t_surf * dL[1], oL[2] + t_surf * dL[2]};
    real_t beta_n = R(0.025) * min_h + R(1e-6);
    real_t ap[3], qn[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        ap[i] = r_sqrt(pL[i] * pL[i] + DP_EPS_OBB);
        qn[i] = (ap[i] - h[i]) / beta_n;
    }
    real_t qm = r_max(qn[0], r_max(qn[1], qn[2]));
    real_t en0 = r_exp(qn[0] - qm), en1 = r_exp(qn[1] - qm), en2 = r_exp(qn[2] - qm);
    real_t es = en0 + en1 + en2;
    real_t wn[3] = {en0 / es, en1 / es, en2 / es};
    DV3 nL_raw = dv(wn[0] * (pL[0] / ap[0]), wn[1] * (pL[1] / ap[1]), wn[2] * (pL[2] / ap[2]));
    real_t inv_n;
    DV3 nL = v3_norm_fwd(nL_raw, DP_EPS_N2, inv_n);

    // Backward accumulators
    real_t bar_oL[3] = {R(0.0), R(0.0), R(0.0)};
    real_t bar_dL[3] = {R(0.0), R(0.0), R(0.0)};
    DV3 bar_u = bar_n * nL.x;
    DV3 bar_v = bar_n * nL.y;
    DV3 bar_ww = bar_n * nL.z;

    // 3. Normal backward
    DV3 bar_nL = dv(ddot(bar_n, u), ddot(bar_n, v), ddot(bar_n, ww));
    DV3 bar_nL_raw = v3_norm_bwd(nL, inv_n, bar_nL);
    real_t bn_arr[3] = {bar_nL_raw.x, bar_nL_raw.y, bar_nL_raw.z};
    real_t bar_wn[3];
    real_t bar_pL[3] = {R(0.0), R(0.0), R(0.0)};
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        real_t sgn_i = pL[i] / ap[i];
        bar_wn[i] = bn_arr[i] * sgn_i;
        // d(p / sqrt(p^2 + eps))/dp = eps / ap^3
        bar_pL[i] += bn_arr[i] * wn[i] * (DP_EPS_OBB / (ap[i] * ap[i] * ap[i]));
    }
    real_t w_dot_bw = wn[0] * bar_wn[0] + wn[1] * bar_wn[1] + wn[2] * bar_wn[2];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        real_t bar_qi = wn[i] * (bar_wn[i] - w_dot_bw);
        bar_pL[i] += (bar_qi / beta_n) * (pL[i] / ap[i]);
    }
    real_t bar_tsurf = bar_tsurf_in;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        bar_oL[i] += bar_pL[i];
        bar_dL[i] += bar_pL[i] * t_surf;
        bar_tsurf += bar_pL[i] * dL[i];
    }

    // 2. Slab depth backward
    real_t bar_tc = bar_tc_in + bar_tsurf;
    real_t bar_dt_mid = bar_tsurf;
    real_t bar_dt_half = -bar_tsurf * dsp_h;
    real_t bar_dt_enter = R(0.5) * bar_dt_mid - R(0.5) * bar_dt_half;
    real_t bar_dt_exit = R(0.5) * bar_dt_mid + R(0.5) * bar_dt_half;

    real_t bar_pc[3] = {R(0.0), R(0.0), R(0.0)};
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        real_t bri = bar_dt_enter * wi_w[i] * dci[i];
        real_t bro = bar_dt_exit * wo_w[i] * dco[i];
        real_t inv_den = R(1.0) / den_a[i];
        real_t b_sum = bri + bro;
        real_t b_dif = bro - bri;
        bar_pc[i] += -b_sum * dL[i] * inv_den;
        bar_dL[i] += (-b_sum * pc[i] + b_dif * h[i] * (dL[i] / abs_d[i])) * inv_den;
        bar_dL[i] += -(bri * raw_in[i] + bro * raw_out[i]) * (R(2.0) * dL[i] * inv_den);
    }
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        bar_oL[i] += bar_pc[i];
        bar_dL[i] += bar_pc[i] * tc;
        bar_tc += bar_pc[i] * dL[i];
    }

    // 1. Silhouette distance backward
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int ia = (k + 1) % 3, ib = (k + 2) % 3;
        real_t b_sk = bar_sw * sw_w[k];
        real_t inv_nk = R(1.0) / nk_a[k];
        real_t b_Wk = b_sk;
        real_t b_uk = -b_sk * (uk_a[k] / auk_a[k]);

        // Wk = (h[ia]*db + h[ib]*da) / nk
        real_t b_da = b_Wk * h[ib] * inv_nk;
        real_t b_db = b_Wk * h[ia] * inv_nk;
        real_t b_nk = -b_Wk * (Wk_a[k] * inv_nk) - b_uk * (uk_a[k] * inv_nk);

        // uk = (dL[ib]*oL[ia] - dL[ia]*oL[ib]) / nk
        real_t b_num = b_uk * inv_nk;
        bar_oL[ia] += b_num * dL[ib];
        bar_oL[ib] += -b_num * dL[ia];
        bar_dL[ib] += b_num * oL[ia];
        bar_dL[ia] += -b_num * oL[ib];

        bar_dL[ia] += b_da * (dL[ia] / da_a[k]) + b_nk * (dL[ia] * inv_nk);
        bar_dL[ib] += b_db * (dL[ib] / db_a[k]) + b_nk * (dL[ib] * inv_nk);
    }

    // tc = -dot(oL, dL)
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        bar_oL[i] -= bar_tc * dL[i];
        bar_dL[i] -= bar_tc * oL[i];
    }

    // oL = R^T (o - c), dL = R^T d
    DV3 bar_oc = u * bar_oL[0] + v * bar_oL[1] + ww * bar_oL[2];
    bar_u = bar_u + oc * bar_oL[0] + d * bar_dL[0];
    bar_v = bar_v + oc * bar_oL[1] + d * bar_dL[1];
    bar_ww = bar_ww + oc * bar_oL[2] + d * bar_dL[2];

    bar_w[0] -= bar_oc.x; bar_w[1] -= bar_oc.y; bar_w[2] -= bar_oc.z;
    bar_w[3] += bar_u.x;  bar_w[4] += bar_u.y;  bar_w[5] += bar_u.z;
    bar_w[6] += bar_v.x;  bar_w[7] += bar_v.y;  bar_w[8] += bar_v.z;
    bar_w[9] += bar_ww.x; bar_w[10] += bar_ww.y; bar_w[11] += bar_ww.z;
}

__device__ __forceinline__ void dp_prim_fwd(int type, const real_t* w, DV3 o, DV3 d, PrimGeom& g) {
    if (type == 0) dp_sphere_fwd(w, o, d, g);
    else if (type == 1) dp_capsule_fwd(w, o, d, g);
    else dp_obb_fwd(w, o, d, g);
}
__device__ __forceinline__ void dp_prim_bwd(
    int type, const real_t* w, DV3 o, DV3 d,
    real_t bar_sw, real_t bar_tc, real_t bar_tsurf, DV3 bar_n,
    real_t bar_w[16]
) {
    if (type == 0) dp_sphere_bwd(w, o, d, bar_sw, bar_tc, bar_tsurf, bar_n, bar_w);
    else if (type == 1) dp_capsule_bwd(w, o, d, bar_sw, bar_tc, bar_tsurf, bar_n, bar_w);
    else dp_obb_bwd(w, o, d, bar_sw, bar_tc, bar_tsurf, bar_n, bar_w);
}

// =========================================================================
// Kernel 1 & 4: Pose -> World Primitives Forward & Reverse-Mode VJP
// =========================================================================
extern "C" __global__ void diff_pbr_xform_kernel(
    DiffPbrParams P, int D, long long sbs, long long sds, long long scs,
    const real_t* __restrict__ bx, const real_t* __restrict__ ps, real_t* __restrict__ pw
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P.B * P.P) return;
    int b = idx / P.P;
    int p = idx - b * P.P;
    const real_t* s = ps + p * 16;
    real_t* w = pw + (size_t)idx * 16;
    int type = (int)s[0];
    int bid = (int)s[1];
    long long off = (long long)b * sbs + (long long)bid * sds;
    DV3 pa = dv(bx[off], bx[off + scs], bx[off + 2 * scs]);
    real_t qraw[4] = {bx[off + 3 * scs], bx[off + 4 * scs], bx[off + 5 * scs], bx[off + 6 * scs]};
    real_t qa[4], inv_n;
    dq_unit4(qraw, qa, inv_n);

    #pragma unroll
    for (int k = 0; k < 16; ++k) w[k] = R(0.0);

    if (type == 0) {
        DV3 c = pa + dq_rot(qa, dload3(s + 2));
        w[0] = c.x; w[1] = c.y; w[2] = c.z;
        w[15] = s[12];
    } else if (type == 1) {
        DV3 a = pa + dq_rot(qa, dload3(s + 2));
        DV3 bb = pa + dq_rot(qa, dload3(s + 5));
        w[0] = a.x; w[1] = a.y; w[2] = a.z;
        w[3] = bb.x; w[4] = bb.y; w[5] = bb.z;
        w[15] = s[12];
    } else {
        DV3 c = pa + dq_rot(qa, dload3(s + 2));
        real_t ql[4] = {s[8], s[9], s[10], s[11]};
        real_t qw[4];
        dq_mul(qa, ql, qw);
        DV3 u = dq_rot(qw, dv(R(1.0), R(0.0), R(0.0)));
        DV3 v = dq_rot(qw, dv(R(0.0), R(1.0), R(0.0)));
        DV3 ww = dq_rot(qw, dv(R(0.0), R(0.0), R(1.0)));
        w[0] = c.x; w[1] = c.y; w[2] = c.z;
        w[3] = u.x; w[4] = u.y; w[5] = u.z;
        w[6] = v.x; w[7] = v.y; w[8] = v.z;
        w[9] = ww.x; w[10] = ww.y; w[11] = ww.z;
        w[12] = s[5]; w[13] = s[6]; w[14] = s[7];
    }
}

extern "C" __global__ void diff_pbr_xform_bwd_kernel(
    DiffPbrParams P, int D, long long sbs, long long sds, long long scs,
    const real_t* __restrict__ bx, const real_t* __restrict__ ps,
    const real_t* __restrict__ grad_pw, real_t* __restrict__ grad_bx
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P.B * P.P) return;
    int b = idx / P.P;
    int p = idx - b * P.P;
    const real_t* s = ps + p * 16;
    const real_t* gw = grad_pw + (size_t)idx * 16;
    int type = (int)s[0];
    int bid = (int)s[1];
    long long off = (long long)b * sbs + (long long)bid * sds;
    real_t qraw[4] = {bx[off + 3 * scs], bx[off + 4 * scs], bx[off + 5 * scs], bx[off + 6 * scs]};
    real_t qa[4], inv_n;
    dq_unit4(qraw, qa, inv_n);

    DV3 bar_pa = dv(R(0.0), R(0.0), R(0.0));
    real_t bar_qa[4] = {R(0.0), R(0.0), R(0.0), R(0.0)};

    if (type == 0) {
        DV3 gc = dload3(gw);
        bar_pa = bar_pa + gc;
        dq_rot_bwd_q(qa, dload3(s + 2), gc, bar_qa);
    } else if (type == 1) {
        DV3 ga = dload3(gw);
        DV3 gb = dload3(gw + 3);
        bar_pa = bar_pa + ga + gb;
        dq_rot_bwd_q(qa, dload3(s + 2), ga, bar_qa);
        dq_rot_bwd_q(qa, dload3(s + 5), gb, bar_qa);
    } else {
        DV3 gc = dload3(gw);
        DV3 gu = dload3(gw + 3), gv = dload3(gw + 6), gww = dload3(gw + 9);
        bar_pa = bar_pa + gc;
        dq_rot_bwd_q(qa, dload3(s + 2), gc, bar_qa);
        real_t ql[4] = {s[8], s[9], s[10], s[11]};
        real_t qw[4];
        dq_mul(qa, ql, qw);
        real_t bar_qw[4] = {R(0.0), R(0.0), R(0.0), R(0.0)};
        dq_rot_bwd_q(qw, dv(R(1.0), R(0.0), R(0.0)), gu, bar_qw);
        dq_rot_bwd_q(qw, dv(R(0.0), R(1.0), R(0.0)), gv, bar_qw);
        dq_rot_bwd_q(qw, dv(R(0.0), R(0.0), R(1.0)), gww, bar_qw);
        dq_mul_bwd_a(ql, bar_qw, bar_qa);
    }

    real_t bar_qraw[4] = {R(0.0), R(0.0), R(0.0), R(0.0)};
    dq_unit4_bwd(qa, inv_n, bar_qa, bar_qraw);

    size_t goff = ((size_t)b * D + bid) * 7;
    r_atomic_add(grad_bx + goff + 0, bar_pa.x);
    r_atomic_add(grad_bx + goff + 1, bar_pa.y);
    r_atomic_add(grad_bx + goff + 2, bar_pa.z);
    r_atomic_add(grad_bx + goff + 3, bar_qraw[0]);
    r_atomic_add(grad_bx + goff + 4, bar_qraw[1]);
    r_atomic_add(grad_bx + goff + 5, bar_qraw[2]);
    r_atomic_add(grad_bx + goff + 6, bar_qraw[3]);
}

// =========================================================================
// Kernel 2: Differentiable Forward PBR + Depth + Alpha Kernel
// =========================================================================
extern "C" __global__ void diff_pbr_fwd_kernel(
    DiffPbrParams P,
    const real_t* __restrict__ cam,
    const real_t* __restrict__ ps,
    const real_t* __restrict__ pw,
    const real_t* __restrict__ albedo,
    const real_t* __restrict__ light_dir,
    real_t* __restrict__ out_rgb,
    real_t* __restrict__ out_depth,
    real_t* __restrict__ out_alpha
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int HW = P.H * P.W;
    if (idx >= P.B * HW) return;
    int b = idx / HW;
    int rem = idx - b * HW;
    int py = rem / P.W;
    int px = rem - py * P.W;

    const real_t* cp = cam + b * 7;
    DV3 o = dload3(cp);
    real_t cq_raw[4] = {cp[3], cp[4], cp[5], cp[6]};
    real_t cq[4], inv_cq;
    dq_unit4(cq_raw, cq, inv_cq);

    real_t cos_th;
    DV3 d = dp_cam_dir(P, cq, (real_t)px + R(0.5), (real_t)py + R(0.5), cos_th);
    DV3 v = d * R(-1.0);

    real_t inv_L;
    DV3 L = v3_norm_fwd(dload3(light_dir + b * 3), R(1e-12), inv_L);

    DV3 col_bg;
    real_t z_bg;
    bool hit_floor;
    dp_background_fwd(P, o, d, cos_th, L, col_bg, z_bg, hit_floor);

    const real_t* pw_b = pw + (size_t)b * P.P * 16;
    const real_t* alb_b = albedo + (size_t)b * P.P * 3;

    int act_p[DP_MAX_HITS];
    real_t act_ah[DP_MAX_HITS];
    real_t act_z[DP_MAX_HITS];
    real_t act_c0[DP_MAX_HITS], act_c1[DP_MAX_HITS], act_c2[DP_MAX_HITS];
    int n_hits = 0;

    real_t inv_fy = R(1.0) / P.fy;
    real_t inv_sig = R(1.0) / P.sigma_px;
    real_t inv_ztau = R(1.0) / P.z_tau;
    real_t d_dummy;

    for (int p = 0; p < P.P; ++p) {
        const real_t* s = ps + p * 16;
        int type = (int)s[0];
        PrimGeom g;
        dp_prim_fwd(type, pw_b + p * 16, o, d, g);

        real_t t_ref = sp_fwd(g.tc - P.min_depth, R(0.01), d_dummy) + P.min_depth;
        real_t px_size = t_ref * inv_fy;
        real_t s_px = g.s_world / px_size;
        real_t g_near = sig_fwd((g.tc - P.min_depth) / R(0.015), d_dummy);
        real_t a_raw = sig_fwd(s_px * inv_sig, d_dummy) * g_near;
        if (a_raw <= DP_ALPHA_CUT) continue;

        real_t z_p = g.t_surf * cos_th;
        real_t f_gate = hit_floor ? sig_fwd((z_bg - z_p) * inv_ztau, d_dummy) : R(1.0);
        real_t ah = a_raw * f_gate;
        if (ah <= DP_ALPHA_CUT) continue;

        DV3 alb_p = dload3(alb_b + p * 3);
        DV3 col_p = dp_shade_fwd(P, g.n, v, L, alb_p, s[13], s[14], s[15]);

        int slot = n_hits;
        if (n_hits < DP_MAX_HITS) {
            n_hits += 1;
        } else {
            int worst = 0;
            for (int k = 1; k < DP_MAX_HITS; ++k) {
                if (act_z[k] > act_z[worst]) worst = k;
            }
            if (z_p >= act_z[worst]) continue;
            slot = worst;
        }
        act_p[slot] = p;
        act_ah[slot] = ah;
        act_z[slot] = z_p;
        act_c0[slot] = col_p.x;
        act_c1[slot] = col_p.y;
        act_c2[slot] = col_p.z;
    }

    // Order-independent smooth transmittance compositing
    real_t wt[DP_MAX_HITS];
    real_t w_bg_t = R(1.0);
    real_t W_sum = R(0.0);
    for (int k = 0; k < n_hits; ++k) {
        w_bg_t *= (R(1.0) - act_ah[k]);
        real_t Tk = R(1.0);
        for (int j = 0; j < n_hits; ++j) {
            if (j == k) continue;
            real_t skj = sig_fwd((act_z[k] - act_z[j]) * inv_ztau, d_dummy);
            Tk *= (R(1.0) - act_ah[j] * skj);
        }
        wt[k] = act_ah[k] * Tk;
        W_sum += wt[k];
    }
    W_sum += w_bg_t;
    real_t inv_W = R(1.0) / r_max(W_sum, R(1e-24));
    real_t w_bg = w_bg_t * inv_W;

    DV3 c_lin = col_bg * w_bg;
    real_t dep = z_bg * w_bg;
    for (int k = 0; k < n_hits; ++k) {
        real_t wk = wt[k] * inv_W;
        c_lin.x += wk * act_c0[k];
        c_lin.y += wk * act_c1[k];
        c_lin.z += wk * act_c2[k];
        dep += wk * act_z[k];
    }
    real_t alp = R(1.0) - w_bg;

    DV3 c_exp = c_lin * P.exposure;
    DV3 rgb;
    if (P.use_tonemap != 0) {
        rgb.x = dp_aces1_fwd(c_exp.x, d_dummy);
        rgb.y = dp_aces1_fwd(c_exp.y, d_dummy);
        rgb.z = dp_aces1_fwd(c_exp.z, d_dummy);
    } else {
        rgb = c_exp;
    }

    out_rgb[idx * 3 + 0] = rgb.x;
    out_rgb[idx * 3 + 1] = rgb.y;
    out_rgb[idx * 3 + 2] = rgb.z;
    out_depth[idx] = dep;
    out_alpha[idx] = alp;
}

// =========================================================================
// Kernel 3: Exact Analytical Reverse-Mode Pixel Backward Kernel
// =========================================================================
extern "C" __global__ void diff_pbr_bwd_kernel(
    DiffPbrParams P,
    const real_t* __restrict__ cam,
    const real_t* __restrict__ ps,
    const real_t* __restrict__ pw,
    const real_t* __restrict__ albedo,
    const real_t* __restrict__ light_dir,
    const real_t* __restrict__ grad_rgb,
    const real_t* __restrict__ grad_depth,
    const real_t* __restrict__ grad_alpha,
    real_t* __restrict__ grad_pw,
    real_t* __restrict__ grad_albedo,
    real_t* __restrict__ grad_light_dir
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int HW = P.H * P.W;
    if (idx >= P.B * HW) return;
    int b = idx / HW;
    int rem = idx - b * HW;
    int py = rem / P.W;
    int px = rem - py * P.W;

    DV3 g_rgb = (grad_rgb != nullptr)
        ? dv(grad_rgb[idx * 3 + 0], grad_rgb[idx * 3 + 1], grad_rgb[idx * 3 + 2])
        : dv(R(0.0), R(0.0), R(0.0));
    real_t g_dep = (grad_depth != nullptr) ? grad_depth[idx] : R(0.0);
    real_t g_alp = (grad_alpha != nullptr) ? grad_alpha[idx] : R(0.0);
    if (g_rgb.x == R(0.0) && g_rgb.y == R(0.0) && g_rgb.z == R(0.0) && g_dep == R(0.0) && g_alp == R(0.0)) {
        return;
    }

    const real_t* cp = cam + b * 7;
    DV3 o = dload3(cp);
    real_t cq_raw[4] = {cp[3], cp[4], cp[5], cp[6]};
    real_t cq[4], inv_cq;
    dq_unit4(cq_raw, cq, inv_cq);

    real_t cos_th;
    DV3 d = dp_cam_dir(P, cq, (real_t)px + R(0.5), (real_t)py + R(0.5), cos_th);
    DV3 v = d * R(-1.0);

    real_t inv_L;
    DV3 L = v3_norm_fwd(dload3(light_dir + b * 3), R(1e-12), inv_L);

    DV3 col_bg;
    real_t z_bg;
    bool hit_floor;
    dp_background_fwd(P, o, d, cos_th, L, col_bg, z_bg, hit_floor);

    const real_t* pw_b = pw + (size_t)b * P.P * 16;
    const real_t* alb_b = albedo + (size_t)b * P.P * 3;

    int act_p[DP_MAX_HITS];
    real_t act_ah[DP_MAX_HITS];
    real_t act_z[DP_MAX_HITS];
    real_t act_c0[DP_MAX_HITS], act_c1[DP_MAX_HITS], act_c2[DP_MAX_HITS];
    int n_hits = 0;

    real_t inv_fy = R(1.0) / P.fy;
    real_t inv_sig = R(1.0) / P.sigma_px;
    real_t inv_ztau = R(1.0) / P.z_tau;
    real_t d_dummy;

    for (int p = 0; p < P.P; ++p) {
        const real_t* s = ps + p * 16;
        int type = (int)s[0];
        PrimGeom g;
        dp_prim_fwd(type, pw_b + p * 16, o, d, g);

        real_t t_ref = sp_fwd(g.tc - P.min_depth, R(0.01), d_dummy) + P.min_depth;
        real_t px_size = t_ref * inv_fy;
        real_t s_px = g.s_world / px_size;
        real_t g_near = sig_fwd((g.tc - P.min_depth) / R(0.015), d_dummy);
        real_t a_raw = sig_fwd(s_px * inv_sig, d_dummy) * g_near;
        if (a_raw <= DP_ALPHA_CUT) continue;

        real_t z_p = g.t_surf * cos_th;
        real_t f_gate = hit_floor ? sig_fwd((z_bg - z_p) * inv_ztau, d_dummy) : R(1.0);
        real_t ah = a_raw * f_gate;
        if (ah <= DP_ALPHA_CUT) continue;

        DV3 alb_p = dload3(alb_b + p * 3);
        DV3 col_p = dp_shade_fwd(P, g.n, v, L, alb_p, s[13], s[14], s[15]);

        int slot = n_hits;
        if (n_hits < DP_MAX_HITS) {
            n_hits += 1;
        } else {
            int worst = 0;
            for (int k = 1; k < DP_MAX_HITS; ++k) {
                if (act_z[k] > act_z[worst]) worst = k;
            }
            if (z_p >= act_z[worst]) continue;
            slot = worst;
        }
        act_p[slot] = p;
        act_ah[slot] = ah;
        act_z[slot] = z_p;
        act_c0[slot] = col_p.x;
        act_c1[slot] = col_p.y;
        act_c2[slot] = col_p.z;
    }

    // Recompute compositing weights
    real_t T_arr[DP_MAX_HITS], wt[DP_MAX_HITS];
    real_t w_bg_t = R(1.0);
    real_t W_sum = R(0.0);
    for (int k = 0; k < n_hits; ++k) {
        w_bg_t *= (R(1.0) - act_ah[k]);
        real_t Tk = R(1.0);
        for (int j = 0; j < n_hits; ++j) {
            if (j == k) continue;
            real_t skj = sig_fwd((act_z[k] - act_z[j]) * inv_ztau, d_dummy);
            Tk *= (R(1.0) - act_ah[j] * skj);
        }
        T_arr[k] = Tk;
        wt[k] = act_ah[k] * Tk;
        W_sum += wt[k];
    }
    W_sum += w_bg_t;
    real_t inv_W = R(1.0) / r_max(W_sum, R(1e-24));
    real_t w_bg = w_bg_t * inv_W;

    DV3 c_lin = col_bg * w_bg;
    for (int k = 0; k < n_hits; ++k) {
        real_t wk = wt[k] * inv_W;
        c_lin.x += wk * act_c0[k];
        c_lin.y += wk * act_c1[k];
        c_lin.z += wk * act_c2[k];
    }

    // 1. Backprop through tonemap & exposure -> bar_c_lin
    DV3 bar_clin;
    if (P.use_tonemap != 0) {
        real_t d0, d1, d2;
        (void)dp_aces1_fwd(c_lin.x * P.exposure, d0);
        (void)dp_aces1_fwd(c_lin.y * P.exposure, d1);
        (void)dp_aces1_fwd(c_lin.z * P.exposure, d2);
        bar_clin = dv(g_rgb.x * d0 * P.exposure, g_rgb.y * d1 * P.exposure, g_rgb.z * d2 * P.exposure);
    } else {
        bar_clin = g_rgb * P.exposure;
    }

    // 2. Backprop through composite -> bar_w[k], bar_wbg, bar_z[k]
    real_t bar_w[DP_MAX_HITS], bar_z[DP_MAX_HITS], bar_ah[DP_MAX_HITS];
    real_t bar_wbg = ddot(bar_clin, col_bg) + g_dep * z_bg - g_alp;
    real_t s_dot = w_bg * bar_wbg;
    for (int k = 0; k < n_hits; ++k) {
        real_t wk = wt[k] * inv_W;
        bar_w[k] = bar_clin.x * act_c0[k] + bar_clin.y * act_c1[k] + bar_clin.z * act_c2[k] + g_dep * act_z[k];
        s_dot += wk * bar_w[k];
        bar_z[k] = wk * g_dep;
        bar_ah[k] = R(0.0);
    }

    // Normalization VJP
    real_t bar_wbt = (bar_wbg - s_dot) * inv_W;
    real_t bar_wt[DP_MAX_HITS];
    for (int k = 0; k < n_hits; ++k) {
        bar_wt[k] = (bar_w[k] - s_dot) * inv_W;
        bar_ah[k] += bar_wt[k] * T_arr[k];
    }

    // Prefix/suffix product VJP for w_bg_t = prod_j (1 - ah[j]) (ZERO 0/0 divisions!)
    if (n_hits > 0) {
        real_t pref[DP_MAX_HITS];
        real_t acc = R(1.0);
        for (int j = 0; j < n_hits; ++j) {
            pref[j] = acc;
            acc *= (R(1.0) - act_ah[j]);
        }
        real_t suff = R(1.0);
        for (int j = n_hits - 1; j >= 0; --j) {
            bar_ah[j] -= bar_wbt * (pref[j] * suff);
            suff *= (R(1.0) - act_ah[j]);
        }
    }

    // Prefix/suffix product VJP for T_k = prod_{j != k} (1 - ah[j] * sig((z[k]-z[j])/z_tau))
    for (int k = 0; k < n_hits; ++k) {
        real_t bar_Tk = bar_wt[k] * act_ah[k];
        if (bar_Tk == R(0.0)) continue;
        real_t fac[DP_MAX_HITS], s_kj[DP_MAX_HITS], ds_kj[DP_MAX_HITS], pref[DP_MAX_HITS];
        real_t acc = R(1.0);
        for (int j = 0; j < n_hits; ++j) {
            pref[j] = acc;
            if (j == k) {
                fac[j] = R(1.0); s_kj[j] = R(0.0); ds_kj[j] = R(0.0);
            } else {
                real_t dsig;
                real_t sv = sig_fwd((act_z[k] - act_z[j]) * inv_ztau, dsig);
                s_kj[j] = sv;
                ds_kj[j] = dsig * inv_ztau;
                fac[j] = R(1.0) - act_ah[j] * sv;
                acc *= fac[j];
            }
        }
        real_t suff = R(1.0);
        for (int j = n_hits - 1; j >= 0; --j) {
            if (j != k) {
                real_t T_excl = pref[j] * suff;
                real_t g_prod = -bar_Tk * T_excl;
                bar_ah[j] += g_prod * s_kj[j];
                real_t gz = g_prod * act_ah[j] * ds_kj[j];
                bar_z[k] += gz;
                bar_z[j] -= gz;
            }
            suff *= fac[j];
        }
    }

    // 3. Floor background backward -> bar_L
    DV3 bar_L = dv(R(0.0), R(0.0), R(0.0));
    if (grad_light_dir != nullptr) {
        dp_background_bwd(P, o, d, cos_th, L, bar_clin * w_bg, bar_L);
    }

    // 4. Per-active-primitive BRDF + geometry VJP
    for (int k = 0; k < n_hits; ++k) {
        int p = act_p[k];
        const real_t* s = ps + p * 16;
        const real_t* wp = pw_b + p * 16;
        int type = (int)s[0];
        PrimGeom g;
        dp_prim_fwd(type, wp, o, d, g);

        real_t d_tref, d_near, d_sig, d_fg;
        real_t t_ref = sp_fwd(g.tc - P.min_depth, R(0.01), d_tref) + P.min_depth;
        real_t px_size = t_ref * inv_fy;
        real_t s_px = g.s_world / px_size;
        real_t g_near = sig_fwd((g.tc - P.min_depth) / R(0.015), d_near);
        real_t sig_s = sig_fwd(s_px * inv_sig, d_sig);
        real_t a_raw = sig_s * g_near;
        real_t z_p = g.t_surf * cos_th;
        real_t f_gate = hit_floor ? sig_fwd((z_bg - z_p) * inv_ztau, d_fg) : R(1.0);
        if (!hit_floor) d_fg = R(0.0);

        real_t wk = wt[k] * inv_W;
        DV3 bar_col_p = bar_clin * wk;
        DV3 alb_p = dload3(alb_b + p * 3);
        DV3 bar_n = dv(R(0.0), R(0.0), R(0.0));
        DV3 bar_alb_p = dv(R(0.0), R(0.0), R(0.0));
        dp_shade_bwd(P, g.n, v, L, alb_p, s[13], s[14], s[15], bar_col_p, bar_n, bar_alb_p, bar_L);

        if (grad_albedo != nullptr) {
            real_t* ga = grad_albedo + ((size_t)b * P.P + p) * 3;
            r_atomic_add(ga + 0, bar_alb_p.x);
            r_atomic_add(ga + 1, bar_alb_p.y);
            r_atomic_add(ga + 2, bar_alb_p.z);
        }

        if (grad_pw != nullptr) {
            real_t bar_araw = bar_ah[k] * f_gate;
            real_t bar_zp = bar_z[k] - bar_ah[k] * a_raw * d_fg * inv_ztau;
            real_t bar_tsurf = bar_zp * cos_th;

            real_t bar_spx = bar_araw * g_near * d_sig * inv_sig;
            real_t bar_gnear = bar_araw * sig_s;
            real_t bar_sw = bar_spx / px_size;
            real_t bar_tref = -bar_spx * (s_px / t_ref);
            real_t bar_tc = bar_tref * d_tref + bar_gnear * (d_near / R(0.015));

            real_t bar_w[16];
            #pragma unroll
            for (int m = 0; m < 16; ++m) bar_w[m] = R(0.0);
            dp_prim_bwd(type, wp, o, d, bar_sw, bar_tc, bar_tsurf, bar_n, bar_w);

            real_t* gpw = grad_pw + ((size_t)b * P.P + p) * 16;
            int n_out = (type == 0) ? 3 : ((type == 1) ? 6 : 12);
            for (int m = 0; m < n_out; ++m) {
                r_atomic_add(gpw + m, bar_w[m]);
            }
        }
    }

    if (grad_light_dir != nullptr) {
        DV3 bar_Lraw = v3_norm_bwd(L, inv_L, bar_L);
        real_t* gl = grad_light_dir + (size_t)b * 3;
        r_atomic_add(gl + 0, bar_Lraw.x);
        r_atomic_add(gl + 1, bar_Lraw.y);
        r_atomic_add(gl + 2, bar_Lraw.z);
    }
}
"""


def _make_params_struct(use_fp64: bool) -> type[ctypes.Structure]:
    c_real = ctypes.c_double if use_fp64 else ctypes.c_float

    class _DiffPbrParams(ctypes.Structure):
        _fields_ = [
            ('fx', c_real), ('fy', c_real), ('cx', c_real), ('cy', c_real),
            ('min_depth', c_real), ('max_depth', c_real), ('sigma_px', c_real), ('z_tau', c_real),
            ('floor_z', c_real), ('floor_alb0', c_real), ('floor_alb1', c_real), ('floor_alb2', c_real),
            ('floor_rough', c_real), ('floor_chk_contrast', c_real), ('floor_chk_scale', c_real), ('exposure', c_real),
            ('lc0', c_real), ('lc1', c_real), ('lc2', c_real),
            ('asky0', c_real), ('asky1', c_real), ('asky2', c_real),
            ('agnd0', c_real), ('agnd1', c_real), ('agnd2', c_real),
            ('skyz0', c_real), ('skyz1', c_real), ('skyz2', c_real),
            ('skyh0', c_real), ('skyh1', c_real), ('skyh2', c_real),
            ('B', ctypes.c_int), ('H', ctypes.c_int), ('W', ctypes.c_int), ('P', ctypes.c_int),
            ('conv', ctypes.c_int), ('floor_on', ctypes.c_int), ('use_tonemap', ctypes.c_int), ('pad0', ctypes.c_int),
        ]

    return _DiffPbrParams


_PARAMS_STRUCT_FP32 = _make_params_struct(False)
_PARAMS_STRUCT_FP64 = _make_params_struct(True)


def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
    if t is None or t.numel() == 0:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(int(t.data_ptr()))


def _get_diff_pbr_module(use_fp64: bool, dev_idx: int) -> NvrtcModule:
    src = _generate_diff_pbr_cuda_source(use_fp64)
    tag = 'fp64' if use_fp64 else 'fp32'
    digest = hashlib.sha256(src.encode('utf-8')).hexdigest()[:14]
    key = (f'fg_diff_pbr_{tag}_{digest}', dev_idx)
    mod = _DIFF_PBR_MODULE_CACHE.get(key)
    if mod is None:
        mod = NvrtcModule(src, f'fg_diff_pbr_{tag}', extra_opts=(), use_cache=True)
        for fn in (
            'diff_pbr_xform_kernel',
            'diff_pbr_xform_bwd_kernel',
            'diff_pbr_fwd_kernel',
            'diff_pbr_bwd_kernel',
        ):
            mod.func(fn)
        _DIFF_PBR_MODULE_CACHE[key] = mod
    return mod


# ---------------------------------------------------------------------------
# Native PyTorch Autograd Function
# ---------------------------------------------------------------------------
class _DiffPbrRenderFn(torch.autograd.Function):
    """Differentiable NVRTC PBR RGB-D render autograd node (zero host sync, CUDAGraph safe)."""

    @staticmethod
    def forward(
        ctx,
        cam: DiffGpuPbrCamera,
        body_x: torch.Tensor,
        cam_pose: torch.Tensor,
        albedo_b: torch.Tensor,
        light_dir_b: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, H, W, P = cam.batch, cam.height, cam.width, cam.n_prims
        dev, dt_t = cam.device, cam.dtype
        blk = cam.BLOCK_THREADS

        cam_c = cam_pose if cam_pose.is_contiguous() else cam_pose.contiguous()
        alb_c = albedo_b if albedo_b.is_contiguous() else albedo_b.contiguous()
        ld_c = light_dir_b if light_dir_b.is_contiguous() else light_dir_b.contiguous()

        pw = torch.empty((B, max(P, 1), _DIFF_PW_STRIDE), device=dev, dtype=dt_t)
        if P > 0:
            sbs, sds, scs = (int(s) for s in body_x.stride())
            D = int(body_x.shape[1])
            cam._mod.launch(
                'diff_pbr_xform_kernel',
                ((B * P + blk - 1) // blk, 1, 1),
                (blk, 1, 1),
                [
                    cam._params, ctypes.c_int(D),
                    ctypes.c_longlong(sbs), ctypes.c_longlong(sds), ctypes.c_longlong(scs),
                    _ptr(body_x), _ptr(cam._ps), _ptr(pw),
                ],
            )
        else:
            D, sbs, sds, scs = int(body_x.shape[1]), 0, 0, 0

        rgb = torch.empty((B, H, W, 3), device=dev, dtype=dt_t)
        depth = torch.empty((B, H, W), device=dev, dtype=dt_t)
        alpha = torch.empty((B, H, W), device=dev, dtype=dt_t)
        total = B * H * W
        cam._mod.launch(
            'diff_pbr_fwd_kernel',
            ((total + blk - 1) // blk, 1, 1),
            (blk, 1, 1),
            [
                cam._params, _ptr(cam_c), _ptr(cam._ps), _ptr(pw),
                _ptr(alb_c), _ptr(ld_c), _ptr(rgb), _ptr(depth), _ptr(alpha),
            ],
        )

        ctx.cam = cam
        ctx.bx_meta = (D, sbs, sds, scs)
        ctx.save_for_backward(body_x, cam_c, pw, alb_c, ld_c)
        return rgb, depth, alpha

    @staticmethod
    def backward(
        ctx,
        grad_rgb: torch.Tensor | None,
        grad_depth: torch.Tensor | None,
        grad_alpha: torch.Tensor | None,
    ):
        cam: DiffGpuPbrCamera = ctx.cam
        body_x, cam_c, pw, alb_c, ld_c = ctx.saved_tensors
        D, sbs, sds, scs = ctx.bx_meta
        B, H, W, P = cam.batch, cam.height, cam.width, cam.n_prims
        dev, dt_t = cam.device, cam.dtype
        blk = cam.BLOCK_THREADS

        need_bx = bool(ctx.needs_input_grad[1]) and P > 0
        need_alb = bool(ctx.needs_input_grad[3]) and P > 0
        need_ld = bool(ctx.needs_input_grad[4])

        g_rgb_c = None if grad_rgb is None else grad_rgb.contiguous()
        g_dep_c = None if grad_depth is None else grad_depth.contiguous()
        g_alp_c = None if grad_alpha is None else grad_alpha.contiguous()

        grad_pw = torch.zeros((B, P, _DIFF_PW_STRIDE), device=dev, dtype=dt_t) if need_bx else None
        grad_alb = torch.zeros((B, P, 3), device=dev, dtype=dt_t) if need_alb else None
        grad_ld = torch.zeros((B, 3), device=dev, dtype=dt_t) if need_ld else None

        if need_bx or need_alb or need_ld:
            total = B * H * W
            cam._mod.launch(
                'diff_pbr_bwd_kernel',
                ((total + blk - 1) // blk, 1, 1),
                (blk, 1, 1),
                [
                    cam._params, _ptr(cam_c), _ptr(cam._ps), _ptr(pw),
                    _ptr(alb_c), _ptr(ld_c),
                    _ptr(g_rgb_c), _ptr(g_dep_c), _ptr(g_alp_c),
                    _ptr(grad_pw), _ptr(grad_alb), _ptr(grad_ld),
                ],
            )

        grad_bx = None
        if need_bx:
            grad_bx = torch.zeros((B, D, 7), device=dev, dtype=dt_t)
            cam._mod.launch(
                'diff_pbr_xform_bwd_kernel',
                ((B * P + blk - 1) // blk, 1, 1),
                (blk, 1, 1),
                [
                    cam._params, ctypes.c_int(D),
                    ctypes.c_longlong(sbs), ctypes.c_longlong(sds), ctypes.c_longlong(scs),
                    _ptr(body_x), _ptr(cam._ps), _ptr(grad_pw), _ptr(grad_bx),
                ],
            )
        elif bool(ctx.needs_input_grad[1]):
            grad_bx = torch.zeros((B, D, 7), device=dev, dtype=dt_t)

        if bool(ctx.needs_input_grad[3]) and grad_alb is None:
            grad_alb = torch.zeros((B, P, 3), device=dev, dtype=dt_t)

        return None, grad_bx, None, grad_alb, grad_ld


# ---------------------------------------------------------------------------
# Public DiffGpuPbrCamera Class
# ---------------------------------------------------------------------------
class DiffGpuPbrCamera:
    """Native NVRTC differentiable GPU PBR RGB-D camera.

    Supports both exact FP64 (``dtype=torch.float64``) and fast FP32 (``dtype=torch.float32``),
    zero host synchronization, ``torch.cuda.CUDAGraph`` capture, and direct autograd
    chaining onto ``FeatherstoneDiffGpuSolver.fk_diff(q, qd)`` or ``FlexGraphDiffGpuSolver``.
    """

    BLOCK_THREADS: int = 64

    def __init__(
        self,
        cfg: DiffPbrCameraCfg | None = None,
        visuals: Sequence[LinkVisualSpec] = (),
        *,
        batch: int = 1,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype | None = None,
    ) -> None:
        if not is_diff_pbr_available():
            raise RuntimeError('CUDA GPU + bundled NVRTC runtime required for DiffGpuPbrCamera')
        self.cfg = cfg if cfg is not None else DiffPbrCameraCfg()
        cfg = self.cfg
        if cfg.convention not in ('robotics', 'opencv', 'opengl'):
            raise ValueError(f'Unsupported camera convention {cfg.convention!r}')
        if int(batch) < 1 or int(cfg.width) < 1 or int(cfg.height) < 1:
            raise ValueError(f'Invalid batch={batch}, width={cfg.width}, height={cfg.height}')
        if cfg.sigma_px <= 0.0 or cfg.z_tau <= 0.0:
            raise ValueError(f'sigma_px ({cfg.sigma_px}) and z_tau ({cfg.z_tau}) must be > 0')

        dt_t = cfg.dtype if dtype is None else dtype
        if dt_t not in (torch.float32, torch.float64):
            raise ValueError(f'DiffGpuPbrCamera supports float32 or float64, got {dt_t}')

        dev = torch.device(device)
        if dev.type != 'cuda':
            dev = torch.device('cuda')
        if dev.index is None:
            dev = torch.device('cuda', torch.cuda.current_device())

        self.uid: int = next(_NEXT_DIFF_PBR_UID)
        self.device: torch.device = dev
        self.dtype: torch.dtype = dt_t
        self.use_fp64: bool = (dt_t == torch.float64)
        self.batch: int = int(batch)
        self.height: int = int(cfg.height)
        self.width: int = int(cfg.width)
        self.visuals: list[LinkVisualSpec] = list(visuals)

        ps_np, alb_np = _expand_diff_visuals(self.visuals)
        self.n_prims: int = int(ps_np.shape[0])
        self.max_body_index: int = int(ps_np[:, 1].max()) if self.n_prims > 0 else -1

        self._ps = (
            torch.from_numpy(ps_np.reshape(-1)).to(device=dev, dtype=dt_t).contiguous()
            if self.n_prims > 0
            else torch.zeros(1, device=dev, dtype=dt_t)
        )
        self.default_albedo = torch.from_numpy(alb_np).to(device=dev, dtype=dt_t).contiguous()
        self.default_light_dir = torch.tensor(cfg.light_dir, device=dev, dtype=dt_t).contiguous()

        fy = 0.5 * self.height / math.tan(0.5 * math.radians(cfg.fov_y_deg))
        self.fy: float = float(fy)
        self.fx: float = float(fy)
        self.cx: float = 0.5 * self.width
        self.cy: float = 0.5 * self.height

        self._mod: NvrtcModule = _get_diff_pbr_module(self.use_fp64, int(dev.index or 0))
        self._params = self._make_params()

    def _make_params(self) -> ctypes.Structure:
        cfg = self.cfg
        cls = _PARAMS_STRUCT_FP64 if self.use_fp64 else _PARAMS_STRUCT_FP32
        p = cls()
        p.fx, p.fy, p.cx, p.cy = self.fx, self.fy, self.cx, self.cy
        p.min_depth, p.max_depth = float(cfg.min_depth), float(cfg.max_depth)
        p.sigma_px, p.z_tau = float(cfg.sigma_px), float(cfg.z_tau)
        p.floor_z = float(cfg.floor_z)
        p.floor_alb0, p.floor_alb1, p.floor_alb2 = (float(c) for c in cfg.floor_albedo)
        p.floor_rough = float(max(cfg.floor_roughness, 0.05))
        p.floor_chk_contrast = float(cfg.floor_checker_contrast)
        p.floor_chk_scale = float(cfg.floor_checker_scale)
        p.exposure = float(cfg.exposure)
        p.lc0, p.lc1, p.lc2 = (float(c) for c in cfg.light_color)
        p.asky0, p.asky1, p.asky2 = (float(c) for c in cfg.ambient_sky)
        p.agnd0, p.agnd1, p.agnd2 = (float(c) for c in cfg.ambient_ground)
        p.skyz0, p.skyz1, p.skyz2 = (float(c) for c in cfg.sky_zenith)
        p.skyh0, p.skyh1, p.skyh2 = (float(c) for c in cfg.sky_horizon)
        p.B, p.H, p.W, p.P = self.batch, self.height, self.width, self.n_prims
        p.conv = {'robotics': 0, 'opencv': 1, 'opengl': 2}[cfg.convention]
        p.floor_on = 1 if cfg.floor_enabled else 0
        p.use_tonemap = 1 if cfg.use_tonemap else 0
        p.pad0 = 0
        return p

    @property
    def intrinsics(self) -> tuple[float, float, float, float]:
        return (self.fx, self.fy, self.cx, self.cy)

    def set_sigma_px(self, sigma_px: float) -> None:
        """Update analytical silhouette smoothing width (pixels) in place without recompiling."""
        val = float(sigma_px)
        if val <= 0.0:
            raise ValueError(f'sigma_px must be > 0, got {val}')
        self.cfg.sigma_px = val
        self._params.sigma_px = val

    def render(
        self,
        body_x: torch.Tensor,
        cam_pose: torch.Tensor,
        *,
        albedo: torch.Tensor | None = None,
        light_dir: torch.Tensor | None = None,
    ) -> DiffPbrRenderResult:
        """Differentiably render ``(rgb, depth, alpha)`` for all ``B`` environments.

        Zero host sync; fully ``torch.cuda.CUDAGraph`` capturable.

        Args:
            body_x: ``[B, N_bodies, 7]`` body poses ``(px, py, pz, qx, qy, qz, qw)``.
            cam_pose: ``[B, 7]`` camera poses (or ``[7]``, expanded to ``[B, 7]``).
            albedo: Optional ``[P, 3]`` or ``[B, P, 3]`` per-primitive RGB albedo.
            light_dir: Optional ``[3]`` or ``[B, 3]`` directional light vector.
        """
        B, P = self.batch, self.n_prims
        dev, dt_t = self.device, self.dtype

        if body_x.device != dev or body_x.dtype != dt_t:
            raise ValueError(
                f'body_x must be on ({dev}, {dt_t}), got ({body_x.device}, {body_x.dtype})'
            )
        if body_x.ndim != 3 or int(body_x.shape[0]) != B or int(body_x.shape[2]) != 7:
            raise ValueError(f'body_x must have shape ({B}, N_bodies, 7), got {tuple(body_x.shape)}')
        if P > 0 and self.max_body_index >= int(body_x.shape[1]):
            raise ValueError(
                f'Visuals reference body {self.max_body_index}, but body_x has only {int(body_x.shape[1])} bodies'
            )

        cam_t = cam_pose
        if cam_t.ndim == 1 and int(cam_t.shape[0]) == 7:
            cam_t = cam_t[None, :].expand(B, 7)
        elif cam_t.ndim == 2 and int(cam_t.shape[0]) == 1 and int(cam_t.shape[1]) == 7 and B > 1:
            cam_t = cam_t.expand(B, 7)
        if cam_t.shape != (B, 7):
            raise ValueError(f'cam_pose must have shape ({B}, 7), (1, 7), or (7,), got {tuple(cam_pose.shape)}')
        if cam_t.device != dev or cam_t.dtype != dt_t:
            cam_t = cam_t.to(device=dev, dtype=dt_t)

        if albedo is None:
            alb_b = self.default_albedo[None, :, :].expand(B, P, 3)
        else:
            if albedo.device != dev or albedo.dtype != dt_t:
                raise ValueError(
                    f'albedo must be on ({dev}, {dt_t}), got ({albedo.device}, {albedo.dtype})'
                )
            if albedo.ndim == 2 and tuple(albedo.shape) == (P, 3):
                alb_b = albedo[None, :, :].expand(B, P, 3)
            elif albedo.ndim == 3 and tuple(albedo.shape) == (B, P, 3):
                alb_b = albedo
            else:
                raise ValueError(f'albedo must have shape ({P}, 3) or ({B}, {P}, 3), got {tuple(albedo.shape)}')

        if light_dir is None:
            ld_b = self.default_light_dir[None, :].expand(B, 3)
        else:
            if light_dir.device != dev or light_dir.dtype != dt_t:
                raise ValueError(
                    f'light_dir must be on ({dev}, {dt_t}), got ({light_dir.device}, {light_dir.dtype})'
                )
            if light_dir.ndim == 1 and int(light_dir.shape[0]) == 3:
                ld_b = light_dir[None, :].expand(B, 3)
            elif light_dir.ndim == 2 and tuple(light_dir.shape) == (B, 3):
                ld_b = light_dir
            else:
                raise ValueError(f'light_dir must have shape (3,) or ({B}, 3), got {tuple(light_dir.shape)}')

        rgb, depth, alpha = _DiffPbrRenderFn.apply(self, body_x, cam_t, alb_b, ld_b)
        return DiffPbrRenderResult(rgb=rgb, depth=depth, alpha=alpha)

    def capture_graph(
        self,
        body_x: torch.Tensor,
        cam_pose: torch.Tensor,
        *,
        albedo: torch.Tensor | None = None,
        light_dir: torch.Tensor | None = None,
        warmup: int = 2,
    ) -> DiffPbrGraph:
        """Capture forward rendering into a ``torch.cuda.CUDAGraph`` for zero-overhead replay."""
        alb = self.default_albedo.clone() if albedo is None else albedo
        ld = self.default_light_dir.clone() if light_dir is None else light_dir
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream), torch.no_grad():
            for _ in range(max(int(warmup), 1)):
                self.render(body_x, cam_pose, albedo=alb, light_dir=ld)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph), torch.no_grad():
            res = self.render(body_x, cam_pose, albedo=alb, light_dir=ld)
        return DiffPbrGraph(
            graph=graph,
            result=res,
            body_x=body_x,
            cam_pose=cam_pose,
            albedo=alb,
            light_dir=ld,
        )
