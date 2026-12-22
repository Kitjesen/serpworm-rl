"""NVRTC GPU 3D Weakly-Compressible SPH Fluid Solver & Batched Aerodynamic/Hydrodynamic Model.

Zero-``nvcc`` CUDA C++ kernels compiled natively for ``sm_120`` (Blackwell) via
``serpworm.physics.rom_nvrtc.NvrtcModule`` on PyTorch's active CUDA stream.

Provides:
  1. ``SphFluidGpuSolver`` (3D Weakly-Compressible SPH):
     * Lock-free 3D uniform-grid spatial-hash linked lists with exact integer cell verification
       (zero hash-collision double counting, unbounded 3D coordinates, zero cell overflow).
     * 3D cubic-spline kernel (Monaghan 1992), Tait equation of state (``gamma = 7``),
       symmetric Monaghan artificial + Morris laminar viscosity, XSPH velocity smoothing,
       and Akinci et al. (2013) symmetric pairwise surface-tension cohesion.
     * Analytical SDF boundary kernel integrals (``Psi(phi/H)``, ``I(phi/H)``) over any
       ``ComposableSDFWorld`` for exact hydrostatic wall pressure and impenetrability without
       wall particles.
     * Exact Newton's 3rd law two-way rigid-body coupling via unified spatial-hash rigid
       boundary/volume particles (Akinci 2012 + Adami 2012 hydrostatic wall pressure), giving
       exact Archimedes buoyancy for arbitrary rigid shapes (cubes/OBBs, spheres, capsules)
       plus direct sphere/capsule impulse coupling compatible with ``MultiPhysicsWorld``.
  2. ``AeroHydroModel``:
     * Batched GPU aerodynamic & hydrodynamic lifting/drag surface + body quadratic drag +
       Fossen (2011) added-mass inertial & Coriolis/Munk wrench model for aerial, swimming,
       and underwater robots.
"""
from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch

from flexgraph.continuum.soft_fem_gpu import (
    _build_continuum_preamble,
    _compile_continuum_module,
    _prepare_body_inputs,
    _ptr,
)
from flexgraph.gpu_nvrtc import is_gpu_nvrtc_available
from flexgraph.math3d import quat_to_mat
from flexgraph.sdf_world import BoxObstacleSDF, ComposableSDFWorld, HeightFieldSDF
from serpworm.physics.rom_nvrtc import NvrtcModule

__all__ = [
    'SphFluidGpuSolver',
    'RigidBoundaryCloud',
    'AeroHydroSurfaceSpec',
    'AeroHydroModel',
    'make_fluid_block',
    'make_fluid_tank_world',
    'sample_box_boundary_particles',
    'sample_sphere_boundary_particles',
]


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


# ---------------------------------------------------------------------------
# Fluid & Rigid-Boundary Initializers
# ---------------------------------------------------------------------------
def make_fluid_block(
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_range: tuple[float, float],
    spacing: float,
    *,
    jitter: float = 0.0,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Generate a regular 3D fluid particle block ``[N, 3]`` filling ``[x0,x1] x [y0,y1] x [z0,z1]``."""
    sp = float(spacing)
    if sp <= 0.0:
        raise ValueError(f'spacing must be > 0, got {sp}')
    x0, x1 = float(x_range[0]), float(x_range[1])
    y0, y1 = float(y_range[0]), float(y_range[1])
    z0, z1 = float(z_range[0]), float(z_range[1])
    nx = max(1, int(round((x1 - x0) / sp)))
    ny = max(1, int(round((y1 - y0) / sp)))
    nz = max(1, int(round((z1 - z0) / sp)))
    xs = x0 + (torch.arange(nx, dtype=torch.float64) + 0.5) * ((x1 - x0) / nx)
    ys = y0 + (torch.arange(ny, dtype=torch.float64) + 0.5) * ((y1 - y0) / ny)
    zs = z0 + (torch.arange(nz, dtype=torch.float64) + 0.5) * ((z1 - z0) / nz)
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing='ij')
    pts = torch.stack((gx, gy, gz), dim=-1).reshape(-1, 3)

    if jitter > 0.0 and pts.shape[0] > 0:
        gen = torch.Generator(device='cpu').manual_seed(int(seed))
        amp = float(jitter) * sp
        pts = pts + (2.0 * torch.rand(pts.shape, generator=gen, dtype=torch.float64) - 1.0) * amp
        pts[:, 0] = pts[:, 0].clamp(x0 + 0.25 * sp, x1 - 0.25 * sp)
        pts[:, 1] = pts[:, 1].clamp(y0 + 0.25 * sp, y1 - 0.25 * sp)
        pts[:, 2] = pts[:, 2].clamp(z0 + 0.25 * sp, z1 - 0.25 * sp)

    return pts.to(dtype=dtype).contiguous()


def make_fluid_tank_world(
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    *,
    z_min: float = 0.0,
    wall_height: float = 2.0,
    wall_thickness: float = 0.10,
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
) -> ComposableSDFWorld:
    """Create a watertight open-top rectangular SDF tank ``[x0,x1] x [y0,y1] x [z_min, inf)``."""
    x0, x1 = float(x_range[0]), float(x_range[1])
    y0, y1 = float(y_range[0]), float(y_range[1])
    t = float(wall_thickness)
    hx = 0.5 * (x1 - x0)
    hy = 0.5 * (y1 - y0)
    hz = 0.5 * float(wall_height)
    xm = 0.5 * (x0 + x1)
    ym = 0.5 * (y0 + y1)
    zm = float(z_min) + hz - t
    primitives = [
        HeightFieldSDF(z_offset_m=float(z_min)),
        BoxObstacleSDF(center=(x0 - t, ym, zm), half_extents=(t, hy + 2.0 * t, hz + t)),
        BoxObstacleSDF(center=(x1 + t, ym, zm), half_extents=(t, hy + 2.0 * t, hz + t)),
        BoxObstacleSDF(center=(xm, y0 - t, zm), half_extents=(hx + 2.0 * t, t, hz + t)),
        BoxObstacleSDF(center=(xm, y1 + t, zm), half_extents=(hx + 2.0 * t, t, hz + t)),
    ]
    return ComposableSDFWorld(primitives=primitives, gravity_m_s2=gravity)


@dataclass
class RigidBoundaryCloud:
    """Rigid-body-attached volume/boundary SPH particles for exact two-way fluid-solid coupling."""

    local_pos: torch.Tensor   # [N_rb, 3] body-local offsets
    volumes: torch.Tensor     # [N_rb] effective solid volume per particle (m^3)
    owner: torch.Tensor       # [N_rb] int32 owning rigid body index in [0, N_b)


def sample_box_boundary_particles(
    half_extents: tuple[float, float, float],
    spacing: float,
    *,
    body_idx: int = 0,
    shell_layers: int | None = 2,
    dtype: torch.dtype = torch.float32,
) -> RigidBoundaryCloud:
    """Sample a uniform lattice of solid SPH particles inside a box ``[-hx,hx] x [-hy,hy] x [-hz,hz]``.

    When ``shell_layers`` is set (default 2, matching support radius ``H = 2*dx``), deep interior
    points beyond interaction range are omitted while preserving exact boundary volume ``V_k = dx*dy*dz``.
    """
    hx, hy, hz = float(half_extents[0]), float(half_extents[1]), float(half_extents[2])
    sp = float(spacing)
    nx = max(1, int(round(2.0 * hx / sp)))
    ny = max(1, int(round(2.0 * hy / sp)))
    nz = max(1, int(round(2.0 * hz / sp)))
    dx = 2.0 * hx / nx
    dy = 2.0 * hy / ny
    dz = 2.0 * hz / nz
    vol = dx * dy * dz

    ix = torch.arange(nx, dtype=torch.int64)
    iy = torch.arange(ny, dtype=torch.int64)
    iz = torch.arange(nz, dtype=torch.int64)
    gx, gy, gz = torch.meshgrid(ix, iy, iz, indexing='ij')
    if shell_layers is not None and shell_layers > 0:
        L = int(shell_layers)
        mask = (
            (gx < L) | (gx >= nx - L)
            | (gy < L) | (gy >= ny - L)
            | (gz < L) | (gz >= nz - L)
        )
        gx, gy, gz = gx[mask], gy[mask], gz[mask]
    else:
        gx, gy, gz = gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)

    pts = torch.stack(
        (
            -hx + (gx.to(torch.float64) + 0.5) * dx,
            -hy + (gy.to(torch.float64) + 0.5) * dy,
            -hz + (gz.to(torch.float64) + 0.5) * dz,
        ),
        dim=-1,
    ).to(dtype=dtype).contiguous()
    vols = torch.full((pts.shape[0],), vol, dtype=dtype)
    owner = torch.full((pts.shape[0],), int(body_idx), dtype=torch.int32)
    return RigidBoundaryCloud(local_pos=pts, volumes=vols, owner=owner)


def sample_sphere_boundary_particles(
    radius: float,
    spacing: float,
    *,
    body_idx: int = 0,
    dtype: torch.dtype = torch.float32,
) -> RigidBoundaryCloud:
    """Sample a lattice of volume-calibrated solid SPH particles inside a sphere of given radius."""
    R = float(radius)
    sp = float(spacing)
    n = max(2, int(round(2.0 * R / sp)))
    d = 2.0 * R / n
    coords = -R + (torch.arange(n, dtype=torch.float64) + 0.5) * d
    gx, gy, gz = torch.meshgrid(coords, coords, coords, indexing='ij')
    pts = torch.stack((gx, gy, gz), dim=-1).reshape(-1, 3)
    inside = (pts * pts).sum(dim=-1) <= R * R
    pts = pts[inside]
    if pts.shape[0] == 0:
        pts = torch.zeros((1, 3), dtype=torch.float64)
    true_vol = (4.0 / 3.0) * math.pi * (R ** 3)
    vol_each = true_vol / float(pts.shape[0])
    return RigidBoundaryCloud(
        local_pos=pts.to(dtype=dtype).contiguous(),
        volumes=torch.full((pts.shape[0],), vol_each, dtype=dtype),
        owner=torch.full((pts.shape[0],), int(body_idx), dtype=torch.int32),
    )


# ---------------------------------------------------------------------------
# CUDA Kernels: 3D Spatial-Hash Weakly-Compressible SPH + Two-Way Coupling
# ---------------------------------------------------------------------------
def _generate_sph_cuda_source(world: ComposableSDFWorld, use_fp64: bool) -> tuple[str, list[float]]:
    preamble, sdf_vals = _build_continuum_preamble(world, use_fp64)
    body = r"""
#if FG_USE_FP64
#define r_floor(x) floor(x)
#define SPH_HOT_BOUNDS __launch_bounds__(256, 2)
#else
#define r_floor(x) floorf(x)
#define SPH_HOT_BOUNDS __launch_bounds__(256, 4)
#endif
#define SPH_LITE_BOUNDS __launch_bounds__(256, 4)

__device__ __forceinline__ real_t _sph_ld(const real_t* p) {
    return __ldg(p);
}

__device__ __forceinline__ int _sph_ldi(const int* p) {
    return __ldg(p);
}

__device__ __forceinline__ uint32_t sph_hash(int ix, int iy, int iz, uint32_t mask) {
    uint32_t h = ((uint32_t)ix * 73856093u) ^ ((uint32_t)iy * 19349663u) ^ ((uint32_t)iz * 83492791u);
    return h & mask;
}

// 3D Cubic-Spline Kernel (support radius H, q = r / H in [0, 1], sigma3 = 8 / (pi H^3))
__device__ __forceinline__ real_t sph_W(real_t r, real_t inv_H, real_t sigma3) {
    real_t q = r * inv_H;
    if (q >= R(1.0)) return R(0.0);
    if (q <= R(0.5)) {
        real_t q2 = q * q;
        return sigma3 * (R(6.0) * (q2 * q - q2) + R(1.0));
    }
    real_t t = R(1.0) - q;
    return sigma3 * (R(2.0) * t * t * t);
}

// Scalar (1/r) * dW/dr so grad_i W = (dW_dr_over_r) * (x_i - x_j)
__device__ __forceinline__ real_t sph_dW_over_r(real_t r, real_t inv_H, real_t sigma3) {
    real_t q = r * inv_H;
    if (q >= R(1.0) || r <= EPS_NORM) return R(0.0);
    real_t fac = sigma3 * inv_H * inv_H;
    if (q <= R(0.5)) {
        return fac * R(6.0) * (R(3.0) * q - R(2.0));
    }
    real_t t = R(1.0) - q;
    return -fac * R(6.0) * (t * t) / q;
}

// Exact analytical 3D half-space cap integral Psi(d) = int_{z>=phi} W(r, H) dV, d = phi/H in [0, 1]
__device__ __forceinline__ real_t sph_wall_psi(real_t d) {
    if (d >= R(1.0)) return R(0.0);
    if (d <= R(0.0)) return R(0.5);
    if (d <= R(0.5)) {
        real_t d2 = d * d;
        real_t d3 = d2 * d;
        real_t d5 = d3 * d2;
        real_t d6 = d5 * d;
        return R(0.5) - (R(1.4) * d - (R(8.0) / R(3.0)) * d3 + R(4.8) * d5 - R(3.2) * d6);
    }
    real_t u = R(1.0) - d;
    real_t u5 = u * u * u * u * u;
    return R(1.6) * u5 - (R(16.0) / R(15.0)) * (u5 * u);
}

// Exact analytical boundary gradient weight I(d) = -dPsi/dd = H * int_{wall} (-grad W).n dV
__device__ __forceinline__ real_t sph_wall_I(real_t d) {
    if (d >= R(1.0)) return R(0.0);
    if (d <= R(0.0)) return R(1.4);
    if (d <= R(0.5)) {
        real_t d2 = d * d;
        real_t d4 = d2 * d2;
        return R(1.4) - R(8.0) * d2 + R(24.0) * d4 - R(19.2) * d4 * d;
    }
    real_t u = R(1.0) - d;
    real_t u4 = u * u * u * u;
    return R(8.0) * u4 - R(6.4) * (u4 * u);
}

// Akinci et al. (2013) symmetric pairwise surface-tension cohesion spline C(r, H)
__device__ __forceinline__ real_t sph_cohesion_C(real_t r, real_t H, real_t coh_norm) {
    if (r >= H || r <= EPS_NORM) return R(0.0);
    real_t hr = H - r;
    real_t v = hr * hr * hr * r * r * r;
    if (R(2.0) * r > H) {
        return coh_norm * v;
    }
    real_t H2 = H * H;
    real_t H6 = H2 * H2 * H2;
    return coh_norm * (R(2.0) * v - H6 * R(0.015625));
}

__device__ __forceinline__ real_t sph_tait_pressure(real_t rho, real_t rho0, real_t B_eos, real_t gamma) {
    if (rho <= rho0) return R(0.0);
    real_t rat = rho / rho0;
    real_t p_rat;
    if (r_abs(gamma - R(7.0)) < R(1e-5)) {
        real_t r2 = rat * rat;
        real_t r4 = r2 * r2;
        p_rat = r4 * r2 * rat;
    } else {
        p_rat = r_pow(rat, gamma);
    }
    return B_eos * r_max(p_rat - R(1.0), R(0.0));
}

extern "C" __global__ SPH_LITE_BOUNDS void sph_clear_hash_kernel(
    int total_buckets,
    int* __restrict__ cell_head
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_buckets) return;
    cell_head[idx] = -1;
}

extern "C" __global__ SPH_LITE_BOUNDS void sph_update_rb_particles_kernel(
    int B, int N, int N_rb, int N_b, int M_buckets,
    real_t inv_H,
    const real_t* __restrict__ rb_local,  // [N_rb, 3]
    const int* __restrict__ rb_owner,     // [N_rb]
    const real_t* __restrict__ body_x,    // [B, N_b, 3]
    const real_t* __restrict__ body_q,    // [B, N_b, 4] xyzw
    const real_t* __restrict__ body_v,    // [B, N_b, 6] [vx,vy,vz, wx,wy,wz]
    real_t* __restrict__ rb_xw,           // [B, N_rb, 3]
    real_t* __restrict__ rb_vw,           // [B, N_rb, 3]
    int* __restrict__ cell_head,          // [B, M_buckets]
    int* __restrict__ cell_next,          // [B, N + N_rb]
    int* __restrict__ cell_coord          // [B, N + N_rb, 3]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N_rb) return;
    int e = idx / N_rb;
    int k = idx - e * N_rb;
    int b = rb_owner[k];
    if (b < 0 || b >= N_b) return;

    int boff3 = (e * N_b + b) * 3;
    int boff4 = (e * N_b + b) * 4;
    int boff6 = (e * N_b + b) * 6;

    real_t q[4] = {body_q[boff4 + 0], body_q[boff4 + 1], body_q[boff4 + 2], body_q[boff4 + 3]};
    real_t loc[3] = {rb_local[k * 3 + 0], rb_local[k * 3 + 1], rb_local[k * 3 + 2]};
    real_t r_w[3];
    qrot(q, loc, r_w);

    real_t px = body_x[boff3 + 0] + r_w[0];
    real_t py = body_x[boff3 + 1] + r_w[1];
    real_t pz = body_x[boff3 + 2] + r_w[2];

    real_t bw[3] = {body_v[boff6 + 3], body_v[boff6 + 4], body_v[boff6 + 5]};
    real_t wxr[3];
    cross3(bw, r_w, wxr);
    real_t vx = body_v[boff6 + 0] + wxr[0];
    real_t vy = body_v[boff6 + 1] + wxr[1];
    real_t vz = body_v[boff6 + 2] + wxr[2];

    int koff = idx * 3;
    rb_xw[koff + 0] = px; rb_xw[koff + 1] = py; rb_xw[koff + 2] = pz;
    rb_vw[koff + 0] = vx; rb_vw[koff + 1] = vy; rb_vw[koff + 2] = vz;

    int tot = N + N_rb;
    int slot = e * tot + (N + k);
    int ix = (int)r_floor(px * inv_H);
    int iy = (int)r_floor(py * inv_H);
    int iz = (int)r_floor(pz * inv_H);
    cell_coord[slot * 3 + 0] = ix;
    cell_coord[slot * 3 + 1] = iy;
    cell_coord[slot * 3 + 2] = iz;

    uint32_t bucket = sph_hash(ix, iy, iz, (uint32_t)(M_buckets - 1));
    int old = atomicExch(cell_head + e * M_buckets + (int)bucket, N + k);
    cell_next[slot] = old;
}

extern "C" __global__ SPH_LITE_BOUNDS void sph_insert_hash_kernel(
    int B, int N, int N_rb, int M_buckets,
    real_t inv_H,
    const real_t* __restrict__ x,         // [B, N, 3]
    int* __restrict__ cell_head,          // [B, M_buckets]
    int* __restrict__ cell_next,          // [B, N + N_rb]
    int* __restrict__ cell_coord          // [B, N + N_rb, 3]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int i = idx - e * N;
    int off = idx * 3;

    int ix = (int)r_floor(x[off + 0] * inv_H);
    int iy = (int)r_floor(x[off + 1] * inv_H);
    int iz = (int)r_floor(x[off + 2] * inv_H);

    int tot = N + N_rb;
    int slot = e * tot + i;
    cell_coord[slot * 3 + 0] = ix;
    cell_coord[slot * 3 + 1] = iy;
    cell_coord[slot * 3 + 2] = iz;

    uint32_t bucket = sph_hash(ix, iy, iz, (uint32_t)(M_buckets - 1));
    int old = atomicExch(cell_head + e * M_buckets + (int)bucket, i);
    cell_next[slot] = old;
}

extern "C" __global__ SPH_LITE_BOUNDS void sph_sort_buckets_kernel(
    int B, int N, int N_rb, int M_buckets,
    int* __restrict__ cell_head,
    int* __restrict__ cell_next
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_b = B * M_buckets;
    if (idx >= total_b) return;
    int head = cell_head[idx];
    if (head == -1) return;
    int e = idx / M_buckets;
    int slot_base = e * (N + N_rb);
    if (cell_next[slot_base + head] == -1) return;

    int sorted = -1;
    int cur = head;
    while (cur != -1) {
        int nxt = cell_next[slot_base + cur];
        if (sorted == -1 || cur < sorted) {
            cell_next[slot_base + cur] = sorted;
            sorted = cur;
        } else {
            int p = sorted;
            while (cell_next[slot_base + p] != -1 && cell_next[slot_base + p] < cur) {
                p = cell_next[slot_base + p];
            }
            cell_next[slot_base + cur] = cell_next[slot_base + p];
            cell_next[slot_base + p] = cur;
        }
        cur = nxt;
    }
    cell_head[idx] = sorted;
}

extern "C" __global__ SPH_HOT_BOUNDS void sph_density_pressure_kernel(
    int B, int N, int N_rb, int M_buckets,
    real_t H, real_t inv_H, real_t sigma3,
    real_t m_fluid, real_t rho0, real_t B_eos, real_t gamma,
    const real_t* __restrict__ x,          // [B, N, 3]
    const real_t* __restrict__ rb_xw,      // [B, N_rb, 3] (nullable when N_rb == 0)
    const real_t* __restrict__ rb_vol,     // [N_rb]
    const int* __restrict__ cell_head,     // [B, M_buckets]
    const int* __restrict__ cell_next,     // [B, N + N_rb]
    const int* __restrict__ cell_coord,    // [B, N + N_rb, 3]
    const real_t* __restrict__ sdf_buf,
    real_t* __restrict__ rho_out,          // [B, N]
    real_t* __restrict__ press_out         // [B, N]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int i = idx - e * N;
    int tot = N + N_rb;
    int slot_base = e * tot;
    int hbase = e * M_buckets;
    int fbase = e * N;
    int rbbase = e * N_rb;
    int off = idx * 3;

    real_t xi0 = x[off + 0], xi1 = x[off + 1], xi2 = x[off + 2];
    int ix = cell_coord[(slot_base + i) * 3 + 0];
    int iy = cell_coord[(slot_base + i) * 3 + 1];
    int iz = cell_coord[(slot_base + i) * 3 + 2];
    uint32_t mask = (uint32_t)(M_buckets - 1);
    real_t H2 = H * H;

    real_t rho = R(0.0);
    for (int dx = -1; dx <= 1; ++dx) {
        int cx = ix + dx;
        for (int dy = -1; dy <= 1; ++dy) {
            int cy = iy + dy;
            for (int dz = -1; dz <= 1; ++dz) {
                int cz = iz + dz;
                uint32_t b = sph_hash(cx, cy, cz, mask);
                for (int j = _sph_ldi(cell_head + hbase + (int)b); j != -1; j = _sph_ldi(cell_next + slot_base + j)) {
                    int jslot = (slot_base + j) * 3;
                    if (_sph_ldi(cell_coord + jslot + 0) != cx ||
                        _sph_ldi(cell_coord + jslot + 1) != cy ||
                        _sph_ldi(cell_coord + jslot + 2) != cz) {
                        continue;
                    }
                    real_t rx, ry, rz, mj;
                    if (j < N) {
                        int joff = (fbase + j) * 3;
                        rx = xi0 - _sph_ld(x + joff + 0);
                        ry = xi1 - _sph_ld(x + joff + 1);
                        rz = xi2 - _sph_ld(x + joff + 2);
                        mj = m_fluid;
                    } else {
                        int k = j - N;
                        int koff = (rbbase + k) * 3;
                        rx = xi0 - _sph_ld(rb_xw + koff + 0);
                        ry = xi1 - _sph_ld(rb_xw + koff + 1);
                        rz = xi2 - _sph_ld(rb_xw + koff + 2);
                        mj = rho0 * _sph_ld(rb_vol + k);
                    }
                    real_t r2 = rx * rx + ry * ry + rz * rz;
                    if (r2 < H2) {
                        rho += mj * sph_W(r_sqrt(r2), inv_H, sigma3);
                    }
                }
            }
        }
    }

    // Analytical SDF world wall boundary volume contribution (lattice-calibrated offset +0.042*H)
    SdfHit hit = sdf_world_query(xi0, xi1, xi2, sdf_buf);
    if (hit.phi < H) {
        real_t d_psi = r_max(hit.phi, R(0.0)) * inv_H + R(0.042);
        rho += rho0 * sph_wall_psi(d_psi);
    }

    rho = r_max(rho, R(0.1) * rho0);
    rho_out[idx] = rho;
    press_out[idx] = sph_tait_pressure(rho, rho0, B_eos, gamma);
}

extern "C" __global__ SPH_HOT_BOUNDS void sph_forces_kernel(
    int B, int N, int N_rb, int N_b, int M_buckets,
    real_t H, real_t inv_H, real_t sigma3, real_t coh_norm,
    real_t m_fluid, real_t rho0, real_t cs,
    real_t alpha_visc, real_t nu_visc, real_t xsph_eps, real_t cohesion,
    real_t wall_nu, real_t rb_alpha, real_t rb_nu,
    real_t gx, real_t gy, real_t gz, real_t dt_sub,
    const real_t* __restrict__ x,           // [B, N, 3]
    const real_t* __restrict__ v,           // [B, N, 3]
    const real_t* __restrict__ rho_arr,     // [B, N]
    const real_t* __restrict__ press_arr,   // [B, N]
    const real_t* __restrict__ rb_xw,       // [B, N_rb, 3]
    const real_t* __restrict__ rb_vw,       // [B, N_rb, 3]
    const real_t* __restrict__ rb_vol,      // [N_rb]
    const int* __restrict__ rb_owner,       // [N_rb]
    const real_t* __restrict__ body_x,      // [B, N_b, 3]
    const real_t* __restrict__ body_m,      // [B, N_b]
    const int* __restrict__ cell_head,      // [B, M_buckets]
    const int* __restrict__ cell_next,      // [B, N + N_rb]
    const int* __restrict__ cell_coord,     // [B, N + N_rb, 3]
    const real_t* __restrict__ sdf_buf,
    real_t* __restrict__ acc_out,           // [B, N, 3]
    real_t* __restrict__ xsph_out,          // [B, N, 3]
    real_t* __restrict__ body_wrench_sub    // [B, N_b, 6] (nullable when N_rb == 0)
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int i = idx - e * N;
    int tot = N + N_rb;
    int slot_base = e * tot;
    int hbase = e * M_buckets;
    int fbase = e * N;
    int rbbase = e * N_rb;
    int off = idx * 3;

    real_t xi[3] = {x[off + 0], x[off + 1], x[off + 2]};
    real_t vi[3] = {v[off + 0], v[off + 1], v[off + 2]};
    real_t rhoi = rho_arr[idx];
    real_t pi = press_arr[idx];
    real_t pi_over_r2 = pi / (rhoi * rhoi);
    real_t inv_rho0_sq = R(1.0) / (rho0 * rho0);
    real_t inv_m = R(1.0) / m_fluid;
    real_t inv_dt = R(1.0) / r_max(dt_sub, R(1e-9));

    int ix = cell_coord[(slot_base + i) * 3 + 0];
    int iy = cell_coord[(slot_base + i) * 3 + 1];
    int iz = cell_coord[(slot_base + i) * 3 + 2];
    uint32_t mask = (uint32_t)(M_buckets - 1);

    real_t H2 = H * H;
    real_t h_half = R(0.5) * H;
    real_t eta2 = R(0.01) * h_half * h_half;

    real_t ai[3] = {gx, gy, gz};
    real_t dv_xsph[3] = {R(0.0), R(0.0), R(0.0)};

    for (int dx = -1; dx <= 1; ++dx) {
        int cx = ix + dx;
        for (int dy = -1; dy <= 1; ++dy) {
            int cy = iy + dy;
            for (int dz = -1; dz <= 1; ++dz) {
                int cz = iz + dz;
                uint32_t bkt = sph_hash(cx, cy, cz, mask);
                for (int j = _sph_ldi(cell_head + hbase + (int)bkt); j != -1; j = _sph_ldi(cell_next + slot_base + j)) {
                    if (j == i) continue;
                    int jslot = (slot_base + j) * 3;
                    if (_sph_ldi(cell_coord + jslot + 0) != cx ||
                        _sph_ldi(cell_coord + jslot + 1) != cy ||
                        _sph_ldi(cell_coord + jslot + 2) != cz) {
                        continue;
                    }
                    if (j < N) {
                        int jidx = fbase + j;
                        int joff = jidx * 3;
                        real_t rx = xi[0] - _sph_ld(x + joff + 0);
                        real_t ry = xi[1] - _sph_ld(x + joff + 1);
                        real_t rz = xi[2] - _sph_ld(x + joff + 2);
                        real_t r2 = rx * rx + ry * ry + rz * rz;
                        if (r2 >= H2 || r2 <= EPS_PIVOT) continue;
                        real_t r = r_sqrt(r2);
                        real_t rhoj = _sph_ld(rho_arr + jidx);
                        real_t pj = _sph_ld(press_arr + jidx);
                        real_t rho_bar = R(0.5) * (rhoi + rhoj);
                        real_t dW_r = sph_dW_over_r(r, inv_H, sigma3);

                        // 1. Symmetric Monaghan pressure gradient
                        real_t p_term = -(pi_over_r2 + pj / (rhoj * rhoj));

                        // 2. Symmetric viscosity (Monaghan artificial + Morris laminar)
                        real_t vx = vi[0] - _sph_ld(v + joff + 0);
                        real_t vy = vi[1] - _sph_ld(v + joff + 1);
                        real_t vz = vi[2] - _sph_ld(v + joff + 2);
                        real_t v_dot_x = vx * rx + vy * ry + vz * rz;
                        real_t visc_coeff = R(0.0);
                        if (alpha_visc > R(0.0) && v_dot_x < R(0.0)) {
                            real_t pi_ij = -(alpha_visc * h_half * cs * v_dot_x) / (rho_bar * (r2 + eta2));
                            visc_coeff -= pi_ij;
                        }
                        if (nu_visc > R(0.0)) {
                            visc_coeff += (R(10.0) * nu_visc * v_dot_x) / (rho_bar * (r2 + eta2));
                        }

                        real_t fac = m_fluid * (p_term + visc_coeff) * dW_r;
                        ai[0] += fac * rx;
                        ai[1] += fac * ry;
                        ai[2] += fac * rz;

                        // 3. Akinci (2013) symmetric pairwise cohesion / surface tension
                        if (cohesion > R(0.0)) {
                            real_t C_r = sph_cohesion_C(r, H, coh_norm);
                            real_t k_coh = -(cohesion * m_fluid * C_r * (rho0 / rho_bar)) / r;
                            ai[0] += k_coh * rx;
                            ai[1] += k_coh * ry;
                            ai[2] += k_coh * rz;
                        }

                        // 4. XSPH velocity smoothing (symmetric rho_bar -> exact momentum conservation)
                        if (xsph_eps > R(0.0)) {
                            real_t W_ij = sph_W(r, inv_H, sigma3);
                            real_t xs = xsph_eps * (m_fluid / rho_bar) * W_ij;
                            dv_xsph[0] -= xs * vx;
                            dv_xsph[1] -= xs * vy;
                            dv_xsph[2] -= xs * vz;
                        }
                    } else if (N_rb > 0) {
                        // Exact Akinci + Adami two-way rigid-body boundary particle coupling
                        int k = j - N;
                        int koff = (rbbase + k) * 3;
                        real_t rbx = _sph_ld(rb_xw + koff + 0);
                        real_t rby = _sph_ld(rb_xw + koff + 1);
                        real_t rbz = _sph_ld(rb_xw + koff + 2);
                        real_t rx = xi[0] - rbx;
                        real_t ry = xi[1] - rby;
                        real_t rz = xi[2] - rbz;
                        real_t r2 = rx * rx + ry * ry + rz * rz;
                        if (r2 >= H2 || r2 <= EPS_PIVOT) continue;
                        real_t r = r_sqrt(r2);
                        real_t mk = rho0 * _sph_ld(rb_vol + k);
                        real_t dW_r = sph_dW_over_r(r, inv_H, sigma3);

                        // Adami (2012) hydrostatic pressure extrapolation to rigid particle k
                        real_t pk = R(0.0);
                        if (pi > R(0.0)) {
                            real_t g_dot_d = -(gx * rx + gy * ry + gz * rz); // g . (x_k - x_i)
                            pk = r_max(R(0.0), pi + rhoi * g_dot_d);
                        }
                        real_t p_term = -(pi_over_r2 + pk * inv_rho0_sq);

                        real_t vx = vi[0] - _sph_ld(rb_vw + koff + 0);
                        real_t vy = vi[1] - _sph_ld(rb_vw + koff + 1);
                        real_t vz = vi[2] - _sph_ld(rb_vw + koff + 2);
                        real_t v_dot_x = vx * rx + vy * ry + vz * rz;
                        real_t rho_bar = R(0.5) * (rhoi + rho0);
                        real_t visc_coeff = R(0.0);
                        if (rb_alpha > R(0.0) && v_dot_x < R(0.0)) {
                            real_t pi_ik = -(rb_alpha * h_half * cs * v_dot_x) / (rho_bar * (r2 + eta2));
                            visc_coeff -= pi_ik;
                        }
                        if (rb_nu > R(0.0)) {
                            visc_coeff += (R(10.0) * rb_nu * v_dot_x) / (rho_bar * (r2 + eta2));
                        }

                        real_t fac = m_fluid * mk * (p_term + visc_coeff) * dW_r;
                        real_t F_k_to_i[3] = {fac * rx, fac * ry, fac * rz};

                        // Soft impenetrability guard if a fluid particle gets closer than 0.35*H
                        int owner = _sph_ldi(rb_owner + k);
                        real_t mb = (owner >= 0 && owner < N_b) ? _sph_ld(body_m + e * N_b + owner) : R(1e12);
                        real_t inv_mb = (mb > EPS_SAFE && mb < R(1e12)) ? (R(1.0) / mb) : R(0.0);
                        real_t m_eff = R(1.0) / (inv_m + inv_mb);
                        real_t r_min = R(0.35) * H;
                        if (r < r_min) {
                            real_t pen = r_min - r;
                            real_t inv_r = R(1.0) / r;
                            real_t vn = v_dot_x * inv_r;
                            real_t fn = R(0.15) * m_eff * inv_dt * (R(0.25) * pen * inv_dt + r_max(-vn, R(0.0)));
                            F_k_to_i[0] += fn * rx * inv_r;
                            F_k_to_i[1] += fn * ry * inv_r;
                            F_k_to_i[2] += fn * rz * inv_r;
                        }

                        // Apply +F to fluid particle i, and EXACT -F & torque to rigid body owner
                        ai[0] += F_k_to_i[0] * inv_m;
                        ai[1] += F_k_to_i[1] * inv_m;
                        ai[2] += F_k_to_i[2] * inv_m;

                        if (owner >= 0 && owner < N_b && body_wrench_sub != nullptr) {
                            int b_idx = e * N_b + owner;
                            real_t negF[3] = {-F_k_to_i[0], -F_k_to_i[1], -F_k_to_i[2]};
                            real_t r_lev[3] = {
                                rbx - _sph_ld(body_x + b_idx * 3 + 0),
                                rby - _sph_ld(body_x + b_idx * 3 + 1),
                                rbz - _sph_ld(body_x + b_idx * 3 + 2),
                            };
                            real_t tau[3];
                            cross3(r_lev, negF, tau);
                            real_t* wdst = body_wrench_sub + b_idx * 6;
                            atomic_add_real(wdst + 0, negF[0]);
                            atomic_add_real(wdst + 1, negF[1]);
                            atomic_add_real(wdst + 2, negF[2]);
                            atomic_add_real(wdst + 3, tau[0]);
                            atomic_add_real(wdst + 4, tau[1]);
                            atomic_add_real(wdst + 5, tau[2]);
                        }
                    }
                }
            }
        }
    }

    // Analytical ComposableSDFWorld boundary pressure, viscosity, and impenetrability
    SdfHit hit = sdf_world_query(xi[0], xi[1], xi[2], sdf_buf);
    if (hit.phi < H) {
        real_t r_wall = R(0.225) * H; // 0.45 * spacing: particle Voronoi half-width
        real_t phi_eff = r_max(hit.phi, r_wall);
        real_t Iw = sph_wall_I(phi_eff * inv_H);
        real_t n[3] = {hit.normal[0], hit.normal[1], hit.normal[2]};

        if (pi > R(0.0)) {
            real_t g_dot_n = gx * n[0] + gy * n[1] + gz * n[2];
            real_t pw = r_max(R(0.0), pi - rhoi * phi_eff * g_dot_n);
            real_t a_pres = (R(2.0) * pw / (rhoi * rhoi)) * rho0 * Iw * inv_H;
            ai[0] += a_pres * n[0];
            ai[1] += a_pres * n[1];
            ai[2] += a_pres * n[2];
        }

        if (wall_nu > R(0.0)) {
            real_t g_visc = r_min((R(2.0) * wall_nu * rho0 / rhoi) * Iw * inv_H, R(0.25) * inv_dt);
            ai[0] -= g_visc * vi[0];
            ai[1] -= g_visc * vi[1];
            ai[2] -= g_visc * vi[2];
        }

        if (hit.phi < r_wall) {
            real_t pen = r_wall - hit.phi;
            real_t vn = dot3(vi, n);
            real_t a_pen = R(0.30) * inv_dt * (R(0.35) * pen * inv_dt + r_max(-vn, R(0.0)));
            ai[0] += a_pen * n[0];
            ai[1] += a_pen * n[1];
            ai[2] += a_pen * n[2];
        }
    }

    acc_out[off + 0] = ai[0]; acc_out[off + 1] = ai[1]; acc_out[off + 2] = ai[2];
    xsph_out[off + 0] = dv_xsph[0]; xsph_out[off + 1] = dv_xsph[1]; xsph_out[off + 2] = dv_xsph[2];
}

extern "C" __global__ SPH_LITE_BOUNDS void sph_integrate_kernel(
    int B, int N,
    real_t dt_sub, real_t r_wall_clamp, real_t max_speed, real_t wall_restitution, real_t wall_friction,
    const real_t* __restrict__ acc_in,
    const real_t* __restrict__ xsph_in,
    const real_t* __restrict__ sdf_buf,
    real_t* __restrict__ x,
    real_t* __restrict__ v
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int off = idx * 3;

    real_t vx = v[off + 0] + dt_sub * acc_in[off + 0];
    real_t vy = v[off + 1] + dt_sub * acc_in[off + 1];
    real_t vz = v[off + 2] + dt_sub * acc_in[off + 2];

    if (max_speed > R(0.0)) {
        real_t sp2 = vx * vx + vy * vy + vz * vz;
        if (sp2 > max_speed * max_speed) {
            real_t sc = max_speed / r_sqrt(sp2);
            vx *= sc; vy *= sc; vz *= sc;
        }
    }

    real_t px = x[off + 0] + dt_sub * (vx + xsph_in[off + 0]);
    real_t py = x[off + 1] + dt_sub * (vy + xsph_in[off + 1]);
    real_t pz = x[off + 2] + dt_sub * (vz + xsph_in[off + 2]);

    // Hard SDF wall containment at particle Voronoi half-width so particles never sink into walls
    SdfHit hit = sdf_world_query(px, py, pz, sdf_buf);
    if (hit.phi < r_wall_clamp) {
        real_t pen = r_wall_clamp - hit.phi;
        real_t n0 = hit.normal[0], n1 = hit.normal[1], n2 = hit.normal[2];
        px += pen * n0;
        py += pen * n1;
        pz += pen * n2;
        real_t vn = vx * n0 + vy * n1 + vz * n2;
        if (vn < R(0.0)) {
            real_t jn = -(R(1.0) + wall_restitution) * vn;
            vx += jn * n0;
            vy += jn * n1;
            vz += jn * n2;
            if (wall_friction > R(0.0)) {
                real_t vn2 = vx * n0 + vy * n1 + vz * n2;
                real_t vt0 = vx - vn2 * n0;
                real_t vt1 = vy - vn2 * n1;
                real_t vt2 = vz - vn2 * n2;
                real_t keep = r_max(R(0.0), R(1.0) - wall_friction);
                vx = vn2 * n0 + keep * vt0;
                vy = vn2 * n1 + keep * vt1;
                vz = vn2 * n2 + keep * vt2;
            }
        }
    }

    v[off + 0] = vx; v[off + 1] = vy; v[off + 2] = vz;
    x[off + 0] = px; x[off + 1] = py; x[off + 2] = pz;
}

extern "C" __global__ SPH_LITE_BOUNDS void sph_integrate_bodies_kernel(
    int B, int N_b,
    real_t dt_sub, real_t gx, real_t gy, real_t gz, real_t lin_damp, real_t ang_damp,
    const real_t* __restrict__ body_m,        // [B, N_b]
    const real_t* __restrict__ body_inv_I,    // [B, N_b, 3] body-local diagonal inv inertia
    const real_t* __restrict__ body_wrench,   // [B, N_b, 6]
    real_t* __restrict__ body_x,              // [B, N_b, 3]
    real_t* __restrict__ body_q,              // [B, N_b, 4]
    real_t* __restrict__ body_v               // [B, N_b, 6]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N_b) return;
    real_t m = body_m[idx];
    if (m <= EPS_SAFE || m >= R(1e12)) return;

    int off3 = idx * 3;
    int off4 = idx * 4;
    int off6 = idx * 6;
    real_t inv_m = R(1.0) / m;
    real_t ld = R(1.0) / (R(1.0) + lin_damp * dt_sub);
    real_t ad = R(1.0) / (R(1.0) + ang_damp * dt_sub);

    real_t vx = (body_v[off6 + 0] + dt_sub * (gx + body_wrench[off6 + 0] * inv_m)) * ld;
    real_t vy = (body_v[off6 + 1] + dt_sub * (gy + body_wrench[off6 + 1] * inv_m)) * ld;
    real_t vz = (body_v[off6 + 2] + dt_sub * (gz + body_wrench[off6 + 2] * inv_m)) * ld;

    real_t q[4] = {body_q[off4 + 0], body_q[off4 + 1], body_q[off4 + 2], body_q[off4 + 3]};
    real_t Rm[9];
    qto_mat(q, Rm);
    real_t tw[3] = {body_wrench[off6 + 3], body_wrench[off6 + 4], body_wrench[off6 + 5]};
    real_t tb[3] = {
        Rm[0] * tw[0] + Rm[3] * tw[1] + Rm[6] * tw[2],
        Rm[1] * tw[0] + Rm[4] * tw[1] + Rm[7] * tw[2],
        Rm[2] * tw[0] + Rm[5] * tw[1] + Rm[8] * tw[2],
    };
    real_t ab[3] = {
        tb[0] * body_inv_I[off3 + 0],
        tb[1] * body_inv_I[off3 + 1],
        tb[2] * body_inv_I[off3 + 2],
    };
    real_t aw[3] = {
        Rm[0] * ab[0] + Rm[1] * ab[1] + Rm[2] * ab[2],
        Rm[3] * ab[0] + Rm[4] * ab[1] + Rm[5] * ab[2],
        Rm[6] * ab[0] + Rm[7] * ab[1] + Rm[8] * ab[2],
    };

    real_t wx = (body_v[off6 + 3] + dt_sub * aw[0]) * ad;
    real_t wy = (body_v[off6 + 4] + dt_sub * aw[1]) * ad;
    real_t wz = (body_v[off6 + 5] + dt_sub * aw[2]) * ad;

    body_v[off6 + 0] = vx; body_v[off6 + 1] = vy; body_v[off6 + 2] = vz;
    body_v[off6 + 3] = wx; body_v[off6 + 4] = wy; body_v[off6 + 5] = wz;

    body_x[off3 + 0] += dt_sub * vx;
    body_x[off3 + 1] += dt_sub * vy;
    body_x[off3 + 2] += dt_sub * vz;

    real_t wv[3] = {wx, wy, wz};
    real_t qn[4];
    qexp_step(q, wv, dt_sub, qn);
    body_q[off4 + 0] = qn[0]; body_q[off4 + 1] = qn[1]; body_q[off4 + 2] = qn[2]; body_q[off4 + 3] = qn[3];
}

// Direct sphere/capsule impulse coupling (compatible with GranularDemGpuSolver / MultiPhysicsWorld)
extern "C" __global__ SPH_HOT_BOUNDS void sph_couple_bodies_kernel(
    int B, int N, int N_b, int N_c,
    real_t dt_imp, real_t dt_wrench,
    real_t m_fluid, real_t r_fluid,
    real_t mu, real_t restitution,
    real_t k_user, real_t c_user,
    const real_t* __restrict__ body_x,
    const real_t* __restrict__ body_v,
    const real_t* __restrict__ body_r,
    const real_t* __restrict__ body_m,
    const real_t* __restrict__ cap_a,
    const real_t* __restrict__ cap_b,
    const real_t* __restrict__ cap_r,
    const int* __restrict__ cap_owner,
    const real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ body_wrench
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int off = idx * 3;

    real_t inv_m = R(1.0) / r_max(m_fluid, EPS_SAFE);
    real_t inv_dt_w = R(1.0) / r_max(dt_wrench, R(1e-12));
    real_t px[3] = {x[off + 0], x[off + 1], x[off + 2]};
    real_t pv[3] = {v[off + 0], v[off + 1], v[off + 2]};

    for (int b = 0; b < N_b; ++b) {
        int b_idx = e * N_b + b;
        real_t rb = body_r[b_idx];
        if (rb <= R(0.0)) continue;
        const real_t* bx = body_x + b_idx * 3;
        const real_t* bv = body_v + b_idx * 6;
        real_t mb = body_m[b_idx];
        real_t J[3], r_lev[3];
        if (eval_rigid_contact_impulse(
                px, pv, m_fluid, r_fluid,
                bx, bv, bv + 3, bx, rb, mb,
                dt_imp, mu, restitution, k_user, c_user, J, r_lev)) {
            pv[0] += J[0] * inv_m;
            pv[1] += J[1] * inv_m;
            pv[2] += J[2] * inv_m;
            real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
            real_t tau[3];
            cross3(r_lev, neg_F, tau);
            real_t* wdst = body_wrench + b_idx * 6;
            atomic_add_real(wdst + 0, neg_F[0]);
            atomic_add_real(wdst + 1, neg_F[1]);
            atomic_add_real(wdst + 2, neg_F[2]);
            atomic_add_real(wdst + 3, tau[0]);
            atomic_add_real(wdst + 4, tau[1]);
            atomic_add_real(wdst + 5, tau[2]);
        }
    }

    for (int c = 0; c < N_c; ++c) {
        int owner = cap_owner[c];
        if (owner < 0 || owner >= N_b) continue;
        real_t rc = cap_r[c];
        if (rc <= R(0.0)) continue;
        int c_idx = e * N_c + c;
        const real_t* ca = cap_a + c_idx * 3;
        const real_t* cb = cap_b + c_idx * 3;
        real_t ab[3] = {cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]};
        real_t ap[3] = {px[0] - ca[0], px[1] - ca[1], px[2] - ca[2]};
        real_t ab2 = dot3(ab, ab);
        real_t u = (ab2 > EPS_SAFE) ? r_clamp(dot3(ap, ab) / ab2, R(0.0), R(1.0)) : R(0.0);
        real_t closest[3] = {ca[0] + u * ab[0], ca[1] + u * ab[1], ca[2] + u * ab[2]};

        int b_idx = e * N_b + owner;
        const real_t* bx = body_x + b_idx * 3;
        const real_t* bv = body_v + b_idx * 6;
        real_t mb = body_m[b_idx];
        real_t J[3], r_lev[3];
        if (eval_rigid_contact_impulse(
                px, pv, m_fluid, r_fluid,
                bx, bv, bv + 3, closest, rc, mb,
                dt_imp, mu, restitution, k_user, c_user, J, r_lev)) {
            pv[0] += J[0] * inv_m;
            pv[1] += J[1] * inv_m;
            pv[2] += J[2] * inv_m;
            real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
            real_t tau[3];
            cross3(r_lev, neg_F, tau);
            real_t* wdst = body_wrench + b_idx * 6;
            atomic_add_real(wdst + 0, neg_F[0]);
            atomic_add_real(wdst + 1, neg_F[1]);
            atomic_add_real(wdst + 2, neg_F[2]);
            atomic_add_real(wdst + 3, tau[0]);
            atomic_add_real(wdst + 4, tau[1]);
            atomic_add_real(wdst + 5, tau[2]);
        }
    }

    v[off + 0] = pv[0]; v[off + 1] = pv[1]; v[off + 2] = pv[2];
}

// ===========================================================================
// DFSPH (Divergence-Free SPH, Bender & Koschier 2015/2017) + Vorticity Conf.
// ===========================================================================
extern "C" __global__ SPH_HOT_BOUNDS void sph_dfsph_density_alpha_kernel(
    int B, int N, int N_rb, int M_buckets,
    real_t H, real_t inv_H, real_t sigma3,
    real_t m_fluid, real_t rho0,
    const real_t* __restrict__ x,          // [B, N, 3]
    const real_t* __restrict__ rb_xw,      // [B, N_rb, 3]
    const real_t* __restrict__ rb_vol,     // [N_rb]
    const int* __restrict__ cell_head,     // [B, M_buckets]
    const int* __restrict__ cell_next,     // [B, N + N_rb]
    const int* __restrict__ cell_coord,    // [B, N + N_rb, 3]
    const real_t* __restrict__ sdf_buf,
    real_t* __restrict__ rho_out,          // [B, N]
    real_t* __restrict__ alpha_out         // [B, N]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int i = idx - e * N;
    int tot = N + N_rb;
    int slot_base = e * tot;
    int hbase = e * M_buckets;
    int fbase = e * N;
    int rbbase = e * N_rb;
    int off = idx * 3;

    real_t xi0 = x[off + 0], xi1 = x[off + 1], xi2 = x[off + 2];
    int ix = cell_coord[(slot_base + i) * 3 + 0];
    int iy = cell_coord[(slot_base + i) * 3 + 1];
    int iz = cell_coord[(slot_base + i) * 3 + 2];
    uint32_t mask = (uint32_t)(M_buckets - 1);
    real_t H2 = H * H;

    real_t rho = R(0.0);
    real_t sgrad[3] = {R(0.0), R(0.0), R(0.0)};
    real_t sgrad2 = R(0.0);

    for (int dx = -1; dx <= 1; ++dx) {
        int cx = ix + dx;
        for (int dy = -1; dy <= 1; ++dy) {
            int cy = iy + dy;
            for (int dz = -1; dz <= 1; ++dz) {
                int cz = iz + dz;
                uint32_t b = sph_hash(cx, cy, cz, mask);
                for (int j = _sph_ldi(cell_head + hbase + (int)b); j != -1; j = _sph_ldi(cell_next + slot_base + j)) {
                    int jslot = (slot_base + j) * 3;
                    if (_sph_ldi(cell_coord + jslot + 0) != cx ||
                        _sph_ldi(cell_coord + jslot + 1) != cy ||
                        _sph_ldi(cell_coord + jslot + 2) != cz) {
                        continue;
                    }
                    real_t rx, ry, rz, mj;
                    if (j < N) {
                        int joff = (fbase + j) * 3;
                        rx = xi0 - _sph_ld(x + joff + 0);
                        ry = xi1 - _sph_ld(x + joff + 1);
                        rz = xi2 - _sph_ld(x + joff + 2);
                        mj = m_fluid;
                    } else {
                        int k = j - N;
                        int koff = (rbbase + k) * 3;
                        rx = xi0 - _sph_ld(rb_xw + koff + 0);
                        ry = xi1 - _sph_ld(rb_xw + koff + 1);
                        rz = xi2 - _sph_ld(rb_xw + koff + 2);
                        mj = rho0 * _sph_ld(rb_vol + k);
                    }
                    real_t r2 = rx * rx + ry * ry + rz * rz;
                    if (r2 < H2) {
                        real_t r = r_sqrt(r2);
                        rho += mj * sph_W(r, inv_H, sigma3);
                        if (r2 > EPS_PIVOT) {
                            real_t dW_r = sph_dW_over_r(r, inv_H, sigma3);
                            real_t gx_ = mj * dW_r * rx;
                            real_t gy_ = mj * dW_r * ry;
                            real_t gz_ = mj * dW_r * rz;
                            sgrad[0] += gx_;
                            sgrad[1] += gy_;
                            sgrad[2] += gz_;
                            if (j < N) {
                                sgrad2 += gx_ * gx_ + gy_ * gy_ + gz_ * gz_;
                            }
                        }
                    }
                }
            }
        }
    }

    SdfHit hit = sdf_world_query(xi0, xi1, xi2, sdf_buf);
    if (hit.phi < H) {
        real_t d_psi = r_max(hit.phi, R(0.0)) * inv_H + R(0.042);
        rho += rho0 * sph_wall_psi(d_psi);
        real_t r_wall = R(0.225) * H;
        real_t phi_eff = r_max(hit.phi, r_wall);
        real_t wg = rho0 * sph_wall_I(phi_eff * inv_H) * inv_H;
        sgrad[0] -= wg * hit.normal[0];
        sgrad[1] -= wg * hit.normal[1];
        sgrad[2] -= wg * hit.normal[2];
    }

    rho_out[idx] = r_max(rho, R(0.1) * rho0);
    real_t rho_h = rho0 * inv_H;
    real_t denom_floor = R(1e-4) * rho_h * rho_h;
    real_t denom = r_max(dot3(sgrad, sgrad) + sgrad2, denom_floor);
    alpha_out[idx] = R(1.0) / denom;
}

extern "C" __global__ SPH_HOT_BOUNDS void sph_dfsph_vorticity_kernel(
    int B, int N, int N_rb, int M_buckets,
    real_t H, real_t inv_H, real_t sigma3, real_t m_fluid,
    const real_t* __restrict__ x,          // [B, N, 3]
    const real_t* __restrict__ v,          // [B, N, 3]
    const real_t* __restrict__ rho_arr,    // [B, N]
    const int* __restrict__ cell_head,
    const int* __restrict__ cell_next,
    const int* __restrict__ cell_coord,
    real_t* __restrict__ vort_out          // [B, N, 3]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int i = idx - e * N;
    int tot = N + N_rb;
    int slot_base = e * tot;
    int hbase = e * M_buckets;
    int fbase = e * N;
    int off = idx * 3;

    real_t xi[3] = {x[off + 0], x[off + 1], x[off + 2]};
    real_t vi[3] = {v[off + 0], v[off + 1], v[off + 2]};
    int ix = cell_coord[(slot_base + i) * 3 + 0];
    int iy = cell_coord[(slot_base + i) * 3 + 1];
    int iz = cell_coord[(slot_base + i) * 3 + 2];
    uint32_t mask = (uint32_t)(M_buckets - 1);
    real_t H2 = H * H;
    real_t wi[3] = {R(0.0), R(0.0), R(0.0)};

    for (int dx = -1; dx <= 1; ++dx) {
        int cx = ix + dx;
        for (int dy = -1; dy <= 1; ++dy) {
            int cy = iy + dy;
            for (int dz = -1; dz <= 1; ++dz) {
                int cz = iz + dz;
                uint32_t bkt = sph_hash(cx, cy, cz, mask);
                for (int j = _sph_ldi(cell_head + hbase + (int)bkt); j != -1; j = _sph_ldi(cell_next + slot_base + j)) {
                    if (j == i || j >= N) continue;
                    int jslot = (slot_base + j) * 3;
                    if (_sph_ldi(cell_coord + jslot + 0) != cx ||
                        _sph_ldi(cell_coord + jslot + 1) != cy ||
                        _sph_ldi(cell_coord + jslot + 2) != cz) {
                        continue;
                    }
                    int jidx = fbase + j;
                    int joff = jidx * 3;
                    real_t rx = xi[0] - _sph_ld(x + joff + 0);
                    real_t ry = xi[1] - _sph_ld(x + joff + 1);
                    real_t rz = xi[2] - _sph_ld(x + joff + 2);
                    real_t r2 = rx * rx + ry * ry + rz * rz;
                    if (r2 >= H2 || r2 <= EPS_PIVOT) continue;
                    real_t dW_r = sph_dW_over_r(r_sqrt(r2), inv_H, sigma3);
                    real_t vol_j = m_fluid / _sph_ld(rho_arr + jidx);
                    real_t dv[3] = {
                        vi[0] - _sph_ld(v + joff + 0),
                        vi[1] - _sph_ld(v + joff + 1),
                        vi[2] - _sph_ld(v + joff + 2),
                    };
                    real_t gw[3] = {dW_r * rx, dW_r * ry, dW_r * rz};
                    real_t cr[3];
                    cross3(dv, gw, cr);
                    wi[0] += vol_j * cr[0];
                    wi[1] += vol_j * cr[1];
                    wi[2] += vol_j * cr[2];
                }
            }
        }
    }
    vort_out[off + 0] = wi[0];
    vort_out[off + 1] = wi[1];
    vort_out[off + 2] = wi[2];
}

extern "C" __global__ SPH_HOT_BOUNDS void sph_dfsph_nonpressure_kernel(
    int B, int N, int N_rb, int N_b, int M_buckets,
    real_t H, real_t inv_H, real_t sigma3, real_t coh_norm,
    real_t m_fluid, real_t rho0, real_t cs,
    real_t alpha_visc, real_t nu_visc, real_t xsph_eps, real_t cohesion,
    real_t wall_nu, real_t rb_alpha, real_t rb_nu, real_t vort_eps,
    real_t gx, real_t gy, real_t gz, real_t dt_sub, real_t max_speed,
    const real_t* __restrict__ x,           // [B, N, 3]
    const real_t* __restrict__ rho_arr,     // [B, N]
    const real_t* __restrict__ vort_arr,    // [B, N, 3] (nullable)
    const real_t* __restrict__ v_in,        // [B, N, 3] (read-only for race-free __ldg)
    const real_t* __restrict__ rb_xw,       // [B, N_rb, 3]
    const real_t* __restrict__ rb_vw,       // [B, N_rb, 3]
    const real_t* __restrict__ rb_vol,      // [N_rb]
    const int* __restrict__ rb_owner,       // [N_rb]
    const real_t* __restrict__ body_x,      // [B, N_b, 3]
    const real_t* __restrict__ body_m,      // [B, N_b]
    const int* __restrict__ cell_head,
    const int* __restrict__ cell_next,
    const int* __restrict__ cell_coord,
    const real_t* __restrict__ sdf_buf,
    real_t* __restrict__ v_out,             // [B, N, 3]
    real_t* __restrict__ xsph_out,          // [B, N, 3]
    real_t* __restrict__ body_wrench_sub    // [B, N_b, 6]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int i = idx - e * N;
    int tot = N + N_rb;
    int slot_base = e * tot;
    int hbase = e * M_buckets;
    int fbase = e * N;
    int rbbase = e * N_rb;
    int off = idx * 3;

    real_t xi[3] = {x[off + 0], x[off + 1], x[off + 2]};
    real_t vi[3] = {v_in[off + 0], v_in[off + 1], v_in[off + 2]};
    real_t rhoi = rho_arr[idx];
    real_t inv_m = R(1.0) / m_fluid;
    real_t inv_dt = R(1.0) / r_max(dt_sub, R(1e-9));

    real_t wi[3] = {R(0.0), R(0.0), R(0.0)};
    real_t wi_norm = R(0.0);
    bool use_vort = (vort_eps > R(0.0)) && (vort_arr != nullptr);
    if (use_vort) {
        wi[0] = vort_arr[off + 0]; wi[1] = vort_arr[off + 1]; wi[2] = vort_arr[off + 2];
        wi_norm = norm3(wi);
    }

    int ix = cell_coord[(slot_base + i) * 3 + 0];
    int iy = cell_coord[(slot_base + i) * 3 + 1];
    int iz = cell_coord[(slot_base + i) * 3 + 2];
    uint32_t mask = (uint32_t)(M_buckets - 1);

    real_t H2 = H * H;
    real_t h_half = R(0.5) * H;
    real_t eta2 = R(0.01) * h_half * h_half;

    real_t ai[3] = {gx, gy, gz};
    real_t dv_xsph[3] = {R(0.0), R(0.0), R(0.0)};
    real_t eta_vort[3] = {R(0.0), R(0.0), R(0.0)};

    for (int dx = -1; dx <= 1; ++dx) {
        int cx = ix + dx;
        for (int dy = -1; dy <= 1; ++dy) {
            int cy = iy + dy;
            for (int dz = -1; dz <= 1; ++dz) {
                int cz = iz + dz;
                uint32_t bkt = sph_hash(cx, cy, cz, mask);
                for (int j = _sph_ldi(cell_head + hbase + (int)bkt); j != -1; j = _sph_ldi(cell_next + slot_base + j)) {
                    if (j == i) continue;
                    int jslot = (slot_base + j) * 3;
                    if (_sph_ldi(cell_coord + jslot + 0) != cx ||
                        _sph_ldi(cell_coord + jslot + 1) != cy ||
                        _sph_ldi(cell_coord + jslot + 2) != cz) {
                        continue;
                    }
                    if (j < N) {
                        int jidx = fbase + j;
                        int joff = jidx * 3;
                        real_t rx = xi[0] - _sph_ld(x + joff + 0);
                        real_t ry = xi[1] - _sph_ld(x + joff + 1);
                        real_t rz = xi[2] - _sph_ld(x + joff + 2);
                        real_t r2 = rx * rx + ry * ry + rz * rz;
                        if (r2 >= H2 || r2 <= EPS_PIVOT) continue;
                        real_t r = r_sqrt(r2);
                        real_t rhoj = _sph_ld(rho_arr + jidx);
                        real_t rho_bar = R(0.5) * (rhoi + rhoj);
                        real_t dW_r = sph_dW_over_r(r, inv_H, sigma3);

                        real_t vx = vi[0] - _sph_ld(v_in + joff + 0);
                        real_t vy = vi[1] - _sph_ld(v_in + joff + 1);
                        real_t vz = vi[2] - _sph_ld(v_in + joff + 2);
                        real_t v_dot_x = vx * rx + vy * ry + vz * rz;
                        real_t visc_coeff = R(0.0);
                        if (alpha_visc > R(0.0) && v_dot_x < R(0.0)) {
                            real_t pi_ij = -(alpha_visc * h_half * cs * v_dot_x) / (rho_bar * (r2 + eta2));
                            visc_coeff -= pi_ij;
                        }
                        if (nu_visc > R(0.0)) {
                            visc_coeff += (R(10.0) * nu_visc * v_dot_x) / (rho_bar * (r2 + eta2));
                        }
                        if (visc_coeff != R(0.0)) {
                            real_t fac = m_fluid * visc_coeff * dW_r;
                            ai[0] += fac * rx; ai[1] += fac * ry; ai[2] += fac * rz;
                        }

                        if (cohesion > R(0.0)) {
                            real_t C_r = sph_cohesion_C(r, H, coh_norm);
                            real_t k_coh = -(cohesion * m_fluid * C_r * (rho0 / rho_bar)) / r;
                            ai[0] += k_coh * rx; ai[1] += k_coh * ry; ai[2] += k_coh * rz;
                        }

                        if (xsph_eps > R(0.0)) {
                            real_t W_ij = sph_W(r, inv_H, sigma3);
                            real_t xs = xsph_eps * (m_fluid / rho_bar) * W_ij;
                            dv_xsph[0] -= xs * vx; dv_xsph[1] -= xs * vy; dv_xsph[2] -= xs * vz;
                        }

                        if (use_vort) {
                            real_t wjx = _sph_ld(vort_arr + joff + 0);
                            real_t wjy = _sph_ld(vort_arr + joff + 1);
                            real_t wjz = _sph_ld(vort_arr + joff + 2);
                            real_t wj_norm = r_sqrt(wjx * wjx + wjy * wjy + wjz * wjz);
                            real_t vg = (m_fluid / rhoj) * (wj_norm - wi_norm) * dW_r;
                            eta_vort[0] += vg * rx; eta_vort[1] += vg * ry; eta_vort[2] += vg * rz;
                        }
                    } else if (N_rb > 0) {
                        int k = j - N;
                        int koff = (rbbase + k) * 3;
                        real_t rbx = _sph_ld(rb_xw + koff + 0);
                        real_t rby = _sph_ld(rb_xw + koff + 1);
                        real_t rbz = _sph_ld(rb_xw + koff + 2);
                        real_t rx = xi[0] - rbx;
                        real_t ry = xi[1] - rby;
                        real_t rz = xi[2] - rbz;
                        real_t r2 = rx * rx + ry * ry + rz * rz;
                        if (r2 >= H2 || r2 <= EPS_PIVOT) continue;
                        real_t r = r_sqrt(r2);
                        real_t mk = rho0 * _sph_ld(rb_vol + k);
                        real_t dW_r = sph_dW_over_r(r, inv_H, sigma3);

                        real_t vx = vi[0] - _sph_ld(rb_vw + koff + 0);
                        real_t vy = vi[1] - _sph_ld(rb_vw + koff + 1);
                        real_t vz = vi[2] - _sph_ld(rb_vw + koff + 2);
                        real_t v_dot_x = vx * rx + vy * ry + vz * rz;
                        real_t rho_bar = R(0.5) * (rhoi + rho0);
                        real_t visc_coeff = R(0.0);
                        if (rb_alpha > R(0.0) && v_dot_x < R(0.0)) {
                            real_t pi_ik = -(rb_alpha * h_half * cs * v_dot_x) / (rho_bar * (r2 + eta2));
                            visc_coeff -= pi_ik;
                        }
                        if (rb_nu > R(0.0)) {
                            visc_coeff += (R(10.0) * rb_nu * v_dot_x) / (rho_bar * (r2 + eta2));
                        }
                        real_t fac = m_fluid * mk * visc_coeff * dW_r;
                        real_t F_k_to_i[3] = {fac * rx, fac * ry, fac * rz};

                        int owner = _sph_ldi(rb_owner + k);
                        real_t mb = (owner >= 0 && owner < N_b) ? _sph_ld(body_m + e * N_b + owner) : R(1e12);
                        real_t inv_mb = (mb > EPS_SAFE && mb < R(1e12)) ? (R(1.0) / mb) : R(0.0);
                        real_t m_eff = R(1.0) / (inv_m + inv_mb);
                        real_t r_min = R(0.35) * H;
                        if (r < r_min) {
                            real_t pen = r_min - r;
                            real_t inv_r = R(1.0) / r;
                            real_t vn = v_dot_x * inv_r;
                            real_t fn = R(0.15) * m_eff * inv_dt * (R(0.25) * pen * inv_dt + r_max(-vn, R(0.0)));
                            F_k_to_i[0] += fn * rx * inv_r;
                            F_k_to_i[1] += fn * ry * inv_r;
                            F_k_to_i[2] += fn * rz * inv_r;
                        }

                        ai[0] += F_k_to_i[0] * inv_m;
                        ai[1] += F_k_to_i[1] * inv_m;
                        ai[2] += F_k_to_i[2] * inv_m;

                        if (owner >= 0 && owner < N_b && body_wrench_sub != nullptr) {
                            int b_idx = e * N_b + owner;
                            real_t negF[3] = {-F_k_to_i[0], -F_k_to_i[1], -F_k_to_i[2]};
                            real_t r_lev[3] = {
                                rbx - _sph_ld(body_x + b_idx * 3 + 0),
                                rby - _sph_ld(body_x + b_idx * 3 + 1),
                                rbz - _sph_ld(body_x + b_idx * 3 + 2),
                            };
                            real_t tau[3];
                            cross3(r_lev, negF, tau);
                            real_t* wdst = body_wrench_sub + b_idx * 6;
                            atomic_add_real(wdst + 0, negF[0]);
                            atomic_add_real(wdst + 1, negF[1]);
                            atomic_add_real(wdst + 2, negF[2]);
                            atomic_add_real(wdst + 3, tau[0]);
                            atomic_add_real(wdst + 4, tau[1]);
                            atomic_add_real(wdst + 5, tau[2]);
                        }
                    }
                }
            }
        }
    }

    if (use_vort) {
        real_t eta_mag = norm3(eta_vort);
        if (eta_mag > EPS_NORM) {
            real_t N_v[3] = {eta_vort[0] / eta_mag, eta_vort[1] / eta_mag, eta_vort[2] / eta_mag};
            real_t cv[3];
            cross3(N_v, wi, cv);
            real_t av[3] = {vort_eps * cv[0], vort_eps * cv[1], vort_eps * cv[2]};
            real_t av_mag = norm3(av);
            real_t av_cap = R(0.25) * norm3(vi) * inv_dt + R(5.0);
            if (av_mag > av_cap) {
                real_t sc = av_cap / av_mag;
                av[0] *= sc; av[1] *= sc; av[2] *= sc;
            }
            ai[0] += av[0]; ai[1] += av[1]; ai[2] += av[2];
        }
    }

    SdfHit hit = sdf_world_query(xi[0], xi[1], xi[2], sdf_buf);
    if (hit.phi < H) {
        real_t r_wall = R(0.225) * H;
        real_t phi_eff = r_max(hit.phi, r_wall);
        real_t Iw = sph_wall_I(phi_eff * inv_H);
        real_t n[3] = {hit.normal[0], hit.normal[1], hit.normal[2]};
        if (wall_nu > R(0.0)) {
            real_t g_visc = r_min((R(2.0) * wall_nu * rho0 / rhoi) * Iw * inv_H, R(0.25) * inv_dt);
            ai[0] -= g_visc * vi[0]; ai[1] -= g_visc * vi[1]; ai[2] -= g_visc * vi[2];
        }
        if (hit.phi < r_wall) {
            real_t pen = r_wall - hit.phi;
            real_t vn = dot3(vi, n);
            real_t a_pen = R(0.30) * inv_dt * (R(0.35) * pen * inv_dt + r_max(-vn, R(0.0)));
            ai[0] += a_pen * n[0]; ai[1] += a_pen * n[1]; ai[2] += a_pen * n[2];
        }
    }

    real_t vnx = vi[0] + dt_sub * ai[0];
    real_t vny = vi[1] + dt_sub * ai[1];
    real_t vnz = vi[2] + dt_sub * ai[2];
    if (max_speed > R(0.0)) {
        real_t sp2 = vnx * vnx + vny * vny + vnz * vnz;
        if (sp2 > max_speed * max_speed) {
            real_t sc = max_speed / r_sqrt(sp2);
            vnx *= sc; vny *= sc; vnz *= sc;
        }
    }
    v_out[off + 0] = vnx; v_out[off + 1] = vny; v_out[off + 2] = vnz;
    xsph_out[off + 0] = dv_xsph[0]; xsph_out[off + 1] = dv_xsph[1]; xsph_out[off + 2] = dv_xsph[2];
}

__device__ __forceinline__ real_t sph_eval_drho_device(
    int i, int e, int N, int N_rb, int M_buckets,
    real_t H, real_t inv_H, real_t sigma3, real_t m_fluid, real_t rho0,
    const real_t* __restrict__ x,
    const real_t* __restrict__ v,
    const real_t* __restrict__ rb_xw,
    const real_t* __restrict__ rb_vw,
    const real_t* __restrict__ rb_vol,
    const int* __restrict__ cell_head,
    const int* __restrict__ cell_next,
    const int* __restrict__ cell_coord,
    const real_t* __restrict__ sdf_buf
) {
    int tot = N + N_rb;
    int slot_base = e * tot;
    int hbase = e * M_buckets;
    int fbase = e * N;
    int rbbase = e * N_rb;
    int off = (fbase + i) * 3;
    real_t xi[3] = {x[off + 0], x[off + 1], x[off + 2]};
    real_t vi[3] = {v[off + 0], v[off + 1], v[off + 2]};

    int ix = cell_coord[(slot_base + i) * 3 + 0];
    int iy = cell_coord[(slot_base + i) * 3 + 1];
    int iz = cell_coord[(slot_base + i) * 3 + 2];
    uint32_t mask = (uint32_t)(M_buckets - 1);
    real_t H2 = H * H;
    real_t drho = R(0.0);

    for (int dx = -1; dx <= 1; ++dx) {
        int cx = ix + dx;
        for (int dy = -1; dy <= 1; ++dy) {
            int cy = iy + dy;
            for (int dz = -1; dz <= 1; ++dz) {
                int cz = iz + dz;
                uint32_t bkt = sph_hash(cx, cy, cz, mask);
                for (int j = _sph_ldi(cell_head + hbase + (int)bkt); j != -1; j = _sph_ldi(cell_next + slot_base + j)) {
                    if (j == i) continue;
                    int jslot = (slot_base + j) * 3;
                    if (_sph_ldi(cell_coord + jslot + 0) != cx ||
                        _sph_ldi(cell_coord + jslot + 1) != cy ||
                        _sph_ldi(cell_coord + jslot + 2) != cz) {
                        continue;
                    }
                    real_t rx, ry, rz, vx, vy, vz, mj;
                    if (j < N) {
                        int joff = (fbase + j) * 3;
                        rx = xi[0] - _sph_ld(x + joff + 0); ry = xi[1] - _sph_ld(x + joff + 1); rz = xi[2] - _sph_ld(x + joff + 2);
                        vx = vi[0] - _sph_ld(v + joff + 0); vy = vi[1] - _sph_ld(v + joff + 1); vz = vi[2] - _sph_ld(v + joff + 2);
                        mj = m_fluid;
                    } else {
                        int k = j - N;
                        int koff = (rbbase + k) * 3;
                        rx = xi[0] - _sph_ld(rb_xw + koff + 0); ry = xi[1] - _sph_ld(rb_xw + koff + 1); rz = xi[2] - _sph_ld(rb_xw + koff + 2);
                        vx = vi[0] - _sph_ld(rb_vw + koff + 0); vy = vi[1] - _sph_ld(rb_vw + koff + 1); vz = vi[2] - _sph_ld(rb_vw + koff + 2);
                        mj = rho0 * _sph_ld(rb_vol + k);
                    }
                    real_t r2 = rx * rx + ry * ry + rz * rz;
                    if (r2 < H2 && r2 > EPS_PIVOT) {
                        real_t dW_r = sph_dW_over_r(r_sqrt(r2), inv_H, sigma3);
                        drho += mj * dW_r * (vx * rx + vy * ry + vz * rz);
                    }
                }
            }
        }
    }

    SdfHit hit = sdf_world_query(xi[0], xi[1], xi[2], sdf_buf);
    if (hit.phi < H) {
        real_t r_wall = R(0.225) * H;
        real_t phi_eff = r_max(hit.phi, r_wall);
        real_t wg = rho0 * sph_wall_I(phi_eff * inv_H) * inv_H;
        real_t vn = vi[0] * hit.normal[0] + vi[1] * hit.normal[1] + vi[2] * hit.normal[2];
        drho -= wg * vn;
    }
    return drho;
}

extern "C" __global__ SPH_HOT_BOUNDS void sph_dfsph_density_err_kernel(
    int B, int N, int N_rb, int M_buckets,
    real_t H, real_t inv_H, real_t sigma3,
    real_t m_fluid, real_t rho0, real_t dt_sub, real_t omega,
    const real_t* __restrict__ x,
    const real_t* __restrict__ v,
    const real_t* __restrict__ rho_arr,
    const real_t* __restrict__ alpha_arr,
    const real_t* __restrict__ rb_xw,
    const real_t* __restrict__ rb_vw,
    const real_t* __restrict__ rb_vol,
    const int* __restrict__ cell_head,
    const int* __restrict__ cell_next,
    const int* __restrict__ cell_coord,
    const real_t* __restrict__ sdf_buf,
    real_t* __restrict__ kappa_out,
    real_t* __restrict__ press_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int i = idx - e * N;
    real_t drho = sph_eval_drho_device(
        i, e, N, N_rb, M_buckets, H, inv_H, sigma3, m_fluid, rho0,
        x, v, rb_xw, rb_vw, rb_vol, cell_head, cell_next, cell_coord, sdf_buf
    );
    real_t rho_i = rho_arr[idx];
    real_t rho_star = rho_i + dt_sub * drho;
    real_t err = r_max(rho_star - rho0, R(0.0));
    real_t inv_h2 = R(1.0) / r_max(dt_sub * dt_sub, R(1e-18));
    real_t kap = omega * err * inv_h2 * alpha_arr[idx];
    kappa_out[idx] = kap;
    press_out[idx] += rho_i * rho_i * kap;
}

extern "C" __global__ SPH_HOT_BOUNDS void sph_dfsph_div_err_kernel(
    int B, int N, int N_rb, int M_buckets,
    real_t H, real_t inv_H, real_t sigma3,
    real_t m_fluid, real_t rho0, real_t dt_sub, real_t omega,
    const real_t* __restrict__ x,
    const real_t* __restrict__ v,
    const real_t* __restrict__ rho_arr,
    const real_t* __restrict__ alpha_arr,
    const real_t* __restrict__ rb_xw,
    const real_t* __restrict__ rb_vw,
    const real_t* __restrict__ rb_vol,
    const int* __restrict__ cell_head,
    const int* __restrict__ cell_next,
    const int* __restrict__ cell_coord,
    const real_t* __restrict__ sdf_buf,
    real_t* __restrict__ kappa_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    real_t rho_i = rho_arr[idx];
    if (rho_i < R(0.75) * rho0) {
        kappa_out[idx] = R(0.0);
        return;
    }
    int e = idx / N;
    int i = idx - e * N;
    real_t drho = sph_eval_drho_device(
        i, e, N, N_rb, M_buckets, H, inv_H, sigma3, m_fluid, rho0,
        x, v, rb_xw, rb_vw, rb_vol, cell_head, cell_next, cell_coord, sdf_buf
    );
    if (drho <= R(0.0)) {
        kappa_out[idx] = R(0.0);
        return;
    }
    real_t inv_h = R(1.0) / r_max(dt_sub, R(1e-9));
    kappa_out[idx] = omega * drho * inv_h * alpha_arr[idx];
}

extern "C" __global__ SPH_HOT_BOUNDS void sph_dfsph_pressure_vel_kernel(
    int B, int N, int N_rb, int N_b, int M_buckets,
    real_t H, real_t inv_H, real_t sigma3,
    real_t m_fluid, real_t rho0, real_t dt_sub, real_t max_speed,
    const real_t* __restrict__ x,
    const real_t* __restrict__ kappa_arr,
    const real_t* __restrict__ rb_xw,
    const real_t* __restrict__ rb_vol,
    const int* __restrict__ rb_owner,
    const real_t* __restrict__ body_x,
    const int* __restrict__ cell_head,
    const int* __restrict__ cell_next,
    const int* __restrict__ cell_coord,
    const real_t* __restrict__ sdf_buf,
    real_t* __restrict__ v,
    real_t* __restrict__ body_wrench_sub
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int i = idx - e * N;
    int tot = N + N_rb;
    int slot_base = e * tot;
    int hbase = e * M_buckets;
    int fbase = e * N;
    int rbbase = e * N_rb;
    int off = idx * 3;

    real_t ki = kappa_arr[idx];
    real_t xi[3] = {x[off + 0], x[off + 1], x[off + 2]};
    int ix = cell_coord[(slot_base + i) * 3 + 0];
    int iy = cell_coord[(slot_base + i) * 3 + 1];
    int iz = cell_coord[(slot_base + i) * 3 + 2];
    uint32_t mask = (uint32_t)(M_buckets - 1);
    real_t H2 = H * H;
    real_t dv[3] = {R(0.0), R(0.0), R(0.0)};

    for (int dx = -1; dx <= 1; ++dx) {
        int cx = ix + dx;
        for (int dy = -1; dy <= 1; ++dy) {
            int cy = iy + dy;
            for (int dz = -1; dz <= 1; ++dz) {
                int cz = iz + dz;
                uint32_t bkt = sph_hash(cx, cy, cz, mask);
                for (int j = _sph_ldi(cell_head + hbase + (int)bkt); j != -1; j = _sph_ldi(cell_next + slot_base + j)) {
                    if (j == i) continue;
                    int jslot = (slot_base + j) * 3;
                    if (_sph_ldi(cell_coord + jslot + 0) != cx ||
                        _sph_ldi(cell_coord + jslot + 1) != cy ||
                        _sph_ldi(cell_coord + jslot + 2) != cz) {
                        continue;
                    }
                    if (j < N) {
                        int jidx = fbase + j;
                        real_t kj = _sph_ld(kappa_arr + jidx);
                        if (ki + kj <= R(0.0)) continue;
                        int joff = jidx * 3;
                        real_t rx = xi[0] - _sph_ld(x + joff + 0);
                        real_t ry = xi[1] - _sph_ld(x + joff + 1);
                        real_t rz = xi[2] - _sph_ld(x + joff + 2);
                        real_t r2 = rx * rx + ry * ry + rz * rz;
                        if (r2 >= H2 || r2 <= EPS_PIVOT) continue;
                        real_t dW_r = sph_dW_over_r(r_sqrt(r2), inv_H, sigma3);
                        real_t fac = -dt_sub * m_fluid * (ki + kj) * dW_r;
                        dv[0] += fac * rx; dv[1] += fac * ry; dv[2] += fac * rz;
                    } else if (N_rb > 0 && ki > R(0.0)) {
                        int k = j - N;
                        int koff = (rbbase + k) * 3;
                        real_t rbx = _sph_ld(rb_xw + koff + 0);
                        real_t rby = _sph_ld(rb_xw + koff + 1);
                        real_t rbz = _sph_ld(rb_xw + koff + 2);
                        real_t rx = xi[0] - rbx;
                        real_t ry = xi[1] - rby;
                        real_t rz = xi[2] - rbz;
                        real_t r2 = rx * rx + ry * ry + rz * rz;
                        if (r2 >= H2 || r2 <= EPS_PIVOT) continue;
                        real_t mk = rho0 * _sph_ld(rb_vol + k);
                        real_t dW_r = sph_dW_over_r(r_sqrt(r2), inv_H, sigma3);
                        real_t gx_k = dW_r * rx, gy_k = dW_r * ry, gz_k = dW_r * rz;
                        real_t s_dv = -dt_sub * mk * ki;
                        dv[0] += s_dv * gx_k; dv[1] += s_dv * gy_k; dv[2] += s_dv * gz_k;

                        int owner = _sph_ldi(rb_owner + k);
                        if (owner >= 0 && owner < N_b && body_wrench_sub != nullptr) {
                            int b_idx = e * N_b + owner;
                            real_t s_f = m_fluid * mk * ki;
                            real_t F_r[3] = {s_f * gx_k, s_f * gy_k, s_f * gz_k};
                            real_t r_lev[3] = {
                                rbx - _sph_ld(body_x + b_idx * 3 + 0),
                                rby - _sph_ld(body_x + b_idx * 3 + 1),
                                rbz - _sph_ld(body_x + b_idx * 3 + 2),
                            };
                            real_t tau[3];
                            cross3(r_lev, F_r, tau);
                            real_t* wdst = body_wrench_sub + b_idx * 6;
                            atomic_add_real(wdst + 0, F_r[0]);
                            atomic_add_real(wdst + 1, F_r[1]);
                            atomic_add_real(wdst + 2, F_r[2]);
                            atomic_add_real(wdst + 3, tau[0]);
                            atomic_add_real(wdst + 4, tau[1]);
                            atomic_add_real(wdst + 5, tau[2]);
                        }
                    }
                }
            }
        }
    }

    if (ki > R(0.0)) {
        SdfHit hit = sdf_world_query(xi[0], xi[1], xi[2], sdf_buf);
        if (hit.phi < H) {
            real_t r_wall = R(0.225) * H;
            real_t phi_eff = r_max(hit.phi, r_wall);
            real_t wg = rho0 * sph_wall_I(phi_eff * inv_H) * inv_H;
            real_t s_w = dt_sub * ki * wg;
            dv[0] += s_w * hit.normal[0];
            dv[1] += s_w * hit.normal[1];
            dv[2] += s_w * hit.normal[2];
        }
    }

    real_t vx = v[off + 0] + dv[0];
    real_t vy = v[off + 1] + dv[1];
    real_t vz = v[off + 2] + dv[2];
    if (max_speed > R(0.0)) {
        real_t sp2 = vx * vx + vy * vy + vz * vz;
        if (sp2 > max_speed * max_speed) {
            real_t sc = max_speed / r_sqrt(sp2);
            vx *= sc; vy *= sc; vz *= sc;
        }
    }
    v[off + 0] = vx; v[off + 1] = vy; v[off + 2] = vz;
}

extern "C" __global__ SPH_LITE_BOUNDS void sph_dfsph_advect_kernel(
    int B, int N,
    real_t dt_sub, real_t r_wall_clamp, real_t wall_restitution, real_t wall_friction,
    const real_t* __restrict__ xsph_in,
    const real_t* __restrict__ sdf_buf,
    real_t* __restrict__ x,
    real_t* __restrict__ v
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int off = idx * 3;
    real_t vx = v[off + 0], vy = v[off + 1], vz = v[off + 2];
    real_t px = x[off + 0] + dt_sub * (vx + xsph_in[off + 0]);
    real_t py = x[off + 1] + dt_sub * (vy + xsph_in[off + 1]);
    real_t pz = x[off + 2] + dt_sub * (vz + xsph_in[off + 2]);

    SdfHit hit = sdf_world_query(px, py, pz, sdf_buf);
    if (hit.phi < r_wall_clamp) {
        real_t pen = r_wall_clamp - hit.phi;
        real_t n0 = hit.normal[0], n1 = hit.normal[1], n2 = hit.normal[2];
        px += pen * n0; py += pen * n1; pz += pen * n2;
        real_t vn = vx * n0 + vy * n1 + vz * n2;
        if (vn < R(0.0)) {
            real_t jn = -(R(1.0) + wall_restitution) * vn;
            vx += jn * n0; vy += jn * n1; vz += jn * n2;
            if (wall_friction > R(0.0)) {
                real_t vn2 = vx * n0 + vy * n1 + vz * n2;
                real_t vt0 = vx - vn2 * n0;
                real_t vt1 = vy - vn2 * n1;
                real_t vt2 = vz - vn2 * n2;
                real_t keep = r_max(R(0.0), R(1.0) - wall_friction);
                vx = vn2 * n0 + keep * vt0;
                vy = vn2 * n1 + keep * vt1;
                vz = vn2 * n2 + keep * vt2;
            }
        }
    }
    v[off + 0] = vx; v[off + 1] = vy; v[off + 2] = vz;
    x[off + 0] = px; x[off + 1] = py; x[off + 2] = pz;
}
"""
    return preamble + body, sdf_vals


# ---------------------------------------------------------------------------
# SphFluidGpuSolver
# ---------------------------------------------------------------------------
class SphFluidGpuSolver:
    """Batched NVRTC ``sm_120`` 3D Weakly-Compressible SPH Fluid Solver.

    Features cubic-spline kernel, Tait EOS (``gamma=7``), Monaghan/Morris viscosity, XSPH smoothing,
    Akinci cohesion surface tension, analytical ``ComposableSDFWorld`` boundary integrals, and
    exact Newton's 3rd law two-way rigid-body coupling (exact Archimedes buoyancy & splashing).
    """

    BLOCK_THREADS: int = 256

    def __init__(
        self,
        init_pos: torch.Tensor,
        world: ComposableSDFWorld | None = None,
        *,
        batch: int = 1,
        spacing: float = 0.02,
        support_radius: float | None = None,
        rest_density: float = 1000.0,
        sound_speed: float = 25.0,
        gamma: float = 7.0,
        alpha_visc: float = 0.15,
        nu_visc: float = 1e-4,
        xsph_eps: float = 0.08,
        cohesion: float = 0.01,
        wall_nu: float = 5e-4,
        wall_restitution: float = 0.0,
        wall_friction: float = 0.02,
        rb_alpha: float = 0.25,
        rb_nu: float = 2e-3,
        max_speed: float = 50.0,
        dt: float = 0.002,
        substeps: int | None = None,
        cfl: float = 0.25,
        gravity: tuple[float, float, float] | None = None,
        rigid_cloud: RigidBoundaryCloud | None = None,
        solver: str = 'wcsph',
        dfsph_dens_iters: int = 8,
        dfsph_div_iters: int = 4,
        dfsph_omega: float = 0.65,
        vorticity_eps: float = 0.0,
        use_cuda_graph: bool = False,
        fast_math: bool = False,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if not is_gpu_nvrtc_available():
            raise RuntimeError('CUDA GPU + NVRTC runtime required for SphFluidGpuSolver')
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f'dtype must be float32 or float64, got {dtype}')
        if solver not in ('wcsph', 'dfsph'):
            raise ValueError(f"solver must be 'wcsph' or 'dfsph', got {solver!r}")
        if int(dfsph_dens_iters) < 1:
            raise ValueError(f'dfsph_dens_iters must be >= 1, got {dfsph_dens_iters}')
        if int(dfsph_div_iters) < 0:
            raise ValueError(f'dfsph_div_iters must be >= 0, got {dfsph_div_iters}')
        if not (0.0 < float(dfsph_omega) <= 1.0):
            raise ValueError(f'dfsph_omega must lie in (0, 1], got {dfsph_omega}')
        if float(vorticity_eps) < 0.0:
            raise ValueError(f'vorticity_eps must be >= 0, got {vorticity_eps}')

        self.device = torch.device(device)
        if self.device.type != 'cuda':
            self.device = torch.device('cuda')
        self.dtype = dtype
        self.batch = int(batch)
        if self.batch <= 0:
            raise ValueError(f'batch must be >= 1, got {self.batch}')

        self.world = world if world is not None else ComposableSDFWorld(primitives=[HeightFieldSDF()])
        self.gravity = tuple(float(g) for g in (gravity if gravity is not None else self.world.gravity_m_s2))

        p0 = torch.as_tensor(init_pos, device=self.device, dtype=self.dtype)
        if p0.ndim == 2:
            if p0.shape[1] != 3:
                raise ValueError(f'init_pos must have shape (N, 3) or (B, N, 3), got {tuple(p0.shape)}')
            self.N = int(p0.shape[0])
            self._init_pos = p0[None].expand(self.batch, self.N, 3).clone().contiguous()
        elif p0.ndim == 3:
            if p0.shape[0] != self.batch or p0.shape[2] != 3:
                raise ValueError(f'init_pos shape {tuple(p0.shape)} mismatches batch={self.batch}')
            self.N = int(p0.shape[1])
            self._init_pos = p0.clone().contiguous()
        else:
            raise ValueError(f'init_pos must be 2D or 3D, got ndim={p0.ndim}')

        self.spacing = float(spacing)
        self.support_radius = float(2.0 * self.spacing if support_radius is None else support_radius)
        self.inv_H = 1.0 / self.support_radius
        self.sigma3 = 8.0 / (math.pi * (self.support_radius ** 3))
        self.coh_norm = 32.0 / (math.pi * (self.support_radius ** 9))

        self.rest_density = float(rest_density)
        self.particle_volume = self.spacing ** 3
        self.particle_mass = self.rest_density * self.particle_volume
        self.sound_speed = float(sound_speed)
        self.gamma = float(gamma)
        self.B_eos = self.rest_density * (self.sound_speed ** 2) / self.gamma
        self.alpha_visc = float(alpha_visc)
        self.nu_visc = float(nu_visc)
        self.xsph_eps = float(xsph_eps)
        self.cohesion = float(cohesion)
        self.wall_nu = float(wall_nu)
        self.wall_restitution = float(wall_restitution)
        self.wall_friction = float(wall_friction)
        self.rb_alpha = float(rb_alpha)
        self.rb_nu = float(rb_nu)
        self.max_speed = float(max_speed)
        self.dt = float(dt)
        self.cfl = float(cfl)
        self.solver = str(solver)
        self.dfsph_dens_iters = int(dfsph_dens_iters)
        self.dfsph_div_iters = int(dfsph_div_iters)
        self.dfsph_omega = float(dfsph_omega)
        self.vorticity_eps = float(vorticity_eps)
        self.use_cuda_graph: bool = bool(use_cuda_graph)
        self.fast_math: bool = bool(fast_math)
        self._cuda_graphs: dict[tuple[Any, ...], torch.cuda.CUDAGraph] = {}
        self._wrench_tot: torch.Tensor | None = None
        self._wrench_sub: torch.Tensor | None = None
        self._graph_rb_n: int = 0
        self._graph_rb_x: torch.Tensor | None = None
        self._graph_rb_q: torch.Tensor | None = None
        self._graph_rb_v: torch.Tensor | None = None
        self._graph_rb_m: torch.Tensor | None = None
        self._graph_rb_i: torch.Tensor | None = None
        if substeps is None:
            if self.solver == 'dfsph':
                self.substeps = 1
            else:
                dt_cfl = self.cfl * self.support_radius / max(self.sound_speed, 1e-6)
                self.substeps = max(1, int(math.ceil(self.dt / dt_cfl)))
        else:
            self.substeps = max(1, int(substeps))

        # Persistent fluid state
        self.x = self._init_pos.clone().contiguous()
        self.v = torch.zeros((self.batch, self.N, 3), device=self.device, dtype=self.dtype)
        self.rho = torch.full((self.batch, self.N), self.rest_density, device=self.device, dtype=self.dtype)
        self.pressure = torch.zeros((self.batch, self.N), device=self.device, dtype=self.dtype)
        self._acc = torch.zeros((self.batch, self.N, 3), device=self.device, dtype=self.dtype)
        self._xsph = torch.zeros((self.batch, self.N, 3), device=self.device, dtype=self.dtype)
        self._alpha: torch.Tensor | None = None
        self._kappa: torch.Tensor | None = None
        self._vort: torch.Tensor | None = None
        if self.solver == 'dfsph':
            self._alpha = torch.zeros((self.batch, self.N), device=self.device, dtype=self.dtype)
            self._kappa = torch.zeros((self.batch, self.N), device=self.device, dtype=self.dtype)
            if self.vorticity_eps > 0.0:
                self._vort = torch.zeros((self.batch, self.N, 3), device=self.device, dtype=self.dtype)

        # Optional rigid-body boundary particle cloud
        self.N_rb: int = 0
        self._rb_local: torch.Tensor | None = None
        self._rb_vol: torch.Tensor | None = None
        self._rb_owner: torch.Tensor | None = None
        self._rb_xw: torch.Tensor | None = None
        self._rb_vw: torch.Tensor | None = None
        if rigid_cloud is not None:
            self.set_rigid_boundary_cloud(rigid_cloud)
        else:
            self._alloc_hash(self.N)

        use_fp64 = self.dtype == torch.float64
        use_fast_math = bool(self.fast_math and not use_fp64)
        src, sdf_vals = _generate_sph_cuda_source(self.world, use_fp64)
        self._sdf_buf = torch.tensor(sdf_vals, device=self.device, dtype=self.dtype)
        kernel_names = (
            'sph_clear_hash_kernel',
            'sph_update_rb_particles_kernel',
            'sph_insert_hash_kernel',
            'sph_sort_buckets_kernel',
            'sph_density_pressure_kernel',
            'sph_forces_kernel',
            'sph_integrate_kernel',
            'sph_integrate_bodies_kernel',
            'sph_couple_bodies_kernel',
            'sph_dfsph_density_alpha_kernel',
            'sph_dfsph_vorticity_kernel',
            'sph_dfsph_nonpressure_kernel',
            'sph_dfsph_density_err_kernel',
            'sph_dfsph_div_err_kernel',
            'sph_dfsph_pressure_vel_kernel',
            'sph_dfsph_advect_kernel',
        )
        if use_fast_math:
            self._mod = NvrtcModule.get_cached(
                src,
                'fg_sph_v3_dfsph_fm',
                extra_opts=('--use_fast_math',),
                use_cache=True,
            )
            for kn in kernel_names:
                self._mod.func(kn)
        else:
            self._mod = _compile_continuum_module(
                src,
                'fg_sph_v3_dfsph',
                use_fp64=use_fp64,
                kernel_names=kernel_names,
            )
        self._c_scalar = ctypes.c_double if use_fp64 else ctypes.c_float

    def _alloc_hash(self, total_particles: int) -> None:
        tot = max(1, int(total_particles))
        self.M_buckets = min(262144, _next_pow2(max(1024, 4 * tot)))
        self._cell_head = torch.empty((self.batch, self.M_buckets), device=self.device, dtype=torch.int32)
        self._cell_next = torch.empty((self.batch, tot), device=self.device, dtype=torch.int32)
        self._cell_coord = torch.empty((self.batch, tot, 3), device=self.device, dtype=torch.int32)

    def clear_cuda_graphs(self) -> None:
        """Clear all cached CUDA Graphs (e.g. after rigid-cloud resize or shutdown)."""
        self._cuda_graphs.clear()

    def close(self) -> None:
        """Release cached CUDA Graphs."""
        self.clear_cuda_graphs()

    def set_rigid_boundary_cloud(self, cloud: RigidBoundaryCloud | None) -> None:
        """Attach or clear rigid-body boundary/volume SPH particles for two-way buoyant coupling."""
        self.clear_cuda_graphs()
        if cloud is None or cloud.local_pos.shape[0] == 0:
            self.N_rb = 0
            self._rb_local = None
            self._rb_vol = None
            self._rb_owner = None
            self._rb_xw = None
            self._rb_vw = None
            self._alloc_hash(self.N)
            return
        self.N_rb = int(cloud.local_pos.shape[0])
        self._rb_local = cloud.local_pos.to(device=self.device, dtype=self.dtype).contiguous()
        self._rb_vol = cloud.volumes.to(device=self.device, dtype=self.dtype).reshape(self.N_rb).contiguous()
        self._rb_owner = cloud.owner.to(device=self.device, dtype=torch.int32).reshape(self.N_rb).contiguous()
        self._rb_xw = torch.zeros((self.batch, self.N_rb, 3), device=self.device, dtype=self.dtype)
        self._rb_vw = torch.zeros((self.batch, self.N_rb, 3), device=self.device, dtype=self.dtype)
        self._alloc_hash(self.N + self.N_rb)

    def reset(self) -> None:
        self.x.copy_(self._init_pos)
        self.v.zero_()
        self.rho.fill_(self.rest_density)
        self.pressure.zero_()
        self._acc.zero_()
        self._xsph.zero_()
        if self._alpha is not None:
            self._alpha.zero_()
        if self._kappa is not None:
            self._kappa.zero_()
        if self._vort is not None:
            self._vort.zero_()
        if self._wrench_tot is not None:
            self._wrench_tot.zero_()
        if self._wrench_sub is not None:
            self._wrench_sub.zero_()
        if self._rb_xw is not None:
            self._rb_xw.zero_()
        if self._rb_vw is not None:
            self._rb_vw.zero_()

    def _rebuild_hash_grid(
        self,
        total_b: int,
        h_blocks: int,
        p_blocks: int,
        rb_blocks: int,
        use_rb: bool,
        N_rb_eff: int,
        N_b: int,
        bx: torch.Tensor | None,
        bq: torch.Tensor | None,
        bv: torch.Tensor | None,
    ) -> None:
        cs = self._c_scalar
        self._mod.launch(
            'sph_clear_hash_kernel',
            (h_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
            [ctypes.c_int(total_b), _ptr(self._cell_head)],
        )
        if use_rb:
            self._mod.launch(
                'sph_update_rb_particles_kernel',
                (rb_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                [
                    ctypes.c_int(self.batch), ctypes.c_int(self.N),
                    ctypes.c_int(N_rb_eff), ctypes.c_int(N_b), ctypes.c_int(self.M_buckets),
                    cs(self.inv_H),
                    _ptr(self._rb_local), _ptr(self._rb_owner),
                    _ptr(bx), _ptr(bq), _ptr(bv),
                    _ptr(self._rb_xw), _ptr(self._rb_vw),
                    _ptr(self._cell_head), _ptr(self._cell_next), _ptr(self._cell_coord),
                ],
            )
        self._mod.launch(
            'sph_insert_hash_kernel',
            (p_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
            [
                ctypes.c_int(self.batch), ctypes.c_int(self.N),
                ctypes.c_int(N_rb_eff), ctypes.c_int(self.M_buckets),
                cs(self.inv_H), _ptr(self.x),
                _ptr(self._cell_head), _ptr(self._cell_next), _ptr(self._cell_coord),
            ],
        )
        self._mod.launch(
            'sph_sort_buckets_kernel',
            (h_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
            [
                ctypes.c_int(self.batch), ctypes.c_int(self.N),
                ctypes.c_int(N_rb_eff), ctypes.c_int(self.M_buckets),
                _ptr(self._cell_head), _ptr(self._cell_next),
            ],
        )

    def _ensure_rb_buffers(self, n_b: int) -> None:
        if self._wrench_tot is not None and self._graph_rb_n == n_b:
            return
        if self._graph_rb_n != n_b:
            self.clear_cuda_graphs()
        B, dev, dt_t = self.batch, self.device, self.dtype
        self._graph_rb_n = int(n_b)
        self._wrench_tot = torch.zeros((B, n_b, 6), device=dev, dtype=dt_t)
        self._wrench_sub = torch.zeros((B, n_b, 6), device=dev, dtype=dt_t)
        self._graph_rb_x = torch.zeros((B, n_b, 3), device=dev, dtype=dt_t)
        self._graph_rb_q = torch.zeros((B, n_b, 4), device=dev, dtype=dt_t)
        self._graph_rb_q[:, :, 3].fill_(1.0)
        self._graph_rb_v = torch.zeros((B, n_b, 6), device=dev, dtype=dt_t)
        self._graph_rb_m = torch.zeros((B, n_b), device=dev, dtype=dt_t)
        self._graph_rb_i = torch.zeros((B, n_b, 3), device=dev, dtype=dt_t)

    def _bind_or_copy_rb(
        self,
        src: torch.Tensor,
        buf: torch.Tensor,
        expected_shape: tuple[int, ...],
    ) -> torch.Tensor:
        if isinstance(src, torch.Tensor) and src.device == buf.device and src.dtype == self.dtype:
            t = src
            if t.ndim == len(expected_shape) - 1:
                t = t[None].expand(expected_shape)
            if t.shape == expected_shape and t.is_contiguous():
                return t
            buf.copy_(t)
            return buf
        t_dev = torch.as_tensor(src, device=self.device, dtype=self.dtype)
        if t_dev.ndim == len(expected_shape) - 1:
            t_dev = t_dev[None].expand(expected_shape)
        buf.copy_(t_dev)
        return buf

    def _prep_rb_tensors(
        self,
        body_x: torch.Tensor,
        body_q: torch.Tensor | None,
        body_v: torch.Tensor,
        body_mass: torch.Tensor,
        body_inv_inertia: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        B = self.batch
        if isinstance(body_x, torch.Tensor) and body_x.ndim in (2, 3):
            N_b = int(body_x.shape[-2])
        else:
            bx_tmp = torch.as_tensor(body_x, device=self.device, dtype=self.dtype)
            N_b = int(bx_tmp.shape[-2])
            body_x = bx_tmp
        self._ensure_rb_buffers(N_b)
        assert (
            self._graph_rb_x is not None
            and self._graph_rb_q is not None
            and self._graph_rb_v is not None
            and self._graph_rb_m is not None
            and self._graph_rb_i is not None
        )
        bx = self._bind_or_copy_rb(body_x, self._graph_rb_x, (B, N_b, 3))
        if body_q is None:
            self._graph_rb_q[:, :, :3].zero_()
            self._graph_rb_q[:, :, 3].fill_(1.0)
            bq = self._graph_rb_q
        else:
            bq = self._bind_or_copy_rb(body_q, self._graph_rb_q, (B, N_b, 4))
        bv = self._bind_or_copy_rb(body_v, self._graph_rb_v, (B, N_b, 6))
        bm = self._bind_or_copy_rb(body_mass, self._graph_rb_m, (B, N_b))
        if body_inv_inertia is None:
            self._graph_rb_i.zero_()
            bi = self._graph_rb_i
        else:
            bi = self._bind_or_copy_rb(body_inv_inertia, self._graph_rb_i, (B, N_b, 3))
        return bx, bq, bv, bm, bi, N_b

    def couple_rigid_bodies(
        self,
        body_x: torch.Tensor,
        body_v: torch.Tensor,
        body_radii: torch.Tensor,
        body_mass: torch.Tensor,
        *,
        dt: float | None = None,
        mu: float = 0.05,
        restitution: float = 0.0,
        k_contact: float | None = None,
        c_contact: float | None = None,
        capsules: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Exact two-way sphere/capsule impulse coupling returning wrenches ``[B, N_b, 6]``."""
        dt_use = float(self.dt if dt is None else dt)
        bx, bv, br, bm, N_b, N_c, ca, cb, cr, co = _prepare_body_inputs(
            self.batch, self.device, self.dtype, body_x, body_v, body_radii, body_mass, capsules
        )
        wrench = torch.zeros((self.batch, N_b, 6), device=self.device, dtype=self.dtype)
        total_n = self.batch * self.N
        if total_n == 0 or (N_b == 0 and N_c == 0):
            return wrench
        cs = self._c_scalar
        blocks = (total_n + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        k_u = float(k_contact) if k_contact is not None else -1.0
        c_u = float(c_contact) if c_contact is not None else -1.0
        self._mod.launch(
            'sph_couple_bodies_kernel',
            (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
            [
                ctypes.c_int(self.batch), ctypes.c_int(self.N),
                ctypes.c_int(N_b), ctypes.c_int(N_c),
                cs(dt_use), cs(dt_use),
                cs(self.particle_mass), cs(0.5 * self.spacing),
                cs(mu), cs(restitution), cs(k_u), cs(c_u),
                _ptr(bx), _ptr(bv), _ptr(br), _ptr(bm),
                _ptr(ca), _ptr(cb), _ptr(cr), _ptr(co),
                _ptr(self.x), _ptr(self.v), _ptr(wrench),
            ],
        )
        return wrench

    def _launch_step(
        self,
        *,
        n_sub: int,
        dt_sub: float,
        use_rb: bool,
        N_rb_eff: int,
        N_b: int,
        bx: torch.Tensor | None,
        bq: torch.Tensor | None,
        bv: torch.Tensor | None,
        bm: torch.Tensor | None,
        bi: torch.Tensor | None,
        integrate_bodies: bool,
        body_lin_damp: float,
        body_ang_damp: float,
    ) -> None:
        cs = self._c_scalar
        total_n = self.batch * self.N
        total_b = self.batch * self.M_buckets
        p_blocks = (total_n + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        h_blocks = (total_b + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        rb_blocks = ((self.batch * N_rb_eff) + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS if use_rb else 0
        bd_blocks = ((self.batch * N_b) + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS if use_rb else 0
        inv_sub = 1.0 / float(n_sub)
        wrench_tot = self._wrench_tot if use_rb else None
        wrench_sub = self._wrench_sub if use_rb else None
        if use_rb and wrench_tot is not None:
            wrench_tot.zero_()

        rb_xw_ptr = _ptr(self._rb_xw if use_rb else None)
        rb_vw_ptr = _ptr(self._rb_vw if use_rb else None)
        rb_vol_ptr = _ptr(self._rb_vol if use_rb else None)
        rb_own_ptr = _ptr(self._rb_owner if use_rb else None)
        bx_ptr = _ptr(bx)
        bm_ptr = _ptr(bm)

        if self.solver == 'dfsph':
            assert self._alpha is not None and self._kappa is not None
            for _ in range(n_sub):
                if use_rb:
                    assert wrench_sub is not None
                    wrench_sub.zero_()
                self._rebuild_hash_grid(
                    total_b, h_blocks, p_blocks, rb_blocks, use_rb, N_rb_eff, N_b, bx, bq, bv
                )
                self._mod.launch(
                    'sph_dfsph_density_alpha_kernel',
                    (p_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                    [
                        ctypes.c_int(self.batch), ctypes.c_int(self.N),
                        ctypes.c_int(N_rb_eff), ctypes.c_int(self.M_buckets),
                        cs(self.support_radius), cs(self.inv_H), cs(self.sigma3),
                        cs(self.particle_mass), cs(self.rest_density),
                        _ptr(self.x), rb_xw_ptr, rb_vol_ptr,
                        _ptr(self._cell_head), _ptr(self._cell_next), _ptr(self._cell_coord),
                        _ptr(self._sdf_buf), _ptr(self.rho), _ptr(self._alpha),
                    ],
                )
                if self.vorticity_eps > 0.0 and self._vort is not None:
                    self._mod.launch(
                        'sph_dfsph_vorticity_kernel',
                        (p_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                        [
                            ctypes.c_int(self.batch), ctypes.c_int(self.N),
                            ctypes.c_int(N_rb_eff), ctypes.c_int(self.M_buckets),
                            cs(self.support_radius), cs(self.inv_H), cs(self.sigma3),
                            cs(self.particle_mass),
                            _ptr(self.x), _ptr(self.v), _ptr(self.rho),
                            _ptr(self._cell_head), _ptr(self._cell_next), _ptr(self._cell_coord),
                            _ptr(self._vort),
                        ],
                    )
                self._mod.launch(
                    'sph_dfsph_nonpressure_kernel',
                    (p_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                    [
                        ctypes.c_int(self.batch), ctypes.c_int(self.N),
                        ctypes.c_int(N_rb_eff), ctypes.c_int(N_b), ctypes.c_int(self.M_buckets),
                        cs(self.support_radius), cs(self.inv_H), cs(self.sigma3), cs(self.coh_norm),
                        cs(self.particle_mass), cs(self.rest_density), cs(self.sound_speed),
                        cs(self.alpha_visc), cs(self.nu_visc), cs(self.xsph_eps), cs(self.cohesion),
                        cs(self.wall_nu), cs(self.rb_alpha), cs(self.rb_nu), cs(self.vorticity_eps),
                        cs(self.gravity[0]), cs(self.gravity[1]), cs(self.gravity[2]),
                        cs(dt_sub), cs(self.max_speed),
                        _ptr(self.x), _ptr(self.rho), _ptr(self._vort), _ptr(self.v),
                        rb_xw_ptr, rb_vw_ptr, rb_vol_ptr, rb_own_ptr,
                        bx_ptr, bm_ptr,
                        _ptr(self._cell_head), _ptr(self._cell_next), _ptr(self._cell_coord),
                        _ptr(self._sdf_buf), _ptr(self._acc), _ptr(self._xsph), _ptr(wrench_sub),
                    ],
                )
                self.v.copy_(self._acc)
                self.pressure.zero_()
                for _it in range(self.dfsph_dens_iters):
                    self._mod.launch(
                        'sph_dfsph_density_err_kernel',
                        (p_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                        [
                            ctypes.c_int(self.batch), ctypes.c_int(self.N),
                            ctypes.c_int(N_rb_eff), ctypes.c_int(self.M_buckets),
                            cs(self.support_radius), cs(self.inv_H), cs(self.sigma3),
                            cs(self.particle_mass), cs(self.rest_density),
                            cs(dt_sub), cs(self.dfsph_omega),
                            _ptr(self.x), _ptr(self.v), _ptr(self.rho), _ptr(self._alpha),
                            rb_xw_ptr, rb_vw_ptr, rb_vol_ptr,
                            _ptr(self._cell_head), _ptr(self._cell_next), _ptr(self._cell_coord),
                            _ptr(self._sdf_buf), _ptr(self._kappa), _ptr(self.pressure),
                        ],
                    )
                    self._mod.launch(
                        'sph_dfsph_pressure_vel_kernel',
                        (p_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                        [
                            ctypes.c_int(self.batch), ctypes.c_int(self.N),
                            ctypes.c_int(N_rb_eff), ctypes.c_int(N_b), ctypes.c_int(self.M_buckets),
                            cs(self.support_radius), cs(self.inv_H), cs(self.sigma3),
                            cs(self.particle_mass), cs(self.rest_density),
                            cs(dt_sub), cs(self.max_speed),
                            _ptr(self.x), _ptr(self._kappa),
                            rb_xw_ptr, rb_vol_ptr, rb_own_ptr, bx_ptr,
                            _ptr(self._cell_head), _ptr(self._cell_next), _ptr(self._cell_coord),
                            _ptr(self._sdf_buf), _ptr(self.v), _ptr(wrench_sub),
                        ],
                    )
                self._mod.launch(
                    'sph_dfsph_advect_kernel',
                    (p_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                    [
                        ctypes.c_int(self.batch), ctypes.c_int(self.N),
                        cs(dt_sub), cs(0.35 * self.spacing),
                        cs(self.wall_restitution), cs(self.wall_friction),
                        _ptr(self._xsph), _ptr(self._sdf_buf), _ptr(self.x), _ptr(self.v),
                    ],
                )
                self._rebuild_hash_grid(
                    total_b, h_blocks, p_blocks, rb_blocks, use_rb, N_rb_eff, N_b, bx, bq, bv
                )
                self._mod.launch(
                    'sph_dfsph_density_alpha_kernel',
                    (p_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                    [
                        ctypes.c_int(self.batch), ctypes.c_int(self.N),
                        ctypes.c_int(N_rb_eff), ctypes.c_int(self.M_buckets),
                        cs(self.support_radius), cs(self.inv_H), cs(self.sigma3),
                        cs(self.particle_mass), cs(self.rest_density),
                        _ptr(self.x), rb_xw_ptr, rb_vol_ptr,
                        _ptr(self._cell_head), _ptr(self._cell_next), _ptr(self._cell_coord),
                        _ptr(self._sdf_buf), _ptr(self.rho), _ptr(self._alpha),
                    ],
                )
                for _it in range(self.dfsph_div_iters):
                    self._mod.launch(
                        'sph_dfsph_div_err_kernel',
                        (p_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                        [
                            ctypes.c_int(self.batch), ctypes.c_int(self.N),
                            ctypes.c_int(N_rb_eff), ctypes.c_int(self.M_buckets),
                            cs(self.support_radius), cs(self.inv_H), cs(self.sigma3),
                            cs(self.particle_mass), cs(self.rest_density),
                            cs(dt_sub), cs(self.dfsph_omega),
                            _ptr(self.x), _ptr(self.v), _ptr(self.rho), _ptr(self._alpha),
                            rb_xw_ptr, rb_vw_ptr, rb_vol_ptr,
                            _ptr(self._cell_head), _ptr(self._cell_next), _ptr(self._cell_coord),
                            _ptr(self._sdf_buf), _ptr(self._kappa),
                        ],
                    )
                    self._mod.launch(
                        'sph_dfsph_pressure_vel_kernel',
                        (p_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                        [
                            ctypes.c_int(self.batch), ctypes.c_int(self.N),
                            ctypes.c_int(N_rb_eff), ctypes.c_int(N_b), ctypes.c_int(self.M_buckets),
                            cs(self.support_radius), cs(self.inv_H), cs(self.sigma3),
                            cs(self.particle_mass), cs(self.rest_density),
                            cs(dt_sub), cs(self.max_speed),
                            _ptr(self.x), _ptr(self._kappa),
                            rb_xw_ptr, rb_vol_ptr, rb_own_ptr, bx_ptr,
                            _ptr(self._cell_head), _ptr(self._cell_next), _ptr(self._cell_coord),
                            _ptr(self._sdf_buf), _ptr(self.v), _ptr(wrench_sub),
                        ],
                    )
                if use_rb and wrench_tot is not None and wrench_sub is not None:
                    wrench_tot.add_(wrench_sub, alpha=inv_sub)
                    if integrate_bodies:
                        self._mod.launch(
                            'sph_integrate_bodies_kernel',
                            (bd_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                            [
                                ctypes.c_int(self.batch), ctypes.c_int(N_b),
                                cs(dt_sub), cs(self.gravity[0]), cs(self.gravity[1]), cs(self.gravity[2]),
                                cs(body_lin_damp), cs(body_ang_damp),
                                _ptr(bm), _ptr(bi), _ptr(wrench_sub),
                                _ptr(bx), _ptr(bq), _ptr(bv),
                            ],
                        )
            return

        for _ in range(n_sub):
            if use_rb:
                assert wrench_sub is not None
                wrench_sub.zero_()
            self._rebuild_hash_grid(
                total_b, h_blocks, p_blocks, rb_blocks, use_rb, N_rb_eff, N_b, bx, bq, bv
            )
            self._mod.launch(
                'sph_density_pressure_kernel',
                (p_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                [
                    ctypes.c_int(self.batch), ctypes.c_int(self.N),
                    ctypes.c_int(N_rb_eff), ctypes.c_int(self.M_buckets),
                    cs(self.support_radius), cs(self.inv_H), cs(self.sigma3),
                    cs(self.particle_mass), cs(self.rest_density), cs(self.B_eos), cs(self.gamma),
                    _ptr(self.x), rb_xw_ptr, rb_vol_ptr,
                    _ptr(self._cell_head), _ptr(self._cell_next), _ptr(self._cell_coord),
                    _ptr(self._sdf_buf), _ptr(self.rho), _ptr(self.pressure),
                ],
            )
            self._mod.launch(
                'sph_forces_kernel',
                (p_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                [
                    ctypes.c_int(self.batch), ctypes.c_int(self.N),
                    ctypes.c_int(N_rb_eff), ctypes.c_int(N_b), ctypes.c_int(self.M_buckets),
                    cs(self.support_radius), cs(self.inv_H), cs(self.sigma3), cs(self.coh_norm),
                    cs(self.particle_mass), cs(self.rest_density), cs(self.sound_speed),
                    cs(self.alpha_visc), cs(self.nu_visc), cs(self.xsph_eps), cs(self.cohesion),
                    cs(self.wall_nu), cs(self.rb_alpha), cs(self.rb_nu),
                    cs(self.gravity[0]), cs(self.gravity[1]), cs(self.gravity[2]), cs(dt_sub),
                    _ptr(self.x), _ptr(self.v), _ptr(self.rho), _ptr(self.pressure),
                    rb_xw_ptr, rb_vw_ptr, rb_vol_ptr, rb_own_ptr,
                    bx_ptr, bm_ptr,
                    _ptr(self._cell_head), _ptr(self._cell_next), _ptr(self._cell_coord),
                    _ptr(self._sdf_buf), _ptr(self._acc), _ptr(self._xsph), _ptr(wrench_sub),
                ],
            )
            self._mod.launch(
                'sph_integrate_kernel',
                (p_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                [
                    ctypes.c_int(self.batch), ctypes.c_int(self.N),
                    cs(dt_sub), cs(0.35 * self.spacing), cs(self.max_speed),
                    cs(self.wall_restitution), cs(self.wall_friction),
                    _ptr(self._acc), _ptr(self._xsph), _ptr(self._sdf_buf),
                    _ptr(self.x), _ptr(self.v),
                ],
            )
            if use_rb and wrench_tot is not None and wrench_sub is not None:
                wrench_tot.add_(wrench_sub, alpha=inv_sub)
                if integrate_bodies:
                    self._mod.launch(
                        'sph_integrate_bodies_kernel',
                        (bd_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                        [
                            ctypes.c_int(self.batch), ctypes.c_int(N_b),
                            cs(dt_sub), cs(self.gravity[0]), cs(self.gravity[1]), cs(self.gravity[2]),
                            cs(body_lin_damp), cs(body_ang_damp),
                            _ptr(bm), _ptr(bi), _ptr(wrench_sub),
                            _ptr(bx), _ptr(bq), _ptr(bv),
                        ],
                    )

    def step(
        self,
        dt: float | None = None,
        *,
        substeps: int | None = None,
        body_x: torch.Tensor | None = None,
        body_q: torch.Tensor | None = None,
        body_v: torch.Tensor | None = None,
        body_mass: torch.Tensor | None = None,
        body_inv_inertia: torch.Tensor | None = None,
        integrate_bodies: bool = False,
        body_lin_damp: float = 0.0,
        body_ang_damp: float = 0.0,
    ) -> torch.Tensor | None:
        """Advance SPH fluid (and optionally coupled rigid bodies) by ``dt`` with zero host sync.

        When ``rigid_cloud`` is attached and ``body_x/body_v/body_mass`` are supplied, returns
        the step-averaged hydrodynamic wrench ``[B, N_b, 6]`` (``[Fx, Fy, Fz, Tx, Ty, Tz]``).
        When ``integrate_bodies=True``, also advances ``body_x, body_q, body_v`` in-place at
        every SPH substep for tight Newton's 3rd law two-way momentum coupling!
        """
        dt_tot = float(self.dt if dt is None else dt)
        if dt_tot <= 0.0 or self.N == 0:
            return None
        if substeps is None:
            if self.solver == 'dfsph':
                n_sub = 1
            else:
                dt_cfl = self.cfl * self.support_radius / max(self.sound_speed, 1e-6)
                n_sub = max(1, int(math.ceil(dt_tot / dt_cfl)))
        else:
            n_sub = max(1, int(substeps))
        dt_sub = dt_tot / float(n_sub)

        use_rb = (self.N_rb > 0) and (body_x is not None) and (body_v is not None) and (body_mass is not None)
        N_rb_eff = self.N_rb if use_rb else 0
        N_b = 0
        bx = bq = bv = bm = bi = None
        if use_rb:
            assert body_x is not None and body_v is not None and body_mass is not None
            bx, bq, bv, bm, bi, N_b = self._prep_rb_tensors(body_x, body_q, body_v, body_mass, body_inv_inertia)
        wrench_tot = self._wrench_tot if use_rb else None

        use_graph = self.use_cuda_graph and (not torch.cuda.is_current_stream_capturing())
        if not use_graph:
            self._launch_step(
                n_sub=n_sub, dt_sub=dt_sub,
                use_rb=use_rb, N_rb_eff=N_rb_eff, N_b=N_b,
                bx=bx, bq=bq, bv=bv, bm=bm, bi=bi,
                integrate_bodies=integrate_bodies,
                body_lin_damp=body_lin_damp,
                body_ang_damp=body_ang_damp,
            )
        else:
            cg_key = (
                dt_tot,
                n_sub,
                self.solver,
                use_rb,
                bool(integrate_bodies),
                float(body_lin_damp) if (use_rb and integrate_bodies) else 0.0,
                float(body_ang_damp) if (use_rb and integrate_bodies) else 0.0,
                N_b,
                self.N_rb,
                int(bx.data_ptr()) if bx is not None else 0,
                int(bq.data_ptr()) if bq is not None else 0,
                int(bv.data_ptr()) if bv is not None else 0,
                int(bm.data_ptr()) if bm is not None else 0,
                int(bi.data_ptr()) if bi is not None else 0,
                (self.dfsph_dens_iters, self.dfsph_div_iters, float(self.dfsph_omega), float(self.vorticity_eps))
                if self.solver == 'dfsph' else (),
            )
            graph = self._cuda_graphs.get(cg_key)
            if graph is None:
                mutable_tensors: list[torch.Tensor] = [
                    self.x, self.v, self.rho, self.pressure, self._acc, self._xsph,
                ]
                if self._alpha is not None:
                    mutable_tensors.append(self._alpha)
                if self._kappa is not None:
                    mutable_tensors.append(self._kappa)
                if self._vort is not None:
                    mutable_tensors.append(self._vort)
                if use_rb:
                    if self._rb_xw is not None:
                        mutable_tensors.append(self._rb_xw)
                    if self._rb_vw is not None:
                        mutable_tensors.append(self._rb_vw)
                    if self._wrench_tot is not None:
                        mutable_tensors.append(self._wrench_tot)
                    if self._wrench_sub is not None:
                        mutable_tensors.append(self._wrench_sub)
                    if integrate_bodies:
                        assert bx is not None and bq is not None and bv is not None
                        mutable_tensors.extend((bx, bq, bv))

                saved = [t.clone() for t in mutable_tensors]
                try:
                    warmup_stream = torch.cuda.Stream(device=self.device)
                    warmup_stream.wait_stream(torch.cuda.current_stream(self.device))
                    with torch.cuda.stream(warmup_stream):
                        for _ in range(2):
                            self._launch_step(
                                n_sub=n_sub, dt_sub=dt_sub,
                                use_rb=use_rb, N_rb_eff=N_rb_eff, N_b=N_b,
                                bx=bx, bq=bq, bv=bv, bm=bm, bi=bi,
                                integrate_bodies=integrate_bodies,
                                body_lin_damp=body_lin_damp,
                                body_ang_damp=body_ang_damp,
                            )
                    torch.cuda.current_stream(self.device).wait_stream(warmup_stream)

                    for t, s in zip(mutable_tensors, saved):
                        t.copy_(s)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        self._launch_step(
                            n_sub=n_sub, dt_sub=dt_sub,
                            use_rb=use_rb, N_rb_eff=N_rb_eff, N_b=N_b,
                            bx=bx, bq=bq, bv=bv, bm=bm, bi=bi,
                            integrate_bodies=integrate_bodies,
                            body_lin_damp=body_lin_damp,
                            body_ang_damp=body_ang_damp,
                        )
                    for t, s in zip(mutable_tensors, saved):
                        t.copy_(s)
                except Exception:
                    for t, s in zip(mutable_tensors, saved):
                        t.copy_(s)
                    raise
                if len(self._cuda_graphs) >= 16:
                    self._cuda_graphs.pop(next(iter(self._cuda_graphs)))
                self._cuda_graphs[cg_key] = graph

            graph.replay()

        if use_rb and integrate_bodies and bx is not None and bq is not None and bv is not None:
            # Copy back if caller passed 2D views that were bound into _graph_rb_*
            if body_x is not None and body_x.data_ptr() != bx.data_ptr():
                body_x.copy_(bx[0] if body_x.ndim == 2 else bx)
            if body_q is not None and body_q.data_ptr() != bq.data_ptr():
                body_q.copy_(bq[0] if body_q.ndim == 2 else bq)
            if body_v is not None and body_v.data_ptr() != bv.data_ptr():
                body_v.copy_(bv[0] if body_v.ndim == 2 else bv)

        return wrench_tot

    def linear_momentum(self) -> torch.Tensor:
        """Total fluid linear momentum ``[B, 3]`` (kg*m/s)."""
        return self.particle_mass * self.v.sum(dim=1)

    def check_finite(self) -> bool:
        return bool(
            torch.isfinite(self.x).all().item()
            and torch.isfinite(self.v).all().item()
            and torch.isfinite(self.rho).all().item()
            and torch.isfinite(self.pressure).all().item()
        )


# ---------------------------------------------------------------------------
# Batched GPU Aerodynamic & Hydrodynamic Model (Lift, Drag, Added Mass)
# ---------------------------------------------------------------------------
@dataclass
class AeroHydroSurfaceSpec:
    """Parameters for one aerodynamic wing/fin or hydrodynamic body/foil surface."""

    body_idx: int = 0
    area: float = 0.05
    local_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    local_normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    fluid_density: float = 1.225              # 1.225 air, 1000.0 fresh water
    cl_slope: float = 2.0 * math.pi           # thin-airfoil dC_L/d(alpha)
    cl_max_plate: float = 1.0                 # post-stall C_L = cl_max_plate * sin(2*alpha)
    cd0: float = 0.02                         # zero-lift parasitic drag
    cd_perp: float = 1.28                     # flat-plate normal drag coefficient
    aspect_ratio: float = 6.0                 # for induced drag C_L^2 / (pi * e * AR)
    oswald_e: float = 0.85
    stall_angle_rad: float = 0.26             # ~15 deg; <= 0 uses pure flat-plate sin(2a)/sin^2(a)
    stall_sharpness: float = 15.0
    body_drag_diag: tuple[float, float, float] = (0.0, 0.0, 0.0)    # quadratic body Cd*A_i in body frame
    rot_drag_diag: tuple[float, float, float] = (0.0, 0.0, 0.0)     # quadratic rotational damping
    added_mass_lin: tuple[float, float, float] = (0.0, 0.0, 0.0)    # Fossen M_A linear [kg]
    added_mass_ang: tuple[float, float, float] = (0.0, 0.0, 0.0)    # Fossen M_A angular [kg*m^2]


class AeroHydroModel:
    """Batched GPU body/fin quadratic aerodynamic & hydrodynamic lift, drag, and added-mass model.

    Computes exact world-frame forces & torques ``[B, N_b, 6]`` directly pluggable into
    ``ConstrainedFeatherstoneGpuSolver.body_wrench_ext`` or any rigid-body integrator (zero host sync):

      * Smooth pre-stall / post-stall airfoil & flat-plate lift ``F_L`` (strictly orthogonal to
        ``v_rel``) and quadratic drag ``F_D`` (strictly opposing ``v_rel``) applied at center of
        pressure ``local_pos`` -> automatic restoring/pitching moments.
      * Body-frame anisotropic quadratic form drag & rotational damping.
      * Fossen (2011) Kirchhoff added-mass inertial force ``-M_A a_r`` and hydrodynamic
        Coriolis / Munk moment ``(-omega x (M_A v_r), -v_r x (M_A v_r) - omega x (I_A omega))``.
    """

    def __init__(
        self,
        surfaces: Sequence[AeroHydroSurfaceSpec],
        n_bodies: int | None = None,
        *,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if not surfaces:
            raise ValueError('AeroHydroModel requires at least one AeroHydroSurfaceSpec')
        self.surfaces = list(surfaces)
        self.n_surf = len(self.surfaces)
        max_b = max(int(s.body_idx) for s in self.surfaces) + 1
        self.n_bodies = max(max_b, int(n_bodies) if n_bodies is not None else max_b)
        self.device = torch.device(device)
        self.dtype = dtype

        def t1(vals: Sequence[float]) -> torch.Tensor:
            return torch.tensor(vals, device=self.device, dtype=dtype)

        def t3(vals: Sequence[tuple[float, float, float]]) -> torch.Tensor:
            return torch.tensor(vals, device=self.device, dtype=dtype)

        self.body_idx = torch.tensor([int(s.body_idx) for s in self.surfaces], device=self.device, dtype=torch.long)
        self.area = t1([s.area for s in self.surfaces])
        self.local_pos = t3([s.local_pos for s in self.surfaces])
        n_loc = t3([s.local_normal for s in self.surfaces])
        self.local_normal = n_loc / torch.linalg.vector_norm(n_loc, dim=-1, keepdim=True).clamp_min(1e-12)
        self.rho = t1([s.fluid_density for s in self.surfaces])
        self.cl_slope = t1([s.cl_slope for s in self.surfaces])
        self.cl_max_plate = t1([s.cl_max_plate for s in self.surfaces])
        self.cd0 = t1([s.cd0 for s in self.surfaces])
        self.cd_perp = t1([s.cd_perp for s in self.surfaces])
        self.inv_pi_e_ar = t1([1.0 / max(math.pi * s.oswald_e * s.aspect_ratio, 1e-6) for s in self.surfaces])
        self.stall_angle = t1([s.stall_angle_rad for s in self.surfaces])
        self.stall_sharp = t1([s.stall_sharpness for s in self.surfaces])
        self.body_drag = t3([s.body_drag_diag for s in self.surfaces])
        self.rot_drag = t3([s.rot_drag_diag for s in self.surfaces])
        self.ma_lin = t3([s.added_mass_lin for s in self.surfaces])
        self.ma_ang = t3([s.added_mass_ang for s in self.surfaces])

    def compute_wrenches(
        self,
        body_x: torch.Tensor,
        body_v: torch.Tensor,
        *,
        body_acc: torch.Tensor | None = None,
        fluid_vel: torch.Tensor | None = None,
        submerged_fraction: torch.Tensor | float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate world-frame hydrodynamic/aerodynamic ``(force_w, torque_w)``, each ``[B, N_b, 3]``.

        Args:
            body_x: ``[B, N_b, 7]`` (or ``[N_b, 7]``) body poses ``[px, py, pz, qx, qy, qz, qw]``.
            body_v: ``[B, N_b, 6]`` (or ``[N_b, 6]``) world twists ``[vx, vy, vz, wx, wy, wz]``.
            body_acc: optional ``[B, N_b, 6]`` world accelerations ``[ax, ay, az, alpha_x, alpha_y, alpha_z]``
                used for the added-mass inertial term ``-M_A a_r``.
            fluid_vel: optional ambient wind/current velocity ``[3]``, ``[B, 3]``, or ``[B, N_b, 3]``.
            submerged_fraction: scalar or ``[B, N_surf]`` immersion scale in ``[0, 1]``.
        """
        squeeze = body_x.ndim == 2
        bx = body_x[None] if squeeze else body_x
        bv = body_v[None] if body_v.ndim == 2 else body_v
        B = bx.shape[0]
        dev, dt_t = bx.device, bx.dtype

        q_b = bx[:, self.body_idx, 3:7]                           # [B, S, 4]
        v_lin = bv[:, self.body_idx, 0:3]                         # [B, S, 3]
        w_ang = bv[:, self.body_idx, 3:6]                         # [B, S, 3]
        R = quat_to_mat(q_b)                                      # [B, S, 3, 3]

        if fluid_vel is None:
            v_fl = torch.zeros_like(v_lin)
        else:
            vf = torch.as_tensor(fluid_vel, device=dev, dtype=dt_t)
            if vf.ndim == 1:
                v_fl = vf[None, None, :].expand_as(v_lin)
            elif vf.ndim == 2:
                v_fl = vf[:, None, :].expand_as(v_lin)
            else:
                v_fl = vf[:, self.body_idx, :]

        # World center-of-pressure arm and world normal
        r_cp_w = torch.matmul(R, self.local_pos[None, :, :, None]).squeeze(-1)     # [B, S, 3]
        n_w = torch.matmul(R, self.local_normal[None, :, :, None]).squeeze(-1)     # [B, S, 3]

        # Relative velocity at center of pressure
        v_cp = v_lin + torch.linalg.cross(w_ang, r_cp_w, dim=-1) - v_fl            # [B, S, 3]
        speed2 = (v_cp * v_cp).sum(dim=-1)                                         # [B, S]
        speed = torch.sqrt(speed2.clamp_min(1e-24))                                # [B, S]
        moving = speed > 1e-9
        u_hat = torch.where(moving[..., None], v_cp / speed[..., None], torch.zeros_like(v_cp))

        # Angle of attack: sin(alpha) = -(u_hat . n_w)
        u_dot_n = (u_hat * n_w).sum(dim=-1)
        sin_a = (-u_dot_n).clamp(-1.0, 1.0)
        alpha = torch.asin(sin_a)

        # Lift direction: projection of n_w perpendicular to u_hat (orthogonal to v_cp!)
        l_perp = n_w - u_dot_n[..., None] * u_hat
        l_norm = torch.linalg.vector_norm(l_perp, dim=-1, keepdim=True)
        l_hat = torch.where(l_norm > 1e-9, l_perp / l_norm.clamp_min(1e-9), torch.zeros_like(l_perp))

        # Lift & drag polar (smooth blend or pure flat-plate when stall_angle <= 0)
        cl_lin = self.cl_slope[None] * alpha
        cl_plate = self.cl_max_plate[None] * torch.sin(2.0 * alpha)
        cd_ind = self.cd0[None] + (cl_lin * cl_lin) * self.inv_pi_e_ar[None]
        cd_plate = self.cd0[None] + self.cd_perp[None] * (sin_a * sin_a)

        w_stall = torch.where(
            self.stall_angle[None] > 0.0,
            torch.sigmoid(self.stall_sharp[None] * (alpha.abs() - self.stall_angle[None])),
            torch.ones_like(alpha),
        )
        c_l = (1.0 - w_stall) * cl_lin + w_stall * cl_plate
        c_d = (1.0 - w_stall) * cd_ind + w_stall * cd_plate

        if isinstance(submerged_fraction, (int, float)):
            sub_val: torch.Tensor | float = float(submerged_fraction)
            sub_s: torch.Tensor | float = sub_val
        else:
            sub_t = torch.as_tensor(submerged_fraction, device=dev, dtype=dt_t)
            sub_val = sub_t
            sub_s = sub_t[..., None] if sub_t.ndim > 0 else sub_t
        q_dyn = 0.5 * self.rho[None] * speed2 * self.area[None] * sub_val          # [B, S]
        f_lift = (q_dyn * c_l)[..., None] * l_hat
        f_drag = -(q_dyn * c_d)[..., None] * u_hat
        f_surf = f_lift + f_drag
        t_surf = torch.linalg.cross(r_cp_w, f_surf, dim=-1)

        # Body-frame anisotropic quadratic drag + rotational damping
        v_rel_b = torch.matmul(R.transpose(-1, -2), (v_lin - v_fl)[..., None]).squeeze(-1)
        w_b = torch.matmul(R.transpose(-1, -2), w_ang[..., None]).squeeze(-1)
        f_bdrag_loc = -0.5 * self.rho[None, :, None] * self.body_drag[None] * v_rel_b * v_rel_b.abs() * sub_s
        t_rdrag_loc = -0.5 * self.rho[None, :, None] * self.rot_drag[None] * w_b * w_b.abs() * sub_s

        # Fossen (2011) added-mass Coriolis / Munk moment + inertial acceleration
        ma_l = self.ma_lin[None] * sub_s
        ma_a = self.ma_ang[None] * sub_s
        p_a = ma_l * v_rel_b
        L_a = ma_a * w_b
        f_am_loc = -torch.linalg.cross(w_b, p_a, dim=-1)
        t_am_loc = -torch.linalg.cross(v_rel_b, p_a, dim=-1) - torch.linalg.cross(w_b, L_a, dim=-1)

        if body_acc is not None:
            ba = body_acc[None] if body_acc.ndim == 2 else body_acc
            a_lin_w = ba[:, self.body_idx, 0:3]
            a_ang_w = ba[:, self.body_idx, 3:6]
            a_lin_b = torch.matmul(R.transpose(-1, -2), a_lin_w[..., None]).squeeze(-1)
            a_ang_b = torch.matmul(R.transpose(-1, -2), a_ang_w[..., None]).squeeze(-1)
            f_am_loc = f_am_loc - ma_l * a_lin_b
            t_am_loc = t_am_loc - ma_a * a_ang_b

        f_extra_w = torch.matmul(R, (f_bdrag_loc + f_am_loc)[..., None]).squeeze(-1)
        t_extra_w = torch.matmul(R, (t_rdrag_loc + t_am_loc)[..., None]).squeeze(-1)

        f_tot = f_surf + f_extra_w
        t_tot = t_surf + t_extra_w

        out_f = torch.zeros((B, self.n_bodies, 3), device=dev, dtype=dt_t)
        out_t = torch.zeros((B, self.n_bodies, 3), device=dev, dtype=dt_t)
        idx_exp = self.body_idx[None, :, None].expand(B, self.n_surf, 3)
        out_f.scatter_add_(1, idx_exp, f_tot)
        out_t.scatter_add_(1, idx_exp, t_tot)

        if squeeze:
            return out_f[0], out_t[0]
        return out_f, out_t

    def compute_wrench_6d(
        self,
        body_x: torch.Tensor,
        body_v: torch.Tensor,
        *,
        body_acc: torch.Tensor | None = None,
        fluid_vel: torch.Tensor | None = None,
        submerged_fraction: torch.Tensor | float = 1.0,
    ) -> torch.Tensor:
        """Return concatenated ``[force_w, torque_w]`` tensor of shape ``[B, N_b, 6]`` (or ``[N_b, 6]``)."""
        f_w, t_w = self.compute_wrenches(
            body_x, body_v, body_acc=body_acc, fluid_vel=fluid_vel, submerged_fraction=submerged_fraction
        )
        return torch.cat((f_w, t_w), dim=-1)
