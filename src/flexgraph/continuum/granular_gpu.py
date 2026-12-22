"""NVRTC GPU 3D Granular / Sand / Soil Multi-Physics Solvers (DEM + MLS-MPM).

Zero-``nvcc`` CUDA C++ kernels compiled natively for ``sm_120`` (Blackwell) via
``serpworm.physics.rom_nvrtc.NvrtcModule`` on PyTorch's active CUDA stream.

Implements BOTH real 3D granular paradigms with two-way rigid-body coupling:
  1. ``GranularDemGpuSolver`` (Discrete Element Method):
     * 3D uniform-grid spatial hashing on GPU via lock-free atomic cell linked lists
       with exact integer cell-coordinate verification (zero hash-collision double counting,
       unbounded 3D coordinates, zero cell-overflow drops).
     * Nonlinear Hertz-Mindlin normal contact + Mindlin-Coulomb tangential stick-slip
       friction + Ai/Type-C rolling resistance for gravel, pebbles, and sand grains.
     * ``ComposableSDFWorld`` contact + exact Newton's 3rd law two-way rigid-body coupling.
  2. ``MlsMpmSoilGpuSolver`` (3D Moving Least Squares MPM with Drucker-Prager Plasticity):
     * Quadratic B-spline P2G -> Grid Gravity/SDF/Coupling -> G2P in NVRTC ``sm_120``.
     * Exact 3x3 Jacobi Signed SVD + Klár et al. (2016) Hencky-strain **Drucker-Prager**
       yield-surface return mapping on GPU (supporting cohesionless dry sand AND cohesive soil).
     * Exact Newton's 3rd law two-way rigid-body coupling (both standalone particle impulse
       coupling and grid-level continuum coupling inside P2G/Grid/G2P substeps).
"""
from __future__ import annotations

import ctypes
import math
from typing import Sequence

import torch

from flexgraph.continuum.soft_fem_gpu import (
    _build_continuum_preamble,
    _compile_continuum_module,
    _prepare_body_inputs,
    _prepare_box_inputs,
    _ptr,
)
from flexgraph.gpu_nvrtc import is_gpu_nvrtc_available
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF

__all__ = [
    'GranularDemGpuSolver',
    'MlsMpmSoilGpuSolver',
    'cohesion_pa_to_hencky',
    'make_granular_column',
    'make_granular_bed',
]


def cohesion_pa_to_hencky(
    cohesion_pa: float,
    youngs_modulus: float,
    poisson_ratio: float,
    friction_angle_deg: float,
) -> float:
    """Convert Mohr-Coulomb cohesion ``c [Pa]`` to Hencky volumetric strain threshold ``c_eps = c*cot(phi)/K``."""
    c_pa = max(0.0, float(cohesion_pa))
    if c_pa <= 0.0:
        return 0.0
    bulk_k = max(float(youngs_modulus) / (3.0 * (1.0 - 2.0 * float(poisson_ratio))), 1e-6)
    tan_phi = max(math.tan(math.radians(float(friction_angle_deg))), 1e-3)
    return float(c_pa / (bulk_k * tan_phi))


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


# ---------------------------------------------------------------------------
# Built-in Particle Initializers (Columns & Soil Beds)
# ---------------------------------------------------------------------------
def make_granular_column(
    nx: int,
    ny: int,
    nz: int,
    radius: float = 0.008,
    *,
    center: tuple[float, float] = (0.0, 0.0),
    z_base: float = 0.0,
    spacing_scale: float = 2.02,
    jitter: float = 0.08,
    cylindrical: bool = False,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Generate a jittered 3D granular column ``[N, 3]`` for angle-of-repose collapse tests."""
    sp = float(spacing_scale) * float(radius)
    xs = (torch.arange(int(nx), dtype=torch.float64) - 0.5 * (int(nx) - 1)) * sp + float(center[0])
    ys = (torch.arange(int(ny), dtype=torch.float64) - 0.5 * (int(ny) - 1)) * sp + float(center[1])
    zs = (torch.arange(int(nz), dtype=torch.float64) + 0.5) * sp + float(z_base)
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing='ij')
    pts = torch.stack((gx, gy, gz), dim=-1).reshape(-1, 3)

    if cylindrical:
        r_col = 0.5 * min(int(nx), int(ny)) * sp
        dx = pts[:, 0] - float(center[0])
        dy = pts[:, 1] - float(center[1])
        pts = pts[(dx * dx + dy * dy) <= (r_col * r_col)]

    if jitter > 0.0 and pts.shape[0] > 0:
        gen = torch.Generator(device='cpu').manual_seed(int(seed))
        amp = float(jitter) * float(radius)
        noise = (2.0 * torch.rand(pts.shape, generator=gen, dtype=torch.float64) - 1.0) * amp
        pts = pts + noise
        pts[:, 2] = pts[:, 2].clamp_min(float(z_base) + float(radius))

    return pts.to(dtype=dtype).contiguous()


def make_granular_bed(
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_range: tuple[float, float],
    spacing: float,
    *,
    jitter: float = 0.15,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Generate a 3D granular/soil bed ``[N, 3]`` filling ``[x0,x1] x [y0,y1] x [z0,z1]``."""
    sp = float(spacing)
    x0, x1 = float(x_range[0]), float(x_range[1])
    y0, y1 = float(y_range[0]), float(y_range[1])
    z0, z1 = float(z_range[0]), float(z_range[1])
    nx = max(1, int(math.floor((x1 - x0) / sp)))
    ny = max(1, int(math.floor((y1 - y0) / sp)))
    nz = max(1, int(math.floor((z1 - z0) / sp)))
    xs = torch.linspace(x0 + 0.5 * sp, x1 - 0.5 * sp, nx, dtype=torch.float64)
    ys = torch.linspace(y0 + 0.5 * sp, y1 - 0.5 * sp, ny, dtype=torch.float64)
    zs = torch.linspace(z0 + 0.5 * sp, z1 - 0.5 * sp, nz, dtype=torch.float64)
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing='ij')
    pts = torch.stack((gx, gy, gz), dim=-1).reshape(-1, 3)

    if jitter > 0.0 and pts.shape[0] > 0:
        gen = torch.Generator(device='cpu').manual_seed(int(seed))
        amp = float(jitter) * sp
        noise = (2.0 * torch.rand(pts.shape, generator=gen, dtype=torch.float64) - 1.0) * amp
        pts = pts + noise
        pts[:, 0] = pts[:, 0].clamp(x0 + 0.25 * sp, x1 - 0.25 * sp)
        pts[:, 1] = pts[:, 1].clamp(y0 + 0.25 * sp, y1 - 0.25 * sp)
        pts[:, 2] = pts[:, 2].clamp(z0 + 0.25 * sp, z1 - 0.25 * sp)

    return pts.to(dtype=dtype).contiguous()


_ANISO_OBB_CUDA_HELPER = r"""
// Directional anisotropic elliptic Coulomb OBB contact impulse helper (exact Newton's 3rd law).
// aniso_mu = (mu_fwd_x, mu_rev_x, mu_lat_y) in the OBB's local frame, where local -X is
// forward travel (vt_x = dot(pv - vb, +local_x) >= 0 -> low mu_fwd_x) and local +X is
// backward locked-ratchet slip (vt_x < 0 -> high mu_rev_x). Reduces identically to isotropic
// eval_rigid_obb_contact_impulse when has_aniso == 0 or mu_fwd == mu_rev == mu_lat.
__device__ __forceinline__ bool eval_rigid_obb_aniso_contact_impulse(
    const real_t px[3], const real_t pv[3], real_t m_i, real_t r_i,
    const real_t bx[3], const real_t bv_lin[3], const real_t bv_ang[3],
    const real_t box_p[3], const real_t box_q[4], const real_t box_h[3], real_t m_b,
    real_t dt, real_t mu_iso, int has_aniso, const real_t* aniso_mu,
    real_t restitution, real_t k_user, real_t c_user,
    real_t J_out[3], real_t r_lever[3], real_t push_out[3],
    real_t vt_share = R(1.0)
) {
    if (!has_aniso || aniso_mu == nullptr) {
        return eval_rigid_obb_contact_impulse(
            px, pv, m_i, r_i, bx, bv_lin, bv_ang,
            box_p, box_q, box_h, m_b,
            dt, mu_iso, restitution, k_user, c_user, J_out, r_lever, push_out, vt_share
        );
    }

    real_t qn[4], R_m[9];
    unit4(box_q, qn);
    qto_mat(qn, R_m);

    real_t dp[3] = {px[0] - box_p[0], px[1] - box_p[1], px[2] - box_p[2]};
    real_t pl[3] = {
        R_m[0] * dp[0] + R_m[3] * dp[1] + R_m[6] * dp[2],
        R_m[1] * dp[0] + R_m[4] * dp[1] + R_m[7] * dp[2],
        R_m[2] * dp[0] + R_m[5] * dp[1] + R_m[8] * dp[2]
    };
    real_t ql[3] = {
        r_clamp(pl[0], -box_h[0], box_h[0]),
        r_clamp(pl[1], -box_h[1], box_h[1]),
        r_clamp(pl[2], -box_h[2], box_h[2])
    };
    real_t dl[3] = {pl[0] - ql[0], pl[1] - ql[1], pl[2] - ql[2]};
    real_t d2 = dl[0] * dl[0] + dl[1] * dl[1] + dl[2] * dl[2];
    if (!r_isfinite(d2)) return false;

    real_t nl[3] = {R(0.0), R(0.0), R(1.0)};
    real_t ql_surf[3] = {ql[0], ql[1], ql[2]};
    real_t pen = R(0.0);
    // Wheel cylinders (hz >= hx) use exact full circular CAD tire geometry (radius R_arc = hx,
    // axle at z_ax = -hz + hx, bottom at z = -hz, width 2*hy) with zero upper wall plow.
    // Cubic-equal half-extents (hx == hy == hz) signal an exact sphere collider (CY-15A omni casters).
    const bool is_sphere = (box_h[0] > R(0.0))
        && (r_abs(box_h[0] - box_h[1]) <= R(1e-6) * r_max(box_h[0], R(1.0)))
        && (r_abs(box_h[0] - box_h[2]) <= R(1e-6) * r_max(box_h[0], R(1.0)));
    const real_t housing_h = R(0.022);
    bool on_upper_housing = false;
    if (is_sphere) {
        real_t R_sph = box_h[0];
        if (pl[2] > housing_h) return false;
        if (pl[2] > R(0.0)) {
            on_upper_housing = true;
            real_t rho_xy = r_sqrt(pl[0] * pl[0] + pl[1] * pl[1]);
            if (!r_isfinite(rho_xy) || rho_xy >= R_sph + r_i) return false;
            if (rho_xy > EPS_PIVOT) {
                real_t inv_r = R(1.0) / rho_xy;
                nl[0] = pl[0] * inv_r; nl[1] = pl[1] * inv_r; nl[2] = R(0.0);
            } else {
                nl[0] = R(1.0); nl[1] = R(0.0); nl[2] = R(0.0);
            }
            ql_surf[0] = R_sph * nl[0];
            ql_surf[1] = R_sph * nl[1];
            ql_surf[2] = pl[2];
            pen = R_sph + r_i - rho_xy;
        } else {
            real_t d_c = r_sqrt(pl[0] * pl[0] + pl[1] * pl[1] + pl[2] * pl[2]);
            if (!r_isfinite(d_c) || d_c >= R_sph + r_i) return false;
            if (d_c > EPS_PIVOT) {
                real_t inv_dc = R(1.0) / d_c;
                nl[0] = pl[0] * inv_dc; nl[1] = pl[1] * inv_dc; nl[2] = pl[2] * inv_dc;
            } else {
                nl[0] = R(0.0); nl[1] = R(0.0); nl[2] = R(-1.0);
            }
            ql_surf[0] = R_sph * nl[0];
            ql_surf[1] = R_sph * nl[1];
            ql_surf[2] = R_sph * nl[2];
            pen = R_sph + r_i - d_c;
        }
    } else if (box_h[2] >= box_h[0]) {
        real_t R_arc = box_h[0];
        real_t z_ax = -box_h[2] + R_arc;
        if (pl[2] > z_ax + housing_h) return false;
        real_t cx_s = R(0.0);
        real_t dx_c = pl[0];
        if (pl[2] > z_ax) on_upper_housing = true;
        real_t dz_c = (pl[2] > z_ax) ? R(0.0) : (pl[2] - z_ax);
        real_t rho = r_sqrt(dx_c * dx_c + dz_c * dz_c);
        real_t rx_u = (rho > EPS_SAFE) ? (dx_c / rho) : ((pl[0] >= R(0.0)) ? R(1.0) : R(-1.0));
        real_t rz_u = (pl[2] > z_ax) ? R(0.0) : ((rho > EPS_SAFE) ? (dz_c / rho) : R(-1.0));
        real_t sd_xz = rho - R_arc;
        real_t sd_y = r_abs(pl[1]) - box_h[1];
        if (sd_xz > R(0.0) || sd_y > R(0.0)) {
            real_t ox_d = r_max(sd_xz, R(0.0));
            real_t oy_d = r_max(sd_y, R(0.0));
            real_t d = r_sqrt(ox_d * ox_d + oy_d * oy_d);
            if (!r_isfinite(d) || d >= r_i) return false;
            real_t sy = (pl[1] >= R(0.0)) ? R(1.0) : R(-1.0);
            if (d > EPS_PIVOT) {
                real_t inv_d = R(1.0) / d;
                nl[0] = (ox_d * rx_u) * inv_d;
                nl[1] = (oy_d * sy) * inv_d;
                nl[2] = (ox_d * rz_u) * inv_d;
            } else {
                nl[0] = rx_u; nl[1] = R(0.0); nl[2] = rz_u;
            }
            ql_surf[0] = (sd_xz > R(0.0)) ? (cx_s + R_arc * rx_u) : pl[0];
            ql_surf[1] = r_clamp(pl[1], -box_h[1], box_h[1]);
            ql_surf[2] = (pl[2] > z_ax) ? pl[2] : ((sd_xz > R(0.0)) ? (z_ax + R_arc * rz_u) : pl[2]);
            pen = r_i - d;
        } else {
            real_t d_tread = -sd_xz;
            real_t d_side = -sd_y;
            real_t sy = (pl[1] >= R(0.0)) ? R(1.0) : R(-1.0);
            if (d_tread <= d_side) {
                nl[0] = rx_u; nl[1] = R(0.0); nl[2] = rz_u;
                ql_surf[0] = cx_s + R_arc * rx_u; ql_surf[1] = pl[1];
                ql_surf[2] = (pl[2] > z_ax) ? pl[2] : (z_ax + R_arc * rz_u);
                pen = r_i + d_tread;
            } else {
                nl[0] = R(0.0); nl[1] = sy; nl[2] = R(0.0);
                ql_surf[0] = pl[0]; ql_surf[1] = sy * box_h[1]; ql_surf[2] = pl[2];
                pen = r_i + d_side;
            }
        }
    } else if (d2 > EPS_PIVOT) {
        real_t d = r_sqrt(d2);
        if (d >= r_i) return false;
        real_t inv_d = R(1.0) / d;
        nl[0] = dl[0] * inv_d; nl[1] = dl[1] * inv_d; nl[2] = dl[2] * inv_d;
        pen = r_i - d;
    } else {
        real_t px_d = box_h[0] - r_abs(pl[0]);
        real_t py_d = box_h[1] - r_abs(pl[1]);
        real_t pz_d = box_h[2] - r_abs(pl[2]);
        int k = (px_d <= py_d && px_d <= pz_d) ? 0 : ((py_d <= pz_d) ? 1 : 2);
        real_t pk = (k == 0) ? px_d : ((k == 1) ? py_d : pz_d);
        real_t sgn = (pl[k] >= R(0.0)) ? R(1.0) : R(-1.0);
        nl[0] = (k == 0) ? sgn : R(0.0);
        nl[1] = (k == 1) ? sgn : R(0.0);
        nl[2] = (k == 2) ? sgn : R(0.0);
        ql_surf[0] = pl[0]; ql_surf[1] = pl[1]; ql_surf[2] = pl[2];
        ql_surf[k] = sgn * box_h[k];
        pen = r_i + pk;
    }

    real_t n[3] = {
        R_m[0] * nl[0] + R_m[1] * nl[1] + R_m[2] * nl[2],
        R_m[3] * nl[0] + R_m[4] * nl[1] + R_m[5] * nl[2],
        R_m[6] * nl[0] + R_m[7] * nl[1] + R_m[8] * nl[2]
    };
    real_t pc[3] = {
        box_p[0] + R_m[0] * ql_surf[0] + R_m[1] * ql_surf[1] + R_m[2] * ql_surf[2],
        box_p[1] + R_m[3] * ql_surf[0] + R_m[4] * ql_surf[1] + R_m[5] * ql_surf[2],
        box_p[2] + R_m[6] * ql_surf[0] + R_m[7] * ql_surf[1] + R_m[8] * ql_surf[2]
    };
    r_lever[0] = pc[0] - bx[0];
    r_lever[1] = pc[1] - bx[1];
    r_lever[2] = pc[2] - bx[2];
    push_out[0] = pen * n[0];
    push_out[1] = pen * n[1];
    push_out[2] = pen * n[2];

    real_t wxr[3];
    cross3(bv_ang, r_lever, wxr);
    real_t vb[3] = {bv_lin[0] + wxr[0], bv_lin[1] + wxr[1], bv_lin[2] + wxr[2]};
    real_t vrel[3] = {pv[0] - vb[0], pv[1] - vb[1], pv[2] - vb[2]};
    real_t vn = dot3(vrel, n);

    real_t w_i = (m_i > EPS_SAFE) ? (R(1.0) / m_i) : R(0.0);
    real_t w_b = (m_b > EPS_SAFE && m_b < R(1e12)) ? (R(1.0) / m_b) : R(0.0);
    real_t w_sum = w_i + w_b;
    if (w_sum <= EPS_SAFE) return false;
    real_t m_eff = R(1.0) / w_sum;

    real_t Jn = R(0.0);
    if (k_user > R(0.0)) {
        real_t k_cap = R(0.35) * m_eff / r_max(dt * dt, R(1e-12));
        real_t k_eff = r_min(k_user, k_cap);
        real_t c_eff = (c_user >= R(0.0)) ? r_min(c_user, R(0.8) * m_eff / r_max(dt, R(1e-9)))
                                          : (R(1.2) * r_sqrt(k_eff * m_eff));
        if (on_upper_housing) {
            k_eff *= R(0.15);
            c_eff *= R(0.25);
        }
        real_t fn = k_eff * pen - c_eff * vn;
        if (fn > R(0.0)) Jn = fn * dt;
    } else {
        real_t v_bias = r_min(R(0.30) * pen / r_max(dt, R(1e-9)), R(1.5));
        real_t v_bounce = (vn < R(0.0)) ? (-restitution * vn) : R(0.0);
        real_t dv_n = r_max(v_bias, v_bounce) - vn;
        if (dv_n > R(0.0)) Jn = m_eff * dv_n;
    }
    if (Jn <= R(0.0)) return false;

    real_t vt[3] = {vrel[0] - vn * n[0], vrel[1] - vn * n[1], vrel[2] - vn * n[2]};
    real_t ax_x[3] = {R_m[0], R_m[3], R_m[6]};
    real_t ax_dot_n = dot3(ax_x, n);
    real_t tx_raw[3] = {
        ax_x[0] - ax_dot_n * n[0],
        ax_x[1] - ax_dot_n * n[1],
        ax_x[2] - ax_dot_n * n[2]
    };
    real_t tx_norm = norm3(tx_raw);
    real_t tx[3], ty[3];
    bool x_in_tangent = (tx_norm > R(1e-4));
    if (x_in_tangent) {
        real_t inv_txn = R(1.0) / tx_norm;
        tx[0] = tx_raw[0] * inv_txn;
        tx[1] = tx_raw[1] * inv_txn;
        tx[2] = tx_raw[2] * inv_txn;
        cross3(n, tx, ty);
    } else {
        real_t ax_y[3] = {R_m[1], R_m[4], R_m[7]};
        real_t ay_dot_n = dot3(ax_y, n);
        real_t ty_raw[3] = {
            ax_y[0] - ay_dot_n * n[0],
            ax_y[1] - ay_dot_n * n[1],
            ax_y[2] - ay_dot_n * n[2]
        };
        unit3(ty_raw, ty);
        cross3(ty, n, tx);
    }

    real_t vt_x = dot3(vt, tx);
    real_t vt_y = dot3(vt, ty);
    real_t mu_fwd = r_max(aniso_mu[0], R(0.0));
    real_t mu_rev = r_max(aniso_mu[1], R(0.0));
    real_t mu_lat = r_max(aniso_mu[2], R(0.0));
    real_t mu_x = x_in_tangent ? ((vt_x >= R(0.0)) ? mu_fwd : mu_rev) : mu_lat;
    real_t mu_y = mu_lat;

    real_t coeff_t = R(0.95) * vt_share * m_eff;
    real_t jx_des = -coeff_t * vt_x;
    real_t jy_des = -coeff_t * vt_y;
    real_t lx = mu_x * Jn;
    real_t ly = mu_y * Jn;

    real_t jx = R(0.0), jy = R(0.0);
    if (lx <= EPS_SAFE && ly <= EPS_SAFE) {
        jx = R(0.0); jy = R(0.0);
    } else if (lx <= EPS_SAFE) {
        jx = R(0.0);
        jy = r_clamp(jy_des, -ly, ly);
    } else if (ly <= EPS_SAFE) {
        jy = R(0.0);
        jx = r_clamp(jx_des, -lx, lx);
    } else if (lx < R(0.25) * ly) {
        // Free-rolling wheel: decouple axle rolling drag from orthogonal lateral tire traction
        jx = r_clamp(jx_des, -lx, lx);
        jy = r_clamp(jy_des, -ly, ly);
    } else {
        real_t rx = jx_des / lx;
        real_t ry = jy_des / ly;
        real_t r2 = rx * rx + ry * ry;
        if (r2 > R(1.0)) {
            real_t inv_r = R(1.0) / r_sqrt(r2);
            jx = jx_des * inv_r;
            jy = jy_des * inv_r;
        } else {
            jx = jx_des;
            jy = jy_des;
        }
    }

    J_out[0] = Jn * n[0] + jx * tx[0] + jy * ty[0];
    J_out[1] = Jn * n[1] + jx * tx[1] + jy * ty[1];
    J_out[2] = Jn * n[2] + jx * tx[2] + jy * ty[2];
    return true;
}
"""


# ---------------------------------------------------------------------------
# CUDA Kernels: 3D Spatial-Hash Discrete Element Method (DEM)
# ---------------------------------------------------------------------------
def _generate_dem_cuda_source(world: ComposableSDFWorld, use_fp64: bool) -> tuple[str, list[float]]:
    preamble, sdf_vals = _build_continuum_preamble(world, use_fp64)
    body = _ANISO_OBB_CUDA_HELPER + r"""
#if FG_USE_FP64
#define r_floor(x) floor(x)
#else
#define r_floor(x) floorf(x)
#endif

__device__ __forceinline__ uint32_t dem_hash(int ix, int iy, int iz, uint32_t mask) {
    uint32_t h = ((uint32_t)ix * 73856093u) ^ ((uint32_t)iy * 19349663u) ^ ((uint32_t)iz * 83492791u);
    return h & mask;
}

extern "C" __global__ void dem_clear_hash_kernel(
    int total_buckets,
    int* __restrict__ cell_head
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_buckets) return;
    cell_head[idx] = -1;
}

extern "C" __global__ void dem_insert_hash_kernel(
    int B, int N, int M_buckets,
    real_t inv_cell_size,
    const real_t* __restrict__ x,    // [B, N, 3]
    int* __restrict__ cell_head,     // [B, M_buckets]
    int* __restrict__ cell_next,     // [B, N]
    int* __restrict__ cell_coord     // [B, N, 3]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int i = idx - e * N;
    int off = idx * 3;

    int ix = (int)r_floor(x[off + 0] * inv_cell_size);
    int iy = (int)r_floor(x[off + 1] * inv_cell_size);
    int iz = (int)r_floor(x[off + 2] * inv_cell_size);
    cell_coord[off + 0] = ix;
    cell_coord[off + 1] = iy;
    cell_coord[off + 2] = iz;

    uint32_t b = dem_hash(ix, iy, iz, (uint32_t)(M_buckets - 1));
    int old = atomicExch(cell_head + e * M_buckets + (int)b, i);
    cell_next[idx] = old;
}

extern "C" __global__ void dem_forces_kernel(
    int B, int N, int M_buckets,
    real_t dt_sub,
    real_t gx, real_t gy, real_t gz,
    real_t E_star, real_t G_star, real_t beta_e,
    real_t mu_pp, real_t mu_roll,
    real_t E_star_wall, real_t mu_wall,
    int enable_sleep, real_t wake_v,
    const unsigned char* __restrict__ awake,
    unsigned char* __restrict__ wake_next,
    const real_t* __restrict__ radii,     // [N]
    const real_t* __restrict__ mass,      // [N]
    const real_t* __restrict__ x,         // [B, N, 3]
    const real_t* __restrict__ sleep_ref_x, // [B, N, 3]
    const real_t* __restrict__ v,         // [B, N, 3]
    const real_t* __restrict__ omega,     // [B, N, 3]
    const int* __restrict__ cell_head,    // [B, M_buckets]
    const int* __restrict__ cell_next,    // [B, N]
    const int* __restrict__ cell_coord,   // [B, N, 3]
    const real_t* __restrict__ sdf_buf,
    real_t* __restrict__ f_out,           // [B, N, 3]
    real_t* __restrict__ tau_out          // [B, N, 3]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int i = idx - e * N;
    int pbase = e * N;
    int hbase = e * M_buckets;
    int off = idx * 3;

    real_t xi[3] = {x[off + 0], x[off + 1], x[off + 2]};
    real_t vi[3] = {v[off + 0], v[off + 1], v[off + 2]};
    real_t wi[3] = {omega[off + 0], omega[off + 1], omega[off + 2]};
    real_t ri = radii[i];
    real_t mi = mass[i];
    real_t Ii = R(0.4) * mi * ri * ri;

    int ix = cell_coord[off + 0];
    int iy = cell_coord[off + 1];
    int iz = cell_coord[off + 2];
    uint32_t mask = (uint32_t)(M_buckets - 1);

    // Contact-wake sleeping check: remain strictly frozen until hit by a moving grain or a local neighbor wakes and removes support
    if (enable_sleep && awake != nullptr && awake[idx] == 0) {
        real_t fn_z_up = R(0.0);
        bool wake_hit = false;
        bool nbr_support_moved = false;
        for (int dx = -1; dx <= 1; ++dx) {
            int cx = ix + dx;
            for (int dy = -1; dy <= 1; ++dy) {
                int cy = iy + dy;
                for (int dz = -1; dz <= 1; ++dz) {
                    int cz = iz + dz;
                    uint32_t b = dem_hash(cx, cy, cz, mask);
                    for (int j = cell_head[hbase + (int)b]; j != -1; j = cell_next[pbase + j]) {
                        if (j == i) continue;
                        int j_idx = pbase + j;
                        int joff = j_idx * 3;
                        if (cell_coord[joff + 0] != cx || cell_coord[joff + 1] != cy || cell_coord[joff + 2] != cz) {
                            continue;
                        }
                        if (awake[j_idx] != 0 && x[joff + 2] < xi[2]) {
                            real_t dm0 = x[joff + 0] - sleep_ref_x[joff + 0];
                            real_t dm1 = x[joff + 1] - sleep_ref_x[joff + 1];
                            real_t dm2 = x[joff + 2] - sleep_ref_x[joff + 2];
                            if (dm0 * dm0 + dm1 * dm1 + dm2 * dm2 > R(4e-6)) {
                                nbr_support_moved = true;
                            }
                        }
                        real_t d[3] = {xi[0] - x[joff + 0], xi[1] - x[joff + 1], xi[2] - x[joff + 2]};
                        real_t rj = radii[j];
                        real_t r_sum = ri + rj;
                        real_t d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                        if (d2 >= r_sum * r_sum || d2 <= EPS_PIVOT) continue;
                        real_t dist = r_sqrt(d2);
                        real_t pen = r_sum - dist;
                        real_t inv_d = R(1.0) / dist;
                        real_t nx = d[0] * inv_d, ny = d[1] * inv_d, nz = d[2] * inv_d;
                        if (nz > R(0.0)) {
                            real_t R_eff = (ri * rj) / r_sum;
                            fn_z_up += (R(4.0) / R(3.0)) * E_star * r_sqrt(R_eff * pen) * pen * nz;
                        }
                        if (awake[j_idx] != 0) {
                            real_t v_toward = v[joff + 0] * nx + v[joff + 1] * ny + v[joff + 2] * nz;
                            if (v_toward > wake_v) wake_hit = true;
                        }
                    }
                }
            }
        }
        SdfHit hit = sdf_world_query(xi[0], xi[1], xi[2], sdf_buf);
        real_t pen_w = ri - hit.phi;
        if (pen_w > R(0.0) && hit.normal[2] > R(0.0)) {
            fn_z_up += (R(4.0) / R(3.0)) * E_star_wall * r_sqrt(ri * pen_w) * pen_w * hit.normal[2];
        }
        if (wake_next != nullptr && (wake_hit || (nbr_support_moved && fn_z_up < R(0.25) * mi * r_abs(gz)))) {
            wake_next[idx] = 1;
        }
        f_out[off + 0] = R(0.0); f_out[off + 1] = R(0.0); f_out[off + 2] = R(0.0);
        tau_out[off + 0] = R(0.0); tau_out[off + 1] = R(0.0); tau_out[off + 2] = R(0.0);
        return;
    }

    real_t fi[3] = {mi * gx, mi * gy, mi * gz};
    real_t ti[3] = {R(0.0), R(0.0), R(0.0)};

    const real_t k_damp_fac = R(-2.0) * r_sqrt(R(5.0) / R(6.0)) * beta_e;
    const real_t inv_dt = R(1.0) / r_max(dt_sub, R(1e-9));

    // 1. Particle-particle Hertz-Mindlin + Coulomb friction + rolling resistance over 27 cells
    for (int dx = -1; dx <= 1; ++dx) {
        int cx = ix + dx;
        for (int dy = -1; dy <= 1; ++dy) {
            int cy = iy + dy;
            for (int dz = -1; dz <= 1; ++dz) {
                int cz = iz + dz;
                uint32_t b = dem_hash(cx, cy, cz, mask);
                for (int j = cell_head[hbase + (int)b]; j != -1; j = cell_next[pbase + j]) {
                    if (j == i) continue;
                    int j_idx = pbase + j;
                    int joff = j_idx * 3;
                    // Exact cell match prevents double-counting when distinct neighbor cells share a hash bucket
                    if (cell_coord[joff + 0] != cx || cell_coord[joff + 1] != cy || cell_coord[joff + 2] != cz) {
                        continue;
                    }
                    real_t d[3] = {xi[0] - x[joff + 0], xi[1] - x[joff + 1], xi[2] - x[joff + 2]};
                    real_t rj = radii[j];
                    real_t r_sum = ri + rj;
                    real_t d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if (d2 >= r_sum * r_sum || d2 <= EPS_PIVOT) continue;

                    real_t dist = r_sqrt(d2);
                    real_t pen = r_sum - dist;
                    real_t inv_d = R(1.0) / dist;
                    real_t n[3] = {d[0] * inv_d, d[1] * inv_d, d[2] * inv_d};

                    real_t mj = mass[j];
                    real_t Ij = R(0.4) * mj * rj * rj;
                    real_t R_eff = (ri * rj) / r_sum;
                    real_t m_eff = (mi * mj) / (mi + mj);
                    real_t I_eff = (Ii * Ij) / (Ii + Ij);

                    real_t ri_eff = r_max(ri - R(0.5) * pen, R(0.25) * ri);
                    real_t rj_eff = r_max(rj - R(0.5) * pen, R(0.25) * rj);

                    real_t arm_i[3] = {-ri_eff * n[0], -ri_eff * n[1], -ri_eff * n[2]};
                    real_t arm_j[3] = { rj_eff * n[0],  rj_eff * n[1],  rj_eff * n[2]};
                    real_t wxi[3], wxj[3];
                    cross3(wi, arm_i, wxi);
                    real_t wj[3] = {omega[joff + 0], omega[joff + 1], omega[joff + 2]};
                    cross3(wj, arm_j, wxj);

                    real_t vrel[3] = {
                        (vi[0] + wxi[0]) - (v[joff + 0] + wxj[0]),
                        (vi[1] + wxi[1]) - (v[joff + 1] + wxj[1]),
                        (vi[2] + wxi[2]) - (v[joff + 2] + wxj[2]),
                    };
                    real_t vn = dot3(vrel, n);

                    real_t sqrt_R_pen = r_sqrt(R_eff * pen);
                    real_t fn_el = (R(4.0) / R(3.0)) * E_star * sqrt_R_pen * pen;
                    real_t Sn = R(2.0) * E_star * sqrt_R_pen;
                    real_t cn = k_damp_fac * r_sqrt(Sn * m_eff);
                    real_t fn = r_max(R(0.0), fn_el - cn * vn);
                    // Symmetric CFL guard preserving F_ij == -F_ji exactly
                    real_t fn_cap = R(0.35) * m_eff * (pen * inv_dt * inv_dt + r_max(-vn, R(0.0)) * inv_dt);
                    fn = r_min(fn, fn_cap);
                    if (fn <= R(0.0)) continue;

                    // Mindlin-Coulomb tangential friction
                    real_t vt[3] = {vrel[0] - vn * n[0], vrel[1] - vn * n[1], vrel[2] - vn * n[2]};
                    real_t vt_mag = norm3(vt);
                    real_t ft[3] = {R(0.0), R(0.0), R(0.0)};
                    if (mu_pp > R(0.0) && vt_mag > EPS_SAFE) {
                        real_t St = R(8.0) * G_star * sqrt_R_pen;
                        real_t ct = k_damp_fac * r_sqrt(St * m_eff);
                        real_t gt = r_min(R(0.20) * m_eff * inv_dt, r_max(ct + St * dt_sub, R(0.16) * m_eff * inv_dt));
                        real_t ft_mag = r_min(mu_pp * fn, gt * vt_mag);
                        real_t sc = -ft_mag / vt_mag;
                        ft[0] = sc * vt[0]; ft[1] = sc * vt[1]; ft[2] = sc * vt[2];
                    }

                    // Tangential contact torque + Ai/Type-C rolling resistance
                    real_t tau_t[3];
                    cross3(arm_i, ft, tau_t);

                    real_t tau_r[3] = {R(0.0), R(0.0), R(0.0)};
                    if (mu_roll > R(0.0)) {
                        real_t w_rel[3] = {wi[0] - wj[0], wi[1] - wj[1], wi[2] - wj[2]};
                        real_t wr_mag = norm3(w_rel);
                        if (wr_mag > EPS_SAFE) {
                            real_t gr = R(0.16) * I_eff * inv_dt;
                            real_t tr_mag = r_min(mu_roll * R_eff * fn, gr * wr_mag);
                            real_t sr = -tr_mag / wr_mag;
                            tau_r[0] = sr * w_rel[0];
                            tau_r[1] = sr * w_rel[1];
                            tau_r[2] = sr * w_rel[2];
                        }
                    }

                    fi[0] += fn * n[0] + ft[0];
                    fi[1] += fn * n[1] + ft[1];
                    fi[2] += fn * n[2] + ft[2];
                    ti[0] += tau_t[0] + tau_r[0];
                    ti[1] += tau_t[1] + tau_r[1];
                    ti[2] += tau_t[2] + tau_r[2];
                }
            }
        }
    }

    // 2. ComposableSDFWorld Hertz-Mindlin boundary contact + friction + rolling resistance
    SdfHit hit = sdf_world_query(xi[0], xi[1], xi[2], sdf_buf);
    real_t pen_w = ri - hit.phi;
    if (pen_w > R(0.0)) {
        real_t n[3] = {hit.normal[0], hit.normal[1], hit.normal[2]};
        real_t ri_eff = r_max(ri - R(0.5) * pen_w, R(0.25) * ri);
        real_t arm_w[3] = {-ri_eff * n[0], -ri_eff * n[1], -ri_eff * n[2]};
        real_t wxr[3];
        cross3(wi, arm_w, wxr);
        real_t vc[3] = {vi[0] + wxr[0], vi[1] + wxr[1], vi[2] + wxr[2]};
        real_t vn = dot3(vc, n);

        real_t sqrt_R_pen = r_sqrt(ri * pen_w);
        real_t fn_el = (R(4.0) / R(3.0)) * E_star_wall * sqrt_R_pen * pen_w;
        real_t Sn = R(2.0) * E_star_wall * sqrt_R_pen;
        real_t cn = k_damp_fac * r_sqrt(Sn * mi);
        real_t fn = r_max(R(0.0), fn_el - cn * vn);
        real_t fn_cap = R(0.35) * mi * (pen_w * inv_dt * inv_dt + r_max(-vn, R(0.0)) * inv_dt);
        fn = r_min(fn, fn_cap);

        if (fn > R(0.0)) {
            real_t vt[3] = {vc[0] - vn * n[0], vc[1] - vn * n[1], vc[2] - vn * n[2]};
            real_t vt_mag = norm3(vt);
            real_t ft[3] = {R(0.0), R(0.0), R(0.0)};
            if (mu_wall > R(0.0) && vt_mag > EPS_SAFE) {
                real_t gt = R(0.20) * mi * inv_dt;
                real_t ft_mag = r_min(mu_wall * fn, gt * vt_mag);
                real_t sc = -ft_mag / vt_mag;
                ft[0] = sc * vt[0]; ft[1] = sc * vt[1]; ft[2] = sc * vt[2];
            }
            real_t tau_t[3];
            cross3(arm_w, ft, tau_t);

            real_t tau_r[3] = {R(0.0), R(0.0), R(0.0)};
            if (mu_roll > R(0.0)) {
                real_t w_mag = norm3(wi);
                if (w_mag > EPS_SAFE) {
                    real_t gr = R(0.45) * Ii * inv_dt;
                    real_t tr_mag = r_min(mu_roll * ri * fn, gr * w_mag);
                    real_t sr = -tr_mag / w_mag;
                    tau_r[0] = sr * wi[0]; tau_r[1] = sr * wi[1]; tau_r[2] = sr * wi[2];
                }
            }

            fi[0] += fn * n[0] + ft[0];
            fi[1] += fn * n[1] + ft[1];
            fi[2] += fn * n[2] + ft[2];
            ti[0] += tau_t[0] + tau_r[0];
            ti[1] += tau_t[1] + tau_r[1];
            ti[2] += tau_t[2] + tau_r[2];
        }
    }

    f_out[off + 0] = fi[0]; f_out[off + 1] = fi[1]; f_out[off + 2] = fi[2];
    tau_out[off + 0] = ti[0]; tau_out[off + 1] = ti[1]; tau_out[off + 2] = ti[2];
}

extern "C" __global__ void dem_integrate_kernel(
    int B, int N,
    real_t dt_sub, real_t linear_damp, real_t angular_damp, real_t max_speed,
    real_t sleep_v, real_t sleep_w, real_t sleep_a,
    int enable_sleep, int sleep_calm_ticks,
    unsigned char* __restrict__ awake,
    const unsigned char* __restrict__ wake_next,
    int* __restrict__ calm_steps,
    const real_t* __restrict__ radii,
    const real_t* __restrict__ mass,
    const real_t* __restrict__ f_in,
    const real_t* __restrict__ tau_in,
    real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ omega,
    real_t* __restrict__ q
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int i = idx - e * N;
    int off = idx * 3;
    int off4 = idx * 4;

    if (enable_sleep && awake != nullptr) {
        if (wake_next != nullptr && wake_next[idx] != 0) {
            awake[idx] = 1;
            if (calm_steps != nullptr) calm_steps[idx] = 0;
        }
        if (awake[idx] == 0) {
            v[off + 0] = R(0.0); v[off + 1] = R(0.0); v[off + 2] = R(0.0);
            omega[off + 0] = R(0.0); omega[off + 1] = R(0.0); omega[off + 2] = R(0.0);
            return;
        }
    }

    real_t mi = r_max(mass[i], EPS_SAFE);
    real_t ri = radii[i];
    real_t Ii = r_max(R(0.4) * mi * ri * ri, EPS_SAFE);
    real_t inv_m = R(1.0) / mi;
    real_t inv_I = R(1.0) / Ii;

    real_t fx = f_in[off + 0], fy = f_in[off + 1], fz = f_in[off + 2];
    if (!enable_sleep && sleep_v > R(0.0)) {
        real_t vx0 = v[off + 0], vy0 = v[off + 1], vz0 = v[off + 2];
        real_t wx0 = omega[off + 0], wy0 = omega[off + 1], wz0 = omega[off + 2];
        real_t v0_sq = vx0 * vx0 + vy0 * vy0 + vz0 * vz0;
        real_t w0_sq = wx0 * wx0 + wy0 * wy0 + wz0 * wz0;
        real_t a_sq = (fx * fx + fy * fy + fz * fz) * inv_m * inv_m;
        bool w_ok = (sleep_w <= R(0.0)) || (w0_sq < sleep_w * sleep_w);
        bool a_ok = (sleep_a <= R(0.0)) || (a_sq < sleep_a * sleep_a);
        if (v0_sq < sleep_v * sleep_v && w_ok && a_ok) {
            v[off + 0] = R(0.0); v[off + 1] = R(0.0); v[off + 2] = R(0.0);
            omega[off + 0] = R(0.0); omega[off + 1] = R(0.0); omega[off + 2] = R(0.0);
            return;
        }
    }

    real_t ld = R(1.0) / (R(1.0) + linear_damp * dt_sub);
    real_t ad = R(1.0) / (R(1.0) + angular_damp * dt_sub);

    real_t vx = (v[off + 0] + dt_sub * fx * inv_m) * ld;
    real_t vy = (v[off + 1] + dt_sub * fy * inv_m) * ld;
    real_t vz = (v[off + 2] + dt_sub * fz * inv_m) * ld;

    if (max_speed > R(0.0)) {
        real_t sp2 = vx * vx + vy * vy + vz * vz;
        if (sp2 > max_speed * max_speed) {
            real_t sc = max_speed / r_sqrt(sp2);
            vx *= sc; vy *= sc; vz *= sc;
        }
    }

    real_t wx = (omega[off + 0] + dt_sub * tau_in[off + 0] * inv_I) * ad;
    real_t wy = (omega[off + 1] + dt_sub * tau_in[off + 1] * inv_I) * ad;
    real_t wz = (omega[off + 2] + dt_sub * tau_in[off + 2] * inv_I) * ad;

    v[off + 0] = vx; v[off + 1] = vy; v[off + 2] = vz;
    omega[off + 0] = wx; omega[off + 1] = wy; omega[off + 2] = wz;
    x[off + 0] += dt_sub * vx;
    x[off + 1] += dt_sub * vy;
    x[off + 2] += dt_sub * vz;

    if (q != nullptr) {
        real_t qx = q[off4 + 0], qy = q[off4 + 1], qz = q[off4 + 2], qw = q[off4 + 3];
        real_t hdt = R(0.5) * dt_sub;
        real_t nqx = qx + hdt * ( wx * qw + wy * qz - wz * qy);
        real_t nqy = qy + hdt * (-wx * qz + wy * qw + wz * qx);
        real_t nqz = qz + hdt * ( wx * qy - wy * qx + wz * qw);
        real_t nqw = qw - hdt * ( wx * qx + wy * qy + wz * qz);
        real_t inv_qn = R(1.0) / r_max(r_sqrt(nqx * nqx + nqy * nqy + nqz * nqz + nqw * nqw), EPS_SAFE);
        q[off4 + 0] = nqx * inv_qn;
        q[off4 + 1] = nqy * inv_qn;
        q[off4 + 2] = nqz * inv_qn;
        q[off4 + 3] = nqw * inv_qn;
    }

    if (enable_sleep && awake != nullptr && sleep_v > R(0.0)) {
        real_t v_sq = vx * vx + vy * vy + vz * vz;
        real_t w_sq = wx * wx + wy * wy + wz * wz;
        bool w_ok = (sleep_w <= R(0.0)) || (w_sq < sleep_w * sleep_w);
        if (v_sq < sleep_v * sleep_v && w_ok) {
            int cs_n = (calm_steps != nullptr) ? (calm_steps[idx] + 1) : sleep_calm_ticks;
            if (cs_n >= sleep_calm_ticks) {
                awake[idx] = 0;
                if (calm_steps != nullptr) calm_steps[idx] = 0;
                v[off + 0] = R(0.0); v[off + 1] = R(0.0); v[off + 2] = R(0.0);
                omega[off + 0] = R(0.0); omega[off + 1] = R(0.0); omega[off + 2] = R(0.0);
            } else if (calm_steps != nullptr) {
                calm_steps[idx] = cs_n;
            }
        } else if (calm_steps != nullptr) {
            calm_steps[idx] = 0;
        }
    }
}

extern "C" __global__ void dem_couple_bodies_kernel(
    int B, int N, int N_b, int N_c, int N_box,
    real_t dt_imp, real_t dt_wrench,
    real_t mu, real_t restitution,
    real_t k_user, real_t c_user,
    const real_t* __restrict__ radii,
    const real_t* __restrict__ mass,
    const real_t* __restrict__ body_x,
    const real_t* __restrict__ body_v,
    const real_t* __restrict__ body_r,
    const real_t* __restrict__ body_m,
    const real_t* __restrict__ cap_a,
    const real_t* __restrict__ cap_b,
    const real_t* __restrict__ cap_r,
    const int* __restrict__ cap_owner,
    const real_t* __restrict__ box_p,
    const real_t* __restrict__ box_q,
    const real_t* __restrict__ box_h,
    const int* __restrict__ box_owner,
    int has_box_aniso,
    const real_t* __restrict__ box_aniso_mu,
    const real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ omega,
    real_t* __restrict__ body_wrench,
    unsigned char* __restrict__ awake
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int i = idx - e * N;
    int off = idx * 3;

    real_t ri = radii[i];
    real_t mi = r_max(mass[i], EPS_SAFE);
    real_t inv_m = R(1.0) / mi;
    real_t inv_I = R(1.0) / r_max(R(0.4) * mi * ri * ri, EPS_SAFE);

    real_t px[3] = {x[off + 0], x[off + 1], x[off + 2]};
    real_t pv[3] = {v[off + 0], v[off + 1], v[off + 2]};
    real_t pw[3] = {omega[off + 0], omega[off + 1], omega[off + 2]};
    real_t inv_dt_w = R(1.0) / r_max(dt_wrench, R(1e-12));
    bool hit = false;

    for (int b = 0; b < N_b; ++b) {
        int b_idx = e * N_b + b;
        real_t rb = body_r[b_idx];
        if (rb <= R(0.0)) continue;
        const real_t* bx = body_x + b_idx * 3;
        const real_t* bv = body_v + b_idx * 6;
        real_t mb = body_m[b_idx];
        real_t J[3], r_lev[3];
        if (eval_rigid_contact_impulse(
                px, pv, mi, ri,
                bx, bv, bv + 3, bx, rb, mb,
                dt_imp, mu, restitution, k_user, c_user, J, r_lev)) {
            hit = true;
            pv[0] += J[0] * inv_m;
            pv[1] += J[1] * inv_m;
            pv[2] += J[2] * inv_m;
            real_t diff[3] = {px[0] - bx[0], px[1] - bx[1], px[2] - bx[2]};
            real_t dn = norm3(diff);
            if (dn > EPS_SAFE) {
                real_t arm_g[3] = {-ri * diff[0] / dn, -ri * diff[1] / dn, -ri * diff[2] / dn};
                real_t dL[3];
                cross3(arm_g, J, dL);
                pw[0] += dL[0] * inv_I;
                pw[1] += dL[1] * inv_I;
                pw[2] += dL[2] * inv_I;
            }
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
                px, pv, mi, ri,
                bx, bv, bv + 3, closest, rc, mb,
                dt_imp, mu, restitution, k_user, c_user, J, r_lev)) {
            hit = true;
            pv[0] += J[0] * inv_m;
            pv[1] += J[1] * inv_m;
            pv[2] += J[2] * inv_m;
            real_t diff_c[3] = {px[0] - closest[0], px[1] - closest[1], px[2] - closest[2]};
            real_t dnc = norm3(diff_c);
            if (dnc > EPS_SAFE) {
                real_t arm_g[3] = {-ri * diff_c[0] / dnc, -ri * diff_c[1] / dnc, -ri * diff_c[2] / dnc};
                real_t dL[3];
                cross3(arm_g, J, dL);
                pw[0] += dL[0] * inv_I;
                pw[1] += dL[1] * inv_I;
                pw[2] += dL[2] * inv_I;
            }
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

    for (int k = 0; k < N_box; ++k) {
        int owner = box_owner[k];
        if (owner < 0 || owner >= N_b) continue;
        int k_idx = e * N_box + k;
        int b_idx = e * N_b + owner;
        const real_t* bx = body_x + b_idx * 3;
        const real_t* bv = body_v + b_idx * 6;
        real_t mb = body_m[b_idx];
        real_t J[3], r_lev[3], push[3];
        const real_t* aniso_ptr = has_box_aniso ? (box_aniso_mu + k_idx * 3) : nullptr;
        if (eval_rigid_obb_aniso_contact_impulse(
                px, pv, mi, ri,
                bx, bv, bv + 3,
                box_p + k_idx * 3, box_q + k_idx * 4, box_h + k * 3, mb,
                dt_imp, mu, has_box_aniso, aniso_ptr,
                restitution, k_user, c_user, J, r_lev, push)) {
            hit = true;
            pv[0] += J[0] * inv_m;
            pv[1] += J[1] * inv_m;
            pv[2] += J[2] * inv_m;
            real_t pn = norm3(push);
            if (pn > EPS_SAFE) {
                real_t arm_g[3] = {-ri * push[0] / pn, -ri * push[1] / pn, -ri * push[2] / pn};
                real_t dL[3];
                cross3(arm_g, J, dL);
                pw[0] += dL[0] * inv_I;
                pw[1] += dL[1] * inv_I;
                pw[2] += dL[2] * inv_I;
            }
            if (has_box_aniso && pn > EPS_SAFE) {
                real_t jn_mag = r_max((J[0] * push[0] + J[1] * push[1] + J[2] * push[2]) / pn, R(0.0));
                real_t w_rel[3] = {pw[0] - bv[3], pw[1] - bv[4], pw[2] - bv[5]};
                real_t wr_mag = norm3(w_rel);
                if (wr_mag > EPS_SAFE && jn_mag > R(0.0)) {
                    real_t I_stone = R(0.4) * mi * ri * ri;
                    real_t dL_r_mag = r_min(R(0.65) * ri * jn_mag, R(0.55) * I_stone * wr_mag);
                    real_t sr = -dL_r_mag / wr_mag;
                    real_t dL_r[3] = {sr * w_rel[0], sr * w_rel[1], sr * w_rel[2]};
                    pw[0] += dL_r[0] * inv_I;
                    pw[1] += dL_r[1] * inv_I;
                    pw[2] += dL_r[2] * inv_I;
                    real_t* wdst_r = body_wrench + b_idx * 6;
                    atomic_add_real(wdst_r + 3, -dL_r[0] * inv_dt_w);
                    atomic_add_real(wdst_r + 4, -dL_r[1] * inv_dt_w);
                    atomic_add_real(wdst_r + 5, -dL_r[2] * inv_dt_w);
                }
            }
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

    if (hit) {
        v[off + 0] = pv[0]; v[off + 1] = pv[1]; v[off + 2] = pv[2];
        omega[off + 0] = pw[0]; omega[off + 1] = pw[1]; omega[off + 2] = pw[2];
        if (awake != nullptr) awake[idx] = 1;
    }
}

extern "C" __global__ void dem_strip_capsule_contact_kernel(
    int B, int N,
    real_t dt_imp, real_t dt_wrench,
    int N_b, int N_sc, real_t strip_mu,
    const real_t* __restrict__ radii,
    const real_t* __restrict__ mass,
    const real_t* __restrict__ body_x,
    const real_t* __restrict__ body_v,
    const real_t* __restrict__ body_m,
    const real_t* __restrict__ sc_a,
    const real_t* __restrict__ sc_b,
    const real_t* __restrict__ sc_r,
    const int* __restrict__ sc_oa,
    const int* __restrict__ sc_ob,
    const real_t* __restrict__ sc_u0,
    const real_t* __restrict__ sc_u1,
    const real_t* __restrict__ strip_aabb,
    const real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ omega,
    real_t* __restrict__ body_wrench,
    unsigned char* __restrict__ awake
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int i = idx - e * N;
    int off = idx * 3;

    real_t px = x[off + 0], py = x[off + 1], pz = x[off + 2];
    if (strip_aabb != nullptr) {
        const real_t* ab = strip_aabb + e * 6;
        if (px < ab[0] || px > ab[3] ||
            py < ab[1] || py > ab[4] ||
            pz < ab[2] || pz > ab[5]) {
            return;
        }
    }

    real_t ri = radii[i];
    real_t mi = r_max(mass[i], EPS_SAFE);
    real_t inv_m = R(1.0) / mi;
    real_t inv_I = R(1.0) / r_max(R(0.4) * mi * ri * ri, EPS_SAFE);
    real_t inv_dt_w = R(1.0) / r_max(dt_wrench, R(1e-12));

    real_t pv[3] = {v[off + 0], v[off + 1], v[off + 2]};
    real_t pw[3] = {omega[off + 0], omega[off + 1], omega[off + 2]};
    bool touched = false;

    for (int c = 0; c < N_sc; ++c) {
        int oa = sc_oa[c];
        int ob = sc_ob[c];
        if (oa < 0 || oa >= N_b || ob < 0 || ob >= N_b) continue;
        real_t rc = sc_r[c];
        if (rc <= R(0.0)) continue;
        int c_idx = e * N_sc + c;
        const real_t* ca = sc_a + c_idx * 3;
        const real_t* cb = sc_b + c_idx * 3;
        real_t r_sum = rc + ri;
        if (px < r_min(ca[0], cb[0]) - r_sum || px > r_max(ca[0], cb[0]) + r_sum ||
            py < r_min(ca[1], cb[1]) - r_sum || py > r_max(ca[1], cb[1]) + r_sum ||
            pz < r_min(ca[2], cb[2]) - r_sum || pz > r_max(ca[2], cb[2]) + r_sum) {
            continue;
        }
        real_t ab_v[3] = {cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]};
        real_t ap_v[3] = {px - ca[0], py - ca[1], pz - ca[2]};
        real_t ab2 = dot3(ab_v, ab_v);
        real_t u_seg = (ab2 > EPS_SAFE) ? r_clamp(dot3(ap_v, ab_v) / ab2, R(0.0), R(1.0)) : R(0.0);
        real_t closest[3] = {
            ca[0] + u_seg * ab_v[0],
            ca[1] + u_seg * ab_v[1],
            ca[2] + u_seg * ab_v[2]
        };
        real_t d_v[3] = {px - closest[0], py - closest[1], pz - closest[2]};
        real_t d2 = dot3(d_v, d_v);
        if (d2 >= r_sum * r_sum) continue;

        real_t dist = r_sqrt(d2);
        real_t n[3];
        if (dist > EPS_PIVOT) {
            real_t inv_d = R(1.0) / dist;
            n[0] = d_v[0] * inv_d; n[1] = d_v[1] * inv_d; n[2] = d_v[2] * inv_d;
        } else {
            n[0] = R(0.0); n[1] = R(0.0); n[2] = R(-1.0);
        }
        real_t pen = r_sum - dist;
        real_t u = sc_u0[c] + u_seg * (sc_u1[c] - sc_u0[c]);
        real_t wa = R(1.0) - u;
        real_t wb = u;

        int ba_idx = e * N_b + oa;
        int bb_idx = e * N_b + ob;
        const real_t* bxa = body_x + ba_idx * 3;
        const real_t* bva = body_v + ba_idx * 6;
        const real_t* bxb = body_x + bb_idx * 3;
        const real_t* bvb = body_v + bb_idx * 6;
        real_t ma = body_m[ba_idx];
        real_t mb = body_m[bb_idx];

        real_t p_cp[3] = {px - ri * n[0], py - ri * n[1], pz - ri * n[2]};
        real_t ra_c[3] = {p_cp[0] - bxa[0], p_cp[1] - bxa[1], p_cp[2] - bxa[2]};
        real_t rb_c[3] = {p_cp[0] - bxb[0], p_cp[1] - bxb[1], p_cp[2] - bxb[2]};
        real_t wra[3], wrb[3];
        cross3(bva + 3, ra_c, wra);
        cross3(bvb + 3, rb_c, wrb);
        real_t v_cp[3] = {
            wa * (bva[0] + wra[0]) + wb * (bvb[0] + wrb[0]),
            wa * (bva[1] + wra[1]) + wb * (bvb[1] + wrb[1]),
            wa * (bva[2] + wra[2]) + wb * (bvb[2] + wrb[2])
        };
        real_t v_rel[3] = {pv[0] - v_cp[0], pv[1] - v_cp[1], pv[2] - v_cp[2]};
        real_t vn = dot3(v_rel, n);

        real_t inv_ma = (ma > EPS_SAFE && ma < R(1e12)) ? (R(1.0) / ma) : R(0.0);
        real_t inv_mb = (mb > EPS_SAFE && mb < R(1e12)) ? (R(1.0) / mb) : R(0.0);
        real_t m_eff = R(1.0) / (inv_m + wa * wa * inv_ma + wb * wb * inv_mb);
        real_t v_bias = r_min(R(0.30) * pen / r_max(dt_imp, R(1e-9)), R(1.5));
        real_t dv_n = v_bias - vn;
        if (dv_n > R(0.0)) {
            real_t Jn = m_eff * dv_n;
            real_t vt[3] = {v_rel[0] - vn * n[0], v_rel[1] - vn * n[1], v_rel[2] - vn * n[2]};
            real_t vt_mag = norm3(vt);
            real_t J[3] = {Jn * n[0], Jn * n[1], Jn * n[2]};
            if (vt_mag > EPS_PIVOT && strip_mu > R(0.0)) {
                real_t Jt_mag = r_min(m_eff * vt_mag, strip_mu * Jn);
                real_t sc_t = Jt_mag / vt_mag;
                J[0] -= sc_t * vt[0];
                J[1] -= sc_t * vt[1];
                J[2] -= sc_t * vt[2];
            }
            pv[0] += J[0] * inv_m;
            pv[1] += J[1] * inv_m;
            pv[2] += J[2] * inv_m;
            real_t arm_g[3] = {-ri * n[0], -ri * n[1], -ri * n[2]};
            real_t dL[3];
            cross3(arm_g, J, dL);
            pw[0] += dL[0] * inv_I;
            pw[1] += dL[1] * inv_I;
            pw[2] += dL[2] * inv_I;
            touched = true;
            if (body_wrench != nullptr) {
                real_t F_neg[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                real_t Fa[3] = {wa * F_neg[0], wa * F_neg[1], wa * F_neg[2]};
                real_t Fb[3] = {wb * F_neg[0], wb * F_neg[1], wb * F_neg[2]};
                real_t ta[3], tb[3];
                cross3(ra_c, Fa, ta);
                cross3(rb_c, Fb, tb);
                real_t* wda = body_wrench + ba_idx * 6;
                real_t* wdb = body_wrench + bb_idx * 6;
                atomic_add_real(wda + 0, Fa[0]); atomic_add_real(wda + 1, Fa[1]); atomic_add_real(wda + 2, Fa[2]);
                atomic_add_real(wda + 3, ta[0]); atomic_add_real(wda + 4, ta[1]); atomic_add_real(wda + 5, ta[2]);
                atomic_add_real(wdb + 0, Fb[0]); atomic_add_real(wdb + 1, Fb[1]); atomic_add_real(wdb + 2, Fb[2]);
                atomic_add_real(wdb + 3, tb[0]); atomic_add_real(wdb + 4, tb[1]); atomic_add_real(wdb + 5, tb[2]);
            }
        }
    }

    if (touched) {
        v[off + 0] = pv[0]; v[off + 1] = pv[1]; v[off + 2] = pv[2];
        omega[off + 0] = pw[0]; omega[off + 1] = pw[1]; omega[off + 2] = pw[2];
        if (awake != nullptr) awake[idx] = 1;
    }
}

// Persistent single-block shared-memory DEM kernel (1 block = 1 env, up to 512 FP32 / 256 FP64 stones).
// Keeps positions, velocities, angular velocities, radii, mass, and spatial hash fully inside SMEM
// across n_sub_inner substeps, eliminating global memory round-trips and per-substep kernel launches.
#if FG_USE_FP64
#define DEM_SMEM_MAX_N 256
#define DEM_SMEM_BUCKETS 512
#else
#define DEM_SMEM_MAX_N 512
#define DEM_SMEM_BUCKETS 1024
#endif

extern "C" __global__ void dem_smem_fused_kernel(
    int B, int N, int n_sub_inner,
    real_t dt_sub, real_t dt_wrench,
    real_t inv_cell_size,
    real_t gx, real_t gy, real_t gz,
    real_t E_star, real_t G_star, real_t beta_e,
    real_t mu_pp, real_t mu_roll,
    real_t E_star_wall, real_t mu_wall,
    real_t linear_damp, real_t angular_damp, real_t max_speed,
    real_t sleep_v, real_t sleep_w, real_t sleep_a,
    int N_b, int N_c, int N_box, int has_box_aniso, int N_sc,
    real_t body_mu, real_t body_rest, real_t body_k, real_t body_c, real_t strip_mu,
    const real_t* __restrict__ radii,
    const real_t* __restrict__ mass,
    const real_t* __restrict__ sdf_buf,
    const real_t* __restrict__ body_x,
    const real_t* __restrict__ body_v,
    const real_t* __restrict__ body_r,
    const real_t* __restrict__ body_m,
    const real_t* __restrict__ cap_a,
    const real_t* __restrict__ cap_b,
    const real_t* __restrict__ cap_r,
    const int* __restrict__ cap_owner,
    const real_t* __restrict__ box_p,
    const real_t* __restrict__ box_q,
    const real_t* __restrict__ box_h,
    const int* __restrict__ box_owner,
    const real_t* __restrict__ box_aniso_mu,
    const real_t* __restrict__ sc_a,
    const real_t* __restrict__ sc_b,
    const real_t* __restrict__ sc_r,
    const int* __restrict__ sc_oa,
    const int* __restrict__ sc_ob,
    const real_t* __restrict__ sc_u0,
    const real_t* __restrict__ sc_u1,
    const real_t* __restrict__ strip_aabb,
    real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ omega,
    real_t* __restrict__ q,
    real_t* __restrict__ body_wrench
) {
    int e = blockIdx.x;
    if (e >= B || N <= 0 || N > DEM_SMEM_MAX_N) return;
    int i = threadIdx.x;
    int pbase = e * N;
    int idx = pbase + i;
    int off = idx * 3;
    int off4 = idx * 4;
    bool valid = (i < N);

    __shared__ real_t s_x[DEM_SMEM_MAX_N * 3];
    __shared__ real_t s_v[DEM_SMEM_MAX_N * 3];
    __shared__ real_t s_w[DEM_SMEM_MAX_N * 3];
    __shared__ real_t s_r[DEM_SMEM_MAX_N];
    __shared__ real_t s_m[DEM_SMEM_MAX_N];
    __shared__ int s_head[DEM_SMEM_BUCKETS];
    __shared__ int s_next[DEM_SMEM_MAX_N];
    __shared__ int s_coord[DEM_SMEM_MAX_N * 3];

    real_t ri = R(0.0), mi = R(1.0), Ii = R(1.0), inv_m = R(0.0), inv_I = R(0.0);
    real_t qx = R(0.0), qy = R(0.0), qz = R(0.0), qw = R(1.0);
    real_t xi[3] = {R(0.0), R(0.0), R(0.0)};
    real_t vi[3] = {R(0.0), R(0.0), R(0.0)};
    real_t wi[3] = {R(0.0), R(0.0), R(0.0)};

    if (valid) {
        ri = radii[i];
        mi = r_max(mass[i], EPS_SAFE);
        Ii = r_max(R(0.4) * mi * ri * ri, EPS_SAFE);
        inv_m = R(1.0) / mi;
        inv_I = R(1.0) / Ii;
        s_r[i] = ri;
        s_m[i] = mass[i];
        xi[0] = x[off + 0]; xi[1] = x[off + 1]; xi[2] = x[off + 2];
        vi[0] = v[off + 0]; vi[1] = v[off + 1]; vi[2] = v[off + 2];
        wi[0] = omega[off + 0]; wi[1] = omega[off + 1]; wi[2] = omega[off + 2];
        s_x[i * 3 + 0] = xi[0]; s_x[i * 3 + 1] = xi[1]; s_x[i * 3 + 2] = xi[2];
        s_v[i * 3 + 0] = vi[0]; s_v[i * 3 + 1] = vi[1]; s_v[i * 3 + 2] = vi[2];
        s_w[i * 3 + 0] = wi[0]; s_w[i * 3 + 1] = wi[1]; s_w[i * 3 + 2] = wi[2];
        if (q != nullptr) {
            qx = q[off4 + 0]; qy = q[off4 + 1]; qz = q[off4 + 2]; qw = q[off4 + 3];
        }
    }
    __syncthreads();

    const uint32_t mask = (uint32_t)(DEM_SMEM_BUCKETS - 1);
    const real_t k_damp_fac = R(-2.0) * r_sqrt(R(5.0) / R(6.0)) * beta_e;
    const real_t inv_dt = R(1.0) / r_max(dt_sub, R(1e-9));
    const real_t inv_dt_w = R(1.0) / r_max(dt_wrench, R(1e-12));
    const real_t ld = R(1.0) / (R(1.0) + linear_damp * dt_sub);
    const real_t ad = R(1.0) / (R(1.0) + angular_damp * dt_sub);
    const bool has_couple = (body_wrench != nullptr) && (N_b > 0 || N_c > 0 || N_box > 0);
    const bool has_strip = (body_wrench != nullptr) && (N_sc > 0 && sc_a != nullptr && sc_b != nullptr);

    for (int sub = 0; sub < n_sub_inner; ++sub) {
        // 1. Clear spatial hash heads in SMEM
        for (int b = i; b < DEM_SMEM_BUCKETS; b += blockDim.x) {
            s_head[b] = -1;
        }
        __syncthreads();

        // 2. Insert particles into SMEM spatial hash
        int ix = 0, iy = 0, iz = 0;
        if (valid) {
            ix = (int)r_floor(xi[0] * inv_cell_size);
            iy = (int)r_floor(xi[1] * inv_cell_size);
            iz = (int)r_floor(xi[2] * inv_cell_size);
            s_coord[i * 3 + 0] = ix;
            s_coord[i * 3 + 1] = iy;
            s_coord[i * 3 + 2] = iz;
            uint32_t b = dem_hash(ix, iy, iz, mask);
            s_next[i] = atomicExch(s_head + (int)b, i);
        }
        __syncthreads();

        // 3. Evaluate 27-cell Hertz-Mindlin + SDF wall forces from SMEM
        real_t fi[3] = {R(0.0), R(0.0), R(0.0)};
        real_t ti[3] = {R(0.0), R(0.0), R(0.0)};
        if (valid) {
            real_t m_raw = s_m[i];
            fi[0] = m_raw * gx; fi[1] = m_raw * gy; fi[2] = m_raw * gz;

            for (int dx = -1; dx <= 1; ++dx) {
                int cx = ix + dx;
                for (int dy = -1; dy <= 1; ++dy) {
                    int cy = iy + dy;
                    for (int dz = -1; dz <= 1; ++dz) {
                        int cz = iz + dz;
                        uint32_t b = dem_hash(cx, cy, cz, mask);
                        for (int j = s_head[(int)b]; j != -1; j = s_next[j]) {
                            if (j == i) continue;
                            int joff = j * 3;
                            if (s_coord[joff + 0] != cx || s_coord[joff + 1] != cy || s_coord[joff + 2] != cz) {
                                continue;
                            }
                            real_t d[3] = {xi[0] - s_x[joff + 0], xi[1] - s_x[joff + 1], xi[2] - s_x[joff + 2]};
                            real_t rj = s_r[j];
                            real_t r_sum = ri + rj;
                            real_t d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                            if (d2 >= r_sum * r_sum || d2 <= EPS_PIVOT) continue;

                            real_t dist = r_sqrt(d2);
                            real_t pen = r_sum - dist;
                            real_t inv_d = R(1.0) / dist;
                            real_t n[3] = {d[0] * inv_d, d[1] * inv_d, d[2] * inv_d};

                            real_t mj = s_m[j];
                            real_t Ij = R(0.4) * mj * rj * rj;
                            real_t R_eff = (ri * rj) / r_sum;
                            real_t m_eff = (m_raw * mj) / (m_raw + mj);
                            real_t I_eff = (Ii * Ij) / (Ii + Ij);

                            real_t ri_eff = r_max(ri - R(0.5) * pen, R(0.25) * ri);
                            real_t rj_eff = r_max(rj - R(0.5) * pen, R(0.25) * rj);

                            real_t arm_i[3] = {-ri_eff * n[0], -ri_eff * n[1], -ri_eff * n[2]};
                            real_t arm_j[3] = { rj_eff * n[0],  rj_eff * n[1],  rj_eff * n[2]};
                            real_t wxi[3], wxj[3];
                            cross3(wi, arm_i, wxi);
                            real_t wj[3] = {s_w[joff + 0], s_w[joff + 1], s_w[joff + 2]};
                            cross3(wj, arm_j, wxj);

                            real_t vrel[3] = {
                                (vi[0] + wxi[0]) - (s_v[joff + 0] + wxj[0]),
                                (vi[1] + wxi[1]) - (s_v[joff + 1] + wxj[1]),
                                (vi[2] + wxi[2]) - (s_v[joff + 2] + wxj[2]),
                            };
                            real_t vn = dot3(vrel, n);

                            real_t sqrt_R_pen = r_sqrt(R_eff * pen);
                            real_t fn_el = (R(4.0) / R(3.0)) * E_star * sqrt_R_pen * pen;
                            real_t Sn = R(2.0) * E_star * sqrt_R_pen;
                            real_t cn = k_damp_fac * r_sqrt(Sn * m_eff);
                            real_t fn = r_max(R(0.0), fn_el - cn * vn);
                            real_t fn_cap = R(0.35) * m_eff * (pen * inv_dt * inv_dt + r_max(-vn, R(0.0)) * inv_dt);
                            fn = r_min(fn, fn_cap);
                            if (fn <= R(0.0)) continue;

                            real_t vt[3] = {vrel[0] - vn * n[0], vrel[1] - vn * n[1], vrel[2] - vn * n[2]};
                            real_t vt_mag = norm3(vt);
                            real_t ft[3] = {R(0.0), R(0.0), R(0.0)};
                            if (mu_pp > R(0.0) && vt_mag > EPS_SAFE) {
                                real_t St = R(8.0) * G_star * sqrt_R_pen;
                                real_t ct = k_damp_fac * r_sqrt(St * m_eff);
                                real_t gt = r_min(R(0.20) * m_eff * inv_dt, r_max(ct + St * dt_sub, R(0.16) * m_eff * inv_dt));
                                real_t ft_mag = r_min(mu_pp * fn, gt * vt_mag);
                                real_t sc = -ft_mag / vt_mag;
                                ft[0] = sc * vt[0]; ft[1] = sc * vt[1]; ft[2] = sc * vt[2];
                            }

                            real_t tau_t[3];
                            cross3(arm_i, ft, tau_t);

                            real_t tau_r[3] = {R(0.0), R(0.0), R(0.0)};
                            if (mu_roll > R(0.0)) {
                                real_t w_rel[3] = {wi[0] - wj[0], wi[1] - wj[1], wi[2] - wj[2]};
                                real_t wr_mag = norm3(w_rel);
                                if (wr_mag > EPS_SAFE) {
                                    real_t gr = R(0.16) * I_eff * inv_dt;
                                    real_t tr_mag = r_min(mu_roll * R_eff * fn, gr * wr_mag);
                                    real_t sr = -tr_mag / wr_mag;
                                    tau_r[0] = sr * w_rel[0];
                                    tau_r[1] = sr * w_rel[1];
                                    tau_r[2] = sr * w_rel[2];
                                }
                            }

                            fi[0] += fn * n[0] + ft[0];
                            fi[1] += fn * n[1] + ft[1];
                            fi[2] += fn * n[2] + ft[2];
                            ti[0] += tau_t[0] + tau_r[0];
                            ti[1] += tau_t[1] + tau_r[1];
                            ti[2] += tau_t[2] + tau_r[2];
                        }
                    }
                }
            }

            SdfHit hit = sdf_world_query(xi[0], xi[1], xi[2], sdf_buf);
            real_t pen_w = ri - hit.phi;
            if (pen_w > R(0.0)) {
                real_t n[3] = {hit.normal[0], hit.normal[1], hit.normal[2]};
                real_t ri_eff = r_max(ri - R(0.5) * pen_w, R(0.25) * ri);
                real_t arm_w[3] = {-ri_eff * n[0], -ri_eff * n[1], -ri_eff * n[2]};
                real_t wxr[3];
                cross3(wi, arm_w, wxr);
                real_t vc[3] = {vi[0] + wxr[0], vi[1] + wxr[1], vi[2] + wxr[2]};
                real_t vn = dot3(vc, n);

                real_t sqrt_R_pen = r_sqrt(ri * pen_w);
                real_t fn_el = (R(4.0) / R(3.0)) * E_star_wall * sqrt_R_pen * pen_w;
                real_t Sn = R(2.0) * E_star_wall * sqrt_R_pen;
                real_t cn = k_damp_fac * r_sqrt(Sn * m_raw);
                real_t fn = r_max(R(0.0), fn_el - cn * vn);
                real_t fn_cap = R(0.35) * m_raw * (pen_w * inv_dt * inv_dt + r_max(-vn, R(0.0)) * inv_dt);
                fn = r_min(fn, fn_cap);

                if (fn > R(0.0)) {
                    real_t vt[3] = {vc[0] - vn * n[0], vc[1] - vn * n[1], vc[2] - vn * n[2]};
                    real_t vt_mag = norm3(vt);
                    real_t ft[3] = {R(0.0), R(0.0), R(0.0)};
                    if (mu_wall > R(0.0) && vt_mag > EPS_SAFE) {
                        real_t gt = R(0.20) * m_raw * inv_dt;
                        real_t ft_mag = r_min(mu_wall * fn, gt * vt_mag);
                        real_t sc = -ft_mag / vt_mag;
                        ft[0] = sc * vt[0]; ft[1] = sc * vt[1]; ft[2] = sc * vt[2];
                    }
                    real_t tau_t[3];
                    cross3(arm_w, ft, tau_t);

                    real_t tau_r[3] = {R(0.0), R(0.0), R(0.0)};
                    if (mu_roll > R(0.0)) {
                        real_t w_mag = norm3(wi);
                        if (w_mag > EPS_SAFE) {
                            real_t gr = R(0.45) * Ii * inv_dt;
                            real_t tr_mag = r_min(mu_roll * ri * fn, gr * w_mag);
                            real_t sr = -tr_mag / w_mag;
                            tau_r[0] = sr * wi[0]; tau_r[1] = sr * wi[1]; tau_r[2] = sr * wi[2];
                        }
                    }

                    fi[0] += fn * n[0] + ft[0];
                    fi[1] += fn * n[1] + ft[1];
                    fi[2] += fn * n[2] + ft[2];
                    ti[0] += tau_t[0] + tau_r[0];
                    ti[1] += tau_t[1] + tau_r[1];
                    ti[2] += tau_t[2] + tau_r[2];
                }
            }
        }
        // Critical: wait for all neighbor SMEM reads before any thread updates s_x/s_v/s_w
        __syncthreads();

        // 4. Integrate + optional two-way rigid-body & strip-capsule coupling
        if (valid) {
            bool frozen = false;
            if (sleep_v > R(0.0)) {
                real_t v0_sq = vi[0] * vi[0] + vi[1] * vi[1] + vi[2] * vi[2];
                real_t w0_sq = wi[0] * wi[0] + wi[1] * wi[1] + wi[2] * wi[2];
                real_t a_sq = (fi[0] * fi[0] + fi[1] * fi[1] + fi[2] * fi[2]) * inv_m * inv_m;
                bool w_ok = (sleep_w <= R(0.0)) || (w0_sq < sleep_w * sleep_w);
                bool a_ok = (sleep_a <= R(0.0)) || (a_sq < sleep_a * sleep_a);
                if (v0_sq < sleep_v * sleep_v && w_ok && a_ok) {
                    vi[0] = R(0.0); vi[1] = R(0.0); vi[2] = R(0.0);
                    wi[0] = R(0.0); wi[1] = R(0.0); wi[2] = R(0.0);
                    frozen = true;
                }
            }

            if (!frozen) {
                vi[0] = (vi[0] + dt_sub * fi[0] * inv_m) * ld;
                vi[1] = (vi[1] + dt_sub * fi[1] * inv_m) * ld;
                vi[2] = (vi[2] + dt_sub * fi[2] * inv_m) * ld;
                if (max_speed > R(0.0)) {
                    real_t sp2 = vi[0] * vi[0] + vi[1] * vi[1] + vi[2] * vi[2];
                    if (sp2 > max_speed * max_speed) {
                        real_t sc = max_speed / r_sqrt(sp2);
                        vi[0] *= sc; vi[1] *= sc; vi[2] *= sc;
                    }
                }
                wi[0] = (wi[0] + dt_sub * ti[0] * inv_I) * ad;
                wi[1] = (wi[1] + dt_sub * ti[1] * inv_I) * ad;
                wi[2] = (wi[2] + dt_sub * ti[2] * inv_I) * ad;
                xi[0] += dt_sub * vi[0];
                xi[1] += dt_sub * vi[1];
                xi[2] += dt_sub * vi[2];

                if (q != nullptr) {
                    real_t hdt = R(0.5) * dt_sub;
                    real_t nqx = qx + hdt * ( wi[0] * qw + wi[1] * qz - wi[2] * qy);
                    real_t nqy = qy + hdt * (-wi[0] * qz + wi[1] * qw + wi[2] * qx);
                    real_t nqz = qz + hdt * ( wi[0] * qy - wi[1] * qx + wi[2] * qw);
                    real_t nqw = qw - hdt * ( wi[0] * qx + wi[1] * qy + wi[2] * qz);
                    real_t inv_qn = R(1.0) / r_max(r_sqrt(nqx * nqx + nqy * nqy + nqz * nqz + nqw * nqw), EPS_SAFE);
                    qx = nqx * inv_qn; qy = nqy * inv_qn; qz = nqz * inv_qn; qw = nqw * inv_qn;
                }
            }

            if (has_couple) {
                for (int b = 0; b < N_b; ++b) {
                    int b_idx = e * N_b + b;
                    real_t rb = body_r[b_idx];
                    if (rb <= R(0.0)) continue;
                    const real_t* bx = body_x + b_idx * 3;
                    const real_t* bv = body_v + b_idx * 6;
                    real_t mb = body_m[b_idx];
                    real_t J[3], r_lev[3];
                    if (eval_rigid_contact_impulse(
                            xi, vi, mi, ri, bx, bv, bv + 3, bx, rb, mb,
                            dt_sub, body_mu, body_rest, body_k, body_c, J, r_lev)) {
                        vi[0] += J[0] * inv_m; vi[1] += J[1] * inv_m; vi[2] += J[2] * inv_m;
                        real_t diff[3] = {xi[0] - bx[0], xi[1] - bx[1], xi[2] - bx[2]};
                        real_t dn = norm3(diff);
                        if (dn > EPS_SAFE) {
                            real_t arm_g[3] = {-ri * diff[0] / dn, -ri * diff[1] / dn, -ri * diff[2] / dn};
                            real_t dL[3]; cross3(arm_g, J, dL);
                            wi[0] += dL[0] * inv_I; wi[1] += dL[1] * inv_I; wi[2] += dL[2] * inv_I;
                        }
                        real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                        real_t tau[3]; cross3(r_lev, neg_F, tau);
                        real_t* wdst = body_wrench + b_idx * 6;
                        atomic_add_real(wdst + 0, neg_F[0]); atomic_add_real(wdst + 1, neg_F[1]); atomic_add_real(wdst + 2, neg_F[2]);
                        atomic_add_real(wdst + 3, tau[0]); atomic_add_real(wdst + 4, tau[1]); atomic_add_real(wdst + 5, tau[2]);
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
                    real_t ap[3] = {xi[0] - ca[0], xi[1] - ca[1], xi[2] - ca[2]};
                    real_t ab2 = dot3(ab, ab);
                    real_t u = (ab2 > EPS_SAFE) ? r_clamp(dot3(ap, ab) / ab2, R(0.0), R(1.0)) : R(0.0);
                    real_t closest[3] = {ca[0] + u * ab[0], ca[1] + u * ab[1], ca[2] + u * ab[2]};
                    int b_idx = e * N_b + owner;
                    const real_t* bx = body_x + b_idx * 3;
                    const real_t* bv = body_v + b_idx * 6;
                    real_t mb = body_m[b_idx];
                    real_t J[3], r_lev[3];
                    if (eval_rigid_contact_impulse(
                            xi, vi, mi, ri, bx, bv, bv + 3, closest, rc, mb,
                            dt_sub, body_mu, body_rest, body_k, body_c, J, r_lev)) {
                        vi[0] += J[0] * inv_m; vi[1] += J[1] * inv_m; vi[2] += J[2] * inv_m;
                        real_t diff_c[3] = {xi[0] - closest[0], xi[1] - closest[1], xi[2] - closest[2]};
                        real_t dnc = norm3(diff_c);
                        if (dnc > EPS_SAFE) {
                            real_t arm_g[3] = {-ri * diff_c[0] / dnc, -ri * diff_c[1] / dnc, -ri * diff_c[2] / dnc};
                            real_t dL[3]; cross3(arm_g, J, dL);
                            wi[0] += dL[0] * inv_I; wi[1] += dL[1] * inv_I; wi[2] += dL[2] * inv_I;
                        }
                        real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                        real_t tau[3]; cross3(r_lev, neg_F, tau);
                        real_t* wdst = body_wrench + b_idx * 6;
                        atomic_add_real(wdst + 0, neg_F[0]); atomic_add_real(wdst + 1, neg_F[1]); atomic_add_real(wdst + 2, neg_F[2]);
                        atomic_add_real(wdst + 3, tau[0]); atomic_add_real(wdst + 4, tau[1]); atomic_add_real(wdst + 5, tau[2]);
                    }
                }
                for (int k = 0; k < N_box; ++k) {
                    int owner = box_owner[k];
                    if (owner < 0 || owner >= N_b) continue;
                    int k_idx = e * N_box + k;
                    int b_idx = e * N_b + owner;
                    const real_t* bx = body_x + b_idx * 3;
                    const real_t* bv = body_v + b_idx * 6;
                    real_t mb = body_m[b_idx];
                    real_t J[3], r_lev[3], push[3];
                    const real_t* aniso_ptr = has_box_aniso ? (box_aniso_mu + k_idx * 3) : nullptr;
                    if (eval_rigid_obb_aniso_contact_impulse(
                            xi, vi, mi, ri, bx, bv, bv + 3,
                            box_p + k_idx * 3, box_q + k_idx * 4, box_h + k * 3, mb,
                            dt_sub, body_mu, has_box_aniso, aniso_ptr,
                            body_rest, body_k, body_c, J, r_lev, push)) {
                        vi[0] += J[0] * inv_m; vi[1] += J[1] * inv_m; vi[2] += J[2] * inv_m;
                        real_t pn = norm3(push);
                        if (pn > EPS_SAFE) {
                            real_t arm_g[3] = {-ri * push[0] / pn, -ri * push[1] / pn, -ri * push[2] / pn};
                            real_t dL[3]; cross3(arm_g, J, dL);
                            wi[0] += dL[0] * inv_I; wi[1] += dL[1] * inv_I; wi[2] += dL[2] * inv_I;
                        }
                        real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                        real_t tau[3]; cross3(r_lev, neg_F, tau);
                        real_t* wdst = body_wrench + b_idx * 6;
                        atomic_add_real(wdst + 0, neg_F[0]); atomic_add_real(wdst + 1, neg_F[1]); atomic_add_real(wdst + 2, neg_F[2]);
                        atomic_add_real(wdst + 3, tau[0]); atomic_add_real(wdst + 4, tau[1]); atomic_add_real(wdst + 5, tau[2]);
                    }
                }
            }

            if (has_strip) {
                bool in_ab = true;
                if (strip_aabb != nullptr) {
                    const real_t* ab = strip_aabb + e * 6;
                    if (xi[0] < ab[0] || xi[0] > ab[3] || xi[1] < ab[1] || xi[1] > ab[4] || xi[2] < ab[2] || xi[2] > ab[5]) {
                        in_ab = false;
                    }
                }
                if (in_ab) {
                    for (int c = 0; c < N_sc; ++c) {
                        int oa = sc_oa[c], ob = sc_ob[c];
                        if (oa < 0 || oa >= N_b || ob < 0 || ob >= N_b) continue;
                        real_t rc = sc_r[c];
                        if (rc <= R(0.0)) continue;
                        int c_idx = e * N_sc + c;
                        const real_t* ca = sc_a + c_idx * 3;
                        const real_t* cb = sc_b + c_idx * 3;
                        real_t r_sum = rc + ri;
                        if (xi[0] < r_min(ca[0], cb[0]) - r_sum || xi[0] > r_max(ca[0], cb[0]) + r_sum ||
                            xi[1] < r_min(ca[1], cb[1]) - r_sum || xi[1] > r_max(ca[1], cb[1]) + r_sum ||
                            xi[2] < r_min(ca[2], cb[2]) - r_sum || xi[2] > r_max(ca[2], cb[2]) + r_sum) {
                            continue;
                        }
                        real_t ab_v[3] = {cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]};
                        real_t ap_v[3] = {xi[0] - ca[0], xi[1] - ca[1], xi[2] - ca[2]};
                        real_t ab2 = dot3(ab_v, ab_v);
                        real_t u_seg = (ab2 > EPS_SAFE) ? r_clamp(dot3(ap_v, ab_v) / ab2, R(0.0), R(1.0)) : R(0.0);
                        real_t closest[3] = {ca[0] + u_seg * ab_v[0], ca[1] + u_seg * ab_v[1], ca[2] + u_seg * ab_v[2]};
                        real_t d_v[3] = {xi[0] - closest[0], xi[1] - closest[1], xi[2] - closest[2]};
                        real_t d2 = dot3(d_v, d_v);
                        if (d2 >= r_sum * r_sum) continue;
                        real_t dist = r_sqrt(d2);
                        real_t n[3] = {
                            (dist > EPS_PIVOT) ? (d_v[0] / dist) : R(0.0),
                            (dist > EPS_PIVOT) ? (d_v[1] / dist) : R(0.0),
                            (dist > EPS_PIVOT) ? (d_v[2] / dist) : R(-1.0)
                        };
                        real_t pen = r_sum - dist;
                        real_t u = sc_u0[c] + u_seg * (sc_u1[c] - sc_u0[c]);
                        real_t wa = R(1.0) - u, wb = u;
                        int ba_idx = e * N_b + oa, bb_idx = e * N_b + ob;
                        const real_t* bxa = body_x + ba_idx * 3; const real_t* bva = body_v + ba_idx * 6;
                        const real_t* bxb = body_x + bb_idx * 3; const real_t* bvb = body_v + bb_idx * 6;
                        real_t ma = body_m[ba_idx], mb = body_m[bb_idx];
                        real_t p_cp[3] = {xi[0] - ri * n[0], xi[1] - ri * n[1], xi[2] - ri * n[2]};
                        real_t ra_c[3] = {p_cp[0] - bxa[0], p_cp[1] - bxa[1], p_cp[2] - bxa[2]};
                        real_t rb_c[3] = {p_cp[0] - bxb[0], p_cp[1] - bxb[1], p_cp[2] - bxb[2]};
                        real_t wra[3], wrb[3]; cross3(bva + 3, ra_c, wra); cross3(bvb + 3, rb_c, wrb);
                        real_t v_cp[3] = {
                            wa * (bva[0] + wra[0]) + wb * (bvb[0] + wrb[0]),
                            wa * (bva[1] + wra[1]) + wb * (bvb[1] + wrb[1]),
                            wa * (bva[2] + wra[2]) + wb * (bvb[2] + wrb[2])
                        };
                        real_t v_rel[3] = {vi[0] - v_cp[0], vi[1] - v_cp[1], vi[2] - v_cp[2]};
                        real_t vn = dot3(v_rel, n);
                        real_t inv_ma = (ma > EPS_SAFE && ma < R(1e12)) ? (R(1.0) / ma) : R(0.0);
                        real_t inv_mb = (mb > EPS_SAFE && mb < R(1e12)) ? (R(1.0) / mb) : R(0.0);
                        real_t m_eff = R(1.0) / (inv_m + wa * wa * inv_ma + wb * wb * inv_mb);
                        real_t v_bias = r_min(R(0.30) * pen / r_max(dt_sub, R(1e-9)), R(1.5));
                        real_t dv_n = v_bias - vn;
                        if (dv_n > R(0.0)) {
                            real_t Jn = m_eff * dv_n;
                            real_t vt[3] = {v_rel[0] - vn * n[0], v_rel[1] - vn * n[1], v_rel[2] - vn * n[2]};
                            real_t vt_mag = norm3(vt);
                            real_t J[3] = {Jn * n[0], Jn * n[1], Jn * n[2]};
                            if (vt_mag > EPS_PIVOT && strip_mu > R(0.0)) {
                                real_t sc_t = r_min(m_eff * vt_mag, strip_mu * Jn) / vt_mag;
                                J[0] -= sc_t * vt[0]; J[1] -= sc_t * vt[1]; J[2] -= sc_t * vt[2];
                            }
                            vi[0] += J[0] * inv_m; vi[1] += J[1] * inv_m; vi[2] += J[2] * inv_m;
                            real_t arm_g[3] = {-ri * n[0], -ri * n[1], -ri * n[2]};
                            real_t dL[3]; cross3(arm_g, J, dL);
                            wi[0] += dL[0] * inv_I; wi[1] += dL[1] * inv_I; wi[2] += dL[2] * inv_I;
                            real_t F_neg[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                            real_t Fa[3] = {wa * F_neg[0], wa * F_neg[1], wa * F_neg[2]};
                            real_t Fb[3] = {wb * F_neg[0], wb * F_neg[1], wb * F_neg[2]};
                            real_t ta[3], tb[3]; cross3(ra_c, Fa, ta); cross3(rb_c, Fb, tb);
                            real_t* wda = body_wrench + ba_idx * 6; real_t* wdb = body_wrench + bb_idx * 6;
                            atomic_add_real(wda + 0, Fa[0]); atomic_add_real(wda + 1, Fa[1]); atomic_add_real(wda + 2, Fa[2]);
                            atomic_add_real(wda + 3, ta[0]); atomic_add_real(wda + 4, ta[1]); atomic_add_real(wda + 5, ta[2]);
                            atomic_add_real(wdb + 0, Fb[0]); atomic_add_real(wdb + 1, Fb[1]); atomic_add_real(wdb + 2, Fb[2]);
                            atomic_add_real(wdb + 3, tb[0]); atomic_add_real(wdb + 4, tb[1]); atomic_add_real(wdb + 5, tb[2]);
                        }
                    }
                }
            }

            s_x[i * 3 + 0] = xi[0]; s_x[i * 3 + 1] = xi[1]; s_x[i * 3 + 2] = xi[2];
            s_v[i * 3 + 0] = vi[0]; s_v[i * 3 + 1] = vi[1]; s_v[i * 3 + 2] = vi[2];
            s_w[i * 3 + 0] = wi[0]; s_w[i * 3 + 1] = wi[1]; s_w[i * 3 + 2] = wi[2];
        }
        __syncthreads();
    }

    if (valid) {
        x[off + 0] = xi[0]; x[off + 1] = xi[1]; x[off + 2] = xi[2];
        v[off + 0] = vi[0]; v[off + 1] = vi[1]; v[off + 2] = vi[2];
        omega[off + 0] = wi[0]; omega[off + 1] = wi[1]; omega[off + 2] = wi[2];
        if (q != nullptr) {
            q[off4 + 0] = qx; q[off4 + 1] = qy; q[off4 + 2] = qz; q[off4 + 3] = qw;
        }
    }
}
"""
    return preamble + body, sdf_vals


# ---------------------------------------------------------------------------
# CUDA Kernels: 3D MLS-MPM with Drucker-Prager Sand/Soil Plasticity (GPU SVD)
# ---------------------------------------------------------------------------
def _prepare_box_aniso_inputs(
    batch: int,
    device: torch.device,
    dtype: torch.dtype,
    n_box: int,
    box_aniso_mu: torch.Tensor | None,
) -> tuple[int, torch.Tensor | None]:
    """Validate and expand optional per-OBB directional friction ``(mu_fwd_x, mu_rev_x, mu_lat_y)``."""
    if box_aniso_mu is None or n_box <= 0:
        return 0, None
    t = torch.as_tensor(box_aniso_mu, device=device, dtype=dtype)
    if t.ndim == 2:
        if t.shape != (n_box, 3):
            raise ValueError(f'box_aniso_mu 2D shape must be ({n_box}, 3), got {tuple(t.shape)}')
        t = t[None].expand(batch, n_box, 3).contiguous()
    elif t.ndim == 3:
        if t.shape != (batch, n_box, 3):
            raise ValueError(f'box_aniso_mu 3D shape must be ({batch}, {n_box}, 3), got {tuple(t.shape)}')
        t = t.contiguous()
    else:
        raise ValueError(f'box_aniso_mu must be 2D or 3D, got ndim={t.ndim}')
    return 1, t


_MPM_MATERIAL_MODES: dict[str, int] = {
    'drucker_prager': 0,
    'snow': 1,
    'von_mises': 2,
    'fluid': 3,
    'corotated': 4,
}


def _generate_mpm_cuda_source(
    world: ComposableSDFWorld,
    use_fp64: bool,
    *,
    mat_mode: int = 0,
    snow_theta_c: float = 2.5e-2,
    snow_theta_s: float = 7.5e-3,
    snow_hardening: float = 10.0,
    yield_stress_pa: float = 2500.0,
    fluid_bulk: float = 20000.0,
    fluid_gamma: float = 7.0,
    fluid_visc: float = 0.05,
) -> tuple[str, list[float]]:
    preamble, sdf_vals = _build_continuum_preamble(world, use_fp64)
    mat_defs = (
        f"\n#define MPM_MAT_MODE {int(mat_mode)}\n"
        f"#define MPM_SNOW_THETA_C R({repr(float(snow_theta_c))})\n"
        f"#define MPM_SNOW_THETA_S R({repr(float(snow_theta_s))})\n"
        f"#define MPM_SNOW_HARDENING R({repr(float(snow_hardening))})\n"
        f"#define MPM_YIELD_STRESS_PA R({repr(float(yield_stress_pa))})\n"
        f"#define MPM_FLUID_BULK R({repr(float(fluid_bulk))})\n"
        f"#define MPM_FLUID_GAMMA R({repr(float(fluid_gamma))})\n"
        f"#define MPM_FLUID_VISC R({repr(float(fluid_visc))})\n"
    )
    body = _ANISO_OBB_CUDA_HELPER + mat_defs + r"""
#if FG_USE_FP64
#define r_log(x) log(x)
#define r_floor_mpm(x) floor(x)
#define r_rsqrt(x) rsqrt(x)
#else
#define r_log(x) logf(x)
#define r_floor_mpm(x) floorf(x)
#define r_rsqrt(x) rsqrtf(x)
#endif

__device__ __forceinline__ real_t atomic_add_real_ret(real_t* addr, real_t val) {
#if FG_USE_FP64
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
    return atomicAdd(addr, val);
#else
    unsigned long long* addr_ull = (unsigned long long*)addr;
    unsigned long long old = *addr_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(addr_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
    return __longlong_as_double(old);
#endif
#else
    return atomicAdd(addr, val);
#endif
}

// Warp-aggregated branch counter increment (zero overhead on fast path, zero sync per substep).
// Slots: [0] n_svd_clamped, [1] n_vc_clamped, [2] n_apex_return, [3] n_shear_return,
//        [4] n_g2p_repelled, [5] n_g2p_impulse_applied, [6] n_strip_contacts.
__device__ __forceinline__ void atomic_inc_counter(int* counters, int slot) {
    if (counters == nullptr) return;
    unsigned int mask = __activemask();
    int lane = threadIdx.x & 31;
    int leader = __ffs((int)mask) - 1;
    if (lane == leader) {
        atomicAdd((unsigned int*)(counters + slot), (unsigned int)__popc(mask));
    }
}

__device__ __forceinline__ void mpm_swap_cols(real_t n2[3], real_t B[9], real_t V[9], int a, int b) {
    real_t tmp_n = n2[a]; n2[a] = n2[b]; n2[b] = tmp_n;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        real_t tb = B[r * 3 + a]; B[r * 3 + a] = B[r * 3 + b]; B[r * 3 + b] = -tb;
        real_t tv = V[r * 3 + a]; V[r * 3 + a] = V[r * 3 + b]; V[r * 3 + b] = -tv;
    }
}

// Exact 3x3 Signed SVD via Jacobi eigendecomposition of S = F^T F + orthonormal Gram-Schmidt
// Guarantees U^T U = I, V^T V = I, det(U) = det(V) = +1, and F = U diag(sig) V^T.
__device__ __noinline__ void svd3x3(
    const real_t F[9],
    real_t U[9],
    real_t sig[3],
    real_t V[9]
) {
    // S = F^T F (symmetric 3x3)
    real_t S[9];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            S[i * 3 + j] = F[0 * 3 + i] * F[0 * 3 + j]
                         + F[1 * 3 + i] * F[1 * 3 + j]
                         + F[2 * 3 + i] * F[2 * 3 + j];
        }
    }

    #pragma unroll
    for (int k = 0; k < 9; ++k) V[k] = R(0.0);
    V[0] = R(1.0); V[4] = R(1.0); V[8] = R(1.0);

    const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
#if FG_USE_FP64
    const int max_sweeps = 10;
    const real_t j_tol = R(1e-12);
    const real_t j_eps = R(1e-20);
#else
    const int max_sweeps = 5;
    const real_t j_tol = R(1e-6);
    const real_t j_eps = R(1e-12);
#endif
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        bool changed = false;
        for (int m = 0; m < 3; ++m) {
            int p = pairs[m][0];
            int q = pairs[m][1];
            int k = 3 - p - q;
            real_t spq = S[p * 3 + q];
            real_t spp = S[p * 3 + p];
            real_t sqq = S[q * 3 + q];
            if (r_abs(spq) <= j_tol * (r_abs(spp) + r_abs(sqq) + j_eps)) continue;
            changed = true;

            real_t tau = (sqq - spp) / (R(2.0) * spq);
            real_t t = ((tau >= R(0.0)) ? R(1.0) : R(-1.0)) / (r_abs(tau) + r_sqrt(R(1.0) + tau * tau));
            real_t c = r_rsqrt(R(1.0) + t * t);
            real_t s = t * c;

            real_t spk = S[p * 3 + k];
            real_t sqk = S[q * 3 + k];
            S[p * 3 + p] = c * c * spp - R(2.0) * c * s * spq + s * s * sqq;
            S[q * 3 + q] = s * s * spp + R(2.0) * c * s * spq + c * c * sqq;
            S[p * 3 + q] = R(0.0);
            S[q * 3 + p] = R(0.0);
            S[p * 3 + k] = c * spk - s * sqk;
            S[k * 3 + p] = S[p * 3 + k];
            S[q * 3 + k] = s * spk + c * sqk;
            S[k * 3 + q] = S[q * 3 + k];

            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                real_t vp = V[r * 3 + p];
                real_t vq = V[r * 3 + q];
                V[r * 3 + p] = c * vp - s * vq;
                V[r * 3 + q] = s * vp + c * vq;
            }
        }
        if (!changed) break;
    }

    // B = F * V (columns of B are orthogonal with lengths sig_0, sig_1, sig_2)
    real_t B[9];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            B[r * 3 + c] = F[r * 3 + 0] * V[0 * 3 + c]
                         + F[r * 3 + 1] * V[1 * 3 + c]
                         + F[r * 3 + 2] * V[2 * 3 + c];
        }
    }

    real_t n2[3];
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        n2[c] = B[0 * 3 + c] * B[0 * 3 + c] + B[1 * 3 + c] * B[1 * 3 + c] + B[2 * 3 + c] * B[2 * 3 + c];
    }

    // Sort columns in descending order of singular value norm, preserving det(V) = +1 (zero lambdas!)
    if (n2[0] < n2[1]) mpm_swap_cols(n2, B, V, 0, 1);
    if (n2[1] < n2[2]) mpm_swap_cols(n2, B, V, 1, 2);
    if (n2[0] < n2[1]) mpm_swap_cols(n2, B, V, 0, 1);

    real_t b0[3] = {B[0], B[3], B[6]};
    real_t b1[3] = {B[1], B[4], B[7]};
    real_t b2[3] = {B[2], B[5], B[8]};

    real_t u0[3], u1[3], u2[3];
    real_t s0 = r_sqrt(r_max(n2[0], R(0.0)));
    if (s0 > R(1e-10)) {
        real_t inv0 = R(1.0) / s0;
        u0[0] = b0[0] * inv0; u0[1] = b0[1] * inv0; u0[2] = b0[2] * inv0;

        real_t d01 = dot3(u0, b1);
        real_t b1p[3] = {b1[0] - d01 * u0[0], b1[1] - d01 * u0[1], b1[2] - d01 * u0[2]};
        real_t s1p = norm3(b1p);
        if (s1p > R(1e-10)) {
            real_t inv1 = R(1.0) / s1p;
            u1[0] = b1p[0] * inv1; u1[1] = b1p[1] * inv1; u1[2] = b1p[2] * inv1;
        } else {
            // Pick coordinate axis least aligned with u0
            real_t ax[3] = {R(0.0), R(0.0), R(0.0)};
            real_t a0 = r_abs(u0[0]), a1 = r_abs(u0[1]), a2 = r_abs(u0[2]);
            if (a0 <= a1 && a0 <= a2) ax[0] = R(1.0);
            else if (a1 <= a2) ax[1] = R(1.0);
            else ax[2] = R(1.0);
            real_t proj = dot3(ax, u0);
            real_t raw[3] = {ax[0] - proj * u0[0], ax[1] - proj * u0[1], ax[2] - proj * u0[2]};
            unit3(raw, u1);
        }
        cross3(u0, u1, u2);
        sig[0] = dot3(u0, b0);
        sig[1] = dot3(u1, b1);
        sig[2] = dot3(u2, b2);
    } else {
        u0[0] = R(1.0); u0[1] = R(0.0); u0[2] = R(0.0);
        u1[0] = R(0.0); u1[1] = R(1.0); u1[2] = R(0.0);
        u2[0] = R(0.0); u2[1] = R(0.0); u2[2] = R(1.0);
        sig[0] = R(0.0); sig[1] = R(0.0); sig[2] = R(0.0);
    }

    U[0] = u0[0]; U[1] = u1[0]; U[2] = u2[0];
    U[3] = u0[1]; U[4] = u1[1]; U[5] = u2[1];
    U[6] = u0[2]; U[7] = u1[2]; U[8] = u2[2];
}

// Klár et al. (SIGGRAPH 2016, §4.3) Hencky-strain Drucker-Prager yield surface return mapping
// with exact per-particle volume correction (vc = log_Jp) preventing cyclic volume swelling.
__device__ __forceinline__ void drucker_prager_step(
    const real_t F_tr[9],
    real_t mu, real_t lam, real_t alpha_dp, real_t cohesion_c,
    real_t vc_in,
    real_t* vc_out,
    real_t F_out[9],
    real_t tau_out[9],
    int* diag_counters
) {
    real_t U[9], s[3], V[9];
    svd3x3(F_tr, U, s, V);

    // Clamp singular values strictly positive for safe Hencky log-strain (prevents extreme compaction blowup)
    bool svd_clamped = false;
    real_t e[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        if (s[k] < R(0.25) || s[k] > R(4.0)) svd_clamped = true;
        real_t sk = r_clamp(s[k], R(0.25), R(4.0));
        e[k] = r_log(sk);
    }
    if (svd_clamped) {
        atomic_inc_counter(diag_counters, 0);
    }
    real_t tr_e = e[0] + e[1] + e[2];
    // Klár (2016) §4.3 excess plastic log-volume shift: expanded loose grains (vc_in > 0)
    // must close their void before regaining elastic compressive resistance.
    real_t vc_shift = vc_in * (R(1.0) / R(3.0));
    real_t e_sh[3] = {e[0] + vc_shift, e[1] + vc_shift, e[2] + vc_shift};
    real_t tr_eff = tr_e + vc_in;
    real_t mean_e = tr_eff * (R(1.0) / R(3.0));
    real_t eh[3] = {e_sh[0] - mean_e, e_sh[1] - mean_e, e_sh[2] - mean_e};
    real_t norm_eh = r_sqrt(eh[0] * eh[0] + eh[1] * eh[1] + eh[2] * eh[2]);

    real_t ep[3];
    real_t vc_new = R(0.0);
    if (tr_eff > cohesion_c) {
        // Case I: Tension beyond cone apex -> sand grains separate (zero tensile stress),
        // track excess log-volume in vc_new so cyclic churning never inflates sand volume!
        real_t c3 = cohesion_c * (R(1.0) / R(3.0));
        ep[0] = c3; ep[1] = c3; ep[2] = c3;
        real_t vc_raw = tr_eff - cohesion_c;
        atomic_inc_counter(diag_counters, 2);
        if (vc_raw < R(0.0) || vc_raw > R(1.5)) {
            atomic_inc_counter(diag_counters, 1);
        }
        vc_new = r_clamp(vc_raw, R(0.0), R(1.5));
    } else {
        real_t k_vol = (R(3.0) * lam + R(2.0) * mu) / r_max(R(2.0) * mu, EPS_SAFE);
        real_t delta_gamma = norm_eh + k_vol * alpha_dp * (tr_eff - cohesion_c);
        if (delta_gamma <= R(0.0)) {
            // Case II: Inside elastic Drucker-Prager cone (void fully closed)
            ep[0] = e_sh[0]; ep[1] = e_sh[1]; ep[2] = e_sh[2];
            vc_new = R(0.0);
        } else if (norm_eh > R(1e-10)) {
            // Case III: Plastic shear return mapping onto cone surface (isochoric)
            real_t sc = delta_gamma / norm_eh;
            ep[0] = e_sh[0] - sc * eh[0];
            ep[1] = e_sh[1] - sc * eh[1];
            ep[2] = e_sh[2] - sc * eh[2];
            vc_new = R(0.0);
            atomic_inc_counter(diag_counters, 3);
        } else {
            real_t c3 = cohesion_c * (R(1.0) / R(3.0));
            ep[0] = c3; ep[1] = c3; ep[2] = c3;
            vc_new = R(0.0);
            atomic_inc_counter(diag_counters, 2);
        }
    }
    *vc_out = vc_new;

    real_t sp[3] = {r_exp(ep[0]), r_exp(ep[1]), r_exp(ep[2])};
    real_t tr_ep = ep[0] + ep[1] + ep[2];
    real_t tk[3] = {
        R(2.0) * mu * ep[0] + lam * tr_ep,
        R(2.0) * mu * ep[1] + lam * tr_ep,
        R(2.0) * mu * ep[2] + lam * tr_ep,
    };

    // Reconstruct F_out = U * diag(sp) * V^T and Kirchhoff stress tau_out = U * diag(tk) * U^T
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            F_out[r * 3 + c] = U[r * 3 + 0] * sp[0] * V[c * 3 + 0]
                             + U[r * 3 + 1] * sp[1] * V[c * 3 + 1]
                             + U[r * 3 + 2] * sp[2] * V[c * 3 + 2];
            tau_out[r * 3 + c] = U[r * 3 + 0] * tk[0] * U[c * 3 + 0]
                               + U[r * 3 + 1] * tk[1] * U[c * 3 + 1]
                               + U[r * 3 + 2] * tk[2] * U[c * 3 + 2];
        }
    }
}

// Shared multi-material constitutive stress & plastic return mapping helper for all dense/sparse MPM P2G kernels.
// mat_mode: 0=drucker_prager, 1=snow (Stomakhin 2013), 2=von_mises (J2 Hencky), 3=fluid (Tait EOS), 4=corotated.
__device__ __forceinline__ void mpm_eval_stress_return_device(
    int mat_mode,
    const real_t F_tr[9],
    const real_t C_grad[9],
    real_t mu, real_t lam,
    real_t alpha_dp, real_t cohesion_c,
    real_t snow_theta_c, real_t snow_theta_s, real_t snow_hardening,
    real_t yield_stress_pa,
    real_t fluid_bulk, real_t fluid_gamma, real_t fluid_visc,
    real_t vc_in,
    real_t* vc_out,
    real_t F_out[9],
    real_t tau_out[9],
    int* diag_counters
) {
    if (mat_mode == 0) {
        drucker_prager_step(F_tr, mu, lam, alpha_dp, cohesion_c, vc_in, vc_out, F_out, tau_out, diag_counters);
        return;
    }

    if (mat_mode == 3) {
        // Weakly-compressible MPM fluid: scalar J_f + Tait/EOS pressure + Newtonian shear viscosity
        real_t det_F = F_tr[0] * (F_tr[4] * F_tr[8] - F_tr[5] * F_tr[7])
                     - F_tr[1] * (F_tr[3] * F_tr[8] - F_tr[5] * F_tr[6])
                     + F_tr[2] * (F_tr[3] * F_tr[7] - F_tr[4] * F_tr[6]);
        if (!r_isfinite(det_F)) det_F = R(1.0);
        real_t J_f = r_clamp(det_F, R(0.2), R(5.0));
        real_t s_iso = r_pow(J_f, R(1.0) / R(3.0));
        #pragma unroll
        for (int k = 0; k < 9; ++k) F_out[k] = R(0.0);
        F_out[0] = s_iso; F_out[4] = s_iso; F_out[8] = s_iso;
        *vc_out = R(0.0);

        real_t p = r_max(fluid_bulk * (r_pow(J_f, -fluid_gamma) - R(1.0)), R(0.0));
        real_t visc_scale = J_f * fluid_visc;
        real_t p_vol = -J_f * p;
        tau_out[0] = p_vol + visc_scale * (C_grad[0] + C_grad[0]);
        tau_out[1] = visc_scale * (C_grad[1] + C_grad[3]);
        tau_out[2] = visc_scale * (C_grad[2] + C_grad[6]);
        tau_out[3] = tau_out[1];
        tau_out[4] = p_vol + visc_scale * (C_grad[4] + C_grad[4]);
        tau_out[5] = visc_scale * (C_grad[5] + C_grad[7]);
        tau_out[6] = tau_out[2];
        tau_out[7] = tau_out[5];
        tau_out[8] = p_vol + visc_scale * (C_grad[8] + C_grad[8]);
        return;
    }

    real_t U[9], s[3], V[9];
    svd3x3(F_tr, U, s, V);

    if (mat_mode == 1 || mat_mode == 4) {
        // Stomakhin et al. (2013) Snow MPM (mat_mode == 1) & Fixed-Corotated Hyperelastic (mat_mode == 4)
        real_t sp[3] = {s[0], s[1], s[2]};
        real_t mu_eff = mu;
        real_t lam_eff = lam;
        bool reconstruct_F = false;
        if (mat_mode == 1) {
            real_t s_min = r_max(R(1.0) - snow_theta_c, R(1e-4));
            real_t s_max = r_max(R(1.0) + snow_theta_s, s_min);
            bool clamped = false;
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                if (sp[k] < s_min || sp[k] > s_max) clamped = true;
                sp[k] = r_clamp(sp[k], s_min, s_max);
            }
            if (clamped) atomic_inc_counter(diag_counters, 3);
            real_t Jp_in = r_exp(r_clamp(vc_in, R(-2.3025850929940457), R(2.3025850929940457)));
            real_t ratio = (r_max(s[0], R(1e-4)) / sp[0])
                         * (r_max(s[1], R(1e-4)) / sp[1])
                         * (r_max(s[2], R(1e-4)) / sp[2]);
            real_t Jp_new = r_clamp(Jp_in * ratio, R(0.1), R(10.0));
            *vc_out = r_log(Jp_new);
            real_t hard = r_exp(r_clamp(snow_hardening * (R(1.0) - Jp_new), R(-5.0), R(5.0)));
            mu_eff = mu * hard;
            lam_eff = lam * hard;
            reconstruct_F = true;
        } else {
            *vc_out = vc_in;
        }

        real_t J = sp[0] * sp[1] * sp[2];
        real_t vol_term = lam_eff * (J - R(1.0)) * J;
        real_t tk[3] = {
            R(2.0) * mu_eff * (sp[0] - R(1.0)) * sp[0] + vol_term,
            R(2.0) * mu_eff * (sp[1] - R(1.0)) * sp[1] + vol_term,
            R(2.0) * mu_eff * (sp[2] - R(1.0)) * sp[2] + vol_term,
        };
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                F_out[r * 3 + c] = reconstruct_F
                    ? (U[r * 3 + 0] * sp[0] * V[c * 3 + 0]
                     + U[r * 3 + 1] * sp[1] * V[c * 3 + 1]
                     + U[r * 3 + 2] * sp[2] * V[c * 3 + 2])
                    : F_tr[r * 3 + c];
                tau_out[r * 3 + c] = U[r * 3 + 0] * tk[0] * U[c * 3 + 0]
                                   + U[r * 3 + 1] * tk[1] * U[c * 3 + 1]
                                   + U[r * 3 + 2] * tk[2] * U[c * 3 + 2];
            }
        }
        return;
    }

    // mat_mode == 2: J2 Von Mises Hencky elastoplasticity (||2*mu*eps_dev||_F <= sqrt(2/3) * yield_stress_pa)
    real_t e[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        e[k] = r_log(r_clamp(s[k], R(0.1), R(10.0)));
    }
    real_t tr_e = e[0] + e[1] + e[2];
    real_t mean_e = tr_e * (R(1.0) / R(3.0));
    real_t e_dev[3] = {e[0] - mean_e, e[1] - mean_e, e[2] - mean_e};
    real_t norm_dev = r_sqrt(e_dev[0] * e_dev[0] + e_dev[1] * e_dev[1] + e_dev[2] * e_dev[2]);
    const real_t sqrt_2_3 = R(0.81649658092772603273);
    real_t k_yield = sqrt_2_3 * yield_stress_pa / r_max(R(2.0) * mu, EPS_SAFE);
    real_t dg = norm_dev - k_yield;
    real_t ep[3] = {e[0], e[1], e[2]};
    if (dg > R(0.0) && norm_dev > EPS_SAFE) {
        real_t sc = dg / norm_dev;
        ep[0] -= sc * e_dev[0];
        ep[1] -= sc * e_dev[1];
        ep[2] -= sc * e_dev[2];
        atomic_inc_counter(diag_counters, 3);
    }
    *vc_out = R(0.0);

    real_t sp[3] = {r_exp(ep[0]), r_exp(ep[1]), r_exp(ep[2])};
    real_t tr_ep = ep[0] + ep[1] + ep[2];
    real_t tk[3] = {
        R(2.0) * mu * ep[0] + lam * tr_ep,
        R(2.0) * mu * ep[1] + lam * tr_ep,
        R(2.0) * mu * ep[2] + lam * tr_ep,
    };
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            F_out[r * 3 + c] = U[r * 3 + 0] * sp[0] * V[c * 3 + 0]
                             + U[r * 3 + 1] * sp[1] * V[c * 3 + 1]
                             + U[r * 3 + 2] * sp[2] * V[c * 3 + 2];
            tau_out[r * 3 + c] = U[r * 3 + 0] * tk[0] * U[c * 3 + 0]
                               + U[r * 3 + 1] * tk[1] * U[c * 3 + 1]
                               + U[r * 3 + 2] * tk[2] * U[c * 3 + 2];
        }
    }
}

extern "C" __global__ void mpm_clear_grid_kernel(
    int total_g,
    real_t* __restrict__ grid_m,
    real_t* __restrict__ grid_v
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_g) return;
    grid_m[idx] = R(0.0);
    int off = idx * 3;
    grid_v[off + 0] = R(0.0);
    grid_v[off + 1] = R(0.0);
    grid_v[off + 2] = R(0.0);
}

extern "C" __global__ void mpm_p2g_kernel(
    int B, int N,
    int nx, int ny, int nz,
    real_t ox, real_t oy, real_t oz,
    real_t dx, real_t inv_dx,
    real_t dt_sub, real_t p_mass, real_t p_vol0,
    real_t mu, real_t lam, real_t alpha_dp, real_t cohesion_c,
    const real_t* __restrict__ x,    // [B, N, 3]
    const real_t* __restrict__ v,    // [B, N, 3]
    const real_t* __restrict__ C,    // [B, N, 9]
    real_t* __restrict__ F,          // [B, N, 9] (updated in-place with DP projection)
    real_t* __restrict__ vc,         // [B, N] Klár (2016) §4.3 excess plastic log-volume
    real_t* __restrict__ grid_m,     // [B, G]
    real_t* __restrict__ grid_v,     // [B, G, 3]
    int* __restrict__ diag_counters  // [6] optional diagnostic counters
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int off3 = idx * 3;
    int off9 = idx * 9;

    real_t px = x[off3 + 0], py = x[off3 + 1], pz = x[off3 + 2];
    real_t vx = v[off3 + 0], vy = v[off3 + 1], vz = v[off3 + 2];

    const real_t* Cp = C + off9;
    real_t* Fp = F + off9;

    // Trial deformation gradient F_tr = (I + dt_sub * C_p) * F_p
    real_t F_tr[9];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            real_t a0 = ((r == 0) ? R(1.0) : R(0.0)) + dt_sub * Cp[r * 3 + 0];
            real_t a1 = ((r == 1) ? R(1.0) : R(0.0)) + dt_sub * Cp[r * 3 + 1];
            real_t a2 = ((r == 2) ? R(1.0) : R(0.0)) + dt_sub * Cp[r * 3 + 2];
            F_tr[r * 3 + c] = a0 * Fp[0 * 3 + c] + a1 * Fp[1 * 3 + c] + a2 * Fp[2 * 3 + c];
        }
    }

    real_t F_new[9], tau[9];
    real_t vc_new = R(0.0);
    mpm_eval_stress_return_device(
        MPM_MAT_MODE, F_tr, Cp, mu, lam, alpha_dp, cohesion_c,
        MPM_SNOW_THETA_C, MPM_SNOW_THETA_S, MPM_SNOW_HARDENING,
        MPM_YIELD_STRESS_PA, MPM_FLUID_BULK, MPM_FLUID_GAMMA, MPM_FLUID_VISC,
        vc[idx], &vc_new, F_new, tau, diag_counters
    );
    vc[idx] = vc_new;
    #pragma unroll
    for (int k = 0; k < 9; ++k) Fp[k] = F_new[k];

    // MLS-MPM affine momentum matrix: A = -dt * (4 / dx^2) * V0 * tau + m_p * C_p
    real_t stress_coeff = -dt_sub * R(4.0) * inv_dx * inv_dx * p_vol0;
    real_t A[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        A[k] = stress_coeff * tau[k] + p_mass * Cp[k];
    }

    // Quadratic B-spline stencil base & weights (clamped cleanly so fx,fy,fz in [0.5, 1.5] always!)
    real_t gx = r_clamp((px - ox) * inv_dx, R(1.5), (real_t)nx - R(2.5));
    real_t gy = r_clamp((py - oy) * inv_dx, R(1.5), (real_t)ny - R(2.5));
    real_t gz = r_clamp((pz - oz) * inv_dx, R(1.5), (real_t)nz - R(2.5));
    int bx = (int)r_floor_mpm(gx - R(0.5));
    int by = (int)r_floor_mpm(gy - R(0.5));
    int bz = (int)r_floor_mpm(gz - R(0.5));
    bx = (bx < 0) ? 0 : ((bx > nx - 3) ? (nx - 3) : bx);
    by = (by < 0) ? 0 : ((by > ny - 3) ? (ny - 3) : by);
    bz = (bz < 0) ? 0 : ((bz > nz - 3) ? (nz - 3) : bz);

    real_t fx = gx - (real_t)bx;
    real_t fy = gy - (real_t)by;
    real_t fz = gz - (real_t)bz;

    real_t wx[3] = {R(0.5) * (R(1.5) - fx) * (R(1.5) - fx), R(0.75) - (fx - R(1.0)) * (fx - R(1.0)), R(0.5) * (fx - R(0.5)) * (fx - R(0.5))};
    real_t wy[3] = {R(0.5) * (R(1.5) - fy) * (R(1.5) - fy), R(0.75) - (fy - R(1.0)) * (fy - R(1.0)), R(0.5) * (fy - R(0.5)) * (fy - R(0.5))};
    real_t wz[3] = {R(0.5) * (R(1.5) - fz) * (R(1.5) - fz), R(0.75) - (fz - R(1.0)) * (fz - R(1.0)), R(0.5) * (fz - R(0.5)) * (fz - R(0.5))};

    int G = nx * ny * nz;
    int gbase = e * G;
    real_t mvx = p_mass * vx, mvy = p_mass * vy, mvz = p_mass * vz;

    #pragma unroll
    for (int di = 0; di < 3; ++di) {
        real_t dpx = ((real_t)di - fx) * dx;
        int ix = bx + di;
        #pragma unroll
        for (int dj = 0; dj < 3; ++dj) {
            real_t dpy = ((real_t)dj - fy) * dx;
            int iy = by + dj;
            real_t wxy = wx[di] * wy[dj];
            #pragma unroll
            for (int dk = 0; dk < 3; ++dk) {
                real_t dpz = ((real_t)dk - fz) * dx;
                real_t w = wxy * wz[dk];
                int iz = bz + dk;
                int gidx = gbase + (ix * ny + iy) * nz + iz;

                real_t qx = mvx + A[0] * dpx + A[1] * dpy + A[2] * dpz;
                real_t qy = mvy + A[3] * dpx + A[4] * dpy + A[5] * dpz;
                real_t qz = mvz + A[6] * dpx + A[7] * dpy + A[8] * dpz;

                atomic_add_real(grid_m + gidx, w * p_mass);
                atomic_add_real(grid_v + gidx * 3 + 0, w * qx);
                atomic_add_real(grid_v + gidx * 3 + 1, w * qy);
                atomic_add_real(grid_v + gidx * 3 + 2, w * qz);
            }
        }
    }
}

extern "C" __global__ void mpm_grid_update_kernel(
    int B, int nx, int ny, int nz,
    real_t ox, real_t oy, real_t oz, real_t dx,
    real_t dt_sub, real_t dt_wrench, real_t p_mass,
    real_t gx, real_t gy, real_t gz,
    real_t grid_damp, real_t sdf_mu, real_t sdf_margin,
    int enable_domain_walls,
    int N_b, int N_c, int N_box,
    real_t body_mu, real_t body_rest, real_t body_k, real_t body_c,
    const real_t* __restrict__ sdf_buf,
    const real_t* __restrict__ body_x,
    const real_t* __restrict__ body_v,
    const real_t* __restrict__ body_r,
    const real_t* __restrict__ body_m,
    const real_t* __restrict__ cap_a,
    const real_t* __restrict__ cap_b,
    const real_t* __restrict__ cap_r,
    const int* __restrict__ cap_owner,
    const real_t* __restrict__ box_p,
    const real_t* __restrict__ box_q,
    const real_t* __restrict__ box_h,
    const int* __restrict__ box_owner,
    int has_box_aniso,
    const real_t* __restrict__ box_aniso_mu,
    const real_t* __restrict__ grid_m,
    real_t* __restrict__ grid_v,
    real_t* __restrict__ body_wrench
) {
    int G = nx * ny * nz;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * G) return;

    real_t m = grid_m[idx];
    int off = idx * 3;
    // Precision-aware tiny-mass guard avoids division amplification on fringe weights while preserving conservation
#if FG_USE_FP64
    real_t m_thresh = r_max(R(1e-24), R(1e-14) * p_mass);
#else
    real_t m_thresh = r_max(R(1e-10), R(1e-5) * p_mass);
#endif
    if (m <= m_thresh) {
        grid_v[off + 0] = R(0.0);
        grid_v[off + 1] = R(0.0);
        grid_v[off + 2] = R(0.0);
        return;
    }

    int e = idx / G;
    int g = idx - e * G;
    int iz = g % nz;
    int tmp = g / nz;
    int iy = tmp % ny;
    int ix = tmp / ny;

    real_t inv_m = R(1.0) / m;
    real_t damp = R(1.0) / (R(1.0) + grid_damp * dt_sub);
    real_t vg[3] = {
        (grid_v[off + 0] * inv_m + dt_sub * gx) * damp,
        (grid_v[off + 1] * inv_m + dt_sub * gy) * damp,
        (grid_v[off + 2] * inv_m + dt_sub * gz) * damp,
    };
    // CFL speed guard: particles must not traverse more than 0.45*dx in a single substep
    real_t v_cfl = R(0.45) * dx / r_max(dt_sub, R(1e-9));
    real_t v2 = vg[0] * vg[0] + vg[1] * vg[1] + vg[2] * vg[2];
    if (v2 > v_cfl * v_cfl) {
        real_t sc = v_cfl / r_sqrt(v2);
        vg[0] *= sc; vg[1] *= sc; vg[2] *= sc;
    }
    real_t xg[3] = {ox + (real_t)ix * dx, oy + (real_t)iy * dx, oz + (real_t)iz * dx};

    // 1. Two-way rigid-body sphere/capsule/OBB coupling on the Eulerian grid
    if (N_b > 0 || N_c > 0 || N_box > 0) {
        real_t inv_dt_w = R(1.0) / r_max(dt_wrench, R(1e-12));
        real_t r_node = R(0.5) * dx;
        for (int b = 0; b < N_b; ++b) {
            int b_idx = e * N_b + b;
            real_t rb = body_r[b_idx];
            if (rb <= R(0.0)) continue;
            const real_t* bx = body_x + b_idx * 3;
            const real_t* bv = body_v + b_idx * 6;
            real_t mb = body_m[b_idx];
            real_t J[3], r_lev[3];
            if (eval_rigid_contact_impulse(
                    xg, vg, m, r_node,
                    bx, bv, bv + 3, bx, rb, mb,
                    dt_sub, body_mu, body_rest, body_k, body_c, J, r_lev)) {
                // Keep post-impulse grid velocity within CFL while applying EXACT same clamped J to body & grid
                real_t vn0 = vg[0] + J[0] * inv_m;
                real_t vn1 = vg[1] + J[1] * inv_m;
                real_t vn2 = vg[2] + J[2] * inv_m;
                real_t vn2_mag = vn0 * vn0 + vn1 * vn1 + vn2 * vn2;
                if (vn2_mag > v_cfl * v_cfl) {
                    real_t sc = v_cfl / r_sqrt(vn2_mag);
                    vn0 *= sc; vn1 *= sc; vn2 *= sc;
                    J[0] = (vn0 - vg[0]) * m;
                    J[1] = (vn1 - vg[1]) * m;
                    J[2] = (vn2 - vg[2]) * m;
                }
                vg[0] = vn0; vg[1] = vn1; vg[2] = vn2;
                real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                real_t r_node_lev[3] = {xg[0] - bx[0], xg[1] - bx[1], xg[2] - bx[2]};
                real_t tau[3];
                cross3(r_node_lev, neg_F, tau);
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
            real_t ap[3] = {xg[0] - ca[0], xg[1] - ca[1], xg[2] - ca[2]};
            real_t ab2 = dot3(ab, ab);
            real_t u = (ab2 > EPS_SAFE) ? r_clamp(dot3(ap, ab) / ab2, R(0.0), R(1.0)) : R(0.0);
            real_t closest[3] = {ca[0] + u * ab[0], ca[1] + u * ab[1], ca[2] + u * ab[2]};

            int b_idx = e * N_b + owner;
            const real_t* bx = body_x + b_idx * 3;
            const real_t* bv = body_v + b_idx * 6;
            real_t mb = body_m[b_idx];
            real_t J[3], r_lev[3];
            if (eval_rigid_contact_impulse(
                    xg, vg, m, r_node,
                    bx, bv, bv + 3, closest, rc, mb,
                    dt_sub, body_mu, body_rest, body_k, body_c, J, r_lev)) {
                real_t vn0 = vg[0] + J[0] * inv_m;
                real_t vn1 = vg[1] + J[1] * inv_m;
                real_t vn2 = vg[2] + J[2] * inv_m;
                real_t vn2_mag = vn0 * vn0 + vn1 * vn1 + vn2 * vn2;
                if (vn2_mag > v_cfl * v_cfl) {
                    real_t sc = v_cfl / r_sqrt(vn2_mag);
                    vn0 *= sc; vn1 *= sc; vn2 *= sc;
                    J[0] = (vn0 - vg[0]) * m;
                    J[1] = (vn1 - vg[1]) * m;
                    J[2] = (vn2 - vg[2]) * m;
                }
                vg[0] = vn0; vg[1] = vn1; vg[2] = vn2;
                real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                real_t r_node_lev[3] = {xg[0] - bx[0], xg[1] - bx[1], xg[2] - bx[2]};
                real_t tau[3];
                cross3(r_node_lev, neg_F, tau);
                real_t* wdst = body_wrench + b_idx * 6;
                atomic_add_real(wdst + 0, neg_F[0]);
                atomic_add_real(wdst + 1, neg_F[1]);
                atomic_add_real(wdst + 2, neg_F[2]);
                atomic_add_real(wdst + 3, tau[0]);
                atomic_add_real(wdst + 4, tau[1]);
                atomic_add_real(wdst + 5, tau[2]);
            }
        }
        for (int k = 0; k < N_box; ++k) {
            int owner = box_owner[k];
            if (owner < 0 || owner >= N_b) continue;
            // For directional anisotropic wheel/skid OBBs on continuum sand:
            // - Tall round-tread CAD wheels (hz >= hx) are coupled continuously at Lagrangian
            //   particle resolution inside mpm_g2p_kernel (eliminating dx=11.5 mm discrete
            //   vertical grid-layer cliffs and Y-phase lattice alignment artifacts while
            //   preserving machine-precision Newton's 3rd-law momentum conservation).
            // - Flat tread skids (hz < hx): exact OBB surface (r = 0, m >= 1.5*p_mass) for clean
            //   pure-tangential Coulomb drawbar shear without front-edge normal bias.
            bool is_tall_wheel = (box_h[k * 3 + 2] >= box_h[k * 3 + 0]);
            if (has_box_aniso && is_tall_wheel) continue;
            if (has_box_aniso && m < R(1.5) * p_mass) continue;
            real_t r_box_eff = has_box_aniso ? R(0.0) : r_node;
            int k_idx = e * N_box + k;
            int b_idx = e * N_b + owner;
            const real_t* bx = body_x + b_idx * 3;
            const real_t* bv = body_v + b_idx * 6;
            real_t mb = body_m[b_idx];
            real_t J[3], r_lev[3], push[3];
            const real_t* aniso_ptr = has_box_aniso ? (box_aniso_mu + k_idx * 3) : nullptr;
            if (eval_rigid_obb_aniso_contact_impulse(
                    xg, vg, m, r_box_eff,
                    bx, bv, bv + 3,
                    box_p + k_idx * 3, box_q + k_idx * 4, box_h + k * 3, mb,
                    dt_sub, body_mu, has_box_aniso, aniso_ptr,
                    body_rest, body_k, body_c, J, r_lev, push)) {
                real_t vn0 = vg[0] + J[0] * inv_m;
                real_t vn1 = vg[1] + J[1] * inv_m;
                real_t vn2 = vg[2] + J[2] * inv_m;
                real_t vn2_mag = vn0 * vn0 + vn1 * vn1 + vn2 * vn2;
                if (vn2_mag > v_cfl * v_cfl) {
                    real_t sc = v_cfl / r_sqrt(vn2_mag);
                    vn0 *= sc; vn1 *= sc; vn2 *= sc;
                    J[0] = (vn0 - vg[0]) * m;
                    J[1] = (vn1 - vg[1]) * m;
                    J[2] = (vn2 - vg[2]) * m;
                }
                vg[0] = vn0; vg[1] = vn1; vg[2] = vn2;
                real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                real_t r_node_lev[3] = {xg[0] - bx[0], xg[1] - bx[1], xg[2] - bx[2]};
                real_t tau[3];
                cross3(r_node_lev, neg_F, tau);
                real_t* wdst = body_wrench + b_idx * 6;
                atomic_add_real(wdst + 0, neg_F[0]);
                atomic_add_real(wdst + 1, neg_F[1]);
                atomic_add_real(wdst + 2, neg_F[2]);
                atomic_add_real(wdst + 3, tau[0]);
                atomic_add_real(wdst + 4, tau[1]);
                atomic_add_real(wdst + 5, tau[2]);
            }
        }
    }

    // 2. ComposableSDFWorld Coulomb boundary condition (Klár et al. 2016)
    SdfHit hit = sdf_world_query(xg[0], xg[1], xg[2], sdf_buf);
    if (hit.phi <= sdf_margin) {
        real_t n[3] = {hit.normal[0], hit.normal[1], hit.normal[2]};
        real_t vn = dot3(vg, n);
        if (vn < R(0.0)) {
            real_t vt[3] = {vg[0] - vn * n[0], vg[1] - vn * n[1], vg[2] - vn * n[2]};
            real_t vt_mag = norm3(vt);
            if (vt_mag <= -sdf_mu * vn) {
                vg[0] = R(0.0); vg[1] = R(0.0); vg[2] = R(0.0);
            } else {
                real_t s = R(1.0) + sdf_mu * vn / r_max(vt_mag, EPS_SAFE);
                vg[0] = vt[0] * s;
                vg[1] = vt[1] * s;
                vg[2] = vt[2] * s;
            }
        }
    }

    // 3. Domain box safety walls (prevents particles leaving grid stencil bounds)
    if (enable_domain_walls) {
        const int pad = 2;
        if (ix < pad && vg[0] < R(0.0)) vg[0] = R(0.0);
        if (ix > nx - 1 - pad && vg[0] > R(0.0)) vg[0] = R(0.0);
        if (iy < pad && vg[1] < R(0.0)) vg[1] = R(0.0);
        if (iy > ny - 1 - pad && vg[1] > R(0.0)) vg[1] = R(0.0);
        if (iz < pad && vg[2] < R(0.0)) vg[2] = R(0.0);
        if (iz > nz - 1 - pad && vg[2] > R(0.0)) vg[2] = R(0.0);
    }

    grid_v[off + 0] = vg[0];
    grid_v[off + 1] = vg[1];
    grid_v[off + 2] = vg[2];
}

extern "C" __global__ void mpm_g2p_kernel(
    int B, int N,
    int nx, int ny, int nz,
    real_t ox, real_t oy, real_t oz,
    real_t dx, real_t inv_dx, real_t dt_sub,
    const real_t* __restrict__ grid_v,
    real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ C
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int off3 = idx * 3;
    int off9 = idx * 9;

    real_t px = x[off3 + 0], py = x[off3 + 1], pz = x[off3 + 2];
    real_t gx = r_clamp((px - ox) * inv_dx, R(1.5), (real_t)nx - R(2.5));
    real_t gy = r_clamp((py - oy) * inv_dx, R(1.5), (real_t)ny - R(2.5));
    real_t gz = r_clamp((pz - oz) * inv_dx, R(1.5), (real_t)nz - R(2.5));
    int bx = (int)r_floor_mpm(gx - R(0.5));
    int by = (int)r_floor_mpm(gy - R(0.5));
    int bz = (int)r_floor_mpm(gz - R(0.5));
    bx = (bx < 0) ? 0 : ((bx > nx - 3) ? (nx - 3) : bx);
    by = (by < 0) ? 0 : ((by > ny - 3) ? (ny - 3) : by);
    bz = (bz < 0) ? 0 : ((bz > nz - 3) ? (nz - 3) : bz);

    real_t fx = gx - (real_t)bx;
    real_t fy = gy - (real_t)by;
    real_t fz = gz - (real_t)bz;

    real_t wx[3] = {R(0.5) * (R(1.5) - fx) * (R(1.5) - fx), R(0.75) - (fx - R(1.0)) * (fx - R(1.0)), R(0.5) * (fx - R(0.5)) * (fx - R(0.5))};
    real_t wy[3] = {R(0.5) * (R(1.5) - fy) * (R(1.5) - fy), R(0.75) - (fy - R(1.0)) * (fy - R(1.0)), R(0.5) * (fy - R(0.5)) * (fy - R(0.5))};
    real_t wz[3] = {R(0.5) * (R(1.5) - fz) * (R(1.5) - fz), R(0.75) - (fz - R(1.0)) * (fz - R(1.0)), R(0.5) * (fz - R(0.5)) * (fz - R(0.5))};

    int G = nx * ny * nz;
    int gbase = e * G;
    real_t new_v[3] = {R(0.0), R(0.0), R(0.0)};
    real_t new_C[9] = {R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)};
    real_t inv_dp = R(4.0) * inv_dx * inv_dx;

    #pragma unroll
    for (int di = 0; di < 3; ++di) {
        real_t dpx = ((real_t)di - fx) * dx;
        int ix = bx + di;
        #pragma unroll
        for (int dj = 0; dj < 3; ++dj) {
            real_t dpy = ((real_t)dj - fy) * dx;
            int iy = by + dj;
            real_t wxy = wx[di] * wy[dj];
            #pragma unroll
            for (int dk = 0; dk < 3; ++dk) {
                real_t dpz = ((real_t)dk - fz) * dx;
                real_t w = wxy * wz[dk];
                int iz = bz + dk;
                int gidx = (gbase + (ix * ny + iy) * nz + iz) * 3;
                real_t gv0 = grid_v[gidx + 0];
                real_t gv1 = grid_v[gidx + 1];
                real_t gv2 = grid_v[gidx + 2];

                new_v[0] += w * gv0;
                new_v[1] += w * gv1;
                new_v[2] += w * gv2;

                real_t wc = w * inv_dp;
                new_C[0] += wc * gv0 * dpx; new_C[1] += wc * gv0 * dpy; new_C[2] += wc * gv0 * dpz;
                new_C[3] += wc * gv1 * dpx; new_C[4] += wc * gv1 * dpy; new_C[5] += wc * gv1 * dpz;
                new_C[6] += wc * gv2 * dpx; new_C[7] += wc * gv2 * dpy; new_C[8] += wc * gv2 * dpz;
            }
        }
    }

    real_t min_x = ox + R(1.55) * dx, max_x = ox + ((real_t)nx - R(2.55)) * dx;
    real_t min_y = oy + R(1.55) * dx, max_y = oy + ((real_t)ny - R(2.55)) * dx;
    real_t min_z = oz + R(1.55) * dx, max_z = oz + ((real_t)nz - R(2.55)) * dx;

    real_t nx_p = r_clamp(px + dt_sub * new_v[0], min_x, max_x);
    real_t ny_p = r_clamp(py + dt_sub * new_v[1], min_y, max_y);
    real_t nz_p = r_clamp(pz + dt_sub * new_v[2], min_z, max_z);

    x[off3 + 0] = nx_p;
    x[off3 + 1] = ny_p;
    x[off3 + 2] = nz_p;
    v[off3 + 0] = new_v[0];
    v[off3 + 1] = new_v[1];
    v[off3 + 2] = new_v[2];
    #pragma unroll
    for (int k = 0; k < 9; ++k) C[off9 + k] = new_C[k];
}

// Fused G2P + P2G ping-pong kernel: keeps new_v[3] and new_C[9] in registers across the
// G2P->P2G boundary, cutting DRAM traffic for v/C to zero on intermediate substeps.
extern "C" __global__ void mpm_g2p2g_kernel(
    int B, int N,
    int nx, int ny, int nz,
    real_t ox, real_t oy, real_t oz,
    real_t dx, real_t inv_dx,
    real_t dt_sub, real_t p_mass, real_t p_vol0,
    real_t mu, real_t lam, real_t alpha_dp, real_t cohesion_c,
    const real_t* __restrict__ grid_v_src,
    real_t* __restrict__ x,
    real_t* __restrict__ F,
    real_t* __restrict__ vc,
    real_t* __restrict__ grid_m_dst,
    real_t* __restrict__ grid_v_dst,
    int* __restrict__ diag_counters
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int off3 = idx * 3;
    int off9 = idx * 9;

    // 1. G2P gather from grid_v_src
    real_t px = x[off3 + 0], py = x[off3 + 1], pz = x[off3 + 2];
    real_t gx = r_clamp((px - ox) * inv_dx, R(1.5), (real_t)nx - R(2.5));
    real_t gy = r_clamp((py - oy) * inv_dx, R(1.5), (real_t)ny - R(2.5));
    real_t gz = r_clamp((pz - oz) * inv_dx, R(1.5), (real_t)nz - R(2.5));
    int bx = (int)r_floor_mpm(gx - R(0.5));
    int by = (int)r_floor_mpm(gy - R(0.5));
    int bz = (int)r_floor_mpm(gz - R(0.5));
    bx = (bx < 0) ? 0 : ((bx > nx - 3) ? (nx - 3) : bx);
    by = (by < 0) ? 0 : ((by > ny - 3) ? (ny - 3) : by);
    bz = (bz < 0) ? 0 : ((bz > nz - 3) ? (nz - 3) : bz);

    real_t fx = gx - (real_t)bx;
    real_t fy = gy - (real_t)by;
    real_t fz = gz - (real_t)bz;

    real_t wx[3] = {R(0.5) * (R(1.5) - fx) * (R(1.5) - fx), R(0.75) - (fx - R(1.0)) * (fx - R(1.0)), R(0.5) * (fx - R(0.5)) * (fx - R(0.5))};
    real_t wy[3] = {R(0.5) * (R(1.5) - fy) * (R(1.5) - fy), R(0.75) - (fy - R(1.0)) * (fy - R(1.0)), R(0.5) * (fy - R(0.5)) * (fy - R(0.5))};
    real_t wz[3] = {R(0.5) * (R(1.5) - fz) * (R(1.5) - fz), R(0.75) - (fz - R(1.0)) * (fz - R(1.0)), R(0.5) * (fz - R(0.5)) * (fz - R(0.5))};

    int G = nx * ny * nz;
    int gbase = e * G;
    real_t new_v[3] = {R(0.0), R(0.0), R(0.0)};
    real_t new_C[9] = {R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)};
    real_t inv_dp = R(4.0) * inv_dx * inv_dx;

    #pragma unroll
    for (int di = 0; di < 3; ++di) {
        real_t dpx = ((real_t)di - fx) * dx;
        int ix = bx + di;
        #pragma unroll
        for (int dj = 0; dj < 3; ++dj) {
            real_t dpy = ((real_t)dj - fy) * dx;
            int iy = by + dj;
            real_t wxy = wx[di] * wy[dj];
            #pragma unroll
            for (int dk = 0; dk < 3; ++dk) {
                real_t dpz = ((real_t)dk - fz) * dx;
                real_t w = wxy * wz[dk];
                int iz = bz + dk;
                int gidx = (gbase + (ix * ny + iy) * nz + iz) * 3;
                real_t gv0 = grid_v_src[gidx + 0];
                real_t gv1 = grid_v_src[gidx + 1];
                real_t gv2 = grid_v_src[gidx + 2];

                new_v[0] += w * gv0;
                new_v[1] += w * gv1;
                new_v[2] += w * gv2;

                real_t wc = w * inv_dp;
                new_C[0] += wc * gv0 * dpx; new_C[1] += wc * gv0 * dpy; new_C[2] += wc * gv0 * dpz;
                new_C[3] += wc * gv1 * dpx; new_C[4] += wc * gv1 * dpy; new_C[5] += wc * gv1 * dpz;
                new_C[6] += wc * gv2 * dpx; new_C[7] += wc * gv2 * dpy; new_C[8] += wc * gv2 * dpz;
            }
        }
    }

    real_t min_x = ox + R(1.55) * dx, max_x = ox + ((real_t)nx - R(2.55)) * dx;
    real_t min_y = oy + R(1.55) * dx, max_y = oy + ((real_t)ny - R(2.55)) * dx;
    real_t min_z = oz + R(1.55) * dx, max_z = oz + ((real_t)nz - R(2.55)) * dx;

    real_t nx_p = r_clamp(px + dt_sub * new_v[0], min_x, max_x);
    real_t ny_p = r_clamp(py + dt_sub * new_v[1], min_y, max_y);
    real_t nz_p = r_clamp(pz + dt_sub * new_v[2], min_z, max_z);
    x[off3 + 0] = nx_p;
    x[off3 + 1] = ny_p;
    x[off3 + 2] = nz_p;

    // 2. P2G constitutive update + scatter directly from registers to grid_m_dst/grid_v_dst
    real_t* Fp = F + off9;
    real_t F_tr[9];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            real_t a0 = ((r == 0) ? R(1.0) : R(0.0)) + dt_sub * new_C[r * 3 + 0];
            real_t a1 = ((r == 1) ? R(1.0) : R(0.0)) + dt_sub * new_C[r * 3 + 1];
            real_t a2 = ((r == 2) ? R(1.0) : R(0.0)) + dt_sub * new_C[r * 3 + 2];
            F_tr[r * 3 + c] = a0 * Fp[0 * 3 + c] + a1 * Fp[1 * 3 + c] + a2 * Fp[2 * 3 + c];
        }
    }

    real_t F_new[9], tau[9];
    real_t vc_new = R(0.0);
    mpm_eval_stress_return_device(
        MPM_MAT_MODE, F_tr, new_C, mu, lam, alpha_dp, cohesion_c,
        MPM_SNOW_THETA_C, MPM_SNOW_THETA_S, MPM_SNOW_HARDENING,
        MPM_YIELD_STRESS_PA, MPM_FLUID_BULK, MPM_FLUID_GAMMA, MPM_FLUID_VISC,
        vc[idx], &vc_new, F_new, tau, diag_counters
    );
    vc[idx] = vc_new;
    #pragma unroll
    for (int k = 0; k < 9; ++k) Fp[k] = F_new[k];

    real_t stress_coeff = -dt_sub * inv_dp * p_vol0;
    real_t A[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        A[k] = stress_coeff * tau[k] + p_mass * new_C[k];
    }

    gx = r_clamp((nx_p - ox) * inv_dx, R(1.5), (real_t)nx - R(2.5));
    gy = r_clamp((ny_p - oy) * inv_dx, R(1.5), (real_t)ny - R(2.5));
    gz = r_clamp((nz_p - oz) * inv_dx, R(1.5), (real_t)nz - R(2.5));
    bx = (int)r_floor_mpm(gx - R(0.5));
    by = (int)r_floor_mpm(gy - R(0.5));
    bz = (int)r_floor_mpm(gz - R(0.5));
    bx = (bx < 0) ? 0 : ((bx > nx - 3) ? (nx - 3) : bx);
    by = (by < 0) ? 0 : ((by > ny - 3) ? (ny - 3) : by);
    bz = (bz < 0) ? 0 : ((bz > nz - 3) ? (nz - 3) : bz);

    fx = gx - (real_t)bx;
    fy = gy - (real_t)by;
    fz = gz - (real_t)bz;

    wx[0] = R(0.5) * (R(1.5) - fx) * (R(1.5) - fx);
    wx[1] = R(0.75) - (fx - R(1.0)) * (fx - R(1.0));
    wx[2] = R(0.5) * (fx - R(0.5)) * (fx - R(0.5));
    wy[0] = R(0.5) * (R(1.5) - fy) * (R(1.5) - fy);
    wy[1] = R(0.75) - (fy - R(1.0)) * (fy - R(1.0));
    wy[2] = R(0.5) * (fy - R(0.5)) * (fy - R(0.5));
    wz[0] = R(0.5) * (R(1.5) - fz) * (R(1.5) - fz);
    wz[1] = R(0.75) - (fz - R(1.0)) * (fz - R(1.0));
    wz[2] = R(0.5) * (fz - R(0.5)) * (fz - R(0.5));

    real_t mvx = p_mass * new_v[0], mvy = p_mass * new_v[1], mvz = p_mass * new_v[2];

    #pragma unroll
    for (int di = 0; di < 3; ++di) {
        real_t dpx = ((real_t)di - fx) * dx;
        int ix = bx + di;
        #pragma unroll
        for (int dj = 0; dj < 3; ++dj) {
            real_t dpy = ((real_t)dj - fy) * dx;
            int iy = by + dj;
            real_t wxy = wx[di] * wy[dj];
            #pragma unroll
            for (int dk = 0; dk < 3; ++dk) {
                real_t dpz = ((real_t)dk - fz) * dx;
                real_t w = wxy * wz[dk];
                int iz = bz + dk;
                int gidx = gbase + (ix * ny + iy) * nz + iz;

                real_t qx = mvx + A[0] * dpx + A[1] * dpy + A[2] * dpz;
                real_t qy = mvy + A[3] * dpx + A[4] * dpy + A[5] * dpz;
                real_t qz = mvz + A[6] * dpx + A[7] * dpy + A[8] * dpz;

                atomic_add_real(grid_m_dst + gidx, w * p_mass);
                atomic_add_real(grid_v_dst + gidx * 3 + 0, w * qx);
                atomic_add_real(grid_v_dst + gidx * 3 + 1, w * qy);
                atomic_add_real(grid_v_dst + gidx * 3 + 2, w * qz);
            }
        }
    }
}

// ============================================================================
// Sparse Active-Cell real4 Grid + Adaptive SMEM Tile Scatter Kernels (v4)
// grid_mv layout: [B, G, 4] where (.x,.y,.z) = momentum/velocity and .w = mass.
// ============================================================================
#define MPM_SPARSE_BLOCK 128
#define MPM_TILE_MAX_CELLS 1024

__device__ __forceinline__ void mpm_scatter_sparse_block(
    bool active, int tid, int e, int G, int ny, int nz,
    int bx, int by, int bz,
    real_t fx, real_t fy, real_t fz, real_t dx,
    const real_t wx[3], const real_t wy[3], const real_t wz[3],
    real_t p_mass, real_t mvx, real_t mvy, real_t mvz,
    const real_t A[9],
    real_t* __restrict__ grid_mv_dst,
    int* __restrict__ active_cells_dst,
    int* __restrict__ active_count_dst
) {
#if !FG_USE_FP64
    __shared__ int s_red[8];
    __shared__ float s_tile[MPM_TILE_MAX_CELLS * 4];
    if (tid == 0) {
        s_red[0] = 0x7FFFFFFF; s_red[1] = -1;
        s_red[2] = 0x7FFFFFFF; s_red[3] = -1;
        s_red[4] = 0x7FFFFFFF; s_red[5] = -1;
        s_red[6] = 0x7FFFFFFF; s_red[7] = -1;
    }
    __syncthreads();
    if (active) {
        atomicMin(&s_red[0], e); atomicMax(&s_red[1], e);
        atomicMin(&s_red[2], bx); atomicMax(&s_red[3], bx);
        atomicMin(&s_red[4], by); atomicMax(&s_red[5], by);
        atomicMin(&s_red[6], bz); atomicMax(&s_red[7], bz);
    }
    __syncthreads();
    int min_e = s_red[0], max_e = s_red[1];
    int ox0 = s_red[2], oy0 = s_red[4], oz0 = s_red[6];
    int sx = (s_red[3] - ox0) + 3;
    int sy = (s_red[5] - oy0) + 3;
    int sz = (s_red[7] - oz0) + 3;
    bool use_smem = (min_e == max_e && min_e >= 0 && sx > 0 && sy > 0 && sz > 0 && (long long)sx * sy * sz <= MPM_TILE_MAX_CELLS);
    if (use_smem) {
        int tile_vol = sx * sy * sz;
        for (int t = tid; t < tile_vol; t += MPM_SPARSE_BLOCK) {
            reinterpret_cast<float4*>(s_tile)[t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        __syncthreads();
        if (active) {
            int lbx = bx - ox0, lby = by - oy0, lbz = bz - oz0;
            #pragma unroll
            for (int di = 0; di < 3; ++di) {
                float dpx = ((float)di - fx) * dx;
                int lx = lbx + di;
                #pragma unroll
                for (int dj = 0; dj < 3; ++dj) {
                    float dpy = ((float)dj - fy) * dx;
                    int ly = lby + dj;
                    float wxy = wx[di] * wy[dj];
                    #pragma unroll
                    for (int dk = 0; dk < 3; ++dk) {
                        float dpz = ((float)dk - fz) * dx;
                        float w = wxy * wz[dk];
                        int lz = lbz + dk;
                        int t4 = ((lx * sy + ly) * sz + lz) * 4;
                        float qx = mvx + A[0] * dpx + A[1] * dpy + A[2] * dpz;
                        float qy = mvy + A[3] * dpx + A[4] * dpy + A[5] * dpz;
                        float qz = mvz + A[6] * dpx + A[7] * dpy + A[8] * dpz;
                        atomicAdd(s_tile + t4 + 0, w * qx);
                        atomicAdd(s_tile + t4 + 1, w * qy);
                        atomicAdd(s_tile + t4 + 2, w * qz);
                        atomicAdd(s_tile + t4 + 3, w * p_mass);
                    }
                }
            }
        }
        __syncthreads();
        int gbase_tile = min_e * G;
        for (int t = tid; t < tile_vol; t += MPM_SPARSE_BLOCK) {
            float4 val = reinterpret_cast<float4*>(s_tile)[t];
            if (val.w > 0.0f) {
                int lz = t % sz;
                int tmp = t / sz;
                int ly = tmp % sy;
                int lx = tmp / sy;
                int g = ((ox0 + lx) * ny + (oy0 + ly)) * nz + (oz0 + lz);
                int off4 = (gbase_tile + g) * 4;
                float old_m = atomicAdd(grid_mv_dst + off4 + 3, val.w);
                atomicAdd(grid_mv_dst + off4 + 0, val.x);
                atomicAdd(grid_mv_dst + off4 + 1, val.y);
                atomicAdd(grid_mv_dst + off4 + 2, val.z);
                if (old_m == 0.0f) {
                    int slot = atomicAdd(active_count_dst + min_e, 1);
                    if (slot < G) active_cells_dst[gbase_tile + slot] = g;
                }
            }
        }
        return;
    }
#endif
    if (!active) return;
    int gbase = e * G;
    #pragma unroll
    for (int di = 0; di < 3; ++di) {
        real_t dpx = ((real_t)di - fx) * dx;
        int ix = bx + di;
        #pragma unroll
        for (int dj = 0; dj < 3; ++dj) {
            real_t dpy = ((real_t)dj - fy) * dx;
            int iy = by + dj;
            real_t wxy = wx[di] * wy[dj];
            #pragma unroll
            for (int dk = 0; dk < 3; ++dk) {
                real_t dpz = ((real_t)dk - fz) * dx;
                real_t w = wxy * wz[dk];
                real_t wm = w * p_mass;
                if (wm <= R(0.0)) continue;
                int iz = bz + dk;
                int g = (ix * ny + iy) * nz + iz;
                int off4 = (gbase + g) * 4;
                real_t qx = mvx + A[0] * dpx + A[1] * dpy + A[2] * dpz;
                real_t qy = mvy + A[3] * dpx + A[4] * dpy + A[5] * dpz;
                real_t qz = mvz + A[6] * dpx + A[7] * dpy + A[8] * dpz;
                real_t old_m = atomic_add_real_ret(grid_mv_dst + off4 + 3, wm);
                atomic_add_real(grid_mv_dst + off4 + 0, w * qx);
                atomic_add_real(grid_mv_dst + off4 + 1, w * qy);
                atomic_add_real(grid_mv_dst + off4 + 2, w * qz);
                if (old_m == R(0.0)) {
                    int slot = atomicAdd(active_count_dst + e, 1);
                    if (slot < G) active_cells_dst[gbase + slot] = g;
                }
            }
        }
    }
}

extern "C" __global__ void mpm_p2g_sparse_kernel(
    int B, int N,
    int nx, int ny, int nz,
    real_t ox, real_t oy, real_t oz,
    real_t dx, real_t inv_dx,
    real_t dt_sub, real_t p_mass, real_t p_vol0,
    real_t mu, real_t lam, real_t alpha_dp, real_t cohesion_c,
    const real_t* __restrict__ x,
    const real_t* __restrict__ v,
    const real_t* __restrict__ C,
    real_t* __restrict__ F,
    real_t* __restrict__ vc,
    real_t* __restrict__ grid_mv_dst,
    int* __restrict__ active_cells_dst,
    int* __restrict__ active_count_dst,
    int* __restrict__ diag_counters
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    bool active = (idx < B * N);
    int e = 0, bx = 0, by = 0, bz = 0;
    int G = nx * ny * nz;
    real_t fx = R(0.0), fy = R(0.0), fz = R(0.0);
    real_t wx[3] = {R(0.0), R(0.0), R(0.0)};
    real_t wy[3] = {R(0.0), R(0.0), R(0.0)};
    real_t wz[3] = {R(0.0), R(0.0), R(0.0)};
    real_t A[9] = {R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)};
    real_t mvx = R(0.0), mvy = R(0.0), mvz = R(0.0);

    if (active) {
        e = idx / N;
        int off3 = idx * 3;
        int off9 = idx * 9;
        real_t px = x[off3 + 0], py = x[off3 + 1], pz = x[off3 + 2];
        real_t vx = v[off3 + 0], vy = v[off3 + 1], vz = v[off3 + 2];
        const real_t* Cp = C + off9;
        real_t* Fp = F + off9;

        real_t F_tr[9];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                real_t a0 = ((r == 0) ? R(1.0) : R(0.0)) + dt_sub * Cp[r * 3 + 0];
                real_t a1 = ((r == 1) ? R(1.0) : R(0.0)) + dt_sub * Cp[r * 3 + 1];
                real_t a2 = ((r == 2) ? R(1.0) : R(0.0)) + dt_sub * Cp[r * 3 + 2];
                F_tr[r * 3 + c] = a0 * Fp[0 * 3 + c] + a1 * Fp[1 * 3 + c] + a2 * Fp[2 * 3 + c];
            }
        }
        real_t F_new[9], tau[9], vc_new = R(0.0);
        mpm_eval_stress_return_device(
            MPM_MAT_MODE, F_tr, Cp, mu, lam, alpha_dp, cohesion_c,
            MPM_SNOW_THETA_C, MPM_SNOW_THETA_S, MPM_SNOW_HARDENING,
            MPM_YIELD_STRESS_PA, MPM_FLUID_BULK, MPM_FLUID_GAMMA, MPM_FLUID_VISC,
            vc[idx], &vc_new, F_new, tau, diag_counters
        );
        vc[idx] = vc_new;
        #pragma unroll
        for (int k = 0; k < 9; ++k) Fp[k] = F_new[k];

        real_t stress_coeff = -dt_sub * R(4.0) * inv_dx * inv_dx * p_vol0;
        #pragma unroll
        for (int k = 0; k < 9; ++k) A[k] = stress_coeff * tau[k] + p_mass * Cp[k];

        real_t gx = r_clamp((px - ox) * inv_dx, R(1.5), (real_t)nx - R(2.5));
        real_t gy = r_clamp((py - oy) * inv_dx, R(1.5), (real_t)ny - R(2.5));
        real_t gz = r_clamp((pz - oz) * inv_dx, R(1.5), (real_t)nz - R(2.5));
        bx = (int)r_floor_mpm(gx - R(0.5));
        by = (int)r_floor_mpm(gy - R(0.5));
        bz = (int)r_floor_mpm(gz - R(0.5));
        bx = (bx < 0) ? 0 : ((bx > nx - 3) ? (nx - 3) : bx);
        by = (by < 0) ? 0 : ((by > ny - 3) ? (ny - 3) : by);
        bz = (bz < 0) ? 0 : ((bz > nz - 3) ? (nz - 3) : bz);
        fx = gx - (real_t)bx; fy = gy - (real_t)by; fz = gz - (real_t)bz;
        wx[0] = R(0.5) * (R(1.5) - fx) * (R(1.5) - fx); wx[1] = R(0.75) - (fx - R(1.0)) * (fx - R(1.0)); wx[2] = R(0.5) * (fx - R(0.5)) * (fx - R(0.5));
        wy[0] = R(0.5) * (R(1.5) - fy) * (R(1.5) - fy); wy[1] = R(0.75) - (fy - R(1.0)) * (fy - R(1.0)); wy[2] = R(0.5) * (fy - R(0.5)) * (fy - R(0.5));
        wz[0] = R(0.5) * (R(1.5) - fz) * (R(1.5) - fz); wz[1] = R(0.75) - (fz - R(1.0)) * (fz - R(1.0)); wz[2] = R(0.5) * (fz - R(0.5)) * (fz - R(0.5));
        mvx = p_mass * vx; mvy = p_mass * vy; mvz = p_mass * vz;
    }

    mpm_scatter_sparse_block(
        active, threadIdx.x, e, G, ny, nz, bx, by, bz,
        fx, fy, fz, dx, wx, wy, wz, p_mass, mvx, mvy, mvz, A,
        grid_mv_dst, active_cells_dst, active_count_dst
    );
}

extern "C" __global__ void mpm_g2p2g_sparse_kernel(
    int B, int N,
    int nx, int ny, int nz,
    real_t ox, real_t oy, real_t oz,
    real_t dx, real_t inv_dx,
    real_t dt_sub, real_t p_mass, real_t p_vol0,
    real_t mu, real_t lam, real_t alpha_dp, real_t cohesion_c,
    const real_t* __restrict__ grid_mv_src,
    real_t* __restrict__ x,
    real_t* __restrict__ F,
    real_t* __restrict__ vc,
    real_t* __restrict__ grid_mv_dst,
    int* __restrict__ active_cells_dst,
    int* __restrict__ active_count_dst,
    int* __restrict__ diag_counters
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    bool active = (idx < B * N);
    int e = 0, bx = 0, by = 0, bz = 0;
    int G = nx * ny * nz;
    real_t fx = R(0.0), fy = R(0.0), fz = R(0.0);
    real_t wx[3] = {R(0.0), R(0.0), R(0.0)};
    real_t wy[3] = {R(0.0), R(0.0), R(0.0)};
    real_t wz[3] = {R(0.0), R(0.0), R(0.0)};
    real_t A[9] = {R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)};
    real_t mvx = R(0.0), mvy = R(0.0), mvz = R(0.0);

    if (active) {
        e = idx / N;
        int off3 = idx * 3;
        int off9 = idx * 9;
        int gbase = e * G;
        real_t px = x[off3 + 0], py = x[off3 + 1], pz = x[off3 + 2];
        real_t gx = r_clamp((px - ox) * inv_dx, R(1.5), (real_t)nx - R(2.5));
        real_t gy = r_clamp((py - oy) * inv_dx, R(1.5), (real_t)ny - R(2.5));
        real_t gz = r_clamp((pz - oz) * inv_dx, R(1.5), (real_t)nz - R(2.5));
        bx = (int)r_floor_mpm(gx - R(0.5));
        by = (int)r_floor_mpm(gy - R(0.5));
        bz = (int)r_floor_mpm(gz - R(0.5));
        bx = (bx < 0) ? 0 : ((bx > nx - 3) ? (nx - 3) : bx);
        by = (by < 0) ? 0 : ((by > ny - 3) ? (ny - 3) : by);
        bz = (bz < 0) ? 0 : ((bz > nz - 3) ? (nz - 3) : bz);
        fx = gx - (real_t)bx; fy = gy - (real_t)by; fz = gz - (real_t)bz;
        wx[0] = R(0.5) * (R(1.5) - fx) * (R(1.5) - fx); wx[1] = R(0.75) - (fx - R(1.0)) * (fx - R(1.0)); wx[2] = R(0.5) * (fx - R(0.5)) * (fx - R(0.5));
        wy[0] = R(0.5) * (R(1.5) - fy) * (R(1.5) - fy); wy[1] = R(0.75) - (fy - R(1.0)) * (fy - R(1.0)); wy[2] = R(0.5) * (fy - R(0.5)) * (fy - R(0.5));
        wz[0] = R(0.5) * (R(1.5) - fz) * (R(1.5) - fz); wz[1] = R(0.75) - (fz - R(1.0)) * (fz - R(1.0)); wz[2] = R(0.5) * (fz - R(0.5)) * (fz - R(0.5));

        real_t new_v[3] = {R(0.0), R(0.0), R(0.0)};
        real_t new_C[9] = {R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)};
        real_t inv_dp = R(4.0) * inv_dx * inv_dx;

        #pragma unroll
        for (int di = 0; di < 3; ++di) {
            real_t dpx = ((real_t)di - fx) * dx;
            int ix = bx + di;
            #pragma unroll
            for (int dj = 0; dj < 3; ++dj) {
                real_t dpy = ((real_t)dj - fy) * dx;
                int iy = by + dj;
                real_t wxy = wx[di] * wy[dj];
                #pragma unroll
                for (int dk = 0; dk < 3; ++dk) {
                    real_t dpz = ((real_t)dk - fz) * dx;
                    real_t w = wxy * wz[dk];
                    int iz = bz + dk;
                    int cell_idx = gbase + (ix * ny + iy) * nz + iz;
#if !FG_USE_FP64
                    float4 gv4 = reinterpret_cast<const float4*>(grid_mv_src)[cell_idx];
                    real_t gv0 = gv4.x, gv1 = gv4.y, gv2 = gv4.z;
#else
                    int g4 = cell_idx * 4;
                    real_t gv0 = grid_mv_src[g4 + 0], gv1 = grid_mv_src[g4 + 1], gv2 = grid_mv_src[g4 + 2];
#endif
                    new_v[0] += w * gv0; new_v[1] += w * gv1; new_v[2] += w * gv2;
                    real_t wc = w * inv_dp;
                    new_C[0] += wc * gv0 * dpx; new_C[1] += wc * gv0 * dpy; new_C[2] += wc * gv0 * dpz;
                    new_C[3] += wc * gv1 * dpx; new_C[4] += wc * gv1 * dpy; new_C[5] += wc * gv1 * dpz;
                    new_C[6] += wc * gv2 * dpx; new_C[7] += wc * gv2 * dpy; new_C[8] += wc * gv2 * dpz;
                }
            }
        }

        real_t min_x = ox + R(1.55) * dx, max_x = ox + ((real_t)nx - R(2.55)) * dx;
        real_t min_y = oy + R(1.55) * dx, max_y = oy + ((real_t)ny - R(2.55)) * dx;
        real_t min_z = oz + R(1.55) * dx, max_z = oz + ((real_t)nz - R(2.55)) * dx;
        real_t nx_p = r_clamp(px + dt_sub * new_v[0], min_x, max_x);
        real_t ny_p = r_clamp(py + dt_sub * new_v[1], min_y, max_y);
        real_t nz_p = r_clamp(pz + dt_sub * new_v[2], min_z, max_z);
        x[off3 + 0] = nx_p; x[off3 + 1] = ny_p; x[off3 + 2] = nz_p;

        real_t* Fp = F + off9;
        real_t F_tr[9];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                real_t a0 = ((r == 0) ? R(1.0) : R(0.0)) + dt_sub * new_C[r * 3 + 0];
                real_t a1 = ((r == 1) ? R(1.0) : R(0.0)) + dt_sub * new_C[r * 3 + 1];
                real_t a2 = ((r == 2) ? R(1.0) : R(0.0)) + dt_sub * new_C[r * 3 + 2];
                F_tr[r * 3 + c] = a0 * Fp[0 * 3 + c] + a1 * Fp[1 * 3 + c] + a2 * Fp[2 * 3 + c];
            }
        }
        real_t F_new[9], tau[9], vc_new = R(0.0);
        mpm_eval_stress_return_device(
            MPM_MAT_MODE, F_tr, new_C, mu, lam, alpha_dp, cohesion_c,
            MPM_SNOW_THETA_C, MPM_SNOW_THETA_S, MPM_SNOW_HARDENING,
            MPM_YIELD_STRESS_PA, MPM_FLUID_BULK, MPM_FLUID_GAMMA, MPM_FLUID_VISC,
            vc[idx], &vc_new, F_new, tau, diag_counters
        );
        vc[idx] = vc_new;
        #pragma unroll
        for (int k = 0; k < 9; ++k) Fp[k] = F_new[k];

        real_t stress_coeff = -dt_sub * inv_dp * p_vol0;
        #pragma unroll
        for (int k = 0; k < 9; ++k) A[k] = stress_coeff * tau[k] + p_mass * new_C[k];

        gx = r_clamp((nx_p - ox) * inv_dx, R(1.5), (real_t)nx - R(2.5));
        gy = r_clamp((ny_p - oy) * inv_dx, R(1.5), (real_t)ny - R(2.5));
        gz = r_clamp((nz_p - oz) * inv_dx, R(1.5), (real_t)nz - R(2.5));
        bx = (int)r_floor_mpm(gx - R(0.5));
        by = (int)r_floor_mpm(gy - R(0.5));
        bz = (int)r_floor_mpm(gz - R(0.5));
        bx = (bx < 0) ? 0 : ((bx > nx - 3) ? (nx - 3) : bx);
        by = (by < 0) ? 0 : ((by > ny - 3) ? (ny - 3) : by);
        bz = (bz < 0) ? 0 : ((bz > nz - 3) ? (nz - 3) : bz);
        fx = gx - (real_t)bx; fy = gy - (real_t)by; fz = gz - (real_t)bz;
        wx[0] = R(0.5) * (R(1.5) - fx) * (R(1.5) - fx); wx[1] = R(0.75) - (fx - R(1.0)) * (fx - R(1.0)); wx[2] = R(0.5) * (fx - R(0.5)) * (fx - R(0.5));
        wy[0] = R(0.5) * (R(1.5) - fy) * (R(1.5) - fy); wy[1] = R(0.75) - (fy - R(1.0)) * (fy - R(1.0)); wy[2] = R(0.5) * (fy - R(0.5)) * (fy - R(0.5));
        wz[0] = R(0.5) * (R(1.5) - fz) * (R(1.5) - fz); wz[1] = R(0.75) - (fz - R(1.0)) * (fz - R(1.0)); wz[2] = R(0.5) * (fz - R(0.5)) * (fz - R(0.5));
        mvx = p_mass * new_v[0]; mvy = p_mass * new_v[1]; mvz = p_mass * new_v[2];
    }

    mpm_scatter_sparse_block(
        active, threadIdx.x, e, G, ny, nz, bx, by, bz,
        fx, fy, fz, dx, wx, wy, wz, p_mass, mvx, mvy, mvz, A,
        grid_mv_dst, active_cells_dst, active_count_dst
    );
}

extern "C" __global__ void mpm_grid_update_and_clear_prev_kernel(
    int B, int nx, int ny, int nz,
    real_t ox, real_t oy, real_t oz, real_t dx,
    real_t dt_sub, real_t dt_wrench, real_t p_mass,
    real_t gx, real_t gy, real_t gz,
    real_t grid_damp, real_t sdf_mu, real_t sdf_margin,
    int enable_domain_walls,
    int N_b, int N_c, int N_box,
    real_t body_mu, real_t body_rest, real_t body_k, real_t body_c,
    const real_t* __restrict__ sdf_buf,
    const real_t* __restrict__ body_x,
    const real_t* __restrict__ body_v,
    const real_t* __restrict__ body_r,
    const real_t* __restrict__ body_m,
    const real_t* __restrict__ cap_a,
    const real_t* __restrict__ cap_b,
    const real_t* __restrict__ cap_r,
    const int* __restrict__ cap_owner,
    const real_t* __restrict__ box_p,
    const real_t* __restrict__ box_q,
    const real_t* __restrict__ box_h,
    const int* __restrict__ box_owner,
    int has_box_aniso,
    const real_t* __restrict__ box_aniso_mu,
    real_t* __restrict__ grid_mv_prev,
    const int* __restrict__ active_cells_prev,
    const int* __restrict__ active_count_prev,
    real_t* __restrict__ grid_mv_dst,
    const int* __restrict__ active_cells_dst,
    const int* __restrict__ active_count_dst,
    real_t* __restrict__ body_wrench
) {
    int e = blockIdx.y;
    if (e >= B) return;
    int G = nx * ny * nz;
    int gbase = e * G;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    // 1. Sparse clear previous grid buffer (active_count_prev itself is zeroed afterwards via memset graph node)
    if (grid_mv_prev != nullptr && active_cells_prev != nullptr && active_count_prev != nullptr) {
        int c_prev = active_count_prev[e];
        if (c_prev > G) c_prev = G;
        for (int t = tid; t < c_prev; t += stride) {
            int cell_idx = gbase + active_cells_prev[gbase + t];
#if !FG_USE_FP64
            reinterpret_cast<float4*>(grid_mv_prev)[cell_idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#else
            int o4 = cell_idx * 4;
            grid_mv_prev[o4 + 0] = R(0.0); grid_mv_prev[o4 + 1] = R(0.0);
            grid_mv_prev[o4 + 2] = R(0.0); grid_mv_prev[o4 + 3] = R(0.0);
#endif
        }
    }

    // 2. Sparse grid update on active destination cells only
    if (grid_mv_dst == nullptr || active_cells_dst == nullptr || active_count_dst == nullptr) return;
    int c_dst = active_count_dst[e];
    if (c_dst > G) c_dst = G;

#if FG_USE_FP64
    real_t m_thresh = r_max(R(1e-24), R(1e-14) * p_mass);
#else
    real_t m_thresh = r_max(R(1e-10), R(1e-5) * p_mass);
#endif
    real_t damp = R(1.0) / (R(1.0) + grid_damp * dt_sub);
    real_t v_cfl = R(0.45) * dx / r_max(dt_sub, R(1e-9));
    real_t inv_dt_w = R(1.0) / r_max(dt_wrench, R(1e-12));
    real_t r_node = R(0.5) * dx;
    bool has_bodies = (N_b > 0 || N_c > 0 || N_box > 0);

    for (int t = tid; t < c_dst; t += stride) {
        int g = active_cells_dst[gbase + t];
        int cell_idx = gbase + g;
        int off4 = cell_idx * 4;
        real_t m = grid_mv_dst[off4 + 3];
        if (m <= m_thresh) {
#if !FG_USE_FP64
            reinterpret_cast<float4*>(grid_mv_dst)[cell_idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#else
            grid_mv_dst[off4 + 0] = R(0.0); grid_mv_dst[off4 + 1] = R(0.0);
            grid_mv_dst[off4 + 2] = R(0.0); grid_mv_dst[off4 + 3] = R(0.0);
#endif
            continue;
        }
        int iz = g % nz;
        int tmp = g / nz;
        int iy = tmp % ny;
        int ix = tmp / ny;

        real_t inv_m = R(1.0) / m;
        real_t vg[3] = {
            (grid_mv_dst[off4 + 0] * inv_m + dt_sub * gx) * damp,
            (grid_mv_dst[off4 + 1] * inv_m + dt_sub * gy) * damp,
            (grid_mv_dst[off4 + 2] * inv_m + dt_sub * gz) * damp,
        };
        real_t v2 = vg[0] * vg[0] + vg[1] * vg[1] + vg[2] * vg[2];
        if (v2 > v_cfl * v_cfl) {
            real_t sc = v_cfl / r_sqrt(v2);
            vg[0] *= sc; vg[1] *= sc; vg[2] *= sc;
        }
        real_t xg[3] = {ox + (real_t)ix * dx, oy + (real_t)iy * dx, oz + (real_t)iz * dx};

        if (has_bodies) {
            for (int b = 0; b < N_b; ++b) {
                int b_idx = e * N_b + b;
                real_t rb = body_r[b_idx];
                if (rb <= R(0.0)) continue;
                const real_t* bx = body_x + b_idx * 3;
                const real_t* bv = body_v + b_idx * 6;
                real_t mb = body_m[b_idx];
                real_t J[3], r_lev[3];
                if (eval_rigid_contact_impulse(xg, vg, m, r_node, bx, bv, bv + 3, bx, rb, mb, dt_sub, body_mu, body_rest, body_k, body_c, J, r_lev)) {
                    real_t vn0 = vg[0] + J[0] * inv_m, vn1 = vg[1] + J[1] * inv_m, vn2 = vg[2] + J[2] * inv_m;
                    real_t vn2_mag = vn0 * vn0 + vn1 * vn1 + vn2 * vn2;
                    if (vn2_mag > v_cfl * v_cfl) {
                        real_t sc = v_cfl / r_sqrt(vn2_mag);
                        vn0 *= sc; vn1 *= sc; vn2 *= sc;
                        J[0] = (vn0 - vg[0]) * m; J[1] = (vn1 - vg[1]) * m; J[2] = (vn2 - vg[2]) * m;
                    }
                    vg[0] = vn0; vg[1] = vn1; vg[2] = vn2;
                    real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                    real_t rl[3] = {xg[0] - bx[0], xg[1] - bx[1], xg[2] - bx[2]};
                    real_t tau[3]; cross3(rl, neg_F, tau);
                    real_t* wdst = body_wrench + b_idx * 6;
                    atomic_add_real(wdst + 0, neg_F[0]); atomic_add_real(wdst + 1, neg_F[1]); atomic_add_real(wdst + 2, neg_F[2]);
                    atomic_add_real(wdst + 3, tau[0]); atomic_add_real(wdst + 4, tau[1]); atomic_add_real(wdst + 5, tau[2]);
                }
            }
            for (int c = 0; c < N_c; ++c) {
                int owner = cap_owner[c];
                if (owner < 0 || owner >= N_b) continue;
                real_t rc = cap_r[c];
                if (rc <= R(0.0)) continue;
                int c_idx = e * N_c + c;
                const real_t* ca = cap_a + c_idx * 3; const real_t* cb = cap_b + c_idx * 3;
                real_t ab[3] = {cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]};
                real_t ap[3] = {xg[0] - ca[0], xg[1] - ca[1], xg[2] - ca[2]};
                real_t ab2 = dot3(ab, ab);
                real_t u = (ab2 > EPS_SAFE) ? r_clamp(dot3(ap, ab) / ab2, R(0.0), R(1.0)) : R(0.0);
                real_t closest[3] = {ca[0] + u * ab[0], ca[1] + u * ab[1], ca[2] + u * ab[2]};
                int b_idx = e * N_b + owner;
                const real_t* bx = body_x + b_idx * 3; const real_t* bv = body_v + b_idx * 6;
                real_t mb = body_m[b_idx];
                real_t J[3], r_lev[3];
                if (eval_rigid_contact_impulse(xg, vg, m, r_node, bx, bv, bv + 3, closest, rc, mb, dt_sub, body_mu, body_rest, body_k, body_c, J, r_lev)) {
                    real_t vn0 = vg[0] + J[0] * inv_m, vn1 = vg[1] + J[1] * inv_m, vn2 = vg[2] + J[2] * inv_m;
                    real_t vn2_mag = vn0 * vn0 + vn1 * vn1 + vn2 * vn2;
                    if (vn2_mag > v_cfl * v_cfl) {
                        real_t sc = v_cfl / r_sqrt(vn2_mag);
                        vn0 *= sc; vn1 *= sc; vn2 *= sc;
                        J[0] = (vn0 - vg[0]) * m; J[1] = (vn1 - vg[1]) * m; J[2] = (vn2 - vg[2]) * m;
                    }
                    vg[0] = vn0; vg[1] = vn1; vg[2] = vn2;
                    real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                    real_t rl[3] = {xg[0] - bx[0], xg[1] - bx[1], xg[2] - bx[2]};
                    real_t tau[3]; cross3(rl, neg_F, tau);
                    real_t* wdst = body_wrench + b_idx * 6;
                    atomic_add_real(wdst + 0, neg_F[0]); atomic_add_real(wdst + 1, neg_F[1]); atomic_add_real(wdst + 2, neg_F[2]);
                    atomic_add_real(wdst + 3, tau[0]); atomic_add_real(wdst + 4, tau[1]); atomic_add_real(wdst + 5, tau[2]);
                }
            }
            for (int k = 0; k < N_box; ++k) {
                int owner = box_owner[k];
                if (owner < 0 || owner >= N_b) continue;
                const real_t* bh = box_h + k * 3;
                bool is_tall_wheel = (bh[2] >= bh[0]);
                if (has_box_aniso && is_tall_wheel) continue;
                if (has_box_aniso && m < R(1.5) * p_mass) continue;
                int k_idx = e * N_box + k;
                real_t r_box_eff = has_box_aniso ? R(0.0) : r_node;
                int b_idx = e * N_b + owner;
                const real_t* bx = body_x + b_idx * 3; const real_t* bv = body_v + b_idx * 6;
                real_t mb = body_m[b_idx];
                real_t J[3], r_lev[3], push[3];
                const real_t* aniso_ptr = has_box_aniso ? (box_aniso_mu + k_idx * 3) : nullptr;
                if (eval_rigid_obb_aniso_contact_impulse(xg, vg, m, r_box_eff, bx, bv, bv + 3, box_p + k_idx * 3, box_q + k_idx * 4, bh, mb, dt_sub, body_mu, has_box_aniso, aniso_ptr, body_rest, body_k, body_c, J, r_lev, push)) {
                    real_t vn0 = vg[0] + J[0] * inv_m, vn1 = vg[1] + J[1] * inv_m, vn2 = vg[2] + J[2] * inv_m;
                    real_t vn2_mag = vn0 * vn0 + vn1 * vn1 + vn2 * vn2;
                    if (vn2_mag > v_cfl * v_cfl) {
                        real_t sc = v_cfl / r_sqrt(vn2_mag);
                        vn0 *= sc; vn1 *= sc; vn2 *= sc;
                        J[0] = (vn0 - vg[0]) * m; J[1] = (vn1 - vg[1]) * m; J[2] = (vn2 - vg[2]) * m;
                    }
                    vg[0] = vn0; vg[1] = vn1; vg[2] = vn2;
                    real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                    real_t rl[3] = {xg[0] - bx[0], xg[1] - bx[1], xg[2] - bx[2]};
                    real_t tau[3]; cross3(rl, neg_F, tau);
                    real_t* wdst = body_wrench + b_idx * 6;
                    atomic_add_real(wdst + 0, neg_F[0]); atomic_add_real(wdst + 1, neg_F[1]); atomic_add_real(wdst + 2, neg_F[2]);
                    atomic_add_real(wdst + 3, tau[0]); atomic_add_real(wdst + 4, tau[1]); atomic_add_real(wdst + 5, tau[2]);
                }
            }
        }

        SdfHit hit = sdf_world_query(xg[0], xg[1], xg[2], sdf_buf);
        if (hit.phi <= sdf_margin) {
            real_t n[3] = {hit.normal[0], hit.normal[1], hit.normal[2]};
            real_t vn = dot3(vg, n);
            if (vn < R(0.0)) {
                real_t vt[3] = {vg[0] - vn * n[0], vg[1] - vn * n[1], vg[2] - vn * n[2]};
                real_t vt_mag = norm3(vt);
                if (vt_mag <= -sdf_mu * vn) {
                    vg[0] = R(0.0); vg[1] = R(0.0); vg[2] = R(0.0);
                } else {
                    real_t s = R(1.0) + sdf_mu * vn / r_max(vt_mag, EPS_SAFE);
                    vg[0] = vt[0] * s; vg[1] = vt[1] * s; vg[2] = vt[2] * s;
                }
            }
        }
        if (enable_domain_walls) {
            const int pad = 2;
            if (ix < pad && vg[0] < R(0.0)) vg[0] = R(0.0);
            if (ix > nx - 1 - pad && vg[0] > R(0.0)) vg[0] = R(0.0);
            if (iy < pad && vg[1] < R(0.0)) vg[1] = R(0.0);
            if (iy > ny - 1 - pad && vg[1] > R(0.0)) vg[1] = R(0.0);
            if (iz < pad && vg[2] < R(0.0)) vg[2] = R(0.0);
            if (iz > nz - 1 - pad && vg[2] > R(0.0)) vg[2] = R(0.0);
        }
#if !FG_USE_FP64
        reinterpret_cast<float4*>(grid_mv_dst)[cell_idx] = make_float4(vg[0], vg[1], vg[2], 0.0f);
#else
        grid_mv_dst[off4 + 0] = vg[0]; grid_mv_dst[off4 + 1] = vg[1];
        grid_mv_dst[off4 + 2] = vg[2]; grid_mv_dst[off4 + 3] = R(0.0);
#endif
    }
}

extern "C" __global__ void mpm_g2p_sparse_kernel(
    int B, int N,
    int nx, int ny, int nz,
    real_t ox, real_t oy, real_t oz,
    real_t dx, real_t inv_dx, real_t dt_sub,
    const real_t* __restrict__ grid_mv_src,
    real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ C
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int off3 = idx * 3;
    int off9 = idx * 9;

    real_t px = x[off3 + 0], py = x[off3 + 1], pz = x[off3 + 2];
    real_t gx = r_clamp((px - ox) * inv_dx, R(1.5), (real_t)nx - R(2.5));
    real_t gy = r_clamp((py - oy) * inv_dx, R(1.5), (real_t)ny - R(2.5));
    real_t gz = r_clamp((pz - oz) * inv_dx, R(1.5), (real_t)nz - R(2.5));
    int bx = (int)r_floor_mpm(gx - R(0.5));
    int by = (int)r_floor_mpm(gy - R(0.5));
    int bz = (int)r_floor_mpm(gz - R(0.5));
    bx = (bx < 0) ? 0 : ((bx > nx - 3) ? (nx - 3) : bx);
    by = (by < 0) ? 0 : ((by > ny - 3) ? (ny - 3) : by);
    bz = (bz < 0) ? 0 : ((bz > nz - 3) ? (nz - 3) : bz);

    real_t fx = gx - (real_t)bx, fy = gy - (real_t)by, fz = gz - (real_t)bz;
    real_t wx[3] = {R(0.5) * (R(1.5) - fx) * (R(1.5) - fx), R(0.75) - (fx - R(1.0)) * (fx - R(1.0)), R(0.5) * (fx - R(0.5)) * (fx - R(0.5))};
    real_t wy[3] = {R(0.5) * (R(1.5) - fy) * (R(1.5) - fy), R(0.75) - (fy - R(1.0)) * (fy - R(1.0)), R(0.5) * (fy - R(0.5)) * (fy - R(0.5))};
    real_t wz[3] = {R(0.5) * (R(1.5) - fz) * (R(1.5) - fz), R(0.75) - (fz - R(1.0)) * (fz - R(1.0)), R(0.5) * (fz - R(0.5)) * (fz - R(0.5))};

    int G = nx * ny * nz;
    int gbase = e * G;
    real_t new_v[3] = {R(0.0), R(0.0), R(0.0)};
    real_t new_C[9] = {R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)};
    real_t inv_dp = R(4.0) * inv_dx * inv_dx;

    #pragma unroll
    for (int di = 0; di < 3; ++di) {
        real_t dpx = ((real_t)di - fx) * dx;
        int ix = bx + di;
        #pragma unroll
        for (int dj = 0; dj < 3; ++dj) {
            real_t dpy = ((real_t)dj - fy) * dx;
            int iy = by + dj;
            real_t wxy = wx[di] * wy[dj];
            #pragma unroll
            for (int dk = 0; dk < 3; ++dk) {
                real_t dpz = ((real_t)dk - fz) * dx;
                real_t w = wxy * wz[dk];
                int iz = bz + dk;
                int cell_idx = gbase + (ix * ny + iy) * nz + iz;
#if !FG_USE_FP64
                float4 gv4 = reinterpret_cast<const float4*>(grid_mv_src)[cell_idx];
                real_t gv0 = gv4.x, gv1 = gv4.y, gv2 = gv4.z;
#else
                int g4 = cell_idx * 4;
                real_t gv0 = grid_mv_src[g4 + 0], gv1 = grid_mv_src[g4 + 1], gv2 = grid_mv_src[g4 + 2];
#endif
                new_v[0] += w * gv0; new_v[1] += w * gv1; new_v[2] += w * gv2;
                real_t wc = w * inv_dp;
                new_C[0] += wc * gv0 * dpx; new_C[1] += wc * gv0 * dpy; new_C[2] += wc * gv0 * dpz;
                new_C[3] += wc * gv1 * dpx; new_C[4] += wc * gv1 * dpy; new_C[5] += wc * gv1 * dpz;
                new_C[6] += wc * gv2 * dpx; new_C[7] += wc * gv2 * dpy; new_C[8] += wc * gv2 * dpz;
            }
        }
    }

    real_t min_x = ox + R(1.55) * dx, max_x = ox + ((real_t)nx - R(2.55)) * dx;
    real_t min_y = oy + R(1.55) * dx, max_y = oy + ((real_t)ny - R(2.55)) * dx;
    real_t min_z = oz + R(1.55) * dx, max_z = oz + ((real_t)nz - R(2.55)) * dx;
    x[off3 + 0] = r_clamp(px + dt_sub * new_v[0], min_x, max_x);
    x[off3 + 1] = r_clamp(py + dt_sub * new_v[1], min_y, max_y);
    x[off3 + 2] = r_clamp(pz + dt_sub * new_v[2], min_z, max_z);
    v[off3 + 0] = new_v[0]; v[off3 + 1] = new_v[1]; v[off3 + 2] = new_v[2];
    #pragma unroll
    for (int k = 0; k < 9; ++k) C[off9 + k] = new_C[k];
}

// Continuous Lagrangian particle-OBB anisotropic coupling for tall CAD wheels (hz >= hx).
// Split out of mpm_g2p_kernel to keep zero register spilling in G2P and use shared-memory wheel bounds.
extern "C" __global__ void mpm_tall_wheel_contact_kernel(
    int B, int N,
    int nx, int ny, int nz,
    real_t ox, real_t oy, real_t oz,
    real_t dx, real_t dt_sub,
    real_t dt_wrench, real_t p_mass,
    int N_b, int N_box,
    real_t body_mu, real_t body_rest, real_t body_k, real_t body_c,
    const real_t* __restrict__ body_x,
    const real_t* __restrict__ body_v,
    const real_t* __restrict__ body_m,
    const real_t* __restrict__ box_p,
    const real_t* __restrict__ box_q,
    const real_t* __restrict__ box_h,
    const int* __restrict__ box_owner,
    const real_t* __restrict__ box_aniso_mu,
    const real_t* __restrict__ box_aabb,
    real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ body_wrench,
    int* __restrict__ diag_counters
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int off3 = idx * 3;

    real_t nx_p = x[off3 + 0], ny_p = x[off3 + 1], nz_p = x[off3 + 2];
    if (box_aabb != nullptr) {
        const real_t* ab = box_aabb + e * 6;
        if (nx_p < ab[0] || nx_p > ab[3] ||
            ny_p < ab[1] || ny_p > ab[4] ||
            nz_p < ab[2] || nz_p > ab[5]) {
            return;
        }
    }

    real_t new_v[3] = {v[off3 + 0], v[off3 + 1], v[off3 + 2]};
    real_t min_x = ox + R(1.55) * dx, max_x = ox + ((real_t)nx - R(2.55)) * dx;
    real_t min_y = oy + R(1.55) * dx, max_y = oy + ((real_t)ny - R(2.55)) * dx;
    real_t min_z = oz + R(1.55) * dx, max_z = oz + ((real_t)nz - R(2.55)) * dx;
    real_t inv_pm = R(1.0) / r_max(p_mass, EPS_SAFE);
    real_t inv_dt_w = R(1.0) / r_max(dt_wrench, R(1e-12));
    real_t v_cfl = R(0.45) * dx / r_max(dt_sub, R(1e-9));
    real_t r_p_tire = R(0.24) * dx;
    bool touched = false;

    for (int k = 0; k < N_box; ++k) {
        const real_t* bh = box_h + k * 3;
        if (bh[2] < bh[0]) continue; // Tall CAD wheels only
        int k_idx = e * N_box + k;
        const real_t* bp = box_p + k_idx * 3;
        real_t dpx = nx_p - bp[0], dpy = ny_p - bp[1], dpz = nz_p - bp[2];
        real_t r_bound = bh[0] + bh[1] + bh[2] + R(0.024) + r_p_tire;
        if (dpx * dpx + dpy * dpy + dpz * dpz >= r_bound * r_bound) continue;

        int owner = (box_owner != nullptr) ? box_owner[k] : -1;
        bool has_owner = (owner >= 0 && owner < N_b && body_x != nullptr && body_v != nullptr && body_m != nullptr);

        // 1. Continuous anisotropic Coulomb ratchet & bearing impulse at particle position
        bool did_step1 = false;
        if (has_owner) {
            int b_idx = e * N_b + owner;
            const real_t* bx_b = body_x + b_idx * 3;
            const real_t* bv_b = body_v + b_idx * 6;
            real_t mb = body_m[b_idx];
            real_t x_cur[3] = {nx_p, ny_p, nz_p};
            real_t J[3], r_lev[3], push[3];
            const real_t* aniso_ptr = (box_aniso_mu != nullptr) ? (box_aniso_mu + k_idx * 3) : nullptr;
            if (eval_rigid_obb_aniso_contact_impulse(
                    x_cur, new_v, p_mass, r_p_tire,
                    bx_b, bv_b, bv_b + 3,
                    bp, box_q + k_idx * 4, bh, mb,
                    dt_sub, body_mu, 1, aniso_ptr,
                    body_rest, body_k, body_c, J, r_lev, push)) {
                did_step1 = true;
                real_t vn0 = new_v[0] + J[0] * inv_pm;
                real_t vn1 = new_v[1] + J[1] * inv_pm;
                real_t vn2 = new_v[2] + J[2] * inv_pm;
                real_t vn2_mag = vn0 * vn0 + vn1 * vn1 + vn2 * vn2;
                if (vn2_mag > v_cfl * v_cfl) {
                    real_t sc = v_cfl / r_sqrt(vn2_mag);
                    vn0 *= sc; vn1 *= sc; vn2 *= sc;
                    J[0] = (vn0 - new_v[0]) * p_mass;
                    J[1] = (vn1 - new_v[1]) * p_mass;
                    J[2] = (vn2 - new_v[2]) * p_mass;
                }
                new_v[0] = vn0; new_v[1] = vn1; new_v[2] = vn2;
                touched = true;
                atomic_inc_counter(diag_counters, 5);
                if (body_wrench != nullptr) {
                    real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                    real_t r_p_lev[3] = {x_cur[0] - bx_b[0], x_cur[1] - bx_b[1], x_cur[2] - bx_b[2]};
                    real_t tau[3];
                    cross3(r_p_lev, neg_F, tau);
                    real_t* wdst = body_wrench + b_idx * 6;
                    atomic_add_real(wdst + 0, neg_F[0]);
                    atomic_add_real(wdst + 1, neg_F[1]);
                    atomic_add_real(wdst + 2, neg_F[2]);
                    atomic_add_real(wdst + 3, tau[0]);
                    atomic_add_real(wdst + 4, tau[1]);
                    atomic_add_real(wdst + 5, tau[2]);
                }
            }
        }

        // 2. Strict CAD tire exterior exclusion guard (prevents grains clipping inside narrow 19 mm tire)
        real_t qn[4], R_m[9];
        unit4(box_q + k_idx * 4, qn);
        qto_mat(qn, R_m);
        real_t pl[3] = {
            R_m[0] * dpx + R_m[3] * dpy + R_m[6] * dpz,
            R_m[1] * dpx + R_m[4] * dpy + R_m[7] * dpz,
            R_m[2] * dpx + R_m[5] * dpy + R_m[8] * dpz
        };
        if (r_abs(pl[0]) < bh[0] && r_abs(pl[1]) < bh[1] && pl[2] > -bh[2] && pl[2] < bh[2] + R(0.022)) {
            bool inside_shape = true;
            real_t nl[3] = {R(0.0), R(0.0), R(0.0)};
            const bool is_sphere = (bh[0] > R(0.0))
                && (r_abs(bh[0] - bh[1]) <= R(1e-6) * r_max(bh[0], R(1.0)))
                && (r_abs(bh[0] - bh[2]) <= R(1e-6) * r_max(bh[0], R(1.0)));
            if (is_sphere) {
                real_t R_sph = bh[0];
                if (pl[2] > R(0.0)) {
                    real_t rho2 = pl[0] * pl[0] + pl[1] * pl[1];
                    if (rho2 >= R_sph * R_sph) {
                        inside_shape = false;
                    } else {
                        real_t rho = r_sqrt(rho2);
                        real_t inv_r = (rho > EPS_SAFE) ? (R(1.0) / rho) : R(0.0);
                        nl[0] = (rho > EPS_SAFE) ? (pl[0] * inv_r) : R(1.0);
                        nl[1] = (rho > EPS_SAFE) ? (pl[1] * inv_r) : R(0.0);
                        nl[2] = R(0.0);
                        pl[0] = (R_sph + R(1e-4)) * nl[0];
                        pl[1] = (R_sph + R(1e-4)) * nl[1];
                    }
                } else {
                    real_t rho2 = pl[0] * pl[0] + pl[1] * pl[1] + pl[2] * pl[2];
                    if (rho2 >= R_sph * R_sph) {
                        inside_shape = false;
                    } else {
                        real_t rho = r_sqrt(rho2);
                        real_t inv_r = (rho > EPS_SAFE) ? (R(1.0) / rho) : R(0.0);
                        nl[0] = (rho > EPS_SAFE) ? (pl[0] * inv_r) : R(0.0);
                        nl[1] = (rho > EPS_SAFE) ? (pl[1] * inv_r) : R(0.0);
                        nl[2] = (rho > EPS_SAFE) ? (pl[2] * inv_r) : R(-1.0);
                        pl[0] = (R_sph + R(1e-4)) * nl[0];
                        pl[1] = (R_sph + R(1e-4)) * nl[1];
                        pl[2] = (R_sph + R(1e-4)) * nl[2];
                    }
                }
            } else {
                real_t R_arc = bh[0];
                real_t z_ax = -bh[2] + R_arc;
                real_t cx_s = R(0.0);
                real_t dx_c = pl[0];
                real_t dz_c = (pl[2] > z_ax) ? R(0.0) : (pl[2] - z_ax);
                real_t rho = r_sqrt(dx_c * dx_c + dz_c * dz_c);
                if (rho >= R_arc) {
                    inside_shape = false;
                } else {
                    real_t d_tread = R_arc - rho;
                    real_t py_d = bh[1] - r_abs(pl[1]);
                    if (d_tread <= py_d) {
                        real_t inv_r = (rho > EPS_SAFE) ? (R(1.0) / rho) : R(0.0);
                        real_t rx_u = (rho > EPS_SAFE) ? (dx_c * inv_r) : ((pl[0] >= R(0.0)) ? R(1.0) : R(-1.0));
                        real_t rz_u = (pl[2] > z_ax) ? R(0.0) : ((rho > EPS_SAFE) ? (dz_c * inv_r) : R(-1.0));
                        pl[0] = cx_s + (R_arc + R(1e-4)) * rx_u;
                        if (pl[2] <= z_ax) pl[2] = z_ax + (R_arc + R(1e-4)) * rz_u;
                        nl[0] = rx_u; nl[2] = rz_u;
                    } else {
                        real_t sgn = (pl[1] >= R(0.0)) ? R(1.0) : R(-1.0);
                        pl[1] = sgn * (bh[1] + R(1e-4));
                        nl[1] = sgn;
                    }
                }
            }
            if (inside_shape) {
                touched = true;
                atomic_inc_counter(diag_counters, 4);
                real_t x_prev[3] = {nx_p, ny_p, nz_p};
                real_t v_prev[3] = {new_v[0], new_v[1], new_v[2]};
                nx_p = r_clamp(bp[0] + R_m[0] * pl[0] + R_m[1] * pl[1] + R_m[2] * pl[2], min_x, max_x);
                ny_p = r_clamp(bp[1] + R_m[3] * pl[0] + R_m[4] * pl[1] + R_m[5] * pl[2], min_y, max_y);
                nz_p = r_clamp(bp[2] + R_m[6] * pl[0] + R_m[7] * pl[1] + R_m[8] * pl[2], min_z, max_z);
                real_t nw[3] = {
                    R_m[0] * nl[0] + R_m[1] * nl[1] + R_m[2] * nl[2],
                    R_m[3] * nl[0] + R_m[4] * nl[1] + R_m[5] * nl[2],
                    R_m[6] * nl[0] + R_m[7] * nl[1] + R_m[8] * nl[2]
                };
                real_t r_cp[3] = {R(0.0), R(0.0), R(0.0)};
                real_t v_cp[3] = {R(0.0), R(0.0), R(0.0)};
                if (has_owner) {
                    int b_idx = e * N_b + owner;
                    const real_t* bx_b = body_x + b_idx * 3;
                    const real_t* bv_b = body_v + b_idx * 6;
                    r_cp[0] = nx_p - bx_b[0];
                    r_cp[1] = ny_p - bx_b[1];
                    r_cp[2] = nz_p - bx_b[2];
                    real_t wxr[3];
                    cross3(bv_b + 3, r_cp, wxr);
                    v_cp[0] = bv_b[0] + wxr[0];
                    v_cp[1] = bv_b[1] + wxr[1];
                    v_cp[2] = bv_b[2] + wxr[2];
                }
                real_t v_rel[3] = {new_v[0] - v_cp[0], new_v[1] - v_cp[1], new_v[2] - v_cp[2]};
                real_t vn_rel = dot3(v_rel, nw);
                real_t dv[3] = {R(0.0), R(0.0), R(0.0)};
                bool apply_vel_fix = (vn_rel < R(0.0)) && !(did_step1 && body_k > R(0.0));
                if (apply_vel_fix) {
                    dv[0] = -vn_rel * nw[0];
                    dv[1] = -vn_rel * nw[1];
                    dv[2] = -vn_rel * nw[2];
                    new_v[0] += dv[0];
                    new_v[1] += dv[1];
                    new_v[2] += dv[2];
                    atomic_inc_counter(diag_counters, 5);
                }
                if (has_owner && body_wrench != nullptr) {
                    int b_idx = e * N_b + owner;
                    real_t* wdst = body_wrench + b_idx * 6;
                    real_t neg_F[3] = {
                        -(p_mass * dv[0]) * inv_dt_w,
                        -(p_mass * dv[1]) * inv_dt_w,
                        -(p_mass * dv[2]) * inv_dt_w
                    };
                    real_t tau_imp[3];
                    cross3(r_cp, neg_F, tau_imp);
                    real_t dx_push[3] = {nx_p - x_prev[0], ny_p - x_prev[1], nz_p - x_prev[2]};
                    real_t p_prev[3] = {p_mass * v_prev[0], p_mass * v_prev[1], p_mass * v_prev[2]};
                    real_t dL_pos[3];
                    cross3(dx_push, p_prev, dL_pos);
                    real_t neg_T[3] = {
                        tau_imp[0] - dL_pos[0] * inv_dt_w,
                        tau_imp[1] - dL_pos[1] * inv_dt_w,
                        tau_imp[2] - dL_pos[2] * inv_dt_w
                    };
                    if (apply_vel_fix) {
                        atomic_add_real(wdst + 0, neg_F[0]);
                        atomic_add_real(wdst + 1, neg_F[1]);
                        atomic_add_real(wdst + 2, neg_F[2]);
                    }
                    atomic_add_real(wdst + 3, neg_T[0]);
                    atomic_add_real(wdst + 4, neg_T[1]);
                    atomic_add_real(wdst + 5, neg_T[2]);
                }
            }
        }
    }

    if (touched) {
        x[off3 + 0] = nx_p;
        x[off3 + 1] = ny_p;
        x[off3 + 2] = nz_p;
        v[off3 + 0] = new_v[0];
        v[off3 + 1] = new_v[1];
        v[off3 + 2] = new_v[2];
    }
}

// Dual-owner virtual-work steel-strip capsule coupling (exact linear & angular conservation
// distributed to front/rear end-plates via weights wa = 1 - u, wb = u; zero phantom mass on strips).
extern "C" __global__ void mpm_strip_capsule_contact_kernel(
    int B, int N,
    real_t dx, real_t dt_sub,
    real_t dt_wrench, real_t p_mass,
    int N_b, int N_sc, real_t strip_mu,
    const real_t* __restrict__ body_x,
    const real_t* __restrict__ body_v,
    const real_t* __restrict__ body_m,
    const real_t* __restrict__ sc_a,
    const real_t* __restrict__ sc_b,
    const real_t* __restrict__ sc_r,
    const int* __restrict__ sc_oa,
    const int* __restrict__ sc_ob,
    const real_t* __restrict__ sc_u0,
    const real_t* __restrict__ sc_u1,
    const real_t* __restrict__ strip_aabb,
    const real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ body_wrench,
    int* __restrict__ diag_counters
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int off3 = idx * 3;

    real_t nx_p = x[off3 + 0], ny_p = x[off3 + 1], nz_p = x[off3 + 2];
    if (strip_aabb != nullptr) {
        const real_t* ab = strip_aabb + e * 6;
        if (nx_p < ab[0] || nx_p > ab[3] ||
            ny_p < ab[1] || ny_p > ab[4] ||
            nz_p < ab[2] || nz_p > ab[5]) {
            return;
        }
    }

    real_t new_v[3] = {v[off3 + 0], v[off3 + 1], v[off3 + 2]};
    real_t inv_pm = R(1.0) / r_max(p_mass, EPS_SAFE);
    real_t inv_dt_w = R(1.0) / r_max(dt_wrench, R(1e-12));
    real_t v_cfl = R(0.45) * dx / r_max(dt_sub, R(1e-9));
    real_t r_p_strip = R(0.25) * dx;
    bool touched = false;

    for (int c = 0; c < N_sc; ++c) {
        int oa = sc_oa[c];
        int ob = sc_ob[c];
        if (oa < 0 || oa >= N_b || ob < 0 || ob >= N_b) continue;
        real_t rc = sc_r[c];
        if (rc <= R(0.0)) continue;
        int c_idx = e * N_sc + c;
        const real_t* ca = sc_a + c_idx * 3;
        const real_t* cb = sc_b + c_idx * 3;
        real_t r_sum = rc + r_p_strip;
        if (nx_p < r_min(ca[0], cb[0]) - r_sum || nx_p > r_max(ca[0], cb[0]) + r_sum ||
            ny_p < r_min(ca[1], cb[1]) - r_sum || ny_p > r_max(ca[1], cb[1]) + r_sum ||
            nz_p < r_min(ca[2], cb[2]) - r_sum || nz_p > r_max(ca[2], cb[2]) + r_sum) {
            continue;
        }
        real_t ab_v[3] = {cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]};
        real_t ap_v[3] = {nx_p - ca[0], ny_p - ca[1], nz_p - ca[2]};
        real_t ab2 = dot3(ab_v, ab_v);
        real_t u_seg = (ab2 > EPS_SAFE) ? r_clamp(dot3(ap_v, ab_v) / ab2, R(0.0), R(1.0)) : R(0.0);
        real_t closest[3] = {
            ca[0] + u_seg * ab_v[0],
            ca[1] + u_seg * ab_v[1],
            ca[2] + u_seg * ab_v[2]
        };
        real_t d_v[3] = {nx_p - closest[0], ny_p - closest[1], nz_p - closest[2]};
        real_t d2 = dot3(d_v, d_v);
        if (d2 >= r_sum * r_sum) continue;

        real_t dist = r_sqrt(d2);
        real_t n[3];
        if (dist > EPS_PIVOT) {
            real_t inv_d = R(1.0) / dist;
            n[0] = d_v[0] * inv_d; n[1] = d_v[1] * inv_d; n[2] = d_v[2] * inv_d;
        } else {
            n[0] = R(0.0); n[1] = R(0.0); n[2] = R(-1.0);
        }
        real_t pen = r_sum - dist;
        real_t u = sc_u0[c] + u_seg * (sc_u1[c] - sc_u0[c]);
        real_t wa = R(1.0) - u;
        real_t wb = u;

        int ba_idx = e * N_b + oa;
        int bb_idx = e * N_b + ob;
        const real_t* bxa = body_x + ba_idx * 3;
        const real_t* bva = body_v + ba_idx * 6;
        const real_t* bxb = body_x + bb_idx * 3;
        const real_t* bvb = body_v + bb_idx * 6;
        real_t ma = body_m[ba_idx];
        real_t mb = body_m[bb_idx];

        real_t ra_c[3] = {nx_p - bxa[0], ny_p - bxa[1], nz_p - bxa[2]};
        real_t rb_c[3] = {nx_p - bxb[0], ny_p - bxb[1], nz_p - bxb[2]};
        real_t wra[3], wrb[3];
        cross3(bva + 3, ra_c, wra);
        cross3(bvb + 3, rb_c, wrb);
        real_t v_cp[3] = {
            wa * (bva[0] + wra[0]) + wb * (bvb[0] + wrb[0]),
            wa * (bva[1] + wra[1]) + wb * (bvb[1] + wrb[1]),
            wa * (bva[2] + wra[2]) + wb * (bvb[2] + wrb[2])
        };
        real_t v_rel[3] = {new_v[0] - v_cp[0], new_v[1] - v_cp[1], new_v[2] - v_cp[2]};
        real_t vn = dot3(v_rel, n);

        real_t inv_ma = (ma > EPS_SAFE && ma < R(1e12)) ? (R(1.0) / ma) : R(0.0);
        real_t inv_mb = (mb > EPS_SAFE && mb < R(1e12)) ? (R(1.0) / mb) : R(0.0);
        real_t m_eff = R(1.0) / (inv_pm + wa * wa * inv_ma + wb * wb * inv_mb);
        real_t v_bias = r_min(R(0.30) * pen / r_max(dt_sub, R(1e-9)), R(1.5));
        real_t dv_n = v_bias - vn;
        if (dv_n > R(0.0)) {
            real_t Jn = m_eff * dv_n;
            real_t vt[3] = {v_rel[0] - vn * n[0], v_rel[1] - vn * n[1], v_rel[2] - vn * n[2]};
            real_t vt_mag = norm3(vt);
            real_t J[3] = {Jn * n[0], Jn * n[1], Jn * n[2]};
            if (vt_mag > EPS_PIVOT && strip_mu > R(0.0)) {
                real_t Jt_mag = r_min(m_eff * vt_mag, strip_mu * Jn);
                real_t sc_t = Jt_mag / vt_mag;
                J[0] -= sc_t * vt[0];
                J[1] -= sc_t * vt[1];
                J[2] -= sc_t * vt[2];
            }
            real_t vn0 = new_v[0] + J[0] * inv_pm;
            real_t vn1 = new_v[1] + J[1] * inv_pm;
            real_t vn2 = new_v[2] + J[2] * inv_pm;
            real_t vn2_mag = vn0 * vn0 + vn1 * vn1 + vn2 * vn2;
            if (vn2_mag > v_cfl * v_cfl) {
                real_t sc = v_cfl / r_sqrt(vn2_mag);
                vn0 *= sc; vn1 *= sc; vn2 *= sc;
                J[0] = (vn0 - new_v[0]) * p_mass;
                J[1] = (vn1 - new_v[1]) * p_mass;
                J[2] = (vn2 - new_v[2]) * p_mass;
            }
            new_v[0] = vn0; new_v[1] = vn1; new_v[2] = vn2;
            touched = true;
            atomic_inc_counter(diag_counters, 6);
            if (body_wrench != nullptr) {
                real_t F_neg[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                real_t Fa[3] = {wa * F_neg[0], wa * F_neg[1], wa * F_neg[2]};
                real_t Fb[3] = {wb * F_neg[0], wb * F_neg[1], wb * F_neg[2]};
                real_t ta[3], tb[3];
                cross3(ra_c, Fa, ta);
                cross3(rb_c, Fb, tb);
                real_t* wda = body_wrench + ba_idx * 6;
                real_t* wdb = body_wrench + bb_idx * 6;
                atomic_add_real(wda + 0, Fa[0]); atomic_add_real(wda + 1, Fa[1]); atomic_add_real(wda + 2, Fa[2]);
                atomic_add_real(wda + 3, ta[0]); atomic_add_real(wda + 4, ta[1]); atomic_add_real(wda + 5, ta[2]);
                atomic_add_real(wdb + 0, Fb[0]); atomic_add_real(wdb + 1, Fb[1]); atomic_add_real(wdb + 2, Fb[2]);
                atomic_add_real(wdb + 3, tb[0]); atomic_add_real(wdb + 4, tb[1]); atomic_add_real(wdb + 5, tb[2]);
            }
        }
    }

    if (touched) {
        v[off3 + 0] = new_v[0];
        v[off3 + 1] = new_v[1];
        v[off3 + 2] = new_v[2];
    }
}

extern "C" __global__ void mpm_couple_particles_kernel(
    int B, int N, int N_b, int N_c, int N_box,
    real_t dt_imp, real_t dt_wrench,
    real_t p_mass, real_t p_rad,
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
    const real_t* __restrict__ box_p,
    const real_t* __restrict__ box_q,
    const real_t* __restrict__ box_h,
    const int* __restrict__ box_owner,
    int has_box_aniso,
    const real_t* __restrict__ box_aniso_mu,
    const real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ body_wrench
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int off = idx * 3;
    real_t inv_m = R(1.0) / r_max(p_mass, EPS_SAFE);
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
                px, pv, p_mass, p_rad,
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
                px, pv, p_mass, p_rad,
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

    for (int k = 0; k < N_box; ++k) {
        int owner = box_owner[k];
        if (owner < 0 || owner >= N_b) continue;
        int k_idx = e * N_box + k;
        int b_idx = e * N_b + owner;
        const real_t* bx = body_x + b_idx * 3;
        const real_t* bv = body_v + b_idx * 6;
        real_t mb = body_m[b_idx];
        real_t J[3], r_lev[3], push[3];
        const real_t* aniso_ptr = has_box_aniso ? (box_aniso_mu + k_idx * 3) : nullptr;
        if (eval_rigid_obb_aniso_contact_impulse(
                px, pv, p_mass, p_rad,
                bx, bv, bv + 3,
                box_p + k_idx * 3, box_q + k_idx * 4, box_h + k * 3, mb,
                dt_imp, mu, has_box_aniso, aniso_ptr,
                restitution, k_user, c_user, J, r_lev, push)) {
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
"""
    return preamble + body, sdf_vals


# ---------------------------------------------------------------------------
# GranularDemGpuSolver: Spatial-Hash DEM on NVRTC GPU
# ---------------------------------------------------------------------------
class GranularDemGpuSolver:
    """Batched NVRTC GPU 3D Spatial-Hash Discrete Element Method (DEM) solver.

    Supports ``N = 2k..32k+`` spherical granular particles per env with Hertz-Mindlin
    nonlinear contact, Coulomb sliding friction, rolling resistance, ``ComposableSDFWorld``
    boundaries, and exact Newton's 3rd law two-way rigid-body coupling.
    """

    BLOCK_THREADS: int = 256
    DIAG_COUNTER_NAMES: tuple[str, ...] = (
        'n_svd_clamped',
        'n_vc_clamped',
        'n_apex_return',
        'n_shear_return',
        'n_g2p_repelled',
        'n_g2p_impulse_applied',
        'n_strip_contacts',
    )

    def __init__(
        self,
        init_pos: torch.Tensor,
        world: ComposableSDFWorld | None = None,
        *,
        batch: int = 1,
        dt: float = 0.002,
        substeps: int = 8,
        radii: float | torch.Tensor = 0.008,
        density: float = 2500.0,
        youngs_modulus: float = 1.5e6,
        poisson_ratio: float = 0.30,
        restitution: float = 0.20,
        mu: float = 0.65,
        mu_roll: float = 0.28,
        mu_wall: float = 0.70,
        wall_youngs_modulus: float | None = None,
        linear_damp: float = 0.2,
        angular_damp: float = 0.5,
        max_speed: float = 25.0,
        sleep_v_thresh: float = 0.0,
        sleep_w_thresh: float = 0.0,
        sleep_a_thresh: float = 0.0,
        enable_sleep: bool = False,
        sleep_wake_v: float = 0.095,
        sleep_calm_ticks: int = 24,
        gravity: tuple[float, float, float] | None = None,
        quaternion_seed: int = 123,
        hash_interval: int = 1,
        use_rust_driver: bool = True,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype = torch.float32,
    ):
        if not is_gpu_nvrtc_available():
            raise RuntimeError('CUDA GPU + NVRTC runtime required for GranularDemGpuSolver')
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f'dtype must be float32 or float64, got {dtype}')

        self.device = torch.device(device)
        if self.device.type != 'cuda':
            self.device = torch.device('cuda')
        self.dtype = dtype
        self.batch = int(batch)
        if self.batch <= 0:
            raise ValueError(f'batch must be >= 1, got {self.batch}')
        self.dt = float(dt)
        self.substeps = max(1, int(substeps))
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

        if isinstance(radii, (int, float)):
            r_t = torch.full((self.N,), float(radii), device=self.device, dtype=self.dtype)
        else:
            r_t = torch.as_tensor(radii, device=self.device, dtype=self.dtype).reshape(-1)
            if r_t.numel() != self.N:
                raise ValueError(f'radii length {r_t.numel()} != N={self.N}')
        self.radii = r_t.contiguous()
        self.density = float(density)
        self.mass = ((4.0 / 3.0) * math.pi * (self.radii ** 3) * self.density).clamp_min(1e-9).contiguous()

        E = float(youngs_modulus)
        nu = float(poisson_ratio)
        e_rest = max(1e-4, min(0.9999, float(restitution)))
        ln_e = math.log(e_rest)
        self.E_star = E / (2.0 * (1.0 - nu * nu))
        self.G_star = E / (4.0 * (2.0 - nu) * (1.0 + nu))
        self.beta_e = ln_e / math.sqrt(ln_e * ln_e + math.pi * math.pi)
        E_wall = E if wall_youngs_modulus is None else float(wall_youngs_modulus)
        self.E_star_wall = E_wall / (1.0 - nu * nu)

        self.mu = float(mu)
        self.mu_roll = float(mu_roll)
        self.mu_wall = float(mu_wall)
        self.linear_damp = float(linear_damp)
        self.angular_damp = float(angular_damp)
        self.max_speed = float(max_speed)
        self.sleep_v_thresh = float(sleep_v_thresh)
        self.sleep_w_thresh = float(sleep_w_thresh)
        self.sleep_a_thresh = float(sleep_a_thresh)
        self.enable_sleep = bool(enable_sleep)
        self.sleep_wake_v = float(sleep_wake_v)
        self.sleep_calm_ticks = max(1, int(sleep_calm_ticks))

        self.hash_interval = max(1, int(hash_interval))
        r_max = float(self.radii.max().item()) if self.N > 0 else 0.01
        self._r_max = r_max
        cs_mult = 2.05 if self.hash_interval == 1 else (2.05 + 0.15 * min(self.hash_interval, 8))
        self.cell_size = max(cs_mult * r_max, 1e-5)
        self.inv_cell_size = 1.0 / self.cell_size
        self.M_buckets = min(262144, _next_pow2(max(1024, 4 * max(self.N, 1))))

        # Persistent batched state & spatial-hash buffers
        self.x = self._init_pos.clone().contiguous()
        self._sleep_ref_pos = self._init_pos.clone().contiguous()
        gen_q = torch.Generator(device='cpu').manual_seed(int(quaternion_seed))
        q_raw = torch.randn((self.N, 4), generator=gen_q, dtype=self.dtype)
        q_unit = (q_raw / torch.linalg.vector_norm(q_raw, dim=-1, keepdim=True).clamp_min(1e-9)).to(self.device)
        self._init_q = q_unit[None].expand(self.batch, self.N, 4).clone().contiguous()
        self.q = self._init_q.clone().contiguous()
        self.v = torch.zeros((self.batch, self.N, 3), device=self.device, dtype=self.dtype)
        self.omega = torch.zeros((self.batch, self.N, 3), device=self.device, dtype=self.dtype)
        self._f = torch.zeros((self.batch, self.N, 3), device=self.device, dtype=self.dtype)
        self._tau = torch.zeros((self.batch, self.N, 3), device=self.device, dtype=self.dtype)
        self._cell_head = torch.empty((self.batch, self.M_buckets), device=self.device, dtype=torch.int32)
        self._cell_next = torch.empty((self.batch, max(self.N, 1)), device=self.device, dtype=torch.int32)
        self._cell_coord = torch.empty((self.batch, max(self.N, 1), 3), device=self.device, dtype=torch.int32)
        self._awake = torch.ones((self.batch, max(self.N, 1)), device=self.device, dtype=torch.uint8)
        self._wake_next = torch.zeros((self.batch, max(self.N, 1)), device=self.device, dtype=torch.uint8)
        self._calm_steps = torch.zeros((self.batch, max(self.N, 1)), device=self.device, dtype=torch.int32)

        use_fp64 = self.dtype == torch.float64
        src, sdf_vals = _generate_dem_cuda_source(self.world, use_fp64)
        self._sdf_buf = torch.tensor(sdf_vals, device=self.device, dtype=self.dtype)
        self._mod = _compile_continuum_module(
            src,
            'fg_dem_v8',
            use_fp64=use_fp64,
            kernel_names=(
                'dem_clear_hash_kernel',
                'dem_insert_hash_kernel',
                'dem_forces_kernel',
                'dem_integrate_kernel',
                'dem_couple_bodies_kernel',
                'dem_strip_capsule_contact_kernel',
                'dem_smem_fused_kernel',
            ),
        )
        self._c_scalar = ctypes.c_double if use_fp64 else ctypes.c_float
        self._use_rust_driver = bool(use_rust_driver)
        self._rust_driver = None
        if self._use_rust_driver:
            self._init_rust_dem_driver(src, use_fp64)

    def _init_rust_dem_driver(self, src: str, use_fp64: bool) -> None:
        self._rust_driver = None
        try:
            from flexgraph.rust_core import RustDemGpuDriver, is_rust_terrain_gpu_available

            if is_rust_terrain_gpu_available():
                dev_ord = int(self.device.index or 0)
                self._rust_driver = RustDemGpuDriver(
                    src,
                    f'fg_dem_v8_{"f64" if use_fp64 else "f32"}',
                    is_fp64=use_fp64,
                    device_ordinal=dev_ord,
                )
        except Exception:
            self._rust_driver = None

    def update_world(self, world: ComposableSDFWorld) -> None:
        """Synchronize the GPU SDF buffer and compiled shader when ``world`` changes."""
        self.world = world
        use_fp64 = self.dtype == torch.float64
        src, sdf_vals = _generate_dem_cuda_source(self.world, use_fp64)
        self._sdf_buf = torch.tensor(sdf_vals, device=self.device, dtype=self.dtype)
        self._mod = _compile_continuum_module(
            src,
            'fg_dem_v8',
            use_fp64=use_fp64,
            kernel_names=(
                'dem_clear_hash_kernel',
                'dem_insert_hash_kernel',
                'dem_forces_kernel',
                'dem_integrate_kernel',
                'dem_couple_bodies_kernel',
                'dem_strip_capsule_contact_kernel',
                'dem_smem_fused_kernel',
            ),
        )
        if self._use_rust_driver:
            self._init_rust_dem_driver(src, use_fp64)

    def put_all_to_sleep(
        self,
        *,
        sleep_v: float = 0.012,
        sleep_w: float = 0.50,
        wake_v: float = 0.095,
        calm_ticks: int = 24,
    ) -> None:
        """Put a settled granular bed into contact-wake static sleep until impacted."""
        self.v.zero_()
        self.omega.zero_()
        self._f.zero_()
        self._tau.zero_()
        self._awake.zero_()
        self._wake_next.zero_()
        self._calm_steps.zero_()
        self._sleep_ref_pos.copy_(self.x)
        self.enable_sleep = True
        self.sleep_v_thresh = float(sleep_v)
        self.sleep_w_thresh = float(sleep_w)
        self.sleep_wake_v = float(wake_v)
        self.sleep_calm_ticks = max(1, int(calm_ticks))

    @property
    def particle_pos(self) -> torch.Tensor:
        """Live zero-copy granular grain positions ``[B, N, 3]`` for PBR rendering."""
        return self.x

    @property
    def surface_verts(self) -> torch.Tensor:
        return self.x

    @property
    def surface_faces(self) -> None:
        return None

    def reset(self) -> None:
        self.x.copy_(self._init_pos)
        self._sleep_ref_pos.copy_(self._init_pos)
        self.q.copy_(self._init_q)
        self.v.zero_()
        self.omega.zero_()
        self._f.zero_()
        self._tau.zero_()
        self._awake.fill_(1)
        self._wake_next.zero_()
        self._calm_steps.zero_()

    def reset_envs(self, env_mask: torch.Tensor | Sequence[bool] | None) -> None:
        """Zero-host-sync selective reset of environments where ``env_mask`` is True."""
        if env_mask is None:
            self.reset()
            return
        m = torch.as_tensor(env_mask, device=self.device, dtype=torch.bool).reshape(self.batch, 1, 1)
        m2 = m.squeeze(-1)
        self.x.copy_(torch.where(m, self._init_pos, self.x))
        self._sleep_ref_pos.copy_(torch.where(m, self._init_pos, self._sleep_ref_pos))
        self.q.copy_(torch.where(m, self._init_q, self.q))
        z = torch.zeros_like(self.v)
        self.v.copy_(torch.where(m, z, self.v))
        self.omega.copy_(torch.where(m, z, self.omega))
        self._awake.masked_fill_(m2, 1)
        self._wake_next.masked_fill_(m2, 0)
        self._calm_steps.masked_fill_(m2, 0)

    def _launch_couple(
        self,
        bx: torch.Tensor,
        bv: torch.Tensor,
        br: torch.Tensor,
        bm: torch.Tensor,
        N_b: int,
        N_c: int,
        ca: torch.Tensor | None,
        cb: torch.Tensor | None,
        cr: torch.Tensor | None,
        co: torch.Tensor | None,
        N_box: int,
        bp: torch.Tensor | None,
        bq: torch.Tensor | None,
        bh: torch.Tensor | None,
        bo: torch.Tensor | None,
        has_aniso: int,
        ba: torch.Tensor | None,
        dt_imp: float,
        dt_wrench: float,
        mu: float,
        restitution: float,
        k_user: float,
        c_user: float,
        wrench_out: torch.Tensor,
    ) -> None:
        total_n = self.batch * self.N
        if total_n == 0 or (N_b == 0 and N_c == 0 and N_box == 0):
            return
        cs = self._c_scalar
        blocks = (total_n + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        args = [
            ctypes.c_int(self.batch), ctypes.c_int(self.N),
            ctypes.c_int(N_b), ctypes.c_int(N_c), ctypes.c_int(N_box),
            cs(dt_imp), cs(dt_wrench),
            cs(mu), cs(restitution), cs(k_user), cs(c_user),
            _ptr(self.radii), _ptr(self.mass),
            _ptr(bx), _ptr(bv), _ptr(br), _ptr(bm),
            _ptr(ca), _ptr(cb), _ptr(cr), _ptr(co),
            _ptr(bp), _ptr(bq), _ptr(bh), _ptr(bo),
            ctypes.c_int(has_aniso), _ptr(ba),
            _ptr(self.x), _ptr(self.v), _ptr(self.omega), _ptr(wrench_out),
            _ptr(self._awake if self.enable_sleep else None),
        ]
        self._mod.launch('dem_couple_bodies_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)

    def _launch_strip_couple(
        self,
        bx: torch.Tensor,
        bv: torch.Tensor,
        bm: torch.Tensor,
        N_b: int,
        N_sc: int,
        sc_a: torch.Tensor | None,
        sc_b: torch.Tensor | None,
        sc_r: torch.Tensor | None,
        sc_oa: torch.Tensor | None,
        sc_ob: torch.Tensor | None,
        sc_u0: torch.Tensor | None,
        sc_u1: torch.Tensor | None,
        strip_aabb: torch.Tensor | None,
        dt_imp: float,
        dt_wrench: float,
        strip_mu: float,
        wrench_out: torch.Tensor,
    ) -> None:
        total_n = self.batch * self.N
        if total_n == 0 or N_sc <= 0 or sc_a is None or sc_b is None:
            return
        cs = self._c_scalar
        blocks = (total_n + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        args = [
            ctypes.c_int(self.batch), ctypes.c_int(self.N),
            cs(dt_imp), cs(dt_wrench),
            ctypes.c_int(N_b), ctypes.c_int(N_sc), cs(strip_mu),
            _ptr(self.radii), _ptr(self.mass),
            _ptr(bx), _ptr(bv), _ptr(bm),
            _ptr(sc_a), _ptr(sc_b), _ptr(sc_r), _ptr(sc_oa), _ptr(sc_ob),
            _ptr(sc_u0), _ptr(sc_u1), _ptr(strip_aabb),
            _ptr(self.x), _ptr(self.v), _ptr(self.omega), _ptr(wrench_out),
            _ptr(self._awake if self.enable_sleep else None),
        ]
        self._mod.launch('dem_strip_capsule_contact_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)

    def couple_rigid_bodies(
        self,
        body_x: torch.Tensor,
        body_v: torch.Tensor,
        body_radii: torch.Tensor,
        body_mass: torch.Tensor,
        *,
        dt: float | None = None,
        mu: float = 0.6,
        restitution: float = 0.0,
        k_contact: float | None = None,
        c_contact: float | None = None,
        capsules: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        boxes: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        box_aniso_mu: torch.Tensor | None = None,
        wrench_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact two-way rigid-body coupling returning wrenches ``[B, N_b, 6]``."""
        dt_use = float(self.dt if dt is None else dt)
        bx, bv, br, bm, N_b, N_c, ca, cb, cr, co = _prepare_body_inputs(
            self.batch, self.device, self.dtype, body_x, body_v, body_radii, body_mass, capsules
        )
        N_box, bp, bq, bh, bo = _prepare_box_inputs(self.batch, self.device, self.dtype, boxes)
        has_aniso, ba = _prepare_box_aniso_inputs(self.batch, self.device, self.dtype, N_box, box_aniso_mu)
        if wrench_out is not None:
            wrench_out.zero_()
            wrench = wrench_out
        else:
            wrench = torch.zeros((self.batch, N_b, 6), device=self.device, dtype=self.dtype)
        k_u = float(k_contact) if k_contact is not None else -1.0
        c_u = float(c_contact) if c_contact is not None else -1.0
        self._launch_couple(
            bx, bv, br, bm, N_b, N_c, ca, cb, cr, co, N_box, bp, bq, bh, bo, has_aniso, ba,
            dt_use, dt_use, float(mu), float(restitution), k_u, c_u, wrench,
        )
        return wrench

    def step_many(
        self,
        n_steps: int,
        dt: float | None = None,
        *,
        substeps: int | None = None,
        body_x: torch.Tensor | None = None,
        body_v: torch.Tensor | None = None,
        body_radii: torch.Tensor | None = None,
        body_mass: torch.Tensor | None = None,
        capsules: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        boxes: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        box_aniso_mu: torch.Tensor | None = None,
        strip_capsules: tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
        ] | None = None,
        strip_mu: float = 0.25,
        body_mu: float = 0.6,
        body_restitution: float = 0.0,
        body_k: float | None = None,
        body_c: float | None = None,
        wrench_out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Advance `n_steps` DEM frames via Rust CUDA Graph (or legacy fallback)."""
        n_steps_i = int(n_steps)
        if n_steps_i <= 0:
            return wrench_out
        if self._rust_driver is None:
            out = None
            w_acc = None
            for _ in range(n_steps_i):
                out = self.step(
                    dt=dt,
                    substeps=substeps,
                    body_x=body_x,
                    body_v=body_v,
                    body_radii=body_radii,
                    body_mass=body_mass,
                    capsules=capsules,
                    boxes=boxes,
                    box_aniso_mu=box_aniso_mu,
                    strip_capsules=strip_capsules,
                    strip_mu=strip_mu,
                    body_mu=body_mu,
                    body_restitution=body_restitution,
                    body_k=body_k,
                    body_c=body_c,
                    wrench_out=wrench_out,
                )
                if out is not None:
                    w_acc = out.clone() if w_acc is None else (w_acc + out)
            if w_acc is not None:
                w_acc.mul_(1.0 / float(n_steps_i))
                if wrench_out is not None:
                    wrench_out.copy_(w_acc)
                    return wrench_out
                return w_acc
            return out

        dt_tot = float(self.dt if dt is None else dt)
        if dt_tot <= 0.0:
            return None
        n_sub = max(1, int(self.substeps if substeps is None else substeps))
        dt_sub = dt_tot / float(n_sub)

        wrench: torch.Tensor | None = None
        N_b = N_c = N_box = has_aniso = N_sc = 0
        bx = bv = br = bm = ca = cb = cr = co = bp = bq = bh = bo = ba = None
        sc_a = sc_b = sc_r = sc_oa = sc_ob = sc_u0 = sc_u1 = strip_aabb = None
        if body_x is not None and body_v is not None and body_radii is not None and body_mass is not None:
            bx, bv, br, bm, N_b, N_c, ca, cb, cr, co = _prepare_body_inputs(
                self.batch, self.device, self.dtype, body_x, body_v, body_radii, body_mass, capsules
            )
            N_box, bp, bq, bh, bo = _prepare_box_inputs(self.batch, self.device, self.dtype, boxes)
            has_aniso, ba = _prepare_box_aniso_inputs(self.batch, self.device, self.dtype, N_box, box_aniso_mu)
            if strip_capsules is not None:
                raw_a, raw_b, raw_r, raw_oa, raw_ob, raw_u0, raw_u1 = strip_capsules
                sc_a = torch.as_tensor(raw_a, device=self.device, dtype=self.dtype)
                sc_b = torch.as_tensor(raw_b, device=self.device, dtype=self.dtype)
                if sc_a.ndim == 2:
                    sc_a = sc_a[None].expand(self.batch, -1, 3)
                if sc_b.ndim == 2:
                    sc_b = sc_b[None].expand(self.batch, -1, 3)
                sc_a = sc_a.contiguous()
                sc_b = sc_b.contiguous()
                N_sc = int(sc_a.shape[1])
                if N_sc > 0:
                    sc_r = torch.as_tensor(raw_r, device=self.device, dtype=self.dtype).reshape(N_sc).contiguous()
                    sc_oa = torch.as_tensor(raw_oa, device=self.device, dtype=torch.int32).reshape(N_sc).contiguous()
                    sc_ob = torch.as_tensor(raw_ob, device=self.device, dtype=torch.int32).reshape(N_sc).contiguous()
                    sc_u0 = torch.as_tensor(raw_u0, device=self.device, dtype=self.dtype).reshape(N_sc).contiguous()
                    sc_u1 = torch.as_tensor(raw_u1, device=self.device, dtype=self.dtype).reshape(N_sc).contiguous()
                    pad_s = sc_r.max() + 1.5 * self._r_max
                    s_lo = torch.minimum(sc_a, sc_b).amin(dim=1) - pad_s
                    s_hi = torch.maximum(sc_a, sc_b).amax(dim=1) + pad_s
                    strip_aabb = torch.cat((s_lo, s_hi), dim=-1).contiguous()
            if wrench_out is not None:
                wrench = wrench_out
            else:
                wrench = torch.zeros((self.batch, N_b, 6), device=self.device, dtype=self.dtype)

        if self.batch * self.N == 0:
            return wrench

        from flexgraph.rust_core import _FgDemGpuStepParams

        def _u64(t: torch.Tensor | None) -> int:
            return 0 if t is None else int(t.data_ptr())

        k_u = float(body_k) if body_k is not None else -1.0
        c_u = float(body_c) if body_c is not None else -1.0
        params = _FgDemGpuStepParams(
            batch=self.batch,
            n_particles=self.N,
            m_buckets=self.M_buckets,
            n_sub=n_sub,
            hash_interval=self.hash_interval,
            enable_sleep=1 if self.enable_sleep else 0,
            sleep_calm_ticks=self.sleep_calm_ticks,
            n_b=N_b,
            n_c=N_c,
            n_box=N_box,
            has_aniso=has_aniso,
            n_sc=N_sc,
            dt_sub=dt_sub,
            dt_wrench=dt_tot * float(n_steps_i),
            inv_cell_size=self.inv_cell_size,
            gx=self.gravity[0],
            gy=self.gravity[1],
            gz=self.gravity[2],
            e_star=self.E_star,
            g_star=self.G_star,
            beta_e=self.beta_e,
            mu_pp=self.mu,
            mu_roll=self.mu_roll,
            e_star_wall=self.E_star_wall,
            mu_wall=self.mu_wall,
            sleep_wake_v=self.sleep_wake_v,
            linear_damp=self.linear_damp,
            angular_damp=self.angular_damp,
            max_speed=self.max_speed,
            sleep_v=self.sleep_v_thresh,
            sleep_w=self.sleep_w_thresh,
            sleep_a=self.sleep_a_thresh,
            body_mu=float(body_mu),
            body_restitution=float(body_restitution),
            body_k=k_u,
            body_c=c_u,
            strip_mu=float(strip_mu),
            radii=_u64(self.radii),
            mass=_u64(self.mass),
            x=_u64(self.x),
            sleep_ref_x=_u64(self._sleep_ref_pos),
            v=_u64(self.v),
            omega=_u64(self.omega),
            q=_u64(self.q),
            f_buf=_u64(self._f),
            tau_buf=_u64(self._tau),
            cell_head=_u64(self._cell_head),
            cell_next=_u64(self._cell_next),
            cell_coord=_u64(self._cell_coord),
            awake=_u64(self._awake),
            wake_next=_u64(self._wake_next),
            calm_steps=_u64(self._calm_steps),
            sdf_buf=_u64(self._sdf_buf),
            body_x=_u64(bx),
            body_v=_u64(bv),
            body_r=_u64(br),
            body_m=_u64(bm),
            cap_a=_u64(ca),
            cap_b=_u64(cb),
            cap_r=_u64(cr),
            cap_owner=_u64(co),
            box_p=_u64(bp),
            box_q=_u64(bq),
            box_h=_u64(bh),
            box_owner=_u64(bo),
            box_aniso_mu=_u64(ba),
            sc_a=_u64(sc_a),
            sc_b=_u64(sc_b),
            sc_r=_u64(sc_r),
            sc_oa=_u64(sc_oa),
            sc_ob=_u64(sc_ob),
            sc_u0=_u64(sc_u0),
            sc_u1=_u64(sc_u1),
            strip_aabb=_u64(strip_aabb),
            body_wrench=_u64(wrench),
        )
        self._rust_driver.step_many(params, n_steps_i, device=self.device)
        return wrench

    def step(
        self,
        dt: float | None = None,
        *,
        substeps: int | None = None,
        body_x: torch.Tensor | None = None,
        body_v: torch.Tensor | None = None,
        body_radii: torch.Tensor | None = None,
        body_mass: torch.Tensor | None = None,
        capsules: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        boxes: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        box_aniso_mu: torch.Tensor | None = None,
        strip_capsules: tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
        ] | None = None,
        strip_mu: float = 0.25,
        body_mu: float = 0.6,
        body_restitution: float = 0.0,
        body_k: float | None = None,
        body_c: float | None = None,
        wrench_out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if self._rust_driver is not None:
            return self.step_many(
                1,
                dt=dt,
                substeps=substeps,
                body_x=body_x,
                body_v=body_v,
                body_radii=body_radii,
                body_mass=body_mass,
                capsules=capsules,
                boxes=boxes,
                box_aniso_mu=box_aniso_mu,
                strip_capsules=strip_capsules,
                strip_mu=strip_mu,
                body_mu=body_mu,
                body_restitution=body_restitution,
                body_k=body_k,
                body_c=body_c,
                wrench_out=wrench_out,
            )
        dt_tot = float(self.dt if dt is None else dt)
        if dt_tot <= 0.0:
            return None
        n_sub = max(1, int(self.substeps if substeps is None else substeps))
        dt_sub = dt_tot / float(n_sub)
        cs = self._c_scalar

        wrench: torch.Tensor | None = None
        body_pack = None
        box_pack = (0, None, None, None, None)
        aniso_pack = (0, None)
        N_sc = 0
        sc_a = sc_b = sc_r = sc_oa = sc_ob = sc_u0 = sc_u1 = strip_aabb = None
        if body_x is not None and body_v is not None and body_radii is not None and body_mass is not None:
            body_pack = _prepare_body_inputs(
                self.batch, self.device, self.dtype, body_x, body_v, body_radii, body_mass, capsules
            )
            box_pack = _prepare_box_inputs(self.batch, self.device, self.dtype, boxes)
            aniso_pack = _prepare_box_aniso_inputs(self.batch, self.device, self.dtype, box_pack[0], box_aniso_mu)
            if strip_capsules is not None:
                raw_a, raw_b, raw_r, raw_oa, raw_ob, raw_u0, raw_u1 = strip_capsules
                sc_a = torch.as_tensor(raw_a, device=self.device, dtype=self.dtype)
                sc_b = torch.as_tensor(raw_b, device=self.device, dtype=self.dtype)
                if sc_a.ndim == 2:
                    sc_a = sc_a[None].expand(self.batch, -1, 3)
                if sc_b.ndim == 2:
                    sc_b = sc_b[None].expand(self.batch, -1, 3)
                sc_a = sc_a.contiguous()
                sc_b = sc_b.contiguous()
                N_sc = int(sc_a.shape[1])
                if N_sc > 0:
                    sc_r = torch.as_tensor(raw_r, device=self.device, dtype=self.dtype).reshape(N_sc).contiguous()
                    sc_oa = torch.as_tensor(raw_oa, device=self.device, dtype=torch.int32).reshape(N_sc).contiguous()
                    sc_ob = torch.as_tensor(raw_ob, device=self.device, dtype=torch.int32).reshape(N_sc).contiguous()
                    sc_u0 = torch.as_tensor(raw_u0, device=self.device, dtype=self.dtype).reshape(N_sc).contiguous()
                    sc_u1 = torch.as_tensor(raw_u1, device=self.device, dtype=self.dtype).reshape(N_sc).contiguous()
                    r_max_st = self._r_max
                    pad_s = sc_r.max() + 1.5 * r_max_st
                    s_lo = torch.minimum(sc_a, sc_b).amin(dim=1) - pad_s
                    s_hi = torch.maximum(sc_a, sc_b).amax(dim=1) + pad_s
                    strip_aabb = torch.cat((s_lo, s_hi), dim=-1).contiguous()
            if wrench_out is not None:
                wrench_out.zero_()
                wrench = wrench_out
            else:
                wrench = torch.zeros((self.batch, body_pack[4], 6), device=self.device, dtype=self.dtype)

        total_n = self.batch * self.N
        total_b = self.batch * self.M_buckets
        if total_n == 0:
            return wrench

        p_blocks = (total_n + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        h_blocks = (total_b + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        k_u = float(body_k) if body_k is not None else -1.0
        c_u = float(body_c) if body_c is not None else -1.0

        en_sleep_int = 1 if self.enable_sleep else 0
        for _ in range(n_sub):
            if self.enable_sleep:
                self._wake_next.zero_()
            self._mod.launch(
                'dem_clear_hash_kernel',
                (h_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                [ctypes.c_int(total_b), _ptr(self._cell_head)],
            )
            self._mod.launch(
                'dem_insert_hash_kernel',
                (p_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                [
                    ctypes.c_int(self.batch), ctypes.c_int(self.N), ctypes.c_int(self.M_buckets),
                    cs(self.inv_cell_size), _ptr(self.x),
                    _ptr(self._cell_head), _ptr(self._cell_next), _ptr(self._cell_coord),
                ],
            )
            self._mod.launch(
                'dem_forces_kernel',
                (p_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                [
                    ctypes.c_int(self.batch), ctypes.c_int(self.N), ctypes.c_int(self.M_buckets),
                    cs(dt_sub),
                    cs(self.gravity[0]), cs(self.gravity[1]), cs(self.gravity[2]),
                    cs(self.E_star), cs(self.G_star), cs(self.beta_e),
                    cs(self.mu), cs(self.mu_roll),
                    cs(self.E_star_wall), cs(self.mu_wall),
                    ctypes.c_int(en_sleep_int), cs(self.sleep_wake_v),
                    _ptr(self._awake), _ptr(self._wake_next),
                    _ptr(self.radii), _ptr(self.mass),
                    _ptr(self.x), _ptr(self._sleep_ref_pos), _ptr(self.v), _ptr(self.omega),
                    _ptr(self._cell_head), _ptr(self._cell_next), _ptr(self._cell_coord),
                    _ptr(self._sdf_buf), _ptr(self._f), _ptr(self._tau),
                ],
            )
            self._mod.launch(
                'dem_integrate_kernel',
                (p_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                [
                    ctypes.c_int(self.batch), ctypes.c_int(self.N),
                    cs(dt_sub), cs(self.linear_damp), cs(self.angular_damp), cs(self.max_speed),
                    cs(self.sleep_v_thresh), cs(self.sleep_w_thresh), cs(self.sleep_a_thresh),
                    ctypes.c_int(en_sleep_int), ctypes.c_int(self.sleep_calm_ticks),
                    _ptr(self._awake), _ptr(self._wake_next), _ptr(self._calm_steps),
                    _ptr(self.radii), _ptr(self.mass),
                    _ptr(self._f), _ptr(self._tau),
                    _ptr(self.x), _ptr(self.v), _ptr(self.omega), _ptr(self.q),
                ],
            )
            if body_pack is not None and wrench is not None:
                bx, bv, br, bm, N_b, N_c, ca, cb, cr, co = body_pack
                N_box, bp, bq, bh, bo = box_pack
                has_aniso, ba = aniso_pack
                self._launch_couple(
                    bx, bv, br, bm, N_b, N_c, ca, cb, cr, co, N_box, bp, bq, bh, bo, has_aniso, ba,
                    dt_sub, dt_tot, float(body_mu), float(body_restitution), k_u, c_u, wrench,
                )
                if N_sc > 0:
                    self._launch_strip_couple(
                        bx, bv, bm, N_b, N_sc, sc_a, sc_b, sc_r, sc_oa, sc_ob, sc_u0, sc_u1, strip_aabb,
                        dt_sub, dt_tot, float(strip_mu), wrench,
                    )

        return wrench

    def linear_momentum(self) -> torch.Tensor:
        return (self.mass[None, :, None] * self.v).sum(dim=1)

    def check_finite(self) -> bool:
        return bool(
            torch.isfinite(self.x).all().item()
            and torch.isfinite(self.v).all().item()
            and torch.isfinite(self.omega).all().item()
            and torch.isfinite(self.q).all().item()
        )


# ---------------------------------------------------------------------------
# MlsMpmSoilGpuSolver: 3D MLS-MPM with Drucker-Prager Sand/Soil Plasticity
# ---------------------------------------------------------------------------
class MlsMpmSoilGpuSolver:
    """Batched NVRTC GPU 3D MLS-MPM solver supporting multi-material constitutive models.

    Implements P2G (with GPU 3x3 Jacobi SVD + constitutive return mapping) ->
    Grid Gravity/SDF/Two-Way Coupling -> G2P on ``sm_120`` NVRTC.
    Supports ``'drucker_prager'`` (default soil/sand), ``'snow'`` (Stomakhin 2013),
    ``'von_mises'`` (J2 metal/clay), ``'fluid'`` (weakly-compressible Tait EOS),
    and ``'corotated'`` (fixed-corotated hyperelastic).
    Note: ``cohesion`` is Hencky volumetric log-strain ``c_eps = c_Pa * cot(phi) / K``;
    alternatively pass ``cohesion_pa`` in Pascals directly.
    """

    BLOCK_THREADS: int = 256
    DIAG_COUNTER_NAMES: tuple[str, ...] = (
        'n_svd_clamped',
        'n_vc_clamped',
        'n_apex_return',
        'n_shear_return',
        'n_g2p_repelled',
        'n_g2p_impulse_applied',
        'n_strip_contacts',
    )

    def __init__(
        self,
        init_pos: torch.Tensor,
        world: ComposableSDFWorld | None = None,
        *,
        batch: int = 1,
        dt: float = 0.002,
        substeps: int = 10,
        grid_origin: tuple[float, float, float] = (-0.40, -0.40, -0.06),
        grid_dims: tuple[int, int, int] = (48, 48, 24),
        dx: float = 0.018,
        density: float = 1600.0,
        youngs_modulus: float = 2.5e5,
        poisson_ratio: float = 0.30,
        friction_angle_deg: float = 34.0,
        cohesion: float = 0.0,
        cohesion_pa: float | None = None,
        material: str = 'drucker_prager',
        snow_theta_c: float = 2.5e-2,
        snow_theta_s: float = 7.5e-3,
        snow_hardening: float = 10.0,
        yield_stress_pa: float = 2500.0,
        fluid_bulk: float = 20000.0,
        fluid_gamma: float = 7.0,
        fluid_visc: float = 0.05,
        particles_per_cell: float = 8.0,
        sdf_mu: float = 0.65,
        sdf_margin: float = 0.0,
        grid_damp: float = 0.2,
        enable_domain_walls: bool = True,
        gravity: tuple[float, float, float] | None = None,
        quaternion_seed: int = 123,
        use_rust_driver: bool = True,
        use_g2p2g: bool = True,
        use_sparse_grid: bool = True,
        spatial_sort: bool = False,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype = torch.float32,
    ):
        if not is_gpu_nvrtc_available():
            raise RuntimeError('CUDA GPU + NVRTC runtime required for MlsMpmSoilGpuSolver')
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f'dtype must be float32 or float64, got {dtype}')
        if not (-0.99 < float(poisson_ratio) < 0.499):
            raise ValueError(f'poisson_ratio must lie in (-0.99, 0.499), got {poisson_ratio}')
        mat_key = str(material).strip().lower()
        if mat_key not in _MPM_MATERIAL_MODES:
            raise ValueError(
                f'Unknown MPM material {material!r}; expected one of {tuple(_MPM_MATERIAL_MODES)}'
            )
        if not (0.0 <= float(snow_theta_c) < 0.99):
            raise ValueError(f'snow_theta_c must lie in [0.0, 0.99), got {snow_theta_c}')
        if float(snow_theta_s) < 0.0:
            raise ValueError(f'snow_theta_s must be >= 0, got {snow_theta_s}')
        if float(yield_stress_pa) < 0.0:
            raise ValueError(f'yield_stress_pa must be >= 0, got {yield_stress_pa}')
        if float(fluid_bulk) < 0.0 or float(fluid_gamma) <= 0.0 or float(fluid_visc) < 0.0:
            raise ValueError('fluid_bulk >= 0, fluid_gamma > 0, fluid_visc >= 0 required')

        self.material = mat_key
        self.mat_mode = _MPM_MATERIAL_MODES[mat_key]
        self.snow_theta_c = float(snow_theta_c)
        self.snow_theta_s = float(snow_theta_s)
        self.snow_hardening = float(snow_hardening)
        self.yield_stress_pa = float(yield_stress_pa)
        self.fluid_bulk = float(fluid_bulk)
        self.fluid_gamma = float(fluid_gamma)
        self.fluid_visc = float(fluid_visc)

        self.device = torch.device(device)
        if self.device.type != 'cuda':
            self.device = torch.device('cuda')
        self.dtype = dtype
        self.batch = int(batch)
        if self.batch <= 0:
            raise ValueError(f'batch must be >= 1, got {self.batch}')
        self.dt = float(dt)
        self.substeps = max(1, int(substeps))
        self.world = world if world is not None else ComposableSDFWorld(primitives=[HeightFieldSDF()])
        self.gravity = tuple(float(g) for g in (gravity if gravity is not None else self.world.gravity_m_s2))

        self.grid_origin = tuple(float(v) for v in grid_origin)
        self.nx, self.ny, self.nz = int(grid_dims[0]), int(grid_dims[1]), int(grid_dims[2])
        if self.nx < 6 or self.ny < 6 or self.nz < 6:
            raise ValueError(f'grid_dims must be >= 6 per axis, got {grid_dims}')
        self.G = self.nx * self.ny * self.nz
        self.dx = float(dx)
        self.inv_dx = 1.0 / self.dx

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

        self.density = float(density)
        self.p_vol0 = (self.dx ** 3) / max(float(particles_per_cell), 1e-6)
        self.p_mass = self.density * self.p_vol0
        self.p_radius = 0.5 * (self.p_vol0 ** (1.0 / 3.0))

        E = float(youngs_modulus)
        nu = float(poisson_ratio)
        self.mu = E / (2.0 * (1.0 + nu))
        self.lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        self.friction_angle_deg = float(friction_angle_deg)
        sin_phi = math.sin(math.radians(self.friction_angle_deg))
        self.alpha_dp = math.sqrt(2.0 / 3.0) * (2.0 * sin_phi) / (3.0 - sin_phi)
        self.cohesion = (
            cohesion_pa_to_hencky(cohesion_pa, E, nu, self.friction_angle_deg)
            if cohesion_pa is not None
            else float(cohesion)
        )

        self.sdf_mu = float(sdf_mu)
        self.sdf_margin = float(sdf_margin)
        self.grid_damp = float(grid_damp)
        self.enable_domain_walls = bool(enable_domain_walls)

        # Persistent particle & grid tensors
        self.x = self._init_pos.clone().contiguous()
        self.v = torch.zeros((self.batch, self.N, 3), device=self.device, dtype=self.dtype)
        self.C = torch.zeros((self.batch, self.N, 9), device=self.device, dtype=self.dtype)
        eye9 = torch.eye(3, device=self.device, dtype=self.dtype).reshape(1, 1, 9)
        self.F = eye9.expand(self.batch, self.N, 9).clone().contiguous()
        self.vc = torch.zeros((self.batch, self.N), device=self.device, dtype=self.dtype)
        self._grid_m = torch.zeros((self.batch, self.G), device=self.device, dtype=self.dtype)
        self._grid_v = torch.zeros((self.batch, self.G, 3), device=self.device, dtype=self.dtype)
        self.use_g2p2g = bool(use_g2p2g) and self.N > 0
        self.use_sparse_grid = bool(use_sparse_grid) and bool(use_rust_driver) and self.N > 0
        if self.use_g2p2g:
            self._grid_m_b: torch.Tensor | None = torch.zeros((self.batch, self.G), device=self.device, dtype=self.dtype)
            self._grid_v_b: torch.Tensor | None = torch.zeros((self.batch, self.G, 3), device=self.device, dtype=self.dtype)
        else:
            self._grid_m_b = None
            self._grid_v_b = None
        if self.use_sparse_grid:
            self._grid_mv_a: torch.Tensor | None = torch.zeros((self.batch, self.G, 4), device=self.device, dtype=self.dtype)
            self._grid_mv_b: torch.Tensor | None = torch.zeros((self.batch, self.G, 4), device=self.device, dtype=self.dtype)
            self._active_cells_a: torch.Tensor | None = torch.zeros((self.batch, self.G), device=self.device, dtype=torch.int32)
            self._active_cells_b: torch.Tensor | None = torch.zeros((self.batch, self.G), device=self.device, dtype=torch.int32)
            self._active_count_a: torch.Tensor | None = torch.zeros((self.batch,), device=self.device, dtype=torch.int32)
            self._active_count_b: torch.Tensor | None = torch.zeros((self.batch,), device=self.device, dtype=torch.int32)
        else:
            self._grid_mv_a = None
            self._grid_mv_b = None
            self._active_cells_a = None
            self._active_cells_b = None
            self._active_count_a = None
            self._active_count_b = None
        self.diag_counters = torch.zeros((len(self.DIAG_COUNTER_NAMES),), device=self.device, dtype=torch.int32)

        if spatial_sort and self.N > 0:
            self.sort_particles_spatial()

        use_fp64 = self.dtype == torch.float64
        src, sdf_vals = _generate_mpm_cuda_source(
            self.world,
            use_fp64,
            mat_mode=self.mat_mode,
            snow_theta_c=self.snow_theta_c,
            snow_theta_s=self.snow_theta_s,
            snow_hardening=self.snow_hardening,
            yield_stress_pa=self.yield_stress_pa,
            fluid_bulk=self.fluid_bulk,
            fluid_gamma=self.fluid_gamma,
            fluid_visc=self.fluid_visc,
        )
        self._sdf_buf = torch.tensor(sdf_vals, device=self.device, dtype=self.dtype)
        mod_prefix = f'fg_mpm_multi_v12_m{self.mat_mode}'
        self._mod = _compile_continuum_module(
            src,
            mod_prefix,
            use_fp64=use_fp64,
            kernel_names=(
                'mpm_clear_grid_kernel',
                'mpm_p2g_kernel',
                'mpm_grid_update_kernel',
                'mpm_g2p_kernel',
                'mpm_g2p2g_kernel',
                'mpm_p2g_sparse_kernel',
                'mpm_g2p2g_sparse_kernel',
                'mpm_grid_update_and_clear_prev_kernel',
                'mpm_g2p_sparse_kernel',
                'mpm_tall_wheel_contact_kernel',
                'mpm_strip_capsule_contact_kernel',
                'mpm_couple_particles_kernel',
            ),
        )
        self._c_scalar = ctypes.c_double if use_fp64 else ctypes.c_float
        self._use_rust_driver = bool(use_rust_driver)
        self._rust_driver = None
        if self._use_rust_driver:
            try:
                from flexgraph.rust_core import RustMpmGpuDriver, is_rust_terrain_gpu_available

                if is_rust_terrain_gpu_available():
                    dev_ord = int(self.device.index or 0)
                    self._rust_driver = RustMpmGpuDriver(
                        src,
                        f'{mod_prefix}_{"f64" if use_fp64 else "f32"}',
                        is_fp64=use_fp64,
                        device_ordinal=dev_ord,
                    )
            except Exception:
                self._rust_driver = None

    @property
    def Jp(self) -> torch.Tensor:
        """Plastic volume determinant ``J_p = exp(vc)`` ``[B, N]`` (1.0 at rest)."""
        return torch.exp(self.vc)

    @property
    def particle_pos(self) -> torch.Tensor:
        """Live zero-copy MPM sand/soil particle positions ``[B, N, 3]`` for PBR rendering."""
        return self.x

    @property
    def surface_verts(self) -> torch.Tensor:
        return self.x

    @property
    def surface_faces(self) -> None:
        return None

    def reset(self) -> None:
        self.x.copy_(self._init_pos)
        self.v.zero_()
        self.C.zero_()
        eye9 = torch.eye(3, device=self.device, dtype=self.dtype).reshape(1, 1, 9)
        self.F.copy_(eye9.expand(self.batch, self.N, 9))
        self.vc.zero_()
        self._grid_m.zero_()
        self._grid_v.zero_()
        if self._grid_m_b is not None:
            self._grid_m_b.zero_()
        if self._grid_v_b is not None:
            self._grid_v_b.zero_()
        if self._grid_mv_a is not None:
            self._grid_mv_a.zero_()
        if self._grid_mv_b is not None:
            self._grid_mv_b.zero_()
        if self._active_count_a is not None:
            self._active_count_a.zero_()
        if self._active_count_b is not None:
            self._active_count_b.zero_()
        self.diag_counters.zero_()

    def sort_particles_spatial(self) -> None:
        """Opt-in 4x4x4 tile spatial reorder on GPU to improve P2G/G2P L2 locality.

        Copies reordered arrays back in-place so CUDA Graph device pointers remain valid.
        """
        if self.N <= 1:
            return
        ox, oy, oz = self.grid_origin
        tx = torch.floor((self.x[..., 0] - ox) * self.inv_dx).clamp(0, max(self.nx - 1, 0)).to(torch.int64) >> 2
        ty = torch.floor((self.x[..., 1] - oy) * self.inv_dx).clamp(0, max(self.ny - 1, 0)).to(torch.int64) >> 2
        tz = torch.floor((self.x[..., 2] - oz) * self.inv_dx).clamp(0, max(self.nz - 1, 0)).to(torch.int64) >> 2
        ny_t = max((self.ny + 3) >> 2, 1)
        nz_t = max((self.nz + 3) >> 2, 1)
        keys = (tx * ny_t + ty) * nz_t + tz
        order = torch.argsort(keys, dim=1)
        idx3 = order.unsqueeze(-1).expand(-1, -1, 3)
        idx9 = order.unsqueeze(-1).expand(-1, -1, 9)
        self.x.copy_(torch.gather(self.x, 1, idx3))
        self.v.copy_(torch.gather(self.v, 1, idx3))
        self.C.copy_(torch.gather(self.C, 1, idx9))
        self.F.copy_(torch.gather(self.F, 1, idx9))
        self.vc.copy_(torch.gather(self.vc, 1, order))

    def reset_diagnostics(self) -> None:
        """Zero GPU diagnostic counters without modifying simulation state (zero host sync)."""
        self.diag_counters.zero_()

    def get_diagnostics(self) -> dict[str, int]:
        """Read GPU diagnostic counters ``[6]`` as a plain Python ``dict[str, int]``."""
        vals = self.diag_counters.detach().to(device='cpu', dtype=torch.int64).tolist()
        return {name: int(vals[i]) & 0xFFFFFFFF for i, name in enumerate(self.DIAG_COUNTER_NAMES)}

    def shift_grid_origin(self, delta_xyz: tuple[float, float, float]) -> tuple[float, float, float]:
        """Shift Eulerian background grid origin by ``delta_xyz`` on identical physical particle positions."""
        if len(delta_xyz) != 3:
            raise ValueError(f'delta_xyz must have 3 elements, got {len(delta_xyz)}')
        ox, oy, oz = self.grid_origin
        self.grid_origin = (ox + float(delta_xyz[0]), oy + float(delta_xyz[1]), oz + float(delta_xyz[2]))
        self._grid_m.zero_()
        self._grid_v.zero_()
        if self._grid_m_b is not None:
            self._grid_m_b.zero_()
        if self._grid_v_b is not None:
            self._grid_v_b.zero_()
        if self._grid_mv_a is not None:
            self._grid_mv_a.zero_()
        if self._grid_mv_b is not None:
            self._grid_mv_b.zero_()
        if self._active_count_a is not None:
            self._active_count_a.zero_()
        if self._active_count_b is not None:
            self._active_count_b.zero_()
        if self._rust_driver is not None:
            self._rust_driver.invalidate_graph()
        return self.grid_origin

    def reset_envs(self, env_mask: torch.Tensor | Sequence[bool] | None) -> None:
        """Zero-host-sync selective reset of environments where ``env_mask`` is True."""
        if env_mask is None:
            self.reset()
            return
        m = torch.as_tensor(env_mask, device=self.device, dtype=torch.bool).reshape(self.batch, 1, 1)
        m2 = m.squeeze(-1)
        self.x.copy_(torch.where(m, self._init_pos, self.x))
        self.v.copy_(torch.where(m, torch.zeros_like(self.v), self.v))
        self.C.copy_(torch.where(m, torch.zeros_like(self.C), self.C))
        eye9 = torch.eye(3, device=self.device, dtype=self.dtype).reshape(1, 1, 9).expand(self.batch, self.N, 9)
        self.F.copy_(torch.where(m, eye9, self.F))
        self.vc.copy_(torch.where(m2, torch.zeros_like(self.vc), self.vc))

    def compute_heightfield(
        self,
        *,
        nx: int = 48,
        ny: int = 24,
        x_range: tuple[float, float] | None = None,
        y_range: tuple[float, float] | None = None,
        fill_value: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute live GPU 2D surface heightfield ``[B, nx, ny]`` from MPM particles (zero host sync).

        Returns ``(height [B, nx, ny], x_centers [nx], y_centers [ny])``.
        """
        nx_i, ny_i = max(1, int(nx)), max(1, int(ny))
        if x_range is None:
            x0 = self.grid_origin[0] + 2.0 * self.dx
            x1 = self.grid_origin[0] + (self.nx - 2.0) * self.dx
        else:
            x0, x1 = float(x_range[0]), float(x_range[1])
        if y_range is None:
            y0 = self.grid_origin[1] + 2.0 * self.dx
            y1 = self.grid_origin[1] + (self.ny - 2.0) * self.dx
        else:
            y0, y1 = float(y_range[0]), float(y_range[1])
        fill_v = float(self.grid_origin[2]) if fill_value is None else float(fill_value)

        px = self.x[..., 0]
        py = self.x[..., 1]
        pz = self.x[..., 2]
        in_bounds = (px >= x0) & (px < x1) & (py >= y0) & (py < y1)
        ix = torch.floor((px - x0) / max(x1 - x0, 1e-9) * nx_i).long().clamp(0, nx_i - 1)
        iy = torch.floor((py - y0) / max(y1 - y0, 1e-9) * ny_i).long().clamp(0, ny_i - 1)
        flat_idx = ix * ny_i + iy
        vals = torch.where(in_bounds, pz, torch.full_like(pz, fill_v))
        hf = torch.full((self.batch, nx_i * ny_i), fill_v, device=self.device, dtype=self.dtype)
        hf.scatter_reduce_(1, flat_idx, vals, reduce='amax', include_self=True)

        dx_h = (x1 - x0) / float(nx_i)
        dy_h = (y1 - y0) / float(ny_i)
        xs = torch.linspace(x0 + 0.5 * dx_h, x1 - 0.5 * dx_h, nx_i, device=self.device, dtype=self.dtype)
        ys = torch.linspace(y0 + 0.5 * dy_h, y1 - 0.5 * dy_h, ny_i, device=self.device, dtype=self.dtype)
        return hf.reshape(self.batch, nx_i, ny_i), xs, ys

    def couple_rigid_bodies(
        self,
        body_x: torch.Tensor,
        body_v: torch.Tensor,
        body_radii: torch.Tensor,
        body_mass: torch.Tensor,
        *,
        dt: float | None = None,
        mu: float = 0.6,
        restitution: float = 0.0,
        k_contact: float | None = None,
        c_contact: float | None = None,
        capsules: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        boxes: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        box_aniso_mu: torch.Tensor | None = None,
        wrench_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact Newton's 3rd law particle-level rigid-body coupling returning ``[B, N_b, 6]``.

        Args:
            box_aniso_mu: Optional per-OBB directional Coulomb friction ``[M, 3]`` or ``[B, M, 3]``
                as ``(mu_fwd_x, mu_rev_x, mu_lat_y)`` in each OBB's local frame (local ``-X`` is
                forward rolling travel; local ``+X`` is backward locked-ratchet direction).
        """
        dt_use = float(self.dt if dt is None else dt)
        bx, bv, br, bm, N_b, N_c, ca, cb, cr, co = _prepare_body_inputs(
            self.batch, self.device, self.dtype, body_x, body_v, body_radii, body_mass, capsules
        )
        N_box, bp, bq, bh, bo = _prepare_box_inputs(self.batch, self.device, self.dtype, boxes)
        has_aniso, ba = _prepare_box_aniso_inputs(self.batch, self.device, self.dtype, N_box, box_aniso_mu)
        if wrench_out is not None:
            wrench_out.zero_()
            wrench = wrench_out
        else:
            wrench = torch.zeros((self.batch, N_b, 6), device=self.device, dtype=self.dtype)
        total_n = self.batch * self.N
        if total_n == 0 or (N_b == 0 and N_c == 0 and N_box == 0):
            return wrench
        cs = self._c_scalar
        blocks = (total_n + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        k_u = float(k_contact) if k_contact is not None else -1.0
        c_u = float(c_contact) if c_contact is not None else -1.0
        args = [
            ctypes.c_int(self.batch), ctypes.c_int(self.N),
            ctypes.c_int(N_b), ctypes.c_int(N_c), ctypes.c_int(N_box),
            cs(dt_use), cs(dt_use),
            cs(self.p_mass), cs(self.p_radius),
            cs(mu), cs(restitution), cs(k_u), cs(c_u),
            _ptr(bx), _ptr(bv), _ptr(br), _ptr(bm),
            _ptr(ca), _ptr(cb), _ptr(cr), _ptr(co),
            _ptr(bp), _ptr(bq), _ptr(bh), _ptr(bo),
            ctypes.c_int(has_aniso), _ptr(ba),
            _ptr(self.x), _ptr(self.v), _ptr(wrench),
        ]
        self._mod.launch('mpm_couple_particles_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1), args)
        return wrench

    def step_many(
        self,
        n_steps: int,
        dt: float | None = None,
        *,
        substeps: int | None = None,
        body_x: torch.Tensor | None = None,
        body_v: torch.Tensor | None = None,
        body_radii: torch.Tensor | None = None,
        body_mass: torch.Tensor | None = None,
        capsules: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        boxes: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        box_aniso_mu: torch.Tensor | None = None,
        strip_capsules: tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
        ] | None = None,
        strip_mu: float = 0.25,
        body_mu: float = 0.6,
        body_restitution: float = 0.0,
        body_k: float | None = None,
        body_c: float | None = None,
        wrench_out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Advance `n_steps` MLS-MPM frames via Rust ping-pong G2P2G CUDA Graph (or legacy fallback)."""
        n_steps_i = int(n_steps)
        if n_steps_i <= 0:
            return wrench_out
        if self._rust_driver is None:
            out = None
            w_acc = None
            for _ in range(n_steps_i):
                out = self.step(
                    dt=dt,
                    substeps=substeps,
                    body_x=body_x,
                    body_v=body_v,
                    body_radii=body_radii,
                    body_mass=body_mass,
                    capsules=capsules,
                    boxes=boxes,
                    box_aniso_mu=box_aniso_mu,
                    strip_capsules=strip_capsules,
                    strip_mu=strip_mu,
                    body_mu=body_mu,
                    body_restitution=body_restitution,
                    body_k=body_k,
                    body_c=body_c,
                    wrench_out=wrench_out,
                )
                if out is not None:
                    w_acc = out.clone() if w_acc is None else (w_acc + out)
            if w_acc is not None:
                w_acc.mul_(1.0 / float(n_steps_i))
                if wrench_out is not None:
                    wrench_out.copy_(w_acc)
                    return wrench_out
                return w_acc
            return out

        dt_tot = float(self.dt if dt is None else dt)
        if dt_tot <= 0.0:
            return None
        n_sub = max(1, int(self.substeps if substeps is None else substeps))
        dt_sub = dt_tot / float(n_sub)

        wrench: torch.Tensor | None = None
        N_b = N_c = N_box = has_aniso = N_sc = 0
        bx = bv = br = bm = ca = cb = cr = co = bp = bq = bh = bo = ba = None
        box_aabb = strip_aabb = None
        sc_a = sc_b = sc_r = sc_oa = sc_ob = sc_u0 = sc_u1 = None
        if body_x is not None and body_v is not None and body_radii is not None and body_mass is not None:
            bx, bv, br, bm, N_b, N_c, ca, cb, cr, co = _prepare_body_inputs(
                self.batch, self.device, self.dtype, body_x, body_v, body_radii, body_mass, capsules
            )
            N_box, bp, bq, bh, bo = _prepare_box_inputs(self.batch, self.device, self.dtype, boxes)
            has_aniso, ba = _prepare_box_aniso_inputs(self.batch, self.device, self.dtype, N_box, box_aniso_mu)
            if has_aniso and N_box > 0 and bp is not None and bh is not None:
                pad_b = bh.sum(dim=-1).max() + 0.35 * self.dx
                b_lo = bp.amin(dim=1) - pad_b
                b_hi = bp.amax(dim=1) + pad_b
                box_aabb = torch.cat((b_lo, b_hi), dim=-1).contiguous()
            if strip_capsules is not None:
                raw_a, raw_b, raw_r, raw_oa, raw_ob, raw_u0, raw_u1 = strip_capsules
                sc_a = torch.as_tensor(raw_a, device=self.device, dtype=self.dtype)
                sc_b = torch.as_tensor(raw_b, device=self.device, dtype=self.dtype)
                if sc_a.ndim == 2:
                    sc_a = sc_a[None].expand(self.batch, -1, 3)
                if sc_b.ndim == 2:
                    sc_b = sc_b[None].expand(self.batch, -1, 3)
                sc_a = sc_a.contiguous()
                sc_b = sc_b.contiguous()
                N_sc = int(sc_a.shape[1])
                if N_sc > 0:
                    sc_r = torch.as_tensor(raw_r, device=self.device, dtype=self.dtype).reshape(N_sc).contiguous()
                    sc_oa = torch.as_tensor(raw_oa, device=self.device, dtype=torch.int32).reshape(N_sc).contiguous()
                    sc_ob = torch.as_tensor(raw_ob, device=self.device, dtype=torch.int32).reshape(N_sc).contiguous()
                    sc_u0 = torch.as_tensor(raw_u0, device=self.device, dtype=self.dtype).reshape(N_sc).contiguous()
                    sc_u1 = torch.as_tensor(raw_u1, device=self.device, dtype=self.dtype).reshape(N_sc).contiguous()
                    pad_s = sc_r.max() + 0.30 * self.dx
                    s_lo = torch.minimum(sc_a, sc_b).amin(dim=1) - pad_s
                    s_hi = torch.maximum(sc_a, sc_b).amax(dim=1) + pad_s
                    strip_aabb = torch.cat((s_lo, s_hi), dim=-1).contiguous()
            if wrench_out is not None:
                wrench = wrench_out
            else:
                wrench = torch.zeros((self.batch, N_b, 6), device=self.device, dtype=self.dtype)

        if self.batch * self.N == 0:
            return wrench

        from flexgraph.rust_core import _FgMpmGpuStepParams

        def _u64(t: torch.Tensor | None) -> int:
            return 0 if t is None else int(t.data_ptr())

        k_u = float(body_k) if body_k is not None else -1.0
        c_u = float(body_c) if body_c is not None else -1.0
        ox, oy, oz = self.grid_origin
        params = _FgMpmGpuStepParams(
            batch=self.batch,
            n_particles=self.N,
            nx=self.nx,
            ny=self.ny,
            nz=self.nz,
            n_sub=n_sub,
            enable_domain_walls=1 if self.enable_domain_walls else 0,
            use_g2p2g=1 if self.use_g2p2g else 0,
            n_b=N_b,
            n_c=N_c,
            n_box=N_box,
            has_aniso=has_aniso,
            n_sc=N_sc,
            use_sparse=1 if self.use_sparse_grid else 0,
            ox=ox,
            oy=oy,
            oz=oz,
            dx=self.dx,
            inv_dx=self.inv_dx,
            dt_sub=dt_sub,
            dt_wrench=dt_tot * float(n_steps_i),
            p_mass=self.p_mass,
            p_vol0=self.p_vol0,
            mu=self.mu,
            lam=self.lam,
            alpha_dp=self.alpha_dp,
            cohesion=self.cohesion,
            gx=self.gravity[0],
            gy=self.gravity[1],
            gz=self.gravity[2],
            grid_damp=self.grid_damp,
            sdf_mu=self.sdf_mu,
            sdf_margin=self.sdf_margin,
            body_mu=float(body_mu),
            body_restitution=float(body_restitution),
            body_k=k_u,
            body_c=c_u,
            strip_mu=float(strip_mu),
            x=_u64(self.x),
            v=_u64(self.v),
            c_mat=_u64(self.C),
            f_mat=_u64(self.F),
            vc=_u64(self.vc),
            grid_m_a=_u64(self._grid_m),
            grid_v_a=_u64(self._grid_v),
            grid_m_b=_u64(self._grid_m_b),
            grid_v_b=_u64(self._grid_v_b),
            grid_mv_a=_u64(self._grid_mv_a),
            grid_mv_b=_u64(self._grid_mv_b),
            active_cells_a=_u64(self._active_cells_a),
            active_cells_b=_u64(self._active_cells_b),
            active_count_a=_u64(self._active_count_a),
            active_count_b=_u64(self._active_count_b),
            diag_counters=_u64(self.diag_counters),
            sdf_buf=_u64(self._sdf_buf),
            body_x=_u64(bx),
            body_v=_u64(bv),
            body_r=_u64(br),
            body_m=_u64(bm),
            cap_a=_u64(ca),
            cap_b=_u64(cb),
            cap_r=_u64(cr),
            cap_owner=_u64(co),
            box_p=_u64(bp),
            box_q=_u64(bq),
            box_h=_u64(bh),
            box_owner=_u64(bo),
            box_aniso_mu=_u64(ba),
            box_aabb=_u64(box_aabb),
            sc_a=_u64(sc_a),
            sc_b=_u64(sc_b),
            sc_r=_u64(sc_r),
            sc_oa=_u64(sc_oa),
            sc_ob=_u64(sc_ob),
            sc_u0=_u64(sc_u0),
            sc_u1=_u64(sc_u1),
            strip_aabb=_u64(strip_aabb),
            body_wrench=_u64(wrench),
        )
        self._rust_driver.step_many(params, n_steps_i, device=self.device)
        return wrench

    def step(
        self,
        dt: float | None = None,
        *,
        substeps: int | None = None,
        body_x: torch.Tensor | None = None,
        body_v: torch.Tensor | None = None,
        body_radii: torch.Tensor | None = None,
        body_mass: torch.Tensor | None = None,
        capsules: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        boxes: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        box_aniso_mu: torch.Tensor | None = None,
        strip_capsules: tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
        ] | None = None,
        strip_mu: float = 0.25,
        body_mu: float = 0.6,
        body_restitution: float = 0.0,
        body_k: float | None = None,
        body_c: float | None = None,
        wrench_out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Advance MLS-MPM soil state via P2G -> Grid Update (SDF + Coupling) -> G2P (Particle Tire & Virtual-Work Strip Coupling)."""
        if self._rust_driver is not None:
            return self.step_many(
                1,
                dt=dt,
                substeps=substeps,
                body_x=body_x,
                body_v=body_v,
                body_radii=body_radii,
                body_mass=body_mass,
                capsules=capsules,
                boxes=boxes,
                box_aniso_mu=box_aniso_mu,
                strip_capsules=strip_capsules,
                strip_mu=strip_mu,
                body_mu=body_mu,
                body_restitution=body_restitution,
                body_k=body_k,
                body_c=body_c,
                wrench_out=wrench_out,
            )
        dt_tot = float(self.dt if dt is None else dt)
        if dt_tot <= 0.0:
            return None
        n_sub = max(1, int(self.substeps if substeps is None else substeps))
        dt_sub = dt_tot / float(n_sub)
        cs = self._c_scalar

        wrench: torch.Tensor | None = None
        N_b = N_c = N_box = has_aniso = N_sc = 0
        bx = bv = br = bm = ca = cb = cr = co = bp = bq = bh = bo = ba = None
        box_aabb = strip_aabb = None
        sc_a = sc_b = sc_r = sc_oa = sc_ob = sc_u0 = sc_u1 = None
        if body_x is not None and body_v is not None and body_radii is not None and body_mass is not None:
            bx, bv, br, bm, N_b, N_c, ca, cb, cr, co = _prepare_body_inputs(
                self.batch, self.device, self.dtype, body_x, body_v, body_radii, body_mass, capsules
            )
            N_box, bp, bq, bh, bo = _prepare_box_inputs(self.batch, self.device, self.dtype, boxes)
            has_aniso, ba = _prepare_box_aniso_inputs(self.batch, self.device, self.dtype, N_box, box_aniso_mu)
            if has_aniso and N_box > 0 and bp is not None and bh is not None:
                pad_b = bh.sum(dim=-1).max() + 0.35 * self.dx
                b_lo = bp.amin(dim=1) - pad_b
                b_hi = bp.amax(dim=1) + pad_b
                box_aabb = torch.cat((b_lo, b_hi), dim=-1).contiguous()
            if strip_capsules is not None:
                raw_a, raw_b, raw_r, raw_oa, raw_ob, raw_u0, raw_u1 = strip_capsules
                sc_a = torch.as_tensor(raw_a, device=self.device, dtype=self.dtype)
                sc_b = torch.as_tensor(raw_b, device=self.device, dtype=self.dtype)
                if sc_a.ndim == 2:
                    sc_a = sc_a[None].expand(self.batch, -1, 3)
                if sc_b.ndim == 2:
                    sc_b = sc_b[None].expand(self.batch, -1, 3)
                sc_a = sc_a.contiguous()
                sc_b = sc_b.contiguous()
                N_sc = int(sc_a.shape[1])
                if N_sc > 0:
                    sc_r = torch.as_tensor(raw_r, device=self.device, dtype=self.dtype).reshape(N_sc).contiguous()
                    sc_oa = torch.as_tensor(raw_oa, device=self.device, dtype=torch.int32).reshape(N_sc).contiguous()
                    sc_ob = torch.as_tensor(raw_ob, device=self.device, dtype=torch.int32).reshape(N_sc).contiguous()
                    sc_u0 = torch.as_tensor(raw_u0, device=self.device, dtype=self.dtype).reshape(N_sc).contiguous()
                    sc_u1 = torch.as_tensor(raw_u1, device=self.device, dtype=self.dtype).reshape(N_sc).contiguous()
                    pad_s = sc_r.max() + 0.30 * self.dx
                    s_lo = torch.minimum(sc_a, sc_b).amin(dim=1) - pad_s
                    s_hi = torch.maximum(sc_a, sc_b).amax(dim=1) + pad_s
                    strip_aabb = torch.cat((s_lo, s_hi), dim=-1).contiguous()
            if wrench_out is not None:
                wrench_out.zero_()
                wrench = wrench_out
            else:
                wrench = torch.zeros((self.batch, N_b, 6), device=self.device, dtype=self.dtype)

        total_n = self.batch * self.N
        total_g = self.batch * self.G
        if total_n == 0:
            return wrench

        p_blocks = (total_n + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        g_blocks = (total_g + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        k_u = float(body_k) if body_k is not None else -1.0
        c_u = float(body_c) if body_c is not None else -1.0
        ox, oy, oz = self.grid_origin

        for _ in range(n_sub):
            self._mod.launch(
                'mpm_clear_grid_kernel',
                (g_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                [ctypes.c_int(total_g), _ptr(self._grid_m), _ptr(self._grid_v)],
            )
            self._mod.launch(
                'mpm_p2g_kernel',
                (p_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                [
                    ctypes.c_int(self.batch), ctypes.c_int(self.N),
                    ctypes.c_int(self.nx), ctypes.c_int(self.ny), ctypes.c_int(self.nz),
                    cs(ox), cs(oy), cs(oz), cs(self.dx), cs(self.inv_dx),
                    cs(dt_sub), cs(self.p_mass), cs(self.p_vol0),
                    cs(self.mu), cs(self.lam), cs(self.alpha_dp), cs(self.cohesion),
                    _ptr(self.x), _ptr(self.v), _ptr(self.C), _ptr(self.F), _ptr(self.vc),
                    _ptr(self._grid_m), _ptr(self._grid_v), _ptr(self.diag_counters),
                ],
            )
            self._mod.launch(
                'mpm_grid_update_kernel',
                (g_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                [
                    ctypes.c_int(self.batch),
                    ctypes.c_int(self.nx), ctypes.c_int(self.ny), ctypes.c_int(self.nz),
                    cs(ox), cs(oy), cs(oz), cs(self.dx),
                    cs(dt_sub), cs(dt_tot), cs(self.p_mass),
                    cs(self.gravity[0]), cs(self.gravity[1]), cs(self.gravity[2]),
                    cs(self.grid_damp), cs(self.sdf_mu), cs(self.sdf_margin),
                    ctypes.c_int(1 if self.enable_domain_walls else 0),
                    ctypes.c_int(N_b), ctypes.c_int(N_c), ctypes.c_int(N_box),
                    cs(body_mu), cs(body_restitution), cs(k_u), cs(c_u),
                    _ptr(self._sdf_buf),
                    _ptr(bx), _ptr(bv), _ptr(br), _ptr(bm),
                    _ptr(ca), _ptr(cb), _ptr(cr), _ptr(co),
                    _ptr(bp), _ptr(bq), _ptr(bh), _ptr(bo),
                    ctypes.c_int(has_aniso), _ptr(ba),
                    _ptr(self._grid_m), _ptr(self._grid_v), _ptr(wrench),
                ],
            )
            self._mod.launch(
                'mpm_g2p_kernel',
                (p_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                [
                    ctypes.c_int(self.batch), ctypes.c_int(self.N),
                    ctypes.c_int(self.nx), ctypes.c_int(self.ny), ctypes.c_int(self.nz),
                    cs(ox), cs(oy), cs(oz), cs(self.dx), cs(self.inv_dx), cs(dt_sub),
                    _ptr(self._grid_v), _ptr(self.x), _ptr(self.v), _ptr(self.C),
                ],
            )
            if has_aniso and N_box > 0 and bp is not None and bq is not None and bh is not None:
                self._mod.launch(
                    'mpm_tall_wheel_contact_kernel',
                    (p_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                    [
                        ctypes.c_int(self.batch), ctypes.c_int(self.N),
                        ctypes.c_int(self.nx), ctypes.c_int(self.ny), ctypes.c_int(self.nz),
                        cs(ox), cs(oy), cs(oz), cs(self.dx), cs(dt_sub),
                        cs(dt_tot), cs(self.p_mass),
                        ctypes.c_int(N_b), ctypes.c_int(N_box),
                        cs(body_mu), cs(body_restitution), cs(k_u), cs(c_u),
                        _ptr(bx), _ptr(bv), _ptr(bm),
                        _ptr(bp), _ptr(bq), _ptr(bh), _ptr(bo), _ptr(ba), _ptr(box_aabb),
                        _ptr(self.x), _ptr(self.v), _ptr(wrench), _ptr(self.diag_counters),
                    ],
                )
            if N_sc > 0 and sc_a is not None and sc_b is not None:
                self._mod.launch(
                    'mpm_strip_capsule_contact_kernel',
                    (p_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                    [
                        ctypes.c_int(self.batch), ctypes.c_int(self.N),
                        cs(self.dx), cs(dt_sub), cs(dt_tot), cs(self.p_mass),
                        ctypes.c_int(N_b), ctypes.c_int(N_sc), cs(strip_mu),
                        _ptr(bx), _ptr(bv), _ptr(bm),
                        _ptr(sc_a), _ptr(sc_b), _ptr(sc_r), _ptr(sc_oa), _ptr(sc_ob),
                        _ptr(sc_u0), _ptr(sc_u1), _ptr(strip_aabb),
                        _ptr(self.x), _ptr(self.v), _ptr(wrench), _ptr(self.diag_counters),
                    ],
                )

        return wrench

    def linear_momentum(self) -> torch.Tensor:
        return self.p_mass * self.v.sum(dim=1)

    def angular_momentum(
        self,
        origin: tuple[float, float, float] | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return total APIC angular momentum ``[B, 3]`` (orbital + quadratic B-spline affine spin)."""
        if origin is None:
            r = self.x
        else:
            o = torch.as_tensor(origin, device=self.device, dtype=self.dtype).reshape(1, 1, 3)
            r = self.x - o
        l_orb = torch.linalg.cross(r, self.p_mass * self.v, dim=-1).sum(dim=1)
        c = self.C
        axial = torch.stack(
            (c[..., 7] - c[..., 5], c[..., 2] - c[..., 6], c[..., 3] - c[..., 1]),
            dim=-1,
        )
        l_int = (self.p_mass * (0.25 * self.dx * self.dx)) * axial.sum(dim=1)
        return l_orb + l_int

    def total_mass_kg(self) -> torch.Tensor:
        """Return total particle mass ``[B]`` in kilograms (``sum_p m_p``)."""
        return torch.full((self.batch,), float(self.N) * float(self.p_mass), device=self.device, dtype=self.dtype)

    def tracked_volume_m3(self) -> torch.Tensor:
        """Return Klár-2016 tracked material volume ``[B]`` in ``m^3`` (``sum_p vol0 * det(F_p) * exp(vc_p)``)."""
        f = self.F
        det_f = (
            f[..., 0] * (f[..., 4] * f[..., 8] - f[..., 5] * f[..., 7])
            - f[..., 1] * (f[..., 3] * f[..., 8] - f[..., 5] * f[..., 6])
            + f[..., 2] * (f[..., 3] * f[..., 7] - f[..., 4] * f[..., 6])
        )
        return (float(self.p_vol0) * det_f * torch.exp(self.vc)).sum(dim=1)

    def check_finite(self) -> bool:
        return bool(
            torch.isfinite(self.x).all().item()
            and torch.isfinite(self.v).all().item()
            and torch.isfinite(self.F).all().item()
            and torch.isfinite(self.C).all().item()
            and torch.isfinite(self.vc).all().item()
        )
