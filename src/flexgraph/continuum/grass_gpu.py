"""NVRTC GPU Two-Way Coupled Elastic Cosserat Grass & Root-Mat Turf Solver.

Zero-``nvcc`` CUDA C++ kernels compiled natively for ``sm_120`` (Blackwell) via
``serpworm.physics.rom_nvrtc.NvrtcModule`` on PyTorch's active CUDA stream.

Models living vegetated terrain with two coupled physical layers:
  1. **3D Inextensible Cosserat / Euler-Bernoulli Cantilever Grass Blades** (``M`` segments):
     Each blade uses the singularity-free ``S^2`` exponential map with exact discrete
     Gauss-midpoint hinge stiffness calibration
     (``eta_M = 1 + 1/(2 M^2)``, ``k_0 = 2 eta_M EI / l``, ``k_j = eta_M EI / l``),
     matching analytical Euler-Bernoulli small deflection to ``< 0.1%`` and large-deflection
     Bisshopp-Drucker Elastica up to ``~75 deg``, plus exact virtual-work rigid-body &
     spring-steel-strip two-way contact forces (Newton's 3rd law) and optional mild
     plastic stalk creasing with elastic rebound behind passing wheels.
  2. **Compliant Bekker-Wong + Viscoelastic Root-Mat Soil Substrate** (``[B, nx_s, ny_s]``):
     Supports circular-tread anisotropic wheel OBBs and 40 spring-steel strip arches via
     pressure-sinkage law ``p = k_eq * z^n``, viscoelastic damping, shallow plastic track
     memory, and directional elliptic Coulomb traction ``(mu_fwd_x, mu_rev_x, mu_lat_y)``.
"""
from __future__ import annotations

import ctypes
import math
from typing import Sequence

import numpy as np
import torch

from flexgraph.continuum.granular_gpu import _prepare_box_aniso_inputs
from flexgraph.continuum.soft_fem_gpu import (
    _build_continuum_preamble,
    _compile_continuum_module,
    _prepare_body_inputs,
    _prepare_box_inputs,
    _ptr,
)
from flexgraph.gpu_nvrtc import is_gpu_nvrtc_available
from flexgraph.sdf_world import ComposableSDFWorld

__all__ = [
    'GrassTurfGpuSolver',
    'make_grass_meadow_layout',
]


def make_grass_meadow_layout(
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    num_blades: int = 3600,
    *,
    num_segments: int = 4,
    length_range_m: tuple[float, float] = (0.048, 0.082),
    width_range_m: tuple[float, float] = (0.0032, 0.0046),
    ei_range_nm2: tuple[float, float] = (3.5e-6, 6.8e-6),
    natural_bend_deg_range: tuple[float, float] = (5.0, 15.0),
    clump_fraction: float = 0.65,
    tile_size_m: float = 0.08,
    seed: int = 2026,
    dtype: torch.dtype = torch.float32,
) -> dict[str, torch.Tensor]:
    """Generate a spatially tile-sorted natural turfgrass meadow layout.

    Blades are sorted into ``tile_size_m`` 2D spatial bins so triangle batches inside
    ``DeformableMeshSpec`` retain compact 3D chunk AABBs for fast BVH ray-tracing.
    """
    rng = np.random.default_rng(int(seed))
    x0, x1 = float(x_range[0]), float(x_range[1])
    y0, y1 = float(y_range[0]), float(y_range[1])
    N = max(1, int(num_blades))
    M = max(1, int(num_segments))

    n_clumped = int(round(float(clump_fraction) * N))
    n_tussocks = max(1, n_clumped // 5)
    t_xy = np.column_stack((
        rng.uniform(x0 + 0.014, x1 - 0.014, size=n_tussocks),
        rng.uniform(y0 + 0.014, y1 - 0.014, size=n_tussocks),
    ))
    xy_list: list[np.ndarray] = []
    if n_clumped > 0:
        parent = rng.integers(0, n_tussocks, size=n_clumped)
        ang = rng.uniform(0.0, 2.0 * math.pi, size=n_clumped)
        rad = rng.uniform(0.002, 0.016, size=n_clumped)
        cx = np.clip(t_xy[parent, 0] + rad * np.cos(ang), x0 + 0.006, x1 - 0.006)
        cy = np.clip(t_xy[parent, 1] + rad * np.sin(ang), y0 + 0.006, y1 - 0.006)
        xy_list.append(np.column_stack((cx, cy)))
    n_fill = N - n_clumped
    if n_fill > 0:
        fx = rng.uniform(x0 + 0.006, x1 - 0.006, size=n_fill)
        fy = rng.uniform(y0 + 0.006, y1 - 0.006, size=n_fill)
        xy_list.append(np.column_stack((fx, fy)))

    root_xy = np.concatenate(xy_list, axis=0) if len(xy_list) > 1 else xy_list[0]

    # Spatial 2D snake-tile sort keeps neighboring blades adjacent in vertex/face memory
    ts = max(float(tile_size_m), 1e-3)
    ix = np.floor((root_xy[:, 0] - x0) / ts).astype(np.int64)
    iy = np.floor((root_xy[:, 1] - y0) / ts).astype(np.int64)
    ny_t = max(1, int(iy.max()) + 1)
    tile_key = ix * ny_t + np.where(ix % 2 == 0, iy, (ny_t - 1) - iy)
    order = np.argsort(tile_key, kind='mergesort')
    root_xy = np.ascontiguousarray(root_xy[order], dtype=np.float64)

    l_lo, l_hi = float(length_range_m[0]), float(length_range_m[1])
    w_lo, w_hi = float(width_range_m[0]), float(width_range_m[1])
    ei_lo, ei_hi = float(ei_range_nm2[0]), float(ei_range_nm2[1])
    b_lo, b_hi = float(natural_bend_deg_range[0]), float(natural_bend_deg_range[1])

    blade_len = rng.uniform(l_lo, l_hi, size=N)
    blade_width = rng.uniform(w_lo, w_hi, size=N)
    blade_ei = rng.uniform(ei_lo, ei_hi, size=N)
    blade_yaw = rng.uniform(0.0, 2.0 * math.pi, size=N)

    lean_dir = blade_yaw + rng.uniform(-0.75, 0.75, size=N)
    total_bend = np.radians(rng.uniform(b_lo, b_hi, size=N))
    w_seg = np.linspace(0.55, 1.45, M, dtype=np.float64)
    w_seg = w_seg / w_seg.sum()
    dpsi_nat = np.zeros((N, M, 2), dtype=np.float64)
    for k in range(M):
        mag_k = total_bend * w_seg[k]
        dpsi_nat[:, k, 0] = mag_k * np.cos(lean_dir)
        dpsi_nat[:, k, 1] = mag_k * np.sin(lean_dir)

    return {
        'root_xy': torch.tensor(root_xy, dtype=dtype),
        'blade_len': torch.tensor(blade_len, dtype=dtype),
        'blade_width': torch.tensor(blade_width, dtype=dtype),
        'blade_ei': torch.tensor(blade_ei, dtype=dtype),
        'blade_yaw': torch.tensor(blade_yaw, dtype=dtype),
        'dpsi_nat': torch.tensor(dpsi_nat, dtype=dtype),
    }


def _generate_grass_cuda_source(num_segments: int, use_fp64: bool) -> str:
    M = max(1, min(int(num_segments), 12))
    preamble, _ = _build_continuum_preamble(ComposableSDFWorld(primitives=[]), use_fp64)
    body = f"""
#define GRASS_M {M}

#if FG_USE_FP64
#define r_sincos(x, sp, cp) sincos((x), &(sp), &(cp))
#else
#define r_sincos(x, sp, cp) sincosf((x), &(sp), &(cp))
#endif

// S^2 exponential map tangent t(psi) and exact 3x2 analytical Jacobian dt/dpsi.
__device__ __forceinline__ void grass_exp_s2(
    real_t px, real_t py,
    real_t t[3],
    real_t J0[3],
    real_t J1[3]
) {{
    real_t phi2 = px * px + py * py;
    real_t phi = r_sqrt(phi2);
    real_t s, ds_dphi_over_phi, cphi;
    if (phi < R(1e-3)) {{
        real_t p4 = phi2 * phi2;
        s = R(1.0) - phi2 * (R(1.0) / R(6.0)) + p4 * (R(1.0) / R(120.0));
        ds_dphi_over_phi = -R(1.0) / R(3.0) + phi2 * (R(1.0) / R(30.0)) - p4 * (R(1.0) / R(840.0));
        cphi = R(1.0) - R(0.5) * phi2 + p4 * (R(1.0) / R(24.0));
    }} else {{
        real_t sphi;
        r_sincos(phi, sphi, cphi);
        real_t inv_p = R(1.0) / phi;
        s = sphi * inv_p;
        ds_dphi_over_phi = (phi * cphi - sphi) * (inv_p * inv_p * inv_p);
    }}
    t[0] = s * px;
    t[1] = s * py;
    t[2] = cphi;

    J0[0] = s + ds_dphi_over_phi * px * px;
    J0[1] = ds_dphi_over_phi * px * py;
    J0[2] = -s * px;

    J1[0] = ds_dphi_over_phi * px * py;
    J1[1] = s + ds_dphi_over_phi * py * py;
    J1[2] = -s * py;
}}

__device__ __forceinline__ real_t grass_query_soil_z(
    real_t xw, real_t yw,
    int e, int nx_s, int ny_s,
    real_t ox_s, real_t oy_s, real_t inv_dx_s, real_t inv_dy_s,
    real_t z0,
    const real_t* __restrict__ soil_z
) {{
    if (soil_z == nullptr || nx_s <= 0 || ny_s <= 0) return z0;
    real_t fx = r_clamp((xw - ox_s) * inv_dx_s, R(0.0), (real_t)(nx_s - 1));
    real_t fy = r_clamp((yw - oy_s) * inv_dy_s, R(0.0), (real_t)(ny_s - 1));
    int i0 = (int)fx;
    int j0 = (int)fy;
    int i1 = (i0 + 1 < nx_s) ? (i0 + 1) : i0;
    int j1 = (j0 + 1 < ny_s) ? (j0 + 1) : j0;
    real_t tx = fx - (real_t)i0;
    real_t ty = fy - (real_t)j0;
    int base = e * nx_s * ny_s;
    real_t z00 = soil_z[base + i0 * ny_s + j0];
    real_t z10 = soil_z[base + i1 * ny_s + j0];
    real_t z01 = soil_z[base + i0 * ny_s + j1];
    real_t z11 = soil_z[base + i1 * ny_s + j1];
    return (R(1.0) - tx) * ((R(1.0) - ty) * z00 + ty * z01) + tx * ((R(1.0) - ty) * z10 + ty * z11);
}}

// Query outward contact geometry from point px against OBB (circular tire arc when hz >= hx).
// n_out points OUTWARD from OBB surface toward px.
__device__ __forceinline__ bool grass_obb_closest_hit(
    const real_t px[3], real_t r_p,
    const real_t box_p[3], const real_t box_q[4], const real_t box_h[3],
    real_t n_out[3], real_t p_surf[3], real_t* pen_out,
    real_t tx_out[3], real_t ty_out[3], bool* has_x_tan_out
) {{
    real_t qn[4], R_m[9];
    unit4(box_q, qn);
    qto_mat(qn, R_m);

    real_t dp[3] = {{px[0] - box_p[0], px[1] - box_p[1], px[2] - box_p[2]}};
    real_t pl[3] = {{
        R_m[0] * dp[0] + R_m[3] * dp[1] + R_m[6] * dp[2],
        R_m[1] * dp[0] + R_m[4] * dp[1] + R_m[7] * dp[2],
        R_m[2] * dp[0] + R_m[5] * dp[1] + R_m[8] * dp[2]
    }};
    real_t ql[3] = {{
        r_clamp(pl[0], -box_h[0], box_h[0]),
        r_clamp(pl[1], -box_h[1], box_h[1]),
        r_clamp(pl[2], -box_h[2], box_h[2])
    }};
    real_t dl[3] = {{pl[0] - ql[0], pl[1] - ql[1], pl[2] - ql[2]}};
    real_t d2 = dot3(dl, dl);
    if (!r_isfinite(d2)) return false;

    real_t nl[3] = {{R(0.0), R(0.0), R(1.0)}};
    real_t ql_surf[3] = {{ql[0], ql[1], ql[2]}};
    real_t pen = R(0.0);

    const bool is_sphere = (box_h[0] > R(0.0))
        && (r_abs(box_h[0] - box_h[1]) <= R(1e-6) * r_max(box_h[0], R(1.0)))
        && (r_abs(box_h[0] - box_h[2]) <= R(1e-6) * r_max(box_h[0], R(1.0)));
    if (is_sphere) {{
        real_t R_sph = box_h[0];
        real_t d_c = r_sqrt(pl[0] * pl[0] + pl[1] * pl[1] + pl[2] * pl[2]);
        if (!r_isfinite(d_c) || d_c >= R_sph + r_p) return false;
        if (d_c > EPS_PIVOT) {{
            real_t inv_dc = R(1.0) / d_c;
            nl[0] = pl[0] * inv_dc; nl[1] = pl[1] * inv_dc; nl[2] = pl[2] * inv_dc;
        }} else {{
            nl[0] = R(0.0); nl[1] = R(0.0); nl[2] = R(1.0);
        }}
        ql_surf[0] = R_sph * nl[0];
        ql_surf[1] = R_sph * nl[1];
        ql_surf[2] = R_sph * nl[2];
        pen = R_sph + r_p - d_c;
    }} else if (box_h[2] >= box_h[0]) {{
        real_t R_arc = box_h[0];
        real_t z_ax = -box_h[2] + R_arc;
        real_t dx_c = pl[0];
        real_t dz_c = pl[2] - z_ax;
        real_t rho = r_sqrt(dx_c * dx_c + dz_c * dz_c);
        real_t rx_u = (rho > EPS_SAFE) ? (dx_c / rho) : R(0.0);
        real_t rz_u = (rho > EPS_SAFE) ? (dz_c / rho) : R(-1.0);
        real_t sd_xz = rho - R_arc;
        real_t sd_y = r_abs(pl[1]) - box_h[1];
        if (sd_xz > R(0.0) || sd_y > R(0.0)) {{
            real_t ox_d = r_max(sd_xz, R(0.0));
            real_t oy_d = r_max(sd_y, R(0.0));
            real_t d = r_sqrt(ox_d * ox_d + oy_d * oy_d);
            if (!r_isfinite(d) || d >= r_p) return false;
            real_t sy = (pl[1] >= R(0.0)) ? R(1.0) : R(-1.0);
            if (d > EPS_PIVOT) {{
                real_t inv_d = R(1.0) / d;
                nl[0] = (ox_d * rx_u) * inv_d;
                nl[1] = (oy_d * sy) * inv_d;
                nl[2] = (ox_d * rz_u) * inv_d;
            }} else {{
                nl[0] = rx_u; nl[1] = R(0.0); nl[2] = rz_u;
            }}
            ql_surf[0] = (sd_xz > R(0.0)) ? (R_arc * rx_u) : pl[0];
            ql_surf[1] = r_clamp(pl[1], -box_h[1], box_h[1]);
            ql_surf[2] = (sd_xz > R(0.0)) ? (z_ax + R_arc * rz_u) : pl[2];
            pen = r_p - d;
        }} else {{
            real_t d_tread = -sd_xz;
            real_t d_side = -sd_y;
            real_t sy = (pl[1] >= R(0.0)) ? R(1.0) : R(-1.0);
            if (d_tread <= d_side) {{
                nl[0] = rx_u; nl[1] = R(0.0); nl[2] = rz_u;
                ql_surf[0] = R_arc * rx_u; ql_surf[1] = pl[1]; ql_surf[2] = z_ax + R_arc * rz_u;
                pen = r_p + d_tread;
            }} else {{
                nl[0] = R(0.0); nl[1] = sy; nl[2] = R(0.0);
                ql_surf[0] = pl[0]; ql_surf[1] = sy * box_h[1]; ql_surf[2] = pl[2];
                pen = r_p + d_side;
            }}
        }}
    }} else if (d2 > EPS_PIVOT) {{
        real_t d = r_sqrt(d2);
        if (d >= r_p) return false;
        real_t inv_d = R(1.0) / d;
        nl[0] = dl[0] * inv_d; nl[1] = dl[1] * inv_d; nl[2] = dl[2] * inv_d;
        pen = r_p - d;
    }} else {{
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
        pen = r_p + pk;
    }}

    n_out[0] = R_m[0] * nl[0] + R_m[1] * nl[1] + R_m[2] * nl[2];
    n_out[1] = R_m[3] * nl[0] + R_m[4] * nl[1] + R_m[5] * nl[2];
    n_out[2] = R_m[6] * nl[0] + R_m[7] * nl[1] + R_m[8] * nl[2];

    p_surf[0] = box_p[0] + R_m[0] * ql_surf[0] + R_m[1] * ql_surf[1] + R_m[2] * ql_surf[2];
    p_surf[1] = box_p[1] + R_m[3] * ql_surf[0] + R_m[4] * ql_surf[1] + R_m[5] * ql_surf[2];
    p_surf[2] = box_p[2] + R_m[6] * ql_surf[0] + R_m[7] * ql_surf[1] + R_m[8] * ql_surf[2];
    *pen_out = pen;

    real_t ax_x[3] = {{R_m[0], R_m[3], R_m[6]}};
    real_t ax_dn = dot3(ax_x, n_out);
    real_t tx_raw[3] = {{ax_x[0] - ax_dn * n_out[0], ax_x[1] - ax_dn * n_out[1], ax_x[2] - ax_dn * n_out[2]}};
    real_t tx_mag = norm3(tx_raw);
    if (tx_mag > R(1e-4)) {{
        real_t inv_tx = R(1.0) / tx_mag;
        tx_out[0] = tx_raw[0] * inv_tx;
        tx_out[1] = tx_raw[1] * inv_tx;
        tx_out[2] = tx_raw[2] * inv_tx;
        cross3(n_out, tx_out, ty_out);
        *has_x_tan_out = true;
    }} else {{
        real_t ax_y[3] = {{R_m[1], R_m[4], R_m[7]}};
        real_t ay_dn = dot3(ax_y, n_out);
        real_t ty_raw[3] = {{ax_y[0] - ay_dn * n_out[0], ax_y[1] - ay_dn * n_out[1], ax_y[2] - ay_dn * n_out[2]}};
        unit3(ty_raw, ty_out);
        cross3(ty_out, n_out, tx_out);
        *has_x_tan_out = false;
    }}
    return true;
}}

__device__ __forceinline__ void grass_accum_body_wrench(
    real_t* __restrict__ body_wrench,
    int b_idx,
    const real_t bx[3],
    const real_t p_hit[3],
    const real_t F_to_body[3]
) {{
    if (body_wrench == nullptr || b_idx < 0) return;
    real_t r_lev[3] = {{p_hit[0] - bx[0], p_hit[1] - bx[1], p_hit[2] - bx[2]}};
    real_t tau[3];
    cross3(r_lev, F_to_body, tau);
    real_t* dst = body_wrench + b_idx * 6;
    atomic_add_real(dst + 0, F_to_body[0]);
    atomic_add_real(dst + 1, F_to_body[1]);
    atomic_add_real(dst + 2, F_to_body[2]);
    atomic_add_real(dst + 3, tau[0]);
    atomic_add_real(dst + 4, tau[1]);
    atomic_add_real(dst + 5, tau[2]);
}}

// Kernel 1: Root-mat viscoelastic + plastic Bekker-Wong soil substrate contact & rebound
extern "C" __global__ void grass_rootmat_soil_kernel(
    int B, int nx_s, int ny_s,
    real_t ox_s, real_t oy_s, real_t dx_s, real_t dy_s, real_t z0,
    real_t dt_sub, real_t dt_wrench,
    real_t bw_k, real_t bw_n, real_t soil_damp,
    real_t soil_col_mass_per_m2, real_t mat_k_restore, real_t mat_damp,
    real_t plastic_yield_m, real_t plastic_ratio, real_t max_sink_m,
    int N_b, int N_box, int has_box_aniso, real_t soil_mu,
    int N_sc, real_t strip_mu,
    const real_t* __restrict__ body_x,
    const real_t* __restrict__ body_v,
    const real_t* __restrict__ box_p,
    const real_t* __restrict__ box_q,
    const real_t* __restrict__ box_h,
    const int* __restrict__ box_owner,
    const real_t* __restrict__ box_aniso_mu,
    const real_t* __restrict__ box_aabb,
    const real_t* __restrict__ sc_a,
    const real_t* __restrict__ sc_b,
    const real_t* __restrict__ sc_r,
    const int* __restrict__ sc_oa,
    const int* __restrict__ sc_ob,
    const real_t* __restrict__ sc_u0,
    const real_t* __restrict__ sc_u1,
    const real_t* __restrict__ strip_aabb,
    real_t* __restrict__ soil_z,
    real_t* __restrict__ soil_vz,
    real_t* __restrict__ soil_pl,
    real_t* __restrict__ body_wrench
) {{
    int n_cells = nx_s * ny_s;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * n_cells) return;
    int e = idx / n_cells;
    int c_id = idx - e * n_cells;
    int ix = c_id / ny_s;
    int iy = c_id - ix * ny_s;

    real_t xc = ox_s + ((real_t)ix + R(0.5)) * dx_s;
    real_t yc = oy_s + ((real_t)iy + R(0.5)) * dy_s;
    real_t dA = dx_s * dy_s;

    real_t zs = soil_z[idx];
    real_t vzs = soil_vz[idx];
    real_t spl = soil_pl[idx];
    real_t z_eq = z0 - spl;

    bool near_boxes = (N_box > 0 && box_p != nullptr && body_x != nullptr && body_v != nullptr);
    if (near_boxes && box_aabb != nullptr) {{
        const real_t* ab = box_aabb + e * 6;
        if (xc < ab[0] - dx_s || xc > ab[3] + dx_s ||
            yc < ab[1] - dy_s || yc > ab[4] + dy_s) {{
            near_boxes = false;
        }}
    }}

    real_t w_avg_scale = dt_sub / r_max(dt_wrench, R(1e-12));
    real_t p_eval[3] = {{xc, yc, z_eq}};
    real_t lowest_dep_z = z_eq;
    bool loaded = false;

    if (near_boxes) {{
        for (int k = 0; k < N_box; ++k) {{
            int owner = (box_owner != nullptr) ? box_owner[k] : -1;
            if (owner < 0 || owner >= N_b) continue;
            int k_idx = e * N_box + k;
            const real_t* bp = box_p + k_idx * 3;
            const real_t* bh = box_h + k * 3;
            real_t r_bound = bh[0] + bh[1] + bh[2] + R(0.005);
            if (r_abs(xc - bp[0]) > r_bound || r_abs(yc - bp[1]) > r_bound) continue;

            real_t n_out[3], p_surf[3], tx[3], ty[3];
            real_t pen = R(0.0);
            bool x_tan = true;
            if (!grass_obb_closest_hit(
                    p_eval, R(0.0), bp, box_q + k_idx * 4, bh,
                    n_out, p_surf, &pen, tx, ty, &x_tan)) {{
                continue;
            }}
            if (pen <= R(0.0)) continue;

            int b_idx = e * N_b + owner;
            const real_t* bx = body_x + b_idx * 3;
            const real_t* bv = body_v + b_idx * 6;
            real_t r_lev[3] = {{p_surf[0] - bx[0], p_surf[1] - bx[1], p_surf[2] - bx[2]}};
            real_t wxr[3];
            cross3(bv + 3, r_lev, wxr);
            real_t vb[3] = {{bv[0] + wxr[0], bv[1] + wxr[1], bv[2] + wxr[2]}};
            // Soil velocity ~ (0, 0, vzs), relative velocity of soil wrt body:
            real_t vrel[3] = {{-vb[0], -vb[1], vzs - vb[2]}};
            real_t vn = dot3(vrel, n_out);

            real_t pen_eff = r_min(pen, max_sink_m);
            real_t press_bw = bw_k * pow(r_max(pen_eff, R(1e-7)), bw_n) - soil_damp * vn;
            real_t fn = r_max(R(0.0), press_bw * dA);
            if (fn <= R(0.0)) continue;

            loaded = true;
            real_t z_surf_hit = z_eq - pen_eff;
            if (z_surf_hit < lowest_dep_z) lowest_dep_z = z_surf_hit;
            if (pen_eff > plastic_yield_m) {{
                real_t pl_cand = plastic_ratio * (pen_eff - plastic_yield_m);
                if (pl_cand > spl) spl = r_min(max_sink_m, pl_cand);
            }}

            // Force acting ON the wheel OBB is -n_out * fn + opposing friction
            real_t n_to_body[3] = {{-n_out[0], -n_out[1], -n_out[2]}};
            real_t vt_s[3] = {{vrel[0] - vn * n_out[0], vrel[1] - vn * n_out[1], vrel[2] - vn * n_out[2]}};
            // Body relative slip wrt soil is -vt_s
            real_t vb_t[3] = {{-vt_s[0], -vt_s[1], -vt_s[2]}};

            real_t mu_x = soil_mu;
            real_t mu_y = soil_mu;
            if (has_box_aniso && box_aniso_mu != nullptr) {{
                const real_t* am = box_aniso_mu + k_idx * 3;
                real_t ax_x_w[3] = {{tx[0], tx[1], tx[2]}};
                real_t vx_rel_b = dot3(vt_s, ax_x_w);
                mu_x = x_tan ? ((vx_rel_b >= R(0.0)) ? r_max(am[0], R(0.0)) : r_max(am[1], R(0.0))) : r_max(am[2], R(0.0));
                mu_y = r_max(am[2], R(0.0));
            }}

            real_t vx_b = dot3(vb_t, tx);
            real_t vy_b = dot3(vb_t, ty);
            real_t k_vis_t = R(220.0) * fn;
            real_t fx_t = -k_vis_t * vx_b;
            real_t fy_t = -k_vis_t * vy_b;
            real_t lx = mu_x * fn;
            real_t ly = mu_y * fn;
            if (lx <= EPS_SAFE && ly <= EPS_SAFE) {{
                fx_t = R(0.0); fy_t = R(0.0);
            }} else if (lx <= EPS_SAFE) {{
                fx_t = R(0.0);
                fy_t = r_clamp(fy_t, -ly, ly);
            }} else if (ly <= EPS_SAFE) {{
                fy_t = R(0.0);
                fx_t = r_clamp(fx_t, -lx, lx);
            }} else if (lx < R(0.25) * ly) {{
                fx_t = r_clamp(fx_t, -lx, lx);
                fy_t = r_clamp(fy_t, -ly, ly);
            }} else {{
                real_t rx = fx_t / lx, ry = fy_t / ly;
                real_t r2 = rx * rx + ry * ry;
                if (r2 > R(1.0)) {{
                    real_t inv_r = R(1.0) / r_sqrt(r2);
                    fx_t *= inv_r; fy_t *= inv_r;
                }}
            }}

            // Attenuate discrete column-edge horizontal plowing on compliant root-mat while
            // preserving 100% vertical bearing and 100% anisotropic Coulomb tangential traction.
            real_t F_to_body[3] = {{
                (fn * R(0.25) * n_to_body[0] + fx_t * tx[0] + fy_t * ty[0]) * w_avg_scale,
                (fn * R(0.25) * n_to_body[1] + fx_t * tx[1] + fy_t * ty[1]) * w_avg_scale,
                (fn * n_to_body[2] + fx_t * tx[2] + fy_t * ty[2]) * w_avg_scale
            }};
            grass_accum_body_wrench(body_wrench, b_idx, bx, p_surf, F_to_body);
        }}
    }}

    // Strip capsule safety contact against root-mat soil surface
    bool near_strips = (N_sc > 0 && sc_a != nullptr && sc_b != nullptr && body_x != nullptr && body_v != nullptr);
    if (near_strips && strip_aabb != nullptr) {{
        const real_t* ab = strip_aabb + e * 6;
        if (xc < ab[0] - dx_s || xc > ab[3] + dx_s ||
            yc < ab[1] - dy_s || yc > ab[4] + dy_s) {{
            near_strips = false;
        }}
    }}
    if (near_strips) {{
        for (int c = 0; c < N_sc; ++c) {{
            int oa = sc_oa[c], ob = sc_ob[c];
            if (oa < 0 || oa >= N_b || ob < 0 || ob >= N_b) continue;
            real_t rc = sc_r[c];
            if (rc <= R(0.0)) continue;
            int c_idx = e * N_sc + c;
            const real_t* ca = sc_a + c_idx * 3;
            const real_t* cb = sc_b + c_idx * 3;
            if (xc < r_min(ca[0], cb[0]) - rc || xc > r_max(ca[0], cb[0]) + rc ||
                yc < r_min(ca[1], cb[1]) - rc || yc > r_max(ca[1], cb[1]) + rc ||
                r_min(ca[2], cb[2]) - rc > z_eq) {{
                continue;
            }}
            real_t ab_v[3] = {{cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]}};
            real_t ap_v[3] = {{xc - ca[0], yc - ca[1], z_eq - ca[2]}};
            real_t ab2 = dot3(ab_v, ab_v);
            real_t u_seg = (ab2 > EPS_SAFE) ? r_clamp(dot3(ap_v, ab_v) / ab2, R(0.0), R(1.0)) : R(0.0);
            real_t closest[3] = {{ca[0] + u_seg * ab_v[0], ca[1] + u_seg * ab_v[1], ca[2] + u_seg * ab_v[2]}};
            real_t d_v[3] = {{xc - closest[0], yc - closest[1], z_eq - closest[2]}};
            real_t d2 = dot3(d_v, d_v);
            if (d2 >= rc * rc) continue;
            real_t dist = r_sqrt(d2);
            real_t n_to_body[3] = {{
                (dist > EPS_PIVOT) ? (-d_v[0] / dist) : R(0.0),
                (dist > EPS_PIVOT) ? (-d_v[1] / dist) : R(0.0),
                (dist > EPS_PIVOT) ? (-d_v[2] / dist) : R(1.0)
            }};
            real_t pen = r_min(rc - dist, max_sink_m);
            real_t u = sc_u0[c] + u_seg * (sc_u1[c] - sc_u0[c]);
            real_t wa = R(1.0) - u, wb = u;
            int ba_idx = e * N_b + oa, bb_idx = e * N_b + ob;
            const real_t* bxa = body_x + ba_idx * 3;
            const real_t* bva = body_v + ba_idx * 6;
            const real_t* bxb = body_x + bb_idx * 3;
            const real_t* bvb = body_v + bb_idx * 6;
            real_t ra_c[3] = {{closest[0] - bxa[0], closest[1] - bxa[1], closest[2] - bxa[2]}};
            real_t rb_c[3] = {{closest[0] - bxb[0], closest[1] - bxb[1], closest[2] - bxb[2]}};
            real_t wra[3], wrb[3];
            cross3(bva + 3, ra_c, wra); cross3(bvb + 3, rb_c, wrb);
            real_t v_cp[3] = {{
                wa * (bva[0] + wra[0]) + wb * (bvb[0] + wrb[0]),
                wa * (bva[1] + wra[1]) + wb * (bvb[1] + wrb[1]),
                wa * (bva[2] + wra[2]) + wb * (bvb[2] + wrb[2])
            }};
            real_t vn_b = dot3(v_cp, n_to_body) - vzs * n_to_body[2];
            real_t fn = r_max(R(0.0), (bw_k * pow(r_max(pen, R(1e-7)), bw_n) - soil_damp * vn_b) * dA);
            if (fn <= R(0.0)) continue;
            loaded = true;
            if (z_eq - pen < lowest_dep_z) lowest_dep_z = z_eq - pen;
            real_t vt_b[3] = {{v_cp[0] - dot3(v_cp, n_to_body) * n_to_body[0], v_cp[1] - dot3(v_cp, n_to_body) * n_to_body[1], v_cp[2] - dot3(v_cp, n_to_body) * n_to_body[2]}};
            real_t vt_mag = norm3(vt_b);
            real_t ft[3] = {{R(0.0), R(0.0), R(0.0)}};
            if (vt_mag > EPS_PIVOT && strip_mu > R(0.0)) {{
                real_t ft_mag = r_min(strip_mu * fn, R(150.0) * fn * vt_mag);
                real_t sc = -ft_mag / vt_mag;
                ft[0] = sc * vt_b[0]; ft[1] = sc * vt_b[1]; ft[2] = sc * vt_b[2];
            }}
            real_t F_tot[3] = {{
                (fn * n_to_body[0] + ft[0]) * w_avg_scale,
                (fn * n_to_body[1] + ft[1]) * w_avg_scale,
                (fn * n_to_body[2] + ft[2]) * w_avg_scale
            }};
            real_t Fa[3] = {{wa * F_tot[0], wa * F_tot[1], wa * F_tot[2]}};
            real_t Fb[3] = {{wb * F_tot[0], wb * F_tot[1], wb * F_tot[2]}};
            grass_accum_body_wrench(body_wrench, ba_idx, bxa, closest, Fa);
            grass_accum_body_wrench(body_wrench, bb_idx, bxb, closest, Fb);
        }}
    }}

    real_t z_target = loaded ? lowest_dep_z : (z0 - spl);
    real_t inv_mc = R(1.0) / r_max(soil_col_mass_per_m2, EPS_SAFE);
    real_t f_mat = mat_k_restore * (z_target - zs);
    real_t vz_new = (vzs + dt_sub * f_mat * inv_mc) / (R(1.0) + dt_sub * (mat_damp * inv_mc));
    real_t zs_new = r_clamp(zs + dt_sub * vz_new, z0 - max_sink_m, z0 + R(0.002));
    if (loaded && zs_new > lowest_dep_z) {{
        zs_new = lowest_dep_z;
        vz_new = R(0.0);
    }}

    soil_z[idx] = zs_new;
    soil_vz[idx] = vz_new;
    soil_pl[idx] = spl;
}}

// Kernel 2: Cosserat / Euler-Bernoulli 3D Grass Blade Canopy (Exact S^2 + Virtual Work + Two-Way Contact)
extern "C" __global__ void grass_blades_kernel(
    int B, int N,
    real_t dt_sub, real_t dt_wrench,
    int nx_s, int ny_s,
    real_t ox_s, real_t oy_s, real_t inv_dx_s, real_t inv_dy_s, real_t z0,
    real_t blade_radius, real_t blade_mass_kg,
    real_t hinge_damp_ratio,
    real_t k_contact, real_t c_contact, real_t mu_stem,
    real_t plastic_yield_rad, real_t plastic_gain, real_t plastic_max_frac,
    real_t max_tilt_rad,
    int has_ext_tip,
    const real_t* __restrict__ ext_tip_force,
    const real_t* __restrict__ root_xy,
    const real_t* __restrict__ blade_len,
    const real_t* __restrict__ blade_ei,
    const real_t* __restrict__ dpsi_nat,
    const real_t* __restrict__ soil_z,
    int N_b, int N_c, int N_box, int N_sc,
    const real_t* __restrict__ body_x,
    const real_t* __restrict__ body_v,
    const real_t* __restrict__ body_r,
    const real_t* __restrict__ cap_a,
    const real_t* __restrict__ cap_b,
    const real_t* __restrict__ cap_r,
    const int* __restrict__ cap_owner,
    const real_t* __restrict__ box_p,
    const real_t* __restrict__ box_q,
    const real_t* __restrict__ box_h,
    const int* __restrict__ box_owner,
    const real_t* __restrict__ box_aabb,
    const real_t* __restrict__ sc_a,
    const real_t* __restrict__ sc_b,
    const real_t* __restrict__ sc_r,
    const int* __restrict__ sc_oa,
    const int* __restrict__ sc_ob,
    const real_t* __restrict__ sc_u0,
    const real_t* __restrict__ sc_u1,
    const real_t* __restrict__ strip_aabb,
    real_t* __restrict__ dpsi,
    real_t* __restrict__ dpsi_dot,
    real_t* __restrict__ dpsi_pl,
    real_t* __restrict__ body_wrench
) {{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int i = idx - e * N;

    real_t rx = root_xy[i * 2 + 0];
    real_t ry = root_xy[i * 2 + 1];
    real_t rz = grass_query_soil_z(rx, ry, e, nx_s, ny_s, ox_s, oy_s, inv_dx_s, inv_dy_s, z0, soil_z);
    real_t L = blade_len[i];
    real_t l_seg = L / (real_t)GRASS_M;
    real_t ei = blade_ei[i];

    // Forward kinematics along M segments
    real_t px[GRASS_M + 1][3];
    real_t vx[GRASS_M + 1][3];
    real_t J0[GRASS_M][3];
    real_t J1[GRASS_M][3];
    real_t F_node[GRASS_M + 1][3];

    px[0][0] = rx; px[0][1] = ry; px[0][2] = rz;
    vx[0][0] = R(0.0); vx[0][1] = R(0.0); vx[0][2] = R(0.0);

    real_t psi_x = R(0.0), psi_y = R(0.0);
    real_t psid_x = R(0.0), psid_y = R(0.0);
    int state_base = idx * GRASS_M * 2;
    int nat_base = i * GRASS_M * 2;

    #pragma unroll
    for (int k = 0; k < GRASS_M; ++k) {{
        real_t dpx = dpsi[state_base + k * 2 + 0];
        real_t dpy = dpsi[state_base + k * 2 + 1];
        real_t dpvx = dpsi_dot[state_base + k * 2 + 0];
        real_t dpvy = dpsi_dot[state_base + k * 2 + 1];
        psi_x += dpx; psi_y += dpy;
        psid_x += dpvx; psid_y += dpvy;

        real_t tk[3];
        grass_exp_s2(psi_x, psi_y, tk, J0[k], J1[k]);
        px[k + 1][0] = px[k][0] + l_seg * tk[0];
        px[k + 1][1] = px[k][1] + l_seg * tk[1];
        px[k + 1][2] = px[k][2] + l_seg * tk[2];

        vx[k + 1][0] = vx[k][0] + l_seg * (J0[k][0] * psid_x + J1[k][0] * psid_y);
        vx[k + 1][1] = vx[k][1] + l_seg * (J0[k][1] * psid_x + J1[k][1] * psid_y);
        vx[k + 1][2] = vx[k][2] + l_seg * (J0[k][2] * psid_x + J1[k][2] * psid_y);

        F_node[k + 1][0] = R(0.0);
        F_node[k + 1][1] = R(0.0);
        F_node[k + 1][2] = R(0.0);
    }}

    if (has_ext_tip && ext_tip_force != nullptr) {{
        F_node[GRASS_M][0] += ext_tip_force[idx * 3 + 0];
        F_node[GRASS_M][1] += ext_tip_force[idx * 3 + 1];
        F_node[GRASS_M][2] += ext_tip_force[idx * 3 + 2];
    }}

    // Check blade bounding sphere [rx, ry, rz + 0.5*L] against robot/scene AABBs
    bool check_boxes = (N_box > 0 && box_p != nullptr && body_x != nullptr && body_v != nullptr);
    if (check_boxes && box_aabb != nullptr) {{
        const real_t* ab = box_aabb + e * 6;
        if (rx + L + blade_radius < ab[0] || rx - L - blade_radius > ab[3] ||
            ry + L + blade_radius < ab[1] || ry - L - blade_radius > ab[4]) {{
            check_boxes = false;
        }}
    }}
    bool check_strips = (N_sc > 0 && sc_a != nullptr && sc_b != nullptr && body_x != nullptr && body_v != nullptr);
    if (check_strips && strip_aabb != nullptr) {{
        const real_t* ab = strip_aabb + e * 6;
        if (rx + L + blade_radius < ab[0] || rx - L - blade_radius > ab[3] ||
            ry + L + blade_radius < ab[1] || ry - L - blade_radius > ab[4]) {{
            check_strips = false;
        }}
    }}

    real_t w_avg_scale = dt_sub / r_max(dt_wrench, R(1e-12));

    // Evaluate nodal contacts for nodes m = 1..GRASS_M
    for (int m = 1; m <= GRASS_M; ++m) {{
        real_t pm[3] = {{px[m][0], px[m][1], px[m][2]}};
        real_t vm[3] = {{vx[m][0], vx[m][1], vx[m][2]}};

        // Soil surface non-penetration floor on blade node (prevents clipping underground)
        real_t z_loc = grass_query_soil_z(pm[0], pm[1], e, nx_s, ny_s, ox_s, oy_s, inv_dx_s, inv_dy_s, z0, soil_z);
        real_t pen_floor = (z_loc + R(0.001)) - pm[2];
        if (pen_floor > R(0.0)) {{
            F_node[m][2] += r_max(R(0.0), k_contact * pen_floor - c_contact * vm[2]);
        }}

        // Spheres (N_b)
        if (N_b > 0 && body_r != nullptr && body_x != nullptr && body_v != nullptr) {{
            for (int b = 0; b < N_b; ++b) {{
                int b_idx = e * N_b + b;
                real_t rb = body_r[b_idx];
                if (rb <= R(0.0)) continue;
                const real_t* bx = body_x + b_idx * 3;
                real_t r_sum = rb + blade_radius;
                real_t d_v[3] = {{pm[0] - bx[0], pm[1] - bx[1], pm[2] - bx[2]}};
                real_t d2 = dot3(d_v, d_v);
                if (d2 >= r_sum * r_sum) continue;
                real_t dist = r_sqrt(d2);
                real_t n[3] = {{
                    (dist > EPS_PIVOT) ? (d_v[0] / dist) : R(0.0),
                    (dist > EPS_PIVOT) ? (d_v[1] / dist) : R(0.0),
                    (dist > EPS_PIVOT) ? (d_v[2] / dist) : R(1.0)
                }};
                real_t pen = r_sum - dist;
                const real_t* bv = body_v + b_idx * 6;
                real_t p_surf[3] = {{bx[0] + rb * n[0], bx[1] + rb * n[1], bx[2] + rb * n[2]}};
                real_t r_lev[3] = {{p_surf[0] - bx[0], p_surf[1] - bx[1], p_surf[2] - bx[2]}};
                real_t wxr[3]; cross3(bv + 3, r_lev, wxr);
                real_t v_b[3] = {{bv[0] + wxr[0], bv[1] + wxr[1], bv[2] + wxr[2]}};
                real_t vrel[3] = {{vm[0] - v_b[0], vm[1] - v_b[1], vm[2] - v_b[2]}};
                real_t vn = dot3(vrel, n);
                real_t fn = r_max(R(0.0), k_contact * pen - c_contact * vn);
                if (fn <= R(0.0)) continue;
                real_t vt[3] = {{vrel[0] - vn * n[0], vrel[1] - vn * n[1], vrel[2] - vn * n[2]}};
                real_t vt_mag = norm3(vt);
                real_t F_c[3] = {{fn * n[0], fn * n[1], fn * n[2]}};
                if (vt_mag > EPS_PIVOT && mu_stem > R(0.0)) {{
                    real_t ft_mag = r_min(mu_stem * fn, c_contact * R(0.8) * vt_mag);
                    real_t sc = -ft_mag / vt_mag;
                    F_c[0] += sc * vt[0]; F_c[1] += sc * vt[1]; F_c[2] += sc * vt[2];
                }}
                F_node[m][0] += F_c[0]; F_node[m][1] += F_c[1]; F_node[m][2] += F_c[2];
                real_t F_to_b[3] = {{-F_c[0] * w_avg_scale, -F_c[1] * w_avg_scale, -F_c[2] * w_avg_scale}};
                grass_accum_body_wrench(body_wrench, b_idx, bx, p_surf, F_to_b);
            }}
        }}

        // Capsules (N_c)
        if (N_c > 0 && cap_a != nullptr && cap_b != nullptr && body_x != nullptr && body_v != nullptr) {{
            for (int c = 0; c < N_c; ++c) {{
                int owner = cap_owner[c];
                if (owner < 0 || owner >= N_b) continue;
                real_t rc = cap_r[c];
                if (rc <= R(0.0)) continue;
                int c_idx = e * N_c + c;
                const real_t* ca = cap_a + c_idx * 3;
                const real_t* cb = cap_b + c_idx * 3;
                real_t ab[3] = {{cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]}};
                real_t ap[3] = {{pm[0] - ca[0], pm[1] - ca[1], pm[2] - ca[2]}};
                real_t ab2 = dot3(ab, ab);
                real_t u = (ab2 > EPS_SAFE) ? r_clamp(dot3(ap, ab) / ab2, R(0.0), R(1.0)) : R(0.0);
                real_t closest[3] = {{ca[0] + u * ab[0], ca[1] + u * ab[1], ca[2] + u * ab[2]}};
                real_t r_sum = rc + blade_radius;
                real_t d_v[3] = {{pm[0] - closest[0], pm[1] - closest[1], pm[2] - closest[2]}};
                real_t d2 = dot3(d_v, d_v);
                if (d2 >= r_sum * r_sum) continue;
                real_t dist = r_sqrt(d2);
                real_t n[3] = {{
                    (dist > EPS_PIVOT) ? (d_v[0] / dist) : R(0.0),
                    (dist > EPS_PIVOT) ? (d_v[1] / dist) : R(0.0),
                    (dist > EPS_PIVOT) ? (d_v[2] / dist) : R(1.0)
                }};
                real_t pen = r_sum - dist;
                int b_idx = e * N_b + owner;
                const real_t* bx = body_x + b_idx * 3;
                const real_t* bv = body_v + b_idx * 6;
                real_t p_surf[3] = {{closest[0] + rc * n[0], closest[1] + rc * n[1], closest[2] + rc * n[2]}};
                real_t r_lev[3] = {{p_surf[0] - bx[0], p_surf[1] - bx[1], p_surf[2] - bx[2]}};
                real_t wxr[3]; cross3(bv + 3, r_lev, wxr);
                real_t v_b[3] = {{bv[0] + wxr[0], bv[1] + wxr[1], bv[2] + wxr[2]}};
                real_t vrel[3] = {{vm[0] - v_b[0], vm[1] - v_b[1], vm[2] - v_b[2]}};
                real_t vn = dot3(vrel, n);
                real_t fn = r_max(R(0.0), k_contact * pen - c_contact * vn);
                if (fn <= R(0.0)) continue;
                real_t vt[3] = {{vrel[0] - vn * n[0], vrel[1] - vn * n[1], vrel[2] - vn * n[2]}};
                real_t vt_mag = norm3(vt);
                real_t F_c[3] = {{fn * n[0], fn * n[1], fn * n[2]}};
                if (vt_mag > EPS_PIVOT && mu_stem > R(0.0)) {{
                    real_t ft_mag = r_min(mu_stem * fn, c_contact * R(0.8) * vt_mag);
                    real_t sc = -ft_mag / vt_mag;
                    F_c[0] += sc * vt[0]; F_c[1] += sc * vt[1]; F_c[2] += sc * vt[2];
                }}
                F_node[m][0] += F_c[0]; F_node[m][1] += F_c[1]; F_node[m][2] += F_c[2];
                real_t F_to_b[3] = {{-F_c[0] * w_avg_scale, -F_c[1] * w_avg_scale, -F_c[2] * w_avg_scale}};
                grass_accum_body_wrench(body_wrench, b_idx, bx, p_surf, F_to_b);
            }}
        }}

        // Wheel / Plate OBBs (N_box)
        if (check_boxes) {{
            for (int k = 0; k < N_box; ++k) {{
                int owner = (box_owner != nullptr) ? box_owner[k] : -1;
                if (owner < 0 || owner >= N_b) continue;
                int k_idx = e * N_box + k;
                const real_t* bp = box_p + k_idx * 3;
                const real_t* bh = box_h + k * 3;
                real_t r_bound = bh[0] + bh[1] + bh[2] + blade_radius;
                real_t dpx = pm[0] - bp[0], dpy = pm[1] - bp[1], dpz = pm[2] - bp[2];
                if (dpx * dpx + dpy * dpy + dpz * dpz >= r_bound * r_bound) continue;

                real_t n[3], p_surf[3], tx[3], ty[3];
                real_t pen = R(0.0);
                bool x_tan = true;
                if (!grass_obb_closest_hit(
                        pm, blade_radius, bp, box_q + k_idx * 4, bh,
                        n, p_surf, &pen, tx, ty, &x_tan)) {{
                    continue;
                }}
                if (pen <= R(0.0)) continue;

                int b_idx = e * N_b + owner;
                const real_t* bx = body_x + b_idx * 3;
                const real_t* bv = body_v + b_idx * 6;
                real_t r_lev[3] = {{p_surf[0] - bx[0], p_surf[1] - bx[1], p_surf[2] - bx[2]}};
                real_t wxr[3]; cross3(bv + 3, r_lev, wxr);
                real_t v_b[3] = {{bv[0] + wxr[0], bv[1] + wxr[1], bv[2] + wxr[2]}};
                real_t vrel[3] = {{vm[0] - v_b[0], vm[1] - v_b[1], vm[2] - v_b[2]}};
                real_t vn = dot3(vrel, n);
                real_t fn = r_max(R(0.0), k_contact * pen - c_contact * vn);
                if (fn <= R(0.0)) continue;

                real_t vt[3] = {{vrel[0] - vn * n[0], vrel[1] - vn * n[1], vrel[2] - vn * n[2]}};
                real_t vt_mag = norm3(vt);
                real_t F_c[3] = {{fn * n[0], fn * n[1], fn * n[2]}};
                if (vt_mag > EPS_PIVOT && mu_stem > R(0.0)) {{
                    real_t ft_mag = r_min(mu_stem * fn, c_contact * R(0.8) * vt_mag);
                    real_t sc = -ft_mag / vt_mag;
                    F_c[0] += sc * vt[0]; F_c[1] += sc * vt[1]; F_c[2] += sc * vt[2];
                }}
                F_node[m][0] += F_c[0]; F_node[m][1] += F_c[1]; F_node[m][2] += F_c[2];
                real_t F_to_b[3] = {{-F_c[0] * w_avg_scale, -F_c[1] * w_avg_scale, -F_c[2] * w_avg_scale}};
                grass_accum_body_wrench(body_wrench, b_idx, bx, p_surf, F_to_b);
            }}
        }}

        // Dual-owner spring-steel strip capsules (N_sc)
        if (check_strips) {{
            for (int c = 0; c < N_sc; ++c) {{
                int oa = sc_oa[c], ob = sc_ob[c];
                if (oa < 0 || oa >= N_b || ob < 0 || ob >= N_b) continue;
                real_t rc = sc_r[c];
                if (rc <= R(0.0)) continue;
                int c_idx = e * N_sc + c;
                const real_t* ca = sc_a + c_idx * 3;
                const real_t* cb = sc_b + c_idx * 3;
                real_t r_sum = rc + blade_radius;
                if (pm[0] < r_min(ca[0], cb[0]) - r_sum || pm[0] > r_max(ca[0], cb[0]) + r_sum ||
                    pm[1] < r_min(ca[1], cb[1]) - r_sum || pm[1] > r_max(ca[1], cb[1]) + r_sum ||
                    pm[2] < r_min(ca[2], cb[2]) - r_sum || pm[2] > r_max(ca[2], cb[2]) + r_sum) {{
                    continue;
                }}
                real_t ab[3] = {{cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]}};
                real_t ap[3] = {{pm[0] - ca[0], pm[1] - ca[1], pm[2] - ca[2]}};
                real_t ab2 = dot3(ab, ab);
                real_t u_seg = (ab2 > EPS_SAFE) ? r_clamp(dot3(ap, ab) / ab2, R(0.0), R(1.0)) : R(0.0);
                real_t closest[3] = {{ca[0] + u_seg * ab[0], ca[1] + u_seg * ab[1], ca[2] + u_seg * ab[2]}};
                real_t d_v[3] = {{pm[0] - closest[0], pm[1] - closest[1], pm[2] - closest[2]}};
                real_t d2 = dot3(d_v, d_v);
                if (d2 >= r_sum * r_sum) continue;

                real_t dist = r_sqrt(d2);
                real_t n[3] = {{
                    (dist > EPS_PIVOT) ? (d_v[0] / dist) : R(0.0),
                    (dist > EPS_PIVOT) ? (d_v[1] / dist) : R(0.0),
                    (dist > EPS_PIVOT) ? (d_v[2] / dist) : R(1.0)
                }};
                real_t pen = r_sum - dist;
                real_t u = sc_u0[c] + u_seg * (sc_u1[c] - sc_u0[c]);
                real_t wa = R(1.0) - u, wb = u;
                int ba_idx = e * N_b + oa, bb_idx = e * N_b + ob;
                const real_t* bxa = body_x + ba_idx * 3;
                const real_t* bva = body_v + ba_idx * 6;
                const real_t* bxb = body_x + bb_idx * 3;
                const real_t* bvb = body_v + bb_idx * 6;
                real_t ra_c[3] = {{closest[0] - bxa[0], closest[1] - bxa[1], closest[2] - bxa[2]}};
                real_t rb_c[3] = {{closest[0] - bxb[0], closest[1] - bxb[1], closest[2] - bxb[2]}};
                real_t wra[3], wrb[3];
                cross3(bva + 3, ra_c, wra); cross3(bvb + 3, rb_c, wrb);
                real_t v_cp[3] = {{
                    wa * (bva[0] + wra[0]) + wb * (bvb[0] + wrb[0]),
                    wa * (bva[1] + wra[1]) + wb * (bvb[1] + wrb[1]),
                    wa * (bva[2] + wra[2]) + wb * (bvb[2] + wrb[2])
                }};
                real_t vrel[3] = {{vm[0] - v_cp[0], vm[1] - v_cp[1], vm[2] - v_cp[2]}};
                real_t vn = dot3(vrel, n);
                real_t fn = r_max(R(0.0), k_contact * pen - c_contact * vn);
                if (fn <= R(0.0)) continue;
                real_t vt[3] = {{vrel[0] - vn * n[0], vrel[1] - vn * n[1], vrel[2] - vn * n[2]}};
                real_t vt_mag = norm3(vt);
                real_t F_c[3] = {{fn * n[0], fn * n[1], fn * n[2]}};
                if (vt_mag > EPS_PIVOT && mu_stem > R(0.0)) {{
                    real_t ft_mag = r_min(mu_stem * fn, c_contact * R(0.8) * vt_mag);
                    real_t sc = -ft_mag / vt_mag;
                    F_c[0] += sc * vt[0]; F_c[1] += sc * vt[1]; F_c[2] += sc * vt[2];
                }}
                F_node[m][0] += F_c[0]; F_node[m][1] += F_c[1]; F_node[m][2] += F_c[2];
                real_t F_neg[3] = {{-F_c[0] * w_avg_scale, -F_c[1] * w_avg_scale, -F_c[2] * w_avg_scale}};
                real_t Fa[3] = {{wa * F_neg[0], wa * F_neg[1], wa * F_neg[2]}};
                real_t Fb[3] = {{wb * F_neg[0], wb * F_neg[1], wb * F_neg[2]}};
                grass_accum_body_wrench(body_wrench, ba_idx, bxa, closest, Fa);
                grass_accum_body_wrench(body_wrench, bb_idx, bxb, closest, Fb);
            }}
        }}
    }}

    // Exact principle of virtual work: Q_j = sum_{{k >= j}} l_seg * J_k^T * (sum_{{m >= k+1}} F_m)
    real_t Qx[GRASS_M], Qy[GRASS_M];
    real_t Rf[3] = {{R(0.0), R(0.0), R(0.0)}};
    real_t acc_qx = R(0.0), acc_qy = R(0.0);
    for (int k = GRASS_M - 1; k >= 0; --k) {{
        Rf[0] += F_node[k + 1][0];
        Rf[1] += F_node[k + 1][1];
        Rf[2] += F_node[k + 1][2];
        acc_qx += l_seg * (J0[k][0] * Rf[0] + J0[k][1] * Rf[1] + J0[k][2] * Rf[2]);
        acc_qy += l_seg * (J1[k][0] * Rf[0] + J1[k][1] * Rf[1] + J1[k][2] * Rf[2]);
        Qx[k] = acc_qx;
        Qy[k] = acc_qy;
    }}

    // Gauss-midpoint calibrated discrete bending stiffness + implicit backward-Euler hinge step
    real_t eta_m = R(1.0) + R(0.5) / ((real_t)GRASS_M * (real_t)GRASS_M);
    real_t k_int = eta_m * ei / r_max(l_seg, EPS_SAFE);
    real_t m_node = blade_mass_kg / (real_t)GRASS_M;

    real_t cum_x = R(0.0), cum_y = R(0.0);
    #pragma unroll
    for (int k = 0; k < GRASS_M; ++k) {{
        real_t kj = (k == 0) ? (R(2.0) * k_int) : k_int;
        real_t rem = (real_t)(GRASS_M - k);
        real_t Ij = r_max(m_node * l_seg * l_seg * (rem * rem * rem) / R(3.0), R(4e-9));
        real_t cj = R(2.0) * hinge_damp_ratio * r_sqrt(kj * Ij);

        real_t dpx = dpsi[state_base + k * 2 + 0];
        real_t dpy = dpsi[state_base + k * 2 + 1];
        real_t dpvx = dpsi_dot[state_base + k * 2 + 0];
        real_t dpvy = dpsi_dot[state_base + k * 2 + 1];
        real_t natx = dpsi_nat[nat_base + k * 2 + 0];
        real_t naty = dpsi_nat[nat_base + k * 2 + 1];
        real_t plx = dpsi_pl[state_base + k * 2 + 0];
        real_t ply = dpsi_pl[state_base + k * 2 + 1];

        real_t ex = dpx - natx - plx;
        real_t ey = dpy - naty - ply;
        real_t inv_I = R(1.0) / Ij;
        real_t denom = R(1.0) + dt_sub * inv_I * (cj + dt_sub * kj);

        real_t nvx = (dpvx + dt_sub * inv_I * (Qx[k] - kj * ex)) / denom;
        real_t nvy = (dpvy + dt_sub * inv_I * (Qy[k] - kj * ey)) / denom;
        nvx = r_isfinite(nvx) ? r_clamp(nvx, R(-45.0), R(45.0)) : R(0.0);
        nvy = r_isfinite(nvy) ? r_clamp(nvy, R(-45.0), R(45.0)) : R(0.0);
        real_t npx = dpx + dt_sub * nvx;
        real_t npy = dpy + dt_sub * nvy;
        if (!r_isfinite(npx)) npx = natx;
        if (!r_isfinite(npy)) npy = naty;

        // Mild plastic creasing past yield threshold (capped so grass rebounds strongly behind wheels)
        if (plastic_gain > R(0.0)) {{
            real_t defx = npx - natx;
            real_t defy = npy - naty;
            real_t def_mag = r_sqrt(defx * defx + defy * defy);
            real_t yield_k = plastic_yield_rad / (real_t)GRASS_M;
            if (def_mag > yield_k && def_mag > EPS_SAFE) {{
                real_t target_pl_mag = r_min(plastic_max_frac * def_mag, (def_mag - yield_k) * R(0.45));
                real_t tx_pl = target_pl_mag * (defx / def_mag);
                real_t ty_pl = target_pl_mag * (defy / def_mag);
                real_t alpha_pl = r_min(R(1.0), plastic_gain * dt_sub);
                plx += alpha_pl * (tx_pl - plx);
                ply += alpha_pl * (ty_pl - ply);
                dpsi_pl[state_base + k * 2 + 0] = plx;
                dpsi_pl[state_base + k * 2 + 1] = ply;
            }}
        }}

        // Prevent cumulative blade angle from folding below horizontal ground
        real_t next_cx = cum_x + npx;
        real_t next_cy = cum_y + npy;
        real_t next_mag = r_sqrt(next_cx * next_cx + next_cy * next_cy);
        if (next_mag > max_tilt_rad && next_mag > EPS_SAFE) {{
            real_t sc = max_tilt_rad / next_mag;
            next_cx *= sc; next_cy *= sc;
            npx = next_cx - cum_x;
            npy = next_cy - cum_y;
            nvx *= R(0.4); nvy *= R(0.4);
        }}
        cum_x = next_cx; cum_y = next_cy;

        dpsi[state_base + k * 2 + 0] = npx;
        dpsi[state_base + k * 2 + 1] = npy;
        dpsi_dot[state_base + k * 2 + 0] = nvx;
        dpsi_dot[state_base + k * 2 + 1] = nvy;
    }}
}}

// Kernel 3: Low-register 64-thread register-resident multi-substep/multi-frame fused grass kernel.
// Eliminates global DRAM round-trips, hoists hinge integration constants outside the substep loop,
// uses scalar forward kinematics + symmetric 5-entry Jacobian, and skips soil_z reads when flat.
extern "C" __global__ __launch_bounds__(64, 4) void grass_blades_fused_kernel(
    int B, int N, int n_sub_inner,
    real_t dt_sub,
    int nx_s, int ny_s,
    real_t ox_s, real_t oy_s, real_t inv_dx_s, real_t inv_dy_s, real_t z0,
    real_t blade_mass_kg,
    real_t hinge_damp_ratio,
    real_t k_contact, real_t c_contact,
    real_t plastic_yield_rad, real_t plastic_gain, real_t plastic_max_frac,
    real_t max_tilt_rad,
    int has_ext_tip,
    int soil_flat,
    const real_t* __restrict__ ext_tip_force,
    const real_t* __restrict__ root_xy,
    const real_t* __restrict__ blade_len,
    const real_t* __restrict__ blade_ei,
    const real_t* __restrict__ dpsi_nat,
    const real_t* __restrict__ soil_z,
    real_t* __restrict__ dpsi,
    real_t* __restrict__ dpsi_dot,
    real_t* __restrict__ dpsi_pl
) {{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int i = idx - e * N;

    real_t rx = root_xy[i * 2 + 0];
    real_t ry = root_xy[i * 2 + 1];
    real_t rz = soil_flat ? z0 : grass_query_soil_z(rx, ry, e, nx_s, ny_s, ox_s, oy_s, inv_dx_s, inv_dy_s, z0, soil_z);
    real_t L = blade_len[i];
    real_t l_seg = L / (real_t)GRASS_M;
    real_t ei = blade_ei[i];

    int state_base = idx * GRASS_M * 2;
    int nat_base = i * GRASS_M * 2;

    real_t dp_x[GRASS_M], dp_y[GRASS_M];
    real_t dv_x[GRASS_M], dv_y[GRASS_M];
    real_t pl_x[GRASS_M], pl_y[GRASS_M];

    #pragma unroll
    for (int k = 0; k < GRASS_M; ++k) {{
        dp_x[k] = dpsi[state_base + k * 2 + 0];
        dp_y[k] = dpsi[state_base + k * 2 + 1];
        dv_x[k] = dpsi_dot[state_base + k * 2 + 0];
        dv_y[k] = dpsi_dot[state_base + k * 2 + 1];
        pl_x[k] = dpsi_pl[state_base + k * 2 + 0];
        pl_y[k] = dpsi_pl[state_base + k * 2 + 1];
    }}

    real_t f_ext0 = R(0.0), f_ext1 = R(0.0), f_ext2 = R(0.0);
    if (has_ext_tip && ext_tip_force != nullptr) {{
        f_ext0 = ext_tip_force[idx * 3 + 0];
        f_ext1 = ext_tip_force[idx * 3 + 1];
        f_ext2 = ext_tip_force[idx * 3 + 2];
    }}

    real_t eta_m = R(1.0) + R(0.5) / ((real_t)GRASS_M * (real_t)GRASS_M);
    real_t k_int = eta_m * ei / r_max(l_seg, EPS_SAFE);
    real_t m_node = blade_mass_kg / (real_t)GRASS_M;
    real_t yield_k = plastic_yield_rad / (real_t)GRASS_M;
    real_t alpha_pl = r_min(R(1.0), plastic_gain * dt_sub);
    bool do_plastic = (plastic_gain > R(0.0));

    // Hoist loop-invariant hinge stiffness / damping / implicit Euler factors out of the substep loop
    real_t v_fac[GRASS_M], q_fac[GRASS_M];
    #pragma unroll
    for (int k = 0; k < GRASS_M; ++k) {{
        real_t kj = (k == 0) ? (R(2.0) * k_int) : k_int;
        real_t rem = (real_t)(GRASS_M - k);
        real_t Ij = r_max(m_node * l_seg * l_seg * (rem * rem * rem) / R(3.0), R(4e-9));
        real_t cj = R(2.0) * hinge_damp_ratio * r_sqrt(kj * Ij);
        real_t inv_I = R(1.0) / Ij;
        real_t vf = R(1.0) / (R(1.0) + dt_sub * inv_I * (cj + dt_sub * kj));
        v_fac[k] = vf;
        q_fac[k] = (dt_sub * inv_I) * vf;
    }}

    for (int sub = 0; sub < n_sub_inner; ++sub) {{
        real_t j00[GRASS_M], j01[GRASS_M], j11[GRASS_M], j02[GRASS_M], j12[GRASS_M];
        real_t Fz_node[GRASS_M];

        real_t px_c = rx, py_c = ry, pz_c = rz, vz_c = R(0.0);
        real_t psi_x = R(0.0), psi_y = R(0.0);
        real_t psid_x = R(0.0), psid_y = R(0.0);

        #pragma unroll
        for (int k = 0; k < GRASS_M; ++k) {{
            psi_x += dp_x[k]; psi_y += dp_y[k];
            psid_x += dv_x[k]; psid_y += dv_y[k];

            real_t tk[3], J0k[3], J1k[3];
            grass_exp_s2(psi_x, psi_y, tk, J0k, J1k);
            j00[k] = J0k[0];
            j01[k] = J0k[1];
            j11[k] = J1k[1];
            j02[k] = J0k[2];
            j12[k] = J1k[2];

            px_c += l_seg * tk[0];
            py_c += l_seg * tk[1];
            pz_c += l_seg * tk[2];
            vz_c += l_seg * (J0k[2] * psid_x + J1k[2] * psid_y);

            real_t z_loc = soil_flat ? z0 : grass_query_soil_z(
                px_c, py_c, e, nx_s, ny_s, ox_s, oy_s, inv_dx_s, inv_dy_s, z0, soil_z
            );
            real_t pen_floor = (z_loc + R(0.001)) - pz_c;
            Fz_node[k] = (pen_floor > R(0.0)) ? r_max(R(0.0), k_contact * pen_floor - c_contact * vz_c) : R(0.0);
        }}

        real_t Qx[GRASS_M], Qy[GRASS_M];
        real_t Rf0 = f_ext0, Rf1 = f_ext1, Rf2 = f_ext2;
        real_t acc_qx = R(0.0), acc_qy = R(0.0);
        for (int k = GRASS_M - 1; k >= 0; --k) {{
            Rf2 += Fz_node[k];
            acc_qx += l_seg * (j00[k] * Rf0 + j01[k] * Rf1 + j02[k] * Rf2);
            acc_qy += l_seg * (j01[k] * Rf0 + j11[k] * Rf1 + j12[k] * Rf2);
            Qx[k] = acc_qx;
            Qy[k] = acc_qy;
        }}

        real_t cum_x = R(0.0), cum_y = R(0.0);
        #pragma unroll
        for (int k = 0; k < GRASS_M; ++k) {{
            real_t kj = (k == 0) ? (R(2.0) * k_int) : k_int;
            real_t natx = dpsi_nat[nat_base + k * 2 + 0];
            real_t naty = dpsi_nat[nat_base + k * 2 + 1];
            real_t ex = dp_x[k] - natx - pl_x[k];
            real_t ey = dp_y[k] - naty - pl_y[k];

            real_t nvx = dv_x[k] * v_fac[k] + q_fac[k] * (Qx[k] - kj * ex);
            real_t nvy = dv_y[k] * v_fac[k] + q_fac[k] * (Qy[k] - kj * ey);
            nvx = r_isfinite(nvx) ? r_clamp(nvx, R(-45.0), R(45.0)) : R(0.0);
            nvy = r_isfinite(nvy) ? r_clamp(nvy, R(-45.0), R(45.0)) : R(0.0);
            real_t npx = dp_x[k] + dt_sub * nvx;
            real_t npy = dp_y[k] + dt_sub * nvy;
            if (!r_isfinite(npx)) npx = natx;
            if (!r_isfinite(npy)) npy = naty;

            if (do_plastic) {{
                real_t defx = npx - natx;
                real_t defy = npy - naty;
                real_t def_mag = r_sqrt(defx * defx + defy * defy);
                if (def_mag > yield_k && def_mag > EPS_SAFE) {{
                    real_t target_pl_mag = r_min(plastic_max_frac * def_mag, (def_mag - yield_k) * R(0.45));
                    real_t inv_dm = target_pl_mag / def_mag;
                    pl_x[k] += alpha_pl * (defx * inv_dm - pl_x[k]);
                    pl_y[k] += alpha_pl * (defy * inv_dm - pl_y[k]);
                }}
            }}

            real_t next_cx = cum_x + npx;
            real_t next_cy = cum_y + npy;
            real_t next_mag = r_sqrt(next_cx * next_cx + next_cy * next_cy);
            if (next_mag > max_tilt_rad && next_mag > EPS_SAFE) {{
                real_t sc = max_tilt_rad / next_mag;
                next_cx *= sc; next_cy *= sc;
                npx = next_cx - cum_x;
                npy = next_cy - cum_y;
                nvx *= R(0.4); nvy *= R(0.4);
            }}
            cum_x = next_cx; cum_y = next_cy;
            dp_x[k] = npx; dp_y[k] = npy;
            dv_x[k] = nvx; dv_y[k] = nvy;
        }}
    }}

    #pragma unroll
    for (int k = 0; k < GRASS_M; ++k) {{
        dpsi[state_base + k * 2 + 0] = dp_x[k];
        dpsi[state_base + k * 2 + 1] = dp_y[k];
        dpsi_dot[state_base + k * 2 + 0] = dv_x[k];
        dpsi_dot[state_base + k * 2 + 1] = dv_y[k];
        if (do_plastic) {{
            dpsi_pl[state_base + k * 2 + 0] = pl_x[k];
            dpsi_pl[state_base + k * 2 + 1] = pl_y[k];
        }}
    }}
}}
"""
    return preamble + body


class GrassTurfGpuSolver:
    """Batched NVRTC GPU 3D Cosserat grass canopy + Bekker-Wong root-mat soil solver."""

    BLOCK_THREADS: int = 256

    def __init__(
        self,
        root_xy: torch.Tensor,
        blade_len: torch.Tensor,
        blade_width: torch.Tensor,
        blade_ei: torch.Tensor,
        *,
        blade_yaw: torch.Tensor | None = None,
        dpsi_nat: torch.Tensor | None = None,
        num_segments: int = 4,
        batch: int = 1,
        dt: float = 0.002,
        substeps: int = 6,
        soil_x_range: tuple[float, float] = (-1.6, 0.2),
        soil_y_range: tuple[float, float] = (-0.25, 0.25),
        soil_grid_dims: tuple[int, int] = (180, 56),
        soil_z0: float = 0.0,
        bw_k: float = 5.0e5,
        bw_n: float = 0.85,
        soil_damp: float = 1.6e4,
        soil_col_mass_per_m2: float = 32.0,
        mat_k_restore: float = 1.8e4,
        mat_damp: float = 1.6e3,
        plastic_yield_m: float = 0.0012,
        plastic_ratio: float = 0.35,
        max_sink_m: float = 0.022,
        soil_mu: float = 0.85,
        blade_radius: float = 0.0022,
        blade_mass_kg: float = 0.00035,
        hinge_damp_ratio: float = 1.15,
        k_contact: float = 42.0,
        c_contact: float = 0.45,
        mu_stem: float = 0.42,
        plastic_yield_rad: float = 0.55,
        plastic_gain: float = 6.0,
        plastic_max_frac: float = 0.22,
        max_tilt_rad: float = 1.48,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype = torch.float32,
        use_rust_driver: bool = True,
    ):
        if not is_gpu_nvrtc_available():
            raise RuntimeError('CUDA GPU + NVRTC runtime required for GrassTurfGpuSolver')
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f'dtype must be float32 or float64, got {dtype}')

        self.device = torch.device(device)
        if self.device.type != 'cuda':
            self.device = torch.device('cuda')
        self.dtype = dtype
        self.batch = int(batch)
        self.dt = float(dt)
        self.substeps = max(1, int(substeps))
        self.M = max(1, min(int(num_segments), 12))

        self.root_xy = torch.as_tensor(root_xy, device=self.device, dtype=self.dtype).reshape(-1, 2).contiguous()
        self.N = int(self.root_xy.shape[0])
        self.blade_len = torch.as_tensor(blade_len, device=self.device, dtype=self.dtype).reshape(self.N).contiguous()
        self.blade_width = torch.as_tensor(blade_width, device=self.device, dtype=self.dtype).reshape(self.N).contiguous()
        self.blade_ei = torch.as_tensor(blade_ei, device=self.device, dtype=self.dtype).reshape(self.N).contiguous()
        if blade_yaw is None:
            self.blade_yaw = torch.zeros((self.N,), device=self.device, dtype=self.dtype)
        else:
            self.blade_yaw = torch.as_tensor(blade_yaw, device=self.device, dtype=self.dtype).reshape(self.N).contiguous()

        if dpsi_nat is None:
            self.dpsi_nat = torch.zeros((self.N, self.M, 2), device=self.device, dtype=self.dtype)
        else:
            self.dpsi_nat = torch.as_tensor(dpsi_nat, device=self.device, dtype=self.dtype).reshape(self.N, self.M, 2).contiguous()

        # Root-mat grid metadata
        self.soil_x_range = (float(soil_x_range[0]), float(soil_x_range[1]))
        self.soil_y_range = (float(soil_y_range[0]), float(soil_y_range[1]))
        self.nx_s = max(2, int(soil_grid_dims[0]))
        self.ny_s = max(2, int(soil_grid_dims[1]))
        self.soil_z0 = float(soil_z0)
        self.dx_s = (self.soil_x_range[1] - self.soil_x_range[0]) / float(self.nx_s)
        self.dy_s = (self.soil_y_range[1] - self.soil_y_range[0]) / float(self.ny_s)
        self.ox_s = self.soil_x_range[0]
        self.oy_s = self.soil_y_range[0]
        self.inv_dx_s = 1.0 / max(self.dx_s, 1e-9)
        self.inv_dy_s = 1.0 / max(self.dy_s, 1e-9)

        self.bw_k = float(bw_k)
        self.bw_n = float(bw_n)
        self.soil_damp = float(soil_damp)
        self.soil_col_mass_per_m2 = float(soil_col_mass_per_m2)
        self.mat_k_restore = float(mat_k_restore)
        self.mat_damp = float(mat_damp)
        self.plastic_yield_m = float(plastic_yield_m)
        self.plastic_ratio = float(plastic_ratio)
        self.max_sink_m = float(max_sink_m)
        self.soil_mu = float(soil_mu)

        self.blade_radius = float(blade_radius)
        self.blade_mass_kg = float(blade_mass_kg)
        self.hinge_damp_ratio = float(hinge_damp_ratio)
        self.k_contact = float(k_contact)
        self.c_contact = float(c_contact)
        self.mu_stem = float(mu_stem)
        self.plastic_yield_rad = float(plastic_yield_rad)
        self.plastic_gain = float(plastic_gain)
        self.plastic_max_frac = float(plastic_max_frac)
        self.max_tilt_rad = float(max_tilt_rad)

        # Persistent batched state tensors
        self.soil_z = torch.full((self.batch, self.nx_s, self.ny_s), self.soil_z0, device=self.device, dtype=self.dtype)
        self.soil_vz = torch.zeros((self.batch, self.nx_s, self.ny_s), device=self.device, dtype=self.dtype)
        self.soil_pl = torch.zeros((self.batch, self.nx_s, self.ny_s), device=self.device, dtype=self.dtype)
        self.dpsi = self.dpsi_nat[None].expand(self.batch, self.N, self.M, 2).clone().contiguous()
        self.dpsi_dot = torch.zeros((self.batch, self.N, self.M, 2), device=self.device, dtype=self.dtype)
        self.dpsi_pl = torch.zeros((self.batch, self.N, self.M, 2), device=self.device, dtype=self.dtype)

        use_fp64 = self.dtype == torch.float64
        src = _generate_grass_cuda_source(self.M, use_fp64)
        self._cuda_src = src
        self._use_fp64 = use_fp64
        self._soil_flat = True
        self._mod = _compile_continuum_module(
            src,
            'fg_grass_v4',
            use_fp64=use_fp64,
            kernel_names=(
                'grass_rootmat_soil_kernel',
                'grass_blades_kernel',
                'grass_blades_fused_kernel',
            ),
        )
        self._c_scalar = ctypes.c_double if use_fp64 else ctypes.c_float
        self._rust_driver = None
        if use_rust_driver:
            try:
                from flexgraph.rust_core import RustGrassGpuDriver, is_rust_terrain_gpu_available

                if is_rust_terrain_gpu_available():
                    dev_ord = int(self.device.index or 0)
                    self._rust_driver = RustGrassGpuDriver(
                        src,
                        f'fg_grass_v4_m{self.M}_{"f64" if use_fp64 else "f32"}',
                        is_fp64=use_fp64,
                        device_ordinal=dev_ord,
                    )
            except Exception:
                self._rust_driver = None

    def reset(self) -> None:
        self._soil_flat = True
        self.soil_z.fill_(self.soil_z0)
        self.soil_vz.zero_()
        self.soil_pl.zero_()
        self.dpsi.copy_(self.dpsi_nat[None].expand(self.batch, self.N, self.M, 2))
        self.dpsi_dot.zero_()
        self.dpsi_pl.zero_()

    def reset_envs(self, env_mask: torch.Tensor | Sequence[bool] | None) -> None:
        if env_mask is None:
            self.reset()
            return
        m2 = torch.as_tensor(env_mask, device=self.device, dtype=torch.bool).reshape(self.batch, 1, 1)
        m4 = m2.unsqueeze(-1)
        self.soil_z.copy_(torch.where(m2, torch.full_like(self.soil_z, self.soil_z0), self.soil_z))
        self.soil_vz.copy_(torch.where(m2, torch.zeros_like(self.soil_vz), self.soil_vz))
        self.soil_pl.copy_(torch.where(m2, torch.zeros_like(self.soil_pl), self.soil_pl))
        nat_exp = self.dpsi_nat[None].expand(self.batch, self.N, self.M, 2)
        self.dpsi.copy_(torch.where(m4, nat_exp, self.dpsi))
        self.dpsi_dot.copy_(torch.where(m4, torch.zeros_like(self.dpsi_dot), self.dpsi_dot))
        self.dpsi_pl.copy_(torch.where(m4, torch.zeros_like(self.dpsi_pl), self.dpsi_pl))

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
        strip_mu: float = 0.30,
        ext_tip_force: torch.Tensor | None = None,
        include_rootmat_contact: bool = True,
        wrench_out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Advance `n_steps` grass frames via Rust CUDA Graph / fused kernel (or legacy fallback)."""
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
                    ext_tip_force=ext_tip_force,
                    include_rootmat_contact=include_rootmat_contact,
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
            if N_box > 0 and bp is not None and bh is not None:
                pad_b = bh.sum(dim=-1).max() + self.blade_radius + 0.02
                box_aabb = torch.cat((bp.amin(dim=1) - pad_b, bp.amax(dim=1) + pad_b), dim=-1).contiguous()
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
                    pad_s = sc_r.max() + self.blade_radius + 0.02
                    s_lo = torch.minimum(sc_a, sc_b).amin(dim=1) - pad_s
                    s_hi = torch.maximum(sc_a, sc_b).amax(dim=1) + pad_s
                    strip_aabb = torch.cat((s_lo, s_hi), dim=-1).contiguous()
            if wrench_out is not None:
                wrench = wrench_out
            else:
                wrench = torch.zeros((self.batch, N_b, 6), device=self.device, dtype=self.dtype)

        has_ext = 0
        ext_t = None
        if ext_tip_force is not None:
            ext_t = torch.as_tensor(ext_tip_force, device=self.device, dtype=self.dtype)
            if ext_t.ndim == 2:
                ext_t = ext_t[None].expand(self.batch, self.N, 3)
            if ext_t.shape != (self.batch, self.N, 3):
                raise ValueError(f'ext_tip_force must have shape ({self.batch}, {self.N}, 3), got {tuple(ext_t.shape)}')
            ext_t = ext_t.contiguous()
            has_ext = 1

        from flexgraph.rust_core import _FgGrassGpuStepParams

        def _u64(t: torch.Tensor | None) -> int:
            return 0 if t is None else int(t.data_ptr())

        soil_flat_int = 1 if (self._soil_flat and not include_rootmat_contact) else 0
        if include_rootmat_contact and (N_b > 0 or N_box > 0 or N_sc > 0):
            self._soil_flat = False

        params = _FgGrassGpuStepParams(
            batch=self.batch,
            n_blades=self.N,
            nx_s=self.nx_s,
            ny_s=self.ny_s,
            n_sub=n_sub,
            include_rootmat=1 if include_rootmat_contact else 0,
            has_ext_tip=has_ext,
            soil_flat=soil_flat_int,
            _pad_g=0,
            n_b=N_b,
            n_c=N_c,
            n_box=N_box,
            has_aniso=has_aniso,
            n_sc=N_sc,
            dt_sub=dt_sub,
            dt_wrench=dt_tot * float(n_steps_i),
            ox_s=self.ox_s,
            oy_s=self.oy_s,
            dx_s=self.dx_s,
            dy_s=self.dy_s,
            inv_dx_s=self.inv_dx_s,
            inv_dy_s=self.inv_dy_s,
            soil_z0=self.soil_z0,
            bw_k=self.bw_k,
            bw_n=self.bw_n,
            soil_damp=self.soil_damp,
            soil_col_mass_per_m2=self.soil_col_mass_per_m2,
            mat_k_restore=self.mat_k_restore,
            mat_damp=self.mat_damp,
            plastic_yield_m=self.plastic_yield_m,
            plastic_ratio=self.plastic_ratio,
            max_sink_m=self.max_sink_m,
            soil_mu=self.soil_mu,
            strip_mu=float(strip_mu),
            blade_radius=self.blade_radius,
            blade_mass_kg=self.blade_mass_kg,
            hinge_damp_ratio=self.hinge_damp_ratio,
            k_contact=self.k_contact,
            c_contact=self.c_contact,
            mu_stem=self.mu_stem,
            plastic_yield_rad=self.plastic_yield_rad,
            plastic_gain=self.plastic_gain,
            plastic_max_frac=self.plastic_max_frac,
            max_tilt_rad=self.max_tilt_rad,
            ext_tip_force=_u64(ext_t),
            root_xy=_u64(self.root_xy),
            blade_len=_u64(self.blade_len),
            blade_ei=_u64(self.blade_ei),
            dpsi_nat=_u64(self.dpsi_nat),
            soil_z=_u64(self.soil_z),
            soil_vz=_u64(self.soil_vz),
            soil_pl=_u64(self.soil_pl),
            dpsi=_u64(self.dpsi),
            dpsi_dot=_u64(self.dpsi_dot),
            dpsi_pl=_u64(self.dpsi_pl),
            body_x=_u64(bx),
            body_v=_u64(bv),
            body_r=_u64(br),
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
        strip_mu: float = 0.30,
        ext_tip_force: torch.Tensor | None = None,
        include_rootmat_contact: bool = True,
        wrench_out: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Advance coupled root-mat soil + 3D Cosserat grass canopy over ``dt``."""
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
                ext_tip_force=ext_tip_force,
                include_rootmat_contact=include_rootmat_contact,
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
            if N_box > 0 and bp is not None and bh is not None:
                pad_b = bh.sum(dim=-1).max() + self.blade_radius + 0.02
                box_aabb = torch.cat((bp.amin(dim=1) - pad_b, bp.amax(dim=1) + pad_b), dim=-1).contiguous()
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
                    pad_s = sc_r.max() + self.blade_radius + 0.02
                    s_lo = torch.minimum(sc_a, sc_b).amin(dim=1) - pad_s
                    s_hi = torch.maximum(sc_a, sc_b).amax(dim=1) + pad_s
                    strip_aabb = torch.cat((s_lo, s_hi), dim=-1).contiguous()

            if wrench_out is not None:
                wrench_out.zero_()
                wrench = wrench_out
            else:
                wrench = torch.zeros((self.batch, N_b, 6), device=self.device, dtype=self.dtype)

        has_ext = 0
        ext_t = None
        if ext_tip_force is not None:
            ext_t = torch.as_tensor(ext_tip_force, device=self.device, dtype=self.dtype)
            if ext_t.ndim == 2:
                ext_t = ext_t[None].expand(self.batch, self.N, 3)
            if ext_t.shape != (self.batch, self.N, 3):
                raise ValueError(f'ext_tip_force must have shape ({self.batch}, {self.N}, 3), got {tuple(ext_t.shape)}')
            ext_t = ext_t.contiguous()
            has_ext = 1

        n_cells = self.batch * self.nx_s * self.ny_s
        n_blades = self.batch * self.N
        c_blocks = max(1, (n_cells + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS)
        b_blocks = max(1, (n_blades + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS)

        for _ in range(n_sub):
            if include_rootmat_contact and n_cells > 0:
                self._mod.launch(
                    'grass_rootmat_soil_kernel',
                    (c_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                    [
                        ctypes.c_int(self.batch), ctypes.c_int(self.nx_s), ctypes.c_int(self.ny_s),
                        cs(self.ox_s), cs(self.oy_s), cs(self.dx_s), cs(self.dy_s), cs(self.soil_z0),
                        cs(dt_sub), cs(dt_tot),
                        cs(self.bw_k), cs(self.bw_n), cs(self.soil_damp),
                        cs(self.soil_col_mass_per_m2), cs(self.mat_k_restore), cs(self.mat_damp),
                        cs(self.plastic_yield_m), cs(self.plastic_ratio), cs(self.max_sink_m),
                        ctypes.c_int(N_b), ctypes.c_int(N_box), ctypes.c_int(has_aniso), cs(self.soil_mu),
                        ctypes.c_int(N_sc), cs(strip_mu),
                        _ptr(bx), _ptr(bv),
                        _ptr(bp), _ptr(bq), _ptr(bh), _ptr(bo), _ptr(ba), _ptr(box_aabb),
                        _ptr(sc_a), _ptr(sc_b), _ptr(sc_r), _ptr(sc_oa), _ptr(sc_ob),
                        _ptr(sc_u0), _ptr(sc_u1), _ptr(strip_aabb),
                        _ptr(self.soil_z), _ptr(self.soil_vz), _ptr(self.soil_pl), _ptr(wrench),
                    ],
                )
            if n_blades > 0:
                self._mod.launch(
                    'grass_blades_kernel',
                    (b_blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                    [
                        ctypes.c_int(self.batch), ctypes.c_int(self.N),
                        cs(dt_sub), cs(dt_tot),
                        ctypes.c_int(self.nx_s), ctypes.c_int(self.ny_s),
                        cs(self.ox_s), cs(self.oy_s), cs(self.inv_dx_s), cs(self.inv_dy_s), cs(self.soil_z0),
                        cs(self.blade_radius), cs(self.blade_mass_kg),
                        cs(self.hinge_damp_ratio),
                        cs(self.k_contact), cs(self.c_contact), cs(self.mu_stem),
                        cs(self.plastic_yield_rad), cs(self.plastic_gain), cs(self.plastic_max_frac),
                        cs(self.max_tilt_rad),
                        ctypes.c_int(has_ext), _ptr(ext_t),
                        _ptr(self.root_xy), _ptr(self.blade_len), _ptr(self.blade_ei), _ptr(self.dpsi_nat),
                        _ptr(self.soil_z),
                        ctypes.c_int(N_b), ctypes.c_int(N_c), ctypes.c_int(N_box), ctypes.c_int(N_sc),
                        _ptr(bx), _ptr(bv), _ptr(br),
                        _ptr(ca), _ptr(cb), _ptr(cr), _ptr(co),
                        _ptr(bp), _ptr(bq), _ptr(bh), _ptr(bo), _ptr(box_aabb),
                        _ptr(sc_a), _ptr(sc_b), _ptr(sc_r), _ptr(sc_oa), _ptr(sc_ob),
                        _ptr(sc_u0), _ptr(sc_u1), _ptr(strip_aabb),
                        _ptr(self.dpsi), _ptr(self.dpsi_dot), _ptr(self.dpsi_pl), _ptr(wrench),
                    ],
                )

        return wrench

    def compute_blade_nodes(self) -> torch.Tensor:
        """Compute 3D centerline nodes ``[B, N, M + 1, 3]`` on GPU from ``dpsi`` & ``soil_z``."""
        psi = torch.cumsum(self.dpsi, dim=2)  # [B, N, M, 2]
        phi = torch.linalg.vector_norm(psi, dim=-1).clamp_min(1e-12)
        sinc = torch.where(
            phi < 1e-3,
            1.0 - (phi * phi) / 6.0 + (phi ** 4) / 120.0,
            torch.sin(phi) / phi,
        )
        tx = sinc * psi[..., 0]
        ty = sinc * psi[..., 1]
        tz = torch.cos(phi)
        tang = torch.stack((tx, ty, tz), dim=-1)  # [B, N, M, 3]
        l_seg = (self.blade_len / float(self.M)).view(1, self.N, 1, 1)
        deltas = tang * l_seg

        # Query bilinear root soil_z at root_xy [N, 2]
        fx = ((self.root_xy[:, 0] - self.ox_s) * self.inv_dx_s).clamp(0.0, float(self.nx_s - 1))
        fy = ((self.root_xy[:, 1] - self.oy_s) * self.inv_dy_s).clamp(0.0, float(self.ny_s - 1))
        i0 = torch.floor(fx).long()
        j0 = torch.floor(fy).long()
        i1 = (i0 + 1).clamp_max(self.nx_s - 1)
        j1 = (j0 + 1).clamp_max(self.ny_s - 1)
        wx = (fx - i0.to(self.dtype))[None, :]
        wy = (fy - j0.to(self.dtype))[None, :]
        z00 = self.soil_z[:, i0, j0]
        z10 = self.soil_z[:, i1, j0]
        z01 = self.soil_z[:, i0, j1]
        z11 = self.soil_z[:, i1, j1]
        rz = (1.0 - wx) * ((1.0 - wy) * z00 + wy * z01) + wx * ((1.0 - wy) * z10 + wy * z11)

        p0 = torch.stack((
            self.root_xy[None, :, 0].expand(self.batch, self.N),
            self.root_xy[None, :, 1].expand(self.batch, self.N),
            rz,
        ), dim=-1).unsqueeze(2)  # [B, N, 1, 3]
        nodes_upper = p0 + torch.cumsum(deltas, dim=2)
        return torch.cat((p0, nodes_upper), dim=2)

    @staticmethod
    def build_blade_mesh_topology(
        num_blades: int,
        num_segments: int = 4,
        *,
        u_band: tuple[float, float] = (0.52, 0.96),
        seed: int = 2026,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(faces [N*(2*M-1), 3], uvs [N*(2*M+1), 2])`` for tapered 3D grass ribbons."""
        N = int(num_blades)
        M = int(num_segments)
        v_per_blade = 2 * M + 1
        tris: list[tuple[int, int, int]] = []
        for i in range(N):
            b = i * v_per_blade
            for k in range(M - 1):
                l0, r0 = b + 2 * k, b + 2 * k + 1
                l1, r1 = b + 2 * (k + 1), b + 2 * (k + 1) + 1
                tris.append((l0, r0, r1))
                tris.append((l0, r1, l1))
            l_last, r_last, tip = b + 2 * (M - 1), b + 2 * (M - 1) + 1, b + 2 * M
            tris.append((l_last, r_last, tip))
        faces = np.ascontiguousarray(tris, dtype=np.int32)

        rng = np.random.default_rng(int(seed) + 77)
        u_lo, u_hi = float(u_band[0]), float(u_band[1])
        u_blade = rng.uniform(u_lo, u_hi, size=N).astype(np.float32)
        uvs = np.empty((N * v_per_blade, 2), dtype=np.float32)
        for m in range(M):
            v_m = float(m) / float(M)
            uvs[2 * m::v_per_blade, 0] = u_blade
            uvs[2 * m::v_per_blade, 1] = v_m
            uvs[2 * m + 1::v_per_blade, 0] = u_blade
            uvs[2 * m + 1::v_per_blade, 1] = v_m
        uvs[2 * M::v_per_blade, 0] = u_blade
        uvs[2 * M::v_per_blade, 1] = 0.995
        return faces, uvs

    def build_blade_mesh_verts(self) -> torch.Tensor:
        """Build 3D curved tapered blade mesh vertices ``[B, N*(2*M+1), 3]`` on GPU."""
        nodes = self.compute_blade_nodes()  # [B, N, M+1, 3]
        yaw = self.blade_yaw
        side_xy = torch.stack((-torch.sin(yaw), torch.cos(yaw), torch.zeros_like(yaw)), dim=-1)  # [N, 3]
        side = side_xy.view(1, self.N, 1, 3)

        hw_list: list[torch.Tensor] = []
        verts_cols: list[torch.Tensor] = []
        for m in range(self.M):
            frac = float(m) / float(self.M)
            taper = max(0.18, 1.0 - 0.72 * (frac ** 1.35))
            hw = (0.5 * taper * self.blade_width).view(1, self.N, 1)
            pm = nodes[:, :, m, :]
            verts_cols.append(pm - hw * side[:, :, 0, :])
            verts_cols.append(pm + hw * side[:, :, 0, :])
            hw_list.append(hw)
        verts_cols.append(nodes[:, :, self.M, :])  # tip vertex
        return torch.stack(verts_cols, dim=2).reshape(self.batch, self.N * (2 * self.M + 1), 3).contiguous()

    def tip_positions(self) -> torch.Tensor:
        """Return world tip positions ``[B, N, 3]``."""
        return self.compute_blade_nodes()[:, :, self.M, :]

    def root_positions(self) -> torch.Tensor:
        """Return world root positions ``[B, N, 3]``."""
        return self.compute_blade_nodes()[:, :, 0, :]

    def check_finite(self) -> bool:
        return bool(
            torch.isfinite(self.soil_z).all().item()
            and torch.isfinite(self.soil_vz).all().item()
            and torch.isfinite(self.soil_pl).all().item()
            and torch.isfinite(self.dpsi).all().item()
            and torch.isfinite(self.dpsi_dot).all().item()
            and torch.isfinite(self.dpsi_pl).all().item()
        )
