// Standalone NVRTC CUDA C++ Stable Neo-Hookean Tet FEM VBD + Chebyshev Kernels (Wave 13A).
// Extracted verbatim from `flexgraph.continuum.soft_fem_gpu`.
// Compile with `-DFG_USE_FP64=0` (FP32) or `-DFG_USE_FP64=1` (FP64), strict IEEE arithmetic.
//
// Runtime-tagged `sdf_buf` format matches `wave_ccd_toi.cu` (pass nullptr for empty world).

#ifndef FG_USE_FP64
#define FG_USE_FP64 0
#endif

typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;

#if FG_USE_FP64
typedef double real_t;
#define R(x) ((double)(x))
#define r_sqrt(x) sqrt(x)
#define r_sin(x) sin(x)
#define r_cos(x) cos(x)
#define r_hypot(a, b) hypot(a, b)
#define r_abs(x) fabs(x)
#define r_max(a, b) fmax(a, b)
#define r_min(a, b) fmin(a, b)
#define r_isfinite(x) isfinite(x)
#define EPS_NORM 1e-15
#define EPS_SAFE 1e-12
#define EPS_PIVOT 1e-28
#else
typedef float real_t;
#define R(x) ((float)(x))
#define r_sqrt(x) sqrtf(x)
#define r_sin(x) sinf(x)
#define r_cos(x) cosf(x)
#define r_hypot(a, b) hypotf(a, b)
#define r_abs(x) fabsf(x)
#define r_max(a, b) fmaxf(a, b)
#define r_min(a, b) fminf(a, b)
#define r_isfinite(x) isfinite(x)
#define EPS_NORM 1e-12f
#define EPS_SAFE 1e-9f
#define EPS_PIVOT 1e-18f
#endif

__device__ __forceinline__ real_t r_clamp(real_t x, real_t lo, real_t hi) {
    return r_min(r_max(x, lo), hi);
}

__device__ __forceinline__ void cross3(const real_t a[3], const real_t b[3], real_t out[3]) {
    real_t x = a[1] * b[2] - a[2] * b[1];
    real_t y = a[2] * b[0] - a[0] * b[2];
    real_t z = a[0] * b[1] - a[1] * b[0];
    out[0] = x; out[1] = y; out[2] = z;
}

__device__ __forceinline__ real_t dot3(const real_t a[3], const real_t b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

__device__ __forceinline__ real_t norm3(const real_t a[3]) {
    return r_sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
}

__device__ __forceinline__ void unit3(const real_t a[3], real_t out[3]) {
    real_t n2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
    if (!r_isfinite(n2) || n2 <= EPS_PIVOT) {
        out[0] = R(0.0); out[1] = R(0.0); out[2] = R(1.0);
        return;
    }
    real_t inv = R(1.0) / r_sqrt(n2);
    out[0] = a[0] * inv; out[1] = a[1] * inv; out[2] = a[2] * inv;
}

struct SdfHit {
    real_t phi;
    real_t normal[3];
    real_t arc_s;
    real_t tangent[3];
    int mat_id;
};

__device__ __forceinline__ SdfHit sdf_empty(real_t px) {
    SdfHit h;
    h.phi = R(1e3);
    h.normal[0] = R(0.0); h.normal[1] = R(0.0); h.normal[2] = R(1.0);
    h.arc_s = -px;
    h.tangent[0] = R(-1.0); h.tangent[1] = R(0.0); h.tangent[2] = R(0.0);
    h.mat_id = 0;
    return h;
}

__device__ __forceinline__ SdfHit sdf_heightfield(
    real_t wx, real_t wy, real_t wz,
    real_t sx, real_t sy, real_t amp, real_t kx, real_t ky, real_t z_off, int mat_id
) {
    real_t z_g, dz_dx, dz_dy;
    if (amp != R(0.0)) {
        real_t s_x = r_sin(kx * wx), c_x = r_cos(kx * wx);
        real_t s_y = r_sin(ky * wy), c_y = r_cos(ky * wy);
        z_g = z_off + sx * wx + sy * wy + amp * s_x * c_y;
        dz_dx = sx + amp * kx * c_x * c_y;
        dz_dy = sy - amp * ky * s_x * s_y;
    } else {
        z_g = z_off + sx * wx + sy * wy;
        dz_dx = sx;
        dz_dy = sy;
    }
    real_t raw[3] = {-dz_dx, -dz_dy, R(1.0)};
    SdfHit h;
    unit3(raw, h.normal);
    h.phi = (wz - z_g) * h.normal[2];
    h.arc_s = -wx;
    h.tangent[0] = R(-1.0); h.tangent[1] = R(0.0); h.tangent[2] = R(0.0);
    h.mat_id = mat_id;
    return h;
}

__device__ __forceinline__ SdfHit sdf_box(
    real_t px, real_t py, real_t pz,
    real_t cx, real_t cy, real_t cz,
    real_t bx, real_t by, real_t bz, int mat_id
) {
    real_t hbx = r_max(bx, R(0.0)), hby = r_max(by, R(0.0)), hbz = r_max(bz, R(0.0));
    real_t rx = px - cx, ry = py - cy, rz = pz - cz;
    real_t qx = r_abs(rx) - hbx, qy = r_abs(ry) - hby, qz = r_abs(rz) - hbz;
    real_t ox = r_max(qx, R(0.0)), oy = r_max(qy, R(0.0)), oz = r_max(qz, R(0.0));
    real_t out_d = r_sqrt(ox * ox + oy * oy + oz * oz);
    real_t in_d = r_min(r_max(qx, r_max(qy, qz)), R(0.0));
    SdfHit h;
    h.phi = out_d + in_d;
    real_t sx = (rx >= R(0.0)) ? R(1.0) : R(-1.0);
    real_t sy = (ry >= R(0.0)) ? R(1.0) : R(-1.0);
    real_t sz = (rz >= R(0.0)) ? R(1.0) : R(-1.0);
    if (out_d > EPS_SAFE) {
        real_t inv = R(1.0) / out_d;
        h.normal[0] = sx * ox * inv;
        h.normal[1] = sy * oy * inv;
        h.normal[2] = sz * oz * inv;
    } else {
        h.normal[0] = R(0.0); h.normal[1] = R(0.0); h.normal[2] = R(0.0);
        if (qx >= qy && qx >= qz) h.normal[0] = sx;
        else if (qy >= qz) h.normal[1] = sy;
        else h.normal[2] = sz;
    }
    h.arc_s = -px;
    h.tangent[0] = R(-1.0); h.tangent[1] = R(0.0); h.tangent[2] = R(0.0);
    h.mat_id = mat_id;
    return h;
}

__device__ __forceinline__ SdfHit sdf_sphere(
    real_t px, real_t py, real_t pz,
    real_t cx, real_t cy, real_t cz, real_t rad, int mat_id, bool interior
) {
    real_t rel[3] = {px - cx, py - cy, pz - cz};
    real_t r = norm3(rel);
    real_t dir[3];
    if (r > EPS_SAFE) {
        real_t inv = R(1.0) / r;
        dir[0] = rel[0] * inv; dir[1] = rel[1] * inv; dir[2] = rel[2] * inv;
    } else {
        dir[0] = R(0.0); dir[1] = R(0.0); dir[2] = R(1.0);
    }
    SdfHit h;
    if (interior) {
        h.phi = rad - r;
        h.normal[0] = -dir[0]; h.normal[1] = -dir[1]; h.normal[2] = -dir[2];
    } else {
        h.phi = r - rad;
        h.normal[0] = dir[0]; h.normal[1] = dir[1]; h.normal[2] = dir[2];
    }
    h.arc_s = -px;
    h.tangent[0] = R(-1.0); h.tangent[1] = R(0.0); h.tangent[2] = R(0.0);
    h.mat_id = mat_id;
    return h;
}

__device__ __forceinline__ SdfHit sdf_capsule(
    real_t px, real_t py, real_t pz,
    real_t ax, real_t ay, real_t az,
    real_t abx, real_t aby, real_t abz,
    real_t ab_len2, real_t seg_len,
    real_t tx, real_t ty, real_t tz,
    real_t rad, int mat_id
) {
    real_t apx = px - ax, apy = py - ay, apz = pz - az;
    real_t u = r_clamp((apx * abx + apy * aby + apz * abz) / r_max(ab_len2, EPS_PIVOT), R(0.0), R(1.0));
    real_t rel[3] = {px - (ax + u * abx), py - (ay + u * aby), pz - (az + u * abz)};
    real_t d = norm3(rel);
    SdfHit h;
    if (d > EPS_SAFE) {
        real_t inv = R(1.0) / d;
        h.normal[0] = rel[0] * inv; h.normal[1] = rel[1] * inv; h.normal[2] = rel[2] * inv;
    } else {
        h.normal[0] = R(0.0); h.normal[1] = R(0.0); h.normal[2] = R(1.0);
    }
    h.phi = d - rad;
    h.arc_s = u * seg_len;
    h.tangent[0] = tx; h.tangent[1] = ty; h.tangent[2] = tz;
    h.mat_id = mat_id;
    return h;
}

__device__ __forceinline__ SdfHit sdf_cylinder(
    real_t px, real_t py, real_t pz,
    real_t cx, real_t cy, real_t cz,
    real_t axx, real_t axy, real_t axz,
    real_t rad, real_t half_h, int mat_id
) {
    real_t r_pos = r_max(rad, R(0.0));
    real_t hh_pos = r_max(half_h, R(0.0));
    real_t ax_raw[3] = {axx, axy, axz};
    real_t ax[3];
    unit3(ax_raw, ax);
    real_t rel[3] = {px - cx, py - cy, pz - cz};
    real_t z_loc = dot3(rel, ax);
    real_t radial[3] = {rel[0] - z_loc * ax[0], rel[1] - z_loc * ax[1], rel[2] - z_loc * ax[2]};
    real_t r_dist = norm3(radial);
    real_t rad_dir[3];
    if (r_dist > EPS_SAFE) {
        real_t inv = R(1.0) / r_dist;
        rad_dir[0] = radial[0] * inv; rad_dir[1] = radial[1] * inv; rad_dir[2] = radial[2] * inv;
    } else {
        bool pick_y = r_abs(ax[0]) > R(0.9);
        real_t d_ax = pick_y ? ax[1] : ax[0];
        real_t alt[3] = {
            (pick_y ? R(0.0) : R(1.0)) - d_ax * ax[0],
            (pick_y ? R(1.0) : R(0.0)) - d_ax * ax[1],
            -d_ax * ax[2],
        };
        unit3(alt, rad_dir);
    }
    real_t dx = r_dist - r_pos;
    real_t dy = r_abs(z_loc) - hh_pos;
    real_t out_r = r_max(dx, R(0.0));
    real_t out_z = r_max(dy, R(0.0));
    real_t out_d = r_hypot(out_r, out_z);
    real_t in_d = r_min(r_max(dx, dy), R(0.0));
    real_t z_sgn = (z_loc >= R(0.0)) ? R(1.0) : R(-1.0);
    SdfHit h;
    h.phi = out_d + in_d;
    if (out_d > EPS_SAFE) {
        real_t raw[3] = {
            out_r * rad_dir[0] + out_z * z_sgn * ax[0],
            out_r * rad_dir[1] + out_z * z_sgn * ax[1],
            out_r * rad_dir[2] + out_z * z_sgn * ax[2],
        };
        unit3(raw, h.normal);
    } else if (dy > dx) {
        h.normal[0] = z_sgn * ax[0]; h.normal[1] = z_sgn * ax[1]; h.normal[2] = z_sgn * ax[2];
    } else {
        h.normal[0] = rad_dir[0]; h.normal[1] = rad_dir[1]; h.normal[2] = rad_dir[2];
    }
    h.arc_s = z_loc + hh_pos;
    h.tangent[0] = ax[0]; h.tangent[1] = ax[1]; h.tangent[2] = ax[2];
    h.mat_id = mat_id;
    return h;
}

__device__ __forceinline__ SdfHit sdf_plane_prim(
    real_t px, real_t py, real_t pz,
    real_t nx, real_t ny, real_t nz, real_t d_off, int mat_id
) {
    real_t nr[3] = {nx, ny, nz};
    real_t n_len = norm3(nr);
    if (!r_isfinite(n_len) || n_len <= EPS_NORM || !r_isfinite(d_off)) return sdf_empty(px);
    real_t inv_n = R(1.0) / n_len;
    real_t n_u[3] = {nr[0] * inv_n, nr[1] * inv_n, nr[2] * inv_n};
    SdfHit h;
    h.phi = px * n_u[0] + py * n_u[1] + pz * n_u[2] - d_off * inv_n;
    h.normal[0] = n_u[0]; h.normal[1] = n_u[1]; h.normal[2] = n_u[2];
    h.arc_s = -px;
    h.tangent[0] = R(-1.0); h.tangent[1] = R(0.0); h.tangent[2] = R(0.0);
    h.mat_id = mat_id;
    return h;
}

__device__ __forceinline__ SdfHit sdf_world_query(
    real_t px, real_t py, real_t pz, const real_t* __restrict__ sb
) {
    SdfHit best = sdf_empty(px);
    if (sb == nullptr || !r_isfinite(sb[0])) return best;
    int n_prims = (int)sb[0];
    if (n_prims <= 0) return best;
    bool has_valid = false;
    int off = 1;
    for (int k = 0; k < n_prims; ++k) {
        if (!r_isfinite(sb[off])) break;
        int tag = (int)sb[off];
        int mat_id = (int)sb[off + 1];
        SdfHit cur = best;
        if (tag == 1) {
            cur = sdf_heightfield(px, py, pz, sb[off + 2], sb[off + 3], sb[off + 4], sb[off + 5], sb[off + 6], sb[off + 7], mat_id);
            off += 8;
        } else if (tag == 2) {
            cur = sdf_box(px, py, pz, sb[off + 2], sb[off + 3], sb[off + 4], sb[off + 5], sb[off + 6], sb[off + 7], mat_id);
            off += 8;
        } else if (tag == 3) {
            cur = sdf_sphere(px, py, pz, sb[off + 2], sb[off + 3], sb[off + 4], r_max(sb[off + 5], R(0.0)), mat_id, sb[off + 6] != R(0.0));
            off += 8;
        } else if (tag == 4) {
            cur = sdf_capsule(
                px, py, pz,
                sb[off + 2], sb[off + 3], sb[off + 4],
                sb[off + 5], sb[off + 6], sb[off + 7],
                sb[off + 8], sb[off + 9],
                sb[off + 10], sb[off + 11], sb[off + 12],
                r_max(sb[off + 13], R(0.0)), mat_id
            );
            off += 14;
        } else if (tag == 5) {
            cur = sdf_cylinder(px, py, pz, sb[off + 2], sb[off + 3], sb[off + 4], sb[off + 5], sb[off + 6], sb[off + 7], sb[off + 8], sb[off + 9], mat_id);
            off += 10;
        } else if (tag == 6) {
            cur = sdf_plane_prim(px, py, pz, sb[off + 2], sb[off + 3], sb[off + 4], sb[off + 5], mat_id);
            off += 6;
        } else {
            break;
        }
        if (r_isfinite(cur.phi) && (!has_valid || cur.phi < best.phi)) {
            best = cur;
            has_valid = true;
        }
    }
    return best;
}

__device__ __forceinline__ bool _vbd_solve_sym3x3(
    real_t a00, real_t a01, real_t a02,
    real_t a11, real_t a12, real_t a22,
    const real_t g[3], real_t dx[3]
) {
    real_t d0 = a00;
    if (!(d0 > EPS_PIVOT) || !r_isfinite(d0)) return false;
    real_t l10 = a01 / d0;
    real_t l20 = a02 / d0;
    real_t d1 = a11 - l10 * a01;
    if (!(d1 > EPS_PIVOT) || !r_isfinite(d1)) return false;
    real_t l21 = (a12 - l20 * a01) / d1;
    real_t d2 = a22 - l20 * a02 - l21 * l21 * d1;
    if (!(d2 > EPS_PIVOT) || !r_isfinite(d2)) return false;
    real_t y0 = -g[0];
    real_t y1 = -g[1] - l10 * y0;
    real_t y2 = -g[2] - l20 * y0 - l21 * y1;
    real_t z2 = y2 / d2;
    real_t z1 = y1 / d1 - l21 * z2;
    real_t z0 = y0 / d0 - l10 * z1 - l20 * z2;
    if (!r_isfinite(z0) || !r_isfinite(z1) || !r_isfinite(z2)) return false;
    dx[0] = z0; dx[1] = z1; dx[2] = z2;
    return true;
}

__device__ __forceinline__ size_t _vbd_smem_align8(size_t off) {
    return (off + 7u) & ~((size_t)7u);
}

__device__ __forceinline__ void soft_tet_vbd_predict_one_vertex(
    int has_pins, int has_ext_f, int has_cheb,
    real_t dt_sub, real_t gx, real_t gy, real_t gz,
    real_t damp, real_t max_speed,
    real_t m_vi, uint8_t pin_flag,
    const real_t* pin_pos_vo,
    const real_t* ext_f_vo,
    real_t* x_prev_vo,
    real_t* x_tilde_vo,
    real_t* x_cheb_prev_vo,
    real_t* x_vo,
    real_t* v_vo
) {
    if (has_pins && pin_flag != 0 && pin_pos_vo != nullptr) {
        real_t px = pin_pos_vo[0], py = pin_pos_vo[1], pz = pin_pos_vo[2];
        x_prev_vo[0] = px; x_prev_vo[1] = py; x_prev_vo[2] = pz;
        x_tilde_vo[0] = px; x_tilde_vo[1] = py; x_tilde_vo[2] = pz;
        if (has_cheb && x_cheb_prev_vo != nullptr) {
            x_cheb_prev_vo[0] = px; x_cheb_prev_vo[1] = py; x_cheb_prev_vo[2] = pz;
        }
        x_vo[0] = px; x_vo[1] = py; x_vo[2] = pz;
        v_vo[0] = R(0.0); v_vo[1] = R(0.0); v_vo[2] = R(0.0);
        return;
    }

    real_t x0 = x_vo[0], y0 = x_vo[1], z0 = x_vo[2];
    x_prev_vo[0] = x0; x_prev_vo[1] = y0; x_prev_vo[2] = z0;

    real_t m = r_max(r_isfinite(m_vi) ? m_vi : EPS_SAFE, EPS_SAFE);
    real_t inv_m = R(1.0) / m;
    real_t use_ef = (has_ext_f && ext_f_vo != nullptr) ? R(1.0) : R(0.0);
    real_t fx = m * gx + use_ef * (ext_f_vo != nullptr ? ext_f_vo[0] : R(0.0));
    real_t fy = m * gy + use_ef * (ext_f_vo != nullptr ? ext_f_vo[1] : R(0.0));
    real_t fz = m * gz + use_ef * (ext_f_vo != nullptr ? ext_f_vo[2] : R(0.0));

    real_t vx = (v_vo[0] + dt_sub * fx * inv_m) * damp;
    real_t vy = (v_vo[1] + dt_sub * fy * inv_m) * damp;
    real_t vz = (v_vo[2] + dt_sub * fz * inv_m) * damp;
    if (max_speed > R(0.0)) {
        real_t sp2 = vx * vx + vy * vy + vz * vz;
        if (sp2 > max_speed * max_speed) {
            real_t sc = max_speed / r_sqrt(sp2);
            vx *= sc; vy *= sc; vz *= sc;
        }
    }
    real_t tx = x0 + dt_sub * vx;
    real_t ty = y0 + dt_sub * vy;
    real_t tz = z0 + dt_sub * vz;
    x_tilde_vo[0] = tx; x_tilde_vo[1] = ty; x_tilde_vo[2] = tz;
    x_vo[0] = tx; x_vo[1] = ty; x_vo[2] = tz;
    if (has_cheb && x_cheb_prev_vo != nullptr) {
        x_cheb_prev_vo[0] = tx; x_cheb_prev_vo[1] = ty; x_cheb_prev_vo[2] = tz;
    }
}

__device__ __forceinline__ void soft_tet_vbd_solve_one_vertex(
    int vi,
    real_t m_vi,
    const real_t* yi_vo,
    const real_t* xpi_vo,
    real_t mu, real_t lam_snh, real_t alpha_snh,
    real_t kelvin_beta, real_t dt_sub,
    real_t sdf_k, real_t sdf_c, real_t sdf_mu, real_t vertex_radius,
    const int* __restrict__ v2t_ptr,
    const int* __restrict__ v2t_tet,
    const int* __restrict__ v2t_loc,
    const int* __restrict__ tets,
    const real_t* __restrict__ Bm,
    const real_t* __restrict__ V0,
    const real_t* __restrict__ sdf_buf,
    const real_t* __restrict__ xp_env,
    real_t* x_env
) {
    int off = vi * 3;
    real_t xi[3] = {x_env[off + 0], x_env[off + 1], x_env[off + 2]};
    real_t yi[3] = {yi_vo[0], yi_vo[1], yi_vo[2]};
    real_t xpi[3] = {xpi_vo[0], xpi_vo[1], xpi_vo[2]};

    real_t inv_dt = R(1.0) / r_max(dt_sub, R(1e-12));
    real_t inv_h2 = inv_dt * inv_dt;
    real_t w_m = r_max(m_vi, EPS_SAFE) * inv_h2;

    real_t g[3] = {w_m * (xi[0] - yi[0]), w_m * (xi[1] - yi[1]), w_m * (xi[2] - yi[2])};
    real_t H00 = w_m, H01 = R(0.0), H02 = R(0.0);
    real_t H11 = w_m, H12 = R(0.0), H22 = w_m;

    real_t kd_inv_dt = (kelvin_beta > R(0.0)) ? (kelvin_beta * inv_dt) : R(0.0);
    real_t h_scale = R(1.0) + kd_inv_dt;

    int ps = v2t_ptr[vi];
    int pe = v2t_ptr[vi + 1];
    for (int idx_e = ps; idx_e < pe; ++idx_e) {
        int t = v2t_tet[idx_e];
        int loc = v2t_loc[idx_e];
        int i0 = tets[t * 4 + 0];
        int i1 = tets[t * 4 + 1];
        int i2 = tets[t * 4 + 2];
        int i3 = tets[t * 4 + 3];
        const real_t* x0 = x_env + i0 * 3;
        const real_t* x1 = x_env + i1 * 3;
        const real_t* x2 = x_env + i2 * 3;
        const real_t* x3 = x_env + i3 * 3;

        real_t Ds[9];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            Ds[r * 3 + 0] = x1[r] - x0[r];
            Ds[r * 3 + 1] = x2[r] - x0[r];
            Ds[r * 3 + 2] = x3[r] - x0[r];
        }
        const real_t* Bmt = Bm + t * 9;
        real_t F[9];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                F[r * 3 + c] = Ds[r * 3 + 0] * Bmt[0 * 3 + c]
                             + Ds[r * 3 + 1] * Bmt[1 * 3 + c]
                             + Ds[r * 3 + 2] * Bmt[2 * 3 + c];
            }
        }
        real_t f0[3] = {F[0], F[3], F[6]};
        real_t f1[3] = {F[1], F[4], F[7]};
        real_t f2[3] = {F[2], F[5], F[8]};
        real_t c0[3], c1[3], c2[3];
        cross3(f1, f2, c0);
        cross3(f2, f0, c1);
        cross3(f0, f1, c2);
        real_t J = dot3(f0, c0);
        real_t jc = lam_snh * (J - alpha_snh);

        real_t gk[3];
        if (loc == 0) {
            gk[0] = -(Bmt[0] + Bmt[3] + Bmt[6]);
            gk[1] = -(Bmt[1] + Bmt[4] + Bmt[7]);
            gk[2] = -(Bmt[2] + Bmt[5] + Bmt[8]);
        } else {
            int rb = (loc - 1) * 3;
            gk[0] = Bmt[rb + 0];
            gk[1] = Bmt[rb + 1];
            gk[2] = Bmt[rb + 2];
        }

        real_t vol = V0[t];
        real_t ck[3] = {
            c0[0] * gk[0] + c1[0] * gk[1] + c2[0] * gk[2],
            c0[1] * gk[0] + c1[1] * gk[1] + c2[1] * gk[2],
            c0[2] * gk[0] + c1[2] * gk[1] + c2[2] * gk[2],
        };
        real_t Fgk[3] = {
            F[0] * gk[0] + F[1] * gk[1] + F[2] * gk[2],
            F[3] * gk[0] + F[4] * gk[1] + F[5] * gk[2],
            F[6] * gk[0] + F[7] * gk[1] + F[8] * gk[2],
        };
        g[0] += vol * (mu * Fgk[0] + jc * ck[0]);
        g[1] += vol * (mu * Fgk[1] + jc * ck[1]);
        g[2] += vol * (mu * Fgk[2] + jc * ck[2]);

        if (kd_inv_dt > R(0.0)) {
            const real_t* xp0 = xp_env + i0 * 3;
            const real_t* xp1 = xp_env + i1 * 3;
            const real_t* xp2 = xp_env + i2 * 3;
            const real_t* xp3 = xp_env + i3 * 3;
            real_t Dsp[9], Fp[9];
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                Dsp[r * 3 + 0] = xp1[r] - xp0[r];
                Dsp[r * 3 + 1] = xp2[r] - xp0[r];
                Dsp[r * 3 + 2] = xp3[r] - xp0[r];
            }
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    Fp[r * 3 + c] = Dsp[r * 3 + 0] * Bmt[0 * 3 + c]
                                  + Dsp[r * 3 + 1] * Bmt[1 * 3 + c]
                                  + Dsp[r * 3 + 2] * Bmt[2 * 3 + c];
                }
            }
            real_t fp0[3] = {Fp[0], Fp[3], Fp[6]};
            real_t fp1[3] = {Fp[1], Fp[4], Fp[7]};
            real_t fp2[3] = {Fp[2], Fp[5], Fp[8]};
            real_t cp0[3];
            cross3(fp1, fp2, cp0);
            real_t Jp = dot3(fp0, cp0);
            real_t Fpgk[3] = {
                Fp[0] * gk[0] + Fp[1] * gk[1] + Fp[2] * gk[2],
                Fp[3] * gk[0] + Fp[4] * gk[1] + Fp[5] * gk[2],
                Fp[6] * gk[0] + Fp[7] * gk[1] + Fp[8] * gk[2],
            };
            real_t kd_w = vol * kd_inv_dt;
            real_t dJ_d = lam_snh * (J - Jp);
            g[0] += kd_w * (mu * (Fgk[0] - Fpgk[0]) + dJ_d * ck[0]);
            g[1] += kd_w * (mu * (Fgk[1] - Fpgk[1]) + dJ_d * ck[1]);
            g[2] += kd_w * (mu * (Fgk[2] - Fpgk[2]) + dJ_d * ck[2]);
        }

        real_t gk2 = dot3(gk, gk);
        real_t ed = vol * h_scale * mu * gk2;
        real_t lv = vol * h_scale * lam_snh;
        H00 += ed + lv * ck[0] * ck[0];
        H11 += ed + lv * ck[1] * ck[1];
        H22 += ed + lv * ck[2] * ck[2];
        H01 += lv * ck[0] * ck[1];
        H02 += lv * ck[0] * ck[2];
        H12 += lv * ck[1] * ck[2];
    }

    SdfHit hit = sdf_world_query(xi[0], xi[1], xi[2], sdf_buf);
    bool in_contact = (hit.phi < vertex_radius) && (sdf_k > R(0.0));
    if (in_contact) {
        real_t d = vertex_radius - hit.phi;
        real_t* n = hit.normal;
        real_t kc = sdf_k;
        g[0] -= kc * d * n[0];
        g[1] -= kc * d * n[1];
        g[2] -= kc * d * n[2];

        real_t u[3] = {xi[0] - xpi[0], xi[1] - xpi[1], xi[2] - xpi[2]};
        real_t un = dot3(u, n);
        real_t kd_c = (sdf_c > R(0.0)) ? (sdf_c * inv_dt) : R(0.0);
        if (kd_c > R(0.0)) {
            g[0] += kd_c * un * n[0];
            g[1] += kd_c * un * n[1];
            g[2] += kd_c * un * n[2];
        }
        real_t hn = kc + kd_c;
        H00 += hn * n[0] * n[0];
        H11 += hn * n[1] * n[1];
        H22 += hn * n[2] * n[2];
        H01 += hn * n[0] * n[1];
        H02 += hn * n[0] * n[2];
        H12 += hn * n[1] * n[2];

        if (sdf_mu > R(0.0)) {
            real_t uT[3] = {u[0] - un * n[0], u[1] - un * n[1], u[2] - un * n[2]};
            real_t s2 = dot3(uT, uT);
            real_t eps_v = r_max(dt_sub * R(1e-3), EPS_SAFE);
            real_t eps2 = eps_v * eps_v;
            real_t denom = r_max(r_sqrt(s2 + eps2), EPS_SAFE);
            real_t kf = (sdf_mu * kc * d) / denom;
            real_t kt_s = kf * R(0.999);
            real_t inv_d = R(1.0) / denom;
            real_t uh0 = uT[0] * inv_d;
            real_t uh1 = uT[1] * inv_d;
            real_t uh2 = uT[2] * inv_d;
            g[0] += kf * uT[0];
            g[1] += kf * uT[1];
            g[2] += kf * uT[2];
            H00 += kf * (R(1.0) - n[0] * n[0]) - kt_s * uh0 * uh0;
            H11 += kf * (R(1.0) - n[1] * n[1]) - kt_s * uh1 * uh1;
            H22 += kf * (R(1.0) - n[2] * n[2]) - kt_s * uh2 * uh2;
            H01 -= kf * n[0] * n[1] + kt_s * uh0 * uh1;
            H02 -= kf * n[0] * n[2] + kt_s * uh0 * uh2;
            H12 -= kf * n[1] * n[2] + kt_s * uh1 * uh2;
        }
    }

    real_t dx[3];
    if (_vbd_solve_sym3x3(H00, H01, H02, H11, H12, H22, g, dx)) {
        x_env[off + 0] = xi[0] + dx[0];
        x_env[off + 1] = xi[1] + dx[1];
        x_env[off + 2] = xi[2] + dx[2];
    }
}

__device__ __forceinline__ void soft_tet_vbd_cheb_one_vertex(
    real_t omega, real_t vertex_radius, real_t sdf_k,
    const real_t* __restrict__ sdf_buf,
    const real_t* xk_vo,
    real_t* xkm1_vo,
    real_t* x_vo
) {
    real_t gx = x_vo[0], gy = x_vo[1], gz = x_vo[2];
    real_t xk0 = xk_vo[0], xk1 = xk_vo[1], xk2 = xk_vo[2];
    real_t km0 = xkm1_vo[0], km1 = xkm1_vo[1], km2 = xkm1_vo[2];
    bool check_sdf = (sdf_k > R(0.0)) && (sdf_buf != nullptr);
    if (check_sdf) {
        SdfHit hit = sdf_world_query(gx, gy, gz, sdf_buf);
        if (hit.phi < vertex_radius) {
            xkm1_vo[0] = gx; xkm1_vo[1] = gy; xkm1_vo[2] = gz;
            return;
        }
    }
    real_t cx = km0 + omega * (gx - km0);
    real_t cy = km1 + omega * (gy - km1);
    real_t cz = km2 + omega * (gz - km2);
    if (!r_isfinite(cx) || !r_isfinite(cy) || !r_isfinite(cz)) {
        xkm1_vo[0] = gx; xkm1_vo[1] = gy; xkm1_vo[2] = gz;
        return;
    }
    // Reject Chebyshev extrapolation overshoot if the extrapolated point penetrates the SDF.
    if (check_sdf) {
        SdfHit hit_c = sdf_world_query(cx, cy, cz, sdf_buf);
        if (hit_c.phi < vertex_radius) {
            xkm1_vo[0] = gx; xkm1_vo[1] = gy; xkm1_vo[2] = gz;
            return;
        }
    }
    xkm1_vo[0] = xk0; xkm1_vo[1] = xk1; xkm1_vo[2] = xk2;
    x_vo[0] = cx;
    x_vo[1] = cy;
    x_vo[2] = cz;
}

__device__ __forceinline__ void soft_tet_vbd_finalize_one_vertex(
    int has_pins, uint8_t pin_flag,
    real_t inv_dt, real_t max_speed,
    const real_t* pin_pos_vo,
    const real_t* x_prev_vo,
    real_t* x_vo,
    real_t* v_vo
) {
    if (has_pins && pin_flag != 0 && pin_pos_vo != nullptr) {
        x_vo[0] = pin_pos_vo[0];
        x_vo[1] = pin_pos_vo[1];
        x_vo[2] = pin_pos_vo[2];
        v_vo[0] = R(0.0);
        v_vo[1] = R(0.0);
        v_vo[2] = R(0.0);
        return;
    }
    real_t vx = (x_vo[0] - x_prev_vo[0]) * inv_dt;
    real_t vy = (x_vo[1] - x_prev_vo[1]) * inv_dt;
    real_t vz = (x_vo[2] - x_prev_vo[2]) * inv_dt;
    if (max_speed > R(0.0)) {
        real_t sp2 = vx * vx + vy * vy + vz * vz;
        if (sp2 > max_speed * max_speed) {
            real_t sc = max_speed / r_sqrt(sp2);
            vx *= sc; vy *= sc; vz *= sc;
        }
    }
    v_vo[0] = vx; v_vo[1] = vy; v_vo[2] = vz;
}

extern "C" __global__ void soft_tet_vbd_predict_kernel(
    int B, int V,
    real_t dt_sub, real_t gx, real_t gy, real_t gz,
    real_t rayleigh_alpha, real_t max_speed,
    int has_pins, int has_ext_f,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ pin_pos,
    const real_t* __restrict__ ext_f,
    real_t* __restrict__ x_prev,
    real_t* __restrict__ x_tilde,
    real_t* __restrict__ x_cheb_prev,
    real_t* __restrict__ x,
    real_t* __restrict__ v
) {
    if (B <= 0 || V <= 0) return;
    if (m_v == nullptr || x_prev == nullptr || x_tilde == nullptr || x == nullptr || v == nullptr) return;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * V) return;
    int off = idx * 3;
    int vi = idx - (idx / V) * V;
    int use_pins = (has_pins && pin_mask != nullptr && pin_pos != nullptr) ? 1 : 0;
    int use_ef = (has_ext_f && ext_f != nullptr) ? 1 : 0;
    real_t damp = R(1.0) / (R(1.0) + r_max(rayleigh_alpha, R(0.0)) * r_max(dt_sub, R(0.0)));
    uint8_t pf = use_pins ? pin_mask[idx] : 0;
    soft_tet_vbd_predict_one_vertex(
        use_pins, use_ef, (x_cheb_prev != nullptr) ? 1 : 0,
        dt_sub, gx, gy, gz, damp, max_speed,
        m_v[vi], pf,
        use_pins ? (pin_pos + off) : nullptr,
        use_ef ? (ext_f + off) : nullptr,
        x_prev + off, x_tilde + off,
        (x_cheb_prev != nullptr) ? (x_cheb_prev + off) : nullptr,
        x + off, v + off
    );
}

extern "C" __global__ void soft_tet_vbd_color_kernel(
    int B, int V, int color_start, int color_count,
    real_t mu, real_t lam_snh, real_t alpha_snh,
    real_t kelvin_beta, real_t dt_sub,
    real_t sdf_k, real_t sdf_c, real_t sdf_mu, real_t vertex_radius,
    int has_pins,
    const int* __restrict__ color_ids,
    const int* __restrict__ v2t_ptr,
    const int* __restrict__ v2t_tet,
    const int* __restrict__ v2t_loc,
    const int* __restrict__ tets,
    const real_t* __restrict__ Bm,
    const real_t* __restrict__ V0,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ sdf_buf,
    const real_t* __restrict__ x_prev,
    const real_t* __restrict__ x_tilde,
    real_t* __restrict__ x
) {
    if (B <= 0 || V <= 0 || color_count <= 0) return;
    if (color_ids == nullptr || v2t_ptr == nullptr || v2t_tet == nullptr || v2t_loc == nullptr ||
        tets == nullptr || Bm == nullptr || V0 == nullptr || m_v == nullptr ||
        x_prev == nullptr || x_tilde == nullptr || x == nullptr) {
        return;
    }
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * color_count) return;
    int e = tid / color_count;
    int li = tid - e * color_count;
    int vi = color_ids[color_start + li];
    if (vi < 0 || vi >= V) return;
    int base = e * V;
    if (has_pins && pin_mask != nullptr && pin_mask[base + vi] != 0) return;

    int off = (base + vi) * 3;
    soft_tet_vbd_solve_one_vertex(
        vi, m_v[vi], x_tilde + off, x_prev + off,
        mu, lam_snh, alpha_snh, kelvin_beta, dt_sub,
        sdf_k, sdf_c, sdf_mu, vertex_radius,
        v2t_ptr, v2t_tet, v2t_loc, tets, Bm, V0, sdf_buf,
        x_prev + base * 3, x + base * 3
    );
}

extern "C" __global__ void soft_tet_vbd_cheb_kernel(
    int B, int V, real_t omega, real_t vertex_radius, real_t sdf_k,
    int has_pins,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ sdf_buf,
    const real_t* __restrict__ x_k,
    real_t* __restrict__ x_km1,
    real_t* __restrict__ x
) {
    if (B <= 0 || V <= 0 || x_k == nullptr || x_km1 == nullptr || x == nullptr) return;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * V) return;
    int off = idx * 3;
    if (has_pins && pin_mask != nullptr && pin_mask[idx] != 0) return;
    soft_tet_vbd_cheb_one_vertex(
        omega, vertex_radius, sdf_k, sdf_buf,
        x_k + off, x_km1 + off, x + off
    );
}

extern "C" __global__ void soft_tet_vbd_copy_kernel(
    int n_scalars,
    const real_t* __restrict__ src,
    real_t* __restrict__ dst
) {
    if (n_scalars <= 0 || src == nullptr || dst == nullptr) return;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_scalars) dst[i] = src[i];
}

extern "C" __global__ void soft_tet_vbd_finalize_kernel(
    int B, int V, real_t dt_sub, real_t max_speed, int has_pins,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ pin_pos,
    const real_t* __restrict__ x_prev,
    real_t* __restrict__ x,
    real_t* __restrict__ v
) {
    if (B <= 0 || V <= 0 || x_prev == nullptr || x == nullptr || v == nullptr) return;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * V) return;
    int off = idx * 3;
    real_t inv_dt = R(1.0) / r_max(dt_sub, R(1e-12));
    int use_pins = (has_pins && pin_mask != nullptr && pin_pos != nullptr) ? 1 : 0;
    uint8_t pf = use_pins ? pin_mask[idx] : 0;
    soft_tet_vbd_finalize_one_vertex(
        use_pins, pf, inv_dt, max_speed,
        use_pins ? (pin_pos + off) : nullptr,
        x_prev + off, x + off, v + off
    );
}

extern "C" __global__ void soft_tet_vbd_fused_mega_kernel(
    int B, int V, int n_colors,
    int n_sub, int vbd_iters,
    int has_pins, int has_ext_f, int use_cheb,
    real_t dt_sub, real_t gx, real_t gy, real_t gz,
    real_t rayleigh_alpha, real_t max_speed,
    real_t mu, real_t lam_snh, real_t alpha_snh, real_t kelvin_beta,
    real_t sdf_k, real_t sdf_c, real_t sdf_mu, real_t vertex_radius,
    double vbd_cheb_rho,
    const int* __restrict__ v_color_offsets,
    const int* __restrict__ v_color_ids,
    const int* __restrict__ v2t_ptr,
    const int* __restrict__ v2t_tet,
    const int* __restrict__ v2t_loc,
    const int* __restrict__ tets,
    const real_t* __restrict__ Bm,
    const real_t* __restrict__ V0,
    const real_t* __restrict__ m_v,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ pin_pos,
    const real_t* __restrict__ ext_f,
    const real_t* __restrict__ sdf_buf,
    real_t* __restrict__ x_prev_glb,
    real_t* __restrict__ x_tilde_glb,
    real_t* __restrict__ x_cheb_glb,
    real_t* __restrict__ x,
    real_t* __restrict__ v
) {
    if (B <= 0 || V <= 0 || n_sub <= 0) return;
    if (v2t_ptr == nullptr || v2t_tet == nullptr || v2t_loc == nullptr ||
        tets == nullptr || Bm == nullptr || V0 == nullptr || m_v == nullptr ||
        x_prev_glb == nullptr || x_tilde_glb == nullptr || x == nullptr || v == nullptr) {
        return;
    }
    if (n_colors > 0 && (v_color_offsets == nullptr || v_color_ids == nullptr)) return;
    int e = blockIdx.x;
    if (e >= B) return;
    int tid = threadIdx.x;
    int bd = blockDim.x;
    int use_pins = (has_pins && pin_mask != nullptr && pin_pos != nullptr) ? 1 : 0;
    int use_ef = (has_ext_f && ext_f != nullptr) ? 1 : 0;

    extern __shared__ unsigned char smem_raw[];
    size_t off_b = 0;
    real_t* s_x = (real_t*)(smem_raw + off_b);      off_b = _vbd_smem_align8(off_b + (size_t)V * 3u * sizeof(real_t));
    real_t* s_xp = (real_t*)(smem_raw + off_b);     off_b = _vbd_smem_align8(off_b + (size_t)V * 3u * sizeof(real_t));
    real_t* s_xtilde = (real_t*)(smem_raw + off_b); off_b = _vbd_smem_align8(off_b + (size_t)V * 3u * sizeof(real_t));
    real_t* s_v = (real_t*)(smem_raw + off_b);      off_b = _vbd_smem_align8(off_b + (size_t)V * 3u * sizeof(real_t));
    real_t* s_mv = (real_t*)(smem_raw + off_b);     off_b = _vbd_smem_align8(off_b + (size_t)V * sizeof(real_t));
    real_t* s_xk = nullptr;
    real_t* s_xkm1 = nullptr;
    if (use_cheb) {
        s_xk = (real_t*)(smem_raw + off_b);   off_b = _vbd_smem_align8(off_b + (size_t)V * 3u * sizeof(real_t));
        s_xkm1 = (real_t*)(smem_raw + off_b); off_b = _vbd_smem_align8(off_b + (size_t)V * 3u * sizeof(real_t));
    }
    uint8_t* s_pin_mask = nullptr;
    if (has_pins) {
        s_pin_mask = (uint8_t*)(smem_raw + off_b); off_b = _vbd_smem_align8(off_b + (size_t)V);
    }

    int base_v = e * V;
    int base_v3 = base_v * 3;
    real_t* x_env = x + base_v3;
    real_t* v_env = v + base_v3;
    real_t* xp_glb_env = x_prev_glb + base_v3;
    real_t* xtilde_glb_env = x_tilde_glb + base_v3;
    real_t* xcheb_glb_env = (use_cheb && x_cheb_glb != nullptr) ? (x_cheb_glb + base_v3) : nullptr;
    const real_t* pin_pos_env = use_pins ? (pin_pos + base_v3) : nullptr;
    const real_t* ext_f_env = use_ef ? (ext_f + base_v3) : nullptr;

    for (int i = tid; i < 3 * V; i += bd) {
        s_x[i] = x_env[i];
        s_v[i] = v_env[i];
    }
    for (int i = tid; i < V; i += bd) {
        s_mv[i] = m_v[i];
        if (has_pins) s_pin_mask[i] = use_pins ? pin_mask[base_v + i] : (uint8_t)0;
    }
    __syncthreads();

    real_t damp = R(1.0) / (R(1.0) + r_max(rayleigh_alpha, R(0.0)) * r_max(dt_sub, R(0.0)));
    real_t inv_dt = R(1.0) / r_max(dt_sub, R(1e-12));
    double rho_safe = isfinite(vbd_cheb_rho)
                          ? ((vbd_cheb_rho < 0.0) ? 0.0 : ((vbd_cheb_rho > 0.999999) ? 0.999999 : vbd_cheb_rho))
                          : 0.0;
    int cheb_active = (use_cheb != 0) && (rho_safe > 0.0);
    double rho2_d = __dmul_rn(rho_safe, rho_safe);

    for (int sub = 0; sub < n_sub; ++sub) {
        for (int vi = tid; vi < V; vi += bd) {
            int vo = vi * 3;
            uint8_t pf = use_pins ? s_pin_mask[vi] : 0;
            soft_tet_vbd_predict_one_vertex(
                use_pins, use_ef, use_cheb,
                dt_sub, gx, gy, gz, damp, max_speed,
                s_mv[vi], pf,
                use_pins ? (pin_pos_env + vo) : nullptr,
                use_ef ? (ext_f_env + vo) : nullptr,
                s_xp + vo, s_xtilde + vo,
                use_cheb ? (s_xkm1 + vo) : nullptr,
                s_x + vo, s_v + vo
            );
        }
        __syncthreads();

        double omega_d = 1.0;
        for (int it = 0; it < vbd_iters; ++it) {
            real_t omega_cheb = R(1.0);
            if (cheb_active) {
                if (it == 0) omega_d = 1.0;
                else if (it == 1) omega_d = __ddiv_rn(2.0, __dsub_rn(2.0, rho2_d));
                else omega_d = __ddiv_rn(4.0, __dsub_rn(4.0, __dmul_rn(rho2_d, omega_d)));
                omega_cheb = (real_t)omega_d;
                if (it > 0) {
                    for (int i = tid; i < 3 * V; i += bd) s_xk[i] = s_x[i];
                    __syncthreads();
                }
            }

            for (int c = 0; c < n_colors; ++c) {
                int c0 = v_color_offsets[c];
                int c1 = v_color_offsets[c + 1];
                if (c0 < 0) c0 = 0;
                for (int idx = c0 + tid; idx < c1; idx += bd) {
                    int vi = v_color_ids[idx];
                    if (vi < 0 || vi >= V) continue;
                    if (use_pins && s_pin_mask[vi] != 0) continue;
                    int vo = vi * 3;
                    soft_tet_vbd_solve_one_vertex(
                        vi, s_mv[vi], s_xtilde + vo, s_xp + vo,
                        mu, lam_snh, alpha_snh, kelvin_beta, dt_sub,
                        sdf_k, sdf_c, sdf_mu, vertex_radius,
                        v2t_ptr, v2t_tet, v2t_loc, tets, Bm, V0, sdf_buf,
                        s_xp, s_x
                    );
                }
                __syncthreads();
            }

            if (cheb_active && it > 0) {
                for (int vi = tid; vi < V; vi += bd) {
                    if (use_pins && s_pin_mask[vi] != 0) continue;
                    int vo = vi * 3;
                    soft_tet_vbd_cheb_one_vertex(
                        omega_cheb, vertex_radius, sdf_k, sdf_buf,
                        s_xk + vo, s_xkm1 + vo, s_x + vo
                    );
                }
                __syncthreads();
            }
        }

        for (int vi = tid; vi < V; vi += bd) {
            int vo = vi * 3;
            uint8_t pf = use_pins ? s_pin_mask[vi] : 0;
            soft_tet_vbd_finalize_one_vertex(
                use_pins, pf, inv_dt, max_speed,
                use_pins ? (pin_pos_env + vo) : nullptr,
                s_xp + vo, s_x + vo, s_v + vo
            );
        }
        __syncthreads();
    }

    for (int i = tid; i < 3 * V; i += bd) {
        x_env[i] = s_x[i];
        v_env[i] = s_v[i];
        xp_glb_env[i] = s_xp[i];
        xtilde_glb_env[i] = s_xtilde[i];
        if (xcheb_glb_env != nullptr) {
            xcheb_glb_env[i] = s_xkm1[i];
        }
    }
}
