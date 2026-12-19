// Standalone NVRTC CUDA C++ Cosserat Elastic Rod XPBD Mega-Kernel (Wave 13A).
// Extracted verbatim from `flexgraph.continuum.cosserat_rod_gpu`.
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

__device__ __forceinline__ void unit4(const real_t a[4], real_t out[4]) {
    real_t n2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
    if (!r_isfinite(n2) || n2 <= EPS_PIVOT) {
        out[0] = R(0.0); out[1] = R(0.0); out[2] = R(0.0); out[3] = R(1.0);
        return;
    }
    real_t inv = R(1.0) / r_sqrt(n2);
    out[0] = a[0] * inv; out[1] = a[1] * inv; out[2] = a[2] * inv; out[3] = a[3] * inv;
}

__device__ __forceinline__ void qmul(const real_t a[4], const real_t b[4], real_t out[4]) {
    real_t x = a[3] * b[0] + b[3] * a[0] + (a[1] * b[2] - a[2] * b[1]);
    real_t y = a[3] * b[1] + b[3] * a[1] + (a[2] * b[0] - a[0] * b[2]);
    real_t z = a[3] * b[2] + b[3] * a[2] + (a[0] * b[1] - a[1] * b[0]);
    real_t w = a[3] * b[3] - (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]);
    out[0] = x; out[1] = y; out[2] = z; out[3] = w;
}

__device__ __forceinline__ void qconj(const real_t q[4], real_t out[4]) {
    out[0] = -q[0]; out[1] = -q[1]; out[2] = -q[2]; out[3] = q[3];
}

__device__ __forceinline__ void qrot(const real_t q[4], const real_t v[3], real_t out[3]) {
    real_t tx = R(2.0) * (q[1] * v[2] - q[2] * v[1]);
    real_t ty = R(2.0) * (q[2] * v[0] - q[0] * v[2]);
    real_t tz = R(2.0) * (q[0] * v[1] - q[1] * v[0]);
    real_t ox = v[0] + q[3] * tx + (q[1] * tz - q[2] * ty);
    real_t oy = v[1] + q[3] * ty + (q[2] * tx - q[0] * tz);
    real_t oz = v[2] + q[3] * tz + (q[0] * ty - q[1] * tx);
    out[0] = ox; out[1] = oy; out[2] = oz;
}

__device__ __forceinline__ void qto_mat(const real_t q[4], real_t R_mat[9]) {
    real_t x = q[0], y = q[1], z = q[2], w = q[3];
    real_t xx = x * x, yy = y * y, zz = z * z;
    real_t xy = x * y, xz = x * z, yz = y * z;
    real_t wx = w * x, wy = w * y, wz = w * z;
    R_mat[0] = R(1.0) - R(2.0) * (yy + zz);
    R_mat[1] = R(2.0) * (xy - wz);
    R_mat[2] = R(2.0) * (xz + wy);
    R_mat[3] = R(2.0) * (xy + wz);
    R_mat[4] = R(1.0) - R(2.0) * (xx + zz);
    R_mat[5] = R(2.0) * (yz - wx);
    R_mat[6] = R(2.0) * (xz - wy);
    R_mat[7] = R(2.0) * (yz + wx);
    R_mat[8] = R(1.0) - R(2.0) * (xx + yy);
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

__device__ __forceinline__ void cosserat_qexp_body(
    const real_t u[4],
    const real_t dth[3],
    real_t out[4]
) {
    real_t hx = R(0.5) * dth[0];
    real_t hy = R(0.5) * dth[1];
    real_t hz = R(0.5) * dth[2];
    real_t t2 = hx * hx + hy * hy + hz * hz;
    if (!r_isfinite(t2)) {
        unit4(u, out);
        return;
    }
    real_t th = r_sqrt(t2);
    real_t sc = (th < R(1e-6))
                    ? (R(1.0) - t2 * (R(1.0) / R(6.0)) + t2 * t2 * (R(1.0) / R(120.0)))
                    : (r_sin(th) / th);
    real_t dq[4] = {hx * sc, hy * sc, hz * sc, r_cos(th)};
    real_t raw[4];
    qmul(u, dq, raw);
    unit4(raw, out);
}

__device__ __forceinline__ bool cosserat_inv3x3(const real_t A[9], real_t Ainv[9]) {
    real_t c00 = A[4] * A[8] - A[5] * A[7];
    real_t c01 = A[5] * A[6] - A[3] * A[8];
    real_t c02 = A[3] * A[7] - A[4] * A[6];
    real_t det = A[0] * c00 + A[1] * c01 + A[2] * c02;
    if (!r_isfinite(det) || r_abs(det) <= EPS_PIVOT) return false;
    real_t inv_d = R(1.0) / det;
    Ainv[0] = c00 * inv_d;
    Ainv[1] = (A[2] * A[7] - A[1] * A[8]) * inv_d;
    Ainv[2] = (A[1] * A[5] - A[2] * A[4]) * inv_d;
    Ainv[3] = c01 * inv_d;
    Ainv[4] = (A[0] * A[8] - A[2] * A[6]) * inv_d;
    Ainv[5] = (A[2] * A[3] - A[0] * A[5]) * inv_d;
    Ainv[6] = c02 * inv_d;
    Ainv[7] = (A[1] * A[6] - A[0] * A[7]) * inv_d;
    Ainv[8] = (A[0] * A[4] - A[1] * A[3]) * inv_d;
    return true;
}

__device__ __forceinline__ void cosserat_solve3x3(
    const real_t S[9],
    const real_t rhs[3],
    real_t out[3]
) {
    real_t tr = S[0] + S[4] + S[8];
    if (r_isfinite(tr) && tr > EPS_PIVOT) {
        real_t scale = R(3.0) / tr;
        real_t Sn[9], Sn_inv[9];
        #pragma unroll
        for (int k = 0; k < 9; ++k) Sn[k] = S[k] * scale;
        if (cosserat_inv3x3(Sn, Sn_inv)) {
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                out[r] = scale * (
                    Sn_inv[r * 3 + 0] * rhs[0]
                  + Sn_inv[r * 3 + 1] * rhs[1]
                  + Sn_inv[r * 3 + 2] * rhs[2]
                );
            }
            if (r_isfinite(out[0]) && r_isfinite(out[1]) && r_isfinite(out[2])) return;
        }
    }
    out[0] = (S[0] > EPS_PIVOT) ? (rhs[0] / S[0]) : R(0.0);
    out[1] = (S[4] > EPS_PIVOT) ? (rhs[1] / S[4]) : R(0.0);
    out[2] = (S[8] > EPS_PIVOT) ? (rhs[2] / S[8]) : R(0.0);
}

__device__ __forceinline__ size_t cosserat_smem_align8(size_t off) {
    return (off + 7u) & ~((size_t)7u);
}

__device__ __forceinline__ void cosserat_predict_node_one(
    int i,
    real_t dt_sub, real_t gx, real_t gy, real_t gz,
    real_t damp_v, real_t max_speed,
    int has_node_pins, int has_ext_f,
    real_t inv_m, uint8_t pin_flag,
    const real_t* pin_pos_off,
    const real_t* ext_f_off,
    real_t* xp_off,
    real_t* x_off,
    real_t* v_off
) {
    (void)i;
    if (has_node_pins && pin_flag != 0 && pin_pos_off != nullptr) {
        real_t px = pin_pos_off[0];
        real_t py = pin_pos_off[1];
        real_t pz = pin_pos_off[2];
        xp_off[0] = px; xp_off[1] = py; xp_off[2] = pz;
        x_off[0] = px;  x_off[1] = py;  x_off[2] = pz;
        v_off[0] = R(0.0); v_off[1] = R(0.0); v_off[2] = R(0.0);
        return;
    }
    real_t x0 = x_off[0], y0 = x_off[1], z0 = x_off[2];
    xp_off[0] = x0; xp_off[1] = y0; xp_off[2] = z0;

    real_t inv_m_s = (r_isfinite(inv_m) && inv_m > R(0.0)) ? inv_m : R(0.0);
    real_t use_ef = (has_ext_f && ext_f_off != nullptr) ? R(1.0) : R(0.0);
    real_t ax = gx + use_ef * ((ext_f_off != nullptr ? ext_f_off[0] : R(0.0)) * inv_m_s);
    real_t ay = gy + use_ef * ((ext_f_off != nullptr ? ext_f_off[1] : R(0.0)) * inv_m_s);
    real_t az = gz + use_ef * ((ext_f_off != nullptr ? ext_f_off[2] : R(0.0)) * inv_m_s);

    real_t vx = v_off[0] * damp_v + dt_sub * ax;
    real_t vy = v_off[1] * damp_v + dt_sub * ay;
    real_t vz = v_off[2] * damp_v + dt_sub * az;
    if (max_speed > R(0.0)) {
        real_t sp2 = vx * vx + vy * vy + vz * vz;
        if (sp2 > max_speed * max_speed) {
            real_t sc = max_speed / r_sqrt(sp2);
            vx *= sc; vy *= sc; vz *= sc;
        }
    }
    x_off[0] = x0 + dt_sub * vx;
    x_off[1] = y0 + dt_sub * vy;
    x_off[2] = z0 + dt_sub * vz;
}

__device__ __forceinline__ void cosserat_predict_elem_one(
    int i,
    real_t dt_sub, real_t damp_w, real_t max_ang_speed,
    int has_elem_pins, int has_ext_tau,
    const real_t* invI_i, uint8_t pin_flag,
    const real_t* pin_quat_off,
    const real_t* ext_tau_off,
    real_t* up_off,
    real_t* u_off,
    real_t* w_off,
    real_t* lam_ss_off
) {
    (void)i;
    if (has_elem_pins && pin_flag != 0 && pin_quat_off != nullptr) {
        real_t pq_raw[4] = {
            pin_quat_off[0], pin_quat_off[1], pin_quat_off[2], pin_quat_off[3]
        };
        real_t pq[4];
        unit4(pq_raw, pq);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            up_off[c] = pq[c];
            u_off[c] = pq[c];
        }
        w_off[0] = R(0.0);
        w_off[1] = R(0.0);
        w_off[2] = R(0.0);
    } else {
        real_t u_raw[4] = {u_off[0], u_off[1], u_off[2], u_off[3]};
        real_t u0[4];
        unit4(u_raw, u0);
        #pragma unroll
        for (int c = 0; c < 4; ++c) up_off[c] = u0[c];

        real_t wc[3] = {w_off[0], w_off[1], w_off[2]};
        real_t invI[3] = {
            (r_isfinite(invI_i[0]) && invI_i[0] > EPS_PIVOT) ? invI_i[0] : R(0.0),
            (r_isfinite(invI_i[1]) && invI_i[1] > EPS_PIVOT) ? invI_i[1] : R(0.0),
            (r_isfinite(invI_i[2]) && invI_i[2] > EPS_PIVOT) ? invI_i[2] : R(0.0)
        };
        real_t I_b[3] = {
            (invI[0] > R(0.0)) ? (R(1.0) / invI[0]) : R(0.0),
            (invI[1] > R(0.0)) ? (R(1.0) / invI[1]) : R(0.0),
            (invI[2] > R(0.0)) ? (R(1.0) / invI[2]) : R(0.0)
        };

        real_t tau_loc[3] = {R(0.0), R(0.0), R(0.0)};
        if (has_ext_tau && ext_tau_off != nullptr) {
            real_t tau_w[3] = {ext_tau_off[0], ext_tau_off[1], ext_tau_off[2]};
            real_t u0_c[4];
            qconj(u0, u0_c);
            qrot(u0_c, tau_w, tau_loc);
        }

        real_t Iw[3] = {I_b[0] * wc[0], I_b[1] * wc[1], I_b[2] * wc[2]};
        real_t wxIw[3];
        cross3(wc, Iw, wxIw);

        real_t wp[3];
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            real_t accel = (invI[k] > R(0.0)) ? (invI[k] * (tau_loc[k] - wxIw[k])) : R(0.0);
            wp[k] = wc[k] * damp_w + dt_sub * (r_isfinite(accel) ? accel : R(0.0));
        }

        real_t w_cap = R(1.2) / r_max(dt_sub, R(1e-9));
        if (max_ang_speed > R(0.0)) w_cap = r_min(w_cap, max_ang_speed);
        real_t wm2 = dot3(wp, wp);
        if (wm2 > w_cap * w_cap) {
            real_t sc = w_cap / r_sqrt(wm2);
            wp[0] *= sc; wp[1] *= sc; wp[2] *= sc;
        }

        real_t dth[3] = {dt_sub * wp[0], dt_sub * wp[1], dt_sub * wp[2]};
        real_t u_tilde[4];
        cosserat_qexp_body(u0, dth, u_tilde);
        #pragma unroll
        for (int c = 0; c < 4; ++c) u_off[c] = u_tilde[c];
    }
    lam_ss_off[0] = R(0.0);
    lam_ss_off[1] = R(0.0);
    lam_ss_off[2] = R(0.0);
}

__device__ __forceinline__ void cosserat_stretch_shear_one(
    int i,
    real_t EA, real_t GA, real_t strain_damping,
    real_t xpbd_omega, real_t dt_sub,
    int has_node_pins, int has_elem_pins,
    const real_t* __restrict__ rest_len,
    const real_t* __restrict__ inv_m_node,
    const real_t* __restrict__ inv_I_elem,
    const uint8_t* __restrict__ node_pin_env,
    const uint8_t* __restrict__ elem_pin_env,
    const real_t* __restrict__ xp_env,
    const real_t* __restrict__ up_env,
    real_t* x_env,
    real_t* u_env,
    real_t* lam_ss_env
) {
    int a = i;
    int b = i + 1;
    int use_np = (has_node_pins && node_pin_env != nullptr) ? 1 : 0;
    int use_ep = (has_elem_pins && elem_pin_env != nullptr) ? 1 : 0;
    real_t w_a = (use_np && node_pin_env[a] != 0) ? R(0.0) : r_max(r_isfinite(inv_m_node[a]) ? inv_m_node[a] : R(0.0), R(0.0));
    real_t w_b = (use_np && node_pin_env[b] != 0) ? R(0.0) : r_max(r_isfinite(inv_m_node[b]) ? inv_m_node[b] : R(0.0), R(0.0));
    bool e_pin = (use_ep && elem_pin_env[i] != 0);
    real_t w_u0 = e_pin ? R(0.0) : r_max(r_isfinite(inv_I_elem[i * 3 + 0]) ? inv_I_elem[i * 3 + 0] : R(0.0), R(0.0));
    real_t w_u1 = e_pin ? R(0.0) : r_max(r_isfinite(inv_I_elem[i * 3 + 1]) ? inv_I_elem[i * 3 + 1] : R(0.0), R(0.0));
    if (w_a + w_b <= EPS_PIVOT && e_pin) return;

    real_t l_i = rest_len[i];
    if (!r_isfinite(l_i) || l_i <= EPS_SAFE) return;

    int oa = a * 3;
    int ob = b * 3;
    int om4 = i * 4;
    int om3 = i * 3;

    real_t xa[3] = {x_env[oa + 0], x_env[oa + 1], x_env[oa + 2]};
    real_t xb[3] = {x_env[ob + 0], x_env[ob + 1], x_env[ob + 2]};
    real_t uc[4] = {u_env[om4 + 0], u_env[om4 + 1], u_env[om4 + 2], u_env[om4 + 3]};
    unit4(uc, uc);

    real_t Rm[9];
    qto_mat(uc, Rm);
    real_t d1[3] = {Rm[0], Rm[3], Rm[6]};
    real_t d2[3] = {Rm[1], Rm[4], Rm[7]};
    real_t d3[3] = {Rm[2], Rm[5], Rm[8]};

    real_t C_w[3] = {
        (xb[0] - xa[0]) - l_i * d3[0],
        (xb[1] - xa[1]) - l_i * d3[1],
        (xb[2] - xa[2]) - l_i * d3[2]
    };
    real_t C_loc[3] = {dot3(d1, C_w), dot3(d2, C_w), dot3(d3, C_w)};

    real_t lam_w[3] = {lam_ss_env[om3 + 0], lam_ss_env[om3 + 1], lam_ss_env[om3 + 2]};
    real_t lam_loc[3] = {dot3(d1, lam_w), dot3(d2, lam_w), dot3(d3, lam_w)};

    real_t dC_loc[3] = {R(0.0), R(0.0), R(0.0)};
    if (strain_damping > R(0.0)) {
        real_t up[4] = {up_env[om4 + 0], up_env[om4 + 1], up_env[om4 + 2], up_env[om4 + 3]};
        real_t e3[3] = {R(0.0), R(0.0), R(1.0)};
        real_t d3p[3];
        qrot(up, e3, d3p);
        real_t Cp_w[3] = {
            (xp_env[ob + 0] - xp_env[oa + 0]) - l_i * d3p[0],
            (xp_env[ob + 1] - xp_env[oa + 1]) - l_i * d3p[1],
            (xp_env[ob + 2] - xp_env[oa + 2]) - l_i * d3p[2]
        };
        real_t dC_w[3] = {C_w[0] - Cp_w[0], C_w[1] - Cp_w[1], C_w[2] - Cp_w[2]};
        dC_loc[0] = dot3(d1, dC_w);
        dC_loc[1] = dot3(d2, dC_w);
        dC_loc[2] = dot3(d3, dC_w);
    }

    real_t dt2 = r_max(dt_sub * dt_sub, R(1e-24));
    real_t k_ss[3] = {GA, GA, EA};
    real_t l2 = l_i * l_i;
    real_t w_rot[3] = {w_u1 * l2, w_u0 * l2, R(0.0)};
    real_t w_lin = w_a + w_b;

    real_t d_lam_loc[3] = {R(0.0), R(0.0), R(0.0)};
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (k_ss[r] <= R(0.0)) continue;
        real_t alpha_tilde = l_i / r_max(k_ss[r] * dt2, R(1e-24));
        real_t gamma = (strain_damping > R(0.0))
                           ? r_min(strain_damping / r_max(k_ss[r] * dt_sub, R(1e-18)), R(0.25))
                           : R(0.0);
        real_t denom = (R(1.0) + gamma) * (w_lin + w_rot[r]) + alpha_tilde;
        if (!r_isfinite(denom) || denom <= EPS_PIVOT) continue;
        real_t dl = xpbd_omega * (-(C_loc[r] + alpha_tilde * lam_loc[r] + gamma * dC_loc[r])) / denom;
        if (r_isfinite(dl)) d_lam_loc[r] = dl;
    }

    real_t d_lam_w[3] = {
        d_lam_loc[0] * d1[0] + d_lam_loc[1] * d2[0] + d_lam_loc[2] * d3[0],
        d_lam_loc[0] * d1[1] + d_lam_loc[1] * d2[1] + d_lam_loc[2] * d3[1],
        d_lam_loc[0] * d1[2] + d_lam_loc[1] * d2[2] + d_lam_loc[2] * d3[2]
    };

    lam_ss_env[om3 + 0] = lam_w[0] + d_lam_w[0];
    lam_ss_env[om3 + 1] = lam_w[1] + d_lam_w[1];
    lam_ss_env[om3 + 2] = lam_w[2] + d_lam_w[2];

    if (w_a > R(0.0)) {
        x_env[oa + 0] = xa[0] - w_a * d_lam_w[0];
        x_env[oa + 1] = xa[1] - w_a * d_lam_w[1];
        x_env[oa + 2] = xa[2] - w_a * d_lam_w[2];
    }
    if (w_b > R(0.0)) {
        x_env[ob + 0] = xb[0] + w_b * d_lam_w[0];
        x_env[ob + 1] = xb[1] + w_b * d_lam_w[1];
        x_env[ob + 2] = xb[2] + w_b * d_lam_w[2];
    }
    if (!e_pin) {
        real_t dth[3] = {
            +w_u0 * l_i * d_lam_loc[1],
            -w_u1 * l_i * d_lam_loc[0],
            R(0.0)
        };
        real_t u_new[4];
        cosserat_qexp_body(uc, dth, u_new);
        #pragma unroll
        for (int c = 0; c < 4; ++c) u_env[om4 + c] = u_new[c];
    }
}

__device__ __forceinline__ void accum_darboux_inertia(
    real_t w_r, const real_t v[3], real_t s_v,
    const real_t w_i[3], real_t scale_g, real_t S[9]
) {
    real_t vx = s_v * v[0], vy = s_v * v[1], vz = s_v * v[2];
    real_t w0 = scale_g * w_i[0];
    real_t w1 = scale_g * w_i[1];
    real_t w2 = scale_g * w_i[2];
    real_t wr2 = w_r * w_r;

    S[0] += wr2 * w0 + vz * vz * w1 + vy * vy * w2;
    S[4] += vz * vz * w0 + wr2 * w1 + vx * vx * w2;
    S[8] += vy * vy * w0 + vx * vx * w1 + wr2 * w2;

    real_t s01 = w_r * vz * (w0 - w1) - vx * vy * w2;
    real_t s02 = w_r * vy * (w2 - w0) - vx * vz * w1;
    real_t s12 = w_r * vx * (w1 - w2) - vy * vz * w0;
    S[1] += s01; S[3] += s01;
    S[2] += s02; S[6] += s02;
    S[5] += s12; S[7] += s12;
}

__device__ __forceinline__ void cosserat_bend_twist_one(
    int j,
    real_t EI_x, real_t EI_y, real_t GJ_t, real_t bend_damping,
    real_t xpbd_omega, real_t dt_sub, int has_elem_pins,
    const real_t* __restrict__ rest_len,
    const real_t* __restrict__ rest_phi,
    const real_t* __restrict__ inv_I_elem,
    const uint8_t* __restrict__ elem_pin_env,
    const real_t* __restrict__ up_env,
    real_t* u_env,
    real_t* lam_bt_env
) {
    int ia = j;
    int ib = j + 1;

    bool use_ep = (has_elem_pins && elem_pin_env != nullptr);
    bool pin_a = (use_ep && elem_pin_env[ia] != 0);
    bool pin_b = (use_ep && elem_pin_env[ib] != 0);
    if (pin_a && pin_b) return;

    real_t l_a = rest_len[ia];
    real_t l_b = rest_len[ib];
    if (!r_isfinite(l_a) || !r_isfinite(l_b) || l_a <= EPS_SAFE || l_b <= EPS_SAFE) return;

    real_t wa[3] = {
        pin_a ? R(0.0) : r_max(r_isfinite(inv_I_elem[ia * 3 + 0]) ? inv_I_elem[ia * 3 + 0] : R(0.0), R(0.0)),
        pin_a ? R(0.0) : r_max(r_isfinite(inv_I_elem[ia * 3 + 1]) ? inv_I_elem[ia * 3 + 1] : R(0.0), R(0.0)),
        pin_a ? R(0.0) : r_max(r_isfinite(inv_I_elem[ia * 3 + 2]) ? inv_I_elem[ia * 3 + 2] : R(0.0), R(0.0))
    };
    real_t wb[3] = {
        pin_b ? R(0.0) : r_max(r_isfinite(inv_I_elem[ib * 3 + 0]) ? inv_I_elem[ib * 3 + 0] : R(0.0), R(0.0)),
        pin_b ? R(0.0) : r_max(r_isfinite(inv_I_elem[ib * 3 + 1]) ? inv_I_elem[ib * 3 + 1] : R(0.0), R(0.0)),
        pin_b ? R(0.0) : r_max(r_isfinite(inv_I_elem[ib * 3 + 2]) ? inv_I_elem[ib * 3 + 2] : R(0.0), R(0.0))
    };

    int oa4 = ia * 4;
    int ob4 = ib * 4;
    real_t ua[4] = {u_env[oa4 + 0], u_env[oa4 + 1], u_env[oa4 + 2], u_env[oa4 + 3]};
    real_t ub[4] = {u_env[ob4 + 0], u_env[ob4 + 1], u_env[ob4 + 2], u_env[ob4 + 3]};
    unit4(ua, ua);
    unit4(ub, ub);

    real_t dot_ab = ua[0] * ub[0] + ua[1] * ub[1] + ua[2] * ub[2] + ua[3] * ub[3];
    real_t s_ab = (dot_ab >= R(0.0)) ? R(1.0) : R(-1.0);
    real_t ubs[4] = {s_ab * ub[0], s_ab * ub[1], s_ab * ub[2], s_ab * ub[3]};

    real_t ua_c[4], q_rel[4];
    qconj(ua, ua_c);
    qmul(ua_c, ubs, q_rel);
    real_t vr[3] = {q_rel[0], q_rel[1], q_rel[2]};
    real_t wr = q_rel[3];

    real_t C_phi[3] = {
        R(2.0) * vr[0] - rest_phi[j * 3 + 0],
        R(2.0) * vr[1] - rest_phi[j * 3 + 1],
        R(2.0) * vr[2] - rest_phi[j * 3 + 2]
    };

    real_t dC_phi[3] = {R(0.0), R(0.0), R(0.0)};
    if (bend_damping > R(0.0)) {
        real_t uap[4] = {up_env[oa4 + 0], up_env[oa4 + 1], up_env[oa4 + 2], up_env[oa4 + 3]};
        real_t ubp[4] = {up_env[ob4 + 0], up_env[ob4 + 1], up_env[ob4 + 2], up_env[ob4 + 3]};
        real_t dp = uap[0] * ubp[0] + uap[1] * ubp[1] + uap[2] * ubp[2] + uap[3] * ubp[3];
        real_t sp = (dp >= R(0.0)) ? R(1.0) : R(-1.0);
        real_t ubps[4] = {sp * ubp[0], sp * ubp[1], sp * ubp[2], sp * ubp[3]};
        real_t uapc[4], qrp[4];
        qconj(uap, uapc);
        qmul(uapc, ubps, qrp);
        dC_phi[0] = R(2.0) * (vr[0] - qrp[0]);
        dC_phi[1] = R(2.0) * (vr[1] - qrp[1]);
        dC_phi[2] = R(2.0) * (vr[2] - qrp[2]);
    }

    real_t l_bar = R(0.5) * (l_a + l_b);
    real_t l_eff_bend = (pin_a != pin_b) ? (R(1.55) * l_bar) : l_bar;
    real_t l_eff_twist = (pin_a != pin_b) ? (R(1.75) * l_bar) : l_bar;
    real_t l_eff_vec[3] = {l_eff_bend, l_eff_bend, l_eff_twist};
    real_t dt2 = r_max(dt_sub * dt_sub, R(1e-24));
    real_t K_bt[3] = {EI_x, EI_y, GJ_t};

    real_t alpha_t[3], gamma_t[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        alpha_t[k] = l_eff_vec[k] / r_max(K_bt[k] * dt2, R(1e-24));
        gamma_t[k] = (bend_damping > R(0.0))
                         ? r_min(bend_damping / r_max(K_bt[k] * dt_sub, R(1e-18)), R(0.25))
                         : R(0.0);
    }

    real_t S[9] = {
        alpha_t[0], R(0.0),     R(0.0),
        R(0.0),     alpha_t[1], R(0.0),
        R(0.0),     R(0.0),     alpha_t[2]
    };
    real_t g_avg = R(1.0) + (gamma_t[0] + gamma_t[1] + gamma_t[2]) * (R(1.0) / R(3.0));
    if (!pin_a) accum_darboux_inertia(wr, vr, R(-1.0), wa, g_avg, S);
    if (!pin_b) accum_darboux_inertia(wr, vr, R(+1.0), wb, g_avg, S);

    int l_off = j * 3;
    real_t lam[3] = {lam_bt_env[l_off + 0], lam_bt_env[l_off + 1], lam_bt_env[l_off + 2]};
    real_t rhs[3] = {
        xpbd_omega * (-(C_phi[0] + alpha_t[0] * lam[0] + gamma_t[0] * dC_phi[0])),
        xpbd_omega * (-(C_phi[1] + alpha_t[1] * lam[1] + gamma_t[1] * dC_phi[1])),
        xpbd_omega * (-(C_phi[2] + alpha_t[2] * lam[2] + gamma_t[2] * dC_phi[2]))
    };

    real_t d_lam[3];
    cosserat_solve3x3(S, rhs, d_lam);
    if (!r_isfinite(d_lam[0]) || !r_isfinite(d_lam[1]) || !r_isfinite(d_lam[2])) return;

    lam_bt_env[l_off + 0] = lam[0] + d_lam[0];
    lam_bt_env[l_off + 1] = lam[1] + d_lam[1];
    lam_bt_env[l_off + 2] = lam[2] + d_lam[2];

    real_t vxdl[3];
    cross3(vr, d_lam, vxdl);

    if (!pin_a) {
        real_t dth_a[3] = {
            -wa[0] * (wr * d_lam[0] + vxdl[0]),
            -wa[1] * (wr * d_lam[1] + vxdl[1]),
            -wa[2] * (wr * d_lam[2] + vxdl[2])
        };
        real_t ua_new[4];
        cosserat_qexp_body(ua, dth_a, ua_new);
        #pragma unroll
        for (int c = 0; c < 4; ++c) u_env[oa4 + c] = ua_new[c];
    }
    if (!pin_b) {
        real_t dth_b[3] = {
            +wb[0] * (wr * d_lam[0] - vxdl[0]),
            +wb[1] * (wr * d_lam[1] - vxdl[1]),
            +wb[2] * (wr * d_lam[2] - vxdl[2])
        };
        real_t ub_new[4];
        cosserat_qexp_body(ub, dth_b, ub_new);
        #pragma unroll
        for (int c = 0; c < 4; ++c) u_env[ob4 + c] = ub_new[c];
    }
}

__device__ __forceinline__ void cosserat_sdf_contact_one(
    real_t radius, real_t sdf_mu, int has_node_pins,
    uint8_t pin_flag, const real_t* pin_pos_off,
    const real_t* __restrict__ sdf_buf,
    const real_t* xp_off,
    real_t* x_off
) {
    if (has_node_pins && pin_flag != 0 && pin_pos_off != nullptr) {
        x_off[0] = pin_pos_off[0];
        x_off[1] = pin_pos_off[1];
        x_off[2] = pin_pos_off[2];
        return;
    }

    real_t px = x_off[0], py = x_off[1], pz = x_off[2];
    SdfHit hit = sdf_world_query(px, py, pz, sdf_buf);
    real_t pen = r_max(radius, R(0.0)) - hit.phi;
    if (pen > R(0.0)) {
        real_t nx = hit.normal[0], ny = hit.normal[1], nz = hit.normal[2];
        px += pen * nx;
        py += pen * ny;
        pz += pen * nz;

        real_t dx[3] = {
            px - xp_off[0],
            py - xp_off[1],
            pz - xp_off[2]
        };
        real_t dn = dx[0] * nx + dx[1] * ny + dx[2] * nz;
        real_t dtx = dx[0] - dn * nx;
        real_t dty = dx[1] - dn * ny;
        real_t dtz = dx[2] - dn * nz;
        real_t dt_mag = r_sqrt(dtx * dtx + dty * dty + dtz * dtz);
        if (sdf_mu > R(0.0) && dt_mag > EPS_SAFE) {
            real_t fric = r_min(sdf_mu * pen, dt_mag);
            real_t sc = -fric / dt_mag;
            px += sc * dtx;
            py += sc * dty;
            pz += sc * dtz;
        }
        x_off[0] = px;
        x_off[1] = py;
        x_off[2] = pz;
    }
}

__device__ __forceinline__ void cosserat_finalize_node_one(
    real_t inv_dt, real_t max_speed,
    int has_node_pins, uint8_t pin_flag,
    const real_t* pin_pos_off,
    const real_t* xp_off,
    real_t* x_off,
    real_t* v_off
) {
    if (has_node_pins && pin_flag != 0 && pin_pos_off != nullptr) {
        x_off[0] = pin_pos_off[0];
        x_off[1] = pin_pos_off[1];
        x_off[2] = pin_pos_off[2];
        v_off[0] = R(0.0);
        v_off[1] = R(0.0);
        v_off[2] = R(0.0);
        return;
    }
    real_t vx = (x_off[0] - xp_off[0]) * inv_dt;
    real_t vy = (x_off[1] - xp_off[1]) * inv_dt;
    real_t vz = (x_off[2] - xp_off[2]) * inv_dt;
    if (max_speed > R(0.0)) {
        real_t sp2 = vx * vx + vy * vy + vz * vz;
        if (sp2 > max_speed * max_speed) {
            real_t sc = max_speed / r_sqrt(sp2);
            vx *= sc; vy *= sc; vz *= sc;
        }
    }
    v_off[0] = vx;
    v_off[1] = vy;
    v_off[2] = vz;
}

__device__ __forceinline__ void cosserat_finalize_elem_one(
    real_t inv_dt, real_t max_ang_speed,
    int has_elem_pins, uint8_t pin_flag,
    const real_t* pin_quat_off,
    const real_t* up_off,
    real_t* u_off,
    real_t* w_off
) {
    if (has_elem_pins && pin_flag != 0 && pin_quat_off != nullptr) {
        real_t pq_raw[4] = {
            pin_quat_off[0], pin_quat_off[1], pin_quat_off[2], pin_quat_off[3]
        };
        real_t pq[4];
        unit4(pq_raw, pq);
        #pragma unroll
        for (int c = 0; c < 4; ++c) u_off[c] = pq[c];
        w_off[0] = R(0.0);
        w_off[1] = R(0.0);
        w_off[2] = R(0.0);
        return;
    }
    real_t uc_raw[4] = {u_off[0], u_off[1], u_off[2], u_off[3]};
    real_t up[4] = {up_off[0], up_off[1], up_off[2], up_off[3]};
    real_t uc[4], up_c[4], dq[4];
    unit4(uc_raw, uc);
    #pragma unroll
    for (int c = 0; c < 4; ++c) u_off[c] = uc[c];
    qconj(up, up_c);
    qmul(up_c, uc, dq);
    real_t s = (dq[3] < R(0.0)) ? R(-1.0) : R(1.0);
    real_t k = R(2.0) * s * inv_dt;
    real_t wx = k * dq[0];
    real_t wy = k * dq[1];
    real_t wz = k * dq[2];
    if (max_ang_speed > R(0.0)) {
        real_t w2 = wx * wx + wy * wy + wz * wz;
        if (w2 > max_ang_speed * max_ang_speed) {
            real_t sc = max_ang_speed / r_sqrt(w2);
            wx *= sc; wy *= sc; wz *= sc;
        }
    }
    w_off[0] = wx;
    w_off[1] = wy;
    w_off[2] = wz;
}

extern "C" __global__ void cosserat_predict_kernel(
    int B, int N, int M,
    real_t dt_sub, real_t gx, real_t gy, real_t gz,
    real_t rayleigh_alpha, real_t ang_damping,
    real_t max_speed, real_t max_ang_speed,
    int has_node_pins, int has_elem_pins,
    int has_ext_f, int has_ext_tau,
    const real_t* __restrict__ inv_m_node,
    const real_t* __restrict__ inv_I_elem,
    const uint8_t* __restrict__ node_pin_mask,
    const real_t* __restrict__ node_pin_pos,
    const uint8_t* __restrict__ elem_pin_mask,
    const real_t* __restrict__ elem_pin_quat,
    const real_t* __restrict__ ext_f,
    const real_t* __restrict__ ext_tau,
    real_t* __restrict__ x_prev,
    real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ u_prev,
    real_t* __restrict__ u,
    real_t* __restrict__ w,
    real_t* __restrict__ lam_ss,
    real_t* __restrict__ lam_bt,
    int J
) {
    if (B <= 0 || N < 2 || M < 1 || M >= N || J < 0 || J >= M) return;
    if (inv_m_node == nullptr || inv_I_elem == nullptr || x_prev == nullptr ||
        x == nullptr || v == nullptr || u_prev == nullptr || u == nullptr || w == nullptr ||
        lam_ss == nullptr || (J > 0 && lam_bt == nullptr)) {
        return;
    }
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * N) return;
    int e = tid / N;
    int i = tid - e * N;

    int use_np = (has_node_pins && node_pin_mask != nullptr && node_pin_pos != nullptr) ? 1 : 0;
    int use_ep = (has_elem_pins && elem_pin_mask != nullptr && elem_pin_quat != nullptr) ? 1 : 0;
    int use_ef = (has_ext_f && ext_f != nullptr) ? 1 : 0;
    int use_et = (has_ext_tau && ext_tau != nullptr) ? 1 : 0;
    real_t dt_pos = r_max(dt_sub, R(0.0));

    int n_idx = e * N + i;
    int n_off3 = n_idx * 3;
    real_t damp_v = R(1.0) / (R(1.0) + r_max(rayleigh_alpha, R(0.0)) * dt_pos);
    uint8_t n_pf = use_np ? node_pin_mask[n_idx] : 0;
    cosserat_predict_node_one(
        i, dt_sub, gx, gy, gz, damp_v, max_speed,
        use_np, use_ef, inv_m_node[i], n_pf,
        use_np ? (node_pin_pos + n_off3) : nullptr,
        use_ef ? (ext_f + n_off3) : nullptr,
        x_prev + n_off3, x + n_off3, v + n_off3
    );

    if (i < M) {
        int m_idx = e * M + i;
        int m_off3 = m_idx * 3;
        int m_off4 = m_idx * 4;
        real_t damp_w = R(1.0) / (R(1.0) + r_max(ang_damping, R(0.0)) * dt_pos);
        uint8_t e_pf = use_ep ? elem_pin_mask[m_idx] : 0;
        cosserat_predict_elem_one(
            i, dt_sub, damp_w, max_ang_speed,
            use_ep, use_et, inv_I_elem + i * 3, e_pf,
            use_ep ? (elem_pin_quat + m_off4) : nullptr,
            use_et ? (ext_tau + m_off3) : nullptr,
            u_prev + m_off4, u + m_off4, w + m_off3, lam_ss + m_off3
        );
    }
    if (i < J) {
        int j_off3 = (e * J + i) * 3;
        lam_bt[j_off3 + 0] = R(0.0);
        lam_bt[j_off3 + 1] = R(0.0);
        lam_bt[j_off3 + 2] = R(0.0);
    }
}

extern "C" __global__ void cosserat_stretch_shear_color_kernel(
    int B, int N, int M, int parity, int n_color,
    real_t EA, real_t GA, real_t strain_damping,
    real_t xpbd_omega, real_t dt_sub,
    int has_node_pins, int has_elem_pins,
    const real_t* __restrict__ rest_len,
    const real_t* __restrict__ inv_m_node,
    const real_t* __restrict__ inv_I_elem,
    const uint8_t* __restrict__ node_pin_mask,
    const uint8_t* __restrict__ elem_pin_mask,
    const real_t* __restrict__ x_prev,
    const real_t* __restrict__ u_prev,
    real_t* __restrict__ x,
    real_t* __restrict__ u,
    real_t* __restrict__ lam_ss
) {
    if (B <= 0 || N < 2 || M < 1 || M >= N || n_color <= 0) return;
    if (rest_len == nullptr || inv_m_node == nullptr || inv_I_elem == nullptr ||
        x_prev == nullptr || u_prev == nullptr || x == nullptr || u == nullptr || lam_ss == nullptr) {
        return;
    }
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * n_color) return;
    int e = tid / n_color;
    int k_loc = tid - e * n_color;
    int i = 2 * k_loc + parity;
    if (i >= M) return;

    int use_np = (has_node_pins && node_pin_mask != nullptr) ? 1 : 0;
    int use_ep = (has_elem_pins && elem_pin_mask != nullptr) ? 1 : 0;
    int n_base = e * N;
    int m_base = e * M;
    cosserat_stretch_shear_one(
        i, EA, GA, strain_damping, xpbd_omega, dt_sub,
        use_np, use_ep,
        rest_len, inv_m_node, inv_I_elem,
        use_np ? (node_pin_mask + n_base) : nullptr,
        use_ep ? (elem_pin_mask + m_base) : nullptr,
        x_prev + n_base * 3, u_prev + m_base * 4,
        x + n_base * 3, u + m_base * 4, lam_ss + m_base * 3
    );
}

extern "C" __global__ void cosserat_bend_twist_color_kernel(
    int B, int M, int J, int parity, int n_color,
    real_t EI_x, real_t EI_y, real_t GJ_t, real_t bend_damping,
    real_t xpbd_omega, real_t dt_sub, int has_elem_pins,
    const real_t* __restrict__ rest_len,
    const real_t* __restrict__ rest_phi,
    const real_t* __restrict__ inv_I_elem,
    const uint8_t* __restrict__ elem_pin_mask,
    const real_t* __restrict__ u_prev,
    real_t* __restrict__ u,
    real_t* __restrict__ lam_bt
) {
    if (B <= 0 || M < 2 || J <= 0 || J >= M || n_color <= 0) return;
    if (rest_len == nullptr || rest_phi == nullptr || inv_I_elem == nullptr ||
        u_prev == nullptr || u == nullptr || lam_bt == nullptr) {
        return;
    }
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * n_color) return;
    int e = tid / n_color;
    int k_loc = tid - e * n_color;
    int j = 2 * k_loc + parity;
    if (j >= J) return;

    int use_ep = (has_elem_pins && elem_pin_mask != nullptr) ? 1 : 0;
    int m_base = e * M;
    cosserat_bend_twist_one(
        j, EI_x, EI_y, GJ_t, bend_damping, xpbd_omega, dt_sub, use_ep,
        rest_len, rest_phi, inv_I_elem,
        use_ep ? (elem_pin_mask + m_base) : nullptr,
        u_prev + m_base * 4, u + m_base * 4, lam_bt + (e * J) * 3
    );
}

extern "C" __global__ void cosserat_sdf_contact_kernel(
    int B, int N,
    real_t radius, real_t sdf_mu, int has_node_pins,
    const uint8_t* __restrict__ node_pin_mask,
    const real_t* __restrict__ node_pin_pos,
    const real_t* __restrict__ sdf_buf,
    const real_t* __restrict__ x_prev,
    real_t* __restrict__ x
) {
    if (B <= 0 || N <= 0 || x_prev == nullptr || x == nullptr) return;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int off = idx * 3;
    int use_np = (has_node_pins && node_pin_mask != nullptr && node_pin_pos != nullptr) ? 1 : 0;
    uint8_t n_pf = use_np ? node_pin_mask[idx] : 0;
    cosserat_sdf_contact_one(
        radius, sdf_mu, use_np, n_pf,
        use_np ? (node_pin_pos + off) : nullptr,
        sdf_buf, x_prev + off, x + off
    );
}

extern "C" __global__ void cosserat_finalize_kernel(
    int B, int N, int M,
    real_t dt_sub, real_t max_speed, real_t max_ang_speed,
    int has_node_pins, int has_elem_pins,
    const uint8_t* __restrict__ node_pin_mask,
    const real_t* __restrict__ node_pin_pos,
    const uint8_t* __restrict__ elem_pin_mask,
    const real_t* __restrict__ elem_pin_quat,
    const real_t* __restrict__ x_prev,
    const real_t* __restrict__ u_prev,
    real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ u,
    real_t* __restrict__ w
) {
    if (B <= 0 || N < 2 || M < 1 || M >= N) return;
    if (x_prev == nullptr || u_prev == nullptr || x == nullptr || v == nullptr || u == nullptr || w == nullptr) return;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * N) return;
    int e = tid / N;
    int i = tid - e * N;
    real_t inv_dt = R(1.0) / r_max(dt_sub, R(1e-12));

    int use_np = (has_node_pins && node_pin_mask != nullptr && node_pin_pos != nullptr) ? 1 : 0;
    int use_ep = (has_elem_pins && elem_pin_mask != nullptr && elem_pin_quat != nullptr) ? 1 : 0;

    int n_idx = e * N + i;
    int n_off3 = n_idx * 3;
    uint8_t n_pf = use_np ? node_pin_mask[n_idx] : 0;
    cosserat_finalize_node_one(
        inv_dt, max_speed, use_np, n_pf,
        use_np ? (node_pin_pos + n_off3) : nullptr,
        x_prev + n_off3, x + n_off3, v + n_off3
    );

    if (i < M) {
        int m_idx = e * M + i;
        int m_off3 = m_idx * 3;
        int m_off4 = m_idx * 4;
        uint8_t e_pf = use_ep ? elem_pin_mask[m_idx] : 0;
        cosserat_finalize_elem_one(
            inv_dt, max_ang_speed, use_ep, e_pf,
            use_ep ? (elem_pin_quat + m_off4) : nullptr,
            u_prev + m_off4, u + m_off4, w + m_off3
        );
    }
}

extern "C" __global__ void cosserat_rod_fused_mega_kernel(
    int B, int N, int M, int J,
    int n_sub, int xpbd_iters,
    real_t dt_sub, real_t gx, real_t gy, real_t gz,
    real_t rayleigh_alpha, real_t ang_damping,
    real_t max_speed, real_t max_ang_speed,
    real_t EA, real_t GA, real_t strain_damping,
    real_t EI_x, real_t EI_y, real_t GJ_t, real_t bend_damping,
    real_t xpbd_omega, real_t radius, real_t sdf_mu,
    int has_node_pins, int has_elem_pins, int has_ext_f, int has_ext_tau,
    const real_t* __restrict__ rest_len,
    const real_t* __restrict__ rest_phi,
    const real_t* __restrict__ inv_m_node,
    const real_t* __restrict__ inv_I_elem,
    const uint8_t* __restrict__ node_pin_mask,
    const real_t* __restrict__ node_pin_pos,
    const uint8_t* __restrict__ elem_pin_mask,
    const real_t* __restrict__ elem_pin_quat,
    const real_t* __restrict__ ext_f,
    const real_t* __restrict__ ext_tau,
    const real_t* __restrict__ sdf_buf,
    real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ u,
    real_t* __restrict__ w
) {
    if (B <= 0 || N < 2 || M < 1 || M >= N || J < 0 || J >= M || n_sub <= 0) return;
    if (rest_len == nullptr || inv_m_node == nullptr || inv_I_elem == nullptr ||
        x == nullptr || v == nullptr || u == nullptr || w == nullptr ||
        (J > 0 && rest_phi == nullptr)) {
        return;
    }
    int e = blockIdx.x;
    if (e >= B) return;
    int tid = threadIdx.x;
    int bd = blockDim.x;
    int j_alloc = (J > 0) ? J : 1;
    int use_np = (has_node_pins && node_pin_mask != nullptr && node_pin_pos != nullptr) ? 1 : 0;
    int use_ep = (has_elem_pins && elem_pin_mask != nullptr && elem_pin_quat != nullptr) ? 1 : 0;
    int use_ef = (has_ext_f && ext_f != nullptr) ? 1 : 0;
    int use_et = (has_ext_tau && ext_tau != nullptr) ? 1 : 0;

    extern __shared__ unsigned char smem_raw[];
    size_t off_b = 0;
    real_t* s_x      = (real_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)N * 3u * sizeof(real_t));
    real_t* s_xp     = (real_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)N * 3u * sizeof(real_t));
    real_t* s_v      = (real_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)N * 3u * sizeof(real_t));
    real_t* s_u      = (real_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)M * 4u * sizeof(real_t));
    real_t* s_up     = (real_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)M * 4u * sizeof(real_t));
    real_t* s_w      = (real_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)M * 3u * sizeof(real_t));
    real_t* s_lam_ss = (real_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)M * 3u * sizeof(real_t));
    real_t* s_lam_bt = (real_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)j_alloc * 3u * sizeof(real_t));
    real_t* s_invm   = (real_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)N * sizeof(real_t));
    real_t* s_invI   = (real_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)M * 3u * sizeof(real_t));
    real_t* s_rlen   = (real_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)M * sizeof(real_t));
    real_t* s_rphi   = (real_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)j_alloc * 3u * sizeof(real_t));
    uint8_t* s_npm = nullptr;
    if (has_node_pins) {
        s_npm = (uint8_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)N);
    }
    uint8_t* s_epm = nullptr;
    if (has_elem_pins) {
        s_epm = (uint8_t*)(smem_raw + off_b); off_b = cosserat_smem_align8(off_b + (size_t)M);
    }

    int n_base = e * N;
    int m_base = e * M;
    real_t* x_env = x + n_base * 3;
    real_t* v_env = v + n_base * 3;
    real_t* u_env = u + m_base * 4;
    real_t* w_env = w + m_base * 3;
    const real_t* npp_env = use_np ? (node_pin_pos + n_base * 3) : nullptr;
    const real_t* epq_env = use_ep ? (elem_pin_quat + m_base * 4) : nullptr;
    const real_t* ef_env  = use_ef ? (ext_f + n_base * 3) : nullptr;
    const real_t* et_env  = use_et ? (ext_tau + m_base * 3) : nullptr;

    for (int i = tid; i < 3 * N; i += bd) {
        s_x[i] = x_env[i];
        s_v[i] = v_env[i];
    }
    for (int i = tid; i < 4 * M; i += bd) s_u[i] = u_env[i];
    for (int i = tid; i < 3 * M; i += bd) {
        s_w[i] = w_env[i];
        s_invI[i] = inv_I_elem[i];
    }
    for (int i = tid; i < N; i += bd) {
        s_invm[i] = inv_m_node[i];
        if (has_node_pins) s_npm[i] = use_np ? node_pin_mask[n_base + i] : (uint8_t)0;
    }
    for (int i = tid; i < M; i += bd) {
        s_rlen[i] = rest_len[i];
        if (has_elem_pins) s_epm[i] = use_ep ? elem_pin_mask[m_base + i] : (uint8_t)0;
    }
    if (J > 0) {
        for (int i = tid; i < 3 * J; i += bd) s_rphi[i] = rest_phi[i];
    }
    __syncthreads();

    real_t dt_pos = r_max(dt_sub, R(0.0));
    real_t damp_v = R(1.0) / (R(1.0) + r_max(rayleigh_alpha, R(0.0)) * dt_pos);
    real_t damp_w = R(1.0) / (R(1.0) + r_max(ang_damping, R(0.0)) * dt_pos);
    real_t inv_dt = R(1.0) / r_max(dt_sub, R(1e-12));

    for (int sub = 0; sub < n_sub; ++sub) {
        for (int i = tid; i < N; i += bd) {
            int off3 = i * 3;
            uint8_t n_pf = use_np ? s_npm[i] : 0;
            cosserat_predict_node_one(
                i, dt_sub, gx, gy, gz, damp_v, max_speed,
                use_np, use_ef, s_invm[i], n_pf,
                use_np ? (npp_env + off3) : nullptr,
                use_ef ? (ef_env + off3) : nullptr,
                s_xp + off3, s_x + off3, s_v + off3
            );
        }
        for (int i = tid; i < M; i += bd) {
            int off3 = i * 3;
            int off4 = i * 4;
            uint8_t e_pf = use_ep ? s_epm[i] : 0;
            cosserat_predict_elem_one(
                i, dt_sub, damp_w, max_ang_speed,
                use_ep, use_et, s_invI + off3, e_pf,
                use_ep ? (epq_env + off4) : nullptr,
                use_et ? (et_env + off3) : nullptr,
                s_up + off4, s_u + off4, s_w + off3, s_lam_ss + off3
            );
        }
        if (J > 0) {
            for (int j = tid; j < J; j += bd) {
                int j3 = j * 3;
                s_lam_bt[j3 + 0] = R(0.0);
                s_lam_bt[j3 + 1] = R(0.0);
                s_lam_bt[j3 + 2] = R(0.0);
            }
        }
        __syncthreads();

        for (int it = 0; it < xpbd_iters; ++it) {
            for (int parity = 0; parity < 2; ++parity) {
                int n_color = (M - parity + 1) >> 1;
                if (n_color > 0) {
                    for (int k_loc = tid; k_loc < n_color; k_loc += bd) {
                        int i = 2 * k_loc + parity;
                        cosserat_stretch_shear_one(
                            i, EA, GA, strain_damping, xpbd_omega, dt_sub,
                            use_np, use_ep,
                            s_rlen, s_invm, s_invI, s_npm, s_epm,
                            s_xp, s_up, s_x, s_u, s_lam_ss
                        );
                    }
                    __syncthreads();
                }
            }

            if (J > 0) {
                for (int parity = 0; parity < 2; ++parity) {
                    int n_color = (J - parity + 1) >> 1;
                    if (n_color > 0) {
                        for (int k_loc = tid; k_loc < n_color; k_loc += bd) {
                            int j = 2 * k_loc + parity;
                            cosserat_bend_twist_one(
                                j, EI_x, EI_y, GJ_t, bend_damping, xpbd_omega, dt_sub, use_ep,
                                s_rlen, s_rphi, s_invI, s_epm,
                                s_up, s_u, s_lam_bt
                            );
                        }
                        __syncthreads();
                    }
                }
            }

            for (int i = tid; i < N; i += bd) {
                int off3 = i * 3;
                uint8_t n_pf = use_np ? s_npm[i] : 0;
                cosserat_sdf_contact_one(
                    radius, sdf_mu, use_np, n_pf,
                    use_np ? (npp_env + off3) : nullptr,
                    sdf_buf, s_xp + off3, s_x + off3
                );
            }
            __syncthreads();
        }

        for (int i = tid; i < N; i += bd) {
            int off3 = i * 3;
            uint8_t n_pf = use_np ? s_npm[i] : 0;
            cosserat_finalize_node_one(
                inv_dt, max_speed, use_np, n_pf,
                use_np ? (npp_env + off3) : nullptr,
                s_xp + off3, s_x + off3, s_v + off3
            );
        }
        for (int i = tid; i < M; i += bd) {
            int off3 = i * 3;
            int off4 = i * 4;
            uint8_t e_pf = use_ep ? s_epm[i] : 0;
            cosserat_finalize_elem_one(
                inv_dt, max_ang_speed, use_ep, e_pf,
                use_ep ? (epq_env + off4) : nullptr,
                s_up + off4, s_u + off4, s_w + off3
            );
        }
        __syncthreads();
    }

    for (int i = tid; i < 3 * N; i += bd) {
        x_env[i] = s_x[i];
        v_env[i] = s_v[i];
    }
    for (int i = tid; i < 4 * M; i += bd) u_env[i] = s_u[i];
    for (int i = tid; i < 3 * M; i += bd) w_env[i] = s_w[i];
}
