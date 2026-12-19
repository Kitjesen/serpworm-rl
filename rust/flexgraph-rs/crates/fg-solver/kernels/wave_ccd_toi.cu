// Standalone NVRTC CUDA C++ Continuous Collision Detection (CCD & TOI) Kernels (Wave 8).
// Compile with `-DFG_USE_FP64=0` (FP32) or `-DFG_USE_FP64=1` (FP64), strict IEEE arithmetic.
//
// Runtime-tagged `sdf_buf` format (pass nullptr for empty world):
//   sdf_buf[0] = n_prims (as real_t, cast to int)
//   Followed sequentially by tagged primitive records:
//     tag 1 (HeightField, 8 reals): [1, mat_id, sx, sy, amp, kx, ky, z_off]
//     tag 2 (Box,         8 reals): [2, mat_id, cx, cy, cz, bx, by, bz]
//     tag 3 (Sphere,      8 reals): [3, mat_id, cx, cy, cz, radius, interior_flag, 0]
//     tag 4 (Capsule,    14 reals): [4, mat_id, ax, ay, az, abx, aby, abz, ab_len2, seg_len, tx, ty, tz, radius]
//     tag 5 (Cylinder,   10 reals): [5, mat_id, cx, cy, cz, axx, axy, axz, radius, half_h]
//     tag 6 (Plane,       6 reals): [6, mat_id, nx, ny, nz, d]   (phi = dot(n, p) - d)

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
#define r_atan2(y, x) atan2(y, x)
#define r_hypot(a, b) hypot(a, b)
#define r_abs(x) fabs(x)
#define r_max(a, b) fmax(a, b)
#define r_min(a, b) fmin(a, b)
#define r_isfinite(x) isfinite(x)
#define EPS_NORM 1e-15
#define EPS_SAFE 1e-12
#define EPS_PIVOT 1e-28
#define CCD_HIT_EPS    R(1e-11)
#define CCD_BISECT_TOL R(1e-13)
#define CCD_BISECT_IT  48
#else
typedef float real_t;
#define R(x) ((float)(x))
#define r_sqrt(x) sqrtf(x)
#define r_sin(x) sinf(x)
#define r_cos(x) cosf(x)
#define r_atan2(y, x) atan2f(y, x)
#define r_hypot(a, b) hypotf(a, b)
#define r_abs(x) fabsf(x)
#define r_max(a, b) fmaxf(a, b)
#define r_min(a, b) fminf(a, b)
#define r_isfinite(x) isfinite(x)
#define EPS_NORM 1e-12f
#define EPS_SAFE 1e-9f
#define EPS_PIVOT 1e-18f
#define CCD_HIT_EPS    R(5e-7)
#define CCD_BISECT_TOL R(1e-7)
#define CCD_BISECT_IT  28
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

__device__ __forceinline__ void qexp_step(const real_t q[4], const real_t ang_vel[3], real_t dt, real_t out[4]) {
    real_t ox = R(0.5) * dt * ang_vel[0];
    real_t oy = R(0.5) * dt * ang_vel[1];
    real_t oz = R(0.5) * dt * ang_vel[2];
    real_t t2 = ox * ox + oy * oy + oz * oz;
    if (!r_isfinite(t2)) {
        unit4(q, out);
        return;
    }
    real_t th = r_sqrt(t2);
    real_t sc = (th < R(1e-6))
                    ? (R(1.0) - t2 * (R(1.0) / R(6.0)) + t2 * t2 * (R(1.0) / R(120.0)))
                    : (r_sin(th) / th);
    real_t eq[4] = {ox * sc, oy * sc, oz * sc, r_cos(th)};
    real_t qn[4];
    qmul(eq, q, qn);
    unit4(qn, out);
}

__device__ __forceinline__ void quat_log_exact(const real_t q_in[4], real_t out[3]) {
    real_t s = (q_in[3] < R(0.0)) ? R(-1.0) : R(1.0);
    real_t x = s * q_in[0], y = s * q_in[1], z = s * q_in[2], w = s * q_in[3];
    real_t n2 = x * x + y * y + z * z;
    real_t ratio;
#if FG_USE_FP64
    if (n2 < R(1e-12)) {
        real_t ws = r_max(w, R(1e-8));
        real_t ws3 = ws * ws * ws;
        real_t ws5 = ws3 * ws * ws;
        ratio = R(2.0) / ws - R(2.0) * n2 / (R(3.0) * ws3) + R(2.0) * n2 * n2 / (R(5.0) * ws5);
    } else {
        real_t n = r_sqrt(n2);
        ratio = R(2.0) * r_atan2(n, w) / n;
    }
#else
    if (n2 < R(1e-6)) {
        real_t ws = r_max(w, R(1e-6));
        real_t ws3 = ws * ws * ws;
        real_t ws5 = ws3 * ws * ws;
        ratio = R(2.0) / ws - R(2.0) * n2 / (R(3.0) * ws3) + R(2.0) * n2 * n2 / (R(5.0) * ws5);
    } else {
        real_t n = r_sqrt(n2);
        ratio = R(2.0) * r_atan2(n, w) / n;
    }
#endif
    out[0] = x * ratio;
    out[1] = y * ratio;
    out[2] = z * ratio;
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

// ---------------------------------------------------------------------------
// Core CCD Device Helpers (verbatim port from flexgraph/collision/ccd_gpu.py)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void ccd_safe_unit4_xyzw(const real_t q_in[4], int is_wxyz, real_t q_out[4]) {
    real_t q[4];
    if (is_wxyz != 0) {
        q[0] = q_in[1]; q[1] = q_in[2]; q[2] = q_in[3]; q[3] = q_in[0];
    } else {
        q[0] = q_in[0]; q[1] = q_in[1]; q[2] = q_in[2]; q[3] = q_in[3];
    }
    real_t n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if (!r_isfinite(n2) || n2 <= EPS_PIVOT) {
        q_out[0] = R(0.0); q_out[1] = R(0.0); q_out[2] = R(0.0); q_out[3] = R(1.0);
        return;
    }
    real_t inv = R(1.0) / r_sqrt(n2);
    q_out[0] = q[0] * inv; q_out[1] = q[1] * inv; q_out[2] = q[2] * inv; q_out[3] = q[3] * inv;
}

__device__ __forceinline__ void ccd_safe_dir3(const real_t v[3], const real_t fb[3], real_t out[3]) {
    real_t n2 = dot3(v, v);
    if (r_isfinite(n2) && n2 > EPS_PIVOT) {
        real_t inv = R(1.0) / r_sqrt(n2);
        out[0] = v[0] * inv; out[1] = v[1] * inv; out[2] = v[2] * inv;
        return;
    }
    real_t fn2 = dot3(fb, fb);
    if (r_isfinite(fn2) && fn2 > EPS_PIVOT) {
        real_t inv = R(1.0) / r_sqrt(fn2);
        out[0] = fb[0] * inv; out[1] = fb[1] * inv; out[2] = fb[2] * inv;
        return;
    }
    out[0] = R(0.0); out[1] = R(0.0); out[2] = R(1.0);
}

__device__ __forceinline__ bool ccd_slab_aabb(
    const real_t x0[3], const real_t d[3],
    const real_t bmin[3], const real_t bmax[3], real_t pad,
    real_t t_min, real_t t_max,
    real_t& t_enter, real_t& t_exit
) {
    real_t lo = t_min;
    real_t hi = t_max;
    if (lo > hi) return false;
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        real_t amin = bmin[a] - pad;
        real_t amax = bmax[a] + pad;
        if (r_abs(d[a]) <= EPS_PIVOT) {
            if (x0[a] < amin || x0[a] > amax) return false;
        } else {
            real_t inv = R(1.0) / d[a];
            real_t t0 = (amin - x0[a]) * inv;
            real_t t1 = (amax - x0[a]) * inv;
            real_t t_near = (t0 < t1) ? t0 : t1;
            real_t t_far  = (t0 > t1) ? t0 : t1;
            if (t_near > lo) lo = t_near;
            if (t_far  < hi) hi = t_far;
            if (lo > hi) return false;
        }
    }
    t_enter = lo;
    t_exit = hi;
    return true;
}

__device__ __forceinline__ bool ccd_sphere_plane_core(
    const real_t a0[3], const real_t va[3], real_t ra,
    const real_t pn_raw[3], real_t p_off,
    real_t t_max,
    real_t& out_t, real_t out_pt[3], real_t out_n[3]
) {
    real_t n2 = dot3(pn_raw, pn_raw);
    if (!r_isfinite(n2) || n2 <= EPS_PIVOT) return false;
    real_t inv = R(1.0) / r_sqrt(n2);
    real_t n[3] = {pn_raw[0] * inv, pn_raw[1] * inv, pn_raw[2] * inv};
    real_t d = p_off * inv;
    real_t r = r_max(ra, R(0.0));
    real_t phi0 = dot3(n, a0) - d;
    real_t f0 = phi0 - r;
    if (!r_isfinite(f0)) return false;
    if (f0 <= R(0.0)) {
        out_t = R(0.0);
        out_n[0] = n[0]; out_n[1] = n[1]; out_n[2] = n[2];
        out_pt[0] = a0[0] - phi0 * n[0];
        out_pt[1] = a0[1] - phi0 * n[1];
        out_pt[2] = a0[2] - phi0 * n[2];
        return true;
    }
    real_t vn = dot3(n, va);
    if (!r_isfinite(vn)) return false;
    if (vn < -EPS_PIVOT) {
        real_t t_hit = f0 / (-vn);
        if (t_hit >= R(0.0) && t_hit <= t_max) {
            out_t = t_hit;
            out_n[0] = n[0]; out_n[1] = n[1]; out_n[2] = n[2];
            out_pt[0] = (a0[0] + t_hit * va[0]) - r * n[0];
            out_pt[1] = (a0[1] + t_hit * va[1]) - r * n[1];
            out_pt[2] = (a0[2] + t_hit * va[2]) - r * n[2];
            return true;
        }
    }
    return false;
}

__device__ __forceinline__ bool ccd_sphere_pair_core(
    const real_t a0[3], const real_t va[3], real_t ra,
    const real_t b0[3], const real_t vb[3], real_t rb,
    real_t t_max,
    real_t& out_t, real_t out_pt[3], real_t out_n[3]
) {
    real_t p[3] = {a0[0] - b0[0], a0[1] - b0[1], a0[2] - b0[2]};
    real_t v[3] = {va[0] - vb[0], va[1] - vb[1], va[2] - vb[2]};
    real_t ra_p = r_max(ra, R(0.0));
    real_t rb_p = r_max(rb, R(0.0));
    real_t r_sum = ra_p + rb_p;
    real_t p2 = dot3(p, p);
    real_t r2 = r_sum * r_sum;
    real_t C = p2 - r2;
    if (!r_isfinite(C)) return false;

    if (C <= R(0.0)) {
        real_t nv[3] = {-v[0], -v[1], -v[2]};
        ccd_safe_dir3(p, nv, out_n);
        real_t pa_s[3] = {a0[0] - ra_p * out_n[0], a0[1] - ra_p * out_n[1], a0[2] - ra_p * out_n[2]};
        real_t pb_s[3] = {b0[0] + rb_p * out_n[0], b0[1] + rb_p * out_n[1], b0[2] + rb_p * out_n[2]};
        out_t = R(0.0);
        out_pt[0] = R(0.5) * (pa_s[0] + pb_s[0]);
        out_pt[1] = R(0.5) * (pa_s[1] + pb_s[1]);
        out_pt[2] = R(0.5) * (pa_s[2] + pb_s[2]);
        return true;
    }

    real_t A = dot3(v, v);
    real_t B = dot3(p, v);
    if (!r_isfinite(A) || !r_isfinite(B) || A <= EPS_PIVOT || B >= R(0.0)) return false;

    real_t t_ca = -B / A;
    if (!r_isfinite(t_ca)) return false;
    if (t_ca > t_max) {
        real_t p_end[3] = {p[0] + t_max * v[0], p[1] + t_max * v[1], p[2] + t_max * v[2]};
        if (dot3(p_end, p_end) > r2) return false;
        t_ca = t_max;
    }
    real_t p_ca[3] = {p[0] + t_ca * v[0], p[1] + t_ca * v[1], p[2] + t_ca * v[2]};
    real_t disc = A * (r2 - dot3(p_ca, p_ca));
    if (disc < R(0.0)) {
        real_t d_raw = B * B - A * C;
        if (d_raw < R(0.0)) return false;
        disc = d_raw;
    }

    real_t q_cit = -B + r_sqrt(r_max(disc, R(0.0)));
    real_t t_hit = (q_cit > EPS_PIVOT) ? (C / q_cit) : t_ca;
    if (!r_isfinite(t_hit)) return false;
    if (t_hit < R(0.0)) t_hit = R(0.0);
    if (t_hit > t_max) return false;

    real_t r_vec[3] = {p[0] + t_hit * v[0], p[1] + t_hit * v[1], p[2] + t_hit * v[2]};
    real_t f_val = dot3(r_vec, r_vec) - r2;
    real_t df_val = R(2.0) * dot3(r_vec, v);
    if (df_val < -EPS_PIVOT) {
        real_t t_new = r_clamp(t_hit - f_val / df_val, R(0.0), t_max);
        real_t r_new[3] = {p[0] + t_new * v[0], p[1] + t_new * v[1], p[2] + t_new * v[2]};
        if (r_abs(dot3(r_new, r_new) - r2) <= r_abs(f_val)) {
            t_hit = t_new;
        }
    }

    real_t ah[3] = {a0[0] + t_hit * va[0], a0[1] + t_hit * va[1], a0[2] + t_hit * va[2]};
    real_t bh[3] = {b0[0] + t_hit * vb[0], b0[1] + t_hit * vb[1], b0[2] + t_hit * vb[2]};
    real_t rel[3] = {ah[0] - bh[0], ah[1] - bh[1], ah[2] - bh[2]};
    real_t nv[3] = {-v[0], -v[1], -v[2]};
    ccd_safe_dir3(rel, nv, out_n);
    out_t = t_hit;
    out_pt[0] = bh[0] + rb_p * out_n[0];
    out_pt[1] = bh[1] + rb_p * out_n[1];
    out_pt[2] = bh[2] + rb_p * out_n[2];
    return true;
}

__device__ __forceinline__ SdfHit eval_moving_box_at_t(
    const real_t s0[3], const real_t vs[3],
    const real_t bx0[3], const real_t vb[3],
    const real_t q0[4], const real_t omega[3],
    const real_t h_ext[3], real_t t,
    real_t s_world_out[3], real_t n_world_out[3]
) {
    real_t sw[3] = {s0[0] + t * vs[0], s0[1] + t * vs[1], s0[2] + t * vs[2]};
    real_t bw[3] = {bx0[0] + t * vb[0], bx0[1] + t * vb[1], bx0[2] + t * vb[2]};
    real_t qt[4], Rm[9];
    qexp_step(q0, omega, t, qt);
    qto_mat(qt, Rm);

    real_t dp[3] = {sw[0] - bw[0], sw[1] - bw[1], sw[2] - bw[2]};
    real_t p_loc[3] = {
        Rm[0] * dp[0] + Rm[3] * dp[1] + Rm[6] * dp[2],
        Rm[1] * dp[0] + Rm[4] * dp[1] + Rm[7] * dp[2],
        Rm[2] * dp[0] + Rm[5] * dp[1] + Rm[8] * dp[2]
    };
    SdfHit h = sdf_box(p_loc[0], p_loc[1], p_loc[2], R(0.0), R(0.0), R(0.0), h_ext[0], h_ext[1], h_ext[2], 0);
    s_world_out[0] = sw[0]; s_world_out[1] = sw[1]; s_world_out[2] = sw[2];
    n_world_out[0] = Rm[0] * h.normal[0] + Rm[1] * h.normal[1] + Rm[2] * h.normal[2];
    n_world_out[1] = Rm[3] * h.normal[0] + Rm[4] * h.normal[1] + Rm[5] * h.normal[2];
    n_world_out[2] = Rm[6] * h.normal[0] + Rm[7] * h.normal[1] + Rm[8] * h.normal[2];
    return h;
}

__device__ __noinline__ bool ccd_sphere_box_core(
    const real_t s0[3], const real_t s1[3], real_t r_sph,
    const real_t bx0[3], const real_t bq0_raw[4],
    const real_t bx1[3], const real_t bq1_raw[4],
    const real_t h_ext[3], int q_wxyz, int max_steps,
    real_t& out_t, real_t out_pt[3], real_t out_n[3]
) {
    real_t r_pos = r_max(r_sph, R(0.0));
    real_t h_s[3] = {r_max(h_ext[0], R(0.0)), r_max(h_ext[1], R(0.0)), r_max(h_ext[2], R(0.0))};
    real_t vs[3] = {s1[0] - s0[0], s1[1] - s0[1], s1[2] - s0[2]};
    real_t vb[3] = {bx1[0] - bx0[0], bx1[1] - bx0[1], bx1[2] - bx0[2]};

    real_t q0[4], q1[4];
    ccd_safe_unit4_xyzw(bq0_raw, q_wxyz, q0);
    ccd_safe_unit4_xyzw(bq1_raw, q_wxyz, q1);
    if (q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3] < R(0.0)) {
        q1[0] = -q1[0]; q1[1] = -q1[1]; q1[2] = -q1[2]; q1[3] = -q1[3];
    }
    real_t q0_inv[4], dq[4], omega[3];
    qconj(q0, q0_inv);
    qmul(q1, q0_inv, dq);
    quat_log_exact(dq, omega);

    real_t sw[3], nw[3];
    SdfHit h = eval_moving_box_at_t(s0, vs, bx0, vb, q0, omega, h_s, R(0.0), sw, nw);
    real_t f = h.phi - r_pos;
    if (!r_isfinite(f)) return false;
    if (f <= R(0.0)) {
        out_t = R(0.0);
        out_n[0] = nw[0]; out_n[1] = nw[1]; out_n[2] = nw[2];
        out_pt[0] = sw[0] - h.phi * nw[0];
        out_pt[1] = sw[1] - h.phi * nw[1];
        out_pt[2] = sw[2] - h.phi * nw[2];
        return true;
    }

    real_t r_corner = r_sqrt(h_s[0] * h_s[0] + h_s[1] * h_s[1] + h_s[2] * h_s[2]);
    real_t r_pad = r_max(R(1e-5), R(1e-5) * r_corner);
    real_t r_bound = r_corner + r_pos + r_pad;
    real_t p_rel[3] = {s0[0] - bx0[0], s0[1] - bx0[1], s0[2] - bx0[2]};
    real_t v_rel[3] = {vs[0] - vb[0], vs[1] - vb[1], vs[2] - vb[2]};
    real_t A_q = dot3(v_rel, v_rel);
    real_t B_q = dot3(p_rel, v_rel);
    real_t C_q = dot3(p_rel, p_rel) - r_bound * r_bound;

    real_t t_lo = R(0.0), t_hi = R(1.0);
    if (C_q > R(0.0)) {
        if (!r_isfinite(A_q) || !r_isfinite(B_q) || A_q <= EPS_PIVOT || B_q >= R(0.0)) return false;
        real_t t_ca = -B_q / A_q;
        if (!r_isfinite(t_ca)) return false;
        if (t_ca > R(1.0)) {
            real_t p_end[3] = {p_rel[0] + v_rel[0], p_rel[1] + v_rel[1], p_rel[2] + v_rel[2]};
            if (dot3(p_end, p_end) > r_bound * r_bound) return false;
            t_ca = R(1.0);
        }
        real_t p_ca[3] = {p_rel[0] + t_ca * v_rel[0], p_rel[1] + t_ca * v_rel[1], p_rel[2] + t_ca * v_rel[2]};
        real_t disc = A_q * (r_bound * r_bound - dot3(p_ca, p_ca));
        if (disc < R(0.0)) return false;
        real_t sq = r_sqrt(disc);
        real_t q_c = -B_q + sq;
        real_t t_ent = (q_c > EPS_PIVOT) ? (C_q / q_c) : t_ca;
        real_t t_ext = (-B_q + sq) / A_q;
        if (!r_isfinite(t_ent) || !r_isfinite(t_ext) || t_ent > R(1.0) || t_ext < R(0.0)) return false;
        t_lo = r_max(R(0.0), t_ent);
        t_hi = r_min(R(1.0), t_ext);
    } else if (A_q > EPS_PIVOT) {
        real_t disc = B_q * B_q - A_q * C_q;
        if (disc >= R(0.0)) {
            real_t sq = r_sqrt(disc);
            real_t t_ext = (B_q > R(0.0)) ? ((-C_q) / r_max(B_q + sq, EPS_PIVOT)) : ((-B_q + sq) / A_q);
            t_hi = r_min(R(1.0), t_ext);
        }
    }

    real_t t = t_lo;
    if (t > R(0.0)) {
        h = eval_moving_box_at_t(s0, vs, bx0, vb, q0, omega, h_s, t, sw, nw);
        f = h.phi - r_pos;
        if (f <= R(0.0)) {
            out_t = t;
            out_n[0] = nw[0]; out_n[1] = nw[1]; out_n[2] = nw[2];
            out_pt[0] = sw[0] - h.phi * nw[0];
            out_pt[1] = sw[1] - h.phi * nw[1];
            out_pt[2] = sw[2] - h.phi * nw[2];
            return true;
        }
    }

    real_t d_lin = r_sqrt(A_q);
    real_t d_ang = norm3(omega);
    real_t lip = d_lin + d_ang * r_corner;
    if (!r_isfinite(lip) || lip <= EPS_PIVOT) return false;

    bool is_static_rot = (d_ang <= R(1e-12));
    real_t omega_rel = is_static_rot ? R(1.0) : R(1.6);
    int steps = (max_steps > 0) ? max_steps : 256;

    for (int it = 0; it < steps; ++it) {
        if (f <= CCD_HIT_EPS) {
            real_t dn = dot3(v_rel, nw);
            real_t rate = (is_static_rot && dn < -EPS_PIVOT) ? (-dn) : lip;
            real_t dt_probe = r_max(R(1.05) * r_max(f, R(0.0)) / r_max(rate, EPS_PIVOT), CCD_HIT_EPS / r_max(lip, R(1.0)));
            real_t t_probe = r_min(t + dt_probe, t_hi);
            if (t_probe > t) {
                real_t sw_p[3], nw_p[3];
                SdfHit hp = eval_moving_box_at_t(s0, vs, bx0, vb, q0, omega, h_s, t_probe, sw_p, nw_p);
                if (hp.phi - r_pos <= R(0.0)) {
                    real_t lo = t, hi = t_probe;
                    SdfHit h_hi = hp;
                    real_t sw_hi[3] = {sw_p[0], sw_p[1], sw_p[2]};
                    real_t nw_hi[3] = {nw_p[0], nw_p[1], nw_p[2]};
                    for (int bi = 0; bi < CCD_BISECT_IT; ++bi) {
                        if ((hi - lo) <= CCD_BISECT_TOL) break;
                        real_t mid = R(0.5) * (lo + hi);
                        real_t sw_m[3], nw_m[3];
                        SdfHit hm = eval_moving_box_at_t(s0, vs, bx0, vb, q0, omega, h_s, mid, sw_m, nw_m);
                        if (hm.phi - r_pos <= R(0.0)) {
                            hi = mid; h_hi = hm;
                            sw_hi[0] = sw_m[0]; sw_hi[1] = sw_m[1]; sw_hi[2] = sw_m[2];
                            nw_hi[0] = nw_m[0]; nw_hi[1] = nw_m[1]; nw_hi[2] = nw_m[2];
                        } else {
                            lo = mid;
                        }
                    }
                    out_t = hi;
                    out_n[0] = nw_hi[0]; out_n[1] = nw_hi[1]; out_n[2] = nw_hi[2];
                    out_pt[0] = sw_hi[0] - h_hi.phi * nw_hi[0];
                    out_pt[1] = sw_hi[1] - h_hi.phi * nw_hi[1];
                    out_pt[2] = sw_hi[2] - h_hi.phi * nw_hi[2];
                    return true;
                }
            }
            if (t == t_lo && dn > R(0.0)) {
                if (t_probe >= t_hi) break;
                t = t_probe;
                h = eval_moving_box_at_t(s0, vs, bx0, vb, q0, omega, h_s, t, sw, nw);
                f = h.phi - r_pos;
                continue;
            }
            if (is_static_rot && dn > R(1e-6) * r_max(d_lin, R(1.0))) return false;
            out_t = t;
            out_n[0] = nw[0]; out_n[1] = nw[1]; out_n[2] = nw[2];
            out_pt[0] = sw[0] - h.phi * nw[0];
            out_pt[1] = sw[1] - h.phi * nw[1];
            out_pt[2] = sw[2] - h.phi * nw[2];
            return true;
        }

        real_t rate = lip;
        if (is_static_rot) {
            real_t dn = dot3(v_rel, nw);
            if (dn >= R(0.0)) return false;
            rate = -dn;
        }
        real_t safe_dt = R(0.98) * f / rate;
        real_t cand_dt = (omega_rel > R(1.0)) ? (omega_rel * safe_dt) : safe_dt;
        bool overrelaxed = (omega_rel > R(1.0));
        real_t t_next = t + cand_dt;
        bool clamped = false;
        if (t_next >= t_hi) {
            t_next = t_hi;
            cand_dt = t_next - t;
            clamped = true;
            overrelaxed = false;
        }
        if (cand_dt <= R(0.0) || t_next <= t) break;

        real_t sw_n[3], nw_n[3];
        SdfHit h_n = eval_moving_box_at_t(s0, vs, bx0, vb, q0, omega, h_s, t_next, sw_n, nw_n);
        real_t f_n = h_n.phi - r_pos;

        if (overrelaxed && (f_n <= R(0.0) || (f + f_n) < R(1.001) * lip * cand_dt)) {
            omega_rel = R(1.0);
            t_next = t + safe_dt;
            clamped = false;
            if (t_next >= t_hi) {
                t_next = t_hi;
                clamped = true;
            }
            if (t_next <= t) break;
            h_n = eval_moving_box_at_t(s0, vs, bx0, vb, q0, omega, h_s, t_next, sw_n, nw_n);
            f_n = h_n.phi - r_pos;
        }

        if (f_n <= R(0.0)) {
            real_t lo = t, hi = t_next;
            SdfHit h_hi = h_n;
            real_t sw_hi[3] = {sw_n[0], sw_n[1], sw_n[2]};
            real_t nw_hi[3] = {nw_n[0], nw_n[1], nw_n[2]};
            for (int bi = 0; bi < CCD_BISECT_IT; ++bi) {
                if ((hi - lo) <= CCD_BISECT_TOL) break;
                real_t mid = R(0.5) * (lo + hi);
                real_t sw_m[3], nw_m[3];
                SdfHit hm = eval_moving_box_at_t(s0, vs, bx0, vb, q0, omega, h_s, mid, sw_m, nw_m);
                if (hm.phi - r_pos <= R(0.0)) {
                    hi = mid; h_hi = hm;
                    sw_hi[0] = sw_m[0]; sw_hi[1] = sw_m[1]; sw_hi[2] = sw_m[2];
                    nw_hi[0] = nw_m[0]; nw_hi[1] = nw_m[1]; nw_hi[2] = nw_m[2];
                } else {
                    lo = mid;
                }
            }
            out_t = hi;
            out_n[0] = nw_hi[0]; out_n[1] = nw_hi[1]; out_n[2] = nw_hi[2];
            out_pt[0] = sw_hi[0] - h_hi.phi * nw_hi[0];
            out_pt[1] = sw_hi[1] - h_hi.phi * nw_hi[1];
            out_pt[2] = sw_hi[2] - h_hi.phi * nw_hi[2];
            return true;
        }

        t = t_next;
        h = h_n;
        f = f_n;
        sw[0] = sw_n[0]; sw[1] = sw_n[1]; sw[2] = sw_n[2];
        nw[0] = nw_n[0]; nw[1] = nw_n[1]; nw[2] = nw_n[2];
        if (clamped) break;
    }
    return false;
}

__device__ __forceinline__ void ccd_closest_pt_seg(
    const real_t p[3], const real_t a[3], const real_t b[3],
    real_t q_out[3], real_t& u_out, real_t& dist_out
) {
    real_t ab[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    real_t l2 = dot3(ab, ab);
    real_t ap[3] = {p[0] - a[0], p[1] - a[1], p[2] - a[2]};
    real_t u = (l2 > EPS_PIVOT) ? r_clamp(dot3(ap, ab) / l2, R(0.0), R(1.0)) : R(0.0);
    q_out[0] = a[0] + u * ab[0];
    q_out[1] = a[1] + u * ab[1];
    q_out[2] = a[2] + u * ab[2];
    real_t diff[3] = {p[0] - q_out[0], p[1] - q_out[1], p[2] - q_out[2]};
    u_out = u;
    dist_out = norm3(diff);
}

__device__ __forceinline__ void ccd_seg_box_sdf_local(
    const real_t a[3], const real_t b[3], const real_t h[3],
    real_t& out_phi, real_t& out_u, real_t out_p[3], real_t out_n[3]
) {
    real_t d[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    if (dot3(d, d) <= EPS_PIVOT) {
        SdfHit sh = sdf_box(a[0], a[1], a[2], R(0.0), R(0.0), R(0.0), h[0], h[1], h[2], 0);
        out_phi = sh.phi; out_u = R(0.0);
        out_p[0] = a[0]; out_p[1] = a[1]; out_p[2] = a[2];
        out_n[0] = sh.normal[0]; out_n[1] = sh.normal[1]; out_n[2] = sh.normal[2];
        return;
    }
    real_t us[8];
    us[0] = R(0.0);
    us[1] = R(1.0);
    int n_u = 2;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        if (r_abs(d[k]) > R(1e-12)) {
            real_t inv = R(1.0) / d[k];
            real_t u0 = (-h[k] - a[k]) * inv;
            real_t u1 = ( h[k] - a[k]) * inv;
            if (u0 > R(0.0) && u0 < R(1.0) && n_u < 8) us[n_u++] = u0;
            if (u1 > R(0.0) && u1 < R(1.0) && n_u < 8) us[n_u++] = u1;
        }
    }
    for (int i = 1; i < n_u; ++i) {
        real_t key = us[i];
        int j = i;
        while (j > 0 && us[j - 1] > key) { us[j] = us[j - 1]; --j; }
        us[j] = key;
    }
    real_t best_phi = R(1e30), best_u = R(0.0);
    real_t bp[3] = {a[0], a[1], a[2]}, bn[3] = {R(0.0), R(0.0), R(1.0)};
    auto consider = [&](real_t u) {
        real_t px = a[0] + u * d[0], py = a[1] + u * d[1], pz = a[2] + u * d[2];
        SdfHit sh = sdf_box(px, py, pz, R(0.0), R(0.0), R(0.0), h[0], h[1], h[2], 0);
        if (sh.phi < best_phi) {
            best_phi = sh.phi; best_u = u;
            bp[0] = px; bp[1] = py; bp[2] = pz;
            bn[0] = sh.normal[0]; bn[1] = sh.normal[1]; bn[2] = sh.normal[2];
        }
    };
    for (int i = 0; i < n_u - 1; ++i) {
        real_t u0 = us[i], u1 = us[i + 1];
        real_t um = R(0.5) * (u0 + u1);
        consider(u0);
        consider(u1);
        if (u1 - u0 <= R(1e-12)) continue;
        real_t pm[3] = {a[0] + um * d[0], a[1] + um * d[1], a[2] + um * d[2]};
        real_t aq = R(0.0), bq = R(0.0);
        bool outside = false;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            if (pm[k] > h[k]) {
                outside = true;
                aq += d[k] * d[k];
                bq += (a[k] - h[k]) * d[k];
            } else if (pm[k] < -h[k]) {
                outside = true;
                aq += d[k] * d[k];
                bq += (a[k] + h[k]) * d[k];
            }
        }
        if (outside) {
            real_t u_s = (aq > EPS_PIVOT) ? r_clamp(-bq / aq, u0, u1) : um;
            consider(u_s);
        } else {
            consider(um);
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                if (r_abs(d[k]) > R(1e-12)) consider(r_clamp(-a[k] / d[k], u0, u1));
            }
        }
    }
    out_phi = best_phi; out_u = best_u;
    out_p[0] = bp[0]; out_p[1] = bp[1]; out_p[2] = bp[2];
    out_n[0] = bn[0]; out_n[1] = bn[1]; out_n[2] = bn[2];
}

__device__ __noinline__ bool ccd_capsule_plane_core(
    const real_t a0[3], const real_t b0[3],
    const real_t a1[3], const real_t b1[3], real_t rad,
    const real_t pn_raw[3], real_t p_off,
    real_t& out_t, real_t out_pt[3], real_t out_n[3]
) {
    real_t va[3] = {a1[0] - a0[0], a1[1] - a0[1], a1[2] - a0[2]};
    real_t vb[3] = {b1[0] - b0[0], b1[1] - b0[1], b1[2] - b0[2]};
    real_t ta, tb, pa[3], pb[3], na[3], nb[3];
    bool ha = ccd_sphere_plane_core(a0, va, rad, pn_raw, p_off, R(1.0), ta, pa, na);
    bool hb = ccd_sphere_plane_core(b0, vb, rad, pn_raw, p_off, R(1.0), tb, pb, nb);
    if (!ha && !hb) return false;
    if (ha && !hb) {
        out_t = ta;
        out_pt[0] = pa[0]; out_pt[1] = pa[1]; out_pt[2] = pa[2];
        out_n[0] = na[0]; out_n[1] = na[1]; out_n[2] = na[2];
        return true;
    }
    if (!ha && hb) {
        out_t = tb;
        out_pt[0] = pb[0]; out_pt[1] = pb[1]; out_pt[2] = pb[2];
        out_n[0] = nb[0]; out_n[1] = nb[1]; out_n[2] = nb[2];
        return true;
    }
    if (r_abs(ta - tb) <= R(1e-12)) {
        out_t = ta;
        out_pt[0] = R(0.5) * (pa[0] + pb[0]);
        out_pt[1] = R(0.5) * (pa[1] + pb[1]);
        out_pt[2] = R(0.5) * (pa[2] + pb[2]);
        out_n[0] = na[0]; out_n[1] = na[1]; out_n[2] = na[2];
        return true;
    }
    if (ta < tb) {
        out_t = ta;
        out_pt[0] = pa[0]; out_pt[1] = pa[1]; out_pt[2] = pa[2];
        out_n[0] = na[0]; out_n[1] = na[1]; out_n[2] = na[2];
    } else {
        out_t = tb;
        out_pt[0] = pb[0]; out_pt[1] = pb[1]; out_pt[2] = pb[2];
        out_n[0] = nb[0]; out_n[1] = nb[1]; out_n[2] = nb[2];
    }
    return true;
}

__device__ __noinline__ bool ccd_capsule_sphere_core(
    const real_t a0[3], const real_t b0[3],
    const real_t a1[3], const real_t b1[3], real_t r_cap,
    const real_t s0[3], const real_t s1[3], real_t r_sph,
    int max_steps,
    real_t& out_t, real_t out_pt[3], real_t out_n[3]
) {
    real_t r_cap_p = r_max(r_cap, R(0.0));
    real_t r_sph_p = r_max(r_sph, R(0.0));
    real_t r_sum = r_cap_p + r_sph_p;
    real_t va[3] = {a1[0] - a0[0], a1[1] - a0[1], a1[2] - a0[2]};
    real_t vb[3] = {b1[0] - b0[0], b1[1] - b0[1], b1[2] - b0[2]};
    real_t vs[3] = {s1[0] - s0[0], s1[1] - s0[1], s1[2] - s0[2]};
    real_t var[3] = {va[0] - vs[0], va[1] - vs[1], va[2] - vs[2]};
    real_t vbr[3] = {vb[0] - vs[0], vb[1] - vs[1], vb[2] - vs[2]};

    auto eval_at = [&](real_t t, real_t& dist, real_t n_out[3], real_t& u_out) {
        real_t ca[3] = {a0[0] + t * va[0], a0[1] + t * va[1], a0[2] + t * va[2]};
        real_t cb[3] = {b0[0] + t * vb[0], b0[1] + t * vb[1], b0[2] + t * vb[2]};
        real_t sp[3] = {s0[0] + t * vs[0], s0[1] + t * vs[1], s0[2] + t * vs[2]};
        real_t q[3];
        ccd_closest_pt_seg(sp, ca, cb, q, u_out, dist);
        real_t rel[3] = {q[0] - sp[0], q[1] - sp[1], q[2] - sp[2]};
        real_t fb[3] = {
            -((R(1.0) - u_out) * var[0] + u_out * vbr[0]),
            -((R(1.0) - u_out) * var[1] + u_out * vbr[1]),
            -((R(1.0) - u_out) * var[2] + u_out * vbr[2])
        };
        ccd_safe_dir3(rel, fb, n_out);
    };

    real_t dist, nw[3], u;
    eval_at(R(0.0), dist, nw, u);
    real_t f = dist - r_sum;
    if (f <= R(0.0)) {
        out_t = R(0.0);
        out_n[0] = nw[0]; out_n[1] = nw[1]; out_n[2] = nw[2];
        out_pt[0] = s0[0] + r_sph_p * nw[0];
        out_pt[1] = s0[1] + r_sph_p * nw[1];
        out_pt[2] = s0[2] + r_sph_p * nw[2];
        return true;
    }

    real_t lip = r_max(norm3(var), norm3(vbr));
    if (!r_isfinite(lip) || lip <= EPS_PIVOT) return false;
    real_t dv[3] = {var[0] - vbr[0], var[1] - vbr[1], var[2] - vbr[2]};
    bool is_pure_trans = (norm3(dv) <= R(1e-12));
    int steps = (max_steps > 0) ? max_steps : 256;
    real_t t = R(0.0), t_hi = R(1.0);
    for (int it = 0; it < steps; ++it) {
        real_t vu[3] = {(R(1.0) - u) * var[0] + u * vbr[0], (R(1.0) - u) * var[1] + u * vbr[1], (R(1.0) - u) * var[2] + u * vbr[2]};
        real_t dn = dot3(vu, nw);
        if (f <= CCD_HIT_EPS) {
            real_t rate = (is_pure_trans && dn < -EPS_PIVOT) ? (-dn) : lip;
            real_t tp = r_min(t + r_max(R(1.05) * r_max(f, R(0.0)) / r_max(rate, EPS_PIVOT), CCD_HIT_EPS / r_max(lip, R(1.0))), t_hi);
            if (tp > t) {
                real_t dp, np[3], up;
                eval_at(tp, dp, np, up);
                if (dp - r_sum <= R(0.0)) {
                    real_t lo = t, hi = tp;
                    for (int bi = 0; bi < CCD_BISECT_IT && (hi - lo) > CCD_BISECT_TOL; ++bi) {
                        real_t mid = R(0.5) * (lo + hi), dm, nm[3], um;
                        eval_at(mid, dm, nm, um);
                        if (dm - r_sum <= R(0.0)) { hi = mid; np[0] = nm[0]; np[1] = nm[1]; np[2] = nm[2]; }
                        else lo = mid;
                    }
                    out_t = hi;
                    out_n[0] = np[0]; out_n[1] = np[1]; out_n[2] = np[2];
                    out_pt[0] = (s0[0] + hi * vs[0]) + r_sph_p * np[0];
                    out_pt[1] = (s0[1] + hi * vs[1]) + r_sph_p * np[1];
                    out_pt[2] = (s0[2] + hi * vs[2]) + r_sph_p * np[2];
                    return true;
                }
            }
            if (is_pure_trans && dn > R(1e-6) * r_max(lip, R(1.0))) return false;
            if (t == R(0.0) && dn > R(0.0)) {
                if (tp >= t_hi) break;
                t = tp;
                eval_at(t, dist, nw, u);
                f = dist - r_sum;
                continue;
            }
            out_t = t;
            out_n[0] = nw[0]; out_n[1] = nw[1]; out_n[2] = nw[2];
            out_pt[0] = (s0[0] + t * vs[0]) + r_sph_p * nw[0];
            out_pt[1] = (s0[1] + t * vs[1]) + r_sph_p * nw[1];
            out_pt[2] = (s0[2] + t * vs[2]) + r_sph_p * nw[2];
            return true;
        }
        if (is_pure_trans && dn >= R(0.0)) return false;
        real_t rate = is_pure_trans ? (-dn) : lip;
        real_t tn = r_min(t + R(0.98) * f / rate, t_hi);
        if (tn <= t) break;
        real_t dist_n, nw_n[3], u_n;
        eval_at(tn, dist_n, nw_n, u_n);
        if (dist_n - r_sum <= R(0.0)) {
            real_t lo = t, hi = tn;
            for (int bi = 0; bi < CCD_BISECT_IT && (hi - lo) > CCD_BISECT_TOL; ++bi) {
                real_t mid = R(0.5) * (lo + hi), dm, nm[3], um;
                eval_at(mid, dm, nm, um);
                if (dm - r_sum <= R(0.0)) { hi = mid; nw_n[0] = nm[0]; nw_n[1] = nm[1]; nw_n[2] = nm[2]; }
                else lo = mid;
            }
            out_t = hi;
            out_n[0] = nw_n[0]; out_n[1] = nw_n[1]; out_n[2] = nw_n[2];
            out_pt[0] = (s0[0] + hi * vs[0]) + r_sph * nw_n[0];
            out_pt[1] = (s0[1] + hi * vs[1]) + r_sph * nw_n[1];
            out_pt[2] = (s0[2] + hi * vs[2]) + r_sph * nw_n[2];
            return true;
        }
        if (tn >= t_hi) break;
        t = tn; dist = dist_n; f = dist - r_sum; u = u_n;
        nw[0] = nw_n[0]; nw[1] = nw_n[1]; nw[2] = nw_n[2];
    }
    return false;
}

__device__ __noinline__ bool ccd_capsule_box_core(
    const real_t a0[3], const real_t b0[3],
    const real_t a1[3], const real_t b1[3], real_t r_cap,
    const real_t bx0[3], const real_t bq0_raw[4],
    const real_t bx1[3], const real_t bq1_raw[4],
    const real_t h_ext[3], int q_wxyz, int max_steps,
    real_t& out_t, real_t out_pt[3], real_t out_n[3]
) {
    real_t r_pos = r_max(r_cap, R(0.0));
    real_t h_s[3] = {r_max(h_ext[0], R(0.0)), r_max(h_ext[1], R(0.0)), r_max(h_ext[2], R(0.0))};
    real_t va[3] = {a1[0] - a0[0], a1[1] - a0[1], a1[2] - a0[2]};
    real_t vb[3] = {b1[0] - b0[0], b1[1] - b0[1], b1[2] - b0[2]};
    real_t vbox[3] = {bx1[0] - bx0[0], bx1[1] - bx0[1], bx1[2] - bx0[2]};
    real_t var[3] = {va[0] - vbox[0], va[1] - vbox[1], va[2] - vbox[2]};
    real_t vbr[3] = {vb[0] - vbox[0], vb[1] - vbox[1], vb[2] - vbox[2]};

    real_t q0[4], q1[4];
    ccd_safe_unit4_xyzw(bq0_raw, q_wxyz, q0);
    ccd_safe_unit4_xyzw(bq1_raw, q_wxyz, q1);
    if (q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3] < R(0.0)) {
        q1[0] = -q1[0]; q1[1] = -q1[1]; q1[2] = -q1[2]; q1[3] = -q1[3];
    }
    real_t q0_inv[4], dq[4], omega[3];
    qconj(q0, q0_inv);
    qmul(q1, q0_inv, dq);
    quat_log_exact(dq, omega);

    auto eval_at = [&](real_t t, real_t& phi_o, real_t pt_o[3], real_t n_o[3], real_t& u_o) {
        real_t ca[3] = {a0[0] + t * va[0], a0[1] + t * va[1], a0[2] + t * va[2]};
        real_t cb[3] = {b0[0] + t * vb[0], b0[1] + t * vb[1], b0[2] + t * vb[2]};
        real_t bw[3] = {bx0[0] + t * vbox[0], bx0[1] + t * vbox[1], bx0[2] + t * vbox[2]};
        real_t qt[4], Rm[9];
        qexp_step(q0, omega, t, qt);
        qto_mat(qt, Rm);
        real_t da[3] = {ca[0] - bw[0], ca[1] - bw[1], ca[2] - bw[2]};
        real_t db[3] = {cb[0] - bw[0], cb[1] - bw[1], cb[2] - bw[2]};
        real_t al[3] = {
            Rm[0] * da[0] + Rm[3] * da[1] + Rm[6] * da[2],
            Rm[1] * da[0] + Rm[4] * da[1] + Rm[7] * da[2],
            Rm[2] * da[0] + Rm[5] * da[1] + Rm[8] * da[2]
        };
        real_t bl[3] = {
            Rm[0] * db[0] + Rm[3] * db[1] + Rm[6] * db[2],
            Rm[1] * db[0] + Rm[4] * db[1] + Rm[7] * db[2],
            Rm[2] * db[0] + Rm[5] * db[1] + Rm[8] * db[2]
        };
        real_t pl[3], nl[3];
        ccd_seg_box_sdf_local(al, bl, h_s, phi_o, u_o, pl, nl);
        n_o[0] = Rm[0] * nl[0] + Rm[1] * nl[1] + Rm[2] * nl[2];
        n_o[1] = Rm[3] * nl[0] + Rm[4] * nl[1] + Rm[5] * nl[2];
        n_o[2] = Rm[6] * nl[0] + Rm[7] * nl[1] + Rm[8] * nl[2];
        real_t ql[3] = {pl[0] - phi_o * nl[0], pl[1] - phi_o * nl[1], pl[2] - phi_o * nl[2]};
        pt_o[0] = bw[0] + Rm[0] * ql[0] + Rm[1] * ql[1] + Rm[2] * ql[2];
        pt_o[1] = bw[1] + Rm[3] * ql[0] + Rm[4] * ql[1] + Rm[5] * ql[2];
        pt_o[2] = bw[2] + Rm[6] * ql[0] + Rm[7] * ql[1] + Rm[8] * ql[2];
    };

    real_t phi, pt[3], nw[3], u;
    eval_at(R(0.0), phi, pt, nw, u);
    real_t f = phi - r_pos;
    if (!r_isfinite(f)) return false;
    if (f <= R(0.0)) {
        out_t = R(0.0);
        out_pt[0] = pt[0]; out_pt[1] = pt[1]; out_pt[2] = pt[2];
        out_n[0] = nw[0]; out_n[1] = nw[1]; out_n[2] = nw[2];
        return true;
    }

    real_t r_corner = norm3(h_s);
    real_t d_lin = r_max(norm3(var), norm3(vbr));
    real_t d_ang = norm3(omega);
    real_t lip = d_lin + d_ang * r_corner;
    if (!r_isfinite(lip) || lip <= EPS_PIVOT) return false;
    real_t dv[3] = {var[0] - vbr[0], var[1] - vbr[1], var[2] - vbr[2]};
    bool is_pure_trans = (d_ang <= R(1e-12) && norm3(dv) <= R(1e-12));
    int steps = (max_steps > 0) ? max_steps : 256;
    real_t t = R(0.0), t_hi = R(1.0);
    for (int it = 0; it < steps; ++it) {
        real_t vu[3] = {(R(1.0) - u) * var[0] + u * vbr[0], (R(1.0) - u) * var[1] + u * vbr[1], (R(1.0) - u) * var[2] + u * vbr[2]};
        real_t dn = dot3(vu, nw);
        if (f <= CCD_HIT_EPS) {
            real_t rate = (is_pure_trans && dn < -EPS_PIVOT) ? (-dn) : lip;
            real_t tp = r_min(t + r_max(R(1.05) * r_max(f, R(0.0)) / r_max(rate, EPS_PIVOT), CCD_HIT_EPS / r_max(lip, R(1.0))), t_hi);
            if (tp > t) {
                real_t pp, ptp[3], np[3], up;
                eval_at(tp, pp, ptp, np, up);
                if (pp - r_pos <= R(0.0)) {
                    real_t lo = t, hi = tp;
                    for (int bi = 0; bi < CCD_BISECT_IT && (hi - lo) > CCD_BISECT_TOL; ++bi) {
                        real_t mid = R(0.5) * (lo + hi), pm, ptm[3], nm[3], um;
                        eval_at(mid, pm, ptm, nm, um);
                        if (pm - r_pos <= R(0.0)) {
                            hi = mid;
                            ptp[0] = ptm[0]; ptp[1] = ptm[1]; ptp[2] = ptm[2];
                            np[0] = nm[0]; np[1] = nm[1]; np[2] = nm[2];
                        } else lo = mid;
                    }
                    out_t = hi;
                    out_pt[0] = ptp[0]; out_pt[1] = ptp[1]; out_pt[2] = ptp[2];
                    out_n[0] = np[0]; out_n[1] = np[1]; out_n[2] = np[2];
                    return true;
                }
            }
            if (is_pure_trans && dn > R(1e-6) * r_max(lip, R(1.0))) return false;
            if (t == R(0.0) && dn > R(0.0)) {
                if (tp >= t_hi) break;
                t = tp;
                eval_at(t, phi, pt, nw, u);
                f = phi - r_pos;
                continue;
            }
            out_t = t;
            out_pt[0] = pt[0]; out_pt[1] = pt[1]; out_pt[2] = pt[2];
            out_n[0] = nw[0]; out_n[1] = nw[1]; out_n[2] = nw[2];
            return true;
        }
        if (is_pure_trans && dn >= R(0.0)) return false;
        real_t rate = is_pure_trans ? (-dn) : lip;
        real_t tn = r_min(t + R(0.98) * f / rate, t_hi);
        if (tn <= t) break;
        real_t pn, ptn[3], nwn[3], un;
        eval_at(tn, pn, ptn, nwn, un);
        if (pn - r_pos <= R(0.0)) {
            real_t lo = t, hi = tn;
            for (int bi = 0; bi < CCD_BISECT_IT && (hi - lo) > CCD_BISECT_TOL; ++bi) {
                real_t mid = R(0.5) * (lo + hi), pm, ptm[3], nm[3], um;
                eval_at(mid, pm, ptm, nm, um);
                if (pm - r_pos <= R(0.0)) {
                    hi = mid;
                    ptn[0] = ptm[0]; ptn[1] = ptm[1]; ptn[2] = ptm[2];
                    nwn[0] = nm[0]; nwn[1] = nm[1]; nwn[2] = nm[2];
                } else lo = mid;
            }
            out_t = hi;
            out_pt[0] = ptn[0]; out_pt[1] = ptn[1]; out_pt[2] = ptn[2];
            out_n[0] = nwn[0]; out_n[1] = nwn[1]; out_n[2] = nwn[2];
            return true;
        }
        if (tn >= t_hi) break;
        t = tn; phi = pn; f = phi - r_pos; u = un;
        pt[0] = ptn[0]; pt[1] = ptn[1]; pt[2] = ptn[2];
        nw[0] = nwn[0]; nw[1] = nwn[1]; nw[2] = nwn[2];
    }
    return false;
}

__device__ __forceinline__ void ccd_closest_pt_tri(
    const real_t p[3], const real_t a[3], const real_t b[3], const real_t c[3], real_t q_out[3]
) {
    real_t ab[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    real_t ac[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    real_t ap[3] = {p[0] - a[0], p[1] - a[1], p[2] - a[2]};
    real_t d1 = dot3(ab, ap), d2 = dot3(ac, ap);
    if (d1 <= R(0.0) && d2 <= R(0.0)) { q_out[0] = a[0]; q_out[1] = a[1]; q_out[2] = a[2]; return; }
    real_t bp[3] = {p[0] - b[0], p[1] - b[1], p[2] - b[2]};
    real_t d3 = dot3(ab, bp), d4 = dot3(ac, bp);
    if (d3 >= R(0.0) && d4 <= d3) { q_out[0] = b[0]; q_out[1] = b[1]; q_out[2] = b[2]; return; }
    real_t vc = d1 * d4 - d3 * d2;
    if (vc <= R(0.0) && d1 >= R(0.0) && d3 <= R(0.0)) {
        real_t den = d1 - d3;
        real_t v = (den > EPS_PIVOT) ? (d1 / den) : R(0.0);
        q_out[0] = a[0] + v * ab[0]; q_out[1] = a[1] + v * ab[1]; q_out[2] = a[2] + v * ab[2];
        return;
    }
    real_t cp[3] = {p[0] - c[0], p[1] - c[1], p[2] - c[2]};
    real_t d5 = dot3(ab, cp), d6 = dot3(ac, cp);
    if (d6 >= R(0.0) && d5 <= d6) { q_out[0] = c[0]; q_out[1] = c[1]; q_out[2] = c[2]; return; }
    real_t vb = d5 * d2 - d1 * d6;
    if (vb <= R(0.0) && d2 >= R(0.0) && d6 <= R(0.0)) {
        real_t den = d2 - d6;
        real_t w = (den > EPS_PIVOT) ? (d2 / den) : R(0.0);
        q_out[0] = a[0] + w * ac[0]; q_out[1] = a[1] + w * ac[1]; q_out[2] = a[2] + w * ac[2];
        return;
    }
    real_t va = d3 * d6 - d5 * d4;
    if (va <= R(0.0) && (d4 - d3) >= R(0.0) && (d5 - d6) >= R(0.0)) {
        real_t den = (d4 - d3) + (d5 - d6);
        real_t w = (den > EPS_PIVOT) ? ((d4 - d3) / den) : R(0.0);
        q_out[0] = b[0] + w * (c[0] - b[0]); q_out[1] = b[1] + w * (c[1] - b[1]); q_out[2] = b[2] + w * (c[2] - b[2]);
        return;
    }
    real_t sum = va + vb + vc;
    real_t inv = (sum > EPS_PIVOT) ? (R(1.0) / sum) : R(0.0);
    real_t v = vb * inv, w = vc * inv;
    q_out[0] = a[0] + v * ab[0] + w * ac[0];
    q_out[1] = a[1] + v * ab[1] + w * ac[1];
    q_out[2] = a[2] + v * ab[2] + w * ac[2];
}

__device__ __forceinline__ void ccd_tri_dist_at_t(
    const real_t x0[3], const real_t d[3], real_t t,
    const real_t a[3], const real_t b[3], const real_t c[3],
    real_t q_out[3], real_t diff_out[3], real_t& dist_out
) {
    real_t p[3] = {x0[0] + t * d[0], x0[1] + t * d[1], x0[2] + t * d[2]};
    ccd_closest_pt_tri(p, a, b, c, q_out);
    diff_out[0] = p[0] - q_out[0];
    diff_out[1] = p[1] - q_out[1];
    diff_out[2] = p[2] - q_out[2];
    dist_out = norm3(diff_out);
}

__device__ __noinline__ bool ccd_sphere_tri_core(
    const real_t x0[3], const real_t d[3], real_t d_len, real_t r_sph,
    const real_t a[3], const real_t b[3], const real_t c[3],
    real_t best_t, int has_hit, real_t& best_d0,
    real_t& out_t, real_t out_pt[3], real_t out_n[3]
) {
    real_t r_pos = r_max(r_sph, R(0.0));
    real_t e1[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    real_t e2[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    real_t fn_raw[3], fn[3], d_neg[3] = {-d[0], -d[1], -d[2]};
    cross3(e1, e2, fn_raw);
    ccd_safe_dir3(fn_raw, d_neg, fn);
    if (d_len > EPS_SAFE && dot3(fn, d) > R(0.0)) { fn[0] = -fn[0]; fn[1] = -fn[1]; fn[2] = -fn[2]; }

    real_t q0[3], diff0[3], dist0;
    ccd_tri_dist_at_t(x0, d, R(0.0), a, b, c, q0, diff0, dist0);
    if (dist0 <= r_pos) {
        if (has_hit == 0 || best_t > R(0.0) || dist0 < best_d0) {
            best_d0 = dist0; out_t = R(0.0);
            out_pt[0] = q0[0]; out_pt[1] = q0[1]; out_pt[2] = q0[2];
            ccd_safe_dir3(diff0, fn, out_n);
            return true;
        }
        return false;
    }
    if (d_len <= EPS_PIVOT || (has_hit != 0 && best_t <= R(0.0))) return false;

    real_t tmin_b[3] = {r_min(a[0], r_min(b[0], c[0])), r_min(a[1], r_min(b[1], c[1])), r_min(a[2], r_min(b[2], c[2]))};
    real_t tmax_b[3] = {r_max(a[0], r_max(b[0], c[0])), r_max(a[1], r_max(b[1], c[1])), r_max(a[2], r_max(b[2], c[2]))};
    real_t t_lo, t_hi;
    if (!ccd_slab_aabb(x0, d, tmin_b, tmax_b, r_pos + R(1e-5), R(0.0), best_t, t_lo, t_hi)) return false;

    real_t t = t_lo, q[3], diff[3], dist;
    if (t > R(0.0)) {
        ccd_tri_dist_at_t(x0, d, t, a, b, c, q, diff, dist);
        if (dist <= r_pos) {
            out_t = t;
            out_pt[0] = q[0]; out_pt[1] = q[1]; out_pt[2] = q[2];
            ccd_safe_dir3(diff, fn, out_n);
            return true;
        }
    } else {
        q[0] = q0[0]; q[1] = q0[1]; q[2] = q0[2];
        diff[0] = diff0[0]; diff[1] = diff0[1]; diff[2] = diff0[2];
        dist = dist0;
    }

    real_t f = dist - r_pos;
    for (int it = 0; it < 128; ++it) {
        real_t n_cur[3];
        ccd_safe_dir3(diff, fn, n_cur);
        real_t dn = dot3(d, n_cur);
        if (dn >= R(0.0)) return false;
        real_t neg_dn = -dn;
        if (f <= CCD_HIT_EPS) {
            real_t dt_probe = r_max(R(1.05) * r_max(f, R(0.0)) / r_max(neg_dn, R(1e-3) * d_len), CCD_HIT_EPS / r_max(d_len, R(1.0)));
            real_t t_probe = r_min(t + dt_probe, t_hi);
            if (t_probe > t) {
                real_t qp[3], dp[3], dist_p;
                ccd_tri_dist_at_t(x0, d, t_probe, a, b, c, qp, dp, dist_p);
                if (dist_p - r_pos <= R(0.0)) {
                    real_t lo = t, hi = t_probe;
                    real_t q_hi[3] = {qp[0], qp[1], qp[2]}, d_hi[3] = {dp[0], dp[1], dp[2]};
                    for (int bi = 0; bi < CCD_BISECT_IT && (hi - lo) > CCD_BISECT_TOL; ++bi) {
                        real_t mid = R(0.5) * (lo + hi), qm[3], dm[3], dist_m;
                        ccd_tri_dist_at_t(x0, d, mid, a, b, c, qm, dm, dist_m);
                        if (dist_m - r_pos <= R(0.0)) {
                            hi = mid; q_hi[0] = qm[0]; q_hi[1] = qm[1]; q_hi[2] = qm[2];
                            d_hi[0] = dm[0]; d_hi[1] = dm[1]; d_hi[2] = dm[2];
                        } else lo = mid;
                    }
                    out_t = hi;
                    out_pt[0] = q_hi[0]; out_pt[1] = q_hi[1]; out_pt[2] = q_hi[2];
                    ccd_safe_dir3(d_hi, fn, out_n);
                    return true;
                }
            }
            out_t = t;
            out_pt[0] = q[0]; out_pt[1] = q[1]; out_pt[2] = q[2];
            out_n[0] = n_cur[0]; out_n[1] = n_cur[1]; out_n[2] = n_cur[2];
            return true;
        }
        real_t t_next = t + R(0.999) * f / neg_dn;
        bool clamped = false;
        if (t_next >= t_hi) { t_next = t_hi; clamped = true; }
        if (t_next <= t) break;
        real_t qn[3], diff_n[3], dist_n;
        ccd_tri_dist_at_t(x0, d, t_next, a, b, c, qn, diff_n, dist_n);
        real_t fn_val = dist_n - r_pos;
        if (fn_val <= R(0.0)) {
            real_t lo = t, hi = t_next;
            real_t q_hi[3] = {qn[0], qn[1], qn[2]}, d_hi[3] = {diff_n[0], diff_n[1], diff_n[2]};
            for (int bi = 0; bi < CCD_BISECT_IT && (hi - lo) > CCD_BISECT_TOL; ++bi) {
                real_t mid = R(0.5) * (lo + hi), qm[3], dm[3], dist_m;
                ccd_tri_dist_at_t(x0, d, mid, a, b, c, qm, dm, dist_m);
                if (dist_m - r_pos <= R(0.0)) {
                    hi = mid; q_hi[0] = qm[0]; q_hi[1] = qm[1]; q_hi[2] = qm[2];
                    d_hi[0] = dm[0]; d_hi[1] = dm[1]; d_hi[2] = dm[2];
                } else lo = mid;
            }
            out_t = hi;
            out_pt[0] = q_hi[0]; out_pt[1] = q_hi[1]; out_pt[2] = q_hi[2];
            ccd_safe_dir3(d_hi, fn, out_n);
            return true;
        }
        if (clamped) break;
        t = t_next; q[0] = qn[0]; q[1] = qn[1]; q[2] = qn[2];
        diff[0] = diff_n[0]; diff[1] = diff_n[1]; diff[2] = diff_n[2];
        dist = dist_n; f = fn_val;
    }
    return false;
}

__device__ __noinline__ bool ccd_sphere_bvh_core(
    const real_t x0[3], const real_t x1[3], real_t r_sph,
    const int4* __restrict__ nodes, const int4* __restrict__ tris,
    real_t& out_t, real_t out_pt[3], real_t out_n[3]
) {
    out_t = R(1.0);
    out_pt[0] = R(0.0); out_pt[1] = R(0.0); out_pt[2] = R(0.0);
    out_n[0]  = R(0.0); out_n[1]  = R(0.0); out_n[2]  = R(0.0);
    if (nodes == nullptr || tris == nullptr) return false;
    real_t d[3] = {x1[0] - x0[0], x1[1] - x0[1], x1[2] - x0[2]};
    real_t d_len = norm3(d);
    real_t pad = r_max(r_sph, R(0.0)) + R(1e-5);
    real_t best_t = R(1.0), best_d0 = R(1e30);
    int has_hit = 0;

    {
        const int4 r0 = nodes[0], r1 = nodes[1];
        real_t rbmin[3] = {(real_t)__int_as_float(r0.x), (real_t)__int_as_float(r0.y), (real_t)__int_as_float(r0.z)};
        real_t rbmax[3] = {(real_t)__int_as_float(r1.x), (real_t)__int_as_float(r1.y), (real_t)__int_as_float(r1.z)};
        real_t te, tx;
        if (!ccd_slab_aabb(x0, d, rbmin, rbmax, pad, R(0.0), best_t, te, tx)) return false;
    }

    int stack_node[64];
    real_t stack_t[64];
    int sp = 0, curr = 0;
    while (true) {
        const int4 n0 = nodes[curr * 2 + 0], n1 = nodes[curr * 2 + 1];
        const int left_or_start = n0.w, right_or_neg_cnt = n1.w;
        if (right_or_neg_cnt < 0) {
            const int tri_end = left_or_start - right_or_neg_cnt;
            for (int ti = left_or_start; ti < tri_end; ++ti) {
                const int4 t0 = tris[ti * 3 + 0], t1 = tris[ti * 3 + 1], t2 = tris[ti * 3 + 2];
                const real_t a[3] = {(real_t)__int_as_float(t0.x), (real_t)__int_as_float(t0.y), (real_t)__int_as_float(t0.z)};
                const real_t b[3] = {a[0] + (real_t)__int_as_float(t1.x), a[1] + (real_t)__int_as_float(t1.y), a[2] + (real_t)__int_as_float(t1.z)};
                const real_t c[3] = {a[0] + (real_t)__int_as_float(t2.x), a[1] + (real_t)__int_as_float(t2.y), a[2] + (real_t)__int_as_float(t2.z)};
                real_t cand_t, cand_pt[3], cand_n[3];
                if (ccd_sphere_tri_core(x0, d, d_len, r_sph, a, b, c, best_t, has_hit, best_d0, cand_t, cand_pt, cand_n)) {
                    if (has_hit == 0 || cand_t <= best_t) {
                        best_t = cand_t; has_hit = 1; out_t = cand_t;
                        out_pt[0] = cand_pt[0]; out_pt[1] = cand_pt[1]; out_pt[2] = cand_pt[2];
                        out_n[0]  = cand_n[0];  out_n[1]  = cand_n[1];  out_n[2]  = cand_n[2];
                    }
                }
            }
        } else {
            const int lc = left_or_start, rc = right_or_neg_cnt;
            const int4 l0 = nodes[lc * 2 + 0], l1 = nodes[lc * 2 + 1];
            const int4 r0 = nodes[rc * 2 + 0], r1 = nodes[rc * 2 + 1];
            real_t lbmin[3] = {(real_t)__int_as_float(l0.x), (real_t)__int_as_float(l0.y), (real_t)__int_as_float(l0.z)};
            real_t lbmax[3] = {(real_t)__int_as_float(l1.x), (real_t)__int_as_float(l1.y), (real_t)__int_as_float(l1.z)};
            real_t rbmin[3] = {(real_t)__int_as_float(r0.x), (real_t)__int_as_float(r0.y), (real_t)__int_as_float(r0.z)};
            real_t rbmax[3] = {(real_t)__int_as_float(r1.x), (real_t)__int_as_float(r1.y), (real_t)__int_as_float(r1.z)};
            real_t tl_e = R(0.0), tl_x = R(0.0), tr_e = R(0.0), tr_x = R(0.0);
            const bool hl = ccd_slab_aabb(x0, d, lbmin, lbmax, pad, R(0.0), best_t, tl_e, tl_x);
            const bool hr = ccd_slab_aabb(x0, d, rbmin, rbmax, pad, R(0.0), best_t, tr_e, tr_x);
            if (hl && hr) {
                if (tl_e <= tr_e) { if (sp < 64) { stack_node[sp] = rc; stack_t[sp] = tr_e; ++sp; } curr = lc; }
                else              { if (sp < 64) { stack_node[sp] = lc; stack_t[sp] = tl_e; ++sp; } curr = rc; }
                continue;
            } else if (hl) { curr = lc; continue; }
            else if (hr)   { curr = rc; continue; }
        }
        bool popped = false;
        while (sp > 0) {
            --sp;
            if (stack_t[sp] <= best_t) { curr = stack_node[sp]; popped = true; break; }
        }
        if (!popped) break;
    }
    return (has_hit != 0);
}

struct CcdSdfHit {
    real_t t;
    real_t point[3];
    real_t normal[3];
    int hit;
};

__device__ __forceinline__ CcdSdfHit ccd_sdf_world_trace(
    const real_t x0[3], const real_t x1[3], real_t r_sph, int max_steps,
    real_t step_scale, const real_t* __restrict__ sb
) {
    CcdSdfHit out;
    out.t = R(1.0);
    out.point[0] = R(0.0); out.point[1] = R(0.0); out.point[2] = R(0.0);
    out.normal[0] = R(0.0); out.normal[1] = R(0.0); out.normal[2] = R(0.0);
    out.hit = 0;
    if (sb == nullptr || !r_isfinite(sb[0])) return out;
    int n_prims = (int)sb[0];
    if (n_prims <= 0) return out;

    real_t d[3] = {x1[0] - x0[0], x1[1] - x0[1], x1[2] - x0[2]};
    real_t d_len = norm3(d);

    // Exact analytic fast path for single flat HeightField (tag 1, amp==0), Sphere (tag 3), or Plane (tag 6).
    if (n_prims == 1) {
        int tag = (int)sb[1];
        if (tag == 6) {
            real_t pn[3] = {sb[3], sb[4], sb[5]};
            real_t th, pt[3], nrm[3];
            if (ccd_sphere_plane_core(x0, d, r_sph, pn, sb[6], R(1.0), th, pt, nrm)) {
                out.t = th; out.hit = 1;
                out.point[0] = pt[0]; out.point[1] = pt[1]; out.point[2] = pt[2];
                out.normal[0] = nrm[0]; out.normal[1] = nrm[1]; out.normal[2] = nrm[2];
            }
            return out;
        }
        if (tag == 1 && sb[5] == R(0.0)) {
            real_t pn[3] = {-sb[3], -sb[4], R(1.0)};
            real_t th, pt[3], nrm[3];
            if (ccd_sphere_plane_core(x0, d, r_sph, pn, sb[8], R(1.0), th, pt, nrm)) {
                out.t = th; out.hit = 1;
                out.point[0] = pt[0]; out.point[1] = pt[1]; out.point[2] = pt[2];
                out.normal[0] = nrm[0]; out.normal[1] = nrm[1]; out.normal[2] = nrm[2];
            }
            return out;
        }
        if (tag == 3 && sb[7] == R(0.0)) {
            real_t b0[3] = {sb[3], sb[4], sb[5]}, vb[3] = {R(0.0), R(0.0), R(0.0)};
            real_t th, pt[3], nrm[3];
            if (ccd_sphere_pair_core(x0, d, r_sph, b0, vb, sb[6], R(1.0), th, pt, nrm)) {
                out.t = th; out.hit = 1;
                out.point[0] = pt[0]; out.point[1] = pt[1]; out.point[2] = pt[2];
                out.normal[0] = nrm[0]; out.normal[1] = nrm[1]; out.normal[2] = nrm[2];
            }
            return out;
        }
    }

    SdfHit h = sdf_world_query(x0[0], x0[1], x0[2], sb);
    real_t f = h.phi - r_sph;
    if (f <= R(0.0)) {
        out.t = R(0.0); out.hit = 1;
        out.normal[0] = h.normal[0]; out.normal[1] = h.normal[1]; out.normal[2] = h.normal[2];
        out.point[0] = x0[0] - h.phi * h.normal[0];
        out.point[1] = x0[1] - h.phi * h.normal[1];
        out.point[2] = x0[2] - h.phi * h.normal[2];
        return out;
    }
    if (d_len <= EPS_PIVOT) return out;

    real_t t = R(0.0);
    real_t sc = r_clamp(step_scale, R(0.1), R(0.99));
    int steps = (max_steps > 0) ? max_steps : 256;
    for (int it = 0; it < steps; ++it) {
        if (f <= CCD_HIT_EPS) {
            real_t dt_probe = r_max(R(1.05) * r_max(f, R(0.0)) / r_max(d_len, EPS_PIVOT), CCD_HIT_EPS / r_max(d_len, R(1.0)));
            real_t tp = r_min(t + dt_probe, R(1.0));
            if (tp > t) {
                SdfHit hp = sdf_world_query(x0[0] + tp * d[0], x0[1] + tp * d[1], x0[2] + tp * d[2], sb);
                if (hp.phi - r_sph <= R(0.0)) {
                    real_t lo = t, hi = tp;
                    SdfHit h_hi = hp;
                    for (int bi = 0; bi < CCD_BISECT_IT && (hi - lo) > CCD_BISECT_TOL; ++bi) {
                        real_t mid = R(0.5) * (lo + hi);
                        SdfHit hm = sdf_world_query(x0[0] + mid * d[0], x0[1] + mid * d[1], x0[2] + mid * d[2], sb);
                        if (hm.phi - r_sph <= R(0.0)) { hi = mid; h_hi = hm; } else lo = mid;
                    }
                    out.t = hi; out.hit = 1;
                    out.normal[0] = h_hi.normal[0]; out.normal[1] = h_hi.normal[1]; out.normal[2] = h_hi.normal[2];
                    out.point[0] = (x0[0] + hi * d[0]) - h_hi.phi * h_hi.normal[0];
                    out.point[1] = (x0[1] + hi * d[1]) - h_hi.phi * h_hi.normal[1];
                    out.point[2] = (x0[2] + hi * d[2]) - h_hi.phi * h_hi.normal[2];
                    return out;
                }
            }
            if (t > R(0.0) || dot3(d, h.normal) <= R(0.0)) {
                out.t = t; out.hit = 1;
                out.normal[0] = h.normal[0]; out.normal[1] = h.normal[1]; out.normal[2] = h.normal[2];
                out.point[0] = (x0[0] + t * d[0]) - h.phi * h.normal[0];
                out.point[1] = (x0[1] + t * d[1]) - h.phi * h.normal[1];
                out.point[2] = (x0[2] + t * d[2]) - h.phi * h.normal[2];
                return out;
            }
            t = tp;
            h = sdf_world_query(x0[0] + t * d[0], x0[1] + t * d[1], x0[2] + t * d[2], sb);
            f = h.phi - r_sph;
            if (t >= R(1.0)) break;
            continue;
        }
        real_t t_next = r_min(t + sc * f / d_len, R(1.0));
        if (t_next <= t) break;
        SdfHit h_n = sdf_world_query(x0[0] + t_next * d[0], x0[1] + t_next * d[1], x0[2] + t_next * d[2], sb);
        if (h_n.phi - r_sph <= R(0.0)) {
            real_t lo = t, hi = t_next;
            SdfHit h_hi = h_n;
            for (int bi = 0; bi < CCD_BISECT_IT && (hi - lo) > CCD_BISECT_TOL; ++bi) {
                real_t mid = R(0.5) * (lo + hi);
                SdfHit hm = sdf_world_query(x0[0] + mid * d[0], x0[1] + mid * d[1], x0[2] + mid * d[2], sb);
                if (hm.phi - r_sph <= R(0.0)) { hi = mid; h_hi = hm; } else lo = mid;
            }
            out.t = hi; out.hit = 1;
            out.normal[0] = h_hi.normal[0]; out.normal[1] = h_hi.normal[1]; out.normal[2] = h_hi.normal[2];
            out.point[0] = (x0[0] + hi * d[0]) - h_hi.phi * h_hi.normal[0];
            out.point[1] = (x0[1] + hi * d[1]) - h_hi.phi * h_hi.normal[1];
            out.point[2] = (x0[2] + hi * d[2]) - h_hi.phi * h_hi.normal[2];
            return out;
        }
        if (t_next >= R(1.0)) break;
        t = t_next; h = h_n; f = h.phi - r_sph;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Public Global Kernels (exact ABI parity with ccd_gpu.py + capsule/plane)
// ---------------------------------------------------------------------------
extern "C" __global__ void ccd_sphere_pair_kernel(
    int n,
    const real_t* __restrict__ a0_buf,
    const real_t* __restrict__ a1_buf,
    const real_t* __restrict__ ra_buf, real_t ra_scalar,
    const real_t* __restrict__ b0_buf,
    const real_t* __restrict__ b1_buf,
    const real_t* __restrict__ rb_buf, real_t rb_scalar,
    uint8_t* __restrict__ out_hit,
    real_t* __restrict__ out_toi,
    real_t* __restrict__ out_pt,
    real_t* __restrict__ out_n
) {
    if (n <= 0 || a0_buf == nullptr || a1_buf == nullptr || b0_buf == nullptr || b1_buf == nullptr ||
        out_hit == nullptr || out_toi == nullptr || out_pt == nullptr || out_n == nullptr) return;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    real_t a0[3] = {a0_buf[idx * 3 + 0], a0_buf[idx * 3 + 1], a0_buf[idx * 3 + 2]};
    real_t a1[3] = {a1_buf[idx * 3 + 0], a1_buf[idx * 3 + 1], a1_buf[idx * 3 + 2]};
    real_t b0[3] = {b0_buf[idx * 3 + 0], b0_buf[idx * 3 + 1], b0_buf[idx * 3 + 2]};
    real_t b1[3] = {b1_buf[idx * 3 + 0], b1_buf[idx * 3 + 1], b1_buf[idx * 3 + 2]};
    real_t ra = (ra_buf != nullptr) ? ra_buf[idx] : ra_scalar;
    real_t rb = (rb_buf != nullptr) ? rb_buf[idx] : rb_scalar;
    real_t va[3] = {a1[0] - a0[0], a1[1] - a0[1], a1[2] - a0[2]};
    real_t vb[3] = {b1[0] - b0[0], b1[1] - b0[1], b1[2] - b0[2]};
    real_t t_hit = R(1.0), pt[3] = {R(0.0), R(0.0), R(0.0)}, nrm[3] = {R(0.0), R(0.0), R(0.0)};
    bool hit = ccd_sphere_pair_core(a0, va, ra, b0, vb, rb, R(1.0), t_hit, pt, nrm);
    out_hit[idx] = hit ? (uint8_t)1 : (uint8_t)0;
    out_toi[idx] = hit ? t_hit : R(1.0);
    out_pt[idx * 3 + 0] = pt[0]; out_pt[idx * 3 + 1] = pt[1]; out_pt[idx * 3 + 2] = pt[2];
    out_n[idx * 3 + 0]  = nrm[0]; out_n[idx * 3 + 1]  = nrm[1]; out_n[idx * 3 + 2]  = nrm[2];
}

extern "C" __global__ void ccd_sphere_plane_kernel(
    int n,
    const real_t* __restrict__ a0_buf,
    const real_t* __restrict__ a1_buf,
    const real_t* __restrict__ r_buf, real_t r_scalar,
    real_t nx, real_t ny, real_t nz, real_t plane_offset,
    uint8_t* __restrict__ out_hit,
    real_t* __restrict__ out_toi,
    real_t* __restrict__ out_pt,
    real_t* __restrict__ out_n
) {
    if (n <= 0 || a0_buf == nullptr || a1_buf == nullptr ||
        out_hit == nullptr || out_toi == nullptr || out_pt == nullptr || out_n == nullptr) return;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    real_t a0[3] = {a0_buf[idx * 3 + 0], a0_buf[idx * 3 + 1], a0_buf[idx * 3 + 2]};
    real_t va[3] = {a1_buf[idx * 3 + 0] - a0[0], a1_buf[idx * 3 + 1] - a0[1], a1_buf[idx * 3 + 2] - a0[2]};
    real_t r = (r_buf != nullptr) ? r_buf[idx] : r_scalar;
    real_t pn[3] = {nx, ny, nz};
    real_t t_hit = R(1.0), pt[3] = {R(0.0), R(0.0), R(0.0)}, nrm[3] = {R(0.0), R(0.0), R(0.0)};
    bool hit = ccd_sphere_plane_core(a0, va, r, pn, plane_offset, R(1.0), t_hit, pt, nrm);
    out_hit[idx] = hit ? (uint8_t)1 : (uint8_t)0;
    out_toi[idx] = hit ? t_hit : R(1.0);
    out_pt[idx * 3 + 0] = pt[0]; out_pt[idx * 3 + 1] = pt[1]; out_pt[idx * 3 + 2] = pt[2];
    out_n[idx * 3 + 0]  = nrm[0]; out_n[idx * 3 + 1]  = nrm[1]; out_n[idx * 3 + 2]  = nrm[2];
}

extern "C" __global__ void ccd_sphere_box_kernel(
    int n, int max_steps, int q_wxyz,
    const real_t* __restrict__ s0_buf,
    const real_t* __restrict__ s1_buf,
    const real_t* __restrict__ r_buf, real_t r_scalar,
    const real_t* __restrict__ bx0_buf,
    const real_t* __restrict__ bq0_buf,
    const real_t* __restrict__ bx1_buf,
    const real_t* __restrict__ bq1_buf,
    const real_t* __restrict__ h_buf, real_t hx_s, real_t hy_s, real_t hz_s,
    uint8_t* __restrict__ out_hit,
    real_t* __restrict__ out_toi,
    real_t* __restrict__ out_pt,
    real_t* __restrict__ out_n
) {
    if (n <= 0 || s0_buf == nullptr || s1_buf == nullptr ||
        bx0_buf == nullptr || bq0_buf == nullptr || bx1_buf == nullptr || bq1_buf == nullptr ||
        out_hit == nullptr || out_toi == nullptr || out_pt == nullptr || out_n == nullptr) return;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    real_t s0[3] = {s0_buf[idx * 3 + 0], s0_buf[idx * 3 + 1], s0_buf[idx * 3 + 2]};
    real_t s1[3] = {s1_buf[idx * 3 + 0], s1_buf[idx * 3 + 1], s1_buf[idx * 3 + 2]};
    real_t r_sph = (r_buf != nullptr) ? r_buf[idx] : r_scalar;
    real_t bx0[3] = {bx0_buf[idx * 3 + 0], bx0_buf[idx * 3 + 1], bx0_buf[idx * 3 + 2]};
    real_t bq0[4] = {bq0_buf[idx * 4 + 0], bq0_buf[idx * 4 + 1], bq0_buf[idx * 4 + 2], bq0_buf[idx * 4 + 3]};
    real_t bx1[3] = {bx1_buf[idx * 3 + 0], bx1_buf[idx * 3 + 1], bx1_buf[idx * 3 + 2]};
    real_t bq1[4] = {bq1_buf[idx * 4 + 0], bq1_buf[idx * 4 + 1], bq1_buf[idx * 4 + 2], bq1_buf[idx * 4 + 3]};
    real_t h_ext[3] = {
        (h_buf != nullptr) ? h_buf[idx * 3 + 0] : hx_s,
        (h_buf != nullptr) ? h_buf[idx * 3 + 1] : hy_s,
        (h_buf != nullptr) ? h_buf[idx * 3 + 2] : hz_s
    };
    real_t t_hit = R(1.0), pt[3] = {R(0.0), R(0.0), R(0.0)}, nrm[3] = {R(0.0), R(0.0), R(0.0)};
    bool hit = ccd_sphere_box_core(s0, s1, r_sph, bx0, bq0, bx1, bq1, h_ext, q_wxyz, max_steps, t_hit, pt, nrm);
    out_hit[idx] = hit ? (uint8_t)1 : (uint8_t)0;
    out_toi[idx] = hit ? t_hit : R(1.0);
    out_pt[idx * 3 + 0] = pt[0]; out_pt[idx * 3 + 1] = pt[1]; out_pt[idx * 3 + 2] = pt[2];
    out_n[idx * 3 + 0]  = nrm[0]; out_n[idx * 3 + 1]  = nrm[1]; out_n[idx * 3 + 2]  = nrm[2];
}

extern "C" __global__ void ccd_capsule_plane_kernel(
    int n,
    const real_t* __restrict__ a0_buf,
    const real_t* __restrict__ b0_buf,
    const real_t* __restrict__ a1_buf,
    const real_t* __restrict__ b1_buf,
    const real_t* __restrict__ r_buf, real_t r_scalar,
    real_t nx, real_t ny, real_t nz, real_t plane_offset,
    uint8_t* __restrict__ out_hit,
    real_t* __restrict__ out_toi,
    real_t* __restrict__ out_pt,
    real_t* __restrict__ out_n
) {
    if (n <= 0 || a0_buf == nullptr || b0_buf == nullptr || a1_buf == nullptr || b1_buf == nullptr ||
        out_hit == nullptr || out_toi == nullptr || out_pt == nullptr || out_n == nullptr) return;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    real_t a0[3] = {a0_buf[idx * 3 + 0], a0_buf[idx * 3 + 1], a0_buf[idx * 3 + 2]};
    real_t b0[3] = {b0_buf[idx * 3 + 0], b0_buf[idx * 3 + 1], b0_buf[idx * 3 + 2]};
    real_t a1[3] = {a1_buf[idx * 3 + 0], a1_buf[idx * 3 + 1], a1_buf[idx * 3 + 2]};
    real_t b1[3] = {b1_buf[idx * 3 + 0], b1_buf[idx * 3 + 1], b1_buf[idx * 3 + 2]};
    real_t r = (r_buf != nullptr) ? r_buf[idx] : r_scalar;
    real_t pn[3] = {nx, ny, nz};
    real_t t_hit = R(1.0), pt[3] = {R(0.0), R(0.0), R(0.0)}, nrm[3] = {R(0.0), R(0.0), R(0.0)};
    bool hit = ccd_capsule_plane_core(a0, b0, a1, b1, r, pn, plane_offset, t_hit, pt, nrm);
    out_hit[idx] = hit ? (uint8_t)1 : (uint8_t)0;
    out_toi[idx] = hit ? t_hit : R(1.0);
    out_pt[idx * 3 + 0] = pt[0]; out_pt[idx * 3 + 1] = pt[1]; out_pt[idx * 3 + 2] = pt[2];
    out_n[idx * 3 + 0]  = nrm[0]; out_n[idx * 3 + 1]  = nrm[1]; out_n[idx * 3 + 2]  = nrm[2];
}

extern "C" __global__ void ccd_capsule_sphere_kernel(
    int n, int max_steps,
    const real_t* __restrict__ a0_buf,
    const real_t* __restrict__ b0_buf,
    const real_t* __restrict__ a1_buf,
    const real_t* __restrict__ b1_buf,
    const real_t* __restrict__ rcap_buf, real_t rcap_scalar,
    const real_t* __restrict__ s0_buf,
    const real_t* __restrict__ s1_buf,
    const real_t* __restrict__ rsph_buf, real_t rsph_scalar,
    uint8_t* __restrict__ out_hit,
    real_t* __restrict__ out_toi,
    real_t* __restrict__ out_pt,
    real_t* __restrict__ out_n
) {
    if (n <= 0 || a0_buf == nullptr || b0_buf == nullptr || a1_buf == nullptr || b1_buf == nullptr ||
        s0_buf == nullptr || s1_buf == nullptr ||
        out_hit == nullptr || out_toi == nullptr || out_pt == nullptr || out_n == nullptr) return;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    real_t a0[3] = {a0_buf[idx * 3 + 0], a0_buf[idx * 3 + 1], a0_buf[idx * 3 + 2]};
    real_t b0[3] = {b0_buf[idx * 3 + 0], b0_buf[idx * 3 + 1], b0_buf[idx * 3 + 2]};
    real_t a1[3] = {a1_buf[idx * 3 + 0], a1_buf[idx * 3 + 1], a1_buf[idx * 3 + 2]};
    real_t b1[3] = {b1_buf[idx * 3 + 0], b1_buf[idx * 3 + 1], b1_buf[idx * 3 + 2]};
    real_t s0[3] = {s0_buf[idx * 3 + 0], s0_buf[idx * 3 + 1], s0_buf[idx * 3 + 2]};
    real_t s1[3] = {s1_buf[idx * 3 + 0], s1_buf[idx * 3 + 1], s1_buf[idx * 3 + 2]};
    real_t rc = (rcap_buf != nullptr) ? rcap_buf[idx] : rcap_scalar;
    real_t rs = (rsph_buf != nullptr) ? rsph_buf[idx] : rsph_scalar;
    real_t t_hit = R(1.0), pt[3] = {R(0.0), R(0.0), R(0.0)}, nrm[3] = {R(0.0), R(0.0), R(0.0)};
    bool hit = ccd_capsule_sphere_core(a0, b0, a1, b1, rc, s0, s1, rs, max_steps, t_hit, pt, nrm);
    out_hit[idx] = hit ? (uint8_t)1 : (uint8_t)0;
    out_toi[idx] = hit ? t_hit : R(1.0);
    out_pt[idx * 3 + 0] = pt[0]; out_pt[idx * 3 + 1] = pt[1]; out_pt[idx * 3 + 2] = pt[2];
    out_n[idx * 3 + 0]  = nrm[0]; out_n[idx * 3 + 1]  = nrm[1]; out_n[idx * 3 + 2]  = nrm[2];
}

extern "C" __global__ void ccd_capsule_box_kernel(
    int n, int max_steps, int q_wxyz,
    const real_t* __restrict__ a0_buf,
    const real_t* __restrict__ b0_buf,
    const real_t* __restrict__ a1_buf,
    const real_t* __restrict__ b1_buf,
    const real_t* __restrict__ r_buf, real_t r_scalar,
    const real_t* __restrict__ bx0_buf,
    const real_t* __restrict__ bq0_buf,
    const real_t* __restrict__ bx1_buf,
    const real_t* __restrict__ bq1_buf,
    const real_t* __restrict__ h_buf, real_t hx_s, real_t hy_s, real_t hz_s,
    uint8_t* __restrict__ out_hit,
    real_t* __restrict__ out_toi,
    real_t* __restrict__ out_pt,
    real_t* __restrict__ out_n
) {
    if (n <= 0 || a0_buf == nullptr || b0_buf == nullptr || a1_buf == nullptr || b1_buf == nullptr ||
        bx0_buf == nullptr || bq0_buf == nullptr || bx1_buf == nullptr || bq1_buf == nullptr ||
        out_hit == nullptr || out_toi == nullptr || out_pt == nullptr || out_n == nullptr) return;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    real_t a0[3] = {a0_buf[idx * 3 + 0], a0_buf[idx * 3 + 1], a0_buf[idx * 3 + 2]};
    real_t b0[3] = {b0_buf[idx * 3 + 0], b0_buf[idx * 3 + 1], b0_buf[idx * 3 + 2]};
    real_t a1[3] = {a1_buf[idx * 3 + 0], a1_buf[idx * 3 + 1], a1_buf[idx * 3 + 2]};
    real_t b1[3] = {b1_buf[idx * 3 + 0], b1_buf[idx * 3 + 1], b1_buf[idx * 3 + 2]};
    real_t r = (r_buf != nullptr) ? r_buf[idx] : r_scalar;
    real_t bx0[3] = {bx0_buf[idx * 3 + 0], bx0_buf[idx * 3 + 1], bx0_buf[idx * 3 + 2]};
    real_t bq0[4] = {bq0_buf[idx * 4 + 0], bq0_buf[idx * 4 + 1], bq0_buf[idx * 4 + 2], bq0_buf[idx * 4 + 3]};
    real_t bx1[3] = {bx1_buf[idx * 3 + 0], bx1_buf[idx * 3 + 1], bx1_buf[idx * 3 + 2]};
    real_t bq1[4] = {bq1_buf[idx * 4 + 0], bq1_buf[idx * 4 + 1], bq1_buf[idx * 4 + 2], bq1_buf[idx * 4 + 3]};
    real_t h_ext[3] = {
        (h_buf != nullptr) ? h_buf[idx * 3 + 0] : hx_s,
        (h_buf != nullptr) ? h_buf[idx * 3 + 1] : hy_s,
        (h_buf != nullptr) ? h_buf[idx * 3 + 2] : hz_s
    };
    real_t t_hit = R(1.0), pt[3] = {R(0.0), R(0.0), R(0.0)}, nrm[3] = {R(0.0), R(0.0), R(0.0)};
    bool hit = ccd_capsule_box_core(a0, b0, a1, b1, r, bx0, bq0, bx1, bq1, h_ext, q_wxyz, max_steps, t_hit, pt, nrm);
    out_hit[idx] = hit ? (uint8_t)1 : (uint8_t)0;
    out_toi[idx] = hit ? t_hit : R(1.0);
    out_pt[idx * 3 + 0] = pt[0]; out_pt[idx * 3 + 1] = pt[1]; out_pt[idx * 3 + 2] = pt[2];
    out_n[idx * 3 + 0]  = nrm[0]; out_n[idx * 3 + 1]  = nrm[1]; out_n[idx * 3 + 2]  = nrm[2];
}

extern "C" __global__ void ccd_sphere_mesh_kernel(
    int n,
    const real_t* __restrict__ x0_buf,
    const real_t* __restrict__ x1_buf,
    const real_t* __restrict__ r_buf, real_t r_scalar,
    const int4* __restrict__ bvh_nodes,
    const int4* __restrict__ bvh_tris,
    uint8_t* __restrict__ out_hit,
    real_t* __restrict__ out_toi,
    real_t* __restrict__ out_pt,
    real_t* __restrict__ out_n
) {
    if (n <= 0 || x0_buf == nullptr || x1_buf == nullptr ||
        out_hit == nullptr || out_toi == nullptr || out_pt == nullptr || out_n == nullptr) return;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    real_t x0[3] = {x0_buf[idx * 3 + 0], x0_buf[idx * 3 + 1], x0_buf[idx * 3 + 2]};
    real_t x1[3] = {x1_buf[idx * 3 + 0], x1_buf[idx * 3 + 1], x1_buf[idx * 3 + 2]};
    real_t r_sph = (r_buf != nullptr) ? r_buf[idx] : r_scalar;
    real_t t_hit = R(1.0), pt[3] = {R(0.0), R(0.0), R(0.0)}, nrm[3] = {R(0.0), R(0.0), R(0.0)};
    bool hit = ccd_sphere_bvh_core(x0, x1, r_sph, bvh_nodes, bvh_tris, t_hit, pt, nrm);
    out_hit[idx] = hit ? (uint8_t)1 : (uint8_t)0;
    out_toi[idx] = hit ? t_hit : R(1.0);
    out_pt[idx * 3 + 0] = pt[0]; out_pt[idx * 3 + 1] = pt[1]; out_pt[idx * 3 + 2] = pt[2];
    out_n[idx * 3 + 0]  = nrm[0]; out_n[idx * 3 + 1]  = nrm[1]; out_n[idx * 3 + 2]  = nrm[2];
}

extern "C" __global__ void ccd_sphere_sdf_kernel(
    int n, int max_steps, real_t step_scale,
    const real_t* __restrict__ x0_buf,
    const real_t* __restrict__ x1_buf,
    const real_t* __restrict__ r_buf, real_t r_scalar,
    const real_t* __restrict__ sdf_buf,
    uint8_t* __restrict__ out_hit,
    real_t* __restrict__ out_toi,
    real_t* __restrict__ out_pt,
    real_t* __restrict__ out_n
) {
    if (n <= 0 || x0_buf == nullptr || x1_buf == nullptr ||
        out_hit == nullptr || out_toi == nullptr || out_pt == nullptr || out_n == nullptr) return;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    real_t x0[3] = {x0_buf[idx * 3 + 0], x0_buf[idx * 3 + 1], x0_buf[idx * 3 + 2]};
    real_t x1[3] = {x1_buf[idx * 3 + 0], x1_buf[idx * 3 + 1], x1_buf[idx * 3 + 2]};
    real_t r_sph = (r_buf != nullptr) ? r_buf[idx] : r_scalar;
    CcdSdfHit res = ccd_sdf_world_trace(x0, x1, r_sph, max_steps, step_scale, sdf_buf);
    out_hit[idx] = (res.hit != 0) ? (uint8_t)1 : (uint8_t)0;
    out_toi[idx] = res.t;
    out_pt[idx * 3 + 0] = res.point[0]; out_pt[idx * 3 + 1] = res.point[1]; out_pt[idx * 3 + 2] = res.point[2];
    out_n[idx * 3 + 0]  = res.normal[0]; out_n[idx * 3 + 1]  = res.normal[1]; out_n[idx * 3 + 2]  = res.normal[2];
}
