// Standalone Strict-IEEE NVRTC CUDA C++ Batched Multi-World Kamino/PGS Solver (FlexGraph-Newton v5).
// Compile with `-DFG_USE_FP64=1` (FP64) or `-DFG_USE_FP64=0` (FP32); do NOT pass `--use_fast_math`.
// Zero external headers, zero nvcc dependencies. All per-world arrays use coalesced SoA indexing
// `[slot * n_worlds + w]` so 4,096+ parallel worlds execute with minimal register/local spill.

#ifndef FG_USE_FP64
#define FG_USE_FP64 1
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
#define r_exp(x) exp(x)
#define r_sin(x) sin(x)
#define r_cos(x) cos(x)
#define r_atan2(y, x) atan2(y, x)
#define r_abs(x) fabs(x)
#define r_max(a, b) fmax(a, b)
#define r_min(a, b) fmin(a, b)
#define r_isfinite(x) isfinite(x)
#define NK_EPS_SAFE 1e-12
#define NK_EPS_NORM 1e-15
#define NK_EPS_W 1e-30
#define NK_ELLIPSE_TOL 1e-13
#define NK_GYRO_TOL 1e-13
#else
typedef float real_t;
#define R(x) ((float)(x))
#define r_sqrt(x) sqrtf(x)
#define r_exp(x) expf(x)
#define r_sin(x) sinf(x)
#define r_cos(x) cosf(x)
#define r_atan2(y, x) atan2f(y, x)
#define r_abs(x) fabsf(x)
#define r_max(a, b) fmaxf(a, b)
#define r_min(a, b) fminf(a, b)
#define r_isfinite(x) isfinite(x)
#define NK_EPS_SAFE 1e-7f
#define NK_EPS_NORM 1e-12f
#define NK_EPS_W 1e-20f
#define NK_ELLIPSE_TOL 1e-6f
#define NK_GYRO_TOL 1e-6f
#endif

#define NK_MAX_BAUMGARTE R(10.0)
#define NK_REST_VEL_THRESH R(0.1)
#define NK_DEFAULT_MOTOR_FMAX R(1.0e6)

__device__ __forceinline__ real_t nk_clamp(real_t x, real_t lo, real_t hi) {
    return r_min(r_max(x, lo), hi);
}

__device__ __forceinline__ real_t nk_dot3(const real_t a[3], const real_t b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

__device__ __forceinline__ void nk_cross3(const real_t a[3], const real_t b[3], real_t out[3]) {
    real_t x = a[1] * b[2] - a[2] * b[1];
    real_t y = a[2] * b[0] - a[0] * b[2];
    real_t z = a[0] * b[1] - a[1] * b[0];
    out[0] = x;
    out[1] = y;
    out[2] = z;
}

__device__ __forceinline__ real_t nk_norm3(const real_t a[3]) {
    return r_sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
}

__device__ __forceinline__ real_t nk_hypot2(real_t a, real_t b) {
    real_t aa = r_abs(a);
    real_t ab = r_abs(b);
    real_t m = r_max(aa, ab);
    if (m <= R(0.0)) return R(0.0);
    real_t sa = aa / m;
    real_t sb = ab / m;
    return m * r_sqrt(sa * sa + sb * sb);
}

__device__ __forceinline__ void nk_unit3_or(const real_t a[3], real_t fx, real_t fy, real_t fz, real_t out[3]) {
    real_t n = nk_norm3(a);
    if (r_isfinite(n) && n > NK_EPS_NORM) {
        real_t inv = R(1.0) / n;
        out[0] = a[0] * inv;
        out[1] = a[1] * inv;
        out[2] = a[2] * inv;
    } else {
        out[0] = fx;
        out[1] = fy;
        out[2] = fz;
    }
}

__device__ __forceinline__ void nk_orthonormal_basis(const real_t n_raw[3], real_t n[3], real_t t1[3], real_t t2[3]) {
    nk_unit3_or(n_raw, R(0.0), R(0.0), R(1.0), n);
    real_t ref[3] = {R(0.0), R(0.0), R(0.0)};
    if (r_abs(n[0]) < R(0.9)) ref[0] = R(1.0);
    else ref[1] = R(1.0);
    real_t c[3];
    nk_cross3(ref, n, c);
    nk_unit3_or(c, R(1.0), R(0.0), R(0.0), t1);
    nk_cross3(n, t1, c);
    nk_unit3_or(c, R(0.0), R(1.0), R(0.0), t2);
}

__device__ __forceinline__ void nk_q_normalize(real_t q[4]) {
    real_t n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if (!r_isfinite(n2) || n2 <= NK_EPS_NORM * NK_EPS_NORM) {
        q[0] = R(0.0);
        q[1] = R(0.0);
        q[2] = R(0.0);
        q[3] = R(1.0);
        return;
    }
    real_t inv = R(1.0) / r_sqrt(n2);
    q[0] *= inv;
    q[1] *= inv;
    q[2] *= inv;
    q[3] *= inv;
}

__device__ __forceinline__ void nk_q_canonical(real_t q[4]) {
    if (q[3] < R(0.0)) {
        q[0] = -q[0];
        q[1] = -q[1];
        q[2] = -q[2];
        q[3] = -q[3];
    }
}

__device__ __forceinline__ void nk_q_conj(const real_t q[4], real_t out[4]) {
    out[0] = -q[0];
    out[1] = -q[1];
    out[2] = -q[2];
    out[3] = q[3];
}

__device__ __forceinline__ void nk_q_mul(const real_t a[4], const real_t b[4], real_t out[4]) {
    real_t av[3] = {a[0], a[1], a[2]};
    real_t bv[3] = {b[0], b[1], b[2]};
    real_t c[3];
    nk_cross3(av, bv, c);
    out[0] = bv[0] * a[3] + av[0] * b[3] + c[0];
    out[1] = bv[1] * a[3] + av[1] * b[3] + c[1];
    out[2] = bv[2] * a[3] + av[2] * b[3] + c[2];
    out[3] = a[3] * b[3] - nk_dot3(av, bv);
}

__device__ __forceinline__ void nk_q_rot(const real_t q[4], const real_t v[3], real_t out[3]) {
    real_t qv[3] = {q[0], q[1], q[2]};
    real_t c1[3];
    nk_cross3(qv, v, c1);
    real_t t[3] = {R(2.0) * c1[0], R(2.0) * c1[1], R(2.0) * c1[2]};
    real_t c2[3];
    nk_cross3(qv, t, c2);
    out[0] = v[0] + q[3] * t[0] + c2[0];
    out[1] = v[1] + q[3] * t[1] + c2[1];
    out[2] = v[2] + q[3] * t[2] + c2[2];
}

__device__ __forceinline__ void nk_q_inv_rot(const real_t q[4], const real_t v[3], real_t out[3]) {
    real_t qc[4] = {-q[0], -q[1], -q[2], q[3]};
    nk_q_rot(qc, v, out);
}

__device__ __forceinline__ void nk_q_log(const real_t q_in[4], real_t out[3]) {
    real_t q[4] = {q_in[0], q_in[1], q_in[2], q_in[3]};
    nk_q_normalize(q);
    nk_q_canonical(q);
    real_t n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2];
    real_t w = q[3];
    real_t ratio;
    if (n2 < R(1e-12)) {
        real_t ws = r_max(w, R(1e-8));
        real_t ws3 = ws * ws * ws;
        real_t ws5 = ws3 * ws * ws;
        ratio = R(2.0) / ws - R(2.0) * n2 / (R(3.0) * ws3) + R(2.0) * n2 * n2 / (R(5.0) * ws5);
    } else {
        real_t n = r_sqrt(n2);
        ratio = R(2.0) * r_atan2(n, w) / n;
    }
    out[0] = q[0] * ratio;
    out[1] = q[1] * ratio;
    out[2] = q[2] * ratio;
}

__device__ __forceinline__ void nk_q_from_two_unit_vectors(const real_t a[3], const real_t b[3], real_t q_out[4]) {
    real_t c = nk_dot3(a, b);
    if (c < R(-1.0) + R(1e-12)) {
        real_t ref[3] = {R(0.0), R(0.0), R(0.0)};
        if (r_abs(a[0]) < R(0.9)) ref[0] = R(1.0);
        else ref[1] = R(1.0);
        real_t ortho[3];
        nk_cross3(ref, a, ortho);
        nk_unit3_or(ortho, R(1.0), R(0.0), R(0.0), ortho);
        q_out[0] = ortho[0];
        q_out[1] = ortho[1];
        q_out[2] = ortho[2];
        q_out[3] = R(0.0);
        return;
    }
    real_t cr[3];
    nk_cross3(a, b, cr);
    q_out[0] = cr[0];
    q_out[1] = cr[1];
    q_out[2] = cr[2];
    q_out[3] = R(1.0) + c;
    nk_q_normalize(q_out);
}

__device__ __forceinline__ void nk_q_exp_step(const real_t omega[3], real_t h, const real_t q_in[4], real_t q_out[4]) {
    real_t half[3] = {R(0.5) * h * omega[0], R(0.5) * h * omega[1], R(0.5) * h * omega[2]};
    real_t t2 = nk_dot3(half, half);
    real_t sinc, c;
    if (t2 < R(1e-12)) {
        real_t t4 = t2 * t2;
        sinc = R(1.0) - t2 * (R(1.0) / R(6.0)) + t4 * (R(1.0) / R(120.0));
        c = R(1.0) - R(0.5) * t2 + t4 * (R(1.0) / R(24.0));
    } else {
        real_t th = r_sqrt(t2);
        sinc = r_sin(th) / th;
        c = r_cos(th);
    }
    real_t dq[4] = {half[0] * sinc, half[1] * sinc, half[2] * sinc, c};
    nk_q_normalize(dq);
    nk_q_mul(dq, q_in, q_out);
    nk_q_normalize(q_out);
}

__device__ __forceinline__ void nk_q_to_mat3(const real_t q[4], real_t Rm[9]) {
    real_t x = q[0], y = q[1], z = q[2], w = q[3];
    real_t xx = x * x, yy = y * y, zz = z * z;
    real_t xy = x * y, xz = x * z, yz = y * z;
    real_t wx = w * x, wy = w * y, wz = w * z;
    Rm[0] = R(1.0) - R(2.0) * (yy + zz);
    Rm[1] = R(2.0) * (xy - wz);
    Rm[2] = R(2.0) * (xz + wy);
    Rm[3] = R(2.0) * (xy + wz);
    Rm[4] = R(1.0) - R(2.0) * (xx + zz);
    Rm[5] = R(2.0) * (yz - wx);
    Rm[6] = R(2.0) * (xz - wy);
    Rm[7] = R(2.0) * (yz + wx);
    Rm[8] = R(1.0) - R(2.0) * (xx + yy);
}

__device__ __forceinline__ void nk_world_inv_inertia(const real_t q[4], const real_t inv_ib[3], real_t Iw[9]) {
    real_t Rm[9];
    nk_q_to_mat3(q, Rm);
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            Iw[r * 3 + c] =
                Rm[r * 3 + 0] * inv_ib[0] * Rm[c * 3 + 0] +
                Rm[r * 3 + 1] * inv_ib[1] * Rm[c * 3 + 1] +
                Rm[r * 3 + 2] * inv_ib[2] * Rm[c * 3 + 2];
        }
    }
}

__device__ __forceinline__ void nk_mat3_vec3(const real_t M[9], const real_t v[3], real_t out[3]) {
    out[0] = M[0] * v[0] + M[1] * v[1] + M[2] * v[2];
    out[1] = M[3] * v[0] + M[4] * v[1] + M[5] * v[2];
    out[2] = M[6] * v[0] + M[7] * v[1] + M[8] * v[2];
}

__device__ __forceinline__ bool nk_solve3x3(const real_t J[9], const real_t rhs[3], real_t out[3]) {
    real_t c00 = J[4] * J[8] - J[5] * J[7];
    real_t c01 = J[5] * J[6] - J[3] * J[8];
    real_t c02 = J[3] * J[7] - J[4] * J[6];
    real_t det = J[0] * c00 + J[1] * c01 + J[2] * c02;
    if (!r_isfinite(det) || r_abs(det) <= NK_EPS_W) return false;
    real_t inv_d = R(1.0) / det;
    real_t c10 = J[2] * J[7] - J[1] * J[8];
    real_t c11 = J[0] * J[8] - J[2] * J[6];
    real_t c12 = J[1] * J[6] - J[0] * J[7];
    real_t c20 = J[1] * J[5] - J[2] * J[4];
    real_t c21 = J[2] * J[3] - J[0] * J[5];
    real_t c22 = J[0] * J[4] - J[1] * J[3];
    out[0] = (c00 * rhs[0] + c10 * rhs[1] + c20 * rhs[2]) * inv_d;
    out[1] = (c01 * rhs[0] + c11 * rhs[1] + c21 * rhs[2]) * inv_d;
    out[2] = (c02 * rhs[0] + c12 * rhs[1] + c22 * rhs[2]) * inv_d;
    return r_isfinite(out[0]) && r_isfinite(out[1]) && r_isfinite(out[2]);
}

// Body-frame implicit midpoint gyroscopic Euler solver (6 Newton iterations, matching kamino.rs).
__device__ __forceinline__ void nk_solve_gyro_midpoint(
    const real_t ib[3],
    const real_t inv_ib[3],
    const real_t w0[3],
    const real_t tau_b[3],
    real_t h,
    real_t w_out[3]
) {
    real_t l0[3] = {ib[0] * w0[0], ib[1] * w0[1], ib[2] * w0[2]};
    real_t ht[3] = {tau_b[0] * h, tau_b[1] * h, tau_b[2] * h};
    real_t svec[3] = {l0[0] + ht[0], l0[1] + ht[1], l0[2] + ht[2]};
    real_t scale = r_max(nk_norm3(svec), R(1.0));
    real_t tol = NK_GYRO_TOL * scale;
    real_t tol2 = tol * tol;

    real_t wx0[3];
    nk_cross3(w0, l0, wx0);
    real_t w[3] = {
        w0[0] + inv_ib[0] * (ht[0] - wx0[0] * h),
        w0[1] + inv_ib[1] * (ht[1] - wx0[1] * h),
        w0[2] + inv_ib[2] * (ht[2] - wx0[2] * h),
    };
    if (!r_isfinite(w[0]) || !r_isfinite(w[1]) || !r_isfinite(w[2])) {
        w[0] = w0[0]; w[1] = w0[1]; w[2] = w0[2];
    }

    for (int it = 0; it < 6; ++it) {
        real_t wm[3] = {R(0.5) * (w0[0] + w[0]), R(0.5) * (w0[1] + w[1]), R(0.5) * (w0[2] + w[2])};
        real_t lm[3] = {ib[0] * wm[0], ib[1] * wm[1], ib[2] * wm[2]};
        real_t wxm[3];
        nk_cross3(wm, lm, wxm);
        real_t f[3] = {
            ib[0] * (w[0] - w0[0]) + wxm[0] * h - ht[0],
            ib[1] * (w[1] - w0[1]) + wxm[1] * h - ht[1],
            ib[2] * (w[2] - w0[2]) + wxm[2] * h - ht[2],
        };
        if (nk_dot3(f, f) <= tol2) break;
        real_t hh = R(0.5) * h;
        real_t J[9] = {
            ib[0],
            hh * (lm[2] - wm[2] * ib[1]),
            hh * (wm[1] * ib[2] - lm[1]),
            hh * (wm[2] * ib[0] - lm[2]),
            ib[1],
            hh * (lm[0] - wm[0] * ib[2]),
            hh * (lm[1] - wm[1] * ib[0]),
            hh * (wm[0] * ib[1] - lm[0]),
            ib[2],
        };
        real_t dw[3];
        if (!nk_solve3x3(J, f, dw)) break;
        w[0] -= dw[0];
        w[1] -= dw[1];
        w[2] -= dw[2];
    }

    if (r_isfinite(w[0]) && r_isfinite(w[1]) && r_isfinite(w[2])) {
        w_out[0] = w[0];
        w_out[1] = w[1];
        w_out[2] = w[2];
    } else {
        w_out[0] = w0[0] + inv_ib[0] * ht[0];
        w_out[1] = w0[1] + inv_ib[1] * ht[1];
        w_out[2] = w0[2] + inv_ib[2] * ht[2];
    }
}

// Overflow-safe Euclidean projection of (yt1, yt2) onto ellipse (x1/r1)^2 + (x2/r2)^2 <= 1.
__device__ __forceinline__ void nk_project_elliptic_disk(
    real_t yt1, real_t yt2,
    real_t r1, real_t r2,
    real_t* x1_out, real_t* x2_out
) {
    if (!r_isfinite(yt1) || !r_isfinite(yt2) || !r_isfinite(r1) || !r_isfinite(r2)) {
        *x1_out = R(0.0);
        *x2_out = R(0.0);
        return;
    }
    real_t max_r = r_max(r1, r2);
    if (max_r <= NK_EPS_NORM) {
        *x1_out = R(0.0);
        *x2_out = R(0.0);
        return;
    }
    real_t s1 = r1 / max_r;
    real_t s2 = r2 / max_r;
    if (s1 <= NK_EPS_SAFE) {
        *x1_out = R(0.0);
        *x2_out = nk_clamp(yt2, -r2, r2);
        return;
    }
    if (s2 <= NK_EPS_SAFE) {
        *x1_out = nk_clamp(yt1, -r1, r1);
        *x2_out = R(0.0);
        return;
    }
    real_t y1 = yt1 / max_r;
    real_t y2 = yt2 / max_r;
    real_t e = nk_hypot2(y1 / s1, y2 / s2);
    if (!r_isfinite(e)) {
        *x1_out = R(0.0);
        *x2_out = R(0.0);
        return;
    }
    if (e <= R(1.0)) {
        *x1_out = yt1;
        *x2_out = yt2;
        return;
    }
    if (r_abs(s1 - s2) <= NK_EPS_SAFE) {
        real_t sc = R(1.0) / e;
        *x1_out = yt1 * sc;
        *x2_out = yt2 * sc;
        return;
    }
    real_t s1_sq = s1 * s1;
    real_t s2_sq = s2 * s2;
    real_t a1 = s1 * y1;
    real_t a2 = s2 * y2;
    real_t lo = R(0.0);
    real_t hi = r_abs(a1) + r_abs(a2);
    real_t t = R(0.5) * hi;
    for (int it = 0; it < 16; ++it) {
        real_t d1 = s1_sq + t;
        real_t d2 = s2_sq + t;
        real_t p1 = a1 / d1;
        real_t p2 = a2 / d2;
        real_t g = p1 * p1 + p2 * p2 - R(1.0);
        if (r_abs(g) <= NK_ELLIPSE_TOL || (hi - lo) <= NK_ELLIPSE_TOL * (R(1.0) + t)) break;
        if (g > R(0.0)) lo = t;
        else hi = t;
        real_t dg = R(-2.0) * (p1 * p1 / d1 + p2 * p2 / d2);
        real_t next = (r_isfinite(dg) && r_abs(dg) > NK_EPS_W) ? (t - g / dg) : (R(0.5) * (lo + hi));
        t = (next > lo && next < hi) ? next : (R(0.5) * (lo + hi));
    }
    real_t x1 = (s1_sq * y1 / (s1_sq + t)) * max_r;
    real_t x2 = (s2_sq * y2 / (s2_sq + t)) * max_r;
    if (r_isfinite(x1) && r_isfinite(x2)) {
        *x1_out = x1;
        *x2_out = x2;
    } else {
        real_t sc = R(1.0) / e;
        *x1_out = yt1 * sc;
        *x2_out = yt2 * sc;
    }
}

// Analytic terrain SDF returning signed distance `phi` (> 0 outside) and inward terrain normal `n`.
// terrain_mode:
//   0 = flat ground z = ground_z
//   1 = wavy heightfield z = ground_z + p0 * sin(p1 * x) * cos(p2 * y)
//   2 = straight pipe interior cavity along X: y^2 + (z - p1)^2 <= p0^2
__device__ __forceinline__ void nk_eval_terrain(
    int terrain_mode,
    real_t ground_z,
    real_t p0, real_t p1, real_t p2,
    const real_t pt[3],
    real_t pt_radius,
    real_t* phi_out,
    real_t n_out[3]
) {
    if (terrain_mode == 1) {
        real_t sx = r_sin(p1 * pt[0]);
        real_t cx = r_cos(p1 * pt[0]);
        real_t sy = r_sin(p2 * pt[1]);
        real_t cy = r_cos(p2 * pt[1]);
        real_t h_xy = ground_z + p0 * sx * cy;
        real_t dhdx = p0 * p1 * cx * cy;
        real_t dhdy = -p0 * p2 * sx * sy;
        real_t n_raw[3] = {-dhdx, -dhdy, R(1.0)};
        nk_unit3_or(n_raw, R(0.0), R(0.0), R(1.0), n_out);
        *phi_out = (pt[2] - h_xy) * n_out[2] - pt_radius;
        return;
    }
    if (terrain_mode == 2) {
        real_t dy = pt[1];
        real_t dz = pt[2] - p1;
        real_t rho = nk_hypot2(dy, dz);
        if (rho > NK_EPS_NORM) {
            real_t inv_r = R(1.0) / rho;
            n_out[0] = R(0.0);
            n_out[1] = -dy * inv_r;
            n_out[2] = -dz * inv_r;
        } else {
            n_out[0] = R(0.0);
            n_out[1] = R(0.0);
            n_out[2] = R(1.0);
        }
        *phi_out = (p0 - rho) - pt_radius;
        return;
    }
    n_out[0] = R(0.0);
    n_out[1] = R(0.0);
    n_out[2] = R(1.0);
    *phi_out = (pt[2] - ground_z) - pt_radius;
}

// SoA read/write helpers for coalesced multi-world memory access.
__device__ __forceinline__ void nk_load_vec3(const real_t* base, uint64_t n_worlds, uint64_t w, uint64_t slot, real_t out[3]) {
    uint64_t s = slot * 3ULL;
    out[0] = base[(s + 0ULL) * n_worlds + w];
    out[1] = base[(s + 1ULL) * n_worlds + w];
    out[2] = base[(s + 2ULL) * n_worlds + w];
}

__device__ __forceinline__ void nk_store_vec3(real_t* base, uint64_t n_worlds, uint64_t w, uint64_t slot, const real_t v[3]) {
    uint64_t s = slot * 3ULL;
    base[(s + 0ULL) * n_worlds + w] = v[0];
    base[(s + 1ULL) * n_worlds + w] = v[1];
    base[(s + 2ULL) * n_worlds + w] = v[2];
}

__device__ __forceinline__ void nk_load_quat(const real_t* base, uint64_t n_worlds, uint64_t w, uint64_t slot, real_t out[4]) {
    uint64_t s = slot * 4ULL;
    out[0] = base[(s + 0ULL) * n_worlds + w];
    out[1] = base[(s + 1ULL) * n_worlds + w];
    out[2] = base[(s + 2ULL) * n_worlds + w];
    out[3] = base[(s + 3ULL) * n_worlds + w];
}

__device__ __forceinline__ void nk_store_quat(real_t* base, uint64_t n_worlds, uint64_t w, uint64_t slot, const real_t q[4]) {
    uint64_t s = slot * 4ULL;
    base[(s + 0ULL) * n_worlds + w] = q[0];
    base[(s + 1ULL) * n_worlds + w] = q[1];
    base[(s + 2ULL) * n_worlds + w] = q[2];
    base[(s + 3ULL) * n_worlds + w] = q[3];
}

__device__ __forceinline__ void nk_load_mat3(const real_t* base, uint64_t n_worlds, uint64_t w, uint64_t slot, real_t out[9]) {
    uint64_t s = slot * 9ULL;
    #pragma unroll
    for (int k = 0; k < 9; ++k) out[k] = base[(s + (uint64_t)k) * n_worlds + w];
}

__device__ __forceinline__ void nk_store_mat3(real_t* base, uint64_t n_worlds, uint64_t w, uint64_t slot, const real_t M[9]) {
    uint64_t s = slot * 9ULL;
    #pragma unroll
    for (int k = 0; k < 9; ++k) base[(s + (uint64_t)k) * n_worlds + w] = M[k];
}

__device__ __forceinline__ real_t nk_quad3_vec(const real_t v[3], const real_t M[9]) {
    return v[0] * (M[0] * v[0] + M[1] * v[1] + M[2] * v[2])
         + v[1] * (M[3] * v[0] + M[4] * v[1] + M[5] * v[2])
         + v[2] * (M[6] * v[0] + M[7] * v[1] + M[8] * v[2]);
}

__device__ __forceinline__ void nk_apply_body_impulse(
    int b,
    const real_t j_lin[3],
    const real_t j_ang[3],
    real_t dlam,
    uint64_t n_worlds,
    uint64_t w,
    const real_t* __restrict__ body_inv_mass,
    const real_t* __restrict__ d_iw_inv,
    real_t* __restrict__ d_vel,
    real_t* __restrict__ d_omega
) {
    if (b < 0 || dlam == R(0.0)) return;
    real_t inv_m = body_inv_mass[b];
    if (inv_m <= R(0.0)) return;
    real_t v[3], omg[3], Iw[9], dw[3];
    nk_load_vec3(d_vel, n_worlds, w, (uint64_t)b, v);
    nk_load_vec3(d_omega, n_worlds, w, (uint64_t)b, omg);
    nk_load_mat3(d_iw_inv, n_worlds, w, (uint64_t)b, Iw);
    real_t lm = dlam * inv_m;
    v[0] += lm * j_lin[0];
    v[1] += lm * j_lin[1];
    v[2] += lm * j_lin[2];
    nk_mat3_vec3(Iw, j_ang, dw);
    omg[0] += dlam * dw[0];
    omg[1] += dlam * dw[1];
    omg[2] += dlam * dw[2];
    nk_store_vec3(d_vel, n_worlds, w, (uint64_t)b, v);
    nk_store_vec3(d_omega, n_worlds, w, (uint64_t)b, omg);
}

__device__ __forceinline__ void nk_pgs_joint_row(
    int ba, int bb,
    const real_t ja_lin[3], const real_t ja_ang[3],
    const real_t jb_lin[3], const real_t jb_ang[3],
    real_t bias,
    real_t cfm_eff,
    int clamp_mode,
    real_t lam_limit,
    bool is_warm_apply,
    real_t warm_scale,
    uint64_t n_worlds,
    uint64_t w,
    uint64_t wj_slot,
    const real_t* __restrict__ body_inv_mass,
    const real_t* __restrict__ d_iw_inv,
    real_t* __restrict__ d_vel,
    real_t* __restrict__ d_omega,
    real_t* __restrict__ d_warm_joint
) {
    real_t inv_ma = body_inv_mass[ba];
    real_t inv_mb = (bb >= 0) ? body_inv_mass[bb] : R(0.0);
    if (inv_ma <= R(0.0) && inv_mb <= R(0.0)) return;

    uint64_t lam_idx = wj_slot * n_worlds + w;
    if (is_warm_apply) {
        real_t lam = d_warm_joint[lam_idx] * warm_scale;
        if (!r_isfinite(lam)) lam = R(0.0);
        if (clamp_mode == 1) lam = nk_clamp(lam, -lam_limit, lam_limit);
        else if (clamp_mode == 2) lam = r_max(lam, R(0.0));
        else if (clamp_mode == 3) lam = r_min(lam, R(0.0));
        d_warm_joint[lam_idx] = lam;
        if (inv_ma > R(0.0)) nk_apply_body_impulse(ba, ja_lin, ja_ang, lam, n_worlds, w, body_inv_mass, d_iw_inv, d_vel, d_omega);
        if (bb >= 0 && inv_mb > R(0.0)) nk_apply_body_impulse(bb, jb_lin, jb_ang, lam, n_worlds, w, body_inv_mass, d_iw_inv, d_vel, d_omega);
        return;
    }

    real_t jv = R(0.0);
    real_t w_eff = cfm_eff;
    if (inv_ma > R(0.0)) {
        real_t va[3], wa[3], Iwa[9];
        nk_load_vec3(d_vel, n_worlds, w, (uint64_t)ba, va);
        nk_load_vec3(d_omega, n_worlds, w, (uint64_t)ba, wa);
        nk_load_mat3(d_iw_inv, n_worlds, w, (uint64_t)ba, Iwa);
        jv += nk_dot3(ja_lin, va) + nk_dot3(ja_ang, wa);
        w_eff += inv_ma * nk_dot3(ja_lin, ja_lin) + nk_quad3_vec(ja_ang, Iwa);
    }
    if (bb >= 0 && inv_mb > R(0.0)) {
        real_t vb[3], wb[3], Iwb[9];
        nk_load_vec3(d_vel, n_worlds, w, (uint64_t)bb, vb);
        nk_load_vec3(d_omega, n_worlds, w, (uint64_t)bb, wb);
        nk_load_mat3(d_iw_inv, n_worlds, w, (uint64_t)bb, Iwb);
        jv += nk_dot3(jb_lin, vb) + nk_dot3(jb_ang, wb);
        w_eff += inv_mb * nk_dot3(jb_lin, jb_lin) + nk_quad3_vec(jb_ang, Iwb);
    }
    if (!r_isfinite(w_eff) || w_eff <= NK_EPS_W) return;

    real_t lam_old = d_warm_joint[lam_idx];
    real_t dlam = -(jv + bias + cfm_eff * lam_old) / w_eff;
    if (!r_isfinite(dlam)) return;
    real_t lam_new = lam_old + dlam;
    if (clamp_mode == 1) lam_new = nk_clamp(lam_new, -lam_limit, lam_limit);
    else if (clamp_mode == 2) lam_new = r_max(lam_new, R(0.0));
    else if (clamp_mode == 3) lam_new = r_min(lam_new, R(0.0));
    real_t delta = lam_new - lam_old;
    d_warm_joint[lam_idx] = lam_new;
    if (delta != R(0.0)) {
        if (inv_ma > R(0.0)) nk_apply_body_impulse(ba, ja_lin, ja_ang, delta, n_worlds, w, body_inv_mass, d_iw_inv, d_vel, d_omega);
        if (bb >= 0 && inv_mb > R(0.0)) nk_apply_body_impulse(bb, jb_lin, jb_ang, delta, n_worlds, w, body_inv_mass, d_iw_inv, d_vel, d_omega);
    }
}

__device__ __forceinline__ void nk_process_joint(
    uint64_t j,
    bool is_warm_apply,
    real_t warm_scale,
    real_t h,
    real_t default_erp,
    real_t default_cfm,
    uint64_t n_worlds,
    uint64_t w,
    const int* __restrict__ joint_kind,
    const int* __restrict__ joint_body_a,
    const int* __restrict__ joint_body_b,
    const real_t* __restrict__ joint_anchor_a,
    const real_t* __restrict__ joint_anchor_b,
    const real_t* __restrict__ joint_axis_a,
    const real_t* __restrict__ joint_axis_b,
    const real_t* __restrict__ joint_rot_a,
    const real_t* __restrict__ joint_rot_b,
    const real_t* __restrict__ joint_erp,
    const real_t* __restrict__ joint_cfm,
    const real_t* __restrict__ joint_kp,
    const real_t* __restrict__ joint_kd,
    const real_t* __restrict__ joint_max_force,
    const real_t* __restrict__ joint_limit_lower,
    const real_t* __restrict__ joint_limit_upper,
    const real_t* __restrict__ d_joint_target_pos,
    const real_t* __restrict__ d_joint_target_vel,
    const real_t* __restrict__ body_inv_mass,
    const real_t* __restrict__ d_pos,
    const real_t* __restrict__ d_quat,
    const real_t* __restrict__ d_iw_inv,
    real_t* __restrict__ d_vel,
    real_t* __restrict__ d_omega,
    real_t* __restrict__ d_warm_joint
) {
    int ba = joint_body_a[j];
    int bb = joint_body_b[j];
    if (ba < 0 || ba == bb) return;
    real_t inv_ma = body_inv_mass[ba];
    real_t inv_mb = (bb >= 0) ? body_inv_mass[bb] : R(0.0);
    if (inv_ma <= R(0.0) && inv_mb <= R(0.0)) return;

    real_t xa[3], qa[4], xb[3] = {R(0.0), R(0.0), R(0.0)}, qb[4] = {R(0.0), R(0.0), R(0.0), R(1.0)};
    nk_load_vec3(d_pos, n_worlds, w, (uint64_t)ba, xa);
    nk_load_quat(d_quat, n_worlds, w, (uint64_t)ba, qa);
    nk_q_normalize(qa);
    if (bb >= 0) {
        nk_load_vec3(d_pos, n_worlds, w, (uint64_t)bb, xb);
        nk_load_quat(d_quat, n_worlds, w, (uint64_t)bb, qb);
        nk_q_normalize(qb);
    }

    uint64_t j3 = j * 3ULL;
    uint64_t j4 = j * 4ULL;
    real_t la[3] = {joint_anchor_a[j3], joint_anchor_a[j3 + 1ULL], joint_anchor_a[j3 + 2ULL]};
    real_t lb[3] = {joint_anchor_b[j3], joint_anchor_b[j3 + 1ULL], joint_anchor_b[j3 + 2ULL]};
    real_t ra[3], rb[3];
    nk_q_rot(qa, la, ra);
    nk_q_rot(qb, lb, rb);
    real_t dp[3] = {
        (xb[0] + rb[0]) - (xa[0] + ra[0]),
        (xb[1] + rb[1]) - (xa[1] + ra[1]),
        (xb[2] + rb[2]) - (xa[2] + ra[2]),
    };

    real_t lra[4] = {joint_rot_a[j4], joint_rot_a[j4 + 1ULL], joint_rot_a[j4 + 2ULL], joint_rot_a[j4 + 3ULL]};
    real_t lrb[4] = {joint_rot_b[j4], joint_rot_b[j4 + 1ULL], joint_rot_b[j4 + 2ULL], joint_rot_b[j4 + 3ULL]};
    nk_q_normalize(lra);
    nk_q_normalize(lrb);
    real_t qfa[4], qfb[4], qfa_c[4], qrel[4];
    nk_q_mul(qa, lra, qfa); nk_q_normalize(qfa);
    nk_q_mul(qb, lrb, qfb); nk_q_normalize(qfb);
    nk_q_conj(qfa, qfa_c);
    nk_q_mul(qfb, qfa_c, qrel); nk_q_normalize(qrel);

    real_t erp_j = (r_isfinite(joint_erp[j]) && joint_erp[j] > R(0.0)) ? r_min(joint_erp[j], R(1.0)) : default_erp;
    real_t cfm_j = (r_isfinite(joint_cfm[j]) && joint_cfm[j] > R(0.0)) ? joint_cfm[j] : default_cfm;
    real_t cfm_eff = cfm_j / h;
    real_t inv_h = R(1.0) / h;

    real_t ax_a_loc[3] = {joint_axis_a[j3], joint_axis_a[j3 + 1ULL], joint_axis_a[j3 + 2ULL]};
    real_t ax_b_loc[3] = {joint_axis_b[j3], joint_axis_b[j3 + 1ULL], joint_axis_b[j3 + 2ULL]};
    real_t ax_a_raw[3], ax_b_raw[3], ax_b[3], a_w[3], t1[3], t2[3];
    nk_q_rot(qa, ax_a_loc, ax_a_raw);
    nk_q_rot(qb, ax_b_loc, ax_b_raw);
    nk_orthonormal_basis(ax_a_raw, a_w, t1, t2);
    nk_unit3_or(ax_b_raw, R(0.0), R(0.0), R(1.0), ax_b);

    real_t kp = (r_isfinite(joint_kp[j]) && joint_kp[j] > R(0.0)) ? joint_kp[j] : R(0.0);
    real_t kd = (r_isfinite(joint_kd[j]) && joint_kd[j] > R(0.0)) ? joint_kd[j] : R(0.0);
    real_t fmax = (r_isfinite(joint_max_force[j]) && joint_max_force[j] > R(0.0)) ? joint_max_force[j] : R(0.0);
    real_t lim_lo = joint_limit_lower[j];
    real_t lim_hi = joint_limit_upper[j];
    real_t z3[3] = {R(0.0), R(0.0), R(0.0)};
    uint64_t j_base = j * 8ULL;

    if (joint_kind[j] == 0) {
        // Revolute: 3 linear rows (EX, EY, EZ) + 2 angular alignment rows (t1, t2) + optional PD motor + 2 unilateral limit rows.
        #pragma unroll
        for (int d = 0; d < 3; ++d) {
            real_t dir[3] = {d == 0 ? R(1.0) : R(0.0), d == 1 ? R(1.0) : R(0.0), d == 2 ? R(1.0) : R(0.0)};
            real_t ja_l[3] = {-dir[0], -dir[1], -dir[2]};
            real_t jb_l[3] = {dir[0], dir[1], dir[2]};
            real_t rxa[3], rxb[3];
            nk_cross3(ra, dir, rxa);
            nk_cross3(rb, dir, rxb);
            real_t ja_a[3] = {-rxa[0], -rxa[1], -rxa[2]};
            real_t bias = nk_clamp(erp_j * inv_h * dp[d], -NK_MAX_BAUMGARTE, NK_MAX_BAUMGARTE);
            nk_pgs_joint_row(ba, bb, ja_l, ja_a, jb_l, rxb, bias, cfm_eff, 0, R(0.0),
                is_warm_apply, warm_scale, n_worlds, w, j_base + (uint64_t)d,
                body_inv_mass, d_iw_inv, d_vel, d_omega, d_warm_joint);
        }

        real_t q_align[4], e_align[3];
        nk_q_from_two_unit_vectors(a_w, ax_b, q_align);
        nk_q_log(q_align, e_align);

        real_t neg_t1[3] = {-t1[0], -t1[1], -t1[2]};
        real_t neg_t2[3] = {-t2[0], -t2[1], -t2[2]};
        nk_pgs_joint_row(ba, bb, z3, neg_t1, z3, t1,
            nk_clamp(erp_j * inv_h * nk_dot3(t1, e_align), -NK_MAX_BAUMGARTE, NK_MAX_BAUMGARTE),
            cfm_eff, 0, R(0.0), is_warm_apply, warm_scale, n_worlds, w, j_base + 3ULL,
            body_inv_mass, d_iw_inv, d_vel, d_omega, d_warm_joint);
        nk_pgs_joint_row(ba, bb, z3, neg_t2, z3, t2,
            nk_clamp(erp_j * inv_h * nk_dot3(t2, e_align), -NK_MAX_BAUMGARTE, NK_MAX_BAUMGARTE),
            cfm_eff, 0, R(0.0), is_warm_apply, warm_scale, n_worlds, w, j_base + 4ULL,
            body_inv_mass, d_iw_inv, d_vel, d_omega, d_warm_joint);

        bool has_motor = (kp > R(0.0) || kd > R(0.0) || fmax > R(0.0));
        bool has_lo = r_isfinite(lim_lo);
        bool has_hi = r_isfinite(lim_hi);
        if (has_motor || has_lo || has_hi) {
            nk_q_canonical(qrel);
            real_t qrv[3] = {qrel[0], qrel[1], qrel[2]};
            real_t theta = R(2.0) * r_atan2(nk_dot3(a_w, qrv), qrel[3]);
            real_t neg_aw[3] = {-a_w[0], -a_w[1], -a_w[2]};
            if (has_motor) {
                real_t q_des = (d_joint_target_pos != nullptr) ? d_joint_target_pos[j * n_worlds + w] : R(0.0);
                real_t qd_des = (d_joint_target_vel != nullptr) ? d_joint_target_vel[j * n_worlds + w] : R(0.0);
                real_t limit = (fmax > R(0.0)) ? (fmax * h) : (NK_DEFAULT_MOTOR_FMAX * h);
                real_t bias, m_cfm;
                if (kp > R(0.0) || kd > R(0.0)) {
                    real_t k_eff = kd + h * kp;
                    bias = -(kp * (q_des - theta) + kd * qd_des) / k_eff;
                    m_cfm = R(1.0) / (h * k_eff);
                } else {
                    bias = -qd_des;
                    m_cfm = cfm_eff;
                }
                nk_pgs_joint_row(ba, bb, z3, neg_aw, z3, a_w, bias, m_cfm, 1, limit,
                    is_warm_apply, warm_scale, n_worlds, w, j_base + 5ULL,
                    body_inv_mass, d_iw_inv, d_vel, d_omega, d_warm_joint);
            }
            if (has_lo && theta < lim_lo) {
                real_t bias_lo = nk_clamp(erp_j * inv_h * (theta - lim_lo), -NK_MAX_BAUMGARTE, R(0.0));
                nk_pgs_joint_row(ba, bb, z3, neg_aw, z3, a_w, bias_lo, cfm_eff, 2, R(0.0),
                    is_warm_apply, warm_scale, n_worlds, w, j_base + 6ULL,
                    body_inv_mass, d_iw_inv, d_vel, d_omega, d_warm_joint);
            } else {
                d_warm_joint[(j_base + 6ULL) * n_worlds + w] = R(0.0);
            }
            if (has_hi && theta > lim_hi) {
                real_t bias_hi = nk_clamp(erp_j * inv_h * (theta - lim_hi), R(0.0), NK_MAX_BAUMGARTE);
                nk_pgs_joint_row(ba, bb, z3, neg_aw, z3, a_w, bias_hi, cfm_eff, 3, R(0.0),
                    is_warm_apply, warm_scale, n_worlds, w, j_base + 7ULL,
                    body_inv_mass, d_iw_inv, d_vel, d_omega, d_warm_joint);
            } else {
                d_warm_joint[(j_base + 7ULL) * n_worlds + w] = R(0.0);
            }
        }
        return;
    }

    // Prismatic: 2 linear rows (t1, t2) + 3 angular rows (EX, EY, EZ) + optional PD motor + 2 unilateral limit rows.
    {
        real_t nt1[3] = {-t1[0], -t1[1], -t1[2]};
        real_t rxa1[3], rxb1[3];
        nk_cross3(ra, t1, rxa1);
        nk_cross3(rb, t1, rxb1);
        real_t n_rxa1[3] = {-rxa1[0], -rxa1[1], -rxa1[2]};
        nk_pgs_joint_row(ba, bb, nt1, n_rxa1, t1, rxb1,
            nk_clamp(erp_j * inv_h * nk_dot3(t1, dp), -NK_MAX_BAUMGARTE, NK_MAX_BAUMGARTE),
            cfm_eff, 0, R(0.0), is_warm_apply, warm_scale, n_worlds, w, j_base + 0ULL,
            body_inv_mass, d_iw_inv, d_vel, d_omega, d_warm_joint);

        real_t nt2[3] = {-t2[0], -t2[1], -t2[2]};
        real_t rxa2[3], rxb2[3];
        nk_cross3(ra, t2, rxa2);
        nk_cross3(rb, t2, rxb2);
        real_t n_rxa2[3] = {-rxa2[0], -rxa2[1], -rxa2[2]};
        nk_pgs_joint_row(ba, bb, nt2, n_rxa2, t2, rxb2,
            nk_clamp(erp_j * inv_h * nk_dot3(t2, dp), -NK_MAX_BAUMGARTE, NK_MAX_BAUMGARTE),
            cfm_eff, 0, R(0.0), is_warm_apply, warm_scale, n_worlds, w, j_base + 1ULL,
            body_inv_mass, d_iw_inv, d_vel, d_omega, d_warm_joint);

        real_t phi_err[3];
        nk_q_log(qrel, phi_err);
        #pragma unroll
        for (int d = 0; d < 3; ++d) {
            real_t dir[3] = {d == 0 ? R(1.0) : R(0.0), d == 1 ? R(1.0) : R(0.0), d == 2 ? R(1.0) : R(0.0)};
            real_t ndir[3] = {-dir[0], -dir[1], -dir[2]};
            nk_pgs_joint_row(ba, bb, z3, ndir, z3, dir,
                nk_clamp(erp_j * inv_h * phi_err[d], -NK_MAX_BAUMGARTE, NK_MAX_BAUMGARTE),
                cfm_eff, 0, R(0.0), is_warm_apply, warm_scale, n_worlds, w, j_base + 2ULL + (uint64_t)d,
                body_inv_mass, d_iw_inv, d_vel, d_omega, d_warm_joint);
        }

        bool has_motor = (kp > R(0.0) || kd > R(0.0) || fmax > R(0.0));
        bool has_lo = r_isfinite(lim_lo);
        bool has_hi = r_isfinite(lim_hi);
        if (has_motor || has_lo || has_hi) {
            real_t slide = nk_dot3(a_w, dp);
            real_t n_aw[3] = {-a_w[0], -a_w[1], -a_w[2]};
            real_t rxa_s[3], rxb_s[3];
            nk_cross3(ra, a_w, rxa_s);
            nk_cross3(rb, a_w, rxb_s);
            real_t n_rxas[3] = {-rxa_s[0], -rxa_s[1], -rxa_s[2]};
            if (has_motor) {
                real_t q_des = (d_joint_target_pos != nullptr) ? d_joint_target_pos[j * n_worlds + w] : R(0.0);
                real_t qd_des = (d_joint_target_vel != nullptr) ? d_joint_target_vel[j * n_worlds + w] : R(0.0);
                real_t limit = (fmax > R(0.0)) ? (fmax * h) : (NK_DEFAULT_MOTOR_FMAX * h);
                real_t bias, m_cfm;
                if (kp > R(0.0) || kd > R(0.0)) {
                    real_t k_eff = kd + h * kp;
                    bias = -(kp * (q_des - slide) + kd * qd_des) / k_eff;
                    m_cfm = R(1.0) / (h * k_eff);
                } else {
                    bias = -qd_des;
                    m_cfm = cfm_eff;
                }
                nk_pgs_joint_row(ba, bb, n_aw, n_rxas, a_w, rxb_s, bias, m_cfm, 1, limit,
                    is_warm_apply, warm_scale, n_worlds, w, j_base + 5ULL,
                    body_inv_mass, d_iw_inv, d_vel, d_omega, d_warm_joint);
            }
            if (has_lo && slide < lim_lo) {
                real_t bias_lo = nk_clamp(erp_j * inv_h * (slide - lim_lo), -NK_MAX_BAUMGARTE, R(0.0));
                nk_pgs_joint_row(ba, bb, n_aw, n_rxas, a_w, rxb_s, bias_lo, cfm_eff, 2, R(0.0),
                    is_warm_apply, warm_scale, n_worlds, w, j_base + 6ULL,
                    body_inv_mass, d_iw_inv, d_vel, d_omega, d_warm_joint);
            } else {
                d_warm_joint[(j_base + 6ULL) * n_worlds + w] = R(0.0);
            }
            if (has_hi && slide > lim_hi) {
                real_t bias_hi = nk_clamp(erp_j * inv_h * (slide - lim_hi), R(0.0), NK_MAX_BAUMGARTE);
                nk_pgs_joint_row(ba, bb, n_aw, n_rxas, a_w, rxb_s, bias_hi, cfm_eff, 3, R(0.0),
                    is_warm_apply, warm_scale, n_worlds, w, j_base + 7ULL,
                    body_inv_mass, d_iw_inv, d_vel, d_omega, d_warm_joint);
            } else {
                d_warm_joint[(j_base + 7ULL) * n_worlds + w] = R(0.0);
            }
        }
    }
}

__device__ __forceinline__ void nk_emit_contact_slot(
    uint64_t slot,
    int b,
    const real_t xb[3],
    const real_t qb[4],
    const real_t vb_pre[3],
    const real_t wb_pre[3],
    const real_t pt_w[3],
    real_t phi,
    const real_t n_in[3],
    const real_t fric_axis_local[3],
    real_t mu_fwd,
    real_t mu_bwd,
    real_t mu_lat,
    real_t restitution,
    real_t spec_margin,
    real_t erp,
    real_t h,
    real_t warm_scale,
    uint64_t n_worlds,
    uint64_t w,
    const real_t* __restrict__ body_inv_mass,
    const real_t* __restrict__ d_iw_inv,
    real_t* __restrict__ d_vel,
    real_t* __restrict__ d_omega,
    real_t* __restrict__ d_warm_contact,
    int* __restrict__ d_ct_body,
    real_t* __restrict__ d_ct_geom,
    real_t* __restrict__ d_ct_meta
) {
    uint64_t ws0 = (slot * 3ULL + 0ULL) * n_worlds + w;
    uint64_t ws1 = (slot * 3ULL + 1ULL) * n_worlds + w;
    uint64_t ws2 = (slot * 3ULL + 2ULL) * n_worlds + w;

    if (!r_isfinite(phi) || phi > spec_margin) {
        d_ct_body[slot * n_worlds + w] = -1;
        d_warm_contact[ws0] = R(0.0);
        d_warm_contact[ws1] = R(0.0);
        d_warm_contact[ws2] = R(0.0);
        return;
    }

    real_t r[3] = {pt_w[0] - xb[0], pt_w[1] - xb[1], pt_w[2] - xb[2]};
    real_t n[3];
    nk_unit3_or(n_in, R(0.0), R(0.0), R(1.0), n);

    real_t axis_w[3];
    nk_q_rot(qb, fric_axis_local, axis_w);
    real_t dn = nk_dot3(axis_w, n);
    real_t t1_raw[3] = {axis_w[0] - dn * n[0], axis_w[1] - dn * n[1], axis_w[2] - dn * n[2]};
    real_t t1[3], t2[3];
    if (nk_norm3(t1_raw) > R(1e-8)) {
        nk_unit3_or(t1_raw, R(1.0), R(0.0), R(0.0), t1);
        real_t c[3];
        nk_cross3(n, t1, c);
        nk_unit3_or(c, R(0.0), R(1.0), R(0.0), t2);
    } else {
        real_t n_tmp[3];
        nk_orthonormal_basis(n, n_tmp, t1, t2);
        n[0] = n_tmp[0];
        n[1] = n_tmp[1];
        n[2] = n_tmp[2];
    }

    real_t wxr[3];
    nk_cross3(wb_pre, r, wxr);
    real_t vn_pre = nk_dot3(n, vb_pre) + nk_dot3(n, wxr);
    real_t pen = -phi;
    real_t bias_n;
    if (pen >= R(0.0)) {
        real_t baum = r_min((erp / h) * pen, NK_MAX_BAUMGARTE);
        real_t bounce = (restitution > R(0.0) && vn_pre < -NK_REST_VEL_THRESH) ? (-restitution * vn_pre) : R(0.0);
        bias_n = r_max(baum, bounce);
    } else {
        bias_n = pen / h;
    }

    d_ct_body[slot * n_worlds + w] = b;
    uint64_t g_base = slot * 12ULL;
    #pragma unroll
    for (int d = 0; d < 3; ++d) {
        d_ct_geom[(g_base + 0ULL + (uint64_t)d) * n_worlds + w] = r[d];
        d_ct_geom[(g_base + 3ULL + (uint64_t)d) * n_worlds + w] = n[d];
        d_ct_geom[(g_base + 6ULL + (uint64_t)d) * n_worlds + w] = t1[d];
        d_ct_geom[(g_base + 9ULL + (uint64_t)d) * n_worlds + w] = t2[d];
    }
    uint64_t m_base = slot * 4ULL;
    d_ct_meta[(m_base + 0ULL) * n_worlds + w] = bias_n;
    d_ct_meta[(m_base + 1ULL) * n_worlds + w] = mu_fwd;
    d_ct_meta[(m_base + 2ULL) * n_worlds + w] = mu_bwd;
    d_ct_meta[(m_base + 3ULL) * n_worlds + w] = mu_lat;

    // Warm-start contact impulse (projected onto the asymmetric friction cone).
    real_t ln = r_max(d_warm_contact[ws0] * warm_scale, R(0.0));
    if (!r_isfinite(ln)) ln = R(0.0);
    real_t lt1 = d_warm_contact[ws1] * warm_scale;
    real_t lt2 = d_warm_contact[ws2] * warm_scale;
    if (!r_isfinite(lt1)) lt1 = R(0.0);
    if (!r_isfinite(lt2)) lt2 = R(0.0);
    real_t r1 = ((lt1 <= R(0.0)) ? mu_fwd : mu_bwd) * ln;
    real_t r2 = mu_lat * ln;
    nk_project_elliptic_disk(lt1, lt2, r1, r2, &lt1, &lt2);
    d_warm_contact[ws0] = ln;
    d_warm_contact[ws1] = lt1;
    d_warm_contact[ws2] = lt2;

    if (ln > R(0.0) || lt1 != R(0.0) || lt2 != R(0.0)) {
        real_t j_lin[3] = {
            ln * n[0] + lt1 * t1[0] + lt2 * t2[0],
            ln * n[1] + lt1 * t1[1] + lt2 * t2[1],
            ln * n[2] + lt1 * t1[2] + lt2 * t2[2],
        };
        real_t j_ang[3];
        nk_cross3(r, j_lin, j_ang);
        nk_apply_body_impulse(b, j_lin, j_ang, R(1.0), n_worlds, w, body_inv_mass, d_iw_inv, d_vel, d_omega);
    }
}

extern "C" {

// Batched multi-world articulated rigid-body + bilateral joint + asymmetric ratchet contact PGS solver.
// 1 thread per world, zero host syncs, CUDA-Graph capturable. All dynamic/scratch arrays use SoA layout.
__global__ void nk_gpu_step_worlds_kernel(
    uint64_t n_worlds,
    uint64_t n_bodies,
    uint64_t n_joints,
    uint64_t max_contacts_per_world,
    int substeps,
    int pgs_iters,
    int use_gyroscopic,
    int terrain_mode,
    real_t dt,
    real_t gx, real_t gy, real_t gz,
    real_t ground_z,
    real_t terrain_p0, real_t terrain_p1, real_t terrain_p2,
    real_t warm_scale,
    real_t default_erp,
    real_t default_cfm,
    real_t spec_margin,
    // Static body specs
    const real_t* __restrict__ body_inv_mass,
    const real_t* __restrict__ body_i_body,
    const real_t* __restrict__ body_inv_i_body,
    const real_t* __restrict__ body_lin_damp,
    const real_t* __restrict__ body_ang_damp,
    const int* __restrict__ body_shape_type,
    const real_t* __restrict__ body_shape_params,
    const int* __restrict__ body_ct_offset,
    const real_t* __restrict__ body_fric_axis_local,
    const real_t* __restrict__ body_mu_fwd,
    const real_t* __restrict__ body_mu_bwd,
    const real_t* __restrict__ body_mu_lat,
    const real_t* __restrict__ body_restitution,
    // Static joint specs
    const int* __restrict__ joint_kind,
    const int* __restrict__ joint_body_a,
    const int* __restrict__ joint_body_b,
    const real_t* __restrict__ joint_anchor_a,
    const real_t* __restrict__ joint_anchor_b,
    const real_t* __restrict__ joint_axis_a,
    const real_t* __restrict__ joint_axis_b,
    const real_t* __restrict__ joint_rot_a,
    const real_t* __restrict__ joint_rot_b,
    const real_t* __restrict__ joint_erp,
    const real_t* __restrict__ joint_cfm,
    const real_t* __restrict__ joint_kp,
    const real_t* __restrict__ joint_kd,
    const real_t* __restrict__ joint_max_force,
    const real_t* __restrict__ joint_limit_lower,
    const real_t* __restrict__ joint_limit_upper,
    // Per-world SoA state & controls
    real_t* __restrict__ d_pos,
    real_t* __restrict__ d_quat,
    real_t* __restrict__ d_vel,
    real_t* __restrict__ d_omega,
    const real_t* __restrict__ d_wrench_ext,
    const real_t* __restrict__ d_joint_target_pos,
    const real_t* __restrict__ d_joint_target_vel,
    // Per-world SoA warm-start & scratch workspace
    real_t* __restrict__ d_vel_pre,
    real_t* __restrict__ d_omega_pre,
    real_t* __restrict__ d_warm_joint,
    real_t* __restrict__ d_warm_contact,
    real_t* __restrict__ d_iw_inv,
    int* __restrict__ d_ct_body,
    real_t* __restrict__ d_ct_geom,
    real_t* __restrict__ d_ct_meta
) {
    uint64_t w = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (w >= n_worlds || n_bodies == 0ULL || substeps <= 0) return;

    real_t h = dt / (real_t)substeps;
    real_t cfm_ct_eff = default_cfm / h;

    for (int sub = 0; sub < substeps; ++sub) {
        // 1. Free velocity update + exact body-frame implicit midpoint gyroscopic Euler.
        for (uint64_t b = 0ULL; b < n_bodies; ++b) {
            real_t inv_m = body_inv_mass[b];
            real_t q[4];
            nk_load_quat(d_quat, n_worlds, w, b, q);
            nk_q_normalize(q);
            nk_store_quat(d_quat, n_worlds, w, b, q);

            if (inv_m <= R(0.0)) {
                real_t zero_m[9] = {R(0.0)};
                nk_store_mat3(d_iw_inv, n_worlds, w, b, zero_m);
                continue;
            }

            uint64_t b3 = b * 3ULL;
            real_t ib[3] = {body_i_body[b3], body_i_body[b3 + 1ULL], body_i_body[b3 + 2ULL]};
            real_t inv_ib[3] = {body_inv_i_body[b3], body_inv_i_body[b3 + 1ULL], body_inv_i_body[b3 + 2ULL]};
            real_t Iw[9];
            nk_world_inv_inertia(q, inv_ib, Iw);
            nk_store_mat3(d_iw_inv, n_worlds, w, b, Iw);

            real_t v[3], omg[3];
            nk_load_vec3(d_vel, n_worlds, w, b, v);
            nk_load_vec3(d_omega, n_worlds, w, b, omg);
            nk_store_vec3(d_vel_pre, n_worlds, w, b, v);
            nk_store_vec3(d_omega_pre, n_worlds, w, b, omg);

            real_t f_ext[3] = {R(0.0), R(0.0), R(0.0)};
            real_t t_ext[3] = {R(0.0), R(0.0), R(0.0)};
            if (d_wrench_ext != nullptr) {
                uint64_t wb = b * 6ULL;
                f_ext[0] = d_wrench_ext[(wb + 0ULL) * n_worlds + w];
                f_ext[1] = d_wrench_ext[(wb + 1ULL) * n_worlds + w];
                f_ext[2] = d_wrench_ext[(wb + 2ULL) * n_worlds + w];
                t_ext[0] = d_wrench_ext[(wb + 3ULL) * n_worlds + w];
                t_ext[1] = d_wrench_ext[(wb + 4ULL) * n_worlds + w];
                t_ext[2] = d_wrench_ext[(wb + 5ULL) * n_worlds + w];
            }

            real_t ld = r_exp(-r_max(body_lin_damp[b], R(0.0)) * h);
            real_t ad = r_exp(-r_max(body_ang_damp[b], R(0.0)) * h);

            v[0] = (v[0] + (gx + f_ext[0] * inv_m) * h) * ld;
            v[1] = (v[1] + (gy + f_ext[1] * inv_m) * h) * ld;
            v[2] = (v[2] + (gz + f_ext[2] * inv_m) * h) * ld;

            if (use_gyroscopic != 0) {
                real_t w0_b[3], tau_b[3], w1_b[3], w1_w[3];
                nk_q_inv_rot(q, omg, w0_b);
                nk_q_inv_rot(q, t_ext, tau_b);
                nk_solve_gyro_midpoint(ib, inv_ib, w0_b, tau_b, h, w1_b);
                nk_q_rot(q, w1_b, w1_w);
                omg[0] = w1_w[0] * ad;
                omg[1] = w1_w[1] * ad;
                omg[2] = w1_w[2] * ad;
            } else {
                real_t dw[3];
                nk_mat3_vec3(Iw, t_ext, dw);
                omg[0] = (omg[0] + dw[0] * h) * ad;
                omg[1] = (omg[1] + dw[1] * h) * ad;
                omg[2] = (omg[2] + dw[2] * h) * ad;
            }

            nk_store_vec3(d_vel, n_worlds, w, b, v);
            nk_store_vec3(d_omega, n_worlds, w, b, omg);
        }

        // 2. Analytic terrain contact generation & warm-start application.
        // Clear all contact slots first so stale slots from disabled/static/deactivated bodies never leak.
        for (uint64_t slot = 0ULL; slot < max_contacts_per_world; ++slot) {
            d_ct_body[slot * n_worlds + w] = -1;
        }
        // Read pre-gravity velocity snapshot saved before step 1 for restitution bounce.
        for (uint64_t b = 0ULL; b < n_bodies; ++b) {
            int stype = body_shape_type[b];
            if (stype < 0 || body_inv_mass[b] <= R(0.0)) continue;
            uint64_t base_slot = (uint64_t)body_ct_offset[b];
            uint64_t b3 = b * 3ULL;
            uint64_t b4 = b * 4ULL;
            real_t xb[3], qb[4], vb_pre[3], wb_pre[3];
            nk_load_vec3(d_pos, n_worlds, w, b, xb);
            nk_load_quat(d_quat, n_worlds, w, b, qb);
            nk_load_vec3(d_vel_pre, n_worlds, w, b, vb_pre);
            nk_load_vec3(d_omega_pre, n_worlds, w, b, wb_pre);

            real_t fax[3] = {body_fric_axis_local[b3], body_fric_axis_local[b3 + 1ULL], body_fric_axis_local[b3 + 2ULL]};
            real_t mu_f = r_max(body_mu_fwd[b], R(0.0));
            real_t mu_b = r_max(body_mu_bwd[b], R(0.0));
            real_t mu_l = r_max(body_mu_lat[b], R(0.0));
            real_t rest = nk_clamp(body_restitution[b], R(0.0), R(1.0));
            real_t p0 = body_shape_params[b4];
            real_t p1 = body_shape_params[b4 + 1ULL];
            real_t p2 = body_shape_params[b4 + 2ULL];

            if (stype == 0) {
                // Sphere: 1 contact on surface point xb - r * n (preserves rolling/spin lever arm).
                real_t phi, n[3];
                nk_eval_terrain(terrain_mode, ground_z, terrain_p0, terrain_p1, terrain_p2, xb, p0, &phi, n);
                real_t pt_surf[3] = {
                    xb[0] - p0 * n[0],
                    xb[1] - p0 * n[1],
                    xb[2] - p0 * n[2],
                };
                nk_emit_contact_slot(base_slot, (int)b, xb, qb, vb_pre, wb_pre, pt_surf, phi, n,
                    fax, mu_f, mu_b, mu_l, rest, spec_margin, default_erp, h, warm_scale,
                    n_worlds, w, body_inv_mass, d_iw_inv, d_vel, d_omega, d_warm_contact,
                    d_ct_body, d_ct_geom, d_ct_meta);
            } else if (stype == 2) {
                // Cylinder (r=p0, hh=p1, axis Z): up to 4 rim contacts (flat cap = 4, side/pipe = 2 independent cap queries).
                real_t phi_c, n_c[3];
                nk_eval_terrain(terrain_mode, ground_z, terrain_p0, terrain_p1, terrain_p2, xb, R(0.0), &phi_c, n_c);
                real_t z_loc[3] = {R(0.0), R(0.0), R(1.0)};
                real_t a_w[3];
                nk_q_rot(qb, z_loc, a_w);
                nk_unit3_or(a_w, R(0.0), R(0.0), R(1.0), a_w);
                real_t an = nk_dot3(a_w, n_c);
                if (r_abs(an) > R(0.99)) {
                    real_t sgn = (an >= R(0.0)) ? R(1.0) : R(-1.0);
                    real_t n_proj[3] = {-n_c[0] + an * a_w[0], -n_c[1] + an * a_w[1], -n_c[2] + an * a_w[2]};
                    real_t u1[3], u2[3];
                    if (nk_norm3(n_proj) > R(1e-8)) {
                        nk_unit3_or(n_proj, R(1.0), R(0.0), R(0.0), u1);
                        real_t c_u[3];
                        nk_cross3(a_w, u1, c_u);
                        nk_unit3_or(c_u, R(0.0), R(1.0), R(0.0), u2);
                    } else {
                        real_t dmy[3];
                        nk_orthonormal_basis(a_w, dmy, u1, u2);
                    }
                    real_t cap[3] = {
                        xb[0] - sgn * p1 * a_w[0],
                        xb[1] - sgn * p1 * a_w[1],
                        xb[2] - sgn * p1 * a_w[2],
                    };
                    real_t pts[4][3] = {
                        {cap[0] + p0 * u1[0], cap[1] + p0 * u1[1], cap[2] + p0 * u1[2]},
                        {cap[0] - p0 * u1[0], cap[1] - p0 * u1[1], cap[2] - p0 * u1[2]},
                        {cap[0] + p0 * u2[0], cap[1] + p0 * u2[1], cap[2] + p0 * u2[2]},
                        {cap[0] - p0 * u2[0], cap[1] - p0 * u2[1], cap[2] - p0 * u2[2]},
                    };
                    for (int k = 0; k < 4; ++k) {
                        real_t phi, n[3];
                        nk_eval_terrain(terrain_mode, ground_z, terrain_p0, terrain_p1, terrain_p2, pts[k], R(0.0), &phi, n);
                        nk_emit_contact_slot(base_slot + (uint64_t)k, (int)b, xb, qb, vb_pre, wb_pre, pts[k], phi, n,
                            fax, mu_f, mu_b, mu_l, rest, spec_margin, default_erp, h, warm_scale,
                            n_worlds, w, body_inv_mass, d_iw_inv, d_vel, d_omega, d_warm_contact,
                            d_ct_body, d_ct_geom, d_ct_meta);
                    }
                } else {
                    for (int k = 0; k < 2; ++k) {
                        real_t sgn = (k == 0) ? R(-1.0) : R(1.0);
                        real_t cap[3] = {
                            xb[0] + sgn * p1 * a_w[0],
                            xb[1] + sgn * p1 * a_w[1],
                            xb[2] + sgn * p1 * a_w[2],
                        };
                        real_t phi_k, n_k[3];
                        nk_eval_terrain(terrain_mode, ground_z, terrain_p0, terrain_p1, terrain_p2, cap, R(0.0), &phi_k, n_k);
                        real_t an_k = nk_dot3(a_w, n_k);
                        real_t d_perp[3] = {-n_k[0] + an_k * a_w[0], -n_k[1] + an_k * a_w[1], -n_k[2] + an_k * a_w[2]};
                        real_t rdir[3];
                        nk_unit3_or(d_perp, R(0.0), R(0.0), R(-1.0), rdir);
                        real_t pt[3] = {
                            cap[0] + p0 * rdir[0],
                            cap[1] + p0 * rdir[1],
                            cap[2] + p0 * rdir[2],
                        };
                        real_t phi, n[3];
                        nk_eval_terrain(terrain_mode, ground_z, terrain_p0, terrain_p1, terrain_p2, pt, R(0.0), &phi, n);
                        nk_emit_contact_slot(base_slot + (uint64_t)k, (int)b, xb, qb, vb_pre, wb_pre, pt, phi, n,
                            fax, mu_f, mu_b, mu_l, rest, spec_margin, default_erp, h, warm_scale,
                            n_worlds, w, body_inv_mass, d_iw_inv, d_vel, d_omega, d_warm_contact,
                            d_ct_body, d_ct_geom, d_ct_meta);
                    }
                    for (int k = 2; k < 4; ++k) {
                        uint64_t slot_inv = base_slot + (uint64_t)k;
                        d_ct_body[slot_inv * n_worlds + w] = -1;
                        d_warm_contact[(slot_inv * 3ULL + 0ULL) * n_worlds + w] = R(0.0);
                        d_warm_contact[(slot_inv * 3ULL + 1ULL) * n_worlds + w] = R(0.0);
                        d_warm_contact[(slot_inv * 3ULL + 2ULL) * n_worlds + w] = R(0.0);
                    }
                }
            } else if (stype == 3) {
                // Capsule (r=p0, hh=p1, axis Z): 2 endpoint sphere surface contacts.
                real_t z_loc[3] = {R(0.0), R(0.0), R(1.0)};
                real_t a_w[3];
                nk_q_rot(qb, z_loc, a_w);
                nk_unit3_or(a_w, R(0.0), R(0.0), R(1.0), a_w);
                for (int k = 0; k < 2; ++k) {
                    real_t sgn = (k == 0) ? R(-1.0) : R(1.0);
                    real_t pt[3] = {
                        xb[0] + sgn * p1 * a_w[0],
                        xb[1] + sgn * p1 * a_w[1],
                        xb[2] + sgn * p1 * a_w[2],
                    };
                    real_t phi, n[3];
                    nk_eval_terrain(terrain_mode, ground_z, terrain_p0, terrain_p1, terrain_p2, pt, p0, &phi, n);
                    real_t pt_surf[3] = {
                        pt[0] - p0 * n[0],
                        pt[1] - p0 * n[1],
                        pt[2] - p0 * n[2],
                    };
                    nk_emit_contact_slot(base_slot + (uint64_t)k, (int)b, xb, qb, vb_pre, wb_pre, pt_surf, phi, n,
                        fax, mu_f, mu_b, mu_l, rest, spec_margin, default_erp, h, warm_scale,
                        n_worlds, w, body_inv_mass, d_iw_inv, d_vel, d_omega, d_warm_contact,
                        d_ct_body, d_ct_geom, d_ct_meta);
                }
            } else if (stype == 1) {
                // Box (hx=p0, hy=p1, hz=p2): stable corner-indexed slots (ci = 0..8) for exact warm-start persistence.
                for (int ci = 0; ci < 8; ++ci) {
                    real_t loc[3] = {
                        (ci & 1) ? p0 : -p0,
                        (ci & 2) ? p1 : -p1,
                        (ci & 4) ? p2 : -p2,
                    };
                    real_t off[3];
                    nk_q_rot(qb, loc, off);
                    real_t pt[3] = {xb[0] + off[0], xb[1] + off[1], xb[2] + off[2]};
                    real_t phi, n[3];
                    nk_eval_terrain(terrain_mode, ground_z, terrain_p0, terrain_p1, terrain_p2, pt, R(0.0), &phi, n);
                    nk_emit_contact_slot(base_slot + (uint64_t)ci, (int)b, xb, qb, vb_pre, wb_pre, pt, phi, n,
                        fax, mu_f, mu_b, mu_l, rest, spec_margin, default_erp, h, warm_scale,
                        n_worlds, w, body_inv_mass, d_iw_inv, d_vel, d_omega, d_warm_contact,
                        d_ct_body, d_ct_geom, d_ct_meta);
                }
            }
        }

        // 3. Warm-start bilateral joints.
        for (uint64_t j = 0ULL; j < n_joints; ++j) {
            nk_process_joint(
                j, true, warm_scale, h, default_erp, default_cfm, n_worlds, w,
                joint_kind, joint_body_a, joint_body_b, joint_anchor_a, joint_anchor_b,
                joint_axis_a, joint_axis_b, joint_rot_a, joint_rot_b,
                joint_erp, joint_cfm, joint_kp, joint_kd, joint_max_force,
                joint_limit_lower, joint_limit_upper,
                d_joint_target_pos, d_joint_target_vel,
                body_inv_mass, d_pos, d_quat, d_iw_inv, d_vel, d_omega, d_warm_joint
            );
        }

        // 4. Projected Gauss-Seidel sweeps over bilateral joints + asymmetric ratchet contacts.
        for (int it = 0; it < pgs_iters; ++it) {
            for (uint64_t j = 0ULL; j < n_joints; ++j) {
                nk_process_joint(
                    j, false, warm_scale, h, default_erp, default_cfm, n_worlds, w,
                    joint_kind, joint_body_a, joint_body_b, joint_anchor_a, joint_anchor_b,
                    joint_axis_a, joint_axis_b, joint_rot_a, joint_rot_b,
                    joint_erp, joint_cfm, joint_kp, joint_kd, joint_max_force,
                    joint_limit_lower, joint_limit_upper,
                    d_joint_target_pos, d_joint_target_vel,
                    body_inv_mass, d_pos, d_quat, d_iw_inv, d_vel, d_omega, d_warm_joint
                );
            }

            for (uint64_t slot = 0ULL; slot < max_contacts_per_world; ++slot) {
                int b = d_ct_body[slot * n_worlds + w];
                if (b < 0) continue;
                real_t inv_m = body_inv_mass[b];
                if (inv_m <= R(0.0)) continue;

                uint64_t g_base = slot * 12ULL;
                uint64_t m_base = slot * 4ULL;
                real_t r[3], n[3], t1[3], t2[3];
                #pragma unroll
                for (int d = 0; d < 3; ++d) {
                    r[d] = d_ct_geom[(g_base + 0ULL + (uint64_t)d) * n_worlds + w];
                    n[d] = d_ct_geom[(g_base + 3ULL + (uint64_t)d) * n_worlds + w];
                    t1[d] = d_ct_geom[(g_base + 6ULL + (uint64_t)d) * n_worlds + w];
                    t2[d] = d_ct_geom[(g_base + 9ULL + (uint64_t)d) * n_worlds + w];
                }
                real_t bias_n = d_ct_meta[(m_base + 0ULL) * n_worlds + w];
                real_t mu_fwd = d_ct_meta[(m_base + 1ULL) * n_worlds + w];
                real_t mu_bwd = d_ct_meta[(m_base + 2ULL) * n_worlds + w];
                real_t mu_lat = d_ct_meta[(m_base + 3ULL) * n_worlds + w];

                real_t v[3], omg[3], Iw[9];
                nk_load_vec3(d_vel, n_worlds, w, (uint64_t)b, v);
                nk_load_vec3(d_omega, n_worlds, w, (uint64_t)b, omg);
                nk_load_mat3(d_iw_inv, n_worlds, w, (uint64_t)b, Iw);

                uint64_t ws0 = (slot * 3ULL + 0ULL) * n_worlds + w;
                uint64_t ws1 = (slot * 3ULL + 1ULL) * n_worlds + w;
                uint64_t ws2 = (slot * 3ULL + 2ULL) * n_worlds + w;
                real_t lam_n = d_warm_contact[ws0];
                real_t lam_t1 = d_warm_contact[ws1];
                real_t lam_t2 = d_warm_contact[ws2];

                // Unilateral normal row: J_n v+ >= bias_n, lam_n >= 0.
                real_t wxr[3], rxn[3];
                nk_cross3(omg, r, wxr);
                nk_cross3(r, n, rxn);
                real_t vc[3] = {v[0] + wxr[0], v[1] + wxr[1], v[2] + wxr[2]};
                real_t vn = nk_dot3(n, vc);
                real_t w_n = inv_m + nk_quad3_vec(rxn, Iw) + cfm_ct_eff;
                if (r_isfinite(w_n) && w_n > NK_EPS_W) {
                    real_t dln = -((vn - bias_n) + cfm_ct_eff * lam_n) / w_n;
                    real_t ln_new = r_max(lam_n + dln, R(0.0));
                    real_t delta_n = ln_new - lam_n;
                    if (delta_n != R(0.0) && r_isfinite(delta_n)) {
                        lam_n = ln_new;
                        real_t lm = delta_n * inv_m;
                        v[0] += lm * n[0];
                        v[1] += lm * n[1];
                        v[2] += lm * n[2];
                        real_t dw[3];
                        nk_mat3_vec3(Iw, rxn, dw);
                        omg[0] += delta_n * dw[0];
                        omg[1] += delta_n * dw[1];
                        omg[2] += delta_n * dw[2];
                    }
                }

                // Asymmetric ratchet elliptic Coulomb friction (lam_t1 <= 0 resists +t1 forward slip).
                if (lam_n > R(0.0) && (mu_fwd > R(0.0) || mu_bwd > R(0.0) || mu_lat > R(0.0))) {
                    nk_cross3(omg, r, wxr);
                    vc[0] = v[0] + wxr[0];
                    vc[1] = v[1] + wxr[1];
                    vc[2] = v[2] + wxr[2];
                    real_t vt1 = nk_dot3(t1, vc);
                    real_t vt2 = nk_dot3(t2, vc);
                    real_t rxt1[3], rxt2[3];
                    nk_cross3(r, t1, rxt1);
                    nk_cross3(r, t2, rxt2);
                    real_t w_t1 = inv_m + nk_quad3_vec(rxt1, Iw) + cfm_ct_eff;
                    real_t w_t2 = inv_m + nk_quad3_vec(rxt2, Iw) + cfm_ct_eff;
                    if (r_isfinite(w_t1) && w_t1 > NK_EPS_W && r_isfinite(w_t2) && w_t2 > NK_EPS_W) {
                        real_t c1 = lam_t1 - (vt1 + cfm_ct_eff * lam_t1) / w_t1;
                        real_t c2 = lam_t2 - (vt2 + cfm_ct_eff * lam_t2) / w_t2;
                        real_t r1 = ((c1 <= R(0.0)) ? mu_fwd : mu_bwd) * lam_n;
                        real_t r2 = mu_lat * lam_n;
                        real_t new_t1 = R(0.0), new_t2 = R(0.0);
                        nk_project_elliptic_disk(c1, c2, r1, r2, &new_t1, &new_t2);
                        real_t dt1 = new_t1 - lam_t1;
                        real_t dt2 = new_t2 - lam_t2;
                        if (r_isfinite(dt1) && r_isfinite(dt2) && (dt1 != R(0.0) || dt2 != R(0.0))) {
                            lam_t1 = new_t1;
                            lam_t2 = new_t2;
                            real_t jt[3] = {
                                dt1 * t1[0] + dt2 * t2[0],
                                dt1 * t1[1] + dt2 * t2[1],
                                dt1 * t1[2] + dt2 * t2[2],
                            };
                            v[0] += jt[0] * inv_m;
                            v[1] += jt[1] * inv_m;
                            v[2] += jt[2] * inv_m;
                            real_t r_x_jt[3], dw[3];
                            nk_cross3(r, jt, r_x_jt);
                            nk_mat3_vec3(Iw, r_x_jt, dw);
                            omg[0] += dw[0];
                            omg[1] += dw[1];
                            omg[2] += dw[2];
                        }
                    }
                } else {
                    if (lam_t1 != R(0.0) || lam_t2 != R(0.0)) {
                        real_t jt_undo[3] = {
                            -lam_t1 * t1[0] - lam_t2 * t2[0],
                            -lam_t1 * t1[1] - lam_t2 * t2[1],
                            -lam_t1 * t1[2] - lam_t2 * t2[2],
                        };
                        v[0] += jt_undo[0] * inv_m;
                        v[1] += jt_undo[1] * inv_m;
                        v[2] += jt_undo[2] * inv_m;
                        real_t r_x_ju[3], dw[3];
                        nk_cross3(r, jt_undo, r_x_ju);
                        nk_mat3_vec3(Iw, r_x_ju, dw);
                        omg[0] += dw[0];
                        omg[1] += dw[1];
                        omg[2] += dw[2];
                        lam_t1 = R(0.0);
                        lam_t2 = R(0.0);
                    }
                }

                d_warm_contact[ws0] = lam_n;
                d_warm_contact[ws1] = lam_t1;
                d_warm_contact[ws2] = lam_t2;
                nk_store_vec3(d_vel, n_worlds, w, (uint64_t)b, v);
                nk_store_vec3(d_omega, n_worlds, w, (uint64_t)b, omg);
            }
        }

        // 5. Integrate SE(3) poses: x += h*v, q = unit(exp(h*w)*q).
        for (uint64_t b = 0ULL; b < n_bodies; ++b) {
            if (body_inv_mass[b] <= R(0.0)) continue;
            real_t x[3], q[4], v[3], omg[3], q_new[4];
            nk_load_vec3(d_pos, n_worlds, w, b, x);
            nk_load_quat(d_quat, n_worlds, w, b, q);
            nk_load_vec3(d_vel, n_worlds, w, b, v);
            nk_load_vec3(d_omega, n_worlds, w, b, omg);
            x[0] += h * v[0];
            x[1] += h * v[1];
            x[2] += h * v[2];
            nk_q_exp_step(omg, h, q, q_new);
            nk_store_vec3(d_pos, n_worlds, w, b, x);
            nk_store_quat(d_quat, n_worlds, w, b, q_new);
        }
    }
}

} // extern "C"
