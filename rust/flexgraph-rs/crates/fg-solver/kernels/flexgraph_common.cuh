// Universal FlexGraph NVRTC CUDA Device Math, Beam, Contact, Joint & Linear Algebra Library.
// Concatenated ahead of topology-specialized FlexGraph kernels compiled via NvrtcModule.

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
#define r_exp(x) exp(x)
#define r_pow(a, b) pow(a, b)
#define r_tanh(x) tanh(x)
#define r_hypot(a, b) hypot(a, b)
#define r_abs(x) fabs(x)
#define r_max(a, b) fmax(a, b)
#define r_min(a, b) fmin(a, b)
#define r_log1p(x) log1p(x)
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
#define r_atan2(y, x) atan2f(y, x)
#define r_exp(x) expf(x)
#define r_pow(a, b) powf(a, b)
#define r_tanh(x) tanhf(x)
#define r_hypot(a, b) hypotf(a, b)
#define r_abs(x) fabsf(x)
#define r_max(a, b) fmaxf(a, b)
#define r_min(a, b) fminf(a, b)
#define r_log1p(x) log1pf(x)
#define r_isfinite(x) isfinite(x)
#define EPS_NORM 1e-12f
#define EPS_SAFE 1e-9f
#define EPS_PIVOT 1e-18f
#endif

__device__ __forceinline__ real_t r_clamp(real_t x, real_t lo, real_t hi) {
    return r_min(r_max(x, lo), hi);
}

__device__ __forceinline__ real_t r_sign(real_t x) {
    return (x > R(0.0)) ? R(1.0) : ((x < R(0.0)) ? R(-1.0) : R(0.0));
}

// ---------------------------------------------------------------------------
// 3D Vector & SO(3)/SE(3) Quaternion Primitives (Exact match to flexgraph/math3d.py)
// ---------------------------------------------------------------------------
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
    real_t n = norm3(a);
    real_t inv = R(1.0) / r_max(n, EPS_NORM);
    out[0] = a[0] * inv; out[1] = a[1] * inv; out[2] = a[2] * inv;
}

__device__ __forceinline__ void unit4(const real_t a[4], real_t out[4]) {
    real_t n = r_sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3]);
    real_t inv = R(1.0) / r_max(n, EPS_NORM);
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

__device__ __forceinline__ void qlog(const real_t q_in[4], real_t out[3]) {
    real_t s = (q_in[3] < R(0.0)) ? R(-1.0) : R(1.0);
    real_t x = s * q_in[0], y = s * q_in[1], z = s * q_in[2], w = s * q_in[3];
    real_t n = r_sqrt(x * x + y * y + z * z);
    real_t scale = (R(2.0) * r_atan2(n, w)) / r_max(n, EPS_NORM);
    out[0] = x * scale; out[1] = y * scale; out[2] = z * scale;
}

__device__ __forceinline__ void qexp_step(const real_t q[4], const real_t ang_vel[3], real_t dt, real_t out[4]) {
    real_t ox = R(0.5) * dt * ang_vel[0];
    real_t oy = R(0.5) * dt * ang_vel[1];
    real_t oz = R(0.5) * dt * ang_vel[2];
    real_t t2 = ox * ox + oy * oy + oz * oz;
    real_t th = r_sqrt(t2);
    real_t sc = (th < R(1e-6))
                    ? (R(1.0) - t2 * (R(1.0) / R(6.0)) + t2 * t2 * (R(1.0) / R(120.0)))
                    : (r_sin(th) / th);
    real_t eq[4] = {ox * sc, oy * sc, oz * sc, r_cos(th)};
    real_t qn[4];
    qmul(eq, q, qn);
    unit4(qn, out);
}

__device__ __forceinline__ void align_quat_to_tangent(const real_t q[4], const real_t t[3], real_t out[4]) {
    real_t ex[3] = {R(1.0), R(0.0), R(0.0)};
    real_t a[3];
    qrot(q, ex, a);
    real_t c = dot3(a, t);
    real_t cr[3];
    cross3(a, t, cr);
    real_t r_raw[4] = {cr[0], cr[1], cr[2], R(1.0) + c};
    real_t r[4];
    unit4(r_raw, r);
    qmul(r, q, out);
}

__device__ __noinline__ void midpoint_frame(
    const real_t p0[3], const real_t p3[3],
    const real_t q0[4], const real_t q1[4],
    real_t L, real_t center[3], real_t r_out[4]
) {
    real_t ex[3] = {R(1.0), R(0.0), R(0.0)};
    real_t t0[3], t1[3];
    qrot(q0, ex, t0);
    qrot(q1, ex, t1);
    real_t L3 = L * (R(1.0) / R(3.0));
    real_t p1[3] = {p0[0] + L3 * t0[0], p0[1] + L3 * t0[1], p0[2] + L3 * t0[2]};
    real_t p2[3] = {p3[0] - L3 * t1[0], p3[1] - L3 * t1[1], p3[2] - L3 * t1[2]};
    real_t c_vec[3] = {
        (p0[0] + R(3.0) * p1[0] + R(3.0) * p2[0] + p3[0]) * R(0.125),
        (p0[1] + R(3.0) * p1[1] + R(3.0) * p2[1] + p3[1]) * R(0.125),
        (p0[2] + R(3.0) * p1[2] + R(3.0) * p2[2] + p3[2]) * R(0.125),
    };
    real_t td[3] = {
        R(-0.75) * p0[0] - R(0.75) * p1[0] + R(0.75) * p2[0] + R(0.75) * p3[0],
        R(-0.75) * p0[1] - R(0.75) * p1[1] + R(0.75) * p2[1] + R(0.75) * p3[1],
        R(-0.75) * p0[2] - R(0.75) * p1[2] + R(0.75) * p2[2] + R(0.75) * p3[2],
    };
    real_t t_dir[3];
    unit3(td, t_dir);
    real_t r0[4], r1[4];
    align_quat_to_tangent(q0, t_dir, r0);
    align_quat_to_tangent(q1, t_dir, r1);
    if (r0[0] * r1[0] + r0[1] * r1[1] + r0[2] * r1[2] + r0[3] * r1[3] < R(0.0)) {
        r1[0] = -r1[0]; r1[1] = -r1[1]; r1[2] = -r1[2]; r1[3] = -r1[3];
    }
    real_t rsum[4] = {r0[0] + r1[0], r0[1] + r1[1], r0[2] + r1[2], r0[3] + r1[3]};
    real_t ru[4], r_res[4];
    unit4(rsum, ru);
    align_quat_to_tangent(ru, t_dir, r_res);

    real_t d10[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
    real_t d21[3] = {p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]};
    real_t d30[3] = {p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]};
    bool compressed = (dot3(d10, d21) < R(0.0)) && (norm3(d30) < R(0.4) * L);
    if (compressed) {
        center[0] = R(0.5) * (p0[0] + p3[0]);
        center[1] = R(0.5) * (p0[1] + p3[1]);
        center[2] = R(0.5) * (p0[2] + p3[2]);
        r_out[0] = q0[0]; r_out[1] = q0[1]; r_out[2] = q0[2]; r_out[3] = q0[3];
    } else {
        center[0] = c_vec[0]; center[1] = c_vec[1]; center[2] = c_vec[2];
        r_out[0] = r_res[0]; r_out[1] = r_res[1]; r_out[2] = r_res[2]; r_out[3] = r_res[3];
    }
}

// ---------------------------------------------------------------------------
// Packed Lower-Triangular SPD Cholesky Solvers (6x6, 12x12, and Strided N x N)
// ---------------------------------------------------------------------------
__device__ __forceinline__ int tri_idx(int i, int j) {
    return ((i * (i + 1)) >> 1) + j;
}

__device__ __noinline__ bool chol6_factor(const real_t A[36], real_t L[21]) {
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        int ri = (i * (i + 1)) >> 1;
        for (int j = 0; j < i; ++j) {
            int rj = (j * (j + 1)) >> 1;
            real_t sum = R(0.5) * (A[i * 6 + j] + A[j * 6 + i]);
            for (int k = 0; k < j; ++k) {
                sum -= L[ri + k] * L[rj + k];
            }
            L[ri + j] = sum / L[rj + j];
        }
        real_t d = A[i * 6 + i];
        for (int k = 0; k < i; ++k) {
            real_t v = L[ri + k];
            d -= v * v;
        }
        if (!(d > EPS_PIVOT) || !r_isfinite(d)) {
            return false;
        }
        L[ri + i] = r_sqrt(d);
    }
    return true;
}

__device__ __forceinline__ void chol6_solve_vec(const real_t L[21], const real_t b[6], real_t x[6]) {
    real_t y[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        int ri = (i * (i + 1)) >> 1;
        real_t sum = b[i];
        for (int k = 0; k < i; ++k) sum -= L[ri + k] * y[k];
        y[i] = sum / L[ri + i];
    }
    #pragma unroll
    for (int i = 5; i >= 0; --i) {
        real_t sum = y[i];
        for (int k = i + 1; k < 6; ++k) sum -= L[((k * (k + 1)) >> 1) + i] * x[k];
        x[i] = sum / L[((i * (i + 1)) >> 1) + i];
    }
}

__device__ __noinline__ void chol6_solve_mat6(const real_t L[21], const real_t B[36], real_t X[36]) {
    for (int col = 0; col < 6; ++col) {
        real_t b[6], x[6];
        #pragma unroll
        for (int r = 0; r < 6; ++r) b[r] = B[r * 6 + col];
        chol6_solve_vec(L, b, x);
        #pragma unroll
        for (int r = 0; r < 6; ++r) X[r * 6 + col] = x[r];
    }
}

__device__ __noinline__ void chol6_solve_mat6_trans(const real_t L[21], const real_t Bt[36], real_t X[36]) {
    // Solves L L^T X = Bt^T
    for (int col = 0; col < 6; ++col) {
        real_t b[6], x[6];
        #pragma unroll
        for (int r = 0; r < 6; ++r) b[r] = Bt[col * 6 + r];
        chol6_solve_vec(L, b, x);
        #pragma unroll
        for (int r = 0; r < 6; ++r) X[r * 6 + col] = x[r];
    }
}

__device__ __noinline__ bool chol_packed_solve_strided(
    int N, real_t* S, real_t* rhs, int stride
) {
    for (int i = 0; i < N; ++i) {
        int ri = (i * (i + 1)) >> 1;
        for (int j = 0; j < i; ++j) {
            int rj = (j * (j + 1)) >> 1;
            real_t sum = S[(ri + j) * stride];
            for (int k = 0; k < j; ++k) {
                sum -= S[(ri + k) * stride] * S[(rj + k) * stride];
            }
            S[(ri + j) * stride] = sum / S[(rj + j) * stride];
        }
        real_t d = S[(ri + i) * stride];
        for (int k = 0; k < i; ++k) {
            real_t v = S[(ri + k) * stride];
            d -= v * v;
        }
        if (!(d > EPS_PIVOT) || !r_isfinite(d)) {
            return false;
        }
        S[(ri + i) * stride] = r_sqrt(d);
    }
    for (int i = 0; i < N; ++i) {
        int ri = (i * (i + 1)) >> 1;
        real_t sum = rhs[i * stride];
        for (int k = 0; k < i; ++k) sum -= S[(ri + k) * stride] * rhs[k * stride];
        rhs[i * stride] = sum / S[(ri + i) * stride];
    }
    for (int i = N - 1; i >= 0; --i) {
        real_t sum = rhs[i * stride];
        for (int k = i + 1; k < N; ++k) {
            sum -= S[(((k * (k + 1)) >> 1) + i) * stride] * rhs[k * stride];
        }
        rhs[i * stride] = sum / S[(((i * (i + 1)) >> 1) + i) * stride];
    }
    return true;
}

__device__ __forceinline__ void scatter_sym6_to_packed(
    real_t* S, int stride, int row_off, const real_t B[36]
) {
    for (int r = 0; r < 6; ++r) {
        int gi = row_off + r;
        int ri = (gi * (gi + 1)) >> 1;
        for (int c = 0; c <= r; ++c) {
            int gj = row_off + c;
            S[(ri + gj) * stride] += R(0.5) * (B[r * 6 + c] + B[c * 6 + r]);
        }
    }
}

__device__ __forceinline__ void scatter_off6_to_packed(
    real_t* S, int stride, int row_a, int row_b, const real_t Kab[36]
) {
    // Accumulates Kab into block (row_a, row_b) and Kab^T into (row_b, row_a) in lower triangle
    if (row_a > row_b) {
        for (int r = 0; r < 6; ++r) {
            int gi = row_a + r;
            int ri = (gi * (gi + 1)) >> 1;
            for (int c = 0; c < 6; ++c) {
                S[(ri + row_b + c) * stride] += Kab[r * 6 + c];
            }
        }
    } else if (row_b > row_a) {
        for (int r = 0; r < 6; ++r) {
            int gi = row_b + r;
            int ri = (gi * (gi + 1)) >> 1;
            for (int c = 0; c < 6; ++c) {
                S[(ri + row_a + c) * stride] += Kab[c * 6 + r];
            }
        }
    } else {
        for (int r = 0; r < 6; ++r) {
            int gi = row_a + r;
            int ri = (gi * (gi + 1)) >> 1;
            for (int c = 0; c <= r; ++c) {
                S[(ri + row_a + c) * stride] += Kab[r * 6 + c] + Kab[c * 6 + r];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Sparse 26-Entry Corotational Beam Element Assembly (Exact T^T A_loc T)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void matvec26(const real_t m[26], const real_t x[12], real_t y[12]) {
    y[0]  = m[0] * x[0]  + m[6] * x[6];
    y[1]  = m[1] * x[1]  + m[18] * x[5] + m[7] * x[7]  + m[20] * x[11];
    y[2]  = m[2] * x[2]  + m[19] * x[4] + m[8] * x[8]  + m[21] * x[10];
    y[3]  = m[3] * x[3]  + m[9] * x[9];
    y[4]  = m[19] * x[2] + m[4] * x[4]  + m[23] * x[8] + m[10] * x[10];
    y[5]  = m[18] * x[1] + m[5] * x[5]  + m[22] * x[7] + m[11] * x[11];
    y[6]  = m[6] * x[0]  + m[12] * x[6];
    y[7]  = m[7] * x[1]  + m[22] * x[5] + m[13] * x[7] + m[24] * x[11];
    y[8]  = m[8] * x[2]  + m[23] * x[4] + m[14] * x[8] + m[25] * x[10];
    y[9]  = m[9] * x[3]  + m[15] * x[9];
    y[10] = m[21] * x[2] + m[10] * x[4] + m[25] * x[8] + m[16] * x[10];
    y[11] = m[20] * x[1] + m[11] * x[5] + m[24] * x[7] + m[17] * x[11];
}

__device__ __forceinline__ void rot_diag3(
    const real_t Rm[9], real_t d0, real_t d1, real_t d2, real_t out[9]
) {
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        real_t r0 = Rm[i * 3 + 0], r1 = Rm[i * 3 + 1], r2 = Rm[i * 3 + 2];
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            out[i * 3 + j] = d0 * r0 * Rm[j * 3 + 0] + d1 * r1 * Rm[j * 3 + 1] + d2 * r2 * Rm[j * 3 + 2];
        }
    }
}

__device__ __forceinline__ void rot_pr2(
    const real_t Rm[9], real_t v12, real_t v21, real_t out[9]
) {
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        real_t r1 = Rm[i * 3 + 1], r2 = Rm[i * 3 + 2];
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            out[i * 3 + j] = v12 * r1 * Rm[j * 3 + 2] + v21 * r2 * Rm[j * 3 + 1];
        }
    }
}

__device__ __forceinline__ void apply_clamp_congruence_6x6(
    real_t B[36], const real_t oL[3], bool has_oL, const real_t oR[3], bool has_oR
) {
    if (has_oL) {
        for (int c = 0; c < 3; ++c) {
            real_t col_pp[3] = {B[0 * 6 + c], B[1 * 6 + c], B[2 * 6 + c]};
            real_t col_pr[3] = {B[0 * 6 + 3 + c], B[1 * 6 + 3 + c], B[2 * 6 + 3 + c]};
            real_t cp[3], cr[3];
            cross3(oL, col_pp, cp);
            cross3(oL, col_pr, cr);
            B[3 * 6 + c] += cp[0]; B[4 * 6 + c] += cp[1]; B[5 * 6 + c] += cp[2];
            B[3 * 6 + 3 + c] += cr[0]; B[4 * 6 + 3 + c] += cr[1]; B[5 * 6 + 3 + c] += cr[2];
        }
    }
    if (has_oR) {
        for (int r = 0; r < 3; ++r) {
            real_t row_pp[3] = {B[r * 6 + 0], B[r * 6 + 1], B[r * 6 + 2]};
            real_t row_rp[3] = {B[(3 + r) * 6 + 0], B[(3 + r) * 6 + 1], B[(3 + r) * 6 + 2]};
            real_t cp[3], cr[3];
            cross3(oR, row_pp, cp);
            cross3(oR, row_rp, cr);
            B[r * 6 + 3] += cp[0]; B[r * 6 + 4] += cp[1]; B[r * 6 + 5] += cp[2];
            B[(3 + r) * 6 + 3] += cr[0]; B[(3 + r) * 6 + 4] += cr[1]; B[(3 + r) * 6 + 5] += cr[2];
        }
    }
}

__device__ __forceinline__ void pack_4x3_into_6(
    const real_t b_pp[9], const real_t b_pr[9], const real_t b_rp[9], const real_t b_rr[9], real_t B[36]
) {
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            B[r * 6 + c] = b_pp[r * 3 + c];
            B[r * 6 + 3 + c] = b_pr[r * 3 + c];
            B[(3 + r) * 6 + c] = b_rp[r * 3 + c];
            B[(3 + r) * 6 + 3 + c] = b_rr[r * 3 + c];
        }
    }
}

__device__ __noinline__ void beam_elem_eval_26(
    const real_t x0[7], const real_t x1[7],
    const real_t v0[6], const real_t v1[6],
    const real_t grav[3],
    const real_t ca[7], bool has_ca,
    const real_t cb[7], bool has_cb,
    real_t L,
    const real_t u_rest[12],
    const real_t K26[26], const real_t M26[26], const real_t A26[26],
    real_t h,
    real_t baked_dt,
    real_t e_scale,
    real_t rayleigh_alpha,
    real_t rayleigh_beta,
    real_t rhs0_out[6], real_t rhs1_out[6],
    real_t A00[36], real_t A01[36], real_t A11[36]
) {
    real_t q0_c[4], q1_c[4], o0[3] = {R(0.0), R(0.0), R(0.0)}, o1[3] = {R(0.0), R(0.0), R(0.0)};
    if (has_ca) {
        qmul(x0 + 3, ca + 3, q0_c);
        qrot(x0 + 3, ca, o0);
    } else {
        q0_c[0] = x0[3]; q0_c[1] = x0[4]; q0_c[2] = x0[5]; q0_c[3] = x0[6];
    }
    if (has_cb) {
        qmul(x1 + 3, cb + 3, q1_c);
        qrot(x1 + 3, cb, o1);
    } else {
        q1_c[0] = x1[3]; q1_c[1] = x1[4]; q1_c[2] = x1[5]; q1_c[3] = x1[6];
    }
    real_t p0[3] = {x0[0] + o0[0], x0[1] + o0[1], x0[2] + o0[2]};
    real_t p1[3] = {x1[0] + o1[0], x1[1] + o1[1], x1[2] + o1[2]};

    real_t center[3], r_mid[4];
    midpoint_frame(p0, p1, q0_c, q1_c, L, center, r_mid);
    real_t inv_r[4];
    qconj(r_mid, inv_r);
    real_t Rm[9];
    qto_mat(r_mid, Rm);

    real_t dp0[3] = {p0[0] - center[0], p0[1] - center[1], p0[2] - center[2]};
    real_t dp1[3] = {p1[0] - center[0], p1[1] - center[1], p1[2] - center[2]};
    real_t qr0[4], qr1[4];
    qmul(inv_r, q0_c, qr0);
    qmul(inv_r, q1_c, qr1);

    real_t u[12];
    qrot(inv_r, dp0, u + 0);
    qlog(qr0, u + 3);
    qrot(inv_r, dp1, u + 6);
    qlog(qr1, u + 9);

    real_t du[12];
    #pragma unroll
    for (int k = 0; k < 12; ++k) du[k] = u[k] - u_rest[k];

    // v_loc = T @ (v + h*g)
    real_t vg0_lin[3] = {v0[0] + h * grav[0], v0[1] + h * grav[1], v0[2] + h * grav[2]};
    real_t vg1_lin[3] = {v1[0] + h * grav[0], v1[1] + h * grav[1], v1[2] + h * grav[2]};
    if (has_ca) {
        real_t c0[3]; cross3(o0, v0 + 3, c0);
        vg0_lin[0] -= c0[0]; vg0_lin[1] -= c0[1]; vg0_lin[2] -= c0[2];
    }
    if (has_cb) {
        real_t c1[3]; cross3(o1, v1 + 3, c1);
        vg1_lin[0] -= c1[0]; vg1_lin[1] -= c1[1]; vg1_lin[2] -= c1[2];
    }
    real_t v_loc[12];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        v_loc[0 + i] = Rm[0 * 3 + i] * vg0_lin[0] + Rm[1 * 3 + i] * vg0_lin[1] + Rm[2 * 3 + i] * vg0_lin[2];
        v_loc[3 + i] = Rm[0 * 3 + i] * v0[3]      + Rm[1 * 3 + i] * v0[4]      + Rm[2 * 3 + i] * v0[5];
        v_loc[6 + i] = Rm[0 * 3 + i] * vg1_lin[0] + Rm[1 * 3 + i] * vg1_lin[1] + Rm[2 * 3 + i] * vg1_lin[2];
        v_loc[9 + i] = Rm[0 * 3 + i] * v1[3]      + Rm[1 * 3 + i] * v1[4]      + Rm[2 * 3 + i] * v1[5];
    }

    real_t mv[12], ku[12], f_loc[12];
    matvec26(M26, v_loc, mv);
    matvec26(K26, du, ku);
    #pragma unroll
    for (int k = 0; k < 12; ++k) f_loc[k] = mv[k] - h * (e_scale * ku[k]);

    // rhs = T^T @ f_loc
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        rhs0_out[0 + i] = Rm[i * 3 + 0] * f_loc[0] + Rm[i * 3 + 1] * f_loc[1] + Rm[i * 3 + 2] * f_loc[2];
        rhs0_out[3 + i] = Rm[i * 3 + 0] * f_loc[3] + Rm[i * 3 + 1] * f_loc[4] + Rm[i * 3 + 2] * f_loc[5];
        rhs1_out[0 + i] = Rm[i * 3 + 0] * f_loc[6] + Rm[i * 3 + 1] * f_loc[7] + Rm[i * 3 + 2] * f_loc[8];
        rhs1_out[3 + i] = Rm[i * 3 + 0] * f_loc[9] + Rm[i * 3 + 1] * f_loc[10] + Rm[i * 3 + 2] * f_loc[11];
    }
    if (has_ca) {
        real_t t0[3]; cross3(o0, rhs0_out, t0);
        rhs0_out[3] += t0[0]; rhs0_out[4] += t0[1]; rhs0_out[5] += t0[2];
    }
    if (has_cb) {
        real_t t1[3]; cross3(o1, rhs1_out, t1);
        rhs1_out[3] += t1[0]; rhs1_out[4] += t1[1]; rhs1_out[5] += t1[2];
    }

    // World A00, A01, A11 = T^T A_loc T via exact 3x3 sparse congruence
    real_t A_eff_buf[26];
    const real_t* Ap = A26;
    if (e_scale != R(1.0) || r_abs(h - baked_dt) > R(1e-15)) {
        real_t cM = R(1.0) + h * rayleigh_alpha;
        real_t cK = (h * rayleigh_beta + h * h) * e_scale;
        for (int k = 0; k < 26; ++k) A_eff_buf[k] = cM * M26[k] + cK * K26[k];
        Ap = A_eff_buf;
    }
    real_t b_pp[9], b_pr[9], b_rp[9], b_rr[9];

    rot_diag3(Rm, Ap[0], Ap[1], Ap[2], b_pp);
    rot_pr2(Rm, Ap[18], Ap[19], b_pr);
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) b_rp[r * 3 + c] = b_pr[c * 3 + r];
    rot_diag3(Rm, Ap[3], Ap[4], Ap[5], b_rr);
    pack_4x3_into_6(b_pp, b_pr, b_rp, b_rr, A00);
    if (has_ca) apply_clamp_congruence_6x6(A00, o0, true, o0, true);

    rot_diag3(Rm, Ap[6], Ap[7], Ap[8], b_pp);
    rot_pr2(Rm, Ap[20], Ap[21], b_pr);
    rot_pr2(Rm, Ap[23], Ap[22], b_rp);
    rot_diag3(Rm, Ap[9], Ap[10], Ap[11], b_rr);
    pack_4x3_into_6(b_pp, b_pr, b_rp, b_rr, A01);
    if (has_ca || has_cb) apply_clamp_congruence_6x6(A01, o0, has_ca, o1, has_cb);

    rot_diag3(Rm, Ap[12], Ap[13], Ap[14], b_pp);
    rot_pr2(Rm, Ap[24], Ap[25], b_pr);
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) b_rp[r * 3 + c] = b_pr[c * 3 + r];
    rot_diag3(Rm, Ap[15], Ap[16], Ap[17], b_rr);
    pack_4x3_into_6(b_pp, b_pr, b_rp, b_rr, A11);
    if (has_cb) apply_clamp_congruence_6x6(A11, o1, true, o1, true);
}

// Backward-compatible 24-argument overload (when baked_dt == h)
__device__ __forceinline__ void beam_elem_eval_26(
    const real_t x0[7], const real_t x1[7],
    const real_t v0[6], const real_t v1[6],
    const real_t grav[3],
    const real_t ca[7], bool has_ca,
    const real_t cb[7], bool has_cb,
    real_t L,
    const real_t u_rest[12],
    const real_t K26[26], const real_t M26[26], const real_t A26[26],
    real_t h,
    real_t e_scale,
    real_t rayleigh_alpha,
    real_t rayleigh_beta,
    real_t rhs0_out[6], real_t rhs1_out[6],
    real_t A00[36], real_t A01[36], real_t A11[36]
) {
    beam_elem_eval_26(
        x0, x1, v0, v1, grav, ca, has_ca, cb, has_cb, L, u_rest,
        K26, M26, A26, h, h, e_scale, rayleigh_alpha, rayleigh_beta,
        rhs0_out, rhs1_out, A00, A01, A11
    );
}

// ---------------------------------------------------------------------------
// Exact SE(3) Beam Strain Jacobian, K_geo, and SPD Projection Helpers
// ---------------------------------------------------------------------------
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

__device__ __forceinline__ void skew3_scaled(const real_t v[3], real_t s, real_t out[9]) {
    real_t x = s * v[0], y = s * v[1], z = s * v[2];
    out[0] = R(0.0); out[1] = -z;     out[2] = y;
    out[3] = z;      out[4] = R(0.0); out[5] = -x;
    out[6] = -y;     out[7] = x;      out[8] = R(0.0);
}

__device__ __forceinline__ void qrot_ex(const real_t q[4], real_t out[3]) {
    real_t x = q[0], y = q[1], z = q[2], w = q[3];
    out[0] = R(1.0) - R(2.0) * (y * y + z * z);
    out[1] = R(2.0) * (x * y + w * z);
    out[2] = R(2.0) * (x * z - w * y);
}

__device__ __forceinline__ void so3_dexp_inv_3x3(const real_t phi[3], real_t out[9]) {
    real_t theta2 = dot3(phi, phi);
    real_t coeff;
#if FG_USE_FP64
    if (theta2 < R(1e-6)) {
        real_t t4 = theta2 * theta2;
        coeff = R(1.0) / R(12.0) + theta2 / R(720.0) + t4 / R(30240.0) + (t4 * theta2) / R(1209600.0);
    } else {
        real_t th = r_sqrt(theta2);
        real_t half = R(0.5) * th;
        real_t sh = r_sin(half);
        real_t cot_h = (r_abs(sh) > EPS_NORM) ? (r_cos(half) / sh) : R(0.0);
        coeff = (R(1.0) - half * cot_h) / theta2;
    }
#else
    if (theta2 < R(1e-2)) {
        real_t t4 = theta2 * theta2;
        coeff = R(1.0) / R(12.0) + theta2 / R(720.0) + t4 / R(30240.0);
    } else {
        real_t th = r_sqrt(theta2);
        real_t half = R(0.5) * th;
        real_t sh = r_sin(half);
        real_t cot_h = (r_abs(sh) > EPS_NORM) ? (r_cos(half) / sh) : R(0.0);
        coeff = (R(1.0) - half * cot_h) / theta2;
    }
#endif
    real_t x = phi[0], y = phi[1], z = phi[2];
    real_t xx = x * x, yy = y * y, zz = z * z;
    real_t xy = x * y, xz = x * z, yz = y * z;
    out[0] = R(1.0) - coeff * (yy + zz);
    out[1] = R(0.5) * z + coeff * xy;
    out[2] = R(-0.5) * y + coeff * xz;
    out[3] = R(-0.5) * z + coeff * xy;
    out[4] = R(1.0) - coeff * (xx + zz);
    out[5] = R(0.5) * x + coeff * yz;
    out[6] = R(0.5) * y + coeff * xz;
    out[7] = R(-0.5) * x + coeff * yz;
    out[8] = R(1.0) - coeff * (xx + yy);
}

__device__ __forceinline__ void so3_dexp_inv_t_deriv_3x3(
    const real_t phi[3], const real_t m[3], real_t out[9]
) {
    real_t theta2 = dot3(phi, phi);
    real_t c_val, dc_over_th;
#if FG_USE_FP64
    if (theta2 < R(1e-6)) {
        real_t t4 = theta2 * theta2;
        c_val = R(1.0) / R(12.0) + theta2 / R(720.0) + t4 / R(30240.0);
        dc_over_th = R(1.0) / R(360.0) + theta2 / R(7560.0) + t4 / R(201600.0);
    } else {
        real_t th = r_sqrt(theta2);
        real_t half = R(0.5) * th;
        real_t s = r_sin(half);
        real_t co = r_cos(half);
        c_val = (R(1.0) - half * co / s) / theta2;
        dc_over_th = (half - s * co) / (R(2.0) * s * s * theta2 * th) - R(2.0) * c_val / theta2;
    }
#else
    if (theta2 < R(1e-2)) {
        real_t t4 = theta2 * theta2;
        c_val = R(1.0) / R(12.0) + theta2 / R(720.0) + t4 / R(30240.0);
        dc_over_th = R(1.0) / R(360.0) + theta2 / R(7560.0) + t4 / R(201600.0);
    } else {
        real_t th = r_sqrt(theta2);
        real_t half = R(0.5) * th;
        real_t s = r_sin(half);
        real_t co = r_cos(half);
        c_val = (R(1.0) - half * co / s) / theta2;
        dc_over_th = (half - s * co) / (R(2.0) * s * s * theta2 * th) - R(2.0) * c_val / theta2;
    }
#endif
    real_t pm = dot3(phi, m);
    real_t phix2_m[3] = {
        pm * phi[0] - theta2 * m[0],
        pm * phi[1] - theta2 * m[1],
        pm * phi[2] - theta2 * m[2],
    };
    real_t m_skew[9];
    skew3_scaled(m, R(-0.5), m_skew);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            real_t diag_pm = (i == j) ? pm : R(0.0);
            real_t mid_t = diag_pm + phi[i] * m[j] - R(2.0) * m[i] * phi[j];
            out[i * 3 + j] = m_skew[i * 3 + j] + c_val * mid_t + dc_over_th * phix2_m[i] * phi[j];
        }
    }
}

__device__ __forceinline__ void mul_3x3_3x3(const real_t A[9], const real_t B[9], real_t C[9]) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            C[i * 3 + j] = A[i * 3 + 0] * B[0 * 3 + j]
                         + A[i * 3 + 1] * B[1 * 3 + j]
                         + A[i * 3 + 2] * B[2 * 3 + j];
        }
    }
}

__device__ __forceinline__ void mul_3x3_3x12(const real_t A[9], const real_t B[36], real_t C[36]) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 12; ++j) {
            C[i * 12 + j] = A[i * 3 + 0] * B[0 * 12 + j]
                          + A[i * 3 + 1] * B[1 * 12 + j]
                          + A[i * 3 + 2] * B[2 * 12 + j];
        }
    }
}

__device__ __forceinline__ void mul_4x3_3x12(const real_t A[12], const real_t B[36], real_t C[48]) {
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 12; ++j) {
            C[i * 12 + j] = A[i * 3 + 0] * B[0 * 12 + j]
                          + A[i * 3 + 1] * B[1 * 12 + j]
                          + A[i * 3 + 2] * B[2 * 12 + j];
        }
    }
}

__device__ __forceinline__ void mul_3x4_4x12(const real_t A[12], const real_t B[48], real_t C[36]) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 12; ++j) {
            C[i * 12 + j] = A[i * 4 + 0] * B[0 * 12 + j]
                          + A[i * 4 + 1] * B[1 * 12 + j]
                          + A[i * 4 + 2] * B[2 * 12 + j]
                          + A[i * 4 + 3] * B[3 * 12 + j];
        }
    }
}

__device__ __forceinline__ void mul_4x4_4x12(const real_t A[16], const real_t B[48], real_t C[48]) {
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 12; ++j) {
            C[i * 12 + j] = A[i * 4 + 0] * B[0 * 12 + j]
                          + A[i * 4 + 1] * B[1 * 12 + j]
                          + A[i * 4 + 2] * B[2 * 12 + j]
                          + A[i * 4 + 3] * B[3 * 12 + j];
        }
    }
}

__device__ __forceinline__ void qmatrix_4x4(const real_t q[4], bool left, real_t out[16]) {
    real_t s = left ? R(1.0) : R(-1.0);
    real_t vx = q[0], vy = q[1], vz = q[2], w = q[3];
    out[0]  = w;        out[1]  = -s * vz;  out[2]  = s * vy;   out[3]  = vx;
    out[4]  = s * vz;   out[5]  = w;        out[6]  = -s * vx;  out[7]  = vy;
    out[8]  = -s * vy;  out[9]  = s * vx;   out[10] = w;        out[11] = vz;
    out[12] = -vx;      out[13] = -vy;      out[14] = -vz;      out[15] = w;
}

__device__ __forceinline__ void omega_map_3x4(const real_t q[4], real_t out[12]) {
    real_t vx = q[0], vy = q[1], vz = q[2], w = q[3];
    out[0]  = R(2.0) * w;    out[1]  = R(-2.0) * vz; out[2]  = R(2.0) * vy;  out[3]  = R(-2.0) * vx;
    out[4]  = R(2.0) * vz;   out[5]  = R(2.0) * w;   out[6]  = R(-2.0) * vx; out[7]  = R(-2.0) * vy;
    out[8]  = R(-2.0) * vy;  out[9]  = R(2.0) * vx;  out[10] = R(2.0) * w;   out[11] = R(-2.0) * vz;
}

__device__ __forceinline__ void dq_from_omega_map_4x3(const real_t q[4], real_t out[12]) {
    real_t vx = q[0], vy = q[1], vz = q[2], w = q[3];
    out[0]  = R(0.5) * w;    out[1]  = R(0.5) * vz;  out[2]  = R(-0.5) * vy;
    out[3]  = R(-0.5) * vz;  out[4]  = R(0.5) * w;   out[5]  = R(0.5) * vx;
    out[6]  = R(0.5) * vy;   out[7]  = R(-0.5) * vx; out[8]  = R(0.5) * w;
    out[9]  = R(-0.5) * vx;  out[10] = R(-0.5) * vy; out[11] = R(-0.5) * vz;
}

__device__ __noinline__ void unit3_d(
    const real_t v[3], const real_t dv[36], real_t u[3], real_t du[36]
) {
    real_t n = norm3(v);
    real_t n_safe = r_max(n, EPS_NORM);
    real_t inv = R(1.0) / n_safe;
    u[0] = v[0] * inv; u[1] = v[1] * inv; u[2] = v[2] * inv;
    bool ok = (n > EPS_NORM);
    real_t proj[9];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            real_t id = (i == j) ? R(1.0) : R(0.0);
            proj[i * 3 + j] = (id - (ok ? u[i] * u[j] : R(0.0))) * inv;
        }
    }
    mul_3x3_3x12(proj, dv, du);
}

__device__ __noinline__ void unit4_d(
    const real_t v[4], const real_t dv[48], real_t u[4], real_t du[48]
) {
    real_t n = r_sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]);
    real_t n_safe = r_max(n, EPS_NORM);
    real_t inv = R(1.0) / n_safe;
    u[0] = v[0] * inv; u[1] = v[1] * inv; u[2] = v[2] * inv; u[3] = v[3] * inv;
    bool ok = (n > EPS_NORM);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 12; ++j) {
            real_t sum = R(0.0);
            for (int k = 0; k < 4; ++k) {
                real_t p_ik = ((i == k) ? R(1.0) : R(0.0)) - (ok ? u[i] * u[k] : R(0.0));
                sum += p_ik * dv[k * 12 + j];
            }
            du[i * 12 + j] = sum * inv;
        }
    }
}

__device__ __noinline__ void mul_quat_d(
    const real_t a[4], const real_t da[48],
    const real_t b[4], const real_t db[48],
    real_t prod[4], real_t dprod[48]
) {
    qmul(a, b, prod);
    real_t qb_r[16], qa_l[16], p1[48], p2[48];
    qmatrix_4x4(b, false, qb_r);
    qmatrix_4x4(a, true, qa_l);
    mul_4x4_4x12(qb_r, da, p1);
    mul_4x4_4x12(qa_l, db, p2);
    for (int k = 0; k < 48; ++k) dprod[k] = p1[k] + p2[k];
}

__device__ __noinline__ void align_d(
    const real_t q[4], const real_t dq[48],
    const real_t t[3], const real_t dt[36],
    real_t out_q[4], real_t out_dq[48]
) {
    real_t a[3];
    qrot_ex(q, a);
    real_t omap[12], omega_dq[36], a_neg_sk[9], da[36];
    omega_map_3x4(q, omap);
    mul_3x4_4x12(omap, dq, omega_dq);
    skew3_scaled(a, R(-1.0), a_neg_sk);
    mul_3x3_3x12(a_neg_sk, omega_dq, da);

    real_t c[3];
    cross3(a, t, c);
    real_t raw[4] = {c[0], c[1], c[2], R(1.0) + dot3(a, t)};

    real_t t_neg_sk[9], a_pos_sk[9], part_a[36], part_t[36], draw[48];
    skew3_scaled(t, R(-1.0), t_neg_sk);
    skew3_scaled(a, R(1.0), a_pos_sk);
    mul_3x3_3x12(t_neg_sk, da, part_a);
    mul_3x3_3x12(a_pos_sk, dt, part_t);
    for (int i = 0; i < 36; ++i) draw[i] = part_a[i] + part_t[i];
    for (int j = 0; j < 12; ++j) {
        draw[36 + j] = t[0] * da[0 * 12 + j] + t[1] * da[1 * 12 + j] + t[2] * da[2 * 12 + j]
                     + a[0] * dt[0 * 12 + j] + a[1] * dt[1 * 12 + j] + a[2] * dt[2 * 12 + j];
    }
    real_t r[4], dr[48];
    unit4_d(raw, draw, r, dr);
    mul_quat_d(r, dr, q, dq, out_q, out_dq);
}

struct CorotKinematicsD {
    real_t r_mid[4];
    real_t Rm[9];
    real_t center[3];
    real_t phi0[3];
    real_t phi1[3];
    real_t a0[9];
    real_t a1[9];
    real_t b_frame[36];  // 3x12
    real_t c_frame[36];  // 3x12
    real_t J[144];       // 12x12
    real_t sign_r0_r1;
    bool compressed;
};

__device__ __forceinline__ void build_endpoint_jac_3x12(
    int pos_col_off, int rot_col_off, const real_t off[3], real_t P_jac[36]
) {
    for (int i = 0; i < 36; ++i) P_jac[i] = R(0.0);
    real_t neg_sk[9];
    skew3_scaled(off, R(-1.0), neg_sk);
    for (int i = 0; i < 3; ++i) {
        P_jac[i * 12 + pos_col_off + i] = R(1.0);
        for (int j = 0; j < 3; ++j) {
            P_jac[i * 12 + rot_col_off + j] = neg_sk[i * 3 + j];
        }
    }
}

__device__ __noinline__ void beam_corot_kinematics_d(
    const real_t p0[3], const real_t q0[4], const real_t off0[3],
    const real_t p3[3], const real_t q1[4], const real_t off1[3],
    real_t L, CorotKinematicsD& kin
) {
    real_t w0[36], w1[36];
    for (int i = 0; i < 36; ++i) { w0[i] = R(0.0); w1[i] = R(0.0); }
    for (int i = 0; i < 3; ++i) {
        w0[i * 12 + 3 + i] = R(1.0);
        w1[i * 12 + 9 + i] = R(1.0);
    }

    real_t p0_jac[36], p1_jac[36];
    build_endpoint_jac_3x12(0, 3, off0, p0_jac);
    build_endpoint_jac_3x12(6, 9, off1, p1_jac);

    real_t dq_map0[12], dq_map1[12], dq0[48], dq1[48];
    dq_from_omega_map_4x3(q0, dq_map0);
    dq_from_omega_map_4x3(q1, dq_map1);
    mul_4x3_3x12(dq_map0, w0, dq0);
    mul_4x3_3x12(dq_map1, w1, dq1);

    real_t t0[3], t1[3], t0_sk[9], t1_sk[9], dt0[36], dt1[36];
    qrot_ex(q0, t0);
    qrot_ex(q1, t1);
    skew3_scaled(t0, R(-1.0), t0_sk);
    skew3_scaled(t1, R(-1.0), t1_sk);
    mul_3x3_3x12(t0_sk, w0, dt0);
    mul_3x3_3x12(t1_sk, w1, dt1);

    real_t L3 = L * (R(1.0) / R(3.0));
    real_t p1[3] = {p0[0] + L3 * t0[0], p0[1] + L3 * t0[1], p0[2] + L3 * t0[2]};
    real_t p2[3] = {p3[0] - L3 * t1[0], p3[1] - L3 * t1[1], p3[2] - L3 * t1[2]};
    real_t tangent_raw[3] = {
        R(-0.75) * p0[0] - R(0.75) * p1[0] + R(0.75) * p2[0] + R(0.75) * p3[0],
        R(-0.75) * p0[1] - R(0.75) * p1[1] + R(0.75) * p2[1] + R(0.75) * p3[1],
        R(-0.75) * p0[2] - R(0.75) * p1[2] + R(0.75) * p2[2] + R(0.75) * p3[2],
    };
    real_t dtr[36];
    for (int i = 0; i < 36; ++i) {
        dtr[i] = R(1.5) * (p1_jac[i] - p0_jac[i]) - R(0.25) * L * (dt0[i] + dt1[i]);
    }
    real_t t[3], dt[36];
    unit3_d(tangent_raw, dtr, t, dt);

    real_t r0[4], dr0[48], r1[4], dr1[48];
    align_d(q0, dq0, t, dt, r0, dr0);
    align_d(q1, dq1, t, dt, r1, dr1);
    real_t r_dot = r0[0] * r1[0] + r0[1] * r1[1] + r0[2] * r1[2] + r0[3] * r1[3];
    real_t sign = (r_dot < R(0.0)) ? R(-1.0) : R(1.0);
    kin.sign_r0_r1 = sign;

    real_t sum_r[4] = {
        r0[0] + sign * r1[0], r0[1] + sign * r1[1],
        r0[2] + sign * r1[2], r0[3] + sign * r1[3],
    };
    real_t dsum_r[48];
    for (int i = 0; i < 48; ++i) dsum_r[i] = dr0[i] + sign * dr1[i];
    real_t middle[4], dmiddle[48], r_align[4], dr_align[48];
    unit4_d(sum_r, dsum_r, middle, dmiddle);
    align_d(middle, dmiddle, t, dt, r_align, dr_align);

    real_t d10[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
    real_t d21[3] = {p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]};
    real_t d30[3] = {p3[0] - p0[0], p3[1] - p0[1], p3[2] - p0[2]};
    bool compressed = (dot3(d10, d21) < R(0.0)) && (norm3(d30) < R(0.4) * L);
    kin.compressed = compressed;

    real_t dr_sel[48];
    if (compressed) {
        for (int i = 0; i < 4; ++i) kin.r_mid[i] = q0[i];
        for (int i = 0; i < 48; ++i) dr_sel[i] = dq0[i];
        for (int i = 0; i < 3; ++i) kin.center[i] = R(0.5) * (p0[i] + p3[i]);
        for (int i = 0; i < 36; ++i) kin.c_frame[i] = R(0.5) * (p0_jac[i] + p1_jac[i]);
    } else {
        for (int i = 0; i < 4; ++i) kin.r_mid[i] = r_align[i];
        for (int i = 0; i < 48; ++i) dr_sel[i] = dr_align[i];
        for (int i = 0; i < 3; ++i) {
            kin.center[i] = (p0[i] + R(3.0) * p1[i] + R(3.0) * p2[i] + p3[i]) * R(0.125);
        }
        real_t L8 = L * R(0.125);
        for (int i = 0; i < 36; ++i) {
            kin.c_frame[i] = R(0.5) * (p0_jac[i] + p1_jac[i]) + L8 * (dt0[i] - dt1[i]);
        }
    }

    real_t r_omap[12];
    omega_map_3x4(kin.r_mid, r_omap);
    mul_3x4_4x12(r_omap, dr_sel, kin.b_frame);

    qto_mat(kin.r_mid, kin.Rm);
    real_t Rt[9];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) Rt[i * 3 + j] = kin.Rm[j * 3 + i];
    }

    real_t inv_r[4], qr0[4], qr1[4];
    qconj(kin.r_mid, inv_r);
    qmul(inv_r, q0, qr0);
    qmul(inv_r, q1, qr1);
    quat_log_exact(qr0, kin.phi0);
    quat_log_exact(qr1, kin.phi1);
    so3_dexp_inv_3x3(kin.phi0, kin.a0);
    so3_dexp_inv_3x3(kin.phi1, kin.a1);

    real_t dp0[3] = {p0[0] - kin.center[0], p0[1] - kin.center[1], p0[2] - kin.center[2]};
    real_t dp1[3] = {p3[0] - kin.center[0], p3[1] - kin.center[1], p3[2] - kin.center[2]};
    real_t s_dp0[9], s_dp1[9], sb0[36], sb1[36];
    skew3_scaled(dp0, R(1.0), s_dp0);
    skew3_scaled(dp1, R(1.0), s_dp1);
    mul_3x3_3x12(s_dp0, kin.b_frame, sb0);
    mul_3x3_3x12(s_dp1, kin.b_frame, sb1);

    real_t diff_p0[36], diff_p1[36], diff_w0[36], diff_w1[36];
    for (int i = 0; i < 36; ++i) {
        diff_p0[i] = p0_jac[i] - kin.c_frame[i] + sb0[i];
        diff_p1[i] = p1_jac[i] - kin.c_frame[i] + sb1[i];
        diff_w0[i] = w0[i] - kin.b_frame[i];
        diff_w1[i] = w1[i] - kin.b_frame[i];
    }

    real_t a0_rt[9], a1_rt[9];
    mul_3x3_3x3(kin.a0, Rt, a0_rt);
    mul_3x3_3x3(kin.a1, Rt, a1_rt);

    mul_3x3_3x12(Rt, diff_p0, kin.J + 0);
    mul_3x3_3x12(a0_rt, diff_w0, kin.J + 36);
    mul_3x3_3x12(Rt, diff_p1, kin.J + 72);
    mul_3x3_3x12(a1_rt, diff_w1, kin.J + 108);
}

__device__ __noinline__ void beam_strain_jacobian_12x12(
    const real_t p0[3], const real_t q0[4], const real_t off0[3],
    const real_t p3[3], const real_t q1[4], const real_t off1[3],
    real_t L, real_t J_out[144]
) {
    CorotKinematicsD kin;
    beam_corot_kinematics_d(p0, q0, off0, p3, q1, off1, L, kin);
    for (int i = 0; i < 144; ++i) J_out[i] = kin.J[i];
}

// --- Complex-step POD (`C64_t`) for exact Part-2 B_frame^T VJP derivatives ---
struct C64_t {
    real_t re;
    real_t im;
};

__device__ __forceinline__ C64_t c64_make(real_t r, real_t i) {
    C64_t z; z.re = r; z.im = i; return z;
}
__device__ __forceinline__ C64_t c64_re(real_t r) { return c64_make(r, R(0.0)); }
__device__ __forceinline__ C64_t c64_add(C64_t a, C64_t b) { return c64_make(a.re + b.re, a.im + b.im); }
__device__ __forceinline__ C64_t c64_sub(C64_t a, C64_t b) { return c64_make(a.re - b.re, a.im - b.im); }
__device__ __forceinline__ C64_t c64_mul(C64_t a, C64_t b) {
    return c64_make(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}
__device__ __forceinline__ C64_t c64_scale(C64_t a, real_t s) { return c64_make(a.re * s, a.im * s); }
__device__ __forceinline__ C64_t c64_div(C64_t a, C64_t b) {
    real_t d = b.re * b.re + b.im * b.im;
    return c64_make((a.re * b.re + a.im * b.im) / d, (a.im * b.re - a.re * b.im) / d);
}
__device__ __forceinline__ C64_t c64_sqrt_pos(C64_t a) {
    real_t r = r_sqrt(a.re);
    return c64_make(r, a.im / (R(2.0) * r));
}

__device__ __forceinline__ void cv3_add(const C64_t a[3], const C64_t b[3], C64_t o[3]) {
    o[0] = c64_add(a[0], b[0]); o[1] = c64_add(a[1], b[1]); o[2] = c64_add(a[2], b[2]);
}
__device__ __forceinline__ void cv3_sub(const C64_t a[3], const C64_t b[3], C64_t o[3]) {
    o[0] = c64_sub(a[0], b[0]); o[1] = c64_sub(a[1], b[1]); o[2] = c64_sub(a[2], b[2]);
}
__device__ __forceinline__ void cv3_scale(const C64_t a[3], real_t s, C64_t o[3]) {
    o[0] = c64_scale(a[0], s); o[1] = c64_scale(a[1], s); o[2] = c64_scale(a[2], s);
}
__device__ __forceinline__ C64_t cv3_dot(const C64_t a[3], const C64_t b[3]) {
    return c64_add(c64_add(c64_mul(a[0], b[0]), c64_mul(a[1], b[1])), c64_mul(a[2], b[2]));
}
__device__ __forceinline__ void cv3_cross(const C64_t a[3], const C64_t b[3], C64_t o[3]) {
    C64_t x = c64_sub(c64_mul(a[1], b[2]), c64_mul(a[2], b[1]));
    C64_t y = c64_sub(c64_mul(a[2], b[0]), c64_mul(a[0], b[2]));
    C64_t z = c64_sub(c64_mul(a[0], b[1]), c64_mul(a[1], b[0]));
    o[0] = x; o[1] = y; o[2] = z;
}
__device__ __forceinline__ void cq_mul(const C64_t a[4], const C64_t b[4], C64_t o[4]) {
    C64_t cr[3], dt = cv3_dot(a, b);
    cv3_cross(a, b, cr);
    o[0] = c64_add(c64_add(c64_mul(b[0], a[3]), c64_mul(a[0], b[3])), cr[0]);
    o[1] = c64_add(c64_add(c64_mul(b[1], a[3]), c64_mul(a[1], b[3])), cr[1]);
    o[2] = c64_add(c64_add(c64_mul(b[2], a[3]), c64_mul(a[2], b[3])), cr[2]);
    o[3] = c64_sub(c64_mul(a[3], b[3]), dt);
}
__device__ __forceinline__ void cq_rot_ex(const C64_t q[4], C64_t o[3]) {
    C64_t y2z2 = c64_add(c64_mul(q[1], q[1]), c64_mul(q[2], q[2]));
    o[0] = c64_sub(c64_re(R(1.0)), c64_scale(y2z2, R(2.0)));
    o[1] = c64_scale(c64_add(c64_mul(q[0], q[1]), c64_mul(q[3], q[2])), R(2.0));
    o[2] = c64_scale(c64_sub(c64_mul(q[0], q[2]), c64_mul(q[3], q[1])), R(2.0));
}
__device__ __forceinline__ void cqmat_t_mul(const C64_t q[4], bool left, const C64_t v[4], C64_t o[4]) {
    C64_t cr[3];
    cv3_cross(q, v, cr);
    real_t s = left ? R(-1.0) : R(1.0);
    o[0] = c64_sub(c64_add(c64_mul(v[0], q[3]), c64_scale(cr[0], s)), c64_mul(q[0], v[3]));
    o[1] = c64_sub(c64_add(c64_mul(v[1], q[3]), c64_scale(cr[1], s)), c64_mul(q[1], v[3]));
    o[2] = c64_sub(c64_add(c64_mul(v[2], q[3]), c64_scale(cr[2], s)), c64_mul(q[2], v[3]));
    o[3] = c64_add(cv3_dot(q, v), c64_mul(q[3], v[3]));
}
__device__ __forceinline__ void comega_map_t_mul(const C64_t q[4], const C64_t tau[3], C64_t o[4]) {
    C64_t cr[3];
    cv3_cross(q, tau, cr);
    o[0] = c64_scale(c64_sub(c64_mul(tau[0], q[3]), cr[0]), R(2.0));
    o[1] = c64_scale(c64_sub(c64_mul(tau[1], q[3]), cr[1]), R(2.0));
    o[2] = c64_scale(c64_sub(c64_mul(tau[2], q[3]), cr[2]), R(2.0));
    o[3] = c64_scale(cv3_dot(q, tau), R(-2.0));
}
__device__ __forceinline__ void cdq_from_omega_t_mul(const C64_t q[4], const C64_t qb[4], C64_t o[3]) {
    C64_t cr[3];
    cv3_cross(q, qb, cr);
    o[0] = c64_scale(c64_sub(c64_add(c64_mul(qb[0], q[3]), cr[0]), c64_mul(q[0], qb[3])), R(0.5));
    o[1] = c64_scale(c64_sub(c64_add(c64_mul(qb[1], q[3]), cr[1]), c64_mul(q[1], qb[3])), R(0.5));
    o[2] = c64_scale(c64_sub(c64_add(c64_mul(qb[2], q[3]), cr[2]), c64_mul(q[2], qb[3])), R(0.5));
}
__device__ __forceinline__ void cunit3_fwd(const C64_t v[3], C64_t u[3], C64_t& n) {
    C64_t n2 = cv3_dot(v, v);
    if (n2.re > EPS_NORM * EPS_NORM) {
        n = c64_sqrt_pos(n2);
        C64_t inv = c64_div(c64_re(R(1.0)), n);
        u[0] = c64_mul(v[0], inv); u[1] = c64_mul(v[1], inv); u[2] = c64_mul(v[2], inv);
    } else {
        real_t inv_s = R(1.0) / EPS_NORM;
        u[0] = c64_scale(v[0], inv_s); u[1] = c64_scale(v[1], inv_s); u[2] = c64_scale(v[2], inv_s);
        n = c64_re(EPS_NORM);
    }
}
__device__ __forceinline__ void cunit3_vjp(const C64_t u[3], C64_t n, const C64_t u_bar[3], C64_t o[3]) {
    C64_t inv = c64_div(c64_re(R(1.0)), n);
    if (n.re > EPS_NORM) {
        C64_t ud = cv3_dot(u, u_bar);
        for (int i = 0; i < 3; ++i) o[i] = c64_mul(c64_sub(u_bar[i], c64_mul(u[i], ud)), inv);
    } else {
        for (int i = 0; i < 3; ++i) o[i] = c64_mul(u_bar[i], inv);
    }
}
__device__ __forceinline__ void cunit4_fwd(const C64_t v[4], C64_t u[4], C64_t& n) {
    C64_t n2 = c64_add(cv3_dot(v, v), c64_mul(v[3], v[3]));
    if (n2.re > EPS_NORM * EPS_NORM) {
        n = c64_sqrt_pos(n2);
        C64_t inv = c64_div(c64_re(R(1.0)), n);
        for (int i = 0; i < 4; ++i) u[i] = c64_mul(v[i], inv);
    } else {
        real_t inv_s = R(1.0) / EPS_NORM;
        for (int i = 0; i < 4; ++i) u[i] = c64_scale(v[i], inv_s);
        n = c64_re(EPS_NORM);
    }
}
__device__ __forceinline__ void cunit4_vjp(const C64_t u[4], C64_t n, const C64_t u_bar[4], C64_t o[4]) {
    C64_t inv = c64_div(c64_re(R(1.0)), n);
    if (n.re > EPS_NORM) {
        C64_t ud = c64_add(cv3_dot(u, u_bar), c64_mul(u[3], u_bar[3]));
        for (int i = 0; i < 4; ++i) o[i] = c64_mul(c64_sub(u_bar[i], c64_mul(u[i], ud)), inv);
    } else {
        for (int i = 0; i < 4; ++i) o[i] = c64_mul(u_bar[i], inv);
    }
}

struct AlignCacheC64 {
    C64_t q[4];
    C64_t t[3];
    C64_t a[3];
    C64_t r[4];
    C64_t raw_n;
    C64_t out[4];
};

__device__ __forceinline__ void calign_fwd(const C64_t q[4], const C64_t t[3], AlignCacheC64& ca) {
    for (int i = 0; i < 4; ++i) ca.q[i] = q[i];
    for (int i = 0; i < 3; ++i) ca.t[i] = t[i];
    cq_rot_ex(q, ca.a);
    C64_t c[3];
    cv3_cross(ca.a, t, c);
    C64_t raw[4] = {c[0], c[1], c[2], c64_add(c64_re(R(1.0)), cv3_dot(ca.a, t))};
    cunit4_fwd(raw, ca.r, ca.raw_n);
    cq_mul(ca.r, q, ca.out);
}

__device__ __forceinline__ void calign_vjp(
    const AlignCacheC64& ca, const C64_t out_bar[4], C64_t q_bar[4], C64_t t_bar[3]
) {
    C64_t r_bar[4], q_bar_dir[4], raw_bar[4];
    cqmat_t_mul(ca.q, false, out_bar, r_bar);
    cqmat_t_mul(ca.r, true, out_bar, q_bar_dir);
    cunit4_vjp(ca.r, ca.raw_n, r_bar, raw_bar);
    C64_t raw_w = raw_bar[3];

    C64_t txrv[3], rvxa[3], a_bar[3];
    cv3_cross(ca.t, raw_bar, txrv);
    cv3_cross(raw_bar, ca.a, rvxa);
    for (int i = 0; i < 3; ++i) {
        a_bar[i] = c64_add(txrv[i], c64_mul(ca.t[i], raw_w));
        t_bar[i] = c64_add(rvxa[i], c64_mul(ca.a[i], raw_w));
    }
    C64_t omega_bar[3], q_bar_a[4];
    cv3_cross(ca.a, a_bar, omega_bar);
    comega_map_t_mul(ca.q, omega_bar, q_bar_a);
    for (int i = 0; i < 4; ++i) q_bar[i] = c64_add(q_bar_dir[i], q_bar_a[i]);
}

__device__ __noinline__ void b_frame_vjp_c64(
    const C64_t p0[3], const C64_t q0[4], const C64_t off0[3],
    const C64_t p3[3], const C64_t q1[4], const C64_t off1[3],
    real_t L, real_t sign_r0_r1, const C64_t tau_bar[3], C64_t out_12[12]
) {
    C64_t t0[3], t1[3], p_diff[3], t_sum[3], tangent_raw[3];
    cq_rot_ex(q0, t0);
    cq_rot_ex(q1, t1);
    cv3_sub(p3, p0, p_diff);
    cv3_add(t0, t1, t_sum);
    for (int i = 0; i < 3; ++i) {
        tangent_raw[i] = c64_sub(c64_scale(p_diff[i], R(1.5)), c64_scale(t_sum[i], R(0.25) * L));
    }
    C64_t t[3], t_n;
    cunit3_fwd(tangent_raw, t, t_n);

    AlignCacheC64 c_r0, c_r1, c_r;
    calign_fwd(q0, t, c_r0);
    calign_fwd(q1, t, c_r1);
    C64_t sum_r[4], middle[4], mid_n;
    for (int i = 0; i < 4; ++i) sum_r[i] = c64_add(c_r0.out[i], c64_scale(c_r1.out[i], sign_r0_r1));
    cunit4_fwd(sum_r, middle, mid_n);
    calign_fwd(middle, t, c_r);

    C64_t r_bar[4], mid_bar[4], t_bar_5[3], sum_bar[4], r1_bar[4];
    comega_map_t_mul(c_r.out, tau_bar, r_bar);
    calign_vjp(c_r, r_bar, mid_bar, t_bar_5);
    cunit4_vjp(middle, mid_n, mid_bar, sum_bar);
    for (int i = 0; i < 4; ++i) r1_bar[i] = c64_scale(sum_bar[i], sign_r0_r1);

    C64_t q0_bar[4], t_bar_0[3], q1_bar[4], t_bar_1[3];
    calign_vjp(c_r0, sum_bar, q0_bar, t_bar_0);
    calign_vjp(c_r1, r1_bar, q1_bar, t_bar_1);

    C64_t t_bar[3], traw_bar[3];
    for (int i = 0; i < 3; ++i) t_bar[i] = c64_add(t_bar_5[i], c64_add(t_bar_0[i], t_bar_1[i]));
    cunit3_vjp(t, t_n, t_bar, traw_bar);

    C64_t p0_bar[3], p3_bar[3], t0_bar[3];
    cv3_scale(traw_bar, R(-1.5), p0_bar);
    cv3_scale(traw_bar, R(1.5), p3_bar);
    cv3_scale(traw_bar, R(-0.25) * L, t0_bar);

    C64_t w0_q[3], w1_q[3], tx0[3], ox0[3], tx1[3], ox1[3];
    cdq_from_omega_t_mul(q0, q0_bar, w0_q);
    cdq_from_omega_t_mul(q1, q1_bar, w1_q);
    cv3_cross(t0, t0_bar, tx0);
    cv3_cross(off0, p0_bar, ox0);
    cv3_cross(t1, t0_bar, tx1);
    cv3_cross(off1, p3_bar, ox1);

    for (int i = 0; i < 3; ++i) {
        out_12[0 + i] = p0_bar[i];
        out_12[3 + i] = c64_add(w0_q[i], c64_add(tx0[i], ox0[i]));
        out_12[6 + i] = p3_bar[i];
        out_12[9 + i] = c64_add(w1_q[i], c64_add(tx1[i], ox1[i]));
    }
}

__device__ __forceinline__ void perturb_endpoint_c64(
    int local_col, const real_t p[3], const real_t q[4], const real_t off[3], real_t h,
    C64_t p_p[3], C64_t q_p[4], C64_t o_p[3]
) {
    if (local_col < 3) {
        p_p[local_col] = c64_make(p[local_col], h);
    } else {
        int axis = local_col - 3;
        C64_t dq[4] = {c64_re(R(0.0)), c64_re(R(0.0)), c64_re(R(0.0)), c64_re(R(1.0))};
        dq[axis] = c64_make(R(0.0), R(0.5) * h);
        C64_t q_c[4] = {c64_re(q[0]), c64_re(q[1]), c64_re(q[2]), c64_re(q[3])};
        cq_mul(dq, q_c, q_p);
        real_t e_ax[3] = {R(0.0), R(0.0), R(0.0)};
        e_ax[axis] = R(1.0);
        real_t doff[3];
        cross3(e_ax, off, doff);
        for (int k = 0; k < 3; ++k) {
            o_p[k] = c64_make(off[k], h * doff[k]);
            p_p[k] = c64_make(p[k], h * doff[k]);
        }
    }
}

__device__ __noinline__ void beam_geometric_stiffness_from_kin(
    const real_t p0[3], const real_t q0[4], const real_t off0[3],
    const real_t p3[3], const real_t q1[4], const real_t off1[3],
    real_t L, const real_t f_loc[12],
    const CorotKinematicsD& kin,
    real_t k_geo_out[144]
) {
    // Part 1: Analytical geometric stiffness k_geo_dir
    real_t f0[3], f1[3], a0tm0[3], a1tm1[3], m0[3], m1[3];
    for (int i = 0; i < 3; ++i) {
        f0[i] = kin.Rm[i * 3 + 0] * f_loc[0] + kin.Rm[i * 3 + 1] * f_loc[1] + kin.Rm[i * 3 + 2] * f_loc[2];
        f1[i] = kin.Rm[i * 3 + 0] * f_loc[6] + kin.Rm[i * 3 + 1] * f_loc[7] + kin.Rm[i * 3 + 2] * f_loc[8];
        a0tm0[i] = kin.a0[0 * 3 + i] * f_loc[3] + kin.a0[1 * 3 + i] * f_loc[4] + kin.a0[2 * 3 + i] * f_loc[5];
        a1tm1[i] = kin.a1[0 * 3 + i] * f_loc[9] + kin.a1[1 * 3 + i] * f_loc[10] + kin.a1[2 * 3 + i] * f_loc[11];
    }
    for (int i = 0; i < 3; ++i) {
        m0[i] = kin.Rm[i * 3 + 0] * a0tm0[0] + kin.Rm[i * 3 + 1] * a0tm0[1] + kin.Rm[i * 3 + 2] * a0tm0[2];
        m1[i] = kin.Rm[i * 3 + 0] * a1tm1[0] + kin.Rm[i * 3 + 1] * a1tm1[1] + kin.Rm[i * 3 + 2] * a1tm1[2];
    }

    real_t f0_nsk[9], f1_nsk[9], df0[36], df1[36];
    skew3_scaled(f0, R(-1.0), f0_nsk);
    skew3_scaled(f1, R(-1.0), f1_nsk);
    mul_3x3_3x12(f0_nsk, kin.b_frame, df0);
    mul_3x3_3x12(f1_nsk, kin.b_frame, df1);

    real_t m0_nsk[9], m1_nsk[9], dm0_rot[36], dm1_rot[36];
    skew3_scaled(m0, R(-1.0), m0_nsk);
    skew3_scaled(m1, R(-1.0), m1_nsk);
    mul_3x3_3x12(m0_nsk, kin.b_frame, dm0_rot);
    mul_3x3_3x12(m1_nsk, kin.b_frame, dm1_rot);

    real_t da0[9], da1[9], rda0[9], rda1[9], dm0_phi[36], dm1_phi[36];
    so3_dexp_inv_t_deriv_3x3(kin.phi0, f_loc + 3, da0);
    so3_dexp_inv_t_deriv_3x3(kin.phi1, f_loc + 9, da1);
    mul_3x3_3x3(kin.Rm, da0, rda0);
    mul_3x3_3x3(kin.Rm, da1, rda1);
    mul_3x3_3x12(rda0, kin.J + 36, dm0_phi);
    mul_3x3_3x12(rda1, kin.J + 108, dm1_phi);

    real_t dm0[36], dm1[36];
    for (int i = 0; i < 36; ++i) {
        dm0[i] = dm0_rot[i] + dm0_phi[i];
        dm1[i] = dm1_rot[i] + dm1_phi[i];
    }

    real_t off0_sk[9], off1_sk[9], off0_df0[36], off1_df1[36];
    skew3_scaled(off0, R(1.0), off0_sk);
    skew3_scaled(off1, R(1.0), off1_sk);
    mul_3x3_3x12(off0_sk, df0, off0_df0);
    mul_3x3_3x12(off1_sk, df1, off1_df1);

    real_t f0_psk[9], f1_psk[9], fo0_blk[9], fo1_blk[9];
    skew3_scaled(f0, R(1.0), f0_psk);
    skew3_scaled(f1, R(1.0), f1_psk);
    mul_3x3_3x3(f0_psk, off0_sk, fo0_blk);
    mul_3x3_3x3(f1_psk, off1_sk, fo1_blk);

    real_t p0_jac[36], p1_jac[36], p0_mc[36], p1_mc[36];
    build_endpoint_jac_3x12(0, 3, off0, p0_jac);
    build_endpoint_jac_3x12(6, 9, off1, p1_jac);
    for (int i = 0; i < 36; ++i) {
        p0_mc[i] = p0_jac[i] - kin.c_frame[i];
        p1_mc[i] = p1_jac[i] - kin.c_frame[i];
    }

    real_t dp0_w[3] = {p0[0] - kin.center[0], p0[1] - kin.center[1], p0[2] - kin.center[2]};
    real_t dp1_w[3] = {p3[0] - kin.center[0], p3[1] - kin.center[1], p3[2] - kin.center[2]};
    real_t s_dp0[9], s_dp1[9], t_f0_pc[36], t_dp0_df0[36], t_f1_pc[36], t_dp1_df1[36], dtau[36];
    skew3_scaled(dp0_w, R(1.0), s_dp0);
    skew3_scaled(dp1_w, R(1.0), s_dp1);
    mul_3x3_3x12(f0_psk, p0_mc, t_f0_pc);
    mul_3x3_3x12(s_dp0, df0, t_dp0_df0);
    mul_3x3_3x12(f1_psk, p1_mc, t_f1_pc);
    mul_3x3_3x12(s_dp1, df1, t_dp1_df1);
    for (int i = 0; i < 36; ++i) {
        dtau[i] = t_f0_pc[i] - t_dp0_df0[i] + t_f1_pc[i] - t_dp1_df1[i] - dm0[i] - dm1[i];
    }

    real_t k_geo_dir[144];
    for (int i = 0; i < 144; ++i) k_geo_dir[i] = R(0.0);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 12; ++j) {
            k_geo_dir[(0 + i) * 12 + j] += df0[i * 12 + j];
            k_geo_dir[(3 + i) * 12 + j] += off0_df0[i * 12 + j] + dm0[i * 12 + j];
            k_geo_dir[(6 + i) * 12 + j] += df1[i * 12 + j];
            k_geo_dir[(9 + i) * 12 + j] += off1_df1[i * 12 + j] + dm1[i * 12 + j];
        }
        for (int j = 0; j < 3; ++j) {
            k_geo_dir[(3 + i) * 12 + (3 + j)] += fo0_blk[i * 3 + j];
            k_geo_dir[(9 + i) * 12 + (9 + j)] += fo1_blk[i * 3 + j];
        }
    }
    for (int i = 0; i < 12; ++i) {
        real_t b0 = kin.b_frame[0 * 12 + i];
        real_t b1 = kin.b_frame[1 * 12 + i];
        real_t b2 = kin.b_frame[2 * 12 + i];
        for (int j = 0; j < 12; ++j) {
            k_geo_dir[i * 12 + j] += b0 * dtau[0 * 12 + j] + b1 * dtau[1 * 12 + j] + b2 * dtau[2 * 12 + j];
        }
    }

    // Part 2: Exact d(B_frame^T * tau_res) / dxi via complex-step on reverse-mode VJP
    real_t c0[3], c1[3];
    cross3(dp0_w, f0, c0);
    cross3(dp1_w, f1, c1);
    real_t tau_res[3] = {
        -c0[0] - c1[0] - m0[0] - m1[0],
        -c0[1] - c1[1] - m0[1] - m1[1],
        -c0[2] - c1[2] - m0[2] - m1[2],
    };
#if FG_USE_FP64
    const real_t tau_sq_tol = R(1e-32);
    const real_t cs_h = R(1e-30);
#else
    const real_t tau_sq_tol = R(1e-24);
    const real_t cs_h = R(1e-6);
#endif
    if (!kin.compressed && dot3(tau_res, tau_res) > tau_sq_tol) {
        real_t inv_h = R(1.0) / cs_h;
        C64_t p0_c[3], p3_c[3], q0_c[4], q1_c[4], o0_c[3], o1_c[3], tau_c[3];
        for (int k = 0; k < 3; ++k) {
            p0_c[k] = c64_re(p0[k]); p3_c[k] = c64_re(p3[k]);
            o0_c[k] = c64_re(off0[k]); o1_c[k] = c64_re(off1[k]);
            tau_c[k] = c64_re(tau_res[k]);
        }
        for (int k = 0; k < 4; ++k) {
            q0_c[k] = c64_re(q0[k]); q1_c[k] = c64_re(q1[k]);
        }
        for (int col = 0; col < 12; ++col) {
            C64_t p0_p[3], q0_p[4], o0_p[3], p3_p[3], q1_p[4], o1_p[3];
            for (int k = 0; k < 3; ++k) {
                p0_p[k] = p0_c[k]; o0_p[k] = o0_c[k];
                p3_p[k] = p3_c[k]; o1_p[k] = o1_c[k];
            }
            for (int k = 0; k < 4; ++k) { q0_p[k] = q0_c[k]; q1_p[k] = q1_c[k]; }
            if (col < 6) {
                perturb_endpoint_c64(col, p0, q0, off0, cs_h, p0_p, q0_p, o0_p);
            } else {
                perturb_endpoint_c64(col - 6, p3, q1, off1, cs_h, p3_p, q1_p, o1_p);
            }
            C64_t vjp_p[12];
            b_frame_vjp_c64(p0_p, q0_p, o0_p, p3_p, q1_p, o1_p, L, kin.sign_r0_r1, tau_c, vjp_p);
            for (int row = 0; row < 12; ++row) {
                k_geo_dir[row * 12 + col] += vjp_p[row].im * inv_h;
            }
        }
    }

    // Symmetrize
    for (int i = 0; i < 12; ++i) {
        k_geo_out[i * 12 + i] = k_geo_dir[i * 12 + i];
        for (int j = i + 1; j < 12; ++j) {
            real_t s = R(0.5) * (k_geo_dir[i * 12 + j] + k_geo_dir[j * 12 + i]);
            k_geo_out[i * 12 + j] = s;
            k_geo_out[j * 12 + i] = s;
        }
    }
}

__device__ __noinline__ void beam_geometric_stiffness_12x12(
    const real_t p0[3], const real_t q0[4], const real_t off0[3],
    const real_t p3[3], const real_t q1[4], const real_t off1[3],
    real_t L, const real_t f_loc[12], real_t k_geo_out[144]
) {
    CorotKinematicsD kin;
    beam_corot_kinematics_d(p0, q0, off0, p3, q1, off1, L, kin);
    beam_geometric_stiffness_from_kin(p0, q0, off0, p3, q1, off1, L, f_loc, kin, k_geo_out);
}

__device__ __noinline__ bool chol12_is_spd(const real_t A[144], real_t eps) {
    real_t L[78];
    for (int i = 0; i < 12; ++i) {
        int ri = (i * (i + 1)) >> 1;
        for (int j = 0; j < i; ++j) {
            int rj = (j * (j + 1)) >> 1;
            real_t sum = R(0.5) * (A[i * 12 + j] + A[j * 12 + i]);
            for (int k = 0; k < j; ++k) sum -= L[ri + k] * L[rj + k];
            L[ri + j] = sum / L[rj + j];
        }
        real_t d = A[i * 12 + i] - eps;
        for (int k = 0; k < i; ++k) {
            real_t v = L[ri + k];
            d -= v * v;
        }
        if (!(d > EPS_PIVOT) || !r_isfinite(d)) return false;
        L[ri + i] = r_sqrt(d);
    }
    return true;
}

__device__ __noinline__ void sym12_project_spd(real_t A[144], real_t eps) {
    for (int i = 0; i < 12; ++i) {
        for (int j = i + 1; j < 12; ++j) {
            real_t s = R(0.5) * (A[i * 12 + j] + A[j * 12 + i]);
            A[i * 12 + j] = s;
            A[j * 12 + i] = s;
        }
    }
    real_t V[144];
    for (int i = 0; i < 12; ++i) {
        for (int j = 0; j < 12; ++j) V[i * 12 + j] = (i == j) ? R(1.0) : R(0.0);
    }
#if FG_USE_FP64
    const real_t tol_rel = R(1e-14);
    const real_t tol_pair = R(1e-15);
    const real_t tol_floor = R(1e-30);
#else
    const real_t tol_rel = R(1e-6);
    const real_t tol_pair = R(1e-7);
    const real_t tol_floor = R(1e-22);
#endif
    for (int sweep = 0; sweep < 40; ++sweep) {
        real_t max_rel = R(0.0);
        bool rotated = false;
        for (int p = 0; p < 11; ++p) {
            for (int q = p + 1; q < 12; ++q) {
                real_t apq = A[p * 12 + q];
                real_t abs_apq = r_abs(apq);
                real_t diag_sum = r_abs(A[p * 12 + p]) + r_abs(A[q * 12 + q]);
                real_t pair_tol = r_max(tol_pair * diag_sum, tol_floor);
                real_t rel = abs_apq / r_max(diag_sum, tol_floor);
                if (rel > max_rel) max_rel = rel;
                if (abs_apq <= pair_tol) continue;
                rotated = true;
                real_t app = A[p * 12 + p];
                real_t aqq = A[q * 12 + q];
                real_t tau = (aqq - app) / (R(2.0) * apq);
                real_t root = r_hypot(R(1.0), tau);
                real_t t = (tau >= R(0.0)) ? (R(1.0) / (tau + root)) : (R(-1.0) / (-tau + root));
                real_t c = R(1.0) / r_sqrt(R(1.0) + t * t);
                real_t s = t * c;
                A[p * 12 + p] = app - t * apq;
                A[q * 12 + q] = aqq + t * apq;
                A[p * 12 + q] = R(0.0);
                A[q * 12 + p] = R(0.0);
                for (int r = 0; r < 12; ++r) {
                    if (r != p && r != q) {
                        real_t arp = A[r * 12 + p];
                        real_t arq = A[r * 12 + q];
                        real_t nrp = c * arp - s * arq;
                        real_t nrq = s * arp + c * arq;
                        A[r * 12 + p] = nrp; A[p * 12 + r] = nrp;
                        A[r * 12 + q] = nrq; A[q * 12 + r] = nrq;
                    }
                }
                for (int r = 0; r < 12; ++r) {
                    real_t vrp = V[r * 12 + p];
                    real_t vrq = V[r * 12 + q];
                    V[r * 12 + p] = c * vrp - s * vrq;
                    V[r * 12 + q] = s * vrp + c * vrq;
                }
            }
        }
        if (!rotated || max_rel <= tol_rel) break;
    }

    real_t evals[12];
    for (int k = 0; k < 12; ++k) evals[k] = r_max(A[k * 12 + k], eps);
    real_t out[144];
    for (int i = 0; i < 12; ++i) {
        for (int j = i; j < 12; ++j) {
            real_t sum = R(0.0);
            for (int k = 0; k < 12; ++k) sum += evals[k] * V[i * 12 + k] * V[j * 12 + k];
            out[i * 12 + j] = sum;
            out[j * 12 + i] = sum;
        }
    }
    for (int idx = 0; idx < 144; ++idx) A[idx] = out[idx];
}

__device__ __forceinline__ void congruent_T_26_to_blocks(
    const real_t Rm[9], const real_t o0[3], bool has_ca, const real_t o1[3], bool has_cb,
    const real_t Ap[26], real_t B00[36], real_t B01[36], real_t B11[36]
) {
    real_t b_pp[9], b_pr[9], b_rp[9], b_rr[9];

    rot_diag3(Rm, Ap[0], Ap[1], Ap[2], b_pp);
    rot_pr2(Rm, Ap[18], Ap[19], b_pr);
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) b_rp[r * 3 + c] = b_pr[c * 3 + r];
    rot_diag3(Rm, Ap[3], Ap[4], Ap[5], b_rr);
    pack_4x3_into_6(b_pp, b_pr, b_rp, b_rr, B00);
    if (has_ca) apply_clamp_congruence_6x6(B00, o0, true, o0, true);

    rot_diag3(Rm, Ap[6], Ap[7], Ap[8], b_pp);
    rot_pr2(Rm, Ap[20], Ap[21], b_pr);
    rot_pr2(Rm, Ap[23], Ap[22], b_rp);
    rot_diag3(Rm, Ap[9], Ap[10], Ap[11], b_rr);
    pack_4x3_into_6(b_pp, b_pr, b_rp, b_rr, B01);
    if (has_ca || has_cb) apply_clamp_congruence_6x6(B01, o0, has_ca, o1, has_cb);

    rot_diag3(Rm, Ap[12], Ap[13], Ap[14], b_pp);
    rot_pr2(Rm, Ap[24], Ap[25], b_pr);
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) b_rp[r * 3 + c] = b_pr[c * 3 + r];
    rot_diag3(Rm, Ap[15], Ap[16], Ap[17], b_rr);
    pack_4x3_into_6(b_pp, b_pr, b_rp, b_rr, B11);
    if (has_cb) apply_clamp_congruence_6x6(B11, o1, true, o1, true);
}

__device__ __forceinline__ void congruent_J_26_sym(
    const real_t K26[26], real_t e_scale, const real_t J[144], real_t K_mat[144]
) {
    real_t kj_cols[144];
    for (int col = 0; col < 12; ++col) {
        real_t j_col[12], kj_col[12];
        for (int r = 0; r < 12; ++r) j_col[r] = J[r * 12 + col];
        matvec26(K26, j_col, kj_col);
        for (int r = 0; r < 12; ++r) kj_cols[r * 12 + col] = e_scale * kj_col[r];
    }
    for (int i = 0; i < 12; ++i) {
        for (int j = i; j < 12; ++j) {
            real_t sum = R(0.0);
            for (int r = 0; r < 12; ++r) sum += J[r * 12 + i] * kj_cols[r * 12 + j];
            K_mat[i * 12 + j] = sum;
            K_mat[j * 12 + i] = sum;
        }
    }
}

__device__ __forceinline__ void resolve_beam_endpoints(
    const real_t x0[7], const real_t x1[7],
    const real_t ca[7], bool has_ca,
    const real_t cb[7], bool has_cb,
    real_t p0[3], real_t q0_c[4], real_t o0[3],
    real_t p1[3], real_t q1_c[4], real_t o1[3]
) {
    o0[0] = R(0.0); o0[1] = R(0.0); o0[2] = R(0.0);
    o1[0] = R(0.0); o1[1] = R(0.0); o1[2] = R(0.0);
    if (has_ca) {
        qmul(x0 + 3, ca + 3, q0_c);
        qrot(x0 + 3, ca, o0);
    } else {
        q0_c[0] = x0[3]; q0_c[1] = x0[4]; q0_c[2] = x0[5]; q0_c[3] = x0[6];
    }
    if (has_cb) {
        qmul(x1 + 3, cb + 3, q1_c);
        qrot(x1 + 3, cb, o1);
    } else {
        q1_c[0] = x1[3]; q1_c[1] = x1[4]; q1_c[2] = x1[5]; q1_c[3] = x1[6];
    }
    p0[0] = x0[0] + o0[0]; p0[1] = x0[1] + o0[1]; p0[2] = x0[2] + o0[2];
    p1[0] = x1[0] + o1[0]; p1[1] = x1[1] + o1[1]; p1[2] = x1[2] + o1[2];
}

__device__ __noinline__ void beam_elem_eval_kgeo_26(
    const real_t x0[7], const real_t x1[7],
    const real_t v0_n[6], const real_t v1_n[6],
    const real_t v0_k[6], const real_t v1_k[6],
    const real_t grav[3],
    const real_t ca[7], bool has_ca,
    const real_t cb[7], bool has_cb,
    real_t L,
    const real_t u_rest[12],
    const real_t K26[26], const real_t M26[26],
    real_t h,
    real_t e_scale,
    real_t rayleigh_alpha,
    real_t rayleigh_beta,
    bool use_kgeo,
    bool project_spd,
    real_t rhs0_out[6], real_t rhs1_out[6],
    real_t A00[36], real_t A01[36], real_t A11[36]
) {
    real_t p0[3], q0_c[4], o0[3], p1[3], q1_c[4], o1[3];
    resolve_beam_endpoints(x0, x1, ca, has_ca, cb, has_cb, p0, q0_c, o0, p1, q1_c, o1);

    CorotKinematicsD kin;
    beam_corot_kinematics_d(p0, q0_c, o0, p1, q1_c, o1, L, kin);

    real_t dp0[3] = {p0[0] - kin.center[0], p0[1] - kin.center[1], p0[2] - kin.center[2]};
    real_t dp1[3] = {p1[0] - kin.center[0], p1[1] - kin.center[1], p1[2] - kin.center[2]};
    real_t u[12];
    for (int i = 0; i < 3; ++i) {
        u[0 + i] = kin.Rm[0 * 3 + i] * dp0[0] + kin.Rm[1 * 3 + i] * dp0[1] + kin.Rm[2 * 3 + i] * dp0[2];
        u[3 + i] = kin.phi0[i];
        u[6 + i] = kin.Rm[0 * 3 + i] * dp1[0] + kin.Rm[1 * 3 + i] * dp1[1] + kin.Rm[2 * 3 + i] * dp1[2];
        u[9 + i] = kin.phi1[i];
    }
    real_t du[12], ku[12], f_loc[12];
    for (int k = 0; k < 12; ++k) du[k] = u[k] - u_rest[k];
    matvec26(K26, du, ku);
    for (int k = 0; k < 12; ++k) f_loc[k] = e_scale * ku[k];

    real_t f_el[12];
    for (int j = 0; j < 12; ++j) {
        real_t s = R(0.0);
        for (int r = 0; r < 12; ++r) s += kin.J[r * 12 + j] * f_loc[r];
        f_el[j] = -s;
    }

    real_t K_mat[144];
    congruent_J_26_sym(K26, e_scale, kin.J, K_mat);

    real_t M00[36], M01[36], M11[36];
    congruent_T_26_to_blocks(kin.Rm, o0, has_ca, o1, has_cb, M26, M00, M01, M11);

    real_t cM = R(1.0) + h * rayleigh_alpha;
    real_t cDampK = h * rayleigh_beta;
    real_t cStiffK = h * h;

    real_t vg_net[12] = {
        v0_n[0] + h * grav[0] - cM * v0_k[0],
        v0_n[1] + h * grav[1] - cM * v0_k[1],
        v0_n[2] + h * grav[2] - cM * v0_k[2],
        v0_n[3]               - cM * v0_k[3],
        v0_n[4]               - cM * v0_k[4],
        v0_n[5]               - cM * v0_k[5],
        v1_n[0] + h * grav[0] - cM * v1_k[0],
        v1_n[1] + h * grav[1] - cM * v1_k[1],
        v1_n[2] + h * grav[2] - cM * v1_k[2],
        v1_n[3]               - cM * v1_k[3],
        v1_n[4]               - cM * v1_k[4],
        v1_n[5]               - cM * v1_k[5],
    };
    real_t v_k12[12] = {
        v0_k[0], v0_k[1], v0_k[2], v0_k[3], v0_k[4], v0_k[5],
        v1_k[0], v1_k[1], v1_k[2], v1_k[3], v1_k[4], v1_k[5],
    };
    for (int r = 0; r < 6; ++r) {
        real_t m_r0 = R(0.0), m_r1 = R(0.0);
        for (int c = 0; c < 6; ++c) {
            m_r0 += M00[r * 6 + c] * vg_net[c] + M01[r * 6 + c] * vg_net[6 + c];
            m_r1 += M01[c * 6 + r] * vg_net[c] + M11[r * 6 + c] * vg_net[6 + c];
        }
        real_t k_r0 = R(0.0), k_r1 = R(0.0);
        if (cDampK > R(0.0)) {
            for (int c = 0; c < 12; ++c) {
                k_r0 += K_mat[r * 12 + c] * v_k12[c];
                k_r1 += K_mat[(6 + r) * 12 + c] * v_k12[c];
            }
        }
        rhs0_out[r] = m_r0 + h * f_el[r]     - cDampK * k_r0;
        rhs1_out[r] = m_r1 + h * f_el[6 + r] - cDampK * k_r1;
    }

    real_t A_tot[144];
    real_t cK_tot = cDampK + cStiffK;
    for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < 6; ++c) {
            A_tot[r * 12 + c]             = cM * M00[r * 6 + c] + cK_tot * K_mat[r * 12 + c];
            A_tot[r * 12 + (6 + c)]       = cM * M01[r * 6 + c] + cK_tot * K_mat[r * 12 + (6 + c)];
            A_tot[(6 + r) * 12 + c]       = cM * M01[c * 6 + r] + cK_tot * K_mat[(6 + r) * 12 + c];
            A_tot[(6 + r) * 12 + (6 + c)] = cM * M11[r * 6 + c] + cK_tot * K_mat[(6 + r) * 12 + (6 + c)];
        }
    }

    if (use_kgeo) {
        real_t K_geo[144];
        beam_geometric_stiffness_from_kin(p0, q0_c, o0, p1, q1_c, o1, L, f_loc, kin, K_geo);
        for (int idx = 0; idx < 144; ++idx) A_tot[idx] += cStiffK * K_geo[idx];
    }

    if (project_spd) {
        real_t trace_A = R(0.0);
        for (int i = 0; i < 12; ++i) trace_A += A_tot[i * 12 + i];
#if FG_USE_FP64
        real_t eps_clamp = r_max(EPS_PIVOT * R(1e4), R(1e-11) * r_max(trace_A / R(12.0), R(0.0)));
#else
        real_t eps_clamp = r_max(EPS_PIVOT * R(1e4), R(1e-6) * r_max(trace_A / R(12.0), R(0.0)));
#endif
        if (!chol12_is_spd(A_tot, eps_clamp)) {
            sym12_project_spd(A_tot, eps_clamp);
        }
    }

    for (int r = 0; r < 6; ++r) {
        for (int c = 0; c < 6; ++c) {
            A00[r * 6 + c] = A_tot[r * 12 + c];
            A01[r * 6 + c] = A_tot[r * 12 + (6 + c)];
            A11[r * 6 + c] = A_tot[(6 + r) * 12 + (6 + c)];
        }
    }
}

// Legacy beam Newton velocity-residual correction helper (when FG_NEWTON_ITERS > 1 && !(FG_USE_STRAIN_JAC || FG_USE_KGEO))
__device__ __noinline__ void beam_elem_legacy_vk_residual_26(
    const real_t x0[7], const real_t x1[7],
    const real_t v0_k[6], const real_t v1_k[6],
    const real_t ca[7], bool has_ca,
    const real_t cb[7], bool has_cb,
    real_t L,
    const real_t K26[26], const real_t M26[26],
    real_t h, real_t e_scale, real_t rayleigh_alpha, real_t rayleigh_beta,
    real_t rhs0_io[6], real_t rhs1_io[6]
) {
    real_t p0[3], q0_c[4], o0[3], p1[3], q1_c[4], o1[3];
    resolve_beam_endpoints(x0, x1, ca, has_ca, cb, has_cb, p0, q0_c, o0, p1, q1_c, o1);
    real_t center[3], r_mid[4], Rm[9];
    midpoint_frame(p0, p1, q0_c, q1_c, L, center, r_mid);
    qto_mat(r_mid, Rm);

    real_t vk0[3] = {v0_k[0], v0_k[1], v0_k[2]};
    real_t vk1[3] = {v1_k[0], v1_k[1], v1_k[2]};
    if (has_ca) {
        real_t c0[3]; cross3(o0, v0_k + 3, c0);
        vk0[0] -= c0[0]; vk0[1] -= c0[1]; vk0[2] -= c0[2];
    }
    if (has_cb) {
        real_t c1[3]; cross3(o1, v1_k + 3, c1);
        vk1[0] -= c1[0]; vk1[1] -= c1[1]; vk1[2] -= c1[2];
    }
    real_t v_loc[12];
    for (int i = 0; i < 3; ++i) {
        v_loc[0 + i] = Rm[0 * 3 + i] * vk0[0]    + Rm[1 * 3 + i] * vk0[1]    + Rm[2 * 3 + i] * vk0[2];
        v_loc[3 + i] = Rm[0 * 3 + i] * v0_k[3]   + Rm[1 * 3 + i] * v0_k[4]   + Rm[2 * 3 + i] * v0_k[5];
        v_loc[6 + i] = Rm[0 * 3 + i] * vk1[0]    + Rm[1 * 3 + i] * vk1[1]    + Rm[2 * 3 + i] * vk1[2];
        v_loc[9 + i] = Rm[0 * 3 + i] * v1_k[3]   + Rm[1 * 3 + i] * v1_k[4]   + Rm[2 * 3 + i] * v1_k[5];
    }
    real_t mv[12], kv[12], dv_loc[12];
    matvec26(M26, v_loc, mv);
    matvec26(K26, v_loc, kv);
    real_t cM = R(1.0) + h * rayleigh_alpha;
    real_t cDampK = h * rayleigh_beta * e_scale;
    for (int k = 0; k < 12; ++k) dv_loc[k] = cM * mv[k] + cDampK * kv[k];

    real_t r0d[6], r1d[6];
    for (int i = 0; i < 3; ++i) {
        r0d[0 + i] = Rm[i * 3 + 0] * dv_loc[0] + Rm[i * 3 + 1] * dv_loc[1] + Rm[i * 3 + 2] * dv_loc[2];
        r0d[3 + i] = Rm[i * 3 + 0] * dv_loc[3] + Rm[i * 3 + 1] * dv_loc[4] + Rm[i * 3 + 2] * dv_loc[5];
        r1d[0 + i] = Rm[i * 3 + 0] * dv_loc[6] + Rm[i * 3 + 1] * dv_loc[7] + Rm[i * 3 + 2] * dv_loc[8];
        r1d[3 + i] = Rm[i * 3 + 0] * dv_loc[9] + Rm[i * 3 + 1] * dv_loc[10] + Rm[i * 3 + 2] * dv_loc[11];
    }
    if (has_ca) {
        real_t t0[3]; cross3(o0, r0d, t0);
        r0d[3] += t0[0]; r0d[4] += t0[1]; r0d[5] += t0[2];
    }
    if (has_cb) {
        real_t t1[3]; cross3(o1, r1d, t1);
        r1d[3] += t1[0]; r1d[4] += t1[1]; r1d[5] += t1[2];
    }
    for (int k = 0; k < 6; ++k) {
        rhs0_io[k] -= r0d[k];
        rhs1_io[k] -= r1d[k];
    }
}

// ---------------------------------------------------------------------------
// Joint Position-Constraint 12x12 Assembly Helper (Exact _assemble_pos_12x12)
// ---------------------------------------------------------------------------
__device__ __noinline__ void assemble_pos_12x12(
    const real_t arm_a[3], const real_t arm_b[3], bool has_arm_b,
    const real_t k_mat[9],
    real_t K_aa[36], real_t K_bb[36], real_t K_ab[36]
) {
    // K_aa = [[k, -k Sa], [Sa k, -Sa k Sa]]
    // K_bb = [[k, -k Sb], [Sb k, -Sb k Sb]] (zero rot blocks if !has_arm_b)
    // K_ab = [[-k, k Sb], [-Sa k, Sa k Sb]]
    #pragma unroll
    for (int i = 0; i < 36; ++i) { K_aa[i] = R(0.0); K_bb[i] = R(0.0); K_ab[i] = R(0.0); }

    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            real_t kv = k_mat[r * 3 + c];
            K_aa[r * 6 + c] = kv;
            K_bb[r * 6 + c] = kv;
            K_ab[r * 6 + c] = -kv;
        }
    }
    // K_aa: apply left Sa and right -Sa
    apply_clamp_congruence_6x6(K_aa, arm_a, true, arm_a, true);
    if (has_arm_b) {
        apply_clamp_congruence_6x6(K_bb, arm_b, true, arm_b, true);
    }
    // K_ab: left multiply by [[I, 0], [Sa, I]] and right multiply by [[I, -Sb], [0, I]]
    // Since K_ab[:3,:3] = -k:
    //   K_ab[3:,:3] = Sa (-k) = -Sa k
    //   K_ab[:3,3:] = (-k)(-Sb) = +k Sb
    //   K_ab[3:,3:] = (-Sa k)(-Sb) = +Sa k Sb
    apply_clamp_congruence_6x6(K_ab, arm_a, true, arm_b, has_arm_b);
}

// ---------------------------------------------------------------------------
// Unified AnisotropicPatchContact (Exact match to flexgraph/contact.py)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void safe_orthonormal_tangent_basis(
    const real_t normal_w[3],
    const real_t axle_w[3],
    const real_t fwd_hint_w[3],
    bool is_wheel,
    real_t forward[3],
    real_t lateral[3]
) {
    real_t alt[3] = {
        (r_abs(normal_w[0]) < R(0.9)) ? R(1.0) : R(0.0),
        (r_abs(normal_w[0]) < R(0.9)) ? R(0.0) : R(1.0),
        R(0.0)
    };
    real_t c_fb[3], fwd_fb[3];
    cross3(normal_w, alt, c_fb);
    unit3(c_fb, fwd_fb);

    real_t dn = dot3(fwd_hint_w, normal_w);
    real_t fp[3] = {fwd_hint_w[0] - dn * normal_w[0], fwd_hint_w[1] - dn * normal_w[1], fwd_hint_w[2] - dn * normal_w[2]};
    real_t pn = norm3(fp);
    real_t fwd_other[3];
    if (pn > R(1e-8)) {
        real_t inv = R(1.0) / r_max(pn, EPS_NORM);
        fwd_other[0] = fp[0] * inv; fwd_other[1] = fp[1] * inv; fwd_other[2] = fp[2] * inv;
    } else {
        fwd_other[0] = fwd_fb[0]; fwd_other[1] = fwd_fb[1]; fwd_other[2] = fwd_fb[2];
    }

    if (is_wheel) {
        real_t fw[3];
        cross3(normal_w, axle_w, fw);
        real_t wn = norm3(fw);
        if (wn > R(1e-8)) {
            real_t inv = R(1.0) / r_max(wn, EPS_NORM);
            forward[0] = fw[0] * inv; forward[1] = fw[1] * inv; forward[2] = fw[2] * inv;
        } else {
            forward[0] = fwd_other[0]; forward[1] = fwd_other[1]; forward[2] = fwd_other[2];
        }
    } else {
        forward[0] = fwd_other[0]; forward[1] = fwd_other[1]; forward[2] = fwd_other[2];
    }
    real_t lat_raw[3];
    cross3(normal_w, forward, lat_raw);
    unit3(lat_raw, lateral);
}

__device__ __noinline__ void eval_arpc_site_core(
    real_t pen,
    const real_t normal_w[3],
    const real_t vel_site[3],
    const real_t omega_owner[3],
    const real_t arm_w[3],
    const real_t rim_w[3],
    const real_t axle_w[3],
    const real_t fwd_hint_w[3],
    int mode_id,
    real_t radius_m,
    real_t patch_radius_m,
    real_t mu_fwd,
    real_t mu_rev,
    real_t mu_lat,
    real_t rolling,
    real_t wheel_mass_kg,
    real_t backlash_rad,
    real_t static_mu_ratio,
    real_t pivot_mu,
    real_t clutch_drag_nm,
    real_t hc_k,
    real_t hc_alpha,
    real_t soil_exp,
    real_t unload_ratio,
    real_t rut_relax_m,
    real_t rut_lat_k,
    bool use_kelvin_normal,
    bool implicit_contact,
    bool add_implicit_comp,
    real_t dt,
    // In/out persistent contact state
    real_t& st_rut,
    real_t st_mem[3],
    real_t& st_spin,
    real_t& st_angle,
    real_t& st_play,
    // Outputs
    real_t f_out[3],
    real_t t_out[3],
    real_t K_out[36],
    real_t& normal_out
) {
    bool is_wheel = (mode_id == 0);
    bool is_scale = (mode_id == 1);
    real_t forward[3], lateral[3];
    safe_orthonormal_tangent_basis(normal_w, axle_w, fwd_hint_w, is_wheel, forward, lateral);

    real_t vn = dot3(vel_site, normal_w);
    real_t v_tan0 = dot3(forward, vel_site);
    real_t v_tan1 = dot3(lateral, vel_site);
    real_t mem0 = dot3(forward, st_mem);
    real_t mem1 = dot3(lateral, st_mem);
    real_t v_horiz = r_hypot(v_tan0, v_tan1);

    // 1. Normal channel
    real_t normal = R(0.0), new_rut = R(0.0), kn_tan = R(0.0), cn_tan = R(0.0);
    bool active = false;
    if (use_kelvin_normal) {
        const real_t k_kn = R(5000.0), k_cn = R(8.0);
        real_t raw_n = k_kn * pen - k_cn * vn;
        active = (pen > R(0.0)) && (raw_n > R(0.0));
        if (active) {
            normal = raw_n;
            kn_tan = k_kn;
            cn_tan = k_cn;
        }
    } else {
        real_t pen_pos = r_max(pen, R(0.0));
        bool has_unload = (unload_ratio > R(1.0));
        real_t rut_rel = R(0.0);
        if (has_unload) {
            real_t inv_relax = R(1.0) / r_max(rut_relax_m, R(1e-6));
            rut_rel = st_rut * r_exp(-v_horiz * dt * inv_relax);
            real_t plastic_frac = R(1.0) - R(1.0) / r_max(unload_ratio, R(1.0));
            new_rut = r_max(rut_rel, plastic_frac * pen_pos);
        }
        bool in_contact = (pen > rut_rel) && (pen > R(0.0));
        real_t f_el = R(0.0), df_el = R(0.0);
        if (in_contact) {
            real_t pen_pm1 = r_pow(pen, soil_exp - R(1.0));
            real_t pen_pm2 = pen_pm1 / pen;
            real_t virgin_el = hc_k * pen * pen_pm1;
            real_t dpen = r_max(pen - rut_rel, R(0.0));
            real_t unload_el = unload_ratio * hc_k * dpen * pen_pm1;
            bool is_unload = has_unload && (unload_el < virgin_el);
            f_el = is_unload ? unload_el : virgin_el;
            df_el = is_unload
                        ? (unload_ratio * hc_k * (pen_pm1 + (soil_exp - R(1.0)) * dpen * pen_pm2))
                        : (soil_exp * hc_k * pen_pm1);
        }
        real_t damp_raw = R(1.0) - hc_alpha * vn;
        bool damp_pos = damp_raw > R(0.0);
        real_t damp_mult = damp_pos ? damp_raw : R(0.0);
        normal = f_el * damp_mult;
        active = (normal > R(0.0));
        if (in_contact && damp_pos) {
            kn_tan = df_el * damp_mult;
            cn_tan = f_el * hc_alpha;
        }
    }

    // 2. Tangential stick-slip & wheel/scale/pad branch
    const real_t k_t = R(2000.0);
    const real_t c_t = R(8.0);
    const real_t gain = k_t * dt + c_t;
    real_t base_f0 = -k_t * mem0 - gain * v_tan0;
    real_t base_f1 = -k_t * mem1 - gain * v_tan1;
    real_t smr_excess = r_max(static_mu_ratio - R(1.0), R(0.0));
    const real_t v_str = R(0.03);

    real_t tang0 = R(0.0), tang1 = R(0.0);
    real_t slip0 = R(0.0), slip1 = R(0.0);
    real_t k_t0 = R(0.0), k_t1 = R(0.0);
    bool sliding = false;
    real_t reaction_w = R(0.0);
    real_t next_spin = R(0.0), next_play = R(0.0);

    if (is_wheel) {
        real_t rad = r_max(radius_m, R(1e-6));
        real_t inertia = r_max(R(0.5) * wheel_mass_kg * rad * rad, R(1e-12));
        const real_t viscous = R(2.0e-6);
        real_t inv_dt_i = inertia / r_max(dt, R(1e-9));
        real_t denom_coup = inv_dt_i + rad * rad * gain + viscous;
        real_t denom_sat = inv_dt_i + viscous;
        real_t t0_clutch = r_max(clutch_drag_nm, R(0.0));
        real_t bl_t = r_max(backlash_rad, R(0.0));
        bool has_bl = (bl_t > R(0.0));
        real_t roll_lim = rolling * normal * rad + t0_clutch;
        real_t omega_min = has_bl ? (-st_play / r_max(dt, R(1e-9))) : R(0.0);

        real_t n_drive = inv_dt_i * st_spin - rad * base_f0;
        real_t drive_net = r_sign(n_drive) * r_max(r_abs(n_drive) - roll_lim, R(0.0));
        real_t omega_pre = r_max(drive_net / denom_coup, omega_min);
        real_t f0_w = base_f0 + gain * rad * omega_pre;
        real_t f1_w = base_f1;

        real_t v_slip_w = r_hypot(v_tan0 - rad * omega_pre, v_tan1);
        real_t r_vs = v_slip_w / v_str;
        real_t stribeck_w = R(1.0) + smr_excess * r_exp(-(r_vs * r_vs));
        real_t cap_w_f = mu_fwd * stribeck_w * normal;
        real_t cap_w_l = mu_lat * stribeck_w * normal;
        bool has_norm_w = (cap_w_f > EPS_NORM) && (cap_w_l > EPS_NORM);
        real_t ell_w = has_norm_w ? r_hypot(f0_w / r_max(cap_w_f, EPS_NORM), f1_w / r_max(cap_w_l, EPS_NORM)) : R(0.0);
        sliding = (!has_norm_w) || (ell_w > R(1.0));
        real_t scale_w = has_norm_w ? r_min(R(1.0), R(1.0) / r_max(ell_w, EPS_NORM)) : R(0.0);
        f0_w *= scale_w;
        f1_w *= scale_w;
        tang0 = f0_w; tang1 = f1_w;

        real_t n_drive_sat = inv_dt_i * st_spin - rad * f0_w;
        real_t drive_sat_net = r_sign(n_drive_sat) * r_max(r_abs(n_drive_sat) - roll_lim, R(0.0));
        real_t omega_w = r_max(drive_sat_net / denom_sat, omega_min);
        reaction_w = inv_dt_i * (omega_w - st_spin) + rad * f0_w;
        slip0 = v_tan0 - rad * omega_w;
        slip1 = v_tan1;
        real_t new_play_w = has_bl ? r_clamp(st_play + omega_w * dt, R(0.0), bl_t) : R(0.0);
        bool free_rolling = active && (r_abs(n_drive_sat) > roll_lim) && (omega_w > omega_min);
        real_t g_roll = gain * (denom_sat / denom_coup);
        k_t0 = active ? ((free_rolling ? g_roll : gain) * scale_w) : R(0.0);
        k_t1 = active ? (gain * scale_w) : R(0.0);

        // Airborne spin/play update (Option-1 T_0 braking)
        real_t spin_air;
        real_t play_air;
        if (t0_clutch > R(0.0)) {
            real_t n_air = inv_dt_i * st_spin;
            spin_air = r_max(r_sign(n_air) * r_max(r_abs(n_air) - t0_clutch, R(0.0)) / denom_sat, omega_min);
            play_air = has_bl ? r_clamp(st_play + spin_air * dt, R(0.0), bl_t) : R(0.0);
        } else {
            spin_air = st_spin * r_max(R(1.0) - dt * viscous / inertia, R(0.0));
            play_air = st_play;
        }
        next_spin = active ? omega_w : spin_air;
        next_play = active ? new_play_w : play_air;
    } else {
        real_t r_vh = v_horiz / v_str;
        real_t stribeck_s = R(1.0) + smr_excess * r_exp(-(r_vh * r_vh));
        real_t mu_long_s;
        if (is_scale) {
            real_t w_fwd = R(0.5) * (R(1.0) + r_tanh(-base_f0 / (R(0.05) * r_max(normal, R(1e-6)) + R(1e-6))));
            mu_long_s = (mu_rev + (mu_fwd - mu_rev) * w_fwd) * stribeck_s;
        } else {
            mu_long_s = mu_fwd * stribeck_s;
        }
        real_t cap_s_0 = r_max(mu_long_s * normal, EPS_NORM);
        real_t cap_s_1 = r_max(mu_lat * stribeck_s * normal, EPS_NORM);
        real_t ell_s = r_hypot(base_f0 / cap_s_0, base_f1 / cap_s_1);
        sliding = (ell_s > R(1.0));
        real_t scale_s = r_min(R(1.0), R(1.0) / r_max(ell_s, EPS_NORM));
        tang0 = base_f0 * scale_s;
        tang1 = base_f1 * scale_s;
        slip0 = v_tan0; slip1 = v_tan1;
        k_t0 = active ? (gain * scale_s) : R(0.0);
        k_t1 = active ? (gain * scale_s) : R(0.0);
        next_spin = R(0.0);
        next_play = R(0.0);
    }

    // Bekker lateral bulldozing rut wall resistance
    real_t rlk = r_max(rut_lat_k, R(0.0));
    real_t rut_active = (active && new_rut > R(0.0)) ? new_rut : R(0.0);
    if (rut_active > R(0.0) && rlk > R(0.0)) {
        real_t th_lat = r_tanh(v_tan1 / R(0.02));
        tang1 += -(rlk * rut_active) * th_lat;
        k_t1 += (rlk * rut_active / R(0.02)) * r_max(R(1.0) - th_lat * th_lat, R(0.0));
    }

    // Update persistent contact state
    if (active) {
        real_t mn0 = sliding ? (-(tang0 + c_t * slip0) / k_t) : (mem0 + dt * slip0);
        real_t mn1 = sliding ? (-(tang1 + c_t * slip1) / k_t) : (mem1 + dt * slip1);
        st_mem[0] = mn0 * forward[0] + mn1 * lateral[0];
        st_mem[1] = mn0 * forward[1] + mn1 * lateral[1];
        st_mem[2] = mn0 * forward[2] + mn1 * lateral[2];
    } else {
        st_mem[0] = R(0.0); st_mem[1] = R(0.0); st_mem[2] = R(0.0);
    }
    st_rut = new_rut;
    st_spin = next_spin;
    st_angle += dt * next_spin;
    st_play = next_play;
    normal_out = normal;

    // World force & torque
    real_t fw[3] = {R(0.0), R(0.0), R(0.0)};
    if (active) {
        fw[0] = tang0 * forward[0] + tang1 * lateral[0] + normal * normal_w[0];
        fw[1] = tang0 * forward[1] + tang1 * lateral[1] + normal * normal_w[1];
        fw[2] = tang0 * forward[2] + tang1 * lateral[2] + normal * normal_w[2];
    }
    real_t tw[3];
    if (is_wheel) {
        real_t rt[3], off_only[3], t_off[3];
        cross3(rim_w, fw, rt);
        off_only[0] = arm_w[0] - rim_w[0];
        off_only[1] = arm_w[1] - rim_w[1];
        off_only[2] = arm_w[2] - rim_w[2];
        cross3(off_only, fw, t_off);
        real_t rt_ax = dot3(rt, axle_w);
        real_t rw_act = active ? reaction_w : R(0.0);
        tw[0] = t_off[0] + rt[0] - axle_w[0] * rt_ax + rw_act * axle_w[0];
        tw[1] = t_off[1] + rt[1] - axle_w[1] * rt_ax + rw_act * axle_w[1];
        tw[2] = t_off[2] + rt[2] - axle_w[2] * rt_ax + rw_act * axle_w[2];
    } else {
        cross3(arm_w, fw, tw);
    }

    // Circular patch vertical pivot damping
    real_t omega_n = dot3(omega_owner, normal_w);
    real_t pr = r_max(patch_radius_m, R(0.0));
    real_t k_piv = R(0.0);
    if (active && pr > R(0.0)) {
        real_t piv_coeff = (R(2.0) / R(3.0)) * r_max(pivot_mu, R(0.0)) * pr * normal;
        real_t th_wz = r_tanh(omega_n / R(0.15));
        real_t tau_piv = -piv_coeff * th_wz;
        tw[0] += tau_piv * normal_w[0];
        tw[1] += tau_piv * normal_w[1];
        tw[2] += tau_piv * normal_w[2];
        k_piv = (piv_coeff / R(0.15)) * r_max(R(1.0) - th_wz * th_wz, R(0.0));
    }

    if (implicit_contact) {
        if (add_implicit_comp) {
            real_t f_comp[3] = {
                (k_t0 * v_tan0) * forward[0] + (k_t1 * v_tan1) * lateral[0] + (cn_tan * vn) * normal_w[0],
                (k_t0 * v_tan0) * forward[1] + (k_t1 * v_tan1) * lateral[1] + (cn_tan * vn) * normal_w[1],
                (k_t0 * v_tan0) * forward[2] + (k_t1 * v_tan1) * lateral[2] + (cn_tan * vn) * normal_w[2],
            };
            real_t t_comp[3];
            cross3(arm_w, f_comp, t_comp);
            t_comp[0] += (k_piv * omega_n) * normal_w[0];
            t_comp[1] += (k_piv * omega_n) * normal_w[1];
            t_comp[2] += (k_piv * omega_n) * normal_w[2];

            f_out[0] = fw[0] + f_comp[0]; f_out[1] = fw[1] + f_comp[1]; f_out[2] = fw[2] + f_comp[2];
            t_out[0] = tw[0] + t_comp[0]; t_out[1] = tw[1] + t_comp[1]; t_out[2] = tw[2] + t_comp[2];
        } else {
            f_out[0] = fw[0]; f_out[1] = fw[1]; f_out[2] = fw[2];
            t_out[0] = tw[0]; t_out[1] = tw[1]; t_out[2] = tw[2];
        }

        real_t k_n_eff = dt * kn_tan + cn_tan;
        real_t D_f[9];
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                D_f[r * 3 + c] = dt * (
                    k_n_eff * normal_w[r] * normal_w[c]
                    + k_t0 * forward[r] * forward[c]
                    + k_t1 * lateral[r] * lateral[c]
                );
            }
        }
        #pragma unroll
        for (int i = 0; i < 36; ++i) K_out[i] = R(0.0);
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                K_out[r * 6 + c] = D_f[r * 3 + c];
            }
        }
        apply_clamp_congruence_6x6(K_out, arm_w, true, arm_w, true);
        real_t dkp = dt * k_piv;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                K_out[(3 + r) * 6 + (3 + c)] += dkp * normal_w[r] * normal_w[c];
            }
        }
    } else {
        f_out[0] = fw[0]; f_out[1] = fw[1]; f_out[2] = fw[2];
        t_out[0] = tw[0]; t_out[1] = tw[1]; t_out[2] = tw[2];
    }
}

__device__ __forceinline__ void eval_arpc_site(
    real_t pen,
    const real_t normal_w[3],
    const real_t vel_site[3],
    const real_t omega_owner[3],
    const real_t arm_w[3],
    const real_t rim_w[3],
    const real_t axle_w[3],
    const real_t fwd_hint_w[3],
    int mode_id,
    real_t radius_m,
    real_t patch_radius_m,
    real_t mu_fwd,
    real_t mu_rev,
    real_t mu_lat,
    real_t rolling,
    real_t wheel_mass_kg,
    real_t backlash_rad,
    real_t static_mu_ratio,
    real_t pivot_mu,
    real_t clutch_drag_nm,
    real_t hc_k,
    real_t hc_alpha,
    real_t soil_exp,
    real_t unload_ratio,
    real_t rut_relax_m,
    real_t rut_lat_k,
    bool use_kelvin_normal,
    bool implicit_contact,
    real_t dt,
    real_t& st_rut,
    real_t st_mem[3],
    real_t& st_spin,
    real_t& st_angle,
    real_t& st_play,
    real_t f_out[3],
    real_t t_out[3],
    real_t K_out[36],
    real_t& normal_out
) {
    eval_arpc_site_core(
        pen, normal_w, vel_site, omega_owner, arm_w, rim_w, axle_w, fwd_hint_w,
        mode_id, radius_m, patch_radius_m, mu_fwd, mu_rev, mu_lat, rolling,
        wheel_mass_kg, backlash_rad, static_mu_ratio, pivot_mu, clutch_drag_nm,
        hc_k, hc_alpha, soil_exp, unload_ratio, rut_relax_m, rut_lat_k,
        use_kelvin_normal, implicit_contact, true, dt,
        st_rut, st_mem, st_spin, st_angle, st_play,
        f_out, t_out, K_out, normal_out
    );
}

__device__ __forceinline__ void eval_arpc_site_newton(
    real_t pen,
    const real_t normal_w[3],
    const real_t vel_site[3],
    const real_t omega_owner[3],
    const real_t arm_w[3],
    const real_t rim_w[3],
    const real_t axle_w[3],
    const real_t fwd_hint_w[3],
    int mode_id,
    real_t radius_m,
    real_t patch_radius_m,
    real_t mu_fwd,
    real_t mu_rev,
    real_t mu_lat,
    real_t rolling,
    real_t wheel_mass_kg,
    real_t backlash_rad,
    real_t static_mu_ratio,
    real_t pivot_mu,
    real_t clutch_drag_nm,
    real_t hc_k,
    real_t hc_alpha,
    real_t soil_exp,
    real_t unload_ratio,
    real_t rut_relax_m,
    real_t rut_lat_k,
    bool use_kelvin_normal,
    bool implicit_contact,
    real_t dt,
    real_t& st_rut,
    real_t st_mem[3],
    real_t& st_spin,
    real_t& st_angle,
    real_t& st_play,
    real_t f_out[3],
    real_t t_out[3],
    real_t K_out[36],
    real_t& normal_out
) {
    eval_arpc_site_core(
        pen, normal_w, vel_site, omega_owner, arm_w, rim_w, axle_w, fwd_hint_w,
        mode_id, radius_m, patch_radius_m, mu_fwd, mu_rev, mu_lat, rolling,
        wheel_mass_kg, backlash_rad, static_mu_ratio, pivot_mu, clutch_drag_nm,
        hc_k, hc_alpha, soil_exp, unload_ratio, rut_relax_m, rut_lat_k,
        use_kelvin_normal, implicit_contact, false, dt,
        st_rut, st_mem, st_spin, st_angle, st_play,
        f_out, t_out, K_out, normal_out
    );
}

// ---------------------------------------------------------------------------
// SDF Primitive Evaluators (Exact match to flexgraph/sdf_world.py)
// ---------------------------------------------------------------------------
struct SdfHit {
    real_t phi;
    real_t normal[3];
    real_t arc_s;
    real_t tangent[3];
    int mat_id;
};

__device__ __forceinline__ SdfHit sdf_empty(real_t px, real_t py, real_t pz) {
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
    real_t rx = px - cx, ry = py - cy, rz = pz - cz;
    real_t qx = r_abs(rx) - bx, qy = r_abs(ry) - by, qz = r_abs(rz) - bz;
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
    real_t u = r_clamp((apx * abx + apy * aby + apz * abz) / ab_len2, R(0.0), R(1.0));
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
    real_t ax[3] = {axx, axy, axz};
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
    real_t dx = r_dist - rad;
    real_t dy = r_abs(z_loc) - half_h;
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
    h.arc_s = z_loc + half_h;
    h.tangent[0] = ax[0]; h.tangent[1] = ax[1]; h.tangent[2] = ax[2];
    h.mat_id = mat_id;
    return h;
}

__device__ __noinline__ SdfHit sdf_spline_tube(
    real_t px, real_t py, real_t pz,
    const real_t* seg_data,  // K segments * 13: [ax,ay,az, abx,aby,abz, len2, tx,ty,tz, arc0, arc1, r0, r1] -> 14 per seg
    int K, real_t total_len, real_t funnel_len, real_t funnel_flare,
    int mat_id, bool active_window_only
) {
    int best_idx = 0;
    real_t best_d2 = R(1e30);
    real_t best_u = R(0.0), best_uraw = R(0.0);
    real_t best_diff[3] = {R(0.0), R(0.0), R(0.0)};
    for (int k = 0; k < K; ++k) {
        const real_t* s = seg_data + k * 14;
        real_t apx = px - s[0], apy = py - s[1], apz = pz - s[2];
        real_t uraw = (apx * s[3] + apy * s[4] + apz * s[5]) / s[6];
        real_t u = r_clamp(uraw, R(0.0), R(1.0));
        real_t dx = apx - u * s[3], dy = apy - u * s[4], dz = apz - u * s[5];
        real_t d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < best_d2) {
            best_d2 = d2;
            best_idx = k;
            best_u = u;
            best_uraw = uraw;
            best_diff[0] = dx; best_diff[1] = dy; best_diff[2] = dz;
        }
    }
    const real_t* sb = seg_data + best_idx * 14;
    real_t tan_b[3] = {sb[7], sb[8], sb[9]};
    real_t arc_s = sb[10] + best_u * (sb[11] - sb[10]);
    real_t r_loc = (R(1.0) - best_u) * sb[12] + best_u * sb[13];
    if (funnel_len > R(1e-6) && funnel_flare > R(0.0)) {
        real_t s_in = R(1.0) - r_clamp(arc_s / funnel_len, R(0.0), R(1.0));
        real_t s_out = R(1.0) - r_clamp((total_len - arc_s) / funnel_len, R(0.0), R(1.0));
        r_loc += funnel_flare * (s_in * s_in + s_out * s_out);
    }
    real_t proj = dot3(best_diff, tan_b);
    real_t rad_v[3] = {
        best_diff[0] - proj * tan_b[0],
        best_diff[1] - proj * tan_b[1],
        best_diff[2] - proj * tan_b[2],
    };
    real_t r_dist = norm3(rad_v);
    SdfHit h;
    if (r_dist < R(1e-11)) {
        h.normal[0] = R(0.0); h.normal[1] = R(0.0); h.normal[2] = R(1.0);
    } else {
        real_t inv = R(-1.0) / r_max(r_dist, EPS_SAFE);
        h.normal[0] = rad_v[0] * inv; h.normal[1] = rad_v[1] * inv; h.normal[2] = rad_v[2] * inv;
    }
    h.phi = r_loc - r_dist;
    if (active_window_only && ((best_idx == 0 && best_uraw < R(0.0)) || (best_idx == K - 1 && best_uraw > R(1.0)))) {
        h.phi = R(1e3);
    }
    h.arc_s = arc_s;
    h.tangent[0] = tan_b[0]; h.tangent[1] = tan_b[1]; h.tangent[2] = tan_b[2];
    h.mat_id = mat_id;
    return h;
}

__device__ __forceinline__ SdfHit sdf_union(const SdfHit& a, const SdfHit& b) {
    return (b.phi < a.phi) ? b : a;
}

__device__ __forceinline__ SdfHit sdf_smooth_union(const SdfHit& a, const SdfHit& b, real_t k) {
    if (k <= R(1e-9)) return sdf_union(a, b);
    real_t hf = r_clamp(R(0.5) + R(0.5) * (b.phi - a.phi) / k, R(0.0), R(1.0));
    SdfHit out = (a.phi < b.phi) ? a : b;
    out.phi = b.phi * (R(1.0) - hf) + a.phi * hf - k * hf * (R(1.0) - hf);
    real_t nraw[3] = {
        (R(1.0) - hf) * b.normal[0] + hf * a.normal[0],
        (R(1.0) - hf) * b.normal[1] + hf * a.normal[1],
        (R(1.0) - hf) * b.normal[2] + hf * a.normal[2],
    };
    unit3(nraw, out.normal);
    return out;
}

__device__ __forceinline__ SdfHit sdf_difference(const SdfHit& base, const SdfHit& cut) {
    real_t neg_b = -cut.phi;
    if (neg_b > base.phi) {
        SdfHit out = cut;
        out.phi = neg_b;
        out.normal[0] = -cut.normal[0];
        out.normal[1] = -cut.normal[1];
        out.normal[2] = -cut.normal[2];
        return out;
    }
    return base;
}

__device__ __forceinline__ SdfHit sdf_intersection(const SdfHit& a, const SdfHit& b) {
    return (b.phi > a.phi) ? b : a;
}
