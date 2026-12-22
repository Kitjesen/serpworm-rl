// Standalone Strict-IEEE NVRTC CUDA C++ SolverImplicitMPM Kernels (FlexGraph-Newton v5).
// Compile with `-DFG_USE_FP64=1` (FP64) or `-DFG_USE_FP64=0` (FP32); do NOT pass `--use_fast_math`.
// All particle and grid indexing uses 64-bit `uint64_t` (`size_t`) to prevent 32-bit overflow.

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
#define r_rsqrt(x) rsqrt(x)
#define r_exp(x) exp(x)
#define r_log(x) log(x)
#define r_pow(a, b) pow(a, b)
#define r_floor(x) floor(x)
#define r_abs(x) fabs(x)
#define r_max(a, b) fmax(a, b)
#define r_min(a, b) fmin(a, b)
#define r_isfinite(x) isfinite(x)
#define IMPM_EPS_SAFE 1e-12
#define IMPM_EPS_NORM 1e-15
#define IMPM_J_TOL 1e-12
#define IMPM_J_EPS 1e-20
#define IMPM_MAX_SWEEPS 10
#else
typedef float real_t;
#define R(x) ((float)(x))
#define r_sqrt(x) sqrtf(x)
#define r_rsqrt(x) rsqrtf(x)
#define r_exp(x) expf(x)
#define r_log(x) logf(x)
#define r_pow(a, b) powf(a, b)
#define r_floor(x) floorf(x)
#define r_abs(x) fabsf(x)
#define r_max(a, b) fmaxf(a, b)
#define r_min(a, b) fminf(a, b)
#define r_isfinite(x) isfinite(x)
#define IMPM_EPS_SAFE 1e-9f
#define IMPM_EPS_NORM 1e-12f
#define IMPM_J_TOL 1e-6f
#define IMPM_J_EPS 1e-12f
#define IMPM_MAX_SWEEPS 5
#endif

__device__ __forceinline__ real_t impm_clamp(real_t x, real_t lo, real_t hi) {
    return r_min(r_max(x, lo), hi);
}

__device__ __forceinline__ void impm_atomic_add(real_t* addr, real_t val) {
    if (!r_isfinite(val) || val == R(0.0)) return;
#if FG_USE_FP64
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 600
    unsigned long long* addr_ull = reinterpret_cast<unsigned long long*>(addr);
    unsigned long long old = *addr_ull;
    unsigned long long assumed;
    do {
        assumed = old;
        old = atomicCAS(
            addr_ull,
            assumed,
            __double_as_longlong(val + __longlong_as_double(assumed))
        );
    } while (assumed != old);
#else
    atomicAdd(addr, val);
#endif
#else
    atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ real_t impm_dot3(const real_t a[3], const real_t b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

__device__ __forceinline__ void impm_cross3(const real_t a[3], const real_t b[3], real_t out[3]) {
    real_t x = a[1] * b[2] - a[2] * b[1];
    real_t y = a[2] * b[0] - a[0] * b[2];
    real_t z = a[0] * b[1] - a[1] * b[0];
    out[0] = x; out[1] = y; out[2] = z;
}

__device__ __forceinline__ real_t impm_norm3(const real_t a[3]) {
    return r_sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
}

__device__ __forceinline__ void impm_unit3(const real_t a[3], real_t out[3]) {
    real_t n = impm_norm3(a);
    real_t inv = R(1.0) / r_max(n, IMPM_EPS_NORM);
    out[0] = a[0] * inv; out[1] = a[1] * inv; out[2] = a[2] * inv;
}

__device__ __forceinline__ void impm_swap_cols(real_t n2[3], real_t B[9], real_t V[9], int a, int b) {
    real_t tmp = n2[a]; n2[a] = n2[b]; n2[b] = tmp;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        real_t tb = B[r * 3 + a]; B[r * 3 + a] = B[r * 3 + b]; B[r * 3 + b] = -tb;
        real_t tv = V[r * 3 + a]; V[r * 3 + a] = V[r * 3 + b]; V[r * 3 + b] = -tv;
    }
}

// Signed 3x3 SVD via Jacobi eigendecomposition of S = F^T F + Gram-Schmidt (det(U)=det(V)=+1).
// Includes f_max prescaling to prevent overflow/underflow in F^T F.
__device__ __noinline__ void impm_svd3x3(const real_t F_in[9], real_t U[9], real_t sig[3], real_t V[9]) {
    real_t f_max = R(0.0);
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        real_t ak = r_abs(F_in[k]);
        if (ak > f_max) f_max = ak;
    }
    if (!r_isfinite(f_max) || f_max <= R(0.0)) {
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            U[k] = R(0.0);
            V[k] = R(0.0);
        }
        U[0] = R(1.0); U[4] = R(1.0); U[8] = R(1.0);
        V[0] = R(1.0); V[4] = R(1.0); V[8] = R(1.0);
        sig[0] = R(0.0); sig[1] = R(0.0); sig[2] = R(0.0);
        return;
    }
    real_t inv_fmax = R(1.0) / f_max;
    real_t F[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) F[k] = F_in[k] * inv_fmax;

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
    for (int sweep = 0; sweep < IMPM_MAX_SWEEPS; ++sweep) {
        bool changed = false;
        for (int m = 0; m < 3; ++m) {
            int p = pairs[m][0];
            int q = pairs[m][1];
            int k = 3 - p - q;
            real_t spq = S[p * 3 + q];
            real_t spp = S[p * 3 + p];
            real_t sqq = S[q * 3 + q];
            if (r_abs(spq) <= IMPM_J_TOL * (r_abs(spp) + r_abs(sqq) + IMPM_J_EPS)) continue;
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

    if (n2[0] < n2[1]) impm_swap_cols(n2, B, V, 0, 1);
    if (n2[1] < n2[2]) impm_swap_cols(n2, B, V, 1, 2);
    if (n2[0] < n2[1]) impm_swap_cols(n2, B, V, 0, 1);

    real_t b0[3] = {B[0], B[3], B[6]};
    real_t b1[3] = {B[1], B[4], B[7]};
    real_t b2[3] = {B[2], B[5], B[8]};

    real_t u0[3], u1[3], u2[3];
    real_t s0 = r_sqrt(r_max(n2[0], R(0.0)));
    if (s0 > R(1e-10)) {
        real_t inv0 = R(1.0) / s0;
        u0[0] = b0[0] * inv0; u0[1] = b0[1] * inv0; u0[2] = b0[2] * inv0;

        real_t d01 = impm_dot3(u0, b1);
        real_t b1p[3] = {b1[0] - d01 * u0[0], b1[1] - d01 * u0[1], b1[2] - d01 * u0[2]};
        real_t s1p = impm_norm3(b1p);
        if (s1p > R(1e-10)) {
            real_t inv1 = R(1.0) / s1p;
            u1[0] = b1p[0] * inv1; u1[1] = b1p[1] * inv1; u1[2] = b1p[2] * inv1;
        } else {
            real_t ax[3] = {R(0.0), R(0.0), R(0.0)};
            real_t a0 = r_abs(u0[0]), a1 = r_abs(u0[1]), a2 = r_abs(u0[2]);
            if (a0 <= a1 && a0 <= a2) ax[0] = R(1.0);
            else if (a1 <= a2) ax[1] = R(1.0);
            else ax[2] = R(1.0);
            real_t proj = impm_dot3(ax, u0);
            real_t raw[3] = {ax[0] - proj * u0[0], ax[1] - proj * u0[1], ax[2] - proj * u0[2]};
            impm_unit3(raw, u1);
        }
        impm_cross3(u0, u1, u2);
        sig[0] = impm_dot3(u0, b0);
        sig[1] = impm_dot3(u1, b1);
        sig[2] = impm_dot3(u2, b2);
    } else {
        u0[0] = R(1.0); u0[1] = R(0.0); u0[2] = R(0.0);
        u1[0] = R(0.0); u1[1] = R(1.0); u1[2] = R(0.0);
        u2[0] = R(0.0); u2[1] = R(0.0); u2[2] = R(1.0);
        sig[0] = R(0.0); sig[1] = R(0.0); sig[2] = R(0.0);
    }

    U[0] = u0[0]; U[1] = u1[0]; U[2] = u2[0];
    U[3] = u0[1]; U[4] = u1[1]; U[5] = u2[1];
    U[6] = u0[2]; U[7] = u1[2]; U[8] = u2[2];
    sig[0] *= f_max;
    sig[1] *= f_max;
    sig[2] *= f_max;
}

// Compute first Piola-Kirchhoff stress P, updated (F_out, vc_out), and SPD tangent moduli (mu_s, lam_s).
// mat_mode: 0=DruckerPrager, 1=Snow, 2=VonMises, 3=Fluid, 4=Corotated.
__device__ __forceinline__ void impm_eval_stress_pk(
    int mat_mode,
    const real_t F_tr[9],
    const real_t L_grad[9],
    real_t mu, real_t lam,
    real_t alpha_dp, real_t cohesion_c,
    real_t snow_theta_c, real_t snow_theta_s, real_t snow_hardening,
    real_t yield_stress_pa,
    real_t fluid_bulk, real_t fluid_gamma, real_t fluid_visc,
    real_t dt,
    real_t vc_in,
    real_t* vc_out,
    real_t F_out[9],
    real_t P_out[9],
    real_t* mu_spd,
    real_t* lam_spd
) {
    real_t F_safe[9];
    bool ok = true;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        if (!r_isfinite(F_tr[k])) ok = false;
    }
    if (ok) {
        #pragma unroll
        for (int k = 0; k < 9; ++k) F_safe[k] = F_tr[k];
    } else {
        #pragma unroll
        for (int k = 0; k < 9; ++k) F_safe[k] = R(0.0);
        F_safe[0] = R(1.0); F_safe[4] = R(1.0); F_safe[8] = R(1.0);
    }
    real_t L_safe[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) L_safe[k] = r_isfinite(L_grad[k]) ? L_grad[k] : R(0.0);
    real_t vc_safe = r_isfinite(vc_in) ? vc_in : R(0.0);

    if (mat_mode == 3) {
        real_t det_F = F_safe[0] * (F_safe[4] * F_safe[8] - F_safe[5] * F_safe[7])
                     - F_safe[1] * (F_safe[3] * F_safe[8] - F_safe[5] * F_safe[6])
                     + F_safe[2] * (F_safe[3] * F_safe[7] - F_safe[4] * F_safe[6]);
        if (!r_isfinite(det_F)) det_F = R(1.0);
        real_t J_f = impm_clamp(det_F, R(0.2), R(5.0));
        real_t s_iso = r_pow(J_f, R(1.0) / R(3.0));
        #pragma unroll
        for (int k = 0; k < 9; ++k) F_out[k] = R(0.0);
        F_out[0] = s_iso; F_out[4] = s_iso; F_out[8] = s_iso;
        *vc_out = R(0.0);

        real_t j_pow = r_pow(J_f, -fluid_gamma);
        real_t raw_p = fluid_bulk * (j_pow - R(1.0));
        real_t p = (r_isfinite(raw_p) && raw_p > R(0.0)) ? raw_p : R(0.0);
        real_t visc = J_f * fluid_visc;
        real_t p_vol = -J_f * p;
        real_t tau00 = p_vol + visc * (L_safe[0] + L_safe[0]);
        real_t tau11 = p_vol + visc * (L_safe[4] + L_safe[4]);
        real_t tau22 = p_vol + visc * (L_safe[8] + L_safe[8]);
        real_t tau01 = visc * (L_safe[1] + L_safe[3]);
        real_t tau02 = visc * (L_safe[2] + L_safe[6]);
        real_t tau12 = visc * (L_safe[5] + L_safe[7]);
        real_t inv_s = R(1.0) / r_max(s_iso, IMPM_EPS_SAFE);
        P_out[0] = tau00 * inv_s; P_out[1] = tau01 * inv_s; P_out[2] = tau02 * inv_s;
        P_out[3] = tau01 * inv_s; P_out[4] = tau11 * inv_s; P_out[5] = tau12 * inv_s;
        P_out[6] = tau02 * inv_s; P_out[7] = tau12 * inv_s; P_out[8] = tau22 * inv_s;
        *mu_spd = r_max(visc / r_max(dt, IMPM_EPS_SAFE), R(0.0));
        *lam_spd = (raw_p >= R(0.0) && r_isfinite(j_pow))
            ? r_max(J_f * fluid_bulk * fluid_gamma * j_pow, R(0.0))
            : R(0.0);
        return;
    }

    real_t U[9], s[3], V[9];
    impm_svd3x3(F_safe, U, s, V);

    if (mat_mode == 0) {
        real_t e[3];
        #pragma unroll
        for (int k = 0; k < 3; ++k) e[k] = r_log(impm_clamp(s[k], R(0.25), R(4.0)));
        real_t tr_e = e[0] + e[1] + e[2];
        real_t vc_shift = vc_safe * (R(1.0) / R(3.0));
        real_t e_sh[3] = {e[0] + vc_shift, e[1] + vc_shift, e[2] + vc_shift};
        real_t tr_eff = tr_e + vc_safe;
        real_t mean_e = tr_eff * (R(1.0) / R(3.0));
        real_t eh[3] = {e_sh[0] - mean_e, e_sh[1] - mean_e, e_sh[2] - mean_e};
        real_t norm_eh = r_sqrt(eh[0] * eh[0] + eh[1] * eh[1] + eh[2] * eh[2]);

        real_t ep[3];
        real_t vc_new = R(0.0);
        if (tr_eff > cohesion_c) {
            real_t c3 = cohesion_c * (R(1.0) / R(3.0));
            ep[0] = c3; ep[1] = c3; ep[2] = c3;
            vc_new = impm_clamp(tr_eff - cohesion_c, R(0.0), R(1.5));
        } else {
            real_t k_vol = (R(3.0) * lam + R(2.0) * mu) / r_max(R(2.0) * mu, IMPM_EPS_SAFE);
            real_t dg = norm_eh + k_vol * alpha_dp * (tr_eff - cohesion_c);
            if (dg <= R(0.0)) {
                ep[0] = e_sh[0]; ep[1] = e_sh[1]; ep[2] = e_sh[2];
            } else if (norm_eh > R(1e-10)) {
                real_t sc = dg / norm_eh;
                ep[0] = e_sh[0] - sc * eh[0];
                ep[1] = e_sh[1] - sc * eh[1];
                ep[2] = e_sh[2] - sc * eh[2];
            } else {
                real_t c3 = cohesion_c * (R(1.0) / R(3.0));
                ep[0] = c3; ep[1] = c3; ep[2] = c3;
            }
        }
        *vc_out = vc_new;
        real_t sp[3] = {r_exp(ep[0]), r_exp(ep[1]), r_exp(ep[2])};
        real_t tr_ep = ep[0] + ep[1] + ep[2];
        real_t pk[3] = {
            (R(2.0) * mu * ep[0] + lam * tr_ep) / sp[0],
            (R(2.0) * mu * ep[1] + lam * tr_ep) / sp[1],
            (R(2.0) * mu * ep[2] + lam * tr_ep) / sp[2],
        };
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                F_out[r * 3 + c] = U[r * 3 + 0] * sp[0] * V[c * 3 + 0]
                                 + U[r * 3 + 1] * sp[1] * V[c * 3 + 1]
                                 + U[r * 3 + 2] * sp[2] * V[c * 3 + 2];
                P_out[r * 3 + c] = U[r * 3 + 0] * pk[0] * V[c * 3 + 0]
                                 + U[r * 3 + 1] * pk[1] * V[c * 3 + 1]
                                 + U[r * 3 + 2] * pk[2] * V[c * 3 + 2];
            }
        }
        *mu_spd = r_max(mu, R(0.0));
        *lam_spd = r_max(lam, R(0.0));
        return;
    }

    if (mat_mode == 1 || mat_mode == 4) {
        real_t sp[3] = {s[0], s[1], s[2]};
        real_t mu_eff = mu;
        real_t lam_eff = lam;
        bool reconstruct_F = (mat_mode == 1);
        if (mat_mode == 1) {
            real_t s_min = r_max(R(1.0) - snow_theta_c, R(1e-4));
            real_t s_max = r_max(R(1.0) + snow_theta_s, s_min);
            #pragma unroll
            for (int k = 0; k < 3; ++k) sp[k] = impm_clamp(sp[k], s_min, s_max);
            real_t jp_in = r_exp(impm_clamp(vc_safe, R(-2.3025850929940457), R(2.3025850929940457)));
            real_t ratio = (r_max(s[0], R(1e-4)) / sp[0])
                         * (r_max(s[1], R(1e-4)) / sp[1])
                         * (r_max(s[2], R(1e-4)) / sp[2]);
            real_t jp_new = impm_clamp(jp_in * ratio, R(0.1), R(10.0));
            *vc_out = r_log(jp_new);
            real_t hard = r_exp(impm_clamp(snow_hardening * (R(1.0) - jp_new), R(-5.0), R(5.0)));
            mu_eff = mu * hard;
            lam_eff = lam * hard;
        } else {
            *vc_out = vc_safe;
        }
        real_t J = sp[0] * sp[1] * sp[2];
        real_t lam_jm1 = lam_eff * (J - R(1.0));
        real_t pk[3] = {
            R(2.0) * mu_eff * (sp[0] - R(1.0)) + lam_jm1 * (sp[1] * sp[2]),
            R(2.0) * mu_eff * (sp[1] - R(1.0)) + lam_jm1 * (sp[0] * sp[2]),
            R(2.0) * mu_eff * (sp[2] - R(1.0)) + lam_jm1 * (sp[0] * sp[1]),
        };
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                F_out[r * 3 + c] = reconstruct_F
                    ? (U[r * 3 + 0] * sp[0] * V[c * 3 + 0]
                     + U[r * 3 + 1] * sp[1] * V[c * 3 + 1]
                     + U[r * 3 + 2] * sp[2] * V[c * 3 + 2])
                    : F_safe[r * 3 + c];
                P_out[r * 3 + c] = U[r * 3 + 0] * pk[0] * V[c * 3 + 0]
                                 + U[r * 3 + 1] * pk[1] * V[c * 3 + 1]
                                 + U[r * 3 + 2] * pk[2] * V[c * 3 + 2];
            }
        }
        *mu_spd = r_max(mu_eff, R(0.0));
        *lam_spd = r_max(lam_eff, R(0.0));
        return;
    }

    // mat_mode == 2: J2 Von Mises Hencky elastoplasticity
    real_t e[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) e[k] = r_log(impm_clamp(s[k], R(0.1), R(10.0)));
    real_t mean_e = (e[0] + e[1] + e[2]) * (R(1.0) / R(3.0));
    real_t e_dev[3] = {e[0] - mean_e, e[1] - mean_e, e[2] - mean_e};
    real_t norm_dev = r_sqrt(e_dev[0] * e_dev[0] + e_dev[1] * e_dev[1] + e_dev[2] * e_dev[2]);
    const real_t sqrt_2_3 = R(0.81649658092772603273);
    real_t k_yield = sqrt_2_3 * yield_stress_pa / r_max(R(2.0) * mu, IMPM_EPS_SAFE);
    real_t dg = norm_dev - k_yield;
    real_t ep[3] = {e[0], e[1], e[2]};
    if (dg > R(0.0) && norm_dev > IMPM_EPS_SAFE) {
        real_t sc = dg / norm_dev;
        ep[0] -= sc * e_dev[0];
        ep[1] -= sc * e_dev[1];
        ep[2] -= sc * e_dev[2];
    }
    *vc_out = R(0.0);
    real_t sp[3] = {r_exp(ep[0]), r_exp(ep[1]), r_exp(ep[2])};
    real_t tr_ep = ep[0] + ep[1] + ep[2];
    real_t pk[3] = {
        (R(2.0) * mu * ep[0] + lam * tr_ep) / sp[0],
        (R(2.0) * mu * ep[1] + lam * tr_ep) / sp[1],
        (R(2.0) * mu * ep[2] + lam * tr_ep) / sp[2],
    };
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            F_out[r * 3 + c] = U[r * 3 + 0] * sp[0] * V[c * 3 + 0]
                             + U[r * 3 + 1] * sp[1] * V[c * 3 + 1]
                             + U[r * 3 + 2] * sp[2] * V[c * 3 + 2];
            P_out[r * 3 + c] = U[r * 3 + 0] * pk[0] * V[c * 3 + 0]
                             + U[r * 3 + 1] * pk[1] * V[c * 3 + 1]
                             + U[r * 3 + 2] * pk[2] * V[c * 3 + 2];
        }
    }
    *mu_spd = r_max(mu, R(0.0));
    *lam_spd = r_max(lam, R(0.0));
}

__device__ __forceinline__ uint64_t impm_node_idx(
    int64_t ix, int64_t iy, int64_t iz,
    uint64_t ny, uint64_t nz
) {
    return ((uint64_t)ix * ny + (uint64_t)iy) * nz + (uint64_t)iz;
}

__device__ __forceinline__ void impm_bspline_1d(real_t fx, real_t w[3], real_t dw[3], real_t inv_dx) {
    real_t t0 = R(1.5) - fx;
    real_t t1 = fx - R(1.0);
    real_t t2 = fx - R(0.5);
    w[0] = R(0.5) * t0 * t0;
    w[1] = R(0.75) - t1 * t1;
    w[2] = R(0.5) * t2 * t2;
    dw[0] = -t0 * inv_dx;
    dw[1] = -R(2.0) * t1 * inv_dx;
    dw[2] = t2 * inv_dx;
}

__device__ __forceinline__ void impm_project_ground_node(
    real_t z_pos,
    real_t ground_z,
    real_t ground_mu,
    int enforce_ground,
    real_t v[3]
) {
    if (!enforce_ground) return;
    if (z_pos <= ground_z + R(1e-9) && v[2] < R(0.0)) {
        real_t dvn = -v[2];
        v[2] = R(0.0);
        real_t vt = r_sqrt(v[0] * v[0] + v[1] * v[1]);
        if (vt > IMPM_EPS_SAFE) {
            real_t drop = r_min(vt, ground_mu * dvn);
            real_t scale = (vt - drop) / vt;
            v[0] *= scale;
            v[1] *= scale;
        }
    }
}

extern "C" {

// Zero all dense grid buffers using 64-bit indexing.
__global__ void impm_zero_grid_kernel(
    uint64_t n_nodes,
    real_t* __restrict__ g_mass,
    real_t* __restrict__ g_mom,
    real_t* __restrict__ g_v,
    real_t* __restrict__ g_v_star,
    real_t* __restrict__ g_f,
    real_t* __restrict__ g_diag,
    real_t* __restrict__ g_dv,
    real_t* __restrict__ g_r,
    real_t* __restrict__ g_z,
    real_t* __restrict__ g_p,
    real_t* __restrict__ g_hp
) {
    uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (idx >= n_nodes) return;
    g_mass[idx] = R(0.0);
    uint64_t o = idx * 3ULL;
    #pragma unroll
    for (int d = 0; d < 3; ++d) {
        g_mom[o + d] = R(0.0);
        g_v[o + d] = R(0.0);
        g_v_star[o + d] = R(0.0);
        g_f[o + d] = R(0.0);
        g_diag[o + d] = R(0.0);
        g_dv[o + d] = R(0.0);
        g_r[o + d] = R(0.0);
        g_z[o + d] = R(0.0);
        g_p[o + d] = R(0.0);
        g_hp[o + d] = R(0.0);
    }
}

// APIC P2G transfer from particles to quadratic B-spline background grid.
__global__ void impm_p2g_kernel(
    uint64_t n_particles,
    uint64_t nx, uint64_t ny, uint64_t nz,
    real_t origin_x, real_t origin_y, real_t origin_z,
    real_t dx, real_t inv_dx,
    const real_t* __restrict__ p_pos,
    const real_t* __restrict__ p_vel,
    const real_t* __restrict__ p_C,
    const real_t* __restrict__ p_mass,
    real_t* __restrict__ g_mass,
    real_t* __restrict__ g_mom
) {
    uint64_t p = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (p >= n_particles) return;

    real_t mp = p_mass[p];
    if (!r_isfinite(mp) || mp <= R(0.0)) return;

    uint64_t o3 = p * 3ULL;
    uint64_t o9 = p * 9ULL;
    real_t px = p_pos[o3], py = p_pos[o3 + 1ULL], pz = p_pos[o3 + 2ULL];
    real_t vx = p_vel[o3], vy = p_vel[o3 + 1ULL], vz = p_vel[o3 + 2ULL];
    if (!r_isfinite(px) || !r_isfinite(py) || !r_isfinite(pz)) return;

    real_t lx = (px - origin_x) * inv_dx;
    real_t ly = (py - origin_y) * inv_dx;
    real_t lz = (pz - origin_z) * inv_dx;
    int64_t bx = (int64_t)r_floor(lx - R(0.5));
    int64_t by = (int64_t)r_floor(ly - R(0.5));
    int64_t bz = (int64_t)r_floor(lz - R(0.5));

    real_t wx[3], wy[3], wz[3], dwx[3], dwy[3], dwz[3];
    impm_bspline_1d(lx - (real_t)bx, wx, dwx, inv_dx);
    impm_bspline_1d(ly - (real_t)by, wy, dwy, inv_dx);
    impm_bspline_1d(lz - (real_t)bz, wz, dwz, inv_dx);

    real_t C[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) C[k] = p_C[o9 + (uint64_t)k];

    for (int a = 0; a < 3; ++a) {
        int64_t ix = bx + a;
        if (ix < 0 || (uint64_t)ix >= nx) continue;
        real_t dpx = ((real_t)ix * dx + origin_x) - px;
        for (int b = 0; b < 3; ++b) {
            int64_t iy = by + b;
            if (iy < 0 || (uint64_t)iy >= ny) continue;
            real_t dpy = ((real_t)iy * dx + origin_y) - py;
            real_t wxy = wx[a] * wy[b];
            for (int c = 0; c < 3; ++c) {
                int64_t iz = bz + c;
                if (iz < 0 || (uint64_t)iz >= nz) continue;
                real_t dpz = ((real_t)iz * dx + origin_z) - pz;
                real_t w = wxy * wz[c];
                real_t wm = mp * w;
                uint64_t idx = impm_node_idx(ix, iy, iz, ny, nz);
                uint64_t go = idx * 3ULL;
                impm_atomic_add(&g_mass[idx], wm);
                real_t qx = vx + C[0] * dpx + C[1] * dpy + C[2] * dpz;
                real_t qy = vy + C[3] * dpx + C[4] * dpy + C[5] * dpz;
                real_t qz = vz + C[6] * dpx + C[7] * dpy + C[8] * dpz;
                impm_atomic_add(&g_mom[go], wm * qx);
                impm_atomic_add(&g_mom[go + 1ULL], wm * qy);
                impm_atomic_add(&g_mom[go + 2ULL], wm * qz);
            }
        }
    }
}

// Convert nodal momentum into damped free velocity `v_star` and initialize `v = v_star`.
__global__ void impm_grid_prep_kernel(
    uint64_t n_nodes,
    uint64_t ny, uint64_t nz,
    real_t origin_z, real_t dx,
    real_t dt, real_t gx, real_t gy, real_t gz,
    real_t damp_factor,
    real_t ground_z, real_t ground_mu, int enforce_ground,
    const real_t* __restrict__ g_mass,
    const real_t* __restrict__ g_mom,
    real_t* __restrict__ g_v_star,
    real_t* __restrict__ g_v
) {
    uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (idx >= n_nodes) return;
    real_t m = g_mass[idx];
    uint64_t o = idx * 3ULL;
    if (!r_isfinite(m) || m <= IMPM_EPS_SAFE) {
        g_v_star[o] = R(0.0); g_v_star[o + 1ULL] = R(0.0); g_v_star[o + 2ULL] = R(0.0);
        g_v[o] = R(0.0); g_v[o + 1ULL] = R(0.0); g_v[o + 2ULL] = R(0.0);
        return;
    }
    real_t inv_m = R(1.0) / m;
    real_t v[3] = {
        (g_mom[o] * inv_m + dt * gx) * damp_factor,
        (g_mom[o + 1ULL] * inv_m + dt * gy) * damp_factor,
        (g_mom[o + 2ULL] * inv_m + dt * gz) * damp_factor,
    };
    uint64_t iz = idx % nz;
    real_t z_pos = origin_z + (real_t)iz * dx;
    impm_project_ground_node(z_pos, ground_z, ground_mu, enforce_ground, v);
    (void)ny;
    #pragma unroll
    for (int d = 0; d < 3; ++d) {
        g_v_star[o + (uint64_t)d] = v[d];
        g_v[o + (uint64_t)d] = v[d];
    }
}

// Clear internal force and Jacobi diagonal buffers before each Newton iteration.
__global__ void impm_zero_force_diag_kernel(
    uint64_t n_nodes,
    real_t* __restrict__ g_f,
    real_t* __restrict__ g_diag
) {
    uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (idx >= n_nodes) return;
    uint64_t o = idx * 3ULL;
    #pragma unroll
    for (int d = 0; d < 3; ++d) {
        g_f[o + (uint64_t)d] = R(0.0);
        g_diag[o + (uint64_t)d] = R(0.0);
    }
}

// Gather nodal velocities, evaluate constitutive stress at F_trial = (I + dt*grad_v)*F_n,
// and scatter nodal internal force f_int = -sum_p V_p * P * F_n^T * grad_w plus SPD diag(K_mat).
__global__ void impm_eval_force_diag_kernel(
    uint64_t n_particles,
    uint64_t nx, uint64_t ny, uint64_t nz,
    real_t origin_x, real_t origin_y, real_t origin_z,
    real_t dx, real_t inv_dx, real_t dt,
    int mat_mode,
    real_t mu, real_t lam,
    real_t alpha_dp, real_t cohesion_c,
    real_t snow_theta_c, real_t snow_theta_s, real_t snow_hardening,
    real_t yield_stress_pa,
    real_t fluid_bulk, real_t fluid_gamma, real_t fluid_visc,
    const real_t* __restrict__ p_pos,
    const real_t* __restrict__ p_F,
    const real_t* __restrict__ p_vc,
    const real_t* __restrict__ p_vol,
    const real_t* __restrict__ g_v,
    real_t* __restrict__ g_f,
    real_t* __restrict__ g_diag,
    real_t* __restrict__ p_mu_spd,
    real_t* __restrict__ p_lam_spd
) {
    uint64_t p = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (p >= n_particles) return;

    real_t vol = p_vol[p];
    if (!r_isfinite(vol) || vol <= R(0.0)) return;

    uint64_t o3 = p * 3ULL;
    uint64_t o9 = p * 9ULL;
    real_t px = p_pos[o3], py = p_pos[o3 + 1ULL], pz = p_pos[o3 + 2ULL];
    if (!r_isfinite(px) || !r_isfinite(py) || !r_isfinite(pz)) return;

    real_t lx = (px - origin_x) * inv_dx;
    real_t ly = (py - origin_y) * inv_dx;
    real_t lz = (pz - origin_z) * inv_dx;
    int64_t bx = (int64_t)r_floor(lx - R(0.5));
    int64_t by = (int64_t)r_floor(ly - R(0.5));
    int64_t bz = (int64_t)r_floor(lz - R(0.5));

    real_t wx[3], wy[3], wz[3], dwx[3], dwy[3], dwz[3];
    impm_bspline_1d(lx - (real_t)bx, wx, dwx, inv_dx);
    impm_bspline_1d(ly - (real_t)by, wy, dwy, inv_dx);
    impm_bspline_1d(lz - (real_t)bz, wz, dwz, inv_dx);

    real_t L[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) L[k] = R(0.0);

    for (int a = 0; a < 3; ++a) {
        int64_t ix = bx + a;
        if (ix < 0 || (uint64_t)ix >= nx) continue;
        for (int b = 0; b < 3; ++b) {
            int64_t iy = by + b;
            if (iy < 0 || (uint64_t)iy >= ny) continue;
            for (int c = 0; c < 3; ++c) {
                int64_t iz = bz + c;
                if (iz < 0 || (uint64_t)iz >= nz) continue;
                uint64_t go = impm_node_idx(ix, iy, iz, ny, nz) * 3ULL;
                real_t gx = dwx[a] * wy[b] * wz[c];
                real_t gy = wx[a] * dwy[b] * wz[c];
                real_t gz = wx[a] * wy[b] * dwz[c];
                real_t vx = g_v[go], vy = g_v[go + 1ULL], vz = g_v[go + 2ULL];
                L[0] += vx * gx; L[1] += vx * gy; L[2] += vx * gz;
                L[3] += vy * gx; L[4] += vy * gy; L[5] += vy * gz;
                L[6] += vz * gx; L[7] += vz * gy; L[8] += vz * gz;
            }
        }
    }

    real_t Fn[9], Ftr[9], Fout[9], P[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) Fn[k] = p_F[o9 + (uint64_t)k];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            real_t a0 = (r == 0 ? R(1.0) : R(0.0)) + dt * L[r * 3 + 0];
            real_t a1 = (r == 1 ? R(1.0) : R(0.0)) + dt * L[r * 3 + 1];
            real_t a2 = (r == 2 ? R(1.0) : R(0.0)) + dt * L[r * 3 + 2];
            Ftr[r * 3 + c] = a0 * Fn[0 * 3 + c] + a1 * Fn[1 * 3 + c] + a2 * Fn[2 * 3 + c];
        }
    }

    real_t vc_out = R(0.0), mu_s = R(0.0), lam_s = R(0.0);
    impm_eval_stress_pk(
        mat_mode, Ftr, L, mu, lam, alpha_dp, cohesion_c,
        snow_theta_c, snow_theta_s, snow_hardening, yield_stress_pa,
        fluid_bulk, fluid_gamma, fluid_visc, dt, p_vc[p],
        &vc_out, Fout, P, &mu_s, &lam_s
    );
    (void)vc_out; (void)Fout;
    if (p_mu_spd != nullptr) p_mu_spd[p] = mu_s;
    if (p_lam_spd != nullptr) p_lam_spd[p] = lam_s;

    // PF^T = P * Fn^T
    real_t PFt[9];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            PFt[r * 3 + c] = P[r * 3 + 0] * Fn[c * 3 + 0]
                           + P[r * 3 + 1] * Fn[c * 3 + 1]
                           + P[r * 3 + 2] * Fn[c * 3 + 2];
        }
    }

    for (int a = 0; a < 3; ++a) {
        int64_t ix = bx + a;
        if (ix < 0 || (uint64_t)ix >= nx) continue;
        for (int b = 0; b < 3; ++b) {
            int64_t iy = by + b;
            if (iy < 0 || (uint64_t)iy >= ny) continue;
            for (int c = 0; c < 3; ++c) {
                int64_t iz = bz + c;
                if (iz < 0 || (uint64_t)iz >= nz) continue;
                uint64_t go = impm_node_idx(ix, iy, iz, ny, nz) * 3ULL;
                real_t gx = dwx[a] * wy[b] * wz[c];
                real_t gy = wx[a] * dwy[b] * wz[c];
                real_t gz = wx[a] * wy[b] * dwz[c];
                real_t fx = -vol * (PFt[0] * gx + PFt[1] * gy + PFt[2] * gz);
                real_t fy = -vol * (PFt[3] * gx + PFt[4] * gy + PFt[5] * gz);
                real_t fz = -vol * (PFt[6] * gx + PFt[7] * gy + PFt[8] * gz);
                impm_atomic_add(&g_f[go], fx);
                impm_atomic_add(&g_f[go + 1ULL], fy);
                impm_atomic_add(&g_f[go + 2ULL], fz);

                real_t g2 = gx * gx + gy * gy + gz * gz;
                real_t ml = mu_s + lam_s;
                impm_atomic_add(&g_diag[go], vol * (mu_s * g2 + ml * gx * gx));
                impm_atomic_add(&g_diag[go + 1ULL], vol * (mu_s * g2 + ml * gy * gy));
                impm_atomic_add(&g_diag[go + 2ULL], vol * (mu_s * g2 + ml * gz * gz));
            }
        }
    }
    (void)dx;
}

// Initialize PCG state for Newton solve: r = -(M*(v - v_star) - dt*f_int), z = M_inv*r, p = z, dv = 0.
__global__ void impm_init_pcg_kernel(
    uint64_t n_nodes,
    uint64_t nz,
    real_t origin_z, real_t dx, real_t dt,
    real_t ground_z, int enforce_ground,
    const real_t* __restrict__ g_mass,
    const real_t* __restrict__ g_v,
    const real_t* __restrict__ g_v_star,
    const real_t* __restrict__ g_f,
    real_t* __restrict__ g_diag,
    real_t* __restrict__ g_dv,
    real_t* __restrict__ g_r,
    real_t* __restrict__ g_z,
    real_t* __restrict__ g_p
) {
    uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (idx >= n_nodes) return;
    real_t m = g_mass[idx];
    uint64_t o = idx * 3ULL;
    real_t dt2 = dt * dt;
    real_t z_pos = origin_z + (real_t)(idx % nz) * dx;
    bool on_ground = (enforce_ground != 0) && (z_pos <= ground_z + R(1e-9));
    real_t vz_cur = g_v[o + 2ULL];
    real_t rz_raw = m * (g_v_star[o + 2ULL] - vz_cur) + dt * g_f[o + 2ULL];
    if (!r_isfinite(rz_raw)) rz_raw = R(0.0);
    bool pin_ground_z = on_ground && (vz_cur <= R(1e-12)) && (rz_raw <= R(0.0));

    #pragma unroll
    for (int d = 0; d < 3; ++d) {
        g_dv[o + (uint64_t)d] = R(0.0);
        if (!r_isfinite(m) || m <= IMPM_EPS_SAFE || (pin_ground_z && d == 2)) {
            g_diag[o + (uint64_t)d] = R(1.0);
            g_r[o + (uint64_t)d] = R(0.0);
            g_z[o + (uint64_t)d] = R(0.0);
            g_p[o + (uint64_t)d] = R(0.0);
        } else {
            real_t h_d = m + dt2 * r_max(g_diag[o + (uint64_t)d], R(0.0));
            real_t r_val = (d == 2) ? rz_raw : (m * (g_v_star[o + (uint64_t)d] - g_v[o + (uint64_t)d])
                         + dt * g_f[o + (uint64_t)d]);
            if (!r_isfinite(r_val)) r_val = R(0.0);
            real_t z_val = r_val / r_max(h_d, IMPM_EPS_SAFE);
            g_diag[o + (uint64_t)d] = r_max(h_d, IMPM_EPS_SAFE);
            g_r[o + (uint64_t)d] = r_val;
            g_z[o + (uint64_t)d] = z_val;
            g_p[o + (uint64_t)d] = z_val;
        }
    }
}

// Initialize H*p with mass term M_g * p before particle stiffness scatter.
__global__ void impm_init_hp_kernel(
    uint64_t n_nodes,
    const real_t* __restrict__ g_mass,
    const real_t* __restrict__ g_p,
    real_t* __restrict__ g_hp
) {
    uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (idx >= n_nodes) return;
    real_t m = g_mass[idx];
    uint64_t o = idx * 3ULL;
    real_t ms = (r_isfinite(m) && m > IMPM_EPS_SAFE) ? m : R(0.0);
    #pragma unroll
    for (int d = 0; d < 3; ++d) {
        g_hp[o + (uint64_t)d] = ms * g_p[o + (uint64_t)d];
    }
}

// Matrix-free SPD Hessian-vector product scatter: hp += dt^2 * sum_p V_p * (2*mu_s*sym(grad_p) + lam_s*tr(grad_p)*I) * grad_w.
__global__ void impm_matvec_kernel(
    uint64_t n_particles,
    uint64_t nx, uint64_t ny, uint64_t nz,
    real_t origin_x, real_t origin_y, real_t origin_z,
    real_t inv_dx, real_t dt,
    int mat_mode,
    real_t mu, real_t lam,
    real_t snow_hardening,
    real_t fluid_bulk, real_t fluid_gamma, real_t fluid_visc,
    const real_t* __restrict__ p_pos,
    const real_t* __restrict__ p_F,
    const real_t* __restrict__ p_vc,
    const real_t* __restrict__ p_vol,
    const real_t* __restrict__ p_mu_spd,
    const real_t* __restrict__ p_lam_spd,
    const real_t* __restrict__ g_p,
    real_t* __restrict__ g_hp
) {
    uint64_t p = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (p >= n_particles) return;

    real_t vol = p_vol[p];
    if (!r_isfinite(vol) || vol <= R(0.0)) return;

    uint64_t o3 = p * 3ULL;
    uint64_t o9 = p * 9ULL;
    real_t px = p_pos[o3], py = p_pos[o3 + 1ULL], pz = p_pos[o3 + 2ULL];
    if (!r_isfinite(px) || !r_isfinite(py) || !r_isfinite(pz)) return;

    real_t lx = (px - origin_x) * inv_dx;
    real_t ly = (py - origin_y) * inv_dx;
    real_t lz = (pz - origin_z) * inv_dx;
    int64_t bx = (int64_t)r_floor(lx - R(0.5));
    int64_t by = (int64_t)r_floor(ly - R(0.5));
    int64_t bz = (int64_t)r_floor(lz - R(0.5));

    real_t wx[3], wy[3], wz[3], dwx[3], dwy[3], dwz[3];
    impm_bspline_1d(lx - (real_t)bx, wx, dwx, inv_dx);
    impm_bspline_1d(ly - (real_t)by, wy, dwy, inv_dx);
    impm_bspline_1d(lz - (real_t)bz, wz, dwz, inv_dx);

    real_t gp[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) gp[k] = R(0.0);

    for (int a = 0; a < 3; ++a) {
        int64_t ix = bx + a;
        if (ix < 0 || (uint64_t)ix >= nx) continue;
        for (int b = 0; b < 3; ++b) {
            int64_t iy = by + b;
            if (iy < 0 || (uint64_t)iy >= ny) continue;
            for (int c = 0; c < 3; ++c) {
                int64_t iz = bz + c;
                if (iz < 0 || (uint64_t)iz >= nz) continue;
                uint64_t go = impm_node_idx(ix, iy, iz, ny, nz) * 3ULL;
                real_t gx = dwx[a] * wy[b] * wz[c];
                real_t gy = wx[a] * dwy[b] * wz[c];
                real_t gz = wx[a] * wy[b] * dwz[c];
                real_t vx = g_p[go], vy = g_p[go + 1ULL], vz = g_p[go + 2ULL];
                gp[0] += vx * gx; gp[1] += vx * gy; gp[2] += vx * gz;
                gp[3] += vy * gx; gp[4] += vy * gy; gp[5] += vy * gz;
                gp[6] += vz * gx; gp[7] += vz * gy; gp[8] += vz * gz;
            }
        }
    }

    real_t mu_s = r_max(mu, R(0.0));
    real_t lam_s = r_max(lam, R(0.0));
    if (p_mu_spd != nullptr && p_lam_spd != nullptr) {
        mu_s = r_max(p_mu_spd[p], R(0.0));
        lam_s = r_max(p_lam_spd[p], R(0.0));
    } else if (mat_mode == 1) {
        real_t jp = r_exp(impm_clamp(p_vc[p], R(-2.3025850929940457), R(2.3025850929940457)));
        real_t hard = r_exp(impm_clamp(snow_hardening * (R(1.0) - jp), R(-5.0), R(5.0)));
        mu_s *= hard;
        lam_s *= hard;
    } else if (mat_mode == 3) {
        const real_t* F = &p_F[o9];
        real_t det_F = F[0] * (F[4] * F[8] - F[5] * F[7])
                     - F[1] * (F[3] * F[8] - F[5] * F[6])
                     + F[2] * (F[3] * F[7] - F[4] * F[6]);
        if (!r_isfinite(det_F)) det_F = R(1.0);
        real_t J_f = impm_clamp(det_F, R(0.2), R(5.0));
        real_t j_pow = r_pow(J_f, -fluid_gamma);
        mu_s = r_max(J_f * fluid_visc / r_max(dt, IMPM_EPS_SAFE), R(0.0));
        lam_s = (j_pow >= R(1.0) && r_isfinite(j_pow))
            ? r_max(J_f * fluid_bulk * fluid_gamma * j_pow, R(0.0))
            : R(0.0);
    }

    real_t tr_g = gp[0] + gp[4] + gp[8];
    real_t s00 = R(2.0) * mu_s * gp[0] + lam_s * tr_g;
    real_t s11 = R(2.0) * mu_s * gp[4] + lam_s * tr_g;
    real_t s22 = R(2.0) * mu_s * gp[8] + lam_s * tr_g;
    real_t s01 = mu_s * (gp[1] + gp[3]);
    real_t s02 = mu_s * (gp[2] + gp[6]);
    real_t s12 = mu_s * (gp[5] + gp[7]);
    real_t scale = dt * dt * vol;

    for (int a = 0; a < 3; ++a) {
        int64_t ix = bx + a;
        if (ix < 0 || (uint64_t)ix >= nx) continue;
        for (int b = 0; b < 3; ++b) {
            int64_t iy = by + b;
            if (iy < 0 || (uint64_t)iy >= ny) continue;
            for (int c = 0; c < 3; ++c) {
                int64_t iz = bz + c;
                if (iz < 0 || (uint64_t)iz >= nz) continue;
                uint64_t go = impm_node_idx(ix, iy, iz, ny, nz) * 3ULL;
                real_t gx = dwx[a] * wy[b] * wz[c];
                real_t gy = wx[a] * dwy[b] * wz[c];
                real_t gz = wx[a] * wy[b] * dwz[c];
                impm_atomic_add(&g_hp[go], scale * (s00 * gx + s01 * gy + s02 * gz));
                impm_atomic_add(&g_hp[go + 1ULL], scale * (s01 * gx + s11 * gy + s12 * gz));
                impm_atomic_add(&g_hp[go + 2ULL], scale * (s02 * gx + s12 * gy + s22 * gz));
            }
        }
    }
}

// Compute dot product `sum(a[i] * b[i])` into a single scalar `*out`.
__global__ void impm_dot_kernel(
    uint64_t n_elems,
    const real_t* __restrict__ a,
    const real_t* __restrict__ b,
    real_t* __restrict__ out
) {
    real_t sum = R(0.0);
    uint64_t tid = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    for (uint64_t i = tid; i < n_elems; i += stride) {
        sum += a[i] * b[i];
    }
    __shared__ real_t sdata[256];
    sdata[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        impm_atomic_add(out, sdata[0]);
    }
}

// Single-launch Jacobi-preconditioned implicit step update:
//   dv += omega * r / diag_H,  v += dv,  and ground projection.
__global__ void impm_grid_jacobi_pcg_kernel(
    uint64_t n_nodes,
    uint64_t nz,
    real_t origin_z, real_t dx,
    real_t omega,
    real_t ground_z, real_t ground_mu, int enforce_ground,
    const real_t* __restrict__ g_mass,
    const real_t* __restrict__ g_diag,
    const real_t* __restrict__ g_r,
    real_t* __restrict__ g_v
) {
    uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (idx >= n_nodes) return;
    real_t m = g_mass[idx];
    uint64_t o = idx * 3ULL;
    if (!r_isfinite(m) || m <= IMPM_EPS_SAFE) return;
    real_t v[3];
    #pragma unroll
    for (int d = 0; d < 3; ++d) {
        real_t d_val = r_max(g_diag[o + (uint64_t)d], IMPM_EPS_SAFE);
        real_t step = omega * g_r[o + (uint64_t)d] / d_val;
        v[d] = r_isfinite(step) ? (g_v[o + (uint64_t)d] + step) : g_v[o + (uint64_t)d];
    }
    real_t z_pos = origin_z + (real_t)(idx % nz) * dx;
    impm_project_ground_node(z_pos, ground_z, ground_mu, enforce_ground, v);
    #pragma unroll
    for (int d = 0; d < 3; ++d) {
        g_v[o + (uint64_t)d] = v[d];
    }
}

// PCG update: dv += alpha * p, r -= alpha * hp, z = r / diag_H.
__global__ void impm_pcg_alpha_kernel(
    uint64_t n_nodes,
    uint64_t nz,
    real_t origin_z, real_t dx,
    real_t ground_z, int enforce_ground,
    real_t alpha,
    const real_t* __restrict__ g_mass,
    const real_t* __restrict__ g_diag,
    const real_t* __restrict__ g_v,
    const real_t* __restrict__ g_p,
    const real_t* __restrict__ g_hp,
    real_t* __restrict__ g_dv,
    real_t* __restrict__ g_r,
    real_t* __restrict__ g_z
) {
    uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (idx >= n_nodes) return;
    real_t m = g_mass[idx];
    uint64_t o = idx * 3ULL;
    real_t z_pos = origin_z + (real_t)(idx % nz) * dx;
    bool on_ground = (enforce_ground != 0) && (z_pos <= ground_z + R(1e-9));
    real_t rz_new = g_r[o + 2ULL] - alpha * g_hp[o + 2ULL];
    bool pin_ground_z = on_ground && (g_v[o + 2ULL] <= R(1e-12)) && (rz_new <= R(0.0));
    #pragma unroll
    for (int d = 0; d < 3; ++d) {
        if (!r_isfinite(m) || m <= IMPM_EPS_SAFE || (pin_ground_z && d == 2)) {
            g_z[o + (uint64_t)d] = R(0.0);
        } else {
            real_t r_new = (d == 2) ? rz_new : (g_r[o + (uint64_t)d] - alpha * g_hp[o + (uint64_t)d]);
            g_dv[o + (uint64_t)d] += alpha * g_p[o + (uint64_t)d];
            g_r[o + (uint64_t)d] = r_new;
            g_z[o + (uint64_t)d] = r_new / r_max(g_diag[o + (uint64_t)d], IMPM_EPS_SAFE);
        }
    }
}

// PCG search-direction update: p = z + beta * p.
__global__ void impm_pcg_beta_kernel(
    uint64_t n_elems,
    real_t beta,
    const real_t* __restrict__ g_z,
    real_t* __restrict__ g_p
) {
    uint64_t i = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (i >= n_elems) return;
    g_p[i] = g_z[i] + beta * g_p[i];
}

// Apply Newton increment dv to nodal velocity v and re-project flat ground contact.
__global__ void impm_apply_dv_kernel(
    uint64_t n_nodes,
    uint64_t nz,
    real_t origin_z, real_t dx,
    real_t ground_z, real_t ground_mu, int enforce_ground,
    const real_t* __restrict__ g_mass,
    const real_t* __restrict__ g_dv,
    real_t* __restrict__ g_v
) {
    uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (idx >= n_nodes) return;
    real_t m = g_mass[idx];
    if (!r_isfinite(m) || m <= IMPM_EPS_SAFE) return;
    uint64_t o = idx * 3ULL;
    real_t v[3];
    #pragma unroll
    for (int d = 0; d < 3; ++d) {
        real_t nv = g_v[o + (uint64_t)d] + g_dv[o + (uint64_t)d];
        v[d] = r_isfinite(nv) ? nv : g_v[o + (uint64_t)d];
    }
    real_t z_pos = origin_z + (real_t)(idx % nz) * dx;
    impm_project_ground_node(z_pos, ground_z, ground_mu, enforce_ground, v);
    #pragma unroll
    for (int d = 0; d < 3; ++d) {
        g_v[o + (uint64_t)d] = v[d];
    }
}

// APIC G2P transfer, advection, and constitutive plastic return mapping.
__global__ void impm_g2p_kernel(
    uint64_t n_particles,
    uint64_t nx, uint64_t ny, uint64_t nz,
    real_t origin_x, real_t origin_y, real_t origin_z,
    real_t dx, real_t inv_dx, real_t dt,
    real_t ground_z, int enforce_ground,
    int mat_mode,
    real_t mu, real_t lam,
    real_t alpha_dp, real_t cohesion_c,
    real_t snow_theta_c, real_t snow_theta_s, real_t snow_hardening,
    real_t yield_stress_pa,
    real_t fluid_bulk, real_t fluid_gamma, real_t fluid_visc,
    const real_t* __restrict__ g_v,
    real_t* __restrict__ p_pos,
    real_t* __restrict__ p_vel,
    real_t* __restrict__ p_C,
    real_t* __restrict__ p_F,
    real_t* __restrict__ p_vc,
    real_t* __restrict__ p_J
) {
    uint64_t p = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (p >= n_particles) return;

    uint64_t o3 = p * 3ULL;
    uint64_t o9 = p * 9ULL;
    real_t px = p_pos[o3], py = p_pos[o3 + 1ULL], pz = p_pos[o3 + 2ULL];
    if (!r_isfinite(px) || !r_isfinite(py) || !r_isfinite(pz)) return;

    real_t lx = (px - origin_x) * inv_dx;
    real_t ly = (py - origin_y) * inv_dx;
    real_t lz = (pz - origin_z) * inv_dx;
    int64_t bx = (int64_t)r_floor(lx - R(0.5));
    int64_t by = (int64_t)r_floor(ly - R(0.5));
    int64_t bz = (int64_t)r_floor(lz - R(0.5));

    real_t wx[3], wy[3], wz[3], dwx[3], dwy[3], dwz[3];
    impm_bspline_1d(lx - (real_t)bx, wx, dwx, inv_dx);
    impm_bspline_1d(ly - (real_t)by, wy, dwy, inv_dx);
    impm_bspline_1d(lz - (real_t)bz, wz, dwz, inv_dx);

    real_t nv[3] = {R(0.0), R(0.0), R(0.0)};
    real_t C[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) C[k] = R(0.0);
    real_t apic_scale = R(4.0) * inv_dx * inv_dx;

    for (int a = 0; a < 3; ++a) {
        int64_t ix = bx + a;
        if (ix < 0 || (uint64_t)ix >= nx) continue;
        real_t dpx = ((real_t)ix * dx + origin_x) - px;
        for (int b = 0; b < 3; ++b) {
            int64_t iy = by + b;
            if (iy < 0 || (uint64_t)iy >= ny) continue;
            real_t dpy = ((real_t)iy * dx + origin_y) - py;
            real_t wxy = wx[a] * wy[b];
            for (int c = 0; c < 3; ++c) {
                int64_t iz = bz + c;
                if (iz < 0 || (uint64_t)iz >= nz) continue;
                real_t dpz = ((real_t)iz * dx + origin_z) - pz;
                real_t w = wxy * wz[c];
                uint64_t go = impm_node_idx(ix, iy, iz, ny, nz) * 3ULL;
                real_t vx = g_v[go], vy = g_v[go + 1ULL], vz = g_v[go + 2ULL];
                nv[0] += w * vx; nv[1] += w * vy; nv[2] += w * vz;
                real_t sw = apic_scale * w;
                C[0] += sw * vx * dpx; C[1] += sw * vx * dpy; C[2] += sw * vx * dpz;
                C[3] += sw * vy * dpx; C[4] += sw * vy * dpy; C[5] += sw * vy * dpz;
                C[6] += sw * vz * dpx; C[7] += sw * vz * dpy; C[8] += sw * vz * dpz;
            }
        }
    }

    real_t nx_p = px + dt * nv[0];
    real_t ny_p = py + dt * nv[1];
    real_t nz_p = pz + dt * nv[2];
    if (enforce_ground && nz_p < ground_z) {
        nz_p = ground_z;
        if (nv[2] < R(0.0)) nv[2] = R(0.0);
    }

    p_pos[o3] = nx_p; p_pos[o3 + 1ULL] = ny_p; p_pos[o3 + 2ULL] = nz_p;
    p_vel[o3] = nv[0]; p_vel[o3 + 1ULL] = nv[1]; p_vel[o3 + 2ULL] = nv[2];
    #pragma unroll
    for (int k = 0; k < 9; ++k) p_C[o9 + (uint64_t)k] = C[k];

    real_t Fn[9], Ftr[9], Fout[9], P_dummy[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) Fn[k] = p_F[o9 + (uint64_t)k];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            real_t a0 = (r == 0 ? R(1.0) : R(0.0)) + dt * C[r * 3 + 0];
            real_t a1 = (r == 1 ? R(1.0) : R(0.0)) + dt * C[r * 3 + 1];
            real_t a2 = (r == 2 ? R(1.0) : R(0.0)) + dt * C[r * 3 + 2];
            Ftr[r * 3 + c] = a0 * Fn[0 * 3 + c] + a1 * Fn[1 * 3 + c] + a2 * Fn[2 * 3 + c];
        }
    }

    real_t vc_out = R(0.0), mu_s = R(0.0), lam_s = R(0.0);
    impm_eval_stress_pk(
        mat_mode, Ftr, C, mu, lam, alpha_dp, cohesion_c,
        snow_theta_c, snow_theta_s, snow_hardening, yield_stress_pa,
        fluid_bulk, fluid_gamma, fluid_visc, dt, p_vc[p],
        &vc_out, Fout, P_dummy, &mu_s, &lam_s
    );
    (void)P_dummy; (void)mu_s; (void)lam_s;

    #pragma unroll
    for (int k = 0; k < 9; ++k) p_F[o9 + (uint64_t)k] = Fout[k];
    p_vc[p] = vc_out;
    real_t det_F = Fout[0] * (Fout[4] * Fout[8] - Fout[5] * Fout[7])
                 - Fout[1] * (Fout[3] * Fout[8] - Fout[5] * Fout[6])
                 + Fout[2] * (Fout[3] * Fout[7] - Fout[4] * Fout[6]);
    p_J[p] = r_isfinite(det_F) ? det_F : R(1.0);
}

} // extern "C"

// ============================================================================
// Pillar 8 Appended Kernels: Two-Way Rigid-Sphere Coupling & Momentum Eval
// ============================================================================

#if FG_USE_FP64
#define IMPM_EPS_W 1e-30
#else
#define IMPM_EPS_W 1e-20f
#endif

extern "C" {

// Exact two-way impulse coupling between active MPM grid nodes and rigid spheres.
// Computes effective inverse mass w_n = 1/m_i + 1/m_b + (r x n)^T I_b^{-1} (r x n)
// and tangential Coulomb friction impulse with lever arm r = x_node - body_pos[b].
// Updates g_v[i] directly (one thread per node, race-free) and atomically accumulates
// equal-and-opposite velocity/spin deltas into body_dv[b] and body_dw[b].
__global__ void impm_rigid_sphere_couple_kernel(
    uint64_t n_nodes,
    uint64_t ny,
    uint64_t nz,
    real_t origin_x, real_t origin_y, real_t origin_z,
    real_t dx,
    uint64_t n_bodies,
    real_t margin,
    real_t mu,
    const real_t* __restrict__ g_mass,
    real_t* __restrict__ g_v,
    const real_t* __restrict__ body_pos,
    const real_t* __restrict__ body_vel,
    const real_t* __restrict__ body_omega,
    const real_t* __restrict__ body_inv_mass,
    const real_t* __restrict__ body_inv_inertia,
    const real_t* __restrict__ body_radius,
    real_t* __restrict__ body_dv,
    real_t* __restrict__ body_dw
) {
    uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (idx >= n_nodes || n_bodies == 0ULL) return;

    real_t m_i = g_mass[idx];
    if (!r_isfinite(m_i) || m_i <= IMPM_EPS_SAFE) return;

    uint64_t iz = idx % nz;
    uint64_t tmp = idx / nz;
    uint64_t iy = tmp % ny;
    uint64_t ix = tmp / ny;
    real_t xi[3] = {
        origin_x + (real_t)ix * dx,
        origin_y + (real_t)iy * dx,
        origin_z + (real_t)iz * dx,
    };

    uint64_t go = idx * 3ULL;
    real_t vi[3] = {g_v[go], g_v[go + 1ULL], g_v[go + 2ULL]};
    real_t inv_mi = R(1.0) / m_i;
    bool touched = false;

    for (uint64_t b = 0ULL; b < n_bodies; ++b) {
        real_t rad = body_radius[b];
        if (!r_isfinite(rad) || rad <= R(0.0)) continue;

        uint64_t bo = b * 3ULL;
        real_t r[3] = {
            xi[0] - body_pos[bo],
            xi[1] - body_pos[bo + 1ULL],
            xi[2] - body_pos[bo + 2ULL],
        };
        real_t dist = impm_norm3(r);
        if (dist > rad + margin) continue;

        real_t n[3];
        if (dist > IMPM_EPS_NORM) {
            real_t inv_d = R(1.0) / dist;
            n[0] = r[0] * inv_d;
            n[1] = r[1] * inv_d;
            n[2] = r[2] * inv_d;
        } else {
            n[0] = R(0.0);
            n[1] = R(0.0);
            n[2] = R(1.0);
        }

        real_t vb[3] = {body_vel[bo], body_vel[bo + 1ULL], body_vel[bo + 2ULL]};
        real_t wb[3] = {body_omega[bo], body_omega[bo + 1ULL], body_omega[bo + 2ULL]};
        real_t w_x_r[3];
        impm_cross3(wb, r, w_x_r);
        real_t v_rel[3] = {
            vi[0] - (vb[0] + w_x_r[0]),
            vi[1] - (vb[1] + w_x_r[1]),
            vi[2] - (vb[2] + w_x_r[2]),
        };
        real_t vn = impm_dot3(v_rel, n);
        if (!r_isfinite(vn) || vn >= R(0.0)) continue;

        real_t inv_mb = body_inv_mass[b];
        if (!r_isfinite(inv_mb) || inv_mb < R(0.0)) inv_mb = R(0.0);
        real_t inv_ib[3] = {
            r_isfinite(body_inv_inertia[bo])        ? r_max(body_inv_inertia[bo], R(0.0))        : R(0.0),
            r_isfinite(body_inv_inertia[bo + 1ULL]) ? r_max(body_inv_inertia[bo + 1ULL], R(0.0)) : R(0.0),
            r_isfinite(body_inv_inertia[bo + 2ULL]) ? r_max(body_inv_inertia[bo + 2ULL], R(0.0)) : R(0.0),
        };

        real_t r_x_n[3];
        impm_cross3(r, n, r_x_n);
        real_t w_n = inv_mi + inv_mb
            + r_x_n[0] * r_x_n[0] * inv_ib[0]
            + r_x_n[1] * r_x_n[1] * inv_ib[1]
            + r_x_n[2] * r_x_n[2] * inv_ib[2];
        if (!r_isfinite(w_n) || w_n <= IMPM_EPS_W) continue;

        real_t j_n = r_max(-vn / w_n, R(0.0));
        real_t J[3] = {j_n * n[0], j_n * n[1], j_n * n[2]};

        if (mu > R(0.0) && j_n > R(0.0)) {
            real_t vt[3] = {
                v_rel[0] - vn * n[0],
                v_rel[1] - vn * n[1],
                v_rel[2] - vn * n[2],
            };
            real_t vt_norm = impm_norm3(vt);
            if (vt_norm > IMPM_EPS_SAFE) {
                real_t inv_vt = R(1.0) / vt_norm;
                real_t t[3] = {vt[0] * inv_vt, vt[1] * inv_vt, vt[2] * inv_vt};
                real_t r_x_t[3];
                impm_cross3(r, t, r_x_t);
                real_t w_t = inv_mi + inv_mb
                    + r_x_t[0] * r_x_t[0] * inv_ib[0]
                    + r_x_t[1] * r_x_t[1] * inv_ib[1]
                    + r_x_t[2] * r_x_t[2] * inv_ib[2];
                if (r_isfinite(w_t) && w_t > IMPM_EPS_W) {
                    real_t lim = mu * j_n;
                    real_t j_t = impm_clamp(-impm_dot3(v_rel, t) / w_t, -lim, lim);
                    J[0] += j_t * t[0];
                    J[1] += j_t * t[1];
                    J[2] += j_t * t[2];
                }
            }
        }

        // Simultaneous exact equal-and-opposite impulse updates on node i and body b.
        vi[0] += J[0] * inv_mi;
        vi[1] += J[1] * inv_mi;
        vi[2] += J[2] * inv_mi;
        touched = true;

        if (inv_mb > R(0.0) || inv_ib[0] > R(0.0) || inv_ib[1] > R(0.0) || inv_ib[2] > R(0.0)) {
            impm_atomic_add(&body_dv[bo],        -J[0] * inv_mb);
            impm_atomic_add(&body_dv[bo + 1ULL], -J[1] * inv_mb);
            impm_atomic_add(&body_dv[bo + 2ULL], -J[2] * inv_mb);
            real_t r_x_J[3];
            impm_cross3(r, J, r_x_J);
            impm_atomic_add(&body_dw[bo],        -r_x_J[0] * inv_ib[0]);
            impm_atomic_add(&body_dw[bo + 1ULL], -r_x_J[1] * inv_ib[1]);
            impm_atomic_add(&body_dw[bo + 2ULL], -r_x_J[2] * inv_ib[2]);
        }
    }

    if (touched) {
        g_v[go]        = vi[0];
        g_v[go + 1ULL] = vi[1];
        g_v[go + 2ULL] = vi[2];
    }
}

// Apply accumulated rigid-body impulse deltas (body_dv, body_dw) into (body_vel, body_omega),
// optionally advance body_pos += dt * body_vel, and zero (body_dv, body_dw) for the next substep.
__global__ void impm_apply_body_dv_kernel(
    uint64_t n_bodies,
    real_t dt,
    int advance_pos,
    real_t* __restrict__ body_pos,
    real_t* __restrict__ body_vel,
    real_t* __restrict__ body_omega,
    real_t* __restrict__ body_dv,
    real_t* __restrict__ body_dw
) {
    uint64_t b = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (b >= n_bodies) return;
    uint64_t bo = b * 3ULL;

    real_t dvx = body_dv[bo];
    real_t dvy = body_dv[bo + 1ULL];
    real_t dvz = body_dv[bo + 2ULL];
    real_t dwx = body_dw[bo];
    real_t dwy = body_dw[bo + 1ULL];
    real_t dwz = body_dw[bo + 2ULL];

    real_t vx = body_vel[bo]        + (r_isfinite(dvx) ? dvx : R(0.0));
    real_t vy = body_vel[bo + 1ULL] + (r_isfinite(dvy) ? dvy : R(0.0));
    real_t vz = body_vel[bo + 2ULL] + (r_isfinite(dvz) ? dvz : R(0.0));
    real_t wx = body_omega[bo]        + (r_isfinite(dwx) ? dwx : R(0.0));
    real_t wy = body_omega[bo + 1ULL] + (r_isfinite(dwy) ? dwy : R(0.0));
    real_t wz = body_omega[bo + 2ULL] + (r_isfinite(dwz) ? dwz : R(0.0));

    body_vel[bo]        = vx;
    body_vel[bo + 1ULL] = vy;
    body_vel[bo + 2ULL] = vz;
    body_omega[bo]        = wx;
    body_omega[bo + 1ULL] = wy;
    body_omega[bo + 2ULL] = wz;

    if (advance_pos != 0) {
        body_pos[bo]        += dt * vx;
        body_pos[bo + 1ULL] += dt * vy;
        body_pos[bo + 2ULL] += dt * vz;
    }

    body_dv[bo] = R(0.0);
    body_dv[bo + 1ULL] = R(0.0);
    body_dv[bo + 2ULL] = R(0.0);
    body_dw[bo] = R(0.0);
    body_dw[bo + 1ULL] = R(0.0);
    body_dw[bo + 2ULL] = R(0.0);
}

// Reduce active grid linear momentum P (out_pl[0..2]) and angular momentum L about world origin
// (out_pl[3..5]). Caller must zero out_pl[0..5] prior to launching. Launch with <= 256 threads/block.
__global__ void impm_eval_momentum_kernel(
    uint64_t n_nodes,
    uint64_t ny,
    uint64_t nz,
    real_t origin_x, real_t origin_y, real_t origin_z,
    real_t dx,
    const real_t* __restrict__ g_mass,
    const real_t* __restrict__ g_v,
    real_t* __restrict__ out_pl
) {
    real_t px = R(0.0), py = R(0.0), pz = R(0.0);
    real_t lx = R(0.0), ly = R(0.0), lz = R(0.0);

    uint64_t tid = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    uint64_t stride = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    for (uint64_t idx = tid; idx < n_nodes; idx += stride) {
        real_t m = g_mass[idx];
        if (!r_isfinite(m) || m <= IMPM_EPS_SAFE) continue;
        uint64_t go = idx * 3ULL;
        real_t mx = m * g_v[go];
        real_t my = m * g_v[go + 1ULL];
        real_t mz = m * g_v[go + 2ULL];
        uint64_t iz = idx % nz;
        uint64_t tmp = idx / nz;
        uint64_t iy = tmp % ny;
        uint64_t ix = tmp / ny;
        real_t rx = origin_x + (real_t)ix * dx;
        real_t ry = origin_y + (real_t)iy * dx;
        real_t rz = origin_z + (real_t)iz * dx;
        px += mx;
        py += my;
        pz += mz;
        lx += ry * mz - rz * my;
        ly += rz * mx - rx * mz;
        lz += rx * my - ry * mx;
    }

    __shared__ real_t s_buf[6 * 256];
    uint32_t tx = threadIdx.x;
    s_buf[0 * 256 + tx] = px;
    s_buf[1 * 256 + tx] = py;
    s_buf[2 * 256 + tx] = pz;
    s_buf[3 * 256 + tx] = lx;
    s_buf[4 * 256 + tx] = ly;
    s_buf[5 * 256 + tx] = lz;
    __syncthreads();

    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tx < s) {
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                s_buf[c * 256 + tx] += s_buf[c * 256 + tx + s];
            }
        }
        __syncthreads();
    }

    if (tx == 0) {
        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            impm_atomic_add(&out_pl[c], s_buf[c * 256]);
        }
    }
}

} // extern "C"

// ============================================================================
// Wave 3 Step 1C Appended Kernels: General SE(3) Rigid-Body Two-Way Coupling
// ============================================================================

#if FG_USE_FP64
#define impm_sin(x) sin(x)
#define impm_cos(x) cos(x)
#else
#define impm_sin(x) sinf(x)
#define impm_cos(x) cosf(x)
#endif

__device__ __forceinline__ void impm_q_normalize(real_t q[4]) {
    real_t n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if (!r_isfinite(n2) || n2 <= IMPM_EPS_NORM * IMPM_EPS_NORM) {
        q[0] = R(0.0);
        q[1] = R(0.0);
        q[2] = R(0.0);
        q[3] = R(1.0);
        return;
    }
    real_t inv_n = R(1.0) / r_sqrt(n2);
    q[0] *= inv_n;
    q[1] *= inv_n;
    q[2] *= inv_n;
    q[3] *= inv_n;
}

__device__ __forceinline__ void impm_q_rot(const real_t q[4], const real_t v[3], real_t out[3]) {
    real_t qv[3] = {q[0], q[1], q[2]};
    real_t c1[3];
    impm_cross3(qv, v, c1);
    real_t t[3] = {R(2.0) * c1[0], R(2.0) * c1[1], R(2.0) * c1[2]};
    real_t c2[3];
    impm_cross3(qv, t, c2);
    out[0] = v[0] + q[3] * t[0] + c2[0];
    out[1] = v[1] + q[3] * t[1] + c2[1];
    out[2] = v[2] + q[3] * t[2] + c2[2];
}

__device__ __forceinline__ void impm_q_inv_rot(const real_t q[4], const real_t v[3], real_t out[3]) {
    real_t qc[4] = {-q[0], -q[1], -q[2], q[3]};
    impm_q_rot(qc, v, out);
}

__device__ __forceinline__ void impm_q_mul(const real_t a[4], const real_t b[4], real_t out[4]) {
    real_t av[3] = {a[0], a[1], a[2]};
    real_t bv[3] = {b[0], b[1], b[2]};
    real_t c[3];
    impm_cross3(av, bv, c);
    out[0] = bv[0] * a[3] + av[0] * b[3] + c[0];
    out[1] = bv[1] * a[3] + av[1] * b[3] + c[1];
    out[2] = bv[2] * a[3] + av[2] * b[3] + c[2];
    out[3] = a[3] * b[3] - impm_dot3(av, bv);
}

__device__ __forceinline__ void impm_q_exp_step(
    const real_t omega[3],
    real_t dt,
    const real_t q_in[4],
    real_t q_out[4]
) {
    real_t half[3] = {R(0.5) * dt * omega[0], R(0.5) * dt * omega[1], R(0.5) * dt * omega[2]};
    real_t t2 = impm_dot3(half, half);
    real_t sinc, c;
    if (t2 < R(1e-12)) {
        real_t t4 = t2 * t2;
        sinc = R(1.0) - t2 * (R(1.0) / R(6.0)) + t4 * (R(1.0) / R(120.0));
        c = R(1.0) - R(0.5) * t2 + t4 * (R(1.0) / R(24.0));
    } else {
        real_t th = r_sqrt(t2);
        sinc = impm_sin(th) / th;
        c = impm_cos(th);
    }
    real_t dq[4] = {half[0] * sinc, half[1] * sinc, half[2] * sinc, c};
    impm_q_normalize(dq);
    impm_q_mul(dq, q_in, q_out);
    impm_q_normalize(q_out);
}

__device__ __forceinline__ void impm_q_to_mat3(const real_t q[4], real_t Rm[9]) {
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

__device__ __forceinline__ void impm_world_inv_inertia(
    const real_t Rm[9],
    const real_t inv_ib[3],
    real_t Iw_inv[9]
) {
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            Iw_inv[r * 3 + c] =
                Rm[r * 3 + 0] * inv_ib[0] * Rm[c * 3 + 0] +
                Rm[r * 3 + 1] * inv_ib[1] * Rm[c * 3 + 1] +
                Rm[r * 3 + 2] * inv_ib[2] * Rm[c * 3 + 2];
        }
    }
}

__device__ __forceinline__ void impm_mat3_vec3(const real_t M[9], const real_t v[3], real_t out[3]) {
    out[0] = M[0] * v[0] + M[1] * v[1] + M[2] * v[2];
    out[1] = M[3] * v[0] + M[4] * v[1] + M[5] * v[2];
    out[2] = M[6] * v[0] + M[7] * v[1] + M[8] * v[2];
}

__device__ __forceinline__ real_t impm_quad3(const real_t v[3], const real_t M[9]) {
    real_t mv[3];
    impm_mat3_vec3(M, v, mv);
    return impm_dot3(v, mv);
}

// Local primitive SDF evaluator returning signed distance `phi` (<= 0 inside) and outward unit normal.
// shape_type: 0=Sphere(r), 1=Box(hx,hy,hz), 2=Cylinder(r,hh, axis Z), 3=Capsule(r,hh, axis Z).
__device__ __forceinline__ bool impm_primitive_local_sdf(
    int shape_type,
    const real_t p_params[4],
    const real_t p[3],
    real_t* phi_out,
    real_t n_local[3]
) {
    if (shape_type == 0) {
        real_t rad = p_params[0];
        if (!r_isfinite(rad) || rad <= R(0.0)) return false;
        real_t d = impm_norm3(p);
        *phi_out = d - rad;
        if (d > IMPM_EPS_NORM) {
            real_t inv_d = R(1.0) / d;
            n_local[0] = p[0] * inv_d;
            n_local[1] = p[1] * inv_d;
            n_local[2] = p[2] * inv_d;
        } else {
            n_local[0] = R(0.0);
            n_local[1] = R(0.0);
            n_local[2] = R(1.0);
        }
        return true;
    }

    if (shape_type == 1) {
        real_t hx = p_params[0], hy = p_params[1], hz = p_params[2];
        if (!r_isfinite(hx) || !r_isfinite(hy) || !r_isfinite(hz) ||
            hx <= R(0.0) || hy <= R(0.0) || hz <= R(0.0)) {
            return false;
        }
        real_t qx = r_abs(p[0]) - hx;
        real_t qy = r_abs(p[1]) - hy;
        real_t qz = r_abs(p[2]) - hz;
        real_t sx = (p[0] >= R(0.0)) ? R(1.0) : R(-1.0);
        real_t sy = (p[1] >= R(0.0)) ? R(1.0) : R(-1.0);
        real_t sz = (p[2] >= R(0.0)) ? R(1.0) : R(-1.0);
        real_t ox = r_max(qx, R(0.0));
        real_t oy = r_max(qy, R(0.0));
        real_t oz = r_max(qz, R(0.0));
        real_t out_d = r_sqrt(ox * ox + oy * oy + oz * oz);
        if (out_d > IMPM_EPS_NORM) {
            real_t inv_d = R(1.0) / out_d;
            *phi_out = out_d;
            n_local[0] = sx * ox * inv_d;
            n_local[1] = sy * oy * inv_d;
            n_local[2] = sz * oz * inv_d;
        } else {
            *phi_out = r_max(qx, r_max(qy, qz));
            if (qx >= qy && qx >= qz) {
                n_local[0] = sx; n_local[1] = R(0.0); n_local[2] = R(0.0);
            } else if (qy >= qz) {
                n_local[0] = R(0.0); n_local[1] = sy; n_local[2] = R(0.0);
            } else {
                n_local[0] = R(0.0); n_local[1] = R(0.0); n_local[2] = sz;
            }
        }
        return true;
    }

    if (shape_type == 2) {
        real_t rad = p_params[0], hh = p_params[1];
        if (!r_isfinite(rad) || !r_isfinite(hh) || rad <= R(0.0) || hh < R(0.0)) {
            return false;
        }
        real_t rxy = r_sqrt(p[0] * p[0] + p[1] * p[1]);
        real_t dr = rxy - rad;
        real_t dz = r_abs(p[2]) - hh;
        real_t sz = (p[2] >= R(0.0)) ? R(1.0) : R(-1.0);
        real_t or_ = r_max(dr, R(0.0));
        real_t oz = r_max(dz, R(0.0));
        real_t out_d = r_sqrt(or_ * or_ + oz * oz);
        real_t ex = (rxy > IMPM_EPS_NORM) ? (p[0] / rxy) : R(1.0);
        real_t ey = (rxy > IMPM_EPS_NORM) ? (p[1] / rxy) : R(0.0);
        if (out_d > IMPM_EPS_NORM) {
            real_t inv_d = R(1.0) / out_d;
            *phi_out = out_d;
            n_local[0] = (or_ * inv_d) * ex;
            n_local[1] = (or_ * inv_d) * ey;
            n_local[2] = (oz * inv_d) * sz;
        } else {
            *phi_out = r_max(dr, dz);
            if (dr >= dz) {
                n_local[0] = ex; n_local[1] = ey; n_local[2] = R(0.0);
            } else {
                n_local[0] = R(0.0); n_local[1] = R(0.0); n_local[2] = sz;
            }
        }
        return true;
    }

    if (shape_type == 3) {
        real_t rad = p_params[0], hh = p_params[1];
        if (!r_isfinite(rad) || !r_isfinite(hh) || rad <= R(0.0) || hh < R(0.0)) {
            return false;
        }
        real_t cz = impm_clamp(p[2], -hh, hh);
        real_t dv[3] = {p[0], p[1], p[2] - cz};
        real_t d = impm_norm3(dv);
        *phi_out = d - rad;
        if (d > IMPM_EPS_NORM) {
            real_t inv_d = R(1.0) / d;
            n_local[0] = dv[0] * inv_d;
            n_local[1] = dv[1] * inv_d;
            n_local[2] = dv[2] * inv_d;
        } else if (r_abs(p[2]) <= hh) {
            n_local[0] = R(1.0); n_local[1] = R(0.0); n_local[2] = R(0.0);
        } else {
            n_local[0] = R(0.0);
            n_local[1] = R(0.0);
            n_local[2] = (p[2] >= R(0.0)) ? R(1.0) : R(-1.0);
        }
        return true;
    }

    return false;
}

extern "C" {

// Zero per-body active contact node counters prior to general rigid coupling.
__global__ void impm_zero_hit_count_kernel(
    uint64_t n_bodies,
    uint32_t* __restrict__ body_hit_count
) {
    uint64_t b = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (b >= n_bodies) return;
    body_hit_count[b] = 0u;
}

// Count approaching grid nodes contacting each general rigid body to scale effective inverse mass by k_b.
__global__ void impm_count_rigid_general_hits_kernel(
    uint64_t n_nodes,
    uint64_t ny,
    uint64_t nz,
    real_t origin_x, real_t origin_y, real_t origin_z,
    real_t dx,
    uint64_t n_bodies,
    real_t margin,
    const real_t* __restrict__ g_mass,
    const real_t* __restrict__ g_v,
    const real_t* __restrict__ body_pos,
    const real_t* __restrict__ body_quat,
    const real_t* __restrict__ body_vel,
    const real_t* __restrict__ body_omega,
    const int* __restrict__ body_shape_type,
    const real_t* __restrict__ body_shape_params,
    uint32_t* __restrict__ body_hit_count
) {
    uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (idx >= n_nodes || n_bodies == 0ULL) return;
    real_t m_i = g_mass[idx];
    if (!r_isfinite(m_i) || m_i <= IMPM_EPS_SAFE) return;
    uint64_t iz = idx % nz;
    uint64_t tmp = idx / nz;
    uint64_t iy = tmp % ny;
    uint64_t ix = tmp / ny;
    real_t xi[3] = {
        origin_x + (real_t)ix * dx,
        origin_y + (real_t)iy * dx,
        origin_z + (real_t)iz * dx,
    };
    uint64_t go = idx * 3ULL;
    real_t vi[3] = {g_v[go], g_v[go + 1ULL], g_v[go + 2ULL]};
    for (uint64_t b = 0ULL; b < n_bodies; ++b) {
        int stype = body_shape_type[b];
        if (stype < 0 || stype > 3) continue;
        uint64_t bo = b * 3ULL;
        uint64_t qo = b * 4ULL;
        real_t params[4] = {
            body_shape_params[qo], body_shape_params[qo + 1ULL],
            body_shape_params[qo + 2ULL], body_shape_params[qo + 3ULL],
        };
        real_t qb[4] = {
            body_quat[qo], body_quat[qo + 1ULL], body_quat[qo + 2ULL], body_quat[qo + 3ULL],
        };
        impm_q_normalize(qb);
        real_t r[3] = {xi[0] - body_pos[bo], xi[1] - body_pos[bo + 1ULL], xi[2] - body_pos[bo + 2ULL]};
        real_t p_local[3];
        impm_q_inv_rot(qb, r, p_local);
        real_t phi = R(0.0), n_local[3];
        if (!impm_primitive_local_sdf(stype, params, p_local, &phi, n_local)) continue;
        if (!r_isfinite(phi) || phi > margin) continue;
        real_t n[3];
        impm_q_rot(qb, n_local, n);
        real_t n_len = impm_norm3(n);
        if (n_len <= IMPM_EPS_NORM) continue;
        real_t inv_nl = R(1.0) / n_len;
        n[0] *= inv_nl; n[1] *= inv_nl; n[2] *= inv_nl;
        real_t vb[3] = {body_vel[bo], body_vel[bo + 1ULL], body_vel[bo + 2ULL]};
        real_t wb[3] = {body_omega[bo], body_omega[bo + 1ULL], body_omega[bo + 2ULL]};
        real_t w_x_r[3];
        impm_cross3(wb, r, w_x_r);
        real_t v_rel[3] = {vi[0] - (vb[0] + w_x_r[0]), vi[1] - (vb[1] + w_x_r[1]), vi[2] - (vb[2] + w_x_r[2])};
        real_t vn = impm_dot3(v_rel, n);
        if (r_isfinite(vn) && vn < R(0.0)) {
            atomicAdd(&body_hit_count[b], 1u);
        }
    }
}

// Exact two-way momentum-conserving impulse coupling between active MPM grid nodes and general
// SE(3) rigid primitive colliders (Sphere=0, Box=1, Cylinder=2, Capsule=3) with full rotated
// world-frame inverse inertia tensor I_w^{-1} = R diag(inv_i_body) R^T.
__global__ void impm_rigid_general_couple_kernel(
    uint64_t n_nodes,
    uint64_t ny,
    uint64_t nz,
    real_t origin_x, real_t origin_y, real_t origin_z,
    real_t dx,
    uint64_t n_bodies,
    real_t margin,
    real_t mu,
    const real_t* __restrict__ g_mass,
    real_t* __restrict__ g_v,
    const real_t* __restrict__ body_pos,
    const real_t* __restrict__ body_quat,
    const real_t* __restrict__ body_vel,
    const real_t* __restrict__ body_omega,
    const real_t* __restrict__ body_inv_mass,
    const real_t* __restrict__ body_inv_inertia,
    const int* __restrict__ body_shape_type,
    const real_t* __restrict__ body_shape_params,
    const uint32_t* __restrict__ body_hit_count,
    real_t* __restrict__ body_dv,
    real_t* __restrict__ body_dw
) {
    uint64_t idx = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (idx >= n_nodes || n_bodies == 0ULL) return;

    real_t m_i = g_mass[idx];
    if (!r_isfinite(m_i) || m_i <= IMPM_EPS_SAFE) return;

    uint64_t iz = idx % nz;
    uint64_t tmp = idx / nz;
    uint64_t iy = tmp % ny;
    uint64_t ix = tmp / ny;
    real_t xi[3] = {
        origin_x + (real_t)ix * dx,
        origin_y + (real_t)iy * dx,
        origin_z + (real_t)iz * dx,
    };

    uint64_t go = idx * 3ULL;
    real_t vi[3] = {g_v[go], g_v[go + 1ULL], g_v[go + 2ULL]};
    real_t inv_mi = R(1.0) / m_i;
    bool touched = false;

    for (uint64_t b = 0ULL; b < n_bodies; ++b) {
        int stype = body_shape_type[b];
        if (stype < 0 || stype > 3) continue;

        uint64_t bo = b * 3ULL;
        uint64_t qo = b * 4ULL;
        real_t params[4] = {
            body_shape_params[qo],
            body_shape_params[qo + 1ULL],
            body_shape_params[qo + 2ULL],
            body_shape_params[qo + 3ULL],
        };
        real_t qb[4] = {
            body_quat[qo],
            body_quat[qo + 1ULL],
            body_quat[qo + 2ULL],
            body_quat[qo + 3ULL],
        };
        impm_q_normalize(qb);

        real_t r[3] = {
            xi[0] - body_pos[bo],
            xi[1] - body_pos[bo + 1ULL],
            xi[2] - body_pos[bo + 2ULL],
        };
        real_t p_local[3];
        impm_q_inv_rot(qb, r, p_local);

        real_t phi = R(0.0);
        real_t n_local[3];
        if (!impm_primitive_local_sdf(stype, params, p_local, &phi, n_local)) continue;
        if (!r_isfinite(phi) || phi > margin) continue;

        real_t n[3];
        impm_q_rot(qb, n_local, n);
        real_t n_len = impm_norm3(n);
        if (n_len <= IMPM_EPS_NORM) continue;
        real_t inv_nl = R(1.0) / n_len;
        n[0] *= inv_nl; n[1] *= inv_nl; n[2] *= inv_nl;

        real_t vb[3] = {body_vel[bo], body_vel[bo + 1ULL], body_vel[bo + 2ULL]};
        real_t wb[3] = {body_omega[bo], body_omega[bo + 1ULL], body_omega[bo + 2ULL]};
        real_t w_x_r[3];
        impm_cross3(wb, r, w_x_r);
        real_t v_rel[3] = {
            vi[0] - (vb[0] + w_x_r[0]),
            vi[1] - (vb[1] + w_x_r[1]),
            vi[2] - (vb[2] + w_x_r[2]),
        };
        real_t vn = impm_dot3(v_rel, n);
        if (!r_isfinite(vn) || vn >= R(0.0)) continue;

        real_t inv_mb = body_inv_mass[b];
        if (!r_isfinite(inv_mb) || inv_mb < R(0.0)) inv_mb = R(0.0);
        real_t inv_ib[3] = {
            r_isfinite(body_inv_inertia[bo])        ? r_max(body_inv_inertia[bo], R(0.0))        : R(0.0),
            r_isfinite(body_inv_inertia[bo + 1ULL]) ? r_max(body_inv_inertia[bo + 1ULL], R(0.0)) : R(0.0),
            r_isfinite(body_inv_inertia[bo + 2ULL]) ? r_max(body_inv_inertia[bo + 2ULL], R(0.0)) : R(0.0),
        };

        real_t Rm[9], Iw_inv[9], Iw_inv_eff[9];
        impm_q_to_mat3(qb, Rm);
        impm_world_inv_inertia(Rm, inv_ib, Iw_inv);
        real_t k_b = (body_hit_count != nullptr && body_hit_count[b] > 1u)
            ? (real_t)body_hit_count[b]
            : R(1.0);
        real_t inv_mb_eff = k_b * inv_mb;
        #pragma unroll
        for (int m = 0; m < 9; ++m) Iw_inv_eff[m] = k_b * Iw_inv[m];

        real_t r_x_n[3];
        impm_cross3(r, n, r_x_n);
        real_t w_n = inv_mi + inv_mb_eff + impm_quad3(r_x_n, Iw_inv_eff);
        if (!r_isfinite(w_n) || w_n <= IMPM_EPS_W) continue;

        real_t j_n = r_max(-vn / w_n, R(0.0));
        real_t J[3] = {j_n * n[0], j_n * n[1], j_n * n[2]};

        if (mu > R(0.0) && j_n > R(0.0)) {
            real_t vt[3] = {
                v_rel[0] - vn * n[0],
                v_rel[1] - vn * n[1],
                v_rel[2] - vn * n[2],
            };
            real_t vt_norm = impm_norm3(vt);
            if (vt_norm > IMPM_EPS_SAFE) {
                real_t inv_vt = R(1.0) / vt_norm;
                real_t t[3] = {vt[0] * inv_vt, vt[1] * inv_vt, vt[2] * inv_vt};
                real_t r_x_t[3];
                impm_cross3(r, t, r_x_t);
                real_t w_t = inv_mi + inv_mb_eff + impm_quad3(r_x_t, Iw_inv_eff);
                if (r_isfinite(w_t) && w_t > IMPM_EPS_W) {
                    real_t lim = mu * j_n;
                    real_t j_t = impm_clamp(-impm_dot3(v_rel, t) / w_t, -lim, lim);
                    J[0] += j_t * t[0];
                    J[1] += j_t * t[1];
                    J[2] += j_t * t[2];
                }
            }
        }

        vi[0] += J[0] * inv_mi;
        vi[1] += J[1] * inv_mi;
        vi[2] += J[2] * inv_mi;
        touched = true;

        if (inv_mb > R(0.0) || inv_ib[0] > R(0.0) || inv_ib[1] > R(0.0) || inv_ib[2] > R(0.0)) {
            impm_atomic_add(&body_dv[bo],        -J[0] * inv_mb);
            impm_atomic_add(&body_dv[bo + 1ULL], -J[1] * inv_mb);
            impm_atomic_add(&body_dv[bo + 2ULL], -J[2] * inv_mb);
            real_t neg_r_x_J[3];
            impm_cross3(r, J, neg_r_x_J);
            neg_r_x_J[0] = -neg_r_x_J[0];
            neg_r_x_J[1] = -neg_r_x_J[1];
            neg_r_x_J[2] = -neg_r_x_J[2];
            real_t dw_w[3];
            impm_mat3_vec3(Iw_inv, neg_r_x_J, dw_w);
            impm_atomic_add(&body_dw[bo],        dw_w[0]);
            impm_atomic_add(&body_dw[bo + 1ULL], dw_w[1]);
            impm_atomic_add(&body_dw[bo + 2ULL], dw_w[2]);
        }
    }

    if (touched) {
        g_v[go]        = vi[0];
        g_v[go + 1ULL] = vi[1];
        g_v[go + 2ULL] = vi[2];
    }
}

// Apply accumulated world-frame rigid-body deltas (body_dv, body_dw) into (body_vel, body_omega),
// optionally advance SE(3) pose (body_pos += dt * body_vel, body_quat = normalize(exp(dt*w)*q)),
// and zero (body_dv, body_dw). When body_inv_inertia is non-null and advance_pos != 0, angular
// velocity is mapped through I_w(q_new)^{-1} * I_w(q_old) * w to exactly preserve world L_b for
// anisotropic rigid bodies (Cylinder/Box).
__global__ void impm_apply_body_se3_kernel(
    uint64_t n_bodies,
    real_t dt,
    int advance_pos,
    real_t* __restrict__ body_pos,
    real_t* __restrict__ body_quat,
    real_t* __restrict__ body_vel,
    real_t* __restrict__ body_omega,
    const real_t* __restrict__ body_inv_inertia,
    real_t* __restrict__ body_dv,
    real_t* __restrict__ body_dw
) {
    uint64_t b = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (b >= n_bodies) return;
    uint64_t bo = b * 3ULL;
    uint64_t qo = b * 4ULL;

    real_t dvx = body_dv[bo];
    real_t dvy = body_dv[bo + 1ULL];
    real_t dvz = body_dv[bo + 2ULL];
    real_t dwx = body_dw[bo];
    real_t dwy = body_dw[bo + 1ULL];
    real_t dwz = body_dw[bo + 2ULL];

    real_t vx = body_vel[bo]        + (r_isfinite(dvx) ? dvx : R(0.0));
    real_t vy = body_vel[bo + 1ULL] + (r_isfinite(dvy) ? dvy : R(0.0));
    real_t vz = body_vel[bo + 2ULL] + (r_isfinite(dvz) ? dvz : R(0.0));
    real_t w[3] = {
        body_omega[bo]        + (r_isfinite(dwx) ? dwx : R(0.0)),
        body_omega[bo + 1ULL] + (r_isfinite(dwy) ? dwy : R(0.0)),
        body_omega[bo + 2ULL] + (r_isfinite(dwz) ? dwz : R(0.0)),
    };

    if (advance_pos != 0) {
        body_pos[bo]        += dt * vx;
        body_pos[bo + 1ULL] += dt * vy;
        body_pos[bo + 2ULL] += dt * vz;

        real_t q_old[4] = {
            body_quat[qo],
            body_quat[qo + 1ULL],
            body_quat[qo + 2ULL],
            body_quat[qo + 3ULL],
        };
        impm_q_normalize(q_old);
        real_t q_new[4];
        impm_q_exp_step(w, dt, q_old, q_new);

        if (body_inv_inertia != nullptr) {
            real_t ii0 = body_inv_inertia[bo];
            real_t ii1 = body_inv_inertia[bo + 1ULL];
            real_t ii2 = body_inv_inertia[bo + 2ULL];
            if (r_isfinite(ii0) && r_isfinite(ii1) && r_isfinite(ii2) &&
                ii0 > IMPM_EPS_W && ii1 > IMPM_EPS_W && ii2 > IMPM_EPS_W) {
                real_t wb_old[3], wb_new[3], L_b[3], L_w[3], L_b_new[3];
                impm_q_inv_rot(q_old, w, wb_old);
                L_b[0] = wb_old[0] / ii0;
                L_b[1] = wb_old[1] / ii1;
                L_b[2] = wb_old[2] / ii2;
                impm_q_rot(q_old, L_b, L_w);
                impm_q_inv_rot(q_new, L_w, L_b_new);
                wb_new[0] = L_b_new[0] * ii0;
                wb_new[1] = L_b_new[1] * ii1;
                wb_new[2] = L_b_new[2] * ii2;
                impm_q_rot(q_new, wb_new, w);
            }
        }

        body_quat[qo]        = q_new[0];
        body_quat[qo + 1ULL] = q_new[1];
        body_quat[qo + 2ULL] = q_new[2];
        body_quat[qo + 3ULL] = q_new[3];
    }

    body_vel[bo]          = vx;
    body_vel[bo + 1ULL]   = vy;
    body_vel[bo + 2ULL]   = vz;
    body_omega[bo]        = w[0];
    body_omega[bo + 1ULL] = w[1];
    body_omega[bo + 2ULL] = w[2];

    body_dv[bo] = R(0.0);
    body_dv[bo + 1ULL] = R(0.0);
    body_dv[bo + 2ULL] = R(0.0);
    body_dw[bo] = R(0.0);
    body_dw[bo + 1ULL] = R(0.0);
    body_dw[bo + 2ULL] = R(0.0);
}

} // extern "C"
