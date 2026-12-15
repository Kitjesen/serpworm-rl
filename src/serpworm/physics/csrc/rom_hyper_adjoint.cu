// Batched 1-Thread-Per-Env Differentiable SerpWorm ROM Physics Engine (NVRTC).
//
// Forward-Tape + Analytical Implicit Function Theorem (IFT) Reverse-Mode Adjoint Kernel
// for the 5-segment / 10-plate / 20-wheel / 40-strip SerpWorm Reduced-Order Model (ROM).
//
// Architecture:
//   - 1 Thread = 1 Environment (32 envs/warp, bank-conflict-free SMEM 12x12 Cholesky tile).
//   - Splices single-source-of-truth math, 8-type pipe contact, RomConsts, and 1-strip
//     31-parameter nonlinear potential gradient verbatim from `rom_physics.cu` (read-only).
//   - Forward kernel records a compact coalesced SoA tape per substep:
//       * Markov dynamic state (280 floats/env: x[70], v[60], servo[10], tension[20],
//         spin[20], memory[60], ratchet_play[20], soil_sinkage[20])
//       * Cached 5 x 12x12 SPD Cholesky factors (450 floats/env: L[78] + inv_diag[12])
//   - Backward kernel runs exact reverse-mode IFT adjoint using ONLY cached Cholesky
//     triangular back-solves (zero matrix re-factorization!) and exact analytical VJPs
//     for SE(3) integration, mass/inertia, 40 nonlinear spring-steel strips, 4 yaw joints,
//     20 eccentric-crank Capstan tendons, 10 torque-derated servos, and 20 Option-1
//     metal needle-clutch ARPC ratchet wheels.
//   - Computes exact gradients w.r.t.:
//       * Initial Markov state (x0, v0, servo0, tension0, spin0, mem0, rplay0, sink0)
//       * Control sequence (servo_des[T, 10], yaw_des[T, 4])
//       * Differentiable physical & morphology parameters (10D; backward-compatible with 6D):
//           [0] wheel_mu, [1] stiffness_scale, [2] clutch_drag_nm,
//           [3] mass_scale, [4] yaw_kp, [5] yaw_kd,
//           [6] strip_thickness_scale (alpha_t), [7] bow_height_scale (alpha_b),
//           [8] seg_length_scale (alpha_L), [9] wheel_track_scale (alpha_W).

constexpr int AD_THREADS = 64;

// Compact Markov dynamic state SoA offsets (280 floats per env per substep, stride = S)
constexpr int AD_SO_X = 0;        // 70 (10 * 7)
constexpr int AD_SO_V = 70;       // 60 (10 * 6)
constexpr int AD_SO_SV = 130;     // 10
constexpr int AD_SO_TEN = 140;    // 20
constexpr int AD_SO_SPIN = 160;   // 20
constexpr int AD_SO_MEM = 180;    // 60 (20 * 3)
constexpr int AD_SO_RPLAY = 240;  // 20
constexpr int AD_SO_SINK = 260;   // 20
constexpr int AD_STATE_FLOATS = 280;

// Per-env static/auxiliary parameter SoA offsets (50 floats per env, stride = S)
// (Differentiable 10-param vector lives in separate `diff_params[B, 10]` tensor!)
constexpr int AD_PO_YTLIM = 0;
constexpr int AD_PO_YSLIM = 1;
constexpr int AD_PO_SVTLIM = 2;
constexpr int AD_PO_SVSLIM = 3;
constexpr int AD_PO_BETA = 4;
constexpr int AD_PO_PMASS = 5;    // 10 (5..14)
constexpr int AD_PO_TERR = 15;    // 5  (15..19): roll, hc_k, unload_r, rut_lat_k, mu_lat_r
constexpr int AD_PO_DYN = 20;     // 7  (20..26): backlash, static_mu_r, patch_r, cap_mt, slack, yaw_sf, sv_db
constexpr int AD_PO_GGEOM = 27;   // 5  (27..31): sx, sy, amp, kx, ky
constexpr int AD_PO_PIPE = 32;    // 12 (32..43)
constexpr int AD_PO_WALL = 44;    // 5  (44..48)
constexpr int AD_PARAM_FLOATS = 50;

// Indices into differentiable per-env parameter vector diff_params[b * DP_COUNT + idx]
constexpr int DP_WMU = 0;
constexpr int DP_STIFF = 1;
constexpr int DP_CLUTCH = 2;
constexpr int DP_MASS = 3;
constexpr int DP_YKP = 4;
constexpr int DP_YKD = 5;
constexpr int DP_ATHICK = 6;
constexpr int DP_ABOW = 7;
constexpr int DP_ALEN = 8;
constexpr int DP_AWHEEL = 9;
constexpr int DP_COUNT = 10;

__constant__ RomConsts c_rom_ad;

// Multi-Fidelity Trust-Region Local FEM Tangent Table (324 floats = 1296 bytes in constant cache).
// When enabled_f <= 0.5f and crank_work_mode <= 0.5f, the kernel is 100% bit-identical to legacy scalar mode.
struct MfRomTangents {
    float enabled_f;          // > 0.5f activates FEM-exact local Taylor ROM + arc-length mass + wheel parallel-axis inertia
    float alpha0[4];          // trust-region center (alpha_t0, alpha_b0, alpha_L0, alpha_W0)
    float dK0_u[3][6][6];     // FEM central-FD d(K0_u)/d(alpha_j) for j in {0:t, 1:b, 2:L}
    float dK0_std[3][6][6];   // FEM central-FD d(K0_std)/d(alpha_j) for j in {0:t, 1:b, 2:L}
    float dcoef_nl[3][31];    // FEM central-FD d(coef_nl)/d(alpha_j) for j in {0:t, 1:b, 2:L}
    float sm_ratio0;          // exact parabolic strip mass ratio at alpha0
    float d_sm_ratio[3];      // exact d(strip_mass_ratio)/d(alpha_j) at alpha0
    float wheel_y0_m;         // nominal half wheel track (m)
    float r_plate_min;        // fixed chassis hull pipe-clearance floor (m, e.g. 0.074)
    float crank_work_mode;    // > 0.5f uses exact eccentric-crank lever(sv) * d_sv + yaw shaft work
    float bow_inv_ab0;        // 1.0f / alpha_b0 so center_rom bow_coef scales as alpha_b / alpha_b0
    float _pad[2];
};
__constant__ MfRomTangents c_mf_ad;

__device__ __forceinline__ float mf_K0_u(bool mf_on, const float da[3], int r, int c) {
    float v = c_rom_ad.K0_u[r][c];
    if (mf_on) {
        v += da[0] * c_mf_ad.dK0_u[0][r][c]
           + da[1] * c_mf_ad.dK0_u[1][r][c]
           + da[2] * c_mf_ad.dK0_u[2][r][c];
    }
    return v;
}

__device__ __forceinline__ float mf_K0_std(bool mf_on, const float da[3], int r, int c) {
    float v = c_rom_ad.K0_std[r][c];
    if (mf_on) {
        v += da[0] * c_mf_ad.dK0_std[0][r][c]
           + da[1] * c_mf_ad.dK0_std[1][r][c]
           + da[2] * c_mf_ad.dK0_std[2][r][c];
    }
    return v;
}

// ---------------------------------------------------------------------------
// Analytical Reverse-Mode Primitives (3D / Quaternion / SE(3) / NL 1-Strip)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void cross3f_bwd(
    const float a[3], const float b[3], const float bar_c[3],
    float bar_a[3], float bar_b[3]
) {
    // c = a x b => bar_a += b x bar_c, bar_b += bar_c x a
    bar_a[0] += b[1] * bar_c[2] - b[2] * bar_c[1];
    bar_a[1] += b[2] * bar_c[0] - b[0] * bar_c[2];
    bar_a[2] += b[0] * bar_c[1] - b[1] * bar_c[0];

    bar_b[0] += bar_c[1] * a[2] - bar_c[2] * a[1];
    bar_b[1] += bar_c[2] * a[0] - bar_c[0] * a[2];
    bar_b[2] += bar_c[0] * a[1] - bar_c[1] * a[0];
}

__device__ __forceinline__ void unit3f_bwd(
    const float a[3], const float u[3], const float bar_u[3], float bar_a[3]
) {
    float n2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
    if (n2 <= 1e-24f) return;
    float inv = rsqrtf(n2);
    float d = bar_u[0] * u[0] + bar_u[1] * u[1] + bar_u[2] * u[2];
    bar_a[0] += inv * (bar_u[0] - d * u[0]);
    bar_a[1] += inv * (bar_u[1] - d * u[1]);
    bar_a[2] += inv * (bar_u[2] - d * u[2]);
}

__device__ __forceinline__ void qmulf_bwd(
    const float a[4], const float b[4], const float bar_out[4],
    float bar_a[4], float bar_b[4]
) {
    float bc[4] = {-b[0], -b[1], -b[2], b[3]};
    float ac[4] = {-a[0], -a[1], -a[2], a[3]};
    float da[4], db[4];
    qmulf(bar_out, bc, da);
    qmulf(ac, bar_out, db);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        bar_a[i] += da[i];
        bar_b[i] += db[i];
    }
}

__device__ __forceinline__ void qrotf_bwd(
    const float q[4], const float v[3], const float bar_out[3],
    float bar_q[4], float bar_v[3]
) {
    float qv[3] = {q[0], q[1], q[2]};
    float t[3] = {
        2.0f * (qv[1] * v[2] - qv[2] * v[1]),
        2.0f * (qv[2] * v[0] - qv[0] * v[2]),
        2.0f * (qv[0] * v[1] - qv[1] * v[0])
    };
    bar_v[0] += bar_out[0];
    bar_v[1] += bar_out[1];
    bar_v[2] += bar_out[2];
    bar_q[3] += bar_out[0] * t[0] + bar_out[1] * t[1] + bar_out[2] * t[2];

    float bar_t[3] = {q[3] * bar_out[0], q[3] * bar_out[1], q[3] * bar_out[2]};
    float bar_qv[3] = {0.0f, 0.0f, 0.0f};
    // out += cross(qv, t)
    cross3f_bwd(qv, t, bar_out, bar_qv, bar_t);
    // t = 2 * cross(qv, v)
    float bar_t2[3] = {2.0f * bar_t[0], 2.0f * bar_t[1], 2.0f * bar_t[2]};
    cross3f_bwd(qv, v, bar_t2, bar_qv, bar_v);
    bar_q[0] += bar_qv[0];
    bar_q[1] += bar_qv[1];
    bar_q[2] += bar_qv[2];
}

__device__ __forceinline__ void qmatf_bwd(
    const float q[4], const float bar_R[9], float bar_q[4]
) {
    float x = q[0], y = q[1], z = q[2], w = q[3];
    float b13 = bar_R[1] + bar_R[3];
    float b26 = bar_R[2] + bar_R[6];
    float b57 = bar_R[5] + bar_R[7];
    float d75 = bar_R[7] - bar_R[5];
    float d26 = bar_R[2] - bar_R[6];
    float d31 = bar_R[3] - bar_R[1];

    bar_q[0] += 2.0f * (-2.0f * x * (bar_R[4] + bar_R[8]) + y * b13 + z * b26 + w * d75);
    bar_q[1] += 2.0f * (-2.0f * y * (bar_R[0] + bar_R[8]) + x * b13 + z * b57 + w * d26);
    bar_q[2] += 2.0f * (-2.0f * z * (bar_R[0] + bar_R[4]) + x * b26 + y * b57 + w * d31);
    bar_q[3] += 2.0f * (x * d75 + y * d26 + z * d31);
}

__device__ __forceinline__ void qlogf_smooth(const float q_in[4], float out[3]) {
    float s = (q_in[3] < 0.0f) ? -1.0f : 1.0f;
    float x = s * q_in[0], y = s * q_in[1], z = s * q_in[2], w = s * q_in[3];
    float n2 = x * x + y * y + z * z;
    float n = sqrtf(n2);
    float scale;
    if (n > 1e-4f) {
        scale = 2.0f * atan2f(n, w) / n;
    } else {
        float ws = fmaxf(w, 1e-6f);
        float inv_w = 1.0f / ws;
        scale = 2.0f * inv_w * (1.0f - n2 * (inv_w * inv_w) * (1.0f / 3.0f));
    }
    out[0] = x * scale;
    out[1] = y * scale;
    out[2] = z * scale;
}

__device__ __forceinline__ void qlogf_bwd(
    const float q_in[4], const float bar_out[3], float bar_q[4]
) {
    float s = (q_in[3] < 0.0f) ? -1.0f : 1.0f;
    float x = s * q_in[0], y = s * q_in[1], z = s * q_in[2], w = s * q_in[3];
    float n2 = x * x + y * y + z * z;
    float n = sqrtf(n2);
    float r2 = fmaxf(n2 + w * w, 1e-24f);
    float sc, d_sc_dn_over_n;
    if (n > 1e-4f) {
        sc = 2.0f * atan2f(n, w) / n;
        d_sc_dn_over_n = (2.0f * w / r2 - sc) / n2;
    } else {
        float ws = fmaxf(w, 1e-6f);
        float inv_w = 1.0f / ws;
        float inv_w2 = inv_w * inv_w;
        sc = 2.0f * inv_w * (1.0f - n2 * inv_w2 * (1.0f / 3.0f));
        d_sc_dn_over_n = -(4.0f / 3.0f) * inv_w * inv_w2;
    }
    float p = bar_out[0] * x + bar_out[1] * y + bar_out[2] * z;
    bar_q[0] += s * (sc * bar_out[0] + p * d_sc_dn_over_n * x);
    bar_q[1] += s * (sc * bar_out[1] + p * d_sc_dn_over_n * y);
    bar_q[2] += s * (sc * bar_out[2] + p * d_sc_dn_over_n * z);
    bar_q[3] += s * (p * (-2.0f / r2));
}

__device__ __forceinline__ void qexp_half_bwd(
    const float o[3], const float bar_eq[4], float bar_o[3]
) {
    // Forward: t2 = ||o||^2, th = sqrt(t2), sc = sin(th)/th, eq = [sc * o, cos(th)]
    float t2 = o[0] * o[0] + o[1] * o[1] + o[2] * o[2];
    float th = sqrtf(t2);
    float sc = (th < 1e-4f) ? (1.0f - t2 * (1.0f / 6.0f)) : (sinf(th) / th);
    float c1 = (th < 1e-3f) ? (-1.0f / 3.0f + t2 * (1.0f / 30.0f)) : ((cosf(th) - sc) / t2);
    float dot_eo = bar_eq[0] * o[0] + bar_eq[1] * o[1] + bar_eq[2] * o[2];
    float coef_o = c1 * dot_eo - sc * bar_eq[3];
    bar_o[0] += sc * bar_eq[0] + coef_o * o[0];
    bar_o[1] += sc * bar_eq[1] + coef_o * o[1];
    bar_o[2] += sc * bar_eq[2] + coef_o * o[2];
}

// Exact reverse-mode of `eval_1strip_nl_grad_f` (Hessian-vector product H_nl(u_c)^T * bar_g)
__device__ __forceinline__ void eval_1strip_nl_grad_bwd_f(
    float xa, float yr, float zl, float tx, float by, float bz,
    const float coef[31],
    const float bar_g[6],
    float out_bar_u[6]
) {
    const float g0 = bar_g[0], g1 = bar_g[1], g2 = bar_g[2];
    const float g3 = bar_g[3], g4 = bar_g[4], g5 = bar_g[5];
    const float xa2 = xa * xa, yr2 = yr * yr, bz2 = bz * bz;

    float bxa = 0.0f, byr = 0.0f, bzl = 0.0f, btx = 0.0f, bby = 0.0f, bbz = 0.0f;

    // Degree 3 (indices 0..9)
    bbz += coef[0] * (6.0f * bz * g5);
    byr += coef[1] * (2.0f * bz * g5);
    bbz += coef[1] * (2.0f * bz * g1 + 2.0f * yr * g5);
    byr += coef[2] * (2.0f * bz * g1 + 2.0f * yr * g5);
    bbz += coef[2] * (2.0f * yr * g1);
    byr += coef[3] * (6.0f * yr * g1);

    bxa += coef[4] * (2.0f * bz * g5);
    bbz += coef[4] * (2.0f * bz * g0 + 2.0f * xa * g5);
    bxa += coef[5] * (bz * g1 + yr * g5);
    byr += coef[5] * (bz * g0 + xa * g5);
    bbz += coef[5] * (yr * g0 + xa * g1);
    bxa += coef[6] * (2.0f * yr * g1);
    byr += coef[6] * (2.0f * yr * g0 + 2.0f * xa * g1);

    bxa += coef[7] * (2.0f * bz * g0 + 2.0f * xa * g5);
    bbz += coef[7] * (2.0f * xa * g0);
    bxa += coef[8] * (2.0f * yr * g0 + 2.0f * xa * g1);
    byr += coef[8] * (2.0f * xa * g0);
    bxa += coef[9] * (6.0f * xa * g0);

    // Degree 4 (indices 10..24)
    bbz += coef[10] * (12.0f * bz2 * g5);
    byr += coef[11] * (3.0f * bz2 * g5);
    bbz += coef[11] * (3.0f * bz2 * g1 + 6.0f * yr * bz * g5);
    byr += coef[12] * (2.0f * bz2 * g1 + 4.0f * yr * bz * g5);
    bbz += coef[12] * (4.0f * yr * bz * g1 + 2.0f * yr2 * g5);
    byr += coef[13] * (6.0f * yr * bz * g1 + 3.0f * yr2 * g5);
    bbz += coef[13] * (3.0f * yr2 * g1);
    byr += coef[14] * (12.0f * yr2 * g1);

    bxa += coef[15] * (3.0f * bz2 * g5);
    bbz += coef[15] * (3.0f * bz2 * g0 + 6.0f * xa * bz * g5);
    bxa += coef[16] * (bz2 * g1 + 2.0f * yr * bz * g5);
    byr += coef[16] * (bz2 * g0 + 2.0f * xa * bz * g5);
    bbz += coef[16] * (2.0f * yr * bz * g0 + 2.0f * xa * bz * g1 + 2.0f * xa * yr * g5);
    bxa += coef[17] * (2.0f * yr * bz * g1 + yr2 * g5);
    byr += coef[17] * (2.0f * yr * bz * g0 + 2.0f * xa * bz * g1 + 2.0f * xa * yr * g5);
    bbz += coef[17] * (yr2 * g0 + 2.0f * xa * yr * g1);
    bxa += coef[18] * (3.0f * yr2 * g1);
    byr += coef[18] * (3.0f * yr2 * g0 + 6.0f * xa * yr * g1);

    bxa += coef[19] * (2.0f * bz2 * g0 + 4.0f * xa * bz * g5);
    bbz += coef[19] * (4.0f * xa * bz * g0 + 2.0f * xa2 * g5);
    bxa += coef[20] * (2.0f * yr * bz * g0 + 2.0f * xa * bz * g1 + 2.0f * xa * yr * g5);
    byr += coef[20] * (2.0f * xa * bz * g0 + xa2 * g5);
    bbz += coef[20] * (2.0f * xa * yr * g0 + xa2 * g1);
    bxa += coef[21] * (2.0f * yr2 * g0 + 4.0f * xa * yr * g1);
    byr += coef[21] * (4.0f * xa * yr * g0 + 2.0f * xa2 * g1);

    bxa += coef[22] * (6.0f * xa * bz * g0 + 3.0f * xa2 * g5);
    bbz += coef[22] * (3.0f * xa2 * g0);
    bxa += coef[23] * (6.0f * xa * yr * g0 + 3.0f * xa2 * g1);
    byr += coef[23] * (3.0f * xa2 * g0);
    bxa += coef[24] * (12.0f * xa2 * g0);

    // Out-of-plane quadratic * xa (indices 25..30)
    bxa += coef[25] * (zl * g2);
    bzl += coef[25] * (zl * g0 + xa * g2);

    bxa += coef[26] * (tx * g2 + zl * g3);
    bzl += coef[26] * (tx * g0 + xa * g3);
    btx += coef[26] * (zl * g0 + xa * g2);

    bxa += coef[27] * (by * g2 + zl * g4);
    bzl += coef[27] * (by * g0 + xa * g4);
    bby += coef[27] * (zl * g0 + xa * g2);

    bxa += coef[28] * (tx * g3);
    btx += coef[28] * (tx * g0 + xa * g3);

    bxa += coef[29] * (by * g3 + tx * g4);
    btx += coef[29] * (by * g0 + xa * g4);
    bby += coef[29] * (tx * g0 + xa * g3);

    bxa += coef[30] * (by * g4);
    bby += coef[30] * (by * g0 + xa * g4);

    out_bar_u[0] = bxa;
    out_bar_u[1] = byr;
    out_bar_u[2] = bzl;
    out_bar_u[3] = btx;
    out_bar_u[4] = bby;
    out_bar_u[5] = bbz;
}

// ---------------------------------------------------------------------------
// Bank-Conflict-Free SMEM Cholesky Factor & Global SoA Triangular Back-Solve
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool ad_chol_factor_and_solve_smem(
    float (* __restrict__ smem_S)[AD_THREADS],
    int tid,
    float inv_diag[12],
    float rhs[12]
) {
    for (int i = 0; i < 12; ++i) {
        const int row_i = (i * (i + 1)) >> 1;
        for (int j = 0; j < i; ++j) {
            const int row_j = (j * (j + 1)) >> 1;
            float sum = smem_S[row_i + j][tid];
            for (int k = 0; k < j; ++k) {
                sum -= smem_S[row_i + k][tid] * smem_S[row_j + k][tid];
            }
            smem_S[row_i + j][tid] = sum * inv_diag[j];
        }
        float d = smem_S[row_i + i][tid];
        for (int k = 0; k < i; ++k) {
            float l_ik = smem_S[row_i + k][tid];
            d -= l_ik * l_ik;
        }
        if (!(d > 1e-12f)) return false;
        float lii = sqrtf(d);
        smem_S[row_i + i][tid] = lii;
        inv_diag[i] = 1.0f / lii;
    }
    for (int i = 0; i < 12; ++i) {
        const int row_i = (i * (i + 1)) >> 1;
        float sum = rhs[i];
        for (int k = 0; k < i; ++k) sum -= smem_S[row_i + k][tid] * rhs[k];
        rhs[i] = sum * inv_diag[i];
    }
    for (int i = 11; i >= 0; --i) {
        float sum = rhs[i];
        for (int k = i + 1; k < 12; ++k) {
            const int row_k = (k * (k + 1)) >> 1;
            sum -= smem_S[row_k + i][tid] * rhs[k];
        }
        rhs[i] = sum * inv_diag[i];
    }
    return true;
}

__device__ __forceinline__ void ad_chol_solve_only_soa(
    const float* __restrict__ L_base,
    int64_t S,
    float rhs[12]
) {
    const float* inv_d = L_base + (int64_t)78 * S;
    for (int i = 0; i < 12; ++i) {
        const int row_i = (i * (i + 1)) >> 1;
        float sum = rhs[i];
        for (int k = 0; k < i; ++k) sum -= L_base[(int64_t)(row_i + k) * S] * rhs[k];
        rhs[i] = sum * inv_d[(int64_t)i * S];
    }
    for (int i = 11; i >= 0; --i) {
        float sum = rhs[i];
        for (int k = i + 1; k < 12; ++k) {
            const int row_k = (k * (k + 1)) >> 1;
            sum -= L_base[(int64_t)(row_k + i) * S] * rhs[k];
        }
        rhs[i] = sum * inv_d[(int64_t)i * S];
    }
}

// ---------------------------------------------------------------------------
// Exact Analytical Pipe / Corridor-Wall / 3-Point Strip-Bow Contact Helpers
// (Zero capturing lambdas; sm_120 NVRTC-safe modular __device__ helpers)
// ---------------------------------------------------------------------------

__device__ __noinline__ void ad_add_bow_stiffness_smem(
    float (* __restrict__ smem_S)[AD_THREADS],
    int tid,
    const float bow_k_c[6],
    const float r0b[3],
    const float r1b[3]
) {
    // Accumulate J_bow^T * K_bow * J_bow into packed 12x12 lower triangle smem_S,
    // where v_bp = 0.5 * (v0_lin + w0 x r0b + v1_lin + w1 x r1b) = J_bow * v_seg.
    float K[3][3];
    K[0][0] = bow_k_c[0]; K[0][1] = bow_k_c[1]; K[0][2] = bow_k_c[3];
    K[1][0] = bow_k_c[1]; K[1][1] = bow_k_c[2]; K[1][2] = bow_k_c[4];
    K[2][0] = bow_k_c[3]; K[2][1] = bow_k_c[4]; K[2][2] = bow_k_c[5];

    float Jb[3][12];
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        #pragma unroll
        for (int c = 0; c < 12; ++c) Jb[a][c] = 0.0f;
    }
    Jb[0][0] = 0.5f; Jb[1][1] = 0.5f; Jb[2][2] = 0.5f;
    Jb[0][4] =  0.5f * r0b[2]; Jb[0][5] = -0.5f * r0b[1];
    Jb[1][3] = -0.5f * r0b[2]; Jb[1][5] =  0.5f * r0b[0];
    Jb[2][3] =  0.5f * r0b[1]; Jb[2][4] = -0.5f * r0b[0];

    Jb[0][6] = 0.5f; Jb[1][7] = 0.5f; Jb[2][8] = 0.5f;
    Jb[0][10] =  0.5f * r1b[2]; Jb[0][11] = -0.5f * r1b[1];
    Jb[1][9]  = -0.5f * r1b[2]; Jb[1][11] =  0.5f * r1b[0];
    Jb[2][9]  =  0.5f * r1b[1]; Jb[2][10] = -0.5f * r1b[0];

    float KJ[3][12];
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        #pragma unroll
        for (int c = 0; c < 12; ++c) {
            KJ[a][c] = K[a][0] * Jb[0][c] + K[a][1] * Jb[1][c] + K[a][2] * Jb[2][c];
        }
    }
    for (int r = 0; r < 12; ++r) {
        const int roff = (r * (r + 1)) >> 1;
        for (int c = 0; c <= r; ++c) {
            smem_S[roff + c][tid] += Jb[0][r] * KJ[0][c] + Jb[1][r] * KJ[1][c] + Jb[2][r] * KJ[2][c];
        }
    }
}

__device__ __forceinline__ float ad_surface_raw_fn(
    const float vel[3],
    float pen,
    const float n[3],
    float k_w,
    float c_w
) {
    if (pen <= 0.0f || k_w <= 0.0f) return 0.0f;
    float vn = vel[0] * n[0] + vel[1] * n[1] + vel[2] * n[2];
    float raw_fn = k_w * pen - c_w * vn;
    return (raw_fn > 0.0f) ? raw_fn : 0.0f;
}

__device__ __forceinline__ void accumulate_surface_contact_3d_bwd_f(
    const float vel[3],
    float pen,
    const float n[3],
    float k_w,
    float c_w,
    float mu_w,
    float h,
    int imp_c,
    const float lam_pt[3],
    const float u_pt[3],
    float bar_fn_acc,
    float bar_vel[3],
    float& bar_pen,
    float bar_n[3],
    float bar_lam_pt[3],
    float bar_u_pt[3]
) {
    if (pen <= 0.0f || k_w <= 0.0f) return;
    const float vn = vel[0] * n[0] + vel[1] * n[1] + vel[2] * n[2];
    const float raw_fn = k_w * pen - c_w * vn;
    if (raw_fn <= 0.0f) return;

    const float vt[3] = {vel[0] - vn * n[0], vel[1] - vn * n[1], vel[2] - vn * n[2]};
    const float vt_mag = sqrtf(vt[0] * vt[0] + vt[1] * vt[1] + vt[2] * vt[2]);
    const float v_reg = 0.015f;
    const float th = tanhf(vt_mag / v_reg);
    const float sech2 = fmaxf(1.0f - th * th, 0.0f);
    const float inv_vt = (vt_mag > 1e-7f) ? (th / vt_mag) : (1.0f / v_reg);
    const float fscale = -mu_w * raw_fn * inv_vt;

    const float ln = lam_pt[0] * n[0] + lam_pt[1] * n[1] + lam_pt[2] * n[2];
    const float un = u_pt[0] * n[0] + u_pt[1] * n[1] + u_pt[2] * n[2];
    const float lv = lam_pt[0] * vt[0] + lam_pt[1] * vt[1] + lam_pt[2] * vt[2];

    float bar_raw_fn = bar_fn_acc + h * ln + h * (-mu_w * inv_vt) * lv;
    float bar_inv_vt = h * (-mu_w * raw_fn) * lv;
    float bar_vt[3] = {(h * fscale) * lam_pt[0], (h * fscale) * lam_pt[1], (h * fscale) * lam_pt[2]};
    float bar_ln = h * raw_fn;
    float bar_un = 0.0f;
    float bar_vn = 0.0f;

    #pragma unroll
    for (int c = 0; c < 3; ++c) bar_lam_pt[c] += (h * fscale) * vt[c];

    float bar_th = 0.0f;
    if (imp_c == 1) {
        const float ct = (mu_w * raw_fn / v_reg) * sech2;
        const float dv_lu = lam_pt[0] * (vel[0] - u_pt[0]) + lam_pt[1] * (vel[1] - u_pt[1]) + lam_pt[2] * (vel[2] - u_pt[2]);
        const float bar_ct = h * (dv_lu - ln * (vn - un));
        bar_vn += h * (c_w - ct) * ln;
        bar_un += -h * (c_w - ct) * ln - (h * h * k_w) * ln;
        bar_ln += h * (c_w - ct) * (vn - un) - (h * h * k_w) * un;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            bar_vel[c] += (h * ct) * lam_pt[c];
            bar_lam_pt[c] += (h * ct) * (vel[c] - u_pt[c]);
            bar_u_pt[c] += -(h * ct) * lam_pt[c];
        }
        bar_raw_fn += bar_ct * (mu_w / v_reg) * sech2;
        bar_th += bar_ct * (mu_w * raw_fn / v_reg) * (-2.0f * th);
    }

    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        bar_lam_pt[c] += bar_ln * n[c];
        bar_u_pt[c] += bar_un * n[c];
        bar_n[c] += bar_ln * lam_pt[c] + bar_un * u_pt[c];
    }

    if (vt_mag > 1e-7f) {
        bar_th += bar_inv_vt / vt_mag;
        const float bar_vt_mag = bar_inv_vt * (-th / (vt_mag * vt_mag)) + bar_th * (sech2 / v_reg);
        const float inv_m = 1.0f / vt_mag;
        #pragma unroll
        for (int c = 0; c < 3; ++c) bar_vt[c] += bar_vt_mag * (vt[c] * inv_m);
    }

    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        bar_vel[c] += bar_vt[c];
        bar_n[c] += -vn * bar_vt[c];
    }
    bar_vn += -(bar_vt[0] * n[0] + bar_vt[1] * n[1] + bar_vt[2] * n[2]);

    bar_pen += bar_raw_fn * k_w;
    bar_vn += -bar_raw_fn * c_w;

    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        bar_vel[c] += bar_vn * n[c];
        bar_n[c] += bar_vn * vel[c];
    }
}

__device__ __noinline__ void eval_pipe_contact_bwd_f(
    const float pos[3],
    const float vel[3],
    const float pc[12],
    float node_radius,
    float h,
    int imp_c,
    float k_scale,
    float c_wall,
    const float lam_pt[3],
    const float u_pt[3],
    float g_wall_env,
    float bar_pos[3],
    float bar_vel[3],
    float bar_lam_pt[3],
    float bar_u_pt[3],
    float& bar_node_radius
) {
    const float ptype = pc[0];
    const float k_w = pc[10] * k_scale;
    if (ptype < 0.5f || k_w <= 0.0f) return;

    const float y0 = pc[1];
    const float r_in = pc[2];
    const float x_en = pc[3];
    const float x_b = pc[4];
    const float R_b = fmaxf(pc[5], 1e-3f);
    const float ang = pc[6];
    const float sgn = (pc[7] >= 0.0f) ? 1.0f : -1.0f;
    const float L_ex = pc[8];
    const float z_c = pc[9];
    const float r_fil = fmaxf(pc[11], 1e-4f);

    const float px = pos[0], py = pos[1], pz = pos[2];
    const float funnel = 0.08f;
    const bool in_fun = (px <= x_en + funnel) && (px > x_en);
    const float u_fun = fminf(fmaxf((x_en + funnel - px) / funnel, 0.0f), 1.0f);
    const float r_flare = in_fun ? (0.055f * (1.0f - u_fun)) : 0.0f;
    const float dr_flare_dpx = in_fun ? (0.055f / funnel) : 0.0f;
    const float r_eff = fmaxf(r_in + r_flare - node_radius, 0.005f);

    if (ptype < 3.5f || (ptype > 4.5f && ptype < 5.5f) || (ptype > 7.5f && ptype < 8.5f)) {
        float qx = 0.0f, qy = 0.0f;
        float arc_cx = 0.0f, arc_cy = 0.0f;
        int q_mode = 0; // 0=fixed, 1=qx=px, 2=qy=py, 3=arc radial projection
        bool active_c = false;
        float rf_used = r_flare;
        bool flare_active = in_fun;

        if (ptype < 1.5f) {
            if (px <= x_en + funnel && px >= x_b) {
                qx = px; qy = y0; q_mode = 1; active_c = true;
            }
        } else if (ptype < 2.5f) {
            const float cy2 = y0 + sgn * R_b;
            const float ax_a = fminf(fmaxf(px, x_b), x_en + funnel);
            const float ay_a = y0;
            const float d2_a = (px - ax_a) * (px - ax_a) + (py - ay_a) * (py - ay_a);
            const int ma = (px > x_b && px < x_en + funnel) ? 1 : 0;

            const float alpha_raw = atan2f(-(px - x_b), -sgn * (py - cy2));
            const float alpha = fminf(fmaxf(alpha_raw, 0.0f), 1.5707963f);
            const float ax_b = x_b - R_b * sinf(alpha);
            const float ay_b = cy2 - sgn * R_b * cosf(alpha);
            const float d2_b = (px - ax_b) * (px - ax_b) + (py - ay_b) * (py - ay_b);
            const int mb = (alpha_raw > 0.0f && alpha_raw < 1.5707963f) ? 3 : 0;

            const float ax_c = x_b - R_b;
            const float sy_raw = sgn * (py - cy2);
            const float sy_c = fminf(fmaxf(sy_raw, 0.0f), L_ex);
            const float ay_c = cy2 + sgn * sy_c;
            const float d2_c = (px - ax_c) * (px - ax_c) + (py - ay_c) * (py - ay_c);
            const int mc = (sy_raw > 0.0f && sy_raw < L_ex) ? 2 : 0;

            qx = ax_a; qy = ay_a; q_mode = ma; float bd2 = d2_a;
            if (d2_b < bd2) { qx = ax_b; qy = ay_b; q_mode = mb; arc_cx = x_b; arc_cy = cy2; bd2 = d2_b; }
            if (d2_c < bd2) { qx = ax_c; qy = ay_c; q_mode = mc; }
            const bool past_in = (px > x_en + funnel) && (d2_a <= d2_b) && (d2_a <= d2_c);
            const bool past_out = (sy_raw > L_ex) && (d2_c <= d2_a) && (d2_c <= d2_b);
            active_c = (!past_in) && (!past_out);
        } else if (ptype < 3.5f) {
            const float phi = fminf(fmaxf(ang, 0.1f), 1.5707963f);
            const float dx_a = R_b * sinf(phi), dy_a = R_b * (1.0f - cosf(phi));
            const float sx1 = fminf(fmaxf(px, x_b), x_en + funnel), sy1 = y0;
            const float d1 = (px - sx1) * (px - sx1) + (py - sy1) * (py - sy1);
            const int m1 = (px > x_b && px < x_en + funnel) ? 1 : 0;

            const float c1x = x_b, c1y = y0 + sgn * R_b;
            const float a1_raw = atan2f(-(px - c1x), -sgn * (py - c1y));
            const float a1 = fminf(fmaxf(a1_raw, 0.0f), phi);
            const float sx2 = c1x - R_b * sinf(a1), sy2 = c1y - sgn * R_b * cosf(a1);
            const float d2 = (px - sx2) * (px - sx2) + (py - sy2) * (py - sy2);
            const int m2 = (a1_raw > 0.0f && a1_raw < phi) ? 3 : 0;

            const float c2x = x_b - 2.0f * dx_a, c2y = y0 + sgn * (2.0f * dy_a - R_b);
            const float a2_raw = atan2f(px - c2x, sgn * (py - c2y));
            const float a2 = fminf(fmaxf(a2_raw, 0.0f), phi);
            const float sx3 = c2x + R_b * sinf(a2), sy3 = c2y + sgn * R_b * cosf(a2);
            const float d3 = (px - sx3) * (px - sx3) + (py - sy3) * (py - sy3);
            const int m3 = (a2_raw > 0.0f && a2_raw < phi) ? 3 : 0;

            const float y_ex = y0 + sgn * 2.0f * dy_a;
            const float sx4 = fminf(fmaxf(px, c2x - L_ex), c2x), sy4 = y_ex;
            const float d4 = (px - sx4) * (px - sx4) + (py - sy4) * (py - sy4);
            const int m4 = (px > c2x - L_ex && px < c2x) ? 1 : 0;

            qx = sx1; qy = sy1; q_mode = m1; float bd = d1;
            if (d2 < bd) { qx = sx2; qy = sy2; q_mode = m2; arc_cx = c1x; arc_cy = c1y; bd = d2; }
            if (d3 < bd) { qx = sx3; qy = sy3; q_mode = m3; arc_cx = c2x; arc_cy = c2y; bd = d3; }
            if (d4 < bd) { qx = sx4; qy = sy4; q_mode = m4; }
            const bool past_in = (px > x_en + funnel) && (d1 <= d2) && (d1 <= d3) && (d1 <= d4);
            const bool past_out = (px < c2x - L_ex) && (d4 <= d1) && (d4 <= d2) && (d4 <= d3);
            active_c = (!past_in) && (!past_out);
        } else if (ptype < 5.5f) {
            const float cy5 = y0 + sgn * R_b;
            const float y_ret = y0 + 2.0f * sgn * R_b;
            const float ax_a = fminf(fmaxf(px, x_b), x_en + funnel), ay_a = y0;
            const float d2_a = (px - ax_a) * (px - ax_a) + (py - ay_a) * (py - ay_a);
            const int ma = (px > x_b && px < x_en + funnel) ? 1 : 0;

            const float alpha5 = atan2f(fmaxf(-(px - x_b), 0.0f), -sgn * (py - cy5));
            const float ax_b = x_b - R_b * sinf(alpha5), ay_b = cy5 - sgn * R_b * cosf(alpha5);
            const float d2_b = (px - ax_b) * (px - ax_b) + (py - ay_b) * (py - ay_b);
            const int mb = (-(px - x_b) > 0.0f) ? 3 : 0;

            const float ax_c = fminf(fmaxf(px, x_b), x_b + L_ex), ay_c = y_ret;
            const float d2_c = (px - ax_c) * (px - ax_c) + (py - ay_c) * (py - ay_c);
            const int mc = (px > x_b && px < x_b + L_ex) ? 1 : 0;

            qx = ax_a; qy = ay_a; q_mode = ma; float bd2 = d2_a;
            if (d2_b < bd2) { qx = ax_b; qy = ay_b; q_mode = mb; arc_cx = x_b; arc_cy = cy5; bd2 = d2_b; }
            if (d2_c < bd2) { qx = ax_c; qy = ay_c; q_mode = mc; }
            const bool past_in = (px > x_en + funnel) && (d2_a <= d2_b) && (d2_a <= d2_c);
            const bool past_out = (px > x_b + L_ex) && (d2_c <= d2_a) && (d2_c <= d2_b);
            active_c = (!past_in) && (!past_out);
            flare_active = in_fun && (sgn * (py - y0) < R_b);
            rf_used = flare_active ? r_flare : 0.0f;
        } else {
            const float phi = fminf(fmaxf(ang, 0.1f), 1.35f);
            const float dx_a = R_b * sinf(phi), dy_a = R_b * (1.0f - cosf(phi));
            const float sx1 = fminf(fmaxf(px, x_b), x_en + funnel), sy1 = y0;
            const float d1 = (px - sx1) * (px - sx1) + (py - sy1) * (py - sy1);
            const int m1 = (px > x_b && px < x_en + funnel) ? 1 : 0;

            const float c1x = x_b, c1y = y0 + sgn * R_b;
            const float a1_raw = atan2f(-(px - c1x), -sgn * (py - c1y));
            const float a1 = fminf(fmaxf(a1_raw, 0.0f), phi);
            const float sx2 = c1x - R_b * sinf(a1), sy2 = c1y - sgn * R_b * cosf(a1);
            const float d2 = (px - sx2) * (px - sx2) + (py - sy2) * (py - sy2);
            const int m2 = (a1_raw > 0.0f && a1_raw < phi) ? 3 : 0;

            const float c2x = x_b - 2.0f * dx_a, c2y = y0 + sgn * (2.0f * dy_a - R_b);
            const float a2_raw = atan2f(px - c2x, sgn * (py - c2y));
            const float a2 = fminf(fmaxf(a2_raw, -phi), phi);
            const float sx3 = c2x + R_b * sinf(a2), sy3 = c2y + sgn * R_b * cosf(a2);
            const float d3 = (px - sx3) * (px - sx3) + (py - sy3) * (py - sy3);
            const int m3 = (a2_raw > -phi && a2_raw < phi) ? 3 : 0;

            const float c3x = x_b - 4.0f * dx_a, c3y = y0 + sgn * R_b;
            const float a3_raw = atan2f(-(px - c3x), -sgn * (py - c3y));
            const float a3 = fminf(fmaxf(a3_raw, -phi), 0.0f);
            const float sx4 = c3x - R_b * sinf(a3), sy4 = c3y - sgn * R_b * cosf(a3);
            const float d4 = (px - sx4) * (px - sx4) + (py - sy4) * (py - sy4);
            const int m4 = (a3_raw > -phi && a3_raw < 0.0f) ? 3 : 0;

            const float sx5 = fminf(fmaxf(px, c3x - L_ex), c3x), sy5 = y0;
            const float d5 = (px - sx5) * (px - sx5) + (py - sy5) * (py - sy5);
            const int m5 = (px > c3x - L_ex && px < c3x) ? 1 : 0;

            qx = sx1; qy = sy1; q_mode = m1; float bd = d1;
            if (d2 < bd) { qx = sx2; qy = sy2; q_mode = m2; arc_cx = c1x; arc_cy = c1y; bd = d2; }
            if (d3 < bd) { qx = sx3; qy = sy3; q_mode = m3; arc_cx = c2x; arc_cy = c2y; bd = d3; }
            if (d4 < bd) { qx = sx4; qy = sy4; q_mode = m4; arc_cx = c3x; arc_cy = c3y; bd = d4; }
            if (d5 < bd) { qx = sx5; qy = sy5; q_mode = m5; }
            const bool past_in = (px > x_en + funnel) && (d1 <= d2) && (d1 <= d3) && (d1 <= d4) && (d1 <= d5);
            const bool past_out = (px < c3x - L_ex) && (d5 <= d1) && (d5 <= d2) && (d5 <= d3) && (d5 <= d4);
            active_c = (!past_in) && (!past_out);
        }

        if (active_c) {
            const float r_eff_raw = r_in + rf_used - node_radius;
            const float r_eff_c = fmaxf(r_eff_raw, 0.005f);
            const float dx = px - qx, dy = py - qy, dz = pz - z_c;
            const float dr = sqrtf(dx * dx + dy * dy + dz * dz + 1e-18f);
            const float pen = dr - r_eff_c;
            if (pen > 0.0f) {
                const float inv_dr = 1.0f / fmaxf(dr, 1e-8f);
                const float n_cyl[3] = {-dx * inv_dr, -dy * inv_dr, -dz * inv_dr};
                const float fn_one = ad_surface_raw_fn(vel, pen, n_cyl, k_w, c_wall);
                if (fn_one > 0.0f) {
                    float bar_pen = 0.0f;
                    float bar_n[3] = {0.0f, 0.0f, 0.0f};
                    accumulate_surface_contact_3d_bwd_f(
                        vel, pen, n_cyl, k_w, c_wall, 0.18f, h, imp_c,
                        lam_pt, u_pt, g_wall_env * h * fn_one,
                        bar_vel, bar_pen, bar_n, bar_lam_pt, bar_u_pt
                    );
                    const float dot_bn_n = bar_n[0] * n_cyl[0] + bar_n[1] * n_cyl[1] + bar_n[2] * n_cyl[2];
                    const float d_vec[3] = {dx, dy, dz};
                    float bar_d[3];
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        bar_d[c] = bar_pen * (d_vec[c] * inv_dr)
                                 + ((dr > 1e-8f) ? (-inv_dr * (bar_n[c] - dot_bn_n * n_cyl[c])) : 0.0f);
                    }
                    bar_pos[2] += bar_d[2];
                    if (q_mode == 0) {
                        bar_pos[0] += bar_d[0];
                        bar_pos[1] += bar_d[1];
                    } else if (q_mode == 1) {
                        bar_pos[1] += bar_d[1];
                    } else if (q_mode == 2) {
                        bar_pos[0] += bar_d[0];
                    } else {
                        const float rx = px - arc_cx, ry = py - arc_cy;
                        const float rho = sqrtf(rx * rx + ry * ry + 1e-18f);
                        if (rho > 1e-8f) {
                            const float ux = rx / rho, uy = ry / rho;
                            const float sq = bar_d[0] * ux + bar_d[1] * uy;
                            const float rfac = R_b / rho;
                            const float fac = 1.0f - rfac;
                            bar_pos[0] += fac * bar_d[0] + rfac * sq * ux;
                            bar_pos[1] += fac * bar_d[1] + rfac * sq * uy;
                        } else {
                            bar_pos[0] += bar_d[0];
                            bar_pos[1] += bar_d[1];
                        }
                    }
                    if (r_eff_raw > 0.005f) {
                        bar_node_radius += bar_pen;
                        if (flare_active) bar_pos[0] -= bar_pen * dr_flare_dpx;
                    }
                }
            }
        }
    } else if (ptype < 4.5f) {
        const float lx = px - x_b, ly = sgn * (py - y0);
        const float lx_en = x_en - x_b;
        const float hw_raw = r_in - node_radius;
        const float hw_core = fmaxf(hw_raw, 0.005f);
        const float hw = hw_core + r_flare;
        if (lx <= lx_en + funnel && ly <= L_ex && lx >= -hw_core - 0.15f && ly >= -hw_core - 0.15f) {
            const float cx_f = r_in + r_fil, cy_f = r_in + r_fil, R_cf = r_fil + node_radius;
            const float n_end[3] = {1.0f, 0.0f, 0.0f};
            const float n_out[3] = {0.0f, sgn, 0.0f};
            const float n_ew[3] = {0.0f, -sgn, 0.0f};
            const float n_xw[3] = {-1.0f, 0.0f, 0.0f};
            const float n_top[3] = {0.0f, 0.0f, -1.0f};

            float fn_tot = 0.0f;
            if (g_wall_env != 0.0f) {
                fn_tot += ad_surface_raw_fn(vel, -hw_core - lx, n_end, k_w, c_wall);
                fn_tot += ad_surface_raw_fn(vel, -hw - ly, n_out, k_w, c_wall);
                if (lx > cx_f) {
                    fn_tot += ad_surface_raw_fn(vel, ly - hw, n_ew, k_w, c_wall);
                } else if (ly > cy_f) {
                    fn_tot += ad_surface_raw_fn(vel, lx - hw_core, n_xw, k_w, c_wall);
                } else if (lx > r_in - node_radius - r_fil && ly > r_in - node_radius - r_fil) {
                    const float dfx = lx - cx_f, dfy = ly - cy_f;
                    const float d_f = sqrtf(dfx * dfx + dfy * dfy + 1e-18f);
                    const float inv_df = 1.0f / fmaxf(d_f, 1e-8f);
                    const float n_cf[3] = {dfx * inv_df, sgn * dfy * inv_df, 0.0f};
                    fn_tot += ad_surface_raw_fn(vel, R_cf - d_f, n_cf, k_w, c_wall);
                }
                fn_tot += ad_surface_raw_fn(vel, pz - (z_c - node_radius), n_top, k_w, c_wall);
            }
            const float bar_fn_face = g_wall_env * h * fn_tot;

            if (-hw_core - lx > 0.0f) {
                float bp = 0.0f, bn[3] = {0.0f, 0.0f, 0.0f};
                accumulate_surface_contact_3d_bwd_f(vel, -hw_core - lx, n_end, k_w, c_wall, 0.18f, h, imp_c, lam_pt, u_pt, bar_fn_face, bar_vel, bp, bn, bar_lam_pt, bar_u_pt);
                bar_pos[0] -= bp;
                if (hw_raw > 0.005f) bar_node_radius += bp;
            }
            if (-hw - ly > 0.0f) {
                float bp = 0.0f, bn[3] = {0.0f, 0.0f, 0.0f};
                accumulate_surface_contact_3d_bwd_f(vel, -hw - ly, n_out, k_w, c_wall, 0.18f, h, imp_c, lam_pt, u_pt, bar_fn_face, bar_vel, bp, bn, bar_lam_pt, bar_u_pt);
                bar_pos[1] -= sgn * bp;
                if (hw_raw > 0.005f) bar_node_radius += bp;
                if (in_fun) bar_pos[0] -= bp * dr_flare_dpx;
            }
            if (lx > cx_f) {
                if (ly - hw > 0.0f) {
                    float bp = 0.0f, bn[3] = {0.0f, 0.0f, 0.0f};
                    accumulate_surface_contact_3d_bwd_f(vel, ly - hw, n_ew, k_w, c_wall, 0.18f, h, imp_c, lam_pt, u_pt, bar_fn_face, bar_vel, bp, bn, bar_lam_pt, bar_u_pt);
                    bar_pos[1] += sgn * bp;
                    if (hw_raw > 0.005f) bar_node_radius += bp;
                    if (in_fun) bar_pos[0] -= bp * dr_flare_dpx;
                }
            } else if (ly > cy_f) {
                if (lx - hw_core > 0.0f) {
                    float bp = 0.0f, bn[3] = {0.0f, 0.0f, 0.0f};
                    accumulate_surface_contact_3d_bwd_f(vel, lx - hw_core, n_xw, k_w, c_wall, 0.18f, h, imp_c, lam_pt, u_pt, bar_fn_face, bar_vel, bp, bn, bar_lam_pt, bar_u_pt);
                    bar_pos[0] += bp;
                    if (hw_raw > 0.005f) bar_node_radius += bp;
                }
            } else if (lx > r_in - node_radius - r_fil && ly > r_in - node_radius - r_fil) {
                const float dfx = lx - cx_f, dfy = ly - cy_f;
                const float d_f = sqrtf(dfx * dfx + dfy * dfy + 1e-18f);
                if (R_cf - d_f > 0.0f) {
                    const float inv_df = 1.0f / fmaxf(d_f, 1e-8f);
                    const float nx = dfx * inv_df, ny = dfy * inv_df;
                    const float n_cf[3] = {nx, sgn * ny, 0.0f};
                    float bp = 0.0f, bn[3] = {0.0f, 0.0f, 0.0f};
                    accumulate_surface_contact_3d_bwd_f(vel, R_cf - d_f, n_cf, k_w, c_wall, 0.18f, h, imp_c, lam_pt, u_pt, bar_fn_face, bar_vel, bp, bn, bar_lam_pt, bar_u_pt);
                    bar_node_radius += bp;
                    const float bnx = bn[0], bny = sgn * bn[1];
                    const float du = bnx * nx + bny * ny;
                    const float bdfx = -bp * nx + ((d_f > 1e-8f) ? (inv_df * (bnx - du * nx)) : 0.0f);
                    const float bdfy = -bp * ny + ((d_f > 1e-8f) ? (inv_df * (bny - du * ny)) : 0.0f);
                    bar_pos[0] += bdfx;
                    bar_pos[1] += sgn * bdfy;
                }
            }
            const float pen_top = pz - (z_c - node_radius);
            if (pen_top > 0.0f) {
                float bp = 0.0f, bn[3] = {0.0f, 0.0f, 0.0f};
                accumulate_surface_contact_3d_bwd_f(vel, pen_top, n_top, k_w, c_wall, 0.18f, h, imp_c, lam_pt, u_pt, bar_fn_face, bar_vel, bp, bn, bar_lam_pt, bar_u_pt);
                bar_pos[2] += bp;
                bar_node_radius += bp;
            }
        }
    } else if (ptype < 6.5f) {
        const float L_tap = fmaxf(R_b, 0.10f);
        const float r_out = fmaxf(r_fil, 0.080f);
        const float x_end6 = x_b - L_tap - L_ex;
        if (px <= x_en + funnel && px >= x_end6) {
            float r_loc, dr_dx, d2r_dx2 = 0.0f;
            int reg6 = 0;
            if (px >= x_b) {
                r_loc = r_in + r_flare; dr_dx = 0.0f; reg6 = 0;
            } else if (px > x_b - L_tap) {
                const float u = (x_b - px) / L_tap;
                const float kpi = 3.14159265f / L_tap;
                r_loc = r_in + 0.5f * (r_out - r_in) * (1.0f - cosf(3.14159265f * u));
                dr_dx = -0.5f * (r_out - r_in) * kpi * sinf(3.14159265f * u);
                d2r_dx2 = 0.5f * (r_out - r_in) * (kpi * kpi) * cosf(3.14159265f * u);
                reg6 = 1;
            } else {
                r_loc = r_out; dr_dx = 0.0f; reg6 = 2;
            }
            const float dy6 = py - y0, dz6 = pz - z_c;
            const float rho6 = sqrtf(dy6 * dy6 + dz6 * dz6 + 1e-18f);
            const float r_eff_raw = r_loc - node_radius;
            const float r_eff6 = fmaxf(r_eff_raw, 0.005f);
            const float inv_sl = rsqrtf(1.0f + dr_dx * dr_dx);
            const float pen6 = (rho6 - r_eff6) * inv_sl;
            if (pen6 > 0.0f) {
                const float inv_rho6 = 1.0f / fmaxf(rho6, 1e-8f);
                const float uy = dy6 * inv_rho6, uz = dz6 * inv_rho6;
                const float n6[3] = {dr_dx * inv_sl, -uy * inv_sl, -uz * inv_sl};
                const float fn_one = ad_surface_raw_fn(vel, pen6, n6, k_w, c_wall);
                if (fn_one > 0.0f) {
                    float bp = 0.0f, bn[3] = {0.0f, 0.0f, 0.0f};
                    accumulate_surface_contact_3d_bwd_f(
                        vel, pen6, n6, k_w, c_wall, 0.18f, h, imp_c,
                        lam_pt, u_pt, g_wall_env * h * fn_one,
                        bar_vel, bp, bn, bar_lam_pt, bar_u_pt
                    );
                    const float bar_rho6 = bp * inv_sl;
                    const float bar_r_eff6 = -bp * inv_sl;
                    const float bar_inv_sl = bp * (rho6 - r_eff6) + bn[0] * dr_dx - bn[1] * uy - bn[2] * uz;
                    const float bar_dr_dx = bn[0] * inv_sl + bar_inv_sl * (-dr_dx * inv_sl * inv_sl * inv_sl);
                    const float buy = -bn[1] * inv_sl, buz = -bn[2] * inv_sl;
                    const float du = buy * uy + buz * uz;
                    bar_pos[1] += bar_rho6 * uy + ((rho6 > 1e-8f) ? (inv_rho6 * (buy - du * uy)) : 0.0f);
                    bar_pos[2] += bar_rho6 * uz + ((rho6 > 1e-8f) ? (inv_rho6 * (buz - du * uz)) : 0.0f);
                    float bar_r_loc = 0.0f;
                    if (r_eff_raw > 0.005f) {
                        bar_node_radius += -bar_r_eff6;
                        bar_r_loc = bar_r_eff6;
                    }
                    if (reg6 == 0) {
                        if (in_fun) bar_pos[0] += bar_r_loc * dr_flare_dpx;
                    } else if (reg6 == 1) {
                        bar_pos[0] += bar_r_loc * dr_dx + bar_dr_dx * d2r_dx2;
                    }
                }
            }
        }
    } else if (ptype < 7.5f) {
        const float lx = px - x_b, ly = sgn * (py - y0);
        const float lx_en = x_en - x_b;
        const float L_mid = fmaxf(R_b, 0.50f);
        const float ly_half = 0.5f * L_mid;
        const float hw_raw = r_in - node_radius;
        const float hw_core = fmaxf(hw_raw, 0.005f);
        const float hw = hw_core + r_flare;
        const float cx_f = r_in + r_fil, cy_f = r_in + r_fil, R_cf = r_fil + node_radius;
        const float n_xp[3] = {1.0f, 0.0f, 0.0f}, n_xm[3] = {-1.0f, 0.0f, 0.0f};
        const float n_yp[3] = {0.0f, sgn, 0.0f}, n_ym[3] = {0.0f, -sgn, 0.0f};
        const float n_top[3] = {0.0f, 0.0f, -1.0f};

        bool in_z = false;
        float fn_tot = 0.0f;
        if (ly <= ly_half) {
            if (lx <= lx_en + funnel && lx >= -hw_core - 0.15f && ly >= -hw_core - 0.15f) {
                in_z = true;
                if (g_wall_env != 0.0f) {
                    fn_tot += ad_surface_raw_fn(vel, -hw_core - lx, n_xp, k_w, c_wall);
                    fn_tot += ad_surface_raw_fn(vel, -hw - ly, n_yp, k_w, c_wall);
                    if (lx > cx_f) fn_tot += ad_surface_raw_fn(vel, ly - hw, n_ym, k_w, c_wall);
                    else if (ly > cy_f) fn_tot += ad_surface_raw_fn(vel, lx - hw_core, n_xm, k_w, c_wall);
                    else if (lx > r_in - node_radius - r_fil && ly > r_in - node_radius - r_fil) {
                        const float dfx = lx - cx_f, dfy = ly - cy_f;
                        const float d_f = sqrtf(dfx * dfx + dfy * dfy + 1e-18f);
                        const float id = 1.0f / fmaxf(d_f, 1e-8f);
                        const float n_cf[3] = {dfx * id, sgn * dfy * id, 0.0f};
                        fn_tot += ad_surface_raw_fn(vel, R_cf - d_f, n_cf, k_w, c_wall);
                    }
                    fn_tot += ad_surface_raw_fn(vel, pz - (z_c - node_radius), n_top, k_w, c_wall);
                }
            }
        } else {
            const float ux = -lx, uy = L_mid - ly;
            if (ux <= L_ex && ux >= -hw_core - 0.15f && uy >= -hw_core - 0.15f) {
                in_z = true;
                if (g_wall_env != 0.0f) {
                    fn_tot += ad_surface_raw_fn(vel, -hw_core - uy, n_ym, k_w, c_wall);
                    fn_tot += ad_surface_raw_fn(vel, -hw_core - ux, n_xm, k_w, c_wall);
                    if (uy > cy_f) fn_tot += ad_surface_raw_fn(vel, ux - hw_core, n_xp, k_w, c_wall);
                    else if (ux > cx_f) fn_tot += ad_surface_raw_fn(vel, uy - hw_core, n_yp, k_w, c_wall);
                    else if (ux > r_in - node_radius - r_fil && uy > r_in - node_radius - r_fil) {
                        const float dfu = ux - cx_f, dfv = uy - cy_f;
                        const float d_f = sqrtf(dfu * dfu + dfv * dfv + 1e-18f);
                        const float id = 1.0f / fmaxf(d_f, 1e-8f);
                        const float n_cf[3] = {-dfu * id, -sgn * dfv * id, 0.0f};
                        fn_tot += ad_surface_raw_fn(vel, R_cf - d_f, n_cf, k_w, c_wall);
                    }
                    fn_tot += ad_surface_raw_fn(vel, pz - (z_c - node_radius), n_top, k_w, c_wall);
                }
            }
        }
        if (in_z) {
            const float bar_fn_face = g_wall_env * h * fn_tot;
            if (ly <= ly_half) {
                if (-hw_core - lx > 0.0f) {
                    float bp = 0.0f, bn[3] = {0.0f, 0.0f, 0.0f};
                    accumulate_surface_contact_3d_bwd_f(vel, -hw_core - lx, n_xp, k_w, c_wall, 0.18f, h, imp_c, lam_pt, u_pt, bar_fn_face, bar_vel, bp, bn, bar_lam_pt, bar_u_pt);
                    bar_pos[0] -= bp;
                    if (hw_raw > 0.005f) bar_node_radius += bp;
                }
                if (-hw - ly > 0.0f) {
                    float bp = 0.0f, bn[3] = {0.0f, 0.0f, 0.0f};
                    accumulate_surface_contact_3d_bwd_f(vel, -hw - ly, n_yp, k_w, c_wall, 0.18f, h, imp_c, lam_pt, u_pt, bar_fn_face, bar_vel, bp, bn, bar_lam_pt, bar_u_pt);
                    bar_pos[1] -= sgn * bp;
                    if (hw_raw > 0.005f) bar_node_radius += bp;
                    if (in_fun) bar_pos[0] -= bp * dr_flare_dpx;
                }
                if (lx > cx_f) {
                    if (ly - hw > 0.0f) {
                        float bp = 0.0f, bn[3] = {0.0f, 0.0f, 0.0f};
                        accumulate_surface_contact_3d_bwd_f(vel, ly - hw, n_ym, k_w, c_wall, 0.18f, h, imp_c, lam_pt, u_pt, bar_fn_face, bar_vel, bp, bn, bar_lam_pt, bar_u_pt);
                        bar_pos[1] += sgn * bp;
                        if (hw_raw > 0.005f) bar_node_radius += bp;
                        if (in_fun) bar_pos[0] -= bp * dr_flare_dpx;
                    }
                } else if (ly > cy_f) {
                    if (lx - hw_core > 0.0f) {
                        float bp = 0.0f, bn[3] = {0.0f, 0.0f, 0.0f};
                        accumulate_surface_contact_3d_bwd_f(vel, lx - hw_core, n_xm, k_w, c_wall, 0.18f, h, imp_c, lam_pt, u_pt, bar_fn_face, bar_vel, bp, bn, bar_lam_pt, bar_u_pt);
                        bar_pos[0] += bp;
                        if (hw_raw > 0.005f) bar_node_radius += bp;
                    }
                } else if (lx > r_in - node_radius - r_fil && ly > r_in - node_radius - r_fil) {
                    const float dfx = lx - cx_f, dfy = ly - cy_f;
                    const float d_f = sqrtf(dfx * dfx + dfy * dfy + 1e-18f);
                    if (R_cf - d_f > 0.0f) {
                        const float id = 1.0f / fmaxf(d_f, 1e-8f);
                        const float nx = dfx * id, ny = dfy * id;
                        const float n_cf[3] = {nx, sgn * ny, 0.0f};
                        float bp = 0.0f, bn[3] = {0.0f, 0.0f, 0.0f};
                        accumulate_surface_contact_3d_bwd_f(vel, R_cf - d_f, n_cf, k_w, c_wall, 0.18f, h, imp_c, lam_pt, u_pt, bar_fn_face, bar_vel, bp, bn, bar_lam_pt, bar_u_pt);
                        bar_node_radius += bp;
                        const float bnx = bn[0], bny = sgn * bn[1];
                        const float du = bnx * nx + bny * ny;
                        bar_pos[0] += -bp * nx + ((d_f > 1e-8f) ? (id * (bnx - du * nx)) : 0.0f);
                        bar_pos[1] += sgn * (-bp * ny + ((d_f > 1e-8f) ? (id * (bny - du * ny)) : 0.0f));
                    }
                }
            } else {
                const float ux = -lx, uy = L_mid - ly;
                if (-hw_core - uy > 0.0f) {
                    float bp = 0.0f, bn[3] = {0.0f, 0.0f, 0.0f};
                    accumulate_surface_contact_3d_bwd_f(vel, -hw_core - uy, n_ym, k_w, c_wall, 0.18f, h, imp_c, lam_pt, u_pt, bar_fn_face, bar_vel, bp, bn, bar_lam_pt, bar_u_pt);
                    bar_pos[1] += sgn * bp;
                    if (hw_raw > 0.005f) bar_node_radius += bp;
                }
                if (-hw_core - ux > 0.0f) {
                    float bp = 0.0f, bn[3] = {0.0f, 0.0f, 0.0f};
                    accumulate_surface_contact_3d_bwd_f(vel, -hw_core - ux, n_xm, k_w, c_wall, 0.18f, h, imp_c, lam_pt, u_pt, bar_fn_face, bar_vel, bp, bn, bar_lam_pt, bar_u_pt);
                    bar_pos[0] += bp;
                    if (hw_raw > 0.005f) bar_node_radius += bp;
                }
                if (uy > cy_f) {
                    if (ux - hw_core > 0.0f) {
                        float bp = 0.0f, bn[3] = {0.0f, 0.0f, 0.0f};
                        accumulate_surface_contact_3d_bwd_f(vel, ux - hw_core, n_xp, k_w, c_wall, 0.18f, h, imp_c, lam_pt, u_pt, bar_fn_face, bar_vel, bp, bn, bar_lam_pt, bar_u_pt);
                        bar_pos[0] -= bp;
                        if (hw_raw > 0.005f) bar_node_radius += bp;
                    }
                } else if (ux > cx_f) {
                    if (uy - hw_core > 0.0f) {
                        float bp = 0.0f, bn[3] = {0.0f, 0.0f, 0.0f};
                        accumulate_surface_contact_3d_bwd_f(vel, uy - hw_core, n_yp, k_w, c_wall, 0.18f, h, imp_c, lam_pt, u_pt, bar_fn_face, bar_vel, bp, bn, bar_lam_pt, bar_u_pt);
                        bar_pos[1] -= sgn * bp;
                        if (hw_raw > 0.005f) bar_node_radius += bp;
                    }
                } else if (ux > r_in - node_radius - r_fil && uy > r_in - node_radius - r_fil) {
                    const float dfu = ux - cx_f, dfv = uy - cy_f;
                    const float d_f = sqrtf(dfu * dfu + dfv * dfv + 1e-18f);
                    if (R_cf - d_f > 0.0f) {
                        const float id = 1.0f / fmaxf(d_f, 1e-8f);
                        const float nu = dfu * id, nv = dfv * id;
                        const float n_cf[3] = {-nu, -sgn * nv, 0.0f};
                        float bp = 0.0f, bn[3] = {0.0f, 0.0f, 0.0f};
                        accumulate_surface_contact_3d_bwd_f(vel, R_cf - d_f, n_cf, k_w, c_wall, 0.18f, h, imp_c, lam_pt, u_pt, bar_fn_face, bar_vel, bp, bn, bar_lam_pt, bar_u_pt);
                        bar_node_radius += bp;
                        const float bnu = -bn[0], bnv = -sgn * bn[1];
                        const float du = bnu * nu + bnv * nv;
                        bar_pos[0] -= -bp * nu + ((d_f > 1e-8f) ? (id * (bnu - du * nu)) : 0.0f);
                        bar_pos[1] -= sgn * (-bp * nv + ((d_f > 1e-8f) ? (id * (bnv - du * nv)) : 0.0f));
                    }
                }
            }
            const float pen_top = pz - (z_c - node_radius);
            if (pen_top > 0.0f) {
                float bp = 0.0f, bn[3] = {0.0f, 0.0f, 0.0f};
                accumulate_surface_contact_3d_bwd_f(vel, pen_top, n_top, k_w, c_wall, 0.18f, h, imp_c, lam_pt, u_pt, bar_fn_face, bar_vel, bp, bn, bar_lam_pt, bar_u_pt);
                bar_pos[2] += bp;
                bar_node_radius += bp;
            }
        }
    }
}

__device__ __noinline__ void eval_wall_contact_fwd_f(
    const float xp[3],
    const float vp[3],
    const float wc[5],
    float alpha_W,
    float h,
    int imp_c,
    float f_pw[3],
    float k_pw[6],
    float& fn_w
) {
    fn_w = 0.0f;
    const float y_c = wc[0], x_en = wc[2], x_ex = wc[3], k_w = wc[4];
    const float y_al = fmaxf(wc[1] - 0.06176f * (alpha_W - 1.0f), 0.005f);
    if (k_w <= 0.0f || wc[1] >= 10.0f) return;
    const float px_w = xp[0];
    const bool in_fun = (px_w <= x_en + 0.08f) && (px_w > x_en);
    const bool in_cor = (px_w <= x_en) && (px_w >= x_ex);
    if (!in_fun && !in_cor) return;
    const float u_fun = fminf(fmaxf((x_en + 0.08f - px_w) / 0.08f, 0.0f), 1.0f);
    const float y_lim = in_fun ? (y_al + 0.055f * (1.0f - u_fun)) : y_al;
    const float lat_s = xp[1] - y_c;
    const float pen_w = fabsf(lat_s) - y_lim;
    if (pen_w <= 0.0f) return;
    const float sgn_w = (lat_s >= 0.0f) ? 1.0f : -1.0f;
    fn_w = fmaxf(k_w * pen_w + 18.0f * (vp[1] * sgn_w), 0.0f);
    if (fn_w <= 0.0f) return;
    const float th_vx = tanhf(vp[0] / 0.015f);
    f_pw[1] += -sgn_w * fn_w;
    f_pw[0] += -0.35f * fn_w * th_vx;
    if (imp_c) {
        f_pw[1] += 18.0f * vp[1];
        const float ct_wx = (0.35f * fn_w / 0.015f) * fmaxf(1.0f - th_vx * th_vx, 0.0f);
        f_pw[0] += ct_wx * vp[0];
        k_pw[0] += h * ct_wx;
        k_pw[2] += h * 18.0f + h * h * k_w;
    }
}

__device__ __noinline__ void eval_wall_contact_bwd_f(
    const float xp[3],
    const float vp[3],
    const float wc[5],
    float alpha_W,
    float h,
    int imp_c,
    const float lp[3],
    const float vnp[3],
    float g_wall_env,
    float bxp[3],
    float bvp[3],
    float& g_aW
) {
    const float y_c = wc[0], x_en = wc[2], x_ex = wc[3], k_w = wc[4];
    const float y_al_raw = wc[1] - 0.06176f * (alpha_W - 1.0f);
    const float y_al = fmaxf(y_al_raw, 0.005f);
    if (k_w <= 0.0f || wc[1] >= 10.0f) return;
    const float px_w = xp[0];
    const bool in_fun = (px_w <= x_en + 0.08f) && (px_w > x_en);
    const bool in_cor = (px_w <= x_en) && (px_w >= x_ex);
    if (!in_fun && !in_cor) return;
    const float u_fun = fminf(fmaxf((x_en + 0.08f - px_w) / 0.08f, 0.0f), 1.0f);
    const float y_lim = in_fun ? (y_al + 0.055f * (1.0f - u_fun)) : y_al;
    const float lat_s = xp[1] - y_c;
    const float pen_w = fabsf(lat_s) - y_lim;
    if (pen_w <= 0.0f) return;
    const float sgn_w = (lat_s >= 0.0f) ? 1.0f : -1.0f;
    const float fn_w = k_w * pen_w + 18.0f * (vp[1] * sgn_w);
    if (fn_w <= 0.0f) return;

    const float th_vx = tanhf(vp[0] / 0.015f);
    const float sech2 = fmaxf(1.0f - th_vx * th_vx, 0.0f);
    float bar_fn = g_wall_env * h * fn_w + h * (-sgn_w * lp[1] - 0.35f * th_vx * lp[0]);
    bvp[0] += h * (-0.35f * fn_w * sech2 / 0.015f) * lp[0];
    if (imp_c) {
        const float ct_wx = (0.35f * fn_w / 0.015f) * sech2;
        const float bar_ct = h * lp[0] * (vp[0] - vnp[0]);
        bvp[1] += h * 18.0f * lp[1];
        bvp[0] += h * ct_wx * lp[0];
        bar_fn += bar_ct * (0.35f / 0.015f) * sech2;
        bvp[0] += bar_ct * (0.35f * fn_w / (0.015f * 0.015f)) * (-2.0f * th_vx * sech2);
    }
    const float bar_pen = bar_fn * k_w;
    bvp[1] += bar_fn * (18.0f * sgn_w);
    bxp[1] += bar_pen * sgn_w;
    if (y_al_raw > 0.005f) g_aW += bar_pen * 0.06176f;
    if (in_fun) bxp[0] -= bar_pen * (0.055f / 0.08f);
}

__device__ __noinline__ void eval_strip_bow_contact_fwd_f(
    float xa_c, float yr_c, float bz_c,
    float alpha_b, float alpha_L,
    const float Pmid[3], const float Rmid[9],
    const float x0[7], const float x1[7],
    const float v0[6], const float v1[6],
    const float gg[5], const float pc[12],
    int flat_ground, int ground_contact, int has_pipe,
    float h,
    float rhs[12],
    float bow_k_c[6],
    float r0b_out[3],
    float r1b_out[3],
    float& acc_wall_energy
) {
    const float xa2 = xa_c * xa_c;
    const float xa3 = xa2 * xa_c;
    const float bz2 = bz_c * bz_c;
    const float bow_y_mid = c_rom_ad.bow_coef[0] + c_rom_ad.bow_coef[1] * xa_c + c_rom_ad.bow_coef[2] * xa2
                          + c_rom_ad.bow_coef[3] * xa3 + c_rom_ad.bow_coef[4] * yr_c + c_rom_ad.bow_coef[5] * bz2;
    const float qx = c_rom_ad.bow_q_coef[0] + c_rom_ad.bow_q_coef[1] * xa_c + c_rom_ad.bow_q_coef[2] * xa2
                   + c_rom_ad.bow_q_coef[3] * bz2;
    const float qy_avg = c_rom_ad.bow_q_coef[4] + c_rom_ad.bow_q_coef[5] * xa_c + c_rom_ad.bow_q_coef[6] * xa2
                       + c_rom_ad.bow_q_coef[7] * xa3 + c_rom_ad.bow_q_coef[8] * yr_c + c_rom_ad.bow_q_coef[9] * bz2;
    const float qy_diff = c_rom_ad.bow_q_coef[10] * yr_c + c_rom_ad.bow_q_coef[11] * bz_c
                        + c_rom_ad.bow_q_coef[12] * (xa_c * yr_c) + c_rom_ad.bow_q_coef[13] * (xa_c * bz_c);

    #pragma unroll 1
    for (int bp = 0; bp < 3; ++bp) {
        const float lx = ((bp == 0) ? (-qx) : ((bp == 2) ? qx : 0.0f)) * alpha_L;
        const float ly = ((bp == 1) ? bow_y_mid : ((bp == 0) ? (qy_avg - qy_diff) : (qy_avg + qy_diff))) * alpha_b;
        const float w0 = (bp == 0) ? 0.75f : ((bp == 1) ? 0.50f : 0.25f);
        const float w1 = 1.0f - w0;

        float p_bp[3] = {
            Pmid[0] + lx * Rmid[0] + ly * Rmid[1],
            Pmid[1] + lx * Rmid[3] + ly * Rmid[4],
            Pmid[2] + lx * Rmid[6] + ly * Rmid[7]
        };
        float r0p[3] = {p_bp[0] - x0[0], p_bp[1] - x0[1], p_bp[2] - x0[2]};
        float r1p[3] = {p_bp[0] - x1[0], p_bp[1] - x1[1], p_bp[2] - x1[2]};
        if (bp == 1) {
            r0b_out[0] = r0p[0]; r0b_out[1] = r0p[1]; r0b_out[2] = r0p[2];
            r1b_out[0] = r1p[0]; r1b_out[1] = r1p[1]; r1b_out[2] = r1p[2];
        }

        float up_g[3], clr_bp;
        if (flat_ground) {
            up_g[0] = 0.0f; up_g[1] = 0.0f; up_g[2] = 1.0f;
            clr_bp = p_bp[2];
        } else {
            float z_g = gg[0] * p_bp[0] + gg[1] * p_bp[1];
            float dz_dx = gg[0], dz_dy = gg[1];
            if (gg[2] != 0.0f) {
                float sx = sinf(gg[3] * p_bp[0]), cx = cosf(gg[3] * p_bp[0]);
                float sy = sinf(gg[4] * p_bp[1]), cy = cosf(gg[4] * p_bp[1]);
                z_g += gg[2] * sx * cy;
                dz_dx += gg[2] * gg[3] * cx * cy;
                dz_dy -= gg[2] * gg[4] * sx * sy;
            }
            float up_raw[3] = {-dz_dx, -dz_dy, 1.0f};
            unit3f(up_raw, up_g);
            clr_bp = (p_bp[2] - z_g) * up_g[2];
        }

        const bool need_g = (ground_contact != 0) && (clr_bp < 0.002f);
        if (need_g || has_pipe) {
            float w0r[3], w1r[3];
            cross3f(v0 + 3, r0p, w0r);
            cross3f(v1 + 3, r1p, w1r);
            float v_bp[3] = {
                w0 * (v0[0] + w0r[0]) + w1 * (v1[0] + w1r[0]),
                w0 * (v0[1] + w0r[1]) + w1 * (v1[1] + w1r[1]),
                w0 * (v0[2] + w0r[2]) + w1 * (v1[2] + w1r[2])
            };
            float f_bp[3] = {0.0f, 0.0f, 0.0f};
            float k_dummy[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            const int imp_bp = (bp == 1) ? 1 : 0;
            float* k_dst = (bp == 1) ? bow_k_c : k_dummy;
            float fn_g = 0.0f;
            if (need_g) {
                const float kg = (bp == 1) ? 1600.0f : 1000.0f;
                const float cg = (bp == 1) ? 6.0f : 3.5f;
                accumulate_surface_contact_3d_f(v_bp, 0.002f - clr_bp, up_g, kg, cg, 0.35f, h, imp_bp, f_bp, k_dst, fn_g);
            }
            if (has_pipe) {
                float fn_pipe_bp = 0.0f, lat_unused = 0.0f;
                const float k_sc_p = (bp == 1) ? 0.34f : 0.22f;
                const float c_w_p = (bp == 1) ? 6.8f : 4.4f;
                eval_pipe_contact_f(p_bp, v_bp, pc, 0.002f, h, imp_bp, k_sc_p, c_w_p, f_bp, k_dst, fn_pipe_bp, lat_unused);
                if (fn_pipe_bp > 0.0f) acc_wall_energy += 0.5f * h * fn_pipe_bp * fn_pipe_bp;
            }
            if (f_bp[0] != 0.0f || f_bp[1] != 0.0f || f_bp[2] != 0.0f) {
                float t0p[3], t1p[3];
                cross3f(r0p, f_bp, t0p);
                cross3f(r1p, f_bp, t1p);
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    rhs[0 + c] += w0 * h * f_bp[c];
                    rhs[3 + c] += w0 * h * t0p[c];
                    rhs[6 + c] += w1 * h * f_bp[c];
                    rhs[9 + c] += w1 * h * t1p[c];
                }
            }
        }
    }
}

__device__ __noinline__ void eval_strip_bow_contact_bwd_f(
    float xa_c, float yr_c, float bz_c,
    float alpha_b, float alpha_L,
    const float Pmid[3], const float Rmid[9],
    const float x0[7], const float x1[7],
    const float v0[6], const float v1[6],
    const float vn0[6], const float vn1[6],
    const float l0[6], const float l1[6],
    const float gg[5], const float pc[12],
    int flat_ground, int ground_contact, int has_pipe,
    float h, float g_wall_env,
    float bar_uc[6],
    float bar_Rmid[9],
    float bar_Pmid[3],
    float bx0[7], float bx1[7],
    float bv0[6], float bv1[6],
    float& g_ab, float& g_aL
) {
    const float xa2 = xa_c * xa_c;
    const float xa3 = xa2 * xa_c;
    const float bz2 = bz_c * bz_c;
    const float bow_y_mid = c_rom_ad.bow_coef[0] + c_rom_ad.bow_coef[1] * xa_c + c_rom_ad.bow_coef[2] * xa2
                          + c_rom_ad.bow_coef[3] * xa3 + c_rom_ad.bow_coef[4] * yr_c + c_rom_ad.bow_coef[5] * bz2;
    const float qx = c_rom_ad.bow_q_coef[0] + c_rom_ad.bow_q_coef[1] * xa_c + c_rom_ad.bow_q_coef[2] * xa2
                   + c_rom_ad.bow_q_coef[3] * bz2;
    const float qy_avg = c_rom_ad.bow_q_coef[4] + c_rom_ad.bow_q_coef[5] * xa_c + c_rom_ad.bow_q_coef[6] * xa2
                       + c_rom_ad.bow_q_coef[7] * xa3 + c_rom_ad.bow_q_coef[8] * yr_c + c_rom_ad.bow_q_coef[9] * bz2;
    const float qy_diff = c_rom_ad.bow_q_coef[10] * yr_c + c_rom_ad.bow_q_coef[11] * bz_c
                        + c_rom_ad.bow_q_coef[12] * (xa_c * yr_c) + c_rom_ad.bow_q_coef[13] * (xa_c * bz_c);

    float bar_bow_y_mid = 0.0f;
    float bar_qx = 0.0f;
    float bar_qy_avg = 0.0f;
    float bar_qy_diff = 0.0f;

    #pragma unroll 1
    for (int bp = 0; bp < 3; ++bp) {
        const float lx_base = (bp == 0) ? (-qx) : ((bp == 2) ? qx : 0.0f);
        const float ly_base = (bp == 1) ? bow_y_mid : ((bp == 0) ? (qy_avg - qy_diff) : (qy_avg + qy_diff));
        const float lx = lx_base * alpha_L;
        const float ly = ly_base * alpha_b;
        const float w0 = (bp == 0) ? 0.75f : ((bp == 1) ? 0.50f : 0.25f);
        const float w1 = 1.0f - w0;

        float p_bp[3] = {
            Pmid[0] + lx * Rmid[0] + ly * Rmid[1],
            Pmid[1] + lx * Rmid[3] + ly * Rmid[4],
            Pmid[2] + lx * Rmid[6] + ly * Rmid[7]
        };
        float r0p[3] = {p_bp[0] - x0[0], p_bp[1] - x0[1], p_bp[2] - x0[2]};
        float r1p[3] = {p_bp[0] - x1[0], p_bp[1] - x1[1], p_bp[2] - x1[2]};

        float up_g[3], up_raw[3] = {0.0f, 0.0f, 1.0f}, clr_bp;
        float z_g = 0.0f, dz_dx = 0.0f, dz_dy = 0.0f;
        float d2z_dx2 = 0.0f, d2z_dxdy = 0.0f, d2z_dy2 = 0.0f;
        if (flat_ground) {
            up_g[0] = 0.0f; up_g[1] = 0.0f; up_g[2] = 1.0f;
            clr_bp = p_bp[2];
        } else {
            z_g = gg[0] * p_bp[0] + gg[1] * p_bp[1];
            dz_dx = gg[0]; dz_dy = gg[1];
            if (gg[2] != 0.0f) {
                float sx = sinf(gg[3] * p_bp[0]), cx = cosf(gg[3] * p_bp[0]);
                float sy = sinf(gg[4] * p_bp[1]), cy = cosf(gg[4] * p_bp[1]);
                z_g += gg[2] * sx * cy;
                dz_dx += gg[2] * gg[3] * cx * cy;
                dz_dy -= gg[2] * gg[4] * sx * sy;
                d2z_dx2 = -gg[2] * gg[3] * gg[3] * sx * cy;
                d2z_dxdy = -gg[2] * gg[3] * gg[4] * cx * sy;
                d2z_dy2 = -gg[2] * gg[4] * gg[4] * sx * cy;
            }
            up_raw[0] = -dz_dx; up_raw[1] = -dz_dy; up_raw[2] = 1.0f;
            unit3f(up_raw, up_g);
            clr_bp = (p_bp[2] - z_g) * up_g[2];
        }

        const bool need_g = (ground_contact != 0) && (clr_bp < 0.002f);
        if (!need_g && !has_pipe) continue;

        float w0r[3], w1r[3], l0r[3], l1r[3], u0r[3], u1r[3];
        cross3f(v0 + 3, r0p, w0r); cross3f(v1 + 3, r1p, w1r);
        cross3f(l0 + 3, r0p, l0r); cross3f(l1 + 3, r1p, l1r);
        cross3f(vn0 + 3, r0p, u0r); cross3f(vn1 + 3, r1p, u1r);

        float v_bp[3], lam_bp[3], u_bp[3];
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            v_bp[c] = w0 * (v0[c] + w0r[c]) + w1 * (v1[c] + w1r[c]);
            lam_bp[c] = w0 * (l0[c] + l0r[c]) + w1 * (l1[c] + l1r[c]);
            u_bp[c] = w0 * (vn0[c] + u0r[c]) + w1 * (vn1[c] + u1r[c]);
        }

        const int imp_bp = (bp == 1) ? 1 : 0;
        float bar_p_bp[3] = {0.0f, 0.0f, 0.0f};
        float bar_v_bp[3] = {0.0f, 0.0f, 0.0f};
        float bar_lam_bp[3] = {0.0f, 0.0f, 0.0f};
        float bar_u_bp[3] = {0.0f, 0.0f, 0.0f};

        if (need_g) {
            const float kg = (bp == 1) ? 1600.0f : 1000.0f;
            const float cg = (bp == 1) ? 6.0f : 3.5f;
            float bar_pen_g = 0.0f;
            float bar_up_g[3] = {0.0f, 0.0f, 0.0f};
            accumulate_surface_contact_3d_bwd_f(
                v_bp, 0.002f - clr_bp, up_g, kg, cg, 0.35f, h, imp_bp,
                lam_bp, u_bp, 0.0f,
                bar_v_bp, bar_pen_g, bar_up_g, bar_lam_bp, bar_u_bp
            );
            if (flat_ground) {
                bar_p_bp[2] -= bar_pen_g;
            } else {
                const float bar_clr = -bar_pen_g;
                bar_p_bp[2] += bar_clr * up_g[2];
                const float bar_zg = -bar_clr * up_g[2];
                bar_up_g[2] += bar_clr * (p_bp[2] - z_g);
                float bar_up_raw[3] = {0.0f, 0.0f, 0.0f};
                unit3f_bwd(up_raw, up_g, bar_up_g, bar_up_raw);
                const float bar_dz_dx = -bar_up_raw[0];
                const float bar_dz_dy = -bar_up_raw[1];
                bar_p_bp[0] += bar_zg * dz_dx + bar_dz_dx * d2z_dx2 + bar_dz_dy * d2z_dxdy;
                bar_p_bp[1] += bar_zg * dz_dy + bar_dz_dx * d2z_dxdy + bar_dz_dy * d2z_dy2;
            }
        }
        if (has_pipe) {
            const float k_sc_p = (bp == 1) ? 0.34f : 0.22f;
            const float c_w_p = (bp == 1) ? 6.8f : 4.4f;
            float dummy_nr = 0.0f;
            eval_pipe_contact_bwd_f(
                p_bp, v_bp, pc, 0.002f, h, imp_bp, k_sc_p, c_w_p,
                lam_bp, u_bp, g_wall_env,
                bar_p_bp, bar_v_bp, bar_lam_bp, bar_u_bp, dummy_nr
            );
        }

        // Skip kinematics pullback if this bow point had no active contact
        if (bar_p_bp[0] == 0.0f && bar_p_bp[1] == 0.0f && bar_p_bp[2] == 0.0f &&
            bar_v_bp[0] == 0.0f && bar_v_bp[1] == 0.0f && bar_v_bp[2] == 0.0f &&
            bar_lam_bp[0] == 0.0f && bar_lam_bp[1] == 0.0f && bar_lam_bp[2] == 0.0f &&
            bar_u_bp[0] == 0.0f && bar_u_bp[1] == 0.0f && bar_u_bp[2] == 0.0f) {
            continue;
        }

        // Pull back v_bp, lam_bp, u_bp -> (bv0, bv1, r0p, r1p)
        float bar_r0p[3] = {0.0f, 0.0f, 0.0f};
        float bar_r1p[3] = {0.0f, 0.0f, 0.0f};
        float w0_bv[3] = {w0 * bar_v_bp[0], w0 * bar_v_bp[1], w0 * bar_v_bp[2]};
        float w1_bv[3] = {w1 * bar_v_bp[0], w1 * bar_v_bp[1], w1 * bar_v_bp[2]};
        #pragma unroll
        for (int c = 0; c < 3; ++c) { bv0[c] += w0_bv[c]; bv1[c] += w1_bv[c]; }
        cross3f_bwd(v0 + 3, r0p, w0_bv, bv0 + 3, bar_r0p);
        cross3f_bwd(v1 + 3, r1p, w1_bv, bv1 + 3, bar_r1p);

        float w0_bl[3] = {w0 * bar_lam_bp[0], w0 * bar_lam_bp[1], w0 * bar_lam_bp[2]};
        float w1_bl[3] = {w1 * bar_lam_bp[0], w1 * bar_lam_bp[1], w1 * bar_lam_bp[2]};
        float dummy_l[3] = {0.0f, 0.0f, 0.0f};
        cross3f_bwd(l0 + 3, r0p, w0_bl, dummy_l, bar_r0p);
        cross3f_bwd(l1 + 3, r1p, w1_bl, dummy_l, bar_r1p);

        if (imp_bp == 1) {
            float w0_bu[3] = {w0 * bar_u_bp[0], w0 * bar_u_bp[1], w0 * bar_u_bp[2]};
            float w1_bu[3] = {w1 * bar_u_bp[0], w1 * bar_u_bp[1], w1 * bar_u_bp[2]};
            cross3f_bwd(vn0 + 3, r0p, w0_bu, dummy_l, bar_r0p);
            cross3f_bwd(vn1 + 3, r1p, w1_bu, dummy_l, bar_r1p);
        }

        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            bar_p_bp[c] += bar_r0p[c] + bar_r1p[c];
            bx0[c] -= bar_r0p[c];
            bx1[c] -= bar_r1p[c];
            bar_Pmid[c] += bar_p_bp[c];
        }

        // p_bp = Pmid + lx * Rmid[:,0] + ly * Rmid[:,1]
        const float bar_lx = bar_p_bp[0] * Rmid[0] + bar_p_bp[1] * Rmid[3] + bar_p_bp[2] * Rmid[6];
        const float bar_ly = bar_p_bp[0] * Rmid[1] + bar_p_bp[1] * Rmid[4] + bar_p_bp[2] * Rmid[7];
        bar_Rmid[0] += lx * bar_p_bp[0]; bar_Rmid[3] += lx * bar_p_bp[1]; bar_Rmid[6] += lx * bar_p_bp[2];
        bar_Rmid[1] += ly * bar_p_bp[0]; bar_Rmid[4] += ly * bar_p_bp[1]; bar_Rmid[7] += ly * bar_p_bp[2];

        g_aL += bar_lx * lx_base;
        g_ab += bar_ly * ly_base;
        const float bar_lx_base = bar_lx * alpha_L;
        const float bar_ly_base = bar_ly * alpha_b;
        if (bp == 0) {
            bar_qx -= bar_lx_base;
            bar_qy_avg += bar_ly_base;
            bar_qy_diff -= bar_ly_base;
        } else if (bp == 1) {
            bar_bow_y_mid += bar_ly_base;
        } else {
            bar_qx += bar_lx_base;
            bar_qy_avg += bar_ly_base;
            bar_qy_diff += bar_ly_base;
        }
    }

    // Pull back bow_y_mid, qx, qy_avg, qy_diff -> bar_uc[0]=xa_c, bar_uc[1]=yr_c, bar_uc[5]=bz_c
    if (bar_bow_y_mid != 0.0f) {
        bar_uc[0] += bar_bow_y_mid * (c_rom_ad.bow_coef[1] + 2.0f * c_rom_ad.bow_coef[2] * xa_c + 3.0f * c_rom_ad.bow_coef[3] * xa2);
        bar_uc[1] += bar_bow_y_mid * c_rom_ad.bow_coef[4];
        bar_uc[5] += bar_bow_y_mid * (2.0f * c_rom_ad.bow_coef[5] * bz_c);
    }
    if (bar_qx != 0.0f) {
        bar_uc[0] += bar_qx * (c_rom_ad.bow_q_coef[1] + 2.0f * c_rom_ad.bow_q_coef[2] * xa_c);
        bar_uc[5] += bar_qx * (2.0f * c_rom_ad.bow_q_coef[3] * bz_c);
    }
    if (bar_qy_avg != 0.0f) {
        bar_uc[0] += bar_qy_avg * (c_rom_ad.bow_q_coef[5] + 2.0f * c_rom_ad.bow_q_coef[6] * xa_c + 3.0f * c_rom_ad.bow_q_coef[7] * xa2);
        bar_uc[1] += bar_qy_avg * c_rom_ad.bow_q_coef[8];
        bar_uc[5] += bar_qy_avg * (2.0f * c_rom_ad.bow_q_coef[9] * bz_c);
    }
    if (bar_qy_diff != 0.0f) {
        bar_uc[0] += bar_qy_diff * (c_rom_ad.bow_q_coef[12] * yr_c + c_rom_ad.bow_q_coef[13] * bz_c);
        bar_uc[1] += bar_qy_diff * (c_rom_ad.bow_q_coef[10] + c_rom_ad.bow_q_coef[12] * xa_c);
        bar_uc[5] += bar_qy_diff * (c_rom_ad.bow_q_coef[11] + c_rom_ad.bow_q_coef[13] * xa_c);
    }
}

// ---------------------------------------------------------------------------
// Forward Kernel: Multi-Step SoA Rollout with Compact Per-Substep Tape
// ---------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(AD_THREADS, 3) rom_hyper_adjoint_fwd_kernel(
    int B,
    int64_t S,
    int T_ctrl,
    int substeps_per_ctrl,
    float h,
    int ground_contact,
    float stop_gap,
    int crank_mode,
    float horn_r,
    float guide_d,
    float k_ten,
    float c_ten,
    int contact_model_id,
    int implicit_contact,
    float ground_kn,
    float ground_cn,
    float ground_hc_alpha,
    float ground_soil_exp,
    float ground_rut_relax_m,
    float wheel_pivot_mu,
    float rayleigh_alpha,
    float wheel_mass_kg,
    float L_rest,
    int flat_ground,
    int strip_node_contact,
    float m_strip_lumped,
    // Initial Markov state (AoS PyTorch tensors)
    const float* __restrict__ x0_in,       // [B, 10, 7]
    const float* __restrict__ v0_in,       // [B, 10, 6]
    const float* __restrict__ sv0_in,      // [B, 10]
    const float* __restrict__ ten0_in,     // [B, 20]
    const float* __restrict__ sp0_in,      // [B, 20]
    const float* __restrict__ mem0_in,     // [B, 20, 3]
    const float* __restrict__ rplay0_in,   // [B, 20]
    const float* __restrict__ sink0_in,    // [B, 20]
    // Controls & differentiable params (AoS PyTorch tensors)
    const float* __restrict__ servo_des,   // [B, T_ctrl, 10]
    const float* __restrict__ yaw_des,     // [B, T_ctrl, 4]
    const float* __restrict__ diff_params, // [B, 10]
    // Static per-env params SoA [AD_PARAM_FLOATS, S]
    const float* __restrict__ pr,
    // Tape buffers (SoA coalesced)
    float* __restrict__ tape_state,        // [(N_sub + 1), AD_STATE_FLOATS, S]
    float* __restrict__ tape_chol,         // [N_sub, 450, S]
    float* __restrict__ scratch,           // [48, S]
    // Output control-step trajectories & terminal auxiliary states (AoS)
    float* __restrict__ out_x_traj,        // [B, T_ctrl, 10, 7]
    float* __restrict__ out_v_traj,        // [B, T_ctrl, 10, 6]
    float* __restrict__ out_sv_traj,       // [B, T_ctrl, 10]
    float* __restrict__ out_ten_end,       // [B, 20]
    float* __restrict__ out_sp_end,        // [B, 20]
    float* __restrict__ out_mem_end,       // [B, 20, 3]
    float* __restrict__ out_rplay_end,     // [B, 20]
    float* __restrict__ out_sink_end,      // [B, 20]
    float* __restrict__ out_work,          // [B] or nullptr
    float* __restrict__ out_wall_energy,   // [B] or nullptr
    int32_t* __restrict__ out_failed       // [B]
) {
    __shared__ float smem_S[78][AD_THREADS];
    const int tid = threadIdx.x;
    const int b = blockIdx.x * AD_THREADS + tid;
    if (b >= B) return;

    const int64_t state_slice = (int64_t)AD_STATE_FLOATS * S;
    const int64_t chol_slice = (int64_t)450 * S;

    auto LP = [&](int off) -> float { return pr[(int64_t)off * S + b]; };

    // Load differentiable per-env physical & morphology parameters (10D)
    const float wheel_mu = fmaxf(diff_params[(int64_t)b * DP_COUNT + DP_WMU], 1e-4f);
    const float stiff_scale = fmaxf(diff_params[(int64_t)b * DP_COUNT + DP_STIFF], 1e-4f);
    const float env_clutch_drag = fmaxf(diff_params[(int64_t)b * DP_COUNT + DP_CLUTCH], 0.0f);
    const float mass_scale = fmaxf(diff_params[(int64_t)b * DP_COUNT + DP_MASS], 1e-4f);
    const float yaw_kp = diff_params[(int64_t)b * DP_COUNT + DP_YKP];
    const float yaw_kd = diff_params[(int64_t)b * DP_COUNT + DP_YKD];
    const float alpha_t = fmaxf(diff_params[(int64_t)b * DP_COUNT + DP_ATHICK], 1e-3f);
    const float alpha_b = fmaxf(diff_params[(int64_t)b * DP_COUNT + DP_ABOW], 1e-3f);
    const float alpha_L = fmaxf(diff_params[(int64_t)b * DP_COUNT + DP_ALEN], 1e-3f);
    const float alpha_W = fmaxf(diff_params[(int64_t)b * DP_COUNT + DP_AWHEEL], 1e-3f);

    // Derived morphology physical couplings (guaranteed bit-exact identity at alpha = (1,1,1,1) in legacy mode)
    const bool mf_on = (c_mf_ad.enabled_f > 0.5f);
    const bool crank_work = (c_mf_ad.crank_work_mode > 0.5f);
    const float da[3] = {
        alpha_t - c_mf_ad.alpha0[0],
        alpha_b - c_mf_ad.alpha0[1],
        alpha_L - c_mf_ad.alpha0[2]
    };
    const float k_arch = 1.0f / (1.0f + 0.65f * (alpha_b * alpha_b - 1.0f));
    const float inv_aL = 1.0f / alpha_L;
    const float morph_stiff = mf_on ? 1.0f : ((alpha_t * alpha_t * alpha_t) * (inv_aL * inv_aL * inv_aL) * k_arch);
    const float eff_stiff = stiff_scale * morph_stiff;
    const float L_rest_eff = L_rest * alpha_L;
    const float bow_sc_eff = mf_on ? (alpha_b * c_mf_ad.bow_inv_ab0) : alpha_b;
    const float r_plate_floor = mf_on ? c_mf_ad.r_plate_min : 0.030f;
    const float r_plate_eff = fmaxf(0.074f + 0.06176f * (alpha_W - 1.0f), r_plate_floor);
    const float sm_ratio_eff = mf_on
        ? (c_mf_ad.sm_ratio0 + da[0] * c_mf_ad.d_sm_ratio[0] + da[1] * c_mf_ad.d_sm_ratio[1] + da[2] * c_mf_ad.d_sm_ratio[2])
        : (alpha_t * alpha_L);
    const float m_strip_delta = m_strip_lumped * (sm_ratio_eff - 1.0f);
    const float dI_w = mf_on
        ? (2.0f * wheel_mass_kg * (c_mf_ad.wheel_y0_m * c_mf_ad.wheel_y0_m) * (alpha_W * alpha_W - 1.0f))
        : 0.0f;

    // Load static per-env parameters
    const float yaw_tlim = LP(AD_PO_YTLIM);
    const float yaw_slim = LP(AD_PO_YSLIM);
    const float sv_tlim = LP(AD_PO_SVTLIM);
    const float sv_slim = LP(AD_PO_SVSLIM);
    const float beta = LP(AD_PO_BETA);

    const float env_roll = LP(AD_PO_TERR + 0);
    const float env_hc_k = LP(AD_PO_TERR + 1);
    const float env_unload_r = LP(AD_PO_TERR + 2);
    const float env_rut_lat_k = LP(AD_PO_TERR + 3);
    const float env_mu_lat_r = LP(AD_PO_TERR + 4);

    const float env_backlash = LP(AD_PO_DYN + 0);
    const float env_static_mu_r = LP(AD_PO_DYN + 1);
    const float env_patch_r = LP(AD_PO_DYN + 2);
    const float cap_mt = fminf(fmaxf(LP(AD_PO_DYN + 3), 0.0f), 0.6f);
    const float env_slack = LP(AD_PO_DYN + 4);
    const float yaw_sf = fmaxf(LP(AD_PO_DYN + 5), 0.0f);
    const float sv_db = fmaxf(LP(AD_PO_DYN + 6), 0.0f);
    const float ten_rest_base = 0.101f * alpha_L + env_slack;

    float gg[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (!flat_ground) {
        #pragma unroll
        for (int i = 0; i < 5; ++i) gg[i] = LP(AD_PO_GGEOM + i);
    }
    float pc[12];
    #pragma unroll
    for (int i = 0; i < 12; ++i) pc[i] = LP(AD_PO_PIPE + i);
    const int has_pipe = ((pc[0] > 0.5f) && (pc[10] > 0.0f)) ? 1 : 0;
    float wc[5];
    #pragma unroll
    for (int i = 0; i < 5; ++i) wc[i] = LP(AD_PO_WALL + i);
    const int has_wall = ((!has_pipe) && (wc[4] > 0.0f) && (wc[1] < 10.0f)) ? 1 : 0;
    const int do_strip_bow = (strip_node_contact || has_pipe) ? 1 : 0;

    float acc_work = 0.0f;
    float acc_wall_energy = 0.0f;

    // Write initial state into tape slice 0
    float* st0 = tape_state;
    for (int i = 0; i < 70; ++i) st0[(int64_t)(AD_SO_X + i) * S + b] = x0_in[(int64_t)b * 70 + i];
    for (int i = 0; i < 60; ++i) st0[(int64_t)(AD_SO_V + i) * S + b] = v0_in[(int64_t)b * 60 + i];
    for (int i = 0; i < 10; ++i) st0[(int64_t)(AD_SO_SV + i) * S + b] = sv0_in[(int64_t)b * 10 + i];
    for (int i = 0; i < 20; ++i) {
        st0[(int64_t)(AD_SO_TEN + i) * S + b] = ten0_in[(int64_t)b * 20 + i];
        st0[(int64_t)(AD_SO_SPIN + i) * S + b] = sp0_in[(int64_t)b * 20 + i];
        st0[(int64_t)(AD_SO_RPLAY + i) * S + b] = rplay0_in[(int64_t)b * 20 + i];
        st0[(int64_t)(AD_SO_SINK + i) * S + b] = sink0_in[(int64_t)b * 20 + i];
    }
    for (int i = 0; i < 60; ++i) st0[(int64_t)(AD_SO_MEM + i) * S + b] = mem0_in[(int64_t)b * 60 + i];

    // Hoisted wheel & tendon physical constants
    const float wrad = 0.018f;
    const float winertia = 0.5f * wheel_mass_kg * wrad * wrad;
    const float wstiff = 2000.0f, wdamp = 8.0f, wvisc = 2e-6f;
    const float wgain = wstiff * h + wdamp;
    const float inv_dt_I = winertia / h;
    const float denom_coup = inv_dt_I + wrad * wrad * wgain + wvisc;
    const float denom_sat = inv_dt_I + wvisc;
    const float coast_decay = fmaxf(0.0f, 1.0f - h * wvisc / winertia);
    const float exp_cap = expf(cap_mt);
    const float c_eff = c_ten + 12.0f * cap_mt;
    const float takeup_off = guide_d - horn_r;
    const float inv_h = 1.0f / h;
    const float alpha_wrap = acosf(fminf(horn_r / fmaxf(guide_d, 1e-7f), 1.0f));
    const float tbase_wrap = sqrtf(fmaxf(guide_d * guide_d - horn_r * horn_r, 0.0f));

    bool env_failed = false;
    int sub_idx = 0;

    for (int tc = 0; tc < T_ctrl; ++tc) {
        float sv_tgt[10], yw_tgt[4];
        #pragma unroll
        for (int i = 0; i < 10; ++i) sv_tgt[i] = servo_des[((int64_t)b * T_ctrl + tc) * 10 + i];
        #pragma unroll
        for (int i = 0; i < 4; ++i) yw_tgt[i] = yaw_des[((int64_t)b * T_ctrl + tc) * 4 + i];

        for (int sub = 0; sub < substeps_per_ctrl; ++sub, ++sub_idx) {
            const float* st_in = tape_state + (int64_t)sub_idx * state_slice;
            float* st_out = tape_state + (int64_t)(sub_idx + 1) * state_slice;
            float* chol_out = tape_chol + (int64_t)sub_idx * chol_slice;

            auto LD = [&](int off) -> float { return st_in[(int64_t)off * S + b]; };
            auto ST = [&](int off, float val) { st_out[(int64_t)off * S + b] = val; };

            // 1. Inter-segment 4 yaw joints (plates 1..8)
            for (int j = 0; j < 4; ++j) {
                const int pa = 2 * j + 1;
                const int pb = 2 * j + 2;
                float xa[7], xbp[7], va[6], vbp[6], Rpa[9], Rpb[9];
                #pragma unroll
                for (int i = 0; i < 7; ++i) {
                    xa[i] = LD(AD_SO_X + pa * 7 + i);
                    xbp[i] = LD(AD_SO_X + pb * 7 + i);
                }
                #pragma unroll
                for (int i = 0; i < 6; ++i) {
                    va[i] = LD(AD_SO_V + pa * 6 + i);
                    vbp[i] = LD(AD_SO_V + pb * 6 + i);
                }
                qmatf(xa + 3, Rpa);
                qmatf(xbp + 3, Rpb);

                float arm[3]; qrotf(xa + 3, c_rom_ad.conn_arm, arm);
                float sep[3] = {xbp[0] - xa[0], xbp[1] - xa[1], xbp[2] - xa[2]};
                float err[3] = {sep[0] - arm[0], sep[1] - arm[1], sep[2] - arm[2]};
                float cr[3]; cross3f(va + 3, sep, cr);
                float relv[3] = {vbp[0] - va[0] - cr[0], vbp[1] - va[1] - cr[1], vbp[2] - va[2] - cr[2]};
                float frc[3] = {
                    -10000.0f * err[0] - 10.0f * relv[0],
                    -10000.0f * err[1] - 10.0f * relv[1],
                    -10000.0f * err[2] - 10.0f * relv[2]
                };
                float tf[3]; cross3f(sep, frc, tf);

                float r00 = Rpa[0] * Rpb[0] + Rpa[3] * Rpb[3] + Rpa[6] * Rpb[6];
                float r10 = Rpa[1] * Rpb[0] + Rpa[4] * Rpb[3] + Rpa[7] * Rpb[6];
                float yaw_cur = atan2f(r10, r00);
                float axis[3] = {Rpa[2], Rpa[5], Rpa[8]};
                float axis_b[3] = {Rpb[2], Rpb[5], Rpb[8]};
                float omega[3] = {vbp[3] - va[3], vbp[4] - va[4], vbp[5] - va[5]};
                float rate = dot3f(omega, axis);

                float raw_yt = yaw_kp * (yw_tgt[j] - yaw_cur) - yaw_kd * rate;
                float sgn_yt = (raw_yt > 0.0f) ? 1.0f : ((raw_yt < 0.0f) ? -1.0f : 0.0f);
                float yt = fminf(fmaxf(sgn_yt * fmaxf(fabsf(raw_yt) - yaw_sf, 0.0f), -yaw_tlim), yaw_tlim);
                if (yaw_slim > 0.0f && yt * rate > 0.0f) {
                    float cap = yaw_tlim * fminf(fmaxf(1.0f - fabsf(rate) / yaw_slim, 0.0f), 1.0f);
                    yt = fminf(fmaxf(yt, -cap), cap);
                }
                if (crank_work) {
                    float dw_y = yt * (rate * h);
                    acc_work += (dw_y * dw_y) / (sqrtf(dw_y * dw_y + 1e-12f) + 1e-6f);
                }

                float align_c[3]; cross3f(axis_b, axis, align_c);
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    float tq = yt * axis[c] + 20.0f * align_c[c] - 0.1f * (omega[c] - axis[c] * rate);
                    scratch[(int64_t)((pa - 1) * 6 + c) * S + b] = -frc[c];
                    scratch[(int64_t)((pa - 1) * 6 + 3 + c) * S + b] = -(tf[c] + tq);
                    scratch[(int64_t)((pb - 1) * 6 + c) * S + b] = frc[c];
                    scratch[(int64_t)((pb - 1) * 6 + 3 + c) * S + b] = tq;
                }
            }

            // 2. Per-segment fused loop (s = 0..4)
            for (int s = 0; s < 5; ++s) {
                const int p0 = 2 * s;
                const int p1 = 2 * s + 1;

                float x0[7], x1[7], v0[6], v1[6], R0[9], R1[9];
                #pragma unroll
                for (int i = 0; i < 7; ++i) {
                    x0[i] = LD(AD_SO_X + p0 * 7 + i);
                    x1[i] = LD(AD_SO_X + p1 * 7 + i);
                }
                #pragma unroll
                for (int i = 0; i < 6; ++i) {
                    v0[i] = LD(AD_SO_V + p0 * 6 + i);
                    v1[i] = LD(AD_SO_V + p1 * 6 + i);
                }
                qmatf(x0 + 3, R0);
                qmatf(x1 + 3, R1);

                float ext0[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                float ext1[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                if (p0 >= 1 && p0 <= 8) {
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) ext0[c] = scratch[(int64_t)((p0 - 1) * 6 + c) * S + b];
                }
                if (p1 >= 1 && p1 <= 8) {
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) ext1[c] = scratch[(int64_t)((p1 - 1) * 6 + c) * S + b];
                }

                // Zero SMEM 12x12 lower triangle for segment s
                #pragma unroll
                for (int idx = 0; idx < 78; ++idx) smem_S[idx][tid] = 0.0f;

                // 2a. Advance 2 tendon servos
                float takeup[2], sv_vel[2], sv_lever_f[2];
                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const int p = p0 + pair;
                    float sv = LD(AD_SO_SV + p);
                    float chord = fmaxf(sqrtf(guide_d * guide_d + horn_r * horn_r - 2.0f * guide_d * horn_r * cosf(sv)), 1e-7f);
                    float lever;
                    if (crank_mode) {
                        lever = fminf(horn_r * guide_d * fabsf(sinf(sv)) / chord, horn_r);
                    } else {
                        lever = (sv <= alpha_wrap) ? (horn_r * guide_d * fabsf(sinf(sv)) / chord) : horn_r;
                    }
                    sv_lever_f[pair] = lever;
                    float tsum = LD(AD_SO_TEN + s * 4 + 2 * pair) + LD(AD_SO_TEN + s * 4 + 2 * pair + 1);
                    float load = tsum * lever * exp_cap;
                    float raw_err = sv_tgt[p] - sv;
                    float sgn_e = (raw_err > 0.0f) ? 1.0f : ((raw_err < 0.0f) ? -1.0f : 0.0f);
                    float eff_err = sgn_e * fmaxf(fabsf(raw_err) - sv_db, 0.0f);
                    float max_inc = sv_slim * h;
                    float inc = fminf(fmaxf(eff_err, -max_inc), max_inc);
                    if (inc > 0.0f) {
                        inc *= fminf(fmaxf(1.0f - load / sv_tlim, 0.0f), 1.0f);
                    }
                    sv_vel[pair] = inc * inv_h;
                    sv += inc;
                    ST(AD_SO_SV + p, sv);
                    chord = sqrtf(fmaxf(guide_d * guide_d + horn_r * horn_r - 2.0f * guide_d * horn_r * cosf(sv), 1e-12f));
                    if (crank_mode) {
                        takeup[pair] = chord - takeup_off;
                    } else {
                        takeup[pair] = ((sv <= alpha_wrap) ? chord : (tbase_wrap + horn_r * (sv - alpha_wrap))) - takeup_off;
                    }
                }

                // 2b. 4 Tendons + stop-gap
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float ar[3], br[3];
                    qrotf(x0 + 3, c_rom_ad.anchors[k], ar);
                    qrotf(x1 + 3, c_rom_ad.guides[k], br);
                    float delta[3] = {x1[0] + br[0] - x0[0] - ar[0], x1[1] + br[1] - x0[1] - ar[1], x1[2] + br[2] - x0[2] - ar[2]};
                    float len = norm3f(delta);
                    float inv_l = 1.0f / fmaxf(len, 1e-8f);
                    float dir[3] = {delta[0] * inv_l, delta[1] * inv_l, delta[2] * inv_l};
                    float cra[3], crb[3];
                    cross3f(v0 + 3, ar, cra);
                    cross3f(v1 + 3, br, crb);
                    float dv[3] = {(v1[0] + crb[0]) - (v0[0] + cra[0]), (v1[1] + crb[1]) - (v0[1] + cra[1]), (v1[2] + crb[2]) - (v0[2] + cra[2])};
                    float rest = ten_rest_base - takeup[k >> 1];
                    float ext = len - rest;
                    float ten = 0.0f;
                    if (ext >= 0.0f) {
                        ten = fmaxf(k_ten * ext + c_eff * dot3f(dv, dir), 0.0f);
                        if (cap_mt > 0.0f) {
                            float sv_v = sv_vel[k >> 1];
                            float pull_f = (sv_v > 0.0f) ? tanhf(sv_v / 0.35f) : 0.0f;
                            ten *= expf(-cap_mt * pull_f);
                        }
                    }
                    ST(AD_SO_TEN + s * 4 + k, ten);
                    if (ten > 0.0f) {
                        float work_r = crank_work ? sv_lever_f[k >> 1] : horn_r;
                        float dw = ten * (sv_vel[k >> 1] * h) * work_r;
                        acc_work += (dw * dw) / (sqrtf(dw * dw + 1e-12f) + 1e-6f);
                    }
                    float frc[3] = {ten * dir[0], ten * dir[1], ten * dir[2]};
                    float ta[3], tb[3];
                    cross3f(ar, frc, ta);
                    cross3f(br, frc, tb);
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        ext0[c] += frc[c]; ext1[c] -= frc[c];
                        ext0[3 + c] += ta[c]; ext1[3 + c] -= tb[c];
                    }
                }
                {
                    float sep[3] = {x1[0] - x0[0], x1[1] - x0[1], x1[2] - x0[2]};
                    float axis[3] = {-R0[0], -R0[3], -R0[6]};
                    float gap = dot3f(sep, axis);
                    if (gap < stop_gap) {
                        float mag = 50000.0f * (stop_gap - gap);
                        float push[3] = {mag * axis[0], mag * axis[1], mag * axis[2]};
                        float tp[3]; cross3f(sep, push, tp);
                        #pragma unroll
                        for (int c = 0; c < 3; ++c) {
                            ext1[c] += push[c]; ext0[c] -= push[c]; ext0[3 + c] -= tp[c];
                        }
                    }
                }

                // 2c. 4 ARPC Wheels (2 on p0, 2 on p1)
                for (int wl = 0; wl < 4; ++wl) {
                    const int side = wl >> 1;
                    const int wid = p0 * 2 + wl;
                    const float* xp = (side == 0) ? x0 : x1;
                    const float* vp = (side == 0) ? v0 : v1;
                    const float* Rpp = (side == 0) ? R0 : R1;
                    float* extp = (side == 0) ? ext0 : ext1;

                    float axle[3] = {Rpp[1], Rpp[4], Rpp[7]};
                    float rim_raw[3] = {-axle[0] * axle[2], -axle[1] * axle[2], 1.0f - axle[2] * axle[2]};
                    float rim_u[3]; unit3f(rim_raw, rim_u);
                    float rim[3] = {-wrad * rim_u[0], -wrad * rim_u[1], -wrad * rim_u[2]};

                    float mount_loc[3] = {
                        c_rom_ad.mounts[wid][0],
                        c_rom_ad.mounts[wid][1] * alpha_W,
                        c_rom_ad.mounts[wid][2]
                    };
                    float offset[3]; qrotf(xp + 3, mount_loc, offset);
                    float arm[3] = {offset[0] + rim[0], offset[1] + rim[1], offset[2] + rim[2]};
                    float cr[3]; cross3f(vp + 3, arm, cr);
                    float vel[3] = {vp[0] + cr[0], vp[1] + cr[1], vp[2] + cr[2]};

                    float up_g[3], fwd[3], lat[3], pen;
                    if (flat_ground) {
                        up_g[0] = 0.0f; up_g[1] = 0.0f; up_g[2] = 1.0f;
                        float fwd_raw[3] = {-axle[1], axle[0], 0.0f};
                        unit3f(fwd_raw, fwd);
                        lat[0] = -fwd[1]; lat[1] = fwd[0]; lat[2] = 0.0f;
                        pen = -(xp[2] + arm[2]);
                    } else {
                        float wx = xp[0] + arm[0], wy = xp[1] + arm[1], wz = xp[2] + arm[2];
                        float z_g = gg[0] * wx + gg[1] * wy;
                        float dz_dx = gg[0], dz_dy = gg[1];
                        if (gg[2] != 0.0f) {
                            float sx = sinf(gg[3] * wx), cx = cosf(gg[3] * wx);
                            float sy = sinf(gg[4] * wy), cy = cosf(gg[4] * wy);
                            z_g += gg[2] * sx * cy;
                            dz_dx += gg[2] * gg[3] * cx * cy;
                            dz_dy -= gg[2] * gg[4] * sx * sy;
                        }
                        float up_raw[3] = {-dz_dx, -dz_dy, 1.0f};
                        unit3f(up_raw, up_g);
                        float fwd_raw[3]; cross3f(up_g, axle, fwd_raw);
                        unit3f(fwd_raw, fwd);
                        cross3f(up_g, fwd, lat);
                        pen = (z_g - wz) * up_g[2];
                    }
                    float vn = flat_ground ? vel[2] : dot3f(up_g, vel);
                    float tv0 = dot3f(fwd, vel);
                    float tv1 = dot3f(lat, vel);

                    float normal = 0.0f, new_rut = 0.0f, kn_tan = 0.0f, cn_tan = 0.0f;
                    bool active = false;
                    if (contact_model_id == 0) {
                        float raw_n = ground_kn * pen - ground_cn * vn;
                        active = (pen > 0.0f) && (raw_n > 0.0f) && (ground_contact != 0);
                        if (active) { normal = raw_n; kn_tan = ground_kn; cn_tan = ground_cn; }
                    } else if (ground_contact != 0) {
                        float v_horiz = sqrtf(tv0 * tv0 + tv1 * tv1 + 1e-24f);
                        float pen_pos = fmaxf(pen, 0.0f);
                        float rut_rel = 0.0f;
                        if (env_unload_r > 1.0f) {
                            rut_rel = LD(AD_SO_SINK + wid) * expf(-v_horiz * h / fmaxf(ground_rut_relax_m, 1e-6f));
                            new_rut = fmaxf(rut_rel, (1.0f - 1.0f / env_unload_r) * pen_pos);
                        }
                        bool in_c = (pen > rut_rel) && (pen > 0.0f);
                        float f_el = 0.0f, df_el = 0.0f;
                        if (in_c) {
                            float pen_pm1 = (ground_soil_exp == 1.5f) ? sqrtf(pen) : powf(pen, ground_soil_exp - 1.0f);
                            float pen_pm2 = pen_pm1 / pen;
                            float virgin_el = env_hc_k * pen * pen_pm1;
                            if (env_unload_r > 1.0f) {
                                float dpen = fmaxf(pen - rut_rel, 0.0f);
                                float unload_el = env_unload_r * env_hc_k * dpen * pen_pm1;
                                bool is_u = unload_el < virgin_el;
                                f_el = is_u ? unload_el : virgin_el;
                                df_el = is_u
                                    ? (env_unload_r * env_hc_k * (pen_pm1 + (ground_soil_exp - 1.0f) * dpen * pen_pm2))
                                    : (ground_soil_exp * env_hc_k * pen_pm1);
                            } else {
                                f_el = virgin_el;
                                df_el = ground_soil_exp * env_hc_k * pen_pm1;
                            }
                        }
                        float damp_raw = 1.0f - ground_hc_alpha * vn;
                        if (in_c && damp_raw > 0.0f) {
                            normal = f_el * damp_raw;
                            kn_tan = df_el * damp_raw;
                            cn_tan = ground_hc_alpha * f_el;
                        }
                        active = (normal > 0.0f);
                    }
                    ST(AD_SO_SINK + wid, new_rut);

                    float mem0 = LD(AD_SO_MEM + wid * 3 + 0);
                    float mem1 = LD(AD_SO_MEM + wid * 3 + 1);
                    float mem2 = LD(AD_SO_MEM + wid * 3 + 2);
                    float m0 = fwd[0] * mem0 + fwd[1] * mem1 + fwd[2] * mem2;
                    float m1 = lat[0] * mem0 + lat[1] * mem1 + lat[2] * mem2;
                    float sp = LD(AD_SO_SPIN + wid);
                    float play = LD(AD_SO_RPLAY + wid);

                    float b0 = -wstiff * m0 - wgain * tv0;
                    float b1 = -wstiff * m1 - wgain * tv1;
                    float limit = env_roll * normal * wrad + env_clutch_drag;
                    float omega_min = (env_backlash > 0.0f) ? (-play * inv_h) : 0.0f;

                    float n_drive = inv_dt_I * sp - wrad * b0;
                    float sgn_nd = (n_drive > 0.0f) ? 1.0f : ((n_drive < 0.0f) ? -1.0f : 0.0f);
                    float om = fmaxf(sgn_nd * fmaxf(fabsf(n_drive) - limit, 0.0f) / denom_coup, omega_min);
                    float f0 = b0 + wgain * wrad * om;
                    float f1 = b1;

                    float stribeck = 1.0f;
                    if (env_static_mu_r > 1.0f) {
                        float ds0 = tv0 - wrad * om;
                        float vs2 = (ds0 * ds0 + tv1 * tv1) / (0.03f * 0.03f);
                        stribeck = 1.0f + (env_static_mu_r - 1.0f) * expf(-vs2);
                    }
                    float cap_fwd = wheel_mu * stribeck * normal;
                    float cap_lat = (wheel_mu * env_mu_lat_r) * stribeck * normal;
                    bool has_n = (cap_fwd > 1e-12f) && (cap_lat > 1e-12f);
                    float ell = has_n ? hypotf(f0 / cap_fwd, f1 / cap_lat) : 0.0f;
                    bool sliding = (!has_n) || (ell > 1.0f);
                    float scale = has_n ? fminf(1.0f, 1.0f / fmaxf(ell, 1e-12f)) : 0.0f;
                    f0 *= scale; f1 *= scale;

                    float n_ds = inv_dt_I * sp - wrad * f0;
                    float sgn_nds = (n_ds > 0.0f) ? 1.0f : ((n_ds < 0.0f) ? -1.0f : 0.0f);
                    om = fmaxf(sgn_nds * fmaxf(fabsf(n_ds) - limit, 0.0f) / denom_sat, omega_min);
                    float reaction = inv_dt_I * (om - sp) + wrad * f0;
                    float sl0 = tv0 - wrad * om, sl1 = tv1;
                    float nm0 = sliding ? -(f0 + wdamp * sl0) * (1.0f / wstiff) : (m0 + h * sl0);
                    float nm1 = sliding ? -(f1 + wdamp * sl1) * (1.0f / wstiff) : (m1 + h * sl1);
                    float new_play = (env_backlash > 0.0f) ? fminf(fmaxf(play + om * h, 0.0f), env_backlash) : 0.0f;

                    float f_rut = 0.0f, c_rut = 0.0f;
                    if (env_rut_lat_k > 0.0f && new_rut > 0.0f) {
                        float th_l = tanhf(tv1 / 0.02f);
                        float ra = has_n ? new_rut : 0.0f;
                        f_rut = -(env_rut_lat_k * ra) * th_l;
                        c_rut = (env_rut_lat_k * ra / 0.02f) * fmaxf(1.0f - th_l * th_l, 0.0f);
                    }
                    float f1_tot = f1 + f_rut;

                    float tau_z = 0.0f, c_piv = 0.0f;
                    if (env_patch_r > 0.0f && wheel_pivot_mu > 0.0f) {
                        float piv_cap = (2.0f / 3.0f) * wheel_pivot_mu * env_patch_r * normal;
                        float th_z = tanhf(vp[5] / 0.15f);
                        tau_z = -piv_cap * th_z;
                        c_piv = (piv_cap / 0.15f) * fmaxf(1.0f - th_z * th_z, 0.0f);
                    }

                    bool free_r = (fabsf(n_ds) > limit) && (om > omega_min);
                    float ct_fwd = (free_r ? (wgain * (denom_sat / denom_coup)) : wgain) * scale;
                    float ct_lat = wgain * scale + c_rut;

                    if (active) {
                        ST(AD_SO_MEM + wid * 3 + 0, nm0 * fwd[0] + nm1 * lat[0]);
                        ST(AD_SO_MEM + wid * 3 + 1, nm0 * fwd[1] + nm1 * lat[1]);
                        ST(AD_SO_MEM + wid * 3 + 2, nm0 * fwd[2] + nm1 * lat[2]);
                        ST(AD_SO_SPIN + wid, om);
                        ST(AD_SO_RPLAY + wid, new_play);

                        float Fw[3] = {
                            f0 * fwd[0] + f1_tot * lat[0] + normal * up_g[0],
                            f0 * fwd[1] + f1_tot * lat[1] + normal * up_g[1],
                            f0 * fwd[2] + f1_tot * lat[2] + normal * up_g[2]
                        };
                        float rt[3], toff[3];
                        cross3f(rim, Fw, rt);
                        cross3f(offset, Fw, toff);
                        float rt_ax = dot3f(rt, axle);
                        float fp[6];
                        #pragma unroll
                        for (int c = 0; c < 3; ++c) {
                            fp[c] = Fw[c];
                            fp[3 + c] = toff[c] + rt[c] - axle[c] * rt_ax + reaction * axle[c];
                        }
                        fp[5] += tau_z;

                        if (implicit_contact) {
                            float cj0[3], cj1[3], cj2[3];
                            cross3f(arm, fwd, cj0); cross3f(arm, lat, cj1); cross3f(arm, up_g, cj2);
                            float j0[6] = {fwd[0], fwd[1], fwd[2], cj0[0], cj0[1], cj0[2]};
                            float j1[6] = {lat[0], lat[1], lat[2], cj1[0], cj1[1], cj1[2]};
                            float j2[6] = {up_g[0], up_g[1], up_g[2], cj2[0], cj2[1], cj2[2]};
                            float s0 = ct_fwd * tv0, s1 = ct_lat * tv1, s2 = cn_tan * vn;
                            float spiv = c_piv * vp[5];
                            float w0 = h * ct_fwd, w1 = h * ct_lat;
                            float w2 = h * cn_tan + h * h * kn_tan;
                            float wpiv = h * c_piv;

                            #pragma unroll
                            for (int r = 0; r < 6; ++r) {
                                extp[r] += fp[r] + s0 * j0[r] + s1 * j1[r] + s2 * j2[r];
                            }
                            extp[5] += spiv;
                            const int base_rc = side * 6;
                            #pragma unroll
                            for (int r = 0; r < 6; ++r) {
                                const int gr = base_rc + r;
                                const int roff = (gr * (gr + 1)) >> 1;
                                #pragma unroll
                                for (int c = 0; c <= r; ++c) {
                                    smem_S[roff + base_rc + c][tid] +=
                                        w0 * j0[r] * j0[c] + w1 * j1[r] * j1[c] + w2 * j2[r] * j2[c];
                                }
                            }
                            const int d5 = base_rc + 5;
                            smem_S[((d5 * (d5 + 1)) >> 1) + d5][tid] += wpiv;
                        } else {
                            #pragma unroll
                            for (int r = 0; r < 6; ++r) extp[r] += fp[r];
                        }
                    } else {
                        ST(AD_SO_MEM + wid * 3 + 0, 0.0f);
                        ST(AD_SO_MEM + wid * 3 + 1, 0.0f);
                        ST(AD_SO_MEM + wid * 3 + 2, 0.0f);
                        float sp_new;
                        if (env_clutch_drag > 0.0f) {
                            float n_air = inv_dt_I * sp;
                            float sgn_na = (n_air > 0.0f) ? 1.0f : ((n_air < 0.0f) ? -1.0f : 0.0f);
                            sp_new = fmaxf(sgn_na * fmaxf(fabsf(n_air) - env_clutch_drag, 0.0f) / denom_sat, omega_min);
                            ST(AD_SO_RPLAY + wid, (env_backlash > 0.0f) ? fminf(fmaxf(play + sp_new * h, 0.0f), env_backlash) : 0.0f);
                        } else {
                            sp_new = sp * coast_decay;
                            ST(AD_SO_RPLAY + wid, play);
                        }
                        ST(AD_SO_SPIN + wid, sp_new);
                    }
                }

                // 2c-bis. Plate 8-Type Pipe / Corridor-Wall Contact (plates p0, p1)
                if (has_pipe || has_wall) {
                    for (int side = 0; side < 2; ++side) {
                        const float* xp = (side == 0) ? x0 : x1;
                        const float* vp = (side == 0) ? v0 : v1;
                        float* extp = (side == 0) ? ext0 : ext1;
                        float f_pw[3] = {0.0f, 0.0f, 0.0f};
                        float k_pw[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                        float fn_w = 0.0f;
                        if (has_pipe) {
                            float lat_unused = 0.0f;
                            eval_pipe_contact_f(xp, vp, pc, r_plate_eff, h, implicit_contact ? 1 : 0, 1.0f, 18.0f, f_pw, k_pw, fn_w, lat_unused);
                        } else {
                            eval_wall_contact_fwd_f(xp, vp, wc, alpha_W, h, implicit_contact ? 1 : 0, f_pw, k_pw, fn_w);
                        }
                        if (fn_w > 0.0f) {
                            acc_wall_energy += 0.5f * h * fn_w * fn_w;
                            #pragma unroll
                            for (int c = 0; c < 3; ++c) extp[c] += f_pw[c];
                            if (implicit_contact) {
                                const int base_rc = side * 6;
                                int kidx = 0;
                                #pragma unroll
                                for (int r = 0; r < 3; ++r) {
                                    const int gr = base_rc + r;
                                    const int roff = (gr * (gr + 1)) >> 1;
                                    #pragma unroll
                                    for (int c = 0; c <= r; ++c) {
                                        smem_S[roff + base_rc + c][tid] += k_pw[kidx++];
                                    }
                                }
                            }
                        }
                    }
                }

                // 2d. 8 Spring-Steel Strips (scaled by per-env differentiable `eff_stiff` & `L_rest_eff`)
                float rhs[12] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                const float k_sc = h * (h + beta) * eff_stiff;

                for (int k = 0; k < 8; ++k) {
                    float P0k[3], P1k[3];
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        P0k[i] = x0[i] + R0[i * 3 + 0] * c_rom_ad.t_p0[k][0] + R0[i * 3 + 1] * c_rom_ad.t_p0[k][1] + R0[i * 3 + 2] * c_rom_ad.t_p0[k][2];
                        P1k[i] = x1[i] + R1[i * 3 + 0] * c_rom_ad.t_p1[k][0] + R1[i * 3 + 1] * c_rom_ad.t_p1[k][1] + R1[i * 3 + 2] * c_rom_ad.t_p1[k][2];
                    }
                    float Q0k[4], Q1k[4], Q0c[4], Qrel[4], wk[3];
                    qmulf(x0 + 3, c_rom_ad.q_sr[k], Q0k);
                    qmulf(x1 + 3, c_rom_ad.q_sr[k], Q1k);
                    qconjf(Q0k, Q0c);
                    qmulf(Q0c, Q1k, Qrel);
                    qlogf_smooth(Qrel, wk);

                    float th = norm3f(wk);
                    float sk = (th < 1e-4f) ? (0.25f - (th * th) * (1.0f / 384.0f)) : (sinf(0.25f * th) / th);
                    float qhalf[4] = {wk[0] * sk, wk[1] * sk, wk[2] * sk, cosf(0.25f * th)};
                    float Qmid[4], Rmid[9];
                    qmulf(Q0k, qhalf, Qmid);
                    qmatf(Qmid, Rmid);

                    float dk[3] = {P1k[0] - P0k[0], P1k[1] - P0k[1], P1k[2] - P0k[2]};
                    float Pmid[3] = {0.5f * (P0k[0] + P1k[0]), 0.5f * (P0k[1] + P1k[1]), 0.5f * (P0k[2] + P1k[2])};

                    float ut_raw[3];
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        ut_raw[i] = Rmid[0 * 3 + i] * dk[0] + Rmid[1 * 3 + i] * dk[1] + Rmid[2 * 3 + i] * dk[2];
                    }
                    float u6[6] = {L_rest_eff - ut_raw[0], ut_raw[1], ut_raw[2], wk[0], wk[1], wk[2]};
                    float xa_c = fminf(fmaxf(u6[0], -0.015f), 0.055f);
                    float yr_c = fminf(fmaxf(u6[1], -0.025f), 0.025f);
                    float zl_c = fminf(fmaxf(u6[2], -0.025f), 0.025f);
                    float tx_c = fminf(fmaxf(u6[3], -0.55f), 0.55f);
                    float by_c = fminf(fmaxf(u6[4], -0.55f), 0.55f);
                    float bz_c = fminf(fmaxf(u6[5], -0.55f), 0.55f);

                    float g_nl[6];
                    eval_1strip_nl_grad_f(xa_c, yr_c, zl_c, tx_c, by_c, bz_c, c_rom_ad.coef_nl, g_nl);
                    if (mf_on) {
                        #pragma unroll
                        for (int dj = 0; dj < 3; ++dj) {
                            if (da[dj] != 0.0f) {
                                float dg_nl[6];
                                eval_1strip_nl_grad_f(xa_c, yr_c, zl_c, tx_c, by_c, bz_c, c_mf_ad.dcoef_nl[dj], dg_nl);
                                #pragma unroll
                                for (int r = 0; r < 6; ++r) g_nl[r] += da[dj] * dg_nl[r];
                            }
                        }
                    }

                    float y_loc[6];
                    #pragma unroll
                    for (int r = 0; r < 6; ++r) {
                        float acc = g_nl[r];
                        #pragma unroll
                        for (int c = 0; c < 6; ++c) acc += mf_K0_u(mf_on, da, r, c) * u6[c];
                        y_loc[r] = acc * eff_stiff;
                    }
                    float f_loc[3] = {y_loc[0], -y_loc[1], -y_loc[2]};
                    float m_loc[3] = {-y_loc[3], -y_loc[4], -y_loc[5]};

                    float r0[3] = {Pmid[0] - x0[0], Pmid[1] - x0[1], Pmid[2] - x0[2]};
                    float r1[3] = {Pmid[0] - x1[0], Pmid[1] - x1[1], Pmid[2] - x1[2]};

                    float Fw[3], Mw[3];
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        Fw[i] = Rmid[i * 3 + 0] * f_loc[0] + Rmid[i * 3 + 1] * f_loc[1] + Rmid[i * 3 + 2] * f_loc[2];
                        Mw[i] = Rmid[i * 3 + 0] * m_loc[0] + Rmid[i * 3 + 1] * m_loc[1] + Rmid[i * 3 + 2] * m_loc[2];
                    }
                    float t0_s[3], t1_s[3];
                    cross3f(r0, Fw, t0_s);
                    cross3f(r1, Fw, t1_s);
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        rhs[c] -= h * Fw[c];
                        rhs[3 + c] -= h * (Mw[c] + t0_s[c]);
                        rhs[6 + c] += h * Fw[c];
                        rhs[9 + c] += h * (Mw[c] + t1_s[c]);
                    }

                    // Assemble strip k SPD tangent h*(h+beta)*ss * G^T Rmid K0_std Rmid^T G into smem_S
                    float Kw00[3][3], Kw01[3][3], Kw11[3][3], T[3][3];
                    #pragma unroll
                    for (int i = 0; i < 3; ++i)
                        #pragma unroll
                        for (int j = 0; j < 3; ++j)
                            T[i][j] = k_sc * (Rmid[i * 3 + 0] * mf_K0_std(mf_on, da, 0, j) + Rmid[i * 3 + 1] * mf_K0_std(mf_on, da, 1, j) + Rmid[i * 3 + 2] * mf_K0_std(mf_on, da, 2, j));
                    #pragma unroll
                    for (int i = 0; i < 3; ++i)
                        #pragma unroll
                        for (int j = 0; j < 3; ++j)
                            Kw00[i][j] = T[i][0] * Rmid[j * 3 + 0] + T[i][1] * Rmid[j * 3 + 1] + T[i][2] * Rmid[j * 3 + 2];
                    #pragma unroll
                    for (int i = 0; i < 3; ++i)
                        #pragma unroll
                        for (int j = 0; j < 3; ++j)
                            T[i][j] = k_sc * (Rmid[i * 3 + 0] * mf_K0_std(mf_on, da, 0, 3 + j) + Rmid[i * 3 + 1] * mf_K0_std(mf_on, da, 1, 3 + j) + Rmid[i * 3 + 2] * mf_K0_std(mf_on, da, 2, 3 + j));
                    #pragma unroll
                    for (int i = 0; i < 3; ++i)
                        #pragma unroll
                        for (int j = 0; j < 3; ++j)
                            Kw01[i][j] = T[i][0] * Rmid[j * 3 + 0] + T[i][1] * Rmid[j * 3 + 1] + T[i][2] * Rmid[j * 3 + 2];
                    #pragma unroll
                    for (int i = 0; i < 3; ++i)
                        #pragma unroll
                        for (int j = 0; j < 3; ++j)
                            T[i][j] = k_sc * (Rmid[i * 3 + 0] * mf_K0_std(mf_on, da, 3, 3 + j) + Rmid[i * 3 + 1] * mf_K0_std(mf_on, da, 4, 3 + j) + Rmid[i * 3 + 2] * mf_K0_std(mf_on, da, 5, 3 + j));
                    #pragma unroll
                    for (int i = 0; i < 3; ++i)
                        #pragma unroll
                        for (int j = 0; j < 3; ++j)
                            Kw11[i][j] = T[i][0] * Rmid[j * 3 + 0] + T[i][1] * Rmid[j * 3 + 1] + T[i][2] * Rmid[j * 3 + 2];

                    float B0[3][3], D0[3][3], B1[3][3];
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        float cra[3], crb[3], crc[3];
                        cross3f(r0, Kw00[i], cra);
                        float row_b[3] = {Kw01[0][i], Kw01[1][i], Kw01[2][i]};
                        cross3f(r0, row_b, crb);
                        cross3f(r1, Kw00[i], crc);
                        #pragma unroll
                        for (int c = 0; c < 3; ++c) {
                            B0[i][c] = Kw01[i][c] + cra[c];
                            D0[i][c] = Kw11[i][c] + crb[c];
                            B1[i][c] = Kw01[i][c] + crc[c];
                        }
                    }

                    // Block (0,0)
                    #pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        int roff = (r * (r + 1)) >> 1;
                        #pragma unroll
                        for (int c = 0; c <= r; ++c) smem_S[roff + c][tid] += Kw00[r][c];
                    }
                    #pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        int row = 3 + r;
                        int roff = (row * (row + 1)) >> 1;
                        #pragma unroll
                        for (int c = 0; c < 3; ++c) smem_S[roff + c][tid] += B0[c][r];
                        #pragma unroll
                        for (int c = 0; c <= r; ++c) {
                            float col_b[3] = {B0[0][c], B0[1][c], B0[2][c]};
                            float crs[3]; cross3f(r0, col_b, crs);
                            smem_S[roff + 3 + c][tid] += D0[r][c] + crs[r];
                        }
                    }
                    // Block (1,0)
                    #pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        int row = 6 + r;
                        int roff = (row * (row + 1)) >> 1;
                        #pragma unroll
                        for (int c = 0; c < 3; ++c) {
                            smem_S[roff + c][tid] -= Kw00[r][c];
                            smem_S[roff + 3 + c][tid] -= B0[r][c];
                        }
                    }
                    #pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        int row = 9 + r;
                        int roff = (row * (row + 1)) >> 1;
                        #pragma unroll
                        for (int c = 0; c < 3; ++c) {
                            smem_S[roff + c][tid] -= B1[c][r];
                            float col_b0[3] = {B0[0][c], B0[1][c], B0[2][c]};
                            float crs[3]; cross3f(r1, col_b0, crs);
                            smem_S[roff + 3 + c][tid] -= (D0[r][c] + crs[r]);
                        }
                    }
                    // Block (1,1)
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        float row_b[3] = {Kw01[0][i], Kw01[1][i], Kw01[2][i]};
                        float crb[3]; cross3f(r1, row_b, crb);
                        #pragma unroll
                        for (int c = 0; c < 3; ++c) D0[i][c] = Kw11[i][c] + crb[c];
                    }
                    #pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        int row = 6 + r;
                        int roff = (row * (row + 1)) >> 1;
                        #pragma unroll
                        for (int c = 0; c <= r; ++c) smem_S[roff + 6 + c][tid] += Kw00[r][c];
                    }
                    #pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        int row = 9 + r;
                        int roff = (row * (row + 1)) >> 1;
                        #pragma unroll
                        for (int c = 0; c < 3; ++c) smem_S[roff + 6 + c][tid] += B1[c][r];
                        #pragma unroll
                        for (int c = 0; c <= r; ++c) {
                            float col_b1[3] = {B1[0][c], B1[1][c], B1[2][c]};
                            float crs[3]; cross3f(r1, col_b1, crs);
                            smem_S[roff + 9 + c][tid] += D0[r][c] + crs[r];
                        }
                    }

                    // 2d-bis. 3-Point Analytic Strip-Bow Ground & 8-Type Pipe Contact
                    if (do_strip_bow) {
                        float bow_k_c[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                        float r0b[3] = {0.0f, 0.0f, 0.0f}, r1b[3] = {0.0f, 0.0f, 0.0f};
                        eval_strip_bow_contact_fwd_f(
                            xa_c, yr_c, bz_c, bow_sc_eff, alpha_L, Pmid, Rmid,
                            x0, x1, v0, v1, gg, pc, flat_ground, ground_contact, has_pipe,
                            h, rhs, bow_k_c, r0b, r1b, acc_wall_energy
                        );
                        if ((bow_k_c[0] + bow_k_c[2] + bow_k_c[5]) > 0.0f) {
                            ad_add_bow_stiffness_smem(smem_S, tid, bow_k_c, r0b, r1b);
                        }
                    }
                }

                // 2e. 12x12 SPD Cholesky Factor + Solve + Tape Save + SE(3) Integration
                const float m0 = (LP(AD_PO_PMASS + p0) + m_strip_delta) * mass_scale;
                const float m1 = (LP(AD_PO_PMASS + p1) + m_strip_delta) * mass_scale;
                const float s0_m = m0 * (1.0f / 0.28f);
                const float s1_m = m1 * (1.0f / 0.28f);
                const float dm0[6] = {
                    m0, m0, m0,
                    fmaxf(c_rom_ad.plate_inertia[0] * s0_m + dI_w, 1e-6f),
                    c_rom_ad.plate_inertia[1] * s0_m,
                    fmaxf(c_rom_ad.plate_inertia[2] * s0_m + dI_w, 1e-6f)
                };
                const float dm1[6] = {
                    m1, m1, m1,
                    fmaxf(c_rom_ad.plate_inertia[0] * s1_m + dI_w, 1e-6f),
                    c_rom_ad.plate_inertia[1] * s1_m,
                    fmaxf(c_rom_ad.plate_inertia[2] * s1_m + dI_w, 1e-6f)
                };
                const float ray = 1.0f + rayleigh_alpha * h;

                #pragma unroll
                for (int c = 0; c < 6; ++c) {
                    float gc = (c == 2) ? (-9.81f * h) : 0.0f;
                    int d0 = ((c * (c + 1)) >> 1) + c;
                    int c1 = 6 + c;
                    int d1 = ((c1 * (c1 + 1)) >> 1) + c1;
                    smem_S[d0][tid] += ray * dm0[c];
                    smem_S[d1][tid] += ray * dm1[c];
                    rhs[c] += h * ext0[c] + dm0[c] * (v0[c] + gc);
                    rhs[c1] += h * ext1[c] + dm1[c] * (v1[c] + gc);
                }

                float inv_d[12];
                float* L_seg_base = chol_out + ((int64_t)(s * 90) * S + b);
                if (!ad_chol_factor_and_solve_smem(smem_S, tid, inv_d, rhs)) {
                    env_failed = true;
                    // Write identity-safe fallback to keep tape finite
                    #pragma unroll
                    for (int idx = 0; idx < 78; ++idx) L_seg_base[(int64_t)idx * S] = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 12; ++i) {
                        L_seg_base[(int64_t)(((i * (i + 1)) >> 1) + i) * S] = 1.0f;
                        L_seg_base[(int64_t)(78 + i) * S] = 1.0f;
                    }
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) {
                        ST(AD_SO_V + p0 * 6 + c, v0[c]);
                        ST(AD_SO_V + p1 * 6 + c, v1[c]);
                    }
                    #pragma unroll
                    for (int c = 0; c < 7; ++c) {
                        ST(AD_SO_X + p0 * 7 + c, x0[c]);
                        ST(AD_SO_X + p1 * 7 + c, x1[c]);
                    }
                } else {
                    #pragma unroll
                    for (int idx = 0; idx < 78; ++idx) L_seg_base[(int64_t)idx * S] = smem_S[idx][tid];
                    #pragma unroll
                    for (int i = 0; i < 12; ++i) L_seg_base[(int64_t)(78 + i) * S] = inv_d[i];

                    se3_integrate_f(x0, rhs, h);
                    se3_integrate_f(x1, rhs + 6, h);
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) {
                        ST(AD_SO_V + p0 * 6 + c, rhs[c]);
                        ST(AD_SO_V + p1 * 6 + c, rhs[6 + c]);
                    }
                    #pragma unroll
                    for (int c = 0; c < 7; ++c) {
                        ST(AD_SO_X + p0 * 7 + c, x0[c]);
                        ST(AD_SO_X + p1 * 7 + c, x1[c]);
                    }
                }
            }
        }

        // Write end-of-control-step trajectory outputs (AoS)
        const float* st_ctrl = tape_state + (int64_t)sub_idx * state_slice;
        const int64_t base_tc = (int64_t)b * T_ctrl + tc;
        for (int i = 0; i < 70; ++i) out_x_traj[base_tc * 70 + i] = st_ctrl[(int64_t)(AD_SO_X + i) * S + b];
        for (int i = 0; i < 60; ++i) out_v_traj[base_tc * 60 + i] = st_ctrl[(int64_t)(AD_SO_V + i) * S + b];
        for (int i = 0; i < 10; ++i) out_sv_traj[base_tc * 10 + i] = st_ctrl[(int64_t)(AD_SO_SV + i) * S + b];
    }

    // Write final auxiliary Markov states (AoS) for chained SHAC rollouts
    const float* st_end = tape_state + (int64_t)sub_idx * state_slice;
    for (int i = 0; i < 20; ++i) {
        out_ten_end[(int64_t)b * 20 + i] = st_end[(int64_t)(AD_SO_TEN + i) * S + b];
        out_sp_end[(int64_t)b * 20 + i] = st_end[(int64_t)(AD_SO_SPIN + i) * S + b];
        out_rplay_end[(int64_t)b * 20 + i] = st_end[(int64_t)(AD_SO_RPLAY + i) * S + b];
        out_sink_end[(int64_t)b * 20 + i] = st_end[(int64_t)(AD_SO_SINK + i) * S + b];
    }
    for (int i = 0; i < 60; ++i) {
        out_mem_end[(int64_t)b * 60 + i] = st_end[(int64_t)(AD_SO_MEM + i) * S + b];
    }
    if (out_work != nullptr) out_work[b] = acc_work;
    if (out_wall_energy != nullptr) out_wall_energy[b] = acc_wall_energy;
    out_failed[b] = env_failed ? 1 : 0;
}

// ---------------------------------------------------------------------------
// Backward Kernel: Exact Analytical Reverse-Mode IFT Adjoint
// ---------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(AD_THREADS, 2) rom_hyper_adjoint_bwd_kernel(
    int B,
    int64_t S,
    int T_ctrl,
    int substeps_per_ctrl,
    float h,
    int ground_contact,
    float stop_gap,
    int crank_mode,
    float horn_r,
    float guide_d,
    float k_ten,
    float c_ten,
    int contact_model_id,
    int implicit_contact,
    float ground_kn,
    float ground_cn,
    float ground_hc_alpha,
    float ground_soil_exp,
    float ground_rut_relax_m,
    float wheel_pivot_mu,
    float rayleigh_alpha,
    float wheel_mass_kg,
    float L_rest,
    int flat_ground,
    int strip_node_contact,
    float m_strip_lumped,
    // Controls & differentiable params
    const float* __restrict__ servo_des,       // [B, T_ctrl, 10]
    const float* __restrict__ yaw_des,         // [B, T_ctrl, 4]
    const float* __restrict__ diff_params,     // [B, 10]
    const float* __restrict__ pr,              // [AD_PARAM_FLOATS, S]
    // Recorded forward tape
    const float* __restrict__ tape_state,      // [(N_sub + 1), AD_STATE_FLOATS, S]
    const float* __restrict__ tape_chol,       // [N_sub, 450, S]
    // Upstream loss gradients (AoS PyTorch tensors; nullable for unused outputs)
    const float* __restrict__ grad_x_traj,     // [B, T_ctrl, 10, 7]
    const float* __restrict__ grad_v_traj,     // [B, T_ctrl, 10, 6]
    const float* __restrict__ grad_sv_traj,    // [B, T_ctrl, 10]
    const float* __restrict__ grad_ten_end,    // [B, 20] or nullptr
    const float* __restrict__ grad_sp_end,     // [B, 20] or nullptr
    const float* __restrict__ grad_mem_end,    // [B, 20, 3] or nullptr
    const float* __restrict__ grad_rplay_end,  // [B, 20] or nullptr
    const float* __restrict__ grad_sink_end,   // [B, 20] or nullptr
    const float* __restrict__ grad_work,       // [B] or nullptr
    const float* __restrict__ grad_wall_energy,// [B] or nullptr
    // Coalesced SoA adjoint scratch workspaces
    float* __restrict__ bar_ws_a,              // [AD_STATE_FLOATS, S]
    float* __restrict__ bar_ws_b,              // [AD_STATE_FLOATS, S]
    float* __restrict__ lam_ws,                // [60, S]
    // Output gradients (AoS PyTorch tensors)
    float* __restrict__ out_grad_x0,           // [B, 10, 7]
    float* __restrict__ out_grad_v0,           // [B, 10, 6]
    float* __restrict__ out_grad_sv0,          // [B, 10]
    float* __restrict__ out_grad_ten0,         // [B, 20]
    float* __restrict__ out_grad_sp0,          // [B, 20]
    float* __restrict__ out_grad_mem0,         // [B, 20, 3]
    float* __restrict__ out_grad_rplay0,       // [B, 20]
    float* __restrict__ out_grad_sink0,        // [B, 20]
    float* __restrict__ out_grad_servo_des,    // [B, T_ctrl, 10]
    float* __restrict__ out_grad_yaw_des,      // [B, T_ctrl, 4]
    float* __restrict__ out_grad_params        // [B, 10]
) {
    const int b = blockIdx.x * AD_THREADS + threadIdx.x;
    if (b >= B) return;

    const int64_t state_slice = (int64_t)AD_STATE_FLOATS * S;
    const int64_t chol_slice = (int64_t)450 * S;
    const int N_sub = T_ctrl * substeps_per_ctrl;

    auto LP = [&](int off) -> float { return pr[(int64_t)off * S + b]; };

    // Load differentiable physical & morphology parameters (10D)
    const float raw_wmu = diff_params[(int64_t)b * DP_COUNT + DP_WMU];
    const float raw_stiff = diff_params[(int64_t)b * DP_COUNT + DP_STIFF];
    const float raw_clutch = diff_params[(int64_t)b * DP_COUNT + DP_CLUTCH];
    const float raw_mass = diff_params[(int64_t)b * DP_COUNT + DP_MASS];
    const float raw_at = diff_params[(int64_t)b * DP_COUNT + DP_ATHICK];
    const float raw_ab = diff_params[(int64_t)b * DP_COUNT + DP_ABOW];
    const float raw_aL = diff_params[(int64_t)b * DP_COUNT + DP_ALEN];
    const float raw_aW = diff_params[(int64_t)b * DP_COUNT + DP_AWHEEL];
    const float wheel_mu = fmaxf(raw_wmu, 1e-4f);
    const float stiff_scale = fmaxf(raw_stiff, 1e-4f);
    const float env_clutch_drag = fmaxf(raw_clutch, 0.0f);
    const float mass_scale = fmaxf(raw_mass, 1e-4f);
    const float yaw_kp = diff_params[(int64_t)b * DP_COUNT + DP_YKP];
    const float yaw_kd = diff_params[(int64_t)b * DP_COUNT + DP_YKD];
    const float alpha_t = fmaxf(raw_at, 1e-3f);
    const float alpha_b = fmaxf(raw_ab, 1e-3f);
    const float alpha_L = fmaxf(raw_aL, 1e-3f);
    const float alpha_W = fmaxf(raw_aW, 1e-3f);

    const bool mf_on = (c_mf_ad.enabled_f > 0.5f);
    const bool crank_work = (c_mf_ad.crank_work_mode > 0.5f);
    const float da[3] = {
        alpha_t - c_mf_ad.alpha0[0],
        alpha_b - c_mf_ad.alpha0[1],
        alpha_L - c_mf_ad.alpha0[2]
    };
    const float k_arch = 1.0f / (1.0f + 0.65f * (alpha_b * alpha_b - 1.0f));
    const float inv_aL = 1.0f / alpha_L;
    const float morph_stiff = mf_on ? 1.0f : ((alpha_t * alpha_t * alpha_t) * (inv_aL * inv_aL * inv_aL) * k_arch);
    const float eff_stiff = stiff_scale * morph_stiff;
    const float L_rest_eff = L_rest * alpha_L;
    const float bow_sc_eff = mf_on ? (alpha_b * c_mf_ad.bow_inv_ab0) : alpha_b;
    const float r_plate_floor = mf_on ? c_mf_ad.r_plate_min : 0.030f;
    const float r_plate_raw = 0.074f + 0.06176f * (alpha_W - 1.0f);
    const float r_plate_eff = fmaxf(r_plate_raw, r_plate_floor);
    const float sm_ratio_eff = mf_on
        ? (c_mf_ad.sm_ratio0 + da[0] * c_mf_ad.d_sm_ratio[0] + da[1] * c_mf_ad.d_sm_ratio[1] + da[2] * c_mf_ad.d_sm_ratio[2])
        : (alpha_t * alpha_L);
    const float m_strip_delta = m_strip_lumped * (sm_ratio_eff - 1.0f);
    const float dI_w = mf_on
        ? (2.0f * wheel_mass_kg * (c_mf_ad.wheel_y0_m * c_mf_ad.wheel_y0_m) * (alpha_W * alpha_W - 1.0f))
        : 0.0f;

    const float yaw_tlim = LP(AD_PO_YTLIM);
    const float yaw_slim = LP(AD_PO_YSLIM);
    const float sv_tlim = LP(AD_PO_SVTLIM);
    const float sv_slim = LP(AD_PO_SVSLIM);
    const float beta = LP(AD_PO_BETA);

    const float env_roll = LP(AD_PO_TERR + 0);
    const float env_hc_k = LP(AD_PO_TERR + 1);
    const float env_unload_r = LP(AD_PO_TERR + 2);
    const float env_rut_lat_k = LP(AD_PO_TERR + 3);
    const float env_mu_lat_r = LP(AD_PO_TERR + 4);

    const float env_backlash = LP(AD_PO_DYN + 0);
    const float env_static_mu_r = LP(AD_PO_DYN + 1);
    const float env_patch_r = LP(AD_PO_DYN + 2);
    const float cap_mt = fminf(fmaxf(LP(AD_PO_DYN + 3), 0.0f), 0.6f);
    const float env_slack = LP(AD_PO_DYN + 4);
    const float yaw_sf = fmaxf(LP(AD_PO_DYN + 5), 0.0f);
    const float sv_db = fmaxf(LP(AD_PO_DYN + 6), 0.0f);
    const float ten_rest_base = 0.101f * alpha_L + env_slack;

    float gg[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (!flat_ground) {
        #pragma unroll
        for (int i = 0; i < 5; ++i) gg[i] = LP(AD_PO_GGEOM + i);
    }
    float pc[12];
    #pragma unroll
    for (int i = 0; i < 12; ++i) pc[i] = LP(AD_PO_PIPE + i);
    const int has_pipe = ((pc[0] > 0.5f) && (pc[10] > 0.0f)) ? 1 : 0;
    float wc[5];
    #pragma unroll
    for (int i = 0; i < 5; ++i) wc[i] = LP(AD_PO_WALL + i);
    const int has_wall = ((!has_pipe) && (wc[4] > 0.0f) && (wc[1] < 10.0f)) ? 1 : 0;
    const int do_strip_bow = (strip_node_contact || has_pipe) ? 1 : 0;

    const float g_work_env = (grad_work != nullptr) ? grad_work[b] : 0.0f;
    const float g_wall_env = (grad_wall_energy != nullptr) ? grad_wall_energy[b] : 0.0f;

    // Hoisted physical constants
    const float wrad = 0.018f;
    const float winertia = 0.5f * wheel_mass_kg * wrad * wrad;
    const float wstiff = 2000.0f, wdamp = 8.0f, wvisc = 2e-6f;
    const float wgain = wstiff * h + wdamp;
    const float inv_dt_I = winertia / h;
    const float denom_coup = inv_dt_I + wrad * wrad * wgain + wvisc;
    const float denom_sat = inv_dt_I + wvisc;
    const float coast_decay = fmaxf(0.0f, 1.0f - h * wvisc / winertia);
    const float exp_cap = expf(cap_mt);
    const float c_eff = c_ten + 12.0f * cap_mt;
    const float inv_h = 1.0f / h;
    const float alpha_wrap = acosf(fminf(horn_r / fmaxf(guide_d, 1e-7f), 1.0f));

    // Ping-pong SoA cotangent buffers
    float* bar_cur = bar_ws_a;
    float* bar_prev = bar_ws_b;

    // Initialize terminal state cotangents (zeros + optional terminal aux grads)
    for (int i = 0; i < AD_STATE_FLOATS; ++i) bar_cur[(int64_t)i * S + b] = 0.0f;
    if (grad_ten_end != nullptr) {
        for (int i = 0; i < 20; ++i) bar_cur[(int64_t)(AD_SO_TEN + i) * S + b] = grad_ten_end[(int64_t)b * 20 + i];
    }
    if (grad_sp_end != nullptr) {
        for (int i = 0; i < 20; ++i) bar_cur[(int64_t)(AD_SO_SPIN + i) * S + b] = grad_sp_end[(int64_t)b * 20 + i];
    }
    if (grad_mem_end != nullptr) {
        for (int i = 0; i < 60; ++i) bar_cur[(int64_t)(AD_SO_MEM + i) * S + b] = grad_mem_end[(int64_t)b * 60 + i];
    }
    if (grad_rplay_end != nullptr) {
        for (int i = 0; i < 20; ++i) bar_cur[(int64_t)(AD_SO_RPLAY + i) * S + b] = grad_rplay_end[(int64_t)b * 20 + i];
    }
    if (grad_sink_end != nullptr) {
        for (int i = 0; i < 20; ++i) bar_cur[(int64_t)(AD_SO_SINK + i) * S + b] = grad_sink_end[(int64_t)b * 20 + i];
    }

    // Parameter gradient accumulators in registers
    float g_wmu = 0.0f;
    float g_eff_stiff = 0.0f;
    float g_clutch = 0.0f;
    float g_mass = 0.0f;
    float g_ykp = 0.0f;
    float g_ykd = 0.0f;
    float g_at = 0.0f;
    float g_ab = 0.0f;
    float g_aL = 0.0f;
    float g_aW = 0.0f;

    for (int tc = T_ctrl - 1; tc >= 0; --tc) {
        const int64_t base_tc = (int64_t)b * T_ctrl + tc;
        float sv_tgt[10], yw_tgt[4];
        float g_sv_tgt[10] = {0.0f};
        float g_yw_tgt[4] = {0.0f};
        #pragma unroll
        for (int i = 0; i < 10; ++i) sv_tgt[i] = servo_des[base_tc * 10 + i];
        #pragma unroll
        for (int i = 0; i < 4; ++i) yw_tgt[i] = yaw_des[base_tc * 4 + i];

        // Inject upstream trajectory gradients at end of control step tc
        if (grad_x_traj != nullptr) {
            for (int i = 0; i < 70; ++i) bar_cur[(int64_t)(AD_SO_X + i) * S + b] += grad_x_traj[base_tc * 70 + i];
        }
        if (grad_v_traj != nullptr) {
            for (int i = 0; i < 60; ++i) bar_cur[(int64_t)(AD_SO_V + i) * S + b] += grad_v_traj[base_tc * 60 + i];
        }
        if (grad_sv_traj != nullptr) {
            for (int i = 0; i < 10; ++i) bar_cur[(int64_t)(AD_SO_SV + i) * S + b] += grad_sv_traj[base_tc * 10 + i];
        }

        for (int sub = substeps_per_ctrl - 1; sub >= 0; --sub) {
            const int sub_idx = tc * substeps_per_ctrl + sub;
            const float* st_k = tape_state + (int64_t)sub_idx * state_slice;
            const float* st_n = tape_state + (int64_t)(sub_idx + 1) * state_slice;
            const float* chol_k = tape_chol + (int64_t)sub_idx * chol_slice;

            auto LK = [&](int off) -> float { return st_k[(int64_t)off * S + b]; };
            auto LN = [&](int off) -> float { return st_n[(int64_t)off * S + b]; };
            auto BCUR = [&](int off) -> float { return bar_cur[(int64_t)off * S + b]; };
            auto BPREV_SET = [&](int off, float val) { bar_prev[(int64_t)off * S + b] = val; };
            auto BPREV_ADD = [&](int off, float val) { bar_prev[(int64_t)off * S + b] += val; };

            // Zero bar_prev for this backward substep
            for (int i = 0; i < AD_STATE_FLOATS; ++i) bar_prev[(int64_t)i * S + b] = 0.0f;

            // -------------------------------------------------------------------
            // Phase B1 & B2: Pull back SE(3) integration & IFT solve S_s * lam = bar_v_tot
            // -------------------------------------------------------------------
            for (int s = 0; s < 5; ++s) {
                float rhs12[12];
                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const int p = 2 * s + pair;
                    float bx[7], bv[6], qk[4], vn[6];
                    #pragma unroll
                    for (int i = 0; i < 7; ++i) bx[i] = BCUR(AD_SO_X + p * 7 + i);
                    #pragma unroll
                    for (int i = 0; i < 6; ++i) {
                        bv[i] = BCUR(AD_SO_V + p * 6 + i);
                        vn[i] = LN(AD_SO_V + p * 6 + i);
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) qk[i] = LK(AD_SO_X + p * 7 + 3 + i);

                    // Linear pose integration pullback: p_next = p_k + h * vn_lin
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        BPREV_SET(AD_SO_X + p * 7 + i, bx[i]);
                        rhs12[pair * 6 + i] = bv[i] + h * bx[i];
                    }

                    // Quaternion integration pullback: q_next = normalize(exp(h * vn_ang) * q_k)
                    float o[3] = {0.5f * h * vn[3], 0.5f * h * vn[4], 0.5f * h * vn[5]};
                    float t2 = o[0] * o[0] + o[1] * o[1] + o[2] * o[2];
                    float th = sqrtf(t2);
                    float sc = (th < 1e-4f) ? (1.0f - t2 * (1.0f / 6.0f)) : (sinf(th) / th);
                    float eq[4] = {o[0] * sc, o[1] * sc, o[2] * sc, cosf(th)};
                    float qn[4]; qmulf(eq, qk, qn);
                    float n2_q = qn[0] * qn[0] + qn[1] * qn[1] + qn[2] * qn[2] + qn[3] * qn[3];
                    float inv_n = rsqrtf(fmaxf(n2_q, 1e-24f));
                    float qout[4] = {qn[0] * inv_n, qn[1] * inv_n, qn[2] * inv_n, qn[3] * inv_n};

                    float dot_gq = bx[3] * qout[0] + bx[4] * qout[1] + bx[5] * qout[2] + bx[6] * qout[3];
                    float bar_qn[4] = {
                        inv_n * (bx[3] - dot_gq * qout[0]),
                        inv_n * (bx[4] - dot_gq * qout[1]),
                        inv_n * (bx[5] - dot_gq * qout[2]),
                        inv_n * (bx[6] - dot_gq * qout[3])
                    };
                    float bar_eq[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float bar_qk[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    qmulf_bwd(eq, qk, bar_qn, bar_eq, bar_qk);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) BPREV_SET(AD_SO_X + p * 7 + 3 + i, bar_qk[i]);

                    float bar_o[3] = {0.0f, 0.0f, 0.0f};
                    qexp_half_bwd(o, bar_eq, bar_o);
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        rhs12[pair * 6 + 3 + i] = bv[3 + i] + 0.5f * h * bar_o[i];
                    }
                }

                // Exact IFT adjoint solve using cached forward Cholesky factor!
                const float* L_seg_base = chol_k + ((int64_t)(s * 90) * S + b);
                ad_chol_solve_only_soa(L_seg_base, S, rhs12);

                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const int p = 2 * s + pair;
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) {
                        lam_ws[(int64_t)(p * 6 + c) * S + b] = rhs12[pair * 6 + c];
                    }
                }
            }

            // -------------------------------------------------------------------
            // Phase B3: Inertial term pullback (v_k, mass_scale, alpha_t, alpha_L)
            // -------------------------------------------------------------------
            const float ray = 1.0f + rayleigh_alpha * h;
            const float u_dm[6] = {
                1.0f, 1.0f, 1.0f,
                c_rom_ad.plate_inertia[0] * (1.0f / 0.28f),
                c_rom_ad.plate_inertia[1] * (1.0f / 0.28f),
                c_rom_ad.plate_inertia[2] * (1.0f / 0.28f)
            };
            for (int p = 0; p < 10; ++p) {
                const float m_plate_base = LP(AD_PO_PMASS + p) + m_strip_delta;
                const float m_p = m_plate_base * mass_scale;
                float bar_mp = 0.0f;
                float bar_dIw = 0.0f;
                #pragma unroll
                for (int c = 0; c < 6; ++c) {
                    float lam_c = lam_ws[(int64_t)(p * 6 + c) * S + b];
                    float vk_c = LK(AD_SO_V + p * 6 + c);
                    float vn_c = LN(AD_SO_V + p * 6 + c);
                    float gc = (c == 2) ? (-9.81f * h) : 0.0f;
                    bool is_iw = (c == 3 || c == 5);
                    float raw_dm = u_dm[c] * m_p + (is_iw ? dI_w : 0.0f);
                    float dm_c = is_iw ? fmaxf(raw_dm, 1e-6f) : raw_dm;
                    BPREV_ADD(AD_SO_V + p * 6 + c, dm_c * lam_c);
                    float term_c = lam_c * (vk_c + gc - ray * vn_c);
                    if (!is_iw || raw_dm > 1e-6f) {
                        bar_mp += u_dm[c] * term_c;
                        if (is_iw) bar_dIw += term_c;
                    }
                }
                g_mass += bar_mp * m_plate_base;
                if (mf_on) {
                    g_at += bar_mp * (mass_scale * m_strip_lumped * c_mf_ad.d_sm_ratio[0]);
                    g_ab += bar_mp * (mass_scale * m_strip_lumped * c_mf_ad.d_sm_ratio[1]);
                    g_aL += bar_mp * (mass_scale * m_strip_lumped * c_mf_ad.d_sm_ratio[2]);
                    g_aW += bar_dIw * (4.0f * wheel_mass_kg * (c_mf_ad.wheel_y0_m * c_mf_ad.wheel_y0_m) * alpha_W);
                } else {
                    g_at += bar_mp * (mass_scale * m_strip_lumped * alpha_L);
                    g_aL += bar_mp * (mass_scale * m_strip_lumped * alpha_t);
                }
            }

            // -------------------------------------------------------------------
            // Phase B4: Inter-segment 4 Yaw Joints VJP (plates 1..8)
            // -------------------------------------------------------------------
            for (int j = 0; j < 4; ++j) {
                const int pa = 2 * j + 1;
                const int pb = 2 * j + 2;
                float xa[7], xbp[7], va[6], vbp[6], Rpa[9], Rpb[9];
                float la[6], lb[6];
                #pragma unroll
                for (int i = 0; i < 7; ++i) {
                    xa[i] = LK(AD_SO_X + pa * 7 + i);
                    xbp[i] = LK(AD_SO_X + pb * 7 + i);
                }
                #pragma unroll
                for (int i = 0; i < 6; ++i) {
                    va[i] = LK(AD_SO_V + pa * 6 + i);
                    vbp[i] = LK(AD_SO_V + pb * 6 + i);
                    la[i] = lam_ws[(int64_t)(pa * 6 + i) * S + b];
                    lb[i] = lam_ws[(int64_t)(pb * 6 + i) * S + b];
                }
                qmatf(xa + 3, Rpa);
                qmatf(xbp + 3, Rpb);

                // Forward recompute
                float arm[3]; qrotf(xa + 3, c_rom_ad.conn_arm, arm);
                float sep[3] = {xbp[0] - xa[0], xbp[1] - xa[1], xbp[2] - xa[2]};
                float err[3] = {sep[0] - arm[0], sep[1] - arm[1], sep[2] - arm[2]};
                float cr[3]; cross3f(va + 3, sep, cr);
                float relv[3] = {vbp[0] - va[0] - cr[0], vbp[1] - va[1] - cr[1], vbp[2] - va[2] - cr[2]};
                float frc[3] = {
                    -10000.0f * err[0] - 10.0f * relv[0],
                    -10000.0f * err[1] - 10.0f * relv[1],
                    -10000.0f * err[2] - 10.0f * relv[2]
                };

                float r00 = Rpa[0] * Rpb[0] + Rpa[3] * Rpb[3] + Rpa[6] * Rpb[6];
                float r10 = Rpa[1] * Rpb[0] + Rpa[4] * Rpb[3] + Rpa[7] * Rpb[6];
                float yaw_cur = atan2f(r10, r00);
                float axis[3] = {Rpa[2], Rpa[5], Rpa[8]};
                float axis_b[3] = {Rpb[2], Rpb[5], Rpb[8]};
                float omega[3] = {vbp[3] - va[3], vbp[4] - va[4], vbp[5] - va[5]};
                float rate = dot3f(omega, axis);

                float raw_yt = yaw_kp * (yw_tgt[j] - yaw_cur) - yaw_kd * rate;
                float sgn_yt = (raw_yt > 0.0f) ? 1.0f : ((raw_yt < 0.0f) ? -1.0f : 0.0f);
                float abs_ryt = fabsf(raw_yt);
                float yt_db = sgn_yt * fmaxf(abs_ryt - yaw_sf, 0.0f);
                float yt1 = fminf(fmaxf(yt_db, -yaw_tlim), yaw_tlim);
                bool cap_on = (yaw_slim > 0.0f) && (yt1 * rate > 0.0f);
                float cap_raw = 1.0f - fabsf(rate) / fmaxf(yaw_slim, 1e-6f);
                float cap = yaw_tlim * fminf(fmaxf(cap_raw, 0.0f), 1.0f);
                float yt = cap_on ? fminf(fmaxf(yt1, -cap), cap) : yt1;

                // Reverse mode of yaw joint wrenches:
                // ext_pa += [-frc, -(tf + tq)], ext_pb += [frc, tq] (scaled by h in rhs)
                float bar_frc[3] = {h * (lb[0] - la[0]), h * (lb[1] - la[1]), h * (lb[2] - la[2])};
                float bar_tf[3] = {-h * la[3], -h * la[4], -h * la[5]};
                float bar_tq[3] = {h * (lb[3] - la[3]), h * (lb[4] - la[4]), h * (lb[5] - la[5])};

                float bar_axis[3] = {0.0f, 0.0f, 0.0f};
                float bar_axis_b[3] = {0.0f, 0.0f, 0.0f};
                float bar_omega[3] = {0.0f, 0.0f, 0.0f};
                float bar_rate = 0.0f;

                // tq = yt * axis + 20 * cross(axis_b, axis) - 0.1 * (omega - axis * rate)
                float bar_yt = dot3f(bar_tq, axis);
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    bar_axis[c] += (yt + 0.1f * rate) * bar_tq[c];
                    bar_omega[c] += -0.1f * bar_tq[c];
                }
                bar_rate += 0.1f * dot3f(bar_tq, axis);
                if (crank_work && g_work_env != 0.0f) {
                    float dw_y = yt * (rate * h);
                    float bar_dwy = g_work_env * (dw_y * rsqrtf(dw_y * dw_y + 1e-12f));
                    bar_yt += bar_dwy * (rate * h);
                    bar_rate += bar_dwy * (yt * h);
                }
                float bar_tq20[3] = {20.0f * bar_tq[0], 20.0f * bar_tq[1], 20.0f * bar_tq[2]};
                cross3f_bwd(axis_b, axis, bar_tq20, bar_axis_b, bar_axis);

                // Pull back yt(yt1, cap)
                float bar_yt1 = 0.0f;
                if (cap_on) {
                    if (yt1 > cap) {
                        float bar_cap = bar_yt;
                        if (cap_raw > 0.0f && cap_raw < 1.0f) {
                            float sgn_r = (rate >= 0.0f) ? 1.0f : -1.0f;
                            bar_rate += bar_cap * (-yaw_tlim / yaw_slim) * sgn_r;
                        }
                    } else if (yt1 < -cap) {
                        float bar_cap = -bar_yt;
                        if (cap_raw > 0.0f && cap_raw < 1.0f) {
                            float sgn_r = (rate >= 0.0f) ? 1.0f : -1.0f;
                            bar_rate += bar_cap * (-yaw_tlim / yaw_slim) * sgn_r;
                        }
                    } else {
                        bar_yt1 = bar_yt;
                    }
                } else {
                    bar_yt1 = bar_yt;
                }
                float bar_yt_db = (fabsf(yt_db) < yaw_tlim) ? bar_yt1 : 0.0f;
                float bar_raw_yt = (abs_ryt > yaw_sf) ? bar_yt_db : 0.0f;

                g_ykp += bar_raw_yt * (yw_tgt[j] - yaw_cur);
                g_ykd += -bar_raw_yt * rate;
                g_yw_tgt[j] += bar_raw_yt * yaw_kp;
                float bar_yaw_cur = -bar_raw_yt * yaw_kp;
                bar_rate += -bar_raw_yt * yaw_kd;

                // rate = dot(omega, axis)
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    bar_omega[c] += bar_rate * axis[c];
                    bar_axis[c] += bar_rate * omega[c];
                }
                // omega = vbp_ang - va_ang
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    BPREV_ADD(AD_SO_V + pb * 6 + 3 + c, bar_omega[c]);
                    BPREV_ADD(AD_SO_V + pa * 6 + 3 + c, -bar_omega[c]);
                }

                // yaw_cur = atan2(r10, r00)
                float denom_y = fmaxf(r00 * r00 + r10 * r10, 1e-12f);
                float bar_r10 = bar_yaw_cur * (r00 / denom_y);
                float bar_r00 = -bar_yaw_cur * (r10 / denom_y);

                float bar_Rpa[9] = {0.0f};
                float bar_Rpb[9] = {0.0f};
                bar_Rpa[0] += bar_r00 * Rpb[0]; bar_Rpa[3] += bar_r00 * Rpb[3]; bar_Rpa[6] += bar_r00 * Rpb[6];
                bar_Rpb[0] += bar_r00 * Rpa[0]; bar_Rpb[3] += bar_r00 * Rpa[3]; bar_Rpb[6] += bar_r00 * Rpa[6];
                bar_Rpa[1] += bar_r10 * Rpb[0]; bar_Rpa[4] += bar_r10 * Rpb[3]; bar_Rpa[7] += bar_r10 * Rpb[6];
                bar_Rpb[0] += bar_r10 * Rpa[1]; bar_Rpb[3] += bar_r10 * Rpa[4]; bar_Rpb[6] += bar_r10 * Rpa[7];
                bar_Rpa[2] += bar_axis[0]; bar_Rpa[5] += bar_axis[1]; bar_Rpa[8] += bar_axis[2];
                bar_Rpb[2] += bar_axis_b[0]; bar_Rpb[5] += bar_axis_b[1]; bar_Rpb[8] += bar_axis_b[2];

                // tf = cross(sep, frc)
                float bar_sep[3] = {0.0f, 0.0f, 0.0f};
                cross3f_bwd(sep, frc, bar_tf, bar_sep, bar_frc);

                // frc = -10000 * (sep - arm) - 10 * relv
                float bar_arm[3] = {10000.0f * bar_frc[0], 10000.0f * bar_frc[1], 10000.0f * bar_frc[2]};
                float bar_relv[3] = {-10.0f * bar_frc[0], -10.0f * bar_frc[1], -10.0f * bar_frc[2]};
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    bar_sep[c] += -10000.0f * bar_frc[c];
                    BPREV_ADD(AD_SO_V + pb * 6 + c, bar_relv[c]);
                    BPREV_ADD(AD_SO_V + pa * 6 + c, -bar_relv[c]);
                }
                // relv = vbp_lin - va_lin - cross(va_ang, sep)
                float neg_bar_relv[3] = {-bar_relv[0], -bar_relv[1], -bar_relv[2]};
                float bar_va_ang[3] = {0.0f, 0.0f, 0.0f};
                cross3f_bwd(va + 3, sep, neg_bar_relv, bar_va_ang, bar_sep);
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    BPREV_ADD(AD_SO_V + pa * 6 + 3 + c, bar_va_ang[c]);
                    BPREV_ADD(AD_SO_X + pb * 7 + c, bar_sep[c]);
                    BPREV_ADD(AD_SO_X + pa * 7 + c, -bar_sep[c]);
                }

                float bar_qa[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float bar_qb[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float dummy_v[3] = {0.0f, 0.0f, 0.0f};
                qrotf_bwd(xa + 3, c_rom_ad.conn_arm, bar_arm, bar_qa, dummy_v);
                qmatf_bwd(xa + 3, bar_Rpa, bar_qa);
                qmatf_bwd(xbp + 3, bar_Rpb, bar_qb);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    BPREV_ADD(AD_SO_X + pa * 7 + 3 + i, bar_qa[i]);
                    BPREV_ADD(AD_SO_X + pb * 7 + 3 + i, bar_qb[i]);
                }
            }

            // -------------------------------------------------------------------
            // Phase B5: Per-segment VJP (Servos, Tendons, Stop-Gap, Wheels, Strips)
            // -------------------------------------------------------------------
            for (int s = 0; s < 5; ++s) {
                const int p0 = 2 * s;
                const int p1 = 2 * s + 1;

                float x0[7], x1[7], v0[6], v1[6], vn0[6], vn1[6], l0[6], l1[6];
                float R0[9], R1[9];
                #pragma unroll
                for (int i = 0; i < 7; ++i) {
                    x0[i] = LK(AD_SO_X + p0 * 7 + i);
                    x1[i] = LK(AD_SO_X + p1 * 7 + i);
                }
                #pragma unroll
                for (int i = 0; i < 6; ++i) {
                    v0[i] = LK(AD_SO_V + p0 * 6 + i);
                    v1[i] = LK(AD_SO_V + p1 * 6 + i);
                    vn0[i] = LN(AD_SO_V + p0 * 6 + i);
                    vn1[i] = LN(AD_SO_V + p1 * 6 + i);
                    l0[i] = lam_ws[(int64_t)(p0 * 6 + i) * S + b];
                    l1[i] = lam_ws[(int64_t)(p1 * 6 + i) * S + b];
                }
                qmatf(x0 + 3, R0);
                qmatf(x1 + 3, R1);

                float bx0[7] = {0.0f}, bx1[7] = {0.0f};
                float bv0[6] = {0.0f}, bv1[6] = {0.0f};
                float bR0[9] = {0.0f}, bR1[9] = {0.0f};

                // B5a. Forward recompute of 2 tendon servos
                float sv_in[2], sv_next[2], sv_vel[2], takeup[2];
                float sv_chord0[2], sv_lever[2], sv_tsum[2], sv_load[2];
                float sv_raw_err[2], sv_inc0[2], sv_derate[2];
                const float takeup_off = guide_d - horn_r;
                const float max_inc = sv_slim * h;

                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const int p = p0 + pair;
                    float sv = LK(AD_SO_SV + p);
                    sv_in[pair] = sv;
                    float chord0 = fmaxf(sqrtf(guide_d * guide_d + horn_r * horn_r - 2.0f * guide_d * horn_r * cosf(sv)), 1e-7f);
                    sv_chord0[pair] = chord0;
                    float lever;
                    if (crank_mode) {
                        lever = fminf(horn_r * guide_d * fabsf(sinf(sv)) / chord0, horn_r);
                    } else {
                        lever = (sv <= alpha_wrap) ? (horn_r * guide_d * fabsf(sinf(sv)) / chord0) : horn_r;
                    }
                    sv_lever[pair] = lever;
                    float tsum = LK(AD_SO_TEN + s * 4 + 2 * pair) + LK(AD_SO_TEN + s * 4 + 2 * pair + 1);
                    sv_tsum[pair] = tsum;
                    float load = tsum * lever * exp_cap;
                    sv_load[pair] = load;
                    float raw_err = sv_tgt[p] - sv;
                    sv_raw_err[pair] = raw_err;
                    float sgn_e = (raw_err > 0.0f) ? 1.0f : ((raw_err < 0.0f) ? -1.0f : 0.0f);
                    float eff_err = sgn_e * fmaxf(fabsf(raw_err) - sv_db, 0.0f);
                    float inc0 = fminf(fmaxf(eff_err, -max_inc), max_inc);
                    sv_inc0[pair] = inc0;
                    float derate = (inc0 > 0.0f) ? fminf(fmaxf(1.0f - load / sv_tlim, 0.0f), 1.0f) : 1.0f;
                    sv_derate[pair] = derate;
                    float inc = inc0 * derate;
                    sv_vel[pair] = inc * inv_h;
                    float svn = sv + inc;
                    sv_next[pair] = svn;
                    float chord1 = sqrtf(fmaxf(guide_d * guide_d + horn_r * horn_r - 2.0f * guide_d * horn_r * cosf(svn), 1e-12f));
                    if (crank_mode) {
                        takeup[pair] = chord1 - takeup_off;
                    } else {
                        float tbase = sqrtf(fmaxf(guide_d * guide_d - horn_r * horn_r, 0.0f));
                        takeup[pair] = ((svn <= alpha_wrap) ? chord1 : (tbase + horn_r * (svn - alpha_wrap))) - takeup_off;
                    }
                }

                // B5b. 4 Tendons + Stop-Gap VJP
                float bar_takeup[2] = {0.0f, 0.0f};
                float bar_sv_vel[2] = {0.0f, 0.0f};
                float bar_lever_work[2] = {0.0f, 0.0f};

                for (int k = 0; k < 4; ++k) {
                    const int pair = k >> 1;
                    float ar[3], br[3];
                    qrotf(x0 + 3, c_rom_ad.anchors[k], ar);
                    qrotf(x1 + 3, c_rom_ad.guides[k], br);
                    float delta[3] = {x1[0] + br[0] - x0[0] - ar[0], x1[1] + br[1] - x0[1] - ar[1], x1[2] + br[2] - x0[2] - ar[2]};
                    float len = norm3f(delta);
                    float inv_l = 1.0f / fmaxf(len, 1e-8f);
                    float dir[3] = {delta[0] * inv_l, delta[1] * inv_l, delta[2] * inv_l};
                    float cra[3], crb[3];
                    cross3f(v0 + 3, ar, cra);
                    cross3f(v1 + 3, br, crb);
                    float dv[3] = {(v1[0] + crb[0]) - (v0[0] + cra[0]), (v1[1] + crb[1]) - (v0[1] + cra[1]), (v1[2] + crb[2]) - (v0[2] + cra[2])};
                    float rest = ten_rest_base - takeup[pair];
                    float ext = len - rest;
                    if (ext < 0.0f) continue;

                    float raw_ten = k_ten * ext + c_eff * dot3f(dv, dir);
                    if (raw_ten <= 0.0f) continue;

                    float sv_v = sv_vel[pair];
                    float cap_fac = 1.0f;
                    float th_sv = 0.0f;
                    if (cap_mt > 0.0f && sv_v > 0.0f) {
                        th_sv = tanhf(sv_v / 0.35f);
                        cap_fac = expf(-cap_mt * th_sv);
                    }
                    float ten = raw_ten * cap_fac;
                    float frc[3] = {ten * dir[0], ten * dir[1], ten * dir[2]};

                    // Pull back wrenches & ten_{k+1} & differentiable tendon work
                    float bar_frc[3] = {h * (l0[0] - l1[0]), h * (l0[1] - l1[1]), h * (l0[2] - l1[2])};
                    float bar_ta[3] = {h * l0[3], h * l0[4], h * l0[5]};
                    float bar_tb[3] = {-h * l1[3], -h * l1[4], -h * l1[5]};
                    float bar_ar[3] = {0.0f, 0.0f, 0.0f};
                    float bar_br[3] = {0.0f, 0.0f, 0.0f};
                    cross3f_bwd(ar, frc, bar_ta, bar_ar, bar_frc);
                    cross3f_bwd(br, frc, bar_tb, bar_br, bar_frc);

                    float bar_ten = BCUR(AD_SO_TEN + s * 4 + k) + dot3f(bar_frc, dir);
                    if (g_work_env != 0.0f) {
                        float work_r = crank_work ? sv_lever[pair] : horn_r;
                        float dw = ten * (sv_v * h) * work_r;
                        float bar_dw = g_work_env * (dw * rsqrtf(dw * dw + 1e-12f));
                        bar_ten += bar_dw * (sv_v * h * work_r);
                        bar_sv_vel[pair] += bar_dw * (ten * h * work_r);
                        if (crank_work) {
                            bar_lever_work[pair] += bar_dw * (ten * sv_v * h);
                        }
                    }
                    float bar_dir[3] = {ten * bar_frc[0], ten * bar_frc[1], ten * bar_frc[2]};

                    float bar_raw_ten = bar_ten * cap_fac;
                    if (cap_mt > 0.0f && sv_v > 0.0f) {
                        float sech2 = fmaxf(1.0f - th_sv * th_sv, 0.0f);
                        bar_sv_vel[pair] += bar_ten * ten * (-cap_mt * sech2 / 0.35f);
                    }

                    float bar_len = bar_raw_ten * k_ten;
                    bar_takeup[pair] += bar_raw_ten * k_ten;
                    g_aL -= bar_raw_ten * (k_ten * 0.101f);
                    float bar_dv[3] = {
                        bar_raw_ten * c_eff * dir[0],
                        bar_raw_ten * c_eff * dir[1],
                        bar_raw_ten * c_eff * dir[2]
                    };
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) bar_dir[c] += bar_raw_ten * c_eff * dv[c];

                    // dv = (v1 + v1_ang x br) - (v0 + v0_ang x ar)
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        bv1[c] += bar_dv[c];
                        bv0[c] -= bar_dv[c];
                    }
                    float neg_bar_dv[3] = {-bar_dv[0], -bar_dv[1], -bar_dv[2]};
                    cross3f_bwd(v1 + 3, br, bar_dv, bv1 + 3, bar_br);
                    cross3f_bwd(v0 + 3, ar, neg_bar_dv, bv0 + 3, bar_ar);

                    // dir = delta / len, len = ||delta||
                    float dot_bd = dot3f(bar_dir, dir);
                    float bar_delta[3];
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        bar_delta[c] = bar_len * dir[c] + ((len > 1e-8f) ? (inv_l * (bar_dir[c] - dot_bd * dir[c])) : 0.0f);
                        bx1[c] += bar_delta[c];
                        bx0[c] -= bar_delta[c];
                        bar_br[c] += bar_delta[c];
                        bar_ar[c] -= bar_delta[c];
                    }
                    float dummy_v[3] = {0.0f, 0.0f, 0.0f};
                    qrotf_bwd(x0 + 3, c_rom_ad.anchors[k], bar_ar, bx0 + 3, dummy_v);
                    qrotf_bwd(x1 + 3, c_rom_ad.guides[k], bar_br, bx1 + 3, dummy_v);
                }

                // Stop-gap VJP
                {
                    float sep[3] = {x1[0] - x0[0], x1[1] - x0[1], x1[2] - x0[2]};
                    float axis[3] = {-R0[0], -R0[3], -R0[6]};
                    float gap = dot3f(sep, axis);
                    if (gap < stop_gap) {
                        float mag = 50000.0f * (stop_gap - gap);
                        float push[3] = {mag * axis[0], mag * axis[1], mag * axis[2]};
                        float bar_push[3] = {h * (l1[0] - l0[0]), h * (l1[1] - l0[1]), h * (l1[2] - l0[2])};
                        float bar_tp[3] = {-h * l0[3], -h * l0[4], -h * l0[5]};
                        float bar_sep[3] = {0.0f, 0.0f, 0.0f};
                        cross3f_bwd(sep, push, bar_tp, bar_sep, bar_push);
                        float bar_mag = dot3f(bar_push, axis);
                        float bar_gap = -50000.0f * bar_mag;
                        float bar_axis[3] = {
                            mag * bar_push[0] + bar_gap * sep[0],
                            mag * bar_push[1] + bar_gap * sep[1],
                            mag * bar_push[2] + bar_gap * sep[2]
                        };
                        #pragma unroll
                        for (int c = 0; c < 3; ++c) {
                            bar_sep[c] += bar_gap * axis[c];
                            bx1[c] += bar_sep[c];
                            bx0[c] -= bar_sep[c];
                        }
                        bR0[0] -= bar_axis[0]; bR0[3] -= bar_axis[1]; bR0[6] -= bar_axis[2];
                    }
                }

                // B5c. 4 ARPC Wheels VJP
                for (int wl = 0; wl < 4; ++wl) {
                    const int side = wl >> 1;
                    const int wid = p0 * 2 + wl;
                    const float* xp = (side == 0) ? x0 : x1;
                    const float* vp = (side == 0) ? v0 : v1;
                    const float* vnp = (side == 0) ? vn0 : vn1;
                    const float* lp = (side == 0) ? l0 : l1;
                    const float* Rpp = (side == 0) ? R0 : R1;
                    float* bxp = (side == 0) ? bx0 : bx1;
                    float* bvp = (side == 0) ? bv0 : bv1;
                    float* bRp = (side == 0) ? bR0 : bR1;

                    // Forward recompute of wheel kinematics & contact
                    float axle[3] = {Rpp[1], Rpp[4], Rpp[7]};
                    float rim_raw[3] = {-axle[0] * axle[2], -axle[1] * axle[2], 1.0f - axle[2] * axle[2]};
                    float rim_u[3]; unit3f(rim_raw, rim_u);
                    float rim[3] = {-wrad * rim_u[0], -wrad * rim_u[1], -wrad * rim_u[2]};

                    float mount_loc[3] = {
                        c_rom_ad.mounts[wid][0],
                        c_rom_ad.mounts[wid][1] * alpha_W,
                        c_rom_ad.mounts[wid][2]
                    };
                    float offset[3]; qrotf(xp + 3, mount_loc, offset);
                    float arm[3] = {offset[0] + rim[0], offset[1] + rim[1], offset[2] + rim[2]};
                    float cr[3]; cross3f(vp + 3, arm, cr);
                    float vel[3] = {vp[0] + cr[0], vp[1] + cr[1], vp[2] + cr[2]};

                    float up_g[3], fwd[3], lat[3], pen;
                    float up_raw[3] = {0.0f, 0.0f, 1.0f};
                    float fwd_raw[3] = {0.0f, 0.0f, 0.0f};
                    float wx = xp[0] + arm[0], wy = xp[1] + arm[1], wz = xp[2] + arm[2];
                    float z_g = 0.0f, dz_dx = 0.0f, dz_dy = 0.0f;
                    float d2z_dx2 = 0.0f, d2z_dxdy = 0.0f, d2z_dy2 = 0.0f;

                    if (flat_ground) {
                        up_g[0] = 0.0f; up_g[1] = 0.0f; up_g[2] = 1.0f;
                        fwd_raw[0] = -axle[1]; fwd_raw[1] = axle[0]; fwd_raw[2] = 0.0f;
                        unit3f(fwd_raw, fwd);
                        lat[0] = -fwd[1]; lat[1] = fwd[0]; lat[2] = 0.0f;
                        pen = -wz;
                    } else {
                        z_g = gg[0] * wx + gg[1] * wy;
                        dz_dx = gg[0]; dz_dy = gg[1];
                        if (gg[2] != 0.0f) {
                            float sx = sinf(gg[3] * wx), cx = cosf(gg[3] * wx);
                            float sy = sinf(gg[4] * wy), cy = cosf(gg[4] * wy);
                            z_g += gg[2] * sx * cy;
                            dz_dx += gg[2] * gg[3] * cx * cy;
                            dz_dy -= gg[2] * gg[4] * sx * sy;
                            d2z_dx2 = -gg[2] * gg[3] * gg[3] * sx * cy;
                            d2z_dxdy = -gg[2] * gg[3] * gg[4] * cx * sy;
                            d2z_dy2 = -gg[2] * gg[4] * gg[4] * sx * cy;
                        }
                        up_raw[0] = -dz_dx; up_raw[1] = -dz_dy; up_raw[2] = 1.0f;
                        unit3f(up_raw, up_g);
                        cross3f(up_g, axle, fwd_raw);
                        unit3f(fwd_raw, fwd);
                        cross3f(up_g, fwd, lat);
                        pen = (z_g - wz) * up_g[2];
                    }
                    float vn = flat_ground ? vel[2] : dot3f(up_g, vel);
                    float tv0 = dot3f(fwd, vel);
                    float tv1 = dot3f(lat, vel);

                    float sink_k = LK(AD_SO_SINK + wid);
                    float normal = 0.0f, new_rut = 0.0f, kn_tan = 0.0f, cn_tan = 0.0f;
                    float rut_rel = 0.0f, exp_rut = 1.0f, v_horiz = 0.0f;
                    float f_el = 0.0f, df_el = 0.0f, damp_raw = 1.0f;
                    float pen_pm1 = 0.0f, pen_pm2 = 0.0f;
                    bool active = false, in_c = false, is_u = false;

                    if (contact_model_id == 0) {
                        float raw_n = ground_kn * pen - ground_cn * vn;
                        active = (pen > 0.0f) && (raw_n > 0.0f) && (ground_contact != 0);
                        if (active) { normal = raw_n; kn_tan = ground_kn; cn_tan = ground_cn; }
                    } else if (ground_contact != 0) {
                        v_horiz = sqrtf(tv0 * tv0 + tv1 * tv1 + 1e-24f);
                        float pen_pos = fmaxf(pen, 0.0f);
                        if (env_unload_r > 1.0f) {
                            exp_rut = expf(-v_horiz * h / fmaxf(ground_rut_relax_m, 1e-6f));
                            rut_rel = sink_k * exp_rut;
                            new_rut = fmaxf(rut_rel, (1.0f - 1.0f / env_unload_r) * pen_pos);
                        }
                        in_c = (pen > rut_rel) && (pen > 0.0f);
                        if (in_c) {
                            pen_pm1 = (ground_soil_exp == 1.5f) ? sqrtf(pen) : powf(pen, ground_soil_exp - 1.0f);
                            pen_pm2 = pen_pm1 / pen;
                            float virgin_el = env_hc_k * pen * pen_pm1;
                            if (env_unload_r > 1.0f) {
                                float dpen = fmaxf(pen - rut_rel, 0.0f);
                                float unload_el = env_unload_r * env_hc_k * dpen * pen_pm1;
                                is_u = unload_el < virgin_el;
                                f_el = is_u ? unload_el : virgin_el;
                                df_el = is_u
                                    ? (env_unload_r * env_hc_k * (pen_pm1 + (ground_soil_exp - 1.0f) * dpen * pen_pm2))
                                    : (ground_soil_exp * env_hc_k * pen_pm1);
                            } else {
                                f_el = virgin_el;
                                df_el = ground_soil_exp * env_hc_k * pen_pm1;
                            }
                        }
                        damp_raw = 1.0f - ground_hc_alpha * vn;
                        if (in_c && damp_raw > 0.0f) {
                            normal = f_el * damp_raw;
                            kn_tan = df_el * damp_raw;
                            cn_tan = ground_hc_alpha * f_el;
                        }
                        active = (normal > 0.0f);
                    }

                    // Incoming state cotangents for wheel wid
                    float b_sp_n = BCUR(AD_SO_SPIN + wid);
                    float b_mem_n[3] = {
                        BCUR(AD_SO_MEM + wid * 3 + 0),
                        BCUR(AD_SO_MEM + wid * 3 + 1),
                        BCUR(AD_SO_MEM + wid * 3 + 2)
                    };
                    float b_play_n = BCUR(AD_SO_RPLAY + wid);
                    float b_sink_n = BCUR(AD_SO_SINK + wid);

                    float sp = LK(AD_SO_SPIN + wid);
                    float play = LK(AD_SO_RPLAY + wid);
                    float omega_min = (env_backlash > 0.0f) ? (-play * inv_h) : 0.0f;

                    float bar_normal = 0.0f, bar_kn_tan = 0.0f, bar_cn_tan = 0.0f;
                    float bar_new_rut = b_sink_n;
                    float bar_tv0 = 0.0f, bar_tv1 = 0.0f, bar_vn = 0.0f;
                    float bar_fwd[3] = {0.0f, 0.0f, 0.0f};
                    float bar_lat[3] = {0.0f, 0.0f, 0.0f};
                    float bar_up_g[3] = {0.0f, 0.0f, 0.0f};
                    float bar_axle[3] = {0.0f, 0.0f, 0.0f};
                    float bar_rim[3] = {0.0f, 0.0f, 0.0f};
                    float bar_offset[3] = {0.0f, 0.0f, 0.0f};
                    float bar_arm[3] = {0.0f, 0.0f, 0.0f};
                    float bar_sp_prev = 0.0f, bar_play_prev = 0.0f, bar_omega_min = 0.0f;

                    if (active) {
                        float mem[3] = {
                            LK(AD_SO_MEM + wid * 3 + 0),
                            LK(AD_SO_MEM + wid * 3 + 1),
                            LK(AD_SO_MEM + wid * 3 + 2)
                        };
                        float m0 = dot3f(fwd, mem);
                        float m1 = dot3f(lat, mem);
                        float b0 = -wstiff * m0 - wgain * tv0;
                        float b1 = -wstiff * m1 - wgain * tv1;
                        float limit = env_roll * normal * wrad + env_clutch_drag;

                        float n_drive = inv_dt_I * sp - wrad * b0;
                        float sgn_nd = (n_drive > 0.0f) ? 1.0f : ((n_drive < 0.0f) ? -1.0f : 0.0f);
                        float om1_raw = sgn_nd * fmaxf(fabsf(n_drive) - limit, 0.0f) / denom_coup;
                        float om1 = fmaxf(om1_raw, omega_min);
                        float f0_pre = b0 + wgain * wrad * om1;
                        float f1_pre = b1;

                        float stribeck = 1.0f;
                        float ds0_st = tv0 - wrad * om1;
                        float vs2_st = 0.0f;
                        if (env_static_mu_r > 1.0f) {
                            vs2_st = (ds0_st * ds0_st + tv1 * tv1) / (0.03f * 0.03f);
                            stribeck = 1.0f + (env_static_mu_r - 1.0f) * expf(-vs2_st);
                        }
                        float cap_fwd = wheel_mu * stribeck * normal;
                        float cap_lat = (wheel_mu * env_mu_lat_r) * stribeck * normal;
                        bool has_n = (cap_fwd > 1e-12f) && (cap_lat > 1e-12f);
                        float u_e = has_n ? (f0_pre / cap_fwd) : 0.0f;
                        float v_e = has_n ? (f1_pre / cap_lat) : 0.0f;
                        float ell = has_n ? hypotf(u_e, v_e) : 0.0f;
                        bool sliding = (!has_n) || (ell > 1.0f);
                        float scale = has_n ? fminf(1.0f, 1.0f / fmaxf(ell, 1e-12f)) : 0.0f;
                        float f0 = f0_pre * scale;
                        float f1 = f1_pre * scale;

                        float n_ds = inv_dt_I * sp - wrad * f0;
                        float sgn_nds = (n_ds > 0.0f) ? 1.0f : ((n_ds < 0.0f) ? -1.0f : 0.0f);
                        float om2_raw = sgn_nds * fmaxf(fabsf(n_ds) - limit, 0.0f) / denom_sat;
                        float om2 = fmaxf(om2_raw, omega_min);
                        float reaction = inv_dt_I * (om2 - sp) + wrad * f0;
                        float sl0 = tv0 - wrad * om2, sl1 = tv1;
                        float nm0 = sliding ? -(f0 + wdamp * sl0) * (1.0f / wstiff) : (m0 + h * sl0);
                        float nm1 = sliding ? -(f1 + wdamp * sl1) * (1.0f / wstiff) : (m1 + h * sl1);

                        float f_rut = 0.0f, c_rut = 0.0f, th_l = 0.0f;
                        if (env_rut_lat_k > 0.0f && new_rut > 0.0f) {
                            th_l = tanhf(tv1 / 0.02f);
                            float ra = has_n ? new_rut : 0.0f;
                            f_rut = -(env_rut_lat_k * ra) * th_l;
                            c_rut = (env_rut_lat_k * ra / 0.02f) * fmaxf(1.0f - th_l * th_l, 0.0f);
                        }
                        float f1_tot = f1 + f_rut;

                        float piv_cap = 0.0f, th_z = 0.0f, c_piv = 0.0f;
                        if (env_patch_r > 0.0f && wheel_pivot_mu > 0.0f) {
                            piv_cap = (2.0f / 3.0f) * wheel_pivot_mu * env_patch_r * normal;
                            th_z = tanhf(vp[5] / 0.15f);
                            c_piv = (piv_cap / 0.15f) * fmaxf(1.0f - th_z * th_z, 0.0f);
                        }

                        bool free_r = (fabsf(n_ds) > limit) && (om2 > omega_min);
                        float ct_coeff = free_r ? (wgain * (denom_sat / denom_coup)) : wgain;
                        float ct_fwd = ct_coeff * scale;
                        float ct_lat = wgain * scale + c_rut;

                        // Reverse through wrench + implicit contact scalar contraction
                        float Fw[3] = {
                            f0 * fwd[0] + f1_tot * lat[0] + normal * up_g[0],
                            f0 * fwd[1] + f1_tot * lat[1] + normal * up_g[1],
                            f0 * fwd[2] + f1_tot * lat[2] + normal * up_g[2]
                        };
                        float rt[3]; cross3f(rim, Fw, rt);
                        float rt_ax = dot3f(rt, axle);

                        float lam_f[3] = {h * lp[0], h * lp[1], h * lp[2]};
                        float lam_t[3] = {h * lp[3], h * lp[4], h * lp[5]};
                        float bar_tau_z = lam_t[2];
                        float bar_reaction = dot3f(lam_t, axle);
                        float bar_rt_ax = -dot3f(lam_t, axle);
                        float bar_rt[3] = {
                            lam_t[0] + bar_rt_ax * axle[0],
                            lam_t[1] + bar_rt_ax * axle[1],
                            lam_t[2] + bar_rt_ax * axle[2]
                        };
                        #pragma unroll
                        for (int c = 0; c < 3; ++c) {
                            bar_axle[c] += (reaction - rt_ax) * lam_t[c] + bar_rt_ax * rt[c];
                        }
                        float bar_Fw[3] = {lam_f[0], lam_f[1], lam_f[2]};
                        cross3f_bwd(offset, Fw, lam_t, bar_offset, bar_Fw);
                        cross3f_bwd(rim, Fw, bar_rt, bar_rim, bar_Fw);

                        float bar_f0 = dot3f(bar_Fw, fwd);
                        float bar_f1_tot = dot3f(bar_Fw, lat);
                        bar_normal += dot3f(bar_Fw, up_g);
                        #pragma unroll
                        for (int c = 0; c < 3; ++c) {
                            bar_fwd[c] += f0 * bar_Fw[c];
                            bar_lat[c] += f1_tot * bar_Fw[c];
                            bar_up_g[c] += normal * bar_Fw[c];
                        }

                        float bar_ct_fwd = 0.0f, bar_ct_lat = 0.0f, bar_c_piv = 0.0f;
                        if (implicit_contact) {
                            float cj0[3], cj1[3], cj2[3];
                            cross3f(arm, fwd, cj0); cross3f(arm, lat, cj1); cross3f(arm, up_g, cj2);
                            float j0[6] = {fwd[0], fwd[1], fwd[2], cj0[0], cj0[1], cj0[2]};
                            float j1[6] = {lat[0], lat[1], lat[2], cj1[0], cj1[1], cj1[2]};
                            float j2[6] = {up_g[0], up_g[1], up_g[2], cj2[0], cj2[1], cj2[2]};
                            float l0_w = 0.0f, u0_w = 0.0f, l1_w = 0.0f, u1_w = 0.0f, l2_w = 0.0f, u2_w = 0.0f;
                            #pragma unroll
                            for (int r = 0; r < 6; ++r) {
                                l0_w += lp[r] * j0[r]; u0_w += vnp[r] * j0[r];
                                l1_w += lp[r] * j1[r]; u1_w += vnp[r] * j1[r];
                                l2_w += lp[r] * j2[r]; u2_w += vnp[r] * j2[r];
                            }
                            bar_ct_fwd = h * l0_w * (tv0 - u0_w);
                            bar_ct_lat = h * l1_w * (tv1 - u1_w);
                            bar_cn_tan = h * l2_w * (vn - u2_w);
                            bar_kn_tan = -(h * h) * l2_w * u2_w;
                            bar_c_piv = h * lp[5] * (vp[5] - vnp[5]);

                            bar_tv0 += h * ct_fwd * l0_w;
                            bar_tv1 += h * ct_lat * l1_w;
                            bar_vn += h * cn_tan * l2_w;
                            bvp[5] += h * c_piv * lp[5];

                            float c_l0 = h * ct_fwd * (tv0 - u0_w);
                            float c_u0 = -(h * ct_fwd) * l0_w;
                            float c_l1 = h * ct_lat * (tv1 - u1_w);
                            float c_u1 = -(h * ct_lat) * l1_w;
                            float c_l2 = h * cn_tan * (vn - u2_w) - (h * h) * kn_tan * u2_w;
                            float c_u2 = -(h * cn_tan + h * h * kn_tan) * l2_w;

                            float bj0[6], bj1[6], bj2[6];
                            #pragma unroll
                            for (int r = 0; r < 6; ++r) {
                                bj0[r] = c_l0 * lp[r] + c_u0 * vnp[r];
                                bj1[r] = c_l1 * lp[r] + c_u1 * vnp[r];
                                bj2[r] = c_l2 * lp[r] + c_u2 * vnp[r];
                            }
                            #pragma unroll
                            for (int c = 0; c < 3; ++c) {
                                bar_fwd[c] += bj0[c];
                                bar_lat[c] += bj1[c];
                                bar_up_g[c] += bj2[c];
                            }
                            cross3f_bwd(arm, fwd, bj0 + 3, bar_arm, bar_fwd);
                            cross3f_bwd(arm, lat, bj1 + 3, bar_arm, bar_lat);
                            cross3f_bwd(arm, up_g, bj2 + 3, bar_arm, bar_up_g);
                        }

                        // Reverse state outputs
                        float bar_nm0 = dot3f(b_mem_n, fwd);
                        float bar_nm1 = dot3f(b_mem_n, lat);
                        #pragma unroll
                        for (int c = 0; c < 3; ++c) {
                            bar_fwd[c] += nm0 * b_mem_n[c];
                            bar_lat[c] += nm1 * b_mem_n[c];
                        }
                        float bar_om2 = b_sp_n;
                        float bar_scale = bar_ct_fwd * ct_coeff + bar_ct_lat * wgain;
                        float bar_c_rut = bar_ct_lat;

                        // Pivot torque & tangent
                        if (env_patch_r > 0.0f && wheel_pivot_mu > 0.0f) {
                            float sech2_z = fmaxf(1.0f - th_z * th_z, 0.0f);
                            float piv_s = (2.0f / 3.0f) * wheel_pivot_mu * env_patch_r;
                            float bar_piv_cap = -bar_tau_z * th_z + bar_c_piv * (sech2_z / 0.15f);
                            bar_normal += bar_piv_cap * piv_s;
                            bvp[5] += -bar_tau_z * (piv_cap * sech2_z / 0.15f)
                                    + bar_c_piv * (piv_cap / (0.15f * 0.15f)) * (-2.0f * th_z * sech2_z);
                        }

                        // Lateral rut bulldozing
                        float bar_f1 = bar_f1_tot;
                        if (env_rut_lat_k > 0.0f && new_rut > 0.0f && has_n) {
                            float sech2_l = fmaxf(1.0f - th_l * th_l, 0.0f);
                            bar_new_rut += -bar_f1_tot * (env_rut_lat_k * th_l) + bar_c_rut * (env_rut_lat_k / 0.02f) * sech2_l;
                            bar_tv1 += -bar_f1_tot * (env_rut_lat_k * new_rut / 0.02f) * sech2_l
                                     + bar_c_rut * (env_rut_lat_k * new_rut / (0.02f * 0.02f)) * (-2.0f * th_l * sech2_l);
                        }

                        // Ratchet play update
                        if (env_backlash > 0.0f) {
                            float p_cand = play + om2 * h;
                            if (p_cand > 0.0f && p_cand < env_backlash) {
                                bar_play_prev += b_play_n;
                                bar_om2 += h * b_play_n;
                            }
                        }

                        // Memory update (nm0, nm1)
                        float bar_m0 = 0.0f, bar_m1 = 0.0f;
                        float bar_sl0 = 0.0f, bar_sl1 = 0.0f;
                        if (sliding) {
                            bar_f0 += -bar_nm0 * (1.0f / wstiff);
                            bar_sl0 = -bar_nm0 * (wdamp / wstiff);
                            bar_f1 += -bar_nm1 * (1.0f / wstiff);
                            bar_sl1 = -bar_nm1 * (wdamp / wstiff);
                        } else {
                            bar_m0 = bar_nm0;
                            bar_sl0 = h * bar_nm0;
                            bar_m1 = bar_nm1;
                            bar_sl1 = h * bar_nm1;
                        }
                        bar_tv0 += bar_sl0;
                        bar_om2 += -wrad * bar_sl0;
                        bar_tv1 += bar_sl1;

                        // Reaction torque
                        bar_om2 += inv_dt_I * bar_reaction;
                        bar_sp_prev += -inv_dt_I * bar_reaction;
                        bar_f0 += wrad * bar_reaction;

                        // Second spin solve (om2)
                        float bar_limit = 0.0f;
                        if (om2_raw > omega_min) {
                            if (fabsf(n_ds) > limit) {
                                float bar_nds = bar_om2 / denom_sat;
                                bar_limit += bar_om2 * (-sgn_nds / denom_sat);
                                bar_sp_prev += inv_dt_I * bar_nds;
                                bar_f0 += -wrad * bar_nds;
                            }
                        } else {
                            bar_omega_min += bar_om2;
                        }

                        // Friction ellipse saturation
                        float bar_f0_pre = bar_f0 * scale;
                        float bar_f1_pre = bar_f1 * scale;
                        bar_scale += bar_f0 * f0_pre + bar_f1 * f1_pre;

                        float bar_stribeck = 0.0f;
                        if (has_n && ell > 1.0f) {
                            float bar_ell = -bar_scale / (ell * ell);
                            float bar_ue = bar_ell * (u_e / ell);
                            float bar_ve = bar_ell * (v_e / ell);
                            bar_f0_pre += bar_ue / cap_fwd;
                            bar_f1_pre += bar_ve / cap_lat;
                            float bar_cap_fwd = -bar_ue * (u_e / cap_fwd);
                            float bar_cap_lat = -bar_ve * (v_e / cap_lat);
                            g_wmu += bar_cap_fwd * (stribeck * normal) + bar_cap_lat * (env_mu_lat_r * stribeck * normal);
                            bar_stribeck = bar_cap_fwd * (wheel_mu * normal) + bar_cap_lat * (wheel_mu * env_mu_lat_r * normal);
                            bar_normal += bar_cap_fwd * (wheel_mu * stribeck) + bar_cap_lat * (wheel_mu * env_mu_lat_r * stribeck);
                        }

                        // Stribeck boost
                        float bar_om1 = wgain * wrad * bar_f0_pre;
                        if (env_static_mu_r > 1.0f && bar_stribeck != 0.0f) {
                            float c_st = bar_stribeck * (-(env_static_mu_r - 1.0f) * expf(-vs2_st)) * (2.0f / (0.03f * 0.03f));
                            bar_tv0 += c_st * ds0_st;
                            bar_om1 += -wrad * c_st * ds0_st;
                            bar_tv1 += c_st * tv1;
                        }

                        // First spin solve (om1)
                        float bar_b0 = bar_f0_pre;
                        float bar_b1 = bar_f1_pre;
                        if (om1_raw > omega_min) {
                            if (fabsf(n_drive) > limit) {
                                float bar_nd = bar_om1 / denom_coup;
                                bar_limit += bar_om1 * (-sgn_nd / denom_coup);
                                bar_sp_prev += inv_dt_I * bar_nd;
                                bar_b0 += -wrad * bar_nd;
                            }
                        } else {
                            bar_omega_min += bar_om1;
                        }

                        // limit, omega_min, b0, b1, m0, m1
                        bar_normal += bar_limit * (env_roll * wrad);
                        g_clutch += bar_limit;
                        if (env_backlash > 0.0f) bar_play_prev += -bar_omega_min * inv_h;

                        bar_m0 += -wstiff * bar_b0;
                        bar_tv0 += -wgain * bar_b0;
                        bar_m1 += -wstiff * bar_b1;
                        bar_tv1 += -wgain * bar_b1;

                        #pragma unroll
                        for (int c = 0; c < 3; ++c) {
                            BPREV_ADD(AD_SO_MEM + wid * 3 + c, bar_m0 * fwd[c] + bar_m1 * lat[c]);
                            bar_fwd[c] += bar_m0 * mem[c];
                            bar_lat[c] += bar_m1 * mem[c];
                        }
                    } else {
                        // Airborne wheel spin & play update
                        if (env_clutch_drag > 0.0f) {
                            float n_air = inv_dt_I * sp;
                            float sgn_na = (n_air > 0.0f) ? 1.0f : ((n_air < 0.0f) ? -1.0f : 0.0f);
                            float sp_raw = sgn_na * fmaxf(fabsf(n_air) - env_clutch_drag, 0.0f) / denom_sat;
                            float sp_new = fmaxf(sp_raw, omega_min);
                            float bar_sp_new = b_sp_n;
                            if (env_backlash > 0.0f) {
                                float p_cand = play + sp_new * h;
                                if (p_cand > 0.0f && p_cand < env_backlash) {
                                    bar_play_prev += b_play_n;
                                    bar_sp_new += h * b_play_n;
                                }
                            }
                            if (sp_raw > omega_min) {
                                if (fabsf(n_air) > env_clutch_drag) {
                                    bar_sp_prev += bar_sp_new * (inv_dt_I / denom_sat);
                                    g_clutch += bar_sp_new * (-sgn_na / denom_sat);
                                }
                            } else if (env_backlash > 0.0f) {
                                bar_play_prev += -bar_sp_new * inv_h;
                            }
                        } else {
                            bar_sp_prev += b_sp_n * coast_decay;
                            bar_play_prev += b_play_n;
                        }
                    }

                    BPREV_ADD(AD_SO_SPIN + wid, bar_sp_prev);
                    BPREV_ADD(AD_SO_RPLAY + wid, bar_play_prev);

                    // Pull back normal force & Bekker rut -> (pen, vn, tv0, tv1, sink_k)
                    float bar_pen = 0.0f;
                    float bar_rut_rel = 0.0f;
                    if (contact_model_id == 0) {
                        if (active) {
                            bar_pen += bar_normal * ground_kn;
                            bar_vn += -bar_normal * ground_cn;
                        }
                    } else if (ground_contact != 0) {
                        if (active) {
                            float bar_f_el = bar_normal * damp_raw + bar_cn_tan * ground_hc_alpha;
                            float bar_df_el = bar_kn_tan * damp_raw;
                            float bar_damp_raw = bar_normal * f_el + bar_kn_tan * df_el;
                            bar_vn += -bar_damp_raw * ground_hc_alpha;

                            float p_exp = ground_soil_exp;
                            float pen_pm3 = pen_pm2 / pen;
                            if (env_unload_r > 1.0f && is_u) {
                                float dpen = fmaxf(pen - rut_rel, 0.0f);
                                // f_el = U * K * dpen * pen^(p-1)
                                bar_pen += bar_f_el * (env_unload_r * env_hc_k * (pen_pm1 + (p_exp - 1.0f) * dpen * pen_pm2));
                                bar_rut_rel += bar_f_el * (-env_unload_r * env_hc_k * pen_pm1);
                                // df_el = U * K * (pen^(p-1) + (p-1)*dpen*pen^(p-2))
                                float d2_pen = env_unload_r * env_hc_k * (
                                    2.0f * (p_exp - 1.0f) * pen_pm2
                                    + (p_exp - 1.0f) * (p_exp - 2.0f) * dpen * pen_pm3
                                );
                                float d2_rut = -env_unload_r * env_hc_k * (p_exp - 1.0f) * pen_pm2;
                                bar_pen += bar_df_el * d2_pen;
                                bar_rut_rel += bar_df_el * d2_rut;
                            } else {
                                // f_el = K * pen^p, df_el = p * K * pen^(p-1)
                                bar_pen += bar_f_el * (p_exp * env_hc_k * pen_pm1);
                                bar_pen += bar_df_el * (p_exp * (p_exp - 1.0f) * env_hc_k * pen_pm2);
                            }
                        }
                        if (env_unload_r > 1.0f && bar_new_rut != 0.0f) {
                            float virgin_rut = (1.0f - 1.0f / env_unload_r) * fmaxf(pen, 0.0f);
                            if (rut_rel >= virgin_rut) {
                                bar_rut_rel += bar_new_rut;
                            } else if (pen > 0.0f) {
                                bar_pen += bar_new_rut * (1.0f - 1.0f / env_unload_r);
                            }
                        }
                        if (env_unload_r > 1.0f && bar_rut_rel != 0.0f) {
                            BPREV_ADD(AD_SO_SINK + wid, bar_rut_rel * exp_rut);
                            float inv_rel = h / fmaxf(ground_rut_relax_m, 1e-6f);
                            float bar_vh = bar_rut_rel * (-rut_rel * inv_rel);
                            bar_tv0 += bar_vh * (tv0 / v_horiz);
                            bar_tv1 += bar_vh * (tv1 / v_horiz);
                        }
                    }

                    // Early skip of kinematics pullback if all downstream sensitivities are zero
                    if (!active && bar_pen == 0.0f && bar_tv0 == 0.0f && bar_tv1 == 0.0f && bar_vn == 0.0f) {
                        continue;
                    }

                    // Pull back vel, vn, tv0, tv1, pen, ground frame, arm, rim, offset, axle
                    float bar_vel[3] = {
                        bar_tv0 * fwd[0] + bar_tv1 * lat[0],
                        bar_tv0 * fwd[1] + bar_tv1 * lat[1],
                        bar_tv0 * fwd[2] + bar_tv1 * lat[2]
                    };
                    if (flat_ground) {
                        bar_vel[2] += bar_vn;
                    } else {
                        #pragma unroll
                        for (int c = 0; c < 3; ++c) {
                            bar_vel[c] += bar_vn * up_g[c];
                            bar_up_g[c] += bar_vn * vel[c];
                        }
                    }
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        bar_fwd[c] += bar_tv0 * vel[c];
                        bar_lat[c] += bar_tv1 * vel[c];
                        bvp[c] += bar_vel[c];
                    }
                    // vel = vp_lin + cross(vp_ang, arm)
                    cross3f_bwd(vp + 3, arm, bar_vel, bvp + 3, bar_arm);

                    // pen & ground frame
                    if (flat_ground) {
                        // pen = -(xp[2] + arm[2])
                        bxp[2] -= bar_pen;
                        bar_arm[2] -= bar_pen;
                        // lat = (-fwd[1], fwd[0], 0)
                        bar_fwd[0] += bar_lat[1];
                        bar_fwd[1] -= bar_lat[0];
                        // fwd = unit(fwd_raw), fwd_raw = (-axle[1], axle[0], 0)
                        float bar_fwd_raw[3] = {0.0f, 0.0f, 0.0f};
                        unit3f_bwd(fwd_raw, fwd, bar_fwd, bar_fwd_raw);
                        bar_axle[0] += bar_fwd_raw[1];
                        bar_axle[1] -= bar_fwd_raw[0];
                    } else {
                        // pen = (z_g - wz) * up_g[2]
                        float bar_zg = bar_pen * up_g[2];
                        float bar_wz = -bar_pen * up_g[2];
                        bar_up_g[2] += bar_pen * (z_g - wz);
                        // lat = cross(up_g, fwd)
                        cross3f_bwd(up_g, fwd, bar_lat, bar_up_g, bar_fwd);
                        // fwd = unit(cross(up_g, axle))
                        float bar_fwd_raw[3] = {0.0f, 0.0f, 0.0f};
                        unit3f_bwd(fwd_raw, fwd, bar_fwd, bar_fwd_raw);
                        cross3f_bwd(up_g, axle, bar_fwd_raw, bar_up_g, bar_axle);
                        // up_g = unit((-dz_dx, -dz_dy, 1))
                        float bar_up_raw[3] = {0.0f, 0.0f, 0.0f};
                        unit3f_bwd(up_raw, up_g, bar_up_g, bar_up_raw);
                        float bar_dz_dx = -bar_up_raw[0];
                        float bar_dz_dy = -bar_up_raw[1];
                        float bar_wx = bar_zg * dz_dx + bar_dz_dx * d2z_dx2 + bar_dz_dy * d2z_dxdy;
                        float bar_wy = bar_zg * dz_dy + bar_dz_dx * d2z_dxdy + bar_dz_dy * d2z_dy2;
                        bxp[0] += bar_wx; bar_arm[0] += bar_wx;
                        bxp[1] += bar_wy; bar_arm[1] += bar_wy;
                        bxp[2] += bar_wz; bar_arm[2] += bar_wz;
                    }

                    // arm = offset + rim
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        bar_offset[c] += bar_arm[c];
                        bar_rim[c] += bar_arm[c];
                    }
                    float bar_mount_loc[3] = {0.0f, 0.0f, 0.0f};
                    qrotf_bwd(xp + 3, mount_loc, bar_offset, bxp + 3, bar_mount_loc);
                    g_aW += bar_mount_loc[1] * c_rom_ad.mounts[wid][1];

                    // rim = -wrad * unit(rim_raw), rim_raw = (-ax*az, -ay*az, 1 - az^2)
                    float bar_rim_u[3] = {-wrad * bar_rim[0], -wrad * bar_rim[1], -wrad * bar_rim[2]};
                    float bar_rim_raw[3] = {0.0f, 0.0f, 0.0f};
                    unit3f_bwd(rim_raw, rim_u, bar_rim_u, bar_rim_raw);
                    bar_axle[0] += -axle[2] * bar_rim_raw[0];
                    bar_axle[1] += -axle[2] * bar_rim_raw[1];
                    bar_axle[2] += -axle[0] * bar_rim_raw[0] - axle[1] * bar_rim_raw[1] - 2.0f * axle[2] * bar_rim_raw[2];

                    // axle = [Rpp[1], Rpp[4], Rpp[7]]
                    bRp[1] += bar_axle[0];
                    bRp[4] += bar_axle[1];
                    bRp[7] += bar_axle[2];
                }

                // B5c-bis. Plate 8-Type Pipe / Corridor-Wall Contact VJP
                if (has_pipe || has_wall) {
                    for (int side = 0; side < 2; ++side) {
                        const float* xp = (side == 0) ? x0 : x1;
                        const float* vp = (side == 0) ? v0 : v1;
                        const float* vnp = (side == 0) ? vn0 : vn1;
                        const float* lp = (side == 0) ? l0 : l1;
                        float* bxp = (side == 0) ? bx0 : bx1;
                        float* bvp = (side == 0) ? bv0 : bv1;
                        if (has_pipe) {
                            float dummy_l[3] = {0.0f, 0.0f, 0.0f};
                            float dummy_u[3] = {0.0f, 0.0f, 0.0f};
                            float bar_r_plate = 0.0f;
                            eval_pipe_contact_bwd_f(
                                xp, vp, pc, r_plate_eff, h, implicit_contact ? 1 : 0, 1.0f, 18.0f,
                                lp, vnp, g_wall_env, bxp, bvp, dummy_l, dummy_u, bar_r_plate
                            );
                            if (r_plate_raw > r_plate_floor) g_aW += bar_r_plate * 0.06176f;
                        } else {
                            eval_wall_contact_bwd_f(
                                xp, vp, wc, alpha_W, h, implicit_contact ? 1 : 0,
                                lp, vnp, g_wall_env, bxp, bvp, g_aW
                            );
                        }
                    }
                }

                // B5d. 8 Spring-Steel Strips Exact Analytical VJP (+ eff_stiff, L_rest, strip-bow grads!)
                const float k_sc_base = h * (h + beta);
                const float k_sc = k_sc_base * eff_stiff;

                for (int k = 0; k < 8; ++k) {
                    float P0k[3], P1k[3];
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        P0k[i] = x0[i] + R0[i * 3 + 0] * c_rom_ad.t_p0[k][0] + R0[i * 3 + 1] * c_rom_ad.t_p0[k][1] + R0[i * 3 + 2] * c_rom_ad.t_p0[k][2];
                        P1k[i] = x1[i] + R1[i * 3 + 0] * c_rom_ad.t_p1[k][0] + R1[i * 3 + 1] * c_rom_ad.t_p1[k][1] + R1[i * 3 + 2] * c_rom_ad.t_p1[k][2];
                    }
                    float Q0k[4], Q1k[4], Q0c[4], Qrel[4], wk[3];
                    qmulf(x0 + 3, c_rom_ad.q_sr[k], Q0k);
                    qmulf(x1 + 3, c_rom_ad.q_sr[k], Q1k);
                    qconjf(Q0k, Q0c);
                    qmulf(Q0c, Q1k, Qrel);
                    qlogf_smooth(Qrel, wk);

                    float o_h[3] = {0.25f * wk[0], 0.25f * wk[1], 0.25f * wk[2]};
                    float th = norm3f(wk);
                    float sk = (th < 1e-4f) ? (0.25f - (th * th) * (1.0f / 384.0f)) : (sinf(0.25f * th) / th);
                    float qhalf[4] = {wk[0] * sk, wk[1] * sk, wk[2] * sk, cosf(0.25f * th)};
                    float Qmid[4], Rmid[9];
                    qmulf(Q0k, qhalf, Qmid);
                    qmatf(Qmid, Rmid);

                    float dk[3] = {P1k[0] - P0k[0], P1k[1] - P0k[1], P1k[2] - P0k[2]};
                    float Pmid[3] = {0.5f * (P0k[0] + P1k[0]), 0.5f * (P0k[1] + P1k[1]), 0.5f * (P0k[2] + P1k[2])};

                    float ut_raw[3];
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        ut_raw[i] = Rmid[0 * 3 + i] * dk[0] + Rmid[1 * 3 + i] * dk[1] + Rmid[2 * 3 + i] * dk[2];
                    }
                    float u6[6] = {L_rest_eff - ut_raw[0], ut_raw[1], ut_raw[2], wk[0], wk[1], wk[2]};
                    float xa_c = fminf(fmaxf(u6[0], -0.015f), 0.055f);
                    float yr_c = fminf(fmaxf(u6[1], -0.025f), 0.025f);
                    float zl_c = fminf(fmaxf(u6[2], -0.025f), 0.025f);
                    float tx_c = fminf(fmaxf(u6[3], -0.55f), 0.55f);
                    float by_c = fminf(fmaxf(u6[4], -0.55f), 0.55f);
                    float bz_c = fminf(fmaxf(u6[5], -0.55f), 0.55f);

                    float g_nl[6];
                    eval_1strip_nl_grad_f(xa_c, yr_c, zl_c, tx_c, by_c, bz_c, c_rom_ad.coef_nl, g_nl);
                    if (mf_on) {
                        #pragma unroll
                        for (int dj = 0; dj < 3; ++dj) {
                            if (da[dj] != 0.0f) {
                                float dg_nl[6];
                                eval_1strip_nl_grad_f(xa_c, yr_c, zl_c, tx_c, by_c, bz_c, c_mf_ad.dcoef_nl[dj], dg_nl);
                                #pragma unroll
                                for (int r = 0; r < 6; ++r) g_nl[r] += da[dj] * dg_nl[r];
                            }
                        }
                    }

                    float y_base[6];
                    #pragma unroll
                    for (int r = 0; r < 6; ++r) {
                        float acc = g_nl[r];
                        #pragma unroll
                        for (int c = 0; c < 6; ++c) acc += mf_K0_u(mf_on, da, r, c) * u6[c];
                        y_base[r] = acc;
                    }
                    float fm_base[6] = {y_base[0], -y_base[1], -y_base[2], -y_base[3], -y_base[4], -y_base[5]};

                    float r0[3] = {Pmid[0] - x0[0], Pmid[1] - x0[1], Pmid[2] - x0[2]};
                    float r1[3] = {Pmid[0] - x1[0], Pmid[1] - x1[1], Pmid[2] - x1[2]};

                    float cl0[3], cl1[3], cv0[3], cv1[3];
                    cross3f(l0 + 3, r0, cl0); cross3f(l1 + 3, r1, cl1);
                    cross3f(vn0 + 3, r0, cv0); cross3f(vn1 + 3, r1, cv1);
                    float dv_l_lin[3] = {(l1[0] + cl1[0]) - (l0[0] + cl0[0]), (l1[1] + cl1[1]) - (l0[1] + cl0[1]), (l1[2] + cl1[2]) - (l0[2] + cl0[2])};
                    float dv_l_ang[3] = {l1[3] - l0[3], l1[4] - l0[4], l1[5] - l0[5]};
                    float dv_vn_lin[3] = {(vn1[0] + cv1[0]) - (vn0[0] + cv0[0]), (vn1[1] + cv1[1]) - (vn0[1] + cv0[1]), (vn1[2] + cv1[2]) - (vn0[2] + cv0[2])};
                    float dv_vn_ang[3] = {vn1[3] - vn0[3], vn1[4] - vn0[4], vn1[5] - vn0[5]};

                    float l_loc[6], vn_loc[6];
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        l_loc[i] = Rmid[0 * 3 + i] * dv_l_lin[0] + Rmid[1 * 3 + i] * dv_l_lin[1] + Rmid[2 * 3 + i] * dv_l_lin[2];
                        l_loc[3 + i] = Rmid[0 * 3 + i] * dv_l_ang[0] + Rmid[1 * 3 + i] * dv_l_ang[1] + Rmid[2 * 3 + i] * dv_l_ang[2];
                        vn_loc[i] = Rmid[0 * 3 + i] * dv_vn_lin[0] + Rmid[1 * 3 + i] * dv_vn_lin[1] + Rmid[2 * 3 + i] * dv_vn_lin[2];
                        vn_loc[3 + i] = Rmid[0 * 3 + i] * dv_vn_ang[0] + Rmid[1 * 3 + i] * dv_vn_ang[1] + Rmid[2 * 3 + i] * dv_vn_ang[2];
                    }

                    // K0_std * vn_loc and K0_std * l_loc (K0_std is symmetric)
                    float K_vn[6], K_l[6];
                    #pragma unroll
                    for (int r = 0; r < 6; ++r) {
                        float av = 0.0f, al = 0.0f;
                        #pragma unroll
                        for (int c = 0; c < 6; ++c) {
                            float ks = mf_K0_std(mf_on, da, r, c);
                            av += ks * vn_loc[c];
                            al += ks * l_loc[c];
                        }
                        K_vn[r] = av;
                        K_l[r] = al;
                    }

                    // Exact analytical derivative w.r.t. eff_stiff (+ 3 FEM directional VJPs in MF-TR mode):
                    // Phi_strip = eff_stiff * (h * dot(l_loc, fm_base) - k_sc_base * dot(l_loc, K_vn))
                    float phi_base = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < 6; ++r) phi_base += l_loc[r] * (h * fm_base[r] - k_sc_base * K_vn[r]);
                    g_eff_stiff += phi_base;

                    if (mf_on) {
                        float dphi[3] = {0.0f, 0.0f, 0.0f};
                        #pragma unroll
                        for (int dj = 0; dj < 3; ++dj) {
                            float dg_nl[6];
                            eval_1strip_nl_grad_f(xa_c, yr_c, zl_c, tx_c, by_c, bz_c, c_mf_ad.dcoef_nl[dj], dg_nl);
                            float acc_j = 0.0f;
                            #pragma unroll
                            for (int r = 0; r < 6; ++r) {
                                float dy = dg_nl[r];
                                float dkv = 0.0f;
                                #pragma unroll
                                for (int c = 0; c < 6; ++c) {
                                    dy += c_mf_ad.dK0_u[dj][r][c] * u6[c];
                                    dkv += c_mf_ad.dK0_std[dj][r][c] * vn_loc[c];
                                }
                                float dfm_r = (r == 0) ? dy : -dy;
                                acc_j += l_loc[r] * (h * dfm_r - k_sc_base * dkv);
                            }
                            dphi[dj] = eff_stiff * acc_j;
                        }
                        g_at += dphi[0];
                        g_ab += dphi[1];
                        g_aL += dphi[2];
                    }

                    // Derivative w.r.t. u6 (NL grad) + l_loc/vn_loc -> bar_Rmid, bar_Pmid
                    const float hs = h * eff_stiff;
                    float w_y[6] = {
                        hs * l_loc[0], -hs * l_loc[1], -hs * l_loc[2],
                        -hs * l_loc[3], -hs * l_loc[4], -hs * l_loc[5]
                    };
                    float bar_uc[6];
                    eval_1strip_nl_grad_bwd_f(xa_c, yr_c, zl_c, tx_c, by_c, bz_c, c_rom_ad.coef_nl, w_y, bar_uc);
                    if (mf_on) {
                        #pragma unroll
                        for (int dj = 0; dj < 3; ++dj) {
                            if (da[dj] != 0.0f) {
                                float dbar_uc[6];
                                eval_1strip_nl_grad_bwd_f(xa_c, yr_c, zl_c, tx_c, by_c, bz_c, c_mf_ad.dcoef_nl[dj], w_y, dbar_uc);
                                #pragma unroll
                                for (int r = 0; r < 6; ++r) bar_uc[r] += da[dj] * dbar_uc[r];
                            }
                        }
                    }

                    float bar_l_loc[6], bar_vn_loc[6];
                    #pragma unroll
                    for (int r = 0; r < 6; ++r) {
                        bar_l_loc[r] = hs * fm_base[r] - k_sc * K_vn[r];
                        bar_vn_loc[r] = -k_sc * K_l[r];
                    }

                    float bar_Rmid[9];
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        #pragma unroll
                        for (int j = 0; j < 3; ++j) {
                            bar_Rmid[i * 3 + j] =
                                dv_l_lin[i] * bar_l_loc[j] + dv_l_ang[i] * bar_l_loc[3 + j]
                                + dv_vn_lin[i] * bar_vn_loc[j] + dv_vn_ang[i] * bar_vn_loc[3 + j];
                        }
                    }

                    float bar_dvl[3], bar_dvv[3];
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        bar_dvl[i] = Rmid[i * 3 + 0] * bar_l_loc[0] + Rmid[i * 3 + 1] * bar_l_loc[1] + Rmid[i * 3 + 2] * bar_l_loc[2];
                        bar_dvv[i] = Rmid[i * 3 + 0] * bar_vn_loc[0] + Rmid[i * 3 + 1] * bar_vn_loc[1] + Rmid[i * 3 + 2] * bar_vn_loc[2];
                    }
                    // bar_r1 = cross(bar_dvl, l1_ang) + cross(bar_dvv, vn1_ang)
                    // bar_r0 = -cross(bar_dvl, l0_ang) - cross(bar_dvv, vn0_ang)
                    float cr_l1[3], cr_v1[3], cr_l0[3], cr_v0[3];
                    cross3f(bar_dvl, l1 + 3, cr_l1);
                    cross3f(bar_dvv, vn1 + 3, cr_v1);
                    cross3f(bar_dvl, l0 + 3, cr_l0);
                    cross3f(bar_dvv, vn0 + 3, cr_v0);
                    float bar_r0[3] = {-(cr_l0[0] + cr_v0[0]), -(cr_l0[1] + cr_v0[1]), -(cr_l0[2] + cr_v0[2])};
                    float bar_r1[3] = {cr_l1[0] + cr_v1[0], cr_l1[1] + cr_v1[1], cr_l1[2] + cr_v1[2]};

                    float bar_Pmid[3] = {bar_r0[0] + bar_r1[0], bar_r0[1] + bar_r1[1], bar_r0[2] + bar_r1[2]};
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        bx0[c] -= bar_r0[c];
                        bx1[c] -= bar_r1[c];
                    }

                    // 3-Point Analytic Strip-Bow Ground & 8-Type Pipe Contact VJP
                    if (do_strip_bow) {
                        float g_bow_sc = 0.0f;
                        eval_strip_bow_contact_bwd_f(
                            xa_c, yr_c, bz_c, bow_sc_eff, alpha_L, Pmid, Rmid,
                            x0, x1, v0, v1, vn0, vn1, l0, l1, gg, pc,
                            flat_ground, ground_contact, has_pipe, h, g_wall_env,
                            bar_uc, bar_Rmid, bar_Pmid, bx0, bx1, bv0, bv1, g_bow_sc, g_aL
                        );
                        g_ab += mf_on ? (g_bow_sc * c_mf_ad.bow_inv_ab0) : g_bow_sc;
                    }

                    float bar_u6[6];
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) {
                        float acc = 0.0f;
                        #pragma unroll
                        for (int r = 0; r < 6; ++r) acc += mf_K0_u(mf_on, da, r, c) * w_y[r];
                        bar_u6[c] = acc;
                    }
                    if (u6[0] > -0.015f && u6[0] < 0.055f) bar_u6[0] += bar_uc[0];
                    if (u6[1] > -0.025f && u6[1] < 0.025f) bar_u6[1] += bar_uc[1];
                    if (u6[2] > -0.025f && u6[2] < 0.025f) bar_u6[2] += bar_uc[2];
                    if (u6[3] > -0.55f  && u6[3] < 0.55f)  bar_u6[3] += bar_uc[3];
                    if (u6[4] > -0.55f  && u6[4] < 0.55f)  bar_u6[4] += bar_uc[4];
                    if (u6[5] > -0.55f  && u6[5] < 0.55f)  bar_u6[5] += bar_uc[5];

                    // u6[0] = L_rest * alpha_L - ut_raw[0]
                    g_aL += bar_u6[0] * L_rest;

                    // Pull back bar_u6, bar_Rmid, bar_Pmid through strip kinematics
                    float bar_ut_raw[3] = {-bar_u6[0], bar_u6[1], bar_u6[2]};
                    float bar_wk[3] = {bar_u6[3], bar_u6[4], bar_u6[5]};
                    #pragma unroll
                    for (int i = 0; i < 3; ++i)
                        #pragma unroll
                        for (int j = 0; j < 3; ++j)
                            bar_Rmid[i * 3 + j] += dk[i] * bar_ut_raw[j];

                    float bar_dk[3];
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        bar_dk[i] = Rmid[i * 3 + 0] * bar_ut_raw[0] + Rmid[i * 3 + 1] * bar_ut_raw[1] + Rmid[i * 3 + 2] * bar_ut_raw[2];
                    }
                    float bar_P0k[3] = {-bar_dk[0] + 0.5f * bar_Pmid[0], -bar_dk[1] + 0.5f * bar_Pmid[1], -bar_dk[2] + 0.5f * bar_Pmid[2]};
                    float bar_P1k[3] = { bar_dk[0] + 0.5f * bar_Pmid[0],  bar_dk[1] + 0.5f * bar_Pmid[1],  bar_dk[2] + 0.5f * bar_Pmid[2]};
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        bx0[i] += bar_P0k[i];
                        bx1[i] += bar_P1k[i];
                        #pragma unroll
                        for (int j = 0; j < 3; ++j) {
                            bR0[i * 3 + j] += bar_P0k[i] * c_rom_ad.t_p0[k][j];
                            bR1[i * 3 + j] += bar_P1k[i] * c_rom_ad.t_p1[k][j];
                        }
                    }

                    float bar_Qmid[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    qmatf_bwd(Qmid, bar_Rmid, bar_Qmid);
                    float bar_Q0k[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float bar_qhalf[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    qmulf_bwd(Q0k, qhalf, bar_Qmid, bar_Q0k, bar_qhalf);

                    float bar_oh[3] = {0.0f, 0.0f, 0.0f};
                    qexp_half_bwd(o_h, bar_qhalf, bar_oh);
                    bar_wk[0] += 0.25f * bar_oh[0];
                    bar_wk[1] += 0.25f * bar_oh[1];
                    bar_wk[2] += 0.25f * bar_oh[2];

                    float bar_Qrel[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    qlogf_bwd(Qrel, bar_wk, bar_Qrel);

                    float bar_Q0c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float bar_Q1k[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    qmulf_bwd(Q0c, Q1k, bar_Qrel, bar_Q0c, bar_Q1k);
                    bar_Q0k[0] -= bar_Q0c[0];
                    bar_Q0k[1] -= bar_Q0c[1];
                    bar_Q0k[2] -= bar_Q0c[2];
                    bar_Q0k[3] += bar_Q0c[3];

                    float dummy_qsr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    qmulf_bwd(x0 + 3, c_rom_ad.q_sr[k], bar_Q0k, bx0 + 3, dummy_qsr);
                    qmulf_bwd(x1 + 3, c_rom_ad.q_sr[k], bar_Q1k, bx1 + 3, dummy_qsr);
                }

                // Flush segment plate cotangents (including R0/R1 -> q0/q1)
                qmatf_bwd(x0 + 3, bR0, bx0 + 3);
                qmatf_bwd(x1 + 3, bR1, bx1 + 3);
                #pragma unroll
                for (int i = 0; i < 7; ++i) {
                    BPREV_ADD(AD_SO_X + p0 * 7 + i, bx0[i]);
                    BPREV_ADD(AD_SO_X + p1 * 7 + i, bx1[i]);
                }
                #pragma unroll
                for (int i = 0; i < 6; ++i) {
                    BPREV_ADD(AD_SO_V + p0 * 6 + i, bv0[i]);
                    BPREV_ADD(AD_SO_V + p1 * 6 + i, bv1[i]);
                }

                // B5e. 2 Tendon Servos VJP
                #pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const int p = p0 + pair;
                    float svn = sv_next[pair];
                    float sv = sv_in[pair];
                    float bar_svn = BCUR(AD_SO_SV + p);

                    // takeup(svn)
                    float d_takeup_dsvn;
                    if (crank_mode || svn <= alpha_wrap) {
                        float ch1 = sqrtf(fmaxf(guide_d * guide_d + horn_r * horn_r - 2.0f * guide_d * horn_r * cosf(svn), 1e-12f));
                        d_takeup_dsvn = (guide_d * horn_r * sinf(svn)) / ch1;
                    } else {
                        d_takeup_dsvn = horn_r;
                    }
                    bar_svn += bar_takeup[pair] * d_takeup_dsvn;

                    // svn = sv + inc, sv_vel = inc * inv_h
                    float bar_sv_p = bar_svn;
                    float bar_inc = bar_svn + bar_sv_vel[pair] * inv_h;

                    // inc = inc0 * derate
                    float inc0 = sv_inc0[pair];
                    float derate = sv_derate[pair];
                    float bar_inc0 = bar_inc * derate;
                    float bar_load = 0.0f;
                    if (inc0 > 0.0f) {
                        float u_der = 1.0f - sv_load[pair] / sv_tlim;
                        if (u_der > 0.0f && u_der < 1.0f) {
                            bar_load = bar_inc * inc0 * (-1.0f / sv_tlim);
                        }
                    }
                    float bar_lever_tot = bar_lever_work[pair];
                    if (bar_load != 0.0f) {
                        float g_t = bar_load * sv_lever[pair] * exp_cap;
                        BPREV_ADD(AD_SO_TEN + s * 4 + 2 * pair, g_t);
                        BPREV_ADD(AD_SO_TEN + s * 4 + 2 * pair + 1, g_t);
                        bar_lever_tot += bar_load * sv_tsum[pair] * exp_cap;
                    }
                    if (bar_lever_tot != 0.0f) {
                        // d(lever)/d(sv)
                        float s_sv = sinf(sv), c_sv = cosf(sv);
                        float ch0 = sv_chord0[pair];
                        float raw_lev = horn_r * guide_d * fabsf(s_sv) / ch0;
                        bool lev_active = crank_mode ? (raw_lev < horn_r) : (sv <= alpha_wrap);
                        if (lev_active && fabsf(s_sv) > 1e-7f) {
                            float sgn_s = (s_sv >= 0.0f) ? 1.0f : -1.0f;
                            float d_ch0 = (guide_d * horn_r * s_sv) / ch0;
                            float d_lev = horn_r * guide_d * (sgn_s * c_sv * ch0 - fabsf(s_sv) * d_ch0) / (ch0 * ch0);
                            bar_sv_p += bar_lever_tot * d_lev;
                        }
                    }

                    // inc0 = clamp(eff_err, -max_inc, max_inc), eff_err = deadband(sv_tgt - sv)
                    float raw_err = sv_raw_err[pair];
                    float abs_err = fabsf(raw_err);
                    float eff_abs = abs_err - sv_db;
                    float bar_raw_err = (eff_abs > 0.0f && eff_abs < max_inc) ? bar_inc0 : 0.0f;
                    g_sv_tgt[p] += bar_raw_err;
                    bar_sv_p -= bar_raw_err;

                    BPREV_ADD(AD_SO_SV + p, bar_sv_p);
                }
            }

            // Swap ping-pong cotangent buffers for previous substep
            float* tmp_ws = bar_cur;
            bar_cur = bar_prev;
            bar_prev = tmp_ws;
        }

        // Write control gradients for step tc
        #pragma unroll
        for (int i = 0; i < 10; ++i) out_grad_servo_des[base_tc * 10 + i] = g_sv_tgt[i];
        #pragma unroll
        for (int i = 0; i < 4; ++i) out_grad_yaw_des[base_tc * 4 + i] = g_yw_tgt[i];
    }

    // Write initial-state gradients (AoS)
    for (int i = 0; i < 70; ++i) out_grad_x0[(int64_t)b * 70 + i] = bar_cur[(int64_t)(AD_SO_X + i) * S + b];
    for (int i = 0; i < 60; ++i) out_grad_v0[(int64_t)b * 60 + i] = bar_cur[(int64_t)(AD_SO_V + i) * S + b];
    for (int i = 0; i < 10; ++i) out_grad_sv0[(int64_t)b * 10 + i] = bar_cur[(int64_t)(AD_SO_SV + i) * S + b];
    for (int i = 0; i < 20; ++i) {
        out_grad_ten0[(int64_t)b * 20 + i] = bar_cur[(int64_t)(AD_SO_TEN + i) * S + b];
        out_grad_sp0[(int64_t)b * 20 + i] = bar_cur[(int64_t)(AD_SO_SPIN + i) * S + b];
        out_grad_rplay0[(int64_t)b * 20 + i] = bar_cur[(int64_t)(AD_SO_RPLAY + i) * S + b];
        out_grad_sink0[(int64_t)b * 20 + i] = bar_cur[(int64_t)(AD_SO_SINK + i) * S + b];
    }
    for (int i = 0; i < 60; ++i) out_grad_mem0[(int64_t)b * 60 + i] = bar_cur[(int64_t)(AD_SO_MEM + i) * S + b];

    // Chain rule from eff_stiff (legacy scalar scaling vs MF-TR FEM directional VJP)
    const float g_stiff = g_eff_stiff * morph_stiff;
    if (!mf_on) {
        g_at += g_eff_stiff * (3.0f * eff_stiff / alpha_t);
        g_ab += g_eff_stiff * (-1.30f * alpha_b * k_arch * eff_stiff);
        g_aL += g_eff_stiff * (-3.0f * eff_stiff * inv_aL);
    }

    // Write physical & morphology parameter gradients (respecting clamp guards)
    out_grad_params[(int64_t)b * DP_COUNT + DP_WMU] = (raw_wmu > 1e-4f) ? g_wmu : 0.0f;
    out_grad_params[(int64_t)b * DP_COUNT + DP_STIFF] = (raw_stiff > 1e-4f) ? g_stiff : 0.0f;
    out_grad_params[(int64_t)b * DP_COUNT + DP_CLUTCH] = (raw_clutch >= 0.0f) ? g_clutch : 0.0f;
    out_grad_params[(int64_t)b * DP_COUNT + DP_MASS] = (raw_mass > 1e-4f) ? g_mass : 0.0f;
    out_grad_params[(int64_t)b * DP_COUNT + DP_YKP] = g_ykp;
    out_grad_params[(int64_t)b * DP_COUNT + DP_YKD] = g_ykd;
    out_grad_params[(int64_t)b * DP_COUNT + DP_ATHICK] = (raw_at > 1e-3f) ? g_at : 0.0f;
    out_grad_params[(int64_t)b * DP_COUNT + DP_ABOW] = (raw_ab > 1e-3f) ? g_ab : 0.0f;
    out_grad_params[(int64_t)b * DP_COUNT + DP_ALEN] = (raw_aL > 1e-3f) ? g_aL : 0.0f;
    out_grad_params[(int64_t)b * DP_COUNT + DP_AWHEEL] = (raw_aW > 1e-3f) ? g_aW : 0.0f;
}

// ---------------------------------------------------------------------------
// Utility Kernel: Pack Static Per-Env Parameters AoS -> SoA
// ---------------------------------------------------------------------------

extern "C" __global__ void rom_hyper_adjoint_pack_params(
    int B,
    int64_t S,
    float* __restrict__ pr,
    const float* __restrict__ yaw_tlim,
    const float* __restrict__ yaw_slim,
    const float* __restrict__ sv_tlim,
    const float* __restrict__ sv_slim,
    const float* __restrict__ rayleigh_beta,
    const float* __restrict__ plate_masses,
    const float* __restrict__ env_terrain,
    const float* __restrict__ env_dynamics,
    const float* __restrict__ ground_geom,
    const float* __restrict__ pipe_cfg,
    const float* __restrict__ wall_cfg
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    auto SP = [&](int off, float val) { pr[(int64_t)off * S + b] = val; };

    SP(AD_PO_YTLIM, yaw_tlim[b]);
    SP(AD_PO_YSLIM, yaw_slim[b]);
    SP(AD_PO_SVTLIM, sv_tlim[b]);
    SP(AD_PO_SVSLIM, sv_slim[b]);
    SP(AD_PO_BETA, rayleigh_beta[b]);
    for (int i = 0; i < 10; ++i) SP(AD_PO_PMASS + i, plate_masses[(int64_t)b * 10 + i]);
    for (int i = 0; i < 5; ++i) {
        SP(AD_PO_TERR + i, env_terrain[(int64_t)b * 5 + i]);
        SP(AD_PO_GGEOM + i, ground_geom[(int64_t)b * 5 + i]);
        SP(AD_PO_WALL + i, wall_cfg[(int64_t)b * 5 + i]);
    }
    // env_dynamics has 8 floats; indices 0..6 are static, index 7 (clutch_drag_nm) lives in diff_params[2]
    for (int i = 0; i < 7; ++i) SP(AD_PO_DYN + i, env_dynamics[(int64_t)b * 8 + i]);
    for (int i = 0; i < 12; ++i) SP(AD_PO_PIPE + i, pipe_cfg[(int64_t)b * 12 + i]);
}
