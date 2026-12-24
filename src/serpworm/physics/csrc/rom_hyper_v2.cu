// Blackwell / Ada / Ampere Hyper-Fused V2 1-Thread-Per-Env SoA CUDA ROM Physics Engine.
//
// Architectural upgrades over V1 (1-warp-per-env rom_physics.cu):
//   1. 1 Thread = 1 Environment (32 envs/warp = 100.0% ALU lane utilization across ALL phases:
//      12x12 Cholesky 6.4x higher throughput, yaw joints 8x, servos/SE(3) 3.2x, wheels 1.6x;
//      ZERO __syncwarp(), ZERO __syncthreads(), ZERO warp shuffles inside the substep loop!).
//   2. True Structure-of-Arrays (SoA) 128-byte coalesced state & L2-resident Cholesky cache.
//   3. Bank-conflict-free SoA shared-memory Cholesky tile (smem_S[78][HYPER_THREADS]).
//   4. Uniform 1-cycle __constant__ memory broadcast for all static ROM & topology constants.
//   5. Per-segment fused wheel + tendon + 8-strip + 12x12 Cholesky loop (eliminates Rp[90] and
//      plate_Kc[210] temporary arrays, and enables per-segment event-triggered tangent caching!).
//   6. Compile-time NVRTC template specialization (<HAS_PIPE, FLAT_GROUND>) removing dead
//      8-pipe and heightfield branches on flat-floor batches while preserving 100% full-physics
//      parity on uneven terrains and all 8 curved pipe geometries.
//
// Note: Helper math + 8-type pipe contact (`eval_pipe_contact_f`, `eval_1strip_nl_grad_f`,
//       `RomConsts`) are spliced verbatim from `rom_physics.cu` by `rom_hyper.py` before NVRTC
//       compilation so there is a single source of truth for all pipe and beam math.

constexpr int HYPER_THREADS = 32;

#ifndef HYPER_COUNT
#define HYPER_COUNT 5
#endif
constexpr int H_SEGS = HYPER_COUNT;
constexpr int H_PLATES = 2 * HYPER_COUNT;
constexpr int H_WHEELS = 4 * HYPER_COUNT;
constexpr int H_YAW = HYPER_COUNT - 1;
constexpr int H_TEN = 4 * HYPER_COUNT;

// State SoA offsets (total 408 floats for count=5, 489 floats for count=6; stride = B_pad)
constexpr int SO_X = 0;                          // 7 * H_PLATES
constexpr int SO_V = SO_X + 7 * H_PLATES;        // 6 * H_PLATES
constexpr int SO_SV = SO_V + 6 * H_PLATES;       // H_PLATES
constexpr int SO_TGT = SO_SV + H_PLATES;         // H_PLATES
constexpr int SO_YAW = SO_TGT + H_PLATES;        // H_YAW
constexpr int SO_SPIN = SO_YAW + H_YAW;          // H_WHEELS
constexpr int SO_ANG = SO_SPIN + H_WHEELS;       // H_WHEELS
constexpr int SO_MEM = SO_ANG + H_WHEELS;        // 3 * H_WHEELS
constexpr int SO_RPLAY = SO_MEM + 3 * H_WHEELS;  // H_WHEELS
constexpr int SO_SINK = SO_RPLAY + H_WHEELS;     // H_WHEELS
constexpr int SO_SUP = SO_SINK + H_WHEELS;       // H_WHEELS
constexpr int SO_TEN = SO_SUP + H_WHEELS;        // H_TEN
constexpr int SO_SLIP = SO_TEN + H_TEN;          // 2 * H_WHEELS
constexpr int SO_LYAW = SO_SLIP + 2 * H_WHEELS;  // H_YAW
constexpr int SO_LWALL = SO_LYAW + H_YAW;        // H_PLATES
constexpr int SO_SWALL = SO_LWALL + H_PLATES;    // H_SEGS
constexpr int SO_SMINZ = SO_SWALL + H_SEGS;      // H_SEGS
constexpr int SO_LLAT = SO_SMINZ + H_SEGS;       // H_PLATES
constexpr int STATE_FLOATS = SO_LLAT + H_PLATES;

// Param SoA offsets (stride = B_pad)
constexpr int PO_WMU = 0;
constexpr int PO_MSCALE = 1;
constexpr int PO_YKP = 2;
constexpr int PO_YKD = 3;
constexpr int PO_YTLIM = 4;
constexpr int PO_YSLIM = 5;
constexpr int PO_SVTLIM = 6;
constexpr int PO_SVSLIM = 7;
constexpr int PO_BETA = 8;
constexpr int PO_PMASS = 9;                       // H_PLATES
constexpr int PO_TERR = PO_PMASS + H_PLATES;      // 5
constexpr int PO_DYN = PO_TERR + 5;               // 8
constexpr int PO_GGEOM = PO_DYN + 8;              // 5
constexpr int PO_PIPE = PO_GGEOM + 5;             // 12
constexpr int PO_WALL = PO_PIPE + 12;             // 5
constexpr int PO_USE_PT = PO_WALL + 5;            // 1
constexpr int PO_PTERR = PO_USE_PT + 1;           // 9 * H_PLATES
constexpr int PO_OBS = PO_PTERR + 9 * H_PLATES;   // 16
constexpr int PARAM_FLOATS = PO_OBS + 16;

// Pre-step snapshot SoA offsets (total 28 floats per env for count=5, stride = B_pad)
constexpr int SN_AX0X = 0;
constexpr int SN_AX0Y = 1;
constexpr int SN_MEAN0X = 2;
constexpr int SN_MEAN0Y = 3;
constexpr int SN_OLD_SV = 4;                      // 10 (4..13)
constexpr int SN_OLD_SVTGT = 14;                  // 10 (14..23)
constexpr int SN_OLD_YWTGT = 24;                  // 4  (24..27)
constexpr int SNAP_FLOATS = 28;

// Constant-memory ROM tables (1-cycle uniform broadcast to all 32 warp lanes!)
__constant__ RomConsts c_rom;

__device__ __forceinline__ void eval_obs_field_soa_f(
    float wx,
    float wy,
    const float* __restrict__ pr,
    int b,
    int64_t S,
    float& z_g,
    float& dz_dx,
    float& dz_dy
) {
    auto LP = [&](int off) -> float { return pr[(int64_t)off * S + b]; };
    const float h0 = LP(PO_OBS + 0);
    const float steep_k = LP(PO_OBS + 3);
    if (h0 != 0.0f && steep_k > 0.0f) {
        const float x_start = LP(PO_OBS + 1);
        const float x_end = LP(PO_OBS + 2);
        const float u1 = fminf(fmaxf(steep_k * (x_start - wx), -30.0f), 30.0f);
        const float s1 = 1.0f / (1.0f + expf(-u1));
        float s2 = 0.0f;
        if (x_end > -1e3f) {
            const float u2 = fminf(fmaxf(steep_k * (x_end - wx), -30.0f), 30.0f);
            s2 = 1.0f / (1.0f + expf(-u2));
        }
        z_g += h0 * (s1 - s2);
        dz_dx += -steep_k * h0 * (s1 * (1.0f - s1) - s2 * (1.0f - s2));
    }
    #pragma unroll
    for (int slot = 1; slot < 4; ++slot) {
        const int base = PO_OBS + slot * 4;
        const float hi = LP(base + 0);
        const float inv2r2 = LP(base + 3);
        if (hi != 0.0f && inv2r2 > 0.0f) {
            const float dx = wx - LP(base + 1);
            const float dy = wy - LP(base + 2);
            const float arg = (dx * dx + dy * dy) * inv2r2;
            if (arg < 20.0f) {
                const float he = hi * expf(-arg);
                z_g += he;
                dz_dx += -2.0f * inv2r2 * dx * he;
                dz_dy += -2.0f * inv2r2 * dy * he;
            }
        }
    }
}

__device__ __forceinline__ void rng_gauss2_sm64(uint64_t& state, float& z0, float& z1) {
    const float u1 = fmaxf(rng_u01_sm64(state), 1e-7f);
    const float u2 = rng_u01_sm64(state);
    const float r = sqrtf(-2.0f * logf(u1));
    const float th = 6.28318530717958647692f * u2;
    z0 = r * cosf(th);
    z1 = r * sinf(th);
}

// ---------------------------------------------------------------------------
// Bank-Conflict-Free SMEM 12x12 Cholesky (Stride = HYPER_THREADS)
// ---------------------------------------------------------------------------

__device__ __forceinline__ bool chol_factor_and_solve_smem_soa(
    float (* __restrict__ smem_S)[HYPER_THREADS],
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

__device__ __forceinline__ void chol_solve_only_soa_global(
    const float* __restrict__ L_base,
    int64_t S,
    float rhs[12]
) {
    // L_base points to element 0 for this (segment, env); elements 0..77 = L, 78..89 = inv_diag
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
// Single-Thread Full Physics Substep (100% Lane Utilization, Zero Barriers!)
// ---------------------------------------------------------------------------

template<bool HAS_PIPE, bool FLAT_GROUND>
__device__ __forceinline__ void rom_hyper_substep_1t(
    int b,
    int64_t S,
    int tid,
    float (* __restrict__ smem_S)[HYPER_THREADS],
    float* __restrict__ st,        // [STATE_FLOATS, S]
    const float* __restrict__ pr,  // [PARAM_FLOATS, S]
    float* __restrict__ chol_ws,   // [90*H_SEGS, S] (cached L + inv_d for H_SEGS segs)
    float* __restrict__ scratch,   // [6*(H_PLATES-2), S]  (yaw joint wrenches on interior plates)
    int force_rebuild,
    int save_cache,
    uint32_t seg_mode[H_SEGS],
    bool& env_failed,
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
    int strip_node_contact,
    float wheel_mass_kg,
    float L_rest,
    float wrad,
    float tendon_rest_base
) {
    auto LD = [&](int off) -> float { return st[(int64_t)off * S + b]; };
    auto ST = [&](int off, float val) { st[(int64_t)off * S + b] = val; };
    auto LP = [&](int off) -> float { return pr[(int64_t)off * S + b]; };

    // Load scalar per-env constants once into registers
    const float wheel_mu = LP(PO_WMU);
    const float mass_scale = LP(PO_MSCALE);
    const float yaw_kp = LP(PO_YKP);
    const float yaw_kd = LP(PO_YKD);
    const float yaw_tlim = LP(PO_YTLIM);
    const float yaw_slim = LP(PO_YSLIM);
    const float sv_tlim = LP(PO_SVTLIM);
    const float sv_slim = LP(PO_SVSLIM);
    const float beta = LP(PO_BETA);

    const float env_roll = LP(PO_TERR + 0);
    const float env_hc_k = LP(PO_TERR + 1);
    const float env_unload_r = LP(PO_TERR + 2);
    const float env_rut_lat_k = LP(PO_TERR + 3);
    const float env_mu_lat_r = LP(PO_TERR + 4);

    const float env_backlash = LP(PO_DYN + 0);
    const float env_static_mu_r = LP(PO_DYN + 1);
    const float env_patch_r = LP(PO_DYN + 2);
    const float cap_mt = fminf(fmaxf(LP(PO_DYN + 3), 0.0f), 0.6f);
    const float env_slack = LP(PO_DYN + 4);
    const float yaw_sf = fmaxf(LP(PO_DYN + 5), 0.0f);
    const float sv_db = fmaxf(LP(PO_DYN + 6), 0.0f);
    const float env_clutch_drag = fmaxf(LP(PO_DYN + 7), 0.0f);

    const bool use_pt = (!FLAT_GROUND) && (LP(PO_USE_PT) > 0.5f);
    bool has_obs = false;
    float gg[5];
    if (!FLAT_GROUND) {
        #pragma unroll
        for (int i = 0; i < 5; ++i) gg[i] = LP(PO_GGEOM + i);
        has_obs = (LP(PO_OBS + 0) != 0.0f) || (LP(PO_OBS + 4) != 0.0f) || (LP(PO_OBS + 8) != 0.0f) || (LP(PO_OBS + 12) != 0.0f);
    }
    float pcfg[12];
    float wcfg[5];
    bool use_pipe = false;
    if (HAS_PIPE) {
        #pragma unroll
        for (int i = 0; i < 12; ++i) pcfg[i] = LP(PO_PIPE + i);
        #pragma unroll
        for (int i = 0; i < 5; ++i) wcfg[i] = LP(PO_WALL + i);
        use_pipe = (pcfg[0] > 0.5f);
    }

    // -----------------------------------------------------------------------
    // 1. Inter-segment H_YAW yaw joints (reads pre-step poses/vels on interior plates)
    //    Stores wrenches on plates 1..(H_PLATES-2) into L1-resident scratch.
    // -----------------------------------------------------------------------
    for (int j = 0; j < H_YAW; ++j) {
        const int pa = 2 * j + 1;
        const int pb = 2 * j + 2;
        float xa[7], xbp[7], va[6], vbp[6], Rpa[9], Rpb[9];
        #pragma unroll
        for (int i = 0; i < 7; ++i) {
            xa[i] = LD(SO_X + pa * 7 + i);
            xbp[i] = LD(SO_X + pb * 7 + i);
        }
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            va[i] = LD(SO_V + pa * 6 + i);
            vbp[i] = LD(SO_V + pb * 6 + i);
        }
        qmatf(xa + 3, Rpa);
        qmatf(xbp + 3, Rpb);

        float arm[3]; qrotf(xa + 3, c_rom.conn_arm, arm);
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

        float raw_yt = yaw_kp * (LD(SO_YAW + j) - yaw_cur) - yaw_kd * rate;
        float sgn_yt = (raw_yt > 0.0f) ? 1.0f : ((raw_yt < 0.0f) ? -1.0f : 0.0f);
        float yt = fminf(fmaxf(sgn_yt * fmaxf(fabsf(raw_yt) - yaw_sf, 0.0f), -yaw_tlim), yaw_tlim);
        if (yaw_slim > 0.0f && yt * rate > 0.0f) {
            float cap = yaw_tlim * fminf(fmaxf(1.0f - fabsf(rate) / yaw_slim, 0.0f), 1.0f);
            yt = fminf(fmaxf(yt, -cap), cap);
        }
        ST(SO_LYAW + j, yt);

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

    // Shared wheel physical constants (compile-time / hoisted out of loop)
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

    // -----------------------------------------------------------------------
    // 2. Per-Segment Fused Loop (s = 0..H_SEGS-1):
    //    Servos + Tendons + Stop-Gap + 4 ARPC Wheels + Pipe Wall + 8 Strips +
    //    12x12 Cholesky + SE(3) Integration — strictly disjoint plate pairs!
    // -----------------------------------------------------------------------
    for (int s = 0; s < H_SEGS; ++s) {
        const int p0 = 2 * s;
        const int p1 = 2 * s + 1;

        float x0[7], x1[7], v0[6], v1[6], R0[9], R1[9];
        #pragma unroll
        for (int i = 0; i < 7; ++i) {
            x0[i] = LD(SO_X + p0 * 7 + i);
            x1[i] = LD(SO_X + p1 * 7 + i);
        }
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            v0[i] = LD(SO_V + p0 * 6 + i);
            v1[i] = LD(SO_V + p1 * 6 + i);
        }
        qmatf(x0 + 3, R0);
        qmatf(x1 + 3, R1);

        // Initialize external plate wrenches with yaw-joint contributions (end plates 0 & H_PLATES-1 have none)
        float ext0[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float ext1[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (p0 >= 1 && p0 <= H_PLATES - 2) {
            #pragma unroll
            for (int c = 0; c < 6; ++c) ext0[c] = scratch[(int64_t)((p0 - 1) * 6 + c) * S + b];
        }
        if (p1 >= 1 && p1 <= H_PLATES - 2) {
            #pragma unroll
            for (int c = 0; c < 6; ++c) ext1[c] = scratch[(int64_t)((p1 - 1) * 6 + c) * S + b];
        }

        // 2a. Advance 2 tendon servos on plates p0 & p1
        float takeup[2], sv_vel[2];
        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const int p = p0 + pair;
            float sv = LD(SO_SV + p);
            float chord = fmaxf(sqrtf(guide_d * guide_d + horn_r * horn_r - 2.0f * guide_d * horn_r * cosf(sv)), 1e-7f);
            float lever;
            if (crank_mode) {
                lever = fminf(horn_r * guide_d * fabsf(sinf(sv)) / chord, horn_r);
            } else {
                float alpha = acosf(fminf(horn_r / fmaxf(guide_d, 1e-7f), 1.0f));
                lever = (sv <= alpha) ? (horn_r * guide_d * fabsf(sinf(sv)) / chord) : horn_r;
            }
            float tsum = LD(SO_TEN + s * 4 + 2 * pair) + LD(SO_TEN + s * 4 + 2 * pair + 1);
            float load = tsum * lever * exp_cap;
            float raw_err = LD(SO_TGT + p) - sv;
            float sgn_e = (raw_err > 0.0f) ? 1.0f : ((raw_err < 0.0f) ? -1.0f : 0.0f);
            float eff_err = sgn_e * fmaxf(fabsf(raw_err) - sv_db, 0.0f);
            float max_inc = sv_slim * h;
            float inc = fminf(fmaxf(eff_err, -max_inc), max_inc);
            if (inc > 0.0f) {
                inc *= fminf(fmaxf(1.0f - load / sv_tlim, 0.0f), 1.0f);
            }
            sv_vel[pair] = inc * inv_h;
            sv += inc;
            ST(SO_SV + p, sv);
            chord = sqrtf(fmaxf(guide_d * guide_d + horn_r * horn_r - 2.0f * guide_d * horn_r * cosf(sv), 1e-12f));
            if (crank_mode) {
                takeup[pair] = chord - takeup_off;
            } else {
                float alpha = acosf(fminf(horn_r / fmaxf(guide_d, 1e-7f), 1.0f));
                float tbase = sqrtf(fmaxf(guide_d * guide_d - horn_r * horn_r, 0.0f));
                takeup[pair] = ((sv <= alpha) ? chord : (tbase + horn_r * (sv - alpha))) - takeup_off;
            }
        }

        // 2b. 4 Tendons + stop-gap for segment s
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float ar[3], br[3];
            qrotf(x0 + 3, c_rom.anchors[k], ar);
            qrotf(x1 + 3, c_rom.guides[k], br);
            float delta[3] = {x1[0] + br[0] - x0[0] - ar[0], x1[1] + br[1] - x0[1] - ar[1], x1[2] + br[2] - x0[2] - ar[2]};
            float len = norm3f(delta);
            float inv_l = 1.0f / fmaxf(len, 1e-8f);
            float dir[3] = {delta[0] * inv_l, delta[1] * inv_l, delta[2] * inv_l};
            float cra[3], crb[3];
            cross3f(v0 + 3, ar, cra);
            cross3f(v1 + 3, br, crb);
            float dv[3] = {(v1[0] + crb[0]) - (v0[0] + cra[0]), (v1[1] + crb[1]) - (v0[1] + cra[1]), (v1[2] + crb[2]) - (v0[2] + cra[2])};
            float rest = (tendon_rest_base + env_slack) - takeup[k >> 1];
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
            ST(SO_TEN + s * 4 + k, ten);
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

        // 2c. 4 ARPC Wheels (2 on p0, 2 on p1) + optional 2 Plate Pipe/Wall contacts
        //     Evaluate modes first so we know exact per-segment rebuild status BEFORE touching SMEM!
        float w_fp[4][6];
        float w_j0[4][6], w_j1[4][6], w_j2[4][6];
        float w_w0[4], w_w1[4], w_w2[4], w_wpiv[4];
        float w_s0[4], w_s1[4], w_s2[4], w_spiv[4], w_k2[4];
        uint32_t cur_mode = 0u;

        #pragma unroll
        for (int wl = 0; wl < 4; ++wl) {
            const int side = wl >> 1;  // 0 -> p0, 1 -> p1
            const int plate_idx = (side == 0) ? p0 : p1;
            const int wid = p0 * 2 + wl;
            const float* xp = (side == 0) ? x0 : x1;
            const float* vp = (side == 0) ? v0 : v1;
            const float* Rpp = (side == 0) ? R0 : R1;

            const int pt_base = PO_PTERR + plate_idx * 9;
            const float w_roll   = use_pt ? LP(pt_base + 0) : env_roll;
            const float w_hck    = use_pt ? LP(pt_base + 1) : env_hc_k;
            const float w_unload = use_pt ? LP(pt_base + 2) : env_unload_r;
            const float w_rutk   = use_pt ? LP(pt_base + 3) : env_rut_lat_k;
            const float w_mulat  = use_pt ? LP(pt_base + 4) : env_mu_lat_r;
            const float w_mu     = use_pt ? LP(pt_base + 5) : wheel_mu;

            float axle[3] = {Rpp[1], Rpp[4], Rpp[7]};
            float rim_raw[3] = {-axle[0] * axle[2], -axle[1] * axle[2], 1.0f - axle[2] * axle[2]};
            float rim_u[3]; unit3f(rim_raw, rim_u);
            float rim[3] = {-wrad * rim_u[0], -wrad * rim_u[1], -wrad * rim_u[2]};

            float offset[3]; qrotf(xp + 3, c_rom.mounts[wid], offset);
            float arm[3] = {offset[0] + rim[0], offset[1] + rim[1], offset[2] + rim[2]};
            float cr[3]; cross3f(vp + 3, arm, cr);
            float vel[3] = {vp[0] + cr[0], vp[1] + cr[1], vp[2] + cr[2]};

            float up_g[3], fwd[3], lat[3], pen;
            if (FLAT_GROUND) {
                up_g[0] = 0.0f; up_g[1] = 0.0f; up_g[2] = 1.0f;
                float fwd_raw[3] = {-axle[1], axle[0], 0.0f};
                unit3f(fwd_raw, fwd);
                lat[0] = -fwd[1]; lat[1] = fwd[0]; lat[2] = 0.0f;
                pen = -(xp[2] + arm[2]);
            } else {
                const float g_amp = use_pt ? LP(pt_base + 6) : gg[2];
                const float g_kx  = use_pt ? LP(pt_base + 7) : gg[3];
                const float g_ky  = use_pt ? LP(pt_base + 8) : gg[4];
                float wx = xp[0] + arm[0], wy = xp[1] + arm[1], wz = xp[2] + arm[2];
                float z_g = gg[0] * wx + gg[1] * wy;
                float dz_dx = gg[0], dz_dy = gg[1];
                if (g_amp != 0.0f) {
                    float sx = sinf(g_kx * wx), cx = cosf(g_kx * wx);
                    float sy = sinf(g_ky * wy), cy = cosf(g_ky * wy);
                    z_g += g_amp * sx * cy;
                    dz_dx += g_amp * g_kx * cx * cy;
                    dz_dy -= g_amp * g_ky * sx * sy;
                }
                if (has_obs) {
                    eval_obs_field_soa_f(wx, wy, pr, b, S, z_g, dz_dx, dz_dy);
                }
                float up_raw[3] = {-dz_dx, -dz_dy, 1.0f};
                unit3f(up_raw, up_g);
                float fwd_raw[3]; cross3f(up_g, axle, fwd_raw);
                unit3f(fwd_raw, fwd);
                cross3f(up_g, fwd, lat);
                pen = (z_g - wz) * up_g[2];
            }
            float vn = FLAT_GROUND ? vel[2] : dot3f(up_g, vel);
            float tv0 = dot3f(fwd, vel);
            float tv1 = dot3f(lat, vel);

            float normal = 0.0f, new_rut = 0.0f, kn_tan = 0.0f, cn_tan = 0.0f;
            bool active = false;
            if (contact_model_id == 0) {
                float raw_n = ground_kn * pen - ground_cn * vn;
                active = (pen > 0.0f) && (raw_n > 0.0f) && (ground_contact != 0);
                if (active) { normal = raw_n; kn_tan = ground_kn; cn_tan = ground_cn; }
            } else if (ground_contact != 0) {
                float v_horiz = hypotf(tv0, tv1);
                float pen_pos = fmaxf(pen, 0.0f);
                float rut_rel = 0.0f;
                if (w_unload > 1.0f) {
                    rut_rel = LD(SO_SINK + wid) * expf(-v_horiz * h / fmaxf(ground_rut_relax_m, 1e-6f));
                    new_rut = fmaxf(rut_rel, (1.0f - 1.0f / w_unload) * pen_pos);
                }
                bool in_c = (pen > rut_rel) && (pen > 0.0f);
                float f_el = 0.0f, df_el = 0.0f;
                if (in_c) {
                    float pen_pm1 = (ground_soil_exp == 1.5f) ? sqrtf(pen) : powf(pen, ground_soil_exp - 1.0f);
                    float pen_pm2 = pen_pm1 / pen;
                    float virgin_el = w_hck * pen * pen_pm1;
                    if (w_unload > 1.0f) {
                        float dpen = fmaxf(pen - rut_rel, 0.0f);
                        float unload_el = w_unload * w_hck * dpen * pen_pm1;
                        bool is_u = unload_el < virgin_el;
                        f_el = is_u ? unload_el : virgin_el;
                        df_el = is_u
                            ? (w_unload * w_hck * (pen_pm1 + (ground_soil_exp - 1.0f) * dpen * pen_pm2))
                            : (ground_soil_exp * w_hck * pen_pm1);
                    } else {
                        f_el = virgin_el;
                        df_el = ground_soil_exp * w_hck * pen_pm1;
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
            ST(SO_SINK + wid, new_rut);

            float mem0 = LD(SO_MEM + wid * 3 + 0);
            float mem1 = LD(SO_MEM + wid * 3 + 1);
            float mem2 = LD(SO_MEM + wid * 3 + 2);
            float m0 = fwd[0] * mem0 + fwd[1] * mem1 + fwd[2] * mem2;
            float m1 = lat[0] * mem0 + lat[1] * mem1 + lat[2] * mem2;
            float sp = LD(SO_SPIN + wid);
            float play = LD(SO_RPLAY + wid);

            float b0 = -wstiff * m0 - wgain * tv0;
            float b1 = -wstiff * m1 - wgain * tv1;
            float limit = w_roll * normal * wrad + env_clutch_drag;
            float omega_min = (env_backlash > 0.0f) ? (-play * inv_h) : 0.0f;

            float n_drive = inv_dt_I * sp - wrad * b0;
            float sgn_nd = (n_drive > 0.0f) ? 1.0f : ((n_drive < 0.0f) ? -1.0f : 0.0f);
            float om = fmaxf(sgn_nd * fmaxf(fabsf(n_drive) - limit, 0.0f) / denom_coup, omega_min);
            float f0 = b0 + wgain * wrad * om;
            float f1 = b1;

            float stribeck = 1.0f;
            if (env_static_mu_r > 1.0f) {
                float vs = hypotf(tv0 - wrad * om, tv1) / 0.03f;
                stribeck = 1.0f + (env_static_mu_r - 1.0f) * expf(-(vs * vs));
            }
            float cap_fwd = w_mu * stribeck * normal;
            float cap_lat = (w_mu * w_mulat) * stribeck * normal;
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
            if (w_rutk > 0.0f && new_rut > 0.0f) {
                float th_l = tanhf(tv1 / 0.02f);
                float ra = has_n ? new_rut : 0.0f;
                f_rut = -(w_rutk * ra) * th_l;
                c_rut = (w_rutk * ra / 0.02f) * fmaxf(1.0f - th_l * th_l, 0.0f);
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

            ST(SO_SLIP + wid * 2 + 0, sl0);
            ST(SO_SLIP + wid * 2 + 1, sl1);
            float sp_new;
            if (active) {
                ST(SO_MEM + wid * 3 + 0, nm0 * fwd[0] + nm1 * lat[0]);
                ST(SO_MEM + wid * 3 + 1, nm0 * fwd[1] + nm1 * lat[1]);
                ST(SO_MEM + wid * 3 + 2, nm0 * fwd[2] + nm1 * lat[2]);
                sp_new = om;
                ST(SO_RPLAY + wid, new_play);
            } else {
                ST(SO_MEM + wid * 3 + 0, 0.0f);
                ST(SO_MEM + wid * 3 + 1, 0.0f);
                ST(SO_MEM + wid * 3 + 2, 0.0f);
                if (env_clutch_drag > 0.0f) {
                    float n_air = inv_dt_I * sp;
                    float sgn_na = (n_air > 0.0f) ? 1.0f : ((n_air < 0.0f) ? -1.0f : 0.0f);
                    sp_new = fmaxf(sgn_na * fmaxf(fabsf(n_air) - env_clutch_drag, 0.0f) / denom_sat, omega_min);
                    ST(SO_RPLAY + wid, (env_backlash > 0.0f) ? fminf(fmaxf(play + sp_new * h, 0.0f), env_backlash) : 0.0f);
                } else {
                    sp_new = sp * coast_decay;
                }
            }
            ST(SO_SPIN + wid, sp_new);
            ST(SO_ANG + wid, LD(SO_ANG + wid) + h * sp_new);
            ST(SO_SUP + wid, normal);

            w_w0[wl] = 0.0f; w_w1[wl] = 0.0f; w_w2[wl] = 0.0f; w_wpiv[wl] = 0.0f;
            #pragma unroll
            for (int r = 0; r < 6; ++r) w_fp[wl][r] = 0.0f;

            if (active) {
                cur_mode |= (1u << wl);
                if (!free_r) cur_mode |= (1u << (4 + wl));
                if (sliding) cur_mode |= (1u << (8 + wl));
                float Fw[3] = {
                    f0 * fwd[0] + f1_tot * lat[0] + normal * up_g[0],
                    f0 * fwd[1] + f1_tot * lat[1] + normal * up_g[1],
                    f0 * fwd[2] + f1_tot * lat[2] + normal * up_g[2]
                };
                float rt[3], toff[3];
                cross3f(rim, Fw, rt);
                cross3f(offset, Fw, toff);
                float rt_ax = dot3f(rt, axle);
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    w_fp[wl][c] = Fw[c];
                    w_fp[wl][3 + c] = toff[c] + rt[c] - axle[c] * rt_ax + reaction * axle[c];
                }
                w_fp[wl][5] += tau_z;
                if (implicit_contact) {
                    float cj0[3], cj1[3], cj2[3];
                    cross3f(arm, fwd, cj0); cross3f(arm, lat, cj1); cross3f(arm, up_g, cj2);
                    w_j0[wl][0] = fwd[0]; w_j0[wl][1] = fwd[1]; w_j0[wl][2] = fwd[2];
                    w_j0[wl][3] = cj0[0]; w_j0[wl][4] = cj0[1]; w_j0[wl][5] = cj0[2];
                    w_j1[wl][0] = lat[0]; w_j1[wl][1] = lat[1]; w_j1[wl][2] = lat[2];
                    w_j1[wl][3] = cj1[0]; w_j1[wl][4] = cj1[1]; w_j1[wl][5] = cj1[2];
                    w_j2[wl][0] = up_g[0]; w_j2[wl][1] = up_g[1]; w_j2[wl][2] = up_g[2];
                    w_j2[wl][3] = cj2[0]; w_j2[wl][4] = cj2[1]; w_j2[wl][5] = cj2[2];
                    w_s0[wl] = ct_fwd * tv0; w_s1[wl] = ct_lat * tv1; w_s2[wl] = cn_tan * vn;
                    w_spiv[wl] = c_piv * vp[5]; w_k2[wl] = h * kn_tan * vn;
                    w_w0[wl] = h * ct_fwd; w_w1[wl] = h * ct_lat;
                    w_w2[wl] = h * cn_tan + h * h * kn_tan;
                    w_wpiv[wl] = h * c_piv;
                }
            }
        }

        // Optional pipe/corridor plate wall contact
        float f_pw[2][3] = {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
        float f_pw_ex[2][6] = {{0.0f}, {0.0f}};
        float k_pw[2][6] = {{0.0f}, {0.0f}};
        if (HAS_PIPE) {
            #pragma unroll
            for (int side = 0; side < 2; ++side) {
                const int p = p0 + side;
                const float* xp = (side == 0) ? x0 : x1;
                const float* vp = (side == 0) ? v0 : v1;
                float fn_w = 0.0f, lat_s = 0.0f;
                if (use_pipe) {
                    eval_pipe_contact_f(xp, vp, pcfg, 0.074f, h, implicit_contact ? 1 : 0, 1.0f, 18.0f, f_pw[side], k_pw[side], fn_w, lat_s, f_pw_ex[side]);
                } else {
                    const float y_c = wcfg[0], y_al = wcfg[1], x_en = wcfg[2], x_ex = wcfg[3], k_w = wcfg[4];
                    lat_s = xp[1] - y_c;
                    if (k_w > 0.0f && y_al < 10.0f) {
                        const float px_w = xp[0];
                        const bool in_fun = (px_w <= x_en + 0.08f) && (px_w > x_en);
                        const bool in_cor = (px_w <= x_en) && (px_w >= x_ex);
                        if (in_fun || in_cor) {
                            float u_fun = fminf(fmaxf((x_en + 0.08f - px_w) / 0.08f, 0.0f), 1.0f);
                            float y_lim = in_fun ? (y_al + 0.055f * (1.0f - u_fun)) : y_al;
                            float pen_w = fabsf(lat_s) - y_lim;
                            if (pen_w > 0.0f) {
                                float sgn_w = (lat_s >= 0.0f) ? 1.0f : -1.0f;
                                fn_w = fmaxf(k_w * pen_w + 18.0f * (vp[1] * sgn_w), 0.0f);
                                if (fn_w > 0.0f) {
                                    float th_vx = tanhf(vp[0] / 0.015f);
                                    f_pw[side][1] += -sgn_w * fn_w;
                                    f_pw[side][0] += -0.35f * fn_w * th_vx;
                                    if (implicit_contact) {
                                        f_pw_ex[side][1] += 18.0f * vp[1];
                                        float ct_wx = (0.35f * fn_w / 0.015f) * fmaxf(1.0f - th_vx * th_vx, 0.0f);
                                        f_pw_ex[side][0] += ct_wx * vp[0];
                                        f_pw_ex[side][4] -= (h * k_w) * vp[1];
                                        k_pw[side][0] += h * ct_wx;
                                        k_pw[side][2] += h * 18.0f + h * h * k_w;
                                    }
                                }
                            }
                        }
                    }
                }
                ST(SO_LWALL + p, fn_w);
                ST(SO_LLAT + p, lat_s);
                if (fn_w > 0.0f) cur_mode |= (1u << (12 + side));
            }
        } else {
            ST(SO_LWALL + p0, 0.0f);
            ST(SO_LWALL + p1, 0.0f);
            ST(SO_LLAT + p0, 0.0f);
            ST(SO_LLAT + p1, 0.0f);
        }

        // Per-segment adaptive rebuild decision!
        int do_rebuild = (force_rebuild || (cur_mode != (seg_mode[s] & 0xFFFFu)) || ((seg_mode[s] & 0x80000000u) != 0u)) ? 1 : 0;
        const int imp_c = (implicit_contact && do_rebuild) ? 1 : 0;

        if (do_rebuild) {
            // Zero bank-conflict-free SMEM 12x12 lower triangle for segment s
            #pragma unroll
            for (int idx = 0; idx < 78; ++idx) smem_S[idx][tid] = 0.0f;
        }

        // Apply wheel + wall loads & implicit contact tangents directly into ext0/ext1 and smem_S!
        #pragma unroll
        for (int wl = 0; wl < 4; ++wl) {
            const int side = wl >> 1;
            float* extp = (side == 0) ? ext0 : ext1;
            if (cur_mode & (1u << wl)) {
                if (imp_c) {
                    #pragma unroll
                    for (int r = 0; r < 6; ++r) {
                        extp[r] += w_fp[wl][r] + w_s0[wl] * w_j0[wl][r] + w_s1[wl] * w_j1[wl][r] + w_s2[wl] * w_j2[wl][r];
                    }
                    extp[5] += w_spiv[wl];
                    const int base_rc = side * 6;
                    #pragma unroll
                    for (int r = 0; r < 6; ++r) {
                        const int gr = base_rc + r;
                        const int roff = (gr * (gr + 1)) >> 1;
                        #pragma unroll
                        for (int c = 0; c <= r; ++c) {
                            smem_S[roff + base_rc + c][tid] +=
                                w_w0[wl] * w_j0[wl][r] * w_j0[wl][c]
                                + w_w1[wl] * w_j1[wl][r] * w_j1[wl][c]
                                + w_w2[wl] * w_j2[wl][r] * w_j2[wl][c];
                        }
                    }
                    const int d5 = base_rc + 5;
                    smem_S[((d5 * (d5 + 1)) >> 1) + d5][tid] += w_wpiv[wl];
                } else if (implicit_contact) {
                    #pragma unroll
                    for (int r = 0; r < 6; ++r) extp[r] += w_fp[wl][r] - w_k2[wl] * w_j2[wl][r];
                } else {
                    #pragma unroll
                    for (int r = 0; r < 6; ++r) extp[r] += w_fp[wl][r];
                }
            }
        }
        if (HAS_PIPE) {
            #pragma unroll
            for (int side = 0; side < 2; ++side) {
                float* extp = (side == 0) ? ext0 : ext1;
                const int pw_off = imp_c ? 0 : (implicit_contact ? 3 : -1);
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    extp[c] += f_pw[side][c] + ((pw_off >= 0) ? f_pw_ex[side][pw_off + c] : 0.0f);
                }
                if (imp_c) {
                    const int base_rc = side * 6;
                    int kidx = 0;
                    #pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        const int gr = base_rc + r;
                        const int roff = (gr * (gr + 1)) >> 1;
                        #pragma unroll
                        for (int c = 0; c <= r; ++c) {
                            smem_S[roff + base_rc + c][tid] += k_pw[side][kidx++];
                        }
                    }
                }
            }
        }

        // 2d. 8 Spring-Steel Strips for Segment s (fused elastic + damping + optional bow contact!)
        float rhs[12] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float seg_bow_wall = 0.0f;
        float seg_bow_minz = 1.0f;
        uint32_t bow_bits = 0u;
        const float k_sc = h * (h + beta);
        const float damp_sc = -(h + beta);

        for (int k = 0; k < 8; ++k) {
            float P0k[3], P1k[3];
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
                P0k[i] = x0[i] + R0[i * 3 + 0] * c_rom.t_p0[k][0] + R0[i * 3 + 1] * c_rom.t_p0[k][1] + R0[i * 3 + 2] * c_rom.t_p0[k][2];
                P1k[i] = x1[i] + R1[i * 3 + 0] * c_rom.t_p1[k][0] + R1[i * 3 + 1] * c_rom.t_p1[k][1] + R1[i * 3 + 2] * c_rom.t_p1[k][2];
            }
            float Q0k[4], Q1k[4], Q0c[4], Qrel[4], wk[3];
            qmulf(x0 + 3, c_rom.q_sr[k], Q0k);
            qmulf(x1 + 3, c_rom.q_sr[k], Q1k);
            qconjf(Q0k, Q0c);
            qmulf(Q0c, Q1k, Qrel);
            qlogf(Qrel, wk);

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
            float u6[6] = {L_rest - ut_raw[0], ut_raw[1], ut_raw[2], wk[0], wk[1], wk[2]};
            float xa_c = fminf(fmaxf(u6[0], -0.015f), 0.055f);
            float yr_c = fminf(fmaxf(u6[1], -0.025f), 0.025f);
            float zl_c = fminf(fmaxf(u6[2], -0.025f), 0.025f);
            float tx_c = fminf(fmaxf(u6[3], -0.55f), 0.55f);
            float by_c = fminf(fmaxf(u6[4], -0.55f), 0.55f);
            float bz_c = fminf(fmaxf(u6[5], -0.55f), 0.55f);

            float g_nl[6];
            eval_1strip_nl_grad_f(xa_c, yr_c, zl_c, tx_c, by_c, bz_c, c_rom.coef_nl, g_nl);

            float y_loc[6];
            #pragma unroll
            for (int r = 0; r < 6; ++r) {
                float acc = g_nl[r];
                #pragma unroll
                for (int c = 0; c < 6; ++c) acc += c_rom.K0_u[r][c] * u6[c];
                y_loc[r] = acc;
            }
            float f_loc[3] = {y_loc[0], -y_loc[1], -y_loc[2]};
            float m_loc[3] = {-y_loc[3], -y_loc[4], -y_loc[5]};

            float r0[3] = {Pmid[0] - x0[0], Pmid[1] - x0[1], Pmid[2] - x0[2]};
            float r1[3] = {Pmid[0] - x1[0], Pmid[1] - x1[1], Pmid[2] - x1[2]};

            // Fuse damping wrench into f_loc/m_loc when NOT rebuilding tangent (saves 2 matvecs/strip!)
            if (!do_rebuild) {
                float cr0[3], cr1[3];
                cross3f(v0 + 3, r0, cr0);
                cross3f(v1 + 3, r1, cr1);
                float dv_lin[3] = {(v1[0] + cr1[0]) - (v0[0] + cr0[0]), (v1[1] + cr1[1]) - (v0[1] + cr0[1]), (v1[2] + cr1[2]) - (v0[2] + cr0[2])};
                float dv_ang[3] = {v1[3] - v0[3], v1[4] - v0[4], v1[5] - v0[5]};
                float dv_loc[6];
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    dv_loc[i] = Rmid[0 * 3 + i] * dv_lin[0] + Rmid[1 * 3 + i] * dv_lin[1] + Rmid[2 * 3 + i] * dv_lin[2];
                    dv_loc[3 + i] = Rmid[0 * 3 + i] * dv_ang[0] + Rmid[1 * 3 + i] * dv_ang[1] + Rmid[2 * 3 + i] * dv_ang[2];
                }
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    float d_f = 0.0f, d_m = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 6; ++c) {
                        d_f += c_rom.K0_std[r][c] * dv_loc[c];
                        d_m += c_rom.K0_std[3 + r][c] * dv_loc[c];
                    }
                    f_loc[r] += damp_sc * d_f;
                    m_loc[r] += damp_sc * d_m;
                }
            }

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

            // Optional 3-point analytic strip-bow ground & curved-pipe contact
            float bow_k_c[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float r0b[3] = {0.0f, 0.0f, 0.0f}, r1b[3] = {0.0f, 0.0f, 0.0f};
            if (HAS_PIPE && (strip_node_contact || use_pipe)) {
                float xa2 = xa_c * xa_c, xa3 = xa2 * xa_c, bz2 = bz_c * bz_c;
                float bow_y_mid = c_rom.bow_coef[0] + c_rom.bow_coef[1] * xa_c + c_rom.bow_coef[2] * xa2
                                + c_rom.bow_coef[3] * xa3 + c_rom.bow_coef[4] * yr_c + c_rom.bow_coef[5] * bz2;
                float qx = c_rom.bow_q_coef[0] + c_rom.bow_q_coef[1] * xa_c + c_rom.bow_q_coef[2] * xa2 + c_rom.bow_q_coef[3] * bz2;
                float qy_avg = c_rom.bow_q_coef[4] + c_rom.bow_q_coef[5] * xa_c + c_rom.bow_q_coef[6] * xa2
                             + c_rom.bow_q_coef[7] * xa3 + c_rom.bow_q_coef[8] * yr_c + c_rom.bow_q_coef[9] * bz2;
                float qy_diff = c_rom.bow_q_coef[10] * yr_c + c_rom.bow_q_coef[11] * bz_c
                              + c_rom.bow_q_coef[12] * (xa_c * yr_c) + c_rom.bow_q_coef[13] * (xa_c * bz_c);
                float ex_m[3] = {Rmid[0], Rmid[3], Rmid[6]};
                float ey_m[3] = {Rmid[1], Rmid[4], Rmid[7]};
                const float w0_pts[3] = {0.75f, 0.50f, 0.25f};
                const float kg_pts[3] = {1000.0f, 1600.0f, 1000.0f};
                const float cg_pts[3] = {3.5f, 6.0f, 3.5f};
                #pragma unroll
                for (int pi = 0; pi < 3; ++pi) {
                    float sx_p = (pi == 0) ? -qx : ((pi == 2) ? qx : 0.0f);
                    float sy_p = (pi == 0) ? (qy_avg - qy_diff) : ((pi == 2) ? (qy_avg + qy_diff) : bow_y_mid);
                    float pb_pt[3] = {
                        Pmid[0] + sx_p * ex_m[0] + sy_p * ey_m[0],
                        Pmid[1] + sx_p * ex_m[1] + sy_p * ey_m[1],
                        Pmid[2] + sx_p * ex_m[2] + sy_p * ey_m[2]
                    };
                    float r0_p[3] = {pb_pt[0] - x0[0], pb_pt[1] - x0[1], pb_pt[2] - x0[2]};
                    float r1_p[3] = {pb_pt[0] - x1[0], pb_pt[1] - x1[1], pb_pt[2] - x1[2]};
                    if (pi == 1) {
                        r0b[0] = r0_p[0]; r0b[1] = r0_p[1]; r0b[2] = r0_p[2];
                        r1b[0] = r1_p[0]; r1b[1] = r1_p[1]; r1b[2] = r1_p[2];
                    }
                    float cr0p[3], cr1p[3];
                    cross3f(v0 + 3, r0_p, cr0p);
                    cross3f(v1 + 3, r1_p, cr1p);
                    float w0p = w0_pts[pi], w1p = 1.0f - w0p;
                    float vb_pt[3] = {
                        w0p * (v0[0] + cr0p[0]) + w1p * (v1[0] + cr1p[0]),
                        w0p * (v0[1] + cr0p[1]) + w1p * (v1[1] + cr1p[1]),
                        w0p * (v0[2] + cr0p[2]) + w1p * (v1[2] + cr1p[2])
                    };
                    float z_gb = 0.0f, up_gb[3] = {0.0f, 0.0f, 1.0f};
                    if (!FLAT_GROUND) {
                        z_gb = gg[0] * pb_pt[0] + gg[1] * pb_pt[1];
                        float dzx = gg[0], dzy = gg[1];
                        if (gg[2] != 0.0f) {
                            float s_x = sinf(gg[3] * pb_pt[0]), c_x = cosf(gg[3] * pb_pt[0]);
                            float s_y = sinf(gg[4] * pb_pt[1]), c_y = cosf(gg[4] * pb_pt[1]);
                            z_gb += gg[2] * s_x * c_y;
                            dzx += gg[2] * gg[3] * c_x * c_y;
                            dzy -= gg[2] * gg[4] * s_x * s_y;
                        }
                        if (has_obs) {
                            eval_obs_field_soa_f(pb_pt[0], pb_pt[1], pr, b, S, z_gb, dzx, dzy);
                        }
                        float ur[3] = {-dzx, -dzy, 1.0f};
                        unit3f(ur, up_gb);
                    }
                    float clr = (pb_pt[2] - z_gb) * up_gb[2];
                    seg_bow_minz = fminf(seg_bow_minz, clr);
                    float fb_p[3] = {0.0f, 0.0f, 0.0f};
                    float kb_p[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    const int imp_bp = (pi == 1) ? (do_rebuild ? 1 : 2) : 0;
                    float fn_g = 0.0f;
                    float fn_pb = 0.0f;
                    if (ground_contact && strip_node_contact) {
                        float pen_g = 0.002f - clr;
                        if (pen_g > 0.0f) {
                            accumulate_surface_contact_3d_f(vb_pt, pen_g, up_gb, kg_pts[pi], cg_pts[pi], 0.35f, h, imp_bp, fb_p, kb_p, fn_g);
                        }
                    }
                    if (use_pipe) {
                        float lat_pb = 0.0f;
                        const float k_sc_bow = (pi == 1) ? 0.34f : 0.22f;
                        const float c_w_bow = (pi == 1) ? 6.8f : 4.4f;
                        eval_pipe_contact_f(pb_pt, vb_pt, pcfg, 0.002f, h, imp_bp, k_sc_bow, c_w_bow, fb_p, kb_p, fn_pb, lat_pb);
                        seg_bow_wall += fn_pb;
                    }
                    if (pi == 1 && (fn_g > 0.0f || fn_pb > 0.0f)) {
                        bow_bits |= (1u << k);
                        #pragma unroll
                        for (int q = 0; q < 6; ++q) bow_k_c[q] = kb_p[q];
                    }
                    if (fb_p[0] != 0.0f || fb_p[1] != 0.0f || fb_p[2] != 0.0f) {
                        float t0b[3], t1b[3];
                        cross3f(r0_p, fb_p, t0b);
                        cross3f(r1_p, fb_p, t1b);
                        float wh0 = w0p * h, wh1 = w1p * h;
                        #pragma unroll
                        for (int c = 0; c < 3; ++c) {
                            rhs[c] += wh0 * fb_p[c];
                            rhs[3 + c] += wh0 * t0b[c];
                            rhs[6 + c] += wh1 * fb_p[c];
                            rhs[9 + c] += wh1 * t1b[c];
                        }
                    }
                }
            }

            if (!do_rebuild) continue;

            // Assemble strip k's exact SPD tangent h*(h+beta) * G^T Rmid K0_std Rmid^T G directly into smem_S!
            float Kw00[3][3], Kw01[3][3], Kw11[3][3], T[3][3];
            #pragma unroll
            for (int i = 0; i < 3; ++i)
                #pragma unroll
                for (int j = 0; j < 3; ++j)
                    T[i][j] = k_sc * (Rmid[i * 3 + 0] * c_rom.K0_std[0][j] + Rmid[i * 3 + 1] * c_rom.K0_std[1][j] + Rmid[i * 3 + 2] * c_rom.K0_std[2][j]);
            #pragma unroll
            for (int i = 0; i < 3; ++i)
                #pragma unroll
                for (int j = 0; j < 3; ++j)
                    Kw00[i][j] = T[i][0] * Rmid[j * 3 + 0] + T[i][1] * Rmid[j * 3 + 1] + T[i][2] * Rmid[j * 3 + 2];
            #pragma unroll
            for (int i = 0; i < 3; ++i)
                #pragma unroll
                for (int j = 0; j < 3; ++j)
                    T[i][j] = k_sc * (Rmid[i * 3 + 0] * c_rom.K0_std[0][3 + j] + Rmid[i * 3 + 1] * c_rom.K0_std[1][3 + j] + Rmid[i * 3 + 2] * c_rom.K0_std[2][3 + j]);
            #pragma unroll
            for (int i = 0; i < 3; ++i)
                #pragma unroll
                for (int j = 0; j < 3; ++j)
                    Kw01[i][j] = T[i][0] * Rmid[j * 3 + 0] + T[i][1] * Rmid[j * 3 + 1] + T[i][2] * Rmid[j * 3 + 2];
            #pragma unroll
            for (int i = 0; i < 3; ++i)
                #pragma unroll
                for (int j = 0; j < 3; ++j)
                    T[i][j] = k_sc * (Rmid[i * 3 + 0] * c_rom.K0_std[3][3 + j] + Rmid[i * 3 + 1] * c_rom.K0_std[4][3 + j] + Rmid[i * 3 + 2] * c_rom.K0_std[5][3 + j]);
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
            // Overwrite D0 with D1 & accumulate Block (1,1)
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

            // Optional bow contact implicit stiffness (rare — skipped for 95%+ of strips!)
            if (HAS_PIPE && ((bow_k_c[0] + bow_k_c[2] + bow_k_c[5]) > 0.0f)) {
                float Kb[3][3] = {
                    {bow_k_c[0], bow_k_c[1], bow_k_c[3]},
                    {bow_k_c[1], bow_k_c[2], bow_k_c[4]},
                    {bow_k_c[3], bow_k_c[4], bow_k_c[5]}
                };
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    int r0o = (r * (r + 1)) >> 1;
                    int r6o = ((6 + r) * (7 + r)) >> 1;
                    #pragma unroll
                    for (int c = 0; c <= r; ++c) {
                        float qk = 0.25f * Kb[r][c];
                        smem_S[r0o + c][tid] += qk;
                        smem_S[r6o + 6 + c][tid] += qk;
                    }
                    #pragma unroll
                    for (int c = 0; c < 3; ++c) smem_S[r6o + c][tid] += 0.25f * Kb[r][c];
                }
            }
        }
        ST(SO_SWALL + s, seg_bow_wall);
        ST(SO_SMINZ + s, seg_bow_minz);

        // Update per-segment mode tracker (flag dirty bit if bow contact toggled during cached step)
        if (do_rebuild) {
            seg_mode[s] = cur_mode | (bow_bits << 16);
        } else if (HAS_PIPE && (bow_bits != ((seg_mode[s] >> 16) & 0xFFu))) {
            seg_mode[s] |= 0x80000000u;
        }

        // 2e. 12x12 SPD Cholesky Solve + SE(3) Integration for plates p0 & p1
        const float m0 = LP(PO_PMASS + p0) * mass_scale;
        const float m1 = LP(PO_PMASS + p1) * mass_scale;
        const float s0_m = m0 * (1.0f / 0.28f);
        const float s1_m = m1 * (1.0f / 0.28f);
        const float dm0[6] = {m0, m0, m0, c_rom.plate_inertia[0] * s0_m, c_rom.plate_inertia[1] * s0_m, c_rom.plate_inertia[2] * s0_m};
        const float dm1[6] = {m1, m1, m1, c_rom.plate_inertia[0] * s1_m, c_rom.plate_inertia[1] * s1_m, c_rom.plate_inertia[2] * s1_m};

        float* L_seg_base = chol_ws + ((int64_t)(s * 90) * S + b);
        if (do_rebuild) {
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
            if (!chol_factor_and_solve_smem_soa(smem_S, tid, inv_d, rhs)) {
                env_failed = true;
                seg_mode[s] |= 0x80000000u;
            } else {
                if (save_cache) {
                    #pragma unroll
                    for (int idx = 0; idx < 78; ++idx) L_seg_base[(int64_t)idx * S] = smem_S[idx][tid];
                    #pragma unroll
                    for (int i = 0; i < 12; ++i) L_seg_base[(int64_t)(78 + i) * S] = inv_d[i];
                }
                se3_integrate_f(x0, rhs, h);
                se3_integrate_f(x1, rhs + 6, h);
                #pragma unroll
                for (int c = 0; c < 6; ++c) {
                    ST(SO_V + p0 * 6 + c, rhs[c]);
                    ST(SO_V + p1 * 6 + c, rhs[6 + c]);
                }
                #pragma unroll
                for (int c = 0; c < 7; ++c) {
                    ST(SO_X + p0 * 7 + c, x0[c]);
                    ST(SO_X + p1 * 7 + c, x1[c]);
                }
            }
        } else {
            const float ray_m = rayleigh_alpha * h;
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                float gc = (c == 2) ? (-9.81f * h) : 0.0f;
                rhs[c] += h * ext0[c] + dm0[c] * (gc - ray_m * v0[c]);
                rhs[6 + c] += h * ext1[c] + dm1[c] * (gc - ray_m * v1[c]);
            }
            chol_solve_only_soa_global(L_seg_base, S, rhs);
            bool ok = true;
            #pragma unroll
            for (int c = 0; c < 12; ++c) {
                if (!isfinite(rhs[c])) ok = false;
            }
            if (!ok) {
                env_failed = true;
            } else {
                #pragma unroll
                for (int c = 0; c < 6; ++c) {
                    v0[c] += rhs[c];
                    v1[c] += rhs[6 + c];
                    ST(SO_V + p0 * 6 + c, v0[c]);
                    ST(SO_V + p1 * 6 + c, v1[c]);
                }
                se3_integrate_f(x0, v0, h);
                se3_integrate_f(x1, v1, h);
                #pragma unroll
                for (int c = 0; c < 7; ++c) {
                    ST(SO_X + p0 * 7 + c, x0[c]);
                    ST(SO_X + p1 * 7 + c, x1[c]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Exported Kernels: AoS <-> SoA Pack/Unpack + Flat & General Hyper Advance
// ---------------------------------------------------------------------------

extern "C" __global__ void rom_hyper_pack_aos_to_soa(
    int B, int64_t S,
    float* __restrict__ st,
    float* __restrict__ pr,
    const float* __restrict__ x, const float* __restrict__ v,
    const float* __restrict__ servo, const float* __restrict__ target, const float* __restrict__ yaw_tgt,
    const float* __restrict__ spin, const float* __restrict__ angle, const float* __restrict__ memory,
    const float* __restrict__ tension, const float* __restrict__ support,
    const float* __restrict__ ratchet_play, const float* __restrict__ soil_sinkage,
    const float* __restrict__ wheel_mu, const float* __restrict__ mass_scale,
    const float* __restrict__ yaw_kp, const float* __restrict__ yaw_kd,
    const float* __restrict__ yaw_tlim, const float* __restrict__ yaw_slim,
    const float* __restrict__ sv_tlim, const float* __restrict__ sv_slim,
    const float* __restrict__ env_terrain, const float* __restrict__ env_dynamics,
    const float* __restrict__ ground_geom, const float* __restrict__ pipe_cfg,
    const float* __restrict__ wall_cfg, const float* __restrict__ plate_masses,
    const float* __restrict__ rayleigh_beta,
    const float* __restrict__ plate_terrain,
    const bool* __restrict__ use_plate_terrain,
    const float* __restrict__ obs_field
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    auto ST = [&](int off, float val) { st[(int64_t)off * S + b] = val; };
    auto SP = [&](int off, float val) { pr[(int64_t)off * S + b] = val; };

    for (int i = 0; i < 7 * H_PLATES; ++i) ST(SO_X + i, x[(int64_t)b * (7 * H_PLATES) + i]);
    for (int i = 0; i < 6 * H_PLATES; ++i) ST(SO_V + i, v[(int64_t)b * (6 * H_PLATES) + i]);
    for (int i = 0; i < H_PLATES; ++i) {
        ST(SO_SV + i, servo[(int64_t)b * H_PLATES + i]);
        ST(SO_TGT + i, target[(int64_t)b * H_PLATES + i]);
        ST(SO_LWALL + i, 0.0f);
        ST(SO_LLAT + i, 0.0f);
        SP(PO_PMASS + i, plate_masses[(int64_t)b * H_PLATES + i]);
    }
    for (int i = 0; i < H_YAW; ++i) {
        ST(SO_YAW + i, yaw_tgt[(int64_t)b * H_YAW + i]);
        ST(SO_LYAW + i, 0.0f);
    }
    for (int i = 0; i < H_WHEELS; ++i) {
        ST(SO_SPIN + i, spin[(int64_t)b * H_WHEELS + i]);
        ST(SO_ANG + i, angle[(int64_t)b * H_WHEELS + i]);
        ST(SO_RPLAY + i, ratchet_play[(int64_t)b * H_WHEELS + i]);
        ST(SO_SINK + i, soil_sinkage[(int64_t)b * H_WHEELS + i]);
        ST(SO_SUP + i, support[(int64_t)b * H_WHEELS + i]);
        ST(SO_MEM + i * 3 + 0, memory[(int64_t)b * (3 * H_WHEELS) + i * 3 + 0]);
        ST(SO_MEM + i * 3 + 1, memory[(int64_t)b * (3 * H_WHEELS) + i * 3 + 1]);
        ST(SO_MEM + i * 3 + 2, memory[(int64_t)b * (3 * H_WHEELS) + i * 3 + 2]);
        ST(SO_SLIP + i * 2 + 0, 0.0f);
        ST(SO_SLIP + i * 2 + 1, 0.0f);
    }
    for (int i = 0; i < H_TEN; ++i) {
        ST(SO_TEN + i, tension[(int64_t)b * H_TEN + i]);
    }
    for (int i = 0; i < H_SEGS; ++i) {
        ST(SO_SWALL + i, 0.0f);
        ST(SO_SMINZ + i, 1.0f);
    }
    for (int i = 0; i < 5; ++i) {
        SP(PO_TERR + i, env_terrain[(int64_t)b * 5 + i]);
        SP(PO_GGEOM + i, ground_geom[(int64_t)b * 5 + i]);
        SP(PO_WALL + i, wall_cfg[(int64_t)b * 5 + i]);
    }
    for (int i = 0; i < 8; ++i) SP(PO_DYN + i, env_dynamics[(int64_t)b * 8 + i]);
    for (int i = 0; i < 12; ++i) SP(PO_PIPE + i, pipe_cfg[(int64_t)b * 12 + i]);
    SP(PO_WMU, wheel_mu[b]);
    SP(PO_MSCALE, mass_scale[b]);
    SP(PO_YKP, yaw_kp[b]);
    SP(PO_YKD, yaw_kd[b]);
    SP(PO_YTLIM, yaw_tlim[b]);
    SP(PO_YSLIM, yaw_slim[b]);
    SP(PO_SVTLIM, sv_tlim[b]);
    SP(PO_SVSLIM, sv_slim[b]);
    SP(PO_BETA, rayleigh_beta[b]);
    SP(PO_USE_PT, use_plate_terrain[b] ? 1.0f : 0.0f);
    for (int i = 0; i < 9 * H_PLATES; ++i) SP(PO_PTERR + i, plate_terrain[(int64_t)b * (9 * H_PLATES) + i]);
    for (int i = 0; i < 16; ++i) SP(PO_OBS + i, obs_field[(int64_t)b * 16 + i]);
}

extern "C" __global__ void rom_hyper_unpack_soa_to_aos(
    int B, int64_t S,
    const float* __restrict__ st,
    float* __restrict__ x, float* __restrict__ v,
    float* __restrict__ servo, float* __restrict__ target, float* __restrict__ yaw_tgt,
    float* __restrict__ spin, float* __restrict__ angle,
    float* __restrict__ memory, float* __restrict__ tension, float* __restrict__ support,
    float* __restrict__ last_slip, float* __restrict__ last_yaw_t,
    float* __restrict__ ratchet_play, float* __restrict__ soil_sinkage,
    float* __restrict__ last_wall, float* __restrict__ last_strip_wall,
    float* __restrict__ last_strip_minz
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    auto LD = [&](int off) -> float { return st[(int64_t)off * S + b]; };

    for (int i = 0; i < 7 * H_PLATES; ++i) x[(int64_t)b * (7 * H_PLATES) + i] = LD(SO_X + i);
    for (int i = 0; i < 6 * H_PLATES; ++i) v[(int64_t)b * (6 * H_PLATES) + i] = LD(SO_V + i);
    for (int i = 0; i < H_PLATES; ++i) {
        servo[(int64_t)b * H_PLATES + i] = LD(SO_SV + i);
        target[(int64_t)b * H_PLATES + i] = LD(SO_TGT + i);
        last_wall[(int64_t)b * H_PLATES + i] = LD(SO_LWALL + i);
    }
    for (int i = 0; i < H_YAW; ++i) {
        yaw_tgt[(int64_t)b * H_YAW + i] = LD(SO_YAW + i);
        last_yaw_t[(int64_t)b * H_YAW + i] = LD(SO_LYAW + i);
    }
    for (int i = 0; i < H_WHEELS; ++i) {
        spin[(int64_t)b * H_WHEELS + i] = LD(SO_SPIN + i);
        angle[(int64_t)b * H_WHEELS + i] = LD(SO_ANG + i);
        ratchet_play[(int64_t)b * H_WHEELS + i] = LD(SO_RPLAY + i);
        soil_sinkage[(int64_t)b * H_WHEELS + i] = LD(SO_SINK + i);
        support[(int64_t)b * H_WHEELS + i] = LD(SO_SUP + i);
        memory[(int64_t)b * (3 * H_WHEELS) + i * 3 + 0] = LD(SO_MEM + i * 3 + 0);
        memory[(int64_t)b * (3 * H_WHEELS) + i * 3 + 1] = LD(SO_MEM + i * 3 + 1);
        memory[(int64_t)b * (3 * H_WHEELS) + i * 3 + 2] = LD(SO_MEM + i * 3 + 2);
        last_slip[(int64_t)b * (2 * H_WHEELS) + i * 2 + 0] = LD(SO_SLIP + i * 2 + 0);
        last_slip[(int64_t)b * (2 * H_WHEELS) + i * 2 + 1] = LD(SO_SLIP + i * 2 + 1);
    }
    for (int i = 0; i < H_TEN; ++i) {
        tension[(int64_t)b * H_TEN + i] = LD(SO_TEN + i);
    }
    for (int i = 0; i < H_SEGS; ++i) {
        last_strip_wall[(int64_t)b * H_SEGS + i] = LD(SO_SWALL + i);
        last_strip_minz[(int64_t)b * H_SEGS + i] = LD(SO_SMINZ + i);
    }
}

extern "C" __global__ void rom_hyper_unpack_params_soa_to_aos(
    int B, int64_t S,
    const float* __restrict__ pr,
    float* __restrict__ wheel_mu, float* __restrict__ mass_scale,
    float* __restrict__ yaw_kp, float* __restrict__ yaw_kd,
    float* __restrict__ yaw_tlim, float* __restrict__ yaw_slim,
    float* __restrict__ sv_tlim, float* __restrict__ sv_slim,
    float* __restrict__ env_terrain, float* __restrict__ env_dynamics,
    float* __restrict__ ground_geom, float* __restrict__ pipe_cfg,
    float* __restrict__ wall_cfg, float* __restrict__ plate_masses,
    float* __restrict__ rayleigh_beta,
    float* __restrict__ plate_terrain,
    bool* __restrict__ use_plate_terrain,
    float* __restrict__ obs_field
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    auto LP = [&](int off) -> float { return pr[(int64_t)off * S + b]; };

    wheel_mu[b] = LP(PO_WMU);
    mass_scale[b] = LP(PO_MSCALE);
    yaw_kp[b] = LP(PO_YKP);
    yaw_kd[b] = LP(PO_YKD);
    yaw_tlim[b] = LP(PO_YTLIM);
    yaw_slim[b] = LP(PO_YSLIM);
    sv_tlim[b] = LP(PO_SVTLIM);
    sv_slim[b] = LP(PO_SVSLIM);
    rayleigh_beta[b] = LP(PO_BETA);
    for (int i = 0; i < H_PLATES; ++i) plate_masses[(int64_t)b * H_PLATES + i] = LP(PO_PMASS + i);
    for (int i = 0; i < 5; ++i) {
        env_terrain[(int64_t)b * 5 + i] = LP(PO_TERR + i);
        ground_geom[(int64_t)b * 5 + i] = LP(PO_GGEOM + i);
        wall_cfg[(int64_t)b * 5 + i] = LP(PO_WALL + i);
    }
    for (int i = 0; i < 8; ++i) env_dynamics[(int64_t)b * 8 + i] = LP(PO_DYN + i);
    for (int i = 0; i < 12; ++i) pipe_cfg[(int64_t)b * 12 + i] = LP(PO_PIPE + i);
    use_plate_terrain[b] = (LP(PO_USE_PT) > 0.5f);
    for (int i = 0; i < 9 * H_PLATES; ++i) plate_terrain[(int64_t)b * (9 * H_PLATES) + i] = LP(PO_PTERR + i);
    for (int i = 0; i < 16; ++i) obs_field[(int64_t)b * 16 + i] = LP(PO_OBS + i);
}

extern "C" __global__ void __launch_bounds__(HYPER_THREADS, 8) rom_hyper_advance_flat_kernel(
    int B, int64_t S, int steps, int tangent_interval,
    float h, int ground_contact, float stop_gap,
    int crank_mode, float horn_r, float guide_d, float k_ten, float c_ten,
    int contact_model_id, int implicit_contact,
    float ground_kn, float ground_cn, float ground_hc_alpha, float ground_soil_exp,
    float ground_rut_relax_m, float wheel_pivot_mu, float rayleigh_alpha,
    int strip_node_contact, float wheel_mass_kg, float L_rest, float wrad, float tendon_rest_base,
    float* __restrict__ st,
    const float* __restrict__ pr,
    float* __restrict__ chol_ws,
    float* __restrict__ scratch,
    bool* __restrict__ failed
) {
    __shared__ float smem_S[78][HYPER_THREADS];
    const int tid = threadIdx.x;
    const int b = blockIdx.x * HYPER_THREADS + tid;
    if (b >= B) return;

    const int k_tan = (tangent_interval > 1) ? tangent_interval : 1;
    const int save_cache = (k_tan > 1) ? 1 : 0;
    uint32_t seg_mode[H_SEGS];
    #pragma unroll
    for (int s = 0; s < H_SEGS; ++s) seg_mode[s] = 0xFFFFFFFFu;
    bool env_failed = false;

    for (int step_i = 0; step_i < steps; ++step_i) {
        int force_reb = ((step_i % k_tan) == 0) ? 1 : 0;
        rom_hyper_substep_1t<false, true>(
            b, S, tid, smem_S, st, pr, chol_ws, scratch,
            force_reb, save_cache, seg_mode, env_failed,
            h, ground_contact, stop_gap, crank_mode, horn_r, guide_d, k_ten, c_ten,
            contact_model_id, implicit_contact, ground_kn, ground_cn, ground_hc_alpha,
            ground_soil_exp, ground_rut_relax_m, wheel_pivot_mu, rayleigh_alpha,
            strip_node_contact, wheel_mass_kg, L_rest, wrad, tendon_rest_base
        );
    }
    if (env_failed) *failed = true;
}

extern "C" __global__ void __launch_bounds__(HYPER_THREADS, 6) rom_hyper_advance_general_kernel(
    int B, int64_t S, int steps, int tangent_interval,
    float h, int ground_contact, float stop_gap,
    int crank_mode, float horn_r, float guide_d, float k_ten, float c_ten,
    int contact_model_id, int implicit_contact,
    float ground_kn, float ground_cn, float ground_hc_alpha, float ground_soil_exp,
    float ground_rut_relax_m, float wheel_pivot_mu, float rayleigh_alpha,
    int strip_node_contact, float wheel_mass_kg, float L_rest, float wrad, float tendon_rest_base,
    float* __restrict__ st,
    const float* __restrict__ pr,
    float* __restrict__ chol_ws,
    float* __restrict__ scratch,
    bool* __restrict__ failed
) {
    __shared__ float smem_S[78][HYPER_THREADS];
    const int tid = threadIdx.x;
    const int b = blockIdx.x * HYPER_THREADS + tid;
    if (b >= B) return;

    const int k_tan = (tangent_interval > 1) ? tangent_interval : 1;
    const int save_cache = (k_tan > 1) ? 1 : 0;
    uint32_t seg_mode[H_SEGS];
    #pragma unroll
    for (int s = 0; s < H_SEGS; ++s) seg_mode[s] = 0xFFFFFFFFu;
    bool env_failed = false;

    for (int step_i = 0; step_i < steps; ++step_i) {
        int force_reb = ((step_i % k_tan) == 0) ? 1 : 0;
        rom_hyper_substep_1t<true, false>(
            b, S, tid, smem_S, st, pr, chol_ws, scratch,
            force_reb, save_cache, seg_mode, env_failed,
            h, ground_contact, stop_gap, crank_mode, horn_r, guide_d, k_ten, c_ten,
            contact_model_id, implicit_contact, ground_kn, ground_cn, ground_hc_alpha,
            ground_soil_exp, ground_rut_relax_m, wheel_pivot_mu, rayleigh_alpha,
            strip_node_contact, wheel_mass_kg, L_rest, wrad, tendon_rest_base
        );
    }
    if (env_failed) *failed = true;
}

#if HYPER_COUNT == 5

// ---------------------------------------------------------------------------
// Kernel 3: Fused 50 Hz Policy-Step Hyper V2 Mega-Kernel (1 Thread = 1 Env!)
// Drop-in replacement for V1 rom_policy_step_kernel inside AutonomousPhaseEnv.
// ---------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(HYPER_THREADS, 6) rom_hyper_policy_step_kernel(
    int B, int64_t S, int steps_per_action, int substeps_per_sensor, int tangent_interval,
    float h, float sensor_dt, int ground_contact, float stop_gap,
    int crank_mode, float horn_r, float guide_d, float k_ten, float c_ten,
    int contact_model_id, int implicit_contact,
    float ground_kn, float ground_cn, float ground_hc_alpha, float ground_soil_exp,
    float ground_rut_relax_m, float wheel_pivot_mu, float rayleigh_alpha,
    int strip_node_contact, float wheel_mass_kg, float L_rest, float wrad, float tendon_rest_base,
    float* __restrict__ st,
    const float* __restrict__ pr,
    float* __restrict__ chol_ws,
    float* __restrict__ scratch,
    bool* __restrict__ failed,
    // Policy-step actuation, sensor delay/bias/noise & telemetry (AoS matching AutonomousPhaseEnv)
    const float* __restrict__ servo_des,      // [B, 10]
    const float* __restrict__ yaw_des,        // [B, 4]
    float* __restrict__ servo_targets,        // [B, 10]
    float* __restrict__ yaw_targets,          // [B, 4]
    const float* __restrict__ servo_gain_env, // [B, 1]
    const float* __restrict__ yaw_gain_env,   // [B, 1]
    const float* __restrict__ servo_slew_env, // [B, 1]
    const float* __restrict__ yaw_slew_env,   // [B, 1]
    const int32_t* __restrict__ delay_ticks,  // [B] or nullptr
    const float* __restrict__ joint_bias,     // [B, 14]
    const float* __restrict__ gyro_bias,      // [B, 3]
    const float* __restrict__ gravity_rot,    // [B, 3, 3]
    const float* __restrict__ sensor_noise,   // [B, steps_per_action, 20] or nullptr
    float* __restrict__ delayed_raw,          // [B, 20]
    float* __restrict__ prev_angles,          // [B, 14]
    float* __restrict__ dq,                   // [B, 14]
    float* __restrict__ out_packet,           // [B, 20]
    float* __restrict__ out_q,                // [B, 4]
    float* __restrict__ out_telemetry,        // [B, 8]
    // Optional zero-clone snapshot + fused Stage-3 velocity push + internal RNG noise/delay
    float* __restrict__ out_step_snap,        // [SNAP_FLOATS, S] or nullptr
    const int64_t* __restrict__ step_count,   // [B] or nullptr
    uint64_t rng_seed,
    int push_interval,
    float push_prob,
    float push_xy_max,
    float push_wz_max,
    float delay_prob,
    int max_delay_ticks,
    float obs_noise_mult,
    const float* __restrict__ noise_scale     // [20] or nullptr
) {
    __shared__ float smem_S[78][HYPER_THREADS];
    const int tid = threadIdx.x;
    const int b = blockIdx.x * HYPER_THREADS + tid;
    if (b >= B) return;

    auto LD = [&](int off) -> float { return st[(int64_t)off * S + b]; };
    auto ST = [&](int off, float val) { st[(int64_t)off * S + b] = val; };
    auto LP = [&](int off) -> float { return pr[(int64_t)off * S + b]; };

    uint64_t rng_st = rng_seed ^ ((uint64_t)(b + 1) * 0x9e3779b97f4a7c15ULL + 0x517cc1b727220a95ULL);

    const float sv_g = servo_gain_env[b];
    const float yw_g = yaw_gain_env[b];
    const float sv_sl = servo_slew_env[b];
    const float yw_sl = yaw_slew_env[b];
    int d_ticks = 0;
    if (delay_ticks != nullptr) {
        d_ticks = delay_ticks[b];
    } else if (delay_prob > 0.0f && max_delay_ticks > 0) {
        if (rng_u01_sm64(rng_st) < delay_prob) {
            int d_raw = 1 + (int)(rng_u01_sm64(rng_st) * (float)max_delay_ticks);
            d_ticks = (d_raw >= max_delay_ticks) ? (max_delay_ticks - 1) : d_raw;
            if (d_ticks < 1) d_ticks = 1;
        }
    }
    const float cap_mt = fminf(fmaxf(LP(PO_DYN + 3), 0.0f), 0.6f);
    const float exp_cap = expf(cap_mt);
    const float env_bl = LP(PO_DYN + 0);

    float sv_t[10], yw_t[4], sv_d[10], yw_d[4];
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        sv_t[i] = servo_targets[(int64_t)b * 10 + i];
        sv_d[i] = servo_des[(int64_t)b * 10 + i];
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        yw_t[i] = yaw_targets[(int64_t)b * 4 + i];
        yw_d[i] = yaw_des[(int64_t)b * 4 + i];
    }

    // Save compact pre-step snapshot directly in SoA (eliminates 4 full-batch .clone() calls!)
    if (out_step_snap != nullptr) {
        float mean0x = 0.0f, mean0y = 0.0f;
        #pragma unroll
        for (int p = 0; p < 10; ++p) {
            mean0x += LD(SO_X + p * 7 + 0);
            mean0y += LD(SO_X + p * 7 + 1);
        }
        out_step_snap[(int64_t)SN_AX0X * S + b] = LD(SO_X + 9 * 7 + 0) - LD(SO_X + 0);
        out_step_snap[(int64_t)SN_AX0Y * S + b] = LD(SO_X + 9 * 7 + 1) - LD(SO_X + 1);
        out_step_snap[(int64_t)SN_MEAN0X * S + b] = mean0x;
        out_step_snap[(int64_t)SN_MEAN0Y * S + b] = mean0y;
        #pragma unroll
        for (int i = 0; i < 10; ++i) {
            out_step_snap[(int64_t)(SN_OLD_SV + i) * S + b] = LD(SO_SV + i);
            out_step_snap[(int64_t)(SN_OLD_SVTGT + i) * S + b] = sv_t[i];
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out_step_snap[(int64_t)(SN_OLD_YWTGT + j) * S + b] = yw_t[j];
        }
    }

    // Fused zero-sync Stage-3 DR velocity push directly in SoA
    if (push_interval > 0 && push_prob > 0.0f && step_count != nullptr) {
        const int64_t sc_cur = step_count[b];
        if (sc_cur > 0 && (sc_cur % (int64_t)push_interval) == 0) {
            if (rng_u01_sm64(rng_st) < push_prob) {
                const float dvx = (2.0f * rng_u01_sm64(rng_st) - 1.0f) * push_xy_max;
                const float dvy = (2.0f * rng_u01_sm64(rng_st) - 1.0f) * push_xy_max;
                const float dwz = (2.0f * rng_u01_sm64(rng_st) - 1.0f) * push_wz_max;
                float cx = 0.0f, cy = 0.0f;
                #pragma unroll
                for (int p = 0; p < 10; ++p) {
                    cx += LD(SO_X + p * 7 + 0);
                    cy += LD(SO_X + p * 7 + 1);
                }
                cx *= 0.1f; cy *= 0.1f;
                #pragma unroll
                for (int p = 0; p < 10; ++p) {
                    const float rx = LD(SO_X + p * 7 + 0) - cx;
                    const float ry = LD(SO_X + p * 7 + 1) - cy;
                    ST(SO_V + p * 6 + 0, LD(SO_V + p * 6 + 0) + (dvx - dwz * ry));
                    ST(SO_V + p * 6 + 1, LD(SO_V + p * 6 + 1) + (dvy + dwz * rx));
                    ST(SO_V + p * 6 + 5, LD(SO_V + p * 6 + 5) + dwz);
                }
            }
        }
    }

    float pol_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};

    const int k_tan = (tangent_interval > 1) ? tangent_interval : 1;
    const int save_cache = (k_tan > 1) ? 1 : 0;
    uint32_t seg_mode[5] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    bool env_failed = false;

    const float inv_sdt = 1.0f / fmaxf(sensor_dt, 1e-6f);
    float last_pkt[20];
    float del_raw[20];
    float p_ang[14];
    float dq_l[14];
    #pragma unroll
    for (int i = 0; i < 20; ++i) del_raw[i] = delayed_raw[(int64_t)b * 20 + i];
    #pragma unroll
    for (int i = 0; i < 14; ++i) {
        p_ang[i] = prev_angles[(int64_t)b * 14 + i];
        dq_l[i] = dq[(int64_t)b * 14 + i];
    }
    float last_q4[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int tick = 0; tick < steps_per_action; ++tick) {
        float prev_sv[10];
        #pragma unroll
        for (int i = 0; i < 10; ++i) {
            prev_sv[i] = LD(SO_SV + i);
            float s_cmd = (tick < d_ticks) ? sv_t[i] : sv_d[i];
            float step_v = fminf(fmaxf(sv_g * (s_cmd - sv_t[i]), -sv_sl), sv_sl);
            sv_t[i] += step_v;
            ST(SO_TGT + i, sv_t[i]);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float y_cmd = (tick < d_ticks) ? yw_t[i] : yw_d[i];
            float step_y = fminf(fmaxf(yw_g * (y_cmd - yw_t[i]), -yw_sl), yw_sl);
            yw_t[i] += step_y;
            ST(SO_YAW + i, yw_t[i]);
        }

        // Run all physics substeps for this 50 Hz sensor tick
        for (int sub = 0; sub < substeps_per_sensor; ++sub) {
            int force_reb = ((sub % k_tan) == 0) ? 1 : 0;
            rom_hyper_substep_1t<true, false>(
                b, S, tid, smem_S, st, pr, chol_ws, scratch,
                force_reb, save_cache, seg_mode, env_failed,
                h, ground_contact, stop_gap, crank_mode, horn_r, guide_d, k_ten, c_ten,
                contact_model_id, implicit_contact, ground_kn, ground_cn, ground_hc_alpha,
                ground_soil_exp, ground_rut_relax_m, wheel_pivot_mu, rayleigh_alpha,
                strip_node_contact, wheel_mass_kg, L_rest, wrad, tendon_rest_base
            );
        }

        // Compute 4 inter-segment yaw angles & rates + yaw work
        float p_work = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int pa = 2 * j + 1, pb = 2 * j + 2;
            float qa[4] = {LD(SO_X + pa * 7 + 3), LD(SO_X + pa * 7 + 4), LD(SO_X + pa * 7 + 5), LD(SO_X + pa * 7 + 6)};
            float qb[4] = {LD(SO_X + pb * 7 + 3), LD(SO_X + pb * 7 + 4), LD(SO_X + pb * 7 + 5), LD(SO_X + pb * 7 + 6)};
            float Ra[9], Rb[9];
            qmatf(qa, Ra); qmatf(qb, Rb);
            float r00 = Ra[0] * Rb[0] + Ra[3] * Rb[3] + Ra[6] * Rb[6];
            float r10 = Ra[1] * Rb[0] + Ra[4] * Rb[3] + Ra[7] * Rb[6];
            last_q4[j] = atan2f(r10, r00);
            float yt = LD(SO_LYAW + j);
            float rate_j = (LD(SO_V + pb * 6 + 3) - LD(SO_V + pa * 6 + 3)) * Ra[2]
                         + (LD(SO_V + pb * 6 + 4) - LD(SO_V + pa * 6 + 4)) * Ra[5]
                         + (LD(SO_V + pb * 6 + 5) - LD(SO_V + pa * 6 + 5)) * Ra[8];
            p_work += (fabsf(yt * rate_j) + 2.5f * yt * yt) * sensor_dt;
        }
        // Tendon crank-lever + static Joule power
        #pragma unroll
        for (int p = 0; p < 10; ++p) {
            float sv = LD(SO_SV + p);
            float chord = fmaxf(sqrtf(guide_d * guide_d + horn_r * horn_r - 2.0f * guide_d * horn_r * cosf(sv)), 1e-7f);
            float lever;
            if (crank_mode) {
                lever = fminf(horn_r * guide_d * fabsf(sinf(sv)) / chord, horn_r);
            } else {
                float alpha = acosf(fminf(horn_r / fmaxf(guide_d, 1e-7f), 1.0f));
                lever = (sv <= alpha) ? (horn_r * guide_d * fabsf(sinf(sv)) / chord) : horn_r;
            }
            int seg = p >> 1, pair = p & 1;
            float tsum = LD(SO_TEN + seg * 4 + 2 * pair) + LD(SO_TEN + seg * 4 + 2 * pair + 1);
            float sv_trq = tsum * lever * exp_cap;
            p_work += sv_trq * fabsf(sv - prev_sv[p]) + 2.5f * sv_trq * sv_trq * sensor_dt;
        }

        // Exact wall forces, signed walls, strip min_z, and ratchet lock telemetry (mirrors V1 bit-for-bit!)
        float p_wf = 0.0f, p_wfs = 0.0f;
        #pragma unroll
        for (int p = 0; p < 10; ++p) {
            float wf = LD(SO_LWALL + p);
            float ls = LD(SO_LLAT + p);
            p_wf += wf;
            p_wfs += wf * ((ls >= 0.0f) ? 1.0f : -1.0f);
        }
        float s_wf = 0.0f, s_wfs = 0.0f, s_mz = 1.0f;
        #pragma unroll
        for (int seg = 0; seg < 5; ++seg) {
            float swf = LD(SO_SWALL + seg);
            float lat_seg = 0.5f * (LD(SO_LLAT + 2 * seg) + LD(SO_LLAT + 2 * seg + 1));
            s_wf += swf;
            s_wfs += swf * ((lat_seg >= 0.0f) ? 1.0f : -1.0f);
            s_mz = fminf(s_mz, LD(SO_SMINZ + seg));
        }
        float l_act = 0.0f, l_eng = 0.0f;
        #pragma unroll
        for (int w = 0; w < 20; ++w) {
            bool aw = LD(SO_SUP + w) > 1e-6f;
            bool lw = aw && (LD(SO_SPIN + w) <= 1e-3f) && ((env_bl <= 0.0f) || (LD(SO_RPLAY + w) <= 1e-4f));
            if (aw) l_act += 1.0f;
            if (lw) l_eng += 1.0f;
        }
        float wf_tot = p_wf + s_wf;
        pol_acc[0] += p_work;
        if (wf_tot > pol_acc[1]) pol_acc[1] = wf_tot;
        pol_acc[2] += wf_tot;
        pol_acc[3] += s_wf;
        pol_acc[4] += (p_wfs + s_wfs);
        if (s_mz < pol_acc[5]) pol_acc[5] = s_mz;
        pol_acc[6] += l_eng;
        pol_acc[7] += l_act;

        // Build raw 20D proprioceptive packet (10 servos + 4 yaws + Plate-4 IMU gyro + proj_g)
        float raw_pkt[20];
        #pragma unroll
        for (int i = 0; i < 10; ++i) raw_pkt[i] = LD(SO_SV + i) + joint_bias[(int64_t)b * 14 + i];
        #pragma unroll
        for (int j = 0; j < 4; ++j) raw_pkt[10 + j] = last_q4[j] + joint_bias[(int64_t)b * 14 + 10 + j];

        float q4p[4] = {LD(SO_X + 4 * 7 + 3), LD(SO_X + 4 * 7 + 4), LD(SO_X + 4 * 7 + 5), LD(SO_X + 4 * 7 + 6)};
        float R4[9]; qmatf(q4p, R4);
        float w4[3] = {LD(SO_V + 4 * 6 + 3), LD(SO_V + 4 * 6 + 4), LD(SO_V + 4 * 6 + 5)};
        const float* gb = gyro_bias + (int64_t)b * 3;
        raw_pkt[14] = -(R4[0] * w4[0] + R4[3] * w4[1] + R4[6] * w4[2]) + gb[0];
        raw_pkt[15] = -(R4[1] * w4[0] + R4[4] * w4[1] + R4[7] * w4[2]) + gb[1];
        raw_pkt[16] =  (R4[2] * w4[0] + R4[5] * w4[1] + R4[8] * w4[2]) + gb[2];

        float base_g[3] = {R4[6], R4[7], -R4[8]};
        const float* gr = gravity_rot + (int64_t)b * 9;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            raw_pkt[17 + r] = gr[r * 3 + 0] * base_g[0] + gr[r * 3 + 1] * base_g[1] + gr[r * 3 + 2] * base_g[2];
        }
        if (sensor_noise != nullptr) {
            const float* sn = sensor_noise + ((int64_t)b * steps_per_action + tick) * 20;
            #pragma unroll
            for (int i = 0; i < 20; ++i) raw_pkt[i] += sn[i];
        } else if (obs_noise_mult > 0.0f && noise_scale != nullptr) {
            #pragma unroll
            for (int i = 0; i < 20; i += 2) {
                float z0, z1;
                rng_gauss2_sm64(rng_st, z0, z1);
                raw_pkt[i] += z0 * noise_scale[i] * obs_noise_mult;
                raw_pkt[i + 1] += z1 * noise_scale[i + 1] * obs_noise_mult;
            }
        }
        #pragma unroll
        for (int i = 0; i < 20; ++i) {
            last_pkt[i] = del_raw[i];
            del_raw[i] = raw_pkt[i];
        }
        #pragma unroll
        for (int i = 0; i < 14; ++i) {
            dq_l[i] += 0.35f * ((last_pkt[i] - p_ang[i]) * inv_sdt - dq_l[i]);
            p_ang[i] = last_pkt[i];
        }
    }

    // Write final filtered targets, sensor buffers & telemetry
    #pragma unroll
    for (int i = 0; i < 10; ++i) servo_targets[(int64_t)b * 10 + i] = sv_t[i];
    #pragma unroll
    for (int i = 0; i < 4; ++i) yaw_targets[(int64_t)b * 4 + i] = yw_t[i];
    #pragma unroll
    for (int i = 0; i < 20; ++i) {
        delayed_raw[(int64_t)b * 20 + i] = del_raw[i];
        out_packet[(int64_t)b * 20 + i] = last_pkt[i];
    }
    #pragma unroll
    for (int i = 0; i < 14; ++i) {
        prev_angles[(int64_t)b * 14 + i] = p_ang[i];
        dq[(int64_t)b * 14 + i] = dq_l[i];
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) out_q[(int64_t)b * 4 + j] = last_q4[j];
    #pragma unroll
    for (int i = 0; i < 8; ++i) out_telemetry[(int64_t)b * 8 + i] = pol_acc[i];

    if (env_failed) *failed = true;
}


// ---------------------------------------------------------------------------
// Kernel 4: SoA-Native Pipe Membership + Arc Progress + Ground Height +
//           180-Pair Certified Wheel Clearance (Zero AoS Reads!)
// ---------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(256, 4) rom_hyper_eval_geom_clearance_soa_kernel(
    int B,
    int64_t S,
    int compute_clearance,
    const float* __restrict__ st,          // [STATE_FLOATS, S]
    const float* __restrict__ pr,          // [PARAM_FLOATS, S]
    bool* __restrict__ out_in_pipe,        // [B, 10]
    float* __restrict__ out_lat_off,       // [B, 10]
    float* __restrict__ out_arc_body,      // [B]
    float* __restrict__ out_zg_plates,     // [B, 10]
    float* __restrict__ out_clearance      // [B]
) {
    constexpr int WPB = 8;
    __shared__ float s_wc[WPB][20][3];
    __shared__ float s_wa[WPB][20][3];
    __shared__ float s_wscale[WPB][20];
    __shared__ uint8_t s_wvalid[WPB][20];
    __shared__ float s_pc[WPB][12];
    __shared__ float s_wc_cfg[WPB][5];
    __shared__ float s_gg[WPB][5];

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int b = blockIdx.x * WPB + wid;
    if (b >= B) return;

    auto LD = [&](int off) -> float { return st[(int64_t)off * S + b]; };
    auto LP = [&](int off) -> float { return pr[(int64_t)off * S + b]; };

    if (lane < 12) s_pc[wid][lane] = LP(PO_PIPE + lane);
    if (lane < 5) {
        s_wc_cfg[wid][lane] = LP(PO_WALL + lane);
        s_gg[wid][lane] = LP(PO_GGEOM + lane);
    }
    __syncwarp();

    float arc_contrib = 0.0f;
    if (lane < NUM_PLATES) {
        const int p = lane;
        const float px = LD(SO_X + p * 7 + 0);
        const float py = LD(SO_X + p * 7 + 1);
        const float pz = LD(SO_X + p * 7 + 2);

        const float* gg = s_gg[wid];
        float zg = gg[0] * px + gg[1] * py;
        if (gg[2] != 0.0f) zg += gg[2] * sinf(gg[3] * px) * cosf(gg[4] * py);
        out_zg_plates[(int64_t)b * NUM_PLATES + p] = zg;

        bool inp = false;
        float lat = 0.0f, s_p = 0.0f;
        eval_plate_pipe_mem_and_arc_f(px, py, s_pc[wid], s_wc_cfg[wid], inp, lat, s_p);
        out_in_pipe[(int64_t)b * NUM_PLATES + p] = inp;
        out_lat_off[(int64_t)b * NUM_PLATES + p] = lat;
        arc_contrib = ((p >= 7) ? (0.065f + 0.35f / 3.0f) : 0.065f) * s_p;

        if (compute_clearance) {
            float qp[4] = {
                LD(SO_X + p * 7 + 3), LD(SO_X + p * 7 + 4),
                LD(SO_X + p * 7 + 5), LD(SO_X + p * 7 + 6)
            };
            float Rp[9];
            qmatf(qp, Rp);
            float ax[3] = {Rp[1], Rp[4], Rp[7]};
            float ax_n = norm3f(ax);
            bool ax_ok = isfinite(ax[0]) && isfinite(ax[1]) && isfinite(ax[2]) && (fabsf(ax_n - 1.0f) <= 1e-5f);
            float inv_ax = 1.0f / fmaxf(ax_n, 1e-12f);
            ax[0] *= inv_ax; ax[1] *= inv_ax; ax[2] *= inv_ax;
            #pragma unroll
            for (int side = 0; side < 2; ++side) {
                int w = 2 * p + side;
                const float* m = c_rom.mounts[w];
                float cx = px + Rp[0] * m[0] + Rp[1] * m[1] + Rp[2] * m[2];
                float cy = py + Rp[3] * m[0] + Rp[4] * m[1] + Rp[5] * m[2];
                float cz = pz + Rp[6] * m[0] + Rp[7] * m[1] + Rp[8] * m[2];
                s_wc[wid][w][0] = cx; s_wc[wid][w][1] = cy; s_wc[wid][w][2] = cz;
                s_wa[wid][w][0] = ax[0]; s_wa[wid][w][1] = ax[1]; s_wa[wid][w][2] = ax[2];
                s_wscale[wid][w] = fabsf(cx) + fabsf(cy) + fabsf(cz);
                s_wvalid[wid][w] = (ax_ok && isfinite(cx) && isfinite(cy) && isfinite(cz)) ? 1 : 0;
            }
        }
    }

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) arc_contrib += __shfl_down_sync(0xFFFFFFFFu, arc_contrib, off);
    if (lane == 0) out_arc_body[b] = arc_contrib;

    if (!compute_clearance) return;
    __syncwarp();

    constexpr float TWO_SPHERE_R = 2.0f * 0.018973665961010276f;
    constexpr float FLT_LOW = -3.402823466e+38f;
    constexpr float UP[3] = {0.0f, 0.0f, 1.0f};
    float min_clr = 1e30f;

    for (int pid = lane; pid < 180; pid += 32) {
        int pp = pid >> 2;
        int wi = ((int)PLATE_PAIR_I[pp] << 1) | ((pid >> 1) & 1);
        int wj = ((int)PLATE_PAIR_J[pp] << 1) | (pid & 1);
        if (!s_wvalid[wid][wi] || !s_wvalid[wid][wj]) {
            min_clr = FLT_LOW;
            continue;
        }
        const float* ci = s_wc[wid][wi];
        const float* cj = s_wc[wid][wj];
        const float* a = s_wa[wid][wi];
        const float* bvec = s_wa[wid][wj];
        float delta[3] = {cj[0] - ci[0], cj[1] - ci[1], cj[2] - ci[2]};
        float sphere = norm3f(delta) - TWO_SPHERE_R;

        float proj = eval_cyl_dir_gap_f(a, delta, a, bvec);
        proj = fmaxf(proj, eval_cyl_dir_gap_f(bvec, delta, a, bvec));
        float axb[3]; cross3f(a, bvec, axb);
        proj = fmaxf(proj, eval_cyl_dir_gap_f(axb, delta, a, bvec));
        proj = fmaxf(proj, eval_cyl_dir_gap_f(delta, delta, a, bvec));
        float da_d = dot3f(delta, a);
        float d_pa[3] = {delta[0] - da_d * a[0], delta[1] - da_d * a[1], delta[2] - da_d * a[2]};
        proj = fmaxf(proj, eval_cyl_dir_gap_f(d_pa, delta, a, bvec));
        float db_d = dot3f(delta, bvec);
        float d_pb[3] = {delta[0] - db_d * bvec[0], delta[1] - db_d * bvec[1], delta[2] - db_d * bvec[2]};
        proj = fmaxf(proj, eval_cyl_dir_gap_f(d_pb, delta, a, bvec));
        proj = fmaxf(proj, eval_cyl_dir_gap_f(UP, delta, a, bvec));

        float margin = 1e-10f + 32.0f * 1.1920928955e-7f * (s_wscale[wid][wi] + s_wscale[wid][wj] + 0.05f);
        float cert = fmaxf(sphere, proj) - margin;
        min_clr = fminf(min_clr, cert);
    }

    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) min_clr = fminf(min_clr, __shfl_down_sync(0xFFFFFFFFu, min_clr, off));
    if (lane == 0) out_clearance[b] = min_clr;
}

// ---------------------------------------------------------------------------
// Kernel 5: SoA-Native Zero-Sync Post-Step Mega-Kernel
//           Fuses pipe-exit transition + body_vel + EMAs + guards + exact reward +
//           mid-episode command/terrain switch + history + terminal & next obs/priv/est!
// ---------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(256, 4) rom_hyper_post_step_soa_kernel(
    int B,
    int64_t S,
    int H_len,
    int frame_size,
    int priv_size,
    int include_q_err,
    int has_clutch_drag,
    int use_gpipe_mode,
    int regime_mode,                         // 0=v6, 1=curved_pipes, 2=diverse_v8
    int stage,
    uint64_t rng_seed,
    int64_t episode_policy_steps,
    int64_t command_switch_steps,
    const float* __restrict__ cfg,           // [63]
    const float* __restrict__ angle_scale,   // [14]
    const float* __restrict__ hw_nom,        // [24]
    const float* __restrict__ terrain_table, // [5, 6]
    // Persistent SoA state, params, and pre-step snapshot
    const float* __restrict__ st,            // [STATE_FLOATS, S]
    float* __restrict__ pr,                  // [PARAM_FLOATS, S] (updated on pipe-exit/switch)
    const float* __restrict__ step_snap,     // [SNAP_FLOATS, S]
    // Step inputs
    const float* __restrict__ servo_targets, // [B, 10]
    const float* __restrict__ yaw_targets,   // [B, 4]
    const float* __restrict__ q,             // [B, 4]
    float* __restrict__ last_q,              // [B, 4] (read as old_q, updated to q)
    const float* __restrict__ phys_act,      // [B, 14]
    const float* __restrict__ packet,        // [B, 20]
    const float* __restrict__ dq,            // [B, 14]
    const float* __restrict__ telemetry,     // [B, 8]
    const bool* __restrict__ in_p_mat,       // [B, 10]
    const float* __restrict__ lat_off,       // [B, 10]
    const float* __restrict__ arc_now,       // [B]
    const float* __restrict__ zg_plates,     // [B, 10]
    const float* __restrict__ clearance,     // [B]
    const float* __restrict__ dr_params,     // [B, 4]
    const float* __restrict__ dr_mu_scale,   // [B]
    const float* __restrict__ dr_terr_scale, // [B, 5]
    const int64_t* __restrict__ regime_id,   // [B]
    const bool* __restrict__ post_pipe_soil, // [B]
    // Persistent env tracking buffers (updated in-place)
    int64_t* __restrict__ terrain_id,        // [B]
    float* __restrict__ base_wheel_mu,       // [B]
    bool* __restrict__ last_in_pipe,         // [B]
    bool* __restrict__ has_entered_pipe,     // [B]
    bool* __restrict__ has_exited_pipe,      // [B]
    float* __restrict__ cmd,                 // [B, 3]
    int64_t* __restrict__ step_count,        // [B]
    float* __restrict__ prev_action,         // [B, 14]
    float* __restrict__ prev_action_delta,   // [B, 14]
    float* __restrict__ last_body_vel,       // [B, 3]
    float* __restrict__ filtered_vel,        // [B, 3]
    float* __restrict__ long_filtered_vel,   // [B, 3]
    float* __restrict__ long_mean_yaw,       // [B, 4]
    float* __restrict__ prev_pipe_arc,       // [B]
    float* __restrict__ last_v_arc,          // [B]
    float* __restrict__ filtered_v_arc,      // [B]
    float* __restrict__ wall_ema,            // [B]
    float* __restrict__ wall_signed_ema,     // [B]
    float* __restrict__ last_wall_max,       // [B]
    float* __restrict__ last_wall_mean,      // [B]
    float* __restrict__ last_strip_wall_mean,// [B]
    float* __restrict__ last_min_strip_z,    // [B]
    float* __restrict__ last_clearance,      // [B]
    float* __restrict__ last_slip_scalar,    // [B]
    float* __restrict__ history,             // [B, H_len, frame_size]
    // Outputs
    float* __restrict__ out_terminal_obs,    // [B, H_len, frame_size]
    float* __restrict__ out_terminal_priv,   // [B, priv_size]
    float* __restrict__ out_terminal_est,    // [B, 7]
    float* __restrict__ out_next_obs,        // [B, H_len, frame_size] or nullptr
    float* __restrict__ out_next_priv,       // [B, priv_size] or nullptr
    float* __restrict__ out_next_est,        // [B, 7] or nullptr
    float* __restrict__ out_reward,          // [B]
    bool* __restrict__ out_terminated,       // [B]
    bool* __restrict__ out_truncated,        // [B]
    bool* __restrict__ out_done,             // [B]
    bool* __restrict__ out_guards,           // [B, 5]
    float* __restrict__ out_info_scalars,    // [B, 6]
    int64_t* __restrict__ out_pipe_type      // [B]
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    auto LD = [&](int off) -> float { return st[(int64_t)off * S + b]; };
    auto LP = [&](int off) -> float { return pr[(int64_t)off * S + b]; };
    auto SP = [&](int off, float val) { pr[(int64_t)off * S + b] = val; };
    auto LSN = [&](int off) -> float { return step_snap[(int64_t)off * S + b]; };

    uint64_t rng_p = rng_seed ^ ((uint64_t)(b + 1) * 0x9e3779b97f4a7c15ULL + 0xbf58476d1ce4e5b9ULL);

    auto apply_terr_soa = [&](int terr) {
        terrain_id[b] = (int64_t)terr;
        const float* prof = terrain_table + terr * 6;
        const float* ts = dr_terr_scale + (int64_t)b * 5;
        float roll_e = prof[0] * ts[0];
        if (has_clutch_drag) roll_e = fminf(fmaxf(roll_e, 0.012f), 0.280f);
        else if (use_gpipe_mode) roll_e = fminf(fmaxf(roll_e, 0.020f), 0.280f);
        SP(PO_TERR + 0, roll_e);
        SP(PO_TERR + 1, prof[1] * ts[1]);
        SP(PO_TERR + 2, (prof[2] <= 1.0f + 1e-6f) ? prof[2] : fmaxf(prof[2] * ts[2], 1.05f));
        SP(PO_TERR + 3, prof[3] * ts[3]);
        SP(PO_TERR + 4, prof[4] * ts[4]);
        base_wheel_mu[b] = prof[5];
        SP(PO_WMU, fminf(fmaxf(prof[5] * dr_mu_scale[b], 0.35f), 1.25f));
    };

    // 0. Pipe membership & dynamic pipe-exit transition (fused before reward — zero GPU->CPU sync!)
    const bool* ip_b = in_p_mat + (int64_t)b * 10;
    const float* lo_b = lat_off + (int64_t)b * 10;
    int inp_cnt = 0;
    float lat_sum = 0.0f;
    #pragma unroll
    for (int p = 0; p < 10; ++p) {
        if (ip_b[p]) ++inp_cnt;
        lat_sum += lo_b[p];
    }
    const bool in_pipe_now = (inp_cnt > 0);
    const int64_t reg = regime_id[b];
    const bool is_pipe_reg = (regime_mode == 2) ? (reg >= 1 && reg <= 8)
                           : ((regime_mode == 1) ? (reg >= 1 && reg <= 4) : (reg == 1 || reg == 2));
    const bool is_soil_reg = (regime_mode == 2) ? (reg == 9)
                           : ((regime_mode == 1) ? (reg == 5) : (reg == 3));

    last_in_pipe[b] = in_pipe_now;
    const bool entered = has_entered_pipe[b] || in_pipe_now;
    has_entered_pipe[b] = entered;
    const bool just_exited = entered && (!in_pipe_now) && (!has_exited_pipe[b]) && is_pipe_reg;
    float* cb = cmd + (int64_t)b * 3;
    if (just_exited) {
        has_exited_pipe[b] = true;
        if (post_pipe_soil[b]) {
            if (regime_mode == 2) {
                float u_ps = rng_u01_sm64(rng_p);
                int ps_t = (u_ps < 0.34f) ? 2 : ((u_ps < 0.67f) ? 3 : 4);
                apply_terr_soa(ps_t);
            } else {
                apply_terr_soa(2);
            }
        } else {
            cb[0] = (0.77f + 0.23f * rng_u01_sm64(rng_p)) * hw_nom[15];
            if (stage >= 2) {
                float wz_post = (2.0f * rng_u01_sm64(rng_p) - 1.0f) * (0.75f * hw_nom[19]);
                if (rng_u01_sm64(rng_p) < 0.40f) cb[1] = wz_post;
            }
        }
    }

    const float policy_dt = cfg[46];
    const float inv_pdt = 1.0f / policy_dt;
    const float inv_spa = 1.0f / cfg[47];

    // 1. Telemetry & wall EMAs
    const float* tel = telemetry + (int64_t)b * 8;
    const float work = tel[0];
    const float w_max = tel[1];
    const float w_mean = tel[2] * inv_spa;
    const float sw_mean = tel[3] * inv_spa;
    const float ws_mean = tel[4] * inv_spa;
    const float min_sz = tel[5];
    const float lock_eng = tel[6];
    const float lock_act = tel[7];

    last_wall_max[b] = w_max;
    last_wall_mean[b] = w_mean;
    last_strip_wall_mean[b] = sw_mean;
    last_min_strip_z[b] = min_sz;
    const float w_ema = wall_ema[b] + 0.45f * (w_mean - wall_ema[b]);
    const float ws_ema = wall_signed_ema[b] + 0.45f * (ws_mean - wall_signed_ema[b]);
    wall_ema[b] = w_ema;
    wall_signed_ema[b] = ws_ema;

    const float clr_b = clearance[b];
    last_clearance[b] = clr_b;

    const int64_t sc_new = step_count[b] + 1;
    step_count[b] = sc_new;

    // 2. Body velocity from compact pre-step snapshot + SoA current pose
    float ax0x = LSN(SN_AX0X), ax0y = LSN(SN_AX0Y);
    float n0 = fmaxf(hypotf(ax0x, ax0y), 1e-9f);
    ax0x /= n0; ax0y /= n0;

    float ax1x = LD(SO_X + 9 * 7 + 0) - LD(SO_X + 0);
    float ax1y = LD(SO_X + 9 * 7 + 1) - LD(SO_X + 1);
    float n1 = fmaxf(hypotf(ax1x, ax1y), 1e-9f);
    ax1x /= n1; ax1y /= n1;

    float fx = ax0x + ax1x, fy = ax0y + ax1y;
    float nf = fmaxf(hypotf(fx, fy), 1e-9f);
    fx /= nf; fy /= nf;

    float mean0x = LSN(SN_MEAN0X), mean0y = LSN(SN_MEAN0Y);
    float mean1x = 0.0f, mean1y = 0.0f;
    #pragma unroll
    for (int p = 0; p < 10; ++p) {
        mean1x += LD(SO_X + p * 7 + 0);
        mean1y += LD(SO_X + p * 7 + 1);
    }
    const float vx_w = 0.1f * (mean1x - mean0x) * inv_pdt;
    const float vy_w = 0.1f * (mean1y - mean0y) * inv_pdt;
    float bv0 = vx_w * fx + vy_w * fy;
    float bv1 = vx_w * (-fy) + vy_w * fx;
    float bv2 = atan2f(ax0x * ax1y - ax0y * ax1x, ax0x * ax1x + ax0y * ax1y) * inv_pdt;

    float* lbv = last_body_vel + (int64_t)b * 3;
    float* fv = filtered_vel + (int64_t)b * 3;
    float* lfv = long_filtered_vel + (int64_t)b * 3;
    const float vel_alpha = 1.0f - expf(-policy_dt / 0.25f);
    const float long_alpha = 1.0f - expf(-policy_dt / 1.20f);
    const float yaw_alpha = 1.0f - expf(-policy_dt / 1.50f);

    lbv[0] = bv0; lbv[1] = bv1; lbv[2] = bv2;
    fv[0] += vel_alpha * (bv0 - fv[0]);
    fv[1] += vel_alpha * (bv1 - fv[1]);
    fv[2] += vel_alpha * (bv2 - fv[2]);
    lfv[0] += long_alpha * (bv0 - lfv[0]);
    lfv[1] += long_alpha * (bv1 - lfv[1]);
    lfv[2] += long_alpha * (bv2 - lfv[2]);

    const float an = arc_now[b];
    const float va_inst = fminf(fmaxf((an - prev_pipe_arc[b]) * inv_pdt, -0.30f), 0.40f);
    prev_pipe_arc[b] = an;
    last_v_arc[b] = va_inst;
    const float fv_arc = filtered_v_arc[b] + vel_alpha * (va_inst - filtered_v_arc[b]);
    filtered_v_arc[b] = fv_arc;

    // 3. Action smoothness, yaw/tendon activity, posture, gaps, slip & guards
    const float s_span = cfg[50];
    const float y_span = cfg[51];
    const float* pa_in = phys_act + (int64_t)b * 14;
    float* pa_prev = prev_action + (int64_t)b * 14;
    float* pad_prev = prev_action_delta + (int64_t)b * 14;
    float acc_sq = 0.0f, edge_sat_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 14; ++i) {
        float u = pa_in[i];
        float d = u - pa_prev[i];
        float a = d - pad_prev[i];
        acc_sq += a * a;
        float ex = fmaxf(fabsf(u) - 0.90f, 0.0f) * 10.0f;
        edge_sat_sq += ex * ex;
        pa_prev[i] = u;
        pad_prev[i] = d;
    }
    acc_sq /= 14.0f;
    edge_sat_sq /= 14.0f;

    const float* sv_tgt = servo_targets + (int64_t)b * 10;
    const float* y_tgt = yaw_targets + (int64_t)b * 4;
    const float* qb = q + (int64_t)b * 4;
    float* lqb = last_q + (int64_t)b * 4;
    float* lmy = long_mean_yaw + (int64_t)b * 4;

    float rate_sq = 0.0f, ten_act = 0.0f, stop_ten_sq = 0.0f;
    const float inv_half_s = 2.0f / s_span;
    const float sv_neut = cfg[61];
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        float ds = (sv_tgt[i] - LSN(SN_OLD_SVTGT + i)) * inv_half_s;
        rate_sq += ds * ds;
        float sv_c = LD(SO_SV + i);
        ten_act += fabsf(sv_c - LSN(SN_OLD_SV + i));
        float st_n = (sv_c - sv_neut) * inv_half_s;
        stop_ten_sq += st_n * st_n;
    }
    ten_act = (ten_act * 0.1f) / fmaxf(0.15f * s_span, 1e-3f);
    stop_ten_sq *= 0.1f;

    float yaw_act = 0.0f, lmy_sq = 0.0f, ya_sq = 0.0f, q_sq_sum = 0.0f, max_abs_q = 0.0f;
    const float inv_y = 1.0f / y_span;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float dy = (y_tgt[j] - LSN(SN_OLD_YWTGT + j)) * inv_y;
        rate_sq += dy * dy;
        float qj = qb[j];
        yaw_act += fabsf(qj - lqb[j]);
        lqb[j] = qj;
        float lm = lmy[j] + yaw_alpha * (qj - lmy[j]);
        lmy[j] = lm;
        float lmn = lm * inv_y;
        lmy_sq += lmn * lmn;
        float qn = qj * inv_y;
        ya_sq += qn * qn;
        q_sq_sum += qj * qj;
        max_abs_q = fmaxf(max_abs_q, fabsf(qj));
    }
    rate_sq /= 14.0f;
    yaw_act = (yaw_act * 0.25f) / fmaxf(0.20f * y_span, 1e-3f);
    lmy_sq *= 0.25f;
    ya_sq *= 0.25f;

    // Wheel support, slip, contact_frac (from SoA!)
    float slip_sum = 0.0f, slip_mag_p[10];
    int act_cnt = 0;
    #pragma unroll
    for (int p = 0; p < 10; ++p) {
        float sm0 = hypotf(LD(SO_SLIP + (2 * p) * 2 + 0), LD(SO_SLIP + (2 * p) * 2 + 1));
        float sm1 = hypotf(LD(SO_SLIP + (2 * p + 1) * 2 + 0), LD(SO_SLIP + (2 * p + 1) * 2 + 1));
        slip_mag_p[p] = 0.5f * (sm0 + sm1);
        if (LD(SO_SUP + 2 * p) > 1e-6f) { slip_sum += sm0; ++act_cnt; }
        if (LD(SO_SUP + 2 * p + 1) > 1e-6f) { slip_sum += sm1; ++act_cnt; }
    }
    const float contact_frac = (float)act_cnt * 0.05f;
    const float slip = slip_sum / (float)(act_cnt > 0 ? act_cnt : 1);
    last_slip_scalar[b] = slip;

    // Plate R22, gaps, stop_force_max, finite check (from SoA!)
    const float* zg_b = zg_plates + (int64_t)b * 10;
    float R22[10], gap_s[5];
    float upright_err = 0.0f, min_R22 = 1e30f, min_h = 1e30f;
    bool finite_ok = true;

    #pragma unroll
    for (int p = 0; p < 10; ++p) {
        float xp_z = LD(SO_X + p * 7 + 2);
        float qx = LD(SO_X + p * 7 + 3);
        float qy = LD(SO_X + p * 7 + 4);
        #pragma unroll
        for (int k = 0; k < 7; ++k) finite_ok = finite_ok && isfinite(LD(SO_X + p * 7 + k));
        #pragma unroll
        for (int k = 0; k < 6; ++k) finite_ok = finite_ok && isfinite(LD(SO_V + p * 6 + k));
        float r22 = 1.0f - 2.0f * (qx * qx + qy * qy);
        R22[p] = r22;
        upright_err += fmaxf(1.0f - r22, 0.0f);
        min_R22 = fminf(min_R22, r22);
        min_h = fminf(min_h, xp_z - zg_b[p]);
    }
    upright_err *= 0.1f;

    float stop_force_max = 0.0f;
    const float stop_gap_m = cfg[55];
    #pragma unroll
    for (int s = 0; s < 5; ++s) {
        const int pa = 2 * s, pb = 2 * s + 1;
        float qx = LD(SO_X + pa * 7 + 3), qy = LD(SO_X + pa * 7 + 4);
        float qz = LD(SO_X + pa * 7 + 5), qw = LD(SO_X + pa * 7 + 6);
        float r00 = 1.0f - 2.0f * (qy * qy + qz * qz);
        float r10 = 2.0f * (qx * qy + qw * qz);
        float r20 = 2.0f * (qx * qz - qw * qy);
        float g = (LD(SO_X + pb * 7 + 0) - LD(SO_X + pa * 7 + 0)) * (-r00)
                + (LD(SO_X + pb * 7 + 1) - LD(SO_X + pa * 7 + 1)) * (-r10)
                + (LD(SO_X + pb * 7 + 2) - LD(SO_X + pa * 7 + 2)) * (-r20);
        gap_s[s] = g;
        stop_force_max = fmaxf(stop_force_max, 50000.0f * fmaxf(stop_gap_m - g, 0.0f));
    }

    const bool g_jl = max_abs_q > cfg[52];
    const bool g_tl = min_R22 < cfg[53];
    const bool g_ht = min_h < cfg[54];
    const bool g_cl = clr_b < cfg[48];
    const bool g_nf = !finite_ok;
    const bool failed = g_jl || g_tl || g_ht || g_cl || g_nf;
    const bool terminated = failed;
    const bool truncated = (sc_new >= episode_policy_steps) && (!terminated);
    const bool done = terminated || truncated;
    const bool sw = ((sc_new % command_switch_steps) == 0) && (!done);

    bool* gb = out_guards + (int64_t)b * 5;
    gb[0] = g_jl; gb[1] = g_tl; gb[2] = g_ht; gb[3] = g_cl; gb[4] = g_nf;
    out_terminated[b] = terminated;
    out_truncated[b] = truncated;
    out_done[b] = done;

    // 4. Exact autonomous_phase_reward (uses pre-switch cmd)
    const float pc0 = LP(PO_PIPE + 0), pc2 = LP(PO_PIPE + 2), pc10 = LP(PO_PIPE + 10);
    out_pipe_type[b] = (int64_t)llroundf(pc0);
    const bool free_heading = (pc0 > 1.5f) && (pc10 > 0.0f) && in_pipe_now;
    float vx_cmd = cb[0], wz_cmd = cb[1], stop_flag = cb[2];
    const bool is_stop = stop_flag > 0.5f;
    const bool is_turning = (!is_stop) && (fabsf(wz_cmd) > 0.015f);

    const float vx = free_heading ? fv_arc : fv[0];
    const float vy_avg = lfv[1], wz_avg = lfv[2], wz_short = fv[2];
    const float wz_eff = is_turning ? (cfg[20] * wz_short + (1.0f - cfg[20]) * wz_avg) : wz_avg;
    const float sgn_wzc = (wz_cmd > 0.0f) ? 1.0f : ((wz_cmd < 0.0f) ? -1.0f : 0.0f);
    const float wz_dir_prog = is_turning
        ? fminf(fmaxf(wz_eff * sgn_wzc / fmaxf(fabsf(wz_cmd), 0.05f), -1.5f), 1.0f) : 0.0f;

    const float vx_cmd_safe = fmaxf(vx_cmd, cfg[5]);
    const float sigma_vx = fmaxf(cfg[0] * fabsf(vx_cmd), cfg[1]);
    const float vx_e = (vx - vx_cmd) / sigma_vx;
    const float vx_track_move = expf(-(vx_e * vx_e));
    const float vx_prog = fminf(fmaxf(fminf(fmaxf(vx, cfg[6]), cfg[7]) / vx_cmd_safe, -1.0f), 1.0f);
    const float vx_over = fminf(fmaxf(vx - vx_cmd, 0.0f) / vx_cmd_safe, 1.5f);
    const float turn_comp = is_turning ? (0.65f + 0.35f * fminf(fmaxf(wz_dir_prog, 0.0f), 1.0f)) : 1.0f;
    const float move_score = turn_comp * (cfg[2] * vx_track_move + cfg[3] * vx_prog) - cfg[4] * vx_over;

    const float svx = vx / cfg[8], swz = wz_short / cfg[9];
    const float stop_vx = expf(-(svx * svx));
    const float stop_wz = expf(-(swz * swz));
    const float stop_creep = fminf(smooth_abs_f(vx) / 0.005f, 2.5f) + 0.35f * fminf(smooth_abs_f(wz_short) / 0.03f, 2.0f);
    const float stop_act_pen = cfg[12] * (fminf(fmaxf(yaw_act, 0.0f), 2.0f) + fminf(fmaxf(ten_act, 0.0f), 2.0f));
    const float stop_post_pen = cfg[14] * fminf(ya_sq + 0.25f * stop_ten_sq, 2.0f);
    const float stop_score = cfg[10] * stop_vx * stop_wz - cfg[11] * stop_creep - stop_act_pen - stop_post_pen;
    const float r_vx = is_stop ? stop_score : move_score;

    const float prog_gate = is_stop ? 0.0f : fminf(fmaxf(vx / vx_cmd_safe, 0.0f), 1.0f);
    const float sigma_wz = fmaxf(cfg[15] * fabsf(wz_cmd), cfg[16]);
    const float wz_en = (wz_eff - wz_cmd) / sigma_wz;
    const float wz_gauss = 0.70f * expf(-(wz_en * wz_en)) + 0.30f * expf(-(0.45f * wz_en) * (0.45f * wz_en));
    const float wz_gate = is_turning ? (0.40f + 0.60f * prog_gate) : (0.20f + 0.80f * prog_gate);
    const float wz_q = (wz_eff - wz_cmd) / 0.14f;
    const float r_wz_raw = cfg[17] * wz_gate * wz_gauss + cfg[18] * wz_dir_prog - cfg[19] * fminf(wz_q * wz_q, 2.5f);
    const float r_wz = is_stop ? 0.0f : (free_heading ? (cfg[17] * prog_gate) : r_wz_raw);

    const float vy_n = vy_avg / cfg[22];
    const float r_vy = -cfg[21] * fminf(vy_n * vy_n, 2.0f);

    const float w_scale = free_heading ? fmaxf(cfg[26], 1.0f) : fmaxf(cfg[23], 0.5f);
    const float w_qw = free_heading ? cfg[27] : cfg[24];
    const float w_lw = free_heading ? cfg[28] : cfg[25];
    const float wn_max = fminf(w_max / w_scale, 4.0f);
    const float wn_mean = fminf(w_mean / w_scale, 4.0f);
    const float r_wall = -(w_qw * wn_max * wn_max + w_lw * wn_mean);

    const float slip_eff = fminf(slip / (smooth_abs_f(vx) + cfg[30]), 3.0f);
    const float r_slip = -cfg[29] * slip_eff;

    const float r_posture = -cfg[33] * fminf(upright_err, 0.5f) + cfg[34] * fminf(fmaxf(contact_frac - 0.5f, -0.5f), 0.5f);
    const float clr_span = fmaxf(1e-4f, cfg[49] - cfg[48]);
    const float m_def = fminf(fmaxf((cfg[49] - clr_b) / clr_span, 0.0f), 1.5f);
    const float r_barrier = -cfg[35] * m_def * m_def;
    const float stop_ex = fminf(fmaxf(stop_force_max - cfg[37], 0.0f) / 50.0f, 2.0f);
    const float r_shock = -cfg[36] * stop_ex * stop_ex;
    const float edge_w = is_stop ? cfg[13] : cfg[38];
    const float r_edge = -edge_w * fminf(edge_sat_sq, 2.0f);
    const float r_sym = ((!is_stop) && (!is_turning) && (!free_heading)) ? (-cfg[39] * fminf(lmy_sq, 1.5f)) : 0.0f;

    const float rate_w = is_stop ? cfg[41] : cfg[40];
    const float acc_w = is_stop ? cfg[43] : cfg[42];
    const float power_w = work * inv_pdt;
    const float r_reg = -(rate_w * fminf(rate_sq, 6.0f) + acc_w * fminf(acc_sq, 6.0f) + cfg[31] * fminf(power_w, cfg[32]));
    const float r_alive = failed ? (-cfg[45] / fmaxf(policy_dt, 0.05f)) : cfg[44];

    const float rew_raw = policy_dt * (r_vx + r_wz + r_vy + r_wall + r_slip + r_posture + r_barrier + r_shock + r_edge + r_sym + r_reg + r_alive);
    out_reward[b] = failed ? (-cfg[45]) : clean_f(rew_raw);

    // 4b. Fused mid-episode command & terrain switch (AFTER reward, BEFORE obs/priv/est — zero sync!)
    if (sw) {
        const bool in_or_pre = in_pipe_now || (is_pipe_reg && (!entered));
        float vx_n = in_or_pre
            ? (hw_nom[16] + (hw_nom[17] - hw_nom[16]) * rng_u01_sm64(rng_p))
            : (hw_nom[14] + (hw_nom[15] - hw_nom[14]) * rng_u01_sm64(rng_p));
        const bool stop_n = (!in_or_pre) && (rng_u01_sm64(rng_p) < hw_nom[18]);
        if (stop_n) vx_n = 0.0f;
        float wz_n = 0.0f;
        if (stage >= 2) {
            float raw_wz = (2.0f * rng_u01_sm64(rng_p) - 1.0f) * hw_nom[19];
            bool straight = (rng_u01_sm64(rng_p) < hw_nom[20]);
            if ((!stop_n) && (!straight) && (!in_or_pre)) wz_n = raw_wz;
        }
        vx_cmd = vx_n;
        wz_cmd = wz_n;
        stop_flag = stop_n ? 1.0f : 0.0f;
        cb[0] = vx_cmd;
        cb[1] = wz_cmd;
        cb[2] = stop_flag;

        if (is_soil_reg) {
            float u_t = rng_u01_sm64(rng_p);
            int next_t;
            if (regime_mode == 2) {
                next_t = (u_t < 0.12f) ? 0 : ((u_t < 0.24f) ? 1 : ((u_t < 0.44f) ? 2 : ((u_t < 0.72f) ? 3 : 4)));
            } else {
                next_t = (u_t < 0.25f) ? 0 : ((u_t < 0.60f) ? 1 : 2);
            }
            apply_terr_soa(next_t);
        }
    }

    // 5. Shift history left by 1 frame & write out_terminal_obs (+ out_next_obs for !done!)
    const bool write_next = (!done) && (out_next_obs != nullptr);
    float* hist_b = history + (int64_t)b * H_len * frame_size;
    float* tobs_b = out_terminal_obs + (int64_t)b * H_len * frame_size;
    float* nobs_b = write_next ? (out_next_obs + (int64_t)b * H_len * frame_size) : nullptr;
    for (int t = 0; t < H_len - 1; ++t) {
        const float* src = hist_b + (t + 1) * frame_size;
        float* dst_h = hist_b + t * frame_size;
        float* dst_o = tobs_b + t * frame_size;
        float* dst_n = write_next ? (nobs_b + t * frame_size) : nullptr;
        for (int f = 0; f < frame_size; ++f) {
            float val = src[f];
            dst_h[f] = val;
            dst_o[f] = val;
            if (write_next) dst_n[f] = val;
        }
    }
    float* fr_h = hist_b + (H_len - 1) * frame_size;
    float* fr_o = tobs_b + (H_len - 1) * frame_size;
    float* fr_n = write_next ? (nobs_b + (H_len - 1) * frame_size) : nullptr;
    const float* pkt_b = packet + (int64_t)b * 20;
    const float* dq_b = dq + (int64_t)b * 14;
    int fi = 0;
    auto WR_F = [&](float val) {
        fr_h[fi] = val;
        fr_o[fi] = val;
        if (write_next) fr_n[fi] = val;
        ++fi;
    };
    #pragma unroll
    for (int i = 0; i < 14; ++i) WR_F(clean_f(pkt_b[i] / angle_scale[i]));
    #pragma unroll
    for (int i = 0; i < 14; ++i) WR_F(clean_f(fminf(fmaxf(dq_b[i] / 3.0f, -3.0f), 3.0f)));
    if (include_q_err) {
        #pragma unroll
        for (int i = 0; i < 14; ++i) {
            float tgt_i = (i < 10) ? sv_tgt[i] : y_tgt[i - 10];
            WR_F(clean_f(fminf(fmaxf((tgt_i - pkt_b[i]) / angle_scale[i], -2.0f), 2.0f)));
        }
    }
    #pragma unroll
    for (int i = 0; i < 6; ++i) WR_F(clean_f(pkt_b[14 + i]));
    #pragma unroll
    for (int i = 0; i < 14; ++i) WR_F(clean_f(pa_in[i]));
    const float vx_scale = cfg[56], wz_scale = cfg[57];
    WR_F(clean_f(vx_cmd / vx_scale));
    WR_F(clean_f(wz_cmd / wz_scale));
    WR_F(clean_f(stop_flag));

    // 6. Write out_terminal_est (+ out_next_est for !done!)
    const float terr0 = LP(PO_TERR + 0), terr3 = LP(PO_TERR + 3);
    const float dyn0 = LP(PO_DYN + 0), dyn3 = LP(PO_DYN + 3), dyn5 = LP(PO_DYN + 5), dyn7 = LP(PO_DYN + 7);
    float est_v[7];
    est_v[0] = clean_f(fminf(fmaxf(vx / vx_scale, -3.0f), 3.0f));
    est_v[1] = clean_f(fminf(fmaxf(fv[1] / 0.04f, -3.0f), 3.0f));
    est_v[2] = clean_f(fminf(fmaxf(fv[2] / wz_scale, -3.0f), 3.0f));
    est_v[3] = clean_f(fminf(fmaxf(w_ema / 4.0f, 0.0f), 1.0f));
    est_v[4] = clean_f(fminf(fmaxf(ws_ema / 4.0f, -1.0f), 1.0f));
    float terr_drag = has_clutch_drag
        ? fminf(fmaxf(((terr0 + dyn7 / 0.0243f) - 0.055f) / 0.25f, 0.0f), 1.0f)
        : fminf(fmaxf((terr0 - cfg[59]) / cfg[60], 0.0f), 1.0f);
    est_v[5] = clean_f(terr_drag);
    est_v[6] = clean_f(fminf(fmaxf(slip / 0.08f, 0.0f), 1.0f));

    float* est_b = out_terminal_est + (int64_t)b * 7;
    float* nest_b = ((!done) && (out_next_est != nullptr)) ? (out_next_est + (int64_t)b * 7) : nullptr;
    #pragma unroll
    for (int i = 0; i < 7; ++i) {
        est_b[i] = est_v[i];
        if (nest_b != nullptr) nest_b[i] = est_v[i];
    }

    // 7. Write out_terminal_priv (+ out_next_priv for !done!)
    float* pr_o = out_terminal_priv + (int64_t)b * priv_size;
    float* pr_n = ((!done) && (out_next_priv != nullptr)) ? (out_next_priv + (int64_t)b * priv_size) : nullptr;
    auto WR_P = [&](int idx, float val) {
        pr_o[idx] = val;
        if (pr_n != nullptr) pr_n[idx] = val;
    };
    WR_P(0, clean_f(bv0 / vx_scale));
    WR_P(1, clean_f(bv1 / 0.02f));
    WR_P(2, clean_f(bv2 / wz_scale));
    WR_P(3, clean_f(fv[0] / vx_scale));
    WR_P(4, clean_f(fv[1] / 0.02f));
    WR_P(5, clean_f(fv[2] / wz_scale));
    WR_P(6, clean_f((fv[0] - vx_cmd) / vx_scale));
    WR_P(7, clean_f(fv[1] / 0.02f));
    WR_P(8, clean_f((fv[2] - wz_cmd) / wz_scale));
    #pragma unroll
    for (int p = 0; p < 10; ++p) {
        WR_P(9 + p, clean_f((LD(SO_X + p * 7 + 2) - zg_b[p] - 0.133f) / 0.05f));
        WR_P(19 + p, clean_f(R22[p]));
        WR_P(74 + p, clean_f(slip_mag_p[p] / 0.05f));
    }
    #pragma unroll
    for (int s = 0; s < 5; ++s) WR_P(29 + s, clean_f((gap_s[s] - 0.100f) / 0.03f));
    #pragma unroll
    for (int i = 0; i < 20; ++i) {
        WR_P(34 + i, clean_f(LD(SO_TEN + i) / 15.0f));
        WR_P(54 + i, clean_f(LD(SO_SUP + i) / 5.0f));
    }
    WR_P(84, clean_f((clr_b - 0.01f) / 0.01f));
    float ly0 = LD(SO_LYAW + 0), ly1 = LD(SO_LYAW + 1), ly2 = LD(SO_LYAW + 2), ly3 = LD(SO_LYAW + 3);
    float ytrq_rms = sqrtf(0.25f * (ly0*ly0 + ly1*ly1 + ly2*ly2 + ly3*ly3)) / fmaxf(cfg[58], 0.1f);
    WR_P(85, clean_f(ytrq_rms));
    const float* dr_b = dr_params + (int64_t)b * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) WR_P(86 + i, clean_f(dr_b[i]));
    WR_P(90, clean_f(lfv[0] / vx_scale));
    WR_P(91, clean_f(lfv[1] / 0.02f));
    WR_P(92, clean_f(lfv[2] / wz_scale));
    WR_P(93, clean_f(fminf(fmaxf(w_max / 10.0f, 0.0f), 3.0f)));
    WR_P(94, clean_f(fminf(fmaxf(w_ema / 10.0f, 0.0f), 3.0f)));
    WR_P(95, clean_f(fminf(fmaxf(ws_ema / 10.0f, -3.0f), 3.0f)));
    WR_P(96, clean_f((float)inp_cnt * 0.1f));
    const bool use_pc = (pc0 > 0.5f) && (pc10 > 0.0f);
    const float wc1 = LP(PO_WALL + 1), wc4 = LP(PO_WALL + 4);
    const float y_allow_n = use_pc
        ? fminf(fmaxf((pc2 - 0.095f) / 0.05f, 0.0f), 2.0f)
        : ((wc4 > 0.0f) ? fminf(fmaxf(wc1 / 0.05f, 0.0f), 2.0f) : 2.0f);
    WR_P(97, clean_f(y_allow_n));
    WR_P(98, clean_f(terr0 / 0.25f));
    WR_P(99, clean_f(terr3 / 800.0f));
    WR_P(100, in_pipe_now ? 1.0f : 0.0f);
    WR_P(101, in_pipe_now ? clean_f(fminf(fmaxf((lat_sum * 0.1f) / 0.05f, -2.0f), 2.0f)) : 0.0f);
    WR_P(102, clean_f(dyn0 / 0.30f));
    WR_P(103, clean_f(dyn3 / 0.35f));
    WR_P(104, clean_f(dyn5 / 0.20f));
    WR_P(105, clean_f((LP(PO_BETA) - 0.0005f) / 0.001f));
    WR_P(106, clean_f(LP(PO_GGEOM + 0) / 0.10f));
    WR_P(107, clean_f(LP(PO_GGEOM + 1) / 0.10f));
    if (has_clutch_drag && priv_size > 108) {
        WR_P(108, clean_f(dyn7 / 0.004f));
    }

    // 8. Scalar info fields [yaw_rms_deg, max_yaw_deg, ten_act, slip, ratchet_lock_pct, power_w]
    float* inf = out_info_scalars + (int64_t)b * 6;
    constexpr float RAD2DEG = 57.29577951308232f;
    inf[0] = clean_f(sqrtf(0.25f * q_sq_sum) * RAD2DEG);
    inf[1] = clean_f(max_abs_q * RAD2DEG);
    inf[2] = clean_f(ten_act);
    inf[3] = clean_f(slip);
    inf[4] = clean_f(lock_eng / fmaxf(lock_act, 1.0f));
    inf[5] = clean_f(power_w);
}

// ---------------------------------------------------------------------------
// Kernel 6: SoA-Native Fused Selective Reset for diverse_v8
//           Combines reset_state + reset_sample_v8 + align_pose_to_ground +
//           reset_finalize into ONE masked kernel directly in SoA (Zero Sync!)
// ---------------------------------------------------------------------------

extern "C" __global__ void __launch_bounds__(256, 4) rom_hyper_selective_reset_v8_soa_kernel(
    int B,
    int64_t S,
    int H_len,
    int frame_size,
    int priv_size,
    int include_q_err,
    int has_clutch_drag,
    int use_gpipe_mode,
    uint64_t rng_seed,
    int dr_active,
    int stage,
    int forced_regime,
    float servo_neutral,
    float obs_noise_mult,
    const bool* __restrict__ mask,           // [B]
    const float* __restrict__ cfg,           // [63]
    const float* __restrict__ angle_scale,   // [14]
    const float* __restrict__ noise_scale,   // [20] or nullptr
    const float* __restrict__ sensor_noise,  // [B, 20] or nullptr
    const float* __restrict__ dr_lo,         // [29]
    const float* __restrict__ dr_hi,         // [29]
    const float* __restrict__ hw_nom,        // [24]
    const float* __restrict__ nom_dyn,       // [8]
    const float* __restrict__ pm_base,       // [10]
    const float* __restrict__ regime_cdf,    // [10]
    const float* __restrict__ terrain_table, // [5, 6]
    const float* __restrict__ v8_ptype,      // [10]
    const float* __restrict__ v8_pipe_lo,    // [10, 7]
    const float* __restrict__ v8_pipe_span,  // [10, 7]
    // Reference initial single-env settled tensors
    const float* __restrict__ init_x,        // [70]
    const float* __restrict__ init_v,        // [60]
    const float* __restrict__ init_servo,    // [10]
    const float* __restrict__ init_spin,     // [20]
    const float* __restrict__ init_angle,    // [20]
    const float* __restrict__ init_memory,   // [60]
    const float* __restrict__ init_rplay,    // [20]
    const float* __restrict__ init_sink,     // [20]
    const float* __restrict__ init_tension,  // [20]
    const float* __restrict__ init_support,  // [20]
    // Persistent SoA state & param buffers (updated in-place where mask[b])
    float* __restrict__ st,                  // [STATE_FLOATS, S]
    float* __restrict__ pr,                  // [PARAM_FLOATS, S]
    // Env tracking & DR buffers (updated in-place where mask[b])
    float* __restrict__ dr_mu_scale,         // [B]
    float* __restrict__ dr_terr_scale,       // [B, 5]
    float* __restrict__ servo_gain_env,      // [B, 1]
    float* __restrict__ yaw_gain_env,        // [B, 1]
    float* __restrict__ servo_slew_env,      // [B, 1]
    float* __restrict__ yaw_slew_env,        // [B, 1]
    float* __restrict__ joint_bias,          // [B, 14]
    float* __restrict__ gyro_bias,           // [B, 3]
    float* __restrict__ gravity_rot,         // [B, 3, 3]
    float* __restrict__ dr_params,           // [B, 4]
    int64_t* __restrict__ regime_id,         // [B]
    int64_t* __restrict__ terrain_id,        // [B]
    bool* __restrict__ post_pipe_soil,       // [B]
    float* __restrict__ base_wheel_mu,       // [B]
    bool* __restrict__ has_entered_pipe,     // [B]
    bool* __restrict__ has_exited_pipe,      // [B]
    float* __restrict__ cmd,                 // [B, 3]
    float* __restrict__ servo_targets,       // [B, 10]
    float* __restrict__ yaw_targets,         // [B, 4]
    float* __restrict__ prev_action,         // [B, 14]
    float* __restrict__ prev_action_delta,   // [B, 14]
    float* __restrict__ filtered_vel,        // [B, 3]
    float* __restrict__ long_filtered_vel,   // [B, 3]
    float* __restrict__ long_mean_yaw,       // [B, 4]
    float* __restrict__ last_body_vel,       // [B, 3]
    float* __restrict__ wall_ema,            // [B]
    float* __restrict__ wall_signed_ema,     // [B]
    float* __restrict__ last_wall_max,       // [B]
    float* __restrict__ last_wall_mean,      // [B]
    float* __restrict__ last_strip_wall_mean,// [B]
    float* __restrict__ last_slip_scalar,    // [B]
    float* __restrict__ filtered_v_arc,      // [B]
    float* __restrict__ last_v_arc,          // [B]
    float* __restrict__ last_min_strip_z,    // [B]
    float* __restrict__ last_clearance,      // [B]
    int64_t* __restrict__ step_count,        // [B]
    float* __restrict__ prev_pipe_arc,       // [B]
    bool* __restrict__ last_in_pipe,         // [B]
    float* __restrict__ delayed_raw,         // [B, 20]
    float* __restrict__ prev_angles,         // [B, 14]
    float* __restrict__ dq,                  // [B, 14]
    float* __restrict__ last_q,              // [B, 4]
    float* __restrict__ history,             // [B, H_len, frame_size]
    float* __restrict__ out_obs,             // [B, H_len, frame_size]
    float* __restrict__ out_priv,            // [B, priv_size]
    float* __restrict__ out_est,             // [B, 7]
    int64_t* __restrict__ out_pipe_type      // [B] or nullptr
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || !mask[b]) return;

    auto ST = [&](int off, float val) { st[(int64_t)off * S + b] = val; };
    auto SP = [&](int off, float val) { pr[(int64_t)off * S + b] = val; };
    SP(PO_USE_PT, 0.0f);
    #pragma unroll
    for (int i = 0; i < 16; ++i) SP(PO_OBS + i, 0.0f);

    // 1. Reset SoA physics state + env tracking buffers
    float xb[70];
    for (int i = 0; i < 70; ++i) xb[i] = init_x[i];
    for (int i = 0; i < 60; ++i) {
        ST(SO_V + i, init_v[i]);
        ST(SO_MEM + i, init_memory[i]);
    }
    for (int i = 0; i < 20; ++i) {
        ST(SO_SPIN + i, init_spin[i]);
        ST(SO_ANG + i, init_angle[i]);
        ST(SO_RPLAY + i, init_rplay[i]);
        ST(SO_SINK + i, init_sink[i]);
        ST(SO_TEN + i, init_tension[i]);
        ST(SO_SUP + i, init_support[i]);
        ST(SO_SLIP + i * 2 + 0, 0.0f);
        ST(SO_SLIP + i * 2 + 1, 0.0f);
    }
    for (int i = 0; i < 10; ++i) {
        ST(SO_SV + i, init_servo[i]);
        ST(SO_TGT + i, servo_neutral);
        ST(SO_LWALL + i, 0.0f);
        ST(SO_LLAT + i, 0.0f);
        servo_targets[(int64_t)b * 10 + i] = servo_neutral;
    }
    for (int i = 0; i < 5; ++i) {
        ST(SO_SWALL + i, 0.0f);
        ST(SO_SMINZ + i, 1.0f);
    }
    for (int i = 0; i < 4; ++i) {
        ST(SO_YAW + i, 0.0f);
        ST(SO_LYAW + i, 0.0f);
        yaw_targets[(int64_t)b * 4 + i] = 0.0f;
        long_mean_yaw[(int64_t)b * 4 + i] = 0.0f;
    }
    for (int i = 0; i < 14; ++i) {
        prev_action[(int64_t)b * 14 + i] = 0.0f;
        prev_action_delta[(int64_t)b * 14 + i] = 0.0f;
    }
    for (int i = 0; i < 3; ++i) {
        filtered_vel[(int64_t)b * 3 + i] = 0.0f;
        long_filtered_vel[(int64_t)b * 3 + i] = 0.0f;
        last_body_vel[(int64_t)b * 3 + i] = 0.0f;
    }
    wall_ema[b] = 0.0f; wall_signed_ema[b] = 0.0f;
    last_wall_max[b] = 0.0f; last_wall_mean[b] = 0.0f; last_strip_wall_mean[b] = 0.0f;
    last_slip_scalar[b] = 0.0f; filtered_v_arc[b] = 0.0f; last_v_arc[b] = 0.0f;
    last_min_strip_z[b] = 0.05f; last_clearance[b] = 0.03f;
    step_count[b] = 0;

    // 2. Sample DR + regime + terrain + pipe_cfg + ground_geom + cmd
    //    (EXACT same rng_u01_sm64 draw sequence as V1 rom_reset_sample_v8_kernel!)
    uint64_t rng = rng_seed ^ ((uint64_t)(b + 1) * 0x9e3779b97f4a7c15ULL + 0x517cc1b727220a95ULL);
    auto samp = [&](int idx) -> float {
        return dr_lo[idx] + (dr_hi[idx] - dr_lo[idx]) * rng_u01_sm64(rng);
    };

    float mus = 1.0f;
    float terr_s[5] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    float gg[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float dyn_v[8];
    float beta_v = hw_nom[0];
    float dp_v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float jb_v[14];
    float gb_v[3];
    float gr_v[9];

    if (!dr_active) {
        dr_mu_scale[b] = 1.0f;
        #pragma unroll
        for (int i = 0; i < 5; ++i) dr_terr_scale[(int64_t)b * 5 + i] = 1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { dyn_v[i] = nom_dyn[i]; SP(PO_DYN + i, dyn_v[i]); }
        SP(PO_BETA, beta_v);
        SP(PO_MSCALE, 1.0f);
        #pragma unroll
        for (int p = 0; p < 10; ++p) SP(PO_PMASS + p, pm_base[p]);
        SP(PO_YKP, hw_nom[1]);
        SP(PO_YKD, hw_nom[2]);
        SP(PO_YTLIM, hw_nom[3]);
        SP(PO_SVTLIM, hw_nom[4]);
        SP(PO_YSLIM, hw_nom[5]);
        SP(PO_SVSLIM, hw_nom[6]);
        servo_gain_env[b] = hw_nom[7];
        yaw_gain_env[b] = hw_nom[8];
        servo_slew_env[b] = hw_nom[9];
        yaw_slew_env[b] = hw_nom[10];
        #pragma unroll
        for (int i = 0; i < 14; ++i) { jb_v[i] = 0.0f; joint_bias[(int64_t)b * 14 + i] = 0.0f; }
        #pragma unroll
        for (int i = 0; i < 3; ++i) { gb_v[i] = 0.0f; gyro_bias[(int64_t)b * 3 + i] = 0.0f; }
        #pragma unroll
        for (int i = 0; i < 9; ++i) { gr_v[i] = ((i % 4) == 0) ? 1.0f : 0.0f; gravity_rot[(int64_t)b * 9 + i] = gr_v[i]; }
        #pragma unroll
        for (int i = 0; i < 4; ++i) dr_params[(int64_t)b * 4 + i] = 0.0f;
    } else {
        mus = samp(0);
        #pragma unroll
        for (int i = 0; i < 5; ++i) terr_s[i] = samp(1 + i);
        dr_mu_scale[b] = mus;
        #pragma unroll
        for (int i = 0; i < 5; ++i) dr_terr_scale[(int64_t)b * 5 + i] = terr_s[i];

        dyn_v[0] = fmaxf(samp(6), 0.0f);
        dyn_v[1] = fmaxf(samp(7), 1.0f);
        dyn_v[2] = fmaxf(samp(8), 0.0f);
        dyn_v[3] = fminf(fmaxf(samp(9), 0.0f), 0.6f);
        dyn_v[4] = fmaxf(samp(10), 0.0f);
        dyn_v[5] = fmaxf(samp(11), 0.0f);
        dyn_v[6] = fmaxf(samp(12), 0.0f);
        dyn_v[7] = fmaxf(samp(13), 0.0f);
        #pragma unroll
        for (int i = 0; i < 8; ++i) SP(PO_DYN + i, dyn_v[i]);

        const float ms = samp(14);
        SP(PO_MSCALE, ms);
        const float pm_jit = dr_hi[15];
        #pragma unroll
        for (int p = 0; p < 10; ++p) {
            float mult = (pm_jit > 0.0f) ? (1.0f + (2.0f * rng_u01_sm64(rng) - 1.0f) * pm_jit) : 1.0f;
            SP(PO_PMASS + p, fmaxf(pm_base[p] * mult, 0.08f));
        }
        beta_v = fminf(fmaxf(samp(16), 1e-5f), 0.005f);
        SP(PO_BETA, beta_v);

        gg[0] = samp(17);
        gg[1] = samp(17);
        gg[2] = samp(18);
        gg[3] = samp(19);
        gg[4] = samp(19);

        const float kps = samp(20);
        const float kds = samp(21);
        const float ts = samp(22);
        const float ss = samp(23);
        const float tau_s = fmaxf(samp(24), 0.25f);
        SP(PO_YKP, hw_nom[1] * kps);
        SP(PO_YKD, hw_nom[2] * kds);
        SP(PO_YTLIM, hw_nom[3] * ts);
        SP(PO_SVTLIM, hw_nom[4] * ts);
        SP(PO_YSLIM, (hw_nom[5] > 0.0f) ? (hw_nom[5] * ss) : hw_nom[5]);
        SP(PO_SVSLIM, hw_nom[6] * ss);
        servo_gain_env[b] = 1.0f - expf(-hw_nom[11] / (hw_nom[12] * tau_s));
        yaw_gain_env[b] = 1.0f - expf(-hw_nom[11] / (hw_nom[13] * tau_s));
        servo_slew_env[b] = hw_nom[9] * ss;
        yaw_slew_env[b] = hw_nom[10] * ss;

        const float jb_rad = dr_hi[25];
        #pragma unroll
        for (int i = 0; i < 14; ++i) {
            jb_v[i] = (jb_rad > 0.0f) ? ((2.0f * rng_u01_sm64(rng) - 1.0f) * jb_rad) : 0.0f;
            joint_bias[(int64_t)b * 14 + i] = jb_v[i];
        }
        const float gb_rad = dr_hi[26];
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            gb_v[i] = (gb_rad > 0.0f) ? ((2.0f * rng_u01_sm64(rng) - 1.0f) * gb_rad) : 0.0f;
            gyro_bias[(int64_t)b * 3 + i] = gb_v[i];
        }
        const float gt_rad = dr_hi[27];
        if (gt_rad > 0.0f) {
            const float rx = (2.0f * rng_u01_sm64(rng) - 1.0f) * gt_rad;
            const float ry = (2.0f * rng_u01_sm64(rng) - 1.0f) * gt_rad;
            const float cx = cosf(rx), sx = sinf(rx);
            const float cy = cosf(ry), sy = sinf(ry);
            gr_v[0] = cy;   gr_v[1] = sx * sy; gr_v[2] = cx * sy;
            gr_v[3] = 0.0f; gr_v[4] = cx;      gr_v[5] = -sx;
            gr_v[6] = -sy;  gr_v[7] = sx * cy; gr_v[8] = cx * cy;
        } else {
            #pragma unroll
            for (int i = 0; i < 9; ++i) gr_v[i] = ((i % 4) == 0) ? 1.0f : 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < 9; ++i) gravity_rot[(int64_t)b * 9 + i] = gr_v[i];

        dp_v[0] = (mus - 1.0f) / 0.25f;
        dp_v[1] = (ms - 1.0f) / 0.1f;
        dp_v[2] = (ts - 1.0f) / 0.15f;
        dp_v[3] = (kps - 1.0f) / 0.15f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dr_params[(int64_t)b * 4 + i] = dp_v[i];
    }

    int reg = forced_regime;
    if (reg < 0) {
        float u_reg = rng_u01_sm64(rng);
        reg = 9;
        #pragma unroll
        for (int r = 0; r < 10; ++r) {
            if (u_reg <= regime_cdf[r]) { reg = r; break; }
        }
    }
    regime_id[b] = (int64_t)reg;

    int terr = 0;
    if (reg == 9) {
        float u_nat = rng_u01_sm64(rng);
        terr = (u_nat < 0.35f) ? 3 : ((u_nat < 0.70f) ? 4 : ((u_nat < 0.90f) ? 2 : 1));
    }
    terrain_id[b] = (int64_t)terr;

    const float* prof = terrain_table + terr * 6;
    float roll_e = prof[0] * terr_s[0];
    if (has_clutch_drag) roll_e = fminf(fmaxf(roll_e, 0.012f), 0.280f);
    else if (use_gpipe_mode) roll_e = fminf(fmaxf(roll_e, 0.020f), 0.280f);
    const float et3 = prof[3] * terr_s[3];
    SP(PO_TERR + 0, roll_e);
    SP(PO_TERR + 1, prof[1] * terr_s[1]);
    SP(PO_TERR + 2, (prof[2] <= 1.0f + 1e-6f) ? prof[2] : fmaxf(prof[2] * terr_s[2], 1.05f));
    SP(PO_TERR + 3, et3);
    SP(PO_TERR + 4, prof[4] * terr_s[4]);
    base_wheel_mu[b] = prof[5];
    SP(PO_WMU, fminf(fmaxf(prof[5] * mus, 0.35f), 1.25f));

    const float p_soil = (reg == 1 || reg == 6) ? 0.55f : 0.35f;
    post_pipe_soil[b] = (rng_u01_sm64(rng) < p_soil);

    float wc[5] = {0.0f, 1e6f, 1e6f, -1e6f, 0.0f};
    #pragma unroll
    for (int i = 0; i < 5; ++i) SP(PO_WALL + i, wc[i]);

    const float head_x = xb[9 * 7 + 0];
    float y0 = 0.0f;
    #pragma unroll
    for (int p = 0; p < 10; ++p) y0 += xb[p * 7 + 1];
    y0 *= 0.1f;

    const float sgn = (rng_u01_sm64(rng) < 0.5f) ? 1.0f : -1.0f;
    const float ahead = 0.04f + 0.22f * rng_u01_sm64(rng);
    const float kw = samp(28);
    const bool is_pipe = (reg >= 1 && reg <= 8);

    const float* plo = v8_pipe_lo + reg * 7;
    const float* psp = v8_pipe_span + reg * 7;
    float pv[7];
    #pragma unroll
    for (int j = 0; j < 7; ++j) pv[j] = plo[j] + psp[j] * rng_u01_sm64(rng);

    float pc[12];
    pc[0] = v8_ptype[reg];
    pc[1] = is_pipe ? y0 : 0.0f;
    pc[2] = pv[0];
    pc[3] = is_pipe ? (head_x - ahead) : 1e6f;
    pc[4] = is_pipe ? ((head_x - ahead) - pv[1]) : -1e6f;
    pc[5] = pv[2];
    pc[6] = pv[3];
    pc[7] = sgn;
    pc[8] = pv[4];
    pc[9] = pv[5];
    pc[10] = is_pipe ? kw : 0.0f;
    pc[11] = pv[6];
    #pragma unroll
    for (int i = 0; i < 12; ++i) SP(PO_PIPE + i, pc[i]);
    if (out_pipe_type != nullptr) out_pipe_type[b] = (int64_t)llroundf(pc[0]);

    has_entered_pipe[b] = false;
    has_exited_pipe[b] = false;

    if (is_pipe) {
        gg[0] = gg[1] = gg[2] = gg[3] = gg[4] = 0.0f;
    } else if (terr == 3) {
        const float sl_g = 0.06116262f;
        gg[0] = (2.0f * rng_u01_sm64(rng) - 1.0f) * sl_g;
        gg[1] = (2.0f * rng_u01_sm64(rng) - 1.0f) * sl_g;
        gg[2] = 0.006f + 0.007f * rng_u01_sm64(rng);
        gg[3] = 18.0f + 14.0f * rng_u01_sm64(rng);
        gg[4] = 18.0f + 14.0f * rng_u01_sm64(rng);
    } else if (terr == 4) {
        const float sl_r = 0.07870171f;
        gg[0] = (2.0f * rng_u01_sm64(rng) - 1.0f) * sl_r;
        gg[1] = (2.0f * rng_u01_sm64(rng) - 1.0f) * sl_r;
        gg[2] = 0.008f + 0.009f * rng_u01_sm64(rng);
        gg[3] = 7.0f + 7.0f * rng_u01_sm64(rng);
        gg[4] = 7.0f + 7.0f * rng_u01_sm64(rng);
    }
    #pragma unroll
    for (int i = 0; i < 5; ++i) SP(PO_GGEOM + i, gg[i]);

    float vx_c = is_pipe
        ? (hw_nom[16] + (hw_nom[17] - hw_nom[16]) * rng_u01_sm64(rng))
        : (hw_nom[14] + (hw_nom[15] - hw_nom[14]) * rng_u01_sm64(rng));
    bool is_stop = (!is_pipe) && (rng_u01_sm64(rng) < hw_nom[18]);
    if (is_stop) vx_c = 0.0f;
    float wz_c = 0.0f;
    if (stage >= 2) {
        float raw_wz = (2.0f * rng_u01_sm64(rng) - 1.0f) * hw_nom[19];
        bool straight = (rng_u01_sm64(rng) < hw_nom[20]);
        if ((!is_stop) && (!straight) && (!is_pipe)) wz_c = raw_wz;
    }
    const float stop_f = is_stop ? 1.0f : 0.0f;
    cmd[(int64_t)b * 3 + 0] = vx_c;
    cmd[(int64_t)b * 3 + 1] = wz_c;
    cmd[(int64_t)b * 3 + 2] = stop_f;

    // 3. Exact align_pose_to_ground + write final pose into _st_soa
    const float sx = gg[0], sy = gg[1], amp = gg[2];
    const float rx = atanf(sy), ry = -atanf(sx);
    const float cx = cosf(0.5f * rx), sx2 = sinf(0.5f * rx);
    const float cy = cosf(0.5f * ry), sy2 = sinf(0.5f * ry);
    const float qs[4] = {sx2 * cy, cx * sy2, -sx2 * sy2, cx * cy};
    float com[3] = {0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int p = 0; p < 10; ++p) {
        com[0] += xb[p * 7 + 0]; com[1] += xb[p * 7 + 1]; com[2] += xb[p * 7 + 2];
    }
    com[0] *= 0.1f; com[1] *= 0.1f; com[2] *= 0.1f;
    float z_com = sx * com[0] + sy * com[1];
    if (amp != 0.0f) z_com += amp * sinf(gg[3] * com[0]) * cosf(gg[4] * com[1]);
    const float z_lift = z_com + fabsf(amp);

    float Rp[10][9];
    #pragma unroll
    for (int p = 0; p < 10; ++p) {
        float* xp = xb + p * 7;
        float rel[3] = {xp[0] - com[0], xp[1] - com[1], xp[2] - com[2]};
        float pr_rot[3]; qrotf(qs, rel, pr_rot);
        xp[0] = pr_rot[0] + com[0]; xp[1] = pr_rot[1] + com[1]; xp[2] = pr_rot[2] + com[2] + z_lift;
        float qn[4]; qmulf(qs, xp + 3, qn);
        float inv_n = rsqrtf(fmaxf(qn[0]*qn[0] + qn[1]*qn[1] + qn[2]*qn[2] + qn[3]*qn[3], 1e-24f));
        xp[3] = qn[0] * inv_n; xp[4] = qn[1] * inv_n; xp[5] = qn[2] * inv_n; xp[6] = qn[3] * inv_n;
        qmatf(xp + 3, Rp[p]);
        #pragma unroll
        for (int k = 0; k < 7; ++k) ST(SO_X + p * 7 + k, xp[k]);
    }

    // 4. Initial pipe membership, arc progress, ground height
    float zg_p[10], arc_body = 0.0f, lat_sum = 0.0f;
    int inp_cnt = 0;
    #pragma unroll
    for (int p = 0; p < 10; ++p) {
        const float px = xb[p * 7 + 0], py = xb[p * 7 + 1];
        float zg = sx * px + sy * py;
        if (amp != 0.0f) zg += amp * sinf(gg[3] * px) * cosf(gg[4] * py);
        zg_p[p] = zg;
        bool inp = false;
        float lat = 0.0f, s_p = 0.0f;
        eval_plate_pipe_mem_and_arc_f(px, py, pc, wc, inp, lat, s_p);
        if (inp) ++inp_cnt;
        lat_sum += lat;
        arc_body += ((p >= 7) ? (0.065f + 0.35f / 3.0f) : 0.065f) * s_p;
    }
    const bool in_pipe0 = (inp_cnt > 0);
    prev_pipe_arc[b] = arc_body;
    last_in_pipe[b] = in_pipe0;

    // 5. Initial sensors
    float q_rst[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float* Rpa = Rp[2 * j + 1];
        const float* Rpb = Rp[2 * j + 2];
        float r00 = Rpa[0] * Rpb[0] + Rpa[3] * Rpb[3] + Rpa[6] * Rpb[6];
        float r10 = Rpa[1] * Rpb[0] + Rpa[4] * Rpb[3] + Rpa[7] * Rpb[6];
        q_rst[j] = atan2f(r10, r00);
        last_q[(int64_t)b * 4 + j] = q_rst[j];
    }
    const float* w4 = init_v + 4 * 6 + 3;
    const float* R4 = Rp[4];
    float raw[20];
    #pragma unroll
    for (int i = 0; i < 10; ++i) raw[i] = init_servo[i] + jb_v[i];
    #pragma unroll
    for (int j = 0; j < 4; ++j) raw[10 + j] = q_rst[j] + jb_v[10 + j];
    #pragma unroll
    for (int ax = 0; ax < 3; ++ax) {
        float flp = (ax < 2) ? -1.0f : 1.0f;
        raw[14 + ax] = (R4[0 * 3 + ax] * w4[0] + R4[1 * 3 + ax] * w4[1] + R4[2 * 3 + ax] * w4[2]) * flp + gb_v[ax];
    }
    {
        float base_g[3] = {R4[6], R4[7], -R4[8]};
        #pragma unroll
        for (int ax = 0; ax < 3; ++ax) {
            raw[17 + ax] = gr_v[ax * 3 + 0] * base_g[0] + gr_v[ax * 3 + 1] * base_g[1] + gr_v[ax * 3 + 2] * base_g[2];
        }
    }
    if (sensor_noise != nullptr) {
        const float* n_b = sensor_noise + (int64_t)b * 20;
        #pragma unroll
        for (int i = 0; i < 20; ++i) raw[i] += n_b[i];
    } else if (obs_noise_mult > 0.0f && noise_scale != nullptr) {
        #pragma unroll
        for (int i = 0; i < 20; i += 2) {
            float z0, z1;
            rng_gauss2_sm64(rng, z0, z1);
            raw[i] += z0 * noise_scale[i] * obs_noise_mult;
            raw[i + 1] += z1 * noise_scale[i + 1] * obs_noise_mult;
        }
    }
    #pragma unroll
    for (int i = 0; i < 20; ++i) delayed_raw[(int64_t)b * 20 + i] = raw[i];
    #pragma unroll
    for (int i = 0; i < 14; ++i) {
        prev_angles[(int64_t)b * 14 + i] = raw[i];
        dq[(int64_t)b * 14 + i] = 0.0f;
    }

    // 6. Build initial frame & replicate across H_len history + out_obs
    const float vx_scale = cfg[56], wz_scale = cfg[57];
    float fr[65];
    int fi = 0;
    #pragma unroll
    for (int i = 0; i < 14; ++i) fr[fi++] = raw[i] / angle_scale[i];
    #pragma unroll
    for (int i = 0; i < 14; ++i) fr[fi++] = 0.0f;
    if (include_q_err) {
        #pragma unroll
        for (int i = 0; i < 14; ++i) {
            float tgt_i = (i < 10) ? servo_neutral : 0.0f;
            fr[fi++] = fminf(fmaxf((tgt_i - raw[i]) / angle_scale[i], -2.0f), 2.0f);
        }
    }
    #pragma unroll
    for (int i = 0; i < 6; ++i) fr[fi++] = raw[14 + i];
    #pragma unroll
    for (int i = 0; i < 14; ++i) fr[fi++] = 0.0f;
    fr[fi++] = vx_c / vx_scale;
    fr[fi++] = wz_c / wz_scale;
    fr[fi++] = stop_f;

    float* hist_b = history + (int64_t)b * H_len * frame_size;
    float* obs_b = (out_obs != nullptr) ? (out_obs + (int64_t)b * H_len * frame_size) : nullptr;
    for (int t = 0; t < H_len; ++t) {
        for (int f = 0; f < frame_size; ++f) {
            hist_b[t * frame_size + f] = fr[f];
            if (obs_b != nullptr) obs_b[t * frame_size + f] = fr[f];
        }
    }

    // 7. Build initial out_est [B, 7]
    float* est_b = out_est + (int64_t)b * 7;
    est_b[0] = 0.0f; est_b[1] = 0.0f; est_b[2] = 0.0f;
    est_b[3] = 0.0f; est_b[4] = 0.0f;
    est_b[5] = has_clutch_drag
        ? fminf(fmaxf(((roll_e + dyn_v[7] / 0.0243f) - 0.055f) / 0.25f, 0.0f), 1.0f)
        : fminf(fmaxf((roll_e - cfg[59]) / cfg[60], 0.0f), 1.0f);
    est_b[6] = 0.0f;

    // 8. Build initial out_priv [B, 108/109]
    float* pr_o = out_priv + (int64_t)b * priv_size;
    pr_o[0] = 0.0f; pr_o[1] = 0.0f; pr_o[2] = 0.0f;
    pr_o[3] = 0.0f; pr_o[4] = 0.0f; pr_o[5] = 0.0f;
    pr_o[6] = -vx_c / vx_scale; pr_o[7] = 0.0f; pr_o[8] = -wz_c / wz_scale;
    #pragma unroll
    for (int p = 0; p < 10; ++p) {
        pr_o[9 + p] = (xb[p * 7 + 2] - zg_p[p] - 0.133f) / 0.05f;
        pr_o[19 + p] = Rp[p][8];
        pr_o[74 + p] = 0.0f;
    }
    #pragma unroll
    for (int s = 0; s < 5; ++s) {
        const float* xa = xb + (2 * s) * 7;
        const float* xbp = xb + (2 * s + 1) * 7;
        const float* Ra = Rp[2 * s];
        float g = (xbp[0] - xa[0]) * (-Ra[0]) + (xbp[1] - xa[1]) * (-Ra[3]) + (xbp[2] - xa[2]) * (-Ra[6]);
        pr_o[29 + s] = (g - 0.100f) / 0.03f;
    }
    #pragma unroll
    for (int i = 0; i < 20; ++i) {
        pr_o[34 + i] = init_tension[i] / 15.0f;
        pr_o[54 + i] = init_support[i] / 5.0f;
    }
    pr_o[84] = (0.03f - 0.01f) / 0.01f;
    pr_o[85] = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) pr_o[86 + i] = dp_v[i];
    pr_o[90] = 0.0f; pr_o[91] = 0.0f; pr_o[92] = 0.0f;
    pr_o[93] = 0.0f; pr_o[94] = 0.0f; pr_o[95] = 0.0f;
    pr_o[96] = (float)inp_cnt * 0.1f;
    const bool use_pc = (pc[0] > 0.5f) && (pc[10] > 0.0f);
    pr_o[97] = use_pc
        ? fminf(fmaxf((pc[2] - 0.095f) / 0.05f, 0.0f), 2.0f)
        : ((wc[4] > 0.0f) ? fminf(fmaxf(wc[1] / 0.05f, 0.0f), 2.0f) : 2.0f);
    pr_o[98] = roll_e / 0.25f;
    pr_o[99] = et3 / 800.0f;
    pr_o[100] = in_pipe0 ? 1.0f : 0.0f;
    pr_o[101] = in_pipe0 ? fminf(fmaxf((lat_sum * 0.1f) / 0.05f, -2.0f), 2.0f) : 0.0f;
    pr_o[102] = dyn_v[0] / 0.30f;
    pr_o[103] = dyn_v[3] / 0.35f;
    pr_o[104] = dyn_v[5] / 0.20f;
    pr_o[105] = (beta_v - 0.0005f) / 0.001f;
    pr_o[106] = gg[0] / 0.10f;
    pr_o[107] = gg[1] / 0.10f;
    if (has_clutch_drag && priv_size > 108) {
        pr_o[108] = dyn_v[7] / 0.004f;
    }
}
#endif  // HYPER_COUNT == 5
