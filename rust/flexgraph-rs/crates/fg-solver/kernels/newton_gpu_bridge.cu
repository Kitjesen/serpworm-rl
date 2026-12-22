// Standalone Strict-IEEE NVRTC CUDA C++ Shared-VRAM Closed-Loop Bridge Kernels (FlexGraph-Newton v5).
// Compile with `-DFG_USE_FP64=1` (FP64) or `-DFG_USE_FP64=0` (FP32); do NOT pass `--use_fast_math`.
// Zero nvcc, zero external headers. Connects Kamino SoA ([slot * n_worlds + w]), Sparse MPM AoS,
// and VBD Cable AoS directly inside GPU VRAM for zero-host-roundtrip CUDA Graph execution.

#ifndef FG_USE_FP64
#define FG_USE_FP64 1
#endif

typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

#if FG_USE_FP64
typedef double real_t;
#define R(x) ((double)(x))
#define r_sqrt(x) sqrt(x)
#define r_abs(x) fabs(x)
#define r_max(a, b) fmax(a, b)
#define r_min(a, b) fmin(a, b)
#define r_isfinite(x) isfinite(x)
#define NGB_EPS_NORM 1e-15
#else
typedef float real_t;
#define R(x) ((float)(x))
#define r_sqrt(x) sqrtf(x)
#define r_abs(x) fabsf(x)
#define r_max(a, b) fmaxf(a, b)
#define r_min(a, b) fminf(a, b)
#define r_isfinite(x) isfinite(x)
#define NGB_EPS_NORM 1e-12f
#endif

__device__ __forceinline__ real_t ngb_clamp(real_t x, real_t lo, real_t hi) {
    return r_min(r_max(x, lo), hi);
}

__device__ __forceinline__ void ngb_atomic_add(real_t* addr, real_t val) {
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

__device__ __forceinline__ real_t ngb_dot3(const real_t a[3], const real_t b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

__device__ __forceinline__ void ngb_cross3(const real_t a[3], const real_t b[3], real_t out[3]) {
    real_t x = a[1] * b[2] - a[2] * b[1];
    real_t y = a[2] * b[0] - a[0] * b[2];
    real_t z = a[0] * b[1] - a[1] * b[0];
    out[0] = x; out[1] = y; out[2] = z;
}

__device__ __forceinline__ real_t ngb_norm3(const real_t a[3]) {
    return r_sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
}

__device__ __forceinline__ void ngb_q_normalize(real_t q[4]) {
    real_t n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if (!r_isfinite(n2) || n2 <= NGB_EPS_NORM * NGB_EPS_NORM) {
        q[0] = R(0.0); q[1] = R(0.0); q[2] = R(0.0); q[3] = R(1.0);
        return;
    }
    real_t inv = R(1.0) / r_sqrt(n2);
    q[0] *= inv; q[1] *= inv; q[2] *= inv; q[3] *= inv;
}

__device__ __forceinline__ void ngb_q_rot(const real_t q[4], const real_t v[3], real_t out[3]) {
    real_t qv[3] = {q[0], q[1], q[2]};
    real_t c1[3];
    ngb_cross3(qv, v, c1);
    real_t t[3] = {R(2.0) * c1[0], R(2.0) * c1[1], R(2.0) * c1[2]};
    real_t c2[3];
    ngb_cross3(qv, t, c2);
    out[0] = v[0] + q[3] * t[0] + c2[0];
    out[1] = v[1] + q[3] * t[1] + c2[1];
    out[2] = v[2] + q[3] * t[2] + c2[2];
}

extern "C" {

// Reset Kamino external wrench buffer from immutable base wrench buffer and clear per-step
// accumulated MPM velocity-delta norm scalar (when non-null).
__global__ void ngb_copy_base_wrench_kernel(
    uint64_t n_items,
    const real_t* __restrict__ src,
    real_t* __restrict__ dst,
    real_t* __restrict__ d_mpm_dv_norm_acc
) {
    uint64_t i = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (i == 0ULL && d_mpm_dv_norm_acc != nullptr) {
        d_mpm_dv_norm_acc[0] = R(0.0);
    }
    if (i >= n_items) return;
    dst[i] = src[i];
}

// Evaluate internal VBD cable reaction force & torque at each body attachment and atomically
// accumulate into Kamino SoA k_ext_wrench[(b*6 + d) * n_worlds + w].
// Uses the true rigid anchor velocity (k_vel + k_omega x r) because VBD zeroes pinned vertex velocity.
__global__ void ngb_vbd_endpoint_wrench_to_kamino_kernel(
    uint64_t n_attachments,
    uint64_t n_worlds,
    real_t max_force_n,
    real_t max_torque_nm,
    const uint32_t* __restrict__ att_v,
    const uint32_t* __restrict__ att_neighbor_u,
    const real_t* __restrict__ att_rest_len,
    const real_t* __restrict__ att_ks,
    const real_t* __restrict__ att_kd,
    const uint32_t* __restrict__ att_world_idx,
    const uint32_t* __restrict__ att_body_idx,
    const real_t* __restrict__ att_local_anchor,
    const real_t* __restrict__ vbd_x,
    const real_t* __restrict__ vbd_v,
    const real_t* __restrict__ k_quat,
    const real_t* __restrict__ k_vel,
    const real_t* __restrict__ k_omega,
    real_t* __restrict__ k_ext_wrench,
    real_t* __restrict__ att_tension_out
) {
    uint64_t a = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (a >= n_attachments) return;

    uint64_t w = (uint64_t)att_world_idx[a];
    uint64_t b = (uint64_t)att_body_idx[a];
    if (w >= n_worlds) return;

    uint64_t v_idx = (uint64_t)att_v[a] * 3ULL;
    uint64_t u_idx = (uint64_t)att_neighbor_u[a] * 3ULL;
    real_t d[3] = {
        vbd_x[u_idx]        - vbd_x[v_idx],
        vbd_x[u_idx + 1ULL] - vbd_x[v_idx + 1ULL],
        vbd_x[u_idx + 2ULL] - vbd_x[v_idx + 2ULL],
    };
    real_t dist = ngb_norm3(d);
    if (!r_isfinite(dist) || dist <= NGB_EPS_NORM) {
        if (att_tension_out != nullptr) att_tension_out[a] = R(0.0);
        return;
    }
    real_t inv_d = R(1.0) / dist;
    real_t dir[3] = {d[0] * inv_d, d[1] * inv_d, d[2] * inv_d};

    uint64_t qb_slot = b * 4ULL;
    real_t qb[4] = {
        k_quat[(qb_slot + 0ULL) * n_worlds + w],
        k_quat[(qb_slot + 1ULL) * n_worlds + w],
        k_quat[(qb_slot + 2ULL) * n_worlds + w],
        k_quat[(qb_slot + 3ULL) * n_worlds + w],
    };
    ngb_q_normalize(qb);

    uint64_t a3 = a * 3ULL;
    real_t loc[3] = {
        att_local_anchor[a3],
        att_local_anchor[a3 + 1ULL],
        att_local_anchor[a3 + 2ULL],
    };
    real_t r[3];
    ngb_q_rot(qb, loc, r);

    uint64_t kb3 = b * 3ULL;
    real_t vb[3] = {
        k_vel[(kb3 + 0ULL) * n_worlds + w],
        k_vel[(kb3 + 1ULL) * n_worlds + w],
        k_vel[(kb3 + 2ULL) * n_worlds + w],
    };
    real_t wb[3] = {
        k_omega[(kb3 + 0ULL) * n_worlds + w],
        k_omega[(kb3 + 1ULL) * n_worlds + w],
        k_omega[(kb3 + 2ULL) * n_worlds + w],
    };
    real_t w_x_r[3];
    ngb_cross3(wb, r, w_x_r);
    real_t v_rel_vec[3] = {
        vbd_v[u_idx]        - (vb[0] + w_x_r[0]),
        vbd_v[u_idx + 1ULL] - (vb[1] + w_x_r[1]),
        vbd_v[u_idx + 2ULL] - (vb[2] + w_x_r[2]),
    };
    real_t v_rel = ngb_dot3(v_rel_vec, dir);
    real_t f_raw = att_ks[a] * (dist - att_rest_len[a]) + att_kd[a] * v_rel;
    if (!r_isfinite(f_raw)) f_raw = R(0.0);
    // Unilateral tension-only cable constraint: cannot sustain compression.
    real_t f_mag = (max_force_n > R(0.0))
        ? r_min(r_max(f_raw, R(0.0)), max_force_n)
        : r_max(f_raw, R(0.0));

    real_t f[3] = {f_mag * dir[0], f_mag * dir[1], f_mag * dir[2]};
    real_t tau[3];
    ngb_cross3(r, f, tau);
    if (max_torque_nm > R(0.0)) {
        real_t t_norm = ngb_norm3(tau);
        if (r_isfinite(t_norm) && t_norm > max_torque_nm) {
            real_t sc = max_torque_nm / t_norm;
            tau[0] *= sc; tau[1] *= sc; tau[2] *= sc;
        }
    }

    uint64_t wb6 = b * 6ULL;
    ngb_atomic_add(&k_ext_wrench[(wb6 + 0ULL) * n_worlds + w], f[0]);
    ngb_atomic_add(&k_ext_wrench[(wb6 + 1ULL) * n_worlds + w], f[1]);
    ngb_atomic_add(&k_ext_wrench[(wb6 + 2ULL) * n_worlds + w], f[2]);
    ngb_atomic_add(&k_ext_wrench[(wb6 + 3ULL) * n_worlds + w], tau[0]);
    ngb_atomic_add(&k_ext_wrench[(wb6 + 4ULL) * n_worlds + w], tau[1]);
    ngb_atomic_add(&k_ext_wrench[(wb6 + 5ULL) * n_worlds + w], tau[2]);

    if (att_tension_out != nullptr) {
        att_tension_out[a] = f_mag;
    }
}

// Copy coupled Kamino SoA poses & velocities into Sparse MPM AoS body arrays AND write updated
// world-space anchor coordinates into VBD vbd_pin_pos — 100% inside VRAM.
__global__ void ngb_kamino_to_mpm_and_vbd_kernel(
    uint64_t n_mpm_links,
    uint64_t n_attachments,
    uint64_t n_worlds,
    const uint32_t* __restrict__ mpm_link_world,
    const uint32_t* __restrict__ mpm_link_k_body,
    const uint32_t* __restrict__ mpm_link_m_body,
    const uint32_t* __restrict__ att_v,
    const uint32_t* __restrict__ att_world_idx,
    const uint32_t* __restrict__ att_body_idx,
    const real_t* __restrict__ att_local_anchor,
    const real_t* __restrict__ k_pos,
    const real_t* __restrict__ k_quat,
    const real_t* __restrict__ k_vel,
    const real_t* __restrict__ k_omega,
    real_t* __restrict__ mpm_b_pos,
    real_t* __restrict__ mpm_b_quat,
    real_t* __restrict__ mpm_b_vel,
    real_t* __restrict__ mpm_b_omega,
    real_t* __restrict__ vbd_pin_pos_prev,
    real_t* __restrict__ vbd_pin_pos
) {
    uint64_t tid = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (tid < n_mpm_links) {
        uint64_t w = (uint64_t)mpm_link_world[tid];
        uint64_t kb = (uint64_t)mpm_link_k_body[tid];
        uint64_t mb = (uint64_t)mpm_link_m_body[tid];
        if (w < n_worlds) {
            uint64_t kb3 = kb * 3ULL;
            uint64_t kb4 = kb * 4ULL;
            uint64_t mb3 = mb * 3ULL;
            uint64_t mb4 = mb * 4ULL;
            real_t qb[4] = {
                k_quat[(kb4 + 0ULL) * n_worlds + w],
                k_quat[(kb4 + 1ULL) * n_worlds + w],
                k_quat[(kb4 + 2ULL) * n_worlds + w],
                k_quat[(kb4 + 3ULL) * n_worlds + w],
            };
            ngb_q_normalize(qb);
            #pragma unroll
            for (int d = 0; d < 3; ++d) {
                mpm_b_pos[mb3 + (uint64_t)d]   = k_pos[(kb3 + (uint64_t)d) * n_worlds + w];
                mpm_b_vel[mb3 + (uint64_t)d]   = k_vel[(kb3 + (uint64_t)d) * n_worlds + w];
                mpm_b_omega[mb3 + (uint64_t)d] = k_omega[(kb3 + (uint64_t)d) * n_worlds + w];
            }
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                mpm_b_quat[mb4 + (uint64_t)d] = qb[d];
            }
        }
        return;
    }

    uint64_t a = tid - n_mpm_links;
    if (a >= n_attachments) return;
    uint64_t w = (uint64_t)att_world_idx[a];
    uint64_t kb = (uint64_t)att_body_idx[a];
    if (w >= n_worlds) return;

    uint64_t kb3 = kb * 3ULL;
    uint64_t kb4 = kb * 4ULL;
    real_t qb[4] = {
        k_quat[(kb4 + 0ULL) * n_worlds + w],
        k_quat[(kb4 + 1ULL) * n_worlds + w],
        k_quat[(kb4 + 2ULL) * n_worlds + w],
        k_quat[(kb4 + 3ULL) * n_worlds + w],
    };
    ngb_q_normalize(qb);
    uint64_t a3 = a * 3ULL;
    real_t loc[3] = {
        att_local_anchor[a3],
        att_local_anchor[a3 + 1ULL],
        att_local_anchor[a3 + 2ULL],
    };
    real_t r[3];
    ngb_q_rot(qb, loc, r);
    uint64_t vo = (uint64_t)att_v[a] * 3ULL;
    if (vbd_pin_pos_prev != nullptr) {
        vbd_pin_pos_prev[vo]        = vbd_pin_pos[vo];
        vbd_pin_pos_prev[vo + 1ULL] = vbd_pin_pos[vo + 1ULL];
        vbd_pin_pos_prev[vo + 2ULL] = vbd_pin_pos[vo + 2ULL];
    }
    vbd_pin_pos[vo]        = k_pos[(kb3 + 0ULL) * n_worlds + w] + r[0];
    vbd_pin_pos[vo + 1ULL] = k_pos[(kb3 + 1ULL) * n_worlds + w] + r[1];
    vbd_pin_pos[vo + 2ULL] = k_pos[(kb3 + 2ULL) * n_worlds + w] + r[2];
}

// Add accumulated Sparse MPM rigid impulse deltas (mpm_b_dv, mpm_b_dw) directly into Kamino SoA
// (k_vel, k_omega), accumulate delta norm scalar (when non-null), and zero (mpm_b_dv, mpm_b_dw).
__global__ void ngb_mpm_dv_to_kamino_kernel(
    uint64_t n_mpm_links,
    uint64_t n_worlds,
    const uint32_t* __restrict__ mpm_link_world,
    const uint32_t* __restrict__ mpm_link_k_body,
    const uint32_t* __restrict__ mpm_link_m_body,
    real_t* __restrict__ mpm_b_dv,
    real_t* __restrict__ mpm_b_dw,
    real_t* __restrict__ k_vel,
    real_t* __restrict__ k_omega,
    real_t* __restrict__ d_mpm_dv_norm_acc
) {
    uint64_t i = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (i >= n_mpm_links) return;

    uint64_t w = (uint64_t)mpm_link_world[i];
    uint64_t kb = (uint64_t)mpm_link_k_body[i];
    uint64_t mb = (uint64_t)mpm_link_m_body[i];
    if (w >= n_worlds) return;

    uint64_t mb3 = mb * 3ULL;
    real_t dv[3] = {
        r_isfinite(mpm_b_dv[mb3])        ? mpm_b_dv[mb3]        : R(0.0),
        r_isfinite(mpm_b_dv[mb3 + 1ULL]) ? mpm_b_dv[mb3 + 1ULL] : R(0.0),
        r_isfinite(mpm_b_dv[mb3 + 2ULL]) ? mpm_b_dv[mb3 + 2ULL] : R(0.0),
    };
    real_t dw[3] = {
        r_isfinite(mpm_b_dw[mb3])        ? mpm_b_dw[mb3]        : R(0.0),
        r_isfinite(mpm_b_dw[mb3 + 1ULL]) ? mpm_b_dw[mb3 + 1ULL] : R(0.0),
        r_isfinite(mpm_b_dw[mb3 + 2ULL]) ? mpm_b_dw[mb3 + 2ULL] : R(0.0),
    };

    uint64_t kb3 = kb * 3ULL;
    ngb_atomic_add(&k_vel[(kb3 + 0ULL) * n_worlds + w], dv[0]);
    ngb_atomic_add(&k_vel[(kb3 + 1ULL) * n_worlds + w], dv[1]);
    ngb_atomic_add(&k_vel[(kb3 + 2ULL) * n_worlds + w], dv[2]);
    ngb_atomic_add(&k_omega[(kb3 + 0ULL) * n_worlds + w], dw[0]);
    ngb_atomic_add(&k_omega[(kb3 + 1ULL) * n_worlds + w], dw[1]);
    ngb_atomic_add(&k_omega[(kb3 + 2ULL) * n_worlds + w], dw[2]);

    if (d_mpm_dv_norm_acc != nullptr) {
        real_t d_norm = r_sqrt(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]);
        ngb_atomic_add(&d_mpm_dv_norm_acc[0], d_norm);
    }

    mpm_b_dv[mb3] = R(0.0);
    mpm_b_dv[mb3 + 1ULL] = R(0.0);
    mpm_b_dv[mb3 + 2ULL] = R(0.0);
    mpm_b_dw[mb3] = R(0.0);
    mpm_b_dw[mb3 + 1ULL] = R(0.0);
    mpm_b_dw[mb3 + 2ULL] = R(0.0);
}

} // extern "C"
