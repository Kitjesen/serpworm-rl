// Persistent FP32 10-Plate Reduced-Order Model (ROM) CUDA Physics Engine (V1).
//
// Condenses the 600 internal spring-steel strip beam nodes into an exact Schur-condensed
// SPD 6x6 rest stiffness K0_std + 31-parameter z-symmetric cubic/quartic nonlinear potential
// per strip (summed over all 8 strips per segment, R^2 > 0.9998 vs 16-element FP64 FEM) plus
// analytic per-strip arch-bow outer-envelope pipe/ground contact (MAE < 0.5 mm).
//
// Architecture:
//   - 1 warp (32 lanes) = 1 environment; 4 warps (128 threads) = 4 environments per block.
//   - Entire 10-plate / 20-wheel / 5-segment robot state (~5 KB/env) stays resident in
//     shared memory across ALL substeps and sensor ticks: zero global HBM round-trips
//     between substeps, zero atomicAdd, and zero __syncthreads() inside the physics loop.
//   - Preserves exact v9_needle_clutch ARPC contact (T_0 drag, 1.5 deg backlash, Stribeck,
//     Hunt-Crossley, Bekker rut, pivot, airborne spin stop), eccentric-crank Capstan tendons,
//     yaw stiction, all 8 analytical pipe geometries, and DC-servo static I^2R Joule heating.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

// === ROM_HYPER_SPLICE_MATH_START ===
constexpr int WARPS_PER_BLOCK = 4;
constexpr int BLOCK_THREADS = WARPS_PER_BLOCK * 32;  // 128 threads = 4 envs/block
constexpr int NUM_SEGS = 5;
constexpr int NUM_PLATES = 10;
constexpr int NUM_WHEELS = 20;
constexpr int STRIPS_PER_SEG = 8;

// ---------------------------------------------------------------------------
// FP32 3D / quaternion / SE(3) & sub-warp reduction helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ void cross3f(const float a[3], const float b[3], float out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

__device__ __forceinline__ float dot3f(const float a[3], const float b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

__device__ __forceinline__ float norm3f(const float a[3]) {
    return sqrtf(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
}

__device__ __forceinline__ void unit3f(const float a[3], float out[3]) {
    float n2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
    float inv = (n2 > 1e-24f) ? rsqrtf(n2) : 1e12f;
    out[0] = a[0] * inv;
    out[1] = a[1] * inv;
    out[2] = a[2] * inv;
}

__device__ __forceinline__ void qmulf(const float a[4], const float b[4], float out[4]) {
    float x = a[3] * b[0] + b[3] * a[0] + (a[1] * b[2] - a[2] * b[1]);
    float y = a[3] * b[1] + b[3] * a[1] + (a[2] * b[0] - a[0] * b[2]);
    float z = a[3] * b[2] + b[3] * a[2] + (a[0] * b[1] - a[1] * b[0]);
    float w = a[3] * b[3] - (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]);
    out[0] = x; out[1] = y; out[2] = z; out[3] = w;
}

__device__ __forceinline__ void qconjf(const float q[4], float out[4]) {
    out[0] = -q[0]; out[1] = -q[1]; out[2] = -q[2]; out[3] = q[3];
}

__device__ __forceinline__ void qrotf(const float q[4], const float v[3], float out[3]) {
    float tx = 2.0f * (q[1] * v[2] - q[2] * v[1]);
    float ty = 2.0f * (q[2] * v[0] - q[0] * v[2]);
    float tz = 2.0f * (q[0] * v[1] - q[1] * v[0]);
    out[0] = v[0] + q[3] * tx + (q[1] * tz - q[2] * ty);
    out[1] = v[1] + q[3] * ty + (q[2] * tx - q[0] * tz);
    out[2] = v[2] + q[3] * tz + (q[0] * ty - q[1] * tx);
}

__device__ __forceinline__ void qmatf(const float q[4], float R[9]) {
    float x = q[0], y = q[1], z = q[2], w = q[3];
    float xx = x * x, yy = y * y, zz = z * z;
    float xy = x * y, xz = x * z, yz = y * z;
    float wx = w * x, wy = w * y, wz = w * z;
    R[0] = 1.0f - 2.0f * (yy + zz); R[1] = 2.0f * (xy - wz);        R[2] = 2.0f * (xz + wy);
    R[3] = 2.0f * (xy + wz);        R[4] = 1.0f - 2.0f * (xx + zz); R[5] = 2.0f * (yz - wx);
    R[6] = 2.0f * (xz - wy);        R[7] = 2.0f * (yz + wx);        R[8] = 1.0f - 2.0f * (xx + yy);
}

__device__ __forceinline__ void qlogf(const float q_in[4], float out[3]) {
    float s = (q_in[3] < 0.0f) ? -1.0f : 1.0f;
    float x = s * q_in[0], y = s * q_in[1], z = s * q_in[2], w = s * q_in[3];
    float n = sqrtf(x * x + y * y + z * z);
    float scale = (n > 1e-7f) ? (2.0f * atan2f(n, w) / n) : 2.0f;
    out[0] = x * scale;
    out[1] = y * scale;
    out[2] = z * scale;
}

__device__ __forceinline__ void se3_integrate_f(float x[7], const float v[6], float h) {
    x[0] += h * v[0];
    x[1] += h * v[1];
    x[2] += h * v[2];
    float ox = 0.5f * h * v[3];
    float oy = 0.5f * h * v[4];
    float oz = 0.5f * h * v[5];
    float t2 = ox * ox + oy * oy + oz * oz;
    float th = sqrtf(t2);
    float sc = (th < 1e-4f) ? (1.0f - t2 * (1.0f / 6.0f)) : (sinf(th) / th);
    float eq[4] = {ox * sc, oy * sc, oz * sc, cosf(th)};
    float qn[4];
    qmulf(eq, x + 3, qn);
    float inv = rsqrtf(fmaxf(qn[0] * qn[0] + qn[1] * qn[1] + qn[2] * qn[2] + qn[3] * qn[3], 1e-24f));
    x[3] = qn[0] * inv;
    x[4] = qn[1] * inv;
    x[5] = qn[2] * inv;
    x[6] = qn[3] * inv;
}

__device__ __forceinline__ float subwarp_sum8_f(unsigned mask, float v) {
    v += __shfl_down_sync(mask, v, 4, 8);
    v += __shfl_down_sync(mask, v, 2, 8);
    v += __shfl_down_sync(mask, v, 1, 8);
    return v;
}

__device__ __forceinline__ float subwarp_min8_f(unsigned mask, float v) {
    v = fminf(v, __shfl_down_sync(mask, v, 4, 8));
    v = fminf(v, __shfl_down_sync(mask, v, 2, 8));
    v = fminf(v, __shfl_down_sync(mask, v, 1, 8));
    return v;
}

__device__ __forceinline__ bool chol_factor_and_solve_12x12_packed_f(float S[78], float inv_diag[12], float rhs[12]) {
    // In-place packed lower-triangular 12x12 Cholesky factorization + solve (float32), saving inv_diag in SMEM
    for (int i = 0; i < 12; ++i) {
        const int row_i = (i * (i + 1)) >> 1;
        for (int j = 0; j < i; ++j) {
            const int row_j = (j * (j + 1)) >> 1;
            float sum = S[row_i + j];
            for (int k = 0; k < j; ++k) {
                sum -= S[row_i + k] * S[row_j + k];
            }
            S[row_i + j] = sum * inv_diag[j];
        }
        float d = S[row_i + i];
        for (int k = 0; k < i; ++k) {
            float l_ik = S[row_i + k];
            d -= l_ik * l_ik;
        }
        if (!(d > 1e-12f)) {
            return false;
        }
        float lii = sqrtf(d);
        S[row_i + i] = lii;
        inv_diag[i] = 1.0f / lii;
    }
    for (int i = 0; i < 12; ++i) {
        const int row_i = (i * (i + 1)) >> 1;
        float sum = rhs[i];
        for (int k = 0; k < i; ++k) sum -= S[row_i + k] * rhs[k];
        rhs[i] = sum * inv_diag[i];
    }
    for (int i = 11; i >= 0; --i) {
        float sum = rhs[i];
        for (int k = i + 1; k < 12; ++k) {
            const int row_k = (k * (k + 1)) >> 1;
            sum -= S[row_k + i] * rhs[k];
        }
        rhs[i] = sum * inv_diag[i];
    }
    return true;
}

__device__ __forceinline__ void chol_solve_only_12x12_packed_f(const float S[78], const float inv_diag[12], float rhs[12]) {
    // Fast O(12^2) triangular forward/back solve reusing cached SMEM Cholesky factor L (zero sqrt/div!)
    for (int i = 0; i < 12; ++i) {
        const int row_i = (i * (i + 1)) >> 1;
        float sum = rhs[i];
        for (int k = 0; k < i; ++k) sum -= S[row_i + k] * rhs[k];
        rhs[i] = sum * inv_diag[i];
    }
    for (int i = 11; i >= 0; --i) {
        float sum = rhs[i];
        for (int k = i + 1; k < 12; ++k) {
            const int row_k = (k * (k + 1)) >> 1;
            sum -= S[row_k + i] * rhs[k];
        }
        rhs[i] = sum * inv_diag[i];
    }
}

// ---------------------------------------------------------------------------
// Analytical 8-Type Pipe Contact (FP32 mirror of fused_physics.cu)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void accumulate_surface_contact_3d_f(
    const float vel[3],
    float pen,
    const float n[3],
    float k_w,
    float c_w,
    float mu_w,
    float h,
    int implicit_c,
    float f_acc[3],
    float k_tri6[6],
    float& fn_acc,
    float* f_mode_extra = nullptr
) {
    if (pen <= 0.0f || k_w <= 0.0f) return;
    const float vn = vel[0] * n[0] + vel[1] * n[1] + vel[2] * n[2];
    const float raw_fn = k_w * pen - c_w * vn;
    if (raw_fn <= 0.0f) return;
    fn_acc += raw_fn;

    const float vt0 = vel[0] - vn * n[0];
    const float vt1 = vel[1] - vn * n[1];
    const float vt2 = vel[2] - vn * n[2];
    const float vt_mag = sqrtf(vt0 * vt0 + vt1 * vt1 + vt2 * vt2);
    const float v_reg = 0.015f;
    const float th = tanhf(vt_mag / v_reg);
    const float inv_vt = (vt_mag > 1e-7f) ? (th / vt_mag) : (1.0f / v_reg);
    const float fscale = -mu_w * raw_fn * inv_vt;

    f_acc[0] += raw_fn * n[0] + fscale * vt0;
    f_acc[1] += raw_fn * n[1] + fscale * vt1;
    f_acc[2] += raw_fn * n[2] + fscale * vt2;

    if (f_mode_extra != nullptr) {
        if (implicit_c) {
            const float ct = (mu_w * raw_fn / v_reg) * fmaxf(1.0f - th * th, 0.0f);
            f_mode_extra[0] += c_w * vn * n[0] + ct * vt0;
            f_mode_extra[1] += c_w * vn * n[1] + ct * vt1;
            f_mode_extra[2] += c_w * vn * n[2] + ct * vt2;
            const float hk = h * k_w * vn;
            f_mode_extra[3] -= hk * n[0];
            f_mode_extra[4] -= hk * n[1];
            f_mode_extra[5] -= hk * n[2];

            const float wn = h * c_w + (h * h) * k_w;
            const float wt = h * ct;
            const float dw = wn - wt;
            k_tri6[0] += dw * n[0] * n[0] + wt;
            k_tri6[1] += dw * n[1] * n[0];
            k_tri6[2] += dw * n[1] * n[1] + wt;
            k_tri6[3] += dw * n[2] * n[0];
            k_tri6[4] += dw * n[2] * n[1];
            k_tri6[5] += dw * n[2] * n[2] + wt;
        }
    } else if (implicit_c == 1) {
        const float ct = (mu_w * raw_fn / v_reg) * fmaxf(1.0f - th * th, 0.0f);
        f_acc[0] += c_w * vn * n[0] + ct * vt0;
        f_acc[1] += c_w * vn * n[1] + ct * vt1;
        f_acc[2] += c_w * vn * n[2] + ct * vt2;

        const float wn = h * c_w + (h * h) * k_w;
        const float wt = h * ct;
        const float dw = wn - wt;
        k_tri6[0] += dw * n[0] * n[0] + wt;
        k_tri6[1] += dw * n[1] * n[0];
        k_tri6[2] += dw * n[1] * n[1] + wt;
        k_tri6[3] += dw * n[2] * n[0];
        k_tri6[4] += dw * n[2] * n[1];
        k_tri6[5] += dw * n[2] * n[2] + wt;
    } else if (implicit_c == 2) {
        const float hk = h * k_w * vn;
        f_acc[0] -= hk * n[0];
        f_acc[1] -= hk * n[1];
        f_acc[2] -= hk * n[2];
    }
}

__device__ __forceinline__ void eval_pipe_contact_f(
    const float pos[3],
    const float vel[3],
    const float pc[12],
    float node_radius,
    float h,
    int implicit_c,
    float k_scale,
    float c_wall,
    float f_acc[3],
    float k_tri6[6],
    float& fn_acc,
    float& lat_signed_out,
    float* f_mode_extra = nullptr
) {
    lat_signed_out = 0.0f;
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
    float u_fun = fminf(fmaxf((x_en + funnel - px) / funnel, 0.0f), 1.0f);
    const float r_flare = in_fun ? (0.055f * (1.0f - u_fun)) : 0.0f;
    const float r_eff = fmaxf(r_in + r_flare - node_radius, 0.005f);

    if (ptype < 3.5f || (ptype > 4.5f && ptype < 5.5f) || (ptype > 7.5f && ptype < 8.5f)) {
        float qx = 0.0f, qy = 0.0f;
        bool active_c = false;
        float r_eff_c = r_eff;

        if (ptype < 1.5f) {
            if (px <= x_en + funnel && px >= x_b) {
                qx = px; qy = y0; active_c = true;
            }
        } else if (ptype < 2.5f) {
            const float cy2 = y0 + sgn * R_b;
            const float ax_a = fminf(fmaxf(px, x_b), x_en + funnel);
            const float ay_a = y0;
            const float d2_a = (px - ax_a) * (px - ax_a) + (py - ay_a) * (py - ay_a);
            float alpha = fminf(fmaxf(atan2f(-(px - x_b), -sgn * (py - cy2)), 0.0f), 1.5707963f);
            const float ax_b = x_b - R_b * sinf(alpha);
            const float ay_b = cy2 - sgn * R_b * cosf(alpha);
            const float d2_b = (px - ax_b) * (px - ax_b) + (py - ay_b) * (py - ay_b);
            const float ax_c = x_b - R_b;
            float sy_c = fminf(fmaxf(sgn * (py - cy2), 0.0f), L_ex);
            const float ay_c = cy2 + sgn * sy_c;
            const float d2_c = (px - ax_c) * (px - ax_c) + (py - ay_c) * (py - ay_c);

            qx = ax_a; qy = ay_a; float bd2 = d2_a;
            if (d2_b < bd2) { qx = ax_b; qy = ay_b; bd2 = d2_b; }
            if (d2_c < bd2) { qx = ax_c; qy = ay_c; }
            const bool past_in = (px > x_en + funnel) && (d2_a <= d2_b) && (d2_a <= d2_c);
            const bool past_out = (sgn * (py - cy2) > L_ex) && (d2_c <= d2_a) && (d2_c <= d2_b);
            active_c = (!past_in) && (!past_out);
        } else if (ptype < 3.5f) {
            float phi = fminf(fmaxf(ang, 0.1f), 1.5707963f);
            const float dx_a = R_b * sinf(phi), dy_a = R_b * (1.0f - cosf(phi));
            const float sx1 = fminf(fmaxf(px, x_b), x_en + funnel), sy1 = y0;
            const float d1 = (px - sx1) * (px - sx1) + (py - sy1) * (py - sy1);
            const float c1x = x_b, c1y = y0 + sgn * R_b;
            float a1 = fminf(fmaxf(atan2f(-(px - c1x), -sgn * (py - c1y)), 0.0f), phi);
            const float sx2 = c1x - R_b * sinf(a1), sy2 = c1y - sgn * R_b * cosf(a1);
            const float d2 = (px - sx2) * (px - sx2) + (py - sy2) * (py - sy2);
            const float c2x = x_b - 2.0f * dx_a, c2y = y0 + sgn * (2.0f * dy_a - R_b);
            float a2 = fminf(fmaxf(atan2f(px - c2x, sgn * (py - c2y)), 0.0f), phi);
            const float sx3 = c2x + R_b * sinf(a2), sy3 = c2y + sgn * R_b * cosf(a2);
            const float d3 = (px - sx3) * (px - sx3) + (py - sy3) * (py - sy3);
            const float y_ex = y0 + sgn * 2.0f * dy_a;
            const float sx4 = fminf(fmaxf(px, c2x - L_ex), c2x), sy4 = y_ex;
            const float d4 = (px - sx4) * (px - sx4) + (py - sy4) * (py - sy4);

            qx = sx1; qy = sy1; float bd = d1;
            if (d2 < bd) { qx = sx2; qy = sy2; bd = d2; }
            if (d3 < bd) { qx = sx3; qy = sy3; bd = d3; }
            if (d4 < bd) { qx = sx4; qy = sy4; }
            const bool past_in = (px > x_en + funnel) && (d1 <= d2) && (d1 <= d3) && (d1 <= d4);
            const bool past_out = (px < c2x - L_ex) && (d4 <= d1) && (d4 <= d2) && (d4 <= d3);
            active_c = (!past_in) && (!past_out);
        } else if (ptype < 5.5f) {
            const float cy5 = y0 + sgn * R_b;
            const float y_ret = y0 + 2.0f * sgn * R_b;
            const float ax_a = fminf(fmaxf(px, x_b), x_en + funnel), ay_a = y0;
            const float d2_a = (px - ax_a) * (px - ax_a) + (py - ay_a) * (py - ay_a);
            const float alpha5 = atan2f(fmaxf(-(px - x_b), 0.0f), -sgn * (py - cy5));
            const float ax_b = x_b - R_b * sinf(alpha5), ay_b = cy5 - sgn * R_b * cosf(alpha5);
            const float d2_b = (px - ax_b) * (px - ax_b) + (py - ay_b) * (py - ay_b);
            const float ax_c = fminf(fmaxf(px, x_b), x_b + L_ex), ay_c = y_ret;
            const float d2_c = (px - ax_c) * (px - ax_c) + (py - ay_c) * (py - ay_c);

            qx = ax_a; qy = ay_a; float bd2 = d2_a;
            if (d2_b < bd2) { qx = ax_b; qy = ay_b; bd2 = d2_b; }
            if (d2_c < bd2) { qx = ax_c; qy = ay_c; }
            const bool past_in = (px > x_en + funnel) && (d2_a <= d2_b) && (d2_a <= d2_c);
            const bool past_out = (px > x_b + L_ex) && (d2_c <= d2_a) && (d2_c <= d2_b);
            active_c = (!past_in) && (!past_out);
            const float rf5 = (sgn * (py - y0) < R_b) ? r_flare : 0.0f;
            r_eff_c = fmaxf(r_in + rf5 - node_radius, 0.005f);
        } else {
            float phi = fminf(fmaxf(ang, 0.1f), 1.35f);
            const float dx_a = R_b * sinf(phi), dy_a = R_b * (1.0f - cosf(phi));
            const float sx1 = fminf(fmaxf(px, x_b), x_en + funnel), sy1 = y0;
            const float d1 = (px - sx1) * (px - sx1) + (py - sy1) * (py - sy1);
            const float c1x = x_b, c1y = y0 + sgn * R_b;
            float a1 = fminf(fmaxf(atan2f(-(px - c1x), -sgn * (py - c1y)), 0.0f), phi);
            const float sx2 = c1x - R_b * sinf(a1), sy2 = c1y - sgn * R_b * cosf(a1);
            const float d2 = (px - sx2) * (px - sx2) + (py - sy2) * (py - sy2);
            const float c2x = x_b - 2.0f * dx_a, c2y = y0 + sgn * (2.0f * dy_a - R_b);
            float a2 = fminf(fmaxf(atan2f(px - c2x, sgn * (py - c2y)), -phi), phi);
            const float sx3 = c2x + R_b * sinf(a2), sy3 = c2y + sgn * R_b * cosf(a2);
            const float d3 = (px - sx3) * (px - sx3) + (py - sy3) * (py - sy3);
            const float c3x = x_b - 4.0f * dx_a, c3y = y0 + sgn * R_b;
            float a3 = fminf(fmaxf(atan2f(-(px - c3x), -sgn * (py - c3y)), -phi), 0.0f);
            const float sx4 = c3x - R_b * sinf(a3), sy4 = c3y - sgn * R_b * cosf(a3);
            const float d4 = (px - sx4) * (px - sx4) + (py - sy4) * (py - sy4);
            const float sx5 = fminf(fmaxf(px, c3x - L_ex), c3x), sy5 = y0;
            const float d5 = (px - sx5) * (px - sx5) + (py - sy5) * (py - sy5);

            qx = sx1; qy = sy1; float bd = d1;
            if (d2 < bd) { qx = sx2; qy = sy2; bd = d2; }
            if (d3 < bd) { qx = sx3; qy = sy3; bd = d3; }
            if (d4 < bd) { qx = sx4; qy = sy4; bd = d4; }
            if (d5 < bd) { qx = sx5; qy = sy5; }
            const bool past_in = (px > x_en + funnel) && (d1 <= d2) && (d1 <= d3) && (d1 <= d4) && (d1 <= d5);
            const bool past_out = (px < c3x - L_ex) && (d5 <= d1) && (d5 <= d2) && (d5 <= d3) && (d5 <= d4);
            active_c = (!past_in) && (!past_out);
        }

        if (active_c) {
            const float dx = px - qx, dy = py - qy, dz = pz - z_c;
            lat_signed_out = (fabsf(dy) >= fabsf(dx)) ? dy : (-sgn * dx);
            const float dr = sqrtf(dx * dx + dy * dy + dz * dz + 1e-18f);
            const float pen = dr - r_eff_c;
            if (pen > 0.0f) {
                const float inv_dr = 1.0f / fmaxf(dr, 1e-8f);
                const float n_cyl[3] = {-dx * inv_dr, -dy * inv_dr, -dz * inv_dr};
                accumulate_surface_contact_3d_f(vel, pen, n_cyl, k_w, c_wall, 0.18f, h, implicit_c, f_acc, k_tri6, fn_acc, f_mode_extra);
            }
        }
    } else if (ptype < 4.5f) {
        const float lx = px - x_b, ly = sgn * (py - y0);
        const float lx_en = x_en - x_b;
        const float hw_core = fmaxf(r_in - node_radius, 0.005f);
        const float hw = hw_core + r_flare;
        lat_signed_out = (lx > ly) ? (py - y0) : (sgn * lx);
        if (lx <= lx_en + funnel && ly <= L_ex && lx >= -hw_core - 0.15f && ly >= -hw_core - 0.15f) {
            if (-hw_core - lx > 0.0f) {
                const float n_end[3] = {1.0f, 0.0f, 0.0f};
                accumulate_surface_contact_3d_f(vel, -hw_core - lx, n_end, k_w, c_wall, 0.18f, h, implicit_c, f_acc, k_tri6, fn_acc, f_mode_extra);
            }
            if (-hw - ly > 0.0f) {
                const float n_out[3] = {0.0f, sgn, 0.0f};
                accumulate_surface_contact_3d_f(vel, -hw - ly, n_out, k_w, c_wall, 0.18f, h, implicit_c, f_acc, k_tri6, fn_acc, f_mode_extra);
            }
            const float cx_f = r_in + r_fil, cy_f = r_in + r_fil, R_cf = r_fil + node_radius;
            if (lx > cx_f) {
                if (ly - hw > 0.0f) {
                    const float n_ew[3] = {0.0f, -sgn, 0.0f};
                    accumulate_surface_contact_3d_f(vel, ly - hw, n_ew, k_w, c_wall, 0.18f, h, implicit_c, f_acc, k_tri6, fn_acc, f_mode_extra);
                }
            } else if (ly > cy_f) {
                if (lx - hw_core > 0.0f) {
                    const float n_xw[3] = {-1.0f, 0.0f, 0.0f};
                    accumulate_surface_contact_3d_f(vel, lx - hw_core, n_xw, k_w, c_wall, 0.18f, h, implicit_c, f_acc, k_tri6, fn_acc, f_mode_extra);
                }
            } else if (lx > r_in - node_radius - r_fil && ly > r_in - node_radius - r_fil) {
                const float dfx = lx - cx_f, dfy = ly - cy_f;
                const float d_f = sqrtf(dfx * dfx + dfy * dfy + 1e-18f);
                if (R_cf - d_f > 0.0f) {
                    const float inv_df = 1.0f / fmaxf(d_f, 1e-8f);
                    const float n_cf[3] = {dfx * inv_df, sgn * dfy * inv_df, 0.0f};
                    accumulate_surface_contact_3d_f(vel, R_cf - d_f, n_cf, k_w, c_wall, 0.18f, h, implicit_c, f_acc, k_tri6, fn_acc, f_mode_extra);
                }
            }
            const float pen_top = pz - (z_c - node_radius);
            if (pen_top > 0.0f) {
                const float n_top[3] = {0.0f, 0.0f, -1.0f};
                accumulate_surface_contact_3d_f(vel, pen_top, n_top, k_w, c_wall, 0.18f, h, implicit_c, f_acc, k_tri6, fn_acc, f_mode_extra);
            }
        }
    } else if (ptype < 6.5f) {
        const float L_tap = fmaxf(R_b, 0.10f);
        const float r_out = fmaxf(r_fil, 0.080f);
        const float x_end6 = x_b - L_tap - L_ex;
        lat_signed_out = py - y0;
        if (px <= x_en + funnel && px >= x_end6) {
            float r_loc, dr_dx;
            if (px >= x_b) {
                r_loc = r_in + r_flare; dr_dx = 0.0f;
            } else if (px > x_b - L_tap) {
                const float u = (x_b - px) / L_tap;
                r_loc = r_in + 0.5f * (r_out - r_in) * (1.0f - cosf(3.14159265f * u));
                dr_dx = -0.5f * (r_out - r_in) * (3.14159265f / L_tap) * sinf(3.14159265f * u);
            } else {
                r_loc = r_out; dr_dx = 0.0f;
            }
            const float dy6 = py - y0, dz6 = pz - z_c;
            const float rho6 = sqrtf(dy6 * dy6 + dz6 * dz6 + 1e-18f);
            const float r_eff6 = fmaxf(r_loc - node_radius, 0.005f);
            const float inv_sl = rsqrtf(1.0f + dr_dx * dr_dx);
            const float pen6 = (rho6 - r_eff6) * inv_sl;
            if (pen6 > 0.0f) {
                const float inv_rho6 = 1.0f / fmaxf(rho6, 1e-8f);
                const float n6[3] = {dr_dx * inv_sl, -(dy6 * inv_rho6) * inv_sl, -(dz6 * inv_rho6) * inv_sl};
                accumulate_surface_contact_3d_f(vel, pen6, n6, k_w, c_wall, 0.18f, h, implicit_c, f_acc, k_tri6, fn_acc, f_mode_extra);
            }
        }
    } else if (ptype < 7.5f) {
        const float lx = px - x_b, ly = sgn * (py - y0);
        const float lx_en = x_en - x_b;
        const float L_mid = fmaxf(R_b, 0.50f);
        const float ly_half = 0.5f * L_mid;
        const float hw_core = fmaxf(r_in - node_radius, 0.005f);
        const float hw = hw_core + r_flare;
        const float cx_f = r_in + r_fil, cy_f = r_in + r_fil, R_cf = r_fil + node_radius;
        lat_signed_out = (ly <= ly_half) ? (py - y0) : (py - (y0 + sgn * L_mid));
        bool in_z = false;
        if (ly <= ly_half) {
            if (lx <= lx_en + funnel && lx >= -hw_core - 0.15f && ly >= -hw_core - 0.15f) {
                in_z = true;
                if (-hw_core - lx > 0.0f) { const float n[3] = {1.0f, 0.0f, 0.0f}; accumulate_surface_contact_3d_f(vel, -hw_core - lx, n, k_w, c_wall, 0.18f, h, implicit_c, f_acc, k_tri6, fn_acc, f_mode_extra); }
                if (-hw - ly > 0.0f) { const float n[3] = {0.0f, sgn, 0.0f}; accumulate_surface_contact_3d_f(vel, -hw - ly, n, k_w, c_wall, 0.18f, h, implicit_c, f_acc, k_tri6, fn_acc, f_mode_extra); }
                if (lx > cx_f) {
                    if (ly - hw > 0.0f) { const float n[3] = {0.0f, -sgn, 0.0f}; accumulate_surface_contact_3d_f(vel, ly - hw, n, k_w, c_wall, 0.18f, h, implicit_c, f_acc, k_tri6, fn_acc, f_mode_extra); }
                } else if (ly > cy_f) {
                    if (lx - hw_core > 0.0f) { const float n[3] = {-1.0f, 0.0f, 0.0f}; accumulate_surface_contact_3d_f(vel, lx - hw_core, n, k_w, c_wall, 0.18f, h, implicit_c, f_acc, k_tri6, fn_acc, f_mode_extra); }
                } else if (lx > r_in - node_radius - r_fil && ly > r_in - node_radius - r_fil) {
                    const float dfx = lx - cx_f, dfy = ly - cy_f;
                    const float d_f = sqrtf(dfx * dfx + dfy * dfy + 1e-18f);
                    if (R_cf - d_f > 0.0f) { const float id = 1.0f / fmaxf(d_f, 1e-8f); const float n[3] = {dfx * id, sgn * dfy * id, 0.0f}; accumulate_surface_contact_3d_f(vel, R_cf - d_f, n, k_w, c_wall, 0.18f, h, implicit_c, f_acc, k_tri6, fn_acc, f_mode_extra); }
                }
            }
        } else {
            const float ux = -lx, uy = L_mid - ly;
            if (ux <= L_ex && ux >= -hw_core - 0.15f && uy >= -hw_core - 0.15f) {
                in_z = true;
                if (-hw_core - uy > 0.0f) { const float n[3] = {0.0f, -sgn, 0.0f}; accumulate_surface_contact_3d_f(vel, -hw_core - uy, n, k_w, c_wall, 0.18f, h, implicit_c, f_acc, k_tri6, fn_acc, f_mode_extra); }
                if (-hw_core - ux > 0.0f) { const float n[3] = {-1.0f, 0.0f, 0.0f}; accumulate_surface_contact_3d_f(vel, -hw_core - ux, n, k_w, c_wall, 0.18f, h, implicit_c, f_acc, k_tri6, fn_acc, f_mode_extra); }
                if (uy > cy_f) {
                    if (ux - hw_core > 0.0f) { const float n[3] = {1.0f, 0.0f, 0.0f}; accumulate_surface_contact_3d_f(vel, ux - hw_core, n, k_w, c_wall, 0.18f, h, implicit_c, f_acc, k_tri6, fn_acc, f_mode_extra); }
                } else if (ux > cx_f) {
                    if (uy - hw_core > 0.0f) { const float n[3] = {0.0f, sgn, 0.0f}; accumulate_surface_contact_3d_f(vel, uy - hw_core, n, k_w, c_wall, 0.18f, h, implicit_c, f_acc, k_tri6, fn_acc, f_mode_extra); }
                } else if (ux > r_in - node_radius - r_fil && uy > r_in - node_radius - r_fil) {
                    const float dfu = ux - cx_f, dfv = uy - cy_f;
                    const float d_f = sqrtf(dfu * dfu + dfv * dfv + 1e-18f);
                    if (R_cf - d_f > 0.0f) { const float id = 1.0f / fmaxf(d_f, 1e-8f); const float n[3] = {-dfu * id, -sgn * dfv * id, 0.0f}; accumulate_surface_contact_3d_f(vel, R_cf - d_f, n, k_w, c_wall, 0.18f, h, implicit_c, f_acc, k_tri6, fn_acc, f_mode_extra); }
                }
            }
        }
        if (in_z) {
            const float pen_top = pz - (z_c - node_radius);
            if (pen_top > 0.0f) { const float n[3] = {0.0f, 0.0f, -1.0f}; accumulate_surface_contact_3d_f(vel, pen_top, n, k_w, c_wall, 0.18f, h, implicit_c, f_acc, k_tri6, fn_acc, f_mode_extra); }
        }
    }
}

// ---------------------------------------------------------------------------
// Shared-Memory Structures (Block constants + Warp-private Environment State)
// ---------------------------------------------------------------------------

struct RomConsts {
    float K0_std[6][6];
    float K0_u[6][6];
    float coef_nl[31];
    float bow_coef[6];
    float bow_q_coef[14];
    float t_p0[8][3];
    float t_p1[8][3];
    float q_sr[8][4];
    float mounts[20][3];
    float anchors[4][3];
    float guides[4][3];
    float conn_arm[3];
    float plate_inertia[3];
};
// === ROM_HYPER_SPLICE_MATH_END ===

struct EnvSmem {
    float x[NUM_PLATES][7];
    float v[NUM_PLATES][6];
    float Rp[NUM_PLATES][9];
    float plate_ext[NUM_PLATES][6];
    float plate_Kc[NUM_PLATES][21];
    float seg_S[NUM_SEGS][78];
    float seg_inv_diag[NUM_SEGS][12];
    float seg_rhs[NUM_SEGS][12];

    float servo[NUM_PLATES];
    float target[NUM_PLATES];
    float takeup[NUM_PLATES];
    float sv_vel[NUM_PLATES];
    float yaw[4];
    float tension[20];
    float last_yaw_t[4];

    float spin[NUM_WHEELS];
    float angle[NUM_WHEELS];
    float mem[NUM_WHEELS][3];
    float rplay[NUM_WHEELS];
    float sink[NUM_WHEELS];
    float support[NUM_WHEELS];
    float slip[NUM_WHEELS][2];

    float last_wall[NUM_PLATES];
    float last_lat[NUM_PLATES];
    float strip_wall[NUM_SEGS];
    float strip_minz[NUM_SEGS];

    float env_terrain[5];
    float env_dyn[8];
    float ground_geom[5];
    float pipe_cfg[12];
    float wall_cfg[5];
    float pmass[NUM_PLATES];

    float wheel_mu;
    float mass_scale;
    float yaw_kp;
    float yaw_kd;
    float yaw_tlim;
    float yaw_slim;
    float sv_tlim;
    float sv_slim;
    float beta;
    int seg_fail;
    uint32_t last_wact;
    uint32_t last_wlock;
    uint32_t last_wslide;
    uint32_t last_pwall;
    uint32_t last_bow03;
    uint32_t last_bow4;
    uint32_t bow_dirty;
    float pol_acc[8];
};

__device__ __forceinline__ void load_rom_consts(
    int tid,
    RomConsts& sc,
    const float* __restrict__ K0_std,
    const float* __restrict__ K0_u,
    const float* __restrict__ coef_nl,
    const float* __restrict__ bow_coef,
    const float* __restrict__ bow_q_coef,
    const float* __restrict__ t_p0,
    const float* __restrict__ t_p1,
    const float* __restrict__ q_sr,
    const float* __restrict__ mounts,
    const float* __restrict__ anchors,
    const float* __restrict__ guides,
    const float* __restrict__ conn_arm,
    const float* __restrict__ plate_inertia
) {
    if (tid < 36) {
        sc.K0_std[tid / 6][tid % 6] = K0_std[tid];
        sc.K0_u[tid / 6][tid % 6] = K0_u[tid];
    } else if (tid < 67) {
        sc.coef_nl[tid - 36] = coef_nl[tid - 36];
    } else if (tid < 73) {
        sc.bow_coef[tid - 67] = bow_coef[tid - 67];
    } else if (tid < 97) {
        int idx = tid - 73;
        sc.t_p0[idx / 3][idx % 3] = t_p0[idx];
        sc.t_p1[idx / 3][idx % 3] = t_p1[idx];
    } else if (tid < 128) {
        int idx = tid - 97;  // 0..30
        if (idx < 31) sc.q_sr[idx / 4][idx % 4] = q_sr[idx];
    }
    if (tid == 0) {
        sc.q_sr[7][3] = q_sr[31];
        for (int i = 0; i < 3; ++i) {
            sc.conn_arm[i] = conn_arm[i];
            sc.plate_inertia[i] = plate_inertia[i];
        }
    }
    if (tid < 60) {
        sc.mounts[tid / 3][tid % 3] = mounts[tid];
    }
    if (tid >= 60 && tid < 72) {
        int idx = tid - 60;
        sc.anchors[idx / 3][idx % 3] = anchors[idx];
        sc.guides[idx / 3][idx % 3] = guides[idx];
    }
    if (tid >= 72 && tid < 86) {
        sc.bow_q_coef[tid - 72] = bow_q_coef[tid - 72];
    }
}

// ---------------------------------------------------------------------------
// Universal 1-Strip Nonlinear Energy Gradient (exact mirror of steel_rom.py)
// ---------------------------------------------------------------------------

// === ROM_HYPER_SPLICE_NLGRAD_START ===
__device__ __forceinline__ void eval_1strip_nl_grad_f(
    float xa, float yr, float zl, float tx, float by, float bz,
    const float coef[31],
    float out_g[6]
) {
    // Accumulate d(dU_nl)/du directly in registers (31 terms, zero arrays!)
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f;

    float xa2 = xa * xa, xa3 = xa2 * xa;
    float yr2 = yr * yr, yr3 = yr2 * yr;
    float bz2 = bz * bz, bz3 = bz2 * bz;

    // Degree 3 in-plane (i=0..3, j=0..3-i, k=3-i-j) -> indices 0..9
    // i=0: (0,0,3), (0,1,2), (0,2,1), (0,3,0)
    g5 += coef[0] * 3.0f * bz2;
    g1 += coef[1] * bz2;               g5 += coef[1] * 2.0f * yr * bz;
    g1 += coef[2] * 2.0f * yr * bz;    g5 += coef[2] * yr2;
    g1 += coef[3] * 3.0f * yr2;
    // i=1: (1,0,2), (1,1,1), (1,2,0)
    g0 += coef[4] * bz2;               g5 += coef[4] * 2.0f * xa * bz;
    g0 += coef[5] * yr * bz;           g1 += coef[5] * xa * bz;          g5 += coef[5] * xa * yr;
    g0 += coef[6] * yr2;               g1 += coef[6] * 2.0f * xa * yr;
    // i=2: (2,0,1), (2,1,0)
    g0 += coef[7] * 2.0f * xa * bz;    g5 += coef[7] * xa2;
    g0 += coef[8] * 2.0f * xa * yr;    g1 += coef[8] * xa2;
    // i=3: (3,0,0)
    g0 += coef[9] * 3.0f * xa2;

    // Degree 4 in-plane (i=0..4, j=0..4-i, k=4-i-j) -> indices 10..24
    // i=0: (0,0,4), (0,1,3), (0,2,2), (0,3,1), (0,4,0)
    g5 += coef[10] * 4.0f * bz3;
    g1 += coef[11] * bz3;                    g5 += coef[11] * 3.0f * yr * bz2;
    g1 += coef[12] * 2.0f * yr * bz2;        g5 += coef[12] * 2.0f * yr2 * bz;
    g1 += coef[13] * 3.0f * yr2 * bz;        g5 += coef[13] * yr3;
    g1 += coef[14] * 4.0f * yr3;
    // i=1: (1,0,3), (1,1,2), (1,2,1), (1,3,0)
    g0 += coef[15] * bz3;                    g5 += coef[15] * 3.0f * xa * bz2;
    g0 += coef[16] * yr * bz2;               g1 += coef[16] * xa * bz2;         g5 += coef[16] * 2.0f * xa * yr * bz;
    g0 += coef[17] * yr2 * bz;               g1 += coef[17] * 2.0f * xa * yr * bz; g5 += coef[17] * xa * yr2;
    g0 += coef[18] * yr3;                    g1 += coef[18] * 3.0f * xa * yr2;
    // i=2: (2,0,2), (2,1,1), (2,2,0)
    g0 += coef[19] * 2.0f * xa * bz2;        g5 += coef[19] * 2.0f * xa2 * bz;
    g0 += coef[20] * 2.0f * xa * yr * bz;    g1 += coef[20] * xa2 * bz;         g5 += coef[20] * xa2 * yr;
    g0 += coef[21] * 2.0f * xa * yr2;        g1 += coef[21] * 2.0f * xa2 * yr;
    // i=3: (3,0,1), (3,1,0)
    g0 += coef[22] * 3.0f * xa2 * bz;        g5 += coef[22] * xa3;
    g0 += coef[23] * 3.0f * xa2 * yr;        g1 += coef[23] * xa3;
    // i=4: (4,0,0)
    g0 += coef[24] * 4.0f * xa3;

    // Out-of-plane quadratic * xa -> indices 25..30: (0.5*zl^2, zl*tx, zl*by, 0.5*tx^2, tx*by, 0.5*by^2) * xa
    g0 += coef[25] * 0.5f * zl * zl;  g2 += coef[25] * zl * xa;
    g0 += coef[26] * zl * tx;         g2 += coef[26] * tx * xa;  g3 += coef[26] * zl * xa;
    g0 += coef[27] * zl * by;         g2 += coef[27] * by * xa;  g4 += coef[27] * zl * xa;
    g0 += coef[28] * 0.5f * tx * tx;  g3 += coef[28] * tx * xa;
    g0 += coef[29] * tx * by;         g3 += coef[29] * by * xa;  g4 += coef[29] * tx * xa;
    g0 += coef[30] * 0.5f * by * by;  g4 += coef[30] * by * xa;

    out_g[0] = g0; out_g[1] = g1; out_g[2] = g2;
    out_g[3] = g3; out_g[4] = g4; out_g[5] = g5;
}
// === ROM_HYPER_SPLICE_NLGRAD_END ===

// ---------------------------------------------------------------------------
// Sub-warp 8-Strip ROM + Analytic Bow Contact Assembly for Segment `s`
// Executed by an 8-lane sub-warp (sublane k = 0..7 -> strip k of segment s).
// ---------------------------------------------------------------------------

__device__ __forceinline__ void assemble_segment_strips_subwarp(
    EnvSmem& env,
    const RomConsts& sc,
    int s,
    int k,
    unsigned shfl_mask,
    int rebuild_tangent,
    float h,
    float L_rest,
    int ground_contact,
    int strip_node_contact,
    bool& out_bow_mid_hit
) {
    out_bow_mid_hit = false;
    const int p0_i = 2 * s;
    const int p1_i = 2 * s + 1;
    const float* x0 = env.x[p0_i];
    const float* x1 = env.x[p1_i];
    const float* v0 = env.v[p0_i];
    const float* v1 = env.v[p1_i];
    const float* R0 = env.Rp[p0_i];
    const float* R1 = env.Rp[p1_i];

    // 1. Exact strip-k clamp poses & midpoint arch frame
    float P0k[3], P1k[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        P0k[i] = x0[i] + R0[i * 3 + 0] * sc.t_p0[k][0] + R0[i * 3 + 1] * sc.t_p0[k][1] + R0[i * 3 + 2] * sc.t_p0[k][2];
        P1k[i] = x1[i] + R1[i * 3 + 0] * sc.t_p1[k][0] + R1[i * 3 + 1] * sc.t_p1[k][1] + R1[i * 3 + 2] * sc.t_p1[k][2];
    }
    float Q0k[4], Q1k[4], Q0c[4], Qrel[4], wk[3];
    qmulf(x0 + 3, sc.q_sr[k], Q0k);
    qmulf(x1 + 3, sc.q_sr[k], Q1k);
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
    eval_1strip_nl_grad_f(xa_c, yr_c, zl_c, tx_c, by_c, bz_c, sc.coef_nl, g_nl);

    float y_loc[6];
    #pragma unroll
    for (int r = 0; r < 6; ++r) {
        float acc = g_nl[r];
        #pragma unroll
        for (int c = 0; c < 6; ++c) acc += sc.K0_u[r][c] * u6[c];
        y_loc[r] = acc;
    }
    float f_loc[3] = {y_loc[0], -y_loc[1], -y_loc[2]};
    float m_loc[3] = {-y_loc[3], -y_loc[4], -y_loc[5]};

    float Fw[3], Mw[3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        Fw[i] = Rmid[i * 3 + 0] * f_loc[0] + Rmid[i * 3 + 1] * f_loc[1] + Rmid[i * 3 + 2] * f_loc[2];
        Mw[i] = Rmid[i * 3 + 0] * m_loc[0] + Rmid[i * 3 + 1] * m_loc[1] + Rmid[i * 3 + 2] * m_loc[2];
    }

    float r0[3] = {Pmid[0] - x0[0], Pmid[1] - x0[1], Pmid[2] - x0[2]};
    float r1[3] = {Pmid[0] - x1[0], Pmid[1] - x1[1], Pmid[2] - x1[2]};
    float cr0[3], cr1[3];
    cross3f(r0, Fw, cr0);
    cross3f(r1, Fw, cr1);

    float rhs_k[12];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        rhs_k[0 + i] = -h * Fw[i];
        rhs_k[3 + i] = -h * (Mw[i] + cr0[i]);
        rhs_k[6 + i] = +h * Fw[i];
        rhs_k[9 + i] = +h * (Mw[i] + cr1[i]);
    }

    // 2. Analytic 3-point strip-bow ground & 8-type pipe contact (nodes 4, 8, 12 -> 120 arch points, MAE ~ 0.11 mm).
    //    Non-unrolled loop keeps register pressure & spills untouched while capturing sharp 90-deg L-duct shoulder
    //    contact (w0=0.75/0.25) and tight-pipe multi-point load sharing (k_mid=0.34, k_q=0.22 matching E=16 FEM sw).
    float bow_k_c[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float bow_fn_pipe = 0.0f;
    float bow_minz = 1.0f;
    float r0b[3] = {0.0f, 0.0f, 0.0f}, r1b[3] = {0.0f, 0.0f, 0.0f};
    const bool has_pipe = (env.pipe_cfg[0] > 0.5f) && (env.pipe_cfg[10] > 0.0f);
    if (strip_node_contact || has_pipe) {
        const float xa2 = xa_c * xa_c;
        const float xa3 = xa2 * xa_c;
        const float bz2 = bz_c * bz_c;
        const float bow_y_mid = sc.bow_coef[0] + sc.bow_coef[1] * xa_c + sc.bow_coef[2] * xa2
                              + sc.bow_coef[3] * xa3 + sc.bow_coef[4] * yr_c + sc.bow_coef[5] * bz2;
        const float qx = sc.bow_q_coef[0] + sc.bow_q_coef[1] * xa_c + sc.bow_q_coef[2] * xa2 + sc.bow_q_coef[3] * bz2;
        const float qy_avg = sc.bow_q_coef[4] + sc.bow_q_coef[5] * xa_c + sc.bow_q_coef[6] * xa2
                           + sc.bow_q_coef[7] * xa3 + sc.bow_q_coef[8] * yr_c + sc.bow_q_coef[9] * bz2;
        const float qy_diff = sc.bow_q_coef[10] * yr_c + sc.bow_q_coef[11] * bz_c
                            + sc.bow_q_coef[12] * (xa_c * yr_c) + sc.bow_q_coef[13] * (xa_c * bz_c);
        const float* gg = env.ground_geom;

        #pragma unroll 1
        for (int bp = 0; bp < 3; ++bp) {
            const float lx = (bp == 0) ? (-qx) : ((bp == 2) ? qx : 0.0f);
            const float ly = (bp == 1) ? bow_y_mid : ((bp == 0) ? (qy_avg - qy_diff) : (qy_avg + qy_diff));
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
                r0b[0] = r0p[0]; r0b[1] = r0p[1]; r0b[2] = r0p[2];
                r1b[0] = r1p[0]; r1b[1] = r1p[1]; r1b[2] = r1p[2];
            }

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
            float up_g[3]; unit3f(up_raw, up_g);
            float clr_bp = (p_bp[2] - z_g) * up_g[2];
            bow_minz = fminf(bow_minz, clr_bp);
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
                const int imp_bp = (bp == 1) ? (rebuild_tangent ? 1 : 2) : 0;
                float* k_dst = (bp == 1) ? bow_k_c : k_dummy;
                float fn_g = 0.0f;
                if (need_g) {
                    const float kg = (bp == 1) ? 1600.0f : 1000.0f;
                    const float cg = (bp == 1) ? 6.0f : 3.5f;
                    accumulate_surface_contact_3d_f(v_bp, 0.002f - clr_bp, up_g, kg, cg, 0.35f, h, imp_bp, f_bp, k_dst, fn_g);
                }
                float fn_pipe_bp = 0.0f;
                if (has_pipe) {
                    float lat_unused = 0.0f;
                    const float k_sc = (bp == 1) ? 0.34f : 0.22f;
                    const float c_w = (bp == 1) ? 6.8f : 4.4f;
                    eval_pipe_contact_f(p_bp, v_bp, env.pipe_cfg, 0.002f, h, imp_bp, k_sc, c_w, f_bp, k_dst, fn_pipe_bp, lat_unused);
                    bow_fn_pipe += fn_pipe_bp;
                }
                if (bp == 1 && (fn_g > 0.0f || fn_pipe_bp > 0.0f)) out_bow_mid_hit = true;
                if (f_bp[0] != 0.0f || f_bp[1] != 0.0f || f_bp[2] != 0.0f) {
                    float t0p[3], t1p[3];
                    cross3f(r0p, f_bp, t0p);
                    cross3f(r1p, f_bp, t1p);
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        rhs_k[0 + i] += w0 * h * f_bp[i];
                        rhs_k[3 + i] += w0 * h * t0p[i];
                        rhs_k[6 + i] += w1 * h * f_bp[i];
                        rhs_k[9 + i] += w1 * h * t1p[i];
                    }
                }
            }
        }
    }

    // 3. Fast path when reusing cached SMEM Cholesky factor L (triggered ONLY when all 20 wheels keep identical
    //    contact/ratchet/slip mode!): evaluate exact Rayleigh+elastic damping -(h+beta)*Rmid*K0_std*Rmid^T*dv_rel.
    if (!rebuild_tangent) {
        float w0r[3], w1r[3];
        cross3f(v0 + 3, r0, w0r);
        cross3f(v1 + 3, r1, w1r);
        float dv_lin[3] = {
            (v1[0] + w1r[0]) - (v0[0] + w0r[0]),
            (v1[1] + w1r[1]) - (v0[1] + w0r[1]),
            (v1[2] + w1r[2]) - (v0[2] + w0r[2])
        };
        float dv_ang[3] = {v1[3] - v0[3], v1[4] - v0[4], v1[5] - v0[5]};
        float dv_loc[6];
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            dv_loc[i] = Rmid[0 * 3 + i] * dv_lin[0] + Rmid[1 * 3 + i] * dv_lin[1] + Rmid[2 * 3 + i] * dv_lin[2];
            dv_loc[3 + i] = Rmid[0 * 3 + i] * dv_ang[0] + Rmid[1 * 3 + i] * dv_ang[1] + Rmid[2 * 3 + i] * dv_ang[2];
        }
        const float damp_sc = -(h + env.beta);
        float fd_loc[6];
        #pragma unroll
        for (int r = 0; r < 6; ++r) {
            float acc = 0.0f;
            #pragma unroll
            for (int c = 0; c < 6; ++c) acc += sc.K0_std[r][c] * dv_loc[c];
            fd_loc[r] = damp_sc * acc;
        }
        float Fdw[3], Mdw[3];
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            Fdw[i] = Rmid[i * 3 + 0] * fd_loc[0] + Rmid[i * 3 + 1] * fd_loc[1] + Rmid[i * 3 + 2] * fd_loc[2];
            Mdw[i] = Rmid[i * 3 + 0] * fd_loc[3] + Rmid[i * 3 + 1] * fd_loc[4] + Rmid[i * 3 + 2] * fd_loc[5];
        }
        float cd0[3], cd1[3];
        cross3f(r0, Fdw, cd0);
        cross3f(r1, Fdw, cd1);
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            rhs_k[0 + i] -= h * Fdw[i];
            rhs_k[3 + i] -= h * (Mdw[i] + cd0[i]);
            rhs_k[6 + i] += h * Fdw[i];
            rhs_k[9 + i] += h * (Mdw[i] + cd1[i]);
        }
    }

    // Reduce 12 RHS floats + strip wall sum + strip min_z across the 8 strip lanes
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        float rs = subwarp_sum8_f(shfl_mask, rhs_k[i]);
        if (k == 0) env.seg_rhs[s][i] = rs;
    }
    if (strip_node_contact || has_pipe) {
        float ws = subwarp_sum8_f(shfl_mask, bow_fn_pipe);
        float mz = subwarp_min8_f(shfl_mask, bow_minz);
        if (k == 0) {
            env.strip_wall[s] = ws;
            env.strip_minz[s] = mz;
        }
    } else if (k == 0) {
        env.strip_wall[s] = 0.0f;
        env.strip_minz[s] = 1.0f;
    }

    if (!rebuild_tangent) return;

    // 4. Rotate exact SPD K0_std into world frame: Kw = h*(h+beta) * R6 @ K0_std @ R6^T
    //    Reuse a single T[3][3] temporary to keep peak register pressure ultra-low (zero spills!).
    const float k_sc = h * (h + env.beta);
    float Kw00[3][3], Kw01[3][3], Kw11[3][3];
    {
        float T[3][3];
        // Block (0,0)
        #pragma unroll
        for (int i = 0; i < 3; ++i)
            #pragma unroll
            for (int j = 0; j < 3; ++j)
                T[i][j] = k_sc * (Rmid[i * 3 + 0] * sc.K0_std[0][j] + Rmid[i * 3 + 1] * sc.K0_std[1][j] + Rmid[i * 3 + 2] * sc.K0_std[2][j]);
        #pragma unroll
        for (int i = 0; i < 3; ++i)
            #pragma unroll
            for (int j = 0; j < 3; ++j)
                Kw00[i][j] = T[i][0] * Rmid[j * 3 + 0] + T[i][1] * Rmid[j * 3 + 1] + T[i][2] * Rmid[j * 3 + 2];
        // Block (0,1)
        #pragma unroll
        for (int i = 0; i < 3; ++i)
            #pragma unroll
            for (int j = 0; j < 3; ++j)
                T[i][j] = k_sc * (Rmid[i * 3 + 0] * sc.K0_std[0][3 + j] + Rmid[i * 3 + 1] * sc.K0_std[1][3 + j] + Rmid[i * 3 + 2] * sc.K0_std[2][3 + j]);
        #pragma unroll
        for (int i = 0; i < 3; ++i)
            #pragma unroll
            for (int j = 0; j < 3; ++j)
                Kw01[i][j] = T[i][0] * Rmid[j * 3 + 0] + T[i][1] * Rmid[j * 3 + 1] + T[i][2] * Rmid[j * 3 + 2];
        // Block (1,1)
        #pragma unroll
        for (int i = 0; i < 3; ++i)
            #pragma unroll
            for (int j = 0; j < 3; ++j)
                T[i][j] = k_sc * (Rmid[i * 3 + 0] * sc.K0_std[3][3 + j] + Rmid[i * 3 + 1] * sc.K0_std[4][3 + j] + Rmid[i * 3 + 2] * sc.K0_std[5][3 + j]);
        #pragma unroll
        for (int i = 0; i < 3; ++i)
            #pragma unroll
            for (int j = 0; j < 3; ++j)
                Kw11[i][j] = T[i][0] * Rmid[j * 3 + 0] + T[i][1] * Rmid[j * 3 + 1] + T[i][2] * Rmid[j * 3 + 2];
    }

    float B0[3][3], D0[3][3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        float cr_a[3], cr_b[3];
        cross3f(r0, Kw00[i], cr_a);
        float row_b[3] = {Kw01[0][i], Kw01[1][i], Kw01[2][i]};
        cross3f(r0, row_b, cr_b);
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            B0[i][c] = Kw01[i][c] + cr_a[c];
            D0[i][c] = Kw11[i][c] + cr_b[c];
        }
    }

    // Fast skip for 95%+ of strips with zero bow contact stiffness (exact identical math!)
    const bool has_bow_k = (bow_k_c[0] + bow_k_c[2] + bow_k_c[5]) > 0.0f;
    float K_bow_full[3][3];
    if (has_bow_k) {
        K_bow_full[0][0] = bow_k_c[0]; K_bow_full[0][1] = bow_k_c[1]; K_bow_full[0][2] = bow_k_c[3];
        K_bow_full[1][0] = bow_k_c[1]; K_bow_full[1][1] = bow_k_c[2]; K_bow_full[1][2] = bow_k_c[4];
        K_bow_full[2][0] = bow_k_c[3]; K_bow_full[2][1] = bow_k_c[4]; K_bow_full[2][2] = bow_k_c[5];
    }

    // Stream-reduce block (0,0) = G0^T (Kw G0) (+ optional bow contact)
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        int roff = (r * (r + 1)) >> 1;
        #pragma unroll
        for (int c = 0; c <= r; ++c) {
            float val = Kw00[r][c] + (has_bow_k ? (0.25f * K_bow_full[r][c]) : 0.0f);
            float v = subwarp_sum8_f(shfl_mask, val);
            if (k == 0) env.seg_S[s][roff + c] = v;
        }
    }
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        int row = 3 + r;
        int roff = (row * (row + 1)) >> 1;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float val = B0[c][r];
            if (has_bow_k) {
                float col_kb[3] = {K_bow_full[0][c], K_bow_full[1][c], K_bow_full[2][c]};
                float cr_kb[3]; cross3f(r0b, col_kb, cr_kb);
                val += 0.25f * cr_kb[r];
            }
            float v = subwarp_sum8_f(shfl_mask, val);
            if (k == 0) env.seg_S[s][roff + c] = v;
        }
        #pragma unroll
        for (int c = 0; c <= r; ++c) {
            float col_b[3] = {B0[0][c], B0[1][c], B0[2][c]};
            float cr_s[3]; cross3f(r0, col_b, cr_s);
            float val = D0[r][c] + cr_s[r];
            if (has_bow_k) {
                float er[3] = {r == 0 ? 1.0f : 0.0f, r == 1 ? 1.0f : 0.0f, r == 2 ? 1.0f : 0.0f};
                float ec[3] = {c == 0 ? 1.0f : 0.0f, c == 1 ? 1.0f : 0.0f, c == 2 ? 1.0f : 0.0f};
                float xr[3], xc[3]; cross3f(r0b, er, xr); cross3f(r0b, ec, xc);
                float kxc[3] = {dot3f(K_bow_full[0], xc), dot3f(K_bow_full[1], xc), dot3f(K_bow_full[2], xc)};
                val += 0.25f * dot3f(xr, kxc);
            }
            float v = subwarp_sum8_f(shfl_mask, val);
            if (k == 0) env.seg_S[s][roff + 3 + c] = v;
        }
    }

    // Build B1 only (D1 overwrites D0 after block (1,0) finishes -> saves 9 registers!)
    float B1[3][3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        float cr_a[3];
        cross3f(r1, Kw00[i], cr_a);
        #pragma unroll
        for (int c = 0; c < 3; ++c) B1[i][c] = Kw01[i][c] + cr_a[c];
    }

    // Stream-reduce block (1,0) = -G1^T (Kw G0) (+ optional bow cross)
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        int row = 6 + r;
        int roff = (row * (row + 1)) >> 1;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float val = -Kw00[r][c] + (has_bow_k ? (0.25f * K_bow_full[r][c]) : 0.0f);
            float v = subwarp_sum8_f(shfl_mask, val);
            if (k == 0) env.seg_S[s][roff + c] = v;
        }
        float cr_b0[3] = {0.0f, 0.0f, 0.0f};
        if (has_bow_k) cross3f(r0b, K_bow_full[r], cr_b0);
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float val = -B0[r][c] + 0.25f * cr_b0[c];
            float v = subwarp_sum8_f(shfl_mask, val);
            if (k == 0) env.seg_S[s][roff + 3 + c] = v;
        }
    }
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        int row = 9 + r;
        int roff = (row * (row + 1)) >> 1;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float val = -B1[c][r];
            if (has_bow_k) {
                float col_kb[3] = {K_bow_full[0][c], K_bow_full[1][c], K_bow_full[2][c]};
                float cr_kb[3]; cross3f(r1b, col_kb, cr_kb);
                val += 0.25f * cr_kb[r];
            }
            float v = subwarp_sum8_f(shfl_mask, val);
            if (k == 0) env.seg_S[s][roff + c] = v;
        }
        float xr1[3] = {0.0f, 0.0f, 0.0f};
        if (has_bow_k) {
            float er[3] = {r == 0 ? 1.0f : 0.0f, r == 1 ? 1.0f : 0.0f, r == 2 ? 1.0f : 0.0f};
            cross3f(r1b, er, xr1);
        }
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float col_b0[3] = {B0[0][c], B0[1][c], B0[2][c]};
            float cr_s[3]; cross3f(r1, col_b0, cr_s);
            float val = -(D0[r][c] + cr_s[r]);
            if (has_bow_k) {
                float ec[3] = {c == 0 ? 1.0f : 0.0f, c == 1 ? 1.0f : 0.0f, c == 2 ? 1.0f : 0.0f};
                float xc0[3]; cross3f(r0b, ec, xc0);
                float kxc[3] = {dot3f(K_bow_full[0], xc0), dot3f(K_bow_full[1], xc0), dot3f(K_bow_full[2], xc0)};
                val += 0.25f * dot3f(xr1, kxc);
            }
            float v = subwarp_sum8_f(shfl_mask, val);
            if (k == 0) env.seg_S[s][roff + 3 + c] = v;
        }
    }

    // Overwrite D0 in-place with D1 = Kw11 + r1 x Kw01^T (B0/D0 are now dead!)
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        float row_b[3] = {Kw01[0][i], Kw01[1][i], Kw01[2][i]};
        float cr_b[3]; cross3f(r1, row_b, cr_b);
        #pragma unroll
        for (int c = 0; c < 3; ++c) D0[i][c] = Kw11[i][c] + cr_b[c];
    }

    // Stream-reduce block (1,1) = G1^T (Kw G1) (+ optional bow contact)
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        int row = 6 + r;
        int roff = (row * (row + 1)) >> 1;
        #pragma unroll
        for (int c = 0; c <= r; ++c) {
            float val = Kw00[r][c] + (has_bow_k ? (0.25f * K_bow_full[r][c]) : 0.0f);
            float v = subwarp_sum8_f(shfl_mask, val);
            if (k == 0) env.seg_S[s][roff + 6 + c] = v;
        }
    }
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        int row = 9 + r;
        int roff = (row * (row + 1)) >> 1;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float val = B1[c][r];
            if (has_bow_k) {
                float col_kb[3] = {K_bow_full[0][c], K_bow_full[1][c], K_bow_full[2][c]};
                float cr_kb[3]; cross3f(r1b, col_kb, cr_kb);
                val += 0.25f * cr_kb[r];
            }
            float v = subwarp_sum8_f(shfl_mask, val);
            if (k == 0) env.seg_S[s][roff + 6 + c] = v;
        }
        float xr1[3] = {0.0f, 0.0f, 0.0f};
        if (has_bow_k) {
            float er[3] = {r == 0 ? 1.0f : 0.0f, r == 1 ? 1.0f : 0.0f, r == 2 ? 1.0f : 0.0f};
            cross3f(r1b, er, xr1);
        }
        #pragma unroll
        for (int c = 0; c <= r; ++c) {
            float col_b1[3] = {B1[0][c], B1[1][c], B1[2][c]};
            float cr_s[3]; cross3f(r1, col_b1, cr_s);
            float val = D0[r][c] + cr_s[r];
            if (has_bow_k) {
                float ec[3] = {c == 0 ? 1.0f : 0.0f, c == 1 ? 1.0f : 0.0f, c == 2 ? 1.0f : 0.0f};
                float xc1[3]; cross3f(r1b, ec, xc1);
                float kxc[3] = {dot3f(K_bow_full[0], xc1), dot3f(K_bow_full[1], xc1), dot3f(K_bow_full[2], xc1)};
                val += 0.25f * dot3f(xr1, kxc);
            }
            float v = subwarp_sum8_f(shfl_mask, val);
            if (k == 0) env.seg_S[s][roff + 9 + c] = v;
        }
    }
}

// ---------------------------------------------------------------------------
// Single Physics Substep Inside Warp-Private Shared Memory (ZERO HBM Traffic!)
// ---------------------------------------------------------------------------

__device__ __forceinline__ void rom_substep_warp(
    int lane,
    EnvSmem& env,
    const RomConsts& sc,
    int rebuild_tangent,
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
    float L_rest
) {
    // Phase 1a (lanes 0..9): rotation matrices, clear plate loads, update 10 tendon servos
    if (lane < NUM_PLATES) {
        const int p = lane;
        qmatf(env.x[p] + 3, env.Rp[p]);
        #pragma unroll
        for (int c = 0; c < 6; ++c) env.plate_ext[p][c] = 0.0f;

        float cap_mt = fminf(fmaxf(env.env_dyn[3], 0.0f), 0.6f);
        float sv_db = fmaxf(env.env_dyn[6], 0.0f);
        float sv = env.servo[p];
        float chord = fmaxf(sqrtf(guide_d * guide_d + horn_r * horn_r - 2.0f * guide_d * horn_r * cosf(sv)), 1e-7f);
        float lever;
        if (crank_mode) {
            lever = fminf(horn_r * guide_d * fabsf(sinf(sv)) / chord, horn_r);
        } else {
            float alpha = acosf(fminf(horn_r / fmaxf(guide_d, 1e-7f), 1.0f));
            lever = (sv <= alpha) ? (horn_r * guide_d * fabsf(sinf(sv)) / chord) : horn_r;
        }
        int seg = p >> 1;
        int pair = p & 1;
        float tsum = env.tension[seg * 4 + 2 * pair] + env.tension[seg * 4 + 2 * pair + 1];
        float load = tsum * lever * expf(cap_mt);
        float raw_err = env.target[p] - sv;
        float sgn_e = (raw_err > 0.0f) ? 1.0f : ((raw_err < 0.0f) ? -1.0f : 0.0f);
        float eff_err = sgn_e * fmaxf(fabsf(raw_err) - sv_db, 0.0f);
        float max_inc = env.sv_slim * h;
        float inc = fminf(fmaxf(eff_err, -max_inc), max_inc);
        if (inc > 0.0f) {
            float sc_l = fminf(fmaxf(1.0f - load / env.sv_tlim, 0.0f), 1.0f);
            inc *= sc_l;
        }
        env.sv_vel[p] = inc / h;
        sv += inc;
        env.servo[p] = sv;
        chord = sqrtf(fmaxf(guide_d * guide_d + horn_r * horn_r - 2.0f * guide_d * horn_r * cosf(sv), 1e-12f));
        float takeup_off = guide_d - horn_r;
        if (crank_mode) {
            env.takeup[p] = chord - takeup_off;
        } else {
            float alpha = acosf(fminf(horn_r / fmaxf(guide_d, 1e-7f), 1.0f));
            float tbase = sqrtf(fmaxf(guide_d * guide_d - horn_r * horn_r, 0.0f));
            env.takeup[p] = ((sv <= alpha) ? chord : (tbase + horn_r * (sv - alpha))) - takeup_off;
        }
    }
    __syncwarp();

    // Phase 1b (lanes 0..4): 5 segment tendons + stop gap (disjoint plate pairs 2*s, 2*s+1 -> zero atomics!)
    if (lane < NUM_SEGS) {
        const int seg = lane;
        const int pa = 2 * seg, pb = 2 * seg + 1;
        const float* xa = env.x[pa]; const float* xbp = env.x[pb];
        const float* va = env.v[pa]; const float* vbp = env.v[pb];
        float fa[6] = {0.0f}, fbp[6] = {0.0f};
        float env_slack = env.env_dyn[4];
        float cap_mt = fminf(fmaxf(env.env_dyn[3], 0.0f), 0.6f);
        float c_eff = c_ten + 12.0f * cap_mt;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float ar[3], br[3];
            qrotf(xa + 3, sc.anchors[k], ar);
            qrotf(xbp + 3, sc.guides[k], br);
            float delta[3] = {xbp[0] + br[0] - xa[0] - ar[0], xbp[1] + br[1] - xa[1] - ar[1], xbp[2] + br[2] - xa[2] - ar[2]};
            float len = norm3f(delta);
            float inv_l = 1.0f / fmaxf(len, 1e-8f);
            float dir[3] = {delta[0] * inv_l, delta[1] * inv_l, delta[2] * inv_l};
            float cra[3], crb[3];
            cross3f(va + 3, ar, cra);
            cross3f(vbp + 3, br, crb);
            float dv[3] = {(vbp[0] + crb[0]) - (va[0] + cra[0]), (vbp[1] + crb[1]) - (va[1] + cra[1]), (vbp[2] + crb[2]) - (va[2] + cra[2])};
            float rest = (0.101f + env_slack) - env.takeup[2 * seg + (k >> 1)];
            float ext = len - rest;
            float ten = 0.0f;
            if (ext >= 0.0f) {
                ten = fmaxf(k_ten * ext + c_eff * dot3f(dv, dir), 0.0f);
                if (cap_mt > 0.0f) {
                    float sv_v = env.sv_vel[2 * seg + (k >> 1)];
                    float pull_f = (sv_v > 0.0f) ? tanhf(sv_v / 0.35f) : 0.0f;
                    ten *= expf(-cap_mt * pull_f);
                }
            }
            env.tension[seg * 4 + k] = ten;
            float frc[3] = {ten * dir[0], ten * dir[1], ten * dir[2]};
            float ta[3], tb[3];
            cross3f(ar, frc, ta);
            cross3f(br, frc, tb);
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                fa[c] += frc[c]; fbp[c] -= frc[c];
                fa[3 + c] += ta[c]; fbp[3 + c] -= tb[c];
            }
        }
        float sep[3] = {xbp[0] - xa[0], xbp[1] - xa[1], xbp[2] - xa[2]};
        const float* Rpa = env.Rp[pa];
        float axis[3] = {-Rpa[0], -Rpa[3], -Rpa[6]};
        float gap = dot3f(sep, axis);
        if (gap < stop_gap) {
            float mag = 50000.0f * (stop_gap - gap);
            float push[3] = {mag * axis[0], mag * axis[1], mag * axis[2]};
            float tp[3]; cross3f(sep, push, tp);
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                fbp[c] += push[c]; fa[c] -= push[c]; fa[3 + c] -= tp[c];
            }
        }
        #pragma unroll
        for (int c = 0; c < 6; ++c) {
            env.plate_ext[pa][c] += fa[c];
            env.plate_ext[pb][c] += fbp[c];
        }
    }
    __syncwarp();

    // Phase 1c (lanes 0..3): 4 inter-segment yaw joints & connectors (disjoint plates 1-2, 3-4, 5-6, 7-8!)
    if (lane < 4) {
        const int j = lane;
        const int pa = 2 * j + 1, pb = 2 * j + 2;
        const float* xa = env.x[pa]; const float* xbp = env.x[pb];
        const float* va = env.v[pa]; const float* vbp = env.v[pb];
        const float* Rpa = env.Rp[pa]; const float* Rpb = env.Rp[pb];

        float arm[3]; qrotf(xa + 3, sc.conn_arm, arm);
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

        float yaw_sf = fmaxf(env.env_dyn[5], 0.0f);
        float raw_yt = env.yaw_kp * (env.yaw[j] - yaw_cur) - env.yaw_kd * rate;
        float sgn_yt = (raw_yt > 0.0f) ? 1.0f : ((raw_yt < 0.0f) ? -1.0f : 0.0f);
        float yt = fminf(fmaxf(sgn_yt * fmaxf(fabsf(raw_yt) - yaw_sf, 0.0f), -env.yaw_tlim), env.yaw_tlim);
        if (env.yaw_slim > 0.0f && yt * rate > 0.0f) {
            float cap = env.yaw_tlim * fminf(fmaxf(1.0f - fabsf(rate) / env.yaw_slim, 0.0f), 1.0f);
            yt = fminf(fmaxf(yt, -cap), cap);
        }
        env.last_yaw_t[j] = yt;

        float align_c[3]; cross3f(axis_b, axis, align_c);
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            float tq = yt * axis[c] + 20.0f * align_c[c] - 0.1f * (omega[c] - axis[c] * rate);
            env.plate_ext[pb][c] += frc[c];
            env.plate_ext[pa][c] -= frc[c];
            env.plate_ext[pb][3 + c] += tq;
            env.plate_ext[pa][3 + c] -= tf[c] + tq;
        }
    }
    __syncwarp();

    // Phase 1d (lanes 0..19): ALL 20 WHEELS ARPC + Option-1 Needle Clutch in parallel.
    // Adaptive event-triggered tangent reuse: rebuild Cholesky immediately whenever ANY wheel changes
    // contact/ratchet/sliding mode (3-cycle warp ballot!), eliminating K_tan phantom-brake drift at ~250x speed!
    int do_rebuild = rebuild_tangent;
    {
        float w_fp[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float kc_j0[6], kc_j1[6], kc_j2[6];
        float kc_w0 = 0.0f, kc_w1 = 0.0f, kc_w2 = 0.0f, kc_piv = 0.0f;
        float w_s0 = 0.0f, w_s1 = 0.0f, w_s2 = 0.0f, w_spiv = 0.0f, w_k2 = 0.0f;
        bool w_active = false, w_free_r = false, w_sliding = false;
        if (lane < NUM_WHEELS) {
            const int wid = lane;
            const int p = wid >> 1;
            const float wrad = 0.018f;
            const float winertia = 0.5f * wheel_mass_kg * wrad * wrad;
            const float wstiff = 2000.0f, wdamp = 8.0f, wvisc = 2e-6f;
            const float wgain = wstiff * h + wdamp;
            const float inv_dt_I = winertia / h;
            const float denom_coup = inv_dt_I + wrad * wrad * wgain + wvisc;
            const float denom_sat = inv_dt_I + wvisc;
            const float coast_decay = fmaxf(0.0f, 1.0f - h * wvisc / winertia);

            const float mu = env.wheel_mu;
            const float env_roll = env.env_terrain[0];
            const float env_hc_k = env.env_terrain[1];
            const float env_unload_r = env.env_terrain[2];
            const float env_rut_lat_k = env.env_terrain[3];
            const float env_mu_lat_r = env.env_terrain[4];
            const float env_backlash = env.env_dyn[0];
            const float env_static_mu_r = env.env_dyn[1];
            const float env_patch_r = env.env_dyn[2];
            const float env_clutch_drag = fmaxf(env.env_dyn[7], 0.0f);

            const float* xp = env.x[p];
            const float* vp = env.v[p];
            const float* Rpp = env.Rp[p];

            float axle[3] = {Rpp[1], Rpp[4], Rpp[7]};
            float rim_raw[3] = {-axle[0] * axle[2], -axle[1] * axle[2], 1.0f - axle[2] * axle[2]};
            float rim_u[3]; unit3f(rim_raw, rim_u);
            float rim[3] = {-wrad * rim_u[0], -wrad * rim_u[1], -wrad * rim_u[2]};

            float offset[3]; qrotf(xp + 3, sc.mounts[wid], offset);
            float arm[3] = {offset[0] + rim[0], offset[1] + rim[1], offset[2] + rim[2]};
            float cr[3]; cross3f(vp + 3, arm, cr);
            float vel[3] = {vp[0] + cr[0], vp[1] + cr[1], vp[2] + cr[2]};

            float wx = xp[0] + arm[0], wy = xp[1] + arm[1], wz = xp[2] + arm[2];
            const float* gg = env.ground_geom;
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
            float up_g[3]; unit3f(up_raw, up_g);
            float fwd_raw[3]; cross3f(up_g, axle, fwd_raw);
            float fwd[3]; unit3f(fwd_raw, fwd);
            float lat[3]; cross3f(up_g, fwd, lat);

            float pen = (z_g - wz) * up_g[2];
            float vn = dot3f(up_g, vel);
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
                if (env_unload_r > 1.0f) {
                    rut_rel = env.sink[wid] * expf(-v_horiz * h / fmaxf(ground_rut_relax_m, 1e-6f));
                    new_rut = fmaxf(rut_rel, (1.0f - 1.0f / env_unload_r) * pen_pos);
                }
                bool in_c = (pen > rut_rel) && (pen > 0.0f);
                float f_el = 0.0f, df_el = 0.0f;
                if (in_c) {
                    float pen_pm1 = powf(pen, ground_soil_exp - 1.0f);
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
            env.sink[wid] = new_rut;

            float* mem_w = env.mem[wid];
            float m0 = dot3f(fwd, mem_w), m1 = dot3f(lat, mem_w);
            float sp = env.spin[wid], play = env.rplay[wid];
            float b0 = -wstiff * m0 - wgain * tv0;
            float b1 = -wstiff * m1 - wgain * tv1;
            float limit = env_roll * normal * wrad + env_clutch_drag;
            float omega_min = (env_backlash > 0.0f) ? (-play / h) : 0.0f;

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
            float cap_fwd = mu * stribeck * normal;
            float cap_lat = (mu * env_mu_lat_r) * stribeck * normal;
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
            float nm0 = sliding ? -(f0 + wdamp * sl0) / wstiff : (m0 + h * sl0);
            float nm1 = sliding ? -(f1 + wdamp * sl1) / wstiff : (m1 + h * sl1);
            float new_play = (env_backlash > 0.0f) ? fminf(fmaxf(play + om * h, 0.0f), env_backlash) : 0.0f;

            float f_rut = 0.0f, c_rut = 0.0f;
            if (env_rut_lat_k > 0.0f) {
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

            env.slip[wid][0] = sl0;
            env.slip[wid][1] = sl1;
            if (active) {
                mem_w[0] = nm0 * fwd[0] + nm1 * lat[0];
                mem_w[1] = nm0 * fwd[1] + nm1 * lat[1];
                mem_w[2] = nm0 * fwd[2] + nm1 * lat[2];
                env.spin[wid] = om;
                env.rplay[wid] = new_play;
            } else {
                mem_w[0] = mem_w[1] = mem_w[2] = 0.0f;
                if (env_clutch_drag > 0.0f) {
                    float n_air = inv_dt_I * sp;
                    float sgn_na = (n_air > 0.0f) ? 1.0f : ((n_air < 0.0f) ? -1.0f : 0.0f);
                    float sp_air = fmaxf(sgn_na * fmaxf(fabsf(n_air) - env_clutch_drag, 0.0f) / denom_sat, omega_min);
                    env.spin[wid] = sp_air;
                    env.rplay[wid] = (env_backlash > 0.0f) ? fminf(fmaxf(play + sp_air * h, 0.0f), env_backlash) : 0.0f;
                } else {
                    env.spin[wid] = sp * coast_decay;
                }
            }
            env.angle[wid] += h * env.spin[wid];
            env.support[wid] = normal;

            if (active) {
                w_active = true;
                w_free_r = free_r;
                w_sliding = sliding;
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
                    w_fp[c] = Fw[c];
                    w_fp[3 + c] = toff[c] + rt[c] - axle[c] * rt_ax + reaction * axle[c];
                }
                w_fp[5] += tau_z;

                if (implicit_contact) {
                    float cj0[3], cj1[3], cj2[3];
                    cross3f(arm, fwd, cj0); cross3f(arm, lat, cj1); cross3f(arm, up_g, cj2);
                    kc_j0[0] = fwd[0]; kc_j0[1] = fwd[1]; kc_j0[2] = fwd[2]; kc_j0[3] = cj0[0]; kc_j0[4] = cj0[1]; kc_j0[5] = cj0[2];
                    kc_j1[0] = lat[0]; kc_j1[1] = lat[1]; kc_j1[2] = lat[2]; kc_j1[3] = cj1[0]; kc_j1[4] = cj1[1]; kc_j1[5] = cj1[2];
                    kc_j2[0] = up_g[0]; kc_j2[1] = up_g[1]; kc_j2[2] = up_g[2]; kc_j2[3] = cj2[0]; kc_j2[4] = cj2[1]; kc_j2[5] = cj2[2];
                    w_s0 = ct_fwd * tv0; w_s1 = ct_lat * tv1; w_s2 = cn_tan * vn; w_spiv = c_piv * vp[5]; w_k2 = h * kn_tan * vn;
                    kc_w0 = h * ct_fwd; kc_w1 = h * ct_lat; kc_w2 = h * cn_tan + h * h * kn_tan;
                    kc_piv = h * c_piv;
                }
            }
        }
        // Pre-evaluate plate pipe/wall contact so same-step mode ballots catch transitions with zero lag.
        float f_pw[3] = {0.0f, 0.0f, 0.0f};
        float f_pw_extra[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float k_pw[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        bool p_wall_hit = false;
        if (lane < NUM_WHEELS && ((lane & 1) == 0)) {
            const int p = lane >> 1;
            const float* xp = env.x[p];
            const float* vp = env.v[p];
            float fn_w = 0.0f, lat_s = 0.0f;
            if (env.pipe_cfg[0] > 0.5f) {
                eval_pipe_contact_f(xp, vp, env.pipe_cfg, 0.074f, h, implicit_contact ? 1 : 0, 1.0f, 18.0f, f_pw, k_pw, fn_w, lat_s, f_pw_extra);
            } else {
                const float* wc = env.wall_cfg;
                const float y_c = wc[0], y_al = wc[1], x_en = wc[2], x_ex = wc[3], k_w = wc[4];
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
                                f_pw[1] += -sgn_w * fn_w;
                                f_pw[0] += -0.35f * fn_w * th_vx;
                                if (implicit_contact) {
                                    f_pw_extra[1] += 18.0f * vp[1];
                                    float ct_wx = (0.35f * fn_w / 0.015f) * fmaxf(1.0f - th_vx * th_vx, 0.0f);
                                    f_pw_extra[0] += ct_wx * vp[0];
                                    f_pw_extra[4] -= (h * k_w) * vp[1];
                                    k_pw[0] += h * ct_wx;
                                    k_pw[2] += h * 18.0f + h * h * k_w;
                                }
                            }
                        }
                    }
                }
            }
            p_wall_hit = (fn_w > 0.0f);
            env.last_wall[p] = fn_w;
            env.last_lat[p] = lat_s;
        }
        // Warp-wide 3-cycle ballot: trigger immediate tangent rebuild if ANY wheel/wall/bow changed mode!
        const uint32_t m_act = __ballot_sync(0xFFFFFFFFu, (lane < NUM_WHEELS) && w_active);
        const uint32_t m_lock = __ballot_sync(0xFFFFFFFFu, (lane < NUM_WHEELS) && w_active && (!w_free_r));
        const uint32_t m_slide = __ballot_sync(0xFFFFFFFFu, (lane < NUM_WHEELS) && w_active && w_sliding);
        const uint32_t m_pwall = __ballot_sync(0xFFFFFFFFu, p_wall_hit);
        if (m_act != env.last_wact || m_lock != env.last_wlock || m_slide != env.last_wslide || m_pwall != env.last_pwall || env.bow_dirty) {
            do_rebuild = 1;
        }
        if (lane == 0 && do_rebuild) {
            env.last_wact = m_act;
            env.last_wlock = m_lock;
            env.last_wslide = m_slide;
            env.last_pwall = m_pwall;
            env.bow_dirty = 0u;
        }
        const int imp_c = (implicit_contact && do_rebuild) ? 1 : 0;
        if (imp_c && lane < NUM_PLATES) {
            #pragma unroll
            for (int c = 0; c < 21; ++c) env.plate_Kc[lane][c] = 0.0f;
        }
        __syncwarp();
        // Accumulate wheel implicit 6x6 stiffness straight into env.plate_Kc[p] in 2 conflict-free passes (zero atomics!)
        if (imp_c) {
            if (w_active && lane < NUM_WHEELS) {
                #pragma unroll
                for (int r = 0; r < 6; ++r) w_fp[r] += w_s0 * kc_j0[r] + w_s1 * kc_j1[r] + w_s2 * kc_j2[r];
                w_fp[5] += w_spiv;
            }
            if (w_active && lane < NUM_WHEELS && ((lane & 1) == 0)) {
                float* pkc = env.plate_Kc[lane >> 1];
                int idx = 0;
                #pragma unroll
                for (int r = 0; r < 6; ++r)
                    #pragma unroll
                    for (int c = 0; c <= r; ++c)
                        pkc[idx++] += kc_w0 * kc_j0[r] * kc_j0[c] + kc_w1 * kc_j1[r] * kc_j1[c] + kc_w2 * kc_j2[r] * kc_j2[c];
                pkc[20] += kc_piv;
            }
            __syncwarp();
            if (w_active && lane < NUM_WHEELS && ((lane & 1) == 1)) {
                float* pkc = env.plate_Kc[lane >> 1];
                int idx = 0;
                #pragma unroll
                for (int r = 0; r < 6; ++r)
                    #pragma unroll
                    for (int c = 0; c <= r; ++c)
                        pkc[idx++] += kc_w0 * kc_j0[r] * kc_j0[c] + kc_w1 * kc_j1[r] * kc_j1[c] + kc_w2 * kc_j2[r] * kc_j2[c];
                pkc[20] += kc_piv;
            }
            __syncwarp();
        } else if (implicit_contact && w_active && lane < NUM_WHEELS) {
            // Subtract -h^2 K_n v0 compensation on cached-Cholesky steps so RHS matches S_cached * v0.
            #pragma unroll
            for (int r = 0; r < 6; ++r) w_fp[r] -= w_k2 * kc_j2[r];
        }
        // 1-cycle register shuffle reduces wheel 2*p + wheel 2*p+1 forces onto even lane 2*p!
        #pragma unroll
        for (int r = 0; r < 6; ++r) w_fp[r] += __shfl_down_sync(0xFFFFFFFFu, w_fp[r], 1, 2);
        if (lane < NUM_WHEELS && ((lane & 1) == 0)) {
            const int p = lane >> 1;
            const int pw_off = imp_c ? 0 : (implicit_contact ? 3 : -1);
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                w_fp[c] += f_pw[c] + ((pw_off >= 0) ? f_pw_extra[pw_off + c] : 0.0f);
            }
            if (imp_c) {
                #pragma unroll
                for (int k = 0; k < 6; ++k) env.plate_Kc[p][k] += k_pw[k];
            }
            #pragma unroll
            for (int r = 0; r < 6; ++r) env.plate_ext[p][r] += w_fp[r];
        }
    }
    __syncwarp();

    // Phase 2: 40-Strip Universal ROM + Analytic Bow Contact -> 5 x 12x12 SPD systems
    // Pass 1: segments 0, 1, 2, 3 (all 32 lanes active!)
    bool bmh03 = false;
    assemble_segment_strips_subwarp(env, sc, lane >> 3, lane & 7, 0xFFFFFFFFu, do_rebuild, h, L_rest, ground_contact, strip_node_contact, bmh03);
    const uint32_t m_b03 = __ballot_sync(0xFFFFFFFFu, bmh03);
    if (lane == 0) {
        if (do_rebuild) env.last_bow03 = m_b03;
        else if (m_b03 != env.last_bow03) env.bow_dirty = 1u;
    }
    // Pass 2: segment 4 (lanes 0..7 only -> explicit 0x000000FFu sub-warp mask!)
    if (lane < STRIPS_PER_SEG) {
        bool bmh4 = false;
        assemble_segment_strips_subwarp(env, sc, 4, lane, 0x000000FFu, do_rebuild, h, L_rest, ground_contact, strip_node_contact, bmh4);
        const uint32_t m_b4 = __ballot_sync(0x000000FFu, bmh4);
        if (lane == 0) {
            if (do_rebuild) env.last_bow4 = m_b4;
            else if (m_b4 != env.last_bow4) env.bow_dirty = 1u;
        }
    }
    __syncwarp();

    // Phase 3 (lanes 0..4): 5 parallel 12x12 SPD Cholesky solves (single parallel pass!) + SE(3) integration
    if (lane < NUM_SEGS) {
        const int s = lane;
        const int p0 = 2 * s, p1 = 2 * s + 1;
        float* S = env.seg_S[s];
        float* inv_d = env.seg_inv_diag[s];
        float* rhs = env.seg_rhs[s];
        const float ms = env.mass_scale;
        const float m0 = env.pmass[p0] * ms;
        const float m1 = env.pmass[p1] * ms;
        const float s0 = m0 / 0.28f;
        const float s1 = m1 / 0.28f;
        const float dm0[6] = {m0, m0, m0, sc.plate_inertia[0] * s0, sc.plate_inertia[1] * s0, sc.plate_inertia[2] * s0};
        const float dm1[6] = {m1, m1, m1, sc.plate_inertia[0] * s1, sc.plate_inertia[1] * s1, sc.plate_inertia[2] * s1};

        if (do_rebuild) {
            const float ray = 1.0f + rayleigh_alpha * h;
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                float gc = (c == 2) ? (-9.81f * h) : 0.0f;
                int d0 = ((c * (c + 1)) >> 1) + c;
                int c1 = 6 + c;
                int d1 = ((c1 * (c1 + 1)) >> 1) + c1;
                S[d0] += ray * dm0[c];
                S[d1] += ray * dm1[c];
                rhs[c] += h * env.plate_ext[p0][c] + dm0[c] * (env.v[p0][c] + gc);
                rhs[c1] += h * env.plate_ext[p1][c] + dm1[c] * (env.v[p1][c] + gc);
            }
            if (implicit_contact) {
                const float* kc0 = env.plate_Kc[p0];
                const float* kc1 = env.plate_Kc[p1];
                int k = 0;
                #pragma unroll
                for (int r = 0; r < 6; ++r) {
                    int r1 = 6 + r;
                    int r1_off = (r1 * (r1 + 1)) >> 1;
                    #pragma unroll
                    for (int c = 0; c <= r; ++c) {
                        S[k] += kc0[k];
                        S[r1_off + 6 + c] += kc1[k];
                        ++k;
                    }
                }
            }
            if (!chol_factor_and_solve_12x12_packed_f(S, inv_d, rhs)) {
                env.seg_fail = 1;
            } else {
                #pragma unroll
                for (int c = 0; c < 6; ++c) {
                    env.v[p0][c] = rhs[c];
                    env.v[p1][c] = rhs[6 + c];
                }
                se3_integrate_f(env.x[p0], rhs, h);
                se3_integrate_f(env.x[p1], rhs + 6, h);
            }
        } else {
            // Fast velocity-increment solve reusing cached SMEM Cholesky factor L (zero wheel mode change!)
            const float ray_m = rayleigh_alpha * h;
            #pragma unroll
            for (int c = 0; c < 6; ++c) {
                float gc = (c == 2) ? (-9.81f * h) : 0.0f;
                rhs[c] += h * env.plate_ext[p0][c] + dm0[c] * (gc - ray_m * env.v[p0][c]);
                rhs[6 + c] += h * env.plate_ext[p1][c] + dm1[c] * (gc - ray_m * env.v[p1][c]);
            }
            chol_solve_only_12x12_packed_f(S, inv_d, rhs);
            bool ok = true;
            #pragma unroll
            for (int c = 0; c < 12; ++c) {
                if (!isfinite(rhs[c])) ok = false;
            }
            if (!ok) {
                env.seg_fail = 1;
            } else {
                #pragma unroll
                for (int c = 0; c < 6; ++c) {
                    env.v[p0][c] += rhs[c];
                    env.v[p1][c] += rhs[6 + c];
                }
                se3_integrate_f(env.x[p0], env.v[p0], h);
                se3_integrate_f(env.x[p1], env.v[p1], h);
            }
        }
    }
    __syncwarp();
}

// ---------------------------------------------------------------------------
// Shared-Memory State Load / Store Helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ void load_env_smem(
    int lane, int b, EnvSmem& env,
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
    const float* __restrict__ rayleigh_beta
) {
    if (lane < NUM_PLATES) {
        int p = lane;
        const float* xb = x + ((int64_t)b * NUM_PLATES + p) * 7;
        const float* vb = v + ((int64_t)b * NUM_PLATES + p) * 6;
        #pragma unroll
        for (int i = 0; i < 7; ++i) env.x[p][i] = xb[i];
        #pragma unroll
        for (int i = 0; i < 6; ++i) env.v[p][i] = vb[i];
        env.servo[p] = servo[(int64_t)b * NUM_PLATES + p];
        env.target[p] = target[(int64_t)b * NUM_PLATES + p];
        env.pmass[p] = plate_masses[(int64_t)b * NUM_PLATES + p];
        env.last_wall[p] = 0.0f;
        env.last_lat[p] = 0.0f;
    }
    if (lane < NUM_WHEELS) {
        int w = lane;
        int64_t gw = (int64_t)b * NUM_WHEELS + w;
        env.spin[w] = spin[gw];
        env.angle[w] = angle[gw];
        env.rplay[w] = ratchet_play[gw];
        env.sink[w] = soil_sinkage[gw];
        env.support[w] = support[gw];
        env.tension[w] = tension[gw];
        env.mem[w][0] = memory[gw * 3 + 0];
        env.mem[w][1] = memory[gw * 3 + 1];
        env.mem[w][2] = memory[gw * 3 + 2];
        env.slip[w][0] = 0.0f;
        env.slip[w][1] = 0.0f;
    }
    if (lane < 4) {
        env.yaw[lane] = yaw_tgt[(int64_t)b * 4 + lane];
        env.last_yaw_t[lane] = 0.0f;
    }
    if (lane < 5) {
        env.env_terrain[lane] = env_terrain[(int64_t)b * 5 + lane];
        env.ground_geom[lane] = ground_geom[(int64_t)b * 5 + lane];
        env.wall_cfg[lane] = wall_cfg[(int64_t)b * 5 + lane];
        env.strip_wall[lane] = 0.0f;
        env.strip_minz[lane] = 1.0f;
    }
    if (lane < 8) env.env_dyn[lane] = env_dynamics[(int64_t)b * 8 + lane];
    if (lane < 12) env.pipe_cfg[lane] = pipe_cfg[(int64_t)b * 12 + lane];
    if (lane == 0) {
        env.wheel_mu = wheel_mu[b];
        env.mass_scale = mass_scale[b];
        env.yaw_kp = yaw_kp[b];
        env.yaw_kd = yaw_kd[b];
        env.yaw_tlim = yaw_tlim[b];
        env.yaw_slim = yaw_slim[b];
        env.sv_tlim = sv_tlim[b];
        env.sv_slim = sv_slim[b];
        env.beta = rayleigh_beta[b];
        env.seg_fail = 0;
        env.last_wact = 0xFFFFFFFFu;
        env.last_wlock = 0u;
        env.last_wslide = 0u;
        env.last_pwall = 0u;
        env.last_bow03 = 0u;
        env.last_bow4 = 0u;
        env.bow_dirty = 0u;
    }
    __syncwarp();
}

__device__ __forceinline__ void store_env_smem(
    int lane, int b, const EnvSmem& env,
    float* __restrict__ x, float* __restrict__ v,
    float* __restrict__ servo, float* __restrict__ spin, float* __restrict__ angle,
    float* __restrict__ memory, float* __restrict__ tension, float* __restrict__ support,
    float* __restrict__ last_slip, float* __restrict__ last_yaw_t,
    float* __restrict__ ratchet_play, float* __restrict__ soil_sinkage,
    float* __restrict__ last_wall, float* __restrict__ last_strip_wall,
    float* __restrict__ last_strip_minz, bool* __restrict__ failed
) {
    if (lane < NUM_PLATES) {
        int p = lane;
        float* xb = x + ((int64_t)b * NUM_PLATES + p) * 7;
        float* vb = v + ((int64_t)b * NUM_PLATES + p) * 6;
        #pragma unroll
        for (int i = 0; i < 7; ++i) xb[i] = env.x[p][i];
        #pragma unroll
        for (int i = 0; i < 6; ++i) vb[i] = env.v[p][i];
        servo[(int64_t)b * NUM_PLATES + p] = env.servo[p];
        last_wall[(int64_t)b * NUM_PLATES + p] = env.last_wall[p];
    }
    if (lane < NUM_WHEELS) {
        int w = lane;
        int64_t gw = (int64_t)b * NUM_WHEELS + w;
        spin[gw] = env.spin[w];
        angle[gw] = env.angle[w];
        ratchet_play[gw] = env.rplay[w];
        soil_sinkage[gw] = env.sink[w];
        support[gw] = env.support[w];
        tension[gw] = env.tension[w];
        memory[gw * 3 + 0] = env.mem[w][0];
        memory[gw * 3 + 1] = env.mem[w][1];
        memory[gw * 3 + 2] = env.mem[w][2];
        last_slip[gw * 2 + 0] = env.slip[w][0];
        last_slip[gw * 2 + 1] = env.slip[w][1];
    }
    if (lane < 4) last_yaw_t[(int64_t)b * 4 + lane] = env.last_yaw_t[lane];
    if (lane < NUM_SEGS) {
        last_strip_wall[(int64_t)b * NUM_SEGS + lane] = env.strip_wall[lane];
        last_strip_minz[(int64_t)b * NUM_SEGS + lane] = env.strip_minz[lane];
    }
    if (lane == 0 && env.seg_fail) *failed = true;
}

// ---------------------------------------------------------------------------
// Kernel 1: Pure Multi-Substep Physics Advance (1 launch = N substeps in SMEM!)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(BLOCK_THREADS, 4) rom_advance_steps_kernel(
    int B, int steps, int tangent_interval, float h, int ground_contact, float stop_gap,
    int crank_mode, float horn_r, float guide_d, float k_ten, float c_ten,
    int contact_model_id, int implicit_contact,
    float ground_kn, float ground_cn, float ground_hc_alpha, float ground_soil_exp,
    float ground_rut_relax_m, float wheel_pivot_mu, float rayleigh_alpha,
    int strip_node_contact, float wheel_mass_kg, float L_rest,
    // Shared ROM constants
    const float* __restrict__ K0_std, const float* __restrict__ K0_u,
    const float* __restrict__ coef_nl, const float* __restrict__ bow_coef, const float* __restrict__ bow_q_coef,
    const float* __restrict__ t_p0, const float* __restrict__ t_p1,
    const float* __restrict__ q_sr, const float* __restrict__ mounts,
    const float* __restrict__ anchors, const float* __restrict__ guides,
    const float* __restrict__ conn_arm, const float* __restrict__ plate_inertia,
    // Per-env mutable state
    float* __restrict__ x, float* __restrict__ v,
    float* __restrict__ servo, const float* __restrict__ target, const float* __restrict__ yaw_tgt,
    float* __restrict__ spin, float* __restrict__ angle, float* __restrict__ memory,
    float* __restrict__ tension, float* __restrict__ support,
    float* __restrict__ last_slip, float* __restrict__ last_yaw_t,
    float* __restrict__ ratchet_play, float* __restrict__ soil_sinkage,
    float* __restrict__ last_wall, float* __restrict__ last_strip_wall,
    float* __restrict__ last_strip_minz, bool* __restrict__ failed,
    // Per-env parameters
    const float* __restrict__ wheel_mu, const float* __restrict__ mass_scale,
    const float* __restrict__ yaw_kp, const float* __restrict__ yaw_kd,
    const float* __restrict__ yaw_tlim, const float* __restrict__ yaw_slim,
    const float* __restrict__ sv_tlim, const float* __restrict__ sv_slim,
    const float* __restrict__ env_terrain, const float* __restrict__ env_dynamics,
    const float* __restrict__ ground_geom, const float* __restrict__ pipe_cfg,
    const float* __restrict__ wall_cfg, const float* __restrict__ plate_masses,
    const float* __restrict__ rayleigh_beta
) {
    __shared__ RomConsts sc;
    __shared__ EnvSmem envs[WARPS_PER_BLOCK];

    load_rom_consts(threadIdx.x, sc, K0_std, K0_u, coef_nl, bow_coef, bow_q_coef, t_p0, t_p1, q_sr, mounts, anchors, guides, conn_arm, plate_inertia);
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int b = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (b >= B) return;

    EnvSmem& env = envs[warp_id];
    load_env_smem(
        lane, b, env, x, v, servo, target, yaw_tgt, spin, angle, memory, tension, support,
        ratchet_play, soil_sinkage, wheel_mu, mass_scale, yaw_kp, yaw_kd, yaw_tlim, yaw_slim,
        sv_tlim, sv_slim, env_terrain, env_dynamics, ground_geom, pipe_cfg, wall_cfg, plate_masses, rayleigh_beta
    );

    const int k_tan = (tangent_interval > 1) ? tangent_interval : 1;
    for (int st = 0; st < steps; ++st) {
        int rebuild = ((st % k_tan) == 0) ? 1 : 0;
        rom_substep_warp(
            lane, env, sc, rebuild, h, ground_contact, stop_gap, crank_mode, horn_r, guide_d,
            k_ten, c_ten, contact_model_id, implicit_contact, ground_kn, ground_cn,
            ground_hc_alpha, ground_soil_exp, ground_rut_relax_m, wheel_pivot_mu,
            rayleigh_alpha, strip_node_contact, wheel_mass_kg, L_rest
        );
    }

    store_env_smem(
        lane, b, env, x, v, servo, spin, angle, memory, tension, support,
        last_slip, last_yaw_t, ratchet_play, soil_sinkage, last_wall, last_strip_wall, last_strip_minz, failed
    );
}

// ---------------------------------------------------------------------------
// Kernel 2: Fused Full 50 Hz Policy-Step Mega-Kernel (5 ticks x 20 substeps +
//           actuation slew/delay + sensor delay/dq + crank/Joule power + walls!)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(BLOCK_THREADS, 4) rom_policy_step_kernel(
    int B, int steps_per_action, int substeps_per_sensor, int tangent_interval, float h, float sensor_dt,
    int ground_contact, float stop_gap,
    int crank_mode, float horn_r, float guide_d, float k_ten, float c_ten,
    int contact_model_id, int implicit_contact,
    float ground_kn, float ground_cn, float ground_hc_alpha, float ground_soil_exp,
    float ground_rut_relax_m, float wheel_pivot_mu, float rayleigh_alpha,
    int strip_node_contact, float wheel_mass_kg, float L_rest,
    // Shared ROM constants
    const float* __restrict__ K0_std, const float* __restrict__ K0_u,
    const float* __restrict__ coef_nl, const float* __restrict__ bow_coef, const float* __restrict__ bow_q_coef,
    const float* __restrict__ t_p0, const float* __restrict__ t_p1,
    const float* __restrict__ q_sr, const float* __restrict__ mounts,
    const float* __restrict__ anchors, const float* __restrict__ guides,
    const float* __restrict__ conn_arm, const float* __restrict__ plate_inertia,
    // Per-env physics state
    float* __restrict__ x, float* __restrict__ v,
    float* __restrict__ servo, float* __restrict__ target, float* __restrict__ yaw_tgt,
    float* __restrict__ spin, float* __restrict__ angle, float* __restrict__ memory,
    float* __restrict__ tension, float* __restrict__ support,
    float* __restrict__ last_slip, float* __restrict__ last_yaw_t,
    float* __restrict__ ratchet_play, float* __restrict__ soil_sinkage,
    float* __restrict__ last_wall, float* __restrict__ last_strip_wall,
    float* __restrict__ last_strip_minz, bool* __restrict__ failed,
    // Per-env physics params
    const float* __restrict__ wheel_mu, const float* __restrict__ mass_scale,
    const float* __restrict__ yaw_kp, const float* __restrict__ yaw_kd,
    const float* __restrict__ yaw_tlim, const float* __restrict__ yaw_slim,
    const float* __restrict__ sv_tlim, const float* __restrict__ sv_slim,
    const float* __restrict__ env_terrain, const float* __restrict__ env_dynamics,
    const float* __restrict__ ground_geom, const float* __restrict__ pipe_cfg,
    const float* __restrict__ wall_cfg, const float* __restrict__ plate_masses,
    const float* __restrict__ rayleigh_beta,
    // Policy-step actuation + sensor + telemetry I/O
    const float* __restrict__ servo_des,      // [B, 10]
    const float* __restrict__ yaw_des,        // [B, 4]
    float* __restrict__ servo_targets,        // [B, 10]
    float* __restrict__ yaw_targets,          // [B, 4]
    const float* __restrict__ servo_gain_env, // [B]
    const float* __restrict__ yaw_gain_env,   // [B]
    const float* __restrict__ servo_slew_env, // [B]
    const float* __restrict__ yaw_slew_env,   // [B]
    const int32_t* __restrict__ delay_ticks,  // [B]
    const float* __restrict__ joint_bias,     // [B, 14]
    const float* __restrict__ gyro_bias,      // [B, 3]
    const float* __restrict__ gravity_rot,    // [B, 3, 3]
    const float* __restrict__ sensor_noise,   // [B, steps_per_action, 20] or nullptr
    float* __restrict__ delayed_raw,          // [B, 20]
    float* __restrict__ prev_angles,          // [B, 14]
    float* __restrict__ dq,                   // [B, 14]
    float* __restrict__ out_packet,           // [B, 20]
    float* __restrict__ out_q,                // [B, 4]
    float* __restrict__ out_telemetry         // [B, 8]: [work, wall_max, wall_sum, strip_wall_sum, wall_signed_sum, min_strip_z, lock_eng, lock_act]
) {
    __shared__ RomConsts sc;
    __shared__ EnvSmem envs[WARPS_PER_BLOCK];

    load_rom_consts(threadIdx.x, sc, K0_std, K0_u, coef_nl, bow_coef, bow_q_coef, t_p0, t_p1, q_sr, mounts, anchors, guides, conn_arm, plate_inertia);
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int b = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (b >= B) return;

    EnvSmem& env = envs[warp_id];
    load_env_smem(
        lane, b, env, x, v, servo, target, yaw_tgt, spin, angle, memory, tension, support,
        ratchet_play, soil_sinkage, wheel_mu, mass_scale, yaw_kp, yaw_kd, yaw_tlim, yaw_slim,
        sv_tlim, sv_slim, env_terrain, env_dynamics, ground_geom, pipe_cfg, wall_cfg, plate_masses, rayleigh_beta
    );

    // Load 50 Hz actuation targets & sensor filter buffers into registers (distributed across lanes!)
    float s_tgt = (lane < 10) ? servo_targets[(int64_t)b * 10 + lane] : 0.0f;
    float s_des = (lane < 10) ? servo_des[(int64_t)b * 10 + lane] : 0.0f;
    float y_tgt = (lane < 4) ? yaw_targets[(int64_t)b * 4 + lane] : 0.0f;
    float y_des = (lane < 4) ? yaw_des[(int64_t)b * 4 + lane] : 0.0f;
    const float s_gain = servo_gain_env[b];
    const float y_gain = yaw_gain_env[b];
    const float s_slew = servo_slew_env[b];
    const float y_slew = yaw_slew_env[b];
    const int d_ticks = delay_ticks ? (int)delay_ticks[b] : 0;

    float del_raw = (lane < 20) ? delayed_raw[(int64_t)b * 20 + lane] : 0.0f;
    float p_ang = (lane < 14) ? prev_angles[(int64_t)b * 14 + lane] : 0.0f;
    float dq_l = (lane < 14) ? dq[(int64_t)b * 14 + lane] : 0.0f;
    const float jbias_l = (lane < 14) ? joint_bias[(int64_t)b * 14 + lane] : 0.0f;
    float pkt_l = 0.0f;
    float q_l = 0.0f;

    if (lane < 8) env.pol_acc[lane] = (lane == 5) ? 1.0f : 0.0f;
    __syncwarp();

    const float cap_mt = fminf(fmaxf(env.env_dyn[3], 0.0f), 0.6f);
    const float exp_cap = expf(cap_mt);
    const float env_bl = env.env_dyn[0];
    const float inv_sdt = 1.0f / sensor_dt;

    for (int sub = 0; sub < steps_per_action; ++sub) {
        float prev_sv = (lane < 10) ? env.servo[lane] : 0.0f;
        if (lane < 10) {
            float s_cmd = (sub < d_ticks) ? s_tgt : s_des;
            float ds = fminf(fmaxf(s_gain * (s_cmd - s_tgt), -s_slew), s_slew);
            s_tgt += ds;
            env.target[lane] = s_tgt;
        }
        if (lane < 4) {
            float y_cmd = (sub < d_ticks) ? y_tgt : y_des;
            float dy = fminf(fmaxf(y_gain * (y_cmd - y_tgt), -y_slew), y_slew);
            y_tgt += dy;
            env.yaw[lane] = y_tgt;
        }
        __syncwarp();

        const int k_tan = (tangent_interval > 1) ? tangent_interval : 1;
        for (int st = 0; st < substeps_per_sensor; ++st) {
            int rebuild = ((st % k_tan) == 0) ? 1 : 0;
            rom_substep_warp(
                lane, env, sc, rebuild, h, ground_contact, stop_gap, crank_mode, horn_r, guide_d,
                k_ten, c_ten, contact_model_id, implicit_contact, ground_kn, ground_cn,
                ground_hc_alpha, ground_soil_exp, ground_rut_relax_m, wheel_pivot_mu,
                rayleigh_alpha, strip_node_contact, wheel_mass_kg, L_rest
            );
        }

        // Refresh plate rotation matrices at end of tick for exact sensor readings
        if (lane < NUM_PLATES) qmatf(env.x[lane] + 3, env.Rp[lane]);
        __syncwarp();

        // Compute 4 inter-segment yaw angles & rates (lanes 0..3)
        float rate_j = 0.0f;
        if (lane < 4) {
            int pa = 2 * lane + 1, pb = 2 * lane + 2;
            const float* Rpa = env.Rp[pa];
            const float* Rpb = env.Rp[pb];
            float r00 = Rpa[0] * Rpb[0] + Rpa[3] * Rpb[3] + Rpa[6] * Rpb[6];
            float r10 = Rpa[1] * Rpb[0] + Rpa[4] * Rpb[3] + Rpa[7] * Rpb[6];
            q_l = atan2f(r10, r00);
            float dw[3] = {env.v[pb][3] - env.v[pa][3], env.v[pb][4] - env.v[pa][4], env.v[pb][5] - env.v[pa][5]};
            rate_j = dw[0] * Rpa[2] + dw[1] * Rpa[5] + dw[2] * Rpa[8];
        }

        // Assemble 20D raw sensor vector across lanes 0..19 (broadcast q_l unconditionally across full warp!)
        float q_shfl = __shfl_sync(0xFFFFFFFFu, q_l, (lane >= 10 && lane < 14) ? (lane - 10) : 0);
        float raw_l = 0.0f;
        if (lane < 10) {
            raw_l = env.servo[lane] + jbias_l;
        } else if (lane < 14) {
            raw_l = q_shfl + jbias_l;
        } else if (lane < 17) {
            int ax = lane - 14;
            const float* R4 = env.Rp[4];
            const float* w4 = env.v[4] + 3;
            float flp = (ax < 2) ? -1.0f : 1.0f;
            float g_val = (R4[0 * 3 + ax] * w4[0] + R4[1 * 3 + ax] * w4[1] + R4[2 * 3 + ax] * w4[2]) * flp;
            raw_l = g_val + gyro_bias[(int64_t)b * 3 + ax];
        } else if (lane < 20) {
            int ax = lane - 17;
            const float* R4 = env.Rp[4];
            // -R[:, 4, 2, :] * [-1, -1, 1] = [+R4[6], +R4[7], -R4[8]]
            float base_g[3] = {R4[6], R4[7], -R4[8]};
            const float* gr = gravity_rot + (int64_t)b * 9 + ax * 3;
            raw_l = gr[0] * base_g[0] + gr[1] * base_g[1] + gr[2] * base_g[2];
        }
        if (lane < 20) {
            if (sensor_noise) {
                raw_l += sensor_noise[((int64_t)b * steps_per_action + sub) * 20 + lane];
            }
            pkt_l = del_raw;
            del_raw = raw_l;
            if (lane < 14) {
                dq_l += 0.35f * ((pkt_l - p_ang) * inv_sdt - dq_l);
                p_ang = pkt_l;
            }
        }

        // Accumulate ratchet lock, wall forces, strip min_z, crank-lever mechanical + static Joule power
        float l_act = 0.0f, l_eng = 0.0f;
        if (lane < NUM_WHEELS) {
            bool aw = env.support[lane] > 1e-6f;
            bool lw = aw && (env.spin[lane] <= 1e-3f) && ((env_bl <= 0.0f) || (env.rplay[lane] <= 1e-4f));
            l_act = aw ? 1.0f : 0.0f;
            l_eng = lw ? 1.0f : 0.0f;
        }
        float p_wf = (lane < NUM_PLATES) ? env.last_wall[lane] : 0.0f;
        float p_wfs = (lane < NUM_PLATES) ? (env.last_wall[lane] * ((env.last_lat[lane] >= 0.0f) ? 1.0f : -1.0f)) : 0.0f;
        float s_wf = (lane < NUM_SEGS) ? env.strip_wall[lane] : 0.0f;
        float s_wfs = 0.0f;
        if (lane < NUM_SEGS) {
            float lat_seg = 0.5f * (env.last_lat[2 * lane] + env.last_lat[2 * lane + 1]);
            s_wfs = env.strip_wall[lane] * ((lat_seg >= 0.0f) ? 1.0f : -1.0f);
        }
        float s_mz = (lane < NUM_SEGS) ? env.strip_minz[lane] : 1.0f;

        // Power: yaw mech + yaw Joule + crank-lever/Capstan tendon mech + tendon Joule
        float p_work = 0.0f;
        if (lane < 4) {
            float yt = env.last_yaw_t[lane];
            p_work += (fabsf(yt * rate_j) + 2.5f * yt * yt) * sensor_dt;
        }
        if (lane < 10) {
            float sv = env.servo[lane];
            float chord = fmaxf(sqrtf(guide_d * guide_d + horn_r * horn_r - 2.0f * guide_d * horn_r * cosf(sv)), 1e-7f);
            float lever;
            if (crank_mode) {
                lever = fminf(horn_r * guide_d * fabsf(sinf(sv)) / chord, horn_r);
            } else {
                float alpha = acosf(fminf(horn_r / fmaxf(guide_d, 1e-7f), 1.0f));
                lever = (sv <= alpha) ? (horn_r * guide_d * fabsf(sinf(sv)) / chord) : horn_r;
            }
            int seg = lane >> 1, pair = lane & 1;
            float tsum = env.tension[seg * 4 + 2 * pair] + env.tension[seg * 4 + 2 * pair + 1];
            float sv_trq = tsum * lever * exp_cap;
            p_work += sv_trq * fabsf(sv - prev_sv) + 2.5f * sv_trq * sv_trq * sensor_dt;
        }

        // Warp-wide reductions onto lane 0
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            l_act += __shfl_down_sync(0xFFFFFFFFu, l_act, off);
            l_eng += __shfl_down_sync(0xFFFFFFFFu, l_eng, off);
            p_wf += __shfl_down_sync(0xFFFFFFFFu, p_wf, off);
            p_wfs += __shfl_down_sync(0xFFFFFFFFu, p_wfs, off);
            s_wf += __shfl_down_sync(0xFFFFFFFFu, s_wf, off);
            s_wfs += __shfl_down_sync(0xFFFFFFFFu, s_wfs, off);
            s_mz = fminf(s_mz, __shfl_down_sync(0xFFFFFFFFu, s_mz, off));
            p_work += __shfl_down_sync(0xFFFFFFFFu, p_work, off);
        }
        if (lane == 0) {
            float wf_tot = p_wf + s_wf;
            if (wf_tot > env.pol_acc[1]) env.pol_acc[1] = wf_tot;
            env.pol_acc[2] += wf_tot;
            env.pol_acc[3] += s_wf;
            env.pol_acc[4] += (p_wfs + s_wfs);
            if (s_mz < env.pol_acc[5]) env.pol_acc[5] = s_mz;
            env.pol_acc[6] += l_eng;
            env.pol_acc[7] += l_act;
            env.pol_acc[0] += p_work;
        }
    }

    // Write back physics state + final actuation targets + sensor buffers + telemetry ONCE!
    store_env_smem(
        lane, b, env, x, v, servo, spin, angle, memory, tension, support,
        last_slip, last_yaw_t, ratchet_play, soil_sinkage, last_wall, last_strip_wall, last_strip_minz, failed
    );
    if (lane < 10) {
        servo_targets[(int64_t)b * 10 + lane] = s_tgt;
        target[(int64_t)b * 10 + lane] = s_tgt;
    }
    if (lane < 4) {
        yaw_targets[(int64_t)b * 4 + lane] = y_tgt;
        yaw_tgt[(int64_t)b * 4 + lane] = y_tgt;
        out_q[(int64_t)b * 4 + lane] = q_l;
    }
    if (lane < 20) {
        delayed_raw[(int64_t)b * 20 + lane] = del_raw;
        out_packet[(int64_t)b * 20 + lane] = pkt_l;
    }
    if (lane < 14) {
        prev_angles[(int64_t)b * 14 + lane] = p_ang;
        dq[(int64_t)b * 14 + lane] = dq_l;
    }
    if (lane < 8) {
        out_telemetry[(int64_t)b * 8 + lane] = env.pol_acc[lane];
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Fused Pipe Membership + Arc Progress + Ground Height + Exact
//           180-Pair Finite-Cylinder Certified Wheel Clearance (0.05 ms!)
// ---------------------------------------------------------------------------

// === ROM_HYPER_SPLICE_GEOM_START ===
__device__ __constant__ uint8_t PLATE_PAIR_I[45] = {
    0,0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1, 2,2,2,2,2,2,2, 3,3,3,3,3,3,
    4,4,4,4,4, 5,5,5,5, 6,6,6, 7,7, 8
};
__device__ __constant__ uint8_t PLATE_PAIR_J[45] = {
    1,2,3,4,5,6,7,8,9, 2,3,4,5,6,7,8,9, 3,4,5,6,7,8,9, 4,5,6,7,8,9,
    5,6,7,8,9, 6,7,8,9, 7,8,9, 8,9, 9
};

__device__ __forceinline__ void eval_plate_pipe_mem_and_arc_f(
    float px, float py,
    const float pc[12],
    const float wc[5],
    bool& out_in_pipe,
    float& out_lat,
    float& out_s
) {
    const float funnel = 0.08f;
    const float ptype = pc[0];
    const bool use_pc = (ptype > 0.5f) && (pc[10] > 0.0f);
    if (!use_pc) {
        const bool active_w = (wc[4] > 0.0f) && (wc[1] < 10.0f);
        out_in_pipe = active_w && (px <= wc[2] + funnel) && (px >= wc[3]);
        out_lat = py - wc[0];
        out_s = -px;
        return;
    }

    const float y0 = pc[1];
    const float r_in = pc[2];
    const float r_in_s = fmaxf(r_in, 0.05f);
    const float x_en = pc[3];
    const float x_b = pc[4];
    const float R_b = fmaxf(pc[5], 1e-3f);
    const float ang = pc[6];
    const float sgn = (pc[7] >= 0.0f) ? 1.0f : -1.0f;
    const float L_ex = pc[8];
    const float L_in = fmaxf(x_en - x_b, 0.0f);
    const float PI = 3.14159265358979323846f;
    const float HALF_PI = 1.57079632679489661923f;

    out_in_pipe = false;
    out_lat = 0.0f;
    out_s = -px;

    if (ptype < 1.5f) {
        out_in_pipe = (px <= x_en + funnel) && (px >= x_b);
        if (out_in_pipe) out_lat = py - y0;
        out_s = x_en - px;
    } else if (ptype < 2.5f) {
        const float cy2 = y0 + sgn * R_b;
        const float ax_a = fminf(fmaxf(px, x_b), x_en + funnel);
        const float d2_a = (px - ax_a) * (px - ax_a) + (py - y0) * (py - y0);
        const float alpha = fminf(fmaxf(atan2f(-(px - x_b), -sgn * (py - cy2)), 0.0f), HALF_PI);
        const float sa = sinf(alpha), ca = cosf(alpha);
        const float ax_b = x_b - R_b * sa, ay_b = cy2 - sgn * R_b * ca;
        const float d2_b = (px - ax_b) * (px - ax_b) + (py - ay_b) * (py - ay_b);
        const float ax_c = x_b - R_b;
        const float ay_c = cy2 + sgn * fminf(fmaxf(sgn * (py - cy2), 0.0f), L_ex);
        const float d2_c = (px - ax_c) * (px - ax_c) + (py - ay_c) * (py - ay_c);

        float qx = ax_a, qy = y0, nx = 0.0f, ny = 1.0f, bd2 = d2_a;
        if (d2_b < bd2) { qx = ax_b; qy = ay_b; nx = sgn * sa; ny = ca; bd2 = d2_b; }
        if (d2_c < bd2) { qx = ax_c; qy = ay_c; nx = sgn; ny = 0.0f; }
        const bool past_in = (px > x_en + funnel) && (d2_a <= d2_b) && (d2_a <= d2_c);
        const bool past_out = (sgn * (py - cy2) > L_ex) && (d2_c <= d2_a) && (d2_c <= d2_b);
        out_in_pipe = (!past_in) && (!past_out);
        if (out_in_pipe) out_lat = (px - qx) * nx + (py - qy) * ny;

        // Exact unclamped arc-progress matches eval_pipe_arc_progress_torch
        const float ax_au = fmaxf(px, x_b);
        const float d2_au = (px - ax_au) * (px - ax_au) + (py - y0) * (py - y0);
        const float sy_cu = fmaxf(sgn * (py - cy2), 0.0f);
        const float ay_cu = cy2 + sgn * sy_cu;
        const float d2_cu = (px - ax_c) * (px - ax_c) + (py - ay_cu) * (py - ay_cu);
        float s_best = x_en - ax_au, bd_u = d2_au;
        if (d2_b < bd_u) { s_best = L_in + alpha * R_b; bd_u = d2_b; }
        if (d2_cu < bd_u) { s_best = L_in + HALF_PI * R_b + sy_cu; }
        out_s = s_best;
    } else if (ptype < 3.5f) {
        const float phi = fminf(fmaxf(ang, 0.1f), HALF_PI);
        const float L_arc = phi * R_b;
        const float dx_a = R_b * sinf(phi), dy_a = R_b * (1.0f - cosf(phi));
        const float sx1 = fminf(fmaxf(px, x_b), x_en + funnel);
        const float d1 = (px - sx1) * (px - sx1) + (py - y0) * (py - y0);
        const float c1x = x_b, c1y = y0 + sgn * R_b;
        const float a1 = fminf(fmaxf(atan2f(-(px - c1x), -sgn * (py - c1y)), 0.0f), phi);
        const float s1a = sinf(a1), c1a = cosf(a1);
        const float sx2 = c1x - R_b * s1a, sy2 = c1y - sgn * R_b * c1a;
        const float d2 = (px - sx2) * (px - sx2) + (py - sy2) * (py - sy2);
        const float c2x = x_b - 2.0f * dx_a, c2y = y0 + sgn * (2.0f * dy_a - R_b);
        const float a2 = fminf(fmaxf(atan2f(px - c2x, sgn * (py - c2y)), 0.0f), phi);
        const float s2a = sinf(a2), c2a = cosf(a2);
        const float sx3 = c2x + R_b * s2a, sy3 = c2y + sgn * R_b * c2a;
        const float d3 = (px - sx3) * (px - sx3) + (py - sy3) * (py - sy3);
        const float y_ex = y0 + sgn * 2.0f * dy_a;
        const float sx4 = fminf(fmaxf(px, c2x - L_ex), c2x);
        const float d4 = (px - sx4) * (px - sx4) + (py - y_ex) * (py - y_ex);

        float qx = sx1, qy = y0, nx = 0.0f, ny = 1.0f, bd = d1;
        if (d2 < bd) { qx = sx2; qy = sy2; nx = sgn * s1a; ny = c1a; bd = d2; }
        if (d3 < bd) { qx = sx3; qy = sy3; nx = sgn * s2a; ny = c2a; bd = d3; }
        if (d4 < bd) { qx = sx4; qy = y_ex; nx = 0.0f; ny = 1.0f; }
        const bool past_in = (px > x_en + funnel) && (d1 <= d2) && (d1 <= d3) && (d1 <= d4);
        const bool past_out = (px < c2x - L_ex) && (d4 <= d1) && (d4 <= d2) && (d4 <= d3);
        out_in_pipe = (!past_in) && (!past_out);
        if (out_in_pipe) out_lat = (px - qx) * nx + (py - qy) * ny;

        const float sx1u = fmaxf(px, x_b);
        const float d1u = (px - sx1u) * (px - sx1u) + (py - y0) * (py - y0);
        const float sx4u = fminf(px, c2x);
        const float d4u = (px - sx4u) * (px - sx4u) + (py - y_ex) * (py - y_ex);
        float sb = x_en - sx1u, bdu = d1u;
        if (d2 < bdu) { sb = L_in + a1 * R_b; bdu = d2; }
        if (d3 < bdu) { sb = L_in + L_arc + (phi - a2) * R_b; bdu = d3; }
        if (d4u < bdu) { sb = L_in + 2.0f * L_arc + (c2x - sx4u); }
        out_s = sb;
    } else if (ptype < 4.5f) {
        const float lx = px - x_b, ly = sgn * (py - y0), lx_en = x_en - x_b;
        out_in_pipe = (lx <= lx_en + funnel) && (ly <= L_ex) && (lx >= -r_in - 0.10f) && (ly >= -r_in - 0.10f);
        if (out_in_pipe) out_lat = (lx > ly) ? (sgn * ly) : (sgn * lx);
        if (lx >= r_in_s) {
            out_s = L_in - lx;
        } else if (ly >= r_in_s) {
            out_s = (L_in - r_in_s) + HALF_PI * r_in_s + (ly - r_in_s);
        } else {
            out_s = (L_in - r_in_s) + atan2f(fmaxf(r_in_s - lx, 0.0f), fmaxf(r_in_s - ly, 0.0f)) * r_in_s;
        }
    } else if (ptype < 5.5f) {
        const float cy5 = y0 + sgn * R_b, y_ret = y0 + 2.0f * sgn * R_b;
        const float ax_a = fminf(fmaxf(px, x_b), x_en + funnel);
        const float d2_a = (px - ax_a) * (px - ax_a) + (py - y0) * (py - y0);
        const float alpha5 = atan2f(fmaxf(-(px - x_b), 0.0f), -sgn * (py - cy5));
        const float s5a = sinf(alpha5), c5a = cosf(alpha5);
        const float ax_b = x_b - R_b * s5a, ay_b = cy5 - sgn * R_b * c5a;
        const float d2_b = (px - ax_b) * (px - ax_b) + (py - ay_b) * (py - ay_b);
        const float ax_c = fminf(fmaxf(px, x_b), x_b + L_ex);
        const float d2_c = (px - ax_c) * (px - ax_c) + (py - y_ret) * (py - y_ret);

        float qx = ax_a, qy = y0, nx = 0.0f, ny = 1.0f, bd2 = d2_a;
        if (d2_b < bd2) { qx = ax_b; qy = ay_b; nx = sgn * s5a; ny = c5a; bd2 = d2_b; }
        if (d2_c < bd2) { qx = ax_c; qy = y_ret; nx = 0.0f; ny = -1.0f; }
        const bool past_in = (px > x_en + funnel) && (d2_a <= d2_b) && (d2_a <= d2_c);
        const bool past_out = (px > x_b + L_ex) && (d2_c <= d2_a) && (d2_c <= d2_b);
        out_in_pipe = (!past_in) && (!past_out);
        if (out_in_pipe) out_lat = (px - qx) * nx + (py - qy) * ny;

        const float ax_au = fmaxf(px, x_b);
        const float d2_au = (px - ax_au) * (px - ax_au) + (py - y0) * (py - y0);
        const float d2_cu = (px - ax_au) * (px - ax_au) + (py - y_ret) * (py - y_ret);
        float sb = x_en - ax_au, bdu = d2_au;
        if (d2_b < bdu) { sb = L_in + alpha5 * R_b; bdu = d2_b; }
        if (d2_cu < bdu) { sb = L_in + PI * R_b + (ax_au - x_b); }
        out_s = sb;
    } else if (ptype < 6.5f) {
        const float L_tap = fmaxf(R_b, 0.10f);
        out_in_pipe = (px <= x_en + funnel) && (px >= x_b - L_tap - L_ex);
        if (out_in_pipe) out_lat = py - y0;
        out_s = x_en - px;
    } else if (ptype < 7.5f) {
        const float lx = px - x_b, ly = sgn * (py - y0), lx_en = x_en - x_b;
        const float L_mid = fmaxf(R_b, 0.50f), ly_half = 0.5f * L_mid;
        const float ux = -lx, uy = L_mid - ly;
        const bool act7a = (ly <= ly_half) && (lx <= lx_en + funnel) && (lx >= -r_in - 0.10f) && (ly >= -r_in - 0.10f);
        const bool act7b = (ly > ly_half) && (ux <= L_ex) && (ux >= -r_in - 0.10f) && (uy >= -r_in - 0.10f);
        out_in_pipe = act7a || act7b;
        if (act7a) out_lat = (lx > ly) ? (sgn * ly) : (sgn * lx);
        else if (act7b) out_lat = (uy > ux) ? (sgn * (-ux)) : (sgn * (-uy));

        const float s_c1_end = (L_in - r_in_s) + HALF_PI * r_in_s;
        if (ly <= ly_half) {
            if (lx >= r_in_s) out_s = L_in - lx;
            else if (ly >= r_in_s) out_s = s_c1_end + (ly - r_in_s);
            else out_s = (L_in - r_in_s) + atan2f(fmaxf(r_in_s - lx, 0.0f), fmaxf(r_in_s - ly, 0.0f)) * r_in_s;
        } else {
            const float s_c2_start = s_c1_end + (L_mid - 2.0f * r_in_s);
            if (uy >= r_in_s) out_s = s_c1_end + (ly - r_in_s);
            else if (ux >= r_in_s) out_s = s_c2_start + HALF_PI * r_in_s + (ux - r_in_s);
            else out_s = s_c2_start + atan2f(fmaxf(r_in_s - uy, 0.0f), fmaxf(r_in_s - ux, 0.0f)) * r_in_s;
        }
    } else if (ptype < 8.5f) {
        const float phi = fminf(fmaxf(ang, 0.1f), 1.35f);
        const float L_arc = phi * R_b;
        const float dx_a = R_b * sinf(phi), dy_a = R_b * (1.0f - cosf(phi));
        const float sx1 = fminf(fmaxf(px, x_b), x_en + funnel);
        const float d1 = (px - sx1) * (px - sx1) + (py - y0) * (py - y0);
        const float c1x = x_b, c1y = y0 + sgn * R_b;
        const float a1 = fminf(fmaxf(atan2f(-(px - c1x), -sgn * (py - c1y)), 0.0f), phi);
        const float s1a = sinf(a1), c1a = cosf(a1);
        const float sx2 = c1x - R_b * s1a, sy2 = c1y - sgn * R_b * c1a;
        const float d2 = (px - sx2) * (px - sx2) + (py - sy2) * (py - sy2);
        const float c2x = x_b - 2.0f * dx_a, c2y = y0 + sgn * (2.0f * dy_a - R_b);
        const float a2 = fminf(fmaxf(atan2f(px - c2x, sgn * (py - c2y)), -phi), phi);
        const float s2a = sinf(a2), c2a = cosf(a2);
        const float sx3 = c2x + R_b * s2a, sy3 = c2y + sgn * R_b * c2a;
        const float d3 = (px - sx3) * (px - sx3) + (py - sy3) * (py - sy3);
        const float c3x = x_b - 4.0f * dx_a, c3y = y0 + sgn * R_b;
        const float a3 = fminf(fmaxf(atan2f(-(px - c3x), -sgn * (py - c3y)), -phi), 0.0f);
        const float s3a = sinf(a3), c3a = cosf(a3);
        const float sx4 = c3x - R_b * s3a, sy4 = c3y - sgn * R_b * c3a;
        const float d4 = (px - sx4) * (px - sx4) + (py - sy4) * (py - sy4);
        const float sx5 = fminf(fmaxf(px, c3x - L_ex), c3x);
        const float d5 = (px - sx5) * (px - sx5) + (py - y0) * (py - y0);

        float qx = sx1, qy = y0, nx = 0.0f, ny = 1.0f, bd = d1;
        if (d2 < bd) { qx = sx2; qy = sy2; nx = sgn * s1a; ny = c1a; bd = d2; }
        if (d3 < bd) { qx = sx3; qy = sy3; nx = sgn * s2a; ny = c2a; bd = d3; }
        if (d4 < bd) { qx = sx4; qy = sy4; nx = sgn * s3a; ny = c3a; bd = d4; }
        if (d5 < bd) { qx = sx5; qy = y0; nx = 0.0f; ny = 1.0f; }
        const bool past_in = (px > x_en + funnel) && (d1 <= d2) && (d1 <= d3) && (d1 <= d4) && (d1 <= d5);
        const bool past_out = (px < c3x - L_ex) && (d5 <= d1) && (d5 <= d2) && (d5 <= d3) && (d5 <= d4);
        out_in_pipe = (!past_in) && (!past_out);
        if (out_in_pipe) out_lat = (px - qx) * nx + (py - qy) * ny;

        const float sx1u = fmaxf(px, x_b);
        const float d1u = (px - sx1u) * (px - sx1u) + (py - y0) * (py - y0);
        const float sx5u = fminf(px, c3x);
        const float d5u = (px - sx5u) * (px - sx5u) + (py - y0) * (py - y0);
        float sb = x_en - sx1u, bdu = d1u;
        if (d2 < bdu) { sb = L_in + a1 * R_b; bdu = d2; }
        if (d3 < bdu) { sb = L_in + L_arc + (phi - a2) * R_b; bdu = d3; }
        if (d4 < bdu) { sb = L_in + 3.0f * L_arc + (phi + a3) * R_b; bdu = d4; }
        if (d5u < bdu) { sb = L_in + 4.0f * L_arc + (c3x - sx5u); }
        out_s = sb;
    }
}

__device__ __forceinline__ float eval_cyl_dir_gap_f(
    const float dir[3], const float delta[3], const float a[3], const float b[3]
) {
    float len = norm3f(dir);
    if (len <= 1e-12f) return -1e30f;
    float inv = 1.0f / len;
    float n[3] = {dir[0] * inv, dir[1] * inv, dir[2] * inv};
    float da = fminf(fmaxf(dot3f(n, a), -1.0f), 1.0f);
    float db = fminf(fmaxf(dot3f(n, b), -1.0f), 1.0f);
    float cna[3], cnb[3];
    cross3f(n, a, cna); cross3f(n, b, cnb);
    float sa = fmaxf(sqrtf(fmaxf(1.0f - da * da, 0.0f)), norm3f(cna));
    float sb = fmaxf(sqrtf(fmaxf(1.0f - db * db, 0.0f)), norm3f(cnb));
    float sup_a = 0.006f * fabsf(da) + 0.018f * sa;
    float sup_b = 0.006f * fabsf(db) + 0.018f * sb;
    return fabsf(dot3f(n, delta)) - sup_a - sup_b;
}
// === ROM_HYPER_SPLICE_GEOM_END ===

__global__ void __launch_bounds__(256, 4) rom_eval_geom_clearance_kernel(
    int B,
    int compute_clearance,
    const float* __restrict__ x,           // [B, 10, 7]
    const float* __restrict__ pipe_cfg,    // [B, 12]
    const float* __restrict__ wall_cfg,    // [B, 5]
    const float* __restrict__ ground_geom, // [B, 5]
    const float* __restrict__ mounts,      // [10, 2, 3]
    bool* __restrict__ out_in_pipe,        // [B, 10]
    float* __restrict__ out_lat_off,       // [B, 10]
    float* __restrict__ out_arc_body,      // [B]
    float* __restrict__ out_zg_plates,     // [B, 10]
    float* __restrict__ out_clearance      // [B]
) {
    constexpr int WPB = 8;
    __shared__ float s_mounts[20][3];
    __shared__ float s_wc[WPB][20][3];
    __shared__ float s_wa[WPB][20][3];
    __shared__ float s_wscale[WPB][20];
    __shared__ uint8_t s_wvalid[WPB][20];
    __shared__ float s_pc[WPB][12];
    __shared__ float s_wc_cfg[WPB][5];
    __shared__ float s_gg[WPB][5];

    if (threadIdx.x < 60) {
        s_mounts[threadIdx.x / 3][threadIdx.x % 3] = mounts[threadIdx.x];
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int b = blockIdx.x * WPB + wid;
    if (b >= B) return;

    if (lane < 12) s_pc[wid][lane] = pipe_cfg[(int64_t)b * 12 + lane];
    if (lane < 5) {
        s_wc_cfg[wid][lane] = wall_cfg[(int64_t)b * 5 + lane];
        s_gg[wid][lane] = ground_geom[(int64_t)b * 5 + lane];
    }
    __syncwarp();

    float arc_contrib = 0.0f;
    if (lane < NUM_PLATES) {
        const int p = lane;
        const float* xp = x + ((int64_t)b * NUM_PLATES + p) * 7;
        const float px = xp[0], py = xp[1], pz = xp[2];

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
            float Rp[9];
            qmatf(xp + 3, Rp);
            float ax[3] = {Rp[1], Rp[4], Rp[7]};
            float ax_n = norm3f(ax);
            bool ax_ok = isfinite(ax[0]) && isfinite(ax[1]) && isfinite(ax[2]) && (fabsf(ax_n - 1.0f) <= 1e-5f);
            float inv_ax = 1.0f / fmaxf(ax_n, 1e-12f);
            ax[0] *= inv_ax; ax[1] *= inv_ax; ax[2] *= inv_ax;
            #pragma unroll
            for (int side = 0; side < 2; ++side) {
                int w = 2 * p + side;
                const float* m = s_mounts[w];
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

    // Reduce arc_body across warp
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) arc_contrib += __shfl_down_sync(0xFFFFFFFFu, arc_contrib, off);
    if (lane == 0) out_arc_body[b] = arc_contrib;

    if (!compute_clearance) return;
    __syncwarp();

    // All 32 lanes cooperate across all 180 cross-plate wheel pairs (~6 pairs/lane!)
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

        // Fast exact check: evaluate all 7 separating axes (mirrors wheel_envelope.py bit-for-bit!)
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
// Kernel 4: Fused Post-Step (BodyVel + EMAs + Guards + Reward + History + Priv + Est)
//           Replaces ~120 Python/PyTorch kernels (~6-10 ms) with 1 launch (~0.12 ms)!
// ---------------------------------------------------------------------------

// === ROM_HYPER_SPLICE_POST_START ===
__device__ __forceinline__ float smooth_abs_f(float x) {
    return hypotf(x, 5e-4f) - 5e-4f;
}

__device__ __forceinline__ float clean_f(float x) {
    return isfinite(x) ? x : 0.0f;
}
// === ROM_HYPER_SPLICE_POST_END ===

__global__ void __launch_bounds__(256, 4) rom_post_step_kernel(
    int B,
    int H_len,
    int frame_size,
    int priv_size,
    int include_q_err,
    int has_clutch_drag,
    int64_t episode_policy_steps,
    int64_t command_switch_steps,
    const float* __restrict__ cfg,            // [63] packed AutonomousRewardConfig + hw/task constants
    const float* __restrict__ angle_scale,    // [14]
    // Physics & step inputs
    const float* __restrict__ x0,             // [B, 10, 3]
    const float* __restrict__ x,              // [B, 10, 7]
    const float* __restrict__ v,              // [B, 10, 6]
    const float* __restrict__ servo,          // [B, 10]
    const float* __restrict__ old_servo_act,  // [B, 10]
    const float* __restrict__ servo_targets,  // [B, 10]
    const float* __restrict__ old_servo_tgt,  // [B, 10]
    const float* __restrict__ yaw_targets,    // [B, 4]
    const float* __restrict__ old_yaw_tgt,    // [B, 4]
    const float* __restrict__ q,              // [B, 4]
    const float* __restrict__ old_q,          // [B, 4]
    const float* __restrict__ phys_act,       // [B, 14]
    const float* __restrict__ packet,         // [B, 20]
    const float* __restrict__ dq,             // [B, 14]
    const float* __restrict__ telemetry,      // [B, 8]
    const bool* __restrict__ in_p_mat,        // [B, 10]
    const float* __restrict__ lat_off,        // [B, 10]
    const float* __restrict__ arc_now,        // [B]
    const float* __restrict__ zg_plates,      // [B, 10]
    const float* __restrict__ clearance,      // [B]
    const float* __restrict__ tension,        // [B, 20]
    const float* __restrict__ support,        // [B, 20]
    const float* __restrict__ last_slip,      // [B, 20, 2]
    const float* __restrict__ last_yaw_t,     // [B, 4]
    const float* __restrict__ cmd,            // [B, 3]
    const float* __restrict__ dr_params,      // [B, 4]
    const float* __restrict__ pipe_cfg,       // [B, 12]
    const float* __restrict__ wall_cfg,       // [B, 5]
    const float* __restrict__ env_terrain,    // [B, 5]
    const float* __restrict__ env_dynamics,   // [B, 8]
    const float* __restrict__ rayleigh_beta,  // [B]
    const float* __restrict__ ground_geom,    // [B, 5]
    // Persistent env tracking buffers (updated in-place)
    int64_t* __restrict__ step_count,         // [B]
    float* __restrict__ prev_action,          // [B, 14]
    float* __restrict__ prev_action_delta,    // [B, 14]
    float* __restrict__ last_body_vel,        // [B, 3]
    float* __restrict__ filtered_vel,         // [B, 3]
    float* __restrict__ long_filtered_vel,    // [B, 3]
    float* __restrict__ long_mean_yaw,        // [B, 4]
    float* __restrict__ prev_pipe_arc,        // [B]
    float* __restrict__ last_v_arc,           // [B]
    float* __restrict__ filtered_v_arc,       // [B]
    float* __restrict__ wall_ema,             // [B]
    float* __restrict__ wall_signed_ema,      // [B]
    float* __restrict__ last_wall_max,        // [B]
    float* __restrict__ last_wall_mean,       // [B]
    float* __restrict__ last_strip_wall_mean, // [B]
    float* __restrict__ last_min_strip_z,     // [B]
    float* __restrict__ last_clearance,       // [B]
    float* __restrict__ last_slip_scalar,     // [B]
    float* __restrict__ history,              // [B, H_len, frame_size]
    // Outputs
    float* __restrict__ out_terminal_obs,     // [B, H_len, frame_size]
    float* __restrict__ out_terminal_priv,    // [B, priv_size]
    float* __restrict__ out_terminal_est,     // [B, 7]
    float* __restrict__ out_reward,           // [B]
    bool* __restrict__ out_terminated,        // [B]
    bool* __restrict__ out_truncated,         // [B]
    bool* __restrict__ out_guards,            // [B, 5]
    float* __restrict__ out_info_scalars,     // [B, 6]
    int32_t* __restrict__ out_flags           // [2]: [any_switch, any_done]
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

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

    // 2. Body velocity (exact mirror of UnifiedSerpWormEnv.body_velocity)
    const float* x0b = x0 + (int64_t)b * 30;
    const float* xb = x + (int64_t)b * 70;
    const float* vb = v + (int64_t)b * 60;

    float ax0x = x0b[9 * 3 + 0] - x0b[0], ax0y = x0b[9 * 3 + 1] - x0b[1];
    float n0 = fmaxf(hypotf(ax0x, ax0y), 1e-9f);
    ax0x /= n0; ax0y /= n0;

    float ax1x = xb[9 * 7 + 0] - xb[0], ax1y = xb[9 * 7 + 1] - xb[1];
    float n1 = fmaxf(hypotf(ax1x, ax1y), 1e-9f);
    ax1x /= n1; ax1y /= n1;

    float fx = ax0x + ax1x, fy = ax0y + ax1y;
    float nf = fmaxf(hypotf(fx, fy), 1e-9f);
    fx /= nf; fy /= nf;

    float mean0x = 0.0f, mean0y = 0.0f, mean1x = 0.0f, mean1y = 0.0f;
    #pragma unroll
    for (int p = 0; p < 10; ++p) {
        mean0x += x0b[p * 3 + 0]; mean0y += x0b[p * 3 + 1];
        mean1x += xb[p * 7 + 0];  mean1y += xb[p * 7 + 1];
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

    const float* sv_cur = servo + (int64_t)b * 10;
    const float* sv_old = old_servo_act + (int64_t)b * 10;
    const float* sv_tgt = servo_targets + (int64_t)b * 10;
    const float* sv_otgt = old_servo_tgt + (int64_t)b * 10;
    const float* y_tgt = yaw_targets + (int64_t)b * 4;
    const float* y_otgt = old_yaw_tgt + (int64_t)b * 4;
    const float* qb = q + (int64_t)b * 4;
    const float* oqb = old_q + (int64_t)b * 4;
    float* lmy = long_mean_yaw + (int64_t)b * 4;

    float rate_sq = 0.0f, ten_act = 0.0f, stop_ten_sq = 0.0f;
    const float inv_half_s = 2.0f / s_span;
    const float sv_neut = cfg[61];
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        float ds = (sv_tgt[i] - sv_otgt[i]) * inv_half_s;
        rate_sq += ds * ds;
        ten_act += fabsf(sv_cur[i] - sv_old[i]);
        float st = (sv_cur[i] - sv_neut) * inv_half_s;
        stop_ten_sq += st * st;
    }
    ten_act = (ten_act * 0.1f) / fmaxf(0.15f * s_span, 1e-3f);
    stop_ten_sq *= 0.1f;

    float yaw_act = 0.0f, lmy_sq = 0.0f, ya_sq = 0.0f, q_sq_sum = 0.0f, max_abs_q = 0.0f;
    const float inv_y = 1.0f / y_span;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float dy = (y_tgt[j] - y_otgt[j]) * inv_y;
        rate_sq += dy * dy;
        float qj = qb[j];
        yaw_act += fabsf(qj - oqb[j]);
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

    // Wheel support, slip, contact_frac
    const float* sup_b = support + (int64_t)b * 20;
    const float* slp_b = last_slip + (int64_t)b * 40;
    float slip_sum = 0.0f, slip_mag_p[10];
    int act_cnt = 0;
    #pragma unroll
    for (int p = 0; p < 10; ++p) {
        float sm0 = hypotf(slp_b[(2 * p) * 2 + 0], slp_b[(2 * p) * 2 + 1]);
        float sm1 = hypotf(slp_b[(2 * p + 1) * 2 + 0], slp_b[(2 * p + 1) * 2 + 1]);
        slip_mag_p[p] = 0.5f * (sm0 + sm1);
        if (sup_b[2 * p] > 1e-6f) { slip_sum += sm0; ++act_cnt; }
        if (sup_b[2 * p + 1] > 1e-6f) { slip_sum += sm1; ++act_cnt; }
    }
    const float contact_frac = (float)act_cnt * 0.05f;
    const float slip = slip_sum / (float)(act_cnt > 0 ? act_cnt : 1);
    last_slip_scalar[b] = slip;

    // Plate R22, gaps, stop_force_max, finite check, pipe membership
    const float* zg_b = zg_plates + (int64_t)b * 10;
    const bool* ip_b = in_p_mat + (int64_t)b * 10;
    const float* lo_b = lat_off + (int64_t)b * 10;
    float R22[10], gap_s[5];
    float upright_err = 0.0f, min_R22 = 1e30f, min_h = 1e30f;
    bool finite_ok = true;
    int inp_cnt = 0;
    float lat_sum = 0.0f;

    #pragma unroll
    for (int p = 0; p < 10; ++p) {
        const float* xp = xb + p * 7;
        const float* vp = vb + p * 6;
        #pragma unroll
        for (int k = 0; k < 7; ++k) finite_ok = finite_ok && isfinite(xp[k]);
        #pragma unroll
        for (int k = 0; k < 6; ++k) finite_ok = finite_ok && isfinite(vp[k]);
        float r22 = 1.0f - 2.0f * (xp[3] * xp[3] + xp[4] * xp[4]);
        R22[p] = r22;
        upright_err += fmaxf(1.0f - r22, 0.0f);
        min_R22 = fminf(min_R22, r22);
        min_h = fminf(min_h, xp[2] - zg_b[p]);
        if (ip_b[p]) ++inp_cnt;
        lat_sum += lo_b[p];
    }
    upright_err *= 0.1f;

    float stop_force_max = 0.0f;
    const float stop_gap_m = cfg[55];
    #pragma unroll
    for (int s = 0; s < 5; ++s) {
        const float* xa = xb + (2 * s) * 7;
        const float* xbp = xb + (2 * s + 1) * 7;
        float qx = xa[3], qy = xa[4], qz = xa[5], qw = xa[6];
        float r00 = 1.0f - 2.0f * (qy * qy + qz * qz);
        float r10 = 2.0f * (qx * qy + qw * qz);
        float r20 = 2.0f * (qx * qz - qw * qy);
        float g = (xbp[0] - xa[0]) * (-r00) + (xbp[1] - xa[1]) * (-r10) + (xbp[2] - xa[2]) * (-r20);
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
    if (sw) atomicOr(&out_flags[0], 1);
    if (done) atomicOr(&out_flags[1], 1);

    // 4. Exact autonomous_phase_reward (mirrors rewards.py lines 407-560 bit-for-bit!)
    const bool in_pipe_now = (inp_cnt > 0);
    const float* pc_b = pipe_cfg + (int64_t)b * 12;
    const bool free_heading = (pc_b[0] > 1.5f) && (pc_b[10] > 0.0f) && in_pipe_now;
    const float* cb = cmd + (int64_t)b * 3;
    const float vx_cmd = cb[0], wz_cmd = cb[1], stop_flag = cb[2];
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

    // 5. Shift history left by 1 frame & append new normalized frame + copy into out_terminal_obs
    float* hist_b = history + (int64_t)b * H_len * frame_size;
    float* tobs_b = out_terminal_obs + (int64_t)b * H_len * frame_size;
    for (int t = 0; t < H_len - 1; ++t) {
        const float* src = hist_b + (t + 1) * frame_size;
        float* dst_h = hist_b + t * frame_size;
        float* dst_o = tobs_b + t * frame_size;
        for (int f = 0; f < frame_size; ++f) {
            float val = src[f];
            dst_h[f] = val;
            dst_o[f] = val;
        }
    }
    float* fr_h = hist_b + (H_len - 1) * frame_size;
    float* fr_o = tobs_b + (H_len - 1) * frame_size;
    const float* pkt_b = packet + (int64_t)b * 20;
    const float* dq_b = dq + (int64_t)b * 14;
    int fi = 0;
    #pragma unroll
    for (int i = 0; i < 14; ++i) {
        float val = clean_f(pkt_b[i] / angle_scale[i]);
        fr_h[fi] = val; fr_o[fi] = val; ++fi;
    }
    #pragma unroll
    for (int i = 0; i < 14; ++i) {
        float val = clean_f(fminf(fmaxf(dq_b[i] / 3.0f, -3.0f), 3.0f));
        fr_h[fi] = val; fr_o[fi] = val; ++fi;
    }
    if (include_q_err) {
        #pragma unroll
        for (int i = 0; i < 14; ++i) {
            float tgt_i = (i < 10) ? sv_tgt[i] : y_tgt[i - 10];
            float val = clean_f(fminf(fmaxf((tgt_i - pkt_b[i]) / angle_scale[i], -2.0f), 2.0f));
            fr_h[fi] = val; fr_o[fi] = val; ++fi;
        }
    }
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        float val = clean_f(pkt_b[14 + i]);
        fr_h[fi] = val; fr_o[fi] = val; ++fi;
    }
    #pragma unroll
    for (int i = 0; i < 14; ++i) {
        float val = clean_f(pa_in[i]);
        fr_h[fi] = val; fr_o[fi] = val; ++fi;
    }
    const float vx_scale = cfg[56], wz_scale = cfg[57];
    {
        float c0 = clean_f(vx_cmd / vx_scale);
        float c1 = clean_f(wz_cmd / wz_scale);
        float c2 = clean_f(stop_flag);
        fr_h[fi] = c0; fr_o[fi] = c0; ++fi;
        fr_h[fi] = c1; fr_o[fi] = c1; ++fi;
        fr_h[fi] = c2; fr_o[fi] = c2; ++fi;
    }

    // 6. Write out_terminal_est [B, 7]
    const float* terr_b = env_terrain + (int64_t)b * 5;
    const float* dyn_b = env_dynamics + (int64_t)b * 8;
    float* est_b = out_terminal_est + (int64_t)b * 7;
    est_b[0] = clean_f(fminf(fmaxf(vx / vx_scale, -3.0f), 3.0f));
    est_b[1] = clean_f(fminf(fmaxf(fv[1] / 0.04f, -3.0f), 3.0f));
    est_b[2] = clean_f(fminf(fmaxf(fv[2] / wz_scale, -3.0f), 3.0f));
    est_b[3] = clean_f(fminf(fmaxf(w_ema / 4.0f, 0.0f), 1.0f));
    est_b[4] = clean_f(fminf(fmaxf(ws_ema / 4.0f, -1.0f), 1.0f));
    float terr_drag = has_clutch_drag
        ? fminf(fmaxf(((terr_b[0] + dyn_b[7] / 0.0243f) - 0.055f) / 0.25f, 0.0f), 1.0f)
        : fminf(fmaxf((terr_b[0] - cfg[59]) / cfg[60], 0.0f), 1.0f);
    est_b[5] = clean_f(terr_drag);
    est_b[6] = clean_f(fminf(fmaxf(slip / 0.08f, 0.0f), 1.0f));

    // 7. Write out_terminal_priv [B, 108 or 109]
    float* pr = out_terminal_priv + (int64_t)b * priv_size;
    pr[0] = clean_f(bv0 / vx_scale);
    pr[1] = clean_f(bv1 / 0.02f);
    pr[2] = clean_f(bv2 / wz_scale);
    pr[3] = clean_f(fv[0] / vx_scale);
    pr[4] = clean_f(fv[1] / 0.02f);
    pr[5] = clean_f(fv[2] / wz_scale);
    pr[6] = clean_f((fv[0] - vx_cmd) / vx_scale);
    pr[7] = clean_f(fv[1] / 0.02f);
    pr[8] = clean_f((fv[2] - wz_cmd) / wz_scale);
    #pragma unroll
    for (int p = 0; p < 10; ++p) {
        pr[9 + p] = clean_f((xb[p * 7 + 2] - zg_b[p] - 0.133f) / 0.05f);
        pr[19 + p] = clean_f(R22[p]);
        pr[74 + p] = clean_f(slip_mag_p[p] / 0.05f);
    }
    #pragma unroll
    for (int s = 0; s < 5; ++s) pr[29 + s] = clean_f((gap_s[s] - 0.100f) / 0.03f);
    const float* ten_b = tension + (int64_t)b * 20;
    #pragma unroll
    for (int i = 0; i < 20; ++i) {
        pr[34 + i] = clean_f(ten_b[i] / 15.0f);
        pr[54 + i] = clean_f(sup_b[i] / 5.0f);
    }
    pr[84] = clean_f((clr_b - 0.01f) / 0.01f);
    const float* lyt_b = last_yaw_t + (int64_t)b * 4;
    float ytrq_rms = sqrtf(0.25f * (lyt_b[0]*lyt_b[0] + lyt_b[1]*lyt_b[1] + lyt_b[2]*lyt_b[2] + lyt_b[3]*lyt_b[3])) / fmaxf(cfg[58], 0.1f);
    pr[85] = clean_f(ytrq_rms);
    const float* dr_b = dr_params + (int64_t)b * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) pr[86 + i] = clean_f(dr_b[i]);
    pr[90] = clean_f(lfv[0] / vx_scale);
    pr[91] = clean_f(lfv[1] / 0.02f);
    pr[92] = clean_f(lfv[2] / wz_scale);
    pr[93] = clean_f(fminf(fmaxf(w_max / 10.0f, 0.0f), 3.0f));
    pr[94] = clean_f(fminf(fmaxf(w_ema / 10.0f, 0.0f), 3.0f));
    pr[95] = clean_f(fminf(fmaxf(ws_ema / 10.0f, -3.0f), 3.0f));
    pr[96] = clean_f((float)inp_cnt * 0.1f);
    const float* wc_b = wall_cfg + (int64_t)b * 5;
    const bool use_pc = (pc_b[0] > 0.5f) && (pc_b[10] > 0.0f);
    const float y_allow_n = use_pc
        ? fminf(fmaxf((pc_b[2] - 0.095f) / 0.05f, 0.0f), 2.0f)
        : ((wc_b[4] > 0.0f) ? fminf(fmaxf(wc_b[1] / 0.05f, 0.0f), 2.0f) : 2.0f);
    pr[97] = clean_f(y_allow_n);
    pr[98] = clean_f(terr_b[0] / 0.25f);
    pr[99] = clean_f(terr_b[3] / 800.0f);
    pr[100] = in_pipe_now ? 1.0f : 0.0f;
    pr[101] = in_pipe_now ? clean_f(fminf(fmaxf((lat_sum * 0.1f) / 0.05f, -2.0f), 2.0f)) : 0.0f;
    pr[102] = clean_f(dyn_b[0] / 0.30f);
    pr[103] = clean_f(dyn_b[3] / 0.35f);
    pr[104] = clean_f(dyn_b[5] / 0.20f);
    pr[105] = clean_f((rayleigh_beta[b] - 0.0005f) / 0.001f);
    const float* gg_b = ground_geom + (int64_t)b * 5;
    pr[106] = clean_f(gg_b[0] / 0.10f);
    pr[107] = clean_f(gg_b[1] / 0.10f);
    if (has_clutch_drag && priv_size > 108) {
        pr[108] = clean_f(dyn_b[7] / 0.004f);
    }

    // 8. Pack sanitized scalar info fields [yaw_rms_deg, max_yaw_deg, ten_act, slip, ratchet_lock_pct, power_w]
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
// Kernel 5: Fused Masked State & Telemetry Reset (replaces ~35 masked kernels!)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 4) rom_reset_state_kernel(
    int B,
    float servo_neutral,
    const bool* __restrict__ mask,
    // Reference initial single-env tensors (stride 0 across envs)
    const float* __restrict__ init_x,         // [70]
    const float* __restrict__ init_v,         // [60]
    const float* __restrict__ init_servo,     // [10]
    const float* __restrict__ init_spin,      // [20]
    const float* __restrict__ init_angle,     // [20]
    const float* __restrict__ init_memory,    // [60]
    const float* __restrict__ init_rplay,     // [20]
    const float* __restrict__ init_sink,      // [20]
    const float* __restrict__ init_tension,   // [20]
    const float* __restrict__ init_support,   // [20]
    // Mutable physics state buffers
    float* __restrict__ x, float* __restrict__ v,
    float* __restrict__ servo, float* __restrict__ target, float* __restrict__ yaw,
    float* __restrict__ spin, float* __restrict__ angle, float* __restrict__ memory,
    float* __restrict__ rplay, float* __restrict__ sink,
    float* __restrict__ tension, float* __restrict__ support,
    float* __restrict__ last_wall, float* __restrict__ last_strip_wall, float* __restrict__ last_strip_minz,
    float* __restrict__ last_slip, float* __restrict__ last_yaw_t,
    // Mutable env tracking buffers
    float* __restrict__ servo_targets, float* __restrict__ yaw_targets,
    float* __restrict__ prev_action, float* __restrict__ prev_action_delta,
    float* __restrict__ filtered_vel, float* __restrict__ long_filtered_vel,
    float* __restrict__ long_mean_yaw, float* __restrict__ last_body_vel,
    float* __restrict__ wall_ema, float* __restrict__ wall_signed_ema,
    float* __restrict__ last_wall_max, float* __restrict__ last_wall_mean,
    float* __restrict__ last_strip_wall_mean, float* __restrict__ last_slip_scalar,
    float* __restrict__ filtered_v_arc, float* __restrict__ last_v_arc,
    float* __restrict__ last_min_strip_z, float* __restrict__ last_clearance,
    int64_t* __restrict__ step_count
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || !mask[b]) return;

    float* xb = x + (int64_t)b * 70;
    for (int i = 0; i < 70; ++i) xb[i] = init_x[i];
    float* vb = v + (int64_t)b * 60;
    float* mb = memory + (int64_t)b * 60;
    for (int i = 0; i < 60; ++i) { vb[i] = init_v[i]; mb[i] = init_memory[i]; }
    for (int i = 0; i < 20; ++i) {
        int64_t gi = (int64_t)b * 20 + i;
        spin[gi] = init_spin[i]; angle[gi] = init_angle[i];
        rplay[gi] = init_rplay[i]; sink[gi] = init_sink[i];
        tension[gi] = init_tension[i]; support[gi] = init_support[i];
        last_slip[gi * 2 + 0] = 0.0f; last_slip[gi * 2 + 1] = 0.0f;
    }
    for (int i = 0; i < 10; ++i) {
        int64_t gi = (int64_t)b * 10 + i;
        servo[gi] = init_servo[i];
        target[gi] = servo_neutral;
        servo_targets[gi] = servo_neutral;
        last_wall[gi] = 0.0f;
    }
    for (int i = 0; i < 5; ++i) {
        int64_t gi = (int64_t)b * 5 + i;
        last_strip_wall[gi] = 0.0f;
        last_strip_minz[gi] = 1.0f;
    }
    for (int i = 0; i < 4; ++i) {
        int64_t gi = (int64_t)b * 4 + i;
        yaw[gi] = 0.0f; yaw_targets[gi] = 0.0f; last_yaw_t[gi] = 0.0f; long_mean_yaw[gi] = 0.0f;
    }
    for (int i = 0; i < 14; ++i) {
        int64_t gi = (int64_t)b * 14 + i;
        prev_action[gi] = 0.0f; prev_action_delta[gi] = 0.0f;
    }
    for (int i = 0; i < 3; ++i) {
        int64_t gi = (int64_t)b * 3 + i;
        filtered_vel[gi] = 0.0f; long_filtered_vel[gi] = 0.0f; last_body_vel[gi] = 0.0f;
    }
    wall_ema[b] = 0.0f; wall_signed_ema[b] = 0.0f;
    last_wall_max[b] = 0.0f; last_wall_mean[b] = 0.0f; last_strip_wall_mean[b] = 0.0f;
    last_slip_scalar[b] = 0.0f; filtered_v_arc[b] = 0.0f; last_v_arc[b] = 0.0f;
    last_min_strip_z[b] = 0.05f; last_clearance[b] = 0.03f;
    step_count[b] = 0;
}

// ---------------------------------------------------------------------------
// Kernel 6: Fused Masked Reset Finalize (align_pose_to_ground + pipe geom +
//           sensors + history/obs + priv + est in-place ONLY where mask[b]!)
// ---------------------------------------------------------------------------

__global__ void __launch_bounds__(256, 4) rom_reset_finalize_kernel(
    int B,
    int H_len,
    int frame_size,
    int priv_size,
    int include_q_err,
    int has_clutch_drag,
    const float* __restrict__ cfg,          // [63] same packed config as post_step
    const float* __restrict__ angle_scale,  // [14]
    const bool* __restrict__ mask,          // [B]
    const float* __restrict__ sensor_noise, // [B, 20] or nullptr
    float* __restrict__ x,                  // [B, 10, 7] (aligned in-place)
    const float* __restrict__ v,            // [B, 10, 6]
    const float* __restrict__ servo,        // [B, 10]
    const float* __restrict__ servo_targets,// [B, 10]
    const float* __restrict__ yaw_targets,  // [B, 4]
    const float* __restrict__ tension,      // [B, 20]
    const float* __restrict__ support,      // [B, 20]
    const float* __restrict__ cmd,          // [B, 3]
    const float* __restrict__ dr_params,    // [B, 4]
    const float* __restrict__ pipe_cfg,     // [B, 12]
    const float* __restrict__ wall_cfg,     // [B, 5]
    const float* __restrict__ env_terrain,  // [B, 5]
    const float* __restrict__ env_dynamics, // [B, 8]
    const float* __restrict__ rayleigh_beta,// [B]
    const float* __restrict__ ground_geom,  // [B, 5]
    const float* __restrict__ joint_bias,   // [B, 14]
    const float* __restrict__ gyro_bias,    // [B, 3]
    const float* __restrict__ gravity_rot,  // [B, 3, 3]
    // Updated in-place ONLY where mask[b] == true
    float* __restrict__ prev_pipe_arc,      // [B]
    bool* __restrict__ last_in_pipe,        // [B]
    float* __restrict__ delayed_raw,        // [B, 20]
    float* __restrict__ prev_angles,        // [B, 14]
    float* __restrict__ dq,                 // [B, 14]
    float* __restrict__ last_q,             // [B, 4]
    float* __restrict__ history,            // [B, H_len, frame_size]
    float* __restrict__ out_obs,            // [B, H_len, frame_size]
    float* __restrict__ out_priv,           // [B, priv_size]
    float* __restrict__ out_est             // [B, 7]
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || !mask[b]) return;

    float* xb = x + (int64_t)b * 70;
    const float* gg = ground_geom + (int64_t)b * 5;

    // 1. Exact align_pose_to_ground(mask)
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
        float pr[3]; qrotf(qs, rel, pr);
        xp[0] = pr[0] + com[0]; xp[1] = pr[1] + com[1]; xp[2] = pr[2] + com[2] + z_lift;
        float qn[4]; qmulf(qs, xp + 3, qn);
        float inv_n = rsqrtf(fmaxf(qn[0]*qn[0] + qn[1]*qn[1] + qn[2]*qn[2] + qn[3]*qn[3], 1e-24f));
        xp[3] = qn[0] * inv_n; xp[4] = qn[1] * inv_n; xp[5] = qn[2] * inv_n; xp[6] = qn[3] * inv_n;
        qmatf(xp + 3, Rp[p]);
    }

    // 2. Pipe membership, arc progress, and ground height
    const float* pc_b = pipe_cfg + (int64_t)b * 12;
    const float* wc_b = wall_cfg + (int64_t)b * 5;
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
        eval_plate_pipe_mem_and_arc_f(px, py, pc_b, wc_b, inp, lat, s_p);
        if (inp) ++inp_cnt;
        lat_sum += lat;
        arc_body += ((p >= 7) ? (0.065f + 0.35f / 3.0f) : 0.065f) * s_p;
    }
    const bool in_pipe0 = (inp_cnt > 0);
    prev_pipe_arc[b] = arc_body;
    last_in_pipe[b] = in_pipe0;

    // 3. Initial sensors (reset_mask=True -> packet=raw, dq=0, prev_angles=raw[:14], delayed_raw=raw)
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
    const float* sv_b = servo + (int64_t)b * 10;
    const float* jb_b = joint_bias + (int64_t)b * 14;
    const float* gb_b = gyro_bias + (int64_t)b * 3;
    const float* gr_b = gravity_rot + (int64_t)b * 9;
    const float* w4 = v + ((int64_t)b * 10 + 4) * 6 + 3;
    const float* R4 = Rp[4];
    const float* n_b = sensor_noise ? (sensor_noise + (int64_t)b * 20) : nullptr;
    float raw[20];
    #pragma unroll
    for (int i = 0; i < 10; ++i) raw[i] = sv_b[i] + jb_b[i];
    #pragma unroll
    for (int j = 0; j < 4; ++j) raw[10 + j] = q_rst[j] + jb_b[10 + j];
    #pragma unroll
    for (int ax = 0; ax < 3; ++ax) {
        float flp = (ax < 2) ? -1.0f : 1.0f;
        raw[14 + ax] = (R4[0 * 3 + ax] * w4[0] + R4[1 * 3 + ax] * w4[1] + R4[2 * 3 + ax] * w4[2]) * flp + gb_b[ax];
    }
    {
        float base_g[3] = {R4[6], R4[7], -R4[8]};
        #pragma unroll
        for (int ax = 0; ax < 3; ++ax) {
            raw[17 + ax] = gr_b[ax * 3 + 0] * base_g[0] + gr_b[ax * 3 + 1] * base_g[1] + gr_b[ax * 3 + 2] * base_g[2];
        }
    }
    #pragma unroll
    for (int i = 0; i < 20; ++i) {
        if (n_b) raw[i] += n_b[i];
        delayed_raw[(int64_t)b * 20 + i] = raw[i];
    }
    #pragma unroll
    for (int i = 0; i < 14; ++i) {
        prev_angles[(int64_t)b * 14 + i] = raw[i];
        dq[(int64_t)b * 14 + i] = 0.0f;
    }

    // 4. Build initial frame & replicate across ALL H_len history slots + out_obs
    const float* sv_tgt = servo_targets + (int64_t)b * 10;
    const float* y_tgt = yaw_targets + (int64_t)b * 4;
    const float* cb = cmd + (int64_t)b * 3;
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
            float tgt_i = (i < 10) ? sv_tgt[i] : y_tgt[i - 10];
            fr[fi++] = fminf(fmaxf((tgt_i - raw[i]) / angle_scale[i], -2.0f), 2.0f);
        }
    }
    #pragma unroll
    for (int i = 0; i < 6; ++i) fr[fi++] = raw[14 + i];
    #pragma unroll
    for (int i = 0; i < 14; ++i) fr[fi++] = 0.0f;
    fr[fi++] = cb[0] / vx_scale;
    fr[fi++] = cb[1] / wz_scale;
    fr[fi++] = cb[2];

    float* hist_b = history + (int64_t)b * H_len * frame_size;
    float* obs_b = out_obs + (int64_t)b * H_len * frame_size;
    for (int t = 0; t < H_len; ++t) {
        for (int f = 0; f < frame_size; ++f) {
            hist_b[t * frame_size + f] = fr[f];
            obs_b[t * frame_size + f] = fr[f];
        }
    }

    // 5. Build initial out_est [B, 7] (velocities, walls, slip are all 0 on reset)
    const float* terr_b = env_terrain + (int64_t)b * 5;
    const float* dyn_b = env_dynamics + (int64_t)b * 8;
    float* est_b = out_est + (int64_t)b * 7;
    est_b[0] = 0.0f; est_b[1] = 0.0f; est_b[2] = 0.0f;
    est_b[3] = 0.0f; est_b[4] = 0.0f;
    est_b[5] = has_clutch_drag
        ? fminf(fmaxf(((terr_b[0] + dyn_b[7] / 0.0243f) - 0.055f) / 0.25f, 0.0f), 1.0f)
        : fminf(fmaxf((terr_b[0] - cfg[59]) / cfg[60], 0.0f), 1.0f);
    est_b[6] = 0.0f;

    // 6. Build initial out_priv [B, 108/109]
    float* pr = out_priv + (int64_t)b * priv_size;
    pr[0] = 0.0f; pr[1] = 0.0f; pr[2] = 0.0f;
    pr[3] = 0.0f; pr[4] = 0.0f; pr[5] = 0.0f;
    pr[6] = -cb[0] / vx_scale; pr[7] = 0.0f; pr[8] = -cb[1] / wz_scale;
    #pragma unroll
    for (int p = 0; p < 10; ++p) {
        pr[9 + p] = (xb[p * 7 + 2] - zg_p[p] - 0.133f) / 0.05f;
        pr[19 + p] = Rp[p][8];
        pr[74 + p] = 0.0f;
    }
    #pragma unroll
    for (int s = 0; s < 5; ++s) {
        const float* xa = xb + (2 * s) * 7;
        const float* xbp = xb + (2 * s + 1) * 7;
        const float* Ra = Rp[2 * s];
        float g = (xbp[0] - xa[0]) * (-Ra[0]) + (xbp[1] - xa[1]) * (-Ra[3]) + (xbp[2] - xa[2]) * (-Ra[6]);
        pr[29 + s] = (g - 0.100f) / 0.03f;
    }
    const float* ten_b = tension + (int64_t)b * 20;
    const float* sup_b = support + (int64_t)b * 20;
    #pragma unroll
    for (int i = 0; i < 20; ++i) {
        pr[34 + i] = ten_b[i] / 15.0f;
        pr[54 + i] = sup_b[i] / 5.0f;
    }
    pr[84] = (0.03f - 0.01f) / 0.01f;
    pr[85] = 0.0f;
    const float* dr_b = dr_params + (int64_t)b * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) pr[86 + i] = dr_b[i];
    pr[90] = 0.0f; pr[91] = 0.0f; pr[92] = 0.0f;
    pr[93] = 0.0f; pr[94] = 0.0f; pr[95] = 0.0f;
    pr[96] = (float)inp_cnt * 0.1f;
    const bool use_pc = (pc_b[0] > 0.5f) && (pc_b[10] > 0.0f);
    pr[97] = use_pc
        ? fminf(fmaxf((pc_b[2] - 0.095f) / 0.05f, 0.0f), 2.0f)
        : ((wc_b[4] > 0.0f) ? fminf(fmaxf(wc_b[1] / 0.05f, 0.0f), 2.0f) : 2.0f);
    pr[98] = terr_b[0] / 0.25f;
    pr[99] = terr_b[3] / 800.0f;
    pr[100] = in_pipe0 ? 1.0f : 0.0f;
    pr[101] = in_pipe0 ? fminf(fmaxf((lat_sum * 0.1f) / 0.05f, -2.0f), 2.0f) : 0.0f;
    pr[102] = dyn_b[0] / 0.30f;
    pr[103] = dyn_b[3] / 0.35f;
    pr[104] = dyn_b[5] / 0.20f;
    pr[105] = (rayleigh_beta[b] - 0.0005f) / 0.001f;
    pr[106] = gg[0] / 0.10f;
    pr[107] = gg[1] / 0.10f;
    if (has_clutch_drag && priv_size > 108) {
        pr[108] = dyn_b[7] / 0.004f;
    }
}

// ---------------------------------------------------------------------------
// Kernel 7: Fused Masked diverse_v8 DR + Regime + Pipe + Terrain + Command Reset
// Replaces ~60 full-batch PyTorch launches (~3.5 ms) with 1 sparse CUDA kernel (~0.03 ms!)
// ---------------------------------------------------------------------------

// === ROM_HYPER_SPLICE_RNG_START ===
__device__ __forceinline__ float rng_u01_sm64(uint64_t& state) {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return (float)(z >> 40) * (1.0f / 16777216.0f);
}
// === ROM_HYPER_SPLICE_RNG_END ===

__global__ void rom_reset_sample_v8_kernel(
    int B,
    uint64_t rng_seed,
    int dr_active,
    int stage,
    int forced_regime,
    int has_clutch_drag,
    int use_gpipe_mode,
    const bool* __restrict__ mask,
    const float* __restrict__ dr_lo,          // [29]
    const float* __restrict__ dr_hi,          // [29]
    const float* __restrict__ hw_nom,         // [24]
    const float* __restrict__ nom_dyn,        // [8]
    const float* __restrict__ pm_base,        // [10]
    const float* __restrict__ regime_cdf,     // [10]
    const float* __restrict__ terrain_table,  // [5, 6]
    const float* __restrict__ v8_ptype,       // [10]
    const float* __restrict__ v8_pipe_lo,     // [10, 7]
    const float* __restrict__ v8_pipe_span,   // [10, 7]
    const float* __restrict__ x,              // [B, 10, 7]
    // Outputs updated in-place ONLY where mask[b] == true
    float* __restrict__ dr_mu_scale,          // [B]
    float* __restrict__ dr_terr_scale,        // [B, 5]
    float* __restrict__ env_dynamics,         // [B, 8]
    float* __restrict__ rayleigh_beta,        // [B]
    float* __restrict__ ground_geom,          // [B, 5]
    float* __restrict__ mass_scale,           // [B]
    float* __restrict__ plate_masses,         // [B, 10]
    float* __restrict__ yaw_kp,               // [B]
    float* __restrict__ yaw_kd,               // [B]
    float* __restrict__ yaw_tlim,             // [B]
    float* __restrict__ sv_tlim,              // [B]
    float* __restrict__ yaw_slim,             // [B]
    float* __restrict__ sv_slim,              // [B]
    float* __restrict__ servo_gain_env,       // [B, 1]
    float* __restrict__ yaw_gain_env,         // [B, 1]
    float* __restrict__ servo_slew_env,       // [B, 1]
    float* __restrict__ yaw_slew_env,         // [B, 1]
    float* __restrict__ joint_bias,           // [B, 14]
    float* __restrict__ gyro_bias,            // [B, 3]
    float* __restrict__ gravity_rot,          // [B, 3, 3]
    float* __restrict__ dr_params,            // [B, 4]
    int64_t* __restrict__ regime_id,          // [B]
    int64_t* __restrict__ terrain_id,         // [B]
    bool* __restrict__ post_pipe_soil,        // [B]
    float* __restrict__ env_terrain,          // [B, 5]
    float* __restrict__ base_wheel_mu,        // [B]
    float* __restrict__ wheel_mu,             // [B, 1, 1]
    float* __restrict__ wall_cfg,             // [B, 5]
    float* __restrict__ pipe_cfg,             // [B, 12]
    bool* __restrict__ has_entered_pipe,      // [B]
    bool* __restrict__ has_exited_pipe,       // [B]
    float* __restrict__ cmd                   // [B, 3]
) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B || !mask[b]) return;

    uint64_t rng = rng_seed ^ ((uint64_t)(b + 1) * 0x9e3779b97f4a7c15ULL + 0x517cc1b727220a95ULL);
    auto samp = [&](int idx) -> float {
        return dr_lo[idx] + (dr_hi[idx] - dr_lo[idx]) * rng_u01_sm64(rng);
    };

    float mus = 1.0f;
    float terr_s[5] = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    float gg[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (!dr_active) {
        dr_mu_scale[b] = 1.0f;
        #pragma unroll
        for (int i = 0; i < 5; ++i) dr_terr_scale[(int64_t)b * 5 + i] = 1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) env_dynamics[(int64_t)b * 8 + i] = nom_dyn[i];
        rayleigh_beta[b] = hw_nom[0];
        mass_scale[b] = 1.0f;
        #pragma unroll
        for (int p = 0; p < 10; ++p) plate_masses[(int64_t)b * 10 + p] = pm_base[p];
        yaw_kp[b] = hw_nom[1];
        yaw_kd[b] = hw_nom[2];
        yaw_tlim[b] = hw_nom[3];
        sv_tlim[b] = hw_nom[4];
        yaw_slim[b] = hw_nom[5];
        sv_slim[b] = hw_nom[6];
        servo_gain_env[b] = hw_nom[7];
        yaw_gain_env[b] = hw_nom[8];
        servo_slew_env[b] = hw_nom[9];
        yaw_slew_env[b] = hw_nom[10];
        #pragma unroll
        for (int i = 0; i < 14; ++i) joint_bias[(int64_t)b * 14 + i] = 0.0f;
        #pragma unroll
        for (int i = 0; i < 3; ++i) gyro_bias[(int64_t)b * 3 + i] = 0.0f;
        float* gr = gravity_rot + (int64_t)b * 9;
        #pragma unroll
        for (int i = 0; i < 9; ++i) gr[i] = ((i % 4) == 0) ? 1.0f : 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dr_params[(int64_t)b * 4 + i] = 0.0f;
    } else {
        mus = samp(0);
        #pragma unroll
        for (int i = 0; i < 5; ++i) terr_s[i] = samp(1 + i);
        dr_mu_scale[b] = mus;
        #pragma unroll
        for (int i = 0; i < 5; ++i) dr_terr_scale[(int64_t)b * 5 + i] = terr_s[i];

        float* ed = env_dynamics + (int64_t)b * 8;
        ed[0] = fmaxf(samp(6), 0.0f);
        ed[1] = fmaxf(samp(7), 1.0f);
        ed[2] = fmaxf(samp(8), 0.0f);
        ed[3] = fminf(fmaxf(samp(9), 0.0f), 0.6f);
        ed[4] = fmaxf(samp(10), 0.0f);
        ed[5] = fmaxf(samp(11), 0.0f);
        ed[6] = fmaxf(samp(12), 0.0f);
        ed[7] = fmaxf(samp(13), 0.0f);

        const float ms = samp(14);
        mass_scale[b] = ms;
        const float pm_jit = dr_hi[15];
        #pragma unroll
        for (int p = 0; p < 10; ++p) {
            float mult = (pm_jit > 0.0f) ? (1.0f + (2.0f * rng_u01_sm64(rng) - 1.0f) * pm_jit) : 1.0f;
            plate_masses[(int64_t)b * 10 + p] = fmaxf(pm_base[p] * mult, 0.08f);
        }
        rayleigh_beta[b] = fminf(fmaxf(samp(16), 1e-5f), 0.005f);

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
        yaw_kp[b] = hw_nom[1] * kps;
        yaw_kd[b] = hw_nom[2] * kds;
        yaw_tlim[b] = hw_nom[3] * ts;
        sv_tlim[b] = hw_nom[4] * ts;
        if (hw_nom[5] > 0.0f) yaw_slim[b] = hw_nom[5] * ss;
        sv_slim[b] = hw_nom[6] * ss;
        servo_gain_env[b] = 1.0f - expf(-hw_nom[11] / (hw_nom[12] * tau_s));
        yaw_gain_env[b] = 1.0f - expf(-hw_nom[11] / (hw_nom[13] * tau_s));
        servo_slew_env[b] = hw_nom[9] * ss;
        yaw_slew_env[b] = hw_nom[10] * ss;

        const float jb_rad = dr_hi[25];
        #pragma unroll
        for (int i = 0; i < 14; ++i) {
            joint_bias[(int64_t)b * 14 + i] = (jb_rad > 0.0f) ? ((2.0f * rng_u01_sm64(rng) - 1.0f) * jb_rad) : 0.0f;
        }
        const float gb_rad = dr_hi[26];
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            gyro_bias[(int64_t)b * 3 + i] = (gb_rad > 0.0f) ? ((2.0f * rng_u01_sm64(rng) - 1.0f) * gb_rad) : 0.0f;
        }
        const float gt_rad = dr_hi[27];
        float* gr = gravity_rot + (int64_t)b * 9;
        if (gt_rad > 0.0f) {
            const float rx = (2.0f * rng_u01_sm64(rng) - 1.0f) * gt_rad;
            const float ry = (2.0f * rng_u01_sm64(rng) - 1.0f) * gt_rad;
            const float cx = cosf(rx), sx = sinf(rx);
            const float cy = cosf(ry), sy = sinf(ry);
            gr[0] = cy;  gr[1] = sx * sy; gr[2] = cx * sy;
            gr[3] = 0.0f; gr[4] = cx;     gr[5] = -sx;
            gr[6] = -sy; gr[7] = sx * cy; gr[8] = cx * cy;
        } else {
            #pragma unroll
            for (int i = 0; i < 9; ++i) gr[i] = ((i % 4) == 0) ? 1.0f : 0.0f;
        }
        float* dp = dr_params + (int64_t)b * 4;
        dp[0] = (mus - 1.0f) / 0.25f;
        dp[1] = (ms - 1.0f) / 0.1f;
        dp[2] = (ts - 1.0f) / 0.15f;
        dp[3] = (kps - 1.0f) / 0.15f;
    }

    // 2. Sample diverse_v8 regime (0..9) + terrain + unified pipe_cfg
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
    float* et = env_terrain + (int64_t)b * 5;
    float roll_e = prof[0] * terr_s[0];
    if (has_clutch_drag) roll_e = fminf(fmaxf(roll_e, 0.012f), 0.280f);
    else if (use_gpipe_mode) roll_e = fminf(fmaxf(roll_e, 0.020f), 0.280f);
    et[0] = roll_e;
    et[1] = prof[1] * terr_s[1];
    et[2] = (prof[2] <= 1.0f + 1e-6f) ? prof[2] : fmaxf(prof[2] * terr_s[2], 1.05f);
    et[3] = prof[3] * terr_s[3];
    et[4] = prof[4] * terr_s[4];
    base_wheel_mu[b] = prof[5];
    wheel_mu[b] = fminf(fmaxf(prof[5] * mus, 0.35f), 1.25f);

    const float p_soil = (reg == 1 || reg == 6) ? 0.55f : 0.35f;
    post_pipe_soil[b] = (rng_u01_sm64(rng) < p_soil);

    float* wc = wall_cfg + (int64_t)b * 5;
    wc[0] = 0.0f; wc[1] = 1e6f; wc[2] = 1e6f; wc[3] = -1e6f; wc[4] = 0.0f;

    const float* xb = x + (int64_t)b * 70;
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

    float* pc = pipe_cfg + (int64_t)b * 12;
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

    has_entered_pipe[b] = false;
    has_exited_pipe[b] = false;

    // 3. Flat pipe floor or gravel pebble / grass turf ground_geom
    if (is_pipe) {
        gg[0] = gg[1] = gg[2] = gg[3] = gg[4] = 0.0f;
    } else if (terr == 3) {
        const float sl_g = 0.06116262f;  // tan(3.5 deg)
        gg[0] = (2.0f * rng_u01_sm64(rng) - 1.0f) * sl_g;
        gg[1] = (2.0f * rng_u01_sm64(rng) - 1.0f) * sl_g;
        gg[2] = 0.006f + 0.007f * rng_u01_sm64(rng);
        gg[3] = 18.0f + 14.0f * rng_u01_sm64(rng);
        gg[4] = 18.0f + 14.0f * rng_u01_sm64(rng);
    } else if (terr == 4) {
        const float sl_r = 0.07870171f;  // tan(4.5 deg)
        gg[0] = (2.0f * rng_u01_sm64(rng) - 1.0f) * sl_r;
        gg[1] = (2.0f * rng_u01_sm64(rng) - 1.0f) * sl_r;
        gg[2] = 0.008f + 0.009f * rng_u01_sm64(rng);
        gg[3] = 7.0f + 7.0f * rng_u01_sm64(rng);
        gg[4] = 7.0f + 7.0f * rng_u01_sm64(rng);
    }
    #pragma unroll
    for (int i = 0; i < 5; ++i) ground_geom[(int64_t)b * 5 + i] = gg[i];

    // 4. Sample initial command [vx, wz, is_stop]
    float vx = is_pipe
        ? (hw_nom[16] + (hw_nom[17] - hw_nom[16]) * rng_u01_sm64(rng))
        : (hw_nom[14] + (hw_nom[15] - hw_nom[14]) * rng_u01_sm64(rng));
    bool is_stop = (!is_pipe) && (rng_u01_sm64(rng) < hw_nom[18]);
    if (is_stop) vx = 0.0f;
    float wz = 0.0f;
    if (stage >= 2) {
        float raw_wz = (2.0f * rng_u01_sm64(rng) - 1.0f) * hw_nom[19];
        bool straight = (rng_u01_sm64(rng) < hw_nom[20]);
        if ((!is_stop) && (!straight) && (!is_pipe)) wz = raw_wz;
    }
    float* cb = cmd + (int64_t)b * 3;
    cb[0] = vx;
    cb[1] = wz;
    cb[2] = is_stop ? 1.0f : 0.0f;
}

}  // namespace

void rom_advance_steps_cuda(
    int64_t steps, int64_t tangent_interval, double dt, bool ground_contact, double stop_gap,
    bool crank_mode, double horn_r, double guide_d, double k_ten, double c_ten,
    int64_t contact_model_id, bool implicit_contact,
    double ground_kn, double ground_cn, double ground_hc_alpha, double ground_soil_exp,
    double ground_rut_relax_m, double wheel_pivot_mu, double rayleigh_alpha,
    bool strip_node_contact, double wheel_mass_kg, double L_rest,
    torch::Tensor K0_std, torch::Tensor K0_u, torch::Tensor coef_nl, torch::Tensor bow_coef, torch::Tensor bow_q_coef,
    torch::Tensor t_p0, torch::Tensor t_p1, torch::Tensor q_sr,
    torch::Tensor mounts, torch::Tensor anchors, torch::Tensor guides,
    torch::Tensor conn_arm, torch::Tensor plate_inertia,
    torch::Tensor x, torch::Tensor v, torch::Tensor servo, torch::Tensor target, torch::Tensor yaw_tgt,
    torch::Tensor spin, torch::Tensor angle, torch::Tensor memory,
    torch::Tensor tension, torch::Tensor support, torch::Tensor last_slip, torch::Tensor last_yaw_t,
    torch::Tensor ratchet_play, torch::Tensor soil_sinkage,
    torch::Tensor last_wall, torch::Tensor last_strip_wall, torch::Tensor last_strip_minz,
    torch::Tensor failed,
    torch::Tensor wheel_mu, torch::Tensor mass_scale,
    torch::Tensor yaw_kp, torch::Tensor yaw_kd, torch::Tensor yaw_tlim, torch::Tensor yaw_slim,
    torch::Tensor sv_tlim, torch::Tensor sv_slim,
    torch::Tensor env_terrain, torch::Tensor env_dynamics, torch::Tensor ground_geom,
    torch::Tensor pipe_cfg, torch::Tensor wall_cfg, torch::Tensor plate_masses,
    torch::Tensor rayleigh_beta
) {
    const int B = (int)x.size(0);
    const int blocks = (B + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    rom_advance_steps_kernel<<<blocks, BLOCK_THREADS, 0, stream>>>(
        B, (int)steps, (int)tangent_interval, (float)dt, ground_contact ? 1 : 0, (float)stop_gap,
        crank_mode ? 1 : 0, (float)horn_r, (float)guide_d, (float)k_ten, (float)c_ten,
        (int)contact_model_id, implicit_contact ? 1 : 0,
        (float)ground_kn, (float)ground_cn, (float)ground_hc_alpha, (float)ground_soil_exp,
        (float)ground_rut_relax_m, (float)wheel_pivot_mu, (float)rayleigh_alpha,
        strip_node_contact ? 1 : 0, (float)wheel_mass_kg, (float)L_rest,
        K0_std.data_ptr<float>(), K0_u.data_ptr<float>(), coef_nl.data_ptr<float>(), bow_coef.data_ptr<float>(), bow_q_coef.data_ptr<float>(),
        t_p0.data_ptr<float>(), t_p1.data_ptr<float>(), q_sr.data_ptr<float>(),
        mounts.data_ptr<float>(), anchors.data_ptr<float>(), guides.data_ptr<float>(),
        conn_arm.data_ptr<float>(), plate_inertia.data_ptr<float>(),
        x.data_ptr<float>(), v.data_ptr<float>(), servo.data_ptr<float>(), target.data_ptr<float>(), yaw_tgt.data_ptr<float>(),
        spin.data_ptr<float>(), angle.data_ptr<float>(), memory.data_ptr<float>(),
        tension.data_ptr<float>(), support.data_ptr<float>(), last_slip.data_ptr<float>(), last_yaw_t.data_ptr<float>(),
        ratchet_play.data_ptr<float>(), soil_sinkage.data_ptr<float>(),
        last_wall.data_ptr<float>(), last_strip_wall.data_ptr<float>(), last_strip_minz.data_ptr<float>(),
        failed.data_ptr<bool>(),
        wheel_mu.data_ptr<float>(), mass_scale.data_ptr<float>(),
        yaw_kp.data_ptr<float>(), yaw_kd.data_ptr<float>(), yaw_tlim.data_ptr<float>(), yaw_slim.data_ptr<float>(),
        sv_tlim.data_ptr<float>(), sv_slim.data_ptr<float>(),
        env_terrain.data_ptr<float>(), env_dynamics.data_ptr<float>(), ground_geom.data_ptr<float>(),
        pipe_cfg.data_ptr<float>(), wall_cfg.data_ptr<float>(), plate_masses.data_ptr<float>(),
        rayleigh_beta.data_ptr<float>()
    );
}

void rom_policy_step_cuda(
    int64_t steps_per_action, int64_t substeps_per_sensor, int64_t tangent_interval, double dt, double sensor_dt,
    bool ground_contact, double stop_gap,
    bool crank_mode, double horn_r, double guide_d, double k_ten, double c_ten,
    int64_t contact_model_id, bool implicit_contact,
    double ground_kn, double ground_cn, double ground_hc_alpha, double ground_soil_exp,
    double ground_rut_relax_m, double wheel_pivot_mu, double rayleigh_alpha,
    bool strip_node_contact, double wheel_mass_kg, double L_rest,
    torch::Tensor K0_std, torch::Tensor K0_u, torch::Tensor coef_nl, torch::Tensor bow_coef, torch::Tensor bow_q_coef,
    torch::Tensor t_p0, torch::Tensor t_p1, torch::Tensor q_sr,
    torch::Tensor mounts, torch::Tensor anchors, torch::Tensor guides,
    torch::Tensor conn_arm, torch::Tensor plate_inertia,
    torch::Tensor x, torch::Tensor v, torch::Tensor servo, torch::Tensor target, torch::Tensor yaw_tgt,
    torch::Tensor spin, torch::Tensor angle, torch::Tensor memory,
    torch::Tensor tension, torch::Tensor support, torch::Tensor last_slip, torch::Tensor last_yaw_t,
    torch::Tensor ratchet_play, torch::Tensor soil_sinkage,
    torch::Tensor last_wall, torch::Tensor last_strip_wall, torch::Tensor last_strip_minz,
    torch::Tensor failed,
    torch::Tensor wheel_mu, torch::Tensor mass_scale,
    torch::Tensor yaw_kp, torch::Tensor yaw_kd, torch::Tensor yaw_tlim, torch::Tensor yaw_slim,
    torch::Tensor sv_tlim, torch::Tensor sv_slim,
    torch::Tensor env_terrain, torch::Tensor env_dynamics, torch::Tensor ground_geom,
    torch::Tensor pipe_cfg, torch::Tensor wall_cfg, torch::Tensor plate_masses,
    torch::Tensor rayleigh_beta,
    torch::Tensor servo_des, torch::Tensor yaw_des,
    torch::Tensor servo_targets, torch::Tensor yaw_targets,
    torch::Tensor servo_gain_env, torch::Tensor yaw_gain_env,
    torch::Tensor servo_slew_env, torch::Tensor yaw_slew_env,
    c10::optional<torch::Tensor> delay_ticks,
    torch::Tensor joint_bias, torch::Tensor gyro_bias, torch::Tensor gravity_rot,
    c10::optional<torch::Tensor> sensor_noise,
    torch::Tensor delayed_raw, torch::Tensor prev_angles, torch::Tensor dq,
    torch::Tensor out_packet, torch::Tensor out_q, torch::Tensor out_telemetry
) {
    const int B = (int)x.size(0);
    const int blocks = (B + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const int32_t* d_ptr = (delay_ticks.has_value() && delay_ticks->defined()) ? delay_ticks->data_ptr<int32_t>() : nullptr;
    const float* n_ptr = (sensor_noise.has_value() && sensor_noise->defined()) ? sensor_noise->data_ptr<float>() : nullptr;

    rom_policy_step_kernel<<<blocks, BLOCK_THREADS, 0, stream>>>(
        B, (int)steps_per_action, (int)substeps_per_sensor, (int)tangent_interval, (float)dt, (float)sensor_dt,
        ground_contact ? 1 : 0, (float)stop_gap,
        crank_mode ? 1 : 0, (float)horn_r, (float)guide_d, (float)k_ten, (float)c_ten,
        (int)contact_model_id, implicit_contact ? 1 : 0,
        (float)ground_kn, (float)ground_cn, (float)ground_hc_alpha, (float)ground_soil_exp,
        (float)ground_rut_relax_m, (float)wheel_pivot_mu, (float)rayleigh_alpha,
        strip_node_contact ? 1 : 0, (float)wheel_mass_kg, (float)L_rest,
        K0_std.data_ptr<float>(), K0_u.data_ptr<float>(), coef_nl.data_ptr<float>(), bow_coef.data_ptr<float>(), bow_q_coef.data_ptr<float>(),
        t_p0.data_ptr<float>(), t_p1.data_ptr<float>(), q_sr.data_ptr<float>(),
        mounts.data_ptr<float>(), anchors.data_ptr<float>(), guides.data_ptr<float>(),
        conn_arm.data_ptr<float>(), plate_inertia.data_ptr<float>(),
        x.data_ptr<float>(), v.data_ptr<float>(), servo.data_ptr<float>(), target.data_ptr<float>(), yaw_tgt.data_ptr<float>(),
        spin.data_ptr<float>(), angle.data_ptr<float>(), memory.data_ptr<float>(),
        tension.data_ptr<float>(), support.data_ptr<float>(), last_slip.data_ptr<float>(), last_yaw_t.data_ptr<float>(),
        ratchet_play.data_ptr<float>(), soil_sinkage.data_ptr<float>(),
        last_wall.data_ptr<float>(), last_strip_wall.data_ptr<float>(), last_strip_minz.data_ptr<float>(),
        failed.data_ptr<bool>(),
        wheel_mu.data_ptr<float>(), mass_scale.data_ptr<float>(),
        yaw_kp.data_ptr<float>(), yaw_kd.data_ptr<float>(), yaw_tlim.data_ptr<float>(), yaw_slim.data_ptr<float>(),
        sv_tlim.data_ptr<float>(), sv_slim.data_ptr<float>(),
        env_terrain.data_ptr<float>(), env_dynamics.data_ptr<float>(), ground_geom.data_ptr<float>(),
        pipe_cfg.data_ptr<float>(), wall_cfg.data_ptr<float>(), plate_masses.data_ptr<float>(),
        rayleigh_beta.data_ptr<float>(),
        servo_des.data_ptr<float>(), yaw_des.data_ptr<float>(),
        servo_targets.data_ptr<float>(), yaw_targets.data_ptr<float>(),
        servo_gain_env.data_ptr<float>(), yaw_gain_env.data_ptr<float>(),
        servo_slew_env.data_ptr<float>(), yaw_slew_env.data_ptr<float>(),
        d_ptr,
        joint_bias.data_ptr<float>(), gyro_bias.data_ptr<float>(), gravity_rot.data_ptr<float>(),
        n_ptr,
        delayed_raw.data_ptr<float>(), prev_angles.data_ptr<float>(), dq.data_ptr<float>(),
        out_packet.data_ptr<float>(), out_q.data_ptr<float>(), out_telemetry.data_ptr<float>()
    );
}

void rom_eval_geom_clearance_cuda(
    bool compute_clearance,
    torch::Tensor x, torch::Tensor pipe_cfg, torch::Tensor wall_cfg,
    torch::Tensor ground_geom, torch::Tensor mounts,
    torch::Tensor out_in_pipe, torch::Tensor out_lat_off,
    torch::Tensor out_arc_body, torch::Tensor out_zg_plates, torch::Tensor out_clearance
) {
    const int B = (int)x.size(0);
    constexpr int WPB = 8;
    const int blocks = (B + WPB - 1) / WPB;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    rom_eval_geom_clearance_kernel<<<blocks, WPB * 32, 0, stream>>>(
        B, compute_clearance ? 1 : 0,
        x.data_ptr<float>(), pipe_cfg.data_ptr<float>(), wall_cfg.data_ptr<float>(),
        ground_geom.data_ptr<float>(), mounts.data_ptr<float>(),
        out_in_pipe.data_ptr<bool>(), out_lat_off.data_ptr<float>(),
        out_arc_body.data_ptr<float>(), out_zg_plates.data_ptr<float>(), out_clearance.data_ptr<float>()
    );
}

void rom_post_step_cuda(
    int64_t H_len, int64_t frame_size, int64_t priv_size,
    bool include_q_err, bool has_clutch_drag,
    int64_t episode_policy_steps, int64_t command_switch_steps,
    torch::Tensor cfg, torch::Tensor angle_scale,
    torch::Tensor x0, torch::Tensor x, torch::Tensor v,
    torch::Tensor servo, torch::Tensor old_servo_act,
    torch::Tensor servo_targets, torch::Tensor old_servo_tgt,
    torch::Tensor yaw_targets, torch::Tensor old_yaw_tgt,
    torch::Tensor q, torch::Tensor old_q,
    torch::Tensor phys_act, torch::Tensor packet, torch::Tensor dq, torch::Tensor telemetry,
    torch::Tensor in_p_mat, torch::Tensor lat_off, torch::Tensor arc_now,
    torch::Tensor zg_plates, torch::Tensor clearance,
    torch::Tensor tension, torch::Tensor support, torch::Tensor last_slip, torch::Tensor last_yaw_t,
    torch::Tensor cmd, torch::Tensor dr_params, torch::Tensor pipe_cfg, torch::Tensor wall_cfg,
    torch::Tensor env_terrain, torch::Tensor env_dynamics, torch::Tensor rayleigh_beta, torch::Tensor ground_geom,
    torch::Tensor step_count, torch::Tensor prev_action, torch::Tensor prev_action_delta,
    torch::Tensor last_body_vel, torch::Tensor filtered_vel, torch::Tensor long_filtered_vel,
    torch::Tensor long_mean_yaw, torch::Tensor prev_pipe_arc, torch::Tensor last_v_arc, torch::Tensor filtered_v_arc,
    torch::Tensor wall_ema, torch::Tensor wall_signed_ema,
    torch::Tensor last_wall_max, torch::Tensor last_wall_mean, torch::Tensor last_strip_wall_mean,
    torch::Tensor last_min_strip_z, torch::Tensor last_clearance, torch::Tensor last_slip_scalar,
    torch::Tensor history,
    torch::Tensor out_terminal_obs, torch::Tensor out_terminal_priv, torch::Tensor out_terminal_est,
    torch::Tensor out_reward, torch::Tensor out_terminated, torch::Tensor out_truncated,
    torch::Tensor out_guards, torch::Tensor out_info_scalars, torch::Tensor out_flags
) {
    const int B = (int)x.size(0);
    const int blocks = (B + 255) / 256;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    out_flags.zero_();
    rom_post_step_kernel<<<blocks, 256, 0, stream>>>(
        B, (int)H_len, (int)frame_size, (int)priv_size,
        include_q_err ? 1 : 0, has_clutch_drag ? 1 : 0,
        episode_policy_steps, command_switch_steps,
        cfg.data_ptr<float>(), angle_scale.data_ptr<float>(),
        x0.data_ptr<float>(), x.data_ptr<float>(), v.data_ptr<float>(),
        servo.data_ptr<float>(), old_servo_act.data_ptr<float>(),
        servo_targets.data_ptr<float>(), old_servo_tgt.data_ptr<float>(),
        yaw_targets.data_ptr<float>(), old_yaw_tgt.data_ptr<float>(),
        q.data_ptr<float>(), old_q.data_ptr<float>(),
        phys_act.data_ptr<float>(), packet.data_ptr<float>(), dq.data_ptr<float>(), telemetry.data_ptr<float>(),
        in_p_mat.data_ptr<bool>(), lat_off.data_ptr<float>(), arc_now.data_ptr<float>(),
        zg_plates.data_ptr<float>(), clearance.data_ptr<float>(),
        tension.data_ptr<float>(), support.data_ptr<float>(), last_slip.data_ptr<float>(), last_yaw_t.data_ptr<float>(),
        cmd.data_ptr<float>(), dr_params.data_ptr<float>(), pipe_cfg.data_ptr<float>(), wall_cfg.data_ptr<float>(),
        env_terrain.data_ptr<float>(), env_dynamics.data_ptr<float>(), rayleigh_beta.data_ptr<float>(), ground_geom.data_ptr<float>(),
        step_count.data_ptr<int64_t>(), prev_action.data_ptr<float>(), prev_action_delta.data_ptr<float>(),
        last_body_vel.data_ptr<float>(), filtered_vel.data_ptr<float>(), long_filtered_vel.data_ptr<float>(),
        long_mean_yaw.data_ptr<float>(), prev_pipe_arc.data_ptr<float>(), last_v_arc.data_ptr<float>(), filtered_v_arc.data_ptr<float>(),
        wall_ema.data_ptr<float>(), wall_signed_ema.data_ptr<float>(),
        last_wall_max.data_ptr<float>(), last_wall_mean.data_ptr<float>(), last_strip_wall_mean.data_ptr<float>(),
        last_min_strip_z.data_ptr<float>(), last_clearance.data_ptr<float>(), last_slip_scalar.data_ptr<float>(),
        history.data_ptr<float>(),
        out_terminal_obs.data_ptr<float>(), out_terminal_priv.data_ptr<float>(), out_terminal_est.data_ptr<float>(),
        out_reward.data_ptr<float>(), out_terminated.data_ptr<bool>(), out_truncated.data_ptr<bool>(),
        out_guards.data_ptr<bool>(), out_info_scalars.data_ptr<float>(), out_flags.data_ptr<int32_t>()
    );
}

void rom_reset_state_cuda(
    double servo_neutral,
    torch::Tensor mask,
    torch::Tensor init_x, torch::Tensor init_v, torch::Tensor init_servo,
    torch::Tensor init_spin, torch::Tensor init_angle, torch::Tensor init_memory,
    torch::Tensor init_rplay, torch::Tensor init_sink, torch::Tensor init_tension, torch::Tensor init_support,
    torch::Tensor x, torch::Tensor v, torch::Tensor servo, torch::Tensor target, torch::Tensor yaw,
    torch::Tensor spin, torch::Tensor angle, torch::Tensor memory, torch::Tensor rplay, torch::Tensor sink,
    torch::Tensor tension, torch::Tensor support,
    torch::Tensor last_wall, torch::Tensor last_strip_wall, torch::Tensor last_strip_minz,
    torch::Tensor last_slip, torch::Tensor last_yaw_t,
    torch::Tensor servo_targets, torch::Tensor yaw_targets,
    torch::Tensor prev_action, torch::Tensor prev_action_delta,
    torch::Tensor filtered_vel, torch::Tensor long_filtered_vel,
    torch::Tensor long_mean_yaw, torch::Tensor last_body_vel,
    torch::Tensor wall_ema, torch::Tensor wall_signed_ema,
    torch::Tensor last_wall_max, torch::Tensor last_wall_mean,
    torch::Tensor last_strip_wall_mean, torch::Tensor last_slip_scalar,
    torch::Tensor filtered_v_arc, torch::Tensor last_v_arc,
    torch::Tensor last_min_strip_z, torch::Tensor last_clearance,
    torch::Tensor step_count
) {
    const int B = (int)mask.size(0);
    const int blocks = (B + 255) / 256;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    rom_reset_state_kernel<<<blocks, 256, 0, stream>>>(
        B, (float)servo_neutral, mask.data_ptr<bool>(),
        init_x.data_ptr<float>(), init_v.data_ptr<float>(), init_servo.data_ptr<float>(),
        init_spin.data_ptr<float>(), init_angle.data_ptr<float>(), init_memory.data_ptr<float>(),
        init_rplay.data_ptr<float>(), init_sink.data_ptr<float>(), init_tension.data_ptr<float>(), init_support.data_ptr<float>(),
        x.data_ptr<float>(), v.data_ptr<float>(), servo.data_ptr<float>(), target.data_ptr<float>(), yaw.data_ptr<float>(),
        spin.data_ptr<float>(), angle.data_ptr<float>(), memory.data_ptr<float>(), rplay.data_ptr<float>(), sink.data_ptr<float>(),
        tension.data_ptr<float>(), support.data_ptr<float>(),
        last_wall.data_ptr<float>(), last_strip_wall.data_ptr<float>(), last_strip_minz.data_ptr<float>(),
        last_slip.data_ptr<float>(), last_yaw_t.data_ptr<float>(),
        servo_targets.data_ptr<float>(), yaw_targets.data_ptr<float>(),
        prev_action.data_ptr<float>(), prev_action_delta.data_ptr<float>(),
        filtered_vel.data_ptr<float>(), long_filtered_vel.data_ptr<float>(),
        long_mean_yaw.data_ptr<float>(), last_body_vel.data_ptr<float>(),
        wall_ema.data_ptr<float>(), wall_signed_ema.data_ptr<float>(),
        last_wall_max.data_ptr<float>(), last_wall_mean.data_ptr<float>(),
        last_strip_wall_mean.data_ptr<float>(), last_slip_scalar.data_ptr<float>(),
        filtered_v_arc.data_ptr<float>(), last_v_arc.data_ptr<float>(),
        last_min_strip_z.data_ptr<float>(), last_clearance.data_ptr<float>(),
        step_count.data_ptr<int64_t>()
    );
}

void rom_reset_finalize_cuda(
    int64_t H_len, int64_t frame_size, int64_t priv_size,
    bool include_q_err, bool has_clutch_drag,
    torch::Tensor cfg, torch::Tensor angle_scale,
    torch::Tensor mask, c10::optional<torch::Tensor> sensor_noise,
    torch::Tensor x, torch::Tensor v, torch::Tensor servo,
    torch::Tensor servo_targets, torch::Tensor yaw_targets,
    torch::Tensor tension, torch::Tensor support,
    torch::Tensor cmd, torch::Tensor dr_params,
    torch::Tensor pipe_cfg, torch::Tensor wall_cfg,
    torch::Tensor env_terrain, torch::Tensor env_dynamics,
    torch::Tensor rayleigh_beta, torch::Tensor ground_geom,
    torch::Tensor joint_bias, torch::Tensor gyro_bias, torch::Tensor gravity_rot,
    torch::Tensor prev_pipe_arc, torch::Tensor last_in_pipe,
    torch::Tensor delayed_raw, torch::Tensor prev_angles, torch::Tensor dq, torch::Tensor last_q,
    torch::Tensor history, torch::Tensor out_obs, torch::Tensor out_priv, torch::Tensor out_est
) {
    const int B = (int)mask.size(0);
    const int blocks = (B + 255) / 256;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const float* n_ptr = (sensor_noise.has_value() && sensor_noise->defined()) ? sensor_noise->data_ptr<float>() : nullptr;
    rom_reset_finalize_kernel<<<blocks, 256, 0, stream>>>(
        B, (int)H_len, (int)frame_size, (int)priv_size,
        include_q_err ? 1 : 0, has_clutch_drag ? 1 : 0,
        cfg.data_ptr<float>(), angle_scale.data_ptr<float>(),
        mask.data_ptr<bool>(), n_ptr,
        x.data_ptr<float>(), v.data_ptr<float>(), servo.data_ptr<float>(),
        servo_targets.data_ptr<float>(), yaw_targets.data_ptr<float>(),
        tension.data_ptr<float>(), support.data_ptr<float>(),
        cmd.data_ptr<float>(), dr_params.data_ptr<float>(),
        pipe_cfg.data_ptr<float>(), wall_cfg.data_ptr<float>(),
        env_terrain.data_ptr<float>(), env_dynamics.data_ptr<float>(),
        rayleigh_beta.data_ptr<float>(), ground_geom.data_ptr<float>(),
        joint_bias.data_ptr<float>(), gyro_bias.data_ptr<float>(), gravity_rot.data_ptr<float>(),
        prev_pipe_arc.data_ptr<float>(), last_in_pipe.data_ptr<bool>(),
        delayed_raw.data_ptr<float>(), prev_angles.data_ptr<float>(), dq.data_ptr<float>(), last_q.data_ptr<float>(),
        history.data_ptr<float>(), out_obs.data_ptr<float>(), out_priv.data_ptr<float>(), out_est.data_ptr<float>()
    );
}

void rom_reset_sample_v8_cuda(
    int64_t rng_seed,
    bool dr_active,
    int64_t stage,
    int64_t forced_regime,
    bool has_clutch_drag,
    bool use_gpipe_mode,
    torch::Tensor mask,
    torch::Tensor dr_lo, torch::Tensor dr_hi, torch::Tensor hw_nom,
    torch::Tensor nom_dyn, torch::Tensor pm_base,
    torch::Tensor regime_cdf, torch::Tensor terrain_table,
    torch::Tensor v8_ptype, torch::Tensor v8_pipe_lo, torch::Tensor v8_pipe_span,
    torch::Tensor x,
    torch::Tensor dr_mu_scale, torch::Tensor dr_terr_scale,
    torch::Tensor env_dynamics, torch::Tensor rayleigh_beta, torch::Tensor ground_geom,
    torch::Tensor mass_scale, torch::Tensor plate_masses,
    torch::Tensor yaw_kp, torch::Tensor yaw_kd, torch::Tensor yaw_tlim, torch::Tensor sv_tlim,
    torch::Tensor yaw_slim, torch::Tensor sv_slim,
    torch::Tensor servo_gain_env, torch::Tensor yaw_gain_env,
    torch::Tensor servo_slew_env, torch::Tensor yaw_slew_env,
    torch::Tensor joint_bias, torch::Tensor gyro_bias, torch::Tensor gravity_rot,
    torch::Tensor dr_params,
    torch::Tensor regime_id, torch::Tensor terrain_id, torch::Tensor post_pipe_soil,
    torch::Tensor env_terrain, torch::Tensor base_wheel_mu, torch::Tensor wheel_mu,
    torch::Tensor wall_cfg, torch::Tensor pipe_cfg,
    torch::Tensor has_entered_pipe, torch::Tensor has_exited_pipe,
    torch::Tensor cmd
) {
    const int B = (int)mask.size(0);
    const int blocks = (B + 255) / 256;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    rom_reset_sample_v8_kernel<<<blocks, 256, 0, stream>>>(
        B, (uint64_t)rng_seed, dr_active ? 1 : 0, (int)stage, (int)forced_regime,
        has_clutch_drag ? 1 : 0, use_gpipe_mode ? 1 : 0,
        mask.data_ptr<bool>(),
        dr_lo.data_ptr<float>(), dr_hi.data_ptr<float>(), hw_nom.data_ptr<float>(),
        nom_dyn.data_ptr<float>(), pm_base.data_ptr<float>(),
        regime_cdf.data_ptr<float>(), terrain_table.data_ptr<float>(),
        v8_ptype.data_ptr<float>(), v8_pipe_lo.data_ptr<float>(), v8_pipe_span.data_ptr<float>(),
        x.data_ptr<float>(),
        dr_mu_scale.data_ptr<float>(), dr_terr_scale.data_ptr<float>(),
        env_dynamics.data_ptr<float>(), rayleigh_beta.data_ptr<float>(), ground_geom.data_ptr<float>(),
        mass_scale.data_ptr<float>(), plate_masses.data_ptr<float>(),
        yaw_kp.data_ptr<float>(), yaw_kd.data_ptr<float>(), yaw_tlim.data_ptr<float>(), sv_tlim.data_ptr<float>(),
        yaw_slim.data_ptr<float>(), sv_slim.data_ptr<float>(),
        servo_gain_env.data_ptr<float>(), yaw_gain_env.data_ptr<float>(),
        servo_slew_env.data_ptr<float>(), yaw_slew_env.data_ptr<float>(),
        joint_bias.data_ptr<float>(), gyro_bias.data_ptr<float>(), gravity_rot.data_ptr<float>(),
        dr_params.data_ptr<float>(),
        regime_id.data_ptr<int64_t>(), terrain_id.data_ptr<int64_t>(), post_pipe_soil.data_ptr<bool>(),
        env_terrain.data_ptr<float>(), base_wheel_mu.data_ptr<float>(), wheel_mu.data_ptr<float>(),
        wall_cfg.data_ptr<float>(), pipe_cfg.data_ptr<float>(),
        has_entered_pipe.data_ptr<bool>(), has_exited_pipe.data_ptr<bool>(),
        cmd.data_ptr<float>()
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("advance_steps", &rom_advance_steps_cuda, "Persistent FP32 10-plate ROM physics advance (CUDA)");
    m.def("policy_step", &rom_policy_step_cuda, "Fused 50 Hz sensor+actuation+physics ROM policy step (CUDA)");
    m.def("eval_geom_clearance", &rom_eval_geom_clearance_cuda, "Fused pipe membership, arc progress, ground height, and 180-pair certified clearance (CUDA)");
    m.def("post_step", &rom_post_step_cuda, "Fused post-step body_vel + EMAs + guards + reward + obs/priv/est (CUDA)");
    m.def("reset_state", &rom_reset_state_cuda, "Fused masked physics & env state reset (CUDA)");
    m.def("reset_finalize", &rom_reset_finalize_cuda, "Fused masked ground-align + pipe geom + sensors + obs/priv/est reset (CUDA)");
    m.def("reset_sample_v8", &rom_reset_sample_v8_cuda, "Fused masked diverse_v8 DR + regime + pipe + terrain + cmd sampling (CUDA)");
}
