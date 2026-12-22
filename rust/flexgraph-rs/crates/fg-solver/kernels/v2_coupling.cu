// GPU-resident coupling, wrench transfer, mechanical work & actuator kernels
// for the 6-segment PA12 v2 integrated-head robot (`flexgraph.engine.integrated_head_v2`).
//
// Zero host-device synchronization during simulation steps.

typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;

extern "C" {

__device__ __forceinline__ void v2_quat_rotate_f64(const double q[4], const double v[3], double out[3]) {
    double qx = q[0], qy = q[1], qz = q[2], qw = q[3];
    double tx = 2.0 * (qy * v[2] - qz * v[1]);
    double ty = 2.0 * (qz * v[0] - qx * v[2]);
    double tz = 2.0 * (qx * v[1] - qy * v[0]);
    out[0] = v[0] + qw * tx + (qy * tz - qz * ty);
    out[1] = v[1] + qw * ty + (qz * tx - qx * tz);
    out[2] = v[2] + qw * tz + (qx * ty - qy * tx);
}

__device__ __forceinline__ float3 v2_quat_rotate_f32(float4 q, float3 v) {
    float tx = 2.0f * (q.y * v.z - q.z * v.y);
    float ty = 2.0f * (q.z * v.x - q.x * v.z);
    float tz = 2.0f * (q.x * v.y - q.y * v.x);
    return make_float3(
        v.x + q.w * tx + (q.y * tz - q.z * ty),
        v.y + q.w * ty + (q.z * tx - q.x * tz),
        v.z + q.w * tz + (q.x * ty - q.y * tx)
    );
}

__device__ __forceinline__ void v2_quat_to_mat_f64(const double q[4], double R[9]) {
    double x = q[0], y = q[1], z = q[2], w = q[3];
    double n = sqrt(x * x + y * y + z * z + w * w);
    if (n > 1e-12) {
        double inv = 1.0 / n;
        x *= inv; y *= inv; z *= inv; w *= inv;
    } else {
        x = 0.0; y = 0.0; z = 0.0; w = 1.0;
    }
    R[0] = 1.0 - 2.0 * (y * y + z * z);
    R[1] = 2.0 * (x * y - z * w);
    R[2] = 2.0 * (x * z + y * w);
    R[3] = 2.0 * (x * y + z * w);
    R[4] = 1.0 - 2.0 * (x * x + z * z);
    R[5] = 2.0 * (y * z - x * w);
    R[6] = 2.0 * (x * z - y * w);
    R[7] = 2.0 * (y * z + x * w);
    R[8] = 1.0 - 2.0 * (x * x + y * y);
}

// Compute live 12 wheel hub poses/vels, 24 coupling body poses/vels, 14 OBBs (12 wheels + 2 front casters),
// and batch box AABB `[B, 6]`.
// Launch: grid=(B, 1, 1), block=(32, 1, 1)
__global__ void v2_build_wheels_and_boxes_kernel(
    int B,
    int D,
    const double* __restrict__ core_x,         // [B, D, 7]
    const double* __restrict__ core_v,         // [B, D, 6]
    const int* __restrict__ wheel_mid_nids,    // [12]
    const double* __restrict__ delta_w_loc,    // [12, 3]
    const float* __restrict__ box_local_off,   // [12, 3]
    const float* __restrict__ front_box_off,   // [2, 3]
    float pad_b,
    int compute_aabb,
    float* __restrict__ wheel_poses_12,        // [B, 12, 7]
    float* __restrict__ body_x_24,             // [B, 24, 3]
    float* __restrict__ body_v_24,             // [B, 24, 6]
    float* __restrict__ box_p_14,              // [B, 14, 3]
    float* __restrict__ box_q_14,              // [B, 14, 4]
    float* __restrict__ box_aabb               // [B, 6] (nullable if !compute_aabb)
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int t = threadIdx.x;

    __shared__ float s_bp[14][3];

    const double* xb = core_x + (uint64_t)b * D * 7;
    const double* vb = core_v + (uint64_t)b * D * 6;

    // Plates 0..12 direct copy to body_x_24 / body_v_24
    if (t < 12) {
        const double* px = xb + t * 7;
        const double* pv = vb + t * 6;
        float* obx = body_x_24 + ((uint64_t)b * 24 + t) * 3;
        float* obv = body_v_24 + ((uint64_t)b * 24 + t) * 6;
        obx[0] = (float)px[0];
        obx[1] = (float)px[1];
        obx[2] = (float)px[2];
        obv[0] = (float)pv[0];
        obv[1] = (float)pv[1];
        obv[2] = (float)pv[2];
        obv[3] = (float)pv[3];
        obv[4] = (float)pv[4];
        obv[5] = (float)pv[5];

        // Compute wheel t (seg = t / 2)
        int seg = t >> 1;
        const double* qa = xb + (2 * seg) * 7 + 3;
        const double* qb = xb + (2 * seg + 1) * 7 + 3;
        double dot = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3];
        double sgn = (dot < 0.0) ? -1.0 : 1.0;
        double qseg[4] = {
            qa[0] + sgn * qb[0],
            qa[1] + sgn * qb[1],
            qa[2] + sgn * qb[2],
            qa[3] + sgn * qb[3]
        };
        double qnorm = sqrt(qseg[0] * qseg[0] + qseg[1] * qseg[1] + qseg[2] * qseg[2] + qseg[3] * qseg[3]);
        double inv_n = 1.0 / fmax(qnorm, 1e-9);
        qseg[0] *= inv_n; qseg[1] *= inv_n; qseg[2] *= inv_n; qseg[3] *= inv_n;

        const double* dw = delta_w_loc + t * 3;
        double dr_w[3];
        v2_quat_rotate_f64(qseg, dw, dr_w);

        int nid = wheel_mid_nids[t];
        const double* xmid = xb + nid * 7;
        double pw[3] = { xmid[0] + dr_w[0], xmid[1] + dr_w[1], xmid[2] + dr_w[2] };

        const double* pa_x = xb + (2 * seg) * 7;
        const double* pb_x = xb + (2 * seg + 1) * 7;
        const double* va = vb + (2 * seg) * 6;
        const double* vbp = vb + (2 * seg + 1) * 6;
        const double* wa = va + 3;
        const double* wb = vbp + 3;
        double dra[3] = { pw[0] - pa_x[0], pw[1] - pa_x[1], pw[2] - pa_x[2] };
        double drb[3] = { pw[0] - pb_x[0], pw[1] - pb_x[1], pw[2] - pb_x[2] };
        double wxa[3] = {
            wa[1] * dra[2] - wa[2] * dra[1],
            wa[2] * dra[0] - wa[0] * dra[2],
            wa[0] * dra[1] - wa[1] * dra[0]
        };
        double wxb[3] = {
            wb[1] * drb[2] - wb[2] * drb[1],
            wb[2] * drb[0] - wb[0] * drb[2],
            wb[0] * drb[1] - wb[1] * drb[0]
        };
        // Exact kinematic dual of the 50/50 end-plate wrench split in v2_transfer_and_apply_wrench_kernel:
        // guarantees F_a.v_a + tau_a.w_a + F_b.v_b + tau_b.w_b == F_w.vw_lin + tau_w.ww (0 W residual).
        double ww[3] = {
            0.5 * (wa[0] + wb[0]),
            0.5 * (wa[1] + wb[1]),
            0.5 * (wa[2] + wb[2])
        };
        double vw_lin[3] = {
            0.5 * ((va[0] + wxa[0]) + (vbp[0] + wxb[0])),
            0.5 * ((va[1] + wxa[1]) + (vbp[1] + wxb[1])),
            0.5 * ((va[2] + wxa[2]) + (vbp[2] + wxb[2]))
        };

        float3 pw32 = make_float3((float)pw[0], (float)pw[1], (float)pw[2]);
        float4 qw32 = make_float4((float)qseg[0], (float)qseg[1], (float)qseg[2], (float)qseg[3]);

        float* wp_out = wheel_poses_12 + ((uint64_t)b * 12 + t) * 7;
        wp_out[0] = pw32.x; wp_out[1] = pw32.y; wp_out[2] = pw32.z;
        wp_out[3] = qw32.x; wp_out[4] = qw32.y; wp_out[5] = qw32.z; wp_out[6] = qw32.w;

        float* wbx = body_x_24 + ((uint64_t)b * 24 + 12 + t) * 3;
        float* wbv = body_v_24 + ((uint64_t)b * 24 + 12 + t) * 6;
        wbx[0] = pw32.x; wbx[1] = pw32.y; wbx[2] = pw32.z;
        wbv[0] = (float)vw_lin[0]; wbv[1] = (float)vw_lin[1]; wbv[2] = (float)vw_lin[2];
        wbv[3] = (float)ww[0];     wbv[4] = (float)ww[1];     wbv[5] = (float)ww[2];

        const float* blo = box_local_off + t * 3;
        float3 b_rot = v2_quat_rotate_f32(qw32, make_float3(blo[0], blo[1], blo[2]));
        float3 bp = make_float3(pw32.x + b_rot.x, pw32.y + b_rot.y, pw32.z + b_rot.z);

        float* bp_out = box_p_14 + ((uint64_t)b * 14 + t) * 3;
        float* bq_out = box_q_14 + ((uint64_t)b * 14 + t) * 4;
        bp_out[0] = bp.x; bp_out[1] = bp.y; bp_out[2] = bp.z;
        bq_out[0] = qw32.x; bq_out[1] = qw32.y; bq_out[2] = qw32.z; bq_out[3] = qw32.w;
        s_bp[t][0] = bp.x; s_bp[t][1] = bp.y; s_bp[t][2] = bp.z;
    } else if (t < 14) {
        int fc = t - 12;
        const double* p11 = xb + 11 * 7;
        float3 pos11 = make_float3((float)p11[0], (float)p11[1], (float)p11[2]);
        float4 q11 = make_float4((float)p11[3], (float)p11[4], (float)p11[5], (float)p11[6]);
        const float* fbo = front_box_off + fc * 3;
        float3 f_rot = v2_quat_rotate_f32(q11, make_float3(fbo[0], fbo[1], fbo[2]));
        float3 bp = make_float3(pos11.x + f_rot.x, pos11.y + f_rot.y, pos11.z + f_rot.z);

        float* bp_out = box_p_14 + ((uint64_t)b * 14 + t) * 3;
        float* bq_out = box_q_14 + ((uint64_t)b * 14 + t) * 4;
        bp_out[0] = bp.x; bp_out[1] = bp.y; bp_out[2] = bp.z;
        bq_out[0] = q11.x; bq_out[1] = q11.y; bq_out[2] = q11.z; bq_out[3] = q11.w;
        s_bp[t][0] = bp.x; s_bp[t][1] = bp.y; s_bp[t][2] = bp.z;
    }

    if (compute_aabb) {
        __syncthreads();
        if (t == 0) {
            float lo[3] = { s_bp[0][0], s_bp[0][1], s_bp[0][2] };
            float hi[3] = { s_bp[0][0], s_bp[0][1], s_bp[0][2] };
            for (int i = 1; i < 14; ++i) {
                for (int c = 0; c < 3; ++c) {
                    if (s_bp[i][c] < lo[c]) lo[c] = s_bp[i][c];
                    if (s_bp[i][c] > hi[c]) hi[c] = s_bp[i][c];
                }
            }
            float* out = box_aabb + (uint64_t)b * 6;
            out[0] = lo[0] - pad_b;
            out[1] = lo[1] - pad_b;
            out[2] = lo[2] - pad_b;
            out[3] = hi[0] + pad_b;
            out[4] = hi[1] + pad_b;
            out[5] = hi[2] + pad_b;
        }
    }
}

// Build 192 strip capsules `[B, 192, 3]` and reduced `strip_aabb` `[B, 6]`.
// Launch: grid=(B, 1, 1), block=(192, 1, 1)
__global__ void v2_build_strip_capsules_kernel(
    int B,
    int D,
    const double* __restrict__ core_x,        // [B, D, 7]
    const int* __restrict__ strip_knot_ids,   // [48, 5] = (n0, n2, n4, n6, n8)
    const float* __restrict__ clamp_off_a,    // [48, 3]
    const float* __restrict__ clamp_off_b,    // [48, 3]
    float pad_s,
    float* __restrict__ sc_a,                 // [B, 192, 3]
    float* __restrict__ sc_b,                 // [B, 192, 3]
    float* __restrict__ strip_aabb            // [B, 6]
) {
    int b = blockIdx.x;
    if (b >= B) return;
    int cid = threadIdx.x; // 0..191
    int sid = cid >> 2;    // 0..47
    int seg = cid & 3;     // 0..3

    __shared__ float s_lo[192][3];
    __shared__ float s_hi[192][3];

    const double* xb = core_x + (uint64_t)b * D * 7;
    const int* kn = strip_knot_ids + sid * 5;

    float3 pa32, pb32;
    if (seg == 0) {
        int n0 = kn[0];
        const double* p0 = xb + n0 * 7;
        float3 x0 = make_float3((float)p0[0], (float)p0[1], (float)p0[2]);
        float4 q0 = make_float4((float)p0[3], (float)p0[4], (float)p0[5], (float)p0[6]);
        const float* oa = clamp_off_a + sid * 3;
        float3 r = v2_quat_rotate_f32(q0, make_float3(oa[0], oa[1], oa[2]));
        pa32 = make_float3(x0.x + r.x, x0.y + r.y, x0.z + r.z);
    } else {
        int nk = kn[seg];
        const double* pk = xb + nk * 7;
        pa32 = make_float3((float)pk[0], (float)pk[1], (float)pk[2]);
    }

    if (seg == 3) {
        int n1 = kn[4];
        const double* p1 = xb + n1 * 7;
        float3 x1 = make_float3((float)p1[0], (float)p1[1], (float)p1[2]);
        float4 q1 = make_float4((float)p1[3], (float)p1[4], (float)p1[5], (float)p1[6]);
        const float* ob = clamp_off_b + sid * 3;
        float3 r = v2_quat_rotate_f32(q1, make_float3(ob[0], ob[1], ob[2]));
        pb32 = make_float3(x1.x + r.x, x1.y + r.y, x1.z + r.z);
    } else {
        int nk = kn[seg + 1];
        const double* pk = xb + nk * 7;
        pb32 = make_float3((float)pk[0], (float)pk[1], (float)pk[2]);
    }

    uint64_t out_off = ((uint64_t)b * 192 + cid) * 3;
    sc_a[out_off + 0] = pa32.x; sc_a[out_off + 1] = pa32.y; sc_a[out_off + 2] = pa32.z;
    sc_b[out_off + 0] = pb32.x; sc_b[out_off + 1] = pb32.y; sc_b[out_off + 2] = pb32.z;

    s_lo[cid][0] = fminf(pa32.x, pb32.x);
    s_lo[cid][1] = fminf(pa32.y, pb32.y);
    s_lo[cid][2] = fminf(pa32.z, pb32.z);
    s_hi[cid][0] = fmaxf(pa32.x, pb32.x);
    s_hi[cid][1] = fmaxf(pa32.y, pb32.y);
    s_hi[cid][2] = fmaxf(pa32.z, pb32.z);
    __syncthreads();

    if (cid == 0) {
        float lo[3] = { s_lo[0][0], s_lo[0][1], s_lo[0][2] };
        float hi[3] = { s_hi[0][0], s_hi[0][1], s_hi[0][2] };
        for (int i = 1; i < 192; ++i) {
            for (int c = 0; c < 3; ++c) {
                if (s_lo[i][c] < lo[c]) lo[c] = s_lo[i][c];
                if (s_hi[i][c] > hi[c]) hi[c] = s_hi[i][c];
            }
        }
        float* ab = strip_aabb + (uint64_t)b * 6;
        ab[0] = lo[0] - pad_s;
        ab[1] = lo[1] - pad_s;
        ab[2] = lo[2] - pad_s;
        ab[3] = hi[0] + pad_s;
        ab[4] = hi[1] + pad_s;
        ab[5] = hi[2] + pad_s;
    }
}

// Build the 2 head/tail overhang hull capsules for Grass turf interaction.
// Launch: grid=(B, 1, 1), block=(2, 1, 1)
__global__ void v2_build_grass_hull_capsules_kernel(
    int B,
    int D,
    const double* __restrict__ core_x,        // [B, D, 7]
    const int* __restrict__ owners,           // [2] = {11, 0}
    const float* __restrict__ cap_a_loc,      // [2, 3]
    const float* __restrict__ cap_b_loc,      // [2, 3]
    float* __restrict__ cap_a_world,          // [B, 2, 3]
    float* __restrict__ cap_b_world           // [B, 2, 3]
) {
    int b = blockIdx.x;
    int i = threadIdx.x;
    if (b >= B || i >= 2) return;
    int o = owners[i];
    const double* px = core_x + ((uint64_t)b * D + o) * 7;
    float3 pos = make_float3((float)px[0], (float)px[1], (float)px[2]);
    float4 q = make_float4((float)px[3], (float)px[4], (float)px[5], (float)px[6]);
    const float* al = cap_a_loc + i * 3;
    const float* bl = cap_b_loc + i * 3;
    float3 ra = v2_quat_rotate_f32(q, make_float3(al[0], al[1], al[2]));
    float3 rb = v2_quat_rotate_f32(q, make_float3(bl[0], bl[1], bl[2]));
    uint64_t off = ((uint64_t)b * 2 + i) * 3;
    cap_a_world[off + 0] = pos.x + ra.x;
    cap_a_world[off + 1] = pos.y + ra.y;
    cap_a_world[off + 2] = pos.z + ra.z;
    cap_b_world[off + 0] = pos.x + rb.x;
    cap_b_world[off + 1] = pos.y + rb.y;
    cap_b_world[off + 2] = pos.z + rb.z;
}

__device__ __forceinline__ bool v2_solve_sym3x3(
    const double A[3][3],
    const double b[3],
    double x[3]
) {
    // Unpivoted 3x3 Cholesky for SPD I_G = I_O - m*(||r||^2 I - r r^T)
    double l00 = A[0][0];
    if (!(l00 > 1e-12) || !isfinite(l00)) return false;
    l00 = sqrt(l00);
    double inv00 = 1.0 / l00;
    double l10 = A[1][0] * inv00;
    double l20 = A[2][0] * inv00;
    double d11 = A[1][1] - l10 * l10;
    if (!(d11 > 1e-12) || !isfinite(d11)) return false;
    double l11 = sqrt(d11);
    double inv11 = 1.0 / l11;
    double l21 = (A[2][1] - l20 * l10) * inv11;
    double d22 = A[2][2] - l20 * l20 - l21 * l21;
    if (!(d22 > 1e-12) || !isfinite(d22)) return false;
    double l22 = sqrt(d22);
    double inv22 = 1.0 / l22;

    double y0 = b[0] * inv00;
    double y1 = (b[1] - l10 * y0) * inv11;
    double y2 = (b[2] - l20 * y0 - l21 * y1) * inv22;

    x[2] = y2 * inv22;
    x[1] = (y1 - l21 * x[2]) * inv11;
    x[0] = (y0 - l10 * x[1] - l20 * x[2]) * inv00;
    return isfinite(x[0]) && isfinite(x[1]) && isfinite(x[2]);
}

__device__ __forceinline__ double v2_takeup_raw(double sv, double radius, double guide, int crank_mode) {
    double chord = sqrt(fmax(guide * guide + radius * radius - 2.0 * guide * radius * cos(sv), 0.0));
    if (crank_mode) {
        return chord;
    }
    double rg = fmin(fmax(radius / fmax(guide, 1e-9), -1.0), 1.0);
    double alpha = acos(rg);
    double tang_base = sqrt(fmax(guide * guide - radius * radius, 0.0));
    return (sv <= alpha) ? chord : (tang_base + radius * (sv - alpha));
}

__device__ __forceinline__ void v2_apply_wrench_impulse(
    double fx, double fy, double fz,
    double tx, double ty, double tz,
    double dt_c,
    double force_clip,
    double torque_clip,
    double max_dv_lin,
    double max_dv_ang,
    double m_plate,
    const double I_O_loc[3],
    const double com_loc[3],
    int has_com,
    const double R[9],
    double* __restrict__ pv,
    double* __restrict__ out_stats, // nullable: [f_over, tau_over, dv_over, dw_over, rf2, af2, ri2, ai2]
    double* __restrict__ out_applied_fz // nullable: exact applied vertical force (N) after stability clipping
) {
    // Reject non-finite wrench components BEFORE computing norms (prevents Inf * 0 = NaN poisoning).
    if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz) ||
        !isfinite(tx) || !isfinite(ty) || !isfinite(tz)) {
        if (out_stats != nullptr) {
            out_stats[0] = 1.0; out_stats[1] = 1.0; out_stats[2] = 1.0; out_stats[3] = 1.0;
            out_stats[4] = 0.0; out_stats[5] = 0.0; out_stats[6] = 0.0; out_stats[7] = 0.0;
        }
        if (out_applied_fz != nullptr) *out_applied_fz = 0.0;
        return;
    }

    double f_norm2 = fx * fx + fy * fy + fz * fz;
    double f_norm = sqrt(f_norm2);
    double f_scale = fmin(1.0, force_clip / fmax(f_norm, 1e-12));

    double t_norm2 = tx * tx + ty * ty + tz * tz;
    double t_norm = sqrt(t_norm2);
    double t_scale = fmin(1.0, torque_clip / fmax(t_norm, 1e-12));

    // Common scalar preserves the effective line of action (F, tau) under stability clipping.
    double pre_scale = fmin(f_scale, t_scale);
    double fc0 = fx * pre_scale, fc1 = fy * pre_scale, fc2 = fz * pre_scale;
    double tc0 = tx * pre_scale, tc1 = ty * pre_scale, tc2 = tz * pre_scale;

    // Solve exact 6x6 eccentric rigid-body impulse M_O * [dv_O; dw] = [P_O; L_O] in body frame:
    //   L_G = L_O - r x P_O,   I_G * dw = L_G,   dv_O = P_O / m - dw x r.
    double P_w[3] = { fc0 * dt_c, fc1 * dt_c, fc2 * dt_c };
    double L_w[3] = { tc0 * dt_c, tc1 * dt_c, tc2 * dt_c };
    double P_loc[3] = {
        R[0] * P_w[0] + R[3] * P_w[1] + R[6] * P_w[2],
        R[1] * P_w[0] + R[4] * P_w[1] + R[7] * P_w[2],
        R[2] * P_w[0] + R[5] * P_w[1] + R[8] * P_w[2]
    };
    double L_loc[3] = {
        R[0] * L_w[0] + R[3] * L_w[1] + R[6] * L_w[2],
        R[1] * L_w[0] + R[4] * L_w[1] + R[7] * L_w[2],
        R[2] * L_w[0] + R[5] * L_w[1] + R[8] * L_w[2]
    };
    double dv_G_loc[3] = { P_loc[0] / m_plate, P_loc[1] / m_plate, P_loc[2] / m_plate };
    double dv_loc[3] = { dv_G_loc[0], dv_G_loc[1], dv_G_loc[2] };
    double dw_loc[3];
    bool solved_ecc = false;
    if (has_com) {
        double rx = com_loc[0], ry = com_loc[1], rz = com_loc[2];
        double r2 = rx * rx + ry * ry + rz * rz;
        if (r2 > 0.0) {
            double rxP[3] = {
                ry * P_loc[2] - rz * P_loc[1],
                rz * P_loc[0] - rx * P_loc[2],
                rx * P_loc[1] - ry * P_loc[0]
            };
            double L_G[3] = { L_loc[0] - rxP[0], L_loc[1] - rxP[1], L_loc[2] - rxP[2] };
            double I_G[3][3] = {
                { I_O_loc[0] - m_plate * (r2 - rx * rx),  m_plate * rx * ry,                      m_plate * rx * rz },
                { m_plate * ry * rx,                      I_O_loc[1] - m_plate * (r2 - ry * ry),  m_plate * ry * rz },
                { m_plate * rz * rx,                      m_plate * rz * ry,                      I_O_loc[2] - m_plate * (r2 - rz * rz) }
            };
            if (v2_solve_sym3x3(I_G, L_G, dw_loc)) {
                double wxr[3] = {
                    dw_loc[1] * rz - dw_loc[2] * ry,
                    dw_loc[2] * rx - dw_loc[0] * rz,
                    dw_loc[0] * ry - dw_loc[1] * rx
                };
                dv_loc[0] = dv_G_loc[0] - wxr[0];
                dv_loc[1] = dv_G_loc[1] - wxr[1];
                dv_loc[2] = dv_G_loc[2] - wxr[2];
                solved_ecc = true;
            }
        }
    }
    if (!solved_ecc) {
        dw_loc[0] = L_loc[0] / fmax(I_O_loc[0], 1e-6);
        dw_loc[1] = L_loc[1] / fmax(I_O_loc[1], 1e-6);
        dw_loc[2] = L_loc[2] / fmax(I_O_loc[2], 1e-6);
    }

    double dv_raw[3] = {
        R[0] * dv_loc[0] + R[1] * dv_loc[1] + R[2] * dv_loc[2],
        R[3] * dv_loc[0] + R[4] * dv_loc[1] + R[5] * dv_loc[2],
        R[6] * dv_loc[0] + R[7] * dv_loc[1] + R[8] * dv_loc[2]
    };
    double dw_raw[3] = {
        R[0] * dw_loc[0] + R[1] * dw_loc[1] + R[2] * dw_loc[2],
        R[3] * dw_loc[0] + R[4] * dw_loc[1] + R[5] * dw_loc[2],
        R[6] * dw_loc[0] + R[7] * dw_loc[1] + R[8] * dw_loc[2]
    };

    double dv_norm = sqrt(dv_raw[0] * dv_raw[0] + dv_raw[1] * dv_raw[1] + dv_raw[2] * dv_raw[2]);
    double dv_scale = fmin(1.0, max_dv_lin / fmax(dv_norm, 1e-12));
    double dw_norm = sqrt(dw_raw[0] * dw_raw[0] + dw_raw[1] * dw_raw[1] + dw_raw[2] * dw_raw[2]);
    double dw_scale = fmin(1.0, max_dv_ang / fmax(dw_norm, 1e-12));
    double vel_scale = fmin(dv_scale, dw_scale);

    double dv0 = dv_raw[0] * vel_scale, dv1 = dv_raw[1] * vel_scale, dv2 = dv_raw[2] * vel_scale;
    double dw0 = dw_raw[0] * vel_scale, dw1 = dw_raw[1] * vel_scale, dw2 = dw_raw[2] * vel_scale;
    double total_scale = pre_scale * vel_scale;

    double nv0 = pv[0] + dv0, nv1 = pv[1] + dv1, nv2 = pv[2] + dv2;
    double nw0 = pv[3] + dw0, nw1 = pv[4] + dw1, nw2 = pv[5] + dw2;
    bool applied = isfinite(nv0) && isfinite(nv1) && isfinite(nv2) &&
                   isfinite(nw0) && isfinite(nw1) && isfinite(nw2);
    if (applied) {
        pv[0] = nv0; pv[1] = nv1; pv[2] = nv2;
        pv[3] = nw0; pv[4] = nw1; pv[5] = nw2;
    }
    if (out_applied_fz != nullptr) {
        double afz = fz * total_scale;
        *out_applied_fz = (applied && isfinite(afz)) ? afz : 0.0;
    }

    if (out_stats != nullptr) {
        double af0 = fx * total_scale, af1 = fy * total_scale, af2 = fz * total_scale;
        out_stats[0] = (f_norm > force_clip) ? 1.0 : 0.0;
        out_stats[1] = (t_norm > torque_clip) ? 1.0 : 0.0;
        out_stats[2] = (dv_norm > max_dv_lin) ? 1.0 : 0.0;
        out_stats[3] = (dw_norm > max_dv_ang) ? 1.0 : 0.0;
        out_stats[4] = f_norm2;
        out_stats[5] = af0 * af0 + af1 * af1 + af2 * af2;
        out_stats[6] = (fx * dt_c) * (fx * dt_c) + (fy * dt_c) * (fy * dt_c) + (fz * dt_c) * (fz * dt_c);
        out_stats[7] = (af0 * dt_c) * (af0 * dt_c) + (af1 * dt_c) * (af1 * dt_c) + (af2 * dt_c) * (af2 * dt_c);
    }
}

__device__ __forceinline__ void v2_floor_pt_accum(
    double pt_x, double pt_y, double pt_z,
    const double* __restrict__ px,
    const double* __restrict__ pv,
    double z_floor,
    double weight,
    double mu_iso,
    double& fx, double& fy, double& fz,
    double& tx, double& ty, double& tz
) {
    double pen = z_floor - pt_z;
    if (pen <= 0.0) return;
    double rx = pt_x - px[0];
    double ry = pt_y - px[1];
    double rz = pt_z - px[2];
    double vx = pv[0] + (pv[4] * rz - pv[5] * ry);
    double vy = pv[1] + (pv[5] * rx - pv[3] * rz);
    double vz = pv[2] + (pv[3] * ry - pv[4] * rx);
    double fn = fmax(5000.0 * pen - 40.0 * vz, 0.0);
    if (fn <= 0.0) return;
    double vh = sqrt(vx * vx + vy * vy);
    double scale_t = fmin(20.0, (mu_iso * fn) / fmax(vh, 1e-6));
    double pfx = weight * (-scale_t * vx);
    double pfy = weight * (-scale_t * vy);
    double pfz = weight * fn;
    fx += pfx;
    fy += pfy;
    fz += pfz;
    tx += ry * pfz - rz * pfy;
    ty += rz * pfx - rx * pfz;
    tz += rx * pfy - ry * pfx;
}

__device__ __forceinline__ void v2_floor_wheel_pt_accum(
    double pt_x, double pt_y, double pt_z,
    const double* __restrict__ px,
    const double* __restrict__ pv,
    const double R[9],
    double z_floor,
    double weight,
    double& fx, double& fy, double& fz,
    double& tx, double& ty, double& tz
) {
    double pen = z_floor - pt_z;
    if (pen <= 0.0) return;
    double rx = pt_x - px[0];
    double ry = pt_y - px[1];
    double rz = pt_z - px[2];
    double vx = pv[0] + (pv[4] * rz - pv[5] * ry);
    double vy = pv[1] + (pv[5] * rx - pv[3] * rz);
    double vz = pv[2] + (pv[3] * ry - pv[4] * rx);
    double fn = fmax(5000.0 * pen - 40.0 * vz, 0.0);
    if (fn <= 0.0) return;
    double un = hypot(R[0], R[3]);
    double ux = (un > 1e-9) ? (R[0] / un) : 1.0;
    double uy = (un > 1e-9) ? (R[3] / un) : 0.0;
    double lx = -uy;
    double ly = ux;
    double v_x = vx * ux + vy * uy;
    double v_y = vx * lx + vy * ly;
    // Forward travel is -local_x (v_x < 0): low needle-clutch drag forward, locked ratchet reverse.
    double mu_x = (v_x < 0.0) ? 0.04 : 0.80;
    double mu_y = 0.85;
    double tx_f = -20.0 * v_x;
    double ty_f = -20.0 * v_y;
    double rad = hypot(tx_f / fmax(mu_x * fn, 1e-12), ty_f / fmax(mu_y * fn, 1e-12));
    if (rad > 1.0) {
        double inv_rad = 1.0 / rad;
        tx_f *= inv_rad;
        ty_f *= inv_rad;
    }
    double pfx = weight * (tx_f * ux + ty_f * lx);
    double pfy = weight * (tx_f * uy + ty_f * ly);
    double pfz = weight * fn;
    fx += pfx;
    fy += pfy;
    fz += pfz;
    tx += ry * pfz - rz * pfy;
    ty += rz * pfx - rx * pfz;
    tz += rx * pfy - ry * pfx;
}

__device__ __forceinline__ void v2_floor_local_pt_accum(
    const double* __restrict__ loc,
    const double* __restrict__ px,
    const double R[9],
    const double* __restrict__ pv,
    double z_floor,
    double mu_iso,
    double& fx, double& fy, double& fz,
    double& tx, double& ty, double& tz
) {
    double wpt_x = px[0] + R[0] * loc[0] + R[1] * loc[1] + R[2] * loc[2];
    double wpt_y = px[1] + R[3] * loc[0] + R[4] * loc[1] + R[5] * loc[2];
    double wpt_z = px[2] + R[6] * loc[0] + R[7] * loc[1] + R[8] * loc[2];
    v2_floor_pt_accum(wpt_x, wpt_y, wpt_z, px, pv, z_floor, 1.0, mu_iso, fx, fy, fz, tx, ty, tz);
}

// Transfer 24-body terrain wrench to 12 plates, apply stability-bounded eccentric spatial impulse to `core_v[0..12]`,
// apply unilateral bed floor contact, and accumulate terrain clamp statistics & fz trace.
// Note: gravity overhang torque + exact 6x6 spatial inertia M_O live inside `segment_solve_kernel_v3_*`
// (no independent velocity-kick torque here, preventing free-fall fake pitch and standalone/coupled mismatch).
// Note: `force_clip`/`max_dv_lin` are post-terrain stability bounds applied with a common scalar across (F, tau).
// Launch: grid=(B, 1, 1), block=(12, 1, 1)
__global__ void v2_transfer_and_apply_wrench_kernel(
    int B,
    int D,
    double dt_c,
    double force_clip,
    double torque_clip,
    double max_dv_lin,
    double max_dv_ang,
    double overhang_scale,
    const double* __restrict__ core_x,           // [B, D, 7]
    double* __restrict__ core_v,                 // [B, D, 6]
    const double* __restrict__ plate_masses,     // [B, 12]
    const double* __restrict__ mass_scale,       // [B]
    const double* __restrict__ plate_inertia,    // [3] if !per_plate_inertia; [12, 3] (36 f64, I_O) if per_plate_inertia
    const float* __restrict__ wrench_24,         // [B, 24, 6]
    const float* __restrict__ wheel_poses_12,    // [B, 12, 7]
    int active_record,
    int step_idx,
    int max_fz_steps,
    double* __restrict__ clamp_stats_8,          // [8] (accumulated for env 0 / total)
    double* __restrict__ fz_trace,               // [max_fz_steps] (nullable)
    double bed_floor_z,
    double wheel_radius_m,
    const double* __restrict__ caster_pts_loc,   // [2, 3]
    const double* __restrict__ head_pts_loc,     // [6, 3]
    const double* __restrict__ tail_pts_loc,     // [3, 3]
    const double* __restrict__ mid_hull_bot_loc, // [3]
    double gravity_z,
    int per_plate_inertia,
    const double* __restrict__ plate_com_offsets // nullable [12, 3] body-frame CoM offset (already scaled by overhang_scale)
) {
    int b = blockIdx.x;
    int p = threadIdx.x; // 0..11
    if (b >= B || p >= 12) return;

    __shared__ int s_f_over[12];
    __shared__ int s_tau_over[12];
    __shared__ int s_dv_over[12];
    __shared__ int s_dw_over[12];
    __shared__ double s_rf2[12];
    __shared__ double s_af2[12];
    __shared__ double s_ri2[12];
    __shared__ double s_ai2[12];
    __shared__ double s_fz[12];

    const double* px = core_x + ((uint64_t)b * D + p) * 7;
    double* pv = core_v + ((uint64_t)b * D + p) * 6;
    const float* w24 = wrench_24 + (uint64_t)b * 24 * 6;
    const float* wp12 = wheel_poses_12 + (uint64_t)b * 12 * 7;

    // 1. Direct plate wrench
    double fx = (double)w24[p * 6 + 0];
    double fy = (double)w24[p * 6 + 1];
    double fz = (double)w24[p * 6 + 2];
    double tx = (double)w24[p * 6 + 3];
    double ty = (double)w24[p * 6 + 4];
    double tz = (double)w24[p * 6 + 5];

    // 2. 50/50 split from the two wheels of segment (p / 2)
    int seg = p >> 1;
    for (int side = 0; side < 2; ++side) {
        int wid = seg * 2 + side;
        const float* ww = w24 + (12 + wid) * 6;
        const float* wp = wp12 + wid * 7;
        double fh0 = 0.5 * (double)ww[0];
        double fh1 = 0.5 * (double)ww[1];
        double fh2 = 0.5 * (double)ww[2];
        double th0 = 0.5 * (double)ww[3];
        double th1 = 0.5 * (double)ww[4];
        double th2 = 0.5 * (double)ww[5];
        double rx = (double)wp[0] - px[0];
        double ry = (double)wp[1] - px[1];
        double rz = (double)wp[2] - px[2];
        fx += fh0;
        fy += fh1;
        fz += fh2;
        tx += th0 + (ry * fh2 - rz * fh1);
        ty += th1 + (rz * fh0 - rx * fh2);
        tz += th2 + (rx * fh1 - ry * fh0);
    }

    (void)gravity_z;

    // 3. Terrain wrench impulse
    double ms = fmax(mass_scale[b], 1e-4);
    double m_plate = fmax(plate_masses[(uint64_t)b * 12 + p] * ms, 1e-4);
    double R[9];
    v2_quat_to_mat_f64(px + 3, R);
    double I_O_loc[3];
    if (per_plate_inertia != 0) {
        const double* pi = plate_inertia + p * 3;
        I_O_loc[0] = fmax(ms * pi[0], 1e-6);
        I_O_loc[1] = fmax(ms * pi[1], 1e-6);
        I_O_loc[2] = fmax(ms * pi[2], 1e-6);
    } else {
        double I_scale = fmax(m_plate / 0.28, 1e-4);
        I_O_loc[0] = fmax(I_scale * plate_inertia[0], 1e-6);
        I_O_loc[1] = fmax(I_scale * plate_inertia[1], 1e-6);
        I_O_loc[2] = fmax(I_scale * plate_inertia[2], 1e-6);
    }
    double com_loc[3] = {0.0, 0.0, 0.0};
    int has_com = 0;
    if (per_plate_inertia != 0 && overhang_scale != 0.0 && plate_com_offsets != nullptr) {
        com_loc[0] = plate_com_offsets[p * 3 + 0];
        com_loc[1] = plate_com_offsets[p * 3 + 1];
        com_loc[2] = plate_com_offsets[p * 3 + 2];
        has_com = 1;
    }
    double st[8];
    double fz_terrain_applied = 0.0;
    v2_apply_wrench_impulse(
        fx, fy, fz, tx, ty, tz,
        dt_c, force_clip, torque_clip, max_dv_lin, max_dv_ang,
        m_plate, I_O_loc, com_loc, has_com, R, pv, st, &fz_terrain_applied
    );

    // 4. Unilateral Kelvin-Voigt + Coulomb bed floor contact (wheels 50/50 + casters + hulls)
    double fz_floor_applied = 0.0;
    {
        double ffx = 0.0, ffy = 0.0, ffz = 0.0;
        double ftx = 0.0, fty = 0.0, ftz = 0.0;
        for (int side = 0; side < 2; ++side) {
            int wid = seg * 2 + side;
            const float* wp = wp12 + wid * 7;
            v2_floor_wheel_pt_accum(
                (double)wp[0], (double)wp[1], (double)wp[2] - wheel_radius_m,
                px, pv, R, bed_floor_z, 0.5, ffx, ffy, ffz, ftx, fty, ftz
            );
        }
        if (p == 11) {
            if (caster_pts_loc != nullptr) {
                for (int k = 0; k < 2; ++k) {
                    v2_floor_local_pt_accum(caster_pts_loc + k * 3, px, R, pv, bed_floor_z, 0.02, ffx, ffy, ffz, ftx, fty, ftz);
                }
            }
            if (head_pts_loc != nullptr) {
                for (int k = 0; k < 6; ++k) {
                    v2_floor_local_pt_accum(head_pts_loc + k * 3, px, R, pv, bed_floor_z, 0.35, ffx, ffy, ffz, ftx, fty, ftz);
                }
            }
        } else if (p == 0) {
            if (tail_pts_loc != nullptr) {
                for (int k = 0; k < 3; ++k) {
                    v2_floor_local_pt_accum(tail_pts_loc + k * 3, px, R, pv, bed_floor_z, 0.35, ffx, ffy, ffz, ftx, fty, ftz);
                }
            }
        } else if (mid_hull_bot_loc != nullptr) {
            v2_floor_local_pt_accum(mid_hull_bot_loc, px, R, pv, bed_floor_z, 0.35, ffx, ffy, ffz, ftx, fty, ftz);
        }
        if ((ffx * ffx + ffy * ffy + ffz * ffz + ftx * ftx + fty * fty + ftz * ftz) > 0.0) {
            v2_apply_wrench_impulse(
                ffx, ffy, ffz, ftx, fty, ftz,
                dt_c, 160.0, 16.0, 1.0, fmax(max_dv_ang, 12.0),
                m_plate, I_O_loc, com_loc, has_com, R, pv, nullptr, &fz_floor_applied
            );
        }
    }
    s_fz[p] = (isfinite(fz_terrain_applied) ? fz_terrain_applied : 0.0)
            + (isfinite(fz_floor_applied) ? fz_floor_applied : 0.0);

    s_f_over[p]   = (int)st[0];
    s_tau_over[p] = (int)st[1];
    s_dv_over[p]  = (int)st[2];
    s_dw_over[p]  = (int)st[3];
    s_rf2[p]      = st[4];
    s_af2[p]      = st[5];
    s_ri2[p]      = st[6];
    s_ai2[p]      = st[7];

    __syncthreads();
    if (p == 0 && b == 0) {
        int fo = 0, to = 0, dvo = 0, dwo = 0;
        double rf2 = 0.0, af2 = 0.0, ri2 = 0.0, ai2 = 0.0, fz_tot = 0.0;
        for (int i = 0; i < 12; ++i) {
            fo += s_f_over[i];
            to += s_tau_over[i];
            dvo += s_dv_over[i];
            dwo += s_dw_over[i];
            rf2 += s_rf2[i];
            af2 += s_af2[i];
            ri2 += s_ri2[i];
            ai2 += s_ai2[i];
            fz_tot += s_fz[i];
        }
        if (clamp_stats_8 != nullptr) {
            clamp_stats_8[0] += (double)fo;
            clamp_stats_8[1] += (double)to;
            clamp_stats_8[2] += (double)dvo;
            clamp_stats_8[3] += (double)dwo;
            clamp_stats_8[4] += sqrt(rf2);
            clamp_stats_8[5] += sqrt(af2);
            clamp_stats_8[6] += sqrt(ri2);
            clamp_stats_8[7] += sqrt(ai2);
        }
        if (active_record && fz_trace != nullptr && step_idx >= 0 && step_idx < max_fz_steps) {
            fz_trace[step_idx] = fz_tot;
        }
    }
}

// Compute actual inter-plate yaw angles, accumulate tendon & yaw mechanical work and mean_up_z.
// Launch: grid=(1, 1, 1), block=(12, 1, 1)
__global__ void v2_accumulate_work_kernel(
    int D,
    int reset_only,
    int active_record,
    const double* __restrict__ core_x,          // [1, D, 7]
    const double* __restrict__ core_servo,      // [1, 12]
    const double* __restrict__ core_tension,    // [1, 6, 4] -> [24]
    const double* __restrict__ last_yaw_torque, // [1, 5]
    double* __restrict__ prev_sv,               // [12]
    double* __restrict__ prev_yw,               // [5]
    double* __restrict__ accum_4,               // [work_tendon_j, work_yaw_j, up_z_sum, up_z_count]
    double horn_r,
    double guide_d,
    int crank_mode
) {
    int p = threadIdx.x;
    if (p >= 12) return;

    __shared__ double R_all[12][9];
    __shared__ double s_wt[12];
    __shared__ double s_wy[5];
    __shared__ double s_upz[12];

    v2_quat_to_mat_f64(core_x + p * 7 + 3, R_all[p]);
    s_upz[p] = R_all[p][8]; // R[2, 2]
    __syncthreads();

    double cur_sv = core_servo[p];
    double old_sv = prev_sv[p];
    double r_h = (horn_r > 0.0) ? horn_r : 0.0250;
    double g_d = (guide_d > 0.0) ? guide_d : 0.0360;
    double ten_sum = core_tension[p * 2] + core_tension[p * 2 + 1];
    double wt_p = 0.0;
    if (isfinite(cur_sv) && isfinite(old_sv) && isfinite(ten_sum)) {
        double d_takeup = v2_takeup_raw(cur_sv, r_h, g_d, crank_mode) - v2_takeup_raw(old_sv, r_h, g_d, crank_mode);
        wt_p = ten_sum * fmax(d_takeup, 0.0);
    }
    s_wt[p] = isfinite(wt_p) ? wt_p : 0.0;

    double cur_yw = 0.0;
    if (p < 5) {
        int ia = 2 * p + 1;
        int ib = 2 * p + 2;
        const double* Ra = R_all[ia];
        const double* Rb = R_all[ib];
        // rel = Ra^T @ Rb -> rel[1,0] = col1(Ra) . col0(Rb), rel[0,0] = col0(Ra) . col0(Rb)
        double r00 = Ra[0] * Rb[0] + Ra[3] * Rb[3] + Ra[6] * Rb[6];
        double r10 = Ra[1] * Rb[0] + Ra[4] * Rb[3] + Ra[7] * Rb[6];
        cur_yw = atan2(r10, r00);
        double old_yw = prev_yw[p];
        double yt = last_yaw_torque[p];
        double wy_p = 0.0;
        if (isfinite(cur_yw) && isfinite(old_yw) && isfinite(yt)) {
            double diff_yw = cur_yw - old_yw;
            double d_yw_wrapped = atan2(sin(diff_yw), cos(diff_yw));
            // Signed positive actuator work (braking torque * velocity < 0 is not charged as positive work).
            wy_p = fmax(yt * d_yw_wrapped, 0.0);
        }
        s_wy[p] = isfinite(wy_p) ? wy_p : 0.0;
    }
    __syncthreads();

    if (p == 0) {
        if (reset_only) {
            accum_4[0] = 0.0;
            accum_4[1] = 0.0;
            accum_4[2] = 0.0;
            accum_4[3] = 0.0;
        } else if (active_record) {
            double wt = 0.0, wy = 0.0, upz = 0.0;
            for (int i = 0; i < 12; ++i) {
                wt += s_wt[i];
                upz += s_upz[i];
            }
            for (int j = 0; j < 5; ++j) {
                wy += s_wy[j];
            }
            accum_4[0] += wt;
            accum_4[1] += wy;
            accum_4[2] += upz / 12.0;
            accum_4[3] += 1.0;
        }
    }
    prev_sv[p] = cur_sv;
    if (p < 5) {
        prev_yw[p] = cur_yw;
    }
}

// Compute open-loop peristaltic + yaw heading targets directly on GPU from `wheel_poses_12`.
// Launch: grid=(B, 1, 1), block=(12, 1, 1)
__global__ void v2_gait_heading_kernel(
    int B,
    double sim_time_s,
    double settle_s,
    double ramp_s,
    double rope_amp_deg,
    double yaw_amp_deg,
    double period_s,
    double rope_phase_deg,
    double heading_kp_y,
    double heading_kp_psi,
    double servo_min_deg,
    double servo_max_deg,
    double servo_neutral_deg,
    const float* __restrict__ wheel_poses_12, // [B, 12, 7]
    double* __restrict__ target_out,          // [B, 12]
    double* __restrict__ yaw_tgt_out          // [B, 5]
) {
    int b = blockIdx.x;
    int t = threadIdx.x;
    if (b >= B || t >= 12) return;

    const double PI_D = 3.14159265358979323846;
    const double DEG2RAD = PI_D / 180.0;

    double t_gait = fmax(0.0, sim_time_s - settle_s);
    double sv_lo_deg = servo_min_deg + 2.0;
    double sv_hi_deg = servo_max_deg - 2.0;
    double sv_mid_deg = servo_neutral_deg;
    double sv_amp_deg = fmin(rope_amp_deg, fmin(sv_hi_deg - sv_mid_deg, sv_mid_deg - sv_lo_deg));

    double ramp = 1.0;
    if (ramp_s > 0.0) {
        double u_r = fmin(1.0, fmax(0.0, t_gait / fmax(ramp_s, 1e-6)));
        ramp = u_r * u_r * (3.0 - 2.0 * u_r);
    }
    double ph = 2.0 * PI_D * t_gait / period_s;
    double r_step = rope_phase_deg * DEG2RAD;
    double y_step = 72.0 * DEG2RAD;

    int seg = t >> 1;
    double deg = sv_mid_deg + sv_amp_deg * ramp * sin(ph + (double)seg * r_step);
    double clamped_deg = fmax(sv_lo_deg, fmin(sv_hi_deg, deg));
    target_out[(uint64_t)b * 12 + t] = clamped_deg * DEG2RAD;

    if (t < 5) {
        double steer = 0.0;
        if (heading_kp_y > 0.0 || heading_kp_psi > 0.0) {
            const float* wp = wheel_poses_12 + (uint64_t)b * 12 * 7;
            double mid_y_sum = 0.0;
            double mid_x0 = 0.0, mid_y0 = 0.0, mid_x5 = 0.0, mid_y5 = 0.0;
            for (int s = 0; s < 6; ++s) {
                double mx = 0.5 * ((double)wp[(2 * s) * 7 + 0] + (double)wp[(2 * s + 1) * 7 + 0]);
                double my = 0.5 * ((double)wp[(2 * s) * 7 + 1] + (double)wp[(2 * s + 1) * 7 + 1]);
                mid_y_sum += my;
                if (s == 0) { mid_x0 = mx; mid_y0 = my; }
                if (s == 5) { mid_x5 = mx; mid_y5 = my; }
            }
            double y_err = mid_y_sum / 6.0;
            double dx_ht = fmax(mid_x0 - mid_x5, 0.25);
            double dy_ht = mid_y5 - mid_y0;
            double psi = atan2(dy_ht, dx_ht);
            steer = fmax(-0.08, fmin(0.08, heading_kp_y * y_err + heading_kp_psi * psi));
        }
        yaw_tgt_out[(uint64_t)b * 5 + t] = (yaw_amp_deg * ramp * sin(ph + (double)t * y_step)) * DEG2RAD + steer;
    }
}

// Compute Z-shift & apply optional X/Z translation to all D nodes (used during reset()).
// Launch: grid=(1, 1, 1), block=(256, 1, 1)
__global__ void v2_translate_nodes_kernel(
    int B,
    int D,
    double dx,
    double dy,
    double dz,
    double* __restrict__ core_x // [B, D, 7]
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * D;
    for (int i = tid; i < total; i += gridDim.x * blockDim.x) {
        double* p = core_x + (uint64_t)i * 7;
        p[0] += dx;
        p[1] += dy;
        p[2] += dz;
    }
}

} // extern "C"
