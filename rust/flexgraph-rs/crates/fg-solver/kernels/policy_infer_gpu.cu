// GPU-resident EstNet+PPO observation encoder, neural inference & actuator filter/slew
// for zero-D2H/H2D closed-loop execution inside RustV2CoupledEngine.
//
// Zero external headers; strict NVRTC C++17 compatible.

typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;

extern "C" {

__device__ __forceinline__ float pi_sanitize(double v) {
    float f = (float)v;
    return isfinite(f) ? f : 0.0f;
}

__device__ __forceinline__ float pi_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float pi_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ void pi_quat_to_mat3(const double q[4], double R[9]) {
    double qx = q[0], qy = q[1], qz = q[2], qw = q[3];
    R[0] = 1.0 - 2.0 * (qy * qy + qz * qz);
    R[1] = 2.0 * (qx * qy - qz * qw);
    R[2] = 2.0 * (qx * qz + qy * qw);
    R[3] = 2.0 * (qx * qy + qz * qw);
    R[4] = 1.0 - 2.0 * (qx * qx + qz * qz);
    R[5] = 2.0 * (qy * qz - qx * qw);
    R[6] = 2.0 * (qx * qz - qy * qw);
    R[7] = 2.0 * (qy * qz + qx * qw);
    R[8] = 1.0 - 2.0 * (qx * qx + qy * qy);
}

// Single-thread observation encoder matching V2PolicyController::build_frame_into & encode_obs_scratch.
// Launch: grid=(1,1,1), block=(1,1,1)
__global__ void v2_policy_build_obs_kernel(
    const double* __restrict__ core_x,        // [D, 7]
    const double* __restrict__ core_v,        // [D, 6]
    const double* __restrict__ core_servo,    // [12]
    const double* __restrict__ cmd_3,         // [3]: (vx_cmd, wz_cmd, stop_flag)
    double v_cmd,
    int tracking_mode,
    int frame_size,
    int history_len,
    double ten_neutral,
    double ten_span,
    double yaw_span,
    double vx_scale,
    double wz_scale,
    double sensor_dt_s,
    int update_dq,
    int reset_fill_history,
    int push_history,
    const double* __restrict__ servo_des,     // [12]
    const double* __restrict__ prev_action,   // [17]
    double* __restrict__ prev_ten,            // [12]
    double* __restrict__ prev_yaw,            // [5]
    double* __restrict__ dq_ten,              // [12]
    double* __restrict__ dq_yaw,              // [5]
    int* __restrict__ just_reset,             // [1]
    float* __restrict__ frame_out,            // [frame_size]
    float* __restrict__ history               // [history_len * frame_size]
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    double q_yaw[5];
    double R_h[9];
    for (int j = 0; j < 5; ++j) {
        double ra[9], rb[9];
        pi_quat_to_mat3(core_x + (2 * j + 1) * 7 + 3, ra);
        pi_quat_to_mat3(core_x + (2 * j + 2) * 7 + 3, rb);
        double rel_00 = ra[0] * rb[0] + ra[3] * rb[3] + ra[6] * rb[6];
        double rel_10 = ra[1] * rb[0] + ra[4] * rb[3] + ra[7] * rb[6];
        q_yaw[j] = atan2(rel_10, rel_00);
    }
    pi_quat_to_mat3(core_x + 11 * 7 + 3, R_h);
    const double* wh = core_v + 11 * 6 + 3;
    double gyro[3] = {
        R_h[0] * wh[0] + R_h[3] * wh[1] + R_h[6] * wh[2],
        R_h[1] * wh[0] + R_h[4] * wh[1] + R_h[7] * wh[2],
        R_h[2] * wh[0] + R_h[5] * wh[1] + R_h[8] * wh[2]
    };
    double proj_g[3] = { -R_h[6], -R_h[7], -R_h[8] };
    double com_y = 0.0;
    for (int p = 0; p < 12; ++p) com_y += core_x[p * 7 + 1];
    com_y /= 12.0;

    if (update_dq && (*just_reset == 0)) {
        double inv_dt = 1.0 / fmax(sensor_dt_s, 1e-4);
        for (int i = 0; i < 12; ++i) {
            double s = core_servo[i];
            double d = (isfinite(s) && isfinite(prev_ten[i])) ? ((s - prev_ten[i]) * inv_dt) : 0.0;
            dq_ten[i] = 0.65 * dq_ten[i] + 0.35 * d;
            if (isfinite(s)) prev_ten[i] = s;
        }
        for (int j = 0; j < 5; ++j) {
            double y = q_yaw[j];
            double d = (isfinite(y) && isfinite(prev_yaw[j])) ? ((y - prev_yaw[j]) * inv_dt) : 0.0;
            dq_yaw[j] = 0.65 * dq_yaw[j] + 0.35 * d;
            if (isfinite(y)) prev_yaw[j] = y;
        }
    } else {
        for (int i = 0; i < 12; ++i) {
            dq_ten[i] = 0.0;
            prev_ten[i] = isfinite(core_servo[i]) ? core_servo[i] : ten_neutral;
        }
        for (int j = 0; j < 5; ++j) {
            dq_yaw[j] = 0.0;
            prev_yaw[j] = isfinite(q_yaw[j]) ? q_yaw[j] : 0.0;
        }
        *just_reset = 0;
    }

    int pos = 0;
    for (int i = 0; i < 12; ++i) frame_out[pos++] = pi_sanitize((core_servo[i] - ten_neutral) / ten_span);
    for (int i = 0; i < 12; ++i) frame_out[pos++] = pi_sanitize(fmax(-3.0, fmin(3.0, dq_ten[i] / 3.5)));
    for (int i = 0; i < 12; ++i) frame_out[pos++] = pi_sanitize(fmax(-2.0, fmin(2.0, (servo_des[i] - core_servo[i]) / ten_span)));
    for (int j = 0; j < 5; ++j)  frame_out[pos++] = pi_sanitize(fmax(-2.0, fmin(2.0, q_yaw[j] / yaw_span)));
    for (int j = 0; j < 5; ++j)  frame_out[pos++] = pi_sanitize(fmax(-3.0, fmin(3.0, dq_yaw[j] / 2.5)));
    for (int k = 0; k < 3; ++k)  frame_out[pos++] = pi_sanitize(gyro[k]);
    for (int k = 0; k < 3; ++k)  frame_out[pos++] = pi_sanitize(proj_g[k]);
    for (int i = 0; i < 17; ++i) frame_out[pos++] = pi_sanitize(prev_action[i]);
    if (tracking_mode) {
        frame_out[pos++] = pi_sanitize(cmd_3[0] / vx_scale);
        frame_out[pos++] = pi_sanitize(cmd_3[1] / wz_scale);
        frame_out[pos++] = pi_sanitize(cmd_3[2]);
    } else {
        double y_err = fmax(-2.0, fmin(2.0, -com_y / 0.15));
        frame_out[pos++] = pi_sanitize(v_cmd / 0.25);
        frame_out[pos++] = pi_sanitize(y_err);
    }

    if (reset_fill_history) {
        for (int t = 0; t < history_len; ++t) {
            int base = t * frame_size;
            for (int k = 0; k < frame_size; ++k) {
                history[base + k] = frame_out[k];
            }
        }
    } else if (push_history) {
        for (int t = 0; t < history_len - 1; ++t) {
            int dst = t * frame_size;
            int src = (t + 1) * frame_size;
            for (int k = 0; k < frame_size; ++k) {
                history[dst + k] = history[src + k];
            }
        }
        int last = (history_len - 1) * frame_size;
        for (int k = 0; k < frame_size; ++k) {
            history[last + k] = frame_out[k];
        }
    }
}

struct EstNetOffsets {
    int obs_mean;
    int obs_inv_std;
    int est_tcn0_w, est_tcn0_b;
    int est_tcn2_w, est_tcn2_b;
    int est_fc0_w, est_fc0_b;
    int est_ln1_w, est_ln1_b;
    int est_fc3_w, est_fc3_b;
    int est_ln4_w, est_ln4_b;
    int est_fc6_w, est_fc6_b;
    int act_tcn0_w, act_tcn0_b;
    int act_tcn2_w, act_tcn2_b;
    int act_fc0_w, act_fc0_b;
    int act_ln1_w, act_ln1_b;
    int act_fc3_w, act_fc3_b;
    int act_ln4_w, act_ln4_b;
    int act_fc6_w, act_fc6_b;
};

__device__ void pi_causal_conv1d_silu(
    int tid, int nt,
    const float* __restrict__ x_tm, int t_in, int c_in,
    const float* __restrict__ w, const float* __restrict__ b,
    int c_out, int t_out, int channel_major,
    float* __restrict__ out
) {
    const int k_sz = 3;
    const int stride = 2;
    const int left_pad = 2; // right_aligned = false
    int total = c_out * t_out;
    for (int idx = tid; idx < total; idx += nt) {
        int co = channel_major ? (idx / t_out) : (idx % c_out);
        int to = channel_major ? (idx - co * t_out) : (idx / c_out);
        float acc = b[co];
        for (int ci = 0; ci < c_in; ++ci) {
            const float* wk = w + (co * c_in + ci) * k_sz;
            for (int ki = 0; ki < k_sz; ++ki) {
                int p = to * stride + ki;
                if (p >= left_pad && (p - left_pad) < t_in) {
                    acc += wk[ki] * x_tm[(p - left_pad) * c_in + ci];
                }
            }
        }
        out[idx] = pi_silu(acc);
    }
}

__device__ void pi_linear(
    int tid, int nt,
    const float* __restrict__ x, int in_dim,
    const float* __restrict__ w, const float* __restrict__ b,
    int out_dim,
    float* __restrict__ y
) {
    for (int r = tid; r < out_dim; r += nt) {
        const float* wr = w + r * in_dim;
        float acc = b[r];
        for (int c = 0; c < in_dim; ++c) {
            acc += wr[c] * x[c];
        }
        y[r] = acc;
    }
}

__device__ void pi_layernorm_silu_inplace(
    int tid,
    float* __restrict__ x, int dim,
    const float* __restrict__ w, const float* __restrict__ b,
    double* __restrict__ s_mean_invstd
) {
    if (tid == 0) {
        double sum = 0.0;
        for (int i = 0; i < dim; ++i) sum += (double)x[i];
        double mean = sum / (double)dim;
        double var = 0.0;
        for (int i = 0; i < dim; ++i) {
            double d = (double)x[i] - mean;
            var += d * d;
        }
        double inv_std = 1.0 / sqrt(var / (double)dim + 1e-5);
        s_mean_invstd[0] = mean;
        s_mean_invstd[1] = inv_std;
    }
    __syncthreads();
    double mean = s_mean_invstd[0];
    double inv_std = s_mean_invstd[1];
    for (int i = tid; i < dim; i += blockDim.x) {
        float y = (float)(((double)x[i] - mean) * inv_std) * w[i] + b[i];
        x[i] = pi_silu(y);
    }
    __syncthreads();
}

// Single-block parallel EstNet+PPO forward pass matching serpworm_deploy_rs::EstNetModel::infer
// AND updating servo_des[12], yaw_des[5], prev_action[17] directly on GPU.
// Launch: grid=(1,1,1), block=(256,1,1)
__global__ void v2_policy_infer_estnet_kernel(
    const float* __restrict__ history,      // [H, F]
    const float* __restrict__ weights,
    EstNetOffsets off,
    int F, int H, int act_dim, int est_dim,
    int est_c1, int est_c2, int act_c1, int act_c2,
    int est_h1, int est_h2, int act_h1, int act_h2,
    int t1, int t2,
    float obs_clip,
    float mean_bound,
    int is_delta_mode,
    double delta_step_scale,
    double ten_neutral, double ten_span, double ten_lo, double ten_hi, double yaw_span,
    double* __restrict__ prev_action,       // [17]
    double* __restrict__ servo_des,         // [12]
    double* __restrict__ yaw_des,           // [5]
    float* __restrict__ out_action_dbg,     // nullable [act_dim]
    float* __restrict__ out_est_dbg         // nullable [est_dim]
) {
    // Shared buffers sized generously for EstNet (max H=24, F<=80, c<=64, h<=256, t2<=6 -> < 16 KB)
    __shared__ float s_seq[24 * 80];
    __shared__ float s_mid[12 * 64];
    __shared__ float s_enc[64 * 6 + 80 + 16];
    __shared__ float s_buf_a[512];
    __shared__ float s_buf_b[512];
    __shared__ float s_est[16];
    __shared__ float s_act[32];
    __shared__ double s_ln[2];

    int tid = threadIdx.x;
    int nt = blockDim.x;
    int total_hf = H * F;
    const float* om = weights + off.obs_mean;
    const float* ois = weights + off.obs_inv_std;
    for (int idx = tid; idx < total_hf; idx += nt) {
        int fi = idx % F;
        float v = (history[idx] - om[fi]) * ois[fi];
        s_seq[idx] = fmaxf(-obs_clip, fminf(obs_clip, v));
    }
    __syncthreads();

    int latest = (H - 1) * F;

    // 1. EstNet branch
    pi_causal_conv1d_silu(tid, nt, s_seq, H, F, weights + off.est_tcn0_w, weights + off.est_tcn0_b, est_c1, t1, 0, s_mid);
    __syncthreads();
    int est_flat = est_c2 * t2;
    pi_causal_conv1d_silu(tid, nt, s_mid, t1, est_c1, weights + off.est_tcn2_w, weights + off.est_tcn2_b, est_c2, t2, 1, s_enc);
    for (int i = tid; i < F; i += nt) s_enc[est_flat + i] = s_seq[latest + i];
    __syncthreads();

    pi_linear(tid, nt, s_enc, est_flat + F, weights + off.est_fc0_w, weights + off.est_fc0_b, est_h1, s_buf_a);
    __syncthreads();
    pi_layernorm_silu_inplace(tid, s_buf_a, est_h1, weights + off.est_ln1_w, weights + off.est_ln1_b, s_ln);
    pi_linear(tid, nt, s_buf_a, est_h1, weights + off.est_fc3_w, weights + off.est_fc3_b, est_h2, s_buf_b);
    __syncthreads();
    pi_layernorm_silu_inplace(tid, s_buf_b, est_h2, weights + off.est_ln4_w, weights + off.est_ln4_b, s_ln);
    pi_linear(tid, nt, s_buf_b, est_h2, weights + off.est_fc6_w, weights + off.est_fc6_b, est_dim, s_est);
    __syncthreads();

    if (tid == 0) {
        if (est_dim == 7) {
            s_est[3] = pi_sigmoid(s_est[3]);
            s_est[4] = tanhf(s_est[4]);
            s_est[5] = pi_sigmoid(s_est[5]);
            s_est[6] = pi_sigmoid(s_est[6]);
        } else if (est_dim == 11) {
            s_est[3] = pi_sigmoid(s_est[3]);
            s_est[4] = tanhf(s_est[4]);
            for (int i = 5; i < 11; ++i) s_est[i] = pi_sigmoid(s_est[i]);
        }
        if (out_est_dbg != nullptr) {
            for (int i = 0; i < est_dim; ++i) out_est_dbg[i] = s_est[i];
        }
    }
    __syncthreads();

    // 2. Actor branch
    pi_causal_conv1d_silu(tid, nt, s_seq, H, F, weights + off.act_tcn0_w, weights + off.act_tcn0_b, act_c1, t1, 0, s_mid);
    __syncthreads();
    int act_flat = act_c2 * t2;
    pi_causal_conv1d_silu(tid, nt, s_mid, t1, act_c1, weights + off.act_tcn2_w, weights + off.act_tcn2_b, act_c2, t2, 1, s_enc);
    for (int i = tid; i < F; i += nt) s_enc[act_flat + i] = s_seq[latest + i];
    for (int i = tid; i < est_dim; i += nt) s_enc[act_flat + F + i] = s_est[i];
    __syncthreads();

    pi_linear(tid, nt, s_enc, act_flat + F + est_dim, weights + off.act_fc0_w, weights + off.act_fc0_b, act_h1, s_buf_a);
    __syncthreads();
    pi_layernorm_silu_inplace(tid, s_buf_a, act_h1, weights + off.act_ln1_w, weights + off.act_ln1_b, s_ln);
    pi_linear(tid, nt, s_buf_a, act_h1, weights + off.act_fc3_w, weights + off.act_fc3_b, act_h2, s_buf_b);
    __syncthreads();
    pi_layernorm_silu_inplace(tid, s_buf_b, act_h2, weights + off.act_ln4_w, weights + off.act_ln4_b, s_ln);
    pi_linear(tid, nt, s_buf_b, act_h2, weights + off.act_fc6_w, weights + off.act_fc6_b, act_dim, s_act);
    __syncthreads();

    if (tid == 0) {
        float inv_mb = 1.0f / mean_bound;
        for (int i = 0; i < act_dim; ++i) {
            float mean = mean_bound * tanhf(s_act[i] * inv_mb);
            float out_a = tanhf(mean);
            if (out_action_dbg != nullptr) out_action_dbg[i] = out_a;
            double raw = (double)out_a;
            double a = isfinite(raw) ? fmax(-1.0, fmin(1.0, raw)) : 0.0;
            double u = is_delta_mode ? fmax(-1.0, fmin(1.0, prev_action[i] + a * delta_step_scale)) : a;
            prev_action[i] = u;
        }
        for (int i = 0; i < 12; ++i) {
            servo_des[i] = fmax(ten_lo, fmin(ten_hi, ten_neutral + prev_action[i] * ten_span));
        }
        for (int j = 0; j < 5; ++j) {
            yaw_des[j] = fmax(-yaw_span, fmin(yaw_span, prev_action[12 + j] * yaw_span));
        }
    }
}

// First-order exponential filter + slew clamp straight into core.d_target[12] / core.d_yaw_tgt[5].
// Launch: grid=(1,1,1), block=(17,1,1)
__global__ void v2_policy_step_actuator_kernel(
    int is_settle,
    const double* __restrict__ servo_des,     // [12]
    const double* __restrict__ yaw_des,       // [5]
    double dt_tick,
    double servo_tau, double servo_slew_rad_s,
    double yaw_tau, double yaw_slew_rad_s,
    double ten_neutral, double ten_lo, double ten_hi, double yaw_span,
    double* __restrict__ core_target,         // [12]
    double* __restrict__ core_yaw             // [5]
) {
    int tid = threadIdx.x;
    if (tid >= 17) return;
    double dt = isfinite(dt_tick) ? fmax(dt_tick, 1e-5) : 0.02;
    if (tid < 12) {
        if (is_settle) {
            core_target[tid] = ten_neutral;
        } else {
            double a_s = 1.0 - exp(-dt / fmax(servo_tau, 1e-4));
            double s_cap = servo_slew_rad_s * dt;
            double cur = core_target[tid];
            double delta = fmax(-s_cap, fmin(s_cap, a_s * (servo_des[tid] - cur)));
            core_target[tid] = fmax(ten_lo, fmin(ten_hi, cur + delta));
        }
    } else {
        int j = tid - 12;
        if (is_settle) {
            core_yaw[j] = 0.0;
        } else {
            double a_y = 1.0 - exp(-dt / fmax(yaw_tau, 1e-4));
            double y_cap = yaw_slew_rad_s * dt;
            double cur = core_yaw[j];
            double delta = fmax(-y_cap, fmin(y_cap, a_y * (yaw_des[j] - cur)));
            core_yaw[j] = fmax(-yaw_span, fmin(yaw_span, cur + delta));
        }
    }
}

} // extern "C"
