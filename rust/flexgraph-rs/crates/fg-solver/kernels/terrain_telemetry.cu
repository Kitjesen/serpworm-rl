// GPU-resident terrain heightfield reconstruction, clearance probes, wake rut depth,
// and DEM stone motion statistics for zero-D2H telemetry & zero-copy PBR rendering.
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

__device__ __forceinline__ int tt_float_to_ordered_int(float f) {
    int i = __float_as_int(f);
    return (i >= 0) ? i : (i ^ 0x7fffffff);
}

__device__ __forceinline__ float tt_ordered_int_to_float(int i) {
    return __int_as_float((i >= 0) ? i : (i ^ 0x7fffffff));
}

__device__ __forceinline__ float tt_median_sort(float* a, int n) {
    for (int i = 1; i < n; ++i) {
        float key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) {
            a[j + 1] = a[j];
            --j;
        }
        a[j + 1] = key;
    }
    if (n & 1) return a[n >> 1];
    return 0.5f * (a[(n >> 1) - 1] + a[n >> 1]);
}

__device__ __forceinline__ float tt_median9(float* a) {
    for (int i = 1; i < 9; ++i) {
        float key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) {
            a[j + 1] = a[j];
            --j;
        }
        a[j + 1] = key;
    }
    return a[4];
}

__device__ __forceinline__ void tt_quat_rotate_f64(const double q[4], const double v[3], double out[3]) {
    double qx = q[0], qy = q[1], qz = q[2], qw = q[3];
    double tx = 2.0 * (qy * v[2] - qz * v[1]);
    double ty = 2.0 * (qz * v[0] - qx * v[2]);
    double tz = 2.0 * (qx * v[1] - qy * v[0]);
    out[0] = v[0] + qw * tx + (qy * tz - qz * ty);
    out[1] = v[1] + qw * ty + (qz * tx - qx * tz);
    out[2] = v[2] + qw * tz + (qx * ty - qy * tx);
}

__global__ void mpm_hf_clear_f32_kernel(float* __restrict__ buf, int n, float val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) buf[idx] = val;
}

__global__ void mpm_hf_clear_i32_kernel(int* __restrict__ buf, int n, int val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) buf[idx] = val;
}

__global__ void mpm_hf_coarse_max_kernel(
    int n_particles,
    const float* __restrict__ pts,
    const float* __restrict__ vels,
    int nx_c,
    int ny_c,
    float x0,
    float x1,
    float y0,
    float y1,
    float z_max_surface,
    int* __restrict__ hfc_ordered,
    int* __restrict__ finite_flag
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_particles) return;
    float px = pts[i * 3 + 0];
    float py = pts[i * 3 + 1];
    float pz = pts[i * 3 + 2];
    float vx = vels[i * 3 + 0];
    float vy = vels[i * 3 + 1];
    float vz = vels[i * 3 + 2];
    if (!isfinite(px) || !isfinite(py) || !isfinite(pz) ||
        !isfinite(vx) || !isfinite(vy) || !isfinite(vz)) {
        if (finite_flag != nullptr) atomicExch(finite_flag, 0);
        return;
    }
    if (px >= x0 && px < x1 && py >= y0 && py < y1 && pz <= z_max_surface && vz <= 0.35f) {
        float inv_lx = 1.0f / fmaxf(x1 - x0, 1e-9f);
        float inv_ly = 1.0f / fmaxf(y1 - y0, 1e-9f);
        int ix = (int)floorf((px - x0) * inv_lx * (float)nx_c);
        int iy = (int)floorf((py - y0) * inv_ly * (float)ny_c);
        ix = max(0, min(nx_c - 1, ix));
        iy = max(0, min(ny_c - 1, iy));
        atomicMax(hfc_ordered + ix * ny_c + iy, tt_float_to_ordered_int(pz));
    }
}

__global__ void mpm_hf_coarse_median_cap_kernel(
    const int* __restrict__ hfc_ordered,
    int nx_c,
    int ny_c,
    float sentinel,
    float* __restrict__ hfc_cap
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx_c * ny_c) return;
    int ix = idx / ny_c;
    int iy = idx - ix * ny_c;
    float vals[9];
    int cnt = 0;
    for (int ox = -1; ox <= 1; ++ox) {
        int rx = max(0, min(nx_c - 1, ix + ox));
        for (int oy = -1; oy <= 1; ++oy) {
            int ry = max(0, min(ny_c - 1, iy + oy));
            float v = tt_ordered_int_to_float(hfc_ordered[rx * ny_c + ry]);
            if (v > sentinel + 0.5f) {
                vals[cnt++] = v;
            }
        }
    }
    if (cnt >= 2) {
        hfc_cap[idx] = tt_median_sort(vals, cnt) + 0.0025f;
    } else {
        hfc_cap[idx] = 1.0e30f;
    }
}

__global__ void mpm_hf_fine_splat_kernel(
    int n_particles,
    const float* __restrict__ pts,
    const float* __restrict__ vels,
    int nx_c,
    int ny_c,
    const float* __restrict__ hfc_cap,
    int nx,
    int ny,
    float x0,
    float x1,
    float y0,
    float y1,
    float z_max_surface,
    float r2_max,
    int* __restrict__ hf_ordered
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_particles) return;
    float px = pts[i * 3 + 0];
    float py = pts[i * 3 + 1];
    float pz = pts[i * 3 + 2];
    float vz = vels[i * 3 + 2];
    if (!isfinite(px) || !isfinite(py) || !isfinite(pz) || !isfinite(vz)) return;
    if (!(px >= x0 && px < x1 && py >= y0 && py < y1 && pz <= z_max_surface && vz <= 0.35f)) return;

    float inv_lx = 1.0f / fmaxf(x1 - x0, 1e-9f);
    float inv_ly = 1.0f / fmaxf(y1 - y0, 1e-9f);
    int ixc = max(0, min(nx_c - 1, (int)floorf((px - x0) * inv_lx * (float)nx_c)));
    int iyc = max(0, min(ny_c - 1, (int)floorf((py - y0) * inv_ly * (float)ny_c)));
    if (pz > hfc_cap[ixc * ny_c + iyc]) return;

    float dx_h = (x1 - x0) / (float)nx;
    float dy_h = (y1 - y0) / (float)ny;
    float fx = (px - x0) * inv_lx * (float)nx - 0.5f;
    float fy = (py - y0) * inv_ly * (float)ny - 0.5f;
    int ic = (int)rintf(fx);
    int jc = (int)rintf(fy);
    for (int ox = -1; ox <= 1; ++ox) {
        int ix = ic + ox;
        if (ix < 0 || ix >= nx) continue;
        float ddx = (fx - (float)ix) * dx_h;
        for (int oy = -1; oy <= 1; ++oy) {
            int iy = jc + oy;
            if (iy < 0 || iy >= ny) continue;
            float ddy = (fy - (float)iy) * dy_h;
            float d2 = ddx * ddx + ddy * ddy;
            if (d2 <= r2_max) {
                float zd = pz - 0.35f * sqrtf(d2);
                atomicMax(hf_ordered + ix * ny + iy, tt_float_to_ordered_int(zd));
            }
        }
    }
}

__global__ void mpm_hf_init_mask_kernel(
    const int* __restrict__ hf_ordered,
    int n,
    float sentinel,
    float* __restrict__ m_out,
    float* __restrict__ v_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = tt_ordered_int_to_float(hf_ordered[idx]);
    if (v > sentinel + 0.5f) {
        m_out[idx] = 1.0f;
        v_out[idx] = v;
    } else {
        m_out[idx] = 0.0f;
        v_out[idx] = 0.0f;
    }
}

__global__ void mpm_hf_fill_pass_kernel(
    const float* __restrict__ m_in,
    const float* __restrict__ v_in,
    int nx,
    int ny,
    float* __restrict__ m_out,
    float* __restrict__ v_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny) return;
    float m_cur = m_in[idx];
    if (m_cur >= 0.5f) {
        m_out[idx] = m_cur;
        v_out[idx] = v_in[idx];
        return;
    }
    const float wk[9] = {
        0.0625f, 0.125f, 0.0625f,
        0.125f,  0.25f,  0.125f,
        0.0625f, 0.125f, 0.0625f
    };
    int ix = idx / ny;
    int iy = idx - ix * ny;
    float num = 0.0f, den = 0.0f;
    int k = 0;
    for (int ox = -1; ox <= 1; ++ox) {
        int rx = max(0, min(nx - 1, ix + ox));
        for (int oy = -1; oy <= 1; ++oy) {
            int ry = max(0, min(ny - 1, iy + oy));
            int ridx = rx * ny + ry;
            float w = wk[k++];
            num += w * v_in[ridx];
            den += w * m_in[ridx];
        }
    }
    if (den > 1e-6f) {
        v_out[idx] = num / den;
        m_out[idx] = 1.0f;
    } else {
        v_out[idx] = 0.0f;
        m_out[idx] = 0.0f;
    }
}

__global__ void mpm_hf_median_clamp_kernel(
    const float* __restrict__ m_in,
    const float* __restrict__ v_in,
    int nx,
    int ny,
    float z_floor,
    float* __restrict__ hf_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny) return;
    int ix = idx / ny;
    int iy = idx - ix * ny;
    float pat[9];
    int k = 0;
    for (int ox = -1; ox <= 1; ++ox) {
        int rx = max(0, min(nx - 1, ix + ox));
        for (int oy = -1; oy <= 1; ++oy) {
            int ry = max(0, min(ny - 1, iy + oy));
            int ridx = rx * ny + ry;
            pat[k++] = (m_in[ridx] > 0.5f) ? v_in[ridx] : z_floor;
        }
    }
    float v_center = (m_in[idx] > 0.5f) ? v_in[idx] : z_floor;
    float med = tt_median9(pat);
    hf_out[idx] = fmaxf(med - 0.0045f, fminf(v_center, med + 0.0015f));
}

__global__ void mpm_hf_smooth_med9_kernel(
    const float* __restrict__ hf_in,
    int nx,
    int ny,
    float* __restrict__ hf_out
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nx * ny) return;
    int ix = idx / ny;
    int iy = idx - ix * ny;
    float pat[9];
    int k = 0;
    for (int ox = -1; ox <= 1; ++ox) {
        int rx = max(0, min(nx - 1, ix + ox));
        for (int oy = -1; oy <= 1; ++oy) {
            int ry = max(0, min(ny - 1, iy + oy));
            pat[k++] = hf_in[rx * ny + ry];
        }
    }
    hf_out[idx] = tt_median9(pat);
}

// Compute head (6 probes on p=11) and tail (3 probes on p=0) underside clearances (mm) on GPU.
// Launch: grid=(1,1,1), block=(1,1,1)
__global__ void hf_clearance_probe_kernel(
    const double* __restrict__ core_x,       // [B, D, 7]
    const double* __restrict__ head_pts_loc, // [6, 3]
    const double* __restrict__ tail_pts_loc, // [3, 3]
    const float* __restrict__ hf_surf,       // [nx, ny]
    int nx,
    int ny,
    float hx0,
    float hx1,
    float hy0,
    float hy1,
    float* __restrict__ out_clr_mm           // [2]: [min_head_mm, min_tail_mm]
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const double* p_h = core_x + 11 * 7;
    const double* p_t = core_x + 0 * 7;
    double q_h[4] = { p_h[3], p_h[4], p_h[5], p_h[6] };
    double q_t[4] = { p_t[3], p_t[4], p_t[5], p_t[6] };
    double inv_dx = 1.0 / fmax((double)(hx1 - hx0), 1e-6);
    double inv_dy = 1.0 / fmax((double)(hy1 - hy0), 1e-6);

    double min_h = 1.0e30;
    for (int k = 0; k < 6; ++k) {
        double loc[3] = { head_pts_loc[k * 3], head_pts_loc[k * 3 + 1], head_pts_loc[k * 3 + 2] };
        double rot[3];
        tt_quat_rotate_f64(q_h, loc, rot);
        double wx = p_h[0] + rot[0], wy = p_h[1] + rot[1], wz = p_h[2] + rot[2];
        int ix = max(0, min(nx - 1, (int)llround((wx - (double)hx0) * inv_dx * (double)(nx - 1))));
        int iy = max(0, min(ny - 1, (int)llround((wy - (double)hy0) * inv_dy * (double)(ny - 1))));
        double clr = (wz - (double)hf_surf[ix * ny + iy]) * 1000.0;
        if (clr < min_h) min_h = clr;
    }
    double min_t = 1.0e30;
    for (int k = 0; k < 3; ++k) {
        double loc[3] = { tail_pts_loc[k * 3], tail_pts_loc[k * 3 + 1], tail_pts_loc[k * 3 + 2] };
        double rot[3];
        tt_quat_rotate_f64(q_t, loc, rot);
        double wx = p_t[0] + rot[0], wy = p_t[1] + rot[1], wz = p_t[2] + rot[2];
        int ix = max(0, min(nx - 1, (int)llround((wx - (double)hx0) * inv_dx * (double)(nx - 1))));
        int iy = max(0, min(ny - 1, (int)llround((wy - (double)hy0) * inv_dy * (double)(ny - 1))));
        double clr = (wz - (double)hf_surf[ix * ny + iy]) * 1000.0;
        if (clr < min_t) min_t = clr;
    }
    out_clr_mm[0] = (float)min_h;
    out_clr_mm[1] = (float)min_t;
}

// Compute wake rut depth (mm) comparing current heightfield vs initial settled heightfield.
// Launch: grid=(1,1,1), block=(1,1,1)
__global__ void mpm_rut_depth_kernel(
    const float* __restrict__ hf_cur,
    const float* __restrict__ hf_init,
    int nx,
    int ny,
    float hx0,
    float hx1,
    float hy0,
    float hy1,
    double init_tail_x,
    const double* __restrict__ core_x,
    float* __restrict__ out_rut_mm
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    double end_tail_x = core_x[0];
    double inv_nx = (nx > 1) ? (double)(hx1 - hx0) / (double)(nx - 1) : 0.0;
    double inv_ny = (ny > 1) ? (double)(hy1 - hy0) / (double)(ny - 1) : 0.0;
    int wake_cnt = 0;
    for (int ix = 0; ix < nx; ++ix) {
        double hxv = (double)hx0 + (double)ix * inv_nx;
        if (hxv >= end_tail_x + 0.04 && hxv <= init_tail_x - 0.01) ++wake_cnt;
    }
    bool use_wake = (wake_cnt >= 2);
    double rut_mm = -1.0e30;
    for (int iy = 0; iy < ny; ++iy) {
        double ay = fabs((double)hy0 + (double)iy * inv_ny);
        if (ay >= 0.014 && ay <= 0.044) {
            double sum_dh = 0.0;
            int cnt = 0;
            for (int ix = 0; ix < nx; ++ix) {
                if (use_wake) {
                    double hxv = (double)hx0 + (double)ix * inv_nx;
                    if (!(hxv >= end_tail_x + 0.04 && hxv <= init_tail_x - 0.01)) continue;
                }
                int idx = ix * ny + iy;
                sum_dh += ((double)(hf_cur[idx] - hf_init[idx])) * 1000.0;
                ++cnt;
            }
            if (cnt > 0) {
                double mean_dh = sum_dh / (double)cnt;
                if (-mean_dh > rut_mm) rut_mm = -mean_dh;
            }
        }
    }
    out_rut_mm[0] = (rut_mm > -1.0e20) ? (float)rut_mm : 0.0f;
}

// Compute 90th-percentile DEM stone top clearance under 6 head + 3 tail probes directly on GPU.
// Maintains a descending top-32 buffer (exact 90th percentile for up to 320 stones in r=35mm).
// Launch: grid=(1,1,1), block=(9,1,1)
__global__ void dem_clearance_probe_kernel(
    int n_stones,
    const float* __restrict__ stone_x,
    const float* __restrict__ stone_r,
    const double* __restrict__ core_x,
    const double* __restrict__ head_pts_loc, // [6, 3]
    const double* __restrict__ tail_pts_loc, // [3, 3]
    float top_default,
    float* __restrict__ out_clr_mm           // [2]
) {
    int tid = threadIdx.x;
    if (tid >= 9) return;
    __shared__ float s_clr[9];

    bool is_head = (tid < 6);
    int k = is_head ? tid : (tid - 6);
    const double* p_b = is_head ? (core_x + 11 * 7) : core_x;
    const double* loc_ptr = is_head ? (head_pts_loc + k * 3) : (tail_pts_loc + k * 3);
    double q[4] = { p_b[3], p_b[4], p_b[5], p_b[6] };
    double loc[3] = { loc_ptr[0], loc_ptr[1], loc_ptr[2] };
    double rot[3];
    tt_quat_rotate_f64(q, loc, rot);
    double wx = p_b[0] + rot[0];
    double wy = p_b[1] + rot[1];
    double wz = p_b[2] + rot[2];

    const int TOP_K = 32;
    float top_vals[TOP_K];
    int stored = 0;
    int total = 0;
    const float r2_lim = 0.035f * 0.035f;

    for (int i = 0; i < n_stones; ++i) {
        float dx = stone_x[i * 3 + 0] - (float)wx;
        float dy = stone_x[i * 3 + 1] - (float)wy;
        if (dx * dx + dy * dy <= r2_lim) {
            float ztop = stone_x[i * 3 + 2] + stone_r[i];
            ++total;
            if (stored < TOP_K) {
                int pos = stored++;
                while (pos > 0 && top_vals[pos - 1] < ztop) {
                    top_vals[pos] = top_vals[pos - 1];
                    --pos;
                }
                top_vals[pos] = ztop;
            } else if (ztop > top_vals[TOP_K - 1]) {
                int pos = TOP_K - 1;
                while (pos > 0 && top_vals[pos - 1] < ztop) {
                    top_vals[pos] = top_vals[pos - 1];
                    --pos;
                }
                top_vals[pos] = ztop;
            }
        }
    }

    float zg = top_default;
    if (total > 0) {
        float asc_idx = 0.90f * (float)(total - 1);
        float desc_idx = (float)(total - 1) - asc_idx;
        int d_lo = max(0, min(stored - 1, (int)floorf(desc_idx)));
        int d_hi = max(0, min(stored - 1, (int)ceilf(desc_idx)));
        float w = desc_idx - floorf(desc_idx);
        zg = top_vals[d_lo] * (1.0f - w) + top_vals[d_hi] * w;
    }
    s_clr[tid] = (float)((wz - (double)zg) * 1000.0);
    __syncthreads();

    if (tid == 0) {
        float mh = s_clr[0];
        for (int i = 1; i < 6; ++i) mh = fminf(mh, s_clr[i]);
        float mt = s_clr[6];
        for (int i = 7; i < 9; ++i) mt = fminf(mt, s_clr[i]);
        out_clr_mm[0] = mh;
        out_clr_mm[1] = mt;
    }
}

// Accumulate DEM stone motion statistics (>5 mm moved count, total rotation deg, finite flag).
// out_stats_u64: [moved_gt_5mm_u64, rot_sum_mdeg_u64] or float/int: use int moved + double rot_sum + int finite.
__global__ void dem_motion_stats_kernel(
    int n_stones,
    const float* __restrict__ stone_x,
    const float* __restrict__ stone_v,
    const float* __restrict__ stone_q,
    const float* __restrict__ init_x,
    const float* __restrict__ init_q,
    int* __restrict__ out_moved_gt_5mm,
    double* __restrict__ out_rot_sum_deg,
    int* __restrict__ out_finite_flag
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_stones) return;
    float px = stone_x[i * 3 + 0], py = stone_x[i * 3 + 1], pz = stone_x[i * 3 + 2];
    float vx = stone_v[i * 3 + 0], vy = stone_v[i * 3 + 1], vz = stone_v[i * 3 + 2];
    if (!isfinite(px) || !isfinite(py) || !isfinite(pz) ||
        !isfinite(vx) || !isfinite(vy) || !isfinite(vz)) {
        atomicExch(out_finite_flag, 0);
        return;
    }
    float dx = px - init_x[i * 3 + 0];
    float dy = py - init_x[i * 3 + 1];
    float dz = pz - init_x[i * 3 + 2];
    if (dx * dx + dy * dy + dz * dz > 0.005f * 0.005f) {
        atomicAdd(out_moved_gt_5mm, 1);
    }
    double dot = fabs(
        (double)stone_q[i * 4 + 0] * (double)init_q[i * 4 + 0] +
        (double)stone_q[i * 4 + 1] * (double)init_q[i * 4 + 1] +
        (double)stone_q[i * 4 + 2] * (double)init_q[i * 4 + 2] +
        (double)stone_q[i * 4 + 3] * (double)init_q[i * 4 + 3]
    );
    if (dot > 1.0) dot = 1.0;
    double deg = 2.0 * acos(dot) * 57.29577951308232;
    if (isfinite(deg)) {
        atomicAdd(out_rot_sum_deg, deg);
    }
}

} // extern "C"
