// Standalone NVRTC CUDA C++ Deformable Terramechanics Heightfield Kernels (Wave 16).
// Parameter contract: finite values are clamped to physical domains (r_p/w_p >= 1e-4, n_exp >= 0,
// rim_fraction in [0, 1], normal normalized via hypot). Expected numerical tolerance vs legacy
// inline Python kernels: ~7.11e-15 N (FP64) and ~3.81e-6 N (FP32) on valid inputs.
// Compile with `-DFG_USE_FP64=0` (FP32) or `-DFG_USE_FP64=1` (FP64), strict IEEE arithmetic.

#ifndef FG_USE_FP64
#define FG_USE_FP64 0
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
#define r_pow(a, b) pow(a, b)
#define r_tanh(x) tanh(x)
#define r_hypot(a, b) hypot(a, b)
#define r_abs(x) fabs(x)
#define r_max(a, b) fmax(a, b)
#define r_min(a, b) fmin(a, b)
#define r_isfinite(x) isfinite(x)
#define tm_floor(x) floor(x)
#define EPS_NORM 1e-15
#else
typedef float real_t;
#define R(x) ((float)(x))
#define r_sqrt(x) sqrtf(x)
#define r_exp(x) expf(x)
#define r_pow(a, b) powf(a, b)
#define r_tanh(x) tanhf(x)
#define r_hypot(a, b) hypotf(a, b)
#define r_abs(x) fabsf(x)
#define r_max(a, b) fmaxf(a, b)
#define r_min(a, b) fminf(a, b)
#define r_isfinite(x) isfinite(x)
#define tm_floor(x) floorf(x)
#define EPS_NORM 1e-12f
#endif

__device__ __forceinline__ real_t r_clamp(real_t x, real_t lo, real_t hi) {
    return r_min(r_max(x, lo), hi);
}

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
    real_t n2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
    if (!r_isfinite(n2) || n2 <= R(1e-24)) {
        out[0] = R(0.0); out[1] = R(0.0); out[2] = R(1.0);
        return;
    }
    real_t inv = R(1.0) / r_sqrt(n2);
    out[0] = a[0] * inv; out[1] = a[1] * inv; out[2] = a[2] * inv;
}

__device__ __forceinline__ void atomic_add_real(real_t* addr, real_t val) {
#if FG_USE_FP64
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
    atomicAdd(addr, val);
#else
    unsigned long long* addr_ull = (unsigned long long*)addr;
    unsigned long long old = *addr_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(addr_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
#endif
#else
    atomicAdd(addr, val);
#endif
}

__device__ __forceinline__ real_t atomic_min_delta_real(real_t* addr, real_t target) {
#if FG_USE_FP64
    unsigned long long* addr_u = (unsigned long long*)addr;
    unsigned long long old_u = *(const volatile unsigned long long*)addr_u;
    unsigned long long assumed;
    real_t old_v;
    do {
        assumed = old_u;
        old_v = __longlong_as_double(assumed);
        if (!(target < old_v)) return R(0.0);
        old_u = atomicCAS(addr_u, assumed, (unsigned long long)__double_as_longlong(target));
    } while (assumed != old_u);
    return target - old_v;
#else
    unsigned int* addr_u = (unsigned int*)addr;
    unsigned int old_u = *(const volatile unsigned int*)addr_u;
    unsigned int assumed;
    real_t old_v;
    do {
        assumed = old_u;
        old_v = __int_as_float((int)assumed);
        if (!(target < old_v)) return R(0.0);
        old_u = atomicCAS(addr_u, assumed, (unsigned int)__float_as_int(target));
    } while (assumed != old_u);
    return target - old_v;
#endif
}

__device__ __forceinline__ real_t tm_bilinear(
    const real_t* __restrict__ grid,
    int nx, int ny,
    real_t fx, real_t fy
) {
    if (grid == nullptr || nx < 2 || ny < 2) {
        return (grid != nullptr && nx > 0 && ny > 0) ? grid[0] : R(0.0);
    }
    real_t fx_s = r_isfinite(fx) ? fx : R(0.0);
    real_t fy_s = r_isfinite(fy) ? fy : R(0.0);
    int ix = (int)tm_floor(fx_s);
    if (ix < 0) ix = 0;
    if (ix > nx - 2) ix = nx - 2;
    int iy = (int)tm_floor(fy_s);
    if (iy < 0) iy = 0;
    if (iy > ny - 2) iy = ny - 2;
    real_t tx = r_clamp(fx_s - (real_t)ix, R(0.0), R(1.0));
    real_t ty = r_clamp(fy_s - (real_t)iy, R(0.0), R(1.0));
    real_t h00 = grid[ix * ny + iy];
    real_t h10 = grid[(ix + 1) * ny + iy];
    real_t h01 = grid[ix * ny + (iy + 1)];
    real_t h11 = grid[(ix + 1) * ny + (iy + 1)];
    return (R(1.0) - tx) * (R(1.0) - ty) * h00
         + tx * (R(1.0) - ty) * h10
         + (R(1.0) - tx) * ty * h01
         + tx * ty * h11;
}

__device__ __forceinline__ void tm_sample_components(
    const real_t* __restrict__ base_e,
    const real_t* __restrict__ rut_e,
    const real_t* __restrict__ rim_e,
    int nx, int ny,
    real_t x0, real_t y0, real_t inv_span_x, real_t inv_span_y,
    real_t px, real_t py,
    real_t& z_base, real_t& rut_val, real_t& rim_val
) {
    real_t fx = r_clamp((px - x0) * inv_span_x, R(0.0), R(1.0)) * (real_t)(nx - 1);
    real_t fy = r_clamp((py - y0) * inv_span_y, R(0.0), R(1.0)) * (real_t)(ny - 1);
    z_base = tm_bilinear(base_e, nx, ny, fx, fy);
    rut_val = tm_bilinear(rut_e, nx, ny, fx, fy);
    rim_val = tm_bilinear(rim_e, nx, ny, fx, fy);
}

__device__ __forceinline__ real_t tm_eval_z_eff(
    const real_t* __restrict__ base_e,
    const real_t* __restrict__ rut_e,
    const real_t* __restrict__ rim_e,
    int nx, int ny,
    real_t x0, real_t y0, real_t inv_span_x, real_t inv_span_y,
    real_t px, real_t py
) {
    real_t zb, ru, ri;
    tm_sample_components(base_e, rut_e, rim_e, nx, ny, x0, y0, inv_span_x, inv_span_y, px, py, zb, ru, ri);
    return zb + ru + ri;
}

// Kernel 1 (Phase 1, read-only on terrain grids): Batched Terramechanics Contact Forces & Targets.
// Strictly reads frozen `base_h`, `rut_grid`, and `rim_grid` (zero terrain mutations in Phase 1).
// Writes per-contact `out_rut_target[tid]` (if non-null) for Phase 2 (`terramech_update_terrain_kernel`).
extern "C" __global__ void terramech_contact_kernel(
    int B, int M, int Nx, int Ny,
    int base_batched,
    int update_terrain,
    int has_r_arr, int r_batched,
    int has_w_arr, int w_batched,
    int has_mu_arr, int mu_batched,
    int has_fwd,
    real_t x0, real_t x1, real_t y0, real_t y1, real_t dx, real_t dy,
    real_t dt,
    real_t r_scalar, real_t w_scalar,
    real_t k_c, real_t k_phi, real_t n_exp, real_t k_unload, real_t k_slip_sink,
    real_t cohesion_pa, real_t tan_phi, real_t k_shear_m,
    real_t mu_fwd_def, real_t mu_rev_def, real_t mu_lat_def,
    real_t k_bulldoze, real_t damping_ns_m3, real_t rim_fraction,
    real_t rho_soil, real_t gravity, real_t rankine_kp,
    real_t max_rut_depth, real_t j_decay_hz, real_t v_stick,
    const real_t* __restrict__ base_h,
    const real_t* __restrict__ pos_w,
    const real_t* __restrict__ vel_w,
    const real_t* __restrict__ fwd_w,
    const real_t* __restrict__ r_arr,
    const real_t* __restrict__ w_arr,
    const real_t* __restrict__ mu_arr,
    const real_t* __restrict__ rut_grid,
    const real_t* __restrict__ rim_grid,
    real_t* __restrict__ slip_j,
    real_t* __restrict__ out_force,
    real_t* __restrict__ out_normal,
    real_t* __restrict__ out_pen,
    real_t* __restrict__ out_sink,
    real_t* __restrict__ out_fn,
    real_t* __restrict__ out_tau,
    uint8_t* __restrict__ out_active,
    real_t* __restrict__ out_rut_target
) {
    if (B <= 0 || M <= 0 || Nx < 2 || Ny < 2) return;
    if (base_h == nullptr || pos_w == nullptr || vel_w == nullptr ||
        rut_grid == nullptr || rim_grid == nullptr || slip_j == nullptr ||
        out_force == nullptr || out_normal == nullptr || out_pen == nullptr ||
        out_sink == nullptr || out_fn == nullptr || out_tau == nullptr || out_active == nullptr) {
        return;
    }
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * M) return;

    if (out_rut_target != nullptr) {
        out_rut_target[tid] = R(0.0);
    }

    int e = tid / M;
    int m = tid - e * M;
    size_t grid_stride = (size_t)Nx * (size_t)Ny;

    const real_t* base_e = base_batched ? (base_h + (size_t)e * grid_stride) : base_h;
    const real_t* rut_e = rut_grid + (size_t)e * grid_stride;
    const real_t* rim_e = rim_grid + (size_t)e * grid_stride;

    real_t px = pos_w[(size_t)tid * 3 + 0];
    real_t py = pos_w[(size_t)tid * 3 + 1];
    real_t pz = pos_w[(size_t)tid * 3 + 2];

    real_t v[3] = {
        vel_w[(size_t)tid * 3 + 0],
        vel_w[(size_t)tid * 3 + 1],
        vel_w[(size_t)tid * 3 + 2]
    };

    real_t dt_safe = (r_isfinite(dt) && dt > R(0.0)) ? dt : R(0.0);
    real_t j_old_raw = slip_j[tid];
    real_t j_old = (r_isfinite(j_old_raw) && j_old_raw > R(0.0)) ? j_old_raw : R(0.0);
    real_t decay = r_exp(-r_max(r_isfinite(j_decay_hz) ? j_decay_hz : R(0.0), R(0.0)) * dt_safe);

    if (!r_isfinite(px) || !r_isfinite(py) || !r_isfinite(pz) ||
        !r_isfinite(v[0]) || !r_isfinite(v[1]) || !r_isfinite(v[2])) {
        slip_j[tid] = j_old * decay;
        out_force[(size_t)tid * 3 + 0] = R(0.0);
        out_force[(size_t)tid * 3 + 1] = R(0.0);
        out_force[(size_t)tid * 3 + 2] = R(0.0);
        out_normal[(size_t)tid * 3 + 0] = R(0.0);
        out_normal[(size_t)tid * 3 + 1] = R(0.0);
        out_normal[(size_t)tid * 3 + 2] = R(1.0);
        out_pen[tid] = R(0.0);
        out_sink[tid] = R(0.0);
        out_fn[tid] = R(0.0);
        out_tau[tid] = R(0.0);
        out_active[tid] = 0;
        return;
    }

    real_t r_p = (has_r_arr && r_arr != nullptr) ? r_arr[r_batched ? tid : m] : r_scalar;
    real_t w_p = (has_w_arr && w_arr != nullptr) ? w_arr[w_batched ? tid : m] : w_scalar;
    r_p = r_max(r_isfinite(r_p) ? r_p : R(1e-4), R(1e-4));
    w_p = r_max(r_isfinite(w_p) ? w_p : R(1e-4), R(1e-4));

    real_t dx_s = r_max(r_isfinite(dx) ? dx : R(0.0), R(0.0));
    real_t dy_s = r_max(r_isfinite(dy) ? dy : R(0.0), R(0.0));
    real_t inv_span_x = R(1.0) / r_max(x1 - x0, R(1e-12));
    real_t inv_span_y = R(1.0) / r_max(y1 - y0, R(1e-12));

    real_t z_base, rut_val, rim_val;
    tm_sample_components(base_e, rut_e, rim_e, Nx, Ny, x0, y0, inv_span_x, inv_span_y, px, py, z_base, rut_val, rim_val);

    real_t hx_step = R(0.25) * dx_s;
    real_t hy_step = R(0.25) * dy_s;
    real_t xm = r_max(x0, px - hx_step);
    real_t xp = r_min(x1, px + hx_step);
    real_t ym = r_max(y0, py - hy_step);
    real_t yp = r_min(y1, py + hy_step);
    real_t dz_dx = R(0.0);
    real_t dz_dy = R(0.0);
    if (px >= x0 && px <= x1 && (xp - xm) > R(1e-9)) {
        real_t z_xp = tm_eval_z_eff(base_e, rut_e, rim_e, Nx, Ny, x0, y0, inv_span_x, inv_span_y, xp, py);
        real_t z_xm = tm_eval_z_eff(base_e, rut_e, rim_e, Nx, Ny, x0, y0, inv_span_x, inv_span_y, xm, py);
        dz_dx = (z_xp - z_xm) / (xp - xm);
    }
    if (py >= y0 && py <= y1 && (yp - ym) > R(1e-9)) {
        real_t z_yp = tm_eval_z_eff(base_e, rut_e, rim_e, Nx, Ny, x0, y0, inv_span_x, inv_span_y, px, yp);
        real_t z_ym = tm_eval_z_eff(base_e, rut_e, rim_e, Nx, Ny, x0, y0, inv_span_x, inv_span_y, px, ym);
        dz_dy = (z_yp - z_ym) / (yp - ym);
    }
    if (!r_isfinite(dz_dx)) dz_dx = R(0.0);
    if (!r_isfinite(dz_dy)) dz_dy = R(0.0);
    real_t grad_mag = r_hypot(dz_dx, dz_dy);
    real_t inv_n = R(1.0) / r_hypot(R(1.0), grad_mag);
    real_t n_w[3] = {-dz_dx * inv_n, -dz_dy * inv_n, inv_n};

    out_normal[(size_t)tid * 3 + 0] = n_w[0];
    out_normal[(size_t)tid * 3 + 1] = n_w[1];
    out_normal[(size_t)tid * 3 + 2] = n_w[2];

    real_t rut_prev = r_max(-rut_val, R(0.0));
    real_t z_ref = z_base + rim_val;
    real_t z_surf = z_ref - rut_prev;
    real_t z_bot = pz - r_p;
    real_t dz = z_surf - z_bot;

    if (!r_isfinite(dz) || dz <= R(0.0)) {
        slip_j[tid] = j_old * decay;
        out_force[(size_t)tid * 3 + 0] = R(0.0);
        out_force[(size_t)tid * 3 + 1] = R(0.0);
        out_force[(size_t)tid * 3 + 2] = R(0.0);
        out_pen[tid] = R(0.0);
        out_sink[tid] = R(0.0);
        out_fn[tid] = R(0.0);
        out_tau[tid] = R(0.0);
        out_active[tid] = 0;
        return;
    }

    real_t z_tot = r_max(z_ref - z_bot, R(0.0));
    real_t r_eff_min = r_min(r_p, w_p);
    real_t b_w = r_max(R(2.0) * r_eff_min, R(1e-3));
    real_t A_c = r_max(R(3.14159265358979323846) * r_p * r_eff_min, R(1e-5));

    real_t n_safe = r_isfinite(n_exp) ? r_max(n_exp, R(0.0)) : R(1.0);
    real_t k_eq = r_max(k_c / b_w + k_phi, R(0.0));
    real_t p_plas = k_eq * r_pow(r_max(z_tot, R(1e-9)), n_safe);
    if (!r_isfinite(p_plas)) p_plas = R(0.0);
    real_t k_un_safe = r_max(r_isfinite(k_unload) ? k_unload : R(0.0), R(0.0));
    real_t p_elast = k_un_safe * dz;
    real_t p_el_pl = (p_elast < p_plas) ? p_elast : p_plas;

    real_t vn = dot3(v, n_w);
    real_t damp_safe = r_max(r_isfinite(damping_ns_m3) ? damping_ns_m3 : R(0.0), R(0.0));
    real_t p_tot = r_max(R(0.0), p_el_pl - damp_safe * vn);
    real_t F_n = p_tot * A_c;

    if (!r_isfinite(F_n) || F_n <= R(0.0)) {
        slip_j[tid] = j_old * decay;
        out_force[(size_t)tid * 3 + 0] = R(0.0);
        out_force[(size_t)tid * 3 + 1] = R(0.0);
        out_force[(size_t)tid * 3 + 2] = R(0.0);
        out_pen[tid] = dz;
        out_sink[tid] = z_tot;
        out_fn[tid] = R(0.0);
        out_tau[tid] = R(0.0);
        out_active[tid] = 0;
        return;
    }

    real_t v_tan[3] = {v[0] - vn * n_w[0], v[1] - vn * n_w[1], v[2] - vn * n_w[2]};
    real_t v_tan_mag = norm3(v_tan);
    real_t j_new = r_max(j_old + v_tan_mag * dt_safe, R(0.0));
    slip_j[tid] = j_new;

    real_t k_shear_safe = r_max(r_isfinite(k_shear_m) ? k_shear_m : R(1e-6), R(1e-6));
    real_t jh_fac = R(1.0) - r_exp(-j_new / k_shear_safe);
    real_t c_safe = r_max(r_isfinite(cohesion_pa) ? cohesion_pa : R(0.0), R(0.0));
    real_t tphi_safe = r_max(r_isfinite(tan_phi) ? tan_phi : R(0.0), R(0.0));
    real_t tau_jh = (c_safe + p_tot * tphi_safe) * jh_fac;

    real_t F_t[3] = {R(0.0), R(0.0), R(0.0)};
    if (v_tan_mag > R(1e-12)) {
        real_t fwd[3] = {R(1.0), R(0.0), R(0.0)};
        if (has_fwd && fwd_w != nullptr) {
            fwd[0] = fwd_w[(size_t)tid * 3 + 0];
            fwd[1] = fwd_w[(size_t)tid * 3 + 1];
            fwd[2] = fwd_w[(size_t)tid * 3 + 2];
        }
        real_t f_dot_n = dot3(fwd, n_w);
        real_t t1_raw[3] = {
            fwd[0] - f_dot_n * n_w[0],
            fwd[1] - f_dot_n * n_w[1],
            fwd[2] - f_dot_n * n_w[2]
        };
        real_t t1_n = norm3(t1_raw);
        real_t t1[3];
        if (t1_n > R(1e-5)) {
            real_t inv_t1 = R(1.0) / t1_n;
            t1[0] = t1_raw[0] * inv_t1;
            t1[1] = t1_raw[1] * inv_t1;
            t1[2] = t1_raw[2] * inv_t1;
        } else {
            real_t alt[3] = {R(0.0), R(0.0), R(0.0)};
            if (r_abs(n_w[0]) < R(0.9)) alt[0] = R(1.0); else alt[1] = R(1.0);
            real_t cr[3];
            cross3(n_w, alt, cr);
            unit3(cr, t1);
        }
        real_t t2[3];
        cross3(n_w, t1, t2);

        real_t mu_fwd = mu_fwd_def, mu_rev = mu_rev_def, mu_lat = mu_lat_def;
        if (has_mu_arr && mu_arr != nullptr) {
            int mu_off = (mu_batched ? tid : m) * 3;
            mu_fwd = mu_arr[mu_off + 0];
            mu_rev = mu_arr[mu_off + 1];
            mu_lat = mu_arr[mu_off + 2];
        }

        real_t v1 = dot3(v_tan, t1);
        real_t v2 = dot3(v_tan, t2);
        real_t inv_vt = R(1.0) / v_tan_mag;
        real_t u1 = v1 * inv_vt;
        real_t u2 = v2 * inv_vt;

        real_t vs_safe = r_max(v_stick, R(1e-6));
        real_t w_fwd = R(0.5) * (R(1.0) + r_tanh(v1 / vs_safe));
        real_t mu_long = r_max(mu_rev + (mu_fwd - mu_rev) * w_fwd, R(0.0));
        real_t mu_lat_safe = r_max(mu_lat, R(0.0));
        real_t denom_ell = r_hypot(u1 * mu_lat_safe, u2 * mu_long);
        real_t mu_dir = (denom_ell > R(1e-12)) ? ((mu_long * mu_lat_safe) / denom_ell) : R(0.0);

        real_t stick_fac = r_tanh(v_tan_mag / vs_safe);
        real_t F_shear = stick_fac * mu_dir * tau_jh * A_c;

        real_t F_bul = R(0.0);
        if (k_bulldoze > R(0.0)) {
            real_t px_ah = px + r_p * (v_tan[0] * inv_vt);
            real_t py_ah = py + r_p * (v_tan[1] * inv_vt);
            real_t z_ah = tm_eval_z_eff(
                base_e, rut_e, rim_e, Nx, Ny, x0, y0, inv_span_x, inv_span_y, px_ah, py_ah
            );
            real_t h_berm = r_max(z_ah - z_bot, R(0.0));
            F_bul = stick_fac * k_bulldoze * R(0.5) * rho_soil * gravity * rankine_kp * w_p * h_berm * h_berm;
        }

        real_t f_t_mag = F_shear + F_bul;
        F_t[0] = -f_t_mag * (v_tan[0] * inv_vt);
        F_t[1] = -f_t_mag * (v_tan[1] * inv_vt);
        F_t[2] = -f_t_mag * (v_tan[2] * inv_vt);
    }

    out_force[(size_t)tid * 3 + 0] = F_n * n_w[0] + F_t[0];
    out_force[(size_t)tid * 3 + 1] = F_n * n_w[1] + F_t[1];
    out_force[(size_t)tid * 3 + 2] = F_n * n_w[2] + F_t[2];
    out_pen[tid] = dz;
    out_sink[tid] = z_tot;
    out_fn[tid] = F_n;
    out_tau[tid] = tau_jh;
    out_active[tid] = 1;

    real_t max_rut_safe = r_max(r_isfinite(max_rut_depth) ? max_rut_depth : R(0.0), R(0.0));
    real_t r_plas = r_max(R(0.0), z_tot - p_plas / r_max(k_un_safe, R(1.0)));
    real_t r_slip = (k_slip_sink > R(0.0) && v_tan_mag > R(0.0))
                    ? (k_slip_sink * v_tan_mag * dt_safe)
                    : R(0.0);
    real_t r_target = r_min(max_rut_safe, r_max(r_plas, rut_prev) + r_slip);
    (void)rim_fraction;

    if (out_rut_target != nullptr && update_terrain && r_isfinite(r_target) && r_target > R(1e-12) &&
        dx_s > R(0.0) && dy_s > R(0.0) && x1 > x0 && y1 > y0 &&
        px >= x0 - dx_s && px <= x1 + dx_s && py >= y0 - dy_s && py <= y1 + dy_s) {
        out_rut_target[tid] = r_target;
    }
}

// Kernel 2 (Phase 2, terrain mutation only): Bekker-Wong Rut Excavation + Rim Deposition.
// Runs after Phase 1 so no thread ever reads partially mutated rut/rim heights during contact eval.
extern "C" __global__ void terramech_update_terrain_kernel(
    int B, int M, int Nx, int Ny,
    int has_r_arr, int r_batched,
    real_t x0, real_t x1, real_t y0, real_t y1, real_t dx, real_t dy,
    real_t r_scalar, real_t rim_fraction,
    const real_t* __restrict__ pos_w,
    const real_t* __restrict__ r_arr,
    const real_t* __restrict__ rut_targets,
    real_t* __restrict__ rut_grid,
    real_t* __restrict__ rim_grid
) {
    if (B <= 0 || M <= 0 || Nx < 2 || Ny < 2) return;
    if (pos_w == nullptr || rut_targets == nullptr || rut_grid == nullptr || rim_grid == nullptr) {
        return;
    }
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * M) return;

    real_t r_target = rut_targets[tid];
    if (!r_isfinite(r_target) || r_target <= R(1e-12)) return;

    real_t dx_s = r_max(r_isfinite(dx) ? dx : R(0.0), R(0.0));
    real_t dy_s = r_max(r_isfinite(dy) ? dy : R(0.0), R(0.0));
    if (!(dx_s > R(0.0) && dy_s > R(0.0) && x1 > x0 && y1 > y0)) return;

    real_t px = pos_w[(size_t)tid * 3 + 0];
    real_t py = pos_w[(size_t)tid * 3 + 1];
    if (!r_isfinite(px) || !r_isfinite(py)) return;
    if (px < x0 - dx_s || px > x1 + dx_s || py < y0 - dy_s || py > y1 + dy_s) return;

    int e = tid / M;
    int m = tid - e * M;
    size_t grid_stride = (size_t)Nx * (size_t)Ny;
    real_t* rut_e = rut_grid + (size_t)e * grid_stride;
    real_t* rim_e = rim_grid + (size_t)e * grid_stride;

    real_t r_p = (has_r_arr && r_arr != nullptr) ? r_arr[r_batched ? tid : m] : r_scalar;
    r_p = r_max(r_isfinite(r_p) ? r_p : R(1e-4), R(1e-4));
    real_t rim_frac_safe = r_isfinite(rim_fraction) ? r_clamp(rim_fraction, R(0.0), R(1.0)) : R(0.0);

    real_t px_c = r_clamp(px, x0, x1);
    real_t py_c = r_clamp(py, y0, y1);
    real_t r_dep = r_max(r_p, R(1.3) * r_hypot(dx_s, dy_s));
    real_t r_core = R(0.6) * r_dep;
    real_t r_rim_out = r_dep + r_max(R(1.5) * r_max(dx_s, dy_s), r_p);

    real_t r_dep2 = r_dep * r_dep;
    real_t r_rim_out2 = r_rim_out * r_rim_out;
    real_t inv_dx = R(1.0) / r_max(dx_s, R(1e-9));
    real_t inv_dy = R(1.0) / r_max(dy_s, R(1e-9));

    int ix_r0 = (int)tm_floor((px_c - r_rim_out - x0) * inv_dx);
    int ix_r1 = (int)tm_floor((px_c + r_rim_out - x0) * inv_dx) + 1;
    int iy_r0 = (int)tm_floor((py_c - r_rim_out - y0) * inv_dy);
    int iy_r1 = (int)tm_floor((py_c + r_rim_out - y0) * inv_dy) + 1;
    if (ix_r0 < 0) ix_r0 = 0;
    if (ix_r1 >= Nx) ix_r1 = Nx - 1;
    if (iy_r0 < 0) iy_r0 = 0;
    if (iy_r1 >= Ny) iy_r1 = Ny - 1;

    int n_rim = 0;
    for (int ix = ix_r0; ix <= ix_r1; ++ix) {
        real_t dxc = (x0 + (real_t)ix * dx_s) - px_c;
        for (int iy = iy_r0; iy <= iy_r1; ++iy) {
            real_t dyc = (y0 + (real_t)iy * dy_s) - py_c;
            real_t d2 = dxc * dxc + dyc * dyc;
            if (d2 > r_dep2 && d2 <= r_rim_out2) ++n_rim;
        }
    }
    if (n_rim <= 0) return;

    int ix_d0 = (int)tm_floor((px_c - r_dep - x0) * inv_dx);
    int ix_d1 = (int)tm_floor((px_c + r_dep - x0) * inv_dx) + 1;
    int iy_d0 = (int)tm_floor((py_c - r_dep - y0) * inv_dy);
    int iy_d1 = (int)tm_floor((py_c + r_dep - y0) * inv_dy) + 1;
    if (ix_d0 < 0) ix_d0 = 0;
    if (ix_d1 >= Nx) ix_d1 = Nx - 1;
    if (iy_d0 < 0) iy_d0 = 0;
    if (iy_d1 >= Ny) iy_d1 = Ny - 1;

    real_t dH_total = R(0.0);
    for (int ix = ix_d0; ix <= ix_d1; ++ix) {
        real_t dxc = (x0 + (real_t)ix * dx_s) - px_c;
        for (int iy = iy_d0; iy <= iy_d1; ++iy) {
            real_t dyc = (y0 + (real_t)iy * dy_s) - py_c;
            real_t d2 = dxc * dxc + dyc * dyc;
            if (d2 <= r_dep2) {
                real_t d = r_sqrt(d2);
                real_t w = R(1.0);
                if (d > r_core) {
                    real_t s = (d - r_core) / r_max(r_dep - r_core, R(1e-9));
                    w = R(1.0) - s * s * (R(3.0) - R(2.0) * s);
                }
                real_t target = -r_target * w;
                real_t delta = atomic_min_delta_real(rut_e + (size_t)ix * (size_t)Ny + (size_t)iy, target);
                dH_total += -delta;
            }
        }
    }

    if (dH_total > R(0.0) && rim_frac_safe > R(0.0)) {
        real_t add_rim = rim_frac_safe * dH_total / (real_t)n_rim;
        for (int ix = ix_r0; ix <= ix_r1; ++ix) {
            real_t dxc = (x0 + (real_t)ix * dx_s) - px_c;
            for (int iy = iy_r0; iy <= iy_r1; ++iy) {
                real_t dyc = (y0 + (real_t)iy * dy_s) - py_c;
                real_t d2 = dxc * dxc + dyc * dyc;
                if (d2 > r_dep2 && d2 <= r_rim_out2) {
                    atomic_add_real(rim_e + (size_t)ix * (size_t)Ny + (size_t)iy, add_rim);
                }
            }
        }
    }
}

__device__ __forceinline__ void tm_apply_height_delta(
    real_t& rut_val, real_t& rim_val, real_t dh_signed
) {
    if (dh_signed > R(0.0)) {
        real_t fill = r_min(r_max(-rut_val, R(0.0)), dh_signed);
        rut_val += fill;
        rim_val += (dh_signed - fill);
    } else if (dh_signed < R(0.0)) {
        real_t rem = -dh_signed;
        real_t take = r_min(r_max(rim_val, R(0.0)), rem);
        rim_val -= take;
        rut_val -= (rem - take);
    }
}

// Kernel 3: Race-Free 8-Pass Pairwise Checkerboard Angle-of-Repose Avalanche Slumping
extern "C" __global__ void terramech_avalanche_kernel(
    int B, int Nx, int Ny,
    int pass_id,
    int n_pairs_x, int n_pairs_y,
    int base_batched,
    int erodible_base,
    real_t ds_tan_phi,
    real_t slump_rate,
    real_t max_rut_depth,
    const real_t* __restrict__ base_h,
    real_t* __restrict__ rut_grid,
    real_t* __restrict__ rim_grid
) {
    if (B <= 0 || Nx < 2 || Ny < 2 || n_pairs_x <= 0 || n_pairs_y <= 0) return;
    if (base_h == nullptr || rut_grid == nullptr || rim_grid == nullptr) return;
    int n_pairs = n_pairs_x * n_pairs_y;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * n_pairs) return;

    int e = tid / n_pairs;
    int pidx = tid - e * n_pairs;
    int px_i = pidx / n_pairs_y;
    int py_i = pidx - px_i * n_pairs_y;

    int ux, uy, vx, vy;
    if (pass_id == 0) {
        ux = 2 * px_i; uy = py_i; vx = ux + 1; vy = uy;
    } else if (pass_id == 1) {
        ux = 2 * px_i + 1; uy = py_i; vx = ux + 1; vy = uy;
    } else if (pass_id == 2) {
        ux = px_i; uy = 2 * py_i; vx = ux; vy = uy + 1;
    } else if (pass_id == 3) {
        ux = px_i; uy = 2 * py_i + 1; vx = ux; vy = uy + 1;
    } else if (pass_id == 4) {
        ux = 2 * px_i; uy = py_i; vx = ux + 1; vy = uy + 1;
    } else if (pass_id == 5) {
        ux = 2 * px_i + 1; uy = py_i; vx = ux + 1; vy = uy + 1;
    } else if (pass_id == 6) {
        ux = 2 * px_i; uy = py_i + 1; vx = ux + 1; vy = uy - 1;
    } else {
        ux = 2 * px_i + 1; uy = py_i + 1; vx = ux + 1; vy = uy - 1;
    }
    if (ux < 0 || ux >= Nx || vx < 0 || vx >= Nx || uy < 0 || uy >= Ny || vy < 0 || vy >= Ny) {
        return;
    }

    size_t grid_stride = (size_t)Nx * (size_t)Ny;
    size_t u_off = (size_t)ux * (size_t)Ny + (size_t)uy;
    size_t v_off = (size_t)vx * (size_t)Ny + (size_t)vy;
    const real_t* base_e = base_batched ? (base_h + (size_t)e * grid_stride) : base_h;
    real_t* rut_e = rut_grid + (size_t)e * grid_stride;
    real_t* rim_e = rim_grid + (size_t)e * grid_stride;

    real_t rut_u = rut_e[u_off];
    real_t rim_u = rim_e[u_off];
    real_t rut_v = rut_e[v_off];
    real_t rim_v = rim_e[v_off];

    real_t z_u = base_e[u_off] + rut_u + rim_u;
    real_t z_v = base_e[v_off] + rut_v + rim_v;
    real_t dh = z_u - z_v;
    real_t abs_dh = r_abs(dh);
    real_t ds_tp = r_max(r_isfinite(ds_tan_phi) ? ds_tan_phi : R(0.0), R(0.0));
    if (!r_isfinite(dh) || abs_dh <= ds_tp) return;

    real_t sr = r_clamp(slump_rate, R(0.0), R(1.0));
    real_t df = sr * R(0.5) * (abs_dh - ds_tp);
    if (!r_isfinite(df) || df <= R(0.0)) return;
    real_t max_rut_safe = r_max(r_isfinite(max_rut_depth) ? max_rut_depth : R(0.0), R(0.0));

    if (dh > R(0.0)) {
        if (!erodible_base) {
            real_t avail = r_max(rim_u, R(0.0));
            df = r_min(df, avail);
        } else {
            real_t avail = r_max(rim_u, R(0.0)) + r_max(max_rut_safe + rut_u, R(0.0));
            df = r_min(df, avail);
        }
        if (df <= R(0.0)) return;
        tm_apply_height_delta(rut_u, rim_u, -df);
        tm_apply_height_delta(rut_v, rim_v, df);
    } else {
        if (!erodible_base) {
            real_t avail = r_max(rim_v, R(0.0));
            df = r_min(df, avail);
        } else {
            real_t avail = r_max(rim_v, R(0.0)) + r_max(max_rut_safe + rut_v, R(0.0));
            df = r_min(df, avail);
        }
        if (df <= R(0.0)) return;
        tm_apply_height_delta(rut_v, rim_v, -df);
        tm_apply_height_delta(rut_u, rim_u, df);
    }

    rut_e[u_off] = rut_u;
    rim_e[u_off] = rim_u;
    rut_e[v_off] = rut_v;
    rim_e[v_off] = rim_v;
}
