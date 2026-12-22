
// Exact overflow-free & underflow-free projection onto elliptic Coulomb cone (jx/lx)^2 + (jy/ly)^2 <= 1.
// Normalizes j_des and (lx, ly) separately before forming ratios so even FP32 extreme values (1e32 / 1e-8)
// cannot overflow to Inf/NaN.
__device__ __forceinline__ void project_elliptic_cone_safe(
    real_t jx_des, real_t jy_des,
    real_t lx, real_t ly,
    real_t& jx_out, real_t& jy_out
) {
    if (!r_isfinite(jx_des) || !r_isfinite(jy_des) || !r_isfinite(lx) || !r_isfinite(ly)) {
        jx_out = R(0.0);
        jy_out = R(0.0);
        return;
    }
    lx = r_max(lx, R(0.0));
    ly = r_max(ly, R(0.0));
    if (lx <= R(0.0) && ly <= R(0.0)) {
        jx_out = R(0.0); jy_out = R(0.0);
        return;
    }
    if (lx <= R(0.0)) {
        jx_out = R(0.0);
        jy_out = r_clamp(jy_des, -ly, ly);
        return;
    }
    if (ly <= R(0.0)) {
        jy_out = R(0.0);
        jx_out = r_clamp(jx_des, -lx, lx);
        return;
    }
    real_t s_j = r_max(r_abs(jx_des), r_abs(jy_des));
    if (s_j <= R(0.0)) {
        jx_out = R(0.0); jy_out = R(0.0);
        return;
    }
    real_t ujx = jx_des / s_j;
    real_t ujy = jy_des / s_j;
    real_t s_l = r_max(lx, ly);
    real_t ulx = lx / s_l;
    real_t uly = ly / s_l;
    if (ulx <= R(0.0)) {
        jx_out = R(0.0);
        jy_out = r_clamp(jy_des, -ly, ly);
        return;
    }
    if (uly <= R(0.0)) {
        jy_out = R(0.0);
        jx_out = r_clamp(jx_des, -lx, lx);
        return;
    }
    real_t a = ujx * uly;
    real_t b = ujy * ulx;
    real_t m_ab = r_max(r_abs(a), r_abs(b));
    if (m_ab <= R(0.0)) {
        jx_out = R(0.0); jy_out = R(0.0);
        return;
    }
    real_t am = a / m_ab;
    real_t bm = b / m_ab;
    real_t p = r_sqrt(am * am + bm * bm);
    real_t jx_proj = lx * (am / p);
    real_t jy_proj = ly * (bm / p);
    if (r_abs(jx_des) > r_abs(jx_proj) || r_abs(jy_des) > r_abs(jy_proj)) {
        jx_out = jx_proj;
        jy_out = jy_proj;
    } else {
        jx_out = jx_des;
        jy_out = jy_des;
    }
}

// Directional anisotropic elliptic Coulomb OBB contact impulse helper (exact Newton's 3rd law).
// aniso_mu = (mu_fwd_x, mu_rev_x, mu_lat_y) in the OBB's local frame, where local -X is
// forward travel (vt_x = dot(pv - vb, +local_x) >= 0 -> low mu_fwd_x) and local +X is
// backward locked-ratchet slip (vt_x < 0 -> high mu_rev_x). Reduces identically to isotropic
// eval_rigid_obb_contact_impulse when has_aniso == 0 or mu_fwd == mu_rev == mu_lat.
__device__ __forceinline__ bool eval_rigid_obb_aniso_contact_impulse(
    const real_t px[3], const real_t pv[3], real_t m_i, real_t r_i,
    const real_t bx[3], const real_t bv_lin[3], const real_t bv_ang[3],
    const real_t box_p[3], const real_t box_q[4], const real_t box_h[3], real_t m_b,
    real_t dt, real_t mu_iso, int has_aniso, const real_t* aniso_mu,
    real_t restitution, real_t k_user, real_t c_user,
    real_t J_out[3], real_t r_lever[3], real_t push_out[3],
    real_t vt_share = R(1.0)
) {
    if (!has_aniso || aniso_mu == nullptr) {
        return eval_rigid_obb_contact_impulse(
            px, pv, m_i, r_i, bx, bv_lin, bv_ang,
            box_p, box_q, box_h, m_b,
            dt, mu_iso, restitution, k_user, c_user, J_out, r_lever, push_out, vt_share
        );
    }

    real_t qn[4], R_m[9];
    unit4(box_q, qn);
    qto_mat(qn, R_m);

    real_t dp[3] = {px[0] - box_p[0], px[1] - box_p[1], px[2] - box_p[2]};
    real_t pl[3] = {
        R_m[0] * dp[0] + R_m[3] * dp[1] + R_m[6] * dp[2],
        R_m[1] * dp[0] + R_m[4] * dp[1] + R_m[7] * dp[2],
        R_m[2] * dp[0] + R_m[5] * dp[1] + R_m[8] * dp[2]
    };
    real_t ql[3] = {
        r_clamp(pl[0], -box_h[0], box_h[0]),
        r_clamp(pl[1], -box_h[1], box_h[1]),
        r_clamp(pl[2], -box_h[2], box_h[2])
    };
    real_t dl[3] = {pl[0] - ql[0], pl[1] - ql[1], pl[2] - ql[2]};
    real_t d2 = dl[0] * dl[0] + dl[1] * dl[1] + dl[2] * dl[2];
    if (!r_isfinite(d2)) return false;

    real_t nl[3] = {R(0.0), R(0.0), R(1.0)};
    real_t ql_surf[3] = {ql[0], ql[1], ql[2]};
    real_t pen = R(0.0);
    // Wheel cylinders (hz >= hx) use exact full circular CAD tire geometry (radius R_arc = hx,
    // axle at z_ax = -hz + hx, bottom at z = -hz, width 2*hy) with zero upper wall plow.
    // Cubic-equal half-extents (hx == hy == hz) signal an exact sphere collider (CY-15A omni casters).
    const bool is_sphere = (box_h[0] > R(0.0))
        && (r_abs(box_h[0] - box_h[1]) <= R(1e-6) * r_max(box_h[0], R(1.0)))
        && (r_abs(box_h[0] - box_h[2]) <= R(1e-6) * r_max(box_h[0], R(1.0)));
    const real_t housing_h = R(0.022);
    bool on_upper_housing = false;
    if (is_sphere) {
        real_t R_sph = box_h[0];
        if (pl[2] > housing_h) return false;
        if (pl[2] > R(0.0)) {
            on_upper_housing = true;
            // Vertical CY-15A steel flange housing: push grains laterally, never downward on top.
            real_t rho_xy = r_sqrt(pl[0] * pl[0] + pl[1] * pl[1]);
            if (!r_isfinite(rho_xy) || rho_xy >= R_sph + r_i) return false;
            if (rho_xy > EPS_PIVOT) {
                real_t inv_r = R(1.0) / rho_xy;
                nl[0] = pl[0] * inv_r; nl[1] = pl[1] * inv_r; nl[2] = R(0.0);
            } else {
                nl[0] = R(1.0); nl[1] = R(0.0); nl[2] = R(0.0);
            }
            ql_surf[0] = R_sph * nl[0];
            ql_surf[1] = R_sph * nl[1];
            ql_surf[2] = pl[2];
            pen = R_sph + r_i - rho_xy;
        } else {
            real_t d_c = norm3(pl);
            if (!r_isfinite(d_c) || d_c >= R_sph + r_i) return false;
            if (d_c > EPS_PIVOT) {
                real_t inv_dc = R(1.0) / d_c;
                nl[0] = pl[0] * inv_dc; nl[1] = pl[1] * inv_dc; nl[2] = pl[2] * inv_dc;
            } else {
                nl[0] = R(0.0); nl[1] = R(0.0); nl[2] = R(-1.0);
            }
            ql_surf[0] = R_sph * nl[0];
            ql_surf[1] = R_sph * nl[1];
            ql_surf[2] = R_sph * nl[2];
            pen = R_sph + r_i - d_c;
        }
    } else if (box_h[2] >= box_h[0]) {
        real_t R_arc = box_h[0];
        real_t z_ax = -box_h[2] + R_arc;
        if (pl[2] > z_ax + housing_h) return false;
        real_t cx_s = R(0.0);
        real_t dx_c = pl[0];
        // Above axle, vertical fork wall clamps dz_c=0 so grains never pile over wheel top.
        if (pl[2] > z_ax) on_upper_housing = true;
        real_t dz_c = (pl[2] > z_ax) ? R(0.0) : (pl[2] - z_ax);
        real_t rho = r_sqrt(dx_c * dx_c + dz_c * dz_c);
        real_t rx_u = (rho > EPS_SAFE) ? (dx_c / rho) : ((pl[0] >= R(0.0)) ? R(1.0) : R(-1.0));
        real_t rz_u = (pl[2] > z_ax) ? R(0.0) : ((rho > EPS_SAFE) ? (dz_c / rho) : R(-1.0));
        real_t sd_xz = rho - R_arc;
        real_t sd_y = r_abs(pl[1]) - box_h[1];
        if (sd_xz > R(0.0) || sd_y > R(0.0)) {
            real_t ox_d = r_max(sd_xz, R(0.0));
            real_t oy_d = r_max(sd_y, R(0.0));
            real_t d = r_sqrt(ox_d * ox_d + oy_d * oy_d);
            if (!r_isfinite(d) || d >= r_i) return false;
            real_t sy = (pl[1] >= R(0.0)) ? R(1.0) : R(-1.0);
            if (d > EPS_PIVOT) {
                real_t inv_d = R(1.0) / d;
                nl[0] = (ox_d * rx_u) * inv_d;
                nl[1] = (oy_d * sy) * inv_d;
                nl[2] = (ox_d * rz_u) * inv_d;
            } else {
                nl[0] = rx_u; nl[1] = R(0.0); nl[2] = rz_u;
            }
            ql_surf[0] = (sd_xz > R(0.0)) ? (cx_s + R_arc * rx_u) : pl[0];
            ql_surf[1] = r_clamp(pl[1], -box_h[1], box_h[1]);
            ql_surf[2] = (pl[2] > z_ax) ? pl[2] : ((sd_xz > R(0.0)) ? (z_ax + R_arc * rz_u) : pl[2]);
            pen = r_i - d;
        } else {
            real_t d_tread = -sd_xz;
            real_t d_side = -sd_y;
            real_t sy = (pl[1] >= R(0.0)) ? R(1.0) : R(-1.0);
            if (d_tread <= d_side) {
                nl[0] = rx_u; nl[1] = R(0.0); nl[2] = rz_u;
                ql_surf[0] = cx_s + R_arc * rx_u; ql_surf[1] = pl[1];
                ql_surf[2] = (pl[2] > z_ax) ? pl[2] : (z_ax + R_arc * rz_u);
                pen = r_i + d_tread;
            } else {
                nl[0] = R(0.0); nl[1] = sy; nl[2] = R(0.0);
                ql_surf[0] = pl[0]; ql_surf[1] = sy * box_h[1]; ql_surf[2] = pl[2];
                pen = r_i + d_side;
            }
        }
    } else if (d2 > EPS_PIVOT) {
        real_t d = r_sqrt(d2);
        if (d >= r_i) return false;
        real_t inv_d = R(1.0) / d;
        nl[0] = dl[0] * inv_d; nl[1] = dl[1] * inv_d; nl[2] = dl[2] * inv_d;
        pen = r_i - d;
    } else {
        real_t px_d = box_h[0] - r_abs(pl[0]);
        real_t py_d = box_h[1] - r_abs(pl[1]);
        real_t pz_d = box_h[2] - r_abs(pl[2]);
        int k = (px_d <= py_d && px_d <= pz_d) ? 0 : ((py_d <= pz_d) ? 1 : 2);
        real_t pk = (k == 0) ? px_d : ((k == 1) ? py_d : pz_d);
        real_t sgn = (pl[k] >= R(0.0)) ? R(1.0) : R(-1.0);
        nl[0] = (k == 0) ? sgn : R(0.0);
        nl[1] = (k == 1) ? sgn : R(0.0);
        nl[2] = (k == 2) ? sgn : R(0.0);
        ql_surf[0] = pl[0]; ql_surf[1] = pl[1]; ql_surf[2] = pl[2];
        ql_surf[k] = sgn * box_h[k];
        pen = r_i + pk;
    }

    real_t n[3] = {
        R_m[0] * nl[0] + R_m[1] * nl[1] + R_m[2] * nl[2],
        R_m[3] * nl[0] + R_m[4] * nl[1] + R_m[5] * nl[2],
        R_m[6] * nl[0] + R_m[7] * nl[1] + R_m[8] * nl[2]
    };
    real_t pc[3] = {
        box_p[0] + R_m[0] * ql_surf[0] + R_m[1] * ql_surf[1] + R_m[2] * ql_surf[2],
        box_p[1] + R_m[3] * ql_surf[0] + R_m[4] * ql_surf[1] + R_m[5] * ql_surf[2],
        box_p[2] + R_m[6] * ql_surf[0] + R_m[7] * ql_surf[1] + R_m[8] * ql_surf[2]
    };
    r_lever[0] = pc[0] - bx[0];
    r_lever[1] = pc[1] - bx[1];
    r_lever[2] = pc[2] - bx[2];
    push_out[0] = pen * n[0];
    push_out[1] = pen * n[1];
    push_out[2] = pen * n[2];

    real_t wxr[3];
    cross3(bv_ang, r_lever, wxr);
    real_t vb[3] = {bv_lin[0] + wxr[0], bv_lin[1] + wxr[1], bv_lin[2] + wxr[2]};
    real_t vrel[3] = {pv[0] - vb[0], pv[1] - vb[1], pv[2] - vb[2]};
    real_t vn = dot3(vrel, n);

    real_t w_i = (m_i > EPS_SAFE) ? (R(1.0) / m_i) : R(0.0);
    real_t w_b = (m_b > EPS_SAFE && m_b < R(1e12)) ? (R(1.0) / m_b) : R(0.0);
    real_t w_sum = w_i + w_b;
    if (w_sum <= EPS_SAFE) return false;
    real_t m_eff = R(1.0) / w_sum;

    real_t Jn = R(0.0);
    if (k_user > R(0.0)) {
        real_t k_cap = R(0.35) * m_eff / r_max(dt * dt, R(1e-12));
        real_t k_eff = r_min(k_user, k_cap);
        real_t c_eff = (c_user >= R(0.0)) ? r_min(c_user, R(0.8) * m_eff / r_max(dt, R(1e-9)))
                                          : (R(1.2) * r_sqrt(k_eff * m_eff));
        if (on_upper_housing) {
            k_eff *= R(0.15);
            c_eff *= R(0.25);
        }
        real_t fn = k_eff * pen - c_eff * vn;
        if (fn > R(0.0)) Jn = fn * dt;
    } else {
        real_t v_bias = r_min(R(0.30) * pen / r_max(dt, R(1e-9)), R(1.5));
        real_t v_bounce = (vn < R(0.0)) ? (-restitution * vn) : R(0.0);
        real_t dv_n = r_max(v_bias, v_bounce) - vn;
        if (dv_n > R(0.0)) Jn = m_eff * dv_n;
    }
    if (Jn <= R(0.0)) return false;

    real_t vt[3] = {vrel[0] - vn * n[0], vrel[1] - vn * n[1], vrel[2] - vn * n[2]};
    real_t ax_x[3] = {R_m[0], R_m[3], R_m[6]};
    real_t ax_dot_n = dot3(ax_x, n);
    real_t tx_raw[3] = {
        ax_x[0] - ax_dot_n * n[0],
        ax_x[1] - ax_dot_n * n[1],
        ax_x[2] - ax_dot_n * n[2]
    };
    real_t tx_norm = norm3(tx_raw);
    real_t tx[3], ty[3];
    bool x_in_tangent = (tx_norm > R(1e-4));
    if (x_in_tangent) {
        real_t inv_txn = R(1.0) / tx_norm;
        tx[0] = tx_raw[0] * inv_txn;
        tx[1] = tx_raw[1] * inv_txn;
        tx[2] = tx_raw[2] * inv_txn;
        cross3(n, tx, ty);
    } else {
        real_t ax_y[3] = {R_m[1], R_m[4], R_m[7]};
        real_t ay_dot_n = dot3(ax_y, n);
        real_t ty_raw[3] = {
            ax_y[0] - ay_dot_n * n[0],
            ax_y[1] - ay_dot_n * n[1],
            ax_y[2] - ay_dot_n * n[2]
        };
        unit3(ty_raw, ty);
        cross3(ty, n, tx);
    }

    real_t vt_x = dot3(vt, tx);
    real_t vt_y = dot3(vt, ty);
    real_t mu_fwd = r_max(aniso_mu[0], R(0.0));
    real_t mu_rev = r_max(aniso_mu[1], R(0.0));
    real_t mu_lat = r_max(aniso_mu[2], R(0.0));
    real_t mu_x = x_in_tangent ? ((vt_x >= R(0.0)) ? mu_fwd : mu_rev) : mu_lat;
    real_t mu_y = mu_lat;

    real_t coeff_t = R(0.95) * vt_share * m_eff;
    real_t jx_des = -coeff_t * vt_x;
    real_t jy_des = -coeff_t * vt_y;
    real_t lx = mu_x * Jn;
    real_t ly = mu_y * Jn;

    real_t jx = R(0.0), jy = R(0.0);
    project_elliptic_cone_safe(jx_des, jy_des, lx, ly, jx, jy);

    J_out[0] = Jn * n[0] + jx * tx[0] + jy * ty[0];
    J_out[1] = Jn * n[1] + jx * tx[1] + jy * ty[1];
    J_out[2] = Jn * n[2] + jx * tx[2] + jy * ty[2];
    return true;
}

#if FG_USE_FP64
#define r_log(x) log(x)
#define r_floor_mpm(x) floor(x)
#define r_rsqrt(x) rsqrt(x)
#else
#define r_log(x) logf(x)
#define r_floor_mpm(x) floorf(x)
#define r_rsqrt(x) rsqrtf(x)
#endif

__device__ __forceinline__ real_t atomic_add_real_ret(real_t* addr, real_t val) {
#if FG_USE_FP64
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
    return atomicAdd(addr, val);
#else
    unsigned long long* addr_ull = (unsigned long long*)addr;
    unsigned long long old = *addr_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(addr_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
    return __longlong_as_double(old);
#endif
#else
    return atomicAdd(addr, val);
#endif
}

// Warp-aggregated branch counter increment (zero overhead on fast path, zero sync per substep).
// Slots: [0] n_svd_clamped, [1] n_vc_clamped, [2] n_apex_return, [3] n_shear_return,
//        [4] n_g2p_repelled, [5] n_g2p_impulse_applied, [6] n_strip_contacts.
__device__ __forceinline__ void atomic_inc_counter(int* counters, int slot) {
    if (counters == nullptr) return;
    unsigned int mask = __activemask();
    int lane = threadIdx.x & 31;
    int leader = __ffs((int)mask) - 1;
    if (lane == leader) {
        atomicAdd((unsigned int*)(counters + slot), (unsigned int)__popc(mask));
    }
}

__device__ __forceinline__ void mpm_swap_cols(real_t n2[3], real_t B[9], real_t V[9], int a, int b) {
    real_t tmp_n = n2[a]; n2[a] = n2[b]; n2[b] = tmp_n;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        real_t tb = B[r * 3 + a]; B[r * 3 + a] = B[r * 3 + b]; B[r * 3 + b] = -tb;
        real_t tv = V[r * 3 + a]; V[r * 3 + a] = V[r * 3 + b]; V[r * 3 + b] = -tv;
    }
}

// Exact 3x3 Signed SVD via Jacobi eigendecomposition of S = F^T F + orthonormal Gram-Schmidt
// Guarantees U^T U = I, V^T V = I, det(U) = det(V) = +1, and F = U diag(sig) V^T.
__device__ __noinline__ void svd3x3(
    const real_t F[9],
    real_t U[9],
    real_t sig[3],
    real_t V[9]
) {
    // S = F^T F (symmetric 3x3)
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
#if FG_USE_FP64
    const int max_sweeps = 10;
    const real_t j_tol = R(1e-12);
    const real_t j_eps = R(1e-20);
#else
    const int max_sweeps = 5;
    const real_t j_tol = R(1e-6);
    const real_t j_eps = R(1e-12);
#endif
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        bool changed = false;
        for (int m = 0; m < 3; ++m) {
            int p = pairs[m][0];
            int q = pairs[m][1];
            int k = 3 - p - q;
            real_t spq = S[p * 3 + q];
            real_t spp = S[p * 3 + p];
            real_t sqq = S[q * 3 + q];
            if (r_abs(spq) <= j_tol * (r_abs(spp) + r_abs(sqq) + j_eps)) continue;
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

    // B = F * V (columns of B are orthogonal with lengths sig_0, sig_1, sig_2)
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

    // Sort columns in descending order of singular value norm, preserving det(V) = +1 (zero lambdas!)
    if (n2[0] < n2[1]) mpm_swap_cols(n2, B, V, 0, 1);
    if (n2[1] < n2[2]) mpm_swap_cols(n2, B, V, 1, 2);
    if (n2[0] < n2[1]) mpm_swap_cols(n2, B, V, 0, 1);

    real_t b0[3] = {B[0], B[3], B[6]};
    real_t b1[3] = {B[1], B[4], B[7]};
    real_t b2[3] = {B[2], B[5], B[8]};

    real_t u0[3], u1[3], u2[3];
    real_t s0 = r_sqrt(r_max(n2[0], R(0.0)));
    if (s0 > R(1e-10)) {
        real_t inv0 = R(1.0) / s0;
        u0[0] = b0[0] * inv0; u0[1] = b0[1] * inv0; u0[2] = b0[2] * inv0;

        real_t d01 = dot3(u0, b1);
        real_t b1p[3] = {b1[0] - d01 * u0[0], b1[1] - d01 * u0[1], b1[2] - d01 * u0[2]};
        real_t s1p = norm3(b1p);
        if (s1p > R(1e-10)) {
            real_t inv1 = R(1.0) / s1p;
            u1[0] = b1p[0] * inv1; u1[1] = b1p[1] * inv1; u1[2] = b1p[2] * inv1;
        } else {
            // Pick coordinate axis least aligned with u0
            real_t ax[3] = {R(0.0), R(0.0), R(0.0)};
            real_t a0 = r_abs(u0[0]), a1 = r_abs(u0[1]), a2 = r_abs(u0[2]);
            if (a0 <= a1 && a0 <= a2) ax[0] = R(1.0);
            else if (a1 <= a2) ax[1] = R(1.0);
            else ax[2] = R(1.0);
            real_t proj = dot3(ax, u0);
            real_t raw[3] = {ax[0] - proj * u0[0], ax[1] - proj * u0[1], ax[2] - proj * u0[2]};
            unit3(raw, u1);
        }
        cross3(u0, u1, u2);
        sig[0] = dot3(u0, b0);
        sig[1] = dot3(u1, b1);
        sig[2] = dot3(u2, b2);
    } else {
        u0[0] = R(1.0); u0[1] = R(0.0); u0[2] = R(0.0);
        u1[0] = R(0.0); u1[1] = R(1.0); u1[2] = R(0.0);
        u2[0] = R(0.0); u2[1] = R(0.0); u2[2] = R(1.0);
        sig[0] = R(0.0); sig[1] = R(0.0); sig[2] = R(0.0);
    }

    U[0] = u0[0]; U[1] = u1[0]; U[2] = u2[0];
    U[3] = u0[1]; U[4] = u1[1]; U[5] = u2[1];
    U[6] = u0[2]; U[7] = u1[2]; U[8] = u2[2];
}

// Klár et al. (SIGGRAPH 2016, §4.3) Hencky-strain Drucker-Prager yield surface return mapping
// with exact per-particle volume correction (vc = log_Jp) preventing cyclic volume swelling.
__device__ __forceinline__ void drucker_prager_step(
    const real_t F_tr[9],
    real_t mu, real_t lam, real_t alpha_dp, real_t cohesion_c,
    real_t vc_in,
    real_t* vc_out,
    real_t F_out[9],
    real_t tau_out[9],
    int* diag_counters
) {
    real_t U[9], s[3], V[9];
    svd3x3(F_tr, U, s, V);

    // Save raw log(det F_tr) BEFORE SVD safety clamping so excess volume from clamping s > 4
    // is retained in vc_new (Note: vc_new is clamped >= 0 because compressive compaction void
    // cannot be negative; under-clamped s < 0.25 residuals are flagged via diag_counters[1]).
    bool svd_clamped = false;
    real_t log_J_raw = R(0.0);
    bool raw_vol_ok = true;
    real_t e[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        if (s[k] < R(0.25) || s[k] > R(4.0)) svd_clamped = true;
        if (s[k] > R(0.0) && r_isfinite(s[k])) {
            log_J_raw += r_log(r_max(s[k], R(1e-12)));
        } else {
            raw_vol_ok = false;
        }
        real_t sk = r_clamp(s[k], R(0.25), R(4.0));
        e[k] = r_log(sk);
    }
    if (svd_clamped) {
        atomic_inc_counter(diag_counters, 0);
    }
    real_t tr_e = e[0] + e[1] + e[2];
    real_t dv_svd = raw_vol_ok ? (log_J_raw - tr_e) : R(0.0);
    // Klár (2016) §4.3 excess plastic log-volume shift: expanded loose grains (vc_in > 0)
    // must close their void before regaining elastic compressive resistance.
    real_t vc_shift = vc_in * (R(1.0) / R(3.0));
    real_t e_sh[3] = {e[0] + vc_shift, e[1] + vc_shift, e[2] + vc_shift};
    real_t tr_eff = tr_e + vc_in;
    real_t tr_vol_raw = tr_eff + dv_svd;
    real_t mean_e = tr_eff * (R(1.0) / R(3.0));
    real_t eh[3] = {e_sh[0] - mean_e, e_sh[1] - mean_e, e_sh[2] - mean_e};
    real_t norm_eh = r_sqrt(eh[0] * eh[0] + eh[1] * eh[1] + eh[2] * eh[2]);

    real_t ep[3];
    real_t vc_new = R(0.0);
    if (tr_eff > cohesion_c) {
        // Case I: Tension beyond cone apex -> sand grains separate (zero tensile stress),
        // track excess log-volume in vc_new so cyclic churning never inflates sand volume!
        real_t c3 = cohesion_c * (R(1.0) / R(3.0));
        ep[0] = c3; ep[1] = c3; ep[2] = c3;
        real_t vc_raw = tr_vol_raw - cohesion_c;
        atomic_inc_counter(diag_counters, 2);
        if (vc_raw < R(0.0) || vc_raw > R(1.5)) {
            atomic_inc_counter(diag_counters, 1);
        }
        vc_new = r_clamp(vc_raw, R(0.0), R(1.5));
    } else {
        real_t k_vol = (R(3.0) * lam + R(2.0) * mu) / r_max(R(2.0) * mu, EPS_SAFE);
        real_t delta_gamma = norm_eh + k_vol * alpha_dp * (tr_eff - cohesion_c);
        if (delta_gamma <= R(0.0)) {
            // Case II: Inside elastic Drucker-Prager cone (void fully closed)
            ep[0] = e_sh[0]; ep[1] = e_sh[1]; ep[2] = e_sh[2];
            if (dv_svd < R(0.0) || dv_svd > R(1.5)) {
                atomic_inc_counter(diag_counters, 1);
            }
            vc_new = r_clamp(dv_svd, R(0.0), R(1.5));
        } else if (norm_eh > R(1e-10)) {
            // Case III: Non-associative isochoric Drucker-Prager shear return (Klar 2016, §4.3).
            // Unclamped return preserves tr(ep) = tr_eff (zero dilation). Adding dv_svd retains
            // pre-clamp raw log(det F_tr) expansion residuals in vc_new when s > 4.0 is clamped.
            real_t sc = delta_gamma / norm_eh;
            const real_t lim_e = R(1.38629436); // ln(4.0)
            ep[0] = r_clamp(e_sh[0] - sc * eh[0], -lim_e, lim_e);
            ep[1] = r_clamp(e_sh[1] - sc * eh[1], -lim_e, lim_e);
            ep[2] = r_clamp(e_sh[2] - sc * eh[2], -lim_e, lim_e);
            real_t tr_ep_c = ep[0] + ep[1] + ep[2];
            real_t vc_raw = tr_vol_raw - tr_ep_c;
            if (vc_raw < R(0.0) || vc_raw > R(1.5)) {
                atomic_inc_counter(diag_counters, 1);
            }
            vc_new = r_clamp(vc_raw, R(0.0), R(1.5));
            atomic_inc_counter(diag_counters, 3);
        } else {
            real_t c3 = cohesion_c * (R(1.0) / R(3.0));
            ep[0] = c3; ep[1] = c3; ep[2] = c3;
            real_t vc_raw = tr_vol_raw - cohesion_c;
            if (vc_raw < R(0.0) || vc_raw > R(1.5)) {
                atomic_inc_counter(diag_counters, 1);
            }
            vc_new = r_clamp(vc_raw, R(0.0), R(1.5));
            atomic_inc_counter(diag_counters, 2);
        }
    }
    *vc_out = vc_new;

    real_t sp[3] = {r_exp(ep[0]), r_exp(ep[1]), r_exp(ep[2])};
    real_t tr_ep = ep[0] + ep[1] + ep[2];
    real_t tk[3] = {
        R(2.0) * mu * ep[0] + lam * tr_ep,
        R(2.0) * mu * ep[1] + lam * tr_ep,
        R(2.0) * mu * ep[2] + lam * tr_ep,
    };

    // Reconstruct F_out = U * diag(sp) * V^T and Kirchhoff stress tau_out = U * diag(tk) * U^T
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            F_out[r * 3 + c] = U[r * 3 + 0] * sp[0] * V[c * 3 + 0]
                             + U[r * 3 + 1] * sp[1] * V[c * 3 + 1]
                             + U[r * 3 + 2] * sp[2] * V[c * 3 + 2];
            tau_out[r * 3 + c] = U[r * 3 + 0] * tk[0] * U[c * 3 + 0]
                               + U[r * 3 + 1] * tk[1] * U[c * 3 + 1]
                               + U[r * 3 + 2] * tk[2] * U[c * 3 + 2];
        }
    }
}

extern "C" __global__ void mpm_clear_grid_kernel(
    int total_g,
    real_t* __restrict__ grid_m,
    real_t* __restrict__ grid_v
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_g) return;
    grid_m[idx] = R(0.0);
    int off = idx * 3;
    grid_v[off + 0] = R(0.0);
    grid_v[off + 1] = R(0.0);
    grid_v[off + 2] = R(0.0);
}

extern "C" __global__ void mpm_p2g_kernel(
    int B, int N,
    int nx, int ny, int nz,
    real_t ox, real_t oy, real_t oz,
    real_t dx, real_t inv_dx,
    real_t dt_sub, real_t p_mass, real_t p_vol0,
    real_t mu, real_t lam, real_t alpha_dp, real_t cohesion_c,
    const real_t* __restrict__ x,    // [B, N, 3]
    const real_t* __restrict__ v,    // [B, N, 3]
    const real_t* __restrict__ C,    // [B, N, 9]
    real_t* __restrict__ F,          // [B, N, 9] (updated in-place with DP projection)
    real_t* __restrict__ vc,         // [B, N] Klár (2016) §4.3 excess plastic log-volume
    real_t* __restrict__ grid_m,     // [B, G]
    real_t* __restrict__ grid_v,     // [B, G, 3]
    int* __restrict__ diag_counters  // [6] optional diagnostic counters
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)B * N) return;
    int64_t e = idx / N;
    int64_t off3 = idx * 3;
    int64_t off9 = idx * 9;

    real_t px = x[off3 + 0], py = x[off3 + 1], pz = x[off3 + 2];
    real_t vx = v[off3 + 0], vy = v[off3 + 1], vz = v[off3 + 2];

    const real_t* Cp = C + off9;
    real_t* Fp = F + off9;

    // Trial deformation gradient F_tr = (I + dt_sub * C_p) * F_p
    real_t F_tr[9];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            real_t a0 = ((r == 0) ? R(1.0) : R(0.0)) + dt_sub * Cp[r * 3 + 0];
            real_t a1 = ((r == 1) ? R(1.0) : R(0.0)) + dt_sub * Cp[r * 3 + 1];
            real_t a2 = ((r == 2) ? R(1.0) : R(0.0)) + dt_sub * Cp[r * 3 + 2];
            F_tr[r * 3 + c] = a0 * Fp[0 * 3 + c] + a1 * Fp[1 * 3 + c] + a2 * Fp[2 * 3 + c];
        }
    }

    real_t F_new[9], tau[9];
    real_t vc_new = R(0.0);
    drucker_prager_step(F_tr, mu, lam, alpha_dp, cohesion_c, vc[idx], &vc_new, F_new, tau, diag_counters);
    vc[idx] = vc_new;
    #pragma unroll
    for (int k = 0; k < 9; ++k) Fp[k] = F_new[k];

    // MLS-MPM affine momentum matrix: A = -dt * (4 / dx^2) * V0 * tau + m_p * C_p
    real_t stress_coeff = -dt_sub * R(4.0) * inv_dx * inv_dx * p_vol0;
    real_t A[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        A[k] = stress_coeff * tau[k] + p_mass * Cp[k];
    }

    // Quadratic B-spline stencil base & weights (clamped cleanly so fx,fy,fz in [0.5, 1.5] always!)
    real_t gx = r_clamp((px - ox) * inv_dx, R(1.5), (real_t)nx - R(2.5));
    real_t gy = r_clamp((py - oy) * inv_dx, R(1.5), (real_t)ny - R(2.5));
    real_t gz = r_clamp((pz - oz) * inv_dx, R(1.5), (real_t)nz - R(2.5));
    int bx = (int)r_floor_mpm(gx - R(0.5));
    int by = (int)r_floor_mpm(gy - R(0.5));
    int bz = (int)r_floor_mpm(gz - R(0.5));
    bx = (bx < 0) ? 0 : ((bx > nx - 3) ? (nx - 3) : bx);
    by = (by < 0) ? 0 : ((by > ny - 3) ? (ny - 3) : by);
    bz = (bz < 0) ? 0 : ((bz > nz - 3) ? (nz - 3) : bz);

    real_t fx = gx - (real_t)bx;
    real_t fy = gy - (real_t)by;
    real_t fz = gz - (real_t)bz;

    real_t wx[3] = {R(0.5) * (R(1.5) - fx) * (R(1.5) - fx), R(0.75) - (fx - R(1.0)) * (fx - R(1.0)), R(0.5) * (fx - R(0.5)) * (fx - R(0.5))};
    real_t wy[3] = {R(0.5) * (R(1.5) - fy) * (R(1.5) - fy), R(0.75) - (fy - R(1.0)) * (fy - R(1.0)), R(0.5) * (fy - R(0.5)) * (fy - R(0.5))};
    real_t wz[3] = {R(0.5) * (R(1.5) - fz) * (R(1.5) - fz), R(0.75) - (fz - R(1.0)) * (fz - R(1.0)), R(0.5) * (fz - R(0.5)) * (fz - R(0.5))};

    int64_t G = (int64_t)nx * ny * nz;
    int64_t gbase = e * G;
    real_t mvx = p_mass * vx, mvy = p_mass * vy, mvz = p_mass * vz;

    #pragma unroll
    for (int di = 0; di < 3; ++di) {
        real_t dpx = ((real_t)di - fx) * dx;
        int ix = bx + di;
        #pragma unroll
        for (int dj = 0; dj < 3; ++dj) {
            real_t dpy = ((real_t)dj - fy) * dx;
            int iy = by + dj;
            real_t wxy = wx[di] * wy[dj];
            #pragma unroll
            for (int dk = 0; dk < 3; ++dk) {
                real_t dpz = ((real_t)dk - fz) * dx;
                real_t w = wxy * wz[dk];
                int iz = bz + dk;
                int64_t gidx = gbase + ((int64_t)ix * ny + iy) * nz + iz;

                real_t qx = mvx + A[0] * dpx + A[1] * dpy + A[2] * dpz;
                real_t qy = mvy + A[3] * dpx + A[4] * dpy + A[5] * dpz;
                real_t qz = mvz + A[6] * dpx + A[7] * dpy + A[8] * dpz;

                atomic_add_real(grid_m + gidx, w * p_mass);
                atomic_add_real(grid_v + gidx * 3 + 0, w * qx);
                atomic_add_real(grid_v + gidx * 3 + 1, w * qy);
                atomic_add_real(grid_v + gidx * 3 + 2, w * qz);
            }
        }
    }
}

extern "C" __global__ void mpm_grid_update_kernel(
    int B, int nx, int ny, int nz,
    real_t ox, real_t oy, real_t oz, real_t dx,
    real_t dt_sub, real_t dt_wrench, real_t p_mass,
    real_t gx, real_t gy, real_t gz,
    real_t grid_damp, real_t sdf_mu, real_t sdf_margin,
    int enable_domain_walls,
    int N_b, int N_c, int N_box,
    real_t body_mu, real_t body_rest, real_t body_k, real_t body_c,
    const real_t* __restrict__ sdf_buf,
    const real_t* __restrict__ body_x,
    const real_t* __restrict__ body_v,
    const real_t* __restrict__ body_r,
    const real_t* __restrict__ body_m,
    const real_t* __restrict__ cap_a,
    const real_t* __restrict__ cap_b,
    const real_t* __restrict__ cap_r,
    const int* __restrict__ cap_owner,
    const real_t* __restrict__ box_p,
    const real_t* __restrict__ box_q,
    const real_t* __restrict__ box_h,
    const int* __restrict__ box_owner,
    int has_box_aniso,
    const real_t* __restrict__ box_aniso_mu,
    const real_t* __restrict__ grid_m,
    real_t* __restrict__ grid_v,
    real_t* __restrict__ body_wrench
) {
    int64_t G = (int64_t)nx * ny * nz;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)B * G) return;

    real_t m = grid_m[idx];
    int64_t off = idx * 3;
    // Precision-aware tiny-mass guard avoids division amplification on fringe weights while preserving conservation
#if FG_USE_FP64
    real_t m_thresh = r_max(R(1e-24), R(1e-14) * p_mass);
#else
    real_t m_thresh = r_max(R(1e-10), R(1e-5) * p_mass);
#endif
    if (m <= m_thresh) {
        grid_v[off + 0] = R(0.0);
        grid_v[off + 1] = R(0.0);
        grid_v[off + 2] = R(0.0);
        return;
    }

    int64_t e = idx / G;
    int64_t g = idx - e * G;
    int iz = (int)(g % nz);
    int64_t tmp = g / nz;
    int iy = (int)(tmp % ny);
    int ix = (int)(tmp / ny);

    real_t inv_m = R(1.0) / m;
    real_t damp = R(1.0) / (R(1.0) + grid_damp * dt_sub);
    real_t vg[3] = {
        (grid_v[off + 0] * inv_m + dt_sub * gx) * damp,
        (grid_v[off + 1] * inv_m + dt_sub * gy) * damp,
        (grid_v[off + 2] * inv_m + dt_sub * gz) * damp,
    };
    // CFL speed guard: particles must not traverse more than 0.45*dx in a single substep
    real_t v_cfl = R(0.45) * dx / r_max(dt_sub, R(1e-9));
    real_t v2 = vg[0] * vg[0] + vg[1] * vg[1] + vg[2] * vg[2];
    if (v2 > v_cfl * v_cfl) {
        real_t sc = v_cfl / r_sqrt(v2);
        vg[0] *= sc; vg[1] *= sc; vg[2] *= sc;
    }
    real_t xg[3] = {ox + (real_t)ix * dx, oy + (real_t)iy * dx, oz + (real_t)iz * dx};

    // 1. Two-way rigid-body sphere/capsule/OBB coupling on the Eulerian grid
    if (N_b > 0 || N_c > 0 || N_box > 0) {
        real_t inv_dt_w = R(1.0) / r_max(dt_wrench, R(1e-12));
        real_t r_node = R(0.5) * dx;
        for (int b = 0; b < N_b; ++b) {
            int b_idx = e * N_b + b;
            real_t rb = body_r[b_idx];
            if (rb <= R(0.0)) continue;
            const real_t* bx = body_x + b_idx * 3;
            const real_t* bv = body_v + b_idx * 6;
            real_t mb = body_m[b_idx];
            real_t J[3], r_lev[3];
            if (eval_rigid_contact_impulse(
                    xg, vg, m, r_node,
                    bx, bv, bv + 3, bx, rb, mb,
                    dt_sub, body_mu, body_rest, body_k, body_c, J, r_lev)) {
                // Keep post-impulse grid velocity within CFL while applying EXACT same clamped J to body & grid
                real_t vn0 = vg[0] + J[0] * inv_m;
                real_t vn1 = vg[1] + J[1] * inv_m;
                real_t vn2 = vg[2] + J[2] * inv_m;
                real_t vn2_mag = vn0 * vn0 + vn1 * vn1 + vn2 * vn2;
                if (vn2_mag > v_cfl * v_cfl) {
                    real_t sc = v_cfl / r_sqrt(vn2_mag);
                    vn0 *= sc; vn1 *= sc; vn2 *= sc;
                    J[0] = (vn0 - vg[0]) * m;
                    J[1] = (vn1 - vg[1]) * m;
                    J[2] = (vn2 - vg[2]) * m;
                }
                vg[0] = vn0; vg[1] = vn1; vg[2] = vn2;
                real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                real_t r_node_lev[3] = {xg[0] - bx[0], xg[1] - bx[1], xg[2] - bx[2]};
                real_t tau[3];
                cross3(r_node_lev, neg_F, tau);
                real_t* wdst = body_wrench + b_idx * 6;
                atomic_add_real(wdst + 0, neg_F[0]);
                atomic_add_real(wdst + 1, neg_F[1]);
                atomic_add_real(wdst + 2, neg_F[2]);
                atomic_add_real(wdst + 3, tau[0]);
                atomic_add_real(wdst + 4, tau[1]);
                atomic_add_real(wdst + 5, tau[2]);
            }
        }
        for (int c = 0; c < N_c; ++c) {
            int owner = cap_owner[c];
            if (owner < 0 || owner >= N_b) continue;
            real_t rc = cap_r[c];
            if (rc <= R(0.0)) continue;
            int c_idx = e * N_c + c;
            const real_t* ca = cap_a + c_idx * 3;
            const real_t* cb = cap_b + c_idx * 3;
            real_t ab[3] = {cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]};
            real_t ap[3] = {xg[0] - ca[0], xg[1] - ca[1], xg[2] - ca[2]};
            real_t ab2 = dot3(ab, ab);
            real_t u = (ab2 > EPS_SAFE) ? r_clamp(dot3(ap, ab) / ab2, R(0.0), R(1.0)) : R(0.0);
            real_t closest[3] = {ca[0] + u * ab[0], ca[1] + u * ab[1], ca[2] + u * ab[2]};

            int b_idx = e * N_b + owner;
            const real_t* bx = body_x + b_idx * 3;
            const real_t* bv = body_v + b_idx * 6;
            real_t mb = body_m[b_idx];
            real_t J[3], r_lev[3];
            if (eval_rigid_contact_impulse(
                    xg, vg, m, r_node,
                    bx, bv, bv + 3, closest, rc, mb,
                    dt_sub, body_mu, body_rest, body_k, body_c, J, r_lev)) {
                real_t vn0 = vg[0] + J[0] * inv_m;
                real_t vn1 = vg[1] + J[1] * inv_m;
                real_t vn2 = vg[2] + J[2] * inv_m;
                real_t vn2_mag = vn0 * vn0 + vn1 * vn1 + vn2 * vn2;
                if (vn2_mag > v_cfl * v_cfl) {
                    real_t sc = v_cfl / r_sqrt(vn2_mag);
                    vn0 *= sc; vn1 *= sc; vn2 *= sc;
                    J[0] = (vn0 - vg[0]) * m;
                    J[1] = (vn1 - vg[1]) * m;
                    J[2] = (vn2 - vg[2]) * m;
                }
                vg[0] = vn0; vg[1] = vn1; vg[2] = vn2;
                real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                real_t r_node_lev[3] = {xg[0] - bx[0], xg[1] - bx[1], xg[2] - bx[2]};
                real_t tau[3];
                cross3(r_node_lev, neg_F, tau);
                real_t* wdst = body_wrench + b_idx * 6;
                atomic_add_real(wdst + 0, neg_F[0]);
                atomic_add_real(wdst + 1, neg_F[1]);
                atomic_add_real(wdst + 2, neg_F[2]);
                atomic_add_real(wdst + 3, tau[0]);
                atomic_add_real(wdst + 4, tau[1]);
                atomic_add_real(wdst + 5, tau[2]);
            }
        }
        for (int k = 0; k < N_box; ++k) {
            int owner = box_owner[k];
            if (owner < 0 || owner >= N_b) continue;
            // For directional anisotropic wheel/skid OBBs on continuum sand:
            // - Tall round-tread CAD wheels (hz >= hx) are coupled continuously at Lagrangian
            //   particle resolution inside mpm_g2p_kernel (eliminating dx=11.5 mm discrete
            //   vertical grid-layer cliffs and Y-phase lattice alignment artifacts while
            //   preserving machine-precision Newton's 3rd-law momentum conservation).
            // - Flat tread skids (hz < hx): exact OBB surface (r = 0, m >= 1.5*p_mass) for clean
            //   pure-tangential Coulomb drawbar shear without front-edge normal bias.
            bool is_tall_wheel = (box_h[k * 3 + 2] >= box_h[k * 3 + 0]);
            if (has_box_aniso && is_tall_wheel) continue;
            if (has_box_aniso && m < R(1.5) * p_mass) continue;
            real_t r_box_eff = has_box_aniso ? R(0.0) : r_node;
            int k_idx = e * N_box + k;
            int b_idx = e * N_b + owner;
            const real_t* bx = body_x + b_idx * 3;
            const real_t* bv = body_v + b_idx * 6;
            real_t mb = body_m[b_idx];
            real_t J[3], r_lev[3], push[3];
            const real_t* aniso_ptr = has_box_aniso ? (box_aniso_mu + k_idx * 3) : nullptr;
            if (eval_rigid_obb_aniso_contact_impulse(
                    xg, vg, m, r_box_eff,
                    bx, bv, bv + 3,
                    box_p + k_idx * 3, box_q + k_idx * 4, box_h + k * 3, mb,
                    dt_sub, body_mu, has_box_aniso, aniso_ptr,
                    body_rest, body_k, body_c, J, r_lev, push)) {
                real_t vn0 = vg[0] + J[0] * inv_m;
                real_t vn1 = vg[1] + J[1] * inv_m;
                real_t vn2 = vg[2] + J[2] * inv_m;
                real_t vn2_mag = vn0 * vn0 + vn1 * vn1 + vn2 * vn2;
                if (vn2_mag > v_cfl * v_cfl) {
                    real_t sc = v_cfl / r_sqrt(vn2_mag);
                    vn0 *= sc; vn1 *= sc; vn2 *= sc;
                    J[0] = (vn0 - vg[0]) * m;
                    J[1] = (vn1 - vg[1]) * m;
                    J[2] = (vn2 - vg[2]) * m;
                }
                vg[0] = vn0; vg[1] = vn1; vg[2] = vn2;
                real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                real_t r_node_lev[3] = {xg[0] - bx[0], xg[1] - bx[1], xg[2] - bx[2]};
                real_t tau[3];
                cross3(r_node_lev, neg_F, tau);
                real_t* wdst = body_wrench + b_idx * 6;
                atomic_add_real(wdst + 0, neg_F[0]);
                atomic_add_real(wdst + 1, neg_F[1]);
                atomic_add_real(wdst + 2, neg_F[2]);
                atomic_add_real(wdst + 3, tau[0]);
                atomic_add_real(wdst + 4, tau[1]);
                atomic_add_real(wdst + 5, tau[2]);
            }
        }
    }

    // 2. ComposableSDFWorld Coulomb boundary condition (Klár et al. 2016)
    SdfHit hit = sdf_world_query(xg[0], xg[1], xg[2], sdf_buf);
    if (hit.phi <= sdf_margin) {
        real_t n[3] = {hit.normal[0], hit.normal[1], hit.normal[2]};
        real_t vn = dot3(vg, n);
        if (vn < R(0.0)) {
            real_t vt[3] = {vg[0] - vn * n[0], vg[1] - vn * n[1], vg[2] - vn * n[2]};
            real_t vt_mag = norm3(vt);
            if (vt_mag <= -sdf_mu * vn) {
                vg[0] = R(0.0); vg[1] = R(0.0); vg[2] = R(0.0);
            } else {
                real_t s = R(1.0) + sdf_mu * vn / r_max(vt_mag, EPS_SAFE);
                vg[0] = vt[0] * s;
                vg[1] = vt[1] * s;
                vg[2] = vt[2] * s;
            }
        }
    }

    // 3. Domain box safety walls (prevents particles leaving grid stencil bounds)
    if (enable_domain_walls) {
        const int pad = 2;
        if (ix < pad && vg[0] < R(0.0)) vg[0] = R(0.0);
        if (ix > nx - 1 - pad && vg[0] > R(0.0)) vg[0] = R(0.0);
        if (iy < pad && vg[1] < R(0.0)) vg[1] = R(0.0);
        if (iy > ny - 1 - pad && vg[1] > R(0.0)) vg[1] = R(0.0);
        if (iz < pad && vg[2] < R(0.0)) vg[2] = R(0.0);
        if (iz > nz - 1 - pad && vg[2] > R(0.0)) vg[2] = R(0.0);
    }

    grid_v[off + 0] = vg[0];
    grid_v[off + 1] = vg[1];
    grid_v[off + 2] = vg[2];
}

extern "C" __global__ void mpm_g2p_kernel(
    int B, int N,
    int nx, int ny, int nz,
    real_t ox, real_t oy, real_t oz,
    real_t dx, real_t inv_dx, real_t dt_sub,
    const real_t* __restrict__ grid_v,
    real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ C
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)B * N) return;
    int64_t e = idx / N;
    int64_t off3 = idx * 3;
    int64_t off9 = idx * 9;

    real_t px = x[off3 + 0], py = x[off3 + 1], pz = x[off3 + 2];
    real_t gx = r_clamp((px - ox) * inv_dx, R(1.5), (real_t)nx - R(2.5));
    real_t gy = r_clamp((py - oy) * inv_dx, R(1.5), (real_t)ny - R(2.5));
    real_t gz = r_clamp((pz - oz) * inv_dx, R(1.5), (real_t)nz - R(2.5));
    int bx = (int)r_floor_mpm(gx - R(0.5));
    int by = (int)r_floor_mpm(gy - R(0.5));
    int bz = (int)r_floor_mpm(gz - R(0.5));
    bx = (bx < 0) ? 0 : ((bx > nx - 3) ? (nx - 3) : bx);
    by = (by < 0) ? 0 : ((by > ny - 3) ? (ny - 3) : by);
    bz = (bz < 0) ? 0 : ((bz > nz - 3) ? (nz - 3) : bz);

    real_t fx = gx - (real_t)bx;
    real_t fy = gy - (real_t)by;
    real_t fz = gz - (real_t)bz;

    real_t wx[3] = {R(0.5) * (R(1.5) - fx) * (R(1.5) - fx), R(0.75) - (fx - R(1.0)) * (fx - R(1.0)), R(0.5) * (fx - R(0.5)) * (fx - R(0.5))};
    real_t wy[3] = {R(0.5) * (R(1.5) - fy) * (R(1.5) - fy), R(0.75) - (fy - R(1.0)) * (fy - R(1.0)), R(0.5) * (fy - R(0.5)) * (fy - R(0.5))};
    real_t wz[3] = {R(0.5) * (R(1.5) - fz) * (R(1.5) - fz), R(0.75) - (fz - R(1.0)) * (fz - R(1.0)), R(0.5) * (fz - R(0.5)) * (fz - R(0.5))};

    int64_t G = (int64_t)nx * ny * nz;
    int64_t gbase = e * G;
    real_t new_v[3] = {R(0.0), R(0.0), R(0.0)};
    real_t new_C[9] = {R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)};
    real_t inv_dp = R(4.0) * inv_dx * inv_dx;

    #pragma unroll
    for (int di = 0; di < 3; ++di) {
        real_t dpx = ((real_t)di - fx) * dx;
        int ix = bx + di;
        #pragma unroll
        for (int dj = 0; dj < 3; ++dj) {
            real_t dpy = ((real_t)dj - fy) * dx;
            int iy = by + dj;
            real_t wxy = wx[di] * wy[dj];
            #pragma unroll
            for (int dk = 0; dk < 3; ++dk) {
                real_t dpz = ((real_t)dk - fz) * dx;
                real_t w = wxy * wz[dk];
                int iz = bz + dk;
                int64_t gidx = (gbase + ((int64_t)ix * ny + iy) * nz + iz) * 3;
                real_t gv0 = grid_v[gidx + 0];
                real_t gv1 = grid_v[gidx + 1];
                real_t gv2 = grid_v[gidx + 2];

                new_v[0] += w * gv0;
                new_v[1] += w * gv1;
                new_v[2] += w * gv2;

                real_t wc = w * inv_dp;
                new_C[0] += wc * gv0 * dpx; new_C[1] += wc * gv0 * dpy; new_C[2] += wc * gv0 * dpz;
                new_C[3] += wc * gv1 * dpx; new_C[4] += wc * gv1 * dpy; new_C[5] += wc * gv1 * dpz;
                new_C[6] += wc * gv2 * dpx; new_C[7] += wc * gv2 * dpy; new_C[8] += wc * gv2 * dpz;
            }
        }
    }

    real_t min_x = ox + R(1.55) * dx, max_x = ox + ((real_t)nx - R(2.55)) * dx;
    real_t min_y = oy + R(1.55) * dx, max_y = oy + ((real_t)ny - R(2.55)) * dx;
    real_t min_z = oz + R(1.55) * dx, max_z = oz + ((real_t)nz - R(2.55)) * dx;

    real_t nx_p = r_clamp(px + dt_sub * new_v[0], min_x, max_x);
    real_t ny_p = r_clamp(py + dt_sub * new_v[1], min_y, max_y);
    real_t nz_p = r_clamp(pz + dt_sub * new_v[2], min_z, max_z);

    x[off3 + 0] = nx_p;
    x[off3 + 1] = ny_p;
    x[off3 + 2] = nz_p;
    v[off3 + 0] = new_v[0];
    v[off3 + 1] = new_v[1];
    v[off3 + 2] = new_v[2];
    #pragma unroll
    for (int k = 0; k < 9; ++k) C[off9 + k] = new_C[k];
}

// Fused G2P + P2G ping-pong kernel: keeps new_v[3] and new_C[9] in registers across the
// G2P->P2G boundary, cutting DRAM traffic for v/C to zero on intermediate substeps.
extern "C" __global__ void mpm_g2p2g_kernel(
    int B, int N,
    int nx, int ny, int nz,
    real_t ox, real_t oy, real_t oz,
    real_t dx, real_t inv_dx,
    real_t dt_sub, real_t p_mass, real_t p_vol0,
    real_t mu, real_t lam, real_t alpha_dp, real_t cohesion_c,
    const real_t* __restrict__ grid_v_src,
    real_t* __restrict__ x,
    real_t* __restrict__ F,
    real_t* __restrict__ vc,
    real_t* __restrict__ grid_m_dst,
    real_t* __restrict__ grid_v_dst,
    int* __restrict__ diag_counters
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)B * N) return;
    int64_t e = idx / N;
    int64_t off3 = idx * 3;
    int64_t off9 = idx * 9;

    // 1. G2P gather from grid_v_src
    real_t px = x[off3 + 0], py = x[off3 + 1], pz = x[off3 + 2];
    real_t gx = r_clamp((px - ox) * inv_dx, R(1.5), (real_t)nx - R(2.5));
    real_t gy = r_clamp((py - oy) * inv_dx, R(1.5), (real_t)ny - R(2.5));
    real_t gz = r_clamp((pz - oz) * inv_dx, R(1.5), (real_t)nz - R(2.5));
    int bx = (int)r_floor_mpm(gx - R(0.5));
    int by = (int)r_floor_mpm(gy - R(0.5));
    int bz = (int)r_floor_mpm(gz - R(0.5));
    bx = (bx < 0) ? 0 : ((bx > nx - 3) ? (nx - 3) : bx);
    by = (by < 0) ? 0 : ((by > ny - 3) ? (ny - 3) : by);
    bz = (bz < 0) ? 0 : ((bz > nz - 3) ? (nz - 3) : bz);

    real_t fx = gx - (real_t)bx;
    real_t fy = gy - (real_t)by;
    real_t fz = gz - (real_t)bz;

    real_t wx[3] = {R(0.5) * (R(1.5) - fx) * (R(1.5) - fx), R(0.75) - (fx - R(1.0)) * (fx - R(1.0)), R(0.5) * (fx - R(0.5)) * (fx - R(0.5))};
    real_t wy[3] = {R(0.5) * (R(1.5) - fy) * (R(1.5) - fy), R(0.75) - (fy - R(1.0)) * (fy - R(1.0)), R(0.5) * (fy - R(0.5)) * (fy - R(0.5))};
    real_t wz[3] = {R(0.5) * (R(1.5) - fz) * (R(1.5) - fz), R(0.75) - (fz - R(1.0)) * (fz - R(1.0)), R(0.5) * (fz - R(0.5)) * (fz - R(0.5))};

    int64_t G = (int64_t)nx * ny * nz;
    int64_t gbase = e * G;
    real_t new_v[3] = {R(0.0), R(0.0), R(0.0)};
    real_t new_C[9] = {R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)};
    real_t inv_dp = R(4.0) * inv_dx * inv_dx;

    #pragma unroll
    for (int di = 0; di < 3; ++di) {
        real_t dpx = ((real_t)di - fx) * dx;
        int ix = bx + di;
        #pragma unroll
        for (int dj = 0; dj < 3; ++dj) {
            real_t dpy = ((real_t)dj - fy) * dx;
            int iy = by + dj;
            real_t wxy = wx[di] * wy[dj];
            #pragma unroll
            for (int dk = 0; dk < 3; ++dk) {
                real_t dpz = ((real_t)dk - fz) * dx;
                real_t w = wxy * wz[dk];
                int iz = bz + dk;
                int64_t gidx = (gbase + ((int64_t)ix * ny + iy) * nz + iz) * 3;
                real_t gv0 = grid_v_src[gidx + 0];
                real_t gv1 = grid_v_src[gidx + 1];
                real_t gv2 = grid_v_src[gidx + 2];

                new_v[0] += w * gv0;
                new_v[1] += w * gv1;
                new_v[2] += w * gv2;

                real_t wc = w * inv_dp;
                new_C[0] += wc * gv0 * dpx; new_C[1] += wc * gv0 * dpy; new_C[2] += wc * gv0 * dpz;
                new_C[3] += wc * gv1 * dpx; new_C[4] += wc * gv1 * dpy; new_C[5] += wc * gv1 * dpz;
                new_C[6] += wc * gv2 * dpx; new_C[7] += wc * gv2 * dpy; new_C[8] += wc * gv2 * dpz;
            }
        }
    }

    real_t min_x = ox + R(1.55) * dx, max_x = ox + ((real_t)nx - R(2.55)) * dx;
    real_t min_y = oy + R(1.55) * dx, max_y = oy + ((real_t)ny - R(2.55)) * dx;
    real_t min_z = oz + R(1.55) * dx, max_z = oz + ((real_t)nz - R(2.55)) * dx;

    real_t nx_p = r_clamp(px + dt_sub * new_v[0], min_x, max_x);
    real_t ny_p = r_clamp(py + dt_sub * new_v[1], min_y, max_y);
    real_t nz_p = r_clamp(pz + dt_sub * new_v[2], min_z, max_z);
    x[off3 + 0] = nx_p;
    x[off3 + 1] = ny_p;
    x[off3 + 2] = nz_p;

    // 2. P2G constitutive update + scatter directly from registers to grid_m_dst/grid_v_dst
    real_t* Fp = F + off9;
    real_t F_tr[9];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            real_t a0 = ((r == 0) ? R(1.0) : R(0.0)) + dt_sub * new_C[r * 3 + 0];
            real_t a1 = ((r == 1) ? R(1.0) : R(0.0)) + dt_sub * new_C[r * 3 + 1];
            real_t a2 = ((r == 2) ? R(1.0) : R(0.0)) + dt_sub * new_C[r * 3 + 2];
            F_tr[r * 3 + c] = a0 * Fp[0 * 3 + c] + a1 * Fp[1 * 3 + c] + a2 * Fp[2 * 3 + c];
        }
    }

    real_t F_new[9], tau[9];
    real_t vc_new = R(0.0);
    drucker_prager_step(F_tr, mu, lam, alpha_dp, cohesion_c, vc[idx], &vc_new, F_new, tau, diag_counters);
    vc[idx] = vc_new;
    #pragma unroll
    for (int k = 0; k < 9; ++k) Fp[k] = F_new[k];

    real_t stress_coeff = -dt_sub * inv_dp * p_vol0;
    real_t A[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        A[k] = stress_coeff * tau[k] + p_mass * new_C[k];
    }

    gx = r_clamp((nx_p - ox) * inv_dx, R(1.5), (real_t)nx - R(2.5));
    gy = r_clamp((ny_p - oy) * inv_dx, R(1.5), (real_t)ny - R(2.5));
    gz = r_clamp((nz_p - oz) * inv_dx, R(1.5), (real_t)nz - R(2.5));
    bx = (int)r_floor_mpm(gx - R(0.5));
    by = (int)r_floor_mpm(gy - R(0.5));
    bz = (int)r_floor_mpm(gz - R(0.5));
    bx = (bx < 0) ? 0 : ((bx > nx - 3) ? (nx - 3) : bx);
    by = (by < 0) ? 0 : ((by > ny - 3) ? (ny - 3) : by);
    bz = (bz < 0) ? 0 : ((bz > nz - 3) ? (nz - 3) : bz);

    fx = gx - (real_t)bx;
    fy = gy - (real_t)by;
    fz = gz - (real_t)bz;

    wx[0] = R(0.5) * (R(1.5) - fx) * (R(1.5) - fx);
    wx[1] = R(0.75) - (fx - R(1.0)) * (fx - R(1.0));
    wx[2] = R(0.5) * (fx - R(0.5)) * (fx - R(0.5));
    wy[0] = R(0.5) * (R(1.5) - fy) * (R(1.5) - fy);
    wy[1] = R(0.75) - (fy - R(1.0)) * (fy - R(1.0));
    wy[2] = R(0.5) * (fy - R(0.5)) * (fy - R(0.5));
    wz[0] = R(0.5) * (R(1.5) - fz) * (R(1.5) - fz);
    wz[1] = R(0.75) - (fz - R(1.0)) * (fz - R(1.0));
    wz[2] = R(0.5) * (fz - R(0.5)) * (fz - R(0.5));

    real_t mvx = p_mass * new_v[0], mvy = p_mass * new_v[1], mvz = p_mass * new_v[2];

    #pragma unroll
    for (int di = 0; di < 3; ++di) {
        real_t dpx = ((real_t)di - fx) * dx;
        int ix = bx + di;
        #pragma unroll
        for (int dj = 0; dj < 3; ++dj) {
            real_t dpy = ((real_t)dj - fy) * dx;
            int iy = by + dj;
            real_t wxy = wx[di] * wy[dj];
            #pragma unroll
            for (int dk = 0; dk < 3; ++dk) {
                real_t dpz = ((real_t)dk - fz) * dx;
                real_t w = wxy * wz[dk];
                int iz = bz + dk;
                int64_t gidx = gbase + ((int64_t)ix * ny + iy) * nz + iz;

                real_t qx = mvx + A[0] * dpx + A[1] * dpy + A[2] * dpz;
                real_t qy = mvy + A[3] * dpx + A[4] * dpy + A[5] * dpz;
                real_t qz = mvz + A[6] * dpx + A[7] * dpy + A[8] * dpz;

                atomic_add_real(grid_m_dst + gidx, w * p_mass);
                atomic_add_real(grid_v_dst + gidx * 3 + 0, w * qx);
                atomic_add_real(grid_v_dst + gidx * 3 + 1, w * qy);
                atomic_add_real(grid_v_dst + gidx * 3 + 2, w * qz);
            }
        }
    }
}

// ============================================================================
// Sparse Active-Cell real4 Grid + Adaptive SMEM Tile Scatter Kernels (v4)
// grid_mv layout: [B, G, 4] where (.x,.y,.z) = momentum/velocity and .w = mass.
// ============================================================================
#define MPM_SPARSE_BLOCK 128
#define MPM_TILE_MAX_CELLS 1024

__device__ __forceinline__ void mpm_scatter_sparse_block(
    bool active, int tid, int e, int64_t G, int ny, int nz,
    int bx, int by, int bz,
    real_t fx, real_t fy, real_t fz, real_t dx,
    const real_t wx[3], const real_t wy[3], const real_t wz[3],
    real_t p_mass, real_t mvx, real_t mvy, real_t mvz,
    const real_t A[9],
    real_t* __restrict__ grid_mv_dst,
    int* __restrict__ active_cells_dst,
    int* __restrict__ active_count_dst
) {
#if !FG_USE_FP64
    __shared__ int s_red[8];
    __shared__ float s_tile[MPM_TILE_MAX_CELLS * 4];
    if (tid == 0) {
        s_red[0] = 0x7FFFFFFF; s_red[1] = -1;
        s_red[2] = 0x7FFFFFFF; s_red[3] = -1;
        s_red[4] = 0x7FFFFFFF; s_red[5] = -1;
        s_red[6] = 0x7FFFFFFF; s_red[7] = -1;
    }
    __syncthreads();
    if (active) {
        atomicMin(&s_red[0], e); atomicMax(&s_red[1], e);
        atomicMin(&s_red[2], bx); atomicMax(&s_red[3], bx);
        atomicMin(&s_red[4], by); atomicMax(&s_red[5], by);
        atomicMin(&s_red[6], bz); atomicMax(&s_red[7], bz);
    }
    __syncthreads();
    int min_e = s_red[0], max_e = s_red[1];
    int ox0 = s_red[2], oy0 = s_red[4], oz0 = s_red[6];
    int sx = (s_red[3] - ox0) + 3;
    int sy = (s_red[5] - oy0) + 3;
    int sz = (s_red[7] - oz0) + 3;
    bool use_smem = (min_e == max_e && min_e >= 0 && sx > 0 && sy > 0 && sz > 0 && (long long)sx * sy * sz <= MPM_TILE_MAX_CELLS);
    if (use_smem) {
        int tile_vol = sx * sy * sz;
        for (int t = tid; t < tile_vol; t += MPM_SPARSE_BLOCK) {
            reinterpret_cast<float4*>(s_tile)[t] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        __syncthreads();
        if (active) {
            int lbx = bx - ox0, lby = by - oy0, lbz = bz - oz0;
            #pragma unroll
            for (int di = 0; di < 3; ++di) {
                float dpx = ((float)di - fx) * dx;
                int lx = lbx + di;
                #pragma unroll
                for (int dj = 0; dj < 3; ++dj) {
                    float dpy = ((float)dj - fy) * dx;
                    int ly = lby + dj;
                    float wxy = wx[di] * wy[dj];
                    #pragma unroll
                    for (int dk = 0; dk < 3; ++dk) {
                        float dpz = ((float)dk - fz) * dx;
                        float w = wxy * wz[dk];
                        int lz = lbz + dk;
                        int t4 = ((lx * sy + ly) * sz + lz) * 4;
                        float qx = mvx + A[0] * dpx + A[1] * dpy + A[2] * dpz;
                        float qy = mvy + A[3] * dpx + A[4] * dpy + A[5] * dpz;
                        float qz = mvz + A[6] * dpx + A[7] * dpy + A[8] * dpz;
                        atomicAdd(s_tile + t4 + 0, w * qx);
                        atomicAdd(s_tile + t4 + 1, w * qy);
                        atomicAdd(s_tile + t4 + 2, w * qz);
                        atomicAdd(s_tile + t4 + 3, w * p_mass);
                    }
                }
            }
        }
        __syncthreads();
        int64_t gbase_tile = (int64_t)min_e * G;
        for (int t = tid; t < tile_vol; t += MPM_SPARSE_BLOCK) {
            float4 val = reinterpret_cast<float4*>(s_tile)[t];
            if (val.w > 0.0f) {
                int lz = t % sz;
                int tmp = t / sz;
                int ly = tmp % sy;
                int lx = tmp / sy;
                int64_t g = (((int64_t)(ox0 + lx) * ny) + (oy0 + ly)) * nz + (oz0 + lz);
                int64_t off4 = (gbase_tile + g) * 4;
                float old_m = atomicAdd(grid_mv_dst + off4 + 3, val.w);
                atomicAdd(grid_mv_dst + off4 + 0, val.x);
                atomicAdd(grid_mv_dst + off4 + 1, val.y);
                atomicAdd(grid_mv_dst + off4 + 2, val.z);
                if (old_m == 0.0f) {
                    int slot = atomicAdd(active_count_dst + min_e, 1);
                    if ((int64_t)slot < G) active_cells_dst[gbase_tile + slot] = (int)g;
                }
            }
        }
        return;
    }
#endif
    if (!active) return;
    int64_t gbase = (int64_t)e * G;
    #pragma unroll
    for (int di = 0; di < 3; ++di) {
        real_t dpx = ((real_t)di - fx) * dx;
        int ix = bx + di;
        #pragma unroll
        for (int dj = 0; dj < 3; ++dj) {
            real_t dpy = ((real_t)dj - fy) * dx;
            int iy = by + dj;
            real_t wxy = wx[di] * wy[dj];
            #pragma unroll
            for (int dk = 0; dk < 3; ++dk) {
                real_t dpz = ((real_t)dk - fz) * dx;
                real_t w = wxy * wz[dk];
                real_t wm = w * p_mass;
                if (wm <= R(0.0)) continue;
                int iz = bz + dk;
                int64_t g = ((int64_t)ix * ny + iy) * nz + iz;
                int64_t off4 = (gbase + g) * 4;
                real_t qx = mvx + A[0] * dpx + A[1] * dpy + A[2] * dpz;
                real_t qy = mvy + A[3] * dpx + A[4] * dpy + A[5] * dpz;
                real_t qz = mvz + A[6] * dpx + A[7] * dpy + A[8] * dpz;
                real_t old_m = atomic_add_real_ret(grid_mv_dst + off4 + 3, wm);
                atomic_add_real(grid_mv_dst + off4 + 0, w * qx);
                atomic_add_real(grid_mv_dst + off4 + 1, w * qy);
                atomic_add_real(grid_mv_dst + off4 + 2, w * qz);
                if (old_m == R(0.0)) {
                    int slot = atomicAdd(active_count_dst + e, 1);
                    if ((int64_t)slot < G) active_cells_dst[gbase + slot] = (int)g;
                }
            }
        }
    }
}

extern "C" __global__ void mpm_p2g_sparse_kernel(
    int B, int N,
    int nx, int ny, int nz,
    real_t ox, real_t oy, real_t oz,
    real_t dx, real_t inv_dx,
    real_t dt_sub, real_t p_mass, real_t p_vol0,
    real_t mu, real_t lam, real_t alpha_dp, real_t cohesion_c,
    const real_t* __restrict__ x,
    const real_t* __restrict__ v,
    const real_t* __restrict__ C,
    real_t* __restrict__ F,
    real_t* __restrict__ vc,
    real_t* __restrict__ grid_mv_dst,
    int* __restrict__ active_cells_dst,
    int* __restrict__ active_count_dst,
    int* __restrict__ diag_counters
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    bool active = (idx < (int64_t)B * N);
    int e = 0, bx = 0, by = 0, bz = 0;
    int64_t G = (int64_t)nx * ny * nz;
    real_t fx = R(0.0), fy = R(0.0), fz = R(0.0);
    real_t wx[3] = {R(0.0), R(0.0), R(0.0)};
    real_t wy[3] = {R(0.0), R(0.0), R(0.0)};
    real_t wz[3] = {R(0.0), R(0.0), R(0.0)};
    real_t A[9] = {R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)};
    real_t mvx = R(0.0), mvy = R(0.0), mvz = R(0.0);

    if (active) {
        e = (int)(idx / N);
        int64_t off3 = idx * 3;
        int64_t off9 = idx * 9;
        real_t px = x[off3 + 0], py = x[off3 + 1], pz = x[off3 + 2];
        real_t vx = v[off3 + 0], vy = v[off3 + 1], vz = v[off3 + 2];
        const real_t* Cp = C + off9;
        real_t* Fp = F + off9;

        real_t F_tr[9];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                real_t a0 = ((r == 0) ? R(1.0) : R(0.0)) + dt_sub * Cp[r * 3 + 0];
                real_t a1 = ((r == 1) ? R(1.0) : R(0.0)) + dt_sub * Cp[r * 3 + 1];
                real_t a2 = ((r == 2) ? R(1.0) : R(0.0)) + dt_sub * Cp[r * 3 + 2];
                F_tr[r * 3 + c] = a0 * Fp[0 * 3 + c] + a1 * Fp[1 * 3 + c] + a2 * Fp[2 * 3 + c];
            }
        }
        real_t F_new[9], tau[9], vc_new = R(0.0);
        drucker_prager_step(F_tr, mu, lam, alpha_dp, cohesion_c, vc[idx], &vc_new, F_new, tau, diag_counters);
        vc[idx] = vc_new;
        #pragma unroll
        for (int k = 0; k < 9; ++k) Fp[k] = F_new[k];

        real_t stress_coeff = -dt_sub * R(4.0) * inv_dx * inv_dx * p_vol0;
        #pragma unroll
        for (int k = 0; k < 9; ++k) A[k] = stress_coeff * tau[k] + p_mass * Cp[k];

        real_t gx = r_clamp((px - ox) * inv_dx, R(1.5), (real_t)nx - R(2.5));
        real_t gy = r_clamp((py - oy) * inv_dx, R(1.5), (real_t)ny - R(2.5));
        real_t gz = r_clamp((pz - oz) * inv_dx, R(1.5), (real_t)nz - R(2.5));
        bx = (int)r_floor_mpm(gx - R(0.5));
        by = (int)r_floor_mpm(gy - R(0.5));
        bz = (int)r_floor_mpm(gz - R(0.5));
        bx = (bx < 0) ? 0 : ((bx > nx - 3) ? (nx - 3) : bx);
        by = (by < 0) ? 0 : ((by > ny - 3) ? (ny - 3) : by);
        bz = (bz < 0) ? 0 : ((bz > nz - 3) ? (nz - 3) : bz);
        fx = gx - (real_t)bx; fy = gy - (real_t)by; fz = gz - (real_t)bz;
        wx[0] = R(0.5) * (R(1.5) - fx) * (R(1.5) - fx); wx[1] = R(0.75) - (fx - R(1.0)) * (fx - R(1.0)); wx[2] = R(0.5) * (fx - R(0.5)) * (fx - R(0.5));
        wy[0] = R(0.5) * (R(1.5) - fy) * (R(1.5) - fy); wy[1] = R(0.75) - (fy - R(1.0)) * (fy - R(1.0)); wy[2] = R(0.5) * (fy - R(0.5)) * (fy - R(0.5));
        wz[0] = R(0.5) * (R(1.5) - fz) * (R(1.5) - fz); wz[1] = R(0.75) - (fz - R(1.0)) * (fz - R(1.0)); wz[2] = R(0.5) * (fz - R(0.5)) * (fz - R(0.5));
        mvx = p_mass * vx; mvy = p_mass * vy; mvz = p_mass * vz;
    }

    mpm_scatter_sparse_block(
        active, threadIdx.x, e, G, ny, nz, bx, by, bz,
        fx, fy, fz, dx, wx, wy, wz, p_mass, mvx, mvy, mvz, A,
        grid_mv_dst, active_cells_dst, active_count_dst
    );
}

extern "C" __global__ void mpm_g2p2g_sparse_kernel(
    int B, int N,
    int nx, int ny, int nz,
    real_t ox, real_t oy, real_t oz,
    real_t dx, real_t inv_dx,
    real_t dt_sub, real_t p_mass, real_t p_vol0,
    real_t mu, real_t lam, real_t alpha_dp, real_t cohesion_c,
    const real_t* __restrict__ grid_mv_src,
    real_t* __restrict__ x,
    real_t* __restrict__ F,
    real_t* __restrict__ vc,
    real_t* __restrict__ grid_mv_dst,
    int* __restrict__ active_cells_dst,
    int* __restrict__ active_count_dst,
    int* __restrict__ diag_counters
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    bool active = (idx < (int64_t)B * N);
    int e = 0, bx = 0, by = 0, bz = 0;
    int64_t G = (int64_t)nx * ny * nz;
    real_t fx = R(0.0), fy = R(0.0), fz = R(0.0);
    real_t wx[3] = {R(0.0), R(0.0), R(0.0)};
    real_t wy[3] = {R(0.0), R(0.0), R(0.0)};
    real_t wz[3] = {R(0.0), R(0.0), R(0.0)};
    real_t A[9] = {R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)};
    real_t mvx = R(0.0), mvy = R(0.0), mvz = R(0.0);

    if (active) {
        e = (int)(idx / N);
        int64_t off3 = idx * 3;
        int64_t off9 = idx * 9;
        int64_t gbase = (int64_t)e * G;
        real_t px = x[off3 + 0], py = x[off3 + 1], pz = x[off3 + 2];
        real_t gx = r_clamp((px - ox) * inv_dx, R(1.5), (real_t)nx - R(2.5));
        real_t gy = r_clamp((py - oy) * inv_dx, R(1.5), (real_t)ny - R(2.5));
        real_t gz = r_clamp((pz - oz) * inv_dx, R(1.5), (real_t)nz - R(2.5));
        bx = (int)r_floor_mpm(gx - R(0.5));
        by = (int)r_floor_mpm(gy - R(0.5));
        bz = (int)r_floor_mpm(gz - R(0.5));
        bx = (bx < 0) ? 0 : ((bx > nx - 3) ? (nx - 3) : bx);
        by = (by < 0) ? 0 : ((by > ny - 3) ? (ny - 3) : by);
        bz = (bz < 0) ? 0 : ((bz > nz - 3) ? (nz - 3) : bz);
        fx = gx - (real_t)bx; fy = gy - (real_t)by; fz = gz - (real_t)bz;
        wx[0] = R(0.5) * (R(1.5) - fx) * (R(1.5) - fx); wx[1] = R(0.75) - (fx - R(1.0)) * (fx - R(1.0)); wx[2] = R(0.5) * (fx - R(0.5)) * (fx - R(0.5));
        wy[0] = R(0.5) * (R(1.5) - fy) * (R(1.5) - fy); wy[1] = R(0.75) - (fy - R(1.0)) * (fy - R(1.0)); wy[2] = R(0.5) * (fy - R(0.5)) * (fy - R(0.5));
        wz[0] = R(0.5) * (R(1.5) - fz) * (R(1.5) - fz); wz[1] = R(0.75) - (fz - R(1.0)) * (fz - R(1.0)); wz[2] = R(0.5) * (fz - R(0.5)) * (fz - R(0.5));

        real_t new_v[3] = {R(0.0), R(0.0), R(0.0)};
        real_t new_C[9] = {R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)};
        real_t inv_dp = R(4.0) * inv_dx * inv_dx;

        #pragma unroll
        for (int di = 0; di < 3; ++di) {
            real_t dpx = ((real_t)di - fx) * dx;
            int ix = bx + di;
            #pragma unroll
            for (int dj = 0; dj < 3; ++dj) {
                real_t dpy = ((real_t)dj - fy) * dx;
                int iy = by + dj;
                real_t wxy = wx[di] * wy[dj];
                #pragma unroll
                for (int dk = 0; dk < 3; ++dk) {
                    real_t dpz = ((real_t)dk - fz) * dx;
                    real_t w = wxy * wz[dk];
                    int iz = bz + dk;
                    int64_t cell_idx = gbase + ((int64_t)ix * ny + iy) * nz + iz;
#if !FG_USE_FP64
                    float4 gv4 = reinterpret_cast<const float4*>(grid_mv_src)[cell_idx];
                    real_t gv0 = gv4.x, gv1 = gv4.y, gv2 = gv4.z;
#else
                    int64_t g4 = cell_idx * 4;
                    real_t gv0 = grid_mv_src[g4 + 0], gv1 = grid_mv_src[g4 + 1], gv2 = grid_mv_src[g4 + 2];
#endif
                    new_v[0] += w * gv0; new_v[1] += w * gv1; new_v[2] += w * gv2;
                    real_t wc = w * inv_dp;
                    new_C[0] += wc * gv0 * dpx; new_C[1] += wc * gv0 * dpy; new_C[2] += wc * gv0 * dpz;
                    new_C[3] += wc * gv1 * dpx; new_C[4] += wc * gv1 * dpy; new_C[5] += wc * gv1 * dpz;
                    new_C[6] += wc * gv2 * dpx; new_C[7] += wc * gv2 * dpy; new_C[8] += wc * gv2 * dpz;
                }
            }
        }

        real_t min_x = ox + R(1.55) * dx, max_x = ox + ((real_t)nx - R(2.55)) * dx;
        real_t min_y = oy + R(1.55) * dx, max_y = oy + ((real_t)ny - R(2.55)) * dx;
        real_t min_z = oz + R(1.55) * dx, max_z = oz + ((real_t)nz - R(2.55)) * dx;
        real_t nx_p = r_clamp(px + dt_sub * new_v[0], min_x, max_x);
        real_t ny_p = r_clamp(py + dt_sub * new_v[1], min_y, max_y);
        real_t nz_p = r_clamp(pz + dt_sub * new_v[2], min_z, max_z);
        x[off3 + 0] = nx_p; x[off3 + 1] = ny_p; x[off3 + 2] = nz_p;

        real_t* Fp = F + off9;
        real_t F_tr[9];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                real_t a0 = ((r == 0) ? R(1.0) : R(0.0)) + dt_sub * new_C[r * 3 + 0];
                real_t a1 = ((r == 1) ? R(1.0) : R(0.0)) + dt_sub * new_C[r * 3 + 1];
                real_t a2 = ((r == 2) ? R(1.0) : R(0.0)) + dt_sub * new_C[r * 3 + 2];
                F_tr[r * 3 + c] = a0 * Fp[0 * 3 + c] + a1 * Fp[1 * 3 + c] + a2 * Fp[2 * 3 + c];
            }
        }
        real_t F_new[9], tau[9], vc_new = R(0.0);
        drucker_prager_step(F_tr, mu, lam, alpha_dp, cohesion_c, vc[idx], &vc_new, F_new, tau, diag_counters);
        vc[idx] = vc_new;
        #pragma unroll
        for (int k = 0; k < 9; ++k) Fp[k] = F_new[k];

        real_t stress_coeff = -dt_sub * inv_dp * p_vol0;
        #pragma unroll
        for (int k = 0; k < 9; ++k) A[k] = stress_coeff * tau[k] + p_mass * new_C[k];

        gx = r_clamp((nx_p - ox) * inv_dx, R(1.5), (real_t)nx - R(2.5));
        gy = r_clamp((ny_p - oy) * inv_dx, R(1.5), (real_t)ny - R(2.5));
        gz = r_clamp((nz_p - oz) * inv_dx, R(1.5), (real_t)nz - R(2.5));
        bx = (int)r_floor_mpm(gx - R(0.5));
        by = (int)r_floor_mpm(gy - R(0.5));
        bz = (int)r_floor_mpm(gz - R(0.5));
        bx = (bx < 0) ? 0 : ((bx > nx - 3) ? (nx - 3) : bx);
        by = (by < 0) ? 0 : ((by > ny - 3) ? (ny - 3) : by);
        bz = (bz < 0) ? 0 : ((bz > nz - 3) ? (nz - 3) : bz);
        fx = gx - (real_t)bx; fy = gy - (real_t)by; fz = gz - (real_t)bz;
        wx[0] = R(0.5) * (R(1.5) - fx) * (R(1.5) - fx); wx[1] = R(0.75) - (fx - R(1.0)) * (fx - R(1.0)); wx[2] = R(0.5) * (fx - R(0.5)) * (fx - R(0.5));
        wy[0] = R(0.5) * (R(1.5) - fy) * (R(1.5) - fy); wy[1] = R(0.75) - (fy - R(1.0)) * (fy - R(1.0)); wy[2] = R(0.5) * (fy - R(0.5)) * (fy - R(0.5));
        wz[0] = R(0.5) * (R(1.5) - fz) * (R(1.5) - fz); wz[1] = R(0.75) - (fz - R(1.0)) * (fz - R(1.0)); wz[2] = R(0.5) * (fz - R(0.5)) * (fz - R(0.5));
        mvx = p_mass * new_v[0]; mvy = p_mass * new_v[1]; mvz = p_mass * new_v[2];
    }

    mpm_scatter_sparse_block(
        active, threadIdx.x, e, G, ny, nz, bx, by, bz,
        fx, fy, fz, dx, wx, wy, wz, p_mass, mvx, mvy, mvz, A,
        grid_mv_dst, active_cells_dst, active_count_dst
    );
}

extern "C" __global__ void mpm_grid_update_and_clear_prev_kernel(
    int B, int nx, int ny, int nz,
    real_t ox, real_t oy, real_t oz, real_t dx,
    real_t dt_sub, real_t dt_wrench, real_t p_mass,
    real_t gx, real_t gy, real_t gz,
    real_t grid_damp, real_t sdf_mu, real_t sdf_margin,
    int enable_domain_walls,
    int N_b, int N_c, int N_box,
    real_t body_mu, real_t body_rest, real_t body_k, real_t body_c,
    const real_t* __restrict__ sdf_buf,
    const real_t* __restrict__ body_x,
    const real_t* __restrict__ body_v,
    const real_t* __restrict__ body_r,
    const real_t* __restrict__ body_m,
    const real_t* __restrict__ cap_a,
    const real_t* __restrict__ cap_b,
    const real_t* __restrict__ cap_r,
    const int* __restrict__ cap_owner,
    const real_t* __restrict__ box_p,
    const real_t* __restrict__ box_q,
    const real_t* __restrict__ box_h,
    const int* __restrict__ box_owner,
    int has_box_aniso,
    const real_t* __restrict__ box_aniso_mu,
    real_t* __restrict__ grid_mv_prev,
    const int* __restrict__ active_cells_prev,
    const int* __restrict__ active_count_prev,
    real_t* __restrict__ grid_mv_dst,
    const int* __restrict__ active_cells_dst,
    const int* __restrict__ active_count_dst,
    real_t* __restrict__ body_wrench
) {
    int e = blockIdx.y;
    if (e >= B) return;
    int64_t G = (int64_t)nx * ny * nz;
    int64_t gbase = (int64_t)e * G;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    // 1. Sparse clear previous grid buffer (active_count_prev itself is zeroed afterwards via memset graph node)
    if (grid_mv_prev != nullptr && active_cells_prev != nullptr && active_count_prev != nullptr) {
        int64_t c_prev = active_count_prev[e];
        if (c_prev > G) c_prev = G;
        for (int64_t t = tid; t < c_prev; t += stride) {
            int64_t cell_idx = gbase + (uint32_t)active_cells_prev[gbase + t];
#if !FG_USE_FP64
            reinterpret_cast<float4*>(grid_mv_prev)[cell_idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#else
            int64_t o4 = cell_idx * 4;
            grid_mv_prev[o4 + 0] = R(0.0); grid_mv_prev[o4 + 1] = R(0.0);
            grid_mv_prev[o4 + 2] = R(0.0); grid_mv_prev[o4 + 3] = R(0.0);
#endif
        }
    }

    // 2. Sparse grid update on active destination cells only
    if (grid_mv_dst == nullptr || active_cells_dst == nullptr || active_count_dst == nullptr) return;
    int64_t c_dst = active_count_dst[e];
    if (c_dst > G) c_dst = G;

#if FG_USE_FP64
    real_t m_thresh = r_max(R(1e-24), R(1e-14) * p_mass);
#else
    real_t m_thresh = r_max(R(1e-10), R(1e-5) * p_mass);
#endif
    real_t damp = R(1.0) / (R(1.0) + grid_damp * dt_sub);
    real_t v_cfl = R(0.45) * dx / r_max(dt_sub, R(1e-9));
    real_t inv_dt_w = R(1.0) / r_max(dt_wrench, R(1e-12));
    real_t r_node = R(0.5) * dx;
    bool has_bodies = (N_b > 0 || N_c > 0 || N_box > 0);

    for (int64_t t = tid; t < c_dst; t += stride) {
        int64_t g = (int64_t)(uint32_t)active_cells_dst[gbase + t];
        int64_t cell_idx = gbase + g;
        int64_t off4 = cell_idx * 4;
        real_t m = grid_mv_dst[off4 + 3];
        if (m <= m_thresh) {
#if !FG_USE_FP64
            reinterpret_cast<float4*>(grid_mv_dst)[cell_idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#else
            grid_mv_dst[off4 + 0] = R(0.0); grid_mv_dst[off4 + 1] = R(0.0);
            grid_mv_dst[off4 + 2] = R(0.0); grid_mv_dst[off4 + 3] = R(0.0);
#endif
            continue;
        }
        int iz = g % nz;
        int tmp = g / nz;
        int iy = tmp % ny;
        int ix = tmp / ny;

        real_t inv_m = R(1.0) / m;
        real_t vg[3] = {
            (grid_mv_dst[off4 + 0] * inv_m + dt_sub * gx) * damp,
            (grid_mv_dst[off4 + 1] * inv_m + dt_sub * gy) * damp,
            (grid_mv_dst[off4 + 2] * inv_m + dt_sub * gz) * damp,
        };
        real_t v2 = vg[0] * vg[0] + vg[1] * vg[1] + vg[2] * vg[2];
        if (v2 > v_cfl * v_cfl) {
            real_t sc = v_cfl / r_sqrt(v2);
            vg[0] *= sc; vg[1] *= sc; vg[2] *= sc;
        }
        real_t xg[3] = {ox + (real_t)ix * dx, oy + (real_t)iy * dx, oz + (real_t)iz * dx};

        if (has_bodies) {
            for (int b = 0; b < N_b; ++b) {
                int b_idx = e * N_b + b;
                real_t rb = body_r[b_idx];
                if (rb <= R(0.0)) continue;
                const real_t* bx = body_x + b_idx * 3;
                const real_t* bv = body_v + b_idx * 6;
                real_t mb = body_m[b_idx];
                real_t J[3], r_lev[3];
                if (eval_rigid_contact_impulse(xg, vg, m, r_node, bx, bv, bv + 3, bx, rb, mb, dt_sub, body_mu, body_rest, body_k, body_c, J, r_lev)) {
                    real_t vn0 = vg[0] + J[0] * inv_m, vn1 = vg[1] + J[1] * inv_m, vn2 = vg[2] + J[2] * inv_m;
                    real_t vn2_mag = vn0 * vn0 + vn1 * vn1 + vn2 * vn2;
                    if (vn2_mag > v_cfl * v_cfl) {
                        real_t sc = v_cfl / r_sqrt(vn2_mag);
                        vn0 *= sc; vn1 *= sc; vn2 *= sc;
                        J[0] = (vn0 - vg[0]) * m; J[1] = (vn1 - vg[1]) * m; J[2] = (vn2 - vg[2]) * m;
                    }
                    vg[0] = vn0; vg[1] = vn1; vg[2] = vn2;
                    real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                    real_t rl[3] = {xg[0] - bx[0], xg[1] - bx[1], xg[2] - bx[2]};
                    real_t tau[3]; cross3(rl, neg_F, tau);
                    real_t* wdst = body_wrench + b_idx * 6;
                    atomic_add_real(wdst + 0, neg_F[0]); atomic_add_real(wdst + 1, neg_F[1]); atomic_add_real(wdst + 2, neg_F[2]);
                    atomic_add_real(wdst + 3, tau[0]); atomic_add_real(wdst + 4, tau[1]); atomic_add_real(wdst + 5, tau[2]);
                }
            }
            for (int c = 0; c < N_c; ++c) {
                int owner = cap_owner[c];
                if (owner < 0 || owner >= N_b) continue;
                real_t rc = cap_r[c];
                if (rc <= R(0.0)) continue;
                int c_idx = e * N_c + c;
                const real_t* ca = cap_a + c_idx * 3; const real_t* cb = cap_b + c_idx * 3;
                real_t ab[3] = {cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]};
                real_t ap[3] = {xg[0] - ca[0], xg[1] - ca[1], xg[2] - ca[2]};
                real_t ab2 = dot3(ab, ab);
                real_t u = (ab2 > EPS_SAFE) ? r_clamp(dot3(ap, ab) / ab2, R(0.0), R(1.0)) : R(0.0);
                real_t closest[3] = {ca[0] + u * ab[0], ca[1] + u * ab[1], ca[2] + u * ab[2]};
                int b_idx = e * N_b + owner;
                const real_t* bx = body_x + b_idx * 3; const real_t* bv = body_v + b_idx * 6;
                real_t mb = body_m[b_idx];
                real_t J[3], r_lev[3];
                if (eval_rigid_contact_impulse(xg, vg, m, r_node, bx, bv, bv + 3, closest, rc, mb, dt_sub, body_mu, body_rest, body_k, body_c, J, r_lev)) {
                    real_t vn0 = vg[0] + J[0] * inv_m, vn1 = vg[1] + J[1] * inv_m, vn2 = vg[2] + J[2] * inv_m;
                    real_t vn2_mag = vn0 * vn0 + vn1 * vn1 + vn2 * vn2;
                    if (vn2_mag > v_cfl * v_cfl) {
                        real_t sc = v_cfl / r_sqrt(vn2_mag);
                        vn0 *= sc; vn1 *= sc; vn2 *= sc;
                        J[0] = (vn0 - vg[0]) * m; J[1] = (vn1 - vg[1]) * m; J[2] = (vn2 - vg[2]) * m;
                    }
                    vg[0] = vn0; vg[1] = vn1; vg[2] = vn2;
                    real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                    real_t rl[3] = {xg[0] - bx[0], xg[1] - bx[1], xg[2] - bx[2]};
                    real_t tau[3]; cross3(rl, neg_F, tau);
                    real_t* wdst = body_wrench + b_idx * 6;
                    atomic_add_real(wdst + 0, neg_F[0]); atomic_add_real(wdst + 1, neg_F[1]); atomic_add_real(wdst + 2, neg_F[2]);
                    atomic_add_real(wdst + 3, tau[0]); atomic_add_real(wdst + 4, tau[1]); atomic_add_real(wdst + 5, tau[2]);
                }
            }
            for (int k = 0; k < N_box; ++k) {
                int owner = box_owner[k];
                if (owner < 0 || owner >= N_b) continue;
                const real_t* bh = box_h + k * 3;
                bool is_tall_wheel = (bh[2] >= bh[0]);
                if (has_box_aniso && is_tall_wheel) continue;
                if (has_box_aniso && m < R(1.5) * p_mass) continue;
                int k_idx = e * N_box + k;
                real_t r_box_eff = has_box_aniso ? R(0.0) : r_node;
                int b_idx = e * N_b + owner;
                const real_t* bx = body_x + b_idx * 3; const real_t* bv = body_v + b_idx * 6;
                real_t mb = body_m[b_idx];
                real_t J[3], r_lev[3], push[3];
                const real_t* aniso_ptr = has_box_aniso ? (box_aniso_mu + k_idx * 3) : nullptr;
                if (eval_rigid_obb_aniso_contact_impulse(xg, vg, m, r_box_eff, bx, bv, bv + 3, box_p + k_idx * 3, box_q + k_idx * 4, bh, mb, dt_sub, body_mu, has_box_aniso, aniso_ptr, body_rest, body_k, body_c, J, r_lev, push)) {
                    real_t vn0 = vg[0] + J[0] * inv_m, vn1 = vg[1] + J[1] * inv_m, vn2 = vg[2] + J[2] * inv_m;
                    real_t vn2_mag = vn0 * vn0 + vn1 * vn1 + vn2 * vn2;
                    if (vn2_mag > v_cfl * v_cfl) {
                        real_t sc = v_cfl / r_sqrt(vn2_mag);
                        vn0 *= sc; vn1 *= sc; vn2 *= sc;
                        J[0] = (vn0 - vg[0]) * m; J[1] = (vn1 - vg[1]) * m; J[2] = (vn2 - vg[2]) * m;
                    }
                    vg[0] = vn0; vg[1] = vn1; vg[2] = vn2;
                    real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                    real_t rl[3] = {xg[0] - bx[0], xg[1] - bx[1], xg[2] - bx[2]};
                    real_t tau[3]; cross3(rl, neg_F, tau);
                    real_t* wdst = body_wrench + b_idx * 6;
                    atomic_add_real(wdst + 0, neg_F[0]); atomic_add_real(wdst + 1, neg_F[1]); atomic_add_real(wdst + 2, neg_F[2]);
                    atomic_add_real(wdst + 3, tau[0]); atomic_add_real(wdst + 4, tau[1]); atomic_add_real(wdst + 5, tau[2]);
                }
            }
        }

        SdfHit hit = sdf_world_query(xg[0], xg[1], xg[2], sdf_buf);
        if (hit.phi <= sdf_margin) {
            real_t n[3] = {hit.normal[0], hit.normal[1], hit.normal[2]};
            real_t vn = dot3(vg, n);
            if (vn < R(0.0)) {
                real_t vt[3] = {vg[0] - vn * n[0], vg[1] - vn * n[1], vg[2] - vn * n[2]};
                real_t vt_mag = norm3(vt);
                if (vt_mag <= -sdf_mu * vn) {
                    vg[0] = R(0.0); vg[1] = R(0.0); vg[2] = R(0.0);
                } else {
                    real_t s = R(1.0) + sdf_mu * vn / r_max(vt_mag, EPS_SAFE);
                    vg[0] = vt[0] * s; vg[1] = vt[1] * s; vg[2] = vt[2] * s;
                }
            }
        }
        if (enable_domain_walls) {
            const int pad = 2;
            if (ix < pad && vg[0] < R(0.0)) vg[0] = R(0.0);
            if (ix > nx - 1 - pad && vg[0] > R(0.0)) vg[0] = R(0.0);
            if (iy < pad && vg[1] < R(0.0)) vg[1] = R(0.0);
            if (iy > ny - 1 - pad && vg[1] > R(0.0)) vg[1] = R(0.0);
            if (iz < pad && vg[2] < R(0.0)) vg[2] = R(0.0);
            if (iz > nz - 1 - pad && vg[2] > R(0.0)) vg[2] = R(0.0);
        }
#if !FG_USE_FP64
        reinterpret_cast<float4*>(grid_mv_dst)[cell_idx] = make_float4(vg[0], vg[1], vg[2], 0.0f);
#else
        grid_mv_dst[off4 + 0] = vg[0]; grid_mv_dst[off4 + 1] = vg[1];
        grid_mv_dst[off4 + 2] = vg[2]; grid_mv_dst[off4 + 3] = R(0.0);
#endif
    }
}

extern "C" __global__ void mpm_g2p_sparse_kernel(
    int B, int N,
    int nx, int ny, int nz,
    real_t ox, real_t oy, real_t oz,
    real_t dx, real_t inv_dx, real_t dt_sub,
    const real_t* __restrict__ grid_mv_src,
    real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ C
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)B * N) return;
    int64_t e = idx / N;
    int64_t off3 = idx * 3;
    int64_t off9 = idx * 9;

    real_t px = x[off3 + 0], py = x[off3 + 1], pz = x[off3 + 2];
    real_t gx = r_clamp((px - ox) * inv_dx, R(1.5), (real_t)nx - R(2.5));
    real_t gy = r_clamp((py - oy) * inv_dx, R(1.5), (real_t)ny - R(2.5));
    real_t gz = r_clamp((pz - oz) * inv_dx, R(1.5), (real_t)nz - R(2.5));
    int bx = (int)r_floor_mpm(gx - R(0.5));
    int by = (int)r_floor_mpm(gy - R(0.5));
    int bz = (int)r_floor_mpm(gz - R(0.5));
    bx = (bx < 0) ? 0 : ((bx > nx - 3) ? (nx - 3) : bx);
    by = (by < 0) ? 0 : ((by > ny - 3) ? (ny - 3) : by);
    bz = (bz < 0) ? 0 : ((bz > nz - 3) ? (nz - 3) : bz);

    real_t fx = gx - (real_t)bx, fy = gy - (real_t)by, fz = gz - (real_t)bz;
    real_t wx[3] = {R(0.5) * (R(1.5) - fx) * (R(1.5) - fx), R(0.75) - (fx - R(1.0)) * (fx - R(1.0)), R(0.5) * (fx - R(0.5)) * (fx - R(0.5))};
    real_t wy[3] = {R(0.5) * (R(1.5) - fy) * (R(1.5) - fy), R(0.75) - (fy - R(1.0)) * (fy - R(1.0)), R(0.5) * (fy - R(0.5)) * (fy - R(0.5))};
    real_t wz[3] = {R(0.5) * (R(1.5) - fz) * (R(1.5) - fz), R(0.75) - (fz - R(1.0)) * (fz - R(1.0)), R(0.5) * (fz - R(0.5)) * (fz - R(0.5))};

    int64_t G = (int64_t)nx * ny * nz;
    int64_t gbase = e * G;
    real_t new_v[3] = {R(0.0), R(0.0), R(0.0)};
    real_t new_C[9] = {R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0), R(0.0)};
    real_t inv_dp = R(4.0) * inv_dx * inv_dx;

    #pragma unroll
    for (int di = 0; di < 3; ++di) {
        real_t dpx = ((real_t)di - fx) * dx;
        int ix = bx + di;
        #pragma unroll
        for (int dj = 0; dj < 3; ++dj) {
            real_t dpy = ((real_t)dj - fy) * dx;
            int iy = by + dj;
            real_t wxy = wx[di] * wy[dj];
            #pragma unroll
            for (int dk = 0; dk < 3; ++dk) {
                real_t dpz = ((real_t)dk - fz) * dx;
                real_t w = wxy * wz[dk];
                int iz = bz + dk;
                int64_t cell_idx = gbase + ((int64_t)ix * ny + iy) * nz + iz;
#if !FG_USE_FP64
                float4 gv4 = reinterpret_cast<const float4*>(grid_mv_src)[cell_idx];
                real_t gv0 = gv4.x, gv1 = gv4.y, gv2 = gv4.z;
#else
                int64_t g4 = cell_idx * 4;
                real_t gv0 = grid_mv_src[g4 + 0], gv1 = grid_mv_src[g4 + 1], gv2 = grid_mv_src[g4 + 2];
#endif
                new_v[0] += w * gv0; new_v[1] += w * gv1; new_v[2] += w * gv2;
                real_t wc = w * inv_dp;
                new_C[0] += wc * gv0 * dpx; new_C[1] += wc * gv0 * dpy; new_C[2] += wc * gv0 * dpz;
                new_C[3] += wc * gv1 * dpx; new_C[4] += wc * gv1 * dpy; new_C[5] += wc * gv1 * dpz;
                new_C[6] += wc * gv2 * dpx; new_C[7] += wc * gv2 * dpy; new_C[8] += wc * gv2 * dpz;
            }
        }
    }

    real_t min_x = ox + R(1.55) * dx, max_x = ox + ((real_t)nx - R(2.55)) * dx;
    real_t min_y = oy + R(1.55) * dx, max_y = oy + ((real_t)ny - R(2.55)) * dx;
    real_t min_z = oz + R(1.55) * dx, max_z = oz + ((real_t)nz - R(2.55)) * dx;
    x[off3 + 0] = r_clamp(px + dt_sub * new_v[0], min_x, max_x);
    x[off3 + 1] = r_clamp(py + dt_sub * new_v[1], min_y, max_y);
    x[off3 + 2] = r_clamp(pz + dt_sub * new_v[2], min_z, max_z);
    v[off3 + 0] = new_v[0]; v[off3 + 1] = new_v[1]; v[off3 + 2] = new_v[2];
    #pragma unroll
    for (int k = 0; k < 9; ++k) C[off9 + k] = new_C[k];
}

// Continuous Lagrangian particle-OBB anisotropic coupling for tall CAD wheels (hz >= hx).
// Split out of mpm_g2p_kernel to keep zero register spilling in G2P and use shared-memory wheel bounds.
extern "C" __global__ void mpm_tall_wheel_contact_kernel(
    int B, int N,
    int nx, int ny, int nz,
    real_t ox, real_t oy, real_t oz,
    real_t dx, real_t dt_sub,
    real_t dt_wrench, real_t p_mass,
    int N_b, int N_box,
    real_t body_mu, real_t body_rest, real_t body_k, real_t body_c,
    const real_t* __restrict__ body_x,
    const real_t* __restrict__ body_v,
    const real_t* __restrict__ body_m,
    const real_t* __restrict__ box_p,
    const real_t* __restrict__ box_q,
    const real_t* __restrict__ box_h,
    const int* __restrict__ box_owner,
    const real_t* __restrict__ box_aniso_mu,
    const real_t* __restrict__ box_aabb,
    real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ body_wrench,
    int* __restrict__ diag_counters
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)B * N) return;
    int e = (int)(idx / N);
    int64_t off3 = idx * 3;

    real_t nx_p = x[off3 + 0], ny_p = x[off3 + 1], nz_p = x[off3 + 2];
    if (box_aabb != nullptr) {
        const real_t* ab = box_aabb + e * 6;
        if (nx_p < ab[0] || nx_p > ab[3] ||
            ny_p < ab[1] || ny_p > ab[4] ||
            nz_p < ab[2] || nz_p > ab[5]) {
            return;
        }
    }

    real_t new_v[3] = {v[off3 + 0], v[off3 + 1], v[off3 + 2]};
    real_t min_x = ox + R(1.55) * dx, max_x = ox + ((real_t)nx - R(2.55)) * dx;
    real_t min_y = oy + R(1.55) * dx, max_y = oy + ((real_t)ny - R(2.55)) * dx;
    real_t min_z = oz + R(1.55) * dx, max_z = oz + ((real_t)nz - R(2.55)) * dx;
    real_t inv_pm = R(1.0) / r_max(p_mass, EPS_SAFE);
    real_t inv_dt_w = R(1.0) / r_max(dt_wrench, R(1e-12));
    real_t v_cfl = R(0.45) * dx / r_max(dt_sub, R(1e-9));
    real_t r_p_tire = R(0.24) * dx;
    bool touched = false;

    for (int k = 0; k < N_box; ++k) {
        const real_t* bh = box_h + k * 3;
        if (bh[2] < bh[0]) continue; // Tall CAD wheels only
        int k_idx = e * N_box + k;
        const real_t* bp = box_p + k_idx * 3;
        real_t dpx = nx_p - bp[0], dpy = ny_p - bp[1], dpz = nz_p - bp[2];
        real_t r_bound = bh[0] + bh[1] + bh[2] + R(0.024) + r_p_tire;
        if (dpx * dpx + dpy * dpy + dpz * dpz >= r_bound * r_bound) continue;

        int owner = (box_owner != nullptr) ? box_owner[k] : -1;
        bool has_owner = (owner >= 0 && owner < N_b && body_x != nullptr && body_v != nullptr && body_m != nullptr);

        // 1. Continuous anisotropic Coulomb ratchet & bearing impulse at particle position
        bool did_step1 = false;
        if (has_owner) {
            int b_idx = e * N_b + owner;
            const real_t* bx_b = body_x + b_idx * 3;
            const real_t* bv_b = body_v + b_idx * 6;
            real_t mb = body_m[b_idx];
            real_t x_cur[3] = {nx_p, ny_p, nz_p};
            real_t J[3], r_lev[3], push[3];
            const real_t* aniso_ptr = (box_aniso_mu != nullptr) ? (box_aniso_mu + k_idx * 3) : nullptr;
            if (eval_rigid_obb_aniso_contact_impulse(
                    x_cur, new_v, p_mass, r_p_tire,
                    bx_b, bv_b, bv_b + 3,
                    bp, box_q + k_idx * 4, bh, mb,
                    dt_sub, body_mu, 1, aniso_ptr,
                    body_rest, body_k, body_c, J, r_lev, push)) {
                did_step1 = true;
                real_t vn0 = new_v[0] + J[0] * inv_pm;
                real_t vn1 = new_v[1] + J[1] * inv_pm;
                real_t vn2 = new_v[2] + J[2] * inv_pm;
                real_t vn2_mag = vn0 * vn0 + vn1 * vn1 + vn2 * vn2;
                if (vn2_mag > v_cfl * v_cfl) {
                    real_t sc = v_cfl / r_sqrt(vn2_mag);
                    vn0 *= sc; vn1 *= sc; vn2 *= sc;
                    J[0] = (vn0 - new_v[0]) * p_mass;
                    J[1] = (vn1 - new_v[1]) * p_mass;
                    J[2] = (vn2 - new_v[2]) * p_mass;
                }
                new_v[0] = vn0; new_v[1] = vn1; new_v[2] = vn2;
                touched = true;
                atomic_inc_counter(diag_counters, 5);
                if (body_wrench != nullptr) {
                    real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                    real_t r_p_lev[3] = {x_cur[0] - bx_b[0], x_cur[1] - bx_b[1], x_cur[2] - bx_b[2]};
                    real_t tau[3];
                    cross3(r_p_lev, neg_F, tau);
                    real_t* wdst = body_wrench + b_idx * 6;
                    atomic_add_real(wdst + 0, neg_F[0]);
                    atomic_add_real(wdst + 1, neg_F[1]);
                    atomic_add_real(wdst + 2, neg_F[2]);
                    atomic_add_real(wdst + 3, tau[0]);
                    atomic_add_real(wdst + 4, tau[1]);
                    atomic_add_real(wdst + 5, tau[2]);
                }
            }
        }

        // 2. Strict CAD tire exterior exclusion guard (prevents grains clipping inside narrow 19 mm tire)
        real_t qn[4], R_m[9];
        unit4(box_q + k_idx * 4, qn);
        qto_mat(qn, R_m);
        real_t pl[3] = {
            R_m[0] * dpx + R_m[3] * dpy + R_m[6] * dpz,
            R_m[1] * dpx + R_m[4] * dpy + R_m[7] * dpz,
            R_m[2] * dpx + R_m[5] * dpy + R_m[8] * dpz
        };
        if (r_abs(pl[0]) < bh[0] && r_abs(pl[1]) < bh[1] && pl[2] > -bh[2] && pl[2] < bh[2] + R(0.022)) {
            bool inside_shape = true;
            real_t nl[3] = {R(0.0), R(0.0), R(0.0)};
            const bool is_sphere = (bh[0] > R(0.0))
                && (r_abs(bh[0] - bh[1]) <= R(1e-6) * r_max(bh[0], R(1.0)))
                && (r_abs(bh[0] - bh[2]) <= R(1e-6) * r_max(bh[0], R(1.0)));
            if (is_sphere) {
                real_t R_sph = bh[0];
                if (pl[2] > R(0.0)) {
                    real_t rho2 = pl[0] * pl[0] + pl[1] * pl[1];
                    if (rho2 >= R_sph * R_sph) {
                        inside_shape = false;
                    } else {
                        real_t rho = r_sqrt(rho2);
                        real_t inv_r = (rho > EPS_SAFE) ? (R(1.0) / rho) : R(0.0);
                        nl[0] = (rho > EPS_SAFE) ? (pl[0] * inv_r) : R(1.0);
                        nl[1] = (rho > EPS_SAFE) ? (pl[1] * inv_r) : R(0.0);
                        nl[2] = R(0.0);
                        pl[0] = (R_sph + R(1e-4)) * nl[0];
                        pl[1] = (R_sph + R(1e-4)) * nl[1];
                    }
                } else {
                    real_t rho2 = pl[0] * pl[0] + pl[1] * pl[1] + pl[2] * pl[2];
                    if (rho2 >= R_sph * R_sph) {
                        inside_shape = false;
                    } else {
                        real_t rho = r_sqrt(rho2);
                        real_t inv_r = (rho > EPS_SAFE) ? (R(1.0) / rho) : R(0.0);
                        nl[0] = (rho > EPS_SAFE) ? (pl[0] * inv_r) : R(0.0);
                        nl[1] = (rho > EPS_SAFE) ? (pl[1] * inv_r) : R(0.0);
                        nl[2] = (rho > EPS_SAFE) ? (pl[2] * inv_r) : R(-1.0);
                        pl[0] = (R_sph + R(1e-4)) * nl[0];
                        pl[1] = (R_sph + R(1e-4)) * nl[1];
                        pl[2] = (R_sph + R(1e-4)) * nl[2];
                    }
                }
            } else {
                real_t R_arc = bh[0];
                real_t z_ax = -bh[2] + R_arc;
                real_t cx_s = R(0.0);
                real_t dx_c = pl[0];
                real_t dz_c = (pl[2] > z_ax) ? R(0.0) : (pl[2] - z_ax);
                real_t rho = r_sqrt(dx_c * dx_c + dz_c * dz_c);
                if (rho >= R_arc) {
                    inside_shape = false;
                } else {
                    real_t d_tread = R_arc - rho;
                    real_t py_d = bh[1] - r_abs(pl[1]);
                    if (d_tread <= py_d) {
                        real_t inv_r = (rho > EPS_SAFE) ? (R(1.0) / rho) : R(0.0);
                        real_t rx_u = (rho > EPS_SAFE) ? (dx_c * inv_r) : ((pl[0] >= R(0.0)) ? R(1.0) : R(-1.0));
                        real_t rz_u = (pl[2] > z_ax) ? R(0.0) : ((rho > EPS_SAFE) ? (dz_c * inv_r) : R(-1.0));
                        pl[0] = cx_s + (R_arc + R(1e-4)) * rx_u;
                        if (pl[2] <= z_ax) pl[2] = z_ax + (R_arc + R(1e-4)) * rz_u;
                        nl[0] = rx_u; nl[2] = rz_u;
                    } else {
                        real_t sgn = (pl[1] >= R(0.0)) ? R(1.0) : R(-1.0);
                        pl[1] = sgn * (bh[1] + R(1e-4));
                        nl[1] = sgn;
                    }
                }
            }
            if (inside_shape) {
                touched = true;
                atomic_inc_counter(diag_counters, 4);
                real_t x_prev[3] = {nx_p, ny_p, nz_p};
                real_t v_prev[3] = {new_v[0], new_v[1], new_v[2]};
                nx_p = r_clamp(bp[0] + R_m[0] * pl[0] + R_m[1] * pl[1] + R_m[2] * pl[2], min_x, max_x);
                ny_p = r_clamp(bp[1] + R_m[3] * pl[0] + R_m[4] * pl[1] + R_m[5] * pl[2], min_y, max_y);
                nz_p = r_clamp(bp[2] + R_m[6] * pl[0] + R_m[7] * pl[1] + R_m[8] * pl[2], min_z, max_z);
                real_t nw[3] = {
                    R_m[0] * nl[0] + R_m[1] * nl[1] + R_m[2] * nl[2],
                    R_m[3] * nl[0] + R_m[4] * nl[1] + R_m[5] * nl[2],
                    R_m[6] * nl[0] + R_m[7] * nl[1] + R_m[8] * nl[2]
                };
                real_t r_cp[3] = {R(0.0), R(0.0), R(0.0)};
                real_t v_cp[3] = {R(0.0), R(0.0), R(0.0)};
                if (has_owner) {
                    int b_idx = e * N_b + owner;
                    const real_t* bx_b = body_x + b_idx * 3;
                    const real_t* bv_b = body_v + b_idx * 6;
                    r_cp[0] = nx_p - bx_b[0];
                    r_cp[1] = ny_p - bx_b[1];
                    r_cp[2] = nz_p - bx_b[2];
                    real_t wxr[3];
                    cross3(bv_b + 3, r_cp, wxr);
                    v_cp[0] = bv_b[0] + wxr[0];
                    v_cp[1] = bv_b[1] + wxr[1];
                    v_cp[2] = bv_b[2] + wxr[2];
                }
                real_t v_rel[3] = {new_v[0] - v_cp[0], new_v[1] - v_cp[1], new_v[2] - v_cp[2]};
                real_t vn_rel = dot3(v_rel, nw);
                real_t dv[3] = {R(0.0), R(0.0), R(0.0)};
                bool apply_vel_fix = (vn_rel < R(0.0)) && !(did_step1 && body_k > R(0.0));
                if (apply_vel_fix) {
                    dv[0] = -vn_rel * nw[0];
                    dv[1] = -vn_rel * nw[1];
                    dv[2] = -vn_rel * nw[2];
                    new_v[0] += dv[0];
                    new_v[1] += dv[1];
                    new_v[2] += dv[2];
                    atomic_inc_counter(diag_counters, 5);
                }
                // Velocity-impulse reaction (gated by apply_vel_fix) and positional angular-momentum
                // reaction dL_pos = dx_push x (m * v_prev) (ALWAYS applied when particle is moved inside
                // a dynamic owner, even when vn_rel >= 0 or did_step1 handled velocity).
                if (has_owner && body_wrench != nullptr) {
                    int b_idx = e * N_b + owner;
                    real_t* wdst = body_wrench + b_idx * 6;
                    real_t dx_push[3] = {nx_p - x_prev[0], ny_p - x_prev[1], nz_p - x_prev[2]};
                    real_t p_prev[3] = {p_mass * v_prev[0], p_mass * v_prev[1], p_mass * v_prev[2]};
                    real_t dL_pos[3];
                    cross3(dx_push, p_prev, dL_pos);
                    real_t neg_T[3] = {
                        -dL_pos[0] * inv_dt_w,
                        -dL_pos[1] * inv_dt_w,
                        -dL_pos[2] * inv_dt_w
                    };
                    if (apply_vel_fix) {
                        real_t neg_F[3] = {
                            -(p_mass * dv[0]) * inv_dt_w,
                            -(p_mass * dv[1]) * inv_dt_w,
                            -(p_mass * dv[2]) * inv_dt_w
                        };
                        real_t tau_imp[3];
                        cross3(r_cp, neg_F, tau_imp);
                        neg_T[0] += tau_imp[0];
                        neg_T[1] += tau_imp[1];
                        neg_T[2] += tau_imp[2];
                        atomic_add_real(wdst + 0, neg_F[0]);
                        atomic_add_real(wdst + 1, neg_F[1]);
                        atomic_add_real(wdst + 2, neg_F[2]);
                    }
                    atomic_add_real(wdst + 3, neg_T[0]);
                    atomic_add_real(wdst + 4, neg_T[1]);
                    atomic_add_real(wdst + 5, neg_T[2]);
                }
            }
        }
    }

    if (touched) {
        x[off3 + 0] = nx_p;
        x[off3 + 1] = ny_p;
        x[off3 + 2] = nz_p;
        v[off3 + 0] = new_v[0];
        v[off3 + 1] = new_v[1];
        v[off3 + 2] = new_v[2];
    }
}

// Dual-owner virtual-work steel-strip capsule coupling (exact linear & angular conservation
// distributed to front/rear end-plates via weights wa = 1 - u, wb = u; zero phantom mass on strips).
extern "C" __global__ void mpm_strip_capsule_contact_kernel(
    int B, int N,
    real_t dx, real_t dt_sub,
    real_t dt_wrench, real_t p_mass,
    int N_b, int N_sc, real_t strip_mu,
    const real_t* __restrict__ body_x,
    const real_t* __restrict__ body_v,
    const real_t* __restrict__ body_m,
    const real_t* __restrict__ sc_a,
    const real_t* __restrict__ sc_b,
    const real_t* __restrict__ sc_r,
    const int* __restrict__ sc_oa,
    const int* __restrict__ sc_ob,
    const real_t* __restrict__ sc_u0,
    const real_t* __restrict__ sc_u1,
    const real_t* __restrict__ strip_aabb,
    const real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ body_wrench,
    int* __restrict__ diag_counters
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)B * N) return;
    int e = (int)(idx / N);
    int64_t off3 = idx * 3;

    real_t nx_p = x[off3 + 0], ny_p = x[off3 + 1], nz_p = x[off3 + 2];
    if (strip_aabb != nullptr) {
        const real_t* ab = strip_aabb + e * 6;
        if (nx_p < ab[0] || nx_p > ab[3] ||
            ny_p < ab[1] || ny_p > ab[4] ||
            nz_p < ab[2] || nz_p > ab[5]) {
            return;
        }
    }

    real_t new_v[3] = {v[off3 + 0], v[off3 + 1], v[off3 + 2]};
    real_t inv_pm = R(1.0) / r_max(p_mass, EPS_SAFE);
    real_t inv_dt_w = R(1.0) / r_max(dt_wrench, R(1e-12));
    real_t v_cfl = R(0.45) * dx / r_max(dt_sub, R(1e-9));
    real_t r_p_strip = R(0.12) * dx;
    bool touched = false;

    for (int c = 0; c < N_sc; ++c) {
        int oa = sc_oa[c];
        int ob = sc_ob[c];
        if (oa < 0 || oa >= N_b || ob < 0 || ob >= N_b) continue;
        real_t rc = sc_r[c];
        if (rc <= R(0.0)) continue;
        int c_idx = e * N_sc + c;
        const real_t* ca = sc_a + c_idx * 3;
        const real_t* cb = sc_b + c_idx * 3;
        real_t r_sum = rc + r_p_strip;
        if (nx_p < r_min(ca[0], cb[0]) - r_sum || nx_p > r_max(ca[0], cb[0]) + r_sum ||
            ny_p < r_min(ca[1], cb[1]) - r_sum || ny_p > r_max(ca[1], cb[1]) + r_sum ||
            nz_p < r_min(ca[2], cb[2]) - r_sum || nz_p > r_max(ca[2], cb[2]) + r_sum) {
            continue;
        }
        real_t ab_v[3] = {cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]};
        real_t ap_v[3] = {nx_p - ca[0], ny_p - ca[1], nz_p - ca[2]};
        real_t ab2 = dot3(ab_v, ab_v);
        real_t u_seg = (ab2 > EPS_SAFE) ? r_clamp(dot3(ap_v, ab_v) / ab2, R(0.0), R(1.0)) : R(0.0);
        real_t closest[3] = {
            ca[0] + u_seg * ab_v[0],
            ca[1] + u_seg * ab_v[1],
            ca[2] + u_seg * ab_v[2]
        };
        real_t d_v[3] = {nx_p - closest[0], ny_p - closest[1], nz_p - closest[2]};
        real_t d2 = dot3(d_v, d_v);
        if (d2 >= r_sum * r_sum) continue;

        real_t dist = r_sqrt(d2);
        real_t n[3];
        if (dist > EPS_PIVOT) {
            real_t inv_d = R(1.0) / dist;
            n[0] = d_v[0] * inv_d; n[1] = d_v[1] * inv_d; n[2] = d_v[2] * inv_d;
        } else {
            n[0] = R(0.0); n[1] = R(0.0); n[2] = R(-1.0);
        }
        real_t pen = r_min(r_sum - dist, r_sum);
        real_t u = sc_u0[c] + u_seg * (sc_u1[c] - sc_u0[c]);
        real_t wa = R(1.0) - u;
        real_t wb = u;

        int ba_idx = e * N_b + oa;
        int bb_idx = e * N_b + ob;
        const real_t* bxa = body_x + ba_idx * 3;
        const real_t* bva = body_v + ba_idx * 6;
        const real_t* bxb = body_x + bb_idx * 3;
        const real_t* bvb = body_v + bb_idx * 6;
        real_t ma = body_m[ba_idx];
        real_t mb = body_m[bb_idx];

        real_t ra_c[3] = {nx_p - bxa[0], ny_p - bxa[1], nz_p - bxa[2]};
        real_t rb_c[3] = {nx_p - bxb[0], ny_p - bxb[1], nz_p - bxb[2]};
        real_t wra[3], wrb[3];
        cross3(bva + 3, ra_c, wra);
        cross3(bvb + 3, rb_c, wrb);
        real_t v_cp[3] = {
            wa * (bva[0] + wra[0]) + wb * (bvb[0] + wrb[0]),
            wa * (bva[1] + wra[1]) + wb * (bvb[1] + wrb[1]),
            wa * (bva[2] + wra[2]) + wb * (bvb[2] + wrb[2])
        };
        real_t v_rel[3] = {new_v[0] - v_cp[0], new_v[1] - v_cp[1], new_v[2] - v_cp[2]};
        real_t vn = dot3(v_rel, n);

        real_t inv_ma = (ma > EPS_SAFE && ma < R(1e12)) ? (R(1.0) / ma) : R(0.0);
        real_t inv_mb = (mb > EPS_SAFE && mb < R(1e12)) ? (R(1.0) / mb) : R(0.0);
        real_t m_eff = R(1.0) / (inv_pm + wa * wa * inv_ma + wb * wb * inv_mb);
        real_t v_bias = r_min(R(0.12) * pen / r_max(dt_sub, R(1e-9)), R(0.45));
        real_t dv_n = v_bias - vn;
        if (dv_n > R(0.0)) {
            real_t Jn = m_eff * dv_n;
            real_t vt[3] = {v_rel[0] - vn * n[0], v_rel[1] - vn * n[1], v_rel[2] - vn * n[2]};
            real_t vt_mag = norm3(vt);
            real_t J[3] = {Jn * n[0], Jn * n[1], Jn * n[2]};
            if (vt_mag > EPS_PIVOT && strip_mu > R(0.0)) {
                real_t Jt_mag = r_min(m_eff * vt_mag, strip_mu * Jn);
                real_t sc_t = Jt_mag / vt_mag;
                J[0] -= sc_t * vt[0];
                J[1] -= sc_t * vt[1];
                J[2] -= sc_t * vt[2];
            }
            real_t vn0 = new_v[0] + J[0] * inv_pm;
            real_t vn1 = new_v[1] + J[1] * inv_pm;
            real_t vn2 = new_v[2] + J[2] * inv_pm;
            real_t vn2_mag = vn0 * vn0 + vn1 * vn1 + vn2 * vn2;
            if (vn2_mag > v_cfl * v_cfl) {
                real_t sc = v_cfl / r_sqrt(vn2_mag);
                vn0 *= sc; vn1 *= sc; vn2 *= sc;
                J[0] = (vn0 - new_v[0]) * p_mass;
                J[1] = (vn1 - new_v[1]) * p_mass;
                J[2] = (vn2 - new_v[2]) * p_mass;
            }
            new_v[0] = vn0; new_v[1] = vn1; new_v[2] = vn2;
            touched = true;
            atomic_inc_counter(diag_counters, 6);
            if (body_wrench != nullptr) {
                real_t F_neg[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                real_t Fa[3] = {wa * F_neg[0], wa * F_neg[1], wa * F_neg[2]};
                real_t Fb[3] = {wb * F_neg[0], wb * F_neg[1], wb * F_neg[2]};
                real_t ta[3], tb[3];
                cross3(ra_c, Fa, ta);
                cross3(rb_c, Fb, tb);
                real_t* wda = body_wrench + ba_idx * 6;
                real_t* wdb = body_wrench + bb_idx * 6;
                atomic_add_real(wda + 0, Fa[0]); atomic_add_real(wda + 1, Fa[1]); atomic_add_real(wda + 2, Fa[2]);
                atomic_add_real(wda + 3, ta[0]); atomic_add_real(wda + 4, ta[1]); atomic_add_real(wda + 5, ta[2]);
                atomic_add_real(wdb + 0, Fb[0]); atomic_add_real(wdb + 1, Fb[1]); atomic_add_real(wdb + 2, Fb[2]);
                atomic_add_real(wdb + 3, tb[0]); atomic_add_real(wdb + 4, tb[1]); atomic_add_real(wdb + 5, tb[2]);
            }
        }
    }

    if (touched) {
        v[off3 + 0] = new_v[0];
        v[off3 + 1] = new_v[1];
        v[off3 + 2] = new_v[2];
    }
}

extern "C" __global__ void mpm_couple_particles_kernel(
    int B, int N, int N_b, int N_c, int N_box,
    real_t dt_imp, real_t dt_wrench,
    real_t p_mass, real_t p_rad,
    real_t mu, real_t restitution,
    real_t k_user, real_t c_user,
    const real_t* __restrict__ body_x,
    const real_t* __restrict__ body_v,
    const real_t* __restrict__ body_r,
    const real_t* __restrict__ body_m,
    const real_t* __restrict__ cap_a,
    const real_t* __restrict__ cap_b,
    const real_t* __restrict__ cap_r,
    const int* __restrict__ cap_owner,
    const real_t* __restrict__ box_p,
    const real_t* __restrict__ box_q,
    const real_t* __restrict__ box_h,
    const int* __restrict__ box_owner,
    int has_box_aniso,
    const real_t* __restrict__ box_aniso_mu,
    const real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ body_wrench
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int off = idx * 3;
    real_t inv_m = R(1.0) / r_max(p_mass, EPS_SAFE);
    real_t inv_dt_w = R(1.0) / r_max(dt_wrench, R(1e-12));

    real_t px[3] = {x[off + 0], x[off + 1], x[off + 2]};
    real_t pv[3] = {v[off + 0], v[off + 1], v[off + 2]};

    for (int b = 0; b < N_b; ++b) {
        int b_idx = e * N_b + b;
        real_t rb = body_r[b_idx];
        if (rb <= R(0.0)) continue;
        const real_t* bx = body_x + b_idx * 3;
        const real_t* bv = body_v + b_idx * 6;
        real_t mb = body_m[b_idx];
        real_t J[3], r_lev[3];
        if (eval_rigid_contact_impulse(
                px, pv, p_mass, p_rad,
                bx, bv, bv + 3, bx, rb, mb,
                dt_imp, mu, restitution, k_user, c_user, J, r_lev)) {
            pv[0] += J[0] * inv_m;
            pv[1] += J[1] * inv_m;
            pv[2] += J[2] * inv_m;
            real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
            real_t tau[3];
            cross3(r_lev, neg_F, tau);
            real_t* wdst = body_wrench + b_idx * 6;
            atomic_add_real(wdst + 0, neg_F[0]);
            atomic_add_real(wdst + 1, neg_F[1]);
            atomic_add_real(wdst + 2, neg_F[2]);
            atomic_add_real(wdst + 3, tau[0]);
            atomic_add_real(wdst + 4, tau[1]);
            atomic_add_real(wdst + 5, tau[2]);
        }
    }

    for (int c = 0; c < N_c; ++c) {
        int owner = cap_owner[c];
        if (owner < 0 || owner >= N_b) continue;
        real_t rc = cap_r[c];
        if (rc <= R(0.0)) continue;
        int c_idx = e * N_c + c;
        const real_t* ca = cap_a + c_idx * 3;
        const real_t* cb = cap_b + c_idx * 3;
        real_t ab[3] = {cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]};
        real_t ap[3] = {px[0] - ca[0], px[1] - ca[1], px[2] - ca[2]};
        real_t ab2 = dot3(ab, ab);
        real_t u = (ab2 > EPS_SAFE) ? r_clamp(dot3(ap, ab) / ab2, R(0.0), R(1.0)) : R(0.0);
        real_t closest[3] = {ca[0] + u * ab[0], ca[1] + u * ab[1], ca[2] + u * ab[2]};

        int b_idx = e * N_b + owner;
        const real_t* bx = body_x + b_idx * 3;
        const real_t* bv = body_v + b_idx * 6;
        real_t mb = body_m[b_idx];
        real_t J[3], r_lev[3];
        if (eval_rigid_contact_impulse(
                px, pv, p_mass, p_rad,
                bx, bv, bv + 3, closest, rc, mb,
                dt_imp, mu, restitution, k_user, c_user, J, r_lev)) {
            pv[0] += J[0] * inv_m;
            pv[1] += J[1] * inv_m;
            pv[2] += J[2] * inv_m;
            real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
            real_t tau[3];
            cross3(r_lev, neg_F, tau);
            real_t* wdst = body_wrench + b_idx * 6;
            atomic_add_real(wdst + 0, neg_F[0]);
            atomic_add_real(wdst + 1, neg_F[1]);
            atomic_add_real(wdst + 2, neg_F[2]);
            atomic_add_real(wdst + 3, tau[0]);
            atomic_add_real(wdst + 4, tau[1]);
            atomic_add_real(wdst + 5, tau[2]);
        }
    }

    for (int k = 0; k < N_box; ++k) {
        int owner = box_owner[k];
        if (owner < 0 || owner >= N_b) continue;
        int k_idx = e * N_box + k;
        int b_idx = e * N_b + owner;
        const real_t* bx = body_x + b_idx * 3;
        const real_t* bv = body_v + b_idx * 6;
        real_t mb = body_m[b_idx];
        real_t J[3], r_lev[3], push[3];
        const real_t* aniso_ptr = has_box_aniso ? (box_aniso_mu + k_idx * 3) : nullptr;
        if (eval_rigid_obb_aniso_contact_impulse(
                px, pv, p_mass, p_rad,
                bx, bv, bv + 3,
                box_p + k_idx * 3, box_q + k_idx * 4, box_h + k * 3, mb,
                dt_imp, mu, has_box_aniso, aniso_ptr,
                restitution, k_user, c_user, J, r_lev, push)) {
            pv[0] += J[0] * inv_m;
            pv[1] += J[1] * inv_m;
            pv[2] += J[2] * inv_m;
            real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
            real_t tau[3];
            cross3(r_lev, neg_F, tau);
            real_t* wdst = body_wrench + b_idx * 6;
            atomic_add_real(wdst + 0, neg_F[0]);
            atomic_add_real(wdst + 1, neg_F[1]);
            atomic_add_real(wdst + 2, neg_F[2]);
            atomic_add_real(wdst + 3, tau[0]);
            atomic_add_real(wdst + 4, tau[1]);
            atomic_add_real(wdst + 5, tau[2]);
        }
    }

    v[off + 0] = pv[0]; v[off + 1] = pv[1]; v[off + 2] = pv[2];
}
