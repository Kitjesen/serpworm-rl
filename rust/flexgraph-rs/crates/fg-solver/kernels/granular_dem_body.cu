
// Exact overflow-free & underflow-free projection onto elliptic Coulomb cone (jx/lx)^2 + (jy/ly)^2 <= 1.
__device__ __forceinline__ void dem_project_elliptic_cone_safe(
    real_t jx_des, real_t jy_des,
    real_t lx, real_t ly,
    real_t& jx_out, real_t& jy_out
) {
    if (!r_isfinite(jx_des) || !r_isfinite(jy_des) || !r_isfinite(lx) || !r_isfinite(ly)) {
        jx_out = R(0.0); jy_out = R(0.0);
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

// Spin-consistent sphere-to-rigid contact impulse helper (includes omega_i x (-ri*n) and r_i^2/I_i).
__device__ __forceinline__ bool dem_eval_rigid_sphere_contact_impulse(
    const real_t px[3], const real_t pv[3], const real_t pw[3], real_t m_i, real_t r_i, real_t inv_I_i,
    const real_t bx[3], const real_t bv_lin[3], const real_t bv_ang[3],
    const real_t cx[3], real_t r_c, real_t m_b,
    real_t dt, real_t mu, real_t restitution, real_t k_user, real_t c_user,
    real_t J_out[3], real_t r_lever[3], real_t arm_g_out[3]
) {
    real_t diff[3] = {px[0] - cx[0], px[1] - cx[1], px[2] - cx[2]};
    real_t d2 = dot3(diff, diff);
    real_t r_sum = r_i + r_c;
    if (!r_isfinite(d2) || d2 >= r_sum * r_sum) return false;
    real_t dist = r_sqrt(d2);
    real_t n[3];
    if (dist > EPS_PIVOT) {
        real_t inv_d = R(1.0) / dist;
        n[0] = diff[0] * inv_d; n[1] = diff[1] * inv_d; n[2] = diff[2] * inv_d;
    } else {
        n[0] = R(0.0); n[1] = R(0.0); n[2] = R(1.0);
    }
    real_t pen = r_sum - dist;
    arm_g_out[0] = -r_i * n[0]; arm_g_out[1] = -r_i * n[1]; arm_g_out[2] = -r_i * n[2];
    real_t p_cp[3] = {px[0] + arm_g_out[0], px[1] + arm_g_out[1], px[2] + arm_g_out[2]};
    r_lever[0] = p_cp[0] - bx[0]; r_lever[1] = p_cp[1] - bx[1]; r_lever[2] = p_cp[2] - bx[2];

    real_t wxr_i[3], wxr_b[3];
    cross3(pw, arm_g_out, wxr_i);
    cross3(bv_ang, r_lever, wxr_b);
    real_t vp_cp[3] = {pv[0] + wxr_i[0], pv[1] + wxr_i[1], pv[2] + wxr_i[2]};
    real_t vb_cp[3] = {bv_lin[0] + wxr_b[0], bv_lin[1] + wxr_b[1], bv_lin[2] + wxr_b[2]};
    real_t vrel[3] = {vp_cp[0] - vb_cp[0], vp_cp[1] - vb_cp[1], vp_cp[2] - vb_cp[2]};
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
    real_t vt_mag = norm3(vt);
    real_t w_t = w_sum + r_i * r_i * inv_I_i;
    real_t m_eff_t = (w_t > EPS_SAFE) ? (R(1.0) / w_t) : m_eff;
    J_out[0] = Jn * n[0]; J_out[1] = Jn * n[1]; J_out[2] = Jn * n[2];
    if (vt_mag > EPS_PIVOT && mu > R(0.0)) {
        real_t jt_mag = r_min(R(0.95) * m_eff_t * vt_mag, mu * Jn);
        real_t sc_t = jt_mag / vt_mag;
        J_out[0] -= sc_t * vt[0]; J_out[1] -= sc_t * vt[1]; J_out[2] -= sc_t * vt[2];
    }
    return true;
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
    real_t vt_share = R(1.0),
    const real_t* p_omega = nullptr,
    real_t p_inv_I = R(0.0)
) {
    real_t iso_mu3[3] = {mu_iso, mu_iso, mu_iso};
    const real_t* eff_aniso = (has_aniso && aniso_mu != nullptr) ? aniso_mu : iso_mu3;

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
    // Unify particle and rigid-body contact point to p_cp = px - r_i * n so angular impulses
    // conserve total angular momentum strictly even under finite penetration.
    real_t arm_g[3] = {-r_i * n[0], -r_i * n[1], -r_i * n[2]};
    real_t p_cp[3] = {px[0] + arm_g[0], px[1] + arm_g[1], px[2] + arm_g[2]};
    r_lever[0] = p_cp[0] - bx[0];
    r_lever[1] = p_cp[1] - bx[1];
    r_lever[2] = p_cp[2] - bx[2];
    push_out[0] = pen * n[0];
    push_out[1] = pen * n[1];
    push_out[2] = pen * n[2];

    real_t vp_cp[3] = {pv[0], pv[1], pv[2]};
    if (p_omega != nullptr && r_i > R(0.0)) {
        real_t wxr_i[3];
        cross3(p_omega, arm_g, wxr_i);
        vp_cp[0] += wxr_i[0];
        vp_cp[1] += wxr_i[1];
        vp_cp[2] += wxr_i[2];
    }
    real_t wxr[3];
    cross3(bv_ang, r_lever, wxr);
    real_t vb[3] = {bv_lin[0] + wxr[0], bv_lin[1] + wxr[1], bv_lin[2] + wxr[2]};
    real_t vrel[3] = {vp_cp[0] - vb[0], vp_cp[1] - vb[1], vp_cp[2] - vb[2]};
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
    real_t mu_fwd = r_max(eff_aniso[0], R(0.0));
    real_t mu_rev = r_max(eff_aniso[1], R(0.0));
    real_t mu_lat = r_max(eff_aniso[2], R(0.0));
    real_t mu_x = x_in_tangent ? ((vt_x >= R(0.0)) ? mu_fwd : mu_rev) : mu_lat;
    real_t mu_y = mu_lat;

    // Include rotational inverse mass r_i^2 / I_i in tangential effective mass so friction is dissipative.
    real_t w_t = w_sum + r_i * r_i * p_inv_I;
    real_t m_eff_t = (w_t > EPS_SAFE) ? (R(1.0) / w_t) : m_eff;
    real_t coeff_t = R(0.95) * vt_share * m_eff_t;
    real_t jx_des = -coeff_t * vt_x;
    real_t jy_des = -coeff_t * vt_y;
    real_t lx = mu_x * Jn;
    real_t ly = mu_y * Jn;

    real_t jx = R(0.0), jy = R(0.0);
    dem_project_elliptic_cone_safe(jx_des, jy_des, lx, ly, jx, jy);

    J_out[0] = Jn * n[0] + jx * tx[0] + jy * ty[0];
    J_out[1] = Jn * n[1] + jx * tx[1] + jy * ty[1];
    J_out[2] = Jn * n[2] + jx * tx[2] + jy * ty[2];
    return true;
}

#if FG_USE_FP64
#define r_floor(x) floor(x)
#else
#define r_floor(x) floorf(x)
#endif

__device__ __forceinline__ uint32_t dem_hash(int ix, int iy, int iz, uint32_t mask) {
    uint32_t h = ((uint32_t)ix * 73856093u) ^ ((uint32_t)iy * 19349663u) ^ ((uint32_t)iz * 83492791u);
    return h & mask;
}

extern "C" __global__ void dem_clear_hash_kernel(
    int total_buckets,
    int* __restrict__ cell_head
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_buckets) return;
    cell_head[idx] = -1;
}

extern "C" __global__ void dem_insert_hash_kernel(
    int B, int N, int M_buckets,
    real_t inv_cell_size,
    const real_t* __restrict__ x,    // [B, N, 3]
    int* __restrict__ cell_head,     // [B, M_buckets]
    int* __restrict__ cell_next,     // [B, N]
    int* __restrict__ cell_coord     // [B, N, 3]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int i = idx - e * N;
    int off = idx * 3;

    int ix = (int)r_floor(x[off + 0] * inv_cell_size);
    int iy = (int)r_floor(x[off + 1] * inv_cell_size);
    int iz = (int)r_floor(x[off + 2] * inv_cell_size);
    cell_coord[off + 0] = ix;
    cell_coord[off + 1] = iy;
    cell_coord[off + 2] = iz;

    uint32_t b = dem_hash(ix, iy, iz, (uint32_t)(M_buckets - 1));
    int old = atomicExch(cell_head + e * M_buckets + (int)b, i);
    cell_next[idx] = old;
}

extern "C" __global__ void dem_forces_kernel(
    int B, int N, int M_buckets,
    real_t dt_sub,
    real_t gx, real_t gy, real_t gz,
    real_t E_star, real_t G_star, real_t beta_e,
    real_t mu_pp, real_t mu_roll,
    real_t E_star_wall, real_t mu_wall,
    int enable_sleep, real_t wake_v,
    const unsigned char* __restrict__ awake,
    unsigned char* __restrict__ wake_next,
    const real_t* __restrict__ radii,     // [N]
    const real_t* __restrict__ mass,      // [N]
    const real_t* __restrict__ x,         // [B, N, 3]
    const real_t* __restrict__ sleep_ref_x, // [B, N, 3]
    const real_t* __restrict__ v,         // [B, N, 3]
    const real_t* __restrict__ omega,     // [B, N, 3]
    const int* __restrict__ cell_head,    // [B, M_buckets]
    const int* __restrict__ cell_next,    // [B, N]
    const int* __restrict__ cell_coord,   // [B, N, 3]
    const real_t* __restrict__ sdf_buf,
    real_t* __restrict__ f_out,           // [B, N, 3]
    real_t* __restrict__ tau_out          // [B, N, 3]
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int i = idx - e * N;
    int pbase = e * N;
    int hbase = e * M_buckets;
    int off = idx * 3;

    real_t xi[3] = {x[off + 0], x[off + 1], x[off + 2]};
    real_t vi[3] = {v[off + 0], v[off + 1], v[off + 2]};
    real_t wi[3] = {omega[off + 0], omega[off + 1], omega[off + 2]};
    real_t ri = radii[i];
    real_t mi = mass[i];
    real_t Ii = R(0.4) * mi * ri * ri;

    int ix = cell_coord[off + 0];
    int iy = cell_coord[off + 1];
    int iz = cell_coord[off + 2];
    uint32_t mask = (uint32_t)(M_buckets - 1);

    // Contact-wake sleeping check: remain strictly frozen until hit by a moving grain or a local neighbor wakes and removes support
    if (enable_sleep && awake != nullptr && awake[idx] == 0) {
        real_t fn_z_up = R(0.0);
        bool wake_hit = false;
        bool nbr_support_moved = false;
        for (int dx = -1; dx <= 1; ++dx) {
            int cx = ix + dx;
            for (int dy = -1; dy <= 1; ++dy) {
                int cy = iy + dy;
                for (int dz = -1; dz <= 1; ++dz) {
                    int cz = iz + dz;
                    uint32_t b = dem_hash(cx, cy, cz, mask);
                    for (int j = cell_head[hbase + (int)b]; j != -1; j = cell_next[pbase + j]) {
                        if (j == i) continue;
                        int j_idx = pbase + j;
                        int joff = j_idx * 3;
                        if (cell_coord[joff + 0] != cx || cell_coord[joff + 1] != cy || cell_coord[joff + 2] != cz) {
                            continue;
                        }
                        if (awake[j_idx] != 0 && x[joff + 2] < xi[2]) {
                            real_t dm0 = x[joff + 0] - sleep_ref_x[joff + 0];
                            real_t dm1 = x[joff + 1] - sleep_ref_x[joff + 1];
                            real_t dm2 = x[joff + 2] - sleep_ref_x[joff + 2];
                            if (dm0 * dm0 + dm1 * dm1 + dm2 * dm2 > R(4e-6)) {
                                nbr_support_moved = true;
                            }
                        }
                        real_t d[3] = {xi[0] - x[joff + 0], xi[1] - x[joff + 1], xi[2] - x[joff + 2]};
                        real_t rj = radii[j];
                        real_t r_sum = ri + rj;
                        real_t d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                        if (d2 >= r_sum * r_sum || d2 <= EPS_PIVOT) continue;
                        real_t dist = r_sqrt(d2);
                        real_t pen = r_sum - dist;
                        real_t inv_d = R(1.0) / dist;
                        real_t nx = d[0] * inv_d, ny = d[1] * inv_d, nz = d[2] * inv_d;
                        if (nz > R(0.0)) {
                            real_t R_eff = (ri * rj) / r_sum;
                            fn_z_up += (R(4.0) / R(3.0)) * E_star * r_sqrt(R_eff * pen) * pen * nz;
                        }
                        if (awake[j_idx] != 0) {
                            real_t v_toward = v[joff + 0] * nx + v[joff + 1] * ny + v[joff + 2] * nz;
                            if (v_toward > wake_v) wake_hit = true;
                        }
                    }
                }
            }
        }
        SdfHit hit = sdf_world_query(xi[0], xi[1], xi[2], sdf_buf);
        real_t pen_w = ri - hit.phi;
        if (pen_w > R(0.0) && hit.normal[2] > R(0.0)) {
            fn_z_up += (R(4.0) / R(3.0)) * E_star_wall * r_sqrt(ri * pen_w) * pen_w * hit.normal[2];
        }
        if (wake_next != nullptr && (wake_hit || (nbr_support_moved && fn_z_up < R(0.25) * mi * r_abs(gz)))) {
            wake_next[idx] = 1;
        }
        f_out[off + 0] = R(0.0); f_out[off + 1] = R(0.0); f_out[off + 2] = R(0.0);
        tau_out[off + 0] = R(0.0); tau_out[off + 1] = R(0.0); tau_out[off + 2] = R(0.0);
        return;
    }

    real_t fi[3] = {mi * gx, mi * gy, mi * gz};
    real_t ti[3] = {R(0.0), R(0.0), R(0.0)};

    const real_t k_damp_fac = R(-2.0) * r_sqrt(R(5.0) / R(6.0)) * beta_e;
    const real_t inv_dt = R(1.0) / r_max(dt_sub, R(1e-9));

    // 1. Particle-particle Hertz-Mindlin + Coulomb friction + rolling resistance over 27 cells
    for (int dx = -1; dx <= 1; ++dx) {
        int cx = ix + dx;
        for (int dy = -1; dy <= 1; ++dy) {
            int cy = iy + dy;
            for (int dz = -1; dz <= 1; ++dz) {
                int cz = iz + dz;
                uint32_t b = dem_hash(cx, cy, cz, mask);
                for (int j = cell_head[hbase + (int)b]; j != -1; j = cell_next[pbase + j]) {
                    if (j == i) continue;
                    int j_idx = pbase + j;
                    int joff = j_idx * 3;
                    // Exact cell match prevents double-counting when distinct neighbor cells share a hash bucket
                    if (cell_coord[joff + 0] != cx || cell_coord[joff + 1] != cy || cell_coord[joff + 2] != cz) {
                        continue;
                    }
                    real_t d[3] = {xi[0] - x[joff + 0], xi[1] - x[joff + 1], xi[2] - x[joff + 2]};
                    real_t rj = radii[j];
                    real_t r_sum = ri + rj;
                    real_t d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    if (d2 >= r_sum * r_sum || d2 <= EPS_PIVOT) continue;

                    real_t dist = r_sqrt(d2);
                    real_t pen = r_sum - dist;
                    real_t inv_d = R(1.0) / dist;
                    real_t n[3] = {d[0] * inv_d, d[1] * inv_d, d[2] * inv_d};

                    real_t mj = mass[j];
                    real_t Ij = R(0.4) * mj * rj * rj;
                    real_t R_eff = (ri * rj) / r_sum;
                    real_t m_eff = (mi * mj) / (mi + mj);
                    real_t I_eff = (Ii * Ij) / (Ii + Ij);

                    real_t ri_eff = r_max(ri - R(0.5) * pen, R(0.25) * ri);
                    real_t rj_eff = r_max(rj - R(0.5) * pen, R(0.25) * rj);

                    real_t arm_i[3] = {-ri_eff * n[0], -ri_eff * n[1], -ri_eff * n[2]};
                    real_t arm_j[3] = { rj_eff * n[0],  rj_eff * n[1],  rj_eff * n[2]};
                    real_t wxi[3], wxj[3];
                    cross3(wi, arm_i, wxi);
                    real_t wj[3] = {omega[joff + 0], omega[joff + 1], omega[joff + 2]};
                    cross3(wj, arm_j, wxj);

                    real_t vrel[3] = {
                        (vi[0] + wxi[0]) - (v[joff + 0] + wxj[0]),
                        (vi[1] + wxi[1]) - (v[joff + 1] + wxj[1]),
                        (vi[2] + wxi[2]) - (v[joff + 2] + wxj[2]),
                    };
                    real_t vn = dot3(vrel, n);

                    real_t sqrt_R_pen = r_sqrt(R_eff * pen);
                    real_t fn_el = (R(4.0) / R(3.0)) * E_star * sqrt_R_pen * pen;
                    real_t Sn = R(2.0) * E_star * sqrt_R_pen;
                    real_t cn = k_damp_fac * r_sqrt(Sn * m_eff);
                    real_t fn = r_max(R(0.0), fn_el - cn * vn);
                    // Symmetric CFL guard preserving F_ij == -F_ji exactly
                    real_t fn_cap = R(0.35) * m_eff * (pen * inv_dt * inv_dt + r_max(-vn, R(0.0)) * inv_dt);
                    fn = r_min(fn, fn_cap);
                    if (fn <= R(0.0)) continue;

                    // Mindlin-Coulomb tangential friction
                    real_t vt[3] = {vrel[0] - vn * n[0], vrel[1] - vn * n[1], vrel[2] - vn * n[2]};
                    real_t vt_mag = norm3(vt);
                    real_t ft[3] = {R(0.0), R(0.0), R(0.0)};
                    if (mu_pp > R(0.0) && vt_mag > EPS_SAFE) {
                        real_t St = R(8.0) * G_star * sqrt_R_pen;
                        real_t ct = k_damp_fac * r_sqrt(St * m_eff);
                        real_t gt = r_min(R(0.20) * m_eff * inv_dt, r_max(ct + St * dt_sub, R(0.16) * m_eff * inv_dt));
                        real_t ft_mag = r_min(mu_pp * fn, gt * vt_mag);
                        real_t sc = -ft_mag / vt_mag;
                        ft[0] = sc * vt[0]; ft[1] = sc * vt[1]; ft[2] = sc * vt[2];
                    }

                    // Tangential contact torque + Ai/Type-C rolling resistance
                    real_t tau_t[3];
                    cross3(arm_i, ft, tau_t);

                    real_t tau_r[3] = {R(0.0), R(0.0), R(0.0)};
                    if (mu_roll > R(0.0)) {
                        real_t w_rel[3] = {wi[0] - wj[0], wi[1] - wj[1], wi[2] - wj[2]};
                        real_t wr_mag = norm3(w_rel);
                        if (wr_mag > EPS_SAFE) {
                            real_t gr = R(0.16) * I_eff * inv_dt;
                            real_t tr_mag = r_min(mu_roll * R_eff * fn, gr * wr_mag);
                            real_t sr = -tr_mag / wr_mag;
                            tau_r[0] = sr * w_rel[0];
                            tau_r[1] = sr * w_rel[1];
                            tau_r[2] = sr * w_rel[2];
                        }
                    }

                    fi[0] += fn * n[0] + ft[0];
                    fi[1] += fn * n[1] + ft[1];
                    fi[2] += fn * n[2] + ft[2];
                    ti[0] += tau_t[0] + tau_r[0];
                    ti[1] += tau_t[1] + tau_r[1];
                    ti[2] += tau_t[2] + tau_r[2];
                }
            }
        }
    }

    // 2. ComposableSDFWorld Hertz-Mindlin boundary contact + friction + rolling resistance
    SdfHit hit = sdf_world_query(xi[0], xi[1], xi[2], sdf_buf);
    real_t pen_w = ri - hit.phi;
    if (pen_w > R(0.0)) {
        real_t n[3] = {hit.normal[0], hit.normal[1], hit.normal[2]};
        real_t ri_eff = r_max(ri - R(0.5) * pen_w, R(0.25) * ri);
        real_t arm_w[3] = {-ri_eff * n[0], -ri_eff * n[1], -ri_eff * n[2]};
        real_t wxr[3];
        cross3(wi, arm_w, wxr);
        real_t vc[3] = {vi[0] + wxr[0], vi[1] + wxr[1], vi[2] + wxr[2]};
        real_t vn = dot3(vc, n);

        real_t sqrt_R_pen = r_sqrt(ri * pen_w);
        real_t fn_el = (R(4.0) / R(3.0)) * E_star_wall * sqrt_R_pen * pen_w;
        real_t Sn = R(2.0) * E_star_wall * sqrt_R_pen;
        real_t cn = k_damp_fac * r_sqrt(Sn * mi);
        real_t fn = r_max(R(0.0), fn_el - cn * vn);
        real_t fn_cap = R(0.35) * mi * (pen_w * inv_dt * inv_dt + r_max(-vn, R(0.0)) * inv_dt);
        fn = r_min(fn, fn_cap);

        if (fn > R(0.0)) {
            real_t vt[3] = {vc[0] - vn * n[0], vc[1] - vn * n[1], vc[2] - vn * n[2]};
            real_t vt_mag = norm3(vt);
            real_t ft[3] = {R(0.0), R(0.0), R(0.0)};
            if (mu_wall > R(0.0) && vt_mag > EPS_SAFE) {
                real_t gt = R(0.20) * mi * inv_dt;
                real_t ft_mag = r_min(mu_wall * fn, gt * vt_mag);
                real_t sc = -ft_mag / vt_mag;
                ft[0] = sc * vt[0]; ft[1] = sc * vt[1]; ft[2] = sc * vt[2];
            }
            real_t tau_t[3];
            cross3(arm_w, ft, tau_t);

            real_t tau_r[3] = {R(0.0), R(0.0), R(0.0)};
            if (mu_roll > R(0.0)) {
                real_t w_mag = norm3(wi);
                if (w_mag > EPS_SAFE) {
                    real_t gr = R(0.45) * Ii * inv_dt;
                    real_t tr_mag = r_min(mu_roll * ri * fn, gr * w_mag);
                    real_t sr = -tr_mag / w_mag;
                    tau_r[0] = sr * wi[0]; tau_r[1] = sr * wi[1]; tau_r[2] = sr * wi[2];
                }
            }

            fi[0] += fn * n[0] + ft[0];
            fi[1] += fn * n[1] + ft[1];
            fi[2] += fn * n[2] + ft[2];
            ti[0] += tau_t[0] + tau_r[0];
            ti[1] += tau_t[1] + tau_r[1];
            ti[2] += tau_t[2] + tau_r[2];
        }
    }

    f_out[off + 0] = fi[0]; f_out[off + 1] = fi[1]; f_out[off + 2] = fi[2];
    tau_out[off + 0] = ti[0]; tau_out[off + 1] = ti[1]; tau_out[off + 2] = ti[2];
}

extern "C" __global__ void dem_integrate_kernel(
    int B, int N,
    real_t dt_sub, real_t linear_damp, real_t angular_damp, real_t max_speed,
    real_t sleep_v, real_t sleep_w, real_t sleep_a,
    int enable_sleep, int sleep_calm_ticks,
    unsigned char* __restrict__ awake,
    const unsigned char* __restrict__ wake_next,
    int* __restrict__ calm_steps,
    const real_t* __restrict__ radii,
    const real_t* __restrict__ mass,
    const real_t* __restrict__ f_in,
    const real_t* __restrict__ tau_in,
    real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ omega,
    real_t* __restrict__ q
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int i = idx - e * N;
    int off = idx * 3;
    int off4 = idx * 4;

    if (enable_sleep && awake != nullptr) {
        if (wake_next != nullptr && wake_next[idx] != 0) {
            awake[idx] = 1;
            if (calm_steps != nullptr) calm_steps[idx] = 0;
        }
        if (awake[idx] == 0) {
            v[off + 0] = R(0.0); v[off + 1] = R(0.0); v[off + 2] = R(0.0);
            omega[off + 0] = R(0.0); omega[off + 1] = R(0.0); omega[off + 2] = R(0.0);
            return;
        }
    }

    real_t mi = r_max(mass[i], EPS_SAFE);
    real_t ri = radii[i];
    real_t Ii = r_max(R(0.4) * mi * ri * ri, EPS_SAFE);
    real_t inv_m = R(1.0) / mi;
    real_t inv_I = R(1.0) / Ii;

    real_t fx = f_in[off + 0], fy = f_in[off + 1], fz = f_in[off + 2];
    if (!enable_sleep && sleep_v > R(0.0)) {
        real_t vx0 = v[off + 0], vy0 = v[off + 1], vz0 = v[off + 2];
        real_t wx0 = omega[off + 0], wy0 = omega[off + 1], wz0 = omega[off + 2];
        real_t v0_sq = vx0 * vx0 + vy0 * vy0 + vz0 * vz0;
        real_t w0_sq = wx0 * wx0 + wy0 * wy0 + wz0 * wz0;
        real_t a_sq = (fx * fx + fy * fy + fz * fz) * inv_m * inv_m;
        bool w_ok = (sleep_w <= R(0.0)) || (w0_sq < sleep_w * sleep_w);
        bool a_ok = (sleep_a <= R(0.0)) || (a_sq < sleep_a * sleep_a);
        if (v0_sq < sleep_v * sleep_v && w_ok && a_ok) {
            v[off + 0] = R(0.0); v[off + 1] = R(0.0); v[off + 2] = R(0.0);
            omega[off + 0] = R(0.0); omega[off + 1] = R(0.0); omega[off + 2] = R(0.0);
            return;
        }
    }

    real_t ld = R(1.0) / (R(1.0) + linear_damp * dt_sub);
    real_t ad = R(1.0) / (R(1.0) + angular_damp * dt_sub);

    real_t vx = (v[off + 0] + dt_sub * fx * inv_m) * ld;
    real_t vy = (v[off + 1] + dt_sub * fy * inv_m) * ld;
    real_t vz = (v[off + 2] + dt_sub * fz * inv_m) * ld;

    if (max_speed > R(0.0)) {
        real_t sp2 = vx * vx + vy * vy + vz * vz;
        if (sp2 > max_speed * max_speed) {
            real_t sc = max_speed / r_sqrt(sp2);
            vx *= sc; vy *= sc; vz *= sc;
        }
    }

    real_t wx = (omega[off + 0] + dt_sub * tau_in[off + 0] * inv_I) * ad;
    real_t wy = (omega[off + 1] + dt_sub * tau_in[off + 1] * inv_I) * ad;
    real_t wz = (omega[off + 2] + dt_sub * tau_in[off + 2] * inv_I) * ad;

    v[off + 0] = vx; v[off + 1] = vy; v[off + 2] = vz;
    omega[off + 0] = wx; omega[off + 1] = wy; omega[off + 2] = wz;
    x[off + 0] += dt_sub * vx;
    x[off + 1] += dt_sub * vy;
    x[off + 2] += dt_sub * vz;

    if (q != nullptr) {
        real_t qx = q[off4 + 0], qy = q[off4 + 1], qz = q[off4 + 2], qw = q[off4 + 3];
        real_t hdt = R(0.5) * dt_sub;
        real_t nqx = qx + hdt * ( wx * qw + wy * qz - wz * qy);
        real_t nqy = qy + hdt * (-wx * qz + wy * qw + wz * qx);
        real_t nqz = qz + hdt * ( wx * qy - wy * qx + wz * qw);
        real_t nqw = qw - hdt * ( wx * qx + wy * qy + wz * qz);
        real_t inv_qn = R(1.0) / r_max(r_sqrt(nqx * nqx + nqy * nqy + nqz * nqz + nqw * nqw), EPS_SAFE);
        q[off4 + 0] = nqx * inv_qn;
        q[off4 + 1] = nqy * inv_qn;
        q[off4 + 2] = nqz * inv_qn;
        q[off4 + 3] = nqw * inv_qn;
    }

    if (enable_sleep && awake != nullptr && sleep_v > R(0.0)) {
        real_t v_sq = vx * vx + vy * vy + vz * vz;
        real_t w_sq = wx * wx + wy * wy + wz * wz;
        bool w_ok = (sleep_w <= R(0.0)) || (w_sq < sleep_w * sleep_w);
        if (v_sq < sleep_v * sleep_v && w_ok) {
            int cs_n = (calm_steps != nullptr) ? (calm_steps[idx] + 1) : sleep_calm_ticks;
            if (cs_n >= sleep_calm_ticks) {
                awake[idx] = 0;
                if (calm_steps != nullptr) calm_steps[idx] = 0;
                v[off + 0] = R(0.0); v[off + 1] = R(0.0); v[off + 2] = R(0.0);
                omega[off + 0] = R(0.0); omega[off + 1] = R(0.0); omega[off + 2] = R(0.0);
            } else if (calm_steps != nullptr) {
                calm_steps[idx] = cs_n;
            }
        } else if (calm_steps != nullptr) {
            calm_steps[idx] = 0;
        }
    }
}

extern "C" __global__ void dem_couple_bodies_kernel(
    int B, int N, int N_b, int N_c, int N_box,
    real_t dt_imp, real_t dt_wrench,
    real_t mu, real_t restitution,
    real_t k_user, real_t c_user,
    const real_t* __restrict__ radii,
    const real_t* __restrict__ mass,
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
    real_t* __restrict__ omega,
    real_t* __restrict__ body_wrench,
    unsigned char* __restrict__ awake
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int i = idx - e * N;
    int off = idx * 3;

    real_t ri = radii[i];
    real_t mi = r_max(mass[i], EPS_SAFE);
    real_t inv_m = R(1.0) / mi;
    real_t inv_I = R(1.0) / r_max(R(0.4) * mi * ri * ri, EPS_SAFE);

    real_t px[3] = {x[off + 0], x[off + 1], x[off + 2]};
    real_t pv[3] = {v[off + 0], v[off + 1], v[off + 2]};
    real_t pw[3] = {omega[off + 0], omega[off + 1], omega[off + 2]};
    real_t inv_dt_w = R(1.0) / r_max(dt_wrench, R(1e-12));
    bool hit = false;

    for (int b = 0; b < N_b; ++b) {
        int b_idx = e * N_b + b;
        real_t rb = body_r[b_idx];
        if (rb <= R(0.0)) continue;
        const real_t* bx = body_x + b_idx * 3;
        const real_t* bv = body_v + b_idx * 6;
        real_t mb = body_m[b_idx];
        real_t J[3], r_lev[3], arm_g[3];
        if (dem_eval_rigid_sphere_contact_impulse(
                px, pv, pw, mi, ri, inv_I,
                bx, bv, bv + 3, bx, rb, mb,
                dt_imp, mu, restitution, k_user, c_user, J, r_lev, arm_g)) {
            hit = true;
            pv[0] += J[0] * inv_m;
            pv[1] += J[1] * inv_m;
            pv[2] += J[2] * inv_m;
            real_t dL[3];
            cross3(arm_g, J, dL);
            pw[0] += dL[0] * inv_I;
            pw[1] += dL[1] * inv_I;
            pw[2] += dL[2] * inv_I;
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
        real_t J[3], r_lev[3], arm_g[3];
        if (dem_eval_rigid_sphere_contact_impulse(
                px, pv, pw, mi, ri, inv_I,
                bx, bv, bv + 3, closest, rc, mb,
                dt_imp, mu, restitution, k_user, c_user, J, r_lev, arm_g)) {
            hit = true;
            pv[0] += J[0] * inv_m;
            pv[1] += J[1] * inv_m;
            pv[2] += J[2] * inv_m;
            real_t dL[3];
            cross3(arm_g, J, dL);
            pw[0] += dL[0] * inv_I;
            pw[1] += dL[1] * inv_I;
            pw[2] += dL[2] * inv_I;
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
                px, pv, mi, ri,
                bx, bv, bv + 3,
                box_p + k_idx * 3, box_q + k_idx * 4, box_h + k * 3, mb,
                dt_imp, mu, has_box_aniso, aniso_ptr,
                restitution, k_user, c_user, J, r_lev, push, R(1.0), pw, inv_I)) {
            hit = true;
            pv[0] += J[0] * inv_m;
            pv[1] += J[1] * inv_m;
            pv[2] += J[2] * inv_m;
            real_t pn = norm3(push);
            if (pn > EPS_SAFE) {
                real_t arm_g[3] = {-ri * push[0] / pn, -ri * push[1] / pn, -ri * push[2] / pn};
                real_t dL[3];
                cross3(arm_g, J, dL);
                pw[0] += dL[0] * inv_I;
                pw[1] += dL[1] * inv_I;
                pw[2] += dL[2] * inv_I;
            }
            if (has_box_aniso && pn > EPS_SAFE) {
                real_t jn_mag = r_max((J[0] * push[0] + J[1] * push[1] + J[2] * push[2]) / pn, R(0.0));
                real_t w_rel[3] = {pw[0] - bv[3], pw[1] - bv[4], pw[2] - bv[5]};
                real_t wr_mag = norm3(w_rel);
                if (wr_mag > EPS_SAFE && jn_mag > R(0.0)) {
                    real_t I_stone = R(0.4) * mi * ri * ri;
                    real_t dL_r_mag = r_min(R(0.65) * ri * jn_mag, R(0.55) * I_stone * wr_mag);
                    real_t sr = -dL_r_mag / wr_mag;
                    real_t dL_r[3] = {sr * w_rel[0], sr * w_rel[1], sr * w_rel[2]};
                    pw[0] += dL_r[0] * inv_I;
                    pw[1] += dL_r[1] * inv_I;
                    pw[2] += dL_r[2] * inv_I;
                    real_t* wdst_r = body_wrench + b_idx * 6;
                    atomic_add_real(wdst_r + 3, -dL_r[0] * inv_dt_w);
                    atomic_add_real(wdst_r + 4, -dL_r[1] * inv_dt_w);
                    atomic_add_real(wdst_r + 5, -dL_r[2] * inv_dt_w);
                }
            }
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

    if (hit) {
        v[off + 0] = pv[0]; v[off + 1] = pv[1]; v[off + 2] = pv[2];
        omega[off + 0] = pw[0]; omega[off + 1] = pw[1]; omega[off + 2] = pw[2];
        if (awake != nullptr) awake[idx] = 1;
    }
}

extern "C" __global__ void dem_strip_capsule_contact_kernel(
    int B, int N,
    real_t dt_imp, real_t dt_wrench,
    int N_b, int N_sc, real_t strip_mu,
    const real_t* __restrict__ radii,
    const real_t* __restrict__ mass,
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
    real_t* __restrict__ omega,
    real_t* __restrict__ body_wrench,
    unsigned char* __restrict__ awake
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int i = idx - e * N;
    int off = idx * 3;

    real_t px = x[off + 0], py = x[off + 1], pz = x[off + 2];
    if (strip_aabb != nullptr) {
        const real_t* ab = strip_aabb + e * 6;
        if (px < ab[0] || px > ab[3] ||
            py < ab[1] || py > ab[4] ||
            pz < ab[2] || pz > ab[5]) {
            return;
        }
    }

    real_t ri = radii[i];
    real_t mi = r_max(mass[i], EPS_SAFE);
    real_t inv_m = R(1.0) / mi;
    real_t inv_I = R(1.0) / r_max(R(0.4) * mi * ri * ri, EPS_SAFE);
    real_t inv_dt_w = R(1.0) / r_max(dt_wrench, R(1e-12));

    real_t pv[3] = {v[off + 0], v[off + 1], v[off + 2]};
    real_t pw[3] = {omega[off + 0], omega[off + 1], omega[off + 2]};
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
        real_t r_sum = rc + ri;
        if (px < r_min(ca[0], cb[0]) - r_sum || px > r_max(ca[0], cb[0]) + r_sum ||
            py < r_min(ca[1], cb[1]) - r_sum || py > r_max(ca[1], cb[1]) + r_sum ||
            pz < r_min(ca[2], cb[2]) - r_sum || pz > r_max(ca[2], cb[2]) + r_sum) {
            continue;
        }
        real_t ab_v[3] = {cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]};
        real_t ap_v[3] = {px - ca[0], py - ca[1], pz - ca[2]};
        real_t ab2 = dot3(ab_v, ab_v);
        real_t u_seg = (ab2 > EPS_SAFE) ? r_clamp(dot3(ap_v, ab_v) / ab2, R(0.0), R(1.0)) : R(0.0);
        real_t closest[3] = {
            ca[0] + u_seg * ab_v[0],
            ca[1] + u_seg * ab_v[1],
            ca[2] + u_seg * ab_v[2]
        };
        real_t d_v[3] = {px - closest[0], py - closest[1], pz - closest[2]};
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

        real_t arm_g[3] = {-ri * n[0], -ri * n[1], -ri * n[2]};
        real_t p_cp[3] = {px + arm_g[0], py + arm_g[1], pz + arm_g[2]};
        real_t ra_c[3] = {p_cp[0] - bxa[0], p_cp[1] - bxa[1], p_cp[2] - bxa[2]};
        real_t rb_c[3] = {p_cp[0] - bxb[0], p_cp[1] - bxb[1], p_cp[2] - bxb[2]};
        real_t wra[3], wrb[3], wp_arm[3];
        cross3(bva + 3, ra_c, wra);
        cross3(bvb + 3, rb_c, wrb);
        cross3(pw, arm_g, wp_arm);
        real_t v_cp[3] = {
            wa * (bva[0] + wra[0]) + wb * (bvb[0] + wrb[0]),
            wa * (bva[1] + wra[1]) + wb * (bvb[1] + wrb[1]),
            wa * (bva[2] + wra[2]) + wb * (bvb[2] + wrb[2])
        };
        real_t v_rel[3] = {
            (pv[0] + wp_arm[0]) - v_cp[0],
            (pv[1] + wp_arm[1]) - v_cp[1],
            (pv[2] + wp_arm[2]) - v_cp[2]
        };
        real_t vn = dot3(v_rel, n);

        real_t inv_ma = (ma > EPS_SAFE && ma < R(1e12)) ? (R(1.0) / ma) : R(0.0);
        real_t inv_mb = (mb > EPS_SAFE && mb < R(1e12)) ? (R(1.0) / mb) : R(0.0);
        real_t w_n = inv_m + wa * wa * inv_ma + wb * wb * inv_mb;
        real_t m_eff = R(1.0) / w_n;
        real_t m_eff_t = R(1.0) / (w_n + ri * ri * inv_I);
        real_t v_bias = r_min(R(0.30) * pen / r_max(dt_imp, R(1e-9)), R(1.5));
        real_t dv_n = v_bias - vn;
        if (dv_n > R(0.0)) {
            real_t Jn = m_eff * dv_n;
            real_t vt[3] = {v_rel[0] - vn * n[0], v_rel[1] - vn * n[1], v_rel[2] - vn * n[2]};
            real_t vt_mag = norm3(vt);
            real_t J[3] = {Jn * n[0], Jn * n[1], Jn * n[2]};
            if (vt_mag > EPS_PIVOT && strip_mu > R(0.0)) {
                real_t Jt_mag = r_min(R(0.95) * m_eff_t * vt_mag, strip_mu * Jn);
                real_t sc_t = Jt_mag / vt_mag;
                J[0] -= sc_t * vt[0];
                J[1] -= sc_t * vt[1];
                J[2] -= sc_t * vt[2];
            }
            pv[0] += J[0] * inv_m;
            pv[1] += J[1] * inv_m;
            pv[2] += J[2] * inv_m;
            real_t dL[3];
            cross3(arm_g, J, dL);
            pw[0] += dL[0] * inv_I;
            pw[1] += dL[1] * inv_I;
            pw[2] += dL[2] * inv_I;
            touched = true;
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
        v[off + 0] = pv[0]; v[off + 1] = pv[1]; v[off + 2] = pv[2];
        omega[off + 0] = pw[0]; omega[off + 1] = pw[1]; omega[off + 2] = pw[2];
        if (awake != nullptr) awake[idx] = 1;
    }
}

// Persistent single-block shared-memory DEM kernel (1 block = 1 env, up to 512 FP32 / 256 FP64 stones).
// Keeps positions, velocities, angular velocities, radii, mass, and spatial hash fully inside SMEM
// across n_sub_inner substeps, eliminating global memory round-trips and per-substep kernel launches.
#if FG_USE_FP64
#define DEM_SMEM_MAX_N 256
#define DEM_SMEM_BUCKETS 512
#else
#define DEM_SMEM_MAX_N 512
#define DEM_SMEM_BUCKETS 1024
#endif

extern "C" __global__ void dem_smem_fused_kernel(
    int B, int N, int n_sub_inner,
    real_t dt_sub, real_t dt_wrench,
    real_t inv_cell_size,
    real_t gx, real_t gy, real_t gz,
    real_t E_star, real_t G_star, real_t beta_e,
    real_t mu_pp, real_t mu_roll,
    real_t E_star_wall, real_t mu_wall,
    real_t linear_damp, real_t angular_damp, real_t max_speed,
    real_t sleep_v, real_t sleep_w, real_t sleep_a,
    int N_b, int N_c, int N_box, int has_box_aniso, int N_sc,
    real_t body_mu, real_t body_rest, real_t body_k, real_t body_c, real_t strip_mu,
    const real_t* __restrict__ radii,
    const real_t* __restrict__ mass,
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
    const real_t* __restrict__ box_aniso_mu,
    const real_t* __restrict__ sc_a,
    const real_t* __restrict__ sc_b,
    const real_t* __restrict__ sc_r,
    const int* __restrict__ sc_oa,
    const int* __restrict__ sc_ob,
    const real_t* __restrict__ sc_u0,
    const real_t* __restrict__ sc_u1,
    const real_t* __restrict__ strip_aabb,
    real_t* __restrict__ x,
    real_t* __restrict__ v,
    real_t* __restrict__ omega,
    real_t* __restrict__ q,
    real_t* __restrict__ body_wrench
) {
    int e = blockIdx.x;
    if (e >= B || N <= 0 || N > DEM_SMEM_MAX_N) return;
    int i = threadIdx.x;
    int pbase = e * N;
    int idx = pbase + i;
    int off = idx * 3;
    int off4 = idx * 4;
    bool valid = (i < N);

    __shared__ real_t s_x[DEM_SMEM_MAX_N * 3];
    __shared__ real_t s_v[DEM_SMEM_MAX_N * 3];
    __shared__ real_t s_w[DEM_SMEM_MAX_N * 3];
    __shared__ real_t s_r[DEM_SMEM_MAX_N];
    __shared__ real_t s_m[DEM_SMEM_MAX_N];
    __shared__ int s_head[DEM_SMEM_BUCKETS];
    __shared__ int s_next[DEM_SMEM_MAX_N];
    __shared__ int s_coord[DEM_SMEM_MAX_N * 3];

    real_t ri = R(0.0), mi = R(1.0), Ii = R(1.0), inv_m = R(0.0), inv_I = R(0.0);
    real_t qx = R(0.0), qy = R(0.0), qz = R(0.0), qw = R(1.0);
    real_t xi[3] = {R(0.0), R(0.0), R(0.0)};
    real_t vi[3] = {R(0.0), R(0.0), R(0.0)};
    real_t wi[3] = {R(0.0), R(0.0), R(0.0)};

    if (valid) {
        ri = radii[i];
        mi = r_max(mass[i], EPS_SAFE);
        Ii = r_max(R(0.4) * mi * ri * ri, EPS_SAFE);
        inv_m = R(1.0) / mi;
        inv_I = R(1.0) / Ii;
        s_r[i] = ri;
        s_m[i] = mass[i];
        xi[0] = x[off + 0]; xi[1] = x[off + 1]; xi[2] = x[off + 2];
        vi[0] = v[off + 0]; vi[1] = v[off + 1]; vi[2] = v[off + 2];
        wi[0] = omega[off + 0]; wi[1] = omega[off + 1]; wi[2] = omega[off + 2];
        s_x[i * 3 + 0] = xi[0]; s_x[i * 3 + 1] = xi[1]; s_x[i * 3 + 2] = xi[2];
        s_v[i * 3 + 0] = vi[0]; s_v[i * 3 + 1] = vi[1]; s_v[i * 3 + 2] = vi[2];
        s_w[i * 3 + 0] = wi[0]; s_w[i * 3 + 1] = wi[1]; s_w[i * 3 + 2] = wi[2];
        if (q != nullptr) {
            qx = q[off4 + 0]; qy = q[off4 + 1]; qz = q[off4 + 2]; qw = q[off4 + 3];
        }
    }
    __syncthreads();

    const uint32_t mask = (uint32_t)(DEM_SMEM_BUCKETS - 1);
    const real_t k_damp_fac = R(-2.0) * r_sqrt(R(5.0) / R(6.0)) * beta_e;
    const real_t inv_dt = R(1.0) / r_max(dt_sub, R(1e-9));
    const real_t inv_dt_w = R(1.0) / r_max(dt_wrench, R(1e-12));
    const real_t ld = R(1.0) / (R(1.0) + linear_damp * dt_sub);
    const real_t ad = R(1.0) / (R(1.0) + angular_damp * dt_sub);
    const bool has_couple = (body_wrench != nullptr) && (N_b > 0 || N_c > 0 || N_box > 0);
    const bool has_strip = (body_wrench != nullptr) && (N_sc > 0 && sc_a != nullptr && sc_b != nullptr);

    for (int sub = 0; sub < n_sub_inner; ++sub) {
        // 1. Clear spatial hash heads in SMEM
        for (int b = i; b < DEM_SMEM_BUCKETS; b += blockDim.x) {
            s_head[b] = -1;
        }
        __syncthreads();

        // 2. Insert particles into SMEM spatial hash
        int ix = 0, iy = 0, iz = 0;
        if (valid) {
            ix = (int)r_floor(xi[0] * inv_cell_size);
            iy = (int)r_floor(xi[1] * inv_cell_size);
            iz = (int)r_floor(xi[2] * inv_cell_size);
            s_coord[i * 3 + 0] = ix;
            s_coord[i * 3 + 1] = iy;
            s_coord[i * 3 + 2] = iz;
            uint32_t b = dem_hash(ix, iy, iz, mask);
            s_next[i] = atomicExch(s_head + (int)b, i);
        }
        __syncthreads();

        // 3. Evaluate 27-cell Hertz-Mindlin + SDF wall forces from SMEM
        real_t fi[3] = {R(0.0), R(0.0), R(0.0)};
        real_t ti[3] = {R(0.0), R(0.0), R(0.0)};
        if (valid) {
            real_t m_raw = s_m[i];
            fi[0] = m_raw * gx; fi[1] = m_raw * gy; fi[2] = m_raw * gz;

            for (int dx = -1; dx <= 1; ++dx) {
                int cx = ix + dx;
                for (int dy = -1; dy <= 1; ++dy) {
                    int cy = iy + dy;
                    for (int dz = -1; dz <= 1; ++dz) {
                        int cz = iz + dz;
                        uint32_t b = dem_hash(cx, cy, cz, mask);
                        for (int j = s_head[(int)b]; j != -1; j = s_next[j]) {
                            if (j == i) continue;
                            int joff = j * 3;
                            if (s_coord[joff + 0] != cx || s_coord[joff + 1] != cy || s_coord[joff + 2] != cz) {
                                continue;
                            }
                            real_t d[3] = {xi[0] - s_x[joff + 0], xi[1] - s_x[joff + 1], xi[2] - s_x[joff + 2]};
                            real_t rj = s_r[j];
                            real_t r_sum = ri + rj;
                            real_t d2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                            if (d2 >= r_sum * r_sum || d2 <= EPS_PIVOT) continue;

                            real_t dist = r_sqrt(d2);
                            real_t pen = r_sum - dist;
                            real_t inv_d = R(1.0) / dist;
                            real_t n[3] = {d[0] * inv_d, d[1] * inv_d, d[2] * inv_d};

                            real_t mj = s_m[j];
                            real_t Ij = R(0.4) * mj * rj * rj;
                            real_t R_eff = (ri * rj) / r_sum;
                            real_t m_eff = (m_raw * mj) / (m_raw + mj);
                            real_t I_eff = (Ii * Ij) / (Ii + Ij);

                            real_t ri_eff = r_max(ri - R(0.5) * pen, R(0.25) * ri);
                            real_t rj_eff = r_max(rj - R(0.5) * pen, R(0.25) * rj);

                            real_t arm_i[3] = {-ri_eff * n[0], -ri_eff * n[1], -ri_eff * n[2]};
                            real_t arm_j[3] = { rj_eff * n[0],  rj_eff * n[1],  rj_eff * n[2]};
                            real_t wxi[3], wxj[3];
                            cross3(wi, arm_i, wxi);
                            real_t wj[3] = {s_w[joff + 0], s_w[joff + 1], s_w[joff + 2]};
                            cross3(wj, arm_j, wxj);

                            real_t vrel[3] = {
                                (vi[0] + wxi[0]) - (s_v[joff + 0] + wxj[0]),
                                (vi[1] + wxi[1]) - (s_v[joff + 1] + wxj[1]),
                                (vi[2] + wxi[2]) - (s_v[joff + 2] + wxj[2]),
                            };
                            real_t vn = dot3(vrel, n);

                            real_t sqrt_R_pen = r_sqrt(R_eff * pen);
                            real_t fn_el = (R(4.0) / R(3.0)) * E_star * sqrt_R_pen * pen;
                            real_t Sn = R(2.0) * E_star * sqrt_R_pen;
                            real_t cn = k_damp_fac * r_sqrt(Sn * m_eff);
                            real_t fn = r_max(R(0.0), fn_el - cn * vn);
                            real_t fn_cap = R(0.35) * m_eff * (pen * inv_dt * inv_dt + r_max(-vn, R(0.0)) * inv_dt);
                            fn = r_min(fn, fn_cap);
                            if (fn <= R(0.0)) continue;

                            real_t vt[3] = {vrel[0] - vn * n[0], vrel[1] - vn * n[1], vrel[2] - vn * n[2]};
                            real_t vt_mag = norm3(vt);
                            real_t ft[3] = {R(0.0), R(0.0), R(0.0)};
                            if (mu_pp > R(0.0) && vt_mag > EPS_SAFE) {
                                real_t St = R(8.0) * G_star * sqrt_R_pen;
                                real_t ct = k_damp_fac * r_sqrt(St * m_eff);
                                real_t gt = r_min(R(0.20) * m_eff * inv_dt, r_max(ct + St * dt_sub, R(0.16) * m_eff * inv_dt));
                                real_t ft_mag = r_min(mu_pp * fn, gt * vt_mag);
                                real_t sc = -ft_mag / vt_mag;
                                ft[0] = sc * vt[0]; ft[1] = sc * vt[1]; ft[2] = sc * vt[2];
                            }

                            real_t tau_t[3];
                            cross3(arm_i, ft, tau_t);

                            real_t tau_r[3] = {R(0.0), R(0.0), R(0.0)};
                            if (mu_roll > R(0.0)) {
                                real_t w_rel[3] = {wi[0] - wj[0], wi[1] - wj[1], wi[2] - wj[2]};
                                real_t wr_mag = norm3(w_rel);
                                if (wr_mag > EPS_SAFE) {
                                    real_t gr = R(0.16) * I_eff * inv_dt;
                                    real_t tr_mag = r_min(mu_roll * R_eff * fn, gr * wr_mag);
                                    real_t sr = -tr_mag / wr_mag;
                                    tau_r[0] = sr * w_rel[0];
                                    tau_r[1] = sr * w_rel[1];
                                    tau_r[2] = sr * w_rel[2];
                                }
                            }

                            fi[0] += fn * n[0] + ft[0];
                            fi[1] += fn * n[1] + ft[1];
                            fi[2] += fn * n[2] + ft[2];
                            ti[0] += tau_t[0] + tau_r[0];
                            ti[1] += tau_t[1] + tau_r[1];
                            ti[2] += tau_t[2] + tau_r[2];
                        }
                    }
                }
            }

            SdfHit hit = sdf_world_query(xi[0], xi[1], xi[2], sdf_buf);
            real_t pen_w = ri - hit.phi;
            if (pen_w > R(0.0)) {
                real_t n[3] = {hit.normal[0], hit.normal[1], hit.normal[2]};
                real_t ri_eff = r_max(ri - R(0.5) * pen_w, R(0.25) * ri);
                real_t arm_w[3] = {-ri_eff * n[0], -ri_eff * n[1], -ri_eff * n[2]};
                real_t wxr[3];
                cross3(wi, arm_w, wxr);
                real_t vc[3] = {vi[0] + wxr[0], vi[1] + wxr[1], vi[2] + wxr[2]};
                real_t vn = dot3(vc, n);

                real_t sqrt_R_pen = r_sqrt(ri * pen_w);
                real_t fn_el = (R(4.0) / R(3.0)) * E_star_wall * sqrt_R_pen * pen_w;
                real_t Sn = R(2.0) * E_star_wall * sqrt_R_pen;
                real_t cn = k_damp_fac * r_sqrt(Sn * m_raw);
                real_t fn = r_max(R(0.0), fn_el - cn * vn);
                real_t fn_cap = R(0.35) * m_raw * (pen_w * inv_dt * inv_dt + r_max(-vn, R(0.0)) * inv_dt);
                fn = r_min(fn, fn_cap);

                if (fn > R(0.0)) {
                    real_t vt[3] = {vc[0] - vn * n[0], vc[1] - vn * n[1], vc[2] - vn * n[2]};
                    real_t vt_mag = norm3(vt);
                    real_t ft[3] = {R(0.0), R(0.0), R(0.0)};
                    if (mu_wall > R(0.0) && vt_mag > EPS_SAFE) {
                        real_t gt = R(0.20) * m_raw * inv_dt;
                        real_t ft_mag = r_min(mu_wall * fn, gt * vt_mag);
                        real_t sc = -ft_mag / vt_mag;
                        ft[0] = sc * vt[0]; ft[1] = sc * vt[1]; ft[2] = sc * vt[2];
                    }
                    real_t tau_t[3];
                    cross3(arm_w, ft, tau_t);

                    real_t tau_r[3] = {R(0.0), R(0.0), R(0.0)};
                    if (mu_roll > R(0.0)) {
                        real_t w_mag = norm3(wi);
                        if (w_mag > EPS_SAFE) {
                            real_t gr = R(0.45) * Ii * inv_dt;
                            real_t tr_mag = r_min(mu_roll * ri * fn, gr * w_mag);
                            real_t sr = -tr_mag / w_mag;
                            tau_r[0] = sr * wi[0]; tau_r[1] = sr * wi[1]; tau_r[2] = sr * wi[2];
                        }
                    }

                    fi[0] += fn * n[0] + ft[0];
                    fi[1] += fn * n[1] + ft[1];
                    fi[2] += fn * n[2] + ft[2];
                    ti[0] += tau_t[0] + tau_r[0];
                    ti[1] += tau_t[1] + tau_r[1];
                    ti[2] += tau_t[2] + tau_r[2];
                }
            }
        }
        // Critical: wait for all neighbor SMEM reads before any thread updates s_x/s_v/s_w
        __syncthreads();

        // 4. Integrate + optional two-way rigid-body & strip-capsule coupling
        if (valid) {
            bool frozen = false;
            if (sleep_v > R(0.0)) {
                real_t v0_sq = vi[0] * vi[0] + vi[1] * vi[1] + vi[2] * vi[2];
                real_t w0_sq = wi[0] * wi[0] + wi[1] * wi[1] + wi[2] * wi[2];
                real_t a_sq = (fi[0] * fi[0] + fi[1] * fi[1] + fi[2] * fi[2]) * inv_m * inv_m;
                bool w_ok = (sleep_w <= R(0.0)) || (w0_sq < sleep_w * sleep_w);
                bool a_ok = (sleep_a <= R(0.0)) || (a_sq < sleep_a * sleep_a);
                if (v0_sq < sleep_v * sleep_v && w_ok && a_ok) {
                    vi[0] = R(0.0); vi[1] = R(0.0); vi[2] = R(0.0);
                    wi[0] = R(0.0); wi[1] = R(0.0); wi[2] = R(0.0);
                    frozen = true;
                }
            }

            if (!frozen) {
                vi[0] = (vi[0] + dt_sub * fi[0] * inv_m) * ld;
                vi[1] = (vi[1] + dt_sub * fi[1] * inv_m) * ld;
                vi[2] = (vi[2] + dt_sub * fi[2] * inv_m) * ld;
                if (max_speed > R(0.0)) {
                    real_t sp2 = vi[0] * vi[0] + vi[1] * vi[1] + vi[2] * vi[2];
                    if (sp2 > max_speed * max_speed) {
                        real_t sc = max_speed / r_sqrt(sp2);
                        vi[0] *= sc; vi[1] *= sc; vi[2] *= sc;
                    }
                }
                wi[0] = (wi[0] + dt_sub * ti[0] * inv_I) * ad;
                wi[1] = (wi[1] + dt_sub * ti[1] * inv_I) * ad;
                wi[2] = (wi[2] + dt_sub * ti[2] * inv_I) * ad;
                xi[0] += dt_sub * vi[0];
                xi[1] += dt_sub * vi[1];
                xi[2] += dt_sub * vi[2];

                if (q != nullptr) {
                    real_t hdt = R(0.5) * dt_sub;
                    real_t nqx = qx + hdt * ( wi[0] * qw + wi[1] * qz - wi[2] * qy);
                    real_t nqy = qy + hdt * (-wi[0] * qz + wi[1] * qw + wi[2] * qx);
                    real_t nqz = qz + hdt * ( wi[0] * qy - wi[1] * qx + wi[2] * qw);
                    real_t nqw = qw - hdt * ( wi[0] * qx + wi[1] * qy + wi[2] * qz);
                    real_t inv_qn = R(1.0) / r_max(r_sqrt(nqx * nqx + nqy * nqy + nqz * nqz + nqw * nqw), EPS_SAFE);
                    qx = nqx * inv_qn; qy = nqy * inv_qn; qz = nqz * inv_qn; qw = nqw * inv_qn;
                }
            }

            if (has_couple) {
                for (int b = 0; b < N_b; ++b) {
                    int b_idx = e * N_b + b;
                    real_t rb = body_r[b_idx];
                    if (rb <= R(0.0)) continue;
                    const real_t* bx = body_x + b_idx * 3;
                    const real_t* bv = body_v + b_idx * 6;
                    real_t mb = body_m[b_idx];
                    real_t J[3], r_lev[3], arm_g[3];
                    if (dem_eval_rigid_sphere_contact_impulse(
                            xi, vi, wi, mi, ri, inv_I, bx, bv, bv + 3, bx, rb, mb,
                            dt_sub, body_mu, body_rest, body_k, body_c, J, r_lev, arm_g)) {
                        vi[0] += J[0] * inv_m; vi[1] += J[1] * inv_m; vi[2] += J[2] * inv_m;
                        real_t dL[3]; cross3(arm_g, J, dL);
                        wi[0] += dL[0] * inv_I; wi[1] += dL[1] * inv_I; wi[2] += dL[2] * inv_I;
                        real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                        real_t tau[3]; cross3(r_lev, neg_F, tau);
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
                    const real_t* ca = cap_a + c_idx * 3;
                    const real_t* cb = cap_b + c_idx * 3;
                    real_t ab[3] = {cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]};
                    real_t ap[3] = {xi[0] - ca[0], xi[1] - ca[1], xi[2] - ca[2]};
                    real_t ab2 = dot3(ab, ab);
                    real_t u = (ab2 > EPS_SAFE) ? r_clamp(dot3(ap, ab) / ab2, R(0.0), R(1.0)) : R(0.0);
                    real_t closest[3] = {ca[0] + u * ab[0], ca[1] + u * ab[1], ca[2] + u * ab[2]};
                    int b_idx = e * N_b + owner;
                    const real_t* bx = body_x + b_idx * 3;
                    const real_t* bv = body_v + b_idx * 6;
                    real_t mb = body_m[b_idx];
                    real_t J[3], r_lev[3], arm_g[3];
                    if (dem_eval_rigid_sphere_contact_impulse(
                            xi, vi, wi, mi, ri, inv_I, bx, bv, bv + 3, closest, rc, mb,
                            dt_sub, body_mu, body_rest, body_k, body_c, J, r_lev, arm_g)) {
                        vi[0] += J[0] * inv_m; vi[1] += J[1] * inv_m; vi[2] += J[2] * inv_m;
                        real_t dL[3]; cross3(arm_g, J, dL);
                        wi[0] += dL[0] * inv_I; wi[1] += dL[1] * inv_I; wi[2] += dL[2] * inv_I;
                        real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                        real_t tau[3]; cross3(r_lev, neg_F, tau);
                        real_t* wdst = body_wrench + b_idx * 6;
                        atomic_add_real(wdst + 0, neg_F[0]); atomic_add_real(wdst + 1, neg_F[1]); atomic_add_real(wdst + 2, neg_F[2]);
                        atomic_add_real(wdst + 3, tau[0]); atomic_add_real(wdst + 4, tau[1]); atomic_add_real(wdst + 5, tau[2]);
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
                            xi, vi, mi, ri, bx, bv, bv + 3,
                            box_p + k_idx * 3, box_q + k_idx * 4, box_h + k * 3, mb,
                            dt_sub, body_mu, has_box_aniso, aniso_ptr,
                            body_rest, body_k, body_c, J, r_lev, push, R(1.0), wi, inv_I)) {
                        vi[0] += J[0] * inv_m; vi[1] += J[1] * inv_m; vi[2] += J[2] * inv_m;
                        real_t pn = norm3(push);
                        if (pn > EPS_SAFE) {
                            real_t arm_g[3] = {-ri * push[0] / pn, -ri * push[1] / pn, -ri * push[2] / pn};
                            real_t dL[3]; cross3(arm_g, J, dL);
                            wi[0] += dL[0] * inv_I; wi[1] += dL[1] * inv_I; wi[2] += dL[2] * inv_I;
                        }
                        real_t neg_F[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                        real_t tau[3]; cross3(r_lev, neg_F, tau);
                        real_t* wdst = body_wrench + b_idx * 6;
                        atomic_add_real(wdst + 0, neg_F[0]); atomic_add_real(wdst + 1, neg_F[1]); atomic_add_real(wdst + 2, neg_F[2]);
                        atomic_add_real(wdst + 3, tau[0]); atomic_add_real(wdst + 4, tau[1]); atomic_add_real(wdst + 5, tau[2]);
                    }
                }
            }

            if (has_strip) {
                bool in_ab = true;
                if (strip_aabb != nullptr) {
                    const real_t* ab = strip_aabb + e * 6;
                    if (xi[0] < ab[0] || xi[0] > ab[3] || xi[1] < ab[1] || xi[1] > ab[4] || xi[2] < ab[2] || xi[2] > ab[5]) {
                        in_ab = false;
                    }
                }
                if (in_ab) {
                    for (int c = 0; c < N_sc; ++c) {
                        int oa = sc_oa[c], ob = sc_ob[c];
                        if (oa < 0 || oa >= N_b || ob < 0 || ob >= N_b) continue;
                        real_t rc = sc_r[c];
                        if (rc <= R(0.0)) continue;
                        int c_idx = e * N_sc + c;
                        const real_t* ca = sc_a + c_idx * 3;
                        const real_t* cb = sc_b + c_idx * 3;
                        real_t r_sum = rc + ri;
                        if (xi[0] < r_min(ca[0], cb[0]) - r_sum || xi[0] > r_max(ca[0], cb[0]) + r_sum ||
                            xi[1] < r_min(ca[1], cb[1]) - r_sum || xi[1] > r_max(ca[1], cb[1]) + r_sum ||
                            xi[2] < r_min(ca[2], cb[2]) - r_sum || xi[2] > r_max(ca[2], cb[2]) + r_sum) {
                            continue;
                        }
                        real_t ab_v[3] = {cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]};
                        real_t ap_v[3] = {xi[0] - ca[0], xi[1] - ca[1], xi[2] - ca[2]};
                        real_t ab2 = dot3(ab_v, ab_v);
                        real_t u_seg = (ab2 > EPS_SAFE) ? r_clamp(dot3(ap_v, ab_v) / ab2, R(0.0), R(1.0)) : R(0.0);
                        real_t closest[3] = {ca[0] + u_seg * ab_v[0], ca[1] + u_seg * ab_v[1], ca[2] + u_seg * ab_v[2]};
                        real_t d_v[3] = {xi[0] - closest[0], xi[1] - closest[1], xi[2] - closest[2]};
                        real_t d2 = dot3(d_v, d_v);
                        if (d2 >= r_sum * r_sum) continue;
                        real_t dist = r_sqrt(d2);
                        real_t n[3] = {
                            (dist > EPS_PIVOT) ? (d_v[0] / dist) : R(0.0),
                            (dist > EPS_PIVOT) ? (d_v[1] / dist) : R(0.0),
                            (dist > EPS_PIVOT) ? (d_v[2] / dist) : R(-1.0)
                        };
                        real_t pen = r_min(r_sum - dist, r_sum);
                        real_t u = sc_u0[c] + u_seg * (sc_u1[c] - sc_u0[c]);
                        real_t wa = R(1.0) - u, wb = u;
                        int ba_idx = e * N_b + oa, bb_idx = e * N_b + ob;
                        const real_t* bxa = body_x + ba_idx * 3; const real_t* bva = body_v + ba_idx * 6;
                        const real_t* bxb = body_x + bb_idx * 3; const real_t* bvb = body_v + bb_idx * 6;
                        real_t ma = body_m[ba_idx], mb = body_m[bb_idx];
                        real_t arm_g[3] = {-ri * n[0], -ri * n[1], -ri * n[2]};
                        real_t p_cp[3] = {xi[0] + arm_g[0], xi[1] + arm_g[1], xi[2] + arm_g[2]};
                        real_t ra_c[3] = {p_cp[0] - bxa[0], p_cp[1] - bxa[1], p_cp[2] - bxa[2]};
                        real_t rb_c[3] = {p_cp[0] - bxb[0], p_cp[1] - bxb[1], p_cp[2] - bxb[2]};
                        real_t wra[3], wrb[3], wp_arm[3];
                        cross3(bva + 3, ra_c, wra); cross3(bvb + 3, rb_c, wrb); cross3(wi, arm_g, wp_arm);
                        real_t v_cp[3] = {
                            wa * (bva[0] + wra[0]) + wb * (bvb[0] + wrb[0]),
                            wa * (bva[1] + wra[1]) + wb * (bvb[1] + wrb[1]),
                            wa * (bva[2] + wra[2]) + wb * (bvb[2] + wrb[2])
                        };
                        real_t v_rel[3] = {
                            (vi[0] + wp_arm[0]) - v_cp[0],
                            (vi[1] + wp_arm[1]) - v_cp[1],
                            (vi[2] + wp_arm[2]) - v_cp[2]
                        };
                        real_t vn = dot3(v_rel, n);
                        real_t inv_ma = (ma > EPS_SAFE && ma < R(1e12)) ? (R(1.0) / ma) : R(0.0);
                        real_t inv_mb = (mb > EPS_SAFE && mb < R(1e12)) ? (R(1.0) / mb) : R(0.0);
                        real_t w_n = inv_m + wa * wa * inv_ma + wb * wb * inv_mb;
                        real_t m_eff = R(1.0) / w_n;
                        real_t m_eff_t = R(1.0) / (w_n + ri * ri * inv_I);
                        real_t v_bias = r_min(R(0.30) * pen / r_max(dt_sub, R(1e-9)), R(1.5));
                        real_t dv_n = v_bias - vn;
                        if (dv_n > R(0.0)) {
                            real_t Jn = m_eff * dv_n;
                            real_t vt[3] = {v_rel[0] - vn * n[0], v_rel[1] - vn * n[1], v_rel[2] - vn * n[2]};
                            real_t vt_mag = norm3(vt);
                            real_t J[3] = {Jn * n[0], Jn * n[1], Jn * n[2]};
                            if (vt_mag > EPS_PIVOT && strip_mu > R(0.0)) {
                                real_t sc_t = r_min(R(0.95) * m_eff_t * vt_mag, strip_mu * Jn) / vt_mag;
                                J[0] -= sc_t * vt[0]; J[1] -= sc_t * vt[1]; J[2] -= sc_t * vt[2];
                            }
                            vi[0] += J[0] * inv_m; vi[1] += J[1] * inv_m; vi[2] += J[2] * inv_m;
                            real_t dL[3]; cross3(arm_g, J, dL);
                            wi[0] += dL[0] * inv_I; wi[1] += dL[1] * inv_I; wi[2] += dL[2] * inv_I;
                            real_t F_neg[3] = {-J[0] * inv_dt_w, -J[1] * inv_dt_w, -J[2] * inv_dt_w};
                            real_t Fa[3] = {wa * F_neg[0], wa * F_neg[1], wa * F_neg[2]};
                            real_t Fb[3] = {wb * F_neg[0], wb * F_neg[1], wb * F_neg[2]};
                            real_t ta[3], tb[3]; cross3(ra_c, Fa, ta); cross3(rb_c, Fb, tb);
                            real_t* wda = body_wrench + ba_idx * 6; real_t* wdb = body_wrench + bb_idx * 6;
                            atomic_add_real(wda + 0, Fa[0]); atomic_add_real(wda + 1, Fa[1]); atomic_add_real(wda + 2, Fa[2]);
                            atomic_add_real(wda + 3, ta[0]); atomic_add_real(wda + 4, ta[1]); atomic_add_real(wda + 5, ta[2]);
                            atomic_add_real(wdb + 0, Fb[0]); atomic_add_real(wdb + 1, Fb[1]); atomic_add_real(wdb + 2, Fb[2]);
                            atomic_add_real(wdb + 3, tb[0]); atomic_add_real(wdb + 4, tb[1]); atomic_add_real(wdb + 5, tb[2]);
                        }
                    }
                }
            }

            s_x[i * 3 + 0] = xi[0]; s_x[i * 3 + 1] = xi[1]; s_x[i * 3 + 2] = xi[2];
            s_v[i * 3 + 0] = vi[0]; s_v[i * 3 + 1] = vi[1]; s_v[i * 3 + 2] = vi[2];
            s_w[i * 3 + 0] = wi[0]; s_w[i * 3 + 1] = wi[1]; s_w[i * 3 + 2] = wi[2];
        }
        __syncthreads();
    }

    if (valid) {
        x[off + 0] = xi[0]; x[off + 1] = xi[1]; x[off + 2] = xi[2];
        v[off + 0] = vi[0]; v[off + 1] = vi[1]; v[off + 2] = vi[2];
        omega[off + 0] = wi[0]; omega[off + 1] = wi[1]; omega[off + 2] = wi[2];
        if (q != nullptr) {
            q[off4 + 0] = qx; q[off4 + 1] = qy; q[off4 + 2] = qz; q[off4 + 3] = qw;
        }
    }
}
