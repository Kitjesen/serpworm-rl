
#define GRASS_M __FG_GRASS_M__

#if FG_USE_FP64
#define r_sincos(x, sp, cp) sincos((x), &(sp), &(cp))
#else
#define r_sincos(x, sp, cp) sincosf((x), &(sp), &(cp))
#endif

// S^2 exponential map tangent t(psi) and exact 3x2 analytical Jacobian dt/dpsi.
__device__ __forceinline__ void grass_exp_s2(
    real_t px, real_t py,
    real_t t[3],
    real_t J0[3],
    real_t J1[3]
) {
    real_t phi2 = px * px + py * py;
    real_t phi = r_sqrt(phi2);
    real_t s, ds_dphi_over_phi, cphi;
    if (phi < R(1e-3)) {
        real_t p4 = phi2 * phi2;
        s = R(1.0) - phi2 * (R(1.0) / R(6.0)) + p4 * (R(1.0) / R(120.0));
        ds_dphi_over_phi = -R(1.0) / R(3.0) + phi2 * (R(1.0) / R(30.0)) - p4 * (R(1.0) / R(840.0));
        cphi = R(1.0) - R(0.5) * phi2 + p4 * (R(1.0) / R(24.0));
    } else {
        real_t sphi;
        r_sincos(phi, sphi, cphi);
        real_t inv_p = R(1.0) / phi;
        s = sphi * inv_p;
        ds_dphi_over_phi = (phi * cphi - sphi) * (inv_p * inv_p * inv_p);
    }
    t[0] = s * px;
    t[1] = s * py;
    t[2] = cphi;

    J0[0] = s + ds_dphi_over_phi * px * px;
    J0[1] = ds_dphi_over_phi * px * py;
    J0[2] = -s * px;

    J1[0] = ds_dphi_over_phi * px * py;
    J1[1] = s + ds_dphi_over_phi * py * py;
    J1[2] = -s * py;
}

__device__ __forceinline__ real_t grass_query_soil_z(
    real_t xw, real_t yw,
    int e, int nx_s, int ny_s,
    real_t ox_s, real_t oy_s, real_t inv_dx_s, real_t inv_dy_s,
    real_t z0,
    const real_t* __restrict__ soil_z
) {
    if (soil_z == nullptr || nx_s <= 0 || ny_s <= 0) return z0;
    real_t fx = r_clamp((xw - ox_s) * inv_dx_s, R(0.0), (real_t)(nx_s - 1));
    real_t fy = r_clamp((yw - oy_s) * inv_dy_s, R(0.0), (real_t)(ny_s - 1));
    int i0 = (int)fx;
    int j0 = (int)fy;
    int i1 = (i0 + 1 < nx_s) ? (i0 + 1) : i0;
    int j1 = (j0 + 1 < ny_s) ? (j0 + 1) : j0;
    real_t tx = fx - (real_t)i0;
    real_t ty = fy - (real_t)j0;
    int base = e * nx_s * ny_s;
    real_t z00 = soil_z[base + i0 * ny_s + j0];
    real_t z10 = soil_z[base + i1 * ny_s + j0];
    real_t z01 = soil_z[base + i0 * ny_s + j1];
    real_t z11 = soil_z[base + i1 * ny_s + j1];
    return (R(1.0) - tx) * ((R(1.0) - ty) * z00 + ty * z01) + tx * ((R(1.0) - ty) * z10 + ty * z11);
}

// Query outward contact geometry from point px against OBB (circular tire arc when hz >= hx).
// n_out points OUTWARD from OBB surface toward px.
// Exact overflow-free & underflow-free projection onto elliptic Coulomb cone (jx/lx)^2 + (jy/ly)^2 <= 1.
__device__ __forceinline__ void grass_project_elliptic_cone_safe(
    real_t fx_des, real_t fy_des,
    real_t lx, real_t ly,
    real_t& fx_out, real_t& fy_out
) {
    if (!r_isfinite(fx_des) || !r_isfinite(fy_des) || !r_isfinite(lx) || !r_isfinite(ly)) {
        fx_out = R(0.0); fy_out = R(0.0);
        return;
    }
    lx = r_max(lx, R(0.0));
    ly = r_max(ly, R(0.0));
    if (lx <= R(0.0) && ly <= R(0.0)) {
        fx_out = R(0.0); fy_out = R(0.0);
        return;
    }
    if (lx <= R(0.0)) {
        fx_out = R(0.0);
        fy_out = r_clamp(fy_des, -ly, ly);
        return;
    }
    if (ly <= R(0.0)) {
        fy_out = R(0.0);
        fx_out = r_clamp(fx_des, -lx, lx);
        return;
    }
    real_t s_f = r_max(r_abs(fx_des), r_abs(fy_des));
    if (s_f <= R(0.0)) {
        fx_out = R(0.0); fy_out = R(0.0);
        return;
    }
    real_t ufx = fx_des / s_f;
    real_t ufy = fy_des / s_f;
    real_t s_l = r_max(lx, ly);
    real_t ulx = lx / s_l;
    real_t uly = ly / s_l;
    if (ulx <= R(0.0)) {
        fx_out = R(0.0);
        fy_out = r_clamp(fy_des, -ly, ly);
        return;
    }
    if (uly <= R(0.0)) {
        fy_out = R(0.0);
        fx_out = r_clamp(fx_des, -lx, lx);
        return;
    }
    real_t a = ufx * uly;
    real_t b = ufy * ulx;
    real_t m_ab = r_max(r_abs(a), r_abs(b));
    if (m_ab <= R(0.0)) {
        fx_out = R(0.0); fy_out = R(0.0);
        return;
    }
    real_t am = a / m_ab;
    real_t bm = b / m_ab;
    real_t p = r_sqrt(am * am + bm * bm);
    real_t fx_proj = lx * (am / p);
    real_t fy_proj = ly * (bm / p);
    if (r_abs(fx_des) > r_abs(fx_proj) || r_abs(fy_des) > r_abs(fy_proj)) {
        fx_out = fx_proj;
        fy_out = fy_proj;
    } else {
        fx_out = fx_des;
        fy_out = fy_des;
    }
}

// Compute exact lower-envelope intersection of vertical soil column (xc, yc) with sphere,
// finite wheel cylinder, or flat OBB. Guarantees n_out.z <= 0 so soil support (-n_out)
// always pushes upward even when the wheel/caster center sinks below z_eq.
__device__ __forceinline__ bool grass_obb_lower_envelope_hit(
    real_t xc, real_t yc, real_t z_eq,
    const real_t box_p[3], const real_t box_q[4], const real_t box_h[3],
    real_t n_out[3], real_t p_surf[3], real_t* pen_out,
    real_t tx_out[3], real_t ty_out[3], bool* has_x_tan_out
) {
    real_t qn[4], R_m[9];
    unit4(box_q, qn);
    qto_mat(qn, R_m);

    const bool is_sphere = (box_h[0] > R(0.0))
        && (r_abs(box_h[0] - box_h[1]) <= R(1e-6) * r_max(box_h[0], R(1.0)))
        && (r_abs(box_h[0] - box_h[2]) <= R(1e-6) * r_max(box_h[0], R(1.0)));

    real_t z_bot = R(0.0);
    if (is_sphere) {
        real_t R_sph = box_h[0];
        real_t dx = xc - box_p[0];
        real_t dy = yc - box_p[1];
        real_t dh2 = dx * dx + dy * dy;
        if (!r_isfinite(dh2) || dh2 >= R_sph * R_sph) return false;
        real_t dz = r_sqrt(r_max(R_sph * R_sph - dh2, R(0.0)));
        z_bot = box_p[2] - dz;
        real_t inv_r = R(1.0) / R_sph;
        n_out[0] = dx * inv_r;
        n_out[1] = dy * inv_r;
        n_out[2] = -dz * inv_r;
    } else {
        // Ray p(t) = (xc, yc, t) in body local frame: o_l = R^T * ((xc, yc, 0) - box_p), d_l = R^T * e_z
        real_t rx = xc - box_p[0], ry = yc - box_p[1], rz = -box_p[2];
        real_t o_l[3] = {
            R_m[0] * rx + R_m[3] * ry + R_m[6] * rz,
            R_m[1] * rx + R_m[4] * ry + R_m[7] * rz,
            R_m[2] * rx + R_m[5] * ry + R_m[8] * rz
        };
        real_t d_l[3] = { R_m[6], R_m[7], R_m[8] };
        real_t t_min = R(-1e30), t_max = R(1e30);
        real_t nl[3] = { R(0.0), R(0.0), R(-1.0) };

        if (box_h[2] >= box_h[0]) {
            real_t R_arc = box_h[0];
            real_t z_ax = -box_h[2] + R_arc;
            real_t oz = o_l[2] - z_ax;
            // Side-cap slab: |o_l[1] + t * d_l[1]| <= box_h[1]
            real_t ty_lo = R(-1e30), ty_hi = R(1e30), ny_sgn = R(-1.0);
            if (r_abs(d_l[1]) > R(1e-12)) {
                real_t inv_d = R(1.0) / d_l[1];
                real_t t0 = (-box_h[1] - o_l[1]) * inv_d;
                real_t t1 = ( box_h[1] - o_l[1]) * inv_d;
                if (t0 <= t1) { ty_lo = t0; ty_hi = t1; ny_sgn = R(-1.0); }
                else          { ty_lo = t1; ty_hi = t0; ny_sgn = R(1.0); }
            } else if (r_abs(o_l[1]) > box_h[1]) {
                return false;
            }
            // Radial cylinder: (o_l[0] + t*d_l[0])^2 + (oz + t*d_l[2])^2 <= R_arc^2
            real_t A = d_l[0] * d_l[0] + d_l[2] * d_l[2];
            real_t B_half = o_l[0] * d_l[0] + oz * d_l[2];
            real_t C = o_l[0] * o_l[0] + oz * oz - R_arc * R_arc;
            real_t tc_lo = R(-1e30), tc_hi = R(1e30);
            bool hit_cyl = false;
            if (A > R(1e-12)) {
                real_t disc = B_half * B_half - A * C;
                if (disc < R(0.0)) return false;
                real_t sq = r_sqrt(disc);
                tc_lo = (-B_half - sq) / A;
                tc_hi = (-B_half + sq) / A;
                hit_cyl = true;
            } else if (C > R(0.0)) {
                return false;
            }
            t_min = r_max(ty_lo, tc_lo);
            t_max = r_min(ty_hi, tc_hi);
            if (!r_isfinite(t_min) || !r_isfinite(t_max) || t_min > t_max) return false;
            if (hit_cyl && tc_lo >= ty_lo) {
                real_t hx = o_l[0] + t_min * d_l[0];
                real_t hz = oz + t_min * d_l[2];
                real_t inv_r = R(1.0) / r_max(r_sqrt(hx * hx + hz * hz), EPS_SAFE);
                nl[0] = hx * inv_r; nl[1] = R(0.0); nl[2] = hz * inv_r;
            } else {
                nl[0] = R(0.0); nl[1] = ny_sgn; nl[2] = R(0.0);
            }
        } else {
            // Flat OBB slab intersection
            int hit_axis = 2;
            real_t hit_sgn = R(-1.0);
            #pragma unroll
            for (int a = 0; a < 3; ++a) {
                if (r_abs(d_l[a]) > R(1e-12)) {
                    real_t inv_d = R(1.0) / d_l[a];
                    real_t t0 = (-box_h[a] - o_l[a]) * inv_d;
                    real_t t1 = ( box_h[a] - o_l[a]) * inv_d;
                    real_t sgn_lo = R(-1.0);
                    if (t0 > t1) { real_t tmp = t0; t0 = t1; t1 = tmp; sgn_lo = R(1.0); }
                    if (t0 > t_min) { t_min = t0; hit_axis = a; hit_sgn = sgn_lo; }
                    if (t1 < t_max) { t_max = t1; }
                    if (t_min > t_max) return false;
                } else if (r_abs(o_l[a]) > box_h[a]) {
                    return false;
                }
            }
            nl[0] = (hit_axis == 0) ? hit_sgn : R(0.0);
            nl[1] = (hit_axis == 1) ? hit_sgn : R(0.0);
            nl[2] = (hit_axis == 2) ? hit_sgn : R(0.0);
        }
        z_bot = t_min;
        n_out[0] = R_m[0] * nl[0] + R_m[1] * nl[1] + R_m[2] * nl[2];
        n_out[1] = R_m[3] * nl[0] + R_m[4] * nl[1] + R_m[5] * nl[2];
        n_out[2] = R_m[6] * nl[0] + R_m[7] * nl[1] + R_m[8] * nl[2];
    }

    real_t pen = z_eq - z_bot;
    if (!r_isfinite(pen) || pen <= R(0.0)) return false;
    p_surf[0] = xc; p_surf[1] = yc; p_surf[2] = z_bot;
    *pen_out = pen;

    real_t ax_x[3] = {R_m[0], R_m[3], R_m[6]};
    real_t ax_dn = dot3(ax_x, n_out);
    real_t tx_raw[3] = {ax_x[0] - ax_dn * n_out[0], ax_x[1] - ax_dn * n_out[1], ax_x[2] - ax_dn * n_out[2]};
    real_t tx_mag = norm3(tx_raw);
    if (tx_mag > R(1e-4)) {
        real_t inv_tx = R(1.0) / tx_mag;
        tx_out[0] = tx_raw[0] * inv_tx;
        tx_out[1] = tx_raw[1] * inv_tx;
        tx_out[2] = tx_raw[2] * inv_tx;
        cross3(n_out, tx_out, ty_out);
        *has_x_tan_out = true;
    } else {
        real_t ax_y[3] = {R_m[1], R_m[4], R_m[7]};
        real_t ay_dn = dot3(ax_y, n_out);
        real_t ty_raw[3] = {ax_y[0] - ay_dn * n_out[0], ax_y[1] - ay_dn * n_out[1], ax_y[2] - ay_dn * n_out[2]};
        unit3(ty_raw, ty_out);
        cross3(ty_out, n_out, tx_out);
        *has_x_tan_out = false;
    }
    return true;
}

__device__ __forceinline__ bool grass_obb_closest_hit(
    const real_t px[3], real_t r_p,
    const real_t box_p[3], const real_t box_q[4], const real_t box_h[3],
    real_t n_out[3], real_t p_surf[3], real_t* pen_out,
    real_t tx_out[3], real_t ty_out[3], bool* has_x_tan_out
) {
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
    real_t d2 = dot3(dl, dl);
    if (!r_isfinite(d2)) return false;

    real_t nl[3] = {R(0.0), R(0.0), R(1.0)};
    real_t ql_surf[3] = {ql[0], ql[1], ql[2]};
    real_t pen = R(0.0);

    const bool is_sphere = (box_h[0] > R(0.0))
        && (r_abs(box_h[0] - box_h[1]) <= R(1e-6) * r_max(box_h[0], R(1.0)))
        && (r_abs(box_h[0] - box_h[2]) <= R(1e-6) * r_max(box_h[0], R(1.0)));
    if (is_sphere) {
        real_t R_sph = box_h[0];
        real_t d_c = norm3(pl);
        if (!r_isfinite(d_c) || d_c >= R_sph + r_p) return false;
        if (d_c > EPS_PIVOT) {
            real_t inv_dc = R(1.0) / d_c;
            nl[0] = pl[0] * inv_dc; nl[1] = pl[1] * inv_dc; nl[2] = pl[2] * inv_dc;
        } else {
            nl[0] = R(0.0); nl[1] = R(0.0); nl[2] = R(1.0);
        }
        ql_surf[0] = R_sph * nl[0];
        ql_surf[1] = R_sph * nl[1];
        ql_surf[2] = R_sph * nl[2];
        pen = R_sph + r_p - d_c;
    } else if (box_h[2] >= box_h[0]) {
        real_t R_arc = box_h[0];
        real_t z_ax = -box_h[2] + R_arc;
        real_t dx_c = pl[0];
        real_t dz_c = pl[2] - z_ax;
        real_t rho = r_sqrt(dx_c * dx_c + dz_c * dz_c);
        real_t rx_u = (rho > EPS_SAFE) ? (dx_c / rho) : R(0.0);
        real_t rz_u = (rho > EPS_SAFE) ? (dz_c / rho) : R(-1.0);
        real_t sd_xz = rho - R_arc;
        real_t sd_y = r_abs(pl[1]) - box_h[1];
        if (sd_xz > R(0.0) || sd_y > R(0.0)) {
            real_t ox_d = r_max(sd_xz, R(0.0));
            real_t oy_d = r_max(sd_y, R(0.0));
            real_t d = r_sqrt(ox_d * ox_d + oy_d * oy_d);
            if (!r_isfinite(d) || d >= r_p) return false;
            real_t sy = (pl[1] >= R(0.0)) ? R(1.0) : R(-1.0);
            if (d > EPS_PIVOT) {
                real_t inv_d = R(1.0) / d;
                nl[0] = (ox_d * rx_u) * inv_d;
                nl[1] = (oy_d * sy) * inv_d;
                nl[2] = (ox_d * rz_u) * inv_d;
            } else {
                nl[0] = rx_u; nl[1] = R(0.0); nl[2] = rz_u;
            }
            ql_surf[0] = (sd_xz > R(0.0)) ? (R_arc * rx_u) : pl[0];
            ql_surf[1] = r_clamp(pl[1], -box_h[1], box_h[1]);
            ql_surf[2] = (sd_xz > R(0.0)) ? (z_ax + R_arc * rz_u) : pl[2];
            pen = r_p - d;
        } else {
            real_t d_tread = -sd_xz;
            real_t d_side = -sd_y;
            real_t sy = (pl[1] >= R(0.0)) ? R(1.0) : R(-1.0);
            if (d_tread <= d_side) {
                nl[0] = rx_u; nl[1] = R(0.0); nl[2] = rz_u;
                ql_surf[0] = R_arc * rx_u; ql_surf[1] = pl[1]; ql_surf[2] = z_ax + R_arc * rz_u;
                pen = r_p + d_tread;
            } else {
                nl[0] = R(0.0); nl[1] = sy; nl[2] = R(0.0);
                ql_surf[0] = pl[0]; ql_surf[1] = sy * box_h[1]; ql_surf[2] = pl[2];
                pen = r_p + d_side;
            }
        }
    } else if (d2 > EPS_PIVOT) {
        real_t d = r_sqrt(d2);
        if (d >= r_p) return false;
        real_t inv_d = R(1.0) / d;
        nl[0] = dl[0] * inv_d; nl[1] = dl[1] * inv_d; nl[2] = dl[2] * inv_d;
        pen = r_p - d;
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
        pen = r_p + pk;
    }

    n_out[0] = R_m[0] * nl[0] + R_m[1] * nl[1] + R_m[2] * nl[2];
    n_out[1] = R_m[3] * nl[0] + R_m[4] * nl[1] + R_m[5] * nl[2];
    n_out[2] = R_m[6] * nl[0] + R_m[7] * nl[1] + R_m[8] * nl[2];

    p_surf[0] = box_p[0] + R_m[0] * ql_surf[0] + R_m[1] * ql_surf[1] + R_m[2] * ql_surf[2];
    p_surf[1] = box_p[1] + R_m[3] * ql_surf[0] + R_m[4] * ql_surf[1] + R_m[5] * ql_surf[2];
    p_surf[2] = box_p[2] + R_m[6] * ql_surf[0] + R_m[7] * ql_surf[1] + R_m[8] * ql_surf[2];
    *pen_out = pen;

    real_t ax_x[3] = {R_m[0], R_m[3], R_m[6]};
    real_t ax_dn = dot3(ax_x, n_out);
    real_t tx_raw[3] = {ax_x[0] - ax_dn * n_out[0], ax_x[1] - ax_dn * n_out[1], ax_x[2] - ax_dn * n_out[2]};
    real_t tx_mag = norm3(tx_raw);
    if (tx_mag > R(1e-4)) {
        real_t inv_tx = R(1.0) / tx_mag;
        tx_out[0] = tx_raw[0] * inv_tx;
        tx_out[1] = tx_raw[1] * inv_tx;
        tx_out[2] = tx_raw[2] * inv_tx;
        cross3(n_out, tx_out, ty_out);
        *has_x_tan_out = true;
    } else {
        real_t ax_y[3] = {R_m[1], R_m[4], R_m[7]};
        real_t ay_dn = dot3(ax_y, n_out);
        real_t ty_raw[3] = {ax_y[0] - ay_dn * n_out[0], ax_y[1] - ay_dn * n_out[1], ax_y[2] - ay_dn * n_out[2]};
        unit3(ty_raw, ty_out);
        cross3(ty_out, n_out, tx_out);
        *has_x_tan_out = false;
    }
    return true;
}

__device__ __forceinline__ void grass_accum_body_wrench(
    real_t* __restrict__ body_wrench,
    int b_idx,
    const real_t bx[3],
    const real_t p_hit[3],
    const real_t F_to_body[3]
) {
    if (body_wrench == nullptr || b_idx < 0) return;
    real_t r_lev[3] = {p_hit[0] - bx[0], p_hit[1] - bx[1], p_hit[2] - bx[2]};
    real_t tau[3];
    cross3(r_lev, F_to_body, tau);
    real_t* dst = body_wrench + b_idx * 6;
    atomic_add_real(dst + 0, F_to_body[0]);
    atomic_add_real(dst + 1, F_to_body[1]);
    atomic_add_real(dst + 2, F_to_body[2]);
    atomic_add_real(dst + 3, tau[0]);
    atomic_add_real(dst + 4, tau[1]);
    atomic_add_real(dst + 5, tau[2]);
}

// Kernel 1: Root-mat viscoelastic + plastic Bekker-Wong soil substrate contact & rebound
extern "C" __global__ void grass_rootmat_soil_kernel(
    int B, int nx_s, int ny_s,
    real_t ox_s, real_t oy_s, real_t dx_s, real_t dy_s, real_t z0,
    real_t dt_sub, real_t dt_wrench,
    real_t bw_k, real_t bw_n, real_t soil_damp,
    real_t soil_col_mass_per_m2, real_t mat_k_restore, real_t mat_damp,
    real_t plastic_yield_m, real_t plastic_ratio, real_t max_sink_m,
    int N_b, int N_box, int has_box_aniso, real_t soil_mu,
    int N_sc, real_t strip_mu,
    const real_t* __restrict__ body_x,
    const real_t* __restrict__ body_v,
    const real_t* __restrict__ box_p,
    const real_t* __restrict__ box_q,
    const real_t* __restrict__ box_h,
    const int* __restrict__ box_owner,
    const real_t* __restrict__ box_aniso_mu,
    const real_t* __restrict__ box_aabb,
    const real_t* __restrict__ sc_a,
    const real_t* __restrict__ sc_b,
    const real_t* __restrict__ sc_r,
    const int* __restrict__ sc_oa,
    const int* __restrict__ sc_ob,
    const real_t* __restrict__ sc_u0,
    const real_t* __restrict__ sc_u1,
    const real_t* __restrict__ strip_aabb,
    real_t* __restrict__ soil_z,
    real_t* __restrict__ soil_vz,
    real_t* __restrict__ soil_pl,
    real_t* __restrict__ body_wrench
) {
    int n_cells = nx_s * ny_s;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * n_cells) return;
    int e = idx / n_cells;
    int c_id = idx - e * n_cells;
    int ix = c_id / ny_s;
    int iy = c_id - ix * ny_s;

    real_t xc = ox_s + ((real_t)ix + R(0.5)) * dx_s;
    real_t yc = oy_s + ((real_t)iy + R(0.5)) * dy_s;
    real_t dA = dx_s * dy_s;

    real_t zs = soil_z[idx];
    real_t vzs = soil_vz[idx];
    real_t spl = soil_pl[idx];
    real_t z_eq = z0 - spl;

    bool near_boxes = (N_box > 0 && box_p != nullptr && body_x != nullptr && body_v != nullptr);
    if (near_boxes && box_aabb != nullptr) {
        const real_t* ab = box_aabb + e * 6;
        if (xc < ab[0] - dx_s || xc > ab[3] + dx_s ||
            yc < ab[1] - dy_s || yc > ab[4] + dy_s) {
            near_boxes = false;
        }
    }

    real_t w_avg_scale = dt_sub / r_max(dt_wrench, R(1e-12));
    real_t lowest_dep_z = z_eq;
    bool loaded = false;

    if (near_boxes) {
        for (int k = 0; k < N_box; ++k) {
            int owner = (box_owner != nullptr) ? box_owner[k] : -1;
            if (owner < 0 || owner >= N_b) continue;
            int k_idx = e * N_box + k;
            const real_t* bp = box_p + k_idx * 3;
            const real_t* bh = box_h + k * 3;
            real_t r_bound = bh[0] + bh[1] + bh[2] + R(0.005);
            if (r_abs(xc - bp[0]) > r_bound || r_abs(yc - bp[1]) > r_bound) continue;

            real_t n_out[3], p_surf[3], tx[3], ty[3];
            real_t pen = R(0.0);
            bool x_tan = true;
            if (!grass_obb_lower_envelope_hit(
                    xc, yc, z_eq, bp, box_q + k_idx * 4, bh,
                    n_out, p_surf, &pen, tx, ty, &x_tan)) {
                continue;
            }
            if (pen <= R(0.0)) continue;

            int b_idx = e * N_b + owner;
            const real_t* bx = body_x + b_idx * 3;
            const real_t* bv = body_v + b_idx * 6;
            real_t r_lev[3] = {p_surf[0] - bx[0], p_surf[1] - bx[1], p_surf[2] - bx[2]};
            real_t wxr[3];
            cross3(bv + 3, r_lev, wxr);
            real_t vb[3] = {bv[0] + wxr[0], bv[1] + wxr[1], bv[2] + wxr[2]};
            // Soil velocity ~ (0, 0, vzs), relative velocity of soil wrt body:
            real_t vrel[3] = {-vb[0], -vb[1], vzs - vb[2]};
            real_t vn = dot3(vrel, n_out);

            real_t pen_eff = r_min(pen, max_sink_m);
            real_t press_bw = bw_k * pow(r_max(pen_eff, R(1e-7)), bw_n) - soil_damp * vn;
            real_t fn = r_max(R(0.0), press_bw * dA);
            if (fn <= R(0.0)) continue;

            loaded = true;
            real_t z_surf_hit = z_eq - pen_eff;
            if (z_surf_hit < lowest_dep_z) lowest_dep_z = z_surf_hit;
            if (pen_eff > plastic_yield_m) {
                real_t pl_cand = plastic_ratio * (pen_eff - plastic_yield_m);
                if (pl_cand > spl) spl = r_min(max_sink_m, pl_cand);
            }

            // Force acting ON the wheel OBB is -n_out * fn + opposing friction
            real_t n_to_body[3] = {-n_out[0], -n_out[1], -n_out[2]};
            real_t vt_s[3] = {vrel[0] - vn * n_out[0], vrel[1] - vn * n_out[1], vrel[2] - vn * n_out[2]};
            // Body relative slip wrt soil is -vt_s
            real_t vb_t[3] = {-vt_s[0], -vt_s[1], -vt_s[2]};

            real_t mu_x = soil_mu;
            real_t mu_y = soil_mu;
            if (has_box_aniso && box_aniso_mu != nullptr) {
                const real_t* am = box_aniso_mu + k_idx * 3;
                real_t ax_x_w[3] = {tx[0], tx[1], tx[2]};
                real_t vx_rel_b = dot3(vt_s, ax_x_w);
                mu_x = x_tan ? ((vx_rel_b >= R(0.0)) ? r_max(am[0], R(0.0)) : r_max(am[1], R(0.0))) : r_max(am[2], R(0.0));
                mu_y = r_max(am[2], R(0.0));
            }

            real_t vx_b = dot3(vb_t, tx);
            real_t vy_b = dot3(vb_t, ty);
            real_t k_vis_t = R(220.0) * fn;
            real_t fx_t = -k_vis_t * vx_b;
            real_t fy_t = -k_vis_t * vy_b;
            real_t lx = mu_x * fn;
            real_t ly = mu_y * fn;
            grass_project_elliptic_cone_safe(fx_t, fy_t, lx, ly, fx_t, fy_t);

            // Attenuate discrete column-edge horizontal plowing on compliant root-mat while
            // preserving 100% vertical bearing and 100% anisotropic Coulomb tangential traction.
            real_t F_to_body[3] = {
                (fn * R(0.25) * n_to_body[0] + fx_t * tx[0] + fy_t * ty[0]) * w_avg_scale,
                (fn * R(0.25) * n_to_body[1] + fx_t * tx[1] + fy_t * ty[1]) * w_avg_scale,
                (fn * n_to_body[2] + fx_t * tx[2] + fy_t * ty[2]) * w_avg_scale
            };
            grass_accum_body_wrench(body_wrench, b_idx, bx, p_surf, F_to_body);
        }
    }

    // Strip capsule safety contact against root-mat soil surface
    bool near_strips = (N_sc > 0 && sc_a != nullptr && sc_b != nullptr && body_x != nullptr && body_v != nullptr);
    if (near_strips && strip_aabb != nullptr) {
        const real_t* ab = strip_aabb + e * 6;
        if (xc < ab[0] - dx_s || xc > ab[3] + dx_s ||
            yc < ab[1] - dy_s || yc > ab[4] + dy_s) {
            near_strips = false;
        }
    }
    if (near_strips) {
        for (int c = 0; c < N_sc; ++c) {
            int oa = sc_oa[c], ob = sc_ob[c];
            if (oa < 0 || oa >= N_b || ob < 0 || ob >= N_b) continue;
            real_t rc = sc_r[c];
            if (rc <= R(0.0)) continue;
            int c_idx = e * N_sc + c;
            const real_t* ca = sc_a + c_idx * 3;
            const real_t* cb = sc_b + c_idx * 3;
            if (xc < r_min(ca[0], cb[0]) - rc || xc > r_max(ca[0], cb[0]) + rc ||
                yc < r_min(ca[1], cb[1]) - rc || yc > r_max(ca[1], cb[1]) + rc ||
                r_min(ca[2], cb[2]) - rc > z_eq) {
                continue;
            }
            real_t ab_v[3] = {cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]};
            real_t ap_v[3] = {xc - ca[0], yc - ca[1], z_eq - ca[2]};
            real_t ab2 = dot3(ab_v, ab_v);
            real_t u_seg = (ab2 > EPS_SAFE) ? r_clamp(dot3(ap_v, ab_v) / ab2, R(0.0), R(1.0)) : R(0.0);
            real_t closest[3] = {ca[0] + u_seg * ab_v[0], ca[1] + u_seg * ab_v[1], ca[2] + u_seg * ab_v[2]};
            real_t d_v[3] = {xc - closest[0], yc - closest[1], z_eq - closest[2]};
            real_t d2 = dot3(d_v, d_v);
            if (d2 >= rc * rc) continue;
            real_t dist = r_sqrt(d2);
            real_t n_to_body[3] = {
                (dist > EPS_PIVOT) ? (-d_v[0] / dist) : R(0.0),
                (dist > EPS_PIVOT) ? (-d_v[1] / dist) : R(0.0),
                (dist > EPS_PIVOT) ? (-d_v[2] / dist) : R(1.0)
            };
            real_t pen = r_min(rc - dist, max_sink_m);
            real_t u = sc_u0[c] + u_seg * (sc_u1[c] - sc_u0[c]);
            real_t wa = R(1.0) - u, wb = u;
            int ba_idx = e * N_b + oa, bb_idx = e * N_b + ob;
            const real_t* bxa = body_x + ba_idx * 3;
            const real_t* bva = body_v + ba_idx * 6;
            const real_t* bxb = body_x + bb_idx * 3;
            const real_t* bvb = body_v + bb_idx * 6;
            real_t ra_c[3] = {closest[0] - bxa[0], closest[1] - bxa[1], closest[2] - bxa[2]};
            real_t rb_c[3] = {closest[0] - bxb[0], closest[1] - bxb[1], closest[2] - bxb[2]};
            real_t wra[3], wrb[3];
            cross3(bva + 3, ra_c, wra); cross3(bvb + 3, rb_c, wrb);
            real_t v_cp[3] = {
                wa * (bva[0] + wra[0]) + wb * (bvb[0] + wrb[0]),
                wa * (bva[1] + wra[1]) + wb * (bvb[1] + wrb[1]),
                wa * (bva[2] + wra[2]) + wb * (bvb[2] + wrb[2])
            };
            real_t vn_b = dot3(v_cp, n_to_body) - vzs * n_to_body[2];
            real_t fn = r_max(R(0.0), (bw_k * pow(r_max(pen, R(1e-7)), bw_n) - soil_damp * vn_b) * dA);
            if (fn <= R(0.0)) continue;
            loaded = true;
            if (z_eq - pen < lowest_dep_z) lowest_dep_z = z_eq - pen;
            real_t vt_b[3] = {v_cp[0] - dot3(v_cp, n_to_body) * n_to_body[0], v_cp[1] - dot3(v_cp, n_to_body) * n_to_body[1], v_cp[2] - dot3(v_cp, n_to_body) * n_to_body[2]};
            real_t vt_mag = norm3(vt_b);
            real_t ft[3] = {R(0.0), R(0.0), R(0.0)};
            if (vt_mag > EPS_PIVOT && strip_mu > R(0.0)) {
                real_t ft_mag = r_min(strip_mu * fn, R(150.0) * fn * vt_mag);
                real_t sc = -ft_mag / vt_mag;
                ft[0] = sc * vt_b[0]; ft[1] = sc * vt_b[1]; ft[2] = sc * vt_b[2];
            }
            real_t F_tot[3] = {
                (fn * n_to_body[0] + ft[0]) * w_avg_scale,
                (fn * n_to_body[1] + ft[1]) * w_avg_scale,
                (fn * n_to_body[2] + ft[2]) * w_avg_scale
            };
            real_t Fa[3] = {wa * F_tot[0], wa * F_tot[1], wa * F_tot[2]};
            real_t Fb[3] = {wb * F_tot[0], wb * F_tot[1], wb * F_tot[2]};
            grass_accum_body_wrench(body_wrench, ba_idx, bxa, closest, Fa);
            grass_accum_body_wrench(body_wrench, bb_idx, bxb, closest, Fb);
        }
    }

    real_t z_target = loaded ? lowest_dep_z : (z0 - spl);
    real_t inv_mc = R(1.0) / r_max(soil_col_mass_per_m2, EPS_SAFE);
    real_t f_mat = mat_k_restore * (z_target - zs);
    real_t vz_new = (vzs + dt_sub * f_mat * inv_mc) / (R(1.0) + dt_sub * (mat_damp * inv_mc));
    real_t zs_new = r_clamp(zs + dt_sub * vz_new, z0 - max_sink_m, z0 + R(0.002));
    if (loaded && zs_new > lowest_dep_z) {
        zs_new = lowest_dep_z;
        vz_new = R(0.0);
    }

    soil_z[idx] = zs_new;
    soil_vz[idx] = vz_new;
    soil_pl[idx] = spl;
}

// Kernel 2: Cosserat / Euler-Bernoulli 3D Grass Blade Canopy (Exact S^2 + Virtual Work + Two-Way Contact)
extern "C" __global__ void grass_blades_kernel(
    int B, int N,
    real_t dt_sub, real_t dt_wrench,
    int nx_s, int ny_s,
    real_t ox_s, real_t oy_s, real_t inv_dx_s, real_t inv_dy_s, real_t z0,
    real_t blade_radius, real_t blade_mass_kg,
    real_t hinge_damp_ratio,
    real_t k_contact, real_t c_contact, real_t mu_stem,
    real_t plastic_yield_rad, real_t plastic_gain, real_t plastic_max_frac,
    real_t max_tilt_rad,
    int has_ext_tip,
    const real_t* __restrict__ ext_tip_force,
    const real_t* __restrict__ root_xy,
    const real_t* __restrict__ blade_len,
    const real_t* __restrict__ blade_ei,
    const real_t* __restrict__ dpsi_nat,
    const real_t* __restrict__ soil_z,
    int N_b, int N_c, int N_box, int N_sc,
    const real_t* __restrict__ body_x,
    const real_t* __restrict__ body_v,
    const real_t* __restrict__ body_r,
    const real_t* __restrict__ cap_a,
    const real_t* __restrict__ cap_b,
    const real_t* __restrict__ cap_r,
    const int* __restrict__ cap_owner,
    const real_t* __restrict__ box_p,
    const real_t* __restrict__ box_q,
    const real_t* __restrict__ box_h,
    const int* __restrict__ box_owner,
    const real_t* __restrict__ box_aabb,
    const real_t* __restrict__ sc_a,
    const real_t* __restrict__ sc_b,
    const real_t* __restrict__ sc_r,
    const int* __restrict__ sc_oa,
    const int* __restrict__ sc_ob,
    const real_t* __restrict__ sc_u0,
    const real_t* __restrict__ sc_u1,
    const real_t* __restrict__ strip_aabb,
    real_t* __restrict__ dpsi,
    real_t* __restrict__ dpsi_dot,
    real_t* __restrict__ dpsi_pl,
    real_t* __restrict__ body_wrench
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int i = idx - e * N;

    real_t rx = root_xy[i * 2 + 0];
    real_t ry = root_xy[i * 2 + 1];
    real_t rz = grass_query_soil_z(rx, ry, e, nx_s, ny_s, ox_s, oy_s, inv_dx_s, inv_dy_s, z0, soil_z);
    real_t L = blade_len[i];
    real_t l_seg = L / (real_t)GRASS_M;
    real_t ei = blade_ei[i];

    // Forward kinematics along M segments
    real_t px[GRASS_M + 1][3];
    real_t vx[GRASS_M + 1][3];
    real_t J0[GRASS_M][3];
    real_t J1[GRASS_M][3];
    real_t F_node[GRASS_M + 1][3];

    px[0][0] = rx; px[0][1] = ry; px[0][2] = rz;
    vx[0][0] = R(0.0); vx[0][1] = R(0.0); vx[0][2] = R(0.0);

    real_t psi_x = R(0.0), psi_y = R(0.0);
    real_t psid_x = R(0.0), psid_y = R(0.0);
    int state_base = idx * GRASS_M * 2;
    int nat_base = i * GRASS_M * 2;

    #pragma unroll
    for (int k = 0; k < GRASS_M; ++k) {
        real_t dpx = dpsi[state_base + k * 2 + 0];
        real_t dpy = dpsi[state_base + k * 2 + 1];
        real_t dpvx = dpsi_dot[state_base + k * 2 + 0];
        real_t dpvy = dpsi_dot[state_base + k * 2 + 1];
        psi_x += dpx; psi_y += dpy;
        psid_x += dpvx; psid_y += dpvy;

        real_t tk[3];
        grass_exp_s2(psi_x, psi_y, tk, J0[k], J1[k]);
        px[k + 1][0] = px[k][0] + l_seg * tk[0];
        px[k + 1][1] = px[k][1] + l_seg * tk[1];
        px[k + 1][2] = px[k][2] + l_seg * tk[2];

        vx[k + 1][0] = vx[k][0] + l_seg * (J0[k][0] * psid_x + J1[k][0] * psid_y);
        vx[k + 1][1] = vx[k][1] + l_seg * (J0[k][1] * psid_x + J1[k][1] * psid_y);
        vx[k + 1][2] = vx[k][2] + l_seg * (J0[k][2] * psid_x + J1[k][2] * psid_y);

        F_node[k + 1][0] = R(0.0);
        F_node[k + 1][1] = R(0.0);
        F_node[k + 1][2] = -(blade_mass_kg / (real_t)GRASS_M) * R(9.81);
    }

    if (has_ext_tip && ext_tip_force != nullptr) {
        F_node[GRASS_M][0] += ext_tip_force[idx * 3 + 0];
        F_node[GRASS_M][1] += ext_tip_force[idx * 3 + 1];
        F_node[GRASS_M][2] += ext_tip_force[idx * 3 + 2];
    }

    // Check blade bounding sphere [rx, ry, rz + 0.5*L] against robot/scene AABBs
    bool check_boxes = (N_box > 0 && box_p != nullptr && body_x != nullptr && body_v != nullptr);
    if (check_boxes && box_aabb != nullptr) {
        const real_t* ab = box_aabb + e * 6;
        if (rx + L + blade_radius < ab[0] || rx - L - blade_radius > ab[3] ||
            ry + L + blade_radius < ab[1] || ry - L - blade_radius > ab[4]) {
            check_boxes = false;
        }
    }
    bool check_strips = (N_sc > 0 && sc_a != nullptr && sc_b != nullptr && body_x != nullptr && body_v != nullptr);
    if (check_strips && strip_aabb != nullptr) {
        const real_t* ab = strip_aabb + e * 6;
        if (rx + L + blade_radius < ab[0] || rx - L - blade_radius > ab[3] ||
            ry + L + blade_radius < ab[1] || ry - L - blade_radius > ab[4]) {
            check_strips = false;
        }
    }

    real_t w_avg_scale = dt_sub / r_max(dt_wrench, R(1e-12));

    // Evaluate nodal contacts for nodes m = 1..GRASS_M
    for (int m = 1; m <= GRASS_M; ++m) {
        real_t pm[3] = {px[m][0], px[m][1], px[m][2]};
        real_t vm[3] = {vx[m][0], vx[m][1], vx[m][2]};

        // Soil surface non-penetration floor on blade node (prevents clipping underground)
        real_t z_loc = grass_query_soil_z(pm[0], pm[1], e, nx_s, ny_s, ox_s, oy_s, inv_dx_s, inv_dy_s, z0, soil_z);
        real_t pen_floor = (z_loc + R(0.001)) - pm[2];
        if (pen_floor > R(0.0)) {
            F_node[m][2] += r_max(R(0.0), k_contact * pen_floor - c_contact * vm[2]);
        }

        // Spheres (N_b)
        if (N_b > 0 && body_r != nullptr && body_x != nullptr && body_v != nullptr) {
            for (int b = 0; b < N_b; ++b) {
                int b_idx = e * N_b + b;
                real_t rb = body_r[b_idx];
                if (rb <= R(0.0)) continue;
                const real_t* bx = body_x + b_idx * 3;
                real_t r_sum = rb + blade_radius;
                real_t d_v[3] = {pm[0] - bx[0], pm[1] - bx[1], pm[2] - bx[2]};
                real_t d2 = dot3(d_v, d_v);
                if (d2 >= r_sum * r_sum) continue;
                real_t dist = r_sqrt(d2);
                real_t n[3] = {
                    (dist > EPS_PIVOT) ? (d_v[0] / dist) : R(0.0),
                    (dist > EPS_PIVOT) ? (d_v[1] / dist) : R(0.0),
                    (dist > EPS_PIVOT) ? (d_v[2] / dist) : R(1.0)
                };
                real_t pen = r_min(r_sum - dist, r_sum);
                const real_t* bv = body_v + b_idx * 6;
                real_t p_surf[3] = {bx[0] + rb * n[0], bx[1] + rb * n[1], bx[2] + rb * n[2]};
                real_t r_lev[3] = {p_surf[0] - bx[0], p_surf[1] - bx[1], p_surf[2] - bx[2]};
                real_t wxr[3]; cross3(bv + 3, r_lev, wxr);
                real_t v_b[3] = {bv[0] + wxr[0], bv[1] + wxr[1], bv[2] + wxr[2]};
                real_t vrel[3] = {vm[0] - v_b[0], vm[1] - v_b[1], vm[2] - v_b[2]};
                real_t vn = dot3(vrel, n);
                real_t fn = r_max(R(0.0), k_contact * pen - c_contact * vn);
                if (fn <= R(0.0)) continue;
                real_t vt[3] = {vrel[0] - vn * n[0], vrel[1] - vn * n[1], vrel[2] - vn * n[2]};
                real_t vt_mag = norm3(vt);
                real_t F_c[3] = {fn * n[0], fn * n[1], fn * n[2]};
                if (vt_mag > EPS_PIVOT && mu_stem > R(0.0)) {
                    real_t ft_mag = r_min(mu_stem * fn, c_contact * R(0.8) * vt_mag);
                    real_t sc = -ft_mag / vt_mag;
                    F_c[0] += sc * vt[0]; F_c[1] += sc * vt[1]; F_c[2] += sc * vt[2];
                }
                F_node[m][0] += F_c[0]; F_node[m][1] += F_c[1]; F_node[m][2] += F_c[2];
                real_t F_to_b[3] = {-F_c[0] * w_avg_scale, -F_c[1] * w_avg_scale, -F_c[2] * w_avg_scale};
                grass_accum_body_wrench(body_wrench, b_idx, bx, p_surf, F_to_b);
            }
        }

        // Capsules (N_c)
        if (N_c > 0 && cap_a != nullptr && cap_b != nullptr && body_x != nullptr && body_v != nullptr) {
            for (int c = 0; c < N_c; ++c) {
                int owner = cap_owner[c];
                if (owner < 0 || owner >= N_b) continue;
                real_t rc = cap_r[c];
                if (rc <= R(0.0)) continue;
                int c_idx = e * N_c + c;
                const real_t* ca = cap_a + c_idx * 3;
                const real_t* cb = cap_b + c_idx * 3;
                real_t ab[3] = {cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]};
                real_t ap[3] = {pm[0] - ca[0], pm[1] - ca[1], pm[2] - ca[2]};
                real_t ab2 = dot3(ab, ab);
                real_t u = (ab2 > EPS_SAFE) ? r_clamp(dot3(ap, ab) / ab2, R(0.0), R(1.0)) : R(0.0);
                real_t closest[3] = {ca[0] + u * ab[0], ca[1] + u * ab[1], ca[2] + u * ab[2]};
                real_t r_sum = rc + blade_radius;
                real_t d_v[3] = {pm[0] - closest[0], pm[1] - closest[1], pm[2] - closest[2]};
                real_t d2 = dot3(d_v, d_v);
                if (d2 >= r_sum * r_sum) continue;
                real_t dist = r_sqrt(d2);
                real_t n[3] = {
                    (dist > EPS_PIVOT) ? (d_v[0] / dist) : R(0.0),
                    (dist > EPS_PIVOT) ? (d_v[1] / dist) : R(0.0),
                    (dist > EPS_PIVOT) ? (d_v[2] / dist) : R(1.0)
                };
                real_t pen = r_min(r_sum - dist, r_sum);
                int b_idx = e * N_b + owner;
                const real_t* bx = body_x + b_idx * 3;
                const real_t* bv = body_v + b_idx * 6;
                real_t p_surf[3] = {closest[0] + rc * n[0], closest[1] + rc * n[1], closest[2] + rc * n[2]};
                real_t r_lev[3] = {p_surf[0] - bx[0], p_surf[1] - bx[1], p_surf[2] - bx[2]};
                real_t wxr[3]; cross3(bv + 3, r_lev, wxr);
                real_t v_b[3] = {bv[0] + wxr[0], bv[1] + wxr[1], bv[2] + wxr[2]};
                real_t vrel[3] = {vm[0] - v_b[0], vm[1] - v_b[1], vm[2] - v_b[2]};
                real_t vn = dot3(vrel, n);
                real_t fn = r_max(R(0.0), k_contact * pen - c_contact * vn);
                if (fn <= R(0.0)) continue;
                real_t vt[3] = {vrel[0] - vn * n[0], vrel[1] - vn * n[1], vrel[2] - vn * n[2]};
                real_t vt_mag = norm3(vt);
                real_t F_c[3] = {fn * n[0], fn * n[1], fn * n[2]};
                if (vt_mag > EPS_PIVOT && mu_stem > R(0.0)) {
                    real_t ft_mag = r_min(mu_stem * fn, c_contact * R(0.8) * vt_mag);
                    real_t sc = -ft_mag / vt_mag;
                    F_c[0] += sc * vt[0]; F_c[1] += sc * vt[1]; F_c[2] += sc * vt[2];
                }
                F_node[m][0] += F_c[0]; F_node[m][1] += F_c[1]; F_node[m][2] += F_c[2];
                real_t F_to_b[3] = {-F_c[0] * w_avg_scale, -F_c[1] * w_avg_scale, -F_c[2] * w_avg_scale};
                grass_accum_body_wrench(body_wrench, b_idx, bx, p_surf, F_to_b);
            }
        }

        // Wheel / Plate OBBs (N_box)
        if (check_boxes) {
            for (int k = 0; k < N_box; ++k) {
                int owner = (box_owner != nullptr) ? box_owner[k] : -1;
                if (owner < 0 || owner >= N_b) continue;
                int k_idx = e * N_box + k;
                const real_t* bp = box_p + k_idx * 3;
                const real_t* bh = box_h + k * 3;
                real_t r_bound = bh[0] + bh[1] + bh[2] + blade_radius;
                real_t dpx = pm[0] - bp[0], dpy = pm[1] - bp[1], dpz = pm[2] - bp[2];
                if (dpx * dpx + dpy * dpy + dpz * dpz >= r_bound * r_bound) continue;

                real_t n[3], p_surf[3], tx[3], ty[3];
                real_t pen = R(0.0);
                bool x_tan = true;
                if (!grass_obb_closest_hit(
                        pm, blade_radius, bp, box_q + k_idx * 4, bh,
                        n, p_surf, &pen, tx, ty, &x_tan)) {
                    continue;
                }
                if (pen <= R(0.0)) continue;

                int b_idx = e * N_b + owner;
                const real_t* bx = body_x + b_idx * 3;
                const real_t* bv = body_v + b_idx * 6;
                real_t r_lev[3] = {p_surf[0] - bx[0], p_surf[1] - bx[1], p_surf[2] - bx[2]};
                real_t wxr[3]; cross3(bv + 3, r_lev, wxr);
                real_t v_b[3] = {bv[0] + wxr[0], bv[1] + wxr[1], bv[2] + wxr[2]};
                real_t vrel[3] = {vm[0] - v_b[0], vm[1] - v_b[1], vm[2] - v_b[2]};
                real_t vn = dot3(vrel, n);
                real_t fn = r_max(R(0.0), k_contact * pen - c_contact * vn);
                if (fn <= R(0.0)) continue;

                real_t vt[3] = {vrel[0] - vn * n[0], vrel[1] - vn * n[1], vrel[2] - vn * n[2]};
                real_t vt_mag = norm3(vt);
                real_t F_c[3] = {fn * n[0], fn * n[1], fn * n[2]};
                const bool is_sphere = (bh[0] > R(0.0))
                    && (r_abs(bh[0] - bh[1]) <= R(1e-6) * r_max(bh[0], R(1.0)))
                    && (r_abs(bh[0] - bh[2]) <= R(1e-6) * r_max(bh[0], R(1.0)));
                const bool is_wheel_cyl = (!is_sphere) && (bh[2] >= bh[0]);
                if (vt_mag > EPS_PIVOT && mu_stem > R(0.0)) {
                    if (is_wheel_cyl && x_tan) {
                        // Directional elliptic Coulomb friction for free-rolling wheel cylinders:
                        // blade moving toward wheel +local_x (vt_x >= 0) corresponds to forward roll (-X).
                        real_t vt_x = dot3(vt, tx);
                        real_t vt_y = dot3(vt, ty);
                        real_t mu_x = (vt_x >= R(0.0)) ? (R(0.20) * mu_stem) : mu_stem;
                        real_t mu_y = mu_stem;
                        real_t kv_t = c_contact * R(0.8);
                        real_t fx_t = -kv_t * vt_x;
                        real_t fy_t = -kv_t * vt_y;
                        real_t lx = mu_x * fn;
                        real_t ly = mu_y * fn;
                        grass_project_elliptic_cone_safe(fx_t, fy_t, lx, ly, fx_t, fy_t);
                        F_c[0] += fx_t * tx[0] + fy_t * ty[0];
                        F_c[1] += fx_t * tx[1] + fy_t * ty[1];
                        F_c[2] += fx_t * tx[2] + fy_t * ty[2];
                    } else {
                        real_t ft_mag = r_min(mu_stem * fn, c_contact * R(0.8) * vt_mag);
                        real_t sc = -ft_mag / vt_mag;
                        F_c[0] += sc * vt[0]; F_c[1] += sc * vt[1]; F_c[2] += sc * vt[2];
                    }
                }
                F_node[m][0] += F_c[0]; F_node[m][1] += F_c[1]; F_node[m][2] += F_c[2];
                real_t F_to_b[3] = {-F_c[0] * w_avg_scale, -F_c[1] * w_avg_scale, -F_c[2] * w_avg_scale};
                grass_accum_body_wrench(body_wrench, b_idx, bx, p_surf, F_to_b);
            }
        }

        // Dual-owner spring-steel strip capsules (N_sc)
        if (check_strips) {
            for (int c = 0; c < N_sc; ++c) {
                int oa = sc_oa[c], ob = sc_ob[c];
                if (oa < 0 || oa >= N_b || ob < 0 || ob >= N_b) continue;
                real_t rc = sc_r[c];
                if (rc <= R(0.0)) continue;
                int c_idx = e * N_sc + c;
                const real_t* ca = sc_a + c_idx * 3;
                const real_t* cb = sc_b + c_idx * 3;
                real_t r_sum = rc + blade_radius;
                if (pm[0] < r_min(ca[0], cb[0]) - r_sum || pm[0] > r_max(ca[0], cb[0]) + r_sum ||
                    pm[1] < r_min(ca[1], cb[1]) - r_sum || pm[1] > r_max(ca[1], cb[1]) + r_sum ||
                    pm[2] < r_min(ca[2], cb[2]) - r_sum || pm[2] > r_max(ca[2], cb[2]) + r_sum) {
                    continue;
                }
                real_t ab[3] = {cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]};
                real_t ap[3] = {pm[0] - ca[0], pm[1] - ca[1], pm[2] - ca[2]};
                real_t ab2 = dot3(ab, ab);
                real_t u_seg = (ab2 > EPS_SAFE) ? r_clamp(dot3(ap, ab) / ab2, R(0.0), R(1.0)) : R(0.0);
                real_t closest[3] = {ca[0] + u_seg * ab[0], ca[1] + u_seg * ab[1], ca[2] + u_seg * ab[2]};
                real_t d_v[3] = {pm[0] - closest[0], pm[1] - closest[1], pm[2] - closest[2]};
                real_t d2 = dot3(d_v, d_v);
                if (d2 >= r_sum * r_sum) continue;

                real_t dist = r_sqrt(d2);
                real_t n[3] = {
                    (dist > EPS_PIVOT) ? (d_v[0] / dist) : R(0.0),
                    (dist > EPS_PIVOT) ? (d_v[1] / dist) : R(0.0),
                    (dist > EPS_PIVOT) ? (d_v[2] / dist) : R(1.0)
                };
                real_t pen = r_min(r_sum - dist, r_sum);
                real_t u = sc_u0[c] + u_seg * (sc_u1[c] - sc_u0[c]);
                real_t wa = R(1.0) - u, wb = u;
                int ba_idx = e * N_b + oa, bb_idx = e * N_b + ob;
                const real_t* bxa = body_x + ba_idx * 3;
                const real_t* bva = body_v + ba_idx * 6;
                const real_t* bxb = body_x + bb_idx * 3;
                const real_t* bvb = body_v + bb_idx * 6;
                real_t ra_c[3] = {closest[0] - bxa[0], closest[1] - bxa[1], closest[2] - bxa[2]};
                real_t rb_c[3] = {closest[0] - bxb[0], closest[1] - bxb[1], closest[2] - bxb[2]};
                real_t wra[3], wrb[3];
                cross3(bva + 3, ra_c, wra); cross3(bvb + 3, rb_c, wrb);
                real_t v_cp[3] = {
                    wa * (bva[0] + wra[0]) + wb * (bvb[0] + wrb[0]),
                    wa * (bva[1] + wra[1]) + wb * (bvb[1] + wrb[1]),
                    wa * (bva[2] + wra[2]) + wb * (bvb[2] + wrb[2])
                };
                real_t vrel[3] = {vm[0] - v_cp[0], vm[1] - v_cp[1], vm[2] - v_cp[2]};
                real_t vn = dot3(vrel, n);
                real_t fn = r_max(R(0.0), k_contact * pen - c_contact * vn);
                if (fn <= R(0.0)) continue;
                real_t vt[3] = {vrel[0] - vn * n[0], vrel[1] - vn * n[1], vrel[2] - vn * n[2]};
                real_t vt_mag = norm3(vt);
                real_t F_c[3] = {fn * n[0], fn * n[1], fn * n[2]};
                if (vt_mag > EPS_PIVOT && mu_stem > R(0.0)) {
                    real_t ft_mag = r_min(mu_stem * fn, c_contact * R(0.8) * vt_mag);
                    real_t sc = -ft_mag / vt_mag;
                    F_c[0] += sc * vt[0]; F_c[1] += sc * vt[1]; F_c[2] += sc * vt[2];
                }
                F_node[m][0] += F_c[0]; F_node[m][1] += F_c[1]; F_node[m][2] += F_c[2];
                real_t F_neg[3] = {-F_c[0] * w_avg_scale, -F_c[1] * w_avg_scale, -F_c[2] * w_avg_scale};
                real_t Fa[3] = {wa * F_neg[0], wa * F_neg[1], wa * F_neg[2]};
                real_t Fb[3] = {wb * F_neg[0], wb * F_neg[1], wb * F_neg[2]};
                grass_accum_body_wrench(body_wrench, ba_idx, bxa, closest, Fa);
                grass_accum_body_wrench(body_wrench, bb_idx, bxb, closest, Fb);
            }
        }
    }

    // Exact principle of virtual work: Q_j = sum_{k >= j} l_seg * J_k^T * (sum_{m >= k+1} F_m)
    real_t Qx[GRASS_M], Qy[GRASS_M];
    real_t Rf[3] = {R(0.0), R(0.0), R(0.0)};
    real_t acc_qx = R(0.0), acc_qy = R(0.0);
    for (int k = GRASS_M - 1; k >= 0; --k) {
        Rf[0] += F_node[k + 1][0];
        Rf[1] += F_node[k + 1][1];
        Rf[2] += F_node[k + 1][2];
        acc_qx += l_seg * (J0[k][0] * Rf[0] + J0[k][1] * Rf[1] + J0[k][2] * Rf[2]);
        acc_qy += l_seg * (J1[k][0] * Rf[0] + J1[k][1] * Rf[1] + J1[k][2] * Rf[2]);
        Qx[k] = acc_qx;
        Qy[k] = acc_qy;
    }

    // Gauss-midpoint calibrated discrete bending stiffness + implicit backward-Euler hinge step
    real_t eta_m = R(1.0) + R(0.5) / ((real_t)GRASS_M * (real_t)GRASS_M);
    real_t k_int = eta_m * ei / r_max(l_seg, EPS_SAFE);
    real_t m_node = blade_mass_kg / (real_t)GRASS_M;

    real_t cum_x = R(0.0), cum_y = R(0.0);
    #pragma unroll
    for (int k = 0; k < GRASS_M; ++k) {
        real_t kj = (k == 0) ? (R(2.0) * k_int) : k_int;
        real_t rem = (real_t)(GRASS_M - k);
        real_t Ij = r_max(m_node * l_seg * l_seg * (rem * rem * rem) / R(3.0), R(4e-9));
        real_t cj = R(2.0) * hinge_damp_ratio * r_sqrt(kj * Ij);

        real_t dpx = dpsi[state_base + k * 2 + 0];
        real_t dpy = dpsi[state_base + k * 2 + 1];
        real_t dpvx = dpsi_dot[state_base + k * 2 + 0];
        real_t dpvy = dpsi_dot[state_base + k * 2 + 1];
        real_t natx = dpsi_nat[nat_base + k * 2 + 0];
        real_t naty = dpsi_nat[nat_base + k * 2 + 1];
        real_t plx = dpsi_pl[state_base + k * 2 + 0];
        real_t ply = dpsi_pl[state_base + k * 2 + 1];

        real_t ex = dpx - natx - plx;
        real_t ey = dpy - naty - ply;
        real_t inv_I = R(1.0) / Ij;
        real_t denom = R(1.0) + dt_sub * inv_I * (cj + dt_sub * kj);

        real_t nvx = (dpvx + dt_sub * inv_I * (Qx[k] - kj * ex)) / denom;
        real_t nvy = (dpvy + dt_sub * inv_I * (Qy[k] - kj * ey)) / denom;
        nvx = r_isfinite(nvx) ? r_clamp(nvx, R(-45.0), R(45.0)) : R(0.0);
        nvy = r_isfinite(nvy) ? r_clamp(nvy, R(-45.0), R(45.0)) : R(0.0);
        real_t npx = dpx + dt_sub * nvx;
        real_t npy = dpy + dt_sub * nvy;
        if (!r_isfinite(npx)) npx = natx;
        if (!r_isfinite(npy)) npy = naty;

        // Mild plastic creasing past yield threshold (capped so grass rebounds strongly behind wheels)
        if (plastic_gain > R(0.0)) {
            real_t defx = npx - natx;
            real_t defy = npy - naty;
            real_t def_mag = r_sqrt(defx * defx + defy * defy);
            real_t yield_k = plastic_yield_rad / (real_t)GRASS_M;
            if (def_mag > yield_k && def_mag > EPS_SAFE) {
                real_t target_pl_mag = r_min(plastic_max_frac * def_mag, (def_mag - yield_k) * R(0.45));
                real_t tx_pl = target_pl_mag * (defx / def_mag);
                real_t ty_pl = target_pl_mag * (defy / def_mag);
                real_t alpha_pl = r_min(R(1.0), plastic_gain * dt_sub);
                plx += alpha_pl * (tx_pl - plx);
                ply += alpha_pl * (ty_pl - ply);
                dpsi_pl[state_base + k * 2 + 0] = plx;
                dpsi_pl[state_base + k * 2 + 1] = ply;
            }
        }

        // Prevent cumulative blade angle from folding below horizontal ground
        real_t next_cx = cum_x + npx;
        real_t next_cy = cum_y + npy;
        real_t next_mag = r_sqrt(next_cx * next_cx + next_cy * next_cy);
        if (next_mag > max_tilt_rad && next_mag > EPS_SAFE) {
            real_t sc = max_tilt_rad / next_mag;
            next_cx *= sc; next_cy *= sc;
            npx = next_cx - cum_x;
            npy = next_cy - cum_y;
            nvx *= R(0.4); nvy *= R(0.4);
        }
        cum_x = next_cx; cum_y = next_cy;

        dpsi[state_base + k * 2 + 0] = npx;
        dpsi[state_base + k * 2 + 1] = npy;
        dpsi_dot[state_base + k * 2 + 0] = nvx;
        dpsi_dot[state_base + k * 2 + 1] = nvy;
    }
}

// Kernel 3: Low-register 64-thread register-resident multi-substep/multi-frame fused grass kernel.
// Eliminates global DRAM round-trips, hoists hinge integration constants outside the substep loop,
// uses scalar forward kinematics + symmetric 5-entry Jacobian, and skips soil_z reads when flat.
extern "C" __global__ __launch_bounds__(64, 4) void grass_blades_fused_kernel(
    int B, int N, int n_sub_inner,
    real_t dt_sub,
    int nx_s, int ny_s,
    real_t ox_s, real_t oy_s, real_t inv_dx_s, real_t inv_dy_s, real_t z0,
    real_t blade_mass_kg,
    real_t hinge_damp_ratio,
    real_t k_contact, real_t c_contact,
    real_t plastic_yield_rad, real_t plastic_gain, real_t plastic_max_frac,
    real_t max_tilt_rad,
    int has_ext_tip,
    int soil_flat,
    const real_t* __restrict__ ext_tip_force,
    const real_t* __restrict__ root_xy,
    const real_t* __restrict__ blade_len,
    const real_t* __restrict__ blade_ei,
    const real_t* __restrict__ dpsi_nat,
    const real_t* __restrict__ soil_z,
    real_t* __restrict__ dpsi,
    real_t* __restrict__ dpsi_dot,
    real_t* __restrict__ dpsi_pl
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * N) return;
    int e = idx / N;
    int i = idx - e * N;

    real_t rx = root_xy[i * 2 + 0];
    real_t ry = root_xy[i * 2 + 1];
    real_t rz = soil_flat ? z0 : grass_query_soil_z(rx, ry, e, nx_s, ny_s, ox_s, oy_s, inv_dx_s, inv_dy_s, z0, soil_z);
    real_t L = blade_len[i];
    real_t l_seg = L / (real_t)GRASS_M;
    real_t ei = blade_ei[i];

    int state_base = idx * GRASS_M * 2;
    int nat_base = i * GRASS_M * 2;

    real_t dp_x[GRASS_M], dp_y[GRASS_M];
    real_t dv_x[GRASS_M], dv_y[GRASS_M];
    real_t pl_x[GRASS_M], pl_y[GRASS_M];

    #pragma unroll
    for (int k = 0; k < GRASS_M; ++k) {
        dp_x[k] = dpsi[state_base + k * 2 + 0];
        dp_y[k] = dpsi[state_base + k * 2 + 1];
        dv_x[k] = dpsi_dot[state_base + k * 2 + 0];
        dv_y[k] = dpsi_dot[state_base + k * 2 + 1];
        pl_x[k] = dpsi_pl[state_base + k * 2 + 0];
        pl_y[k] = dpsi_pl[state_base + k * 2 + 1];
    }

    real_t f_ext0 = R(0.0), f_ext1 = R(0.0), f_ext2 = R(0.0);
    if (has_ext_tip && ext_tip_force != nullptr) {
        f_ext0 = ext_tip_force[idx * 3 + 0];
        f_ext1 = ext_tip_force[idx * 3 + 1];
        f_ext2 = ext_tip_force[idx * 3 + 2];
    }

    real_t eta_m = R(1.0) + R(0.5) / ((real_t)GRASS_M * (real_t)GRASS_M);
    real_t k_int = eta_m * ei / r_max(l_seg, EPS_SAFE);
    real_t m_node = blade_mass_kg / (real_t)GRASS_M;
    real_t yield_k = plastic_yield_rad / (real_t)GRASS_M;
    real_t alpha_pl = r_min(R(1.0), plastic_gain * dt_sub);
    bool do_plastic = (plastic_gain > R(0.0));

    // Hoist loop-invariant hinge stiffness / damping / implicit Euler factors out of the substep loop
    real_t v_fac[GRASS_M], q_fac[GRASS_M];
    #pragma unroll
    for (int k = 0; k < GRASS_M; ++k) {
        real_t kj = (k == 0) ? (R(2.0) * k_int) : k_int;
        real_t rem = (real_t)(GRASS_M - k);
        real_t Ij = r_max(m_node * l_seg * l_seg * (rem * rem * rem) / R(3.0), R(4e-9));
        real_t cj = R(2.0) * hinge_damp_ratio * r_sqrt(kj * Ij);
        real_t inv_I = R(1.0) / Ij;
        real_t vf = R(1.0) / (R(1.0) + dt_sub * inv_I * (cj + dt_sub * kj));
        v_fac[k] = vf;
        q_fac[k] = (dt_sub * inv_I) * vf;
    }

    for (int sub = 0; sub < n_sub_inner; ++sub) {
        real_t j00[GRASS_M], j01[GRASS_M], j11[GRASS_M], j02[GRASS_M], j12[GRASS_M];
        real_t Fz_node[GRASS_M];

        real_t px_c = rx, py_c = ry, pz_c = rz, vz_c = R(0.0);
        real_t psi_x = R(0.0), psi_y = R(0.0);
        real_t psid_x = R(0.0), psid_y = R(0.0);

        #pragma unroll
        for (int k = 0; k < GRASS_M; ++k) {
            psi_x += dp_x[k]; psi_y += dp_y[k];
            psid_x += dv_x[k]; psid_y += dv_y[k];

            real_t tk[3], J0k[3], J1k[3];
            grass_exp_s2(psi_x, psi_y, tk, J0k, J1k);
            j00[k] = J0k[0];
            j01[k] = J0k[1];
            j11[k] = J1k[1];
            j02[k] = J0k[2];
            j12[k] = J1k[2];

            px_c += l_seg * tk[0];
            py_c += l_seg * tk[1];
            pz_c += l_seg * tk[2];
            vz_c += l_seg * (J0k[2] * psid_x + J1k[2] * psid_y);

            real_t z_loc = soil_flat ? z0 : grass_query_soil_z(
                px_c, py_c, e, nx_s, ny_s, ox_s, oy_s, inv_dx_s, inv_dy_s, z0, soil_z
            );
            real_t pen_floor = (z_loc + R(0.001)) - pz_c;
            Fz_node[k] = (pen_floor > R(0.0)) ? r_max(R(0.0), k_contact * pen_floor - c_contact * vz_c) : R(0.0);
        }

        real_t Qx[GRASS_M], Qy[GRASS_M];
        real_t Rf0 = f_ext0, Rf1 = f_ext1, Rf2 = f_ext2;
        real_t acc_qx = R(0.0), acc_qy = R(0.0);
        for (int k = GRASS_M - 1; k >= 0; --k) {
            Rf2 += Fz_node[k] - m_node * R(9.81);
            acc_qx += l_seg * (j00[k] * Rf0 + j01[k] * Rf1 + j02[k] * Rf2);
            acc_qy += l_seg * (j01[k] * Rf0 + j11[k] * Rf1 + j12[k] * Rf2);
            Qx[k] = acc_qx;
            Qy[k] = acc_qy;
        }

        real_t cum_x = R(0.0), cum_y = R(0.0);
        #pragma unroll
        for (int k = 0; k < GRASS_M; ++k) {
            real_t kj = (k == 0) ? (R(2.0) * k_int) : k_int;
            real_t natx = dpsi_nat[nat_base + k * 2 + 0];
            real_t naty = dpsi_nat[nat_base + k * 2 + 1];
            real_t ex = dp_x[k] - natx - pl_x[k];
            real_t ey = dp_y[k] - naty - pl_y[k];

            real_t nvx = dv_x[k] * v_fac[k] + q_fac[k] * (Qx[k] - kj * ex);
            real_t nvy = dv_y[k] * v_fac[k] + q_fac[k] * (Qy[k] - kj * ey);
            nvx = r_isfinite(nvx) ? r_clamp(nvx, R(-45.0), R(45.0)) : R(0.0);
            nvy = r_isfinite(nvy) ? r_clamp(nvy, R(-45.0), R(45.0)) : R(0.0);
            real_t npx = dp_x[k] + dt_sub * nvx;
            real_t npy = dp_y[k] + dt_sub * nvy;
            if (!r_isfinite(npx)) npx = natx;
            if (!r_isfinite(npy)) npy = naty;

            if (do_plastic) {
                real_t defx = npx - natx;
                real_t defy = npy - naty;
                real_t def_mag = r_sqrt(defx * defx + defy * defy);
                if (def_mag > yield_k && def_mag > EPS_SAFE) {
                    real_t target_pl_mag = r_min(plastic_max_frac * def_mag, (def_mag - yield_k) * R(0.45));
                    real_t inv_dm = target_pl_mag / def_mag;
                    pl_x[k] += alpha_pl * (defx * inv_dm - pl_x[k]);
                    pl_y[k] += alpha_pl * (defy * inv_dm - pl_y[k]);
                }
            }

            real_t next_cx = cum_x + npx;
            real_t next_cy = cum_y + npy;
            real_t next_mag = r_sqrt(next_cx * next_cx + next_cy * next_cy);
            if (next_mag > max_tilt_rad && next_mag > EPS_SAFE) {
                real_t sc = max_tilt_rad / next_mag;
                next_cx *= sc; next_cy *= sc;
                npx = next_cx - cum_x;
                npy = next_cy - cum_y;
                nvx *= R(0.4); nvy *= R(0.4);
            }
            cum_x = next_cx; cum_y = next_cy;
            dp_x[k] = npx; dp_y[k] = npy;
            dv_x[k] = nvx; dv_y[k] = nvy;
        }
    }

    #pragma unroll
    for (int k = 0; k < GRASS_M; ++k) {
        dpsi[state_base + k * 2 + 0] = dp_x[k];
        dpsi[state_base + k * 2 + 1] = dp_y[k];
        dpsi_dot[state_base + k * 2 + 0] = dv_x[k];
        dpsi_dot[state_base + k * 2 + 1] = dv_y[k];
        if (do_plastic) {
            dpsi_pl[state_base + k * 2 + 0] = pl_x[k];
            dpsi_pl[state_base + k * 2 + 1] = pl_y[k];
        }
    }
}
