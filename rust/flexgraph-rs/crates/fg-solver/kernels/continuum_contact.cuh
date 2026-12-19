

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


//@@FG_SDF_WORLD_QUERY@@


// Shared exact Newton's 3rd law rigid-body contact impulse helper (sphere or capsule)
// Computes contact impulse J applied TO the continuum node/particle (mass m_i) and
// returns equal-and-opposite impulse -J & torque r_b x (-J) for the rigid body.
__device__ __forceinline__ bool eval_rigid_contact_impulse(
    const real_t px[3], const real_t pv[3], real_t m_i, real_t r_i,
    const real_t bx[3], const real_t bv_lin[3], const real_t bv_ang[3],
    const real_t closest_axis[3], real_t r_b, real_t m_b,
    real_t dt, real_t mu, real_t restitution, real_t k_user, real_t c_user,
    real_t J_out[3], real_t r_lever[3]
) {
    real_t diff[3] = {px[0] - closest_axis[0], px[1] - closest_axis[1], px[2] - closest_axis[2]};
    real_t d2 = diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2];
    real_t r_sum = r_b + r_i;
    if (!r_isfinite(d2) || d2 >= r_sum * r_sum) return false;

    real_t d = r_sqrt(r_max(d2, R(0.0)));
    real_t n[3];
    if (d > EPS_SAFE) {
        real_t inv_d = R(1.0) / d;
        n[0] = diff[0] * inv_d;
        n[1] = diff[1] * inv_d;
        n[2] = diff[2] * inv_d;
    } else {
        n[0] = R(0.0); n[1] = R(0.0); n[2] = R(1.0);
    }
    real_t pen = r_sum - d;

    // Contact point on rigid body surface and lever arm from body center
    real_t pc[3] = {
        closest_axis[0] + r_b * n[0],
        closest_axis[1] + r_b * n[1],
        closest_axis[2] + r_b * n[2]
    };
    r_lever[0] = pc[0] - bx[0];
    r_lever[1] = pc[1] - bx[1];
    r_lever[2] = pc[2] - bx[2];

    // Surface velocity of rigid body at contact point: v_b = V + omega x r_lever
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
        // Penalty spring-damper capped cleanly to avoid explicit overshoot
        real_t k_cap = R(0.35) * m_eff / r_max(dt * dt, R(1e-12));
        real_t k_eff = r_min(k_user, k_cap);
        real_t c_eff = (c_user >= R(0.0)) ? r_min(c_user, R(0.8) * m_eff / r_max(dt, R(1e-9)))
                                          : (R(1.2) * r_sqrt(k_eff * m_eff));
        real_t fn = k_eff * pen - c_eff * vn;
        if (fn > R(0.0)) Jn = fn * dt;
    } else {
        // Exact impulse-based contact with Baumgarte position bias + restitution
        real_t v_bias = r_min(R(0.25) * pen / r_max(dt, R(1e-9)), R(1.5));
        real_t v_bounce = (vn < R(0.0)) ? (-restitution * vn) : R(0.0);
        real_t dv_n = r_max(v_bias, v_bounce) - vn;
        if (dv_n > R(0.0)) Jn = m_eff * dv_n;
    }
    if (Jn <= R(0.0)) return false;

    // Tangential Coulomb friction impulse
    real_t vt[3] = {vrel[0] - vn * n[0], vrel[1] - vn * n[1], vrel[2] - vn * n[2]};
    real_t vt_mag = norm3(vt);
    real_t Jt[3] = {R(0.0), R(0.0), R(0.0)};
    if (mu > R(0.0) && vt_mag > EPS_SAFE) {
        real_t jt_mag = r_min(mu * Jn, R(0.5) * m_eff * vt_mag);
        real_t s = -jt_mag / vt_mag;
        Jt[0] = s * vt[0];
        Jt[1] = s * vt[1];
        Jt[2] = s * vt[2];
    }

    J_out[0] = Jn * n[0] + Jt[0];
    J_out[1] = Jn * n[1] + Jt[1];
    J_out[2] = Jn * n[2] + Jt[2];
    return true;
}

// Fast OBB sphere-overlap test for symmetric multi-pad pinching
__device__ __forceinline__ bool obb_point_overlaps(
    const real_t px[3], real_t r_i,
    const real_t box_p[3], const real_t box_q[4], const real_t box_h[3]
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
    real_t dl0 = pl[0] - r_clamp(pl[0], -box_h[0], box_h[0]);
    real_t dl1 = pl[1] - r_clamp(pl[1], -box_h[1], box_h[1]);
    real_t dl2 = pl[2] - r_clamp(pl[2], -box_h[2], box_h[2]);
    real_t d2 = dl0 * dl0 + dl1 * dl1 + dl2 * dl2;
    return r_isfinite(d2) && (d2 < r_i * r_i);
}

// Shared exact Newton's 3rd law oriented-box (OBB) rigid-body contact impulse helper.
// box_q is unit quaternion in (x, y, z, w) convention matching UnifiedGpuWorld.
__device__ __forceinline__ bool eval_rigid_obb_contact_impulse(
    const real_t px[3], const real_t pv[3], real_t m_i, real_t r_i,
    const real_t bx[3], const real_t bv_lin[3], const real_t bv_ang[3],
    const real_t box_p[3], const real_t box_q[4], const real_t box_h[3], real_t m_b,
    real_t dt, real_t mu, real_t restitution, real_t k_user, real_t c_user,
    real_t J_out[3], real_t r_lever[3], real_t push_out[3],
    real_t vt_share = R(1.0)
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
    real_t d2 = dl[0] * dl[0] + dl[1] * dl[1] + dl[2] * dl[2];
    if (!r_isfinite(d2)) return false;

    real_t nl[3] = {R(0.0), R(0.0), R(1.0)};
    real_t ql_surf[3] = {ql[0], ql[1], ql[2]};
    real_t pen = R(0.0);
    if (d2 > EPS_PIVOT) {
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
    real_t Jt[3] = {R(0.0), R(0.0), R(0.0)};
    if (mu > R(0.0) && vt_mag > EPS_SAFE) {
        real_t jt_mag = r_min(mu * Jn, R(0.95) * vt_share * m_eff * vt_mag);
        real_t s = -jt_mag / vt_mag;
        Jt[0] = s * vt[0];
        Jt[1] = s * vt[1];
        Jt[2] = s * vt[2];
    }

    J_out[0] = Jn * n[0] + Jt[0];
    J_out[1] = Jn * n[1] + Jt[1];
    J_out[2] = Jn * n[2] + Jt[2];
    return true;
}
