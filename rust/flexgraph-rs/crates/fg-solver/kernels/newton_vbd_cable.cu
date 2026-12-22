// Standalone NVRTC CUDA C++ Colored Vertex Block Descent (VBD) Cable Solver Kernels.
// FlexGraph-Newton v5 — `newton_vbd_cable.cu`.
// Compile with `-DFG_USE_FP64=1` (strict IEEE FP64) or `-DFG_USE_FP64=0` (FP32).
// All global array indexing uses 64-bit `size_t` arithmetic.

#ifndef FG_USE_FP64
#define FG_USE_FP64 0
#endif

typedef unsigned char uint8_t;
typedef int int32_t;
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
#define EPS_NORM 1e-15
#define EPS_SAFE 1e-12
#define EPS_PIVOT 1e-24
#else
typedef float real_t;
#define R(x) ((float)(x))
#define r_sqrt(x) sqrtf(x)
#define r_abs(x) fabsf(x)
#define r_max(a, b) fmaxf(a, b)
#define r_min(a, b) fminf(a, b)
#define r_isfinite(x) isfinite(x)
#define EPS_NORM 1e-12f
#define EPS_SAFE 1e-9f
#define EPS_PIVOT 1e-18f
#endif

#define FRICTION_TAN_REG R(0.999)

__device__ __forceinline__ int vbd_solve_sym3_ldlt(
    real_t a00, real_t a01, real_t a02,
    real_t a11, real_t a12, real_t a22,
    const real_t g[3],
    real_t dx[3]
) {
    real_t scale = r_max(r_abs(a00), r_max(r_abs(a11), r_abs(a22)));
    if (!r_isfinite(scale) || scale <= R(0.0)) {
        return 0;
    }
    real_t piv_tol = r_max(EPS_PIVOT, R(1e-14) * scale);

    real_t d0 = a00;
    if (!(d0 > piv_tol && r_isfinite(d0))) {
        return 0;
    }
    real_t l10 = a01 / d0;
    real_t l20 = a02 / d0;
    real_t d1 = a11 - l10 * a01;
    if (!(d1 > piv_tol && r_isfinite(d1))) {
        return 0;
    }
    real_t l21 = (a12 - l20 * a01) / d1;
    real_t d2 = a22 - l20 * a02 - l21 * l21 * d1;
    if (!(d2 > piv_tol && r_isfinite(d2))) {
        return 0;
    }

    real_t y0 = -g[0];
    real_t y1 = -g[1] - l10 * y0;
    real_t y2 = -g[2] - l20 * y0 - l21 * y1;
    real_t z2 = y2 / d2;
    real_t z1 = y1 / d1 - l21 * z2;
    real_t z0 = y0 / d0 - l10 * z1 - l20 * z2;
    if (r_isfinite(z0) && r_isfinite(z1) && r_isfinite(z2)) {
        dx[0] = z0;
        dx[1] = z1;
        dx[2] = z2;
        return 1;
    }
    return 0;
}

__device__ __forceinline__ void vbd_clamp_speed(real_t v[3], real_t max_speed) {
    if (max_speed > R(0.0) && r_isfinite(max_speed)) {
        real_t sp2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
        if (!r_isfinite(sp2)) {
            v[0] = R(0.0);
            v[1] = R(0.0);
            v[2] = R(0.0);
        } else if (sp2 > max_speed * max_speed) {
            real_t sc = max_speed / r_sqrt(sp2);
            v[0] *= sc;
            v[1] *= sc;
            v[2] *= sc;
        }
    }
}

extern "C" __global__ void vbd_cable_predict_kernel(
    uint64_t n_verts_u64,
    real_t dt_sub,
    real_t gx,
    real_t gy,
    real_t gz,
    real_t max_speed,
    const real_t* __restrict__ mass,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ pin_pos_prev,
    const real_t* __restrict__ pin_pos,
    real_t pin_alpha,
    const real_t* __restrict__ ext_f,
    real_t* __restrict__ x_prev,
    real_t* __restrict__ x_tilde,
    real_t* __restrict__ x_cheb_prev,
    real_t* __restrict__ x,
    real_t* __restrict__ v
) {
    size_t n_verts = (size_t)n_verts_u64;
    size_t vi = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (vi >= n_verts) {
        return;
    }
    size_t o3 = vi * (size_t)3;

    if (pin_mask != nullptr && pin_mask[vi] != (uint8_t)0) {
        real_t px = x[o3 + 0];
        real_t py = x[o3 + 1];
        real_t pz = x[o3 + 2];
        if (pin_pos != nullptr) {
            if (pin_pos_prev != nullptr) {
                px = pin_pos_prev[o3 + 0] + pin_alpha * (pin_pos[o3 + 0] - pin_pos_prev[o3 + 0]);
                py = pin_pos_prev[o3 + 1] + pin_alpha * (pin_pos[o3 + 1] - pin_pos_prev[o3 + 1]);
                pz = pin_pos_prev[o3 + 2] + pin_alpha * (pin_pos[o3 + 2] - pin_pos_prev[o3 + 2]);
            } else {
                px = pin_pos[o3 + 0];
                py = pin_pos[o3 + 1];
                pz = pin_pos[o3 + 2];
            }
        }
        x_prev[o3 + 0] = px;  x_prev[o3 + 1] = py;  x_prev[o3 + 2] = pz;
        x_tilde[o3 + 0] = px; x_tilde[o3 + 1] = py; x_tilde[o3 + 2] = pz;
        x[o3 + 0] = px;       x[o3 + 1] = py;       x[o3 + 2] = pz;
        if (x_cheb_prev != nullptr) {
            x_cheb_prev[o3 + 0] = px;
            x_cheb_prev[o3 + 1] = py;
            x_cheb_prev[o3 + 2] = pz;
        }
        v[o3 + 0] = R(0.0);
        v[o3 + 1] = R(0.0);
        v[o3 + 2] = R(0.0);
        return;
    }

    real_t x0 = x[o3 + 0];
    real_t y0 = x[o3 + 1];
    real_t z0 = x[o3 + 2];
    x_prev[o3 + 0] = x0;
    x_prev[o3 + 1] = y0;
    x_prev[o3 + 2] = z0;

    real_t m = r_max(mass[vi], EPS_SAFE);
    real_t ax = gx;
    real_t ay = gy;
    real_t az = gz;
    if (ext_f != nullptr) {
        real_t inv_m = R(1.0) / m;
        ax += ext_f[o3 + 0] * inv_m;
        ay += ext_f[o3 + 1] * inv_m;
        az += ext_f[o3 + 2] * inv_m;
    }

    real_t vn[3];
    vn[0] = v[o3 + 0] + ax * dt_sub;
    vn[1] = v[o3 + 1] + ay * dt_sub;
    vn[2] = v[o3 + 2] + az * dt_sub;
    vbd_clamp_speed(vn, max_speed);

    real_t tx = x0 + vn[0] * dt_sub;
    real_t ty = y0 + vn[1] * dt_sub;
    real_t tz = z0 + vn[2] * dt_sub;
    x_tilde[o3 + 0] = tx; x_tilde[o3 + 1] = ty; x_tilde[o3 + 2] = tz;
    x[o3 + 0] = tx;       x[o3 + 1] = ty;       x[o3 + 2] = tz;
    if (x_cheb_prev != nullptr) {
        x_cheb_prev[o3 + 0] = tx;
        x_cheb_prev[o3 + 1] = ty;
        x_cheb_prev[o3 + 2] = tz;
    }
}

extern "C" __global__ void vbd_cable_color_sweep_kernel(
    uint64_t n_verts_u64,
    uint64_t color_count_u64,
    const uint32_t* __restrict__ color_ids,
    real_t dt_sub,
    real_t rayleigh_alpha,
    int32_t enforce_ground,
    real_t ground_z,
    real_t contact_k,
    real_t contact_c,
    real_t contact_mu,
    const real_t* __restrict__ mass,
    const real_t* __restrict__ vert_radius,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ x_prev,
    const real_t* __restrict__ x_tilde,
    // CSR vertex-to-edge incidence
    const uint32_t* __restrict__ v2e_ptr,
    const uint32_t* __restrict__ v2e_edge,
    const uint32_t* __restrict__ edges,
    const real_t* __restrict__ edge_rest_len,
    const real_t* __restrict__ edge_ks,
    // CSR vertex-to-bend-triple incidence
    const uint32_t* __restrict__ v2b_ptr,
    const uint32_t* __restrict__ v2b_triple,
    const uint8_t* __restrict__ v2b_loc,
    const uint32_t* __restrict__ triples,
    const real_t* __restrict__ triple_kb,
    const real_t* __restrict__ triple_rest_d0,
    real_t* __restrict__ x
) {
    size_t n_verts = (size_t)n_verts_u64;
    size_t color_count = (size_t)color_count_u64;
    size_t tid = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (tid >= color_count) {
        return;
    }
    size_t vi = (size_t)color_ids[tid];
    if (vi >= n_verts) {
        return;
    }
    if (pin_mask != nullptr && pin_mask[vi] != (uint8_t)0) {
        return;
    }

    size_t o3 = vi * (size_t)3;
    real_t xi[3] = {x[o3 + 0], x[o3 + 1], x[o3 + 2]};
    real_t xpi[3] = {x_prev[o3 + 0], x_prev[o3 + 1], x_prev[o3 + 2]};
    real_t yi[3] = {x_tilde[o3 + 0], x_tilde[o3 + 1], x_tilde[o3 + 2]};

    real_t dt_safe = r_max(dt_sub, EPS_SAFE);
    real_t inv_dt = R(1.0) / dt_safe;
    real_t inv_h2 = inv_dt * inv_dt;

    real_t m = r_max(mass[vi], EPS_SAFE);
    real_t w_m = m * inv_h2;
    real_t w_d = (rayleigh_alpha > R(0.0)) ? (rayleigh_alpha * m * inv_dt) : R(0.0);

    real_t g[3] = {
        w_m * (xi[0] - yi[0]) + w_d * (xi[0] - xpi[0]),
        w_m * (xi[1] - yi[1]) + w_d * (xi[1] - xpi[1]),
        w_m * (xi[2] - yi[2]) + w_d * (xi[2] - xpi[2]),
    };
    real_t diag_m = w_m + w_d;
    real_t a00 = diag_m;
    real_t a01 = R(0.0);
    real_t a02 = R(0.0);
    real_t a11 = diag_m;
    real_t a12 = R(0.0);
    real_t a22 = diag_m;

    // 1. Stretch energy: 0.5 * k_s * (||x_j - x_i|| - L_0)^2 (strictly SPD Hessian)
    size_t e_begin = (size_t)v2e_ptr[vi];
    size_t e_end = (size_t)v2e_ptr[vi + (size_t)1];
    for (size_t p = e_begin; p < e_end; ++p) {
        size_t ei = (size_t)v2e_edge[p];
        size_t i0 = (size_t)edges[ei * (size_t)2 + (size_t)0];
        size_t i1 = (size_t)edges[ei * (size_t)2 + (size_t)1];
        size_t other = (i0 == vi) ? i1 : i0;
        size_t oo = other * (size_t)3;

        real_t rx = xi[0] - x[oo + 0];
        real_t ry = xi[1] - x[oo + 1];
        real_t rz = xi[2] - x[oo + 2];
        real_t l2 = rx * rx + ry * ry + rz * rz;
        if (l2 <= EPS_NORM * EPS_NORM) {
            continue;
        }
        real_t l = r_sqrt(l2);
        real_t inv_l = R(1.0) / l;
        real_t dx = rx * inv_l;
        real_t dy = ry * inv_l;
        real_t dz = rz * inv_l;
        real_t l0 = edge_rest_len[ei];
        real_t ks = edge_ks[ei];
        real_t fg = ks * (l - l0);

        g[0] += fg * dx;
        g[1] += fg * dy;
        g[2] += fg * dz;

        real_t c_perp = r_max(R(1.0) - l0 * inv_l, R(0.0));
        real_t k_perp = ks * c_perp;
        real_t k_diff = ks - k_perp;
        a00 += k_diff * dx * dx + k_perp;
        a01 += k_diff * dx * dy;
        a02 += k_diff * dx * dz;
        a11 += k_diff * dy * dy + k_perp;
        a12 += k_diff * dy * dz;
        a22 += k_diff * dz * dz + k_perp;
    }

    // 2. Discrete Bending energy: SO(3)-invariant 0.5 * k_b * (||t_1 - t_0|| - rest_d0)^2
    //    (reduces identically to 0.5 * k_b * ||t_1 - t_0||^2 when rest_d0 == 0).
    if (v2b_ptr != nullptr && triples != nullptr && triple_kb != nullptr) {
        size_t b_begin = (size_t)v2b_ptr[vi];
        size_t b_end = (size_t)v2b_ptr[vi + (size_t)1];
        for (size_t p = b_begin; p < b_end; ++p) {
            size_t ti = (size_t)v2b_triple[p];
            uint8_t loc = v2b_loc[p];
            size_t ia = (size_t)triples[ti * (size_t)3 + (size_t)0];
            size_t ib = (size_t)triples[ti * (size_t)3 + (size_t)1];
            size_t ic = (size_t)triples[ti * (size_t)3 + (size_t)2];

            real_t xa[3] = {x[ia * 3 + 0], x[ia * 3 + 1], x[ia * 3 + 2]};
            real_t xb[3] = {x[ib * 3 + 0], x[ib * 3 + 1], x[ib * 3 + 2]};
            real_t xc[3] = {x[ic * 3 + 0], x[ic * 3 + 1], x[ic * 3 + 2]};

            real_t e0x = xb[0] - xa[0], e0y = xb[1] - xa[1], e0z = xb[2] - xa[2];
            real_t e1x = xc[0] - xb[0], e1y = xc[1] - xb[1], e1z = xc[2] - xb[2];
            real_t l0sq = e0x * e0x + e0y * e0y + e0z * e0z;
            real_t l1sq = e1x * e1x + e1y * e1y + e1z * e1z;
            if (l0sq <= EPS_NORM * EPS_NORM || l1sq <= EPS_NORM * EPS_NORM) {
                continue;
            }
            real_t inv_l0 = R(1.0) / r_sqrt(l0sq);
            real_t inv_l1 = R(1.0) / r_sqrt(l1sq);
            real_t t0x = e0x * inv_l0, t0y = e0y * inv_l0, t0z = e0z * inv_l0;
            real_t t1x = e1x * inv_l1, t1y = e1y * inv_l1, t1z = e1z * inv_l1;

            real_t kx = t1x - t0x;
            real_t ky = t1y - t0y;
            real_t kz = t1z - t0z;
            real_t rest_d0 = (triple_rest_d0 != nullptr) ? triple_rest_d0[ti] : R(0.0);
            real_t kb = triple_kb[ti];

            if (rest_d0 <= R(0.0)) {
                // Straight-rest bending: g = kb * J_v^T k, H = kb * J_v^T J_v
                real_t d0 = t0x * kx + t0y * ky + t0z * kz;
                real_t d1 = t1x * kx + t1y * ky + t1z * kz;
                real_t p0kx = (kx - d0 * t0x) * inv_l0;
                real_t p0ky = (ky - d0 * t0y) * inv_l0;
                real_t p0kz = (kz - d0 * t0z) * inv_l0;
                real_t p1kx = (kx - d1 * t1x) * inv_l1;
                real_t p1ky = (ky - d1 * t1y) * inv_l1;
                real_t p1kz = (kz - d1 * t1z) * inv_l1;

                if (loc == (uint8_t)0) {
                    g[0] += kb * p0kx;
                    g[1] += kb * p0ky;
                    g[2] += kb * p0kz;
                    real_t w0 = kb * inv_l0 * inv_l0;
                    a00 += w0 * (R(1.0) - t0x * t0x);
                    a01 += w0 * (-t0x * t0y);
                    a02 += w0 * (-t0x * t0z);
                    a11 += w0 * (R(1.0) - t0y * t0y);
                    a12 += w0 * (-t0y * t0z);
                    a22 += w0 * (R(1.0) - t0z * t0z);
                } else if (loc == (uint8_t)2) {
                    g[0] += kb * p1kx;
                    g[1] += kb * p1ky;
                    g[2] += kb * p1kz;
                    real_t w1 = kb * inv_l1 * inv_l1;
                    a00 += w1 * (R(1.0) - t1x * t1x);
                    a01 += w1 * (-t1x * t1y);
                    a02 += w1 * (-t1x * t1z);
                    a11 += w1 * (R(1.0) - t1y * t1y);
                    a12 += w1 * (-t1y * t1z);
                    a22 += w1 * (R(1.0) - t1z * t1z);
                } else {
                    g[0] -= kb * (p0kx + p1kx);
                    g[1] -= kb * (p0ky + p1ky);
                    g[2] -= kb * (p0kz + p1kz);

                    real_t j00 = (R(1.0) - t0x * t0x) * inv_l0 + (R(1.0) - t1x * t1x) * inv_l1;
                    real_t j01 = (-t0x * t0y) * inv_l0 + (-t1x * t1y) * inv_l1;
                    real_t j02 = (-t0x * t0z) * inv_l0 + (-t1x * t1z) * inv_l1;
                    real_t j11 = (R(1.0) - t0y * t0y) * inv_l0 + (R(1.0) - t1y * t1y) * inv_l1;
                    real_t j12 = (-t0y * t0z) * inv_l0 + (-t1y * t1z) * inv_l1;
                    real_t j22 = (R(1.0) - t0z * t0z) * inv_l0 + (R(1.0) - t1z * t1z) * inv_l1;

                    a00 += kb * (j00 * j00 + j01 * j01 + j02 * j02);
                    a01 += kb * (j00 * j01 + j01 * j11 + j02 * j12);
                    a02 += kb * (j00 * j02 + j01 * j12 + j02 * j22);
                    a11 += kb * (j01 * j01 + j11 * j11 + j12 * j12);
                    a12 += kb * (j01 * j02 + j11 * j12 + j12 * j22);
                    a22 += kb * (j02 * j02 + j12 * j12 + j22 * j22);
                }
            } else {
                // Pre-curved SO(3)-invariant bending: E_b = 0.5 * k_b * (||k|| - rest_d0)^2
                real_t d = r_sqrt(kx * kx + ky * ky + kz * kz);
                real_t ux, uy, uz;
                if (d > EPS_NORM) {
                    real_t inv_d = R(1.0) / d;
                    ux = kx * inv_d;
                    uy = ky * inv_d;
                    uz = kz * inv_d;
                } else {
                    // Deterministic unit vector orthogonal to t0 for smooth buckling at k == 0
                    real_t rx = (fabs(t0x) < R(0.9)) ? R(1.0) : R(0.0);
                    real_t ry = (fabs(t0x) < R(0.9)) ? R(0.0) : R(1.0);
                    real_t rz = R(0.0);
                    ux = t0y * rz - t0z * ry;
                    uy = t0z * rx - t0x * rz;
                    uz = t0x * ry - t0y * rx;
                    real_t ulen = r_sqrt(ux * ux + uy * uy + uz * uz);
                    if (ulen > EPS_NORM) {
                        real_t inv_u = R(1.0) / ulen;
                        ux *= inv_u;
                        uy *= inv_u;
                        uz *= inv_u;
                    } else {
                        ux = R(0.0);
                        uy = R(0.0);
                        uz = R(1.0);
                    }
                }
                real_t err = d - rest_d0;
                real_t c_perp = (d > EPS_NORM) ? r_max(R(1.0) - rest_d0 / d, R(0.0)) : R(0.0);
                real_t kb_par = kb * (R(1.0) - c_perp);
                real_t kb_perp = kb * c_perp;

                real_t tu0 = t0x * ux + t0y * uy + t0z * uz;
                real_t tu1 = t1x * ux + t1y * uy + t1z * uz;
                real_t p0ux = (ux - tu0 * t0x) * inv_l0;
                real_t p0uy = (uy - tu0 * t0y) * inv_l0;
                real_t p0uz = (uz - tu0 * t0z) * inv_l0;
                real_t p1ux = (ux - tu1 * t1x) * inv_l1;
                real_t p1uy = (uy - tu1 * t1y) * inv_l1;
                real_t p1uz = (uz - tu1 * t1z) * inv_l1;

                real_t jux, juy, juz;
                if (loc == (uint8_t)0) {
                    jux = p0ux; juy = p0uy; juz = p0uz;
                } else if (loc == (uint8_t)2) {
                    jux = p1ux; juy = p1uy; juz = p1uz;
                } else {
                    jux = -(p0ux + p1ux); juy = -(p0uy + p1uy); juz = -(p0uz + p1uz);
                }

                g[0] += kb * err * jux;
                g[1] += kb * err * juy;
                g[2] += kb * err * juz;

                a00 += kb_par * jux * jux;
                a01 += kb_par * jux * juy;
                a02 += kb_par * jux * juz;
                a11 += kb_par * juy * juy;
                a12 += kb_par * juy * juz;
                a22 += kb_par * juz * juz;

                if (kb_perp > R(0.0)) {
                    if (loc == (uint8_t)0) {
                        real_t w0 = kb_perp * inv_l0 * inv_l0;
                        a00 += w0 * (R(1.0) - t0x * t0x);
                        a01 += w0 * (-t0x * t0y);
                        a02 += w0 * (-t0x * t0z);
                        a11 += w0 * (R(1.0) - t0y * t0y);
                        a12 += w0 * (-t0y * t0z);
                        a22 += w0 * (R(1.0) - t0z * t0z);
                    } else if (loc == (uint8_t)2) {
                        real_t w1 = kb_perp * inv_l1 * inv_l1;
                        a00 += w1 * (R(1.0) - t1x * t1x);
                        a01 += w1 * (-t1x * t1y);
                        a02 += w1 * (-t1x * t1z);
                        a11 += w1 * (R(1.0) - t1y * t1y);
                        a12 += w1 * (-t1y * t1z);
                        a22 += w1 * (R(1.0) - t1z * t1z);
                    } else {
                        real_t j00 = (R(1.0) - t0x * t0x) * inv_l0 + (R(1.0) - t1x * t1x) * inv_l1;
                        real_t j01 = (-t0x * t0y) * inv_l0 + (-t1x * t1y) * inv_l1;
                        real_t j02 = (-t0x * t0z) * inv_l0 + (-t1x * t1z) * inv_l1;
                        real_t j11 = (R(1.0) - t0y * t0y) * inv_l0 + (R(1.0) - t1y * t1y) * inv_l1;
                        real_t j12 = (-t0y * t0z) * inv_l0 + (-t1y * t1z) * inv_l1;
                        real_t j22 = (R(1.0) - t0z * t0z) * inv_l0 + (R(1.0) - t1z * t1z) * inv_l1;

                        a00 += kb_perp * (j00 * j00 + j01 * j01 + j02 * j02);
                        a01 += kb_perp * (j00 * j01 + j01 * j11 + j02 * j12);
                        a02 += kb_perp * (j00 * j02 + j01 * j12 + j02 * j22);
                        a11 += kb_perp * (j01 * j01 + j11 * j11 + j12 * j12);
                        a12 += kb_perp * (j01 * j02 + j11 * j12 + j12 * j22);
                        a22 += kb_perp * (j02 * j02 + j12 * j12 + j22 * j22);
                    }
                }
            }
        }
    }

    // 3. Ground contact normal penalty + damping + regularized SPD Coulomb friction
    if (enforce_ground != 0 && contact_k > R(0.0)) {
        real_t rad = (vert_radius != nullptr) ? vert_radius[vi] : R(0.0);
        real_t phi = xi[2] - ground_z;
        if (phi < rad) {
            real_t d = rad - phi;
            real_t kd_c = (contact_c > R(0.0)) ? (contact_c * inv_dt) : R(0.0);
            real_t ux = xi[0] - xpi[0];
            real_t uy = xi[1] - xpi[1];
            real_t uz = xi[2] - xpi[2];
            g[2] += -contact_k * d + kd_c * uz;
            a22 += contact_k + kd_c;

            if (contact_mu > R(0.0)) {
                real_t s2 = ux * ux + uy * uy;
                real_t eps_v = r_max(dt_safe * R(1e-3), R(1e-12));
                real_t denom2 = s2 + eps_v * eps_v;
                real_t denom = r_sqrt(denom2);
                real_t kf = (contact_mu * contact_k * d) / denom;
                real_t kf_tan = (kf * FRICTION_TAN_REG) / denom2;
                g[0] += ux * kf;
                g[1] += uy * kf;
                a00 += kf - ux * ux * kf_tan;
                a01 += -ux * uy * kf_tan;
                a11 += kf - uy * uy * kf_tan;
            }
        }
    }

    real_t dx[3] = {R(0.0), R(0.0), R(0.0)};
    int ok = vbd_solve_sym3_ldlt(a00, a01, a02, a11, a12, a22, g, dx);
    if (!ok) {
        real_t reg = r_max(EPS_SAFE, R(1e-6) * r_max(r_abs(a00), r_max(r_abs(a11), r_abs(a22))));
        ok = vbd_solve_sym3_ldlt(a00 + reg, a01, a02, a11 + reg, a12, a22 + reg, g, dx);
    }
    if (ok) {
        x[o3 + 0] = xi[0] + dx[0];
        x[o3 + 1] = xi[1] + dx[1];
        x[o3 + 2] = xi[2] + dx[2];
    }
}

extern "C" __global__ void vbd_cable_chebyshev_kernel(
    uint64_t n_verts_u64,
    real_t omega,
    int32_t enforce_ground,
    real_t ground_z,
    real_t contact_k,
    const real_t* __restrict__ vert_radius,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ x_k,
    real_t* __restrict__ x_cheb_prev,
    real_t* __restrict__ x
) {
    size_t n_verts = (size_t)n_verts_u64;
    size_t vi = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (vi >= n_verts) {
        return;
    }
    if (pin_mask != nullptr && pin_mask[vi] != (uint8_t)0) {
        return;
    }
    size_t o3 = vi * (size_t)3;
    real_t gx = x[o3 + 0];
    real_t gy = x[o3 + 1];
    real_t gz = x[o3 + 2];
    if (!r_isfinite(gx) || !r_isfinite(gy) || !r_isfinite(gz)) {
        x[o3 + 0] = x_k[o3 + 0];
        x[o3 + 1] = x_k[o3 + 1];
        x[o3 + 2] = x_k[o3 + 2];
        x_cheb_prev[o3 + 0] = x_k[o3 + 0];
        x_cheb_prev[o3 + 1] = x_k[o3 + 1];
        x_cheb_prev[o3 + 2] = x_k[o3 + 2];
        return;
    }
    real_t rad = (vert_radius != nullptr) ? vert_radius[vi] : R(0.0);
    if (enforce_ground != 0 && contact_k > R(0.0) && (gz - ground_z) < rad) {
        x_cheb_prev[o3 + 0] = gx;
        x_cheb_prev[o3 + 1] = gy;
        x_cheb_prev[o3 + 2] = gz;
        return;
    }
    real_t old0 = x_cheb_prev[o3 + 0];
    real_t old1 = x_cheb_prev[o3 + 1];
    real_t old2 = x_cheb_prev[o3 + 2];
    x_cheb_prev[o3 + 0] = x_k[o3 + 0];
    x_cheb_prev[o3 + 1] = x_k[o3 + 1];
    x_cheb_prev[o3 + 2] = x_k[o3 + 2];
    x[o3 + 0] = old0 + (gx - old0) * omega;
    x[o3 + 1] = old1 + (gy - old1) * omega;
    x[o3 + 2] = old2 + (gz - old2) * omega;
}

extern "C" __global__ void vbd_cable_finalize_kernel(
    uint64_t n_verts_u64,
    real_t dt_sub,
    real_t max_speed,
    const uint8_t* __restrict__ pin_mask,
    const real_t* __restrict__ pin_pos_prev,
    const real_t* __restrict__ pin_pos,
    real_t pin_alpha,
    const real_t* __restrict__ x_prev,
    real_t* __restrict__ x,
    real_t* __restrict__ v
) {
    size_t n_verts = (size_t)n_verts_u64;
    size_t vi = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (vi >= n_verts) {
        return;
    }
    size_t o3 = vi * (size_t)3;
    if (pin_mask != nullptr && pin_mask[vi] != (uint8_t)0) {
        if (pin_pos != nullptr) {
            if (pin_pos_prev != nullptr) {
                x[o3 + 0] = pin_pos_prev[o3 + 0] + pin_alpha * (pin_pos[o3 + 0] - pin_pos_prev[o3 + 0]);
                x[o3 + 1] = pin_pos_prev[o3 + 1] + pin_alpha * (pin_pos[o3 + 1] - pin_pos_prev[o3 + 1]);
                x[o3 + 2] = pin_pos_prev[o3 + 2] + pin_alpha * (pin_pos[o3 + 2] - pin_pos_prev[o3 + 2]);
            } else {
                x[o3 + 0] = pin_pos[o3 + 0];
                x[o3 + 1] = pin_pos[o3 + 1];
                x[o3 + 2] = pin_pos[o3 + 2];
            }
        }
        v[o3 + 0] = R(0.0);
        v[o3 + 1] = R(0.0);
        v[o3 + 2] = R(0.0);
        return;
    }

    real_t inv_dt = R(1.0) / r_max(dt_sub, EPS_SAFE);
    real_t vn[3] = {
        (x[o3 + 0] - x_prev[o3 + 0]) * inv_dt,
        (x[o3 + 1] - x_prev[o3 + 1]) * inv_dt,
        (x[o3 + 2] - x_prev[o3 + 2]) * inv_dt,
    };
    vbd_clamp_speed(vn, max_speed);
    v[o3 + 0] = vn[0];
    v[o3 + 1] = vn[1];
    v[o3 + 2] = vn[2];
}

// Pure-kernel vec3 copy for zero-sync CUDA-Graph Chebyshev snapshots (src -> dst).
extern "C" __global__ void vbd_cable_copy_vec3_kernel(
    uint64_t n_verts_u64,
    const real_t* __restrict__ src,
    real_t* __restrict__ dst
) {
    size_t n_verts = (size_t)n_verts_u64;
    size_t vi = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (vi >= n_verts) {
        return;
    }
    size_t o3 = vi * (size_t)3;
    dst[o3 + 0] = src[o3 + 0];
    dst[o3 + 1] = src[o3 + 1];
    dst[o3 + 2] = src[o3 + 2];
}
