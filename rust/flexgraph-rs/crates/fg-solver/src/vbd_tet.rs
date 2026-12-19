//! Vertex Block Descent (VBD) implicit soft-body tetrahedral FEM solver (`Wave 4`).
//!
//! Pure-Rust FP64 port of the VBD integrator from `flexgraph/continuum/soft_fem_gpu.py`:
//! - Smith et al. (2018) Stable Neo-Hookean tetrahedral hyperelasticity (strictly
//!   inversion-safe for `J <= 0`, zero rest stress at `F = I`)
//! - Exact 3x3 vertex gradient and SPD diagonal block Hessian assembly (including
//!   frame-invariant Kelvin-Voigt strain-rate damping and inertial term)
//! - Welsh-Powell greedy vertex graph coloring + CSR vertex-to-tet incidence
//! - Race-free Rayon coloring-level parallel Gauss-Seidel vertex block descent using
//!   exact symmetric 3x3 `LDL^T` solve
//! - **Post-sweep** Chebyshev semi-iterative acceleration that skips vertices in
//!   contact (and resets their Chebyshev history) to eliminate ground overshoot
//! - Exact regularized SPD ground-contact normal + smooth Coulomb friction Hessian

#![allow(clippy::needless_range_loop)]

use fg_math::{Mat3, Vec3};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

const EPS_SAFE: f64 = 1e-12;
const EPS_PIVOT: f64 = 1e-24;
/// Safety factor matching `soft_fem_gpu.py` line 4935 to keep the smooth friction tangent
/// Hessian strictly positive definite in the tangent plane even at high slip ratios.
const FRICTION_TAN_REG: f64 = 0.999;
const VBD_COLOR_PAR_THRESHOLD: usize = 256;
const VBD_CHEB_PAR_THRESHOLD: usize = 1024;

/// Configuration parameters for [`VbdTetSolverRs`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct VbdTetConfig {
    /// Macro time step in seconds (used when `step(None)` is called).
    pub dt: f64,
    /// Number of implicit substeps per macro step.
    pub substeps: usize,
    /// Number of colored VBD Gauss-Seidel sweeps per substep.
    pub vbd_iters: usize,
    /// Chebyshev spectral radius estimate in `[0, 1)`. Set `0.0` to disable acceleration.
    pub vbd_chebyshev_rho: f64,
    /// Young's modulus `E` (Pa).
    pub youngs_modulus: f64,
    /// Poisson's ratio `nu` in `(-0.99, 0.499)`.
    pub poisson_ratio: f64,
    /// Material mass density (kg/m^3).
    pub density: f64,
    /// Mass-proportional Rayleigh damping coefficient (1/s).
    pub rayleigh_alpha: f64,
    /// Strain-rate Kelvin-Voigt damping coefficient (s).
    pub kelvin_beta: f64,
    /// Ground-contact normal penalty stiffness (N/m).
    pub sdf_k: f64,
    /// Ground-contact normal damping coefficient (N*s/m).
    pub sdf_c: f64,
    /// Ground-contact Coulomb friction coefficient.
    pub sdf_mu: f64,
    /// Per-vertex contact radius offset (m).
    pub vertex_radius: f64,
    /// Flat horizontal ground plane height `z = ground_z` (m).
    pub ground_z: f64,
    /// Gravity acceleration vector (m/s^2).
    pub gravity: Vec3,
    /// Optional per-vertex speed cap (m/s); `<= 0.0` disables clamping.
    pub max_speed: f64,
}

impl Default for VbdTetConfig {
    fn default() -> Self {
        Self {
            dt: 0.002,
            substeps: 10,
            vbd_iters: 10,
            vbd_chebyshev_rho: 0.0,
            youngs_modulus: 5.0e4,
            poisson_ratio: 0.35,
            density: 1100.0,
            rayleigh_alpha: 1.0,
            kelvin_beta: 0.002,
            sdf_k: 8000.0,
            sdf_c: 20.0,
            sdf_mu: 0.6,
            vertex_radius: 0.002,
            ground_z: 0.0,
            gravity: Vec3::new(0.0, 0.0, -9.81),
            max_speed: 40.0,
        }
    }
}

impl VbdTetConfig {
    /// Validate physical parameters and return derived Stable Neo-Hookean Lamé constants
    /// `(mu, lam_snh, alpha_snh)` matching Smith et al. (2018) and `soft_fem_gpu.py`.
    pub fn stable_neo_hookean_params(&self) -> Result<(f64, f64, f64), String> {
        if !(self.youngs_modulus.is_finite() && self.youngs_modulus > 0.0) {
            return Err(format!(
                "youngs_modulus must be positive and finite, got {}",
                self.youngs_modulus
            ));
        }
        if !(self.poisson_ratio > -0.99 && self.poisson_ratio < 0.499) {
            return Err(format!(
                "poisson_ratio must lie in (-0.99, 0.499), got {}",
                self.poisson_ratio
            ));
        }
        if !(self.density.is_finite() && self.density > 0.0) {
            return Err(format!(
                "density must be positive and finite, got {}",
                self.density
            ));
        }
        if self.vbd_iters < 1 {
            return Err(format!("vbd_iters must be >= 1, got {}", self.vbd_iters));
        }
        if !(self.vbd_chebyshev_rho >= 0.0 && self.vbd_chebyshev_rho < 1.0) {
            return Err(format!(
                "vbd_chebyshev_rho must lie in [0, 1), got {}",
                self.vbd_chebyshev_rho
            ));
        }
        let e = self.youngs_modulus;
        let nu = self.poisson_ratio;
        let mu = e / (2.0 * (1.0 + nu));
        let lam_phys = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
        let lam_snh = lam_phys + mu;
        let alpha_snh = 1.0 + mu / lam_snh;
        Ok((mu, lam_snh, alpha_snh))
    }
}

/// Tetrahedral mesh topology, rest-shape quantities, CSR vertex-to-tet incidence,
/// and Welsh-Powell greedy vertex coloring for race-free parallel VBD sweeps.
#[derive(Clone, Debug)]
pub struct VbdTetMesh {
    /// Rest vertex positions `[V]`.
    pub rest_verts: Vec<Vec3>,
    /// Positively-oriented tetrahedron vertex indices `[T]`.
    pub tets: Vec<[usize; 4]>,
    /// Inverse rest edge matrix `Bm = Dm^{-1}` per tetrahedron `[T]`.
    pub bm: Vec<Mat3>,
    /// Strictly positive rest volume `V0 = det(Dm) / 6` per tetrahedron `[T]`.
    pub rest_volumes: Vec<f64>,
    /// Lumped vertex mass `[V]`.
    pub vertex_mass: Vec<f64>,
    /// CSR row offsets into `v2t_tet` / `v2t_loc` (`len = V + 1`).
    pub v2t_ptr: Vec<usize>,
    /// Incident tetrahedron index for each CSR entry.
    pub v2t_tet: Vec<usize>,
    /// Local corner index (`0..4`) of the vertex inside the incident tetrahedron.
    pub v2t_loc: Vec<usize>,
    /// Vertex coloring buckets: vertices within each `Vec<usize>` share no tetrahedron.
    pub color_groups: Vec<Vec<usize>>,
}

impl VbdTetMesh {
    /// Construct a validated tetrahedral mesh, orienting all tetrahedra positively,
    /// computing `Bm`, `V0`, lumped masses, CSR incidence, and Welsh-Powell vertex colors.
    pub fn new(rest_verts: Vec<Vec3>, mut tets: Vec<[usize; 4]>, density: f64) -> Result<Self, String> {
        let nv = rest_verts.len();
        let nt = tets.len();
        if nv == 0 {
            return Err("rest_verts must be non-empty".to_string());
        }
        if !(density.is_finite() && density > 0.0) {
            return Err(format!("density must be > 0, got {density}"));
        }

        let mut bm = Vec::with_capacity(nt);
        let mut rest_volumes = Vec::with_capacity(nt);
        let mut vertex_mass = vec![0.0; nv];

        for (ti, tet) in tets.iter_mut().enumerate() {
            for &vi in tet.iter() {
                if vi >= nv {
                    return Err(format!("tet {ti} references out-of-range vertex {vi} (V={nv})"));
                }
            }
            let v0 = rest_verts[tet[0]];
            let v1 = rest_verts[tet[1]];
            let v2 = rest_verts[tet[2]];
            let v3 = rest_verts[tet[3]];
            let vol6 = (v1 - v0).cross(v2 - v0).dot(v3 - v0);
            if vol6 < 0.0 {
                tet.swap(2, 3);
            }
            let p0 = rest_verts[tet[0]];
            let dm = Mat3::from_cols(
                rest_verts[tet[1]] - p0,
                rest_verts[tet[2]] - p0,
                rest_verts[tet[3]] - p0,
            );
            let vol = dm.det() / 6.0;
            if !(vol.is_finite() && vol > 1e-15) {
                return Err(format!("degenerate tetrahedron {ti} with rest volume {vol}"));
            }
            let bm_t = dm
                .inv()
                .ok_or_else(|| format!("singular Dm in tetrahedron {ti}"))?;
            bm.push(bm_t);
            rest_volumes.push(vol);
            let m_share = 0.25 * density * vol;
            for &vi in tet.iter() {
                vertex_mass[vi] += m_share;
            }
        }
        for m in &mut vertex_mass {
            *m = m.max(1e-9);
        }

        // Build adjacency sets & vertex-to-tet incidence
        let mut nbrs: Vec<Vec<usize>> = vec![Vec::new(); nv];
        let mut inc: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nv];
        for (ti, tet) in tets.iter().enumerate() {
            for (loc, &va) in tet.iter().enumerate() {
                inc[va].push((ti, loc));
                for &vb in tet.iter() {
                    if vb != va {
                        nbrs[va].push(vb);
                    }
                }
            }
        }
        for list in &mut nbrs {
            list.sort_unstable();
            list.dedup();
        }

        // Welsh-Powell greedy coloring (descending degree order minimizes color count)
        let mut order: Vec<usize> = (0..nv).collect();
        order.sort_unstable_by(|&a, &b| nbrs[b].len().cmp(&nbrs[a].len()).then_with(|| a.cmp(&b)));
        let mut colors: Vec<Option<usize>> = vec![None; nv];
        let mut color_groups: Vec<Vec<usize>> = Vec::new();
        let mut used_mark: Vec<usize> = Vec::new();
        for (stamp_idx, &u) in order.iter().enumerate() {
            let stamp = stamp_idx + 1;
            for &nb in &nbrs[u] {
                if let Some(c) = colors[nb] {
                    if c >= used_mark.len() {
                        used_mark.resize(c + 1, 0);
                    }
                    used_mark[c] = stamp;
                }
            }
            let mut chosen = used_mark.len();
            for (c, &m) in used_mark.iter().enumerate() {
                if m != stamp {
                    chosen = c;
                    break;
                }
            }
            colors[u] = Some(chosen);
            if chosen >= color_groups.len() {
                color_groups.resize_with(chosen + 1, Vec::new);
            }
            color_groups[chosen].push(u);
        }
        for grp in &mut color_groups {
            grp.sort_unstable();
        }
        color_groups.retain(|g| !g.is_empty());

        let mut v2t_ptr = Vec::with_capacity(nv + 1);
        let mut v2t_tet = Vec::with_capacity(nt * 4);
        let mut v2t_loc = Vec::with_capacity(nt * 4);
        v2t_ptr.push(0);
        for inc_v in &inc {
            for &(ti, loc) in inc_v {
                v2t_tet.push(ti);
                v2t_loc.push(loc);
            }
            v2t_ptr.push(v2t_tet.len());
        }

        Ok(Self {
            rest_verts,
            tets,
            bm,
            rest_volumes,
            vertex_mass,
            v2t_ptr,
            v2t_tet,
            v2t_loc,
            color_groups,
        })
    }

    /// Generate a watertight, conformal 5-tet alternating-parity tetrahedral box mesh
    /// matching `make_tet_box` in `soft_fem_gpu.py`.
    pub fn make_tet_box(
        nx: usize,
        ny: usize,
        nz: usize,
        size: [f64; 3],
        origin: Vec3,
        density: f64,
    ) -> Result<Self, String> {
        if nx < 1 || ny < 1 || nz < 1 {
            return Err(format!("nx, ny, nz must be >= 1, got ({nx}, {ny}, {nz})"));
        }
        let mut verts = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
        for ix in 0..=nx {
            let x = origin.x() + size[0] * (ix as f64) / (nx as f64);
            for iy in 0..=ny {
                let y = origin.y() + size[1] * (iy as f64) / (ny as f64);
                for iz in 0..=nz {
                    let z = origin.z() + size[2] * (iz as f64) / (nz as f64);
                    verts.push(Vec3::new(x, y, z));
                }
            }
        }
        let vid = |ix: usize, iy: usize, iz: usize| (ix * (ny + 1) + iy) * (nz + 1) + iz;
        let mut tets = Vec::with_capacity(5 * nx * ny * nz);
        for ix in 0..nx {
            for iy in 0..ny {
                for iz in 0..nz {
                    let v000 = vid(ix, iy, iz);
                    let v100 = vid(ix + 1, iy, iz);
                    let v010 = vid(ix, iy + 1, iz);
                    let v110 = vid(ix + 1, iy + 1, iz);
                    let v001 = vid(ix, iy, iz + 1);
                    let v101 = vid(ix + 1, iy, iz + 1);
                    let v011 = vid(ix, iy + 1, iz + 1);
                    let v111 = vid(ix + 1, iy + 1, iz + 1);
                    if ((ix + iy + iz) & 1) == 0 {
                        tets.extend_from_slice(&[
                            [v000, v101, v110, v011],
                            [v100, v110, v000, v101],
                            [v010, v000, v110, v011],
                            [v001, v101, v000, v011],
                            [v111, v011, v110, v101],
                        ]);
                    } else {
                        tets.extend_from_slice(&[
                            [v100, v010, v001, v111],
                            [v000, v100, v010, v001],
                            [v110, v010, v100, v111],
                            [v101, v100, v001, v111],
                            [v011, v001, v010, v111],
                        ]);
                    }
                }
            }
        }
        Self::new(verts, tets, density)
    }

    #[inline]
    pub fn num_verts(&self) -> usize {
        self.rest_verts.len()
    }

    #[inline]
    pub fn num_tets(&self) -> usize {
        self.tets.len()
    }

    #[inline]
    pub fn num_colors(&self) -> usize {
        self.color_groups.len()
    }
}

#[inline]
fn solve_sym6_ldlt(
    a00: f64,
    a01: f64,
    a02: f64,
    a11: f64,
    a12: f64,
    a22: f64,
    g: Vec3,
) -> Option<Vec3> {
    let scale = a00.abs().max(a11.abs()).max(a22.abs());
    if !scale.is_finite() {
        return None;
    }
    let piv_tol = EPS_PIVOT.max(1e-14 * scale);

    let d0 = a00;
    if !(d0 > piv_tol && d0.is_finite()) {
        return None;
    }
    let l10 = a01 / d0;
    let l20 = a02 / d0;
    let d1 = a11 - l10 * a01;
    if !(d1 > piv_tol && d1.is_finite()) {
        return None;
    }
    let l21 = (a12 - l20 * a01) / d1;
    let d2 = a22 - l20 * a02 - l21 * l21 * d1;
    if !(d2 > piv_tol && d2.is_finite()) {
        return None;
    }
    let y0 = -g.0[0];
    let y1 = -g.0[1] - l10 * y0;
    let y2 = -g.0[2] - l20 * y0 - l21 * y1;
    let z2 = y2 / d2;
    let z1 = y1 / d1 - l21 * z2;
    let z0 = y0 / d0 - l10 * z1 - l20 * z2;
    if z0.is_finite() && z1.is_finite() && z2.is_finite() {
        Some(Vec3::new(z0, z1, z2))
    } else {
        None
    }
}

/// Exact symmetric 3x3 `LDL^T` solve for `H * dx = -g`.
/// Returns `None` if `H` is not strictly positive definite or yields non-finite output.
#[inline]
pub fn solve_sym3x3_ldlt(h: Mat3, g: Vec3) -> Option<Vec3> {
    solve_sym6_ldlt(
        h.0[0][0],
        0.5 * (h.0[0][1] + h.0[1][0]),
        0.5 * (h.0[0][2] + h.0[2][0]),
        h.0[1][1],
        0.5 * (h.0[1][2] + h.0[2][1]),
        h.0[2][2],
        g,
    )
}

/// Shape-function gradient `g_k` of local corner `loc in 0..4` from `Bm = Dm^{-1}`.
#[inline]
fn local_grad_weight(bm: &Mat3, loc: usize) -> Vec3 {
    if loc == 0 {
        Vec3::new(
            -(bm.0[0][0] + bm.0[1][0] + bm.0[2][0]),
            -(bm.0[0][1] + bm.0[1][1] + bm.0[2][1]),
            -(bm.0[0][2] + bm.0[1][2] + bm.0[2][2]),
        )
    } else {
        let r = loc - 1;
        Vec3::new(bm.0[r][0], bm.0[r][1], bm.0[r][2])
    }
}

/// Compute deformation gradient `F = Ds * Bm` for a tetrahedron from vertex positions.
#[inline]
fn tet_deformation_gradient(x: &[Vec3], tet: [usize; 4], bm: &Mat3) -> Mat3 {
    let x0 = x[tet[0]];
    let ds = Mat3::from_cols(x[tet[1]] - x0, x[tet[2]] - x0, x[tet[3]] - x0);
    ds.mul_mat(*bm)
}

/// Smith et al. (2018) Stable Neo-Hookean strain energy density (zero at `F = I`).
#[inline]
fn snh_energy_density(f: &Mat3, mu: f64, lam_snh: f64, alpha_snh: f64) -> f64 {
    let mut i_c = 0.0;
    for r in 0..3 {
        for c in 0..3 {
            i_c += f.0[r][c] * f.0[r][c];
        }
    }
    let j = f.det();
    let dj = j - alpha_snh;
    let zero_offset = 0.5 * mu * mu / lam_snh;
    0.5 * mu * (i_c - 3.0) + 0.5 * lam_snh * dj * dj - zero_offset
}

/// Evaluate exact regularized SPD ground-contact normal + smooth Coulomb friction
/// gradient and 3x3 Hessian contribution for vertex `vi` on flat ground `z = ground_z`.
#[cfg(test)]
#[inline]
fn ground_contact_grad_hess(
    xi: Vec3,
    xpi: Vec3,
    dt_sub: f64,
    ground_z: f64,
    vertex_radius: f64,
    sdf_k: f64,
    sdf_c: f64,
    sdf_mu: f64,
) -> (Vec3, Mat3, bool) {
    let phi = xi.z() - ground_z;
    if !(phi < vertex_radius && sdf_k > 0.0) {
        return (Vec3::ZERO, Mat3::ZERO, false);
    }
    let d = vertex_radius - phi;
    let dt_safe = dt_sub.max(EPS_SAFE);
    let kd_c = if sdf_c > 0.0 { sdf_c / dt_safe } else { 0.0 };

    // Ground normal is identically +Z: accumulate scalar upper-triangle Hessian entries directly.
    let ux = xi.0[0] - xpi.0[0];
    let uy = xi.0[1] - xpi.0[1];
    let uz = xi.0[2] - xpi.0[2];
    let mut g = Vec3::new(0.0, 0.0, -sdf_k * d + kd_c * uz);
    let mut a00 = 0.0;
    let mut a01 = 0.0;
    let mut a11 = 0.0;
    let a22 = sdf_k + kd_c;

    // Smooth regularized Coulomb friction (matches `soft_fem_gpu.py` lines 4927-4945)
    if sdf_mu > 0.0 {
        let s2 = ux * ux + uy * uy;
        let eps_v = (dt_safe * 1e-3).max(1e-12);
        let denom2 = s2 + eps_v * eps_v;
        let denom = denom2.sqrt();
        let kf = (sdf_mu * sdf_k * d) / denom;
        let kf_tan = (kf * FRICTION_TAN_REG) / denom2;

        g.0[0] += ux * kf;
        g.0[1] += uy * kf;
        a00 = kf - ux * ux * kf_tan;
        a01 = -ux * uy * kf_tan;
        a11 = kf - uy * uy * kf_tan;
    }

    (
        g,
        Mat3([
            [a00, a01, 0.0],
            [a01, a11, 0.0],
            [0.0, 0.0, a22],
        ]),
        true,
    )
}

/// CPU FP64 Vertex Block Descent solver with graph coloring, post-sweep Chebyshev
/// acceleration (skipping contact vertices), and SPD contact-friction Hessians.
#[derive(Clone, Debug)]
pub struct VbdTetSolverRs {
    pub config: VbdTetConfig,
    pub mesh: VbdTetMesh,
    /// Current vertex positions `[V]`.
    pub x: Vec<Vec3>,
    /// Current vertex velocities `[V]`.
    pub v: Vec<Vec3>,
    /// Vertex pin mask `[V]`.
    pub pin_mask: Vec<bool>,
    /// Target positions for pinned vertices `[V]`.
    pub pin_pos: Vec<Vec3>,
    /// Derived Stable Neo-Hookean shear modulus `mu`.
    pub mu: f64,
    /// Derived Smith et al. (2018) shifted Lamé parameter `lam_snh = lam + mu`.
    pub lam_snh: f64,
    /// Derived rest-stress offset `alpha_snh = 1 + mu / lam_snh`.
    pub alpha_snh: f64,
    x_prev: Vec<Vec3>,
    x_tilde: Vec<Vec3>,
    x_k: Vec<Vec3>,
    x_cheb_prev: Vec<Vec3>,
    // Reusable parallel color-update scratch buffer (zero alloc per color/iter/substep).
    color_updates: Vec<Option<Vec3>>,
    // Per-substep cached previous-step Kelvin-Voigt quantities (constant across VBD iterations).
    tet_fp: Vec<Mat3>,
    tet_jp: Vec<f64>,
    v2t_fp_gk: Vec<Vec3>,
    v2t_jp: Vec<f64>,
    prev_cache_valid: bool,
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_vertex_grad_hess_sym(
    vi: usize,
    mesh: &VbdTetMesh,
    cfg: &VbdTetConfig,
    mu: f64,
    lam_snh: f64,
    alpha_snh: f64,
    x_cur: &[Vec3],
    x_prev: &[Vec3],
    x_tilde: &[Vec3],
    fp_gk_cache: Option<&[Vec3]>,
    jp_cache: Option<&[f64]>,
    inv_dt: f64,
    inv_h2: f64,
    kd_inv_dt: f64,
    h_scale: f64,
    dt_sub: f64,
) -> (Vec3, [f64; 6]) {
    let xi = x_cur[vi];
    let xpi = x_prev[vi];
    let yi = x_tilde[vi];

    let w_m = mesh.vertex_mass[vi].max(EPS_SAFE) * inv_h2;
    let mut g = (xi - yi) * w_m;
    let mut a00 = w_m;
    let mut a01 = 0.0;
    let mut a02 = 0.0;
    let mut a11 = w_m;
    let mut a12 = 0.0;
    let mut a22 = w_m;

    let ps = mesh.v2t_ptr[vi];
    let pe = mesh.v2t_ptr[vi + 1];
    for idx_e in ps..pe {
        let ti = mesh.v2t_tet[idx_e];
        let loc = mesh.v2t_loc[idx_e];
        let tet = mesh.tets[ti];
        let bm = &mesh.bm[ti];
        let vol = mesh.rest_volumes[ti];

        let f = tet_deformation_gradient(x_cur, tet, bm);
        let f0 = f.col(0);
        let f1 = f.col(1);
        let f2 = f.col(2);
        let c0 = f1.cross(f2);
        let c1 = f2.cross(f0);
        let c2 = f0.cross(f1);
        let j = f0.dot(c0);
        let jc = lam_snh * (j - alpha_snh);

        let gk = local_grad_weight(bm, loc);
        let ck = c0 * gk.x() + c1 * gk.y() + c2 * gk.z();
        let f_gk = f.mul_vec(gk);

        g += (f_gk * mu + ck * jc) * vol;

        if kd_inv_dt > 0.0 {
            let (fp_gk, jp) = if let (Some(fgc), Some(jc_arr)) = (fp_gk_cache, jp_cache) {
                (fgc[idx_e], jc_arr[idx_e])
            } else {
                let fp = tet_deformation_gradient(x_prev, tet, bm);
                (fp.mul_vec(gk), fp.det())
            };
            let dj_d = lam_snh * (j - jp);
            let kd_w = vol * kd_inv_dt;
            g += ((f_gk - fp_gk) * mu + ck * dj_d) * kd_w;
        }

        // Exact symmetric vertex block Hessian for Stable Neo-Hookean (d^2 J / dx_k^2 == 0).
        let ed = vol * h_scale * mu * gk.norm_sq();
        let lv = vol * h_scale * lam_snh;
        a00 += ed + ck.0[0] * ck.0[0] * lv;
        a01 += ck.0[0] * ck.0[1] * lv;
        a02 += ck.0[0] * ck.0[2] * lv;
        a11 += ed + ck.0[1] * ck.0[1] * lv;
        a12 += ck.0[1] * ck.0[2] * lv;
        a22 += ed + ck.0[2] * ck.0[2] * lv;
    }

    let phi = xi.z() - cfg.ground_z;
    if phi < cfg.vertex_radius && cfg.sdf_k > 0.0 {
        let d = cfg.vertex_radius - phi;
        let dt_safe = dt_sub.max(EPS_SAFE);
        let kd_c = if cfg.sdf_c > 0.0 {
            cfg.sdf_c * inv_dt
        } else {
            0.0
        };
        let ux = xi.0[0] - xpi.0[0];
        let uy = xi.0[1] - xpi.0[1];
        let uz = xi.0[2] - xpi.0[2];
        g.0[2] += -cfg.sdf_k * d + kd_c * uz;
        a22 += cfg.sdf_k + kd_c;

        if cfg.sdf_mu > 0.0 {
            let s2 = ux * ux + uy * uy;
            let eps_v = (dt_safe * 1e-3).max(1e-12);
            let denom2 = s2 + eps_v * eps_v;
            let denom = denom2.sqrt();
            let kf = (cfg.sdf_mu * cfg.sdf_k * d) / denom;
            let kf_tan = (kf * FRICTION_TAN_REG) / denom2;
            g.0[0] += ux * kf;
            g.0[1] += uy * kf;
            a00 += kf - ux * ux * kf_tan;
            a01 += -ux * uy * kf_tan;
            a11 += kf - uy * uy * kf_tan;
        }
    }

    (g, [a00, a01, a02, a11, a12, a22])
}

impl VbdTetSolverRs {
    /// Create a new VBD solver initialized at the mesh rest configuration.
    pub fn new(mesh: VbdTetMesh, config: VbdTetConfig) -> Result<Self, String> {
        let (mu, lam_snh, alpha_snh) = config.stable_neo_hookean_params()?;
        let nv = mesh.num_verts();
        let nt = mesh.num_tets();
        let ne = mesh.v2t_tet.len();
        let max_color_len = mesh.color_groups.iter().map(|g| g.len()).max().unwrap_or(0);
        let x = mesh.rest_verts.clone();
        let v = vec![Vec3::ZERO; nv];
        let pin_mask = vec![false; nv];
        let pin_pos = x.clone();
        let x_prev = x.clone();
        let x_tilde = x.clone();
        let x_k = x.clone();
        let x_cheb_prev = x.clone();
        let color_updates = if max_color_len >= VBD_COLOR_PAR_THRESHOLD {
            vec![None; max_color_len]
        } else {
            Vec::new()
        };
        let (tet_fp, tet_jp, v2t_fp_gk, v2t_jp) = if config.kelvin_beta > 0.0 {
            (
                vec![Mat3::ZERO; nt],
                vec![0.0; nt],
                vec![Vec3::ZERO; ne],
                vec![0.0; ne],
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };
        Ok(Self {
            config,
            mesh,
            x,
            v,
            pin_mask,
            pin_pos,
            mu,
            lam_snh,
            alpha_snh,
            x_prev,
            x_tilde,
            x_k,
            x_cheb_prev,
            color_updates,
            tet_fp,
            tet_jp,
            v2t_fp_gk,
            v2t_jp,
            prev_cache_valid: false,
        })
    }

    /// Reset positions and velocities back to the rest state (preserving pins).
    pub fn reset(&mut self) {
        self.x.copy_from_slice(&self.mesh.rest_verts);
        self.v.fill(Vec3::ZERO);
        for i in 0..self.mesh.num_verts() {
            if self.pin_mask[i] {
                self.x[i] = self.pin_pos[i];
            }
        }
        self.x_prev.copy_from_slice(&self.x);
        self.x_tilde.copy_from_slice(&self.x);
        self.x_k.copy_from_slice(&self.x);
        self.x_cheb_prev.copy_from_slice(&self.x);
        self.prev_cache_valid = false;
    }

    /// Configure pinned vertices and optional target positions (defaults to current `x`).
    pub fn set_pins(&mut self, mask: &[bool], target_pos: Option<&[Vec3]>) -> Result<(), String> {
        let nv = self.mesh.num_verts();
        if mask.len() != nv {
            return Err(format!("pin mask length {} != V ({nv})", mask.len()));
        }
        if let Some(pos) = target_pos {
            if pos.len() != nv {
                return Err(format!("pin target_pos length {} != V ({nv})", pos.len()));
            }
            self.pin_pos.copy_from_slice(pos);
        } else {
            self.pin_pos.copy_from_slice(&self.x);
        }
        self.pin_mask.copy_from_slice(mask);
        for i in 0..nv {
            if self.pin_mask[i] {
                self.x[i] = self.pin_pos[i];
                self.v[i] = Vec3::ZERO;
            }
        }
        Ok(())
    }

    /// Assemble the exact 3x3 gradient and SPD diagonal block Hessian at vertex `vi`
    /// given the current positions `x_cur`, previous substep positions `x_prev`, and
    /// inertial prediction `x_tilde`.
    pub fn eval_vertex_grad_hess(
        &self,
        vi: usize,
        x_cur: &[Vec3],
        x_prev: &[Vec3],
        x_tilde: &[Vec3],
        dt_sub: f64,
    ) -> (Vec3, Mat3) {
        let inv_dt = 1.0 / dt_sub.max(EPS_SAFE);
        let inv_h2 = inv_dt * inv_dt;
        let kd_inv_dt = if self.config.kelvin_beta > 0.0 {
            self.config.kelvin_beta * inv_dt
        } else {
            0.0
        };
        let h_scale = 1.0 + kd_inv_dt;
        let (g, hs) = eval_vertex_grad_hess_sym(
            vi,
            &self.mesh,
            &self.config,
            self.mu,
            self.lam_snh,
            self.alpha_snh,
            x_cur,
            x_prev,
            x_tilde,
            None,
            None,
            inv_dt,
            inv_h2,
            kd_inv_dt,
            h_scale,
            dt_sub,
        );
        (
            g,
            Mat3([
                [hs[0], hs[1], hs[2]],
                [hs[1], hs[3], hs[4]],
                [hs[2], hs[4], hs[5]],
            ]),
        )
    }

    /// Evaluate the conservative incremental potential `E(x)` (inertial + Stable Neo-Hookean
    /// elastic + normal ground penalty) at the current state `self.x`.
    /// Note: omits non-conservative damping (`kelvin_beta`, `sdf_c`) and friction (`sdf_mu`).
    pub fn incremental_potential(&self, dt_sub: f64) -> f64 {
        let inv_dt = 1.0 / dt_sub.max(EPS_SAFE);
        let inv_h2 = inv_dt * inv_dt;

        let mut e_inert = 0.0;
        let mut e_contact = 0.0;
        for vi in 0..self.mesh.num_verts() {
            let d_y = self.x[vi] - self.x_tilde[vi];
            e_inert += 0.5 * self.mesh.vertex_mass[vi].max(EPS_SAFE) * inv_h2 * d_y.norm_sq();
            let phi = self.x[vi].z() - self.config.ground_z;
            if phi < self.config.vertex_radius && self.config.sdf_k > 0.0 {
                let d = self.config.vertex_radius - phi;
                e_contact += 0.5 * self.config.sdf_k * d * d;
            }
        }

        let mut e_el = 0.0;
        for ti in 0..self.mesh.num_tets() {
            let f = tet_deformation_gradient(&self.x, self.mesh.tets[ti], &self.mesh.bm[ti]);
            e_el += self.mesh.rest_volumes[ti] * snh_energy_density(&f, self.mu, self.lam_snh, self.alpha_snh);
        }

        e_inert + e_el + e_contact
    }

    /// Compute the minimum deformation gradient determinant `min det(F)` across all tets.
    pub fn min_det_f(&self) -> f64 {
        let mut min_j = f64::INFINITY;
        for ti in 0..self.mesh.num_tets() {
            let f = tet_deformation_gradient(&self.x, self.mesh.tets[ti], &self.mesh.bm[ti]);
            min_j = min_j.min(f.det());
        }
        min_j
    }

    /// Compute the minimum vertex `z` coordinate.
    pub fn min_z(&self) -> f64 {
        self.x.iter().map(|p| p.z()).fold(f64::INFINITY, f64::min)
    }

    /// Compute the Chebyshev relaxation factor `omega_k` for iteration `it`.
    #[inline]
    pub fn chebyshev_omega(it: usize, rho2: f64, prev_omega: f64) -> f64 {
        if it == 0 {
            1.0
        } else if it == 1 {
            2.0 / (2.0 - rho2)
        } else {
            4.0 / (4.0 - rho2 * prev_omega)
        }
    }

    /// Execute the inertial prediction stage of a single substep.
    pub fn predict_substep(&mut self, dt_sub: f64, ext_forces: Option<&[Vec3]>) {
        let nv = self.mesh.num_verts();
        if !(dt_sub.is_finite() && dt_sub > 0.0) {
            for vi in 0..nv {
                if self.pin_mask[vi] {
                    let p = self.pin_pos[vi];
                    self.x_prev[vi] = p;
                    self.x_tilde[vi] = p;
                    self.x[vi] = p;
                    self.x_cheb_prev[vi] = p;
                    self.v[vi] = Vec3::ZERO;
                }
            }
            self.prev_cache_valid = false;
            return;
        }
        let damp = 1.0 / (1.0 + self.config.rayleigh_alpha.max(0.0) * dt_sub);
        let g = self.config.gravity;
        let max_sp = self.config.max_speed;
        let rho = self.config.vbd_chebyshev_rho;
        let use_cheb = rho.is_finite() && rho > 0.0 && rho < 1.0;

        for vi in 0..nv {
            if self.pin_mask[vi] {
                let p = self.pin_pos[vi];
                self.x_prev[vi] = p;
                self.x_tilde[vi] = p;
                self.x[vi] = p;
                self.x_cheb_prev[vi] = p;
                self.v[vi] = Vec3::ZERO;
                continue;
            }
            let x0 = self.x[vi];
            self.x_prev[vi] = x0;
            let m = self.mesh.vertex_mass[vi].max(EPS_SAFE);
            let f_ext = ext_forces.and_then(|ef| ef.get(vi).copied()).unwrap_or(Vec3::ZERO);
            let acc = g + f_ext / m;
            let mut vn = (self.v[vi] + acc * dt_sub) * damp;
            if max_sp > 0.0 && max_sp.is_finite() {
                let sp2 = vn.norm_sq();
                if !sp2.is_finite() {
                    vn = Vec3::ZERO;
                } else if sp2 > max_sp * max_sp {
                    vn = vn * (max_sp / sp2.sqrt());
                }
            }
            let tx = x0 + vn * dt_sub;
            self.x_tilde[vi] = tx;
            self.x[vi] = tx;
            if use_cheb {
                self.x_cheb_prev[vi] = tx;
            }
        }

        // Precompute F(x_prev) and det(F(x_prev)) once per substep across all VBD iterations.
        if self.config.kelvin_beta > 0.0 {
            let nt = self.mesh.num_tets();
            let ne = self.mesh.v2t_tet.len();
            if self.tet_fp.len() != nt {
                self.tet_fp.resize(nt, Mat3::ZERO);
                self.tet_jp.resize(nt, 0.0);
            }
            if self.v2t_fp_gk.len() != ne {
                self.v2t_fp_gk.resize(ne, Vec3::ZERO);
                self.v2t_jp.resize(ne, 0.0);
            }
            for ti in 0..nt {
                let fp =
                    tet_deformation_gradient(&self.x_prev, self.mesh.tets[ti], &self.mesh.bm[ti]);
                self.tet_fp[ti] = fp;
                self.tet_jp[ti] = fp.det();
            }
            for idx_e in 0..ne {
                let ti = self.mesh.v2t_tet[idx_e];
                let loc = self.mesh.v2t_loc[idx_e];
                let gk = local_grad_weight(&self.mesh.bm[ti], loc);
                self.v2t_fp_gk[idx_e] = self.tet_fp[ti].mul_vec(gk);
                self.v2t_jp[idx_e] = self.tet_jp[ti];
            }
            self.prev_cache_valid = true;
        } else {
            self.prev_cache_valid = false;
        }
    }

    /// Execute a single colored Gauss-Seidel VBD sweep (Rayon-parallel within each color),
    /// optionally followed by post-sweep Chebyshev acceleration skipping contact vertices.
    pub fn vbd_iteration(&mut self, it: usize, dt_sub: f64, omega_prev: f64) -> f64 {
        if !(dt_sub.is_finite() && dt_sub > 0.0) {
            return 1.0;
        }
        let rho = self.config.vbd_chebyshev_rho;
        let use_cheb = rho.is_finite() && rho > 0.0 && rho < 1.0;
        let rho2 = rho * rho;
        let omega = if use_cheb {
            Self::chebyshev_omega(it, rho2, omega_prev)
        } else {
            1.0
        };

        if use_cheb && it > 0 {
            self.x_k.copy_from_slice(&self.x);
        }

        let inv_dt = 1.0 / dt_sub.max(EPS_SAFE);
        let inv_h2 = inv_dt * inv_dt;
        let kd_inv_dt = if self.config.kelvin_beta > 0.0 {
            self.config.kelvin_beta * inv_dt
        } else {
            0.0
        };
        let h_scale = 1.0 + kd_inv_dt;
        let use_prev_cache = self.prev_cache_valid
            && kd_inv_dt > 0.0
            && self.v2t_fp_gk.len() == self.mesh.v2t_tet.len()
            && self.v2t_jp.len() == self.mesh.v2t_tet.len();
        let fp_gk_cache = if use_prev_cache {
            Some(self.v2t_fp_gk.as_slice())
        } else {
            None
        };
        let jp_cache = if use_prev_cache {
            Some(self.v2t_jp.as_slice())
        } else {
            None
        };

        // Race-free colored Gauss-Seidel sweep: no two vertices in one color share a tet.
        // Sequential path skips Rayon barrier overhead and writes in-place for small colors;
        // parallel path reuses pre-allocated `self.color_updates` with zero heap allocations.
        for color_verts in &self.mesh.color_groups {
            let n_c = color_verts.len();
            if n_c < VBD_COLOR_PAR_THRESHOLD {
                for &vi in color_verts {
                    if self.pin_mask[vi] {
                        continue;
                    }
                    let x_new_opt = {
                        let (g, hs) = eval_vertex_grad_hess_sym(
                            vi,
                            &self.mesh,
                            &self.config,
                            self.mu,
                            self.lam_snh,
                            self.alpha_snh,
                            &self.x,
                            &self.x_prev,
                            &self.x_tilde,
                            fp_gk_cache,
                            jp_cache,
                            inv_dt,
                            inv_h2,
                            kd_inv_dt,
                            h_scale,
                            dt_sub,
                        );
                        let dx_opt =
                            solve_sym6_ldlt(hs[0], hs[1], hs[2], hs[3], hs[4], hs[5], g).or_else(
                                || {
                                    let h = Mat3([
                                        [hs[0], hs[1], hs[2]],
                                        [hs[1], hs[3], hs[4]],
                                        [hs[2], hs[4], hs[5]],
                                    ]);
                                    let h_max = h.max_abs();
                                    if !h_max.is_finite() {
                                        return None;
                                    }
                                    let min_eig = EPS_SAFE.max(1e-9 * h_max);
                                    let h_spd = h.project_spd(min_eig);
                                    solve_sym3x3_ldlt(h_spd, g)
                                },
                            );
                        dx_opt.map(|dx| self.x[vi] + dx)
                    };
                    if let Some(x_new) = x_new_opt {
                        self.x[vi] = x_new;
                    }
                }
            } else {
                if self.color_updates.len() < n_c {
                    self.color_updates.resize(n_c, None);
                }
                let mesh = &self.mesh;
                let cfg = &self.config;
                let mu = self.mu;
                let lam_snh = self.lam_snh;
                let alpha_snh = self.alpha_snh;
                let x_ref = &self.x;
                let x_prev_ref = &self.x_prev;
                let x_tilde_ref = &self.x_tilde;
                let pin_ref = &self.pin_mask;
                let out_slice = &mut self.color_updates[..n_c];

                color_verts
                    .par_iter()
                    .zip(out_slice.par_iter_mut())
                    .for_each(|(&vi, slot)| {
                        if pin_ref[vi] {
                            *slot = None;
                            return;
                        }
                        let (g, hs) = eval_vertex_grad_hess_sym(
                            vi,
                            mesh,
                            cfg,
                            mu,
                            lam_snh,
                            alpha_snh,
                            x_ref,
                            x_prev_ref,
                            x_tilde_ref,
                            fp_gk_cache,
                            jp_cache,
                            inv_dt,
                            inv_h2,
                            kd_inv_dt,
                            h_scale,
                            dt_sub,
                        );
                        let dx_opt =
                            solve_sym6_ldlt(hs[0], hs[1], hs[2], hs[3], hs[4], hs[5], g).or_else(
                                || {
                                    let h = Mat3([
                                        [hs[0], hs[1], hs[2]],
                                        [hs[1], hs[3], hs[4]],
                                        [hs[2], hs[4], hs[5]],
                                    ]);
                                    let h_max = h.max_abs();
                                    if !h_max.is_finite() {
                                        return None;
                                    }
                                    let min_eig = EPS_SAFE.max(1e-9 * h_max);
                                    let h_spd = h.project_spd(min_eig);
                                    solve_sym3x3_ldlt(h_spd, g)
                                },
                            );
                        *slot = dx_opt.map(|dx| x_ref[vi] + dx);
                    });

                for (&vi, opt) in color_verts.iter().zip(&self.color_updates[..n_c]) {
                    if let Some(x_new) = *opt {
                        self.x[vi] = x_new;
                    }
                }
            }
        }

        // Post-sweep Chebyshev extrapolation: skip vertices currently in ground contact
        // (and reset their history) to prevent rebound / penetration overshoot.
        if use_cheb && it > 0 {
            let ground_z = self.config.ground_z;
            let vr = self.config.vertex_radius;
            let sdf_k = self.config.sdf_k;
            let pin_ref = &self.pin_mask;
            let x_k_ref = &self.x_k;
            let nv = self.x.len();

            if nv < VBD_CHEB_PAR_THRESHOLD {
                for vi in 0..nv {
                    if pin_ref[vi] {
                        continue;
                    }
                    let gx = self.x[vi];
                    if !gx.x().is_finite() || !gx.y().is_finite() || !gx.z().is_finite() {
                        self.x_cheb_prev[vi] = x_k_ref[vi];
                        continue;
                    }
                    if sdf_k > 0.0 && (gx.z() - ground_z) < vr {
                        self.x_cheb_prev[vi] = gx;
                        continue;
                    }
                    let old_km1 = self.x_cheb_prev[vi];
                    self.x_cheb_prev[vi] = x_k_ref[vi];
                    self.x[vi] = old_km1 + (gx - old_km1) * omega;
                }
            } else {
                self.x
                    .par_iter_mut()
                    .zip(self.x_cheb_prev.par_iter_mut())
                    .enumerate()
                    .for_each(|(vi, (x_i, x_km1_i))| {
                        if pin_ref[vi] {
                            return;
                        }
                        let gx = *x_i;
                        if !gx.x().is_finite() || !gx.y().is_finite() || !gx.z().is_finite() {
                            *x_km1_i = x_k_ref[vi];
                            return;
                        }
                        if sdf_k > 0.0 && (gx.z() - ground_z) < vr {
                            *x_km1_i = gx;
                            return;
                        }
                        let old_km1 = *x_km1_i;
                        *x_km1_i = x_k_ref[vi];
                        *x_i = old_km1 + (gx - old_km1) * omega;
                    });
            }
        }

        omega
    }

    /// Finalize vertex velocities after VBD sweeps and enforce Dirichlet pins.
    pub fn finalize_substep(&mut self, dt_sub: f64) {
        if !(dt_sub.is_finite() && dt_sub > 0.0) {
            for vi in 0..self.mesh.num_verts() {
                if self.pin_mask[vi] {
                    self.x[vi] = self.pin_pos[vi];
                    self.v[vi] = Vec3::ZERO;
                }
            }
            return;
        }
        let inv_dt = 1.0 / dt_sub.max(EPS_SAFE);
        let max_sp = self.config.max_speed;
        for vi in 0..self.mesh.num_verts() {
            if self.pin_mask[vi] {
                self.x[vi] = self.pin_pos[vi];
                self.v[vi] = Vec3::ZERO;
                continue;
            }
            let mut vn = (self.x[vi] - self.x_prev[vi]) * inv_dt;
            if max_sp > 0.0 && max_sp.is_finite() {
                let sp2 = vn.norm_sq();
                if !sp2.is_finite() {
                    vn = Vec3::ZERO;
                } else if sp2 > max_sp * max_sp {
                    vn = vn * (max_sp / sp2.sqrt());
                }
            }
            self.v[vi] = vn;
        }
    }

    /// Advance the soft-tet state over `dt` (defaults to `config.dt`) with `substeps`
    /// implicit substeps (defaults to `config.substeps`).
    pub fn step(
        &mut self,
        dt: Option<f64>,
        ext_forces: Option<&[Vec3]>,
        substeps: Option<usize>,
    ) -> Result<(), String> {
        let dt_tot = dt.unwrap_or(self.config.dt);
        if !(dt_tot.is_finite() && dt_tot >= 0.0) {
            return Err(format!("dt must be finite and >= 0, got {dt_tot}"));
        }
        if dt_tot == 0.0 {
            return Ok(());
        }
        if let Some(ef) = ext_forces {
            if ef.len() != self.mesh.num_verts() {
                return Err(format!(
                    "ext_forces length {} != V ({})",
                    ef.len(),
                    self.mesh.num_verts()
                ));
            }
        }
        let n_sub = substeps.unwrap_or(self.config.substeps).max(1);
        let dt_sub = dt_tot / (n_sub as f64);

        for _ in 0..n_sub {
            self.predict_substep(dt_sub, ext_forces);
            let mut omega = 1.0;
            for it in 0..self.config.vbd_iters {
                omega = self.vbd_iteration(it, dt_sub, omega);
            }
            self.finalize_substep(dt_sub);
        }
        Ok(())
    }

    /// Verify all positions and velocities are finite.
    pub fn is_finite(&self) -> bool {
        let ok_x = self
            .x
            .iter()
            .all(|p| p.x().is_finite() && p.y().is_finite() && p.z().is_finite());
        let ok_v = self
            .v
            .iter()
            .all(|u| u.x().is_finite() && u.y().is_finite() && u.z().is_finite());
        ok_x && ok_v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_default_box(origin_z: f64, cheb_rho: f64) -> VbdTetSolverRs {
        let mesh = VbdTetMesh::make_tet_box(2, 2, 2, [0.1, 0.1, 0.1], Vec3::new(-0.05, -0.05, origin_z), 1100.0)
            .expect("tet box mesh");
        let cfg = VbdTetConfig {
            dt: 0.002,
            substeps: 8,
            vbd_iters: 12,
            vbd_chebyshev_rho: cheb_rho,
            youngs_modulus: 6.0e4,
            poisson_ratio: 0.35,
            density: 1100.0,
            rayleigh_alpha: 1.5,
            kelvin_beta: 0.003,
            sdf_k: 4.0e4,
            sdf_c: 60.0,
            sdf_mu: 0.5,
            vertex_radius: 0.008,
            ground_z: 0.0,
            gravity: Vec3::new(0.0, 0.0, -9.81),
            max_speed: 30.0,
        };
        VbdTetSolverRs::new(mesh, cfg).expect("solver init")
    }

    #[test]
    fn test_gravity_drop_no_penetration_or_inversion() {
        let mut solver = make_default_box(0.08, 0.0);
        for _ in 0..120 {
            solver.step(None, None, None).expect("step");
        }
        assert!(solver.is_finite());
        assert!(
            solver.min_z() >= 0.0,
            "expected min_z >= 0.0, got {}",
            solver.min_z()
        );
        let min_j = solver.min_det_f();
        assert!(
            min_j > 0.5,
            "expected min_det_F > 0.5, got {min_j}"
        );
    }

    #[test]
    fn test_post_sweep_chebyshev_no_overshoot_on_ground() {
        let mut solver_cheb = make_default_box(0.05, 0.75);
        let mut solver_gs = make_default_box(0.05, 0.0);
        let mut min_z_cheb = f64::INFINITY;
        let mut max_z_cheb = f64::NEG_INFINITY;
        for _ in 0..120 {
            solver_cheb.step(None, None, None).expect("cheb step");
            solver_gs.step(None, None, None).expect("gs step");
            min_z_cheb = min_z_cheb.min(solver_cheb.min_z());
            let top = solver_cheb.x.iter().map(|p| p.z()).fold(f64::NEG_INFINITY, f64::max);
            max_z_cheb = max_z_cheb.max(top);
        }
        assert!(solver_cheb.is_finite());
        assert!(
            min_z_cheb >= 0.0,
            "post-sweep Chebyshev should not overshoot below ground: min_z={min_z_cheb}"
        );
        assert!(
            max_z_cheb < 0.20,
            "post-sweep Chebyshev should not amplify rebound overshoot: max_z={max_z_cheb}"
        );
        assert!(solver_cheb.min_det_f() > 0.5);
        // Settled height agrees closely with plain Gauss-Seidel VBD
        assert!((solver_cheb.min_z() - solver_gs.min_z()).abs() < 5e-3);
    }

    #[test]
    fn test_energy_reduction_across_vbd_iterations() {
        let mesh = VbdTetMesh::make_tet_box(2, 2, 2, [0.1, 0.1, 0.1], Vec3::new(-0.05, -0.05, 0.05), 1100.0)
            .expect("mesh");
        let cfg = VbdTetConfig {
            kelvin_beta: 0.0,
            sdf_mu: 0.0,
            sdf_c: 0.0,
            vbd_chebyshev_rho: 0.0,
            vbd_iters: 15,
            youngs_modulus: 8.0e4,
            sdf_k: 2.0e4,
            vertex_radius: 0.01,
            ..Default::default()
        };
        let mut solver = VbdTetSolverRs::new(mesh, cfg).expect("solver");
        // Apply a finite non-uniform strain perturbation so elastic energy is non-trivial
        for (i, p) in solver.x.iter_mut().enumerate() {
            let phase = (i as f64) * 0.7;
            *p += Vec3::new(0.008 * phase.sin(), 0.006 * phase.cos(), -0.005 * (phase * 1.3).sin());
        }
        let dt_sub = 0.001;
        solver.predict_substep(dt_sub, None);
        let mut energies = Vec::with_capacity(16);
        energies.push(solver.incremental_potential(dt_sub));
        let mut omega = 1.0;
        for it in 0..15 {
            omega = solver.vbd_iteration(it, dt_sub, omega);
            energies.push(solver.incremental_potential(dt_sub));
        }
        for w in energies.windows(2) {
            assert!(
                w[1] <= w[0] + 1e-10,
                "VBD iteration should decrease incremental potential: {} -> {}",
                w[0],
                w[1]
            );
        }
        // Verify significant decrease toward the exact stationary incremental potential minimum
        assert!(
            energies.last().unwrap() < &(energies[0] - 0.5),
            "expected substantial potential drop: {} -> {}",
            energies[0],
            energies.last().unwrap()
        );
        let n = energies.len();
        assert!(
            (energies[n - 1] - energies[n - 2]).abs() < 1e-6,
            "expected VBD convergence within 15 iters: {} -> {}",
            energies[n - 2],
            energies[n - 1]
        );
    }

    #[test]
    fn test_pinned_vertices_stay_fixed() {
        let mut solver = make_default_box(0.10, 0.7);
        let z_top = 0.20;
        let mask: Vec<bool> = solver
            .mesh
            .rest_verts
            .iter()
            .map(|p| (p.z() - z_top).abs() < 1e-9)
            .collect();
        let pinned_targets = solver.x.clone();
        solver.set_pins(&mask, Some(&pinned_targets)).expect("pins");
        for _ in 0..40 {
            solver.step(None, None, None).expect("step");
        }
        assert!(solver.is_finite());
        for (i, &is_pin) in mask.iter().enumerate() {
            if is_pin {
                assert!(
                    (solver.x[i] - pinned_targets[i]).norm() < 1e-14,
                    "pinned vertex {i} drifted"
                );
                assert!(solver.v[i].norm() < 1e-14, "pinned vertex {i} velocity non-zero");
            }
        }
        let avg_free_drop: f64 = solver
            .x
            .iter()
            .enumerate()
            .filter(|(i, _)| !mask[*i])
            .map(|(i, p)| pinned_targets[i].z() - p.z())
            .sum::<f64>()
            / (mask.iter().filter(|&&m| !m).count() as f64);
        assert!(avg_free_drop > 1e-4, "free vertices should sag under gravity");
    }

    #[test]
    fn test_snh_grad_and_hess_fd_parity_and_friction_spd() {
        let mesh = VbdTetMesh::make_tet_box(1, 1, 1, [0.1, 0.1, 0.1], Vec3::new(0.0, 0.0, 0.0), 1000.0)
            .expect("mesh");
        let cfg = VbdTetConfig {
            kelvin_beta: 0.0,
            sdf_mu: 0.0,
            sdf_c: 0.0,
            sdf_k: 1.0e4,
            vertex_radius: 0.02,
            youngs_modulus: 5.0e4,
            poisson_ratio: 0.3,
            ..Default::default()
        };
        let mut solver = VbdTetSolverRs::new(mesh, cfg).expect("solver");
        let dt_sub = 0.002;
        solver.predict_substep(dt_sub, None);
        // Perturb vertex 0 into ground contact + shear
        solver.x[0] = Vec3::new(0.012, -0.007, 0.006);
        let vi = 0;
        let (g_ana, h_ana) =
            solver.eval_vertex_grad_hess(vi, &solver.x, &solver.x_prev, &solver.x_tilde, dt_sub);

        let eps = 1e-6;
        let x0 = solver.x[vi];
        let mut g_fd = Vec3::ZERO;
        let mut h_fd = Mat3::ZERO;
        for a in 0..3 {
            let mut xp = x0;
            xp.0[a] += eps;
            solver.x[vi] = xp;
            let ep = solver.incremental_potential(dt_sub);
            let (gp, _) =
                solver.eval_vertex_grad_hess(vi, &solver.x, &solver.x_prev, &solver.x_tilde, dt_sub);

            let mut xm = x0;
            xm.0[a] -= eps;
            solver.x[vi] = xm;
            let em = solver.incremental_potential(dt_sub);
            let (gm, _) =
                solver.eval_vertex_grad_hess(vi, &solver.x, &solver.x_prev, &solver.x_tilde, dt_sub);

            g_fd.0[a] = (ep - em) / (2.0 * eps);
            let col = (gp - gm) / (2.0 * eps);
            for r in 0..3 {
                h_fd.0[r][a] = col.0[r];
            }
        }
        solver.x[vi] = x0;
        assert!((g_ana - g_fd).norm() < 1e-5 * g_ana.norm().max(1.0));
        assert!((h_ana - h_fd).max_abs() < 1e-3 * h_ana.max_abs().max(1.0));

        // Verify regularized Coulomb friction Hessian is strictly SPD for arbitrary tangential slip
        let (_gf, hf, hit) = ground_contact_grad_hess(
            Vec3::new(0.005, -0.003, 0.001),
            Vec3::new(0.0, 0.0, 0.004),
            0.002,
            0.0,
            0.01,
            2.0e4,
            25.0,
            0.7,
        );
        assert!(hit);
        let (evals, _) = hf.sym_eigen();
        for &ev in &evals {
            assert!(ev > 0.0, "expected strictly positive contact+friction eigenvalue, got {ev}");
        }
    }

    #[test]
    fn test_edge_cases_singular_ldlt_inverted_tet_zero_dt_and_empty_tets() {
        // Scaled singular 3x3 matrix must be rejected by relative pivot tolerance.
        let h_sing = Mat3([
            [1e12, 1e12, 0.0],
            [1e12, 1e12, 0.0],
            [0.0, 0.0, 1e12],
        ]);
        assert!(solve_sym3x3_ldlt(h_sing, Vec3::new(1.0, 2.0, 3.0)).is_none());
        assert!(solve_sym3x3_ldlt(Mat3::ZERO, Vec3::EX).is_none());
        assert!(solve_sym3x3_ldlt(Mat3::diag([-1.0, 1.0, 1.0]), Vec3::EX).is_none());
        assert!(solve_sym3x3_ldlt(Mat3::diag([f64::NAN, 1.0, 1.0]), Vec3::EX).is_none());

        // Zero-dt ground contact with zero tangential slip must stay finite (no 0/0).
        let (gc, hc, hit) = ground_contact_grad_hess(
            Vec3::new(0.0, 0.0, 0.001),
            Vec3::new(0.0, 0.0, 0.001),
            0.0,
            0.0,
            0.01,
            1e4,
            10.0,
            0.6,
        );
        assert!(hit);
        assert!(gc.x().is_finite() && gc.y().is_finite() && gc.z().is_finite());
        assert!(hc.max_abs().is_finite());

        // Zero-volume rest tet must return Err cleanly.
        let flat_verts = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.5, 0.5, 0.0),
        ];
        assert!(VbdTetMesh::new(flat_verts, vec![[0, 1, 2, 3]], 1000.0).is_err());

        // Empty tet list mesh steps safely without panic.
        let pts_only = VbdTetMesh::new(vec![Vec3::new(0.0, 0.0, 0.1)], Vec::new(), 1000.0).unwrap();
        let mut s_empty = VbdTetSolverRs::new(pts_only, VbdTetConfig::default()).unwrap();
        s_empty.step(Some(0.002), None, Some(2)).unwrap();
        assert!(s_empty.is_finite());

        // Inverted tet (det(F) < 0) remains strictly finite and recovers under VBD sweeps.
        let mut solver = make_default_box(0.05, 0.7);
        solver.x[0] = solver.x[0] + Vec3::new(0.0, 0.0, 0.25); // severely invert corner tets
        assert!(solver.min_det_f() < 0.0);
        for _ in 0..20 {
            solver.step(None, None, None).unwrap();
        }
        assert!(solver.is_finite());
        assert!(solver.min_det_f() > 0.0, "expected inverted tet to recover, min_det_f={}", solver.min_det_f());

        // Direct zero/NaN dt calls are safe no-ops.
        let v_before = solver.v.clone();
        solver.predict_substep(0.0, None);
        assert_eq!(solver.vbd_iteration(1, f64::NAN, 1.0), 1.0);
        solver.finalize_substep(0.0);
        assert_eq!(solver.v, v_before);
        assert!(solver.step(Some(-0.001), None, None).is_err());
        assert!(solver.step(Some(f64::NAN), None, None).is_err());
    }
}
