//! Wave 7 Multi-Material MLS-MPM Constitutive Models (FP64 CPU Reference + CUDA C++ Emitter).
//!
//! Faithful Rust port of `mpm_eval_stress_return_device`, `drucker_prager_step`, and `svd3x3`
//! from `flexgraph.continuum.granular_gpu`:
//! - [`MpmMaterialKind::DruckerPrager`] (mode 0): Klár et al. (SIGGRAPH 2016, §4.3) Hencky-strain
//!   Drucker-Prager plasticity with excess plastic log-volume `vc` preventing cyclic swelling.
//! - [`MpmMaterialKind::Snow`] (mode 1): Stomakhin et al. (2013) snow elastoplasticity with
//!   principal stretch clamping `[1 - theta_c, 1 + theta_s]` and exponential `J_p` hardening.
//! - [`MpmMaterialKind::VonMises`] (mode 2): J2 Hencky elastoplasticity with volume-conserving
//!   deviatoric return mapping `||2*mu*eps_dev||_F <= sqrt(2/3) * yield_stress_pa`.
//! - [`MpmMaterialKind::Fluid`] (mode 3): weakly-compressible Tait EOS fluid with tension cutoff
//!   `p = max(fluid_bulk * (J_f^{-gamma} - 1), 0)` and Newtonian shear viscosity.
//! - [`MpmMaterialKind::Corotated`] (mode 4): fixed-corotated hyperelasticity.
//!
//! Also provides [`cuda_mpm_stress_return_source`] emitting the matching CUDA C++ device helpers
//! for embedding into `nvrtc_driver` kernels.

use fg_math::{Mat3, Vec3};
use serde::{Deserialize, Serialize};
use std::f64::consts::LN_10;

const EPS_SAFE: f64 = 1e-12;
const SQRT_2_3: f64 = 0.816_496_580_927_726;

/// Supported Wave 7 MLS-MPM constitutive material modes matching `_MPM_MATERIAL_MODES`.
#[repr(i32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MpmMaterialKind {
    /// Klár et al. (2016) Hencky-strain Drucker-Prager granular/cohesive soil (`mat_mode = 0`).
    #[default]
    DruckerPrager = 0,
    /// Stomakhin et al. (2013) snow with stretch clamp and `J_p` hardening (`mat_mode = 1`).
    Snow = 1,
    /// J2 Von Mises Hencky elastoplasticity (`mat_mode = 2`).
    VonMises = 2,
    /// Weakly-compressible Tait EOS fluid with Newtonian viscosity (`mat_mode = 3`).
    Fluid = 3,
    /// Fixed-corotated hyperelastic solid (`mat_mode = 4`).
    Corotated = 4,
}

impl MpmMaterialKind {
    /// Integer `mat_mode` identifier shared with CUDA kernels.
    #[inline]
    pub const fn mode_id(self) -> i32 {
        self as i32
    }

    /// Canonical lowercase name matching Python `_MPM_MATERIAL_MODES`.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::DruckerPrager => "drucker_prager",
            Self::Snow => "snow",
            Self::VonMises => "von_mises",
            Self::Fluid => "fluid",
            Self::Corotated => "corotated",
        }
    }

    /// Parse material name case-insensitively.
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "drucker_prager" => Some(Self::DruckerPrager),
            "snow" => Some(Self::Snow),
            "von_mises" => Some(Self::VonMises),
            "fluid" => Some(Self::Fluid),
            "corotated" => Some(Self::Corotated),
            _ => None,
        }
    }

    /// Convert CUDA integer `mat_mode` back to [`MpmMaterialKind`].
    pub const fn from_mode_id(id: i32) -> Option<Self> {
        match id {
            0 => Some(Self::DruckerPrager),
            1 => Some(Self::Snow),
            2 => Some(Self::VonMises),
            3 => Some(Self::Fluid),
            4 => Some(Self::Corotated),
            _ => None,
        }
    }
}

/// Convert Mohr-Coulomb cohesion `c [Pa]` to Hencky volumetric threshold `c_eps = c * cot(phi) / K`.
///
/// Exact match to Python `granular_gpu.cohesion_pa_to_hencky`.
pub fn cohesion_pa_to_hencky(
    cohesion_pa: f64,
    youngs_modulus: f64,
    poisson_ratio: f64,
    friction_angle_deg: f64,
) -> f64 {
    if !cohesion_pa.is_finite()
        || !youngs_modulus.is_finite()
        || !poisson_ratio.is_finite()
        || !friction_angle_deg.is_finite()
    {
        return 0.0;
    }
    let c_pa = cohesion_pa.max(0.0);
    if c_pa <= 0.0 {
        return 0.0;
    }
    let bulk_denom = (1.0 - 2.0 * poisson_ratio).max(1e-6);
    let bulk_k = (youngs_modulus / (3.0 * bulk_denom)).max(1e-6);
    let tan_phi = friction_angle_deg.to_radians().tan().max(1e-3);
    let out = c_pa / (bulk_k * tan_phi);
    if out.is_finite() { out } else { 0.0 }
}

/// Compute Lamé parameters `(mu, lam)` from Young's modulus `E` and Poisson's ratio `nu`.
#[inline]
pub fn lame_from_e_nu(youngs_modulus: f64, poisson_ratio: f64) -> (f64, f64) {
    let mu = youngs_modulus / (2.0 * (1.0 + poisson_ratio));
    let lam = youngs_modulus * poisson_ratio / ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio));
    (mu, lam)
}

/// Compute Drucker-Prager cone coefficient `alpha_dp = sqrt(2/3) * 2*sin(phi) / (3 - sin(phi))`.
#[inline]
pub fn alpha_dp_from_friction_deg(friction_angle_deg: f64) -> f64 {
    let sin_phi = friction_angle_deg.to_radians().sin();
    SQRT_2_3 * (2.0 * sin_phi) / (3.0 - sin_phi)
}

/// Constitutive parameters for all Wave 7 MLS-MPM material models.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MpmMaterialCfg {
    /// Active constitutive model.
    pub kind: MpmMaterialKind,
    /// Young's modulus `E` (`Pa`).
    pub youngs_modulus: f64,
    /// Poisson's ratio `nu` in `(-0.99, 0.499)`.
    pub poisson_ratio: f64,
    /// First/second Lamé shear modulus `mu` (`Pa`).
    pub mu: f64,
    /// First Lamé parameter `lambda` (`Pa`).
    pub lam: f64,
    /// Internal friction angle `phi` (`deg`) for Drucker-Prager soil.
    pub friction_angle_deg: f64,
    /// Drucker-Prager yield slope coefficient `alpha_dp`.
    pub alpha_dp: f64,
    /// Hencky volumetric log-strain cohesion threshold `c_eps`.
    pub cohesion_c: f64,
    /// Snow critical compression threshold `theta_c` in `[0.0, 0.99)`.
    pub snow_theta_c: f64,
    /// Snow critical stretch threshold `theta_s` (`>= 0`).
    pub snow_theta_s: f64,
    /// Snow exponential hardening factor `xi`.
    pub snow_hardening: f64,
    /// Von Mises uniaxial yield stress `sigma_y` (`Pa`).
    pub yield_stress_pa: f64,
    /// Tait EOS bulk modulus `B` (`Pa`) for weakly-compressible fluid.
    pub fluid_bulk: f64,
    /// Tait EOS exponent `gamma` (`> 0`).
    pub fluid_gamma: f64,
    /// Newtonian dynamic shear viscosity (`Pa * s`).
    pub fluid_visc: f64,
}

impl Default for MpmMaterialCfg {
    fn default() -> Self {
        Self::drucker_prager(2.5e5, 0.30, 34.0, 0.0)
    }
}

impl MpmMaterialCfg {
    /// Construct a cohesionless or Hencky-cohesive Drucker-Prager soil configuration.
    pub fn drucker_prager(
        youngs_modulus: f64,
        poisson_ratio: f64,
        friction_angle_deg: f64,
        cohesion_c: f64,
    ) -> Self {
        let (mu, lam) = lame_from_e_nu(youngs_modulus, poisson_ratio);
        Self {
            kind: MpmMaterialKind::DruckerPrager,
            youngs_modulus,
            poisson_ratio,
            mu,
            lam,
            friction_angle_deg,
            alpha_dp: alpha_dp_from_friction_deg(friction_angle_deg),
            cohesion_c,
            snow_theta_c: 2.5e-2,
            snow_theta_s: 7.5e-3,
            snow_hardening: 10.0,
            yield_stress_pa: 2500.0,
            fluid_bulk: 20000.0,
            fluid_gamma: 7.0,
            fluid_visc: 0.05,
        }
    }

    /// Set Mohr-Coulomb cohesion in Pascals via [`cohesion_pa_to_hencky`].
    pub fn with_cohesion_pa(mut self, cohesion_pa: f64) -> Self {
        self.cohesion_c = cohesion_pa_to_hencky(
            cohesion_pa,
            self.youngs_modulus,
            self.poisson_ratio,
            self.friction_angle_deg,
        );
        self
    }

    /// Construct a Stomakhin (2013) snow configuration.
    pub fn snow(
        youngs_modulus: f64,
        poisson_ratio: f64,
        theta_c: f64,
        theta_s: f64,
        hardening: f64,
    ) -> Self {
        let (mu, lam) = lame_from_e_nu(youngs_modulus, poisson_ratio);
        Self {
            kind: MpmMaterialKind::Snow,
            youngs_modulus,
            poisson_ratio,
            mu,
            lam,
            friction_angle_deg: 34.0,
            alpha_dp: alpha_dp_from_friction_deg(34.0),
            cohesion_c: 0.0,
            snow_theta_c: theta_c,
            snow_theta_s: theta_s,
            snow_hardening: hardening,
            yield_stress_pa: 2500.0,
            fluid_bulk: 20000.0,
            fluid_gamma: 7.0,
            fluid_visc: 0.05,
        }
    }

    /// Construct a J2 Von Mises Hencky elastoplastic configuration.
    pub fn von_mises(youngs_modulus: f64, poisson_ratio: f64, yield_stress_pa: f64) -> Self {
        let (mu, lam) = lame_from_e_nu(youngs_modulus, poisson_ratio);
        Self {
            kind: MpmMaterialKind::VonMises,
            youngs_modulus,
            poisson_ratio,
            mu,
            lam,
            friction_angle_deg: 34.0,
            alpha_dp: alpha_dp_from_friction_deg(34.0),
            cohesion_c: 0.0,
            snow_theta_c: 2.5e-2,
            snow_theta_s: 7.5e-3,
            snow_hardening: 10.0,
            yield_stress_pa,
            fluid_bulk: 20000.0,
            fluid_gamma: 7.0,
            fluid_visc: 0.05,
        }
    }

    /// Construct a weakly-compressible Tait EOS fluid configuration.
    pub fn fluid(fluid_bulk: f64, fluid_gamma: f64, fluid_visc: f64) -> Self {
        let (mu, lam) = lame_from_e_nu(2.5e5, 0.30);
        Self {
            kind: MpmMaterialKind::Fluid,
            youngs_modulus: 2.5e5,
            poisson_ratio: 0.30,
            mu,
            lam,
            friction_angle_deg: 34.0,
            alpha_dp: alpha_dp_from_friction_deg(34.0),
            cohesion_c: 0.0,
            snow_theta_c: 2.5e-2,
            snow_theta_s: 7.5e-3,
            snow_hardening: 10.0,
            yield_stress_pa: 2500.0,
            fluid_bulk,
            fluid_gamma,
            fluid_visc,
        }
    }

    /// Construct a fixed-corotated hyperelastic solid configuration.
    pub fn corotated(youngs_modulus: f64, poisson_ratio: f64) -> Self {
        let (mu, lam) = lame_from_e_nu(youngs_modulus, poisson_ratio);
        Self {
            kind: MpmMaterialKind::Corotated,
            youngs_modulus,
            poisson_ratio,
            mu,
            lam,
            friction_angle_deg: 34.0,
            alpha_dp: alpha_dp_from_friction_deg(34.0),
            cohesion_c: 0.0,
            snow_theta_c: 2.5e-2,
            snow_theta_s: 7.5e-3,
            snow_hardening: 10.0,
            yield_stress_pa: 2500.0,
            fluid_bulk: 20000.0,
            fluid_gamma: 7.0,
            fluid_visc: 0.05,
        }
    }

    /// Validate parameters matching `MlsMpmSoilGpuSolver.__init__`.
    pub fn validate(&self) -> Result<(), String> {
        if !self.youngs_modulus.is_finite() || self.youngs_modulus < 0.0 {
            return Err(format!("youngs_modulus must be >= 0, got {}", self.youngs_modulus));
        }
        if !self.poisson_ratio.is_finite()
            || !(-0.99 < self.poisson_ratio && self.poisson_ratio < 0.499)
        {
            return Err(format!(
                "poisson_ratio must lie in (-0.99, 0.499), got {}",
                self.poisson_ratio
            ));
        }
        if !self.snow_theta_c.is_finite() || !(0.0..0.99).contains(&self.snow_theta_c) {
            return Err(format!(
                "snow_theta_c must lie in [0.0, 0.99), got {}",
                self.snow_theta_c
            ));
        }
        if !self.snow_theta_s.is_finite() || self.snow_theta_s < 0.0 {
            return Err(format!(
                "snow_theta_s must be >= 0, got {}",
                self.snow_theta_s
            ));
        }
        if !self.snow_hardening.is_finite() {
            return Err("snow_hardening must be finite".to_string());
        }
        if !self.yield_stress_pa.is_finite() || self.yield_stress_pa < 0.0 {
            return Err(format!(
                "yield_stress_pa must be >= 0, got {}",
                self.yield_stress_pa
            ));
        }
        if !self.fluid_bulk.is_finite()
            || self.fluid_bulk < 0.0
            || !self.fluid_gamma.is_finite()
            || self.fluid_gamma <= 0.0
            || !self.fluid_visc.is_finite()
            || self.fluid_visc < 0.0
        {
            return Err("fluid_bulk >= 0, fluid_gamma > 0, fluid_visc >= 0 required".to_string());
        }
        if !self.mu.is_finite()
            || !self.lam.is_finite()
            || !self.alpha_dp.is_finite()
            || !self.cohesion_c.is_finite()
        {
            return Err("derived Lame/Drucker-Prager parameters must be finite".to_string());
        }
        if self.kind == MpmMaterialKind::DruckerPrager
            && (!self.friction_angle_deg.is_finite()
                || !(0.0..90.0).contains(&self.friction_angle_deg))
        {
            return Err(format!(
                "friction_angle_deg must lie in [0, 90), got {}",
                self.friction_angle_deg
            ));
        }
        Ok(())
    }
}

/// Per-particle constitutive state `(F, vc)`.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MpmMaterialState {
    /// Elastic deformation gradient `F`.
    pub f: Mat3,
    /// Klár §4.3 excess plastic log-volume (Drucker-Prager) or `log(J_p)` (Snow).
    pub vc: f64,
}

impl Default for MpmMaterialState {
    fn default() -> Self {
        Self {
            f: Mat3::IDENTITY,
            vc: 0.0,
        }
    }
}

impl MpmMaterialState {
    /// Create a particle constitutive state.
    #[inline]
    pub const fn new(f: Mat3, vc: f64) -> Self {
        Self { f, vc }
    }

    /// Return plastic Jacobian `J_p = exp(vc)`.
    #[inline]
    pub fn jp(&self) -> f64 {
        self.vc.exp()
    }
}

/// Per-evaluation diagnostic branch flags corresponding to CUDA `diag_counters[0..4]`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MpmDiagFlags {
    /// Slot 0: singular values clamped to `[0.25, 4.0]` in Drucker-Prager.
    pub svd_clamped: bool,
    /// Slot 1: raw `vc` clamped to `[0.0, 1.5]` in Drucker-Prager tension cutoff.
    pub vc_clamped: bool,
    /// Slot 2: Drucker-Prager cone-apex / tension-cutoff projection triggered.
    pub apex_return: bool,
    /// Slot 3: Plastic shear / stretch return mapping triggered.
    pub shear_return: bool,
}

/// Output of [`eval_mpm_stress_return`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MpmStressEval {
    /// Updated deformation gradient `F_out` after plastic return mapping.
    pub f_new: Mat3,
    /// Updated volume correction / plastic log-volume `vc_out`.
    pub vc_new: f64,
    /// Kirchhoff stress tensor `tau = J * sigma = P * F_out^T` (`Pa`).
    pub tau: Mat3,
    /// First Piola-Kirchhoff stress tensor `P` (`Pa`).
    pub first_piola: Mat3,
    /// Cauchy stress tensor `sigma = tau / det(F_out)` (`Pa`).
    pub cauchy: Mat3,
    /// Plastic/clamp diagnostic flags.
    pub diag: MpmDiagFlags,
}

#[inline]
fn swap_cols(n2: &mut [f64; 3], b: &mut [[f64; 3]; 3], v: &mut [[f64; 3]; 3], a: usize, c: usize) {
    n2.swap(a, c);
    for r in 0..3 {
        let tb = b[r][a];
        b[r][a] = b[r][c];
        b[r][c] = -tb;
        let tv = v[r][a];
        v[r][a] = v[r][c];
        v[r][c] = -tv;
    }
}

/// Exact 3x3 signed SVD via Jacobi eigendecomposition of `S = F^T F` plus Gram-Schmidt.
///
/// Guarantees `U^T U = I`, `V^T V = I`, `det(U) = det(V) = +1`, `|sig[0]| >= |sig[1]| >= |sig[2]|`,
/// and `F = U * diag(sig) * V^T`. Mirrors `granular_gpu.svd3x3` with FP64 full-precision sweeps.
pub fn svd3x3(f: Mat3) -> (Mat3, [f64; 3], Mat3) {
    if !f.0.iter().flatten().all(|x| x.is_finite()) {
        return (Mat3::IDENTITY, [0.0, 0.0, 0.0], Mat3::IDENTITY);
    }
    let f_max = f.max_abs();
    let (fm, sig_scale) = if f_max > 1e100 || (f_max > 0.0 && f_max < 1e-100) {
        let mut scaled = [[0.0_f64; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                scaled[r][c] = f.0[r][c] / f_max;
            }
        }
        (scaled, f_max)
    } else {
        (f.0, 1.0)
    };
    let mut s = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            s[i][j] = fm[0][i] * fm[0][j] + fm[1][i] * fm[1][j] + fm[2][i] * fm[2][j];
        }
    }

    let mut v = Mat3::IDENTITY.0;
    let pairs: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
    for _sweep in 0..20 {
        let mut changed = false;
        for &(p, q) in &pairs {
            let k = 3 - p - q;
            let spq = s[p][q];
            let spp = s[p][p];
            let sqq = s[q][q];
            if spq.abs() <= 1e-14 * (spp.abs() + sqq.abs() + 1e-24) {
                continue;
            }
            changed = true;
            let tau = (sqq - spp) / (2.0 * spq);
            let sign = if tau >= 0.0 { 1.0 } else { -1.0 };
            let t = sign / (tau.abs() + tau.hypot(1.0));
            let c = 1.0 / (1.0 + t * t).sqrt();
            let sn = t * c;

            let spk = s[p][k];
            let sqk = s[q][k];
            s[p][p] = c * c * spp - 2.0 * c * sn * spq + sn * sn * sqq;
            s[q][q] = sn * sn * spp + 2.0 * c * sn * spq + c * c * sqq;
            s[p][q] = 0.0;
            s[q][p] = 0.0;
            s[p][k] = c * spk - sn * sqk;
            s[k][p] = s[p][k];
            s[q][k] = sn * spk + c * sqk;
            s[k][q] = s[q][k];

            for r in 0..3 {
                let vp = v[r][p];
                let vq = v[r][q];
                v[r][p] = c * vp - sn * vq;
                v[r][q] = sn * vp + c * vq;
            }
        }
        if !changed {
            break;
        }
    }

    let mut b = Mat3(fm).mul_mat(Mat3(v)).0;
    let mut n2 = [0.0_f64; 3];
    for c in 0..3 {
        n2[c] = b[0][c] * b[0][c] + b[1][c] * b[1][c] + b[2][c] * b[2][c];
    }

    // Even signed permutations preserve det(V) = +1 while sorting by descending magnitude.
    if n2[0] < n2[1] {
        swap_cols(&mut n2, &mut b, &mut v, 0, 1);
    }
    if n2[1] < n2[2] {
        swap_cols(&mut n2, &mut b, &mut v, 1, 2);
    }
    if n2[0] < n2[1] {
        swap_cols(&mut n2, &mut b, &mut v, 0, 1);
    }

    let b0 = Vec3::new(b[0][0], b[1][0], b[2][0]);
    let b1 = Vec3::new(b[0][1], b[1][1], b[2][1]);
    let b2 = Vec3::new(b[0][2], b[1][2], b[2][2]);

    let s0 = n2[0].max(0.0).sqrt();
    let (u0, u1, u2, sig) = if s0 > 1e-10 {
        let u0 = b0 / s0;
        let b1p = b1 - u0.dot(b1) * u0;
        let s1p = b1p.norm();
        let u1 = if s1p > 1e-10 {
            b1p / s1p
        } else {
            let a0 = u0.x().abs();
            let a1 = u0.y().abs();
            let a2 = u0.z().abs();
            let ax = if a0 <= a1 && a0 <= a2 {
                Vec3::EX
            } else if a1 <= a2 {
                Vec3::EY
            } else {
                Vec3::EZ
            };
            (ax - ax.dot(u0) * u0).normalized_or(Vec3::EY)
        };
        let u2 = u0.cross(u1);
        (u0, u1, u2, [u0.dot(b0), u1.dot(b1), u2.dot(b2)])
    } else {
        (Vec3::EX, Vec3::EY, Vec3::EZ, [0.0, 0.0, 0.0])
    };

    (
        Mat3::from_cols(u0, u1, u2),
        [sig[0] * sig_scale, sig[1] * sig_scale, sig[2] * sig_scale],
        Mat3(v),
    )
}

/// Proper 3x3 polar decomposition `F = R * S` with `R in SO(3)` (`det(R) = +1`) and symmetric `S`.
pub fn polar_decompose_3x3(f: Mat3) -> (Mat3, Mat3) {
    let (u, sig, v) = svd3x3(f);
    let r = u.mul_mat(v.transpose());
    let s = v.mul_mat(Mat3::diag(sig)).mul_mat(v.transpose()).symmetrize();
    (r, s)
}

#[inline]
fn reconstruct_u_diag_vt(u: Mat3, d: [f64; 3], v: Mat3) -> Mat3 {
    let um = u.0;
    let vm = v.0;
    let mut out = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = um[r][0] * d[0] * vm[c][0]
                + um[r][1] * d[1] * vm[c][1]
                + um[r][2] * d[2] * vm[c][2];
        }
    }
    Mat3(out)
}

#[inline]
fn reconstruct_u_diag_ut(u: Mat3, d: [f64; 3]) -> Mat3 {
    reconstruct_u_diag_vt(u, d, u)
}

#[inline]
fn cauchy_from_tau(tau: Mat3, det_f: f64) -> Mat3 {
    if det_f.is_finite() && det_f.abs() > 1e-12 {
        tau * (1.0 / det_f)
    } else {
        Mat3::ZERO
    }
}

/// Evaluate Wave 7 MLS-MPM multi-material constitutive stress and plastic return mapping.
///
/// Mirrors CUDA `mpm_eval_stress_return_device` in FP64, additionally returning exact
/// first Piola-Kirchhoff stress `P` and Cauchy stress `sigma = tau / det(F_new)`.
pub fn eval_mpm_stress_return(
    cfg: &MpmMaterialCfg,
    f_tr: Mat3,
    c_grad: Mat3,
    vc_in: f64,
) -> MpmStressEval {
    let mut diag = MpmDiagFlags::default();
    let f_tr = if f_tr.0.iter().flatten().all(|x| x.is_finite()) {
        f_tr
    } else {
        Mat3::IDENTITY
    };
    let c_grad = if c_grad.0.iter().flatten().all(|x| x.is_finite()) {
        c_grad
    } else {
        Mat3::ZERO
    };
    let vc_in = if vc_in.is_finite() { vc_in } else { 0.0 };

    match cfg.kind {
        MpmMaterialKind::DruckerPrager => {
            let (u, s, v) = svd3x3(f_tr);
            let mut e = [0.0_f64; 3];
            for k in 0..3 {
                if s[k] < 0.25 || s[k] > 4.0 {
                    diag.svd_clamped = true;
                }
                e[k] = s[k].clamp(0.25, 4.0).ln();
            }
            let tr_e = e[0] + e[1] + e[2];
            let vc_shift = vc_in / 3.0;
            let e_sh = [e[0] + vc_shift, e[1] + vc_shift, e[2] + vc_shift];
            let tr_eff = tr_e + vc_in;
            let mean_e = tr_eff / 3.0;
            let eh = [e_sh[0] - mean_e, e_sh[1] - mean_e, e_sh[2] - mean_e];
            let norm_eh = (eh[0] * eh[0] + eh[1] * eh[1] + eh[2] * eh[2]).sqrt();

            let (ep, vc_new) = if tr_eff > cfg.cohesion_c {
                // Case I: Tension beyond cone apex -> zero tensile stress above cohesion cap.
                let c3 = cfg.cohesion_c / 3.0;
                let vc_raw = tr_eff - cfg.cohesion_c;
                diag.apex_return = true;
                if !(0.0..=1.5).contains(&vc_raw) {
                    diag.vc_clamped = true;
                }
                ([c3, c3, c3], vc_raw.clamp(0.0, 1.5))
            } else {
                let k_vol = (3.0 * cfg.lam + 2.0 * cfg.mu) / (2.0 * cfg.mu).max(EPS_SAFE);
                let delta_gamma = norm_eh + k_vol * cfg.alpha_dp * (tr_eff - cfg.cohesion_c);
                if delta_gamma <= 0.0 {
                    // Case II: Inside elastic Drucker-Prager cone.
                    (e_sh, 0.0)
                } else if norm_eh > 1e-10 {
                    // Case III: Isochoric plastic shear return mapping onto cone surface.
                    let sc = delta_gamma / norm_eh;
                    diag.shear_return = true;
                    (
                        [
                            e_sh[0] - sc * eh[0],
                            e_sh[1] - sc * eh[1],
                            e_sh[2] - sc * eh[2],
                        ],
                        0.0,
                    )
                } else {
                    let c3 = cfg.cohesion_c / 3.0;
                    diag.apex_return = true;
                    ([c3, c3, c3], 0.0)
                }
            };

            let sp = [ep[0].exp(), ep[1].exp(), ep[2].exp()];
            let tr_ep = ep[0] + ep[1] + ep[2];
            let tk = [
                2.0 * cfg.mu * ep[0] + cfg.lam * tr_ep,
                2.0 * cfg.mu * ep[1] + cfg.lam * tr_ep,
                2.0 * cfg.mu * ep[2] + cfg.lam * tr_ep,
            ];
            let pk = [tk[0] / sp[0], tk[1] / sp[1], tk[2] / sp[2]];
            let f_new = reconstruct_u_diag_vt(u, sp, v);
            let tau = reconstruct_u_diag_ut(u, tk);
            let first_piola = reconstruct_u_diag_vt(u, pk, v);
            let cauchy = cauchy_from_tau(tau, sp[0] * sp[1] * sp[2]);
            MpmStressEval {
                f_new,
                vc_new,
                tau,
                first_piola,
                cauchy,
                diag,
            }
        }
        MpmMaterialKind::Fluid => {
            let mut det_f = f_tr.det();
            if !det_f.is_finite() {
                det_f = 1.0;
            }
            let j_f = det_f.clamp(0.2, 5.0);
            let s_iso = j_f.cbrt();
            let f_new = Mat3::diag([s_iso, s_iso, s_iso]);

            let raw_p = cfg.fluid_bulk * (j_f.powf(-cfg.fluid_gamma) - 1.0);
            let p = if raw_p.is_finite() {
                raw_p.max(0.0)
            } else if raw_p.is_sign_positive() {
                cfg.fluid_bulk.max(1.0) * 1e30
            } else {
                0.0
            };
            let visc_scale = j_f * cfg.fluid_visc;
            let p_vol = -j_f * p;
            let c = c_grad.0;
            let t01 = visc_scale * (c[0][1] + c[1][0]);
            let t02 = visc_scale * (c[0][2] + c[2][0]);
            let t12 = visc_scale * (c[1][2] + c[2][1]);
            let tau = Mat3([
                [p_vol + visc_scale * (c[0][0] + c[0][0]), t01, t02],
                [t01, p_vol + visc_scale * (c[1][1] + c[1][1]), t12],
                [t02, t12, p_vol + visc_scale * (c[2][2] + c[2][2])],
            ]);
            let first_piola = tau * (1.0 / s_iso);
            let cauchy = tau * (1.0 / j_f);
            MpmStressEval {
                f_new,
                vc_new: 0.0,
                tau,
                first_piola,
                cauchy,
                diag,
            }
        }
        MpmMaterialKind::Snow | MpmMaterialKind::Corotated => {
            let (u, s, v) = svd3x3(f_tr);
            let mut sp = s;
            let mut mu_eff = cfg.mu;
            let mut lam_eff = cfg.lam;
            let mut vc_new = vc_in;
            let reconstruct_f = cfg.kind == MpmMaterialKind::Snow;

            if cfg.kind == MpmMaterialKind::Snow {
                let s_min = (1.0 - cfg.snow_theta_c).max(1e-4);
                let s_max = (1.0 + cfg.snow_theta_s).max(s_min);
                for k in 0..3 {
                    if sp[k] < s_min || sp[k] > s_max {
                        diag.shear_return = true;
                    }
                    sp[k] = sp[k].clamp(s_min, s_max);
                }
                let jp_in = vc_in.clamp(-LN_10, LN_10).exp();
                let ratio = (s[0].max(1e-4) / sp[0])
                    * (s[1].max(1e-4) / sp[1])
                    * (s[2].max(1e-4) / sp[2]);
                let jp_new = (jp_in * ratio).clamp(0.1, 10.0);
                vc_new = jp_new.ln();
                let hard = (cfg.snow_hardening * (1.0 - jp_new)).clamp(-5.0, 5.0).exp();
                mu_eff = cfg.mu * hard;
                lam_eff = cfg.lam * hard;
            }

            let j = sp[0] * sp[1] * sp[2];
            let vol_term = lam_eff * (j - 1.0) * j;
            let tk = [
                2.0 * mu_eff * (sp[0] - 1.0) * sp[0] + vol_term,
                2.0 * mu_eff * (sp[1] - 1.0) * sp[1] + vol_term,
                2.0 * mu_eff * (sp[2] - 1.0) * sp[2] + vol_term,
            ];
            let lam_jm1 = lam_eff * (j - 1.0);
            let pk = [
                2.0 * mu_eff * (sp[0] - 1.0) + lam_jm1 * (sp[1] * sp[2]),
                2.0 * mu_eff * (sp[1] - 1.0) + lam_jm1 * (sp[0] * sp[2]),
                2.0 * mu_eff * (sp[2] - 1.0) + lam_jm1 * (sp[0] * sp[1]),
            ];
            let f_new = if reconstruct_f {
                reconstruct_u_diag_vt(u, sp, v)
            } else {
                f_tr
            };
            let tau = reconstruct_u_diag_ut(u, tk);
            let first_piola = reconstruct_u_diag_vt(u, pk, v);
            let cauchy = cauchy_from_tau(tau, j);
            MpmStressEval {
                f_new,
                vc_new,
                tau,
                first_piola,
                cauchy,
                diag,
            }
        }
        MpmMaterialKind::VonMises => {
            let (u, s, v) = svd3x3(f_tr);
            let e = [
                s[0].clamp(0.1, 10.0).ln(),
                s[1].clamp(0.1, 10.0).ln(),
                s[2].clamp(0.1, 10.0).ln(),
            ];
            let tr_e = e[0] + e[1] + e[2];
            let mean_e = tr_e / 3.0;
            let e_dev = [e[0] - mean_e, e[1] - mean_e, e[2] - mean_e];
            let norm_dev =
                (e_dev[0] * e_dev[0] + e_dev[1] * e_dev[1] + e_dev[2] * e_dev[2]).sqrt();
            let k_yield = SQRT_2_3 * cfg.yield_stress_pa / (2.0 * cfg.mu).max(EPS_SAFE);
            let dg = norm_dev - k_yield;
            let mut ep = e;
            if dg > 0.0 && norm_dev > EPS_SAFE {
                let sc = dg / norm_dev;
                ep[0] -= sc * e_dev[0];
                ep[1] -= sc * e_dev[1];
                ep[2] -= sc * e_dev[2];
                diag.shear_return = true;
            }
            let sp = [ep[0].exp(), ep[1].exp(), ep[2].exp()];
            let tr_ep = ep[0] + ep[1] + ep[2];
            let tk = [
                2.0 * cfg.mu * ep[0] + cfg.lam * tr_ep,
                2.0 * cfg.mu * ep[1] + cfg.lam * tr_ep,
                2.0 * cfg.mu * ep[2] + cfg.lam * tr_ep,
            ];
            let pk = [tk[0] / sp[0], tk[1] / sp[1], tk[2] / sp[2]];
            let f_new = reconstruct_u_diag_vt(u, sp, v);
            let tau = reconstruct_u_diag_ut(u, tk);
            let first_piola = reconstruct_u_diag_vt(u, pk, v);
            let cauchy = cauchy_from_tau(tau, sp[0] * sp[1] * sp[2]);
            MpmStressEval {
                f_new,
                vc_new: 0.0,
                tau,
                first_piola,
                cauchy,
                diag,
            }
        }
    }
}

/// Emit CUDA C++ helper source matching `granular_gpu.py` (`svd3x3`, `drucker_prager_step`,
/// and `mpm_eval_stress_return_device`) for embedding into `nvrtc_driver` kernels.
///
/// Expects standard `FlexGraph` continuum preamble macros (`FG_USE_FP64`, `real_t`, `R(x)`,
/// `EPS_SAFE`, `r_abs`, `r_max`, `r_min`, `r_clamp`, `r_sqrt`, `r_exp`, `r_pow`, `r_isfinite`,
/// `dot3`, `cross3`, `norm3`, `unit3`).
pub fn cuda_mpm_stress_return_source() -> &'static str {
    CUDA_MPM_STRESS_RETURN_SRC
}

const CUDA_MPM_STRESS_RETURN_SRC: &str = r#"
#if FG_USE_FP64
#ifndef r_log
#define r_log(x) log(x)
#endif
#ifndef r_rsqrt
#define r_rsqrt(x) rsqrt(x)
#endif
#else
#ifndef r_log
#define r_log(x) logf(x)
#endif
#ifndef r_rsqrt
#define r_rsqrt(x) rsqrtf(x)
#endif
#endif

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

// Exact 3x3 Signed SVD via Jacobi eigendecomposition of S = F^T F + orthonormal Gram-Schmidt.
__device__ __noinline__ void svd3x3(
    const real_t F[9],
    real_t U[9],
    real_t sig[3],
    real_t V[9]
) {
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

// Klár et al. (SIGGRAPH 2016, §4.3) Hencky-strain Drucker-Prager return mapping.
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

    bool svd_clamped = false;
    real_t e[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        if (s[k] < R(0.25) || s[k] > R(4.0)) svd_clamped = true;
        real_t sk = r_clamp(s[k], R(0.25), R(4.0));
        e[k] = r_log(sk);
    }
    if (svd_clamped) atomic_inc_counter(diag_counters, 0);

    real_t tr_e = e[0] + e[1] + e[2];
    real_t vc_shift = vc_in * (R(1.0) / R(3.0));
    real_t e_sh[3] = {e[0] + vc_shift, e[1] + vc_shift, e[2] + vc_shift};
    real_t tr_eff = tr_e + vc_in;
    real_t mean_e = tr_eff * (R(1.0) / R(3.0));
    real_t eh[3] = {e_sh[0] - mean_e, e_sh[1] - mean_e, e_sh[2] - mean_e};
    real_t norm_eh = r_sqrt(eh[0] * eh[0] + eh[1] * eh[1] + eh[2] * eh[2]);

    real_t ep[3];
    real_t vc_new = R(0.0);
    if (tr_eff > cohesion_c) {
        real_t c3 = cohesion_c * (R(1.0) / R(3.0));
        ep[0] = c3; ep[1] = c3; ep[2] = c3;
        real_t vc_raw = tr_eff - cohesion_c;
        atomic_inc_counter(diag_counters, 2);
        if (vc_raw < R(0.0) || vc_raw > R(1.5)) atomic_inc_counter(diag_counters, 1);
        vc_new = r_clamp(vc_raw, R(0.0), R(1.5));
    } else {
        real_t k_vol = (R(3.0) * lam + R(2.0) * mu) / r_max(R(2.0) * mu, EPS_SAFE);
        real_t delta_gamma = norm_eh + k_vol * alpha_dp * (tr_eff - cohesion_c);
        if (delta_gamma <= R(0.0)) {
            ep[0] = e_sh[0]; ep[1] = e_sh[1]; ep[2] = e_sh[2];
            vc_new = R(0.0);
        } else if (norm_eh > R(1e-10)) {
            real_t sc = delta_gamma / norm_eh;
            ep[0] = e_sh[0] - sc * eh[0];
            ep[1] = e_sh[1] - sc * eh[1];
            ep[2] = e_sh[2] - sc * eh[2];
            vc_new = R(0.0);
            atomic_inc_counter(diag_counters, 3);
        } else {
            real_t c3 = cohesion_c * (R(1.0) / R(3.0));
            ep[0] = c3; ep[1] = c3; ep[2] = c3;
            vc_new = R(0.0);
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

// mat_mode: 0=drucker_prager, 1=snow (Stomakhin 2013), 2=von_mises (J2 Hencky), 3=fluid (Tait EOS), 4=corotated.
__device__ __forceinline__ void mpm_eval_stress_return_device(
    int mat_mode,
    const real_t F_tr[9],
    const real_t C_grad[9],
    real_t mu, real_t lam,
    real_t alpha_dp, real_t cohesion_c,
    real_t snow_theta_c, real_t snow_theta_s, real_t snow_hardening,
    real_t yield_stress_pa,
    real_t fluid_bulk, real_t fluid_gamma, real_t fluid_visc,
    real_t vc_in,
    real_t* vc_out,
    real_t F_out[9],
    real_t tau_out[9],
    int* diag_counters
) {
    if (mat_mode == 0) {
        drucker_prager_step(F_tr, mu, lam, alpha_dp, cohesion_c, vc_in, vc_out, F_out, tau_out, diag_counters);
        return;
    }

    if (mat_mode == 3) {
        real_t det_F = F_tr[0] * (F_tr[4] * F_tr[8] - F_tr[5] * F_tr[7])
                     - F_tr[1] * (F_tr[3] * F_tr[8] - F_tr[5] * F_tr[6])
                     + F_tr[2] * (F_tr[3] * F_tr[7] - F_tr[4] * F_tr[6]);
        if (!r_isfinite(det_F)) det_F = R(1.0);
        real_t J_f = r_clamp(det_F, R(0.2), R(5.0));
        real_t s_iso = r_pow(J_f, R(1.0) / R(3.0));
        #pragma unroll
        for (int k = 0; k < 9; ++k) F_out[k] = R(0.0);
        F_out[0] = s_iso; F_out[4] = s_iso; F_out[8] = s_iso;
        *vc_out = R(0.0);

        real_t p = r_max(fluid_bulk * (r_pow(J_f, -fluid_gamma) - R(1.0)), R(0.0));
        real_t visc_scale = J_f * fluid_visc;
        real_t p_vol = -J_f * p;
        tau_out[0] = p_vol + visc_scale * (C_grad[0] + C_grad[0]);
        tau_out[1] = visc_scale * (C_grad[1] + C_grad[3]);
        tau_out[2] = visc_scale * (C_grad[2] + C_grad[6]);
        tau_out[3] = tau_out[1];
        tau_out[4] = p_vol + visc_scale * (C_grad[4] + C_grad[4]);
        tau_out[5] = visc_scale * (C_grad[5] + C_grad[7]);
        tau_out[6] = tau_out[2];
        tau_out[7] = tau_out[5];
        tau_out[8] = p_vol + visc_scale * (C_grad[8] + C_grad[8]);
        return;
    }

    real_t U[9], s[3], V[9];
    svd3x3(F_tr, U, s, V);

    if (mat_mode == 1 || mat_mode == 4) {
        real_t sp[3] = {s[0], s[1], s[2]};
        real_t mu_eff = mu;
        real_t lam_eff = lam;
        bool reconstruct_F = false;
        if (mat_mode == 1) {
            real_t s_min = r_max(R(1.0) - snow_theta_c, R(1e-4));
            real_t s_max = r_max(R(1.0) + snow_theta_s, s_min);
            bool clamped = false;
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                if (sp[k] < s_min || sp[k] > s_max) clamped = true;
                sp[k] = r_clamp(sp[k], s_min, s_max);
            }
            if (clamped) atomic_inc_counter(diag_counters, 3);
            real_t Jp_in = r_exp(r_clamp(vc_in, R(-2.3025850929940457), R(2.3025850929940457)));
            real_t ratio = (r_max(s[0], R(1e-4)) / sp[0])
                         * (r_max(s[1], R(1e-4)) / sp[1])
                         * (r_max(s[2], R(1e-4)) / sp[2]);
            real_t Jp_new = r_clamp(Jp_in * ratio, R(0.1), R(10.0));
            *vc_out = r_log(Jp_new);
            real_t hard = r_exp(r_clamp(snow_hardening * (R(1.0) - Jp_new), R(-5.0), R(5.0)));
            mu_eff = mu * hard;
            lam_eff = lam * hard;
            reconstruct_F = true;
        } else {
            *vc_out = vc_in;
        }

        real_t J = sp[0] * sp[1] * sp[2];
        real_t vol_term = lam_eff * (J - R(1.0)) * J;
        real_t tk[3] = {
            R(2.0) * mu_eff * (sp[0] - R(1.0)) * sp[0] + vol_term,
            R(2.0) * mu_eff * (sp[1] - R(1.0)) * sp[1] + vol_term,
            R(2.0) * mu_eff * (sp[2] - R(1.0)) * sp[2] + vol_term,
        };
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                F_out[r * 3 + c] = reconstruct_F
                    ? (U[r * 3 + 0] * sp[0] * V[c * 3 + 0]
                     + U[r * 3 + 1] * sp[1] * V[c * 3 + 1]
                     + U[r * 3 + 2] * sp[2] * V[c * 3 + 2])
                    : F_tr[r * 3 + c];
                tau_out[r * 3 + c] = U[r * 3 + 0] * tk[0] * U[c * 3 + 0]
                                   + U[r * 3 + 1] * tk[1] * U[c * 3 + 1]
                                   + U[r * 3 + 2] * tk[2] * U[c * 3 + 2];
            }
        }
        return;
    }

    // mat_mode == 2: J2 Von Mises Hencky elastoplasticity
    real_t e[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        e[k] = r_log(r_clamp(s[k], R(0.1), R(10.0)));
    }
    real_t tr_e = e[0] + e[1] + e[2];
    real_t mean_e = tr_e * (R(1.0) / R(3.0));
    real_t e_dev[3] = {e[0] - mean_e, e[1] - mean_e, e[2] - mean_e};
    real_t norm_dev = r_sqrt(e_dev[0] * e_dev[0] + e_dev[1] * e_dev[1] + e_dev[2] * e_dev[2]);
    const real_t sqrt_2_3 = R(0.81649658092772603273);
    real_t k_yield = sqrt_2_3 * yield_stress_pa / r_max(R(2.0) * mu, EPS_SAFE);
    real_t dg = norm_dev - k_yield;
    real_t ep[3] = {e[0], e[1], e[2]};
    if (dg > R(0.0) && norm_dev > EPS_SAFE) {
        real_t sc = dg / norm_dev;
        ep[0] -= sc * e_dev[0];
        ep[1] -= sc * e_dev[1];
        ep[2] -= sc * e_dev[2];
        atomic_inc_counter(diag_counters, 3);
    }
    *vc_out = R(0.0);

    real_t sp[3] = {r_exp(ep[0]), r_exp(ep[1]), r_exp(ep[2])};
    real_t tr_ep = ep[0] + ep[1] + ep[2];
    real_t tk[3] = {
        R(2.0) * mu * ep[0] + lam * tr_ep,
        R(2.0) * mu * ep[1] + lam * tr_ep,
        R(2.0) * mu * ep[2] + lam * tr_ep,
    };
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
"#;

#[cfg(test)]
mod tests {
    use super::*;

    fn rot_from_axis_angle(axis: Vec3, angle: f64) -> Mat3 {
        let u = axis.normalized();
        let k = u.skew();
        Mat3::IDENTITY + angle.sin() * k + (1.0 - angle.cos()) * k.mul_mat(k)
    }

    fn corotated_energy(cfg: &MpmMaterialCfg, f: Mat3) -> f64 {
        let (_, s, _) = svd3x3(f);
        let j = s[0] * s[1] * s[2];
        let sq = (s[0] - 1.0).powi(2) + (s[1] - 1.0).powi(2) + (s[2] - 1.0).powi(2);
        cfg.mu * sq + 0.5 * cfg.lam * (j - 1.0).powi(2)
    }

    #[test]
    fn svd3x3_and_polar_decomposition_accuracy() {
        let r1 = rot_from_axis_angle(Vec3::new(1.0, -2.0, 0.5), 0.93);
        let r2 = rot_from_axis_angle(Vec3::new(-0.3, 1.0, 2.0), 1.41);
        let cases = [
            Mat3::IDENTITY,
            Mat3::ZERO,
            Mat3::diag([1.3, 0.7, 2.1]),
            r1.mul_mat(Mat3::diag([1.4, 0.85, 0.5])).mul_mat(r2.transpose()),
            r1.mul_mat(Mat3::diag([1.2, 0.9, -0.6])).mul_mat(r2.transpose()), // det < 0
            Mat3([[1.0, 0.5, 0.25], [2.0, 1.0, 0.5], [0.0, 0.0, 0.0]]),        // rank 1
        ];
        for f in cases {
            let (u, sig, v) = svd3x3(f);
            assert!((u.transpose().mul_mat(u) - Mat3::IDENTITY).max_abs() < 1e-12);
            assert!((v.transpose().mul_mat(v) - Mat3::IDENTITY).max_abs() < 1e-12);
            assert!((u.det() - 1.0).abs() < 1e-12);
            assert!((v.det() - 1.0).abs() < 1e-12);
            assert!(sig[0].abs() + 1e-12 >= sig[1].abs());
            assert!(sig[1].abs() + 1e-12 >= sig[2].abs());
            let rec = u.mul_mat(Mat3::diag(sig)).mul_mat(v.transpose());
            assert!((rec - f).max_abs() < 1e-12, "svd err {}", (rec - f).max_abs());

            let (r, s) = polar_decompose_3x3(f);
            assert!((r.det() - 1.0).abs() < 1e-12);
            assert!((s - s.transpose()).max_abs() < 1e-12);
            assert!((r.mul_mat(s) - f).max_abs() < 1e-12);
        }
    }

    #[test]
    fn rest_state_zero_stress_all_materials() {
        let cfgs = [
            MpmMaterialCfg::drucker_prager(2.5e5, 0.30, 34.0, 0.0),
            MpmMaterialCfg::snow(1.4e5, 0.20, 2.5e-2, 7.5e-3, 10.0),
            MpmMaterialCfg::von_mises(2.0e5, 0.30, 2500.0),
            MpmMaterialCfg::fluid(20000.0, 7.0, 0.05),
            MpmMaterialCfg::corotated(2.5e5, 0.30),
        ];
        for cfg in cfgs {
            assert!(cfg.validate().is_ok());
            assert_eq!(MpmMaterialKind::from_name(cfg.kind.name()), Some(cfg.kind));
            assert_eq!(
                MpmMaterialKind::from_mode_id(cfg.kind.mode_id()),
                Some(cfg.kind)
            );
            let ev = eval_mpm_stress_return(&cfg, Mat3::IDENTITY, Mat3::ZERO, 0.0);
            assert!((ev.f_new - Mat3::IDENTITY).max_abs() < 1e-12);
            assert!(ev.tau.max_abs() < 1e-12, "mat {:?}", cfg.kind);
            assert!(ev.first_piola.max_abs() < 1e-12);
            assert!(ev.cauchy.max_abs() < 1e-12);
        }
    }

    #[test]
    fn drucker_prager_yield_tension_cutoff_and_cohesion() {
        // Cohesionless dry sand under tension -> zero stress and positive vc.
        let sand = MpmMaterialCfg::drucker_prager(2.5e5, 0.30, 34.0, 0.0);
        let f_tens = Mat3::diag([1.2, 1.2, 1.2]);
        let ev_t = eval_mpm_stress_return(&sand, f_tens, Mat3::ZERO, 0.0);
        assert!(ev_t.diag.apex_return);
        assert!(ev_t.tau.max_abs() < 1e-11);
        assert!((ev_t.vc_new - 3.0 * 1.2_f64.ln()).abs() < 1e-12);

        // Cohesive soil sustains mild tension below apex K * c_eps = c_pa * cot(phi).
        let c_pa = 5000.0;
        let clay = MpmMaterialCfg::drucker_prager(2.5e5, 0.30, 30.0, 0.0).with_cohesion_pa(c_pa);
        let k_bulk = clay.lam + (2.0 / 3.0) * clay.mu;
        assert!((k_bulk * clay.cohesion_c - c_pa / 30.0_f64.to_radians().tan()).abs() < 1e-8);
        let ev_coh = eval_mpm_stress_return(&clay, Mat3::diag([1.05, 1.05, 1.05]), Mat3::ZERO, 0.0);
        assert!(ev_coh.diag.apex_return);
        let p_apex = ev_coh.tau.trace() / 3.0;
        assert!((p_apex - k_bulk * clay.cohesion_c).abs() < 1e-8);

        // Shear yielding under compression projects onto cone isochorically.
        let f_shear = Mat3::diag([0.55, 0.95, 1.60]);
        let ev_s = eval_mpm_stress_return(&sand, f_shear, Mat3::ZERO, 0.0);
        assert!(ev_s.diag.shear_return);
        assert!((ev_s.tau - ev_s.tau.transpose()).max_abs() < 1e-10);
        assert!((ev_s.f_new.det() - f_shear.det()).abs() < 1e-11);
        let (_, sp, _) = svd3x3(ev_s.f_new);
        let ep = [sp[0].ln(), sp[1].ln(), sp[2].ln()];
        let tr_ep = ep[0] + ep[1] + ep[2];
        let eh = [ep[0] - tr_ep / 3.0, ep[1] - tr_ep / 3.0, ep[2] - tr_ep / 3.0];
        let norm_eh = (eh[0] * eh[0] + eh[1] * eh[1] + eh[2] * eh[2]).sqrt();
        let k_vol = (3.0 * sand.lam + 2.0 * sand.mu) / (2.0 * sand.mu);
        let expected_norm = -k_vol * sand.alpha_dp * tr_ep;
        assert!((norm_eh - expected_norm).abs() < 1e-10);

        // Extreme deformation sets svd_clamped and remains finite.
        let ev_ext = eval_mpm_stress_return(&sand, Mat3::diag([0.05, 6.0, 1.0]), Mat3::ZERO, 0.0);
        assert!(ev_ext.diag.svd_clamped);
        assert!(ev_ext.tau.max_abs().is_finite());
    }

    #[test]
    fn snow_clamp_and_hardening() {
        let snow = MpmMaterialCfg::snow(1.4e5, 0.20, 2.5e-2, 7.5e-3, 10.0);
        let s_min = 1.0 - snow.snow_theta_c;
        let s_max = 1.0 + snow.snow_theta_s;

        let ev_c = eval_mpm_stress_return(&snow, Mat3::diag([0.85, 0.90, 1.08]), Mat3::ZERO, 0.0);
        assert!(ev_c.diag.shear_return);
        let (_, sp, _) = svd3x3(ev_c.f_new);
        for &sv in &sp {
            assert!(sv >= s_min - 1e-12 && sv <= s_max + 1e-12);
        }
        let jp = ev_c.vc_new.exp();
        assert!(jp < 1.0, "compression packs snow (J_p < 1)");
        let hard = (snow.snow_hardening * (1.0 - jp)).clamp(-5.0, 5.0).exp();
        assert!(hard > 1.0, "packed snow hardens");
        let p_ft = ev_c.first_piola.mul_mat(ev_c.f_new.transpose());
        assert!((p_ft - ev_c.tau).max_abs() < 1e-9);
        assert!((ev_c.tau - ev_c.tau.transpose()).max_abs() < 1e-9);

        let ev_s = eval_mpm_stress_return(&snow, Mat3::diag([1.05, 1.05, 1.05]), Mat3::ZERO, 0.0);
        assert!(ev_s.vc_new.exp() > 1.0, "tension softens snow (J_p > 1)");
    }

    #[test]
    fn von_mises_deviatoric_return_conserves_det_f() {
        let vm = MpmMaterialCfg::von_mises(3.0e5, 0.30, 2500.0);
        let f_tr = rot_from_axis_angle(Vec3::new(0.2, 0.7, -0.5), 0.4)
            .mul_mat(Mat3::diag([1.25, 0.82, 0.95]));
        let det_before = f_tr.det();
        let ev = eval_mpm_stress_return(&vm, f_tr, Mat3::ZERO, 0.0);
        assert!(ev.diag.shear_return);
        assert!((ev.f_new.det() - det_before).abs() < 1e-12);
        let mean_t = ev.tau.trace() / 3.0;
        let dev = ev.tau - mean_t * Mat3::IDENTITY;
        let mut frob2 = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                frob2 += dev.0[i][j] * dev.0[i][j];
            }
        }
        let target = SQRT_2_3 * vm.yield_stress_pa;
        assert!((frob2.sqrt() - target).abs() < 1e-8);
    }

    #[test]
    fn fluid_hydrostatic_tait_and_zero_shear() {
        let fl = MpmMaterialCfg::fluid(20000.0, 7.0, 0.05);
        let j: f64 = 0.92;
        let s = j.cbrt();
        let ev = eval_mpm_stress_return(&fl, Mat3::diag([s, s, s]), Mat3::ZERO, 0.0);
        let p = fl.fluid_bulk * (j.powf(-fl.fluid_gamma) - 1.0);
        assert!((ev.cauchy.0[0][0] + p).abs() < 1e-10);
        assert!((ev.cauchy.0[1][1] + p).abs() < 1e-10);
        assert!((ev.cauchy.0[2][2] + p).abs() < 1e-10);
        assert_eq!(ev.cauchy.0[0][1], 0.0);
        assert_eq!(ev.cauchy.0[0][2], 0.0);
        assert_eq!(ev.cauchy.0[1][2], 0.0);

        // Small-compression gamma = 1 limit approaches p = -K * (J - 1).
        let fl_lin = MpmMaterialCfg::fluid(10000.0, 1.0, 0.0);
        let j_eps: f64 = 1.0 - 1e-4;
        let s_eps = j_eps.cbrt();
        let ev_lin = eval_mpm_stress_return(&fl_lin, Mat3::diag([s_eps, s_eps, s_eps]), Mat3::ZERO, 0.0);
        let p_lin = -fl_lin.fluid_bulk * (j_eps - 1.0);
        assert!(((-ev_lin.cauchy.0[0][0]) - p_lin).abs() / p_lin < 1e-3);

        // Expansion tension cutoff: zero pressure.
        let j_exp: f64 = 1.15;
        let s_exp = j_exp.cbrt();
        let ev_exp = eval_mpm_stress_return(&fl, Mat3::diag([s_exp, s_exp, s_exp]), Mat3::ZERO, 0.0);
        assert!(ev_exp.tau.max_abs() < 1e-12);

        // Viscous Newtonian shear response.
        let c_grad = Mat3([[0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]);
        let ev_v = eval_mpm_stress_return(&fl, Mat3::IDENTITY, c_grad, 0.0);
        assert!((ev_v.tau.0[0][1] - 2.0 * fl.fluid_visc).abs() < 1e-12);
        assert!((ev_v.tau.0[1][0] - 2.0 * fl.fluid_visc).abs() < 1e-12);
    }

    #[test]
    fn corotated_symmetry_objectivity_and_fd_derivative() {
        let cfg = MpmMaterialCfg::corotated(2.5e5, 0.30);
        let r_left = rot_from_axis_angle(Vec3::new(0.4, -0.8, 0.3), 1.1);
        let f = r_left.mul_mat(Mat3::diag([0.7, 1.15, 1.35]));
        let ev = eval_mpm_stress_return(&cfg, f, Mat3::ZERO, 0.25);

        assert!((ev.f_new - f).max_abs() < 1e-12);
        assert_eq!(ev.vc_new, 0.25);
        let p_ft = ev.first_piola.mul_mat(f.transpose());
        assert!((p_ft - ev.tau).max_abs() < 1e-9);
        assert!((p_ft - p_ft.transpose()).max_abs() < 1e-9);

        // Objectivity: tau(Q F) == Q tau(F) Q^T.
        let q = rot_from_axis_angle(Vec3::new(-1.0, 0.2, 0.6), 0.77);
        let ev_q = eval_mpm_stress_return(&cfg, q.mul_mat(f), Mat3::ZERO, 0.25);
        let tau_rot = q.mul_mat(ev.tau).mul_mat(q.transpose());
        assert!((ev_q.tau - tau_rot).max_abs() < 1e-8);

        // Central finite-difference check of P = dPsi / dF.
        let h = 1e-6;
        for i in 0..3 {
            for j in 0..3 {
                let mut fp = f;
                let mut fm = f;
                fp.0[i][j] += h;
                fm.0[i][j] -= h;
                let fd = (corotated_energy(&cfg, fp) - corotated_energy(&cfg, fm)) / (2.0 * h);
                let rel = (ev.first_piola.0[i][j] - fd).abs() / fd.abs().max(1.0);
                assert!(rel < 1e-6, "P[{i}][{j}]: ana={} fd={fd}", ev.first_piola.0[i][j]);
            }
        }
    }

    #[test]
    fn cuda_source_contains_all_wave7_symbols() {
        let src = cuda_mpm_stress_return_source();
        for token in [
            "svd3x3",
            "drucker_prager_step",
            "mpm_eval_stress_return_device",
            "mat_mode == 0",
            "mat_mode == 1",
            "mat_mode == 2",
            "mat_mode == 3",
            "mat_mode == 4",
        ] {
            assert!(src.contains(token), "missing CUDA token: {token}");
        }
    }

    #[test]
    fn edge_cases_degenerate_svd_extreme_strains_and_nan_inputs() {
        // cohesion_pa_to_hencky guards nu >= 0.5 and non-finite inputs
        assert!(cohesion_pa_to_hencky(1000.0, 2.5e5, 0.5, 30.0).is_finite());
        assert!(cohesion_pa_to_hencky(1000.0, 2.5e5, 0.6, 30.0).is_finite());
        assert_eq!(cohesion_pa_to_hencky(f64::NAN, 2.5e5, 0.3, 30.0), 0.0);

        // SVD handles NaN, Inf, zero, -I, huge, and tiny matrices without overflow/underflow
        let (u_nan, s_nan, v_nan) = svd3x3(Mat3::diag([f64::NAN, 1.0, 1.0]));
        assert_eq!(u_nan, Mat3::IDENTITY);
        assert_eq!(s_nan, [0.0, 0.0, 0.0]);
        assert_eq!(v_nan, Mat3::IDENTITY);

        let f_big = Mat3::diag([2e160, 1e160, -0.5e160]);
        let (u_big, s_big, v_big) = svd3x3(f_big);
        assert!((u_big.det() - 1.0).abs() < 1e-12 && (v_big.det() - 1.0).abs() < 1e-12);
        assert!(s_big.iter().all(|v| v.is_finite()));
        assert!(((s_big[0] - 2e160) / 2e160).abs() < 1e-12);
        assert!(((s_big[2] + 0.5e160) / 0.5e160).abs() < 1e-12);

        let f_tiny = Mat3::diag([2e-160, -1e-160, 0.5e-160]);
        let (_, s_tiny, _) = svd3x3(f_tiny);
        assert!(((s_tiny[0] - 2e-160) / 2e-160).abs() < 1e-12);
        assert!(((s_tiny[2] + 0.5e-160) / 0.5e-160).abs() < 1e-12);

        let (u_neg, s_neg, v_neg) = svd3x3(Mat3::diag([-1.0, -1.0, -1.0]));
        let rec_neg = u_neg.mul_mat(Mat3::diag(s_neg)).mul_mat(v_neg.transpose());
        assert!((rec_neg - Mat3::diag([-1.0, -1.0, -1.0])).max_abs() < 1e-12);

        // Drucker-Prager: reflected det(F) <= 0, zero F, NaN vc_in, exact apex
        let sand = MpmMaterialCfg::drucker_prager(2.5e5, 0.30, 34.0, 0.0);
        for f in [
            Mat3::ZERO,
            Mat3::diag([1.0, 1.0, -0.5]),
            Mat3::diag([f64::NAN, 1.0, 1.0]),
        ] {
            let ev = eval_mpm_stress_return(&sand, f, Mat3::ZERO, f64::NAN);
            assert!(ev.f_new.max_abs().is_finite());
            assert!(ev.tau.max_abs().is_finite());
            assert!(ev.cauchy.max_abs().is_finite());
            assert!(ev.vc_new.is_finite());
            assert!(ev.f_new.det() > 0.0);
        }
        let clay = MpmMaterialCfg::drucker_prager(2.5e5, 0.30, 30.0, 0.05);
        let s_apex = (clay.cohesion_c / 3.0).exp();
        let ev_apex = eval_mpm_stress_return(&clay, Mat3::diag([s_apex, s_apex, s_apex]), Mat3::ZERO, 0.0);
        assert!(ev_apex.tau.max_abs().is_finite());

        // Snow: extreme compression (det <= 0 / F = 0), extreme tension, NaN vc_in
        let snow = MpmMaterialCfg::snow(1.4e5, 0.20, 2.5e-2, 7.5e-3, 10.0);
        for f in [Mat3::ZERO, Mat3::diag([0.0, -0.5, 0.1]), Mat3::diag([100.0, 100.0, 100.0])] {
            let ev = eval_mpm_stress_return(&snow, f, Mat3::ZERO, f64::NAN);
            assert!(ev.f_new.max_abs().is_finite() && ev.tau.max_abs().is_finite());
            assert!(ev.vc_new.is_finite());
            assert!(ev.f_new.det() > 0.0);
        }

        // Fluid: J -> 0+, J < 0, NaN c_grad, extreme gamma overflow guard
        let fluid = MpmMaterialCfg::fluid(20000.0, 7.0, 0.05);
        let ev_fl0 = eval_mpm_stress_return(&fluid, Mat3::diag([1e-6, 1e-6, 1e-6]), Mat3::diag([f64::NAN, 0.0, 0.0]), 0.0);
        assert!(ev_fl0.tau.max_abs().is_finite() && ev_fl0.cauchy.max_abs().is_finite());
        assert!(ev_fl0.cauchy.0[0][0] < 0.0);
        let fluid_huge_g = MpmMaterialCfg::fluid(20000.0, 600.0, 0.05);
        let ev_flg = eval_mpm_stress_return(&fluid_huge_g, Mat3::diag([0.2, 1.0, 1.0]), Mat3::ZERO, 0.0);
        assert!(ev_flg.tau.max_abs().is_finite() && ev_flg.cauchy.0[0][0] < 0.0);

        // VonMises: reflected & zero F
        let vm = MpmMaterialCfg::von_mises(3.0e5, 0.30, 2500.0);
        let ev_vm = eval_mpm_stress_return(&vm, Mat3::diag([1.0, -0.8, 0.0]), Mat3::ZERO, 0.0);
        assert!(ev_vm.f_new.max_abs().is_finite() && ev_vm.tau.max_abs().is_finite());
        assert!(ev_vm.f_new.det() > 0.0);
    }
}
