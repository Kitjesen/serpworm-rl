//! Wave 16 Real-Time Deformable Terramechanics Heightfield (CPU / Rayon FP64 Reference).
//!
//! Faithful FP64 Rust port of `flexgraph.continuum.terramech_heightfield_gpu`:
//! - **Bekker-Wong Pressure-Sinkage + Elasto-Plastic Unloading/Reloading**:
//!   virgin loading `p = (k_c / b + k_phi) * z_tot^n` and stiff elastic
//!   unloading/reloading `p = k_unload * dz` inside pre-compacted ruts, plus
//!   Wong-Reece slip-sinkage excavation `k_slip_sink * |v_tan| * dt`.
//! - **Janosi-Hanamoto Shear + Elliptic Anisotropy + Rankine Bulldozing**:
//!   integrates cumulative shear displacement `j` for
//!   `tau = (c + sigma * tan(phi)) * (1 - exp(-j / K))`, modulates by elliptic
//!   anisotropic multipliers `(mu_fwd, mu_rev, mu_lat)` with smooth stick
//!   regularization, and adds Rankine passive earth-pressure bulldozing drag
//!   `0.5 * k_bulldoze * rho * g * K_p * w * h_berm^2` from ahead berms.
//! - **Volume-Conserving Rut Excavation & Perimeter Rim Deposition**:
//!   deterministic rut minimization guarantees zero double-excavation across
//!   overlapping patches and scatters displaced soil volume into the perimeter berm.
//! - **Mass-Conserving 8-Pass Angle-of-Repose Avalanche Slumping**:
//!   8-neighbor pairwise checkerboard Gauss-Seidel relaxation transferring excess
//!   height above `tan(phi_deg)` with alternating forward/reverse pass parity.
//! - **Variable-Projection Calibration**:
//!   [`fit_terramech_from_mpm_curves`] recovers Bekker-Wong `(k_c, k_phi, n_exp)`,
//!   Janosi-Hanamoto `(cohesion_pa, phi_deg, k_shear_m)`, repose angle, and
//!   anisotropic drawbar ratios from single- or multi-width curve data.

use fg_math::Vec3;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Soil / deformable terrain constitutive parameters (Bekker-Wong + Janosi-Hanamoto).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TerramechMaterialCfg {
    /// Cohesive sinkage modulus `k_c` (`N / m^{n+1}`).
    pub k_c: f64,
    /// Frictional sinkage modulus `k_phi` (`N / m^{n+2}`).
    pub k_phi: f64,
    /// Bekker-Wong sinkage exponent `n`.
    pub n_exp: f64,
    /// Elastic unloading/reloading stiffness (`N / m^3`).
    pub k_unload: f64,
    /// Wong-Reece slip-sinkage gain.
    pub k_slip_sink: f64,
    /// Mohr-Coulomb cohesion `c` (`Pa`).
    pub cohesion_pa: f64,
    /// Internal friction angle `phi` (`deg`).
    pub phi_deg: f64,
    /// Janosi-Hanamoto shear deformation modulus `K` (`m`).
    pub k_shear_m: f64,
    /// Anisotropic forward tangential multiplier.
    pub mu_fwd: f64,
    /// Anisotropic reverse tangential multiplier.
    pub mu_rev: f64,
    /// Anisotropic lateral tangential multiplier.
    pub mu_lat: f64,
    /// Rankine passive bulldozing drag coefficient.
    pub k_bulldoze: f64,
    /// Normal viscoelastic damping per unit area (`N * s / m^3`).
    pub damping_ns_m3: f64,
    /// Fraction of displaced rut volume deposited into the perimeter berm.
    pub rim_fraction: f64,
    /// Fraction relaxing super-repose slopes per avalanche sweep.
    pub slump_rate: f64,
    /// Soil bulk density (`kg / m^3`).
    pub rho_soil: f64,
}

impl Default for TerramechMaterialCfg {
    fn default() -> Self {
        Self::dry_sand()
    }
}

impl TerramechMaterialCfg {
    /// Dry sand preset (exact match to Python `TERRAMECH_PRESETS['dry_sand']`).
    pub const fn dry_sand() -> Self {
        Self {
            k_c: 990.0,
            k_phi: 1.528e6,
            n_exp: 1.10,
            k_unload: 8.0e6,
            k_slip_sink: 0.20,
            cohesion_pa: 0.0,
            phi_deg: 34.0,
            k_shear_m: 0.025,
            mu_fwd: 1.0,
            mu_rev: 1.0,
            mu_lat: 1.0,
            k_bulldoze: 1.0,
            damping_ns_m3: 3000.0,
            rim_fraction: 1.0,
            slump_rate: 0.35,
            rho_soil: 1650.0,
        }
    }

    /// Wet clay preset (exact match to Python `TERRAMECH_PRESETS['wet_clay']`).
    pub const fn wet_clay() -> Self {
        Self {
            k_c: 1.32e4,
            k_phi: 6.92e5,
            n_exp: 0.55,
            k_unload: 3.0e7,
            k_slip_sink: 0.10,
            cohesion_pa: 12000.0,
            phi_deg: 18.0,
            k_shear_m: 0.015,
            mu_fwd: 1.0,
            mu_rev: 1.0,
            mu_lat: 1.0,
            k_bulldoze: 1.10,
            damping_ns_m3: 5500.0,
            rim_fraction: 1.0,
            slump_rate: 0.15,
            rho_soil: 1850.0,
        }
    }

    /// Loose gravel preset (exact match to Python `TERRAMECH_PRESETS['loose_gravel']`).
    pub const fn loose_gravel() -> Self {
        Self {
            k_c: 2.0e3,
            k_phi: 2.20e6,
            n_exp: 1.05,
            k_unload: 1.2e7,
            k_slip_sink: 0.22,
            cohesion_pa: 0.0,
            phi_deg: 38.0,
            k_shear_m: 0.020,
            mu_fwd: 1.0,
            mu_rev: 1.0,
            mu_lat: 1.0,
            k_bulldoze: 1.20,
            damping_ns_m3: 3500.0,
            rim_fraction: 1.0,
            slump_rate: 0.40,
            rho_soil: 1750.0,
        }
    }

    /// Turf grass preset (exact match to Python `TERRAMECH_PRESETS['turf_grass']`).
    pub const fn turf_grass() -> Self {
        Self {
            k_c: 1.8e4,
            k_phi: 1.20e6,
            n_exp: 0.85,
            k_unload: 1.5e7,
            k_slip_sink: 0.08,
            cohesion_pa: 6500.0,
            phi_deg: 30.0,
            k_shear_m: 0.030,
            mu_fwd: 1.0,
            mu_rev: 1.0,
            mu_lat: 1.0,
            k_bulldoze: 0.90,
            damping_ns_m3: 4500.0,
            rim_fraction: 1.0,
            slump_rate: 0.10,
            rho_soil: 1450.0,
        }
    }

    /// Snow pack preset (exact match to Python `TERRAMECH_PRESETS['snow_pack']`).
    pub const fn snow_pack() -> Self {
        Self {
            k_c: 4.37e3,
            k_phi: 1.97e5,
            n_exp: 1.45,
            k_unload: 2.5e6,
            k_slip_sink: 0.25,
            cohesion_pa: 2200.0,
            phi_deg: 22.0,
            k_shear_m: 0.040,
            mu_fwd: 1.0,
            mu_rev: 1.0,
            mu_lat: 1.0,
            k_bulldoze: 0.85,
            damping_ns_m3: 2200.0,
            rim_fraction: 1.0,
            slump_rate: 0.25,
            rho_soil: 450.0,
        }
    }

    /// Look up one of the 5 Python `TERRAMECH_PRESETS` by name (case-insensitive, trimmed).
    pub fn from_preset(name: &str) -> Option<Self> {
        let key = name.trim().to_ascii_lowercase();
        for &(preset_name, cfg) in &TERRAMECH_PRESETS {
            if preset_name == key {
                return Some(cfg);
            }
        }
        None
    }

    /// Return `tan(phi_deg)`.
    #[inline]
    pub fn tan_phi(&self) -> f64 {
        self.phi_deg.to_radians().tan()
    }

    /// Return Rankine passive earth-pressure coefficient `K_p = (1 + sin(phi)) / (1 - sin(phi))`.
    #[inline]
    pub fn rankine_kp(&self) -> f64 {
        let sin_phi = self.phi_deg.to_radians().sin();
        (1.0 + sin_phi) / (1.0 - sin_phi).max(1e-6)
    }

    /// Return `true` iff every field is finite and within physically admissible bounds.
    pub fn is_finite_and_valid(&self) -> bool {
        let all_finite = self.k_c.is_finite()
            && self.k_phi.is_finite()
            && self.n_exp.is_finite()
            && self.k_unload.is_finite()
            && self.k_slip_sink.is_finite()
            && self.cohesion_pa.is_finite()
            && self.phi_deg.is_finite()
            && self.k_shear_m.is_finite()
            && self.mu_fwd.is_finite()
            && self.mu_rev.is_finite()
            && self.mu_lat.is_finite()
            && self.k_bulldoze.is_finite()
            && self.damping_ns_m3.is_finite()
            && self.rim_fraction.is_finite()
            && self.slump_rate.is_finite()
            && self.rho_soil.is_finite();
        all_finite
            && self.k_c >= 0.0
            && self.k_phi >= 0.0
            && self.n_exp > 0.0
            && self.k_unload > 0.0
            && self.k_slip_sink >= 0.0
            && self.cohesion_pa >= 0.0
            && self.phi_deg >= 0.0
            && self.phi_deg < 89.9
            && self.k_shear_m > 0.0
            && self.mu_fwd >= 0.0
            && self.mu_rev >= 0.0
            && self.mu_lat >= 0.0
            && self.k_bulldoze >= 0.0
            && self.damping_ns_m3 >= 0.0
            && (0.0..=1.0).contains(&self.rim_fraction)
            && (0.0..=1.0).contains(&self.slump_rate)
            && self.rho_soil > 0.0
    }
}

/// Exact 5 presets matching `terramech_heightfield_gpu.TERRAMECH_PRESETS`.
pub const TERRAMECH_PRESETS: [(&str, TerramechMaterialCfg); 5] = [
    ("dry_sand", TerramechMaterialCfg::dry_sand()),
    ("wet_clay", TerramechMaterialCfg::wet_clay()),
    ("loose_gravel", TerramechMaterialCfg::loose_gravel()),
    ("turf_grass", TerramechMaterialCfg::turf_grass()),
    ("snow_pack", TerramechMaterialCfg::snow_pack()),
];

/// Look up a preset configuration by name from [`TERRAMECH_PRESETS`].
#[inline]
pub fn terramech_preset(name: &str) -> Option<TerramechMaterialCfg> {
    TerramechMaterialCfg::from_preset(name)
}

/// Contact site input description for [`DeformableTerrainRs`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TerramechContactBody {
    /// Contact site center position in world frame (`m`).
    pub pos_w: Vec3,
    /// Contact site linear velocity in world frame (`m / s`).
    pub vel_w: Vec3,
    /// Forward longitudinal reference direction in world frame.
    pub fwd_w: Vec3,
    /// Contact patch radius (`m`).
    pub patch_radius: f64,
    /// Contact patch width (`m`).
    pub patch_width: f64,
    /// Optional per-site anisotropic multipliers `[mu_fwd, mu_rev, mu_lat]`.
    pub mu_aniso: Option<[f64; 3]>,
}

impl Default for TerramechContactBody {
    fn default() -> Self {
        Self {
            pos_w: Vec3::ZERO,
            vel_w: Vec3::ZERO,
            fwd_w: Vec3::EX,
            patch_radius: 0.03,
            patch_width: 0.03,
            mu_aniso: None,
        }
    }
}

impl TerramechContactBody {
    /// Construct a contact patch with default forward axis `+X` and material friction multipliers.
    pub const fn new(pos_w: Vec3, vel_w: Vec3, patch_radius: f64, patch_width: f64) -> Self {
        Self {
            pos_w,
            vel_w,
            fwd_w: Vec3::EX,
            patch_radius,
            patch_width,
            mu_aniso: None,
        }
    }
}

/// Per-contact evaluation output matching Python `TerramechContactResult`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TerramechContactEval {
    /// Total contact force applied to the body in world frame (`N`).
    pub force_w: Vec3,
    /// Terrain outward unit normal at the contact site.
    pub normal_w: Vec3,
    /// Active penetration `dz` into the current deformed surface (`m`).
    pub penetration: f64,
    /// Total Bekker-Wong sinkage `z_tot` below the reference surface `base + rim` (`m`).
    pub sinkage: f64,
    /// Scalar normal force `F_n` (`N`).
    pub normal_force: f64,
    /// Janosi-Hanamoto shear stress `tau_jh` (`Pa`).
    pub shear_stress_pa: f64,
    /// Updated cumulative shear displacement `j` (`m`).
    pub slip_j: f64,
    /// Whether normal contact is active (`F_n > 0`).
    pub in_contact: bool,
}

/// Batched step output across `B` environments and `M` contacts per environment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TerramechStepResult {
    /// Flattened env-major contact outputs `[env * contacts_per_env + site]`.
    pub contacts: Vec<TerramechContactEval>,
    /// Number of environments `B`.
    pub batch: usize,
    /// Number of contact sites `M` per environment.
    pub contacts_per_env: usize,
}

impl TerramechStepResult {
    /// Borrow contact evaluation for `(env_idx, site_idx)`.
    #[inline]
    pub fn contact(&self, env_idx: usize, site_idx: usize) -> &TerramechContactEval {
        &self.contacts[env_idx * self.contacts_per_env + site_idx]
    }

    /// Borrow all contact evaluations belonging to `env_idx`.
    #[inline]
    pub fn env_contacts(&self, env_idx: usize) -> &[TerramechContactEval] {
        let start = env_idx * self.contacts_per_env;
        &self.contacts[start..start + self.contacts_per_env]
    }

    /// Sum scalar normal forces across all active contacts in `env_idx`.
    pub fn total_normal_force(&self, env_idx: usize) -> f64 {
        self.env_contacts(env_idx)
            .iter()
            .map(|c| c.normal_force)
            .sum()
    }
}

/// Configuration for [`DeformableTerrainRs`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DeformableTerrainConfig {
    /// Number of grid vertices along X (`>= 2`).
    pub nx: usize,
    /// Number of grid vertices along Y (`>= 2`).
    pub ny: usize,
    /// Terrain world X bounds `[x0, x1]`.
    pub x_range: [f64; 2],
    /// Terrain world Y bounds `[y0, y1]`.
    pub y_range: [f64; 2],
    /// Number of parallel terrain environments `B` (`>= 1`).
    pub batch: usize,
    /// Terramechanics constitutive material parameters.
    pub material: TerramechMaterialCfg,
    /// Constant vertical offset added to the base heightfield (`m`).
    pub z_offset: f64,
    /// Gravitational acceleration magnitude (`m / s^2`).
    pub gravity: f64,
    /// Whether avalanche slumping may erode into the un-rutted base soil down to `max_rut_depth`.
    pub erodible_base: bool,
    /// Maximum allowed rut excavation depth (`m`).
    pub max_rut_depth: f64,
    /// Exponential decay rate of cumulative shear displacement `j` when out of contact (`1 / s`).
    pub j_decay_hz: f64,
    /// Smooth tangential stick-slip regularization speed (`m / s`).
    pub v_stick_m_s: f64,
}

impl Default for DeformableTerrainConfig {
    fn default() -> Self {
        Self {
            nx: 64,
            ny: 64,
            x_range: [-1.0, 1.0],
            y_range: [-1.0, 1.0],
            batch: 1,
            material: TerramechMaterialCfg::dry_sand(),
            z_offset: 0.0,
            gravity: 9.81,
            erodible_base: true,
            max_rut_depth: 0.5,
            j_decay_hz: 10.0,
            v_stick_m_s: 1e-3,
        }
    }
}

impl DeformableTerrainConfig {
    /// Validate grid dimensions, bounds, batch size, and material parameters.
    pub fn validate(&self) -> Result<(), String> {
        if self.batch == 0 {
            return Err("batch must be >= 1".to_string());
        }
        if self.nx < 2 || self.ny < 2 {
            return Err(format!(
                "grid dimensions must be >= 2, got ({}, {})",
                self.nx, self.ny
            ));
        }
        if !self.x_range[0].is_finite()
            || !self.x_range[1].is_finite()
            || self.x_range[1] <= self.x_range[0]
            || !(self.x_range[1] - self.x_range[0]).is_finite()
        {
            return Err(format!("invalid x_range {:?}", self.x_range));
        }
        if !self.y_range[0].is_finite()
            || !self.y_range[1].is_finite()
            || self.y_range[1] <= self.y_range[0]
            || !(self.y_range[1] - self.y_range[0]).is_finite()
        {
            return Err(format!("invalid y_range {:?}", self.y_range));
        }
        if !self.z_offset.is_finite() {
            return Err("z_offset must be finite".to_string());
        }
        if !self.gravity.is_finite() || self.gravity < 0.0 {
            return Err(format!("gravity must be finite and >= 0, got {}", self.gravity));
        }
        if !self.max_rut_depth.is_finite() || self.max_rut_depth <= 0.0 {
            return Err(format!(
                "max_rut_depth must be finite and > 0, got {}",
                self.max_rut_depth
            ));
        }
        if !self.j_decay_hz.is_finite() || self.j_decay_hz < 0.0 {
            return Err(format!(
                "j_decay_hz must be finite and >= 0, got {}",
                self.j_decay_hz
            ));
        }
        if !self.v_stick_m_s.is_finite() || self.v_stick_m_s <= 0.0 {
            return Err(format!(
                "v_stick_m_s must be finite and > 0, got {}",
                self.v_stick_m_s
            ));
        }
        if !self.material.is_finite_and_valid() {
            return Err("material parameters are non-finite or out of valid range".to_string());
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct TerrainEnvState {
    base_h_override: Option<Vec<f64>>,
    rut_grid: Vec<f64>,
    rim_grid: Vec<f64>,
    slip_j: Vec<f64>,
    avalanche_iter_parity: u64,
}

impl TerrainEnvState {
    fn new(n_cells: usize) -> Self {
        Self {
            base_h_override: None,
            rut_grid: vec![0.0; n_cells],
            rim_grid: vec![0.0; n_cells],
            slip_j: Vec::new(),
            avalanche_iter_parity: 0,
        }
    }

    fn reset(&mut self) {
        self.rut_grid.fill(0.0);
        self.rim_grid.fill(0.0);
        self.slip_j.fill(0.0);
    }
}

/// CPU / Rayon FP64 deformable terramechanics heightfield supporting single and batched `B` envs.
#[derive(Clone, Debug)]
pub struct DeformableTerrainRs {
    cfg: DeformableTerrainConfig,
    dx: f64,
    dy: f64,
    d_diag: f64,
    shared_base_h: Vec<f64>,
    envs: Vec<TerrainEnvState>,
}

#[inline]
fn bilinear(grid: &[f64], nx: usize, ny: usize, fx: f64, fy: f64) -> f64 {
    let ix = (fx.floor() as isize).clamp(0, (nx as isize) - 2) as usize;
    let iy = (fy.floor() as isize).clamp(0, (ny as isize) - 2) as usize;
    let tx = fx - (ix as f64);
    let ty = fy - (iy as f64);
    let h00 = grid[ix * ny + iy];
    let h10 = grid[(ix + 1) * ny + iy];
    let h01 = grid[ix * ny + (iy + 1)];
    let h11 = grid[(ix + 1) * ny + (iy + 1)];
    (1.0 - tx) * (1.0 - ty) * h00
        + tx * (1.0 - ty) * h10
        + (1.0 - tx) * ty * h01
        + tx * ty * h11
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn sample_components(
    base_e: &[f64],
    rut_e: &[f64],
    rim_e: &[f64],
    nx: usize,
    ny: usize,
    x0: f64,
    y0: f64,
    inv_span_x: f64,
    inv_span_y: f64,
    px: f64,
    py: f64,
) -> (f64, f64, f64) {
    let ux = if px.is_finite() {
        ((px - x0) * inv_span_x).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let uy = if py.is_finite() {
        ((py - y0) * inv_span_y).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let fx = ux * ((nx - 1) as f64);
    let fy = uy * ((ny - 1) as f64);
    (
        bilinear(base_e, nx, ny, fx, fy),
        bilinear(rut_e, nx, ny, fx, fy),
        bilinear(rim_e, nx, ny, fx, fy),
    )
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_z_eff(
    base_e: &[f64],
    rut_e: &[f64],
    rim_e: &[f64],
    nx: usize,
    ny: usize,
    x0: f64,
    y0: f64,
    inv_span_x: f64,
    inv_span_y: f64,
    px: f64,
    py: f64,
) -> f64 {
    let (zb, ru, ri) = sample_components(
        base_e, rut_e, rim_e, nx, ny, x0, y0, inv_span_x, inv_span_y, px, py,
    );
    zb + ru + ri
}

#[inline]
fn apply_height_delta(rut_val: &mut f64, rim_val: &mut f64, dh_signed: f64) {
    // dh_signed > 0 adds material (fills rut up to 0 first, then builds rim >= 0).
    // dh_signed < 0 removes material (erodes rim down to 0 first, then deepens rut <= 0).
    if dh_signed > 0.0 {
        let fill = (-*rut_val).max(0.0).min(dh_signed);
        *rut_val += fill;
        *rim_val += dh_signed - fill;
    } else if dh_signed < 0.0 {
        let rem = -dh_signed;
        let take = rim_val.max(0.0).min(rem);
        *rim_val -= take;
        *rut_val -= rem - take;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn sample_height_and_normal_raw(
    base_e: &[f64],
    rut_e: &[f64],
    rim_e: &[f64],
    nx: usize,
    ny: usize,
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
    dx: f64,
    dy: f64,
    px: f64,
    py: f64,
) -> (f64, Vec3) {
    let inv_span_x = 1.0 / (x1 - x0).max(1e-12);
    let inv_span_y = 1.0 / (y1 - y0).max(1e-12);
    if !px.is_finite() || !py.is_finite() {
        let (zb, ru, ri) = sample_components(
            base_e, rut_e, rim_e, nx, ny, x0, y0, inv_span_x, inv_span_y, x0, y0,
        );
        return (zb + ru + ri, Vec3::EZ);
    }
    let (zb, ru, ri) = sample_components(
        base_e, rut_e, rim_e, nx, ny, x0, y0, inv_span_x, inv_span_y, px, py,
    );
    let hx_step = 0.25 * dx;
    let hy_step = 0.25 * dy;
    let xm = x0.max(px - hx_step);
    let xp = x1.min(px + hx_step);
    let ym = y0.max(py - hy_step);
    let yp = y1.min(py + hy_step);
    let dz_dx = if px >= x0 && px <= x1 && (xp - xm) > 1e-9 {
        let z_xp = eval_z_eff(
            base_e, rut_e, rim_e, nx, ny, x0, y0, inv_span_x, inv_span_y, xp, py,
        );
        let z_xm = eval_z_eff(
            base_e, rut_e, rim_e, nx, ny, x0, y0, inv_span_x, inv_span_y, xm, py,
        );
        (z_xp - z_xm) / (xp - xm)
    } else {
        0.0
    };
    let dz_dy = if py >= y0 && py <= y1 && (yp - ym) > 1e-9 {
        let z_yp = eval_z_eff(
            base_e, rut_e, rim_e, nx, ny, x0, y0, inv_span_x, inv_span_y, px, yp,
        );
        let z_ym = eval_z_eff(
            base_e, rut_e, rim_e, nx, ny, x0, y0, inv_span_x, inv_span_y, px, ym,
        );
        (z_yp - z_ym) / (yp - ym)
    } else {
        0.0
    };
    let norm = 1.0_f64.hypot(dz_dx).hypot(dz_dy);
    let n_w = if norm.is_finite() && norm > 0.0 && dz_dx.is_finite() && dz_dy.is_finite() {
        let inv_n = 1.0 / norm;
        Vec3::new(-dz_dx * inv_n, -dz_dy * inv_n, inv_n)
    } else {
        Vec3::EZ
    };
    (zb + ru + ri, n_w)
}

struct DepositSpec {
    px: f64,
    py: f64,
    r_p: f64,
    r_target: f64,
}

#[allow(clippy::too_many_arguments)]
fn step_single_env(
    cfg: &DeformableTerrainConfig,
    dx: f64,
    dy: f64,
    d_diag: f64,
    shared_base: &[f64],
    env: &mut TerrainEnvState,
    bodies: &[TerramechContactBody],
    dt: f64,
    update_terrain: bool,
    avalanche_iters: usize,
) -> Vec<TerramechContactEval> {
    let m_count = bodies.len();
    if env.slip_j.len() != m_count {
        env.slip_j.resize(m_count, 0.0);
    }

    let nx = cfg.nx;
    let ny = cfg.ny;
    let x0 = cfg.x_range[0];
    let x1 = cfg.x_range[1];
    let y0 = cfg.y_range[0];
    let y1 = cfg.y_range[1];
    let inv_span_x = 1.0 / (x1 - x0).max(1e-12);
    let inv_span_y = 1.0 / (y1 - y0).max(1e-12);

    let mat = &cfg.material;
    let tan_phi = mat.tan_phi();
    let rankine_kp = mat.rankine_kp();
    let dt_pos = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
    let decay = (-cfg.j_decay_hz.max(0.0) * dt_pos).exp();
    let max_rut_depth = cfg.max_rut_depth.max(1e-4);
    let vs_safe = cfg.v_stick_m_s.max(1e-6);

    let base_e: &[f64] = env.base_h_override.as_deref().unwrap_or(shared_base);

    let mut out = Vec::with_capacity(m_count);
    let mut deposits: Vec<DepositSpec> = if update_terrain {
        Vec::with_capacity(m_count)
    } else {
        Vec::new()
    };

    // Pass 1: Evaluate all contact forces against the step-start terrain snapshot.
    for (m, body) in bodies.iter().enumerate() {
        let px = body.pos_w.x();
        let py = body.pos_w.y();
        let pz = body.pos_w.z();
        let v = body.vel_w;
        let j_old = if env.slip_j[m].is_finite() && env.slip_j[m] >= 0.0 {
            env.slip_j[m]
        } else {
            0.0
        };
        if !px.is_finite()
            || !py.is_finite()
            || !pz.is_finite()
            || !v.x().is_finite()
            || !v.y().is_finite()
            || !v.z().is_finite()
            || !body.patch_radius.is_finite()
            || !body.patch_width.is_finite()
            || body.patch_radius <= 0.0
            || body.patch_width <= 0.0
        {
            let j_next = j_old * decay;
            env.slip_j[m] = j_next;
            let n_w = if px.is_finite() && py.is_finite() {
                sample_height_and_normal_raw(
                    base_e,
                    &env.rut_grid,
                    &env.rim_grid,
                    nx,
                    ny,
                    x0,
                    x1,
                    y0,
                    y1,
                    dx,
                    dy,
                    px,
                    py,
                )
                .1
            } else {
                Vec3::EZ
            };
            out.push(TerramechContactEval {
                force_w: Vec3::ZERO,
                normal_w: n_w,
                penetration: 0.0,
                sinkage: 0.0,
                normal_force: 0.0,
                shear_stress_pa: 0.0,
                slip_j: j_next,
                in_contact: false,
            });
            continue;
        }
        let r_p = body.patch_radius.max(1e-4);
        let w_p = body.patch_width.max(1e-4);

        let (z_base, rut_val, rim_val) = sample_components(
            base_e,
            &env.rut_grid,
            &env.rim_grid,
            nx,
            ny,
            x0,
            y0,
            inv_span_x,
            inv_span_y,
            px,
            py,
        );
        let (_, n_w) = sample_height_and_normal_raw(
            base_e,
            &env.rut_grid,
            &env.rim_grid,
            nx,
            ny,
            x0,
            x1,
            y0,
            y1,
            dx,
            dy,
            px,
            py,
        );

        let rut_prev = (-rut_val).max(0.0);
        let z_ref = z_base + rim_val;
        let z_surf = z_ref - rut_prev;
        let z_bot = pz - r_p;
        let dz = z_surf - z_bot;

        if !dz.is_finite() || dz <= 0.0 {
            let j_next = j_old * decay;
            env.slip_j[m] = j_next;
            out.push(TerramechContactEval {
                force_w: Vec3::ZERO,
                normal_w: n_w,
                penetration: 0.0,
                sinkage: 0.0,
                normal_force: 0.0,
                shear_stress_pa: 0.0,
                slip_j: j_next,
                in_contact: false,
            });
            continue;
        }

        let z_tot = (z_ref - z_bot).max(0.0);
        let r_eff_min = r_p.min(w_p);
        let b_w = (2.0 * r_eff_min).max(1e-3);
        let a_c = (PI * r_p * r_eff_min).max(1e-5);

        let k_eq = mat.k_c / b_w + mat.k_phi;
        let p_plas = k_eq * z_tot.max(1e-9).powf(mat.n_exp);
        let p_elast = mat.k_unload * dz;
        let p_el_pl = p_elast.min(p_plas);

        let vn = v.dot(n_w);
        let p_tot = (p_el_pl - mat.damping_ns_m3 * vn).max(0.0);
        let f_n = p_tot * a_c;

        if !f_n.is_finite() || f_n <= 0.0 {
            let j_next = j_old * decay;
            env.slip_j[m] = j_next;
            out.push(TerramechContactEval {
                force_w: Vec3::ZERO,
                normal_w: n_w,
                penetration: dz,
                sinkage: z_tot,
                normal_force: 0.0,
                shear_stress_pa: 0.0,
                slip_j: j_next,
                in_contact: false,
            });
            continue;
        }

        let v_tan = v - vn * n_w;
        let v_tan_mag = v_tan.norm();
        let j_new = if v_tan_mag.is_finite() {
            j_old + v_tan_mag * dt_pos
        } else {
            j_old
        };
        env.slip_j[m] = j_new;

        let jh_fac = 1.0 - (-j_new / mat.k_shear_m.max(1e-6)).exp();
        let tau_jh = (mat.cohesion_pa + p_tot * tan_phi) * jh_fac;

        let mut f_t = Vec3::ZERO;
        if v_tan_mag.is_finite() && v_tan_mag > 1e-12 {
            let fwd = body.fwd_w;
            let t1_raw = fwd - fwd.dot(n_w) * n_w;
            let t1_n = t1_raw.norm();
            let t1 = if t1_n.is_finite() && t1_n > 1e-5 {
                t1_raw / t1_n
            } else {
                let alt = if n_w.x().abs() < 0.9 {
                    Vec3::EX
                } else {
                    Vec3::EY
                };
                n_w.cross(alt).normalized_or(Vec3::EX)
            };
            let t2 = n_w.cross(t1);

            let (mu_fwd_raw, mu_rev_raw, mu_lat_raw) = match body.mu_aniso {
                Some(mu) => (mu[0], mu[1], mu[2]),
                None => (mat.mu_fwd, mat.mu_rev, mat.mu_lat),
            };
            let mu_fwd = if mu_fwd_raw.is_finite() { mu_fwd_raw.max(0.0) } else { 0.0 };
            let mu_rev = if mu_rev_raw.is_finite() { mu_rev_raw.max(0.0) } else { 0.0 };
            let mu_lat_safe = if mu_lat_raw.is_finite() { mu_lat_raw.max(0.0) } else { 0.0 };

            let v1 = v_tan.dot(t1);
            let v2 = v_tan.dot(t2);
            let inv_vt = 1.0 / v_tan_mag;
            let u1 = v1 * inv_vt;
            let u2 = v2 * inv_vt;

            let w_fwd = 0.5 * (1.0 + (v1 / vs_safe).tanh());
            let mu_long = (mu_rev + (mu_fwd - mu_rev) * w_fwd).max(0.0);
            let denom_ell = (u1 * mu_lat_safe).hypot(u2 * mu_long);
            let mu_dir = if denom_ell.is_finite() && denom_ell > 1e-12 {
                let raw = (mu_long * mu_lat_safe) / denom_ell;
                if raw.is_finite() { raw } else { 0.0 }
            } else {
                0.0
            };

            let stick_fac = (v_tan_mag / vs_safe).tanh();
            let f_shear = stick_fac * mu_dir * tau_jh * a_c;

            let f_bul = if mat.k_bulldoze > 0.0 {
                let px_ah = px + r_p * (v_tan.x() * inv_vt);
                let py_ah = py + r_p * (v_tan.y() * inv_vt);
                let z_ah = eval_z_eff(
                    base_e,
                    &env.rut_grid,
                    &env.rim_grid,
                    nx,
                    ny,
                    x0,
                    y0,
                    inv_span_x,
                    inv_span_y,
                    px_ah,
                    py_ah,
                );
                let h_berm = if z_ah.is_finite() {
                    (z_ah - z_bot).max(0.0)
                } else {
                    0.0
                };
                stick_fac
                    * mat.k_bulldoze
                    * 0.5
                    * mat.rho_soil
                    * cfg.gravity
                    * rankine_kp
                    * w_p
                    * h_berm
                    * h_berm
            } else {
                0.0
            };

            let f_t_mag = f_shear + f_bul;
            if f_t_mag.is_finite() {
                f_t = -f_t_mag * (v_tan * inv_vt);
            }
        }

        out.push(TerramechContactEval {
            force_w: f_n * n_w + f_t,
            normal_w: n_w,
            penetration: dz,
            sinkage: z_tot,
            normal_force: f_n,
            shear_stress_pa: tau_jh,
            slip_j: j_new,
            in_contact: true,
        });

        if update_terrain {
            let r_plas_raw = z_tot - p_plas / mat.k_unload.max(1.0);
            let r_plas = if r_plas_raw.is_finite() {
                r_plas_raw.max(0.0)
            } else {
                0.0
            };
            let r_slip = if mat.k_slip_sink > 0.0 && v_tan_mag.is_finite() && v_tan_mag > 0.0 {
                mat.k_slip_sink * v_tan_mag * dt_pos
            } else {
                0.0
            };
            if r_slip.is_finite() {
                let r_target = max_rut_depth.min(r_plas.max(rut_prev) + r_slip);
                if r_target.is_finite()
                    && r_target > 1e-12
                    && px >= x0 - dx
                    && px <= x1 + dx
                    && py >= y0 - dy
                    && py <= y1 + dy
                {
                    deposits.push(DepositSpec {
                        px,
                        py,
                        r_p,
                        r_target,
                    });
                }
            }
        }
    }

    // Pass 2: Exact volume-conserving rut excavation + perimeter rim berm deposition.
    if update_terrain && !deposits.is_empty() {
        let inv_dx = 1.0 / dx.max(1e-9);
        let inv_dy = 1.0 / dy.max(1e-9);
        let d_cell = dx.hypot(dy);
        let max_dxy = dx.max(dy);
        let rim_frac = mat.rim_fraction;

        for dep in deposits {
            let px_c = dep.px.clamp(x0, x1);
            let py_c = dep.py.clamp(y0, y1);
            let r_dep = dep.r_p.max(1.3 * d_cell);
            let r_core = 0.6 * r_dep;
            let r_rim_out = r_dep + (1.5 * max_dxy).max(dep.r_p);

            let r_dep2 = r_dep * r_dep;
            let r_rim_out2 = r_rim_out * r_rim_out;
            if !r_dep2.is_finite() || !r_rim_out2.is_finite() {
                continue;
            }

            let ix_r0 = ((px_c - r_rim_out - x0) * inv_dx).floor() as isize;
            let ix_r1 = (((px_c + r_rim_out - x0) * inv_dx).floor() as isize).saturating_add(1);
            let iy_r0 = ((py_c - r_rim_out - y0) * inv_dy).floor() as isize;
            let iy_r1 = (((py_c + r_rim_out - y0) * inv_dy).floor() as isize).saturating_add(1);
            let ix_r0 = ix_r0.clamp(0, (nx as isize) - 1) as usize;
            let ix_r1 = ix_r1.clamp(0, (nx as isize) - 1) as usize;
            let iy_r0 = iy_r0.clamp(0, (ny as isize) - 1) as usize;
            let iy_r1 = iy_r1.clamp(0, (ny as isize) - 1) as usize;

            let mut n_rim: usize = 0;
            for ix in ix_r0..=ix_r1 {
                let dxc = (x0 + (ix as f64) * dx) - px_c;
                for iy in iy_r0..=iy_r1 {
                    let dyc = (y0 + (iy as f64) * dy) - py_c;
                    let d2 = dxc * dxc + dyc * dyc;
                    if d2 > r_dep2 && d2 <= r_rim_out2 {
                        n_rim += 1;
                    }
                }
            }
            if n_rim == 0 {
                continue;
            }

            let ix_d0 = ((px_c - r_dep - x0) * inv_dx).floor() as isize;
            let ix_d1 = (((px_c + r_dep - x0) * inv_dx).floor() as isize).saturating_add(1);
            let iy_d0 = ((py_c - r_dep - y0) * inv_dy).floor() as isize;
            let iy_d1 = (((py_c + r_dep - y0) * inv_dy).floor() as isize).saturating_add(1);
            let ix_d0 = ix_d0.clamp(0, (nx as isize) - 1) as usize;
            let ix_d1 = ix_d1.clamp(0, (nx as isize) - 1) as usize;
            let iy_d0 = iy_d0.clamp(0, (ny as isize) - 1) as usize;
            let iy_d1 = iy_d1.clamp(0, (ny as isize) - 1) as usize;

            let inv_band = 1.0 / (r_dep - r_core).max(1e-9);
            let mut d_h_total = 0.0;
            for ix in ix_d0..=ix_d1 {
                let dxc = (x0 + (ix as f64) * dx) - px_c;
                for iy in iy_d0..=iy_d1 {
                    let dyc = (y0 + (iy as f64) * dy) - py_c;
                    let d2 = dxc * dxc + dyc * dyc;
                    if d2 <= r_dep2 {
                        let d = d2.sqrt();
                        let w = if d > r_core {
                            let s = (d - r_core) * inv_band;
                            1.0 - s * s * (3.0 - 2.0 * s)
                        } else {
                            1.0
                        };
                        let target = -dep.r_target * w;
                        let cell_idx = ix * ny + iy;
                        if target < env.rut_grid[cell_idx] {
                            let delta = target - env.rut_grid[cell_idx];
                            env.rut_grid[cell_idx] = target;
                            d_h_total += -delta;
                        }
                    }
                }
            }

            if d_h_total > 0.0 && rim_frac > 0.0 {
                let add_rim = rim_frac * d_h_total / (n_rim as f64);
                for ix in ix_r0..=ix_r1 {
                    let dxc = (x0 + (ix as f64) * dx) - px_c;
                    for iy in iy_r0..=iy_r1 {
                        let dyc = (y0 + (iy as f64) * dy) - py_c;
                        let d2 = dxc * dxc + dyc * dyc;
                        if d2 > r_dep2 && d2 <= r_rim_out2 {
                            env.rim_grid[ix * ny + iy] += add_rim;
                        }
                    }
                }
            }
        }
    }

    if avalanche_iters > 0 {
        relax_avalanche_env(cfg, dx, dy, d_diag, shared_base, env, avalanche_iters);
    }

    out
}

fn relax_avalanche_env(
    cfg: &DeformableTerrainConfig,
    dx: f64,
    dy: f64,
    d_diag: f64,
    shared_base: &[f64],
    env: &mut TerrainEnvState,
    n_iters: usize,
) {
    if n_iters == 0 {
        return;
    }
    let nx = cfg.nx;
    let ny = cfg.ny;
    let tan_phi = cfg.material.tan_phi();
    let sr = cfg.material.slump_rate.clamp(0.0, 1.0);
    let erodible = cfg.erodible_base;
    let max_rut_depth = cfg.max_rut_depth.max(1e-4);
    let base_e: &[f64] = env.base_h_override.as_deref().unwrap_or(shared_base);

    let pass_specs: [(usize, usize, usize, f64); 8] = [
        (0, nx / 2, ny, dx * tan_phi),
        (1, (nx - 1) / 2, ny, dx * tan_phi),
        (2, nx, ny / 2, dy * tan_phi),
        (3, nx, (ny - 1) / 2, dy * tan_phi),
        (4, nx / 2, ny.saturating_sub(1), d_diag * tan_phi),
        (5, (nx - 1) / 2, ny.saturating_sub(1), d_diag * tan_phi),
        (6, nx / 2, ny.saturating_sub(1), d_diag * tan_phi),
        (7, (nx - 1) / 2, ny.saturating_sub(1), d_diag * tan_phi),
    ];

    for _ in 0..n_iters {
        let reverse = (env.avalanche_iter_parity & 1) == 1;
        env.avalanche_iter_parity = env.avalanche_iter_parity.wrapping_add(1);
        for step_k in 0..8 {
            let idx_spec = if reverse { 7 - step_k } else { step_k };
            let (pid, npx, npy, ds_tan_phi) = pass_specs[idx_spec];
            if npx == 0 || npy == 0 {
                continue;
            }
            for px_i in 0..npx {
                for py_i in 0..npy {
                    let (ux, uy, vx, vy) = match pid {
                        0 => (2 * px_i, py_i, 2 * px_i + 1, py_i),
                        1 => (2 * px_i + 1, py_i, 2 * px_i + 2, py_i),
                        2 => (px_i, 2 * py_i, px_i, 2 * py_i + 1),
                        3 => (px_i, 2 * py_i + 1, px_i, 2 * py_i + 2),
                        4 => (2 * px_i, py_i, 2 * px_i + 1, py_i + 1),
                        5 => (2 * px_i + 1, py_i, 2 * px_i + 2, py_i + 1),
                        6 => (2 * px_i, py_i + 1, 2 * px_i + 1, py_i),
                        _ => (2 * px_i + 1, py_i + 1, 2 * px_i + 2, py_i),
                    };
                    let u_off = ux * ny + uy;
                    let v_off = vx * ny + vy;

                    let mut rut_u = env.rut_grid[u_off];
                    let mut rim_u = env.rim_grid[u_off];
                    let mut rut_v = env.rut_grid[v_off];
                    let mut rim_v = env.rim_grid[v_off];

                    let z_u = base_e[u_off] + rut_u + rim_u;
                    let z_v = base_e[v_off] + rut_v + rim_v;
                    let dh = z_u - z_v;
                    let abs_dh = dh.abs();
                    if !dh.is_finite() || abs_dh <= ds_tan_phi {
                        continue;
                    }

                    let mut df = sr * 0.5 * (abs_dh - ds_tan_phi);
                    if df <= 0.0 {
                        continue;
                    }

                    if dh > 0.0 {
                        let avail = if !erodible {
                            rim_u.max(0.0)
                        } else {
                            rim_u.max(0.0) + (max_rut_depth + rut_u).max(0.0)
                        };
                        df = df.min(avail);
                        if df <= 0.0 {
                            continue;
                        }
                        apply_height_delta(&mut rut_u, &mut rim_u, -df);
                        apply_height_delta(&mut rut_v, &mut rim_v, df);
                    } else {
                        let avail = if !erodible {
                            rim_v.max(0.0)
                        } else {
                            rim_v.max(0.0) + (max_rut_depth + rut_v).max(0.0)
                        };
                        df = df.min(avail);
                        if df <= 0.0 {
                            continue;
                        }
                        apply_height_delta(&mut rut_v, &mut rim_v, -df);
                        apply_height_delta(&mut rut_u, &mut rim_u, df);
                    }

                    env.rut_grid[u_off] = rut_u;
                    env.rim_grid[u_off] = rim_u;
                    env.rut_grid[v_off] = rut_v;
                    env.rim_grid[v_off] = rim_v;
                }
            }
        }
    }
}

impl DeformableTerrainRs {
    /// Construct a new deformable heightfield, optionally initialized from a row-major `base_h` (`nx * ny`).
    pub fn new(mut cfg: DeformableTerrainConfig, base_h: Option<&[f64]>) -> Result<Self, String> {
        cfg.validate()?;
        cfg.max_rut_depth = cfg.max_rut_depth.max(1e-4);
        cfg.j_decay_hz = cfg.j_decay_hz.max(0.0);
        cfg.v_stick_m_s = cfg.v_stick_m_s.max(1e-6);

        let n_cells = cfg.nx * cfg.ny;
        let shared_base_h = match base_h {
            Some(src) => {
                if src.len() != n_cells {
                    return Err(format!(
                        "base_h length {} != nx * ny ({})",
                        src.len(),
                        n_cells
                    ));
                }
                src.iter().map(|&h| h + cfg.z_offset).collect()
            }
            None => vec![cfg.z_offset; n_cells],
        };
        let dx = (cfg.x_range[1] - cfg.x_range[0]) / ((cfg.nx - 1) as f64);
        let dy = (cfg.y_range[1] - cfg.y_range[0]) / ((cfg.ny - 1) as f64);
        let d_diag = dx.hypot(dy);
        let envs = (0..cfg.batch).map(|_| TerrainEnvState::new(n_cells)).collect();
        Ok(Self {
            cfg,
            dx,
            dy,
            d_diag,
            shared_base_h,
            envs,
        })
    }

    /// Construct a flat deformable terrain initialized from a named preset in [`TERRAMECH_PRESETS`].
    pub fn from_preset(
        preset: &str,
        nx: usize,
        ny: usize,
        x_range: [f64; 2],
        y_range: [f64; 2],
        batch: usize,
    ) -> Result<Self, String> {
        let material = TerramechMaterialCfg::from_preset(preset)
            .ok_or_else(|| format!("unknown terramech preset '{preset}'"))?;
        let cfg = DeformableTerrainConfig {
            nx,
            ny,
            x_range,
            y_range,
            batch,
            material,
            ..Default::default()
        };
        Self::new(cfg, None)
    }

    /// Assign distinct base heightfields (`batch` slices of length `nx * ny`).
    pub fn set_batched_base_heights(&mut self, base_heights: &[Vec<f64>]) -> Result<(), String> {
        if base_heights.len() != self.cfg.batch {
            return Err(format!(
                "base_heights count {} != batch {}",
                base_heights.len(),
                self.cfg.batch
            ));
        }
        let n_cells = self.cfg.nx * self.cfg.ny;
        for (e, h) in base_heights.iter().enumerate() {
            if h.len() != n_cells {
                return Err(format!(
                    "base_heights[{e}] length {} != nx * ny ({n_cells})",
                    h.len()
                ));
            }
            self.envs[e].base_h_override =
                Some(h.iter().map(|&v| v + self.cfg.z_offset).collect());
        }
        Ok(())
    }

    /// Access immutable terrain configuration.
    #[inline]
    pub fn config(&self) -> &DeformableTerrainConfig {
        &self.cfg
    }

    /// Grid spacing along X (`m`).
    #[inline]
    pub fn dx(&self) -> f64 {
        self.dx
    }

    /// Grid spacing along Y (`m`).
    #[inline]
    pub fn dy(&self) -> f64 {
        self.dy
    }

    /// Diagonal grid spacing `hypot(dx, dy)` (`m`).
    #[inline]
    pub fn d_diag(&self) -> f64 {
        self.d_diag
    }

    /// Number of environments `B`.
    #[inline]
    pub fn batch(&self) -> usize {
        self.cfg.batch
    }

    /// Step all environments using the same contact body slice (parallelized via Rayon for `B > 1`).
    pub fn step_contacts(
        &mut self,
        bodies: &[TerramechContactBody],
        dt: f64,
        update_terrain: bool,
        avalanche_iters: usize,
    ) -> TerramechStepResult {
        let m_count = bodies.len();
        let batch = self.envs.len();
        let cfg = &self.cfg;
        let dx = self.dx;
        let dy = self.dy;
        let d_diag = self.d_diag;
        let shared = &self.shared_base_h;

        let per_env: Vec<Vec<TerramechContactEval>> = if batch == 1 {
            vec![step_single_env(
                cfg,
                dx,
                dy,
                d_diag,
                shared,
                &mut self.envs[0],
                bodies,
                dt,
                update_terrain,
                avalanche_iters,
            )]
        } else {
            self.envs
                .par_iter_mut()
                .map(|env| {
                    step_single_env(
                        cfg,
                        dx,
                        dy,
                        d_diag,
                        shared,
                        env,
                        bodies,
                        dt,
                        update_terrain,
                        avalanche_iters,
                    )
                })
                .collect()
        };

        let mut contacts = Vec::with_capacity(batch * m_count);
        for env_out in per_env {
            contacts.extend(env_out);
        }
        TerramechStepResult {
            contacts,
            batch,
            contacts_per_env: m_count,
        }
    }

    /// Step all environments with distinct per-environment contact slices (Rayon-batched).
    ///
    /// Every inner slice must have the same length `M`; panics on batch or `M` mismatch.
    pub fn step_contacts_batched(
        &mut self,
        bodies_per_env: &[Vec<TerramechContactBody>],
        dt: f64,
        update_terrain: bool,
        avalanche_iters: usize,
    ) -> TerramechStepResult {
        let batch = self.envs.len();
        assert_eq!(
            bodies_per_env.len(),
            batch,
            "bodies_per_env len {} != batch {}",
            bodies_per_env.len(),
            batch
        );
        let m_count = bodies_per_env.first().map_or(0, Vec::len);
        for (e, b) in bodies_per_env.iter().enumerate() {
            assert_eq!(
                b.len(),
                m_count,
                "bodies_per_env[{e}] len {} != {m_count}",
                b.len()
            );
        }
        let cfg = &self.cfg;
        let dx = self.dx;
        let dy = self.dy;
        let d_diag = self.d_diag;
        let shared = &self.shared_base_h;

        let per_env: Vec<Vec<TerramechContactEval>> = if batch == 1 {
            vec![step_single_env(
                cfg,
                dx,
                dy,
                d_diag,
                shared,
                &mut self.envs[0],
                &bodies_per_env[0],
                dt,
                update_terrain,
                avalanche_iters,
            )]
        } else {
            self.envs
                .par_iter_mut()
                .zip(bodies_per_env.par_iter())
                .map(|(env, bodies)| {
                    step_single_env(
                        cfg,
                        dx,
                        dy,
                        d_diag,
                        shared,
                        env,
                        bodies,
                        dt,
                        update_terrain,
                        avalanche_iters,
                    )
                })
                .collect()
        };

        let mut contacts = Vec::with_capacity(batch * m_count);
        for env_out in per_env {
            contacts.extend(env_out);
        }
        TerramechStepResult {
            contacts,
            batch,
            contacts_per_env: m_count,
        }
    }

    /// Run `n_iters` 8-pass checkerboard angle-of-repose slumping sweeps on every environment.
    pub fn relax_avalanche(&mut self, n_iters: usize) {
        if n_iters == 0 {
            return;
        }
        let cfg = &self.cfg;
        let dx = self.dx;
        let dy = self.dy;
        let d_diag = self.d_diag;
        let shared = &self.shared_base_h;
        if self.envs.len() == 1 {
            relax_avalanche_env(cfg, dx, dy, d_diag, shared, &mut self.envs[0], n_iters);
        } else {
            self.envs.par_iter_mut().for_each(|env| {
                relax_avalanche_env(cfg, dx, dy, d_diag, shared, env, n_iters);
            });
        }
    }

    /// Reset deformed rut/rim grids and contact shear displacements.
    ///
    /// When `env_mask` is `Some`, only environments with `env_mask[e] == true` are reset.
    pub fn reset(&mut self, env_mask: Option<&[bool]>) {
        match env_mask {
            None => {
                for env in &mut self.envs {
                    env.reset();
                }
            }
            Some(mask) => {
                assert_eq!(
                    mask.len(),
                    self.envs.len(),
                    "env_mask len {} != batch {}",
                    mask.len(),
                    self.envs.len()
                );
                for (env, &flag) in self.envs.iter_mut().zip(mask.iter()) {
                    if flag {
                        env.reset();
                    }
                }
            }
        }
    }

    /// Sample effective height `base + rut + rim` and outward unit normal at `(px, py)`.
    pub fn sample_height_and_normal(&self, env_idx: usize, px: f64, py: f64) -> (f64, Vec3) {
        let env = &self.envs[env_idx];
        let base_e: &[f64] = env.base_h_override.as_deref().unwrap_or(&self.shared_base_h);
        sample_height_and_normal_raw(
            base_e,
            &env.rut_grid,
            &env.rim_grid,
            self.cfg.nx,
            self.cfg.ny,
            self.cfg.x_range[0],
            self.cfg.x_range[1],
            self.cfg.y_range[0],
            self.cfg.y_range[1],
            self.dx,
            self.dy,
            px,
            py,
        )
    }

    /// Sample positive rut excavation depth `max(-rut, 0)` at world coordinate `(px, py)`.
    pub fn sample_rut_depth(&self, env_idx: usize, px: f64, py: f64) -> f64 {
        let env = &self.envs[env_idx];
        let inv_span_x = 1.0 / (self.cfg.x_range[1] - self.cfg.x_range[0]).max(1e-12);
        let inv_span_y = 1.0 / (self.cfg.y_range[1] - self.cfg.y_range[0]).max(1e-12);
        let ux = if px.is_finite() {
            ((px - self.cfg.x_range[0]) * inv_span_x).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let uy = if py.is_finite() {
            ((py - self.cfg.y_range[0]) * inv_span_y).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let fx = ux * ((self.cfg.nx - 1) as f64);
        let fy = uy * ((self.cfg.ny - 1) as f64);
        (-bilinear(&env.rut_grid, self.cfg.nx, self.cfg.ny, fx, fy)).max(0.0)
    }

    /// Compute the full effective heightfield `base + rut + rim` (`nx * ny`) for `env_idx`.
    pub fn effective_height(&self, env_idx: usize) -> Vec<f64> {
        let env = &self.envs[env_idx];
        let base_e: &[f64] = env.base_h_override.as_deref().unwrap_or(&self.shared_base_h);
        base_e
            .iter()
            .zip(env.rut_grid.iter())
            .zip(env.rim_grid.iter())
            .map(|((&b, &ru), &ri)| b + ru + ri)
            .collect()
    }

    /// Borrow raw rut displacement grid (`<= 0`, length `nx * ny`) for `env_idx`.
    #[inline]
    pub fn rut_grid(&self, env_idx: usize) -> &[f64] {
        &self.envs[env_idx].rut_grid
    }

    /// Borrow raw mutable rut displacement grid for direct initialization / diagnostics.
    #[inline]
    pub fn rut_grid_mut(&mut self, env_idx: usize) -> &mut [f64] {
        &mut self.envs[env_idx].rut_grid
    }

    /// Borrow raw berm rim height grid (`>= 0`, length `nx * ny`) for `env_idx`.
    #[inline]
    pub fn rim_grid(&self, env_idx: usize) -> &[f64] {
        &self.envs[env_idx].rim_grid
    }

    /// Borrow raw mutable berm rim height grid for direct initialization / diagnostics.
    #[inline]
    pub fn rim_grid_mut(&mut self, env_idx: usize) -> &mut [f64] {
        &mut self.envs[env_idx].rim_grid
    }

    /// Net soil volume change `sum(rut + rim) * dx * dy` for `env_idx` (`0` under `rim_fraction = 1`).
    pub fn total_displaced_volume_error(&self, env_idx: usize) -> f64 {
        let env = &self.envs[env_idx];
        let sum_dh: f64 = env
            .rut_grid
            .iter()
            .zip(env.rim_grid.iter())
            .map(|(&ru, &ri)| ru + ri)
            .sum();
        sum_dh * self.dx * self.dy
    }

    /// Maximum pairwise neighbor slope `|dz| / ds` across all 8 axial + diagonal directions.
    pub fn max_slope_tan(&self, env_idx: usize) -> f64 {
        let h = self.effective_height(env_idx);
        let nx = self.cfg.nx;
        let ny = self.cfg.ny;
        let mut max_s = 0.0_f64;
        for ix in 0..nx {
            for iy in 0..ny {
                let z0 = h[ix * ny + iy];
                if ix + 1 < nx {
                    max_s = max_s.max((h[(ix + 1) * ny + iy] - z0).abs() / self.dx);
                }
                if iy + 1 < ny {
                    max_s = max_s.max((h[ix * ny + (iy + 1)] - z0).abs() / self.dy);
                }
                if ix + 1 < nx && iy + 1 < ny {
                    max_s = max_s.max((h[(ix + 1) * ny + (iy + 1)] - z0).abs() / self.d_diag);
                }
                if ix + 1 < nx && iy > 0 {
                    max_s = max_s.max((h[(ix + 1) * ny + (iy - 1)] - z0).abs() / self.d_diag);
                }
            }
        }
        max_s
    }

    /// Return `true` iff all base, rut, rim, and slip buffers contain exclusively finite values.
    pub fn check_finite(&self) -> bool {
        if !self.shared_base_h.iter().all(|v| v.is_finite()) {
            return false;
        }
        self.envs.iter().all(|env| {
            env.base_h_override
                .as_ref()
                .map_or(true, |b| b.iter().all(|v| v.is_finite()))
                && env.rut_grid.iter().all(|v| v.is_finite())
                && env.rim_grid.iter().all(|v| v.is_finite())
                && env.slip_j.iter().all(|v| v.is_finite())
        })
    }
}

// ============================================================================
// Variable-Projection Terramechanics Curve Calibration
// ============================================================================

/// Curve dataset input for [`fit_terramech_from_mpm_curves`].
#[derive(Clone, Debug, Default)]
pub struct TerramechFitInput<'a> {
    /// Single- or multi-width Bekker-Wong curves: `(plate_width_m, sinkage_m, pressure_pa)`.
    pub sinkage_curves: &'a [(f64, &'a [f64], &'a [f64])],
    /// Optional Janosi-Hanamoto cumulative shear displacement `j` (`m`).
    pub shear_disp_m: Option<&'a [f64]>,
    /// Optional Janosi-Hanamoto shear stress `tau` (`Pa`).
    pub shear_stress_pa: Option<&'a [f64]>,
    /// Optional normal stress `sigma` (`Pa`) paired with each shear sample.
    pub normal_stress_pa: Option<&'a [f64]>,
    /// Optional angle-of-repose measurement (`deg`), used when shear curves are omitted.
    pub repose_deg: Option<f64>,
    /// Optional anisotropic drawbar ratio `mu_rev / mu_fwd` (`>= 1.0`).
    pub drawbar_active_ratio: Option<f64>,
}

fn golden_min<F>(mut f: F, lo: f64, hi: f64, n_iters: usize) -> f64
where
    F: FnMut(f64) -> f64,
{
    let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut a = lo;
    let mut b = hi;
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    let mut fc = f(c);
    let mut fd = f(d);
    for _ in 0..n_iters {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = f(d);
        }
    }
    0.5 * (a + b)
}

/// Exact non-negative 2-column linear least squares `min_{x >= 0} ||x0 * c0 + x1 * c1 - rhs||_2^2`.
fn lstsq_2col_nonneg(c0: &[f64], c1: &[f64], rhs: &[f64]) -> (f64, f64) {
    let n0_sq: f64 = c0.iter().map(|&v| v * v).sum();
    let n1_sq: f64 = c1.iter().map(|&v| v * v).sum();
    if !n0_sq.is_finite() || !n1_sq.is_finite() || (n0_sq <= 1e-30 && n1_sq <= 1e-30) {
        return (0.0, 0.0);
    }
    let c0_y: f64 = c0.iter().zip(rhs.iter()).map(|(&a, &y)| a * y).sum();
    let c1_y: f64 = c1.iter().zip(rhs.iter()).map(|(&b, &y)| b * y).sum();
    if !c0_y.is_finite() || !c1_y.is_finite() {
        return (0.0, 0.0);
    }

    let (mut x0, mut x1) = if n0_sq > 1e-30 && n1_sq > 1e-30 {
        let s0 = n0_sq.sqrt();
        let s1 = n1_sq.sqrt();
        let dot01: f64 = c0
            .iter()
            .zip(c1.iter())
            .map(|(&a, &b)| (a / s0) * (b / s1))
            .sum();
        let r0 = c0_y / s0;
        let r1 = c1_y / s1;
        let det = 1.0 - dot01 * dot01;
        if det > 1e-14 {
            let u0 = (r0 - dot01 * r1) / det;
            let u1 = (r1 - dot01 * r0) / det;
            (u0 / s0, u1 / s1)
        } else {
            (0.0, c1_y / n1_sq)
        }
    } else if n1_sq > 1e-30 {
        (0.0, c1_y / n1_sq)
    } else {
        (c0_y / n0_sq, 0.0)
    };

    if x0 < 0.0 || x1 < 0.0 {
        let cand_x0 = if n0_sq > 1e-30 {
            (c0_y / n0_sq).max(0.0)
        } else {
            0.0
        };
        let cand_x1 = if n1_sq > 1e-30 {
            (c1_y / n1_sq).max(0.0)
        } else {
            0.0
        };
        let err_0: f64 = c1
            .iter()
            .zip(rhs.iter())
            .map(|(&b, &y)| (cand_x1 * b - y).powi(2))
            .sum();
        let err_1: f64 = c0
            .iter()
            .zip(rhs.iter())
            .map(|(&a, &y)| (cand_x0 * a - y).powi(2))
            .sum();
        if err_0 <= err_1 {
            x0 = 0.0;
            x1 = cand_x1;
        } else {
            x0 = cand_x0;
            x1 = 0.0;
        }
        if !x0.is_finite() || !x1.is_finite() {
            return (0.0, 0.0);
        }
    }
    (x0, x1)
}

fn fit_bekker_multi_width(
    b_arr: &[f64],
    z_arr: &[f64],
    p_arr: &[f64],
    base_cfg: &TerramechMaterialCfg,
) -> Result<(f64, f64, f64), String> {
    let mut b = Vec::new();
    let mut z = Vec::new();
    let mut p = Vec::new();
    for ((&bi, &zi), &pi) in b_arr.iter().zip(z_arr.iter()).zip(p_arr.iter()) {
        if bi.is_finite() && zi.is_finite() && pi.is_finite() && bi > 1e-6 && zi > 1e-9 && pi > 1e-6
        {
            b.push(bi);
            z.push(zi);
            p.push(pi);
        }
    }
    if b.len() < 2 {
        return Err("at least 2 valid (b, z, p) points required for Bekker-Wong fit".to_string());
    }

    let b0 = b[0];
    let has_multi_width = b.iter().any(|&bi| (bi - b0).abs() > 1e-9);
    if !has_multi_width {
        let n_pts = b.len() as f64;
        let ln_z: Vec<f64> = z.iter().map(|&zi| zi.ln()).collect();
        let ln_p: Vec<f64> = p.iter().map(|&pi| pi.ln()).collect();
        let mean_x = ln_z.iter().sum::<f64>() / n_pts;
        let mean_y = ln_p.iter().sum::<f64>() / n_pts;
        let mut var_x = 0.0;
        let mut cov_xy = 0.0;
        for (&lx, &ly) in ln_z.iter().zip(ln_p.iter()) {
            let dx = lx - mean_x;
            var_x += dx * dx;
            cov_xy += dx * (ly - mean_y);
        }
        if var_x <= 1e-16 || !var_x.is_finite() {
            return Err("degenerate sinkage points for single-width Bekker-Wong fit".to_string());
        }
        let n_fit = cov_xy / var_x;
        let ln_k = mean_y - n_fit * mean_x;
        let k_eq = ln_k.exp();
        if !n_fit.is_finite() || n_fit <= 0.0 || !k_eq.is_finite() || k_eq <= 0.0 {
            return Err(format!(
                "ill-conditioned single-width Bekker-Wong fit (n={n_fit}, k_eq={k_eq})"
            ));
        }
        let kc_base = base_cfg.k_c.max(0.0);
        let kphi_base = base_cfg.k_phi.max(0.0);
        let denom = (kc_base / b0 + kphi_base).max(1e-12);
        let frac_c = ((kc_base / b0) / denom).clamp(0.0, 1.0);
        return Ok((frac_c * k_eq * b0, (1.0 - frac_c) * k_eq, n_fit));
    }

    let n_pts = p.len();
    let inv_b: Vec<f64> = b.iter().map(|&bi| 1.0 / bi).collect();
    let inv_p: Vec<f64> = p.iter().map(|&pi| 1.0 / pi).collect();
    let rhs = vec![1.0_f64; n_pts];

    let solve_kc_kphi = |n_val: f64| -> (f64, f64, f64) {
        let mut col0 = Vec::with_capacity(n_pts);
        let mut col1 = Vec::with_capacity(n_pts);
        for i in 0..n_pts {
            let zn_ip = z[i].powf(n_val) * inv_p[i];
            col0.push(zn_ip * inv_b[i]);
            col1.push(zn_ip);
        }
        let (kc_v, kphi_v) = lstsq_2col_nonneg(&col0, &col1, &rhs);
        let mut err = 0.0;
        for i in 0..n_pts {
            let res = (kc_v * col0[i] + kphi_v * col1[i]) - 1.0;
            err += res * res;
        }
        if !err.is_finite() || !kc_v.is_finite() || !kphi_v.is_finite() {
            return (0.0, 0.0, f64::INFINITY);
        }
        (kc_v, kphi_v, err)
    };

    let n_grid = 95usize;
    let n_lo = 0.15_f64;
    let n_hi = 2.50_f64;
    let mut best_idx = 0usize;
    let mut best_err = f64::INFINITY;
    let grid_n: Vec<f64> = (0..n_grid)
        .map(|i| n_lo + (n_hi - n_lo) * (i as f64) / ((n_grid - 1) as f64))
        .collect();
    for (i, &nv) in grid_n.iter().enumerate() {
        let (_, _, err) = solve_kc_kphi(nv);
        if err < best_err {
            best_err = err;
            best_idx = i;
        }
    }
    if !best_err.is_finite() {
        return Err("ill-conditioned multi-width Bekker-Wong fit".to_string());
    }
    let lo = grid_n[best_idx.saturating_sub(1)];
    let hi = grid_n[(best_idx + 1).min(n_grid - 1)];
    let n_opt = golden_min(|nv| solve_kc_kphi(nv).2, lo, hi, 55);
    let (kc_opt, kphi_opt, err_opt) = solve_kc_kphi(n_opt);
    if !err_opt.is_finite()
        || !kc_opt.is_finite()
        || !kphi_opt.is_finite()
        || (kc_opt <= 0.0 && kphi_opt <= 0.0)
    {
        return Err("degenerate multi-width Bekker-Wong fit result".to_string());
    }
    Ok((kc_opt, kphi_opt, n_opt))
}

fn fit_janosi_hanamoto(
    j_arr: &[f64],
    tau_arr: &[f64],
    sigma_arr: &[f64],
    base_cfg: &TerramechMaterialCfg,
) -> Result<(f64, f64, f64), String> {
    let mut j = Vec::new();
    let mut tau = Vec::new();
    let mut sig = Vec::new();
    for ((&ji, &ti), &si) in j_arr.iter().zip(tau_arr.iter()).zip(sigma_arr.iter()) {
        if ji.is_finite() && ji > 1e-9 && ti.is_finite() && si.is_finite() {
            j.push(ji);
            tau.push(ti);
            sig.push(si);
        }
    }
    if j.len() < 2 {
        return Err(
            "at least 2 valid (j, tau, sigma) points required for Janosi-Hanamoto fit".to_string(),
        );
    }

    let n_pts = j.len();
    let mean_sig = sig.iter().sum::<f64>() / (n_pts as f64);
    let mean_abs_sig = sig.iter().map(|s| s.abs()).sum::<f64>() / (n_pts as f64);
    let std_sig = (sig
        .iter()
        .map(|&s| (s - mean_sig).powi(2))
        .sum::<f64>()
        / (n_pts as f64))
        .sqrt();
    let sig_var = std_sig > 1e-6 * mean_abs_sig.max(1.0);

    let solve_c_tanphi = |k_val: f64| -> (f64, f64, f64) {
        let inv_k = 1.0 / k_val.max(1e-9);
        let g: Vec<f64> = j.iter().map(|&ji| 1.0 - (-ji * inv_k).exp()).collect();
        let (c_v, tphi_v, err) = if sig_var {
            let sg: Vec<f64> = g.iter().zip(sig.iter()).map(|(&gi, &si)| gi * si).collect();
            let (cv, tv) = lstsq_2col_nonneg(&g, &sg, &tau);
            let mut e = 0.0;
            for i in 0..n_pts {
                let pred = (cv + tv * sig[i]) * g[i];
                let d = tau[i] - pred;
                e += d * d;
            }
            (cv, tv, e)
        } else {
            let cv = base_cfg.cohesion_pa.max(0.0);
            let g_sq: f64 = g.iter().map(|&gi| gi * gi).sum();
            let g_tau: f64 = g.iter().zip(tau.iter()).map(|(&gi, &ti)| gi * ti).sum();
            let tau_max = g_tau / g_sq.max(1e-30);
            let sig0 = mean_sig.max(1e-6);
            let tv = ((tau_max - cv) / sig0).max(0.0);
            let mut e = 0.0;
            for i in 0..n_pts {
                let d = tau[i] - tau_max * g[i];
                e += d * d;
            }
            (cv, tv, e)
        };
        if !c_v.is_finite() || !tphi_v.is_finite() || !err.is_finite() {
            return (0.0, 0.0, f64::INFINITY);
        }
        (c_v, tphi_v, err)
    };

    let n_grid = 80usize;
    let k_lo = 1e-4_f64;
    let k_hi = 0.5_f64;
    let ratio = k_hi / k_lo;
    let grid_k: Vec<f64> = (0..n_grid)
        .map(|i| k_lo * ratio.powf((i as f64) / ((n_grid - 1) as f64)))
        .collect();
    let mut best_idx = 0usize;
    let mut best_err = f64::INFINITY;
    for (i, &kv) in grid_k.iter().enumerate() {
        let (_, _, err) = solve_c_tanphi(kv);
        if err < best_err {
            best_err = err;
            best_idx = i;
        }
    }
    if !best_err.is_finite() {
        return Err("ill-conditioned Janosi-Hanamoto shear fit".to_string());
    }
    let lo = grid_k[best_idx.saturating_sub(1)];
    let hi = grid_k[(best_idx + 1).min(n_grid - 1)];
    let k_opt = golden_min(|kv| solve_c_tanphi(kv).2, lo, hi, 55);
    let (c_opt, tphi_opt, err_opt) = solve_c_tanphi(k_opt);
    if !err_opt.is_finite() || !c_opt.is_finite() || !tphi_opt.is_finite() || !k_opt.is_finite() {
        return Err("degenerate Janosi-Hanamoto fit result".to_string());
    }
    let phi_deg = tphi_opt.max(0.0).atan().to_degrees().clamp(0.0, 89.8);
    Ok((c_opt, phi_deg, k_opt))
}

/// Calibrate a [`TerramechMaterialCfg`] from analytical or MPM pressure-sinkage and shear curves.
///
/// Mirrors Python `fit_terramech_from_mpm_curves` using variable projection + golden-section search.
pub fn fit_terramech_from_mpm_curves(
    input: &TerramechFitInput<'_>,
    base_cfg: &TerramechMaterialCfg,
) -> Result<TerramechMaterialCfg, String> {
    let mut cfg = *base_cfg;

    if !input.sinkage_curves.is_empty() {
        let mut b_all = Vec::new();
        let mut z_all = Vec::new();
        let mut p_all = Vec::new();
        for &(b_w, z_s, p_s) in input.sinkage_curves {
            if z_s.len() != p_s.len() {
                return Err(format!(
                    "sinkage curve length mismatch: {} != {}",
                    z_s.len(),
                    p_s.len()
                ));
            }
            for (&zi, &pi) in z_s.iter().zip(p_s.iter()) {
                b_all.push(b_w);
                z_all.push(zi);
                p_all.push(pi);
            }
        }
        let (k_c, k_phi, n_exp) = fit_bekker_multi_width(&b_all, &z_all, &p_all, &cfg)?;
        cfg.k_c = k_c;
        cfg.k_phi = k_phi;
        cfg.n_exp = n_exp;
    }

    if let (Some(j_s), Some(tau_s), Some(sig_s)) = (
        input.shear_disp_m,
        input.shear_stress_pa,
        input.normal_stress_pa,
    ) {
        if j_s.len() != tau_s.len() || j_s.len() != sig_s.len() {
            return Err(format!(
                "shear curve length mismatch: j={}, tau={}, sigma={}",
                j_s.len(),
                tau_s.len(),
                sig_s.len()
            ));
        }
        let (c_pa, phi_deg, k_shear_m) = fit_janosi_hanamoto(j_s, tau_s, sig_s, &cfg)?;
        cfg.cohesion_pa = c_pa;
        cfg.phi_deg = phi_deg;
        cfg.k_shear_m = k_shear_m;
    } else if let Some(repose_deg) = input.repose_deg {
        if !repose_deg.is_finite() || !(0.0..89.9).contains(&repose_deg) {
            return Err(format!("invalid repose_deg {repose_deg}"));
        }
        cfg.phi_deg = repose_deg;
    }

    if let Some(ratio) = input.drawbar_active_ratio {
        if !ratio.is_finite() {
            return Err("drawbar_active_ratio must be finite".to_string());
        }
        let r = ratio.max(1.0);
        cfg.mu_rev = 1.0;
        cfg.mu_fwd = (1.0 / r).max(1e-3);
    }

    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_presets_finite_and_valid() {
        assert_eq!(TERRAMECH_PRESETS.len(), 5);
        let expected_names = [
            "dry_sand",
            "wet_clay",
            "loose_gravel",
            "turf_grass",
            "snow_pack",
        ];
        for ((name, cfg), exp) in TERRAMECH_PRESETS.iter().zip(expected_names.iter()) {
            assert_eq!(name, exp);
            assert!(cfg.is_finite_and_valid(), "preset {name} invalid");
            let looked_up = terramech_preset(&format!("  {}  ", name.to_ascii_uppercase()))
                .expect("preset lookup should be case-insensitive and trimmed");
            assert_eq!(looked_up, *cfg);
        }
        assert!(terramech_preset("nonexistent_soil").is_none());

        let sand = TerramechMaterialCfg::dry_sand();
        assert_eq!(sand.k_c, 990.0);
        assert_eq!(sand.k_phi, 1.528e6);
        assert_eq!(sand.n_exp, 1.10);
        assert_eq!(sand.phi_deg, 34.0);
        assert!((sand.rankine_kp() - 3.537132037454).abs() < 1e-6);
    }

    #[test]
    fn bekker_wong_monotonic_sinkage_and_elastic_unloading() {
        let mut mat = TerramechMaterialCfg::dry_sand();
        mat.damping_ns_m3 = 0.0;
        let cfg = DeformableTerrainConfig {
            nx: 32,
            ny: 32,
            x_range: [-0.5, 0.5],
            y_range: [-0.5, 0.5],
            material: mat,
            ..Default::default()
        };
        let mut terrain = DeformableTerrainRs::new(cfg, None).unwrap();
        let r: f64 = 0.04;
        let w: f64 = 0.03;
        let b_w = 2.0 * r.min(w);
        let a_c = PI * r * r.min(w);
        let k_eq = mat.k_c / b_w + mat.k_phi;

        let mut prev_fn = -1.0;
        for step in 1..=8 {
            let z = 0.005 * (step as f64);
            let body = TerramechContactBody::new(Vec3::new(0.0, 0.0, r - z), Vec3::ZERO, r, w);
            let res = terrain.step_contacts(&[body], 0.002, false, 0);
            let c = res.contact(0, 0);
            assert!(c.in_contact);
            let p_expected = k_eq * z.powf(mat.n_exp);
            let fn_expected = p_expected * a_c;
            assert!(
                (c.normal_force - fn_expected).abs() / fn_expected < 1e-12,
                "step {step}: got {} expected {}",
                c.normal_force,
                fn_expected
            );
            assert!(c.normal_force > prev_fn);
            prev_fn = c.normal_force;
        }

        // Indent terrain to create a rut, then reload slightly inside the compacted rut.
        let deep = TerramechContactBody::new(Vec3::new(0.0, 0.0, r - 0.04), Vec3::ZERO, r, w);
        let _ = terrain.step_contacts(&[deep], 0.002, true, 0);
        let rut_d = terrain.sample_rut_depth(0, 0.0, 0.0);
        assert!(rut_d > 0.01);
        let reload = TerramechContactBody::new(
            Vec3::new(0.0, 0.0, r - (rut_d + 0.001)),
            Vec3::ZERO,
            r,
            w,
        );
        let res_reload = terrain.step_contacts(&[reload], 0.002, false, 0);
        let cr = res_reload.contact(0, 0);
        assert!(cr.in_contact);
        let p_elast = mat.k_unload * cr.penetration;
        let p_plas = k_eq * cr.sinkage.powf(mat.n_exp);
        assert!(p_elast < p_plas);
        assert!((cr.normal_force - p_elast * a_c).abs() < 1e-9);
    }

    #[test]
    fn janosi_hanamoto_saturation_matches_analytic() {
        let mut mat = TerramechMaterialCfg::wet_clay();
        mat.damping_ns_m3 = 0.0;
        mat.k_bulldoze = 0.0;
        mat.k_slip_sink = 0.0;
        let cfg = DeformableTerrainConfig {
            nx: 32,
            ny: 32,
            x_range: [-1.0, 1.0],
            y_range: [-1.0, 1.0],
            material: mat,
            ..Default::default()
        };
        let mut terrain = DeformableTerrainRs::new(cfg, None).unwrap();
        let r: f64 = 0.03;
        let z: f64 = 0.015;
        let v_x = 0.2;
        let dt = 0.005;
        let b_w = 2.0 * r;
        let p_norm = (mat.k_c / b_w + mat.k_phi) * z.powf(mat.n_exp);
        let tau_max = mat.cohesion_pa + p_norm * mat.tan_phi();

        let mut prev_tau = -1.0;
        for step in 1..=120 {
            let body = TerramechContactBody::new(
                Vec3::new(0.0, 0.0, r - z),
                Vec3::new(v_x, 0.0, 0.0),
                r,
                r,
            );
            let res = terrain.step_contacts(&[body], dt, false, 0);
            let c = res.contact(0, 0);
            let j_exp = (step as f64) * v_x * dt;
            let tau_exp = tau_max * (1.0 - (-j_exp / mat.k_shear_m).exp());
            assert!((c.slip_j - j_exp).abs() < 1e-12);
            assert!(
                (c.shear_stress_pa - tau_exp).abs() / tau_max < 1e-12,
                "got {} expected {}",
                c.shear_stress_pa,
                tau_exp
            );
            assert!(c.shear_stress_pa >= prev_tau);
            assert!(c.force_w.x() < 0.0);
            prev_tau = c.shear_stress_pa;
        }
        assert!((prev_tau - tau_max).abs() / tau_max < 1e-3);
    }

    #[test]
    fn rankine_bulldozing_increases_drag_into_berm() {
        let mut mat = TerramechMaterialCfg::dry_sand();
        mat.damping_ns_m3 = 0.0;
        let cfg = DeformableTerrainConfig {
            nx: 41,
            ny: 41,
            x_range: [-0.5, 0.5],
            y_range: [-0.5, 0.5],
            material: mat,
            ..Default::default()
        };
        let mut flat = DeformableTerrainRs::new(cfg.clone(), None).unwrap();
        let mut mat_nobul = mat;
        mat_nobul.k_bulldoze = 0.0;
        let mut nobul = DeformableTerrainRs::new(
            DeformableTerrainConfig {
                material: mat_nobul,
                ..cfg
            },
            None,
        )
        .unwrap();

        let r = 0.04;
        let w = 0.05;
        let berm_h = 0.03;
        // Raise a uniform berm directly in front of the contact patch.
        for ix in 20..=30 {
            for iy in 15..=25 {
                flat.rim_grid_mut(0)[ix * 41 + iy] = berm_h;
                nobul.rim_grid_mut(0)[ix * 41 + iy] = berm_h;
            }
        }
        let body = TerramechContactBody::new(
            Vec3::new(-0.02, 0.0, r - 0.005),
            Vec3::new(0.1, 0.0, 0.0),
            r,
            w,
        );
        let res_bul = flat.step_contacts(&[body], 0.002, false, 0);
        let res_nobul = nobul.step_contacts(&[body], 0.002, false, 0);
        let drag_bul = -res_bul.contact(0, 0).force_w.x();
        let drag_nobul = -res_nobul.contact(0, 0).force_w.x();

        let n_w = res_bul.contact(0, 0).normal_w;
        let v_tan = Vec3::new(0.1, 0.0, 0.0) - Vec3::new(0.1, 0.0, 0.0).dot(n_w) * n_w;
        let dir_x = v_tan.normalized().x();
        let (z_ah, _) = flat.sample_height_and_normal(0, -0.02 + r * dir_x, 0.0);
        let h_eff = (z_ah - (-0.005)).max(0.0);
        let stick_fac = (v_tan.norm() / 1e-3).tanh();
        let expected_bul =
            stick_fac * mat.k_bulldoze * 0.5 * mat.rho_soil * 9.81 * mat.rankine_kp() * w * h_eff * h_eff;
        assert!(drag_bul > drag_nobul);
        assert!(
            ((drag_bul - drag_nobul) - expected_bul * dir_x).abs() < 1e-6,
            "delta={}, expected={}",
            drag_bul - drag_nobul,
            expected_bul * dir_x
        );
    }

    #[test]
    fn mass_conservation_rut_berm_and_slumping() {
        let cfg = DeformableTerrainConfig {
            nx: 48,
            ny: 48,
            x_range: [-0.6, 0.6],
            y_range: [-0.6, 0.6],
            material: TerramechMaterialCfg::dry_sand(),
            ..Default::default()
        };
        let mut terrain = DeformableTerrainRs::new(cfg, None).unwrap();
        let bodies = [
            TerramechContactBody::new(Vec3::new(-0.08, 0.0, 0.01), Vec3::new(0.3, 0.0, -0.05), 0.04, 0.04),
            TerramechContactBody::new(Vec3::new(-0.02, 0.03, 0.008), Vec3::new(0.2, -0.1, 0.0), 0.045, 0.035),
            TerramechContactBody::new(Vec3::new(0.06, -0.02, 0.012), Vec3::new(-0.25, 0.15, 0.0), 0.035, 0.035),
        ];

        for _ in 0..10 {
            let _ = terrain.step_contacts(&bodies, 0.005, true, 0);
        }
        let min_rut = terrain
            .rut_grid(0)
            .iter()
            .copied()
            .fold(0.0_f64, f64::min);
        let max_rim = terrain
            .rim_grid(0)
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);
        assert!(min_rut < -0.005);
        assert!(max_rim > 0.001);
        assert!(terrain.total_displaced_volume_error(0).abs() < 1e-13);

        terrain.relax_avalanche(40);
        assert!(terrain.check_finite());
        assert!(
            terrain.total_displaced_volume_error(0).abs() < 1e-13,
            "volume error after slumping: {}",
            terrain.total_displaced_volume_error(0)
        );
    }

    #[test]
    fn avalanche_slumping_clamps_excessive_slopes() {
        for erodible_base in [false, true] {
            let mut mat = TerramechMaterialCfg::dry_sand();
            mat.phi_deg = 30.0;
            mat.slump_rate = 0.50;
            let cfg = DeformableTerrainConfig {
                nx: 32,
                ny: 32,
                x_range: [-0.5, 0.5],
                y_range: [-0.5, 0.5],
                material: mat,
                erodible_base,
                max_rut_depth: 0.4,
                ..Default::default()
            };
            let mut terrain = DeformableTerrainRs::new(cfg, None).unwrap();
            for ix in 12..20 {
                for iy in 12..20 {
                    terrain.rim_grid_mut(0)[ix * 32 + iy] = 0.12;
                }
            }
            let vol_before = terrain.total_displaced_volume_error(0);
            assert!(terrain.max_slope_tan(0) > mat.tan_phi() * 2.0);
            terrain.relax_avalanche(80);
            let vol_after = terrain.total_displaced_volume_error(0);
            assert!((vol_after - vol_before).abs() < 1e-13);
            assert!(
                terrain.max_slope_tan(0) <= mat.tan_phi() * 1.01,
                "erodible={erodible_base}: slope {} > tan(phi) {}",
                terrain.max_slope_tan(0),
                mat.tan_phi()
            );
        }
    }

    #[test]
    fn fit_terramech_from_mpm_curves_recovers_synthetic_params() {
        let truth = TerramechMaterialCfg {
            k_c: 5200.0,
            k_phi: 8.4e5,
            n_exp: 0.78,
            cohesion_pa: 3400.0,
            phi_deg: 26.5,
            k_shear_m: 0.018,
            ..TerramechMaterialCfg::dry_sand()
        };

        let z_grid: Vec<f64> = (1..=12).map(|i| 0.005 * (i as f64)).collect();
        let b1 = 0.04;
        let b2 = 0.10;
        let p1: Vec<f64> = z_grid
            .iter()
            .map(|&z| (truth.k_c / b1 + truth.k_phi) * z.powf(truth.n_exp))
            .collect();
        let p2: Vec<f64> = z_grid
            .iter()
            .map(|&z| (truth.k_c / b2 + truth.k_phi) * z.powf(truth.n_exp))
            .collect();

        let mut j_all = Vec::new();
        let mut tau_all = Vec::new();
        let mut sig_all = Vec::new();
        for &sig in &[4000.0_f64, 15000.0_f64] {
            for k in 1..=15 {
                let j = 0.004 * (k as f64);
                let tau = (truth.cohesion_pa + sig * truth.tan_phi())
                    * (1.0 - (-j / truth.k_shear_m).exp());
                j_all.push(j);
                tau_all.push(tau);
                sig_all.push(sig);
            }
        }

        let input = TerramechFitInput {
            sinkage_curves: &[(b1, &z_grid, &p1), (b2, &z_grid, &p2)],
            shear_disp_m: Some(&j_all),
            shear_stress_pa: Some(&tau_all),
            normal_stress_pa: Some(&sig_all),
            repose_deg: None,
            drawbar_active_ratio: Some(2.5),
        };
        let fitted = fit_terramech_from_mpm_curves(&input, &TerramechMaterialCfg::dry_sand()).unwrap();

        assert!((fitted.k_c - truth.k_c).abs() / truth.k_c < 0.05);
        assert!((fitted.k_phi - truth.k_phi).abs() / truth.k_phi < 0.05);
        assert!((fitted.n_exp - truth.n_exp).abs() / truth.n_exp < 0.05);
        assert!((fitted.cohesion_pa - truth.cohesion_pa).abs() / truth.cohesion_pa < 0.05);
        assert!((fitted.phi_deg - truth.phi_deg).abs() / truth.phi_deg < 0.05);
        assert!((fitted.k_shear_m - truth.k_shear_m).abs() / truth.k_shear_m < 0.05);
        assert!((fitted.mu_rev - 1.0).abs() < 1e-12);
        assert!((fitted.mu_fwd - 0.4).abs() < 1e-12);

        // Single-width fallback + repose_deg
        let single = TerramechFitInput {
            sinkage_curves: &[(b1, &z_grid, &p1)],
            repose_deg: Some(31.0),
            ..Default::default()
        };
        let fitted_1w =
            fit_terramech_from_mpm_curves(&single, &TerramechMaterialCfg::dry_sand()).unwrap();
        assert!((fitted_1w.n_exp - truth.n_exp).abs() / truth.n_exp < 1e-6);
        assert!((fitted_1w.phi_deg - 31.0).abs() < 1e-12);
    }

    #[test]
    fn batched_rayon_isolation_and_selective_reset() {
        let cfg = DeformableTerrainConfig {
            nx: 24,
            ny: 24,
            x_range: [-0.4, 0.4],
            y_range: [-0.4, 0.4],
            batch: 4,
            material: TerramechMaterialCfg::loose_gravel(),
            ..Default::default()
        };
        let mut terrain = DeformableTerrainRs::new(cfg, None).unwrap();
        let bodies_per_env: Vec<Vec<TerramechContactBody>> = (0..4)
            .map(|e| {
                vec![TerramechContactBody::new(
                    Vec3::new(0.0, 0.0, 0.03 - 0.005 * ((e + 1) as f64)),
                    Vec3::ZERO,
                    0.03,
                    0.03,
                )]
            })
            .collect();
        let res = terrain.step_contacts_batched(&bodies_per_env, 0.002, true, 2);
        assert_eq!(res.batch, 4);
        assert_eq!(res.contacts_per_env, 1);
        for e in 0..3 {
            assert!(res.contact(e + 1, 0).normal_force > res.contact(e, 0).normal_force);
        }
        terrain.reset(Some(&[true, false, true, false]));
        assert_eq!(terrain.sample_rut_depth(0, 0.0, 0.0), 0.0);
        assert!(terrain.sample_rut_depth(1, 0.0, 0.0) > 0.0);
        assert_eq!(terrain.sample_rut_depth(2, 0.0, 0.0), 0.0);
        assert!(terrain.sample_rut_depth(3, 0.0, 0.0) > 0.0);
        let (h, n) = terrain.sample_height_and_normal(1, 0.0, 0.0);
        assert!(h.is_finite());
        assert!((n.norm() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn edge_cases_zero_patch_huge_patch_nan_and_ill_conditioned_fit() {
        let cfg = DeformableTerrainConfig {
            nx: 16,
            ny: 16,
            x_range: [-0.5, 0.5],
            y_range: [-0.5, 0.5],
            material: TerramechMaterialCfg::dry_sand(),
            ..Default::default()
        };
        let mut terrain = DeformableTerrainRs::new(cfg.clone(), None).unwrap();

        // Zero patch radius/width yields non-contact and zero terrain excavation.
        let zero_r = TerramechContactBody::new(Vec3::new(0.0, 0.0, -0.02), Vec3::new(0.5, 0.0, 0.0), 0.0, 0.03);
        let zero_w = TerramechContactBody::new(Vec3::new(0.0, 0.0, -0.02), Vec3::new(0.5, 0.0, 0.0), 0.03, 0.0);
        // Huge patch radius must not overflow integer grid indices.
        let huge_r = TerramechContactBody::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.1, 0.0, 0.0), 1e30, 0.05);
        // Non-finite pos/vel/mu must not poison slip_j or terrain buffers.
        let mut bad = TerramechContactBody::new(Vec3::new(f64::NAN, 0.0, -0.01), Vec3::new(f64::INFINITY, 0.0, 0.0), 0.03, 0.03);
        bad.mu_aniso = Some([f64::NAN, f64::INFINITY, -1.0]);
        let bad_vel = TerramechContactBody {
            pos_w: Vec3::new(0.0, 0.0, 0.02),
            vel_w: Vec3::new(f64::NAN, 0.0, 0.0),
            fwd_w: Vec3::new(f64::INFINITY, 0.0, 0.0),
            patch_radius: 0.03,
            patch_width: 0.03,
            mu_aniso: Some([f64::INFINITY, f64::NAN, 1.0]),
        };

        let mut bad_mu = TerramechContactBody::new(Vec3::new(0.0, 0.0, 0.01), Vec3::new(0.2, 0.0, 0.0), 0.03, 0.03);
        bad_mu.fwd_w = Vec3::new(f64::INFINITY, 0.0, 0.0);
        bad_mu.mu_aniso = Some([f64::NAN, f64::INFINITY, -1.0]);

        let res = terrain.step_contacts(&[zero_r, zero_w, huge_r, bad, bad_vel, bad_mu], f64::NAN, true, 2);
        assert!(!res.contact(0, 0).in_contact);
        assert!(!res.contact(0, 1).in_contact);
        assert!(!res.contact(0, 3).in_contact);
        assert!(!res.contact(0, 4).in_contact);
        assert!(res.contact(0, 5).in_contact);
        assert!(res.contact(0, 5).force_w.x().is_finite());
        assert!(res.contact(0, 5).force_w.y().is_finite());
        assert!(res.contact(0, 5).force_w.z().is_finite());
        assert!(terrain.check_finite());
        assert!(terrain.total_displaced_volume_error(0).abs() < 1e-13);

        // Non-finite sampling returns finite height and unit normal.
        let (h_nan, n_nan) = terrain.sample_height_and_normal(0, f64::NAN, f64::INFINITY);
        assert!(h_nan.is_finite());
        assert!((n_nan.norm() - 1.0).abs() < 1e-12);
        assert_eq!(terrain.sample_rut_depth(0, f64::NAN, 0.0), 0.0);

        // NaN cell in base height must not receive soil or poison neighbors during avalanche relaxation.
        let mut base_bad = vec![0.0; 16 * 16];
        base_bad[8 * 16 + 8] = f64::NAN;
        let mut t_nan = DeformableTerrainRs::new(cfg, Some(&base_bad)).unwrap();
        t_nan.rim_grid_mut(0)[8 * 16 + 7] = 0.2;
        t_nan.relax_avalanche(4);
        assert!(t_nan.rim_grid(0)[8 * 16 + 8].is_finite() && t_nan.rim_grid(0)[8 * 16 + 8] == 0.0);
        assert!(t_nan.rim_grid(0)[8 * 16 + 7].is_finite() && t_nan.rim_grid(0)[8 * 16 + 7] < 0.2);

        // Ill-conditioned single-width curves must return Err rather than invalid n_exp/k_eq.
        let z_const = [0.01, 0.01 + 1e-10];
        let p_const = [1000.0, 2000.0];
        assert!(fit_terramech_from_mpm_curves(
            &TerramechFitInput {
                sinkage_curves: &[(0.05, &z_const, &p_const)],
                ..Default::default()
            },
            &TerramechMaterialCfg::dry_sand(),
        )
        .is_err());

        let z_inc = [0.01, 0.02, 0.03];
        let p_dec = [3000.0, 2000.0, 1000.0];
        assert!(fit_terramech_from_mpm_curves(
            &TerramechFitInput {
                sinkage_curves: &[(0.05, &z_inc, &p_dec)],
                ..Default::default()
            },
            &TerramechMaterialCfg::dry_sand(),
        )
        .is_err());
    }
}
