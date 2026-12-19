//! Geared BLDC Electro-Mechanical Actuator Model (`electro_mech`).
//!
//! Pure-Rust FP64 CPU/Rayon port of `flexgraph.actuators.electro_mech` modeling:
//! - **Battery & DC bus sag**: piecewise-linear LiPo open-circuit curve `V_oc(SoC)`,
//!   exact quadratic power-balance bus voltage `V_bus = 0.5 (V_oc + sqrt(V_oc^2 - 4 R_bat P_tot))`,
//!   and coulomb-counted state of charge (SoC).
//! - **FOC q-axis current loop**: exact analytical critically-damped 2nd-order closed-loop
//!   current dynamics (bandwidth `current_bw_hz`) subject to the back-EMF voltage envelope
//!   `I_q in clamp((±k_mod V_bus - K_e N omega_m) / R(T), -I_max derate(T), +I_max derate(T))`.
//! - **Gearbox**: ratio `N`, efficiency `eta`, stateful backlash dead-zone (`backlash_rad`) with
//!   free rotor flight and inelastic tooth engagement, and Stribeck + Coulomb + viscous friction.
//! - **Winding RC thermal ODE**: implicit unconditionally stable copper-loss thermal integration
//!   `C_th dT/dt = I^2 R(T) - (T - T_amb) / R_th` with `R(T) = R_0 (1 + alpha_Cu (T - 25))`
//!   and optional smooth cubic Hermite current derating between `t_warn` and `t_max`.

#![allow(clippy::needless_range_loop)]

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Default LiPo per-cell open-circuit voltage lookup table at SoC = 0.0, 0.1, ..., 1.0 (V).
pub const DEFAULT_LIPO_OCV: [f64; 11] = [
    3.27, 3.69, 3.71, 3.73, 3.77, 3.79, 3.82, 3.87, 3.95, 4.06, 4.20,
];

/// Piecewise-linear LiPo open-circuit voltage per cell (V) for `soc` in `[0, 1]`.
#[inline]
pub fn lipo_ocv_per_cell(soc: f64, table: &[f64]) -> f64 {
    if table.is_empty() {
        return 0.0;
    }
    if table.len() == 1 {
        return if table[0].is_finite() {
            table[0].max(0.0)
        } else {
            0.0
        };
    }
    let s = if soc.is_finite() {
        soc.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let k = table.len();
    let f = s * (k - 1) as f64;
    let i0 = (f.floor() as usize).min(k - 2);
    let w = f - i0 as f64;
    table[i0] * (1.0 - w) + table[i0 + 1] * w
}

/// Smooth Stribeck + Coulomb + viscous output-side gearbox friction torque (N*m).
///
/// `tau_f(w) = (tau_c + (tau_s - tau_c) * exp(-(w / v_s)^2)) * tanh(w / fric_eps) + b_v * w`
#[inline]
pub fn stribeck_friction(
    omega: f64,
    tau_c: f64,
    tau_s: f64,
    v_s: f64,
    b_v: f64,
    fric_eps: f64,
) -> f64 {
    if !omega.is_finite() {
        return 0.0;
    }
    let vs = v_s.abs().max(1e-9);
    let eps = fric_eps.abs().max(1e-9);
    let r = omega / vs;
    let mag = tau_c + (tau_s - tau_c) * (-r * r).exp();
    mag * (omega / eps).tanh() + b_v * omega
}

/// Smooth cubic Hermite thermal current derating factor in `[0, 1]` between `t_warn` and `t_max`.
#[inline]
pub fn thermal_derate(temp: f64, t_warn: f64, t_max: f64) -> f64 {
    if !temp.is_finite() {
        return 0.0;
    }
    if !t_warn.is_finite() || !t_max.is_finite() {
        return 1.0;
    }
    if t_max <= t_warn {
        return if temp >= t_max { 0.0 } else { 1.0 };
    }
    let s = ((temp - t_warn) / (t_max - t_warn)).clamp(0.0, 1.0);
    1.0 - s * s * (3.0 - 2.0 * s)
}

/// Physical parameters of a geared BLDC joint actuator matching `ActuatorElectroMechCfg`.
///
/// Defaults describe a quadruped-knee class 100 KV outrunner + 9:1 planetary gearbox on a 6S LiPo
/// (stall ~30.9 N*m, knee ~22 rad/s, no-load ~29 rad/s at the output shaft).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ElectroMechActuatorCfg {
    /// Joint-level proportional gain (N*m/rad).
    pub kp: f64,
    /// Joint-level derivative gain (N*m*s/rad).
    pub kd: f64,
    /// Motor torque constant (N*m/A).
    pub kt: f64,
    /// Motor back-EMF constant (V*s/rad).
    pub ke: f64,
    /// Winding phase resistance at 25 degC (Ohm).
    pub r_phase_ohm: f64,
    /// Copper temperature coefficient of resistance (1/degC).
    pub alpha_cu: f64,
    /// Peak continuous/phase current limit before thermal derating (A).
    pub i_max_a: f64,
    /// Closed-loop q-axis current controller bandwidth (Hz).
    pub current_bw_hz: f64,
    /// Inverter modulation index ceiling (`V_max = k_mod * V_bus`).
    pub k_mod: f64,
    /// Rotor moment of inertia about the motor axis (kg*m^2).
    pub j_rotor: f64,
    /// Gearbox reduction ratio `N = omega_motor / omega_out`.
    pub gear_ratio: f64,
    /// Gearbox mechanical efficiency `eta in (0, 1]`.
    pub efficiency: f64,
    /// Total gearbox angular backlash deadband at output shaft (rad).
    pub backlash_rad: f64,
    /// Coulomb kinetic friction torque at output shaft (N*m).
    pub tau_coulomb: f64,
    /// Static breakaway friction torque at output shaft (N*m).
    pub tau_static: f64,
    /// Stribeck characteristic velocity at output shaft (rad/s).
    pub stribeck_vel: f64,
    /// Viscous damping coefficient at output shaft (N*m*s/rad).
    pub viscous: f64,
    /// Smooth `tanh` sign-transition velocity width (rad/s).
    pub fric_eps: f64,
    /// Winding lumped thermal capacitance (J/degC).
    pub c_th: f64,
    /// Winding-to-ambient thermal resistance (degC/W).
    pub r_th: f64,
    /// Ambient temperature (degC).
    pub t_amb: f64,
    /// Temperature threshold where smooth current derating begins (degC).
    pub t_warn: f64,
    /// Temperature ceiling where current derating reaches zero (degC).
    pub t_max: f64,
    /// Enable automatic smooth current derating between `t_warn` and `t_max`.
    pub thermal_derating: bool,
    /// Number of LiPo cells in series.
    pub n_series: usize,
    /// Battery pack nominal capacity (Ah).
    pub capacity_ah: f64,
    /// Battery pack internal resistance (Ohm).
    pub r_bat_ohm: f64,
    /// Inverter electrical efficiency `(0, 1]`.
    pub eta_inverter: f64,
    /// Constant quiescent electronics power draw (W).
    pub p_quiescent_w: f64,
    /// Initial battery state of charge in `[0, 1]`.
    pub soc0: f64,
    /// Per-cell open-circuit voltage lookup table spanning SoC = `[0, 1]` uniformly.
    pub ocv_table: Vec<f64>,
    /// Internal substeps per `step()` call.
    pub n_substeps: usize,
}

impl Default for ElectroMechActuatorCfg {
    fn default() -> Self {
        Self {
            kp: 30.0,
            kd: 1.0,
            kt: 0.0955,
            ke: 0.0955,
            r_phase_ohm: 0.15,
            alpha_cu: 0.00393,
            i_max_a: 40.0,
            current_bw_hz: 1500.0,
            k_mod: 1.0,
            j_rotor: 6.0e-5,
            gear_ratio: 9.0,
            efficiency: 0.9,
            backlash_rad: 0.002,
            tau_coulomb: 0.30,
            tau_static: 0.45,
            stribeck_vel: 0.5,
            viscous: 0.02,
            fric_eps: 0.02,
            c_th: 30.0,
            r_th: 2.0,
            t_amb: 25.0,
            t_warn: 80.0,
            t_max: 120.0,
            thermal_derating: true,
            n_series: 6,
            capacity_ah: 5.0,
            r_bat_ohm: 0.06,
            eta_inverter: 0.97,
            p_quiescent_w: 2.0,
            soc0: 1.0,
            ocv_table: DEFAULT_LIPO_OCV.to_vec(),
            n_substeps: 4,
        }
    }
}

impl ElectroMechActuatorCfg {
    /// Reflected rotor inertia `N^2 * J_rotor` at the output shaft (kg*m^2).
    #[inline]
    pub fn armature(&self) -> f64 {
        (self.gear_ratio * self.gear_ratio * self.j_rotor).max(1e-9)
    }

    /// Half-width of the backlash deadband (rad).
    #[inline]
    pub fn half_backlash(&self) -> f64 {
        0.5 * self.backlash_rad.max(0.0)
    }

    /// Temperature-dependent copper phase resistance `R(T) = R_0 (1 + alpha_Cu (T - 25))` (Ohm).
    #[inline]
    pub fn winding_resistance(&self, temp: f64) -> f64 {
        let t = if temp.is_finite() { temp } else { self.t_amb };
        (self.r_phase_ohm * (1.0 + self.alpha_cu * (t - 25.0))).max(1e-9)
    }

    /// Nominal unloaded battery bus voltage at `soc0` (V).
    #[inline]
    pub fn nominal_v_bus(&self) -> f64 {
        self.n_series as f64 * lipo_ocv_per_cell(self.soc0, &self.ocv_table)
    }

    /// Analytic motoring-quadrant output torque envelope (N*m) at output speed `omega_out`.
    ///
    /// `tau_max = N * kt * eta * clip((k_mod * V_bus - ke * N * |omega_out|) / R(T), 0, I_max * derate(T))`
    #[inline]
    pub fn max_output_torque(&self, omega_out: f64, v_bus: f64, temp: f64) -> f64 {
        if !omega_out.is_finite() || !v_bus.is_finite() || !temp.is_finite() {
            return 0.0;
        }
        let rt = self.winding_resistance(temp);
        let der = if self.thermal_derating {
            thermal_derate(temp, self.t_warn, self.t_max)
        } else {
            1.0
        };
        let i_env = ((self.k_mod * v_bus - self.ke * self.gear_ratio * omega_out.abs()) / rt)
            .max(0.0)
            .min(self.i_max_a.max(0.0) * der);
        self.gear_ratio * self.kt * self.efficiency * i_env
    }

    /// Analytic stall output torque at zero speed (N*m).
    #[inline]
    pub fn stall_torque(&self, v_bus: f64, temp: f64) -> f64 {
        self.max_output_torque(0.0, v_bus, temp)
    }

    /// Analytic no-load output shaft speed `k_mod * V_bus / (ke * N)` (rad/s) where back-EMF
    /// cancels the maximum terminal voltage and motoring torque crosses zero.
    #[inline]
    pub fn no_load_speed(&self, v_bus: f64) -> f64 {
        if !v_bus.is_finite() {
            return 0.0;
        }
        let denom = (self.ke * self.gear_ratio).max(1e-12);
        ((self.k_mod * v_bus) / denom).max(0.0)
    }

    /// Return a sanitized copy with strictly positive denominators and safe bounds.
    pub fn sanitized(&self) -> Self {
        let mut c = self.clone();
        c.kp = if c.kp.is_finite() { c.kp } else { 0.0 };
        c.kd = if c.kd.is_finite() { c.kd } else { 0.0 };
        c.kt = if c.kt.is_finite() {
            c.kt.max(1e-9)
        } else {
            0.0955
        };
        c.ke = if c.ke.is_finite() {
            c.ke.max(0.0)
        } else {
            0.0955
        };
        c.r_phase_ohm = if c.r_phase_ohm.is_finite() {
            c.r_phase_ohm.max(1e-9)
        } else {
            0.15
        };
        c.alpha_cu = if c.alpha_cu.is_finite() {
            c.alpha_cu
        } else {
            0.0
        };
        c.i_max_a = if c.i_max_a.is_finite() {
            c.i_max_a.max(0.0)
        } else {
            0.0
        };
        c.current_bw_hz = if c.current_bw_hz.is_finite() {
            c.current_bw_hz.max(0.0)
        } else {
            1500.0
        };
        c.k_mod = if c.k_mod.is_finite() {
            c.k_mod.max(0.0)
        } else {
            1.0
        };
        c.j_rotor = if c.j_rotor.is_finite() {
            c.j_rotor.max(1e-12)
        } else {
            6.0e-5
        };
        c.gear_ratio = if c.gear_ratio.is_finite() {
            c.gear_ratio.max(1e-6)
        } else {
            1.0
        };
        c.efficiency = if c.efficiency.is_finite() {
            c.efficiency.clamp(1e-6, 1.0)
        } else {
            1.0
        };
        c.backlash_rad = if c.backlash_rad.is_finite() {
            c.backlash_rad.max(0.0)
        } else {
            0.0
        };
        c.tau_coulomb = if c.tau_coulomb.is_finite() {
            c.tau_coulomb.max(0.0)
        } else {
            0.0
        };
        c.tau_static = if c.tau_static.is_finite() {
            c.tau_static.max(0.0)
        } else {
            0.0
        };
        c.stribeck_vel = if c.stribeck_vel.is_finite() {
            c.stribeck_vel.max(1e-9)
        } else {
            0.5
        };
        c.viscous = if c.viscous.is_finite() {
            c.viscous.max(0.0)
        } else {
            0.0
        };
        c.fric_eps = if c.fric_eps.is_finite() {
            c.fric_eps.max(1e-9)
        } else {
            0.02
        };
        c.c_th = if c.c_th.is_finite() {
            c.c_th.max(1e-9)
        } else {
            30.0
        };
        c.r_th = if c.r_th.is_finite() {
            c.r_th.max(1e-9)
        } else {
            2.0
        };
        c.t_amb = if c.t_amb.is_finite() { c.t_amb } else { 25.0 };
        c.t_warn = if c.t_warn.is_finite() {
            c.t_warn
        } else {
            80.0
        };
        c.t_max = if c.t_max.is_finite() { c.t_max } else { 120.0 };
        c.capacity_ah = if c.capacity_ah.is_finite() {
            c.capacity_ah.max(1e-9)
        } else {
            5.0
        };
        c.r_bat_ohm = if c.r_bat_ohm.is_finite() {
            c.r_bat_ohm.max(0.0)
        } else {
            0.0
        };
        c.eta_inverter = if c.eta_inverter.is_finite() {
            c.eta_inverter.clamp(1e-6, 1.0)
        } else {
            1.0
        };
        c.p_quiescent_w = if c.p_quiescent_w.is_finite() {
            c.p_quiescent_w.max(0.0)
        } else {
            0.0
        };
        c.soc0 = if c.soc0.is_finite() {
            c.soc0.clamp(0.0, 1.0)
        } else {
            1.0
        };
        if c.ocv_table.is_empty() {
            c.ocv_table = DEFAULT_LIPO_OCV.to_vec();
        }
        c.n_substeps = c.n_substeps.max(1);
        c
    }
}

/// Persistent electrical, mechanical, thermal, and battery state for one actuator channel.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ElectroMechState {
    /// q-axis motor winding current (A).
    pub i_q: f64,
    /// Time derivative of q-axis current (A/s).
    pub di_q: f64,
    /// Motor-side velocity reflected to the output shaft (rad/s).
    pub omega_m: f64,
    /// Gearbox backlash dead-zone position in `[-half_backlash, +half_backlash]` (rad).
    pub gear_play: f64,
    /// Winding temperature (degC).
    pub temp: f64,
    /// Battery state of charge in `[0, 1]`.
    pub soc: f64,
    /// DC bus voltage after internal resistance sag (V).
    pub v_bus: f64,
    /// DC bus current draw (A).
    pub i_bus: f64,
}

impl Default for ElectroMechState {
    fn default() -> Self {
        Self::from_cfg(&ElectroMechActuatorCfg::default())
    }
}

impl ElectroMechState {
    /// Initialize state at rest with ambient winding temperature and unloaded battery bus voltage.
    pub fn from_cfg(cfg: &ElectroMechActuatorCfg) -> Self {
        let soc = if cfg.soc0.is_finite() {
            cfg.soc0.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let v_bus = cfg.n_series as f64 * lipo_ocv_per_cell(soc, &cfg.ocv_table);
        Self {
            i_q: 0.0,
            di_q: 0.0,
            omega_m: 0.0,
            gear_play: 0.0,
            temp: if cfg.t_amb.is_finite() {
                cfg.t_amb
            } else {
                25.0
            },
            soc,
            v_bus: v_bus.max(0.0),
            i_bus: 0.0,
        }
    }

    /// True if all state components are finite numbers.
    #[inline]
    pub fn is_finite(&self) -> bool {
        self.i_q.is_finite()
            && self.di_q.is_finite()
            && self.omega_m.is_finite()
            && self.gear_play.is_finite()
            && self.temp.is_finite()
            && self.soc.is_finite()
            && self.v_bus.is_finite()
            && self.i_bus.is_finite()
    }
}

/// Output torque and diagnostic telemetry returned by [`ElectroMechModel::step`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ElectroMechStepOut {
    /// Net output shaft torque averaged across internal substeps (N*m).
    pub tau_out: f64,
    /// Electromagnetic torque reflected to output `N * kt * eta * i_q` (N*m).
    pub tau_motor: f64,
    /// Final q-axis current after 2nd-order FOC loop dynamics (A).
    pub i_q: f64,
    /// Clamped q-axis current reference after voltage & thermal limits (A).
    pub i_ref: f64,
    /// Clamped motor terminal voltage `R(T) * i_ref + ke * N * omega_m` (V).
    pub v_cmd: f64,
    /// Rotor angular velocity `N * omega_m` (rad/s).
    pub omega_motor: f64,
    /// Final backlash play position (rad).
    pub gear_play: f64,
    /// Whether gearbox teeth are engaged on the final substep.
    pub engaged: bool,
    /// Winding temperature (degC).
    pub temp: f64,
    /// Temperature-dependent copper phase resistance `R(T)` (Ohm).
    pub r_winding: f64,
    /// Current thermal derating factor in `[0, 1]`.
    pub derate: f64,
    /// Electrical power drawn at the motor terminals `(R(T) * i_q + ke * omega_motor) * i_q` (W).
    pub p_elec: f64,
    /// DC bus voltage after battery internal resistance sag (V).
    pub v_bus: f64,
    /// DC bus current (A).
    pub i_bus: f64,
    /// Battery state of charge in `[0, 1]`.
    pub soc: f64,
}

/// Single- and batch-capable geared BLDC electro-mechanical actuator model (FP64).
#[derive(Clone, Debug)]
pub struct ElectroMechModel {
    cfg: ElectroMechActuatorCfg,
}

impl ElectroMechModel {
    /// Construct a new actuator model, sanitizing denominators and bounds.
    pub fn new(cfg: ElectroMechActuatorCfg) -> Self {
        Self {
            cfg: cfg.sanitized(),
        }
    }

    /// Borrow the sanitized actuator configuration.
    #[inline]
    pub fn cfg(&self) -> &ElectroMechActuatorCfg {
        &self.cfg
    }

    /// Reflected rotor inertia `N^2 * J_rotor` to add to joint armature (kg*m^2).
    #[inline]
    pub fn armature(&self) -> f64 {
        self.cfg.armature()
    }

    /// Create a freshly reset actuator state matching this configuration.
    #[inline]
    pub fn reset_state(&self) -> ElectroMechState {
        ElectroMechState::from_cfg(&self.cfg)
    }

    /// Evaluate smooth Stribeck + Coulomb + viscous friction at output velocity `omega` (rad/s).
    #[inline]
    pub fn stribeck(&self, omega: f64) -> f64 {
        let c = &self.cfg;
        stribeck_friction(
            omega,
            c.tau_coulomb,
            c.tau_static,
            c.stribeck_vel,
            c.viscous,
            c.fric_eps,
        )
    }

    /// Analytic motoring-quadrant output torque envelope (N*m).
    #[inline]
    pub fn max_output_torque(&self, omega_out: f64, v_bus: f64, temp: f64) -> f64 {
        self.cfg.max_output_torque(omega_out, v_bus, temp)
    }

    /// Build a safe zero-torque snapshot reflecting the current state.
    fn snapshot_zero(&self, state: &ElectroMechState) -> ElectroMechStepOut {
        let c = &self.cfg;
        let rt = c.winding_resistance(state.temp);
        let der = if c.thermal_derating {
            thermal_derate(state.temp, c.t_warn, c.t_max)
        } else {
            1.0
        };
        let omega_motor = c.gear_ratio * state.omega_m;
        ElectroMechStepOut {
            tau_out: 0.0,
            tau_motor: c.gear_ratio * c.kt * c.efficiency * state.i_q,
            i_q: state.i_q,
            i_ref: 0.0,
            v_cmd: c.ke * omega_motor,
            omega_motor,
            gear_play: state.gear_play,
            engaged: c.half_backlash() <= 0.0,
            temp: state.temp,
            r_winding: rt,
            derate: der,
            p_elec: 0.0,
            v_bus: state.v_bus,
            i_bus: state.i_bus,
            soc: state.soc,
        }
    }

    /// Battery-side power (W) for net motor electrical power `p_elec_sum`:
    /// positive discharge draws `p_elec_sum / eta_inverter`;
    /// negative regeneration returns `p_elec_sum * eta_inverter`.
    #[inline]
    fn battery_power_from_elec(&self, p_elec_sum: f64) -> f64 {
        let c = &self.cfg;
        let eta = if c.eta_inverter.is_finite() {
            c.eta_inverter.clamp(1e-6, 1.0)
        } else {
            1.0
        };
        let p_q = if c.p_quiescent_w.is_finite() {
            c.p_quiescent_w
        } else {
            0.0
        };
        let p_mot = if p_elec_sum >= 0.0 {
            p_elec_sum / eta
        } else {
            p_elec_sum * eta
        };
        p_mot + p_q
    }

    /// Maximum feasible net motor electrical power (W) at open-circuit voltage `voc`
    /// satisfying the battery Thevenin limit `P_bat <= V_oc^2 / (4 * R_bat)`.
    #[inline]
    fn max_feasible_motor_power(&self, soc: f64) -> f64 {
        let c = &self.cfg;
        if !(c.r_bat_ohm.is_finite() && c.r_bat_ohm > 0.0) {
            return f64::INFINITY;
        }
        let voc = c.n_series as f64 * lipo_ocv_per_cell(soc, &c.ocv_table);
        let p_bat_max = (voc * voc) / (4.0 * c.r_bat_ohm);
        let p_q = if c.p_quiescent_w.is_finite() {
            c.p_quiescent_w
        } else {
            0.0
        };
        let eta = if c.eta_inverter.is_finite() {
            c.eta_inverter.clamp(1e-6, 1.0)
        } else {
            1.0
        };
        ((p_bat_max - p_q) * eta).max(0.0)
    }

    /// Clamp phase current `ic` into the feasible quadratic band
    /// `rt * i^2 + back_emf * i <= p_elec_max`.
    #[inline]
    fn clamp_current_to_elec_power(ic: f64, rt: f64, back_emf: f64, p_elec_max: f64) -> f64 {
        if !p_elec_max.is_finite() || !(rt.is_finite() && rt > 0.0) {
            return ic;
        }
        let pe = (rt * ic + back_emf) * ic;
        if pe <= p_elec_max {
            return ic;
        }
        let disc = (back_emf * back_emf + 4.0 * rt * p_elec_max).max(0.0);
        let sqrt_d = disc.sqrt();
        let inv_2r = 0.5 / rt;
        let i_lo = (-back_emf - sqrt_d) * inv_2r;
        let i_hi = (-back_emf + sqrt_d) * inv_2r;
        ic.clamp(i_lo, i_hi)
    }

    /// Compute candidate post-current-loop electrical state before battery feasibility clamping.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn prepare_substep(
        &self,
        state: &ElectroMechState,
        i_cmd: f64,
        h: f64,
        ex: f64,
        wc: f64,
        v_bus_in: f64,
    ) -> (f64, f64, f64, f64, f64, f64, f64, f64) {
        let c = &self.cfg;
        let rt = c.winding_resistance(state.temp);
        let der = if c.thermal_derating {
            thermal_derate(state.temp, c.t_warn, c.t_max)
        } else {
            1.0
        };
        let wmot = c.gear_ratio * state.omega_m;
        let vmax = c.k_mod * v_bus_in.max(0.0);
        let imd = c.i_max_a * der;

        let i_hi = ((vmax - c.ke * wmot) / rt).clamp(-imd, imd);
        let i_lo = ((-vmax - c.ke * wmot) / rt).clamp(-imd, imd);
        let iref = i_cmd.max(i_lo).min(i_hi);

        // Exact critically-damped 2nd-order closed-loop q-axis current integration
        let x0 = state.i_q - iref;
        let v0 = state.di_q;
        let ic = iref + (x0 + (v0 + wc * x0) * h) * ex;
        let dic = (v0 - wc * (v0 + wc * x0) * h) * ex;
        let back_emf = c.ke * wmot;
        (ic, dic, iref, rt, der, back_emf, vmax, (rt * ic + back_emf) * ic)
    }

    /// Commit torque, gearbox backlash, thermal ODE, and output snapshot for a feasible `ic`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn commit_substep(
        &self,
        state: &mut ElectroMechState,
        ic: f64,
        dic: f64,
        iref: f64,
        rt: f64,
        der: f64,
        back_emf: f64,
        vmax: f64,
        qd: f64,
        h: f64,
        kl: f64,
        j_out: f64,
        hb: f64,
        v_bus_in: f64,
    ) -> (f64, f64, ElectroMechStepOut) {
        let c = &self.cfg;
        let ng = c.gear_ratio;
        let eta = c.efficiency;
        let kt = c.kt;

        let v_cmd = (rt * ic + back_emf).clamp(-vmax, vmax);
        let taum = ng * kt * eta * ic;
        let tnet = taum - self.stribeck(state.omega_m);
        const ENG_TOL: f64 = 1e-7;
        let eng = (hb <= 0.0)
            || (state.gear_play >= hb - ENG_TOL && tnet >= 0.0)
            || (state.gear_play <= -hb + ENG_TOL && tnet <= 0.0);

        let (tsub, wm_new, pp_new) = if eng {
            let te = taum - self.stribeck(qd);
            (te, qd, state.gear_play.clamp(-hb, hb))
        } else {
            let denom = 1.0 + h * kl / j_out;
            let wf = (state.omega_m + h * (tnet + kl * state.omega_m) / j_out) / denom;
            let pf = state.gear_play + h * (wf - qd);
            if pf > hb {
                (0.0, qd, hb)
            } else if pf < -hb {
                (0.0, qd, -hb)
            } else {
                (0.0, wf, pf)
            }
        };

        let pe = (rt * ic + back_emf) * ic;
        let i2 = ic * ic;
        let r0 = c.r_phase_ohm;
        let al = c.alpha_cu;
        let den = (c.c_th / h - i2 * r0 * al + 1.0 / c.r_th).max(0.05 * c.c_th / h);
        let temp_new =
            (c.c_th * state.temp / h + i2 * r0 * (1.0 - 25.0 * al) + c.t_amb / c.r_th) / den;

        state.i_q = ic;
        state.di_q = dic;
        state.omega_m = wm_new;
        state.gear_play = pp_new;
        state.temp = temp_new;

        let out = ElectroMechStepOut {
            tau_out: tsub,
            tau_motor: taum,
            i_q: ic,
            i_ref: iref,
            v_cmd,
            omega_motor: ng * wm_new,
            gear_play: pp_new,
            engaged: eng,
            temp: temp_new,
            r_winding: rt,
            derate: der,
            p_elec: pe,
            v_bus: v_bus_in,
            i_bus: state.i_bus,
            soc: state.soc,
        };
        (tsub, pe, out)
    }

    /// Update battery bus voltage, bus current, and coulomb-counted SoC over substep `h`.
    #[inline]
    fn update_battery(&self, soc: f64, p_elec_sum: f64, h: f64) -> (f64, f64, f64) {
        let c = &self.cfg;
        let ptot_raw = self.battery_power_from_elec(p_elec_sum);
        let voc = c.n_series as f64 * lipo_ocv_per_cell(soc, &c.ocv_table);
        let ptot = if c.r_bat_ohm.is_finite() && c.r_bat_ohm > 0.0 {
            let p_max = (voc * voc) / (4.0 * c.r_bat_ohm);
            ptot_raw.min(p_max)
        } else {
            ptot_raw
        };
        let disc = (voc * voc - 4.0 * c.r_bat_ohm * ptot).max(0.0);
        let vb = (0.5 * (voc + disc.sqrt())).max(1e-6);
        let ib = ptot / vb;
        let soc_new = (soc - ib * h / (3600.0 * c.capacity_ah)).clamp(0.0, 1.0);
        (vb, ib, soc_new)
    }

    /// Advance a single actuator channel over `dt` (joint position `q` and velocity `qd` held).
    ///
    /// Guards against `dt <= 0` and non-finite inputs/states by returning zero output torque
    /// without corrupting a valid state.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &self,
        state: &mut ElectroMechState,
        q: f64,
        qd: f64,
        q_des: f64,
        qd_des: f64,
        tau_ff: f64,
        dt: f64,
    ) -> ElectroMechStepOut {
        if !state.is_finite() {
            *state = self.reset_state();
        }
        if !dt.is_finite()
            || dt <= 0.0
            || !q.is_finite()
            || !qd.is_finite()
            || !q_des.is_finite()
            || !qd_des.is_finite()
            || !tau_ff.is_finite()
        {
            return self.snapshot_zero(state);
        }

        let c = &self.cfg;
        let n_sub = c.n_substeps.max(1);
        let h = dt / n_sub as f64;
        let inv_sub = 1.0 / n_sub as f64;
        let tau_cmd = c.kp * (q_des - q) + c.kd * (qd_des - qd) + tau_ff;
        let i_cmd = tau_cmd / (c.gear_ratio * c.kt * c.efficiency).max(1e-12);
        let hb = c.half_backlash();
        let wc = 2.0 * PI * c.current_bw_hz;
        let ex = (-wc * h).exp();
        let kl = c.tau_static / c.fric_eps + c.viscous;
        let j_out = c.armature();

        let mut vb = state.v_bus;
        let mut sc = state.soc;
        let mut ib = state.i_bus;
        let mut tau_acc = 0.0;
        let mut last = self.snapshot_zero(state);

        for _ in 0..n_sub {
            let p_elec_max = self.max_feasible_motor_power(sc);
            let (mut ic, mut dic, mut iref, rt, der, back_emf, vmax, _pe_raw) =
                self.prepare_substep(state, i_cmd, h, ex, wc, vb);
            let ic_feas = Self::clamp_current_to_elec_power(ic, rt, back_emf, p_elec_max);
            if ic_feas != ic {
                ic = ic_feas;
                dic = 0.0;
                iref = Self::clamp_current_to_elec_power(iref, rt, back_emf, p_elec_max);
            }
            let (tsub, pe, sub_out) = self.commit_substep(
                state, ic, dic, iref, rt, der, back_emf, vmax, qd, h, kl, j_out, hb, vb,
            );
            let (vb_n, ib_n, sc_n) = self.update_battery(sc, pe, h);
            vb = vb_n;
            ib = ib_n;
            sc = sc_n;
            tau_acc += tsub * inv_sub;
            last = sub_out;
        }

        state.v_bus = vb;
        state.i_bus = ib;
        state.soc = sc;

        last.tau_out = tau_acc;
        last.v_bus = vb;
        last.i_bus = ib;
        last.soc = sc;
        last
    }

    /// Advance a batch of independent actuator channels in parallel using Rayon,
    /// returning an explicit error if any input slice length differs from `states.len()`.
    #[allow(clippy::too_many_arguments)]
    pub fn try_step_batch(
        &self,
        states: &mut [ElectroMechState],
        q: &[f64],
        qd: &[f64],
        q_des: &[f64],
        qd_des: Option<&[f64]>,
        tau_ff: Option<&[f64]>,
        dt: f64,
    ) -> Result<Vec<ElectroMechStepOut>, String> {
        let n = states.len();
        if q.len() != n {
            return Err(format!("q length {} != states length {n}", q.len()));
        }
        if qd.len() != n {
            return Err(format!("qd length {} != states length {n}", qd.len()));
        }
        if q_des.len() != n {
            return Err(format!("q_des length {} != states length {n}", q_des.len()));
        }
        if let Some(s) = qd_des {
            if s.len() != n {
                return Err(format!("qd_des length {} != states length {n}", s.len()));
            }
        }
        if let Some(s) = tau_ff {
            if s.len() != n {
                return Err(format!("tau_ff length {} != states length {n}", s.len()));
            }
        }

        Ok(states
            .par_iter_mut()
            .enumerate()
            .map(|(i, st)| {
                let qdd_i = qd_des.map_or(0.0, |s| s[i]);
                let ff_i = tau_ff.map_or(0.0, |s| s[i]);
                self.step(st, q[i], qd[i], q_des[i], qdd_i, ff_i, dt)
            })
            .collect())
    }

    /// Advance a batch of independent actuator channels in parallel using Rayon.
    ///
    /// Execution is deterministic and matches serial [`Self::step`] bit-for-bit.
    #[allow(clippy::too_many_arguments)]
    pub fn step_batch(
        &self,
        states: &mut [ElectroMechState],
        q: &[f64],
        qd: &[f64],
        q_des: &[f64],
        qd_des: Option<&[f64]>,
        tau_ff: Option<&[f64]>,
        dt: f64,
    ) -> Vec<ElectroMechStepOut> {
        self.try_step_batch(states, q, qd, q_des, qd_des, tau_ff, dt)
            .unwrap_or_else(|e| panic!("{e}"))
    }

    /// Advance a bank of actuators sharing a single robot battery bus over `dt`,
    /// matching `BrushlessActuatorModel.step` power-sum bus sag coupling.
    #[allow(clippy::too_many_arguments)]
    pub fn step_shared_bus(
        &self,
        states: &mut [ElectroMechState],
        q: &[f64],
        qd: &[f64],
        q_des: &[f64],
        qd_des: Option<&[f64]>,
        tau_ff: Option<&[f64]>,
        dt: f64,
    ) -> Vec<ElectroMechStepOut> {
        let n = states.len();
        assert_eq!(q.len(), n, "q length {} != states length {n}", q.len());
        assert_eq!(qd.len(), n, "qd length {} != states length {n}", qd.len());
        assert_eq!(
            q_des.len(),
            n,
            "q_des length {} != states length {n}",
            q_des.len()
        );
        if let Some(s) = qd_des {
            assert_eq!(s.len(), n, "qd_des length {} != states length {n}", s.len());
        }
        if let Some(s) = tau_ff {
            assert_eq!(s.len(), n, "tau_ff length {} != states length {n}", s.len());
        }
        if n == 0 {
            return Vec::new();
        }
        for st in states.iter_mut() {
            if !st.is_finite() {
                *st = self.reset_state();
            }
        }
        if !dt.is_finite() || dt <= 0.0 {
            return states.iter().map(|st| self.snapshot_zero(st)).collect();
        }

        let c = &self.cfg;
        let n_sub = c.n_substeps.max(1);
        let h = dt / n_sub as f64;
        let inv_sub = 1.0 / n_sub as f64;
        let denom_i = (c.gear_ratio * c.kt * c.efficiency).max(1e-12);
        let hb = c.half_backlash();
        let wc = 2.0 * PI * c.current_bw_hz;
        let ex = (-wc * h).exp();
        let kl = c.tau_static / c.fric_eps + c.viscous;
        let j_out = c.armature();

        let mut i_cmds = vec![0.0; n];
        let mut valid = vec![false; n];
        let mut tau_acc = vec![0.0; n];
        let mut outs: Vec<ElectroMechStepOut> =
            states.iter().map(|st| self.snapshot_zero(st)).collect();

        for i in 0..n {
            let qdd_i = qd_des.map_or(0.0, |s| s[i]);
            let ff_i = tau_ff.map_or(0.0, |s| s[i]);
            if q[i].is_finite()
                && qd[i].is_finite()
                && q_des[i].is_finite()
                && qdd_i.is_finite()
                && ff_i.is_finite()
            {
                let tau_cmd = c.kp * (q_des[i] - q[i]) + c.kd * (qdd_i - qd[i]) + ff_i;
                i_cmds[i] = tau_cmd / denom_i;
                valid[i] = true;
            }
        }

        let mut vb = states[0].v_bus;
        let mut sc = states[0].soc;
        let mut ib = states[0].i_bus;

        let mut cands = vec![(0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64); n];
        for _ in 0..n_sub {
            let p_elec_max = self.max_feasible_motor_power(sc);
            let mut p_pos = 0.0_f64;
            let mut p_neg = 0.0_f64;
            for i in 0..n {
                if !valid[i] {
                    continue;
                }
                let cand = self.prepare_substep(&states[i], i_cmds[i], h, ex, wc, vb);
                if cand.7 > 0.0 {
                    p_pos += cand.7;
                } else {
                    p_neg += cand.7;
                }
                cands[i] = cand;
            }
            let pos_scale = if p_elec_max.is_finite() && p_pos + p_neg > p_elec_max && p_pos > 0.0 {
                ((p_elec_max - p_neg).max(0.0) / p_pos).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let mut psum = 0.0;
            for i in 0..n {
                if !valid[i] {
                    continue;
                }
                let (mut ic, mut dic, mut iref, rt, der, back_emf, vmax, pe_raw) = cands[i];
                if pos_scale < 1.0 && pe_raw > 0.0 {
                    let budget = pe_raw * pos_scale;
                    let ic_feas = Self::clamp_current_to_elec_power(ic, rt, back_emf, budget);
                    if ic_feas != ic {
                        ic = ic_feas;
                        dic = 0.0;
                        iref = Self::clamp_current_to_elec_power(iref, rt, back_emf, budget);
                    }
                }
                let (tsub, pe, sub_out) = self.commit_substep(
                    &mut states[i],
                    ic,
                    dic,
                    iref,
                    rt,
                    der,
                    back_emf,
                    vmax,
                    qd[i],
                    h,
                    kl,
                    j_out,
                    hb,
                    vb,
                );
                tau_acc[i] += tsub * inv_sub;
                psum += pe;
                outs[i] = sub_out;
            }
            let (vb_n, ib_n, sc_n) = self.update_battery(sc, psum, h);
            vb = vb_n;
            ib = ib_n;
            sc = sc_n;
        }

        for i in 0..n {
            states[i].v_bus = vb;
            states[i].i_bus = ib;
            states[i].soc = sc;
            outs[i].tau_out = tau_acc[i];
            outs[i].v_bus = vb;
            outs[i].i_bus = ib;
            outs[i].soc = sc;
        }
        outs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lossless_no_backlash_cfg() -> ElectroMechActuatorCfg {
        ElectroMechActuatorCfg {
            backlash_rad: 0.0,
            tau_coulomb: 0.0,
            tau_static: 0.0,
            viscous: 0.0,
            r_bat_ohm: 0.0,
            capacity_ah: 1.0e9,
            alpha_cu: 0.0,
            thermal_derating: false,
            n_substeps: 8,
            ..ElectroMechActuatorCfg::default()
        }
    }

    #[test]
    fn test_stall_torque_matches_analytic_envelope() {
        let cfg = lossless_no_backlash_cfg();
        let model = ElectroMechModel::new(cfg.clone());
        let mut st = model.reset_state();
        let v_bus = cfg.nominal_v_bus();
        let expected_stall = cfg.stall_torque(v_bus, cfg.t_amb);

        // Command huge torque at zero speed so current saturates at i_max_a (40 A * 9 * 0.0955 * 0.9)
        let mut out = ElectroMechStepOut::default();
        for _ in 0..10 {
            out = model.step(&mut st, 0.0, 0.0, 100.0, 0.0, 0.0, 0.002);
        }
        assert!(out.engaged);
        assert!(
            (out.tau_out - expected_stall).abs() < 1e-6,
            "stall mismatch: got {}, expected {}",
            out.tau_out,
            expected_stall
        );
        assert!((out.i_q - cfg.i_max_a).abs() < 1e-6);

        // Higher resistance regime where voltage limit binds before i_max_a
        let mut cfg_v = lossless_no_backlash_cfg();
        cfg_v.r_phase_ohm = 1.5;
        let model_v = ElectroMechModel::new(cfg_v.clone());
        let mut st_v = model_v.reset_state();
        let expected_v_stall = cfg_v.stall_torque(cfg_v.nominal_v_bus(), cfg_v.t_amb);
        assert!(expected_v_stall < cfg_v.gear_ratio * cfg_v.kt * cfg_v.efficiency * cfg_v.i_max_a);
        let mut out_v = ElectroMechStepOut::default();
        for _ in 0..10 {
            out_v = model_v.step(&mut st_v, 0.0, 0.0, 100.0, 0.0, 0.0, 0.002);
        }
        assert!(
            (out_v.tau_out - expected_v_stall).abs() < 1e-6,
            "voltage-limited stall mismatch: got {}, expected {}",
            out_v.tau_out,
            expected_v_stall
        );
    }

    #[test]
    fn test_no_load_speed_and_back_emf_zero_torque_crossover() {
        let cfg = lossless_no_backlash_cfg();
        let model = ElectroMechModel::new(cfg.clone());
        let v_bus = cfg.nominal_v_bus();
        let w_nl = cfg.no_load_speed(v_bus);
        assert!((w_nl - v_bus / (cfg.ke * cfg.gear_ratio)).abs() < 1e-12);

        // At w_nl, max motoring torque must hit exactly zero
        assert!(model.max_output_torque(w_nl, v_bus, cfg.t_amb).abs() < 1e-12);

        // Just below w_nl -> strictly positive motoring torque; just above -> negative (regen braking)
        let mut st_lo = model.reset_state();
        st_lo.omega_m = w_nl * 0.99;
        let mut out_lo = ElectroMechStepOut::default();
        for _ in 0..10 {
            out_lo = model.step(&mut st_lo, 0.0, w_nl * 0.99, 100.0, 0.0, 0.0, 0.002);
        }
        assert!(out_lo.tau_out > 0.0, "expected positive motoring torque below w_nl");

        let mut st_at = model.reset_state();
        st_at.omega_m = w_nl;
        let mut out_at = ElectroMechStepOut::default();
        for _ in 0..10 {
            out_at = model.step(&mut st_at, 0.0, w_nl, 100.0, 0.0, 0.0, 0.002);
        }
        assert!(
            out_at.tau_out.abs() < 1e-6,
            "expected ~0 torque at no-load crossover, got {}",
            out_at.tau_out
        );

        let mut st_hi = model.reset_state();
        st_hi.omega_m = w_nl * 1.05;
        let mut out_hi = ElectroMechStepOut::default();
        for _ in 0..10 {
            out_hi = model.step(&mut st_hi, 0.0, w_nl * 1.05, 100.0, 0.0, 0.0, 0.002);
        }
        assert!(
            out_hi.tau_out < 0.0,
            "expected regenerative braking torque above w_nl, got {}",
            out_hi.tau_out
        );
    }

    #[test]
    fn test_thermal_heating_cooling_steady_state_and_derating() {
        let mut cfg = lossless_no_backlash_cfg();
        cfg.i_max_a = 10.0;
        cfg.r_phase_ohm = 0.2;
        cfg.c_th = 2.0; // fast thermal time constant tau = 4 s
        cfg.r_th = 2.0;
        cfg.t_amb = 25.0;
        cfg.alpha_cu = 0.00393;
        cfg.thermal_derating = false;
        let model = ElectroMechModel::new(cfg.clone());
        let mut st = model.reset_state();

        // Heating to exact analytical steady-state: I^2 R0 (1 + alpha (T - 25)) = (T - T_amb) / R_th
        let i2 = cfg.i_max_a * cfg.i_max_a;
        let t_ss = (i2 * cfg.r_phase_ohm * (1.0 - 25.0 * cfg.alpha_cu) + cfg.t_amb / cfg.r_th)
            / (1.0 / cfg.r_th - i2 * cfg.r_phase_ohm * cfg.alpha_cu);
        for _ in 0..2000 {
            model.step(&mut st, 0.0, 0.0, 100.0, 0.0, 0.0, 0.05);
        }
        assert!(
            (st.temp - t_ss).abs() < 1e-3,
            "heating steady-state mismatch: got {}, expected {}",
            st.temp,
            t_ss
        );

        // Cooling back to ambient under zero command
        for _ in 0..2000 {
            model.step(&mut st, 0.0, 0.0, 0.0, 0.0, 0.0, 0.05);
        }
        assert!(
            (st.temp - cfg.t_amb).abs() < 1e-3,
            "cooling steady-state mismatch: got {}, expected {}",
            st.temp,
            cfg.t_amb
        );

        // Thermal derating smoothly reduces current limit between t_warn and t_max
        let mut cfg_d = cfg;
        cfg_d.thermal_derating = true;
        cfg_d.t_warn = 60.0;
        cfg_d.t_max = 100.0;
        assert!((thermal_derate(50.0, 60.0, 100.0) - 1.0).abs() < 1e-12);
        assert!((thermal_derate(80.0, 60.0, 100.0) - 0.5).abs() < 1e-12);
        assert!(thermal_derate(110.0, 60.0, 100.0).abs() < 1e-12);
        let model_d = ElectroMechModel::new(cfg_d);
        assert!(
            model_d.max_output_torque(0.0, 25.0, 80.0)
                < model_d.max_output_torque(0.0, 25.0, 25.0)
        );
    }

    #[test]
    fn test_backlash_deadzone_free_flight_then_engage() {
        let mut cfg = lossless_no_backlash_cfg();
        cfg.backlash_rad = 0.04; // half-backlash = 0.02 rad
        cfg.j_rotor = 1.0e-3; // large rotor inertia so crossing takes multiple substeps
        cfg.n_substeps = 1;
        let model = ElectroMechModel::new(cfg.clone());
        let mut st = model.reset_state();

        // First step from center play = 0 with positive torque must remain disengaged (zero output torque)
        let out0 = model.step(&mut st, 0.0, 0.0, 0.5, 0.0, 0.0, 0.001);
        assert!(!out0.engaged, "expected initial free flight inside backlash");
        assert_eq!(out0.tau_out, 0.0);
        assert!(st.gear_play > 0.0 && st.gear_play < cfg.half_backlash());

        // Subsequent steps drive rotor into +half_backlash tooth and engage solidly
        let mut engaged_seen = false;
        let mut out_last = out0;
        for _ in 0..40 {
            out_last = model.step(&mut st, 0.0, 0.0, 0.5, 0.0, 0.0, 0.002);
            if out_last.engaged {
                engaged_seen = true;
                break;
            }
        }
        assert!(engaged_seen, "expected gearbox tooth engagement after crossing deadzone");
        assert!(out_last.tau_out > 0.0);
        assert!((st.gear_play - cfg.half_backlash()).abs() < 1e-12);
    }

    #[test]
    fn test_rayon_batch_determinism_and_shared_bus() {
        let cfg = ElectroMechActuatorCfg::default();
        let model = ElectroMechModel::new(cfg.clone());
        let n = 32;
        let q: Vec<f64> = (0..n).map(|i| -0.5 + 0.03 * i as f64).collect();
        let qd: Vec<f64> = (0..n).map(|i| -2.0 + 0.12 * i as f64).collect();
        let q_des: Vec<f64> = (0..n).map(|i| 0.4 * ((i as f64) * 0.3).sin()).collect();
        let qd_des: Vec<f64> = (0..n).map(|i| 0.5 * ((i as f64) * 0.2).cos()).collect();
        let tau_ff: Vec<f64> = (0..n).map(|i| (i as f64 - 16.0) * 0.1).collect();

        let mut st_serial: Vec<_> = (0..n).map(|_| model.reset_state()).collect();
        let mut st_batch = st_serial.clone();
        let mut out_serial = Vec::with_capacity(n);
        for i in 0..n {
            out_serial.push(model.step(
                &mut st_serial[i],
                q[i],
                qd[i],
                q_des[i],
                qd_des[i],
                tau_ff[i],
                0.002,
            ));
        }
        let out_batch = model.step_batch(
            &mut st_batch,
            &q,
            &qd,
            &q_des,
            Some(&qd_des),
            Some(&tau_ff),
            0.002,
        );
        for i in 0..n {
            assert_eq!(out_batch[i].tau_out.to_bits(), out_serial[i].tau_out.to_bits());
            assert_eq!(st_batch[i].temp.to_bits(), st_serial[i].temp.to_bits());
            assert_eq!(st_batch[i].i_q.to_bits(), st_serial[i].i_q.to_bits());
            assert_eq!(st_batch[i].soc.to_bits(), st_serial[i].soc.to_bits());
        }

        // Shared battery bus experiences strictly larger voltage sag than single motor under load
        let mut st_shared: Vec<_> = (0..n).map(|_| model.reset_state()).collect();
        let out_shared = model.step_shared_bus(
            &mut st_shared,
            &q,
            &qd,
            &q_des,
            Some(&qd_des),
            Some(&tau_ff),
            0.002,
        );
        let v_oc = cfg.nominal_v_bus();
        assert!(out_shared[0].v_bus < v_oc);
        assert!(out_shared[0].soc < cfg.soc0);
    }

    #[test]
    fn test_dt_zero_and_nan_guards_and_serde_default() {
        let model = ElectroMechModel::new(ElectroMechActuatorCfg::default());
        let mut st = model.reset_state();
        let st_orig = st;

        let out_zero = model.step(&mut st, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0);
        assert_eq!(out_zero.tau_out, 0.0);
        assert_eq!(st, st_orig);

        let out_neg = model.step(&mut st, 0.0, 0.0, 1.0, 0.0, 0.0, -0.01);
        assert_eq!(out_neg.tau_out, 0.0);
        assert_eq!(st, st_orig);

        let out_nan = model.step(&mut st, f64::NAN, 0.0, 1.0, 0.0, 0.0, 0.002);
        assert_eq!(out_nan.tau_out, 0.0);
        assert!(st.is_finite());

        // Poisoned state resets cleanly instead of propagating NaN
        st.temp = f64::NAN;
        let out_recover = model.step(&mut st, 0.0, 0.0, 0.2, 0.0, 0.0, 0.002);
        assert!(st.is_finite() && out_recover.tau_out.is_finite());

        // Serde default deserialization from empty JSON object
        let parsed: ElectroMechActuatorCfg = serde_json::from_str("{}").unwrap();
        assert_eq!(parsed, ElectroMechActuatorCfg::default());
    }

    #[test]
    fn test_battery_regen_efficiency_and_power_feasibility_clamp() {
        let cfg = ElectroMechActuatorCfg {
            n_series: 6,
            r_bat_ohm: 0.0,
            eta_inverter: 0.90,
            p_quiescent_w: 0.0,
            capacity_ah: 10.0,
            soc0: 0.5,
            ..lossless_no_backlash_cfg()
        };
        let model = ElectroMechModel::new(cfg.clone());
        let voc = cfg.nominal_v_bus();

        // Regeneration: -100 W motor power at 90% inverter efficiency delivers -90 W to battery
        // (never -111.11 W from dividing by eta_inverter).
        let (vb_r, ib_r, sc_r) = model.update_battery(0.5, -100.0, 1.0);
        assert!((vb_r - voc).abs() < 1e-12);
        assert!((ib_r * vb_r - (-90.0)).abs() < 1e-12);
        assert!(sc_r > 0.5);

        // Positive discharge: +100 W motor power draws +111.111... W from battery.
        let (vb_d, ib_d, sc_d) = model.update_battery(0.5, 100.0, 1.0);
        assert!((vb_d - voc).abs() < 1e-12);
        assert!((ib_d * vb_d - (100.0 / 0.90)).abs() < 1e-9);
        assert!(sc_d < 0.5);

        // Extreme internal resistance: motor current/power clamped so V_bus == V_oc - I_bus * R_bat
        // and P_bat <= V_oc^2 / (4 * R_bat) strictly (both single and shared-bus paths).
        let cfg_hi_r = ElectroMechActuatorCfg {
            r_bat_ohm: 2.0,
            i_max_a: 200.0,
            eta_inverter: 0.90,
            p_quiescent_w: 0.0,
            n_substeps: 4,
            ..lossless_no_backlash_cfg()
        };
        let model_r = ElectroMechModel::new(cfg_hi_r.clone());
        let mut st_r = model_r.reset_state();
        let voc_r = cfg_hi_r.n_series as f64 * lipo_ocv_per_cell(st_r.soc, &cfg_hi_r.ocv_table);
        let p_max = (voc_r * voc_r) / (4.0 * cfg_hi_r.r_bat_ohm);
        let out_r = model_r.step(&mut st_r, 0.0, 0.0, 100.0, 0.0, 0.0, 0.002);
        let p_bat = out_r.v_bus * out_r.i_bus;
        assert!(p_bat <= p_max + 1e-9, "p_bat {p_bat} exceeded V_oc^2/(4R) = {p_max}");
        let voc_post = cfg_hi_r.n_series as f64 * lipo_ocv_per_cell(st_r.soc, &cfg_hi_r.ocv_table);
        assert!(
            (out_r.v_bus - (voc_post - out_r.i_bus * cfg_hi_r.r_bat_ohm)).abs() < 1e-2,
            "Thevenin relation violated: vb={}, voc-i*R={}",
            out_r.v_bus,
            voc_post - out_r.i_bus * cfg_hi_r.r_bat_ohm
        );
        // Check exact pre-update Thevenin identity on a single substep
        let mut cfg_1 = cfg_hi_r;
        cfg_1.n_substeps = 1;
        cfg_1.capacity_ah = 1.0e9;
        let model_1 = ElectroMechModel::new(cfg_1.clone());
        let mut st_1 = model_1.reset_state();
        let voc_1 = cfg_1.n_series as f64 * lipo_ocv_per_cell(st_1.soc, &cfg_1.ocv_table);
        let out_1 = model_1.step(&mut st_1, 0.0, 0.0, 100.0, 0.0, 0.0, 0.002);
        assert!((out_1.v_bus - (voc_1 - out_1.i_bus * cfg_1.r_bat_ohm)).abs() < 1e-9);

        // Shared bus also satisfies Thevenin feasibility across multiple motors.
        let mut st_sh = vec![model_1.reset_state(), model_1.reset_state()];
        let out_sh = model_1.step_shared_bus(
            &mut st_sh,
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[100.0, 100.0],
            None,
            None,
            0.002,
        );
        assert!((out_sh[0].v_bus - (voc_1 - out_sh[0].i_bus * cfg_1.r_bat_ohm)).abs() < 1e-9);
        assert!(out_sh[0].v_bus * out_sh[0].i_bus <= (voc_1 * voc_1) / (4.0 * cfg_1.r_bat_ohm) + 1e-9);

        // try_step_batch returns clean Err on mismatched array lengths.
        assert!(model_1
            .try_step_batch(&mut st_sh, &[0.0], &[0.0, 0.0], &[0.0, 0.0], None, None, 0.002)
            .is_err());
        assert!(model_1
            .try_step_batch(&mut st_sh, &[0.0, 0.0], &[0.0], &[0.0, 0.0], None, None, 0.002)
            .is_err());
        assert!(model_1
            .try_step_batch(&mut st_sh, &[0.0, 0.0], &[0.0, 0.0], &[0.0], None, None, 0.002)
            .is_err());
        assert!(model_1
            .try_step_batch(&mut st_sh, &[0.0, 0.0], &[0.0, 0.0], &[0.0, 0.0], None, Some(&[1.0]), 0.002)
            .is_err());
    }
}
