//! MuJoCo 4.1-compatible Hill-type Muscle Actuator Model (`muscle`).
//!
//! Implements the exact piecewise-quadratic active force-length curve `FL(L)`,
//! hyperbolic/quadratic concentric-eccentric force-velocity curve `FV(V)`,
//! passive elastic force-length curve `FP(L)`, asymmetric smooth first-order
//! activation dynamics ODE, and two-stage midpoint exponential Euler stepping
//! matching `flexgraph.actuators.muscle` to `< 1e-12` FP64 precision.
//!
//! # Equations
//! - Reference optimal length:
//!   `L0 = (lr1 - lr0) / max(range_max - range_min, 1e-6)` (clamped to `>= 1e-6`)
//! - Normalized length & velocity:
//!   `L = range_min + (length - lr0) / L0`, `V = vel / (L0 * max(vmax, 1e-6))`
//! - Peak isometric force:
//!   `F0 = force` if `force > 0`, else `scale / max(acc0, 1e-6)`
//! - Active gain & passive bias:
//!   `gain = -F0 * FL(L) * FV(V)`, `bias = -F0 * FP(L)`
//! - Total muscle force & actuator torque:
//!   `force = gain * act + bias`, `tau_out = gear * force`
//! - Asymmetric activation dynamics (`mju_muscleDynamics`):
//!   `d(act)/dt = (clamp(ctrl, 0, 1) - clamp(act, 0, 1)) / tau(ctrl, act)`
//!   with optional C^2 quintic smoothing over `tau_smooth`.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Piecewise-quadratic MuJoCo 4.1 active force-length curve `FL(L)`.
///
/// Peaks at `1.0` at optimal fiber length `L = 1.0`, vanishes outside `[lmin, lmax]`,
/// and is C^1 continuous across `lmin`, `0.5 * (lmin + 1)`, `1`, `0.5 * (1 + lmax)`, and `lmax`.
#[inline]
pub fn muscle_fl(norm_len: f64, lmin: f64, lmax: f64) -> f64 {
    if !norm_len.is_finite()
        || !lmin.is_finite()
        || !lmax.is_finite()
        || lmin >= lmax
        || norm_len <= lmin
        || norm_len >= lmax
    {
        return 0.0;
    }
    let left = 0.5 * (lmin + 1.0);
    let right = 0.5 * (1.0 + lmax);

    let val = if norm_len > right {
        let x = ((lmax - norm_len) / (lmax - right).max(1e-9)).max(0.0);
        0.5 * x * x
    } else if norm_len > 1.0 {
        let x = (norm_len - 1.0) / (right - 1.0).max(1e-9);
        1.0 - 0.5 * x * x
    } else if norm_len <= left {
        let x = ((norm_len - lmin) / (left - lmin).max(1e-9)).max(0.0);
        0.5 * x * x
    } else {
        let x = (1.0 - norm_len) / (1.0 - left).max(1e-9);
        1.0 - 0.5 * x * x
    };
    val.max(0.0)
}

/// MuJoCo 4.1 active force-velocity curve `FV(V)`.
///
/// - Concentric (`V <= 0`): `0` for `V <= -1`, `(V + 1)^2` on `(-1, 0]`.
/// - Eccentric (`V > 0`): `fvmax - (c - V)^2 / c` with `c = max(fvmax - 1, 1e-9)`,
///   saturating at `fvmax` for `V > c`.
#[inline]
pub fn muscle_fv(norm_vel: f64, fvmax: f64) -> f64 {
    if norm_vel.is_nan() || !fvmax.is_finite() {
        return 0.0;
    }
    let c = (fvmax - 1.0).max(1e-9);
    if norm_vel > c {
        fvmax
    } else if norm_vel <= -1.0 {
        0.0
    } else if norm_vel <= 0.0 {
        let s = (norm_vel + 1.0).max(0.0);
        s * s
    } else {
        let d = c - norm_vel.min(c);
        fvmax - (d * d) / c
    }
}

/// MuJoCo 4.1 passive elastic force-length curve `FP(L)`.
///
/// Zero for `L <= 1.0`, quadratic on `(1.0, b]` where `b = 0.5 * (lmax + 1.0)`,
/// and linear above `b`.
#[inline]
pub fn muscle_fp(norm_len: f64, lmax: f64, fpmax: f64) -> f64 {
    if !norm_len.is_finite() || !lmax.is_finite() || !fpmax.is_finite() || norm_len <= 1.0 {
        return 0.0;
    }
    let b = 0.5 * (lmax + 1.0);
    let span = (b - 1.0).max(1e-9);
    if norm_len <= b {
        let x = (norm_len - 1.0).max(0.0) / span;
        0.5 * fpmax * x * x
    } else {
        fpmax * (0.5 + (norm_len - b) / span)
    }
}

/// Effective asymmetric activation time constant `tau(ctrl, act)` with optional quintic smoothing.
#[inline]
pub fn muscle_tau(ctrl: f64, act: f64, tau_act: f64, tau_deact: f64, tau_smooth: f64) -> f64 {
    let ctrl_c = if ctrl.is_finite() {
        ctrl.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let act_c = if act.is_finite() {
        act.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let ta_safe = if tau_act.is_finite() {
        tau_act.max(1e-9)
    } else {
        1e-9
    };
    let td_safe = if tau_deact.is_finite() {
        tau_deact.max(1e-9)
    } else {
        1e-9
    };
    let ts_safe = if tau_smooth.is_finite() {
        tau_smooth.max(0.0)
    } else {
        0.0
    };
    let scale = 0.5 + 1.5 * act_c;
    let tau_a = ta_safe * scale;
    let tau_d = td_safe / scale;
    let diff = ctrl_c - act_c;

    let tau = if ts_safe > 0.0 {
        let x = (diff / ts_safe.max(1e-12) + 0.5).clamp(0.0, 1.0);
        let w = (x * x * x) * (10.0 + x * (-15.0 + 6.0 * x));
        tau_d + (tau_a - tau_d) * w
    } else if diff > 0.0 {
        tau_a
    } else {
        tau_d
    };
    tau.max(1e-9)
}

/// Exact MuJoCo `mju_muscleDynamics` activation derivative `d(act)/dt`.
#[inline]
pub fn muscle_dynamics(ctrl: f64, act: f64, tau_act: f64, tau_deact: f64, tau_smooth: f64) -> f64 {
    let ctrl_c = if ctrl.is_finite() {
        ctrl.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let act_c = if act.is_finite() {
        act.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let tau = muscle_tau(ctrl_c, act_c, tau_act, tau_deact, tau_smooth);
    (ctrl_c - act_c) / tau
}

/// Physical parameters for a single Hill-type muscle actuator matching `MuscleActuatorCfg`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MuscleActuatorCfg {
    pub range_min: f64,
    pub range_max: f64,
    pub force: f64,
    pub scale: f64,
    pub lmin: f64,
    pub lmax: f64,
    pub vmax: f64,
    pub fpmax: f64,
    pub fvmax: f64,
    pub tau_act: f64,
    pub tau_deact: f64,
    pub tau_smooth: f64,
    pub gear: f64,
    pub lengthrange: [f64; 2],
    pub acc0: f64,
}

impl Default for MuscleActuatorCfg {
    fn default() -> Self {
        Self {
            range_min: 0.75,
            range_max: 1.05,
            force: -1.0,
            scale: 200.0,
            lmin: 0.5,
            lmax: 1.6,
            vmax: 1.5,
            fpmax: 1.3,
            fvmax: 1.2,
            tau_act: 0.01,
            tau_deact: 0.04,
            tau_smooth: 0.0,
            gear: 1.0,
            lengthrange: [-1.0, 1.0],
            acc0: 1.0,
        }
    }
}

impl MuscleActuatorCfg {
    /// Peak isometric muscle force `F0`.
    #[inline]
    pub fn f0(&self) -> f64 {
        if self.force > 0.0 {
            self.force
        } else {
            self.scale / self.acc0.max(1e-6)
        }
    }

    /// Reference optimal fiber length `L0`.
    #[inline]
    pub fn l0(&self) -> f64 {
        ((self.lengthrange[1] - self.lengthrange[0]) / (self.range_max - self.range_min).max(1e-6))
            .max(1e-6)
    }

    /// Return a copy with clamped denominators matching `MuscleActuatorModel.__init__`.
    #[inline]
    pub fn sanitized(&self) -> Self {
        let mut out = self.clone();
        out.vmax = out.vmax.max(1e-6);
        out.tau_act = out.tau_act.max(1e-6);
        out.tau_deact = out.tau_deact.max(1e-6);
        out.tau_smooth = out.tau_smooth.max(0.0);
        out.acc0 = out.acc0.max(1e-6);
        out
    }
}

/// Active gain, passive bias, curve values, and normalized kinematics for one muscle.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MuscleGainBias {
    pub gain: f64,
    pub bias: f64,
    pub fl: f64,
    pub fv: f64,
    pub fp: f64,
    pub norm_len: f64,
    pub norm_vel: f64,
}

/// Full per-muscle output produced by stepping a `MuscleActuatorModel`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MuscleStepOutput {
    pub tau_out: f64,
    pub act: f64,
    pub force: f64,
    pub gain: f64,
    pub bias: f64,
    pub fl: f64,
    pub fv: f64,
    pub fp: f64,
    pub norm_len: f64,
    pub norm_vel: f64,
}

/// Compute `(gain, bias, fl, fv, fp, norm_len, norm_vel)` matching MuJoCo `mju_muscleGain`/`Bias`.
#[inline]
pub fn muscle_gain_bias_force(cfg: &MuscleActuatorCfg, length: f64, vel: f64) -> MuscleGainBias {
    let f0 = cfg.f0();
    let l0 = cfg.l0();
    let vmax = cfg.vmax.max(1e-6);
    let norm_len = cfg.range_min + (length - cfg.lengthrange[0]) / l0;
    let norm_vel = vel / (l0 * vmax);
    let fl = muscle_fl(norm_len, cfg.lmin, cfg.lmax);
    let fv = muscle_fv(norm_vel, cfg.fvmax);
    let fp = muscle_fp(norm_len, cfg.lmax, cfg.fpmax);
    let gain = -f0 * fl * fv;
    let bias = -f0 * fp;
    MuscleGainBias {
        gain,
        bias,
        fl,
        fv,
        fp,
        norm_len,
        norm_vel,
    }
}

/// Advance one activation scalar using two-stage midpoint exponential Euler.
#[inline]
fn advance_activation(act0: f64, ctrl: f64, ta: f64, td: f64, ts: f64, dt: f64) -> f64 {
    let a0 = if act0.is_finite() {
        act0.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let u_c = if ctrl.is_finite() {
        ctrl.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if !dt.is_finite() || dt <= 0.0 {
        return a0;
    }
    let tau1 = muscle_tau(u_c, a0, ta, td, ts);
    let a_mid = (u_c + (a0 - u_c) * (-0.5 * dt / tau1).exp()).clamp(0.0, 1.0);
    let tau2 = muscle_tau(u_c, a_mid, ta, td, ts);
    (u_c + (a0 - u_c) * (-dt / tau2).exp()).clamp(0.0, 1.0)
}

/// Batched CPU/Rayon Hill-type muscle actuator bank of shape `[batch, n_muscles]`.
#[derive(Clone, Debug)]
pub struct MuscleActuatorModel {
    cfgs: Vec<MuscleActuatorCfg>,
    n_muscles: usize,
    batch: usize,
    range_min: Vec<f64>,
    lmin: Vec<f64>,
    lmax: Vec<f64>,
    vmax: Vec<f64>,
    fpmax: Vec<f64>,
    fvmax: Vec<f64>,
    tau_act: Vec<f64>,
    tau_deact: Vec<f64>,
    tau_smooth: Vec<f64>,
    gear: Vec<f64>,
    lr0: Vec<f64>,
    f0: Vec<f64>,
    l0: Vec<f64>,
    act: Vec<f64>,
}

impl MuscleActuatorModel {
    /// Construct a muscle bank from per-actuator configurations.
    pub fn new(cfgs: Vec<MuscleActuatorCfg>, batch: usize) -> Result<Self, String> {
        if cfgs.is_empty() {
            return Err("muscle actuator configs must be non-empty".into());
        }
        if batch < 1 {
            return Err(format!("batch must be >= 1, got {batch}"));
        }
        let n_muscles = cfgs.len();
        let mut range_min = Vec::with_capacity(n_muscles);
        let mut lmin = Vec::with_capacity(n_muscles);
        let mut lmax = Vec::with_capacity(n_muscles);
        let mut vmax = Vec::with_capacity(n_muscles);
        let mut fpmax = Vec::with_capacity(n_muscles);
        let mut fvmax = Vec::with_capacity(n_muscles);
        let mut tau_act = Vec::with_capacity(n_muscles);
        let mut tau_deact = Vec::with_capacity(n_muscles);
        let mut tau_smooth = Vec::with_capacity(n_muscles);
        let mut gear = Vec::with_capacity(n_muscles);
        let mut lr0 = Vec::with_capacity(n_muscles);
        let mut f0 = Vec::with_capacity(n_muscles);
        let mut l0 = Vec::with_capacity(n_muscles);
        let mut sanitized_cfgs = Vec::with_capacity(n_muscles);

        for raw in cfgs {
            let c = raw.sanitized();
            range_min.push(c.range_min);
            lmin.push(c.lmin);
            lmax.push(c.lmax);
            vmax.push(c.vmax);
            fpmax.push(c.fpmax);
            fvmax.push(c.fvmax);
            tau_act.push(c.tau_act);
            tau_deact.push(c.tau_deact);
            tau_smooth.push(c.tau_smooth);
            gear.push(c.gear);
            lr0.push(c.lengthrange[0]);
            f0.push(c.f0());
            l0.push(c.l0());
            sanitized_cfgs.push(c);
        }

        Ok(Self {
            cfgs: sanitized_cfgs,
            n_muscles,
            batch,
            range_min,
            lmin,
            lmax,
            vmax,
            fpmax,
            fvmax,
            tau_act,
            tau_deact,
            tau_smooth,
            gear,
            lr0,
            f0,
            l0,
            act: vec![0.0; batch * n_muscles],
        })
    }

    /// Construct a bank of `n_muscles` identical actuators replicated across `batch` environments.
    pub fn uniform(cfg: MuscleActuatorCfg, n_muscles: usize, batch: usize) -> Result<Self, String> {
        if n_muscles < 1 {
            return Err(format!("n_muscles must be >= 1, got {n_muscles}"));
        }
        Self::new(vec![cfg; n_muscles], batch)
    }

    #[inline]
    pub fn n_muscles(&self) -> usize {
        self.n_muscles
    }

    #[inline]
    pub fn batch(&self) -> usize {
        self.batch
    }

    #[inline]
    pub fn cfgs(&self) -> &[MuscleActuatorCfg] {
        &self.cfgs
    }

    #[inline]
    pub fn f0(&self) -> &[f64] {
        &self.f0
    }

    #[inline]
    pub fn l0(&self) -> &[f64] {
        &self.l0
    }

    #[inline]
    pub fn act(&self) -> &[f64] {
        &self.act
    }

    #[inline]
    pub fn act_mut(&mut self) -> &mut [f64] {
        &mut self.act
    }

    /// Reset activation states for all environments or a subset of `env_ids`.
    pub fn reset(&mut self, env_ids: Option<&[usize]>, init_act: f64) {
        let val = if init_act.is_finite() {
            init_act.clamp(0.0, 1.0)
        } else {
            0.0
        };
        match env_ids {
            None => self.act.fill(val),
            Some(ids) => {
                let n = self.n_muscles;
                for &env in ids {
                    if env < self.batch {
                        let start = env * n;
                        self.act[start..start + n].fill(val);
                    }
                }
            }
        }
    }

    #[inline]
    fn gain_bias_idx(&self, m: usize, length: f64, vel: f64) -> MuscleGainBias {
        let l0 = self.l0[m];
        let norm_len = self.range_min[m] + (length - self.lr0[m]) / l0;
        let norm_vel = vel / (l0 * self.vmax[m]);
        let fl = muscle_fl(norm_len, self.lmin[m], self.lmax[m]);
        let fv = muscle_fv(norm_vel, self.fvmax[m]);
        let fp = muscle_fp(norm_len, self.lmax[m], self.fpmax[m]);
        let f0 = self.f0[m];
        MuscleGainBias {
            gain: -f0 * fl * fv,
            bias: -f0 * fp,
            fl,
            fv,
            fp,
            norm_len,
            norm_vel,
        }
    }

    /// Compute gain/bias/curves for a single muscle index.
    #[inline]
    pub fn compute_gain_bias_single(&self, muscle_idx: usize, length: f64, vel: f64) -> MuscleGainBias {
        self.gain_bias_idx(muscle_idx, length, vel)
    }

    /// Compute gain/bias/curves across `[batch, n_muscles]`.
    /// Accepts slices of length `n_muscles` (broadcast) or `batch * n_muscles`.
    pub fn compute_gain_bias(&self, length: &[f64], vel: &[f64]) -> Result<Vec<MuscleGainBias>, String> {
        let n = self.n_muscles;
        let b = self.batch;
        let total = b * n;
        let len_bcast = check_slice_len(length.len(), n, total, "length")?;
        let vel_bcast = check_slice_len(vel.len(), n, total, "vel")?;

        let mut out = Vec::with_capacity(total);
        for env in 0..b {
            for m in 0..n {
                let l = if len_bcast { length[m] } else { length[env * n + m] };
                let v = if vel_bcast { vel[m] } else { vel[env * n + m] };
                out.push(self.gain_bias_idx(m, l, v));
            }
        }
        Ok(out)
    }

    /// Advance one muscle in one environment by `dt` and return full step diagnostics.
    #[inline]
    pub fn step_single(
        &mut self,
        env_idx: usize,
        muscle_idx: usize,
        length: f64,
        vel: f64,
        ctrl: f64,
        dt: f64,
    ) -> MuscleStepOutput {
        let idx = env_idx * self.n_muscles + muscle_idx;
        let act_next = advance_activation(
            self.act[idx],
            ctrl,
            self.tau_act[muscle_idx],
            self.tau_deact[muscle_idx],
            self.tau_smooth[muscle_idx],
            dt,
        );
        self.act[idx] = act_next;
        let gb = self.gain_bias_idx(muscle_idx, length, vel);
        let force = gb.gain * act_next + gb.bias;
        let tau_out = self.gear[muscle_idx] * force;
        MuscleStepOutput {
            tau_out,
            act: act_next,
            force,
            gain: gb.gain,
            bias: gb.bias,
            fl: gb.fl,
            fv: gb.fv,
            fp: gb.fp,
            norm_len: gb.norm_len,
            norm_vel: gb.norm_vel,
        }
    }

    /// Advance the entire bank by `dt` in parallel with Rayon, writing torques into `tau_out`.
    ///
    /// `length`, `vel`, and `ctrl` each accept length `n_muscles` (broadcast) or `batch * n_muscles`.
    /// `tau_out` must have length `batch * n_muscles`.
    pub fn step_batch(
        &mut self,
        length: &[f64],
        vel: &[f64],
        ctrl: &[f64],
        dt: f64,
        tau_out: &mut [f64],
    ) -> Result<(), String> {
        if !dt.is_finite() {
            return Err(format!("dt must be finite, got {dt}"));
        }
        let n = self.n_muscles;
        let total = self.batch * n;
        let len_bcast = check_slice_len(length.len(), n, total, "length")?;
        let vel_bcast = check_slice_len(vel.len(), n, total, "vel")?;
        let ctrl_bcast = check_slice_len(ctrl.len(), n, total, "ctrl")?;
        if tau_out.len() != total {
            return Err(format!(
                "tau_out expected length {total}, got {}",
                tau_out.len()
            ));
        }

        let range_min = &self.range_min;
        let lmin = &self.lmin;
        let lmax = &self.lmax;
        let vmax = &self.vmax;
        let fpmax = &self.fpmax;
        let fvmax = &self.fvmax;
        let tau_act = &self.tau_act;
        let tau_deact = &self.tau_deact;
        let tau_smooth = &self.tau_smooth;
        let gear = &self.gear;
        let lr0 = &self.lr0;
        let f0 = &self.f0;
        let l0 = &self.l0;

        self.act
            .par_chunks_mut(n)
            .zip(tau_out.par_chunks_mut(n))
            .enumerate()
            .for_each(|(env, (act_row, out_row))| {
                let row_off = env * n;
                for m in 0..n {
                    let l = if len_bcast { length[m] } else { length[row_off + m] };
                    let v = if vel_bcast { vel[m] } else { vel[row_off + m] };
                    let u = if ctrl_bcast { ctrl[m] } else { ctrl[row_off + m] };
                    let a_next = advance_activation(
                        act_row[m],
                        u,
                        tau_act[m],
                        tau_deact[m],
                        tau_smooth[m],
                        dt,
                    );
                    act_row[m] = a_next;
                    let lm = l0[m];
                    let norm_len = range_min[m] + (l - lr0[m]) / lm;
                    let norm_vel = v / (lm * vmax[m]);
                    let fl = muscle_fl(norm_len, lmin[m], lmax[m]);
                    let fv = muscle_fv(norm_vel, fvmax[m]);
                    let fp = muscle_fp(norm_len, lmax[m], fpmax[m]);
                    let gain = -f0[m] * fl * fv;
                    let bias = -f0[m] * fp;
                    out_row[m] = gear[m] * (gain * a_next + bias);
                }
            });

        Ok(())
    }

    /// Convenience wrapper around [`Self::step_batch`] returning a freshly allocated torque vector.
    pub fn step(
        &mut self,
        length: &[f64],
        vel: &[f64],
        ctrl: &[f64],
        dt: f64,
    ) -> Result<Vec<f64>, String> {
        let mut tau_out = vec![0.0; self.batch * self.n_muscles];
        self.step_batch(length, vel, ctrl, dt, &mut tau_out)?;
        Ok(tau_out)
    }

    /// Advance the entire bank in parallel with Rayon and return detailed per-muscle outputs.
    pub fn step_batch_full(
        &mut self,
        length: &[f64],
        vel: &[f64],
        ctrl: &[f64],
        dt: f64,
    ) -> Result<Vec<MuscleStepOutput>, String> {
        if !dt.is_finite() {
            return Err(format!("dt must be finite, got {dt}"));
        }
        let n = self.n_muscles;
        let total = self.batch * n;
        let len_bcast = check_slice_len(length.len(), n, total, "length")?;
        let vel_bcast = check_slice_len(vel.len(), n, total, "vel")?;
        let ctrl_bcast = check_slice_len(ctrl.len(), n, total, "ctrl")?;

        let zero_out = MuscleStepOutput {
            tau_out: 0.0,
            act: 0.0,
            force: 0.0,
            gain: 0.0,
            bias: 0.0,
            fl: 0.0,
            fv: 0.0,
            fp: 0.0,
            norm_len: 0.0,
            norm_vel: 0.0,
        };
        let mut out = vec![zero_out; total];

        let range_min = &self.range_min;
        let lmin = &self.lmin;
        let lmax = &self.lmax;
        let vmax = &self.vmax;
        let fpmax = &self.fpmax;
        let fvmax = &self.fvmax;
        let tau_act = &self.tau_act;
        let tau_deact = &self.tau_deact;
        let tau_smooth = &self.tau_smooth;
        let gear = &self.gear;
        let lr0 = &self.lr0;
        let f0 = &self.f0;
        let l0 = &self.l0;

        self.act
            .par_chunks_mut(n)
            .zip(out.par_chunks_mut(n))
            .enumerate()
            .for_each(|(env, (act_row, out_row))| {
                let row_off = env * n;
                for m in 0..n {
                    let l = if len_bcast { length[m] } else { length[row_off + m] };
                    let v = if vel_bcast { vel[m] } else { vel[row_off + m] };
                    let u = if ctrl_bcast { ctrl[m] } else { ctrl[row_off + m] };
                    let a_next = advance_activation(
                        act_row[m],
                        u,
                        tau_act[m],
                        tau_deact[m],
                        tau_smooth[m],
                        dt,
                    );
                    act_row[m] = a_next;
                    let lm = l0[m];
                    let norm_len = range_min[m] + (l - lr0[m]) / lm;
                    let norm_vel = v / (lm * vmax[m]);
                    let fl = muscle_fl(norm_len, lmin[m], lmax[m]);
                    let fv = muscle_fv(norm_vel, fvmax[m]);
                    let fp = muscle_fp(norm_len, lmax[m], fpmax[m]);
                    let gain = -f0[m] * fl * fv;
                    let bias = -f0[m] * fp;
                    let force = gain * a_next + bias;
                    out_row[m] = MuscleStepOutput {
                        tau_out: gear[m] * force,
                        act: a_next,
                        force,
                        gain,
                        bias,
                        fl,
                        fv,
                        fp,
                        norm_len,
                        norm_vel,
                    };
                }
            });

        Ok(out)
    }
}

#[inline]
fn check_slice_len(actual: usize, n_muscles: usize, total: usize, name: &str) -> Result<bool, String> {
    if actual == total {
        Ok(false)
    } else if actual == n_muscles {
        Ok(true)
    } else {
        Err(format!(
            "{name} expected length {n_muscles} or {total}, got {actual}"
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_muscle_fl_exact_curve_and_bounds() {
        let lmin = 0.5;
        let lmax = 1.6;
        let left = 0.5 * (lmin + 1.0); // 0.75
        let right = 0.5 * (1.0 + lmax); // 1.30

        assert!((muscle_fl(1.0, lmin, lmax) - 1.0).abs() < 1e-15);
        assert_eq!(muscle_fl(lmin, lmin, lmax), 0.0);
        assert_eq!(muscle_fl(0.2, lmin, lmax), 0.0);
        assert_eq!(muscle_fl(lmax, lmin, lmax), 0.0);
        assert_eq!(muscle_fl(2.2, lmin, lmax), 0.0);

        // Continuity and exact knot values 0.5 at left and right
        assert!((muscle_fl(left, lmin, lmax) - 0.5).abs() < 1e-15);
        assert!((muscle_fl(right, lmin, lmax) - 0.5).abs() < 1e-15);

        // Analytical midpoint values
        // At L = 0.625 (midpoint of [0.5, 0.75]): x = 0.5 -> FL = 0.5 * 0.25 = 0.125
        assert!((muscle_fl(0.625, lmin, lmax) - 0.125).abs() < 1e-15);
        // At L = 0.875 (midpoint of [0.75, 1.0]): x = 0.5 -> FL = 1 - 0.125 = 0.875
        assert!((muscle_fl(0.875, lmin, lmax) - 0.875).abs() < 1e-15);
        // At L = 1.15 (midpoint of [1.0, 1.3]): x = 0.5 -> FL = 0.875
        assert!((muscle_fl(1.15, lmin, lmax) - 0.875).abs() < 1e-15);
        // At L = 1.45 (midpoint of [1.3, 1.6]): x = 0.5 -> FL = 0.125
        assert!((muscle_fl(1.45, lmin, lmax) - 0.125).abs() < 1e-15);

        // C^1 continuity across knots
        let eps = 1e-7;
        for knot in [left, 1.0, right] {
            let dl = (muscle_fl(knot, lmin, lmax) - muscle_fl(knot - eps, lmin, lmax)) / eps;
            let dr = (muscle_fl(knot + eps, lmin, lmax) - muscle_fl(knot, lmin, lmax)) / eps;
            assert!((dl - dr).abs() < 1e-5, "slope jump at knot {knot}: {dl} vs {dr}");
        }
    }

    #[test]
    fn test_muscle_fv_exact_curve_and_clamping() {
        let fvmax = 1.2;
        assert_eq!(muscle_fv(-1.0, fvmax), 0.0);
        assert_eq!(muscle_fv(-5.0, fvmax), 0.0);
        assert!((muscle_fv(-0.5, fvmax) - 0.25).abs() < 1e-15);
        assert!((muscle_fv(0.0, fvmax) - 1.0).abs() < 1e-15);

        // Eccentric midpoint: c = 0.2, V = 0.1 -> fvmax - (0.1^2)/0.2 = 1.15
        assert!((muscle_fv(0.1, fvmax) - 1.15).abs() < 1e-15);
        assert!((muscle_fv(0.2, fvmax) - fvmax).abs() < 1e-15);
        assert!((muscle_fv(10.0, fvmax) - fvmax).abs() < 1e-15);

        // C^1 continuity at V = 0 (slope = 2.0 on both sides)
        let eps = 1e-7;
        let dl = (muscle_fv(0.0, fvmax) - muscle_fv(-eps, fvmax)) / eps;
        let dr = (muscle_fv(eps, fvmax) - muscle_fv(0.0, fvmax)) / eps;
        assert!((dl - 2.0).abs() < 1e-5);
        assert!((dr - 2.0).abs() < 1e-5);

        // Degenerate fvmax <= 1.0
        assert!((muscle_fv(0.0, 1.0) - 1.0).abs() < 1e-15);
        assert!((muscle_fv(0.5, 1.0) - 1.0).abs() < 1e-15);
    }

    #[test]
    fn test_muscle_fp_exact_curve() {
        let lmax = 1.6;
        let fpmax = 1.3;
        let b = 0.5 * (lmax + 1.0); // 1.3
        let span = b - 1.0; // 0.3

        assert_eq!(muscle_fp(0.5, lmax, fpmax), 0.0);
        assert_eq!(muscle_fp(1.0, lmax, fpmax), 0.0);
        assert!((muscle_fp(1.15, lmax, fpmax) - 0.5 * fpmax * 0.25).abs() < 1e-15);
        assert!((muscle_fp(b, lmax, fpmax) - 0.5 * fpmax).abs() < 1e-15);
        assert!((muscle_fp(lmax, lmax, fpmax) - 1.5 * fpmax).abs() < 1e-15);
        assert!((muscle_fp(b + 2.0 * span, lmax, fpmax) - 2.5 * fpmax).abs() < 1e-15);
    }

    #[test]
    fn test_muscle_dynamics_asymmetry_and_smoothing() {
        let ta = 0.01;
        let td = 0.04;
        // Activation (ctrl > act): tau = ta * (0.5 + 1.5 * act)
        let d_up = muscle_dynamics(1.0, 0.2, ta, td, 0.0);
        let expected_up = (1.0 - 0.2) / (ta * (0.5 + 1.5 * 0.2));
        assert!((d_up - expected_up).abs() < 1e-14);

        // Deactivation (ctrl <= act): tau = td / (0.5 + 1.5 * act)
        let d_dn = muscle_dynamics(0.0, 0.2, ta, td, 0.0);
        let expected_dn = (0.0 - 0.2) / (td / (0.5 + 1.5 * 0.2));
        assert!((d_dn - expected_dn).abs() < 1e-14);

        // Rising edge is faster than falling edge for equal |diff| at act = 0.5
        let up_half = muscle_dynamics(0.8, 0.5, ta, td, 0.0).abs();
        let dn_half = muscle_dynamics(0.2, 0.5, ta, td, 0.0).abs();
        assert!(up_half > dn_half);

        // Quintic smoothing at diff = 0 gives x = 0.5 -> w = 0.5 -> tau = 0.5 * (tau_a + tau_d)
        let tau_mid = muscle_tau(0.5, 0.5, ta, td, 0.2);
        let s = 0.5 + 1.5 * 0.5;
        assert!((tau_mid - 0.5 * (ta * s + td / s)).abs() < 1e-15);

        // Outside smoothing band matches exact step tau
        assert!((muscle_tau(1.0, 0.0, ta, td, 0.1) - muscle_tau(1.0, 0.0, ta, td, 0.0)).abs() < 1e-15);
        assert!((muscle_tau(0.0, 1.0, ta, td, 0.1) - muscle_tau(0.0, 1.0, ta, td, 0.0)).abs() < 1e-15);

        // Ctrl and act clamping to [0, 1]
        assert_eq!(muscle_dynamics(2.0, -0.5, ta, td, 0.0), muscle_dynamics(1.0, 0.0, ta, td, 0.0));
    }

    #[test]
    fn test_muscle_gain_bias_and_zero_length_edge_case() {
        let cfg = MuscleActuatorCfg {
            range_min: 0.75,
            range_max: 1.05,
            force: -1.0,
            scale: 200.0,
            acc0: 2.0,
            gear: 1.5,
            lengthrange: [0.0, 0.0], // degenerate zero lengthrange clamps L0 to 1e-6
            ..Default::default()
        };
        assert!((cfg.f0() - 100.0).abs() < 1e-15);
        assert!((cfg.l0() - 1e-6).abs() < 1e-18);

        let gb = muscle_gain_bias_force(&cfg, 0.0, 0.0);
        assert!(gb.gain.is_finite() && gb.bias.is_finite());
        assert!((gb.norm_len - 0.75).abs() < 1e-15);
        assert_eq!(gb.norm_vel, 0.0);
        assert!((gb.gain - (-100.0 * muscle_fl(0.75, cfg.lmin, cfg.lmax) * 1.0)).abs() < 1e-12);
        assert_eq!(gb.bias, 0.0);

        // Explicit positive force overrides scale/acc0
        let cfg_pos = MuscleActuatorCfg {
            force: 450.0,
            scale: 200.0,
            acc0: 0.1,
            lengthrange: [0.75, 1.05],
            ..Default::default()
        };
        assert_eq!(cfg_pos.f0(), 450.0);
        assert!((cfg_pos.l0() - 1.0).abs() < 1e-15);
        let gb_opt = muscle_gain_bias_force(&cfg_pos, 1.0, 0.0);
        assert!((gb_opt.norm_len - 1.0).abs() < 1e-15);
        assert!((gb_opt.gain - (-450.0)).abs() < 1e-12);
        assert_eq!(gb_opt.bias, 0.0);
    }

    #[test]
    fn test_muscle_model_batch_parity_and_step_convergence() {
        let cfg_a = MuscleActuatorCfg {
            force: 300.0,
            gear: 2.0,
            lengthrange: [0.75, 1.05],
            tau_act: 0.01,
            tau_deact: 0.04,
            tau_smooth: 0.05,
            ..Default::default()
        };
        let cfg_b = MuscleActuatorCfg {
            force: 500.0,
            gear: -1.0,
            lengthrange: [0.5, 1.1],
            tau_act: 0.015,
            tau_deact: 0.05,
            tau_smooth: 0.0,
            ..Default::default()
        };

        let mut single = MuscleActuatorModel::new(vec![cfg_a.clone(), cfg_b.clone()], 4).unwrap();
        let mut batched = MuscleActuatorModel::new(vec![cfg_a, cfg_b], 4).unwrap();

        let lengths = [0.85, 0.9, 1.0, 1.1, 1.15, 0.7, 0.95, 1.2];
        let vels = [0.0, -0.2, 0.1, 0.3, -0.5, 0.0, 0.2, -1.0];
        let ctrls = [1.0, 0.5, 0.8, 0.2, 0.0, 1.0, 0.6, 0.4];
        let dt = 0.002;

        let mut tau_ref = vec![0.0; 8];
        for env in 0..4 {
            for m in 0..2 {
                let idx = env * 2 + m;
                let out = single.step_single(env, m, lengths[idx], vels[idx], ctrls[idx], dt);
                tau_ref[idx] = out.tau_out;
            }
        }
        let tau_bat = batched.step(&lengths, &vels, &ctrls, dt).unwrap();
        for i in 0..8 {
            assert!((tau_ref[i] - tau_bat[i]).abs() < 1e-14);
            assert!((single.act()[i] - batched.act()[i]).abs() < 1e-15);
        }

        // Long integration with constant ctrl=0.7 converges to act=0.7
        for _ in 0..500 {
            batched.step(&[1.0, 1.0], &[0.0, 0.0], &[0.7, 0.7], 0.002).unwrap();
        }
        for &a in batched.act() {
            assert!((a - 0.7).abs() < 1e-6, "expected convergence to 0.7, got {a}");
        }
        // Reset subset of envs only
        batched.reset(Some(&[1, 3]), 0.1);
        assert!((batched.act()[0] - 0.7).abs() < 1e-6);
        assert!((batched.act()[2] - 0.1).abs() < 1e-15);
        assert!((batched.act()[4] - 0.7).abs() < 1e-6);
        assert!((batched.act()[6] - 0.1).abs() < 1e-15);
    }

    #[test]
    fn test_edge_cases_degenerate_bounds_tau_dt_and_nonfinite_inputs() {
        // lmin >= lmax and lmin > 1.0 return 0.0 cleanly (never negative or NaN).
        assert_eq!(muscle_fl(1.0, 1.2, 0.8), 0.0);
        assert_eq!(muscle_fl(1.0, 1.0, 1.0), 0.0);
        assert_eq!(muscle_fl(1.05, 1.2, 1.6), 0.0);
        assert_eq!(muscle_fl(f64::NAN, 0.5, 1.6), 0.0);

        // muscle_fv & muscle_fp on non-finite inputs
        assert_eq!(muscle_fv(f64::NAN, 1.2), 0.0);
        assert_eq!(muscle_fv(f64::INFINITY, 1.2), 1.2);
        assert_eq!(muscle_fv(f64::NEG_INFINITY, 1.2), 0.0);
        assert_eq!(muscle_fp(f64::NAN, 1.6, 1.3), 0.0);

        // Zero / negative / NaN time constants and extreme ctrl/act remain finite and bounded.
        assert!(muscle_tau(0.8, 0.2, 0.0, -0.05, 0.05).is_finite());
        assert!(muscle_tau(0.8, 0.2, f64::NAN, 0.0, 0.0).is_finite());
        assert!(muscle_dynamics(f64::NAN, f64::NAN, -1.0, 0.0, 0.1).is_finite());

        // advance_activation guards dt <= 0, NaN dt, and out-of-range act/ctrl.
        let mut model = MuscleActuatorModel::uniform(MuscleActuatorCfg::default(), 1, 1).unwrap();
        model.act_mut()[0] = 2.5;
        let out0 = model.step_single(0, 0, 0.0, 0.0, -5.0, 0.0);
        assert_eq!(out0.act, 1.0);
        let out_neg = model.step_single(0, 0, 0.0, 0.0, f64::NAN, -0.01);
        assert_eq!(out_neg.act, 1.0);
        let out_nan_dt = model.step_single(0, 0, 0.0, 0.0, 0.5, f64::NAN);
        assert_eq!(out_nan_dt.act, 1.0);
        let out_clamp = model.step_single(0, 0, 0.0, 0.0, 5.0, 0.01);
        assert!((0.0..=1.0).contains(&out_clamp.act) && out_clamp.tau_out.is_finite());
    }
}
