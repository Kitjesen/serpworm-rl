//! Pure-Rust vectorized RL environments wrapping native `fg-solver` physics engines:
//! - [`TargetReachVecEnv`]: fast damped continuous-control target reaching (convergence gate)
//! - [`Go2VecRlEnv`]: Unitree Go2 18-DoF quadruped over Rayon `FeatherstoneBatchPool`
//! - [`NewtonV2VecRlEnv`]: canonical 6-segment 17-DoF `integrated_head_v2` over Rayon `NewtonV2BatchEnv`

use std::sync::Arc;

use fg_sdf::PlaneSdf;
use fg_solver::{
    build_go2_tree_rs, FeatherstoneBatchPool, FeatherstoneConfig, NewtonSerpWormV2Config,
    NewtonV2BatchEnv, NewtonV2TerrainPreset,
};

use crate::rng::Xoshiro256PlusPlus;

/// Batched step output across `n_envs` parallel environments.
#[derive(Clone, Debug)]
pub struct EnvStepOut {
    /// Latest actor observation frame (`[n_envs, obs_dim]`).
    pub obs: Vec<f32>,
    /// Privileged critic observation (`[n_envs, critic_obs_dim]`).
    pub critic_obs: Vec<f32>,
    /// Estimator supervision target (`[n_envs, est_dim]`, empty when `est_dim == 0`).
    pub est_target: Vec<f32>,
    /// Scalar reward per env (`[n_envs]`).
    pub rewards: Vec<f32>,
    /// Episode termination flag per env (`[n_envs]`).
    pub dones: Vec<bool>,
}

/// Vectorized RL environment contract (zero Python).
pub trait VecRlEnv {
    fn n_envs(&self) -> usize;
    fn obs_dim(&self) -> usize;
    fn critic_obs_dim(&self) -> usize;
    fn act_dim(&self) -> usize;
    fn est_dim(&self) -> usize {
        0
    }
    fn reset_all(&mut self) -> Result<EnvStepOut, String>;
    fn step(&mut self, actions: &[f32]) -> Result<EnvStepOut, String>;
}

// ============================================================================
// 1. TargetReachVecEnv (fast damped multi-DoF PPO convergence proof)
// ============================================================================

pub struct TargetReachVecEnv {
    n_envs: usize,
    dof: usize,
    max_steps: usize,
    dt: f32,
    pos: Vec<f32>,
    vel: Vec<f32>,
    tgt: Vec<f32>,
    step_cnt: Vec<usize>,
    rng: Xoshiro256PlusPlus,
}

impl TargetReachVecEnv {
    pub fn new(n_envs: usize, dof: usize, max_steps: usize, seed: u64) -> Self {
        let mut env = Self {
            n_envs,
            dof,
            max_steps,
            dt: 0.05,
            pos: vec![0.0; n_envs * dof],
            vel: vec![0.0; n_envs * dof],
            tgt: vec![0.0; n_envs * dof],
            step_cnt: vec![0; n_envs],
            rng: Xoshiro256PlusPlus::from_seed(seed),
        };
        let _ = env.reset_all();
        env
    }

    fn reset_one(&mut self, i: usize) {
        let d = self.dof;
        for j in 0..d {
            self.pos[i * d + j] = self.rng.next_f32_range(-1.0, 1.0);
            self.vel[i * d + j] = 0.0;
            self.tgt[i * d + j] = self.rng.next_f32_range(-1.0, 1.0);
        }
        self.step_cnt[i] = 0;
    }

    fn build_obs(&self) -> Vec<f32> {
        let od = self.obs_dim();
        let d = self.dof;
        let mut out = vec![0.0_f32; self.n_envs * od];
        for i in 0..self.n_envs {
            for j in 0..d {
                out[i * od + j] = self.tgt[i * d + j] - self.pos[i * d + j];
                out[i * od + d + j] = self.vel[i * d + j] * 0.5;
            }
        }
        out
    }
}

impl VecRlEnv for TargetReachVecEnv {
    fn n_envs(&self) -> usize {
        self.n_envs
    }
    fn obs_dim(&self) -> usize {
        2 * self.dof
    }
    fn critic_obs_dim(&self) -> usize {
        2 * self.dof
    }
    fn act_dim(&self) -> usize {
        self.dof
    }

    fn reset_all(&mut self) -> Result<EnvStepOut, String> {
        for i in 0..self.n_envs {
            self.reset_one(i);
        }
        let obs = self.build_obs();
        Ok(EnvStepOut {
            critic_obs: obs.clone(),
            obs,
            est_target: Vec::new(),
            rewards: vec![0.0; self.n_envs],
            dones: vec![false; self.n_envs],
        })
    }

    fn step(&mut self, actions: &[f32]) -> Result<EnvStepOut, String> {
        let d = self.dof;
        let dt = self.dt;
        let mut rewards = vec![0.0_f32; self.n_envs];
        let mut dones = vec![false; self.n_envs];
        for i in 0..self.n_envs {
            let mut err2 = 0.0_f32;
            let mut act2 = 0.0_f32;
            for j in 0..d {
                let a = actions[i * d + j].clamp(-1.0, 1.0);
                let idx = i * d + j;
                let acc = 6.0 * a - 3.0 * self.vel[idx];
                self.vel[idx] = (self.vel[idx] + acc * dt).clamp(-3.0, 3.0);
                self.pos[idx] = (self.pos[idx] + self.vel[idx] * dt).clamp(-2.5, 2.5);
                let e = self.tgt[idx] - self.pos[idx];
                err2 += e * e;
                act2 += a * a;
            }
            rewards[i] = (-err2 - 0.01 * act2).max(-10.0);
            self.step_cnt[i] += 1;
            if self.step_cnt[i] >= self.max_steps {
                dones[i] = true;
                self.reset_one(i);
            }
        }
        let obs = self.build_obs();
        Ok(EnvStepOut {
            critic_obs: obs.clone(),
            obs,
            est_target: Vec::new(),
            rewards,
            dones,
        })
    }
}

// ============================================================================
// 2. Go2VecRlEnv (Unitree Go2 18-DoF over FeatherstoneBatchPool)
// ============================================================================

const GO2_OBS_DIM: usize = 48;
const GO2_ACT_DIM: usize = 12;

pub struct Go2VecRlEnv {
    pool: FeatherstoneBatchPool,
    n_envs: usize,
    n_q: usize,
    n_v: usize,
    substeps: usize,
    max_steps: usize,
    action_scale: f64,
    q_default: [f64; GO2_ACT_DIM],
    prev_act: Vec<f32>,
    q_buf: Vec<f64>,
    qd_buf: Vec<f64>,
    tgt_buf: Vec<f64>,
    step_cnt: Vec<usize>,
    reset_mask: Vec<u8>,
}

impl Go2VecRlEnv {
    pub fn new(n_envs: usize, max_steps: usize) -> Result<Self, String> {
        let tree = Arc::new(build_go2_tree_rs(25.0, 0.5, 1.0));
        let n_q = tree.n_q;
        let n_v = tree.n_v;
        if tree.n_act != GO2_ACT_DIM {
            return Err(format!(
                "expected Go2 n_act={GO2_ACT_DIM}, got {}",
                tree.n_act
            ));
        }
        let world: Arc<dyn fg_sdf::SdfField> = Arc::new(PlaneSdf::flat_ground(0.0, 0));
        let cfg = FeatherstoneConfig {
            dt: 0.005,
            condim: 4,
            pgs_iters: 10,
            ..Default::default()
        };
        let pool = FeatherstoneBatchPool::new(tree, world, cfg, n_envs)?;
        // Default nominal stand angles matching Go2 standing pose
        let q_default = [
            0.0, 0.8, -1.5, 0.0, 0.8, -1.5, 0.0, 0.9, -1.5, 0.0, 0.9, -1.5,
        ];
        Ok(Self {
            pool,
            n_envs,
            n_q,
            n_v,
            substeps: 4,
            max_steps,
            action_scale: 0.25,
            q_default,
            prev_act: vec![0.0; n_envs * GO2_ACT_DIM],
            q_buf: vec![0.0; n_envs * n_q],
            qd_buf: vec![0.0; n_envs * n_v],
            tgt_buf: vec![0.0; n_envs * GO2_ACT_DIM],
            step_cnt: vec![0; n_envs],
            reset_mask: vec![0; n_envs],
        })
    }

    pub fn q_default(&self) -> Vec<f64> {
        self.q_default.to_vec()
    }

    fn build_obs_and_metrics(&mut self) -> (Vec<f32>, Vec<f32>, Vec<bool>) {
        self.pool
            .write_states_f64(&mut self.q_buf, &mut self.qd_buf);
        let mut obs = vec![0.0_f32; self.n_envs * GO2_OBS_DIM];
        let mut rewards = vec![0.0_f32; self.n_envs];
        let mut dones = vec![false; self.n_envs];

        for i in 0..self.n_envs {
            let q = &self.q_buf[i * self.n_q..(i + 1) * self.n_q];
            let qd = &self.qd_buf[i * self.n_v..(i + 1) * self.n_v];
            let pa = &self.prev_act[i * GO2_ACT_DIM..(i + 1) * GO2_ACT_DIM];
            // Base orientation quaternion [qx, qy, qz, qw] at q[3..7]
            let qx = q[3];
            let qy = q[4];
            let qz = q[5];
            let qw = q[6];
            // Body-frame projected gravity g_b = R^T * [0, 0, -1]
            let gx = -(2.0 * (qx * qz - qw * qy));
            let gy = -(2.0 * (qy * qz + qw * qx));
            let gz = -(1.0 - 2.0 * (qx * qx + qy * qy));
            // World-frame up_z = -gz
            let up_z = -gz;
            // Body linear & angular velocity approximation (rotate world qd[0..3] into body frame)
            let vx = qd[0];
            let vy = qd[1];
            let vz = qd[2];
            let wx = qd[3];
            let wy = qd[4];
            let wz = qd[5];

            let o = &mut obs[i * GO2_OBS_DIM..(i + 1) * GO2_OBS_DIM];
            o[0] = (vx * 0.5) as f32;
            o[1] = (vy * 0.5) as f32;
            o[2] = (vz * 0.5) as f32;
            o[3] = (wx * 0.25) as f32;
            o[4] = (wy * 0.25) as f32;
            o[5] = (wz * 0.25) as f32;
            o[6] = gx as f32;
            o[7] = gy as f32;
            o[8] = gz as f32;
            o[9] = 0.6; // v_cmd_x
            o[10] = 0.0;
            o[11] = 0.0;
            let mut act_sq = 0.0_f64;
            for j in 0..GO2_ACT_DIM {
                o[12 + j] = (q[7 + j] - self.q_default[j]) as f32;
                o[24 + j] = (qd[6 + j] * 0.05) as f32;
                o[36 + j] = pa[j];
                act_sq += (pa[j] as f64) * (pa[j] as f64);
            }
            for v in o.iter_mut() {
                if !v.is_finite() {
                    *v = 0.0;
                } else {
                    *v = v.clamp(-10.0, 10.0);
                }
            }

            let z = q[2];
            let finite = z.is_finite() && vx.is_finite() && up_z.is_finite();
            let v_err = vx - 0.6;
            let r_vel = (-v_err * v_err * 2.5).exp();
            let r_up = up_z.clamp(0.0, 1.0);
            rewards[i] = if finite {
                (1.2 * r_vel + 0.5 * r_up - 0.02 * act_sq - 0.2 * vy * vy) as f32
            } else {
                -5.0
            };
            let fell = !finite || z < 0.14 || up_z < 0.45;
            if fell || self.step_cnt[i] >= self.max_steps {
                dones[i] = true;
                self.reset_mask[i] = 1;
                if fell {
                    rewards[i] -= 1.0;
                }
            } else {
                self.reset_mask[i] = 0;
            }
        }
        (obs, rewards, dones)
    }
}

impl VecRlEnv for Go2VecRlEnv {
    fn n_envs(&self) -> usize {
        self.n_envs
    }
    fn obs_dim(&self) -> usize {
        GO2_OBS_DIM
    }
    fn critic_obs_dim(&self) -> usize {
        GO2_OBS_DIM
    }
    fn act_dim(&self) -> usize {
        GO2_ACT_DIM
    }

    fn reset_all(&mut self) -> Result<EnvStepOut, String> {
        let mask = vec![1u8; self.n_envs];
        self.pool.reset_mask(&mask);
        self.prev_act.fill(0.0);
        self.step_cnt.fill(0);
        self.reset_mask.fill(0);
        let (obs, _, _) = self.build_obs_and_metrics();
        self.reset_mask.fill(0);
        Ok(EnvStepOut {
            critic_obs: obs.clone(),
            obs,
            est_target: Vec::new(),
            rewards: vec![0.0; self.n_envs],
            dones: vec![false; self.n_envs],
        })
    }

    fn step(&mut self, actions: &[f32]) -> Result<EnvStepOut, String> {
        for i in 0..self.n_envs {
            for j in 0..GO2_ACT_DIM {
                let a = actions[i * GO2_ACT_DIM + j].clamp(-1.0, 1.0);
                self.prev_act[i * GO2_ACT_DIM + j] = a;
                self.tgt_buf[i * GO2_ACT_DIM + j] =
                    self.q_default[j] + self.action_scale * (a as f64);
            }
            self.step_cnt[i] += 1;
        }
        self.pool
            .step_batch_parallel(Some(&self.tgt_buf), self.substeps)?;
        let (obs, rewards, dones) = self.build_obs_and_metrics();
        if self.reset_mask.iter().any(|&m| m != 0) {
            self.pool.reset_mask(&self.reset_mask);
            for i in 0..self.n_envs {
                if self.reset_mask[i] != 0 {
                    self.step_cnt[i] = 0;
                    self.prev_act[i * GO2_ACT_DIM..(i + 1) * GO2_ACT_DIM].fill(0.0);
                    self.reset_mask[i] = 0;
                }
            }
        }
        Ok(EnvStepOut {
            critic_obs: obs.clone(),
            obs,
            est_target: Vec::new(),
            rewards,
            dones,
        })
    }
}

// ============================================================================
// 3. NewtonV2VecRlEnv (6-Segment 17-DoF integrated_head_v2 over NewtonV2BatchEnv)
// ============================================================================

pub const V2_OBS_DIM: usize = 71;
pub const V2_ACT_DIM: usize = 17;
pub const V2_EST_DIM: usize = 7;
pub const V2_CRITIC_DIM: usize = 128;

/// Exact Z2 mirror permutation & sign tables matching `NewtonSerpWormV2Rig::observation_71d`.
pub fn v2_71d_mirror_tables() -> (Vec<usize>, Vec<f32>, Vec<usize>, Vec<f32>) {
    let tendon_swap = [1usize, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10];
    let mut op: Vec<usize> = (0..V2_OBS_DIM).collect();
    let mut os = vec![1.0_f32; V2_OBS_DIM];

    // Tendon q (0..12), dq (12..24), q_err (24..36), prev_act_ten (52..64)
    for base in [0usize, 12, 24, 52] {
        for (i, &j) in tendon_swap.iter().enumerate() {
            op[base + i] = base + j;
        }
    }
    // Yaw q (36..41), dq (41..46), prev_act_yaw (64..69)
    for base in [36usize, 41, 64] {
        for k in 0..5 {
            os[base + k] = -1.0;
        }
    }
    // Head gyro (46..49): (wx, wy, wz) -> (-, +, -)
    os[46] = -1.0;
    os[48] = -1.0;
    // Head proj_g (49..52): (gx, gy, gz) -> (+, -, +)
    os[50] = -1.0;
    // y_err (70) -> -y_err
    os[70] = -1.0;

    let mut ap: Vec<usize> = tendon_swap.to_vec();
    ap.extend(12..17);
    let mut asgn = vec![1.0_f32; 12];
    asgn.extend([-1.0_f32; 5]);
    (op, os, ap, asgn)
}

pub struct NewtonV2VecRlEnv {
    batch: NewtonV2BatchEnv,
    n_envs: usize,
    v_cmd: f64,
    policy_dt: f64,
    max_steps: usize,
    obs_71: Vec<[f64; V2_OBS_DIM]>,
    actions_17: Vec<[f64; V2_ACT_DIM]>,
    rew_f64: Vec<f64>,
    done_buf: Vec<bool>,
    tele_buf: Vec<[f64; 8]>,
    step_cnt: Vec<usize>,
}

impl NewtonV2VecRlEnv {
    pub fn new(
        n_envs: usize,
        terrain: NewtonV2TerrainPreset,
        policy_dt: f64,
        max_steps: usize,
    ) -> Result<Self, String> {
        let cfg = NewtonSerpWormV2Config {
            terrain,
            strips_per_seg: 4,
            nodes_per_strip: 5,
            enable_mpm_bed: false,
            enable_strip_self_collision: false,
            include_plate_hulls: true,
            dt: policy_dt.min(0.01),
            ..NewtonSerpWormV2Config::default()
        };
        let batch = NewtonV2BatchEnv::new(vec![cfg; n_envs])?;
        Ok(Self {
            batch,
            n_envs,
            v_cmd: 0.12,
            policy_dt,
            max_steps,
            obs_71: vec![[0.0; V2_OBS_DIM]; n_envs],
            actions_17: vec![[0.0; V2_ACT_DIM]; n_envs],
            rew_f64: vec![0.0; n_envs],
            done_buf: vec![false; n_envs],
            tele_buf: vec![[0.0; 8]; n_envs],
            step_cnt: vec![0; n_envs],
        })
    }

    fn pack_out(&self, use_rewards: bool) -> EnvStepOut {
        let mut obs = vec![0.0_f32; self.n_envs * V2_OBS_DIM];
        let mut critic_obs = vec![0.0_f32; self.n_envs * V2_CRITIC_DIM];
        let mut est_target = vec![0.0_f32; self.n_envs * V2_EST_DIM];
        let mut rewards = vec![0.0_f32; self.n_envs];
        let mut dones = vec![false; self.n_envs];

        for i in 0..self.n_envs {
            for j in 0..V2_OBS_DIM {
                let v = self.obs_71[i][j] as f32;
                obs[i * V2_OBS_DIM + j] = if v.is_finite() { v } else { 0.0 };
                critic_obs[i * V2_CRITIC_DIM + j] = obs[i * V2_OBS_DIM + j];
            }
            let tele = self.tele_buf[i];
            // Pack telemetry into privileged critic channels 71..79
            for k in 0..8 {
                let tv = tele[k] as f32;
                critic_obs[i * V2_CRITIC_DIM + V2_OBS_DIM + k] =
                    if tv.is_finite() { tv } else { 0.0 };
            }
            // EstNet 7D supervision: [vx, vy, wz, wall_conf, wall_side, terrain_drag, slip]
            let vx = (tele[3] / 0.30).clamp(-2.0, 2.0) as f32;
            let wz = self.obs_71[i][48].clamp(-2.0, 2.0) as f32;
            let drag = (tele[4] / 10.0).clamp(0.0, 1.0) as f32;
            let e = &mut est_target[i * V2_EST_DIM..(i + 1) * V2_EST_DIM];
            e[0] = vx;
            e[1] = 0.0;
            e[2] = wz;
            e[3] = 0.0;
            e[4] = 0.0;
            e[5] = drag;
            e[6] = 0.0;

            if use_rewards {
                let r = self.rew_f64[i] as f32;
                rewards[i] = if r.is_finite() {
                    r.clamp(-10.0, 10.0)
                } else {
                    -5.0
                };
                dones[i] = self.done_buf[i];
            }
        }
        EnvStepOut {
            obs,
            critic_obs,
            est_target,
            rewards,
            dones,
        }
    }
}

impl VecRlEnv for NewtonV2VecRlEnv {
    fn n_envs(&self) -> usize {
        self.n_envs
    }
    fn obs_dim(&self) -> usize {
        V2_OBS_DIM
    }
    fn critic_obs_dim(&self) -> usize {
        V2_CRITIC_DIM
    }
    fn act_dim(&self) -> usize {
        V2_ACT_DIM
    }
    fn est_dim(&self) -> usize {
        V2_EST_DIM
    }

    fn reset_all(&mut self) -> Result<EnvStepOut, String> {
        let mask = vec![true; self.n_envs];
        self.batch.reset_mask(&mask)?;
        self.batch.observe_into(self.v_cmd, &mut self.obs_71)?;
        self.tele_buf.fill([0.0; 8]);
        self.step_cnt.fill(0);
        Ok(self.pack_out(false))
    }

    fn step(&mut self, actions: &[f32]) -> Result<EnvStepOut, String> {
        for i in 0..self.n_envs {
            for j in 0..V2_ACT_DIM {
                self.actions_17[i][j] = actions[i * V2_ACT_DIM + j].clamp(-1.0, 1.0) as f64;
            }
            self.step_cnt[i] += 1;
        }
        self.batch.step_batch_into(
            &self.actions_17,
            self.policy_dt,
            self.v_cmd,
            &mut self.obs_71,
            &mut self.rew_f64,
            &mut self.done_buf,
            Some(&mut self.tele_buf),
        )?;
        for i in 0..self.n_envs {
            if self.step_cnt[i] >= self.max_steps {
                self.done_buf[i] = true;
            }
        }
        let out = self.pack_out(true);
        if self.done_buf.iter().any(|&d| d) {
            self.batch.reset_mask(&self.done_buf)?;
            self.batch.observe_into(self.v_cmd, &mut self.obs_71)?;
            for i in 0..self.n_envs {
                if self.done_buf[i] {
                    self.step_cnt[i] = 0;
                }
            }
        }
        Ok(out)
    }
}
