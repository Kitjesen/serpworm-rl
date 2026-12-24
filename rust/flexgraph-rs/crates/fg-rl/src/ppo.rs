//! Pure-Rust PPO trainer supporting `MlpActorCritic` and `EstNetActorCritic` (with history
//! ring buffers, GAE, KL-adaptive LR, EstNet supervision, Z₂ symmetry loss, and SWB1 export).

use std::time::Instant;

use serde::Serialize;

use crate::env::{EnvStepOut, VecRlEnv};
use crate::nn::{EstNetActorCritic, MlpActorCritic};
use crate::rng::Xoshiro256PlusPlus;

#[derive(Clone, Debug)]
pub struct PpoConfig {
    pub horizon: usize,
    pub rollouts: usize,
    pub epochs: usize,
    pub minibatch_size: usize,
    pub lr: f32,
    pub min_lr: f32,
    pub max_lr: f32,
    pub target_kl: f32,
    pub gamma: f32,
    pub gae_lambda: f32,
    pub clip_eps: f32,
    pub value_coef: f32,
    pub entropy_coef: f32,
    pub est_coef: f32,
    pub sym_coef: f32,
    pub weight_decay: f32,
    pub max_grad_norm: f32,
    pub seed: u64,
}

impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            horizon: 32,
            rollouts: 10,
            epochs: 4,
            minibatch_size: 64,
            lr: 4e-4,
            min_lr: 5e-5,
            max_lr: 2e-3,
            target_kl: 0.02,
            gamma: 0.99,
            gae_lambda: 0.95,
            clip_eps: 0.2,
            value_coef: 0.5,
            entropy_coef: 0.005,
            est_coef: 1.0,
            sym_coef: 0.05,
            weight_decay: 0.0,
            max_grad_norm: 0.8,
            seed: 42,
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct RolloutMetric {
    pub rollout: usize,
    pub mean_step_reward: f32,
    pub pg_loss: f32,
    pub vf_loss: f32,
    pub est_loss: f32,
    pub sym_loss: f32,
    pub entropy: f32,
    pub approx_kl: f32,
    pub lr: f32,
    pub wall_ms: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct PpoTrainReport {
    pub arch: String,
    pub n_envs: usize,
    pub horizon: usize,
    pub rollouts: usize,
    pub total_env_steps: usize,
    pub total_params: usize,
    pub first_reward: f32,
    pub last_reward: f32,
    pub elapsed_s: f64,
    pub env_steps_per_s: f64,
    pub history: Vec<RolloutMetric>,
}

/// Compute Generalized Advantage Estimation across `[horizon, n_envs]`.
#[allow(clippy::too_many_arguments)]
pub fn compute_gae(
    rewards: &[f32],
    values: &[f32],
    dones: &[bool],
    next_values: &[f32],
    horizon: usize,
    n_envs: usize,
    gamma: f32,
    gae_lambda: f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut adv = vec![0.0_f32; horizon * n_envs];
    let mut ret = vec![0.0_f32; horizon * n_envs];
    let mut gae = vec![0.0_f32; n_envs];
    for t in (0..horizon).rev() {
        for i in 0..n_envs {
            let idx = t * n_envs + i;
            let nonterm = if dones[idx] { 0.0 } else { 1.0 };
            let next_v = if t + 1 == horizon {
                next_values[i]
            } else {
                values[(t + 1) * n_envs + i]
            };
            let delta = rewards[idx] + gamma * next_v * nonterm - values[idx];
            gae[i] = delta + gamma * gae_lambda * nonterm * gae[i];
            adv[idx] = gae[i];
            ret[idx] = gae[i] + values[idx];
        }
    }
    (adv, ret)
}

fn normalize_advantages(adv: &mut [f32]) {
    if adv.is_empty() {
        return;
    }
    let n = adv.len() as f64;
    let mean = adv.iter().map(|&v| v as f64).sum::<f64>() / n;
    let var = adv
        .iter()
        .map(|&v| {
            let d = v as f64 - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let inv_std = 1.0 / (var.sqrt() + 1e-8);
    for v in adv.iter_mut() {
        *v = (((*v as f64) - mean) * inv_std) as f32;
    }
}

/// Train an `MlpActorCritic` on any `VecRlEnv` using pure-Rust PPO.
pub fn train_mlp_ppo<E: VecRlEnv>(
    env: &mut E,
    model: &mut MlpActorCritic,
    cfg: &PpoConfig,
) -> Result<PpoTrainReport, String> {
    let t_start = Instant::now();
    let n = env.n_envs();
    let h = cfg.horizon;
    let od = env.obs_dim();
    let cd = env.critic_obs_dim();
    let ad = env.act_dim();
    let batch_total = h * n;
    let mb = cfg.minibatch_size.max(1).min(batch_total);

    let mut rng = Xoshiro256PlusPlus::from_seed(cfg.seed);
    let mut cur: EnvStepOut = env.reset_all()?;
    let mut lr = cfg.lr;
    let mut history = Vec::with_capacity(cfg.rollouts);

    for r in 0..cfg.rollouts {
        let tr = Instant::now();
        let mut obs_buf = vec![0.0_f32; batch_total * od];
        let mut cobs_buf = vec![0.0_f32; batch_total * cd];
        let mut lat_buf = vec![0.0_f32; batch_total * ad];
        let mut lp_buf = vec![0.0_f32; batch_total];
        let mut val_buf = vec![0.0_f32; batch_total];
        let mut rew_buf = vec![0.0_f32; batch_total];
        let mut done_buf = vec![false; batch_total];

        for t in 0..h {
            let (actions, latents, logps, vals) =
                model.sample(&cur.obs, &cur.critic_obs, n, &mut rng);
            let step_off = t * n;
            obs_buf[step_off * od..(step_off + n) * od].copy_from_slice(&cur.obs);
            cobs_buf[step_off * cd..(step_off + n) * cd].copy_from_slice(&cur.critic_obs);
            lat_buf[step_off * ad..(step_off + n) * ad].copy_from_slice(&latents);
            lp_buf[step_off..step_off + n].copy_from_slice(&logps);
            val_buf[step_off..step_off + n].copy_from_slice(&vals);

            cur = env.step(&actions)?;
            rew_buf[step_off..step_off + n].copy_from_slice(&cur.rewards);
            done_buf[step_off..step_off + n].copy_from_slice(&cur.dones);
        }

        let (next_vals, _, _) = model.forward_critic(&cur.critic_obs, n);
        let (mut adv, ret) = compute_gae(
            &rew_buf,
            &val_buf,
            &done_buf,
            &next_vals,
            h,
            n,
            cfg.gamma,
            cfg.gae_lambda,
        );
        normalize_advantages(&mut adv);
        model.obs_norm.update(&obs_buf);

        let mut indices: Vec<usize> = (0..batch_total).collect();
        let (mut pg_s, mut vf_s, mut ent_s, mut kl_s, mut n_mb) = (0.0, 0.0, 0.0, 0.0, 0usize);
        for _ in 0..cfg.epochs {
            rng.shuffle(&mut indices);
            for chunk in indices.chunks(mb) {
                let b = chunk.len();
                let mut m_obs = vec![0.0_f32; b * od];
                let mut m_cobs = vec![0.0_f32; b * cd];
                let mut m_lat = vec![0.0_f32; b * ad];
                let mut m_lp = vec![0.0_f32; b];
                let mut m_adv = vec![0.0_f32; b];
                let mut m_ret = vec![0.0_f32; b];
                for (bi, &idx) in chunk.iter().enumerate() {
                    m_obs[bi * od..(bi + 1) * od]
                        .copy_from_slice(&obs_buf[idx * od..(idx + 1) * od]);
                    m_cobs[bi * cd..(bi + 1) * cd]
                        .copy_from_slice(&cobs_buf[idx * cd..(idx + 1) * cd]);
                    m_lat[bi * ad..(bi + 1) * ad]
                        .copy_from_slice(&lat_buf[idx * ad..(idx + 1) * ad]);
                    m_lp[bi] = lp_buf[idx];
                    m_adv[bi] = adv[idx];
                    m_ret[bi] = ret[idx];
                }
                model.zero_grad();
                let st = model.backward_ppo(
                    &m_obs,
                    &m_cobs,
                    &m_lat,
                    &m_lp,
                    &m_adv,
                    &m_ret,
                    b,
                    cfg.clip_eps,
                    cfg.value_coef,
                    cfg.entropy_coef,
                );
                model.optimizer_step(lr, cfg.weight_decay, cfg.max_grad_norm);
                pg_s += st.pg_loss;
                vf_s += st.vf_loss;
                ent_s += st.entropy;
                kl_s += st.approx_kl;
                n_mb += 1;
            }
        }
        let inv_m = 1.0 / (n_mb.max(1) as f32);
        let kl = kl_s * inv_m;
        if cfg.target_kl > 0.0 {
            if kl > 2.0 * cfg.target_kl {
                lr = (lr * 0.7).max(cfg.min_lr);
            } else if kl < 0.5 * cfg.target_kl {
                lr = (lr * 1.1).min(cfg.max_lr);
            }
        }
        let mean_rew = rew_buf.iter().sum::<f32>() / (batch_total as f32);
        history.push(RolloutMetric {
            rollout: r + 1,
            mean_step_reward: mean_rew,
            pg_loss: pg_s * inv_m,
            vf_loss: vf_s * inv_m,
            est_loss: 0.0,
            sym_loss: 0.0,
            entropy: ent_s * inv_m,
            approx_kl: kl,
            lr,
            wall_ms: tr.elapsed().as_secs_f64() * 1000.0,
        });
    }

    let elapsed_s = t_start.elapsed().as_secs_f64().max(1e-9);
    let total_steps = cfg.rollouts * batch_total;
    Ok(PpoTrainReport {
        arch: "mlp".into(),
        n_envs: n,
        horizon: h,
        rollouts: cfg.rollouts,
        total_env_steps: total_steps,
        total_params: model.num_trainable_params(),
        first_reward: history.first().map(|m| m.mean_step_reward).unwrap_or(0.0),
        last_reward: history.last().map(|m| m.mean_step_reward).unwrap_or(0.0),
        elapsed_s,
        env_steps_per_s: (total_steps as f64) / elapsed_s,
        history,
    })
}

/// Push a batch of latest frames into each env's `[n_envs, history_len, frame_size]` ring buffer.
fn push_history(hist: &mut [f32], frames: &[f32], n_envs: usize, h_len: usize, f_dim: usize) {
    let env_stride = h_len * f_dim;
    for i in 0..n_envs {
        let dst = &mut hist[i * env_stride..(i + 1) * env_stride];
        if h_len > 1 {
            dst.copy_within(f_dim..env_stride, 0);
        }
        dst[(h_len - 1) * f_dim..env_stride].copy_from_slice(&frames[i * f_dim..(i + 1) * f_dim]);
    }
}

fn reset_history_env(hist: &mut [f32], frame: &[f32], env_idx: usize, h_len: usize, f_dim: usize) {
    let env_stride = h_len * f_dim;
    let dst = &mut hist[env_idx * env_stride..(env_idx + 1) * env_stride];
    for t in 0..h_len {
        dst[t * f_dim..(t + 1) * f_dim].copy_from_slice(frame);
    }
}

/// Train an `EstNetActorCritic` (TCN + Estimator + Actor + Z₂ mirror loss) on any `VecRlEnv`.
pub fn train_estnet_ppo<E: VecRlEnv>(
    env: &mut E,
    model: &mut EstNetActorCritic,
    cfg: &PpoConfig,
    mirror_obs: Option<(&[usize], &[f32])>,
    mirror_act: Option<(&[usize], &[f32])>,
) -> Result<PpoTrainReport, String> {
    let t_start = Instant::now();
    let n = env.n_envs();
    let h = cfg.horizon;
    let f = model.frame_size;
    let hl = model.history_len;
    let seq_len = hl * f;
    let cd = env.critic_obs_dim();
    let ed = model.est_dim;
    let ad = env.act_dim();
    let batch_total = h * n;
    let mb = cfg.minibatch_size.max(1).min(batch_total);

    let mut rng = Xoshiro256PlusPlus::from_seed(cfg.seed);
    let mut cur = env.reset_all()?;
    let mut live_hist = vec![0.0_f32; n * seq_len];
    for i in 0..n {
        reset_history_env(&mut live_hist, &cur.obs[i * f..(i + 1) * f], i, hl, f);
    }

    let mut lr = cfg.lr;
    let mut history = Vec::with_capacity(cfg.rollouts);
    for r in 0..cfg.rollouts {
        let tr = Instant::now();
        let mut seq_buf = vec![0.0_f32; batch_total * seq_len];
        let mut cobs_buf = vec![0.0_f32; batch_total * cd];
        let mut est_buf = vec![0.0_f32; batch_total * ed];
        let mut lat_buf = vec![0.0_f32; batch_total * ad];
        let mut lp_buf = vec![0.0_f32; batch_total];
        let mut val_buf = vec![0.0_f32; batch_total];
        let mut rew_buf = vec![0.0_f32; batch_total];
        let mut done_buf = vec![false; batch_total];
        let mut frame_buf = vec![0.0_f32; batch_total * f];

        for t in 0..h {
            let (actions, latents, logps, vals, _) =
                model.sample(&live_hist, &cur.critic_obs, n, &mut rng);
            let off = t * n;
            seq_buf[off * seq_len..(off + n) * seq_len].copy_from_slice(&live_hist);
            frame_buf[off * f..(off + n) * f].copy_from_slice(&cur.obs);
            cobs_buf[off * cd..(off + n) * cd].copy_from_slice(&cur.critic_obs);
            lat_buf[off * ad..(off + n) * ad].copy_from_slice(&latents);
            lp_buf[off..off + n].copy_from_slice(&logps);
            val_buf[off..off + n].copy_from_slice(&vals);

            cur = env.step(&actions)?;
            if cur.est_target.len() == n * ed {
                est_buf[off * ed..(off + n) * ed].copy_from_slice(&cur.est_target);
            }
            rew_buf[off..off + n].copy_from_slice(&cur.rewards);
            done_buf[off..off + n].copy_from_slice(&cur.dones);

            push_history(&mut live_hist, &cur.obs, n, hl, f);
            for i in 0..n {
                if cur.dones[i] {
                    reset_history_env(&mut live_hist, &cur.obs[i * f..(i + 1) * f], i, hl, f);
                }
            }
        }

        let (next_vals, _, _, _, _) = model.forward_critic(&cur.critic_obs, n);
        let (mut adv, ret) = compute_gae(
            &rew_buf,
            &val_buf,
            &done_buf,
            &next_vals,
            h,
            n,
            cfg.gamma,
            cfg.gae_lambda,
        );
        normalize_advantages(&mut adv);
        model.obs_norm.update(&frame_buf);

        let mut indices: Vec<usize> = (0..batch_total).collect();
        let (mut pg_s, mut vf_s, mut est_s, mut sym_s, mut ent_s, mut kl_s, mut n_mb) =
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0usize);
        for _ in 0..cfg.epochs {
            rng.shuffle(&mut indices);
            for chunk in indices.chunks(mb) {
                let b = chunk.len();
                let mut m_seq = vec![0.0_f32; b * seq_len];
                let mut m_cobs = vec![0.0_f32; b * cd];
                let mut m_est = vec![0.0_f32; b * ed];
                let mut m_lat = vec![0.0_f32; b * ad];
                let mut m_lp = vec![0.0_f32; b];
                let mut m_adv = vec![0.0_f32; b];
                let mut m_ret = vec![0.0_f32; b];
                for (bi, &idx) in chunk.iter().enumerate() {
                    m_seq[bi * seq_len..(bi + 1) * seq_len]
                        .copy_from_slice(&seq_buf[idx * seq_len..(idx + 1) * seq_len]);
                    m_cobs[bi * cd..(bi + 1) * cd]
                        .copy_from_slice(&cobs_buf[idx * cd..(idx + 1) * cd]);
                    m_est[bi * ed..(bi + 1) * ed]
                        .copy_from_slice(&est_buf[idx * ed..(idx + 1) * ed]);
                    m_lat[bi * ad..(bi + 1) * ad]
                        .copy_from_slice(&lat_buf[idx * ad..(idx + 1) * ad]);
                    m_lp[bi] = lp_buf[idx];
                    m_adv[bi] = adv[idx];
                    m_ret[bi] = ret[idx];
                }
                model.zero_grad();
                let st = model.backward_ppo(
                    &m_seq,
                    &m_cobs,
                    &m_est,
                    &m_lat,
                    &m_lp,
                    &m_adv,
                    &m_ret,
                    b,
                    cfg.clip_eps,
                    cfg.value_coef,
                    cfg.entropy_coef,
                    cfg.est_coef,
                    cfg.sym_coef,
                    mirror_obs,
                    mirror_act,
                );
                model.optimizer_step(lr, cfg.weight_decay, cfg.max_grad_norm);
                pg_s += st.pg_loss;
                vf_s += st.vf_loss;
                est_s += st.est_loss;
                sym_s += st.sym_loss;
                ent_s += st.entropy;
                kl_s += st.approx_kl;
                n_mb += 1;
            }
        }
        let inv_m = 1.0 / (n_mb.max(1) as f32);
        let kl = kl_s * inv_m;
        if cfg.target_kl > 0.0 {
            if kl > 2.0 * cfg.target_kl {
                lr = (lr * 0.7).max(cfg.min_lr);
            } else if kl < 0.5 * cfg.target_kl {
                lr = (lr * 1.1).min(cfg.max_lr);
            }
        }
        let mean_rew = rew_buf.iter().sum::<f32>() / (batch_total as f32);
        history.push(RolloutMetric {
            rollout: r + 1,
            mean_step_reward: mean_rew,
            pg_loss: pg_s * inv_m,
            vf_loss: vf_s * inv_m,
            est_loss: est_s * inv_m,
            sym_loss: sym_s * inv_m,
            entropy: ent_s * inv_m,
            approx_kl: kl,
            lr,
            wall_ms: tr.elapsed().as_secs_f64() * 1000.0,
        });
    }

    let elapsed_s = t_start.elapsed().as_secs_f64().max(1e-9);
    let total_steps = cfg.rollouts * batch_total;
    Ok(PpoTrainReport {
        arch: "estnet".into(),
        n_envs: n,
        horizon: h,
        rollouts: cfg.rollouts,
        total_env_steps: total_steps,
        total_params: model.num_trainable_params(),
        first_reward: history.first().map(|m| m.mean_step_reward).unwrap_or(0.0),
        last_reward: history.last().map(|m| m.mean_step_reward).unwrap_or(0.0),
        elapsed_s,
        env_steps_per_s: (total_steps as f64) / elapsed_s,
        history,
    })
}
