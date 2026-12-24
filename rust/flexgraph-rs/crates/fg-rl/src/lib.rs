//! `fg-rl`: Pure-Rust zero-Python CPU + NVRTC GPU autograd, PPO trainer, Z₂ equivariance,
//! and SWB1 exporter closed loop for FlexGraph & SerpWorm.

#![allow(clippy::needless_range_loop)]

pub mod cuda_nn;
pub mod env;
pub mod nn;
pub mod ppo;
pub mod rng;
pub mod swb_writer;

pub use cuda_nn::{GpuRlKernels, GpuRlParityReport, RL_NN_CUDA_SRC};
pub use env::{
    v2_71d_mirror_tables, EnvStepOut, Go2VecRlEnv, NewtonV2VecRlEnv, TargetReachVecEnv, VecRlEnv,
    V2_ACT_DIM, V2_CRITIC_DIM, V2_EST_DIM, V2_OBS_DIM,
};
pub use nn::{
    activate_est, activate_est_backward, adamw_step_slices, gaussian_log_prob_and_grad,
    tanh_squashed_log_prob_and_grad, Activation, AdamWState, CausalConv1d, EstNetActorCritic,
    LayerNorm, LayerNormCache, Linear, MlpActorCritic, PpoStepStats, RunningNorm,
};
pub use ppo::{
    compute_gae, train_estnet_ppo, train_mlp_ppo, PpoConfig, PpoTrainReport, RolloutMetric,
};
pub use rng::Xoshiro256PlusPlus;
pub use swb_writer::{
    encode_estnet_swb, encode_mlp_swb, write_estnet_swb, write_mlp_swb, EstNetSwbExportConfig,
    MlpSwbExportConfig, SwbWriteStats,
};

use serde::Serialize;
use serpworm_deploy_rs::{MlpActorModel, PolicyModel, SwbArchive};

/// Report emitted by [`run_rl_selftest`] and `fg-cli rl-check`.
#[derive(Clone, Debug, Serialize)]
pub struct RlCheckReport {
    pub linear_fd_max_rel_err: f32,
    pub layernorm_fd_max_rel_err: f32,
    pub conv1d_fd_max_rel_err: f32,
    pub estnet_fd_max_rel_err: f32,
    pub mlp_swb_max_abs_err: f32,
    pub estnet_swb_max_abs_err: f32,
    pub ppo_toy_first_reward: f32,
    pub ppo_toy_last_reward: f32,
    pub ppo_toy_improved: bool,
    pub gpu_parity: Option<GpuRlParityReport>,
    pub all_ok: bool,
}

fn rel_err(ana: f32, fd: f32) -> f32 {
    let denom = ana.abs().max(fd.abs()).max(1e-3);
    (ana - fd).abs() / denom
}

pub fn run_fd_checks() -> (f32, f32, f32, f32) {
    let eps = 1e-3_f32;
    let mut rng = Xoshiro256PlusPlus::from_seed(123);

    // 1. Linear FD check
    let mut lin = Linear::new(5, 4, 1.0, &mut rng);
    let x: Vec<f32> = (0..3 * 5).map(|_| rng.next_normal_f32()).collect();
    let dy: Vec<f32> = (0..3 * 4).map(|_| rng.next_normal_f32()).collect();
    let _ = lin.backward(&x, &dy, 3);
    let mut lin_err = 0.0_f32;
    for idx in 0..lin.weight.len() {
        let orig = lin.weight[idx];
        lin.weight[idx] = orig + eps;
        let yp: f32 = lin.forward(&x, 3).iter().zip(&dy).map(|(a, b)| a * b).sum();
        lin.weight[idx] = orig - eps;
        let ym: f32 = lin.forward(&x, 3).iter().zip(&dy).map(|(a, b)| a * b).sum();
        lin.weight[idx] = orig;
        lin_err = lin_err.max(rel_err(lin.grad_w[idx], (yp - ym) / (2.0 * eps)));
    }

    // 2. LayerNorm FD check
    let mut ln = LayerNorm::new(6);
    ln.gamma = (0..6).map(|_| 0.7 + 0.6 * rng.next_f32_unit()).collect();
    let lx: Vec<f32> = (0..2 * 6).map(|_| rng.next_normal_f32()).collect();
    let ldy: Vec<f32> = (0..2 * 6).map(|_| rng.next_normal_f32()).collect();
    let (_, lc) = ln.forward(&lx, 2);
    let ldx = ln.backward(&ldy, &lc, 2);
    let mut ln_err = 0.0_f32;
    for idx in 0..lx.len() {
        let mut xp = lx.clone();
        xp[idx] += eps;
        let yp: f32 = ln
            .forward(&xp, 2)
            .0
            .iter()
            .zip(&ldy)
            .map(|(a, b)| a * b)
            .sum();
        xp[idx] -= 2.0 * eps;
        let ym: f32 = ln
            .forward(&xp, 2)
            .0
            .iter()
            .zip(&ldy)
            .map(|(a, b)| a * b)
            .sum();
        ln_err = ln_err.max(rel_err(ldx[idx], (yp - ym) / (2.0 * eps)));
    }

    // 3. CausalConv1d FD check (both channel-major and time-major; strictly linear so eps=1e-2 avoids f32 cancellation)
    let eps_c = 1e-2_f32;
    let mut conv_err = 0.0_f32;
    for ch_major in [false, true] {
        let mut conv = CausalConv1d::new(3, 4, 3, 2, 1.0, &mut rng);
        let cx: Vec<f32> = (0..2 * 7 * 3).map(|_| rng.next_normal_f32()).collect();
        let t_out = conv.out_len(7);
        let cdy: Vec<f32> = (0..2 * t_out * 4).map(|_| rng.next_normal_f32()).collect();
        let cdx = conv.backward(&cx, &cdy, 2, 7, ch_major);
        for idx in 0..conv.weight.len().min(12) {
            let orig = conv.weight[idx];
            conv.weight[idx] = orig + eps_c;
            let yp: f64 = conv
                .forward(&cx, 2, 7, ch_major)
                .iter()
                .zip(&cdy)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
            conv.weight[idx] = orig - eps_c;
            let ym: f64 = conv
                .forward(&cx, 2, 7, ch_major)
                .iter()
                .zip(&cdy)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
            conv.weight[idx] = orig;
            let fd = ((yp - ym) / (2.0 * eps_c as f64)) as f32;
            conv_err = conv_err.max(rel_err(conv.grad_w[idx], fd));
        }
        for idx in 0..cx.len().min(8) {
            let mut xp = cx.clone();
            xp[idx] += eps_c;
            let yp: f64 = conv
                .forward(&xp, 2, 7, ch_major)
                .iter()
                .zip(&cdy)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
            xp[idx] -= 2.0 * eps_c;
            let ym: f64 = conv
                .forward(&xp, 2, 7, ch_major)
                .iter()
                .zip(&cdy)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
            let fd = ((yp - ym) / (2.0 * eps_c as f64)) as f32;
            conv_err = conv_err.max(rel_err(cdx[idx], fd));
        }
    }

    // 4. EstNet end-to-end FD check on actor + est_fc6 + TCNs (ratio=1.0 unclipped; est detached from actor)
    let mut est_net = EstNetActorCritic::new(5, 8, 3, 7, 6, 4, 4, 4, 4, 8, 8, 8, 8, 3.0, 0.5, 9);
    let seq: Vec<f32> = (0..2 * 8 * 5)
        .map(|_| rng.next_normal_f32() * 0.5)
        .collect();
    let cobs: Vec<f32> = (0..2 * 6).map(|_| rng.next_normal_f32()).collect();
    let etgt: Vec<f32> = (0..2 * 7).map(|_| rng.next_f32_unit()).collect();
    let lat: Vec<f32> = (0..2 * 3).map(|_| rng.next_normal_f32() * 0.3).collect();
    let (init_means, _, _) = est_net.forward_actor_est(&seq, 2);
    let old_lp: Vec<f32> = (0..2)
        .map(|bi| {
            let mut lp = 0.0_f64;
            for j in 0..3 {
                lp += tanh_squashed_log_prob_and_grad(
                    init_means[bi * 3 + j],
                    est_net.logstd[j],
                    lat[bi * 3 + j],
                )
                .0;
            }
            lp as f32
        })
        .collect();
    let adv = vec![0.8_f32, -0.5_f32];
    let ret = vec![0.4_f32, -0.2_f32];
    est_net.zero_grad();
    let _ = est_net.backward_ppo(
        &seq, &cobs, &etgt, &lat, &old_lp, &adv, &ret, 2, 0.2, 0.5, 0.01, 1.0, 0.0, None, None,
    );
    let eval_actor_loss = |m: &EstNetActorCritic| -> f64 {
        let (means, _, _) = m.forward_actor_est(&seq, 2);
        let mut loss = 0.0_f64;
        let inv_b = 0.5_f64;
        for bi in 0..2 {
            let mut new_lp = 0.0_f64;
            for j in 0..3 {
                new_lp += tanh_squashed_log_prob_and_grad(
                    means[bi * 3 + j],
                    m.logstd[j],
                    lat[bi * 3 + j],
                )
                .0;
            }
            let ratio = ((new_lp - old_lp[bi] as f64).clamp(-20.0, 20.0)).exp();
            let a = adv[bi] as f64;
            let surr1 = ratio * a;
            let surr2 = ratio.clamp(0.8, 1.2) * a;
            loss -= surr1.min(surr2) * inv_b;
        }
        loss
    };
    let eval_est_loss = |m: &EstNetActorCritic| -> f64 {
        let (_, est_pred, _) = m.forward_actor_est(&seq, 2);
        let mut loss = 0.0_f64;
        let inv_b = 0.5_f64;
        for bi in 0..2 {
            for k in 0..7 {
                let e = (est_pred[bi * 7 + k] - etgt[bi * 7 + k]) as f64;
                loss += 0.5 * e * e * inv_b / 7.0;
            }
        }
        loss
    };
    let mut est_err = 0.0_f32;
    let eps_e = 5e-3_f32;
    for idx in [0usize, 3, 7] {
        let orig = est_net.act_fc6.weight[idx];
        est_net.act_fc6.weight[idx] = orig + eps_e;
        let lp = eval_actor_loss(&est_net);
        est_net.act_fc6.weight[idx] = orig - eps_e;
        let lm = eval_actor_loss(&est_net);
        est_net.act_fc6.weight[idx] = orig;
        let fd = ((lp - lm) / (2.0 * eps_e as f64)) as f32;
        est_err = est_err.max(rel_err(est_net.act_fc6.grad_w[idx], fd));
    }
    for idx in [0usize, 10, 21] {
        let orig = est_net.est_fc6.weight[idx];
        est_net.est_fc6.weight[idx] = orig + eps_e;
        let lp = eval_est_loss(&est_net);
        est_net.est_fc6.weight[idx] = orig - eps_e;
        let lm = eval_est_loss(&est_net);
        est_net.est_fc6.weight[idx] = orig;
        let fd = ((lp - lm) / (2.0 * eps_e as f64)) as f32;
        est_err = est_err.max(rel_err(est_net.est_fc6.grad_w[idx], fd));
    }
    for idx in [0usize, 4, 9] {
        let orig = est_net.act_tcn_0.weight[idx];
        est_net.act_tcn_0.weight[idx] = orig + eps_e;
        let lp = eval_actor_loss(&est_net);
        est_net.act_tcn_0.weight[idx] = orig - eps_e;
        let lm = eval_actor_loss(&est_net);
        est_net.act_tcn_0.weight[idx] = orig;
        let fd = ((lp - lm) / (2.0 * eps_e as f64)) as f32;
        est_err = est_err.max(rel_err(est_net.act_tcn_0.grad_w[idx], fd));
    }
    for idx in [0usize, 4, 9] {
        let orig = est_net.est_tcn_0.weight[idx];
        est_net.est_tcn_0.weight[idx] = orig + eps_e;
        let lp = eval_est_loss(&est_net);
        est_net.est_tcn_0.weight[idx] = orig - eps_e;
        let lm = eval_est_loss(&est_net);
        est_net.est_tcn_0.weight[idx] = orig;
        let fd = ((lp - lm) / (2.0 * eps_e as f64)) as f32;
        est_err = est_err.max(rel_err(est_net.est_tcn_0.grad_w[idx], fd));
    }

    (lin_err, ln_err, conv_err, est_err)
}

pub fn run_swb_roundtrip_checks() -> Result<(f32, f32), String> {
    let mut rng = Xoshiro256PlusPlus::from_seed(321);

    // 1. MlpActorCritic -> SWB1 -> serpworm_deploy_rs::MlpActorModel
    let mut mlp = MlpActorCritic::new(12, 12, 4, vec![32, 32], Activation::Elu(1.0), true, 0.5, 11);
    let sample_obs: Vec<f32> = (0..16 * 12).map(|_| rng.next_normal_f32()).collect();
    mlp.obs_norm.update(&sample_obs);
    let cfg_m = MlpSwbExportConfig::for_generic("test_mlp", 4);
    let (mlp_bytes, _) = encode_mlp_swb(&mlp, &cfg_m)?;
    let mlp_arc = SwbArchive::from_bytes(&mlp_bytes)?;
    let mlp_rt = MlpActorModel::from_swb(&mlp_arc)?;
    let mut mlp_ws = mlp_rt.new_workspace();
    let test_obs = &sample_obs[..12];
    let ref_act = mlp.act_deterministic(test_obs, 1);
    let mut out_m = vec![0.0_f32; 4];
    mlp_rt.infer(test_obs, &mut mlp_ws, &mut out_m);
    let mut mlp_err = 0.0_f32;
    for j in 0..4 {
        mlp_err = mlp_err.max((ref_act[j] - out_m[j]).abs());
    }

    // 2. EstNetActorCritic -> SWB1 -> serpworm_deploy_rs::PolicyModel::from_swb
    let mut est = EstNetActorCritic::default_v2(71, 24, 17, 7, 128, 22);
    let frames: Vec<f32> = (0..4 * 71).map(|_| rng.next_normal_f32() * 0.4).collect();
    est.obs_norm.update(&frames);
    let seq: Vec<f32> = (0..24 * 71).map(|_| rng.next_normal_f32() * 0.4).collect();
    let cfg_e = EstNetSwbExportConfig::default();
    let (est_bytes, _) = encode_estnet_swb(&est, &cfg_e)?;
    let est_arc = SwbArchive::from_bytes(&est_bytes)?;
    let est_rt = PolicyModel::from_swb(&est_arc)?;
    let mut est_ws = est_rt.new_workspace();
    let (ref_e_act, ref_e_est) = est.act_deterministic(&seq, 1);
    let out_e = est_rt.infer(&seq, &mut est_ws);
    let mut est_err = 0.0_f32;
    for j in 0..17 {
        est_err = est_err.max((ref_e_act[j] - out_e.action[j]).abs());
    }
    for k in 0..7 {
        est_err = est_err.max((ref_e_est[k] - out_e.est[k]).abs());
    }
    Ok((mlp_err, est_err))
}

pub fn run_rl_selftest(check_gpu: bool) -> Result<RlCheckReport, String> {
    let (lin_e, ln_e, conv_e, est_e) = run_fd_checks();
    let (mlp_swb_e, est_swb_e) = run_swb_roundtrip_checks()?;

    // End-to-end PPO convergence proof on TargetReachVecEnv
    let mut env = TargetReachVecEnv::new(32, 4, 40, 1);
    let mut model = MlpActorCritic::new(8, 8, 4, vec![32, 32], Activation::Tanh, true, 0.6, 5);
    let cfg = PpoConfig {
        horizon: 32,
        rollouts: 25,
        epochs: 4,
        minibatch_size: 128,
        lr: 2e-3,
        max_lr: 5e-3,
        entropy_coef: 0.001,
        ..Default::default()
    };
    let rep = train_mlp_ppo(&mut env, &mut model, &cfg)?;
    let improved = rep.last_reward > rep.first_reward + 0.5;

    let gpu_parity = if check_gpu {
        let k = GpuRlKernels::init(0)?;
        Some(k.verify_parity_vs_cpu()?)
    } else {
        None
    };
    let gpu_ok = gpu_parity.as_ref().is_none_or(|g| g.all_ok);
    let all_ok = lin_e < 5e-3
        && ln_e < 1e-2
        && conv_e < 5e-3
        && est_e < 5e-2
        && mlp_swb_e < 1e-5
        && est_swb_e < 1e-5
        && improved
        && gpu_ok;

    Ok(RlCheckReport {
        linear_fd_max_rel_err: lin_e,
        layernorm_fd_max_rel_err: ln_e,
        conv1d_fd_max_rel_err: conv_e,
        estnet_fd_max_rel_err: est_e,
        mlp_swb_max_abs_err: mlp_swb_e,
        estnet_swb_max_abs_err: est_swb_e,
        ppo_toy_first_reward: rep.first_reward,
        ppo_toy_last_reward: rep.last_reward,
        ppo_toy_improved: improved,
        gpu_parity,
        all_ok,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_autograd_fd_and_swb_roundtrip() {
        let (lin_e, ln_e, conv_e, est_e) = run_fd_checks();
        assert!(lin_e < 5e-3, "linear fd err {lin_e}");
        assert!(ln_e < 1e-2, "layernorm fd err {ln_e}");
        assert!(conv_e < 5e-3, "conv1d fd err {conv_e}");
        assert!(est_e < 5e-2, "estnet fd err {est_e}");
        let (mlp_e, est_swb_e) = run_swb_roundtrip_checks().expect("swb roundtrip");
        assert!(mlp_e < 1e-5, "mlp swb err {mlp_e}");
        assert!(est_swb_e < 1e-5, "estnet swb err {est_swb_e}");
    }

    #[test]
    fn test_ppo_converges_on_target_reach() {
        let mut env = TargetReachVecEnv::new(32, 4, 40, 1);
        let mut model = MlpActorCritic::new(8, 8, 4, vec![32, 32], Activation::Tanh, true, 0.6, 5);
        let cfg = PpoConfig {
            horizon: 32,
            rollouts: 25,
            epochs: 4,
            minibatch_size: 128,
            lr: 2e-3,
            max_lr: 5e-3,
            entropy_coef: 0.001,
            ..Default::default()
        };
        let rep = train_mlp_ppo(&mut env, &mut model, &cfg).expect("ppo train");
        assert!(
            rep.last_reward > rep.first_reward + 0.5,
            "expected convergence: {} -> {}",
            rep.first_reward,
            rep.last_reward
        );
    }

    #[test]
    fn test_go2_and_v2_ppo_smoke_and_swb_export() {
        let mut go2 = Go2VecRlEnv::new(4, 30).expect("go2 env");
        let mut gm = MlpActorCritic::new(
            go2.obs_dim(),
            go2.critic_obs_dim(),
            go2.act_dim(),
            vec![64, 64],
            Activation::Elu(1.0),
            false,
            0.5,
            1,
        );
        let cfg = PpoConfig {
            horizon: 8,
            rollouts: 2,
            epochs: 2,
            minibatch_size: 16,
            ..Default::default()
        };
        let gr = train_mlp_ppo(&mut go2, &mut gm, &cfg).expect("go2 ppo");
        assert!(gr.last_reward.is_finite());
        let (gb, _) =
            encode_mlp_swb(&gm, &MlpSwbExportConfig::for_go2(go2.act_dim())).expect("go2 swb");
        SwbArchive::from_bytes(&gb).expect("go2 swb load");

        let mut v2 =
            NewtonV2VecRlEnv::new(2, fg_solver::NewtonV2TerrainPreset::RigidFloor, 0.02, 20)
                .expect("v2 env");
        let mut em = EstNetActorCritic::default_v2(
            v2.obs_dim(),
            24,
            v2.act_dim(),
            v2.est_dim(),
            v2.critic_obs_dim(),
            2,
        );
        let (op, os, ap, asgn) = v2_71d_mirror_tables();
        let vcfg = PpoConfig {
            horizon: 4,
            rollouts: 1,
            epochs: 1,
            minibatch_size: 4,
            ..Default::default()
        };
        let vr = train_estnet_ppo(
            &mut v2,
            &mut em,
            &vcfg,
            Some((&op, &os)),
            Some((&ap, &asgn)),
        )
        .expect("v2 ppo");
        assert!(vr.last_reward.is_finite());
        let (vb, _) = encode_estnet_swb(&em, &EstNetSwbExportConfig::default()).expect("v2 swb");
        SwbArchive::from_bytes(&vb).expect("v2 swb load");
    }
}
