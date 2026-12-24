"""Unified Track-B 6-segment PPO trainer for EstNet (60D/77D/81D), HIM-DreamWaQ, and FlexWM.

Implements exact Symmetry Considerations (Mittal et al., ICRA 2024, Eq. 6) by reusing the
original rollout log-probability as the PPO importance-ratio denominator for mirrored samples,
3-stage curriculum across all 10 regimes of ``V2ThesisEnv``, and periodic exact-FP64 evaluation.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from serpworm.rl.him_dreamwaq import HIMDreamWaQActorCritic, HIMDreamWaQConfig, adaboot_prob
from serpworm.rl.models import ProprioceptiveEstimatorActorCritic
from serpworm.rl.ppo import advantages, write_json
from serpworm.rl.world_model import (
    ProprioWorldModelActorCritic,
    WorldFeatureCache,
    WorldModelConfig,
    build_autonomous_model_from_ckpt,
    extract_valid_sequence_chunks,
    mirror_world_model_chunks,
)
from serpworm.thesis_v2.env import V2ThesisEnv
from serpworm.thesis_v2.eval import run_quick_fp64_eval
from serpworm.thesis_v2.obs import ACTION_DIM, EST_DIM, PRIVILEGED_DIM, get_frame_dim, get_v2_thesis_mirror_tables
from serpworm.thesis_v2.spec import V2ThesisTaskConfig

__all__ = ['V2ThesisTrainConfig', 'train_v2_thesis', 'save_v2_thesis_ckpt', 'main']


@dataclass
class V2ThesisTrainConfig:
    arch: str = 'estnet'              # 'estnet' | 'him_dreamwaq' | 'flexwm'
    out_dir: str = 'runs/paper_track_b/debug_estnet'
    device: str = 'cuda'
    plate_solver: str = 'rom_hyper'   # 'rom_hyper' | 'fused_cuda' | 'segment_lu'
    cuda_graph: bool = False
    amp_bf16: bool = True

    include_q_err: bool = True
    include_path_obs: bool = False
    wood_calibrated: bool = False
    history_len: int = 24
    policy_dt_s: float = 0.06
    episode_seconds: float = 20.0

    envs: int = 512
    horizon: int = 48
    rollouts: int = 200
    epochs: int = 4
    minibatches: int = 16
    lr: float = 4e-4
    min_lr: float = 6e-5
    max_lr: float = 1e-3
    target_kl: float = 0.015
    gamma: float = 0.992
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    est_coef: float = 1.0
    sym_coef: float = 0.05
    entropy_coef: float = 0.003
    max_grad_norm: float = 0.8
    initial_std: float = 0.45
    stage_std_floor: float = 0.22
    symmetry_aug: bool = True

    # Curriculum thresholds (1-indexed rollouts)
    stage2_rollout: int = 30
    stage3_rollout: int = 80
    init_stage: int = 1

    # HIM-DreamWaQ specific
    him_lr: float = 5e-4
    him_epochs: int = 2
    him_mb_size: int = 512

    # FlexWM specific (K=16 @ 0.06s = 0.96s ~ 1.0s future prediction)
    wm_horizon: int = 16
    plan_horizon: int = 3
    moe_experts: int = 4
    wm_lr: float = 5e-4
    wm_epochs: int = 2
    wm_chunks: int = 4096
    wm_mb_size: int = 256
    moe_bal_coef: float = 2e-3
    moe_z2_coef: float = 0.05

    eval_every: int = 25
    save_every: int = 10
    eval_duration_s: float = 8.0
    init_ckpt: str | None = None
    seed: int = 42


def _build_model(cfg: V2ThesisTrainConfig, frame_size: int, device: torch.device) -> nn.Module:
    if cfg.init_ckpt is not None:
        ckpt = torch.load(Path(cfg.init_ckpt), map_location=device, weights_only=False)
        model = build_autonomous_model_from_ckpt(ckpt, device=device)
        return model
    arch = cfg.arch.lower()
    if arch == 'estnet':
        return ProprioceptiveEstimatorActorCritic(
            frame_size=frame_size,
            history_len=cfg.history_len,
            privileged_size=PRIVILEGED_DIM,
            est_size=EST_DIM,
            action_size=ACTION_DIM,
            initial_std=cfg.initial_std,
        ).to(device)
    if arch == 'him_dreamwaq':
        hcfg = HIMDreamWaQConfig(est_coef=cfg.est_coef)
        return HIMDreamWaQActorCritic(
            frame_size=frame_size,
            history_len=cfg.history_len,
            privileged_size=PRIVILEGED_DIM,
            est_size=EST_DIM,
            action_size=ACTION_DIM,
            initial_std=cfg.initial_std,
            config=hcfg,
        ).to(device)
    if arch == 'flexwm':
        wcfg = WorldModelConfig(
            cmd_dim=7 if cfg.include_path_obs else 3,
            imagine_horizon=int(cfg.wm_horizon),
            plan_horizon=int(cfg.plan_horizon),
            num_experts=int(cfg.moe_experts),
            moe_bal_coef=float(cfg.moe_bal_coef),
            moe_z2_coef=float(cfg.moe_z2_coef),
        )
        return ProprioWorldModelActorCritic(
            frame_size=frame_size,
            history_len=cfg.history_len,
            privileged_size=PRIVILEGED_DIM,
            est_size=EST_DIM,
            action_size=ACTION_DIM,
            initial_std=cfg.initial_std,
            config=wcfg,
        ).to(device)
    raise ValueError(f'Unknown arch {cfg.arch!r}; expected estnet | him_dreamwaq | flexwm')


def save_v2_thesis_ckpt(
    path: Path,
    model: nn.Module,
    cfg: V2ThesisTrainConfig,
    task: V2ThesisTaskConfig,
    rollout: int,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    frame_size = get_frame_dim(include_q_err=cfg.include_q_err, include_path_obs=cfg.include_path_obs)
    payload: dict[str, Any] = {
        'schema': 'v2_thesis_track_b_v1',
        'robot_model': 'integrated_head_v2',
        'arch': cfg.arch.lower(),
        'frame_size': frame_size,
        'history_len': int(cfg.history_len),
        'privileged_size': PRIVILEGED_DIM,
        'est_size': EST_DIM,
        'action_size': ACTION_DIM,
        'include_q_err': bool(cfg.include_q_err),
        'include_path_obs': bool(cfg.include_path_obs),
        'wood_calibrated': bool(cfg.wood_calibrated),
        'rollout': int(rollout),
        'seed': int(cfg.seed),
        'task': asdict(task),
        'model': model.state_dict(),
    }
    if isinstance(model, ProprioWorldModelActorCritic):
        payload['wm_config'] = asdict(model.cfg)
    elif isinstance(model, HIMDreamWaQActorCritic):
        payload['him_config'] = asdict(model.cfg)
    if optimizer is not None:
        payload['optimizer'] = optimizer.state_dict()
    if extra is not None:
        payload.update(extra)
    tmp = path.with_suffix('.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def _eval_actor_critic(
    model: nn.Module,
    obs_in: torch.Tensor,
    priv_in: torch.Tensor,
    lat_in: torch.Tensor,
    wc_in: WorldFeatureCache | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Unified evaluation returning ``(logp, entropy, value, det_mu, est_pred, router_w)``."""
    if isinstance(model, ProprioWorldModelActorCritic):
        assert wc_in is not None
        logp, ent, val, loc, _std, est_p, router_w = model.evaluate_from_world_cache(obs_in, priv_in, lat_in, wc_in)
        return logp, ent, val, loc.tanh(), est_p, router_w
    logp, ent, val, det_mu, est_p = model.evaluate_full(obs_in, priv_in, lat_in)
    return logp, ent, val, det_mu, est_p, None


def train_v2_thesis(cfg: V2ThesisTrainConfig) -> dict[str, Any]:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(cfg.device if (cfg.device != 'cuda' or torch.cuda.is_available()) else 'cpu')
    solver = cfg.plate_solver
    if dev.type != 'cuda' and solver in ('rom_hyper', 'fused_cuda'):
        solver = 'segment_lu'
    torch.manual_seed(int(cfg.seed))
    if dev.type == 'cuda':
        torch.cuda.manual_seed_all(int(cfg.seed))

    frame_size = get_frame_dim(include_q_err=cfg.include_q_err, include_path_obs=cfg.include_path_obs)
    task = V2ThesisTaskConfig(
        policy_dt_s=cfg.policy_dt_s,
        episode_seconds=cfg.episode_seconds,
        history_len=cfg.history_len,
        include_q_err=cfg.include_q_err,
        include_path_obs=cfg.include_path_obs,
        stage=cfg.init_stage,
        dr_scale=0.35 if cfg.init_stage == 1 else (0.65 if cfg.init_stage == 2 else 1.0),
        domain_rand=True,
        noise=True,
        wood_calibrated=cfg.wood_calibrated,
    )
    env = V2ThesisEnv(
        n=cfg.envs,
        task=task,
        device=dev,
        plate_solver=solver,
        cuda_graph=cfg.cuda_graph,
        seed=cfg.seed,
    )
    obs, priv, est_tgt = env.reset()

    model = _build_model(cfg, frame_size, dev)
    is_flexwm = isinstance(model, ProprioWorldModelActorCritic)
    is_him = isinstance(model, HIMDreamWaQActorCritic)

    if is_flexwm:
        assert isinstance(model, ProprioWorldModelActorCritic)
        ppo_params = model.policy_parameters()
        wm_params = model.world_model_parameters()
        optimizer = torch.optim.Adam(ppo_params, lr=cfg.lr, eps=1e-5)
        wm_optimizer: torch.optim.Optimizer | None = torch.optim.Adam(wm_params, lr=cfg.wm_lr, eps=1e-5)
        him_optimizer: torch.optim.Optimizer | None = None
    elif is_him:
        assert isinstance(model, HIMDreamWaQActorCritic)
        # Share obs_norm/priv_norm safely; optimize full network for PPO and aux heads in dedicated pass
        ppo_params = list(model.parameters())
        optimizer = torch.optim.Adam(ppo_params, lr=cfg.lr, eps=1e-5)
        wm_optimizer = None
        him_aux_params = [
            p for name, p in model.named_parameters()
            if p.requires_grad and (
                name.startswith(('context_tcn', 'cenet_trunk', 'est_head', 'z_mu_head', 'z_logvar_head', 'obs_decoder', 'him_'))
            )
        ]
        him_optimizer = torch.optim.Adam(him_aux_params, lr=cfg.him_lr, eps=1e-5)
    else:
        ppo_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(ppo_params, lr=cfg.lr, eps=1e-5)
        wm_optimizer = None
        him_optimizer = None

    use_amp = bool(cfg.amp_bf16 and dev.type == 'cuda')
    amp_ctx = (lambda: torch.amp.autocast('cuda', dtype=torch.bfloat16)) if use_amp else nullcontext

    _, _, _, _, _, lat_p, lat_s = get_v2_thesis_mirror_tables(
        dev, include_q_err=cfg.include_q_err, include_path_obs=cfg.include_path_obs
    )

    h_len, n_envs = int(cfg.horizon), int(cfg.envs)
    base_b = h_len * n_envs
    mb_size = max(16, base_b // max(1, int(cfg.minibatches)))

    # Rollout buffers
    obs_buf = torch.empty((h_len, n_envs, cfg.history_len, frame_size), device=dev, dtype=torch.float32)
    next_obs_buf = torch.empty((h_len, n_envs, frame_size), device=dev, dtype=torch.float32) if is_him else None
    priv_buf = torch.empty((h_len, n_envs, PRIVILEGED_DIM), device=dev, dtype=torch.float32)
    est_buf = torch.empty((h_len, n_envs, EST_DIM), device=dev, dtype=torch.float32)
    lat_buf = torch.empty((h_len, n_envs, ACTION_DIM), device=dev, dtype=torch.float32)
    act_buf = torch.empty((h_len, n_envs, ACTION_DIM), device=dev, dtype=torch.float32) if (is_flexwm or is_him) else None
    mu_buf = torch.empty((h_len, n_envs, ACTION_DIM), device=dev, dtype=torch.float32) if is_flexwm else None
    risk_buf = torch.empty((h_len, n_envs, 3), device=dev, dtype=torch.float32) if is_flexwm else None
    next_risk_buf = torch.empty((h_len, n_envs, 3), device=dev, dtype=torch.float32) if is_flexwm else None
    rew_buf = torch.empty((h_len, n_envs), device=dev, dtype=torch.float32)
    val_buf = torch.empty((h_len, n_envs), device=dev, dtype=torch.float32)
    nval_buf = torch.empty((h_len, n_envs), device=dev, dtype=torch.float32)
    term_buf = torch.empty((h_len, n_envs), device=dev, dtype=torch.bool)
    trunc_buf = torch.empty((h_len, n_envs), device=dev, dtype=torch.bool)
    old_lp_buf = torch.empty((h_len, n_envs), device=dev, dtype=torch.float32)

    ep_ret_running = torch.zeros(n_envs, device=dev, dtype=torch.float32)
    cur_risk = torch.zeros((n_envs, 3), device=dev, dtype=torch.float32) if is_flexwm else None

    write_json(
        out_dir / 'config.json',
        {
            'train_config': asdict(cfg),
            'effective_solver': solver,
            'frame_size': frame_size,
            'device': str(dev),
        },
    )

    current_lr = float(cfg.lr)
    best_score = -1e9
    history: list[dict[str, Any]] = []
    t_start = time.monotonic()

    for rollout in range(1, int(cfg.rollouts) + 1):
        # 3-stage curriculum
        prev_stage = env.stage
        if cfg.stage3_rollout > 0 and rollout >= cfg.stage3_rollout and env.stage < 3:
            env.set_stage(3, dr_scale=0.50)
        elif cfg.stage2_rollout > 0 and rollout >= cfg.stage2_rollout and env.stage < 2:
            env.set_stage(2, dr_scale=0.65)
        if env.stage >= 3:
            ramp = min(1.0, 0.50 + 0.50 * max(0, rollout - max(1, cfg.stage3_rollout)) / 20.0)
            env.set_dr_scale(ramp)
        if env.stage > prev_stage and cfg.stage_std_floor > 0.0:
            model.logstd.data.clamp_min_(math.log(cfg.stage_std_floor))

        progress = min(1.0, max(0.0, (rollout - 1) / max(1, int(cfg.rollouts) - 1)))
        ent_coef = cfg.entropy_coef * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * progress)))

        t0 = time.monotonic()
        completed_ep_rets: list[float] = []
        vx_acc = 0.0
        cot_acc = 0.0
        fail_cnt = 0

        model.eval()
        with torch.no_grad():
            for t in range(h_len):
                model.obs_norm.update(obs[:, -1, :])
                model.priv_norm.update(priv)
                with amp_ctx():
                    if is_flexwm:
                        assert isinstance(model, ProprioWorldModelActorCritic)
                        act, lat, lp, val, det_act = model.sample_with_mean(obs, priv)
                    else:
                        act, lat, lp, val = model.sample(obs, priv)
                        det_act = None
                act_f = act.float()
                nobs, npriv, nest, rew, done, info = env.step(act_f, auto_reset=False)
                term = info['failed'].bool()
                trunc = info['timeout'].bool() & (~term)

                obs_buf[t] = obs
                if next_obs_buf is not None:
                    next_obs_buf[t] = nobs[:, -1, :]
                priv_buf[t] = priv
                est_buf[t] = est_tgt
                lat_buf[t] = lat.float()
                old_lp_buf[t] = lp.float()
                if act_buf is not None:
                    act_buf[t] = act_f
                if mu_buf is not None and det_act is not None:
                    mu_buf[t] = det_act.float()
                if risk_buf is not None and next_risk_buf is not None and cur_risk is not None:
                    risk_buf[t] = cur_risk
                    nr = info['risk_targets'].float()
                    next_risk_buf[t] = nr
                    cur_risk = torch.where(done[:, None], torch.zeros_like(nr), nr)
                rew_buf[t] = rew.float()
                val_buf[t] = val.float()
                term_buf[t] = term
                trunc_buf[t] = trunc

                ep_ret_running += rew.float()
                vx_acc += float(info['vx_cm_s'].float().mean().item())
                cot_acc += float(info['cot'].float().mean().item())
                fail_cnt += int(term.sum().item())

                if bool(done.any()):
                    completed_ep_rets.extend(ep_ret_running[done].cpu().tolist())
                    ep_ret_running[done] = 0.0
                    # Exact terminal bootstrap value before reset (trunc & ~term)
                    with amp_ctx():
                        v_term = model.value(nobs[done], npriv[done]).float()
                    nv_row = torch.zeros(n_envs, device=dev, dtype=torch.float32)
                    nv_row[done] = torch.where(trunc[done], v_term, torch.zeros_like(v_term))
                    nval_buf[t] = nv_row
                    obs, priv, est_tgt = env.reset(done)
                else:
                    nval_buf[t].zero_()
                    obs, priv, est_tgt = nobs, npriv, nest

            # Exact GAE bootstrap
            done_all = term_buf | trunc_buf
            if h_len > 1:
                nval_buf[:-1] = torch.where(done_all[:-1], nval_buf[:-1], val_buf[1:])
            with amp_ctx():
                last_val = model.value(obs, priv).float()
            nval_buf[-1] = torch.where(done_all[-1], nval_buf[-1], last_val)
            adv, ret = advantages(rew_buf, val_buf, nval_buf, term_buf, trunc_buf, cfg.gamma, cfg.gae_lambda)
            adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)

        t_sim = time.monotonic() - t0
        t_opt0 = time.monotonic()

        # Flatten buffers
        f_obs = obs_buf.reshape(base_b, cfg.history_len, frame_size)
        f_priv = priv_buf.reshape(base_b, PRIVILEGED_DIM)
        f_est = est_buf.reshape(base_b, EST_DIM)
        f_lat = lat_buf.reshape(base_b, ACTION_DIM)
        f_old_lp = old_lp_buf.reshape(base_b)
        f_val = val_buf.reshape(base_b)
        f_adv = adv.reshape(base_b)
        f_ret = ret.reshape(base_b)

        if cfg.symmetry_aug:
            m_obs, m_priv, m_est, m_lat = env.mirror_batch(f_obs, f_priv, f_est, f_lat)
            with torch.no_grad():
                model.obs_norm.update(m_obs[:, -1, :])
                model.priv_norm.update(m_priv)
                f_val_m = torch.empty(base_b, device=dev, dtype=torch.float32)
                for s0 in range(0, base_b, max(64, mb_size)):
                    s1 = min(base_b, s0 + max(64, mb_size))
                    with amp_ctx():
                        f_val_m[s0:s1] = model.value(m_obs[s0:s1], m_priv[s0:s1]).float()
        else:
            m_obs = m_priv = m_est = m_lat = f_val_m = None

        # Precompute detached world features for FlexWM once per rollout
        wc_orig_list: list[WorldFeatureCache] | None = None
        wc_mirr_list: list[WorldFeatureCache] | None = None
        if is_flexwm:
            assert isinstance(model, ProprioWorldModelActorCritic)
            c_chunks_o, c_chunks_m = [], []
            with torch.no_grad(), amp_ctx():
                for s0 in range(0, base_b, max(64, mb_size)):
                    s1 = min(base_b, s0 + max(64, mb_size))
                    c_chunks_o.append(model.cache_world_features(f_obs[s0:s1]))
                    if cfg.symmetry_aug and m_obs is not None:
                        c_chunks_m.append(model.cache_world_features(m_obs[s0:s1]))
            wc_o_all = WorldFeatureCache(*(torch.cat([c[i] for c in c_chunks_o], dim=0) for i in range(6)))
            wc_m_all = (
                WorldFeatureCache(*(torch.cat([c[i] for c in c_chunks_m], dim=0) for i in range(6)))
                if (cfg.symmetry_aug and c_chunks_m)
                else None
            )
            wc_orig_list = [wc_o_all]
            wc_mirr_list = [wc_m_all] if wc_m_all is not None else None

        # PPO epochs (Exact ICRA 2024 Eq. 6 denominator: reuse f_old_lp for mirrored samples!)
        model.train()
        kl_acc = 0.0
        pol_acc = 0.0
        val_acc = 0.0
        est_acc = 0.0
        sym_acc = 0.0
        opt_steps = 0
        stop_early = False

        for ep in range(int(cfg.epochs)):
            perm = torch.randperm(base_b, device=dev)
            ep_kl_sum = 0.0
            ep_kl_n = 0
            for s0 in range(0, base_b, mb_size):
                sub = perm[s0 : s0 + mb_size]
                k = int(sub.shape[0])
                ob_s, pr_s, es_s, la_s = f_obs[sub], f_priv[sub], f_est[sub], f_lat[sub]
                adv_s, ret_s, olp_s, ov_s = f_adv[sub], f_ret[sub], f_old_lp[sub], f_val[sub]

                if cfg.symmetry_aug and m_obs is not None and m_priv is not None and m_est is not None and m_lat is not None and f_val_m is not None:
                    obs_in = torch.cat((ob_s, m_obs[sub]), dim=0)
                    priv_in = torch.cat((pr_s, m_priv[sub]), dim=0)
                    est_in = torch.cat((es_s, m_est[sub]), dim=0)
                    lat_in = torch.cat((la_s, m_lat[sub]), dim=0)
                    adv_in = torch.cat((adv_s, adv_s), dim=0)
                    ret_in = torch.cat((ret_s, ret_s), dim=0)
                    # Exact Symmetry Considerations Eq. 6: keep original rollout old_logp as denominator!
                    olp_in = torch.cat((olp_s, olp_s), dim=0)
                    ov_in = torch.cat((ov_s, f_val_m[sub]), dim=0)
                    wc_in = (
                        WorldFeatureCache(*(
                            torch.cat((wc_orig_list[0][i][sub], wc_mirr_list[0][i][sub]), dim=0)
                            for i in range(6)
                        ))
                        if (is_flexwm and wc_orig_list is not None and wc_mirr_list is not None)
                        else None
                    )
                else:
                    obs_in, priv_in, est_in, lat_in = ob_s, pr_s, es_s, la_s
                    adv_in, ret_in, olp_in, ov_in = adv_s, ret_s, olp_s, ov_s
                    wc_in = (
                        wc_orig_list[0].index_select(sub)
                        if (is_flexwm and wc_orig_list is not None)
                        else None
                    )

                with amp_ctx():
                    lp_new, ent, v_new, det_mu, est_p, router_w = _eval_actor_critic(
                        model, obs_in, priv_in, lat_in, wc_in
                    )
                log_ratio = (lp_new.float() - olp_in).clamp(-10.0, 10.0)
                ratio = log_ratio.exp()
                surr1 = ratio * adv_in
                surr2 = ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_in
                pol_loss = -torch.minimum(surr1, surr2).mean()

                v_clip = ov_in + (v_new.float() - ov_in).clamp(-cfg.clip_eps, cfg.clip_eps)
                val_loss = 0.5 * torch.maximum((v_new.float() - ret_in).square(), (v_clip - ret_in).square()).mean()
                ent_loss = -ent_coef * ent.float().mean()
                est_loss = (
                    torch.zeros((), device=dev, dtype=torch.float32)
                    if is_flexwm
                    else F.smooth_l1_loss(est_p.float(), est_in, beta=0.15)
                )

                sym_loss = torch.zeros((), device=dev, dtype=torch.float32)
                if cfg.symmetry_aug:
                    mu_o = det_mu[:k].float()
                    mu_m = det_mu[k:].float()
                    mu_o_mir = mu_o.index_select(-1, lat_p) * lat_s.to(dtype=mu_o.dtype)
                    sym_loss = sym_loss + F.mse_loss(mu_m, mu_o_mir.detach())
                if is_flexwm and router_w is not None:
                    assert isinstance(model, ProprioWorldModelActorCritic)
                    rw_f = router_w.float()
                    p_bar = rw_f.mean(dim=0)
                    bal = model.cfg.num_experts * (p_bar * p_bar).sum() - 1.0
                    sym_loss = sym_loss + cfg.moe_bal_coef * bal
                    if cfg.symmetry_aug:
                        sym_loss = sym_loss + cfg.moe_z2_coef * F.mse_loss(rw_f[k:], rw_f[:k].detach())

                total_loss = pol_loss + cfg.value_coef * val_loss + ent_loss + cfg.est_coef * est_loss + cfg.sym_coef * sym_loss

                optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                nn.utils.clip_grad_norm_(ppo_params, cfg.max_grad_norm)
                optimizer.step()
                model.logstd.data.clamp_(-2.6, math.log(0.75))

                approx_kl = float(((ratio - 1.0) - log_ratio).mean().detach().item())
                ep_kl_sum += approx_kl
                ep_kl_n += 1
                kl_acc += approx_kl
                pol_acc += float(pol_loss.detach().item())
                val_acc += float(val_loss.detach().item())
                est_acc += float(est_loss.detach().item())
                sym_acc += float(sym_loss.detach().item())
                opt_steps += 1
                if cfg.target_kl > 0 and ep > 0 and ep_kl_n > 0 and (ep_kl_sum / ep_kl_n) > 3.0 * cfg.target_kl:
                    stop_early = True
                    break
            if stop_early:
                break

        mean_kl = kl_acc / max(1, opt_steps)
        if cfg.target_kl > 0:
            if mean_kl > 1.6 * cfg.target_kl:
                current_lr = max(cfg.min_lr, current_lr / 1.35)
            elif mean_kl < 0.5 * cfg.target_kl:
                current_lr = min(cfg.max_lr, current_lr * 1.25)
            for pg in optimizer.param_groups:
                pg['lr'] = current_lr

        # Auxiliary update passes
        aux_summary: dict[str, float] = {}
        if is_him and him_optimizer is not None and next_obs_buf is not None and act_buf is not None:
            assert isinstance(model, HIMDreamWaQActorCritic)
            valid_f = (~done_all).reshape(base_b)
            v_idx = valid_f.nonzero(as_tuple=False).squeeze(-1)
            f_nobs = next_obs_buf.reshape(base_b, frame_size)
            f_act = act_buf.reshape(base_b, ACTION_DIM)
            him_loss_acc = 0.0
            him_rec_acc = 0.0
            him_nce_acc = 0.0
            him_steps = 0
            if int(v_idx.numel()) >= 4:
                for _he in range(max(1, int(cfg.him_epochs))):
                    hp = v_idx[torch.randperm(int(v_idx.numel()), device=dev)]
                    h_mb = max(32, min(int(hp.numel()), int(cfg.him_mb_size)))
                    for s0 in range(0, int(hp.numel()), h_mb):
                        ii = hp[s0 : s0 + h_mb]
                        if ii.numel() < 2:
                            continue
                        h_loss, h_m = model.compute_aux_losses(f_obs[ii], f_nobs[ii], f_act[ii], f_est[ii])
                        him_optimizer.zero_grad(set_to_none=True)
                        h_loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                        him_optimizer.step()
                        model.update_ema_target()
                        him_loss_acc += float(h_loss.detach().item())
                        him_rec_acc += float(h_m['rec_loss'].item())
                        him_nce_acc += float(h_m['infonce_loss'].item())
                        him_steps += 1
            if him_steps > 0:
                aux_summary = {
                    'him_total': round(him_loss_acc / him_steps, 4),
                    'him_rec': round(him_rec_acc / him_steps, 4),
                    'him_nce': round(him_nce_acc / him_steps, 4),
                    'adaboot_p': round(adaboot_prob(completed_ep_rets), 3),
                }

        elif is_flexwm and wm_optimizer is not None and act_buf is not None and mu_buf is not None and risk_buf is not None and next_risk_buf is not None and h_len > cfg.wm_horizon:
            assert isinstance(model, ProprioWorldModelActorCritic)
            wm_params = model.world_model_parameters()
            per_ep_chunks = max(16, int(cfg.wm_chunks) // 2) if cfg.symmetry_aug else max(16, int(cfg.wm_chunks))
            warmup_ramp = min(1.0, max(0.0, (rollout - 1) / 20.0))
            ema_m = 0.95 + (model.cfg.ema_momentum - 0.95) * warmup_ramp
            cl_scale_t = torch.tensor(warmup_ramp, device=dev, dtype=torch.float32)
            wm_loss_acc = 0.0
            cdp_acc = 0.0
            vxk_acc = 0.0
            wm_steps = 0
            for _we in range(max(1, int(cfg.wm_epochs))):
                chunks = extract_valid_sequence_chunks(
                    obs_buf, act_buf, est_buf, risk_buf, rew_buf, done_all,
                    horizon=cfg.wm_horizon, max_chunks=per_ep_chunks,
                    next_risk_buf=next_risk_buf, det_act_buf=mu_buf,
                )
                if chunks is None:
                    break
                if cfg.symmetry_aug:
                    mc = mirror_world_model_chunks(
                        chunks, include_q_err=cfg.include_q_err, include_path_obs=cfg.include_path_obs
                    )
                    chunks = {k: torch.cat((chunks[k], mc[k]), dim=0) for k in chunks}
                m_tot = int(chunks['obs_seq_chunks'].shape[0])
                wp = torch.randperm(m_tot, device=dev)
                wm_mb = max(16, min(m_tot, int(cfg.wm_mb_size)))
                for s0 in range(0, m_tot, wm_mb):
                    widx = wp[s0 : s0 + wm_mb]
                    with amp_ctx():
                        w_loss, w_m = model.compute_world_model_losses(
                            chunks['obs_seq_chunks'][widx],
                            chunks['actions'][widx],
                            chunks['est_targets'][widx],
                            risk_targets=chunks['risk_targets'][widx],
                            rew_targets=chunks['rew_targets'][widx],
                            valid_mask=chunks['valid_mask'][widx],
                            det_actions=chunks['det_actions'][widx] if 'det_actions' in chunks else None,
                            next_risk_targets=chunks['next_risk_targets'][widx] if 'next_risk_targets' in chunks else None,
                            valid_incl_term=chunks['valid_incl_term'][widx] if 'valid_incl_term' in chunks else None,
                            cl_coef_scale=cl_scale_t,
                        )
                    wm_optimizer.zero_grad(set_to_none=True)
                    w_loss.backward()
                    nn.utils.clip_grad_norm_(wm_params, cfg.max_grad_norm)
                    wm_optimizer.step()
                    model.update_ema_target(momentum=ema_m)
                    wm_loss_acc += float(w_loss.detach().item())
                    cdp_acc += float(w_m['cdp_loss'].item())
                    vxk_acc += float(w_m['vx_mae_kend'].item()) * 240.0
                    wm_steps += 1
            if wm_steps > 0:
                aux_summary = {
                    'wm_loss': round(wm_loss_acc / wm_steps, 4),
                    'cdp_loss': round(cdp_acc / wm_steps, 4),
                    'vx_mae_kend_mm_s': round(vxk_acc / wm_steps, 2),
                }

        t_opt = time.monotonic() - t_opt0
        row: dict[str, Any] = {
            'rollout': rollout,
            'stage': env.stage,
            'dr_scale': round(env.dr_scale, 3),
            'mean_rew': round(float(rew_buf.mean().item()), 4),
            'mean_vx_mm_s': round((vx_acc / h_len) * 10.0, 1),
            'mean_cot': round(cot_acc / h_len, 3),
            'fails': fail_cnt,
            'kl': round(mean_kl, 5),
            'lr': round(current_lr, 6),
            'pol_loss': round(pol_acc / max(1, opt_steps), 4),
            'val_loss': round(val_acc / max(1, opt_steps), 4),
            'est_loss': round(est_acc / max(1, opt_steps), 4),
            'sym_loss': round(sym_acc / max(1, opt_steps), 4),
            'std_mean': round(float(model.logstd.detach().exp().mean().item()), 3),
            'sim_s': round(t_sim, 2),
            'opt_s': round(t_opt, 2),
            'wall_s': round(time.monotonic() - t_start, 1),
        }
        if aux_summary:
            row['aux'] = aux_summary

        do_eval = (cfg.eval_every > 0) and (rollout % int(cfg.eval_every) == 0 or rollout == int(cfg.rollouts))
        if do_eval:
            ev = run_quick_fp64_eval(model, task, device=dev, duration_s=cfg.eval_duration_s, seed=cfg.seed + 500)
            row['fp64_eval'] = ev
            if ev['score'] > best_score:
                best_score = float(ev['score'])
                save_v2_thesis_ckpt(out_dir / 'best.pt', model, cfg, task, rollout, optimizer=optimizer, extra={'best_score': best_score, 'fp64_eval': ev})

        if cfg.save_every > 0 and (rollout % int(cfg.save_every) == 0 or rollout == int(cfg.rollouts)):
            save_v2_thesis_ckpt(out_dir / 'latest.pt', model, cfg, task, rollout, optimizer=optimizer, extra={'best_score': best_score})

        history.append(row)
        write_json(out_dir / 'train_progress.json', {'best_score': best_score, 'history': history})
        print(
            f"[r{rollout:03d}/{cfg.rollouts} S{env.stage}] rew={row['mean_rew']:+.3f} "
            f"vx={row['mean_vx_mm_s']:5.1f}mm/s cot={row['mean_cot']:.2f} "
            f"kl={row['kl']:.4f} fail={fail_cnt} ({row['sim_s']:.1f}+{row['opt_s']:.1f}s)"
            + (f" | FP64={row['fp64_eval']['score']:.1f} (vx_mae={row['fp64_eval']['vx_mae_mm_s']}, wz={row['fp64_eval']['wz_mae_rad_s']})" if 'fp64_eval' in row else ''),
            flush=True,
        )

    del env
    return {'out_dir': str(out_dir), 'best_score': best_score, 'rollouts': len(history), 'wall_s': round(time.monotonic() - t_start, 1)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description='Unified Track-B 6-segment integrated_head_v2 trainer.')
    ap.add_argument('--arch', type=str, default='estnet', choices=['estnet', 'him_dreamwaq', 'flexwm'])
    ap.add_argument('--out-dir', type=str, required=True)
    ap.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--plate-solver', type=str, default='rom_hyper', choices=['rom_hyper', 'fused_cuda', 'segment_lu'])
    ap.add_argument('--cuda-graph', action='store_true')
    ap.add_argument('--no-amp', action='store_true')
    ap.add_argument('--no-q-err', action='store_true', help='Ablate q_err (60D instead of 77D)')
    ap.add_argument('--include-path-obs', action='store_true', help='Include 4D path guidance (81D)')
    ap.add_argument('--wood-calibrated', action='store_true')
    ap.add_argument('--envs', type=int, default=512)
    ap.add_argument('--horizon', type=int, default=48)
    ap.add_argument('--rollouts', type=int, default=200)
    ap.add_argument('--epochs', type=int, default=4)
    ap.add_argument('--minibatches', type=int, default=16)
    ap.add_argument('--lr', type=float, default=4e-4)
    ap.add_argument('--no-sym-aug', action='store_true')
    ap.add_argument('--stage2-rollout', type=int, default=30)
    ap.add_argument('--stage3-rollout', type=int, default=80)
    ap.add_argument('--init-stage', type=int, default=1, choices=[1, 2, 3])
    ap.add_argument('--wm-horizon', type=int, default=16)
    ap.add_argument('--plan-horizon', type=int, default=3)
    ap.add_argument('--eval-every', type=int, default=25)
    ap.add_argument('--save-every', type=int, default=10)
    ap.add_argument('--init-ckpt', type=str, default=None)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args(argv)

    cfg = V2ThesisTrainConfig(
        arch=args.arch,
        out_dir=args.out_dir,
        device=args.device,
        plate_solver=args.plate_solver,
        cuda_graph=args.cuda_graph,
        amp_bf16=not args.no_amp,
        include_q_err=not args.no_q_err,
        include_path_obs=args.include_path_obs,
        wood_calibrated=args.wood_calibrated,
        envs=args.envs,
        horizon=args.horizon,
        rollouts=args.rollouts,
        epochs=args.epochs,
        minibatches=args.minibatches,
        lr=args.lr,
        symmetry_aug=not args.no_sym_aug,
        stage2_rollout=args.stage2_rollout,
        stage3_rollout=args.stage3_rollout,
        init_stage=args.init_stage,
        wm_horizon=args.wm_horizon,
        plan_horizon=args.plan_horizon,
        eval_every=args.eval_every,
        save_every=args.save_every,
        init_ckpt=args.init_ckpt,
        seed=args.seed,
    )
    res = train_v2_thesis(cfg)
    print(f"[train] Done: {res}", flush=True)


if __name__ == '__main__':
    main()
