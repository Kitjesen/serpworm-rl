#!/usr/bin/env python3
"""Empirical 1.0-second (K=10 steps @ 10 Hz) future prediction benchmark for FlexWM.

Collects real 40-strip FP64 SerpWorm physics trajectories across diverse regimes
(open speed/turn sweeps, 8 curved/tight/L-duct pipes, gravel/grass/soil terrains)
using a trained v8 policy, trains FlexWM (ProprioWorldModelActorCritic) purely on
the training split with strict causal K=10 multi-step CDP-RSSM supervision, and
evaluates per-horizon (0.1 s .. 1.0 s) accuracy on held-out test trajectories for:
  1. Open-loop action-conditioned imagination: ``model.imagine(obs_t, actions[t:t+10])``
  2. Closed-loop command-conditioned self-imagination: ``model.imagine_policy(obs_t, future_cmds)``
  3. Persistence baseline (``y_hat(t+k) = y(t)``) and Command baseline (``vx_hat = cmd_vx``).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, fields as dc_fields
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from serpworm.config import DomainRandConfig, HardwareConfig
from serpworm.envs.autonomous_env import AutonomousPhaseEnv, AutonomousTaskConfig
from serpworm.physics.pipe_geometry import (
    make_bend90_pipe,
    make_off_pipe,
    make_right_angle_duct,
    make_straight_pipe,
)
from serpworm.rl.world_model import (
    ProprioWorldModelActorCritic,
    WorldModelConfig,
    build_autonomous_model_from_ckpt,
    compute_risk_targets,
    extract_valid_sequence_chunks,
    mirror_world_model_chunks,
)


def _r2_score(pred: np.ndarray, tgt: np.ndarray, mask: np.ndarray | None = None) -> float:
    if mask is not None:
        m = mask > 0.5
        pred = pred[m]
        tgt = tgt[m]
    if pred.size < 2:
        return float('nan')
    ss_res = float(np.sum((tgt - pred) ** 2))
    ss_tot = float(np.sum((tgt - np.mean(tgt)) ** 2))
    if ss_tot < 1e-12:
        return float('nan')
    return 1.0 - ss_res / ss_tot


def _set_cmd(env: AutonomousPhaseEnv, cmd_tensor: torch.Tensor, *, reset_history: bool = False) -> None:
    env.cmd.copy_(cmd_tensor)
    vx_scale = max(0.05, float(env.task.vx_max_mm_s) * 1e-3)
    wz_scale = max(0.10, float(env.task.wz_max_rad_s))
    cmd_norm = torch.stack((env.cmd[:, 0] / vx_scale, env.cmd[:, 1] / wz_scale, env.cmd[:, 2]), -1)
    if reset_history:
        env.history[:, :, -3:] = cmd_norm[:, None, :]
    else:
        env.history[:, -1, -3:] = cmd_norm


@torch.no_grad()
def collect_trajectories(
    policy: nn.Module,
    hw: HardwareConfig,
    task: AutonomousTaskConfig,
    *,
    n_envs: int,
    steps: int,
    device: str,
    plate_solver: str,
    seed: int,
    action_noise_std: float = 0.0,
    noise_frac: float = 0.0,
    obs_noise: bool = True,
) -> dict[str, torch.Tensor]:
    eff_solver = plate_solver if (device == 'cuda' or plate_solver in ('rom_torch', 'rom_rust', 'segment_lu')) else 'segment_lu'
    env = AutonomousPhaseEnv(
        n=n_envs,
        hardware=hw,
        task=task,
        dr=DomainRandConfig(enabled=False),
        device=device,
        plate_solver=eff_solver,
        seed=seed,
        noise=obs_noise,
    )
    obs, _, est_tgt = env.obs, env.critic_obs, env.est_target
    obs_buf = torch.empty((steps, n_envs, env.history_len, env.frame_size), device=device, dtype=torch.float32)
    act_buf = torch.empty((steps, n_envs, env.action_size), device=device, dtype=torch.float32)
    det_act_buf = torch.empty((steps, n_envs, env.action_size), device=device, dtype=torch.float32)
    est_buf = torch.empty((steps, n_envs, env.est_size), device=device, dtype=torch.float32)
    risk_buf = torch.empty((steps, n_envs, 3), device=device, dtype=torch.float32)
    next_risk_buf = torch.empty((steps, n_envs, 3), device=device, dtype=torch.float32)
    rew_buf = torch.empty((steps, n_envs), device=device, dtype=torch.float32)
    done_buf = torch.empty((steps, n_envs), device=device, dtype=torch.bool)
    regime_buf = torch.empty((steps, n_envs), device=device, dtype=torch.long)

    cur_risk = torch.zeros((n_envs, 3), device=device, dtype=torch.float32)
    noisy_env_mask = (torch.arange(n_envs, device=device) < int(round(n_envs * noise_frac)))[:, None]
    rng = torch.Generator(device=device)
    rng.manual_seed(seed + 1337)

    for t in range(steps):
        det_act = policy.action(obs)
        act = det_act
        if action_noise_std > 0.0 and noise_frac > 0.0:
            eps = torch.randn(act.shape, generator=rng, device=device, dtype=act.dtype) * action_noise_std
            act = torch.where(noisy_env_mask, (act + eps).clamp(-1.0, 1.0), act)

        obs_buf[t] = obs
        act_buf[t] = act
        det_act_buf[t] = det_act
        est_buf[t] = est_tgt
        risk_buf[t] = cur_risk
        regime_buf[t] = env.regime_id

        nobs, _, nest, rew, term, trunc, _, _, info = env.step(act)
        done = term | trunc
        rew_buf[t] = rew
        done_buf[t] = done

        next_risk = compute_risk_targets(info['wall_mean_n'], info['slip'], info['clearance'])
        next_risk_buf[t] = next_risk
        cur_risk = torch.where(done[:, None], 0.0, next_risk)
        obs, est_tgt = nobs, nest

    return {
        'obs': obs_buf,
        'act': act_buf,
        'det_act': det_act_buf,
        'est': est_buf,
        'risk': risk_buf,
        'next_risk': next_risk_buf,
        'rew': rew_buf,
        'done': done_buf,
        'regime': regime_buf,
        'vx_scale_mm': max(50.0, float(task.vx_max_mm_s)),
        'wz_scale': max(0.10, float(task.wz_max_rad_s)),
    }


@torch.no_grad()
def collect_showcase_scenarios(
    policy: nn.Module,
    hw: HardwareConfig,
    td_base: dict,
    *,
    device: str,
    plate_solver: str,
    steps: int = 160,
) -> dict[str, np.ndarray]:
    """Collect 4 deterministic showcase trajectories for visual 1.0 s prediction fan plots:
    0: Dynamic speed + left/right turning step response (open hard floor)
    1: 90-deg curved pipe entry & wall-contact anticipation
    2: Sharp 90-deg right-angle L-duct traversal
    3: Gravel/soft-soil slip transition
    """
    td = dict(td_base)
    td['episode_seconds'] = steps * 0.10 + 5.0
    td['command_switch_s'] = 1e6
    task = AutonomousTaskConfig(**td)
    n = 4
    eff_solver = plate_solver if (device == 'cuda' or plate_solver in ('rom_torch', 'rom_rust', 'segment_lu')) else 'segment_lu'
    env = AutonomousPhaseEnv(
        n=n,
        hardware=hw,
        task=task,
        dr=DomainRandConfig(enabled=False),
        device=device,
        plate_solver=eff_solver,
        seed=999,
        noise=False,
        forced_regime=0,
    )
    env.c.wall_cfg.zero_()
    env.c.wall_cfg[:, 1] = 1e6
    env.c.wall_cfg[:, 2] = 1e6
    env.c.wall_cfg[:, 3] = -1e6
    off_p = torch.tensor(make_off_pipe(), device=device, dtype=env.dtype)
    env.c.pipe_cfg.copy_(off_p[None, :].expand(n, -1))

    # Scenario 0: open dynamic speed + turn
    env.cmd[0] = torch.tensor([0.075, 0.0, 0.0], device=device, dtype=env.dtype)
    # Scenario 1: 90-deg bend pipe
    env.c.pipe_cfg[1] = torch.tensor(
        make_bend90_pipe(x_entry=-1.00, x_bend=-1.35, R_bend=0.56, r_in=0.124, bend_sgn=+1.0, L_exit=1.10),
        device=device, dtype=env.dtype,
    )
    env.regime_id[1] = 2
    env.cmd[1] = torch.tensor([0.125, 0.0, 0.0], device=device, dtype=env.dtype)
    # Scenario 2: sharp L-duct
    env.c.pipe_cfg[2] = torch.tensor(
        make_right_angle_duct(x_entry=-1.00, x_corner=-1.45, width=0.256, height=0.245, bend_sgn=+1.0, L_exit=1.10, r_fillet=0.008),
        device=device, dtype=env.dtype,
    )
    env.regime_id[2] = 4
    env.cmd[2] = torch.tensor([0.115, 0.0, 0.0], device=device, dtype=env.dtype)
    # Scenario 3: natural soft soil + gravel
    m3 = torch.tensor([False, False, False, True], device=device)
    env.regime_id[3] = 9
    env._apply_terrain_ids(m3, torch.full((n,), 2, device=device, dtype=torch.long))
    env.c.ground_geom[3] = torch.tensor([0.02, -0.02, 0.009, 20.0, 20.0], device=device, dtype=env.dtype)
    if hasattr(env.c, 'sync_env_params'):
        env.c.sync_env_params(torch.ones(n, device=device, dtype=torch.bool))
    env.c.align_pose_to_ground(m3)
    env.cmd[3] = torch.tensor([0.105, 0.0, 0.0], device=device, dtype=env.dtype)

    _, _, _, _, pkt = env._read_sensors(torch.ones(n, device=device, dtype=torch.bool))
    env.history.copy_(env._build_frame(pkt)[:, None, :])
    obs = env._pack_obs(env.history.clone())
    est_tgt = env._build_est_target()

    obs_buf = torch.empty((steps, n, env.history_len, env.frame_size), device=device, dtype=torch.float32)
    act_buf = torch.empty((steps, n, env.action_size), device=device, dtype=torch.float32)
    est_buf = torch.empty((steps, n, env.est_size), device=device, dtype=torch.float32)
    risk_buf = torch.empty((steps, n, 3), device=device, dtype=torch.float32)
    done_buf = torch.empty((steps, n), device=device, dtype=torch.bool)
    cur_risk = torch.zeros((n, 3), device=device, dtype=torch.float32)

    for t in range(steps):
        # Dynamic command schedule on Scenario 0 (0-3.5s: 75mm/s straight; 3.5-7.5s: 150mm/s; 7.5-11.5s: 100mm/s +0.20 rad/s; 11.5-16s: 100mm/s -0.20 rad/s)
        t_s = t * 0.10
        if abs(t_s - 3.5) < 1e-6:
            env.cmd[0] = torch.tensor([0.150, 0.0, 0.0], device=device, dtype=env.dtype)
            _set_cmd(env, env.cmd)
            obs = env._pack_obs(env.history.clone())
        elif abs(t_s - 7.5) < 1e-6:
            env.cmd[0] = torch.tensor([0.100, +0.20, 0.0], device=device, dtype=env.dtype)
            _set_cmd(env, env.cmd)
            obs = env._pack_obs(env.history.clone())
        elif abs(t_s - 11.5) < 1e-6:
            env.cmd[0] = torch.tensor([0.100, -0.20, 0.0], device=device, dtype=env.dtype)
            _set_cmd(env, env.cmd)
            obs = env._pack_obs(env.history.clone())

        act = policy.action(obs)
        obs_buf[t] = obs
        act_buf[t] = act
        est_buf[t] = est_tgt
        risk_buf[t] = cur_risk

        obs, _, est_tgt, _, term, trunc, _, _, info = env.step(act)
        done = term | trunc
        done_buf[t] = done
        next_risk = compute_risk_targets(info['wall_mean_n'], info['slip'], info['clearance'])
        cur_risk = torch.where(done[:, None], 0.0, next_risk)

    return {
        'names': np.array(['open_dynamic_step', 'bend90_pipe', 'right_angle_L_duct', 'soft_soil_rough']),
        'obs': obs_buf,
        'act': act_buf,
        'est': est_buf,
        'risk': risk_buf,
        'done': done_buf,
    }


@torch.no_grad()
def evaluate_horizons(
    wm: ProprioWorldModelActorCritic,
    data: dict[str, torch.Tensor],
    horizon: int,
    max_chunks: int = 4096,
) -> dict:
    wm.eval()
    chunks = extract_valid_sequence_chunks(
        data['obs'], data['act'], data['est'], data['risk'], data['rew'], data['done'],
        horizon=horizon, max_chunks=max_chunks,
        next_risk_buf=data.get('next_risk'),
        det_act_buf=data.get('det_act'),
    )
    assert chunks is not None
    obs_c = chunks['obs_seq_chunks']   # [M, K+1, H, F]
    act_c = chunks['actions']          # [M, K, A]
    est_c = chunks['est_targets']      # [M, K+1, 7]
    risk_c = chunks['risk_targets']    # [M, K+1, 3]
    next_risk_c = chunks.get('next_risk_targets')  # [M, K, 3] or None
    rew_c = chunks['rew_targets']      # [M, K]
    valid = chunks['valid_mask']       # [M, K]

    m_batch = obs_c.shape[0]
    bs = 512
    ol_est_list, ol_risk_list, ol_rew_list, ol_cos_list = [], [], [], []
    cl_est_list, cl_risk_list, cl_rew_list = [], [], []
    cl_const_est_list, cl_const_risk_list = [], []

    for s0 in range(0, m_batch, bs):
        s1 = min(m_batch, s0 + bs)
        o0 = obs_c[s0:s1, 0]
        acts = act_c[s0:s1]
        cmd_dim_e = int(getattr(wm, 'cmd_dim', 3))
        fut_cmds = obs_c[s0:s1, :horizon, -1, -cmd_dim_e:]

        im_ol = wm.imagine(o0, acts)
        im_cl = wm.imagine_policy(o0, future_cmds=fut_cmds)
        im_cc = wm.imagine_policy(o0, horizon=horizon)

        # Latent cosine similarity against EMA target encoder on true future frames
        fut_obs_flat = obs_c[s0:s1, 1:].reshape((s1 - s0) * horizon, obs_c.shape[2], obs_c.shape[3])
        ema_z = wm.encode_latent_ema(wm.obs_norm(fut_obs_flat)).reshape(s1 - s0, horizon, wm.latent_dim)
        cos_k = torch.nn.functional.cosine_similarity(im_ol.pred_z_seq.float(), ema_z.float(), dim=-1, eps=1e-6)

        ol_est_list.append(im_ol.est_seq.float().cpu())
        ol_risk_list.append(im_ol.risk_seq.float().cpu())
        ol_rew_list.append(im_ol.rew_seq.float().cpu())
        ol_cos_list.append(cos_k.cpu())

        cl_est_list.append(im_cl.est_seq.float().cpu())
        cl_risk_list.append(im_cl.risk_seq.float().cpu())
        cl_rew_list.append(im_cl.rew_seq.float().cpu())

        cl_const_est_list.append(im_cc.est_seq.float().cpu())
        cl_const_risk_list.append(im_cc.risk_seq.float().cpu())

    ol_est = torch.cat(ol_est_list, dim=0).numpy()
    ol_risk = torch.cat(ol_risk_list, dim=0).numpy()
    ol_rew = torch.cat(ol_rew_list, dim=0).numpy()
    ol_cos = torch.cat(ol_cos_list, dim=0).numpy()

    cl_est = torch.cat(cl_est_list, dim=0).numpy()
    cl_risk = torch.cat(cl_risk_list, dim=0).numpy()
    cl_rew = torch.cat(cl_rew_list, dim=0).numpy()

    cc_est = torch.cat(cl_const_est_list, dim=0).numpy()
    cc_risk = torch.cat(cl_const_risk_list, dim=0).numpy()

    gt_est = est_c[:, 1:].float().cpu().numpy()
    gt_est0 = est_c[:, 0:1].float().cpu().numpy()  # Persistence baseline
    gt_risk = (next_risk_c if next_risk_c is not None else risk_c[:, 1:]).float().cpu().numpy()
    gt_risk0 = risk_c[:, 0:1].float().cpu().numpy()
    gt_rew = rew_c.float().cpu().numpy()
    vm = valid.float().cpu().numpy()
    cmd_fut = obs_c[:, :horizon, -1, -3:].float().cpu().numpy()  # Command baseline

    vx_scale = float(data['vx_scale_mm'])
    wz_scale = float(data['wz_scale'])

    per_step = []
    for k in range(horizon):
        mk = vm[:, k] > 0.5
        if not mk.any():
            continue
        gt_vx = gt_est[mk, k, 0] * vx_scale
        gt_wz = gt_est[mk, k, 2] * wz_scale
        gt_wc = gt_est[mk, k, 3]
        gt_wf = gt_risk[mk, k, 0] * 4.0      # N
        gt_sl = gt_risk[mk, k, 1] * 80.0     # mm/s
        gt_cl = gt_risk[mk, k, 2]            # [0,1]

        ol_vx = ol_est[mk, k, 0] * vx_scale
        ol_wz = ol_est[mk, k, 2] * wz_scale
        ol_wc = ol_est[mk, k, 3]
        ol_wf = ol_risk[mk, k, 0] * 4.0
        ol_sl = ol_risk[mk, k, 1] * 80.0
        ol_cl = ol_risk[mk, k, 2]

        cl_vx = cl_est[mk, k, 0] * vx_scale
        cl_wz = cl_est[mk, k, 2] * wz_scale
        cl_wc = cl_est[mk, k, 3]
        cl_wf = cl_risk[mk, k, 0] * 4.0
        cl_sl = cl_risk[mk, k, 1] * 80.0
        cl_cl = cl_risk[mk, k, 2]

        cc_vx = cc_est[mk, k, 0] * vx_scale
        cc_wz = cc_est[mk, k, 2] * wz_scale

        pers_vx = gt_est0[mk, 0, 0] * vx_scale
        pers_wz = gt_est0[mk, 0, 2] * wz_scale
        pers_wc = gt_est0[mk, 0, 3]
        pers_wf = gt_risk0[mk, 0, 0] * 4.0

        cmd_vx = np.where(cmd_fut[mk, k, 2] > 0.5, 0.0, cmd_fut[mk, k, 0] * vx_scale)
        cmd_wz = np.where(cmd_fut[mk, k, 2] > 0.5, 0.0, cmd_fut[mk, k, 1] * wz_scale)

        per_step.append({
            'step': k + 1,
            'horizon_s': round((k + 1) * 0.1, 2),
            'n_valid': int(mk.sum()),
            # Open-loop FlexWM
            'ol_vx_mae_mm_s': round(float(np.abs(ol_vx - gt_vx).mean()), 2),
            'ol_vx_r2': round(_r2_score(ol_vx, gt_vx), 4),
            'ol_wz_mae_rad_s': round(float(np.abs(ol_wz - gt_wz).mean()), 4),
            'ol_wz_r2': round(_r2_score(ol_wz, gt_wz), 4),
            'ol_wall_conf_mae': round(float(np.abs(ol_wc - gt_wc).mean()), 4),
            'ol_wall_force_mae_n': round(float(np.abs(ol_wf - gt_wf).mean()), 3),
            'ol_slip_mae_mm_s': round(float(np.abs(ol_sl - gt_sl).mean()), 2),
            'ol_clr_risk_mae': round(float(np.abs(ol_cl - gt_cl).mean()), 4),
            'ol_rew_mae': round(float(np.abs(ol_rew[mk, k] - gt_rew[mk, k]).mean()), 4),
            'ol_latent_cos': round(float(ol_cos[mk, k].mean()), 4),
            # Closed-loop FlexWM (command-conditioned self-imagination, ZERO future actions/obs!)
            'cl_vx_mae_mm_s': round(float(np.abs(cl_vx - gt_vx).mean()), 2),
            'cl_vx_r2': round(_r2_score(cl_vx, gt_vx), 4),
            'cl_wz_mae_rad_s': round(float(np.abs(cl_wz - gt_wz).mean()), 4),
            'cl_wz_r2': round(_r2_score(cl_wz, gt_wz), 4),
            'cl_wall_conf_mae': round(float(np.abs(cl_wc - gt_wc).mean()), 4),
            'cl_wall_force_mae_n': round(float(np.abs(cl_wf - gt_wf).mean()), 3),
            'cl_slip_mae_mm_s': round(float(np.abs(cl_sl - gt_sl).mean()), 2),
            'cl_clr_risk_mae': round(float(np.abs(cl_cl - gt_cl).mean()), 4),
            # Pure constant-command closed-loop FlexWM (ZERO future cmds, actions, or obs!)
            'cl_const_vx_mae_mm_s': round(float(np.abs(cc_vx - gt_vx).mean()), 2),
            'cl_const_wz_mae_rad_s': round(float(np.abs(cc_wz - gt_wz).mean()), 4),
            # Baselines
            'persist_vx_mae_mm_s': round(float(np.abs(pers_vx - gt_vx).mean()), 2),
            'persist_vx_r2': round(_r2_score(pers_vx, gt_vx), 4),
            'persist_wz_mae_rad_s': round(float(np.abs(pers_wz - gt_wz).mean()), 4),
            'persist_wall_conf_mae': round(float(np.abs(pers_wc - gt_wc).mean()), 4),
            'persist_wall_force_mae_n': round(float(np.abs(pers_wf - gt_wf).mean()), 3),
            'cmd_vx_mae_mm_s': round(float(np.abs(cmd_vx - gt_vx).mean()), 2),
            'cmd_wz_mae_rad_s': round(float(np.abs(cmd_wz - gt_wz).mean()), 4),
        })

    return {'per_step': per_step}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description='Empirical 1.0 s future prediction benchmark for FlexWM')
    p.add_argument('--policy-ckpt', type=Path, default=Path('runs/v8_diverse_4096/latest.pt'))
    p.add_argument('--out', type=Path, default=Path('runs/flexwm_1s_bench'))
    p.add_argument('--train-envs', type=int, default=256)
    p.add_argument('--test-envs', type=int, default=64)
    p.add_argument('--traj-steps', type=int, default=160)
    p.add_argument('--horizon', type=int, default=10, help='10 steps @ 10 Hz = 1.0 s')
    p.add_argument('--train-steps', type=int, default=1200)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--lr', type=float, default=1.2e-3)
    p.add_argument('--plate-solver', choices=('fused_cuda', 'segment_lu', 'rom_cuda', 'rom_torch', 'rom_rust'), default='fused_cuda')
    p.add_argument('--hardware-preset', choices=('ckpt', 'v5_realistic', 'v9_needle_clutch'), default='ckpt',
                   help='Hardware profile for data collection (default: use policy checkpoint hardware)')
    p.add_argument('--seed', type=int, default=101)
    args = p.parse_args(argv)

    t_start = time.monotonic()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f'[FlexWM 1.0s Bench] device={device} policy={args.policy_ckpt} K={args.horizon} ({args.horizon*0.1:.1f}s)', flush=True)
    ckpt = torch.load(args.policy_ckpt, map_location=device, weights_only=False)
    policy = build_autonomous_model_from_ckpt(ckpt, device=device)

    hw_fields = {f.name for f in dc_fields(HardwareConfig)}
    hw_ckpt = HardwareConfig(**{k: v for k, v in ckpt['hardware'].items() if k in hw_fields})
    if args.hardware_preset == 'v9_needle_clutch' and hasattr(HardwareConfig, 'v9_needle_clutch'):
        hw = HardwareConfig.v9_needle_clutch(tendon_pairing='independent_10d', terrain='hard')
        hw.strip_node_contact = bool(hw_ckpt.strip_node_contact)
    elif args.hardware_preset == 'v5_realistic':
        hw = HardwareConfig.v5_realistic(tendon_pairing='independent_10d', terrain='hard')
        hw.strip_node_contact = bool(hw_ckpt.strip_node_contact)
    else:
        hw = hw_ckpt
    t_fields = {f.name for f in dc_fields(AutonomousTaskConfig)}
    td = {k: v for k, v in ckpt['task'].items() if k in t_fields}
    td['episode_seconds'] = 24.0
    td['command_switch_s'] = 4.5  # Frequent speed/turn/terrain switches to test real dynamic prediction!
    td['include_path_obs'] = bool(ckpt.get('include_path_obs', td.get('include_path_obs', int(ckpt['frame_size']) in (55, 69))))
    task = AutonomousTaskConfig(**td)

    # 1. Collect real physics train & held-out test trajectories
    t0 = time.monotonic()
    train_data = collect_trajectories(
        policy, hw, task, n_envs=args.train_envs, steps=args.traj_steps,
        device=device, plate_solver=args.plate_solver, seed=args.seed,
        action_noise_std=0.05, noise_frac=0.20, obs_noise=True,
    )
    test_data = collect_trajectories(
        policy, hw, task, n_envs=args.test_envs, steps=args.traj_steps,
        device=device, plate_solver=args.plate_solver, seed=args.seed + 2026,
        action_noise_std=0.0, noise_frac=0.0, obs_noise=False,
    )
    showcase = collect_showcase_scenarios(policy, hw, td, device=device, plate_solver=args.plate_solver, steps=160)
    t_collect = time.monotonic() - t0
    print(
        f'[collect] train={args.train_envs}x{args.traj_steps} ({args.train_envs*args.traj_steps} frames), '
        f'test={args.test_envs}x{args.traj_steps} in {t_collect:.1f}s',
        flush=True,
    )

    # 2. Initialize FlexWM & warm-populate obs_norm from train split (plus mirrored train frames)
    wm_cfg = WorldModelConfig(
        imagine_horizon=int(args.horizon),
        plan_horizon=2,
        num_experts=4,
        wm_discount=0.92,
        cdp_coef=1.0,
        est_coef=1.5,
        risk_coef=1.0,
        reward_coef=0.25,
        latent_act_coef=0.50,
        cl_rollout_coef=0.80,
        rec_coef=0.0,
        cmd_dim=7 if bool(task.include_path_obs) else 3,
    )
    wm = ProprioWorldModelActorCritic(
        frame_size=int(ckpt['frame_size']),
        history_len=int(ckpt['history_len']),
        privileged_size=int(ckpt['privileged_size']),
        est_size=int(ckpt.get('est_size', 7)),
        action_size=int(ckpt['action_size']),
        config=wm_cfg,
    ).to(device)
    with torch.no_grad():
        flat_tr_frames = train_data['obs'][:, :, -1, :].reshape(-1, int(ckpt['frame_size']))
        for i0 in range(0, flat_tr_frames.shape[0], 4096):
            wm.obs_norm.update(flat_tr_frames[i0 : i0 + 4096])

    # Extract full pool of valid training chunks (keep all on GPU for fast mini-batching)
    max_train_chunks = (args.traj_steps - args.horizon) * args.train_envs
    train_chunks = extract_valid_sequence_chunks(
        train_data['obs'], train_data['act'], train_data['est'],
        train_data['risk'], train_data['rew'], train_data['done'],
        horizon=args.horizon, max_chunks=min(max_train_chunks, 24000),
        next_risk_buf=train_data['next_risk'],
        det_act_buf=train_data['det_act'],
    )
    assert train_chunks is not None
    # Keep chunks with at least 1 valid step
    keep = train_chunks['valid_mask'][:, 0] > 0.5
    train_chunks = {k: v[keep] for k, v in train_chunks.items()}
    n_pool = train_chunks['obs_seq_chunks'].shape[0]
    print(f'[train_pool] {n_pool} valid K={args.horizon} chunks, deploy_params={wm.parameter_summary()["deploy_params"]}', flush=True)

    opt = torch.optim.AdamW(wm.world_model_parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.train_steps, eta_min=args.lr * 0.08)
    inc_q = bool(ckpt.get('include_q_err', False))
    vx_scale = float(train_data['vx_scale_mm'])

    t_tr0 = time.monotonic()
    train_curve = []
    half_b = max(32, args.batch_size // 2)
    for step in range(1, args.train_steps + 1):
        idx = torch.randint(0, n_pool, (half_b,), device=device)
        sub = {k: v[idx] for k, v in train_chunks.items()}
        sub_m = mirror_world_model_chunks(sub, include_q_err=inc_q, include_path_obs=bool(task.include_path_obs))
        batch = {k: torch.cat((sub[k], sub_m[k]), dim=0) for k in sub}

        wm.train()
        cl_scale = min(1.0, float(step) / 100.0)
        loss, m = wm.compute_world_model_losses(
            batch['obs_seq_chunks'],
            batch['actions'],
            batch['est_targets'],
            risk_targets=batch['risk_targets'],
            rew_targets=batch['rew_targets'],
            valid_mask=batch['valid_mask'],
            det_actions=batch.get('det_actions'),
            next_risk_targets=batch.get('next_risk_targets'),
            valid_incl_term=batch.get('valid_incl_term'),
            cl_coef_scale=cl_scale,
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(wm.world_model_parameters(), 1.0)
        opt.step()
        sched.step()
        ema_m = 0.96 + (0.995 - 0.96) * min(1.0, step / 250.0)
        wm.update_ema_target(momentum=ema_m)

        if step == 1 or step % 150 == 0 or step == args.train_steps:
            rec = {
                'step': step,
                'loss': round(float(m['wm_total_loss'].item()), 4),
                'cdp': round(float(m['cdp_loss'].item()), 4),
                'fut_est': round(float(m['fut_est_loss'].item()), 4),
                'fut_risk': round(float(m['fut_risk_loss'].item()), 4),
                'lat_act': round(float(m['latent_act_loss'].item()), 4),
                'vx_0.1s': round(float(m['vx_mae_k1'].item()) * vx_scale, 2),
                'vx_0.5s': round(float(m['vx_mae_kmid'].item()) * vx_scale, 2),
                'vx_1.0s': round(float(m['vx_mae_kend'].item()) * vx_scale, 2),
            }
            train_curve.append(rec)
            print(
                f"[step {step:04d}/{args.train_steps}] loss={rec['loss']:.4f} cdp={rec['cdp']:.4f} "
                f"risk={rec['fut_risk']:.4f} act={rec['lat_act']:.4f} | "
                f"train vx_mae: 0.1s={rec['vx_0.1s']:.1f}, 0.5s={rec['vx_0.5s']:.1f}, 1.0s={rec['vx_1.0s']:.1f} mm/s",
                flush=True,
            )
    t_train = time.monotonic() - t_tr0

    # 3. Evaluate on held-out unseen test trajectories across every horizon 0.1s .. 1.0s
    eval_res = evaluate_horizons(wm, test_data, horizon=args.horizon, max_chunks=4096)

    # 4. Generate 1.0 s imagined trajectory fans on the 4 deterministic showcase tracks
    wm.eval()
    sc_obs = showcase['obs']    # [T, 4, H, F]
    sc_act = showcase['act']    # [T, 4, 14]
    sc_est = showcase['est']    # [T, 4, 7]
    sc_risk = showcase['risk']  # [T, 4, 3]
    launch_steps = np.arange(15, sc_obs.shape[0] - args.horizon - 1, 10, dtype=np.int32)  # every 1.0 s
    ol_fans_est = np.zeros((len(launch_steps), 4, args.horizon, 7), dtype=np.float32)
    ol_fans_risk = np.zeros((len(launch_steps), 4, args.horizon, 3), dtype=np.float32)
    cl_fans_est = np.zeros((len(launch_steps), 4, args.horizon, 7), dtype=np.float32)
    cl_fans_risk = np.zeros((len(launch_steps), 4, args.horizon, 3), dtype=np.float32)
    with torch.no_grad():
        cmd_dim_sc = int(getattr(wm, 'cmd_dim', 3))
        cmd_end_sc = -cmd_dim_sc + 3 if cmd_dim_sc > 3 else None
        for li, t_idx in enumerate(launch_steps):
            o0 = sc_obs[t_idx]  # [4, H, F]
            fa = sc_act[t_idx : t_idx + args.horizon].transpose(0, 1)  # [4, K, 14]
            fc = sc_obs[t_idx : t_idx + args.horizon, :, -1, -cmd_dim_sc:].transpose(0, 1)  # [4, K, cmd_dim]
            im_o = wm.imagine(o0, fa)
            im_c = wm.imagine_policy(o0, future_cmds=fc)
            ol_fans_est[li] = im_o.est_seq.float().cpu().numpy()
            ol_fans_risk[li] = im_o.risk_seq.float().cpu().numpy()
            cl_fans_est[li] = im_c.est_seq.float().cpu().numpy()
            cl_fans_risk[li] = im_c.risk_seq.float().cpu().numpy()

    # 5. Measure 1-thread CPU deployment latency on this host (FlexWM vs EstNet baseline)
    wm_cpu = wm.to('cpu').eval()
    pol_cpu = policy.to('cpu').eval()
    torch.set_num_threads(1)
    sample_obs = torch.randn(1, int(ckpt['history_len']), int(ckpt['frame_size']))
    def _bench_cpu(fn, reps=150):
        with torch.no_grad():
            for _ in range(20):
                fn()
            ts = []
            for _ in range(reps):
                a = time.perf_counter()
                fn()
                ts.append((time.perf_counter() - a) * 1000.0)
        ts.sort()
        return {'p50_ms': round(ts[len(ts) // 2], 3), 'p95_ms': round(ts[int(len(ts) * 0.95)], 3)}

    lat_flexwm_kp2 = _bench_cpu(lambda: wm_cpu.action_with_world_model(sample_obs))
    lat_flexwm_1s = _bench_cpu(lambda: wm_cpu.imagine_policy(sample_obs, horizon=args.horizon))
    lat_estnet = _bench_cpu(lambda: pol_cpu.action_with_estimate(sample_obs))

    summary = {
        'device': device,
        'gpu': torch.cuda.get_device_name() if device == 'cuda' else 'cpu',
        'policy_ckpt': str(args.policy_ckpt),
        'horizon_steps': int(args.horizon),
        'horizon_s': round(args.horizon * 0.1, 2),
        'vx_scale_mm_s': vx_scale,
        'wz_scale_rad_s': float(train_data['wz_scale']),
        'train_chunks_pool': int(n_pool),
        'train_steps': int(args.train_steps),
        'collect_s': round(t_collect, 1),
        'train_s': round(t_train, 1),
        'elapsed_s': round(time.monotonic() - t_start, 1),
        'param_summary': wm_cpu.parameter_summary(),
        'cpu_latency_1thread': {
            'estnet_baseline': lat_estnet,
            'flexwm_deploy_kp2': lat_flexwm_kp2,
            'flexwm_imagine_1s_cl': lat_flexwm_1s,
        },
        'train_curve': train_curve,
        'held_out_per_horizon': eval_res['per_step'],
    }

    (out_dir / 'flexwm_1s_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    np.savez_compressed(
        out_dir / 'flexwm_1s_showcase.npz',
        names=showcase['names'],
        gt_est=sc_est.cpu().numpy(),
        gt_risk=sc_risk.cpu().numpy(),
        gt_cmd=sc_obs[:, :, -1, -cmd_dim_sc:cmd_end_sc].cpu().numpy(),
        gt_done=showcase['done'].cpu().numpy(),
        launch_steps=launch_steps,
        ol_fans_est=ol_fans_est,
        ol_fans_risk=ol_fans_risk,
        cl_fans_est=cl_fans_est,
        cl_fans_risk=cl_fans_risk,
        vx_scale_mm_s=vx_scale,
        wz_scale_rad_s=float(train_data['wz_scale']),
    )
    torch.save({
        'schema': 'serpworm_autonomous_v9_flexwm',
        'arch': 'flexwm',
        'wm_config': asdict(wm_cfg),
        'model': wm_cpu.state_dict(),
        'frame_size': int(ckpt['frame_size']),
        'history_len': int(ckpt['history_len']),
        'privileged_size': int(ckpt['privileged_size']),
        'est_size': int(ckpt.get('est_size', 7)),
        'action_size': int(ckpt['action_size']),
        'include_q_err': inc_q,
        'hardware': ckpt['hardware'],
        'task': td,
        'metrics': summary,
    }, out_dir / 'flexwm_1s_wm.pt')

    print('\n=== HELD-OUT 1.0 s PREDICTION SUMMARY (0.1 s .. 1.0 s) ===', flush=True)
    print(f"{'t(s)':>5s} | {'OL vx':>7s} {'CL vx':>7s} {'Pers':>7s} {'Cmd':>7s} | {'OL R2':>6s} {'CL R2':>6s} | {'OL wz':>7s} {'CL wz':>7s} | {'OL W(N)':>7s} {'CL W(N)':>7s} | {'CosZ':>5s}", flush=True)
    for r in eval_res['per_step']:
        print(
            f"{r['horizon_s']:5.1f} | "
            f"{r['ol_vx_mae_mm_s']:7.2f} {r['cl_vx_mae_mm_s']:7.2f} {r['persist_vx_mae_mm_s']:7.2f} {r['cmd_vx_mae_mm_s']:7.2f} | "
            f"{r['ol_vx_r2']:6.3f} {r['cl_vx_r2']:6.3f} | "
            f"{r['ol_wz_mae_rad_s']:7.4f} {r['cl_wz_mae_rad_s']:7.4f} | "
            f"{r['ol_wall_force_mae_n']:7.3f} {r['cl_wall_force_mae_n']:7.3f} | "
            f"{r['ol_latent_cos']:5.3f}",
            flush=True,
        )
    print(f"\n[CPU 1-thread latency] EstNet={lat_estnet}, FlexWM(deploy K_plan=2)={lat_flexwm_kp2}, FlexWM(1.0s CL)={lat_flexwm_1s}", flush=True)
    print(f"[done] saved to {out_dir}", flush=True)


if __name__ == '__main__':
    main()
