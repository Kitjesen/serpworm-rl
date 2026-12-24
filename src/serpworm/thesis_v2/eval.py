"""Exact FP64 evaluator & classical CPG baselines for 6-segment integrated_head_v2 (Track B)."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from serpworm.rl.him_dreamwaq import GroupEquivariantPolicyWrapper
from serpworm.rl.world_model import build_autonomous_model_from_ckpt
from serpworm.thesis_v2.env import V2ThesisEnv
from serpworm.thesis_v2.obs import ACTION_DIM, EST_DIM, PRIVILEGED_DIM, get_frame_dim
from serpworm.thesis_v2.spec import (
    V2_REGIME_NAMES,
    V2_THESIS_TERRAIN_NAMES,
    V2ThesisTaskConfig,
)

__all__ = [
    'CPGController',
    'run_quick_fp64_eval',
    'evaluate_open_tracking',
    'evaluate_all_pipes',
    'evaluate_three_zone_phase_transition',
    'evaluate_five_terrains',
    'evaluate_z2_symmetry',
    'evaluate_policy_or_baseline',
    'main',
]


class CPGController:
    """Classical open-loop CPG baseline for the 6-segment 17-DoF robot (zero learning)."""

    def __init__(self, mode: str, *, yaw_action_limit_deg: float = 29.0) -> None:
        if mode not in ('cpg_snake', 'cpg_worm', 'cpg_hybrid'):
            raise ValueError(f'Unknown CPG mode {mode!r}')
        self.mode = mode
        self.yaw_lim = float(yaw_action_limit_deg)

    def target_u(self, t_s: float, cmd: torch.Tensor) -> torch.Tensor:
        """Return absolute normalized target ``u in [-1, 1]`` of shape ``[B, 17]``."""
        dev = cmd.device
        bsz = int(cmd.shape[0])
        vx = cmd[:, 0].float()
        wz = cmd[:, 1].float()
        stop = cmd[:, 2].float() > 0.5
        amp_scale = (vx / 0.16).clamp(0.0, 1.0)
        amp_scale = torch.where(stop, torch.zeros_like(amp_scale), amp_scale)

        u = torch.zeros((bsz, ACTION_DIM), device=dev, dtype=torch.float32)
        seg_idx = torch.arange(6, device=dev, dtype=torch.float32)
        yaw_idx = torch.arange(5, device=dev, dtype=torch.float32)
        dphi = math.radians(60.0)

        if self.mode in ('cpg_worm', 'cpg_hybrid'):
            w_ten = 0.78 if self.mode == 'cpg_worm' else 0.70
            ph_t = 2.0 * math.pi * 0.80 * float(t_s)
            wave_t = torch.sin(ph_t - dphi * seg_idx)[None, :]
            ten_u = (amp_scale[:, None] * w_ten * wave_t).clamp(-1.0, 1.0)
            u[:, :12] = ten_u.repeat_interleave(2, dim=-1)

        if self.mode in ('cpg_snake', 'cpg_hybrid'):
            w_yaw = min(1.0, 28.0 / max(self.yaw_lim, 1.0)) * (1.0 if self.mode == 'cpg_snake' else 0.65)
            ph_y = 2.0 * math.pi * 0.90 * float(t_s)
            wave_y = torch.sin(ph_y - dphi * yaw_idx)[None, :]
            # Positive wz bias steers left (+wz) on the 6-segment articulated yaw chain
            turn_bias = (wz / 0.30).clamp(-0.55, 0.55)
            turn_bias = torch.where(stop, torch.zeros_like(turn_bias), turn_bias)
            yaw_u = (amp_scale[:, None] * w_yaw * wave_y + turn_bias[:, None]).clamp(-1.0, 1.0)
            u[:, 12:17] = yaw_u
        return u

    def action_for_env(self, env: V2ThesisEnv, t_s: float) -> torch.Tensor:
        u_tgt = self.target_u(t_s, env.cmd)
        if env.task.action_mode == 'delta':
            prev = env.prev_action.to(dtype=torch.float32)
            return ((u_tgt - prev) / float(env.task.delta_step_scale)).clamp(-1.0, 1.0)
        return u_tgt


def _make_fp64_env(
    n: int,
    task: V2ThesisTaskConfig,
    *,
    device: str | torch.device,
    seed: int,
    forced_regime: int | str | None = None,
    forced_terrain: int | str | None = None,
) -> V2ThesisEnv:
    dev = torch.device(device)
    solver = 'fused_cuda' if dev.type == 'cuda' else 'segment_lu'
    eval_task = replace(task, domain_rand=False, dr_scale=0.0, noise=False)
    return V2ThesisEnv(
        n=n,
        task=eval_task,
        device=dev,
        plate_solver=solver,
        cuda_graph=False,
        seed=seed,
        forced_regime=forced_regime,
        forced_terrain=forced_terrain,
    )


def _policy_step_action(
    policy: nn.Module | CPGController,
    env: V2ThesisEnv,
    obs: torch.Tensor,
    t_s: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if isinstance(policy, CPGController):
        return policy.action_for_env(env, t_s), None
    with torch.inference_mode():
        if hasattr(policy, 'action_with_estimate') and getattr(policy, 'est_size', 0) > 0:
            act, est = policy.action_with_estimate(obs)
            return act, est
        return policy.action(obs), None


def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return 0.0
    r = float(np.corrcoef(a, b)[0, 1])
    return 0.0 if not math.isfinite(r) else r


def _set_deterministic_pipes(env: V2ThesisEnv, regime_ids: list[int], *, x_ahead_m: float = 0.45) -> None:
    """Apply midpoint (non-random) canonical geometry for each pipe regime in ``regime_ids``."""
    m = len(regime_ids)
    r_t = torch.tensor(regime_ids, device=env.device, dtype=torch.long)
    vals = env._pipe_lo_tbl[r_t] + 0.5 * env._pipe_span_tbl[r_t]
    x_entry = float(env._head_x0 - x_ahead_m)
    k_wall = 0.5 * (env.task.pipe_k_wall_range[0] + env.task.pipe_k_wall_range[1])

    p_new = torch.zeros((m, 12), device=env.device, dtype=env.dtype)
    p_new[:, 0] = env._pipe_type_tbl[r_t]
    p_new[:, 1] = 0.0
    p_new[:, 2] = vals[:, 0]
    p_new[:, 3] = x_entry
    p_new[:, 4] = x_entry - vals[:, 1]
    p_new[:, 5] = vals[:, 2]
    p_new[:, 6] = vals[:, 3]
    p_new[:, 7] = 1.0
    p_new[:, 8] = vals[:, 4]
    p_new[:, 9] = vals[:, 5]
    p_new[:, 10] = k_wall
    p_new[:, 11] = vals[:, 6]
    env.core.pipe_cfg[:] = p_new
    env.core.wall_cfg[:, 4] = 0.0
    env.core.wall_cfg[:, 1] = 1e6
    env.regime_id.copy_(r_t)
    env._pipe_cfg_sig = (-1, -1, -1)


def _sync_cmd_in_history(env: V2ThesisEnv) -> None:
    vx_scale = max(0.05, float(env.task.vx_max_mm_s) * 1e-3)
    wz_scale = max(0.10, float(env.task.wz_max_rad_s))
    cmd_norm = torch.stack((env.cmd[:, 0] / vx_scale, env.cmd[:, 1] / wz_scale, env.cmd[:, 2]), dim=-1).float()
    c_off = 7 if env.include_path_obs else 3
    if c_off == 3:
        env.history[:, :, -3:] = cmd_norm[:, None, :]
    else:
        env.history[:, :, -c_off : -c_off + 3] = cmd_norm[:, None, :]


@torch.no_grad()
def evaluate_open_tracking(
    policy: nn.Module | CPGController,
    task: V2ThesisTaskConfig,
    *,
    device: str | torch.device,
    wood_calibrated: bool = False,
    duration_s: float = 10.0,
    warmup_s: float = 2.0,
    seed: int = 1001,
) -> dict[str, Any]:
    """E1: Deterministic speed + bidirectional turn sweep on open hard / wood-calibrated floor."""
    cmds = [
        ('stop',      0.000,  0.00, 1.0),
        ('vx_60',     0.060,  0.00, 0.0),
        ('vx_100',    0.100,  0.00, 0.0),
        ('vx_140',    0.140,  0.00, 0.0),
        ('vx_180',    0.180,  0.00, 0.0),
        ('turn_m20',  0.100, -0.20, 0.0),
        ('turn_m10',  0.100, -0.10, 0.0),
        ('turn_p10',  0.100,  0.10, 0.0),
        ('turn_p20',  0.100,  0.20, 0.0),
    ]
    n = len(cmds)
    t_cfg = replace(task, stage=2, wood_calibrated=wood_calibrated, episode_seconds=duration_s + 5.0, command_switch_s=duration_s + 5.0)
    env = _make_fp64_env(n, t_cfg, device=device, seed=seed, forced_regime=0, forced_terrain=0)
    obs, _, _ = env.reset()
    cmd_t = torch.tensor([[vx, wz, st] for _, vx, wz, st in cmds], device=env.device, dtype=env.dtype)
    env.cmd.copy_(cmd_t)
    _sync_cmd_in_history(env)
    obs = env.history.clone()

    steps = max(2, round(duration_s / env.policy_dt))
    w_step = max(1, round(warmup_s / env.policy_dt))
    vx_acc = torch.zeros(n, device=env.device)
    wz_acc = torch.zeros(n, device=env.device)
    cot_acc = torch.zeros(n, device=env.device)
    failed = torch.zeros(n, device=env.device, dtype=torch.bool)
    cnt = torch.zeros(n, device=env.device)

    for k in range(steps):
        env.cmd.copy_(cmd_t)
        act, _ = _policy_step_action(policy, env, obs, k * env.policy_dt)
        obs, _, _, _, done, info = env.step(act, auto_reset=False)
        failed |= info['failed']
        if k >= w_step:
            alive = (~failed).float()
            vx_acc += info['vx_body_cm_s'].float() * alive
            wz_acc += info['wz_rad_s'].float() * alive
            cot_acc += info['cot'].float() * alive
            cnt += alive

    denom = cnt.clamp_min(1.0)
    vx_mean = (vx_acc / denom).cpu().numpy() * 10.0  # mm/s
    wz_mean = (wz_acc / denom).cpu().numpy()
    cot_mean = (cot_acc / denom).cpu().numpy()
    fail_np = failed.cpu().numpy()

    tracks: list[dict[str, Any]] = []
    for i, (name, cvx, cwz, st) in enumerate(cmds):
        tracks.append({
            'name': name,
            'cmd_vx_mm_s': round(cvx * 1000.0, 1),
            'cmd_wz_rad_s': round(cwz, 3),
            'stop': bool(st > 0.5),
            'actual_vx_mm_s': round(float(vx_mean[i]), 2),
            'actual_wz_rad_s': round(float(wz_mean[i]), 4),
            'vx_err_mm_s': round(float(vx_mean[i] - cvx * 1000.0), 2),
            'wz_err_rad_s': round(float(wz_mean[i] - cwz), 4),
            'cot': round(float(cot_mean[i]), 3),
            'failed': bool(fail_np[i]),
        })

    vx_errs = [abs(t['vx_err_mm_s']) for t in tracks if not t['stop']]
    straight_drifts = [abs(t['actual_wz_rad_s']) for t in tracks if not t['stop'] and abs(t['cmd_wz_rad_s']) < 1e-6]
    turn_errs = [abs(t['wz_err_rad_s']) for t in tracks if abs(t['cmd_wz_rad_s']) > 1e-6]
    asym_20 = abs(tracks[5]['actual_wz_rad_s'] + tracks[8]['actual_wz_rad_s'])
    asym_10 = abs(tracks[6]['actual_wz_rad_s'] + tracks[7]['actual_wz_rad_s'])
    del env
    return {
        'wood_calibrated': bool(wood_calibrated),
        'failed_count': int(fail_np.sum()),
        'vx_mae_mm_s': round(float(np.mean(vx_errs)), 2),
        'wz_mae_rad_s': round(float(np.mean(turn_errs)), 4),
        'stop_vx_mm_s': round(abs(float(tracks[0]['actual_vx_mm_s'])), 2),
        'straight_yaw_drift_rad_s': round(float(np.mean(straight_drifts)), 4),
        'lr_wz_asym_rad_s': round(0.5 * (asym_20 + asym_10), 4),
        'mean_cot': round(float(np.mean([t['cot'] for t in tracks if not t['stop']])), 3),
        'tracks': tracks,
    }


@torch.no_grad()
def evaluate_all_pipes(
    policy: nn.Module | CPGController,
    task: V2ThesisTaskConfig,
    *,
    device: str | torch.device,
    duration_s: float = 18.0,
    cmd_vx_mm_s: float = 130.0,
    seed: int = 2002,
) -> dict[str, Any]:
    """E2a: All 8 analytical confined pipe regimes in parallel on exact FP64 physics."""
    reg_ids = list(range(1, 9))
    n = len(reg_ids)
    t_cfg = replace(task, stage=3, episode_seconds=duration_s + 5.0, command_switch_s=duration_s + 5.0)
    env = _make_fp64_env(n, t_cfg, device=device, seed=seed, forced_terrain=0)
    env.reset()
    _set_deterministic_pipes(env, reg_ids, x_ahead_m=0.45)
    cmd_t = torch.tensor([[cmd_vx_mm_s * 1e-3, 0.0, 0.0]], device=env.device, dtype=env.dtype).expand(n, -1).clone()
    env.cmd.copy_(cmd_t)
    _sync_cmd_in_history(env)
    obs = env.history.clone()

    _, _, arc0 = env._eval_pipe_state(env.core.x)
    arc_max = arc0.clone()
    x0 = env.core.x[:, 11, 0].clone()
    steps = max(2, round(duration_s / env.policy_dt))
    w_mean_sum = torch.zeros(n, device=env.device)
    w_max_seen = torch.zeros(n, device=env.device)
    in_pipe_vx_sum = torch.zeros(n, device=env.device)
    in_pipe_cnt = torch.zeros(n, device=env.device)
    cot_sum = torch.zeros(n, device=env.device)
    failed = torch.zeros(n, device=env.device, dtype=torch.bool)
    alive_cnt = torch.zeros(n, device=env.device)
    entered = torch.zeros(n, device=env.device, dtype=torch.bool)

    for k in range(steps):
        env.cmd.copy_(cmd_t)
        act, _ = _policy_step_action(policy, env, obs, k * env.policy_dt)
        obs, _, _, _, done, info = env.step(act, auto_reset=False)
        failed |= info['failed']
        alive = (~failed).float()
        in_p_m = (info['in_pipe_frac'] > 0.05) & (~failed)
        entered |= in_p_m
        _, _, arc_now = env._eval_pipe_state(env.core.x)
        arc_max = torch.maximum(arc_max, arc_now)
        w_mean_sum += info['wall_mean_n'].float() * in_p_m.float()
        w_max_seen = torch.maximum(w_max_seen, info['wall_max_n'].float() * alive)
        in_pipe_vx_sum += info['vx_cm_s'].float() * in_p_m.float()
        in_pipe_cnt += in_p_m.float()
        cot_sum += info['cot'].float() * alive
        alive_cnt += alive

    rows: list[dict[str, Any]] = []
    for i, r_id in enumerate(reg_ids):
        name = V2_REGIME_NAMES[r_id]
        ipc = float(in_pipe_cnt[i].item())
        arc_prog = float((arc_max[i] - arc0[i]).item())
        head_disp = float((x0[i] - env.core.x[i, 11, 0]).item())
        rows.append({
            'pipe': name,
            'entered_pipe': bool(entered[i].item()),
            'arc_progress_m': round(arc_prog, 3),
            'head_fwd_m': round(head_disp, 3),
            'in_pipe_vx_mm_s': round(float(in_pipe_vx_sum[i].item() / max(ipc, 1.0)) * 10.0, 2) if ipc > 0 else 0.0,
            'in_pipe_wall_mean_n': round(float(w_mean_sum[i].item() / max(ipc, 1.0)), 3) if ipc > 0 else 0.0,
            'wall_max_n': round(float(w_max_seen[i].item()), 3),
            'cot': round(float(cot_sum[i].item() / max(float(alive_cnt[i].item()), 1.0)), 3),
            'progressed_gt_0p8m': bool(max(arc_prog, head_disp) >= 0.80 and (not bool(failed[i].item()))),
            'failed': bool(failed[i].item()),
        })
    del env
    return {
        'cmd_vx_mm_s': round(cmd_vx_mm_s, 1),
        'duration_s': round(duration_s, 1),
        'entered_count': int(sum(1 for r in rows if r['entered_pipe'])),
        'progressed_count': int(sum(1 for r in rows if r['progressed_gt_0p8m'])),
        'failed_count': int(sum(1 for r in rows if r['failed'])),
        'mean_in_pipe_vx_mm_s': round(float(np.mean([r['in_pipe_vx_mm_s'] for r in rows])), 2),
        'mean_in_pipe_wall_n': round(float(np.mean([r['in_pipe_wall_mean_n'] for r in rows])), 3),
        'max_wall_n': round(float(max(r['wall_max_n'] for r in rows)), 3),
        'pipes': rows,
    }


@torch.no_grad()
def evaluate_three_zone_phase_transition(
    policy: nn.Module | CPGController,
    task: V2ThesisTaskConfig,
    *,
    device: str | torch.device,
    duration_s: float = 26.0,
    pipe_len: float = 1.15,
    r_in: float = 0.118,
    cmd_vx_mm_s: float = 135.0,
    save_npz_path: str | Path | None = None,
    seed: int = 3003,
) -> dict[str, Any]:
    """E2b: Continuous 3-zone phase transition (Open Hard -> 236 mm ID Pipe -> Soft Soil)."""
    t_cfg = replace(task, stage=3, episode_seconds=duration_s + 5.0, command_switch_s=duration_s + 5.0)
    env = _make_fp64_env(1, t_cfg, device=device, seed=seed, forced_regime=0, forced_terrain=0)
    obs, _, _ = env.reset()
    zones = env.set_three_zone_pipe_soil(pipe_len=pipe_len, r_in=r_in, x_soil_gap=0.08, k_wall=3400.0, soil_terrain='soil')
    cmd_t = torch.tensor([[cmd_vx_mm_s * 1e-3, 0.0, 0.0]], device=env.device, dtype=env.dtype)
    env.cmd.copy_(cmd_t)
    _sync_cmd_in_history(env)
    obs = env.history.clone()

    x_head_start = float(env.core.x[0, 11, 0].item())
    x_com_start = float(env.core.x[0, :12, 0].mean().item())
    steps = max(2, round(duration_s / env.policy_dt))

    ts, xs_head, xs_com, ys_com, vxs, wzs, w_means, w_maxs, in_pf, soil_w, yaw_rms, ten_rms, cots = (
        [] for _ in range(13)
    )
    est_vx_l, gt_vx_l, est_wc_l, gt_wc_l, est_dr_l, gt_dr_l = ([] for _ in range(6))
    plate_xyz = []
    failed = False
    vx_scale = max(0.05, float(env.task.vx_max_mm_s) * 1e-3)

    for k in range(steps):
        env.cmd.copy_(cmd_t)
        act, est_p = _policy_step_action(policy, env, obs, k * env.policy_dt)
        obs, _, est_tgt, _, _, info = env.step(act, auto_reset=False)
        if bool(info['failed'][0].item()):
            failed = True
            break
        px = env.core.x[0, :12, :3].cpu().numpy()
        plate_xyz.append(px)
        t_now = (k + 1) * env.policy_dt
        ts.append(t_now)
        xs_head.append(float(px[11, 0]))
        xs_com.append(float(px[:, 0].mean()))
        ys_com.append(float(px[:, 1].mean()))
        vxs.append(float(info['vx_cm_s'][0].item()) * 10.0)
        wzs.append(float(info['wz_rad_s'][0].item()))
        w_means.append(float(info['wall_mean_n'][0].item()))
        w_maxs.append(float(info['wall_max_n'][0].item()))
        in_pf.append(float(info['in_pipe_frac'][0].item()))
        soil_w.append(float(env.terrain_weights[0, 2].item()))
        # Yaw & tendon RMS directly from actual servo/joint angles
        yaw_deg = torch.rad2deg(env.prev_yaw[0]).float()
        ten_deg = torch.rad2deg(env.prev_ten[0] - env.ten_neutral).float()
        yaw_rms.append(float(yaw_deg.square().mean().sqrt().item()))
        ten_rms.append(float(ten_deg.square().mean().sqrt().item()))
        cots.append(float(info['cot'][0].item()))
        if est_p is not None:
            ep = est_p[0].cpu().numpy()
            et = est_tgt[0].cpu().numpy()
            est_vx_l.append(float(ep[0]) * vx_scale * 1000.0)
            gt_vx_l.append(float(et[0]) * vx_scale * 1000.0)
            est_wc_l.append(float(ep[3]))
            gt_wc_l.append(float(et[3]))
            est_dr_l.append(float(ep[5]))
            gt_dr_l.append(float(et[5]))

    arr_x_h = np.asarray(xs_head)
    arr_in_p = np.asarray(in_pf)
    arr_soil = np.asarray(soil_w)
    arr_vx = np.asarray(vxs)
    arr_yaw = np.asarray(yaw_rms)
    arr_ten = np.asarray(ten_rms)
    arr_wm = np.asarray(w_means)
    arr_wx = np.asarray(w_maxs)
    arr_cot = np.asarray(cots)

    z1 = (arr_in_p < 0.05) & (arr_soil < 0.10)
    z2 = (arr_in_p >= 0.05) & (arr_soil < 0.50)
    z3 = (arr_soil >= 0.50)

    policy_dt = float(env.policy_dt)

    def _zstat(mask: np.ndarray) -> dict[str, Any]:
        if not np.any(mask):
            return {'duration_s': 0.0, 'vx_mm_s': 0.0, 'yaw_rms_deg': 0.0, 'ten_rms_deg': 0.0, 'wall_mean_n': 0.0, 'wall_max_n': 0.0, 'cot': 0.0}
        return {
            'duration_s': round(float(mask.sum() * policy_dt), 2),
            'vx_mm_s': round(float(arr_vx[mask].mean()), 2),
            'yaw_rms_deg': round(float(arr_yaw[mask].mean()), 2),
            'ten_rms_deg': round(float(arr_ten[mask].mean()), 2),
            'wall_mean_n': round(float(arr_wm[mask].mean()), 3),
            'wall_max_n': round(float(arr_wx[mask].max()), 3),
            'cot': round(float(arr_cot[mask].mean()), 3),
        }

    net_fwd_mm = float((x_com_start - (xs_com[-1] if xs_com else x_com_start)) * 1000.0)
    exited_pipe = bool(arr_x_h.size > 0 and float(arr_x_h.min()) < zones['x_pipe_exit'])
    entered_soil = bool(np.any(z3))

    if save_npz_path is not None:
        out_p = Path(save_npz_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_p,
            t=np.asarray(ts, dtype=np.float32),
            x_head=arr_x_h.astype(np.float32),
            x_com=np.asarray(xs_com, dtype=np.float32),
            y_com=np.asarray(ys_com, dtype=np.float32),
            vx_mm_s=arr_vx.astype(np.float32),
            wz_rad_s=np.asarray(wzs, dtype=np.float32),
            wall_mean_n=arr_wm.astype(np.float32),
            wall_max_n=arr_wx.astype(np.float32),
            in_pipe_frac=arr_in_p.astype(np.float32),
            soil_weight=arr_soil.astype(np.float32),
            yaw_rms_deg=arr_yaw.astype(np.float32),
            ten_rms_deg=arr_ten.astype(np.float32),
            cot=arr_cot.astype(np.float32),
            plate_xyz=np.asarray(plate_xyz, dtype=np.float32),
            x_pipe_entry=np.array([zones['x_pipe_entry']], dtype=np.float32),
            x_pipe_exit=np.array([zones['x_pipe_exit']], dtype=np.float32),
            x_soil_start=np.array([zones['x_soil_start']], dtype=np.float32),
            est_vx_mm_s=np.asarray(est_vx_l, dtype=np.float32),
            gt_vx_mm_s=np.asarray(gt_vx_l, dtype=np.float32),
            est_wall_conf=np.asarray(est_wc_l, dtype=np.float32),
            gt_wall_conf=np.asarray(gt_wc_l, dtype=np.float32),
            est_drag=np.asarray(est_dr_l, dtype=np.float32),
            gt_drag=np.asarray(gt_dr_l, dtype=np.float32),
        )

    est_stats: dict[str, Any] = {}
    if est_vx_l:
        ev, gv = np.asarray(est_vx_l), np.asarray(gt_vx_l)
        ew, gw = np.asarray(est_wc_l), np.asarray(gt_wc_l)
        ed, gd = np.asarray(est_dr_l), np.asarray(gt_dr_l)
        est_stats = {
            'vx_mae_mm_s': round(float(np.abs(ev - gv).mean()), 2),
            'vx_r': round(_pearson_r(ev, gv), 4),
            'wall_conf_mae': round(float(np.abs(ew - gw).mean()), 4),
            'wall_conf_r': round(_pearson_r(ew, gw), 4),
            'drag_mae': round(float(np.abs(ed - gd).mean()), 4),
            'drag_r': round(_pearson_r(ed, gd), 4),
        }

    del env
    return {
        'zones': {k: round(float(v), 4) for k, v in zones.items()},
        'failed': failed,
        'duration_s': round(float(ts[-1]) if ts else 0.0, 2),
        'net_fwd_mm': round(net_fwd_mm, 1),
        'head_travel_m': round(float(x_head_start - (xs_head[-1] if xs_head else x_head_start)), 3),
        'entered_pipe': bool(np.any(arr_in_p >= 0.05)),
        'exited_pipe': exited_pipe,
        'entered_soil': entered_soil,
        'zone1_hard': _zstat(z1),
        'zone2_pipe': _zstat(z2),
        'zone3_soil': _zstat(z3),
        'estnet': est_stats,
    }


@torch.no_grad()
def evaluate_five_terrains(
    policy: nn.Module | CPGController,
    task: V2ThesisTaskConfig,
    *,
    device: str | torch.device,
    duration_s: float = 12.0,
    warmup_s: float = 2.0,
    cmd_vx_mm_s: float = 120.0,
    seed: int = 4004,
) -> dict[str, Any]:
    """E3: 5-terrain evaluation (hard, sand, soil, gravel, grass) on exact FP64 physics."""
    n = len(V2_THESIS_TERRAIN_NAMES)
    t_cfg = replace(task, stage=3, episode_seconds=duration_s + 5.0, command_switch_s=duration_s + 5.0)
    env = _make_fp64_env(n, t_cfg, device=device, seed=seed, forced_regime=9)
    env.reset()
    env.terrain_id.copy_(torch.arange(n, device=env.device))
    env.regime_id.fill_(9)
    env.core.pipe_cfg[:] = env._pipe_off_row[None, :]
    env._apply_terrain_profile(torch.eye(n, device=env.device, dtype=env.dtype))
    cmd_t = torch.tensor([[cmd_vx_mm_s * 1e-3, 0.0, 0.0]], device=env.device, dtype=env.dtype).expand(n, -1).clone()
    env.cmd.copy_(cmd_t)
    _sync_cmd_in_history(env)
    obs = env.history.clone()

    x0 = env.core.x[:, :12, 0].mean(dim=1).clone()
    steps = max(2, round(duration_s / env.policy_dt))
    w_step = max(1, round(warmup_s / env.policy_dt))
    vx_sum = torch.zeros(n, device=env.device)
    cot_sum = torch.zeros(n, device=env.device)
    rut_max = torch.zeros(n, device=env.device)
    slip_sum = torch.zeros(n, device=env.device)
    evx_err = torch.zeros(n, device=env.device)
    edr_err = torch.zeros(n, device=env.device)
    cnt = torch.zeros(n, device=env.device)
    failed = torch.zeros(n, device=env.device, dtype=torch.bool)
    has_est = False
    vx_scale = max(0.05, float(env.task.vx_max_mm_s) * 1e-3)

    for k in range(steps):
        env.cmd.copy_(cmd_t)
        act, est_p = _policy_step_action(policy, env, obs, k * env.policy_dt)
        obs, _, est_tgt, _, _, info = env.step(act, auto_reset=False)
        failed |= info['failed']
        if k >= w_step:
            alive = (~failed).float()
            vx_sum += info['vx_body_cm_s'].float() * alive
            cot_sum += info['cot'].float() * alive
            rut_max = torch.maximum(rut_max, info['rut_m'].float() * 1000.0 * alive)
            slip_sum += info['slip_ratio'].float() * alive
            if est_p is not None:
                has_est = True
                evx_err += (est_p[:, 0] - est_tgt[:, 0]).abs().float() * vx_scale * 1000.0 * alive
                edr_err += (est_p[:, 5] - est_tgt[:, 5]).abs().float() * alive
            cnt += alive

    denom = cnt.clamp_min(1.0)
    x1 = env.core.x[:, :12, 0].mean(dim=1)
    per_t: dict[str, Any] = {}
    for i, name in enumerate(V2_THESIS_TERRAIN_NAMES):
        per_t[name] = {
            'vx_mm_s': round(float((vx_sum[i] / denom[i]).item()) * 10.0, 2),
            'dist_m': round(float((x0[i] - x1[i]).item()), 3),
            'cot': round(float((cot_sum[i] / denom[i]).item()), 3),
            'rut_mm': round(float(rut_max[i].item()), 3),
            'slip_ratio': round(float((slip_sum[i] / denom[i]).item()), 3),
            'est_vx_mae_mm_s': round(float((evx_err[i] / denom[i]).item()), 2) if has_est else None,
            'est_drag_mae': round(float((edr_err[i] / denom[i]).item()), 4) if has_est else None,
            'failed': bool(failed[i].item()),
        }
    del env
    return {
        'cmd_vx_mm_s': round(cmd_vx_mm_s, 1),
        'duration_s': round(duration_s, 1),
        'failed_count': int(failed.sum().item()),
        'mean_vx_mm_s': round(float(np.mean([v['vx_mm_s'] for v in per_t.values()])), 2),
        'mean_cot': round(float(np.mean([v['cot'] for v in per_t.values()])), 3),
        'terrains': per_t,
    }


@torch.no_grad()
def evaluate_z2_symmetry(
    raw_model: nn.Module,
    *,
    frame_size: int,
    history_len: int,
    action_size: int = ACTION_DIM,
    est_size: int = EST_DIM,
    seed: int = 123,
) -> dict[str, Any]:
    """E4: Measure static Z2 mirror asymmetry before vs after GroupEquivariantPolicyWrapper."""
    dev = next(raw_model.parameters()).device
    raw_model.eval()
    eq_exact = GroupEquivariantPolicyWrapper(
        raw_model,
        frame_size=frame_size,
        action_size=action_size,
        est_size=est_size,
        batched=False,
        saddle_break_tol=0.0,
    ).to(dev).eval()
    gen = torch.Generator(device=dev).manual_seed(seed)
    mean_f = raw_model.obs_norm.mean.detach().float().view(1, 1, -1)
    std_f = raw_model.obs_norm.var.detach().clamp_min(1e-6).sqrt().float().view(1, 1, -1)
    obs = mean_f + 0.75 * std_f * torch.randn((128, history_len, frame_size), generator=gen, device=dev)
    m_obs = eq_exact.mirror_obs(obs)

    raw_a = raw_model.action(obs)
    raw_am = raw_model.action(m_obs)
    raw_diff = (raw_am - eq_exact.mirror_action(raw_a)).abs()

    eq_a = eq_exact.action(obs)
    eq_am = eq_exact.action(m_obs)
    eq_diff = (eq_am - eq_exact.mirror_action(eq_a)).abs()

    out: dict[str, Any] = {
        'action_asym_before_mean': round(float(raw_diff.mean().item()), 6),
        'action_asym_before_max': round(float(raw_diff.max().item()), 6),
        'action_asym_after_exact_max': float(eq_diff.max().item()),
    }
    if hasattr(raw_model, 'action_with_estimate') and est_size > 0:
        _, raw_e = raw_model.action_with_estimate(obs)
        _, raw_em = raw_model.action_with_estimate(m_obs)
        _, eq_e = eq_exact.action_with_estimate(obs)
        _, eq_em = eq_exact.action_with_estimate(m_obs)
        out['est_asym_before_max'] = round(float((raw_em - eq_exact.mirror_est(raw_e)).abs().max().item()), 6)
        out['est_asym_after_exact_max'] = float((eq_em - eq_exact.mirror_est(eq_e)).abs().max().item())
    return out


@torch.no_grad()
def run_quick_fp64_eval(
    model: nn.Module,
    task: V2ThesisTaskConfig,
    *,
    device: str | torch.device,
    duration_s: float = 8.0,
    seed: int = 777,
) -> dict[str, float]:
    """Fast 8-track exact FP64 checkpoint selector used during training."""
    # 0: open_hard 140, 1: turn_L +0.20, 2: turn_R -0.20, 3: straight_pipe,
    # 4: bend90_pipe, 5: sand 120, 6: soil 120, 7: grass 120
    dev = torch.device(device)
    t_cfg = replace(task, stage=3, episode_seconds=duration_s + 3.0, command_switch_s=duration_s + 3.0)
    env = _make_fp64_env(8, t_cfg, device=dev, seed=seed)
    obs, _, _ = env.reset()
    env.terrain_id.copy_(torch.tensor([0, 0, 0, 0, 0, 1, 2, 4], device=dev, dtype=torch.long))
    env.regime_id.copy_(torch.tensor([0, 0, 0, 1, 2, 9, 9, 9], device=dev, dtype=torch.long))
    env.core.pipe_cfg[:] = env._pipe_off_row[None, :]
    pipe_rows = env.core.pipe_cfg[3:5].clone()
    _set_deterministic_pipes(env, [0, 0, 0, 1, 2, 0, 0, 0], x_ahead_m=0.20)
    env.core.pipe_cfg[[0, 1, 2, 5, 6, 7]] = env._pipe_off_row[None, :]
    env._pipe_cfg_sig = (-1, -1, -1)
    env._apply_terrain_profile(F.one_hot(env.terrain_id, num_classes=env.n_terrains).to(dtype=env.dtype))

    cmd_t = torch.tensor([
        [0.140,  0.00, 0.0],
        [0.100,  0.20, 0.0],
        [0.100, -0.20, 0.0],
        [0.130,  0.00, 0.0],
        [0.130,  0.00, 0.0],
        [0.120,  0.00, 0.0],
        [0.120,  0.00, 0.0],
        [0.120,  0.00, 0.0],
    ], device=dev, dtype=env.dtype)
    env.cmd.copy_(cmd_t)
    _sync_cmd_in_history(env)
    obs = env.history.clone()

    was_train = model.training
    model.eval()
    steps = max(2, round(duration_s / env.policy_dt))
    vx_sum = torch.zeros(8, device=dev)
    wz_sum = torch.zeros(8, device=dev)
    cot_sum = torch.zeros(8, device=dev)
    wall_sum = torch.zeros(8, device=dev)
    failed = torch.zeros(8, device=dev, dtype=torch.bool)
    for k in range(steps):
        env.cmd.copy_(cmd_t)
        act, _ = _policy_step_action(model, env, obs, k * env.policy_dt)
        obs, _, _, _, _, info = env.step(act, auto_reset=False)
        failed |= info['failed']
        alive = (~failed).float()
        vx_sum += info['vx_cm_s'].float() * alive
        wz_sum += info['wz_rad_s'].float() * alive
        cot_sum += info['cot'].float() * alive
        wall_sum += info['wall_mean_n'].float() * alive

    if was_train:
        model.train()
    vx_m = (vx_sum / steps).cpu().numpy() * 10.0  # mm/s
    wz_m = (wz_sum / steps).cpu().numpy()
    cot_m = (cot_sum / steps).cpu().numpy()
    wall_m = (wall_sum / steps).cpu().numpy()
    fail_n = int(failed.sum().item())
    vx_mae = float(np.mean(np.abs(vx_m - np.array([140, 100, 100, 130, 130, 120, 120, 120]))))
    wz_mae = float(0.5 * (abs(wz_m[1] - 0.20) + abs(wz_m[2] + 0.20)))
    mean_cot = float(np.mean(cot_m))
    pipe_wall = float(0.5 * (wall_m[3] + wall_m[4]))
    score = 100.0 - 0.45 * vx_mae - 60.0 * wz_mae - 2.0 * mean_cot - 3.0 * pipe_wall - 25.0 * fail_n
    del env, pipe_rows
    return {
        'score': round(score, 3),
        'vx_mae_mm_s': round(vx_mae, 2),
        'wz_mae_rad_s': round(wz_mae, 4),
        'mean_cot': round(mean_cot, 3),
        'pipe_wall_mean_n': round(pipe_wall, 3),
        'failed_count': float(fail_n),
    }


def evaluate_policy_or_baseline(
    *,
    ckpt_path: str | Path | None = None,
    baseline: str | None = None,
    equivariant: bool = False,
    wood_calibrated: bool = False,
    device: str | torch.device = 'cuda',
    save_3zone_npz: str | Path | None = None,
    quick_only: bool = False,
) -> dict[str, Any]:
    dev = torch.device(device if (str(device) != 'cuda' or torch.cuda.is_available()) else 'cpu')
    t0 = time.perf_counter()

    if baseline is not None:
        task = V2ThesisTaskConfig(stage=3, include_q_err=True, include_path_obs=False, domain_rand=False, noise=False)
        policy: nn.Module | CPGController = CPGController(baseline, yaw_action_limit_deg=task.yaw_action_limit_deg)
        raw_model: nn.Module | None = None
        label = baseline
        arch = 'cpg'
        frame_sz = get_frame_dim(include_q_err=True, include_path_obs=False)
        hist_len = task.history_len
    elif ckpt_path is not None:
        ckpt = torch.load(Path(ckpt_path), map_location=dev, weights_only=False)
        raw_model = build_autonomous_model_from_ckpt(ckpt, device=dev)
        inc_qe = bool(ckpt.get('include_q_err', True))
        inc_po = bool(ckpt.get('include_path_obs', False))
        task_raw = ckpt.get('task') or {}
        task = V2ThesisTaskConfig(
            include_q_err=inc_qe,
            include_path_obs=inc_po,
            history_len=int(ckpt.get('history_len', 24)),
            policy_dt_s=float(task_raw.get('policy_dt_s', 0.06)),
            sensor_dt_s=float(task_raw.get('sensor_dt_s', 0.02)),
            physics_dt_s=float(task_raw.get('physics_dt_s', 0.001)),
            elements_per_strip=int(task_raw.get('elements_per_strip', 8)),
            yaw_action_limit_deg=float(task_raw.get('yaw_action_limit_deg', 29.0)),
            stage=3,
            domain_rand=False,
            noise=False,
        )
        frame_sz = int(ckpt['frame_size'])
        hist_len = int(ckpt['history_len'])
        arch = str(ckpt.get('arch', 'estnet'))
        if equivariant:
            policy = GroupEquivariantPolicyWrapper(
                raw_model,
                frame_size=frame_sz,
                action_size=int(ckpt.get('action_size', ACTION_DIM)),
                est_size=int(ckpt.get('est_size', EST_DIM)),
                batched=False,
                saddle_break_tol=0.02,
            ).to(dev).eval()
        else:
            policy = raw_model
        label = f'{Path(ckpt_path).parent.name}/{Path(ckpt_path).name}' + ('+Z2' if equivariant else '')
    else:
        raise ValueError('Must specify either ckpt_path or baseline')

    if quick_only:
        res: dict[str, Any] = {
            'label': label,
            'arch': arch,
            'robot_model': 'integrated_head_v2',
            'quick': run_quick_fp64_eval(policy, task, device=dev),  # type: ignore[arg-type]
        }
        return res

    e1_hard = evaluate_open_tracking(policy, task, device=dev, wood_calibrated=False)
    e1_wood = evaluate_open_tracking(policy, task, device=dev, wood_calibrated=True) if wood_calibrated else None
    e2_pipes = evaluate_all_pipes(policy, task, device=dev)
    e2_3zone = evaluate_three_zone_phase_transition(policy, task, device=dev, save_npz_path=save_3zone_npz)
    e3_terr = evaluate_five_terrains(policy, task, device=dev)
    e4_sym = (
        evaluate_z2_symmetry(raw_model, frame_size=frame_sz, history_len=hist_len)
        if raw_model is not None
        else None
    )
    elapsed = time.perf_counter() - t0
    return {
        'label': label,
        'arch': arch,
        'equivariant': bool(equivariant),
        'robot_model': 'integrated_head_v2',
        'solver': 'fused_cuda_fp64' if dev.type == 'cuda' else 'segment_lu_fp64',
        'frame_size': frame_sz,
        'history_len': hist_len,
        'elapsed_s': round(elapsed, 2),
        'E1_open_hard': e1_hard,
        'E1_open_wood': e1_wood,
        'E2a_all_pipes': e2_pipes,
        'E2b_three_zone': e2_3zone,
        'E3_five_terrains': e3_terr,
        'E4_z2_symmetry': e4_sym,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description='Exact FP64 evaluator & CPG baseline suite for 6-segment integrated_head_v2.')
    ap.add_argument('--ckpt', type=str, default=None, help='Path to trained checkpoint (.pt)')
    ap.add_argument('--baseline', type=str, default=None, choices=['cpg_snake', 'cpg_worm', 'cpg_hybrid', 'all_cpg'])
    ap.add_argument('--equivariant', action='store_true', help='Wrap neural policy with GroupEquivariantPolicyWrapper')
    ap.add_argument('--wood-calibrated', action='store_true', help='Also evaluate E1 on wood_calibrated surface')
    ap.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--save-3zone-npz', type=str, default=None)
    ap.add_argument('--out', type=str, required=True, help='Output JSON path')
    args = ap.parse_args(argv)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if args.baseline == 'all_cpg':
        payload: dict[str, Any] = {'robot_model': 'integrated_head_v2', 'baselines': {}}
        for name in ('cpg_snake', 'cpg_worm', 'cpg_hybrid'):
            print(f'[eval] Running FP64 baseline {name} ...', flush=True)
            res = evaluate_policy_or_baseline(
                baseline=name,
                wood_calibrated=args.wood_calibrated,
                device=args.device,
                save_3zone_npz=(str(Path(args.save_3zone_npz).with_name(f'{name}_3zone.npz')) if args.save_3zone_npz else None),
            )
            payload['baselines'][name] = res
            print(
                f"  -> E1 vx_mae={res['E1_open_hard']['vx_mae_mm_s']} mm/s | "
                f"E2b 3-zone fwd={res['E2b_three_zone']['net_fwd_mm']} mm "
                f"pipe_wall={res['E2b_three_zone']['zone2_pipe']['wall_mean_n']} N "
                f"(exit={res['E2b_three_zone']['exited_pipe']}) | "
                f"E3 soil={res['E3_five_terrains']['terrains']['soil']['vx_mm_s']} mm/s "
                f"({res['elapsed_s']} s)",
                flush=True,
            )
    else:
        payload = evaluate_policy_or_baseline(
            ckpt_path=args.ckpt,
            baseline=args.baseline,
            equivariant=args.equivariant,
            wood_calibrated=args.wood_calibrated,
            device=args.device,
            save_3zone_npz=args.save_3zone_npz,
        )
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[eval] Saved -> {out_p}', flush=True)


if __name__ == '__main__':
    main()
