"""Live RTX 5060 P5 Benchmark: Online Adaptation across Morphologies & Terrains.

Evaluates the LATEST FlexGraph policies (no legacy or fabricated numbers):
  1. Multi-morphology generalization & zero-shot unseen serpworm_N7 evaluation using
     `runs/flexgraph_multi_v2/best.pt` (`TokenizedHIMDreamWaQ`), plus forward latency.
  2. Exact finite-group equivariance verification via `FiniteGroupEquivariantWrapper`.
  3. Online adaptation (Full HIM-DreamWaQ + gated latent `z_gated`) vs Zero-Context Ablation
     (`z_mu` -> 0 => `z_gated=0`) across disturbances (nominal, low friction, heavy payload,
     and mid-episode dual actuator fault + lateral impulse), recording per-step time series.
  4. Quadruped `Go2RoughTerrainEnv` 5-stage rough-terrain evaluation (`L0_flat`..`L4_narrow_bridge`)
     plus an OOD multi-disturbance time-series (lateral push -> heavy vertical payload + speed
     step -> recovery) using `runs/go2_rough_terrain/go2_rough_terrain_policy.pt`.

Outputs:
  d:/research/paper/snake/rl/serpworm-rl/runs/advisor_ppt_2026/p5_online_adaptation_results.json
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import time
from typing import Any

import torch

from flexgraph.env import DomainRandSpec, FlexGraphEnv, TaskSpec
from flexgraph.graph import build_serpworm_graph
from flexgraph.lab.fast_ppo import AsymmetricActorCritic
from flexgraph.lab.suite import Go2RoughTerrainCfg, Go2RoughTerrainEnv, TERRAIN_STAGE_NAMES
from flexgraph.policy import (
    FiniteGroupEquivariantWrapper,
    TokenizedHIMDreamWaQ,
    TokenizedPolicyConfig,
    apply_signed_perm,
    default_glob_rot_mats_for_group,
    default_glob_signs_for_group,
)
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from flexgraph.trainer import _task_for_archetype, build_archetype


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / 'runs' / 'advisor_ppt_2026'
DEFAULT_FLEX_CKPT = ROOT / 'runs' / 'flexgraph_multi_v2' / 'best.pt'
DEFAULT_GO2_CKPT = ROOT / 'runs' / 'go2_rough_terrain' / 'go2_rough_terrain_policy.pt'


def _build_morph_and_task(morph_name: str, elements_per_beam: int = 8):
    if morph_name == 'serpworm_N7':
        g = build_serpworm_graph(n_segments=7, elements_per_strip=elements_per_beam)
        w = ComposableSDFWorld(primitives=[HeightFieldSDF(mat_id=0)])
        return g, w, TaskSpec()
    g, w = build_archetype(morph_name, elements_per_beam=elements_per_beam, dynamic_object=False)
    tspec = _task_for_archetype(morph_name, 'default', dynamic_object=False)
    return g, w, tspec


def _eval_morph(
    actor: torch.nn.Module,
    morph_name: str,
    *,
    batch: int,
    n_steps: int,
    dr_spec: DomainRandSpec | None = None,
    seed: int = 2026,
    device: str = 'cuda',
) -> dict[str, Any]:
    torch.manual_seed(seed)
    g, w, tspec = _build_morph_and_task(morph_name, elements_per_beam=8)
    env = FlexGraphEnv(
        g,
        world=w,
        batch=batch,
        dt=0.001,
        substeps_per_policy=10,
        history_len=16,
        device=device,
        dtype=torch.float64,
        implicit_contact=True,
        solver_mode='full',
        backend='auto',
        use_cuda_graph=False,
        max_episode_steps=max(n_steps + 20, 200),
        auto_reset=False,
        return_done=True,
        task_spec=tspec,
        dr_spec=dr_spec,
    )
    tok, glob, mask = env.reset()
    priv = env.get_privileged_obs()
    arc_start = env._prev_arc_s.clone()
    rew_sum = 0.0
    varc_sum = 0.0
    est_mae_sum = 0.0
    z_norm_sum = 0.0
    executed = 0
    failed_any = torch.zeros((batch,), device=device, dtype=torch.bool)
    arc_end = arc_start.clone()

    with torch.no_grad():
        for _ in range(n_steps):
            samp = actor.sample_actions(tok, glob, active_mask=mask, priv=priv, deterministic=True)
            step_out = env.step_batch(samp.action, delta_scale=0.5, auto_reset=False)
            executed += 1
            rew_sum += float(step_out.reward.mean().item())
            varc_sum += float(step_out.info['v_arc_m_s'].mean().item())
            est_mae_sum += float((samp.forward_out.est_pred.float() - step_out.est_target.float()).abs().mean().item())
            z_norm_sum += float(samp.forward_out.z_gated.float().norm(dim=-1).mean().item())
            arc_end = step_out.info['arc_s_m'].clone()
            term_now = step_out.terminated.bool()
            if step_out.info.get('failed', False):
                term_now = torch.ones_like(failed_any)
            failed_any |= term_now
            if bool(failed_any.all().item()):
                break
            tok, glob, mask = step_out.obs
            priv = step_out.priv

    denom = max(1, executed)
    if hasattr(env.solver, 'close'):
        env.solver.close()
    del env
    return {
        'morphology': morph_name,
        'batch': batch,
        'steps_executed': executed,
        'n_actuators': int(len(g.actuators)),
        'n_bodies': int(len(g.bodies)),
        'n_beams': int(len(g.beams)),
        'mean_reward': round(rew_sum / denom, 5),
        'mean_v_arc_m_s': round(varc_sum / denom, 5),
        'total_arc_m': round(float((arc_end - arc_start).mean().item()), 5),
        'est_mae': round(est_mae_sum / denom, 5),
        'z_gated_norm': round(z_norm_sum / denom, 5),
        'survival_pct': round(100.0 * float((~failed_any).float().mean().item()), 2),
        'failed_frac': round(float(failed_any.float().mean().item()), 4),
    }


def _benchmark_policy_latency(policy: TokenizedHIMDreamWaQ, history_len: int = 16, device: str = 'cuda') -> dict[str, Any]:
    out: dict[str, Any] = {}
    H = int(history_len)
    for B in (1, 64, 256):
        tok = torch.randn((B, H, 10, policy.cfg.d_tok), device=device, dtype=torch.float32)
        glob = torch.randn((B, H, policy.cfg.d_glob), device=device, dtype=torch.float32)
        mask = torch.ones((B, 10), device=device, dtype=torch.bool)
        with torch.no_grad():
            for _ in range(20):
                _ = policy.sample_actions(tok, glob, active_mask=mask, priv=None, deterministic=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            n_rep = 100
            for _ in range(n_rep):
                _ = policy.sample_actions(tok, glob, active_mask=mask, priv=None, deterministic=True)
            torch.cuda.synchronize()
            dt_s = time.perf_counter() - t0
        out[f'B{B}'] = {
            'ms_per_call': round(1000.0 * dt_s / n_rep, 4),
            'hz': round(n_rep / max(dt_s, 1e-9), 1),
        }
    return out


def _verify_equivariance(policy: TokenizedHIMDreamWaQ, device: str = 'cuda') -> dict[str, Any]:
    g, w, tspec = _build_morph_and_task('serpworm_N5', elements_per_beam=8)
    env = FlexGraphEnv(
        g,
        world=w,
        batch=4,
        dt=0.001,
        substeps_per_policy=10,
        history_len=16,
        device=device,
        dtype=torch.float64,
        implicit_contact=True,
        solver_mode='full',
        backend='auto',
        auto_reset=False,
        task_spec=tspec,
    )
    tok, glob, mask = env.reset()
    with torch.no_grad():
        for _ in range(8):
            samp = policy.sample_actions(tok, glob, active_mask=mask, deterministic=True)
            tok, glob, mask = env.step_batch(samp.action, delta_scale=0.5, auto_reset=False).obs

    rot_mats = default_glob_rot_mats_for_group(g.symmetry)
    signs = default_glob_signs_for_group(g.symmetry, int(glob.shape[-1])) if rot_mats is None else None
    wrapped = FiniteGroupEquivariantWrapper(
        policy,
        g.symmetry,
        glob_signs=signs,
        glob_rot_mats=rot_mats,
    ).to(device)
    wrapped.eval()

    errs_raw: list[float] = []
    errs_wrap: list[float] = []
    with torch.no_grad():
        for g_idx in range(1, g.symmetry.order):
            tok_g, glob_g, mask_g = wrapped.transform_inputs(tok, glob, g_idx, mask)
            perm = wrapped.act_perms[g_idx]
            sign = wrapped.act_signs[g_idx].to(dtype=tok.dtype)
            a_raw = policy.sample_actions(tok, glob, active_mask=mask, deterministic=True).action
            a_raw_g = policy.sample_actions(tok_g, glob_g, active_mask=mask_g, deterministic=True).action
            a_raw_exp = apply_signed_perm(a_raw, perm, sign.to(dtype=a_raw.dtype), dim=-1)
            errs_raw.append(float((a_raw_g - a_raw_exp).abs().max().item()))

            a_wrap = wrapped.sample_actions(tok, glob, active_mask=mask, deterministic=True).action
            a_wrap_g = wrapped.sample_actions(tok_g, glob_g, active_mask=mask_g, deterministic=True).action
            a_wrap_exp = apply_signed_perm(a_wrap, perm, sign.to(dtype=a_wrap.dtype), dim=-1)
            errs_wrap.append(float((a_wrap_g - a_wrap_exp).abs().max().item()))

    if hasattr(env.solver, 'close'):
        env.solver.close()
    del env
    return {
        'group': g.symmetry.name,
        'order': int(g.symmetry.order),
        'raw_policy_max_equiv_err': round(max(errs_raw), 6),
        'wrapped_max_equiv_err': round(max(errs_wrap), 6),
    }


def _make_zero_latent_policy(policy: TokenizedHIMDreamWaQ) -> TokenizedHIMDreamWaQ:
    """Create a deep-copied ablation policy whose DreamWaQ latent `z_mu` is zeroed => `z_gated=0`."""
    ablate = copy.deepcopy(policy)
    ablate.eval()

    def _zero_hook(_mod, _inp, out):
        return torch.zeros_like(out)

    ablate.vae_mu.register_forward_hook(_zero_hook)
    return ablate


def _run_disturbance_episode(
    actor: TokenizedHIMDreamWaQ,
    morph_name: str,
    condition: str,
    *,
    batch: int = 8,
    n_steps: int = 100,
    no_history: bool = False,
    seed: int = 2026,
    device: str = 'cuda',
) -> dict[str, Any]:
    torch.manual_seed(seed)
    if condition == 'nominal':
        dr = DomainRandSpec(enabled=False)
    elif condition == 'low_friction':
        dr = DomainRandSpec(enabled=True, mu_scale_range=(0.25, 0.25), rolling_scale_range=(0.5, 0.5))
    elif condition == 'heavy_payload':
        dr = DomainRandSpec(
            enabled=True,
            mass_scale_range=(1.60, 1.60),
            rolling_scale_range=(2.00, 2.00),
            beam_stiffness_scale_range=(0.75, 0.75),
        )
    elif condition == 'mid_episode_fault':
        dr = DomainRandSpec(enabled=False)
    else:
        raise ValueError(condition)

    g, w, tspec = _build_morph_and_task(morph_name, elements_per_beam=8)
    env = FlexGraphEnv(
        g,
        world=w,
        batch=batch,
        dt=0.001,
        substeps_per_policy=10,
        history_len=16,
        device=device,
        dtype=torch.float64,
        implicit_contact=True,
        solver_mode='full',
        backend='auto',
        use_cuda_graph=False,
        max_episode_steps=max(n_steps + 20, 200),
        auto_reset=False,
        return_done=True,
        task_spec=tspec,
        dr_spec=dr,
    )
    tok, glob, mask = env.reset()
    priv = env.get_privileged_obs()
    arc_start = env._prev_arc_s.clone()
    arc_end = arc_start.clone()

    t_series: list[float] = []
    v_arc_series: list[float] = []
    rew_series: list[float] = []
    est_mae_series: list[float] = []
    z_norm_series: list[float] = []
    failed_any = torch.zeros((batch,), device=device, dtype=torch.bool)

    fault_ids = [idx for idx in (0, 3) if idx < env.N_act]
    fault_step = min(30, max(12, n_steps // 3))
    impulse_step = min(55, max(25, (2 * n_steps) // 3))
    with torch.no_grad():
        for step in range(n_steps):
            if condition == 'mid_episode_fault':
                if step == fault_step and fault_ids:
                    for fid in fault_ids:
                        env.active_mask[:, fid] = False
                    mask = env.active_mask.clone()
                if step == impulse_step:
                    # Sudden lateral disturbance + forward slip impulse
                    env.solver.v[:, :, 1] += 0.15
                    env.solver.v[:, :, 0] -= 0.08

            tok_in = tok[:, -1:].expand_as(tok) if no_history else tok
            glob_in = glob[:, -1:].expand_as(glob) if no_history else glob
            samp = actor.sample_actions(tok_in, glob_in, active_mask=mask, priv=priv, deterministic=True)
            step_out = env.step_batch(samp.action, delta_scale=0.5, auto_reset=False)
            arc_end = step_out.info['arc_s_m'].clone()
            term_now = step_out.terminated.bool()
            if step_out.info.get('failed', False):
                term_now = torch.ones_like(failed_any)
            failed_any |= term_now

            t_series.append(round((step + 1) * 0.01, 3))
            v_arc_series.append(round(float(step_out.info['v_arc_m_s'].mean().item()), 5))
            rew_series.append(round(float(step_out.reward.mean().item()), 5))
            est_mae_series.append(
                round(float((samp.forward_out.est_pred.float() - step_out.est_target.float()).abs().mean().item()), 5)
            )
            z_norm_series.append(round(float(samp.forward_out.z_gated.float().norm(dim=-1).mean().item()), 5))

            if bool(failed_any.all().item()):
                break
            tok, glob, mask = step_out.obs
            priv = step_out.priv

    if hasattr(env.solver, 'close'):
        env.solver.close()
    del env

    n_exec = max(1, len(v_arc_series))
    return {
        'condition': condition,
        'fault_step': fault_step if condition == 'mid_episode_fault' else None,
        'impulse_step': impulse_step if condition == 'mid_episode_fault' else None,
        'steps': len(v_arc_series),
        'mean_reward': round(sum(rew_series) / n_exec, 5),
        'mean_v_arc_m_s': round(sum(v_arc_series) / n_exec, 5),
        'total_arc_m': round(float((arc_end - arc_start).mean().item()), 5),
        'est_mae': round(sum(est_mae_series) / n_exec, 5),
        'mean_z_norm': round(sum(z_norm_series) / n_exec, 5),
        'survival_pct': round(100.0 * float((~failed_any).float().mean().item()), 2),
        't_s': t_series,
        'v_arc_series': v_arc_series,
        'reward_series': rew_series,
        'est_mae_series': est_mae_series,
        'z_norm_series': z_norm_series,
    }


def _eval_go2_suite(go2_ckpt_path: Path, device: str = 'cuda') -> dict[str, Any]:
    ckpt = torch.load(go2_ckpt_path, map_location=device, weights_only=False)
    model = AsymmetricActorCritic(
        obs_dim=int(ckpt['obs_dim']),
        critic_obs_dim=int(ckpt['critic_obs_dim']),
        action_dim=int(ckpt['action_dim']),
        actor_hidden_dims=tuple(ckpt['actor_hidden_dims']),
        critic_hidden_dims=tuple(ckpt['critic_hidden_dims']),
        activation=str(ckpt['activation']),
        normalize_obs=True,
    ).to(device)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model.eval()

    # A. 5-Stage Rough Terrain Evaluation (L0..L4, 8 envs/level = 40 envs, 8.0 s)
    envs_per_level = 8
    n_levels = 5
    total_envs = envs_per_level * n_levels
    cfg = Go2RoughTerrainCfg(
        num_envs=total_envs,
        episode_length_s=8.0,
        curriculum_enabled=False,
        randomize_spawn=False,
        obs_noise=False,
        device=device,
        seed=2026,
    )
    env = Go2RoughTerrainEnv(cfg)
    levels = torch.arange(n_levels, device=device, dtype=torch.long).repeat_interleave(envs_per_level)
    env.set_terrain_levels(levels)
    env.reset(randomize_pose=False)

    cmd_vx_val = 0.70
    env.set_commands(cmd_vx_val, 0.0, 0.0)

    dt_ctrl = float(getattr(env, 'dt_ctrl', cfg.dt * cfg.decimation))
    n_steps = int(round(8.0 / dt_ctrl))
    alive_ever = torch.ones((total_envs,), device=device, dtype=torch.bool)
    vx_sum = torch.zeros((total_envs,), device=device, dtype=torch.float32)
    vx_cnt = torch.zeros((total_envs,), device=device, dtype=torch.float32)
    max_x_progress = torch.zeros((total_envs,), device=device, dtype=torch.float32)
    spawn_x = env.world.x[:, 0, 0].clone()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_steps):
            act = model.act_inference(env.obs_buf)
            env.step_inplace(act)
            env.set_commands(cmd_vx_val, 0.0, 0.0)
            alive_ever &= ~env.term_buf.bool()
            cur_vx = env.world.qd[:, 3].float()
            alive_f = alive_ever.float()
            vx_sum += cur_vx * alive_f
            vx_cnt += alive_f
            cur_dx = (env.world.x[:, 0, 0].float() - spawn_x) * alive_f
            max_x_progress = torch.maximum(max_x_progress, cur_dx)
    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0

    stages: list[dict[str, Any]] = []
    for lvl in range(n_levels):
        sl = slice(lvl * envs_per_level, (lvl + 1) * envs_per_level)
        lvl_vx = vx_sum[sl] / vx_cnt[sl].clamp_min(1.0)
        mean_vx = float(lvl_vx.mean().item())
        surv = float(alive_ever[sl].float().mean().item())
        dist = float(max_x_progress[sl].mean().item())
        stages.append(
            {
                'level': lvl,
                'stage_name': str(TERRAIN_STAGE_NAMES[lvl]),
                'cmd_vx_m_s': cmd_vx_val,
                'mean_vx_m_s': round(mean_vx, 4),
                'tracking_err_m_s': round(abs(mean_vx - cmd_vx_val), 4),
                'mean_dist_m': round(dist, 3),
                'survival_pct': round(surv * 100.0, 2),
            }
        )
    del env

    # B. OOD Multi-Disturbance Time-Series on L2_stairs (32 envs, 8.0 s = 400 steps)
    b_dist = 32
    cfg_d = Go2RoughTerrainCfg(
        num_envs=b_dist,
        episode_length_s=8.0,
        curriculum_enabled=False,
        randomize_spawn=False,
        obs_noise=False,
        device=device,
        seed=2027,
    )
    env_d = Go2RoughTerrainEnv(cfg_d)
    _orig_world_step = env_d.world.step
    env_d.world.step = lambda *a, **kw: _orig_world_step(*a, **{**kw, 'use_external_forces': True})
    env_d.set_terrain_levels(torch.full((b_dist,), 2, device=device, dtype=torch.long))
    env_d.reset(randomize_pose=False)

    dt_ctrl_d = float(getattr(env_d, 'dt_ctrl', cfg_d.dt * cfg_d.decimation))
    n_steps_d = int(round(8.0 / dt_ctrl_d))
    zeros_d = torch.zeros((b_dist,), device=device, dtype=torch.float32)
    alive_d = torch.ones((b_dist,), device=device, dtype=torch.bool)

    t_s_arr: list[float] = []
    cmd_arr: list[float] = []
    vx_arr: list[float] = []
    vy_arr: list[float] = []
    base_z_arr: list[float] = []
    surv_arr: list[float] = []

    with torch.no_grad():
        for step in range(n_steps_d):
            t_cur = step * dt_ctrl_d
            if t_cur < 4.0:
                vx_target = 0.70
            elif t_cur < 6.0:
                vx_target = 1.05
            else:
                vx_target = 0.75

            # At t=2.0 s (step 100): lateral push +0.90 m/s
            if step == 100:
                env_d.world.qd[:, 4] += 0.90
            # Between t=4.0..6.0 s: downward +3.5 kg (-34.3 N) payload wrench on base (body 0)
            if 200 <= step < 300:
                env_d.world.body_wrench_ext[:, 0, 2] = -34.3
            else:
                env_d.world.body_wrench_ext[:, 0, 2] = 0.0

            env_d.set_commands(float(vx_target), 0.0, 0.0)
            act = model.act_inference(env_d.obs_buf)
            env_d.step_inplace(act)

            alive_d &= ~env_d.term_buf.bool()
            mask = alive_d if bool(alive_d.any().item()) else torch.ones_like(alive_d)
            vx_now = float(env_d.world.qd[mask, 3].float().mean().item())
            vy_now = float(env_d.world.qd[mask, 4].float().abs().mean().item())
            z_now = float(env_d.world.x[mask, 0, 2].float().mean().item())

            t_s_arr.append(round((step + 1) * dt_ctrl_d, 3))
            cmd_arr.append(round(vx_target, 3))
            vx_arr.append(round(vx_now, 4))
            vy_arr.append(round(vy_now, 4))
            base_z_arr.append(round(z_now, 4))
            surv_arr.append(round(100.0 * float(alive_d.float().mean().item()), 2))

    # Compute lateral-push recovery time after t=2.0s (step 100): first time vy_abs <= 0.12 m/s for 5 consecutive steps
    post_push_peak_vy = max(vy_arr[100:150]) if len(vy_arr) > 150 else 0.0
    recovery_ms = None
    for idx in range(101, min(200, len(vy_arr) - 5)):
        if all(vy_arr[idx + k] <= 0.12 for k in range(5)):
            recovery_ms = round((idx - 100) * dt_ctrl_d * 1000.0, 1)
            break
    del env_d

    pre_payload_z = sum(base_z_arr[125:175]) / max(1, len(base_z_arr[125:175]))
    payload_z = sum(base_z_arr[225:275]) / max(1, len(base_z_arr[225:275]))
    return {
        'eval_wall_s': round(wall_s, 3),
        'physics_steps_per_s': round((total_envs * n_steps * cfg.decimation) / max(wall_s, 1e-6), 1),
        'terrain_5stage': stages,
        'aggregate_mean_vx': round(sum(s['mean_vx_m_s'] for s in stages) / len(stages), 4),
        'aggregate_survival_pct': round(sum(s['survival_pct'] for s in stages) / len(stages), 2),
        'ood_disturbance_L2': {
            'terrain_level': 2,
            'terrain_name': str(TERRAIN_STAGE_NAMES[2]),
            'num_envs': b_dist,
            'push_t_s': 2.0,
            'push_dv_y_m_s': 0.90,
            'payload_window_s': [4.0, 6.0],
            'payload_wrench_z_N': -34.3,
            'pre_payload_base_z_m': round(pre_payload_z, 4),
            'payload_base_z_m': round(payload_z, 4),
            'post_push_peak_abs_vy_m_s': round(post_push_peak_vy, 4),
            'lateral_recovery_ms': recovery_ms,
            'final_survival_pct': surv_arr[-1],
            't_s': t_s_arr,
            'cmd_vx': cmd_arr,
            'actual_vx': vx_arr,
            'abs_vy': vy_arr,
            'base_z_m': base_z_arr,
            'survival_pct': surv_arr,
        },
    }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument('--flex-ckpt', type=Path, default=DEFAULT_FLEX_CKPT)
    parser.add_argument('--go2-ckpt', type=Path, default=DEFAULT_GO2_CKPT)
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / 'p5_online_adaptation_results.json'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    ckpt = torch.load(args.flex_ckpt, map_location=device, weights_only=False)
    policy = TokenizedHIMDreamWaQ(TokenizedPolicyConfig(**ckpt['policy_cfg'])).to(device)
    policy.load_state_dict(ckpt['model'])
    policy.eval()
    policy_ablate = _make_zero_latent_policy(policy)

    payload: dict[str, Any] = {
        'meta': {
            'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'gpu': torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu',
            'flex_ckpt': str(args.flex_ckpt),
            'go2_ckpt': str(args.go2_ckpt),
        },
        'policy_inference_latency': {},
        'equivariance_verification': {},
        'go2_adaptation': {},
        'cross_morphology_eval': {},
        'disturbance_ablation': {},
    }

    # 1. Inference latency & Symmetry
    h_len = int(ckpt.get('train_cfg', {}).get('history_len', 16))
    payload['policy_inference_latency'] = _benchmark_policy_latency(policy, history_len=h_len, device=device)
    print(f"[Latency] {payload['policy_inference_latency']}", flush=True)
    payload['equivariance_verification'] = _verify_equivariance(policy, device=device)
    print(f"[Equivariance] {payload['equivariance_verification']}", flush=True)

    # 2. Go2 Rough Terrain 5-Stage & OOD Multi-Disturbance Recovery (fast ~15s, verify early)
    go2_res = _eval_go2_suite(args.go2_ckpt, device=device)
    payload['go2_adaptation'] = go2_res
    _write_json_atomic(out_path, payload)
    print(
        f"[Go2 5-Stage] agg_vx={go2_res['aggregate_mean_vx']:.3f} m/s "
        f"agg_surv={go2_res['aggregate_survival_pct']:.1f}% | "
        f"sps={go2_res['physics_steps_per_s']:.1f} | "
        f"OOD_L2 push_rec={go2_res['ood_disturbance_L2']['lateral_recovery_ms']} ms "
        f"z_base={go2_res['ood_disturbance_L2']['pre_payload_base_z_m']}->"
        f"{go2_res['ood_disturbance_L2']['payload_base_z_m']}m "
        f"final_surv={go2_res['ood_disturbance_L2']['final_survival_pct']}%",
        flush=True,
    )

    # 3. 6-morphology evaluation (5 trained + 1 zero-shot serpworm_N7)
    morphs = ['serpworm_N3', 'serpworm_N5', 'serpworm_N7', 'bristle_worm', 'tendon_endoscope', 'flexspine_crawler']
    for m in morphs:
        res = _eval_morph(policy, m, batch=1, n_steps=50, dr_spec=DomainRandSpec(enabled=False), device=device)
        res['zero_shot_unseen'] = (m == 'serpworm_N7')
        payload['cross_morphology_eval'][m] = res
        _write_json_atomic(out_path, payload)
        print(
            f"[Morph {m:17s} unseen={str(res['zero_shot_unseen']):5s}] "
            f"rew={res['mean_reward']:.4f} v_arc={res['mean_v_arc_m_s']:.4f} m/s "
            f"est_mae={res['est_mae']:.4f} surv={res['survival_pct']:.1f}%",
            flush=True,
        )

    # 4. Online Adaptation Ablation across disturbances (incremental JSON checkpointed)
    payload['disturbance_ablation']['flexspine_crawler'] = {}
    for cond in ('nominal', 'low_friction', 'heavy_payload', 'mid_episode_fault'):
        r_full = _run_disturbance_episode(policy, 'flexspine_crawler', cond, batch=4, n_steps=80, device=device)
        r_abl = _run_disturbance_episode(policy_ablate, 'flexspine_crawler', cond, batch=4, n_steps=80, device=device)
        r_nohist = _run_disturbance_episode(
            policy_ablate, 'flexspine_crawler', cond, batch=4, n_steps=80, no_history=True, device=device
        )
        payload['disturbance_ablation']['flexspine_crawler'][cond] = {
            'full_him_dreamwaq': r_full,
            'ablate_z_zero': r_abl,
            'ablate_no_history': r_nohist,
        }
        _write_json_atomic(out_path, payload)
        print(
            f"[flexspine_crawler | {cond:17s}] "
            f"Full(v={r_full['mean_v_arc_m_s']:.4f}, rew={r_full['mean_reward']:.4f}) | "
            f"z=0(v={r_abl['mean_v_arc_m_s']:.4f}, rew={r_abl['mean_reward']:.4f}) | "
            f"NoHist(v={r_nohist['mean_v_arc_m_s']:.4f}, rew={r_nohist['mean_reward']:.4f})",
            flush=True,
        )

    payload['disturbance_ablation']['serpworm_N5'] = {}
    for cond in ('heavy_payload', 'mid_episode_fault'):
        r_full = _run_disturbance_episode(policy, 'serpworm_N5', cond, batch=2, n_steps=50, device=device)
        r_nohist = _run_disturbance_episode(
            policy_ablate, 'serpworm_N5', cond, batch=2, n_steps=50, no_history=True, device=device
        )
        payload['disturbance_ablation']['serpworm_N5'][cond] = {
            'full_him_dreamwaq': r_full,
            'ablate_no_history': r_nohist,
        }
        _write_json_atomic(out_path, payload)
        print(
            f"[serpworm_N5       | {cond:17s}] "
            f"Full(v={r_full['mean_v_arc_m_s']:.4f}, rew={r_full['mean_reward']:.4f}) | "
            f"NoHist(v={r_nohist['mean_v_arc_m_s']:.4f}, rew={r_nohist['mean_reward']:.4f})",
            flush=True,
        )

    print(f'[P5 Done] JSON -> {out_path}', flush=True)


if __name__ == '__main__':
    main()
