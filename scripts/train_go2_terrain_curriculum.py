"""Train Unitree Go2 5-Stage Automatic Rough-Terrain Curriculum (``FlexGraph-Go2-RoughTerrain-v0``).

Trains a single blind-free proprio + pure-BVH height-scan (``76D -> 12D``) policy across
5 parallel pure-triangle-mesh curriculum lanes in ``UnifiedGpuWorld`` (``sdf_world=None``):
  * Level 0: Flat runway
  * Level 1: Rolling slopes (~11 deg grade)
  * Level 2: Rough stepped boulders / boxes
  * Level 3: Ascending + plateau + descending stairs
  * Level 4: Narrow elevated balance bridge with drop-off trenches

Per-environment curriculum promotion/demotion runs branch-free on GPU with zero host sync.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any

import torch

from flexgraph.lab.fast_ppo import AsymmetricActorCritic, FastGpuPPO, FastPPOConfig
from flexgraph.lab.suite import (
    Go2RoughTerrainCfg,
    Go2RoughTerrainEnv,
    TERRAIN_STAGE_NAMES,
)

DEFAULT_GO2_ROUGH_CKPT_PATH = Path('runs/go2_rough_terrain/go2_rough_terrain_policy.pt')


@torch.no_grad()
def evaluate_go2_rough_terrain(
    model: AsymmetricActorCritic,
    *,
    envs_per_level: int = 4,
    duration_s: float = 8.0,
    cmd_vx: float = 0.70,
    device: str = 'cuda',
) -> dict[str, Any]:
    """Evaluate trained policy deterministically across ALL 5 terrain levels (0..4)."""
    n_levels = len(TERRAIN_STAGE_NAMES)
    total_envs = int(envs_per_level) * n_levels
    cfg = Go2RoughTerrainCfg(
        num_envs=total_envs,
        episode_length_s=float(duration_s) + 2.0,
        curriculum_enabled=False,
        randomize_spawn=False,
        obs_noise=False,
        device=device,
        seed=999,
    )
    env = Go2RoughTerrainEnv(cfg)
    levels = torch.arange(n_levels, device=env.device, dtype=torch.int32).repeat_interleave(int(envs_per_level))
    env.set_terrain_levels(levels)
    env.reset(randomize_pose=False)
    env.set_commands(cmd_vx, 0.0, 0.0)

    n_steps = int(round(float(duration_s) / env.step_dt))
    fell = torch.zeros((total_envs,), device=env.device, dtype=torch.bool)
    max_x = env.world.q[:, 0].clone()
    vx_sum = torch.zeros((total_envs,), device=env.device, dtype=torch.float32)
    alive_steps = torch.zeros((total_envs,), device=env.device, dtype=torch.float32)

    for _ in range(n_steps):
        act = model.act_inference(env.obs_buf)
        env.step_inplace(act)
        env.set_commands(cmd_vx, 0.0, 0.0)
        newly_fell = env.term_buf & (~fell)
        fell = fell | newly_fell
        still_alive = ~fell
        max_x = torch.where(still_alive, torch.maximum(max_x, env.world.q[:, 0]), max_x)
        vx_sum = vx_sum + torch.where(still_alive, env.world.qd[:, 3], torch.zeros_like(vx_sum))
        alive_steps = alive_steps + still_alive.float()

    per_stage: dict[str, dict[str, float]] = {}
    for lvl, name in enumerate(TERRAIN_STAGE_NAMES):
        m = levels == lvl
        surv = (~fell[m]).float().mean().item()
        mean_dx = max_x[m].mean().item()
        mean_vx = (vx_sum[m] / alive_steps[m].clamp_min(1.0)).mean().item()
        per_stage[f'L{lvl}_{name}'] = {
            'survival_rate': round(float(surv), 4),
            'mean_dist_x_m': round(float(mean_dx), 3),
            'mean_vx_mps': round(float(mean_vx), 3),
        }

    overall_surv = float((~fell).float().mean().item())
    overall_dx = float(max_x.mean().item())
    return {
        'duration_s': float(duration_s),
        'cmd_vx_mps': float(cmd_vx),
        'envs_per_level': int(envs_per_level),
        'overall_survival_rate': round(overall_surv, 4),
        'overall_mean_dist_x_m': round(overall_dx, 3),
        'per_stage': per_stage,
    }


def train_go2_rough_terrain(args: argparse.Namespace) -> dict[str, Any]:
    env_cfg = Go2RoughTerrainCfg(
        num_envs=int(args.num_envs),
        dt=0.005,
        decimation=4,
        episode_length_s=float(args.episode_length_s),
        pgs_iters=int(args.pgs_iters),
        curriculum_enabled=True,
        start_level=int(args.start_level),
        promote_dist_m=float(args.promote_dist),
        demote_dist_m=float(args.demote_dist),
        obs_noise=not args.no_noise,
        device='cuda',
        seed=int(args.seed),
    )
    env = Go2RoughTerrainEnv(env_cfg)

    ppo_cfg = FastPPOConfig(
        horizon=int(args.horizon),
        epochs=int(args.epochs),
        num_minibatches=int(args.minibatches),
        lr=float(args.lr),
        min_lr=2e-5,
        desired_kl=0.015,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        entropy_coef=float(args.entropy_coef),
        sym_coef=0.25,
        initial_std=0.75,
        min_std=0.10,
        actor_hidden_dims=(512, 256, 128),
        critic_hidden_dims=(512, 256, 128),
        activation='elu',
        use_cuda_graph=bool(args.cuda_graph),
        amp_bf16=False,
    )
    ppo = FastGpuPPO(env, ppo_cfg, symmetry_spec=env.symmetry_spec())

    if args.init_ckpt:
        ckpt_in = torch.load(args.init_ckpt, map_location=env.device, weights_only=False)
        sd = ckpt_in.get('model_state_dict', ckpt_in)
        ppo.model.load_state_dict(sd, strict=False)
        print(f'[Go2Rough] Warm-started from {args.init_ckpt}', flush=True)

    t0 = time.perf_counter()
    last_stats: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    for it in range(1, int(args.iters) + 1):
        do_log = it == 1 or it % max(1, int(args.log_every)) == 0 or it == int(args.iters)
        stats = ppo.train_iteration(sync_metrics=do_log)
        if do_log:
            last_stats = stats
            lm = env.get_log_metrics()
            lvl_hist = [int((env.terrain_level == k).sum().item()) for k in range(len(TERRAIN_STAGE_NAMES))]
            rec = {
                'iter': it,
                'mean_rew': float(stats.get('mean_reward', 0.0)),
                'term_rate': float(stats.get('term_rate', 0.0)),
                'mean_level': lm['terrain/mean_level'],
                'max_level': lm['terrain/max_level'],
                'max_level_ever': lm['terrain/max_level_ever'],
                'promotions': lm['terrain/promotions'],
                'demotions': lm['terrain/demotions'],
                'survival_rate': lm['terrain/survival_rate'],
                'level_hist': lvl_hist,
                'ctrl_sps': float(stats.get('sps', 0.0)),
                'phys_sps': float(stats.get('sps', 0.0)) * env.decimation,
            }
            history.append(rec)
            print(
                f"[Go2Rough it {it:3d}/{args.iters}] rew={rec['mean_rew']:+.4f} term={rec['term_rate']:.4f} "
                f"lvl_mean={rec['mean_level']:.2f} max={int(rec['max_level'])} "
                f"hist={lvl_hist} promo={int(rec['promotions'])} surv={rec['survival_rate']:.2%} "
                f"phys_sps={rec['phys_sps']:.0f}",
                flush=True,
            )

    train_wall_s = time.perf_counter() - t0
    total_ctrl_steps = int(args.iters) * int(args.horizon) * int(args.num_envs)
    avg_phys_sps = (total_ctrl_steps * env.decimation) / max(train_wall_s, 1e-6)
    final_train_metrics = env.get_log_metrics()
    final_level_hist = [int((env.terrain_level == k).sum().item()) for k in range(len(TERRAIN_STAGE_NAMES))]

    ppo.model.eval()
    eval_res = evaluate_go2_rough_terrain(ppo.model, envs_per_level=4, duration_s=8.0, cmd_vx=0.70, device='cuda')
    print(f'[Go2Rough 5-Stage Eval] {json.dumps(eval_res)}', flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        'task_id': 'FlexGraph-Go2-RoughTerrain-v0',
        'model_state_dict': ppo.model.state_dict(),
        'obs_dim': env.obs_dim,
        'critic_obs_dim': env.critic_obs_dim,
        'action_dim': env.action_dim,
        'actor_hidden_dims': list(ppo_cfg.actor_hidden_dims),
        'critic_hidden_dims': list(ppo_cfg.critic_hidden_dims),
        'activation': ppo_cfg.activation,
        'env_cfg': asdict(env_cfg),
        'train_wall_s': train_wall_s,
        'avg_physics_sps': avg_phys_sps,
        'final_train_metrics': final_train_metrics,
        'final_level_hist': final_level_hist,
        'eval_5stage': eval_res,
        'history': history,
    }
    torch.save(ckpt, out_path)
    metrics_path = out_path.with_name(out_path.stem.replace('_policy', '') + '_metrics.json')
    summary = {
        'task_id': 'FlexGraph-Go2-RoughTerrain-v0',
        'checkpoint': str(out_path),
        'iters': int(args.iters),
        'num_envs': int(args.num_envs),
        'train_wall_s': round(train_wall_s, 2),
        'avg_physics_sps': round(avg_phys_sps, 1),
        'final_train_metrics': final_train_metrics,
        'final_level_hist': final_level_hist,
        'eval_5stage': eval_res,
    }
    metrics_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'[Go2Rough] Saved checkpoint -> {out_path} and metrics -> {metrics_path}', flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description='Train FlexGraph-Go2-RoughTerrain-v0 5-stage curriculum via FastGpuPPO.')
    ap.add_argument('--num-envs', type=int, default=512)
    ap.add_argument('--iters', type=int, default=160)
    ap.add_argument('--horizon', type=int, default=24)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--minibatches', type=int, default=8)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--entropy-coef', type=float, default=0.008)
    ap.add_argument('--pgs-iters', type=int, default=10)
    ap.add_argument('--start-level', type=int, default=0)
    ap.add_argument('--episode-length-s', type=float, default=8.0)
    ap.add_argument('--promote-dist', type=float, default=3.2)
    ap.add_argument('--demote-dist', type=float, default=1.4)
    ap.add_argument('--init-ckpt', type=str, default='')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--log-every', type=int, default=20)
    ap.add_argument('--no-noise', action='store_true')
    ap.add_argument('--cuda-graph', action='store_true')
    ap.add_argument('--out', type=str, default=str(DEFAULT_GO2_ROUGH_CKPT_PATH))
    args = ap.parse_args()
    train_go2_rough_terrain(args)


if __name__ == '__main__':
    main()
