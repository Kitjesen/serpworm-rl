"""Train 16-DoF Allegro Hand Dynamic In-Hand Cube Reorientation (``FlexGraph-Allegro-Cube-v0``).

Trains a closed-loop 16-DoF dexterous manipulation policy on ``UnifiedGpuWorld`` with
``condim=4`` torsional friction, persistent warm-starting, and split-impulse contact
resolution using ``FastGpuPPO``, then evaluates multi-second grasp stability (0 drops)
and active SO(3) orientation tracking vs. a cradle-hold baseline.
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
from flexgraph.lab.suite import AllegroInHandCubeCfg, AllegroInHandCubeEnv

DEFAULT_ALLEGRO_CKPT_PATH = Path('runs/allegro_inhand/allegro_inhand_policy.pt')


@torch.no_grad()
def evaluate_allegro_inhand(
    model: AsymmetricActorCritic | None,
    *,
    num_envs: int = 16,
    duration_s: float = 6.0,
    seed: int = 123,
    device: str = 'cuda',
) -> dict[str, Any]:
    """Deterministic multi-second evaluation of Allegro in-hand cube reorientation."""
    cfg = AllegroInHandCubeCfg(
        num_envs=int(num_envs),
        episode_length_s=float(duration_s) + 2.0,
        randomize_reset=False,
        obs_noise=False,
        device=device,
        seed=int(seed),
    )
    env = AllegroInHandCubeEnv(cfg)
    # Assign diverse fixed target yaw rotations across the eval batch (0.9..2.2 rad left & right)
    env.reset(seed=int(seed), randomize_pose=False)
    B = env.num_envs
    yaws = torch.linspace(-2.0, 2.0, B, device=env.device)
    yaws = torch.where(yaws.abs() < 0.75, torch.where(yaws >= 0.0, 1.15, -1.15), yaws)
    zeros = torch.zeros((B,), device=env.device)
    from flexgraph.lab.suite import _quat_from_euler_xyz, _quat_geodesic_angle, _quat_normalize
    env.goal_quat_buf.copy_(_quat_from_euler_xyz(zeros, zeros, yaws))
    q_c0 = _quat_normalize(env.world.obj_x[:, env.cube_oid, 3:7])
    init_err = _quat_geodesic_angle(env.goal_quat_buf, q_c0)
    env.rot_err_buf.copy_(init_err)
    env.prev_rot_err_buf.copy_(init_err)
    env._write_obs_inplace(add_noise=False)

    init_err_mean = float(init_err.mean().item())
    n_steps = int(round(float(duration_s) / env.step_dt))
    drops = 0
    total_goals = 0
    rot_err_trace: list[float] = []
    min_err_per_env = init_err.clone()
    tips_contact_acc = 0.0
    t0 = time.perf_counter()

    for _ in range(n_steps):
        if model is None:
            act = torch.zeros((B, env.action_dim), device=env.device, dtype=torch.float32)
        else:
            act = model.act_inference(env.obs_buf)
        prev_goals = env.goals_reached_buf.clone()
        env.step_inplace(act)
        drops += int(env.term_buf.sum().item())
        total_goals += int((env.goals_reached_buf - prev_goals).clamp_min(0).sum().item())
        cur_err = env.rot_err_buf
        # Track lowest achieved error on the first goal before resampling
        min_err_per_env = torch.minimum(min_err_per_env, torch.where(env.goals_reached_buf > 0, torch.zeros_like(cur_err), cur_err))
        rot_err_trace.append(float(cur_err.mean().item()))
        tips_contact_acc += float(env._last_tips_touching.mean().item())

    if env.device.type == 'cuda':
        torch.cuda.synchronize(env.device)
    elapsed_s = max(time.perf_counter() - t0, 1e-6)
    eval_phys_sps = (B * n_steps * env.decimation) / elapsed_s

    return {
        'mode': 'policy' if model is not None else 'cradle_hold_baseline',
        'num_envs': B,
        'duration_s': float(duration_s),
        'steps': n_steps,
        'drops': int(drops),
        'drop_rate': float(drops) / float(B),
        'survival_rate': float(max(0, B - drops)) / float(B),
        'init_rot_err_rad': init_err_mean,
        'final_rot_err_rad': float(rot_err_trace[-1]) if rot_err_trace else init_err_mean,
        'mean_rot_err_rad': float(sum(rot_err_trace) / max(len(rot_err_trace), 1)),
        'best_first_goal_err_rad': float(min_err_per_env.mean().item()),
        'rot_err_reduction_rad': float(init_err_mean - float(min_err_per_env.mean().item())),
        'goals_reached_total': int(total_goals),
        'goals_reached_per_env': float(total_goals) / float(B),
        'mean_tips_in_contact': tips_contact_acc / max(n_steps, 1),
        'eval_physics_sps': float(eval_phys_sps),
    }


def train_allegro_inhand(args: argparse.Namespace) -> dict[str, Any]:
    env_cfg = AllegroInHandCubeCfg(
        num_envs=int(args.num_envs),
        dt=0.004,
        decimation=5,
        episode_length_s=8.0,
        pgs_iters=int(args.pgs_iters),
        condim=4,
        torsional_mu=0.025,
        warm_start_factor=0.8,
        split_impulse=True,
        obs_noise=not args.no_noise,
        device='cuda',
        seed=int(args.seed),
    )
    env = AllegroInHandCubeEnv(env_cfg)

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
        sym_coef=0.0,
        initial_std=0.45,
        min_std=0.08,
        actor_hidden_dims=(256, 256, 128),
        critic_hidden_dims=(256, 256, 128),
        activation='elu',
        use_cuda_graph=bool(args.cuda_graph),
        amp_bf16=False,
    )
    ppo = FastGpuPPO(env, ppo_cfg)
    if args.init_ckpt:
        ckpt_in = torch.load(args.init_ckpt, map_location=env.device, weights_only=False)
        sd = ckpt_in.get('model_state_dict', ckpt_in)
        ppo.model.load_state_dict(sd, strict=False)
        print(f'[Allegro] Warm-started from {args.init_ckpt}', flush=True)

    t0 = time.perf_counter()
    last_stats: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    for it in range(1, int(args.iters) + 1):
        do_log = it == 1 or it % max(1, int(args.log_every)) == 0 or it == int(args.iters)
        stats = ppo.train_iteration(sync_metrics=do_log)
        if do_log:
            last_stats = stats
            lm = env.get_log_metrics()
            rec = {
                'iter': it,
                'mean_rew': float(stats.get('mean_reward', 0.0)),
                'term_rate': float(stats.get('term_rate', 0.0)),
                'mean_rot_err_rad': lm['allegro/rot_err_rad'],
                'goals_reached_mean': lm['allegro/goals_reached_mean'],
                'tips_touching_mean': lm['allegro/tips_touching_mean'],
                'sps': float(stats.get('sps', 0.0)),
                'physics_sps': float(stats.get('sps', 0.0)) * env.decimation,
            }
            history.append(rec)
            print(
                f"[Allegro it {it:3d}/{args.iters}] rew={rec['mean_rew']:+.4f} term={rec['term_rate']:.4f} "
                f"rot_err={rec['mean_rot_err_rad']:.3f}rad goals={rec['goals_reached_mean']:.2f} "
                f"tips={rec['tips_touching_mean']:.2f} ctrl_sps={rec['sps']:.0f} phys_sps={rec['physics_sps']:.0f}",
                flush=True,
            )

    train_wall_s = time.perf_counter() - t0
    total_ctrl_steps = int(args.iters) * int(args.horizon) * int(args.num_envs)
    total_phys_steps = total_ctrl_steps * env.decimation
    avg_phys_sps = total_phys_steps / max(train_wall_s, 1e-6)

    ppo.model.eval()
    baseline_eval = evaluate_allegro_inhand(None, num_envs=16, duration_s=6.0, seed=123, device='cuda')
    policy_eval = evaluate_allegro_inhand(ppo.model, num_envs=16, duration_s=6.0, seed=123, device='cuda')

    print(f'[Allegro Baseline 6s] {json.dumps(baseline_eval)}', flush=True)
    print(f'[Allegro Trained  6s] {json.dumps(policy_eval)}', flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        'task_id': 'FlexGraph-Allegro-Cube-v0',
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
        'baseline_eval': baseline_eval,
        'policy_eval': policy_eval,
        'history': history,
    }
    torch.save(ckpt, out_path)
    metrics_path = out_path.with_name(out_path.stem.replace('_policy', '') + '_metrics.json')
    summary = {
        'task_id': 'FlexGraph-Allegro-Cube-v0',
        'checkpoint': str(out_path),
        'iters': int(args.iters),
        'num_envs': int(args.num_envs),
        'train_wall_s': round(train_wall_s, 2),
        'avg_physics_sps': round(avg_phys_sps, 1),
        'last_iter_stats': {k: float(v) for k, v in last_stats.items() if isinstance(v, (int, float))},
        'baseline_eval': baseline_eval,
        'policy_eval': policy_eval,
    }
    metrics_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'[Allegro] Saved checkpoint -> {out_path} and metrics -> {metrics_path}', flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description='Train FlexGraph-Allegro-Cube-v0 in-hand reorientation via FastGpuPPO.')
    ap.add_argument('--num-envs', type=int, default=256)
    ap.add_argument('--iters', type=int, default=120)
    ap.add_argument('--horizon', type=int, default=24)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--minibatches', type=int, default=8)
    ap.add_argument('--lr', type=float, default=4e-4)
    ap.add_argument('--entropy-coef', type=float, default=0.008)
    ap.add_argument('--pgs-iters', type=int, default=20)
    ap.add_argument('--init-ckpt', type=str, default='')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--log-every', type=int, default=15)
    ap.add_argument('--no-noise', action='store_true')
    ap.add_argument('--cuda-graph', action='store_true')
    ap.add_argument('--out', type=str, default=str(DEFAULT_ALLEGRO_CKPT_PATH))
    args = ap.parse_args()
    train_allegro_inhand(args)


if __name__ == '__main__':
    main()
