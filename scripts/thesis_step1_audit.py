"""Step 1 Baseline & Throughput Audit for the 6-Segment 17-DoF LiDAR Robot (V2ThesisEnv)."""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import torch

from serpworm.rl.models import ProprioceptiveEstimatorActorCritic
from serpworm.rl.world_model import ProprioWorldModelActorCritic, WorldModelConfig
from serpworm.thesis_v2 import (
    ACTION_DIM,
    EST_DIM,
    PRIVILEGED_DIM,
    V2_REGIME_NAMES,
    V2_THESIS_TERRAIN_NAMES,
    V2ThesisEnv,
    V2ThesisTaskConfig,
    load_v2_robot_spec,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / 'runs' / 'thesis_v2' / 'step1_env_audit.json'


def _count_params(m: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters()))


def _bench_batch(batch_size: int, device: str, warmup: int = 10, steps: int = 30) -> dict[str, Any]:
    if device == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    task = V2ThesisTaskConfig(stage=3, include_q_err=True, include_path_obs=False, domain_rand=True, noise=True)
    env = V2ThesisEnv(n=batch_size, task=task, device=device, plate_solver='fused_cuda' if device == 'cuda' else 'segment_lu', seed=101)
    env.reset()
    act = torch.zeros((batch_size, ACTION_DIM), device=env.device)
    for k in range(warmup):
        act[:, :12] = 0.25 * torch.sin(torch.tensor(0.3 * k, device=env.device))
        env.step(act)
    if device == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for k in range(steps):
        act[:, :12] = 0.25 * torch.sin(torch.tensor(0.3 * (warmup + k), device=env.device))
        env.step(act)
    if device == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    env_sps = float(batch_size * steps / max(elapsed, 1e-9))
    substeps = env.ticks_per_action * env.steps_per_tick
    sub_sps = env_sps * substeps
    peak_mb = float(torch.cuda.max_memory_allocated() / (1024.0 ** 2)) if device == 'cuda' else 0.0
    del env
    if device == 'cuda':
        torch.cuda.empty_cache()
    return {
        'batch_size': int(batch_size),
        'warmup_steps': int(warmup),
        'timed_steps': int(steps),
        'elapsed_s': round(elapsed, 4),
        'policy_env_sps': round(env_sps, 1),
        'physics_substeps_per_s': round(sub_sps, 1),
        'rtf_vs_realtime': round(env_sps * task.policy_dt_s, 1),
        'peak_vram_mb': round(peak_mb, 2),
    }


def _check_all_terrains_and_pipes(device: str) -> dict[str, Any]:
    task = V2ThesisTaskConfig(stage=3, domain_rand=False, noise=False, episode_seconds=12.0)
    solver = 'fused_cuda' if device == 'cuda' else 'segment_lu'
    terrain_res: dict[str, Any] = {}
    env_t = V2ThesisEnv(n=len(V2_THESIS_TERRAIN_NAMES), task=task, device=device, plate_solver=solver, seed=202)
    env_t.reset()
    env_t.terrain_id.copy_(torch.arange(len(V2_THESIS_TERRAIN_NAMES), device=env_t.device))
    env_t.regime_id.fill_(9)
    env_t.core.pipe_cfg[:] = env_t._pipe_off_row[None, :]
    env_t._apply_terrain_profile(torch.eye(len(V2_THESIS_TERRAIN_NAMES), device=env_t.device, dtype=env_t.dtype))

    finite_t = True
    for k in range(25):
        ph = 2.0 * 3.14159265 * (k * env_t.policy_dt) * 0.8
        act = torch.zeros((len(V2_THESIS_TERRAIN_NAMES), ACTION_DIM), device=env_t.device)
        for seg in range(6):
            v = 0.50 * torch.sin(torch.tensor(ph - 0.7 * seg, device=env_t.device))
            act[:, 2 * seg] = v
            act[:, 2 * seg + 1] = v
        obs, priv, est, rew, done, info = env_t.step(act, auto_reset=False)
        if not (torch.isfinite(obs).all() and torch.isfinite(priv).all() and torch.isfinite(rew).all()):
            finite_t = False
    for i, name in enumerate(V2_THESIS_TERRAIN_NAMES):
        terrain_res[name] = {
            'finite': finite_t and (not bool(info['failed'][i].item())),
            'vx_cm_s': round(float(info['vx_cm_s'][i].item()), 2),
            'wall_mean_n': round(float(info['wall_mean_n'][i].item()), 4),
            'rut_mm': round(float(info['rut_m'][i].item() * 1000.0), 3),
        }

    pipe_res: dict[str, Any] = {}
    env_p = V2ThesisEnv(n=8, task=task, device=device, plate_solver=solver, seed=203)
    env_p.reset()
    for i, reg_idx in enumerate(range(1, 9)):
        sub = torch.zeros(8, device=env_p.device, dtype=torch.bool)
        sub[i] = True
        env_p.forced_regime_id = reg_idx
        env_p._sample_regimes_and_pipes(sub)
    env_p.forced_regime_id = None
    finite_p = True
    for k in range(25):
        ph = 2.0 * 3.14159265 * (k * env_p.policy_dt) * 0.8
        act = torch.zeros((8, ACTION_DIM), device=env_p.device)
        for j in range(5):
            act[:, 12 + j] = 0.35 * torch.sin(torch.tensor(ph - 0.5 * j, device=env_p.device))
        obs, priv, est, rew, done, info = env_p.step(act, auto_reset=False)
        if not (torch.isfinite(obs).all() and torch.isfinite(priv).all() and torch.isfinite(rew).all()):
            finite_p = False
    for i, reg_idx in enumerate(range(1, 9)):
        pipe_res[V2_REGIME_NAMES[reg_idx]] = {
            'pipe_type': int(env_p.core.pipe_cfg[i, 0].item()),
            'finite': finite_p and (not bool(info['failed'][i].item())),
            'wall_max_n': round(float(info['wall_max_n'][i].item()), 3),
        }
    del env_t, env_p
    if device == 'cuda':
        torch.cuda.empty_cache()
    return {'terrains': terrain_res, 'pipes': pipe_res}


def main() -> None:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    spec = load_v2_robot_spec(elements_per_strip=8)
    gpu_name = torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'

    # Neural model parameter counts
    est_77 = ProprioceptiveEstimatorActorCritic(77, 24, PRIVILEGED_DIM, EST_DIM, ACTION_DIM)
    wm_77 = ProprioWorldModelActorCritic(77, 24, PRIVILEGED_DIM, EST_DIM, ACTION_DIM, config=WorldModelConfig(cmd_dim=3))
    wm_81 = ProprioWorldModelActorCritic(81, 24, PRIVILEGED_DIM, EST_DIM, ACTION_DIM, config=WorldModelConfig(cmd_dim=7))

    benches = []
    for bs in (64, 256, 512):
        try:
            benches.append(_bench_batch(bs, device))
        except RuntimeError as exc:
            if 'out of memory' in str(exc).lower() and bs >= 512:
                print(f'[WARN] OOM at B={bs}; skipping higher batch size.')
                torch.cuda.empty_cache()
                break
            raise

    stability = _check_all_terrains_and_pipes(device)

    payload = {
        'device': device,
        'gpu_name': gpu_name,
        'torch_version': torch.__version__,
        'robot_spec': {
            'name': spec.name,
            'segments': spec.count,
            'plates': spec.num_plates,
            'tendon_dof': spec.num_tendons,
            'yaw_dof': spec.num_yaw,
            'total_dof': spec.action_size,
            'strips': spec.num_strips,
            'elements_per_strip': spec.elements_per_strip,
            'intra_spacing_m': spec.intra_spacing_m,
            'inter_gap_m': spec.inter_gap_m,
            'strip_outer_mid_r_m': spec.strip_outer_mid_r_m,
            'nominal_total_mass_kg': round(spec.nominal_total_mass_kg, 4),
            'nominal_weight_n': round(spec.nominal_weight_n, 4),
            'obs_dims': {'no_q_err': 60, 'with_q_err': 77, 'path_guided': 81},
            'privileged_dim': PRIVILEGED_DIM,
            'est_dim': EST_DIM,
        },
        'models': {
            'estnet_77d_params': _count_params(est_77),
            'flexwm_77d_params': _count_params(wm_77),
            'flexwm_81d_params': _count_params(wm_81),
        },
        'throughput': benches,
        'stability': stability,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')

    print(f'=== Step 1 Audit Saved: {OUT_JSON} ===')
    print(f'Device: {gpu_name} | Mass: {spec.nominal_total_mass_kg:.3f} kg ({spec.nominal_weight_n:.2f} N)')
    print(f'Models: EstNet-77D={payload["models"]["estnet_77d_params"]:,} | FlexWM-77D={payload["models"]["flexwm_77d_params"]:,} | FlexWM-81D={payload["models"]["flexwm_81d_params"]:,}')
    print('\n| Batch B | Policy env-steps/s | Physics substeps/s | RTF | Peak VRAM (MB) |')
    print('| ---: | ---: | ---: | ---: | ---: |')
    for b in benches:
        print(f"| {b['batch_size']} | {b['policy_env_sps']:.1f} | {b['physics_substeps_per_s']:.0f} | {b['rtf_vs_realtime']:.1f}x | {b['peak_vram_mb']:.2f} |")
    all_t_ok = all(v['finite'] for v in stability['terrains'].values())
    all_p_ok = all(v['finite'] for v in stability['pipes'].values())
    print(f'\nTerrains finite: {sum(v["finite"] for v in stability["terrains"].values())}/{len(stability["terrains"])} (all_ok={all_t_ok})')
    print(f'Pipes finite:    {sum(v["finite"] for v in stability["pipes"].values())}/{len(stability["pipes"])} (all_ok={all_p_ok})')


if __name__ == '__main__':
    main()
