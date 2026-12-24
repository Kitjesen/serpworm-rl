"""6-segment integrated_head_v2 backend throughput & parity benchmark for Track B."""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import torch

from serpworm.thesis_v2.env import V2ThesisEnv
from serpworm.thesis_v2.eval import CPGController, _set_deterministic_pipes, _sync_cmd_in_history
from serpworm.thesis_v2.obs import ACTION_DIM
from serpworm.thesis_v2.spec import V2ThesisTaskConfig

ROOT = Path(__file__).resolve().parents[1]
OUT_JSON = ROOT / 'runs' / 'paper_track_b' / 'v2_backend_bench.json'


def bench_throughput(
    plate_solver: str,
    batch_size: int,
    *,
    cuda_graph: bool = False,
    warmup: int = 8,
    steps: int = 24,
) -> dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    task = V2ThesisTaskConfig(stage=3, include_q_err=True, domain_rand=True, noise=True)
    row: dict[str, Any] = {
        'plate_solver': plate_solver,
        'cuda_graph_requested': bool(cuda_graph),
        'batch_size': int(batch_size),
    }
    try:
        env = V2ThesisEnv(
            n=batch_size, task=task, device='cuda',
            plate_solver=plate_solver, cuda_graph=cuda_graph, seed=101,
        )
        env.reset()
        act = torch.zeros((batch_size, ACTION_DIM), device='cuda')
        for k in range(warmup):
            act[:, :12] = 0.25 * torch.sin(torch.tensor(0.3 * k, device='cuda'))
            env.step(act)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for k in range(steps):
            act[:, :12] = 0.25 * torch.sin(torch.tensor(0.3 * (warmup + k), device='cuda'))
            env.step(act)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        sps = float(batch_size * steps / max(dt, 1e-9))
        peak_mb = float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
        row.update({
            'ok': True,
            'cuda_graph_active': bool(env.cuda_graph_active),
            'cuda_graph_error': getattr(env, '_cuda_graph_error', None),
            'elapsed_s': round(dt, 4),
            'policy_env_sps': round(sps, 1),
            'rtf_vs_realtime': round(sps * task.policy_dt_s, 1),
            'peak_vram_mb': round(peak_mb, 2),
        })
        del env
    except Exception as exc:
        row.update({'ok': False, 'error': f'{type(exc).__name__}: {exc}'})
    torch.cuda.empty_cache()
    return row


@torch.no_grad()
def bench_parity(duration_s: float = 6.0) -> dict[str, Any]:
    """Compare rom_hyper (FP32) vs exact GPUCore(fused_cuda, FP64) on open hard, straight pipe, and soft soil."""
    cpg = CPGController('cpg_hybrid')
    scenarios = ('hard', 'straight_pipe', 'soil')
    out: dict[str, Any] = {}
    for solver in ('fused_cuda', 'rom_hyper'):
        task = V2ThesisTaskConfig(stage=3, domain_rand=False, noise=False, episode_seconds=duration_s + 3.0, command_switch_s=duration_s + 3.0)
        env = V2ThesisEnv(n=3, task=task, device='cuda', plate_solver=solver, seed=303)
        env.reset()
        env.terrain_id.copy_(torch.tensor([0, 0, 2], device='cuda', dtype=torch.long))
        env.regime_id.copy_(torch.tensor([0, 1, 9], device='cuda', dtype=torch.long))
        _set_deterministic_pipes(env, [0, 1, 0], x_ahead_m=0.45)
        env.core.pipe_cfg[[0, 2]] = env._pipe_off_row[None, :]
        env._pipe_cfg_sig = (-1, -1, -1)
        env._apply_terrain_profile(torch.nn.functional.one_hot(env.terrain_id, num_classes=env.n_terrains).to(dtype=env.dtype))
        cmd = torch.tensor([[0.135, 0.0, 0.0]], device='cuda', dtype=env.dtype).expand(3, -1).clone()
        env.cmd.copy_(cmd)
        _sync_cmd_in_history(env)

        steps = round(duration_s / env.policy_dt)
        vx_sum = torch.zeros(3, device='cuda')
        w_max = torch.zeros(3, device='cuda')
        rut_max = torch.zeros(3, device='cuda')
        for k in range(steps):
            env.cmd.copy_(cmd)
            act = cpg.action_for_env(env, k * env.policy_dt)
            _, _, _, _, _, info = env.step(act, auto_reset=False)
            vx_sum += info['vx_cm_s'].float()
            w_max = torch.maximum(w_max, info['wall_max_n'].float())
            rut_max = torch.maximum(rut_max, info['rut_m'].float() * 1000.0)
        out[solver] = {
            name: {
                'vx_mm_s': round(float((vx_sum[i] / steps).item()) * 10.0, 2),
                'wall_max_n': round(float(w_max[i].item()), 3),
                'rut_mm': round(float(rut_max[i].item()), 3),
            }
            for i, name in enumerate(scenarios)
        }
        del env
        torch.cuda.empty_cache()

    rel_diffs: dict[str, Any] = {}
    for name in scenarios:
        ref = out['fused_cuda'][name]
        rom = out['rom_hyper'][name]
        vx_rel = abs(rom['vx_mm_s'] - ref['vx_mm_s']) / max(abs(ref['vx_mm_s']), 1.0) * 100.0
        w_rel = (
            abs(rom['wall_max_n'] - ref['wall_max_n']) / max(abs(ref['wall_max_n']), 0.5) * 100.0
            if ref['wall_max_n'] > 0.1 or rom['wall_max_n'] > 0.1
            else 0.0
        )
        rel_diffs[name] = {
            'vx_abs_mm_s': round(rom['vx_mm_s'] - ref['vx_mm_s'], 2),
            'vx_rel_pct': round(vx_rel, 2),
            'wall_max_abs_n': round(rom['wall_max_n'] - ref['wall_max_n'], 3),
            'wall_max_rel_pct': round(w_rel, 2),
            'rut_abs_mm': round(rom['rut_mm'] - ref['rut_mm'], 3),
        }
    out['diff_rom_vs_fp64'] = rel_diffs
    return out


def main() -> None:
    assert torch.cuda.is_available(), 'CUDA required for backend benchmark'
    results: dict[str, Any] = {
        'gpu_name': torch.cuda.get_device_name(0),
        'torch_version': torch.__version__,
        'throughput': [],
    }
    configs = [
        ('fused_cuda', False, 512),
        ('fused_cuda', False, 1024),
        ('fused_cuda', True, 512),
        ('fused_cuda', True, 1024),
        ('rom_hyper', False, 512),
        ('rom_hyper', False, 1024),
        ('rom_hyper', False, 2048),
    ]
    for solver, cg, bsz in configs:
        print(f'[bench] solver={solver} cuda_graph={cg} B={bsz} ...', flush=True)
        row = bench_throughput(solver, bsz, cuda_graph=cg)
        results['throughput'].append(row)
        print(f'  -> {row}', flush=True)

    print('[bench] Running 6s CPG parity (rom_hyper FP32 vs fused_cuda FP64) ...', flush=True)
    results['parity_6s_cpg_hybrid'] = bench_parity(duration_s=6.0)
    print(json.dumps(results['parity_6s_cpg_hybrid'], indent=2), flush=True)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(f'[bench] Saved -> {OUT_JSON}', flush=True)


if __name__ == '__main__':
    main()
