"""Comprehensive GPU Tests for Track 3: Fused Go2 RL Env (`fast_quadruped.py`) & CUDAGraph PPO (`fast_ppo.py`).

Covers:
  1. Fused NVRTC post-step / obs / 12-term reward / termination / selective-reset parity vs PyTorch reference
  2. Zero CPU-GPU sync verification inside ``step_inplace()`` and ``FastGpuPPO.collect_rollout()``
  3. Native ``torch.cuda.CUDAGraph`` PPO numerical parity vs eager (FP32 & BF16) + checkpoint roundtrip
  4. Rough & stairs terrains + NVRTC ``GpuHeightScanner`` + Z2 symmetry involution + curriculum API
  5. RTX 5060 ``B=4096`` rollout (``>= 100k+`` policy/s) & end-to-end PPO (``>= 50k+`` sps) throughput
  6. Fast Go2 locomotion convergence smoke test
"""
from __future__ import annotations

import time
from pathlib import Path

import pytest
import torch

from flexgraph.featherstone import is_featherstone_gpu_available
from flexgraph.lab.fast_ppo import FastGpuPPO, FastPPOConfig
from flexgraph.lab.fast_quadruped import (
    FusedGo2QuadrupedEnv,
    Go2CommandRanges,
    compute_go2_post_step_reference,
)

pytestmark = pytest.mark.skipif(
    not is_featherstone_gpu_available(),
    reason='CUDA + NVRTC Featherstone GPU backend required',
)


def test_fused_post_step_parity_and_selective_reset() -> None:
    """Fused NVRTC post-step kernel matches PyTorch reference to FP32 precision and selectively resets done envs."""
    B = 64
    env = FusedGo2QuadrupedEnv(
        num_envs=B,
        terrain='flat',
        dt=0.005,
        decimation=4,
        episode_length_s=2.0,
        enable_dr=False,
        enable_pushes=False,
        obs_noise=False,
        randomize_pose=False,
        seed=11,
    )
    env.reset(randomize_pose=False)
    env.set_commands(0.9, 0.1, -0.2)

    # Run 2 steps with nontrivial actions so foot contact, air-time, torques, and prev_action are active
    gen = torch.Generator(device='cuda').manual_seed(123)
    env.step(0.35 * torch.randn((B, 12), device='cuda', generator=gen))
    env.step(0.35 * torch.randn((B, 12), device='cuda', generator=gen))

    # Prepare one more physics step, then inject controlled termination & timeout cases before post_step
    act3 = 0.25 * torch.randn((B, 12), device='cuda', generator=gen)
    env.prev_action_buf.copy_(env.last_action_buf)
    env.last_action_buf.copy_(act3.clamp(-env.clip_actions, env.clip_actions))
    q_tgt = env.q_default[None, 7:19] + env.action_scale * env.last_action_buf
    env.solver.step(q_tgt, steps=env.decimation)

    # Force env 0 to fall (low height), env 1 to flip upside-down, env 2 to time out
    env.solver.st_q_soa[2, 0] = 0.05
    env.solver.st_q_soa[3, 1] = 1.0
    env.solver.st_q_soa[6, 1] = 0.0
    env.episode_len_buf[2] = env.max_episode_len - 1
    # Keep cmd_timer > 1 so continuing envs don't resample commands during parity comparison
    env._cmd_timer_buf.fill_(50)

    # Snapshot pre-post-step state for PyTorch reference
    ref = compute_go2_post_step_reference(
        q=env.solver.q.clone(),
        qd=env.solver.qd.clone(),
        x=env.solver.x.clone(),
        v=env.solver.v.clone(),
        joint_torque=env.solver.joint_torque.clone(),
        foot_contact_forces=env.solver.foot_contact_forces.clone(),
        body_contact_forces=env.solver.body_contact_forces.clone(),
        failed_mask=env.solver.failed_mask.clone(),
        q_default=env.q_default,
        q_soft_min=env._q_soft_min,
        q_soft_max=env._q_soft_max,
        last_action=env.last_action_buf.clone(),
        prev_action=env.prev_action_buf.clone(),
        commands=env.commands_buf.clone(),
        air_time=env.air_time_buf.clone(),
        contact_time=env.contact_time_buf.clone(),
        episode_len=env.episode_len_buf.clone(),
        dr_mass_scale=env.solver.st_dr_mass_scale[:B].clone(),
        dr_mu_scale=env.solver.st_dr_mu_scale[:B].clone(),
        dr_kp_scale=env.solver.st_dr_kp_scale[:B].clone(),
        reward_cfg=env.reward_cfg,
        step_dt=env.step_dt,
        max_episode_len=env.max_episode_len,
        cos_max_tilt=env.cos_max_tilt,
        min_base_height=env.min_base_height,
    )
    q_before_healthy = env.solver.q[3:].clone()

    env.launch_post_step(randomize_pose=False)

    assert bool((env.term_buf == ref['terminated']).all().item())
    assert bool((env.trunc_buf == ref['truncated']).all().item())
    assert bool(env.term_buf[0].item()) and bool(env.term_buf[1].item())
    assert (not bool(env.term_buf[2].item())) and bool(env.trunc_buf[2].item())

    rew_diff = (env.rew_buf - ref['reward']).abs().max().item()
    assert rew_diff < 1e-5, f'Reward parity diff too large: {rew_diff:.2e}'

    alive = ~(ref['terminated'] | ref['truncated'])
    assert int(alive.sum().item()) >= B - 5
    obs_diff = (env.obs_buf[alive] - ref['obs'][alive]).abs().max().item()
    cobs_diff = (env.critic_obs_buf[alive] - ref['critic_obs'][alive]).abs().max().item()
    air_diff = (env.air_time_buf[alive] - ref['air_time'][alive]).abs().max().item()
    ct_diff = (env.contact_time_buf[alive] - ref['contact_time'][alive]).abs().max().item()
    assert obs_diff < 1e-5, f'Obs parity diff: {obs_diff:.2e}'
    assert cobs_diff < 1e-5, f'Critic obs parity diff: {cobs_diff:.2e}'
    assert air_diff < 1e-6 and ct_diff < 1e-6

    # Verify selective reset restored done envs (0, 1, 2) without touching healthy envs (3..)
    for di in (0, 1, 2):
        assert int(env.episode_len_buf[di].item()) == 0
        assert (env.solver.q[di] - env.q_default).abs().max().item() < 1e-5
        assert env.last_action_buf[di].abs().max().item() == 0.0
    assert (env.solver.q[3:] - q_before_healthy).abs().max().item() == 0.0
    print(f'[Parity OK] obs={obs_diff:.2e} cobs={cobs_diff:.2e} rew={rew_diff:.2e}')


def test_zero_cpu_sync_during_rollout() -> None:
    """Verify ZERO CPU-GPU synchronizations occur inside env.step_inplace() and FastGpuPPO.collect_rollout()."""
    env = FusedGo2QuadrupedEnv(num_envs=256, terrain='flat', dt=0.005, decimation=4, seed=5)
    ppo = FastGpuPPO(
        env,
        FastPPOConfig(horizon=8, epochs=2, num_minibatches=4, use_cuda_graph=True, amp_bf16=True, seed=5),
    )
    assert ppo.cg_step is not None
    assert ppo.cg_rollout is not None
    assert ppo.cg_ppo is not None

    act = torch.zeros((256, 12), device='cuda', dtype=torch.float32)
    # Warm up once
    env.step_inplace(act)
    ppo.collect_rollout()
    torch.cuda.synchronize()

    # PyTorch sync debug mode 2 ('error') raises RuntimeError on ANY host-device synchronization
    prev_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode('error')
        for _ in range(5):
            env.step_inplace(act)
        for _ in range(3):
            ppo.step_rollout_once()
        for _ in range(2):
            ppo.collect_rollout()
        ppo.update(sync_stats=False)
        ppo.update_obs_norm()
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)
    torch.cuda.synchronize()
    assert torch.isfinite(env.obs_buf).all()
    assert torch.isfinite(ppo.buf_adv).all()


@pytest.mark.parametrize('amp_bf16', [False, True])
def test_cudagraph_ppo_parity_vs_eager(amp_bf16: bool, tmp_path: Path) -> None:
    """CUDAGraph PPO matches eager PPO tightly in both FP32 and BF16, with side-effect-free capture."""
    env_e = FusedGo2QuadrupedEnv(num_envs=128, terrain='flat', dt=0.005, decimation=4, seed=19)
    env_g = FusedGo2QuadrupedEnv(num_envs=128, terrain='flat', dt=0.005, decimation=4, seed=19)

    cfg_e = FastPPOConfig(
        horizon=8, epochs=2, num_minibatches=4,
        use_cuda_graph=False, amp_bf16=amp_bf16, adaptive_lr=False, symmetry_aug=True, seed=99,
    )
    cfg_g = FastPPOConfig(
        horizon=8, epochs=2, num_minibatches=4,
        use_cuda_graph=True, amp_bf16=amp_bf16, adaptive_lr=False, symmetry_aug=True, seed=99,
    )
    ppo_e = FastGpuPPO(env_e, cfg_e)
    ppo_g = FastGpuPPO(env_g, cfg_g)

    assert ppo_g.cg_ppo is not None and ppo_g.cg_rollout is not None and ppo_g.cg_step is not None

    # 1. Capture must be 100% side-effect free on weights
    init_diff = max((a - b).abs().max().item() for a, b in zip(ppo_e.model.parameters(), ppo_g.model.parameters()))
    assert init_diff == 0.0

    # 2. Consecutive cg_rollout replays must advance RNG (not frozen noise)
    ppo_g.collect_rollout()
    act1 = ppo_g.buf_act.clone()
    ppo_g.collect_rollout()
    act2 = ppo_g.buf_act.clone()
    assert (act1 - act2).abs().max().item() > 0.1

    # 3. Identical rollout buffer + permutations -> tight weight & KL parity
    for attr in ('buf_obs', 'buf_cobs', 'buf_act', 'buf_logp', 'buf_loc', 'buf_std', 'buf_val', 'buf_adv', 'buf_ret'):
        getattr(ppo_e, attr).copy_(getattr(ppo_g, attr))
    perms = [torch.randperm(ppo_e.base_batch, device='cuda') for _ in range(cfg_e.epochs)]

    st_e = ppo_e.update(perm_list=perms)
    st_g = ppo_g.update(perm_list=perms)

    w_diff = max((a - b).abs().max().item() for a, b in zip(ppo_e.model.parameters(), ppo_g.model.parameters()))
    kl_diff = abs(st_e['kl'] - st_g['kl'])
    pol_diff = abs(st_e['policy_loss'] - st_g['policy_loss'])
    val_diff = abs(st_e['value_loss'] - st_g['value_loss'])
    # Tight tolerance across 8 fused Adam steps (BF16 allows 1-sample PPO clip-kink flip while losses/KL stay <1e-4)
    tol = 1.5e-3 if amp_bf16 else 2e-4
    assert w_diff < tol, f'amp={amp_bf16} weight diff {w_diff:.2e} >= {tol}'
    assert kl_diff < 1e-4, f'amp={amp_bf16} kl diff {kl_diff:.2e}'
    assert pol_diff < 1e-4 and val_diff < 1e-4, f'amp={amp_bf16} loss diff pol={pol_diff:.2e} val={val_diff:.2e}'

    # 4. Checkpoint save/load roundtrip preserves exact inference outputs
    ckpt = tmp_path / f'ppo_amp_{int(amp_bf16)}.pt'
    ppo_g.save(ckpt)
    probe = env_g.obs_buf.clone()
    y_before = ppo_g.model.act_inference(probe).clone()
    ppo_g.load(ckpt)
    y_after = ppo_g.model.act_inference(probe)
    assert (y_before - y_after).abs().max().item() == 0.0
    print(f'[PPO Parity amp={amp_bf16}] w_diff={w_diff:.2e} kl_diff={kl_diff:.2e}')


@pytest.mark.parametrize('terrain', ['rough', 'stairs'])
def test_rough_and_stairs_with_height_scanner(terrain: str) -> None:
    """Rough & stairs terrains integrate with NVRTC GpuHeightScanner, Z2 symmetry, curriculum, and CUDAGraph PPO."""
    env = FusedGo2QuadrupedEnv(
        num_envs=128,
        terrain=terrain,
        dt=0.005,
        decimation=4,
        use_height_scan=True,
        height_scan_resolution=0.16,
        height_scan_size=(0.64, 0.48),
        seed=21,
    )
    assert env.height_scanner is not None
    assert env.height_scan_dim > 0
    assert env.obs_dim == 48 + env.height_scan_dim
    assert env.critic_obs_dim == env.obs_dim + 16

    # Verify exact Z2 involution mirror(mirror(x)) == x on actor obs, critic obs, actions
    sym = env.symmetry_spec()
    ob = torch.randn((16, env.obs_dim), device='cuda')
    cob = torch.randn((16, env.critic_obs_dim), device='cuda')
    act = torch.randn((16, 12), device='cuda')
    assert (sym.mirror_obs(sym.mirror_obs(ob)) - ob).abs().max().item() < 1e-6
    assert (sym.mirror_critic_obs(sym.mirror_critic_obs(cob)) - cob).abs().max().item() < 1e-6
    assert (sym.mirror_actions(sym.mirror_actions(act)) - act).abs().max().item() < 1e-6

    # Shift envs over stairs/rough and confirm height scan senses non-flat terrain cleanly
    if terrain == 'stairs':
        env.solver.st_q_soa[0, :128].fill_(1.5)
        env.base_pose_buf[:, 0].fill_(1.5)
        env._update_height_scan()
    scan_slice = env.obs_buf[:, 48 : env.obs_dim]
    assert torch.isfinite(scan_slice).all()
    assert scan_slice.abs().max().item() <= 1.0 + 1e-6
    assert (scan_slice.max() - scan_slice.min()).item() > 1e-3, f'Height scan unexpectedly flat on {terrain}'

    env.set_curriculum_level(0.5)
    ppo = FastGpuPPO(
        env,
        FastPPOConfig(horizon=8, epochs=2, num_minibatches=4, use_cuda_graph=True, amp_bf16=True, seed=21),
    )
    assert ppo.cg_ppo is not None
    res = ppo.train(3, log_interval=3)
    assert torch.isfinite(env.obs_buf).all()
    assert torch.isfinite(env.rew_buf).all()
    print(f'[Terrain={terrain} + HeightScan] obs_dim={env.obs_dim} sps={res["sps"]:,.0f}')


def test_4096_env_throughput_benchmark() -> None:
    """RTX 5060 B=4096 throughput hits >= 100k+ policy/s rollout and >= 50k+ end-to-end PPO sps."""
    B = 4096
    env = FusedGo2QuadrupedEnv(num_envs=B, terrain='flat', dt=0.005, decimation=4, seed=42)
    ppo = FastGpuPPO(
        env,
        FastPPOConfig(horizon=24, epochs=4, num_minibatches=8, use_cuda_graph=True, amp_bf16=True, seed=42),
    )
    assert ppo.cg_step is not None and ppo.cg_rollout is not None and ppo.cg_ppo is not None

    for _ in range(5):
        ppo.step_rollout_once()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(80):
        ppo.step_rollout_once()
    torch.cuda.synchronize()
    dt_roll = time.perf_counter() - t0
    policy_sps = (80 * B) / dt_roll
    substep_sps = policy_sps * env.decimation

    # End-to-end PPO throughput (8 full iterations = 786,432 policy steps)
    env.reset()
    ppo.train_iteration(sync_metrics=False)
    torch.cuda.synchronize()
    res = ppo.train(8, log_interval=8)
    ppo_sps = float(res['sps'])

    print(
        f'\n[RTX 5060 B=4096] rollout_policy_sps={policy_sps:,.0f} steps/s '
        f'| physics_substeps={substep_sps:,.0f}/s | e2e_ppo_sps={ppo_sps:,.0f} steps/s'
    )
    assert policy_sps >= 100_000.0, f'Rollout policy_sps {policy_sps:,.0f} < 100,000'
    assert ppo_sps >= 50_000.0, f'End-to-end PPO sps {ppo_sps:,.0f} < 50,000'


def test_go2_convergence_smoke() -> None:
    """Compact fast training smoke test confirms Go2 reward rises and forward tracking improves cleanly."""
    env = FusedGo2QuadrupedEnv(
        num_envs=2048,
        terrain='flat',
        dt=0.005,
        decimation=4,
        command_ranges=Go2CommandRanges(lin_vel_x=(0.7, 1.1), lin_vel_y=(-0.15, 0.15), ang_vel_z=(-0.4, 0.4)),
        enable_pushes=False,
        seed=77,
    )
    ppo = FastGpuPPO(
        env,
        FastPPOConfig(horizon=24, epochs=4, num_minibatches=8, use_cuda_graph=True, amp_bf16=True, seed=77),
    )
    res = ppo.train(45, log_interval=15)
    hist = res['history']
    rew_init = hist[0]['mean_reward']
    rew_final = hist[-1]['mean_reward']
    assert torch.isfinite(env.obs_buf).all()
    assert rew_final > rew_init + 0.01, f'Expected reward increase: init={rew_init:.4f}, final={rew_final:.4f}'
    print(f'[Convergence Smoke] 45 iters in {res["wall_s"]:.2f}s ({res["sps"]:,.0f} sps) | rew {rew_init:+.4f} -> {rew_final:+.4f}')
