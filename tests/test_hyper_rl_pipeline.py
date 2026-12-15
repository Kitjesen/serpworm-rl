"""Unit and integration tests for Track 1 (Hyper RL Pipeline) & Track 5a (Autonomous Env Modularization)."""
from __future__ import annotations

import math
from pathlib import Path
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from serpworm.config import DomainRandConfig, HardwareConfig
import serpworm.envs.autonomous_curriculum as auto_curr
import serpworm.envs.autonomous_env as auto_env
from serpworm.envs.autonomous_env import AutonomousPhaseEnv, AutonomousTaskConfig, mirror_autonomous_batch
import serpworm.envs.autonomous_obs as auto_obs
from serpworm.rl.models import ProprioceptiveEstimatorActorCritic, RunningMeanStd, RunningNorm
from serpworm.rl.train_autonomous import (
    AutonomousTrainConfig,
    _default_plate_solver,
    build_train_config_from_cli,
    train_autonomous,
)


def _has_hyper_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    from serpworm.physics.rom_hyper import is_hyper_available
    return bool(is_hyper_available())


# ---------------------------------------------------------------------------
# 1. Modular autonomous_env exports & mirror involution
# ---------------------------------------------------------------------------

def test_autonomous_env_modular_exports_and_mirror_involution() -> None:
    expected = {
        'REGIME_NAMES',
        'REGIME_NAMES_V7',
        'REGIME_NAMES_V8',
        'TERRAIN_NAMES',
        'TERRAIN_PROFILES',
        'TERRAIN_PROFILES_V9_NEEDLE',
        'AutonomousTaskConfig',
        'AutonomousPhaseEnv',
        'mirror_autonomous_batch',
    }
    assert expected.issubset(set(auto_env.__all__))
    assert auto_env.AutonomousTaskConfig is auto_curr.AutonomousTaskConfig
    assert auto_env.REGIME_NAMES_V8 is auto_curr.REGIME_NAMES_V8
    assert auto_env.TERRAIN_PROFILES_V9_NEEDLE is auto_curr.TERRAIN_PROFILES_V9_NEEDLE
    assert auto_env.mirror_autonomous_batch is auto_obs.mirror_autonomous_batch

    g = torch.Generator().manual_seed(123)
    for inc_q_err, inc_path, priv_dim in (
        (False, False, 108),
        (True, False, 108),
        (True, False, 109),
        (True, True, 109),
    ):
        frame_dim = 51 + (14 if inc_q_err else 0) + (4 if inc_path else 0)
        obs = torch.randn((8, 16, frame_dim), generator=g)
        priv = torch.randn((8, priv_dim), generator=g)
        est = torch.randn((8, 7), generator=g)
        lat = torch.randn((8, 14), generator=g)

        mo, mp, me, ml = mirror_autonomous_batch(
            obs, priv, est, lat, include_q_err=inc_q_err, include_path_obs=inc_path
        )
        oo, op, oe, ol = mirror_autonomous_batch(
            mo, mp, me, ml, include_q_err=inc_q_err, include_path_obs=inc_path
        )
        assert torch.allclose(oo, obs, atol=1e-6)
        assert torch.allclose(op, priv, atol=1e-6)
        assert torch.allclose(oe, est, atol=1e-6)
        assert torch.allclose(ol, lat, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. FP32 RunningNorm accuracy, legacy FP64 checkpoint roundtrip & fused 3-TCN parity
# ---------------------------------------------------------------------------

def test_running_norm_fp32_accuracy_and_legacy_fp64_roundtrip() -> None:
    devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
    for dev in devices:
        rn = RunningNorm(dim=65, clip=10.0, eps=1e-4, min_var=1e-2).to(dev)
        rms = RunningMeanStd(size=65, device=dev, eps=1e-4, clip=10.0)
        assert rn.mean.dtype == torch.float32
        assert rn.var.dtype == torch.float32
        assert rn.count.dtype == torch.float32

        torch.manual_seed(42)
        batches = [torch.randn((256, 65), device=dev) * 2.5 + 1.25 for _ in range(8)]
        for b in batches:
            rn.update(b)
            rms.update(b)

        # Verify no accidental FP64 promotion
        assert rn.mean.dtype == torch.float32
        assert rn.var.dtype == torch.float32
        assert rn.count.dtype == torch.float32

        all_x = torch.cat(batches, dim=0).double()
        ref_mean = all_x.mean(0).float()
        ref_var = all_x.var(0, unbiased=False).clamp_min(1e-2).float()
        assert (rn.mean - ref_mean).abs().max().item() < 2e-3
        assert (rn.var - ref_var).abs().max().item() < 5e-3
        assert (rms.mean - ref_mean).abs().max().item() < 2e-3

        # Legacy FP64 checkpoint roundtrip (strict=True)
        legacy_sd = {
            'mean': rn.mean.detach().cpu().double(),
            'var': rn.var.detach().cpu().double(),
            'count': rn.count.detach().cpu().double(),
        }
        rn2 = RunningNorm(dim=65, clip=10.0, eps=1e-4, min_var=1e-2).to(dev)
        rn2.load_state_dict(legacy_sd, strict=True)
        assert rn2.mean.dtype == torch.float32
        assert rn2.var.dtype == torch.float32
        assert rn2.count.dtype == torch.float32
        probe = torch.randn((16, 16, 65), device=dev)
        assert torch.allclose(rn(probe), rn2(probe), atol=1e-6)

        rms2 = RunningMeanStd(size=65, device=dev)
        rms2.load_state_dict({
            'mean': rms.mean.detach().cpu().double(),
            'var': rms.var.detach().cpu().double(),
            'count': rms.count.detach().cpu().double(),
            'clip': 10.0,
        })
        assert rms2.mean.dtype == torch.float32
        assert torch.allclose(rms.normalize(probe), rms2.normalize(probe), atol=1e-6)


def test_estnet_fused_three_tcns_matches_sequential_forward_and_grads() -> None:
    torch.manual_seed(99)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    m1 = ProprioceptiveEstimatorActorCritic(65, 16, 109, est_size=7, action_size=14).to(dev)
    m2 = ProprioceptiveEstimatorActorCritic(65, 16, 109, est_size=7, action_size=14).to(dev)
    m2.load_state_dict(m1.state_dict(), strict=True)

    obs = torch.randn((32, 16, 65), device=dev)
    priv = torch.randn((32, 109), device=dev)
    lat = torch.randn((32, 14), device=dev)

    # Sequential reference using individual _encode_seq paths
    seq_n_ref = m1.obs_norm(obs)
    dist_ref, est_ref = m1._actor_dist_and_est(seq_n_ref)
    lp_ref = m1.log_probability(dist_ref, lat)
    val_ref = m1.value(obs, priv)

    # Fused 3-TCN path
    lp_f, _ent_f, val_f, loc_f, std_f, est_f = m2.evaluate_full_dist(obs, priv, lat)

    assert (lp_f - lp_ref).abs().max().item() < 1e-4
    assert (val_f - val_ref).abs().max().item() < 1e-4
    assert (loc_f - dist_ref.loc).abs().max().item() < 1e-4
    assert (std_f - dist_ref.scale).abs().max().item() < 1e-5
    assert (est_f - est_ref).abs().max().item() < 1e-4

    # Backward gradient parity across all parameters (including separate est/actor/critic TCNs)
    loss_ref = lp_ref.mean() + val_ref.square().mean() + est_ref.square().mean()
    loss_f = lp_f.mean() + val_f.square().mean() + est_f.square().mean()
    loss_ref.backward()
    loss_f.backward()
    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert n1 == n2
        if p1.grad is None:
            assert p2.grad is None
        else:
            assert p2.grad is not None
            assert (p1.grad - p2.grad).abs().max().item() < 2e-4, f'grad mismatch on {n1}'


# ---------------------------------------------------------------------------
# 3. Persistent SoA RomHyperCore: zero pack/unpack + lazy coherence + crawling parity
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _has_hyper_cuda(), reason='CUDA + NVRTC rom_hyper required')
def test_rom_hyper_persistent_soa_zero_pack_unpack_and_lazy_coherence() -> None:
    hw = HardwareConfig.v9_needle_clutch()
    task = AutonomousTaskConfig(diverse_v8=True, include_q_err=True, stage=1)
    env = AutonomousPhaseEnv(
        n=64, hardware=hw, task=task, device='cuda',
        plate_solver='rom_hyper', seed=11, noise=True, zero_copy_step=True,
    )
    assert env._is_rom_hyper
    env.c._pack_count = 0
    env.c._unpack_count = 0

    g = torch.Generator(device='cuda').manual_seed(11)
    for _ in range(20):
        act = torch.empty((64, 14), device='cuda').uniform_(-0.5, 0.5, generator=g)
        obs, priv, est, rew, term, trunc, tobs, tpriv, info = env.step(act)
        assert torch.isfinite(obs).all()
        assert torch.isfinite(priv).all()
        assert torch.isfinite(rew).all()

    # Zero AoS<->SoA copies across the entire rollout!
    assert env.c._pack_count == 0, f'unexpected pack calls: {env.c._pack_count}'
    assert env.c._unpack_count == 0, f'unexpected unpack calls: {env.c._unpack_count}'

    # Lazy coherence: reading c.x & c.pipe_cfg unpacks on demand with valid finite tensors
    x_aos = env.c.x
    p_aos = env.c.pipe_cfg
    assert env.c._unpack_count == 2
    assert x_aos.shape == (64, 10, 7) and torch.isfinite(x_aos).all()
    assert p_aos.shape == (64, 12) and torch.isfinite(p_aos).all()

    # External AoS mutation triggers safe repack on next step
    x_aos[:, :, 0].add_(0.005)
    assert env.c._aos_maybe_mutated
    env.step(torch.zeros((64, 14), device='cuda'))
    assert env.c._pack_count == 1
    assert not env.c._aos_maybe_mutated


@pytest.mark.skipif(not _has_hyper_cuda(), reason='CUDA + NVRTC rom_hyper required')
def test_rom_hyper_crawling_parity_vs_v1() -> None:
    from serpworm.physics.rom_core import RomCore
    from serpworm.physics.rom_hyper import RomHyperCore

    hw = HardwareConfig.v9_needle_clutch()
    c_v1 = RomCore(5, 4, dt=0.001, device='cuda', hardware=hw, tangent_interval=4)
    c_v2 = RomHyperCore(5, 4, dt=0.001, device='cuda', hardware=hw, rom=c_v1.rom, tangent_interval=4)

    x0_v1 = float(c_v1.x[0, :10, 0].mean().item())
    x0_v2 = float(c_v2.x[0, :10, 0].mean().item())

    # Canonical 0.4 s peristaltic crawl (32.30 mm target, 0.56% vs FP64 FEM 32.48 mm)
    for k in range(400):
        t = k * 0.001
        vals = []
        for seg in range(5):
            v = 0.85 + 0.70 * math.sin(2.0 * math.pi * 2.5 * t - 0.8 * seg)
            vals.extend([v, v])
        tgt = torch.tensor(vals, device='cuda', dtype=torch.float32)[None, :].expand(4, 10)
        c_v1.target.copy_(tgt)
        c_v2.target.copy_(tgt)
        c_v1.advance_steps(1)
        c_v2.advance_steps(1, flat_no_pipe=True)

    disp_v1_mm = (x0_v1 - float(c_v1.x[0, :10, 0].mean().item())) * 1000.0
    disp_v2_mm = (x0_v2 - float(c_v2.x[0, :10, 0].mean().item())) * 1000.0
    assert abs(disp_v2_mm - 32.48) / 32.48 < 0.015, f'Expected ~32.30 mm vs 32.48 mm FEM, got {disp_v2_mm:.2f} mm'
    rel_err = abs(disp_v2_mm - disp_v1_mm) / max(abs(disp_v1_mm), 1e-3)
    assert rel_err < 0.005, f'RomHyperCore ({disp_v2_mm:.3f} mm) drifted vs V1 RomCore ({disp_v1_mm:.3f} mm): {rel_err:.4%}'


# ---------------------------------------------------------------------------
# 4. Zero-sync rollout equivalence & ping-pong non-aliasing
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _has_hyper_cuda(), reason='CUDA + NVRTC rom_hyper required')
def test_zero_copy_step_bit_parity_and_ping_pong_non_aliasing() -> None:
    hw = HardwareConfig.v9_needle_clutch()
    task = AutonomousTaskConfig(diverse_v8=True, include_q_err=True, stage=3, episode_seconds=0.8)
    dr = DomainRandConfig(enabled=True)

    e_copy = AutonomousPhaseEnv(
        n=32, hardware=hw, task=task, dr=dr, device='cuda',
        plate_solver='rom_hyper', seed=19, noise=False, zero_copy_step=False,
    )
    e_fast = AutonomousPhaseEnv(
        n=32, hardware=hw, task=task, dr=dr, device='cuda',
        plate_solver='rom_hyper', seed=19, noise=False, zero_copy_step=True,
    )
    assert torch.equal(e_copy.obs, e_fast.obs)
    assert torch.equal(e_copy.critic_obs, e_fast.critic_obs)
    assert torch.equal(e_copy.est_target, e_fast.est_target)

    g = torch.Generator(device='cuda').manual_seed(19)
    obs_prev = e_fast.obs
    priv_prev = e_fast.critic_obs
    est_prev = e_fast.est_target

    for _step in range(15):
        act = torch.empty((32, 14), device='cuda').uniform_(-0.7, 0.7, generator=g)
        obs_prev_snap = obs_prev.clone()
        priv_prev_snap = priv_prev.clone()
        est_prev_snap = est_prev.clone()

        r_c = e_copy.step(act)
        r_f = e_fast.step(act)

        # Previous ping-pong slot MUST remain completely unmutated during the next step()!
        assert torch.equal(obs_prev, obs_prev_snap), 'obs ping-pong buffer aliased!'
        assert torch.equal(priv_prev, priv_prev_snap), 'priv ping-pong buffer aliased!'
        assert torch.equal(est_prev, est_prev_snap), 'est ping-pong buffer aliased!'
        assert r_f[0].data_ptr() != obs_prev.data_ptr()

        for idx in range(8):  # obs, priv, est, rew, term, trunc, tobs, tpriv
            assert torch.equal(r_c[idx], r_f[idx]), f'mismatch at step={_step}, output_idx={idx}'
        for k in ('body_vel', 'arc_vel', 'cmd', 'terrain_id', 'pipe_type', 'in_pipe', 'wall_mean_n', 'slip'):
            assert torch.equal(r_c[8][k], r_f[8][k]), f'info[{k!r}] mismatch at step={_step}'

        obs_prev, priv_prev, est_prev = r_f[0], r_f[1], r_f[2]


# ---------------------------------------------------------------------------
# 5. Native torch.cuda.CUDAGraph PPO equivalence (loss, grad, updated weights + dynamic LR)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required for CUDAGraph PPO test')
def test_cuda_graph_ppo_step_matches_eager_and_supports_dynamic_lr() -> None:
    dev = 'cuda'
    torch.manual_seed(77)
    base_b = 256
    half_mb = 64
    full_mb = 2 * half_mb
    H_len, F_dim, P_dim, E_dim, A_dim = 16, 65, 109, 7, 14

    m_eager = ProprioceptiveEstimatorActorCritic(F_dim, H_len, P_dim, E_dim, A_dim).to(dev)
    m_graph = ProprioceptiveEstimatorActorCritic(F_dim, H_len, P_dim, E_dim, A_dim).to(dev)
    m_graph.load_state_dict(m_eager.state_dict(), strict=True)

    lr_eager = 5e-4
    lr_graph_t = torch.tensor(lr_eager, device=dev, dtype=torch.float32)
    opt_eager = torch.optim.Adam(m_eager.parameters(), lr=lr_eager, eps=1e-5, fused=True)
    opt_graph = torch.optim.Adam(m_graph.parameters(), lr=lr_graph_t, eps=1e-5, fused=True, capturable=True)

    f_obs = torch.randn((base_b, H_len, F_dim), device=dev)
    f_priv = torch.randn((base_b, P_dim), device=dev)
    f_est = torch.randn((base_b, E_dim), device=dev)
    f_lat = torch.randn((base_b, A_dim), device=dev)
    f_ret = torch.randn((base_b,), device=dev)
    f_adv = torch.randn((base_b,), device=dev)
    f_val = torch.randn((2 * base_b,), device=dev)
    f_val_m = f_val[base_b:]

    m_obs, m_priv, m_est, m_lat = mirror_autonomous_batch(
        f_obs, f_priv, f_est, f_lat, include_q_err=True, include_path_obs=False
    )
    with torch.no_grad():
        lp0, _, _, loc0, std0, _ = m_eager.evaluate_full_dist(f_obs, f_priv, f_lat)
    f_lp, f_loc, f_std = lp0.detach(), loc0.detach(), std0.detach()

    sym_perm = torch.tensor([1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 10, 11, 12, 13], device=dev, dtype=torch.long)
    sym_sign = torch.tensor([1.0] * 10 + [-1.0] * 4, device=dev, dtype=torch.float32)
    est_sym_sign = torch.tensor([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0], device=dev, dtype=torch.float32)

    def _compute_loss(model: ProprioceptiveEstimatorActorCritic, ob, pr, es, la, ret, adv, olp, oloc, ostd, vold):
        new_lp, _ent, new_v, loc, std, est_p = model.evaluate_full_dist(ob, pr, la)
        # Note: use deterministic entropy proxy (Gaussian differential entropy) so Monte Carlo RNG
        # draws during warmup/capture do not diverge between eager and graph.
        ent_det = (0.5 + 0.5 * math.log(2.0 * math.pi) + std[:half_mb].clamp_min(1e-6).log()).sum(-1).mean()
        ratio = (new_lp[:half_mb] - olp).clamp(-8.0, 8.0).exp()
        pol = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
        v_clip = vold + (new_v - vold).clamp(-0.2, 0.2)
        v_loss = 0.5 * torch.maximum((new_v - ret).square(), (v_clip - ret).square()).mean()
        est_loss = F.smooth_l1_loss(est_p, es, beta=0.15)
        sym_loss = (
            (loc[half_mb:] - loc[:half_mb][:, sym_perm] * sym_sign).square().mean()
            + 0.25 * (new_v[half_mb:] - new_v[:half_mb]).square().mean()
            + 0.25 * (est_p[half_mb:] - est_p[:half_mb] * est_sym_sign).square().mean()
        )
        return pol + 0.5 * v_loss + est_loss - 0.003 * ent_det + 0.5 * sym_loss

    # Static graph buffers
    cg_sub = torch.arange(half_mb, device=dev, dtype=torch.long)
    cg_ob = torch.zeros((full_mb, H_len, F_dim), device=dev)
    cg_pr = torch.zeros((full_mb, P_dim), device=dev)
    cg_es = torch.zeros((full_mb, E_dim), device=dev)
    cg_la = torch.zeros((full_mb, A_dim), device=dev)
    cg_ret = torch.zeros((full_mb,), device=dev)
    cg_vold = torch.zeros((full_mb,), device=dev)
    cg_adv = torch.zeros((half_mb,), device=dev)
    cg_lp = torch.zeros((half_mb,), device=dev)
    cg_loc = torch.zeros((half_mb, A_dim), device=dev)
    cg_std = torch.ones((half_mb, A_dim), device=dev)
    cg_loss_out = torch.zeros((), device=dev)
    g_params = list(m_graph.parameters())

    def _graph_step() -> None:
        torch.index_select(f_obs, 0, cg_sub, out=cg_ob[:half_mb])
        torch.index_select(m_obs, 0, cg_sub, out=cg_ob[half_mb:])
        torch.index_select(f_priv, 0, cg_sub, out=cg_pr[:half_mb])
        torch.index_select(m_priv, 0, cg_sub, out=cg_pr[half_mb:])
        torch.index_select(f_est, 0, cg_sub, out=cg_es[:half_mb])
        torch.index_select(m_est, 0, cg_sub, out=cg_es[half_mb:])
        torch.index_select(f_lat, 0, cg_sub, out=cg_la[:half_mb])
        torch.index_select(m_lat, 0, cg_sub, out=cg_la[half_mb:])
        torch.index_select(f_ret, 0, cg_sub, out=cg_ret[:half_mb])
        cg_ret[half_mb:].copy_(cg_ret[:half_mb])
        torch.index_select(f_val, 0, cg_sub, out=cg_vold[:half_mb])
        torch.index_select(f_val_m, 0, cg_sub, out=cg_vold[half_mb:])
        torch.index_select(f_adv, 0, cg_sub, out=cg_adv)
        torch.index_select(f_lp, 0, cg_sub, out=cg_lp)
        torch.index_select(f_loc, 0, cg_sub, out=cg_loc)
        torch.index_select(f_std, 0, cg_sub, out=cg_std)
        opt_graph.zero_grad(set_to_none=False)
        loss_g = _compute_loss(m_graph, cg_ob, cg_pr, cg_es, cg_la, cg_ret, cg_adv, cg_lp, cg_loc, cg_std, cg_vold)
        loss_g.backward()
        nn.utils.clip_grad_norm_(g_params, 0.8)
        opt_graph.step()
        m_graph.logstd.data.clamp_(-2.6, -0.7)
        cg_loss_out.copy_(loss_g.detach())

    # Snapshot, warmup, capture, restore in-place
    snap = [p.detach().clone() for p in g_params]
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            _graph_step()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        _graph_step()
    torch.cuda.current_stream().wait_stream(s)
    with torch.no_grad():
        for p, sp in zip(g_params, snap):
            p.copy_(sp)
            if p.grad is not None:
                p.grad.zero_()
        for st in opt_graph.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    v.zero_()

    # Replay 4 minibatches, changing dynamic LR halfway through!
    slices = [
        torch.arange(0, 64, device=dev),
        torch.arange(64, 128, device=dev),
        torch.arange(128, 192, device=dev),
        torch.arange(192, 256, device=dev),
    ]
    for step_i, sub in enumerate(slices):
        if step_i == 2:
            lr_eager = 2e-4
            for pg in opt_eager.param_groups:
                pg['lr'] = lr_eager
            lr_graph_t.fill_(lr_eager)

        ob = torch.cat((f_obs[sub], m_obs[sub]), dim=0)
        pr = torch.cat((f_priv[sub], m_priv[sub]), dim=0)
        es = torch.cat((f_est[sub], m_est[sub]), dim=0)
        la = torch.cat((f_lat[sub], m_lat[sub]), dim=0)
        ret = torch.cat((f_ret[sub], f_ret[sub]), dim=0)
        vold = torch.cat((f_val[sub], f_val_m[sub]), dim=0)
        opt_eager.zero_grad(set_to_none=False)
        loss_e = _compute_loss(m_eager, ob, pr, es, la, ret, f_adv[sub], f_lp[sub], f_loc[sub], f_std[sub], vold)
        loss_e.backward()
        nn.utils.clip_grad_norm_(list(m_eager.parameters()), 0.8)
        opt_eager.step()
        m_eager.logstd.data.clamp_(-2.6, -0.7)

        cg_sub.copy_(sub)
        g.replay()
        torch.cuda.synchronize()

        assert abs(float(cg_loss_out.item()) - float(loss_e.item())) < 1e-4

    for (ne, pe), (ng, pg) in zip(m_eager.named_parameters(), m_graph.named_parameters()):
        assert ne == ng
        diff = (pe - pg).abs().max().item()
        assert diff < 1e-4, f'CUDAGraph vs eager weight mismatch on {ne}: {diff:.3e}'


# ---------------------------------------------------------------------------
# 6. End-to-end train_autonomous smoke tests (estnet CUDAGraph + resume + flexwm fallback)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _has_hyper_cuda(), reason='CUDA + NVRTC rom_hyper required')
def test_train_autonomous_cli_default_solver_and_smoke(tmp_path: Path) -> None:
    assert _default_plate_solver() == 'rom_hyper'
    cfg_cli, _ = build_train_config_from_cli([
        '--envs', '64', '--horizon', '8', '--rollouts', '2',
        '--hardware-preset', 'v9_needle_clutch', '--diverse-v8', '--include-q-err',
        '--out', str(tmp_path / 'cli'),
    ])
    assert cfg_cli.plate_solver == 'rom_hyper'
    assert cfg_cli.cuda_graph is True

    # Run estnet with CUDAGraph enabled + save checkpoint + resume with CUDAGraph enabled
    run_dir = tmp_path / 'estnet_cg'
    cfg = AutonomousTrainConfig(
        hardware=HardwareConfig.v9_needle_clutch(),
        task=AutonomousTaskConfig(diverse_v8=True, include_q_err=True, stage=1),
        envs=64, horizon=8, rollouts=2, epochs=2, minibatches=4,
        plate_solver='rom_hyper', cuda_graph=True, amp_bf16=True,
        save_every=2, eval_every=0, seed=13,
    )
    import json

    res1 = train_autonomous(cfg, run_dir)
    assert res1['latest'] is not None
    assert res1['latest']['rollout'] == 2
    assert res1['latest']['guard_breakdown']['nonfinite'] == 0
    cfg_json = json.loads((run_dir / 'config.json').read_text(encoding='utf-8'))
    assert cfg_json['cuda_graph_ppo'] is True
    assert cfg_json['cuda_graph_sample'] is True
    assert cfg_json['effective_plate_solver'] == 'rom_hyper'
    prog1 = json.loads((run_dir / 'progress.json').read_text(encoding='utf-8'))
    assert len(prog1['history']) == 2
    assert all(r['guard_breakdown']['nonfinite'] == 0 for r in prog1['history'])
    ckpt_path = run_dir / 'latest.pt'
    assert ckpt_path.exists()

    # Resume with CUDAGraph enabled (tests capturable+tensor lr restoration on load_state_dict!)
    cfg_res = AutonomousTrainConfig(
        hardware=HardwareConfig.v9_needle_clutch(),
        task=AutonomousTaskConfig(diverse_v8=True, include_q_err=True, stage=1),
        envs=64, horizon=8, rollouts=1, epochs=2, minibatches=4,
        plate_solver='rom_hyper', cuda_graph=True, amp_bf16=True,
        save_every=1, eval_every=0, seed=13,
    )
    res2 = train_autonomous(cfg_res, run_dir, resume=ckpt_path)
    assert res2['latest'] is not None
    assert res2['latest']['rollout'] == 3
    assert res2['latest']['guard_breakdown']['nonfinite'] == 0

    # Cross-mode resume: CUDAGraph-saved checkpoint resumes cleanly into eager (--no-cuda-graph) mode
    cfg_eager_res = AutonomousTrainConfig(
        hardware=HardwareConfig.v9_needle_clutch(),
        task=AutonomousTaskConfig(diverse_v8=True, include_q_err=True, stage=1),
        envs=64, horizon=8, rollouts=1, epochs=1, minibatches=4,
        plate_solver='rom_hyper', cuda_graph=False, amp_bf16=True,
        save_every=1, eval_every=0, seed=13,
    )
    res3 = train_autonomous(cfg_eager_res, run_dir, resume=ckpt_path)
    assert res3['latest'] is not None
    assert res3['latest']['rollout'] == 4
    assert res3['latest']['guard_breakdown']['nonfinite'] == 0

    # FlexWM safe fallback smoke test with cuda_graph=True
    wm_dir = tmp_path / 'flexwm_cg'
    cfg_wm = AutonomousTrainConfig(
        hardware=HardwareConfig.v9_needle_clutch(),
        task=AutonomousTaskConfig(diverse_v8=True, include_q_err=True, stage=1),
        arch='flexwm', wm_horizon=4, plan_horizon=2, moe_experts=4,
        wm_epochs=1, wm_chunks=64, wm_mb_size=32,
        envs=32, horizon=8, rollouts=1, epochs=1, minibatches=2,
        plate_solver='rom_hyper', cuda_graph=True, amp_bf16=True,
        save_every=1, eval_every=0, seed=17,
    )
    res_wm = train_autonomous(cfg_wm, wm_dir)
    assert res_wm['latest'] is not None
    assert res_wm['latest']['rollout'] == 1
    assert res_wm['latest']['guard_breakdown']['nonfinite'] == 0


# ---------------------------------------------------------------------------
# 7. QA Regression Tests: partial-half lazy AoS access & 69D path-obs reset sync
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _has_hyper_cuda(), reason='CUDA + NVRTC rom_hyper required')
def test_rom_hyper_partial_aos_read_and_setter_preserves_other_half() -> None:
    hw = HardwareConfig.v9_needle_clutch()
    task = AutonomousTaskConfig(diverse_v8=True, include_q_err=True, stage=1)

    # (a) Read ONLY c.x after diverse_v8 reset -> step() -> c.pipe_cfg MUST NOT be wiped!
    env_a = AutonomousPhaseEnv(
        n=32, hardware=hw, task=task, device='cuda',
        plate_solver='rom_hyper', seed=23, noise=False, zero_copy_step=True,
    )
    ref_a = AutonomousPhaseEnv(
        n=32, hardware=hw, task=task, device='cuda',
        plate_solver='rom_hyper', seed=23, noise=False, zero_copy_step=True,
    )
    act = torch.full((32, 14), 0.35, device='cuda')
    _ = env_a.c.x  # state-only read while _aos_param_valid is still False!
    env_a.step(act)
    ref_a.step(act)
    assert int((env_a.c.pipe_cfg[:, 0] > 0.5).sum().item()) > 0
    assert torch.equal(env_a.c.pipe_cfg, ref_a.c.pipe_cfg)
    assert (env_a.c.x - ref_a.c.x).abs().max().item() < 1e-6

    # (b) Advance 6 steps so SoA poses move away from initial AoS, read ONLY c.pipe_cfg -> step() -> no teleport!
    env_b = AutonomousPhaseEnv(
        n=32, hardware=hw, task=task, device='cuda',
        plate_solver='rom_hyper', seed=23, noise=False, zero_copy_step=True,
    )
    ref_b = AutonomousPhaseEnv(
        n=32, hardware=hw, task=task, device='cuda',
        plate_solver='rom_hyper', seed=23, noise=False, zero_copy_step=True,
    )
    for k in range(6):
        a_k = torch.full((32, 14), 0.5 * math.sin(0.6 * k), device='cuda')
        env_b.step(a_k)
        ref_b.step(a_k)
    _ = env_b.c.pipe_cfg  # param-only read while _aos_state_valid is False!
    env_b.step(act)
    ref_b.step(act)
    assert (env_b.c.x - ref_b.c.x).abs().max().item() < 1e-6
    assert torch.equal(env_b.c.pipe_cfg, ref_b.c.pipe_cfg)

    # (c) Single-tensor setter on state while _aos_state_valid is False preserves sibling state & params
    env_b.step(act)
    ref_b.step(act)
    assert not env_b.c._aos_state_valid
    env_b.c.target = env_b.c._target.clone()  # setter unpacks state first before replacing _target
    env_b.step(act)
    ref_b.step(act)
    assert (env_b.c.x - ref_b.c.x).abs().max().item() < 1e-6
    assert torch.equal(env_b.c.pipe_cfg, ref_b.c.pipe_cfg)


@pytest.mark.skipif(not _has_hyper_cuda(), reason='CUDA + NVRTC rom_hyper required')
def test_rom_hyper_include_path_obs_69d_reset_syncs_wz_norm_and_priv() -> None:
    hw = HardwareConfig.v9_needle_clutch()
    task = AutonomousTaskConfig(
        diverse_v8=True, include_q_err=True, include_path_obs=True,
        stage=2, episode_seconds=0.4,
    )
    env = AutonomousPhaseEnv(
        n=32, hardware=hw, task=task, device='cuda',
        plate_solver='rom_hyper', seed=29, noise=False, zero_copy_step=True,
    )
    assert env.frame_size == 69
    wz_sc = max(0.10, env.task.wz_max_rad_s)

    def _assert_reset_sync(mask: torch.Tensor, obs_t: torch.Tensor, priv_t: torch.Tensor) -> None:
        assert bool(mask.any())
        wz_norm = (env.cmd[mask, 1] / wz_sc).float()
        wz_err = ((env.filtered_vel[mask, 2] - env.cmd[mask, 1]) / wz_sc).float()
        # 69D layout: [base_frame(65), path_feat(4)] -> base_frame[-2] is index -6
        assert (env.history[mask, :, -2] - wz_norm[:, None]).abs().max().item() == 0.0
        assert (obs_t[mask, :, -6] - wz_norm[:, None]).abs().max().item() == 0.0
        assert (priv_t[mask, 8] - wz_err).abs().max().item() == 0.0

    # 1. Initial full reset
    assert float(env.cmd[:, 1].abs().max().item()) > 1e-3, 'expected non-zero guidance wz_ref on reset'
    _assert_reset_sync(torch.ones(32, device='cuda', dtype=torch.bool), env.obs, env.critic_obs)

    # 2. Explicit selective reset
    sel_mask = torch.zeros(32, device='cuda', dtype=torch.bool)
    sel_mask[::2] = True
    obs_r, priv_r, _ = env.reset(sel_mask)
    _assert_reset_sync(sel_mask, obs_r, priv_r)

    # 3. Step through episode truncation (episode_seconds=0.4s -> 4 policy steps) triggering auto-reset in _step_rom_hyper
    act = torch.zeros((32, 14), device='cuda')
    pipes_before = int((env.c.pipe_cfg[:, 0] > 0.5).sum().item())
    assert pipes_before > 0
    saw_done = False
    for _ in range(6):
        obs_s, priv_s, _, _, term, trunc, _, _, _ = env.step(act)
        done = term | trunc
        if bool(done.any()):
            saw_done = True
            _assert_reset_sync(done, obs_s, priv_s)
    assert saw_done, 'expected episode truncation reset within 6 steps'
    assert int((env.c.pipe_cfg[:, 0] > 0.5).sum().item()) > 0

