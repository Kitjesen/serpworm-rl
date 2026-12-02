"""Comprehensive unit, contract, WMR isolation, Z2 equivariance, and latency tests for FlexWM (v9)."""
from __future__ import annotations

from pathlib import Path
import time

import pytest
import torch

from serpworm.envs.autonomous_env import mirror_autonomous_batch
from serpworm.rl.him_dreamwaq import (
    GroupEquivariantPolicyWrapper,
    build_action_mirror_spec,
    build_obs_mirror_spec,
    mirror_tensor_by_spec,
)
from serpworm.rl.train_autonomous import AutonomousTrainConfig, save_v6_checkpoint
from serpworm.rl.world_model import (
    ProprioWorldModelActorCritic,
    WorldModelConfig,
    build_autonomous_model_from_ckpt,
    compute_risk_targets,
    extract_valid_sequence_chunks,
    mirror_world_model_chunks,
)


@pytest.mark.parametrize('frame_size,priv_size', [(51, 102), (65, 108)])
def test_flexwm_interfaces_and_1s_imagination_shapes(frame_size: int, priv_size: int):
    torch.manual_seed(11)
    cfg = WorldModelConfig(imagine_horizon=10, plan_horizon=2, num_experts=4)
    model = ProprioWorldModelActorCritic(
        frame_size=frame_size,
        history_len=16,
        privileged_size=priv_size,
        est_size=7,
        action_size=14,
        config=cfg,
    )
    bsz, horizon = 8, 10
    obs = torch.randn(bsz, 16, frame_size)
    priv = torch.randn(bsz, priv_size)
    fut_act = torch.tanh(torch.randn(bsz, horizon, 14))
    fut_cmd = torch.tanh(torch.randn(bsz, horizon, 3))

    model.obs_norm.update(obs[:, -1, :])
    model.priv_norm.update(priv)

    # PPO rollout interface
    act, lat, lp, val = model.sample(obs, priv)
    assert act.shape == (bsz, 14) and lat.shape == (bsz, 14)
    assert lp.shape == (bsz,) and val.shape == (bsz,)
    assert float(act.detach().abs().max().item()) <= 1.0

    # PPO evaluate_full & evaluate_full_dist interfaces
    lp1, ent1, v1, det_mu, est1 = model.evaluate_full(obs, priv, lat)
    lp2, ent2, v2, loc2, std2, est2 = model.evaluate_full_dist(obs, priv, lat)
    assert lp1.shape == (bsz,) and ent1.shape == (bsz,) and v1.shape == (bsz,)
    assert det_mu.shape == (bsz, 14) and est1.shape == (bsz, 7)
    assert loc2.shape == (bsz, 14) and std2.shape == (bsz, 14) and est2.shape == (bsz, 7)
    assert torch.allclose(lp1, lp2, atol=1e-6)
    assert torch.allclose(v1, v2, atol=1e-6)
    assert torch.allclose(est1, est2, atol=1e-6)

    # Deterministic eval & deploy interfaces
    model.eval()
    with torch.no_grad():
        a_only = model.action(obs)
        a_est, est_d = model.action_with_estimate(obs)
        a_ctx, est_c, z_c, f_wm_c = model.action_with_context(obs)
        a_wm, ws, router_w = model.action_with_world_model(obs)
    assert torch.equal(a_only, a_est) and torch.equal(a_only, a_ctx) and torch.equal(a_only, a_wm)
    assert torch.equal(est_d, est_c) and torch.equal(est_d, ws.est_pred)
    assert z_c.shape == (bsz, cfg.latent_dim)
    assert f_wm_c.shape == (bsz, model.f_wm_dim)
    assert ws.future_est.shape == (bsz, cfg.plan_horizon, 7)
    assert ws.future_risk.shape == (bsz, cfg.plan_horizon, 3)
    assert router_w.shape == (bsz, cfg.num_experts)
    assert torch.allclose(router_w.sum(dim=-1), torch.ones(bsz), atol=1e-5)

    # Physical range constraints on est and risk
    assert (est_d[:, 3] >= 0.0).all() and (est_d[:, 3] <= 1.0).all()
    assert (est_d[:, 4] >= -1.0).all() and (est_d[:, 4] <= 1.0).all()
    assert (est_d[:, 5:7] >= 0.0).all() and (est_d[:, 5:7] <= 1.0).all()
    assert (ws.risk_pred >= 0.0).all() and (ws.risk_pred <= 1.0).all()

    # Open-loop K=10 (1.0 s) imagination
    with torch.no_grad():
        imag_ol = model.imagine(obs, fut_act)
        imag_cl = model.imagine_policy(obs, horizon=horizon)
        imag_cf = model.imagine_policy(obs, future_cmds=fut_cmd)

    for imag in (imag_ol, imag_cl, imag_cf):
        assert imag.h_seq.shape == (bsz, horizon, cfg.deter_dim)
        assert imag.z_seq.shape == (bsz, horizon, cfg.latent_dim)
        assert imag.pred_z_seq.shape == (bsz, horizon, cfg.latent_dim)
        assert imag.est_seq.shape == (bsz, horizon, 7)
        assert imag.risk_seq.shape == (bsz, horizon, 3)
        assert imag.rew_seq.shape == (bsz, horizon)
        assert imag.act_seq.shape == (bsz, horizon, 14)
        for t in imag:
            assert torch.isfinite(t).all()
        # LayerNorm residual transition keeps z norm strictly bounded across all 10 steps
        z_norms = imag.z_seq.norm(dim=-1)
        assert float(z_norms.max().item()) < 20.0

    # Parameter summary sanity
    ps = model.parameter_summary()
    assert ps['deploy_params'] > 0 and ps['critic_params'] > 0
    assert ps['total_trainable_params'] >= ps['deploy_params'] + ps['critic_params']


def test_wmr_strict_policy_to_world_gradient_isolation():
    """Verify WMR strict stop-gradient cutoff between PPO policy and multi-step world model."""
    torch.manual_seed(23)
    model = ProprioWorldModelActorCritic(
        frame_size=51,
        history_len=16,
        privileged_size=108,
        est_size=7,
        action_size=14,
        config=WorldModelConfig(imagine_horizon=10, plan_horizon=2, rec_coef=0.1),
    )
    bsz, k_steps = 8, 10
    obs = torch.randn(bsz, 16, 51)
    priv = torch.randn(bsz, 108)
    _, lat, _, _ = model.sample(obs, priv)

    # 1. PPO actor + critic loss MUST produce zero gradient on all world-model & EMA parameters
    model.zero_grad(set_to_none=True)
    lp, ent, val, _, _, _ = model.evaluate_full_dist(obs, priv, lat.detach())
    ppo_loss = -lp.mean() - 0.01 * ent.mean() + 0.5 * val.square().mean()
    ppo_loss.backward()

    wm_param_ids = {id(p) for p in model.world_model_parameters()}
    pol_param_ids = {id(p) for p in model.policy_parameters()}
    assert wm_param_ids.isdisjoint(pol_param_ids)

    for name, p in model.named_parameters():
        if name.startswith('ema_'):
            assert not p.requires_grad and p.grad is None
        elif id(p) in wm_param_ids:
            assert p.grad is None, f'WMR gradient leak into world-model parameter: {name}'
        elif id(p) in pol_param_ids:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f'Missing policy grad: {name}'
            assert float(p.grad.abs().sum().item()) > 0.0

    # 2. World-model multi-step loss MUST produce zero gradient on policy & EMA parameters
    model.zero_grad(set_to_none=True)
    obs_chunks = torch.randn(bsz, k_steps + 1, 16, 51)
    acts = torch.tanh(torch.randn(bsz, k_steps, 14))
    ests = torch.randn(bsz, k_steps + 1, 7)
    risks = torch.rand(bsz, k_steps + 1, 3)
    rews = torch.randn(bsz, k_steps)
    wm_loss, metrics = model.compute_world_model_losses(
        obs_chunks, acts, ests, risk_targets=risks, rew_targets=rews
    )
    assert torch.isfinite(wm_loss)
    for k in ('wm_total_loss', 'cdp_loss', 'vicreg_loss', 'fut_est_loss', 'fut_risk_loss', 'vx_mae_k1', 'vx_mae_kmid', 'vx_mae_kend'):
        assert k in metrics and torch.isfinite(metrics[k])
    wm_loss.backward()

    for name, p in model.named_parameters():
        if name.startswith('ema_'):
            assert not p.requires_grad and p.grad is None
        elif id(p) in pol_param_ids:
            assert p.grad is None, f'World-model gradient leaked into policy parameter: {name}'
        elif id(p) in wm_param_ids:
            assert p.grad is not None and torch.isfinite(p.grad).all(), f'Missing world-model grad: {name}'


def test_open_loop_imagination_zero_future_leakage():
    """Perturbing future observations t+1..t+10 must NOT alter open-loop 1.0 s predictions."""
    torch.manual_seed(31)
    model = ProprioWorldModelActorCritic(
        frame_size=51, history_len=16, privileged_size=108, config=WorldModelConfig(imagine_horizon=10)
    ).eval()
    obs_chunks = torch.randn(4, 11, 16, 51)
    acts = torch.tanh(torch.randn(4, 10, 14))

    obs_chunks_pert = obs_chunks.clone()
    obs_chunks_pert[:, 1:, :, :] += 50.0  # massive perturbation to future frames

    with torch.no_grad():
        im_a = model.imagine(obs_chunks[:, 0], acts)
        im_b = model.imagine(obs_chunks_pert[:, 0], acts)
        assert torch.equal(im_a.z_seq, im_b.z_seq)
        assert torch.equal(im_a.est_seq, im_b.est_seq)
        assert torch.equal(im_a.risk_seq, im_b.risk_seq)
        assert torch.equal(im_a.rew_seq, im_b.rew_seq)

        # Also verify action conditioning genuinely affects future predictions
        acts_alt = -acts
        im_c = model.imagine(obs_chunks[:, 0], acts_alt)
        assert float((im_a.est_seq - im_c.est_seq).abs().max().item()) > 1e-3


def test_extract_valid_sequence_chunks_episode_masking_and_risk_shapes():
    torch.manual_seed(42)
    t_len, n_envs, k_steps = 20, 4, 10
    obs_buf = torch.randn(t_len, n_envs, 16, 51)
    act_buf = torch.tanh(torch.randn(t_len, n_envs, 14))
    est_buf = torch.randn(t_len, n_envs, 7)
    risk_buf = compute_risk_targets(
        wall_mean_n=torch.rand(t_len, n_envs) * 5.0,
        slip_m_s=torch.rand(t_len, n_envs) * 0.10,
        clearance_m=torch.rand(t_len, n_envs) * 0.03,
    )
    assert risk_buf.shape == (t_len, n_envs, 3)
    assert float(risk_buf.min()) >= 0.0 and float(risk_buf.max()) <= 1.0
    rew_buf = torch.randn(t_len, n_envs)
    done_buf = torch.zeros(t_len, n_envs, dtype=torch.bool)
    done_buf[5, :] = True  # all envs reset at t=5

    # Extract every possible chunk (max_start * n_envs = 10 * 4 = 40)
    chunks = extract_valid_sequence_chunks(
        obs_buf, act_buf, est_buf, risk_buf, rew_buf, done_buf, horizon=k_steps, max_chunks=100
    )
    assert chunks is not None
    m = chunks['obs_seq_chunks'].shape[0]
    assert m == (t_len - k_steps) * n_envs
    assert chunks['valid_mask'].shape == (m, k_steps)
    # Any chunk starting at t0 <= 5 must have valid_mask == 0 from step (5 - t0) onward (no cross-reset!)
    # Verify monotonic validity: once 0, stays 0
    vm = chunks['valid_mask']
    assert (vm[:, 1:] <= vm[:, :-1] + 1e-6).all()
    assert float(vm.sum()) > 0.0 and float((vm == 0).sum()) > 0.0

    # Verify compute_world_model_losses accepts both [M, K+1, 3] and [M, K, 3] risk_targets
    model = ProprioWorldModelActorCritic(frame_size=51, history_len=16, privileged_size=108)
    l_kp1, _ = model.compute_world_model_losses(
        chunks['obs_seq_chunks'][:8],
        chunks['actions'][:8],
        chunks['est_targets'][:8],
        risk_targets=chunks['risk_targets'][:8],
        rew_targets=chunks['rew_targets'][:8],
        valid_mask=chunks['valid_mask'][:8],
    )
    l_k, _ = model.compute_world_model_losses(
        chunks['obs_seq_chunks'][:8],
        chunks['actions'][:8],
        chunks['est_targets'][:8],
        risk_targets=chunks['risk_targets'][:8, 1:, :],
        rew_targets=chunks['rew_targets'][:8],
        valid_mask=chunks['valid_mask'][:8],
    )
    assert torch.isfinite(l_kp1) and torch.isfinite(l_k)


@pytest.mark.parametrize('include_q_err', [False, True])
def test_mirror_chunks_and_z2_equivariant_wrapper_compatibility(include_q_err: bool):
    torch.manual_seed(55)
    frame_size = 65 if include_q_err else 51
    obs = torch.randn(4, 16, frame_size)
    acts = torch.tanh(torch.randn(4, 10, 14))
    ests = torch.randn(4, 11, 7)
    chunks = {
        'obs_seq_chunks': torch.randn(4, 11, 16, frame_size),
        'actions': acts,
        'est_targets': ests,
        'risk_targets': torch.rand(4, 11, 3),
        'rew_targets': torch.randn(4, 10),
        'valid_mask': torch.ones(4, 10),
    }

    m1 = mirror_world_model_chunks(chunks, include_q_err=include_q_err)
    m2 = mirror_world_model_chunks(m1, include_q_err=include_q_err)
    assert torch.allclose(m2['obs_seq_chunks'], chunks['obs_seq_chunks'], atol=1e-6)
    assert torch.allclose(m2['actions'], chunks['actions'], atol=1e-6)
    assert torch.allclose(m2['est_targets'], chunks['est_targets'], atol=1e-6)

    # Must match autonomous_env.mirror_autonomous_batch exactly
    ref_obs, _, ref_est, ref_act = mirror_autonomous_batch(
        chunks['obs_seq_chunks'][:, 0],
        torch.zeros(4, 108),
        chunks['est_targets'][:, 0],
        chunks['actions'][:, 0],
        include_q_err=include_q_err,
    )
    assert torch.allclose(m1['obs_seq_chunks'][:, 0], ref_obs, atol=1e-6)
    assert torch.allclose(m1['est_targets'][:, 0], ref_est, atol=1e-6)
    assert torch.allclose(m1['actions'][:, 0], ref_act, atol=1e-6)

    # Exact Z2 equivariance with GroupEquivariantPolicyWrapper
    model = ProprioWorldModelActorCritic(
        frame_size=frame_size, history_len=16, privileged_size=108
    ).eval()
    wrapped = GroupEquivariantPolicyWrapper(model, include_q_err=include_q_err).eval()
    obs_spec = build_obs_mirror_spec(frame_size, include_q_err=include_q_err)
    act_spec = build_action_mirror_spec(14)

    with torch.no_grad():
        obs_m = mirror_tensor_by_spec(obs, *obs_spec)
        a_orig, e_orig, z_orig, f_orig = wrapped.action_with_context(obs)
        a_mirr, e_mirr, _, _ = wrapped.action_with_context(obs_m)
        a_orig_m = mirror_tensor_by_spec(a_orig, *act_spec)
        assert float((a_mirr - a_orig_m).abs().max().item()) < 1e-5
        assert z_orig.shape == (4, model.latent_dim) and f_orig.shape == (4, model.f_wm_dim)
        assert torch.isfinite(e_orig).all() and torch.isfinite(e_mirr).all()

        # Saddle escape test: exact symmetric straight-moving state must NOT lock yaw to 0
        obs_sym = torch.zeros(1, 16, frame_size)
        obs_sym[:, :, -3] = 0.8  # cmd_vx > 0, cmd_wz = 0, stop = 0
        a_saddle = wrapped.action(obs_sym)
        assert float(a_saddle[:, 10:14].abs().max().item()) > 1e-4


def test_flexwm_1s_learning_convergence_and_ema_tracking():
    """Verify multi-step K=10 (1.0 s) world model cleanly reduces prediction error on a deterministic system."""
    torch.manual_seed(77)
    model = ProprioWorldModelActorCritic(
        frame_size=51,
        history_len=16,
        privileged_size=108,
        config=WorldModelConfig(imagine_horizon=10, plan_horizon=2),
    )
    opt = torch.optim.Adam(model.world_model_parameters(), lr=3e-3)

    # Build a smooth deterministic toy physical rollout (M=32, K=10)
    m, k_steps = 32, 10
    base_vx = torch.linspace(0.2, 0.9, m)
    acts = torch.zeros(m, k_steps, 14)
    acts[:, :, 10] = torch.linspace(-0.5, 0.5, m)[:, None]
    obs_chunks = torch.zeros(m, k_steps + 1, 16, 51)
    est_tgts = torch.zeros(m, k_steps + 1, 7)
    risk_tgts = torch.zeros(m, k_steps + 1, 3)
    rew_tgts = torch.zeros(m, k_steps)
    for step in range(k_steps + 1):
        vx_t = (base_vx + 0.03 * step * acts[:, 0, 10]).clamp(0.0, 1.2)
        obs_chunks[:, step, :, 0] = vx_t[:, None]
        obs_chunks[:, step, :, -3] = base_vx[:, None]
        est_tgts[:, step, 0] = vx_t
        est_tgts[:, step, 3] = min(1.0, 0.1 + 0.06 * step) if step > 3 else 0.05
        risk_tgts[:, step, 0] = est_tgts[:, step, 3]
        if step < k_steps:
            rew_tgts[:, step] = vx_t

    model.obs_norm.update(obs_chunks[:, 0, -1, :])
    ema_before = model.ema_latent_head[0].weight.detach().clone()

    first_loss = None
    last_loss = None
    first_vx_1s = None
    last_vx_1s = None
    for it in range(35):
        loss, metrics = model.compute_world_model_losses(
            obs_chunks, acts, est_tgts, risk_targets=risk_tgts, rew_targets=rew_tgts
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        model.update_ema_target(momentum=0.95)
        if it == 0:
            first_loss = float(loss.item())
            first_vx_1s = float(metrics['vx_mae_kend'].item())
        last_loss = float(loss.item())
        last_vx_1s = float(metrics['vx_mae_kend'].item())

    assert first_loss is not None and last_loss is not None
    assert last_loss < 0.35 * first_loss
    assert last_vx_1s < 0.35 * first_vx_1s
    ema_after = model.ema_latent_head[0].weight.detach()
    assert float((ema_after - ema_before).abs().max().item()) > 1e-4


def test_flexwm_checkpoint_roundtrip_and_1thread_cpu_latency(tmp_path: Path):
    """Verify FlexWM checkpoint save/load parity and real-time single-thread CPU latency."""
    torch.set_num_threads(1)
    torch.manual_seed(99)
    cfg = AutonomousTrainConfig(arch='flexwm', wm_horizon=10, plan_horizon=2, moe_experts=4)
    model = ProprioWorldModelActorCritic(
        frame_size=51,
        history_len=16,
        privileged_size=108,
        est_size=7,
        action_size=14,
        config=WorldModelConfig(imagine_horizon=10, plan_horizon=2, num_experts=4),
    ).eval()
    opt = torch.optim.Adam(model.policy_parameters(), lr=3e-4)
    wm_opt = torch.optim.Adam(model.world_model_parameters(), lr=3e-4)

    ckpt_path = tmp_path / 'flexwm_test.pt'
    save_v6_checkpoint(ckpt_path, model, opt, cfg, rollout=1, samples=1024, stage=1, metrics={}, wm_optimizer=wm_opt)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    assert ckpt['arch'] == 'flexwm'
    assert ckpt['schema'] == 'serpworm_autonomous_v9_flexwm'
    assert ckpt['wm_config']['imagine_horizon'] == 10

    loaded = build_autonomous_model_from_ckpt(ckpt, device='cpu')
    assert isinstance(loaded, ProprioWorldModelActorCritic)

    obs = torch.randn(1, 16, 51)
    with torch.no_grad():
        a1, ws1, rw1 = model.action_with_world_model(obs)
        a2, ws2, rw2 = loaded.action_with_world_model(obs)
    assert torch.equal(a1, a2)
    assert torch.equal(ws1.est_pred, ws2.est_pred)
    assert torch.equal(rw1, rw2)

    # Single-thread CPU latency benchmark (B=1, K_plan=2 deployment step)
    with torch.no_grad():
        for _ in range(15):
            loaded.action_with_world_model(obs)
        times_ms = []
        for _ in range(120):
            t0 = time.perf_counter()
            loaded.action_with_world_model(obs)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    times_ms.sort()
    p50 = times_ms[len(times_ms) // 2]
    p95 = times_ms[int(len(times_ms) * 0.95)]
    print(f'\n[FlexWM 1-thread CPU latency B=1 K_plan=2] p50={p50:.3f} ms, p95={p95:.3f} ms')
    assert p50 < 10.0  # generous CI guard; expected ~0.6-1.8 ms on desktop CPU


def test_v91_wm_gate_cold_start_and_raw_skip_grad_isolation():
    """Verify zero-init wm_gate cold-start identity, short-history raw skip, and strict WMR grad isolation."""
    torch.manual_seed(131)
    model = ProprioWorldModelActorCritic(
        frame_size=65,
        history_len=16,
        privileged_size=108,
        est_size=7,
        action_size=14,
        config=WorldModelConfig(imagine_horizon=10, plan_horizon=2, num_experts=4),
    )
    assert model.raw_skip_proj is not None
    assert model.wm_gate is not None
    assert float(model.wm_gate.detach().abs().max().item()) == 0.0

    # 1. Cold-start identity: perturbing f_wm arbitrarily MUST produce 0.0 change in actor output at wm_gate == 0
    obs = torch.randn(4, 16, 65)
    priv = torch.randn(4, 108)
    wc = model.cache_world_features(obs, include_raw_skip=True)
    wc_noisy = wc._replace(f_wm=wc.f_wm + 100.0)
    with torch.no_grad():
        ain_a = model._actor_input_from_parts(wc.ctx_enc, wc.h, wc.z, wc.est_pred, wc.f_wm, wc.raw_skip)
        ain_b = model._actor_input_from_parts(wc_noisy.ctx_enc, wc_noisy.h, wc_noisy.z, wc_noisy.est_pred, wc_noisy.f_wm, wc_noisy.raw_skip)
        assert torch.allclose(ain_a, ain_b, atol=0.0)

    # 2. Short history H < 4 left-pads cleanly without crashing
    short_skip = model._extract_raw_skip(torch.randn(4, 2, 65))
    assert short_skip.shape == (4, 4 * 65)

    # 3. Cached PPO backward gives non-zero grad to raw_skip_proj, wm_gate, actor_moe, critic, logstd
    #    and strictly None grad to every world_model_parameter & ema_* parameter!
    _, lat, _, _, det_act = model.sample_with_mean(obs, priv)
    assert det_act.shape == (4, 14) and float(det_act.detach().abs().max().item()) <= 1.0
    model.zero_grad(set_to_none=True)
    lp, ent, val, _, _, _, rw = model.evaluate_from_world_cache(obs, priv, lat.detach(), wc)
    loss = -lp.mean() - 0.01 * ent.mean() + 0.5 * val.square().mean() + 0.01 * rw.square().mean()
    loss.backward()

    wm_ids = {id(p) for p in model.world_model_parameters()}
    pol_ids = {id(p) for p in model.policy_parameters()}
    assert id(model.wm_gate) in pol_ids and id(model.wm_gate) not in wm_ids
    for p in model.raw_skip_proj.parameters():
        assert id(p) in pol_ids and id(p) not in wm_ids
        assert p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
    assert model.wm_gate.grad is not None and float(model.wm_gate.grad.abs().sum().item()) > 0.0
    for name, p in model.named_parameters():
        if name.startswith('ema_') or id(p) in wm_ids:
            assert p.grad is None, f'Unexpected grad leak into {name}'


def test_v91_cached_wm_ppo_exact_parity_and_moe_regularization():
    """Verify cache_world_features + evaluate_from_world_cache matches evaluate_full_dist (<1e-5) and MoE Z2/balance losses."""
    torch.manual_seed(141)
    model = ProprioWorldModelActorCritic(
        frame_size=65,
        history_len=16,
        privileged_size=108,
        est_size=7,
        action_size=14,
        config=WorldModelConfig(imagine_horizon=10, plan_horizon=2, num_experts=4),
    )
    obs = torch.randn(16, 16, 65)
    priv = torch.randn(16, 108)
    model.obs_norm.update(obs[:, -1, :])
    model.priv_norm.update(priv)
    _, lat, _, _ = model.sample(obs, priv)

    # Verify exact numerical parity (< 1e-5) between uncached evaluate_full_dist and cached path
    wc_full = model.cache_world_features(obs, include_raw_skip=True)
    wc_slim = model.cache_world_features(obs, include_raw_skip=False)
    with torch.no_grad():
        lp_ref, _, v_ref, loc_ref, std_ref, est_ref = model.evaluate_full_dist(obs, priv, lat)
        for wc in (wc_full, wc_slim):
            lp_c, _, v_c, loc_c, std_c, est_c, rw_c = model.evaluate_from_world_cache(obs, priv, lat, wc)
            assert float((lp_ref - lp_c).abs().max().item()) < 1e-5
            assert float((v_ref - v_c).abs().max().item()) < 1e-5
            assert float((loc_ref - loc_c).abs().max().item()) < 1e-5
            assert float((std_ref - std_c).abs().max().item()) < 1e-5
            assert float((est_ref - est_c).abs().max().item()) < 1e-5
            assert rw_c.shape == (16, 4)
            assert torch.allclose(rw_c.sum(dim=-1), torch.ones(16), atol=1e-5)

    # Verify MoE Z2 mirror invariance + load-balancing loss decreases router asymmetry cleanly
    m_obs, m_priv, _, m_lat = mirror_autonomous_batch(obs, priv, torch.zeros(16, 7), lat, include_q_err=True)
    obs_cat = torch.cat((obs, m_obs), dim=0)
    priv_cat = torch.cat((priv, m_priv), dim=0)
    lat_cat = torch.cat((lat, m_lat), dim=0)
    wc_cat = model.cache_world_features(obs_cat, include_raw_skip=False)
    opt = torch.optim.Adam(model.policy_parameters(), lr=5e-3)
    z2_first, z2_last = None, None
    for step in range(25):
        _, _, _, _, _, _, rw = model.evaluate_from_world_cache(obs_cat, priv_cat, lat_cat, wc_cat)
        rw_o, rw_m = rw[:16], rw[16:]
        p_bar = rw_o.mean(dim=0)
        bal = 4.0 * p_bar.square().sum() - 1.0
        z2_l = (rw_m - rw_o.detach()).square().mean()
        if step == 0:
            z2_first = float((rw_m - rw_o).abs().mean().item())
        z2_last = float((rw_m - rw_o).abs().mean().item())
        opt.zero_grad(set_to_none=True)
        (0.05 * z2_l + 0.02 * bal).backward()
        opt.step()
    assert z2_first is not None and z2_last is not None
    assert z2_last < 0.35 * z2_first


def test_v91_rescaled_clearance_risk_det_distill_and_failure_inclusive_loss():
    """Verify rescaled clearance_risk, valid_incl_term failure masking, deterministic action distillation, and spike weighting."""
    torch.manual_seed(151)
    # 1. Rescaled clearance_risk dynamic range (0.0 at >=6.5mm, ~0.489 at 4.3mm, 1.0 at <=2.0mm)
    r = compute_risk_targets(
        wall_mean_n=torch.tensor([0.0, 2.0, 4.0]),
        slip_m_s=torch.tensor([0.0, 0.04, 0.08]),
        clearance_m=torch.tensor([0.0065, 0.0043, 0.0020]),
    )
    assert torch.allclose(r[:, 2], torch.tensor([0.0, (0.0065 - 0.0043) / 0.0045, 1.0]), atol=1e-5)

    # 2. extract_valid_sequence_chunks: valid_incl_term includes terminal step while valid_mask excludes it
    t_len, n_envs, k_steps = 14, 2, 10
    obs_buf = torch.randn(t_len, n_envs, 16, 65)
    act_buf = torch.tanh(torch.randn(t_len, n_envs, 14))
    mu_buf = torch.tanh(torch.randn(t_len, n_envs, 14))
    est_buf = torch.randn(t_len, n_envs, 7)
    risk_buf = torch.zeros(t_len, n_envs, 3)
    next_risk_buf = torch.zeros(t_len, n_envs, 3)
    rew_buf = torch.zeros(t_len, n_envs)
    done_buf = torch.zeros(t_len, n_envs, dtype=torch.bool)
    done_buf[3, :] = True            # failure at t=3
    next_risk_buf[3, :, 2] = 1.0     # clearance_risk=1.0 spike on failure step!
    rew_buf[3, :] = -3.0

    chunks = extract_valid_sequence_chunks(
        obs_buf, act_buf, est_buf, risk_buf, rew_buf, done_buf,
        horizon=k_steps, max_chunks=100,
        next_risk_buf=next_risk_buf, det_act_buf=mu_buf,
    )
    assert chunks is not None
    assert 'valid_incl_term' in chunks and 'next_risk_targets' in chunks and 'det_actions' in chunks
    vm = chunks['valid_mask']
    vt = chunks['valid_incl_term']
    # Strictly >= valid_mask everywhere, and strictly > valid_mask on chunks encountering t=3
    assert (vt >= vm - 1e-6).all()
    assert float((vt - vm).sum().item()) > 0.0

    # mirror_world_model_chunks mirrors det_actions identically to actions
    m1 = mirror_world_model_chunks(chunks, include_q_err=True)
    m2 = mirror_world_model_chunks(m1, include_q_err=True)
    assert torch.allclose(m2['det_actions'], chunks['det_actions'], atol=1e-6)
    assert torch.equal(m1['next_risk_targets'], chunks['next_risk_targets'])
    assert torch.equal(m1['valid_incl_term'], chunks['valid_incl_term'])

    # 3. Deterministic target isolation & asymmetric spike weighting
    model = ProprioWorldModelActorCritic(frame_size=65, history_len=16, privileged_size=108).eval()
    # Under-predicting a spike (pred=0.2, tgt=0.8) MUST incur higher weighted loss than over-predicting (pred=0.8, tgt=0.2)
    l_under = model._weighted_risk_loss(torch.tensor([[0.2, 0.2, 0.2]]), torch.tensor([[0.8, 0.8, 0.8]]))
    l_over = model._weighted_risk_loss(torch.tensor([[0.8, 0.8, 0.8]]), torch.tensor([[0.2, 0.2, 0.2]]))
    assert float(l_under.item()) > 1.8 * float(l_over.item())

    # Perturbing det_actions changes latent_act_loss without changing open-loop cdp_loss/fut_est_loss
    with torch.no_grad():
        _, m_a = model.compute_world_model_losses(
            chunks['obs_seq_chunks'], chunks['actions'], chunks['est_targets'],
            risk_targets=chunks['risk_targets'], rew_targets=chunks['rew_targets'],
            valid_mask=chunks['valid_mask'], det_actions=chunks['det_actions'],
            next_risk_targets=chunks['next_risk_targets'], valid_incl_term=chunks['valid_incl_term'],
            cl_coef_scale=0.5,
        )
        _, m_b = model.compute_world_model_losses(
            chunks['obs_seq_chunks'], chunks['actions'], chunks['est_targets'],
            risk_targets=chunks['risk_targets'], rew_targets=chunks['rew_targets'],
            valid_mask=chunks['valid_mask'], det_actions=-chunks['det_actions'],
            next_risk_targets=chunks['next_risk_targets'], valid_incl_term=chunks['valid_incl_term'],
            cl_coef_scale=0.5,
        )
        assert torch.allclose(m_a['cdp_loss'], m_b['cdp_loss'], atol=1e-6)
        assert torch.allclose(m_a['fut_est_loss'], m_b['fut_est_loss'], atol=1e-6)
        assert float((m_a['latent_act_loss'] - m_b['latent_act_loss']).abs().item()) > 1e-3
        for key in ('cl_vx_mae_kend', 'risk_spike_mae', 'clearance_risk_mae'):
            assert key in m_a and torch.isfinite(m_a[key])


def test_v90_legacy_checkpoint_backward_compatibility(tmp_path: Path):
    """Verify build_autonomous_model_from_ckpt still loads v9.0 FlexWM checkpoints cleanly."""
    torch.manual_seed(161)
    v90_cfg = WorldModelConfig(
        imagine_horizon=10, plan_horizon=2, num_experts=4,
        expert_hidden=128, actor_stem_dim=0, actor_expert_dim=0,
        raw_skip_frames=0, use_wm_gate=False,
    )
    model = ProprioWorldModelActorCritic(
        frame_size=65, history_len=16, privileged_size=108, config=v90_cfg
    ).eval()
    ckpt = {
        'arch': 'flexwm',
        'schema': 'serpworm_autonomous_v9_flexwm',
        # Simulate v9.0 ckpt wm_config missing v9.1 keys
        'wm_config': {'deter_dim': 64, 'latent_dim': 24, 'imagine_horizon': 10, 'plan_horizon': 2, 'num_experts': 4, 'expert_hidden': 128},
        'model': model.state_dict(),
        'frame_size': 65,
        'history_len': 16,
        'privileged_size': 108,
        'est_size': 7,
        'action_size': 14,
    }
    loaded = build_autonomous_model_from_ckpt(ckpt, device='cpu')
    assert isinstance(loaded, ProprioWorldModelActorCritic)
    assert loaded.raw_skip_proj is None and loaded.wm_gate is None
    obs = torch.randn(2, 16, 65)
    with torch.no_grad():
        assert torch.equal(model.action(obs), loaded.action(obs))


def test_v91_cl_vx_mae_logged_during_zero_cl_warmup():
    """When cl_coef_scale == 0 (rollout 1 warmup), cl_loss stays 0 while cl_vx_mae_kend logs real no_grad MAE."""
    torch.manual_seed(171)
    model = ProprioWorldModelActorCritic(
        frame_size=51,
        history_len=16,
        privileged_size=108,
        est_size=7,
        action_size=14,
        config=WorldModelConfig(imagine_horizon=10, plan_horizon=2, num_experts=4),
    )
    obs = torch.randn(8, 11, 16, 51)
    act = torch.tanh(torch.randn(8, 10, 14))
    est = torch.randn(8, 11, 7)
    valid = torch.ones(8, 10)
    loss, metrics = model.compute_world_model_losses(
        obs, act, est, valid_mask=valid, cl_coef_scale=0.0,
    )
    assert torch.isfinite(loss)
    assert float(metrics['cl_loss'].item()) == 0.0
    assert torch.isfinite(metrics['cl_vx_mae_kend'])
    assert float(metrics['cl_vx_mae_kend'].item()) > 0.01
