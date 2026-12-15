"""Verification suite for Track 3 GPU Differentiable Physics:
  1. NVRTC Forward-Tape Parity vs `RomHyperCore`, batched independence & chained-step equivalence
  2. Central finite-difference verification of action, state, and all 6 physics parameter gradients
     (`wheel_mu`, `stiffness_scale`, `clutch_drag_nm`, `mass_scale`, `yaw_kp`, `yaw_kd`)
  3. End-to-end GPU-batched multi-start online SysID recovery + confidence bounds + ms latency
  4. End-to-end SHAC analytic-gradient locomotion training on RTX 5060 (zero NaNs, sharp speed climb).
"""
from __future__ import annotations

import math
import pytest
import torch
import torch.nn as nn

from serpworm.config import HardwareConfig
from serpworm.deploy.gpu_sysid import GpuSysIdConfig, GpuSysIdOptimizer, ObservedTrajectory
from serpworm.physics.rom_diff_gpu import (
    DIFF_PARAM_NAMES,
    DiffRomHyperGpu,
    DiffRomState,
    is_diff_rom_available,
)
from serpworm.physics.rom_hyper import RomHyperCore
from serpworm.rl.shac_trainer import ShacConfig, ShacTrainer

pytestmark = pytest.mark.skipif(
    not is_diff_rom_available(),
    reason='CUDA GPU + NVRTC required for DiffRomHyperGpu tests',
)


def _v9_hw() -> HardwareConfig:
    hw = HardwareConfig.v9_needle_clutch(tendon_pairing='independent_10d', terrain='hard')
    hw.strip_node_contact = False
    return hw


def _cosine_and_rel(g_an: torch.Tensor, g_fd: torch.Tensor) -> tuple[float, float]:
    a = g_an.detach().reshape(-1).double()
    b = g_fd.detach().reshape(-1).double()
    cos = float(torch.nn.functional.cosine_similarity(a[None], b[None]).item())
    rel = float((a - b).norm() / max(float(b.norm()), float(a.norm()), 1e-12))
    return cos, rel


def test_forward_parity_vs_rom_hyper():
    """DiffRomHyperGpu forward tape must match RomHyperCore (tangent_interval=1) to FP32 precision."""
    hw = _v9_hw()
    sim = DiffRomHyperGpu(batch=2, dt=0.001, device='cuda', hardware=hw)
    ref = RomHyperCore(5, 2, dt=0.001, device='cuda', hardware=hw, rom=sim.rom, tangent_interval=1)

    state0 = sim.initial_state(settle_steps=0)
    T = 40
    sv_cmd = torch.full((2, T, 10), hw.servo_neutral_rad + 0.15, device='cuda', dtype=torch.float32)
    yw_cmd = torch.tensor([0.12, -0.09, 0.10, -0.08], device='cuda', dtype=torch.float32)[None, None].expand(2, T, 4).contiguous()

    with torch.no_grad():
        x_tr, v_tr, sv_tr, st_end = sim.rollout_diff(state0, sv_cmd, yw_cmd, substeps_per_step=1)
        ref.target.copy_(sv_cmd[:, 0])
        ref.yaw.copy_(yw_cmd[:, 0])
        ref.advance_steps(T, flat_no_pipe=True)

    assert int(sim.last_failed.sum()) == 0
    assert x_tr.shape == (2, T, 10, 7) and v_tr.shape == (2, T, 10, 6) and sv_tr.shape == (2, T, 10)
    assert float((st_end.x - ref.x).abs().max()) < 1e-5
    assert float((st_end.v - ref.v).abs().max()) < 5e-4
    assert float((st_end.servo - ref.servo).abs().max()) < 1e-5


def test_batched_independence_chained_steps_and_validation():
    """Batched parallel envs must have zero cross-env leakage, match chained step_diff, and validate shapes."""
    hw = _v9_hw()
    B = 4
    sim_b = DiffRomHyperGpu(batch=B, dt=0.001, device='cuda', hardware=hw)
    sim_1 = DiffRomHyperGpu(batch=1, dt=0.001, device='cuda', hardware=hw, rom=sim_b.rom)

    st_base = sim_1.initial_state(settle_steps=250)
    st_b = st_base.expand_batch(B)

    gen = torch.Generator(device='cuda').manual_seed(17)
    sv_des = hw.servo_neutral_rad + 0.15 * torch.randn((B, 3, 10), device='cuda', generator=gen)
    yw_des = 0.25 * torch.randn((B, 3, 4), device='cuda', generator=gen)
    dp_b = sim_b.default_diff_params()
    dp_b[:, 0] = torch.tensor([0.28, 0.42, 0.55, 0.35], device='cuda')
    dp_b[:, 1] = torch.tensor([0.85, 1.00, 1.15, 1.30], device='cuda')
    dp_b[:, 3] = torch.tensor([0.90, 1.00, 1.10, 1.20], device='cuda')

    # 1. Batched rollout vs single-env rollout
    dp_b_req = dp_b.clone().requires_grad_(True)
    yw_b_req = yw_des.clone().requires_grad_(True)
    xb, vb, svb, _ = sim_b.rollout_diff(st_b, sv_des, yw_b_req, dp_b_req, substeps_per_step=4)
    (xb.square().sum() + vb.square().sum()).backward()

    for idx in range(B):
        dp_i = dp_b[idx : idx + 1].clone().requires_grad_(True)
        yw_i = yw_des[idx : idx + 1].clone().requires_grad_(True)
        xi, vi, _, _ = sim_1.rollout_diff(st_base, sv_des[idx : idx + 1], yw_i, dp_i, substeps_per_step=4)
        (xi.square().sum() + vi.square().sum()).backward()
        assert float((xb[idx].detach() - xi[0].detach()).abs().max()) < 1e-6
        assert float((vb[idx].detach() - vi[0].detach()).abs().max()) < 1e-5
        assert torch.allclose(dp_b_req.grad[idx], dp_i.grad[0], rtol=1e-5, atol=1e-4)
        assert torch.allclose(yw_b_req.grad[idx], yw_i.grad[0], rtol=1e-5, atol=1e-4)

    # 2. Chained step_diff(sub=2) x 3 vs single rollout_diff(T=3, sub=2)
    dp_c = dp_b[0:1].clone().requires_grad_(True)
    yw_c = yw_des[0:1].clone().requires_grad_(True)
    cur = st_base.clone()
    loss_chain = torch.tensor(0.0, device='cuda')
    for t in range(3):
        cur = sim_1.step_diff(cur, sv_des[0:1, t], yw_c[:, t], dp_c, substeps=2)
        loss_chain = loss_chain + cur.x.square().sum() + cur.v.square().sum()
    loss_chain.backward()

    dp_r = dp_b[0:1].clone().requires_grad_(True)
    yw_r = yw_des[0:1].clone().requires_grad_(True)
    xr, vr, _, _ = sim_1.rollout_diff(st_base, sv_des[0:1], yw_r, dp_r, substeps_per_step=2)
    (xr.square().sum() + vr.square().sum()).backward()
    assert torch.allclose(dp_c.grad, dp_r.grad, rtol=1e-5, atol=1e-4)
    assert torch.allclose(yw_c.grad, yw_r.grad, rtol=1e-5, atol=1e-4)

    # 3. Runtime validation checks & monotonic constant-memory upload UID
    assert sim_1._const_uid > sim_b._const_uid
    with pytest.raises(ValueError):
        sim_1.rollout_diff(st_base, torch.zeros((1, 2, 9), device='cuda'), yw_des[0:1, :2])
    with pytest.raises(ValueError):
        sim_1.rollout_diff(st_base, sv_des[0:1, :2].double(), yw_des[0:1, :2])


def test_finite_diff_action_state_and_policy_gradients():
    """Analytical adjoint gradients for actions, initial state, and neural policy must match central FD (cos > 0.999)."""
    hw = _v9_hw()
    hw.servo_deadband_rad = 0.0
    sim = DiffRomHyperGpu(batch=1, dt=0.001, device='cuda', hardware=hw, ground_contact=True)
    st = sim.initial_state(settle_steps=350)
    with torch.no_grad():
        sv_w = torch.full((1, 1, 10), hw.servo_neutral_rad + 0.25, device='cuda')
        yw_w = torch.tensor([[[0.22, -0.18, 0.20, -0.15]]], device='cuda')
        _, _, _, st = sim.rollout_diff(st, sv_w, yw_w, substeps_per_step=40)
    st = st.detach()

    sv_des = (st.servo + 0.003)[:, None, :].clone()
    yw_des = torch.tensor([[[0.25, -0.20, 0.18, -0.22]]], device='cuda')
    dp = sim.default_diff_params()
    dp[:, 0] = 0.25

    with torch.no_grad():
        _, vt0, _, sf0 = sim.rollout_diff(st, sv_des, yw_des, dp, substeps_per_step=1)

    w_v = torch.linspace(0.5, 2.0, 60, device='cuda').view(1, 1, 10, 6)
    w_m = torch.linspace(0.5, 2.0, 60, device='cuda').view(1, 20, 3)

    def eval_loss(x0_, v0_, sv0_, sp0_, mem0_, svd_, ywd_):
        s_ = DiffRomState(x0_, v0_, sv0_, st.tension, sp0_, mem0_, st.rplay, st.sink)
        _, vt, svt, sf = sim.rollout_diff(s_, svd_, ywd_, dp, substeps_per_step=1)
        return ((vt - vt0) * w_v).sum() + 10.0 * ((sf.mem - sf0.mem) * w_m).sum() + 2.0 * svt.sum()

    x0g = st.x.clone().requires_grad_(True)
    v0g = st.v.clone().requires_grad_(True)
    sv0g = st.servo.clone().requires_grad_(True)
    sp0g = st.spin.clone().requires_grad_(True)
    mem0g = st.mem.clone().requires_grad_(True)
    svdg = sv_des.clone().requires_grad_(True)
    ywdg = yw_des.clone().requires_grad_(True)
    eval_loss(x0g, v0g, sv0g, sp0g, mem0g, svdg, ywdg).backward()

    base_args = [st.x, st.v, st.servo, st.spin, st.mem, sv_des, yw_des]
    checks = [
        ('servo_des', svdg.grad, 5, 5e-4, 0.9999, 5e-3),
        ('yaw_des', ywdg.grad, 6, 1e-3, 0.9999, 5e-3),
        ('x0', x0g.grad, 0, 1e-5, 0.9999, 5e-3),
        ('v0', v0g.grad, 1, 1e-4, 0.9999, 5e-3),
        ('servo0', sv0g.grad, 2, 5e-4, 0.9999, 5e-3),
        ('mem0', mem0g.grad, 4, 1e-6, 0.9999, 5e-3),
    ]
    for name, g_an, slot, eps, cos_min, rel_max in checks:
        ga = g_an.detach().reshape(-1)
        gf = torch.zeros_like(ga)
        for k in range(ga.numel()):
            with torch.no_grad():
                tp = base_args[slot].clone(); tp.reshape(-1)[k] += eps
                tm = base_args[slot].clone(); tm.reshape(-1)[k] -= eps
                ap = list(base_args); ap[slot] = tp
                am = list(base_args); am[slot] = tm
                gf[k] = (eval_loss(*ap).item() - eval_loss(*am).item()) / (2.0 * eps)
        cos, rel = _cosine_and_rel(ga, gf)
        print(f'  [FD] {name:10s}: cos={cos:.6f}, rel_err={rel:.3e}')
        assert cos > cos_min, f'{name} cosine similarity {cos:.6f} < {cos_min}'
        assert rel < rel_max, f'{name} relative error {rel:.3e} >= {rel_max}'

    # Also verify PyTorch autograd flows cleanly into neural network policy weights across multi-step rollout
    torch.manual_seed(0)
    policy = nn.Sequential(nn.Linear(10, 32), nn.ELU(), nn.Linear(32, 14)).to('cuda')
    cur = st.clone()
    for _ in range(4):
        out = policy(cur.servo)
        sv_c = (cur.servo + 0.04 * torch.tanh(out[:, :10])).clamp(0.1, 3.0)
        yw_c = 0.3 * torch.tanh(out[:, 10:])
        cur = sim.step_diff(cur, sv_c, yw_c, dp, substeps=5)
    loss_nn = -cur.x[:, :, 0].mean()
    loss_nn.backward()
    tot_gnorm = sum(float(p.grad.norm().item()) for p in policy.parameters() if p.grad is not None)
    assert math.isfinite(tot_gnorm) and tot_gnorm > 1e-5


def test_finite_diff_physics_parameter_gradients():
    """All 6 differentiable physics parameters must match central FD (cos > 0.999) on flat & uneven ground."""
    hw = _v9_hw()
    hw.servo_deadband_rad = 0.0
    hw.yaw_static_friction_nm = 0.0

    # 1. Ground-contact ARPC (all 6 parameters: wheel_mu, stiffness_scale, clutch_drag_nm, mass_scale, yaw_kp, yaw_kd)
    sim = DiffRomHyperGpu(batch=1, dt=0.001, device='cuda', hardware=hw, ground_contact=True)
    st = sim.initial_state(settle_steps=350)
    with torch.no_grad():
        sv_w = torch.full((1, 1, 10), hw.servo_neutral_rad + 0.25, device='cuda')
        yw_w = torch.tensor([[[0.22, -0.18, 0.20, -0.15]]], device='cuda')
        _, _, _, st = sim.rollout_diff(st, sv_w, yw_w, substeps_per_step=40)
    st = st.detach()

    sv_des = (st.servo + 0.003)[:, None, :].clone()
    yw_des = torch.tensor([[[0.25, -0.20, 0.18, -0.22]]], device='cuda')
    dp = sim.default_diff_params()
    dp[:, 0] = 0.25  # active friction ellipse sliding so wheel_mu has strong live sensitivity

    with torch.no_grad():
        _, vt0, _, _ = sim.rollout_diff(st, sv_des, yw_des, dp, substeps_per_step=1)
    w_v = torch.linspace(0.5, 2.0, 60, device='cuda').view(1, 1, 10, 6)

    dpg = dp.clone().requires_grad_(True)
    _, vt, _, _ = sim.rollout_diff(st, sv_des, yw_des, dpg, substeps_per_step=1)
    ((vt - vt0) * w_v).sum().backward()

    eps_list = [1e-3, 1e-3, 1e-4, 1e-3, 1e-2, 1e-3]
    g_fd = torch.zeros(6, device='cuda', dtype=torch.float32)
    for i, name in enumerate(DIFF_PARAM_NAMES):
        e = eps_list[i]
        with torch.no_grad():
            dpp = dp.clone(); dpp[0, i] += e
            dpm = dp.clone(); dpm[0, i] -= e
            _, vp, _, _ = sim.rollout_diff(st, sv_des, yw_des, dpp, substeps_per_step=1)
            _, vm, _, _ = sim.rollout_diff(st, sv_des, yw_des, dpm, substeps_per_step=1)
            g_fd[i] = ((vp - vm) * w_v).sum() / (2.0 * e)
        an = float(dpg.grad[0, i].item())
        fd = float(g_fd[i].item())
        rel = abs(an - fd) / max(abs(fd), abs(an), 1e-6)
        print(f'  [Param FD ground] {name:16s}: an={an:12.5f}, fd={fd:12.5f}, rel={rel:.3e}')
        assert abs(fd) > 1e-2, f'Expected non-trivial sensitivity for {name}, got {fd}'
        assert rel < 1e-2, f'{name} rel_err {rel:.3e} >= 1e-2'

    cos_6, rel_6 = _cosine_and_rel(dpg.grad[0], g_fd)
    print(f'  [Param FD 6D vec] cos={cos_6:.6f}, rel={rel_6:.3e}')
    assert cos_6 > 0.9999 and rel_6 < 5e-3

    # 2. Multi-substep (10 substeps) exact propagation check (stiffness_scale, mass_scale, yaw_kp, yaw_kd)
    sim_air = DiffRomHyperGpu(batch=1, dt=0.001, device='cuda', hardware=hw, ground_contact=False, rom=sim.rom)
    st_a = sim_air.initial_state(settle_steps=0)
    torch.manual_seed(0)
    st_a.v = 0.05 * torch.randn_like(st_a.v)
    st_a.servo.fill_(1.2)
    sv_a = (st_a.servo + 0.003)[:, None, :].clone()
    dp_a = sim_air.default_diff_params().requires_grad_(True)
    _, vt_a, _, _ = sim_air.rollout_diff(st_a, sv_a, yw_des, dp_a, substeps_per_step=10)
    (vt_a * w_v).sum().backward()

    multi_eps = {1: 5e-3, 3: 2e-3, 4: 1e-2, 5: 2e-3}
    an_m, fd_m = [], []
    for i, e in multi_eps.items():
        with torch.no_grad():
            dpp = dp_a.detach().clone(); dpp[0, i] += e
            dpm = dp_a.detach().clone(); dpm[0, i] -= e
            _, vp, _, _ = sim_air.rollout_diff(st_a, sv_a, yw_des, dpp, substeps_per_step=10)
            _, vm, _, _ = sim_air.rollout_diff(st_a, sv_a, yw_des, dpm, substeps_per_step=10)
            fd = ((vp - vm) * w_v).sum().item() / (2.0 * e)
        an = float(dp_a.grad[0, i].item())
        an_m.append(an)
        fd_m.append(fd)
        rel = abs(an - fd) / max(abs(fd), abs(an), 1e-6)
        print(f'  [Param FD 10-sub] {DIFF_PARAM_NAMES[i]:16s}: an={an:12.5f}, fd={fd:12.5f}, rel={rel:.3e}')
        assert rel < 1.5e-2, f'10-substep {DIFF_PARAM_NAMES[i]} rel_err {rel:.3e} >= 1.5e-2'
    cos_m, rel_m = _cosine_and_rel(torch.tensor(an_m), torch.tensor(fd_m))
    print(f'  [Param FD 10-sub 4D] cos={cos_m:.6f}, rel={rel_m:.3e}')
    assert cos_m > 0.9999 and rel_m < 1e-2

    # 3. Non-flat wavy sloped ground check (exercises heightfield 2nd-derivative VJP)
    sim.ground_geom[0] = torch.tensor([0.02, -0.015, 0.0015, 8.0, 7.0], device='cuda')
    sim.mark_params_dirty()
    dpg_w = dp.clone().requires_grad_(True)
    _, vt_w, _, _ = sim.rollout_diff(st, sv_des, yw_des, dpg_w, substeps_per_step=1)
    (vt_w * w_v).sum().backward()
    g_fd_w = torch.zeros(6, device='cuda')
    for i in range(6):
        e = eps_list[i]
        with torch.no_grad():
            dpp = dp.clone(); dpp[0, i] += e
            dpm = dp.clone(); dpm[0, i] -= e
            _, vp, _, _ = sim.rollout_diff(st, sv_des, yw_des, dpp, substeps_per_step=1)
            _, vm, _, _ = sim.rollout_diff(st, sv_des, yw_des, dpm, substeps_per_step=1)
            g_fd_w[i] = ((vp - vm) * w_v).sum() / (2.0 * e)
    cos_w, rel_w = _cosine_and_rel(dpg_w.grad[0], g_fd_w)
    print(f'  [Param FD wavy  ] cos={cos_w:.6f}, rel={rel_w:.3e}')
    assert cos_w > 0.999 and rel_w < 2e-2


def test_gpu_sysid_parameter_recovery_and_latency():
    """GpuSysIdOptimizer must recover hidden perturbed (wheel_mu, stiffness_scale, clutch_drag_nm, mass_scale) fast."""
    hw = _v9_hw()
    true_params = {
        'wheel_mu': 0.36,
        'stiffness_scale': 1.26,
        'clutch_drag_nm': 0.0042,
        'mass_scale': 0.84,
    }
    sim_gt = DiffRomHyperGpu(batch=1, dt=0.001, device='cuda', hardware=hw)
    dp_gt = sim_gt.pack_diff_params(**true_params)
    st_gt = sim_gt.initial_state(settle_steps=700, diff_params=dp_gt)

    with torch.no_grad():
        T_r = 40
        t_r = torch.arange(T_r, device='cuda', dtype=torch.float32) * 0.002
        sv_r = torch.stack(
            [hw.servo_neutral_rad + 0.65 * torch.sin(2.0 * math.pi * 2.0 * t_r - 0.9 * (i // 2)) for i in range(10)],
            dim=-1,
        )[None]
        yw_r = torch.stack(
            [0.40 * torch.sin(2.0 * math.pi * 2.5 * t_r - 1.0 * j) for j in range(4)],
            dim=-1,
        )[None]
        _, _, _, st0 = sim_gt.rollout_diff(st_gt, sv_r, yw_r, dp_gt, substeps_per_step=2)
        st0 = st0.detach()

        T, sub = 15, 2  # 30 ms Vicon window (15 frames @ 500 Hz)
        t_g = (torch.arange(T, device='cuda', dtype=torch.float32) + T_r) * 0.002
        sv_des = torch.stack(
            [hw.servo_neutral_rad + 0.65 * torch.sin(2.0 * math.pi * 2.0 * t_g - 0.9 * (i // 2)) for i in range(10)],
            dim=-1,
        )
        yw_des = torch.stack(
            [0.40 * torch.sin(2.0 * math.pi * 2.5 * t_g - 1.0 * j) for j in range(4)],
            dim=-1,
        )
        xt_gt, _, svt_gt, _ = sim_gt.rollout_diff(st0, sv_des[None], yw_des[None], dp_gt, substeps_per_step=sub)

    obs = ObservedTrajectory(
        x0=st0.x[0],
        v0=st0.v[0],
        servo0=st0.servo[0],
        servo_des=sv_des,
        yaw_des=yw_des,
        obs_pos=xt_gt[0, :, :, :3],
        obs_quat=xt_gt[0, :, :, 3:],
        obs_servo=svt_gt[0],
        tension0=st0.tension[0],
        spin0=st0.spin[0],
        mem0=st0.mem[0],
        rplay0=st0.rplay[0],
        sink0=st0.sink[0],
        substeps_per_step=sub,
    )

    cfg = GpuSysIdConfig(n_hypotheses=32, optimizer='hybrid', max_iters=32, adam_lr=0.28)
    sysid = GpuSysIdOptimizer(cfg, hardware=hw)
    # Warmup GPU allocator / kernel before measuring wall-clock latency
    _ = sysid.identify(obs)
    res = sysid.identify(obs)

    print(
        f'\n  [GPU SysID] B={res.n_hypotheses}, iters={res.iterations}, '
        f'elapsed={res.elapsed_ms:.1f} ms, pos_rmse={res.pos_rmse_mm:.4f} mm, '
        f'rot_rmse={res.rot_rmse_deg:.4f} deg, sv_rmse={res.servo_rmse_deg:.4f} deg'
    )
    for k, tv in true_params.items():
        rv = res.best_params[k]
        err_pct = abs(rv - tv) / tv * 100.0
        lo95, hi95 = res.confidence_95[k]
        print(f'    {k:16s}: true={tv:.5f}, rec={rv:.5f}, err={err_pct:5.2f}%, 95%CI=[{lo95:.5f}, {hi95:.5f}]')
        assert math.isfinite(rv) and math.isfinite(res.param_std[k])
        assert lo95 <= rv <= hi95

    assert res.final_loss < res.initial_loss * 0.02
    assert res.pos_rmse_mm < 0.05
    assert abs(res.best_params['wheel_mu'] - true_params['wheel_mu']) / true_params['wheel_mu'] < 0.05
    assert abs(res.best_params['stiffness_scale'] - true_params['stiffness_scale']) / true_params['stiffness_scale'] < 0.03
    assert abs(res.best_params['clutch_drag_nm'] - true_params['clutch_drag_nm']) / true_params['clutch_drag_nm'] < 0.10
    assert abs(res.best_params['mass_scale'] - true_params['mass_scale']) / true_params['mass_scale'] < 0.03
    assert res.elapsed_ms < 5000.0

    # Also test noisy Vicon measurements (0.05 mm position jitter) with pure Adam optimizer
    gen = torch.Generator(device='cuda').manual_seed(99)
    obs_noisy = ObservedTrajectory(
        x0=obs.x0, v0=obs.v0, servo0=obs.servo0,
        servo_des=obs.servo_des, yaw_des=obs.yaw_des,
        obs_pos=obs.obs_pos + 5e-5 * torch.randn(obs.obs_pos.shape, device='cuda', generator=gen),
        obs_quat=obs.obs_quat, obs_servo=obs.obs_servo,
        tension0=obs.tension0, spin0=obs.spin0, mem0=obs.mem0,
        rplay0=obs.rplay0, sink0=obs.sink0, substeps_per_step=sub,
    )
    sysid_adam = GpuSysIdOptimizer(
        GpuSysIdConfig(n_hypotheses=32, optimizer='adam', max_iters=24, adam_lr=0.25),
        hardware=hw,
        sim=sysid.sim,
    )
    res_n = sysid_adam.identify(obs_noisy)
    assert res_n.pos_rmse_mm < 0.15
    assert abs(res_n.best_params['stiffness_scale'] - true_params['stiffness_scale']) / true_params['stiffness_scale'] < 0.05
    assert abs(res_n.best_params['mass_scale'] - true_params['mass_scale']) / true_params['mass_scale'] < 0.05


def test_shac_locomotion_smoke_rtx5060():
    """SHAC must train a neural crawling policy sharply upward on RTX 5060 via analytic physics gradients (0 NaNs)."""
    hw = _v9_hw()
    cfg = ShacConfig(
        batch_size=32,
        horizon=8,
        substeps_per_step=20,
        iterations=12,
        settle_steps=800,
        seed=42,
    )
    trainer = ShacTrainer(cfg, hardware=hw)
    res = trainer.train()

    print(
        f'\n  [SHAC RTX5060] train speed {res.initial_speed_mm_s:.2f} -> {res.final_speed_mm_s:.2f} mm/s '
        f'(best={res.best_speed_mm_s:.2f}), eval {res.initial_eval_speed_mm_s:.2f} -> {res.eval_speed_mm_s:.2f} mm/s, '
        f'rew {res.initial_reward:.3f} -> {res.final_reward:.3f} in {res.elapsed_s:.2f}s'
    )

    assert len(res.history) == cfg.iterations
    for m in res.history:
        assert math.isfinite(m.mean_speed_mm_s)
        assert math.isfinite(m.mean_reward)
        assert math.isfinite(m.actor_loss)
        assert math.isfinite(m.critic_loss)
        assert math.isfinite(m.actor_grad_norm)
    for p in trainer.actor.parameters():
        assert bool(torch.isfinite(p).all())
    for p in trainer.critic.parameters():
        assert bool(torch.isfinite(p).all())

    # Sharp, verified forward locomotion climb via direct GPU analytic physics gradients
    assert res.initial_eval_speed_mm_s < 10.0
    assert res.eval_speed_mm_s > 60.0
    assert res.best_speed_mm_s > res.initial_speed_mm_s * 2.5
    assert res.final_reward > res.initial_reward + 1.0
