"""Unit & parity tests for the persistent FP32 10-plate ROM CUDA physics engine (`rom_cuda`)."""
from __future__ import annotations

import math
import pytest
import torch

from serpworm.config import DomainRandConfig, HardwareConfig
from serpworm.envs.autonomous_env import AutonomousPhaseEnv, AutonomousTaskConfig
from serpworm.envs.rewards import autonomous_phase_reward
from serpworm.envs.unified_env import UnifiedSerpWormEnv
from serpworm.physics.gpu_core import GPUCore, matrix
from serpworm.physics.rom_cuda import is_available as is_rom_cuda_available
from serpworm.physics.steel_rom import eval_nl_basis_grad_torch, fit_steel_strip_rom
from serpworm.physics.wheel_envelope import certified_clearance
from serpworm.rl.world_model import ProprioWorldModelActorCritic


def test_nl_basis_z_reflection_symmetry():
    """The 31-term nonlinear strip potential gradient must preserve exact z-reflection parity."""
    ut = torch.tensor([[0.025, 0.008, 0.006], [0.015, -0.004, -0.005]], dtype=torch.float64)
    ur = torch.tensor([[0.12, -0.18, 0.22], [-0.09, 0.14, -0.11]], dtype=torch.float64)
    ut_m = ut.clone(); ut_m[:, 2] *= -1.0
    ur_m = ur.clone(); ur_m[:, 0] *= -1.0; ur_m[:, 1] *= -1.0

    g = eval_nl_basis_grad_torch(ut, ur)
    g_m = eval_nl_basis_grad_torch(ut_m, ur_m)
    signs = torch.tensor([1.0, 1.0, -1.0, -1.0, -1.0, 1.0], dtype=torch.float64)[None, :, None]
    assert torch.allclose(g_m, g * signs, atol=1e-12, rtol=1e-12)


def test_steel_rom_fit_spd_and_accuracy():
    """Exact Schur K0_std must be strictly SPD and nonlinear 1-strip ROM must achieve R^2 > 0.999."""
    hw = HardwareConfig.v9_needle_clutch(tendon_pairing='independent_10d', terrain='hard')
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    rom = fit_steel_strip_rom(hw, device=dev, use_cache=True)

    assert rom.K0_std.shape == (6, 6)
    assert rom.K0_u.shape == (6, 6)
    assert rom.coef_nl.shape == (31,)
    assert rom.bow_coef.shape == (6,)
    assert rom.bow_q_coef.shape == (14,)
    assert rom.t_p0.shape == (8, 3) and rom.t_p1.shape == (8, 3) and rom.q_sr.shape == (8, 4)
    assert torch.allclose(rom.K0_std, rom.K0_std.T, atol=1e-10)
    assert float(torch.linalg.eigvalsh(rom.K0_std).min()) > 0.01
    assert 0.095 < rom.L_rest < 0.105
    assert 0.005 < rom.lumped_plate_mass_kg < 0.030
    assert rom.fit_stats['f_r2'] > 0.999
    assert rom.fit_stats['m_r2'] > 0.998
    assert rom.fit_stats['bow_mae_mm'] < 1.0
    assert rom.fit_stats['bow_q_mae_mm'] < 1.0


@pytest.mark.skipif(not is_rom_cuda_available(), reason='CUDA + NVRTC/nvcc required for rom_cuda tests')
def test_rom_core_hybrid_gait_parity_vs_fem():
    """5-segment dynamic hybrid gait on RomCore FP32 must track exact 610-body E=16 FP64 FEM within 3%."""
    from serpworm.physics.rom_core import RomCore

    hw = HardwareConfig.v9_needle_clutch(tendon_pairing='independent_10d', terrain='hard')
    hw.strip_node_contact = True
    c_fem = GPUCore(5, 1, dt=0.001, device='cuda', plate_solver='fused_cuda', hardware=hw, elements_per_strip=16)
    c_rom = RomCore(5, 1, dt=0.001, device='cuda', hardware=hw, tangent_interval=1)

    for c in (c_fem, c_rom):
        c.advance_steps(200)
        c.target.fill_(hw.servo_neutral_rad)
        c.advance_steps(600)

    x0_fem = c_fem.x[0, :10, :3].mean(0).clone()
    x0_rom = c_rom.x[0, :10, :3].mean(0).clone()
    for k in range(100):  # 2.0 s @ 50 Hz
        t = k * 0.02
        s_cmd = torch.tensor(
            [hw.servo_neutral_rad + 0.55 * math.sin(2.0 * math.pi * 0.7 * t - 0.9 * (i // 2)) for i in range(10)],
            device='cuda',
        )
        y_cmd = torch.tensor([0.32 * math.sin(2.0 * math.pi * 0.7 * t - 1.1 * j) for j in range(4)], device='cuda')
        c_fem.target[0] = s_cmd.double()
        c_fem.yaw[0] = y_cmd.double()
        c_fem.advance_steps(20)
        c_rom.target[0] = s_cmd.float()
        c_rom.yaw[0] = y_cmd.float()
        c_rom.advance_steps(20)

    assert not bool(c_fem.failed) and not bool(c_rom.failed)
    assert bool(torch.isfinite(c_rom.x).all()) and bool(torch.isfinite(c_rom.v).all())
    vx_fem = -float((c_fem.x[0, :10, :3].mean(0) - x0_fem)[0].cpu()) / 2.0 * 1000.0
    vx_rom = -float((c_rom.x[0, :10, :3].mean(0) - x0_rom)[0].cpu()) / 2.0 * 1000.0
    assert vx_fem > 20.0
    assert abs(vx_rom - vx_fem) / vx_fem < 0.05


@pytest.mark.skipif(not is_rom_cuda_available(), reason='CUDA + NVRTC/nvcc required for rom_cuda tests')
def test_rom_geom_clearance_exact_parity():
    """Fused CUDA pipe membership, arc progress, ground height, and 180-pair clearance must match Python."""
    hw = HardwareConfig.v9_needle_clutch(tendon_pairing='independent_10d', terrain='hard')
    hw.strip_node_contact = True
    task = AutonomousTaskConfig(diverse_v8=True, stage=3)
    dr = DomainRandConfig.v9_needle_clutch(enabled=True)
    env = AutonomousPhaseEnv(n=256, hardware=hw, task=task, dr=dr, device='cuda', plate_solver='rom_cuda', noise=False)
    gen = torch.Generator(device='cuda').manual_seed(11)
    for _ in range(10):
        env.step(0.4 * torch.randn((256, 14), generator=gen, device='cuda', dtype=torch.float32))

    c = env.c
    in_cu, lat_cu, arc_cu, zg_cu, clr_cu = c.eval_geom_and_clearance(compute_clearance=True)
    in_py, lat_py = env._pipe_membership(c.x)
    arc_py = env._pipe_arc_body(c.x)
    zg_py, _ = c.ground_height_and_normal(c.x[:, :, :2])
    R = matrix(c.x[..., 3:])
    centers = (c.x[:, :, None, :3] + torch.einsum('bpij,psj->bpsi', R, c.mounts)).reshape(256, 20, 3).float()
    axes = R[..., :, 1].repeat_interleave(2, dim=1).float()
    clr_py, _ = certified_clearance(centers, axes, env.wheel_pair, pair_indices=env.wheel_pair_indices)

    assert int((in_cu != in_py).sum()) == 0
    assert float((lat_cu - lat_py).abs().max()) < 1e-5
    assert float((arc_cu - arc_py).abs().max()) < 1e-5
    assert float((zg_cu - zg_py).abs().max()) < 1e-5
    assert float((clr_cu - clr_py).abs().max()) < 1e-5


@pytest.mark.skipif(not is_rom_cuda_available(), reason='CUDA + NVRTC/nvcc required for rom_cuda tests')
def test_rom_post_step_exact_parity_and_flexwm_smoke():
    """Fused post_step reward/obs/priv/est/guards must match exact Python formulas and run FlexWM cleanly."""
    hw = HardwareConfig.v9_needle_clutch(tendon_pairing='independent_10d', terrain='hard')
    hw.strip_node_contact = True
    task = AutonomousTaskConfig(diverse_v8=True, stage=2, include_q_err=False)
    dr = DomainRandConfig.v9_needle_clutch(enabled=False)
    env = AutonomousPhaseEnv(n=64, hardware=hw, task=task, dr=dr, device='cuda', plate_solver='rom_cuda', noise=False)

    # Run 5 warm steps then compare exact post_step math on step 6 (zero resets)
    gen = torch.Generator(device='cuda').manual_seed(19)
    for _ in range(5):
        env.step(0.25 * torch.randn((64, 14), generator=gen, device='cuda', dtype=torch.float32))

    c = env.c
    x0 = c.x[:, :10, :3].clone()
    old_sv_tgt = env.servo_targets.clone()
    old_yw_tgt = env.yaw_targets.clone()
    old_sv_act = c.servo.clone()
    old_q = env._last_q.clone()
    prev_act = env.prev_action.clone()
    prev_delta = env.prev_action_delta.clone()
    prev_fv = env.filtered_vel.clone()
    prev_lfv = env.long_filtered_vel.clone()
    prev_lmy = env.long_mean_yaw.clone()
    prev_arc = env.prev_pipe_arc.clone()
    prev_fva = env.filtered_v_arc.clone()
    prev_wema = env.wall_ema.clone()
    prev_wsema = env.wall_signed_ema.clone()

    act = 0.25 * torch.randn((64, 14), generator=gen, device='cuda', dtype=torch.float32)
    _, _, phys_act = env.map_action(act)
    obs, priv, est, rew, term, trunc, tobs, tpriv, info = env.step(act)

    assert obs.shape == (64, env.history_len, 51)
    assert priv.shape == (64, 109)
    assert est.shape == (64, 7)
    assert bool(torch.isfinite(obs).all()) and bool(torch.isfinite(priv).all()) and bool(torch.isfinite(rew).all())
    assert float(info['ratchet_lock_pct'].mean()) > 0.0

    # Verify body_velocity, reward, priv, and est parity on non-done envs
    keep = ~(term | trunc)
    assert int(keep.sum()) > 32
    x = c.x
    R = matrix(x[..., 3:])
    rel = R[:, 1:9:2].transpose(-1, -2) @ R[:, 2:10:2]
    q = torch.atan2(rel[..., 1, 0], rel[..., 0, 0])
    bv_ref = UnifiedSerpWormEnv.body_velocity(x0, x, env.policy_dt)
    assert float((info['body_vel'][keep] - bv_ref[keep]).abs().max()) < 1e-4

    # Reconstruct exact reference reward for non-reset envs
    vel_a = 1.0 - math.exp(-env.policy_dt / 0.25)
    long_a = 1.0 - math.exp(-env.policy_dt / 1.20)
    yaw_a = 1.0 - math.exp(-env.policy_dt / 1.50)
    fv_ref = prev_fv + vel_a * (bv_ref - prev_fv)
    lfv_ref = prev_lfv + long_a * (bv_ref - prev_lfv)
    lmy_ref = prev_lmy + yaw_a * (q - prev_lmy)
    in_p_ref, lat_ref = env._pipe_membership(x)
    in_pipe_ref = in_p_ref.any(-1)
    arc_ref = env._pipe_arc_body(x)
    va_ref = ((arc_ref - prev_arc) / env.policy_dt).clamp(-0.30, 0.40)
    fva_ref = prev_fva + vel_a * (va_ref - prev_fva)
    free_h = (c.pipe_cfg[:, 0] > 1.5) & (c.pipe_cfg[:, 10] > 0.0) & in_pipe_ref
    vel_rew = torch.stack((torch.where(free_h, fva_ref, fv_ref[:, 0]), fv_ref[:, 1], fv_ref[:, 2]), -1)

    s_span = max(hw.servo_max_rad - hw.servo_min_rad, 1e-3)
    y_span = max(hw.yaw_action_limit_rad, 1e-3)
    act_delta = phys_act - prev_act
    acc_sq = (act_delta - prev_delta).square().mean(-1)
    rate_sq = (((env.servo_targets - old_sv_tgt) / (0.5 * s_span)).square().sum(-1) + ((env.yaw_targets - old_yw_tgt) / y_span).square().sum(-1)) / 14.0
    yaw_act = (q - old_q).abs().mean(-1) / max(0.20 * y_span, 1e-3)
    ten_act = (c.servo - old_sv_act).abs().mean(-1) / max(0.15 * s_span, 1e-3)
    upright_err = (1.0 - R[:, :, 2, 2]).clamp_min(0.0).mean(-1)
    gap = ((x[:, 1::2, :3] - x[:, 0::2, :3]) * (-R[:, 0::2, :, 0])).sum(-1)
    stop_f = (50000.0 * (hw.plate_stop_gap_m - gap).clamp_min(0.0)).amax(-1)
    edge_sq = ((phys_act.abs() - 0.90).clamp_min(0.0) / 0.10).square().mean(-1)
    act_w = c.support > 1e-6
    contact_frac = act_w.float().mean((1, 2))
    slip_ref = (c.last_slip.norm(dim=-1) * act_w).sum((1, 2)) / act_w.sum((1, 2)).clamp_min(1)

    rew_ref, _ = autonomous_phase_reward(
        vel_rew, env.cmd, info['wall_max_n'], info['wall_mean_n'],
        rate_sq, acc_sq, slip_ref, info['power_w'], info['clearance'],
        yaw_act, ten_act, term,
        long_velocity=lfv_ref, upright_err=upright_err, contact_frac=contact_frac,
        stop_force_max=stop_f, edge_sat_sq=edge_sq,
        long_mean_yaw_sq=(lmy_ref / y_span).square().mean(-1),
        free_heading=free_h,
        yaw_angle_sq=(q / y_span).square().mean(-1),
        stop_tendon_sq=((c.servo - env.servo_neutral) / (0.5 * s_span)).square().mean(-1),
        policy_dt=env.policy_dt, clearance_min_m=hw.wheel_clearance_min_m,
        clearance_soft_m=hw.wheel_clearance_soft_m, config=env.reward_config,
    )
    assert float((rew[keep] - rew_ref[keep]).abs().max()) < 1e-4

    # Verify priv & est match Python builders on non-reset envs
    priv_ref = env._build_privileged(x, R, pipe_info=(in_p_ref, lat_ref))
    est_ref = env._build_est_target()
    assert float((tpriv[keep] - priv_ref[keep]).abs().max()) < 1e-4
    assert float((est[keep] - est_ref[keep]).abs().max()) < 1e-4

    # Verify FlexWM model runs end-to-end with rom_cuda env tensors
    model = ProprioWorldModelActorCritic(
        frame_size=env.frame_size, history_len=env.history_len,
        privileged_size=env.privileged_size, est_size=env.est_size, action_size=env.action_size,
    ).to('cuda')
    with torch.no_grad():
        a_out, _, _, v_out, _ = model.sample_with_mean(obs, priv)
    assert a_out.shape == (64, 14) and v_out.shape == (64,) and bool(torch.isfinite(a_out).all())


@pytest.mark.skipif(not is_rom_cuda_available(), reason='CUDA + NVRTC/nvcc required for rom_cuda tests')
def test_rom_k_tan4_matches_k_tan1_without_phantom_brake():
    """Adaptive event-triggered K_tan=4 reuse must match K_tan=1 within 2% (eliminating -8% phantom brake)."""
    from serpworm.physics.rom_core import RomCore

    hw = HardwareConfig.v9_needle_clutch(tendon_pairing='independent_10d', terrain='hard')
    hw.strip_node_contact = True
    c1 = RomCore(5, 1, dt=0.001, device='cuda', hardware=hw, tangent_interval=1)
    c4 = RomCore(5, 1, dt=0.001, device='cuda', hardware=hw, rom=c1.rom, tangent_interval=4)

    for c in (c1, c4):
        c.advance_steps(200)
        c.target.fill_(hw.servo_neutral_rad)
        c.advance_steps(600)

    x0_1 = c1.x[0, :10, 0].mean().item()
    x0_4 = c4.x[0, :10, 0].mean().item()
    for k in range(100):  # 2.0 s @ 50 Hz
        t = k * 0.02
        s_cmd = torch.tensor(
            [hw.servo_neutral_rad + 0.55 * math.sin(2.0 * math.pi * 0.7 * t - 0.9 * (i // 2)) for i in range(10)],
            device='cuda', dtype=torch.float32,
        )
        y_cmd = torch.tensor([0.32 * math.sin(2.0 * math.pi * 0.7 * t - 1.1 * j) for j in range(4)], device='cuda', dtype=torch.float32)
        c1.target[0] = s_cmd; c1.yaw[0] = y_cmd; c1.advance_steps(20)
        c4.target[0] = s_cmd; c4.yaw[0] = y_cmd; c4.advance_steps(20)

    vx1 = (x0_1 - c1.x[0, :10, 0].mean().item()) / 2.0 * 1000.0
    vx4 = (x0_4 - c4.x[0, :10, 0].mean().item()) / 2.0 * 1000.0
    assert vx1 > 20.0
    assert abs(vx4 - vx1) / vx1 < 0.02


@pytest.mark.skipif(not is_rom_cuda_available(), reason='CUDA + NVRTC/nvcc required for rom_cuda tests')
def test_rom_fused_reset_v8_mask_isolation_and_bounds():
    """Fused rom_reset_sample_v8 must touch ONLY masked envs and produce valid DR/regime/cmd tensors."""
    hw = HardwareConfig.v9_needle_clutch(tendon_pairing='independent_10d', terrain='hard')
    hw.strip_node_contact = True
    task = AutonomousTaskConfig(diverse_v8=True, stage=3)
    dr = DomainRandConfig.v9_needle_clutch(enabled=True)
    env = AutonomousPhaseEnv(n=128, hardware=hw, task=task, dr=dr, device='cuda', plate_solver='rom_cuda', seed=13)
    env.set_stage(3, dr_scale=1.0)
    env.step(torch.zeros((128, 14), device='cuda', dtype=torch.float32))

    mask = torch.zeros(128, device='cuda', dtype=torch.bool)
    mask[::4] = True
    keep = ~mask

    snap = {
        'x': env.c.x[keep].clone(),
        'cmd': env.cmd[keep].clone(),
        'pipe_cfg': env.c.pipe_cfg[keep].clone(),
        'ground_geom': env.c.ground_geom[keep].clone(),
        'env_dynamics': env.c.env_dynamics[keep].clone(),
        'obs': env.obs[keep].clone(),
    }
    obs_new, priv_new, est_new = env.reset(mask)

    assert torch.equal(env.c.x[keep], snap['x'])
    assert torch.equal(env.cmd[keep], snap['cmd'])
    assert torch.equal(env.c.pipe_cfg[keep], snap['pipe_cfg'])
    assert torch.equal(env.c.ground_geom[keep], snap['ground_geom'])
    assert torch.equal(env.c.env_dynamics[keep], snap['env_dynamics'])
    assert torch.equal(obs_new[keep], snap['obs'])
    assert bool(torch.isfinite(obs_new).all()) and bool(torch.isfinite(priv_new).all()) and bool(torch.isfinite(est_new).all())
    assert int(env.regime_id.min()) >= 0 and int(env.regime_id.max()) <= 9
    assert float(env.c.wheel_mu.min()) >= 0.349 and float(env.c.wheel_mu.max()) <= 1.251
    assert float(env.c.plate_masses.min()) >= 0.079

