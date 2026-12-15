"""Fast CPU regression tests for ROM physics parity, morphology generalization, Plan B 69D deploy/Z2, and warm-start."""
from __future__ import annotations

from dataclasses import asdict
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from serpworm.config import DomainRandConfig, HardwareConfig, TaskConfig
from serpworm.deploy import (
    DeployMetadata,
    DeployableFlexWMActor,
    FlexWMRiskPrediction,
    SerpWormPolicyRuntime,
    export_checkpoint_to_torchscript,
    load_checkpoint_model_and_meta,
)
from serpworm.deploy.hardware_io import SensorReading
from serpworm.envs.autonomous_env import AutonomousPhaseEnv, AutonomousTaskConfig
from serpworm.envs.unified_env import STATE_KEYS, UnifiedSerpWormEnv
from serpworm.physics.gpu_core import GPUCore
from serpworm.physics.pipe_geometry import (
    eval_pipe_contact_torch,
    make_bend90_pipe,
    make_scurve_pipe,
    make_triple_wave_pipe,
    pipe_arc_progress_np,
)
from serpworm.physics.rom_torch import RomTorchCore
from serpworm.physics.steel_rom import RomBundleSpec, build_serpworm_bundle_spec
from serpworm.physics.wheel_envelope import certified_clearance
from serpworm.rl.him_dreamwaq import (
    GroupEquivariantPolicyWrapper,
    HIMDreamWaQActorCritic,
    build_est_mirror_spec,
    build_obs_mirror_spec,
)
from serpworm.rl.models import ProprioceptiveEstimatorActorCritic
from serpworm.rl.train_autonomous import _load_warm_start
from serpworm.rl.world_model import ProprioWorldModelActorCritic, WorldModelConfig


def _dummy_sensor(ts: float = 0.0) -> SensorReading:
    return SensorReading(
        timestamp_s=ts,
        servo_rad=np.zeros(10, dtype=np.float64),
        yaw_rad=np.zeros(4, dtype=np.float64),
        gyro_rad_s=np.zeros(3, dtype=np.float64),
        proj_g=np.array([0.0, 0.0, -1.0], dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# 1. Physics Parity: Cached-LU (-h^2 K_c v0), Pipe Geometry & Wall Contact
# ---------------------------------------------------------------------------

def test_rom_torch_cached_lu_implicit_pipe_and_wall_parity():
    hw = HardwareConfig.v9_needle_clutch(tendon_pairing='independent_10d', terrain='hard')
    hw.strip_node_contact = True
    hw.implicit_contact = True

    c1 = RomTorchCore(5, batch=2, dt=0.001, device='cpu', dtype=torch.float64, hardware=hw, tangent_interval=1)
    c4 = RomTorchCore(5, batch=2, dt=0.001, device=torch.device('cpu'), dtype=torch.float64, hardware=hw, rom=c1.rom, tangent_interval=4)

    pipe_b = torch.tensor(make_bend90_pipe(x_entry=-0.10, x_bend=-0.50, R_bend=0.50, r_in=0.115), dtype=torch.float64)
    for c in (c1, c4):
        c.pipe_cfg[0] = pipe_b
        c.wall_cfg[1] = torch.tensor([0.0, 0.015, -0.5, -2.5, 3200.0], dtype=torch.float64)
        c.x[0, :, 1] += 0.100  # engage both plate (r=0.074) and strip bow (r=0.002) pipe contact on env 0
        c.x[1, :, 1] += 0.04   # engage corridor wall_cfg contact immediately on env 1
        c.target.fill_(0.22)
        c.yaw.copy_(torch.tensor([[0.15, -0.1, 0.05, 0.0], [-0.1, 0.12, -0.05, 0.04]], dtype=torch.float64))

    c1.advance_steps(12)
    c4.advance_steps(12)
    assert not bool(c1.failed) and not bool(c4.failed)
    assert torch.isfinite(c4.x).all() and torch.isfinite(c4.v).all()
    assert float((c1.x - c4.x).abs().max()) < 5e-3
    assert float(c1.last_wall_force[1].sum()) > 0.0
    assert float(c1.last_strip_wall_force[0].sum()) > 0.0

    # Also verify cached_stiffness_comp analytical sign in eval_pipe_contact_torch
    pos = torch.tensor([[[-0.25, 0.115, float(pipe_b[9])]]], dtype=torch.float64)
    vel = torch.tensor([[[0.0, 0.25, 0.0]]], dtype=torch.float64)
    pcfg = pipe_b[None]
    f_raw, _, _ = eval_pipe_contact_torch(pos, vel, pcfg, 0.074, 0.001, implicit_contact=False, cached_stiffness_comp=False)
    f_imp, k_imp, _ = eval_pipe_contact_torch(pos, vel, pcfg, 0.074, 0.001, implicit_contact=True)
    f_cmp, _, _ = eval_pipe_contact_torch(pos, vel, pcfg, 0.074, 0.001, implicit_contact=False, cached_stiffness_comp=True)
    assert float((f_imp - f_raw)[0, 0, 1]) > 0.0  # implicit adds +c*vn comp along inward normal (-Y here -> vn<0 -> minus)
    assert abs(float((f_cmp - f_raw)[0, 0, 1]) - (-0.001 * float(pcfg[0, 10]) * float(-vel[0, 0, 1]) * (-1.0))) < 1e-9
    assert float(k_imp[0, 0, 1, 1]) > 0.0


def test_rom_torch_vs_segment_lu_v9_cpu_parity():
    hw = HardwareConfig.v9_needle_clutch(tendon_pairing='independent_10d', terrain='hard')
    hw.strip_node_contact = True
    gpu_ref = GPUCore(5, 1, dt=0.001, device='cpu', dtype=torch.float64, plate_solver='segment_lu', hardware=hw, elements_per_strip=6, tangent_interval=1)
    rom = RomTorchCore(5, 1, dt=0.001, device='cpu', dtype=torch.float64, hardware=hw, tangent_interval=1)
    cmd_s = torch.full((1, 10), 0.25, dtype=torch.float64)
    cmd_y = torch.tensor([[0.12, -0.10, 0.08, -0.05]], dtype=torch.float64)
    gpu_ref.target.copy_(cmd_s); gpu_ref.yaw.copy_(cmd_y)
    rom.target.copy_(cmd_s); rom.yaw.copy_(cmd_y)
    gpu_ref.advance_steps(15)
    rom.advance_steps(15)
    assert float((gpu_ref.x[:, :10, :3] - rom.x[:, :10, :3]).abs().max()) < 8e-3
    assert float(rom.last_strip_min_z.min()) <= 1.0


def test_pipe_arc_progress_scurve_and_triple_wave_monotone():
    for spec in (
        make_scurve_pipe(x_entry=-1.0, x_bend=-1.3, R_bend=0.55, bend_angle_deg=60.0),
        make_triple_wave_pipe(x_entry=-1.0, x_bend=-1.3, R_bend=0.55, bend_angle_deg=50.0),
    ):
        phi = float(spec[6])
        Rb = float(spec[5])
        xb = float(spec[4])
        y0 = float(spec[1])
        # Sample points strictly along Arc 1 (alpha in 0..phi)
        alphas = np.linspace(0.05, phi - 0.05, 8)
        s_vals = []
        for a in alphas:
            pt = np.array([xb - Rb * math.sin(a), y0 + Rb * (1.0 - math.cos(a))])
            s_cur, s_tot = pipe_arc_progress_np(pt, spec)
            s_vals.append(s_cur)
            assert s_tot > 0.5
        assert all(s_vals[i] < s_vals[i + 1] for i in range(len(s_vals) - 1))
        expected_step = Rb * (alphas[1] - alphas[0])
        assert abs((s_vals[1] - s_vals[0]) - expected_step) < 1e-4


# ---------------------------------------------------------------------------
# 2. Morphology & Wheel Envelope Generalization
# ---------------------------------------------------------------------------

def test_rom_torch_general_counts_and_coupled_bundle_spec():
    for count in (1, 2, 3):
        core = RomTorchCore(count=count, batch=2, dt=0.001, device='cpu', dtype=torch.float64)
        assert core.P == 2 * count
        assert core.S == count
        assert core.J == count - 1
        assert core.x.shape == (2, 2 * count, 7)
        core.target.fill_(0.2)
        if core.J > 0:
            core.yaw.fill_(0.1)
        core.advance_steps(6)
        assert not bool(core.failed) and torch.isfinite(core.x).all()

    # Non-bipartite coupled-body chain (0-1 and 1-2 share body 1) + 4 strips + 3 wheels/body
    coupled = RomBundleSpec(
        n_bodies=3,
        segment_pairs=((0, 1), (1, 2)),
        yaw_pairs=((0, 1), (1, 2)),
        n_strips=4,
        wheels_per_body=3,
        wheel_radius_m=0.022,
        has_tendons=False,
    )
    c_gen = RomTorchCore(batch=2, dt=0.001, device='cpu', dtype=torch.float64, tangent_interval=2, bundle_spec=coupled)
    assert c_gen._disjoint_segments is False
    assert c_gen.x.shape == (2, 3, 7)
    assert c_gen.spin.shape == (2, 3, 3)
    assert c_gen.last_strip_wall_force.shape == (2, 8)
    c_gen.advance_steps(6)
    assert not bool(c_gen.failed) and torch.isfinite(c_gen.x).all()


def test_wheel_envelope_arbitrary_w_and_geometry():
    # W=0 and W=1 return safe finite +inf separation
    g0, s0 = certified_clearance(torch.zeros(2, 0, 3), torch.zeros(2, 0, 3), torch.zeros(0, 0, dtype=torch.bool))
    assert g0.shape == (2,) and torch.isinf(g0).all() and (g0 > 0).all()
    g1, s1 = certified_clearance(torch.zeros(1, 1, 3), torch.tensor([[[0.0, 1.0, 0.0]]]), torch.zeros(1, 1, dtype=torch.bool))
    assert torch.isinf(g1).all() and torch.isinf(s1).all()

    # W=4 with custom radius/half_width
    centers = torch.tensor([[[0.0, 0.0, 0.0], [0.06, 0.0, 0.0], [0.20, 0.0, 0.0], [0.30, 0.0, 0.0]]], dtype=torch.float64)
    axes = torch.tensor([[[0.0, 1.0, 0.0]] * 4], dtype=torch.float64)
    mask = torch.ones(4, 4, dtype=torch.bool)
    mask.fill_diagonal_(False)
    gap, sph = certified_clearance(centers, axes, mask, radius=0.025, half_width=0.008)
    assert abs(float(gap[0]) - (0.06 - 2 * 0.025)) < 1e-9
    assert abs(float(sph[0]) - (0.06 - 2 * math.hypot(0.025, 0.008))) < 1e-9


# ---------------------------------------------------------------------------
# 3. Envs & Duck-Typed RomRustCore Hooks
# ---------------------------------------------------------------------------

def test_unified_and_autonomous_envs_with_rom_torch_and_hooks(monkeypatch: pytest.MonkeyPatch):
    hw = HardwareConfig.v9_needle_clutch(tendon_pairing='independent_10d', terrain='hard')

    # UnifiedSerpWormEnv on CPU with rom_torch
    u_env = UnifiedSerpWormEnv(
        n=2, hardware=hw, task=TaskConfig(episode_seconds=2.0, history_len=4),
        dr=DomainRandConfig(enabled=False), device='cpu', plate_solver='rom_torch', seed=5, noise=False,
    )
    obs, _, reward, term, trunc, _, _, _ = u_env.step(torch.zeros(2, hw.action_size))
    assert obs.shape == (2, 4, u_env.frame_size)
    assert torch.isfinite(reward).all() and not bool((term | trunc).any())

    # Spy subclass of RomTorchCore verifying sync_settled_state / sync_env_params / push_state hook calls
    events: list[tuple[str, int]] = []

    class HookSpyCore(RomTorchCore):
        def sync_settled_state(self, settled_single: dict[str, torch.Tensor]) -> None:
            for k, val in settled_single.items():
                getattr(self, k).copy_(val.expand(self.batch, *val.shape[1:]))
            events.append(('sync_settled_state', len(settled_single)))

        def sync_env_params(self, mask: torch.Tensor) -> None:
            events.append(('sync_env_params', int(mask.sum().item())))

        def push_state(self, mask: torch.Tensor) -> None:
            events.append(('push_state', int(mask.sum().item())))

    monkeypatch.setattr('serpworm.physics.rom_torch.RomTorchCore', HookSpyCore)

    dr = DomainRandConfig(enabled=True, push_interval_s=0.1, push_prob=1.0, push_xy_vel_max=0.05)
    a_task = AutonomousTaskConfig(
        physics_dt_s=0.001, history_len=4, include_q_err=True, include_path_obs=True,
        episode_seconds=4.0, diverse_v8=True,
    )
    a_env = AutonomousPhaseEnv(
        n=2, hardware=hw, task=a_task, dr=dr, device='cpu', plate_solver='rom_torch', seed=11, noise=False,
    )
    assert a_env.frame_size == 69
    assert any(ev[0] == 'sync_settled_state' for ev in events)
    assert any(ev[0] == 'sync_env_params' and ev[1] == 2 for ev in events)

    events.clear()
    a_env.step_count.fill_(a_env._push_interval_steps)  # trigger push on next step
    a_obs, _, _, _, _, _, _, _, info = a_env.step(torch.zeros(2, 14))
    assert a_obs.shape == (2, 4, 69)
    assert torch.isfinite(a_obs).all()
    assert any(ev[0] == 'push_state' and ev[1] >= 1 for ev in events)
    assert info['strip_wall_mean_n'].shape == (2,)


# ---------------------------------------------------------------------------
# 4. Plan B 69D Deploy Runtime, Z2 Equivariance & 65D->69D Warm-Start
# ---------------------------------------------------------------------------

def test_deploy_69d_runtime_preserves_path_obs_and_exports(tmp_path: Path):
    assert DeployableFlexWMActor is not None and FlexWMRiskPrediction is not None
    hw = HardwareConfig.v9_needle_clutch(tendon_pairing='independent_10d', terrain='hard')
    wm_cfg = WorldModelConfig(imagine_horizon=4, plan_horizon=2, num_experts=2, cmd_dim=7)
    wm = ProprioWorldModelActorCritic(
        frame_size=69, history_len=6, privileged_size=109, est_size=7, action_size=14, config=wm_cfg,
    )
    ckpt_path = tmp_path / 'wm_69.pt'
    torch.save({
        'schema': 'serpworm_autonomous_v9_flexwm',
        'arch': 'flexwm',
        'model': wm.state_dict(),
        'frame_size': 69,
        'history_len': 6,
        'privileged_size': 109,
        'est_size': 7,
        'action_size': 14,
        'include_q_err': True,
        'include_path_obs': True,
        'wm_config': wm_cfg.__dict__,
        'hardware': hw.to_dict(),
        'task': asdict(AutonomousTaskConfig(history_len=6, include_q_err=True, include_path_obs=True)),
    }, ckpt_path)

    _, meta = load_checkpoint_model_and_meta(ckpt_path, device='cpu')
    assert meta.include_path_obs is True and meta.cmd_dim == 7

    exp_info = export_checkpoint_to_torchscript(ckpt_path, tmp_path / 'exported', device='cpu', verify_samples=2)
    assert exp_info['parity_ok'] is True
    ts_path = Path(exp_info['torchscript_path'])
    meta_loaded = DeployMetadata.load(exp_info['meta_path'])
    assert meta_loaded.include_path_obs is True and meta_loaded.cmd_dim == 7

    rt = SerpWormPolicyRuntime(ts_path, meta_path=exp_info['meta_path'], device='cpu')
    p_init = np.array([0.12, -0.25, 0.30, 1.0], dtype=np.float64)
    rt.reset(_dummy_sensor(0.0), cmd=(0.10, 0.05, 0.0), path_obs=p_init)
    np.testing.assert_allclose(rt.history[-1, -4:], p_init.astype(np.float32), atol=1e-6)

    p_step = np.array([-0.40, 0.50, -0.20, 1.0], dtype=np.float64)
    res = rt.begin_policy_step(cmd=(0.11, -0.12, 0.0), path_obs=p_step)
    assert res.physical_action.shape == (14,)
    # cmd(3) sits at [-7:-4], while path_obs(4) stays intact at [-4:]!
    np.testing.assert_allclose(rt.history[-1, -7:-4], [0.11 / rt.vx_scale, -0.12 / rt.wz_scale, 0.0], atol=1e-6)
    np.testing.assert_allclose(rt.history[-1, -4:], p_step.astype(np.float32), atol=1e-6)

    rt.ingest_sensor(_dummy_sensor(0.02))
    hist = rt.end_policy_step(cmd=(0.11, -0.12, 0.0), path_obs=p_step)
    np.testing.assert_allclose(hist[-1, -4:], p_step.astype(np.float32), atol=1e-6)


def test_z2_equivariance_69d_him_and_flexwm_context():
    perm69, sign69 = build_obs_mirror_spec(69)
    assert perm69.shape == (69,) and sign69.shape == (69,)
    # Trailing cmd=[-7:-4] (wz negated at -6) and path=[-4:] (cte, herr, lherr negated; active preserved)
    assert sign69[-7:].tolist() == [1.0, -1.0, 1.0, -1.0, -1.0, -1.0, 1.0]

    him = HIMDreamWaQActorCritic(frame_size=69, history_len=6, privileged_size=109, est_size=7, action_size=14)
    assert him.cmd_dim == 7 and him.sensor_dim == 62
    eq_him = GroupEquivariantPolicyWrapper(him, saddle_break_tol=0.0)
    obs = torch.randn(3, 6, 69)
    with torch.no_grad():
        a_o, e_o = eq_him.action_with_estimate(obs)
        a_m, e_m = eq_him.action_with_estimate(eq_him.mirror_obs(obs))
        assert float((a_m - eq_him.mirror_action(a_o)).abs().max()) < 1e-6
        assert float((e_m - eq_him.mirror_est(e_o)).abs().max()) < 1e-6

        # Straight-moving symmetric 69D state triggers saddle gate using cmd[-7:-4], not [-3:]!
        sym_obs = torch.zeros(2, 6, 69)
        sym_obs[:, :, -7] = 0.8   # vx > 0
        sym_obs[0, -1, -4] = 0.0  # symmetric path
        sym_obs[1, -1, -4] = 0.5  # asymmetric cte -> gate stays off!
        eq_gate = GroupEquivariantPolicyWrapper(him, saddle_break_tol=0.02)
        mask = eq_gate._saddle_break_mask(sym_obs, eq_gate.mirror_obs(sym_obs))
        assert mask is not None and mask.tolist() == [True, False]

        # FlexWM action_with_context mirrors f_wm tail (end_future_est) with M_g instead of +1
        wm = ProprioWorldModelActorCritic(
            frame_size=69, history_len=6, privileged_size=109, est_size=7, action_size=14,
            config=WorldModelConfig(imagine_horizon=3, plan_horizon=1, num_experts=2, cmd_dim=7),
        )
        eq_wm = GroupEquivariantPolicyWrapper(wm, saddle_break_tol=0.0)
        _, _, _, fwm_o = eq_wm.action_with_context(obs)
        _, _, _, fwm_m = eq_wm.action_with_context(eq_wm.mirror_obs(obs))
        est_sign = build_est_mirror_spec(7)
        assert float((fwm_m[:, :-7] - fwm_o[:, :-7]).abs().max()) < 1e-6
        assert float((fwm_m[:, -7:] - fwm_o[:, -7:] * est_sign).abs().max()) < 1e-6


def test_warm_start_65d_to_69d_preserves_zero_path_predictions(tmp_path: Path):
    torch.manual_seed(0)
    est65 = ProprioceptiveEstimatorActorCritic(frame_size=65, history_len=8, privileged_size=109, est_size=7, action_size=14)
    est65.obs_norm.update(torch.randn(16, 65))
    p65 = tmp_path / 'est65.pt'
    torch.save({'model': est65.state_dict(), 'frame_size': 65, 'privileged_size': 109, 'include_q_err': True}, p65)

    est69 = ProprioceptiveEstimatorActorCritic(frame_size=69, history_len=8, privileged_size=109, est_size=7, action_size=14)
    _load_warm_start(est69, p65, 'cpu', initial_std=0.35)
    est65.eval(); est69.eval()
    x65 = torch.randn(4, 8, 65)
    x69 = torch.cat((x65, torch.zeros(4, 8, 4)), dim=-1)
    with torch.no_grad():
        a65, e65 = est65.action_with_estimate(x65)
        a69, e69 = est69.action_with_estimate(x69)
        v65 = est65.value(x65, torch.zeros(4, 109))
        v69 = est69.value(x69, torch.zeros(4, 109))
    assert float((e65 - e69).abs().max()) < 1e-5
    assert float((a65 - a69).abs().max()) < 1e-5
    assert float((v65 - v69).abs().max()) < 1e-5

    wm65 = ProprioWorldModelActorCritic(
        frame_size=65, history_len=6, privileged_size=109, est_size=7, action_size=14,
        config=WorldModelConfig(imagine_horizon=3, plan_horizon=1, num_experts=2, cmd_dim=3),
    )
    wm65.obs_norm.update(torch.randn(12, 65))
    pw65 = tmp_path / 'wm65.pt'
    torch.save({'model': wm65.state_dict(), 'frame_size': 65, 'privileged_size': 109, 'include_q_err': True}, pw65)
    wm69 = ProprioWorldModelActorCritic(
        frame_size=69, history_len=6, privileged_size=109, est_size=7, action_size=14,
        config=WorldModelConfig(imagine_horizon=3, plan_horizon=1, num_experts=2, cmd_dim=7),
    )
    _load_warm_start(wm69, pw65, 'cpu', initial_std=0.35)
    wm65.eval(); wm69.eval()
    z65 = torch.randn(3, 6, 65)
    z69 = torch.cat((z65, torch.zeros(3, 6, 4)), dim=-1)
    with torch.no_grad():
        # est0 comes strictly from TCN + encoder_trunk + est_head (zero-padded path columns must match bit-accurately!)
        assert float((wm65.estimate(z65) - wm69.estimate(z69)).abs().max()) < 1e-5
        assert float((wm65.value(z65, torch.zeros(3, 109)) - wm69.value(z69, torch.zeros(3, 109))).abs().max()) < 1e-5
