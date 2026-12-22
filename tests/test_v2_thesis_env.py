"""Unit & integration tests for the unified 6-segment 17-DoF LiDAR robot thesis environment."""
from __future__ import annotations

import math

import pytest
import torch

from serpworm.physics.pipe_geometry import make_straight_pipe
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
    get_frame_dim,
    load_v2_robot_spec,
    mirror_v2_thesis_batch,
)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SOLVER = 'fused_cuda' if DEVICE == 'cuda' else 'segment_lu'


def test_v2_spec_and_equilibrium() -> None:
    spec = load_v2_robot_spec(elements_per_strip=8)
    assert spec.count == 6
    assert spec.num_plates == 12
    assert spec.num_tendons == 12
    assert spec.num_yaw == 5
    assert spec.action_size == 17
    assert spec.num_strips == 48
    assert 35.0 <= spec.nominal_weight_n <= 39.0, f'Unexpected weight {spec.nominal_weight_n:.3f} N'

    task = V2ThesisTaskConfig(stage=1, domain_rand=False, noise=False, episode_seconds=5.0)
    env = V2ThesisEnv(n=2, task=task, device=DEVICE, plate_solver=SOLVER, seed=11)
    obs, priv, est = env.reset()
    assert obs.shape == (2, task.history_len, 77)
    assert priv.shape == (2, PRIVILEGED_DIM)
    assert est.shape == (2, EST_DIM)
    assert bool(env.core.caster_plate_mask[11].item())
    assert env.core.plate_has_wheel is not None
    assert bool(env.core.plate_has_wheel[[0, 2, 4, 6, 8, 10, 11]].all())
    assert not bool(env.core.plate_has_wheel[[1, 3, 5, 7, 9]].any())
    assert env.core.plate_com_offsets is not None
    assert env.core.plate_wheel_radii is not None

    z0 = env.core.x[:, :12, 2].clone()
    zero_act = torch.zeros((2, ACTION_DIM), device=env.device)
    for _ in range(10):
        obs, priv, est, rew, done, info = env.step(zero_act, auto_reset=False)
    z1 = env.core.x[:, :12, 2]
    max_dz = float((z1 - z0).abs().max().item())
    assert max_dz < 0.003, f'Plate z drift too large at rest: {max_dz * 1000:.2f} mm'
    assert torch.isfinite(obs).all() and torch.isfinite(priv).all() and torch.isfinite(rew).all()
    assert not bool(done.any())


@pytest.mark.parametrize(
    'include_q_err,include_path_obs,expected_dim',
    [
        (False, False, 60),
        (True, False, 77),
        (True, True, 81),
    ],
)
def test_z2_mirror_involution_all_modes(
    include_q_err: bool, include_path_obs: bool, expected_dim: int
) -> None:
    f_dim = get_frame_dim(include_q_err=include_q_err, include_path_obs=include_path_obs)
    assert f_dim == expected_dim
    gen = torch.Generator(device=DEVICE).manual_seed(42)
    obs = torch.randn((8, 6, f_dim), generator=gen, device=DEVICE)
    priv = torch.randn((8, PRIVILEGED_DIM), generator=gen, device=DEVICE)
    est = torch.randn((8, EST_DIM), generator=gen, device=DEVICE)
    act = torch.randn((8, ACTION_DIM), generator=gen, device=DEVICE)

    m1 = mirror_v2_thesis_batch(
        obs, priv, est, act, include_q_err=include_q_err, include_path_obs=include_path_obs
    )
    m2 = mirror_v2_thesis_batch(
        *m1, include_q_err=include_q_err, include_path_obs=include_path_obs
    )
    for orig, twice in zip((obs, priv, est, act), m2):
        err = float((orig - twice).abs().max().item())
        assert err < 1e-6, f'Involution error {err}'


def test_all_5_terrains_and_8_pipes_finite_and_wall_contact() -> None:
    # 1. All 5 terrains open ground: zero wall force, finite state
    task = V2ThesisTaskConfig(stage=3, domain_rand=False, noise=False, episode_seconds=10.0)
    env = V2ThesisEnv(n=5, task=task, device=DEVICE, plate_solver=SOLVER, seed=21)
    # Assign one terrain per parallel env
    env.terrain_id.copy_(torch.arange(5, device=env.device, dtype=torch.long))
    env.regime_id.fill_(9)
    env.core.pipe_cfg[:] = env._pipe_off_row[None, :]
    w = torch.eye(5, device=env.device, dtype=env.dtype)
    env._apply_terrain_profile(w)

    for k in range(20):
        ph = 2.0 * math.pi * (k * env.policy_dt) * 0.8
        act = torch.zeros((5, ACTION_DIM), device=env.device)
        for seg in range(6):
            val = 0.45 * math.sin(ph - 0.7 * seg)
            act[:, 2 * seg] = val
            act[:, 2 * seg + 1] = val
        for j in range(5):
            act[:, 12 + j] = 0.35 * math.sin(ph - 0.6 * j)
        obs, priv, est, rew, done, info = env.step(act, auto_reset=False)
        assert torch.isfinite(obs).all() and torch.isfinite(priv).all() and torch.isfinite(rew).all()
        assert float(info['wall_mean_n'].abs().max().item()) == 0.0

    # 2. All 8 analytical pipe regimes (indices 1..8)
    env_p = V2ThesisEnv(n=8, task=task, device=DEVICE, plate_solver=SOLVER, seed=22)
    mask_all = torch.ones(8, device=env_p.device, dtype=torch.bool)
    env_p._zero_reset(mask_all)
    for idx_i, reg_idx in enumerate(range(1, 9)):
        env_p.forced_regime_id = reg_idx
        sub = torch.zeros(8, device=env_p.device, dtype=torch.bool)
        sub[idx_i] = True
        env_p._sample_regimes_and_pipes(sub)
    env_p.forced_regime_id = None
    assert (env_p.core.pipe_cfg[:, 0].cpu().numpy().tolist() == [1, 2, 3, 4, 5, 6, 7, 8])

    for k in range(20):
        ph = 2.0 * math.pi * (k * env_p.policy_dt) * 0.8
        act = torch.zeros((8, ACTION_DIM), device=env_p.device)
        for j in range(5):
            act[:, 12 + j] = 0.40 * math.sin(ph - 0.5 * j)
        obs, priv, est, rew, done, info = env_p.step(act, auto_reset=False)
        assert torch.isfinite(obs).all() and torch.isfinite(priv).all() and torch.isfinite(rew).all()

    # 3. Direct wall-contact check: place robot inside a tight straight pipe and swing yaw laterally
    env_w = V2ThesisEnv(n=1, task=task, device=DEVICE, plate_solver=SOLVER, seed=23)
    env_w.reset()
    x_head = float(env_w.core.x[0, 11, 0].item())
    x_tail = float(env_w.core.x[0, 0, 0].item())
    p_tight = make_straight_pipe(
        x_entry=x_tail + 0.30, x_exit=x_head - 0.60, r_in=0.105, y0=0.0, z_center=0.118, k_wall=3500.0
    )
    env_w.core.pipe_cfg[0] = torch.tensor(p_tight, device=env_w.device, dtype=env_w.dtype)
    max_wall_seen = 0.0
    for k in range(25):
        act = torch.zeros((1, ACTION_DIM), device=env_w.device)
        act[:, 12:17] = 0.90 * (1.0 if (k // 6) % 2 == 0 else -1.0)
        _, _, _, _, _, info = env_w.step(act, auto_reset=False)
        max_wall_seen = max(max_wall_seen, float(info['wall_max_n'].max().item()))
    assert max_wall_seen > 0.1, f'Expected positive wall contact inside tight pipe, got {max_wall_seen:.4f} N'


def test_estnet_and_flexwm_dropin() -> None:
    for include_path, expected_f, cmd_d in ((False, 77, 3), (True, 81, 7)):
        task = V2ThesisTaskConfig(
            stage=3, include_q_err=True, include_path_obs=include_path, domain_rand=False, noise=False
        )
        env = V2ThesisEnv(n=4, task=task, device=DEVICE, plate_solver=SOLVER, seed=31)
        obs, priv, est = env.reset()
        assert obs.shape == (4, task.history_len, expected_f)

        # EstNet drop-in
        est_model = ProprioceptiveEstimatorActorCritic(
            frame_size=expected_f,
            history_len=task.history_len,
            privileged_size=PRIVILEGED_DIM,
            est_size=EST_DIM,
            action_size=ACTION_DIM,
        ).to(DEVICE)
        act, lat, logp, val = est_model.sample(obs, priv)
        assert act.shape == (4, ACTION_DIM)
        assert lat.shape == (4, ACTION_DIM)
        assert logp.shape == (4,) and val.shape == (4,)
        det_act, est_pred = est_model.action_with_estimate(obs)
        assert det_act.shape == (4, ACTION_DIM) and est_pred.shape == (4, EST_DIM)
        lp2, ent, val2, det_mu2, est2 = est_model.evaluate_full(obs, priv, lat)
        assert lp2.shape == (4,) and ent.shape == (4,) and val2.shape == (4,) and det_mu2.shape == (4, ACTION_DIM) and est2.shape == (4, EST_DIM)

        # FlexWM drop-in
        wm_cfg = WorldModelConfig(cmd_dim=cmd_d, imagine_horizon=4, plan_horizon=2)
        wm_model = ProprioWorldModelActorCritic(
            frame_size=expected_f,
            history_len=task.history_len,
            privileged_size=PRIVILEGED_DIM,
            est_size=EST_DIM,
            action_size=ACTION_DIM,
            config=wm_cfg,
        ).to(DEVICE)
        w_act, w_lat, w_lp, w_val = wm_model.sample(obs, priv)
        assert w_act.shape == (4, ACTION_DIM) and w_lat.shape == (4, ACTION_DIM)
        assert w_lp.shape == (4,) and w_val.shape == (4,)
        w_det, w_est = wm_model.action_with_estimate(obs)
        assert w_det.shape == (4, ACTION_DIM) and w_est.shape == (4, EST_DIM)
        obs2, priv2, est2_t, rew2, done2, info2 = env.step(w_act, auto_reset=False)
        assert info2['risk_targets'].shape == (4, 3)

        # Verify world-model sequence loss backprop
        obs_c = torch.stack([obs, obs2, obs, obs2, obs], dim=1)       # [4, K+1, H, F]
        act_c = torch.stack([w_act, w_act, w_act, w_act], dim=1)      # [4, K, A]
        est_c = torch.stack([est, est2_t, est, est2_t, est], dim=1)   # [4, K+1, 7]
        risk_c = info2['risk_targets'][:, None, :].expand(-1, 5, -1).contiguous()
        rew_c = rew2[:, None].expand(-1, 4).contiguous()
        vm = torch.ones((4, 4), device=DEVICE)
        wm_loss, wm_stats = wm_model.compute_world_model_losses(obs_c, act_c, est_c, risk_c, rew_c, vm)
        assert torch.isfinite(wm_loss) and isinstance(wm_stats, dict)


def test_six_segment_imu_telemetry() -> None:
    task = V2ThesisTaskConfig(stage=1, domain_rand=False, noise=False, collect_imu_6seg=True)
    env = V2ThesisEnv(n=2, task=task, device=DEVICE, plate_solver=SOLVER, seed=41)
    env.reset()
    zero_act = torch.zeros((2, ACTION_DIM), device=env.device)
    for _ in range(10):
        _, _, _, _, _, info = env.step(zero_act, auto_reset=False)
    imu_ticks = info['imu_6seg']
    assert len(imu_ticks) == env.ticks_per_action
    last = imu_ticks[-1]
    assert last['accel_body'].shape == (2, 6, 3)
    assert last['gyro_body'].shape == (2, 6, 3)
    assert last['stance_gt'].shape == (2, 6)
    acc_norm = torch.linalg.vector_norm(last['accel_body'], dim=-1)
    assert float((acc_norm - 9.81).abs().max().item()) < 0.5, f'Unexpected rest accel norm: {acc_norm}'
    assert bool(last['stance_gt'].all()), f'Expected all 6 segments static at rest, speeds={last["speed_norm"]}'
