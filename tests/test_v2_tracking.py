"""Tests for 6-segment PA12 v2 SE(2) tracking, Z2 mirror, PathTracker, and SWB export."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from flexgraph.engine.integrated_head_v2 import (
    _V2RLPolicyController,
    _load_v2_assets,
    _make_v2_hardware,
)
from flexgraph.engine.v2_rl_terrain_env import V2MultiTerrainRLEnv, mirror_v2_batch
from serpworm.control.path_tracker import (
    BatchPathTracker,
    PathTracker,
    make_scurve_path,
    make_v2_tracker_config,
    path_from_waypoints,
    robot_pose_2d,
)
from serpworm.deploy.rust_export import export_v2_checkpoint_to_swb, read_swb_header
from serpworm.rl.models import ProprioceptiveEstimatorActorCritic

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def _make_straight_plates(n_plates: int, y_offset: float = 0.0) -> np.ndarray:
    px = np.zeros((n_plates, 7), dtype=np.float64)
    for i in range(n_plates):
        px[i, 0] = -float(i) * (0.90 / max(1, n_plates - 1))
        px[i, 1] = y_offset
        px[i, 6] = 1.0
    return px


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _rotate_z_states(
    x: torch.Tensor, v: torch.Tensor, theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate world-frame 6D states around +Z by ``theta``."""
    c = math.cos(theta)
    s = math.sin(theta)
    Rz = torch.tensor(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
        device=x.device,
        dtype=x.dtype,
    )
    x_new = x.clone()
    v_new = v.clone()
    x_new[..., :3] = torch.einsum('ij,bpj->bpi', Rz, x[..., :3])
    v_new[..., :3] = torch.einsum('ij,bpj->bpi', Rz, v[..., :3])
    v_new[..., 3:6] = torch.einsum('ij,bpj->bpi', Rz, v[..., 3:6])

    # Left-multiply quaternion (qx, qy, qz, qw) by q_z(theta) = (0, 0, sin(theta/2), cos(theta/2))
    sz = math.sin(0.5 * theta)
    cz = math.cos(0.5 * theta)
    qx, qy, qz, qw = x[..., 3], x[..., 4], x[..., 5], x[..., 6]
    x_new[..., 3] = cz * qx - sz * qy
    x_new[..., 4] = cz * qy + sz * qx
    x_new[..., 5] = sz * qw + cz * qz
    x_new[..., 6] = cz * qw - sz * qz
    return x_new, v_new


@pytest.mark.parametrize('n_plates', [10, 12])
def test_path_tracker_10_and_12_plates(n_plates: int) -> None:
    px_center = _make_straight_plates(n_plates, y_offset=0.0)
    pos, psi = robot_pose_2d(px_center, head_weight=0.35)
    assert abs(float(pos[1])) < 1e-9
    assert abs(_wrap_pi(float(psi) - math.pi)) < 1e-9

    path = path_from_waypoints([(-0.45, 0.0), (-2.95, 0.0)], name='straight', ds=0.01)

    # Robot left of -X path (y < 0) => cte > 0 => steer clockwise (wz < 0)
    px_left = _make_straight_plates(n_plates, y_offset=-0.10)
    tr = PathTracker(path, make_v2_tracker_config())
    cmd_l, diag_l = tr.step_from_plates(px_left, num_plates=n_plates)
    assert diag_l['cte_m'] > 0.08
    assert cmd_l[0] > 0.05 and cmd_l[2] == 0.0
    assert cmd_l[1] < -0.05

    # Robot right of -X path (y > 0) => cte < 0 => steer counter-clockwise (wz > 0)
    px_right = _make_straight_plates(n_plates, y_offset=+0.10)
    tr.reset()
    cmd_r, diag_r = tr.step_from_plates(px_right, num_plates=n_plates)
    assert diag_r['cte_m'] < -0.08
    assert cmd_r[1] > 0.05

    # Vectorized BatchPathTracker with mixed left/right batch on torch Tensor
    batch_t = torch.from_numpy(np.stack((px_left, px_right), axis=0)).float()
    btr = BatchPathTracker([path, path], make_v2_tracker_config())
    b_cmd, b_diag = btr.step_from_plates(batch_t)
    assert b_cmd.shape == (2, 3)
    assert float(b_cmd[0, 1]) < -0.05 and float(b_cmd[1, 1]) > 0.05
    assert b_diag['cte_m'][0] > 0.08 and b_diag['cte_m'][1] < -0.08


def test_v2_tracking_env_obs_z2_mirror_and_se2_invariance() -> None:
    env = V2MultiTerrainRLEnv(
        n=4,
        device=DEVICE,
        domain_rand=False,
        dr_mode='none',
        noise=False,
        tracking_mode=True,
        vx_max_m_s=0.25,
        wz_max_rad_s=0.32,
        seed=17,
    )
    assert env.frame_size == 72
    obs, priv, est = env.reset()
    assert obs.shape == (4, env.history_len, 72)
    assert priv.shape == (4, 25)
    assert est.shape == (4, 7)

    # 1. Exact Z2 mirror involution across all tensors
    gen = torch.Generator(device=DEVICE).manual_seed(99)
    act = torch.randn((4, env.action_size), generator=gen, device=DEVICE) * 0.3
    m1 = mirror_v2_batch(obs, priv, est, act)
    m2 = mirror_v2_batch(*m1)
    for orig, twice in zip((obs, priv, est, act), m2):
        err = float((orig - twice).abs().max().item())
        assert err < 1e-6, f'Z2 mirror involution error {err}'
    # Explicit cmd slice [vx, wz, stop] -> [+1, -1, +1]
    assert torch.allclose(m1[0][..., 69], obs[..., 69])
    assert torch.allclose(m1[0][..., 70], -obs[..., 70])
    assert torch.allclose(m1[0][..., 71], obs[..., 71])

    # 2. SE(2) invariance under arbitrary global yaw rotations (90 deg & 180 deg)
    env.set_command(0.16, +0.24, 0.0)
    asym_act = torch.zeros((4, env.action_size), device=DEVICE)
    asym_act[:, :12] = 0.25
    asym_act[:, 12:] = 0.30
    for _ in range(4):
        env.step(asym_act)

    x_saved = env.core.x.clone()
    v_saved = env.core.v.clone()
    f0, p0, e0, _ = env._compute_sensors_and_targets(update_dq=False)
    for theta in (0.5 * math.pi, math.pi):
        xr, vr = _rotate_z_states(x_saved, v_saved, theta)
        env.core.x.copy_(xr)
        env.core.v.copy_(vr)
        fr, pr, er, _ = env._compute_sensors_and_targets(update_dq=False)
        assert float((fr - f0).abs().max().item()) < 1e-5
        assert float((pr - p0).abs().max().item()) < 1e-5
        assert float((er - e0).abs().max().item()) < 1e-5

    env.core.x.copy_(x_saved)
    env.core.v.copy_(v_saved)
    env.step(asym_act)
    x_after = env.core.x[:, :12, :].clone()
    bv0 = V2MultiTerrainRLEnv._compute_body_velocity(x_saved[:, :12, :3], x_after[:, :12, :3], env.policy_dt)
    for theta in (0.5 * math.pi, math.pi):
        xb_r, _ = _rotate_z_states(x_saved[:, :12, :], v_saved[:, :12, :], theta)
        xa_r, _ = _rotate_z_states(x_after[:, :12, :], v_saved[:, :12, :], theta)
        bvr = V2MultiTerrainRLEnv._compute_body_velocity(xb_r[:, :12, :3], xa_r[:, :12, :3], env.policy_dt)
        assert float((bvr - bv0).abs().max().item()) < 1e-5


def test_v2_tracking_reward_command_pin_and_swb_export(tmp_path: Path) -> None:
    env = V2MultiTerrainRLEnv(
        n=2,
        device=DEVICE,
        domain_rand=False,
        dr_mode='none',
        noise=False,
        tracking_mode=True,
        cmd_switch_s=0.3,
        seed=23,
    )
    env.set_command(0.16, +0.24, 0.0)
    zero_act = torch.zeros((2, env.action_size), device=DEVICE)
    for _ in range(8):
        _, _, _, _, _, _, info = env.step(zero_act)
    # Pinned command must not overwrite during command switch ticks
    assert float((info['cmd'][:, 0] - 0.16).abs().max().item()) < 1e-9
    assert float((info['cmd'][:, 1] - 0.24).abs().max().item()) < 1e-9

    # Clearing forced command re-enables switching
    env.clear_forced_command()
    env.cmd_switch_step.copy_(env.step_count + 1)
    _, _, _, _, _, _, info2 = env.step(zero_act)
    assert info2['cmd'].shape == (2, 3)

    # Turning reward ordering: matching wz_cmd > opposite-sign wrong turn (identical physics)
    env.reset()
    env.set_command(
        torch.tensor([0.16, 0.16], device=DEVICE),
        torch.tensor([+0.24, -0.24], device=DEVICE),
        0.0,
    )
    env.filt_vel[:, 0] = 0.16
    env.filt_vel[:, 2] = 0.24
    env.long_filt_vel[:, 0] = 0.16
    env.long_filt_vel[:, 2] = 0.24
    _, _, _, rew_turn, _, _, _ = env.step(zero_act)
    assert float(rew_turn[0].item()) > float(rew_turn[1].item())

    # Stop command must reward resting still over moving
    env.reset()
    env.set_command(0.0, 0.0, 1.0)
    _, _, _, rew_rest, _, _, _ = env.step(zero_act)
    env.reset()
    env.set_command(0.0, 0.0, 1.0)
    big_act = torch.full((2, env.action_size), 0.8, device=DEVICE)
    for _ in range(3):
        _, _, _, rew_move, _, _, _ = env.step(big_act)
    assert float(rew_rest.mean().item()) > float(rew_move.mean().item())

    # Export dummy 72D tracking checkpoint -> verify SWB metadata contract
    model = ProprioceptiveEstimatorActorCritic(
        frame_size=72,
        history_len=24,
        privileged_size=25,
        est_size=7,
        action_size=17,
        mean_bound=2.5,
    )
    ckpt_path = tmp_path / 'dummy_v2_track.pt'
    swb_path = tmp_path / 'dummy_v2_track.swb'
    torch.save(
        {
            'model_state_dict': model.state_dict(),
            'frame_size': 72,
            'history_len': 24,
            'privileged_size': 25,
            'est_size': 7,
            'action_size': 17,
            'mean_bound': 2.5,
            'policy_dt_s': 0.06,
            'action_mode': 'delta',
            'delta_step_scale': 0.45,
            'yaw_action_limit_deg': 29.0,
            'tracking_mode': True,
            'vx_max_m_s': 0.25,
            'wz_max_rad_s': 0.32,
        },
        ckpt_path,
    )
    rep = export_v2_checkpoint_to_swb(ckpt_path, swb_path, device='cpu')
    assert rep['frame_size'] == 72
    hdr = read_swb_header(swb_path, verify_crc=True)
    meta = hdr['meta']
    assert meta['frame_size'] == 72
    assert meta['cmd_dim'] == 3
    assert meta['source_schema'] == 'serpworm_v2_pa12_6seg_track'
    assert meta['vx_max_mm_s'] == pytest.approx(250.0)
    assert meta['wz_max_rad_s'] == pytest.approx(0.32)

    # Integrated Python controller accepts 72D checkpoint & PathTracker without error
    manifest, _ = _load_v2_assets()
    hw = _make_v2_hardware(manifest)
    env1 = V2MultiTerrainRLEnv(
        n=1, device=DEVICE, domain_rand=False, dr_mode='none', noise=False, tracking_mode=True, seed=29,
    )
    ctrl = _V2RLPolicyController(ckpt_path, torch.device(DEVICE), hw)
    assert ctrl.tracking_mode is True
    assert ctrl.frame_size == 72
    ctrl.set_command(0.16, -0.20, 0.0)
    assert float(ctrl.cmd[0, 1].item()) == pytest.approx(-0.20)
    sc = make_scurve_path(length_m=1.6, amplitude_m=0.16, start_x=-0.45)
    ctrl.set_path_tracker(PathTracker(sc, make_v2_tracker_config()))
    frame72 = ctrl._build_frame(env1.core, update_dq=False)
    assert frame72.shape == (1, 72)
