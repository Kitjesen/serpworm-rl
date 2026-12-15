"""Zero-Shot Sim2Sim Validation Pytest: FlexGraph-Trained Go2 Policy in Independent MuJoCo 4.1+ Physics."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / 'scripts'
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from eval_go2_sim2sim_mujoco import (  # type: ignore[import-not-found]
    DEFAULT_CKPT_PATH,
    load_trained_go2_policy,
    run_mujoco_sim2sim_rollout,
    verify_convention_parity,
)

mujoco = pytest.importorskip('mujoco')

_CKPT = Path(__file__).resolve().parent.parent / DEFAULT_CKPT_PATH


def test_mujoco_go2_convention_and_passive_parity() -> None:
    """Verify exact mass, FK, velocity-frame, 48D obs, friction, and passive settle parity vs Featherstone."""
    p = verify_convention_parity(dt=0.005)
    assert p['mass_diff_kg'] < 1e-9
    assert p['ang_vel_conv_err'] < 1e-12
    assert p['lin_vel_conv_err'] < 1e-12
    assert p['obs_48d_max_diff'] < 1e-5
    assert p['foot_fk_max_diff_m'] < 1e-5
    assert abs(p['mj_foot_contact_mu'] - 1.0) < 1e-6
    assert p['passive_settle_diff_m'] < 0.015
    print(
        f'\n[Sim2Sim Parity] obs_diff={p["obs_48d_max_diff"]:.2e} '
        f'fk_diff={p["foot_fk_max_diff_m"]:.2e}m '
        f'vel_err=({p["ang_vel_conv_err"]:.1e},{p["lin_vel_conv_err"]:.1e}) '
        f'settle_z: mj={p["mj_passive_settle_z_m"]:.4f}m vs fs={p["fs_passive_settle_z_m"]:.4f}m'
    )


@pytest.mark.skipif(not _CKPT.is_file(), reason='Trained Go2 checkpoint runs/go2_fast/go2_fast_policy.pt required')
@pytest.mark.parametrize(
    'name,cmd,min_vx,max_vx,min_wz,min_vy',
    [
        ('fast_trot', (1.0, 0.0, 0.0), 0.85, 1.15, -0.15, -0.15),
        ('med_trot', (0.6, 0.0, 0.0), 0.45, 0.78, -0.15, -0.15),
        ('turn_trot', (0.8, 0.0, 0.5), 0.65, 0.98, 0.38, -0.15),
        ('sidestep', (0.0, 0.25, 0.0), -0.10, 0.30, -0.15, 0.16),
    ],
)
def test_zero_shot_sim2sim_mujoco_rollout(
    name: str,
    cmd: tuple[float, float, float],
    min_vx: float,
    max_vx: float,
    min_wz: float,
    min_vy: float,
) -> None:
    """Zero-shot MuJoCo real mj_step 4.0s rollout achieves upright diagonal trot & velocity tracking with 0 falls."""
    assert int(str(mujoco.__version__).split('.')[0]) >= 4, f'Expected MuJoCo 4.x, got {mujoco.__version__}'
    model, _ = load_trained_go2_policy(_CKPT, device='cpu')
    m, extra = run_mujoco_sim2sim_rollout(
        model,
        cmd=cmd,
        duration_s=4.0,
        dt=0.005,
        decimation=4,
        integrator='implicitfast',
        with_studio_visuals=False,
        record_frames=False,
    )
    assert extra['mujoco_version'] == str(mujoco.__version__)
    print(
        f'[{name} MuJoCo {mujoco.__version__}] vx={m["mean_vx"]:.3f} vy={m["mean_vy"]:.3f} wz={m["mean_wz"]:.3f} '
        f'h={m["mean_height"]:.3f}m tilt={m["mean_tilt_deg"]:.2f}d sync={m["diag_trot_sync"]*100:.1f}% '
        f'air={m["mean_air_time"]:.3f}s falls={m["falls"]}'
    )
    assert m['falls'] == 0
    assert 0.28 <= m['mean_height'] <= 0.38
    assert m['mean_tilt_deg'] < 8.0
    assert m['diag_trot_sync'] >= 0.80
    assert m['mean_air_time'] >= 0.10
    assert min_vx <= m['mean_vx'] <= max_vx
    assert m['mean_wz'] >= min_wz
    assert m['mean_vy'] >= min_vy
