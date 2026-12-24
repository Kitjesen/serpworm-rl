"""Unit and integration tests for the v5.2 true-dynamics wood-board Real-to-Sim digital twin."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from flexgraph.engine.v2_rl_terrain_env import V2_TERRAIN_PROFILES
from serpworm.config import DomainRandConfig, HardwareConfig
from serpworm.physics.gpu_core import GPUCore
from serpworm.sim2real import (
    B_L_UNIT_DEG,
    ENV_DT,
    GAIT_FREQ_HZ,
    GAIT_ORDER,
    PARAM_NAMES,
    SIM_DT,
    build_openloop_command_params,
    compute_2d_energy_distance,
    compute_crank_tendon_takeup_m,
    compute_empirical_crps,
    compute_mahalanobis_coverage_pct,
    load_real_dataset_v5,
    make_v5_base_hw,
    sample_v5_mc_params,
)
from serpworm.sim2real.dynamics import (
    FIXED_TAU_S,
    MARKER_PLATE_OFFSET,
    _BusServoChainV5,
    _apply_uniform_params,
    _reset_core_state,
)
from serpworm.thesis_v2.spec import V2_THESIS_TERRAIN_PROFILES

REPO_ROOT = Path(__file__).resolve().parents[1]
V5_DIR = REPO_ROOT / 'runs' / 'real5seg_sim2real_v5'
REPORT_PATH = V5_DIR / 'calibration_report_v5.json'
DS_CACHE_PATH = V5_DIR / 'dataset_cache_v5.npz'


def test_openloop_command_pure_sine_and_mirror() -> None:
    b0_oct, b0_nov, s_l, b_l = 0.12, 0.68, 0.80, -0.23
    f30 = build_openloop_command_params('F30', b0_oct, b0_nov, s_l, b_l)
    f40 = build_openloop_command_params('F40', b0_oct, b0_nov, s_l, b_l)
    l30 = build_openloop_command_params('L30', b0_oct, b0_nov, s_l, b_l)
    r30 = build_openloop_command_params('R30', b0_oct, b0_nov, s_l, b_l)

    assert f30['amp_deg'] == 30.0
    assert f40['amp_deg'] == 40.0
    for cmd in (f30, f40, l30, r30):
        assert cmd['dphi_deg'] == 60.0
        assert cmd['freq_hz'] == GAIT_FREQ_HZ
        assert cmd['ramp_s'] == 0.0
        assert cmd['amp3_deg'] == 0.0

    # Session trim matches date and is NOT mirrored; steering component IS strictly anti-symmetric
    assert np.allclose(f30['bias4_deg'], b0_oct)
    assert np.allclose(f40['bias4_deg'], b0_nov)
    assert np.allclose(l30['b_steer_deg'], s_l * B_L_UNIT_DEG + b_l)
    assert np.allclose(r30['b_steer_deg'], -l30['b_steer_deg'])
    assert np.allclose(0.5 * (l30['bias4_deg'] + r30['bias4_deg']), b0_nov)


def test_dataset_anti_leakage_and_exclusion_audit() -> None:
    if not DS_CACHE_PATH.is_file():
        pytest.skip(f'Dataset cache missing: {DS_CACHE_PATH}')
    data = load_real_dataset_v5(cache_path=DS_CACHE_PATH)
    audit = data['exclusion_audit']
    assert audit['total_index_rows'] == 81
    assert audit['n_included'] == 75
    assert audit['n_excluded'] == 6

    n_train = 0
    n_test = 0
    for g in GAIT_ORDER:
        sg = data['gaits'][g]
        tr_ids = {t['id'] for t in sg['train_trials']}
        te_ids = {t['id'] for t in sg['test_trials']}
        assert not (tr_ids & te_ids)
        assert sg['rep']['id'] in te_ids
        assert sg['rep'].get('note', '') == ''
        n_train += len(tr_ids)
        n_test += len(te_ids)

    assert n_train == 30
    assert n_test == 45
    assert data['gaits']['R30']['train']['n_trials'] == 0
    assert data['gaits']['R30']['test']['n_trials'] == 18
    assert data['gaits']['R30']['rep']['id'] != 'R30-14'

    f30_test_ids = {t['id'] for t in data['gaits']['F30']['test_trials']}
    oct29_ids = set(data['gaits']['F30']['drift']['cross_day_oct29_ids'])
    assert len(oct29_ids) == 5
    assert oct29_ids.issubset(f30_test_ids)


def test_hardware_and_dr_v5_wood_calibrated() -> None:
    hw = HardwareConfig.v5_wood_calibrated()
    assert hw.name == 'v5_wood_calibrated'
    assert hw.wheel_pivot_mu == hw.wheel_mu
    assert 0.28 <= hw.wheel_mu <= 0.68
    assert hw.wheel_mu_lat_ratio >= 0.85
    assert hw.strip_thin_shell_compat is False
    assert hw.timoshenko_shear is False

    _, clamp_stretch_m = compute_crank_tendon_takeup_m(hw.servo_neutral_deg)
    assert clamp_stretch_m > 0.002

    dr = DomainRandConfig.v5_wood_calibrated(enabled=True)
    assert dr.wheel_mu_range[0] <= hw.wheel_mu <= dr.wheel_mu_range[1]
    assert dr.wheel_rolling_range[0] <= hw.wheel_rolling <= dr.wheel_rolling_range[1]
    assert dr.wheel_mu_lat_ratio_range[0] <= hw.wheel_mu_lat_ratio <= dr.wheel_mu_lat_ratio_range[1]
    assert dr.wheel_static_mu_ratio_range[0] <= hw.wheel_static_mu_ratio <= dr.wheel_static_mu_ratio_range[1]
    assert dr.wheel_patch_radius_range[0] <= hw.wheel_patch_radius_m <= dr.wheel_patch_radius_range[1]
    assert dr.clutch_drag_nm_range[0] <= hw.wheel_clutch_drag_nm <= dr.clutch_drag_nm_range[1]
    backlash_deg = math.degrees(hw.ratchet_backlash_rad)
    assert dr.ratchet_backlash_deg_range[0] <= backlash_deg <= dr.ratchet_backlash_deg_range[1]

    if REPORT_PATH.is_file():
        hw_json = HardwareConfig.v5_wood_calibrated(report_path=REPORT_PATH)
        cal = json.loads(REPORT_PATH.read_text(encoding='utf-8'))['calibrated_params']
        assert math.isclose(hw_json.wheel_mu, float(cal['wheel_mu']), rel_tol=1e-9)
        assert math.isclose(hw_json.servo_neutral_deg, float(cal['servo_neutral_deg']), rel_tol=1e-9)


def test_v2_terrain_profile_consistency() -> None:
    for terrain in ('sand', 'soil', 'gravel', 'grass'):
        assert V2_THESIS_TERRAIN_PROFILES[terrain] == V2_TERRAIN_PROFILES[terrain]
    for terrain, prof in V2_THESIS_TERRAIN_PROFILES.items():
        assert prof[4] >= 1.0, f'{terrain} mu_lat_ratio={prof[4]} < 1.0'


def test_metrics_mahalanobis_crps_energy() -> None:
    rng = np.random.default_rng(12345)
    sim_2d = rng.normal(size=(4000, 2))
    real_in = rng.normal(size=(2000, 2))
    real_shift = real_in + np.array([5.0, 0.0])

    cov_in = compute_mahalanobis_coverage_pct(sim_2d, real_in)
    cov_shift = compute_mahalanobis_coverage_pct(sim_2d, real_shift)
    assert 92.5 <= cov_in <= 97.5
    assert cov_shift < 5.0

    crps_same = compute_empirical_crps(sim_2d[:, 0], real_in[:, 0])
    crps_shift = compute_empirical_crps(sim_2d[:, 0], real_shift[:, 0])
    assert 0.50 <= crps_same <= 0.65  # E[|N(0,1)-y|] - 0.5 E[|X-X'|] = 1/sqrt(pi) ~ 0.564
    assert crps_shift > crps_same + 3.0

    ed_same = compute_2d_energy_distance(sim_2d[:400], real_in[:400])
    ed_shift = compute_2d_energy_distance(sim_2d[:400], real_shift[:400])
    assert ed_same < 0.25
    assert ed_shift > 2.5


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required for FP64 GPUCore check')
def test_centered_mc_and_translation_invariance() -> None:
    assert REPORT_PATH.is_file(), f'Missing report: {REPORT_PATH}'
    cal = json.loads(REPORT_PATH.read_text(encoding='utf-8'))['calibrated_params']
    mc = sample_v5_mc_params(cal, n_mc=64, seed=2026)

    # Exact flat nominal row 0
    assert mc['wave_amp'][0] == 0.0
    assert mc['slope_x'][0] == 0.0
    assert mc['slope_y'][0] == 0.0
    assert float(mc['wheel_mu'][0]) == float(cal['wheel_mu'])

    # Exact antithetic zero sample mean on linear Gaussian draws
    assert abs(float(mc['slope_x'][1:].mean())) < 1e-12
    assert abs(float(mc['slope_y'][1:].mean())) < 1e-12
    assert abs(float(mc['init_yaw_deg'][1:].mean())) < 1e-12
    assert abs(float(mc['bias_jitter_deg'][1:].mean())) < 1e-12

    # Short 0.3 s FP64 GPUCore translation-invariance + live tendon preload check
    x_nom = np.asarray(cal['params15'], dtype=np.float64)
    assert len(x_nom) == len(PARAM_NAMES) == 15
    hw = make_v5_base_hw(
        wheel_mu=float(x_nom[0]),
        wheel_mu_lat_ratio=float(x_nom[1]),
        wheel_rolling=float(x_nom[2]),
        wheel_clutch_drag_nm=float(x_nom[3]),
        wheel_patch_radius_m=float(x_nom[4]),
        yaw_kp=float(x_nom[5]),
        yaw_kd=float(x_nom[6]),
        yaw_torque_limit_nm=float(x_nom[7]),
        yaw_speed_limit_rad_s=float(x_nom[8]),
        servo_neutral_deg=float(x_nom[9]),
    )
    core = GPUCore(
        count=5, batch=2, dt=SIM_DT, device='cuda', dtype=torch.float64,
        ground_contact=True, plate_solver='fused_cuda', hardware=hw,
    )
    _reset_core_state(core, math.radians(float(x_nom[9])))
    _apply_uniform_params(core, np.repeat(x_nom[None, :], 2, axis=0), wave_amp=0.0, slope_y=0.0)
    core.wheel_pivot_mu = float(x_nom[0])

    shift_xy = torch.tensor([[0.0, 0.0], [0.37, -0.53]], device=core.device, dtype=core.dtype)
    core.x[..., 0].add_(shift_xy[:, 0:1])
    core.x[..., 1].add_(shift_xy[:, 1:2])

    core.advance_steps(int(round(0.25 / SIM_DT)))
    t_rest = float(core.tension[0].mean().item())
    assert t_rest > 1.5, f'Expected live tendon preload > 1.5 N, got {t_rest:.3f} N'

    servo = _BusServoChainV5(2, core.device, core.dtype, core.yaw_kp, core.yaw_kd, tau_s=FIXED_TAU_S)
    dphi = torch.deg2rad(torch.tensor([[0.0, 60.0, 120.0, 180.0]], device=core.device, dtype=core.dtype))
    phi = math.radians(float(x_nom[10])) + dphi
    amp = math.radians(30.0)
    w = 2.0 * math.pi * GAIT_FREQ_HZ
    sub = int(round(ENV_DT / SIM_DT))
    for k in range(30):
        core.yaw.copy_(servo.step(amp * torch.sin(w * (k * ENV_DT) + phi)))
        core.advance_steps(sub)

    p = core.x[:, MARKER_PLATE_OFFSET:10:2, :2] - shift_xy[:, None, :]
    max_diff = float((p[0] - p[1]).abs().max().item())
    assert max_diff < 1e-9, f'Expected <1e-9 m translation invariance, got {max_diff:.3e} m'


def test_v5_report_invariants() -> None:
    assert REPORT_PATH.is_file(), f'Missing report: {REPORT_PATH}'
    report = json.loads(REPORT_PATH.read_text(encoding='utf-8'))
    assert report['calibration_version'] == 'v5_2_true_dynamics_openloop_wood_board'
    assert report['provenance']['git_sha'] != 'unknown'
    assert len(report['provenance']['params_sha256']) == 16

    cal = report['calibrated_params']
    assert cal['wheel_pivot_mu'] == cal['wheel_mu']
    assert cal['wheel_mu_lat_ratio'] >= 0.85
    assert cal['rest_tendon_tension_n'] > 1.5
    assert cal['identifiability']['clamped_params'] == []

    for g in GAIT_ORDER:
        mg = report['metrics'][g]
        assert mg['n_mc_valid'] == 64
        for key in ('cov_2d_xy9_pct', 'cov_2d_y9_v_pct', 'cov_3d_xyh9_pct', 'energy_dist_xy9_m'):
            assert math.isfinite(float(mg[key]))
        for zk in ('v_fwd', 'yr', 'y9', 'h9'):
            assert abs(float(mg['mc_nom_z'][zk])) < 3.0, f'{g} mc_nom_z[{zk}]={mg["mc_nom_z"][zk]}'


# ---------------------------------------------------------------------------
# Canonical 6-segment integrated_head_v2 (2026-12-04) wood-board tests
# ---------------------------------------------------------------------------
V2_WOOD_REPORT_PATH = REPO_ROOT / 'runs' / 'v2_wood_sim2real' / 'calibration_report_v2_wood.json'


def test_v2_openloop_mirror_symmetry() -> None:
    from serpworm.sim2real.dynamics_v2 import B_L_UNIT_5_DEG, build_v2_openloop_command_params

    b0_oct, b0_nov, s_l, b_l = 0.15, 0.55, 1.15, -0.40
    f30 = build_v2_openloop_command_params('F30', b0_oct, b0_nov, s_l, b_l)
    f40 = build_v2_openloop_command_params('F40', b0_oct, b0_nov, s_l, b_l)
    l30 = build_v2_openloop_command_params('L30', b0_oct, b0_nov, s_l, b_l)
    r30 = build_v2_openloop_command_params('R30', b0_oct, b0_nov, s_l, b_l)

    assert f30['amp_deg'] == 30.0
    assert f40['amp_deg'] == 40.0
    for cmd in (f30, f40, l30, r30):
        assert cmd['dphi_deg'] == 60.0
        assert cmd['freq_hz'] == GAIT_FREQ_HZ
        assert cmd['ramp_s'] == 0.0
        assert cmd['amp3_deg'] == 0.0
        assert cmd['bias5_deg'].shape == (5,)

    assert np.allclose(f30['bias5_deg'], b0_oct)
    assert np.allclose(f40['bias5_deg'], b0_nov)
    assert np.allclose(l30['b_steer_deg'], s_l * B_L_UNIT_5_DEG + b_l)
    assert np.allclose(r30['b_steer_deg'], -l30['b_steer_deg'])
    assert np.allclose(0.5 * (l30['bias5_deg'] + r30['bias5_deg']), b0_nov)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required for integrated_head_v2 GPUCore check')
def test_v2_wood_equilibrium_and_live_preload() -> None:
    from flexgraph.engine.integrated_head_v2 import V2_MESH_DIR, _load_v2_assets
    from serpworm.sim2real.dynamics_v2 import (
        V2_ELS,
        V2_SIM_DT,
        _reset_v2_core_state,
        configure_v2_wood_core,
        make_v2_wood_base_hw,
    )

    manifest, _ = _load_v2_assets()
    hw = make_v2_wood_base_hw(servo_neutral_deg=102.0, manifest=manifest)
    core = GPUCore(
        count=6, batch=1, dt=V2_SIM_DT, device='cuda', dtype=torch.float64,
        ground_contact=True, plate_solver='fused_cuda', inputs_dir=V2_MESH_DIR,
        hardware=hw, elements_per_strip=V2_ELS,
    )
    configure_v2_wood_core(core, manifest, hw)
    _reset_v2_core_state(core, math.radians(102.0))
    core.advance_steps(int(round(0.25 / V2_SIM_DT)))

    assert not bool(core.failed.item())
    assert bool(core.caster_plate_mask[11].item())
    assert core.plate_has_wheel is not None
    assert core.plate_has_wheel[[0, 2, 4, 6, 8, 10, 11]].all()
    assert not core.plate_has_wheel[[1, 3, 5, 7, 9]].any()
    z_pl = core.x[0, :12, 2].cpu().numpy()
    assert np.all(np.isfinite(z_pl))
    assert float(np.ptp(z_pl)) < 0.015
    t_rest = float(core.tension[0].mean().item())
    assert t_rest > 0.2, f'Expected live V2 tendon preload > 0.2 N, got {t_rest:.3f} N'


def test_v2_mc_antithetic_centering() -> None:
    from serpworm.sim2real.dynamics_v2 import (
        V2_PARAM_BOUNDS_HI,
        V2_PARAM_BOUNDS_LO,
        V2_PARAM_SEED_INIT,
        sample_v2_mc_params,
    )

    cal_stub = {'params15': V2_PARAM_SEED_INIT.tolist()}
    mc = sample_v2_mc_params(cal_stub, n_mc=64, seed=2026)
    assert mc['wave_amp'][0] == 0.0
    assert mc['slope_x'][0] == 0.0
    assert mc['slope_y'][0] == 0.0
    assert float(mc['wheel_mu'][0]) == float(V2_PARAM_SEED_INIT[0])
    assert mc['plate_masses'].shape == (65, 12)
    assert mc['bias_jitter_deg'].shape == (65, 5)
    assert abs(float(mc['slope_x'][1:].mean())) < 1e-12
    assert abs(float(mc['slope_y'][1:].mean())) < 1e-12
    assert abs(float(mc['init_yaw_deg'][1:].mean())) < 1e-12
    assert abs(float(mc['bias_jitter_deg'][1:].mean())) < 1e-12

    # Ensure zero asymmetric clipping anywhere across [V2_PARAM_BOUNDS_LO, V2_PARAM_BOUNDS_HI]
    checked_keys = (
        'wheel_mu', 'mu_lat_ratio', 'wheel_rolling', 'clutch_drag_nm', 'patch_radius_m',
        'yaw_kp', 'yaw_kd', 'yaw_tlim', 'yaw_slim', 'servo_neutral_deg',
    )
    for bound_vec in (V2_PARAM_BOUNDS_LO, V2_PARAM_BOUNDS_HI):
        mc_b = sample_v2_mc_params({'params15': bound_vec.tolist()}, n_mc=64, seed=2027)
        for k in checked_keys:
            err = abs(float(mc_b[k][1:].mean()) - float(mc_b[k][0]))
            assert err < 1e-9, f'Asymmetric MC clipping on {k} at bound: mean={mc_b[k][1:].mean()}, nom={mc_b[k][0]}'


def test_v2_wood_report_invariants() -> None:
    if not V2_WOOD_REPORT_PATH.is_file():
        pytest.skip(f'V2 wood report missing: {V2_WOOD_REPORT_PATH}')
    report = json.loads(V2_WOOD_REPORT_PATH.read_text(encoding='utf-8'))
    assert report['robot_model'] == 'integrated_head_v2'
    assert report['num_segments'] == 6
    assert report['provenance']['git_sha'] != 'unknown'
    assert report['summary_4gait']['max_abs_mc_nom_z'] < 2.2
    cal = report['calibrated_params']
    assert cal['wheel_pivot_mu'] == cal['wheel_mu']
    assert cal['rest_tendon_tension_n'] > 0.1
    assert cal['identifiability']['jacobian_cond'] < 800.0
    assert len(cal['identifiability']['clamped_params']) == 0
    assert report['metrics']['R30']['mc_yr_mean'] > 0.0
    assert report['metrics']['L30']['mc_yr_mean'] < 0.0
    for g in GAIT_ORDER:
        assert report['metrics'][g]['n_mc_valid'] == 64
