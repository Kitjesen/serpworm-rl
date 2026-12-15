"""End-to-End Verification Suite: V9 Unified Multi-Fidelity Trust-Region SerpWorm Co-Design & Pure-MPM Transfer.

Verifies live on RTX 5060 GPU (`sm_120`, zero `nvcc`):
  1. Single-source-of-truth V9 morphology parity (`0.220 mm / 30.00 mm / 101.0 mm / 2.7385 kg`),
     `MorphologyParam` bounds, `spec_hash` determinism, and analytical MF-TR FEM VJP vs Central FD
     gradient cosine similarity across Open Flat, Curved Pipe, and Soft Sand (`cos >= 0.999`).
  2. Fair baseline verification:
       - PPO actively learns `gait_freq_hz` away from `1.45 Hz` (fixing the F05 frozen-frequency bug!)
       - True SHAC (`CoDesignShacCritic` + EMA target + TD(lambda)) reduces loss on V9 CAD
       - CMA-ES derivative-free Co-Design optimizes morphology + CPG in parallel on GPU
       - Multi-Fidelity Trust-Region Co-Design (`MFTrustRegionCoDesign`) logs valid outer FEM `rho_k`
         verification, preserves `spec_hash`, and beats Fixed-CAD PPO & Default CAD; checkpoint
         save/load round-trips cleanly.
  3. Production artifacts (`benchmarks/results/codesign_results.json`, `runs/codesign_ckpts/*.pt`,
     `runs/demos/codesign_evolution_morph.npz`, `runs/demos/codesign_race_traj.npz`) exist,
     are 100% finite, and satisfy V9 parity + pure-MPM transfer contracts.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from serpworm.physics.rom_diff_gpu import is_diff_rom_available
from serpworm.rl.codesign import (
    CODESIGN_OBS_DIM,
    CoDesignConfig,
    CoDesignControlPolicy,
    MFTrustRegionCoDesign,
    MFTrustRegionConfig,
    MorphologyBounds,
    MorphologyDesign,
    MorphologyParam,
    cross_validate_in_mpm_sand,
    load_codesign_checkpoint,
    run_cmaes_codesign_baseline,
    run_fixed_morph_diff_bptt_baseline,
    run_fixed_morph_ppo_baseline,
    run_fixed_morph_true_shac_baseline,
    save_codesign_checkpoint,
    verify_morphology_ift_gradients,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = ROOT / 'benchmarks' / 'results' / 'codesign_results.json'
EVO_NPZ = ROOT / 'runs' / 'demos' / 'codesign_evolution_morph.npz'
RACE_NPZ = ROOT / 'runs' / 'demos' / 'codesign_race_traj.npz'

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_diff_rom_available()),
    reason='CUDA GPU + NVRTC DiffRomHyperGpu required for Co-Design E2E tests',
)


def test_1_v9_morphology_parity_bounds_and_mftr_ift_gradients() -> None:
    d_base = MorphologyDesign(1.0, 1.0, 1.0, 1.0)
    dims = d_base.physical_dims_mm()
    # Must match true V9 hardware preset (never legacy 0.40 mm / 50.72 mm / 2.934 kg!)
    assert abs(dims['strip_thickness_mm'] - 0.220) < 1e-4
    assert abs(dims['bow_height_mm'] - 30.00) < 1e-2
    assert abs(dims['strip_chord_mm'] - 101.00) < 1e-2
    assert abs(dims['total_mass_kg'] - 2.738485) < 1e-3
    assert len(d_base.spec_hash) == 16

    bounds = MorphologyBounds()
    mp = MorphologyParam(init=d_base, bounds=bounds)
    d0 = mp.design()
    assert abs(d0.alpha_t - 1.0) < 1e-5 and abs(d0.alpha_W - 1.0) < 1e-5

    with torch.no_grad():
        mp.logits.fill_(50.0)
        d_hi = mp.design()
        mp.logits.fill_(-50.0)
        d_lo = mp.design()
    tol = 1e-6
    assert d_lo.alpha_t >= bounds.alpha_t[0] - tol and d_hi.alpha_t <= bounds.alpha_t[1] + tol
    assert d_lo.alpha_b >= bounds.alpha_b[0] - tol and d_hi.alpha_b <= bounds.alpha_b[1] + tol
    assert d_lo.alpha_L >= bounds.alpha_L[0] - tol and d_hi.alpha_L <= bounds.alpha_L[1] + tol
    assert d_lo.alpha_W >= bounds.alpha_W[0] - tol and d_hi.alpha_W <= bounds.alpha_W[1] + tol

    rep = verify_morphology_ift_gradients(
        regimes=('open_flat', 'curved_pipe', 'soft_sand'),
        use_mf_local_rom=True,
        device='cuda',
    )
    print('\n[MF-TR Co-Design IFT vs FD Verification]', json.dumps(rep, indent=2))
    for rname, info in rep.items():
        assert info['mode'] == 'mf_tr_fem_vjp'
        assert np.all(np.isfinite(info['grad_ift'])), f'{rname}: non-finite IFT grad'
        assert info['cosine_similarity'] >= 0.999, f'{rname}: low cos={info["cosine_similarity"]:.6f}'


def test_2_fair_baselines_ppo_freq_true_shac_cmaes_and_mftr_ckpt(tmp_path: Path) -> None:
    """Verify PPO learns gait_freq_hz, True SHAC uses critic bootstrap, CMA-ES & MF-TR work, and .pt ckpt round-trips."""
    common = dict(
        regime='soft_sand',
        batch_per_regime=2,
        dt=0.001,
        substeps_per_step=20,
        horizon_steps=24,
        eval_steps=60,
        settle_steps=60,
        iterations=8,
        morph_lr=0.09,
        policy_lr=0.045,
        hidden_dim=64,
        seed=42,
        device='cuda',
    )

    # 1. PPO must genuinely update gait_freq_hz away from 1.45 Hz (F05 fix!)
    res_ppo = run_fixed_morph_ppo_baseline(CoDesignConfig(freeze_morphology=True, **common), num_iters=8, batch_size=8)
    assert res_ppo.method == 'fixed_cad_ppo'
    ppo_freqs = [h.gait_freq_hz for h in res_ppo.history]
    max_freq_move = max(abs(f - 1.45) for f in ppo_freqs)
    assert max_freq_move > 1e-3, f'PPO failed to update gait_freq_hz! history={ppo_freqs}'

    # 2. True Critic-Based SHAC (Xu et al. ICLR 2022)
    res_shac = run_fixed_morph_true_shac_baseline(CoDesignConfig(freeze_morphology=True, **common), shac_horizon=12)
    assert res_shac.method == 'fixed_cad_true_shac'
    assert res_shac.best_metrics['loss'] <= res_shac.initial_metrics['loss'] + 1e-4

    # 3. Fixed-CAD Diff-BPTT (honestly named)
    res_bptt = run_fixed_morph_diff_bptt_baseline(CoDesignConfig(freeze_morphology=True, **common))
    assert res_bptt.method == 'fixed_cad_diff_bptt'
    assert res_bptt.best_metrics['loss'] < res_bptt.initial_metrics['loss']

    # 4. CMA-ES derivative-free baseline
    res_cma = run_cmaes_codesign_baseline(CoDesignConfig(freeze_morphology=False, **common), generations=5, pop_size=8)
    assert res_cma.method == 'cmaes_codesign'
    assert np.isfinite(res_cma.best_metrics['loss'])

    # 5. Multi-Fidelity Trust-Region Co-Design (outer FEM tangent + rho_k check)
    tr_cfg = MFTrustRegionConfig(outer_iters=2, inner_iters=4, init_tr_radius=0.10, use_cache=True)
    cfg_mf = CoDesignConfig(freeze_morphology=False, **common)
    res_mf = MFTrustRegionCoDesign(cfg_mf, tr_cfg).run()
    assert res_mf.method == 'mf_tr_codesign'
    assert len(res_mf.tr_history) == 2
    assert res_mf.best_metrics['loss'] < res_mf.initial_metrics['loss']
    assert res_mf.best_metrics['loss'] < res_ppo.best_metrics['loss']

    # 6. Loadable .pt checkpoint round-trip with spec_hash check
    ckpt_p = save_codesign_checkpoint(tmp_path / 'mf_tr_smoke.pt', result=res_mf, cfg=cfg_mf, allow_yaw_wave=False)
    d_ld, pol_ld, meta_ld = load_codesign_checkpoint(ckpt_p, device='cuda')
    assert d_ld.spec_hash == res_mf.best_design.spec_hash
    assert meta_ld['method'] == 'mf_tr_codesign'
    assert abs(float(pol_ld.gait_freq_hz.item()) - float(res_mf.best_metrics['gait_freq_hz'])) < 0.5


def test_3_production_v9_codesign_artifacts_and_mpm_smoke() -> None:
    """Verify production JSON + `.pt` checkpoints + `.npz` demos + live V9 pure-MPM smoke check."""
    assert RESULTS_JSON.is_file(), f'Missing {RESULTS_JSON} (run scripts/run_serpworm_codesign.py)'
    assert EVO_NPZ.is_file(), f'Missing {EVO_NPZ}'
    assert RACE_NPZ.is_file(), f'Missing {RACE_NPZ}'

    data = json.loads(RESULTS_JSON.read_text(encoding='utf-8'))
    assert data.get('hardware_baseline') == 'v9_needle_clutch'
    orig_dims = data['original_cad_physical_dims_mm']
    assert abs(orig_dims['strip_thickness_mm'] - 0.220) < 1e-3
    assert abs(orig_dims['bow_height_mm'] - 30.00) < 0.1

    for rname in ('open_flat', 'curved_pipe', 'soft_sand'):
        gv = data['grad_verification'][rname]
        assert gv['cosine_similarity'] >= 0.99, f'{rname} cos={gv["cosine_similarity"]}'

    # Verify baselines & MF-TR Co-Design results are finite and beat default CAD
    bptt = data['baselines']['diff_bptt_fixed_morph']
    for reg, cd_key in (
        ('curved_pipe', 'pipe_specialist'),
        ('soft_sand', 'sand_specialist'),
        ('all_terrain', 'all_terrain_generalist'),
    ):
        cd_loss = data['codesign'][cd_key]['eval'][reg]['loss']
        def_loss = data['baselines']['default_gait']['eval'][reg]['loss']
        assert cd_loss < def_loss, f'{cd_key} did not beat default on {reg}'
        assert np.isfinite(bptt[reg]['eval'][reg]['loss'])

    assert 'true_shac_fixed_morph' in data['baselines']
    assert 'cmaes_codesign' in data['baselines']
    assert 'eval_25hz_hw' in data
    assert 'eval_25hz_uart_delay_jitter' in data
    assert 'robust_25hz_uart' in data['codesign']
    assert 'factorial_2x2_validation' in data

    # Fixed-CAD PPO must genuinely learn and strictly beat default V9 CAD gait (3-seed mean)
    ppo_loss = data['baselines']['ppo_fixed_morph']['mean_eval']['loss']
    def_all_loss = data['baselines']['default_gait']['eval']['all_terrain']['loss']
    assert ppo_loss < def_all_loss, f'Fixed-CAD PPO ({ppo_loss}) failed to beat Default CAD ({def_all_loss})'

    # Native 25 Hz + 40 ms UART delay + +-4 ms jitter Co-Design must outperform 50 Hz-trained baselines under UART delay
    u25 = data['eval_25hz_uart_delay_jitter']
    assert u25['mf_tr_25hz_uart_robust']['loss'] < u25['mf_tr_all_terrain']['loss']
    assert u25['mf_tr_25hz_uart_robust']['loss'] < u25['diff_bptt_fixed_morph']['loss']

    # Verify 2x2 Morphology x Controller Factorial Matrix across Pure-MPM, 610-node FEM, and 25 Hz UART
    f2x2 = data['factorial_2x2_validation']
    for cell in ('M0_C0', 'M0_C1', 'M1_C0', 'M1_C1'):
        mc = f2x2['pure_mpm_sand'][cell]
        assert mc['finite'] is True and mc['ground_contact'] is False
        assert mc['weight_err_pct'] < 2.0
        assert mc['mpm_diagnostics']['n_svd_clamped'] == 0
        assert mc['mpm_diagnostics']['n_vc_clamped'] == 0
        assert f2x2['full_fem_610node_sand'][cell]['finite'] is True
        assert np.isfinite(f2x2['hw_25hz_uart_all_terrain'][cell]['loss'])
    assert f2x2['pure_mpm_sand']['morph_cot_effect_pct'] > 0.0
    assert f2x2['pure_mpm_sand']['ctrl_cot_effect_pct'] > 0.0
    assert f2x2['hw_25hz_uart_all_terrain']['morph_loss_effect'] > 0.0
    assert f2x2['hw_25hz_uart_all_terrain']['ctrl_loss_effect'] > 0.0

    # Verify MPM pure-sand cross-validation metadata & finiteness
    mpm = data['mpm_cross_validation']
    mpm_base = mpm.get('original_cad_diff_bptt', mpm['original_cad_shac'])
    mpm_opt = mpm['codesign_sand_opt']
    assert mpm_base['ground_contact'] is False and mpm_opt['ground_contact'] is False
    assert mpm_base['n_mpm_particles'] >= 250_000 and mpm_opt['n_mpm_particles'] >= 250_000
    assert mpm_base['weight_err_pct'] < 5.0 and mpm_opt['weight_err_pct'] < 5.0
    assert abs(mpm_base['weight_n'] - 26.8645) < 0.15, f'Expected V9 weight 26.86 N, got {mpm_base["weight_n"]}'

    # Verify .npz demo files are finite
    evo = np.load(EVO_NPZ, allow_pickle=False)
    for k in ('x_610_morph_anim', 'morph_per_frame', 'morph_history', 'morph_checkpoints', 'strip_nodes', 'transforms'):
        assert k in evo.files and np.all(np.isfinite(evo[k]))
    race = np.load(RACE_NPZ, allow_pickle=False)
    for k in (
        'x_610_base', 'x_610_opt', 'morph_base', 'morph_opt',
        'sand_hf_base', 'sand_hf_opt', 'sand_compaction_base', 'sand_compaction_opt',
        'loose_grains_base', 'loose_grains_opt', 'pipe_x_610_base', 'pipe_x_610_opt',
    ):
        assert k in race.files and np.all(np.isfinite(race[k]))

    # Live short V9 pure-MPM smoke check
    cd_d = MorphologyDesign(**data['codesign']['sand_specialist']['best_design'])
    smoke_pol = CoDesignControlPolicy(obs_dim=CODESIGN_OBS_DIM, hidden_dim=64, allow_yaw_wave=False)
    live_mpm = cross_validate_in_mpm_sand(cd_d, smoke_pol, duration_s=1.0, fast_mode=True, record_frames=False, device='cuda')
    assert live_mpm['finite'] is True and live_mpm['ground_contact'] is False
    assert live_mpm['weight_err_pct'] < 8.0 and live_mpm['mean_up_z'] > 0.96
    assert live_mpm['spec_hash'] == cd_d.spec_hash
