"""Multi-Fidelity Trust-Region SerpWorm Morphology + Control Co-Design Benchmark & Demo Exporter.

Runs the complete, Codex-audited, strictly-fair multi-regime Co-Design benchmark on RTX 5060 GPU
relative to the canonical V9 hardware baseline (`0.220 mm / 30.00 mm / 101.0 mm / 123.52 mm`,
asymmetric 10-plate mass `2.7385 kg` / `26.8645 N`, `SerpWormMorphologySpec`):
  1. Analytical MF-TR FEM directional VJP vs Central FD gradient verification across 3 regimes.
  2. Multi-seed (`seeds=42,43,44`) strictly fair All-Terrain comparison on unified objective &
     real non-smooth hardware evaluator (`servo_deadband` + `yaw_static_friction` restored,
     exact `eval_pipe_arc_progress_torch`, exact crank tendon + yaw shaft work):
       - Baseline 1: Original V9 CAD `(1,1,1,1)` + Default Peristaltic Gait
       - Baseline 2: Original V9 CAD `(1,1,1,1)` + Control-Only PPO (live `freq_logit` learning)
       - Baseline 3: Original V9 CAD `(1,1,1,1)` + Control-Only True SHAC (Critic + EMA + TD(lambda))
       - Baseline 4: Original V9 CAD `(1,1,1,1)` + Control-Only Diff-BPTT (no critic)
       - Baseline 5: Derivative-Free CMA-ES Morphology + CPG Co-Design
       - Proposed : Multi-Fidelity Trust-Region Co-Design (`MFTrustRegionCoDesign`)
     plus Pipe Specialist & Sand Specialist, saving loadable `.pt` checkpoints under `runs/codesign_ckpts/`.
  3. 25 Hz real-hardware-aligned evaluation (`substeps_per_step=40`, matching 115200 bps wire budget).
  4. Independent 610-node FP64 Corotational Beam FEM (`GPUCore`) closed-loop verification.
  5. Independent zero-shot 100% pure-MPM Klár-2016 sand cross-validation (`ground_contact=False`)
     comparing V9 CAD + Diff-BPTT vs MF-TR Co-Design Sand Specialist.
  6. Exports `benchmarks/results/codesign_results.json`, `runs/demos/codesign_evolution_morph.npz`,
     and `runs/demos/codesign_race_traj.npz`.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from flexgraph.engine.serpworm_deformable import _load_serpworm_topology
from serpworm.rl.codesign import (
    CODESIGN_OBS_DIM,
    CoDesignConfig,
    CoDesignControlPolicy,
    CoDesignResult,
    MFTrustRegionCoDesign,
    MFTrustRegionConfig,
    MorphologyBounds,
    MorphologyDesign,
    assemble_diff_params_10,
    build_morph_state0_diff,
    build_regime_sim,
    compute_codesign_obs,
    cross_validate_in_mpm_sand,
    evaluate_design_exact_fem,
    load_codesign_checkpoint,
    reconstruct_morph_x610,
    rollout_with_aux,
    run_cmaes_codesign_baseline,
    run_fixed_morph_diff_bptt_baseline,
    run_fixed_morph_ppo_baseline,
    run_fixed_morph_true_shac_baseline,
    save_codesign_checkpoint,
    verify_morphology_ift_gradients,
    verify_morphology_in_full_fem,
)


def _eval_policy_all_regimes_exact(
    design: MorphologyDesign,
    policy_state: dict[str, torch.Tensor],
    *,
    cfg_ref: CoDesignConfig,
    allow_yaw_wave: bool = True,
    substeps_per_step: int | None = None,
    n_steps: int | None = None,
    obs_delay_ticks: int | None = None,
    jitter_substeps: int | None = None,
    device: str = 'cuda',
) -> dict[str, dict[str, float]]:
    """Deterministic exact-FEM evaluation across all 3 regimes + average (real HW deadband & stiction)."""
    dev = torch.device(device)
    pol = CoDesignControlPolicy(
        obs_dim=CODESIGN_OBS_DIM,
        hidden_dim=cfg_ref.hidden_dim,
        allow_yaw_wave=allow_yaw_wave,
    ).to(dev)
    pol.load_state_dict({k: v.to(dev) for k, v in policy_state.items()})
    pol.eval()

    agg, per_reg = evaluate_design_exact_fem(
        design,
        pol,
        regimes=('open_flat', 'curved_pipe', 'soft_sand'),
        cfg=cfg_ref,
        n_steps=n_steps,
        substeps_per_step=substeps_per_step,
        obs_delay_ticks=obs_delay_ticks,
        jitter_substeps=jitter_substeps,
        smooth_ift=False,
        device=dev,
    )
    out = dict(per_reg)
    out['all_terrain'] = agg
    return out


def _aggregate_seed_runs(
    runs: list[tuple[CoDesignResult, dict[str, dict[str, float]]]],
    *,
    primary_regime: str,
) -> dict[str, Any]:
    """Compute multi-seed mean ± std over eval metrics and convergence histories."""
    eval_keys = list(runs[0][1][primary_regime].keys())
    mean_eval: dict[str, float] = {}
    std_eval: dict[str, float] = {}
    for k in eval_keys:
        vals = [float(ev[primary_regime][k]) for _, ev in runs]
        mean_eval[k] = float(np.mean(vals))
        std_eval[k] = float(np.std(vals, ddof=0))

    # Convergence curves aligned by iteration index
    min_len = min(len(res.history) for res, _ in runs)
    iters = [int(runs[0][0].history[i].iteration) for i in range(min_len)]
    objs = np.array([[-res.history[i].loss for i in range(min_len)] for res, _ in runs], dtype=np.float64)
    sim_steps = np.array([[res.history[i].sim_steps for i in range(min_len)] for res, _ in runs], dtype=np.float64)
    elapsed = np.array([[res.history[i].elapsed_s for i in range(min_len)] for res, _ in runs], dtype=np.float64)

    best_idx = int(np.argmin([ev[primary_regime]['loss'] for _, ev in runs]))
    best_res, best_ev = runs[best_idx]
    return {
        'n_seeds': len(runs),
        'seeds_best_idx': best_idx,
        'mean_eval': mean_eval,
        'std_eval': std_eval,
        'curve': {
            'iteration': iters,
            'objective_mean': [round(float(v), 5) for v in objs.mean(axis=0)],
            'objective_std': [round(float(v), 5) for v in objs.std(axis=0, ddof=0)],
            'sim_steps_mean': [int(round(float(v))) for v in sim_steps.mean(axis=0)],
            'elapsed_s_mean': [round(float(v), 3) for v in elapsed.mean(axis=0)],
        },
        'per_seed': [
            {
                'design': res.best_design.as_dict(),
                'spec_hash': res.best_design.spec_hash,
                'eval': ev[primary_regime],
                'elapsed_s': round(float(res.elapsed_s), 2),
                'total_sim_steps': int(res.total_sim_steps),
                'gait_freq_hz': float(ev[primary_regime]['gait_freq_hz']),
            }
            for res, ev in runs
        ],
        **best_res.to_summary_dict(),
        'eval': best_ev,
    }


def _record_evolution_morph_npz(
    out_path: Path,
    *,
    sand_res: CoDesignResult,
    pipe_res: CoDesignResult,
    gen_res: CoDesignResult,
    fps: int = 30,
    anim_duration_s: float = 4.0,
    device: str = 'cuda',
) -> dict[str, Any]:
    """Export ``runs/demos/codesign_evolution_morph.npz`` for Act 1 live morphing showcase."""
    topo = _load_serpworm_topology()
    dev = torch.device(device)
    strip_nodes_t = torch.tensor(topo['strip_nodes'], device=dev, dtype=torch.int32)
    hero_res = sand_res
    hist = hero_res.history
    morph_hist = np.array(
        [[h.alpha_t, h.alpha_b, h.alpha_L, h.alpha_W] for h in hist],
        dtype=np.float32,
    )
    n_frames = int(round(anim_duration_s * fps))
    sim = build_regime_sim('open_flat', batch=1, dt=0.001, device=dev, smooth_ift=False, crank_work_mode=True)
    pol = CoDesignControlPolicy(obs_dim=CODESIGN_OBS_DIM, hidden_dim=64, allow_yaw_wave=False).to(dev)
    pol.load_state_dict({k: v.to(dev) for k, v in hero_res.policy_state.items()})
    pol.eval()

    sv_min = float(sim.hardware.servo_min_rad) + 0.03
    sv_max = float(sim.hardware.servo_max_rad) - 0.03
    sv_neutral = float(sim.hardware.servo_neutral_rad)
    sv_half_span = 0.5 * (sv_max - sv_min)
    yaw_limit = float(sim.hardware.yaw_action_limit_rad) * 0.90
    freq_hz = float(pol.gait_freq_hz.item())

    m_start = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    m_end = np.array(hero_res.best_design.as_list(), dtype=np.float32)
    x610_anim: list[np.ndarray] = []
    morph_per_frame = np.zeros((n_frames, 4), dtype=np.float32)

    with torch.no_grad():
        sub_per_frame = max(1, int(round((1.0 / float(fps)) / sim.dt)))
        dt_f = sub_per_frame * sim.dt
        phase = torch.zeros((1,), device=dev, dtype=torch.float32)

        for fi in range(n_frames):
            t_s = fi / float(fps)
            u = min(1.0, max(0.0, (t_s - 0.5) / 2.6))
            s = u * u * (3.0 - 2.0 * u)
            m_cur_np = (1.0 - s) * m_start + s * m_end
            morph_per_frame[fi] = m_cur_np
            m_cur = MorphologyDesign(*[float(v) for v in m_cur_np])
            m_t = m_cur.to_tensor(dev)
            dp10 = assemble_diff_params_10(sim, m_t)

            st = build_morph_state0_diff(sim, m_t, settle_steps=0, diff_params=dp10)
            obs = compute_codesign_obs(
                st, phase,
                servo_neutral=sv_neutral, servo_half_span=sv_half_span,
                yaw_limit=yaw_limit, l_rest_eff=float(sim.rom.L_rest) * m_cur.alpha_L,
            )
            act, _ = pol(obs, phase, ramp=1.0)
            sv_cmd = (sv_neutral + sv_half_span * act[:, :10]).clamp(sv_min, sv_max)
            yw_cmd = torch.zeros((1, 4), device=dev, dtype=torch.float32)
            _, _, _, st_flex, _ = rollout_with_aux(
                sim, st, sv_cmd[:, None, :], yw_cmd[:, None, :], dp10, substeps_per_step=60,
            )
            x10 = st_flex.x.clone()
            x10[:, :, 0] -= x10[:, :, 0].mean(dim=1, keepdim=True)
            x10[:, :, 1] -= x10[:, :, 1].mean(dim=1, keepdim=True)
            x610 = reconstruct_morph_x610(x10, sim, strip_nodes_t, m_cur, bow0_base=None, z_floor_clamp=0.004)
            x610_anim.append(x610[0].cpu().numpy().astype(np.float32))
            phase = phase + (2.0 * math.pi * dt_f) * freq_hz

        ckpt_iters = sorted(hero_res.checkpoint_designs.keys())
        if len(ckpt_iters) < 2:
            ckpt_iters = [0, int(hero_res.history[-1].iteration)]
            ckpt_map = {0: MorphologyDesign(), ckpt_iters[-1]: hero_res.best_design}
        else:
            ckpt_map = hero_res.checkpoint_designs
        morph_ckpts = np.array([ckpt_map[k].as_list() for k in ckpt_iters], dtype=np.float32)
        n_cyc = 36
        x610_ckpts = np.zeros((len(ckpt_iters), n_cyc, 610, 7), dtype=np.float32)
        for ci, k_it in enumerate(ckpt_iters):
            mc = ckpt_map[k_it]
            m_t = mc.to_tensor(dev)
            dp10 = assemble_diff_params_10(sim, m_t)
            st_c = build_morph_state0_diff(sim, m_t, settle_steps=80, diff_params=dp10)
            ph_c = torch.zeros((1,), device=dev, dtype=torch.float32)
            for fi in range(n_cyc):
                obs = compute_codesign_obs(
                    st_c, ph_c,
                    servo_neutral=sv_neutral, servo_half_span=sv_half_span,
                    yaw_limit=yaw_limit, l_rest_eff=float(sim.rom.L_rest) * mc.alpha_L,
                )
                act, _ = pol(obs, ph_c, ramp=1.0)
                sv_cmd = (sv_neutral + sv_half_span * act[:, :10]).clamp(sv_min, sv_max)
                yw_cmd = torch.zeros((1, 4), device=dev, dtype=torch.float32)
                _, _, _, st_c, _ = rollout_with_aux(
                    sim, st_c, sv_cmd[:, None, :], yw_cmd[:, None, :], dp10, substeps_per_step=sub_per_frame,
                )
                x10 = st_c.x.clone()
                x10[:, :, 0] -= x10[:, :, 0].mean(dim=1, keepdim=True)
                x10[:, :, 1] -= x10[:, :, 1].mean(dim=1, keepdim=True)
                x610_ckpts[ci, fi] = reconstruct_morph_x610(
                    x10, sim, strip_nodes_t, mc, bow0_base=None, z_floor_clamp=0.004,
                )[0].cpu().numpy()
                ph_c = ph_c + (2.0 * math.pi / float(n_cyc))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    specialists = {
        'original': MorphologyDesign(1.0, 1.0, 1.0, 1.0).as_dict(),
        'pipe_specialist': pipe_res.best_design.as_dict(),
        'sand_specialist': sand_res.best_design.as_dict(),
        'all_terrain_generalist': gen_res.best_design.as_dict(),
    }
    np.savez_compressed(
        out_path,
        fps=np.int32(fps),
        morph_history=morph_hist,
        checkpoint_iters=np.array(ckpt_iters, dtype=np.int32),
        morph_checkpoints=morph_ckpts,
        x_610_checkpoints=x610_ckpts,
        x_610_morph_anim=np.stack(x610_anim, axis=0),
        morph_per_frame=morph_per_frame,
        morph_start=m_start,
        morph_end=m_end,
        strip_nodes=topo['strip_nodes'],
        transforms=topo['transforms'],
        anchors=topo['anchors'],
        guides=topo['guides'],
        wheel_mounts=topo['wheel_mounts'],
        mounts=topo['mounts'],
        bow0_base=np.float32(0.030),
        L_rest_base=np.float32(sim.rom.L_rest),
        specialists_json=json.dumps(specialists),
    )
    return {
        'path': str(out_path),
        'bytes': int(out_path.stat().st_size),
        'anim_frames': n_frames,
        'checkpoint_iters': ckpt_iters,
    }


def _record_curved_pipe_race_frames(
    design_base: MorphologyDesign,
    pol_base_state: dict[str, torch.Tensor],
    design_opt: MorphologyDesign,
    pol_opt_state: dict[str, torch.Tensor],
    *,
    duration_s: float = 6.0,
    fps: int = 30,
    device: str = 'cuda',
) -> dict[str, Any]:
    """Record synchronized curved-pipe 610-node trajectories using exact FEM-fitted ROM per morphology."""
    topo = _load_serpworm_topology()
    dev = torch.device(device)
    strip_nodes_t = torch.tensor(topo['strip_nodes'], device=dev, dtype=torch.int32)
    n_frames = int(round(duration_s * fps))

    def _roll(morph: MorphologyDesign, pstate: dict[str, torch.Tensor]) -> tuple[np.ndarray, np.ndarray]:
        hw = morph.to_hardware_config(terrain='hard', smooth_ift=False)
        sim = build_regime_sim('curved_pipe', batch=1, dt=0.001, device=dev, hardware=hw, smooth_ift=False, crank_work_mode=True)
        sub_per_frame = max(1, int(round((1.0 / float(fps)) / sim.dt)))
        dt_f = sub_per_frame * sim.dt
        sv_min = float(sim.hardware.servo_min_rad) + 0.03
        sv_max = float(sim.hardware.servo_max_rad) - 0.03
        sv_neutral = float(sim.hardware.servo_neutral_rad)
        sv_half_span = 0.5 * (sv_max - sv_min)
        yaw_limit = float(sim.hardware.yaw_action_limit_rad) * 0.90
        sv_step_cap = 1.0 * float(sim.servo_speed_limit_val) * dt_f

        pol = CoDesignControlPolicy(obs_dim=CODESIGN_OBS_DIM, hidden_dim=64, allow_yaw_wave=True).to(dev)
        pol.load_state_dict({k: v.to(dev) for k, v in pstate.items()})
        pol.eval()
        unit_m = torch.ones((4,), device=dev, dtype=torch.float32)
        dp10 = assemble_diff_params_10(sim, unit_m)
        st = build_morph_state0_diff(sim, unit_m, settle_steps=100, diff_params=dp10)
        ph = torch.zeros((1,), device=dev, dtype=torch.float32)
        freq = float(pol.gait_freq_hz.item())
        frames = np.zeros((n_frames, 610, 7), dtype=np.float32)
        with torch.no_grad():
            for fi in range(n_frames):
                frames[fi] = reconstruct_morph_x610(
                    st.x, sim, strip_nodes_t, morph, bow0_base=None, z_floor_clamp=0.004,
                )[0].cpu().numpy()
                u_r = min(1.0, (fi * dt_f) / 0.25)
                ramp = u_r * u_r * (3.0 - 2.0 * u_r)
                obs = compute_codesign_obs(
                    st, ph,
                    servo_neutral=sv_neutral, servo_half_span=sv_half_span,
                    yaw_limit=yaw_limit, l_rest_eff=float(sim.rom.L_rest),
                )
                act, _ = pol(obs, ph, ramp=ramp)
                sv_t = (sv_neutral + sv_half_span * act[:, :10]).clamp(sv_min, sv_max)
                d_sv = sv_step_cap * torch.tanh((sv_t - st.servo) / max(sv_step_cap, 1e-4))
                sv_cmd = (st.servo + d_sv).clamp(sv_min, sv_max)
                yw_cmd = yaw_limit * act[:, 10:]
                _, _, _, st, _ = rollout_with_aux(
                    sim, st, sv_cmd[:, None, :], yw_cmd[:, None, :], dp10, substeps_per_step=sub_per_frame,
                )
                ph = ph + (2.0 * math.pi * dt_f) * freq
        return frames, sim.pipe_cfg[0].detach().cpu().numpy().astype(np.float32)

    fr_base, pipe_cfg_np = _roll(design_base, pol_base_state)
    fr_opt, _ = _roll(design_opt, pol_opt_state)
    return {
        'pipe_x_610_base': fr_base,
        'pipe_x_610_opt': fr_opt,
        'pipe_morph_opt': np.array(design_opt.as_list(), dtype=np.float32),
        'pipe_cfg': pipe_cfg_np,
    }


def run_full_codesign_benchmark(
    *,
    iterations: int = 36,
    outer_iters: int = 4,
    inner_iters: int = 9,
    ppo_iters: int = 36,
    cmaes_gens: int = 24,
    seeds: tuple[int, ...] = (42, 43, 44),
    horizon_steps: int = 45,
    eval_steps: int = 100,
    mpm_duration_s: float = 6.5,
    fast_mpm: bool = False,
    run_full_fem: bool = True,
    reuse_baselines: bool = False,
    out_json: Path = Path('benchmarks/results/codesign_results.json'),
    out_evo_npz: Path = Path('runs/demos/codesign_evolution_morph.npz'),
    out_race_npz: Path = Path('runs/demos/codesign_race_traj.npz'),
    ckpt_dir: Path = Path('runs/codesign_ckpts'),
    device: str = 'cuda',
) -> dict[str, Any]:
    """Execute the complete Codex-audited Multi-Fidelity Trust-Region Co-Design benchmark."""
    t_all = time.perf_counter()
    orig_design = MorphologyDesign(1.0, 1.0, 1.0, 1.0)
    bounds = MorphologyBounds()
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print('=== 1/6: Analytical MF-TR IFT vs Central FD Morphology Gradient Verification ===', flush=True)
    grad_ver = verify_morphology_ift_gradients(
        regimes=('open_flat', 'curved_pipe', 'soft_sand'),
        use_mf_local_rom=True,
        device=device,
    )
    for r, g in grad_ver.items():
        print(
            f'  [{r:11s}] mode={g["mode"]}  cos={g["cosine_similarity"]:.6f}  '
            f'max_rel_err={g["max_rel_err"]:.4f}  grad_ift={[round(v, 3) for v in g["grad_ift"]]}',
            flush=True,
        )

    base_cfg_kw: dict[str, Any] = dict(
        batch_per_regime=4,
        dt=0.001,
        substeps_per_step=20,
        horizon_steps=int(horizon_steps),
        eval_steps=int(eval_steps),
        settle_steps=80,
        iterations=int(iterations),
        morph_lr=0.075,
        policy_lr=0.04,
        hidden_dim=64,
        bounds=bounds,
        use_crank_work=True,
        eval_real_hardware_nonsmooth=True,
        device=device,
    )
    tr_cfg = MFTrustRegionConfig(
        outer_iters=int(outer_iters),
        inner_iters=int(inner_iters),
        init_tr_radius=0.16,
        min_tr_radius=0.025,
        max_tr_radius=0.28,
        fem_fd_delta=(0.04, 0.04, 0.04),
        r_plate_min_m=0.074,
        use_cache=True,
    )

    # -----------------------------------------------------------------------
    # 2/6: Multi-Seed Fair All-Terrain Baselines + Specialists + MF-TR Co-Design
    # -----------------------------------------------------------------------
    print(f'\n=== 2/6: Multi-Seed ({list(seeds)}) Fair Comparison on V9 CAD ({orig_design.physical_dims_mm()["strip_thickness_mm"]} mm / {orig_design.physical_dims_mm()["bow_height_mm"]} mm, {orig_design.total_mass_kg:.4f} kg) ===', flush=True)

    cfg_ref_all = CoDesignConfig(regime='all_terrain', freeze_morphology=True, seed=seeds[0], **base_cfg_kw)
    default_pol = CoDesignControlPolicy(obs_dim=CODESIGN_OBS_DIM, hidden_dim=64, allow_yaw_wave=True)
    default_state = {k: v.detach().cpu().clone() for k, v in default_pol.state_dict().items()}

    if reuse_baselines and out_json.is_file():
        print(f'  [Reuse Baselines] Loading matched V9 baselines from {out_json} & {ckpt_dir}', flush=True)
        prev_data = json.loads(out_json.read_text(encoding='utf-8'))
        eval_default = prev_data['baselines']['default_gait']['eval']
        ppo_agg = prev_data['baselines']['ppo_fixed_morph']
        true_shac_agg = prev_data['baselines']['true_shac_fixed_morph']
        diff_bptt_prev = prev_data['baselines']['diff_bptt_fixed_morph']
        bptt_all_agg = diff_bptt_prev['all_terrain']
        cmaes_agg = prev_data['baselines']['cmaes_codesign']

        _, pol_p_ld, _ = load_codesign_checkpoint(ckpt_dir / 'ppo_all_terrain.pt', device='cpu')
        _, pol_ts_ld, _ = load_codesign_checkpoint(ckpt_dir / 'true_shac_all_terrain.pt', device='cpu')
        d_cm_ld, pol_cm_ld, _ = load_codesign_checkpoint(ckpt_dir / 'cmaes_all_terrain.pt', device='cpu')
        _, pol_ba_ld, _ = load_codesign_checkpoint(ckpt_dir / 'diff_bptt_all_terrain.pt', device='cpu')
        _, pol_bp_ld, _ = load_codesign_checkpoint(ckpt_dir / 'diff_bptt_curved_pipe.pt', device='cpu')
        _, pol_bs_ld, _ = load_codesign_checkpoint(ckpt_dir / 'diff_bptt_soft_sand.pt', device='cpu')

        ppo_best_state = {k: v.detach().cpu().clone() for k, v in pol_p_ld.state_dict().items()}
        true_shac_best_state = {k: v.detach().cpu().clone() for k, v in pol_ts_ld.state_dict().items()}
        cmaes_best_design = d_cm_ld
        cmaes_best_state = {k: v.detach().cpu().clone() for k, v in pol_cm_ld.state_dict().items()}
        bptt_states = {
            'all_terrain': {k: v.detach().cpu().clone() for k, v in pol_ba_ld.state_dict().items()},
            'curved_pipe': {k: v.detach().cpu().clone() for k, v in pol_bp_ld.state_dict().items()},
            'soft_sand': {k: v.detach().cpu().clone() for k, v in pol_bs_ld.state_dict().items()},
        }
        diff_bptt_dict = diff_bptt_prev
    else:
        eval_default = _eval_policy_all_regimes_exact(orig_design, default_state, cfg_ref=cfg_ref_all, allow_yaw_wave=True, device=device)
        print(
            f'  [Default V9 CAD      ] speed={eval_default["all_terrain"]["speed_mm_s"]:.1f} mm/s  '
            f'CoT={eval_default["all_terrain"]["cot"]:.3f} (ten={eval_default["all_terrain"]["cot_tendon"]:.3f}, yw={eval_default["all_terrain"]["cot_shaft"]:.3f})  '
            f'loss={eval_default["all_terrain"]["loss"]:.3f}',
            flush=True,
        )

        # Baseline 2: Fixed-CAD Model-Free PPO (with live freq_logit learning!) — multi-seed
        ppo_runs: list[tuple[CoDesignResult, dict[str, dict[str, float]]]] = []
        for sd in seeds:
            cfg_p = CoDesignConfig(regime='all_terrain', freeze_morphology=True, seed=int(sd), **base_cfg_kw)
            res_p = run_fixed_morph_ppo_baseline(cfg_p, num_iters=int(ppo_iters), batch_size=16)
            ev_p = _eval_policy_all_regimes_exact(orig_design, res_p.policy_state, cfg_ref=cfg_p, allow_yaw_wave=True, device=device)
            ppo_runs.append((res_p, ev_p))
            print(
                f'  [PPO Fixed-CAD  s={sd}] speed={ev_p["all_terrain"]["speed_mm_s"]:.1f} mm/s  '
                f'CoT={ev_p["all_terrain"]["cot"]:.3f}  freq={ev_p["all_terrain"]["gait_freq_hz"]:.3f} Hz  '
                f'loss={ev_p["all_terrain"]["loss"]:.3f} ({res_p.elapsed_s:.1f}s)',
                flush=True,
            )
        ppo_agg = _aggregate_seed_runs(ppo_runs, primary_regime='all_terrain')
        ppo_best_res = ppo_runs[ppo_agg['seeds_best_idx']][0]
        ppo_best_state = ppo_best_res.policy_state
        save_codesign_checkpoint(ckpt_dir / 'ppo_all_terrain.pt', result=ppo_best_res, cfg=cfg_ref_all, allow_yaw_wave=True)

        # Baseline 3: Fixed-CAD True Critic-Based SHAC (Xu et al. ICLR 2022) — multi-seed
        true_shac_runs: list[tuple[CoDesignResult, dict[str, dict[str, float]]]] = []
        for sd in seeds:
            cfg_ts = CoDesignConfig(regime='all_terrain', freeze_morphology=True, seed=int(sd), **base_cfg_kw)
            res_ts = run_fixed_morph_true_shac_baseline(cfg_ts, shac_horizon=15)
            ev_ts = _eval_policy_all_regimes_exact(orig_design, res_ts.policy_state, cfg_ref=cfg_ts, allow_yaw_wave=True, device=device)
            true_shac_runs.append((res_ts, ev_ts))
            print(
                f'  [True SHAC      s={sd}] speed={ev_ts["all_terrain"]["speed_mm_s"]:.1f} mm/s  '
                f'CoT={ev_ts["all_terrain"]["cot"]:.3f}  freq={ev_ts["all_terrain"]["gait_freq_hz"]:.3f} Hz  '
                f'loss={ev_ts["all_terrain"]["loss"]:.3f} ({res_ts.elapsed_s:.1f}s)',
                flush=True,
            )
        true_shac_agg = _aggregate_seed_runs(true_shac_runs, primary_regime='all_terrain')
        true_shac_best_res = true_shac_runs[true_shac_agg['seeds_best_idx']][0]
        true_shac_best_state = true_shac_best_res.policy_state
        save_codesign_checkpoint(ckpt_dir / 'true_shac_all_terrain.pt', result=true_shac_best_res, cfg=cfg_ref_all, allow_yaw_wave=True)

        # Baseline 4: Fixed-CAD Diff-BPTT (honestly labeled; multi-seed on all_terrain + single-seed specialists)
        bptt_results: dict[str, CoDesignResult] = {}
        bptt_evals: dict[str, dict[str, dict[str, float]]] = {}
        bptt_all_runs: list[tuple[CoDesignResult, dict[str, dict[str, float]]]] = []
        for sd in seeds:
            cfg_b = CoDesignConfig(regime='all_terrain', freeze_morphology=True, seed=int(sd), **base_cfg_kw)
            res_b = run_fixed_morph_diff_bptt_baseline(cfg_b, checkpoint_iters=(0, iterations // 3, (2 * iterations) // 3))
            ev_b = _eval_policy_all_regimes_exact(orig_design, res_b.policy_state, cfg_ref=cfg_b, allow_yaw_wave=True, device=device)
            bptt_all_runs.append((res_b, ev_b))
            print(
                f'  [Diff-BPTT All  s={sd}] speed={ev_b["all_terrain"]["speed_mm_s"]:.1f} mm/s  '
                f'CoT={ev_b["all_terrain"]["cot"]:.3f}  wall={ev_b["all_terrain"]["wall_penalty"]:.3f}  '
                f'loss={ev_b["all_terrain"]["loss"]:.3f} ({res_b.elapsed_s:.1f}s)',
                flush=True,
            )
        bptt_all_agg = _aggregate_seed_runs(bptt_all_runs, primary_regime='all_terrain')
        bptt_results['all_terrain'] = bptt_all_runs[bptt_all_agg['seeds_best_idx']][0]
        bptt_evals['all_terrain'] = bptt_all_runs[bptt_all_agg['seeds_best_idx']][1]
        save_codesign_checkpoint(ckpt_dir / 'diff_bptt_all_terrain.pt', result=bptt_results['all_terrain'], cfg=cfg_ref_all, allow_yaw_wave=True)

        for reg in ('curved_pipe', 'soft_sand'):
            cfg_r = CoDesignConfig(regime=reg, freeze_morphology=True, seed=seeds[0], **base_cfg_kw)  # type: ignore[arg-type]
            res_r = run_fixed_morph_diff_bptt_baseline(cfg_r, checkpoint_iters=(0, iterations // 3, (2 * iterations) // 3))
            ev_r = _eval_policy_all_regimes_exact(
                orig_design, res_r.policy_state, cfg_ref=cfg_r, allow_yaw_wave=(reg == 'curved_pipe'), device=device,
            )
            bptt_results[reg] = res_r
            bptt_evals[reg] = ev_r
            save_codesign_checkpoint(ckpt_dir / f'diff_bptt_{reg}.pt', result=res_r, cfg=cfg_r, allow_yaw_wave=(reg == 'curved_pipe'))
            m_r = ev_r[reg]
            print(
                f'  [Diff-BPTT | {reg:11s}] speed={m_r["speed_mm_s"]:.1f} mm/s  CoT={m_r["cot"]:.3f}  '
                f'wall={m_r["wall_penalty"]:.3f}  loss={m_r["loss"]:.3f} ({res_r.elapsed_s:.1f}s)',
                flush=True,
            )
        bptt_states = {k: v.policy_state for k, v in bptt_results.items()}
        diff_bptt_dict = {
            'all_terrain': bptt_all_agg,
            'curved_pipe': {**bptt_results['curved_pipe'].to_summary_dict(), 'eval': bptt_evals['curved_pipe']},
            'soft_sand': {**bptt_results['soft_sand'].to_summary_dict(), 'eval': bptt_evals['soft_sand']},
        }

        # Baseline 5: Derivative-Free CMA-ES Co-Design (multi-seed on all_terrain)
        cmaes_runs: list[tuple[CoDesignResult, dict[str, dict[str, float]]]] = []
        for sd in seeds:
            cfg_cm = CoDesignConfig(regime='all_terrain', freeze_morphology=False, seed=int(sd), **base_cfg_kw)
            res_cm = run_cmaes_codesign_baseline(cfg_cm, generations=int(cmaes_gens), pop_size=16)
            ev_cm = _eval_policy_all_regimes_exact(res_cm.best_design, res_cm.policy_state, cfg_ref=cfg_cm, allow_yaw_wave=True, device=device)
            cmaes_runs.append((res_cm, ev_cm))
            d = res_cm.best_design
            print(
                f'  [CMA-ES CoDesign s={sd}] morph=({d.alpha_t:.3f},{d.alpha_b:.3f},{d.alpha_L:.3f},{d.alpha_W:.3f}) '
                f'speed={ev_cm["all_terrain"]["speed_mm_s"]:.1f} mm/s  CoT={ev_cm["all_terrain"]["cot"]:.3f}  '
                f'loss={ev_cm["all_terrain"]["loss"]:.3f} ({res_cm.elapsed_s:.1f}s)',
                flush=True,
            )
        cmaes_agg = _aggregate_seed_runs(cmaes_runs, primary_regime='all_terrain')
        cmaes_best_res = cmaes_runs[cmaes_agg['seeds_best_idx']][0]
        cmaes_best_design = cmaes_best_res.best_design
        cmaes_best_state = cmaes_best_res.policy_state
        save_codesign_checkpoint(ckpt_dir / 'cmaes_all_terrain.pt', result=cmaes_best_res, cfg=cfg_ref_all, allow_yaw_wave=True)

    # Proposed: Multi-Fidelity Trust-Region Co-Design (MF-TR, 7-point FEM local tangents + exact FEM rho_k verify!)
    print('\n=== 2b: Proposed Multi-Fidelity Trust-Region Co-Design (MF-TR + 16-Elem FEM Verification) ===', flush=True)
    mftr_all_runs: list[tuple[CoDesignResult, dict[str, dict[str, float]]]] = []
    for sd in seeds:
        cfg_m = CoDesignConfig(regime='all_terrain', freeze_morphology=False, seed=int(sd), **base_cfg_kw)
        res_m = MFTrustRegionCoDesign(cfg_m, tr_cfg).run()
        ev_m = _eval_policy_all_regimes_exact(res_m.best_design, res_m.policy_state, cfg_ref=cfg_m, allow_yaw_wave=True, device=device)
        mftr_all_runs.append((res_m, ev_m))
        d = res_m.best_design
        n_acc = sum(1 for t in res_m.tr_history if t.accepted)
        print(
            f'  [MF-TR All-T    s={sd}] morph=({d.alpha_t:.3f},{d.alpha_b:.3f},{d.alpha_L:.3f},{d.alpha_W:.3f}) '
            f'speed={ev_m["all_terrain"]["speed_mm_s"]:.1f} mm/s  CoT={ev_m["all_terrain"]["cot"]:.3f}  '
            f'wall={ev_m["all_terrain"]["wall_penalty"]:.3f}  loss={ev_m["all_terrain"]["loss"]:.3f}  '
            f'TR_acc={n_acc}/{len(res_m.tr_history)} ({res_m.elapsed_s:.1f}s)',
            flush=True,
        )
    mftr_all_agg = _aggregate_seed_runs(mftr_all_runs, primary_regime='all_terrain')
    gen_res = mftr_all_runs[mftr_all_agg['seeds_best_idx']][0]
    gen_eval = mftr_all_runs[mftr_all_agg['seeds_best_idx']][1]
    save_codesign_checkpoint(ckpt_dir / 'mf_tr_all_terrain.pt', result=gen_res, cfg=cfg_ref_all, allow_yaw_wave=True)

    cd_results: dict[str, CoDesignResult] = {'all_terrain_generalist': gen_res}
    cd_evals: dict[str, dict[str, dict[str, float]]] = {'all_terrain_generalist': gen_eval}

    for reg, label in (('curved_pipe', 'pipe_specialist'), ('soft_sand', 'sand_specialist')):
        cfg_c = CoDesignConfig(regime=reg, freeze_morphology=False, seed=seeds[0], **base_cfg_kw)  # type: ignore[arg-type]
        res_c = MFTrustRegionCoDesign(cfg_c, tr_cfg).run()
        ev_c = _eval_policy_all_regimes_exact(
            res_c.best_design, res_c.policy_state, cfg_ref=cfg_c, allow_yaw_wave=(reg == 'curved_pipe'), device=device,
        )
        cd_results[label] = res_c
        cd_evals[label] = ev_c
        save_codesign_checkpoint(ckpt_dir / f'mf_tr_{label}.pt', result=res_c, cfg=cfg_c, allow_yaw_wave=(reg == 'curved_pipe'))
        m_r = ev_c[reg]
        d = res_c.best_design
        n_acc = sum(1 for t in res_c.tr_history if t.accepted)
        print(
            f'  [MF-TR | {label:16s}] morph=({d.alpha_t:.3f},{d.alpha_b:.3f},{d.alpha_L:.3f},{d.alpha_W:.3f}) '
            f'speed={m_r["speed_mm_s"]:.1f} mm/s  CoT={m_r["cot"]:.3f}  wall={m_r["wall_penalty"]:.3f}  '
            f'loss={m_r["loss"]:.3f}  TR_acc={n_acc}/{len(res_c.tr_history)} ({res_c.elapsed_s:.1f}s)',
            flush=True,
        )

    # -----------------------------------------------------------------------
    # 3/6: 25 Hz UART-Delay + Jitter Native Co-Design & Real-Hardware Eval
    # -----------------------------------------------------------------------
    print('\n=== 3/6: 25 Hz + 40 ms UART Delay + +-4 ms Jitter Native Co-Design & Hardware Eval ===', flush=True)
    eval_25hz_steps = max(25, int(round(eval_steps * 0.5)))  # identical wall duration @ 25 Hz
    horizon_25hz = max(18, int(round(horizon_steps * 0.5)))
    cfg_25hz_kw = dict(base_cfg_kw)
    cfg_25hz_kw.update(
        substeps_per_step=40,
        horizon_steps=horizon_25hz,
        eval_steps=eval_25hz_steps,
        obs_delay_ticks=1,
        jitter_substeps=4,
    )
    cfg_25hz_robust = CoDesignConfig(regime='all_terrain', freeze_morphology=False, seed=seeds[0], **cfg_25hz_kw)
    res_25hz_robust = MFTrustRegionCoDesign(cfg_25hz_robust, tr_cfg).run()
    ev_25hz_robust = _eval_policy_all_regimes_exact(
        res_25hz_robust.best_design,
        res_25hz_robust.policy_state,
        cfg_ref=cfg_25hz_robust,
        allow_yaw_wave=True,
        substeps_per_step=40,
        n_steps=eval_25hz_steps,
        obs_delay_ticks=1,
        jitter_substeps=4,
        device=device,
    )
    save_codesign_checkpoint(
        ckpt_dir / 'mf_tr_25hz_uart_robust.pt',
        result=res_25hz_robust,
        cfg=cfg_25hz_robust,
        allow_yaw_wave=True,
        extra={'ctrl_hz': 25.0, 'obs_delay_ticks': 1, 'jitter_substeps': 4},
    )
    d25 = res_25hz_robust.best_design
    n_acc25 = sum(1 for t in res_25hz_robust.tr_history if t.accepted)
    print(
        f'  [MF-TR 25Hz+UART Robust ] morph=({d25.alpha_t:.3f},{d25.alpha_b:.3f},{d25.alpha_L:.3f},{d25.alpha_W:.3f}) '
        f'speed={ev_25hz_robust["all_terrain"]["speed_mm_s"]:.1f} mm/s  CoT={ev_25hz_robust["all_terrain"]["cot"]:.3f}  '
        f'wall={ev_25hz_robust["all_terrain"]["wall_penalty"]:.3f}  loss={ev_25hz_robust["all_terrain"]["loss"]:.3f}  '
        f'TR_acc={n_acc25}/{len(res_25hz_robust.tr_history)} ({res_25hz_robust.elapsed_s:.1f}s)',
        flush=True,
    )

    eval_25hz: dict[str, dict[str, Any]] = {}
    eval_25hz_uart: dict[str, dict[str, Any]] = {}
    for tag, des, pstate in (
        ('default_gait', orig_design, default_state),
        ('ppo_fixed_morph', orig_design, ppo_best_state),
        ('true_shac_fixed_morph', orig_design, true_shac_best_state),
        ('diff_bptt_fixed_morph', orig_design, bptt_states['all_terrain']),
        ('cmaes_codesign', cmaes_best_design, cmaes_best_state),
        ('mf_tr_all_terrain', gen_res.best_design, gen_res.policy_state),
        ('mf_tr_25hz_uart_robust', res_25hz_robust.best_design, res_25hz_robust.policy_state),
    ):
        ev25 = _eval_policy_all_regimes_exact(
            des, pstate, cfg_ref=cfg_ref_all, allow_yaw_wave=True,
            substeps_per_step=40, n_steps=eval_25hz_steps,
            obs_delay_ticks=0, jitter_substeps=0, device=device,
        )
        ev25_u = _eval_policy_all_regimes_exact(
            des, pstate, cfg_ref=cfg_ref_all, allow_yaw_wave=True,
            substeps_per_step=40, n_steps=eval_25hz_steps,
            obs_delay_ticks=1, jitter_substeps=4, device=device,
        )
        eval_25hz[tag] = ev25['all_terrain']
        eval_25hz_uart[tag] = ev25_u['all_terrain']
        print(
            f'  [25Hz | {tag:22s}] ideal loss={ev25["all_terrain"]["loss"]:.3f}  '
            f'UART(1tick+4ms) spd={ev25_u["all_terrain"]["speed_mm_s"]:.1f} CoT={ev25_u["all_terrain"]["cot"]:.3f} '
            f'loss={ev25_u["all_terrain"]["loss"]:.3f}',
            flush=True,
        )

    # -----------------------------------------------------------------------
    # 4/6: Independent 610-Node FP64 Corotational Beam FEM Verification
    # -----------------------------------------------------------------------
    fem_verification: dict[str, Any] = {}
    if run_full_fem:
        print('\n=== 4/6: Independent 610-Node FP64 Corotational Beam FEM (GPUCore) Verification ===', flush=True)
        for reg, base_pstate, opt_res, yaw_ok in (
            ('soft_sand', bptt_states['soft_sand'], cd_results['sand_specialist'], False),
            ('curved_pipe', bptt_states['curved_pipe'], cd_results['pipe_specialist'], True),
        ):
            pol_b = CoDesignControlPolicy(obs_dim=CODESIGN_OBS_DIM, hidden_dim=64, allow_yaw_wave=yaw_ok)
            pol_b.load_state_dict(base_pstate)
            pol_o = CoDesignControlPolicy(obs_dim=CODESIGN_OBS_DIM, hidden_dim=64, allow_yaw_wave=yaw_ok)
            pol_o.load_state_dict(opt_res.policy_state)
            fem_b = verify_morphology_in_full_fem(orig_design, pol_b, regime=reg, duration_s=1.8, device=device)  # type: ignore[arg-type]
            fem_o = verify_morphology_in_full_fem(opt_res.best_design, pol_o, regime=reg, duration_s=1.8, device=device)  # type: ignore[arg-type]
            fem_verification[reg] = {
                'original_cad_diff_bptt': fem_b,
                'mf_tr_codesign_opt': fem_o,
                'speed_gain_pct': round((fem_o['speed_mm_s'] - fem_b['speed_mm_s']) / max(abs(fem_b['speed_mm_s']), 1e-6) * 100.0, 2),
                'cot_reduction_pct': round((fem_b['cot'] - fem_o['cot']) / max(abs(fem_b['cot']), 1e-6) * 100.0, 2),
            }
            print(
                f'  [610-node FP64 FEM | {reg:11s}] Base={fem_b["speed_mm_s"]:.1f} mm/s (CoT {fem_b["cot"]:.3f}) -> '
                f'Opt={fem_o["speed_mm_s"]:.1f} mm/s (CoT {fem_o["cot"]:.3f}) | '
                f'belly_min={fem_o["min_strip_belly_z_mm"]:.1f} mm',
                flush=True,
            )

    # -----------------------------------------------------------------------
    # 5/6: Independent 100% Pure-MPM Klár-2016 Sand Cross-Validation
    # -----------------------------------------------------------------------
    print('\n=== 5/6: Independent 100% Pure-MPM Klár-2016 Sand Cross-Validation (V9 Unified, ground_contact=False) ===', flush=True)
    pol_bptt_sand = CoDesignControlPolicy(obs_dim=CODESIGN_OBS_DIM, hidden_dim=64, allow_yaw_wave=False)
    pol_bptt_sand.load_state_dict(bptt_states['soft_sand'])
    pol_cd_sand = CoDesignControlPolicy(obs_dim=CODESIGN_OBS_DIM, hidden_dim=64, allow_yaw_wave=False)
    pol_cd_sand.load_state_dict(cd_results['sand_specialist'].policy_state)

    mpm_base = cross_validate_in_mpm_sand(
        orig_design, pol_bptt_sand,
        duration_s=mpm_duration_s, fps=30, fast_mode=fast_mpm, record_frames=True, device=device,
    )
    mpm_opt = cross_validate_in_mpm_sand(
        cd_results['sand_specialist'].best_design, pol_cd_sand,
        duration_s=mpm_duration_s, fps=30, fast_mode=fast_mpm, record_frames=True, device=device,
    )
    spd_gain_pct = (mpm_opt['speed_mm_s'] - mpm_base['speed_mm_s']) / max(abs(mpm_base['speed_mm_s']), 1e-6) * 100.0
    cot_red_pct = (mpm_base['cot'] - mpm_opt['cot']) / max(abs(mpm_base['cot']), 1e-6) * 100.0
    print(
        f'  [MPM V9 CAD + Diff-BPTT] N_p={mpm_base["n_mpm_particles"]:,}  dist={mpm_base["dist_m"]:.3f}m  '
        f'speed={mpm_base["speed_mm_s"]:.1f} mm/s  CoT={mpm_base["cot"]:.3f}  '
        f'Fz={mpm_base["mean_total_fz_n"]:.2f}/{mpm_base["weight_n"]:.2f}N  belly={mpm_base["min_belly_clearance_mm"]:.1f}mm',
        flush=True,
    )
    print(
        f'  [MPM MF-TR Sand Opt    ] N_p={mpm_opt["n_mpm_particles"]:,}  dist={mpm_opt["dist_m"]:.3f}m  '
        f'speed={mpm_opt["speed_mm_s"]:.1f} mm/s  CoT={mpm_opt["cot"]:.3f}  '
        f'Fz={mpm_opt["mean_total_fz_n"]:.2f}/{mpm_opt["weight_n"]:.2f}N  belly={mpm_opt["min_belly_clearance_mm"]:.1f}mm  '
        f'gain: speed {spd_gain_pct:+.1f}%, CoT {-cot_red_pct:+.1f}%',
        flush=True,
    )

    # -----------------------------------------------------------------------
    # 5b/6: 2x2 Morphology x Controller Factorial Cross-Validation Matrix
    #       (Disentangles Morphology Main Effect vs Controller Main Effect vs Synergy!)
    # -----------------------------------------------------------------------
    print('\n=== 5b/6: 2x2 Morphology x Controller Factorial Cross-Validation (FEM, Pure-MPM, 25Hz+UART) ===', flush=True)
    sand_opt_design = cd_results['sand_specialist'].best_design
    # Off-diagonal pure-MPM cells: (M0=V9, C1=OptPol) and (M1=OptMorph, C0=BasePol)
    mpm_m0_c1 = cross_validate_in_mpm_sand(
        orig_design, pol_cd_sand,
        duration_s=mpm_duration_s, fps=30, fast_mode=fast_mpm, record_frames=False, device=device,
    )
    mpm_m1_c0 = cross_validate_in_mpm_sand(
        sand_opt_design, pol_bptt_sand,
        duration_s=mpm_duration_s, fps=30, fast_mode=fast_mpm, record_frames=False, device=device,
    )
    # 2x2 cells in 610-node FP64 FEM (soft_sand)
    fem_m0_c0 = fem_verification.get('soft_sand', {}).get('original_cad_diff_bptt')
    fem_m1_c1 = fem_verification.get('soft_sand', {}).get('mf_tr_codesign_opt')
    if run_full_fem:
        fem_m0_c1 = verify_morphology_in_full_fem(orig_design, pol_cd_sand, regime='soft_sand', duration_s=1.8, device=device)
        fem_m1_c0 = verify_morphology_in_full_fem(sand_opt_design, pol_bptt_sand, regime='soft_sand', duration_s=1.8, device=device)
    else:
        fem_m0_c1 = fem_m1_c0 = None

    # 2x2 cells at 25 Hz + 40 ms UART delay + +-4 ms jitter (all_terrain: V9 vs MF-TR 25Hz Robust)
    hw25_cells: dict[str, dict[str, float]] = {}
    for cid, m_d, p_s in (
        ('M0_C0', orig_design, bptt_states['all_terrain']),
        ('M0_C1', orig_design, res_25hz_robust.policy_state),
        ('M1_C0', res_25hz_robust.best_design, bptt_states['all_terrain']),
        ('M1_C1', res_25hz_robust.best_design, res_25hz_robust.policy_state),
    ):
        hw25_cells[cid] = _eval_policy_all_regimes_exact(
            m_d, p_s, cfg_ref=cfg_25hz_robust, allow_yaw_wave=True,
            substeps_per_step=40, n_steps=eval_25hz_steps,
            obs_delay_ticks=1, jitter_substeps=4, device=device,
        )['all_terrain']

    mpm_base_no_fr = {k: v for k, v in mpm_base.items() if k != 'frames'}
    mpm_opt_no_fr = {k: v for k, v in mpm_opt.items() if k != 'frames'}
    factorial_2x2: dict[str, Any] = {
        'pure_mpm_sand': {
            'M0_C0': mpm_base_no_fr,
            'M0_C1': mpm_m0_c1,
            'M1_C0': mpm_m1_c0,
            'M1_C1': mpm_opt_no_fr,
            'morph_cot_effect_pct': round(
                0.5 * ((mpm_base_no_fr['cot'] - mpm_m1_c0['cot']) / max(mpm_base_no_fr['cot'], 1e-6)
                       + (mpm_m0_c1['cot'] - mpm_opt_no_fr['cot']) / max(mpm_m0_c1['cot'], 1e-6)) * 100.0,
                2,
            ),
            'ctrl_cot_effect_pct': round(
                0.5 * ((mpm_base_no_fr['cot'] - mpm_m0_c1['cot']) / max(mpm_base_no_fr['cot'], 1e-6)
                       + (mpm_m1_c0['cot'] - mpm_opt_no_fr['cot']) / max(mpm_m1_c0['cot'], 1e-6)) * 100.0,
                2,
            ),
        },
        'full_fem_610node_sand': {
            'M0_C0': fem_m0_c0,
            'M0_C1': fem_m0_c1,
            'M1_C0': fem_m1_c0,
            'M1_C1': fem_m1_c1,
        },
        'hw_25hz_uart_all_terrain': {
            **hw25_cells,
            'morph_loss_effect': round(
                0.5 * ((hw25_cells['M0_C0']['loss'] - hw25_cells['M1_C0']['loss'])
                       + (hw25_cells['M0_C1']['loss'] - hw25_cells['M1_C1']['loss'])),
                4,
            ),
            'ctrl_loss_effect': round(
                0.5 * ((hw25_cells['M0_C0']['loss'] - hw25_cells['M0_C1']['loss'])
                       + (hw25_cells['M1_C0']['loss'] - hw25_cells['M1_C1']['loss'])),
                4,
            ),
        },
    }
    print(
        f'  [2x2 Pure-MPM Sand] M0C0={mpm_base_no_fr["speed_mm_s"]:.1f}mm/s (CoT {mpm_base_no_fr["cot"]:.2f}) | '
        f'M0C1={mpm_m0_c1["speed_mm_s"]:.1f} (CoT {mpm_m0_c1["cot"]:.2f}) | '
        f'M1C0={mpm_m1_c0["speed_mm_s"]:.1f} (CoT {mpm_m1_c0["cot"]:.2f}) | '
        f'M1C1={mpm_opt_no_fr["speed_mm_s"]:.1f} (CoT {mpm_opt_no_fr["cot"]:.2f})',
        flush=True,
    )
    print(
        f'  [2x2 25Hz+UART All] M0C0={hw25_cells["M0_C0"]["loss"]:.3f} | '
        f'M0C1={hw25_cells["M0_C1"]["loss"]:.3f} | M1C0={hw25_cells["M1_C0"]["loss"]:.3f} | '
        f'M1C1={hw25_cells["M1_C1"]["loss"]:.3f}',
        flush=True,
    )

    # -----------------------------------------------------------------------
    # 6/6: Export 30 fps 610-Node Demo Trajectories & JSON Payload
    # -----------------------------------------------------------------------
    print('\n=== 6/6: Exporting 30 fps 610-Node Evolution & 2-Lane Race Trajectories ===', flush=True)
    evo_info = _record_evolution_morph_npz(
        out_evo_npz,
        sand_res=cd_results['sand_specialist'],
        pipe_res=cd_results['pipe_specialist'],
        gen_res=cd_results['all_terrain_generalist'],
        fps=30,
        anim_duration_s=4.0,
        device=device,
    )
    pipe_race = _record_curved_pipe_race_frames(
        orig_design, bptt_states['curved_pipe'],
        cd_results['pipe_specialist'].best_design, cd_results['pipe_specialist'].policy_state,
        duration_s=6.0, fps=30, device=device,
    )

    fb = mpm_base.pop('frames')
    fo = mpm_opt.pop('frames')
    t_common = min(fb['x_610'].shape[0], fo['x_610'].shape[0])
    race_summary = {
        'original_cad_shac': mpm_base,  # backward-compatible key
        'original_cad_diff_bptt': mpm_base,
        'codesign_sand_opt': mpm_opt,
        'speed_gain_pct': round(spd_gain_pct, 2),
        'cot_reduction_pct': round(cot_red_pct, 2),
        'transfer_positive': bool((spd_gain_pct > 0.0) or (cot_red_pct > 0.0)),
    }
    out_race_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_race_npz,
        fps=np.int32(30),
        lane_y_offset=np.float32(0.28),
        x_610_base=fb['x_610'][:t_common],
        x_610_opt=fo['x_610'][:t_common],
        morph_base=np.array(orig_design.as_list(), dtype=np.float32),
        morph_opt=np.array(cd_results['sand_specialist'].best_design.as_list(), dtype=np.float32),
        sand_hf_base=fb['sand_hf'][:t_common],
        sand_hf_opt=fo['sand_hf'][:t_common],
        sand_compaction_base=fb['sand_compaction'][:t_common],
        sand_compaction_opt=fo['sand_compaction'][:t_common],
        sand_hf_x_base=fb['sand_hf_x'],
        sand_hf_y_base=fb['sand_hf_y'],
        sand_hf_x_opt=fo['sand_hf_x'],
        sand_hf_y_opt=fo['sand_hf_y'],
        sand_bounds_base=fb['sand_bounds'],
        sand_bounds_opt=fo['sand_bounds'],
        loose_grains_base=fb['loose_grains'][:t_common],
        loose_grains_opt=fo['loose_grains'][:t_common],
        pipe_x_610_base=pipe_race['pipe_x_610_base'],
        pipe_x_610_opt=pipe_race['pipe_x_610_opt'],
        pipe_morph_opt=pipe_race['pipe_morph_opt'],
        pipe_cfg=pipe_race['pipe_cfg'],
        strip_nodes=fb['topo']['strip_nodes'],
        transforms=fb['topo']['transforms'],
        anchors=fb['topo']['anchors'],
        guides=fb['topo']['guides'],
        wheel_mounts=fb['topo']['wheel_mounts'],
        mounts=fb['topo']['mounts'],
        bow0_base=np.float32(0.030),
        L_rest_base=np.float32(0.101),
        summary_json=json.dumps(race_summary),
    )

    payload: dict[str, Any] = {
        'schema_version': 2,
        'hardware_baseline': 'v9_needle_clutch',
        'seeds': list(seeds),
        'bounds': bounds.as_dict(),
        'original_cad_physical_dims_mm': orig_design.physical_dims_mm(),
        'grad_verification': grad_ver,
        'baselines': {
            'default_gait': {
                'design': orig_design.as_dict(),
                'spec_hash': orig_design.spec_hash,
                'eval': eval_default,
            },
            'ppo_fixed_morph': ppo_agg,
            'true_shac_fixed_morph': true_shac_agg,
            'diff_bptt_fixed_morph': diff_bptt_dict,
            'shac_fixed_morph': diff_bptt_dict,  # backward-compatible alias (labeled Diff-BPTT in plots/docs)
            'cmaes_codesign': cmaes_agg,
        },
        'codesign': {
            'all_terrain_generalist': mftr_all_agg,
            'pipe_specialist': {
                **cd_results['pipe_specialist'].to_summary_dict(),
                'eval': cd_evals['pipe_specialist'],
            },
            'sand_specialist': {
                **cd_results['sand_specialist'].to_summary_dict(),
                'eval': cd_evals['sand_specialist'],
            },
            'robust_25hz_uart': {
                **res_25hz_robust.to_summary_dict(),
                'eval': ev_25hz_robust,
                'ctrl_hz': 25.0,
                'obs_delay_ticks': 1,
                'jitter_substeps': 4,
            },
        },
        'eval_25hz_hw': eval_25hz,
        'eval_25hz_uart_delay_jitter': eval_25hz_uart,
        'full_fem_610node_verification': fem_verification,
        'mpm_cross_validation': race_summary,
        'factorial_2x2_validation': factorial_2x2,
        'checkpoints_dir': str(ckpt_dir),
        'demo_artifacts': {
            'evolution_morph_npz': evo_info,
            'race_traj_npz': {
                'path': str(out_race_npz),
                'bytes': int(out_race_npz.stat().st_size),
                'frames': int(t_common),
                'fps': 30,
            },
        },
        'total_wall_time_s': round(time.perf_counter() - t_all, 2),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'\nSaved results -> {out_json} ({out_json.stat().st_size:,} B) in {payload["total_wall_time_s"]:.1f}s', flush=True)
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description='Multi-Fidelity Trust-Region SerpWorm Co-Design Runner')
    p.add_argument('--iterations', type=int, default=36)
    p.add_argument('--outer-iters', type=int, default=4)
    p.add_argument('--inner-iters', type=int, default=9)
    p.add_argument('--ppo-iters', type=int, default=36)
    p.add_argument('--cmaes-gens', type=int, default=24)
    p.add_argument('--seeds', type=str, default='42,43,44')
    p.add_argument('--horizon-steps', type=int, default=45)
    p.add_argument('--eval-steps', type=int, default=100)
    p.add_argument('--mpm-duration', type=float, default=6.5)
    p.add_argument('--fast-mpm', action='store_true')
    p.add_argument('--skip-full-fem', action='store_true')
    p.add_argument('--reuse-baselines', action='store_true')
    p.add_argument('--out-json', type=str, default='benchmarks/results/codesign_results.json')
    p.add_argument('--out-evo-npz', type=str, default='runs/demos/codesign_evolution_morph.npz')
    p.add_argument('--out-race-npz', type=str, default='runs/demos/codesign_race_traj.npz')
    p.add_argument('--ckpt-dir', type=str, default='runs/codesign_ckpts')
    args = p.parse_args()

    seeds = tuple(int(s.strip()) for s in args.seeds.split(',') if s.strip())
    run_full_codesign_benchmark(
        iterations=args.iterations,
        outer_iters=args.outer_iters,
        inner_iters=args.inner_iters,
        ppo_iters=args.ppo_iters,
        cmaes_gens=args.cmaes_gens,
        seeds=seeds,
        horizon_steps=args.horizon_steps,
        eval_steps=args.eval_steps,
        mpm_duration_s=args.mpm_duration,
        fast_mpm=args.fast_mpm,
        run_full_fem=not args.skip_full_fem,
        reuse_baselines=args.reuse_baselines,
        out_json=Path(args.out_json),
        out_evo_npz=Path(args.out_evo_npz),
        out_race_npz=Path(args.out_race_npz),
        ckpt_dir=Path(args.ckpt_dir),
    )


if __name__ == '__main__':
    main()
