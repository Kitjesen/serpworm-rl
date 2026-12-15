"""Publication-grade 2x2 Multi-Fidelity Trust-Region SerpWorm Co-Design Figure Generator.

Reads live-measured ``benchmarks/results/codesign_results.json`` and exports:
  - ``fig7_codesign_pareto_and_evolution.svg`` (editable vector SVG with real fonts)
  - ``fig7_codesign_pareto_and_evolution.png`` (300-DPI raster PNG)
  - Optional copy of the PNG into an artifact directory.

Panels:
  (a) Multi-Seed Convergence: MF-TR Co-Design vs Fixed-CAD Diff-BPTT vs True SHAC vs PPO vs CMA-ES
  (b) Speed vs Cost-of-Transport (CoT) Pareto Frontier + Independent 393k Pure-MPM & Full-FEM Transfer
  (c) Morphology Evolution & Trust-Region Acceptance Trace (V9 0.22 mm / 30 mm Baseline)
  (d) Analytical MF-TR FEM Directional VJP Gradient Parity vs Central Finite Differences
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = REPO_ROOT / 'benchmarks' / 'results' / 'codesign_results.json'
DEFAULT_OUT_DIR = REPO_ROOT / 'benchmarks' / 'results'

# Okabe-Ito colorblind-safe academic palette (consistent with fig1..fig6)
PALETTE = {
    'blue': '#0072B2',
    'orange': '#D55E00',
    'green': '#009E73',
    'amber': '#E69F00',
    'purple': '#CC79A7',
    'sky': '#56B4E9',
    'slate': '#475569',
    'ink': '#0F172A',
    'grid': '#E2E8F0',
    'teal': '#0F766E',
}


def _extract_curve(entry: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    if 'curve' in entry and entry['curve']:
        c = entry['curve']
        return (
            np.asarray(c['iteration'], dtype=np.float64),
            np.asarray(c['objective_mean'], dtype=np.float64),
            np.asarray(c['objective_std'], dtype=np.float64),
        )
    hist = entry['history']
    return (
        np.asarray([h['iteration'] for h in hist], dtype=np.float64),
        np.asarray([-h['loss'] for h in hist], dtype=np.float64),
        None,
    )


def plot_codesign_figure(
    data: dict[str, Any],
    *,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    copy_artifact_dir: str | Path | None = None,
) -> dict[str, str]:
    """Generate editable 2x2 SVG + 300-DPI PNG ``fig7_codesign_pareto_and_evolution``."""
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
        'font.size': 9.4,
        'axes.titlesize': 10.5,
        'axes.titleweight': 'bold',
        'axes.labelsize': 9.4,
        'axes.edgecolor': '#334155',
        'axes.linewidth': 0.85,
        'grid.color': PALETTE['grid'],
        'grid.linewidth': 0.7,
        'svg.fonttype': 'none',
    })

    baselines = data['baselines']
    codesign = data['codesign']
    grad_ver = data['grad_verification']
    mpm = data['mpm_cross_validation']
    bptt_dict = baselines.get('diff_bptt_fixed_morph', baselines['shac_fixed_morph'])
    true_shac = baselines.get('true_shac_fixed_morph')
    cmaes = baselines.get('cmaes_codesign')
    orig_dims = data.get('original_cad_physical_dims_mm', {})

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 9.8), constrained_layout=True)

    # -----------------------------------------------------------------------
    # Panel (a): Multi-Seed All-Terrain Convergence (Objective = -Loss)
    # -----------------------------------------------------------------------
    ax = axes[0, 0]
    def_obj = -float(baselines['default_gait']['eval']['all_terrain']['loss'])
    ax.axhline(def_obj, color=PALETTE['slate'], lw=1.35, ls=':', label=f'Default V9 CAD ({def_obj:.2f})', zorder=1)

    it_ppo, obj_ppo, std_ppo = _extract_curve(baselines['ppo_fixed_morph'])
    ax.plot(
        it_ppo, obj_ppo, color=PALETTE['orange'], lw=2.0, ls='-.',
        marker='s', markevery=6, markersize=4.8, markeredgecolor=PALETTE['ink'], markeredgewidth=0.6,
        label='Fixed-CAD PPO (Freq-Learned)', zorder=2,
    )
    if std_ppo is not None and np.any(std_ppo > 0):
        ax.fill_between(it_ppo, obj_ppo - std_ppo, obj_ppo + std_ppo, color=PALETTE['orange'], alpha=0.14, zorder=1)

    if true_shac is not None:
        it_ts, obj_ts, std_ts = _extract_curve(true_shac)
        ax.plot(
            it_ts, obj_ts, color=PALETTE['purple'], lw=2.0, ls='--',
            marker='D', markevery=6, markersize=4.6, markeredgecolor=PALETTE['ink'], markeredgewidth=0.6,
            label='Fixed-CAD True SHAC (Critic)', zorder=3,
        )
        if std_ts is not None and np.any(std_ts > 0):
            ax.fill_between(it_ts, obj_ts - std_ts, obj_ts + std_ts, color=PALETTE['purple'], alpha=0.14, zorder=2)

    if cmaes is not None:
        it_cm, obj_cm, std_cm = _extract_curve(cmaes)
        ax.plot(
            it_cm, obj_cm, color=PALETTE['amber'], lw=2.0, ls=':',
            marker='v', markevery=4, markersize=5.0, markeredgecolor=PALETTE['ink'], markeredgewidth=0.6,
            label='CMA-ES Co-Design (Black-Box)', zorder=3,
        )
        if std_cm is not None and np.any(std_cm > 0):
            ax.fill_between(it_cm, obj_cm - std_cm, obj_cm + std_cm, color=PALETTE['amber'], alpha=0.14, zorder=2)

    it_bptt, obj_bptt, std_bptt = _extract_curve(bptt_dict['all_terrain'])
    ax.plot(
        it_bptt, obj_bptt, color=PALETTE['green'], lw=2.2, ls='--',
        marker='^', markevery=6, markersize=5.4, markeredgecolor=PALETTE['ink'], markeredgewidth=0.6,
        label='Fixed-CAD Diff-BPTT', zorder=4,
    )
    if std_bptt is not None and np.any(std_bptt > 0):
        ax.fill_between(it_bptt, obj_bptt - std_bptt, obj_bptt + std_bptt, color=PALETTE['green'], alpha=0.14, zorder=3)

    it_gen, obj_gen, std_gen = _extract_curve(codesign['all_terrain_generalist'])
    ax.plot(
        it_gen, obj_gen, color=PALETTE['blue'], lw=2.6, ls='-',
        marker='o', markevery=4, markersize=5.6, markeredgecolor=PALETTE['ink'], markeredgewidth=0.7,
        label='MF-TR Co-Design (FEM VJP + TR)', zorder=5,
    )
    if std_gen is not None and np.any(std_gen > 0):
        ax.fill_between(it_gen, obj_gen - std_gen, obj_gen + std_gen, color=PALETTE['blue'], alpha=0.18, zorder=4)

    gen_eval = codesign['all_terrain_generalist'].get('mean_eval', codesign['all_terrain_generalist']['eval']['all_terrain'])
    bptt_eval = bptt_dict['all_terrain'].get('mean_eval', bptt_dict['all_terrain']['eval']['all_terrain'])
    spd_gain = (gen_eval['speed_mm_s'] / max(bptt_eval['speed_mm_s'], 1e-6) - 1.0) * 100.0
    cot_red = (1.0 - gen_eval['cot'] / max(bptt_eval['cot'], 1e-6)) * 100.0
    wall_red = (1.0 - gen_eval['wall_penalty'] / max(bptt_eval['wall_penalty'], 1e-6)) * 100.0
    n_seeds = int(codesign['all_terrain_generalist'].get('n_seeds', 1))

    all_objs = [obj_gen, obj_bptt, obj_ppo]
    if true_shac is not None:
        all_objs.append(obj_ts)
    if cmaes is not None:
        all_objs.append(obj_cm)
    y_hi = max(float(np.max(a)) for a in all_objs)
    y_lo = max(0.0, def_obj - 0.35)
    y_span = max(y_hi - y_lo, 0.5)

    ax.set_xlim(-0.8, float(max(it_gen[-1], it_bptt[-1], it_ppo[-1])) + 1.2)
    ax.set_ylim(y_lo, y_hi + 0.30 * y_span)
    ax.set_xlabel('Optimization Iteration (Unified Physical Objective, Real HW Eval)')
    ax.set_ylabel('All-Terrain Objective $J = -\\mathcal{L}$ (Higher is Better)')
    seed_tag = f' ({n_seeds} Seeds Mean±SD)' if n_seeds > 1 else ''
    ax.set_title(f'(a) Convergence: MF-TR Co-Design vs Baselines{seed_tag}')
    ax.grid(True, alpha=0.85)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='upper left', frameon=True, framealpha=0.94, fontsize=7.6)
    ax.text(
        0.98, 0.04,
        f'MF-TR Co-Design vs Fixed Diff-BPTT:\n'
        f'Speed: {gen_eval["speed_mm_s"]:.1f} vs {bptt_eval["speed_mm_s"]:.1f} mm/s ({spd_gain:+.1f}%)\n'
        f'CoT: {gen_eval["cot"]:.2f} vs {bptt_eval["cot"]:.2f} ({-cot_red:+.1f}%)\n'
        f'Wall Pen: {gen_eval["wall_penalty"]:.2f} vs {bptt_eval["wall_penalty"]:.2f} ({-wall_red:+.1f}%)',
        transform=ax.transAxes, ha='right', va='bottom', fontsize=7.7, fontweight='bold', color=PALETTE['ink'],
        bbox=dict(boxstyle='round,pad=0.36', facecolor='#F8FAFC', edgecolor='#CBD5E1', lw=0.95),
    )

    # -----------------------------------------------------------------------
    # Panel (b): Speed vs Cost-of-Transport Pareto Frontier + Pure-MPM Transfer
    # -----------------------------------------------------------------------
    ax = axes[0, 1]
    def_at = baselines['default_gait']['eval']['all_terrain']
    ppo_at = baselines['ppo_fixed_morph'].get('mean_eval', baselines['ppo_fixed_morph']['eval']['all_terrain'])
    bptt_at = bptt_dict['all_terrain'].get('mean_eval', bptt_dict['all_terrain']['eval']['all_terrain'])
    gen_at = codesign['all_terrain_generalist'].get('mean_eval', codesign['all_terrain_generalist']['eval']['all_terrain'])

    bptt_pipe = bptt_dict['curved_pipe']['eval']['curved_pipe']
    opt_pipe = codesign['pipe_specialist']['eval']['curved_pipe']
    bptt_sand = bptt_dict['soft_sand']['eval']['soft_sand']
    opt_sand = codesign['sand_specialist']['eval']['soft_sand']

    mpm_base = mpm.get('original_cad_diff_bptt', mpm['original_cad_shac'])
    mpm_opt = mpm['codesign_sand_opt']

    pts_cot = [def_at['cot'], ppo_at['cot'], bptt_at['cot'], gen_at['cot'],
               bptt_pipe['cot'], opt_pipe['cot'], bptt_sand['cot'], opt_sand['cot'],
               mpm_base['cot'], mpm_opt['cot']]
    pts_spd = [def_at['speed_mm_s'], ppo_at['speed_mm_s'], bptt_at['speed_mm_s'], gen_at['speed_mm_s'],
               bptt_pipe['speed_mm_s'], opt_pipe['speed_mm_s'], bptt_sand['speed_mm_s'], opt_sand['speed_mm_s'],
               mpm_base['speed_mm_s'], mpm_opt['speed_mm_s']]
    if true_shac is not None:
        ts_at = true_shac.get('mean_eval', true_shac['eval']['all_terrain'])
        pts_cot.append(ts_at['cot']); pts_spd.append(ts_at['speed_mm_s'])
    if cmaes is not None:
        cm_at = cmaes.get('mean_eval', cmaes['eval']['all_terrain'])
        pts_cot.append(cm_at['cot']); pts_spd.append(cm_at['speed_mm_s'])

    x_min = max(1.05, min(pts_cot) * 0.72)
    x_max = max(55.0, max(pts_cot) * 1.50)
    y_min = max(0.0, min(pts_spd) - 10.0)
    y_max = max(pts_spd) * 1.18

    ax.set_xscale('log')
    ax.axvspan(x_min, 3.2, ymin=0.52, ymax=1.0, color='#EFF6FF', alpha=0.55, zorder=0)
    ax.text(
        0.025, 0.97, 'Pareto-Favorable\n(Faster & Lower CoT)',
        transform=ax.transAxes, fontsize=7.6, fontweight='bold', color='#1D4ED8', ha='left', va='top', alpha=0.88,
    )

    ax.scatter([def_at['cot']], [def_at['speed_mm_s']], s=72, color=PALETTE['slate'], marker='o',
               edgecolor=PALETTE['ink'], linewidth=0.8, zorder=4, label='Fixed-CAD Baselines (Exact FEM ROM)')
    ax.scatter([ppo_at['cot']], [ppo_at['speed_mm_s']], s=72, color=PALETTE['orange'], marker='s',
               edgecolor=PALETTE['ink'], linewidth=0.8, zorder=4)
    if true_shac is not None:
        ax.scatter([ts_at['cot']], [ts_at['speed_mm_s']], s=74, color=PALETTE['purple'], marker='D',
                   edgecolor=PALETTE['ink'], linewidth=0.8, zorder=4)
    if cmaes is not None:
        ax.scatter([cm_at['cot']], [cm_at['speed_mm_s']], s=84, color=PALETTE['amber'], marker='v',
                   edgecolor=PALETTE['ink'], linewidth=0.8, zorder=5, label='CMA-ES Co-Design')
    ax.scatter([bptt_at['cot']], [bptt_at['speed_mm_s']], s=84, color=PALETTE['green'], marker='^',
               edgecolor=PALETTE['ink'], linewidth=0.85, zorder=5)
    ax.scatter([gen_at['cot']], [gen_at['speed_mm_s']], s=210, color=PALETTE['blue'], marker='*',
               edgecolor=PALETTE['ink'], linewidth=0.85, zorder=6, label='MF-TR Co-Design Optimal')

    ax.scatter([bptt_pipe['cot'], bptt_sand['cot']], [bptt_pipe['speed_mm_s'], bptt_sand['speed_mm_s']],
               s=62, color=PALETTE['green'], marker='^', alpha=0.72, edgecolor=PALETTE['ink'], linewidth=0.7, zorder=4)
    ax.scatter([opt_pipe['cot'], opt_sand['cot']], [opt_pipe['speed_mm_s'], opt_sand['speed_mm_s']],
               s=155, color=PALETTE['sky'], marker='*', edgecolor=PALETTE['ink'], linewidth=0.8, zorder=5)

    n_p_k = int(round(mpm_opt['n_mpm_particles'] / 1000.0))
    ax.scatter([mpm_base['cot']], [mpm_base['speed_mm_s']], s=84, color=PALETTE['teal'], marker='P',
               edgecolor=PALETTE['ink'], linewidth=0.85, zorder=5, label=f'{n_p_k}k Pure-MPM Cross-Val')
    ax.scatter([mpm_opt['cot']], [mpm_opt['speed_mm_s']], s=110, color='#F59E0B', marker='P',
               edgecolor=PALETTE['ink'], linewidth=0.95, zorder=6)

    for (x0, y0), (x1, y1), col, ls in (
        ((bptt_at['cot'], bptt_at['speed_mm_s']), (gen_at['cot'], gen_at['speed_mm_s']), PALETTE['blue'], '-'),
        ((bptt_pipe['cot'], bptt_pipe['speed_mm_s']), (opt_pipe['cot'], opt_pipe['speed_mm_s']), '#0284C7', '--'),
        ((bptt_sand['cot'], bptt_sand['speed_mm_s']), (opt_sand['cot'], opt_sand['speed_mm_s']), '#0284C7', '--'),
        ((mpm_base['cot'], mpm_base['speed_mm_s']), (mpm_opt['cot'], mpm_opt['speed_mm_s']), '#B45309', '-'),
    ):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle='->', color=col, lw=1.4, ls=ls, shrinkA=6, shrinkB=8), zorder=4)

    ax.annotate('Default CAD', xy=(def_at['cot'], def_at['speed_mm_s']), xytext=(10, -14),
                textcoords='offset points', fontsize=7.4, color=PALETTE['slate'], fontweight='bold', ha='left', va='top',
                arrowprops=dict(arrowstyle='-', color=PALETTE['slate'], lw=0.6))
    ax.annotate('PPO', xy=(ppo_at['cot'], ppo_at['speed_mm_s']), xytext=(10, 4),
                textcoords='offset points', fontsize=7.4, color=PALETTE['orange'], fontweight='bold', ha='left', va='center')
    if true_shac is not None:
        ax.annotate('True SHAC', xy=(ts_at['cot'], ts_at['speed_mm_s']), xytext=(14, 8),
                    textcoords='offset points', fontsize=7.4, color=PALETTE['purple'], fontweight='bold', ha='left', va='bottom',
                    arrowprops=dict(arrowstyle='-', color=PALETTE['purple'], lw=0.6))
    if cmaes is not None:
        ax.annotate('CMA-ES', xy=(cm_at['cot'], cm_at['speed_mm_s']), xytext=(9, 4),
                    textcoords='offset points', fontsize=7.4, color='#B45309', fontweight='bold', ha='left')
    ax.annotate('Diff-BPTT (All-T)', xy=(bptt_at['cot'], bptt_at['speed_mm_s']), xytext=(12, -11),
                textcoords='offset points', fontsize=7.5, color=PALETTE['green'], fontweight='bold', ha='left', va='top',
                arrowprops=dict(arrowstyle='-', color=PALETTE['green'], lw=0.6))
    ax.annotate(
        f'MF-TR Generalist\n({gen_at["speed_mm_s"]:.1f} mm/s, CoT {gen_at["cot"]:.2f})',
        xy=(gen_at['cot'], gen_at['speed_mm_s']), xytext=(-6, -34),
        textcoords='offset points', fontsize=7.4, color=PALETTE['blue'], fontweight='bold', ha='left', va='top',
        bbox=dict(boxstyle='round,pad=0.18', facecolor='#EFF6FF', edgecolor='#93C5FD', lw=0.7),
        arrowprops=dict(arrowstyle='->', color=PALETTE['blue'], lw=0.8, shrinkA=2, shrinkB=6),
    )
    ax.annotate(
        f'MF-TR Pipe ({opt_pipe["speed_mm_s"]:.1f})',
        xy=(opt_pipe['cot'], opt_pipe['speed_mm_s']), xytext=(22, 26),
        textcoords='offset points', fontsize=7.3, color='#0369A1', fontweight='bold', ha='left', va='bottom',
        arrowprops=dict(arrowstyle='->', color='#0369A1', lw=0.75, shrinkA=2, shrinkB=5),
    )
    ax.annotate(
        f'MF-TR Sand ({opt_sand["speed_mm_s"]:.1f})',
        xy=(opt_sand['cot'], opt_sand['speed_mm_s']), xytext=(10, -14),
        textcoords='offset points', fontsize=7.3, color='#0369A1', fontweight='bold', ha='left', va='top',
        arrowprops=dict(arrowstyle='->', color='#0369A1', lw=0.75, shrinkA=2, shrinkB=5),
    )
    ax.annotate(
        f'{n_p_k}k MPM Base\n(CoT {mpm_base["cot"]:.1f})',
        xy=(mpm_base['cot'], mpm_base['speed_mm_s']), xytext=(-10, 14),
        textcoords='offset points', fontsize=7.3, color=PALETTE['teal'], fontweight='bold', ha='right', va='bottom',
        arrowprops=dict(arrowstyle='->', color=PALETTE['teal'], lw=0.75, shrinkA=2, shrinkB=5),
    )
    ax.annotate(
        f'{n_p_k}k MPM: MF-TR\n{mpm["speed_gain_pct"]:+.1f}% spd, {-mpm["cot_reduction_pct"]:+.1f}% CoT',
        xy=(mpm_opt['cot'], mpm_opt['speed_mm_s']), xytext=(6, -24),
        textcoords='offset points', fontsize=7.4, color='#B45309', fontweight='bold', ha='left', va='top',
        bbox=dict(boxstyle='round,pad=0.22', facecolor='#FFFBEB', edgecolor='#F59E0B', lw=0.8),
        arrowprops=dict(arrowstyle='->', color='#B45309', lw=0.9, shrinkA=2, shrinkB=5),
    )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    xticks_log = [v for v in (1.5, 2, 3, 5, 10, 20, 40) if x_min <= v <= x_max]
    ax.set_xticks(xticks_log)
    ax.set_xticklabels([f'{v:g}' for v in xticks_log])
    ax.set_xlabel('Total Cost of Transport $\\mathrm{CoT}_{\\mathrm{total}}$ (Log Scale, Crank Tendon + Yaw Shaft)')
    ax.set_ylabel('Forward Locomotion Speed (mm/s, True Pipe Arc-Length)')
    ax.set_title(f'(b) Speed vs. CoT Pareto Frontier & {n_p_k}k Pure-MPM Transfer')
    ax.grid(True, alpha=0.85)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='upper right', frameon=True, framealpha=0.94, fontsize=7.5)

    # -----------------------------------------------------------------------
    # Panel (c): Morphology Evolution & Trust-Region Accepted Steps (V9 Base)
    # -----------------------------------------------------------------------
    ax = axes[1, 0]
    sand_hist = codesign['sand_specialist']['history']
    iters = np.array([h['iteration'] for h in sand_hist], dtype=np.float64)

    morph_specs = [
        ('alpha_t', '$\\alpha_t$ (Strip Thickness)', PALETTE['blue'], 'o'),
        ('alpha_b', '$\\alpha_b$ (Arch Bow Height)', PALETTE['orange'], 's'),
        ('alpha_L', '$\\alpha_L$ (Strip Chord Len)', PALETTE['green'], '^'),
        ('alpha_W', '$\\alpha_W$ (Wheel Track W)', PALETTE['purple'], 'D'),
    ]

    ax.axhline(1.0, color=PALETTE['slate'], lw=1.25, ls='--', label='V9 CAD Base ($1.00$)', zorder=1)
    y_vals_all: list[float] = [1.0]
    end_pts: list[tuple[float, str, str]] = []
    for key, label, col, mk in morph_specs:
        vals = np.array([h[key] for h in sand_hist], dtype=np.float64)
        y_vals_all.extend(vals.tolist())
        ax.plot(
            iters, vals, color=col, lw=2.2, marker=mk, markevery=max(1, len(iters) // 6), markersize=5.2,
            markeredgecolor=PALETTE['ink'], markeredgewidth=0.6, label=label, zorder=3,
        )
        end_pts.append((float(vals[-1]), f'{vals[-1]:.3f}', col))

    # Spread colliding final endpoint labels vertically so close values never overlap
    end_pts.sort(key=lambda t: t[0])
    placed_y: list[float] = []
    min_sep = 0.042
    for y_raw, txt, col in end_pts:
        y_lbl = y_raw
        for py in placed_y:
            if abs(y_lbl - py) < min_sep:
                y_lbl = py + min_sep
        placed_y.append(y_lbl)
        ax.annotate(
            txt,
            xy=(iters[-1], y_raw), xytext=(iters[-1] + 0.85, y_lbl),
            ha='left', va='center', fontsize=8.0, fontweight='bold', color=col,
            arrowprops=(dict(arrowstyle='-', color=col, lw=0.65) if abs(y_lbl - y_raw) > 0.008 else None),
        )

    d_gen = codesign['all_terrain_generalist']['best_design']
    d_pipe = codesign['pipe_specialist']['best_design']
    d_sand = codesign['sand_specialist']['best_design']
    t0_mm = orig_dims.get('strip_thickness_mm', 0.22)
    b0_mm = orig_dims.get('bow_height_mm', 30.0)
    m0_kg = orig_dims.get('total_mass_kg', 2.7385)
    tr_h = codesign['sand_specialist'].get('tr_history', [])
    n_tr_acc = sum(1 for t in tr_h if t.get('accepted'))
    tr_line = f'Sand TR Accepted: {n_tr_acc}/{len(tr_h)} outer FEM checks\n' if tr_h else ''
    summary_txt = (
        f'V9 Base: t={t0_mm:.2f} mm, bow={b0_mm:.1f} mm, m={m0_kg:.3f} kg\n'
        f'{tr_line}'
        f'Sand : ({d_sand["alpha_t"]:.2f}, {d_sand["alpha_b"]:.2f}, {d_sand["alpha_L"]:.2f}, {d_sand["alpha_W"]:.2f})\n'
        f'Pipe : ({d_pipe["alpha_t"]:.2f}, {d_pipe["alpha_b"]:.2f}, {d_pipe["alpha_L"]:.2f}, {d_pipe["alpha_W"]:.2f})\n'
        f'All-T: ({d_gen["alpha_t"]:.2f}, {d_gen["alpha_b"]:.2f}, {d_gen["alpha_L"]:.2f}, {d_gen["alpha_W"]:.2f})'
    )
    ax.text(
        0.02, 0.04, summary_txt,
        transform=ax.transAxes, ha='left', va='bottom', fontsize=7.4, fontweight='bold', color=PALETTE['ink'],
        bbox=dict(boxstyle='round,pad=0.34', facecolor='#F8FAFC', edgecolor='#CBD5E1', lw=0.9),
    )

    ymin_c = min(0.72, min(y_vals_all) - 0.08)
    ymax_c = max(1.22, max(y_vals_all) + 0.12)
    ax.set_xlim(-0.8, float(iters[-1]) + 5.2)
    ax.set_ylim(ymin_c, ymax_c)
    ax.set_xlabel('MF-TR Inner Iteration (Sand Specialist Evolution)')
    ax.set_ylabel('Morphology Scale Factor $\\alpha$ (Relative to V9 CAD)')
    ax.set_title('(c) Continuous Morphology Evolution via MF-TR FEM VJPs')
    ax.grid(True, alpha=0.85)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='upper left', ncol=2, frameon=True, framealpha=0.94, fontsize=7.6, columnspacing=0.9)

    # -----------------------------------------------------------------------
    # Panel (d): Analytical MF-TR FEM Directional VJP Parity vs Central FD
    # -----------------------------------------------------------------------
    ax = axes[1, 1]
    regimes = [
        ('open_flat', 'Open Flat', PALETTE['blue']),
        ('curved_pipe', 'Curved Pipe', PALETTE['orange']),
        ('soft_sand', 'Soft Sand', PALETTE['green']),
    ]
    param_labels = ['$\\alpha_t$\n(Thickness)', '$\\alpha_b$\n(Arch Bow)', '$\\alpha_L$\n(Chord Len)', '$\\alpha_W$\n(Track W)']
    x = np.arange(len(param_labels), dtype=np.float64)
    bar_w = 0.24
    max_bar = 0.0

    for idx, (reg_key, reg_label, col) in enumerate(regimes):
        entry = grad_ver[reg_key]
        rel_pct = np.asarray(entry['rel_err_per_param'], dtype=np.float64) * 100.0
        max_bar = max(max_bar, float(np.max(rel_pct)))
        cos_val = float(entry['cosine_similarity'])
        offset = (idx - 1) * bar_w
        bars = ax.bar(
            x + offset, rel_pct, width=bar_w, color=col, edgecolor=PALETTE['ink'], linewidth=0.75,
            label=f'{reg_label} ($\\cos={cos_val:.6f}$)', zorder=3,
        )
        for bx, bh in zip(bars, rel_pct):
            txt = f'{bh:.2f}%' if bh >= 0.01 else f'{bh:.3f}%'
            ax.text(
                bx.get_x() + bx.get_width() * 0.5, bh + 0.05, txt,
                ha='center', va='bottom', fontsize=6.8, fontweight='bold', color=col,
            )

    ax.axhline(3.0, color='#DC2626', lw=1.4, ls='--', label='FP32 Verification Tolerance (3.0%)', zorder=2)

    cos_lines = [
        '4D Morph Vector Cosine (MF-TR VJP vs FD):',
        f'Open Flat:   cos = {grad_ver["open_flat"]["cosine_similarity"]:.6f} (max {grad_ver["open_flat"]["max_rel_err"]*100:.2f}%)',
        f'Curved Pipe: cos = {grad_ver["curved_pipe"]["cosine_similarity"]:.6f} (max {grad_ver["curved_pipe"]["max_rel_err"]*100:.2f}%)',
        f'Soft Sand:   cos = {grad_ver["soft_sand"]["cosine_similarity"]:.6f} (max {grad_ver["soft_sand"]["max_rel_err"]*100:.2f}%)',
    ]
    ax.text(
        0.03, 0.78, '\n'.join(cos_lines),
        transform=ax.transAxes, ha='left', va='top', fontsize=7.5, fontweight='bold', color=PALETTE['ink'],
        family='monospace',
        bbox=dict(boxstyle='round,pad=0.35', facecolor='#F0FDF4', edgecolor='#16A34A', lw=0.9),
    )

    ax.set_xticks(x)
    ax.set_xticklabels(param_labels)
    ax.set_ylim(0.0, max(3.45, max_bar * 1.25))
    ax.set_ylabel('Relative Gradient Error $|g_\\mathrm{IFT} - g_\\mathrm{FD}| / |g_\\mathrm{FD}|$ (%)')
    ax.set_title('(d) Analytical MF-TR FEM VJP Gradient Parity vs. Central FD')
    ax.grid(True, axis='y', alpha=0.85)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='upper right', frameon=True, framealpha=0.94, fontsize=7.7)

    fig.suptitle(
        'Multi-Fidelity Trust-Region SerpWorm Co-Design via Reverse-Mode GPU IFT Adjoints (V9 0.22 mm / 30 mm Base, RTX 5060)',
        fontsize=12.0, fontweight='bold',
    )

    svg_p = out / 'fig7_codesign_pareto_and_evolution.svg'
    png_p = out / 'fig7_codesign_pareto_and_evolution.png'
    fig.savefig(svg_p, format='svg')
    fig.savefig(png_p, format='png', dpi=300)
    plt.close(fig)

    paths = {'svg': str(svg_p), 'png': str(png_p)}
    if copy_artifact_dir is not None:
        cp_dir = Path(copy_artifact_dir)
        cp_dir.mkdir(parents=True, exist_ok=True)
        dst = cp_dir / 'fig7_codesign_pareto_and_evolution.png'
        shutil.copy2(png_p, dst)
        paths['artifact_png'] = str(dst)
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Plot 2x2 Multi-Fidelity Trust-Region Co-Design Figure (fig7)')
    ap.add_argument('--input', default=str(DEFAULT_INPUT), help='Path to codesign_results.json')
    ap.add_argument('--out-dir', default=str(DEFAULT_OUT_DIR), help='Output directory for SVG and PNG')
    ap.add_argument('--copy-artifact-dir', default='', help='Optional artifact directory to copy PNG into')
    args = ap.parse_args(list(argv) if argv is not None else None)

    in_path = Path(args.input)
    data = json.loads(in_path.read_text(encoding='utf-8'))
    copy_dir = Path(args.copy_artifact_dir) if args.copy_artifact_dir else None
    paths = plot_codesign_figure(data, out_dir=Path(args.out_dir), copy_artifact_dir=copy_dir)
    print(json.dumps(paths, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
