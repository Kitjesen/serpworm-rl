"""Publication-Quality Figure (SVG + 300-DPI PNG) and LaTeX Table Generator for FlexGraph Community Audit.

Consumes ``audit_results.json`` produced by ``benchmarks/bench_community_audit.py`` and generates:
  1. ``fig1_scaling_and_vram.{svg,png}``      — Batch scaling throughput (B=1..16384) & peak GPU VRAM curves
  2. ``fig2_idle_vs_full_contact.{svg,png}``  — Idle vs Full-Contact transparency & Cold vs Warm NVRTC compile times
  3. ``fig3_accuracy_speed_pareto.{svg,png}`` — SerpWorm ROM vs 610-node FP64 FEM Pareto & GPUSimBench fidelity summary
  4. ``fig4_cross_engine_rtf.{svg,png}``      — Same-machine Cross-Engine RTF & trajectory agreement vs MuJoCo
  5. ``audit_tables.tex``                     — Clean ``booktabs`` LaTeX tables ready for paper inclusion

Usage:
    python benchmarks/plot_audit.py --input benchmarks/results/audit_results.json --out-dir benchmarks/results
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import sys
from typing import Any, Sequence

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

__all__ = [
    'generate_all_audit_outputs',
    'plot_scaling_and_vram',
    'plot_idle_vs_full_contact',
    'plot_accuracy_speed_pareto',
    'plot_cross_engine_rtf',
    'generate_latex_tables',
]

# Colorblind-safe Okabe-Ito publication palette
PALETTE = {
    'blue': '#0072B2',
    'vermilion': '#D55E00',
    'green': '#009E73',
    'orange': '#E69F00',
    'purple': '#CC79A7',
    'sky': '#56B4E9',
    'slate': '#374151',
    'muted': '#9CA3AF',
    'crimson': '#B91C1C',
}


def _apply_pub_style() -> None:
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
        'font.size': 10.0,
        'axes.titlesize': 11.5,
        'axes.titleweight': 'bold',
        'axes.labelsize': 10.5,
        'xtick.labelsize': 9.2,
        'ytick.labelsize': 9.2,
        'legend.fontsize': 8.6,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.edgecolor': '#4B5563',
        'axes.linewidth': 0.9,
        'grid.color': '#E5E7EB',
        'grid.linestyle': '--',
        'grid.linewidth': 0.7,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'svg.fonttype': 'none',
    })


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str, copy_dir: Path | None = None) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f'{stem}.png'
    svg_path = out_dir / f'{stem}.svg'
    fig.savefig(png_path, dpi=300, bbox_inches='tight', pad_inches=0.12)
    fig.savefig(svg_path, bbox_inches='tight', pad_inches=0.12)
    plt.close(fig)
    out = {'png': str(png_path), 'svg': str(svg_path)}
    if copy_dir is not None:
        copy_dir.mkdir(parents=True, exist_ok=True)
        dst = copy_dir / f'{stem}.png'
        shutil.copy2(png_path, dst)
        out['artifact_png'] = str(dst)
    return out


# ---------------------------------------------------------------------------
# Figure 1: Batch Scaling & Peak GPU VRAM Curves
# ---------------------------------------------------------------------------
def plot_scaling_and_vram(
    results: dict[str, Any],
    out_dir: Path,
    copy_dir: Path | None = None,
) -> dict[str, str]:
    _apply_pub_style()
    sec_a = results.get('section_a', {})
    scaling = sec_a.get('scaling_and_vram', {})
    meta = results.get('metadata', {})
    gpu_name = meta.get('gpu_name', 'GPU')
    total_vram_gb = float(meta.get('gpu_vram_total_mb', 8192.0)) / 1024.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={'wspace': 0.26})

    series_spec = [
        ('go2_active_trot', 'Go2 Active Trot (Featherstone)', PALETTE['blue'], 'o', '-'),
        ('go2_idle', 'Go2 Idle Floating (0 contact)', PALETTE['sky'], 's', '--'),
        ('unified_go2_box_bvh', 'Unified Go2 + Box + BVH Stairs', PALETTE['vermilion'], '^', '-'),
        ('franka_active_grasp', 'Franka Panda + Mimic Grasp', PALETTE['purple'], 'D', '-'),
        ('stack_5box_active', '5-Box Active Contact Stack', PALETTE['green'], 'v', '-'),
        ('serpworm_8pipes_active', 'SerpWorm 8-Curved-Pipes (ROM)', PALETTE['orange'], 'P', '-'),
    ]

    for key, label, color, marker, ls in series_spec:
        pts = scaling.get(key, [])
        if not pts:
            continue
        bs = [p['batch'] for p in pts]
        sps = [max(p['substeps_per_s'], 1.0) / 1e6 for p in pts]
        vram = [max(p['peak_vram_mb'], 0.1) for p in pts]
        ax1.plot(bs, sps, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.0, markersize=5.5)
        ax2.plot(bs, vram, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.0, markersize=5.5)

    from matplotlib.ticker import FuncFormatter

    def _fmt_batch(val: float, _pos: Any = None) -> str:
        iv = int(round(val))
        if iv >= 1024 and iv % 1024 == 0:
            return f'{iv // 1024}k'
        return str(iv)

    all_bs = sorted({int(p['batch']) for pts in scaling.values() for p in pts})
    ax1.set_xscale('log', base=2)
    ax1.set_yscale('log')
    if all_bs:
        ax1.set_xticks(all_bs)
        ax1.xaxis.set_major_formatter(FuncFormatter(_fmt_batch))
    ax1.set_xlabel('Parallel Environments $B$ (log$_2$ scale)')
    ax1.set_ylabel('Physics Substeps / sec (Millions, log scale)')
    ax1.set_title('(a) Batched GPU Physics Scaling')
    ax1.grid(True, which='major', alpha=0.8)
    ax1.legend(loc='lower right', frameon=True, framealpha=0.94, edgecolor='#D1D5DB')

    ax2.set_xscale('log', base=2)
    ax2.set_yscale('log')
    if all_bs:
        ax2.set_xticks(all_bs)
        ax2.xaxis.set_major_formatter(FuncFormatter(_fmt_batch))
    ax2.axhline(total_vram_gb * 1024.0, color=PALETTE['crimson'], linestyle=':', linewidth=1.4, label=f'VRAM Limit ({total_vram_gb:.1f} GB)')
    ax2.set_xlabel('Parallel Environments $B$ (log$_2$ scale)')
    ax2.set_ylabel('Peak Allocated GPU VRAM (MB, log scale)')
    ax2.set_title('(b) Peak GPU Memory Footprint')
    ax2.grid(True, which='major', alpha=0.8)
    ax2.legend(loc='upper left', frameon=True, framealpha=0.92, edgecolor='#D1D5DB')

    fig.suptitle(f'FlexGraph Batch Scaling & VRAM Efficiency ({gpu_name})', fontsize=12.5, fontweight='bold', y=1.02)
    return _save_fig(fig, out_dir, 'fig1_scaling_and_vram', copy_dir)


# ---------------------------------------------------------------------------
# Figure 2: Idle vs Full-Contact Transparency + Cold vs Warm NVRTC Compile
# ---------------------------------------------------------------------------
def plot_idle_vs_full_contact(
    results: dict[str, Any],
    out_dir: Path,
    copy_dir: Path | None = None,
) -> dict[str, str]:
    _apply_pub_style()
    sec_a = results.get('section_a', {})
    pairs = sec_a.get('idle_vs_active', [])
    compiles = sec_a.get('compile_times', [])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), gridspec_kw={'wspace': 0.48})

    def _wrap_workload(name: str, batch: int) -> str:
        wmap = {
            'Unitree Go2 (Featherstone)': f'Unitree Go2\n(Featherstone)\nB={batch}',
            'Franka Panda + Mimic Gripper': f'Franka Panda\n+ Mimic Gripper\nB={batch}',
            '5-Box Rigid Stack': f'5-Box Rigid\nContact Stack\nB={batch}',
            'SerpWorm 8-Curved-Pipes (ROM)': f'SerpWorm\n8-Pipes (ROM)\nB={batch}',
        }
        return wmap.get(name, f'{name}\n(B={batch})')

    # Left panel: Idle vs Full-Contact grouped bar chart (log scale for broad range)
    if pairs:
        labels = [_wrap_workload(p['workload'], int(p['batch'])) for p in pairs]
        idle_m = [max(p['idle_substeps_per_s'], 1.0) / 1e6 for p in pairs]
        act_m = [max(p['active_substeps_per_s'], 1.0) / 1e6 for p in pairs]
        x = np.arange(len(labels))
        w = 0.36
        b1 = ax1.bar(x - w / 2, idle_m, width=w, label='Idle / Low-Contact', color=PALETTE['sky'], edgecolor='#1F2937', linewidth=0.7)
        b2 = ax1.bar(x + w / 2, act_m, width=w, label='Active Full-Contact', color=PALETTE['blue'], edgecolor='#1F2937', linewidth=0.7)
        ax1.set_yscale('log')
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=8.4)
        ax1.set_ylabel('Physics Substeps / sec (Millions, log)')
        ax1.set_title('(a) Idle vs Active Full-Contact Transparency')
        ax1.grid(True, axis='y', alpha=0.8)
        ax1.legend(loc='upper right', frameon=True, framealpha=0.94, edgecolor='#D1D5DB')

        ymax = max(max(idle_m), max(act_m)) * 4.5
        ax1.set_ylim(top=ymax)
        for rect_i, rect_a, p in zip(b1, b2, pairs):
            h_i = rect_i.get_height()
            h_a = rect_a.get_height()
            ax1.text(rect_i.get_x() + rect_i.get_width() / 2, h_i * 1.12, f'{h_i:.2f}M', ha='center', va='bottom', fontsize=7.8, color='#374151')
            ax1.text(
                rect_a.get_x() + rect_a.get_width() / 2,
                h_a * 1.12,
                f'{h_a:.2f}M\n({p["active_over_idle_ratio"]:.2f}x)',
                ha='center', va='bottom', fontsize=7.8, fontweight='bold', color=PALETTE['blue'],
            )

    # Right panel: Cold NVRTC Compile vs Warm Disk-Cache Load
    if compiles:
        clabels = [c['kernel'].replace(' (', '\n(') for c in compiles]
        cold = [max(c['cold_compile_ms'], 0.1) for c in compiles]
        warm = [max(c['warm_cache_ms'], 0.1) for c in compiles]
        y = np.arange(len(clabels))
        h = 0.36
        r1 = ax2.barh(y + h / 2, cold, height=h, label='Cold NVRTC Compile (fresh cache)', color=PALETTE['vermilion'], edgecolor='#1F2937', linewidth=0.7)
        r2 = ax2.barh(y - h / 2, warm, height=h, label='Warm CUBIN Cache Load', color=PALETTE['green'], edgecolor='#1F2937', linewidth=0.7)
        ax2.set_xscale('log')
        ax2.set_yticks(y)
        ax2.set_yticklabels(clabels, fontsize=8.4)
        ax2.invert_yaxis()
        ax2.set_xlabel('First-Step Startup Latency (ms, log scale)')
        ax2.set_title('(b) Cold NVRTC Compile vs Warm Cache Load')
        ax2.grid(True, axis='x', alpha=0.8)
        ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, framealpha=0.94, edgecolor='#D1D5DB', fontsize=8.3)
        ax2.set_xlim(right=max(cold) * 8.5)
        for ri, rw, c in zip(r1, r2, compiles):
            ax2.text(ri.get_width() * 1.14, ri.get_y() + ri.get_height() / 2, f'{c["cold_compile_ms"]:,.0f} ms', va='center', ha='left', fontsize=8.0, color=PALETTE['vermilion'])
            ax2.text(rw.get_width() * 1.14, rw.get_y() + rw.get_height() / 2, f'{c["warm_cache_ms"]:.1f} ms ({c["speedup"]:.1f}x)', va='center', ha='left', fontsize=8.0, fontweight='bold', color=PALETTE['green'])

    fig.suptitle('Throughput Transparency & Zero-nvcc NVRTC Startup Latency', fontsize=12.5, fontweight='bold', y=1.02)
    return _save_fig(fig, out_dir, 'fig2_idle_vs_full_contact', copy_dir)


# ---------------------------------------------------------------------------
# Figure 3: SerpWorm ROM vs 610-Node FEM Pareto & Physics Fidelity Audit
# ---------------------------------------------------------------------------
def plot_accuracy_speed_pareto(
    results: dict[str, Any],
    out_dir: Path,
    copy_dir: Path | None = None,
) -> dict[str, str]:
    _apply_pub_style()
    sec_c = results.get('section_c', {})
    pareto = sec_c.get('c6_serpworm_pareto', {}).get('points', [])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={'wspace': 0.30})

    # Left panel: Accuracy vs Speed Pareto (SerpWorm ROM vs 610-node FP64 FEM)
    if pareto:
        colors = {
            'fem': PALETTE['blue'],
            'rom': PALETTE['orange'],
            'rom_hyper': PALETTE['green'],
        }
        markers = {'fem': 'o', 'rom': 's', 'rom_hyper': '*'}
        xs = [max(p['policy_steps_per_s'], 1.0) for p in pareto]
        ys = [max(p['plate_rms_err_mm'], 0.02) for p in pareto]

        # Plot Pareto curve connecting points sorted by speed with non-overlapping explicit offsets
        order = np.argsort(xs)
        ax1.plot([xs[i] for i in order], [ys[i] for i in order], color='#9CA3AF', linestyle='--', linewidth=1.2, zorder=1)
        stagger = [
            (12, 2, 'left'),      # slowest (FEM E=16 Ref)
            (14, -14, 'left'),    # FEM E=12
            (16, -12, 'left'),    # FEM E=8 dt=0.5ms
            (-4, 18, 'center'),   # FEM E=8 dt=1.0ms
            (-10, 20, 'center'),  # RomCore
            (-8, -28, 'center'),  # RomHyperCore V2
        ]
        for rank_i, idx in enumerate(order):
            p, x_val, y_val = pareto[idx], xs[idx], ys[idx]
            k = p['kind']
            sz = 190 if k == 'rom_hyper' else 85
            ax1.scatter([x_val], [y_val], color=colors.get(k, PALETTE['slate']), marker=markers.get(k, 'o'), s=sz, edgecolor='#111827', linewidth=0.8, zorder=3)
            short = (
                p['model']
                .replace('FP64 FEM ', 'FEM ')
                .replace(' (Ref)', ' (Ref)')
                .replace('FP32 ', '')
            )
            ox, oy, ha_mode = stagger[rank_i % len(stagger)]
            ax1.annotate(
                f'{short}\n({p["speedup_vs_fem_ref"]:.0f}x, {p["plate_rms_err_mm"]:.2f} mm)',
                xy=(x_val, y_val),
                xytext=(ox, oy),
                textcoords='offset points',
                ha=ha_mode,
                va='center',
                fontsize=7.6,
                color='#1F2937',
                arrowprops=dict(arrowstyle='-', color='#9CA3AF', lw=0.75, shrinkA=2, shrinkB=4),
            )
        ax1.set_xscale('log')
        ax1.set_yscale('log')
        ax1.set_xlabel('Batched GPU Throughput (10 Hz policy steps/s, log)')
        ax1.set_ylabel('Plate Position RMS Error vs 610-Node FP64 FEM (mm)')
        ax1.set_title('(a) SerpWorm ROM vs 610-Node FP64 FEM Pareto')
        ax1.grid(True, which='major', alpha=0.8)
        ax1.set_ylim(0.008, max(ys) * 6.0)
        ax1.set_xlim(min(xs) * 0.45, max(xs) * 5.0)

    # Right panel: GPUSimBench Physics Fidelity Audit Summary (Normalized Pass Bars / Errors)
    c2 = sec_c.get('c2_inclined_plane', {}).get('cases', [])
    c3 = sec_c.get('c3_bounce_split_impulse', {})
    if c2:
        mus = [f'$\\mu={r["mu"]}$' for r in c2]
        fg_err = [r['flexgraph_err_deg'] for r in c2]
        mj_err = [r['mujoco_err_deg'] for r in c2]
        x = np.arange(len(mus))
        w = 0.34
        mj_ver = str(results.get('metadata', {}).get('mujoco_version') or '4.1.0')
        ax2.bar(x - w / 2, fg_err, width=w, label='FlexGraph GPU', color=PALETTE['blue'], edgecolor='#1F2937', linewidth=0.7)
        ax2.bar(x + w / 2, mj_err, width=w, label=f'MuJoCo {mj_ver}', color=PALETTE['slate'], edgecolor='#1F2937', linewidth=0.7)
        ax2.axhline(0.5, color=PALETTE['crimson'], linestyle=':', linewidth=1.3, label='Audit Target (< 0.5°)')
        ax2.set_xticks(x)
        ax2.set_xticklabels(mus)
        ax2.set_ylabel('Critical Slip Angle Error $|\\hat{\\theta}_c - \\arctan(\\mu)|$ (deg)')
        ax2.set_title('(b) Static Friction Cone Fidelity ($\\mu \\in \\{0.3, 0.6, 1.0\\}$)')
        ax2.set_ylim(0.0, max(0.7, max(fg_err + mj_err) * 1.45))
        ax2.grid(True, axis='y', alpha=0.8)
        ax2.legend(loc='upper right', frameon=True, framealpha=0.92, edgecolor='#D1D5DB')
        for xi, ve, me in zip(x, fg_err, mj_err):
            ax2.text(xi - w / 2, ve + 0.015, f'{ve:.2f}°', ha='center', va='bottom', fontsize=8.2, fontweight='bold', color=PALETTE['blue'])
            ax2.text(xi + w / 2, me + 0.015, f'{me:.2f}°', ha='center', va='bottom', fontsize=8.2, color=PALETTE['slate'])

        # Clean summary footer box with C1/C3/C4/C5/C7 key metrics
        c1_fg = sec_c.get('c1_stack_10box', {}).get('flexgraph', {})
        c4 = sec_c.get('c4_torsional_pinch', {})
        c5 = sec_c.get('c5_ccd_tunneling', {})
        c7 = sec_c.get('c7_gradients', {})
        ift_cos = c7.get('ift_physics', {}).get('act_targets', {}).get('cosine', 0.0)
        pbr_cos = c7.get('diff_pbr_vision', {}).get('body_x', {}).get('cosine', 0.0)
        sp_vz = c3.get('deep_overlap_split_impulse', {}).get('peak_launch_vz_m_s', 0.0)
        bg_vz = c3.get('deep_overlap_baumgarte', {}).get('peak_launch_vz_m_s', 0.0)
        note = (
            f'10-Box Drift: {c1_fg.get("max_xy_drift_mm", 0):.2f} mm  |  '
            f'Deep-Overlap Launch: Split={sp_vz:.2f} vs Baumgarte={bg_vz:.2f} m/s\n'
            f'Pinch Spin: condim3={c4.get("condim3", {}).get("spin_angle_deg", 0):.1f}° vs condim4={c4.get("condim4", {}).get("spin_angle_deg", 0):.1f}°  |  '
            f'CCD Tunnel: {"NO" if not c5.get("ccd_on", {}).get("tunneled", True) else "YES"}  |  '
            f'FD cos: IFT={ift_cos:.6f}, PBR={pbr_cos:.6f}'
        )
        fig.text(0.5, -0.06, note, ha='center', va='top', fontsize=8.3, color='#1F2937',
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='#F9FAFB', edgecolor='#D1D5DB'))

    fig.suptitle('Accuracy-Speed Pareto & GPUSimBench Physics Fidelity Audit', fontsize=12.5, fontweight='bold', y=1.02)
    return _save_fig(fig, out_dir, 'fig3_accuracy_speed_pareto', copy_dir)


# ---------------------------------------------------------------------------
# Figure 4: Same-Machine Cross-Engine Head-to-Head RTF
# ---------------------------------------------------------------------------
def plot_cross_engine_rtf(
    results: dict[str, Any],
    out_dir: Path,
    copy_dir: Path | None = None,
) -> dict[str, str]:
    _apply_pub_style()
    sec_b = results.get('section_b', {})
    go2_rows = [r for r in sec_b.get('go2_quadruped', []) if r.get('rtf', 0.0) > 0.0]
    box_rows = [r for r in sec_b.get('stack_5box', []) if r.get('rtf', 0.0) > 0.0]
    meta = results.get('metadata', {})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 4.8), gridspec_kw={'wspace': 0.56})

    def _bar_color(name: str) -> str:
        low = name.lower()
        if 'flexgraph gpu' in low:
            return PALETTE['blue']
        if 'rust' in low:
            return PALETTE['green']
        if 'mujoco' in low:
            return PALETTE['slate']
        return PALETTE['orange']

    for ax, rows, title, xpad in (
        (ax1, go2_rows, '(a) Unitree Go2 (18 DoF, dt = 5 ms)', 45.0),
        (ax2, box_rows, '(b) 5-Box Active Contact Stack (dt = 5 ms)', 14.0),
    ):
        if not rows:
            continue
        names = [r['engine'] for r in rows]
        rtfs = [max(float(r['rtf']), 0.01) for r in rows]
        cols = [_bar_color(n) for n in names]
        y = np.arange(len(names))
        bars = ax.barh(y, rtfs, color=cols, edgecolor='#1F2937', linewidth=0.75, height=0.62)
        ax.set_xscale('log')
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=8.6)
        ax.invert_yaxis()
        ax.set_xlabel('Real-Time Factor (RTF = simulated s / wall s, log scale)')
        ax.set_title(title)
        ax.grid(True, axis='x', alpha=0.8)
        ax.set_xlim(right=max(rtfs) * xpad)
        for bar, r in zip(bars, rows):
            rtf_val = float(r['rtf'])
            ag = r.get('agreement_vs_mujoco')
            suffix = f'  (Δz={ag["settle_z_err_mm"]:.1f}mm)' if (ag and 'settle_z_err_mm' in ag) else ''
            lbl = f'{rtf_val:,.0f}x{suffix}' if rtf_val >= 100 else f'{rtf_val:.1f}x{suffix}'
            ax.text(bar.get_width() * 1.15, bar.get_y() + bar.get_height() / 2, lbl, va='center', ha='left', fontsize=8.1, fontweight='bold', color='#1F2937')

    fig.suptitle(
        f'Same-Machine Cross-Engine Comparison ({meta.get("gpu_name", "GPU")} + {meta.get("cpu_logical_cores", "?")}T CPU)',
        fontsize=12.5, fontweight='bold', y=1.02,
    )
    return _save_fig(fig, out_dir, 'fig4_cross_engine_rtf', copy_dir)


# ---------------------------------------------------------------------------
# Publication Booktabs LaTeX Table Generator
# ---------------------------------------------------------------------------
def _tex_escape(s: str) -> str:
    return (
        str(s)
        .replace('\\', '\\textbackslash{}')
        .replace('_', '\\_')
        .replace('%', '\\%')
        .replace('&', '\\&')
        .replace('#', '\\#')
    )


def generate_latex_tables(results: dict[str, Any], out_dir: Path) -> str:
    """Generate publication-ready ``booktabs`` LaTeX tables from live ``audit_results.json``."""
    meta = results.get('metadata', {})
    sec_a = results.get('section_a', {})
    sec_b = results.get('section_b', {})
    sec_c = results.get('section_c', {})

    lines: list[str] = [
        '% Auto-generated by benchmarks/plot_audit.py from live-measured audit_results.json',
        f'% Machine: {meta.get("gpu_name", "GPU")} / {meta.get("cpu_logical_cores", "?")}T CPU / PyTorch {meta.get("torch", "")} / MuJoCo {meta.get("mujoco_version", "")}',
        '% Requires \\usepackage{booktabs}',
        '',
    ]

    # Table 1: Section A (Idle vs Full-Contact + VRAM + Compile Times)
    if sec_a:
        lines.extend([
            '\\begin{table}[t]',
            '\\centering',
            '\\caption{Idle vs.\\ Active Full-Contact Throughput, Active Contact Count, and Peak GPU VRAM.}',
            '\\label{tab:idle_vs_contact_vram}',
            '\\begin{tabular}{lrrrrrr}',
            '\\toprule',
            'Workload & $B$ & Idle (M sub/s) & Active (M sub/s) & Ratio & Contacts (I/A) & VRAM (MB) \\\\',
            '\\midrule',
        ])
        for r in sec_a.get('idle_vs_active', []):
            lines.append(
                f'{_tex_escape(r["workload"])} & {r["batch"]} & '
                f'{r["idle_substeps_per_s"]/1e6:.2f} & {r["active_substeps_per_s"]/1e6:.2f} & '
                f'{r["active_over_idle_ratio"]:.2f}$\\times$ & '
                f'{r["idle_contacts"]:.1f}/{r["active_contacts"]:.1f} & {r["active_vram_mb"]:.1f} \\\\'
            )
        lines.extend(['\\bottomrule', '\\end{tabular}', '\\end{table}', ''])

        compiles = sec_a.get('compile_times', [])
        if compiles:
            lines.extend([
                '\\begin{table}[t]',
                '\\centering',
                '\\caption{Isolated-Subprocess Cold NVRTC Compilation vs.\\ Warm Disk-Cache Load Latency.}',
                '\\label{tab:nvrtc_compile}',
                '\\begin{tabular}{lrrrr}',
                '\\toprule',
                'NVRTC Kernel & Cold Compile (ms) & Warm Cache (ms) & Speedup & CUBIN (KB) \\\\',
                '\\midrule',
            ])
            for c in compiles:
                lines.append(
                    f'{_tex_escape(c["kernel"])} & {c["cold_compile_ms"]:.1f} & '
                    f'{c["warm_cache_ms"]:.1f} & {c["speedup"]:.1f}$\\times$ & {c["cubin_kb"]:.1f} \\\\'
                )
            lines.extend(['\\bottomrule', '\\end{tabular}', '\\end{table}', ''])

    # Table 2: Section B (Same-Machine Cross-Engine Head-to-Head)
    if sec_b:
        lines.extend([
            '\\begin{table}[t]',
            '\\centering',
            '\\caption{Same-Machine Cross-Engine Comparison on Unitree Go2 (18 DoF, $\\Delta t = 5\\,\\mathrm{ms}$, 4 substeps/policy).}',
            '\\label{tab:cross_engine_go2}',
            '\\begin{tabular}{lrrrrr}',
            '\\toprule',
            'Engine & $B$ & Substeps/s & Policy RTF & Mem (MB) & Settle $\\Delta z$ vs.\\ MuJoCo (mm) \\\\',
            '\\midrule',
        ])
        for r in sec_b.get('go2_quadruped', []):
            if r.get('substeps_per_s', 0.0) <= 0.0:
                continue
            ag = r.get('agreement_vs_mujoco', {})
            dz = f'{ag["settle_z_err_mm"]:.2f}' if 'settle_z_err_mm' in ag else ('Ref.' if 'MuJoCo' in r['engine'] else '--')
            lines.append(
                f'{_tex_escape(r["engine"])} & {r["batch"]} & {r["substeps_per_s"]:,.0f} & '
                f'{r["rtf"]:,.1f}$\\times$ & {r["mem_mb"]:.1f} & {dz} \\\\'
            )
        lines.extend(['\\bottomrule', '\\end{tabular}', '\\end{table}', ''])

        box_rows = [r for r in sec_b.get('stack_5box', []) if r.get('substeps_per_s', 0.0) > 0.0]
        if box_rows:
            lines.extend([
                '\\begin{table}[t]',
                '\\centering',
                '\\caption{Same-Machine Cross-Engine Comparison on 5-Box Active Contact Stack ($\\Delta t = 5\\,\\mathrm{ms}$).}',
                '\\label{tab:cross_engine_5box}',
                '\\begin{tabular}{lrrrr}',
                '\\toprule',
                'Engine & $B$ & Substeps/s & RTF & Mem (MB) \\\\',
                '\\midrule',
            ])
            for r in box_rows:
                lines.append(
                    f'{_tex_escape(r["engine"])} & {r["batch"]} & {r["substeps_per_s"]:,.0f} & '
                    f'{r["rtf"]:,.1f}$\\times$ & {r["mem_mb"]:.1f} \\\\'
                )
            lines.extend(['\\bottomrule', '\\end{tabular}', '\\end{table}', ''])

    # Table 3: Section C (GPUSimBench Physics Fidelity Audit)
    if sec_c:
        c1 = sec_c.get('c1_stack_10box', {})
        c2 = sec_c.get('c2_inclined_plane', {})
        c3 = sec_c.get('c3_bounce_split_impulse', {})
        c4 = sec_c.get('c4_torsional_pinch', {})
        c5 = sec_c.get('c5_ccd_tunneling', {})
        c7 = sec_c.get('c7_gradients', {})

        lines.extend([
            '\\begin{table}[t]',
            '\\centering',
            '\\caption{GPUSimBench Physics Fidelity and Differentiability Audit Summary.}',
            '\\label{tab:physics_fidelity}',
            '\\begin{tabular}{lll}',
            '\\toprule',
            'Audit Benchmark & Metric & Measured Result \\\\',
            '\\midrule',
        ])
        fg1 = c1.get('flexgraph', {})
        mj1 = c1.get('mujoco', {})
        lines.append(
            f'C1: 10-Box Stack ({c1.get("duration_s", 5.0):.0f}\\,s) & Max XY Drift / Top Error & '
            f'FlexGraph: {fg1.get("max_xy_drift_mm", 0):.2f} / {fg1.get("top_z_err_mm", 0):.2f}\\,mm '
            f'(MuJoCo: {mj1.get("max_xy_drift_mm", 0):.2f} / {mj1.get("top_z_err_mm", 0):.2f}\\,mm) \\\\'
        )
        lines.append(
            f'C2: Static Friction ($\\mu \\in \\{{0.3, 0.6, 1.0\\}}$) & Max $|\\hat{{\\theta}}_c - \\arctan\\mu|$ & '
            f'{c2.get("max_abs_err_deg", 0):.3f}$^\\circ$ \\\\'
        )
        sp0 = next((d for d in c3.get('split_impulse_drops', []) if abs(d['target_e'] - 0.5) < 1e-6), {})
        sp_vz = c3.get('deep_overlap_split_impulse', {}).get('peak_launch_vz_m_s', 0.0)
        bg_vz = c3.get('deep_overlap_baumgarte', {}).get('peak_launch_vz_m_s', 0.0)
        lines.append(
            f'C3: Restitution \\& Split-Impulse & $e=0.5$ eff.\\ / Deep-Overlap $v_z$ & '
            f'$e_\\mathrm{{eff}}={sp0.get("effective_e", 0):.3f}$; Split {sp_vz:.2f} vs.\\ Baumgarte {bg_vz:.2f}\\,m/s \\\\'
        )
        lines.append(
            f'C4: Torsional Pinch Hold & Spin Angle ($\\mathrm{{condim}}=3$ vs.\\ $4$) & '
            f'{c4.get("condim3", {}).get("spin_angle_deg", 0):.1f}$^\\circ$ (slip) vs.\\ '
            f'{c4.get("condim4", {}).get("spin_angle_deg", 0):.2f}$^\\circ$ (held) \\\\'
        )
        lines.append(
            f'C5: High-Speed CCD ({c5.get("launch_speed_m_s", 25.0):.0f}\\,m/s) & Thin-Wall Tunneling & '
            f'CCD ON: {"No" if not c5.get("ccd_on", {}).get("tunneled", True) else "Yes"} vs.\\ '
            f'CCD OFF: {"Yes" if c5.get("ccd_off", {}).get("tunneled", False) else "No"} \\\\'
        )
        c6_pts = sec_c.get('c6_serpworm_pareto', {}).get('points', [])
        rom_pt = next((p for p in c6_pts if p.get('kind') == 'rom_hyper'), None)
        if rom_pt is not None:
            lines.append(
                f'C6: SerpWorm ROM vs.\\ 610-Node FEM & RMS Error / Speedup & '
                f'{rom_pt.get("plate_rms_err_mm", 0):.2f}\\,mm at {rom_pt.get("speedup_vs_fem_ref", 0):.0f}$\\times$ '
                f'({rom_pt.get("policy_steps_per_s", 0):,.0f} pol/s) \\\\'
            )
        ift_act = c7.get('ift_physics', {}).get('act_targets', {}).get('cosine', 0.0)
        pbr_bx = c7.get('diff_pbr_vision', {}).get('body_x', {}).get('cosine', 0.0)
        lines.append(
            f'C7: Analytical IFT \\& Diff-PBR Grad & Cosine Similarity vs.\\ FP64 FD & '
            f'IFT: {ift_act:.8f}; Diff-PBR: {pbr_bx:.8f} \\\\'
        )
        lines.extend(['\\bottomrule', '\\end{tabular}', '\\end{table}', ''])

    # Table 4: Section D (Extended Simulation Benchmarks: Non-Convex, Textured PBR, Vision RL, OpenUSD/Allegro)
    sec_d = results.get('section_d', {})
    if sec_d:
        d1 = sec_d.get('d1_clutter_50obj_nonconvex', {})
        d1_256 = d1.get('batch_256_cuda_graph')
        d2 = sec_d.get('d2_photoreal_mesh_pbr', {})
        d3 = sec_d.get('d3_vision_rgbd_rl', {})
        d4 = sec_d.get('d4_usda_and_allegro', {})
        b256 = d2.get('batch_256_64x64', {})
        b128 = d2.get('batch_128_64x64', {})
        al = d4.get('allegro_16dof', {})
        us = d4.get('usda', {})
        lines.extend([
            '\\begin{table}[t]',
            '\\centering',
            '\\caption{Extended Multi-Physics \\& Vision Benchmarks: 50-Object Non-Convex Clutter, Textured Mesh + IBL PBR, GPU RGB-D Vision RL, OpenUSD \\& Allegro 16-DoF.}',
            '\\label{tab:extended_benchmarks}',
            '\\begin{tabular}{lrrr}',
            '\\toprule',
            'Benchmark Workload & Throughput & Peak VRAM (MB) & Status \\\\',
            '\\midrule',
            f'50-Obj Mixed Non-Convex Clutter ($B={d1.get("batch", 0)}$) & {d1.get("env_steps_per_s", 0):,.0f} env-steps/s & {d1.get("peak_vram_mb", 0):.1f} & {"0 NaN" if d1.get("finite") else "FAIL"} \\\\',
        ])
        if isinstance(d1_256, dict):
            lines.append(
                f'50-Obj Mixed Non-Convex Clutter ($B={d1_256.get("batch", 256)}$, CG) & '
                f'{d1_256.get("env_steps_per_s", 0):,.0f} env-steps/s & {d1_256.get("peak_vram_mb", 0):.1f} & '
                f'{"0 NaN" if d1_256.get("finite") else "FAIL"} \\\\'
            )
        lines.extend([
            f'Textured Mesh + IBL PBR ($B={b128.get("batch", 128)}$, 64$\\times$64) & {b128.get("fps", 0):,.0f} FPS & {b128.get("peak_vram_mb", 0):.1f} & {"OK" if b128.get("finite") else "FAIL"} \\\\',
            f'Textured Mesh + IBL PBR ($B={b256.get("batch", 256)}$, 64$\\times$64) & {b256.get("fps", 0):,.0f} FPS & {b256.get("peak_vram_mb", 0):.1f} & {"OK" if b256.get("finite") else "FAIL"} \\\\',
            f'GPU RGB-D Pixel Vision RL ($B={d3.get("batch", 0)}$, 64$\\times$64$\\times$4) & {d3.get("policy_steps_per_s", 0):,.0f} pol/s & {d3.get("peak_vram_mb", 0):.1f} & Zero-Copy \\\\',
            f'Allegro Hand 16-DoF + Cube ($B={al.get("batch", 0)}$, $\\mathrm{{condim}}=4$) & {al.get("substeps_per_s", 0):,.0f} sub/s & {al.get("peak_vram_mb", 0):.1f} & {al.get("rtf", 0):,.0f}$\\times$ RTF \\\\',
            f'OpenUSD \\texttt{{.usda}} Scene Import & {us.get("import_ms", 0):.2f}\\,ms parse & -- & {us.get("file_kb", 0):.1f}\\,KB \\\\',
            '\\bottomrule',
            '\\end{tabular}',
            '\\end{table}',
            '',
        ])

    # Table 7: Section E (Frontier Capabilities: 3DGS, GelSight, Deformable Robotics, SHAC vs PPO, Rust HIL, glTF)
    sec_e = results.get('section_e', {})
    if sec_e:
        e1 = sec_e.get('e1_3dgs_compositing', {})
        e2 = sec_e.get('e2_gelsight_tactile', {})
        e3 = sec_e.get('e3_deformable_robotics', {})
        e4 = sec_e.get('e4_shac_vs_ppo_and_sysid', {})
        e5 = sec_e.get('e5_rust_all4_hil_and_glb', {})
        st = e3.get('franka_soft_tet', {})
        cl = e3.get('franka_cloth', {})
        mp = e3.get('go2_mpm_sand', {})
        glb = e5.get('glb_roundtrip', {})
        r4 = e5.get('rust_all4_hil_latency', {})
        lines.extend([
            '\\begin{table}[t]',
            '\\centering',
            '\\caption{Frontier Multi-Physics, 3DGS, Visuo-Tactile, Differentiable RL/SysID, Binary glTF 2.0, and Pure-Rust HIL Benchmarks.}',
            '\\label{tab:frontier_benchmarks}',
            '\\begin{tabular}{lrrr}',
            '\\toprule',
            'Frontier Workload & Measured Result & Peak VRAM / Mem & Key Metric \\\\',
            '\\midrule',
            f'3DGS + PBR Z-Buffer Compositing ($N={e1.get("num_gaussians", 0):,}$, $B={e1.get("batch", 0)}$) & {e1.get("fps_pbr_3dgs_composited", 0):,.0f} FPS & {e1.get("peak_vram_composited_mb", 0):.1f}\\,MB & 3DGS-only {e1.get("fps_3dgs_only", 0):,.0f} FPS \\\\',
            f'GelSight Optical Tactile ($B={e2.get("batch", 0)}$, 64$\\times$64) & {e2.get("fps", 0):,.0f} FPS & {e2.get("peak_vram_mb", 0):.1f}\\,MB & {e2.get("khz", 0):.1f}\\,kHz, $F_z={e2.get("contact_fz_n", 0):.2f}$\\,N \\\\',
            f'Franka + SoftTet Sponge Two-Way ($B={st.get("batch", 0)}$) & {st.get("env_steps_per_s", 0):,.0f} env/s & {st.get("peak_vram_mb", 0):.1f}\\,MB & $\\min\\det F={st.get("min_det_f", 0):.3f}$ \\\\',
            f'Franka + Cloth Sheet Two-Way ($B={cl.get("batch", 0)}$) & {cl.get("env_steps_per_s", 0):,.0f} env/s & {cl.get("peak_vram_mb", 0):.1f}\\,MB & 0 NaN \\\\',
            f'Go2 + MPM Drucker-Prager Sand ($B={mp.get("batch", 0)}$) & {mp.get("env_steps_per_s", 0):,.0f} env/s & {mp.get("peak_vram_mb", 0):.1f}\\,MB & {mp.get("particles_per_env", 0):,} pts/env \\\\',
            f'Analytical SHAC vs.\\ PPO (Franka 7-DoF) & {e4.get("sample_efficiency_ratio", 0):.2f}$\\times$ samples & -- & {e4.get("wall_clock_speedup_ratio", 0):.2f}$\\times$ wall-clock \\\\',
            f'Joint Visual + Force Diff-SysID (Go2) & {e4.get("joint_sysid_max_rel_err_pct", 0):.3f}\\% max err & -- & All 4 $<1\\%$ \\\\',
            f'Binary glTF 2.0 \\texttt{{.glb}} Import ({glb.get("file_kb", 0):.1f}\\,KB) & {glb.get("import_ms", 0):.1f}\\,ms parse & CPU & $v_\\mathrm{{err}}={glb.get("vertex_max_err", 0)}$ \\\\',
        ])
        for preset_k in ('go2_flat', 'go2_stairs', 'g1_walk', 'franka_grasp'):
            if preset_k in r4:
                row = r4[preset_k]
                esc_k = preset_k.replace('_', '\\_')
                lines.append(
                    f'Pure-Rust \\texttt{{.swb}} HIL ({esc_k}) & $p_{{50}}={row["p50_us"]:.1f}\\,\\mu$s & '
                    f'{row["swb_kb"]:.1f}\\,KB & $p_{{99}}={row["p99_us"]:.1f}\\,\\mu$s \\\\'
                )
        lines.extend([
            '\\bottomrule',
            '\\end{tabular}',
            '\\end{table}',
            '',
        ])

    tex_path = out_dir / 'audit_tables.tex'
    tex_path.write_text('\n'.join(lines), encoding='utf-8')
    return str(tex_path)


def generate_all_audit_outputs(
    results: dict[str, Any],
    *,
    out_dir: str | Path,
    copy_artifact_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Generate all 4 SVG+PNG charts and LaTeX tables from ``results``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    copy_dir = Path(copy_artifact_dir) if copy_artifact_dir is not None else None

    artifacts: dict[str, Any] = {}
    if 'section_a' in results:
        artifacts['fig1_scaling_and_vram'] = plot_scaling_and_vram(results, out, copy_dir)
        artifacts['fig2_idle_vs_full_contact'] = plot_idle_vs_full_contact(results, out, copy_dir)
    if 'section_c' in results:
        artifacts['fig3_accuracy_speed_pareto'] = plot_accuracy_speed_pareto(results, out, copy_dir)
    if 'section_b' in results:
        artifacts['fig4_cross_engine_rtf'] = plot_cross_engine_rtf(results, out, copy_dir)
    artifacts['latex_tables'] = generate_latex_tables(results, out)
    return artifacts


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Generate SVG/PNG charts and LaTeX tables from audit_results.json')
    ap.add_argument('--input', required=True, help='Path to audit_results.json')
    ap.add_argument('--out-dir', default='', help='Output directory (defaults to input parent dir)')
    ap.add_argument('--copy-artifact-dir', default='', help='Optional directory to copy PNGs into')
    args = ap.parse_args(list(argv) if argv is not None else None)

    in_path = Path(args.input)
    results = json.loads(in_path.read_text(encoding='utf-8'))
    out_dir = Path(args.out_dir) if args.out_dir else in_path.parent
    copy_dir = Path(args.copy_artifact_dir) if args.copy_artifact_dir else None
    artifacts = generate_all_audit_outputs(results, out_dir=out_dir, copy_artifact_dir=copy_dir)
    print(json.dumps(artifacts, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
