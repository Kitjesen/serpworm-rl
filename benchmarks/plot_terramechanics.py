"""Publication-grade 3-panel Terramechanics Calibration & Full-Bearing MPM Figure Generator.

Reads live-measured ``benchmarks/results/terramechanics_validation.json`` and exports:
  - ``fig6_terramechanics_validation.svg`` (editable vector SVG with real fonts)
  - ``fig6_terramechanics_validation.png`` (300-DPI raster PNG)
  - Optional copy of the PNG into an artifact directory.

Panels:
  (a) Granular Column Collapse — Measured Angle of Repose vs. Theoretical Drucker-Prager phi
  (b) Bekker-Wong Plate Sinkage Curve (p vs. z) & Power-Law Fit (p = k * z^n, R^2)
  (c) Anisotropic Ratchet Wheel Drawbar Pull vs. Slip & 100%-MPM Full-Bearing SerpWorm Summary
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
DEFAULT_INPUT = REPO_ROOT / 'benchmarks' / 'results' / 'terramechanics_validation.json'
DEFAULT_OUT_DIR = REPO_ROOT / 'benchmarks' / 'results'

# Okabe-Ito colorblind-safe academic palette (consistent with plot_audit.py & fig5)
PALETTE = {
    'blue': '#0072B2',
    'orange': '#D55E00',
    'green': '#009E73',
    'amber': '#E69F00',
    'purple': '#CC79A7',
    'slate': '#475569',
    'ink': '#0F172A',
    'grid': '#E2E8F0',
}


def plot_terramechanics_validation(
    data: dict[str, Any],
    *,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    copy_artifact_dir: str | Path | None = None,
) -> dict[str, str]:
    """Generate editable 3-panel SVG + 300-DPI PNG ``fig6_terramechanics_validation``."""
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
        'font.size': 9.5,
        'axes.titlesize': 10.5,
        'axes.titleweight': 'bold',
        'axes.labelsize': 9.5,
        'axes.edgecolor': '#334155',
        'axes.linewidth': 0.8,
        'grid.color': PALETTE['grid'],
        'grid.linewidth': 0.7,
        'svg.fonttype': 'none',
    })

    exp1 = data['exp1_repose']
    exp2 = data['exp2_bekker_wong']
    exp3 = data['exp3_aniso_drawbar']
    fb = data['full_bearing_serpworm']

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7), constrained_layout=True)

    # -----------------------------------------------------------------------
    # Panel (a): Granular Column Collapse — Angle of Repose vs Theory
    # -----------------------------------------------------------------------
    ax = axes[0]
    phi = np.asarray(exp1['phi_theory_deg'], dtype=np.float64)
    theta = np.asarray(exp1['theta_measured_deg'], dtype=np.float64)
    mae = float(exp1['mean_abs_error_deg'])
    n_p1 = int(exp1.get('n_particles', 0))
    e_kpa = float(exp1.get('youngs_modulus_pa', 250000.0)) / 1e3

    diag = np.linspace(25.0, 43.0, 60)
    ax.fill_between(diag, diag - 3.5, diag + 3.5, color='#CBD5E1', alpha=0.35, label='±3.5° Calibration Band')
    ax.plot(diag, diag, color=PALETTE['slate'], lw=1.4, ls='--', label='Ideal $\\hat{\\theta} = \\phi$')
    ax.plot(phi, theta, color=PALETTE['blue'], lw=2.2, marker='o', markersize=7.5,
            markeredgecolor='#0F172A', markeredgewidth=0.8, label='MLS-MPM Measured', zorder=4)

    offsets = [(0, 12), (16, -15), (0, -16)]
    for x_v, y_v, (ox, oy) in zip(phi, theta, offsets):
        ax.annotate(
            f'{y_v:.2f}°',
            xy=(x_v, y_v),
            xytext=(ox, oy),
            textcoords='offset points',
            ha='center',
            fontsize=8.6,
            fontweight='bold',
            color=PALETTE['blue'],
        )

    ax.set_xlim(25.5, 42.5)
    ax.set_ylim(25.5, 42.5)
    ax.set_xticks([28, 31, 34, 37, 40])
    ax.set_yticks([28, 31, 34, 37, 40])
    ax.set_xlabel('Drucker-Prager Friction Angle $\\phi$ (deg)')
    ax.set_ylabel('Measured Settled Repose Angle $\\hat{\\theta}$ (deg)')
    ax.set_title('(a) Granular Column Collapse: Angle of Repose')
    ax.grid(True, alpha=0.85)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='upper left', frameon=True, framealpha=0.93, fontsize=8.2)
    ax.text(
        0.97, 0.06,
        f'Monotonic: {"Yes" if exp1.get("monotonic") else "No"}\n'
        f'MAE = {mae:.2f}°\n'
        f'{n_p1/1e3:.1f}k grains, $E$={e_kpa:.0f} kPa',
        transform=ax.transAxes, ha='right', va='bottom', fontsize=8.3, fontweight='bold', color=PALETTE['ink'],
        bbox=dict(boxstyle='round,pad=0.35', facecolor='#F8FAFC', edgecolor='#CBD5E1', lw=0.9),
    )

    # -----------------------------------------------------------------------
    # Panel (b): Bekker-Wong Plate Sinkage Curve (p = k * z^n)
    # -----------------------------------------------------------------------
    ax = axes[1]
    z_mm = np.asarray(exp2['sinkage_mm'], dtype=np.float64)
    p_kpa = np.asarray(exp2['pressures_pa'], dtype=np.float64) / 1e3
    k_val = float(exp2['k_pa_per_m_n'])
    n_exp = float(exp2['n_exponent'])
    r2_val = float(exp2['r2'])
    b_mm = float(exp2['plate_width_m']) * 1e3

    z_grid_mm = np.linspace(0.0, max(z_mm) * 1.08, 120)
    p_fit_kpa = (k_val * ((z_grid_mm / 1e3) ** n_exp)) / 1e3

    ax.plot(z_grid_mm, p_fit_kpa, color=PALETTE['green'], lw=2.3, ls='-',
            label=f'Bekker-Wong Fit ($p = k z^n$)', zorder=2)
    ax.scatter(z_mm, p_kpa, color=PALETTE['blue'], s=58, edgecolor='#0F172A',
               linewidth=0.85, label=f'MPM Plate ($b={b_mm:.0f}$ mm)', zorder=4)

    ax.set_xlim(0.0, max(z_mm) * 1.12)
    ax.set_ylim(0.0, max(p_kpa) * 1.18)
    ax.set_xlabel('Steady Plate Sinkage $z$ (mm)')
    ax.set_ylabel('Normal Ground Pressure $p$ (kPa)')
    ax.set_title('(b) Bekker-Wong Plate Sinkage Calibration')
    ax.grid(True, alpha=0.85)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='upper left', frameon=True, framealpha=0.93, fontsize=8.3)
    ax.text(
        0.97, 0.06,
        f'$k = {k_val/1e3:.1f}$ kPa/m$^n$\n'
        f'$n = {n_exp:.3f}$\n'
        f'$R^2 = {r2_val:.4f}$',
        transform=ax.transAxes, ha='right', va='bottom', fontsize=8.5, fontweight='bold', color=PALETTE['ink'],
        bbox=dict(boxstyle='round,pad=0.35', facecolor='#F8FAFC', edgecolor='#CBD5E1', lw=0.9),
    )

    # -----------------------------------------------------------------------
    # Panel (c): Anisotropic Ratchet Wheel Traction + Full-Bearing SerpWorm
    # -----------------------------------------------------------------------
    ax = axes[2]
    slips = np.asarray(exp3['slip_ratios'], dtype=np.float64)
    f_rev = np.asarray(exp3['f_rev_n'], dtype=np.float64)
    f_fwd = np.asarray(exp3['f_fwd_n'], dtype=np.float64)
    mean_ratio = float(exp3['mean_active_ratio'])
    peak_ratio = float(exp3['peak_ratio'])
    f_norm = float(exp3.get('normal_load_n', 2.0))

    ax.fill_between(slips, f_fwd, f_rev, where=(f_rev >= f_fwd), interpolate=True,
                    color=PALETTE['blue'], alpha=0.14, label='Net Propulsive Traction')
    ax.plot(slips, f_rev, color=PALETTE['blue'], lw=2.3, marker='o', markersize=6.8,
            markeredgecolor='#0F172A', markeredgewidth=0.75, label='Locked Backward Bite ($F_\\mathrm{rev}$)')
    ax.plot(slips, f_fwd, color=PALETTE['orange'], lw=2.2, ls='--', marker='s', markersize=6.2,
            markeredgecolor='#0F172A', markeredgewidth=0.75, label='Free-Rolling Drag ($F_\\mathrm{fwd}$)')

    # Annotate peak traction ratio cleanly above the peak slip point in open space
    ratios = np.asarray(exp3.get('traction_ratios', []), dtype=np.float64)
    if ratios.size == slips.size and ratios.size > 0:
        peak_idx = int(np.argmax(ratios))
    else:
        peak_idx = len(slips) - 1
    peak_xy = (float(slips[peak_idx]), float(f_rev[peak_idx]))
    peak_offset = (-18, 22) if peak_idx < len(slips) - 1 else (-48, 16)
    ax.annotate(
        f'Peak {peak_ratio:.1f}x (@ $s={peak_xy[0]:.2f}$)\n(Mean {mean_ratio:.1f}x)',
        xy=peak_xy,
        xytext=peak_offset,
        textcoords='offset points',
        ha='center',
        va='bottom',
        fontsize=8.2,
        fontweight='bold',
        color=PALETTE['blue'],
        arrowprops=dict(arrowstyle='->', color=PALETTE['blue'], lw=1.0, shrinkA=2, shrinkB=5),
    )

    ax.set_xlim(-0.03, 0.76)
    ax.set_ylim(-0.08, max(f_rev) * 1.38)
    ax.set_xlabel('Wheel Slip Ratio $s$')
    ax.set_ylabel(f'Steady Horizontal Force (N, $F_N={f_norm:.1f}$ N)')
    ax.set_title('(c) Anisotropic Ratchet Traction & Full-Bearing MPM')
    ax.grid(True, alpha=0.85)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='upper left', frameon=True, framealpha=0.93, fontsize=8.0)

    # Full-bearing 100% MPM SerpWorm callout anchored cleanly in bottom-right above F_fwd curve
    fz_m = float(fb['mean_total_fz_n'])
    w_n = float(fb['robot_weight_n'])
    fz_err_pct = float(fb['fz_rel_err']) * 100.0
    n_fb = int(fb['n_particles'])
    dist_m = float(fb['forward_distance_m'])
    if 'wake_left_mean_dh_mm' in fb and 'wake_right_mean_dh_mm' in fb:
        l_rut = float(fb['wake_left_mean_dh_mm'])
        r_rut = float(fb['wake_right_mean_dh_mm'])
        rut_line = f'Crawl +{dist_m:.2f} m | Ruts {l_rut:.1f}/{r_rut:.1f} mm'
    else:
        rut_mm = float(fb['rut_depth_mm'])
        rut_line = f'Crawl +{dist_m:.2f} m | Rut {rut_mm:.1f} mm'
    ax.text(
        0.97, 0.19,
        f'100% MPM SerpWorm (no floor):\n'
        f'{n_fb:,} grains, $E$={float(fb["youngs_modulus_pa"])/1e3:.0f} kPa\n'
        f'$F_z$={fz_m:.2f} / {w_n:.2f} N ({fz_err_pct:.2f}% err)\n'
        f'{rut_line}',
        transform=ax.transAxes, ha='right', va='bottom', fontsize=7.6, fontweight='bold', color=PALETTE['ink'],
        bbox=dict(boxstyle='round,pad=0.35', facecolor='#FFFBEB', edgecolor='#F59E0B', lw=0.95),
    )

    fig.suptitle(
        f'Klár-2016 Drucker-Prager MLS-MPM Terramechanics Calibration & Validation ({data.get("gpu", "GPU")})',
        fontsize=11.8, fontweight='bold',
    )

    svg_p = out / 'fig6_terramechanics_validation.svg'
    png_p = out / 'fig6_terramechanics_validation.png'
    fig.savefig(svg_p, format='svg')
    fig.savefig(png_p, format='png', dpi=300)
    plt.close(fig)

    paths = {'svg': str(svg_p), 'png': str(png_p)}
    if copy_artifact_dir is not None:
        cp_dir = Path(copy_artifact_dir)
        cp_dir.mkdir(parents=True, exist_ok=True)
        dst = cp_dir / 'fig6_terramechanics_validation.png'
        shutil.copy2(png_p, dst)
        paths['artifact_png'] = str(dst)
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Plot 3-panel Terramechanics Validation Figure (fig6)')
    ap.add_argument('--input', default=str(DEFAULT_INPUT), help='Path to terramechanics_validation.json')
    ap.add_argument('--out-dir', default=str(DEFAULT_OUT_DIR), help='Output directory for SVG and PNG')
    ap.add_argument('--copy-artifact-dir', default='', help='Optional artifact directory to copy PNG into')
    args = ap.parse_args(list(argv) if argv is not None else None)

    in_path = Path(args.input)
    data = json.loads(in_path.read_text(encoding='utf-8'))
    copy_dir = Path(args.copy_artifact_dir) if args.copy_artifact_dir else None
    paths = plot_terramechanics_validation(data, out_dir=Path(args.out_dir), copy_artifact_dir=copy_dir)
    print(json.dumps(paths, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
