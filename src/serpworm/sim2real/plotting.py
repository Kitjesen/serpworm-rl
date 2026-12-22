"""Publication-grade v5 True-Dynamics Real-to-Sim alignment and ablation figures."""
from __future__ import annotations

from pathlib import Path
import shutil
from typing import Any

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch
import matplotlib.pyplot as plt
import numpy as np

from serpworm.sim2real.dataset import ENV_DT, GAIT_COLORS, GAIT_ORDER
from serpworm.sim2real.metrics import CHI2_95_2D

PANEL_TITLES_ZH = {
    'F30': '直线 30°（时序/跨日留出 9 组）',
    'F40': '直线 40°（时序留出 9 组）',
    'L30': '左转 30°（时序留出 9 组）',
    'R30': '右转 30°（零样本镜像 18 组）',
}
TICK_LABELS_ZH = {
    'F30': '直线 30°',
    'F40': '直线 40°',
    'L30': '左转 30°',
    'R30': '右转 30°',
}


def _configure_cjk(repo_root: Path) -> None:
    for fp in (
        repo_root / 'assets' / 'fonts' / 'msyh.ttc',
        repo_root / 'assets' / 'fonts' / 'msyhbd.ttc',
        Path(r'C:\Windows\Fonts\msyh.ttc'),
    ):
        if fp.is_file():
            try:
                font_manager.fontManager.addfont(str(fp))
                prop = font_manager.FontProperties(fname=str(fp))
                plt.rcParams['font.sans-serif'] = [prop.get_name(), 'DejaVu Sans']
                break
            except Exception:
                continue
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['figure.dpi'] = 150
    plt.rcParams['savefig.dpi'] = 300


def _add_cov_ellipse(
    ax: plt.Axes,
    pts_xy: np.ndarray,
    color: str,
    *,
    chi2_val: float = CHI2_95_2D,
    label: str | None = None,
) -> None:
    mu = pts_xy.mean(axis=0)
    cov = np.cov(pts_xy.T, ddof=1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-12)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    angle_deg = float(np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0])))
    width = 2.0 * np.sqrt(chi2_val * eigvals[0])
    height = 2.0 * np.sqrt(chi2_val * eigvals[1])
    el = Ellipse(
        xy=(float(mu[0]), float(mu[1])),
        width=width,
        height=height,
        angle=angle_deg,
        facecolor=color,
        alpha=0.10,
        edgecolor=color,
        linewidth=1.5,
        linestyle='--',
        zorder=4,
        label=label,
    )
    ax.add_patch(el)


def _render_fig1_mc_alignment(
    data: dict[str, Any],
    mc_suite: dict[str, dict[str, Any]],
    report: dict[str, Any],
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(16.5, 8.6), facecolor='white')
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.34, wspace=0.25, left=0.055, right=0.985, top=0.86, bottom=0.115)
    t_s = np.arange(901, dtype=np.float64) * ENV_DT
    metrics = report['metrics']
    cal = report['calibrated_params']

    fig.suptitle(
        '五体节木板真机 vs 纯开环动力学仿真（v5.2 · 30 组早段标定 / 45 组严格留出与右转零样本）',
        fontsize=13.5, fontweight='bold', y=0.955, color='#111827',
    )
    fig.text(
        0.5, 0.915,
        f"纯正弦指令 (30°/40°, Δφ=60°, 零回放) | 统一木板摩擦 μ={cal['wheel_mu']:.3f}, τ_lim={cal['yaw_torque_limit_nm']:.2f} N·m, "
        f"中位腱预紧 θ_0={cal['servo_neutral_deg']:.1f}° (T_rest={cal['rest_tendon_tension_n']:.2f} N) | n_MC={report['n_mc_per_gait']}",
        ha='center', fontsize=9.5, color='#374151',
    )

    for col, g in enumerate(GAIT_ORDER):
        sg = data['gaits'][g]
        te_tr = sg['test_trials']
        mc = mc_suite[g]
        mg = metrics[g]
        c = GAIT_COLORS[g]

        # ---- Top Row: Equal-Aspect XY Trajectories + 95% 2D Mahalanobis Ellipse ----
        ax_xy = fig.add_subplot(gs[0, col])
        sim_x = mc['mc_x'][:, :901]
        sim_y = mc['mc_y'][:, :901]
        for i in range(sim_x.shape[0]):
            ax_xy.plot(sim_x[i], sim_y[i], color=c, alpha=0.14, lw=0.7, zorder=1)
        ax_xy.plot(sim_x.mean(axis=0), sim_y.mean(axis=0), color=c, lw=2.0, ls='--', zorder=3, label='MC 均值')
        _add_cov_ellipse(ax_xy, np.column_stack([sim_x[:, 900], sim_y[:, 900]]), c, label='95% 2D 椭圆')

        for tr in te_tr:
            is_oct29 = (g == 'F30' and tr['date'] == '20261029')
            rcol = '#7C3AED' if is_oct29 else '#111827'
            ax_xy.plot(tr['x'][:901], tr['y'][:901], color=rcol, alpha=0.55 if is_oct29 else 0.35, lw=1.0, zorder=2)
            if np.isfinite(tr['x9']) and np.isfinite(tr['y9']):
                ax_xy.scatter([tr['x9']], [tr['y9']], s=18, color=rcol, edgecolor='white', lw=0.4, zorder=5)

        ax_xy.set_aspect('equal', adjustable='datalim')
        ax_xy.grid(True, color='#E5E7EB', lw=0.6)
        ax_xy.set_title(PANEL_TITLES_ZH[g], fontsize=10.2, fontweight='bold', color='#111827', pad=6)
        ax_xy.set_xlabel('$x$ (m)', fontsize=9)
        if col == 0:
            ax_xy.set_ylabel('$y$ (m)', fontsize=9)

        # Strictly held-out test metrics in box matching panel title!
        box_txt = (
            f"$v$: 实 {mg['real_test_v_mean']:.3f} / 仿 {mg['mc_v_mean']:.3f} ({mg['test_v_err_pct']:.1f}%)\n"
            f"$v_{{\\mathrm{{lat}}}}$: 实 {mg['real_test_v_lat_mean']:.3f} / 仿 {mg['mc_v_lat_mean']:.3f}\n"
            f"2D(x,y)覆盖: {mg['cov_2d_xy9_pct']:.1f}%\n"
            f"离散比 $\\sigma_{{\\mathrm{{MC}}}}/\\sigma_{{\\mathrm{{real}}}}$: {mg['disp_ratio']['y9']:.2f}×"
        )
        ax_xy.text(
            0.03, 0.96, box_txt, transform=ax_xy.transAxes, va='top', ha='left', fontsize=7.6,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#D1D5DB', alpha=0.90),
            zorder=6,
        )

        # ---- Bottom Row: Heading h(t) with MC mean ± 2σ band ----
        ax_h = fig.add_subplot(gs[1, col])
        sim_h = mc['mc_hdg_deg'][:, :901]
        hm = sim_h.mean(axis=0)
        hs = sim_h.std(axis=0, ddof=1)
        ax_h.fill_between(t_s, hm - 2.0 * hs, hm + 2.0 * hs, color=c, alpha=0.18, zorder=1)
        ax_h.plot(t_s, hm, color=c, lw=1.9, ls='--', zorder=3)
        for tr in te_tr:
            is_oct29 = (g == 'F30' and tr['date'] == '20261029')
            rcol = '#7C3AED' if is_oct29 else '#111827'
            nt = min(901, len(tr['hdg_deg']))
            ax_h.plot(t_s[:nt], tr['hdg_deg'][:nt], color=rcol, alpha=0.48 if is_oct29 else 0.30, lw=0.9, zorder=2)

        ax_h.grid(True, color='#E5E7EB', lw=0.6)
        ax_h.set_xlabel('$t$ (s)', fontsize=9)
        if col == 0:
            ax_h.set_ylabel('航向角 $\\psi$ (°)', fontsize=9)
        h_txt = (
            f"偏航率: {mg['real_test_yr_mean']:+.2f} / {mg['mc_yr_mean']:+.2f} °/s\n"
            f"$1f$ 摆幅: {mg['real_test_hdg_1f_mean']:.1f}° / {mg['mc_hdg_1f_mean']:.1f}°\n"
            f"$h_0$: {mg['real_test_hdg_0_mean']:+.1f}° / {mg['mc_hdg_0_mean']:+.1f}°\n"
            f"$h_9$: {mg['real_test_hdg_9s_mean']:+.1f}° / {mg['mc_hdg_9s_mean']:+.1f}°"
        )
        ax_h.text(
            0.03, 0.96, h_txt, transform=ax_h.transAxes, va='top', ha='left', fontsize=7.6,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#D1D5DB', alpha=0.90),
            zorder=6,
        )

    handles = [
        Line2D([0], [0], color='#111827', lw=1.2, alpha=0.6, label='留出/零样本真机试次'),
        Line2D([0], [0], color='#7C3AED', lw=1.3, alpha=0.8, label='F30 跨日真机 (10/29)'),
        Line2D([0], [0], color='#1F6FEB', lw=2.0, ls='--', label='v5 开环 MC 均值'),
        Patch(facecolor='#1F6FEB', alpha=0.18, label='MC 95% 置信带 (±2σ)'),
        Patch(facecolor='#1F6FEB', alpha=0.10, edgecolor='#1F6FEB', lw=1.5, ls='--', label='95% 2D 终点椭圆'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, 0.012))
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _render_fig2_5imu_and_ablation(
    data: dict[str, Any],
    mc_suite: dict[str, dict[str, Any]],
    report: dict[str, Any],
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(15.5, 9.6), facecolor='white')
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.24, left=0.065, right=0.975, top=0.89, bottom=0.08)
    metrics = report['metrics']
    ab = report['ablation_heldout_test_split']

    fig.suptitle(
        '五节 IMU 动力学一致性、留出波形及 v2→v5 严格对比',
        fontsize=13.5, fontweight='bold', y=0.955, color='#111827',
    )
    fig.text(
        0.5, 0.918,
        '所有指标均严格在时序/跨日留出集（F30/F40/L30）及右转零样本集（R30）上按同一口径重算；代表波形全部取自留出试次',
        ha='center', fontsize=9.3, color='#374151',
    )

    # ---- (a) 5-Segment IMU wz RMS across all 4 gaits ----
    ax_a = fig.add_subplot(gs[0, 0])
    segs = np.arange(1, 6)
    offsets = {'F30': -0.18, 'F40': -0.06, 'L30': 0.06, 'R30': 0.18}
    max_y_a = 0.0
    for g in GAIT_ORDER:
        mg = metrics[g]
        c = GAIT_COLORS[g]
        r_m = np.asarray(mg['real_test_wz5_mean'], dtype=np.float64)
        r_s = np.asarray(mg['real_test_wz5_std'], dtype=np.float64)
        s_m = np.asarray(mg['mc_wz5_mean'], dtype=np.float64)
        s_s = np.asarray(mg['mc_wz5_std'], dtype=np.float64)
        max_y_a = max(max_y_a, float(np.nanmax(r_m + r_s)), float(np.nanmax(s_m + s_s)))
        ax_a.errorbar(segs + offsets[g] - 0.015, r_m, yerr=r_s, fmt='o', color=c, ms=4.8, lw=1.2, capsize=2, label=f'{TICK_LABELS_ZH[g]} 实测')
        ax_a.errorbar(segs + offsets[g] + 0.015, s_m, yerr=s_s, fmt='s', color=c, mfc='white', ms=4.8, lw=1.2, ls='--', capsize=2, label=f'{TICK_LABELS_ZH[g]} v5')
    if max_y_a > 0.0:
        ax_a.set_ylim(0.0, max_y_a * 1.24)
    ax_a.set_xticks(segs)
    ax_a.set_xticklabels([f'S{i}' for i in segs])
    ax_a.set_ylabel('$\\omega_z$ RMS (rad/s)', fontsize=9.5)
    ax_a.set_title('(a) 五体节 IMU 角速度分布（实心=留出实测，空心=v5）', fontsize=10.5, fontweight='bold')
    ax_a.grid(True, color='#E5E7EB', lw=0.6)
    ax_a.legend(ncol=4, fontsize=6.9, frameon=True, facecolor='white', framealpha=0.88, loc='upper center')

    # ---- (b) Held-out Test Rep S3 wz Waveforms (F30 & Zero-Shot F40) ----
    ax_b = fig.add_subplot(gs[0, 1])
    t_show = np.arange(0, 450, dtype=np.float64) * ENV_DT
    for g, y_off in (('F30', 0.0), ('F40', 5.5)):
        rep = data['gaits'][g]['rep']
        mc = mc_suite[g]
        mg = metrics[g]
        c = GAIT_COLORS[g]
        rw = rep['wz_t'][:450]
        sw = mc['mc_wz_t'][:, :450]
        sm = sw.mean(axis=0)
        ss = sw.std(axis=0, ddof=1)
        ax_b.fill_between(t_show, sm - 2 * ss + y_off, sm + 2 * ss + y_off, color=c, alpha=0.16)
        ax_b.plot(t_show, sm + y_off, color=c, lw=1.5, ls='--', label=f'{TICK_LABELS_ZH[g]} v5 均值')
        ax_b.plot(t_show, rw + y_off, color='#111827', lw=1.0, alpha=0.85, label=f"{TICK_LABELS_ZH[g]} 留出 {rep['id']}")
        wf = mg['wave_all_test']
        ax_b.text(
            0.02, 0.96 if y_off > 0 else 0.44,
            f"{TICK_LABELS_ZH[g]} 全留出×{mg['n_mc_valid']}MC: $r$={wf['wz_r_mean']:.3f}±{wf['wz_r_std']:.3f}, "
            f"RMSE={wf['wz_rmse_mean']:.2f} rad/s | $3f$={mg['real_test_w3_S3_mean']:.2f}/{mg['mc_w3_S3_mean']:.2f}",
            transform=ax_b.transAxes, fontsize=7.6, va='top',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#D1D5DB', alpha=0.90),
        )
    ax_b.set_xlabel('$t$ (s)', fontsize=9.5)
    ax_b.set_ylabel('S3 $\\omega_z$ (rad/s, F40 上移 5.5)', fontsize=9.5)
    ax_b.set_title('(b) 留出代表试次 S3 角速度波形与涌现三次谐波', fontsize=10.5, fontweight='bold')
    ax_b.grid(True, color='#E5E7EB', lw=0.6)
    ax_b.legend(ncol=2, fontsize=7.4, loc='lower right', frameon=True, facecolor='white', framealpha=0.88)

    # ---- (c) Apples-to-Apples Ablation on Held-Out Test Split (v2 vs v3 vs v4.1 vs v5) ----
    ax_c = fig.add_subplot(gs[1, 0])
    x = np.arange(len(GAIT_ORDER))
    bw = 0.19
    ver_cfg = [
        ('v2', 'v2 基线', '#9CA3AF'),
        ('v3', 'v3 真实物理', '#60A5FA'),
        ('v4_1', 'v4.1 回放+分区', '#F59E0B'),
        ('v5', 'v5 纯开环动力学', '#10B981'),
    ]
    max_val_c = 0.0
    for idx_v, (vk, vl, vc) in enumerate(ver_cfg):
        vals = [ab.get(vk, {}).get(g, {}).get('v_lat_err_pct', np.nan) for g in GAIT_ORDER]
        fin_vals = [float(v) for v in vals if np.isfinite(v)]
        if fin_vals:
            max_val_c = max(max_val_c, max(fin_vals))
        bars = ax_c.bar(x + (idx_v - 1.5) * bw, vals, width=bw, color=vc, edgecolor='white', lw=0.5, label=vl)
        for b, val in zip(bars, vals):
            if np.isfinite(val):
                ax_c.text(b.get_x() + b.get_width() / 2, val + 1.0, f'{val:.0f}', ha='center', va='bottom', fontsize=6.6)
    if max_val_c > 0.0:
        ax_c.set_ylim(0.0, max_val_c * 1.26)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([TICK_LABELS_ZH[g] for g in GAIT_ORDER])
    ax_c.set_ylabel('侧滑 $v_{\\mathrm{lat}}$ 相对误差 (%)', fontsize=9.5)
    ax_c.set_title('(c) 同口径留出测试集对比（$v_{\\mathrm{lat}}$ 误差，越小越好）', fontsize=10.5, fontweight='bold')
    ax_c.grid(True, axis='y', color='#E5E7EB', lw=0.6)
    ax_c.legend(ncol=2, fontsize=7.8, loc='upper right', frameon=True, facecolor='white', framealpha=0.88)

    # ---- (d) Distributional Rigor: 2D Coverage & Dispersion Ratio ----
    ax_d = fig.add_subplot(gs[1, 1])
    cov_xy = [metrics[g]['cov_2d_xy9_pct'] for g in GAIT_ORDER]
    cov_yv = [metrics[g]['cov_2d_y9_v_pct'] for g in GAIT_ORDER]
    v_err = [metrics[g]['test_v_err_pct'] for g in GAIT_ORDER]
    disp_y = [metrics[g]['disp_ratio']['y9'] for g in GAIT_ORDER]
    w_d = 0.28
    b1 = ax_d.bar(x - 0.5 * w_d, cov_xy, width=w_d, color='#2563EB', label='2D (x9, y9) 95% 覆盖 (%)')
    b2 = ax_d.bar(x + 0.5 * w_d, cov_yv, width=w_d, color='#0D9488', label='2D (y9, v) 95% 覆盖 (%)')
    for b, val in list(zip(b1, cov_xy)) + list(zip(b2, cov_yv)):
        if np.isfinite(val):
            ax_d.text(b.get_x() + b.get_width() / 2, val + 1.5, f'{val:.0f}%', ha='center', va='bottom', fontsize=7.2)
    ax_d.axhline(95.0, color='#6B7280', lw=1.0, ls=':', label='名义 95% 目标')
    ax_d.set_ylim(0, 118)
    ax_d.set_xticks(x)
    ax_d.set_xticklabels([
        f"{TICK_LABELS_ZH[g]}\n$v$误差 {v_err[i]:.1f}% · $\\sigma$比 {disp_y[i]:.2f}×"
        for i, g in enumerate(GAIT_ORDER)
    ], fontsize=8.0)
    ax_d.set_ylabel('联合 95% 覆盖率 (%)', fontsize=9.5)
    ax_d.set_title('(d) 联合分布覆盖率与离散度校准审计（v5 留出/零样本）', fontsize=10.5, fontweight='bold')
    ax_d.grid(True, axis='y', color='#E5E7EB', lw=0.6)
    ax_d.legend(fontsize=7.6, loc='lower right', frameon=True, facecolor='white', framealpha=0.90)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def render_v5_figures(
    *,
    repo_root: Path,
    data: dict[str, Any],
    mc_suite: dict[str, dict[str, Any]],
    report: dict[str, Any],
    out_dir: Path,
    artifact_dir: Path | None = None,
) -> dict[str, Path]:
    """Render both v5 publication figures and optionally copy them to the artifact directory."""
    _configure_cjk(repo_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    f1 = out_dir / 'fig_v5_dynamics_mc_alignment.png'
    f2 = out_dir / 'fig_v5_dynamics_5imu_and_ablation.png'
    _render_fig1_mc_alignment(data, mc_suite, report, f1)
    _render_fig2_5imu_and_ablation(data, mc_suite, report, f2)
    if artifact_dir is not None and artifact_dir.is_dir():
        shutil.copy2(f1, artifact_dir / f1.name)
        shutil.copy2(f2, artifact_dir / f2.name)
    return {'fig1': f1, 'fig2': f2}


def _render_v2_wood_fig1_mc_alignment(
    data: dict[str, Any],
    mc_suite: dict[str, dict[str, Any]],
    report: dict[str, Any],
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(16.5, 8.6), facecolor='white')
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.34, wspace=0.25, left=0.055, right=0.985, top=0.86, bottom=0.115)
    t_s = np.arange(901, dtype=np.float64) * ENV_DT
    metrics = report['metrics']
    cal = report['calibrated_params']

    fig.suptitle(
        '六节 PA12（integrated_head_v2 · 12月4日）纯开环动力学仿真 vs 81组木板实测参考',
        fontsize=13.5, fontweight='bold', y=0.955, color='#111827',
    )
    fig.text(
        0.5, 0.915,
        f"纯正弦 5 关节 (30°/40°, Δφ=60°, 零回放) | 统一木板摩擦 μ={cal['wheel_mu']:.3f}, τ_lim={cal['yaw_torque_limit_nm']:.2f} N·m, "
        f"中位腱预紧 θ_0={cal['servo_neutral_deg']:.1f}° (T_rest={cal['rest_tendon_tension_n']:.2f} N) | n_MC={report['n_mc_per_gait']}",
        ha='center', fontsize=9.5, color='#374151',
    )

    for col, g in enumerate(GAIT_ORDER):
        sg = data['gaits'][g]
        te_tr = sg['test_trials']
        mc = mc_suite[g]
        mg = metrics[g]
        c = GAIT_COLORS[g]

        ax_xy = fig.add_subplot(gs[0, col])
        sim_x = mc['mc_x'][:, :901]
        sim_y = mc['mc_y'][:, :901]
        for i in range(sim_x.shape[0]):
            ax_xy.plot(sim_x[i], sim_y[i], color=c, alpha=0.14, lw=0.7, zorder=1)
        ax_xy.plot(sim_x.mean(axis=0), sim_y.mean(axis=0), color=c, lw=2.0, ls='--', zorder=3, label='MC 均值')
        _add_cov_ellipse(ax_xy, np.column_stack([sim_x[:, 900], sim_y[:, 900]]), c, label='95% 2D 椭圆')

        for tr in te_tr:
            is_oct29 = (g == 'F30' and tr['date'] == '20261029')
            rcol = '#7C3AED' if is_oct29 else '#111827'
            ax_xy.plot(tr['x'][:901], tr['y'][:901], color=rcol, alpha=0.55 if is_oct29 else 0.35, lw=1.0, zorder=2)
            if np.isfinite(tr['x9']) and np.isfinite(tr['y9']):
                ax_xy.scatter([tr['x9']], [tr['y9']], s=18, color=rcol, edgecolor='white', lw=0.4, zorder=5)

        ax_xy.set_aspect('equal', adjustable='datalim')
        ax_xy.grid(True, color='#E5E7EB', lw=0.6)
        ax_xy.set_title(PANEL_TITLES_ZH[g], fontsize=10.2, fontweight='bold', color='#111827', pad=6)
        ax_xy.set_xlabel('$x$ (m)', fontsize=9)
        if col == 0:
            ax_xy.set_ylabel('$y$ (m)', fontsize=9)

        box_txt = (
            f"$v$: 实5 {mg['real_test_v_mean']:.3f} / 仿6 {mg['mc_v_mean']:.3f} ({mg['test_v_err_pct']:.1f}%)\n"
            f"$v_{{\\mathrm{{lat}}}}$: 实5 {mg['real_test_v_lat_mean']:.3f} / 仿6 {mg['mc_v_lat_mean']:.3f}\n"
            f"2D(x,y)覆盖: {mg['cov_2d_xy9_pct']:.1f}%\n"
            f"离散比 $\\sigma_{{\\mathrm{{MC}}}}/\\sigma_{{\\mathrm{{real}}}}$: {mg['disp_ratio']['y9']:.2f}×"
        )
        ax_xy.text(
            0.03, 0.96, box_txt, transform=ax_xy.transAxes, va='top', ha='left', fontsize=7.5,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#D1D5DB', alpha=0.90),
            zorder=6,
        )

        ax_h = fig.add_subplot(gs[1, col])
        sim_h = mc['mc_hdg_deg'][:, :901]
        hm = sim_h.mean(axis=0)
        hs = sim_h.std(axis=0, ddof=1)
        ax_h.fill_between(t_s, hm - 2.0 * hs, hm + 2.0 * hs, color=c, alpha=0.18, zorder=1)
        ax_h.plot(t_s, hm, color=c, lw=1.9, ls='--', zorder=3)
        for tr in te_tr:
            is_oct29 = (g == 'F30' and tr['date'] == '20261029')
            rcol = '#7C3AED' if is_oct29 else '#111827'
            nt = min(901, len(tr['hdg_deg']))
            ax_h.plot(t_s[:nt], tr['hdg_deg'][:nt], color=rcol, alpha=0.48 if is_oct29 else 0.30, lw=0.9, zorder=2)

        ax_h.grid(True, color='#E5E7EB', lw=0.6)
        ax_h.set_xlabel('$t$ (s)', fontsize=9)
        if col == 0:
            ax_h.set_ylabel('航向角 $\\psi$ (°)', fontsize=9)
        h_txt = (
            f"偏航率: {mg['real_test_yr_mean']:+.2f} / {mg['mc_yr_mean']:+.2f} °/s\n"
            f"$1f$ 摆幅: {mg['real_test_hdg_1f_mean']:.1f}° / {mg['mc_hdg_1f_mean']:.1f}°\n"
            f"$h_0$: {mg['real_test_hdg_0_mean']:+.1f}° / {mg['mc_hdg_0_mean']:+.1f}°\n"
            f"$h_9$: {mg['real_test_hdg_9s_mean']:+.1f}° / {mg['mc_hdg_9s_mean']:+.1f}°"
        )
        ax_h.text(
            0.03, 0.96, h_txt, transform=ax_h.transAxes, va='top', ha='left', fontsize=7.5,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#D1D5DB', alpha=0.90),
            zorder=6,
        )

    handles = [
        Line2D([0], [0], color='#111827', lw=1.2, alpha=0.6, label='5节木板留出/零样本实测'),
        Line2D([0], [0], color='#7C3AED', lw=1.3, alpha=0.8, label='F30 跨日实测 (10/29)'),
        Line2D([0], [0], color='#1F6FEB', lw=2.0, ls='--', label='6节 PA12 开环 MC 均值'),
        Patch(facecolor='#1F6FEB', alpha=0.18, label='MC 95% 置信带 (±2σ)'),
        Patch(facecolor='#1F6FEB', alpha=0.10, edgecolor='#1F6FEB', lw=1.5, ls='--', label='95% 2D 终点椭圆'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, 0.012))
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _render_v2_wood_fig2_imu_and_ablation(
    data: dict[str, Any],
    mc_suite: dict[str, dict[str, Any]],
    report: dict[str, Any],
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(15.5, 9.6), facecolor='white')
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.24, left=0.065, right=0.975, top=0.89, bottom=0.08)
    metrics = report['metrics']
    ab = report['ablation_heldout_test_split']

    fig.suptitle(
        '六节 PA12（integrated_head_v2）角速度分布、留出波形与 2D 覆盖评估',
        fontsize=13.5, fontweight='bold', y=0.955, color='#111827',
    )
    fig.text(
        0.5, 0.918,
        'S1–S5 与 5 节木板实测 IMU 逐体节对照；S6 为一体头架（LiDAR）实测仿生预测值',
        ha='center', fontsize=9.3, color='#374151',
    )

    ax_a = fig.add_subplot(gs[0, 0])
    segs5 = np.arange(1, 6)
    segs6 = np.arange(1, 7)
    offsets = {'F30': -0.18, 'F40': -0.06, 'L30': 0.06, 'R30': 0.18}
    max_y_a = 0.0
    for g in GAIT_ORDER:
        mg = metrics[g]
        mc = mc_suite[g]
        c = GAIT_COLORS[g]
        r_m = np.asarray(mg['real_test_wz5_mean'], dtype=np.float64)
        r_s = np.asarray(mg['real_test_wz5_std'], dtype=np.float64)
        s6_arr = np.asarray(mc['mc_wz6_rms'], dtype=np.float64)
        s6_m = s6_arr.mean(axis=0)
        s6_s = s6_arr.std(axis=0, ddof=1)
        max_y_a = max(max_y_a, float(np.nanmax(r_m + r_s)), float(np.nanmax(s6_m + s6_s)))
        ax_a.errorbar(segs5 + offsets[g] - 0.015, r_m, yerr=r_s, fmt='o', color=c, ms=4.8, lw=1.2, capsize=2, label=f'{TICK_LABELS_ZH[g]} 实测')
        ax_a.errorbar(segs6 + offsets[g] + 0.015, s6_m, yerr=s6_s, fmt='s', color=c, mfc='white', ms=4.8, lw=1.2, ls='--', capsize=2, label=f'{TICK_LABELS_ZH[g]} 6节PA12')
    ax_a.axvline(5.5, color='#9CA3AF', lw=0.9, ls=':')
    if max_y_a > 0.0:
        ax_a.set_ylim(0.0, max_y_a * 1.26)
    ax_a.set_xticks(segs6)
    ax_a.set_xticklabels(['S1', 'S2', 'S3', 'S4', 'S5', 'S6\n(头架)'])
    ax_a.set_ylabel('$\\omega_z$ RMS (rad/s)', fontsize=9.5)
    ax_a.set_title('(a) S1–S5 留出对照与 S6 雷达头架角速度（空心=6节PA12）', fontsize=10.3, fontweight='bold')
    ax_a.grid(True, color='#E5E7EB', lw=0.6)
    ax_a.legend(ncol=4, fontsize=6.6, frameon=True, facecolor='white', framealpha=0.88, loc='upper center')

    ax_b = fig.add_subplot(gs[0, 1])
    t_show = np.arange(0, 450, dtype=np.float64) * ENV_DT
    for g, y_off in (('F30', 0.0), ('F40', 5.5)):
        rep = data['gaits'][g]['rep']
        mc = mc_suite[g]
        mg = metrics[g]
        c = GAIT_COLORS[g]
        rw = rep['wz_t'][:450]
        sw = mc['mc_wz_t'][:, :450]
        sm = sw.mean(axis=0)
        ss = sw.std(axis=0, ddof=1)
        ax_b.fill_between(t_show, sm - 2 * ss + y_off, sm + 2 * ss + y_off, color=c, alpha=0.16)
        ax_b.plot(t_show, sm + y_off, color=c, lw=1.5, ls='--', label=f'{TICK_LABELS_ZH[g]} 6节PA12 均值')
        ax_b.plot(t_show, rw + y_off, color='#111827', lw=1.0, alpha=0.85, label=f"{TICK_LABELS_ZH[g]} 留出 {rep['id']}")
        wf = mg['wave_all_test']
        ax_b.text(
            0.02, 0.96 if y_off > 0 else 0.44,
            f"{TICK_LABELS_ZH[g]} 全留出×{mg['n_mc_valid']}MC: $r$={wf['wz_r_mean']:.3f}±{wf['wz_r_std']:.3f}, "
            f"RMSE={wf['wz_rmse_mean']:.2f} rad/s | $3f$={mg['real_test_w3_S3_mean']:.2f}/{mg['mc_w3_S3_mean']:.2f}",
            transform=ax_b.transAxes, fontsize=7.6, va='top',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#D1D5DB', alpha=0.90),
        )
    ax_b.set_xlabel('$t$ (s)', fontsize=9.5)
    ax_b.set_ylabel('S3 $\\omega_z$ (rad/s, F40 上移 5.5)', fontsize=9.5)
    ax_b.set_title('(b) 留出代表试次 S3 角速度波形与三次谐波', fontsize=10.3, fontweight='bold')
    ax_b.grid(True, color='#E5E7EB', lw=0.6)
    ax_b.legend(ncol=2, fontsize=7.3, loc='lower right', frameon=True, facecolor='white', framealpha=0.88)

    ax_c = fig.add_subplot(gs[1, 0])
    x = np.arange(len(GAIT_ORDER))
    bw = 0.24
    ver_cfg = [
        ('v3', 'v3 基线 (5节)', '#60A5FA'),
        ('v5', 'v5.2 纯开环 (5节)', '#9CA3AF'),
        ('v2_wood', 'integrated_head_v2 (6节)', '#10B981'),
    ]
    max_val_c = 0.0
    for idx_v, (vk, vl, vc) in enumerate(ver_cfg):
        vals = [ab.get(vk, {}).get(g, {}).get('v_lat_err_pct', np.nan) for g in GAIT_ORDER]
        fin_vals = [float(v) for v in vals if np.isfinite(v)]
        if fin_vals:
            max_val_c = max(max_val_c, max(fin_vals))
        bars = ax_c.bar(x + (idx_v - 1.0) * bw, vals, width=bw, color=vc, edgecolor='white', lw=0.5, label=vl)
        for b, val in zip(bars, vals):
            if np.isfinite(val):
                ax_c.text(b.get_x() + b.get_width() / 2, val + 1.0, f'{val:.1f}', ha='center', va='bottom', fontsize=6.8)
    if max_val_c > 0.0:
        ax_c.set_ylim(0.0, max_val_c * 1.28)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([TICK_LABELS_ZH[g] for g in GAIT_ORDER])
    ax_c.set_ylabel('侧滑 $v_{\\mathrm{lat}}$ 相对误差 (%)', fontsize=9.5)
    ax_c.set_title('(c) 同口径留出测试集侧滑误差（越小越好）', fontsize=10.3, fontweight='bold')
    ax_c.grid(True, axis='y', color='#E5E7EB', lw=0.6)
    ax_c.legend(ncol=2, fontsize=7.6, loc='upper right', frameon=True, facecolor='white', framealpha=0.88)

    ax_d = fig.add_subplot(gs[1, 1])
    cov_xy = [metrics[g]['cov_2d_xy9_pct'] for g in GAIT_ORDER]
    cov_yv = [metrics[g]['cov_2d_y9_v_pct'] for g in GAIT_ORDER]
    v_err = [metrics[g]['test_v_err_pct'] for g in GAIT_ORDER]
    disp_y = [metrics[g]['disp_ratio']['y9'] for g in GAIT_ORDER]
    w_d = 0.28
    b1 = ax_d.bar(x - 0.5 * w_d, cov_xy, width=w_d, color='#2563EB', label='2D (x9, y9) 95% 覆盖 (%)')
    b2 = ax_d.bar(x + 0.5 * w_d, cov_yv, width=w_d, color='#0D9488', label='2D (y9, v) 95% 覆盖 (%)')
    for b, val in list(zip(b1, cov_xy)) + list(zip(b2, cov_yv)):
        if np.isfinite(val):
            ax_d.text(b.get_x() + b.get_width() / 2, val + 1.5, f'{val:.0f}%', ha='center', va='bottom', fontsize=7.2)
    ax_d.axhline(95.0, color='#6B7280', lw=1.0, ls=':', label='名义 95% 目标')
    ax_d.set_ylim(0, 118)
    ax_d.set_xticks(x)
    ax_d.set_xticklabels([
        f"{TICK_LABELS_ZH[g]}\n$v$误差 {v_err[i]:.1f}% · $\\sigma$比 {disp_y[i]:.2f}×"
        for i, g in enumerate(GAIT_ORDER)
    ], fontsize=8.0)
    ax_d.set_ylabel('联合 95% 覆盖率 (%)', fontsize=9.5)
    ax_d.set_title('(d) 联合分布覆盖率与离散度校准（6节PA12 留出/零样本）', fontsize=10.3, fontweight='bold')
    ax_d.grid(True, axis='y', color='#E5E7EB', lw=0.6)
    ax_d.legend(fontsize=7.6, loc='lower right', frameon=True, facecolor='white', framealpha=0.90)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def render_v2_wood_figures(
    *,
    repo_root: Path,
    data: dict[str, Any],
    mc_suite: dict[str, dict[str, Any]],
    report: dict[str, Any],
    out_dir: Path,
    artifact_dir: Path | None = None,
) -> dict[str, Path]:
    """Render both Dec-4 ``integrated_head_v2`` wood-board figures and copy to artifact dir."""
    _configure_cjk(repo_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    f1 = out_dir / 'fig_v2_wood_mc_alignment.png'
    f2 = out_dir / 'fig_v2_wood_imu_and_ablation.png'
    _render_v2_wood_fig1_mc_alignment(data, mc_suite, report, f1)
    _render_v2_wood_fig2_imu_and_ablation(data, mc_suite, report, f2)
    if artifact_dir is not None and artifact_dir.is_dir():
        shutil.copy2(f1, artifact_dir / f1.name)
        shutil.copy2(f2, artifact_dir / f2.name)
    return {'fig1': f1, 'fig2': f2}
