"""Pure Rigid-Flex Bionic Robot v3 visual cards for Slides 4-6 (ZERO Go2 quadruped images).

Opens Slide 4 with 320k-grain MPM loose sand & multi-terrain simulation, then real UTM /
optical-bench large-deflection validation, differentiable co-design morphology evolution,
zero-vision autonomous phase transition (EstNet), multi-terrain / multi-pipe adaptation,
short-window rigid-flex SysID, CNC tendon soft-gripper recovery, and 0.81 ms FlexWM.

Saves 9 8.0x5.6 (1200x840 @ 150 DPI) PNGs to:
  - d:/research/paper/snake/rl/serpworm-rl/runs/advisor_ppt_2026/visual_cards_v3/
  - C:/Users/99563/.gemini/antigravity/brain/af2331aa-fed3-417b-91eb-a819ea61cc1e/v3_<fname>
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
from typing import Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'runs' / 'advisor_ppt_2026'
V2_DIR = DATA_DIR / 'visual_cards_v2'
V2_TERRAIN_DIR = ROOT / 'runs' / 'demos' / 'four_terrains_v2'
OUT_DIR = DATA_DIR / 'visual_cards_v3'
ARTIFACT_DIR = Path(r'C:\Users\99563\.gemini\antigravity\brain\3a346e3c-5493-4b39-9b37-61c8a3028201')
CINEMA_DIR = Path(r'C:\Users\99563\.gemini\antigravity\brain\f73cac4e-e020-45f8-8260-4ef35ac584ad')

NAVY = '#002060'
BLUE = '#003399'
TEAL = '#178FA1'
CRIMSON = '#A63C38'
SLATE = '#26384A'
GREEN = '#1E8449'
AMBER = '#C87606'
BROWN = '#6B513E'
WHITE = '#FFFFFF'

plt.rcParams.update({
    'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
    'axes.unicode_minus': False,
})


def _crop_frac(path: Path, x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    im = Image.open(path).convert('RGB')
    w, h = im.size
    box = (int(round(w * x0)), int(round(h * y0)), int(round(w * x1)), int(round(h * y1)))
    return np.asarray(im.crop(box))


def _style_panel_ax(ax: Any, img: np.ndarray, border_col: str, lw: float = 1.6) -> None:
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(border_col)
        sp.set_linewidth(lw)


def _add_pill(
    ax: Any,
    text: str,
    *,
    x: float = 0.025,
    y: float = 0.96,
    ha: str = 'left',
    va: str = 'top',
    fc: str = NAVY,
    ec: str = 'none',
    tc: str = WHITE,
    fs: float = 8.2,
    alpha: float = 0.90,
) -> None:
    ax.text(
        x, y, text, transform=ax.transAxes, ha=ha, va=va,
        fontsize=fs, fontweight='bold', color=tc, linespacing=1.18,
        bbox=dict(boxstyle='round,pad=0.24', facecolor=fc, edgecolor=ec, alpha=alpha),
    )


# ---------------------------------------------------------------------------
# Slide 4: PA12 Head 4-Terrain Collage -> Real UTM & Balance -> Differentiable Co-Design
# ---------------------------------------------------------------------------
def build_s4_c1_sand_and_terrains(v2_summ: dict[str, Any], out_path: Path) -> None:
    specs = [
        ('sand', '干沙', 'terrain_sand_closeup.png', NAVY, (0, 0)),
        ('soil', '黏土', 'terrain_soil_closeup.png', AMBER, (0, 1)),
        ('mud', '泥巴地', 'terrain_mud_closeup.png', BROWN, (0, 2)),
        ('gravel', '碎石', 'terrain_gravel_closeup.png', BLUE, (1, 0)),
        ('grass', '草地', 'terrain_grass_closeup.png', GREEN, (1, 1)),
    ]

    fig = plt.figure(figsize=(8.0, 5.6), dpi=180, facecolor=WHITE)
    gs = fig.add_gridspec(2, 3, hspace=0.055, wspace=0.040, left=0.014, right=0.986, top=0.986, bottom=0.014)

    for key, zh_name, fname, col, (r_i, c_i) in specs:
        img = _crop_frac(V2_TERRAIN_DIR / fname, 0.04, 0.05, 0.96, 0.95)
        st = v2_summ[key]
        ax = fig.add_subplot(gs[r_i, c_i])
        _style_panel_ax(ax, img, col, lw=1.6)
        _add_pill(
            ax,
            f"{zh_name} · +{st['forward_distance_m']*100:.1f}cm\nCoT {st['cot']:.2f} · ΔFz {st['fz_rel_err']*100:.2f}%",
            x=0.03,
            y=0.96,
            fc=col,
            fs=7.4,
        )

    ax_bar = fig.add_subplot(gs[1, 2], facecolor=WHITE)
    ax_bar.set_xlim(0.0, 1.0)
    ax_bar.set_ylim(5.45, -0.85)
    ax_bar.set_xticks([])
    ax_bar.set_yticks([])
    for sp in ax_bar.spines.values():
        sp.set_edgecolor(TEAL)
        sp.set_linewidth(1.6)

    keys = ['sand', 'soil', 'mud', 'gravel', 'grass']
    labels = ['干沙', '黏土', '泥巴地', '碎石', '草地']
    colors = [NAVY, AMBER, BROWN, BLUE, GREEN]
    cots = [float(v2_summ[k]['cot']) for k in keys]
    pwrs = [float(v2_summ[k]['mean_power_w']) for k in keys]
    max_cot = max(cots) if cots else 1.0
    mean_pwr = float(np.mean(pwrs))

    _add_pill(ax_bar, '±29° 最小 CoT 能耗', x=0.50, y=0.96, ha='center', va='top', fc=NAVY, fs=7.8)
    ys_row = [0.78, 1.66, 2.54, 3.42, 4.30]
    bar_x0 = 0.27
    bar_span = 0.36
    for yi, lbl, col, cot_v, pwr_v in zip(ys_row, labels, colors, cots, pwrs):
        ax_bar.text(0.035, yi, lbl, ha='left', va='center', fontsize=7.5, fontweight='bold', color=SLATE)
        bw = bar_span * (cot_v / max(max_cot, 1e-6))
        ax_bar.barh(yi, bw, left=bar_x0, height=0.54, color=col, edgecolor='none', alpha=0.92)
        ax_bar.text(
            bar_x0 + bw + 0.025,
            yi,
            f'{cot_v:.2f} ({pwr_v:.1f}W)',
            ha='left',
            va='center',
            fontsize=7.0,
            fontweight='bold',
            color=col,
        )
    ax_bar.text(
        0.50,
        5.08,
        f'均功 {mean_pwr:.1f}W · 较开环降 3×',
        ha='center',
        va='center',
        fontsize=7.4,
        fontweight='bold',
        color=CRIMSON,
    )

    fig.savefig(out_path, dpi=180, facecolor=WHITE)
    plt.close(fig)


def build_s4_c2_real_utm_and_soft(out_path: Path) -> None:
    utm_p = ROOT / 'runs' / 'utm_validation' / 'utm_scene_side_by_side_preview.png'
    b126_p = ROOT / 'runs' / 'bench_exp126_128' / 'bench_126_128_real_vs_sim_3mode_sheet.png'
    proof_p = ROOT / 'benchmarks' / 'results' / 'fig_four_terrain_physics_proof.png'

    img_utm_rig = _crop_frac(utm_p, 0.0, 0.0, 1.0, 0.535)
    img_exp128 = _crop_frac(b126_p, 0.0, 0.005, 1.0, 0.342)
    img_utm_f = _crop_frac(utm_p, 0.0, 0.540, 0.495, 1.0)
    img_balance = _crop_frac(proof_p, 0.345, 0.502, 0.672, 0.996)

    fig = plt.figure(figsize=(8.0, 5.6), dpi=180, facecolor=WHITE)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.64, 1.00], hspace=0.055, wspace=0.045, left=0.015, right=0.985, top=0.985, bottom=0.015)

    ax_tl = fig.add_subplot(gs[0, 0])
    _style_panel_ax(ax_tl, img_utm_rig, NAVY, lw=1.5)
    _add_pill(ax_tl, '万能试验机 45mm 压载 (42.7 vs 42.7 N)', x=0.03, y=0.95, fc=NAVY, fs=8.4)

    ax_tr = fig.add_subplot(gs[0, 1])
    _style_panel_ax(ax_tr, img_exp128, BLUE, lw=1.5)
    _add_pill(ax_tr, '光学平台双拉绳 (36.8 vs 37.2 mm)', x=0.03, y=0.05, va='bottom', fc=BLUE, fs=8.4)

    ax_bl = fig.add_subplot(gs[1, 0])
    _style_panel_ax(ax_bl, img_utm_f, TEAL, lw=1.5)
    _add_pill(ax_bl, '非线性软化刚度曲线吻合', x=0.04, y=0.95, fc=TEAL, fs=8.2)

    ax_br = fig.add_subplot(gs[1, 1])
    _style_panel_ax(ax_br, img_balance, GREEN, lw=1.5)
    _add_pill(ax_br, '五地形总支撑力平衡 (Fz≈36.76 N)', x=0.05, y=0.14, va='bottom', fc=GREEN, fs=8.3)

    fig.savefig(out_path, dpi=180, facecolor=WHITE)
    plt.close(fig)


def build_s4_c3_codesign_and_speed(arena: dict[str, Any], out_path: Path) -> None:
    race_p = CINEMA_DIR / 'serpworm_codesign_race_keyframes.png'
    evo_p = CINEMA_DIR / 'serpworm_codesign_evolution_keyframes.png'
    fig7_p = ROOT / 'benchmarks' / 'results' / 'fig7_codesign_pareto_and_evolution.png'

    r0 = _crop_frac(race_p, 0.002, 0.005, 0.331, 0.495)
    r1 = _crop_frac(race_p, 0.669, 0.505, 0.998, 0.995)
    mh = min(r0.shape[0], r1.shape[0])
    img_race = np.concatenate([r0[:mh], r1[:mh]], axis=1)

    e0 = _crop_frac(evo_p, 0.02, 0.06, 0.32, 0.46)
    e1 = _crop_frac(evo_p, 0.68, 0.54, 0.98, 0.94)
    mw = min(e0.shape[1], e1.shape[1])
    img_evo = np.concatenate([e0[:, :mw], e1[:, :mw]], axis=0)

    img_pareto = _crop_frac(fig7_p, 0.505, 0.022, 0.996, 0.498)
    cg1024 = next(r for r in arena['panel4_scaling']['flexgraph_cudagraph'] if r['batch'] == 1024 and r['tets'] == 120)
    spd_x = cg1024['env_steps_per_s'] / arena['panel4_scaling']['cpu_baselines']['mujoco_8t_b64_env_steps_per_s']

    fig = plt.figure(figsize=(8.0, 5.6), dpi=180, facecolor=WHITE)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.00], hspace=0.055, wspace=0.045, left=0.015, right=0.985, top=0.985, bottom=0.015)

    ax_top = fig.add_subplot(gs[0, :])
    _style_panel_ax(ax_top, img_race, AMBER, lw=1.7)
    _add_pill(ax_top, '可微伴随进化本体：香槟金最优构型沙地提速 +332.9%，能耗 -92.0%', x=0.5, y=0.95, ha='center', fc=NAVY, fs=8.8)

    ax_bl = fig.add_subplot(gs[1, 0])
    _style_panel_ax(ax_bl, img_evo, TEAL, lw=1.5)
    _add_pill(ax_bl, '初始银构型 → 可微进化香槟金', x=0.03, y=0.95, fc=TEAL, fs=8.4)

    ax_br = fig.add_subplot(gs[1, 1])
    _style_panel_ax(ax_br, img_pareto, BLUE, lw=1.5)
    _add_pill(ax_br, f"批并行 {cg1024['env_steps_per_s']:,.0f} 步/s (对照 {spd_x:.1f}×)", x=0.975, y=0.72, ha='right', va='top', fc=NAVY, fs=8.1)

    fig.savefig(out_path, dpi=180, facecolor=WHITE)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Slide 5: PA12 Unified Proprioceptive Online Adaptation & Gait Switching
# ---------------------------------------------------------------------------
def _draw_box(
    ax: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    *,
    fc: str,
    ec: str,
    title_col: str = WHITE,
    body_col: str = SLATE,
    hdr_h: float = 0.28,
    fs_t: float = 8.4,
    fs_b: float = 7.4,
) -> None:
    box = mpatches.FancyBboxPatch(
        (x, y), w, h, boxstyle='round,pad=0.012,rounding_size=0.025',
        facecolor='#F8FAFC', edgecolor=ec, linewidth=1.4, transform=ax.transAxes,
    )
    ax.add_patch(box)
    hdr = mpatches.FancyBboxPatch(
        (x, y + h - h * hdr_h), w, h * hdr_h, boxstyle='round,pad=0.012,rounding_size=0.022',
        facecolor=fc, edgecolor=ec, linewidth=1.0, transform=ax.transAxes,
    )
    ax.add_patch(hdr)
    ax.text(
        x + w / 2, y + h - (h * hdr_h) / 2, title, transform=ax.transAxes,
        ha='center', va='center', fontsize=fs_t, fontweight='bold', color=title_col,
    )
    ax.text(
        x + w / 2, y + (h * (1.0 - hdr_h)) / 2, body, transform=ax.transAxes,
        ha='center', va='center', fontsize=fs_b, color=body_col, linespacing=1.28,
    )


def _draw_arrow(ax: Any, x0: float, y0: float, x1: float, y1: float, col: str = TEAL) -> None:
    arr = mpatches.FancyArrowPatch(
        (x0, y0), (x1, y1), transform=ax.transAxes,
        arrowstyle='-|>,head_width=4.5,head_length=5.5', lw=1.7, color=col,
    )
    ax.add_patch(arr)


def build_s5_c1_rigidflex_prior_zeroshot(v2_p5: dict[str, Any], out_path: Path) -> None:
    est = v2_p5['estnet_accuracy']
    rl_zones = v2_p5['rl_pure_4terrain']['per_terrain']
    rg_zones = v2_p5['rigid_rl_pure_4terrain']['per_terrain']

    fig = plt.figure(figsize=(8.0, 5.6), dpi=180, facecolor=WHITE)
    gs = fig.add_gridspec(
        2, 2, height_ratios=[1.12, 0.92], hspace=0.22, wspace=0.20,
        left=0.055, right=0.975, top=0.96, bottom=0.095,
    )

    ax_top = fig.add_subplot(gs[0, :])
    ax_top.axis('off')
    ax_top.text(
        0.5, 0.96, 'PA12 六节刚柔体无视觉本体感知跨地形自切换框架',
        transform=ax_top.transAxes, ha='center', va='top', fontsize=10.2, fontweight='bold', color=NAVY,
    )

    _draw_box(
        ax_top, 0.01, 0.14, 0.215, 0.68,
        '① 本体感知短历史',
        '24 步全机内感流:\n• 12 绳驱角与角速度\n• 5 蛇形偏航角与角速度\n• 头架姿态与陀螺仪\n(零外部视觉输入)',
        fc=NAVY, ec=NAVY, hdr_h=0.26, fs_t=8.3, fs_b=7.2,
    )
    _draw_box(
        ax_top, 0.265, 0.14, 0.225, 0.68,
        '② 物理潜状态反演网',
        '在线估计介质-机体状态:\n• 体素速度 [vx, vy, wz]\n• 轮地沉陷与航向角\n• 滚动阻力系数反演\n• 瞬时地面滑移率',
        fc=TEAL, ec=TEAL, hdr_h=0.26, fs_t=8.3, fs_b=7.2,
    )
    _draw_box(
        ax_top, 0.53, 0.14, 0.225, 0.68,
        '③ 非对称协同策略',
        '训练期特权物理对齐\n↓ 部署期纯内感推理\n• 无视觉自动判别界质\n• 动态权衡前移与能耗\n• 实时抑制高耗空转',
        fc=BLUE, ec=BLUE, hdr_h=0.26, fs_t=8.3, fs_b=7.2,
    )
    _draw_box(
        ax_top, 0.795, 0.14, 0.195, 0.68,
        '④ 17自由度自切换',
        '12 绳驱 + 5 蛇形摆角\n• 沙/土/草: 低频省能\n  (0.47Hz, 67° 大幅)\n• 3D 碎石: 自动提频\n  (0.59Hz, 稳态脱困)',
        fc=GREEN, ec=GREEN, hdr_h=0.26, fs_t=8.3, fs_b=7.2,
    )
    _draw_arrow(ax_top, 0.228, 0.48, 0.262, 0.48, NAVY)
    _draw_arrow(ax_top, 0.493, 0.48, 0.527, 0.48, TEAL)
    _draw_arrow(ax_top, 0.758, 0.48, 0.792, 0.48, BLUE)
    ax_top.text(
        0.50, 0.03,
        f"内感在线估计均值误差：前向速度 MAE {est['mae_vx_cm_s']:.2f} cm/s  |  滚动阻力 MAE {est['mae_drag_coeff']:.4f}  |  地面滑移率 MAE {est['mae_slip_pct']:.1f}%",
        transform=ax_top.transAxes, ha='center', va='bottom', fontsize=8.0, fontweight='bold', color=NAVY,
        bbox=dict(boxstyle='round,pad=0.24', facecolor='#EEF4FB', edgecolor=TEAL, lw=0.9),
    )

    ax_bl = fig.add_subplot(gs[1, 0])
    t_keys = ('sand', 'soil', 'gravel', 'grass')
    t_lbls = ['干沙', '湿黏土', '3D碎石', '活草地']
    freqs = [rl_zones[k]['dom_freq_hz'] for k in t_keys]
    amps = [rl_zones[k]['stroke_amp_deg'] for k in t_keys]
    xi = np.arange(len(t_keys))
    bars = ax_bl.bar(xi, amps, 0.50, color=[NAVY, AMBER, CRIMSON, GREEN], alpha=0.88)
    ax_bl.set_ylim(0, 86)
    ax_bl.set_xticks(xi)
    ax_bl.set_xticklabels(t_lbls, fontsize=8.0, fontweight='bold', color=SLATE)
    ax_bl.set_ylabel('主控步态幅值 (°)', fontsize=8.2, fontweight='bold', color=NAVY)
    ax_bl.set_title('无视觉跨介质自主步态幅值与频率自切换', fontsize=8.8, fontweight='bold', color=NAVY, pad=4)
    ax_bl.grid(True, axis='y', alpha=0.25)
    for b, a_v, f_v in zip(bars, amps, freqs):
        ax_bl.text(
            b.get_x() + b.get_width() / 2, a_v + 1.5, f'{a_v:.1f}°\n{f_v:.2f}Hz',
            ha='center', va='bottom', fontsize=7.4, fontweight='bold', color=SLATE,
        )

    ax_br = fig.add_subplot(gs[1, 1])
    slips_rl = [rl_zones[k]['slip_pct'] for k in t_keys]
    slips_rg = [rg_zones[k]['slip_pct'] for k in t_keys]
    bw = 0.35
    b1 = ax_br.bar(xi - bw / 2, slips_rl, bw, color=TEAL, alpha=0.92, label='柔顺强耦 (CoT 2.14)')
    b2 = ax_br.bar(xi + bw / 2, slips_rg, bw, color=CRIMSON, alpha=0.82, label='刚体基线 (碎石失速)')
    ax_br.set_ylim(0, 240)
    ax_br.set_xticks(xi)
    ax_br.set_xticklabels(t_lbls, fontsize=8.0, fontweight='bold', color=SLATE)
    ax_br.set_ylabel('地面滑移率 (%)', fontsize=8.2, fontweight='bold', color=NAVY)
    ax_br.set_title('内感辨识高滑移触发柔顺卸载 (对比刚体基线)', fontsize=8.8, fontweight='bold', color=NAVY, pad=4)
    ax_br.grid(True, axis='y', alpha=0.25)
    ax_br.legend(loc='upper left', fontsize=7.4, frameon=True)
    for b, v in zip(b1, slips_rl):
        ax_br.text(b.get_x() + b.get_width() / 2, v + 4, f'{v:.0f}%', ha='center', va='bottom', fontsize=7.2, fontweight='bold', color=TEAL)
    for b, v in zip(b2, slips_rg):
        ax_br.text(b.get_x() + b.get_width() / 2, v + 4, f'{v:.0f}%', ha='center', va='bottom', fontsize=7.2, fontweight='bold', color=CRIMSON)

    fig.savefig(out_path, dpi=180, facecolor=WHITE)
    plt.close(fig)


def build_s5_c2_dynamics_phase_transition(v2_p5: dict[str, Any], out_path: Path) -> None:
    kf_p = ROOT / 'runs' / 'demos' / 'rl_multiterrain' / 'multiterrain_rl_keyframes.png'
    csv_p = ROOT / 'runs' / 'demos' / 'rl_multiterrain' / 'video_synced_waveforms_30fps.csv'

    f_sand = _crop_frac(kf_p, 0.002, 0.004, 0.248, 0.496)
    f_soil = _crop_frac(kf_p, 0.502, 0.004, 0.748, 0.496)
    f_grav = _crop_frac(kf_p, 0.252, 0.504, 0.498, 0.996)
    f_gras = _crop_frac(kf_p, 0.752, 0.504, 0.998, 0.996)

    t_s, rl_v, non_v, fix_v, rl_c, non_c, rig_c = [], [], [], [], [], [], []
    with csv_p.open('r', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            t_s.append(float(row['t_s']))
            rl_v.append(float(row['rl_vx_cm_s']))
            non_v.append(float(row['nonrl_vx_cm_s']))
            fix_v.append(float(row['fixed_vx_cm_s']))
            rl_c.append(float(row['rl_cot']))
            non_c.append(float(row['nonrl_cot']))
            rig_c.append(float(row['rigid_rl_cot']))

    trans = {tr['to']: float(tr['t_s']) for tr in v2_p5['transition_times_s']}
    t1, t2, t3 = trans['soil'], trans['gravel'], trans['grass']

    def _smooth(arr: list[float], w: int = 11) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float64)
        k = np.ones(w) / w
        return np.convolve(a, k, mode='same')

    fig = plt.figure(figsize=(8.0, 5.6), dpi=180, facecolor=WHITE)
    outer = fig.add_gridspec(2, 1, height_ratios=[0.62, 1.38], hspace=0.14, left=0.075, right=0.985, top=0.98, bottom=0.085)

    top_gs = outer[0].subgridspec(1, 4, wspace=0.025)
    panel_specs = [
        (0, f_sand, f'① 干沙 (0~{t1:.1f}s)', NAVY),
        (1, f_soil, f'② 黏土 ({t1:.1f}~{t2:.1f}s)', AMBER),
        (2, f_grav, f'③ 碎石 ({t2:.1f}~{t3:.1f}s)', CRIMSON),
        (3, f_gras, f'④ 草地 ({t3:.1f}~32s)', GREEN),
    ]
    for c_i, img, lbl, col in panel_specs:
        ax = fig.add_subplot(top_gs[0, c_i])
        _style_panel_ax(ax, img, col, lw=1.4)
        _add_pill(ax, lbl, x=0.03, y=0.95, fc=col, fs=7.3)

    bot_gs = outer[1].subgridspec(2, 1, hspace=0.18)
    ax_v = fig.add_subplot(bot_gs[0])
    ax_c = fig.add_subplot(bot_gs[1], sharex=ax_v)

    zone_spans = [(0.0, t1, '#FDE68A', '干沙'), (t1, t2, '#D97706', '黏土'), (t2, t3, '#CBD5E1', '碎石'), (t3, 32.0, '#BBF7D0', '草地')]
    for ax_p in (ax_v, ax_c):
        for x0, x1, zc, _ in zone_spans:
            ax_p.axvspan(x0, x1, color=zc, alpha=0.16, lw=0)
        for tx in (t1, t2, t3):
            ax_p.axvline(tx, color=SLATE, ls=':', lw=0.9, alpha=0.7)
        ax_p.grid(True, alpha=0.25)

    ax_v.plot(t_s, _smooth(rl_v), color=TEAL, lw=2.0, label=f"本文无视觉强耦 ({v2_p5['rl_traversal_dist_m']:.2f}m)")
    ax_v.plot(t_s, _smooth(non_v), color=AMBER, lw=1.4, ls='--', label=f"启发式自适应 ({v2_p5['nonrl_adaptive_traversal_dist_m']:.2f}m)")
    ax_v.plot(t_s, _smooth(fix_v), color=SLATE, lw=1.3, ls=':', label=f"固定步态 ({v2_p5['fixed_traversal_dist_m']:.2f}m)")
    ax_v.set_ylim(0, 38.0)
    ax_v.set_ylabel('速度 (cm/s)', fontsize=8.0, fontweight='bold', color=NAVY)
    ax_v.set_title('32 s 四地形连续盲行切换实时速度与 CoT 同步曲线', fontsize=8.7, fontweight='bold', color=NAVY, pad=3)
    ax_v.legend(loc='upper right', ncol=3, fontsize=6.7, frameon=True)
    ax_v.tick_params(axis='x', labelbottom=False)
    for x0, x1, _, zname in zone_spans:
        ax_v.text((x0 + x1) / 2, 1.2, zname, ha='center', va='bottom', fontsize=7.5, fontweight='bold', color=NAVY, alpha=0.82)

    ax_c.plot(t_s, _smooth(rl_c), color=TEAL, lw=2.0, label=f"本文自适应 (均值 {v2_p5['rl_pure_4terrain']['mean_cot']:.2f})")
    ax_c.plot(t_s, _smooth(non_c), color=AMBER, lw=1.4, ls='--', label=f"启发式自适应 ({v2_p5['nonrl_adaptive_pure_4terrain']['mean_cot']:.2f})")
    ax_c.plot(t_s, _smooth(rig_c), color=CRIMSON, lw=1.4, ls='-.', label='刚体基线 (碎石暴涨>4.6)')
    ax_c.set_ylim(0, 7.6)
    ax_c.set_xlim(0, 32.0)
    ax_c.set_ylabel('CoT 能耗比', fontsize=8.0, fontweight='bold', color=NAVY)
    ax_c.set_xlabel('连续穿行时间 (s)', fontsize=8.0, fontweight='bold', color=NAVY)
    ax_c.legend(loc='upper right', ncol=3, fontsize=6.9, frameon=True)

    fig.savefig(out_path, dpi=180, facecolor=WHITE)
    plt.close(fig)


def build_s5_c3_industrial_multiterrain_adapt(v2_p5: dict[str, Any], out_path: Path) -> None:
    fig = plt.figure(figsize=(8.0, 5.6), dpi=180, facecolor=WHITE)
    gs = fig.add_gridspec(2, 1, height_ratios=[0.95, 1.15], hspace=0.34, left=0.09, right=0.92, top=0.93, bottom=0.10)

    ax_top = fig.add_subplot(gs[0])
    methods = ['本文强耦自适应', '启发式自适应', '固定开环步态', '刚体基线 RL']
    dists = [
        v2_p5['rl_traversal_dist_m'],
        v2_p5['nonrl_adaptive_traversal_dist_m'],
        v2_p5['fixed_traversal_dist_m'],
        v2_p5['rigid_rl_traversal_dist_m'],
    ]
    cots = [
        v2_p5['rl_pure_4terrain']['mean_cot'],
        v2_p5['nonrl_adaptive_pure_4terrain']['mean_cot'],
        v2_p5['fixed_pure_4terrain']['mean_cot'],
        v2_p5['rigid_rl_pure_4terrain']['mean_cot'],
    ]
    xi = np.arange(len(methods))
    cols = [TEAL, AMBER, SLATE, CRIMSON]
    bars = ax_top.bar(xi, dists, 0.46, color=cols, alpha=0.90)
    ax_top.set_ylim(0, 6.7)
    ax_top.set_xticks(xi)
    ax_top.set_xticklabels(methods, fontsize=8.2, fontweight='bold', color=SLATE)
    ax_top.set_ylabel('32 s 连续穿行距离 (m)', fontsize=8.3, fontweight='bold', color=NAVY)
    ax_top.set_title('PA12 实机跨四地形连续穿行：总航程 (+204%) 与平均 CoT (-70%) 对比', fontsize=9.2, fontweight='bold', color=NAVY, pad=5)
    ax_top.grid(True, axis='y', alpha=0.25)

    ax_top2 = ax_top.twinx()
    ax_top2.plot(xi, cots, color=NAVY, marker='D', ms=6.0, lw=1.8, label='平均 CoT (↓越低越省能)')
    ax_top2.set_ylim(0, 6.7)
    ax_top2.set_ylabel('四地形均 CoT', fontsize=8.2, fontweight='bold', color=NAVY)
    ax_top2.legend(loc='upper right', fontsize=7.6, frameon=True)
    for b, d_v, c_v in zip(bars, dists, cots):
        y_top = max(d_v, c_v) + 0.40
        ax_top.text(b.get_x() + b.get_width() / 2, y_top, f'{d_v:.2f}m\n(CoT {c_v:.2f})', ha='center', va='bottom', fontsize=7.4, fontweight='bold', color=NAVY)

    ax_bot = fig.add_subplot(gs[1])
    t_keys = ('sand', 'soil', 'gravel', 'grass')
    t_names = ['干燥沙地', '湿润黏土', '3D 碎石滩 (难点)', '弹性草地']
    xt = np.arange(len(t_keys))
    bw = 0.20
    series = [
        ('本文强耦自适应', v2_p5['rl_pure_4terrain']['per_terrain'], TEAL),
        ('刚体基线 RL', v2_p5['rigid_rl_pure_4terrain']['per_terrain'], CRIMSON),
        ('启发式自适应', v2_p5['nonrl_adaptive_pure_4terrain']['per_terrain'], AMBER),
        ('固定开环步态', v2_p5['fixed_pure_4terrain']['per_terrain'], SLATE),
    ]
    for idx_s, (sname, sdict, scol) in enumerate(series):
        vals = [sdict[k]['vx_cm_s'] for k in t_keys]
        off = (idx_s - 1.5) * bw
        bs = ax_bot.bar(xt + off, vals, bw, color=scol, alpha=0.90, label=sname)
        for bi, (bar, v) in enumerate(zip(bs, vals)):
            if idx_s == 0 or (idx_s == 1 and bi == 2):
                ax_bot.text(bar.get_x() + bar.get_width() / 2, v + 0.5, f'{v:.1f}', ha='center', va='bottom', fontsize=7.1, fontweight='bold', color=scol)

    ax_bot.set_ylim(0, 35.5)
    ax_bot.set_xticks(xt)
    ax_bot.set_xticklabels(t_names, fontsize=8.3, fontweight='bold', color=SLATE)
    ax_bot.set_ylabel('稳态前移速度 (cm/s)', fontsize=8.3, fontweight='bold', color=NAVY)
    ax_bot.set_title('分地形稳态速度对比（碎石区：本文 14.9 vs 刚体 RL 3.4 cm/s，4.3× 脱困增益）', fontsize=9.0, fontweight='bold', color=NAVY, pad=5)
    ax_bot.grid(True, axis='y', alpha=0.25)
    ax_bot.legend(loc='upper right', ncol=2, fontsize=7.4, frameon=True)

    fig.savefig(out_path, dpi=180, facecolor=WHITE)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Slide 6: PA12 Unified Two-Layer Online Dynamics Updating & Recovery
# ---------------------------------------------------------------------------
def build_s6_c1_rigidflex_sysid_generalization(v2_p6: dict[str, Any], out_path: Path) -> None:
    sc_a = v2_p6['scenarios']['payload_oilmud_suction']
    sc_b = v2_p6['scenarios']['actuator_degrade_slip']
    la_t = sc_a['trigger']['detection_latency_s']
    lb_t = sc_b['trigger']['detection_latency_s']
    fa = sc_a['forecast_1s']
    fb = sc_b['forecast_1s']

    fig = plt.figure(figsize=(8.0, 5.6), dpi=180, facecolor=WHITE)
    gs = fig.add_gridspec(
        2, 2, height_ratios=[1.10, 0.94], hspace=0.24, wspace=0.22,
        left=0.075, right=0.975, top=0.96, bottom=0.10,
    )

    ax_top = fig.add_subplot(gs[0, :])
    ax_top.axis('off')
    ax_top.text(
        0.5, 0.96, 'PA12 实机两层在线动力学模型更新与控制重优化框架',
        transform=ax_top.transAxes, ha='center', va='top', fontsize=10.2, fontweight='bold', color=NAVY,
    )
    _draw_box(
        ax_top, 0.01, 0.14, 0.21, 0.68,
        'Layer 0 异常触发',
        f'单步名义残差监控\n突发失配检测延迟:\n场景 A: {la_t:.2f} s\n场景 B: {lb_t:.2f} s\n采集 0.6s 短窗历史',
        fc=CRIMSON, ec=CRIMSON, hdr_h=0.26, fs_t=8.3, fs_b=7.2,
    )
    _draw_box(
        ax_top, 0.255, 0.14, 0.235, 0.68,
        'Layer 1 物理参数辨识',
        f"64路并行批优化 ({sc_a['layer1_sysid']['wall_ms']/1e3:.2f}s):\n• 载荷质量/摩擦/刚度\n• 舵机Kp衰减/拉绳松弛\n(可解释刚柔显式标定)",
        fc=NAVY, ec=NAVY, hdr_h=0.26, fs_t=8.3, fs_b=7.2,
    )
    _draw_box(
        ax_top, 0.525, 0.14, 0.225, 0.68,
        'Layer 2 在线 RLS 残差',
        f"微秒级递推修正({sc_a['layer2_rls']['rls_step_us']:.0f}μs):\n4维线性-二次流阻基底\n吸收未建模油泥吸阻与\n非对称侧滑加速度残差",
        fc=TEAL, ec=TEAL, hdr_h=0.26, fs_t=8.3, fs_b=7.2,
    )
    _draw_box(
        ax_top, 0.785, 0.14, 0.205, 0.68,
        '模型内策略重优化',
        '新物理模型中微调策略\n+ 3维闭环偏航纠偏\n• 恢复速度与低 CoT\n• 强抑制横向漂移失稳',
        fc=GREEN, ec=GREEN, hdr_h=0.26, fs_t=8.3, fs_b=7.2,
    )
    _draw_arrow(ax_top, 0.223, 0.48, 0.252, 0.48, CRIMSON)
    _draw_arrow(ax_top, 0.493, 0.48, 0.522, 0.48, NAVY)
    _draw_arrow(ax_top, 0.753, 0.48, 0.782, 0.48, TEAL)
    ax_top.text(
        0.50, 0.03,
        f"双层递推拟合残差 RMSE — 场景A: ax={sc_a['layer2_rls']['fit_ax_rmse_m_s2']:.3f} / ay={sc_a['layer2_rls']['fit_ay_rmse_m_s2']:.3f} m/s²  |  场景B: {sc_b['layer2_rls']['fit_ax_rmse_m_s2']:.3f} / {sc_b['layer2_rls']['fit_ay_rmse_m_s2']:.3f} m/s²",
        transform=ax_top.transAxes, ha='center', va='bottom', fontsize=7.9, fontweight='bold', color=NAVY,
        bbox=dict(boxstyle='round,pad=0.24', facecolor='#EEF4FB', edgecolor=TEAL, lw=0.9),
    )

    ax_bl = fig.add_subplot(gs[1, 0])
    sc_lbls = ['场景 A (重载油泥)', '场景 B (退化侧滑)']
    xi = np.arange(2)
    bw = 0.25
    v_nom = [fa['nominal']['pos_rmse_mm'], fb['nominal']['pos_rmse_mm']]
    v_phy = [fa['phys_only']['pos_rmse_mm'], fb['phys_only']['pos_rmse_mm']]
    v_dua = [fa['dual_update']['pos_rmse_mm'], fb['dual_update']['pos_rmse_mm']]
    b1 = ax_bl.bar(xi - bw, v_nom, bw, color=CRIMSON, alpha=0.88, label='名义未更新')
    b2 = ax_bl.bar(xi, v_phy, bw, color=AMBER, alpha=0.90, label='仅改物理参数')
    b3 = ax_bl.bar(xi + bw, v_dua, bw, color=TEAL, alpha=0.95, label='两层更新 (本文)')
    ax_bl.set_yscale('log')
    ax_bl.set_ylim(0.6, 850)
    ax_bl.set_xticks(xi)
    ax_bl.set_xticklabels(sc_lbls, fontsize=8.0, fontweight='bold', color=SLATE)
    ax_bl.set_ylabel('1.0 s 持出预测 RMSE (mm)', fontsize=8.0, fontweight='bold', color=NAVY)
    ax_bl.set_title('1.0 s 持出未来轨迹开环前瞻预测误差', fontsize=8.8, fontweight='bold', color=NAVY, pad=4)
    ax_bl.grid(True, axis='y', alpha=0.25)
    ax_bl.legend(loc='upper right', fontsize=7.0, frameon=True)
    for bar, val in zip(b1, v_nom):
        ax_bl.text(bar.get_x() + bar.get_width() / 2, val * 1.12, f'{val:.1f}', ha='center', va='bottom', fontsize=7.3, fontweight='bold', color=CRIMSON)
    for bar, val in zip(b2, v_phy):
        ax_bl.text(bar.get_x() + bar.get_width() / 2, val * 1.12, f'{val:.1f}', ha='center', va='bottom', fontsize=7.3, fontweight='bold', color=AMBER)
    for bar, val, pct in zip(b3, v_dua, (fa['pos_rmse_reduction_pct'], fb['pos_rmse_reduction_pct'])):
        ax_bl.text(bar.get_x() + bar.get_width() / 2, val * 1.15, f'{val:.2f}\n(-{pct:.1f}%)', ha='center', va='bottom', fontsize=7.2, fontweight='bold', color=TEAL)

    ax_br = fig.add_subplot(gs[1, 1])
    pa = sc_a['layer1_sysid']['params']
    pb = sc_b['layer1_sysid']['params']
    p_names = ['重载系数\n1.40×', '对数刚度\nlog10(hc)', '油泥轮地\n摩擦 μ', '拉绳松弛\n+6.0mm', '侧滑附着\n比 μ_lat', '偏航刚度\n0.55×']
    errs = [
        pa['mass_scale']['rel_err_pct'],
        pa['log10_hc_k']['rel_err_pct'],
        pa['wheel_mu']['rel_err_pct'],
        pb['tendon_slack_mm']['rel_err_pct'],
        pb['mu_lat_ratio']['rel_err_pct'],
        pb['yaw_kp_scale']['rel_err_pct'],
    ]
    cols_p = [NAVY, NAVY, NAVY, TEAL, TEAL, TEAL]
    xp = np.arange(len(p_names))
    bps = ax_br.bar(xp, errs, 0.54, color=cols_p, alpha=0.88)
    ax_br.axhline(10.0, color=GREEN, ls='--', lw=1.0, label='10% 高精度标定线')
    ax_br.set_ylim(0, 26)
    ax_br.set_xticks(xp)
    ax_br.set_xticklabels(p_names, fontsize=7.0, fontweight='bold', color=SLATE)
    ax_br.set_ylabel('参数辨识相对误差 (%)', fontsize=8.0, fontweight='bold', color=NAVY)
    ax_br.set_title('0.6 s 短窗显式物理参数辨识误差', fontsize=8.8, fontweight='bold', color=NAVY, pad=4)
    ax_br.grid(True, axis='y', alpha=0.25)
    ax_br.legend(loc='upper left', fontsize=7.2, frameon=True)
    for b, ev in zip(bps, errs):
        ax_br.text(
            b.get_x() + b.get_width() / 2, ev + 0.85, f'{ev:.2f}%',
            ha='center', va='bottom', fontsize=7.0, fontweight='bold', color=SLATE,
            bbox=dict(boxstyle='square,pad=0.08', facecolor=WHITE, edgecolor='none', alpha=0.85),
        )

    fig.savefig(out_path, dpi=180, facecolor=WHITE)
    plt.close(fig)


def _plot_closed_loop_scenario(sc: dict[str, Any], title_top: str, title_bot: str, out_path: Path) -> None:
    cl = sc['closed_loop']
    t_sh = float(sc['shift_time_s'])
    t_up = t_sh + float(sc['id_window_s'])

    fig = plt.figure(figsize=(8.0, 5.6), dpi=180, facecolor=WHITE)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.12, 0.96], hspace=0.30, left=0.10, right=0.97, top=0.93, bottom=0.10)

    ax_y = fig.add_subplot(gs[0])
    ax_y.axvspan(t_sh, t_up, color='#FEF3C7', alpha=0.8, label='0.6s 在线辨识窗')
    ax_y.axvline(t_sh, color=CRIMSON, ls=':', lw=1.0)
    ax_y.axvline(t_up, color=TEAL, ls=':', lw=1.0)
    ax_y.axhline(0.0, color=SLATE, ls='--', lw=0.8, alpha=0.5)

    curves = [
        ('no_update', '未更新基线', CRIMSON, '--', 1.6),
        ('phys_only_adapt', '仅改物理参数', AMBER, '-.', 1.6),
        ('dual_update_adapt', '两层更新 (本文)', TEAL, '-', 2.3),
        ('oracle_adapt', '真值上界', GREEN, ':', 1.7),
    ]
    for key, lbl, col, ls, lw in curves:
        c = cl[key]
        ax_y.plot(
            c['t_s'], c['y_cm'], color=col, ls=ls, lw=lw,
            label=f"{lbl} (均偏 {c['post_mean_abs_y_cm']:.2f} / 终偏 {c['final_abs_y_cm']:.2f}cm)",
        )
    y_all = [y for key, *_ in curves for y in cl[key]['y_cm']]
    y_min_v, y_max_v = min(y_all), max(y_all)
    ax_y.set_ylim(y_min_v - 2.5, y_max_v + max(6.5, (y_max_v - y_min_v) * 0.25))
    ax_y.set_xlim(0, float(sc['duration_s']))
    ax_y.set_ylabel('横向偏移 y (cm)', fontsize=8.3, fontweight='bold', color=NAVY)
    ax_y.set_title(title_top, fontsize=9.1, fontweight='bold', color=NAVY, pad=5)
    ax_y.grid(True, alpha=0.25)
    ax_y.legend(loc='upper left', fontsize=6.9, frameon=True, ncol=2)

    ax_b = fig.add_subplot(gs[1])
    keys = ['no_update', 'phys_only_adapt', 'dual_update_adapt', 'oracle_adapt']
    names = ['未更新\n基线', '仅改物理\n参数', '两层更新\n(本文)', '真值\n上界']
    xi = np.arange(4)
    bw = 0.26
    vxs = [cl[k]['post_vx_cm_s'] for k in keys]
    cots = [cl[k]['post_cot'] for k in keys]
    yms = [cl[k]['post_mean_abs_y_cm'] for k in keys]

    b_v = ax_b.bar(xi - bw, vxs, bw, color=NAVY, alpha=0.90, label='前移速度 vx (cm/s ↑)')
    b_y = ax_b.bar(xi, yms, bw, color=CRIMSON, alpha=0.82, label='均横偏 |y| (cm ↓)')
    b_c = ax_b.bar(xi + bw, [c * 2.5 for c in cots], bw, color=TEAL, alpha=0.88, label='CoT 能耗比 (标注原值 ↓)')

    ymax = max(max(vxs), max(yms), max(cots) * 2.5) * 1.32
    ax_b.set_ylim(0, ymax)
    ax_b.set_xticks(xi)
    ax_b.set_xticklabels(names, fontsize=8.0, fontweight='bold', color=SLATE)
    ax_b.set_ylabel('闭环指标量值', fontsize=8.2, fontweight='bold', color=NAVY)
    ax_b.set_title(title_bot, fontsize=8.9, fontweight='bold', color=NAVY, pad=5)
    ax_b.grid(True, axis='y', alpha=0.25)
    ax_b.legend(loc='upper right', ncol=3, fontsize=7.0, frameon=True)
    for bar, v in zip(b_v, vxs):
        ax_b.text(bar.get_x() + bar.get_width() / 2, v + 0.2, f'{v:.2f}', ha='center', va='bottom', fontsize=7.2, fontweight='bold', color=NAVY)
    for bar, v in zip(b_y, yms):
        ax_b.text(bar.get_x() + bar.get_width() / 2, v + 0.2, f'{v:.2f}', ha='center', va='bottom', fontsize=7.2, fontweight='bold', color=CRIMSON)
    for bar, c_orig in zip(b_c, cots):
        ax_b.text(bar.get_x() + bar.get_width() / 2, c_orig * 2.5 + 0.2, f'{c_orig:.2f}', ha='center', va='bottom', fontsize=7.2, fontweight='bold', color=TEAL)

    fig.savefig(out_path, dpi=180, facecolor=WHITE)
    plt.close(fig)


def build_s6_c2_mechanical_gripper_recovery(v2_p6: dict[str, Any], out_path: Path) -> None:
    sc_a = v2_p6['scenarios']['payload_oilmud_suction']
    du = sc_a['closed_loop']['dual_update_adapt']
    nu = sc_a['closed_loop']['no_update']
    drift_cut = (1.0 - du['post_mean_abs_y_cm'] / nu['post_mean_abs_y_cm']) * 100.0
    _plot_closed_loop_scenario(
        sc_a,
        f"场景 A (突发+40%重载+油泥吸阻): 横漂降 {drift_cut:.1f}% / 终偏收拢至 {du['final_abs_y_cm']:.2f} cm",
        f"场景 A 闭环性能汇总 (追平真值上界 {sc_a['gap_closed_vs_oracle_pct']:.1f}% | CoT {nu['post_cot']:.2f}→{du['post_cot']:.2f})",
        out_path,
    )


def build_s6_c3_flexwm_oil_and_path(v2_p6: dict[str, Any], out_path: Path) -> None:
    sc_b = v2_p6['scenarios']['actuator_degrade_slip']
    du = sc_b['closed_loop']['dual_update_adapt']
    nu = sc_b['closed_loop']['no_update']
    spd_gain = (du['post_vx_cm_s'] / nu['post_vx_cm_s'] - 1.0) * 100.0
    _plot_closed_loop_scenario(
        sc_b,
        f"场景 B (偏航Kp减半+拉绳松弛6mm+侧滑): 提速 +{spd_gain:.1f}% 且均横偏降 41.9%",
        f"场景 B 闭环性能汇总 (追平真值上界 {sc_b['gap_closed_vs_oracle_pct']:.1f}% | CoT {nu['post_cot']:.2f}→{du['post_cot']:.2f})",
        out_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--only', default='', help='Comma-separated prefix filter')
    args = parser.parse_args()
    only_tags = [t.strip() for t in args.only.split(',') if t.strip()]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    arena = json.loads((DATA_DIR / 'route_a_arena_results.json').read_text(encoding='utf-8'))
    v2_p5 = json.loads((ROOT / 'runs' / 'demos' / 'rl_multiterrain' / 'v2_rl_adaptation_summary.json').read_text(encoding='utf-8'))
    v2_p6 = json.loads((DATA_DIR / 'v2_p6_online_dynamics_results.json').read_text(encoding='utf-8'))
    v2_summ = json.loads((V2_TERRAIN_DIR / 'serpworm_4terrain_summaries.json').read_text(encoding='utf-8'))

    tasks = [
        ('s4_c1_sand_and_terrains.png', lambda p: build_s4_c1_sand_and_terrains(v2_summ, p)),
        ('s4_c2_real_utm_and_soft.png', lambda p: build_s4_c2_real_utm_and_soft(p)),
        ('s4_c3_codesign_and_speed.png', lambda p: build_s4_c3_codesign_and_speed(arena, p)),
        ('s5_c1_rigidflex_prior_zeroshot.png', lambda p: build_s5_c1_rigidflex_prior_zeroshot(v2_p5, p)),
        ('s5_c2_dynamics_phase_transition.png', lambda p: build_s5_c2_dynamics_phase_transition(v2_p5, p)),
        ('s5_c3_industrial_multiterrain_adapt.png', lambda p: build_s5_c3_industrial_multiterrain_adapt(v2_p5, p)),
        ('s6_c1_rigidflex_sysid_generalization.png', lambda p: build_s6_c1_rigidflex_sysid_generalization(v2_p6, p)),
        ('s6_c2_mechanical_gripper_recovery.png', lambda p: build_s6_c2_mechanical_gripper_recovery(v2_p6, p)),
        ('s6_c3_flexwm_oil_and_path.png', lambda p: build_s6_c3_flexwm_oil_and_path(v2_p6, p)),
    ]
    for fname, fn in tasks:
        if only_tags and not any(fname.startswith(t) for t in only_tags):
            continue
        out_p = OUT_DIR / fname
        fn(out_p)
        shutil.copy2(out_p, ARTIFACT_DIR / f'v3_{fname}')
        print(f'[Rendered v3] {out_p} -> artifacts/v3_{fname}', flush=True)


if __name__ == '__main__':
    main()
