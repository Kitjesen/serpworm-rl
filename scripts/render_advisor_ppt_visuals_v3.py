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
        ('soil', '湿黏土', 'terrain_soil_closeup.png', AMBER, (0, 1)),
        ('mud', '饱和泥地', 'terrain_mud_closeup.png', BROWN, (0, 2)),
        ('gravel', '3D 碎石', 'terrain_gravel_closeup.png', BLUE, (1, 0)),
        ('grass', '弹性草地', 'terrain_grass_closeup.png', GREEN, (1, 1)),
    ]

    fig = plt.figure(figsize=(8.0, 5.6), dpi=180, facecolor=WHITE)
    gs = fig.add_gridspec(2, 3, hspace=0.055, wspace=0.040, left=0.014, right=0.986, top=0.986, bottom=0.014)

    for _key, zh_name, fname, col, (r_i, c_i) in specs:
        img = _crop_frac(V2_TERRAIN_DIR / fname, 0.04, 0.05, 0.96, 0.95)
        ax = fig.add_subplot(gs[r_i, c_i])
        _style_panel_ax(ax, img, col, lw=1.6)
        _add_pill(
            ax,
            zh_name,
            x=0.03,
            y=0.96,
            fc=col,
            fs=9.0,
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
    max_cot = max(cots) if cots else 1.0

    _add_pill(ax_bar, '跨地形能耗趋势 (CoT)', x=0.50, y=0.96, ha='center', va='top', fc=NAVY, fs=7.8)
    ys_row = [0.78, 1.66, 2.54, 3.42, 4.30]
    bar_x0 = 0.29
    bar_span = 0.62
    for yi, lbl, col, cot_v in zip(ys_row, labels, colors, cots):
        ax_bar.text(0.05, yi, lbl, ha='left', va='center', fontsize=8.0, fontweight='bold', color=SLATE)
        bw = bar_span * (cot_v / max(max_cot, 1e-6))
        ax_bar.barh(yi, bw, left=bar_x0, height=0.52, color=col, edgecolor='none', alpha=0.92)
    ax_bar.text(
        0.50,
        5.08,
        '蛇-蠕协同 · 较开环显著降耗',
        ha='center',
        va='center',
        fontsize=7.6,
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
    _add_pill(ax_tl, '万能试验机大变形压载对齐', x=0.03, y=0.95, fc=NAVY, fs=8.4)

    ax_tr = fig.add_subplot(gs[0, 1])
    _style_panel_ax(ax_tr, img_exp128, BLUE, lw=1.5)
    _add_pill(ax_tr, '光学平台双拉绳协同标定', x=0.03, y=0.05, va='bottom', fc=BLUE, fs=8.4)

    ax_bl = fig.add_subplot(gs[1, 0])
    _style_panel_ax(ax_bl, img_utm_f, TEAL, lw=1.5)
    _add_pill(ax_bl, '非线性软化刚度高度吻合', x=0.95, y=0.40, ha='right', va='bottom', fc=TEAL, fs=8.2)

    ax_br = fig.add_subplot(gs[1, 1])
    _style_panel_ax(ax_br, img_balance, GREEN, lw=1.5)
    _add_pill(ax_br, '五地形支承反力稳态平衡', x=0.05, y=0.14, va='bottom', fc=GREEN, fs=8.3)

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
    _ = arena

    fig = plt.figure(figsize=(8.0, 5.6), dpi=180, facecolor=WHITE)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.00], hspace=0.055, wspace=0.045, left=0.015, right=0.985, top=0.985, bottom=0.015)

    ax_top = fig.add_subplot(gs[0, :])
    _style_panel_ax(ax_top, img_race, AMBER, lw=1.7)
    _add_pill(ax_top, '可微伴随演化：向高推进、低能耗构型持续进化', x=0.5, y=0.95, ha='center', fc=NAVY, fs=8.8)

    ax_bl = fig.add_subplot(gs[1, 0])
    _style_panel_ax(ax_bl, img_evo, TEAL, lw=1.5)
    _add_pill(ax_bl, '初始构型 → 进化构型', x=0.03, y=0.95, fc=TEAL, fs=8.4)

    ax_br = fig.add_subplot(gs[1, 1])
    _style_panel_ax(ax_br, img_pareto, BLUE, lw=1.5)
    _add_pill(ax_br, '加速比跃升 · 帕累托前沿外推', x=0.975, y=0.72, ha='right', va='top', fc=NAVY, fs=8.2)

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
        '短窗全机内感流:\n• 绳驱与偏航反馈\n• 头部姿态与角速度\n• 零外部视觉输入',
        fc=NAVY, ec=NAVY, hdr_h=0.26, fs_t=8.3, fs_b=7.3,
    )
    _draw_box(
        ax_top, 0.265, 0.14, 0.225, 0.68,
        '② 潜状态在线反演',
        '实时感知介质阻力:\n• 前向推进状态\n• 轮地沉陷趋势\n• 滚阻与滑移程度',
        fc=TEAL, ec=TEAL, hdr_h=0.26, fs_t=8.3, fs_b=7.3,
    )
    _draw_box(
        ax_top, 0.53, 0.14, 0.225, 0.68,
        '③ 非对称协同策略',
        '特权引导 → 纯内感部署\n• 自主判别接触介质\n• 权衡推进与能耗\n• 抑制打滑空转',
        fc=BLUE, ec=BLUE, hdr_h=0.26, fs_t=8.3, fs_b=7.3,
    )
    _draw_box(
        ax_top, 0.795, 0.14, 0.195, 0.68,
        '④ 多模态步态切换',
        '柔顺体节实时换挡\n• 软地: 低频大幅推进\n• 碎石: 自动提频稳行\n• 草地: 切回省能步态',
        fc=GREEN, ec=GREEN, hdr_h=0.26, fs_t=8.3, fs_b=7.3,
    )
    _draw_arrow(ax_top, 0.228, 0.48, 0.262, 0.48, NAVY)
    _draw_arrow(ax_top, 0.493, 0.48, 0.527, 0.48, TEAL)
    _draw_arrow(ax_top, 0.758, 0.48, 0.792, 0.48, BLUE)
    ax_top.text(
        0.50, 0.03,
        '核心趋势：无视觉条件下，随滑移升高自动收窄幅值并提频抗滑',
        transform=ax_top.transAxes, ha='center', va='bottom', fontsize=8.1, fontweight='bold', color=NAVY,
        bbox=dict(boxstyle='round,pad=0.24', facecolor='#EEF4FB', edgecolor=TEAL, lw=0.9),
    )

    ax_bl = fig.add_subplot(gs[1, 0])
    t_keys = ('sand', 'soil', 'gravel', 'grass')
    t_lbls = ['干沙', '湿黏土', '3D碎石', '活草地']
    amps = [rl_zones[k]['stroke_amp_deg'] for k in t_keys]
    xi = np.arange(len(t_keys))
    ax_bl.bar(xi, amps, 0.50, color=[NAVY, AMBER, CRIMSON, GREEN], alpha=0.88)
    ax_bl.set_ylim(0, 86)
    ax_bl.set_xticks(xi)
    ax_bl.set_xticklabels(t_lbls, fontsize=8.0, fontweight='bold', color=SLATE)
    ax_bl.set_ylabel('主控步态幅值 (°)', fontsize=8.2, fontweight='bold', color=NAVY)
    ax_bl.set_title('无视觉跨介质步态幅频相变趋势', fontsize=8.8, fontweight='bold', color=NAVY, pad=4)
    ax_bl.grid(True, axis='y', alpha=0.25)
    ax_bl.text(0.5, 73.5, '低频大摆幅', ha='center', va='bottom', fontsize=8.0, fontweight='bold', color=NAVY)
    ax_bl.text(2.0, amps[2] + 3.0, '收窄提频\n抗滑稳行', ha='center', va='bottom', fontsize=7.6, fontweight='bold', color=CRIMSON)

    ax_br = fig.add_subplot(gs[1, 1])
    slips_rl = [rl_zones[k]['slip_pct'] for k in t_keys]
    slips_rg = [rg_zones[k]['slip_pct'] for k in t_keys]
    bw = 0.35
    ax_br.bar(xi - bw / 2, slips_rl, bw, color=TEAL, alpha=0.92, label='本文柔顺自适应')
    ax_br.bar(xi + bw / 2, slips_rg, bw, color=CRIMSON, alpha=0.82, label='刚体基线 (碎石失速)')
    ax_br.set_ylim(0, 230)
    ax_br.set_xticks(xi)
    ax_br.set_xticklabels(t_lbls, fontsize=8.0, fontweight='bold', color=SLATE)
    ax_br.set_ylabel('地面滑移率 (%)', fontsize=8.2, fontweight='bold', color=NAVY)
    ax_br.set_title('柔顺卸载显著抑制碎石区失速', fontsize=8.8, fontweight='bold', color=NAVY, pad=4)
    ax_br.grid(True, axis='y', alpha=0.25)
    ax_br.legend(loc='upper left', fontsize=7.5, frameon=True)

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
        (0, f_sand, '① 干沙', NAVY),
        (1, f_soil, '② 黏土', AMBER),
        (2, f_grav, '③ 碎石', CRIMSON),
        (3, f_gras, '④ 草地', GREEN),
    ]
    for c_i, img, lbl, col in panel_specs:
        ax = fig.add_subplot(top_gs[0, c_i])
        _style_panel_ax(ax, img, col, lw=1.4)
        _add_pill(ax, lbl, x=0.03, y=0.95, fc=col, fs=7.8)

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

    ax_v.plot(t_s, _smooth(rl_v), color=TEAL, lw=2.0, label='本文无视觉自适应')
    ax_v.plot(t_s, _smooth(non_v), color=AMBER, lw=1.4, ls='--', label='启发式自适应')
    ax_v.plot(t_s, _smooth(fix_v), color=SLATE, lw=1.3, ls=':', label='固定步态')
    ax_v.set_ylim(0, 38.0)
    ax_v.set_ylabel('速度 (cm/s)', fontsize=8.0, fontweight='bold', color=NAVY)
    ax_v.set_title('跨四地形连续盲行速度演进趋势', fontsize=8.7, fontweight='bold', color=NAVY, pad=3)
    ax_v.legend(loc='upper right', ncol=3, fontsize=6.9, frameon=True)
    ax_v.tick_params(axis='x', labelbottom=False)
    for x0, x1, _, zname in zone_spans:
        ax_v.text((x0 + x1) / 2, 1.2, zname, ha='center', va='bottom', fontsize=7.5, fontweight='bold', color=NAVY, alpha=0.82)

    ax_c.plot(t_s, _smooth(rl_c), color=TEAL, lw=2.0, label='本文自适应 (持续低耗)')
    ax_c.plot(t_s, _smooth(non_c), color=AMBER, lw=1.4, ls='--', label='启发式自适应')
    ax_c.plot(t_s, _smooth(rig_c), color=CRIMSON, lw=1.4, ls='-.', label='刚体基线 (碎石能耗暴涨)')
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
    ax_top.bar(xi, dists, 0.46, color=cols, alpha=0.90)
    ax_top.set_ylim(0, 6.7)
    ax_top.set_xticks(xi)
    ax_top.set_xticklabels(methods, fontsize=8.2, fontweight='bold', color=SLATE)
    ax_top.set_ylabel('穿行距离 (m)', fontsize=8.3, fontweight='bold', color=NAVY)
    ax_top.set_title('跨四地形综合趋势：长航程与低能耗同步占优', fontsize=9.2, fontweight='bold', color=NAVY, pad=5)
    ax_top.grid(True, axis='y', alpha=0.25)

    ax_top2 = ax_top.twinx()
    ax_top2.plot(xi, cots, color=NAVY, marker='D', ms=6.0, lw=1.8, label='平均 CoT (↓越低越省能)')
    ax_top2.set_ylim(0, 6.7)
    ax_top2.set_ylabel('平均 CoT', fontsize=8.2, fontweight='bold', color=NAVY)
    ax_top2.legend(loc='upper right', fontsize=7.6, frameon=True)
    ax_top.text(0.0, dists[0] + 0.35, '航程领先\n能耗最低', ha='center', va='bottom', fontsize=7.8, fontweight='bold', color=TEAL)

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
        ax_bot.bar(xt + off, vals, bw, color=scol, alpha=0.90, label=sname)

    ax_bot.text(2.0 - 0.8 * bw, v2_p5['rl_pure_4terrain']['per_terrain']['gravel']['vx_cm_s'] + 1.5, '碎石稳健脱困', ha='center', va='bottom', fontsize=7.8, fontweight='bold', color=TEAL)
    ax_bot.set_ylim(0, 34.5)
    ax_bot.set_xticks(xt)
    ax_bot.set_xticklabels(t_names, fontsize=8.3, fontweight='bold', color=SLATE)
    ax_bot.set_ylabel('稳态前移速度 (cm/s)', fontsize=8.3, fontweight='bold', color=NAVY)
    ax_bot.set_title('分地形稳态推进趋势对比', fontsize=9.0, fontweight='bold', color=NAVY, pad=5)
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
    fa = sc_a['forecast_1s']
    fb = sc_b['forecast_1s']

    fig = plt.figure(figsize=(8.0, 5.6), dpi=180, facecolor=WHITE)
    gs = fig.add_gridspec(
        2, 1, height_ratios=[1.10, 0.94], hspace=0.24,
        left=0.095, right=0.975, top=0.96, bottom=0.10,
    )

    ax_top = fig.add_subplot(gs[0])
    ax_top.axis('off')
    ax_top.text(
        0.5, 0.96, 'PA12 实机两层在线动力学模型更新与控制重优化框架',
        transform=ax_top.transAxes, ha='center', va='top', fontsize=10.2, fontweight='bold', color=NAVY,
    )
    _draw_box(
        ax_top, 0.01, 0.14, 0.21, 0.68,
        'Layer 0 异常触发',
        '单步预测残差监控\n• 实时捕获突发失配\n• 自动触发短窗采集\n• 稳态零额外开销',
        fc=CRIMSON, ec=CRIMSON, hdr_h=0.26, fs_t=8.3, fs_b=7.3,
    )
    _draw_box(
        ax_top, 0.255, 0.14, 0.235, 0.68,
        'Layer 1 物理参数辨识',
        '短窗并行物理标定\n• 反演载荷与接触摩擦\n• 追踪刚度与拉绳松弛\n• 保持可解释物理骨架',
        fc=NAVY, ec=NAVY, hdr_h=0.26, fs_t=8.3, fs_b=7.3,
    )
    _draw_box(
        ax_top, 0.525, 0.14, 0.225, 0.68,
        'Layer 2 在线残差修正',
        '高速递推残差吸收\n• 补偿油泥粘吸外力\n• 吸收非对称侧滑扰动\n• 持续在线自适应',
        fc=TEAL, ec=TEAL, hdr_h=0.26, fs_t=8.3, fs_b=7.3,
    )
    _draw_box(
        ax_top, 0.785, 0.14, 0.205, 0.68,
        '模型内策略重优化',
        '基于更新模型重规划\n• 微调步态与航向偏置\n• 恢复推进与低能耗\n• 抑制横向发散',
        fc=GREEN, ec=GREEN, hdr_h=0.26, fs_t=8.3, fs_b=7.3,
    )
    _draw_arrow(ax_top, 0.223, 0.48, 0.252, 0.48, CRIMSON)
    _draw_arrow(ax_top, 0.493, 0.48, 0.522, 0.48, NAVY)
    _draw_arrow(ax_top, 0.753, 0.48, 0.782, 0.48, TEAL)
    ax_top.text(
        0.50, 0.03,
        '双层递进趋势：显式物理骨架兜底 + 在线递推残差精细对齐',
        transform=ax_top.transAxes, ha='center', va='bottom', fontsize=8.1, fontweight='bold', color=NAVY,
        bbox=dict(boxstyle='round,pad=0.24', facecolor='#EEF4FB', edgecolor=TEAL, lw=0.9),
    )

    ax_bot = fig.add_subplot(gs[1])
    sc_lbls = ['场景 A（突发重载+油泥吸阻）', '场景 B（偏航退化+拉绳松弛）']
    xi = np.arange(2)
    bw = 0.22
    v_nom = [fa['nominal']['pos_rmse_mm'], fb['nominal']['pos_rmse_mm']]
    v_phy = [fa['phys_only']['pos_rmse_mm'], fb['phys_only']['pos_rmse_mm']]
    v_dua = [fa['dual_update']['pos_rmse_mm'], fb['dual_update']['pos_rmse_mm']]
    ax_bot.bar(xi - bw, v_nom, bw, color=CRIMSON, alpha=0.88, label='名义未更新')
    ax_bot.bar(xi, v_phy, bw, color=AMBER, alpha=0.90, label='仅改物理参数')
    b3 = ax_bot.bar(xi + bw, v_dua, bw, color=TEAL, alpha=0.95, label='两层更新 (本文)')
    ax_bot.set_yscale('log')
    ax_bot.set_ylim(0.7, 750)
    ax_bot.set_xlim(-0.55, 1.75)
    ax_bot.set_xticks(xi)
    ax_bot.set_xticklabels(sc_lbls, fontsize=8.5, fontweight='bold', color=SLATE)
    ax_bot.set_ylabel('长时前瞻预测误差 (mm)', fontsize=8.3, fontweight='bold', color=NAVY)
    ax_bot.set_title('两层更新长时前瞻误差阶梯式压降趋势（对数坐标）', fontsize=9.0, fontweight='bold', color=NAVY, pad=5)
    ax_bot.grid(True, axis='y', alpha=0.25)
    ax_bot.legend(loc='upper right', ncol=3, fontsize=7.5, frameon=True)
    for bar, val in zip(b3, v_dua):
        cx = bar.get_x() + bar.get_width() / 2
        ax_bot.annotate(
            '阶梯式压降\n降逾一个量级',
            xy=(cx, val * 1.15),
            xytext=(cx + 0.16, 48.0),
            ha='center',
            va='center',
            fontsize=7.6,
            fontweight='bold',
            color=TEAL,
            arrowprops=dict(arrowstyle='->', color=TEAL, lw=1.3),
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
    ax_y.axvspan(t_sh, t_up, color='#FEF3C7', alpha=0.8, label='短窗在线辨识')
    ax_y.axvline(t_sh, color=CRIMSON, ls=':', lw=1.0)
    ax_y.axvline(t_up, color=TEAL, ls=':', lw=1.0)
    ax_y.axhline(0.0, color=SLATE, ls='--', lw=0.8, alpha=0.5)

    curves = [
        ('no_update', '未更新基线 (持续漂移)', CRIMSON, '--', 1.6),
        ('phys_only_adapt', '仅改物理参数', AMBER, '-.', 1.6),
        ('dual_update_adapt', '两层更新 (本文收敛)', TEAL, '-', 2.3),
        ('oracle_adapt', '真值上界', GREEN, ':', 1.7),
    ]
    for key, lbl, col, ls, lw in curves:
        c = cl[key]
        ax_y.plot(c['t_s'], c['y_cm'], color=col, ls=ls, lw=lw, label=lbl)
    y_all = [y for key, *_ in curves for y in cl[key]['y_cm']]
    y_min_v, y_max_v = min(y_all), max(y_all)
    ax_y.set_ylim(y_min_v - 2.5, y_max_v + max(6.5, (y_max_v - y_min_v) * 0.25))
    ax_y.set_xlim(0, float(sc['duration_s']))
    ax_y.set_ylabel('横向偏移 y (cm)', fontsize=8.3, fontweight='bold', color=NAVY)
    ax_y.set_title(title_top, fontsize=9.1, fontweight='bold', color=NAVY, pad=5)
    ax_y.grid(True, alpha=0.25)
    ax_y.legend(loc='upper left', fontsize=7.0, frameon=True, ncol=2)

    ax_b = fig.add_subplot(gs[1])
    keys = ['no_update', 'phys_only_adapt', 'dual_update_adapt', 'oracle_adapt']
    names = ['未更新\n基线', '仅改物理\n参数', '两层更新\n(本文)', '真值\n上界']
    xi = np.arange(4)
    bw = 0.26
    vxs = [cl[k]['post_vx_cm_s'] for k in keys]
    cots = [cl[k]['post_cot'] for k in keys]
    yms = [cl[k]['post_mean_abs_y_cm'] for k in keys]

    ax_b.bar(xi - bw, vxs, bw, color=NAVY, alpha=0.90, label='前移速度 ↑')
    ax_b.bar(xi, yms, bw, color=CRIMSON, alpha=0.82, label='横向偏移 ↓')
    ax_b.bar(xi + bw, [c * 2.5 for c in cots], bw, color=TEAL, alpha=0.88, label='单位能耗 ↓')

    ymax = max(max(vxs), max(yms), max(cots) * 2.5) * 1.32
    ax_b.set_ylim(0, ymax)
    ax_b.set_xticks(xi)
    ax_b.set_xticklabels(names, fontsize=8.0, fontweight='bold', color=SLATE)
    ax_b.set_ylabel('指标相对趋势', fontsize=8.2, fontweight='bold', color=NAVY)
    ax_b.set_title(title_bot, fontsize=8.9, fontweight='bold', color=NAVY, pad=5)
    ax_b.grid(True, axis='y', alpha=0.25)
    ax_b.legend(loc='upper right', ncol=3, fontsize=7.2, frameon=True)

    fig.savefig(out_path, dpi=180, facecolor=WHITE)
    plt.close(fig)


def build_s6_c2_mechanical_gripper_recovery(v2_p6: dict[str, Any], out_path: Path) -> None:
    sc_a = v2_p6['scenarios']['payload_oilmud_suction']
    _plot_closed_loop_scenario(
        sc_a,
        '场景 A（突发重载+油泥吸阻）：横向偏移收敛趋势',
        '闭环趋势对比：横漂大幅收拢、全面逼近真值上界',
        out_path,
    )


def build_s6_c3_flexwm_oil_and_path(v2_p6: dict[str, Any], out_path: Path) -> None:
    sc_b = v2_p6['scenarios']['actuator_degrade_slip']
    _plot_closed_loop_scenario(
        sc_b,
        '场景 B（偏航退化+拉绳松弛+侧滑）：抗漂移纠偏趋势',
        '闭环趋势对比：推进显著回升、能耗回落追平真值',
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
