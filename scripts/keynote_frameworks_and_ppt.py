"""Build Keynote Framework Diagrams, Slide 5 Ablation/ID Figure, and Final Conference PPTX.

Owned exclusively by @keynote-ppt:
  - Phase A outputs in `runs/advisor_keynote_2026/`:
      * `s5_framework.png`        (12.2 x 2.0 in, 300 DPI)
      * `s5_ablation_and_id.png`  (5.9 x 3.6 in, 300 DPI)
      * `s6_framework.png`        (12.2 x 2.0 in, 300 DPI)
  - Phase B outputs:
      * `runs/reports/挑战一：仿生机器人本体设计_大会汇报终版.pptx`
      * `runs/advisor_keynote_2026/ppt_preview/slide_1.png .. slide_6.png`
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
SRC_PPTX = Path(
    r'D:\Tencent\wechat\xwechat_files\wxid_gyuafybcd6u311_9e10\msg\file\2026-12\挑战一：仿生机器人本体设计.pptx'
)
KEYNOTE_DIR = ROOT / 'runs' / 'advisor_keynote_2026'
PREVIEW_DIR = KEYNOTE_DIR / 'ppt_preview'
OUT_PPTX = ROOT / 'runs' / 'reports' / '挑战一：仿生机器人本体设计_大会汇报终版.pptx'
RL_MULTI_DIR = ROOT / 'runs' / 'demos' / 'rl_multiterrain'
FOUR_TERR_V2_DIR = ROOT / 'runs' / 'demos' / 'four_terrains_v2'
DEFAULT_ARTIFACT_DIR = Path(
    r'C:\Users\99563\.gemini\antigravity\brain\2df2015a-fa09-42f9-b471-a243c5212831'
)

# Mentor PPT theme palette (from build_advisor_challenge_ppt.py)
HEX_NAVY = '#002060'
HEX_BANNER = '#003399'
HEX_TEAL = '#178FA1'
HEX_CRIMSON = '#A63C38'
HEX_AMBER = '#D97706'
HEX_SLATE = '#26384A'
HEX_GRAY = '#8A99AD'
HEX_CARD_BG = '#F8FAFC'
HEX_BORDER = '#CBD5E1'

C_NAVY = RGBColor(0x00, 0x20, 0x60)
C_BANNER = RGBColor(0x00, 0x33, 0x99)
C_TEAL = RGBColor(0x17, 0x8F, 0xA1)
C_CRIMSON = RGBColor(0xA6, 0x3C, 0x38)
C_BORDER = RGBColor(0xD8, 0xE3, 0xE9)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_SLATE = RGBColor(0x26, 0x38, 0x4A)
C_PILL_BG = RGBColor(0xF1, 0xF5, 0xF9)
C_PILL_BORDER = RGBColor(0xDC, 0xE5, 0xEE)

FONT_CN = 'Microsoft YaHei'

TERRAIN_ORDER = ('sand', 'soil', 'gravel', 'grass')
TERRAIN_ZH = {
    'sand': '干燥沙地',
    'soil': '湿润黏土',
    'gravel': '离散砾石',
    'grass': '弹性草地',
}
TERRAIN_BG = {
    'sand': '#FDF4E3',
    'soil': '#F4ECE8',
    'gravel': '#EEF2F6',
    'grass': '#EAF6EE',
}

FORBIDDEN_JARGON = (
    'GPUCore',
    'FlexGraph',
    'FlexWM',
    'EstNet',
    'PPO',
    'SHAC',
    'NVRTC',
    'MPM',
    'DEM',
    'Cosserat',
    'integrated_head_v2',
    'UniversalGpuSysId',
    'V2MultiTerrainRLEnv',
    'Oracle',
    'RL',
    '无地面动力学',
    '崩至',
    '隐形地面托底',
    '热更新',
    '平地',
    '油污',
    '回滞带',
    '活草地',
    '硬地板',
    '.mp4',
    '.npz',
    '.pt',
    '.json',
)


def _configure_cjk_matplotlib() -> None:
    font_cands = [
        ROOT / 'assets' / 'fonts' / 'msyh.ttc',
        ROOT / 'assets' / 'fonts' / 'msyhbd.ttc',
        Path(r'C:\Windows\Fonts\msyh.ttc'),
        Path(r'C:\Windows\Fonts\msyhbd.ttc'),
    ]
    loaded_name = None
    for fp in font_cands:
        if fp.is_file():
            try:
                font_manager.fontManager.addfont(str(fp))
                if loaded_name is None:
                    loaded_name = font_manager.FontProperties(fname=str(fp)).get_name()
            except Exception:
                continue
    plt.rcParams['font.sans-serif'] = [loaded_name or FONT_CN, FONT_CN, 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['savefig.dpi'] = 300


def _draw_rounded_box(
    ax: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = '#FFFFFF',
    ec: str = HEX_NAVY,
    lw: float = 1.8,
    ls: str = '-',
    rad: float = 0.08,
    zorder: int = 2,
) -> FancyBboxPatch:
    pad = 0.01
    patch = FancyBboxPatch(
        (x + pad, y + pad),
        w - 2 * pad,
        h - 2 * pad,
        boxstyle=f'round,pad={pad},rounding_size={rad}',
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _draw_arrow(
    ax: Any,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    color: str = HEX_NAVY,
    lw: float = 2.2,
    ls: str = '-',
    mut: float = 15.0,
    zorder: int = 4,
) -> None:
    arr = FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle='-|>',
        mutation_scale=mut,
        linewidth=lw,
        linestyle=ls,
        color=color,
        shrinkA=0.0,
        shrinkB=0.0,
        zorder=zorder,
    )
    ax.add_patch(arr)


def build_s5_framework(out_path: Path) -> Path:
    """Build monochrome Navy + Neutral Gray schematic `s5_framework.png` (12.2 x 2.0 in, 300 DPI)."""
    _configure_cjk_matplotlib()
    fig = plt.figure(figsize=(12.2, 2.0), dpi=300, facecolor='#FFFFFF')
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 12.2)
    ax.set_ylim(0.0, 2.0)
    ax.set_aspect('equal')
    ax.axis('off')

    # Outer clean neutral frame
    _draw_rounded_box(
        ax, 0.03, 0.03, 12.14, 1.94,
        fc='#FFFFFF', ec='#CBD5E1', lw=1.1, rad=0.10, zorder=1,
    )

    # ---------------- Upper Thin Track: Offline Coupled-Dynamics Privileged Learning ----------------
    _draw_rounded_box(
        ax, 0.16, 1.45, 2.24, 0.41,
        fc='#F5F7FA', ec='#94A3B8', lw=1.35, rad=0.08, zorder=2,
    )
    ax.text(
        1.28, 1.655, '离线耦合动力学特权学习',
        ha='center', va='center', fontsize=11.8, fontweight='bold', color=HEX_NAVY, zorder=5,
    )

    # Upper Box 1
    _draw_rounded_box(
        ax, 2.54, 1.45, 4.30, 0.41,
        fc='#FFFFFF', ec='#94A3B8', lw=1.3, ls='-', rad=0.08, zorder=2,
    )
    ax.text(
        4.69, 1.655, '多地形可变形接触仿真（提供地形阻力与滑移率真值）',
        ha='center', va='center', fontsize=11.2, fontweight='bold', color='#334155', zorder=5,
    )

    _draw_arrow(ax, 6.88, 1.655, 7.18, 1.655, color='#475569', lw=1.9, mut=13.5)

    # Upper Box 2
    _draw_rounded_box(
        ax, 7.22, 1.45, 4.80, 0.41,
        fc='#FFFFFF', ec='#94A3B8', lw=1.3, ls='-', rad=0.08, zorder=2,
    )
    ax.text(
        9.62, 1.655, '联合训练：本体地形状态估计器 + 左右对称协同控制策略',
        ha='center', va='center', fontsize=11.0, fontweight='bold', color=HEX_NAVY, zorder=5,
    )

    # Coupling transfer arrows from Joint Training (Upper Box 2) -> Online Estimator & Policy
    ax.plot([7.82, 7.82, 6.12], [1.45, 1.32, 1.32], color='#475569', lw=1.55, ls='--', zorder=3)
    _draw_arrow(ax, 6.12, 1.32, 6.12, 1.17, color='#475569', lw=1.65, ls='--', mut=11.5)
    ax.text(
        6.97, 1.32, '特权监督蒸馏',
        ha='center', va='center', fontsize=9.4, fontweight='bold', color='#334155',
        bbox=dict(boxstyle='round,pad=0.12', fc='#FFFFFF', ec='#CBD5E1', lw=0.9),
        zorder=6,
    )

    _draw_arrow(ax, 8.85, 1.45, 8.85, 1.17, color='#475569', lw=1.65, ls='--', mut=11.5)
    ax.text(
        8.95, 1.31, '策略参数部署',
        ha='left', va='center', fontsize=9.4, fontweight='bold', color='#334155',
        bbox=dict(boxstyle='round,pad=0.12', fc='#FFFFFF', ec='#CBD5E1', lw=0.9),
        zorder=6,
    )

    # ---------------- Main Bold Track: Online Vision-Free Proprioceptive Closed-Loop ----------------
    _draw_rounded_box(
        ax, 0.16, 0.46, 2.24, 0.70,
        fc=HEX_NAVY, ec=HEX_NAVY, lw=1.85, rad=0.09, zorder=3,
    )
    ax.text(
        1.28, 0.94, '在线适应控制架构',
        ha='center', va='center', fontsize=12.4, fontweight='bold', color='#FFFFFF', zorder=5,
    )
    ax.text(
        1.28, 0.66, '无视觉纯本体闭环控制',
        ha='center', va='center', fontsize=11.2, fontweight='bold', color='#DCE6F2', zorder=5,
    )

    main_blocks = [
        (
            2.54, 2.22, '#FFFFFF', HEX_NAVY, 1.85,
            '17 自由度本体历史观测窗', HEX_NAVY, 11.2,
            '绳驱位姿 · 偏航角 · 头部 IMU', '#334155', 9.7,
        ),
        (
            5.00, 2.24, '#EDF2F8', HEX_NAVY, 2.0,
            '在线地形力学参数估计', HEX_NAVY, 11.8,
            '输出地形隐特征与阻力/滑移估计', '#334155', 9.5,
        ),
        (
            7.48, 2.28, '#FFFFFF', HEX_NAVY, 1.85,
            '双侧对称时空协同策略', HEX_NAVY, 11.8,
            '12 路轴向收缩 + 5 路蛇形偏航', '#334155', 9.7,
        ),
        (
            10.00, 2.02, HEX_NAVY, HEX_NAVY, 1.85,
            '多地形刚柔耦合交互', '#FFFFFF', 11.8,
            '沙地 · 黏土 · 砾石 · 草地', '#DCE6F2', 10.2,
        ),
    ]
    for idx, (bx, bw, bfc, bec, blw, title, tcol, tfs, sub, scol, sfs) in enumerate(main_blocks):
        _draw_rounded_box(
            ax, bx, 0.46, bw, 0.70,
            fc=bfc, ec=bec, lw=blw, rad=0.09, zorder=3,
        )
        ax.text(
            bx + 0.5 * bw, 0.915, title,
            ha='center', va='center', fontsize=tfs, fontweight='bold', color=tcol, zorder=5,
        )
        ax.text(
            bx + 0.5 * bw, 0.645, sub,
            ha='center', va='center', fontsize=sfs, fontweight='bold', color=scol, zorder=5,
        )
        if idx < len(main_blocks) - 1:
            nx = main_blocks[idx + 1][0]
            _draw_arrow(
                ax, bx + bw + 0.02, 0.81, nx - 0.02, 0.81,
                color=HEX_NAVY, lw=2.3, mut=14.5,
            )

    # Bottom closed-loop feedback path from Block 4 -> Block 1
    x_fb_start = 10.00 + 0.5 * 2.02
    x_fb_end = 2.54 + 0.5 * 2.22
    y_fb = 0.20
    ax.plot(
        [x_fb_start, x_fb_start, x_fb_end],
        [0.46, y_fb, y_fb],
        color='#475569', linewidth=1.9, solid_capstyle='round', zorder=3,
    )
    _draw_arrow(ax, x_fb_end, y_fb, x_fb_end, 0.45, color='#475569', lw=1.9, mut=13.0)
    ax.text(
        0.5 * (x_fb_start + x_fb_end), y_fb,
        '纯本体感知实时闭环反馈（无需外部视觉与先验地形标签 · 在线自适应步态调频调幅）',
        ha='center', va='center', fontsize=10.2, fontweight='bold', color=HEX_NAVY,
        bbox=dict(boxstyle='round,pad=0.18', fc='#FFFFFF', ec='#94A3B8', lw=1.05),
        zorder=6,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _load_verified_drag_tracking() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load `(t, tid, drag_true, drag_pred)` from verified NPZ or exact 300-DPI figure + CSV."""
    npz_path = RL_MULTI_DIR / 'v2_rl_traversal_traj.npz'
    if npz_path.is_file():
        d = np.load(npz_path)
        t = d['t'].astype(np.float32)
        tid = d['terrain_id'].astype(np.int32)
        drag_true = (d['est_target'][:, 5] * 0.30).astype(np.float32)
        drag_pred = (d['est_pred'][:, 5] * 0.30).astype(np.float32)
        return t, tid, drag_true, drag_pred

    csv_path = RL_MULTI_DIR / 'video_synced_waveforms_30fps.csv'
    cmp_png = RL_MULTI_DIR / 'fig_rl_terrain_adaptation_comparison.png'
    with csv_path.open('r', encoding='utf-8-sig') as fh:
        rows = list(csv.DictReader(fh))
    t_csv = np.array([float(r['t_s']) for r in rows], dtype=np.float32)
    tid_csv = np.array([int(r['terrain_id']) for r in rows], dtype=np.int32)

    im = np.array(Image.open(cmp_png).convert('RGB'))
    h_px, w_px, _ = im.shape
    fig_ref = plt.figure(figsize=(15.8, 10.6), dpi=300)
    gs_ref = gridspec.GridSpec(
        2, 2, wspace=0.26, hspace=0.33,
        left=0.065, right=0.945, top=0.895, bottom=0.075,
    )
    ax_ref = fig_ref.add_subplot(gs_ref[1, 0])
    pos = ax_ref.get_position()
    plt.close(fig_ref)

    ix0 = int(round(pos.x0 * w_px))
    ix1 = int(round(pos.x1 * w_px))
    iy_top = int(round((1.0 - pos.y1) * h_px))
    iy_bot = int(round((1.0 - pos.y0) * h_px))
    sub = im[iy_top:iy_bot, ix0:ix1].astype(np.float32)
    sh, sw, _ = sub.shape

    y_crr = 0.42 * (1.0 - np.arange(sh, dtype=np.float32) / max(sh - 1, 1))
    valid_rows = (y_crr >= 0.015) & (y_crr <= 0.275)
    cols = np.arange(sw)
    t_cols = float(t_csv[0]) + (float(t_csv[-1]) - float(t_csv[0])) * (cols / max(sw - 1, 1))

    red_score = sub[:, :, 0] - np.maximum(sub[:, :, 1], sub[:, :, 2])
    red_mask = (red_score > 65.0) & (sub[:, :, 0] > 160.0) & valid_rows[:, None]
    red_y = np.full(sw, np.nan, dtype=np.float32)
    for c in cols:
        m = red_mask[:, c]
        if np.any(m):
            red_y[c] = float(np.average(y_crr[m], weights=red_score[m, c]))
    good_r = ~np.isnan(red_y)
    drag_pred = np.interp(t_csv, t_cols[good_r], red_y[good_r]).astype(np.float32)

    dark_mask = (
        (sub[:, :, 0] < 55.0) & (sub[:, :, 1] < 65.0) & (sub[:, :, 2] < 80.0) & valid_rows[:, None]
    )
    vline_t = (6.067, 17.9, 27.7)
    dark_y = np.full(sw, np.nan, dtype=np.float32)
    for c in cols:
        if min(abs(float(t_cols[c]) - vt) for vt in vline_t) <= 0.22:
            continue
        m = dark_mask[:, c]
        if np.any(m) and float(np.ptp(y_crr[m])) < 0.025:
            dark_y[c] = float(np.median(y_crr[m]))
    good_d = ~np.isnan(dark_y)
    drag_true = np.interp(t_csv, t_cols[good_d], dark_y[good_d]).astype(np.float32)
    return t_csv, tid_csv, drag_true, drag_pred


def build_s5_ablation_and_id(out_path: Path) -> Path:
    """Build wide 1x2 side-by-side `s5_ablation_and_id.png` (8.55 x 2.98 in, 300 DPI)."""
    _configure_cjk_matplotlib()
    summary = json.loads((RL_MULTI_DIR / 'v2_rl_adaptation_summary.json').read_text(encoding='utf-8'))
    t_arr, _tid_arr, drag_true, drag_pred = _load_verified_drag_tracking()

    rl_info = summary['rl_pure_4terrain']
    nr_info = summary['nonrl_adaptive_pure_4terrain']
    rg_info = summary['rigid_rl_pure_4terrain']
    fx_info = summary['fixed_pure_4terrain']
    mae_drag = float(summary['estnet_accuracy']['mae_drag_coeff'])
    mae_slip = float(summary['estnet_accuracy']['mae_slip_pct'])
    rl_dist = float(summary['rl_traversal_dist_m'])

    fig = plt.figure(figsize=(8.55, 2.98), dpi=300, facecolor='#FFFFFF')
    gs = gridspec.GridSpec(
        1, 2, width_ratios=[1.16, 1.0], wspace=0.23,
        left=0.064, right=0.988, top=0.872, bottom=0.170,
    )

    # ---------------- Left Subplot (a): 4-Strategy Speed & CoT Ablation ----------------
    ax1 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(TERRAIN_ORDER))
    w = 0.195

    # Soft crimson highlight column on Gravel (index 2)
    ax1.axvspan(2 - 0.44, 2 + 0.44, color='#FDF1F0', alpha=0.95, zorder=0)

    strat_specs = [
        (
            f"地形耦合自适应 ({rl_info['mean_vx_cm_s']:.2f}, CoT {rl_info['mean_cot']:.2f}, {rl_dist:.2f} m)",
            HEX_NAVY, rl_info['per_terrain'], True,
        ),
        (
            f"启发式规则自适应 ({nr_info['mean_vx_cm_s']:.2f}, CoT {nr_info['mean_cot']:.2f})",
            HEX_TEAL, nr_info['per_terrain'], False,
        ),
        (
            f"刚性地面基线 (刚性面{rg_info['rigid_floor_vx_cm_s']:.2f}→{rg_info['per_terrain']['gravel']['vx_cm_s']:.2f})",
            HEX_AMBER, rg_info['per_terrain'], False,
        ),
        (
            f"固定开环步态 ({fx_info['mean_vx_cm_s']:.2f}, CoT {fx_info['mean_cot']:.2f})",
            HEX_GRAY, fx_info['per_terrain'], False,
        ),
    ]

    for idx_s, (lbl, col, pmap, is_focal) in enumerate(strat_specs):
        vals = [float(pmap[k]['vx_cm_s']) for k in TERRAIN_ORDER]
        off = (idx_s - 1.5) * w
        bars = ax1.bar(
            x + off, vals, width=w * 0.90, color=col, label=lbl,
            linewidth=0.0, zorder=3,
        )
        for ti, rect in enumerate(bars):
            hv = rect.get_height()
            if is_focal:
                ax1.text(
                    rect.get_x() + 0.5 * rect.get_width(),
                    hv + 0.65,
                    f'{hv:.1f}',
                    ha='center', va='bottom',
                    fontsize=10.5,
                    fontweight='bold',
                    color=HEX_NAVY,
                    zorder=5,
                )

    gravel_rg_x = 2 + (2 - 1.5) * w
    gravel_rg_y = float(rg_info['per_terrain']['gravel']['vx_cm_s'])
    gravel_rg_cot = float(rg_info['per_terrain']['gravel']['cot'])
    ax1.annotate(
        f'砾石失配骤降至 {gravel_rg_y:.2f} cm/s\n(CoT {gravel_rg_cot:.2f})',
        xy=(gravel_rg_x, gravel_rg_y + 0.35),
        xytext=(1.92, 30.8),
        ha='center', va='bottom',
        fontsize=9.3, fontweight='bold', color=HEX_CRIMSON, linespacing=1.14,
        bbox=dict(boxstyle='round,pad=0.18', fc='#FFF7F7', ec=HEX_CRIMSON, lw=1.15),
        arrowprops=dict(arrowstyle='->', color=HEX_CRIMSON, lw=1.5, shrinkA=2, shrinkB=1),
        zorder=6,
    )

    ax1.set_title(
        '(a) 四类控制策略跨地形推进速度消融',
        loc='left', fontsize=12.0, fontweight='bold', color=HEX_NAVY, pad=6,
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([TERRAIN_ZH[k] for k in TERRAIN_ORDER], fontsize=10.6, fontweight='bold', color=HEX_SLATE)
    ax1.set_ylabel('推进速度 (cm/s)', fontsize=11.0, fontweight='bold', color=HEX_NAVY)
    ax1.set_ylim(0.0, 55.0)
    ax1.set_yticks([0, 10, 20, 30])
    ax1.tick_params(axis='y', labelsize=10.5)
    ax1.grid(True, axis='y', linestyle=':', alpha=0.48, zorder=1)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.legend(
        loc='upper left', bbox_to_anchor=(0.0, 1.01),
        ncol=2, fontsize=7.85, frameon=True, facecolor='#FFFFFF',
        edgecolor='#DCE5EE', framealpha=0.96, handlelength=0.90, handletextpad=0.26,
        columnspacing=0.40, labelspacing=0.24, borderpad=0.22,
    )

    # ---------------- Right Subplot (b): Vision-Free Online Rolling Resistance Estimation ----------------
    ax2 = fig.add_subplot(gs[0, 1])
    trans = [float(tr['t_s']) for tr in summary['transition_times_s']]
    bounds = [0.0] + trans + [float(t_arr[-1])]
    band_labels = ['干燥\n沙地', '湿润黏土', '离散砾石', '弹性\n草地']
    for zi in range(4):
        t0, t1 = bounds[zi], bounds[zi + 1]
        zkey = TERRAIN_ORDER[zi]
        ax2.axvspan(t0, t1, color=TERRAIN_BG[zkey], alpha=0.86, zorder=0)
        ax2.text(
            0.5 * (t0 + t1), 0.422, band_labels[zi],
            ha='center', va='top', fontsize=10.2, fontweight='bold', color=HEX_SLATE,
            linespacing=1.08, zorder=4,
        )
    for tb in trans:
        ax2.axvline(tb, color='#475569', linestyle='--', linewidth=1.05, alpha=0.75, zorder=2)

    ax2.plot(t_arr, drag_true, color=HEX_NAVY, lw=2.25, ls='--', label='真实滚阻系数', zorder=3)
    ax2.plot(t_arr, drag_pred, color=HEX_CRIMSON, lw=2.35, ls='-', label='纯本体在线估计', zorder=4)

    # Non-overlapping badges in upper-right whitespace (t > 19.5s, above 0.155 Gravel plateau)
    ax2.text(
        0.985, 0.78,
        f'滚阻估计 MAE = {mae_drag:.4f}',
        transform=ax2.transAxes, ha='right', va='top',
        fontsize=10.0, fontweight='bold', color=HEX_CRIMSON,
        bbox=dict(boxstyle='round,pad=0.20', fc='#FFFFFF', ec=HEX_CRIMSON, lw=1.15),
        zorder=6,
    )
    ax2.text(
        0.985, 0.60,
        f'滑移率误差 {mae_slip:.1f}%\n四类地形隐空间自然聚类',
        transform=ax2.transAxes, ha='right', va='top',
        fontsize=9.6, fontweight='bold', color=HEX_NAVY, linespacing=1.16,
        bbox=dict(boxstyle='round,pad=0.20', fc='#F0F9FB', ec=HEX_TEAL, lw=1.15),
        zorder=6,
    )

    ax2.set_title(
        '(b) 无视觉纯本体在线滚动阻力估计',
        loc='left', fontsize=12.0, fontweight='bold', color=HEX_NAVY, pad=6,
    )
    ax2.set_xlim(0.0, float(t_arr[-1]))
    ax2.set_ylim(0.0, 0.445)
    ax2.set_xticks([0, 8, 16, 24, 32])
    ax2.set_yticks([0.0, 0.1, 0.2, 0.3])
    ax2.set_xlabel('连续穿越时间 (s)', fontsize=11.0, fontweight='bold', color=HEX_SLATE, labelpad=3)
    ax2.set_ylabel('等效滚动阻力系数', fontsize=11.0, fontweight='bold', color=HEX_NAVY)
    ax2.tick_params(axis='both', labelsize=10.5)
    ax2.grid(True, linestyle=':', alpha=0.45, zorder=1)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.legend(
        loc='lower left', bbox_to_anchor=(0.01, 0.02),
        ncol=2, fontsize=9.5, frameon=True, facecolor='#FFFFFF',
        edgecolor='#DCE5EE', framealpha=0.96, handlelength=1.25, handletextpad=0.32,
        columnspacing=0.60, borderpad=0.22,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def build_s6_framework(out_path: Path) -> Path:
    """Build monochrome Navy + Neutral Gray schematic `s6_framework.png` (12.2 x 2.0 in, 300 DPI)."""
    _configure_cjk_matplotlib()
    fig = plt.figure(figsize=(12.2, 2.0), dpi=300, facecolor='#FFFFFF')
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 12.2)
    ax.set_ylim(0.0, 2.0)
    ax.set_aspect('equal')
    ax.axis('off')

    # Outer clean neutral frame
    _draw_rounded_box(
        ax, 0.03, 0.03, 12.14, 1.94,
        fc='#FFFFFF', ec='#CBD5E1', lw=1.1, rad=0.10, zorder=1,
    )

    # Top Contrast Strip: Explicit title + progression from Slide 5 -> Slide 6
    _draw_rounded_box(
        ax, 0.16, 1.48, 2.74, 0.38,
        fc=HEX_NAVY, ec=HEX_NAVY, lw=1.4, rad=0.08, zorder=2,
    )
    ax.text(
        1.53, 1.67, '在线更新动力学模型架构',
        ha='center', va='center', fontsize=11.8, fontweight='bold', color='#FFFFFF', zorder=5,
    )

    _draw_rounded_box(
        ax, 3.00, 1.48, 9.04, 0.38,
        fc='#F5F7FA', ec='#CBD5E1', lw=1.15, rad=0.08, zorder=2,
    )
    ax.text(
        7.52, 1.67,
        '较第 5 页“在线适应”递进：面向分布外物理参数突变，短时窗在线辨识并显式更新动力学模型',
        ha='center', va='center', fontsize=10.9, fontweight='bold', color='#334155', zorder=5,
    )

    # Main 5-Stage Pipeline: Structured-Parameter Online Dynamics Model Update
    stages = [
        (
            0.16, 2.12, '#FFFFFF', '#64748B', 1.75,
            '分布外失配触发', HEX_NAVY, 11.8,
            '预测残差超限 · 软化/失摩/重载', '#334155', 9.2,
        ),
        (
            2.50, 2.08, '#FFFFFF', HEX_NAVY, 1.85,
            '短时窗本体采样', HEX_NAVY, 11.8,
            '0.48 s 位姿·滑移·驱动观测', '#334155', 9.4,
        ),
        (
            4.80, 2.24, '#EDF2F8', HEX_NAVY, 2.0,
            '并行多打靶在线辨识', HEX_NAVY, 11.6,
            '全局初筛 + 高斯-牛顿反演 4 参数', '#334155', 9.1,
        ),
        (
            7.26, 2.38, '#EDF2F8', HEX_NAVY, 2.0,
            '动力学参数显式更新', HEX_NAVY, 11.6,
            '写回摩擦·滚阻·刚度·作动 · 1.0 s 预测', '#334155', 9.0,
        ),
        (
            9.86, 2.18, HEX_NAVY, HEX_NAVY, 1.85,
            '模型前瞻闭环重优化', '#FFFFFF', 11.6,
            '基于新模型重调协同控制与恢复', '#DCE6F2', 9.3,
        ),
    ]

    for idx, (bx, bw, bfc, bec, blw, title, tcol, tfs, sub, scol, sfs) in enumerate(stages):
        _draw_rounded_box(
            ax, bx, 0.50, bw, 0.82,
            fc=bfc, ec=bec, lw=blw, rad=0.09, zorder=3,
        )
        ax.text(
            bx + 0.5 * bw, 1.01, title,
            ha='center', va='center', fontsize=tfs, fontweight='bold', color=tcol, zorder=5,
        )
        ax.text(
            bx + 0.5 * bw, 0.71, sub,
            ha='center', va='center', fontsize=sfs, fontweight='bold', color=scol, zorder=5,
        )
        if idx < len(stages) - 1:
            nx = stages[idx + 1][0]
            _draw_arrow(ax, bx + bw + 0.02, 0.91, nx - 0.02, 0.91, color=HEX_NAVY, lw=2.3, mut=14.5)

    # Bottom closed-loop return line from Stage 5 -> Stage 2
    x_ret_start = 9.86 + 0.5 * 2.18
    x_ret_end = 2.50 + 0.5 * 2.08
    y_ret = 0.21
    ax.plot(
        [x_ret_start, x_ret_start, x_ret_end],
        [0.50, y_ret, y_ret],
        color='#475569', linewidth=1.9, solid_capstyle='round', zorder=3,
    )
    _draw_arrow(ax, x_ret_end, y_ret, x_ret_end, 0.49, color='#475569', lw=1.9, mut=13.0)
    ax.text(
        0.5 * (x_ret_start + x_ret_end), y_ret,
        '持续监测模型预测残差 · 参数辨识—模型更新—控制重优化闭环迭代',
        ha='center', va='center', fontsize=10.3, fontweight='bold', color=HEX_NAVY,
        bbox=dict(boxstyle='round,pad=0.18', fc='#FFFFFF', ec='#94A3B8', lw=1.05),
        zorder=6,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


# ======================================================================================
# Phase B: Final 6-Slide Conference PPTX Assembly + PowerPoint 16.0 COM PNG Preview
# ======================================================================================

def _hex_to_rgb(hex_str: str) -> RGBColor:
    s = hex_str.lstrip('#')
    return RGBColor(int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def _set_run_font_cn(run: Any, size_pt: float, bold: bool, rgb: RGBColor) -> None:
    run.font.name = FONT_CN
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.color.rgb = rgb
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn('a:ea'))
    if ea is None:
        ea = parse_xml(
            f'<a:ea xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" typeface="{FONT_CN}"/>'
        )
        latin = rPr.find(qn('a:latin'))
        if latin is not None:
            latin.addnext(ea)
        else:
            rPr.append(ea)
    else:
        ea.set('typeface', FONT_CN)


def _add_editable_box(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc_hex: str,
    ec_hex: str,
    lw_pt: float = 1.25,
    rad: float = 0.10,
    title: str = '',
    title_rgb: str = '#002060',
    title_pt: float = 11.0,
    subtitle: str | None = None,
    sub_rgb: str = '#334155',
    sub_pt: float = 9.0,
) -> Any:
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.shadow.inherit = False
    try:
        sh.adjustments[0] = rad
    except Exception:
        pass
    sh.fill.solid()
    sh.fill.fore_color.rgb = _hex_to_rgb(fc_hex)
    sh.line.color.rgb = _hex_to_rgb(ec_hex)
    sh.line.width = Pt(lw_pt)

    if title:
        tf = sh.text_frame
        tf.clear()
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = Inches(0.04)
        tf.margin_right = Inches(0.04)
        tf.margin_top = Inches(0.02)
        tf.margin_bottom = Inches(0.02)

        p0 = tf.paragraphs[0]
        p0.alignment = PP_ALIGN.CENTER
        r0 = p0.add_run()
        r0.text = title
        _set_run_font_cn(r0, title_pt, True, _hex_to_rgb(title_rgb))

        if subtitle:
            p1 = tf.add_paragraph()
            p1.alignment = PP_ALIGN.CENTER
            p1.space_before = Pt(2.5)
            r1 = p1.add_run()
            r1.text = subtitle
            _set_run_font_cn(r1, sub_pt, True, _hex_to_rgb(sub_rgb))
    return sh


def _add_editable_connector(
    slide: Any,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    color_hex: str,
    lw_pt: float = 1.5,
    dashed: bool = False,
    arrow_end: bool = False,
) -> Any:
    conn = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT, Inches(x0), Inches(y0), Inches(x1), Inches(y1)
    )
    conn.shadow.inherit = False
    conn.line.color.rgb = _hex_to_rgb(color_hex)
    conn.line.width = Pt(lw_pt)
    ln = conn.line._get_or_add_ln()
    for tag in ('a:prstDash', 'a:tailEnd'):
        old = ln.find(qn(tag))
        if old is not None:
            ln.remove(old)
    if dashed:
        ln.append(
            parse_xml('<a:prstDash xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" val="dash"/>')
        )
    if arrow_end:
        ln.append(
            parse_xml(
                '<a:tailEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                'type="triangle" w="med" len="med"/>'
            )
        )
    return conn


def _draw_native_s5_framework(slide: Any) -> None:
    """Draw Slide 5 top framework directly as native editable PPTX rounded shapes & connectors."""
    _add_editable_box(
        slide, 0.37, 1.46, 12.59, 1.74,
        fc_hex='#FFFFFF', ec_hex='#CBD5E1', lw_pt=1.0, rad=0.04,
    )

    # Upper offline track (y=1.52, h=0.34)
    _add_editable_box(
        slide, 0.49, 1.52, 2.34, 0.34,
        fc_hex='#F5F7FA', ec_hex='#94A3B8', lw_pt=1.15, rad=0.14,
        title='离线耦合动力学特权学习', title_rgb='#002060', title_pt=11.0,
    )
    _add_editable_box(
        slide, 2.97, 1.52, 4.54, 0.34,
        fc_hex='#FFFFFF', ec_hex='#94A3B8', lw_pt=1.15, rad=0.14,
        title='多地形可变形接触仿真（提供地形阻力与滑移率真值）', title_rgb='#334155', title_pt=10.5,
    )
    _add_editable_connector(
        slide, 7.53, 1.69, 7.81, 1.69,
        color_hex='#475569', lw_pt=1.5, arrow_end=True,
    )
    _add_editable_box(
        slide, 7.83, 1.52, 5.01, 0.34,
        fc_hex='#FFFFFF', ec_hex='#94A3B8', lw_pt=1.15, rad=0.14,
        title='联合训练：本体地形状态估计器 + 左右对称协同控制策略', title_rgb='#002060', title_pt=10.5,
    )

    # Dashed downward connectors (drawn BEFORE white pills so pills sit cleanly on top)
    _add_editable_connector(slide, 8.35, 1.86, 8.35, 1.995, color_hex='#475569', lw_pt=1.25, dashed=True)
    _add_editable_connector(slide, 8.35, 1.995, 6.68, 1.995, color_hex='#475569', lw_pt=1.25, dashed=True)
    _add_editable_connector(
        slide, 6.68, 1.995, 6.68, 2.12, color_hex='#475569', lw_pt=1.25, dashed=True, arrow_end=True,
    )
    _add_editable_connector(
        slide, 9.28, 1.86, 9.28, 2.12, color_hex='#475569', lw_pt=1.25, dashed=True, arrow_end=True,
    )

    # White coupling pills on top of dashed connectors
    _add_editable_box(
        slide, 6.92, 1.895, 1.22, 0.20,
        fc_hex='#FFFFFF', ec_hex='#CBD5E1', lw_pt=0.85, rad=0.22,
        title='特权监督蒸馏', title_rgb='#334155', title_pt=8.5,
    )
    _add_editable_box(
        slide, 9.36, 1.895, 1.22, 0.20,
        fc_hex='#FFFFFF', ec_hex='#CBD5E1', lw_pt=0.85, rad=0.22,
        title='策略参数部署', title_rgb='#334155', title_pt=8.5,
    )

    # Main online row (y=2.13, h=0.65, yc=2.455)
    _add_editable_box(
        slide, 0.49, 2.13, 2.34, 0.65,
        fc_hex='#002060', ec_hex='#002060', lw_pt=1.5, rad=0.10,
        title='在线适应控制架构', title_rgb='#FFFFFF', title_pt=11.5,
        subtitle='无视觉纯本体闭环控制', sub_rgb='#DCE6F2', sub_pt=9.6,
    )
    _add_editable_box(
        slide, 2.97, 2.13, 2.30, 0.65,
        fc_hex='#FFFFFF', ec_hex='#002060', lw_pt=1.5, rad=0.10,
        title='17 自由度本体历史观测窗', title_rgb='#002060', title_pt=10.8,
        subtitle='绳驱位姿 · 偏航角 · 头部 IMU', sub_rgb='#334155', sub_pt=9.0,
    )
    _add_editable_box(
        slide, 5.51, 2.13, 2.34, 0.65,
        fc_hex='#EDF2F8', ec_hex='#002060', lw_pt=1.75, rad=0.10,
        title='在线地形力学参数估计', title_rgb='#002060', title_pt=11.0,
        subtitle='输出地形隐特征与阻力/滑移估计', sub_rgb='#334155', sub_pt=8.8,
    )
    _add_editable_box(
        slide, 8.09, 2.13, 2.38, 0.65,
        fc_hex='#FFFFFF', ec_hex='#002060', lw_pt=1.5, rad=0.10,
        title='双侧对称时空协同策略', title_rgb='#002060', title_pt=11.0,
        subtitle='12 路轴向收缩 + 5 路蛇形偏航', sub_rgb='#334155', sub_pt=9.0,
    )
    _add_editable_box(
        slide, 10.71, 2.13, 2.13, 0.65,
        fc_hex='#002060', ec_hex='#002060', lw_pt=1.5, rad=0.10,
        title='多地形刚柔耦合交互', title_rgb='#FFFFFF', title_pt=11.0,
        subtitle='沙地 · 黏土 · 砾石 · 草地', sub_rgb='#DCE6F2', sub_pt=9.4,
    )

    for ax0, ax1 in ((5.29, 5.49), (7.87, 8.07), (10.49, 10.69)):
        _add_editable_connector(
            slide, ax0, 2.455, ax1, 2.455, color_hex='#002060', lw_pt=1.75, arrow_end=True,
        )

    # Bottom closed-loop return connectors FIRST, then white pill ON TOP
    _add_editable_connector(slide, 11.775, 2.78, 11.775, 3.01, color_hex='#475569', lw_pt=1.5)
    _add_editable_connector(slide, 11.775, 3.01, 4.12, 3.01, color_hex='#475569', lw_pt=1.5)
    _add_editable_connector(slide, 4.12, 3.01, 4.12, 2.79, color_hex='#475569', lw_pt=1.5, arrow_end=True)

    _add_editable_box(
        slide, 4.52, 2.89, 6.85, 0.24,
        fc_hex='#FFFFFF', ec_hex='#94A3B8', lw_pt=1.0, rad=0.22,
        title='纯本体感知实时闭环反馈（无需外部视觉与先验地形标签 · 在线自适应步态调频调幅）',
        title_rgb='#002060', title_pt=9.5,
    )


def _draw_native_s6_framework(slide: Any) -> None:
    """Draw Slide 6 top framework directly as native editable PPTX rounded shapes & connectors."""
    _add_editable_box(
        slide, 0.37, 1.48, 12.59, 1.76,
        fc_hex='#FFFFFF', ec_hex='#CBD5E1', lw_pt=1.0, rad=0.04,
    )

    # Top strip (y=1.54, h=0.32)
    _add_editable_box(
        slide, 0.49, 1.54, 2.76, 0.32,
        fc_hex='#002060', ec_hex='#002060', lw_pt=1.25, rad=0.14,
        title='在线更新动力学模型架构', title_rgb='#FFFFFF', title_pt=11.5,
    )
    _add_editable_box(
        slide, 3.35, 1.54, 9.49, 0.32,
        fc_hex='#F5F7FA', ec_hex='#CBD5E1', lw_pt=1.0, rad=0.14,
        title='较第 5 页“在线适应”递进：面向分布外物理参数突变，短时窗在线辨识并显式更新动力学模型',
        title_rgb='#334155', title_pt=10.6,
    )

    # Main 5-stage row (y=1.97, h=0.80, yc=2.37)
    _add_editable_box(
        slide, 0.49, 1.97, 2.14, 0.80,
        fc_hex='#FFFFFF', ec_hex='#64748B', lw_pt=1.5, rad=0.10,
        title='分布外失配触发', title_rgb='#002060', title_pt=11.2,
        subtitle='预测残差超限 · 软化/失摩/重载', sub_rgb='#334155', sub_pt=9.0,
    )
    _add_editable_box(
        slide, 2.87, 1.97, 2.14, 0.80,
        fc_hex='#FFFFFF', ec_hex='#002060', lw_pt=1.5, rad=0.10,
        title='短时窗本体采样', title_rgb='#002060', title_pt=11.2,
        subtitle='0.48 s 位姿·滑移·驱动观测', sub_rgb='#334155', sub_pt=9.0,
    )
    _add_editable_box(
        slide, 5.25, 1.97, 2.34, 0.80,
        fc_hex='#EDF2F8', ec_hex='#002060', lw_pt=1.75, rad=0.10,
        title='并行多打靶在线辨识', title_rgb='#002060', title_pt=11.2,
        subtitle='全局初筛 + 高斯-牛顿反演 4 参数', sub_rgb='#334155', sub_pt=9.0,
    )
    _add_editable_box(
        slide, 7.83, 1.97, 2.50, 0.80,
        fc_hex='#EDF2F8', ec_hex='#002060', lw_pt=1.75, rad=0.10,
        title='动力学参数显式更新', title_rgb='#002060', title_pt=11.2,
        subtitle='写回摩擦·滚阻·刚度·作动 · 1.0 s 预测', sub_rgb='#334155', sub_pt=8.8,
    )
    _add_editable_box(
        slide, 10.57, 1.97, 2.27, 0.80,
        fc_hex='#002060', ec_hex='#002060', lw_pt=1.5, rad=0.10,
        title='模型前瞻闭环重优化', title_rgb='#FFFFFF', title_pt=11.2,
        subtitle='基于新模型重调协同控制与恢复', sub_rgb='#DCE6F2', sub_pt=9.0,
    )

    for ax0, ax1 in ((2.65, 2.85), (5.03, 5.23), (7.61, 7.81), (10.35, 10.55)):
        _add_editable_connector(
            slide, ax0, 2.37, ax1, 2.37, color_hex='#002060', lw_pt=1.75, arrow_end=True,
        )

    # Bottom closed-loop return connectors FIRST, then white pill ON TOP
    _add_editable_connector(slide, 11.705, 2.77, 11.705, 3.04, color_hex='#475569', lw_pt=1.5)
    _add_editable_connector(slide, 11.705, 3.04, 3.94, 3.04, color_hex='#475569', lw_pt=1.5)
    _add_editable_connector(slide, 3.94, 3.04, 3.94, 2.78, color_hex='#475569', lw_pt=1.5, arrow_end=True)

    _add_editable_box(
        slide, 4.65, 2.91, 6.35, 0.26,
        fc_hex='#FFFFFF', ec_hex='#94A3B8', lw_pt=1.0, rad=0.22,
        title='持续监测模型预测残差 · 参数辨识—模型更新—控制重优化闭环迭代',
        title_rgb='#002060', title_pt=9.6,
    )


def _neutralize_stray_shape(sh: Any) -> None:
    """Clear text & visuals while preserving spid so slide <p:timing> animations remain valid."""
    if sh.has_text_frame:
        sh.text_frame.clear()
    try:
        sh.fill.background()
    except Exception:
        pass
    try:
        sh.line.fill.background()
    except Exception:
        pass


def _update_subtitle_textbox(ref_slide: Any, slide: Any, subtitle_text: str) -> None:
    """Update TextBox 43 text while preserving exact mentor template position & font styling."""
    ref_font_name = FONT_CN
    ref_font_size = Pt(22)
    ref_font_bold = True
    ref_font_rgb: RGBColor | None = None
    for rsh in ref_slide.shapes:
        if rsh.name == 'TextBox 43' and rsh.has_text_frame and rsh.text_frame.paragraphs:
            rp = rsh.text_frame.paragraphs[0]
            if rp.runs:
                rr = rp.runs[0]
                if rr.font.name:
                    ref_font_name = rr.font.name
                if rr.font.size:
                    ref_font_size = rr.font.size
                if rr.font.bold is not None:
                    ref_font_bold = rr.font.bold
                try:
                    if rr.font.color and rr.font.color.rgb:
                        ref_font_rgb = rr.font.color.rgb
                except Exception:
                    pass
            break

    target = None
    for sh in slide.shapes:
        if not sh.has_text_frame:
            continue
        txt = sh.text_frame.text.strip()
        if sh.name == 'TextBox 43' or (
            0.80 < sh.top.inches < 1.55 and ('庞' in txt or '仿真' in txt or '适应' in txt or '更新' in txt)
        ):
            target = sh
            break
    if target is None:
        target = slide.shapes.add_textbox(Inches(0.37), Inches(1.00), Inches(12.20), Inches(0.54))
    else:
        target.left = Inches(0.37)
        target.top = Inches(1.00)
        target.width = Inches(12.20)
        target.height = Inches(0.54)

    tf = target.text_frame
    tf.clear()
    tf.word_wrap = False
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = subtitle_text
    run.font.name = ref_font_name
    run.font.size = ref_font_size
    run.font.bold = ref_font_bold
    run.font.color.rgb = ref_font_rgb if ref_font_rgb is not None else C_NAVY


def _add_fitted_picture(
    slide: Any,
    img_path: Path,
    box_x: float,
    box_y: float,
    box_w: float,
    box_h: float,
) -> None:
    with Image.open(img_path) as im:
        pw, ph = im.size
    img_ratio = pw / max(ph, 1)
    box_ratio = box_w / max(box_h, 1e-6)
    if img_ratio > box_ratio:
        disp_w = box_w
        disp_h = box_w / img_ratio
    else:
        disp_h = box_h
        disp_w = box_h * img_ratio
    ix = box_x + 0.5 * (box_w - disp_w)
    iy = box_y + 0.5 * (box_h - disp_h)
    slide.shapes.add_picture(str(img_path), Inches(ix), Inches(iy), width=Inches(disp_w), height=Inches(disp_h))


def _add_fitted_movie(
    slide: Any,
    video_path: Path,
    poster_path: Path,
    box_x: float,
    box_y: float,
    box_w: float,
    box_h: float,
) -> None:
    with Image.open(poster_path) as pim:
        pw, ph = pim.size
    v_ratio = pw / max(ph, 1)
    box_ratio = box_w / max(box_h, 1e-6)
    if v_ratio > box_ratio:
        mw = box_w
        mh = box_w / v_ratio
    else:
        mh = box_h
        mw = box_h * v_ratio
    mx = box_x + 0.5 * (box_w - mw)
    my = box_y + 0.5 * (box_h - mh)
    slide.shapes.add_movie(
        str(video_path),
        Inches(mx),
        Inches(my),
        width=Inches(mw),
        height=Inches(mh),
        poster_frame_image=str(poster_path),
        mime_type='video/mp4',
    )


def _add_editable_subcard(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    header_text: str,
    header_h: float = 0.28,
    header_pt: float = 10.5,
) -> tuple[float, float, float, float]:
    """Add native editable white sub-card with `#EDF2F8` header strip; returns inner media box."""
    outer = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    outer.shadow.inherit = False
    outer.fill.solid()
    outer.fill.fore_color.rgb = C_WHITE
    outer.line.color.rgb = _hex_to_rgb('#CBD5E1')
    outer.line.width = Pt(1.0)

    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(header_h))
    hdr.shadow.inherit = False
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = _hex_to_rgb('#EDF2F8')
    hdr.line.color.rgb = C_NAVY
    hdr.line.width = Pt(1.1)
    tf = hdr.text_frame
    tf.clear()
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = header_text
    _set_run_font_cn(run, header_pt, True, C_NAVY)

    return (x + 0.02, y + header_h + 0.02, w - 0.04, h - header_h - 0.04)


def _add_editable_textbox(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    pt: float,
    bold: bool = True,
    color_hex: str = '#002060',
    align: Any = PP_ALIGN.LEFT,
) -> Any:
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tb.shadow.inherit = False
    tf = tb.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    _set_run_font_cn(r, pt, bold, _hex_to_rgb(color_hex))
    return tb


def build_s5_split_charts(out_dir: Path) -> dict[str, Path]:
    """Generate two borderless, title-free 300-DPI plots for Slide 5 bottom-right editable cards."""
    _configure_cjk_matplotlib()
    summary = json.loads((RL_MULTI_DIR / 'v2_rl_adaptation_summary.json').read_text(encoding='utf-8'))
    t_arr, _tid_arr, drag_true, drag_pred = _load_verified_drag_tracking()

    rl_info = summary['rl_pure_4terrain']
    nr_info = summary['nonrl_adaptive_pure_4terrain']
    rg_info = summary['rigid_rl_pure_4terrain']
    fx_info = summary['fixed_pure_4terrain']
    rl_dist = float(summary['rl_traversal_dist_m'])

    # 1. Pure bar chart (no baked title, no baked callout pill)
    p_a = out_dir / 's5_chart_a_ablation.png'
    fig_a = plt.figure(figsize=(4.32, 2.60), dpi=300, facecolor='#FFFFFF')
    ax1 = fig_a.add_axes([0.135, 0.160, 0.845, 0.805], facecolor='#FFFFFF')
    x = np.arange(len(TERRAIN_ORDER))
    w = 0.195
    ax1.axvspan(2 - 0.44, 2 + 0.44, color='#FDF1F0', alpha=0.95, zorder=0)

    strat_specs = [
        (f"地形耦合自适应 ({rl_info['mean_vx_cm_s']:.2f}, CoT {rl_info['mean_cot']:.2f}, {rl_dist:.2f} m)", HEX_NAVY, rl_info['per_terrain'], True),
        (f"启发式规则自适应 ({nr_info['mean_vx_cm_s']:.2f}, CoT {nr_info['mean_cot']:.2f})", HEX_TEAL, nr_info['per_terrain'], False),
        (f"刚性地面基线 ({rg_info['rigid_floor_vx_cm_s']:.2f}→{rg_info['per_terrain']['gravel']['vx_cm_s']:.2f})", HEX_AMBER, rg_info['per_terrain'], False),
        (f"固定开环步态 ({fx_info['mean_vx_cm_s']:.2f}, CoT {fx_info['mean_cot']:.2f})", HEX_GRAY, fx_info['per_terrain'], False),
    ]
    for idx_s, (lbl, col, pmap, is_focal) in enumerate(strat_specs):
        vals = [float(pmap[k]['vx_cm_s']) for k in TERRAIN_ORDER]
        bars = ax1.bar(x + (idx_s - 1.5) * w, vals, width=w * 0.90, color=col, label=lbl, linewidth=0.0, zorder=3)
        if is_focal:
            for rect in bars:
                hv = rect.get_height()
                ax1.text(
                    rect.get_x() + 0.5 * rect.get_width(), hv + 0.65,
                    f'{hv:.1f}', ha='center', va='bottom', fontsize=9.8, fontweight='bold', color=HEX_NAVY, zorder=5,
                )

    gravel_rg_x = 2 + (2 - 1.5) * w
    gravel_rg_y = float(rg_info['per_terrain']['gravel']['vx_cm_s'])
    ax1.annotate(
        '', xy=(gravel_rg_x, gravel_rg_y + 0.4), xytext=(gravel_rg_x, 33.0),
        arrowprops=dict(arrowstyle='->', color=HEX_CRIMSON, lw=1.6, shrinkA=0, shrinkB=1), zorder=6,
    )
    ax1.set_xlim(-0.55, 3.55)
    ax1.set_ylim(0.0, 58.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels([TERRAIN_ZH[k] for k in TERRAIN_ORDER], fontsize=10.0, fontweight='bold', color=HEX_SLATE)
    ax1.set_ylabel('推进速度 (cm/s)', fontsize=10.2, fontweight='bold', color=HEX_NAVY)
    ax1.set_yticks([0, 10, 20, 30])
    ax1.tick_params(axis='y', labelsize=9.8)
    ax1.grid(True, axis='y', linestyle=':', alpha=0.48, zorder=1)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.legend(
        loc='upper left', bbox_to_anchor=(-0.01, 1.015), ncol=2, fontsize=6.4, frameon=True,
        facecolor='#FFFFFF', edgecolor='#DCE5EE', framealpha=0.96, handlelength=0.78,
        handletextpad=0.22, columnspacing=0.32, labelspacing=0.20, borderpad=0.20,
    )
    fig_a.savefig(p_a, dpi=300)
    plt.close(fig_a)

    # 2. Pure rolling-drag curve (no baked title, no baked MAE/slip badges)
    p_b = out_dir / 's5_chart_b_drag.png'
    fig_b = plt.figure(figsize=(3.98, 2.60), dpi=300, facecolor='#FFFFFF')
    ax2 = fig_b.add_axes([0.165, 0.195, 0.810, 0.775], facecolor='#FFFFFF')
    trans = [float(tr['t_s']) for tr in summary['transition_times_s']]
    bounds = [0.0] + trans + [float(t_arr[-1])]
    band_labels = ['干燥\n沙地', '湿润黏土', '离散砾石', '弹性\n草地']
    for zi in range(4):
        t0, t1 = bounds[zi], bounds[zi + 1]
        ax2.axvspan(t0, t1, color=TERRAIN_BG[TERRAIN_ORDER[zi]], alpha=0.86, zorder=0)
        ax2.text(
            0.5 * (t0 + t1), 0.448, band_labels[zi], ha='center', va='top',
            fontsize=8.6, fontweight='bold', color=HEX_SLATE, linespacing=1.08, zorder=4,
        )
    for tb in trans:
        ax2.axvline(tb, color='#475569', linestyle='--', linewidth=1.05, alpha=0.75, zorder=2)

    ax2.plot(t_arr, drag_true, color=HEX_NAVY, lw=2.25, ls='--', label='真实滚阻系数', zorder=3)
    ax2.plot(t_arr, drag_pred, color=HEX_CRIMSON, lw=2.35, ls='-', label='纯本体在线估计', zorder=4)
    ax2.set_xlim(0.0, float(t_arr[-1]))
    ax2.set_ylim(0.0, 0.460)
    ax2.set_xticks([0, 8, 16, 24, 32])
    ax2.set_yticks([0.0, 0.1, 0.2, 0.3])
    ax2.set_xlabel('连续穿越时间 (s)', fontsize=9.8, fontweight='bold', color=HEX_SLATE, labelpad=2)
    ax2.set_ylabel('等效滚动阻力系数', fontsize=10.2, fontweight='bold', color=HEX_NAVY)
    ax2.tick_params(axis='both', labelsize=9.2)
    ax2.grid(True, linestyle=':', alpha=0.45, zorder=1)
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    ax2.legend(
        loc='lower left', bbox_to_anchor=(0.01, 0.02), ncol=2, fontsize=9.4, frameon=True,
        facecolor='#FFFFFF', edgecolor='#DCE5EE', framealpha=0.96, handlelength=1.25,
        handletextpad=0.32, columnspacing=0.60, borderpad=0.22,
    )
    fig_b.savefig(p_b, dpi=300)
    plt.close(fig_b)
    return {'a': p_a, 'b': p_b}


def _crop_clean_pbr_posture(src_png: Path, dst_png: Path) -> Path:
    arr = np.asarray(Image.open(src_png).convert('RGB'))
    bg = np.median(arr[:20, :20], axis=(0, 1))
    diff = np.linalg.norm(arr.astype(np.float32) - bg[None, None, :], axis=-1)
    ys, xs = np.nonzero(diff > 18.0)
    h, w, _ = arr.shape
    if len(xs) >= 50:
        x0 = max(0, int(xs.min() - 0.04 * w))
        x1 = min(w, int(xs.max() + 0.04 * w))
        y0 = max(0, int(ys.min() - 0.08 * h))
        y1 = min(h, int(ys.max() + 0.08 * h))
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        bw, bh = x1 - x0, y1 - y0
        target_asp = 2.35
        if bw / max(bh, 1) < target_asp:
            bw = bh * target_asp
        else:
            bh = bw / target_asp
        nx0, nx1 = max(0, int(round(cx - 0.5 * bw))), min(w, int(round(cx + 0.5 * bw)))
        ny0, ny1 = max(0, int(round(cy - 0.5 * bh))), min(h, int(round(cy + 0.5 * bh)))
        arr = arr[ny0:ny1, nx0:nx1]
    Image.fromarray(arr, mode='RGB').save(dst_png)
    return dst_png


def build_s6_split_charts(out_dir: Path, p6_data: dict[str, Any]) -> dict[str, Path]:
    """Generate borderless, card-free 300-DPI plots & posture crops for Slide 6 native cards."""
    _configure_cjk_matplotlib()
    sysid = p6_data['online_sysid']
    fc = p6_data['heldout_1s_forecast']
    cl = p6_data['closed_loop_recovery']

    # 1. Pure Card (A) bar chart
    p_a = out_dir / 's6_chart_a_params.png'
    fig_a = plt.figure(figsize=(3.96, 2.38), dpi=300, facecolor='#FFFFFF')
    ax_a = fig_a.add_axes([0.155, 0.175, 0.815, 0.775], facecolor='#FFFFFF')
    p_keys = ['wheel_rolling', 'wheel_mu', 'hc_k_scale', 'act_auth_scale']
    p_labels = ['滚阻系数\n0.24→0.36', '轮地摩擦\n0.78→0.39', '支撑刚度\n15→5.3 kN/m', '作动/负载\n0.68×/1.35×']
    true_r = [sysid['params'][k]['true_raw'] / sysid['params'][k]['nominal_raw'] for k in p_keys]
    est_r = [sysid['params'][k]['est_raw'] / sysid['params'][k]['nominal_raw'] for k in p_keys]
    errs_p = [sysid['params'][k]['rel_err_pct'] for k in p_keys]
    x_a = np.arange(4, dtype=np.float64) * 1.18
    bw = 0.32
    ax_a.axhline(1.0, color='#7F8C9A', ls='--', lw=1.25, zorder=1, label='名义基准参数 (1.00×)')
    bt = ax_a.bar(x_a - bw / 2, true_r, width=bw, color=HEX_NAVY, alpha=0.92, zorder=3, label='突变后真实参数')
    be = ax_a.bar(x_a + bw / 2, est_r, width=bw, color=HEX_TEAL, alpha=0.95, zorder=3, label=f"{sysid['window_s']:.2f} s 短时窗辨识值")
    ymax_a = max(max(true_r), max(est_r), 1.05) * 1.40
    ax_a.set_xlim(-0.56, float(x_a[-1]) + 0.56)
    ax_a.set_ylim(0.0, ymax_a)
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(p_labels, fontsize=8.0, fontweight='bold', color=HEX_SLATE, linespacing=1.18)
    ax_a.set_ylabel('相对名义参数倍率 (×)', fontsize=8.8, fontweight='bold', color=HEX_NAVY)
    ax_a.tick_params(axis='y', labelsize=8.2, colors=HEX_SLATE)
    ax_a.tick_params(axis='x', pad=3.0)
    ax_a.grid(True, axis='y', ls=':', alpha=0.45, color='#B0C0CE', zorder=0)
    ax_a.spines['top'].set_visible(False)
    ax_a.spines['right'].set_visible(False)
    ax_a.legend(loc='upper right', fontsize=7.6, frameon=True, facecolor='#FFFFFF', edgecolor=HEX_BORDER, ncol=1, borderpad=0.22, labelspacing=0.22)
    for idx, (r_t, r_e, err_p) in enumerate(zip(bt, be, errs_p)):
        top_y = max(r_t.get_height(), r_e.get_height())
        ax_a.text(
            x_a[idx], top_y + 0.038 * ymax_a, f'{err_p:.2f}%',
            ha='center', va='bottom', fontsize=7.8, fontweight='bold',
            color=HEX_CRIMSON if err_p > 1.8 else '#1E8449',
            bbox=dict(boxstyle='round,pad=0.12', facecolor='#FFFFFF', edgecolor=HEX_BORDER, lw=0.8),
        )
    fig_a.savefig(p_a, dpi=300)
    plt.close(fig_a)

    # 2. Pure Card (B) trajectory forecast curve (no velocity callout box baked!)
    p_b = out_dir / 's6_chart_b_forecast.png'
    fig_b = plt.figure(figsize=(3.90, 1.62), dpi=300, facecolor='#FFFFFF')
    ax_b = fig_b.add_axes([0.155, 0.245, 0.815, 0.710], facecolor='#FFFFFF')
    t_fc = np.insert(np.asarray(fc['t_s']), 0, 0.0)
    gt_mm = np.insert(np.asarray(fc['gt_fwd_mm']), 0, 0.0)
    nm_mm = np.insert(np.asarray(fc['nom_fwd_mm']), 0, 0.0)
    up_mm = np.insert(np.asarray(fc['upd_fwd_mm']), 0, 0.0)
    ax_b.fill_between(t_fc, gt_mm, nm_mm, color=HEX_CRIMSON, alpha=0.11, zorder=1)
    ax_b.plot(t_fc, nm_mm, color=HEX_CRIMSON, ls='--', lw=2.1, zorder=3, label=f"未更新名义模型 ({fc['nominal_pos_rmse_mm']:.2f} mm)")
    ax_b.plot(t_fc, gt_mm, color=HEX_SLATE, ls='-', lw=2.5, zorder=4, label='突变工况真实轨迹')
    ax_b.plot(t_fc, up_mm, color=HEX_TEAL, ls='-.', lw=2.2, zorder=5, label=f"在线更新模型 ({fc['updated_pos_rmse_mm']:.2f} mm)")
    ymax_b = max(float(nm_mm.max()), float(gt_mm.max())) * 1.34
    ymin_b = min(0.0, float(gt_mm.min()), float(up_mm.min())) - 4.0
    ax_b.set_xlim(0.0, float(t_fc[-1]))
    ax_b.set_ylim(ymin_b, max(ymax_b, 25.0))
    ax_b.set_xlabel('前瞻预测时间窗 (s)', fontsize=8.4, fontweight='bold', color=HEX_SLATE, labelpad=1.5)
    ax_b.set_ylabel('前向推进位移 (mm)', fontsize=8.5, fontweight='bold', color=HEX_NAVY)
    ax_b.tick_params(axis='both', labelsize=8.0, colors=HEX_SLATE)
    ax_b.grid(True, ls=':', alpha=0.45, color='#B0C0CE')
    ax_b.spines['top'].set_visible(False)
    ax_b.spines['right'].set_visible(False)
    ax_b.legend(loc='upper left', fontsize=7.4, frameon=True, facecolor='#FFFFFF', edgecolor=HEX_BORDER, borderpad=0.18, labelspacing=0.18)
    fig_b.savefig(p_b, dpi=300)
    plt.close(fig_b)

    # 3. Clean cropped posture images (no baked borders/tags)
    p_stalled = _crop_clean_pbr_posture(out_dir / '_s6_pbr_stalled.png', out_dir / 's6_posture_stalled.png')
    p_recov = _crop_clean_pbr_posture(out_dir / '_s6_pbr_recovered.png', out_dir / 's6_posture_recovered.png')

    # 4. Pure Card (C) 3-group mini bar chart (no bottom legend or cross-morphology badge!)
    p_c = out_dir / 's6_chart_c_recovery.png'
    no_m = cl['modes']['no_update']
    up_m = cl['modes']['online_updated']
    or_m = cl['modes']['oracle_upper_bound']
    metrics_c = [
        ('推进速度 (cm/s) ↑', [no_m['vx_cm_s'], up_m['vx_cm_s'], or_m['vx_cm_s']], f"+{cl['speed_recovery_gain_pct']:.0f}%", '{:.2f}'),
        ('轮地滑移率 (%) ↓', [no_m['slip_pct'], up_m['slip_pct'], or_m['slip_pct']], f"-{cl['slip_relative_drop_pct']:.0f}%", '{:.1f}%'),
        ('运输代价 CoT ↓', [no_m['cot'], up_m['cot'], or_m['cot']], f"-{cl['cot_relative_drop_pct']:.0f}%", '{:.2f}'),
    ]
    c_cols = [HEX_CRIMSON, HEX_TEAL, HEX_NAVY]
    fig_c = plt.figure(figsize=(4.04, 1.92), dpi=300, facecolor='#FFFFFF')
    for m_idx, (m_title, vals, delta_tag, fmt_s) in enumerate(metrics_c):
        ax_c = fig_c.add_axes([0.03 + m_idx * 0.33, 0.04, 0.28, 0.81], facecolor='#FFFFFF')
        xc = np.arange(3)
        bars_c = ax_c.bar(xc, vals, width=0.62, color=c_cols, alpha=0.93, zorder=3)
        ym = max(vals) * 1.44
        ax_c.set_ylim(0.0, ym)
        ax_c.set_xticks([])
        ax_c.set_yticks([])
        ax_c.set_title(m_title, fontsize=8.4, fontweight='bold', color=HEX_NAVY, pad=5)
        ax_c.grid(True, axis='y', ls=':', alpha=0.35, color='#B0C0CE', zorder=0)
        for sp_k in ('top', 'right', 'left'):
            ax_c.spines[sp_k].set_visible(False)
        ax_c.spines['bottom'].set_color(HEX_SLATE)
        ax_c.spines['bottom'].set_linewidth(1.1)
        for bi, (bar, v) in enumerate(zip(bars_c, vals)):
            ax_c.text(
                bar.get_x() + bar.get_width() / 2, v + 0.025 * ym,
                fmt_s.format(v), ha='center', va='bottom', fontsize=8.0, fontweight='bold', color=c_cols[bi],
            )
        ax_c.text(
            0.50, 0.96, delta_tag, transform=ax_c.transAxes, ha='center', va='top',
            fontsize=8.0, fontweight='bold', color='#1E8449' if m_idx > 0 else HEX_TEAL,
            bbox=dict(boxstyle='round,pad=0.14', facecolor='#F4F8FB', edgecolor=HEX_TEAL, lw=0.9),
        )
    fig_c.savefig(p_c, dpi=300)
    plt.close(fig_c)
    return {'a': p_a, 'b': p_b, 'c': p_c, 'stalled': p_stalled, 'recovered': p_recov}


def _draw_native_s5_right_cards(slide: Any, summary: dict[str, Any]) -> None:
    """Populate Slide 5 bottom-right card with 2 native editable sub-cards, callouts & pure charts."""
    gravel_rg_cot = float(summary['rigid_rl_pure_4terrain']['per_terrain']['gravel']['cot'])
    gravel_rg_vx = float(summary['rigid_rl_pure_4terrain']['per_terrain']['gravel']['vx_cm_s'])
    mae_d = float(summary['estnet_accuracy']['mae_drag_coeff'])
    mae_slip = float(summary['estnet_accuracy']['mae_slip_pct'])

    box_a = _add_editable_subcard(
        slide, 4.41, 3.64, 4.36, 2.92,
        header_text='(a) 四类控制策略跨地形推进速度消融', header_h=0.26, header_pt=9.6,
    )
    _add_fitted_picture(slide, KEYNOTE_DIR / 's5_chart_a_ablation.png', *box_a)
    _add_editable_box(
        slide, 6.44, 4.52, 1.48, 0.38,
        fc_hex='#FFF7F7', ec_hex='#A63C38', lw_pt=1.0, rad=0.14,
        title=f'砾石骤降至 {gravel_rg_vx:.2f} cm/s', title_rgb='#A63C38', title_pt=7.5,
        subtitle=f'(CoT {gravel_rg_cot:.2f})', sub_rgb='#A63C38', sub_pt=7.5,
    )

    box_b = _add_editable_subcard(
        slide, 8.85, 3.64, 4.03, 2.92,
        header_text='(b) 无视觉纯本体在线滚动阻力估计', header_h=0.26, header_pt=9.6,
    )
    _add_fitted_picture(slide, KEYNOTE_DIR / 's5_chart_b_drag.png', *box_b)
    _add_editable_box(
        slide, 11.06, 4.46, 1.74, 0.24,
        fc_hex='#FFFFFF', ec_hex='#A63C38', lw_pt=1.0, rad=0.16,
        title=f'滚阻估计 MAE = {mae_d:.4f}', title_rgb='#A63C38', title_pt=8.0,
    )
    _add_editable_box(
        slide, 10.92, 4.74, 1.88, 0.41,
        fc_hex='#F0F9FB', ec_hex='#002060', lw_pt=1.0, rad=0.14,
        title=f'滑移率误差 {mae_slip:.1f}%', title_rgb='#002060', title_pt=7.8,
        subtitle='四类地形隐空间自然聚类', sub_rgb='#002060', sub_pt=7.6,
    )


def _draw_native_s6_bottom_cards(slide: Any, p6_data: dict[str, Any]) -> None:
    """Draw Slide 6 bottom 3 cards cleanly using native PPTX shapes, badges, legends & pure charts."""
    sysid = p6_data['online_sysid']
    fc = p6_data['heldout_1s_forecast']
    cl = p6_data['closed_loop_recovery']
    cm = p6_data.get('cross_morphology_transfer', {})

    wall_tag = f"{sysid['wall_ms']:.0f} ms" if sysid['wall_ms'] < 995 else f"{sysid['wall_s']:.2f} s"
    max_err = float(sysid['max_rel_err_pct'])
    win_s = float(sysid['window_s'])
    wall_s = float(sysid['wall_s'])
    red_x = float(fc['pos_err_reduction_x'])
    upd_rmse = float(fc['updated_pos_rmse_mm'])
    nom_v = float(fc['nominal_vel_rmse_cm_s'])
    upd_v = float(fc['updated_vel_rmse_cm_s'])
    spd_x = float(cl['speed_recovery_x'])
    ub_pct = float(cl['oracle_speed_ratio_pct'])
    sw_drop = float(cm.get('flexspine_crawler_err_drop_x', 19.3))
    gr_drop = float(cm.get('soft_gripper_closed_loop_err_drop_pct', 58.9))
    gr_ora = float(cm.get('soft_gripper_oracle_gap_closed_pct', 99.6))

    # --- Card (A) ---
    _add_editable_box(slide, 0.37, 3.28, 4.10, 3.36, fc_hex='#FFFFFF', ec_hex='#CBD5E1', lw_pt=1.2, rad=0.04)
    _add_editable_box(slide, 0.41, 3.32, 4.02, 0.34, fc_hex='#F5F7FA', ec_hex='#CBD5E1', lw_pt=0.8, rad=0.08)
    _add_editable_textbox(slide, 0.44, 3.33, 2.22, 0.32, '(A) 短时窗动力学参数在线辨识', pt=9.8, color_hex='#002060')
    _add_editable_box(
        slide, 2.70, 3.35, 1.68, 0.27, fc_hex='#002060', ec_hex='#002060', lw_pt=0.8, rad=0.18,
        title=f'耗时 {wall_tag} · 误差 ≤ {max_err:.2f}%', title_rgb='#FFFFFF', title_pt=8.2,
    )
    _add_fitted_picture(slide, KEYNOTE_DIR / 's6_chart_a_params.png', 0.43, 3.71, 3.98, 2.40)
    _add_editable_box(
        slide, 0.49, 6.18, 3.86, 0.34, fc_hex='#EFF8FA', ec_hex='#178FA1', lw_pt=1.0, rad=0.14,
        title=f'{win_s:.2f} s 短时窗观测 · 在线辨识耗时 {wall_s:.2f} s · 4 项参数误差均 < 3%',
        title_rgb='#002060', title_pt=8.0,
    )

    # --- Card (B) ---
    _add_editable_box(slide, 4.61, 3.28, 4.03, 3.36, fc_hex='#FFFFFF', ec_hex='#CBD5E1', lw_pt=1.2, rad=0.04)
    _add_editable_box(slide, 4.65, 3.32, 3.95, 0.34, fc_hex='#F5F7FA', ec_hex='#CBD5E1', lw_pt=0.8, rad=0.08)
    _add_editable_textbox(slide, 4.68, 3.33, 2.02, 0.32, '(B) 1.0 s 前瞻轨迹预测精度', pt=9.8, color_hex='#002060')
    _add_editable_box(
        slide, 6.74, 3.35, 1.81, 0.27, fc_hex='#178FA1', ec_hex='#178FA1', lw_pt=0.8, rad=0.18,
        title=f'RMSE 降 {red_x:.1f}× ({upd_rmse:.2f} mm)', title_rgb='#FFFFFF', title_pt=8.2,
    )
    _add_fitted_picture(slide, KEYNOTE_DIR / 's6_chart_b_forecast.png', 4.67, 3.71, 3.91, 1.62)
    _add_editable_box(
        slide, 5.32, 4.28, 1.82, 0.23, fc_hex='#EFF8FA', ec_hex='#178FA1', lw_pt=0.9, rad=0.14,
        title=f'速度预测 RMSE: {nom_v:.2f} → {upd_v:.2f} cm/s', title_rgb='#002060', title_pt=7.1,
    )
    for px, p_col, p_lbl, p_img in (
        (4.67, '#A63C38', '未更新：行程不足与滑移失速', KEYNOTE_DIR / 's6_posture_stalled.png'),
        (6.69, '#178FA1', '模型更新后：高拱度协同恢复', KEYNOTE_DIR / 's6_posture_recovered.png'),
    ):
        _add_editable_box(slide, px, 5.40, 1.89, 1.14, fc_hex='#F7FAFC', ec_hex=p_col, lw_pt=1.2, rad=0.02)
        _add_editable_box(
            slide, px + 0.04, 5.43, 1.81, 0.21, fc_hex=p_col, ec_hex=p_col, lw_pt=0.6, rad=0.12,
            title=p_lbl, title_rgb='#FFFFFF', title_pt=7.2,
        )
        _add_fitted_picture(slide, p_img, px + 0.03, 5.66, 1.83, 0.85)

    # --- Card (C) ---
    _add_editable_box(slide, 8.78, 3.28, 4.18, 3.36, fc_hex='#FFFFFF', ec_hex='#CBD5E1', lw_pt=1.2, rad=0.04)
    _add_editable_box(slide, 8.82, 3.32, 4.10, 0.34, fc_hex='#F5F7FA', ec_hex='#CBD5E1', lw_pt=0.8, rad=0.08)
    _add_editable_textbox(slide, 8.85, 3.33, 2.22, 0.32, '(C) 闭环性能恢复与跨构型验证', pt=9.8, color_hex='#002060')
    _add_editable_box(
        slide, 11.10, 3.35, 1.77, 0.27, fc_hex='#A63C38', ec_hex='#A63C38', lw_pt=0.8, rad=0.18,
        title=f'提速 {spd_x:.2f}× · 达上限 {ub_pct:.1f}%', title_rgb='#FFFFFF', title_pt=8.2,
    )
    _add_fitted_picture(slide, KEYNOTE_DIR / 's6_chart_c_recovery.png', 8.85, 3.71, 4.04, 1.92)
    for lx, l_col, l_txt in (
        (8.88, '#A63C38', '■ 未更新基线'),
        (10.18, '#178FA1', '■ 模型更新重优化'),
        (11.62, '#002060', '■ 真实参数上限'),
    ):
        _add_editable_textbox(slide, lx, 5.66, 1.40, 0.22, l_txt, pt=8.0, color_hex=l_col, align=PP_ALIGN.LEFT)
    _add_editable_box(
        slide, 8.90, 5.93, 3.94, 0.61, fc_hex='#EFF8FA', ec_hex='#178FA1', lw_pt=1.0, rad=0.12,
        title=f'跨构型迁移验证：柔脊爬行机器人 0.07 s 短窗辨识未见工况误差降 {sw_drop:.1f}×',
        title_rgb='#002060', title_pt=7.7,
        subtitle=f'肌腱驱动软抓手极端失配闭环误差降 {gr_drop:.1f}%（达真实参数上限 {gr_ora:.1f}%）',
        sub_rgb='#002060', sub_pt=7.7,
    )


def _add_card_frame(
    slide: Any,
    *,
    x: float,
    y: float,
    w: float,
    h: float,
    header_text: str,
    header_h: float = 0.36,
    header_pt: float = 14.0,
    bg_rgb: RGBColor = C_WHITE,
) -> tuple[float, float, float, float]:
    """Add clean advisor-styled card with navy header bar; returns inner content box (ix, iy, iw, ih)."""
    body = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    body.fill.solid()
    body.fill.fore_color.rgb = bg_rgb
    body.line.color.rgb = C_BORDER
    body.line.width = Pt(1.25)

    hdr = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(header_h))
    hdr.fill.solid()
    hdr.fill.fore_color.rgb = C_NAVY
    hdr.line.color.rgb = C_TEAL
    hdr.line.width = Pt(1.25)
    tf = hdr.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.08)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = header_text
    run.font.name = FONT_CN
    run.font.size = Pt(header_pt)
    run.font.bold = True
    run.font.color.rgb = C_WHITE

    pad = 0.04
    return (x + pad, y + header_h + 0.03, w - 2 * pad, h - header_h - 0.06)


def _add_bottom_takeaway(
    slide: Any,
    text: str,
    *,
    y: float = 6.70,
    h: float = 0.56,
    font_pt: float = 13.5,
) -> None:
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.37), Inches(y), Inches(12.59), Inches(h)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_BANNER
    bar.line.fill.background()
    tf = bar.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.14)
    tf.margin_right = Inches(0.14)
    tf.margin_top = Inches(0.03)
    tf.margin_bottom = Inches(0.03)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = text
    run.font.name = FONT_CN
    run.font.size = Pt(font_pt)
    run.font.bold = True
    run.font.color.rgb = C_WHITE


def _qa_check_keynote_ppt(prs: Presentation) -> None:
    assert len(prs.slides) == 6, f'Expected 6 slides, found {len(prs.slides)}'
    sw_in = prs.slide_width.inches
    sh_in = prs.slide_height.inches
    placeholder_tokens = ('庞2', '庞泓森')

    for idx, slide in enumerate(prs.slides, start=1):
        for sh in slide.shapes:
            x0, y0 = sh.left.inches, sh.top.inches
            x1, y1 = x0 + sh.width.inches, y0 + sh.height.inches
            if idx >= 4 and not sh.name.startswith('AutoShape'):
                assert x0 >= -0.05 and y0 >= -0.05 and x1 <= sw_in + 0.05 and y1 <= sh_in + 0.05, (
                    f'Slide {idx} shape {sh.name!r} out of bounds: ({x0:.2f},{y0:.2f})-({x1:.2f},{y1:.2f})'
                )
            if sh.has_text_frame:
                t = sh.text_frame.text.strip()
                if idx <= 3 and t == '多模式运动机制融合' and y0 > 6.0:
                    raise AssertionError(f'Slide {idx} stray bottom box not cleaned!')
                for tok in placeholder_tokens:
                    assert tok not in t, f'Slide {idx} still contains template placeholder {tok!r} in {t!r}'
                if idx >= 4:
                    for jg in FORBIDDEN_JARGON:
                        assert jg.lower() not in t.lower(), f'Slide {idx} text contains forbidden jargon {jg!r}: {t!r}'
        if idx >= 4 and slide.has_notes_slide:
            nt = slide.notes_slide.notes_text_frame.text
            for jg in FORBIDDEN_JARGON:
                assert jg.lower() not in nt.lower(), f'Slide {idx} notes contain forbidden jargon {jg!r}'

    # Slide 4 must contain 7 natively embedded playable videos + 1 clean stiffness curve + 8 editable sub-card headers
    s4_shapes = prs.slides[3].shapes
    s4_media = sum(1 for sh in s4_shapes if sh.shape_type == MSO_SHAPE_TYPE.MEDIA)
    assert s4_media == 7, f'Slide 4 expected 7 natively embedded MP4 media shapes, found {s4_media}'
    s4_pics = sum(1 for sh in s4_shapes if sh.shape_type == MSO_SHAPE_TYPE.PICTURE)
    assert s4_pics == 1, f'Slide 4 expected 1 clean stiffness curve picture, found {s4_pics}'
    s4_texts = ' | '.join(sh.text_frame.text for sh in s4_shapes if sh.has_text_frame)
    for req_hdr in (
        '① 万能试验机压缩实测与仿真',
        '② 光学平台双绳驱牵引对比',
        '③ 预弯弹簧钢软化刚度曲线',
        '④ 受限柔性通道大变形挤压',
        '① 干燥松散沙地（连续流变）',
        '② 湿润黏性土壤（黏聚车辙）',
        '③ 三维离散砾石（颗粒滚移）',
        '④ 弹性植被草地（倒伏回弹）',
    ):
        assert req_hdr in s4_texts, f'Slide 4 missing native editable sub-card header {req_hdr!r}'

    # Slide 5 must contain 1 playable video, 2 bottom-right split chart pictures, and native editable sub-cards/callouts
    s5_shapes = prs.slides[4].shapes
    s5_media = sum(1 for sh in s5_shapes if sh.shape_type == MSO_SHAPE_TYPE.MEDIA)
    assert s5_media == 1, f'Slide 5 expected 1 natively embedded MP4 media shape, found {s5_media}'
    s5_right_pics = [
        sh.name for sh in s5_shapes
        if sh.shape_type == MSO_SHAPE_TYPE.PICTURE and sh.left.inches > 4.2 and sh.top.inches >= 3.25
    ]
    assert len(s5_right_pics) == 2, f'Slide 5 bottom-right expected 2 split chart pictures, found {len(s5_right_pics)}'
    s5_texts = ' | '.join(sh.text_frame.text for sh in s5_shapes if sh.has_text_frame)
    for req_s5 in ('(a) 四类控制策略跨地形推进速度消融', '(b) 无视觉纯本体在线滚动阻力估计', '滚阻估计 MAE'):
        assert req_s5 in s5_texts, f'Slide 5 missing native editable text {req_s5!r}'

    # Slide 6 bottom cards must be split into 5 pure pictures + native editable (A)(B)(C) titles, badges & callouts
    s6_shapes = prs.slides[5].shapes
    s6_bot_pics = [
        sh.name for sh in s6_shapes
        if sh.shape_type == MSO_SHAPE_TYPE.PICTURE and sh.top.inches >= 3.25
    ]
    assert len(s6_bot_pics) == 5, f'Slide 6 bottom expected 5 split chart/posture pictures, found {len(s6_bot_pics)}'
    s6_texts = ' | '.join(sh.text_frame.text for sh in s6_shapes if sh.has_text_frame)
    for req_s6 in ('(A) 短时窗动力学参数在线辨识', '(B) 1.0 s 前瞻轨迹预测精度', '(C) 闭环性能恢复与跨构型验证', '■ 未更新基线'):
        assert req_s6 in s6_texts, f'Slide 6 missing native editable text {req_s6!r}'

    # Slide 5 & Slide 6 top framework regions (top < 3.25 in) must be 100% native editable vector shapes
    for s_idx, expected_title in ((4, '在线适应控制架构'), (5, '在线更新动力学模型架构')):
        sl = prs.slides[s_idx]
        top_pics = [
            sh.name for sh in sl.shapes
            if sh.top.inches < 3.25 and sh.shape_type == MSO_SHAPE_TYPE.PICTURE
        ]
        assert not top_pics, f'Slide {s_idx + 1} top framework must not be PICTURE, found {top_pics}'
        fw_shapes = [sh for sh in sl.shapes if 1.40 <= sh.top.inches < 3.23]
        assert len(fw_shapes) >= 10, (
            f'Slide {s_idx + 1} expected >= 10 native framework shapes/connectors, found {len(fw_shapes)}'
        )
        fw_texts = ' | '.join(sh.text_frame.text for sh in fw_shapes if sh.has_text_frame)
        assert expected_title in fw_texts, (
            f'Slide {s_idx + 1} native framework missing {expected_title!r}'
        )


def _export_slides_via_powerpoint(pptx_path: Path, out_dir: Path, artifact_dir: Path | None) -> list[Path]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Kill ONLY windowless/unresponsive background POWERPNT instances via fast native taskkill (0.02s, no WM_GETTEXT hang)
    subprocess.run(
        ['taskkill', '/F', '/IM', 'POWERPNT.EXE', '/FI', 'WINDOWTITLE eq N/A'],
        capture_output=True, text=True,
    )
    subprocess.run(
        ['taskkill', '/F', '/IM', 'POWERPNT.EXE', '/FI', 'STATUS eq NOT RESPONDING'],
        capture_output=True, text=True,
    )

    tmp_pptx = KEYNOTE_DIR / 'tmp_com_export.pptx'
    shutil.copy2(pptx_path, tmp_pptx)
    ps_script = f"""
$ErrorActionPreference = 'Stop'
$pp = $null
$pres = $null
try {{
    $pp = New-Object -ComObject PowerPoint.Application
    $pres = $pp.Presentations.Open("{str(tmp_pptx.resolve())}", -1, 0, -1)
    $cnt = $pres.Slides.Count
    Write-Host ("Direct COM Open OK: slides=" + $cnt)
    $pres.Export("{str(out_dir.resolve())}", "PNG", 1920, 1080)
}} finally {{
    if ($pres -ne $null) {{ try {{ $pres.Close() }} catch {{}} }}
    if ($pp -ne $null -and $pp.Presentations.Count -eq 0) {{ try {{ $pp.Quit() }} catch {{}} }}
    Remove-Item -Force -ErrorAction SilentlyContinue "{str(tmp_pptx.resolve())}"
}}
"""
    enc = base64.b64encode(ps_script.encode('utf-16le')).decode('ascii')
    pwsh_exe = shutil.which('pwsh') or 'powershell'
    res = subprocess.run(
        [pwsh_exe, '-NoProfile', '-NonInteractive', '-EncodedCommand', enc],
        capture_output=True, text=True, timeout=180,
    )
    if res.stdout.strip():
        print(res.stdout.strip(), flush=True)
    if res.returncode != 0:
        if res.stderr.strip():
            print('[COM STDERR]', res.stderr.strip(), flush=True)
        res.check_returncode()

    raw_pngs = sorted(out_dir.glob('*.PNG')) or sorted(out_dir.glob('*.png'))
    raw_pngs = sorted(raw_pngs, key=lambda p: int(''.join(ch for ch in p.stem if ch.isdigit()) or '0'))
    assert len(raw_pngs) == 6, f'Expected 6 exported PNGs, found {len(raw_pngs)}: {raw_pngs}'
    final_pngs: list[Path] = []
    for idx, src_p in enumerate(raw_pngs, start=1):
        dst_p = out_dir / f'slide_{idx}.png'
        if src_p.resolve() != dst_p.resolve():
            shutil.move(str(src_p), str(dst_p))
        final_pngs.append(dst_p)
        if artifact_dir is not None:
            artifact_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dst_p, artifact_dir / dst_p.name)
    return final_pngs


def build_final_pptx(artifact_dir: Path | None = DEFAULT_ARTIFACT_DIR) -> tuple[Path, list[Path]]:
    """Assemble 6-slide conference deck once all team assets in `runs/advisor_keynote_2026/` exist."""
    req_assets = [
        KEYNOTE_DIR / 's4_clean_utm_curve.png',
        KEYNOTE_DIR / 's4_vid_utm.mp4',
        KEYNOTE_DIR / 's4_poster_utm.png',
        KEYNOTE_DIR / 's4_vid_optical.mp4',
        KEYNOTE_DIR / 's4_poster_optical.png',
        KEYNOTE_DIR / 's4_vid_squeeze.mp4',
        KEYNOTE_DIR / 's4_poster_squeeze.png',
        KEYNOTE_DIR / 's4_vid_sand.mp4',
        KEYNOTE_DIR / 's4_poster_sand.png',
        KEYNOTE_DIR / 's4_vid_soil.mp4',
        KEYNOTE_DIR / 's4_poster_soil.png',
        KEYNOTE_DIR / 's4_vid_gravel.mp4',
        KEYNOTE_DIR / 's4_poster_gravel.png',
        KEYNOTE_DIR / 's4_vid_grass.mp4',
        KEYNOTE_DIR / 's4_poster_grass.png',
        KEYNOTE_DIR / 's5_synced_demo_32s.mp4',
        KEYNOTE_DIR / 's5_synced_poster.png',
        KEYNOTE_DIR / 'p6_v2_online_update_results.json',
        KEYNOTE_DIR / '_s6_pbr_stalled.png',
        KEYNOTE_DIR / '_s6_pbr_recovered.png',
    ]
    missing = [str(p) for p in req_assets if not p.is_file()]
    if missing:
        raise FileNotFoundError(f'Missing required keynote assets for Phase B: {missing}')

    rl_summ = json.loads((RL_MULTI_DIR / 'v2_rl_adaptation_summary.json').read_text(encoding='utf-8'))
    p6_data = json.loads((KEYNOTE_DIR / 'p6_v2_online_update_results.json').read_text(encoding='utf-8'))
    build_s5_split_charts(KEYNOTE_DIR)
    build_s6_split_charts(KEYNOTE_DIR, p6_data)

    prs = Presentation(str(SRC_PPTX))

    # 1. Preserve Slides 1-3 verbatim while neutralizing stray overlapping bottom boxes
    cleaned = 0
    for s_idx in (0, 1, 2):
        for sh in list(prs.slides[s_idx].shapes):
            if sh.has_text_frame and sh.text_frame.text.strip() == '多模式运动机制融合' and sh.top.inches > 6.0:
                _neutralize_stray_shape(sh)
                cleaned += 1
    print(f'[Cleanup] Neutralized {cleaned} stray bottom shapes on Slides 1-3', flush=True)

    ref_s1 = prs.slides[0]

    # 2. Slide 4: 可迁移的动力学建模 — 柔性变形与接触仿真 (7 playable MP4s + 1 clean stiffness curve + native editable cards)
    s4 = prs.slides[3]
    _update_subtitle_textbox(ref_s1, s4, '柔性变形与接触仿真')

    # Left Pillar outer card + 4 native sub-cards
    _add_card_frame(
        s4, x=0.37, y=1.56, w=6.18, h=5.06,
        header_text='柔性变形仿真与物理样机验证', header_h=0.36,
    )
    box_s4_l1 = _add_editable_subcard(
        s4, 0.47, 2.00, 2.93, 1.18, header_text='① 万能试验机压缩实测与仿真',
    )
    _add_fitted_movie(
        s4, KEYNOTE_DIR / 's4_vid_utm.mp4', KEYNOTE_DIR / 's4_poster_utm.png', *box_s4_l1,
    )
    box_s4_l2 = _add_editable_subcard(
        s4, 3.52, 2.00, 2.93, 1.18, header_text='② 光学平台双绳驱牵引对比',
    )
    _add_fitted_movie(
        s4, KEYNOTE_DIR / 's4_vid_optical.mp4', KEYNOTE_DIR / 's4_poster_optical.png', *box_s4_l2,
    )
    box_s4_l3 = _add_editable_subcard(
        s4, 0.47, 3.28, 2.93, 3.24, header_text='③ 预弯弹簧钢软化刚度曲线',
    )
    _add_fitted_picture(s4, KEYNOTE_DIR / 's4_clean_utm_curve.png', *box_s4_l3)
    box_s4_l4 = _add_editable_subcard(
        s4, 3.52, 3.28, 2.93, 3.24, header_text='④ 受限柔性通道大变形挤压',
    )
    _add_fitted_movie(
        s4, KEYNOTE_DIR / 's4_vid_squeeze.mp4', KEYNOTE_DIR / 's4_poster_squeeze.png', *box_s4_l4,
    )

    # Right Pillar outer card + 2x2 playable terrain videos
    _add_card_frame(
        s4, x=6.78, y=1.56, w=6.18, h=5.06,
        header_text='复杂可变形地形全承载接触仿真', header_h=0.36,
    )
    box_s4_r1 = _add_editable_subcard(
        s4, 6.88, 2.00, 2.93, 2.20, header_text='① 干燥松散沙地（连续流变）',
    )
    _add_fitted_movie(
        s4, KEYNOTE_DIR / 's4_vid_sand.mp4', KEYNOTE_DIR / 's4_poster_sand.png', *box_s4_r1,
    )
    box_s4_r2 = _add_editable_subcard(
        s4, 9.93, 2.00, 2.93, 2.20, header_text='② 湿润黏性土壤（黏聚车辙）',
    )
    _add_fitted_movie(
        s4, KEYNOTE_DIR / 's4_vid_soil.mp4', KEYNOTE_DIR / 's4_poster_soil.png', *box_s4_r2,
    )
    box_s4_r3 = _add_editable_subcard(
        s4, 6.88, 4.32, 2.93, 2.20, header_text='③ 三维离散砾石（颗粒滚移）',
    )
    _add_fitted_movie(
        s4, KEYNOTE_DIR / 's4_vid_gravel.mp4', KEYNOTE_DIR / 's4_poster_gravel.png', *box_s4_r3,
    )
    box_s4_r4 = _add_editable_subcard(
        s4, 9.93, 4.32, 2.93, 2.20, header_text='④ 弹性植被草地（倒伏回弹）',
    )
    _add_fitted_movie(
        s4, KEYNOTE_DIR / 's4_vid_grass.mp4', KEYNOTE_DIR / 's4_poster_grass.png', *box_s4_r4,
    )

    _add_bottom_takeaway(
        s4,
        '核心结论：大挠度非线性建模精准复现样机软化刚度与受限挤压变形 · 四类可变形地形实现无虚拟托底全自重接触交互',
        font_pt=13.4,
    )
    s4.notes_slide.notes_text_frame.text = (
        '【汇报要点 — 第 4 页：可迁移的动力学建模（柔性变形与接触仿真）】\n'
        '1. 左栏（柔性变形仿真与物理样机验证）：针对六节刚柔耦合本体，48 片预弯弹簧钢大挠度非线性弹性梁理论挠度误差 < 0.8%，精准复现万能试验机 45 mm 压缩下的 5 循环迟滞与非线性软化刚度（实验实测均值 42.7 N vs 仿真 42.7 N，R² = 0.9999，刚度软化 1.92→0.77 N/mm，消除线性小变形假设 7.0× 误差）以及光学平台双绳驱牵引位移（实测 36.8 vs 仿真 37.2 mm），近不可压缩弹性体（ν = 0.49）受限挤压全程无体积锁定、无穿透。\n'
        '2. 右栏（复杂可变形地形全承载接触仿真与验证）：无隐式刚性支撑面，整机 36.76 N 自重完全由干燥松散沙地、湿润黏性土壤、三维离散砾石与弹性植被草地四类可变形介质实时承载（四地形法向反力均值 36.51 N，误差 < 1%）；连续弹塑性介质本构沙地承压沉陷 R² = 0.988、黏土直剪特性 R² = 0.996，三维离散颗粒接触法向误差 0.000%（未扰动区漂移 0.000 mm），弹性杆-叶大变形模型弯曲误差仅 0.7%（尾迹弹性恢复率 97.9%）。'
    )

    # 3. Slide 5: 跨场景自主协同控制 — 在线适应（框架+结果）
    s5 = prs.slides[4]
    _update_subtitle_textbox(ref_s1, s5, '在线适应（框架+结果）')

    # Top full-width native editable vector framework diagram
    _draw_native_s5_framework(s5)

    # Bottom-left playable synchronized 32s video card
    c5_left = _add_card_frame(
        s5, x=0.37, y=3.24, w=3.80, h=3.38,
        header_text='四地形连续穿越仿真演示（点击播放 32 s）', header_h=0.34, header_pt=12.6,
        bg_rgb=C_PILL_BG,
    )
    with Image.open(KEYNOTE_DIR / 's5_synced_poster.png') as pim:
        vw_px, vh_px = pim.size
    v_ratio = vw_px / max(vh_px, 1)
    bx, by, bw, bh = c5_left
    if v_ratio > (bw / max(bh, 1e-6)):
        mw = bw
        mh = bw / v_ratio
    else:
        mh = bh
        mw = bh * v_ratio
    mx = bx + 0.5 * (bw - mw)
    my = by + 0.5 * (bh - mh)
    s5.shapes.add_movie(
        str(KEYNOTE_DIR / 's5_synced_demo_32s.mp4'),
        Inches(mx),
        Inches(my),
        width=Inches(mw),
        height=Inches(mh),
        poster_frame_image=str(KEYNOTE_DIR / 's5_synced_poster.png'),
        mime_type='video/mp4',
    )

    # Bottom-right native editable sub-cards (a) and (b) + pure charts
    _add_card_frame(
        s5, x=4.33, y=3.24, w=8.63, h=3.38,
        header_text='多策略跨地形消融实验与无视觉纯本体地形力学估计', header_h=0.34,
    )
    _draw_native_s5_right_cards(s5, rl_summ)

    rl_v = rl_summ['rl_pure_4terrain']['mean_vx_cm_s']
    rl_cot = rl_summ['rl_pure_4terrain']['mean_cot']
    rl_d = rl_summ['rl_traversal_dist_m']
    rg_gv = rl_summ['rigid_rl_pure_4terrain']['per_terrain']['gravel']['vx_cm_s']
    mae_d = rl_summ['estnet_accuracy']['mae_drag_coeff']
    _add_bottom_takeaway(
        s5,
        f'核心结论：无视觉纯本体在线估计滚动阻力（MAE = {mae_d:.4f}） · 跨四地形均速 {rl_v:.2f} cm/s\n'
        f'运输代价 CoT = {rl_cot:.2f}、累计位移 {rl_d:.2f} m（刚性地面基线在砾石地形骤降至 {rg_gv:.2f} cm/s）',
    )
    s5.notes_slide.notes_text_frame.text = (
        '【汇报要点 — 第 5 页：跨场景自主协同控制 — 在线适应（框架+结果）】\n'
        '1. 顶部控制架构：离线阶段利用多地形可变形接触仿真提供的地形阻力与滑移率真值联合训练本体地形状态估计器与双侧对称时空协同策略；在线阶段无需外部视觉与先验地形标签，仅凭 17 自由度本体历史观测窗实时估计地形力学参数，驱动 12 路轴向收缩与 5 路蛇形偏航同步协同。\n'
        f'2. 左下同步仿真演示（点击即可播放）：32 s 连续穿越干燥沙地、湿润黏土、离散砾石与弹性草地四类宽幅地形，累计位移达 {rl_d:.2f} m，下方实时波形与上方三维运动逐帧同步展示运输代价 CoT 与 17 自由度驱动激活度。\n'
        f'3. 右下多策略消融与估计结果：地形耦合自适应策略跨四地形均速达 {rl_v:.2f} cm/s、平均运输代价 CoT = {rl_cot:.2f}；较启发式规则自适应（10.34 cm/s, CoT = 3.86）推进速度提升 2.1×、运输代价降低 61%；刚性地面基线在刚性支撑面上虽达 51.95 cm/s，但迁移至离散砾石地形即失配骤降至 {rg_gv:.2f} cm/s（CoT = 4.63）；纯本体在线滚动阻力估计 MAE = {mae_d:.4f}，滑移率误差 15.3%，四类地形隐空间呈现自然聚类。'
    )

    # 4. Slide 6: 跨场景自主协同控制 — 在线更新动力学模型（框架+结果）
    s6 = prs.slides[5]
    _update_subtitle_textbox(ref_s1, s6, '在线更新动力学模型（框架+结果）')

    # Top full-width native editable vector framework diagram
    _draw_native_s6_framework(s6)

    # Bottom native editable 3-panel results cards (A), (B), (C) + pure charts
    _draw_native_s6_bottom_cards(s6, p6_data)

    sysid_info = p6_data.get('online_sysid', {})
    fc_info = p6_data.get('heldout_1s_forecast', {})
    rec_info = p6_data.get('closed_loop_recovery', {})
    wall_s = float(sysid_info.get('wall_s', 0.54))
    max_err = float(sysid_info.get('max_rel_err_pct', 2.605))
    nom_rmse = float(fc_info.get('nominal_pos_rmse_mm', 29.95))
    upd_rmse = float(fc_info.get('updated_pos_rmse_mm', 0.19))
    red_x = float(fc_info.get('pos_err_reduction_x', 154.5))
    spd_x = float(rec_info.get('speed_recovery_x', 3.16))
    ub_pct = float(rec_info.get('oracle_speed_ratio_pct', 99.8))
    cot_drop = float(rec_info.get('cot_relative_drop_pct', 41.6))

    s6_takeaway = (
        f'核心结论：针对分布外极端物理失配，{wall_s:.2f} s 短时窗在线辨识并更新动力学模型（4 项参数误差 ≤ {max_err:.2f}%）\n'
        f'1.0 s 前瞻预测 RMSE 降低 {red_x:.1f}×（{nom_rmse:.2f}→{upd_rmse:.2f} mm） · 闭环重优化推进提速 {spd_x:.2f}×（达真实参数上限 {ub_pct:.1f}%，运输代价 CoT 降 {cot_drop:.1f}%）'
    )
    _add_bottom_takeaway(s6, s6_takeaway)
    s6.notes_slide.notes_text_frame.text = (
        '【汇报要点 — 第 6 页：跨场景自主协同控制 — 在线更新动力学模型（框架+结果）】\n'
        '1. 与第 5 页的核心递进关系：第 5 页解决先验物理分布内的无视觉在线适应；当遭遇滚阻骤增、低摩擦湿滑表面、地面支撑刚度软化及载荷作动衰减等分布外极端工况失配时，固定名义模型产生显著偏差，必须在线辨识动力学参数并动态更新系统模型。\n'
        f'2. 顶部更新架构与 (A) 短时窗参数在线辨识：仅凭 0.48 s 短时窗本体观测轨迹并行开展物理参数在线辨识，耗时 {wall_s:.2f} s 即完成滚阻系数、轮地摩擦、地面支撑刚度与有效作动效能 4 项参数反演，最大相对误差 ≤ {max_err:.2f}%。\n'
        f'3. (B) 1.0 s 前瞻轨迹预测精度与 (C) 闭环性能恢复：参数突变后 1.0 s 前瞻位置预测 RMSE 从未更新名义模型的 {nom_rmse:.2f} mm 降低至 {upd_rmse:.2f} mm（降低 {red_x:.1f}×）；经模型预测闭环重优化后推进速度从 1.58 cm/s 恢复至 4.99 cm/s（提速 {spd_x:.2f}×，达真实参数上限的 {ub_pct:.1f}%），运输代价 CoT 降低 {cot_drop:.1f}%；同一机制跨构型迁移验证显示，柔脊爬行机器人 0.07 s 短窗辨识未见工况误差降低 19.3×，肌腱驱动软抓手极端失配闭环误差降低 58.9%（达真实参数上限 99.6%）。'
    )

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f'[PPTX Saved] {OUT_PPTX}', flush=True)

    _qa_check_keynote_ppt(Presentation(str(OUT_PPTX)))
    print('[QA Check] 6-slide bounds, media embed, zero-placeholder, and zero-jargon checks PASSED.', flush=True)

    slide_pngs = _export_slides_via_powerpoint(OUT_PPTX, PREVIEW_DIR, artifact_dir)
    print(f'[COM Preview] Exported {len(slide_pngs)} slide PNGs -> {PREVIEW_DIR}', flush=True)
    return OUT_PPTX, slide_pngs


def run_phase_a(
    artifact_dir: Path | None = DEFAULT_ARTIFACT_DIR,
    *,
    s5_ablation_only: bool = False,
    frameworks_only: bool = False,
) -> list[Path]:
    KEYNOTE_DIR.mkdir(parents=True, exist_ok=True)
    if s5_ablation_only:
        outs = [build_s5_ablation_and_id(KEYNOTE_DIR / 's5_ablation_and_id.png')]
    elif frameworks_only:
        outs = [
            build_s5_framework(KEYNOTE_DIR / 's5_framework.png'),
            build_s6_framework(KEYNOTE_DIR / 's6_framework.png'),
        ]
    else:
        outs = [build_s5_framework(KEYNOTE_DIR / 's5_framework.png')]
        ab_p = KEYNOTE_DIR / 's5_ablation_and_id.png'
        if not ab_p.is_file():
            outs.append(build_s5_ablation_and_id(ab_p))
        outs.append(build_s6_framework(KEYNOTE_DIR / 's6_framework.png'))
    if artifact_dir is not None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        for p in outs:
            shutil.copy2(p, artifact_dir / p.name)
    for p in outs:
        with Image.open(p) as im:
            print(f'[Phase A] {p.name}: {im.size[0]}x{im.size[1]} px ({p.stat().st_size:,} bytes)', flush=True)
    return outs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=('a', 'b', 'all'), default='a')
    ap.add_argument('--s5-ablation-only', action='store_true')
    ap.add_argument('--frameworks-only', action='store_true')
    ap.add_argument('--artifact-dir', type=str, default=str(DEFAULT_ARTIFACT_DIR))
    args = ap.parse_args()
    art_dir = Path(args.artifact_dir) if args.artifact_dir else None

    if args.phase in ('a', 'all'):
        run_phase_a(
            art_dir,
            s5_ablation_only=args.s5_ablation_only,
            frameworks_only=args.frameworks_only,
        )
    if args.phase in ('b', 'all'):
        build_final_pptx(art_dir)


if __name__ == '__main__':
    main()
