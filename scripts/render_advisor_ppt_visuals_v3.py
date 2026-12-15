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
import json
from pathlib import Path
import shutil
from typing import Any

import matplotlib
matplotlib.use('Agg')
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

    fig = plt.figure(figsize=(8.0, 5.6), dpi=180, facecolor=WHITE)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.00], hspace=0.055, wspace=0.045, left=0.015, right=0.985, top=0.985, bottom=0.015)

    ax_top = fig.add_subplot(gs[0, :])
    _style_panel_ax(ax_top, img_race, AMBER, lw=1.7)
    _add_pill(ax_top, '可微伴随进化本体：香槟金最优构型 MPM 沙地提速 +332.9%，能耗 -92.0%', x=0.5, y=0.95, ha='center', fc=NAVY, fs=8.8)

    ax_bl = fig.add_subplot(gs[1, 0])
    _style_panel_ax(ax_bl, img_evo, TEAL, lw=1.5)
    _add_pill(ax_bl, '原银构型 → 可微进化香槟金', x=0.03, y=0.95, fc=TEAL, fs=8.4)

    ax_br = fig.add_subplot(gs[1, 1])
    _style_panel_ax(ax_br, img_pareto, BLUE, lw=1.5)
    _add_pill(ax_br, f"RTX 5060: {cg1024['env_steps_per_s']:,.0f} 步/s (11.7× MuJoCo)", x=0.975, y=0.72, ha='right', va='top', fc=NAVY, fs=8.1)

    fig.savefig(out_path, dpi=180, facecolor=WHITE)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Slide 5: Rigid-Flex Priors + Phase Transition + Industrial Multi-Terrain
# ---------------------------------------------------------------------------
def build_s5_c1_rigidflex_prior_zeroshot(p5: dict[str, Any], out_path: Path) -> None:
    modes_p = ROOT / 'runs' / 'ppt_assets' / 'serpworm_v3_modes_3d_preview.png'
    v1_n7_p = DATA_DIR / 'visual_cards' / 's5_c1_multimorph_zeroshot.png'
    cot_p = ROOT / 'runs' / 'phase_diagram_cot' / 'fig_phase_diagram_and_cot.png'

    img_modes = _crop_frac(modes_p, 0.0, 0.14, 0.94, 0.92)
    img_n7 = _crop_frac(v1_n7_p, 0.506, 0.072, 0.992, 0.492)
    img_cot_d = _crop_frac(cot_p, 0.525, 0.530, 0.996, 0.992)

    n7_spd = p5['cross_morphology_eval']['serpworm_N7']['mean_v_arc_m_s'] * 1000.0
    fig = plt.figure(figsize=(8.0, 5.6), dpi=180, facecolor=WHITE)
    gs = fig.add_gridspec(3, 2, height_ratios=[0.88, 0.14, 1.06], hspace=0.04, wspace=0.04, left=0.015, right=0.985, top=0.985, bottom=0.015)

    ax_tl = fig.add_subplot(gs[0, 0])
    _style_panel_ax(ax_tl, img_modes, NAVY, lw=1.5)
    _add_pill(ax_tl, 'CAD 三模态刚柔步态协同', x=0.03, y=0.95, fc=NAVY, fs=8.7)

    ax_tr = fig.add_subplot(gs[0, 1])
    _style_panel_ax(ax_tr, img_n7, TEAL, lw=1.5)
    _add_pill(ax_tr, f'零样本 7 节 N7 ({n7_spd:.1f} mm/s | 存活100%)', x=0.03, y=0.95, fc=TEAL, fs=8.5)

    ax_mid = fig.add_subplot(gs[1, :])
    ax_mid.axis('off')
    ax_mid.text(
        0.5, 0.5, '动力学图+Z2 等变先验 (0.74→0.0)  |  较经典 CPG 节能 2.6~3.8× (无须失速)',
        transform=ax_mid.transAxes, ha='center', va='center', fontsize=9.1, fontweight='bold', color=WHITE,
        bbox=dict(boxstyle='round,pad=0.30', facecolor=NAVY, edgecolor=TEAL, lw=1.1),
    )

    ax_bot = fig.add_subplot(gs[2, :])
    _style_panel_ax(ax_bot, img_cot_d, GREEN, lw=1.6)

    fig.savefig(out_path, dpi=180, facecolor=WHITE)
    plt.close(fig)


def build_s5_c2_dynamics_phase_transition(out_path: Path) -> None:
    src = V2_DIR / 's5_c2_dynamics_phase_transition.png'
    shutil.copy2(src, out_path)


def build_s5_c3_industrial_multiterrain_adapt(p5: dict[str, Any], out_path: Path) -> None:
    mission_p = ROOT / 'runs' / 'thesis_assets' / 'integrated_mission' / 'keyframes' / 'mission_dual_final.png'
    pipes4_p = ROOT / 'runs' / 'demos' / 'v71_r170_all4_pipes_3d_preview.png'
    cot_p = ROOT / 'runs' / 'phase_diagram_cot' / 'fig_phase_diagram_and_cot.png'

    img_mis = _crop_frac(mission_p, 0.0, 0.02, 0.498, 0.98)
    img_p4 = _crop_frac(pipes4_p, 0.0, 0.0, 1.0, 1.0)
    img_pa = _crop_frac(cot_p, 0.005, 0.005, 0.515, 0.488)
    img_pb = _crop_frac(cot_p, 0.545, 0.008, 0.992, 0.485)

    ab = p5['disturbance_ablation']['flexspine_crawler']['low_friction']
    low_gain = 100.0 * (ab['full_him_dreamwaq']['mean_v_arc_m_s'] - ab['ablate_no_history']['mean_v_arc_m_s']) / ab['ablate_no_history']['mean_v_arc_m_s']

    fig = plt.figure(figsize=(8.0, 5.6), dpi=180, facecolor=WHITE)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.96, 1.08], hspace=0.055, wspace=0.04, left=0.015, right=0.985, top=0.985, bottom=0.015)

    ax_tl = fig.add_subplot(gs[0, 0])
    _style_panel_ax(ax_tl, img_mis, NAVY, lw=1.5)
    _add_pill(ax_tl, '5 阶段全地形工业管廊连续巡检', x=0.03, y=0.95, fc=NAVY, fs=8.6)

    ax_tr = fig.add_subplot(gs[0, 1])
    _style_panel_ax(ax_tr, img_p4, TEAL, lw=1.5)
    _add_pill(ax_tr, '弯管 / S管 / 方管与沙土耦合自适应', x=0.50, y=0.985, ha='center', va='top', fc=TEAL, fs=8.2)

    ax_bl = fig.add_subplot(gs[1, 0])
    _style_panel_ax(ax_bl, img_pa, BLUE, lw=1.5)
    _add_pill(ax_bl, '42 种管径×阻尼未见工况泛化', x=0.50, y=0.99, ha='center', va='top', fc=NAVY, fs=8.0)

    ax_br = fig.add_subplot(gs[1, 1])
    _style_panel_ax(ax_br, img_pb, GREEN, lw=1.5)
    _add_pill(ax_br, f'潜空间物理聚类\n低摩擦 +{low_gain:.1f}% | 双失效存活', x=0.97, y=0.97, ha='right', va='top', fc=GREEN, fs=7.9)

    fig.savefig(out_path, dpi=180, facecolor=WHITE)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Slide 6: Pure Rigid-Flex Short-Window SysID + CNC Gripper Recovery + FlexWM
# ---------------------------------------------------------------------------
def build_s6_c1_rigidflex_sysid_generalization(p6: dict[str, Any], out_path: Path) -> None:
    sqz_p = ROOT / 'runs' / 'pipe_showcase' / 'pipe_squeeze_dualview_preview.png'
    utm_p = ROOT / 'runs' / 'utm_validation' / 'utm_scene_side_by_side_preview.png'

    img_pipe3d = _crop_frac(sqz_p, 0.515, 0.068, 0.992, 0.355)
    img_pipeend = _crop_frac(sqz_p, 0.558, 0.425, 0.985, 0.745)
    mw = min(img_pipe3d.shape[1], img_pipeend.shape[1])
    img_pipe_stack = np.concatenate([img_pipe3d[:, :mw], img_pipeend[:, :mw]], axis=0)
    img_stiff = _crop_frac(utm_p, 0.500, 0.540, 1.0, 1.0)

    sw = p6['p6a_rigid_flex_sysid']['flexspine_crawler']
    tf = p6['p6a_rigid_flex_sysid']['tendon_soft_gripper']

    fig = plt.figure(figsize=(8.0, 5.6), dpi=180, facecolor=WHITE)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.95, 1.08], hspace=0.22, wspace=0.24, left=0.08, right=0.98, top=0.98, bottom=0.09)

    ax_tl = fig.add_subplot(gs[0, 0])
    _style_panel_ax(ax_tl, img_pipe_stack, NAVY, lw=1.5)
    _add_pill(ax_tl, '管壁挤压刚柔截面：0.07s 短窗辨识', x=0.5, y=0.50, ha='center', va='center', fc=NAVY, fs=8.1)

    ax_tr = fig.add_subplot(gs[0, 1])
    _style_panel_ax(ax_tr, img_stiff, TEAL, lw=1.5)
    _add_pill(ax_tr, '在线精校后刚度软化曲线精准吻合', x=0.97, y=0.62, ha='right', va='top', fc=TEAL, fs=8.0)

    # Bottom-left: Held-out 3.8Hz unseen trajectory RMSE drop (from live JSON)
    ax_bl = fig.add_subplot(gs[1, 0])
    robots = [f"柔脊爬行器\n({sw['elapsed_ms']/1000:.2f}s)", f"肌腱软抓手\n({tf['elapsed_ms']/1000:.2f}s)"]
    nom_e = [sw['heldout_nominal_pos_rmse_mm'], tf['heldout_nominal_pos_rmse_mm']]
    upd_e = [sw['heldout_updated_pos_rmse_mm'], tf['heldout_updated_pos_rmse_mm']]
    xi = np.arange(2)
    bw = 0.34
    b1 = ax_bl.bar(xi - bw / 2, nom_e, bw, color=CRIMSON, alpha=0.88, label='未更新名义')
    b2 = ax_bl.bar(xi + bw / 2, upd_e, bw, color=TEAL, alpha=0.95, label='0.07s 在线更新')
    ax_bl.set_yscale('log')
    ax_bl.set_ylim(0.008, 4.5)
    ax_bl.set_xticks(xi)
    ax_bl.set_xticklabels(robots, fontsize=8.0, fontweight='bold', color=SLATE)
    ax_bl.set_ylabel('未见轨迹 RMSE (mm)', fontsize=8.0, fontweight='bold', color=NAVY)
    ax_bl.set_title('未见 3.8 Hz 轨迹跨工况预测误差', fontsize=8.8, fontweight='bold', color=NAVY, pad=4)
    ax_bl.tick_params(axis='y', labelsize=7.5)
    ax_bl.grid(True, axis='y', alpha=0.25)
    ax_bl.legend(loc='upper left', fontsize=7.6, frameon=True)
    for bar, val in zip(b1, nom_e):
        ax_bl.text(bar.get_x() + bar.get_width() / 2, val * 1.15, f'{val:.3f}', ha='center', va='bottom', fontsize=7.8, fontweight='bold', color=CRIMSON)
    for bar, val, rx in zip(b2, upd_e, (sw['heldout_err_reduction_x'], tf['heldout_err_reduction_x'])):
        ax_bl.text(bar.get_x() + bar.get_width() / 2, val * 1.18, f'{val:.3f}\n(↓{rx:.1f}×)', ha='center', va='bottom', fontsize=7.7, fontweight='bold', color=NAVY)

    # Bottom-right: 4-parameter identification error (%) (from live JSON)
    ax_br = fig.add_subplot(gs[1, 1])
    keys = list(sw['params'].keys())
    lbl_map = {
        'beam_E_scale': 'E 模量',
        'body_mass_scale': 'm 质量',
        'contact_mu_scale': 'μ 摩擦',
        'joint_kp_scale': 'kp 刚度',
    }
    xlabels = [lbl_map.get(k, k) for k in keys]
    sw_errs = [abs(sw['params'][k]['est'] - sw['params'][k]['true']) / max(abs(sw['params'][k]['true']), 1e-9) * 100.0 for k in keys]
    tf_errs = [abs(tf['params'][k]['est'] - tf['params'][k]['true']) / max(abs(tf['params'][k]['true']), 1e-9) * 100.0 for k in keys]
    xk = np.arange(len(keys))
    ax_br.bar(xk - bw / 2, sw_errs, bw, color=NAVY, alpha=0.90, label=f"爬行器 (≤{sw['max_rel_err_pct']:.2f}%)")
    ax_br.bar(xk + bw / 2, tf_errs, bw, color=BLUE, alpha=0.72, label=f"软抓手 (≤{tf['max_rel_err_pct']:.2f}%)")
    ax_br.axhline(3.0, color=CRIMSON, ls='--', lw=1.1, label='3% 收敛阈值')
    ax_br.set_ylim(0.0, 3.6)
    ax_br.set_xticks(xk)
    ax_br.set_xticklabels(xlabels, fontsize=8.0, fontweight='bold', color=SLATE)
    ax_br.set_ylabel('参数辨识相对误差 (%)', fontsize=8.4, fontweight='bold', color=NAVY)
    ax_br.set_title('4 类核心物理参数可微伴随精度', fontsize=9.1, fontweight='bold', color=NAVY, pad=4)
    ax_br.tick_params(axis='y', labelsize=7.8)
    ax_br.grid(True, axis='y', alpha=0.25)
    ax_br.legend(loc='upper right', fontsize=7.2, frameon=True)

    fig.savefig(out_path, dpi=180, facecolor=WHITE)
    plt.close(fig)


def build_s6_c2_mechanical_gripper_recovery(out_path: Path) -> None:
    src = V2_DIR / 's6_c2_mechanical_gripper_recovery.png'
    shutil.copy2(src, out_path)


def build_s6_c3_flexwm_oil_and_path(out_path: Path) -> None:
    oil_img_p = ROOT / 'runs' / 'thesis_assets' / 'realistic_field' / 'keyframes' / '04_oil_slick_bend90_clean.png'
    oil_plt_p = ROOT / 'runs' / 'thesis_assets' / 'realistic_field' / 'figures_2d' / '04_oil_slick_bend90_response.png'
    pt_p = ROOT / 'runs' / 'demos' / 'path_tracking_demo' / 'path_tracking_flexwm_keyframes.png'
    fwm_p = ROOT / 'runs' / 'flexwm_1s_bench' / 'flexwm_1s_prediction_eval.png'

    img_oil = _crop_frac(oil_img_p, 0.04, 0.08, 0.96, 0.96)
    img_pt_90 = _crop_frac(pt_p, 0.336, 0.502, 0.664, 0.996)
    img_oil_v = _crop_frac(oil_plt_p, 0.005, 0.005, 0.992, 0.468)
    img_fwm_d = _crop_frac(fwm_p, 0.498, 0.534, 0.994, 0.994)

    fig = plt.figure(figsize=(8.0, 5.6), dpi=180, facecolor=WHITE)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.96, 1.06], hspace=0.055, wspace=0.04, left=0.015, right=0.985, top=0.985, bottom=0.015)

    ax_tl = fig.add_subplot(gs[0, 0])
    _style_panel_ax(ax_tl, img_oil, NAVY, lw=1.5)
    _add_pill(ax_tl, '90° 油污低摩擦弯管 (μ=0.25 突变)', x=0.03, y=0.95, fc=NAVY, fs=8.5)

    ax_tr = fig.add_subplot(gs[0, 1])
    _style_panel_ax(ax_tr, img_pt_90, TEAL, lw=1.5)
    _add_pill(ax_tr, 'FlexWM 闭环直角管跟踪', x=0.03, y=0.80, fc=TEAL, fs=8.4)

    ax_bl = fig.add_subplot(gs[1, 0])
    _style_panel_ax(ax_bl, img_oil_v, BLUE, lw=1.5)
    _add_pill(ax_bl, '油污摩擦跌落中世界模型追速', x=0.52, y=0.98, ha='center', va='top', fc=NAVY, fs=8.1)

    ax_br = fig.add_subplot(gs[1, 1])
    _style_panel_ax(ax_br, img_fwm_d, GREEN, lw=1.5)
    _add_pill(ax_br, '0.81ms 前瞻 1s 预警 (Cos=0.974)', x=0.97, y=0.88, ha='right', fc=GREEN, fs=8.2)

    fig.savefig(out_path, dpi=180, facecolor=WHITE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--only', default='', help='Comma-separated prefix filter')
    args = parser.parse_args()
    only_tags = [t.strip() for t in args.only.split(',') if t.strip()]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    arena = json.loads((DATA_DIR / 'route_a_arena_results.json').read_text(encoding='utf-8'))
    p5 = json.loads((DATA_DIR / 'p5_online_adaptation_results.json').read_text(encoding='utf-8'))
    p6 = json.loads((DATA_DIR / 'p6_online_dynamics_results.json').read_text(encoding='utf-8'))
    v2_summ = json.loads((V2_TERRAIN_DIR / 'serpworm_4terrain_summaries.json').read_text(encoding='utf-8'))

    tasks = [
        ('s4_c1_sand_and_terrains.png', lambda p: build_s4_c1_sand_and_terrains(v2_summ, p)),
        ('s4_c2_real_utm_and_soft.png', lambda p: build_s4_c2_real_utm_and_soft(p)),
        ('s4_c3_codesign_and_speed.png', lambda p: build_s4_c3_codesign_and_speed(arena, p)),
        ('s5_c1_rigidflex_prior_zeroshot.png', lambda p: build_s5_c1_rigidflex_prior_zeroshot(p5, p)),
        ('s5_c2_dynamics_phase_transition.png', lambda p: build_s5_c2_dynamics_phase_transition(p)),
        ('s5_c3_industrial_multiterrain_adapt.png', lambda p: build_s5_c3_industrial_multiterrain_adapt(p5, p)),
        ('s6_c1_rigidflex_sysid_generalization.png', lambda p: build_s6_c1_rigidflex_sysid_generalization(p6, p)),
        ('s6_c2_mechanical_gripper_recovery.png', lambda p: build_s6_c2_mechanical_gripper_recovery(p)),
        ('s6_c3_flexwm_oil_and_path.png', lambda p: build_s6_c3_flexwm_oil_and_path(p)),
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
