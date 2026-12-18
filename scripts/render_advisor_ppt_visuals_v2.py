"""Cinema-grade v2 visual cards for Slides 4-6 emphasizing rigid-flex & differentiable dynamics.

Outputs 9 8.0x5.6 (1200x840 @ 150 DPI) PNGs to:
  - d:/research/paper/snake/rl/serpworm-rl/runs/advisor_ppt_2026/visual_cards_v2/
  - C:/Users/99563/.gemini/antigravity/brain/af2331aa-fed3-417b-91eb-a819ea61cc1e/v2_<fname>

Combines real hardware testbench photos, verified cinema HDRI/MPM/SoftTet/Cloth/Co-Design
renders, and 3 fresh PbrCameraCfg.photoreal + TextureAtlas + HDRI renders on RTX 5060.
Zero cartoon blocks, zero neon billiard balls, zero missing font glyph warnings.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
from typing import Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from PIL import Image
import torch

from flexgraph import DIFF_PARAM_NAMES, FlexGraphDiffGpuSolver, build_archetype
from flexgraph.featherstone.diff_gpu import DiffFeatherstoneState, FeatherstoneDiffGpuSolver
from flexgraph.featherstone.sysid_torque import compute_differentiable_grf
from flexgraph.featherstone.tree import build_go2_rigid_quadruped_graph
from flexgraph.lab.suite import Go2RoughTerrainCfg, Go2RoughTerrainEnv
from flexgraph.render.mesh_textures import (
    build_default_texture_atlas,
    make_beveled_box_mesh,
    make_outdoor_daylight_hdri,
    make_sculpted_go2_shell_mesh,
    make_studio_softbox_hdri,
)
from flexgraph.render import create_pbr_camera
from flexgraph.render.pbr_camera_gpu import (
    PBR_PALETTE,
    LinkVisualSpec,
    MeshVisualSpec,
    PbrCameraCfg,
    PbrMaterial,
    _beam_ribbons,
    build_robot_visuals_from_graph,
    look_at_pose,
)
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'runs' / 'advisor_ppt_2026'
OUT_DIR = DATA_DIR / 'visual_cards_v2'
ARTIFACT_DIR = Path(r'C:\Users\99563\.gemini\antigravity\brain\af2331aa-fed3-417b-91eb-a819ea61cc1e')
CINEMA_DIR = Path(r'C:\Users\99563\.gemini\antigravity\brain\f73cac4e-e020-45f8-8260-4ef35ac584ad')

NAVY = '#002060'
BLUE = '#003399'
TEAL = '#178FA1'
CRIMSON = '#A63C38'
SLATE = '#26384A'
GREEN = '#1E8449'
AMBER = '#C87606'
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


def _rgb_to_u8(rgb: torch.Tensor) -> np.ndarray:
    return (rgb.clamp(0.0, 1.0).detach().cpu().numpy() * 255.0).round().astype(np.uint8)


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
    fs: float = 8.4,
    alpha: float = 0.90,
) -> None:
    ax.text(
        x, y, text, transform=ax.transAxes, ha=ha, va=va,
        fontsize=fs, fontweight='bold', color=tc, linespacing=1.18,
        bbox=dict(boxstyle='round,pad=0.24', facecolor=fc, edgecolor=ec, alpha=alpha),
    )


def _rot_vec_xyzw(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = q[..., :3]
    qw = q[..., 3:4]
    t = 2.0 * np.cross(qv, v)
    return v + qw * t + np.cross(qv, t)


def _project_points(
    pts_w: np.ndarray,
    eye: np.ndarray,
    target: np.ndarray,
    *,
    width: int,
    height: int,
    fov_y_deg: float,
    up: np.ndarray = np.array([0.0, 0.0, 1.0]),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f = target - eye
    f = f / max(np.linalg.norm(f), 1e-9)
    left = np.cross(up, f)
    if np.linalg.norm(left) < 1e-6:
        left = np.cross(np.array([1.0, 0.0, 0.0]), f)
    left = left / max(np.linalg.norm(left), 1e-9)
    upv = np.cross(f, left)

    d = pts_w - eye[None, :]
    depth = d @ f
    right_c = -(d @ left)
    up_c = d @ upv
    fy = 0.5 * height / math.tan(0.5 * math.radians(fov_y_deg))
    u = 0.5 * width + fy * (right_c / np.maximum(depth, 1e-4))
    v = 0.5 * height - fy * (up_c / np.maximum(depth, 1e-4))
    return u, v, depth


def _photoreal_go2_visuals(graph: Any, atlas: Any) -> tuple[list[LinkVisualSpec], list[MeshVisualSpec]]:
    alu_tid = atlas.texture_id('brushed_aluminum')
    cf_tid = atlas.texture_id('carbon_fiber')
    rub_tid = atlas.texture_id('matte_rubber')

    torso_bid = next(i for i, b in enumerate(graph.bodies) if b.name == 'torso')
    raw_vis = build_robot_visuals_from_graph(graph, include_beams=False)
    g_vis: list[LinkVisualSpec] = []
    for v in raw_vis:
        if v.body_id == torso_bid and v.shape == 'box' and v.material == PBR_PALETTE['white_shell']:
            continue
        if v.material == PBR_PALETTE['white_shell']:
            v.material = v.material.with_texture(alu_tid, uv_scale=(2.0, 2.0), normal_strength=0.6)
        elif v.material == PBR_PALETTE['rubber']:
            v.material = v.material.with_texture(rub_tid, uv_scale=(3.0, 3.0), normal_strength=0.9)
        g_vis.append(v)

    shell_mesh = make_sculpted_go2_shell_mesh(length=0.40, width=0.118, height=0.096)
    m_cf = PbrMaterial((1.0, 1.0, 1.0)).with_texture(cf_tid, uv_scale=(1.8, 1.8), normal_strength=1.25)
    mesh_vis = [
        MeshVisualSpec.for_body(torso_bid, shell_mesh, m_cf, local_pos=(0.0, 0.0, 0.015), seg_id=torso_bid + 1),
    ]
    return g_vis, mesh_vis


def _build_visuals_with_beams(g: Any, x_states: torch.Tensor) -> list[LinkVisualSpec]:
    """Attach Cosserat/geometric-stiffness ribbons cleanly without ROM skip when tree is absent."""
    n_b = len(g.bodies)
    if int(x_states.shape[-2]) <= n_b:
        return []
    saved = [bool(getattr(rg, 'enabled', False)) for rg in getattr(g, 'rom_groups', ())]
    try:
        for rg in getattr(g, 'rom_groups', ()):
            rg.enabled = False
        return _beam_ribbons(g, tree=None, max_segments=8, material=PBR_PALETTE['spring_steel'])
    finally:
        for rg, prev in zip(getattr(g, 'rom_groups', ()), saved):
            rg.enabled = prev


# ---------------------------------------------------------------------------
# Slide 4 Visual Cards (Physics Fidelity + Multiphysics Contact + Co-Design)
# ---------------------------------------------------------------------------
def build_s4_c1_real_utm_bench(out_path: Path) -> None:
    utm_p = ROOT / 'runs' / 'utm_validation' / 'utm_scene_side_by_side_preview.png'
    b126_p = ROOT / 'runs' / 'bench_exp126_128' / 'bench_126_128_real_vs_sim_3mode_sheet.png'

    img_utm_rig = _crop_frac(utm_p, 0.0, 0.0, 1.0, 0.535)
    img_utm_f = _crop_frac(utm_p, 0.0, 0.540, 0.495, 1.0)
    img_utm_k = _crop_frac(utm_p, 0.500, 0.540, 1.0, 1.0)
    img_exp128 = _crop_frac(b126_p, 0.0, 0.005, 1.0, 0.342)

    fig = plt.figure(figsize=(8.0, 5.6), dpi=150, facecolor=WHITE)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.12, 0.88, 1.00], hspace=0.06, wspace=0.04, left=0.015, right=0.985, top=0.985, bottom=0.015)

    ax_top = fig.add_subplot(gs[0, :])
    _style_panel_ax(ax_top, img_utm_rig, NAVY, lw=1.6)
    _add_pill(ax_top, '真机万能试验机 45.0 mm 轴向压载对照 (42.7 N vs 42.7 N)', x=0.5, y=0.95, ha='center', fc=NAVY, fs=8.3)

    ax_fl = fig.add_subplot(gs[1, 0])
    _style_panel_ax(ax_fl, img_utm_f, TEAL, lw=1.2)
    ax_kr = fig.add_subplot(gs[1, 1])
    _style_panel_ax(ax_kr, img_utm_k, TEAL, lw=1.2)

    ax_bot = fig.add_subplot(gs[2, :])
    _style_panel_ax(ax_bot, img_exp128, BLUE, lw=1.6)
    _add_pill(ax_bot, '光学平台双拉绳大变形：实测 36.8 mm vs 仿真 37.2 mm', x=0.5, y=0.04, ha='center', va='bottom', fc=BLUE, fs=8.0)

    fig.savefig(out_path, dpi=150, facecolor=WHITE)
    plt.close(fig)


def build_s4_c2_multiphysics_contact(out_path: Path) -> None:
    sand_p = CINEMA_DIR / 'serpworm_full_bearing_sand_closeup.png'
    sqz_p = CINEMA_DIR / 'serpworm_deformable_squeeze_keyframes.png'
    sponge_p = CINEMA_DIR / 'phase8_multiphysics_3dgs_tactile_showcase.png'

    img_sand = _crop_frac(sand_p, 0.02, 0.04, 0.98, 0.96)
    img_sqz = _crop_frac(sqz_p, 0.668, 0.502, 0.998, 0.996)
    # Crop strictly below dark corner title banner in Phase 8 bottom-left panel
    img_sponge = _crop_frac(sponge_p, 0.0, 0.565, 0.498, 0.998)

    fig = plt.figure(figsize=(8.0, 5.6), dpi=150, facecolor=WHITE)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.22, 1.00], hspace=0.055, wspace=0.045, left=0.015, right=0.985, top=0.985, bottom=0.015)

    ax_top = fig.add_subplot(gs[0, :])
    _style_panel_ax(ax_top, img_sand, NAVY, lw=1.7)
    _add_pill(ax_top, '32万颗粒 MPM 颗粒沙槽承重误差 0.74% (Bekker 沉陷 R²=0.981)', x=0.02, y=0.95, fc=NAVY, fs=8.5)

    ax_bl = fig.add_subplot(gs[1, 0])
    _style_panel_ax(ax_bl, img_sqz, TEAL, lw=1.5)
    _add_pill(ax_bl, '刚柔本体挤压弹性体墙与织物帘', x=0.03, y=0.95, fc=TEAL, fs=8.0)

    ax_br = fig.add_subplot(gs[1, 1])
    _style_panel_ax(ax_br, img_sponge, BLUE, lw=1.5)
    _add_pill(ax_br, 'ANP ν=0.49 抗锁定 84.3% | VF+EE 防穿透', x=0.03, y=0.95, fc=BLUE, fs=7.9)

    fig.savefig(out_path, dpi=150, facecolor=WHITE)
    plt.close(fig)


def build_s4_c3_codesign_and_zoo(out_path: Path) -> None:
    race_p = CINEMA_DIR / 'serpworm_codesign_race_keyframes.png'
    p7_p = CINEMA_DIR / 'phase7_photoreal_mesh_pbr.png'
    spine_p = CINEMA_DIR / 'quadruped_flex_spine_hero.png'

    img_race_0 = _crop_frac(race_p, 0.002, 0.005, 0.331, 0.495)
    img_race_1 = _crop_frac(race_p, 0.669, 0.505, 0.998, 0.995)
    img_race_pair = np.concatenate([img_race_0, img_race_1], axis=1)

    img_go2 = _crop_frac(p7_p, 0.502, 0.075, 0.998, 0.498)
    img_spine = _crop_frac(spine_p, 0.04, 0.04, 0.96, 0.96)

    fig = plt.figure(figsize=(8.0, 5.6), dpi=150, facecolor=WHITE)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.00], hspace=0.055, wspace=0.045, left=0.015, right=0.985, top=0.985, bottom=0.015)

    ax_top = fig.add_subplot(gs[0, :])
    _style_panel_ax(ax_top, img_race_pair, AMBER, lw=1.7)
    _add_pill(ax_top, '可微伴随反演本体参数：香槟金协同构型沙地提速 +332.9%，能耗 -92.0%', x=0.5, y=0.95, ha='center', fc=NAVY, fs=8.3)

    ax_bl = fig.add_subplot(gs[1, 0])
    _style_panel_ax(ax_bl, img_go2, TEAL, lw=1.5)
    _add_pill(ax_bl, '碳纤 Go2 攀爬与全GPU 41,271 步/秒', x=0.03, y=0.95, fc=TEAL, fs=8.0)

    ax_br = fig.add_subplot(gs[1, 1])
    _style_panel_ax(ax_br, img_spine, BLUE, lw=1.5)
    _add_pill(ax_br, '柔性脊柱四足双向强耦合统一内核', x=0.03, y=0.95, fc=BLUE, fs=8.0)

    fig.savefig(out_path, dpi=150, facecolor=WHITE)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Slide 5 Visual Cards (Dynamics Priors & State Inversion -> Adaptation)
# ---------------------------------------------------------------------------
def build_s5_c1_physics_prior_zeroshot(p5: dict[str, Any], out_path: Path) -> None:
    modes_p = ROOT / 'runs' / 'ppt_assets' / 'serpworm_v3_modes_3d_preview.png'
    v1_n7_p = DATA_DIR / 'visual_cards' / 's5_c1_multimorph_zeroshot.png'
    spine_p = CINEMA_DIR / 'quadruped_flex_spine_hero.png'
    s2s_p = CINEMA_DIR / 'go2_sim2sim_mujoco_keyframes.png'

    img_modes = _crop_frac(modes_p, 0.0, 0.14, 0.94, 0.92)
    img_n7 = _crop_frac(v1_n7_p, 0.506, 0.072, 0.992, 0.492)
    img_spine = _crop_frac(spine_p, 0.04, 0.05, 0.96, 0.95)
    img_s2s = _crop_frac(s2s_p, 0.252, 0.115, 0.498, 0.495)

    n7_spd = p5['cross_morphology_eval']['serpworm_N7']['mean_v_arc_m_s'] * 1000.0
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.6), dpi=150)
    fig.subplots_adjust(left=0.015, right=0.985, top=0.985, bottom=0.015, hspace=0.05, wspace=0.04)

    items = [
        (axes[0, 0], img_modes, 'CAD 三模态步态协同生成', NAVY),
        (axes[0, 1], img_n7, f'零样本 7 节 N7 泛化 ({n7_spd:.1f} mm/s)', TEAL),
        (axes[1, 0], img_spine, '柔脊图编码 + Z2 等变 (0.74→0.0)', BLUE),
        (axes[1, 1], img_s2s, 'FlexGraph → MuJoCo 零样本 1.05 m/s', GREEN),
    ]
    for ax, im, lbl, col in items:
        _style_panel_ax(ax, im, col, lw=1.6)
        _add_pill(ax, lbl, x=0.03, y=0.95, fc=col, fs=7.9)

    fig.savefig(out_path, dpi=150, facecolor=WHITE)
    plt.close(fig)


def build_s5_c2_dynamics_phase_transition(out_path: Path) -> None:
    st2_p = ROOT / 'runs' / 'thesis_assets' / 'integrated_mission' / 'keyframes' / 'stage_2_clean.png'
    pipe_p = ROOT / 'runs' / 'demos' / 'pipe_phase_transition_preview.png'
    fig3_p = ROOT / 'runs' / 'paper_figures' / 'fig3_autonomous_phase_transition.png'

    img_st2 = _crop_frac(st2_p, 0.02, 0.06, 0.98, 0.96)
    img_pipe = _crop_frac(pipe_p, 0.14, 0.24, 0.92, 0.88)
    img_fig3d = _crop_frac(fig3_p, 0.022, 0.735, 0.992, 0.992)

    fig = plt.figure(figsize=(8.0, 5.6), dpi=150, facecolor=WHITE)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.12, 1.00], hspace=0.065, wspace=0.045, left=0.015, right=0.985, top=0.985, bottom=0.015)

    ax_tl = fig.add_subplot(gs[0, 0])
    _style_panel_ax(ax_tl, img_st2, NAVY, lw=1.5)
    _add_pill(ax_tl, '工业透明弯管挤压实况穿越', x=0.03, y=0.95, fc=NAVY, fs=8.0)

    ax_tr = fig.add_subplot(gs[0, 1])
    _style_panel_ax(ax_tr, img_pipe, TEAL, lw=1.5)
    _add_pill(ax_tr, '狭管自主切换零滑移纯蠕动 (偏航 -40.5%)', x=0.03, y=0.95, fc=TEAL, fs=7.8)

    ax_bot = fig.add_subplot(gs[1, :])
    _style_panel_ax(ax_bot, img_fig3d, GREEN, lw=1.7)
    _add_pill(ax_bot, '纯本体阻力反演 r=0.966 | 撞壁力骤降 -89.6% (4.72→0.49 N) | 位移 +117%', x=0.5, y=0.98, ha='center', fc=GREEN, fs=7.9)

    fig.savefig(out_path, dpi=150, facecolor=WHITE)
    plt.close(fig)


def build_s5_c3_go2_photoreal_disturb(p5: dict[str, Any], out_path: Path, device: str = 'cuda') -> None:
    from flexgraph.lab.fast_ppo import AsymmetricActorCritic

    ckpt = torch.load(ROOT / 'runs' / 'go2_rough_terrain' / 'go2_rough_terrain_policy.pt', map_location=device, weights_only=False)
    model = AsymmetricActorCritic(
        obs_dim=int(ckpt['obs_dim']),
        critic_obs_dim=int(ckpt['critic_obs_dim']),
        action_dim=int(ckpt['action_dim']),
        actor_hidden_dims=tuple(ckpt['actor_hidden_dims']),
        critic_hidden_dims=tuple(ckpt['critic_hidden_dims']),
        activation=str(ckpt['activation']),
        normalize_obs=True,
    ).to(device)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model.eval()

    cfg = Go2RoughTerrainCfg(
        num_envs=4, episode_length_s=8.0, curriculum_enabled=False,
        randomize_spawn=False, obs_noise=False, device=device, seed=2026,
    )
    env = Go2RoughTerrainEnv(cfg)
    _orig_step = env.world.step
    env.world.step = lambda *a, **kw: _orig_step(*a, **{**kw, 'use_external_forces': True})
    env.set_terrain_levels(torch.tensor([1, 2, 3, 4], device=device, dtype=torch.long))
    env.reset(randomize_pose=False)
    env.set_commands(0.75, 0.0, 0.0)

    with torch.no_grad():
        for step in range(145):
            if step == 105:
                env.world.qd[1, 4] += 0.90
            if 115 <= step:
                env.world.body_wrench_ext[1, 0, 2] = -34.3
            act = model.act_inference(env.obs_buf)
            env.step_inplace(act)
            env.set_commands(0.75, 0.0, 0.0)

    bx = env.world.x.float()
    base_pos = bx[:, 0, :3]
    eyes = base_pos + torch.tensor([-0.92, -0.92, 0.56], device=device)
    targets = base_pos + torch.tensor([0.18, 0.0, -0.02], device=device)
    cp = look_at_pose(eyes, targets, device=device)

    atlas = build_default_texture_atlas(size=256)
    h_day = make_outdoor_daylight_hdri(width=256, height=128, sun_azimuth_deg=38.0, sun_elevation_deg=44.0, intensity=1.12)
    g_vis, mesh_vis = _photoreal_go2_visuals(env.graph, atlas)
    cfg_cam = PbrCameraCfg.photoreal(
        640, 400, fov_y_deg=38.0, sun_azimuth_deg=38.0, sun_elevation_deg=44.0,
        sun_intensity=3.1, fill_intensity=0.20, ambient_scale=0.60, exposure=0.95,
        fog_density=0.004, indirect_bounces=1, gi_samples=4, gi_intensity=0.80,
    )
    cam = create_pbr_camera(
        cfg_cam, g_vis, backend='auto', mesh_visuals=mesh_vis, texture_atlas=atlas, hdri=h_day,
        mesh=env.bvh, batch=4, device=device,
    )
    try:
        res = cam.render(bx, cp)
        imgs = [_rgb_to_u8(res.rgb[i]) for i in range(4)]

        b1 = base_pos[1].detach().cpu().numpy()
        u_push, v_push, _ = _project_points(
            np.stack([b1 + np.array([0.0, -0.35, 0.06]), b1 + np.array([0.0, -0.04, 0.06])]),
            eyes[1].detach().cpu().numpy(), targets[1].detach().cpu().numpy(),
            width=640, height=400, fov_y_deg=38.0,
        )
    finally:
        cam.close()
    del cam, env

    stages = {s['stage_name']: s for s in p5['go2_adaptation']['terrain_5stage']}
    ood = p5['go2_adaptation']['ood_disturbance_L2']
    ab = p5['disturbance_ablation']['flexspine_crawler']['low_friction']
    low_gain = 100.0 * (ab['full_him_dreamwaq']['mean_v_arc_m_s'] - ab['ablate_no_history']['mean_v_arc_m_s']) / ab['ablate_no_history']['mean_v_arc_m_s']
    tags = [
        (f"L1 斜坡 ({stages['slopes']['mean_dist_m']:.2f}m | 100%存活)", NAVY),
        ('L2 乱石 (+0.9m/s侧推 & -34.3N负载)', CRIMSON),
        (f"L3 阶梯 ({stages['stairs']['mean_dist_m']:.2f}m | 100%存活)", TEAL),
        (f"L4 窄桥 ({stages['narrow_bridge']['mean_dist_m']:.2f}m | 100%存活)", GREEN),
    ]

    fig = plt.figure(figsize=(8.0, 5.6), dpi=150, facecolor=WHITE)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.44], hspace=0.08, wspace=0.04, left=0.06, right=0.985, top=0.985, bottom=0.115)
    axes_img = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    for i, (ax, im, (lbl, col)) in enumerate(zip(axes_img, imgs, tags)):
        _style_panel_ax(ax, im, col, lw=1.7)
        _add_pill(ax, lbl, x=0.03, y=0.95, fc=col, fs=7.9)
        if i == 1:
            ax.annotate(
                '侧推+负载', xy=(float(u_push[1]), float(v_push[1])), xytext=(float(u_push[0]) - 20, float(v_push[0]) + 15),
                fontsize=7.9, fontweight='bold', color=WHITE,
                bbox=dict(boxstyle='round,pad=0.18', facecolor=CRIMSON, edgecolor='none'),
                arrowprops=dict(arrowstyle='-|>', color=CRIMSON, lw=2.5, mutation_scale=15),
            )

    ax_sp = fig.add_subplot(gs[2, :])
    t_s = np.array(ood['t_s'])
    ax_sp.axvspan(4.0, 6.0, color='#FDECEC', alpha=0.8)
    ax_sp.axvline(2.0, color=CRIMSON, ls='--', lw=1.2)
    ax_sp.plot(t_s, ood['cmd_vx'], '--', color=NAVY, lw=1.2, label='指令')
    ax_sp.plot(t_s, ood['actual_vx'], '-', color=TEAL, lw=1.6, label='实测 vx')
    ax_sp.plot(t_s, ood['abs_vy'], '-', color=AMBER, lw=1.2, label='|vy| 扰动')
    ax_sp.set_xlim(0, 8.0)
    ax_sp.set_ylim(0, 1.30)
    ax_sp.set_xlabel(
        f"L2 乱石 0~8s 恢复：{ood['lateral_recovery_ms']:.0f}ms 收敛 | 低摩擦动力学历史推断 +{low_gain:.1f}% | 双失效 100% 存活",
        fontsize=8.0, fontweight='bold', color=NAVY,
    )
    ax_sp.set_yticks([0.0, 0.7, 1.1])
    ax_sp.tick_params(labelsize=7.5)
    ax_sp.grid(True, alpha=0.2)
    ax_sp.legend(loc='upper right', fontsize=7.0, ncol=3, frameon=True)
    fig.savefig(out_path, dpi=150, facecolor=WHITE)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Slide 6 Visual Cards (Multi-Modal Torque/GRF + Online SysID + World Model)
# ---------------------------------------------------------------------------
def build_s6_c1_go2_slope_multimodal(p6: dict[str, Any], out_path: Path, device: str = 'cuda') -> None:
    g = build_go2_rigid_quadruped_graph(foot_mu=0.65)
    w = ComposableSDFWorld(primitives=[HeightFieldSDF(slope_x=0.06, slope_y=0.03)])
    dt, T, sub = 0.005, 10, 2
    s_gt = FeatherstoneDiffGpuSolver(g, w, batch=1, dt=dt, pgs_iters=8, dtype=torch.float32)
    st0 = s_gt.initial_state(settle_steps=6)
    qd0 = st0.qd.clone()
    qd0[:, 3] = 1.05
    qd0[:, 4] = 0.55
    st0 = DiffFeatherstoneState(q=st0.q.clone(), qd=qd0)

    t_grid = torch.arange(T, device=device, dtype=torch.float32) * (sub * dt)
    tgt = s_gt.act_default[None, None, :].repeat(1, T, 1)
    for leg in range(4):
        ph = 0.5 * math.pi * leg
        tgt[0, :, leg * 3 + 0] += 0.14 * torch.sin(2.0 * math.pi * 3.0 * t_grid + ph)
        tgt[0, :, leg * 3 + 1] += 0.25 * torch.sin(2.0 * math.pi * 3.0 * t_grid + ph)
        tgt[0, :, leg * 3 + 2] -= 0.28 * torch.cos(2.0 * math.pi * 3.0 * t_grid + ph)

    true_p = p6['p6b_torque_sysid_slope']['adv_high_m_low_mu']['true']
    dp = torch.tensor([true_p], device=device, dtype=torch.float32)
    with torch.no_grad():
        q_tr, qd_tr, _ = s_gt.rollout_diff(st0, tgt, dp, substeps_per_step=sub)
        grf = compute_differentiable_grf(s_gt, q_tr, qd_tr, dp, q0=st0.q, qd0=st0.qd, substeps_per_step=sub)
        bx_tr, _ = s_gt.fk_diff(q_tr, qd_tr)

    k_frame = 5
    bx = bx_tr[:, k_frame]
    base_p = bx[0, 0, :3].detach().cpu().numpy()
    eye = base_p + np.array([0.78, -0.82, 0.42], dtype=np.float32)
    target = base_p + np.array([0.04, 0.0, -0.06], dtype=np.float32)
    cp = look_at_pose(eye, target, device=device)

    atlas = build_default_texture_atlas(size=256)
    h_day = make_outdoor_daylight_hdri(width=256, height=128, sun_azimuth_deg=38.0, sun_elevation_deg=42.0, intensity=1.15)
    g_vis, mesh_vis = _photoreal_go2_visuals(g, atlas)
    # Level concrete reference curb in background so terrain incline reads immediately
    conc_tid = atlas.texture_id('architectural_concrete')
    curb_m = make_beveled_box_mesh((0.55, 0.06, 0.04), bevel=0.005, segments=2, uv_scale=2.0, name='level_curb')
    m_conc = PbrMaterial((0.92, 0.92, 0.92)).with_texture(conc_tid, uv_scale=(1.5, 1.5), normal_strength=0.9)
    curb_z = float(0.06 * (base_p[0] + 0.1) + 0.03 * (base_p[1] + 0.42) + 0.015)
    mesh_vis.append(MeshVisualSpec.static(curb_m, m_conc, world_pos=(float(base_p[0] + 0.1), float(base_p[1] + 0.42), curb_z), seg_id=501))

    cfg = PbrCameraCfg.photoreal(
        700, 560, fov_y_deg=36.0, sun_azimuth_deg=38.0, sun_elevation_deg=42.0,
        sun_intensity=3.2, fill_intensity=0.20, ambient_scale=0.60, exposure=0.95,
        fog_density=0.004, indirect_bounces=1, gi_samples=4, gi_intensity=0.80,
    )
    cam = create_pbr_camera(
        cfg, g_vis, backend='auto', mesh_visuals=mesh_vis, texture_atlas=atlas, hdri=h_day, world=w, batch=1, device=device,
    )
    try:
        img_go2 = _rgb_to_u8(cam.render(bx, cp).rgb[0])

        calf_ids = [i for i, b in enumerate(g.bodies) if 'calf' in b.name]
        bx_np = bx[0].detach().cpu().numpy()
        q_calf = bx_np[calf_ids, 3:7]
        v_foot_loc = np.broadcast_to(np.array([[0.0, 0.0, -0.213]], dtype=np.float32), (len(calf_ids), 3))
        foot_pts = bx_np[calf_ids, :3] + _rot_vec_xyzw(q_calf, v_foot_loc)
        grf_k = grf[0, k_frame].detach().cpu().numpy()
        grf_dir = grf_k / max(np.linalg.norm(grf_k), 1e-6)
        grf_mag = float(np.linalg.norm(grf_k))

        u_f0, v_f0, _ = _project_points(foot_pts - 0.14 * grf_dir[None, :], eye, target, width=700, height=560, fov_y_deg=36.0)
        u_f1, v_f1, _ = _project_points(foot_pts - 0.015 * grf_dir[None, :], eye, target, width=700, height=560, fov_y_deg=36.0)
        u_j, v_j, _ = _project_points(bx_np[calf_ids, :3], eye, target, width=700, height=560, fov_y_deg=36.0)
    finally:
        cam.close()
    del cam, s_gt

    img_conv = _crop_frac(ROOT / 'benchmarks' / 'results' / 'fig5_shac_vs_ppo_efficiency.png', 0.666, 0.0, 0.996, 0.995)
    lo_m = p6['p6b_torque_sysid_slope']['adv_low_m_high_mu']['modes']
    hi_m = p6['p6b_torque_sysid_slope']['adv_high_m_low_mu']['modes']

    fig = plt.figure(figsize=(8.0, 5.6), dpi=150, facecolor=WHITE)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.14], width_ratios=[1.36, 1.00], hspace=0.04, wspace=0.03, left=0.015, right=0.985, top=0.985, bottom=0.02)

    ax_l = fig.add_subplot(gs[0, 0])
    _style_panel_ax(ax_l, img_go2, NAVY, lw=1.6)
    for k in range(len(u_f0)):
        ax_l.annotate('', xy=(float(u_f1[k]), float(v_f1[k])), xytext=(float(u_f0[k]), float(v_f0[k])), arrowprops=dict(arrowstyle='-|>', color='#DC2626', lw=2.5, mutation_scale=14))
    for k in range(len(u_j)):
        ax_l.add_patch(Circle((float(u_j[k]), float(v_j[k])), radius=13, fill=False, edgecolor='#0EA5E9', lw=2.3))
    _add_pill(ax_l, f'Go2 双向斜坡力-位传感 (ΣGRF={grf_mag:.0f} N)\n红箭=足端反力 GRF  |  蓝环=关节力矩 τ', x=0.03, y=0.96, fc=NAVY, fs=7.8)

    ax_r = fig.add_subplot(gs[0, 1])
    _style_panel_ax(ax_r, img_conv, TEAL, lw=1.4)

    ax_b = fig.add_subplot(gs[1, :])
    ax_b.axis('off')
    ax_b.text(
        0.5, 0.48,
        f"纯运动学简并误差：{lo_m['kinematics_only']['max_err_pct']:.1f}%（低质）/ {hi_m['kinematics_only']['max_err_pct']:.2f}%（高质）  →  "
        f"融合 τ+GRF：{lo_m['tau+grf']['max_err_pct']:.2f}% / {hi_m['tau+grf']['max_err_pct']:.2f}%",
        transform=ax_b.transAxes, ha='center', va='center', fontsize=8.6, fontweight='bold', color=WHITE,
        bbox=dict(boxstyle='round,pad=0.34', facecolor=CRIMSON, edgecolor=NAVY, lw=1.1),
    )

    fig.savefig(out_path, dpi=150, facecolor=WHITE)
    plt.close(fig)


def _build_cnc_gripper_visuals(g: Any, x_ref: torch.Tensor, atlas: Any) -> tuple[list[LinkVisualSpec], list[MeshVisualSpec]]:
    """Industrial CNC brushed-aluminum / carbon / dark-knuckle gripper visuals (no plastic balls)."""
    alu_tid = atlas.texture_id('brushed_aluminum')
    cf_tid = atlas.texture_id('carbon_fiber')
    oak_tid = atlas.texture_id('oak_wood')
    rub_tid = atlas.texture_id('matte_rubber')

    m_alu = PbrMaterial((0.92, 0.94, 0.96), metallic=0.85, roughness=0.28).with_texture(alu_tid, uv_scale=(2.4, 2.4), normal_strength=0.6)
    m_cf = PbrMaterial((0.95, 0.95, 0.95), metallic=0.1, roughness=0.35).with_texture(cf_tid, uv_scale=(2.2, 2.2), normal_strength=1.1)
    m_rub = PbrMaterial((0.12, 0.13, 0.15), metallic=0.0, roughness=0.82).with_texture(rub_tid, uv_scale=(3.5, 3.5), normal_strength=0.9)
    m_dark = PBR_PALETTE['gunmetal']
    m_amber = PBR_PALETTE['amber']

    # Base CNC gantry flange + precision twin chrome guide rods down toward palm
    vis: list[LinkVisualSpec] = [
        LinkVisualSpec.cylinder(0, (0.0, 0.0, 0.010), 0.044, 0.012, m_dark, axis='z'),
        LinkVisualSpec.box(0, (0.0, 0.0, -0.025), (0.024, 0.032, 0.024), m_alu),
        LinkVisualSpec.capsule(0, (0.0, -0.022, -0.005), (0.0, -0.022, -0.088), 0.0045, PBR_PALETTE['stainless']),
        LinkVisualSpec.capsule(0, (0.0, +0.022, -0.005), (0.0, +0.022, -0.088), 0.0045, PBR_PALETTE['stainless']),
        # Precision palm actuation turret + carbon cap + amber lock ring
        LinkVisualSpec.cylinder(1, (0.0, 0.0, 0.004), 0.036, 0.015, m_alu, axis='z'),
        LinkVisualSpec.cylinder(1, (0.0, 0.0, 0.021), 0.030, 0.004, m_cf, axis='z'),
        LinkVisualSpec.cylinder(1, (0.0, 0.0, -0.013), 0.034, 0.003, m_amber, axis='z'),
    ]

    bid = {b.name: i for i, b in enumerate(g.bodies)}
    for f in range(3):
        p0 = bid[f'finger_{f}_ph_0']
        p1 = bid[f'finger_{f}_ph_1']
        # Compact CNC knuckle pivot collars + machined finger housing + tactile rubber fingertip pad
        vis.append(LinkVisualSpec.cylinder(p0, (-0.012, 0.0, 0.0), 0.0075, 0.008, m_dark, axis='y'))
        vis.append(LinkVisualSpec.cylinder(p0, (0.0, 0.0, 0.0), 0.0070, 0.009, m_amber, axis='y'))
        vis.append(LinkVisualSpec.capsule(p0, (-0.008, 0.0, 0.0), (+0.004, 0.0, 0.0), 0.0068, m_alu))
        vis.append(LinkVisualSpec.cylinder(p1, (-0.012, 0.0, 0.0), 0.0065, 0.007, m_dark, axis='y'))
        vis.append(LinkVisualSpec.capsule(p1, (-0.006, 0.0, 0.0), (+0.004, 0.0, 0.0), 0.0065, m_rub))

    # Brushed spring-steel flex ribbons connecting palm -> ph_0 -> ph_1
    vis.extend(_build_visuals_with_beams(g, x_ref))

    # Static oak lab workbench & brushed fixture base beneath gripper
    bench_m = make_beveled_box_mesh((0.20, 0.20, 0.014), bevel=0.005, segments=3, uv_scale=1.6, name='oak_bench')
    plate_m = make_beveled_box_mesh((0.085, 0.085, 0.005), bevel=0.002, segments=2, uv_scale=2.5, name='alu_jig')
    m_oak = PbrMaterial((1.0, 1.0, 1.0)).with_texture(oak_tid, uv_scale=(1.4, 1.4), normal_strength=1.0)
    static_meshes = [
        MeshVisualSpec.static(bench_m, m_oak, world_pos=(0.0, 0.0, 0.014), seg_id=301),
        MeshVisualSpec.static(plate_m, m_alu, world_pos=(0.0, 0.0, 0.033), seg_id=302),
    ]
    return vis, static_meshes


def build_s6_c2_mechanical_gripper_recovery(p6: dict[str, Any], out_path: Path, device: str = 'cuda') -> None:
    c1 = p6['p6c_closed_loop_recovery']['tendon_soft_gripper_diff_mpc']
    g_tf, w_tf = build_archetype('tendon_soft_gripper')
    tip_ids = list(c1['tip_ids'])
    T_ctrl, sub_ctrl = 20, 4
    s_ctrl = FlexGraphDiffGpuSolver(g_tf, w_tf, batch=1, dt=0.002, dtype=torch.float32)
    st0 = s_ctrl.initial_state(settle_steps=10)
    lo = torch.tensor([float(a.min_cmd) for a in g_tf.actuators], device=device, dtype=torch.float32)
    hi = torch.tensor([float(a.max_cmd) for a in g_tf.actuators], device=device, dtype=torch.float32)
    nom_dp = s_ctrl.default_diff_params(requires_grad=False)
    shift_dp = torch.tensor([c1['true_shift']], device=device, dtype=torch.float32)
    est_dp = torch.tensor([c1['est_shift']], device=device, dtype=torch.float32)

    tgt_ref = torch.zeros((1, T_ctrl, s_ctrl.n_actuators), device=device, dtype=torch.float32)
    tgt_ref[0, :, 0] = -0.020
    for a in range(1, s_ctrl.n_actuators):
        tgt_ref[0, :, a] = lo[a] + 0.72 * (hi[a] - lo[a])
    with torch.no_grad():
        x_ref, _, _, _ = s_ctrl.rollout_diff(st0, tgt_ref, nom_dp, substeps_per_step=sub_ctrl)
        target_tip = x_ref[0, -1, tip_ids, :3].clone()

    def _opt(dp_t: torch.Tensor, init_l: torch.Tensor | None = None) -> torch.Tensor:
        logits = (torch.full((1, T_ctrl, s_ctrl.n_actuators), -0.8, device=device, dtype=torch.float32) if init_l is None else init_l.clone()).requires_grad_(True)
        opt = torch.optim.Adam([logits], lr=0.18)
        for _ in range(60):
            opt.zero_grad()
            u = lo[None, None, :] + torch.sigmoid(logits) * (hi - lo)[None, None, :]
            x_tr, _, _, _ = s_ctrl.rollout_diff(st0, u, dp_t, substeps_per_step=sub_ctrl)
            loss = ((x_tr[:, -4:, tip_ids, :3] - target_tip[None, None]) ** 2).mean() * 1e4 + ((u[:, 1:] - u[:, :-1]) ** 2).mean() * 1e-1
            loss.backward()
            torch.nn.utils.clip_grad_norm_([logits], 5.0)
            opt.step()
        return logits.detach()

    l_nom = _opt(nom_dp)
    l_upd = _opt(est_dp, init_l=l_nom)
    with torch.no_grad():
        u_nom = lo[None, None, :] + torch.sigmoid(l_nom) * (hi - lo)[None, None, :]
        u_upd = lo[None, None, :] + torch.sigmoid(l_upd) * (hi - lo)[None, None, :]
        x_mis, _, _, _ = s_ctrl.rollout_diff(st0, u_nom, shift_dp, substeps_per_step=sub_ctrl)
        x_rec, _, _, _ = s_ctrl.rollout_diff(st0, u_upd, shift_dp, substeps_per_step=sub_ctrl)

    atlas = build_default_texture_atlas(size=256)
    h_studio = make_studio_softbox_hdri(width=256, height=128, intensity=1.22)
    vis, static_meshes = _build_cnc_gripper_visuals(g_tf, x_mis, atlas)

    # Compact glowing emerald target markers anchored to fixed gantry_base (body 0)
    gantry_rest = np.asarray(g_tf.bodies[0].rest_pose_7d[:3], dtype=np.float64)
    tgt_mat = PbrMaterial((0.06, 0.88, 0.42), metallic=0.15, roughness=0.25, emissive=0.55)
    for k in range(target_tip.shape[0]):
        rel = tuple(float(v) for v in (target_tip[k].detach().cpu().numpy() - gantry_rest))
        vis.append(LinkVisualSpec.sphere(0, rel, 0.0082, tgt_mat, name=f'target_{k}'))

    cfg = PbrCameraCfg.photoreal(
        460, 620, fov_y_deg=34.0, sun_azimuth_deg=42.0, sun_elevation_deg=48.0,
        sun_intensity=2.9, fill_intensity=0.20, ambient_scale=0.62, exposure=0.95,
        fog_density=0.0, indirect_bounces=1, gi_samples=4, gi_intensity=0.85,
    )
    cp = look_at_pose((0.05, -0.37, 0.24), (0.0, 0.0, 0.14), device=device)
    cam = create_pbr_camera(
        cfg, vis, backend='auto', mesh_visuals=static_meshes, texture_atlas=atlas, hdri=h_studio,
        world=w_tf, batch=1, device=device,
    )
    try:
        img_mis = _rgb_to_u8(cam.render(x_mis[:, -1].float(), cp).rgb[0])
        img_rec = _rgb_to_u8(cam.render(x_rec[:, -1].float(), cp).rgb[0])
    finally:
        cam.close()
    del cam, s_ctrl

    img_shac = _crop_frac(ROOT / 'benchmarks' / 'results' / 'fig5_shac_vs_ppo_efficiency.png', 0.334, 0.0, 0.662, 0.995)

    fig = plt.figure(figsize=(8.0, 5.6), dpi=150, facecolor=WHITE)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.12], wspace=0.035, left=0.015, right=0.985, top=0.985, bottom=0.02)

    for ax, im, hdr, sub, col in (
        (fig.add_subplot(gs[0, 0]), img_mis, f"失配不更新：{c1['mismatched_no_update_mm']:.2f} mm", '欠弯 3.27× 劣化', CRIMSON),
        (fig.add_subplot(gs[0, 1]), img_rec, f"在线更新后：{c1['recovered_after_update_mm']:.2f} mm", f"恢复 {c1['error_reduction_pct']:.1f}% (逼近 Oracle)", GREEN),
    ):
        _style_panel_ax(ax, im, col, lw=2.0)
        _add_pill(ax, f'{hdr}\n{sub}', x=0.5, y=0.97, ha='center', fc=col, fs=7.8)
        _add_pill(ax, '绿点=目标指尖', x=0.04, y=0.03, ha='left', va='bottom', fc=WHITE, ec=GREEN, tc=GREEN, fs=7.2)

    ax_shac = fig.add_subplot(gs[0, 2])
    _style_panel_ax(ax_shac, img_shac, NAVY, lw=1.5)
    _add_pill(ax_shac, '可微动力学梯度\nSHAC 墙钟提速 5.8×', x=0.56, y=0.33, ha='center', va='center', fc=NAVY, fs=7.7)

    fig.savefig(out_path, dpi=150, facecolor=WHITE)
    plt.close(fig)


def build_s6_c3_world_model_forecast(p6: dict[str, Any], out_path: Path) -> None:
    oil_p = ROOT / 'runs' / 'thesis_assets' / 'realistic_field' / 'keyframes' / '04_oil_slick_bend90_clean.png'
    st4_p = ROOT / 'runs' / 'thesis_assets' / 'integrated_mission' / 'keyframes' / 'stage_4_clean.png'
    fwm_p = ROOT / 'runs' / 'flexwm_1s_bench' / 'flexwm_1s_prediction_eval.png'

    img_oil = _crop_frac(oil_p, 0.04, 0.08, 0.96, 0.96)
    img_st4 = _crop_frac(st4_p, 0.04, 0.06, 0.98, 0.96)
    img_fwm_d = _crop_frac(fwm_p, 0.498, 0.534, 0.994, 0.994)

    sw_x = p6['p6a_rigid_flex_sysid']['flexspine_crawler']['heldout_err_reduction_x']
    tf_x = p6['p6a_rigid_flex_sysid']['tendon_soft_gripper']['heldout_err_reduction_x']

    fig = plt.figure(figsize=(8.0, 5.6), dpi=150, facecolor=WHITE)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.02, 1.08], hspace=0.065, wspace=0.045, left=0.015, right=0.985, top=0.985, bottom=0.015)

    ax_tl = fig.add_subplot(gs[0, 0])
    _style_panel_ax(ax_tl, img_oil, NAVY, lw=1.5)
    _add_pill(ax_tl, '90° 油滑弯管实时轨迹与摩擦突变', x=0.03, y=0.95, fc=NAVY, fs=7.8)

    ax_tr = fig.add_subplot(gs[0, 1])
    _style_panel_ax(ax_tr, img_st4, TEAL, lw=1.5)
    _add_pill(ax_tr, '工业直角方管在线状态监控', x=0.03, y=0.95, fc=TEAL, fs=7.8)

    ax_bot = fig.add_subplot(gs[1, :])
    _style_panel_ax(ax_bot, img_fwm_d, BLUE, lw=1.7)
    _add_pill(
        ax_bot,
        f'未见轨迹降 {sw_x:.1f}~{tf_x:.1f}× (0.02mm)\n0.81ms 前瞻 1.0s 预警 (Cos=0.974)',
        x=0.975, y=0.88, ha='right', va='top', fc=NAVY, fs=7.8,
    )

    fig.savefig(out_path, dpi=150, facecolor=WHITE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--only', default='', help='Comma-separated prefix filter')
    args = parser.parse_args()
    only_tags = [t.strip() for t in args.only.split(',') if t.strip()]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    p5 = json.loads((DATA_DIR / 'p5_online_adaptation_results.json').read_text(encoding='utf-8'))
    p6 = json.loads((DATA_DIR / 'p6_online_dynamics_results.json').read_text(encoding='utf-8'))

    tasks = [
        ('s4_c1_real_utm_bench.png', lambda p: build_s4_c1_real_utm_bench(p)),
        ('s4_c2_multiphysics_contact.png', lambda p: build_s4_c2_multiphysics_contact(p)),
        ('s4_c3_codesign_and_zoo.png', lambda p: build_s4_c3_codesign_and_zoo(p)),
        ('s5_c1_physics_prior_zeroshot.png', lambda p: build_s5_c1_physics_prior_zeroshot(p5, p)),
        ('s5_c2_dynamics_phase_transition.png', lambda p: build_s5_c2_dynamics_phase_transition(p)),
        ('s5_c3_go2_photoreal_disturb.png', lambda p: build_s5_c3_go2_photoreal_disturb(p5, p, device=device)),
        ('s6_c1_go2_slope_multimodal.png', lambda p: build_s6_c1_go2_slope_multimodal(p6, p, device=device)),
        ('s6_c2_mechanical_gripper_recovery.png', lambda p: build_s6_c2_mechanical_gripper_recovery(p6, p, device=device)),
        ('s6_c3_world_model_forecast.png', lambda p: build_s6_c3_world_model_forecast(p6, p)),
    ]
    for fname, fn in tasks:
        if only_tags and not any(fname.startswith(t) for t in only_tags):
            continue
        out_p = OUT_DIR / fname
        fn(out_p)
        shutil.copy2(out_p, ARTIFACT_DIR / f'v2_{fname}')
        print(f'[Rendered v2] {out_p} -> artifacts/v2_{fname}', flush=True)


if __name__ == '__main__':
    main()
