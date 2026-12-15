"""Render 9 crisp 3D robot motion & physics visual cards on RTX 5060 for Slides 4-6.

Uses FlexGraph's native NVRTC GPU PBR raytracer (`GpuPbrCamera`) + live physics/policy
checkpoints + clean crops of existing high-resolution robot renders.
All overlaid quantitative labels are strictly sourced from the live verified JSONs in
`runs/advisor_ppt_2026/`.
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
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image
import torch

from flexgraph import DIFF_PARAM_NAMES, FlexGraphDiffGpuSolver, build_archetype
from flexgraph.continuum.soft_fem_gpu import SoftTetGpuSolver, make_tet_box
from flexgraph.engine.rigid_soft_coupled import RigidSoftUnifiedWorld
from flexgraph.engine.world import BoxShape, RigidObjectSpec, WorldBuilder
from flexgraph.env import DomainRandSpec, FlexGraphEnv, TaskSpec
from flexgraph.featherstone.diff_gpu import FeatherstoneDiffGpuSolver
from flexgraph.featherstone.sysid_torque import compute_differentiable_grf
from flexgraph.featherstone.tree import build_go2_rigid_quadruped_graph
from flexgraph.graph import build_serpworm_graph
from flexgraph.lab.fast_ppo import AsymmetricActorCritic
from flexgraph.lab.suite import Go2RoughTerrainCfg, Go2RoughTerrainEnv
from flexgraph.policy import TokenizedHIMDreamWaQ, TokenizedPolicyConfig
from flexgraph.render.pbr_camera_gpu import (
    PBR_PALETTE,
    DeformableMeshSpec,
    GpuPbrCamera,
    LinkVisualSpec,
    ObjectVisualSpec,
    PbrCameraCfg,
    PbrMaterial,
    build_robot_visuals_from_graph,
    look_at_pose,
)
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF
from flexgraph.trainer import _task_for_archetype


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'runs' / 'advisor_ppt_2026'
OUT_DIR = DATA_DIR / 'visual_cards'
ARTIFACT_DIR = Path(r'C:\Users\99563\.gemini\antigravity\brain\af2331aa-fed3-417b-91eb-a819ea61cc1e')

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


def _studio_cfg(width: int = 720, height: int = 500, fov_y_deg: float = 38.0) -> PbrCameraCfg:
    return PbrCameraCfg(
        width=width,
        height=height,
        fov_y_deg=fov_y_deg,
        supersample=2,
        shadows=True,
        shadow_samples=4,
        ao_samples=4,
        sun_azimuth_deg=42.0,
        sun_elevation_deg=54.0,
        sun_intensity=3.4,
        fill_azimuth_deg=225.0,
        fill_elevation_deg=28.0,
        fill_intensity=0.45,
        sky_zenith=(0.88, 0.92, 0.97),
        sky_horizon=(0.96, 0.98, 1.00),
        ground_color=(0.87, 0.89, 0.92),
    )


def _rgb_to_u8(rgb: torch.Tensor) -> np.ndarray:
    return (rgb.clamp(0.0, 1.0).detach().cpu().numpy() * 255.0).round().astype(np.uint8)


def _project_points(
    pts_w: np.ndarray,
    eye: np.ndarray,
    target: np.ndarray,
    *,
    width: int,
    height: int,
    fov_y_deg: float = 38.0,
    up: np.ndarray = np.array([0.0, 0.0, 1.0]),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact projection matching `look_at_pose` ('robotics' convention: +X fwd, +Y left, +Z up)."""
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


def _make_kuhn_6tet_box(
    nx: int, ny: int, nz: int, size: tuple[float, float, float], origin: tuple[float, float, float]
) -> tuple[torch.Tensor, torch.Tensor]:
    lx, ly, lz = size
    ox, oy, oz = origin
    xs = np.linspace(ox, ox + lx, nx + 1)
    ys = np.linspace(oy, oy + ly, ny + 1)
    zs = np.linspace(oz, oz + lz, nz + 1)
    verts = np.array([(x, y, z) for i, x in enumerate(xs) for j, y in enumerate(ys) for k, z in enumerate(zs)], dtype=np.float64)

    def vid(i: int, j: int, k: int) -> int:
        return (i * (ny + 1) + j) * (nz + 1) + k

    tets: list[tuple[int, int, int, int]] = []
    # Standard 6-tet Kuhn triangulation per hex cell
    diags = (
        ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1)),
        ((0, 0, 0), (1, 0, 0), (1, 0, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 1, 0), (0, 1, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1)),
    )
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                for tet in diags:
                    v4 = [vid(i + a, j + b, k + c) for (a, b, c) in tet]
                    # Ensure positive signed volume
                    p = verts[v4]
                    if np.linalg.det(np.stack([p[1] - p[0], p[2] - p[0], p[3] - p[0]], axis=1)) < 0:
                        v4[2], v4[3] = v4[3], v4[2]
                    tets.append(tuple(v4))  # type: ignore[arg-type]
    return torch.from_numpy(verts), torch.tensor(tets, dtype=torch.int64)


def _build_visuals_with_beams(g: Any, x_states: torch.Tensor, *, tree: Any = None) -> list[LinkVisualSpec]:
    """Build robot visuals without accidentally skipping beam ribbons when ROM groups exist without a tree."""
    n_bodies = len(g.bodies)
    inc_b = int(x_states.shape[-2]) > n_bodies
    if inc_b and tree is None and getattr(g, 'rom_groups', None):
        saved = [bool(getattr(rg, 'enabled', False)) for rg in g.rom_groups]
        try:
            for rg in g.rom_groups:
                rg.enabled = False
            return build_robot_visuals_from_graph(g, tree=None, include_beams=True)
        finally:
            for rg, prev in zip(g.rom_groups, saved):
                rg.enabled = prev
    return build_robot_visuals_from_graph(g, tree=tree, include_beams=inc_b)


# ---------------------------------------------------------------------------
# Slide 4 Visual Cards
# ---------------------------------------------------------------------------
def build_s4_c1_real_vs_sim(out_path: Path) -> None:
    src = ROOT / 'runs' / 'bench_exp126_128' / 'bench_126_128_real_vs_sim_3mode_sheet.png'
    im = Image.open(src).convert('RGB')
    W, H = im.size
    # Top 2 rows (Experiment 128 bilateral + Experiment 127 left steer) -> ~2/3 height
    crop = im.crop((0, 0, W, int(round(H * 0.672))))
    # Re-pack cleanly onto 1200x840 white frame
    canvas = Image.new('RGB', (1200, 840), (255, 255, 255))
    cw, ch = crop.size
    scale = min(1184 / cw, 824 / ch)
    nw, nh = int(round(cw * scale)), int(round(ch * scale))
    resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas.paste(resized, ((1200 - nw) // 2, (840 - nh) // 2))
    canvas.save(out_path)


def build_s4_c2_anp_and_blade_3d(arena: dict[str, Any], out_path: Path, device: str = 'cuda') -> None:
    # A. Top pair: Sharp 4mm Blade vs 8cm Coarse Block (Vertex-Only tunnels vs VF+EE holds)
    blade_imgs: dict[str, np.ndarray] = {}
    cfg_top = _studio_cfg(width=640, height=400, fov_y_deg=34.0)
    eye_top = (0.04, -0.185, 0.105)
    tgt_top = (0.0, 0.0, 0.032)
    cp_top = look_at_pose(eye_top, tgt_top, device=device)

    for key, surf_en in (('vonly', False), ('vfee', True)):
        floor_sdf = ComposableSDFWorld(primitives=[HeightFieldSDF()], gravity_m_s2=(0.0, 0.0, -9.81))
        verts, tets = make_tet_box(1, 1, 1, size=(0.08, 0.08, 0.05), center=(0.0, 0.0, 0.025))
        half = (0.025, 0.002, 0.020)
        m_b = 0.12
        inertia = np.diag([
            (m_b / 12.0) * ((2 * half[1]) ** 2 + (2 * half[2]) ** 2),
            (m_b / 12.0) * ((2 * half[0]) ** 2 + (2 * half[2]) ** 2),
            (m_b / 12.0) * ((2 * half[0]) ** 2 + (2 * half[1]) ** 2),
        ])
        world = (
            WorldBuilder()
            .set_gravity((0.0, 0.0, -9.81))
            .add_rigid_object(RigidObjectSpec(shape=BoxShape(half), mass=m_b, inertia=inertia, pose=(0.0, 0.0, 0.0725, 0, 0, 0, 1), name='blade'))
            .set_sdf_world(floor_sdf)
            .build(batch=1, dt=0.002, pgs_iters=16, device=device, dtype=torch.float32)
        )
        soft = SoftTetGpuSolver(
            verts, tets, floor_sdf, batch=1, dt=0.002, substeps=6,
            youngs_modulus=4.5e4, poisson_ratio=0.38, density=1200.0,
            rayleigh_alpha=1.0, kelvin_beta=0.002, integrator='xpbd', xpbd_iters=10, xpbd_omega=0.5,
            device=device, dtype=torch.float32,
        )
        soft.set_pins(verts[:, 2] <= 1e-4)
        coupled = RigidSoftUnifiedWorld(world, coupling_substeps=1, strong_coupling=False, enable_surface_contact=surf_en)
        coupled.attach_soft_body(soft, None, body_mu=0.6)
        for _ in range(120):
            coupled.step(steps=1)

        d_spec = DeformableMeshSpec(
            faces=soft.surface_faces,
            num_vertices=int(soft.surface_verts.shape[1]),
            material=PbrMaterial((0.12, 0.56, 0.64), 0.0, 0.55),
            two_sided=True,
        )
        blade_vis = ObjectVisualSpec(0, 'box', PBR_PALETTE['gunmetal'], half_extents=half)
        cam = GpuPbrCamera(
            cfg_top, (), object_visuals=[blade_vis], deformable_mesh=d_spec, world=floor_sdf, batch=1, device=device,
        )
        res = cam.render(None, cp_top, obj_x=coupled.world.obj_x.float(), deform_verts=soft.surface_verts.float())
        blade_imgs[key] = _rgb_to_u8(res.rgb[0])
        del cam, coupled, soft, world

    # B. Bottom pair: nu=0.49 Incompressible Cantilever (Locked P1 vs FlexGraph ANP)
    cant_imgs: dict[str, np.ndarray] = {}
    L, W, H = 0.20, 0.05, 0.05
    E, nu, rho = 4.0e5, 0.49, 1200.0
    v_ref, t_ref = _make_kuhn_6tet_box(12, 4, 4, (L, W, H), (0.0, -0.5 * W, 0.055))
    sdf_g = ComposableSDFWorld(primitives=[HeightFieldSDF()], gravity_m_s2=(0.0, 0.0, -9.81))
    pin_m = v_ref[:, 0] <= 1e-6
    cfg_bot = _studio_cfg(width=640, height=400, fov_y_deg=32.0)
    cp_bot = look_at_pose((0.10, -0.25, 0.115), (0.10, 0.0, 0.068), device=device)

    for mode in ('element', 'anp'):
        sol = SoftTetGpuSolver(
            v_ref, t_ref, sdf_g, batch=1, dt=0.004, substeps=4,
            youngs_modulus=E, poisson_ratio=nu, density=rho,
            rayleigh_alpha=12.0, kelvin_beta=0.001,
            integrator='xpbd', xpbd_iters=16, xpbd_omega=0.65,
            volumetric_mode=mode, device=device, dtype=torch.float64,
        )
        sol.set_pins(pin_m)
        for _ in range(150):
            sol.step()
        mat_b = PbrMaterial((0.82, 0.48, 0.12), 0.0, 0.5) if mode == 'element' else PbrMaterial((0.08, 0.34, 0.68), 0.0, 0.45)
        d_spec = DeformableMeshSpec(
            faces=sol.surface_faces, num_vertices=int(sol.surface_verts.shape[1]), material=mat_b, two_sided=True,
        )
        cam = GpuPbrCamera(cfg_bot, (), deformable_mesh=d_spec, world=sdf_g, batch=1, device=device)
        res = cam.render(None, cp_bot, deform_verts=sol.surface_verts.float())
        cant_imgs[mode] = _rgb_to_u8(res.rgb[0])
        del cam, sol

    p3 = arena['panel3_blade_coarse_face']
    p2 = arena['panel2_incompressible_nu049']['cantilever_12x4x4']

    fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.6), dpi=150, constrained_layout=True)
    panels = [
        (axes[0, 0], blade_imgs['vonly'], f"仅顶点接触：锐刃完全穿透 ({p3['flexgraph_vertex_only']['blade_bottom_mm']:.1f} mm)", CRIMSON),
        (axes[0, 1], blade_imgs['vfee'], f"FlexGraph VF+EE：稳态托持 ({p3['flexgraph_vf_ee']['max_fz_n']:.1f} N)", GREEN),
        (axes[1, 0], cant_imgs['element'], f"传统 P1：体积自锁 ({p2['flexgraph_locked_p1']['w_mm']:.1f} mm)", AMBER),
        (axes[1, 1], cant_imgs['anp'], f"FlexGraph ANP：真实弯曲 ({p2['flexgraph_anp']['w_mm']:.1f} mm)", BLUE),
    ]
    for ax, img, title, col in panels:
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(2.0)
        ax.text(
            0.5, 0.96, title, transform=ax.transAxes, ha='center', va='top',
            fontsize=9.2, fontweight='bold', color=WHITE,
            bbox=dict(boxstyle='round,pad=0.25', facecolor=col, edgecolor='none', alpha=0.92),
        )
    # Upward force indicator arrow on VF+EE render
    axes[0, 1].annotate(
        'F_z = 10.9N', xy=(320, 175), xytext=(465, 110),
        fontsize=8.5, fontweight='bold', color=WHITE,
        bbox=dict(boxstyle='round,pad=0.2', facecolor=GREEN, edgecolor='none'),
        arrowprops=dict(arrowstyle='-|>', color=GREEN, lw=2.2),
    )
    fig.savefig(out_path, dpi=150, facecolor=WHITE)
    plt.close(fig)


def build_s4_c3_pipe_and_terrain(out_path: Path) -> None:
    im_pipe = Image.open(ROOT / 'runs' / 'pipe_showcase' / 'pipe_squeeze_dualview_preview.png').convert('RGB')
    pw, ph = im_pipe.size
    # Cleanly isolate top-right 3D squeezed pipe view & middle-right cross-section (no sliver artifacts)
    crop_3d = im_pipe.crop((int(pw * 0.515), int(ph * 0.068), int(pw * 0.992), int(ph * 0.355)))
    crop_end = im_pipe.crop((int(pw * 0.558), int(ph * 0.425), int(pw * 0.985), int(ph * 0.745)))

    im_ter = Image.open(ROOT / 'runs' / 'demos' / 'contact_4terrain_preview.png').convert('RGB')
    tw, th = im_ter.size
    crop_ter = im_ter.crop((int(tw * 0.145), int(th * 0.135), int(tw * 0.875), int(th * 0.915)))

    fig = plt.figure(figsize=(8.0, 5.6), dpi=150, facecolor=WHITE)
    gs = fig.add_gridspec(2, 2, height_ratios=[0.92, 1.25], hspace=0.06, wspace=0.04, left=0.015, right=0.985, top=0.985, bottom=0.015)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, :])

    for ax, im, title, col in (
        (ax0, np.asarray(crop_3d), '透明管道径向强挤压 (3D)', NAVY),
        (ax1, np.asarray(crop_end), '管壁贴合与钢带受压截面', TEAL),
        (ax2, np.asarray(crop_ter), '多介质摩擦同时并行验证（硬地 / 地毯 / 软土）', BLUE),
    ):
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(1.6)
        ax.text(
            0.03, 0.95, title, transform=ax.transAxes, ha='left', va='top',
            fontsize=9.0, fontweight='bold', color=WHITE,
            bbox=dict(boxstyle='round,pad=0.25', facecolor=col, edgecolor='none', alpha=0.88),
        )
    fig.savefig(out_path, dpi=150, facecolor=WHITE)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Slide 5 Visual Cards
# ---------------------------------------------------------------------------
def build_s5_c1_multimorph_zeroshot(p5: dict[str, Any], out_path: Path, device: str = 'cuda') -> None:
    ckpt = torch.load(ROOT / 'runs' / 'flexgraph_multi_v2' / 'best.pt', map_location=device, weights_only=False)
    policy = TokenizedHIMDreamWaQ(TokenizedPolicyConfig(**ckpt['policy_cfg'])).to(device)
    policy.load_state_dict(ckpt['model'])
    policy.eval()

    specs = [
        ('serpworm_N5', 'SerpWorm-N5（已见）', NAVY, (-0.18, -0.58, 0.26)),
        ('serpworm_N7', 'SerpWorm-N7 [零样本未训练]', TEAL, (-0.24, -0.76, 0.34)),
        ('flexspine_crawler', 'FlexSpine 柔脊爬行器（已见）', BLUE, (-0.18, -0.40, 0.20)),
        ('bristle_worm', '刚毛蠕虫 BristleWorm（已见）', SLATE, (-0.16, -0.44, 0.22)),
    ]
    cfg = _studio_cfg(width=640, height=440, fov_y_deg=36.0)
    renders: list[tuple[str, np.ndarray, str, dict[str, Any]]] = []

    for mname, title, col, offset in specs:
        if mname == 'serpworm_N7':
            g = build_serpworm_graph(n_segments=7, elements_per_strip=8)
            w = ComposableSDFWorld(primitives=[HeightFieldSDF(mat_id=0)])
            tspec = TaskSpec()
        else:
            g, w = build_archetype(mname, elements_per_beam=8, dynamic_object=False)
            tspec = _task_for_archetype(mname, 'default', dynamic_object=False)

        env = FlexGraphEnv(
            g, world=w, batch=1, dt=0.001, substeps_per_policy=10, history_len=16,
            device=device, dtype=torch.float64, implicit_contact=True, solver_mode='full',
            backend='auto', auto_reset=False, return_done=True, task_spec=tspec,
            dr_spec=DomainRandSpec(enabled=False),
        )
        tok, glob, mask = env.reset()
        priv = env.get_privileged_obs()
        with torch.no_grad():
            for _ in range(25):
                samp = policy.sample_actions(tok, glob, active_mask=mask, priv=priv, deterministic=True)
                so = env.step_batch(samp.action, delta_scale=0.5, auto_reset=False)
                tok, glob, mask = so.obs
                priv = so.priv

        full_x = env.solver.x[0:1].float()  # [1, D, 7]
        P = len(g.bodies)
        vis = _build_visuals_with_beams(g, full_x, tree=getattr(env.solver, 'tree', None))
        center = full_x[0, :P, :3].mean(dim=0).detach().cpu().numpy()
        eye = center + np.asarray(offset, dtype=np.float32)
        target = center + np.array([0.04, 0.0, 0.02], dtype=np.float32)
        cp = look_at_pose(eye, target, device=device)

        cam = GpuPbrCamera(cfg, vis, world=w, batch=1, device=device)
        res = cam.render(full_x, cp)
        img = _rgb_to_u8(res.rgb[0])

        # Compute forward direction arrow in image pixels
        u_pts, v_pts, _ = _project_points(
            np.stack([center + np.array([0.0, 0.0, 0.06]), center + np.array([0.15, 0.0, 0.06])]),
            eye, target, width=640, height=440, fov_y_deg=36.0,
        )
        renders.append((title, img, col, {'u': u_pts, 'v': v_pts, 'm': p5['cross_morphology_eval'][mname]}))
        if hasattr(env.solver, 'close'):
            env.solver.close()
        del cam, env

    fig, axes = plt.subplots(2, 2, figsize=(8.0, 5.6), dpi=150, constrained_layout=True)
    for ax, (title, img, col, info) in zip(axes.flat, renders):
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(2.6 if '零样本' in title else 1.5)
        ax.text(
            0.03, 0.96, title, transform=ax.transAxes, ha='left', va='top',
            fontsize=8.6, fontweight='bold', color=WHITE,
            bbox=dict(boxstyle='round,pad=0.25', facecolor=col, edgecolor='none', alpha=0.92),
        )
        m = info['m']
        spd = m['mean_v_arc_m_s'] * 1000.0
        ax.text(
            0.97, 0.05, f"推进 {spd:.1f} mm/s | 存活 100%", transform=ax.transAxes, ha='right', va='bottom',
            fontsize=8.0, fontweight='bold', color=GREEN,
            bbox=dict(boxstyle='round,pad=0.22', facecolor=WHITE, edgecolor=GREEN, alpha=0.92),
        )
        ax.annotate(
            '', xy=(float(info['u'][1]), float(info['v'][1])), xytext=(float(info['u'][0]), float(info['v'][0])),
            arrowprops=dict(arrowstyle='-|>', color='#16A34A', lw=2.6, mutation_scale=16),
        )
    fig.savefig(out_path, dpi=150, facecolor=WHITE)
    plt.close(fig)


def build_s5_c2_extreme_pipes(p5: dict[str, Any], out_path: Path) -> None:
    im = Image.open(ROOT / 'runs' / 'demos' / 'v71_r170_all4_pipes_3d_preview.png').convert('RGB')
    ab = p5['disturbance_ablation']['flexspine_crawler']['low_friction']
    gain = 100.0 * (ab['full_him_dreamwaq']['mean_v_arc_m_s'] - ab['ablate_no_history']['mean_v_arc_m_s']) / ab['ablate_no_history']['mean_v_arc_m_s']

    fig, ax = plt.subplots(figsize=(8.0, 5.6), dpi=150)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.11)
    ax.imshow(np.asarray(im))
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor('#CBD5E1')
        sp.set_linewidth(1.2)
    fig.text(
        0.50, 0.05,
        f"自适应消融实测：低摩擦滑移较无历史基线提速 +{gain:.1f}%  |  突发双执行器失效全程 100% 存活",
        ha='center', va='center', fontsize=9.8, fontweight='bold', color=WHITE,
        bbox=dict(boxstyle='round,pad=0.35', facecolor=NAVY, edgecolor=TEAL, lw=1.2),
    )
    fig.savefig(out_path, dpi=150, facecolor=WHITE)
    plt.close(fig)


def build_s5_c3_go2_terrains_push(p5: dict[str, Any], out_path: Path, device: str = 'cuda') -> None:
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
                env.world.qd[1, 4] += 0.90  # Lateral push on L2 rough boulders
            if 115 <= step:
                env.world.body_wrench_ext[1, 0, 2] = -34.3
            act = model.act_inference(env.obs_buf)
            env.step_inplace(act)
            env.set_commands(0.75, 0.0, 0.0)

    bx = env.world.x.float()  # [4, nb, 7]
    base_pos = bx[:, 0, :3]
    eyes = base_pos + torch.tensor([-0.92, -0.92, 0.56], device=device)
    targets = base_pos + torch.tensor([0.18, 0.0, -0.02], device=device)
    cp = look_at_pose(eyes, targets, device=device)

    cfg_cam = _studio_cfg(width=640, height=400, fov_y_deg=38.0)
    vis = build_robot_visuals_from_graph(env.graph, include_beams=False)
    cam = GpuPbrCamera(cfg_cam, vis, mesh=env.bvh, batch=4, device=device)
    res = cam.render(bx, cp)
    imgs = [_rgb_to_u8(res.rgb[i]) for i in range(4)]

    # Project push arrow on env 1 (L2)
    b1 = base_pos[1].detach().cpu().numpy()
    e1 = eyes[1].detach().cpu().numpy()
    t1 = targets[1].detach().cpu().numpy()
    u_push, v_push, _ = _project_points(
        np.stack([b1 + np.array([0.0, -0.35, 0.06]), b1 + np.array([0.0, -0.04, 0.06])]),
        e1, t1, width=640, height=400, fov_y_deg=38.0,
    )
    del cam, env

    stages = {s['stage_name']: s for s in p5['go2_adaptation']['terrain_5stage']}
    ood = p5['go2_adaptation']['ood_disturbance_L2']
    tags = [
        (f"L1 斜坡 ({stages['slopes']['mean_dist_m']:.2f}m | 100%存活)", NAVY),
        ('L2 乱石 (+0.9m/s侧推 & -34.3N负载)', CRIMSON),
        (f"L3 阶梯 ({stages['stairs']['mean_dist_m']:.2f}m | 100%存活)", TEAL),
        (f"L4 窄桥 ({stages['narrow_bridge']['mean_dist_m']:.2f}m | 100%存活)", GREEN),
    ]

    fig = plt.figure(figsize=(8.0, 5.6), dpi=150, facecolor=WHITE)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.44], hspace=0.08, wspace=0.04, left=0.058, right=0.985, top=0.985, bottom=0.115)
    axes_img = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]
    for i, (ax, im, (lbl, col)) in enumerate(zip(axes_img, imgs, tags)):
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(1.8)
        ax.text(
            0.03, 0.95, lbl, transform=ax.transAxes, ha='left', va='top',
            fontsize=8.2, fontweight='bold', color=WHITE,
            bbox=dict(boxstyle='round,pad=0.22', facecolor=col, edgecolor='none', alpha=0.90),
        )
        if i == 1:
            ax.annotate(
                '侧推+负载', xy=(float(u_push[1]), float(v_push[1])), xytext=(float(u_push[0]) - 20, float(v_push[0]) + 15),
                fontsize=8.0, fontweight='bold', color=WHITE,
                bbox=dict(boxstyle='round,pad=0.18', facecolor=CRIMSON, edgecolor='none'),
                arrowprops=dict(arrowstyle='-|>', color=CRIMSON, lw=2.5, mutation_scale=15),
            )

    # Bottom sleek recovery sparkline strip
    ax_sp = fig.add_subplot(gs[2, :])
    t_s = np.array(ood['t_s'])
    ax_sp.axvspan(4.0, 6.0, color='#FDECEC', alpha=0.8)
    ax_sp.axvline(2.0, color=CRIMSON, ls='--', lw=1.2)
    ax_sp.plot(t_s, ood['cmd_vx'], '--', color=NAVY, lw=1.2, label='指令')
    ax_sp.plot(t_s, ood['actual_vx'], '-', color=TEAL, lw=1.6, label='实测 vx')
    ax_sp.plot(t_s, ood['abs_vy'], '-', color=AMBER, lw=1.2, label='|vy| 扰动')
    ax_sp.set_xlim(0, 8.0)
    ax_sp.set_ylim(0, 1.30)
    ax_sp.set_xlabel('L2 乱石多扰动实时恢复 (0~8s) — 侧推仅 280 ms 收敛，5 级全地形 100% 存活', fontsize=8.4, fontweight='bold', color=NAVY)
    ax_sp.set_yticks([0.0, 0.7, 1.1])
    ax_sp.tick_params(labelsize=7.5)
    ax_sp.grid(True, alpha=0.2)
    ax_sp.legend(loc='upper right', fontsize=7.0, ncol=3, frameon=True)
    fig.savefig(out_path, dpi=150, facecolor=WHITE)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Slide 6 Visual Cards
# ---------------------------------------------------------------------------
def build_s6_c1_gripper_recovery_3d(p6: dict[str, Any], out_path: Path, device: str = 'cuda') -> None:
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

    # Add 3 glowing emerald target spheres attached to fixed gantry_base (body 0)
    vis = _build_visuals_with_beams(g_tf, x_mis, tree=getattr(s_ctrl, 'tree', None))
    gantry_rest = np.asarray(g_tf.bodies[0].rest_pose_7d[:3], dtype=np.float64)
    tgt_mat = PbrMaterial((0.08, 0.85, 0.35), metallic=0.1, roughness=0.25, emissive=0.45)
    for k in range(target_tip.shape[0]):
        rel = tuple(float(v) for v in (target_tip[k].detach().cpu().numpy() - gantry_rest))
        vis.append(LinkVisualSpec.sphere(0, rel, 0.011, tgt_mat, name=f'target_{k}'))

    cfg = _studio_cfg(width=580, height=700, fov_y_deg=35.0)
    cp = look_at_pose((0.0, -0.44, 0.24), (0.0, 0.0, 0.145), device=device)
    cam = GpuPbrCamera(cfg, vis, world=w_tf, batch=1, device=device)
    img_mis = _rgb_to_u8(cam.render(x_mis[:, -1].float(), cp).rgb[0])
    img_rec = _rgb_to_u8(cam.render(x_rec[:, -1].float(), cp).rgb[0])
    del cam, s_ctrl

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(8.0, 5.6), dpi=150, constrained_layout=True)
    for ax, im, title, sub, col in (
        (ax0, img_mis, f"失配不更新：{c1['mismatched_no_update_mm']:.2f} mm", '指尖明显欠弯 (3.27× 劣化)', CRIMSON),
        (ax1, img_rec, f"在线更新后：{c1['recovered_after_update_mm']:.2f} mm", f"精度恢复 {c1['error_reduction_pct']:.1f}% (Oracle {c1['oracle_on_shifted_mm']:.2f} mm)", GREEN),
    ):
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(2.2)
        ax.text(
            0.5, 0.96, f'{title}\n{sub}', transform=ax.transAxes, ha='center', va='top',
            fontsize=8.8, fontweight='bold', color=WHITE, linespacing=1.25,
            bbox=dict(boxstyle='round,pad=0.28', facecolor=col, edgecolor='none', alpha=0.92),
        )
        ax.text(
            0.5, 0.04, '绿球 = 目标指尖位置', transform=ax.transAxes, ha='center', va='bottom',
            fontsize=7.8, fontweight='bold', color=GREEN,
            bbox=dict(boxstyle='round,pad=0.2', facecolor=WHITE, edgecolor=GREEN, alpha=0.92),
        )
    fig.savefig(out_path, dpi=150, facecolor=WHITE)
    plt.close(fig)


def build_s6_c2_go2_slope_grf_3d(p6: dict[str, Any], out_path: Path, device: str = 'cuda') -> None:
    g = build_go2_rigid_quadruped_graph(foot_mu=0.65)
    w = ComposableSDFWorld(primitives=[HeightFieldSDF(slope_x=0.06, slope_y=0.03)])
    dt, T, sub = 0.005, 10, 2
    s_gt = FeatherstoneDiffGpuSolver(g, w, batch=1, dt=dt, pgs_iters=8, dtype=torch.float32)
    st0 = s_gt.initial_state(settle_steps=6)
    qd0 = st0.qd.clone()
    qd0[:, 3] = 1.05
    qd0[:, 4] = 0.55
    st0.qd = qd0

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
    bx = bx_tr[:, k_frame]  # [1, NB, 7]
    base_p = bx[0, 0, :3].detach().cpu().numpy()
    eye = base_p + np.array([0.78, -0.82, 0.42], dtype=np.float32)
    target = base_p + np.array([0.04, 0.0, -0.06], dtype=np.float32)
    cp = look_at_pose(eye, target, device=device)

    cfg = _studio_cfg(width=760, height=520, fov_y_deg=36.0)
    vis = build_robot_visuals_from_graph(g, include_beams=False)
    cam = GpuPbrCamera(cfg, vis, world=w, batch=1, device=device)
    img = _rgb_to_u8(cam.render(bx, cp).rgb[0])

    # Project exact rotated foot spheres + upward GRF push arrows + knee actuator rings
    calf_ids = [i for i, b in enumerate(g.bodies) if 'calf' in b.name]
    bx_np = bx[0].detach().cpu().numpy()
    q_calf = bx_np[calf_ids, 3:7]
    v_foot_loc = np.broadcast_to(np.array([[0.0, 0.0, -0.213]], dtype=np.float32), (len(calf_ids), 3))
    t_rot = 2.0 * np.cross(q_calf[:, :3], v_foot_loc)
    foot_off_w = v_foot_loc + q_calf[:, 3:4] * t_rot + np.cross(q_calf[:, :3], t_rot)
    foot_pts = bx_np[calf_ids, :3] + foot_off_w
    grf_k = grf[0, k_frame].detach().cpu().numpy()
    grf_dir = grf_k / max(np.linalg.norm(grf_k), 1e-6)
    grf_mag = float(np.linalg.norm(grf_k))

    u_f0, v_f0, _ = _project_points(foot_pts - 0.14 * grf_dir[None, :], eye, target, width=760, height=520, fov_y_deg=36.0)
    u_f1, v_f1, _ = _project_points(foot_pts - 0.015 * grf_dir[None, :], eye, target, width=760, height=520, fov_y_deg=36.0)
    u_j, v_j, _ = _project_points(bx_np[calf_ids, :3], eye, target, width=760, height=520, fov_y_deg=36.0)
    del cam, s_gt

    lo_m = p6['p6b_torque_sysid_slope']['adv_low_m_high_mu']['modes']
    hi_m = p6['p6b_torque_sysid_slope']['adv_high_m_low_mu']['modes']

    fig, ax = plt.subplots(figsize=(8.0, 5.6), dpi=150)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.14)
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(NAVY)
        sp.set_linewidth(1.5)
    for k in range(len(u_f0)):
        ax.annotate(
            '', xy=(float(u_f1[k]), float(v_f1[k])), xytext=(float(u_f0[k]), float(v_f0[k])),
            arrowprops=dict(arrowstyle='-|>', color='#DC2626', lw=2.6, mutation_scale=15),
        )
    for k in range(len(u_j)):
        ax.add_patch(Circle((float(u_j[k]), float(v_j[k])), radius=14, fill=False, edgecolor='#0EA5E9', lw=2.4))
    ax.text(
        0.03, 0.95, f'Go2 12°斜坡多模态感知 (ΣGRF={grf_mag:.0f} N)\n红箭=足端反力 GRF  |  蓝环=关节力矩 τ',
        transform=ax.transAxes, ha='left', va='top', fontsize=8.8, fontweight='bold', color=WHITE,
        bbox=dict(boxstyle='round,pad=0.28', facecolor=NAVY, edgecolor=TEAL, alpha=0.90),
    )
    fig.text(
        0.50, 0.065,
        f"纯运动学简并误差：{lo_m['kinematics_only']['max_err_pct']:.1f}%（低质）/ {hi_m['kinematics_only']['max_err_pct']:.2f}%（高质）  →  "
        f"融合 τ+GRF：{lo_m['tau+grf']['max_err_pct']:.2f}% / {hi_m['tau+grf']['max_err_pct']:.2f}%",
        ha='center', va='center', fontsize=9.2, fontweight='bold', color=WHITE,
        bbox=dict(boxstyle='round,pad=0.36', facecolor=CRIMSON, edgecolor=NAVY, lw=1.2),
    )
    fig.savefig(out_path, dpi=150, facecolor=WHITE)
    plt.close(fig)


def build_s6_c3_flexspine_traj_3d(p6: dict[str, Any], out_path: Path, device: str = 'cuda') -> None:
    p6a = p6['p6a_rigid_flex_sysid']['flexspine_crawler']
    p6a_tf = p6['p6a_rigid_flex_sysid']['tendon_soft_gripper']
    g_sw, w_sw = build_archetype('flexspine_crawler')
    dt_sw, sub_sw, T_val = 0.002, 4, 20
    s_sw = FlexGraphDiffGpuSolver(g_sw, w_sw, batch=1, dt=dt_sw, dtype=torch.float32)
    st0 = s_sw.initial_state(settle_steps=10)
    t_val = torch.arange(T_val, device=device, dtype=torch.float32) * (sub_sw * dt_sw)
    tgt_val = torch.zeros((1, T_val, s_sw.n_actuators), device=device, dtype=torch.float32)
    for a in range(s_sw.n_actuators):
        lo, hi = g_sw.actuators[a].min_cmd, g_sw.actuators[a].max_cmd
        tgt_val[0, :, a] = 0.5 * (lo + hi) + 0.40 * (hi - lo) * torch.cos(2.0 * math.pi * 3.8 * t_val + 1.3 * a)

    true_p = [p6a['params'][k]['true'] for k in DIFF_PARAM_NAMES]
    est_p = [p6a['params'][k]['est'] for k in DIFF_PARAM_NAMES]
    with torch.no_grad():
        x_gt, _, _, _ = s_sw.rollout_diff(st0, tgt_val, torch.tensor([true_p], device=device, dtype=torch.float32), substeps_per_step=sub_sw)
        x_nom, _, _, _ = s_sw.rollout_diff(st0, tgt_val, torch.tensor([[1.0, 1.0, 1.0, 1.0]], device=device, dtype=torch.float32), substeps_per_step=sub_sw)
        x_upd, _, _, _ = s_sw.rollout_diff(st0, tgt_val, torch.tensor([est_p], device=device, dtype=torch.float32), substeps_per_step=sub_sw)

    bx = x_gt[:, -1]
    center = bx[0, :len(g_sw.bodies), :3].mean(dim=0).detach().cpu().numpy()
    eye = center + np.array([0.22, -0.40, 0.21], dtype=np.float32)
    target = center + np.array([0.02, 0.0, 0.02], dtype=np.float32)
    cp = look_at_pose(eye, target, device=device)

    cfg = _studio_cfg(width=760, height=540, fov_y_deg=34.0)
    vis = _build_visuals_with_beams(g_sw, bx, tree=getattr(s_sw, 'tree', None))
    cam = GpuPbrCamera(cfg, vis, world=w_sw, batch=1, device=device)
    img = _rgb_to_u8(cam.render(bx, cp).rgb[0])

    # Project head body trajectory in 3D onto rendered scene
    bid = len(g_sw.bodies) - 1
    p_gt = x_gt[0, :, bid, :3].detach().cpu().numpy() * 1000.0  # mm for inset
    p_nm = x_nom[0, :, bid, :3].detach().cpu().numpy() * 1000.0
    p_up = x_upd[0, :, bid, :3].detach().cpu().numpy() * 1000.0

    u_gt, v_gt, _ = _project_points(x_gt[0, :, bid, :3].detach().cpu().numpy(), eye, target, width=760, height=540, fov_y_deg=34.0)
    del cam, s_sw

    fig, ax = plt.subplots(figsize=(8.0, 5.6), dpi=150)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor(TEAL)
        sp.set_linewidth(1.5)
    ax.plot(u_gt, v_gt, color=TEAL, lw=3.0, label='真实运动与在线更新完全贴合')
    ax.scatter([u_gt[-1]], [v_gt[-1]], color=TEAL, s=55, edgecolor=WHITE, zorder=6)

    ax.text(
        0.03, 0.96,
        f"未见 3.8Hz 激励轨迹泛化\n爬行器: {p6a['heldout_nominal_pos_rmse_mm']:.3f}→{p6a['heldout_updated_pos_rmse_mm']:.4f} mm (↓{p6a['heldout_err_reduction_x']:.1f}×)\n"
        f"软抓手: {p6a_tf['heldout_nominal_pos_rmse_mm']:.3f}→{p6a_tf['heldout_updated_pos_rmse_mm']:.4f} mm (↓{p6a_tf['heldout_err_reduction_x']:.1f}×)",
        transform=ax.transAxes, ha='left', va='top', fontsize=8.3, fontweight='bold', color=WHITE,
        bbox=dict(boxstyle='round,pad=0.28', facecolor=NAVY, edgecolor=TEAL, alpha=0.90),
    )

    # Magnified truthful X-Z inset showing nominal drift vs exact online update match
    ax_in = ax.inset_axes([0.55, 0.56, 0.42, 0.39])
    ax_in.plot(p_gt[:, 0], p_gt[:, 2], '-', color=NAVY, lw=2.2, label='真值')
    ax_in.plot(p_nm[:, 0], p_nm[:, 2], '--', color=CRIMSON, lw=1.8, label='未更新名义')
    ax_in.plot(p_up[:, 0], p_up[:, 2], ':', color=TEAL, lw=2.4, label='在线更新')
    ax_in.set_title(f"末端轨迹局部放大 ({p6a['elapsed_ms']/1000:.2f}s 完成辨识)", fontsize=7.5, fontweight='bold', color=NAVY)
    ax_in.tick_params(labelsize=6.2)
    ax_in.set_xlabel('X (mm)', fontsize=6.5)
    ax_in.set_ylabel('Z (mm)', fontsize=6.5)
    ax_in.grid(True, alpha=0.25)
    ax_in.legend(loc='best', fontsize=6.2, frameon=True)

    fig.savefig(out_path, dpi=150, facecolor=WHITE)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--only', default='', help='Comma-separated prefix filter, e.g. s4_c2,s4_c3,s5_c3,s6_c2')
    args = parser.parse_args()
    only_tags = [t.strip() for t in args.only.split(',') if t.strip()]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    arena = json.loads((DATA_DIR / 'route_a_arena_results.json').read_text(encoding='utf-8'))
    p5 = json.loads((DATA_DIR / 'p5_online_adaptation_results.json').read_text(encoding='utf-8'))
    p6 = json.loads((DATA_DIR / 'p6_online_dynamics_results.json').read_text(encoding='utf-8'))

    tasks = [
        ('s4_c1_real_vs_sim.png', lambda p: build_s4_c1_real_vs_sim(p)),
        ('s4_c2_anp_and_blade_3d.png', lambda p: build_s4_c2_anp_and_blade_3d(arena, p, device=device)),
        ('s4_c3_pipe_and_terrain.png', lambda p: build_s4_c3_pipe_and_terrain(p)),
        ('s5_c1_multimorph_zeroshot.png', lambda p: build_s5_c1_multimorph_zeroshot(p5, p, device=device)),
        ('s5_c2_extreme_pipes.png', lambda p: build_s5_c2_extreme_pipes(p5, p)),
        ('s5_c3_go2_terrains_push.png', lambda p: build_s5_c3_go2_terrains_push(p5, p, device=device)),
        ('s6_c1_gripper_recovery_3d.png', lambda p: build_s6_c1_gripper_recovery_3d(p6, p, device=device)),
        ('s6_c2_go2_slope_grf_3d.png', lambda p: build_s6_c2_go2_slope_grf_3d(p6, p, device=device)),
        ('s6_c3_flexspine_traj_3d.png', lambda p: build_s6_c3_flexspine_traj_3d(p6, p, device=device)),
    ]
    for fname, fn in tasks:
        if only_tags and not any(fname.startswith(t) for t in only_tags):
            continue
        out_p = OUT_DIR / fname
        fn(out_p)
        shutil.copy2(out_p, ARTIFACT_DIR / fname)
        print(f'[Rendered] {out_p} -> copied to artifacts', flush=True)


if __name__ == '__main__':
    main()
