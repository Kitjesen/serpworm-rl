"""Pure-Terrain Physics Validation Video Suite (ZERO robot, RTX 5060 GPU PBR).

Generates 4 classical geotechnical / mechanics validation videos using the exact
production GPU terrain solvers (`MlsMpmSoilGpuSolver`, `GranularDemGpuSolver`,
`GrassTurfGpuSolver`) rendered via FlexGraph's native NVRTC raytracer (`GpuPbrCamera`):

  * Video 2 (`02_bevameter_plate_compression.mp4`):
      Bekker-Wong rigid-plate compression & retraction on dry loose sand (c=0) vs.
      cohesive wet clay (c=1600 Pa), with live pressure-sinkage hysteresis plot.
  * Video 3 (`03_column_slump_cohesion_compare.mp4`):
      Cylindrical granular column collapse (Lajeunesse 2004 / Klar 2016) comparing
      cohesionless dry sand (c=0) vs. cohesive wet clay (c=2400 Pa).
  * Video 4 (`04_gravel_dem_compression_and_slope.mp4`):
      3D discrete gravel DEM: rigid-plate compression crater (left) and Type-C
      rolling-resistance incline threshold theta_crit = 14.04 deg (11 deg vs 22 deg, right).
  * Video 5 (`05_grass_cosserat_wheel_rebound.mp4`):
      3D inextensible Cosserat grass canopy swept by a cylindrical test wheel:
      large-deflection bending & post-passage elastic rebound with live curves.

Also composites a 2x2 overview MP4 (`terrain_physics_validation_4panel.mp4`),
an academic white-background 2x2 keyframe figure, and a JSON verification summary.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Sequence

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / 'src'), str(REPO_ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from flexgraph.continuum.granular_gpu import (
    GranularDemGpuSolver,
    MlsMpmSoilGpuSolver,
    make_granular_bed,
)
from flexgraph.continuum.grass_gpu import GrassTurfGpuSolver, make_grass_meadow_layout
from flexgraph.engine.terramechanics import (
    _compute_clean_sand_hf,
    _make_cylindrical_column,
    _measure_pile_repose_angle,
)
from flexgraph.render.mesh_textures import (
    TextureAtlas,
    make_beveled_box_mesh,
    make_brushed_aluminum_texture,
    make_matte_rubber_texture,
    make_oak_wood_texture,
    make_studio_softbox_hdri,
)
from flexgraph.render.pbr_camera_gpu import (
    DeformableMeshSpec,
    GpuPbrCamera,
    LinkVisualSpec,
    MeshVisualSpec,
    ParticleCloudVisualSpec,
    PbrCameraCfg,
    PbrMaterial,
    look_at_pose,
)
from flexgraph.sdf_world import BoxObstacleSDF, ComposableSDFWorld, HeightFieldSDF
from record_4terrain_interaction import (
    _build_natural_cobble_template,
    _close_camera,
    _grab_rgb_u8,
    _has_h264_nvenc,
    _make_pbr_camera,
    _open_ffmpeg_writer,
    make_serpworm_grass_multimat_texture,
    make_serpworm_gravel_multimat_texture,
    make_serpworm_loam_multimat_texture,
    make_serpworm_sand_4t_multimat_texture,
)
from record_serpworm_deformable_videos import _find_ffmpeg, _save_keyframe_strip
from record_terramechanics_videos import (
    _despike_and_smooth_avalanche_hf,
    _resample_grid_bilinear,
    _smooth_hf_2d,
    build_tiled_heightfield_topology,
    compute_sand_uvs,
)

OUT_DIR = REPO_ROOT / 'runs' / 'demos' / 'terrain_validation'
ARTIFACT_DIR = Path(os.environ.get('SERPWORM_ARTIFACT_DIR', str(REPO_ROOT / 'runs' / 'artifacts')))

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
    'axes.unicode_minus': False,
})


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cands = (
        [r'C:\Windows\Fonts\msyhbd.ttc', r'C:\Windows\Fonts\simhei.ttf']
        if bold else
        [r'C:\Windows\Fonts\msyh.ttc', r'C:\Windows\Fonts\simsun.ttc']
    )
    for c in cands:
        p = Path(c)
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _fig_to_rgb(fig: plt.Figure) -> np.ndarray:
    fig.canvas.draw()
    w, h = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8).reshape(h, w, 4)
    return buf[:, :, :3].copy()


class _FastPlotStrip:
    """Blit-accelerated Matplotlib strip renderer (635 ms/frame -> < 5 ms/frame)."""

    def __init__(self, fig: plt.Figure, axes: Sequence[plt.Axes], lines: Sequence[Any], legends: Sequence[Any] = ()) -> None:
        self.fig = fig
        self.axes = list(axes)
        self.lines = list(lines)
        self.legends = list(legends)
        for ln in self.lines:
            ln.set_animated(True)
        for lg in self.legends:
            if lg is not None:
                lg.set_animated(True)
        fig.canvas.draw()
        self._bg = fig.canvas.copy_from_bbox(fig.bbox)
        self._w, self._h = fig.canvas.get_width_height()

    def render(self, data_xy: Sequence[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        canvas = self.fig.canvas
        canvas.restore_region(self._bg)
        for ln, (x, y) in zip(self.lines, data_xy):
            ln.set_data(x, y)
            ln.axes.draw_artist(ln)
        for lg in self.legends:
            if lg is not None:
                lg.axes.draw_artist(lg)
        canvas.blit(self.fig.bbox)
        buf = np.frombuffer(canvas.buffer_rgba(), dtype=np.uint8).reshape(self._h, self._w, 4)
        return buf[:, :, :3].copy()

    def close(self) -> None:
        plt.close(self.fig)


def _close_ffmpeg(proc: subprocess.Popen, label: str) -> None:
    assert proc.stdin is not None
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f'ffmpeg failed for {label}: rc={rc}')


def _make_uvs_soil(gx: np.ndarray, gy: np.ndarray, comp: np.ndarray) -> np.ndarray:
    c = np.clip(comp.astype(np.float32), 0.0, 1.0)
    u = 0.32 + 0.63 * c
    v = np.mod(gy * 6.5 + 0.5, 1.0)
    w = np.mod(gx * 6.5 + 0.5, 1.0)
    tri_v = 1.0 - np.abs(2.0 * v - 1.0)
    tri_w = 1.0 - np.abs(2.0 * w - 1.0)
    return np.stack([u, 0.04 + 0.92 * np.clip(0.65 * tri_v + 0.35 * tri_w, 0.0, 1.0)], axis=-1).reshape(-1, 2).astype(np.float32)


def _quat_from_axis_angle(axis: tuple[float, float, float], angle_rad: float) -> np.ndarray:
    ax, ay, az = axis
    n = math.sqrt(ax * ax + ay * ay + az * az)
    ax, ay, az = ax / n, ay / n, az / n
    s = math.sin(0.5 * angle_rad)
    c = math.cos(0.5 * angle_rad)
    return np.array([ax * s, ay * s, az * s, c], dtype=np.float32)


def _quat_to_rot(q: np.ndarray) -> np.ndarray:
    qx, qy, qz, qw = q
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return np.array([
        [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
        [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
        [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
    ], dtype=np.float32)


def _write_keyframe_strip(frames: list[np.ndarray], out_png: Path, cols: int = 3) -> None:
    _save_keyframe_strip(frames, out_png, cols=cols)


def _make_bin_meshes(
    half_x: float,
    half_y: float,
    wall_h: float,
    wt: float,
    oak_mat: PbrMaterial,
    z_floor: float = 0.0,
    front_wall_frac: float = 0.42,
) -> list[MeshVisualSpec]:
    base = make_beveled_box_mesh((half_x + wt, half_y + wt, 0.012), bevel=0.003, segments=2, uv_scale=2.0, name='bin_base')
    wx_m = make_beveled_box_mesh((half_x + wt, 0.5 * wt, 0.5 * wall_h), bevel=0.0025, segments=2, uv_scale=2.0, name='bin_wx')
    wy_m = make_beveled_box_mesh((0.5 * wt, half_y, 0.5 * wall_h), bevel=0.0025, segments=2, uv_scale=2.0, name='bin_wy')
    wh_front = float(front_wall_frac) * wall_h
    wf_m = make_beveled_box_mesh((half_x + wt, 0.5 * wt, 0.5 * wh_front), bevel=0.0025, segments=2, uv_scale=2.0, name='bin_wf')
    return [
        MeshVisualSpec.static(base, oak_mat, world_pos=(0.0, 0.0, z_floor - 0.012), seg_id=10),
        MeshVisualSpec.static(wx_m, oak_mat, world_pos=(0.0, half_y + 0.5 * wt, z_floor + 0.5 * wall_h), seg_id=11),
        MeshVisualSpec.static(wf_m, oak_mat, world_pos=(0.0, -(half_y + 0.5 * wt), z_floor + 0.5 * wh_front), seg_id=12),
        MeshVisualSpec.static(wy_m, oak_mat, world_pos=(-(half_x + 0.5 * wt), 0.0, z_floor + 0.5 * wall_h), seg_id=13),
        MeshVisualSpec.static(wy_m, oak_mat, world_pos=(half_x + 0.5 * wt, 0.0, z_floor + 0.5 * wall_h), seg_id=14),
    ]


# ===========================================================================
# VIDEO 2: Bevameter Rigid-Plate Compression (Dry Sand vs Cohesive Wet Clay)
# ===========================================================================
def run_video2_bevameter(device: str = 'cuda', renderer: str = 'auto') -> dict[str, Any]:
    t0 = time.perf_counter()
    dev = torch.device(device)
    print('[Video 2] Simulating Bevameter cylindrical drum compression (continuous particle contact)...', flush=True)

    half_xy = 0.135
    bed_h = 0.092
    dx = 0.0075
    wt = 0.018
    sdf = ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(0.0),
            BoxObstacleSDF((-half_xy - wt, 0.0, 0.09), (wt, half_xy + 2 * wt, 0.10)),
            BoxObstacleSDF((+half_xy + wt, 0.0, 0.09), (wt, half_xy + 2 * wt, 0.10)),
            BoxObstacleSDF((0.0, -half_xy - wt, 0.09), (half_xy + 2 * wt, wt, 0.10)),
            BoxObstacleSDF((0.0, +half_xy + wt, 0.09), (half_xy + 2 * wt, wt, 0.10)),
        ],
        gravity_m_s2=(0.0, 0.0, -9.81),
    )
    # Fine random-jittered granular bed (N~288,800, sp=2.85 mm, ppc~18.22, zero lattice rows)
    sp2 = 0.00285
    ppc2 = (dx / sp2) ** 3
    rng2 = np.random.default_rng(7)
    xs2 = np.arange(-half_xy + 0.5 * sp2, half_xy, sp2)
    ys2 = np.arange(-half_xy + 0.5 * sp2, half_xy, sp2)
    zs2 = np.arange(0.002 + 0.5 * sp2, bed_h, sp2)
    gx2, gy2, gz2 = np.meshgrid(xs2, ys2, zs2, indexing='ij')
    px2 = np.clip(gx2.reshape(-1) + rng2.uniform(-0.45 * sp2, 0.45 * sp2, size=gx2.size), -half_xy + 0.001, half_xy - 0.001)
    py2 = np.clip(gy2.reshape(-1) + rng2.uniform(-0.45 * sp2, 0.45 * sp2, size=gy2.size), -half_xy + 0.001, half_xy - 0.001)
    pz2 = np.clip(gz2.reshape(-1) + rng2.uniform(-0.45 * sp2, 0.45 * sp2, size=gz2.size), 0.0015, bed_h)
    bed_pts = torch.from_numpy(np.column_stack((px2, py2, pz2)).astype(np.float32))
    vis_idx = (bed_pts[:, 2] > bed_h - 0.056).nonzero(as_tuple=False).squeeze(-1)
    vis_idx_dev = vis_idx.to(dev)
    n_vis = int(vis_idx.numel())

    pad = 3
    nx = int(math.ceil(2.0 * half_xy / dx)) + 2 * pad + 2
    nz = int(math.ceil((bed_h + 0.14) / dx)) + 2 * pad + 2

    # Narrower deep cylindrical plunger (hz >= hx) routes through mpm_tall_wheel_contact_kernel
    # (continuous Lagrangian particle-level contact) and creates steep pit walls that visibly
    # avalanche inward after lift in dry sand while remaining intact in cohesive moist clay.
    R_arc = 0.028
    half_w = 0.032
    plate_hz = 0.060
    area = (2.0 * R_arc) * (2.0 * half_w)
    m_p = 2.5
    c_p = 150.0
    bh = torch.tensor([[R_arc, half_w, plate_hz]], device=dev, dtype=torch.float32)
    bo = torch.tensor([0], device=dev, dtype=torch.int32)
    bq = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]], device=dev, dtype=torch.float32)
    ba_mu = torch.tensor([[[0.25, 0.25, 0.25]]], device=dev, dtype=torch.float32)
    ba_mu0 = torch.zeros((1, 1, 3), device=dev, dtype=torch.float32)
    br = torch.zeros((1, 1), device=dev, dtype=torch.float32)
    bm = torch.full((1, 1), m_p, device=dev, dtype=torch.float32)

    fps = 30
    n_frames = 108  # 3.6 s
    steps_per_frame = 6
    dt_step = 1.0 / (float(fps) * float(steps_per_frame))
    hf_res = 64

    configs = [
        ('sand', dict(density=1580.0, youngs_modulus=1.7e5, poisson_ratio=0.28, friction_angle_deg=28.0, cohesion_pa=0.0, sdf_mu=0.85, grid_damp=0.45)),
        ('clay', dict(density=1850.0, youngs_modulus=2.4e5, poisson_ratio=0.33, friction_angle_deg=24.0, cohesion_pa=1200.0, sdf_mu=1.05, grid_damp=3.5)),
    ]

    pw, ph = 640, 420
    sim_data: dict[str, Any] = {}
    panel_imgs: dict[str, list[np.ndarray]] = {}
    p_max_pa = 18000.0
    for name, kw in configs:
        sol = MlsMpmSoilGpuSolver(
            bed_pts, sdf, batch=1, dt=dt_step, substeps=16,
            grid_origin=(-half_xy - pad * dx, -half_xy - pad * dx, -2.5 * dx),
            grid_dims=(nx, nx, nz), dx=dx, particles_per_cell=ppc2,
            device=dev, dtype=torch.float32, **kw,
        )
        for _ in range(20):
            sol.step()
        x0 = sol.x[0]
        cm0 = (x0[:, 0].abs() < 0.016) & (x0[:, 1].abs() < 0.016)
        z_surf = float(torch.quantile(x0[cm0, 2], 0.99).item())
        pz = z_surf + plate_hz + 0.0005
        vz = 0.0
        z_retract_top = z_surf + plate_hz + 0.042
        z_hold_bot = pz

        hfs, vis_pos_seq, p_z_list, wheel_sink_mm_list, soil_depth_mm_list, press_kpa_list, t_list = [], [], [], [], [], [], []
        finite = True
        p_cmd_now = 0.0
        x_at_hold = None
        for fi in range(n_frames):
            ts = fi / float(fps)
            t_list.append(ts)
            if ts < 1.6:
                u = ts / 1.6
                s = (u ** 3) * (10.0 - 15.0 * u + 6.0 * u * u)
                p_cmd_now = 150.0 + (p_max_pa - 150.0) * s
                for _ in range(steps_per_frame):
                    bx = torch.tensor([[[0.0, 0.0, pz]]], device=dev, dtype=torch.float32)
                    bv = torch.tensor([[[0.0, 0.0, vz, 0.0, 0.0, 0.0]]], device=dev, dtype=torch.float32)
                    w = sol.step(
                        body_x=bx, body_v=bv, body_radii=br, body_mass=bm,
                        boxes=(bx, bq, bh, bo), box_aniso_mu=ba_mu, body_mu=0.25,
                    )
                    assert w is not None
                    fz_r = float(w[0, 0, 2].item())
                    az = (fz_r - p_cmd_now * area - c_p * vz) / m_p
                    vz = max(-0.09, min(0.09, vz + az * dt_step))
                    pz = max(plate_hz + 0.015, min(z_surf + plate_hz + 0.025, pz + vz * dt_step))
                z_hold_bot = pz
            elif ts < 1.9:
                p_cmd_now = p_max_pa
                for _ in range(steps_per_frame):
                    bx = torch.tensor([[[0.0, 0.0, pz]]], device=dev, dtype=torch.float32)
                    bv = torch.tensor([[[0.0, 0.0, vz, 0.0, 0.0, 0.0]]], device=dev, dtype=torch.float32)
                    w = sol.step(
                        body_x=bx, body_v=bv, body_radii=br, body_mass=bm,
                        boxes=(bx, bq, bh, bo), box_aniso_mu=ba_mu, body_mu=0.25,
                    )
                    assert w is not None
                    fz_r = float(w[0, 0, 2].item())
                    az = (fz_r - p_cmd_now * area - c_p * vz) / m_p
                    vz = max(-0.09, min(0.09, vz + az * dt_step))
                    pz = max(plate_hz + 0.015, min(z_surf + plate_hz + 0.025, pz + vz * dt_step))
                z_hold_bot = pz
                if fi == 56:
                    x_at_hold = sol.x[0].clone()
            elif ts < 2.35:
                # Fast clean frictionless vertical pull-out (0.45 s) exposing steep pit walls
                u = (ts - 1.9) / 0.45
                s = (u ** 3) * (10.0 - 15.0 * u + 6.0 * u * u)
                ds_du = 30.0 * (u ** 2) * ((1.0 - u) ** 2)
                pz = z_hold_bot + (z_retract_top - z_hold_bot) * s
                vz = (z_retract_top - z_hold_bot) * ds_du / 0.45
                p_cmd_now = p_max_pa * max(0.0, 1.0 - u * 2.5)
                for _ in range(steps_per_frame):
                    bx = torch.tensor([[[0.0, 0.0, pz]]], device=dev, dtype=torch.float32)
                    bv = torch.tensor([[[0.0, 0.0, vz, 0.0, 0.0, 0.0]]], device=dev, dtype=torch.float32)
                    sol.step(
                        body_x=bx, body_v=bv, body_radii=br, body_mass=bm,
                        boxes=(bx, bq, bh, bo), box_aniso_mu=ba_mu0, body_mu=0.0,
                    )
            else:
                pz, vz, p_cmd_now = z_retract_top, 0.0, 0.0
                for _ in range(steps_per_frame):
                    sol.step()
            finite = finite and sol.check_finite()

            hf, hfx, hfy, _ = _compute_clean_sand_hf(
                sol, nx=hf_res, ny=hf_res, x_range=(-half_xy, half_xy), y_range=(-half_xy, half_xy),
                z_floor=0.0, fill_empty=True, smooth_passes=2,
            )
            xc = sol.x[0]
            cm = (xc[:, 0].abs() < 0.015) & (xc[:, 1].abs() < 0.015)
            zc_q98 = float(torch.quantile(xc[cm, 2], 0.98).item())
            hfs.append(hf[0].cpu().numpy().astype(np.float32))
            vis_pos_seq.append(xc[vis_idx_dev].cpu().numpy().astype(np.float32))
            p_z_list.append(pz)
            wheel_sink_mm_list.append(max(0.0, (z_surf - (pz - plate_hz)) * 1000.0))
            soil_depth_mm_list.append(max(0.0, (z_surf - zc_q98) * 1000.0))
            press_kpa_list.append(p_cmd_now / 1000.0)

        assert x_at_hold is not None
        r_hold = torch.hypot(x_at_hold[:, 0], x_at_hold[:, 1])
        rim_m = (r_hold > 0.022) & (r_hold < 0.055) & (x_at_hold[:, 2] > z_surf - 0.025)
        r_end = torch.hypot(sol.x[0, :, 0], sol.x[0, :, 1])
        rim_inward_mean_mm = float((r_hold[rim_m] - r_end[rim_m]).mean().item()) * 1000.0
        rim_inward_max_mm = float((r_hold[rim_m] - r_end[rim_m]).max().item()) * 1000.0
        n_particles = int(sol.N)
        del sol, x_at_hold
        torch.cuda.empty_cache()

        # Fit Bekker-Wong on loading branch (press >= 1.5 kPa & wheel sink > 2.5 mm & t <= 1.6)
        w_arr = np.asarray(wheel_sink_mm_list)
        s_arr = np.asarray(soil_depth_mm_list)
        p_arr = np.asarray(press_kpa_list)
        t_arr = np.asarray(t_list)
        loading_w = w_arr[t_arr <= 1.6]
        loading_max_rebound_mm = float(np.maximum(0.0, -np.diff(loading_w)).max()) if len(loading_w) > 1 else 0.0
        ld = (t_arr <= 1.6) & (w_arr > 2.5) & (p_arr >= 1.5)
        r2 = 0.0
        n_exp = 0.0
        if ld.sum() >= 5:
            ls = np.log(w_arr[ld])
            lp = np.log(p_arr[ld])
            n_exp, lk = np.polyfit(ls, lp, 1)
            p_pred = np.exp(lk + n_exp * ls)
            ss_r = float(np.sum((p_arr[ld] - p_pred) ** 2))
            ss_t = float(np.sum((p_arr[ld] - p_arr[ld].mean()) ** 2))
            r2 = max(0.0, 1.0 - ss_r / max(ss_t, 1e-9))

        peak_soil_depth_mm = float(s_arr.max())
        post_lift_depth_mm = float(s_arr[70])
        crater_depth_mm = float(s_arr[-1])
        hfx_np = hfx.cpu().numpy()
        hfy_np = hfy.cpu().numpy()
        sim_data[name] = dict(
            z_surf=z_surf, pz=p_z_list,
            wheel_sink_mm=w_arr, soil_depth_mm=s_arr, press_kpa=p_arr, t=t_arr,
            r2=float(r2), n_exp=float(n_exp),
            loading_max_rebound_mm=loading_max_rebound_mm,
            peak_soil_depth_mm=peak_soil_depth_mm,
            post_lift_depth_mm=post_lift_depth_mm,
            crater_depth_mm=crater_depth_mm,
            backfill_recovery_mm=float(max(0.0, peak_soil_depth_mm - crater_depth_mm)),
            avalanche_backfill_mm=float(max(0.0, post_lift_depth_mm - crater_depth_mm)),
            rim_inward_mean_mm=rim_inward_mean_mm,
            rim_inward_max_mm=rim_inward_max_mm,
            peak_kpa=float(p_arr.max()), finite=finite, n_particles=n_particles,
        )

        # Render immediately and free vis_pos_seq to keep peak host RAM low
        tex_soil = make_serpworm_sand_4t_multimat_texture(1024) if name == 'sand' else make_serpworm_loam_multimat_texture(1024)
        atlas = TextureAtlas(textures=[make_brushed_aluminum_texture(512), make_oak_wood_texture(512), tex_soil], tex_size=512)
        alu_tid = atlas.texture_id('brushed_aluminum')
        oak_tid = atlas.texture_id('oak_wood')
        soil_tid = atlas.texture_id(tex_soil.name)
        hdri = make_studio_softbox_hdri(256, 128, intensity=1.18)

        gx, gy = np.meshgrid(hfx_np, hfy_np, indexing='ij')
        hf_faces = build_tiled_heightfield_topology(hf_res, hf_res)
        hf_uvs0 = _make_uvs_soil(gx, gy, np.zeros_like(gx))
        soil_mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.0, roughness=0.88 if name == 'sand' else 0.92).with_texture(soil_tid, normal_strength=1.15)
        deform = DeformableMeshSpec(faces=hf_faces, num_vertices=hf_res * hf_res, material=soil_mat, uvs=hf_uvs0, seg_id=200, two_sided=True)

        p_mat = PbrMaterial((0.85, 0.75, 0.54), metallic=0.0, roughness=0.88) if name == 'sand' else PbrMaterial((0.40, 0.29, 0.19), metallic=0.0, roughness=0.80)
        pspec = ParticleCloudVisualSpec(
            max_particles=n_vis,
            radius=0.00148 if name == 'sand' else 0.00155,
            material=p_mat,
            grid_min=(-half_xy - 0.005, -half_xy - 0.005, bed_h - 0.068),
            grid_max=(half_xy + 0.005, half_xy + 0.005, bed_h + 0.045),
            grid_dims=(64, 64, 24), max_per_cell=96,
            color_jitter=0.09 if name == 'sand' else 0.04, seg_id=300,
        )

        m_oak = PbrMaterial((0.92, 0.87, 0.80), metallic=0.0, roughness=0.52).with_texture(oak_tid, uv_scale=(1.4, 1.4), normal_strength=0.85)
        m_alu = PbrMaterial((0.88, 0.91, 0.95), metallic=0.88, roughness=0.22).with_texture(alu_tid, uv_scale=(2.0, 2.0), normal_strength=0.55)
        static_m = _make_bin_meshes(half_xy, half_xy, bed_h + 0.015, wt, m_oak, z_floor=0.0, front_wall_frac=0.92)
        links = [
            LinkVisualSpec.cylinder(0, (0.0, 0.0, -plate_hz + R_arc), R_arc, half_w, m_alu, axis='y', seg_id=50),
            LinkVisualSpec.box(0, (0.0, 0.0, -plate_hz + 2.0 * R_arc + 0.008), (0.020, 0.028, 0.015), m_alu, seg_id=51),
            LinkVisualSpec.cylinder(0, (0.0, 0.0, -plate_hz + 2.0 * R_arc + 0.105), 0.012, 0.085, m_alu, axis='z', seg_id=52),
        ]
        cfg = PbrCameraCfg(
            width=pw, height=ph, fov_y_deg=34.0, supersample=2,
            shadow_samples=4, ao_samples=4, sun_azimuth_deg=42.0, sun_elevation_deg=30.0,
            sun_intensity=3.4, sun_color=(1.0, 0.93, 0.80),
            fill_intensity=0.25, fill_color=(0.76, 0.84, 0.96),
            ambient_scale=0.46, exposure=1.00, fog_density=0.001,
        )
        world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=-0.032, mat_id=0)])
        cam = _make_pbr_camera(renderer, cfg, links, mesh_visuals=static_m, deformable_mesh=deform, particle_visual=pspec,
                               texture_atlas=atlas, hdri=hdri, world=world, batch=1, device=dev)

        cp = look_at_pose((0.02, -0.45, 0.30), (0.0, 0.0, 0.082), device=dev).reshape(1, 7)
        vb = np.empty((hf_res * hf_res, 3), dtype=np.float32)
        vb[:, 0] = gx.reshape(-1)
        vb[:, 1] = gy.reshape(-1)
        dt_def = torch.zeros((1, hf_res * hf_res, 3), device=dev, dtype=torch.float32)
        dt_pt = torch.zeros((1, n_vis, 3), device=dev, dtype=torch.float32)
        bt = torch.zeros((1, 1, 7), device=dev, dtype=torch.float32)
        bt[0, 0, 6] = 1.0
        hf0 = hfs[0]

        imgs = []
        for fi in range(n_frames):
            hf_f = _smooth_hf_2d(hfs[fi], passes=2)
            vb[:, 2] = hf_f.reshape(-1) - 0.0020
            dt_def[0].copy_(torch.from_numpy(vb))
            if cam._def_uvs is not None:
                comp = np.clip((hf0 - hf_f) / 0.024, 0.0, 1.0)
                cam._def_uvs.copy_(torch.from_numpy(_make_uvs_soil(gx, gy, comp)).to(dev))
            dt_pt[0].copy_(torch.from_numpy(vis_pos_seq[fi]))
            bt[0, 0, 2] = float(p_z_list[fi])
            cam.render(bt, cp, deform_verts=dt_def, particle_pos=dt_pt)
            imgs.append(_grab_rgb_u8(cam).copy())
        panel_imgs[name] = imgs
        _close_camera(cam)
        del hfs, vis_pos_seq, cam, dt_pt, dt_def
        torch.cuda.empty_cache()

    # Compose 1280x580 MP4 with clean white academic bottom plot strip
    out_mp4 = OUT_DIR / '02_bevameter_plate_compression.mp4'
    out_kf = OUT_DIR / '02_bevameter_plate_compression_keyframes.png'
    W, H_plot = pw * 2, 160
    H = ph + H_plot
    proc = _open_ffmpeg_writer(out_mp4, W, H, fps)
    f_hdr = _font(18, bold=True)
    f_sub = _font(14, bold=False)

    sd_s, sd_c = sim_data['sand'], sim_data['clay']
    max_p = max(sd_s['peak_kpa'], sd_c['peak_kpa'], 10.0) * 1.15
    max_depth_p = max(float(sd_s['soil_depth_mm'].max()), float(sd_c['soil_depth_mm'].max()), 20.0) * 1.15
    fig, axes = plt.subplots(1, 2, figsize=(W / 100.0, H_plot / 100.0), dpi=100)
    fig.patch.set_facecolor('#FFFFFF')
    fig.subplots_adjust(left=0.06, right=0.98, top=0.80, bottom=0.32, wspace=0.22)

    axes[0].set_xlim(0, 3.6); axes[0].set_ylim(0, max_depth_p)
    axes[0].set_xlabel('时间 t (s)', fontsize=9.5); axes[0].set_ylabel('中心土面凹陷 d (mm)', fontsize=9.5)
    axes[0].set_title('中心土面沉陷演化', fontsize=10, fontweight='bold')
    axes[0].grid(True, alpha=0.35)
    ln0_s, = axes[0].plot([], [], color='#B45309', lw=2.0, label='干沙土面 d(t)')
    ln0_c, = axes[0].plot([], [], color='#374151', lw=2.0, linestyle='--', label='黏土土面 d(t)')
    lg0 = axes[0].legend(loc='upper right', fontsize=8.5, frameon=False)

    axes[1].set_xlim(0, max_depth_p); axes[1].set_ylim(0, max_p * 1.16)
    axes[1].set_xlabel('中心土面凹陷 d (mm)', fontsize=9.5); axes[1].set_ylabel('施加压强 p (kPa)', fontsize=9.5)
    axes[1].set_title('Bekker-Wong 压陷滞回曲线', fontsize=10, fontweight='bold')
    axes[1].grid(True, alpha=0.35)
    ln1_s, = axes[1].plot([], [], color='#B45309', lw=2.0, label=f"干沙 c=0 (R²={sd_s['r2']:.3f})")
    ln1_c, = axes[1].plot([], [], color='#374151', lw=2.0, linestyle='--', label=f"黏土 c=1200 Pa (R²={sd_c['r2']:.3f})")
    lg1 = axes[1].legend(loc='upper left', fontsize=8.4, frameon=True, facecolor='white', framealpha=0.92, edgecolor='none')
    strip = _FastPlotStrip(fig, axes, (ln0_s, ln0_c, ln1_s, ln1_c), (lg0, lg1))

    key_idx = {0, 24, 56, 70, 84, n_frames - 1}
    kfs = []
    for fi in range(n_frames):
        top = np.concatenate([panel_imgs['sand'][fi], panel_imgs['clay'][fi]], axis=1)
        plot_rgb = strip.render((
            (sd_s['t'][:fi + 1], sd_s['soil_depth_mm'][:fi + 1]),
            (sd_c['t'][:fi + 1], sd_c['soil_depth_mm'][:fi + 1]),
            (sd_s['soil_depth_mm'][:fi + 1], sd_s['press_kpa'][:fi + 1]),
            (sd_c['soil_depth_mm'][:fi + 1], sd_c['press_kpa'][:fi + 1]),
        ))
        canvas = Image.fromarray(np.concatenate([top, plot_rgb], axis=0))
        dr = ImageDraw.Draw(canvas)
        dr.rectangle([0, 0, W, 30], fill=(255, 255, 255))
        dr.line([0, 30, W, 30], fill=(180, 180, 180), width=1)
        dr.line([pw, 0, pw, ph], fill=(255, 255, 255), width=3)
        dr.text((16, 4), f"干燥松散沙地 (c = 0 Pa, φ = 28°)   峰值 {sd_s['peak_kpa']:.1f} kPa", fill=(17, 17, 17), font=f_hdr)
        dr.text((pw + 16, 4), f"湿润黏性土壤 (c = 1200 Pa, φ = 24°)   峰值 {sd_c['peak_kpa']:.1f} kPa", fill=(17, 17, 17), font=f_hdr)
        dr.text((W - 108, 7), f"t = {sd_s['t'][fi]:.2f} s", fill=(60, 60, 60), font=f_sub)
        arr = np.asarray(canvas, dtype=np.uint8)
        proc.stdin.write(arr.tobytes())
        if fi in key_idx:
            kfs.append(arr.copy())
    plt.close(fig)
    _close_ffmpeg(proc, 'bevameter')
    _write_keyframe_strip(kfs, out_kf, cols=3)

    v2_keys = (
        'n_particles', 'peak_kpa', 'r2', 'n_exp', 'peak_soil_depth_mm',
        'post_lift_depth_mm', 'crater_depth_mm', 'backfill_recovery_mm',
        'avalanche_backfill_mm', 'rim_inward_mean_mm', 'rim_inward_max_mm',
        'loading_max_rebound_mm', 'finite',
    )
    res = {
        'mp4': str(out_mp4), 'keyframes': str(out_kf),
        'sand': {k: sd_s[k] for k in v2_keys},
        'clay': {k: sd_c[k] for k in v2_keys},
        'wall_time_s': round(time.perf_counter() - t0, 2),
    }
    print('[Video 2 Done]', json.dumps(res, ensure_ascii=False), flush=True)
    return res


# ===========================================================================
# VIDEO 3: Column Collapse Cohesion Compare (Ultra-Fine 244k 3D Particles)
# ===========================================================================
def run_video3_column_slump(device: str = 'cuda', renderer: str = 'auto') -> dict[str, Any]:
    t0 = time.perf_counter()
    dev = torch.device(device)
    print('[Video 3] Simulating 244k ultra-fine 3D particle column collapse (Sand c=0 vs Moist Clay c=350 Pa)...', flush=True)

    dx = 0.0065
    r0, h0 = 0.075, 0.140
    dom = 0.24
    sp3 = dx / 3.0
    xs3 = np.arange(-r0, r0 + 1e-6, sp3)
    ys3 = np.arange(-r0, r0 + 1e-6, sp3)
    zs3 = np.arange(0.001 + 0.5 * sp3, h0 + 0.001, sp3)
    gx3, gy3, gz3 = np.meshgrid(xs3, ys3, zs3, indexing='ij')
    rng3 = np.random.default_rng(5)
    px3 = gx3.reshape(-1) + rng3.uniform(-0.48 * sp3, 0.48 * sp3, size=gx3.size)
    py3 = gy3.reshape(-1) + rng3.uniform(-0.48 * sp3, 0.48 * sp3, size=gy3.size)
    pz3 = np.maximum(0.001, gz3.reshape(-1) + rng3.uniform(-0.48 * sp3, 0.48 * sp3, size=gz3.size))
    m_cyl3 = (px3 * px3 + py3 * py3) <= (r0 * r0)
    pts = torch.from_numpy(np.column_stack((px3[m_cyl3], py3[m_cyl3], pz3[m_cyl3])).astype(np.float32))
    sdf = ComposableSDFWorld(primitives=[HeightFieldSDF(0.0)], gravity_m_s2=(0.0, 0.0, -9.81))
    nx = int(math.ceil(2.0 * dom / dx)) + 4
    nz = int(math.ceil((h0 + 0.08) / dx)) + 4

    fps = 30
    n_frames = 108  # 3.6 s video (0.428 s physics at ~0.12x slow-mo)
    dt_step = 0.002
    steps_per_frame = 2

    cfgs = [
        ('sand', dict(density=1650.0, youngs_modulus=2.2e5, poisson_ratio=0.28, friction_angle_deg=41.0, cohesion_pa=0.0, sdf_mu=1.00, grid_damp=0.8)),
        ('clay', dict(density=1850.0, youngs_modulus=1.2e5, poisson_ratio=0.33, friction_angle_deg=22.0, cohesion_pa=350.0, sdf_mu=1.05, grid_damp=1.2)),
    ]

    pw, ph = 640, 440
    sim_data: dict[str, Any] = {}
    panel_imgs: dict[str, list[np.ndarray]] = {}
    for name, kw in cfgs:
        sol = MlsMpmSoilGpuSolver(
            pts, sdf, batch=1, dt=dt_step, substeps=14,
            grid_origin=(-dom, -dom, -3.0 * dx), grid_dims=(nx, nx, nz), dx=dx,
            particles_per_cell=27.0, device=dev, dtype=torch.float32, **kw,
        )
        pos_seq = []
        h_rat_list, t_list = [], []
        finite = True
        for fi in range(n_frames):
            if fi > 0:
                for _ in range(steps_per_frame):
                    sol.step()
            finite = finite and sol.check_finite()
            pos_seq.append(sol.x[0].cpu().numpy().astype(np.float32))
            h_q = float(torch.quantile(sol.x[0, :, 2], 0.995).item())
            h_rat_list.append(min(1.0, h_q / h0))
            t_list.append(fi * steps_per_frame * dt_step)
        r98 = float(torch.quantile(torch.hypot(sol.x[0, :, 0], sol.x[0, :, 1]), 0.98).item())
        ang_end, _, _, _, _ = _measure_pile_repose_angle(sol.x[0].detach().cpu())
        n_particles = int(sol.N)
        sim_data[name] = dict(
            h_rat=np.asarray(h_rat_list), t=np.asarray(t_list),
            angle_deg=float(ang_end), spread_ratio=float(r98 / r0),
            final_h_ret=float(h_rat_list[-1]), finite=finite, n_particles=n_particles,
        )
        del sol
        torch.cuda.empty_cache()

        atlas = TextureAtlas(textures=[make_oak_wood_texture(512)], tex_size=512)
        oak_tid = atlas.texture_id('oak_wood')
        hdri = make_studio_softbox_hdri(256, 128, intensity=1.18)

        plat = make_beveled_box_mesh((dom + 0.04, dom + 0.04, 0.015), bevel=0.005, segments=2, uv_scale=1.5, name='oak_plat')
        m_oak = PbrMaterial((0.93, 0.89, 0.82), metallic=0.0, roughness=0.48).with_texture(oak_tid, uv_scale=(1.3, 1.3), normal_strength=0.85)
        p_mat = PbrMaterial((0.85, 0.74, 0.52), metallic=0.0, roughness=0.88) if name == 'sand' else PbrMaterial((0.38, 0.27, 0.18), metallic=0.0, roughness=0.80)
        pspec = ParticleCloudVisualSpec(
            max_particles=n_particles, radius=0.00125,
            material=p_mat,
            grid_min=(-dom, -dom, -0.01),
            grid_max=(dom, dom, h0 + 0.04),
            grid_dims=(64, 64, 26), max_per_cell=96,
            color_jitter=0.08 if name == 'sand' else 0.05, seg_id=300,
        )
        cfg = PbrCameraCfg(
            width=pw, height=ph, fov_y_deg=34.0, supersample=2,
            shadow_samples=4, ao_samples=4, sun_azimuth_deg=36.0, sun_elevation_deg=28.0,
            sun_intensity=3.45, sun_color=(1.0, 0.92, 0.78),
            fill_intensity=0.25, fill_color=(0.76, 0.84, 0.96),
            ambient_scale=0.46, exposure=1.00, fog_density=0.001,
        )
        world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=-0.038, mat_id=0)])
        cam = _make_pbr_camera(renderer, cfg, [], mesh_visuals=[MeshVisualSpec.static(plat, m_oak, world_pos=(0.0, 0.0, -0.015), seg_id=10)],
                               particle_visual=pspec, texture_atlas=atlas, hdri=hdri, world=world, batch=1, device=dev)
        cp = look_at_pose((0.0, -0.58, 0.28), (0.0, 0.0, 0.068), device=dev).reshape(1, 7)
        dt_pt = torch.zeros((1, n_particles, 3), device=dev, dtype=torch.float32)

        imgs = []
        for fi in range(n_frames):
            dt_pt[0].copy_(torch.from_numpy(pos_seq[fi]))
            cam.render(None, cp, particle_pos=dt_pt)
            imgs.append(_grab_rgb_u8(cam).copy())
        panel_imgs[name] = imgs
        _close_camera(cam)
        del pos_seq, cam, dt_pt
        torch.cuda.empty_cache()

    out_mp4 = OUT_DIR / '03_column_slump_cohesion_compare.mp4'
    out_kf = OUT_DIR / '03_column_slump_cohesion_compare_keyframes.png'
    W, H_plot = pw * 2, 140
    H = ph + H_plot
    proc = _open_ffmpeg_writer(out_mp4, W, H, fps)
    f_hdr = _font(18, bold=True)
    f_sub = _font(14, bold=False)

    sd_s, sd_c = sim_data['sand'], sim_data['clay']
    fig, ax = plt.subplots(figsize=(W / 100.0, H_plot / 100.0), dpi=100)
    fig.patch.set_facecolor('#FFFFFF')
    fig.subplots_adjust(left=0.07, right=0.97, top=0.78, bottom=0.33)

    ax.set_xlim(0, float(sd_s['t'][-1])); ax.set_ylim(0.22, 1.07)
    ax.set_xlabel('物理时间 t (s)', fontsize=9.5); ax.set_ylabel('高度保持率 H/H0', fontsize=9.5)
    ax.set_title('三维圆柱坍塌高度保持率演化（0.12× 慢放）', fontsize=10, fontweight='bold')
    ax.grid(True, alpha=0.35)
    ln_s, = ax.plot([], [], color='#B45309', lw=2.2,
                    label=f"无黏聚干沙 c=0 Pa（末态 H/H0={sd_s['final_h_ret']:.2f}, 扩径比={sd_s['spread_ratio']:.2f}, 休止角={sd_s['angle_deg']:.1f}°）")
    ln_c, = ax.plot([], [], color='#374151', lw=2.2, linestyle='--',
                    label=f"湿润软黏土 c=350 Pa（末态 H/H0={sd_c['final_h_ret']:.2f}, 扩径比={sd_c['spread_ratio']:.2f}）")
    lg = ax.legend(loc='lower center', ncol=2, fontsize=8.3, frameon=True, facecolor='white', framealpha=0.92, edgecolor='none')
    strip = _FastPlotStrip(fig, (ax,), (ln_s, ln_c), (lg,))

    key_idx = {0, 16, 32, 52, 76, n_frames - 1}
    kfs = []
    for fi in range(n_frames):
        top = np.concatenate([panel_imgs['sand'][fi], panel_imgs['clay'][fi]], axis=1)
        plot_rgb = strip.render((
            (sd_s['t'][:fi + 1], sd_s['h_rat'][:fi + 1]),
            (sd_c['t'][:fi + 1], sd_c['h_rat'][:fi + 1]),
        ))
        canvas = Image.fromarray(np.concatenate([top, plot_rgb], axis=0))
        dr = ImageDraw.Draw(canvas)
        dr.rectangle([0, 0, W, 30], fill=(255, 255, 255))
        dr.line([0, 30, W, 30], fill=(180, 180, 180), width=1)
        dr.line([pw, 0, pw, ph], fill=(255, 255, 255), width=3)
        dr.text((16, 4), f"干燥沙柱 c = 0 Pa   H/H0 = {sd_s['h_rat'][fi]:.2f}", fill=(17, 17, 17), font=f_hdr)
        dr.text((pw + 16, 4), f"湿黏土柱 c = 350 Pa   H/H0 = {sd_c['h_rat'][fi]:.2f}", fill=(17, 17, 17), font=f_hdr)
        dr.text((W - 108, 7), f"t = {sd_s['t'][fi]:.2f} s", fill=(60, 60, 60), font=f_sub)
        arr = np.asarray(canvas, dtype=np.uint8)
        proc.stdin.write(arr.tobytes())
        if fi in key_idx:
            kfs.append(arr.copy())
    plt.close(fig)
    _close_ffmpeg(proc, 'column_slump')
    _write_keyframe_strip(kfs, out_kf, cols=3)

    res = {
        'mp4': str(out_mp4), 'keyframes': str(out_kf),
        'sand': {k: sd_s[k] for k in ('n_particles', 'final_h_ret', 'angle_deg', 'spread_ratio', 'finite')},
        'clay': {k: sd_c[k] for k in ('n_particles', 'final_h_ret', 'angle_deg', 'spread_ratio', 'finite')},
        'wall_time_s': round(time.perf_counter() - t0, 2),
    }
    print('[Video 3 Done]', json.dumps(res, ensure_ascii=False), flush=True)
    return res


# ===========================================================================
# VIDEO 4: 3D Discrete Gravel DEM (Compression + 11 deg vs 22 deg Chutes)
# ===========================================================================
def _stone_deform_setup(n_stones: int, radii: np.ndarray, seed: int = 12):
    tv, tf = _build_natural_cobble_template()
    nv, nf = tv.shape[0], tf.shape[0]
    rng = np.random.default_rng(seed)
    bands = np.array([0.34, 0.485, 0.635, 0.78, 0.92], dtype=np.float32)
    lv = np.empty((n_stones, nv, 3), dtype=np.float32)
    uvs = np.empty((n_stones * nv, 2), dtype=np.float32)
    faces = np.empty((n_stones * nf, 3), dtype=np.int32)
    for i in range(n_stones):
        sx, sy, sz = rng.uniform(0.86, 1.14, size=3).astype(np.float32)
        lv[i] = tv * np.array([sx, sy, sz], dtype=np.float32) * float(radii[i]) * 1.06
        u_b = float(bands[i % len(bands)])
        uvs[i * nv:(i + 1) * nv, 0] = u_b
        uvs[i * nv:(i + 1) * nv, 1] = rng.uniform(0.10, 0.90, size=nv).astype(np.float32)
        faces[i * nf:(i + 1) * nf] = tf + i * nv
    return lv, faces, uvs


def _transform_stones_batch(lv: np.ndarray, pos: np.ndarray, quat: np.ndarray) -> np.ndarray:
    qx, qy, qz, qw = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    R = np.stack([
        np.stack([1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)], axis=-1),
        np.stack([2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)], axis=-1),
        np.stack([2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)], axis=-1),
    ], axis=-2)
    return (np.einsum('kij,kvj->kvi', R, lv) + pos[:, None, :]).reshape(-1, 3).astype(np.float32)


def run_video4_gravel_dem(device: str = 'cuda', renderer: str = 'auto') -> dict[str, Any]:
    t0 = time.perf_counter()
    dev = torch.device(device)
    print('[Video 4] Simulating 3D Gravel DEM (compression + 11°/22° chutes)...', flush=True)

    fps = 30
    n_frames = 108  # 3.6 s
    dt_f = 1.0 / float(fps)

    # --- Part A: Indenter Compression inside 0.24 x 0.24 m oak box ---
    half_b = 0.120
    wt = 0.016
    sdf_box = ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(0.0),
            BoxObstacleSDF((-half_b - wt, 0.0, 0.07), (wt, half_b + 2 * wt, 0.08)),
            BoxObstacleSDF((+half_b + wt, 0.0, 0.07), (wt, half_b + 2 * wt, 0.08)),
            BoxObstacleSDF((0.0, -half_b - wt, 0.07), (half_b + 2 * wt, wt, 0.08)),
            BoxObstacleSDF((0.0, +half_b + wt, 0.07), (half_b + 2 * wt, wt, 0.08)),
        ],
        gravity_m_s2=(0.0, 0.0, -9.81),
    )
    rng = np.random.default_rng(77)
    sp_xy = 0.0195
    xs = np.arange(-half_b + 0.014, half_b - 0.010, sp_xy)
    ys = np.arange(-half_b + 0.014, half_b - 0.010, sp_xy)
    pts_l = []
    for k_layer in range(6):
        ox = 0.5 * sp_xy if (k_layer % 2 == 1) else 0.0
        oy = 0.5 * sp_xy if (k_layer % 2 == 1) else 0.0
        for x in xs:
            for y in ys:
                px = x + ox + rng.uniform(-0.002, 0.002)
                py = y + oy + rng.uniform(-0.002, 0.002)
                if abs(px) < half_b - 0.010 and abs(py) < half_b - 0.010:
                    pts_l.append((px, py, 0.011 + k_layer * 0.0165))
    init_p = np.asarray(pts_l, dtype=np.float32)
    radii_a = rng.uniform(0.0068, 0.0086, size=len(init_p)).astype(np.float32)
    dem_a = GranularDemGpuSolver(
        torch.from_numpy(init_p), sdf_box, batch=1, dt=0.004, substeps=36,
        radii=torch.from_numpy(radii_a), density=2600.0, youngs_modulus=2.4e6, poisson_ratio=0.25,
        restitution=0.10, mu=0.86, mu_roll=0.60, mu_wall=0.85, linear_damp=1.80, angular_damp=2.80,
        device=dev, dtype=torch.float32,
    )
    for _ in range(240):
        dem_a.step()
    dem_a.put_all_to_sleep(sleep_v=0.015, sleep_w=0.60, wake_v=0.018, calm_ticks=24)
    z_top_a = float(torch.quantile(dem_a.x[0, :, 2] + dem_a.radii, 0.90).item())
    pos_a0 = dem_a.x[0].cpu().numpy().copy()
    q_a0 = dem_a.q[0].cpu().numpy().copy()
    outer_mask = (np.abs(pos_a0[:, 0]) > 0.088) | (np.abs(pos_a0[:, 1]) > 0.088)

    pw_box, ph_box, hz_box = 0.076, 0.076, 0.015
    bh_a = torch.tensor([[0.5 * pw_box, 0.5 * pw_box, hz_box]], device=dev, dtype=torch.float32)
    bo_a = torch.tensor([0], device=dev, dtype=torch.int32)
    bq_a = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]], device=dev, dtype=torch.float32)
    br_a = torch.zeros((1, 1), device=dev, dtype=torch.float32)
    bm_a = torch.full((1, 1), 10.0, device=dev, dtype=torch.float32)

    z_hi_a = z_top_a + hz_box + 0.018
    z_lo_a = z_top_a + hz_box - 0.024
    pos_seq_a, q_seq_a, pz_seq_a, fz_seq_a = [], [], [], []
    prev_x_a, prev_q_a = pos_a0.copy(), q_a0.copy()
    pre_contact_max_disp_mm = 0.0
    outer_disp_frames, outer_rot_frames = [], []
    post_p98_disp_frames, post_p98_rot_frames = [], []
    for fi in range(n_frames):
        ts = fi * dt_f
        if ts < 1.4:
            u = ts / 1.4
            s = (u ** 3) * (10.0 - 15.0 * u + 6.0 * u * u)
            ds_du = 30.0 * u * u - 60.0 * (u ** 3) + 30.0 * (u ** 4)
            pz = z_hi_a + (z_lo_a - z_hi_a) * s
            vz = (z_lo_a - z_hi_a) * ds_du / 1.4
        elif ts < 1.9:
            pz, vz = z_lo_a, 0.0
        elif ts < 2.7:
            u = (ts - 1.9) / 0.8
            s = (u ** 3) * (10.0 - 15.0 * u + 6.0 * u * u)
            ds_du = 30.0 * u * u - 60.0 * (u ** 3) + 30.0 * (u ** 4)
            pz = z_lo_a + (z_hi_a - z_lo_a) * s
            vz = (z_hi_a - z_lo_a) * ds_du / 0.8
        else:
            pz, vz = z_hi_a, 0.0
        fz_acc = 0.0
        n_sub_f = 16
        for _ in range(n_sub_f):
            bx = torch.tensor([[[0.0, 0.0, pz]]], device=dev, dtype=torch.float32)
            bv = torch.tensor([[[0.0, 0.0, vz, 0.0, 0.0, 0.0]]], device=dev, dtype=torch.float32)
            w = dem_a.step(dt=dt_f / n_sub_f, substeps=18, body_x=bx, body_v=bv, body_radii=br_a, body_mass=bm_a, boxes=(bx, bq_a, bh_a, bo_a), body_mu=0.82)
            assert w is not None
            fz_acc += float(w[0, 0, 2].item())
        cx_a = dem_a.x[0].cpu().numpy().copy()
        cq_a = dem_a.q[0].cpu().numpy().copy()
        dx_f = np.linalg.norm(cx_a - prev_x_a, axis=-1) * 1000.0
        dot_q = np.clip(np.abs((cq_a * prev_q_a).sum(axis=-1)), 0.0, 1.0)
        dq_f = np.degrees(2.0 * np.arccos(dot_q))
        if 1 <= fi <= 12:
            pre_contact_max_disp_mm = max(pre_contact_max_disp_mm, float(dx_f.max()))
        outer_disp_frames.append(float(dx_f[outer_mask].mean()))
        outer_rot_frames.append(float(dq_f[outer_mask].mean()))
        if fi >= 95:
            post_p98_disp_frames.append(float(np.percentile(dx_f, 98)))
            post_p98_rot_frames.append(float(np.percentile(dq_f, 98)))
        prev_x_a, prev_q_a = cx_a, cq_a
        pos_seq_a.append(cx_a)
        q_seq_a.append(cq_a)
        pz_seq_a.append(pz)
        fz_seq_a.append(fz_acc / n_sub_f)
    disp_a = np.linalg.norm(pos_seq_a[-1] - pos_a0, axis=-1)
    n_moved_5mm = int((disp_a > 0.005).sum())
    awake_end_a = int(dem_a._awake[0].sum().item())
    fin_a = dem_a.check_finite()
    del dem_a
    torch.cuda.empty_cache()

    # --- Part B: Type-C Rolling Resistance Chutes (11 deg locked vs 22 deg rolling, theta_c=14.04 deg) ---
    g_mag = 9.81
    mu_roll_ch = 0.25
    chute_len = 0.34
    chute_hw = 0.055
    sdf_ch = ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(0.0),
            BoxObstacleSDF((chute_len * 0.5 + 0.015, 0.0, 0.03), (0.015, chute_hw + 0.02, 0.04)),
            BoxObstacleSDF((0.0, -chute_hw - 0.015, 0.03), (chute_len * 0.65, 0.015, 0.04)),
            BoxObstacleSDF((0.0, +chute_hw + 0.015, 0.03), (chute_len * 0.65, 0.015, 0.04)),
        ],
        gravity_m_s2=(0.0, 0.0, -g_mag),
    )
    row_x = np.array([-0.145, -0.118, -0.091], dtype=np.float32)
    row_y = np.array([-0.030, -0.010, 0.010, 0.030], dtype=np.float32)
    c_pts = np.array([(x, y, 0.0085) for x in row_x for y in row_y], dtype=np.float32)
    n_c = len(c_pts)
    r_c = np.full((n_c,), 0.0085, dtype=np.float32)

    chute_res = {}
    for tag, deg in (('deg11', 11.0), ('deg22', 22.0)):
        rad = math.radians(deg)
        dc = GranularDemGpuSolver(
            torch.from_numpy(c_pts), sdf_ch, batch=1, dt=dt_f / 16.0, substeps=36,
            radii=torch.from_numpy(r_c), density=2600.0, youngs_modulus=1.0e6, poisson_ratio=0.25,
            restitution=0.05, mu=0.90, mu_roll=mu_roll_ch, mu_wall=0.90,
            linear_damp=0.0, angular_damp=0.0,
            gravity=(g_mag * math.sin(rad), 0.0, -g_mag * math.cos(rad)),
            device=dev, dtype=torch.float64,
        )
        ps, qs = [], []
        for fi in range(n_frames):
            if fi > 0:
                for _ in range(16):
                    dc.step()
            ps.append(dc.x[0].cpu().numpy().astype(np.float32))
            qs.append(dc.q[0].cpu().numpy().astype(np.float32))
        chute_res[tag] = dict(
            pos=np.stack(ps), q=np.stack(qs),
            dx_mm=float((ps[-1][:, 0].mean() - ps[0][:, 0].mean()) * 1000.0),
            finite=dc.check_finite(),
        )
        del dc
        torch.cuda.empty_cache()

    # --- Render Left (Compression) ---
    pw, ph = 640, 440
    atlas = TextureAtlas(
        textures=[make_brushed_aluminum_texture(512), make_oak_wood_texture(512), make_serpworm_gravel_multimat_texture(1024)],
        tex_size=512,
    )
    alu_tid = atlas.texture_id('brushed_aluminum')
    oak_tid = atlas.texture_id('oak_wood')
    grv_tid = atlas.texture_id('serpworm_gravel')
    hdri = make_studio_softbox_hdri(256, 128, intensity=1.20)
    m_oak = PbrMaterial((0.92, 0.87, 0.80), metallic=0.0, roughness=0.52).with_texture(oak_tid, uv_scale=(1.4, 1.4), normal_strength=0.85)
    m_alu = PbrMaterial((0.88, 0.91, 0.95), metallic=0.88, roughness=0.22).with_texture(alu_tid, uv_scale=(2.0, 2.0), normal_strength=0.55)
    m_grv = PbrMaterial((1.0, 1.0, 1.0), metallic=0.0, roughness=0.80).with_texture(grv_tid, uv_scale=(1.0, 1.0), normal_strength=1.25)

    lv_a, f_a, uv_a = _stone_deform_setup(len(init_p), radii_a, seed=12)
    deform_a = DeformableMeshSpec(faces=f_a, num_vertices=lv_a.shape[0] * lv_a.shape[1], material=m_grv, uvs=uv_a, seg_id=200, two_sided=True)
    static_a = _make_bin_meshes(half_b, half_b, 0.11, wt, m_oak, z_floor=0.0)
    links_a = [
        LinkVisualSpec.box(0, (0.0, 0.0, 0.0), (0.5 * pw_box, 0.5 * pw_box, hz_box), m_alu, seg_id=50),
        LinkVisualSpec.cylinder(0, (0.0, 0.0, hz_box + 0.08), 0.011, 0.08, m_alu, axis='z', seg_id=51),
    ]
    cfg = PbrCameraCfg(
        width=pw, height=ph, fov_y_deg=34.0, supersample=2,
        shadow_samples=4, ao_samples=4, sun_azimuth_deg=38.0, sun_elevation_deg=32.0,
        sun_intensity=3.45, sun_color=(1.0, 0.93, 0.80),
        fill_intensity=0.25, fill_color=(0.76, 0.84, 0.96),
        ambient_scale=0.46, exposure=1.00, fog_density=0.001,
    )
    world_r = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=-0.036, mat_id=0)])
    cam_a = _make_pbr_camera(renderer, cfg, links_a, mesh_visuals=static_a, deformable_mesh=deform_a,
                             texture_atlas=atlas, hdri=hdri, world=world_r, batch=1, device=dev)
    cp_a = look_at_pose((0.02, -0.39, 0.27), (0.0, 0.0, 0.068), device=dev).reshape(1, 7)
    dt_va = torch.zeros((1, lv_a.shape[0] * lv_a.shape[1], 3), device=dev, dtype=torch.float32)
    bt_a = torch.zeros((1, 1, 7), device=dev, dtype=torch.float32)
    bt_a[0, 0, 6] = 1.0
    imgs_a = []
    for fi in range(n_frames):
        dt_va[0].copy_(torch.from_numpy(_transform_stones_batch(lv_a, pos_seq_a[fi], q_seq_a[fi])))
        bt_a[0, 0, 2] = float(pz_seq_a[fi])
        cam_a.render(bt_a, cp_a, deform_verts=dt_va)
        imgs_a.append(_grab_rgb_u8(cam_a).copy())
    _close_camera(cam_a)
    del cam_a
    torch.cuda.empty_cache()

    # --- Render Right (Twin Chutes in true 3D slopes: 11 deg upper vs 22 deg lower) ---
    lv_c1, f_c1, uv_c1 = _stone_deform_setup(n_c, r_c, seed=31)
    lv_c2, f_c2, uv_c2 = _stone_deform_setup(n_c, r_c, seed=32)
    nv_c = lv_c1.shape[0] * lv_c1.shape[1]
    f_ch = np.concatenate([f_c1, f_c2 + nv_c], axis=0)
    uv_ch = np.concatenate([uv_c1, uv_c2], axis=0)
    deform_ch = DeformableMeshSpec(faces=f_ch, num_vertices=2 * nv_c, material=m_grv, uvs=uv_ch, seg_id=201, two_sided=True)

    chute_deck = make_beveled_box_mesh((0.185, chute_hw + 0.008, 0.007), bevel=0.002, segments=2, uv_scale=1.5, name='chute_deck')
    chute_stop = make_beveled_box_mesh((0.010, chute_hw + 0.008, 0.022), bevel=0.002, segments=2, uv_scale=1.5, name='chute_stop')
    chute_specs = []
    chute_xforms = {}
    for idx, (tag, deg, y_off, z_off) in enumerate((('deg11', 11.0, 0.088, 0.145), ('deg22', 22.0, -0.088, 0.095))):
        q_ch = _quat_from_axis_angle((0.0, 1.0, 0.0), math.radians(deg))
        R_ch = _quat_to_rot(q_ch)
        t_ch = np.array([0.0, y_off, z_off], dtype=np.float32)
        chute_xforms[tag] = (R_ch, t_ch)
        deck_w = t_ch + R_ch @ np.array([0.0, 0.0, -0.007], dtype=np.float32)
        stop_w = t_ch + R_ch @ np.array([chute_len * 0.5 + 0.010, 0.0, 0.016], dtype=np.float32)
        chute_specs.append(MeshVisualSpec.static(chute_deck, m_alu, world_pos=tuple(deck_w), world_quat=tuple(q_ch), seg_id=20 + idx * 2))
        chute_specs.append(MeshVisualSpec.static(chute_stop, m_oak, world_pos=tuple(stop_w), world_quat=tuple(q_ch), seg_id=21 + idx * 2))

    cam_b = _make_pbr_camera(renderer, cfg, [], mesh_visuals=chute_specs, deformable_mesh=deform_ch,
                             texture_atlas=atlas, hdri=hdri, world=world_r, batch=1, device=dev)
    cp_b = look_at_pose((-0.02, -0.49, 0.28), (0.01, 0.0, 0.115), device=dev).reshape(1, 7)
    dt_vc = torch.zeros((1, 2 * nv_c, 3), device=dev, dtype=torch.float32)
    imgs_b = []
    for fi in range(n_frames):
        R1, t1 = chute_xforms['deg11']
        v1 = _transform_stones_batch(lv_c1, chute_res['deg11']['pos'][fi], chute_res['deg11']['q'][fi])
        v1_w = v1 @ R1.T + t1
        R2, t2 = chute_xforms['deg22']
        v2 = _transform_stones_batch(lv_c2, chute_res['deg22']['pos'][fi], chute_res['deg22']['q'][fi])
        v2_w = v2 @ R2.T + t2
        dt_vc[0].copy_(torch.from_numpy(np.concatenate([v1_w, v2_w], axis=0)))
        cam_b.render(None, cp_b, deform_verts=dt_vc)
        imgs_b.append(_grab_rgb_u8(cam_b).copy())
    _close_camera(cam_b)
    del cam_b
    torch.cuda.empty_cache()

    out_mp4 = OUT_DIR / '04_gravel_dem_compression_and_slope.mp4'
    out_kf = OUT_DIR / '04_gravel_dem_compression_and_slope_keyframes.png'
    W, H_plot = pw * 2, 130
    H = ph + H_plot
    proc = _open_ffmpeg_writer(out_mp4, W, H, fps)
    f_hdr = _font(17, bold=True)
    f_sub = _font(13, bold=False)

    ts_arr = np.arange(n_frames) * dt_f
    dx11_arr = np.array([(chute_res['deg11']['pos'][i, :, 0].mean() - chute_res['deg11']['pos'][0, :, 0].mean()) * 1000.0 for i in range(n_frames)])
    dx22_arr = np.array([(chute_res['deg22']['pos'][i, :, 0].mean() - chute_res['deg22']['pos'][0, :, 0].mean()) * 1000.0 for i in range(n_frames)])
    fz_arr = np.asarray(fz_seq_a)

    fig, axes = plt.subplots(1, 2, figsize=(W / 100.0, H_plot / 100.0), dpi=100)
    fig.patch.set_facecolor('#FFFFFF')
    fig.subplots_adjust(left=0.06, right=0.98, top=0.77, bottom=0.31, wspace=0.22)
    axes[0].set_xlim(0, 3.6); axes[0].set_ylim(-5, max(float(fz_arr.max()) * 1.15, 25.0))
    axes[0].set_xlabel('时间 t (s)', fontsize=9.2); axes[0].set_ylabel('法向反力 Fz (N)', fontsize=9.2)
    axes[0].set_title('砾石床压板挤压反力时程', fontsize=9.8, fontweight='bold')
    axes[0].grid(True, alpha=0.35)
    ln_fz, = axes[0].plot([], [], color='#1E3A5F', lw=2.0)

    axes[1].set_xlim(0, 3.6); axes[1].set_ylim(-10, max(float(dx22_arr.max()) * 1.15, 180.0))
    axes[1].set_xlabel('时间 t (s)', fontsize=9.2); axes[1].set_ylabel('平均下滑位移 (mm)', fontsize=9.2)
    axes[1].set_title('Type-C 滚动阻力临界角验证', fontsize=9.8, fontweight='bold')
    axes[1].grid(True, alpha=0.35)
    ln_d11, = axes[1].plot([], [], color='#374151', lw=2.0, linestyle='--', label='11° (<14.04° 自锁)')
    ln_d22, = axes[1].plot([], [], color='#8B2635', lw=2.2, label='22° (>14.04° 滚落)')
    lg_d = axes[1].legend(loc='center right', fontsize=8.4, frameon=False)
    strip = _FastPlotStrip(fig, axes, (ln_fz, ln_d11, ln_d22), (lg_d,))

    key_idx = {0, 18, 42, 60, 84, n_frames - 1}
    kfs = []
    for fi in range(n_frames):
        top = np.concatenate([imgs_a[fi], imgs_b[fi]], axis=1)
        plot_rgb = strip.render((
            (ts_arr[:fi + 1], fz_arr[:fi + 1]),
            (ts_arr[:fi + 1], dx11_arr[:fi + 1]),
            (ts_arr[:fi + 1], dx22_arr[:fi + 1]),
        ))
        arr = np.asarray(Image.fromarray(np.concatenate([top, plot_rgb], axis=0)), dtype=np.uint8)
        canvas = Image.fromarray(arr)
        dr = ImageDraw.Draw(canvas)
        dr.rectangle([0, 0, W, 30], fill=(255, 255, 255))
        dr.line([0, 30, W, 30], fill=(180, 180, 180), width=1)
        dr.line([pw, 0, pw, ph], fill=(255, 255, 255), width=3)
        dr.text((16, 4), f"三维碎石 DEM 压板挤压（{len(init_p)} 颗 · {n_moved_5mm} 颗位移>5 mm）", fill=(17, 17, 17), font=f_hdr)
        dr.text((pw + 16, 4), "滚动临界角 θc=14.04°（后槽 11° 自锁 / 前槽 22° 滚落）", fill=(17, 17, 17), font=f_hdr)
        dr.text((W - 102, 7), f"t = {ts_arr[fi]:.2f} s", fill=(60, 60, 60), font=f_sub)
        arr = np.asarray(canvas, dtype=np.uint8)
        proc.stdin.write(arr.tobytes())
        if fi in key_idx:
            kfs.append(arr.copy())
    plt.close(fig)
    _close_ffmpeg(proc, 'gravel_dem')
    _write_keyframe_strip(kfs, out_kf, cols=3)

    res = {
        'mp4': str(out_mp4), 'keyframes': str(out_kf),
        'compression': {
            'n_stones': int(len(init_p)),
            'n_moved_gt_5mm': n_moved_5mm,
            'peak_fz_n': round(float(fz_arr.max()), 2),
            'pre_contact_max_disp_mm': round(pre_contact_max_disp_mm, 4),
            'outer_mean_disp_mm': round(float(np.mean(outer_disp_frames)), 4),
            'outer_mean_rot_deg': round(float(np.mean(outer_rot_frames)), 3),
            'post_retract_p98_disp_mm': round(float(np.mean(post_p98_disp_frames)), 4),
            'post_retract_p98_rot_deg': round(float(np.mean(post_p98_rot_frames)), 3),
            'awake_end': awake_end_a,
            'finite': fin_a,
        },
        'chute_11deg_dx_mm': round(chute_res['deg11']['dx_mm'], 2),
        'chute_22deg_dx_mm': round(chute_res['deg22']['dx_mm'], 2),
        'finite_chutes': bool(chute_res['deg11']['finite'] and chute_res['deg22']['finite']),
        'wall_time_s': round(time.perf_counter() - t0, 2),
    }
    print('[Video 4 Done]', json.dumps(res, ensure_ascii=False), flush=True)
    return res


# ===========================================================================
# VIDEO 5: Cosserat Living Grass Canopy Wheel Bending & Elastic Rebound
# ===========================================================================
def run_video5_grass_rebound(device: str = 'cuda', renderer: str = 'auto') -> dict[str, Any]:
    t0 = time.perf_counter()
    dev = torch.device(device)
    print('[Video 5] Simulating Cosserat grass wheel sweep & elastic rebound...', flush=True)

    N_b = 2400
    M = 4
    layout = make_grass_meadow_layout(
        (-0.24, 0.24), (-0.11, 0.11), num_blades=N_b, num_segments=M,
        length_range_m=(0.068, 0.088), width_range_m=(0.0036, 0.0052),
        ei_range_nm2=(3.8e-6, 6.2e-6), natural_bend_deg_range=(4.0, 12.0),
        clump_fraction=0.65, seed=2026, dtype=torch.float32,
    )
    grass = GrassTurfGpuSolver(
        layout['root_xy'], layout['blade_len'], layout['blade_width'], layout['blade_ei'],
        blade_yaw=layout['blade_yaw'], dpsi_nat=layout['dpsi_nat'],
        num_segments=M, batch=1, dt=0.002, substeps=6,
        soil_x_range=(-0.26, 0.26), soil_y_range=(-0.13, 0.13), soil_grid_dims=(80, 40),
        blade_radius=0.0026, hinge_damp_ratio=1.05, plastic_gain=2.0, plastic_max_frac=0.10,
        device=dev, dtype=torch.float32,
    )
    r_xy_np = layout['root_xy'].cpu().numpy()
    mid_mask = (np.abs(r_xy_np[:, 0]) < 0.035) & (np.abs(r_xy_np[:, 1]) < 0.045)
    b_len_mid = float(layout['blade_len'][mid_mask].mean().item())

    fps = 30
    n_frames = 108  # 3.6 s
    dt_f = 1.0 / float(fps)
    r_w = 0.034
    half_len_w = 0.022
    bm = torch.tensor([[1.0]], device=dev, dtype=torch.float32)
    br = torch.tensor([[0.0]], device=dev, dtype=torch.float32)
    cr = torch.tensor([r_w], device=dev, dtype=torch.float32)
    co = torch.tensor([0], device=dev, dtype=torch.int32)

    dpsi_seq, xw_seq, zw_seq, h_mid_seq, fx_seq, t_seq = [], [], [], [], [], []
    finite = True
    for fi in range(n_frames):
        ts = fi * dt_f
        t_seq.append(ts)
        if ts < 1.9:
            u = ts / 1.9
            xw = 0.29 - 0.58 * u
            zw = 0.044
            vxw = -0.58 / 1.9
            vzw = 0.0
        elif ts < 2.2:
            u = (ts - 1.9) / 0.3
            xw = -0.29 - 0.06 * u
            zw = 0.044 + 0.14 * u
            vxw = -0.20
            vzw = 0.14 / 0.3
        else:
            xw, zw, vxw, vzw = -0.35, 0.20, 0.0, 0.0

        fx_acc = 0.0
        n_sub_f = 16  # 16 * 2.08ms = 1/30s
        dt_s = dt_f / n_sub_f
        for _ in range(n_sub_f):
            bx = torch.tensor([[[xw, 0.0, zw]]], device=dev, dtype=torch.float32)
            bv = torch.tensor([[[vxw, 0.0, vzw, 0.0, 0.0, 0.0]]], device=dev, dtype=torch.float32)
            ca = torch.tensor([[[xw, -half_len_w, zw]]], device=dev, dtype=torch.float32)
            cb = torch.tensor([[[xw, +half_len_w, zw]]], device=dev, dtype=torch.float32)
            w = grass.step(dt=dt_s, substeps=4, body_x=bx, body_v=bv, body_radii=br, body_mass=bm,
                           capsules=(ca, cb, cr, co), include_rootmat_contact=False)
            assert w is not None
            fx_acc += float(w[0, 0, 0].item())
        finite = finite and grass.check_finite()
        dpsi_seq.append(grass.dpsi[0].cpu().numpy().copy())
        xw_seq.append(xw)
        zw_seq.append(zw)
        fx_seq.append(fx_acc / n_sub_f)
        tips = grass.tip_positions()[0, mid_mask, 2].cpu().numpy()
        h_mid_seq.append(float(tips.mean() / b_len_mid))

    h_arr = np.asarray(h_mid_seq)
    fx_arr = np.asarray(fx_seq)
    min_h = float(h_arr.min())
    end_h = float(h_arr[-1])
    rebound_pct = 100.0 * (end_h - min_h) / max(h_arr[0] - min_h, 1e-4)

    # Render elevated 3/4 view via GpuPbrCamera (1280 width matches Videos 2-4)
    W, H_img, H_plot = 1280, 440, 140
    tex_gr = make_serpworm_grass_multimat_texture(1024)
    atlas = TextureAtlas(textures=[make_brushed_aluminum_texture(512), make_matte_rubber_texture(512), tex_gr], tex_size=512)
    alu_tid = atlas.texture_id('brushed_aluminum')
    rub_tid = atlas.texture_id('matte_rubber')
    gr_tid = atlas.texture_id('serpworm_grass')
    hdri = make_studio_softbox_hdri(256, 128, intensity=1.18)

    b_faces, b_uvs = GrassTurfGpuSolver.build_blade_mesh_topology(N_b, M, u_band=(0.53, 0.96), seed=2026)
    gr_mat = PbrMaterial((1.0, 1.0, 1.0), metallic=0.0, roughness=0.56).with_texture(gr_tid, normal_strength=0.90)
    deform = DeformableMeshSpec(faces=b_faces, num_vertices=N_b * (2 * M + 1), material=gr_mat, uvs=b_uvs, seg_id=200, two_sided=True)

    m_soil = PbrMaterial((0.08, 0.06, 0.04), metallic=0.0, roughness=0.94)
    slab = make_beveled_box_mesh((0.28, 0.14, 0.014), bevel=0.004, segments=2, uv_scale=1.5, name='turf_base')
    m_rub = PbrMaterial((0.14, 0.15, 0.17), metallic=0.0, roughness=0.72).with_texture(rub_tid, uv_scale=(2.0, 2.0), normal_strength=0.70)
    m_rim = PbrMaterial((0.86, 0.36, 0.10), metallic=0.25, roughness=0.35)
    m_alu = PbrMaterial((0.88, 0.91, 0.95), metallic=0.88, roughness=0.20).with_texture(alu_tid, uv_scale=(2.0, 2.0), normal_strength=0.50)

    links = [
        LinkVisualSpec.cylinder(0, (0.0, 0.0, 0.0), r_w, half_len_w + 0.008, m_rub, axis='y', seg_id=50),
        LinkVisualSpec.cylinder(0, (0.0, 0.0, 0.0), 0.025, half_len_w + 0.011, m_rim, axis='y', seg_id=51),
        LinkVisualSpec.cylinder(0, (0.0, 0.0, 0.0), 0.015, half_len_w + 0.014, m_alu, axis='y', seg_id=52),
    ]
    cfg = PbrCameraCfg(
        width=W, height=H_img, fov_y_deg=32.0, supersample=2,
        shadow_samples=4, ao_samples=4, sun_azimuth_deg=52.0, sun_elevation_deg=30.0,
        sun_intensity=3.45, sun_color=(1.0, 0.93, 0.80),
        fill_intensity=0.25, fill_color=(0.76, 0.84, 0.96),
        ambient_scale=0.46, exposure=1.04, fog_density=0.001,
    )
    world_r = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=-0.036, mat_id=0)])
    cam = _make_pbr_camera(renderer, cfg, links, mesh_visuals=[MeshVisualSpec.static(slab, m_soil, world_pos=(0.0, 0.0, -0.014), seg_id=10)],
                           deformable_mesh=deform, texture_atlas=atlas, hdri=hdri, world=world_r, batch=1, device=dev)
    cp = look_at_pose((0.04, -0.45, 0.23), (0.0, 0.0, 0.036), device=dev).reshape(1, 7)
    bt = torch.zeros((1, 1, 7), device=dev, dtype=torch.float32)
    bt[0, 0, 6] = 1.0

    out_mp4 = OUT_DIR / '05_grass_cosserat_wheel_rebound.mp4'
    out_kf = OUT_DIR / '05_grass_cosserat_wheel_rebound_keyframes.png'
    proc = _open_ffmpeg_writer(out_mp4, W, H_img + H_plot, fps)
    f_hdr = _font(17, bold=True)
    f_sub = _font(13, bold=False)

    fig, axes = plt.subplots(1, 2, figsize=(W / 100.0, H_plot / 100.0), dpi=100)
    fig.patch.set_facecolor('#FFFFFF')
    fig.subplots_adjust(left=0.07, right=0.97, top=0.77, bottom=0.29, wspace=0.24)
    ts_arr = np.asarray(t_seq)
    axes[0].set_xlim(0, 3.6); axes[0].set_ylim(0.15, 1.08)
    axes[0].set_xlabel('时间 t (s)', fontsize=9.2); axes[0].set_ylabel('归一化叶高 z_tip / L', fontsize=9.2)
    axes[0].set_title(f'中心草丛倒伏回弹（恢复率 {rebound_pct:.1f}%）', fontsize=9.8, fontweight='bold')
    axes[0].grid(True, alpha=0.35)
    ln_h, = axes[0].plot([], [], color='#1E8449', lw=2.2)

    axes[1].set_xlim(0, 3.6); axes[1].set_ylim(min(-0.5, float(fx_arr.min()) * 1.2), max(0.5, float(fx_arr.max()) * 1.2))
    axes[1].set_xlabel('时间 t (s)', fontsize=9.2); axes[1].set_ylabel('轮体阻力 Fx (N)', fontsize=9.2)
    axes[1].set_title('Cosserat 柔杆反作用阻力', fontsize=9.8, fontweight='bold')
    axes[1].grid(True, alpha=0.35)
    ln_fx, = axes[1].plot([], [], color='#2C5282', lw=2.0)
    strip = _FastPlotStrip(fig, axes, (ln_h, ln_fx))

    key_idx = {0, 20, 32, 44, 70, n_frames - 1}
    kfs = []
    for fi in range(n_frames):
        grass.dpsi[0].copy_(torch.from_numpy(dpsi_seq[fi]).to(dev))
        verts = grass.build_blade_mesh_verts()
        bt[0, 0, 0] = float(xw_seq[fi])
        bt[0, 0, 2] = float(zw_seq[fi])
        cam.render(bt, cp, deform_verts=verts)
        top = _grab_rgb_u8(cam).copy()
        plot_rgb = strip.render(((ts_arr[:fi + 1], h_arr[:fi + 1]), (ts_arr[:fi + 1], fx_arr[:fi + 1])))
        canvas = Image.fromarray(np.concatenate([top, plot_rgb], axis=0))
        dr = ImageDraw.Draw(canvas)
        dr.rectangle([0, 0, W, 28], fill=(255, 255, 255))
        dr.line([0, 28, W, 28], fill=(180, 180, 180), width=1)
        dr.text((16, 4), f"Cosserat 弹性草地单轮碾压回弹（{N_b} 株 4 段柔杆）  z/L={h_arr[fi]:.2f}", fill=(17, 17, 17), font=f_hdr)
        dr.text((W - 96, 6), f"t = {ts_arr[fi]:.2f} s", fill=(60, 60, 60), font=f_sub)
        arr = np.asarray(canvas, dtype=np.uint8)
        proc.stdin.write(arr.tobytes())
        if fi in key_idx:
            kfs.append(arr.copy())
    strip.close()
    _close_ffmpeg(proc, 'grass_rebound')
    _write_keyframe_strip(kfs, out_kf, cols=3)
    _close_camera(cam)
    del cam, grass
    torch.cuda.empty_cache()

    res = {
        'mp4': str(out_mp4), 'keyframes': str(out_kf),
        'n_blades': N_b, 'min_height_ratio': round(min_h, 3), 'end_height_ratio': round(end_h, 3),
        'rebound_recovery_pct': round(rebound_pct, 1), 'peak_drag_n': round(float(np.abs(fx_arr).max()), 3),
        'finite': finite, 'wall_time_s': round(time.perf_counter() - t0, 2),
    }
    print('[Video 5 Done]', json.dumps(res, ensure_ascii=False), flush=True)
    return res


def _build_composite_4panel_video_and_fig(summary: dict[str, Any]) -> None:
    ff = _find_ffmpeg()
    v2 = OUT_DIR / '02_bevameter_plate_compression.mp4'
    v3 = OUT_DIR / '03_column_slump_cohesion_compare.mp4'
    v4 = OUT_DIR / '04_gravel_dem_compression_and_slope.mp4'
    v5 = OUT_DIR / '05_grass_cosserat_wheel_rebound.mp4'
    out_mp4 = OUT_DIR / 'terrain_physics_validation_4panel.mp4'

    fc = (
        '[0:v]scale=800:450:force_original_aspect_ratio=decrease,pad=800:450:(ow-iw)/2:(oh-ih)/2:white,tpad=stop_mode=clone:stop_duration=1[v0];'
        '[1:v]scale=800:450:force_original_aspect_ratio=decrease,pad=800:450:(ow-iw)/2:(oh-ih)/2:white,tpad=stop_mode=clone:stop_duration=1[v1];'
        '[2:v]scale=800:450:force_original_aspect_ratio=decrease,pad=800:450:(ow-iw)/2:(oh-ih)/2:white,tpad=stop_mode=clone:stop_duration=1[v2];'
        '[3:v]scale=800:450:force_original_aspect_ratio=decrease,pad=800:450:(ow-iw)/2:(oh-ih)/2:white,tpad=stop_mode=clone:stop_duration=1[v3];'
        '[v0][v1]hstack=inputs=2[top];[v2][v3]hstack=inputs=2[bot];[top][bot]vstack=inputs=2[out]'
    )
    vcodec = ['-c:v', 'h264_nvenc', '-preset', 'p4', '-rc', 'vbr', '-cq', '19', '-b:v', '0'] if _has_h264_nvenc() else ['-c:v', 'libx264', '-crf', '18']
    cmd = [
        ff, '-y', '-nostats', '-loglevel', 'error',
        '-i', str(v2), '-i', str(v3), '-i', str(v4), '-i', str(v5),
        '-filter_complex', fc, '-map', '[out]', '-t', '3.6',
        *vcodec, '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)
    summary['composite_4panel_mp4'] = str(out_mp4)

    # Academic white-background 2x2 figure from peak/post-retraction keyframe cells
    def _crop_cell(kf_path: Path, cell_idx: int) -> np.ndarray:
        im = Image.open(kf_path).convert('RGB')
        arr = np.asarray(im)
        h, w, _ = arr.shape
        cw, ch = w // 3, h // 2
        r, c = cell_idx // 3, cell_idx % 3
        crop = Image.fromarray(arr[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw])
        return np.asarray(crop.resize((640, 290), Image.Resampling.LANCZOS))

    c_a = _crop_cell(OUT_DIR / '02_bevameter_plate_compression_keyframes.png', 5)  # retracted crater + full loop
    c_b = _crop_cell(OUT_DIR / '03_column_slump_cohesion_compare_keyframes.png', 5)  # settled slump
    c_c = _crop_cell(OUT_DIR / '04_gravel_dem_compression_and_slope_keyframes.png', 5)  # crater + rolled stones
    c_d = _crop_cell(OUT_DIR / '05_grass_cosserat_wheel_rebound_keyframes.png', 2)  # peak bend + curve

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.2), constrained_layout=True)
    fig.patch.set_facecolor('#FFFFFF')
    items = [
        (axes[0, 0], c_a, '(a) 力控压轮加载-卸载滞回（干沙 c=0 vs 湿黏土 c=1200 Pa）'),
        (axes[0, 1], c_b, '(b) 三维粒子坍塌对比（干沙 c=0 vs 湿黏土 c=350 Pa）'),
        (axes[1, 0], c_c, '(c) 碎石 DEM 挤压成坑与斜坡临界角（11° 自锁 / 22° 滚落）'),
        (axes[1, 1], c_d, '(d) Cosserat 草地单轮大挠度倒伏与回弹曲线'),
    ]
    for ax, img, cap in items:
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor('#888888'); sp.set_linewidth(0.7)
        ax.set_xlabel(cap, fontsize=10.2, labelpad=6)

    out_fig = OUT_DIR / 'terrain_physics_validation_4panel_keyframes.png'
    fig.savefig(out_fig, dpi=180, facecolor='#FFFFFF')
    plt.close(fig)
    summary['composite_4panel_png'] = str(out_fig)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_fig, ARTIFACT_DIR / 'terrain_physics_validation_4panel_keyframes.png')
    av_kf = OUT_DIR / '01_sand_column_avalanche_keyframes.png'
    if av_kf.exists():
        shutil.copy2(av_kf, ARTIFACT_DIR / '01_sand_column_avalanche_keyframes.png')
    v2_kf = OUT_DIR / '02_bevameter_plate_compression_keyframes.png'
    if v2_kf.exists():
        shutil.copy2(v2_kf, ARTIFACT_DIR / '02_bevameter_plate_compression_keyframes_smooth.png')
    v3_kf = OUT_DIR / '03_column_slump_cohesion_compare_keyframes.png'
    if v3_kf.exists():
        shutil.copy2(v3_kf, ARTIFACT_DIR / '03_column_slump_cohesion_compare_keyframes_3d.png')
    v4_kf = OUT_DIR / '04_gravel_dem_compression_and_slope_keyframes.png'
    if v4_kf.exists():
        shutil.copy2(v4_kf, ARTIFACT_DIR / '04_gravel_dem_compression_and_slope_keyframes_smooth.png')


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summ_path = OUT_DIR / 'terrain_validation_video_summary.json'
    only_v2 = '--only-v2' in sys.argv
    only_v3 = '--only-v3' in sys.argv
    only_v4 = '--only-v4' in sys.argv
    renderer = 'auto'
    for i, a in enumerate(sys.argv):
        if a == '--renderer' and i + 1 < len(sys.argv):
            renderer = sys.argv[i + 1]
    t_all = time.perf_counter()
    if (only_v2 or only_v3 or only_v4) and summ_path.is_file():
        summary = json.loads(summ_path.read_text(encoding='utf-8'))
        if only_v2:
            summary['video2_bevameter'] = run_video2_bevameter(renderer=renderer)
        if only_v3:
            summary['video3_column_slump'] = run_video3_column_slump(renderer=renderer)
        if only_v4:
            summary['video4_gravel_dem'] = run_video4_gravel_dem(renderer=renderer)
    else:
        summary = {}
        summary['video2_bevameter'] = run_video2_bevameter(renderer=renderer)
        summary['video3_column_slump'] = run_video3_column_slump(renderer=renderer)
        summary['video4_gravel_dem'] = run_video4_gravel_dem(renderer=renderer)
        summary['video5_grass_rebound'] = run_video5_grass_rebound(renderer=renderer)
    _build_composite_4panel_video_and_fig(summary)
    summary['total_wall_time_s'] = round(time.perf_counter() - t_all, 2)
    summ_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'[ALL DONE] {summ_path} ({summary["total_wall_time_s"]} s)', flush=True)


if __name__ == '__main__':
    main()
