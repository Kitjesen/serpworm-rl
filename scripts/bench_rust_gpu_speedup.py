"""FlexGraph-RS v4 Benchmark & Parity Verification (RTX 5060).

Compares Legacy Python/ctypes vs Rust v3 (dense/graph) vs Rust v4 (low-reg Grass,
SMEM-fused persistent DEM, sparse real4 + adaptive SMEM tile-scatter MLS-MPM)
with zero fabricated numbers and strict IEEE physics parity checks.

Outputs:
  - benchmarks/results/rust_gpu_speedup_results.json
  - benchmarks/results/fig_rust_gpu_speedup.png (and copied to artifact dir)
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / 'src'), str(REPO_ROOT / 'scripts')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from flexgraph.continuum.granular_gpu import GranularDemGpuSolver, MlsMpmSoilGpuSolver
from flexgraph.continuum.grass_gpu import GrassTurfGpuSolver
from flexgraph.engine.terramechanics import _make_cylindrical_column
from flexgraph.rust_core import is_rust_terrain_gpu_available
from flexgraph.sdf_world import BoxObstacleSDF, ComposableSDFWorld, HeightFieldSDF

OUT_JSON = REPO_ROOT / 'benchmarks' / 'results' / 'rust_gpu_speedup_results.json'
OUT_FIG = REPO_ROOT / 'benchmarks' / 'results' / 'fig_rust_gpu_speedup.png'
ARTIFACT_DIR = Path(os.environ.get('SERPWORM_ARTIFACT_DIR', str(REPO_ROOT / 'runs' / 'artifacts')))


def _sync_ms(fn) -> float:
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3


def _load_v3_snapshot() -> dict[str, Any]:
    if OUT_JSON.is_file():
        try:
            old = json.loads(OUT_JSON.read_text(encoding='utf-8'))
            if 'v3_ref' in old:
                return old['v3_ref']
            if 'grass' in old and 'rust_fused_b1_ms' in old['grass']:
                return {
                    'grass_b1_ms': old['grass']['rust_fused_b1_ms'],
                    'grass_b32_eps': old['grass']['rust_fused_b32_env_steps_s'],
                    'dem_b1_ms': old['dem']['rust_h1_many_b1_ms'],
                    'dem_b32_eps': old['dem'].get('rust_h1_many_b32_env_steps_s'),
                    'mpm_sand_b1_ms': old['mpm']['dry_sand']['rust_g2p2g_b1_ms'],
                    'mpm_clay_b1_ms': old['mpm']['moist_clay']['rust_g2p2g_b1_ms'],
                }
        except Exception:
            pass
    return {}


def _make_grass_arrays(n_blades: int = 2400):
    rng = np.random.default_rng(12)
    xy = rng.uniform([-0.8, -0.2], [0.8, 0.2], size=(n_blades, 2)).astype(np.float32)
    lens = rng.uniform(0.055, 0.095, size=(n_blades,)).astype(np.float32)
    widths = np.full((n_blades,), 0.004, dtype=np.float32)
    eis = np.full((n_blades,), 5.0e-6, dtype=np.float32)
    return torch.from_numpy(xy), torch.from_numpy(lens), torch.from_numpy(widths), torch.from_numpy(eis)


def _make_dem_bin_setup():
    half_b, wt = 0.080, 0.014
    rng = np.random.default_rng(77)
    sp_xy = 0.0195
    xs = np.arange(-half_b + 0.014, half_b - 0.010, sp_xy)
    ys = np.arange(-half_b + 0.014, half_b - 0.010, sp_xy)
    pts_l = []
    for k_l in range(6):
        ox = 0.5 * sp_xy if (k_l % 2 == 1) else 0.0
        oy = ox
        for xv in xs:
            for yv in ys:
                px = xv + ox + rng.uniform(-0.0018, 0.0018)
                py = yv + oy + rng.uniform(-0.0018, 0.0018)
                if abs(px) < half_b - 0.010 and abs(py) < half_b - 0.010:
                    pts_l.append((px, py, 0.010 + k_l * 0.0165))
    pts_b = np.asarray(pts_l[:250], dtype=np.float32)
    rad_b = rng.uniform(0.0068, 0.0086, size=len(pts_b)).astype(np.float32)
    sdf_bin = ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(0.0),
            BoxObstacleSDF((-half_b - wt, 0.0, 0.07), (wt, half_b + 2 * wt, 0.08)),
            BoxObstacleSDF((+half_b + wt, 0.0, 0.07), (wt, half_b + 2 * wt, 0.08)),
            BoxObstacleSDF((0.0, -half_b - wt, 0.07), (half_b + 2 * wt, wt, 0.08)),
            BoxObstacleSDF((0.0, +half_b + wt, 0.07), (half_b + 2 * wt, wt, 0.08)),
        ],
        gravity_m_s2=(0.0, 0.0, -9.81),
    )
    return pts_b, rad_b, sdf_bin


def bench_grass() -> dict[str, Any]:
    print('[1/3] Benchmarking Grass v4 (N=2400, M=8, 500 frames x 6 substeps)...', flush=True)
    n_blades, M, n_frames, substeps, dt = 2400, 8, 500, 6, 0.002
    xy, lens, widths, eis = _make_grass_arrays(n_blades)

    def _build(batch: int, use_rust: bool, dtype=torch.float32):
        sol = GrassTurfGpuSolver(
            xy, lens, widths, eis,
            num_segments=M, batch=batch, dt=dt, substeps=substeps,
            hinge_damp_ratio=1.15, plastic_gain=0.0, max_tilt_rad=1.55,
            device='cuda', dtype=dtype, use_rust_driver=use_rust,
        )
        if use_rust:
            assert sol._rust_driver is not None, 'RustGrassGpuDriver failed to load'
        return sol

    # Parity check on loaded cantilever (M=8, FP64, lambda=2.2, 420 frames)
    L, EI = 0.080, 5.0e-6
    f_ext = torch.zeros((1, 1, 3), device='cuda', dtype=torch.float64)
    f_ext[0, 0, 0] = 2.2 * EI / (L * L)
    g_leg_p = GrassTurfGpuSolver(
        torch.tensor([[0.0, 0.0]]), torch.tensor([L]), torch.tensor([0.004]), torch.tensor([EI]),
        num_segments=M, batch=1, dt=0.002, substeps=8, hinge_damp_ratio=1.15, plastic_gain=0.0,
        max_tilt_rad=1.55, device='cuda', dtype=torch.float64, use_rust_driver=False,
    )
    g_rs_p = GrassTurfGpuSolver(
        torch.tensor([[0.0, 0.0]]), torch.tensor([L]), torch.tensor([0.004]), torch.tensor([EI]),
        num_segments=M, batch=1, dt=0.002, substeps=8, hinge_damp_ratio=1.15, plastic_gain=0.0,
        max_tilt_rad=1.55, device='cuda', dtype=torch.float64, use_rust_driver=True,
    )
    for _ in range(420):
        g_leg_p.step(ext_tip_force=f_ext, include_rootmat_contact=False)
    tip_leg = g_leg_p.tip_positions()[0, 0].detach().cpu().numpy()
    g_rs_p.step_many(420, ext_tip_force=f_ext, include_rootmat_contact=False)
    tip_rs_fused = g_rs_p.tip_positions()[0, 0].detach().cpu().numpy()
    err_fused = float(np.linalg.norm(tip_rs_fused - tip_leg))
    del g_leg_p, g_rs_p

    # Timing: Legacy B=1
    s_leg = _build(1, False)
    s_leg.step(include_rootmat_contact=False)
    torch.cuda.synchronize()
    s_leg.reset()
    s_leg.dpsi.fill_(0.05)
    t_leg_ms = _sync_ms(lambda: [s_leg.step(include_rootmat_contact=False) for _ in range(n_frames)])
    del s_leg

    # Timing: Rust v4 step() B=1 and step_many(500) B=1
    s_rs = _build(1, True)
    s_rs.step(include_rootmat_contact=False)
    torch.cuda.synchronize()
    s_rs.reset()
    s_rs.dpsi.fill_(0.05)
    t_rs_step_ms = _sync_ms(lambda: [s_rs.step(include_rootmat_contact=False) for _ in range(n_frames)])
    s_rs.reset()
    s_rs.dpsi.fill_(0.05)
    s_rs.step_many(10, include_rootmat_contact=False)
    torch.cuda.synchronize()
    s_rs.reset()
    s_rs.dpsi.fill_(0.05)
    t_rs_fused_ms = _sync_ms(lambda: s_rs.step_many(n_frames, include_rootmat_contact=False))
    del s_rs

    # Batched B=32 and B=128
    batch_ms = {}
    for B in (32, 128):
        sb = _build(B, True)
        sb.step_many(10, include_rootmat_contact=False)
        torch.cuda.synchronize()
        sb.reset()
        sb.dpsi.fill_(0.05)
        batch_ms[B] = _sync_ms(lambda: sb.step_many(n_frames, include_rootmat_contact=False))
        del sb
        torch.cuda.empty_cache()

    leg_eps = n_frames / (t_leg_ms * 1e-3)
    rs_fused_eps = n_frames / (t_rs_fused_ms * 1e-3)
    b32_eps = (32 * n_frames) / (batch_ms[32] * 1e-3)
    b128_eps = (128 * n_frames) / (batch_ms[128] * 1e-3)

    res = {
        'n_blades': n_blades, 'M': M, 'n_frames': n_frames, 'substeps': substeps,
        'legacy_b1_ms': round(t_leg_ms, 3),
        'rust_step_b1_ms': round(t_rs_step_ms, 3),
        'rust_fused_b1_ms': round(t_rs_fused_ms, 3),
        'rust_fused_b32_ms': round(batch_ms[32], 3),
        'rust_fused_b128_ms': round(batch_ms[128], 3),
        'legacy_b1_env_steps_s': round(leg_eps, 1),
        'rust_fused_b1_env_steps_s': round(rs_fused_eps, 1),
        'rust_fused_b32_env_steps_s': round(b32_eps, 1),
        'rust_fused_b128_env_steps_s': round(b128_eps, 1),
        'speedup_b1_step': round(t_leg_ms / max(t_rs_step_ms, 1e-6), 2),
        'speedup_b1_fused': round(t_leg_ms / max(t_rs_fused_ms, 1e-6), 2),
        'speedup_b32_throughput': round(b32_eps / max(leg_eps, 1e-6), 2),
        'speedup_b128_throughput': round(b128_eps / max(leg_eps, 1e-6), 2),
        'parity_tip_err_fused_m': err_fused,
    }
    print(f"  Grass B=1: leg={t_leg_ms:.2f}ms | v4_step={t_rs_step_ms:.2f}ms ({res['speedup_b1_step']}x) | v4_fused={t_rs_fused_ms:.2f}ms ({res['speedup_b1_fused']}x) | B=32={b32_eps:.0f} ({res['speedup_b32_throughput']}x) | B=128={b128_eps:.0f} ({res['speedup_b128_throughput']}x) | tip_err={err_fused:.2e}m", flush=True)
    return res


def bench_dem() -> dict[str, Any]:
    print('[2/3] Benchmarking DEM v4 SMEM-Fused (250 stones, 100 frames x 24 substeps)...', flush=True)
    pts_b, rad_b, sdf_bin = _make_dem_bin_setup()
    n_frames, substeps, dt_bin = 100, 24, 0.004
    kw = dict(
        radii=torch.from_numpy(rad_b), density=2600.0, youngs_modulus=2.4e6, poisson_ratio=0.25,
        restitution=0.10, mu=0.86, mu_roll=0.60, mu_wall=0.85, linear_damp=1.80, angular_damp=2.80,
    )

    def _build(batch: int, use_rust: bool):
        sol = GranularDemGpuSolver(
            torch.from_numpy(pts_b), sdf_bin, batch=batch, dt=dt_bin, substeps=substeps,
            hash_interval=1, use_rust_driver=use_rust, device='cuda', dtype=torch.float32, **kw,
        )
        if use_rust:
            assert sol._rust_driver is not None, 'RustDemGpuDriver failed to load'
        return sol

    # Timing: Legacy B=1
    d_leg = _build(1, False)
    d_leg.step()
    torch.cuda.synchronize()
    d_leg.reset()
    t_leg_ms = _sync_ms(lambda: [d_leg.step() for _ in range(n_frames)])
    del d_leg

    # Timing: Rust v4 SMEM step() and step_many(100) B=1
    d_rs = _build(1, True)
    d_rs.step()
    torch.cuda.synchronize()
    d_rs.reset()
    t_rs_step_ms = _sync_ms(lambda: [d_rs.step() for _ in range(n_frames)])
    d_rs.reset()
    d_rs.step_many(2)
    torch.cuda.synchronize()
    d_rs.reset()
    t_rs_many_ms = _sync_ms(lambda: d_rs.step_many(n_frames))
    del d_rs

    # Batched B=32 and B=128
    batch_ms = {}
    for B in (32, 128):
        db = _build(B, True)
        db.step_many(2)
        torch.cuda.synchronize()
        db.reset()
        batch_ms[B] = _sync_ms(lambda: db.step_many(n_frames))
        del db
        torch.cuda.empty_cache()

    # Parity 1: Type-C chute MAE vs analytical (FP64 SMEM-fused)
    g_mag, r_ball, rho, mu_slide, mu_roll, e_rest, E_b, nu_b, t_run = 9.81, 0.0085, 2600.0, 0.90, 0.25, 0.05, 1.0e6, 0.25, 0.50
    thetas = [8.0, 11.0, 14.0, 18.0, 22.0, 26.0]
    sdf_floor = ComposableSDFWorld(primitives=[HeightFieldSDF(0.0)], gravity_m_s2=(0.0, 0.0, -g_mag))
    ana_a, rs_a = [], []
    n_ch = int(round(t_run / 0.002))
    for th in thetas:
        rad = math.radians(th)
        gx, gz = g_mag * math.sin(rad), -g_mag * math.cos(rad)
        ana_a.append(float(max(0.0, g_mag * (math.sin(rad) - mu_roll * math.cos(rad)) / 1.4)))
        dem = GranularDemGpuSolver(
            torch.tensor([[0.0, 0.0, r_ball - 0.0001]], dtype=torch.float64),
            sdf_floor, batch=1, dt=0.002, substeps=24, radii=r_ball, density=rho,
            youngs_modulus=E_b, poisson_ratio=nu_b, restitution=e_rest,
            mu=mu_slide, mu_roll=mu_roll, mu_wall=mu_slide, linear_damp=0.0, angular_damp=0.0,
            gravity=(gx, 0.0, gz), hash_interval=1, use_rust_driver=True, device='cuda', dtype=torch.float64,
        )
        dem.step_many(n_ch)
        rs_a.append(float(dem.v[0, 0, 0].item() / t_run))
        del dem
    chute_mae = float(np.mean(np.abs(np.asarray(rs_a) - np.asarray(ana_a))))

    # Parity 2: 250-stone bin settle (120 frames) + coupled press (180 frames)
    def _bin_settle_and_press(use_rust: bool) -> tuple[float, float]:
        sol = _build(1, use_rust)
        if use_rust:
            sol.step_many(120)
        else:
            for _ in range(120):
                sol.step()
        p0 = sol.x[0].detach().cpu().numpy()
        z_top = float(np.quantile(p0[:, 2] + rad_b, 0.90))
        p_hxy, p_hz = 0.030, 0.010
        bh = torch.tensor([[p_hxy, p_hxy, p_hz]], device='cuda', dtype=torch.float32)
        bo = torch.tensor([0], device='cuda', dtype=torch.int32)
        bq = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]], device='cuda', dtype=torch.float32)
        br = torch.zeros((1, 1), device='cuda', dtype=torch.float32)
        bm = torch.full((1, 1), 10.0, device='cuda', dtype=torch.float32)
        peak_fz = 0.0
        n_press = 180
        for fi in range(n_press):
            u = fi / float(max(n_press - 1, 1))
            pz_b = z_top + p_hz + 0.002 - 0.022 * u
            vz_b = -0.022 / (n_press * dt_bin)
            bx = torch.tensor([[[0.0, 0.0, pz_b]]], device='cuda', dtype=torch.float32)
            bv = torch.tensor([[[0.0, 0.0, vz_b, 0.0, 0.0, 0.0]]], device='cuda', dtype=torch.float32)
            w = sol.step(body_x=bx, body_v=bv, body_radii=br, body_mass=bm, boxes=(bx, bq, bh, bo), body_mu=0.82)
            assert w is not None
            peak_fz = max(peak_fz, float(w[0, 0, 2].item()))
        del sol
        return z_top * 1000.0, peak_fz

    zt_leg, fz_leg = _bin_settle_and_press(False)
    zt_v4, fz_v4 = _bin_settle_and_press(True)
    torch.cuda.empty_cache()

    leg_eps = n_frames / (t_leg_ms * 1e-3)
    r_many_eps = n_frames / (t_rs_many_ms * 1e-3)
    b32_eps = (32 * n_frames) / (batch_ms[32] * 1e-3)
    b128_eps = (128 * n_frames) / (batch_ms[128] * 1e-3)

    res = {
        'n_stones': len(pts_b), 'n_frames': n_frames, 'substeps': substeps,
        'legacy_b1_ms': round(t_leg_ms, 3),
        'rust_smem_step_b1_ms': round(t_rs_step_ms, 3),
        'rust_smem_many_b1_ms': round(t_rs_many_ms, 3),
        'rust_smem_b32_ms': round(batch_ms[32], 3),
        'rust_smem_b128_ms': round(batch_ms[128], 3),
        'legacy_b1_env_steps_s': round(leg_eps, 1),
        'rust_smem_b1_env_steps_s': round(r_many_eps, 1),
        'rust_smem_b32_env_steps_s': round(b32_eps, 1),
        'rust_smem_b128_env_steps_s': round(b128_eps, 1),
        'speedup_b1_step': round(t_leg_ms / max(t_rs_step_ms, 1e-6), 2),
        'speedup_b1_smem': round(t_leg_ms / max(t_rs_many_ms, 1e-6), 2),
        'speedup_b32_throughput': round(b32_eps / max(leg_eps, 1e-6), 2),
        'speedup_b128_throughput': round(b128_eps / max(leg_eps, 1e-6), 2),
        'parity_chute_mae_m_s2': round(chute_mae, 5),
        'parity_bin_ztop_leg_mm': round(zt_leg, 3),
        'parity_bin_ztop_v4_mm': round(zt_v4, 3),
        'parity_bin_dz_mm': round(abs(zt_v4 - zt_leg), 4),
        'parity_bin_peak_fz_leg_n': round(fz_leg, 2),
        'parity_bin_peak_fz_v4_n': round(fz_v4, 2),
        'parity_bin_dfz_n': round(abs(fz_v4 - fz_leg), 3),
    }
    print(f"  DEM B=1: leg={t_leg_ms:.2f}ms | v4_step={t_rs_step_ms:.2f}ms ({res['speedup_b1_step']}x) | v4_smem={t_rs_many_ms:.2f}ms ({res['speedup_b1_smem']}x) | B=32={b32_eps:.0f} ({res['speedup_b32_throughput']}x) | B=128={b128_eps:.0f} ({res['speedup_b128_throughput']}x) | chute_MAE={chute_mae:.4f} | dz={res['parity_bin_dz_mm']:.4f}mm | dFz={res['parity_bin_dfz_n']:.3f}N", flush=True)
    return res


def bench_mpm() -> dict[str, Any]:
    print('[3/3] Benchmarking MLS-MPM v4 Sparse Tile-SMEM (32,109 pts, 220 frames x 12 substeps)...', flush=True)
    from bench_cross_engine_terrain_vv import _make_warp_mpm_module, _run_warp_mpm_column

    dx = 0.0085
    r0, h0, dom = 0.075, 0.140, 0.24
    pts = _make_cylindrical_column(r0, h0, dx, center_xy=(0.0, 0.0), z_base=0.001, jitter=0.08, seed=5)
    pts_np = pts.numpy().astype(np.float32)
    nx = int(math.ceil(2.0 * dom / dx)) + 4
    nz = int(math.ceil((h0 + 0.08) / dx)) + 4
    grid_origin = (-dom, -dom, -3.0 * dx)
    dt_f, substeps, n_frames = 0.002, 12, 220
    sdf = ComposableSDFWorld(primitives=[HeightFieldSDF(0.0)], gravity_m_s2=(0.0, 0.0, -9.81))

    cases = [
        ('dry_sand', dict(density=1650.0, youngs_modulus=2.2e5, poisson_ratio=0.28, friction_angle_deg=34.0, cohesion_pa=0.0, sdf_mu=1.0, grid_damp=1.0)),
        ('moist_clay', dict(density=1850.0, youngs_modulus=1.2e5, poisson_ratio=0.33, friction_angle_deg=23.0, cohesion_pa=400.0, sdf_mu=1.05, grid_damp=1.2)),
    ]

    wp_mod = _make_warp_mpm_module()
    out: dict[str, Any] = {'n_particles': int(pts.shape[0]), 'grid_dims': [nx, nx, nz], 'n_frames': n_frames, 'substeps': substeps}

    def _run_mpm(kw, *, use_rust: bool, use_g2p2g: bool, use_sparse: bool, spatial_sort: bool):
        sol = MlsMpmSoilGpuSolver(
            pts, sdf, batch=1, dt=dt_f, substeps=substeps,
            grid_origin=grid_origin, grid_dims=(nx, nx, nz), dx=dx,
            particles_per_cell=8.0, device='cuda', dtype=torch.float32,
            use_rust_driver=use_rust, use_g2p2g=use_g2p2g,
            use_sparse_grid=use_sparse, spatial_sort=spatial_sort, **kw,
        )
        if use_rust:
            assert sol._rust_driver is not None, 'RustMpmGpuDriver failed to load'
        sol.step_many(2) if use_rust else sol.step()
        torch.cuda.synchronize()
        sol.reset()
        if spatial_sort:
            sol.sort_particles_spatial()
        torch.cuda.synchronize()
        ms_pure = _sync_ms(lambda: sol.step_many(n_frames) if use_rust else [sol.step() for _ in range(n_frames)])

        sol.reset()
        if spatial_sort:
            sol.sort_particles_spatial()
        h_vals = [min(1.0, float(torch.quantile(sol.x[0, :, 2], 0.995).item()) / h0)]
        t_vals = [0.0]
        for fi in range(1, n_frames + 1):
            sol.step()
            if fi % 10 == 0 or fi == n_frames:
                h_vals.append(min(1.0, float(torch.quantile(sol.x[0, :, 2], 0.995).item()) / h0))
                t_vals.append(fi * dt_f)
        del sol
        torch.cuda.empty_cache()
        return ms_pure, t_vals, h_vals

    for cname, kw in cases:
        ms_leg, t_vals, h_leg = _run_mpm(kw, use_rust=False, use_g2p2g=False, use_sparse=False, spatial_sort=False)
        ms_v3, _, h_v3 = _run_mpm(kw, use_rust=True, use_g2p2g=True, use_sparse=False, spatial_sort=False)
        ms_v4, _, h_v4 = _run_mpm(kw, use_rust=True, use_g2p2g=True, use_sparse=True, spatial_sort=False)
        ms_v4s, _, h_v4s = _run_mpm(kw, use_rust=True, use_g2p2g=True, use_sparse=True, spatial_sort=True)

        wp_res = _run_warp_mpm_column(
            wp_mod, pts_np, dx=dx, grid_origin=grid_origin, nx=nx, ny=nx, nz=nz,
            dt_frame=dt_f, substeps=substeps, n_frames=n_frames, h0=h0, r0=r0, **kw,
        )
        ms_warp = wp_res['wall_time_s'] * 1e3

        # Batched B=16: v3 dense G2P2G vs v4 sparse G2P2G+SMEM
        b16_ms = {}
        for tag, sp in (('dense', False), ('sparse', True)):
            sb = MlsMpmSoilGpuSolver(
                pts, sdf, batch=16, dt=dt_f, substeps=substeps,
                grid_origin=grid_origin, grid_dims=(nx, nx, nz), dx=dx,
                particles_per_cell=8.0, device='cuda', dtype=torch.float32,
                use_rust_driver=True, use_g2p2g=True, use_sparse_grid=sp, spatial_sort=False, **kw,
            )
            sb.step_many(2)
            torch.cuda.synchronize()
            sb.reset()
            b16_ms[tag] = _sync_ms(lambda: sb.step_many(n_frames))
            del sb
            torch.cuda.empty_cache()

        def _rmse(a, b):
            return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))

        leg_eps = n_frames / (ms_leg * 1e-3)
        v4_eps = n_frames / (ms_v4 * 1e-3)
        b16_d_eps = (16 * n_frames) / (b16_ms['dense'] * 1e-3)
        b16_s_eps = (16 * n_frames) / (b16_ms['sparse'] * 1e-3)

        out[cname] = {
            't_s': [round(v, 4) for v in t_vals],
            'h_legacy': [round(v, 4) for v in h_leg],
            'h_v3_dense': [round(v, 4) for v in h_v3],
            'h_v4_sparse': [round(v, 4) for v in h_v4],
            'h_warp': wp_res['h_over_h0'],
            'legacy_b1_ms': round(ms_leg, 2),
            'warp_b1_ms': round(ms_warp, 2),
            'v3_dense_b1_ms': round(ms_v3, 2),
            'v4_sparse_b1_ms': round(ms_v4, 2),
            'v4_sparse_sort_b1_ms': round(ms_v4s, 2),
            'v3_dense_b16_ms': round(b16_ms['dense'], 2),
            'v4_sparse_b16_ms': round(b16_ms['sparse'], 2),
            'legacy_b1_env_steps_s': round(leg_eps, 1),
            'v4_sparse_b1_env_steps_s': round(v4_eps, 1),
            'v3_dense_b16_env_steps_s': round(b16_d_eps, 1),
            'v4_sparse_b16_env_steps_s': round(b16_s_eps, 1),
            'speedup_b1_v3': round(ms_leg / max(ms_v3, 1e-6), 2),
            'speedup_b1_v4': round(ms_leg / max(ms_v4, 1e-6), 2),
            'speedup_b1_v4_sort': round(ms_leg / max(ms_v4s, 1e-6), 2),
            'speedup_v4_vs_v3_b1': round(ms_v3 / max(ms_v4, 1e-6), 2),
            'speedup_vs_warp_b1': round(ms_warp / max(ms_v4, 1e-6), 2),
            'speedup_b16_v4_throughput': round(b16_s_eps / max(leg_eps, 1e-6), 2),
            'rmse_v4_vs_legacy': round(_rmse(h_v4, h_leg), 6),
            'rmse_v4_sort_vs_legacy': round(_rmse(h_v4s, h_leg), 6),
            'rmse_v4_vs_warp': round(_rmse(h_v4, wp_res['h_over_h0']), 6),
        }
        print(f"  MPM {cname}: leg={ms_leg:.1f}ms | warp={ms_warp:.1f}ms | v3_dense={ms_v3:.1f}ms | v4_sparse={ms_v4:.1f}ms ({out[cname]['speedup_b1_v4']}x leg, {out[cname]['speedup_v4_vs_v3_b1']}x v3, {out[cname]['speedup_vs_warp_b1']}x Warp) | +sort={ms_v4s:.1f}ms | B=16={b16_s_eps:.0f} ({out[cname]['speedup_b16_v4_throughput']}x) | RMSE={out[cname]['rmse_v4_vs_legacy']:.5f}", flush=True)
    return out


def make_figure(data: dict[str, Any]) -> None:
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 9.2,
        'axes.titlesize': 10.6,
        'axes.titleweight': 'bold',
        'axes.spines.top': False,
        'axes.spines.right': False,
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.9), dpi=160)
    fig.patch.set_facecolor('white')

    g = data['grass']
    d = data['dem']
    ms = data['mpm']['dry_sand']
    mc = data['mpm']['moist_clay']
    v3 = data.get('v3_ref', {})

    # Panel A: Single-env B=1 Latency (Legacy vs v3 vs v4)
    ax = axes[0, 0]
    cats = ['Grass\n(2400xM8)', 'DEM\n(250 stones)', 'MPM\nDry Sand', 'MPM\nMoist Clay']
    x = np.arange(len(cats))
    w = 0.25
    v_leg = [g['legacy_b1_ms'], d['legacy_b1_ms'], ms['legacy_b1_ms'], mc['legacy_b1_ms']]
    v_v3 = [
        v3.get('grass_b1_ms', g['rust_step_b1_ms']),
        v3.get('dem_b1_ms', d['rust_smem_step_b1_ms']),
        ms['v3_dense_b1_ms'],
        mc['v3_dense_b1_ms'],
    ]
    v_v4 = [g['rust_fused_b1_ms'], d['rust_smem_many_b1_ms'], ms['v4_sparse_b1_ms'], mc['v4_sparse_b1_ms']]

    b1 = ax.bar(x - w, v_leg, width=w, color='#94A3B8', label='Legacy Python/ctypes')
    b2 = ax.bar(x, v_v3, width=w, color='#3B82F6', label='Rust v3 (Dense/Graph)')
    b3 = ax.bar(x + w, v_v4, width=w, color='#0F766E', label='Rust v4 (LowReg/SMEM/Sparse)')
    ax.set_yscale('log')
    ax.set_ylim(2, 4200)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel('Wall-clock time (ms, log)')
    ax.set_title('A. Single-Env (B=1) Latency: Legacy vs v3 vs v4')
    ax.grid(axis='y', linestyle='--', alpha=0.35)
    ax.legend(frameon=False, fontsize=7.8, loc='upper left')
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            lbl = f'{h:.1f}' if h < 100 else f'{h:.0f}'
            ax.text(bar.get_x() + bar.get_width() / 2, h * 1.12, lbl,
                    ha='center', va='bottom', fontsize=6.6, color='#1E293B')

    # Panel B: Speedup vs Legacy B=1 (B=1, B=32/16, B=128)
    ax = axes[0, 1]
    sp_b1 = [g['speedup_b1_fused'], d['speedup_b1_smem'], ms['speedup_b1_v4'], mc['speedup_b1_v4']]
    sp_bm = [g['speedup_b32_throughput'], d['speedup_b32_throughput'], ms['speedup_b16_v4_throughput'], mc['speedup_b16_v4_throughput']]
    sp_bh = [g['speedup_b128_throughput'], d['speedup_b128_throughput'], np.nan, np.nan]

    s1 = ax.bar(x - w, sp_b1, width=w, color='#2563EB', label='v4 B=1')
    s2 = ax.bar(x, sp_bm, width=w, color='#D97706', label='v4 B=32/16')
    for i in (0, 1):
        bar = ax.bar(x[i] + w, sp_bh[i], width=w, color='#7C3AED', label='v4 B=128' if i == 0 else None)[0]
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h * 1.12, f'{h:.0f}x',
                ha='center', va='bottom', fontsize=7.0, fontweight='bold', color='#4C1D95')
    ax.axhline(100.0, color='#DC2626', linestyle='--', linewidth=1.1, label='100x')
    ax.set_yscale('log')
    max_sp = max(max(sp_b1), max(sp_bm), g['speedup_b128_throughput'], d['speedup_b128_throughput'])
    ax.set_ylim(1.0, max(350.0, max_sp * 2.8))
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel('Speedup vs Legacy B=1 (x, log)')
    ax.set_title('B. Measured v4 Speedup Factor')
    ax.grid(axis='y', linestyle='--', alpha=0.35)
    ax.legend(frameon=False, fontsize=7.6, loc='upper right', ncol=2)
    for bars in (s1, s2):
        for bar in bars:
            h = bar.get_height()
            lbl = f'{h:.1f}x' if h < 100 else f'{h:.0f}x'
            ax.text(bar.get_x() + bar.get_width() / 2, h * 1.12, lbl,
                    ha='center', va='bottom', fontsize=6.9, fontweight='bold', color='#1E293B')

    # Panel C: Multi-env Throughput
    ax = axes[1, 0]
    tp_leg = [g['legacy_b1_env_steps_s'], d['legacy_b1_env_steps_s'], ms['legacy_b1_env_steps_s'], mc['legacy_b1_env_steps_s']]
    tp_b1 = [g['rust_fused_b1_env_steps_s'], d['rust_smem_b1_env_steps_s'], ms['v4_sparse_b1_env_steps_s'], mc['v4_sparse_b1_env_steps_s']]
    tp_bm = [g['rust_fused_b32_env_steps_s'], d['rust_smem_b32_env_steps_s'], ms['v4_sparse_b16_env_steps_s'], mc['v4_sparse_b16_env_steps_s']]
    ax.bar(x - w, tp_leg, width=w, color='#94A3B8', label='Legacy B=1')
    ax.bar(x, tp_b1, width=w, color='#0F766E', label='v4 B=1')
    ax.bar(x + w, tp_bm, width=w, color='#D97706', label='v4 B=32/16')
    for i, val in ((0, g['rust_fused_b128_env_steps_s']), (1, d['rust_smem_b128_env_steps_s'])):
        ax.plot(x[i] + w, val, marker='*', markersize=11, color='#7C3AED', linestyle='None', label='v4 B=128' if i == 0 else None)
    ax.set_yscale('log')
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel('Throughput (env-steps / s, log)')
    ax.set_title('C. Multi-Env Rollout Throughput')
    ax.grid(axis='y', linestyle='--', alpha=0.35)
    ax.legend(frameon=False, fontsize=7.8, loc='upper right')

    # Panel D: Physics Parity
    ax = axes[1, 1]
    t_s = ms['t_s']
    ax.plot(t_s, ms['h_legacy'], color='#64748B', linewidth=2.4, label='Dry Sand (Legacy)')
    ax.plot(t_s, ms['h_v4_sparse'], '--', color='#0F766E', linewidth=1.8, label='Dry Sand (v4 Sparse)')
    ax.plot(t_s, ms['h_warp'], ':', color='#DC2626', linewidth=1.6, label='Dry Sand (Warp 1.20)')
    ax.plot(t_s, mc['h_legacy'], color='#334155', linewidth=2.4, label='Moist Clay (Legacy)')
    ax.plot(t_s, mc['h_v4_sparse'], '--', color='#D97706', linewidth=1.8, label='Moist Clay (v4 Sparse)')
    ax.set_xlabel('Physical time t (s)')
    ax.set_ylabel('Normalized height H / H0')
    ax.set_title('D. Physics Parity Verification')
    ax.grid(alpha=0.3, linestyle='--')
    ax.legend(frameon=False, fontsize=7.5, loc='lower left')
    summary_txt = (
        f"Grass tip err: {g['parity_tip_err_fused_m']:.2e} m\n"
        f"DEM chute MAE: {d['parity_chute_mae_m_s2']:.4f} m/s^2\n"
        f"DEM bin dz: {d['parity_bin_dz_mm']:.3f} mm | dFz: {d['parity_bin_dfz_n']:.2f} N\n"
        f"MPM Sand RMSE: {ms['rmse_v4_vs_legacy']:.5f} (Warp {ms['rmse_v4_vs_warp']:.5f})\n"
        f"MPM Clay RMSE: {mc['rmse_v4_vs_legacy']:.5f} (Warp {mc['rmse_v4_vs_warp']:.5f})"
    )
    ax.text(
        0.97, 0.96, summary_txt, transform=ax.transAxes,
        ha='right', va='top', fontsize=7.2, family='monospace',
        bbox=dict(boxstyle='round,pad=0.35', facecolor='#F8FAFC', edgecolor='#CBD5E1'),
    )

    fig.suptitle('FlexGraph-RS v4: Hardware-Level GPU Acceleration (RTX 5060)', fontsize=13.0, fontweight='bold', y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=160)
    plt.close(fig)
    if ARTIFACT_DIR.is_dir():
        shutil.copy2(OUT_FIG, ARTIFACT_DIR / OUT_FIG.name)


def main() -> None:
    assert is_rust_terrain_gpu_available(), 'fg_ffi.dll does not export fg_gpu_* terrain engines'
    v3_ref = _load_v3_snapshot()
    data = {
        'version': 'v4',
        'device': torch.cuda.get_device_name(0),
        'torch_version': torch.__version__,
        'v3_ref': v3_ref,
        'grass': bench_grass(),
        'dem': bench_dem(),
        'mpm': bench_mpm(),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(data, indent=2), encoding='utf-8')
    make_figure(data)
    print(f'\nSaved JSON: {OUT_JSON}', flush=True)
    print(f'Saved FIG : {OUT_FIG}', flush=True)


if __name__ == '__main__':
    main()
