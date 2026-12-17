"""Phase-10 / 10B Terramechanics Calibration, Klár-2016 Volume Correction & Twin-Rut Test Suite."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from flexgraph.continuum.granular_gpu import MlsMpmSoilGpuSolver, make_granular_bed
from flexgraph.engine.serpworm_deformable import _apply_plate_wrench_impulse
from flexgraph.engine.terramechanics import (
    SerpWormFullBearingSandCfg,
    SerpWormFullBearingSandTask,
    run_anisotropic_wheel_drawbar_test,
    run_bekker_wong_sinkage_test,
    run_column_collapse_repose_test,
)
from flexgraph.gpu_nvrtc import is_gpu_nvrtc_available
from flexgraph.math3d import quat_rotate
from flexgraph.sdf_world import BoxObstacleSDF, ComposableSDFWorld, HeightFieldSDF
from serpworm.physics.rom_core import RomCore

pytestmark = pytest.mark.skipif(
    not is_gpu_nvrtc_available(),
    reason='CUDA GPU + NVRTC required for Phase-10 terramechanics tests',
)


def test_anisotropic_obb_fp64_conservation_and_asymmetry() -> None:
    """Verify exact FP64 Newton's 3rd law, isotropic reduction, and directional OBB asymmetry."""
    pts = make_granular_bed((-0.08, 0.08), (-0.08, 0.08), (0.0, 0.04), 0.01, jitter=0.0, dtype=torch.float64)
    sdf = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)])
    sol = MlsMpmSoilGpuSolver(
        pts,
        sdf,
        batch=2,
        dt=0.002,
        substeps=4,
        grid_origin=(-0.15, -0.15, -0.04),
        grid_dims=(24, 24, 14),
        dx=0.015,
        dtype=torch.float64,
    )

    bx = torch.tensor([[[0.0, 0.0, 0.055]], [[0.0, 0.0, 0.055]]], device='cuda', dtype=torch.float64)
    bv = torch.tensor(
        [[[-5.0, 0.0, -0.05, 0.0, 0.0, 0.0]], [[5.0, 0.0, -0.05, 0.0, 0.0, 0.0]]],
        device='cuda',
        dtype=torch.float64,
    )
    br = torch.zeros((2, 1), device='cuda', dtype=torch.float64)
    bm = torch.full((2, 1), 1.0, device='cuda', dtype=torch.float64)
    bp = bx.clone()
    bq = torch.tensor([[[0.0, 0.0, 0.0, 1.0]], [[0.0, 0.0, 0.0, 1.0]]], device='cuda', dtype=torch.float64)
    bh = torch.tensor([[0.04, 0.04, 0.02]], device='cuda', dtype=torch.float64)
    bo = torch.tensor([0], device='cuda', dtype=torch.int32)
    aniso = torch.tensor([[0.08, 0.85, 0.75]], device='cuda', dtype=torch.float64)

    p0 = sol.linear_momentum().clone()
    w = sol.couple_rigid_bodies(bx, bv, br, bm, dt=0.002, boxes=(bp, bq, bh, bo), box_aniso_mu=aniso)
    p1 = sol.linear_momentum()
    mom_err = float(((p1 - p0) + w[:, 0, :3] * 0.002).abs().max().item())
    assert mom_err < 1e-12, f'FP64 Newton 3rd law error too high: {mom_err}'

    # Forward (-X) experiences small +X drag; backward (+X) experiences strong -X propulsion
    assert w[0, 0, 0].item() > 0.0
    assert w[1, 0, 0].item() < 0.0
    ratio = abs(w[1, 0, 0].item()) / max(abs(w[0, 0, 0].item()), 1e-12)
    assert abs(ratio - (0.85 / 0.08)) < 1e-9, f'Expected exact 10.625 sliding ratio, got {ratio}'

    # Isotropic reduction parity: box_aniso_mu=(mu, mu, mu) == box_aniso_mu=None
    sol.reset()
    w_iso = sol.couple_rigid_bodies(bx, bv, br, bm, dt=0.002, mu=0.5, boxes=(bp, bq, bh, bo), box_aniso_mu=None)
    sol.reset()
    w_eq = sol.couple_rigid_bodies(
        bx,
        bv,
        br,
        bm,
        dt=0.002,
        mu=0.5,
        boxes=(bp, bq, bh, bo),
        box_aniso_mu=torch.tensor([[0.5, 0.5, 0.5]], device='cuda', dtype=torch.float64),
    )
    iso_err = float((w_iso - w_eq).abs().max().item())
    assert iso_err < 1e-12, f'Isotropic reduction parity error: {iso_err}'


def _quat_integrate(q: torch.Tensor, omega: torch.Tensor, dt: float) -> torch.Tensor:
    """Integrate unit quaternion ``(x, y, z, w)`` by angular velocity ``omega`` over ``dt``."""
    theta = torch.linalg.vector_norm(omega, dim=-1, keepdim=True)
    half = 0.5 * theta * float(dt)
    sinc = torch.where(theta > 1e-12, torch.sin(half) / theta.clamp_min(1e-12), 0.5 * float(dt) * torch.ones_like(theta))
    dq_xyz = omega * sinc
    dq_w = torch.cos(half)
    x1, y1, z1, w1 = dq_xyz[..., 0], dq_xyz[..., 1], dq_xyz[..., 2], dq_w[..., 0]
    x2, y2, z2, w2 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    out = torch.stack(
        (
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ),
        dim=-1,
    )
    return out / torch.linalg.vector_norm(out, dim=-1, keepdim=True).clamp_min(1e-12)


@pytest.mark.parametrize(
    ('dtype', 'tol_lin', 'tol_ang'),
    [
        (torch.float64, 1e-10, 1e-10),
        (torch.float32, 1e-4, 1e-4),
    ],
)
def test_tall_tire_p2g_grid_g2p_momentum_conservation_and_diagnostics(
    dtype: torch.dtype,
    tol_lin: float,
    tol_ang: float,
) -> None:
    """Full P2G->Grid->G2P Newton-3rd-law linear & angular conservation with moving+spinning 37x19x56mm tall tire."""
    dx = 0.0115
    empty_world = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0))
    pts = make_granular_bed(
        (-0.055, 0.055),
        (-0.045, 0.045),
        (-0.040, 0.040),
        spacing=0.006,
        jitter=0.25,
        seed=11,
        dtype=dtype,
    )
    sol = MlsMpmSoilGpuSolver(
        pts,
        empty_world,
        batch=2,
        dt=0.002,
        substeps=6,
        grid_origin=(-0.18, -0.18, -0.18),
        grid_dims=(32, 32, 32),
        dx=dx,
        density=1650.0,
        youngs_modulus=2.5e5,
        poisson_ratio=0.28,
        friction_angle_deg=34.0,
        cohesion=0.0021,
        particles_per_cell=8.0,
        grid_damp=0.0,
        enable_domain_walls=False,
        gravity=(0.0, 0.0, 0.0),
        device='cuda',
        dtype=dtype,
    )

    # Verify mass & rest volume helpers
    mass_kg = sol.total_mass_kg()
    vol0_m3 = sol.tracked_volume_m3()
    assert mass_kg.shape == (2,)
    assert vol0_m3.shape == (2,)
    mass_tol = 1e-12 if dtype == torch.float64 else 1e-6
    assert float((mass_kg - sol.N * sol.p_mass).abs().max().item()) < mass_tol
    assert float((vol0_m3 - sol.N * sol.p_vol0).abs().max().item()) < mass_tol

    # Seed mild non-zero particle motion so both grid-contact and G2P-repulsion paths see non-zero v_prev
    sol.v[0, :, 0] = 0.12
    sol.v[0, :, 1] = -0.08
    sol.v[0, :, 2] = 0.05
    sol.v[1, :, 0] = -0.10
    sol.v[1, :, 1] = 0.09
    sol.v[1, :, 2] = -0.04

    # Production tall tire (37 x 19 x 56 mm -> half_extents=(0.0185, 0.0095, 0.028))
    # Env 0: centered tire (bp == bx); Env 1: offset wheel mounted on rigid plate (bp != bx)
    m_b = 0.35
    I_b = 0.0025
    bx = torch.tensor(
        [[[0.010, -0.006, 0.008]], [[-0.012, 0.018, 0.026]]],
        device='cuda',
        dtype=dtype,
    )
    mount_loc = torch.tensor(
        [[[0.0, 0.0, 0.0]], [[0.014, -0.020, -0.020]]],
        device='cuda',
        dtype=dtype,
    )
    bq = torch.tensor(
        [[[0.12, -0.18, 0.25, 0.94]], [[-0.15, 0.22, -0.18, 0.94]]],
        device='cuda',
        dtype=dtype,
    )
    bq = bq / torch.linalg.vector_norm(bq, dim=-1, keepdim=True)
    bv = torch.tensor(
        [
            [[-0.85, 0.28, -0.45, 3.8, -6.2, 4.5]],
            [[0.70, -0.35, -0.42, -4.4, 5.8, -3.6]],
        ],
        device='cuda',
        dtype=dtype,
    )
    br = torch.zeros((2, 1), device='cuda', dtype=dtype)
    bm = torch.full((2, 1), m_b, device='cuda', dtype=dtype)
    bh = torch.tensor([[0.0185, 0.0095, 0.028]], device='cuda', dtype=dtype)
    bo = torch.tensor([0], device='cuda', dtype=torch.int32)
    aniso = torch.tensor([[0.03, 0.95, 0.90]], device='cuda', dtype=dtype)

    p0_body = m_b * bv[:, 0, :3]
    l0_body = torch.linalg.cross(bx[:, 0, :], p0_body, dim=-1) + I_b * bv[:, 0, 3:6]
    p0_tot = sol.linear_momentum() + p0_body
    l0_tot = sol.angular_momentum() + l0_body
    p_body_init = p0_body.clone()
    l_body_init = l0_body.clone()

    sol.reset_diagnostics()
    assert all(v == 0 for v in sol.get_diagnostics().values())

    dt_tick = 0.002
    for _ in range(6):
        bp = (bx + quat_rotate(bq, mount_loc)).contiguous()
        w = sol.step(
            dt=dt_tick,
            substeps=6,
            body_x=bx,
            body_v=bv,
            body_radii=br,
            body_mass=bm,
            boxes=(bp, bq, bh, bo),
            box_aniso_mu=aniso,
        )
        assert w is not None
        f_b = w[:, 0, :3]
        t_b = w[:, 0, 3:6]
        bv_lin_new = bv[:, 0, :3] + (f_b / m_b) * dt_tick
        bv_ang_new = bv[:, 0, 3:6] + (t_b / I_b) * dt_tick
        bx = (bx + bv_lin_new[:, None, :] * dt_tick).contiguous()
        bq = _quat_integrate(bq, bv_ang_new[:, None, :], dt_tick).contiguous()
        bv = torch.cat((bv_lin_new, bv_ang_new), dim=-1)[:, None, :].contiguous()

    p1_body = m_b * bv[:, 0, :3]
    l1_body = torch.linalg.cross(bx[:, 0, :], p1_body, dim=-1) + I_b * bv[:, 0, 3:6]
    p1_tot = sol.linear_momentum() + p1_body
    l1_tot = sol.angular_momentum() + l1_body

    dp_body = torch.linalg.vector_norm(p1_body - p_body_init, dim=-1)
    dl_body = torch.linalg.vector_norm(l1_body - l_body_init, dim=-1)
    lin_res = float((torch.linalg.vector_norm(p1_tot - p0_tot, dim=-1) / dp_body.clamp_min(1e-12)).max().item())
    ang_res = float((torch.linalg.vector_norm(l1_tot - l0_tot, dim=-1) / dl_body.clamp_min(1e-12)).max().item())

    diag = sol.get_diagnostics()
    vol1_m3 = sol.tracked_volume_m3()
    tag = 'FP64' if dtype == torch.float64 else 'FP32'
    print(
        f'[{tag} Tall-Tire P2G->Grid->G2P Conservation] '
        f'lin_res={lin_res:.3e}, ang_res={ang_res:.3e}, '
        f'dp_body={dp_body.min().item():.4e}, dl_body={dl_body.min().item():.4e}, '
        f'diag={diag}'
    )

    assert sol.check_finite() is True
    assert float(dp_body.min().item()) > 1e-3, f'Expected significant linear impulse transfer, got {dp_body.tolist()}'
    assert float(dl_body.min().item()) > 1e-5, f'Expected significant angular impulse transfer, got {dl_body.tolist()}'
    assert diag['n_g2p_repelled'] > 0, f'Tall-tire G2P repulsion was not exercised: {diag}'
    assert diag['n_g2p_impulse_applied'] > 0, f'Tall-tire G2P velocity impulse was not exercised: {diag}'
    assert lin_res < tol_lin, f'{tag} normalized linear momentum residual {lin_res:.3e} >= {tol_lin:.1e}'
    assert ang_res < tol_ang, f'{tag} normalized angular momentum residual {ang_res:.3e} >= {tol_ang:.1e}'
    assert torch.isfinite(vol1_m3).all() and float(vol1_m3.min().item()) > 0.0

    # Verify shift_grid_origin preserves particle coordinates identically
    x_before_shift = sol.x.clone()
    orig_before = sol.grid_origin
    new_orig = sol.shift_grid_origin((0.25 * dx, -0.30 * dx, 0.15 * dx))
    assert abs(new_orig[0] - (orig_before[0] + 0.25 * dx)) < 1e-12
    assert abs(new_orig[1] - (orig_before[1] - 0.30 * dx)) < 1e-12
    assert abs(new_orig[2] - (orig_before[2] + 0.15 * dx)) < 1e-12
    assert torch.equal(sol.x, x_before_shift)
    sol.step(dt=dt_tick, substeps=2)
    assert sol.check_finite() is True

    # Verify check_finite() catches NaN in C and vc (not just x/v/F)
    saved_c = sol.C[0, 0, 0].item()
    sol.C[0, 0, 0] = float('nan')
    assert sol.check_finite() is False
    sol.C[0, 0, 0] = saved_c
    assert sol.check_finite() is True

    saved_vc = sol.vc[0, 0].item()
    sol.vc[0, 0] = float('nan')
    assert sol.check_finite() is False
    sol.vc[0, 0] = saved_vc
    assert sol.check_finite() is True

    sol.reset_diagnostics()
    assert all(v == 0 for v in sol.get_diagnostics().values())


def test_apply_plate_wrench_impulse_4ledger_stats() -> None:
    """Verify backward-compatible 4-ledger clamp accounting in _apply_plate_wrench_impulse."""
    rom = RomCore(count=5, batch=2, dt=0.001, device='cuda', dtype=torch.float32)
    dt_c = 0.002

    # 1. Unclamped regime: zero clamp counts and exact raw == applied force & impulse L2
    w_small = torch.zeros((2, 10, 6), device='cuda', dtype=torch.float32)
    w_small[:, :, 0] = 1.5
    w_small[:, :, 2] = 2.0
    w_small[:, :, 4] = 0.05
    stats_ok: dict[str, float] = {}
    _apply_plate_wrench_impulse(
        rom, w_small, dt_c, force_clip=10.0, torque_clip=1.2, max_dv_lin=0.25, max_dv_ang=1.5, stats_out=stats_ok
    )
    assert stats_ok['n_force_clamped'] == 0.0
    assert stats_ok['n_torque_clamped'] == 0.0
    assert stats_ok['n_dv_clamped'] == 0.0
    assert stats_ok['n_dw_clamped'] == 0.0
    assert abs(stats_ok['applied_force_l2'] - stats_ok['raw_force_l2']) < 1e-5
    assert abs(stats_ok['applied_impulse_l2'] - stats_ok['raw_impulse_l2']) < 1e-6

    # 2. Clamped regime triggering all 4 ledgers (force, torque, dv, dw)
    w_big = torch.zeros((2, 10, 6), device='cuda', dtype=torch.float32)
    w_big[:, 0, 0] = 25.0   # exceeds force_clip=10.0
    w_big[:, 1, 2] = 9.0    # within force_clip=10.0, exceeds max_dv_lin=0.02
    w_big[:, 2, 3] = 3.0    # exceeds torque_clip=1.2
    w_big[:, 3, 5] = 0.8    # within torque_clip=1.2, exceeds max_dv_ang=0.05
    stats_clip: dict[str, float] = {}
    _apply_plate_wrench_impulse(
        rom, w_big, dt_c, force_clip=10.0, torque_clip=1.2, max_dv_lin=0.02, max_dv_ang=0.05, stats_out=stats_clip
    )
    assert stats_clip['n_force_clamped'] == 2.0
    assert stats_clip['n_torque_clamped'] == 2.0
    assert stats_clip['n_dv_clamped'] >= 4.0
    assert stats_clip['n_dw_clamped'] >= 4.0
    assert stats_clip['applied_force_l2'] < stats_clip['raw_force_l2']
    assert stats_clip['applied_impulse_l2'] < stats_clip['raw_impulse_l2']


def test_klar2016_vc_cyclic_wheel_no_swelling_and_sunken_groove() -> None:
    """Verify Klár (2016) §4.3 vc volume correction eliminates cyclic swelling and carves a negative groove."""
    x0, x1 = -0.26, 0.26
    y0, y1 = -0.18, 0.18
    z_bot, z_top = -0.065, 0.000
    dx = 0.011
    tw = 0.08
    z_mid = 0.5 * (z_bot + z_top + 0.12)
    hz_w = 0.5 * (z_top - z_bot + 0.20)
    walls = [
        HeightFieldSDF(z_offset_m=z_bot),
        BoxObstacleSDF(center=(x0 - 0.5 * tw, 0.0, z_mid), half_extents=(0.5 * tw, 0.5 * (y1 - y0) + tw, hz_w)),
        BoxObstacleSDF(center=(x1 + 0.5 * tw, 0.0, z_mid), half_extents=(0.5 * tw, 0.5 * (y1 - y0) + tw, hz_w)),
        BoxObstacleSDF(center=(0.0, y0 - 0.5 * tw, z_mid), half_extents=(0.5 * (x1 - x0) + tw, 0.5 * tw, hz_w)),
        BoxObstacleSDF(center=(0.0, y1 + 0.5 * tw, z_mid), half_extents=(0.5 * (x1 - x0) + tw, 0.5 * tw, hz_w)),
    ]
    sdf = ComposableSDFWorld(primitives=walls, gravity_m_s2=(0.0, 0.0, -9.81))
    pts = make_granular_bed((x0, x1), (y0, y1), (z_bot + 0.001, z_top), 0.5 * dx, jitter=0.38, seed=0)
    pad = 3
    nx = int(math.ceil((x1 - x0) / dx)) + 2 * pad + 1
    ny = int(math.ceil((y1 - y0) / dx)) + 2 * pad + 1
    nz = int(math.ceil((z_top - z_bot + 0.12) / dx)) + 2 * pad + 1
    sol = MlsMpmSoilGpuSolver(
        pts,
        sdf,
        batch=1,
        dt=0.003,
        substeps=12,
        grid_origin=(x0 - pad * dx, y0 - pad * dx, z_bot - pad * dx),
        grid_dims=(nx, ny, nz),
        dx=dx,
        density=1650.0,
        youngs_modulus=7.5e4,
        poisson_ratio=0.28,
        friction_angle_deg=31.0,
        cohesion=0.0002,
        particles_per_cell=8.0,
        sdf_mu=0.90,
        grid_damp=4.0,
        device='cuda',
        dtype=torch.float32,
    )
    for _ in range(30):
        sol.step()
    hf0, hx, hy = sol.compute_heightfield(
        nx=52, ny=36, x_range=(x0 + 0.005, x1 - 0.005), y_range=(y0 + 0.005, y1 - 0.005), fill_value=z_bot
    )

    hz_t = 0.028
    px = 0.15
    pz = float(hf0.mean().item()) + hz_t
    vz = 0.0
    bq = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]], device='cuda')
    bh = torch.tensor([[0.0185, 0.0098, hz_t]], device='cuda')
    bo = torch.tensor([0], device='cuda', dtype=torch.int32)
    br = torch.zeros((1, 1), device='cuda')
    bm = torch.full((1, 1), 0.35, device='cuda')
    aniso = torch.tensor([[0.04, 0.92, 0.85]], device='cuda')

    # Roll wheel back and forth across x in [-0.15, +0.15] (3 passes!) under realistic 3.2 N load
    for step in range(600):
        if step < 30:
            vx = 0.0
        elif step < 220:
            vx = -0.35 if px > -0.16 else 0.0
        elif step < 410:
            vx = +0.35 if px < +0.16 else 0.0
        else:
            vx = -0.35 if px > -0.17 else 0.0
        bx = torch.tensor([[[px, 0.0, pz]]], device='cuda')
        bv = torch.tensor([[[vx, 0.0, vz, 0.0, 0.0, 0.0]]], device='cuda')
        w = sol.step(body_x=bx, body_v=bv, body_radii=br, body_mass=bm, boxes=(bx, bq, bh, bo), box_aniso_mu=aniso)
        assert w is not None
        fz = float(w[0, 0, 2].item())
        az = (fz - 3.2 - 22.0 * vz) / 0.35
        vz = max(-0.2, min(0.2, vz + az * 0.003))
        pz = max(z_bot + hz_t + 0.005, pz + vz * 0.003)
        px = max(-0.18, min(0.18, px + vx * 0.003))

    hf1, _, _ = sol.compute_heightfield(
        nx=52, ny=36, x_range=(x0 + 0.005, x1 - 0.005), y_range=(y0 + 0.005, y1 - 0.005), fill_value=z_bot
    )
    dh = (hf1[0] - hf0[0]).cpu() * 1000.0
    hx_c, hy_c = hx.cpu(), hy.cpu()
    wake_x = (hx_c >= -0.06) & (hx_c <= 0.08)
    dh_y = dh[wake_x].mean(dim=0)
    global_dh = float(dh.mean().item())
    edge_dh = float(dh_y[hy_c.abs() >= 0.13].mean().item())
    rut_dh = float(dh_y[hy_c.abs() <= 0.012].min().item())
    print(f'[Klár-2016 vc Cyclic Wheel] global_dh={global_dh:+.2f}mm, edge_dh={edge_dh:+.2f}mm, rut_dh={rut_dh:+.2f}mm')
    assert sol.check_finite() is True
    assert abs(global_dh) < 1.0, f'Volume inflation detected: global_dh={global_dh:+.2f} mm'
    assert abs(edge_dh) < 1.0, f'Sandbox edge slumped: edge_dh={edge_dh:+.2f} mm'
    # Continuous-particle circular CAD tire (R=18.5 mm, W=19.6 mm) under 3.2 N on loose quartz sand (E=75 kPa)
    assert rut_dh <= -3.5, f'Expected crisp sunken wheel groove <= -3.5 mm, got {rut_dh:+.2f} mm'


def test_exp1_column_collapse_angle_of_repose() -> None:
    """Exp 1: Cylindrical column collapse across phi in {28, 34, 40} deg matches theory."""
    res = run_column_collapse_repose_test()
    print(f'[Exp 1 Repose] {res["phi_theory_deg"]} -> {res["theta_measured_deg"]} | mean_err={res["mean_abs_error_deg"]:.2f} deg')
    assert res['finite'] is True
    assert res['monotonic'] is True, f'Expected strictly monotonic angles, got {res["theta_measured_deg"]}'
    assert res['mean_abs_error_deg'] <= 3.5, f'Mean repose error {res["mean_abs_error_deg"]:.2f} > 3.5 deg'


def test_exp2_bekker_wong_plate_sinkage() -> None:
    """Exp 2: Rigid flat plate (b=0.06m) sinkage across 6 pressures fits p = k * z^n."""
    res = run_bekker_wong_sinkage_test()
    print(
        f'[Exp 2 Bekker-Wong] sink_mm={[round(x, 2) for x in res["sinkage_mm"]]} | '
        f'n={res["n_exponent"]:.3f}, k={res["k_pa_per_m_n"]:.1f}, R2={res["r2"]:.4f}'
    )
    assert res['finite'] is True
    assert res['monotonic'] is True
    assert res['r2'] > 0.95, f'Bekker-Wong R^2={res["r2"]:.4f} <= 0.95'
    assert 0.5 <= res['n_exponent'] <= 1.5, f'Bekker-Wong exponent n={res["n_exponent"]:.3f} out of [0.5, 1.5]'


def test_exp3_anisotropic_wheel_drawbar_pull() -> None:
    """Exp 3: Anisotropic wheel drawbar pull vs slip ratio shows >= 2.5x directional traction."""
    res = run_anisotropic_wheel_drawbar_test()
    print(
        f'[Exp 3 Drawbar] ratios={[round(r, 2) for r in res["traction_ratios"]]} | '
        f'mean_active={res["mean_active_ratio"]:.2f}x, peak={res["peak_ratio"]:.2f}x'
    )
    assert res['finite'] is True
    assert res['mean_active_ratio'] >= 2.5, f'Mean traction ratio {res["mean_active_ratio"]:.2f}x < 2.5x'
    assert res['peak_ratio'] >= 3.0
    f_rev = res['f_rev_n']
    assert f_rev[-1] > f_rev[1] > f_rev[0]


def test_serpworm_full_bearing_pure_mpm_sand() -> None:
    """100% pure MPM full-bearing SerpWorm crawl + strict cross-section twin-rut wake invariants."""
    cfg = SerpWormFullBearingSandCfg.fast_test()
    task = SerpWormFullBearingSandTask(cfg)
    assert task.rom.ground_contact is False

    n_ticks = int(round(8.2 / task._dt_tick))
    task.step(ticks=n_ticks)
    summ = task.summary()
    print(
        f'[Full-Bearing SerpWorm] dist={summ["forward_distance_m"]:+.3f}m, mean_y={summ["mean_y_mm"]:+.2f}mm, '
        f'Fz={summ["mean_total_fz_n"]:.2f}/{summ["robot_weight_n"]:.2f}N, up_z={summ["mean_up_z"]:.5f}, '
        f'global_dh={summ["global_mean_dh_mm"]:+.2f}mm, edge={summ["wake_edge_dh_mm"]:+.2f}mm, '
        f'L={summ["wake_left_mean_dh_mm"]:+.2f}mm (min {summ["wake_left_min_dh_mm"]:+.2f}), '
        f'C={summ["wake_center_mean_dh_mm"]:+.2f}mm, '
        f'R={summ["wake_right_mean_dh_mm"]:+.2f}mm (min {summ["wake_right_min_dh_mm"]:+.2f}), '
        f'berm={summ["wake_outer_berm_max_dh_mm"]:+.2f}mm'
    )

    assert summ['ground_contact'] is False
    assert summ['finite'] is True
    assert summ['fz_rel_err'] < 0.02, f'Weight bearing mismatch: {summ["mean_total_fz_n"]:.2f} vs {summ["robot_weight_n"]:.2f}'
    assert summ['mean_up_z'] > 0.98, f'SerpWorm tipped: mean_up_z={summ["mean_up_z"]:.4f}'
    # V9 5.0 rad/s open-loop sine wave crawls steadily through deep -6.7 mm ruts (closed-loop V9 policy reaches 0.55 m)
    assert summ['forward_distance_m'] >= 0.10, f'Crawl distance {summ["forward_distance_m"]:.3f} m < 0.10 m'
    assert abs(summ['mean_y_mm']) < 10.0, f'Lateral drift {summ["mean_y_mm"]:+.2f} mm >= 10 mm'

    # Strict 5-point Cross-Section Wake Invariant (V9 26.86 N halo-free continuous-particle CAD tires,
    # tight r_p_tire=0.08*dx without double impulse -> symmetric -2.33/-2.34 mm twin ruts + +0.62 mm berms)
    assert abs(summ['global_mean_dh_mm']) < 2.0, f'Volume inflation: global mean(dh)={summ["global_mean_dh_mm"]:+.2f} mm'
    assert abs(summ['wake_edge_dh_mm']) < 2.0, f'Sandbox edge slumped: {summ["wake_edge_dh_mm"]:+.2f} mm'
    assert summ['wake_left_mean_dh_mm'] <= -2.0, f'Left wheel groove too shallow: {summ["wake_left_mean_dh_mm"]:+.2f} mm'
    assert summ['wake_right_mean_dh_mm'] <= -2.0, f'Right wheel groove too shallow: {summ["wake_right_mean_dh_mm"]:+.2f} mm'
    assert summ['wake_center_vs_ruts_mm'] > 2.5, (
        f'Center ridge not clearly higher than wheel ruts: C={summ["wake_center_mean_dh_mm"]:+.2f}, '
        f'L={summ["wake_left_mean_dh_mm"]:+.2f}, R={summ["wake_right_mean_dh_mm"]:+.2f}'
    )
    assert 0.5 <= summ['wake_outer_berm_max_dh_mm'] <= 12.0


def test_terramechanics_production_artifacts() -> None:
    """Validate exported Phase-10B production .npz trajectories, wake invariants & calibration JSON."""
    root = Path(__file__).resolve().parents[1]
    val_json = root / 'benchmarks' / 'results' / 'terramechanics_validation.json'
    sand_npz = root / 'runs' / 'demos' / 'serpworm_full_bearing_sand_traj.npz'
    aval_npz = root / 'runs' / 'demos' / 'granular_sand_avalanche_traj.npz'

    if not (val_json.is_file() and sand_npz.is_file() and aval_npz.is_file()):
        pytest.skip('Production Phase-10B artifacts not generated yet')

    data = json.loads(val_json.read_text(encoding='utf-8'))
    assert data['exp1_repose']['monotonic'] is True
    assert data['exp1_repose']['mean_abs_error_deg'] <= 3.5
    assert data['exp2_bekker_wong']['r2'] > 0.95
    assert 0.5 <= data['exp2_bekker_wong']['n_exponent'] <= 1.5
    assert data['exp3_aniso_drawbar']['mean_active_ratio'] >= 2.5
    fb = data['full_bearing_serpworm']
    assert fb['ground_contact'] is False
    assert fb['n_particles'] >= 280000
    assert fb['fz_rel_err'] < 0.02
    assert fb['forward_distance_m'] >= 0.45
    assert abs(fb['mean_y_mm']) < 10.0
    assert abs(fb['global_mean_dh_mm']) < 2.0
    assert abs(fb['wake_edge_dh_mm']) < 2.0
    assert fb['wake_left_mean_dh_mm'] <= -7.0
    assert fb['wake_right_mean_dh_mm'] <= -7.0
    assert fb['wake_center_vs_ruts_mm'] > 5.0
    assert fb['finite'] is True

    with np.load(sand_npz, allow_pickle=False) as d:
        assert bool(d['ground_contact']) is False
        assert int(d['n_mpm_particles']) >= 280000
        assert d['x_610'].ndim == 3 and d['x_610'].shape[1:] == (610, 7)
        assert d['sand_hf'].shape[1:] == (240, 88)
        assert d['sand_compaction'].shape == d['sand_hf'].shape
        assert d['loose_grains'].ndim == 3 and d['loose_grains'].shape[2] == 3
        assert np.isfinite(d['x_610']).all() and np.isfinite(d['sand_hf']).all()

        # Independently verify wake Y-profile directly from saved sand_hf & x_610!
        hf = d['sand_hf']
        hfx = d['sand_hf_x']
        hfy = d['sand_hf_y']
        x610 = d['x_610']
        dh = (hf[-1] - hf[0]) * 1000.0
        assert abs(float(dh.mean())) < 2.0
        x_start_tail = float(x610[0, 0, 0])
        x_end_tail = float(x610[-1, 0, 0])
        wx = (hfx >= x_end_tail + 0.04) & (hfx <= x_start_tail - 0.02)
        dh_y = dh[wx].mean(axis=0)
        assert abs(float(dh_y[np.abs(hfy) > 0.17].mean())) < 2.0
        dh_l = float(dh_y[(hfy >= 0.052) & (hfy <= 0.072)].mean())
        dh_r = float(dh_y[(hfy >= -0.072) & (hfy <= -0.052)].mean())
        dh_c = float(dh_y[np.abs(hfy) < 0.020].mean())
        assert dh_l <= -7.0 and dh_r <= -7.0
        assert dh_c > max(dh_l, dh_r) + 5.0

    with np.load(aval_npz, allow_pickle=False) as d:
        assert int(d['n_mpm_particles']) >= 180000
        assert d['sand_hf'].shape == (180, 160, 160)
        assert d['loose_grains'].shape[0] == 180 and d['loose_grains'].shape[2] == 3
        assert np.isfinite(d['sand_hf']).all() and np.isfinite(d['loose_grains'].all())


@pytest.mark.parametrize(
    ('dtype', 'tol_lin', 'tol_ang'),
    [
        (torch.float64, 1e-10, 1e-10),
        (torch.float32, 1e-4, 1e-4),
    ],
)
def test_virtual_work_strip_capsule_conservation(
    dtype: torch.dtype,
    tol_lin: float,
    tol_ang: float,
) -> None:
    """Verify exact Newton's 3rd-law linear & angular conservation for dual-owner virtual-work strip capsules."""
    dx = 0.0115
    empty_world = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0))
    pts = make_granular_bed(
        (-0.07, 0.07), (-0.04, 0.04), (-0.03, 0.03),
        spacing=0.006, jitter=0.20, seed=19, dtype=dtype,
    )
    sol = MlsMpmSoilGpuSolver(
        pts, empty_world,
        batch=1, dt=0.002, substeps=4,
        grid_origin=(-0.16, -0.16, -0.16), grid_dims=(28, 28, 28),
        dx=dx, density=1650.0, youngs_modulus=2.5e5, poisson_ratio=0.28,
        friction_angle_deg=34.0, cohesion=0.0021, particles_per_cell=8.0,
        grid_damp=0.0, enable_domain_walls=False, gravity=(0.0, 0.0, 0.0),
        device='cuda', dtype=dtype,
    )
    sol.v[0, :, 0] = 0.15
    sol.v[0, :, 2] = 0.25

    # Two end-plates linked by 2 curved strip capsule segments (u: 0->0.5, 0.5->1.0) plowing through sand
    m_b = 0.28
    I_b = 0.0020
    bx = torch.tensor([[[-0.055, 0.0, 0.025], [0.055, 0.0, 0.025]]], device='cuda', dtype=dtype)
    bv = torch.tensor(
        [[[-0.20, 0.08, -0.35, 1.5, -2.0, 1.2], [-0.10, -0.06, -0.40, -1.2, 1.8, -0.9]]],
        device='cuda', dtype=dtype,
    )
    br = torch.zeros((1, 2), device='cuda', dtype=dtype)
    bm = torch.full((1, 2), m_b, device='cuda', dtype=dtype)

    sc_r = torch.tensor([0.005, 0.005], device='cuda', dtype=dtype)
    sc_oa = torch.tensor([0, 0], device='cuda', dtype=torch.int32)
    sc_ob = torch.tensor([1, 1], device='cuda', dtype=torch.int32)
    sc_u0 = torch.tensor([0.0, 0.5], device='cuda', dtype=dtype)
    sc_u1 = torch.tensor([0.5, 1.0], device='cuda', dtype=dtype)

    p0_body = (m_b * bv[0, :, :3]).sum(dim=0)
    l0_body = (torch.linalg.cross(bx[0, :, :], m_b * bv[0, :, :3], dim=-1) + I_b * bv[0, :, 3:6]).sum(dim=0)
    p0_tot = sol.linear_momentum()[0] + p0_body
    l0_tot = sol.angular_momentum()[0] + l0_body

    sol.reset_diagnostics()
    dt_tick = 0.002
    for _ in range(4):
        mid = 0.5 * (bx[0, 0] + bx[0, 1]) + torch.tensor([0.0, 0.0, -0.022], device='cuda', dtype=dtype)
        sc_a = torch.stack((bx[0, 0], mid), dim=0)[None].contiguous()
        sc_b = torch.stack((mid, bx[0, 1]), dim=0)[None].contiguous()
        w = sol.step(
            dt=dt_tick, substeps=4,
            body_x=bx, body_v=bv, body_radii=br, body_mass=bm,
            strip_capsules=(sc_a, sc_b, sc_r, sc_oa, sc_ob, sc_u0, sc_u1),
            strip_mu=0.25,
        )
        assert w is not None
        # Both end plates must receive non-zero reaction forces from virtual-work distribution
        f_b = w[0, :, :3]
        t_b = w[0, :, 3:6]
        bv_lin_new = bv[0, :, :3] + (f_b / m_b) * dt_tick
        bv_ang_new = bv[0, :, 3:6] + (t_b / I_b) * dt_tick
        bx = (bx + bv_lin_new[None, :, :] * dt_tick).contiguous()
        bv = torch.cat((bv_lin_new, bv_ang_new), dim=-1)[None].contiguous()

    p1_body = (m_b * bv[0, :, :3]).sum(dim=0)
    l1_body = (torch.linalg.cross(bx[0, :, :], m_b * bv[0, :, :3], dim=-1) + I_b * bv[0, :, 3:6]).sum(dim=0)
    p1_tot = sol.linear_momentum()[0] + p1_body
    l1_tot = sol.angular_momentum()[0] + l1_body

    dp_body = float(torch.linalg.vector_norm(p1_body - p0_body).item())
    dl_body = float(torch.linalg.vector_norm(l1_body - l0_body).item())
    lin_res = float(torch.linalg.vector_norm(p1_tot - p0_tot).item()) / max(dp_body, 1e-12)
    ang_res = float(torch.linalg.vector_norm(l1_tot - l0_tot).item()) / max(dl_body, 1e-12)
    diag = sol.get_diagnostics()
    tag = 'FP64' if dtype == torch.float64 else 'FP32'
    print(f'[{tag} Virtual-Work Strip Conservation] lin_res={lin_res:.3e}, ang_res={ang_res:.3e}, contacts={diag["n_strip_contacts"]}')
    assert sol.check_finite() is True
    assert diag['n_strip_contacts'] > 0
    assert dp_body > 1e-3 and dl_body > 1e-5
    assert lin_res < tol_lin, f'{tag} strip linear conservation residual {lin_res:.3e} >= {tol_lin:.1e}'
    assert ang_res < tol_ang, f'{tag} strip angular conservation residual {ang_res:.3e} >= {tol_ang:.1e}'
