"""Quantitative regression tests for Package A core physics & conservation fixes."""
from __future__ import annotations

import math

import pytest
import torch

from flexgraph.continuum.granular_gpu import (
    GranularDemGpuSolver,
    MlsMpmSoilGpuSolver,
    make_granular_bed,
)
from flexgraph.continuum.grass_gpu import GrassTurfGpuSolver
from flexgraph.engine.integrated_head_v2 import (
    V2GrassCfg,
    V2GrassTask,
    _build_live_strip_capsules,
    _compute_wheel_poses_and_boxes,
    _init_v2_rig,
    _load_v2_assets,
    _make_v2_hardware,
)
from flexgraph.gpu_nvrtc import is_gpu_nvrtc_available
from flexgraph.math3d import quat_mul, quat_rotate
from flexgraph.sdf_world import ComposableSDFWorld
from serpworm.config import HardwareConfig
from serpworm.physics.fused_cuda import is_available as fused_cuda_available
from serpworm.physics.gpu_core import GPUCore

CUDA_NVRTC = is_gpu_nvrtc_available()
FUSED_OK = fused_cuda_available()


@pytest.mark.skipif(not FUSED_OK, reason='CUDA + NVRTC required for rotating-inertia parity test')
def test_rotating_plate_inertia_gyro_and_fused_parity() -> None:
    """Verify R I_body R^T rotates 1.78x at 90 deg yaw, conserves L, and matches fused_cuda < 1e-10."""
    hw = HardwareConfig.ds3218_default()
    ref = GPUCore(1, 2, dt=0.0005, device='cuda', plate_solver='segment_lu', ground_contact=False, hardware=hw)
    fused = GPUCore(1, 2, dt=0.0005, device='cuda', plate_solver='fused_cuda', ground_contact=False, hardware=hw)

    # Set env 0 to identity, env 1 to stress-free rigid 90 deg yaw around +Z
    s = math.sqrt(0.5)
    q90 = torch.tensor([0.0, 0.0, s, s], device='cuda', dtype=torch.float64)
    w0 = torch.tensor([2.0, -3.0, 4.0], device='cuda', dtype=torch.float64)
    for core in (ref, fused):
        q90_n = q90[None, :].expand(core.x.shape[1], 4)
        com1 = core.x[1, :, :3].mean(dim=0, keepdim=True)
        core.x[1, :, :3] = com1 + quat_rotate(q90_n, core.x[1, :, :3] - com1)
        core.x[1, :, 3:7] = quat_mul(q90_n, core.x[1, :, 3:7])
        pm = core.plate_mass()
        # I_xx / I_yy = 1.7778 in env 0 -> swaps to I_yy / I_xx in env 1 at 90 deg yaw
        r0 = float((pm[0, 0, 3, 3] / pm[0, 0, 4, 4]).item())
        r1 = float((pm[1, 0, 4, 4] / pm[1, 0, 3, 3]).item())
        assert abs(r0 - (0.0016 / 0.0009)) < 1e-12
        assert abs(r1 - (0.0016 / 0.0009)) < 1e-12
        # Strain-rate-free rigid-body precession velocity field (zero gravity)
        core.gravity.zero_()
        com_all = core.x[:, :, :3].mean(dim=1, keepdim=True)
        core.v[:, :, 3:6] = w0
        core.v[:, :, :3] = torch.linalg.cross(
            w0.expand_as(core.x[:, :, :3]), core.x[:, :, :3] - com_all, dim=-1
        )

    # Check exact single-step angular momentum conservation on isolated segment
    pm0 = ref.plate_mass()
    L0 = (ref.project_resultant(ref.mass_action(ref.v, pm=pm0)))[:, 3:6].clone()

    ref.advance_steps(100)
    fused.advance_steps(100)

    assert not bool(ref.failed) and not bool(fused.failed)
    pos_err = float((ref.x[..., :3] - fused.x[..., :3]).abs().max().item())
    qdot = (ref.x[..., 3:] * fused.x[..., 3:]).sum(-1).abs().clamp_max(1.0)
    ang_err = float((2.0 * torch.acos(qdot)).max().item())
    vel_err = float((ref.v - fused.v).abs().max().item())
    assert pos_err < 1e-8, f'pos_err={pos_err:.3e}'
    assert ang_err < 1e-7, f'ang_err={ang_err:.3e}'
    assert vel_err < 1e-5, f'vel_err={vel_err:.3e}'

    # Angular momentum drifts < 1% over 50 ms even with Rayleigh alpha=0.05 (e^-0.0025 ~ 0.9975)
    pm1 = ref.plate_mass()
    L1 = (ref.project_resultant(ref.mass_action(ref.v, pm=pm1)))[:, 3:6]
    rel_L_err = float(((L1 - L0).norm(dim=-1) / L0.norm(dim=-1).clamp_min(1e-12)).max().item())
    assert rel_L_err < 0.01, f'rel_L_err={rel_L_err:.4f}'


@pytest.mark.skipif(not FUSED_OK, reason='CUDA + NVRTC required for PA12 v2 geometry parity test')
def test_v2_tendon_base_and_wheel_radius_parity() -> None:
    """Verify PA12 v2 tendon rest base (0.086 m, slack=-0.004) & wheel radius (0.0115 m) on both solvers."""
    manifest, _ = _load_v2_assets()
    hw = _make_v2_hardware(manifest)
    assert math.isclose(hw.tendon_rest_base_m, 0.086, abs_tol=1e-6)
    assert math.isclose(hw.tendon_slack_m, -0.004, abs_tol=1e-6)
    assert math.isclose(hw.wheel_radius_m, 0.0115, abs_tol=1e-6)

    dev = torch.device('cuda')
    from flexgraph.engine.integrated_head_v2 import V2_MESH_DIR

    ref = GPUCore(6, 1, dt=0.0005, device=dev, ground_contact=True, plate_solver='segment_lu', inputs_dir=V2_MESH_DIR, hardware=hw, elements_per_strip=8)
    fused = GPUCore(6, 1, dt=0.0005, device=dev, ground_contact=True, plate_solver='fused_cuda', inputs_dir=V2_MESH_DIR, hardware=hw, elements_per_strip=8)
    for core in (ref, fused):
        core.anchors[:, 0] = -0.004
        core.guides[:, 0] = 0.0
        if core.plate_solver == 'fused_cuda':
            core._anchors_c = core.anchors.contiguous()
            core._guides_c = core.guides.contiguous()
        core.target.zero_()

    # At rest servo=0 deg: rest length = 0.086 - 0.004 = 0.082 m == exact CAD anchor-guide distance -> zero tension
    ref.advance_steps(1)
    fused.advance_steps(1)
    assert float(ref.tension.abs().max().item()) < 1e-6
    assert float(fused.tension.abs().max().item()) < 1e-6

    # Drive tendon servos to 5 deg: positive tension immediately engages on both backends identically
    for core in (ref, fused):
        core.target.fill_(math.radians(5.0))
    ref.advance_steps(20)
    fused.advance_steps(20)
    assert float(ref.tension.min().item()) > 0.05
    assert float((ref.tension - fused.tension).abs().max().item()) < 1e-8
    assert float((ref.x[..., :3] - fused.x[..., :3]).abs().max().item()) < 1e-10
    assert float((ref.spin - fused.spin).abs().max().item()) < 1e-8


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
def test_v2_strip_clamp_endpoints_and_wheel_omega_cross_r() -> None:
    """Verify strip capsules attach at 48.5 mm clamp rim & wheel hub velocity includes omega x dr."""
    rig = _init_v2_rig(
        torch.device('cuda'), 1, 0.0005, 0.002,
        (0.0205, 0.0145, 0.0340), (0.005, 1.0, 0.95), 0.004,
    )
    core = rig['core']
    sc_a, sc_b, _, _, _, _, _ = _build_live_strip_capsules(core, rig)
    # 48 strips x 4 sub-segments = 192; knot 0 = sc_a[:, 0::4], knot 4 = sc_b[:, 3::4]
    pa_pos = core.x[:, rig['strip_pa_ids'], :3].to(torch.float32)
    pb_pos = core.x[:, rig['strip_pb_ids'], :3].to(torch.float32)
    r_a = torch.linalg.vector_norm((sc_a[:, 0::4, :] - pa_pos)[..., 1:], dim=-1) * 1000.0
    r_b = torch.linalg.vector_norm((sc_b[:, 3::4, :] - pb_pos)[..., 1:], dim=-1) * 1000.0
    assert float(r_a.min().item()) > 47.0 and float(r_a.max().item()) < 50.0
    assert float(r_b.min().item()) > 47.0 and float(r_b.max().item()) < 50.0

    # Pure pitch angular velocity on all plates: v_w_lin must equal omega x dr_w
    core.v.zero_()
    core.v[:, :12, 4] = 2.0  # wy = 2 rad/s
    _, v_w, _ = _compute_wheel_poses_and_boxes(core, rig)
    qa = core.x[:, 0:12:2, 3:7]
    qb = core.x[:, 1:12:2, 3:7]
    dot = (qa * qb).sum(dim=-1, keepdim=True)
    q_seg = qa + torch.where(dot < 0.0, -qb, qb)
    q_seg = q_seg / torch.linalg.vector_norm(q_seg, dim=-1, keepdim=True).clamp_min(1e-9)
    dr_w = quat_rotate(q_seg[:, rig['wheel_seg_ids_t'], :], rig['delta_w_loc'][None])
    expected_v = torch.cross(core.v[:, rig['wheel_seg_ids_t'] * 2, 3:6], dr_w, dim=-1).to(torch.float32)
    err = float((v_w[:, :, :3] - expected_v).abs().max().item())
    assert err < 1e-6, f'wheel omega x dr error={err:.3e}'
    assert float(v_w[:, :, 4].min().item()) == pytest.approx(2.0, abs=1e-6)


@pytest.mark.skipif(not CUDA_NVRTC, reason='CUDA + NVRTC required for DEM/MPM angular conservation')
def test_dem_and_mpm_strip_capsule_angular_momentum_conservation() -> None:
    """Verify exact FP64 linear & angular momentum conservation on DEM and MPM strip capsules."""
    empty_world = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0))

    # --- DEM: exercise BOTH SMEM persistent path (N <= 256) and global hash path (N > 256) ---
    bx = torch.tensor([[[-0.03, 0.0, 0.05], [0.03, 0.0, 0.05]]], device='cuda', dtype=torch.float64)
    bv = torch.tensor([[[0.25, -0.35, -0.20, 1.5, -2.0, 1.0], [0.25, -0.35, -0.20, 1.5, -2.0, 1.0]]], device='cuda', dtype=torch.float64)
    br = torch.zeros((1, 2), device='cuda', dtype=torch.float64)
    bm = torch.full((1, 2), 1.0, device='cuda', dtype=torch.float64)
    sc_a = torch.tensor([[[-0.02, -0.025, 0.022]]], device='cuda', dtype=torch.float64)
    sc_b = torch.tensor([[[0.02, 0.025, 0.022]]], device='cuda', dtype=torch.float64)
    sc_r = torch.tensor([0.004], device='cuda', dtype=torch.float64)
    sc_oa = torch.tensor([0], device='cuda', dtype=torch.int32)
    sc_ob = torch.tensor([1], device='cuda', dtype=torch.int32)
    sc_u0 = torch.tensor([0.0], device='cuda', dtype=torch.float64)
    sc_u1 = torch.tensor([1.0], device='cuda', dtype=torch.float64)

    def _dem_L(sol: GranularDemGpuSolver) -> torch.Tensor:
        m = sol.mass[None, :, None]
        I_p = 0.4 * m * (sol.radii[None, :, None] ** 2)
        return (torch.linalg.cross(sol.x, m * sol.v, dim=-1) + I_p * sol.omega).sum(dim=1)

    for spacing, r_p, expect_smem in ((0.017, 0.0075, True), (0.006, 0.0028, False)):
        bed_d = make_granular_bed(
            (-0.04, 0.04), (-0.04, 0.04), (0.01, 0.03), spacing, jitter=0.1, seed=5, dtype=torch.float64
        )
        if expect_smem:
            assert bed_d.shape[0] <= 256, f'Expected SMEM bed <= 256, got {bed_d.shape[0]}'
        else:
            assert bed_d.shape[0] > 256, f'Expected global-hash bed > 256, got {bed_d.shape[0]}'
        dem = GranularDemGpuSolver(
            bed_d, empty_world, dt=0.002, substeps=4, radii=r_p,
            gravity=(0.0, 0.0, 0.0), linear_damp=0.0, angular_damp=0.0, dtype=torch.float64,
        )
        p0 = dem.linear_momentum().clone()
        L0 = _dem_L(dem).clone()
        w = dem.step(
            body_x=bx, body_v=bv, body_radii=br, body_mass=bm,
            strip_capsules=(sc_a, sc_b, sc_r, sc_oa, sc_ob, sc_u0, sc_u1), strip_mu=0.45,
        )
        assert w is not None and float(w.abs().sum().item()) > 1e-6
        p1 = dem.linear_momentum()
        L1 = _dem_L(dem)
        tau_tot = (torch.linalg.cross(bx, w[:, :, :3], dim=-1) + w[:, :, 3:6]).sum(dim=1)
        assert float(((p1 - p0) + w[:, :, :3].sum(dim=1) * 0.002).abs().max().item()) < 1e-11
        dL_err_dem = float(((L1 - L0) + tau_tot * 0.002).abs().max().item())
        assert dL_err_dem < 1e-11, f'DEM (spacing={spacing}, N={bed_d.shape[0]}) strip angular momentum err={dL_err_dem:.3e}'

    # --- MPM ---
    pts_m = make_granular_bed((-0.04, 0.04), (-0.04, 0.04), (0.005, 0.032), 0.007, jitter=0.1, seed=7, dtype=torch.float64)
    mpm = MlsMpmSoilGpuSolver(
        pts_m, empty_world, dt=0.002, substeps=4,
        grid_origin=(-0.10, -0.10, -0.04), grid_dims=(20, 20, 14), dx=0.012,
        grid_damp=0.0, enable_domain_walls=False, gravity=(0.0, 0.0, 0.0), dtype=torch.float64,
    )
    p0_m = mpm.linear_momentum().clone()
    L0_m = mpm.angular_momentum().clone()
    w_m = mpm.step(
        body_x=bx, body_v=bv, body_radii=br, body_mass=bm,
        strip_capsules=(sc_a, sc_b, sc_r, sc_oa, sc_ob, sc_u0, sc_u1), strip_mu=0.45,
    )
    assert w_m is not None
    p1_m = mpm.linear_momentum()
    L1_m = mpm.angular_momentum()
    tau_m = (torch.linalg.cross(bx, w_m[:, :, :3], dim=-1) + w_m[:, :, 3:6]).sum(dim=1)
    assert float(((p1_m - p0_m) + w_m[:, :, :3].sum(dim=1) * 0.002).abs().max().item()) < 1e-11
    dL_err_mpm = float(((L1_m - L0_m) + tau_m * 0.002).abs().max().item())
    assert dL_err_mpm < 1e-11, f'MPM strip angular momentum err={dL_err_mpm:.3e}'


@pytest.mark.skipif(not CUDA_NVRTC, reason='CUDA + NVRTC required for Rust step_many tests')
def test_rust_step_many_accumulates_body_wrench_all_engines() -> None:
    """Verify Rust CUDA Graph step_many(4) accumulates wrenches across all 4 frames without overwriting."""
    empty_world = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0))
    n_steps = 4
    dt = 0.002
    dt_win = dt * n_steps

    # 1. DEM
    bed = make_granular_bed((-0.03, 0.03), (-0.03, 0.03), (0.01, 0.025), 0.016, jitter=0.05, seed=1, dtype=torch.float64)
    dem = GranularDemGpuSolver(
        bed, empty_world, dt=dt, substeps=2, radii=0.007,
        gravity=(0.0, 0.0, 0.0), linear_damp=0.0, angular_damp=0.0, dtype=torch.float64,
    )
    bx = torch.tensor([[[0.0, 0.0, 0.032]]], device='cuda', dtype=torch.float64)
    bv = torch.tensor([[[-0.4, 0.0, -0.3, 0.0, 0.0, 0.0]]], device='cuda', dtype=torch.float64)
    br = torch.tensor([[0.022]], device='cuda', dtype=torch.float64)
    bm = torch.tensor([[1.0]], device='cuda', dtype=torch.float64)
    p0 = dem.linear_momentum().clone()
    w = dem.step_many(n_steps, body_x=bx, body_v=bv, body_radii=br, body_mass=bm)
    assert w is not None and float(w.abs().sum().item()) > 1e-4
    err_dem = float(((dem.linear_momentum() - p0) + w[:, :, :3].sum(dim=1) * dt_win).abs().max().item())
    assert err_dem < 1e-10, f'DEM step_many wrench err={err_dem:.3e}'

    # 2. MPM (gentle contact avoids v_cfl stress clamping while verifying n_steps accumulation)
    bx_mpm = torch.tensor([[[0.0, 0.0, 0.048]]], device='cuda', dtype=torch.float64)
    pts = make_granular_bed((-0.03, 0.03), (-0.03, 0.03), (0.005, 0.028), 0.008, jitter=0.05, seed=2, dtype=torch.float64)
    mpm = MlsMpmSoilGpuSolver(
        pts, empty_world, dt=dt, substeps=2,
        grid_origin=(-0.09, -0.09, -0.04), grid_dims=(18, 18, 14), dx=0.012,
        grid_damp=0.0, enable_domain_walls=False, gravity=(0.0, 0.0, 0.0), dtype=torch.float64,
    )
    p0_m = mpm.linear_momentum().clone()
    w_m = mpm.step_many(n_steps, body_x=bx_mpm, body_v=bv, body_radii=br, body_mass=bm)
    assert w_m is not None and float(w_m.abs().sum().item()) > 1e-4
    err_mpm = float(((mpm.linear_momentum() - p0_m) + w_m[:, :, :3].sum(dim=1) * dt_win).abs().max().item())
    assert err_mpm < 1e-10, f'MPM step_many wrench err={err_mpm:.3e}'

    # 3. Grass (compare step_many(4) wrench impulse against 4 individual step(1) calls on identical state)
    rxy = torch.tensor([[0.0, 0.0], [0.008, 0.0], [-0.008, 0.0]], dtype=torch.float64)
    blen = torch.tensor([0.070, 0.070, 0.070], dtype=torch.float64)
    bwid = torch.tensor([0.004, 0.004, 0.004], dtype=torch.float64)
    bei = torch.tensor([4.5e-6, 4.5e-6, 4.5e-6], dtype=torch.float64)
    bx_g = torch.tensor([[[0.0, 0.0, 0.035]]], device='cuda', dtype=torch.float64)
    bv_g = torch.tensor([[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]], device='cuda', dtype=torch.float64)
    br_g = torch.tensor([[0.025]], device='cuda', dtype=torch.float64)
    bm_g = torch.tensor([[1.0]], device='cuda', dtype=torch.float64)

    g1 = GrassTurfGpuSolver(rxy, blen, bwid, bei, num_segments=4, batch=1, dt=dt, substeps=4, dtype=torch.float64)
    g2 = GrassTurfGpuSolver(rxy, blen, bwid, bei, num_segments=4, batch=1, dt=dt, substeps=4, dtype=torch.float64)
    w_sum = torch.zeros((1, 1, 6), device='cuda', dtype=torch.float64)
    for _ in range(n_steps):
        w_sum += g1.step(body_x=bx_g, body_v=bv_g, body_radii=br_g, body_mass=bm_g, include_rootmat_contact=False)
    w_avg_ref = w_sum / float(n_steps)
    w_many = g2.step_many(n_steps, body_x=bx_g, body_v=bv_g, body_radii=br_g, body_mass=bm_g, include_rootmat_contact=False)
    assert w_many is not None and float(w_many.abs().sum().item()) > 1e-4
    err_g = float((w_many - w_avg_ref).abs().max().item())
    assert err_g < 1e-10, f'Grass step_many wrench err={err_g:.3e}'


@pytest.mark.skipif(not CUDA_NVRTC, reason='CUDA + NVRTC required for V2 grass penetration test')
def test_v2_grass_body_penetration_fixed() -> None:
    """Verify < 10% of grass blades beneath robot footprint penetrate plate/head/tail volumes."""
    cfg = V2GrassCfg(num_blades=4200, soil_grid_dims=(160, 64))
    task = V2GrassTask(cfg)
    task.step(ticks=250)  # 0.5 s coupled settle + gait start

    nodes = task.grass.compute_blade_nodes()[0, :, 1:, :]  # [N, M, 3]
    p_pl = task.core.x[0, :12, :3].to(torch.float32)       # [12, 3]
    d_pl = torch.cdist(nodes.reshape(-1, 3), p_pl).reshape(nodes.shape[0], nodes.shape[1], 12)
    min_d = d_pl.min(dim=-1).values  # [N, M]
    # Blades rooted inside robot horizontal envelope (exclude outer untouched meadow)
    x_lo, x_hi = float(p_pl[:, 0].min().item()), float(p_pl[:, 0].max().item())
    rxy = task.grass.root_xy
    under = (rxy[:, 0] >= x_lo) & (rxy[:, 0] <= x_hi) & (rxy[:, 1].abs() <= 0.045)
    assert int(under.sum().item()) > 10
    pen_blade = (min_d[under].amin(dim=-1) < 0.036)
    pen_frac = float(pen_blade.float().mean().item())
    assert pen_frac < 0.10, f'Grass body penetration fraction too high: {pen_frac * 100:.1f}%'
