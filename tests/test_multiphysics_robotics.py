"""Phase-8 Track 1 GPU Tests: Coupled Multi-Physics Deformable Robotics.

Quantitatively verifies on RTX 5060 (``sm_120`` NVRTC):
  * Test 0: Exact Newton's 3rd-law impulse conservation for OBB rigid-body coupling
    (single OBB + symmetric dual-pad pinch) across ``SoftTetGpuSolver``,
    ``ClothShellGpuSolver``, and ``MlsMpmSoilGpuSolver``, live zero-copy PBR render
    properties, and zero-host-sync enforcement (``set_sync_debug_mode('error')``).
  * Test 1: ``FrankaSoftGraspTask`` — Franka Panda ``<mimic>`` gripper squeezing &
    lifting a 3D Stable Neo-Hookean tetrahedral sponge (+15+ cm lift, visible elastic
    compression, zero mesh inversion ``min_detF > 0``, two-way finger forces, batched
    RTX 5060 throughput & VRAM).
  * Test 2: ``FrankaClothLiftTask`` — Franka Panda pinching & lifting a 3D cloth sheet
    purely via frictional contact (+18+ cm lift, natural catenary drape, gravity-contact
    force balance, zero explosion, batched throughput & VRAM).
  * Test 3: ``Go2MpmSandWalkTask`` — Unitree Go2 walking with trained GPU trot policy
    (``runs/go2_fast/go2_fast_policy.pt``) across a 3D Drucker-Prager MPM sand bed
    (forward locomotion, permanent sunken footprints > 5 mm, two-way GRFs, zero host
    sync, batched throughput & VRAM).
"""
from __future__ import annotations

import time

import pytest
import torch

from flexgraph.continuum.granular_gpu import MlsMpmSoilGpuSolver
from flexgraph.continuum.soft_fem_gpu import (
    ClothShellGpuSolver,
    SoftTetGpuSolver,
    make_cloth_grid,
    make_tet_box,
)
from flexgraph.engine.deformable_tasks import (
    FrankaClothLiftCfg,
    FrankaClothLiftTask,
    FrankaSoftGraspCfg,
    FrankaSoftGraspTask,
    Go2MpmSandWalkCfg,
    Go2MpmSandWalkTask,
)
from flexgraph.engine.world import is_unified_engine_available
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_unified_engine_available()),
    reason='CUDA GPU + NVRTC unified engine required',
)


# ---------------------------------------------------------------------------
# Test 0: Exact OBB Two-Way Newton's 3rd Law, Zero-Copy Render Tensors & Zero Sync
# ---------------------------------------------------------------------------
def test_0_obb_two_way_newton_third_law_and_render_exports() -> None:
    """Verify 1e-12 FP64 Newton 3rd-law parity for OBB coupling & live zero-copy render views."""
    dev = torch.device('cuda')
    dt = 0.002
    far_floor = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=-5.0)], gravity_m_s2=(0.0, 0.0, 0.0))

    # --- A. SoftTet dual-pad OBB pinch Newton's 3rd-law check (FP64) ---
    verts, tets = make_tet_box(3, 3, 3, size=(0.05, 0.05, 0.05), center=(0.0, 0.0, 0.0), dtype=torch.float64)
    soft = SoftTetGpuSolver(
        verts, tets, far_floor, batch=2, dt=dt, substeps=1,
        vertex_radius=0.003, device=dev, dtype=torch.float64,
    )
    assert soft.surface_verts.data_ptr() == soft.x.data_ptr()
    assert soft.particle_pos.data_ptr() == soft.x.data_ptr()
    assert soft.surface_faces.ndim == 2 and soft.surface_faces.shape[1] == 3 and soft.surface_faces.shape[0] > 0
    assert float(soft.min_det_f().amin().item()) > 0.999

    # Two opposing finger-pad OBBs closing symmetrically on the sponge along +/-Y while lifting +Z
    bx = torch.tensor([[[-0.0, -0.028, 0.0], [0.0, +0.028, 0.0]]], device=dev, dtype=torch.float64).expand(2, 2, 3).contiguous()
    bv = torch.tensor([[[0.0, +0.4, 0.25, 0.0, 0.0, 0.0], [0.0, -0.4, 0.25, 0.0, 0.0, 0.0]]], device=dev, dtype=torch.float64).expand(2, 2, 6).contiguous()
    br = torch.zeros((2, 2), device=dev, dtype=torch.float64)
    bm = torch.full((2, 2), 0.5, device=dev, dtype=torch.float64)
    bq = torch.tensor([[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]], device=dev, dtype=torch.float64).expand(2, 2, 4).contiguous()
    bh = torch.tensor([[0.02, 0.010, 0.02], [0.02, 0.010, 0.02]], device=dev, dtype=torch.float64)
    bo = torch.tensor([0, 1], device=dev, dtype=torch.int32)

    p_before = soft.linear_momentum().clone()
    w_buf = torch.empty((2, 2, 6), device=dev, dtype=torch.float64)
    w_soft = soft.couple_rigid_bodies(
        bx, bv, br, bm, dt=dt, mu=1.5, boxes=(bx, bq, bh, bo), wrench_out=w_buf
    )
    assert w_soft.data_ptr() == w_buf.data_ptr()
    dp_soft = soft.linear_momentum() - p_before
    j_bodies = w_soft[:, :, :3].sum(dim=1) * dt
    imp_mag = float(torch.linalg.vector_norm(dp_soft[0]).item())
    rel_err_soft = float(torch.linalg.vector_norm(dp_soft + j_bodies).item()) / max(imp_mag, 1e-12)
    assert imp_mag > 1e-4, f'Expected active OBB impulse on SoftTet, got {imp_mag}'
    assert rel_err_soft < 1e-12, f'SoftTet OBB Newton 3rd-law error too large: {rel_err_soft:.3e}'
    # Symmetric pinch => equal & opposite Fy on left vs right pad!
    fy_l, fy_r = float(w_soft[0, 0, 1].item()), float(w_soft[0, 1, 1].item())
    assert fy_l < -1.0 and fy_r > 1.0 and abs(fy_l + fy_r) / abs(fy_r) < 1e-10

    # --- B. Cloth symmetric dual-pad pinch Newton's 3rd-law check (FP64) ---
    c_verts, c_tris = make_cloth_grid(7, 7, size=(0.12, 0.12), z=0.0, center=(0.0, 0.0), dtype=torch.float64)
    cloth = ClothShellGpuSolver(
        c_verts, c_tris, far_floor, batch=2, dt=dt, substeps=1,
        thickness=0.005, device=dev, dtype=torch.float64,
    )
    assert cloth.surface_verts.data_ptr() == cloth.x.data_ptr()
    assert cloth.surface_faces.data_ptr() == cloth.tris.data_ptr()
    # Two pads overlapping the y=0 cloth vertices symmetrically from -y and +y while moving upward (+z)
    bx_c = torch.tensor([[[0.0, -0.011, 0.0], [0.0, +0.011, 0.0]]], device=dev, dtype=torch.float64).expand(2, 2, 3).contiguous()
    bv_c = torch.tensor([[[0.0, +0.1, 0.5, 0.0, 0.0, 0.0], [0.0, -0.1, 0.5, 0.0, 0.0, 0.0]]], device=dev, dtype=torch.float64).expand(2, 2, 6).contiguous()
    p_before_c = cloth.linear_momentum().clone()
    w_cloth = cloth.couple_rigid_bodies(bx_c, bv_c, br, bm, dt=dt, mu=2.0, boxes=(bx_c, bq, bh, bo))
    dp_cloth = cloth.linear_momentum() - p_before_c
    j_bodies_c = w_cloth[:, :, :3].sum(dim=1) * dt
    imp_c = float(torch.linalg.vector_norm(dp_cloth[0]).item())
    rel_err_cloth = float(torch.linalg.vector_norm(dp_cloth + j_bodies_c).item()) / max(imp_c, 1e-12)
    assert imp_c > 1e-5, f'Expected active dual-pad pinch impulse on Cloth, got {imp_c}'
    assert rel_err_cloth < 1e-12, f'Cloth OBB Newton 3rd-law error too large: {rel_err_cloth:.3e}'
    # Dual-pad pinch symmetry: left & right pads split vertical friction 50/50 and oppose in Y!
    assert abs(float(w_cloth[0, 0, 1].item()) + float(w_cloth[0, 1, 1].item())) < 1e-10
    assert abs(float(w_cloth[0, 0, 2].item()) - float(w_cloth[0, 1, 2].item())) < 1e-10
    assert float(w_cloth[0, 0, 2].item()) < -1e-3  # downward reaction on upward-moving pad

    # --- C. MLS-MPM OBB coupling Newton's 3rd-law & heightfield check (FP64) ---
    pts = torch.stack(
        torch.meshgrid(
            torch.linspace(-0.04, 0.04, 6),
            torch.linspace(-0.04, 0.04, 6),
            torch.linspace(-0.02, 0.02, 4),
            indexing='ij',
        ),
        dim=-1,
    ).reshape(-1, 3).to(dtype=torch.float64)
    mpm = MlsMpmSoilGpuSolver(
        pts, far_floor, batch=2, dt=dt, substeps=1,
        grid_origin=(-0.15, -0.15, -0.10), grid_dims=(16, 16, 12), dx=0.02,
        device=dev, dtype=torch.float64,
    )
    assert mpm.particle_pos.data_ptr() == mpm.x.data_ptr()
    assert mpm.surface_faces is None
    hf, hx, hy = mpm.compute_heightfield(nx=8, ny=8, x_range=(-0.06, 0.06), y_range=(-0.06, 0.06))
    assert hf.shape == (2, 8, 8) and hx.shape == (8,) and hy.shape == (8,)

    bx_m = torch.tensor([[[0.0, 0.0, 0.03]]], device=dev, dtype=torch.float64).expand(2, 1, 3).contiguous()
    bv_m = torch.tensor([[[0.2, 0.0, -0.6, 0.0, 0.0, 0.0]]], device=dev, dtype=torch.float64).expand(2, 1, 6).contiguous()
    br_m = torch.zeros((2, 1), device=dev, dtype=torch.float64)
    bm_m = torch.full((2, 1), 1.0, device=dev, dtype=torch.float64)
    bq_m = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]], device=dev, dtype=torch.float64).expand(2, 1, 4).contiguous()
    bh_m = torch.tensor([[0.03, 0.03, 0.025]], device=dev, dtype=torch.float64)
    bo_m = torch.tensor([0], device=dev, dtype=torch.int32)
    p_before_m = mpm.linear_momentum().clone()
    w_mpm = mpm.couple_rigid_bodies(bx_m, bv_m, br_m, bm_m, dt=dt, mu=0.8, boxes=(bx_m, bq_m, bh_m, bo_m))
    dp_mpm = mpm.linear_momentum() - p_before_m
    j_mpm = w_mpm[:, :, :3].sum(dim=1) * dt
    imp_m = float(torch.linalg.vector_norm(dp_mpm[0]).item())
    rel_err_mpm = float(torch.linalg.vector_norm(dp_mpm + j_mpm).item()) / max(imp_m, 1e-12)
    assert imp_m > 1e-4, f'Expected active OBB impulse on MPM, got {imp_m}'
    assert rel_err_mpm < 1e-12, f'MPM OBB Newton 3rd-law error too large: {rel_err_mpm:.3e}'

    # --- D. Selective zero-sync reset_envs check ---
    soft.x[0].add_(0.123)
    soft.x[1].add_(0.456)
    mask = torch.tensor([True, False], device=dev)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode('error')
    try:
        soft.reset_envs(mask)
        cloth.reset_envs(mask)
        mpm.reset_envs(mask)
    finally:
        torch.cuda.set_sync_debug_mode('default')
    torch.cuda.synchronize()
    assert torch.allclose(soft.x[0], soft.rest_verts)
    assert not torch.allclose(soft.x[1], soft.rest_verts)

    print(
        f'\n[Test 0 OBB 3rd-Law] SoftTet rel_err={rel_err_soft:.2e} (Fy_L={fy_l:.2f}N, Fy_R={fy_r:.2f}N), '
        f'Cloth rel_err={rel_err_cloth:.2e}, MPM rel_err={rel_err_mpm:.2e} | zero-sync reset_envs OK'
    )


# ---------------------------------------------------------------------------
# Test 1: Franka Panda Squeezing & Lifting a Deformable 3D SoftTet Sponge
# ---------------------------------------------------------------------------
def test_1_franka_soft_tet_sponge_grasp_and_lift() -> None:
    """Franka Panda <mimic> gripper compresses & lifts a 3D Neo-Hookean soft sponge +15+ cm."""
    task = FrankaSoftGraspTask(FrankaSoftGraspCfg(batch=4))
    metrics = task.run_grasp_and_lift()

    print(
        f"\n[Test 1 Franka+SoftTet] width: {metrics['initial_width_m']*1e3:.2f} -> "
        f"{metrics['pinched_width_m']*1e3:.2f} mm (compress={metrics['compression_ratio']*100:.1f}%, "
        f"zone={metrics['pinch_zone_compression_ratio']*100:.1f}%), "
        f"lift=+{metrics['lift_m']*1e3:.1f} mm, min_detF={metrics['min_det_f']:.3f}, "
        f"Fy=({metrics['left_finger_fy_N']:+.2f}, {metrics['right_finger_fy_N']:+.2f}) N, "
        f"Fz_sum={metrics['finger_fz_sum_N']:+.3f} N (W={metrics['sponge_weight_N']:.3f} N), "
        f"mimic_err={metrics['mimic_err_rad']:.2e} rad"
    )

    assert metrics['finite'], 'NaN/Inf detected in FrankaSoftGraspTask'
    assert metrics['compression_ratio'] > 0.08, f"Expected visible elastic compression > 8%, got {metrics['compression_ratio']:.3f}"
    assert metrics['lift_m'] > 0.15, f"Expected sustained lift > 15 cm, got {metrics['lift_m']:.4f} m"
    assert metrics['min_lift_m'] > 0.14, f"All batch envs must lift cleanly, min_lift={metrics['min_lift_m']:.4f} m"
    assert metrics['min_det_f'] > 0.10, f"Tetrahedral mesh inversion detected: min_detF={metrics['min_det_f']:.4f}"
    assert metrics['peak_finger_fy_N'] > 0.5, f"Expected real two-way finger pinch reaction > 0.5 N, got {metrics['peak_finger_fy_N']:.3f}"
    assert metrics['finger_fz_sum_N'] < -0.15, f"Expected downward sponge weight reaction on fingers, got {metrics['finger_fz_sum_N']:.3f}"
    assert metrics['mimic_err_rad'] < 1e-4, f"Mimic constraint error too large: {metrics['mimic_err_rad']:.2e}"

    # Verify zero-copy render view & zero-host-sync steady step + batched throughput
    rs = task.get_render_state()
    assert rs.surface_verts is not None and rs.surface_faces is not None
    assert rs.surface_verts.data_ptr() == task.soft.x.data_ptr()

    task_b = FrankaSoftGraspTask(FrankaSoftGraspCfg(batch=16))
    tgt_b = task_b.world.act_target.clone()
    tgt_b[:, 7] = task_b.cfg.finger_close_target
    task_b.step(tgt_b, steps=10)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    torch.cuda.set_sync_debug_mode('error')
    try:
        t0 = time.perf_counter()
        task_b.step(tgt_b, steps=50)
    finally:
        torch.cuda.set_sync_debug_mode('default')
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    env_sps = (16 * 50) / max(elapsed, 1e-9)
    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    print(f'[Test 1 Perf B=16] {env_sps:,.0f} coupled env-steps/s ({elapsed*1e3/50:.2f} ms/step), peak VRAM={peak_mb:.1f} MB | zero-sync OK')
    assert task_b.world.check_finite() and task_b.soft.check_finite()


# ---------------------------------------------------------------------------
# Test 2: Franka Panda Pinching & Lifting a Deformable 3D Cloth Sheet
# ---------------------------------------------------------------------------
def test_2_franka_cloth_pinch_lift_and_drape() -> None:
    """Franka Panda pinches & lifts a deformable 3D cloth sheet +18+ cm with natural draping."""
    task = FrankaClothLiftTask(FrankaClothLiftCfg(batch=4))
    metrics = task.run_pinch_and_lift()

    print(
        f"\n[Test 2 Franka+Cloth] peak_lift=+{metrics['peak_lift_m']*1e3:.1f} mm, "
        f"com_lift=+{metrics['com_lift_m']*1e3:.1f} mm, drape_drop={metrics['drape_drop_m']*1e3:.1f} mm, "
        f"hold_Fz={metrics.get('hold_finger_fz_N', metrics['finger_fz_sum_N']):+.4f} N "
        f"(W_cloth={metrics['cloth_weight_N']:.4f} N), max_v={metrics['max_vertex_speed_m_s']:.3f} m/s, "
        f"mimic_err={metrics['mimic_err_rad']:.2e} rad"
    )

    assert metrics['finite'], 'NaN/Inf detected in FrankaClothLiftTask'
    assert metrics['peak_lift_m'] > 0.18, f"Expected cloth peak lift > 18 cm, got {metrics['peak_lift_m']:.4f} m"
    assert metrics['min_peak_lift_m'] > 0.17, f"All envs must lift cloth cleanly, min={metrics['min_peak_lift_m']:.4f} m"
    assert metrics['drape_drop_m'] > 0.08, f"Expected natural catenary draping > 8 cm, got {metrics['drape_drop_m']:.4f} m"
    assert metrics['max_vertex_speed_m_s'] < 2.0, f"Cloth instability / explosion detected: max_v={metrics['max_vertex_speed_m_s']:.3f}"
    hold_fz = metrics.get('hold_finger_fz_N', metrics['finger_fz_sum_N'])
    assert hold_fz < -0.04, f"Expected downward cloth weight reaction on fingers, got {hold_fz:.4f} N"
    assert abs(hold_fz) < 3.0 * metrics['cloth_weight_N'] + 0.1, f'Unexpected cloth force balance: Fz={hold_fz:.4f} vs W={metrics["cloth_weight_N"]:.4f}'
    assert metrics['mimic_err_rad'] < 1e-4, f"Mimic constraint error too large: {metrics['mimic_err_rad']:.2e}"

    rs = task.get_render_state()
    assert rs.surface_verts is not None and rs.surface_faces is not None
    assert rs.surface_verts.data_ptr() == task.cloth.x.data_ptr()

    # Batched B=16 zero-sync throughput + peak VRAM
    task_b = FrankaClothLiftTask(FrankaClothLiftCfg(batch=16))
    tgt_b = task_b.world.act_target.clone()
    tgt_b[:, 7] = task_b.cfg.finger_close_target
    task_b.step(tgt_b, steps=10)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    torch.cuda.set_sync_debug_mode('error')
    try:
        t0 = time.perf_counter()
        task_b.step(tgt_b, steps=50)
    finally:
        torch.cuda.set_sync_debug_mode('default')
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    env_sps = (16 * 50) / max(elapsed, 1e-9)
    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    print(f'[Test 2 Perf B=16] {env_sps:,.0f} coupled env-steps/s ({elapsed*1e3/50:.2f} ms/step), peak VRAM={peak_mb:.1f} MB | zero-sync OK')
    assert task_b.world.check_finite() and task_b.cloth.check_finite()


# ---------------------------------------------------------------------------
# Test 3: Unitree Go2 Walking on 3D Drucker-Prager MPM Sand Bed + Footprints
# ---------------------------------------------------------------------------
def test_3_go2_mpm_drucker_prager_sand_walk_and_footprints() -> None:
    """Unitree Go2 runs trained trot policy across 3D MPM sand, leaving real sunken footprints."""
    task = Go2MpmSandWalkTask(Go2MpmSandWalkCfg(batch=4))
    metrics = task.run_walk(duration_s=2.0, cmd=(0.7, 0.0, 0.0))

    print(
        f"\n[Test 3 Go2+MPM Sand] dist_x=+{metrics['distance_x_m']:.3f} m "
        f"(min=+{metrics['min_distance_x_m']:.3f} m), base_z={metrics['base_z_m']:.3f} m "
        f"(min={metrics['min_base_z_m']:.3f} m), max_tilt={metrics['max_tilt_deg']:.1f} deg, "
        f"footprint_depth={metrics['footprint_depth_m']*1e3:.2f} mm "
        f"(p99={metrics['footprint_p99_depth_m']*1e3:.2f} mm, cells={metrics['footprint_area_cells']:.0f}), "
        f"mean_MPM_GRF_z={metrics['mean_mpm_grf_z_N']:.1f} N, survived={metrics['survived_frac']*100:.0f}%"
    )

    assert metrics['finite'], 'NaN/Inf detected in Go2MpmSandWalkTask'
    assert metrics['survived_frac'] == 1.0, f"Go2 fell on MPM sand: survived_frac={metrics['survived_frac']}"
    assert metrics['distance_x_m'] > 0.40, f"Expected forward locomotion > 0.40 m on MPM sand, got {metrics['distance_x_m']:.3f} m"
    assert metrics['min_base_z_m'] > 0.18, f"Go2 sank/collapsed too low: min_base_z={metrics['min_base_z_m']:.3f} m"
    assert metrics['max_tilt_deg'] < 35.0, f"Go2 tilted excessively: max_tilt={metrics['max_tilt_deg']:.1f} deg"
    assert metrics['footprint_depth_m'] > 0.005, f"Expected plastic sunken footprints > 5 mm, got {metrics['footprint_depth_m']*1e3:.2f} mm"
    assert metrics['footprint_area_cells'] >= 4.0, f"Expected visible footprint trail, got {metrics['footprint_area_cells']} cells"
    assert metrics['mean_mpm_grf_z_N'] > 40.0, f"Expected real two-way MPM ground reaction force > 40 N, got {metrics['mean_mpm_grf_z_N']:.1f} N"

    rs = task.get_render_state(include_heightfield=True)
    assert rs.particle_pos.data_ptr() == task.mpm.x.data_ptr()
    assert rs.heightfield is not None and rs.heightfield.shape[0] == 4

    # Batched B=8 zero-sync step_policy() throughput & peak VRAM
    task_b = Go2MpmSandWalkTask(Go2MpmSandWalkCfg(batch=8), policy=task.policy)
    cmd_b = torch.tensor([0.7, 0.0, 0.0], device=task_b.device, dtype=torch.float32)
    task_b.step_policy(cmd_b)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    torch.cuda.set_sync_debug_mode('error')
    try:
        t0 = time.perf_counter()
        for _ in range(25):
            task_b.step_policy(cmd_b)
    finally:
        torch.cuda.set_sync_debug_mode('default')
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    phys_steps = 25 * task_b.cfg.decimation
    env_sps = (8 * phys_steps) / max(elapsed, 1e-9)
    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    print(
        f'[Test 3 Perf B=8, N={task_b.mpm.N}] {env_sps:,.0f} coupled physics env-steps/s '
        f'({elapsed*1e3/25:.2f} ms/policy-step), peak VRAM={peak_mb:.1f} MB | zero-sync OK'
    )
    assert task_b.world.check_finite() and task_b.mpm.check_finite()
