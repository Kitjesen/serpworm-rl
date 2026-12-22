"""Wave 13B verification: SPH/DFSPH __ldg read-only cache, fast-math, and CUDA Graph capture/replay."""
from __future__ import annotations

import time

import pytest
import torch

from flexgraph.continuum.fluid_sph_gpu import (
    SphFluidGpuSolver,
    make_fluid_block,
    make_fluid_tank_world,
    sample_box_boundary_particles,
)
from flexgraph.gpu_nvrtc import is_gpu_nvrtc_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_gpu_nvrtc_available()),
    reason='CUDA GPU + NVRTC runtime required',
)


@pytest.mark.parametrize(
    ('solver', 'dtype', 'tol'),
    [
        ('wcsph', torch.float32, 1e-6),
        ('wcsph', torch.float64, 1e-12),
        ('dfsph', torch.float32, 1e-6),
        ('dfsph', torch.float64, 1e-12),
    ],
)
def test_cuda_graph_parity_wcsph_and_dfsph(solver: str, dtype: torch.dtype, tol: float) -> None:
    """CUDA Graph capture/replay parity (<1e-6 FP32 / <1e-12 FP64), vorticity, reset(), & zero-sync."""
    sp = 0.04
    world = make_fluid_tank_world((0.0, 0.40), (-0.12, 0.12), z_min=0.0)
    pts = make_fluid_block((0.0, 0.16), (-0.12, 0.12), (0.0, 0.16), sp, dtype=dtype)
    kw = dict(
        batch=2,
        spacing=sp,
        dt=0.002,
        solver=solver,
        dfsph_dens_iters=6,
        dfsph_div_iters=3,
        vorticity_eps=0.1 if solver == 'dfsph' else 0.0,
        dtype=dtype,
    )
    eager = SphFluidGpuSolver(pts, world, use_cuda_graph=False, **kw)
    graphed = SphFluidGpuSolver(pts, world, use_cuda_graph=True, **kw)

    # Give non-zero swirl initial velocity when DFSPH vorticity confinement is active
    if solver == 'dfsph':
        for s in (eager, graphed):
            r = s.x[:, :, :2]
            s.v[:, :, 0] = -0.4 * r[:, :, 1]
            s.v[:, :, 1] = 0.4 * (r[:, :, 0] - 0.08)

    # Step 0 triggers 2-step warmup + snapshot/restore + graph capture + replay
    eager.step()
    graphed.step()
    torch.cuda.synchronize()
    assert len(graphed._cuda_graphs) == 1
    assert float((eager.x - graphed.x).abs().max().item()) < tol
    assert float((eager.v - graphed.v).abs().max().item()) < tol

    for _ in range(19):
        eager.step()
        graphed.step()
    torch.cuda.synchronize()

    x_err_1 = float((eager.x - graphed.x).abs().max().item())
    v_err_1 = float((eager.v - graphed.v).abs().max().item())
    rho_err_1 = float((eager.rho - graphed.rho).abs().max().item())
    p_err_1 = float((eager.pressure - graphed.pressure).abs().max().item())
    assert x_err_1 < tol and v_err_1 < tol and rho_err_1 < tol and p_err_1 < tol

    # reset() preserves _cuda_graphs and replays cleanly with zero host sync
    eager.reset()
    graphed.reset()
    assert len(graphed._cuda_graphs) == 1

    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode('error')
    try:
        for _ in range(50):
            eager.step()
            graphed.step()
    finally:
        torch.cuda.set_sync_debug_mode('default')
    torch.cuda.synchronize()

    x_err_2 = float((eager.x - graphed.x).abs().max().item())
    v_err_2 = float((eager.v - graphed.v).abs().max().item())
    rho_err_2 = float((eager.rho - graphed.rho).abs().max().item())
    p_err_2 = float((eager.pressure - graphed.pressure).abs().max().item())
    motion = float((graphed.x[0, :, 0].max() - pts[:, 0].cuda().max()).item())

    print(
        f'\n[Wave13B parity {solver} {dtype}] '
        f'phase1=(x:{x_err_1:.2e}, v:{v_err_1:.2e}, rho:{rho_err_1:.2e}), '
        f'post_reset=(x:{x_err_2:.2e}, v:{v_err_2:.2e}, rho:{rho_err_2:.2e}), dx={motion:.4f}m'
    )
    assert graphed.check_finite()
    assert motion > 0.02, f'Expected dam-break spread, got dx={motion:.4f}'
    assert x_err_2 < tol and v_err_2 < tol and rho_err_2 < tol and p_err_2 < tol


@pytest.mark.parametrize(
    ('solver', 'integrate_bodies', 'dtype', 'tol'),
    [
        ('wcsph', True, torch.float32, 1e-6),
        ('wcsph', False, torch.float32, 1e-6),
        ('dfsph', True, torch.float32, 1e-6),
        ('dfsph', False, torch.float32, 1e-6),
        ('dfsph', True, torch.float64, 1e-12),
    ],
)
def test_cuda_graph_rigid_body_coupling_parity(
    solver: str,
    integrate_bodies: bool,
    dtype: torch.dtype,
    tol: float,
) -> None:
    """CUDA Graph parity for two-way buoyant rigid_cloud (integrate_bodies=True/False, wrench & pose)."""
    sp = 0.035
    Lx, Ly, Hw, h = 0.28, 0.28, 0.175, 0.0525
    world = make_fluid_tank_world((0.0, Lx), (0.0, Ly), z_min=0.0)
    pts_all = make_fluid_block((0.0, Lx), (0.0, Ly), (0.0, Hw), sp, dtype=dtype)
    c_box = torch.tensor([0.5 * Lx, 0.5 * Ly, Hw + 0.005], dtype=dtype)
    keep = ~(
        (pts_all[:, 0] > c_box[0] - h - 0.5 * sp)
        & (pts_all[:, 0] < c_box[0] + h + 0.5 * sp)
        & (pts_all[:, 1] > c_box[1] - h - 0.5 * sp)
        & (pts_all[:, 1] < c_box[1] + h + 0.5 * sp)
        & (pts_all[:, 2] > c_box[2] - h - 0.5 * sp)
    )
    pts = pts_all[keep].contiguous()
    cloud = sample_box_boundary_particles((h, h, h), sp, body_idx=0, shell_layers=2, dtype=dtype)
    B = 2
    kw = dict(
        batch=B,
        spacing=sp,
        dt=0.002,
        solver=solver,
        dfsph_dens_iters=6,
        dfsph_div_iters=3,
        rigid_cloud=cloud,
        dtype=dtype,
    )
    eager = SphFluidGpuSolver(pts, world, use_cuda_graph=False, **kw)
    graphed = SphFluidGpuSolver(pts, world, use_cuda_graph=True, **kw)

    m_b = 500.0 * ((2.0 * h) ** 3)
    I_inv = 1.0 / ((m_b / 12.0) * (8.0 * h * h))

    def _make_body_state():
        bx = c_box[None, None, :].to(device='cuda', dtype=dtype).expand(B, 1, 3).clone().contiguous()
        bq = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]], device='cuda', dtype=dtype).expand(B, 1, 4).clone().contiguous()
        bv = torch.zeros((B, 1, 6), device='cuda', dtype=dtype)
        bm = torch.full((B, 1), m_b, device='cuda', dtype=dtype)
        bi = torch.full((B, 1, 3), I_inv, device='cuda', dtype=dtype)
        return bx, bq, bv, bm, bi

    bx_e, bq_e, bv_e, bm_e, bi_e = _make_body_state()
    bx_g, bq_g, bv_g, bm_g, bi_g = _make_body_state()

    # Step 0 warms up & captures graph outside sync guard
    w_e = eager.step(
        body_x=bx_e, body_q=bq_e, body_v=bv_e, body_mass=bm_e, body_inv_inertia=bi_e,
        integrate_bodies=integrate_bodies, body_lin_damp=1.2, body_ang_damp=2.0,
    )
    w_g = graphed.step(
        body_x=bx_g, body_q=bq_g, body_v=bv_g, body_mass=bm_g, body_inv_inertia=bi_g,
        integrate_bodies=integrate_bodies, body_lin_damp=1.2, body_ang_damp=2.0,
    )
    torch.cuda.synchronize()
    assert len(graphed._cuda_graphs) == 1
    assert w_e is not None and w_g is not None

    # Replay steps under strict zero host-sync guard
    torch.cuda.set_sync_debug_mode('error')
    try:
        for _ in range(18):
            if not integrate_bodies:
                # Prescribed external body motion between replays (fixed addresses)
                bx_e[:, :, 2].add_(-0.0005)
                bx_g[:, :, 2].add_(-0.0005)
                bv_e[:, :, 2].fill_(-0.25)
                bv_g[:, :, 2].fill_(-0.25)
            w_e = eager.step(
                body_x=bx_e, body_q=bq_e, body_v=bv_e, body_mass=bm_e, body_inv_inertia=bi_e,
                integrate_bodies=integrate_bodies, body_lin_damp=1.2, body_ang_damp=2.0,
            )
            w_g = graphed.step(
                body_x=bx_g, body_q=bq_g, body_v=bv_g, body_mass=bm_g, body_inv_inertia=bi_g,
                integrate_bodies=integrate_bodies, body_lin_damp=1.2, body_ang_damp=2.0,
            )
    finally:
        torch.cuda.set_sync_debug_mode('default')
    torch.cuda.synchronize()

    assert w_e is not None and w_g is not None
    x_err = float((eager.x - graphed.x).abs().max().item())
    v_err = float((eager.v - graphed.v).abs().max().item())
    bx_err = float((bx_e - bx_g).abs().max().item())
    bq_err = float((bq_e - bq_g).abs().max().item())
    bv_err = float((bv_e - bv_g).abs().max().item())
    w_err = float((w_e - w_g).abs().max().item())
    v_tol = 1e-5 if (dtype == torch.float32 and solver == 'dfsph' and integrate_bodies) else tol
    w_tol = 2e-5 if dtype == torch.float32 else 1e-11

    print(
        f'\n[Wave13B RB {solver} int={integrate_bodies} {dtype}] '
        f'fluid_x={x_err:.2e}, fluid_v={v_err:.2e}, bx={bx_err:.2e}, bq={bq_err:.2e}, bv={bv_err:.2e}, wrench={w_err:.2e}'
    )
    assert graphed.check_finite()
    assert x_err < tol and v_err < v_tol
    assert bx_err < tol and bq_err < tol and bv_err < tol
    assert w_err < w_tol
    assert float(w_g[:, 0, 2].abs().max().item()) > 0.1

    # Verify set_rigid_boundary_cloud clears cached CUDA graphs and 2D/None views work cleanly
    graphed.set_rigid_boundary_cloud(cloud)
    assert len(graphed._cuda_graphs) == 0
    if integrate_bodies and dtype == torch.float32:
        bx_2d_e = bx_e[0].clone()
        bx_2d_g = bx_g[0].clone()
        bv_2d_e = bv_e[0].clone()
        bv_2d_g = bv_g[0].clone()
        bm_1d = bm_e[0].clone()
        for _ in range(3):
            we2 = eager.step(body_x=bx_2d_e, body_v=bv_2d_e, body_mass=bm_1d, integrate_bodies=True)
            wg2 = graphed.step(body_x=bx_2d_g, body_v=bv_2d_g, body_mass=bm_1d, integrate_bodies=True)
        torch.cuda.synchronize()
        assert len(graphed._cuda_graphs) == 1
        assert float((bx_2d_e - bx_2d_g).abs().max().item()) < tol
        assert we2 is not None and wg2 is not None and float((we2 - wg2).abs().max().item()) < w_tol


def test_cuda_graph_outer_capture_compatibility() -> None:
    """When an outer CUDAGraph is already capturing, solver skips inner graph capture cleanly."""
    sp = 0.04
    world = make_fluid_tank_world((0.0, 0.36), (-0.12, 0.12), z_min=0.0)
    pts = make_fluid_block((0.0, 0.16), (-0.12, 0.12), (0.0, 0.16), sp, dtype=torch.float32)
    eager = SphFluidGpuSolver(pts, world, batch=1, spacing=sp, dt=0.002, solver='dfsph', use_cuda_graph=False)
    nested = SphFluidGpuSolver(pts, world, batch=1, spacing=sp, dt=0.002, solver='dfsph', use_cuda_graph=True)

    # Warmup CUDA allocator/driver with a different dt so dt=0.002 enters outer capture uncached
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        nested.step(0.001)
    torch.cuda.current_stream().wait_stream(side)
    nested.reset()
    n_cached_before = len(nested._cuda_graphs)

    outer = torch.cuda.CUDAGraph()
    with torch.cuda.graph(outer):
        nested.step(0.002)
    nested.reset()
    assert len(nested._cuda_graphs) == n_cached_before

    for _ in range(5):
        eager.step(0.002)
        outer.replay()
    torch.cuda.synchronize()
    assert float((eager.x - nested.x).abs().max().item()) < 1e-6


def test_dfsph_fast_math_accuracy_and_cudagraph_speedup() -> None:
    """fast_math=True DFSPH dam break runs finite & accurate (<3% rho err) + measures CUDA Graph speedup."""
    sp = 0.025
    world = make_fluid_tank_world((0.0, 0.50), (0.0, 0.25), z_min=0.0)
    pts = make_fluid_block((0.0, 0.175), (0.0, 0.25), (0.0, 0.25), sp, dtype=torch.float32)

    # 1. Accuracy check: fast_math=True + use_cuda_graph=True dam break
    sol_fm = SphFluidGpuSolver(
        pts, world, batch=2, spacing=sp, dt=0.002,
        solver='dfsph', dfsph_dens_iters=8, dfsph_div_iters=4,
        use_cuda_graph=True, fast_math=True, dtype=torch.float32,
    )
    x0_max = float(sol_fm.x[0, :, 0].max().item())
    for _ in range(120):
        sol_fm.step()
    torch.cuda.synchronize()
    assert sol_fm.check_finite()
    x1_max = float(sol_fm.x[0, :, 0].max().item())
    assert x1_max > x0_max + 0.15, f'Dam front did not advance: {x0_max:.3f} -> {x1_max:.3f}'
    interior = sol_fm.rho[0][sol_fm.rho[0] >= 850.0]
    assert interior.numel() > 10
    rho_err = abs(float(interior.mean().item()) - 1000.0) / 1000.0
    assert rho_err < 0.03, f'fast_math DFSPH interior density error {rho_err:.4f} >= 0.03'

    # 2. Wall-clock benchmark over 100 DFSPH steps: eager vs CUDA Graph (+ fast_math)
    sol_eager = SphFluidGpuSolver(
        pts, world, batch=2, spacing=sp, dt=0.002,
        solver='dfsph', dfsph_dens_iters=8, dfsph_div_iters=4,
        use_cuda_graph=False, fast_math=False, dtype=torch.float32,
    )
    sol_graph_ieee = SphFluidGpuSolver(
        pts, world, batch=2, spacing=sp, dt=0.002,
        solver='dfsph', dfsph_dens_iters=8, dfsph_div_iters=4,
        use_cuda_graph=True, fast_math=False, dtype=torch.float32,
    )
    sol_graph_fm = SphFluidGpuSolver(
        pts, world, batch=2, spacing=sp, dt=0.002,
        solver='dfsph', dfsph_dens_iters=8, dfsph_div_iters=4,
        use_cuda_graph=True, fast_math=True, dtype=torch.float32,
    )

    def _bench(sol: SphFluidGpuSolver, steps: int = 100) -> float:
        for _ in range(3):
            sol.step()
        sol.reset()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            sol.step()
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    t_eager = _bench(sol_eager, 100)
    t_graph_ieee = _bench(sol_graph_ieee, 100)
    t_graph_fm = _bench(sol_graph_fm, 100)
    speedup_ieee = t_eager / max(t_graph_ieee, 1e-9)
    speedup_fm = t_eager / max(t_graph_fm, 1e-9)

    print(
        f'\n[Wave13B DFSPH N={sol_fm.N}x2={2 * sol_fm.N}] '
        f'rho_err={rho_err * 100:.2f}%, '
        f'100-step eager={t_eager * 1000:.1f}ms, '
        f'graph_ieee={t_graph_ieee * 1000:.1f}ms ({speedup_ieee:.2f}x), '
        f'graph_fm={t_graph_fm * 1000:.1f}ms ({speedup_fm:.2f}x)'
    )
    assert sol_graph_ieee.check_finite() and sol_graph_fm.check_finite()
    assert speedup_fm > 1.05, f'Expected CUDA Graph + fast_math speedup > 1.05x, got {speedup_fm:.2f}x'
