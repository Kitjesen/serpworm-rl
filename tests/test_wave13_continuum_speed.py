"""Wave 13A Verification & Benchmark Tests: VBD & Cosserat Shared-Memory Mega-Kernels + CUDA Graphs."""
from __future__ import annotations

import time

import pytest
import torch

from flexgraph.continuum.cosserat_rod_gpu import CosseratRodGpuSolver, make_straight_rod
from flexgraph.continuum.soft_fem_gpu import SoftTetGpuSolver, make_tet_box
from flexgraph.gpu_nvrtc import is_gpu_nvrtc_available
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF

pytestmark = pytest.mark.skipif(
    not is_gpu_nvrtc_available(),
    reason='CUDA GPU + NVRTC runtime required',
)


def _sync_time() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


@pytest.mark.parametrize('rho_cheb', [0.0, 0.85])
def test_vbd_fused_vs_unfused_parity_fp64(rho_cheb: float) -> None:
    """Fused VBD mega-kernel matches unfused multi-kernel VBD to < 1e-11 in FP64 (with & without Chebyshev)."""
    verts, tets = make_tet_box(3, 3, 3, size=(0.10, 0.10, 0.10), center=(0.0, 0.0, 0.06))
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)], gravity_m_s2=(0.0, 0.0, -9.81))

    kw = dict(
        batch=8, dt=0.005, substeps=2,
        youngs_modulus=5.0e5, poisson_ratio=0.40, density=1200.0,
        rayleigh_alpha=1.5, kelvin_beta=0.002,
        sdf_k=8.0e4, sdf_c=40.0, sdf_mu=0.6,
        integrator='vbd', vbd_iters=10, vbd_chebyshev_rho=rho_cheb,
        dtype=torch.float64,
    )
    sol_fused = SoftTetGpuSolver(verts, tets, world=world, use_fused_megakernel=True, **kw)
    sol_ref = SoftTetGpuSolver(verts, tets, world=world, use_fused_megakernel=False, **kw)

    # Pin partial top edge on some envs and apply initial velocities + external loads
    pin_mask = torch.zeros((sol_fused.batch, sol_fused.V), dtype=torch.bool)
    pin_mask[:4, 0] = True
    pin_mask[:4, 3] = True
    sol_fused.set_pins(pin_mask)
    sol_ref.set_pins(pin_mask)

    torch.manual_seed(13)
    v0 = 0.25 * torch.randn((sol_fused.batch, sol_fused.V, 3), device='cuda', dtype=torch.float64)
    v0[:, :, 2] -= 0.8
    v0[pin_mask] = 0.0
    sol_fused.v.copy_(v0)
    sol_ref.v.copy_(v0)

    ext_f = torch.zeros((sol_fused.batch, sol_fused.V, 3), device='cuda', dtype=torch.float64)
    ext_f[:, -1, 0] = 2.0
    ext_f[:, -1, 1] = -1.5

    for _ in range(20):
        sol_fused.step(ext_forces=ext_f)
        sol_ref.step(ext_forces=ext_f)

    assert sol_fused.check_finite() and sol_ref.check_finite()
    dx = float((sol_fused.x - sol_ref.x).abs().max().item())
    dv = float((sol_fused.v - sol_ref.v).abs().max().item())
    dx_tilde = float((sol_fused._x_tilde - sol_ref._x_tilde).abs().max().item())
    assert dx < 1e-11, f'VBD FP64 parity x failed (rho={rho_cheb}): dx={dx:.3e}'
    assert dv < 1e-11, f'VBD FP64 parity v failed (rho={rho_cheb}): dv={dv:.3e}'
    assert dx_tilde < 1e-11, f'VBD FP64 parity x_tilde failed (rho={rho_cheb}): {dx_tilde:.3e}'


def test_vbd_fused_vs_unfused_parity_fp32_and_fast_math() -> None:
    """Fused VBD mega-kernel matches unfused VBD to < 1e-5 in FP32 and supports fast_math=True."""
    verts, tets = make_tet_box(3, 3, 3, size=(0.10, 0.10, 0.10), center=(0.0, 0.0, 0.06))
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)], gravity_m_s2=(0.0, 0.0, -9.81))

    kw = dict(
        batch=8, dt=0.005, substeps=1,
        youngs_modulus=5.0e5, poisson_ratio=0.40, density=1200.0,
        rayleigh_alpha=1.0, kelvin_beta=0.002,
        sdf_k=8.0e4, sdf_c=40.0, sdf_mu=0.6,
        integrator='vbd', vbd_iters=10, vbd_chebyshev_rho=0.85,
        dtype=torch.float32,
    )
    sol_fused = SoftTetGpuSolver(verts, tets, world=world, use_fused_megakernel=True, fast_math=False, **kw)
    sol_ref = SoftTetGpuSolver(verts, tets, world=world, use_fused_megakernel=False, fast_math=False, **kw)
    sol_fm = SoftTetGpuSolver(verts, tets, world=world, use_fused_megakernel=True, fast_math=True, **kw)

    for _ in range(15):
        sol_fused.step()
        sol_ref.step()
        sol_fm.step()

    assert sol_fused.check_finite() and sol_ref.check_finite() and sol_fm.check_finite()
    dx = float((sol_fused.x - sol_ref.x).abs().max().item())
    dv = float((sol_fused.v - sol_ref.v).abs().max().item())
    dx_fm = float((sol_fm.x - sol_ref.x).abs().max().item())
    assert dx < 1e-5, f'VBD FP32 parity x failed: dx={dx:.3e}'
    assert dv < 5e-4, f'VBD FP32 parity v failed: dv={dv:.3e}'
    assert dx_fm < 5e-4, f'VBD FP32 fast_math parity x failed: dx_fm={dx_fm:.3e}'
    assert sol_fm._mod is not sol_fused._mod


def test_vbd_fused_megakernel_speedup_benchmark() -> None:
    """Fused VBD mega-kernel achieves >= 2.0x speedup over unfused multi-kernel VBD (batch=64, 50 steps)."""
    verts, tets = make_tet_box(3, 3, 3, size=(0.10, 0.10, 0.10), center=(0.0, 0.0, 0.06))
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)], gravity_m_s2=(0.0, 0.0, -9.81))

    kw = dict(
        batch=64, dt=0.005, substeps=1,
        youngs_modulus=5.0e5, poisson_ratio=0.40, density=1200.0,
        rayleigh_alpha=1.0, kelvin_beta=0.002,
        sdf_k=8.0e4, sdf_c=40.0, sdf_mu=0.6,
        integrator='vbd', vbd_iters=10, vbd_chebyshev_rho=0.85,
        dtype=torch.float32,
    )
    sol_unfused = SoftTetGpuSolver(verts, tets, world=world, use_fused_megakernel=False, **kw)
    sol_fused = SoftTetGpuSolver(verts, tets, world=world, use_fused_megakernel=True, **kw)
    sol_graph = SoftTetGpuSolver(verts, tets, world=world, use_fused_megakernel=True, use_cuda_graph=True, **kw)

    for s in (sol_unfused, sol_fused, sol_graph):
        for _ in range(5):
            s.step()
        s.reset()

    n_steps = 50
    t0 = _sync_time()
    for _ in range(n_steps):
        sol_unfused.step()
    t_unfused_ms = (_sync_time() - t0) * 1000.0

    t0 = _sync_time()
    for _ in range(n_steps):
        sol_fused.step()
    t_fused_ms = (_sync_time() - t0) * 1000.0

    t0 = _sync_time()
    for _ in range(n_steps):
        sol_graph.step()
    t_graph_ms = (_sync_time() - t0) * 1000.0

    speedup = t_unfused_ms / max(t_fused_ms, 1e-6)
    graph_speedup = t_unfused_ms / max(t_graph_ms, 1e-6)
    print(
        f'\n[VBD B=64 V={sol_fused.V} T={sol_fused.T} iters=10 steps={n_steps}] '
        f'unfused={t_unfused_ms:.2f}ms, fused={t_fused_ms:.2f}ms ({speedup:.2f}x), '
        f'fused+graph={t_graph_ms:.2f}ms ({graph_speedup:.2f}x)'
    )
    assert sol_fused.check_finite() and sol_graph.check_finite()
    assert speedup >= 2.0, f'Expected VBD fused mega-kernel speedup >= 2.0x, got {speedup:.2f}x'


def test_cosserat_fused_vs_unfused_parity_fp64_and_fp32() -> None:
    """Fused Cosserat mega-kernel matches unfused multi-kernel Cosserat to < 1e-11 (FP64) across cantilever+twist+SDF."""
    N = 21
    B = 4
    pos64, quats64, rlen64 = make_straight_rod(N, 0.5, axis=(1.0, 0.0, 0.0), origin=(0.0, 0.0, 0.03), dtype=torch.float64)
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)], gravity_m_s2=(0.0, 0.0, -9.81))

    kw64 = dict(
        batch=B, dt=0.0025, substeps=4, xpbd_iters=12, xpbd_omega=1.0,
        radius=0.015, density=1100.0, youngs_modulus=5.0e6, poisson_ratio=0.35,
        rayleigh_alpha=2.0, angular_damping=2.5, strain_damping=0.01, bend_damping=0.01,
        sdf_mu=0.65, dtype=torch.float64,
    )
    s_fused = CosseratRodGpuSolver(pos64, quats64, rlen64, world=world, use_fused_megakernel=True, **kw64)
    s_ref = CosseratRodGpuSolver(pos64, quats64, rlen64, world=world, use_fused_megakernel=False, **kw64)

    # Half batch pinned cantilever + twist; half batch free drop onto SDF ground with friction
    node_mask = torch.zeros((B, N), dtype=torch.bool)
    node_mask[:2, 0] = True
    elem_mask = torch.zeros((B, N - 1), dtype=torch.bool)
    elem_mask[:2, 0] = True
    s_fused.set_pins(node_mask, elem_mask=elem_mask)
    s_ref.set_pins(node_mask, elem_mask=elem_mask)

    v_init = torch.zeros((B, N, 3), device='cuda', dtype=torch.float64)
    v_init[2:, :, 0] = 0.5
    v_init[2:, :, 2] = -0.6
    s_fused.v.copy_(v_init)
    s_ref.v.copy_(v_init)

    ext_f = torch.zeros((B, N, 3), device='cuda', dtype=torch.float64)
    ext_f[:2, -1, 2] = -1.2
    ext_f[:2, -1, 1] = 0.8
    ext_tau = torch.zeros((B, N - 1, 3), device='cuda', dtype=torch.float64)
    ext_tau[:2, -1, 0] = 0.35

    for _ in range(25):
        s_fused.step(ext_forces=ext_f, ext_torques=ext_tau)
        s_ref.step(ext_forces=ext_f, ext_torques=ext_tau)

    assert s_fused.check_finite() and s_ref.check_finite()
    dx = float((s_fused.x - s_ref.x).abs().max().item())
    dv = float((s_fused.v - s_ref.v).abs().max().item())
    du = float((s_fused.u - s_ref.u).abs().max().item())
    dw = float((s_fused.w - s_ref.w).abs().max().item())
    assert dx < 1e-11, f'Cosserat FP64 parity x failed: dx={dx:.3e}'
    assert dv < 1e-11, f'Cosserat FP64 parity v failed: dv={dv:.3e}'
    assert du < 1e-11, f'Cosserat FP64 parity u failed: du={du:.3e}'
    assert dw < 1e-11, f'Cosserat FP64 parity w failed: dw={dw:.3e}'

    # FP32 parity + fast_math=True module check
    pos32, quats32, rlen32 = make_straight_rod(N, 0.5, axis=(1.0, 0.0, 0.0), origin=(0.0, 0.0, 0.03), dtype=torch.float32)
    kw32 = {**kw64, 'dtype': torch.float32}
    s32_f = CosseratRodGpuSolver(pos32, quats32, rlen32, world=world, use_fused_megakernel=True, fast_math=False, **kw32)
    s32_r = CosseratRodGpuSolver(pos32, quats32, rlen32, world=world, use_fused_megakernel=False, fast_math=False, **kw32)
    s32_fm = CosseratRodGpuSolver(pos32, quats32, rlen32, world=world, use_fused_megakernel=True, fast_math=True, **kw32)
    s32_f.set_pins(node_mask, elem_mask=elem_mask)
    s32_r.set_pins(node_mask, elem_mask=elem_mask)
    s32_fm.set_pins(node_mask, elem_mask=elem_mask)
    ef32 = ext_f.to(torch.float32)
    et32 = ext_tau.to(torch.float32)
    for _ in range(15):
        s32_f.step(ext_forces=ef32, ext_torques=et32)
        s32_r.step(ext_forces=ef32, ext_torques=et32)
        s32_fm.step(ext_forces=ef32, ext_torques=et32)
    assert s32_f.check_finite() and s32_r.check_finite() and s32_fm.check_finite()
    assert float((s32_f.x - s32_r.x).abs().max().item()) < 1e-5
    assert float((s32_fm.x - s32_r.x).abs().max().item()) < 5e-4
    assert s32_fm._mod is not s32_f._mod


def test_cosserat_fused_megakernel_speedup_benchmark() -> None:
    """Fused Cosserat mega-kernel achieves >= 2.0x speedup over unfused kernels (B=64, substeps=4, iters=12, 50 steps)."""
    N = 21
    B = 64
    pos, quats, rlen = make_straight_rod(N, 0.5, axis=(1.0, 0.0, 0.0), origin=(0.0, 0.0, 0.08), dtype=torch.float32)
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)], gravity_m_s2=(0.0, 0.0, -9.81))

    kw = dict(
        batch=B, dt=0.002, substeps=4, xpbd_iters=12, xpbd_omega=1.0,
        radius=0.012, density=1100.0, youngs_modulus=5.0e6, poisson_ratio=0.35,
        rayleigh_alpha=2.0, angular_damping=2.0, sdf_mu=0.6,
        dtype=torch.float32,
    )
    sol_unfused = CosseratRodGpuSolver(pos, quats, rlen, world=world, use_fused_megakernel=False, **kw)
    sol_fused = CosseratRodGpuSolver(pos, quats, rlen, world=world, use_fused_megakernel=True, **kw)
    sol_graph = CosseratRodGpuSolver(pos, quats, rlen, world=world, use_fused_megakernel=True, use_cuda_graph=True, **kw)

    node_mask = torch.zeros((N,), dtype=torch.bool)
    node_mask[0] = True
    elem_mask = torch.zeros((N - 1,), dtype=torch.bool)
    elem_mask[0] = True
    for s in (sol_unfused, sol_fused, sol_graph):
        s.set_pins(node_mask, elem_mask=elem_mask)
        for _ in range(5):
            s.step()
        s.reset()

    n_steps = 50
    t0 = _sync_time()
    for _ in range(n_steps):
        sol_unfused.step()
    t_unfused_ms = (_sync_time() - t0) * 1000.0

    t0 = _sync_time()
    for _ in range(n_steps):
        sol_fused.step()
    t_fused_ms = (_sync_time() - t0) * 1000.0

    t0 = _sync_time()
    for _ in range(n_steps):
        sol_graph.step()
    t_graph_ms = (_sync_time() - t0) * 1000.0

    speedup = t_unfused_ms / max(t_fused_ms, 1e-6)
    graph_speedup = t_unfused_ms / max(t_graph_ms, 1e-6)
    print(
        f'\n[Cosserat B=64 N={N} sub=4 iters=12 steps={n_steps}] '
        f'unfused={t_unfused_ms:.2f}ms, fused={t_fused_ms:.2f}ms ({speedup:.2f}x), '
        f'fused+graph={t_graph_ms:.2f}ms ({graph_speedup:.2f}x)'
    )
    assert sol_fused.check_finite() and sol_graph.check_finite()
    assert speedup >= 2.0, f'Expected Cosserat fused mega-kernel speedup >= 2.0x, got {speedup:.2f}x'


def test_cuda_graph_replay_parity_across_reset() -> None:
    """use_cuda_graph=True matches eager step-for-step to < 1e-12 in FP64 across reset() and set_pins()."""
    # 1. SoftTetGpuSolver (VBD)
    verts, tets = make_tet_box(3, 3, 3, size=(0.08, 0.08, 0.08), center=(0.0, 0.0, 0.06))
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)], gravity_m_s2=(0.0, 0.0, -9.81))
    vbd_kw = dict(
        batch=4, dt=0.004, substeps=2,
        youngs_modulus=4.0e5, poisson_ratio=0.38, density=1100.0,
        rayleigh_alpha=1.2, kelvin_beta=0.002,
        sdf_k=5.0e4, sdf_c=30.0, sdf_mu=0.55,
        integrator='vbd', vbd_iters=8, vbd_chebyshev_rho=0.85,
        dtype=torch.float64,
    )
    tet_eager = SoftTetGpuSolver(verts, tets, world=world, use_cuda_graph=False, **vbd_kw)
    tet_graph = SoftTetGpuSolver(verts, tets, world=world, use_cuda_graph=True, **vbd_kw)

    pins = torch.zeros((tet_eager.V,), dtype=torch.bool)
    pins[0] = True
    tet_eager.set_pins(pins)
    tet_graph.set_pins(pins)

    # First step triggers warmup + capture + replay; subsequent steps replay directly
    for step_idx in range(15):
        tet_eager.step()
        tet_graph.step()
        if step_idx == 0:
            assert float((tet_graph.x - tet_eager.x).abs().max().item()) < 1e-12
            assert float((tet_graph.v - tet_eager.v).abs().max().item()) < 1e-12
    assert float((tet_graph.x - tet_eager.x).abs().max().item()) < 1e-12
    assert float((tet_graph.v - tet_eager.v).abs().max().item()) < 1e-12
    assert len(tet_graph._cuda_graphs) == 1

    # Reset must preserve captured graph and keep < 1e-12 parity
    tet_eager.reset()
    tet_graph.reset()
    for _ in range(15):
        tet_eager.step()
        tet_graph.step()
    assert len(tet_graph._cuda_graphs) == 1
    assert float((tet_graph.x - tet_eager.x).abs().max().item()) < 1e-12
    assert float((tet_graph.v - tet_eager.v).abs().max().item()) < 1e-12

    # set_pins must invalidate old graph and re-capture cleanly
    pins2 = torch.zeros((tet_eager.V,), dtype=torch.bool)
    pins2[-1] = True
    tet_eager.reset()
    tet_graph.reset()
    tet_eager.set_pins(pins2)
    tet_graph.set_pins(pins2)
    assert len(tet_graph._cuda_graphs) == 0
    for _ in range(10):
        tet_eager.step()
        tet_graph.step()
    assert len(tet_graph._cuda_graphs) == 1
    assert float((tet_graph.x - tet_eager.x).abs().max().item()) < 1e-12
    assert float((tet_graph.v - tet_eager.v).abs().max().item()) < 1e-12

    # 2. CosseratRodGpuSolver
    N = 21
    pos, quats, rlen = make_straight_rod(N, 0.5, axis=(1.0, 0.0, 0.0), origin=(0.0, 0.0, 0.04), dtype=torch.float64)
    rod_kw = dict(
        batch=4, dt=0.0025, substeps=4, xpbd_iters=12,
        radius=0.012, density=1100.0, youngs_modulus=4.0e6, poisson_ratio=0.35,
        rayleigh_alpha=1.5, angular_damping=2.0, sdf_mu=0.6,
        dtype=torch.float64,
    )
    rod_eager = CosseratRodGpuSolver(pos, quats, rlen, world=world, use_cuda_graph=False, **rod_kw)
    rod_graph = CosseratRodGpuSolver(pos, quats, rlen, world=world, use_cuda_graph=True, **rod_kw)

    n_mask = torch.zeros((N,), dtype=torch.bool)
    n_mask[0] = True
    e_mask = torch.zeros((N - 1,), dtype=torch.bool)
    e_mask[0] = True
    rod_eager.set_pins(n_mask, elem_mask=e_mask)
    rod_graph.set_pins(n_mask, elem_mask=e_mask)

    for step_idx in range(15):
        rod_eager.step()
        rod_graph.step()
        if step_idx == 0:
            assert float((rod_graph.x - rod_eager.x).abs().max().item()) < 1e-12
            assert float((rod_graph.u - rod_eager.u).abs().max().item()) < 1e-12
    assert len(rod_graph._cuda_graphs) == 1
    assert float((rod_graph.x - rod_eager.x).abs().max().item()) < 1e-12
    assert float((rod_graph.v - rod_eager.v).abs().max().item()) < 1e-12
    assert float((rod_graph.u - rod_eager.u).abs().max().item()) < 1e-12
    assert float((rod_graph.w - rod_eager.w).abs().max().item()) < 1e-12

    rod_eager.reset()
    rod_graph.reset()
    for _ in range(15):
        rod_eager.step()
        rod_graph.step()
    assert len(rod_graph._cuda_graphs) == 1
    assert float((rod_graph.x - rod_eager.x).abs().max().item()) < 1e-12
    assert float((rod_graph.v - rod_eager.v).abs().max().item()) < 1e-12
    assert float((rod_graph.u - rod_eager.u).abs().max().item()) < 1e-12
    assert float((rod_graph.w - rod_eager.w).abs().max().item()) < 1e-12

    # Also verify ext_forces path with CUDA graph replay
    ef = torch.zeros((4, N, 3), device='cuda', dtype=torch.float64)
    ef[:, -1, 1] = 1.5
    rod_eager.step(ext_forces=ef)
    rod_graph.step(ext_forces=ef)
    ef[:, -1, 1] = -0.8
    rod_eager.step(ext_forces=ef)
    rod_graph.step(ext_forces=ef)
    assert float((rod_graph.x - rod_eager.x).abs().max().item()) < 1e-12
    assert float((rod_graph.w - rod_eager.w).abs().max().item()) < 1e-12
