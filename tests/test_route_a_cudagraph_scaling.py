"""Phase A3 Verification Suite: Full Zero-Alloc CUDAGraph Capture, Selective Reset, & RTX 5060 Scaling."""
from __future__ import annotations

import math
import time

import pytest
import torch

from flexgraph.continuum.soft_fem_gpu import SoftTetGpuSolver, make_tet_box
from flexgraph.engine import WorldBuilder, is_unified_engine_available
from flexgraph.engine.rigid_soft_coupled import BondedAttachmentSpec, RigidSoftUnifiedWorld
from flexgraph.graph import ActuatorMeta, JointEdgeSpec, RigidBodySpec, RigidFlexGraph
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_unified_engine_available()),
    reason='CUDA GPU + Unified NVRTC engine required for Phase A3 CUDAGraph scaling tests',
)


def _make_coupled_arm(
    *,
    batch: int,
    nx: int = 3,
    ny: int = 2,
    nz: int = 2,
    use_cuda_graph: bool = False,
    strong_coupling: bool = True,
) -> tuple[RigidSoftUnifiedWorld, SoftTetGpuSolver, int]:
    sdf = ComposableSDFWorld(primitives=[HeightFieldSDF()], gravity_m_s2=(0.0, 0.0, -9.81))
    graph = RigidFlexGraph(
        name='cg_arm',
        bodies=[
            RigidBodySpec(
                name='base', mass_kg=5.0, inertia_diag=(0.05, 0.05, 0.05),
                rest_pose_7d=(0.0, 0.0, 0.40, 0.0, 0.0, 0.0, 1.0), fixed=True, collision_radius_m=0.0,
            ),
            RigidBodySpec(
                name='arm', mass_kg=0.25, inertia_diag=(2e-3, 2e-3, 1e-3),
                rest_pose_7d=(0.0, 0.0, 0.40, 0.0, 0.0, 0.0, 1.0), fixed=False, collision_radius_m=0.0,
            ),
        ],
        beams=[],
        joints=[
            JointEdgeSpec(
                name='arm_j', body_a=0, body_b=1, joint_type='revolute',
                anchor_a=(0.0, 0.0, 0.0), anchor_b=(0.0, 0.0, 0.0), axis_local=(0.0, 1.0, 0.0),
                actuator_idx=0, kp=18.0, kd=0.6, tau_max=12.0, omega_max=15.0, limits=(-1.5, 1.5),
            )
        ],
        actuators=[
            ActuatorMeta(
                name='arm_j', act_type='joint', segment_norm=0.0, side=0.0,
                min_cmd=-1.5, max_cmd=1.5, body_id=1,
            )
        ],
        gravity=(0.0, 0.0, -9.81),
    )
    world = (
        WorldBuilder()
        .add_robot(graph)
        .set_sdf_world(sdf)
        .build(batch=batch, dt=0.002, pgs_iters=10, device='cuda', dtype=torch.float32)
    )
    verts, tets = make_tet_box(nx, ny, nz, size=(0.12, 0.04, 0.04), center=(0.06, 0.0, 0.40))
    soft = SoftTetGpuSolver(
        verts, tets, sdf, batch=batch, dt=0.002, substeps=4,
        youngs_modulus=5.0e4, poisson_ratio=0.38, density=1100.0,
        rayleigh_alpha=1.0, kelvin_beta=0.002,
        integrator='xpbd', xpbd_iters=6, xpbd_omega=0.5,
        device='cuda', dtype=torch.float32,
    )
    coupled = RigidSoftUnifiedWorld(
        world,
        coupling_substeps=1,
        strong_coupling=strong_coupling,
        coupling_iters=3 if strong_coupling else 1,
        use_cuda_graph=use_cuda_graph,
    )
    root_ids = torch.nonzero(verts[:, 0] <= 1e-4, as_tuple=False).reshape(-1)
    s_idx = coupled.attach_soft_body(
        soft, BondedAttachmentSpec(vertex_ids=root_ids, body='arm', compliance=0.0)
    )
    return coupled, soft, s_idx


def test_cudagraph_bit_parity_with_eager() -> None:
    """Captured CUDAGraph rollout matches Eager execution cleanly with speed gain."""
    B = 8
    c_eager, s_eager, _ = _make_coupled_arm(batch=B, use_cuda_graph=False)
    c_graph, s_graph, _ = _make_coupled_arm(batch=B, use_cuda_graph=True)

    tgt = torch.zeros((B, 1), device='cuda', dtype=torch.float32)
    # Warmup graph capture on step 0 vs separate timing after capture
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for step in range(40):
        tgt[:, 0] = 0.45 * math.sin(2.0 * math.pi * 2.5 * (step + 1) * 0.002)
        c_eager.step(targets=tgt, steps=1)
    torch.cuda.synchronize()
    t_eager = time.perf_counter() - t0

    # First call triggers capture cleanly
    for step in range(40):
        tgt[:, 0] = 0.45 * math.sin(2.0 * math.pi * 2.5 * (step + 1) * 0.002)
        c_graph.step(targets=tgt, steps=1)
    torch.cuda.synchronize()

    # Measure steady-state replay speed on next 40 steps
    t1 = time.perf_counter()
    for step in range(40):
        tgt[:, 0] = 0.45 * math.sin(2.0 * math.pi * 2.5 * (step + 41) * 0.002)
        c_graph.step(targets=tgt, steps=1)
    torch.cuda.synchronize()
    t_replay = time.perf_counter() - t1

    # Compare 40-step parity (re-reset c_eager to replay steps 40..80 too for exact comparison)
    for step in range(40):
        tgt[:, 0] = 0.45 * math.sin(2.0 * math.pi * 2.5 * (step + 41) * 0.002)
        c_eager.step(targets=tgt, steps=1)

    assert c_graph.check_finite() and c_eager.check_finite()
    dx_max = float((s_graph.x - s_eager.x).abs().max().item())
    dq_max = float((c_graph.world.joint_pos - c_eager.world.joint_pos).abs().max().item())
    speedup = t_eager / max(t_replay, 1e-9)
    print(f'[A3 CUDAGraph Parity] dx_max={dx_max:.3e}, dq_max={dq_max:.3e}, eager={t_eager*1e3:.1f}ms, replay={t_replay*1e3:.1f}ms, speedup={speedup:.2f}x')
    assert dx_max < 1e-5
    assert dq_max < 1e-5
    assert speedup > 1.2


def test_cudagraph_selective_reset_envs() -> None:
    """Selective reset_envs works in-place without invalidating captured CUDAGraph buffer addresses."""
    B = 4
    c_graph, s_graph, _ = _make_coupled_arm(batch=B, use_cuda_graph=True)
    tgt = torch.full((B, 1), 0.35, device='cuda', dtype=torch.float32)

    # First 20 steps -> save env0 reference state
    for _ in range(20):
        c_graph.step(targets=tgt, steps=1)
    x_ref_20 = s_graph.x[0].clone()
    q_ref_20 = c_graph.world.joint_pos[0].clone()

    # Step 15 more steps (to 35), then reset envs [0, 2] ONLY
    for _ in range(15):
        c_graph.step(targets=tgt, steps=1)
    x_unreset_35 = s_graph.x[1].clone()
    c_graph.reset_envs([True, False, True, False])

    # Run 20 more steps with the SAME captured CUDAGraph
    for _ in range(20):
        c_graph.step(targets=tgt, steps=1)
    assert c_graph.check_finite()

    err0 = float((s_graph.x[0] - x_ref_20).abs().max().item())
    err2 = float((s_graph.x[2] - x_ref_20).abs().max().item())
    qerr0 = float((c_graph.world.joint_pos[0] - q_ref_20).abs().max().item())
    diff_unreset = float((s_graph.x[1] - x_unreset_35).abs().max().item())
    print(f'[A3 Selective Reset] reset_err0={err0:.3e}, reset_err2={err2:.3e}, qerr0={qerr0:.3e}, unreset_delta={diff_unreset:.3e}')
    assert err0 < 1e-6 and err2 < 1e-6 and qerr0 < 1e-6
    assert diff_unreset > 1e-4


@pytest.mark.parametrize(
    'batch,dims',
    [
        (64, (4, 3, 2)),     # T = 120 tets
        (256, (4, 3, 2)),    # T = 120 tets
        (1024, (4, 3, 2)),   # T = 120 tets
        (64, (8, 6, 8)),     # T = 1920 tets
        (256, (8, 6, 8)),    # T = 1920 tets
    ],
)
def test_large_scale_throughput_and_vram_rtx5060(batch: int, dims: tuple[int, int, int]) -> None:
    """Measure RTX 5060 CUDAGraph coupled throughput (env-steps/sec) & peak VRAM up to B=1024 / T=1920."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    coupled, soft, _ = _make_coupled_arm(
        batch=batch, nx=dims[0], ny=dims[1], nz=dims[2],
        use_cuda_graph=True, strong_coupling=True,
    )
    assert soft.T == 5 * dims[0] * dims[1] * dims[2]
    tgt = torch.full((batch, 1), 0.30, device='cuda', dtype=torch.float32)

    # Warmup capture
    coupled.step(targets=tgt, steps=1)
    coupled.step(targets=tgt, steps=1)
    torch.cuda.synchronize()

    n_steps = 40 if soft.T <= 120 else 15
    t0 = time.perf_counter()
    for _ in range(n_steps):
        coupled.step(targets=tgt, steps=1)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    env_steps_per_s = (batch * n_steps) / max(elapsed, 1e-9)
    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    print(f'[A3 Scaling B={batch:4d} T={soft.T:4d}] env_steps/s={env_steps_per_s:,.1f}, peak_vram={peak_mb:.1f}MB')
    assert coupled.check_finite()
    assert peak_mb < 7500.0
    del coupled, soft, tgt
    torch.cuda.empty_cache()
