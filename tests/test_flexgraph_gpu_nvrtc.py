"""Verification & live RTX 5060 benchmark suite for the universal FlexGraph NVRTC GPU solver."""
from __future__ import annotations

import math
import time

import pytest
import torch

from flexgraph import (
    BoxObstacleSDF,
    CapsuleSDF,
    ComposableSDFWorld,
    CylinderSDF,
    DifferenceSDF,
    DomainRandSpec,
    FlexGraphEnv,
    FlexGraphGpuSolver,
    FlexGraphSolver,
    GraphSchurSolver,
    HeightFieldSDF,
    IntersectionSDF,
    JointEdgeSpec,
    RigidBodySpec,
    RigidFlexGraph,
    RomGroupSpec,
    SmoothUnionSDF,
    SphereSDF,
    SplineTubeSDF,
    VoxelGridSDF,
    create_solver,
    is_gpu_nvrtc_available,
)
from flexgraph.trainer import build_archetype

pytestmark = pytest.mark.skipif(
    not is_gpu_nvrtc_available(),
    reason='CUDA GPU + NVRTC driver runtime required for FlexGraphGpuSolver tests',
)

FIVE_CORE_ARCHETYPES: tuple[tuple[str, str], ...] = (
    ('serpworm_N3', 'SerpWorm'),
    ('bristle_worm', 'Snake'),
    ('tendon_endoscope', 'ContinuumArm'),
    ('tendon_soft_gripper', 'TendonFinger'),
    ('flexspine_crawler', 'SoftWalker'),
)

EXTENDED_ARCHETYPES: tuple[str, ...] = (
    'serpworm_N5',
    'tensegrity_6bar',
    'soft_octopus_arm',
    'rigid_flex_grid',
    'quadruped_flex_spine',
)


def _deterministic_targets(graph, batch: int, *, amp_frac: float = 0.35) -> torch.Tensor:
    n_act = len(graph.actuators)
    tgt = torch.zeros((batch, n_act), dtype=torch.float64)
    for j, act in enumerate(graph.actuators):
        mid = 0.5 * (act.min_cmd + act.max_cmd)
        amp = amp_frac * (act.max_cmd - act.min_cmd)
        for b in range(batch):
            phase = 0.8 * j + 0.4 + 1.3 * b
            tgt[b, j] = mid + amp * (math.sin(phase) if b % 2 == 0 else math.cos(phase))
    return tgt


def test_public_exports_and_factory_routing() -> None:
    assert FlexGraphSolver is GraphSchurSolver
    g, w = build_archetype('flexspine_crawler', elements_per_beam=4)
    s = create_solver(g, world=w, backend='gpu_nvrtc', batch=2, dt=0.001, device='cuda', dtype=torch.float64)
    assert isinstance(s, FlexGraphGpuSolver)
    assert s.active_backend == 'gpu_nvrtc'
    assert s.device.type == 'cuda'
    assert len(s.topology_hash) == 14
    s.close()


@pytest.mark.parametrize('arch_name,label', FIVE_CORE_ARCHETYPES)
def test_five_core_archetypes_fp64_parity(arch_name: str, label: str) -> None:
    """Exact FP64 parity vs GraphSchurSolver across all 5 core archetypes with active contact."""
    g, w = build_archetype(arch_name, elements_per_beam=4)
    s_cpu = GraphSchurSolver(g, world=w, batch=2, dt=0.001, device='cpu', dtype=torch.float64)
    s_gpu = FlexGraphGpuSolver(g, world=w, batch=2, dt=0.001, device='cuda', dtype=torch.float64)

    tgt = _deterministic_targets(g, batch=2, amp_frac=0.35)
    s_cpu.step(tgt, steps=40)
    s_gpu.step(tgt.cuda(), steps=40)
    torch.cuda.synchronize()

    pos_err = float((s_gpu.x.cpu() - s_cpu.x).abs().max().item())
    vel_err = float((s_gpu.v.cpu() - s_cpu.v).abs().max().item())
    act_err = float((s_gpu.act_state.cpu() - s_cpu.act_state).abs().max().item()) if g.actuators else 0.0
    fn_err = float((s_gpu.last_site_normal.cpu() - s_cpu.last_site_normal).abs().max().item()) if s_gpu.n_sites else 0.0
    fn_max = float(s_gpu.last_site_normal.max().item()) if s_gpu.n_sites else 0.0

    print(
        f'\n[parity 40-step] {label:12s} ({arch_name:19s}): '
        f'pos={pos_err:.3e} vel={vel_err:.3e} act={act_err:.3e} fn_max={fn_max:.2f}N fn_err={fn_err:.3e}'
    )

    assert not bool(s_gpu.failed.item()) and not bool(s_cpu.failed.item())
    assert torch.isfinite(s_gpu.x).all() and torch.isfinite(s_gpu.v).all()
    assert pos_err < 1e-9, f'{arch_name} pos_err={pos_err:.3e}'
    assert vel_err < 1e-6, f'{arch_name} vel_err={vel_err:.3e}'
    assert act_err < 1e-9, f'{arch_name} act_err={act_err:.3e}'
    assert fn_err < 1e-7, f'{arch_name} fn_err={fn_err:.3e}'
    if arch_name in ('serpworm_N3', 'bristle_worm', 'tendon_endoscope', 'flexspine_crawler'):
        assert fn_max > 0.5, f'Expected active SDF contact on {arch_name}, got fn_max={fn_max}'


@pytest.mark.parametrize('arch_name', EXTENDED_ARCHETYPES)
def test_extended_archetypes_fp64_parity(arch_name: str) -> None:
    """Exact FP64 parity across extended FlexGraph topologies (cantilevers, grids, tensegrity, quadruped)."""
    g, w = build_archetype(arch_name, elements_per_beam=4)
    s_cpu = GraphSchurSolver(g, world=w, batch=2, dt=0.001, device='cpu', dtype=torch.float64)
    s_gpu = FlexGraphGpuSolver(g, world=w, batch=2, dt=0.001, device='cuda', dtype=torch.float64)

    tgt = _deterministic_targets(g, batch=2, amp_frac=0.25)
    s_cpu.step(tgt, steps=15)
    s_gpu.step(tgt.cuda(), steps=15)
    torch.cuda.synchronize()

    pos_err = float((s_gpu.x.cpu() - s_cpu.x).abs().max().item())
    vel_err = float((s_gpu.v.cpu() - s_cpu.v).abs().max().item())
    assert not bool(s_gpu.failed.item()) and not bool(s_cpu.failed.item())
    assert pos_err < 1e-9, f'{arch_name} pos_err={pos_err:.3e}'
    assert vel_err < 1e-6, f'{arch_name} vel_err={vel_err:.3e}'


def test_advanced_physics_timoshenko_rom_kelvin_self_contact_joints_sdf_and_fp32() -> None:
    """Verify Timoshenko beams, CondensedBundleRom, Kelvin/explicit contact, active self-contact,
    spherical/weld joints, CSG+VoxelGrid SDFs, and FP32 execution."""
    # 1. Timoshenko beam formulation parity (shares cached topology cubin with tendon_endoscope!)
    g_timo, w_timo = build_archetype('tendon_endoscope', elements_per_beam=4)
    for b in g_timo.beams:
        b.formulation = 'corotational_timoshenko'
    s_cpu = GraphSchurSolver(g_timo, world=w_timo, batch=2, dt=0.001, device='cpu', dtype=torch.float64)
    s_gpu = FlexGraphGpuSolver(g_timo, world=w_timo, batch=2, dt=0.001, device='cuda', dtype=torch.float64)
    tgt = _deterministic_targets(g_timo, batch=2, amp_frac=0.30)
    s_cpu.step(tgt, steps=15)
    s_gpu.step(tgt.cuda(), steps=15)
    torch.cuda.synchronize()
    assert float((s_gpu.x.cpu() - s_cpu.x).abs().max().item()) < 1e-11

    # 2. CondensedBundleRom static-condensation bundle parity
    g_rom, w_rom = build_archetype('serpworm_N3', elements_per_beam=4)
    seg0 = tuple(i for i, b in enumerate(g_rom.beams) if b.body_a == 0 and b.body_b == 1)
    g_rom.rom_groups.append(RomGroupSpec(name='seg0_rom', body_a=0, body_b=1, beam_indices=seg0, order='poly3_nl'))
    s_cpu = GraphSchurSolver(g_rom, world=w_rom, batch=2, dt=0.001, device='cpu', dtype=torch.float64)
    s_gpu = FlexGraphGpuSolver(g_rom, world=w_rom, batch=2, dt=0.001, device='cuda', dtype=torch.float64)
    tgt = _deterministic_targets(g_rom, batch=2, amp_frac=0.25)
    s_cpu.step(tgt, steps=15)
    s_gpu.step(tgt.cuda(), steps=15)
    torch.cuda.synchronize()
    assert float((s_gpu.x.cpu() - s_cpu.x).abs().max().item()) < 1e-9

    # 3. Kelvin normal + explicit contact mode over 40 steps (with active ground contact)
    g_k, w_k = build_archetype('serpworm_N3', elements_per_beam=4)
    s_cpu = GraphSchurSolver(
        g_k, world=w_k, batch=2, dt=0.001, device='cpu', dtype=torch.float64,
        use_kelvin_normal=True, implicit_contact=False,
    )
    s_gpu = FlexGraphGpuSolver(
        g_k, world=w_k, batch=2, dt=0.001, device='cuda', dtype=torch.float64,
        use_kelvin_normal=True, implicit_contact=False,
    )
    tgt = _deterministic_targets(g_k, batch=2, amp_frac=0.25)
    s_cpu.step(tgt, steps=40)
    s_gpu.step(tgt.cuda(), steps=40)
    torch.cuda.synchronize()
    assert float(s_gpu.last_site_normal.max().item()) > 0.5
    assert float((s_gpu.x.cpu() - s_cpu.x).abs().max().item()) < 1e-9

    # 4. Active Py-DiSMech C2 self-contact (enlarged ribbon radii trigger real barrier energy)
    g_sc, w_sc = build_archetype('serpworm_N3', elements_per_beam=4)
    for b in g_sc.beams:
        b.contact_node_radius_m = 0.045
    s_cpu = GraphSchurSolver(
        g_sc, world=w_sc, batch=2, dt=0.001, device='cpu', dtype=torch.float64, enable_self_contact=True
    )
    s_gpu = FlexGraphGpuSolver(
        g_sc, world=w_sc, batch=2, dt=0.001, device='cuda', dtype=torch.float64, enable_self_contact=True
    )
    s_cpu.step(steps=8)
    s_gpu.step(steps=8)
    torch.cuda.synchronize()
    sc_gpu = s_gpu.last_self_contact_energy.cpu()
    sc_cpu = s_cpu.last_self_contact_energy
    assert float(sc_gpu.max().item()) > 1e-3, f'Expected active self-contact energy, got {sc_gpu}'
    assert float((sc_gpu - sc_cpu).abs().max().item()) < 1e-9
    assert float((s_gpu.x.cpu() - s_cpu.x).abs().max().item()) < 1e-9

    # 5. Implicit spherical + weld joints parity
    g_sw, w_sw = build_archetype('tensegrity_6bar')
    g_sw.joints.append(
        JointEdgeSpec(
            name='sph0', body_a=0, body_b=1, joint_type='spherical',
            anchor_a=(0.02, 0.0, 0.0), anchor_b=(-0.02, 0.0, 0.0),
            k_pos=2000.0, c_pos=10.0, c_align=0.2, implicit_coupling=True,
        )
    )
    g_sw.joints.append(
        JointEdgeSpec(
            name='weld0', body_a=2, body_b=3, joint_type='weld',
            anchor_a=(0.01, 0.0, 0.0), anchor_b=(-0.01, 0.0, 0.0),
            k_pos=2000.0, c_pos=10.0, k_align=50.0, c_align=1.0, implicit_coupling=True,
        )
    )
    s_cpu = GraphSchurSolver(g_sw, world=w_sw, batch=2, dt=0.001, device='cpu', dtype=torch.float64)
    s_gpu = FlexGraphGpuSolver(g_sw, world=w_sw, batch=2, dt=0.001, device='cuda', dtype=torch.float64)
    s_cpu.step(steps=12)
    s_gpu.step(steps=12)
    torch.cuda.synchronize()
    assert float((s_gpu.x.cpu() - s_cpu.x).abs().max().item()) < 1e-11

    # 6. ComposableSDFWorld CSG + VoxelGrid + curved pipe active contact parity
    xs = torch.linspace(-0.5, 0.5, 8, dtype=torch.float64)
    ys = torch.linspace(-0.5, 0.5, 8, dtype=torch.float64)
    zs = torch.linspace(-0.2, 0.3, 8, dtype=torch.float64)
    _, _, Z = torch.meshgrid(xs, ys, zs, indexing='ij')
    complex_world = ComposableSDFWorld(
        primitives=[
            SmoothUnionSDF(
                HeightFieldSDF(slope_x=0.02, wave_amp_m=0.002, wave_kx=4.0, wave_ky=3.0),
                BoxObstacleSDF((0.0, 0.0, -0.02), (0.35, 0.35, 0.02)),
                smoothness_k=0.01,
            ),
            DifferenceSDF(
                SphereSDF((0.8, 0.8, 0.1), 0.08),
                CylinderSDF((0.8, 0.8, 0.1), (0.0, 0.0, 1.0), 0.03, 0.1),
            ),
            IntersectionSDF(
                BoxObstacleSDF((0.6, -0.6, 0.02), (0.1, 0.1, 0.05)),
                CapsuleSDF((0.55, -0.6, 0.02), (0.65, -0.6, 0.02), 0.04),
            ),
            VoxelGridSDF(Z - (-0.005), (-0.5, -0.5, -0.2), (0.5, 0.5, 0.3)),
        ]
    )
    g_c, _ = build_archetype('flexspine_crawler', elements_per_beam=3)
    s_cpu = GraphSchurSolver(g_c, world=complex_world, batch=2, dt=0.001, device='cpu', dtype=torch.float64)
    s_gpu = FlexGraphGpuSolver(g_c, world=complex_world, batch=2, dt=0.001, device='cuda', dtype=torch.float64)
    s_cpu.step(steps=25)
    s_gpu.step(steps=25)
    torch.cuda.synchronize()
    assert float(s_gpu.last_site_normal.max().item()) > 0.5
    assert float((s_gpu.x.cpu() - s_cpu.x).abs().max().item()) < 1e-10

    # 7. FP32 mode sanity + accuracy on soft walker
    g_32, w_32 = build_archetype('flexspine_crawler', elements_per_beam=4)
    s_ref = GraphSchurSolver(g_32, world=w_32, batch=4, dt=0.001, device='cpu', dtype=torch.float64)
    s_f32 = FlexGraphGpuSolver(g_32, world=w_32, batch=4, dt=0.001, device='cuda', dtype=torch.float32)
    tgt32 = _deterministic_targets(g_32, batch=4, amp_frac=0.30)
    s_ref.step(tgt32, steps=20)
    s_f32.step(tgt32.to(device='cuda', dtype=torch.float32), steps=20)
    torch.cuda.synchronize()
    assert not bool(s_f32.failed.item()) and torch.isfinite(s_f32.x).all()
    assert float((s_f32.x.cpu().double() - s_ref.x).abs().max().item()) < 2e-3


def test_flexgraph_env_gpu_nvrtc_dr_selective_reset_and_nan_isolation() -> None:
    """Verify seamless FlexGraphEnv(backend='gpu_nvrtc'), DR mutation parity, selective resets, and NaN isolation."""
    # 1. Exact DR mutation parity (mutating body_mass & _site_muf in-place on zero-copy SoA views)
    g, w = build_archetype('flexspine_crawler', elements_per_beam=4)
    s_cpu = GraphSchurSolver(g, world=w, batch=3, dt=0.001, device='cpu', dtype=torch.float64)
    s_gpu = FlexGraphGpuSolver(g, world=w, batch=3, dt=0.001, device='cuda', dtype=torch.float64)
    mass_scales = torch.tensor([0.85, 1.0, 1.22], dtype=torch.float64)[:, None, None, None]
    mu_scales = torch.tensor([0.7, 1.0, 1.35], dtype=torch.float64)[:, None]
    s_cpu.body_mass.mul_(mass_scales)
    s_gpu.body_mass.mul_(mass_scales.cuda())
    s_cpu._site_muf.mul_(mu_scales)
    s_gpu._site_muf.mul_(mu_scales.cuda())
    s_cpu._site_mur.mul_(mu_scales)
    s_gpu._site_mur.mul_(mu_scales.cuda())

    tgt = _deterministic_targets(g, batch=3, amp_frac=0.35)
    s_cpu.step(tgt, steps=25)
    s_gpu.step(tgt.cuda(), steps=25)
    torch.cuda.synchronize()
    assert float((s_gpu.x.cpu() - s_cpu.x).abs().max().item()) < 1e-10
    # Verify per-env DR produced distinct trajectories across envs 0, 1, 2
    assert float((s_gpu.x[0] - s_gpu.x[2]).abs().max().item()) > 1e-5

    # 2. Selective reset_envs & per-env failed_mask NaN isolation
    x0_before = s_gpu.x[0].clone()
    s_gpu.x[1, 0, 0] = float('nan')
    s_gpu.step(tgt.cuda(), steps=1)
    torch.cuda.synchronize()
    assert bool(s_gpu.failed.item())
    assert bool(s_gpu.failed_mask[1].item())
    assert not bool(s_gpu.failed_mask[0].item()) and not bool(s_gpu.failed_mask[2].item())
    assert torch.isfinite(s_gpu.x[0]).all() and torch.isfinite(s_gpu.x[2]).all()

    s_gpu.reset_envs(torch.tensor([False, True, False], device='cuda'))
    torch.cuda.synchronize()
    assert not bool(s_gpu.failed.item())
    assert not bool(s_gpu.failed_mask[1].item())
    assert float((s_gpu.x[1] - s_gpu.rest[1]).abs().max().item()) == 0.0
    assert float((s_gpu.x[0] - x0_before).abs().max().item()) > 0.0  # env 0 kept stepping, not reset

    # 2b. Finite non-SPD Cholesky failure freezes failed env cleanly without impulse corruption
    s_fail = FlexGraphGpuSolver(g, world=w, batch=2, dt=0.001, device='cuda', dtype=torch.float64)
    eye6 = torch.eye(6, device='cuda', dtype=torch.float64)
    s_fail.body_mass[1] = -1e4 * eye6[None]
    x1_init = s_fail.x[1].clone()
    v1_init = s_fail.v[1].clone()
    s_fail.step(steps=5)
    torch.cuda.synchronize()
    assert bool(s_fail.failed.item())
    assert not bool(s_fail.failed_mask[0].item()) and bool(s_fail.failed_mask[1].item())
    assert torch.isfinite(s_fail.x[0]).all() and torch.isfinite(s_fail.v[0]).all()
    assert float((s_fail.x[0] - s_fail.rest[0]).abs().max().item()) > 0.0
    assert float((s_fail.x[1] - x1_init).abs().max().item()) == 0.0
    assert float((s_fail.v[1] - v1_init).abs().max().item()) == 0.0
    # Calling step() again keeps already-failed env 1 frozen (early-exit guard) while env 0 advances
    x0_mid = s_fail.x[0].clone()
    s_fail.step(steps=2)
    torch.cuda.synchronize()
    assert float((s_fail.x[0] - x0_mid).abs().max().item()) > 0.0
    assert float((s_fail.x[1] - x1_init).abs().max().item()) == 0.0
    assert float((s_fail.v[1] - v1_init).abs().max().item()) == 0.0

    # 3. Seamless FlexGraphEnv(..., backend='gpu_nvrtc') rollout across multiple archetypes
    for arch in ('serpworm_N3', 'tendon_endoscope', 'flexspine_crawler'):
        ga, wa = build_archetype(arch, elements_per_beam=4)
        env = FlexGraphEnv(
            ga,
            world=wa,
            batch=4,
            dt=0.001,
            substeps_per_policy=5,
            backend='gpu_nvrtc',
            device='cuda',
            dtype=torch.float64,
            dr_spec=DomainRandSpec(enabled=True),
            auto_reset=True,
        )
        assert env.active_backend == 'gpu_nvrtc'
        obs = env.reset()
        assert obs[0].device.type == 'cuda' and obs[1].device.type == 'cuda'
        act = torch.full((4, env.N_act), 0.25, device='cuda', dtype=torch.float32)
        out = env.step_batch(act)
        tok, glob, mask = out.obs
        assert tok.device.type == 'cuda' and glob.device.type == 'cuda' and mask.device.type == 'cuda'
        assert torch.isfinite(out.reward).all() and torch.isfinite(out.priv).all()
        env.solver.close()


def test_rtx5060_batch_throughput_vs_pytorch_and_rust() -> None:
    """Brief (<10s) live RTX 5060 batch throughput benchmark (B=1024..8192) vs PyTorch FP64 and Rust CPU."""
    rows: list[str] = []
    for arch_name, label in FIVE_CORE_ARCHETYPES:
        g, w = build_archetype(arch_name, elements_per_beam=4)

        # PyTorch FP64 CPU baseline (B=32)
        sp_cpu = GraphSchurSolver(g, world=w, batch=32, dt=0.001, device='cpu', dtype=torch.float64)
        sp_cpu.step(steps=1)
        t0 = time.perf_counter()
        sp_cpu.step(steps=4)
        sps_py_cpu = (32 * 4) / max(time.perf_counter() - t0, 1e-9)

        # PyTorch FP64 CUDA baseline (B=1024)
        sp_cuda = GraphSchurSolver(g, world=w, batch=1024, dt=0.001, device='cuda', dtype=torch.float64)
        sp_cuda.step(steps=1)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        sp_cuda.step(steps=2)
        torch.cuda.synchronize()
        sps_py_cuda = (1024 * 2) / max(time.perf_counter() - t0, 1e-9)

        # Rust CPU baseline (B=64)
        sr = create_solver(g, world=w, backend='rust', batch=64, dt=0.001, device='cpu', dtype=torch.float64)
        sr.step(steps=1)
        t0 = time.perf_counter()
        sr.step(steps=8)
        sps_rust = (64 * 8) / max(time.perf_counter() - t0, 1e-9)
        rs_tag = sr.active_backend
        sr.close()

        # FlexGraphGpuSolver NVRTC FP64 at B=1024, 4096, 8192
        gpu_sps: dict[int, float] = {}
        for B in (1024, 4096, 8192):
            sg = FlexGraphGpuSolver(g, world=w, batch=B, dt=0.001, device='cuda', dtype=torch.float64)
            sg.step(steps=2)
            torch.cuda.synchronize()
            n_steps = 15 if B <= 4096 else 10
            best_t = float('inf')
            for _ in range(2):
                t0 = time.perf_counter()
                sg.step(steps=n_steps)
                torch.cuda.synchronize()
                best_t = min(best_t, time.perf_counter() - t0)
            gpu_sps[B] = (B * n_steps) / max(best_t, 1e-9)
            assert not bool(sg.failed.item())

        best_gpu = max(gpu_sps.values())
        spd_cpu = best_gpu / sps_py_cpu
        spd_cuda = best_gpu / sps_py_cuda
        spd_rust = best_gpu / sps_rust
        rows.append(
            f'{label:12s} ({arch_name:19s}) | PyCPU={sps_py_cpu:6.0f} | PyCUDA={sps_py_cuda:6.0f} | '
            f'{rs_tag}={sps_rust:6.0f} | NVRTC@1k={gpu_sps[1024]:8.0f} @4k={gpu_sps[4096]:8.0f} '
            f'@8k={gpu_sps[8192]:8.0f} | vsPyCPU={spd_cpu:6.0f}x vsPyCUDA={spd_cuda:5.0f}x vsRust={spd_rust:5.1f}x'
        )
        assert spd_cpu > 100.0, f'{arch_name} GPU vs PyCPU speedup {spd_cpu:.1f}x < 100x'
        assert spd_cuda > 15.0, f'{arch_name} GPU vs PyCUDA speedup {spd_cuda:.1f}x < 15x'
        assert spd_rust > 2.0, f'{arch_name} GPU vs Rust speedup {spd_rust:.1f}x < 2x'

    print('\n=== Live RTX 5060 FlexGraphGpuSolver FP64 Throughput (substeps/s) ===\n' + '\n'.join(rows))


def test_gpu_nvrtc_body_collision_fp64_parity() -> None:
    """Verify GPU NVRTC dynamic sphere-sphere rigid-body collision matches GraphSchurSolver in FP64."""
    g, w = build_archetype('tendon_soft_gripper', elements_per_beam=4, dynamic_object=True)
    obj_idx = next(i for i, b in enumerate(g.bodies) if b.name == 'grasp_object')
    # Place grasp_object directly inside the palm/finger grasp pocket with asymmetric velocity so collision fires strongly
    g.bodies[obj_idx].rest_pose_7d = (0.006, -0.004, 0.178, 0.0, 0.0, 0.0, 1.0)

    sp = GraphSchurSolver(
        g, world=w, batch=4, dt=0.001, device='cuda', dtype=torch.float64, enable_body_collision=True
    )
    sg = FlexGraphGpuSolver(
        g, world=w, batch=4, dt=0.001, device='cuda', dtype=torch.float64, enable_body_collision=True
    )
    sg_off = FlexGraphGpuSolver(
        g, world=w, batch=4, dt=0.001, device='cuda', dtype=torch.float64, enable_body_collision=False
    )

    v0 = torch.tensor([0.25, -0.15, 0.40, 2.0, -1.5, 1.0], device='cuda', dtype=torch.float64)
    sp.v[:, obj_idx, :] = v0
    sg.v[:, obj_idx, :] = v0
    sg_off.v[:, obj_idx, :] = v0

    tgt = torch.tensor(
        [a.max_cmd if a.act_type == 'tendon' else 0.5 * (a.min_cmd + a.max_cmd) for a in g.actuators],
        device='cuda',
        dtype=torch.float64,
    )[None].expand(4, -1).clone()
    tgt[:, :] = tgt * torch.linspace(0.6, 1.0, 4, device='cuda', dtype=torch.float64)[:, None]

    sp.step(tgt, steps=20)
    sg.step(tgt, steps=20)
    sg_off.step(tgt, steps=20)

    assert not bool(sp.failed.item()) and not bool(sg.failed.item())
    dx = float((sp.x - sg.x).abs().max().item())
    dv = float((sp.v - sg.v).abs().max().item())
    col_effect = float((sg.x - sg_off.x).abs().max().item())
    print(f'\n[body_collision 20-step] dx={dx:.3e} dv={dv:.3e} col_effect={col_effect:.3e}')
    assert dx < 1e-10, f'body collision x parity drift {dx:.3e}'
    assert dv < 1e-8, f'body collision v parity drift {dv:.3e}'
    assert col_effect > 1e-3, f'expected active body-body collision displacement, got {col_effect:.3e}'
    sg.close()
    sg_off.close()


def test_gpu_nvrtc_full_dr_and_cuda_graph_parity() -> None:
    """Verify all 9 DR params + CUDA Graph capture/replay parity to 1e-12 in FP64."""
    for arch_name in ('serpworm_N3', 'quadruped_flex_spine'):
        g, w = build_archetype(arch_name, elements_per_beam=4)
        B = 8
        sp = GraphSchurSolver(g, world=w, batch=B, dt=0.001, device='cuda', dtype=torch.float64)
        sg = FlexGraphGpuSolver(
            g, world=w, batch=B, dt=0.001, device='cuda', dtype=torch.float64, use_cuda_graph=False
        )
        sg_cg = FlexGraphGpuSolver(
            g, world=w, batch=B, dt=0.001, device='cuda', dtype=torch.float64, use_cuda_graph=True
        )

        mask = torch.tensor([True, False, True, True, False, True, False, True], device='cuda', dtype=torch.bool)
        dr1 = {
            'mass_scale': torch.linspace(0.85, 1.20, B, device='cuda', dtype=torch.float64),
            'mu_scale': torch.linspace(0.70, 1.30, B, device='cuda', dtype=torch.float64),
            'rolling_scale': torch.linspace(0.80, 1.40, B, device='cuda', dtype=torch.float64),
            'clutch_drag': torch.linspace(0.0, 0.004, B, device='cuda', dtype=torch.float64),
            'beam_stiffness_scale': torch.linspace(0.75, 1.25, B, device='cuda', dtype=torch.float64),
            'tendon_stiffness_scale': torch.linspace(0.80, 1.30, B, device='cuda', dtype=torch.float64),
            'tendon_slack_delta': torch.linspace(-0.002, 0.002, B, device='cuda', dtype=torch.float64),
            'joint_kp_scale': torch.linspace(0.75, 1.35, B, device='cuda', dtype=torch.float64),
            'joint_kd_scale': torch.linspace(0.70, 1.40, B, device='cuda', dtype=torch.float64),
        }
        sp.apply_domain_rand(mask, **dr1)
        sg.apply_domain_rand(mask, **dr1)
        sg_cg.apply_domain_rand(mask, **dr1)

        lo = torch.tensor([a.min_cmd for a in g.actuators], device='cuda', dtype=torch.float64)
        hi = torch.tensor([a.max_cmd for a in g.actuators], device='cuda', dtype=torch.float64)
        mid = 0.5 * (lo + hi)
        half = 0.35 * (hi - lo)
        phases = torch.linspace(0.0, math.pi, B, device='cuda', dtype=torch.float64)[:, None]
        idx = torch.arange(len(g.actuators), device='cuda', dtype=torch.float64)[None, :]
        tgt = mid[None] + half[None] * torch.sin(phases + 0.4 * idx)

        for _ in range(3):
            sp.step(tgt, steps=4)
            sg.step(tgt, steps=4)
            sg_cg.step(tgt, steps=4)

        dx = float((sp.x - sg.x).abs().max().item())
        dv = float((sp.v - sg.v).abs().max().item())
        assert dx < 1e-9, f'{arch_name} full DR x parity drift {dx:.3e}'
        assert dv < 1e-6, f'{arch_name} full DR v parity drift {dv:.3e}'

        cg_dx = float((sg.x - sg_cg.x).abs().max().item())
        cg_dv = float((sg.v - sg_cg.v).abs().max().item())
        assert cg_dx < 1e-12, f'{arch_name} CUDA Graph x drift {cg_dx:.3e}'
        assert cg_dv < 1e-12, f'{arch_name} CUDA Graph v drift {cg_dv:.3e}'

        # Verify captured CUDA Graph reads in-place DR updates without recapture
        all_mask = torch.ones((B,), device='cuda', dtype=torch.bool)
        dr2 = {
            'beam_stiffness_scale': torch.full((B,), 1.45, device='cuda', dtype=torch.float64),
            'joint_kp_scale': torch.full((B,), 1.30, device='cuda', dtype=torch.float64),
            'tendon_stiffness_scale': torch.full((B,), 0.70, device='cuda', dtype=torch.float64),
            'tendon_slack_delta': torch.full((B,), 0.001, device='cuda', dtype=torch.float64),
        }
        sg.apply_domain_rand(all_mask, **dr2)
        sg_cg.apply_domain_rand(all_mask, **dr2)
        sg.step(tgt * 0.8 + mid[None] * 0.2, steps=4)
        sg_cg.step(tgt * 0.8 + mid[None] * 0.2, steps=4)

        assert float((sg.x - sg_cg.x).abs().max().item()) < 1e-12
        assert float((sg.v - sg_cg.v).abs().max().item()) < 1e-12
        sg.close()
        sg_cg.close()


def test_gpu_nvrtc_latency_push_and_4096_quadruped_gripper_training_smoke() -> None:
    """Verify action latency/noise/push impulses and 4096-env FP32 CUDA-Graph fast_gpu rollouts."""
    from flexgraph.env import GripperGraspTask, QuadrupedLocomotionTask

    g_s, w_s = build_archetype('serpworm_N3', elements_per_beam=4)
    dr_lat_push = DomainRandSpec(
        enabled=True,
        mass_scale_range=(1.0, 1.0),
        mu_scale_range=(1.0, 1.0),
        rolling_scale_range=(1.0, 1.0),
        beam_stiffness_scale_range=(1.0, 1.0),
        tendon_stiffness_scale_range=(1.0, 1.0),
        joint_kp_scale_range=(1.0, 1.0),
        joint_kd_scale_range=(1.0, 1.0),
        action_latency_steps_range=(1, 1),
        action_noise_std=0.0,
        push_interval_steps=2,
        push_vel_xy_range=0.5,
    )
    dr_nopush = DomainRandSpec(
        enabled=True,
        mass_scale_range=(1.0, 1.0),
        mu_scale_range=(1.0, 1.0),
        rolling_scale_range=(1.0, 1.0),
        beam_stiffness_scale_range=(1.0, 1.0),
        tendon_stiffness_scale_range=(1.0, 1.0),
        joint_kp_scale_range=(1.0, 1.0),
        joint_kd_scale_range=(1.0, 1.0),
        action_latency_steps_range=(1, 1),
        action_noise_std=0.0,
        push_interval_steps=0,
        push_vel_xy_range=0.0,
    )
    dr_noisy = DomainRandSpec(enabled=True, action_latency_steps_range=(0, 0), action_noise_std=0.25)

    env_push = FlexGraphEnv(
        g_s, world=w_s, batch=4, dt=0.001, substeps_per_policy=4,
        device='cuda', dtype=torch.float64, backend='gpu_nvrtc', dr_spec=dr_lat_push,
    )
    env_nopush = FlexGraphEnv(
        g_s, world=w_s, batch=4, dt=0.001, substeps_per_policy=4,
        device='cuda', dtype=torch.float64, backend='gpu_nvrtc', dr_spec=dr_nopush,
    )
    env_noisy = FlexGraphEnv(
        g_s, world=w_s, batch=4, dt=0.001, substeps_per_policy=4,
        device='cuda', dtype=torch.float64, backend='gpu_nvrtc', dr_spec=dr_noisy,
    )
    env_push.reset()
    env_nopush.reset()
    env_noisy.reset()

    a0 = torch.ones((4, env_push.N_act), device='cuda', dtype=torch.float64)
    a1 = torch.full((4, env_push.N_act), -0.5, device='cuda', dtype=torch.float64)
    expected_step1_tgt = env_push._cmd_mid + (0.50 * 1.0) * env_push._cmd_half

    env_push.step_batch(a0, delta_scale=0.50, auto_reset=False, fast_gpu=True)
    env_nopush.step_batch(a0, delta_scale=0.50, auto_reset=False, fast_gpu=True)
    env_noisy.step_batch(a0, delta_scale=0.50, auto_reset=False, fast_gpu=True)

    # Latency == 1: after step 0, solver still holds reset command (_cmd_mid)
    assert float((env_push.solver.act_target - env_push._cmd_mid[None]).abs().max().item()) < 1e-12
    assert float((env_noisy.solver.act_target - expected_step1_tgt[None]).abs().max().item()) > 1e-4

    env_push.step_batch(a1, delta_scale=0.50, auto_reset=False, fast_gpu=True)
    env_nopush.step_batch(a1, delta_scale=0.50, auto_reset=False, fast_gpu=True)

    # Latency == 1: on step 1, solver receives step 0 target; on step 2 (step_count==2), push kicks v
    assert float((env_push.solver.act_target - expected_step1_tgt[None]).abs().max().item()) < 1e-12
    push_dv = float((env_push.solver.v[:, :, :2] - env_nopush.solver.v[:, :, :2]).abs().max().item())
    assert push_dv > 1e-2, f'expected planar push impulse in v, got {push_dv:.3e}'
    env_push.solver.close()
    env_nopush.solver.close()
    env_noisy.solver.close()

    # 4096-env FP32 CUDA Graph fast_gpu rollout smoke on quadruped + dynamic-object gripper
    dr_full = DomainRandSpec(
        enabled=True,
        tendon_slack_delta_range=(-0.002, 0.002),
        action_latency_steps_range=(0, 2),
        action_noise_std=0.02,
        push_interval_steps=4,
        push_vel_xy_range=0.15,
    )
    rows: list[str] = []
    for name, tspec, dyn_obj in (
        ('quadruped_flex_spine', QuadrupedLocomotionTask(), False),
        ('tendon_soft_gripper', GripperGraspTask(), True),
    ):
        g, w = build_archetype(name, elements_per_beam=4, dynamic_object=dyn_obj)
        env = FlexGraphEnv(
            g,
            world=w,
            batch=4096,
            dt=0.001,
            substeps_per_policy=8,
            device='cuda',
            dtype=torch.float32,
            enable_body_collision=True,
            backend='gpu_nvrtc',
            use_cuda_graph=True,
            max_episode_steps=16,
            auto_reset=True,
            return_done=True,
            task_spec=tspec,
            dr_spec=dr_full,
        )
        env.reset()
        act = 0.25 * torch.sin(torch.arange(env.N_act, device='cuda', dtype=torch.float32))[None].expand(4096, -1)
        out0 = env.step_batch(act, delta_scale=0.50, auto_reset=True, fast_gpu=True)
        assert torch.isfinite(out0.reward).all()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        n_roll = 8
        for k in range(n_roll):
            out = env.step_batch(act * (1.0 if (k % 2 == 0) else -0.8), delta_scale=0.50, auto_reset=True, fast_gpu=True)
        torch.cuda.synchronize()
        dt_wall = max(time.perf_counter() - t0, 1e-9)
        env_sps = (4096 * n_roll) / dt_wall
        sub_sps = env_sps * 8
        assert torch.isfinite(out.obs[0]).all() and torch.isfinite(out.obs[1]).all()
        assert torch.isfinite(out.reward).all() and torch.isfinite(out.priv).all()
        assert int(env.solver.failed_mask.sum().item()) == 0
        rows.append(f'{name} (dyn={dyn_obj}): {env_sps:,.0f} env-steps/s | {sub_sps:,.0f} substeps/s')
        env.solver.close()

    print('\n=== 4096-Env FP32 CUDA Graph + BodyCollision + Full DR Smoke ===\n' + '\n'.join(rows))


def _total_momentum_and_ang_mom(
    solver: GraphSchurSolver | FlexGraphGpuSolver,
    masses: list[float],
    inertia_diags: list[tuple[float, float, float]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute world-frame total linear momentum ``p`` (B, 3) and angular momentum ``L`` (B, 3)."""
    x = solver.x.detach().cpu().to(torch.float64)
    v = solver.v.detach().cpu().to(torch.float64)
    B = x.shape[0]
    p_tot = torch.zeros((B, 3), dtype=torch.float64)
    l_tot = torch.zeros((B, 3), dtype=torch.float64)
    for idx, (m, diag) in enumerate(zip(masses, inertia_diags)):
        pos = x[:, idx, :3]
        quat = x[:, idx, 3:7]
        vx, vy, vz, qw = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        # Rotation matrix R(quat) for angular inertia tensor R @ diag(I) @ R^T
        xx, yy, zz = vx * vx, vy * vy, vz * vz
        xy, xz, yz = vx * vy, vx * vz, vy * vz
        wx, wy, wz = qw * vx, qw * vy, qw * vz
        R = torch.stack(
            [
                torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], dim=-1),
                torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], dim=-1),
                torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], dim=-1),
            ],
            dim=-2,
        )
        I_loc = torch.diag(torch.tensor(diag, dtype=torch.float64))
        I_world = R @ I_loc @ R.transpose(-1, -2)
        lin_vel = v[:, idx, :3]
        ang_vel = v[:, idx, 3:6]
        lin_mom = float(m) * lin_vel
        p_tot = p_tot + lin_mom
        l_spin = torch.bmm(I_world, ang_vel.unsqueeze(-1)).squeeze(-1)
        l_tot = l_tot + torch.cross(pos, lin_mom, dim=-1) + l_spin
    return p_tot, l_tot


def test_unequal_mass_body_collision_conservation_and_grasp_telemetry():
    """Verify exact linear/angular momentum conservation in unequal-mass collisions & gripper telemetry."""
    masses = [1.25, 3.75]
    inertia_diags = [(0.0020, 0.0025, 0.0030), (0.0075, 0.0080, 0.0090)]
    radii = [0.05, 0.06]
    # Place centers off-origin along unit normal n = (0.6, 0.8, 0.0) with initial overlap 0.015 m
    n_vec = (0.6, 0.8, 0.0)
    sep = 0.095
    p0 = (0.10, 0.20, 0.50)
    p1 = (p0[0] + sep * n_vec[0], p0[1] + sep * n_vec[1], p0[2] + sep * n_vec[2])

    graph = RigidFlexGraph(
        name='two_unequal_spheres',
        bodies=[
            RigidBodySpec(
                name='s0',
                mass_kg=masses[0],
                inertia_diag=inertia_diags[0],
                rest_pose_7d=(*p0, 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=radii[0],
                rayleigh_alpha=0.0,
            ),
            RigidBodySpec(
                name='s1',
                mass_kg=masses[1],
                inertia_diag=inertia_diags[1],
                rest_pose_7d=(*p1, 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=radii[1],
                rayleigh_alpha=0.0,
            ),
        ],
        beams=[],
        gravity=(0.0, 0.0, 0.0),
    )
    world = ComposableSDFWorld(
        primitives=[HeightFieldSDF(z_offset_m=-10.0)],
        gravity_m_s2=(0.0, 0.0, 0.0),
    )

    for implicit_flag in (True, False):
        cpu_solver = GraphSchurSolver(
            graph,
            world,
            batch=2,
            dt=0.002,
            device='cpu',
            dtype=torch.float64,
            implicit_contact=implicit_flag,
            enable_body_collision=True,
            body_collision_k=4000.0,
            body_collision_c=25.0,
            body_collision_mu=0.35,
        )
        gpu_solver = FlexGraphGpuSolver(
            graph,
            world,
            batch=2,
            dt=0.002,
            device='cuda',
            dtype=torch.float64,
            implicit_contact=implicit_flag,
            enable_body_collision=True,
            body_collision_k=4000.0,
            body_collision_c=25.0,
            body_collision_mu=0.35,
            use_cuda_graph=False,
        )
        for sol in (cpu_solver, gpu_solver):
            sol.reset()
            v_init = torch.zeros((2, 2, 6), device=sol.device, dtype=torch.float64)
            v_init[:, 0, 0] = 0.45 * n_vec[0]
            v_init[:, 0, 1] = 0.45 * n_vec[1]
            v_init[:, 1, 0] = -0.25 * n_vec[0]
            v_init[:, 1, 1] = -0.25 * n_vec[1]
            sol.v.copy_(v_init)

            p_before, L_before = _total_momentum_and_ang_mom(sol, masses, inertia_diags)
            sol.step(steps=6)
            p_after, L_after = _total_momentum_and_ang_mom(sol, masses, inertia_diags)

            dp_max = float((p_after - p_before).abs().max().item())
            dL_max = float((L_after - L_before).abs().max().item())
            assert dp_max < 1e-13, f'linear momentum drift {dp_max:.3e} (implicit={implicit_flag})'
            assert dL_max < 1e-13, f'angular momentum drift {dL_max:.3e} (implicit={implicit_flag})'
            assert sol.last_body_col_force.shape == (2, 2)
            assert float(sol.last_body_col_force[:, 0].min().item()) > 0.0
            assert float(sol.last_body_col_force[:, 1].min().item()) > 0.0
            assert torch.allclose(
                sol.last_body_col_force[:, 0], sol.last_body_col_force[:, 1], atol=1e-12, rtol=1e-12
            )

        assert torch.allclose(gpu_solver.x.cpu(), cpu_solver.x, atol=1e-12, rtol=1e-12)
        assert torch.allclose(gpu_solver.v.cpu(), cpu_solver.v, atol=1e-9, rtol=1e-12)
        gpu_solver.close()

    # Active grasp contact telemetry check on tendon_soft_gripper
    g_graph, g_world = build_archetype('tendon_soft_gripper', elements_per_beam=4, dynamic_object=True)
    obj_idx = next(i for i, b in enumerate(g_graph.bodies) if b.name == 'grasp_object')
    g_gpu = FlexGraphGpuSolver(
        g_graph,
        g_world,
        batch=2,
        dt=0.001,
        device='cuda',
        dtype=torch.float64,
        enable_body_collision=True,
        use_cuda_graph=False,
    )
    tgt = torch.tensor([[-0.145, 0.045, 0.045, 0.045]] * 2, device='cuda', dtype=torch.float64)
    max_obj_force = 0.0
    for _ in range(240):
        g_gpu.step(tgt, steps=1)
        cur_f = float(g_gpu.last_body_col_force[:, obj_idx].max().item())
        if cur_f > max_obj_force:
            max_obj_force = cur_f
    assert max_obj_force > 0.0, 'Expected non-zero last_body_col_force on grasp_object during gripper contact'
    assert torch.isfinite(g_gpu.last_body_col_force).all()
    g_gpu.close()


def test_gpu_nvrtc_runtime_dt_mutation_parity():
    """Verify runtime ``solver.dt`` mutation invalidates baked A26 even when ``e_scale == 1.0``."""
    graph, world = build_archetype('serpworm_N3', elements_per_beam=4)
    B = 4
    tgt = _deterministic_targets(graph, B, amp_frac=0.4)

    solver_mut = FlexGraphGpuSolver(
        graph, world, batch=B, dt=0.001, device='cuda', dtype=torch.float64, use_cuda_graph=False
    )
    solver_ref = FlexGraphGpuSolver(
        graph, world, batch=B, dt=0.0025, device='cuda', dtype=torch.float64, use_cuda_graph=False
    )
    solver_cg = FlexGraphGpuSolver(
        graph, world, batch=B, dt=0.001, device='cuda', dtype=torch.float64, use_cuda_graph=True
    )

    tgt_gpu = tgt.to(device='cuda', dtype=torch.float64)
    # Warm CUDA graph cache at dt=0.001 first, then mutate dt to 0.0025 at runtime
    solver_cg.step(tgt_gpu, steps=5)
    solver_cg.reset()
    solver_cg.dt = 0.0025
    solver_mut.dt = 0.0025

    solver_mut.step(tgt_gpu, steps=10)
    solver_ref.step(tgt_gpu, steps=10)
    solver_cg.step(tgt_gpu, steps=10)

    err_x = float((solver_mut.x - solver_ref.x).abs().max().item())
    err_v = float((solver_mut.v - solver_ref.v).abs().max().item())
    err_t = float((solver_mut.tendon_tensions - solver_ref.tendon_tensions).abs().max().item())
    err_cg_x = float((solver_cg.x - solver_ref.x).abs().max().item())
    err_cg_mut_v = float((solver_cg.v - solver_mut.v).abs().max().item())
    assert err_x < 1e-12, f'Runtime dt mutation x parity error {err_x:.3e}'
    assert err_v < 1e-8, f'Runtime dt mutation v parity error {err_v:.3e}'
    assert err_t < 1e-9, f'Runtime dt mutation tension parity error {err_t:.3e}'
    assert err_cg_x < 1e-12, f'CUDA-graph runtime dt mutation parity error {err_cg_x:.3e}'
    assert err_cg_mut_v < 1e-14, f'CUDA-graph vs non-graph dt mutation v drift {err_cg_mut_v:.3e}'
    assert len(solver_cg._cuda_graphs) == 2

    solver_mut.close()
    solver_ref.close()
    solver_cg.close()


def test_sdf_cylinder_x_axis_unit_normal():
    """Verify ``CylinderSDF`` & CUDA ``sdf_cylinder`` along ``(1, 0, 0)`` produce unit normals."""
    from flexgraph.gpu_nvrtc import _load_common_cuh
    from serpworm.physics.rom_nvrtc import NvrtcModule, _ptr_val
    import ctypes

    cyl = CylinderSDF(center=(0.0, 0.0, 0.5), axis=(1.0, 0.0, 0.0), radius_m=0.05, half_height_m=0.20)
    # Query exact cylinder axis points (degenerate r == 0) plus inside cap & outside radial wall
    pts_cpu = torch.tensor(
        [
            [0.00, 0.00, 0.50],   # deep inside on exact axis
            [0.18, 0.00, 0.50],   # near cap on exact axis
            [-0.19, 0.00, 0.50],  # near negative cap on exact axis
            [0.25, 0.00, 0.50],   # outside +X cap
            [0.05, 0.08, 0.50],   # outside radial wall
        ],
        dtype=torch.float64,
    )
    q_cpu = cyl.query(pts_cpu)
    phi_cpu, n_cpu = q_cpu.phi, q_cpu.normal
    n_cpu_norm = torch.linalg.norm(n_cpu, dim=-1)
    assert torch.allclose(n_cpu_norm, torch.ones_like(n_cpu_norm), atol=1e-12, rtol=1e-12)

    pts_cuda = pts_cpu.to('cuda')
    q_cuda = cyl.query(pts_cuda)
    phi_q, n_q = q_cuda.phi, q_cuda.normal
    n_q_norm = torch.linalg.norm(n_q, dim=-1)
    assert torch.allclose(n_q_norm, torch.ones_like(n_q_norm), atol=1e-12, rtol=1e-12)
    assert torch.allclose(phi_q.cpu(), phi_cpu, atol=1e-12, rtol=1e-12)

    # Also invoke device sdf_cylinder directly via NVRTC FP64 kernel
    kernel_src = (
        '#define FG_USE_FP64 1\n'
        + _load_common_cuh()
        + """
extern "C" __global__ void test_sdf_cylinder_kernel(
    int n_pts, const double* pts, double* out_phi, double* out_n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pts) return;
    SdfHit h = sdf_cylinder(
        pts[i * 3 + 0], pts[i * 3 + 1], pts[i * 3 + 2],
        0.0, 0.0, 0.5,
        1.0, 0.0, 0.0,
        0.05, 0.20, 0
    );
    out_phi[i] = h.phi;
    out_n[i * 3 + 0] = h.normal[0];
    out_n[i * 3 + 1] = h.normal[1];
    out_n[i * 3 + 2] = h.normal[2];
}
"""
    )
    mod = NvrtcModule.get_cached(kernel_src, 'test_fg_sdf_cylinder_x', extra_opts=())
    n_pts = int(pts_cuda.shape[0])
    out_phi = torch.empty((n_pts,), device='cuda', dtype=torch.float64)
    out_n = torch.empty((n_pts, 3), device='cuda', dtype=torch.float64)
    mod.launch(
        'test_sdf_cylinder_kernel',
        (1, 1, 1),
        (32, 1, 1),
        [ctypes.c_int(n_pts), _ptr_val(pts_cuda), _ptr_val(out_phi), _ptr_val(out_n)],
    )
    out_n_norm = torch.linalg.norm(out_n, dim=-1)
    assert torch.allclose(out_n_norm, torch.ones_like(out_n_norm), atol=1e-12, rtol=1e-12)
    assert torch.allclose(out_phi.cpu(), phi_cpu, atol=1e-12, rtol=1e-12)
    assert torch.allclose(out_n.cpu(), n_cpu, atol=1e-12, rtol=1e-12)
