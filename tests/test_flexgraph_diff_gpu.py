"""Comprehensive verification suite for Pillar D: Universal Differentiable FlexGraph NVRTC GPU Solver.

Covers:
  1. Top-level ``flexgraph`` exports & lazy subpackage exposure (``warp``, ``sensors``, ``continuum``).
  2. Exact FP64 forward parity vs ``FlexGraphGpuSolver`` across all 5 core archetypes
     (``SerpWorm``, ``TendonFinger``, ``SoftWalker``, ``ContinuumArm``, ``Snake``).
  3. Batched central finite-difference gradient verification (``cos > 0.999``) across all 5 core
     archetypes for ``act_targets``, ``x0``, ``v0``, and all 4 physical parameters
     ``(beam_E_scale, body_mass_scale, contact_mu_scale, joint_kp_scale)``.
  4. Chained ``step_diff`` vs fused ``rollout_diff`` gradient bit-parity & FP32 fast-mode checks.
  5. Failed-env horizon isolation (NaN inputs / non-finite params -> exact 0 grads, zero cross-env
     corruption), negative-param clamping, monotonic UIDs, zero-actuator graphs, and input validation.
  6. Live RTX 5060 ``UniversalGpuSysId`` multi-parameter recovery across 2 distinct archetypes.
  7. Live RTX 5060 ``UniversalShacTrainer`` analytic-gradient RL on ``TendonFinger`` (tip-reach)
     and ``SoftWalker`` (locomotion) with 0 NaNs.
"""
from __future__ import annotations

import gc
import math
import time

import pytest
import torch

import flexgraph as fg
from flexgraph import (
    BeamEdgeSpec,
    ComposableSDFWorld,
    DIFF_PARAM_NAMES,
    DiffFlexGraphState,
    FlexGraphDiffGpuSolver,
    FlexGraphGpuSolver,
    HeightFieldSDF,
    RigidBodySpec,
    RigidFlexGraph,
    SphereSDF,
    UniversalGpuSysId,
    UniversalShacConfig,
    UniversalShacTrainer,
    UniversalSysIdConfig,
    build_archetype,
    is_diff_gpu_available,
)

pytestmark = pytest.mark.skipif(
    not is_diff_gpu_available(),
    reason='CUDA GPU + NVRTC runtime required for FlexGraphDiffGpuSolver tests',
)


@pytest.fixture(autouse=True)
def _release_cuda_cache_after_test():
    yield
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


CORE_5_SPEC: list[tuple[str, str]] = [
    ('SerpWorm', 'serpworm_N3'),
    ('TendonFinger', 'tendon_soft_gripper'),
    ('SoftWalker', 'flexspine_crawler'),
    ('ContinuumArm', 'tendon_endoscope'),
    ('Snake', 'bristle_worm'),
]


def _build_fd_scenario(label: str, arch_key: str):
    """Build archetype graph + world ensuring contact sites are active for ``contact_mu_scale`` FD."""
    g, w = build_archetype(arch_key)
    if arch_key == 'tendon_soft_gripper':
        # Place sphere directly in contact with fingertip pads so contact_mu_scale is strongly active
        w = ComposableSDFWorld(
            primitives=[
                HeightFieldSDF(mat_id=0),
                SphereSDF(center=(0.0, 0.0, 0.105), radius_m=0.076, mat_id=1),
            ],
            materials=w.materials,
        )
    elif arch_key == 'tendon_endoscope':
        # Place a gentle contact sphere touching the endoscope tip so contact_mu_scale is strongly active
        tip_p = g.bodies[-1].rest_pose_7d[:3]
        w = ComposableSDFWorld(
            primitives=[
                HeightFieldSDF(mat_id=0),
                SphereSDF(center=(tip_p[0], tip_p[1] + 0.030, tip_p[2]), radius_m=0.036, mat_id=1),
            ],
            materials=w.materials,
        )
    return g, w


def _make_unsaturated_targets(
    solver: FlexGraphDiffGpuSolver,
    act0: torch.Tensor,
    T: int,
    sub: int,
    seed: int = 13,
) -> torch.Tensor:
    """Create smooth actuator targets inside tendon speed limits so servo gradients are active."""
    B = int(act0.size(0))
    N_act = solver.n_actuators
    gen = torch.Generator(device='cpu').manual_seed(seed)
    step_dt = solver.dt * sub
    slew_map: dict[int, float] = {}
    for ten in solver.graph.tendons:
        aid = int(ten.actuator_idx)
        cap = 0.25 * float(ten.speed_limit_rad_s) * step_dt
        slew_map[aid] = min(slew_map.get(aid, 1e9), cap)

    tgt = torch.empty((B, T, N_act), device=solver.device, dtype=solver.dtype)
    cur = act0.detach().clone()
    for tc in range(T):
        u = torch.empty((B, N_act), dtype=torch.float64).uniform_(-1.0, 1.0, generator=gen).to(
            device=solver.device, dtype=solver.dtype
        )
        nxt = torch.empty_like(cur)
        for a in range(N_act):
            meta = solver.graph.actuators[a]
            lo, hi = float(meta.min_cmd), float(meta.max_cmd)
            if a in slew_map:
                # Stay strictly below speed cap & avoid zero-error kink
                sgn = torch.where(u[:, a] >= 0.0, 1.0, -1.0)
                mag = (0.35 + 0.45 * u[:, a].abs()) * slew_map[a]
                nxt[:, a] = (cur[:, a] + sgn * mag).clamp(lo, hi)
            else:
                mid, half = 0.5 * (lo + hi), 0.30 * (hi - lo)
                nxt[:, a] = mid + half * u[:, a]
        tgt[:, tc, :] = nxt
        cur = nxt
    return tgt


def _batched_central_fd(
    graph: RigidFlexGraph,
    world: ComposableSDFWorld,
    *,
    dt: float,
    sub: int,
    st0: DiffFlexGraphState,
    tgt: torch.Tensor,
    dp: torch.Tensor,
    wx: torch.Tensor,
    wv: torch.Tensor,
    target_kind: str,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Compute central finite differences for all K scalar entries in ONE batched GPU launch."""
    tensor_map = {
        'tgt': tgt,
        'dp': dp,
        'x0': st0.x,
        'v0': st0.v,
    }
    base = tensor_map[target_kind].detach()
    flat = base.reshape(-1)
    K = int(flat.numel())
    B_fd = 2 * K
    s_fd = FlexGraphDiffGpuSolver(graph, world, batch=B_fd, dt=dt, dtype=torch.float64)

    st_b = st0.detach().expand_batch(B_fd)
    tgt_b = tgt.detach().expand(B_fd, -1, -1).contiguous()
    dp_b = dp.detach().expand(B_fd, -1).contiguous()

    eye = torch.eye(K, device=base.device, dtype=torch.float64) * eps
    pert = torch.cat((flat[None, :] + eye, flat[None, :] - eye), dim=0)  # [2K, K]

    if target_kind == 'tgt':
        tgt_b = pert.reshape(B_fd, *tgt.shape[1:]).contiguous()
    elif target_kind == 'dp':
        dp_b = pert.reshape(B_fd, 4).contiguous()
    elif target_kind == 'x0':
        st_b = DiffFlexGraphState(
            x=pert.reshape(B_fd, *st0.x.shape[1:]).contiguous(),
            v=st_b.v, act_state=st_b.act_state, ten_tens=st_b.ten_tens,
            rut=st_b.rut, mem=st_b.mem, spin=st_b.spin, angle=st_b.angle, play=st_b.play,
        )
    elif target_kind == 'v0':
        st_b = DiffFlexGraphState(
            x=st_b.x, v=pert.reshape(B_fd, *st0.v.shape[1:]).contiguous(),
            act_state=st_b.act_state, ten_tens=st_b.ten_tens,
            rut=st_b.rut, mem=st_b.mem, spin=st_b.spin, angle=st_b.angle, play=st_b.play,
        )
    else:
        raise ValueError(target_kind)

    with torch.no_grad():
        x_tr, v_tr, _, _ = s_fd.rollout_diff(st_b, tgt_b, dp_b, substeps_per_step=sub)
        losses = (x_tr * wx).sum(dim=(1, 2, 3)) + (v_tr * wv).sum(dim=(1, 2, 3))
    g_fd = (losses[:K] - losses[K:]) / (2.0 * eps)
    return g_fd.reshape_as(base)


# ===========================================================================
# 1. Top-Level Integration & Lazy Subpackage Tests
# ===========================================================================
def test_top_level_exports_and_lazy_subpackages() -> None:
    expected_new = (
        'DIFF_PARAM_NAMES',
        'DiffFlexGraphState',
        'FlexGraphDiffGpuSolver',
        'is_diff_gpu_available',
        'quat_to_mat_diff',
        'DEFAULT_SYSID_BOUNDS',
        'UniversalGpuSysId',
        'UniversalSysIdConfig',
        'UniversalSysIdResult',
        'UniversalShacTrainer',
        'UniversalShacConfig',
        'UniversalShacResult',
        'UniversalShacActor',
        'UniversalShacCritic',
        'compute_universal_obs',
    )
    for sym in expected_new:
        assert sym in fg.__all__, f'{sym} missing from flexgraph.__all__'
        assert hasattr(fg, sym), f'{sym} missing on flexgraph module'

    # Legacy core exports remain 100% intact
    for legacy in ('FlexGraphGpuSolver', 'FlexGraphSolver', 'RigidFlexGraph', 'ComposableSDFWorld', 'build_archetype'):
        assert legacy in fg.__all__
        assert hasattr(fg, legacy)

    # Graceful lazy subpackages (warp, sensors, continuum)
    assert hasattr(fg.warp, 'fg_kernel')
    assert hasattr(fg.sensors, 'GpuRayCaster')
    assert hasattr(fg.continuum, 'MultiPhysicsWorld')
    assert 'warp' in fg.__all__ and 'sensors' in fg.__all__ and 'continuum' in fg.__all__

    with pytest.raises(AttributeError):
        _ = getattr(fg, 'nonexistent_flexgraph_symbol_xyz')


# ===========================================================================
# 2. Forward Parity vs FlexGraphGpuSolver (FP64) across ALL 5 Core Archetypes
# ===========================================================================
@pytest.mark.parametrize('label,arch_key', CORE_5_SPEC)
def test_forward_parity_vs_gpu_nvrtc_all_5_archetypes(label: str, arch_key: str) -> None:
    g, w = build_archetype(arch_key)
    B, T, sub, dt = 4, 5, 5, 0.001

    ref = FlexGraphGpuSolver(g, w, batch=B, dt=dt, dtype=torch.float64)
    diff = FlexGraphDiffGpuSolver(g, w, batch=B, dt=dt, dtype=torch.float64)

    st0 = diff.initial_state(settle_steps=0)
    tgt = _make_unsaturated_targets(diff, st0.act_state, T=T, sub=sub, seed=101)

    with torch.no_grad():
        x_tr, v_tr, act_tr, _ = diff.rollout_diff(st0, tgt, substeps_per_step=sub)

        ref.reset()
        ref_x_list, ref_v_list, ref_a_list = [], [], []
        for tc in range(T):
            for _ in range(sub):
                ref.step(tgt[:, tc, :])
            ref_x_list.append(ref.x.clone())
            ref_v_list.append(ref.v.clone())
            ref_a_list.append(ref.act_state.clone())
        ref_x = torch.stack(ref_x_list, dim=1)
        ref_v = torch.stack(ref_v_list, dim=1)
        ref_a = torch.stack(ref_a_list, dim=1)

    max_pos_diff = float((x_tr[:, :, :, :3] - ref_x[:, :, :, :3]).abs().max().item())
    max_quat_diff = float((x_tr[:, :, :, 3:] - ref_x[:, :, :, 3:]).abs().max().item())
    max_vel_diff = float((v_tr - ref_v).abs().max().item())
    max_act_diff = float((act_tr - ref_a).abs().max().item()) if diff.n_actuators > 0 else 0.0

    print(
        f'\n[Parity FP64] {label:13s}: pos={max_pos_diff:.2e} quat={max_quat_diff:.2e} '
        f'vel={max_vel_diff:.2e} act={max_act_diff:.2e}'
    )
    assert max_pos_diff < 1e-10
    assert max_quat_diff < 1e-10
    assert max_vel_diff < 1e-10
    assert max_act_diff < 1e-10


# ===========================================================================
# 3. Central FD Gradient Verification across ALL 5 Core Archetypes (FP64)
# ===========================================================================
@pytest.mark.parametrize('label,arch_key', CORE_5_SPEC)
def test_fd_gradients_all_5_archetypes_fp64(label: str, arch_key: str) -> None:
    g, w = _build_fd_scenario(label, arch_key)
    dt = 0.001
    T, sub = 3, 3
    settle = 15 if arch_key in ('serpworm_N3', 'flexspine_crawler', 'bristle_worm') else 2

    s = FlexGraphDiffGpuSolver(g, w, batch=1, dt=dt, dtype=torch.float64)
    st_base = s.initial_state(settle_steps=settle)

    # Small smooth velocity perturbation so contact/friction/inertia derivatives are well-excited
    torch.manual_seed(23)
    v_init = st_base.v.detach().clone()
    v_init[:, : s.P, :3] += 0.02 * torch.randn_like(v_init[:, : s.P, :3])
    v_init[:, : s.P, 3:] += 0.05 * torch.randn_like(v_init[:, : s.P, 3:])
    if arch_key == 'serpworm_N3':
        # Excite smooth lateral Coulomb wheel slip so contact_mu_scale is strongly active
        v_init[:, : s.P, 1] += 0.45
    elif arch_key == 'tendon_endoscope':
        # Excite smooth tangential tip slip against the contact sphere so contact_mu_scale is strongly active
        v_init[:, s.P - 1, 2] += 0.35
    if bool(s.fixed_mask.any()):
        v_init[:, : s.P, :] = torch.where(
            s.fixed_mask[None, :, None], torch.zeros_like(v_init[:, : s.P, :]), v_init[:, : s.P, :]
        )

    x0 = st_base.x.detach().clone().requires_grad_(True)
    v0 = v_init.detach().clone().requires_grad_(True)
    act0 = st_base.act_state.detach().clone()
    if arch_key == 'tendon_endoscope':
        # Start slightly pre-pulled with monotonic taut pull inside speed limit (no slack-crossing kink)
        act0 = act0 + 0.002
        step_dt = dt * sub
        cap = 0.25 * min(float(t.speed_limit_rad_s) for t in g.tendons) * step_dt
        tgt_buf = torch.empty((1, T, s.n_actuators), device='cuda', dtype=torch.float64)
        cur = act0.clone()
        inc = cap * torch.linspace(0.35, 0.75, s.n_actuators, device='cuda', dtype=torch.float64)[None]
        for tc in range(T):
            cur = cur + inc
            tgt_buf[:, tc, :] = cur
        tgt = tgt_buf.requires_grad_(True)
    else:
        tgt = _make_unsaturated_targets(s, act0, T=T, sub=sub, seed=31).requires_grad_(True)
    st0 = DiffFlexGraphState(
        x=x0,
        v=v0,
        act_state=act0,
        ten_tens=st_base.ten_tens.detach().clone(),
        rut=st_base.rut.detach().clone(),
        mem=st_base.mem.detach().clone(),
        spin=st_base.spin.detach().clone(),
        angle=st_base.angle.detach().clone(),
        play=st_base.play.detach().clone(),
    )
    dp = torch.tensor([[1.08, 0.93, 1.12, 0.91]], device='cuda', dtype=torch.float64, requires_grad=True)

    x_tr, v_tr, _, _ = s.rollout_diff(st0, tgt, dp, substeps_per_step=sub)
    assert not bool(s.last_failed.any())

    torch.manual_seed(41)
    wx = torch.randn_like(x_tr)
    wv = torch.randn_like(v_tr)
    loss = (x_tr * wx).sum() + (v_tr * wv).sum()
    loss.backward()

    eps_map = {'tgt': 1e-6, 'dp': 1e-5, 'x0': 1e-7, 'v0': 1e-6}
    results: dict[str, tuple[float, float]] = {}
    dp_comp_rels: dict[str, float] = {}
    for kind, tensor in (('tgt', tgt), ('dp', dp), ('x0', x0), ('v0', v0)):
        g_an = tensor.grad.detach().reshape(-1)
        g_fd = _batched_central_fd(
            g, w, dt=dt, sub=sub, st0=st0, tgt=tgt, dp=dp, wx=wx, wv=wv, target_kind=kind, eps=eps_map[kind]
        ).reshape(-1)
        assert torch.isfinite(g_an).all()
        rel = float((g_an - g_fd).norm() / (g_fd.norm() + 1e-30))
        cos = float(torch.nn.functional.cosine_similarity(g_an.unsqueeze(0), g_fd.unsqueeze(0)).item()) if g_fd.norm() > 1e-12 else 1.0
        results[kind] = (cos, rel)

        if kind == 'dp':
            for idx, pname in enumerate(DIFF_PARAM_NAMES):
                an_i = float(g_an[idx].item())
                fd_i = float(g_fd[idx].item())
                if pname == 'joint_kp_scale' and s.n_joints == 0:
                    assert an_i == 0.0 and abs(fd_i) < 1e-12
                    dp_comp_rels[pname] = 0.0
                else:
                    assert abs(fd_i) > 1e-6, f'{label} {pname} FD gradient unexpectedly zero ({fd_i})'
                    comp_rel = abs(an_i - fd_i) / abs(fd_i)
                    dp_comp_rels[pname] = comp_rel
                    assert comp_rel < 5e-4, f'{label} {pname}: an={an_i:.6e} fd={fd_i:.6e} rel={comp_rel:.3e}'

        assert cos > 0.999, f'{label} {kind}: cos={cos:.9f} rel={rel:.3e}'
        assert rel < 5e-4, f'{label} {kind}: rel={rel:.3e} cos={cos:.9f}'

    print(
        f'\n[FD FP64] {label:13s} | '
        f'tgt cos={results["tgt"][0]:.9f} rel={results["tgt"][1]:.2e} | '
        f'dp cos={results["dp"][0]:.9f} rel={results["dp"][1]:.2e} '
        f'(E={dp_comp_rels["beam_E_scale"]:.1e}, M={dp_comp_rels["body_mass_scale"]:.1e}, '
        f'mu={dp_comp_rels["contact_mu_scale"]:.1e}, kp={dp_comp_rels["joint_kp_scale"]:.1e}) | '
        f'x0 cos={results["x0"][0]:.9f} rel={results["x0"][1]:.2e} | '
        f'v0 cos={results["v0"][0]:.9f} rel={results["v0"][1]:.2e}'
    )


# ===========================================================================
# 4. Chained step_diff Parity & FP32 Fast-Mode Checks
# ===========================================================================
def test_chained_step_diff_matches_fused_rollout_diff() -> None:
    g, w = _build_fd_scenario('TendonFinger', 'tendon_soft_gripper')
    s = FlexGraphDiffGpuSolver(g, w, batch=2, dt=0.001, dtype=torch.float64)
    st0 = s.initial_state(settle_steps=2)
    T, sub = 3, 2
    tgt_base = _make_unsaturated_targets(s, st0.act_state, T=T, sub=sub, seed=55)
    dp_base = torch.tensor([[1.05, 0.94, 1.11, 0.92], [0.91, 1.07, 0.88, 1.06]], device='cuda', dtype=torch.float64)

    torch.manual_seed(61)
    wx = torch.randn((2, s.D, 7), device='cuda', dtype=torch.float64)
    wv = torch.randn((2, s.D, 6), device='cuda', dtype=torch.float64)

    # Fused rollout_diff
    x1 = st0.x.clone().requires_grad_(True)
    v1 = st0.v.clone().requires_grad_(True)
    t1 = tgt_base.clone().requires_grad_(True)
    d1 = dp_base.clone().requires_grad_(True)
    st1 = DiffFlexGraphState(
        x=x1, v=v1, act_state=st0.act_state.clone(), ten_tens=st0.ten_tens.clone(),
        rut=st0.rut.clone(), mem=st0.mem.clone(), spin=st0.spin.clone(), angle=st0.angle.clone(), play=st0.play.clone(),
    )
    _, _, _, fin1 = s.rollout_diff(st1, t1, d1, substeps_per_step=sub)
    ((fin1.x * wx).sum() + (fin1.v * wv).sum()).backward()

    # Chained step_diff
    x2 = st0.x.clone().requires_grad_(True)
    v2 = st0.v.clone().requires_grad_(True)
    t2 = tgt_base.clone().requires_grad_(True)
    d2 = dp_base.clone().requires_grad_(True)
    cur = DiffFlexGraphState(
        x=x2, v=v2, act_state=st0.act_state.clone(), ten_tens=st0.ten_tens.clone(),
        rut=st0.rut.clone(), mem=st0.mem.clone(), spin=st0.spin.clone(), angle=st0.angle.clone(), play=st0.play.clone(),
    )
    for tc in range(T):
        cur = s.step_diff(cur, t2[:, tc, :], d2, substeps=sub)
    ((cur.x * wx).sum() + (cur.v * wv).sum()).backward()

    assert float((fin1.x - cur.x).abs().max().item()) < 1e-13
    assert float((fin1.v - cur.v).abs().max().item()) < 1e-13
    assert float((x1.grad - x2.grad).abs().max().item()) < 1e-11
    assert float((v1.grad - v2.grad).abs().max().item()) < 1e-11
    assert float((t1.grad - t2.grad).abs().max().item()) < 1e-11
    assert float((d1.grad - d2.grad).abs().max().item()) < 1e-11


def test_fp32_fast_mode_forward_and_gradients() -> None:
    g, w = build_archetype('flexspine_crawler')
    B, T, sub, dt = 8, 4, 4, 0.001
    s64 = FlexGraphDiffGpuSolver(g, w, batch=B, dt=dt, dtype=torch.float64)
    s32 = FlexGraphDiffGpuSolver(g, w, batch=B, dt=dt, dtype=torch.float32)

    st64 = s64.initial_state(settle_steps=10)
    st32 = DiffFlexGraphState(
        x=st64.x.float(), v=st64.v.float(), act_state=st64.act_state.float(),
        ten_tens=st64.ten_tens.float(), rut=st64.rut.float(), mem=st64.mem.float(),
        spin=st64.spin.float(), angle=st64.angle.float(), play=st64.play.float(),
    )
    tgt64 = _make_unsaturated_targets(s64, st64.act_state, T=T, sub=sub, seed=71).requires_grad_(True)
    tgt32 = tgt64.detach().float().requires_grad_(True)
    dp64 = s64.default_diff_params(requires_grad=True)
    dp32 = s32.default_diff_params(requires_grad=True)

    torch.manual_seed(73)
    wx64 = torch.randn((B, T, s64.D, 7), device='cuda', dtype=torch.float64)
    wx32 = wx64.float()

    x64, _, _, _ = s64.rollout_diff(st64, tgt64, dp64, substeps_per_step=sub)
    (x64 * wx64).sum().backward()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    x32, _, _, _ = s32.rollout_diff(st32, tgt32, dp32, substeps_per_step=sub)
    (x32 * wx32).sum().backward()
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    pos_diff = float((x32[:, :, :, :3].double() - x64[:, :, :, :3]).abs().max().item())
    cos_tgt = float(torch.nn.functional.cosine_similarity(tgt32.grad.double().reshape(1, -1), tgt64.grad.reshape(1, -1)).item())
    cos_dp = float(torch.nn.functional.cosine_similarity(dp32.grad.double().reshape(1, -1), dp64.grad.reshape(1, -1)).item())

    print(f'\n[FP32 Fast] SoftWalker B={B} {T*sub}sub: {elapsed_ms:.2f} ms, pos_diff={pos_diff:.2e}, cos_tgt={cos_tgt:.6f}, cos_dp={cos_dp:.6f}')
    assert elapsed_ms > 0.0 and math.isfinite(elapsed_ms)
    assert pos_diff < 1e-4
    assert cos_tgt > 0.999
    assert cos_dp > 0.999


# ===========================================================================
# 5. QA Safety: Failed-Env Isolation, Clamping, Validation, Zero-Actuator Graph
# ===========================================================================
def test_failed_env_isolation_and_input_validation() -> None:
    g, w = build_archetype('flexspine_crawler')
    s_a = FlexGraphDiffGpuSolver(g, w, batch=4, dt=0.001, dtype=torch.float64)
    uid_a = s_a._const_uid
    del s_a
    gc.collect()
    s = FlexGraphDiffGpuSolver(g, w, batch=4, dt=0.001, dtype=torch.float64)
    assert s._const_uid > uid_a, 'Monotonic _const_uid must strictly increase across solver instances'

    st0 = s.initial_state(settle_steps=5)
    x0 = st0.x.detach().clone()
    x0[1, 0, 0] = float('nan')  # Poison env 1 state
    x0.requires_grad_(True)
    v0 = st0.v.detach().clone().requires_grad_(True)

    tgt = _make_unsaturated_targets(s, st0.act_state, T=2, sub=3, seed=83)
    # Keep env 0 and env 3 identical so we can verify bit-identical isolation
    tgt[3] = tgt[0]
    tgt = tgt.detach().clone().requires_grad_(True)

    dp = torch.ones((4, 4), device='cuda', dtype=torch.float64)
    dp[2, 1] = float('nan')  # Poison env 2 diff_params
    dp.requires_grad_(True)

    st_in = DiffFlexGraphState(
        x=x0, v=v0, act_state=st0.act_state.clone(), ten_tens=st0.ten_tens.clone(),
        rut=st0.rut.clone(), mem=st0.mem.clone(), spin=st0.spin.clone(), angle=st0.angle.clone(), play=st0.play.clone(),
    )
    x_tr, v_tr, _, _ = s.rollout_diff(st_in, tgt, dp, substeps_per_step=3)
    assert s.last_failed.tolist() == [False, True, True, False]
    assert torch.isfinite(x_tr).all() and torch.isfinite(v_tr).all()

    # Deliberately inject NaN upstream gradient on failed env 1 to confirm backward still isolates!
    grad_x = torch.ones_like(x_tr)
    grad_x[1] = float('nan')
    x_tr.backward(grad_x)

    for g_tens in (x0.grad, v0.grad, tgt.grad, dp.grad):
        assert torch.isfinite(g_tens).all(), 'No NaN/Inf may ever leak into any gradient tensor'
        assert float(g_tens[1].abs().max().item()) == 0.0
        assert float(g_tens[2].abs().max().item()) == 0.0
        assert float((g_tens[0] - g_tens[3]).abs().max().item()) == 0.0
    assert float(dp.grad[0].abs().sum().item()) > 0.0

    # Negative/zero clamped diff_params -> finite forward + exact 0.0 grad on clamped entries
    dp_neg = torch.tensor([[-0.5, 1.0, 0.0, 1.0]] * 4, device='cuda', dtype=torch.float64, requires_grad=True)
    x_neg, _, _, _ = s.rollout_diff(st0, tgt.detach(), dp_neg, substeps_per_step=2)
    assert not bool(s.last_failed.any())
    x_neg.sum().backward()
    assert torch.isfinite(dp_neg.grad).all()
    assert float(dp_neg.grad[:, 0].abs().max().item()) == 0.0
    assert float(dp_neg.grad[:, 2].abs().max().item()) == 0.0

    # Strict input validation (CPU tensor, bad shape, bad dtype, bad substeps, bad dt)
    with pytest.raises(ValueError):
        s.rollout_diff(st0, tgt.detach().cpu(), dp.detach(), substeps_per_step=1)
    with pytest.raises(ValueError):
        s.rollout_diff((st0.x.cpu(), st0.v.cpu()), tgt.detach(), dp.detach(), substeps_per_step=1)
    with pytest.raises(ValueError):
        s.rollout_diff(st0, tgt.detach()[:, :, :1], dp.detach(), substeps_per_step=1)
    with pytest.raises(ValueError):
        s.rollout_diff(st0, tgt.detach(), torch.ones((4, 3), device='cuda', dtype=torch.float64), substeps_per_step=1)
    with pytest.raises(ValueError):
        s.rollout_diff(st0, tgt.detach().float(), dp.detach(), substeps_per_step=1)
    with pytest.raises(ValueError):
        s.rollout_diff(st0, tgt.detach(), dp.detach(), substeps_per_step=0)
    with pytest.raises(ValueError):
        FlexGraphDiffGpuSolver(g, w, batch=0, dt=0.001)
    with pytest.raises(ValueError):
        FlexGraphDiffGpuSolver(g, w, batch=1, dt=0.0)

    # Regression #2: NaN in all 6 auxiliary initial-state buffers (ten_tens, rut, mem, spin, angle, play)
    # + FP32 failed-env isolation (using TendonFinger which has BOTH tendons AND contact sites!)
    g_tf, w_tf = _build_fd_scenario('TendonFinger', 'tendon_soft_gripper')
    for dt_test in (torch.float64, torch.float32):
        B_aux = 8
        s_aux = FlexGraphDiffGpuSolver(g_tf, w_tf, batch=B_aux, dt=0.001, dtype=dt_test)
        st_aux = s_aux.initial_state(settle_steps=2)
        ten_in = st_aux.ten_tens.clone()
        rut_in = st_aux.rut.clone()
        mem_in = st_aux.mem.clone()
        spin_in = st_aux.spin.clone()
        ang_in = st_aux.angle.clone()
        play_in = st_aux.play.clone()
        # Env 0 & 7 stay healthy (identical); envs 1..6 each get a NaN in one aux buffer
        ten_in[1, 0] = float('nan')
        rut_in[2, 0] = float('nan')
        mem_in[3, 0, 1] = float('nan')
        spin_in[4, 0] = float('nan')
        ang_in[5, 0] = float('nan')
        play_in[6, 0] = float('nan')
        x_aux = st_aux.x.clone().requires_grad_(True)
        v_aux = st_aux.v.clone().requires_grad_(True)
        dp_aux = s_aux.default_diff_params(requires_grad=True)
        tgt_aux = _make_unsaturated_targets(s_aux, st_aux.act_state, T=2, sub=2, seed=97)
        tgt_aux[7] = tgt_aux[0]
        tgt_aux = tgt_aux.detach().clone().requires_grad_(True)

        st_in_aux = DiffFlexGraphState(
            x=x_aux, v=v_aux, act_state=st_aux.act_state.clone(),
            ten_tens=ten_in, rut=rut_in, mem=mem_in, spin=spin_in, angle=ang_in, play=play_in,
        )
        xr_a, vr_a, _, fin_a = s_aux.rollout_diff(st_in_aux, tgt_aux, dp_aux, substeps_per_step=2)
        assert s_aux.last_failed.tolist() == [False, True, True, True, True, True, True, False]
        assert torch.isfinite(xr_a).all() and torch.isfinite(vr_a).all()
        assert torch.isfinite(fin_a.ten_tens).all() and torch.isfinite(fin_a.mem).all()

        gx_a = torch.ones_like(xr_a)
        gx_a[1:7] = float('nan')
        xr_a.backward(gx_a)
        for g_t in (x_aux.grad, v_aux.grad, tgt_aux.grad, dp_aux.grad):
            assert torch.isfinite(g_t).all()
            assert float(g_t[1:7].abs().max().item()) == 0.0
            assert float((g_t[0] - g_t[7]).abs().max().item()) == 0.0
        assert float(dp_aux.grad[0].abs().sum().item()) > 0.0


def test_zero_actuator_minimal_graph_differentiates() -> None:
    """Arbitrary graph with N_act=0, N_joints=0, N_tendons=0, N_sites=0 must compile & diff cleanly."""
    n_elem = 4
    L_tot = 0.12
    node_poses = [(L_tot * i / n_elem, 0.0, 0.10, 0.0, 0.0, 0.0, 1.0) for i in range(n_elem + 1)]
    graph = RigidFlexGraph(
        name='minimal_beam_pair',
        bodies=[
            RigidBodySpec(name='anchor', mass_kg=0.1, inertia_diag=(1e-4, 1e-4, 1e-4), rest_pose_7d=(0.0, 0.0, 0.10, 0.0, 0.0, 0.0, 1.0), fixed=True),
            RigidBodySpec(name='tip', mass_kg=0.08, inertia_diag=(8e-5, 8e-5, 8e-5), rest_pose_7d=(L_tot, 0.0, 0.10, 0.0, 0.0, 0.0, 1.0), fixed=False),
        ],
        beams=[
            BeamEdgeSpec(
                name='flex_bar',
                body_a=0,
                body_b=1,
                clamp_a_7d=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
                clamp_b_7d=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
                n_elem=n_elem,
                node_poses_7d=node_poses,
                element_lengths_m=[L_tot / n_elem] * n_elem,
                youngs_modulus_pa=2.5e7,
                density_kg_m3=1200.0,
                width_m=0.012,
                thickness_m=0.004,
            ),
        ],
        joints=[],
        tendons=[],
        contact_sites=[],
        actuators=[],
    )
    world = ComposableSDFWorld(primitives=[HeightFieldSDF()])
    s = FlexGraphDiffGpuSolver(graph, world, batch=1, dt=0.001, dtype=torch.float64)
    assert s.n_actuators == 0 and s.n_joints == 0 and s.n_tendons == 0 and s.n_sites == 0

    st0 = s.initial_state()
    x0 = st0.x.clone().requires_grad_(True)
    v0 = st0.v.clone().requires_grad_(True)
    dp = torch.tensor([[1.15, 0.85, 1.0, 1.0]], device='cuda', dtype=torch.float64, requires_grad=True)
    st_in = DiffFlexGraphState(
        x=x0, v=v0, act_state=st0.act_state, ten_tens=st0.ten_tens,
        rut=st0.rut, mem=st0.mem, spin=st0.spin, angle=st0.angle, play=st0.play,
    )
    x_tr, v_tr, _, _ = s.rollout_diff(st_in, None, dp, substeps_per_step=4, steps=3)
    wx = torch.ones_like(x_tr)
    wv = torch.zeros_like(v_tr)
    (x_tr * wx).sum().backward()

    g_fd = _batched_central_fd(
        graph, world, dt=0.001, sub=4, st0=st_in,
        tgt=torch.zeros((1, 3, 0), device='cuda', dtype=torch.float64),
        dp=dp, wx=wx, wv=wv, target_kind='dp', eps=1e-7,
    )
    for idx in (0, 1):
        an_i = float(dp.grad[0, idx].item())
        fd_i = float(g_fd[0, idx].item())
        assert abs(fd_i) > 1e-6
        assert abs(an_i - fd_i) / abs(fd_i) < 1e-4
    assert float(dp.grad[0, 2].item()) == 0.0
    assert float(dp.grad[0, 3].item()) == 0.0

    # Regression #1: 2D (T, 0) and 1D (0,) act_targets on zero-actuator graph with batch > 1
    s_b4 = FlexGraphDiffGpuSolver(graph, world, batch=4, dt=0.001, dtype=torch.float64)
    st_b4 = s_b4.initial_state()
    dp_b4 = s_b4.default_diff_params(requires_grad=True)
    tgt_2d_zero = torch.empty((3, 0), device='cuda', dtype=torch.float64)
    x_b4, _, act_b4, _ = s_b4.rollout_diff(st_b4, tgt_2d_zero, dp_b4, substeps_per_step=2)
    assert tuple(x_b4.shape) == (4, 3, s_b4.D, 7)
    assert tuple(act_b4.shape) == (4, 3, 0)
    assert not bool(s_b4.last_failed.any())
    x_b4.sum().backward()
    assert torch.isfinite(dp_b4.grad).all() and float(dp_b4.grad[:, :2].abs().sum().item()) > 0.0

    tgt_1d_zero = torch.empty((0,), device='cuda', dtype=torch.float64)
    x_b4_1d, _, act_b4_1d, _ = s_b4.rollout_diff(st_b4, tgt_1d_zero, substeps_per_step=2)
    assert tuple(x_b4_1d.shape) == (4, 1, s_b4.D, 7) and tuple(act_b4_1d.shape) == (4, 1, 0)

    with pytest.raises(ValueError):
        s_b4.rollout_diff(st_b4, torch.zeros((3, 2), device='cuda', dtype=torch.float64), substeps_per_step=2)


# ===========================================================================
# 6. Live RTX 5060 UniversalGpuSysId Recovery (2 Distinct Archetypes)
# ===========================================================================
def test_universal_gpu_sysid_live_rtx5060() -> None:
    # Archetype A: SoftWalker (flexspine_crawler) — all 4 physical params simultaneously!
    g_sw, w_sw = build_archetype('flexspine_crawler')
    dt_sw, T_sw, sub_sw = 0.002, 12, 4
    s_gt_sw = FlexGraphDiffGpuSolver(g_sw, w_sw, batch=1, dt=dt_sw, dtype=torch.float32)
    st0_sw = s_gt_sw.initial_state(settle_steps=10)
    t_sw = torch.arange(T_sw, device='cuda', dtype=torch.float32) * (sub_sw * dt_sw)
    tgt_sw = torch.zeros((1, T_sw, s_gt_sw.n_actuators), device='cuda', dtype=torch.float32)
    for a in range(s_gt_sw.n_actuators):
        lo, hi = g_sw.actuators[a].min_cmd, g_sw.actuators[a].max_cmd
        tgt_sw[0, :, a] = 0.5 * (lo + hi) + 0.35 * (hi - lo) * torch.sin(2.0 * math.pi * 2.5 * t_sw + 0.9 * a)
    true_sw = [1.45, 0.78, 1.35, 0.72]
    with torch.no_grad():
        x_obs_sw, v_obs_sw, a_obs_sw, _ = s_gt_sw.rollout_diff(
            st0_sw, tgt_sw, torch.tensor([true_sw], device='cuda', dtype=torch.float32), substeps_per_step=sub_sw
        )

    sysid_sw = UniversalGpuSysId(
        g_sw, w_sw,
        UniversalSysIdConfig(n_hypotheses=32, max_iters=30, lr=0.30, dt=dt_sw, dtype=torch.float32, early_stop_rmse_mm=0.005),
    )
    # One-step warmup so timed solve measures steady-state GPU optimization
    _ = sysid_sw.identify(tgt_sw[0], x_obs_sw[0], obs_v_traj=v_obs_sw[0], obs_act_traj=a_obs_sw[0], state0=st0_sw, substeps_per_step=sub_sw, max_iters=1)
    res_sw = sysid_sw.identify(tgt_sw[0], x_obs_sw[0], obs_v_traj=v_obs_sw[0], obs_act_traj=a_obs_sw[0], state0=st0_sw, substeps_per_step=sub_sw)

    print(
        f'\n[SysID SoftWalker] {res_sw.elapsed_ms:.1f} ms ({res_sw.iterations} iters, '
        f'{res_sw.elapsed_ms / max(res_sw.iterations, 1):.1f} ms/iter), '
        f'pos_rmse={res_sw.pos_rmse_mm:.4f} mm, rot_rmse={res_sw.rot_rmse_deg:.4f} deg'
    )
    assert res_sw.elapsed_ms > 0.0 and math.isfinite(res_sw.elapsed_ms)
    assert res_sw.pos_rmse_mm < 0.05
    for idx, pname in enumerate(DIFF_PARAM_NAMES):
        est = res_sw.best_params[pname]
        err = abs(est - true_sw[idx]) / true_sw[idx]
        print(f'  {pname:18s}: true={true_sw[idx]:.3f} est={est:.4f} rel_err={err * 100:.2f}%')
        assert err < 0.05, f'SoftWalker SysID {pname}: true={true_sw[idx]} est={est} err={err:.3f}'

    # Archetype B: TendonFinger (tendon_soft_gripper + contact sphere) — all 4 physical params simultaneously!
    g_tf, w_tf = _build_fd_scenario('TendonFinger', 'tendon_soft_gripper')
    dt_tf, T_tf, sub_tf = 0.001, 14, 5
    s_gt_tf = FlexGraphDiffGpuSolver(g_tf, w_tf, batch=1, dt=dt_tf, dtype=torch.float32)
    st0_tf = s_gt_tf.initial_state(settle_steps=5)
    t_tf = torch.arange(T_tf, device='cuda', dtype=torch.float32)
    tgt_tf = torch.zeros((1, T_tf, s_gt_tf.n_actuators), device='cuda', dtype=torch.float32)
    tgt_tf[0, :, 0] = -0.025 * torch.sin(0.28 * t_tf)
    for a in range(1, s_gt_tf.n_actuators):
        tgt_tf[0, :, a] = 0.004 + 0.008 * (t_tf / max(T_tf - 1, 1)) * (0.8 + 0.2 * a)
    true_tf = [0.68, 1.32, 1.55, 1.40]
    with torch.no_grad():
        x_obs_tf, v_obs_tf, a_obs_tf, _ = s_gt_tf.rollout_diff(
            st0_tf, tgt_tf, torch.tensor([true_tf], device='cuda', dtype=torch.float32), substeps_per_step=sub_tf
        )

    sysid_tf = UniversalGpuSysId(
        g_tf, w_tf,
        UniversalSysIdConfig(n_hypotheses=32, max_iters=35, lr=0.28, dt=dt_tf, dtype=torch.float32, early_stop_rmse_mm=0.005),
    )
    _ = sysid_tf.identify(tgt_tf[0], x_obs_tf[0], obs_v_traj=v_obs_tf[0], obs_act_traj=a_obs_tf[0], state0=st0_tf, substeps_per_step=sub_tf, max_iters=1)
    res_tf = sysid_tf.identify(tgt_tf[0], x_obs_tf[0], obs_v_traj=v_obs_tf[0], obs_act_traj=a_obs_tf[0], state0=st0_tf, substeps_per_step=sub_tf)

    print(
        f'\n[SysID TendonFinger] {res_tf.elapsed_ms:.1f} ms ({res_tf.iterations} iters, '
        f'{res_tf.elapsed_ms / max(res_tf.iterations, 1):.1f} ms/iter), '
        f'pos_rmse={res_tf.pos_rmse_mm:.4f} mm, rot_rmse={res_tf.rot_rmse_deg:.4f} deg'
    )
    assert res_tf.elapsed_ms > 0.0 and math.isfinite(res_tf.elapsed_ms)
    assert res_tf.pos_rmse_mm < 0.05
    for idx, pname in enumerate(DIFF_PARAM_NAMES):
        est = res_tf.best_params[pname]
        err = abs(est - true_tf[idx]) / true_tf[idx]
        print(f'  {pname:18s}: true={true_tf[idx]:.3f} est={est:.4f} rel_err={err * 100:.2f}%')
        assert err < 0.05, f'TendonFinger SysID {pname}: true={true_tf[idx]} est={est} err={err:.3f}'


# ===========================================================================
# 7. Live RTX 5060 UniversalShacTrainer Smoke Training (TendonFinger + SoftWalker)
# ===========================================================================
def test_universal_shac_trainer_tendon_finger_and_soft_walker() -> None:
    # 1. TendonFinger tip-reaching via direct physics gradients
    g_tf, w_tf = build_archetype('tendon_soft_gripper')
    tr_tf = UniversalShacTrainer(
        g_tf,
        w_tf,
        UniversalShacConfig(
            batch_size=16,
            horizon=6,
            substeps_per_step=6,
            dt=0.002,
            iterations=22,
            episode_steps=36,
            settle_steps=10,
            actor_lr=5e-3,
            critic_lr=5e-3,
            hidden_dim=96,
            seed=42,
        ),
    )
    res_tf = tr_tf.train()
    print(
        f'\n[SHAC TendonFinger] task={res_tf.task} eval_tip: '
        f'{res_tf.initial_eval_tip_error_mm:.2f} -> {res_tf.final_eval_tip_error_mm:.2f} mm '
        f'(best_train={res_tf.best_tip_error_mm:.2f} mm), nan={res_tf.nan_count}, elapsed={res_tf.elapsed_s:.2f}s'
    )
    assert res_tf.task == 'tip_reach'
    assert res_tf.nan_count == 0
    assert math.isfinite(res_tf.final_eval_tip_error_mm)
    assert res_tf.final_eval_tip_error_mm < 0.72 * res_tf.initial_eval_tip_error_mm
    assert res_tf.best_tip_error_mm < 0.65 * res_tf.initial_eval_tip_error_mm

    # 2. SoftWalker forward locomotion via direct physics gradients
    g_sw, w_sw = build_archetype('flexspine_crawler')
    tr_sw = UniversalShacTrainer(
        g_sw,
        w_sw,
        UniversalShacConfig(
            batch_size=16,
            horizon=6,
            substeps_per_step=6,
            dt=0.002,
            iterations=20,
            episode_steps=60,
            settle_steps=20,
            gait_freq_hz=2.0,
            actor_lr=4e-3,
            critic_lr=4e-3,
            hidden_dim=96,
            seed=42,
        ),
    )
    res_sw = tr_sw.train()
    print(
        f'\n[SHAC SoftWalker] task={res_sw.task} eval_speed: '
        f'{res_sw.initial_eval_speed_mm_s:.2f} -> {res_sw.final_eval_speed_mm_s:.2f} mm/s '
        f'(best_train={res_sw.best_speed_mm_s:.2f} mm/s), nan={res_sw.nan_count}, elapsed={res_sw.elapsed_s:.2f}s'
    )
    assert res_sw.task == 'locomotion'
    assert res_sw.nan_count == 0
    assert math.isfinite(res_sw.final_eval_speed_mm_s)
    assert res_sw.final_eval_speed_mm_s > res_sw.initial_eval_speed_mm_s + 8.0
    assert res_sw.final_eval_speed_mm_s > 10.0
