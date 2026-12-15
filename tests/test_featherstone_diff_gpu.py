"""Verification suite for Track 2: Differentiable Generalized-Coordinate Featherstone NVRTC Engine.

Covers:
  1. Exact FP64 forward parity vs ``FeatherstoneRefSolver`` (and ``FeatherstoneGpuSolver`` when
     present) on Go2 rigid quadruped (18 DoF) & Humanoid (18/24 DoF) at ``dt = 4-5 ms``, including
     flat floor, sloped terrain, and box-stair contact + differentiable ``fk_diff`` parity.
  2. Batched central finite-difference gradient verification (``cos > 0.999``, tight rel err) on
     BOTH Go2 rigid quadruped AND Humanoid in ground contact w.r.t.:
       - ``act_targets [B, T, n_act]``
       - ``q0 [B, n_q]``
       - ``qd0 [B, n_v]``
       - ALL 4 physical SysID scales ``(mass_scale, mu_scale, kp_scale, kd_scale)`` individually
     tested with both exact hard Coulomb cone (``soft_cone_eps=0.0``) and smooth cone
     (``soft_cone_eps=0.05``), plus active joint-limit and prismatic/fixed-base tree checks.
  3. Chained ``step_diff`` vs fused ``rollout_diff`` bit-parity and FP32 fast-mode gradient parity.
  4. QA safety: monotonic ``_const_uid``, full-horizon failed-env zero-grad isolation (NaNs in
     ``q0/qd0/act_targets/diff_params`` + NaN upstream grads), negative/zero param clamping,
     strict input validation, and zero-actuator passive articulated tree.
  5. Live RTX 5060 millisecond GPU SysID recovery on Go2 rigid quadruped (all 4 params:
     ``mass_scale, mu_scale, kp_scale, kd_scale``).
  6. Live RTX 5060 first-order analytic-gradient SHAC smoke optimization on Go2 (forward-velocity
     & height-tracking improvement in seconds, 0 NaNs).
"""
from __future__ import annotations

import gc
import math
import time

import pytest
import torch

from flexgraph.featherstone import (
    CapsuleColliderSpec,
    FeatherstoneDiffGpuSolver,
    FeatherstoneRefSolver,
    build_go2_rigid_quadruped_graph,
    build_rigid_humanoid_graph,
    compile_articulation_tree,
    is_featherstone_diff_gpu_available,
)
from flexgraph.featherstone.diff_gpu import (
    DiffFeatherstoneState,
    FEATHERSTONE_DIFF_PARAM_NAMES,
    FeatherstoneGpuSysId,
    FeatherstoneShacConfig,
    FeatherstoneShacDemo,
    FeatherstoneSysIdConfig,
)
from flexgraph.graph import (
    ActuatorMeta,
    JointEdgeSpec,
    RigidBodySpec,
    RigidFlexGraph,
)
from flexgraph.sdf_world import BoxObstacleSDF, ComposableSDFWorld, HeightFieldSDF

try:
    from flexgraph.featherstone import FeatherstoneGpuSolver  # type: ignore[attr-defined]
except ImportError:
    FeatherstoneGpuSolver = None

pytestmark = pytest.mark.skipif(
    not is_featherstone_diff_gpu_available(),
    reason='CUDA GPU + NVRTC runtime required for FeatherstoneDiffGpuSolver tests',
)


@pytest.fixture(autouse=True)
def _release_cuda_cache_after_test():
    yield
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _batched_central_fd(
    graph: RigidFlexGraph,
    world: ComposableSDFWorld,
    *,
    dt: float,
    sub: int,
    st0: DiffFeatherstoneState,
    tgt: torch.Tensor,
    dp: torch.Tensor,
    wq: torch.Tensor,
    wqd: torch.Tensor,
    target_kind: str,
    eps: float = 1e-7,
    pgs_iters: int = 8,
    soft_cone_eps: float = 0.0,
    max_baumgarte_vel: float = 2.0,
) -> torch.Tensor:
    """Compute central finite differences for all K entries of ``target_kind`` in ONE GPU launch."""
    tensor_map = {'tgt': tgt, 'dp': dp, 'q0': st0.q, 'qd0': st0.qd}
    base = tensor_map[target_kind].detach()
    flat = base.reshape(-1)
    K = int(flat.numel())
    B_fd = 2 * K
    s_fd = FeatherstoneDiffGpuSolver(
        graph,
        world,
        batch=B_fd,
        dt=dt,
        pgs_iters=pgs_iters,
        soft_cone_eps=soft_cone_eps,
        max_baumgarte_vel=max_baumgarte_vel,
        dtype=torch.float64,
    )

    st_b = st0.detach().expand_batch(B_fd)
    tgt_b = tgt.detach().expand(B_fd, -1, -1).contiguous()
    dp_b = dp.detach().expand(B_fd, -1).contiguous()

    eye = torch.eye(K, device=base.device, dtype=torch.float64) * eps
    pert = torch.cat((flat[None, :] + eye, flat[None, :] - eye), dim=0)  # [2K, K]

    if target_kind == 'tgt':
        tgt_b = pert.reshape(B_fd, *tgt.shape[1:]).contiguous()
    elif target_kind == 'dp':
        dp_b = pert.reshape(B_fd, 4).contiguous()
    elif target_kind == 'q0':
        st_b = DiffFeatherstoneState(q=pert.reshape(B_fd, st0.q.size(1)).contiguous(), qd=st_b.qd)
    elif target_kind == 'qd0':
        st_b = DiffFeatherstoneState(q=st_b.q, qd=pert.reshape(B_fd, st0.qd.size(1)).contiguous())
    else:
        raise ValueError(target_kind)

    with torch.no_grad():
        q_tr, qd_tr, _ = s_fd.rollout_diff(st_b, tgt_b, dp_b, substeps_per_step=sub)
        losses = (q_tr * wq).sum(dim=(1, 2)) + (qd_tr * wqd).sum(dim=(1, 2))
    g_fd = (losses[:K] - losses[K:]) / (2.0 * eps)
    return g_fd.reshape_as(base)


# ===========================================================================
# 1. Exact FP64 Forward Parity vs FeatherstoneRefSolver (& FeatherstoneGpuSolver)
# ===========================================================================
@pytest.mark.parametrize(
    'label,builder,dt,world_kind',
    [
        ('Go2_flat_5ms', lambda: build_go2_rigid_quadruped_graph(z_clearance_m=0.015), 0.005, 'flat'),
        ('Go2_stairs_4ms', lambda: build_go2_rigid_quadruped_graph(z_clearance_m=0.01), 0.004, 'stairs'),
        ('Humanoid12_flat_5ms', lambda: build_rigid_humanoid_graph(include_arms=False, z_clearance_m=0.01), 0.005, 'flat'),
        ('Humanoid18_slope_5ms', lambda: build_rigid_humanoid_graph(include_arms=True, z_clearance_m=0.01), 0.005, 'slope'),
    ],
)
def test_forward_parity_vs_ref_and_gpu_fp64(label: str, builder, dt: float, world_kind: str) -> None:
    g = builder()
    if world_kind == 'flat':
        w = ComposableSDFWorld(primitives=[HeightFieldSDF()])
    elif world_kind == 'slope':
        w = ComposableSDFWorld(primitives=[HeightFieldSDF(slope_x=0.12, slope_y=-0.05)])
    else:
        w = ComposableSDFWorld(
            primitives=[
                HeightFieldSDF(),
                BoxObstacleSDF(center=(0.18, 0.0, 0.03), half_extents=(0.16, 0.40, 0.03), mat_id=0),
            ]
        )

    T, sub = 4, 4
    ref = FeatherstoneRefSolver(g, w, dt=dt, pgs_iters=8, device='cpu', dtype=torch.float64)
    diff = FeatherstoneDiffGpuSolver(g, w, batch=2, dt=dt, pgs_iters=8, dtype=torch.float64)

    gen = torch.Generator(device='cpu').manual_seed(17)
    tgt_cpu = ref.act_target[None, :].repeat(T, 1) + 0.12 * torch.randn((T, diff.n_act), generator=gen, dtype=torch.float64)
    tgt_gpu = tgt_cpu[None, :, :].expand(2, -1, -1).to(device='cuda', dtype=torch.float64).contiguous()

    dp_vals = (1.07, 0.92, 1.11, 0.89)
    ref.mass_scale, ref.mu_scale, ref.kp_scale, ref.kd_scale = dp_vals
    dp_gpu = torch.tensor([dp_vals, dp_vals], device='cuda', dtype=torch.float64)

    ref_q_list, ref_qd_list = [], []
    for tc in range(T):
        ref.step(tgt_cpu[tc], steps=sub)
        ref_q_list.append(ref.q.clone())
        ref_qd_list.append(ref.qd.clone())
    ref_q = torch.stack(ref_q_list, dim=0)
    ref_qd = torch.stack(ref_qd_list, dim=0)

    with torch.no_grad():
        st0 = diff.initial_state()
        q_tr, qd_tr, fin = diff.rollout_diff(st0, tgt_gpu, dp_gpu, substeps_per_step=sub)
        x_fk, v_fk = diff.fk_diff(fin.q[:1], fin.qd[:1])

    q_err = float((q_tr[0].cpu() - ref_q).abs().max().item())
    qd_err = float((qd_tr[0].cpu() - ref_qd).abs().max().item())
    fk_x_err = float((x_fk[0].cpu() - ref.x).abs().max().item())
    fk_v_err = float((v_fk[0].cpu() - ref.v).abs().max().item())

    gpu_msg = ''
    if FeatherstoneGpuSolver is not None:
        gpu = FeatherstoneGpuSolver(g, w, batch=2, dt=dt, pgs_iters=8, dtype=torch.float64)
        gpu.reset()
        gpu.apply_domain_rand(
            torch.ones((2,), device='cuda', dtype=torch.bool),
            mass_scale=dp_gpu[:, 0],
            mu_scale=dp_gpu[:, 1],
            kp_scale=dp_gpu[:, 2],
            kd_scale=dp_gpu[:, 3],
        )
        gpu_q_list = []
        for tc in range(T):
            gpu.step(tgt_gpu[:, tc, :], steps=sub)
            gpu_q_list.append(gpu.q.clone())
        gpu_q = torch.stack(gpu_q_list, dim=1)
        gpu_err = float((q_tr - gpu_q).abs().max().item())
        gpu_msg = f' vs_gpu={gpu_err:.2e}'
        assert gpu_err < 1e-10, f'{label}: diff vs FeatherstoneGpuSolver err={gpu_err:.3e}'

    print(
        f'\n[Parity FP64] {label:21s}: q_err={q_err:.2e} qd_err={qd_err:.2e} '
        f'fk_x={fk_x_err:.2e} fk_v={fk_v_err:.2e}{gpu_msg}'
    )
    assert not bool(diff.last_failed.any())
    assert q_err < 1e-10
    assert qd_err < 1e-10
    assert fk_x_err < 1e-11
    assert fk_v_err < 1e-11


# ===========================================================================
# 2. Central FD Gradient Verification (Go2 18-DoF & Humanoid 18-DoF in Contact)
# ===========================================================================
@pytest.mark.parametrize(
    'label,builder,soft_cone_eps',
    [
        ('Go2_hard_cone', lambda: build_go2_rigid_quadruped_graph(foot_mu=0.55), 0.0),
        ('Go2_soft_cone', lambda: build_go2_rigid_quadruped_graph(foot_mu=0.70), 0.04),
        ('Humanoid_hard_cone', lambda: build_rigid_humanoid_graph(include_arms=False, foot_mu=0.55), 0.0),
        ('Humanoid_soft_cone', lambda: build_rigid_humanoid_graph(include_arms=False, foot_mu=0.70), 0.04),
    ],
)
def test_central_fd_gradients_go2_and_humanoid_in_contact(
    label: str, builder, soft_cone_eps: float
) -> None:
    g = builder()
    # Slight slope + lateral slip velocity excites active ground contact + friction cone + all 4 SysID scales
    w = ComposableSDFWorld(primitives=[HeightFieldSDF(slope_x=0.06, slope_y=0.03)])
    dt, T, sub = 0.005, 3, 2

    s = FeatherstoneDiffGpuSolver(
        g, w, batch=1, dt=dt, pgs_iters=8, soft_cone_eps=soft_cone_eps, dtype=torch.float64
    )
    # Settle cleanly onto ground first so feet are firmly in active ground contact
    st_base = s.initial_state(settle_steps=6)

    torch.manual_seed(29)
    qd_init = st_base.qd.detach().clone()
    # Excite sliding tangential ground contact (ensures strong non-zero mu_scale derivative even for hard cone!)
    qd_init[:, 3] += 0.90   # body-frame forward vx
    qd_init[:, 4] += 0.65   # body-frame lateral vy
    qd_init[:, 0:3] += 0.08 * torch.randn_like(qd_init[:, 0:3])
    qd_init[:, 6:] += 0.15 * torch.randn_like(qd_init[:, 6:])

    q0 = st_base.q.detach().clone().requires_grad_(True)
    qd0 = qd_init.detach().clone().requires_grad_(True)
    # Smooth unsaturated targets around default posture
    tgt_base = s.act_default[None, None, :].repeat(1, T, 1)
    tgt_base = tgt_base + 0.14 * torch.randn((1, T, s.n_act), device='cuda', dtype=torch.float64)
    tgt = tgt_base.detach().clone().requires_grad_(True)
    dp = torch.tensor([[1.08, 0.92, 1.07, 0.94]], device='cuda', dtype=torch.float64, requires_grad=True)

    st0 = DiffFeatherstoneState(q=q0, qd=qd0)
    q_tr, qd_tr, _ = s.rollout_diff(st0, tgt, dp, substeps_per_step=sub)
    assert not bool(s.last_failed.any())

    torch.manual_seed(43)
    wq = torch.randn_like(q_tr)
    wqd = torch.randn_like(qd_tr)
    loss = (q_tr * wq).sum() + (qd_tr * wqd).sum()
    loss.backward()

    eps_map = {'tgt': 1e-6, 'dp': 1e-6, 'q0': 1e-7, 'qd0': 1e-6}
    results: dict[str, tuple[float, float]] = {}
    dp_comp_rels: dict[str, float] = {}
    for kind, tensor in (('tgt', tgt), ('dp', dp), ('q0', q0), ('qd0', qd0)):
        g_an = tensor.grad.detach().reshape(-1)
        g_fd = _batched_central_fd(
            g, w, dt=dt, sub=sub, st0=st0, tgt=tgt, dp=dp, wq=wq, wqd=wqd,
            target_kind=kind, eps=eps_map[kind], pgs_iters=8, soft_cone_eps=soft_cone_eps,
        ).reshape(-1)
        assert torch.isfinite(g_an).all()
        rel = float((g_an - g_fd).norm() / (g_fd.norm() + 1e-30))
        cos = float(torch.nn.functional.cosine_similarity(g_an.unsqueeze(0), g_fd.unsqueeze(0)).item())
        results[kind] = (cos, rel)

        if kind == 'dp':
            for idx, pname in enumerate(FEATHERSTONE_DIFF_PARAM_NAMES):
                an_i = float(g_an[idx].item())
                fd_i = float(g_fd[idx].item())
                assert abs(fd_i) > 1e-5, f'{label} {pname} FD grad unexpectedly small ({fd_i:.3e})'
                comp_rel = abs(an_i - fd_i) / abs(fd_i)
                dp_comp_rels[pname] = comp_rel
                assert comp_rel < 5e-4, f'{label} {pname}: an={an_i:.6e} fd={fd_i:.6e} rel={comp_rel:.3e}'

        assert cos > 0.999, f'{label} {kind}: cos={cos:.9f} rel={rel:.3e}'
        assert rel < 5e-4, f'{label} {kind}: rel={rel:.3e} cos={cos:.9f}'

    print(
        f'\n[FD FP64] {label:19s} | '
        f'tgt cos={results["tgt"][0]:.9f} rel={results["tgt"][1]:.2e} | '
        f'dp cos={results["dp"][0]:.9f} '
        f'(m={dp_comp_rels["mass_scale"]:.1e}, mu={dp_comp_rels["mu_scale"]:.1e}, '
        f'kp={dp_comp_rels["kp_scale"]:.1e}, kd={dp_comp_rels["kd_scale"]:.1e}) | '
        f'q0 cos={results["q0"][0]:.9f} rel={results["q0"][1]:.2e} | '
        f'qd0 cos={results["qd0"][0]:.9f} rel={results["qd0"][1]:.2e}'
    )


def test_fd_joint_limits_torque_saturation_and_prismatic_fixed_base() -> None:
    """Verify exact FD gradients through active unilateral joint limits, torque saturation, and prismatic joints."""
    # Fixed-base 2-link arm: prismatic + revolute with tight limits & low tau_max
    graph = RigidFlexGraph(
        name='fixed_base_pris_rev',
        bodies=[
            RigidBodySpec(
                name='base', mass_kg=2.0, inertia_diag=(0.01, 0.01, 0.01),
                rest_pose_7d=(0.0, 0.0, 0.50, 0.0, 0.0, 0.0, 1.0), fixed=True,
            ),
            RigidBodySpec(
                name='slider', mass_kg=0.8, inertia_diag=(0.005, 0.005, 0.005),
                rest_pose_7d=(0.0, 0.0, 0.50, 0.0, 0.0, 0.0, 1.0), fixed=False,
            ),
            RigidBodySpec(
                name='pendulum', mass_kg=0.6, inertia_diag=(0.004, 0.004, 0.002),
                rest_pose_7d=(0.0, 0.0, 0.30, 0.0, 0.0, 0.0, 1.0), fixed=False,
                com_local=(0.0, 0.0, -0.15),
            ),
        ],
        beams=[],
        joints=[
            JointEdgeSpec(
                name='pris_j', body_a=0, body_b=1, joint_type='prismatic',
                anchor_a=(0.0, 0.0, 0.0), axis_local=(0.0, 0.0, 1.0),
                actuator_idx=0, kp=40.0, kd=1.5, tau_max=6.0, omega_max=4.0,
                limits=(-0.05, 0.05), implicit_coupling=True,
            ),
            JointEdgeSpec(
                name='rev_j', body_a=1, body_b=2, joint_type='revolute',
                anchor_a=(0.0, 0.0, 0.0), axis_local=(0.0, 1.0, 0.0),
                actuator_idx=1, kp=30.0, kd=1.0, tau_max=4.0, omega_max=5.0,
                limits=(-0.3, 0.3), implicit_coupling=True,
            ),
        ],
        actuators=[
            # ActuatorMeta minimal fields
            __import__('flexgraph.graph', fromlist=['ActuatorMeta']).ActuatorMeta(
                name='pris_j', act_type='joint', segment_norm=0.2, side=0.0, min_cmd=-0.2, max_cmd=0.2
            ),
            __import__('flexgraph.graph', fromlist=['ActuatorMeta']).ActuatorMeta(
                name='rev_j', act_type='joint', segment_norm=0.6, side=0.0, min_cmd=-1.0, max_cmd=1.0
            ),
        ],
    )
    world = ComposableSDFWorld(primitives=[HeightFieldSDF()])
    dt, T, sub = 0.005, 3, 2
    s = FeatherstoneDiffGpuSolver(graph, world, batch=1, dt=dt, pgs_iters=8, dtype=torch.float64)

    # Start near upper limit on slider (active limit!) and trigger saturation on revolute joint
    q0 = torch.tensor([[0.055, 0.20]], device='cuda', dtype=torch.float64, requires_grad=True)
    qd0 = torch.tensor([[0.60, 1.80]], device='cuda', dtype=torch.float64, requires_grad=True)
    tgt = torch.tensor([[[0.02, 0.90], [0.01, 0.85], [0.03, 0.25]]], device='cuda', dtype=torch.float64, requires_grad=True)
    dp = torch.tensor([[1.10, 1.00, 0.95, 1.05]], device='cuda', dtype=torch.float64, requires_grad=True)
    st0 = DiffFeatherstoneState(q=q0, qd=qd0)

    q_tr, qd_tr, _ = s.rollout_diff(st0, tgt, dp, substeps_per_step=sub)
    torch.manual_seed(91)
    wq, wqd = torch.randn_like(q_tr), torch.randn_like(qd_tr)
    ((q_tr * wq).sum() + (qd_tr * wqd).sum()).backward()

    for kind, tensor, eps in (('q0', q0, 1e-7), ('qd0', qd0, 1e-6), ('tgt', tgt, 1e-6), ('dp', dp, 1e-6)):
        g_an = tensor.grad.detach().reshape(-1)
        g_fd = _batched_central_fd(
            graph, world, dt=dt, sub=sub, st0=st0, tgt=tgt, dp=dp, wq=wq, wqd=wqd, target_kind=kind, eps=eps
        ).reshape(-1)
        rel = float((g_an - g_fd).norm() / (g_fd.norm() + 1e-30))
        cos = float(torch.nn.functional.cosine_similarity(g_an.unsqueeze(0), g_fd.unsqueeze(0)).item())
        assert cos > 0.999 and rel < 5e-4, f'PrisRevLimit {kind}: cos={cos:.9f} rel={rel:.3e}'


# ===========================================================================
# 3. Chained step_diff Parity & FP32 Fast-Mode Gradients
# ===========================================================================
def test_chained_step_diff_and_fp32_fast_mode() -> None:
    g = build_go2_rigid_quadruped_graph()
    w = ComposableSDFWorld(primitives=[HeightFieldSDF()])
    B, T, sub, dt = 8, 4, 4, 0.005

    s64 = FeatherstoneDiffGpuSolver(g, w, batch=B, dt=dt, dtype=torch.float64)
    s32 = FeatherstoneDiffGpuSolver(g, w, batch=B, dt=dt, dtype=torch.float32)

    st64 = s64.initial_state(settle_steps=4)
    torch.manual_seed(55)
    qd_pert = st64.qd.clone()
    qd_pert[:, 3] += 0.70
    st64 = DiffFeatherstoneState(q=st64.q.clone(), qd=qd_pert)
    tgt_base = s64.act_default[None, None, :].repeat(B, T, 1) + 0.12 * torch.randn(
        (B, T, s64.n_act), device='cuda', dtype=torch.float64
    )
    dp_base = torch.tensor([[1.05, 0.92, 1.06, 0.95]] * B, device='cuda', dtype=torch.float64)

    wq64 = torch.randn((B, s64.n_q), device='cuda', dtype=torch.float64)
    wqd64 = torch.randn((B, s64.n_v), device='cuda', dtype=torch.float64)

    # A. Fused rollout_diff vs chained step_diff bit-parity
    q1 = st64.q.clone().requires_grad_(True)
    qd1 = st64.qd.clone().requires_grad_(True)
    t1 = tgt_base.clone().requires_grad_(True)
    d1 = dp_base.clone().requires_grad_(True)
    _, _, fin1 = s64.rollout_diff((q1, qd1), t1, d1, substeps_per_step=sub)
    ((fin1.q * wq64).sum() + (fin1.qd * wqd64).sum()).backward()

    q2 = st64.q.clone().requires_grad_(True)
    qd2 = st64.qd.clone().requires_grad_(True)
    t2 = tgt_base.clone().requires_grad_(True)
    d2 = dp_base.clone().requires_grad_(True)
    cur = DiffFeatherstoneState(q=q2, qd=qd2)
    for tc in range(T):
        cur = s64.step_diff(cur, t2[:, tc, :], d2, substeps=sub)
    ((cur.q * wq64).sum() + (cur.qd * wqd64).sum()).backward()

    assert float((fin1.q - cur.q).abs().max().item()) < 1e-13
    assert float((fin1.qd - cur.qd).abs().max().item()) < 1e-13
    assert float((q1.grad - q2.grad).abs().max().item()) < 1e-11
    assert float((qd1.grad - qd2.grad).abs().max().item()) < 1e-11
    assert float((t1.grad - t2.grad).abs().max().item()) < 1e-11
    assert float((d1.grad - d2.grad).abs().max().item()) < 1e-11

    # B. FP32 fast-mode forward & gradient parity vs FP64
    q32 = st64.q.float().detach().clone().requires_grad_(True)
    qd32 = st64.qd.float().detach().clone().requires_grad_(True)
    t32 = tgt_base.float().detach().clone().requires_grad_(True)
    d32 = dp_base.float().detach().clone().requires_grad_(True)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _, _, fin32 = s32.rollout_diff((q32, qd32), t32, d32, substeps_per_step=sub)
    ((fin32.q * wq64.float()).sum() + (fin32.qd * wqd64.float()).sum()).backward()
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    q_diff = float((fin32.q.double() - fin1.q).abs().max().item())
    cos_t = float(torch.nn.functional.cosine_similarity(t32.grad.double().reshape(1, -1), t1.grad.reshape(1, -1)).item())
    cos_d = float(torch.nn.functional.cosine_similarity(d32.grad.double().reshape(1, -1), d1.grad.reshape(1, -1)).item())
    print(f'\n[FP32 Fast] Go2 B={B} {T*sub}sub: {elapsed_ms:.2f} ms, q_diff={q_diff:.2e}, cos_tgt={cos_t:.6f}, cos_dp={cos_d:.6f}')
    assert q_diff < 1e-4
    assert cos_t > 0.999
    assert cos_d > 0.999


# ===========================================================================
# 4. QA Safety: Monotonic UIDs, Failed-Env Isolation, Clamping, Validation
# ===========================================================================
def test_failed_env_isolation_clamping_and_validation() -> None:
    g = build_go2_rigid_quadruped_graph()
    w = ComposableSDFWorld(primitives=[HeightFieldSDF()])

    s_a = FeatherstoneDiffGpuSolver(g, w, batch=4, dt=0.005, dtype=torch.float64)
    uid_a = s_a._const_uid
    del s_a
    gc.collect()
    s = FeatherstoneDiffGpuSolver(g, w, batch=4, dt=0.005, dtype=torch.float64)
    assert s._const_uid > uid_a, 'Monotonic _const_uid must strictly increase across solver instances'

    for dt_t in (torch.float64, torch.float32):
        s_iso = FeatherstoneDiffGpuSolver(g, w, batch=6, dt=0.005, dtype=dt_t)
        st0 = s_iso.initial_state(settle_steps=4)
        q0 = st0.q.detach().clone()
        qd0 = st0.qd.detach().clone()
        tgt = s_iso.act_default[None, None, :].repeat(6, 2, 1)
        dp = s_iso.default_diff_params()

        # Poison env 1 (q0), env 2 (qd0), env 3 (act_targets), env 4 (diff_params); keep env 0 & 5 identical
        q0[1, 0] = float('nan')
        qd0[2, 3] = float('inf')
        tgt[3, 1, 2] = float('nan')
        dp[4, 0] = float('nan')

        q0.requires_grad_(True)
        qd0.requires_grad_(True)
        tgt.requires_grad_(True)
        dp.requires_grad_(True)

        q_tr, qd_tr, _ = s_iso.rollout_diff((q0, qd0), tgt, dp, substeps_per_step=3)
        assert s_iso.last_failed.tolist() == [False, True, True, True, True, False]
        assert torch.isfinite(q_tr).all() and torch.isfinite(qd_tr).all()

        # Inject NaN upstream gradients on failed envs to verify zero leakage!
        grad_q = torch.ones_like(q_tr)
        grad_q[1:5] = float('nan')
        q_tr.backward(grad_q)

        for g_tens in (q0.grad, qd0.grad, tgt.grad, dp.grad):
            assert torch.isfinite(g_tens).all()
            assert float(g_tens[1:5].abs().max().item()) == 0.0
            assert float((g_tens[0] - g_tens[5]).abs().max().item()) == 0.0
        assert float(dp.grad[0].abs().sum().item()) > 0.0

    # Negative/zero clamped diff_params -> finite forward + exact 0.0 grad on clamped entries
    st_c = s.initial_state(settle_steps=3)
    dp_neg = torch.tensor([[-0.5, 0.0, 1.0, 1.0]] * 4, device='cuda', dtype=torch.float64, requires_grad=True)
    q_neg, _, _ = s.rollout_diff(st_c, None, dp_neg, substeps_per_step=2, steps=2)
    assert not bool(s.last_failed.any())
    q_neg.sum().backward()
    assert torch.isfinite(dp_neg.grad).all()
    assert float(dp_neg.grad[:, 0].abs().max().item()) == 0.0
    assert float(dp_neg.grad[:, 1].abs().max().item()) == 0.0

    # Strict input validation
    with pytest.raises(ValueError):
        s.rollout_diff((st_c.q.cpu(), st_c.qd.cpu()), None, substeps_per_step=1)
    with pytest.raises(ValueError):
        s.rollout_diff(st_c, torch.zeros((4, 2, 1), device='cuda', dtype=torch.float64))
    with pytest.raises(ValueError):
        s.rollout_diff(st_c, None, torch.ones((4, 3), device='cuda', dtype=torch.float64))
    with pytest.raises(ValueError):
        s.rollout_diff(st_c, None, st_c.q.new_ones((4, 4), dtype=torch.float32))
    with pytest.raises(ValueError):
        s.rollout_diff(st_c, None, substeps_per_step=0)
    with pytest.raises(ValueError):
        FeatherstoneDiffGpuSolver(g, w, batch=0, dt=0.005)
    with pytest.raises(ValueError):
        FeatherstoneDiffGpuSolver(g, w, batch=1, dt=0.0)

    # Passive zero-actuator articulated tree compiles & differentiates cleanly
    passive_g = RigidFlexGraph(
        name='passive_double_pend',
        bodies=[
            RigidBodySpec(
                name='anchor', mass_kg=1.0, inertia_diag=(0.01, 0.01, 0.01),
                rest_pose_7d=(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), fixed=True,
            ),
            RigidBodySpec(
                name='link1', mass_kg=0.5, inertia_diag=(0.005, 0.005, 0.005),
                rest_pose_7d=(0.2, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), fixed=False,
                com_local=(0.15, 0.0, 0.0),
            ),
        ],
        beams=[],
        joints=[
            JointEdgeSpec(
                name='hinge', body_a=0, body_b=1, joint_type='revolute',
                anchor_a=(0.0, 0.0, 0.0), axis_local=(0.0, 1.0, 0.0),
                actuator_idx=-1, kp=0.0, kd=0.2, implicit_coupling=True,
            ),
        ],
        actuators=[],
    )
    sp = FeatherstoneDiffGpuSolver(passive_g, w, batch=2, dt=0.005, dtype=torch.float64)
    assert sp.n_act == 0
    dp_p = sp.default_diff_params(requires_grad=True)
    qp_tr, _, _ = sp.rollout_diff(None, None, dp_p, substeps_per_step=3, steps=2)
    qp_tr.sum().backward()
    assert torch.isfinite(dp_p.grad).all() and float(dp_p.grad[:, 0].abs().sum().item()) > 0.0


# ===========================================================================
# 5. Live RTX 5060 Millisecond GPU SysID Recovery on Go2 Rigid Quadruped
# ===========================================================================
def test_go2_millisecond_gpu_sysid_live_rtx5060() -> None:
    g = build_go2_rigid_quadruped_graph(foot_mu=0.65)
    w = ComposableSDFWorld(primitives=[HeightFieldSDF()])
    dt, T, sub = 0.005, 16, 2

    # Generate ground-truth Go2 trajectory with perturbed (mass, mu, kp, kd)
    s_gt = FeatherstoneDiffGpuSolver(g, w, batch=1, dt=dt, pgs_iters=8, dtype=torch.float32)
    st0 = s_gt.initial_state(settle_steps=6)
    # Give initial forward/lateral push + dynamic leg oscillation so mass, friction mu, kp, kd all excite strongly!
    qd_init = st0.qd.clone()
    qd_init[:, 3] = 1.15
    qd_init[:, 4] = 0.45
    st0 = DiffFeatherstoneState(q=st0.q.clone(), qd=qd_init)

    t_grid = torch.arange(T, device='cuda', dtype=torch.float32) * (sub * dt)
    tgt = s_gt.act_default[None, None, :].repeat(1, T, 1)
    for leg in range(4):
        phase = 0.5 * math.pi * leg
        tgt[0, :, leg * 3 + 0] += 0.12 * torch.sin(2.0 * math.pi * 3.0 * t_grid + phase)
        tgt[0, :, leg * 3 + 1] += 0.25 * torch.sin(2.0 * math.pi * 3.0 * t_grid + phase)
        tgt[0, :, leg * 3 + 2] -= 0.30 * torch.cos(2.0 * math.pi * 3.0 * t_grid + phase)

    true_params = [1.32, 0.68, 1.38, 0.72]  # (mass_scale, mu_scale, kp_scale, kd_scale)
    with torch.no_grad():
        q_obs, qd_obs, _ = s_gt.rollout_diff(
            st0, tgt, torch.tensor([true_params], device='cuda', dtype=torch.float32), substeps_per_step=sub
        )

    sysid = FeatherstoneGpuSysId(
        g,
        w,
        FeatherstoneSysIdConfig(
            n_hypotheses=32,
            max_iters=45,
            lr=0.32,
            dt=dt,
            pgs_iters=8,
            dtype=torch.float32,
            early_stop_rmse=2e-4,
        ),
    )
    # 1-iter warmup so timed run reflects steady-state GPU execution (not NVRTC compile)
    _ = sysid.identify(tgt[0], q_obs[0], obs_qd_traj=qd_obs[0], state0=st0, substeps_per_step=sub, max_iters=1)
    res = sysid.identify(tgt[0], q_obs[0], obs_qd_traj=qd_obs[0], state0=st0, substeps_per_step=sub)

    print(
        f'\n[Go2 GPU SysID] {res.elapsed_ms:.1f} ms ({res.iterations} iters, '
        f'{res.elapsed_ms / max(res.iterations, 1):.2f} ms/iter), '
        f'q_rmse={res.q_rmse:.5f}, qd_rmse={res.qd_rmse:.5f}'
    )
    assert res.elapsed_ms > 0.0 and math.isfinite(res.elapsed_ms)
    assert res.elapsed_ms < 2500.0, f'SysID unexpectedly slow: {res.elapsed_ms:.1f} ms'
    assert res.q_rmse < 2e-3
    for idx, pname in enumerate(FEATHERSTONE_DIFF_PARAM_NAMES):
        est = res.best_params[pname]
        err = abs(est - true_params[idx]) / true_params[idx]
        print(f'  {pname:12s}: true={true_params[idx]:.3f} est={est:.4f} rel_err={err * 100:.2f}%')
        assert err < 0.05, f'Go2 SysID {pname}: true={true_params[idx]} est={est} rel_err={err:.3f}'


# ===========================================================================
# 6. Live RTX 5060 First-Order Analytic-Gradient SHAC Demo on Go2
# ===========================================================================
def test_go2_analytic_gradient_shac_smoke_live_rtx5060() -> None:
    g = build_go2_rigid_quadruped_graph()
    w = ComposableSDFWorld(primitives=[HeightFieldSDF()])
    demo = FeatherstoneShacDemo(
        g,
        w,
        FeatherstoneShacConfig(
            batch_size=32,
            horizon=8,
            substeps_per_step=4,
            dt=0.005,
            pgs_iters=8,
            soft_cone_eps=0.02,
            iterations=24,
            episode_steps=80,
            settle_steps=10,
            target_vx=0.75,
            target_height_m=0.32,
            gait_freq_hz=2.2,
            actor_lr=5e-3,
            critic_lr=5e-3,
            hidden_dim=96,
            seed=42,
        ),
    )
    res = demo.train()
    print(
        f'\n[Go2 SHAC] eval_return: {res.initial_eval_return:.3f} -> {res.final_eval_return:.3f} | '
        f'eval_vx: {res.initial_eval_vx:.3f} -> {res.final_eval_vx:.3f} m/s | '
        f'eval_z: {res.initial_eval_height_m:.3f} -> {res.final_eval_height_m:.3f} m | '
        f'nan={res.nan_count} | elapsed={res.elapsed_s:.2f}s'
    )
    assert res.nan_count == 0
    assert math.isfinite(res.final_eval_return)
    assert res.final_eval_return > res.initial_eval_return + 0.15
    assert res.final_eval_vx > res.initial_eval_vx + 0.08
    assert 0.22 <= res.final_eval_height_m <= 0.40
    assert res.elapsed_s < 15.0


# ===========================================================================
# 7. Helper Regressions: Fixed-Base SHAC & SysID Strict Shape/Iter Validation
# ===========================================================================
def _build_fixed_base_revolute_arm(n_links: int) -> RigidFlexGraph:
    bodies = [
        RigidBodySpec(
            name='base',
            mass_kg=1.0,
            inertia_diag=(0.01, 0.01, 0.01),
            rest_pose_7d=(0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.0),
            fixed=True,
        )
    ]
    joints: list[JointEdgeSpec] = []
    actuators: list[ActuatorMeta] = []
    for i in range(n_links):
        bodies.append(
            RigidBodySpec(
                name=f'link_{i}',
                mass_kg=0.35,
                inertia_diag=(0.002, 0.002, 0.002),
                rest_pose_7d=(0.15 * (i + 1), 0.0, 1.5, 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                com_local=(0.075, 0.0, 0.0),
            )
        )
        joints.append(
            JointEdgeSpec(
                name=f'j_{i}',
                body_a=i,
                body_b=i + 1,
                joint_type='revolute',
                anchor_a=(0.0, 0.0, 0.0) if i == 0 else (0.15, 0.0, 0.0),
                axis_local=(0.0, 1.0, 0.0),
                actuator_idx=i,
                kp=15.0,
                kd=0.5,
                tau_max=10.0,
                omega_max=12.0,
                limits=(-1.5, 1.5),
                implicit_coupling=True,
            )
        )
        actuators.append(
            ActuatorMeta(
                name=f'j_{i}',
                act_type='joint',
                segment_norm=(i + 1) / max(n_links, 1),
                side=0.0,
                min_cmd=-1.5,
                max_cmd=1.5,
            )
        )
    return RigidFlexGraph(
        name=f'fixed_arm_{n_links}dof',
        bodies=bodies,
        beams=[],
        joints=joints,
        actuators=actuators,
    )


def test_helper_fixed_base_shac_and_sysid_validation() -> None:
    world = ComposableSDFWorld(primitives=[HeightFieldSDF()])

    # 1. Fixed-base 2-DoF arm SHAC: both with custom reward_fn and default fixed-base reward
    arm2 = _build_fixed_base_revolute_arm(2)
    shac_cfg = FeatherstoneShacConfig(
        batch_size=4,
        horizon=3,
        substeps_per_step=2,
        iterations=2,
        episode_steps=12,
        settle_steps=2,
    )
    demo_custom = FeatherstoneShacDemo(
        arm2,
        world,
        shac_cfg,
        reward_fn=lambda p, n, a, pa: -(n.q - 0.5).square().sum(-1),
    )
    res_custom = demo_custom.train()
    assert res_custom.nan_count == 0
    assert math.isfinite(res_custom.final_eval_return)
    assert res_custom.initial_eval_vx == 0.0 and res_custom.final_eval_vx == 0.0
    assert res_custom.initial_eval_height_m == 0.0 and res_custom.final_eval_height_m == 0.0

    demo_default = FeatherstoneShacDemo(arm2, world, shac_cfg)
    res_default = demo_default.train()
    assert res_default.nan_count == 0
    assert math.isfinite(res_default.final_eval_return)
    assert res_default.initial_eval_vx == 0.0 and res_default.final_eval_vx == 0.0
    assert res_default.initial_eval_height_m == 0.0 and res_default.final_eval_height_m == 0.0

    with pytest.raises(ValueError):
        demo_default.train(iterations=0)

    # Fixed-base 8-DoF arm (n_q >= 7) must never treat joint angles as free-root vx/hz
    arm8 = _build_fixed_base_revolute_arm(8)
    demo8 = FeatherstoneShacDemo(arm8, world, shac_cfg)
    res8 = demo8.train(iterations=1)
    assert res8.nan_count == 0
    assert math.isfinite(res8.final_eval_return)
    assert res8.initial_eval_vx == 0.0 and res8.final_eval_vx == 0.0
    assert res8.initial_eval_height_m == 0.0 and res8.final_eval_height_m == 0.0

    # 2. FeatherstoneGpuSysId.identify strict shape & iteration validation (no silent broadcasting)
    sysid_arm = FeatherstoneGpuSysId(
        arm2,
        world,
        FeatherstoneSysIdConfig(n_hypotheses=4, max_iters=2, dt=0.005, dtype=torch.float32),
    )
    tgt_arm = torch.zeros((6, 2), device='cuda', dtype=torch.float32)
    q_arm_ok = torch.zeros((6, 2), device='cuda', dtype=torch.float32)
    qd_arm_ok = torch.zeros((6, 2), device='cuda', dtype=torch.float32)

    # Mismatched n_q (6, 1) vs (6, 2)
    with pytest.raises(ValueError):
        sysid_arm.identify(tgt_arm, torch.zeros((6, 1), device='cuda', dtype=torch.float32))
    # Mismatched T (1, 2) vs (6, 2)
    with pytest.raises(ValueError):
        sysid_arm.identify(tgt_arm, torch.zeros((1, 2), device='cuda', dtype=torch.float32))
    # Non-singleton 3D obs_q_traj (2, 6, 2)
    with pytest.raises(ValueError):
        sysid_arm.identify(tgt_arm, torch.zeros((2, 6, 2), device='cuda', dtype=torch.float32))
    # Mismatched obs_qd_traj (6, 1) and (1, 2)
    with pytest.raises(ValueError):
        sysid_arm.identify(tgt_arm, q_arm_ok, obs_qd_traj=torch.zeros((6, 1), device='cuda', dtype=torch.float32))
    with pytest.raises(ValueError):
        sysid_arm.identify(tgt_arm, q_arm_ok, obs_qd_traj=torch.zeros((1, 2), device='cuda', dtype=torch.float32))
    # Mismatched act_targets width (6, 1)
    with pytest.raises(ValueError):
        sysid_arm.identify(torch.zeros((6, 1), device='cuda', dtype=torch.float32), q_arm_ok)
    # Invalid max_iters / substeps_per_step overrides
    with pytest.raises(ValueError):
        sysid_arm.identify(tgt_arm, q_arm_ok, max_iters=0)
    with pytest.raises(ValueError):
        sysid_arm.identify(tgt_arm, q_arm_ok, max_iters=-3)
    with pytest.raises(ValueError):
        sysid_arm.identify(tgt_arm, q_arm_ok, substeps_per_step=0)
    # Valid 3D singleton (1, T, n_q) / (1, T, n_v) works cleanly
    res_ok = sysid_arm.identify(tgt_arm[None], q_arm_ok[None], obs_qd_traj=qd_arm_ok[None], max_iters=1)
    assert math.isfinite(res_ok.q_rmse) and res_ok.iterations == 1

    # Go2 T-mismatch repro: (1, 19) against T=10
    go2 = build_go2_rigid_quadruped_graph()
    sysid_go2 = FeatherstoneGpuSysId(
        go2,
        world,
        FeatherstoneSysIdConfig(n_hypotheses=4, max_iters=2, dt=0.005, dtype=torch.float32),
    )
    tgt_go2 = torch.zeros((10, 12), device='cuda', dtype=torch.float32)
    with pytest.raises(ValueError):
        sysid_go2.identify(tgt_go2, torch.zeros((1, 19), device='cuda', dtype=torch.float32), substeps_per_step=2)
    with pytest.raises(ValueError):
        sysid_go2.identify(
            tgt_go2,
            torch.zeros((10, 19), device='cuda', dtype=torch.float32),
            obs_qd_traj=torch.zeros((1, 18), device='cuda', dtype=torch.float32),
            substeps_per_step=2,
        )


# ===========================================================================
# 8. Physics & Adjoint Regressions: Armature Momentum RHS & Unclamped Restitution
# ===========================================================================
def test_armature_momentum_and_unclamped_restitution_fd() -> None:
    # 1A. Free 1-DoF rotor with armature=0.02, I_yy=0.02, g=0, kp=kd=0 must conserve qd=5.0
    rotor_g = RigidFlexGraph(
        name='armature_rotor',
        bodies=[
            RigidBodySpec(
                name='base', mass_kg=1.0, inertia_diag=(0.01, 0.01, 0.01),
                rest_pose_7d=(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), fixed=True,
            ),
            RigidBodySpec(
                name='rotor', mass_kg=1.0, inertia_diag=(0.02, 0.02, 0.02),
                rest_pose_7d=(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), fixed=False,
                com_local=(0.0, 0.0, 0.0),
            ),
        ],
        beams=[],
        joints=[
            JointEdgeSpec(
                name='hinge', body_a=0, body_b=1, joint_type='revolute',
                anchor_a=(0.0, 0.0, 0.0), axis_local=(0.0, 1.0, 0.0),
                actuator_idx=-1, kp=0.0, kd=0.0, implicit_coupling=True,
            ),
        ],
        actuators=[],
        gravity=(0.0, 0.0, 0.0),
    )
    rotor_tree = compile_articulation_tree(rotor_g)
    rotor_tree.armature = [0.02]
    w_zero_g = ComposableSDFWorld(primitives=[HeightFieldSDF()], gravity_m_s2=(0.0, 0.0, 0.0))
    s_rot = FeatherstoneDiffGpuSolver(rotor_tree, w_zero_g, batch=1, dt=0.005, dtype=torch.float64)
    q0_r = torch.zeros((1, 1), device='cuda', dtype=torch.float64, requires_grad=True)
    qd0_r = torch.tensor([[5.0]], device='cuda', dtype=torch.float64, requires_grad=True)
    _, qd_tr_r, fin_r = s_rot.rollout_diff((q0_r, qd0_r), None, substeps_per_step=10, steps=1)
    assert abs(float(fin_r.qd.item()) - 5.0) < 1e-12, f'Armature damped qd to {float(fin_r.qd.item())}'
    fin_r.qd.sum().backward()
    assert abs(float(qd0_r.grad.item()) - 1.0) < 1e-12

    # 1B. Coupled armature + gravity + off-center CoM + PD: exact central FD w.r.t. q0, qd0, tgt, dp
    pend_g = RigidFlexGraph(
        name='armature_pend',
        bodies=[
            RigidBodySpec(
                name='base', mass_kg=1.0, inertia_diag=(0.01, 0.01, 0.01),
                rest_pose_7d=(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), fixed=True,
            ),
            RigidBodySpec(
                name='arm', mass_kg=0.8, inertia_diag=(0.01, 0.02, 0.01),
                rest_pose_7d=(0.15, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), fixed=False,
                com_local=(0.15, 0.0, 0.0),
            ),
        ],
        beams=[],
        joints=[
            JointEdgeSpec(
                name='hinge', body_a=0, body_b=1, joint_type='revolute',
                anchor_a=(0.0, 0.0, 0.0), axis_local=(0.0, 1.0, 0.0),
                actuator_idx=0, kp=12.0, kd=0.6, tau_max=20.0, omega_max=20.0,
                implicit_coupling=True,
            ),
        ],
        actuators=[ActuatorMeta(name='hinge', act_type='joint', segment_norm=1.0, side=0.0, min_cmd=-2.0, max_cmd=2.0)],
    )
    pend_tree = compile_articulation_tree(pend_g)
    pend_tree.armature = [0.03]
    w_std = ComposableSDFWorld(primitives=[HeightFieldSDF()])
    s_pend = FeatherstoneDiffGpuSolver(pend_tree, w_std, batch=1, dt=0.005, dtype=torch.float64)
    q0_p = torch.tensor([[0.35]], device='cuda', dtype=torch.float64, requires_grad=True)
    qd0_p = torch.tensor([[2.20]], device='cuda', dtype=torch.float64, requires_grad=True)
    tgt_p = torch.tensor([[[-0.25], [0.40], [0.10]]], device='cuda', dtype=torch.float64, requires_grad=True)
    dp_p = torch.tensor([[1.15, 1.00, 0.90, 1.10]], device='cuda', dtype=torch.float64, requires_grad=True)
    qp_tr, qdp_tr, _ = s_pend.rollout_diff((q0_p, qd0_p), tgt_p, dp_p, substeps_per_step=2)
    torch.manual_seed(159)
    wq_p, wqd_p = torch.randn_like(qp_tr), torch.randn_like(qdp_tr)
    ((qp_tr * wq_p).sum() + (qdp_tr * wqd_p).sum()).backward()
    for kind, tens in (('q0', q0_p), ('qd0', qd0_p), ('tgt', tgt_p), ('dp', dp_p)):
        g_an = tens.grad.detach().reshape(-1)
        g_fd = _batched_central_fd(
            pend_tree, w_std, dt=0.005, sub=2,
            st0=DiffFeatherstoneState(q=q0_p, qd=qd0_p), tgt=tgt_p, dp=dp_p,
            wq=wq_p, wqd=wqd_p, target_kind=kind, eps=1e-7,
        ).reshape(-1)
        rel = float((g_an - g_fd).norm() / (g_fd.norm() + 1e-30))
        cos = float(torch.nn.functional.cosine_similarity(g_an.unsqueeze(0), g_fd.unsqueeze(0)).item())
        assert cos > 0.999999 and rel < 1e-6, f'ArmaturePend {kind}: cos={cos:.9f} rel={rel:.3e}'

    # 2. Unclamped elastic restitution v_rest > max_baumgarte_vel + exact FD across all 3 bias regimes
    sphere_g = RigidFlexGraph(
        name='bounce_sphere',
        bodies=[
            RigidBodySpec(
                name='ball', mass_kg=1.0, inertia_diag=(0.001, 0.001, 0.001),
                rest_pose_7d=(0.0, 0.0, 0.049, 0.0, 0.0, 0.0, 1.0), fixed=False,
            ),
        ],
        beams=[],
        joints=[],
        actuators=[],
        gravity=(0.0, 0.0, 0.0),
        metadata={
            'capsule_colliders': [
                CapsuleColliderSpec(
                    body_id=0, p_a=(0.0, 0.0, 0.0), p_b=(0.0, 0.0, 0.0),
                    radius_m=0.05, mu=0.6, restitution=0.8, is_foot=True, name='ball_col',
                )
            ]
        },
    )
    # Regime A: v_rest (2.5112) > max_baumgarte_vel (2.0) > v_erp (0.04)
    # Regime B: v_rest (2.5112) > v_erp (0.80) > max_baumgarte_vel (0.5)
    # Regime C: v_erp (0.80) > max_baumgarte_vel (0.5) > v_rest (0.0)
    for label, z0, vz0, max_bvel, exp_vz in (
        ('v_rest_gt_bmax_gt_erp', 0.049, -3.139, 2.0, 0.8 * 3.139),
        ('v_rest_gt_erp_gt_bmax', 0.030, -3.139, 0.5, 0.8 * 3.139),
        ('erp_gt_bmax_gt_v_rest', 0.030, -0.100, 0.5, 0.5),
    ):
        s_sp = FeatherstoneDiffGpuSolver(
            sphere_g, w_zero_g, batch=1, dt=0.005, max_baumgarte_vel=max_bvel, dtype=torch.float64
        )
        q0_s = torch.tensor([[0.0, 0.0, z0, 0.0, 0.0, 0.0, 1.0]], device='cuda', dtype=torch.float64, requires_grad=True)
        qd0_s = torch.tensor([[0.15, -0.10, 0.05, 15.0, -5.0, vz0]], device='cuda', dtype=torch.float64, requires_grad=True)
        dp_s = torch.tensor([[1.05, 0.90, 1.00, 1.00]], device='cuda', dtype=torch.float64, requires_grad=True)
        tgt_empty = torch.empty((1, 1, 0), device='cuda', dtype=torch.float64)
        qs_tr, qds_tr, fin_s = s_sp.rollout_diff((q0_s, qd0_s), tgt_empty, dp_s, substeps_per_step=1)
        assert abs(float(fin_s.qd[0, 5].item()) - exp_vz) < 1e-10, (
            f'{label}: vz={float(fin_s.qd[0, 5].item()):.6f} expected {exp_vz:.6f}'
        )
        torch.manual_seed(160)
        wq_s, wqd_s = torch.randn_like(qs_tr), torch.randn_like(qds_tr)
        ((qs_tr * wq_s).sum() + (qds_tr * wqd_s).sum()).backward()
        for kind, tens in (('q0', q0_s), ('qd0', qd0_s), ('dp', dp_s)):
            g_an = tens.grad.detach().reshape(-1)
            g_fd = _batched_central_fd(
                sphere_g, w_zero_g, dt=0.005, sub=1,
                st0=DiffFeatherstoneState(q=q0_s, qd=qd0_s), tgt=tgt_empty, dp=dp_s,
                wq=wq_s, wqd=wqd_s, target_kind=kind, eps=1e-7, max_baumgarte_vel=max_bvel,
            ).reshape(-1)
            rel = float((g_an - g_fd).norm() / (g_fd.norm() + 1e-30))
            cos = float(torch.nn.functional.cosine_similarity(g_an.unsqueeze(0), g_fd.unsqueeze(0)).item())
            assert cos > 0.999999 and rel < 1e-6, f'{label} {kind}: cos={cos:.9f} rel={rel:.3e}'
