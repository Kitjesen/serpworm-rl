"""Wave 9 Tests: Batched GPU Differential IK, Analytical Jacobians (incl. Spherical), and OSC."""
from __future__ import annotations

import math

import pytest
import torch

from flexgraph.control import (
    DifferentialIKCfg,
    DifferentialIKController,
    OperationalSpaceController,
    OperationalSpaceControllerCfg,
    compute_body_fk,
    compute_body_jacobian,
    compute_rnea,
)
from flexgraph.control.diff_ik import _exp_rotvec
from flexgraph.featherstone import (
    FeatherstoneGpuSolver,
    FeatherstoneRefSolver,
    build_go2_rigid_quadruped_graph,
    compile_articulation_tree,
    is_featherstone_gpu_available,
)
from flexgraph.graph import ActuatorMeta, JointEdgeSpec, RigidBodySpec, RigidFlexGraph
from flexgraph.math3d import quat_conj, quat_mul, quat_rotate, stable_logq, unit

CUDA_OK = bool(torch.cuda.is_available() and is_featherstone_gpu_available())


def _axis_angle_quat_xyzw(axis: tuple[float, float, float], angle: float) -> tuple[float, float, float, float]:
    n = math.sqrt(sum(c * c for c in axis))
    ax = tuple(c / n for c in axis)
    s = math.sin(0.5 * angle)
    c = math.cos(0.5 * angle)
    return (ax[0] * s, ax[1] * s, ax[2] * s, c)


def _quat_angle_deg(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    rot_err = stable_logq(quat_mul(unit(q1), quat_conj(unit(q2))))
    return torch.linalg.vector_norm(rot_err, dim=-1) * (180.0 / math.pi)


def _build_arm_graph(
    *,
    n_dof: int = 7,
    free_base: bool = False,
    with_prismatic: bool = False,
    with_weld_tip: bool = False,
    kp: float = 1.0,
    kd: float = 0.0,
    tau_max: float = 500.0,
    omega_max: float = 0.0,
) -> RigidFlexGraph:
    """Build a multi-link articulated arm (6-DoF or 7-DoF redundant) with alternating axes."""
    bodies: list[RigidBodySpec] = [
        RigidBodySpec(
            name='base',
            mass_kg=4.0,
            inertia_diag=(0.04, 0.04, 0.04),
            rest_pose_7d=(0.0, 0.0, 0.8 if free_base else 0.0, 0.0, 0.0, 0.0, 1.0),
            fixed=not free_base,
            collision_radius_m=0.0,
            rayleigh_alpha=0.0,
        )
    ]
    joints: list[JointEdgeSpec] = []
    actuators: list[ActuatorMeta] = []

    axes = (
        (0.0, 0.0, 1.0),
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.0, 1.0, 0.0),
        (1.0, 0.0, 0.0),
    )
    lengths = (0.20, 0.28, 0.26, 0.24, 0.20, 0.16, 0.12)

    cur_z = 0.8 if free_base else 0.0
    prev_id = 0
    for i in range(n_dof):
        is_pris = with_prismatic and (i == 2)
        anc = (0.0, 0.0, 0.10) if i == 0 else (0.0, 0.0, lengths[i - 1])
        cur_z += anc[2]
        bid = len(bodies)
        bodies.append(
            RigidBodySpec(
                name=f'link_{i + 1}',
                mass_kg=1.2 - 0.1 * i,
                inertia_diag=(0.015, 0.015, 0.008),
                rest_pose_7d=(0.0, 0.0, cur_z, 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=0.0,
                com_local=(0.0, 0.0, 0.5 * lengths[i]),
                rayleigh_alpha=0.0,
            )
        )
        ax = axes[i % len(axes)]
        lim = (-0.25, 0.25) if is_pris else (-2.9, 2.9)
        jname = f'j_{i + 1}'
        aid = len(actuators)
        actuators.append(
            ActuatorMeta(
                name=jname,
                act_type='joint',
                segment_norm=(i + 1) / max(n_dof, 1),
                side=0.0,
                min_cmd=lim[0],
                max_cmd=lim[1],
                anchor_local=anc,
                axis_local=ax,
                body_id=prev_id,
                dof_role='prismatic' if is_pris else 'revolute',
            )
        )
        joints.append(
            JointEdgeSpec(
                name=jname,
                body_a=prev_id,
                body_b=bid,
                joint_type='prismatic' if is_pris else 'revolute',
                anchor_a=anc,
                anchor_b=(0.0, 0.0, 0.0),
                axis_local=ax,
                actuator_idx=aid,
                kp=kp,
                kd=kd,
                tau_max=tau_max,
                omega_max=omega_max,
                limits=lim,
                rel_pose_quat=_axis_angle_quat_xyzw((0.0, 0.0, 1.0), 0.15 * i) if with_prismatic else (0.0, 0.0, 0.0, 1.0),
            )
        )
        prev_id = bid

    if with_weld_tip:
        bodies.append(
            RigidBodySpec(
                name='ee_tip',
                mass_kg=0.2,
                inertia_diag=(0.001, 0.001, 0.001),
                rest_pose_7d=(0.0, 0.0, cur_z + 0.08, 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=0.0,
                rayleigh_alpha=0.0,
            )
        )
        joints.append(
            JointEdgeSpec(
                name='tip_weld',
                body_a=prev_id,
                body_b=len(bodies) - 1,
                joint_type='weld',
                anchor_a=(0.05, -0.02, 0.08),
                anchor_b=(0.01, 0.0, -0.02),
                rel_pose_quat=_axis_angle_quat_xyzw((1.0, 1.0, 0.0), 0.3),
            )
        )

    return RigidFlexGraph(
        name=f'arm_{n_dof}dof',
        bodies=bodies,
        beams=[],
        tendons=[],
        joints=joints,
        actuators=actuators,
        gravity=(0.0, 0.0, -9.81),
    )


def _build_spherical_chain_graph(
    *,
    n_links: int = 3,
    free_base: bool = False,
    cone_limit: float | None = None,
) -> RigidFlexGraph:
    """Build a multi-link chain of 3-DoF spherical ball joints (optional free base & cone limit)."""
    bodies: list[RigidBodySpec] = [
        RigidBodySpec(
            name='base',
            mass_kg=2.5,
            inertia_diag=(0.03, 0.03, 0.03),
            rest_pose_7d=(0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            fixed=not free_base,
            collision_radius_m=0.0,
            rayleigh_alpha=0.0,
        )
    ]
    joints: list[JointEdgeSpec] = []
    prev_id = 0
    for i in range(n_links):
        anc = (0.04, -0.03, 0.25)
        bid = len(bodies)
        bodies.append(
            RigidBodySpec(
                name=f'ball_link_{i + 1}',
                mass_kg=0.8,
                inertia_diag=(0.008, 0.008, 0.004),
                rest_pose_7d=(0.04 * (i + 1), -0.03 * (i + 1), 1.0 + 0.25 * (i + 1), 0.0, 0.0, 0.0, 1.0),
                fixed=False,
                collision_radius_m=0.0,
                com_local=(0.0, 0.0, 0.12),
                rayleigh_alpha=0.0,
            )
        )
        joints.append(
            JointEdgeSpec(
                name=f'sph_{i + 1}',
                body_a=prev_id,
                body_b=bid,
                joint_type='spherical',
                anchor_a=anc,
                anchor_b=(0.0, 0.0, 0.0),
                kp=0.0,
                kd=0.0,
                limits=(0.0, cone_limit) if cone_limit is not None else None,
                rel_pose_quat=_axis_angle_quat_xyzw((0.2, 0.7, -0.4), 0.25 * (i + 1)),
            )
        )
        prev_id = bid

    return RigidFlexGraph(
        name=f'spherical_chain_{n_links}',
        bodies=bodies,
        beams=[],
        tendons=[],
        joints=joints,
        actuators=[],
        gravity=(0.0, 0.0, -9.81),
    )


def _integrate_tangent_fd(tree, q: torch.Tensor, qd: torch.Tensor, dt: float) -> torch.Tensor:
    """Exact tangent perturbation matching FeatherstoneRefSolver semi-implicit integration."""
    from flexgraph.control.diff_ik import _get_kin_cache, _integrate_generalized_coords

    cache = _get_kin_cache(tree, q.device, q.dtype)
    return _integrate_generalized_coords(tree, cache, q, dt * qd)


def _check_jacobian_and_fk_parity(
    graph: RigidFlexGraph,
    q: torch.Tensor,
    qd: torch.Tensor,
    body_idx: int,
    local_offset: tuple[float, float, float],
) -> None:
    tree = compile_articulation_tree(graph)
    ref = FeatherstoneRefSolver(tree, device=q.device, dtype=torch.float64)

    # 1. Exact FK & spatial velocity parity against FeatherstoneRefSolver.fk
    p_fk, q_fk = compute_body_fk(tree, q, body_idx, local_offset=local_offset)
    J = compute_body_jacobian(tree, q, body_idx, local_offset=local_offset)

    off_t = torch.tensor(local_offset, device=q.device, dtype=torch.float64)
    for b_env in range(q.shape[0]):
        fk = ref.fk(q[b_env], qd[b_env])
        gb = tree.tree_to_graph_body[body_idx]
        x_gb = fk['x_graph'][gb]
        v_gb = fk['v_graph'][gb]
        r_off_w = quat_rotate(x_gb[3:7], off_t)
        p_ref = x_gb[:3] + r_off_w
        q_ref = x_gb[3:7]
        v_lin_ref = v_gb[:3] + torch.linalg.cross(v_gb[3:6], r_off_w)
        w_ref = v_gb[3:6]

        assert torch.allclose(p_fk[b_env], p_ref, atol=1e-12, rtol=1e-12)
        assert float(_quat_angle_deg(q_fk[b_env : b_env + 1], q_ref.unsqueeze(0)).item()) < 1e-11

        vel_pred = J[b_env] @ qd[b_env]
        vel_ref = torch.cat((v_lin_ref, w_ref), dim=0)
        assert torch.allclose(vel_pred, vel_ref, atol=1e-12, rtol=1e-12)

    # Also verify compute_rnea batched parity against FeatherstoneRefSolver.rnea
    c_batched = compute_rnea(tree, q, qd)
    for b_env in range(q.shape[0]):
        c_ref = ref.rnea(q[b_env], qd[b_env])
        assert torch.allclose(c_batched[b_env], c_ref, atol=1e-12, rtol=1e-12)

    # 2. Central finite-difference verification of J @ qd against FK(q +/- eps * qd)
    eps = 1e-7
    q_plus = _integrate_tangent_fd(tree, q, qd, +eps)
    q_minus = _integrate_tangent_fd(tree, q, qd, -eps)
    p_plus, q_plus_w = compute_body_fk(tree, q_plus, body_idx, local_offset=local_offset)
    p_minus, q_minus_w = compute_body_fk(tree, q_minus, body_idx, local_offset=local_offset)

    v_lin_fd = (p_plus - p_minus) / (2.0 * eps)
    w_fd = stable_logq(quat_mul(q_plus_w, quat_conj(q_minus_w))) / (2.0 * eps)
    vel_fd = torch.cat((v_lin_fd, w_fd), dim=-1)
    vel_jac = (J @ qd.unsqueeze(-1)).squeeze(-1)

    max_err = float((vel_jac - vel_fd).abs().max().item())
    assert max_err < 1e-7, f'Jacobian FD mismatch: max_err={max_err:.3e}'


# ---------------------------------------------------------------------------
# 1. FK & Analytical Jacobian Parity Tests (Revolute/Prismatic/Fixed/Spherical/Free)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize('free_base', [False, True])
def test_jacobian_fd_and_ref_parity_arm(free_base: bool) -> None:
    torch.manual_seed(42)
    graph = _build_arm_graph(n_dof=6, free_base=free_base, with_prismatic=True, with_weld_tip=True)
    tree = compile_articulation_tree(graph)

    B = 4
    q = torch.tensor(tree.q_default, dtype=torch.float64).unsqueeze(0).repeat(B, 1)
    q += 0.25 * torch.randn_like(q)
    if free_base:
        q[:, 3:7] = unit(q[:, 3:7])
    qd = 0.6 * torch.randn((B, tree.n_v), dtype=torch.float64)

    _check_jacobian_and_fk_parity(graph, q, qd, body_idx=tree.n_bodies - 1, local_offset=(0.07, -0.04, 0.11))


@pytest.mark.parametrize('free_base', [False, True])
def test_jacobian_fd_and_ref_parity_spherical_chain(free_base: bool) -> None:
    torch.manual_seed(7)
    graph = _build_spherical_chain_graph(n_links=3, free_base=free_base)
    tree = compile_articulation_tree(graph)

    B = 4
    q = torch.tensor(tree.q_default, dtype=torch.float64).unsqueeze(0).repeat(B, 1)
    for b in range(tree.n_bodies):
        qo = tree.q_offset[b]
        if tree.joint_type[b] == 0:  # JOINT_FREE
            q[:, qo : qo + 3] += 0.3 * torch.randn((B, 3), dtype=torch.float64)
            q[:, qo + 3 : qo + 7] = unit(q[:, qo + 3 : qo + 7] + 0.35 * torch.randn((B, 4), dtype=torch.float64))
        elif tree.joint_type[b] == 4:  # JOINT_SPHERICAL
            q[:, qo : qo + 4] = unit(q[:, qo : qo + 4] + 0.4 * torch.randn((B, 4), dtype=torch.float64))
    qd = 0.5 * torch.randn((B, tree.n_v), dtype=torch.float64)

    _check_jacobian_and_fk_parity(graph, q, qd, body_idx=tree.n_bodies - 1, local_offset=(-0.03, 0.06, 0.18))


def test_jacobian_fd_parity_go2_quadruped() -> None:
    torch.manual_seed(123)
    graph = build_go2_rigid_quadruped_graph()
    tree = compile_articulation_tree(graph)

    B = 3
    q = torch.tensor(tree.q_default, dtype=torch.float64).unsqueeze(0).repeat(B, 1)
    q[:, :3] += 0.1 * torch.randn((B, 3), dtype=torch.float64)
    q[:, 3:7] = unit(q[:, 3:7] + 0.2 * torch.randn((B, 4), dtype=torch.float64))
    q[:, 7:] += 0.25 * torch.randn((B, tree.n_q - 7), dtype=torch.float64)
    qd = 0.4 * torch.randn((B, tree.n_v), dtype=torch.float64)

    # Check FR_calf foot site offset
    fr_calf_idx = tree.body_names.index('FR_calf')
    _check_jacobian_and_fk_parity(graph, q, qd, body_idx=fr_calf_idx, local_offset=(0.0, 0.0, -0.213))


# ---------------------------------------------------------------------------
# 2. Batched GPU Differential IK Tests (dls, pinv, svd, trans, abs, rel)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not CUDA_OK, reason='CUDA GPU required')
@pytest.mark.parametrize('ik_method', ['dls', 'pinv', 'svd', 'trans'])
def test_diff_ik_gpu_se3_methods(ik_method: str) -> None:
    torch.manual_seed(11)
    dev = torch.device('cuda')
    dtype = torch.float32
    graph = _build_arm_graph(n_dof=7, free_base=False)
    tree = compile_articulation_tree(graph)
    ee_body = tree.n_bodies - 1
    ee_off = (0.0, 0.0, 0.12)

    B = 4
    q_init = torch.tensor(
        [[0.2, 0.45, -0.35, 0.65, -0.25, 0.50, 0.15]],
        device=dev,
        dtype=dtype,
    ).repeat(B, 1)

    # Sample reachable SE(3) targets via forward kinematics at distinct perturbed configs
    delta_q_tgt = torch.tensor(
        [
            [0.35, -0.25, 0.30, -0.30, 0.20, -0.25, 0.30],
            [-0.30, 0.20, -0.25, 0.35, -0.30, 0.25, -0.20],
            [0.25, 0.30, 0.20, -0.25, 0.35, -0.20, 0.25],
            [-0.25, -0.30, 0.35, 0.25, -0.20, 0.30, -0.35],
        ],
        device=dev,
        dtype=dtype,
    )
    q_star = q_init + delta_q_tgt
    p_tgt, q_tgt = compute_body_fk(tree, q_star, ee_body, local_offset=ee_off)
    cmd_abs = torch.cat((p_tgt, q_tgt), dim=-1)

    ik_params = {'lambda_val': 0.02} if ik_method == 'dls' else {}
    cfg = DifferentialIKCfg(
        command_type='pose',
        ik_method=ik_method,
        ik_params=ik_params,
        use_relative_mode=False,
    )
    ctrl = DifferentialIKController(cfg, tree, body_idx=ee_body, local_offset=ee_off)
    ctrl.set_command(cmd_abs)

    q_cur = q_init.clone()
    n_iters = 1000 if ik_method == 'trans' else 60
    for _ in range(n_iters):
        p_cur, quat_cur = compute_body_fk(tree, q_cur, ee_body, local_offset=ee_off)
        q_cur, _ = ctrl.compute(q_cur, p_cur, quat_cur)

    p_fin, quat_fin = compute_body_fk(tree, q_cur, ee_body, local_offset=ee_off)
    pos_err_mm = float((p_fin - p_tgt).norm(dim=-1).max().item()) * 1000.0
    ang_err_deg = float(_quat_angle_deg(quat_fin, q_tgt).max().item())
    assert pos_err_mm < 1.0, f'{ik_method} pos_err={pos_err_mm:.3f} mm'
    assert ang_err_deg < 0.5, f'{ik_method} ang_err={ang_err_deg:.3f} deg'


@pytest.mark.skipif(not CUDA_OK, reason='CUDA GPU required')
def test_diff_ik_gpu_relative_position_mask_and_nullspace() -> None:
    torch.manual_seed(19)
    dev = torch.device('cuda')
    dtype = torch.float64
    graph = _build_arm_graph(n_dof=7, free_base=True)
    tree = compile_articulation_tree(graph)
    ee_body = tree.n_bodies - 1
    ee_off = (0.0, 0.0, 0.12)

    B = 4
    q_cur = torch.tensor(tree.q_default, device=dev, dtype=dtype).unsqueeze(0).repeat(B, 1)
    q_cur[:, 7:] = torch.tensor([0.2, 0.5, -0.3, 0.7, -0.2, 0.4, 0.1], device=dev, dtype=dtype)
    q_base_init = q_cur[:, :7].clone()

    # Mask out floating base DoFs (0..5) so only the 7 arm joints move
    joint_mask = torch.tensor([False] * 6 + [True] * 7, device=dev)

    # 1. Relative 6-DoF SE(3) mode with nullspace regularization
    p0, q0 = compute_body_fk(tree, q_cur, ee_body, local_offset=ee_off)
    delta_pose = torch.tensor(
        [
            [0.06, -0.04, 0.05, 0.12, -0.10, 0.08],
            [-0.05, 0.05, -0.04, -0.10, 0.12, -0.06],
            [0.04, 0.06, -0.03, 0.08, 0.10, -0.12],
            [-0.06, -0.03, 0.06, -0.12, -0.08, 0.10],
        ],
        device=dev,
        dtype=dtype,
    )
    q_nom = q_cur.clone()
    q_nom[:, 7] = 0.8

    ctrl_rel = DifferentialIKController(
        DifferentialIKCfg(
            command_type='pose',
            ik_method='dls',
            ik_params={'lambda_val': 0.02},
            use_relative_mode=True,
            nullspace_gain=0.15,
        ),
        tree,
        body_idx=ee_body,
        local_offset=ee_off,
    )
    ctrl_rel.set_command(delta_pose, ee_pos=p0, ee_quat=q0)
    p_tgt = ctrl_rel._ee_pos_des.clone()
    quat_tgt = ctrl_rel._ee_quat_des.clone()

    q_solve = q_cur.clone()
    for _ in range(50):
        pc, qc = compute_body_fk(tree, q_solve, ee_body, local_offset=ee_off)
        q_solve, dq = ctrl_rel.compute(q_solve, pc, qc, q_nominal=q_nom, joint_mask=joint_mask)
        assert torch.allclose(dq[:, :6], torch.zeros_like(dq[:, :6]))
        assert torch.allclose(q_solve[:, :7], q_base_init)

    pf, qf = compute_body_fk(tree, q_solve, ee_body, local_offset=ee_off)
    assert float((pf - p_tgt).norm(dim=-1).max().item()) * 1000.0 < 0.5
    assert float(_quat_angle_deg(qf, quat_tgt).max().item()) < 0.1

    # 1b. Relative 6-DoF SE(3) mode with on-the-fly resolution (set_command(delta) without ee_pos/ee_quat)
    ctrl_rel_otf = DifferentialIKController(
        DifferentialIKCfg(
            command_type='pose',
            ik_method='dls',
            ik_params={'lambda_val': 0.02},
            use_relative_mode=True,
        ),
        tree,
        body_idx=ee_body,
        local_offset=ee_off,
    )
    small_delta = torch.tensor([[0.005, -0.004, 0.004, 0.01, -0.01, 0.01]], device=dev, dtype=dtype).expand(B, 6)
    p_expect = p0 + small_delta[:, :3]
    q_expect = unit(quat_mul(_exp_rotvec(small_delta[:, 3:6]), q0))
    ctrl_rel_otf.set_command(small_delta)
    q_otf, _ = ctrl_rel_otf.compute(q_cur, p0, q0, joint_mask=joint_mask)
    p_otf, q_otf_ee = compute_body_fk(tree, q_otf, ee_body, local_offset=ee_off)
    assert float((p_otf - p_expect).norm(dim=-1).max().item()) * 1000.0 < 0.5
    assert float(_quat_angle_deg(q_otf_ee, q_expect).max().item()) < 0.1

    # 1c. Verify nullspace_gain > 0 moves redundant posture closer to q_nominal than nullspace_gain == 0
    ctrl_no_ns = DifferentialIKController(
        DifferentialIKCfg(command_type='pose', ik_method='dls', ik_params={'lambda_val': 0.02}, use_relative_mode=True, nullspace_gain=0.0),
        tree,
        body_idx=ee_body,
        local_offset=ee_off,
    )
    ctrl_no_ns.set_command(delta_pose, ee_pos=p0, ee_quat=q0)
    q_no_ns = q_cur.clone()
    for _ in range(50):
        pc, qc = compute_body_fk(tree, q_no_ns, ee_body, local_offset=ee_off)
        q_no_ns, _ = ctrl_no_ns.compute(q_no_ns, pc, qc, joint_mask=joint_mask)
    assert float((q_solve[:, 7] - q_nom[:, 7]).abs().mean().item()) < float((q_no_ns[:, 7] - q_nom[:, 7]).abs().mean().item())

    # 2. Position-only mode (command_type='position')
    ctrl_pos = DifferentialIKController(
        DifferentialIKCfg(command_type='position', ik_method='dls', ik_params={'lambda_val': 0.02}),
        tree,
        body_idx=ee_body,
        local_offset=ee_off,
    )
    p_pos_tgt = p0 + delta_pose[:, :3]
    ctrl_pos.set_command(p_pos_tgt)
    q_pos = q_cur.clone()
    for _ in range(40):
        pc, qc = compute_body_fk(tree, q_pos, ee_body, local_offset=ee_off)
        q_pos, _ = ctrl_pos.compute(q_pos, pc, qc, joint_mask=joint_mask)
    pf_pos, _ = compute_body_fk(tree, q_pos, ee_body, local_offset=ee_off)
    assert float((pf_pos - p_pos_tgt).norm(dim=-1).max().item()) * 1000.0 < 0.5


@pytest.mark.skipif(not CUDA_OK, reason='CUDA GPU required')
def test_diff_ik_spherical_cone_and_1dof_limits() -> None:
    dev = torch.device('cuda')
    dtype = torch.float64
    cone_lim = 0.35
    graph = _build_spherical_chain_graph(n_links=3, free_base=False, cone_limit=cone_lim)
    tree = compile_articulation_tree(graph)
    ee_body = tree.n_bodies - 1

    B = 4
    q_init = torch.tensor(tree.q_default, device=dev, dtype=dtype).unsqueeze(0).repeat(B, 1)
    # Ask for an aggressive far-away target that forces spherical cone limits to engage
    p_cur, q_cur = compute_body_fk(tree, q_init, ee_body)
    far_tgt = torch.cat((p_cur + torch.tensor([[0.8, 0.5, -0.3]], device=dev, dtype=dtype), q_cur), dim=-1)

    ctrl = DifferentialIKController(
        DifferentialIKCfg(command_type='pose', ik_method='dls', ik_params={'lambda_val': 0.05}),
        tree,
        body_idx=ee_body,
    )
    ctrl.set_command(far_tgt)
    q_state = q_init.clone()
    for _ in range(25):
        pc, qc = compute_body_fk(tree, q_state, ee_body)
        q_state, _ = ctrl.compute(q_state, pc, qc)

    # Verify cone limits strictly respected on every spherical joint
    q_def = torch.tensor(tree.q_default, device=dev, dtype=dtype)
    for b in range(tree.n_bodies):
        if tree.joint_type[b] == 4:  # JOINT_SPHERICAL
            qo = tree.q_offset[b]
            q_ref = q_def[qo : qo + 4].unsqueeze(0).expand(B, 4)
            ang = torch.linalg.vector_norm(stable_logq(quat_mul(quat_conj(q_ref), q_state[:, qo : qo + 4])), dim=-1)
            assert float(ang.max().item()) <= cone_lim + 1e-6

    # Verify 1-DoF joint-limit clamping on revolute arm
    arm_graph = _build_arm_graph(n_dof=4, free_base=False)
    arm_tree = compile_articulation_tree(arm_graph)
    q_arm = torch.tensor(arm_tree.q_default, device=dev, dtype=dtype).unsqueeze(0).repeat(B, 1)
    ctrl_arm = DifferentialIKController(
        DifferentialIKCfg(command_type='position', ik_method='dls', ik_params={'lambda_val': 0.01}),
        arm_tree,
    )
    ctrl_arm.set_command(torch.tensor([[5.0, 5.0, 5.0]], device=dev, dtype=dtype).expand(B, 3))
    for _ in range(20):
        pc, qc = compute_body_fk(arm_tree, q_arm, arm_tree.n_bodies - 1)
        q_arm, _ = ctrl_arm.compute(q_arm, pc, qc)
    for b in range(arm_tree.n_bodies):
        if arm_tree.has_limits[b]:
            qo = arm_tree.q_offset[b]
            assert float(q_arm[:, qo].min().item()) >= arm_tree.q_min[b] - 1e-9
            assert float(q_arm[:, qo].max().item()) <= arm_tree.q_max[b] + 1e-9


# ---------------------------------------------------------------------------
# 3. Operational Space Control (OSC) Closed-Loop on FeatherstoneGpuSolver
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not CUDA_OK, reason='CUDA GPU required')
def test_osc_closed_loop_featherstone_gpu() -> None:
    torch.manual_seed(99)
    dev = torch.device('cuda')
    dtype = torch.float64
    dt = 0.002
    kp_pd = 1.0

    # 7-DoF redundant manipulator configured for exact torque-equivalent control via FeatherstoneGpuSolver
    graph = _build_arm_graph(n_dof=7, free_base=False, kp=kp_pd, kd=0.0, tau_max=500.0, omega_max=0.0)
    tree = compile_articulation_tree(graph)
    ee_body = tree.n_bodies - 1
    ee_off = (0.0, 0.0, 0.12)

    B = 4
    solver = FeatherstoneGpuSolver(graph, batch=B, dt=dt, device=dev, dtype=dtype)
    q_init = torch.tensor(
        [[0.15, 0.55, -0.30, 0.75, -0.20, 0.45, 0.10]],
        device=dev,
        dtype=dtype,
    ).repeat(B, 1)

    # Sample 4 reachable 6-DoF SE(3) targets around the initial arm configuration
    q_goal = q_init + torch.tensor(
        [
            [0.25, -0.20, 0.22, -0.25, 0.18, -0.20, 0.20],
            [-0.22, 0.18, -0.20, 0.25, -0.22, 0.20, -0.18],
            [0.20, 0.22, 0.18, -0.20, 0.25, -0.15, 0.22],
            [-0.20, -0.22, 0.24, 0.20, -0.18, 0.24, -0.24],
        ],
        device=dev,
        dtype=dtype,
    )
    p_tgt, quat_tgt = compute_body_fk(tree, q_goal, ee_body, local_offset=ee_off)
    cmd_tgt = torch.cat((p_tgt, quat_tgt), dim=-1)

    osc_cfg = OperationalSpaceControllerCfg(
        command_type='pose',
        motion_stiffness=450.0,
        motion_damping_ratio=1.0,
        rot_stiffness=450.0,
        rot_damping_ratio=1.0,
        nullspace_stiffness=30.0,
        nullspace_damping=4.0,
        regularization=1e-6,
    )
    osc = OperationalSpaceController(osc_cfg, tree)

    # First verify exact dynamic inertial decoupling & nullspace orthogonality on GPU M, c_bias
    solver.reset()
    solver.set_joint_state(position=q_init, velocity=torch.zeros_like(q_init))
    diag0 = solver.eval_diagnostics()
    M0 = diag0['M']
    c0 = compute_rnea(tree, solver.q, solver.qd)
    J0 = compute_body_jacobian(tree, solver.q, ee_body, local_offset=ee_off)
    a_test = torch.randn((B, 6), device=dev, dtype=dtype)
    tau_null_test = torch.randn((B, tree.n_v), device=dev, dtype=dtype)
    tau_test, aux = osc.compute(M0, c0, J0, a_task_des=a_test, tau_null=tau_null_test, reg=1e-10, return_aux=True)

    # Check J @ M^{-1} @ (N^T @ tau_null) == 0 and J @ M^{-1} @ (tau - c_bias) == a_test
    M_inv_tau_null = torch.linalg.solve(M0, (aux['N_T'] @ tau_null_test.unsqueeze(-1)))
    ns_task_leak = (J0 @ M_inv_tau_null).squeeze(-1)
    assert float(ns_task_leak.abs().max().item()) < 1e-7

    M_inv_dyn = torch.linalg.solve(M0, (tau_test - c0).unsqueeze(-1))
    a_realized = (J0 @ M_inv_dyn).squeeze(-1)
    assert float((a_realized - a_test).abs().max().item()) < 1e-7

    # Also verify float32 GPU OSC compute runs cleanly with zero host sync
    osc_f32 = OperationalSpaceController(osc_cfg, tree)
    tau_f32 = osc_f32.compute(M0.float(), c0.float(), J0.float(), a_task_des=a_test.float(), tau_null=tau_null_test.float())
    assert tau_f32.dtype == torch.float32 and tau_f32.device.type == 'cuda' and torch.isfinite(tau_f32).all()

    # Closed-loop pose tracking with two different nullspace postures q_nom_a vs q_nom_b
    def _run_closed_loop(q_nom: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        solver.reset()
        solver.set_joint_state(position=q_init, velocity=torch.zeros_like(q_init))
        osc.set_command(cmd_tgt)
        for _ in range(320):
            q_cur = solver.q
            qd_cur = solver.qd
            diag = solver.eval_diagnostics()
            c_bias = compute_rnea(tree, q_cur, qd_cur)
            p_cur, quat_cur = compute_body_fk(tree, q_cur, ee_body, local_offset=ee_off)
            J_cur = compute_body_jacobian(tree, q_cur, ee_body, local_offset=ee_off)
            tau = osc.compute(
                diag['M'],
                c_bias,
                J_cur,
                ee_pos=p_cur,
                ee_quat=quat_cur,
                q=q_cur,
                qd=qd_cur,
                q_nominal=q_nom,
            )
            # Convert pure generalized torque tau into exact FeatherstoneGpuSolver implicit PD target
            q_tgt_pd = q_cur + dt * qd_cur + tau / kp_pd
            solver.step(q_tgt_pd, steps=1)

        p_end, quat_end = compute_body_fk(tree, solver.q, ee_body, local_offset=ee_off)
        return solver.q.clone(), p_end, quat_end

    q_nom_a = q_init.clone()
    q_nom_a[:, 0] = 0.6
    q_nom_b = q_init.clone()
    q_nom_b[:, 0] = -0.6

    q_fin_a, p_fin_a, quat_fin_a = _run_closed_loop(q_nom_a)
    q_fin_b, p_fin_b, quat_fin_b = _run_closed_loop(q_nom_b)

    for tag, pf, qf in (('nom_a', p_fin_a, quat_fin_a), ('nom_b', p_fin_b, quat_fin_b)):
        pos_err_mm = float((pf - p_tgt).norm(dim=-1).max().item()) * 1000.0
        ang_err_deg = float(_quat_angle_deg(qf, quat_tgt).max().item())
        assert pos_err_mm < 1.0, f'OSC {tag} pos_err={pos_err_mm:.3f} mm'
        assert ang_err_deg < 0.5, f'OSC {tag} ang_err={ang_err_deg:.3f} deg'

    # Nullspace posture regularization should pull redundant joint space toward each q_nominal
    dist_a_to_a = float((q_fin_a - q_nom_a).norm(dim=-1).mean().item())
    dist_b_to_a = float((q_fin_b - q_nom_a).norm(dim=-1).mean().item())
    dist_b_to_b = float((q_fin_b - q_nom_b).norm(dim=-1).mean().item())
    dist_a_to_b = float((q_fin_a - q_nom_b).norm(dim=-1).mean().item())
    assert dist_a_to_a < dist_b_to_a
    assert dist_b_to_b < dist_a_to_b
