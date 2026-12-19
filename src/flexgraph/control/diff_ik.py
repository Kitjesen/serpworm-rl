"""Batched GPU Differential Inverse Kinematics, Analytical Body Jacobians, and Operational Space Control.

Provides vectorized PyTorch (CUDA/CPU, float32/float64, zero host sync) kinematic and dynamic
controllers matching ``ArticulationTree`` and ``FeatherstoneRefSolver`` conventions:

* Spatial geometric Jacobian rows ``0..2`` = world linear velocity ``v_lin_w = J_v @ qd``
  and rows ``3..5`` = world angular velocity ``omega_w = J_w @ qd`` (matching ``v_graph``).
* Quaternions follow FlexGraph native ``[x, y, z, w]`` convention.
* Supports all 5 FlexGraph joint types: ``JOINT_FREE``, ``JOINT_FIXED``, ``JOINT_REVOLUTE``,
  ``JOINT_PRISMATIC``, and ``JOINT_SPHERICAL`` (including child-frame body twist ``qd`` and
  geodesic cone-limit projection).
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import torch

from flexgraph.featherstone.tree import (
    ArticulationTree,
    JOINT_FIXED,
    JOINT_FREE,
    JOINT_PRISMATIC,
    JOINT_REVOLUTE,
    JOINT_SPHERICAL,
)
from flexgraph.lab.utils import configclass
from flexgraph.math3d import (
    quat_conj,
    quat_mul,
    quat_rotate,
    quat_to_mat,
    skew,
    stable_logq,
    unit,
)

__all__ = [
    'DifferentialIKCfg',
    'DifferentialIKController',
    'OperationalSpaceController',
    'OperationalSpaceControllerCfg',
    'compute_body_fk',
    'compute_body_jacobian',
    'compute_rnea',
]


class _TreeKinCache:
    """Device/dtype-resident static kinematic and inertial tables for an ``ArticulationTree``."""

    def __init__(self, tree: ArticulationTree, device: torch.device, dtype: torch.dtype) -> None:
        self.tree_uid = tree.tree_uid
        self.X_T_pos = torch.tensor(tree.X_T_pos, device=device, dtype=dtype)
        self.X_T_quat = unit(torch.tensor(tree.X_T_quat, device=device, dtype=dtype))
        self.anchor_b = torch.tensor(tree.anchor_b, device=device, dtype=dtype)
        self.axis_local = unit(torch.tensor(tree.axis_local, device=device, dtype=dtype))
        self.q_default = (
            torch.tensor(tree.q_default, device=device, dtype=dtype)
            if tree.n_q > 0
            else torch.zeros((0,), device=device, dtype=dtype)
        )
        self.q_min = list(tree.q_min)
        self.q_max = list(tree.q_max)
        self.has_limits = list(tree.has_limits)
        self.chains: list[tuple[int, ...]] = [
            tuple(reversed(tree.body_ancestors[b])) for b in range(tree.n_bodies)
        ]
        self.gravity = torch.tensor(tree.gravity, device=device, dtype=dtype)
        eye3 = torch.eye(3, device=device, dtype=dtype)
        i_sp: list[torch.Tensor] = []
        for b in range(tree.n_bodies):
            m = float(tree.mass[b])
            c = torch.tensor(tree.com[b], device=device, dtype=dtype)
            ic = torch.tensor(tree.I_body[b], device=device, dtype=dtype).reshape(3, 3)
            sc = skew(c)
            i0 = ic + m * ((c * c).sum() * eye3 - torch.outer(c, c))
            isp = torch.zeros((6, 6), device=device, dtype=dtype)
            isp[:3, :3] = i0
            isp[:3, 3:] = m * sc
            isp[3:, :3] = -m * sc
            isp[3:, 3:] = m * eye3
            i_sp.append(isp.unsqueeze(0))
        self.I_spatial = i_sp


_KIN_CACHE: dict[tuple[int, str, torch.dtype], _TreeKinCache] = {}


def _get_kin_cache(tree: ArticulationTree, device: torch.device, dtype: torch.dtype) -> _TreeKinCache:
    key = (tree.tree_uid, str(device), dtype)
    cached = _KIN_CACHE.get(key)
    if cached is None:
        if len(_KIN_CACHE) >= 64:
            _KIN_CACHE.pop(next(iter(_KIN_CACHE)))
        cached = _TreeKinCache(tree, device, dtype)
        _KIN_CACHE[key] = cached
    return cached


def _exp_rotvec(rotvec: torch.Tensor) -> torch.Tensor:
    """SO(3) exponential map ``exp(0.5 * rotvec)`` returning unit ``[x, y, z, w]`` quaternion."""
    half = 0.5 * rotvec
    angle_half = torch.linalg.vector_norm(half, dim=-1, keepdim=True)
    xyz = half * torch.sinc(angle_half / math.pi)
    w = torch.cos(angle_half)
    return unit(torch.cat((xyz, w), dim=-1))


def _resolve_body_idx(tree: ArticulationTree, body_idx: int, *, is_graph_body: bool = False) -> int:
    idx = int(body_idx)
    if is_graph_body:
        if idx < 0 or idx >= tree.n_bodies:
            raise IndexError(f'graph body_idx {idx} out of range [0, {tree.n_bodies})')
        return int(tree.graph_to_tree_body[idx])
    if idx < 0 or idx >= tree.n_bodies:
        raise IndexError(f'body_idx {idx} out of range [0, {tree.n_bodies})')
    return idx


def _coerce_offset(
    local_offset: Sequence[float] | torch.Tensor,
    batch: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    off = torch.as_tensor(local_offset, device=device, dtype=dtype)
    if off.ndim == 1:
        if off.shape != (3,):
            raise ValueError(f'local_offset must have shape (3,) or (B, 3), got {tuple(off.shape)}')
        return off.unsqueeze(0).expand(batch, 3)
    if off.ndim == 2 and off.shape == (batch, 3):
        return off
    if off.ndim == 2 and off.shape == (1, 3):
        return off.expand(batch, 3)
    raise ValueError(f'local_offset must have shape (3,) or ({batch}, 3), got {tuple(off.shape)}')


def _fk_chain(
    tree: ArticulationTree,
    cache: _TreeKinCache,
    q: torch.Tensor,
    body_tb: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """Compute world ``(p_w, q_w, R_w)`` in simulation frame along the ancestor chain of ``body_tb``."""
    B = q.shape[0]
    chain = cache.chains[body_tb]
    p_list: list[torch.Tensor] = []
    q_list: list[torch.Tensor] = []
    R_list: list[torch.Tensor] = []

    for k, b in enumerate(chain):
        jt = tree.joint_type[b]
        qo = tree.q_offset[b]
        if k == 0:
            if jt == JOINT_FREE:
                pb = q[:, qo : qo + 3]
                qb = unit(q[:, qo + 3 : qo + 7])
            else:
                pb = cache.X_T_pos[b].unsqueeze(0).expand(B, 3)
                qb = cache.X_T_quat[b].unsqueeze(0).expand(B, 4)
            Rb = quat_to_mat(qb)
        else:
            p_par = p_list[k - 1]
            q_par = q_list[k - 1]
            R_par = R_list[k - 1]
            q_t = cache.X_T_quat[b].unsqueeze(0).expand(B, 4)
            r_t = cache.X_T_pos[b].unsqueeze(0).expand(B, 3)

            if jt == JOINT_FIXED:
                q_rel = q_t
                r_p = r_t
            elif jt == JOINT_REVOLUTE:
                half = 0.5 * q[:, qo : qo + 1]
                ax = cache.axis_local[b].unsqueeze(0).expand(B, 3)
                q_j = torch.cat((ax * torch.sin(half), torch.cos(half)), dim=-1)
                q_rel = unit(quat_mul(q_t, q_j))
                r_p = r_t
            elif jt == JOINT_SPHERICAL:
                q_j = unit(q[:, qo : qo + 4])
                q_rel = unit(quat_mul(q_t, q_j))
                r_p = r_t
            else:  # JOINT_PRISMATIC
                disp = q[:, qo : qo + 1]
                q_rel = q_t
                ax = cache.axis_local[b].unsqueeze(0).expand(B, 3)
                ax_in_p = quat_rotate(q_t, ax)
                r_p = r_t + disp * ax_in_p

            pb = p_par + (R_par @ r_p.unsqueeze(-1)).squeeze(-1)
            qb = unit(quat_mul(q_par, q_rel))
            Rb = quat_to_mat(qb)

        p_list.append(pb)
        q_list.append(qb)
        R_list.append(Rb)

    return p_list, q_list, R_list


def compute_body_fk(
    tree: ArticulationTree,
    q: torch.Tensor,
    body_idx: int,
    local_offset: Sequence[float] | torch.Tensor = (0.0, 0.0, 0.0),
    *,
    is_graph_body: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized batched Forward Kinematics for any ``ArticulationTree`` body and local offset.

    Supports ``JOINT_FREE``, ``JOINT_FIXED``, ``JOINT_REVOLUTE``, ``JOINT_PRISMATIC``, and
    ``JOINT_SPHERICAL``, matching ``FeatherstoneRefSolver.fk`` world output ``x_graph`` when
    ``local_offset == (0, 0, 0)``.

    Args:
        tree: Compiled ``ArticulationTree``.
        q: Generalized coordinates ``[B, n_q]`` (or ``[n_q]``, promoted to ``B=1``).
        body_idx: Body index (tree body index by default, or graph body index if ``is_graph_body=True``).
        local_offset: Point offset in the body's frame ``(3,)`` or ``[B, 3]``.
        is_graph_body: Interpret ``body_idx`` as graph body index via ``tree.graph_to_tree_body``.

    Returns:
        Tuple ``(p_w [B, 3], q_w_xyzw [B, 4])`` in world coordinates.
    """
    q_b = q.unsqueeze(0) if q.ndim == 1 else q
    if q_b.ndim != 2 or q_b.shape[1] != tree.n_q:
        raise ValueError(f'Expected q shape (B, {tree.n_q}), got {tuple(q.shape)}')

    tb = _resolve_body_idx(tree, body_idx, is_graph_body=is_graph_body)
    cache = _get_kin_cache(tree, q_b.device, q_b.dtype)
    p_list, q_list, R_list = _fk_chain(tree, cache, q_b, tb)

    p_sim = p_list[-1]
    q_w = q_list[-1]
    R_w = R_list[-1]
    off_t = _coerce_offset(local_offset, q_b.shape[0], q_b.device, q_b.dtype)
    r_sim = off_t - cache.anchor_b[tb].unsqueeze(0)
    p_w = p_sim + (R_w @ r_sim.unsqueeze(-1)).squeeze(-1)
    return p_w, q_w


def compute_body_jacobian(
    tree: ArticulationTree,
    q: torch.Tensor,
    body_idx: int,
    local_offset: Sequence[float] | torch.Tensor = (0.0, 0.0, 0.0),
    *,
    is_graph_body: bool = False,
) -> torch.Tensor:
    """Vectorized batched 6D spatial geometric Jacobian ``[B, 6, n_v]``.

    Rows ``0..2`` map ``qd`` to world linear velocity ``dp_w/dt = J_v @ qd`` of the target
    point ``p_w``, and rows ``3..5`` map ``qd`` to world angular velocity ``omega_w = J_w @ qd``.
    Matches ``FeatherstoneRefSolver.fk`` velocity convention across all joint types.

    Args:
        tree: Compiled ``ArticulationTree``.
        q: Generalized coordinates ``[B, n_q]`` (or ``[n_q]``, promoted to ``B=1``).
        body_idx: Body index (tree body index by default, or graph body index if ``is_graph_body=True``).
        local_offset: Point offset in the body's frame ``(3,)`` or ``[B, 3]``.
        is_graph_body: Interpret ``body_idx`` as graph body index via ``tree.graph_to_tree_body``.

    Returns:
        Spatial geometric Jacobian tensor of shape ``[B, 6, n_v]``.
    """
    q_b = q.unsqueeze(0) if q.ndim == 1 else q
    if q_b.ndim != 2 or q_b.shape[1] != tree.n_q:
        raise ValueError(f'Expected q shape (B, {tree.n_q}), got {tuple(q.shape)}')

    B = q_b.shape[0]
    if tree.n_v == 0:
        return torch.zeros((B, 6, 0), device=q_b.device, dtype=q_b.dtype)

    tb = _resolve_body_idx(tree, body_idx, is_graph_body=is_graph_body)
    cache = _get_kin_cache(tree, q_b.device, q_b.dtype)
    p_list, _, R_list = _fk_chain(tree, cache, q_b, tb)

    p_sim = p_list[-1]
    R_end = R_list[-1]
    off_t = _coerce_offset(local_offset, B, q_b.device, q_b.dtype)
    r_sim = off_t - cache.anchor_b[tb].unsqueeze(0)
    p_target = p_sim + (R_end @ r_sim.unsqueeze(-1)).squeeze(-1)

    chain = cache.chains[tb]
    chain_kin = {b: (p_list[k], R_list[k]) for k, b in enumerate(chain)}

    col_blocks: list[torch.Tensor] = []
    for b in range(tree.n_bodies):
        nv_b = tree.n_v_body[b]
        if nv_b == 0:
            continue
        if b not in chain_kin:
            col_blocks.append(torch.zeros((B, 6, nv_b), device=q_b.device, dtype=q_b.dtype))
            continue

        p_j, R_j = chain_kin[b]
        jt = tree.joint_type[b]
        r_jt = p_target - p_j

        if jt == JOINT_FREE:
            r_exp = r_jt.unsqueeze(-1).expand(B, 3, 3)
            jv_rot = torch.linalg.cross(R_j, r_exp, dim=1)
            jw_lin = torch.zeros((B, 3, 3), device=q_b.device, dtype=q_b.dtype)
            j_ang = torch.cat((jv_rot, R_j), dim=1)   # [B, 6, 3]
            j_lin = torch.cat((R_j, jw_lin), dim=1)   # [B, 6, 3]
            col_blocks.append(torch.cat((j_ang, j_lin), dim=-1))
        elif jt == JOINT_SPHERICAL:
            r_exp = r_jt.unsqueeze(-1).expand(B, 3, 3)
            jv = torch.linalg.cross(R_j, r_exp, dim=1)
            col_blocks.append(torch.cat((jv, R_j), dim=1))
        elif jt == JOINT_REVOLUTE:
            ax_w = (R_j @ cache.axis_local[b].view(1, 3, 1)).squeeze(-1)
            jv = torch.linalg.cross(ax_w, r_jt, dim=-1)
            col_blocks.append(torch.cat((jv, ax_w), dim=-1).unsqueeze(-1))
        elif jt == JOINT_PRISMATIC:
            ax_w = (R_j @ cache.axis_local[b].view(1, 3, 1)).squeeze(-1)
            jw = torch.zeros((B, 3), device=q_b.device, dtype=q_b.dtype)
            col_blocks.append(torch.cat((ax_w, jw), dim=-1).unsqueeze(-1))
        else:
            col_blocks.append(torch.zeros((B, 6, nv_b), device=q_b.device, dtype=q_b.dtype))

    return torch.cat(col_blocks, dim=-1)


def _plucker_motion_b(E: torch.Tensor, r: torch.Tensor, vp: torch.Tensor) -> torch.Tensor:
    wp, up = vp[:, :3], vp[:, 3:]
    wi = (E @ wp.unsqueeze(-1)).squeeze(-1)
    ui = (E @ (up + torch.linalg.cross(wp, r, dim=-1)).unsqueeze(-1)).squeeze(-1)
    return torch.cat((wi, ui), dim=-1)


def _plucker_force_b(E: torch.Tensor, r: torch.Tensor, fi: torch.Tensor) -> torch.Tensor:
    ti, li = fi[:, :3], fi[:, 3:]
    lp = (E.mT @ li.unsqueeze(-1)).squeeze(-1)
    tp = (E.mT @ ti.unsqueeze(-1)).squeeze(-1) + torch.linalg.cross(r, lp, dim=-1)
    return torch.cat((tp, lp), dim=-1)


def _crm_b(v1: torch.Tensor, v2: torch.Tensor) -> torch.Tensor:
    w1, u1 = v1[:, :3], v1[:, 3:]
    w2, u2 = v2[:, :3], v2[:, 3:]
    return torch.cat(
        (
            torch.linalg.cross(w1, w2, dim=-1),
            torch.linalg.cross(w1, u2, dim=-1) + torch.linalg.cross(u1, w2, dim=-1),
        ),
        dim=-1,
    )


def _crf_b(v: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    w, u = v[:, :3], v[:, 3:]
    tau, lin = f[:, :3], f[:, 3:]
    return torch.cat(
        (
            torch.linalg.cross(w, tau, dim=-1) + torch.linalg.cross(u, lin, dim=-1),
            torch.linalg.cross(w, lin, dim=-1),
        ),
        dim=-1,
    )


def compute_rnea(
    tree: ArticulationTree,
    q: torch.Tensor,
    qd: torch.Tensor | None = None,
    qdd: torch.Tensor | None = None,
    *,
    mass_scale: float = 1.0,
) -> torch.Tensor:
    """Vectorized batched Recursive Newton-Euler Algorithm returning ``tau = M qdd + C(q, qd) [B, n_v]``.

    Matches ``FeatherstoneRefSolver.rnea`` across all 5 joint types with zero host sync.
    """
    q_b = q.unsqueeze(0) if q.ndim == 1 else q
    B = q_b.shape[0]
    dev, dt = q_b.device, q_b.dtype
    if tree.n_v == 0:
        return torch.zeros((B, 0), device=dev, dtype=dt)

    qd_b = torch.zeros((B, tree.n_v), device=dev, dtype=dt) if qd is None else (qd.unsqueeze(0) if qd.ndim == 1 else qd)
    qdd_b = torch.zeros((B, tree.n_v), device=dev, dtype=dt) if qdd is None else (qdd.unsqueeze(0) if qdd.ndim == 1 else qdd)
    cache = _get_kin_cache(tree, dev, dt)
    grav = cache.gravity.view(1, 3, 1).expand(B, 3, 1)
    eye3 = torch.eye(3, device=dev, dtype=dt).unsqueeze(0).expand(B, 3, 3)
    z3 = torch.zeros((B, 3), device=dev, dtype=dt)
    ms = float(mass_scale)

    q_w: list[torch.Tensor] = []
    E_rel: list[torch.Tensor] = []
    r_rel: list[torch.Tensor] = []
    v_b: list[torch.Tensor] = []
    a_b: list[torch.Tensor] = []
    f_b: list[torch.Tensor] = []

    for b in range(tree.n_bodies):
        jt = tree.joint_type[b]
        par = tree.parent[b]
        qo, vo = tree.q_offset[b], tree.v_offset[b]
        if jt == JOINT_FREE:
            qb = unit(q_b[:, qo + 3 : qo + 7])
            Rb = quat_to_mat(qb)
            Eb, rb = eye3, z3
            vb = qd_b[:, vo : vo + 6]
            ab = torch.cat((z3, -(Rb.mT @ grav).squeeze(-1)), dim=-1) + qdd_b[:, vo : vo + 6]
        elif par < 0:
            qb = cache.X_T_quat[b].unsqueeze(0).expand(B, 4)
            Rb = quat_to_mat(qb)
            Eb, rb = eye3, z3
            vb = torch.zeros((B, 6), device=dev, dtype=dt)
            ab = torch.cat((z3, -(Rb.mT @ grav).squeeze(-1)), dim=-1)
        else:
            q_t = cache.X_T_quat[b].unsqueeze(0).expand(B, 4)
            r_t = cache.X_T_pos[b].unsqueeze(0).expand(B, 3)
            ax = cache.axis_local[b].unsqueeze(0).expand(B, 3)
            if jt == JOINT_FIXED:
                q_rel, rp = q_t, r_t
                vj = torch.zeros((B, 6), device=dev, dtype=dt)
                aj = vj
            elif jt == JOINT_REVOLUTE:
                half = 0.5 * q_b[:, qo : qo + 1]
                q_j = torch.cat((ax * torch.sin(half), torch.cos(half)), dim=-1)
                q_rel, rp = unit(quat_mul(q_t, q_j)), r_t
                vj = torch.cat((ax * qd_b[:, vo : vo + 1], z3), dim=-1)
                aj = torch.cat((ax * qdd_b[:, vo : vo + 1], z3), dim=-1)
            elif jt == JOINT_SPHERICAL:
                q_rel, rp = unit(quat_mul(q_t, unit(q_b[:, qo : qo + 4]))), r_t
                vj = torch.cat((qd_b[:, vo : vo + 3], z3), dim=-1)
                aj = torch.cat((qdd_b[:, vo : vo + 3], z3), dim=-1)
            else:  # JOINT_PRISMATIC
                q_rel = q_t
                rp = r_t + q_b[:, qo : qo + 1] * quat_rotate(q_t, ax)
                vj = torch.cat((z3, ax * qd_b[:, vo : vo + 1]), dim=-1)
                aj = torch.cat((z3, ax * qdd_b[:, vo : vo + 1]), dim=-1)
            R_rel = quat_to_mat(q_rel)
            Eb, rb = R_rel.mT, rp
            qb = unit(quat_mul(q_w[par], q_rel))
            vb = _plucker_motion_b(Eb, rb, v_b[par]) + vj
            ab = _plucker_motion_b(Eb, rb, a_b[par]) + aj + _crm_b(vb, vj)

        i_m = cache.I_spatial[b] * ms
        ia = (i_m @ ab.unsqueeze(-1)).squeeze(-1)
        iv = (i_m @ vb.unsqueeze(-1)).squeeze(-1)
        fb = ia + _crf_b(vb, iv)
        q_w.append(qb)
        E_rel.append(Eb)
        r_rel.append(rb)
        v_b.append(vb)
        a_b.append(ab)
        f_b.append(fb)

    tau_cols: list[torch.Tensor | None] = [None] * tree.n_bodies
    for b in range(tree.n_bodies - 1, -1, -1):
        jt = tree.joint_type[b]
        fb = f_b[b]
        if jt == JOINT_FREE:
            tau_cols[b] = fb
        elif jt == JOINT_SPHERICAL:
            tau_cols[b] = fb[:, :3]
        elif jt == JOINT_REVOLUTE:
            ax = cache.axis_local[b].unsqueeze(0).expand(B, 3)
            tau_cols[b] = (ax * fb[:, :3]).sum(dim=-1, keepdim=True)
        elif jt == JOINT_PRISMATIC:
            ax = cache.axis_local[b].unsqueeze(0).expand(B, 3)
            tau_cols[b] = (ax * fb[:, 3:]).sum(dim=-1, keepdim=True)
        par = tree.parent[b]
        if par >= 0:
            f_b[par] = f_b[par] + _plucker_force_b(E_rel[b], r_rel[b], fb)

    return torch.cat([c for c in tau_cols if c is not None], dim=-1)


def _joint_tangent_error(
    tree: ArticulationTree,
    cache: _TreeKinCache,
    q: torch.Tensor,
    q_nominal: torch.Tensor,
) -> torch.Tensor:
    """Compute tangent-space joint displacement moving ``q`` toward ``q_nominal`` (shape ``[B, n_v]``)."""
    B = q.shape[0]
    if tree.n_v == 0:
        return torch.zeros((B, 0), device=q.device, dtype=q.dtype)

    blocks: list[torch.Tensor] = []
    for b in range(tree.n_bodies):
        nv_b = tree.n_v_body[b]
        if nv_b == 0:
            continue
        jt = tree.joint_type[b]
        qo = tree.q_offset[b]
        if jt == JOINT_FREE:
            p_cur = q[:, qo : qo + 3]
            q_cur = unit(q[:, qo + 3 : qo + 7])
            p_nom = q_nominal[:, qo : qo + 3]
            q_nom = unit(q_nominal[:, qo + 3 : qo + 7])
            q_inv = quat_conj(q_cur)
            e_rot_b = stable_logq(quat_mul(q_inv, q_nom))
            e_lin_b = quat_rotate(q_inv, p_nom - p_cur)
            blocks.append(torch.cat((e_rot_b, e_lin_b), dim=-1))
        elif jt == JOINT_SPHERICAL:
            q_cur = unit(q[:, qo : qo + 4])
            q_nom = unit(q_nominal[:, qo : qo + 4])
            blocks.append(stable_logq(quat_mul(quat_conj(q_cur), q_nom)))
        else:  # 1-DoF revolute or prismatic
            blocks.append(q_nominal[:, qo : qo + 1] - q[:, qo : qo + 1])

    return torch.cat(blocks, dim=-1)


def _integrate_generalized_coords(
    tree: ArticulationTree,
    cache: _TreeKinCache,
    q: torch.Tensor,
    dq: torch.Tensor,
) -> torch.Tensor:
    """Integrate tangent step ``dq [B, n_v]`` onto ``q [B, n_q]`` with 1-DoF & spherical cone limits."""
    if tree.n_q == 0:
        return q
    blocks: list[torch.Tensor] = []
    B = q.shape[0]

    for b in range(tree.n_bodies):
        nq_b = tree.n_q_body[b]
        if nq_b == 0:
            continue
        jt = tree.joint_type[b]
        qo = tree.q_offset[b]
        vo = tree.v_offset[b]

        if jt == JOINT_FREE:
            p_old = q[:, qo : qo + 3]
            q_old = unit(q[:, qo + 3 : qo + 7])
            dv_ang = dq[:, vo : vo + 3]
            dv_lin = dq[:, vo + 3 : vo + 6]
            p_new = p_old + quat_rotate(q_old, dv_lin)
            q_new = unit(quat_mul(q_old, _exp_rotvec(dv_ang)))
            blocks.append(torch.cat((p_new, q_new), dim=-1))
        elif jt == JOINT_SPHERICAL:
            q_old = unit(q[:, qo : qo + 4])
            dv = dq[:, vo : vo + 3]
            q_new = unit(quat_mul(q_old, _exp_rotvec(dv)))
            if cache.has_limits[b] and cache.q_max[b] < 1e8:
                q_ref = cache.q_default[qo : qo + 4].unsqueeze(0).expand(B, 4)
                q_rel = quat_mul(quat_conj(q_ref), q_new)
                rotvec = stable_logq(q_rel)
                theta = torch.linalg.vector_norm(rotvec, dim=-1, keepdim=True)
                theta_max = cache.q_max[b]
                scale = (theta_max / theta.clamp_min(1e-12)).clamp_max(1.0)
                q_clamped = unit(quat_mul(q_ref, _exp_rotvec(rotvec * scale)))
                q_new = torch.where(theta > theta_max, q_clamped, q_new)
            blocks.append(q_new)
        else:  # JOINT_REVOLUTE or JOINT_PRISMATIC
            q_new = q[:, qo : qo + 1] + dq[:, vo : vo + 1]
            if cache.has_limits[b]:
                q_new = q_new.clamp(min=cache.q_min[b], max=cache.q_max[b])
            blocks.append(q_new)

    return torch.cat(blocks, dim=-1)


@configclass
class DifferentialIKCfg:
    """Configuration for batched GPU Differential Inverse Kinematics."""

    command_type: str = 'pose'       # 'pose' | 'position'
    ik_method: str = 'dls'           # 'dls' | 'pinv' | 'svd' | 'trans'
    ik_params: dict[str, Any] = {}
    use_relative_mode: bool = False
    nullspace_gain: float = 0.0
    pos_gain: float = 1.0
    rot_gain: float = 1.0
    max_step_norm: float | None = None


class DifferentialIKController:
    """Batched GPU Differential Inverse Kinematics controller supporting SE(3), nullspace & spherical joints."""

    def __init__(
        self,
        cfg: DifferentialIKCfg,
        tree_or_num_envs: ArticulationTree | int | None = None,
        device_or_tree: str | torch.device | ArticulationTree | None = None,
        *,
        tree: ArticulationTree | None = None,
        body_idx: int | None = None,
        local_offset: Sequence[float] | torch.Tensor = (0.0, 0.0, 0.0),
        is_graph_body: bool = False,
        num_envs: int | None = None,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        cmd_t = str(cfg.command_type).lower().strip()
        if cmd_t not in ('pose', 'position'):
            raise ValueError(f"command_type must be 'pose' or 'position', got {cfg.command_type!r}")
        ik_m = str(cfg.ik_method).lower().strip()
        if ik_m not in ('dls', 'pinv', 'svd', 'trans'):
            raise ValueError(f"ik_method must be 'dls', 'pinv', 'svd', or 'trans', got {cfg.ik_method!r}")

        self.cfg = cfg
        self._command_type = cmd_t
        self._ik_method = ik_m

        if isinstance(tree_or_num_envs, ArticulationTree):
            resolved_tree = tree_or_num_envs
            resolved_envs = num_envs
            resolved_dev = device if device is not None else (
                device_or_tree if not isinstance(device_or_tree, ArticulationTree) else None
            )
        elif isinstance(tree_or_num_envs, int):
            resolved_envs = tree_or_num_envs
            resolved_tree = tree if tree is not None else (
                device_or_tree if isinstance(device_or_tree, ArticulationTree) else None
            )
            resolved_dev = device if device is not None else (
                device_or_tree if not isinstance(device_or_tree, ArticulationTree) else None
            )
        else:
            resolved_tree = tree
            resolved_envs = num_envs
            resolved_dev = device

        self.tree: ArticulationTree | None = resolved_tree
        self.num_envs: int | None = int(resolved_envs) if resolved_envs is not None else None
        self.device: torch.device | None = torch.device(resolved_dev) if resolved_dev is not None else None
        self.dtype: torch.dtype | None = dtype
        self.local_offset = local_offset
        self.is_graph_body = bool(is_graph_body)
        if self.tree is not None:
            self.body_idx: int = (self.tree.n_bodies - 1) if body_idx is None else int(body_idx)
        else:
            self.body_idx = 0 if body_idx is None else int(body_idx)

        self._ee_pos_des: torch.Tensor | None = None
        self._ee_quat_des: torch.Tensor | None = None
        self._raw_delta_cmd: torch.Tensor | None = None
        self._cmd_resolved: bool = False

    @property
    def action_dim(self) -> int:
        if self._command_type == 'position':
            return 3
        return 6 if self.cfg.use_relative_mode else 7

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        if env_ids is None:
            self._ee_pos_des = None
            self._ee_quat_des = None
            self._raw_delta_cmd = None
            self._cmd_resolved = False
            return
        if self._ee_pos_des is not None:
            self._ee_pos_des[env_ids] = 0.0
        if self._ee_quat_des is not None:
            self._ee_quat_des[env_ids] = 0.0
            self._ee_quat_des[env_ids, 3] = 1.0
        if self._raw_delta_cmd is not None:
            self._raw_delta_cmd[env_ids] = 0.0

    def _to_batch_tensor(self, val: torch.Tensor | Sequence[float], ref: torch.Tensor | None = None) -> torch.Tensor:
        dev = ref.device if ref is not None else self.device
        dt = ref.dtype if ref is not None else self.dtype
        t = torch.as_tensor(val, device=dev, dtype=dt)
        if t.ndim == 1:
            t = t.unsqueeze(0)
            if self.num_envs is not None and self.num_envs > 1:
                t = t.expand(self.num_envs, -1)
        return t

    def set_command(
        self,
        command: torch.Tensor,
        ee_pos: torch.Tensor | None = None,
        ee_quat: torch.Tensor | None = None,
    ) -> None:
        """Set target end-effector command (absolute ``[B, 3]``/``[B, 7]`` or relative delta ``[B, 3]``/``[B, 6]``)."""
        cmd = self._to_batch_tensor(command)
        B = cmd.shape[0]

        if self._command_type == 'position':
            if cmd.shape[1] != 3:
                raise ValueError(f"Position command must have shape (B, 3), got {tuple(command.shape)}")
            if self.cfg.use_relative_mode:
                if ee_pos is not None:
                    p_cur = self._to_batch_tensor(ee_pos, cmd)
                    self._ee_pos_des = p_cur + cmd
                    self._ee_quat_des = None
                    self._raw_delta_cmd = None
                    self._cmd_resolved = True
                else:
                    self._raw_delta_cmd = cmd
                    self._ee_pos_des = None
                    self._ee_quat_des = None
                    self._cmd_resolved = False
            else:
                self._ee_pos_des = cmd
                self._ee_quat_des = None
                self._raw_delta_cmd = None
                self._cmd_resolved = True
            return

        # command_type == 'pose'
        if self.cfg.use_relative_mode:
            if cmd.shape[1] not in (6, 7):
                raise ValueError(f"Relative pose command must have shape (B, 6) or (B, 7), got {tuple(command.shape)}")
            if ee_pos is not None and ee_quat is not None:
                p_cur = self._to_batch_tensor(ee_pos, cmd)
                q_cur = unit(self._to_batch_tensor(ee_quat, cmd))
                self._ee_pos_des = p_cur + cmd[:, :3]
                dq_rot = _exp_rotvec(cmd[:, 3:6]) if cmd.shape[1] == 6 else unit(cmd[:, 3:7])
                self._ee_quat_des = unit(quat_mul(dq_rot, q_cur))
                self._raw_delta_cmd = None
                self._cmd_resolved = True
            else:
                self._raw_delta_cmd = cmd
                self._ee_pos_des = None
                self._ee_quat_des = None
                self._cmd_resolved = False
            return

        # Absolute pose
        if cmd.shape[1] == 7:
            self._ee_pos_des = cmd[:, :3]
            self._ee_quat_des = unit(cmd[:, 3:7])
        elif cmd.shape[1] == 3 and ee_quat is not None:
            q_cur = unit(self._to_batch_tensor(ee_quat, cmd))
            if q_cur.shape[0] == 1 and B > 1:
                q_cur = q_cur.expand(B, 4)
            self._ee_pos_des = cmd
            self._ee_quat_des = q_cur
        else:
            raise ValueError(f"Absolute pose command must have shape (B, 7), got {tuple(command.shape)}")
        self._raw_delta_cmd = None
        self._cmd_resolved = True

    def _solve_ik_step(
        self,
        J_eff: torch.Tensor,
        dx: torch.Tensor,
        e_null: torch.Tensor | None,
    ) -> torch.Tensor:
        B, m, nv = J_eff.shape
        params = self.cfg.ik_params or {}
        ns_gain = float(self.cfg.nullspace_gain)
        use_ns = (ns_gain > 0.0) and (e_null is not None) and (nv > 0)
        method = self._ik_method

        if method == 'dls':
            lam = float(params.get('lambda_val', params.get('damping', 0.05)))
            eye_m = torch.eye(m, device=J_eff.device, dtype=J_eff.dtype).unsqueeze(0).expand(B, m, m)
            A = J_eff @ J_eff.mT + (lam * lam) * eye_m
            if use_ns:
                rhs = torch.cat((dx.unsqueeze(-1), J_eff), dim=-1)  # [B, m, 1 + nv]
                sol, _ = torch.linalg.solve_ex(A, rhs, check_errors=False)
                dq = (J_eff.mT @ sol[:, :, :1]).squeeze(-1)
                J_pinv_J = J_eff.mT @ sol[:, :, 1:]
                eye_nv = torch.eye(nv, device=J_eff.device, dtype=J_eff.dtype).unsqueeze(0)
                N = eye_nv - J_pinv_J
                dq = dq + ns_gain * (N @ e_null.unsqueeze(-1)).squeeze(-1)  # type: ignore[union-attr]
            else:
                sol, _ = torch.linalg.solve_ex(A, dx.unsqueeze(-1), check_errors=False)
                dq = (J_eff.mT @ sol).squeeze(-1)
            return dq

        if method == 'svd':
            k_val = float(params.get('k_val', 1.0))
            min_sv = float(params.get('min_singular_value', 1e-5))
            U, S, Vh = torch.linalg.svd(J_eff, full_matrices=False)
            active = S > min_sv
            S_inv = torch.where(active, 1.0 / S.clamp_min(min_sv), torch.zeros_like(S))
            ut_dx = (U.mT @ dx.unsqueeze(-1)).squeeze(-1)
            dq = k_val * (Vh.mT @ (S_inv * ut_dx).unsqueeze(-1)).squeeze(-1)
            if use_ns:
                mask_sv = active.to(dtype=J_eff.dtype)
                proj = Vh.mT @ (mask_sv.unsqueeze(-1) * Vh)
                eye_nv = torch.eye(nv, device=J_eff.device, dtype=J_eff.dtype).unsqueeze(0)
                N = eye_nv - proj
                dq = dq + ns_gain * (N @ e_null.unsqueeze(-1)).squeeze(-1)  # type: ignore[union-attr]
            return dq

        if method == 'pinv':
            k_val = float(params.get('k_val', 1.0))
            rcond = float(params.get('rcond', 1e-4))
            J_pinv = torch.linalg.pinv(J_eff, rcond=rcond)
            dq = k_val * (J_pinv @ dx.unsqueeze(-1)).squeeze(-1)
            if use_ns:
                eye_nv = torch.eye(nv, device=J_eff.device, dtype=J_eff.dtype).unsqueeze(0)
                N = eye_nv - J_pinv @ J_eff
                dq = dq + ns_gain * (N @ e_null.unsqueeze(-1)).squeeze(-1)  # type: ignore[union-attr]
            return dq

        # method == 'trans'
        g = (J_eff.mT @ dx.unsqueeze(-1)).squeeze(-1)
        if 'k_val' in params and not bool(params.get('adaptive', False)):
            dq = float(params['k_val']) * g
        else:
            Jg = (J_eff @ g.unsqueeze(-1)).squeeze(-1)
            g2 = (g * g).sum(dim=-1)
            Jg2 = (Jg * Jg).sum(dim=-1)
            max_alpha = float(params.get('max_alpha', 2.0))
            alpha = (g2 / Jg2.clamp_min(1e-12)).clamp(max=max_alpha)
            k_val = float(params.get('k_val', 1.0))
            dq = k_val * alpha.unsqueeze(-1) * g
        if use_ns:
            J_pinv = torch.linalg.pinv(J_eff, rcond=float(params.get('rcond', 1e-4)))
            eye_nv = torch.eye(nv, device=J_eff.device, dtype=J_eff.dtype).unsqueeze(0)
            N = eye_nv - J_pinv @ J_eff
            dq = dq + ns_gain * (N @ e_null.unsqueeze(-1)).squeeze(-1)  # type: ignore[union-attr]
        return dq

    def compute(
        self,
        q: torch.Tensor,
        body_pos: torch.Tensor | None = None,
        body_quat: torch.Tensor | None = None,
        J: torch.Tensor | None = None,
        q_nominal: torch.Tensor | None = None,
        joint_mask: torch.Tensor | Sequence[bool] | Sequence[float] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute one differential IK step returning ``(q_des [B, n_q], dq [B, n_v])``."""
        q_b = q.unsqueeze(0) if q.ndim == 1 else q
        B = q_b.shape[0]
        dev, dt = q_b.device, q_b.dtype

        if body_pos is None or body_quat is None:
            if self.tree is None:
                raise ValueError('body_pos and body_quat must be provided when controller has no ArticulationTree')
            p_cur, q_cur = compute_body_fk(
                self.tree, q_b, self.body_idx, self.local_offset, is_graph_body=self.is_graph_body
            )
        else:
            p_cur = self._to_batch_tensor(body_pos, q_b)
            q_cur = unit(self._to_batch_tensor(body_quat, q_b))

        if J is None:
            if self.tree is None:
                raise ValueError('J must be provided when controller has no ArticulationTree')
            J_full = compute_body_jacobian(
                self.tree, q_b, self.body_idx, self.local_offset, is_graph_body=self.is_graph_body
            )
        else:
            J_full = J.unsqueeze(0) if J.ndim == 2 else J
            if J_full.device != dev or J_full.dtype != dt:
                J_full = J_full.to(device=dev, dtype=dt)

        nv = J_full.shape[2]

        # Resolve relative target on the fly if set_command() was called without ee_pos/ee_quat
        if not self._cmd_resolved:
            if self._raw_delta_cmd is None:
                raise RuntimeError('DifferentialIKController.set_command() must be called before compute()')
            delta = self._raw_delta_cmd.to(device=dev, dtype=dt)
            if delta.shape[0] == 1 and B > 1:
                delta = delta.expand(B, -1)
            ee_pos_des = p_cur + delta[:, :3]
            if self._command_type == 'pose':
                dq_rot = _exp_rotvec(delta[:, 3:6]) if delta.shape[1] == 6 else unit(delta[:, 3:7])
                ee_quat_des = unit(quat_mul(dq_rot, q_cur))
            else:
                ee_quat_des = None
        else:
            assert self._ee_pos_des is not None
            ee_pos_des = self._ee_pos_des.to(device=dev, dtype=dt)
            if ee_pos_des.shape[0] == 1 and B > 1:
                ee_pos_des = ee_pos_des.expand(B, -1)
            if self._ee_quat_des is not None:
                ee_quat_des = self._ee_quat_des.to(device=dev, dtype=dt)
                if ee_quat_des.shape[0] == 1 and B > 1:
                    ee_quat_des = ee_quat_des.expand(B, -1)
            else:
                ee_quat_des = None

        pos_err = (ee_pos_des - p_cur) * float(self.cfg.pos_gain)
        if self._command_type == 'position':
            dx = pos_err
            J_task = J_full[:, :3, :]
        else:
            assert ee_quat_des is not None
            rot_err = stable_logq(quat_mul(ee_quat_des, quat_conj(q_cur))) * float(self.cfg.rot_gain)
            dx = torch.cat((pos_err, rot_err), dim=-1)
            J_task = J_full

        if joint_mask is not None:
            m_t = torch.as_tensor(joint_mask, device=dev, dtype=dt)
            if m_t.ndim == 1:
                m_t = m_t.unsqueeze(0).expand(B, nv)
            mask_f = m_t
        else:
            mask_f = None

        J_eff = J_task if mask_f is None else (J_task * mask_f.unsqueeze(1))

        cache = _get_kin_cache(self.tree, dev, dt) if self.tree is not None else None
        e_null: torch.Tensor | None = None
        if float(self.cfg.nullspace_gain) > 0.0 and nv > 0:
            if self.tree is not None and cache is not None:
                if q_nominal is None:
                    q_nom = cache.q_default.unsqueeze(0).expand(B, -1)
                else:
                    q_nom = self._to_batch_tensor(q_nominal, q_b)
                    if q_nom.shape[0] == 1 and B > 1:
                        q_nom = q_nom.expand(B, -1)
                e_null = _joint_tangent_error(self.tree, cache, q_b, q_nom)
            elif q_nominal is not None and q_b.shape[1] == nv:
                q_nom = self._to_batch_tensor(q_nominal, q_b)
                if q_nom.shape[0] == 1 and B > 1:
                    q_nom = q_nom.expand(B, -1)
                e_null = q_nom - q_b
            if e_null is not None and mask_f is not None:
                e_null = e_null * mask_f

        if nv == 0:
            dq = torch.zeros((B, 0), device=dev, dtype=dt)
        else:
            dq = self._solve_ik_step(J_eff, dx, e_null)
            if mask_f is not None:
                dq = dq * mask_f
            if self.cfg.max_step_norm is not None:
                max_n = float(self.cfg.max_step_norm)
                dn = torch.linalg.vector_norm(dq, dim=-1, keepdim=True)
                scale = (max_n / dn.clamp_min(1e-12)).clamp_max(1.0)
                dq = dq * scale

        if self.tree is not None and cache is not None:
            q_des = _integrate_generalized_coords(self.tree, cache, q_b, dq)
        elif q_b.shape[1] == nv:
            q_des = q_b + dq
        else:
            raise ValueError('ArticulationTree is required to integrate SE(3)/spherical generalized coordinates')

        return q_des, dq


def _gain_tensor(val: float | Sequence[float], dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    t = torch.as_tensor(val, device=device, dtype=dtype)
    if t.ndim == 0:
        return t.expand(dim)
    if t.shape != (dim,):
        raise ValueError(f'Gain must be scalar or shape ({dim},), got {tuple(t.shape)}')
    return t


@configclass
class OperationalSpaceControllerCfg:
    """Configuration for batched GPU Operational Space Control (OSC)."""

    command_type: str = 'pose'          # 'pose' | 'position'
    motion_stiffness: float | Sequence[float] = 150.0
    motion_damping_ratio: float | Sequence[float] = 1.0
    rot_stiffness: float | Sequence[float] | None = None
    rot_damping_ratio: float | Sequence[float] | None = None
    nullspace_stiffness: float = 10.0
    nullspace_damping: float = 2.0
    regularization: float = 1e-6
    inertial_decoupling: bool = True
    gravity_compensation: bool = True
    use_relative_mode: bool = False


class OperationalSpaceController:
    """Batched GPU Operational Space Controller (Khatib 1987) with dynamically consistent nullspace.

    Computes:
      * Task-space inertia: ``Lambda = inv(J @ M^{-1} @ J^T + reg * I)``
      * Dynamically consistent generalized inverse: ``J_bar = M^{-1} @ J^T @ Lambda``
      * Torque null-space projector: ``N^T = I - J^T @ J_bar^T``
      * Joint torque command: ``tau = J^T @ Lambda @ a_task_des + N^T @ tau_null + c_bias``
    """

    def __init__(
        self,
        cfg: OperationalSpaceControllerCfg | None = None,
        tree: ArticulationTree | None = None,
        *,
        regularization: float | None = None,
        num_envs: int | None = None,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else OperationalSpaceControllerCfg()
        cmd_t = str(self.cfg.command_type).lower().strip()
        if cmd_t not in ('pose', 'position'):
            raise ValueError(f"command_type must be 'pose' or 'position', got {self.cfg.command_type!r}")
        self._command_type = cmd_t
        self.tree = tree
        self.regularization = float(self.cfg.regularization if regularization is None else regularization)
        self.num_envs = int(num_envs) if num_envs is not None else None
        self.device = torch.device(device) if device is not None else None
        self.dtype = dtype

        self._ee_pos_des: torch.Tensor | None = None
        self._ee_quat_des: torch.Tensor | None = None
        self._raw_delta_cmd: torch.Tensor | None = None
        self._cmd_resolved: bool = False

    def reset(self) -> None:
        self._ee_pos_des = None
        self._ee_quat_des = None
        self._raw_delta_cmd = None
        self._cmd_resolved = False

    def _to_batch_tensor(self, val: torch.Tensor | Sequence[float], ref: torch.Tensor | None = None) -> torch.Tensor:
        dev = ref.device if ref is not None else self.device
        dt = ref.dtype if ref is not None else self.dtype
        t = torch.as_tensor(val, device=dev, dtype=dt)
        if t.ndim == 1:
            t = t.unsqueeze(0)
            if self.num_envs is not None and self.num_envs > 1:
                t = t.expand(self.num_envs, -1)
        return t

    def set_command(
        self,
        command: torch.Tensor,
        ee_pos: torch.Tensor | None = None,
        ee_quat: torch.Tensor | None = None,
    ) -> None:
        """Set target end-effector command for pose/position tracking mode."""
        cmd = self._to_batch_tensor(command)
        B = cmd.shape[0]
        if self._command_type == 'position':
            if cmd.shape[1] != 3:
                raise ValueError(f"Position command must have shape (B, 3), got {tuple(command.shape)}")
            if self.cfg.use_relative_mode:
                if ee_pos is not None:
                    self._ee_pos_des = self._to_batch_tensor(ee_pos, cmd) + cmd
                    self._ee_quat_des = None
                    self._raw_delta_cmd = None
                    self._cmd_resolved = True
                else:
                    self._raw_delta_cmd = cmd
                    self._ee_pos_des = None
                    self._ee_quat_des = None
                    self._cmd_resolved = False
            else:
                self._ee_pos_des = cmd
                self._ee_quat_des = None
                self._raw_delta_cmd = None
                self._cmd_resolved = True
            return

        if self.cfg.use_relative_mode:
            if cmd.shape[1] not in (6, 7):
                raise ValueError(f"Relative pose command must have shape (B, 6) or (B, 7), got {tuple(command.shape)}")
            if ee_pos is not None and ee_quat is not None:
                p_cur = self._to_batch_tensor(ee_pos, cmd)
                q_cur = unit(self._to_batch_tensor(ee_quat, cmd))
                self._ee_pos_des = p_cur + cmd[:, :3]
                dq_rot = _exp_rotvec(cmd[:, 3:6]) if cmd.shape[1] == 6 else unit(cmd[:, 3:7])
                self._ee_quat_des = unit(quat_mul(dq_rot, q_cur))
                self._raw_delta_cmd = None
                self._cmd_resolved = True
            else:
                self._raw_delta_cmd = cmd
                self._ee_pos_des = None
                self._ee_quat_des = None
                self._cmd_resolved = False
            return

        if cmd.shape[1] == 7:
            self._ee_pos_des = cmd[:, :3]
            self._ee_quat_des = unit(cmd[:, 3:7])
        elif cmd.shape[1] == 3 and ee_quat is not None:
            q_cur = unit(self._to_batch_tensor(ee_quat, cmd))
            if q_cur.shape[0] == 1 and B > 1:
                q_cur = q_cur.expand(B, 4)
            self._ee_pos_des = cmd
            self._ee_quat_des = q_cur
        else:
            raise ValueError(f"Absolute pose command must have shape (B, 7), got {tuple(command.shape)}")
        self._raw_delta_cmd = None
        self._cmd_resolved = True

    def compute_task_inertia_and_nullspace(
        self,
        M: torch.Tensor,
        J: torch.Tensor,
        reg: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute ``(Lambda [B, m, m], J_bar [B, n_v, m], N_T [B, n_v, n_v])`` with zero host sync."""
        B, m, nv = J.shape
        dev, dt = M.device, M.dtype
        r = self.regularization if reg is None else float(reg)

        eye_m = torch.eye(m, device=dev, dtype=dt).unsqueeze(0).expand(B, m, m)
        eye_nv = torch.eye(nv, device=dev, dtype=dt).unsqueeze(0).expand(B, nv, nv)

        M_inv_JT, _ = torch.linalg.solve_ex(M, J.mT, check_errors=False)  # [B, n_v, m]
        A_reg = J @ M_inv_JT + r * eye_m                                  # [B, m, m]
        Lambda, _ = torch.linalg.solve_ex(A_reg, eye_m, check_errors=False)
        Lambda = 0.5 * (Lambda + Lambda.mT)
        J_bar = M_inv_JT @ Lambda                                         # [B, n_v, m]
        N_T = eye_nv - J.mT @ J_bar.mT                                    # [B, n_v, n_v]
        return Lambda, J_bar, N_T

    def _compute_task_accel(
        self,
        J: torch.Tensor,
        ee_pos: torch.Tensor,
        ee_quat: torch.Tensor | None,
        ee_vel: torch.Tensor | None,
        qd: torch.Tensor | None,
    ) -> torch.Tensor:
        B, m, _ = J.shape
        dev, dt = J.device, J.dtype

        if ee_vel is None:
            if qd is not None:
                v_cur = (J @ qd.unsqueeze(-1)).squeeze(-1)
            else:
                v_cur = torch.zeros((B, m), device=dev, dtype=dt)
        else:
            v_cur = self._to_batch_tensor(ee_vel, J)

        if not self._cmd_resolved:
            if self._raw_delta_cmd is None:
                raise RuntimeError('Provide a_task_des or call set_command() before compute()')
            delta = self._raw_delta_cmd.to(device=dev, dtype=dt)
            if delta.shape[0] == 1 and B > 1:
                delta = delta.expand(B, -1)
            ee_pos_des = ee_pos + delta[:, :3]
            if self._command_type == 'pose':
                assert ee_quat is not None
                dq_rot = _exp_rotvec(delta[:, 3:6]) if delta.shape[1] == 6 else unit(delta[:, 3:7])
                ee_quat_des = unit(quat_mul(dq_rot, ee_quat))
            else:
                ee_quat_des = None
        else:
            assert self._ee_pos_des is not None
            ee_pos_des = self._ee_pos_des.to(device=dev, dtype=dt)
            if ee_pos_des.shape[0] == 1 and B > 1:
                ee_pos_des = ee_pos_des.expand(B, -1)
            if self._ee_quat_des is not None:
                ee_quat_des = self._ee_quat_des.to(device=dev, dtype=dt)
                if ee_quat_des.shape[0] == 1 and B > 1:
                    ee_quat_des = ee_quat_des.expand(B, -1)
            else:
                ee_quat_des = None

        kp_p = _gain_tensor(self.cfg.motion_stiffness, 3, dev, dt)
        zeta_p = _gain_tensor(self.cfg.motion_damping_ratio, 3, dev, dt)
        kd_p = 2.0 * zeta_p * torch.sqrt(kp_p.clamp_min(0.0))

        e_pos = ee_pos_des - ee_pos
        a_pos = kp_p.unsqueeze(0) * e_pos - kd_p.unsqueeze(0) * v_cur[:, :3]
        if self._command_type == 'position' or m == 3:
            return a_pos

        assert ee_quat is not None and ee_quat_des is not None
        kp_r_val = self.cfg.motion_stiffness if self.cfg.rot_stiffness is None else self.cfg.rot_stiffness
        zr_val = self.cfg.motion_damping_ratio if self.cfg.rot_damping_ratio is None else self.cfg.rot_damping_ratio
        kp_r = _gain_tensor(kp_r_val, 3, dev, dt)
        zeta_r = _gain_tensor(zr_val, 3, dev, dt)
        kd_r = 2.0 * zeta_r * torch.sqrt(kp_r.clamp_min(0.0))

        e_rot = stable_logq(quat_mul(ee_quat_des, quat_conj(ee_quat)))
        a_rot = kp_r.unsqueeze(0) * e_rot - kd_r.unsqueeze(0) * v_cur[:, 3:6]
        return torch.cat((a_pos, a_rot), dim=-1)

    def compute(
        self,
        M: torch.Tensor,
        c_bias: torch.Tensor,
        J: torch.Tensor,
        a_task_des: torch.Tensor | None = None,
        *,
        tau_null: torch.Tensor | None = None,
        ee_pos: torch.Tensor | None = None,
        ee_quat: torch.Tensor | None = None,
        ee_vel: torch.Tensor | None = None,
        q: torch.Tensor | None = None,
        qd: torch.Tensor | None = None,
        q_nominal: torch.Tensor | None = None,
        j_dot_qd: torch.Tensor | None = None,
        reg: float | None = None,
        return_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute dynamically consistent operational space joint torque command ``tau``.

        Args:
            M: Joint-space inertia matrix ``[B, n_v, n_v]`` (or ``[n_v, n_v]``).
            c_bias: Bias forces (Coriolis + gravity) ``[B, n_v]`` (or ``[n_v]``).
            J: Task-space Jacobian ``[B, m, n_v]`` (typically ``m=6`` or ``m=3``).
            a_task_des: Optional desired task-space acceleration ``[B, m]``. When omitted,
                computed from ``set_command()`` target and ``(ee_pos, ee_quat, ee_vel)``.
            tau_null: Optional null-space torque ``[B, n_v]``. When omitted and ``(q, q_nominal)``
                are given, computed via null-space posture PD gains.
            ee_pos: Current end-effector world position ``[B, 3]``.
            ee_quat: Current end-effector world quaternion ``xyzw`` ``[B, 4]``.
            ee_vel: Current end-effector world spatial velocity ``[B, m]`` (defaults to ``J @ qd``).
            q: Current generalized positions ``[B, n_q]`` (for posture nullspace).
            qd: Current generalized velocities ``[B, n_v]`` (for ``ee_vel`` and nullspace damping).
            q_nominal: Nominal generalized positions ``[B, n_q]`` for posture regularization.
            j_dot_qd: Optional ``dJ/dt @ qd`` drift term ``[B, m]`` subtracted from ``a_task_des``.
            reg: Optional damping override for ``Lambda = inv(J M^{-1} J^T + reg * I)``.
            return_aux: When True, return ``(tau, aux_dict)`` with ``Lambda``, ``J_bar``, ``N_T``.
        """
        unbatched = M.ndim == 2
        M_b = M.unsqueeze(0) if unbatched else M
        c_b = c_bias.unsqueeze(0) if c_bias.ndim == 1 else c_bias
        J_b = J.unsqueeze(0) if J.ndim == 2 else J
        if a_task_des is None and self._command_type == 'position' and J_b.shape[1] == 6:
            J_b = J_b[:, :3, :]
        B, m, nv = J_b.shape
        dev, dt = M_b.device, M_b.dtype
        qd_b = (qd.unsqueeze(0) if qd.ndim == 1 else qd) if qd is not None else None

        if a_task_des is not None:
            a_des = a_task_des.unsqueeze(0) if a_task_des.ndim == 1 else a_task_des
            if a_des.device != dev or a_des.dtype != dt:
                a_des = a_des.to(device=dev, dtype=dt)
        else:
            if ee_pos is None:
                raise ValueError('Either a_task_des or ee_pos (with set_command target) must be provided')
            p_cur = self._to_batch_tensor(ee_pos, J_b)
            q_cur = unit(self._to_batch_tensor(ee_quat, J_b)) if ee_quat is not None else None
            a_des = self._compute_task_accel(J_b, p_cur, q_cur, ee_vel, qd_b)

        if j_dot_qd is not None:
            jdq = j_dot_qd.unsqueeze(0) if j_dot_qd.ndim == 1 else j_dot_qd
            a_eff = a_des - jdq.to(device=dev, dtype=dt)
        else:
            a_eff = a_des

        Lambda, J_bar, N_T = self.compute_task_inertia_and_nullspace(M_b, J_b, reg=reg)

        if self.cfg.inertial_decoupling:
            f_task = (Lambda @ a_eff.unsqueeze(-1)).squeeze(-1)
        else:
            f_task = a_eff
        tau_task = (J_b.mT @ f_task.unsqueeze(-1)).squeeze(-1)

        if tau_null is not None:
            tn_b = tau_null.unsqueeze(0) if tau_null.ndim == 1 else tau_null
            if tn_b.device != dev or tn_b.dtype != dt:
                tn_b = tn_b.to(device=dev, dtype=dt)
            tau_ns = (N_T @ tn_b.unsqueeze(-1)).squeeze(-1)
        else:
            kp_n = float(self.cfg.nullspace_stiffness)
            kd_n = float(self.cfg.nullspace_damping)
            tn_b = torch.zeros((B, nv), device=dev, dtype=dt)
            if q is not None and kp_n > 0.0:
                q_b = q.unsqueeze(0) if q.ndim == 1 else q
                if self.tree is not None:
                    cache = _get_kin_cache(self.tree, dev, dt)
                    if q_nominal is None:
                        q_nom = cache.q_default.unsqueeze(0).expand(B, -1)
                    else:
                        q_nom = self._to_batch_tensor(q_nominal, q_b)
                        if q_nom.shape[0] == 1 and B > 1:
                            q_nom = q_nom.expand(B, -1)
                    e_q = _joint_tangent_error(self.tree, cache, q_b, q_nom)
                elif q_nominal is not None and q_b.shape[1] == nv:
                    q_nom = self._to_batch_tensor(q_nominal, q_b)
                    if q_nom.shape[0] == 1 and B > 1:
                        q_nom = q_nom.expand(B, -1)
                    e_q = q_nom - q_b
                else:
                    e_q = torch.zeros((B, nv), device=dev, dtype=dt)
                tn_b = tn_b + kp_n * e_q
            if qd_b is not None and kd_n > 0.0:
                tn_b = tn_b - kd_n * qd_b
            tau_ns = (N_T @ tn_b.unsqueeze(-1)).squeeze(-1)

        tau = tau_task + tau_ns
        if self.cfg.gravity_compensation:
            tau = tau + c_b

        if unbatched:
            tau_out = tau.squeeze(0)
            if return_aux:
                return tau_out, {
                    'Lambda': Lambda.squeeze(0),
                    'J_bar': J_bar.squeeze(0),
                    'N_T': N_T.squeeze(0),
                    'f_task': f_task.squeeze(0),
                    'a_task_des': a_des.squeeze(0),
                }
            return tau_out

        if return_aux:
            return tau, {
                'Lambda': Lambda,
                'J_bar': J_bar,
                'N_T': N_T,
                'f_task': f_task,
                'a_task_des': a_des,
            }
        return tau
