"""Force/Torque-Augmented Identifiable SysID & End-to-End Visual-Physics SysID (`flexgraph.featherstone.sysid_torque`).

Resolves the fundamental `(mass_scale, kp_scale, kd_scale)` uniform-scaling degeneracy of
pure-kinematics rigid-body SysID (where scaling `(mass, kp, kd) -> c * (mass, kp, kd)` leaves
joint trajectories `(q, qd)` invariant when armature is negligible and torques are unsaturated):

  * **Differentiable Joint Torques** (`compute_differentiable_torques`):
    Computes exact speed-derated implicit-PD motor torques
    ``tau_t = clamp(kp_s * kp * (q_tgt - q_t) - kd_s * kd * qd_t, -tcap, +tcap)``
    inside the PyTorch autograd graph chained onto ``FeatherstoneDiffGpuSolver.rollout_diff``.
  * **Differentiable Net Ground Reaction Force** (`compute_differentiable_grf`):
    Computes exact Newton-Euler net external ground reaction force
    ``F_grf(t) = M_tot(mass_scale) * (a_com(t) - g)`` through ``FeatherstoneDiffGpuSolver.fk_diff``.
  * **Identifiable Multi-Modal Optimizer** (`TorqueSysIdOptimizer`):
    Minimizes ``L_kin + w_tau * L_tau + w_grf * L_grf`` (or pins ``known_mass_scale``),
    making all 4 parameters ``(mass_scale, mu_scale, kp_scale, kd_scale)`` strictly identifiable
    even from arbitrary, non-lucky adversarial initial guesses.
  * **Differentiable Visual-Physics SysID** (`VisualPhysicsSysId`):
    Chains ``FeatherstoneDiffGpuSolver`` -> ``fk_diff`` -> ``DiffGpuPbrCamera`` to optimize
    unknown robot poses, actuator targets, or physical parameters (such as friction ``mu_scale``)
    directly from RGB + Depth images.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Sequence

import torch

from flexgraph.diff_gpu import quat_to_mat_diff
from flexgraph.featherstone.diff_gpu import (
    DEFAULT_FEATHERSTONE_SYSID_BOUNDS,
    DiffFeatherstoneState,
    FEATHERSTONE_DIFF_PARAM_NAMES,
    FeatherstoneDiffGpuSolver,
    _halton_sequence,
)
from flexgraph.featherstone.tree import ArticulationTree, JOINT_FIXED, JOINT_FREE
from flexgraph.graph import RigidFlexGraph
from flexgraph.render.diff_pbr_gpu import DiffGpuPbrCamera
from flexgraph.sdf_world import ComposableSDFWorld

__all__ = [
    'MultiModalObservation',
    'TorqueSysIdConfig',
    'TorqueSysIdResult',
    'TorqueSysIdOptimizer',
    'VisualSysIdResult',
    'VisualPhysicsSysId',
    'compute_differentiable_torques',
    'compute_differentiable_grf',
    'record_multimodal_observation',
]


# ---------------------------------------------------------------------------
# Differentiable Joint Torque & Net GRF Observables
# ---------------------------------------------------------------------------
@dataclass
class _ObservableBuffers:
    """Cached per-solver device tensors for zero-overhead differentiable torque & GRF eval."""

    bound_act_idx: torch.Tensor
    q_idx_act: torch.Tensor
    v_idx_act: torch.Tensor
    kp_act: torch.Tensor
    kd_act: torch.Tensor
    tau_max_act: torch.Tensor
    omega_max_act: torch.Tensor
    com_spec_gb: torch.Tensor       # [NB, 3] in graph-body order (spec frame)
    mass_weights_gb: torch.Tensor   # [NB] normalized weights summing to 1 over moving bodies
    com_tree: torch.Tensor          # [NB, 3] in tree simulation frame
    mass_weights_tree: torch.Tensor # [NB] normalized weights in tree body order
    depth_levels: list[dict[str, Any]]  # precomputed depth-batched FK metadata for fast GRF
    total_base_mass: float
    gravity: torch.Tensor           # [3]


def _build_observable_buffers(solver: FeatherstoneDiffGpuSolver) -> _ObservableBuffers:
    tree = solver.tree
    dev, dt_t = solver.device, solver.dtype

    bound_a: list[int] = []
    q_idx: list[int] = []
    v_idx: list[int] = []
    kp_l: list[float] = []
    kd_l: list[float] = []
    tmax_l: list[float] = []
    wmax_l: list[float] = []

    for a in range(tree.n_act):
        b = int(tree.body_of_act[a])
        if b >= 0 and tree.q_idx_of_act[a] >= 0 and tree.v_idx_of_act[a] >= 0:
            bound_a.append(a)
            q_idx.append(int(tree.q_idx_of_act[a]))
            v_idx.append(int(tree.v_idx_of_act[a]))
            kp_l.append(float(tree.kp[b]))
            kd_l.append(float(tree.kd[b]))
            tmax_l.append(float(tree.tau_max[b]))
            wmax_l.append(float(tree.omega_max[b]))

    nb = tree.n_bodies
    com_gb = [[0.0, 0.0, 0.0] for _ in range(nb)]
    mass_gb = [0.0] * nb
    mass_tb = [0.0] * nb
    for tb in range(nb):
        gb = int(tree.tree_to_graph_body[tb])
        # fk_diff returns spec-frame pose p_spec = p_w - R_w * anchor_b,
        # so COM offset from p_spec in body frame is tree.com[tb] + tree.anchor_b[tb].
        c_sim = tree.com[tb]
        ab = tree.anchor_b[tb]
        com_gb[gb] = [float(c_sim[0] + ab[0]), float(c_sim[1] + ab[1]), float(c_sim[2] + ab[2])]
        is_fixed_root = (tree.parent[tb] < 0) and (tree.joint_type[tb] == JOINT_FIXED)
        m_val = 0.0 if is_fixed_root else float(tree.mass[tb])
        mass_gb[gb] = m_val
        mass_tb[tb] = m_val

    tot_mass = float(sum(mass_gb))
    if tot_mass <= 1e-12:
        mass_gb = [float(tree.mass[tree.graph_to_tree_body[gb]]) for gb in range(nb)]
        mass_tb = [float(tree.mass[tb]) for tb in range(nb)]
        tot_mass = max(float(sum(mass_gb)), 1e-12)
    weights = [m / tot_mass for m in mass_gb]
    weights_tb = [m / tot_mass for m in mass_tb]

    # Precompute depth-batched FK groups so batched COM velocity runs in O(tree_depth) ops
    depths = [0] * nb
    for tb in range(nb):
        par = int(tree.parent[tb])
        depths[tb] = 0 if par < 0 else (depths[par] + 1)
    max_d = max(depths) if nb > 0 else 0
    depth_levels: list[dict[str, Any]] = []
    for d in range(max_d + 1):
        b_ids = [tb for tb in range(nb) if depths[tb] == d]
        if not b_ids:
            continue
        jtypes = [int(tree.joint_type[tb]) for tb in b_ids]
        depth_levels.append({
            'bodies': b_ids,
            'body_idx': torch.tensor(b_ids, device=dev, dtype=torch.long),
            'parents': torch.tensor([max(int(tree.parent[tb]), 0) for tb in b_ids], device=dev, dtype=torch.long),
            'is_root': (d == 0),
            'jtypes': jtypes,
            'all_revolute': all(jt == 2 for jt in jtypes),
            'q_off': [int(tree.q_offset[tb]) for tb in b_ids],
            'v_off': [int(tree.v_offset[tb]) for tb in b_ids],
            'q_off_t': torch.tensor([int(tree.q_offset[tb]) for tb in b_ids], device=dev, dtype=torch.long),
            'v_off_t': torch.tensor([int(tree.v_offset[tb]) for tb in b_ids], device=dev, dtype=torch.long),
            'X_T_pos': torch.tensor([tree.X_T_pos[tb] for tb in b_ids], device=dev, dtype=dt_t),
            'X_T_quat': torch.tensor([tree.X_T_quat[tb] for tb in b_ids], device=dev, dtype=dt_t),
            'axis': torch.tensor([tree.axis_local[tb] for tb in b_ids], device=dev, dtype=dt_t),
        })

    return _ObservableBuffers(
        bound_act_idx=torch.tensor(bound_a, device=dev, dtype=torch.long),
        q_idx_act=torch.tensor(q_idx, device=dev, dtype=torch.long),
        v_idx_act=torch.tensor(v_idx, device=dev, dtype=torch.long),
        kp_act=torch.tensor(kp_l, device=dev, dtype=dt_t),
        kd_act=torch.tensor(kd_l, device=dev, dtype=dt_t),
        tau_max_act=torch.tensor(tmax_l, device=dev, dtype=dt_t),
        omega_max_act=torch.tensor(wmax_l, device=dev, dtype=dt_t),
        com_spec_gb=torch.tensor(com_gb, device=dev, dtype=dt_t),
        mass_weights_gb=torch.tensor(weights, device=dev, dtype=dt_t),
        com_tree=torch.tensor([tree.com[tb] for tb in range(nb)], device=dev, dtype=dt_t),
        mass_weights_tree=torch.tensor(weights_tb, device=dev, dtype=dt_t),
        depth_levels=depth_levels,
        total_base_mass=tot_mass,
        gravity=solver._grav_f.to(device=dev, dtype=dt_t),
    )


def compute_differentiable_torques(
    solver: FeatherstoneDiffGpuSolver,
    q_traj: torch.Tensor,
    qd_traj: torch.Tensor,
    act_targets: torch.Tensor,
    diff_params: torch.Tensor,
    *,
    _buffers: _ObservableBuffers | None = None,
) -> torch.Tensor:
    """Compute exact differentiable speed-derated PD joint torques ``[B, T, n_act]``.

    Matches the exact torque and speed-derating law of ``FeatherstoneDiffGpuSolver``:
      ``tau_raw = (kp_scale * kp) * (q_tgt - q) - (kd_scale * kd) * qd``
      ``tcap    = tau_max * clamp(1 - |qd| / omega_max, 0, 1)``  when ``omega_max > 0`` and ``tau_raw * qd > 0``
      ``tau     = clamp(tau_raw, -tcap, +tcap)``

    Scaling ``(mass, kp, kd)`` by ``c`` scales ``tau`` linearly by ``c`` while keeping
    kinematics ``(q, qd)`` unchanged, strictly breaking the pure-kinematics scale degeneracy.
    """
    buf = _buffers if _buffers is not None else _build_observable_buffers(solver)
    B, T = int(q_traj.shape[0]), int(q_traj.shape[1])
    n_act = solver.n_act
    if n_act == 0 or int(buf.bound_act_idx.numel()) == 0:
        return q_traj.new_zeros((B, T, n_act))

    tgt = act_targets
    if tgt.ndim == 2:
        tgt = tgt[None, :, :].expand(B, T, n_act)
    dp = diff_params[None, :].expand(B, 4) if diff_params.ndim == 1 else diff_params

    kp_s = dp[:, 2].clamp_min(1e-4)[:, None, None]
    kd_s = dp[:, 3].clamp_min(1e-4)[:, None, None]

    q_j = q_traj[:, :, buf.q_idx_act]
    qd_j = qd_traj[:, :, buf.v_idx_act]
    q_tgt = tgt[:, :, buf.bound_act_idx]

    kp_eff = kp_s * buf.kp_act[None, None, :]
    kd_eff = kd_s * buf.kd_act[None, None, :]
    tau_raw = kp_eff * (q_tgt - q_j) - kd_eff * qd_j

    tlim = buf.tau_max_act[None, None, :]
    wlim = buf.omega_max_act[None, None, :]
    has_wlim = wlim > 0.0
    derate = (1.0 - qd_j.abs() / wlim.clamp_min(1e-9)).clamp(0.0, 1.0)
    tcap = torch.where(has_wlim & (tau_raw * qd_j > 0.0), tlim * derate, tlim)
    tau_bound = torch.clamp(tau_raw, min=-tcap, max=tcap)

    if int(buf.bound_act_idx.numel()) == n_act and bool(
        torch.equal(buf.bound_act_idx, torch.arange(n_act, device=q_traj.device))
    ):
        return tau_bound

    tau_full = q_traj.new_zeros((B, T, n_act))
    tau_full[:, :, buf.bound_act_idx] = tau_bound
    return tau_full


def _batched_com_velocity(
    solver: FeatherstoneDiffGpuSolver,
    q_all: torch.Tensor,
    qd_all: torch.Tensor,
    buf: _ObservableBuffers,
) -> torch.Tensor:
    """Compute exact total COM world velocity ``[B, T_all, 3]`` in ``O(tree_depth)`` batched ops."""
    from flexgraph.math3d import quat_mul, unit

    B, T_all = int(q_all.shape[0]), int(q_all.shape[1])
    N = B * T_all
    nb = solver.n_bodies
    q_flat = q_all.reshape(N, solver.n_q)
    qd_flat = qd_all.reshape(N, solver.n_v)

    # Fast depth-batched path when all non-root levels are pure revolute (Go2, Humanoid, arms)
    can_fast = all((lv['is_root'] or lv['all_revolute']) for lv in buf.depth_levels)
    if not can_fast:
        x_all, v_all = solver.fk_diff(q_all, qd_all)
        R_all = quat_to_mat_diff(x_all[..., 3:7])
        com_w_off = torch.matmul(R_all, buf.com_spec_gb[None, None, :, :, None]).squeeze(-1)
        v_com_body = v_all[..., :3] + torch.linalg.cross(v_all[..., 3:6], com_w_off, dim=-1)
        return (v_com_body * buf.mass_weights_gb[None, None, :, None]).sum(dim=2)

    q_w_list: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
    R_w_list: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
    v_b_list: list[torch.Tensor] = [None] * nb  # type: ignore[list-item]
    z6 = q_flat.new_zeros((N, 6))

    for lv in buf.depth_levels:
        b_ids = lv['bodies']
        if lv['is_root']:
            for i_loc, tb in enumerate(b_ids):
                jt = lv['jtypes'][i_loc]
                if jt == JOINT_FREE:
                    qo, vo = lv['q_off'][i_loc], lv['v_off'][i_loc]
                    qb = unit(q_flat[:, qo + 3 : qo + 7])
                    Rb = quat_to_mat_diff(qb)
                    vb = qd_flat[:, vo : vo + 6]
                else:
                    qb = lv['X_T_quat'][i_loc][None, :].expand(N, 4)
                    Rb = quat_to_mat_diff(qb)
                    vb = z6
                q_w_list[tb] = qb
                R_w_list[tb] = Rb
                v_b_list[tb] = vb
        else:
            M = len(b_ids)
            par_q = torch.stack([q_w_list[int(solver.tree.parent[tb])] for tb in b_ids], dim=1)  # [N, M, 4]
            par_v = torch.stack([v_b_list[int(solver.tree.parent[tb])] for tb in b_ids], dim=1)  # [N, M, 6]

            q_t = lv['X_T_quat'][None, :, :].expand(N, M, 4)
            r_p = lv['X_T_pos'][None, :, :].expand(N, M, 3)
            ax = lv['axis'][None, :, :]
            half = 0.5 * q_flat[:, lv['q_off_t']].unsqueeze(-1)  # [N, M, 1]
            q_j = torch.cat((ax * torch.sin(half), torch.cos(half)), dim=-1)
            q_rel = unit(quat_mul(q_t, q_j))
            R_rel = quat_to_mat_diff(q_rel)  # [N, M, 3, 3]
            E_b = R_rel.transpose(-1, -2)

            qb_all = unit(quat_mul(par_q, q_rel))
            Rb_all = quat_to_mat_diff(qb_all)

            wp = par_v[..., :3]
            up = par_v[..., 3:]
            wi = torch.matmul(E_b, wp.unsqueeze(-1)).squeeze(-1) + ax * qd_flat[:, lv['v_off_t']].unsqueeze(-1)
            ui = torch.matmul(E_b, (up + torch.linalg.cross(wp, r_p, dim=-1)).unsqueeze(-1)).squeeze(-1)
            vb_all = torch.cat((wi, ui), dim=-1)

            for i_loc, tb in enumerate(b_ids):
                q_w_list[tb] = qb_all[:, i_loc]
                R_w_list[tb] = Rb_all[:, i_loc]
                v_b_list[tb] = vb_all[:, i_loc]

    R_all = torch.stack(R_w_list, dim=1)  # [N, NB, 3, 3]
    v_b_all = torch.stack(v_b_list, dim=1)  # [N, NB, 6]
    # Body-frame velocity of COM: v_com_b = v_lin_b + omega_b x com_tree
    v_com_b = v_b_all[..., 3:] + torch.linalg.cross(v_b_all[..., :3], buf.com_tree[None, :, :].expand(N, nb, 3), dim=-1)
    v_com_w = torch.matmul(R_all, v_com_b.unsqueeze(-1)).squeeze(-1)  # [N, NB, 3]
    v_com = (v_com_w * buf.mass_weights_tree[None, :, None]).sum(dim=1)  # [N, 3]
    return v_com.reshape(B, T_all, 3)


def compute_differentiable_grf(
    solver: FeatherstoneDiffGpuSolver,
    q_traj: torch.Tensor,
    qd_traj: torch.Tensor,
    diff_params: torch.Tensor,
    *,
    q0: torch.Tensor | None = None,
    qd0: torch.Tensor | None = None,
    substeps_per_step: int = 1,
    _buffers: _ObservableBuffers | None = None,
) -> torch.Tensor:
    """Compute differentiable net Ground Reaction Force ``F_grf = M_tot * (a_com - g)`` ``[B, T_out, 3]``.

    When ``(q0, qd0)`` are supplied, returns ``[B, T, 3]`` via finite differences over
    ``[v_com(0), v_com(1), ..., v_com(T)]``; otherwise returns ``[B, T-1, 3]``.
    """
    buf = _buffers if _buffers is not None else _build_observable_buffers(solver)
    B = int(q_traj.shape[0])
    step_dt = float(max(int(substeps_per_step), 1)) * float(solver.dt)
    dp = diff_params[None, :].expand(B, 4) if diff_params.ndim == 1 else diff_params

    if q0 is not None and qd0 is not None:
        q0_b = q0.expand(B, -1) if int(q0.shape[0]) == 1 else q0
        qd0_b = qd0.expand(B, -1) if int(qd0.shape[0]) == 1 else qd0
        q_all = torch.cat((q0_b[:, None, :], q_traj), dim=1)
        qd_all = torch.cat((qd0_b[:, None, :], qd_traj), dim=1)
    else:
        q_all = q_traj
        qd_all = qd_traj

    v_com = _batched_com_velocity(solver, q_all, qd_all, buf)  # [B, T_all, 3]
    a_com = (v_com[:, 1:, :] - v_com[:, :-1, :]) / step_dt
    m_tot = dp[:, 0].clamp_min(1e-4)[:, None, None] * buf.total_base_mass
    return m_tot * (a_com - buf.gravity[None, None, :])


# ---------------------------------------------------------------------------
# Multi-Modal Observation & Torque/GRF-Augmented Identifiable SysID
# ---------------------------------------------------------------------------
@dataclass
class MultiModalObservation:
    """Observed multi-modal rollout bundle for identifiable system identification."""

    q_traj: torch.Tensor
    qd_traj: torch.Tensor | None = None
    tau_traj: torch.Tensor | None = None
    grf_traj: torch.Tensor | None = None
    known_mass_scale: float | None = None


@torch.no_grad()
def record_multimodal_observation(
    solver: FeatherstoneDiffGpuSolver,
    state0: DiffFeatherstoneState | tuple[torch.Tensor, torch.Tensor] | None,
    act_targets: torch.Tensor,
    diff_params: torch.Tensor | Sequence[float],
    *,
    substeps_per_step: int = 1,
    include_tau: bool = True,
    include_grf: bool = True,
    known_mass_scale: float | None = None,
) -> MultiModalObservation:
    """Roll out ``solver`` under ``diff_params`` and package ``(q, qd, tau, grf)`` observation."""
    st0 = solver._coerce_state(state0)
    dp = (
        diff_params.to(device=solver.device, dtype=solver.dtype)
        if isinstance(diff_params, torch.Tensor)
        else torch.tensor(list(diff_params), device=solver.device, dtype=solver.dtype)
    )
    if dp.ndim == 1:
        dp = dp[None, :].expand(solver.batch, 4).contiguous()
    tgt = torch.as_tensor(act_targets, device=solver.device, dtype=solver.dtype)
    if tgt.ndim == 2:
        tgt = tgt[None, :, :].expand(solver.batch, -1, -1).contiguous()

    q_tr, qd_tr, _ = solver.rollout_diff(st0, tgt, dp, substeps_per_step=int(substeps_per_step))
    buf = _build_observable_buffers(solver)
    tau_tr = (
        compute_differentiable_torques(solver, q_tr, qd_tr, tgt, dp, _buffers=buf)
        if include_tau
        else None
    )
    grf_tr = (
        compute_differentiable_grf(
            solver, q_tr, qd_tr, dp, q0=st0.q, qd0=st0.qd, substeps_per_step=int(substeps_per_step), _buffers=buf
        )
        if include_grf
        else None
    )
    return MultiModalObservation(
        q_traj=q_tr[0].detach().clone(),
        qd_traj=qd_tr[0].detach().clone(),
        tau_traj=None if tau_tr is None else tau_tr[0].detach().clone(),
        grf_traj=None if grf_tr is None else grf_tr[0].detach().clone(),
        known_mass_scale=known_mass_scale,
    )


@dataclass
class TorqueSysIdConfig:
    """Configuration for Torque/GRF-augmented identifiable GPU SysID."""

    n_hypotheses: int = 32
    param_names: tuple[str, ...] = FEATHERSTONE_DIFF_PARAM_NAMES
    bounds: dict[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_FEATHERSTONE_SYSID_BOUNDS)
    )
    max_iters: int = 65
    lr: float = 0.28
    lr_min_frac: float = 0.10
    grad_clip_norm: float = 10.0
    dt: float = 0.005
    pgs_iters: int = 8
    soft_cone_eps: float = 0.0
    dtype: torch.dtype = torch.float32

    # Balanced multi-modal loss weights (tau & grf are normalized by observed RMS^2)
    w_q: float = 1.0
    w_qd: float = 0.10
    w_tau: float = 1.0
    w_grf: float = 0.6
    early_stop_loss: float = 1e-5


@dataclass
class TorqueSysIdResult:
    """Recovered identifiable parameters, multi-modal residuals, and GPU wall-clock telemetry."""

    best_params: dict[str, float]
    best_params_tensor: torch.Tensor
    q_rmse: float
    qd_rmse: float
    tau_rmse: float
    grf_rmse: float
    initial_loss: float
    best_loss: float
    elapsed_ms: float
    iterations: int
    n_hypotheses: int
    best_hypothesis_idx: int
    modalities: tuple[str, ...]
    loss_history: list[float] = field(default_factory=list)


class TorqueSysIdOptimizer:
    """Force/Torque-augmented GPU SysID eliminating `(mass, kp, kd)` scaling degeneracy."""

    def __init__(
        self,
        graph: RigidFlexGraph | ArticulationTree,
        world: ComposableSDFWorld | None = None,
        cfg: TorqueSysIdConfig | None = None,
        *,
        solver: FeatherstoneDiffGpuSolver | None = None,
        device: str | torch.device = 'cuda',
        **solver_kwargs: Any,
    ) -> None:
        self.cfg = cfg if cfg is not None else TorqueSysIdConfig()
        if self.cfg.n_hypotheses < 1 or self.cfg.max_iters < 1:
            raise ValueError('n_hypotheses and max_iters must be >= 1')
        if not self.cfg.param_names:
            raise ValueError('param_names must be non-empty')

        dev = torch.device(device)
        if dev.type != 'cuda':
            dev = torch.device('cuda')
        self.device = dev

        if solver is not None:
            if solver.batch != self.cfg.n_hypotheses:
                raise ValueError(f'solver.batch={solver.batch} != n_hypotheses={self.cfg.n_hypotheses}')
            self.solver = solver
            self.dtype = solver.dtype
        else:
            self.dtype = self.cfg.dtype
            self.solver = FeatherstoneDiffGpuSolver(
                graph,
                world=world,
                batch=self.cfg.n_hypotheses,
                dt=self.cfg.dt,
                pgs_iters=self.cfg.pgs_iters,
                soft_cone_eps=self.cfg.soft_cone_eps,
                device=dev,
                dtype=self.dtype,
                **solver_kwargs,
            )

        for pname in self.cfg.param_names:
            if pname not in FEATHERSTONE_DIFF_PARAM_NAMES:
                raise ValueError(f'Unknown parameter {pname!r}; expected subset of {FEATHERSTONE_DIFF_PARAM_NAMES}')
            lo, hi = self.cfg.bounds[pname]
            if not (hi > lo > 0.0):
                raise ValueError(f'Invalid bounds for {pname!r}: ({lo}, {hi})')

        self._obs_buf = _build_observable_buffers(self.solver)

    def _u_to_theta(self, u: torch.Tensor, lo: torch.Tensor, span: torch.Tensor) -> torch.Tensor:
        return lo[None, :] + span[None, :] * torch.sigmoid(u)

    def _theta_to_u(self, theta: torch.Tensor, lo: torch.Tensor, span: torch.Tensor) -> torch.Tensor:
        frac = ((theta - lo[None, :]) / span[None, :]).clamp(1e-4, 1.0 - 1e-4)
        return torch.log(frac / (1.0 - frac))

    def identify(
        self,
        act_targets: torch.Tensor,
        observation: MultiModalObservation,
        *,
        state0: DiffFeatherstoneState | tuple[torch.Tensor, torch.Tensor] | None = None,
        substeps_per_step: int = 1,
        init_params: dict[str, float] | Sequence[float] | torch.Tensor | None = None,
        strict_init: bool = False,
        base_params: dict[str, float] | None = None,
        max_iters: int | None = None,
    ) -> TorqueSysIdResult:
        """Identify physical parameters using kinematics + joint torques and/or GRF.

        Args:
            act_targets: Control trajectory ``[T, n_act]`` (or ``[1|B, T, n_act]``).
            observation: ``MultiModalObservation`` containing ``q_traj``, optional ``qd_traj``,
                ``tau_traj``, ``grf_traj``, and/or ``known_mass_scale``.
            state0: Initial state ``(q0, qd0)`` (batch 1 or ``n_hypotheses``).
            substeps_per_step: Physics substeps per observed trajectory frame.
            init_params: Optional initial guess (placed in hypothesis 0, or ALL hypotheses
                when ``strict_init=True`` to test general convergence without Halton luck).
            strict_init: If True and ``init_params`` is provided, initialize EVERY hypothesis
                at ``init_params`` (proving convergence from arbitrary non-lucky starts).
            base_params: Fixed values for any non-optimized parameters.
            max_iters: Optional override for ``cfg.max_iters``.
        """
        cfg = self.cfg
        B = cfg.n_hypotheses
        dev, dt_t = self.device, self.dtype
        n_iters = int(cfg.max_iters if max_iters is None else max_iters)
        sub = int(substeps_per_step)
        if n_iters < 1 or sub < 1:
            raise ValueError(f'max_iters ({n_iters}) and substeps_per_step ({sub}) must be >= 1')

        # Active optimized parameter list (pin mass_scale if known_mass_scale is supplied)
        opt_names = list(cfg.param_names)
        fixed_vals: dict[str, float] = dict(base_params) if base_params is not None else {}
        if observation.known_mass_scale is not None:
            fixed_vals['mass_scale'] = float(observation.known_mass_scale)
            if 'mass_scale' in opt_names:
                opt_names.remove('mass_scale')
        if not opt_names:
            raise ValueError('No free parameters left to optimize after applying known_mass_scale')

        param_indices = [FEATHERSTONE_DIFF_PARAM_NAMES.index(n) for n in opt_names]
        K = len(param_indices)
        lo = torch.tensor([float(cfg.bounds[n][0]) for n in opt_names], device=dev, dtype=dt_t)
        hi = torch.tensor([float(cfg.bounds[n][1]) for n in opt_names], device=dev, dtype=dt_t)
        span = hi - lo

        # Validate & prepare targets
        tgt = torch.as_tensor(act_targets, device=dev, dtype=dt_t)
        if tgt.ndim == 2:
            if int(tgt.size(0)) < 1 or int(tgt.size(1)) != self.solver.n_act:
                raise ValueError(f'act_targets must have shape (T, {self.solver.n_act}), got {tuple(tgt.shape)}')
            tgt_b = tgt[None, :, :].expand(B, -1, -1).contiguous()
        elif tgt.ndim == 3 and int(tgt.size(0)) in (1, B):
            if int(tgt.size(1)) < 1 or int(tgt.size(2)) != self.solver.n_act:
                raise ValueError(
                    f'act_targets must have shape (1|{B}, T, {self.solver.n_act}), got {tuple(tgt.shape)}'
                )
            tgt_b = tgt.expand(B, -1, -1).contiguous() if int(tgt.size(0)) == 1 else tgt.contiguous()
        else:
            raise ValueError(f'Unexpected act_targets shape {tuple(tgt.shape)}')
        T = int(tgt_b.size(1))

        # Validate observations
        oq_in = torch.as_tensor(observation.q_traj, device=dev, dtype=dt_t)
        oq = oq_in[0] if (oq_in.ndim == 3 and int(oq_in.size(0)) == 1) else oq_in
        if oq.ndim != 2 or tuple(oq.shape) != (T, self.solver.n_q):
            raise ValueError(f'q_traj must have shape ({T}, {self.solver.n_q}), got {tuple(oq_in.shape)}')

        oqd = None
        if observation.qd_traj is not None:
            oqd_in = torch.as_tensor(observation.qd_traj, device=dev, dtype=dt_t)
            oqd = oqd_in[0] if (oqd_in.ndim == 3 and int(oqd_in.size(0)) == 1) else oqd_in
            if oqd.ndim != 2 or tuple(oqd.shape) != (T, self.solver.n_v):
                raise ValueError(f'qd_traj must have shape ({T}, {self.solver.n_v}), got {tuple(oqd_in.shape)}')

        otau = None
        if observation.tau_traj is not None and cfg.w_tau > 0.0:
            ot_in = torch.as_tensor(observation.tau_traj, device=dev, dtype=dt_t)
            otau = ot_in[0] if (ot_in.ndim == 3 and int(ot_in.size(0)) == 1) else ot_in
            if otau.ndim != 2 or tuple(otau.shape) != (T, self.solver.n_act):
                raise ValueError(f'tau_traj must have shape ({T}, {self.solver.n_act}), got {tuple(ot_in.shape)}')

        ogrf = None
        if observation.grf_traj is not None and cfg.w_grf > 0.0:
            og_in = torch.as_tensor(observation.grf_traj, device=dev, dtype=dt_t)
            ogrf = og_in[0] if (og_in.ndim == 3 and int(og_in.size(0)) == 1) else og_in
            if ogrf.ndim != 2 or int(ogrf.size(1)) != 3 or int(ogrf.size(0)) not in (T, max(T - 1, 1)):
                raise ValueError(f'grf_traj must have shape ({T}, 3) or ({T - 1}, 3), got {tuple(og_in.shape)}')

        if state0 is None:
            st0 = self.solver.initial_state()
        else:
            st_c = self.solver._coerce_state(state0)
            st0 = st_c.detach().expand_batch(B) if st_c.batch == 1 else st_c.detach().clone()

        base_dp = self.solver.default_diff_params(requires_grad=False)
        for k_name, val in fixed_vals.items():
            if k_name in FEATHERSTONE_DIFF_PARAM_NAMES:
                base_dp[:, FEATHERSTONE_DIFF_PARAM_NAMES.index(k_name)] = float(val)

        # Build initial hypotheses
        if strict_init and init_params is not None:
            p_vec = self._coerce_init_vec(init_params, opt_names, dev, dt_t)
            theta0 = p_vec[None, :].expand(B, K).clone()
            theta0 = theta0.clamp(lo[None, :] + 0.01 * span[None, :], hi[None, :] - 0.01 * span[None, :])
        else:
            halton = _halton_sequence(B, K).to(device=dev, dtype=dt_t)
            theta0 = lo[None, :] + span[None, :] * (0.10 + 0.80 * halton)
            if init_params is not None:
                p_vec = self._coerce_init_vec(init_params, opt_names, dev, dt_t)
                theta0[0] = p_vec.clamp(lo + 0.01 * span, hi - 0.01 * span)
            else:
                theta0[0] = torch.ones((K,), device=dev, dtype=dt_t).clamp(lo + 0.02 * span, hi - 0.02 * span)

        u = self._theta_to_u(theta0, lo, span).detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([u], lr=cfg.lr, betas=(0.8, 0.98))

        # Per-coordinate weights and normalizers so kinematic, torque, and GRF losses are well-conditioned
        q_scale = torch.ones((self.solver.n_q,), device=dev, dtype=dt_t)
        for b in range(self.solver.n_bodies):
            if self.solver.tree.joint_type[b] == JOINT_FREE:
                qo = self.solver.tree.q_offset[b]
                q_scale[qo : qo + 3] = 5.0
                q_scale[qo + 3 : qo + 7] = 2.0

        tau_norm2 = float(otau.square().mean().clamp_min(1.0).item()) if otau is not None else 1.0
        grf_norm2 = float(ogrf.square().mean().clamp_min(1.0).item()) if ogrf is not None else 1.0

        modalities = ['q']
        if oqd is not None:
            modalities.append('qd')
        if otau is not None:
            modalities.append('tau')
        if ogrf is not None:
            modalities.append('grf')
        if observation.known_mass_scale is not None:
            modalities.append('known_mass')

        best_loss_val = float('inf')
        best_u = u.detach().clone()
        best_idx = 0
        best_q_rmse = float('inf')
        best_qd_rmse = 0.0
        best_tau_rmse = 0.0
        best_grf_rmse = 0.0
        initial_loss = float('inf')
        loss_history: list[float] = []

        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        iters_done = 0

        for it in range(n_iters):
            iters_done = it + 1
            lr_mult = cfg.lr_min_frac + (1.0 - cfg.lr_min_frac) * 0.5 * (
                1.0 + math.cos(math.pi * it / max(n_iters - 1, 1))
            )
            for pg in opt.param_groups:
                pg['lr'] = cfg.lr * lr_mult

            opt.zero_grad(set_to_none=True)
            theta_opt = self._u_to_theta(u, lo, span)
            cols = [base_dp[:, i] for i in range(4)]
            for k_i, pidx in enumerate(param_indices):
                cols[pidx] = theta_opt[:, k_i]
            dp = torch.stack(cols, dim=-1).contiguous()

            q_tr, qd_tr, _ = self.solver.rollout_diff(st0, tgt_b, dp, substeps_per_step=sub)

            q_diff = (q_tr - oq[None]) * q_scale[None, None, :]
            loss_q = q_diff.square().mean(dim=(1, 2))
            q_mse_raw = (q_tr - oq[None]).square().mean(dim=(1, 2))
            loss_env = cfg.w_q * loss_q * 1e4

            if oqd is not None and cfg.w_qd > 0.0:
                qd_mse = (qd_tr - oqd[None]).square().mean(dim=(1, 2))
                loss_env = loss_env + cfg.w_qd * qd_mse * 1e3
            else:
                qd_mse = torch.zeros_like(loss_q)

            if otau is not None:
                tau_pred = compute_differentiable_torques(
                    self.solver, q_tr, qd_tr, tgt_b, dp, _buffers=self._obs_buf
                )
                tau_mse = (tau_pred - otau[None]).square().mean(dim=(1, 2))
                loss_env = loss_env + cfg.w_tau * (tau_mse / tau_norm2) * 1e3
            else:
                tau_mse = torch.zeros_like(loss_q)

            if ogrf is not None:
                use_q0 = (int(ogrf.size(0)) == T)
                grf_pred = compute_differentiable_grf(
                    self.solver,
                    q_tr,
                    qd_tr,
                    dp,
                    q0=st0.q if use_q0 else None,
                    qd0=st0.qd if use_q0 else None,
                    substeps_per_step=sub,
                    _buffers=self._obs_buf,
                )
                grf_mse = (grf_pred - ogrf[None]).square().mean(dim=(1, 2))
                loss_env = loss_env + cfg.w_grf * (grf_mse / grf_norm2) * 1e3
            else:
                grf_mse = torch.zeros_like(loss_q)

            valid = torch.isfinite(loss_env) & (~self.solver.last_failed)
            safe_loss = torch.where(valid, loss_env, torch.zeros_like(loss_env))
            safe_loss.sum().backward()

            if u.grad is not None:
                torch.nan_to_num_(u.grad, nan=0.0, posinf=0.0, neginf=0.0)
                if cfg.grad_clip_norm > 0.0:
                    gn = u.grad.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                    u.grad.mul_((cfg.grad_clip_norm / gn).clamp_max(1.0))

            with torch.no_grad():
                eval_losses = torch.where(valid, loss_env, torch.full_like(loss_env, float('inf')))
                cur_best_val, cur_best_i = eval_losses.min(dim=0)
                cbv = float(cur_best_val.item())
                cbi = int(cur_best_i.item())
                if it == 0:
                    initial_loss = cbv
                loss_history.append(cbv)
                if cbv < best_loss_val:
                    best_loss_val = cbv
                    best_idx = cbi
                    best_u = u.detach().clone()
                    best_q_rmse = math.sqrt(max(float(q_mse_raw[cbi].item()), 0.0))
                    best_qd_rmse = math.sqrt(max(float(qd_mse[cbi].item()), 0.0))
                    best_tau_rmse = math.sqrt(max(float(tau_mse[cbi].item()), 0.0))
                    best_grf_rmse = math.sqrt(max(float(grf_mse[cbi].item()), 0.0))
                if best_loss_val <= cfg.early_stop_loss:
                    break

            opt.step()

        torch.cuda.synchronize(dev)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        with torch.no_grad():
            best_theta = self._u_to_theta(best_u, lo, span)
            cols = [base_dp[:, i] for i in range(4)]
            for k_i, pidx in enumerate(param_indices):
                cols[pidx] = best_theta[:, k_i]
            final_dp = torch.stack(cols, dim=-1).contiguous()
            best_dp_vec = final_dp[best_idx].detach().clone()
            best_dict = {
                name: float(best_dp_vec[i].item()) for i, name in enumerate(FEATHERSTONE_DIFF_PARAM_NAMES)
            }

        return TorqueSysIdResult(
            best_params=best_dict,
            best_params_tensor=best_dp_vec,
            q_rmse=best_q_rmse,
            qd_rmse=best_qd_rmse,
            tau_rmse=best_tau_rmse,
            grf_rmse=best_grf_rmse,
            initial_loss=initial_loss,
            best_loss=best_loss_val,
            elapsed_ms=elapsed_ms,
            iterations=iters_done,
            n_hypotheses=B,
            best_hypothesis_idx=best_idx,
            modalities=tuple(modalities),
            loss_history=loss_history,
        )

    @staticmethod
    def _coerce_init_vec(
        init_params: dict[str, float] | Sequence[float] | torch.Tensor,
        opt_names: list[str],
        dev: torch.device,
        dt_t: torch.dtype,
    ) -> torch.Tensor:
        if isinstance(init_params, dict):
            return torch.tensor([float(init_params.get(n, 1.0)) for n in opt_names], device=dev, dtype=dt_t)
        t = torch.as_tensor(init_params, device=dev, dtype=dt_t).reshape(-1)
        if int(t.numel()) == len(opt_names):
            return t
        if int(t.numel()) == 4:
            idx = [FEATHERSTONE_DIFF_PARAM_NAMES.index(n) for n in opt_names]
            return t[idx]
        raise ValueError(f'init_params length {int(t.numel())} matches neither {len(opt_names)} nor 4')


# ---------------------------------------------------------------------------
# End-to-End Differentiable Visual-Physics SysID (`VisualPhysicsSysId`)
# ---------------------------------------------------------------------------
@dataclass
class VisualSysIdResult:
    """Result container for visual-physics pose, control, or parameter optimization."""

    initial_image_loss: float
    final_image_loss: float
    elapsed_ms: float
    iterations: int
    optimized_tensor: torch.Tensor
    final_body_x: torch.Tensor | None = None
    best_params: dict[str, float] | None = None
    loss_history: list[float] = field(default_factory=list)


class VisualPhysicsSysId:
    """End-to-end differentiable vision + physics optimizer chaining ``FeatherstoneDiffGpuSolver`` -> ``DiffGpuPbrCamera``."""

    def __init__(
        self,
        solver: FeatherstoneDiffGpuSolver,
        camera: DiffGpuPbrCamera,
    ) -> None:
        if solver.device != camera.device or solver.dtype != camera.dtype:
            raise ValueError(
                f'solver ({solver.device}, {solver.dtype}) and camera ({camera.device}, {camera.dtype}) must match'
            )
        self.solver = solver
        self.camera = camera
        self.device = solver.device
        self.dtype = solver.dtype

    def optimize_pose_from_rgbd(
        self,
        target_rgb: torch.Tensor,
        target_depth: torch.Tensor,
        cam_pose: torch.Tensor,
        q_init: torch.Tensor,
        *,
        iters: int = 80,
        lr: float = 0.08,
        w_rgb: float = 1.0,
        w_depth: float = 2.0,
        w_alpha: float = 0.0,
        target_alpha: torch.Tensor | None = None,
        sigma_schedule: tuple[float, float] | None = None,
        lbfgs_polish_iters: int = 12,
        albedo: torch.Tensor | None = None,
        light_dir: torch.Tensor | None = None,
    ) -> VisualSysIdResult:
        """Optimize robot generalized coordinates ``q`` directly from target RGB + Depth images."""
        dev, dt_t = self.device, self.dtype
        q_opt = q_init.detach().clone().to(device=dev, dtype=dt_t)
        if q_opt.ndim == 1:
            q_opt = q_opt[None, :]
        q_opt.requires_grad_(True)
        opt = torch.optim.Adam([q_opt], lr=lr)

        t_rgb = target_rgb.detach().to(device=dev, dtype=dt_t)
        t_dep = target_depth.detach().to(device=dev, dtype=dt_t)
        t_alp = None if target_alpha is None else target_alpha.detach().to(device=dev, dtype=dt_t)

        orig_sigma = float(self.camera.cfg.sigma_px)
        loss_history: list[float] = []
        best_loss = float('inf')
        best_q = q_opt.detach().clone()

        with torch.no_grad():
            bx0, _ = self.solver.fk_diff(q_opt)
            r0 = self.camera.render(bx0, cam_pose, albedo=albedo, light_dir=light_dir)
            init_eval_loss = float(
                (w_rgb * (r0.rgb - t_rgb).square().mean() + w_depth * (r0.depth - t_dep).square().mean()).item()
            )

        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        try:
            for it in range(int(iters)):
                frac = it / max(int(iters) - 1, 1)
                lr_mult = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * frac))
                for pg in opt.param_groups:
                    pg['lr'] = lr * lr_mult
                if sigma_schedule is not None:
                    s_hi, s_lo = float(sigma_schedule[0]), float(sigma_schedule[1])
                    # Exponentially anneal sigma_px over first 45% of iterations, then hold sharp s_lo
                    u_s = min(frac / 0.45, 1.0)
                    self.camera.set_sigma_px(s_hi * ((s_lo / s_hi) ** u_s))

                opt.zero_grad(set_to_none=True)
                body_x, _ = self.solver.fk_diff(q_opt)
                res = self.camera.render(body_x, cam_pose, albedo=albedo, light_dir=light_dir)
                loss = (
                    w_rgb * (res.rgb - t_rgb).square().mean()
                    + w_depth * (res.depth - t_dep).square().mean()
                )
                if t_alp is not None and w_alpha > 0.0:
                    loss = loss + w_alpha * (res.alpha - t_alp).square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([q_opt], 5.0)

                lv = float(loss.item())
                loss_history.append(lv)
                if (sigma_schedule is None or frac >= 0.45) and lv < best_loss:
                    best_loss = lv
                    best_q = q_opt.detach().clone()
                opt.step()

            if int(lbfgs_polish_iters) > 0:
                self.camera.set_sigma_px(orig_sigma)
                q_ref = best_q.detach().clone().requires_grad_(True)
                lbfgs = torch.optim.LBFGS(
                    [q_ref],
                    lr=1.0,
                    max_iter=int(lbfgs_polish_iters),
                    history_size=10,
                    tolerance_grad=1e-9,
                    tolerance_change=1e-11,
                    line_search_fn='strong_wolfe',
                )
                best_polish = [float('inf')]

                def _pose_closure() -> torch.Tensor:
                    lbfgs.zero_grad(set_to_none=True)
                    bx_c, _ = self.solver.fk_diff(q_ref)
                    r_c = self.camera.render(bx_c, cam_pose, albedo=albedo, light_dir=light_dir)
                    l_c = (
                        w_rgb * (r_c.rgb - t_rgb).square().mean()
                        + w_depth * (r_c.depth - t_dep).square().mean()
                    )
                    if t_alp is not None and w_alpha > 0.0:
                        l_c = l_c + w_alpha * (r_c.alpha - t_alp).square().mean()
                    l_c.backward()
                    lv_c = float(l_c.item())
                    if math.isfinite(lv_c):
                        loss_history.append(lv_c)
                        if lv_c < best_polish[0]:
                            best_polish[0] = lv_c
                            nonlocal best_q
                            best_q = q_ref.detach().clone()
                    return l_c

                lbfgs.step(_pose_closure)
        finally:
            self.camera.set_sigma_px(orig_sigma)

        torch.cuda.synchronize(dev)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with torch.no_grad():
            final_bx, _ = self.solver.fk_diff(best_q)
            rf = self.camera.render(final_bx, cam_pose, albedo=albedo, light_dir=light_dir)
            final_eval_loss = float(
                (w_rgb * (rf.rgb - t_rgb).square().mean() + w_depth * (rf.depth - t_dep).square().mean()).item()
            )
        return VisualSysIdResult(
            initial_image_loss=init_eval_loss,
            final_image_loss=final_eval_loss,
            elapsed_ms=elapsed_ms,
            iterations=int(iters),
            optimized_tensor=best_q,
            final_body_x=final_bx,
            loss_history=loss_history,
        )

    def optimize_controls_from_rgbd(
        self,
        state0: DiffFeatherstoneState,
        target_rgb: torch.Tensor,
        target_depth: torch.Tensor,
        cam_pose: torch.Tensor,
        act_init: torch.Tensor,
        *,
        diff_params: torch.Tensor | None = None,
        substeps_per_step: int = 2,
        iters: int = 80,
        lr: float = 0.10,
        w_rgb: float = 1.0,
        w_depth: float = 2.5,
        sigma_schedule: tuple[float, float] | None = None,
        lbfgs_polish_iters: int = 12,
        albedo: torch.Tensor | None = None,
        light_dir: torch.Tensor | None = None,
    ) -> VisualSysIdResult:
        """Optimize actuator targets ``act_targets [B, T, n_act]`` directly from rendered RGB-D loss.

        Backpropagates ``loss(rgb, depth)`` end-to-end through:
        ``DiffGpuPbrCamera`` -> ``FeatherstoneDiffGpuSolver.fk_diff`` -> ``FeatherstoneDiffGpuSolver.rollout_diff``.
        """
        dev, dt_t = self.device, self.dtype
        dp = self.solver.pack_diff_params(diff_params)
        tgt_opt = act_init.detach().clone().to(device=dev, dtype=dt_t)
        if tgt_opt.ndim == 2:
            tgt_opt = tgt_opt[None, :, :]
        tgt_opt.requires_grad_(True)
        opt = torch.optim.Adam([tgt_opt], lr=lr)

        t_rgb = target_rgb.detach().to(device=dev, dtype=dt_t)
        t_dep = target_depth.detach().to(device=dev, dtype=dt_t)
        orig_sigma = float(self.camera.cfg.sigma_px)

        with torch.no_grad():
            _, _, fin0 = self.solver.rollout_diff(state0, tgt_opt, dp, substeps_per_step=int(substeps_per_step))
            bx0, _ = self.solver.fk_diff(fin0.q, fin0.qd)
            r0 = self.camera.render(bx0, cam_pose, albedo=albedo, light_dir=light_dir)
            init_eval_loss = float(
                (w_rgb * (r0.rgb - t_rgb).square().mean() + w_depth * (r0.depth - t_dep).square().mean()).item()
            )

        loss_history: list[float] = []
        best_loss = float('inf')
        best_tgt = tgt_opt.detach().clone()

        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        try:
            for it in range(int(iters)):
                frac = it / max(int(iters) - 1, 1)
                lr_mult = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * frac))
                for pg in opt.param_groups:
                    pg['lr'] = lr * lr_mult
                if sigma_schedule is not None:
                    s_hi, s_lo = float(sigma_schedule[0]), float(sigma_schedule[1])
                    u_s = min(frac / 0.45, 1.0)
                    self.camera.set_sigma_px(s_hi * ((s_lo / s_hi) ** u_s))

                opt.zero_grad(set_to_none=True)
                _, _, fin = self.solver.rollout_diff(state0, tgt_opt, dp, substeps_per_step=int(substeps_per_step))
                body_x, _ = self.solver.fk_diff(fin.q, fin.qd)
                res = self.camera.render(body_x, cam_pose, albedo=albedo, light_dir=light_dir)
                loss = (
                    w_rgb * (res.rgb - t_rgb).square().mean()
                    + w_depth * (res.depth - t_dep).square().mean()
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_([tgt_opt], 5.0)

                lv = float(loss.item())
                loss_history.append(lv)
                if (sigma_schedule is None or frac >= 0.45) and lv < best_loss:
                    best_loss = lv
                    best_tgt = tgt_opt.detach().clone()
                opt.step()

            if int(lbfgs_polish_iters) > 0:
                self.camera.set_sigma_px(orig_sigma)
                tgt_ref = best_tgt.detach().clone().requires_grad_(True)
                lbfgs = torch.optim.LBFGS(
                    [tgt_ref],
                    lr=1.0,
                    max_iter=int(lbfgs_polish_iters),
                    history_size=10,
                    tolerance_grad=1e-9,
                    tolerance_change=1e-11,
                    line_search_fn='strong_wolfe',
                )
                best_polish = [float('inf')]

                def _ctrl_closure() -> torch.Tensor:
                    lbfgs.zero_grad(set_to_none=True)
                    _, _, fin_c = self.solver.rollout_diff(state0, tgt_ref, dp, substeps_per_step=int(substeps_per_step))
                    bx_c, _ = self.solver.fk_diff(fin_c.q, fin_c.qd)
                    r_c = self.camera.render(bx_c, cam_pose, albedo=albedo, light_dir=light_dir)
                    l_c = (
                        w_rgb * (r_c.rgb - t_rgb).square().mean()
                        + w_depth * (r_c.depth - t_dep).square().mean()
                    )
                    l_c.backward()
                    lv_c = float(l_c.item())
                    if math.isfinite(lv_c):
                        loss_history.append(lv_c)
                        if lv_c < best_polish[0]:
                            best_polish[0] = lv_c
                            nonlocal best_tgt
                            best_tgt = tgt_ref.detach().clone()
                    return l_c

                lbfgs.step(_ctrl_closure)
        finally:
            self.camera.set_sigma_px(orig_sigma)

        torch.cuda.synchronize(dev)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with torch.no_grad():
            _, _, fin = self.solver.rollout_diff(state0, best_tgt, dp, substeps_per_step=int(substeps_per_step))
            final_bx, _ = self.solver.fk_diff(fin.q, fin.qd)
            rf = self.camera.render(final_bx, cam_pose, albedo=albedo, light_dir=light_dir)
            final_eval_loss = float(
                (w_rgb * (rf.rgb - t_rgb).square().mean() + w_depth * (rf.depth - t_dep).square().mean()).item()
            )
        return VisualSysIdResult(
            initial_image_loss=init_eval_loss,
            final_image_loss=final_eval_loss,
            elapsed_ms=elapsed_ms,
            iterations=int(iters),
            optimized_tensor=best_tgt,
            final_body_x=final_bx,
            loss_history=loss_history,
        )

    def identify_params_from_rgbd(
        self,
        state0: DiffFeatherstoneState,
        act_targets: torch.Tensor,
        target_rgb: torch.Tensor,
        target_depth: torch.Tensor,
        cam_pose: torch.Tensor,
        *,
        param_names: Sequence[str] = ('mu_scale',),
        init_params: dict[str, float] | None = None,
        base_params: dict[str, float] | None = None,
        bounds: dict[str, tuple[float, float]] | None = None,
        substeps_per_step: int = 2,
        iters: int = 45,
        lr: float = 0.22,
        w_rgb: float = 1.0,
        w_depth: float = 2.5,
        sigma_schedule: tuple[float, float] | None = None,
        lbfgs_polish_iters: int = 8,
        albedo: torch.Tensor | None = None,
        light_dir: torch.Tensor | None = None,
    ) -> VisualSysIdResult:
        """Identify unknown physical parameters (e.g. friction ``mu_scale``) purely from RGB-D images."""
        dev, dt_t = self.device, self.dtype
        bnds = bounds if bounds is not None else DEFAULT_FEATHERSTONE_SYSID_BOUNDS
        names = list(param_names)
        p_idx = [FEATHERSTONE_DIFF_PARAM_NAMES.index(n) for n in names]
        lo = torch.tensor([float(bnds[n][0]) for n in names], device=dev, dtype=dt_t)
        hi = torch.tensor([float(bnds[n][1]) for n in names], device=dev, dtype=dt_t)
        span = hi - lo

        init_v = torch.tensor(
            [float((init_params or {}).get(n, 1.0)) for n in names], device=dev, dtype=dt_t
        ).clamp(lo + 0.02 * span, hi - 0.02 * span)
        frac0 = ((init_v - lo) / span).clamp(1e-4, 1.0 - 1e-4)
        u = torch.log(frac0 / (1.0 - frac0)).detach().clone().requires_grad_(True)

        base_dp = self.solver.default_diff_params(requires_grad=False)
        if base_params is not None:
            for k_n, val in base_params.items():
                if k_n in FEATHERSTONE_DIFF_PARAM_NAMES:
                    base_dp[:, FEATHERSTONE_DIFF_PARAM_NAMES.index(k_n)] = float(val)

        opt = torch.optim.Adam([u], lr=lr)
        t_rgb = target_rgb.detach().to(device=dev, dtype=dt_t)
        t_dep = target_depth.detach().to(device=dev, dtype=dt_t)
        orig_sigma = float(self.camera.cfg.sigma_px)

        def _assemble_dp(u_vec: torch.Tensor) -> torch.Tensor:
            theta = lo + span * torch.sigmoid(u_vec)
            cols = [base_dp[:, i] for i in range(4)]
            for k_i, pidx in enumerate(p_idx):
                cols[pidx] = theta[k_i].expand(self.solver.batch)
            return torch.stack(cols, dim=-1).contiguous()

        with torch.no_grad():
            dp0 = _assemble_dp(u)
            _, _, fin0 = self.solver.rollout_diff(state0, act_targets, dp0, substeps_per_step=int(substeps_per_step))
            bx0, _ = self.solver.fk_diff(fin0.q, fin0.qd)
            r0 = self.camera.render(bx0, cam_pose, albedo=albedo, light_dir=light_dir)
            init_eval_loss = float(
                (w_rgb * (r0.rgb - t_rgb).square().mean() + w_depth * (r0.depth - t_dep).square().mean()).item()
            )

        loss_history: list[float] = []
        best_loss = float('inf')
        best_u = u.detach().clone()

        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        try:
            for it in range(int(iters)):
                frac = it / max(int(iters) - 1, 1)
                lr_mult = 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * frac))
                for pg in opt.param_groups:
                    pg['lr'] = lr * lr_mult
                if sigma_schedule is not None:
                    s_hi, s_lo = float(sigma_schedule[0]), float(sigma_schedule[1])
                    u_s = min(frac / 0.45, 1.0)
                    self.camera.set_sigma_px(s_hi * ((s_lo / s_hi) ** u_s))

                opt.zero_grad(set_to_none=True)
                dp = _assemble_dp(u)

                _, _, fin = self.solver.rollout_diff(state0, act_targets, dp, substeps_per_step=int(substeps_per_step))
                body_x, _ = self.solver.fk_diff(fin.q, fin.qd)
                res = self.camera.render(body_x, cam_pose, albedo=albedo, light_dir=light_dir)
                loss = (
                    w_rgb * (res.rgb - t_rgb).square().mean()
                    + w_depth * (res.depth - t_dep).square().mean()
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_([u], 5.0)

                lv = float(loss.item())
                loss_history.append(lv)
                if (sigma_schedule is None or frac >= 0.45) and lv < best_loss:
                    best_loss = lv
                    best_u = u.detach().clone()
                opt.step()

            if int(lbfgs_polish_iters) > 0:
                self.camera.set_sigma_px(orig_sigma)
                u_ref = best_u.detach().clone().requires_grad_(True)
                lbfgs = torch.optim.LBFGS(
                    [u_ref],
                    lr=1.0,
                    max_iter=int(lbfgs_polish_iters),
                    history_size=8,
                    tolerance_grad=1e-9,
                    tolerance_change=1e-11,
                    line_search_fn='strong_wolfe',
                )
                best_polish = [float('inf')]

                def _param_closure() -> torch.Tensor:
                    lbfgs.zero_grad(set_to_none=True)
                    dp_c = _assemble_dp(u_ref)
                    _, _, fin_c = self.solver.rollout_diff(state0, act_targets, dp_c, substeps_per_step=int(substeps_per_step))
                    bx_c, _ = self.solver.fk_diff(fin_c.q, fin_c.qd)
                    r_c = self.camera.render(bx_c, cam_pose, albedo=albedo, light_dir=light_dir)
                    l_c = (
                        w_rgb * (r_c.rgb - t_rgb).square().mean()
                        + w_depth * (r_c.depth - t_dep).square().mean()
                    )
                    l_c.backward()
                    lv_c = float(l_c.item())
                    if math.isfinite(lv_c):
                        loss_history.append(lv_c)
                        if lv_c < best_polish[0]:
                            best_polish[0] = lv_c
                            nonlocal best_u
                            best_u = u_ref.detach().clone()
                    return l_c

                lbfgs.step(_param_closure)
        finally:
            self.camera.set_sigma_px(orig_sigma)

        torch.cuda.synchronize(dev)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        with torch.no_grad():
            best_dp = _assemble_dp(best_u)
            best_dict = {
                name: float(best_dp[0, i].item()) for i, name in enumerate(FEATHERSTONE_DIFF_PARAM_NAMES)
            }
            _, _, fin = self.solver.rollout_diff(state0, act_targets, best_dp, substeps_per_step=int(substeps_per_step))
            final_bx, _ = self.solver.fk_diff(fin.q, fin.qd)
            rf = self.camera.render(final_bx, cam_pose, albedo=albedo, light_dir=light_dir)
            final_eval_loss = float(
                (w_rgb * (rf.rgb - t_rgb).square().mean() + w_depth * (rf.depth - t_dep).square().mean()).item()
            )

        return VisualSysIdResult(
            initial_image_loss=init_eval_loss,
            final_image_loss=final_eval_loss,
            elapsed_ms=elapsed_ms,
            iterations=int(iters),
            optimized_tensor=best_dp[0].detach().clone(),
            final_body_x=final_bx,
            best_params=best_dict,
            loss_history=loss_history,
        )
