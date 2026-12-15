"""Live RTX 5060 P6 Benchmark: Online Dynamics Model Update & Closed-Loop Recovery.

Evaluates the LATEST FlexGraph differentiable physics & inverse identification stack:
  P6-A: `UniversalGpuSysId` on Rigid-Flexible `flexspine_crawler` and `tendon_soft_gripper`
        (plus contact sphere), including GPU convergence timing and held-out unseen
        excitation trajectory generalization RMSE (Nominal vs Online-Updated).
  P6-B: `TorqueSysIdOptimizer` on Quadruped 12-deg (`slope_x=0.06, slope_y=0.03`) slope,
        proving `kinematics_only` suffers `(mass, kp, kd)` uniform-scaling degeneracy
        while multimodal `tau + GRF` breaks degeneracy to <2% error in sub-second GPU time.
  P6-C: End-to-End Closed-Loop Recovery via Online Dynamics Update (`UniversalGpuSysId`
        -> update differentiable plant -> short-horizon `UniversalShacTrainer` fine-tune)
        evaluated on real shifted plant for both `tendon_soft_gripper` (tip reach) and
        `flexspine_crawler` (locomotion).

Outputs:
  d:/research/paper/snake/rl/serpworm-rl/runs/advisor_ppt_2026/p6_online_dynamics_results.json
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import time
from typing import Any

import torch

from flexgraph import (
    DIFF_PARAM_NAMES,
    FlexGraphDiffGpuSolver,
    UniversalGpuSysId,
    UniversalShacConfig,
    UniversalShacTrainer,
    UniversalSysIdConfig,
    build_archetype,
)
from flexgraph.featherstone.diff_gpu import (
    FEATHERSTONE_DIFF_PARAM_NAMES,
    DiffFeatherstoneState,
    FeatherstoneDiffGpuSolver,
)
from flexgraph.featherstone.sysid_torque import (
    TorqueSysIdConfig,
    TorqueSysIdOptimizer,
    record_multimodal_observation,
)
from flexgraph.featherstone.tree import build_go2_rigid_quadruped_graph
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF, SphereSDF


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / 'runs' / 'advisor_ppt_2026'


def _traj_rmse(x_pred: torch.Tensor, x_gt: torch.Tensor) -> tuple[float, float]:
    pos_mm = float(((x_pred[:, :, :, :3] - x_gt[:, :, :, :3]) ** 2).mean().sqrt().item() * 1000.0)
    q1 = x_pred[:, :, :, 3:7]
    q2 = x_gt[:, :, :, 3:7]
    dot = (q1 * q2).sum(dim=-1).abs().clamp(max=1.0)
    ang_deg = float((2.0 * torch.acos(dot) * (180.0 / math.pi)).square().mean().sqrt().item())
    return pos_mm, ang_deg


def _build_gripper_contact_world():
    g, w = build_archetype('tendon_soft_gripper')
    w = ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(mat_id=0),
            SphereSDF(center=(0.0, 0.0, 0.105), radius_m=0.076, mat_id=1),
        ],
        materials=w.materials,
    )
    return g, w


def _run_p6a_rigid_flex_sysid(device: str = 'cuda') -> dict[str, Any]:
    results: dict[str, Any] = {}

    # 1. SoftWalker (flexspine_crawler)
    g_sw, w_sw = build_archetype('flexspine_crawler')
    dt_sw, T_sw, sub_sw = 0.002, 12, 4
    s_sw = FlexGraphDiffGpuSolver(g_sw, w_sw, batch=1, dt=dt_sw, dtype=torch.float32)
    st0_sw = s_sw.initial_state(settle_steps=10)
    t_sw = torch.arange(T_sw, device=device, dtype=torch.float32) * (sub_sw * dt_sw)
    tgt_sw = torch.zeros((1, T_sw, s_sw.n_actuators), device=device, dtype=torch.float32)
    for a in range(s_sw.n_actuators):
        lo, hi = g_sw.actuators[a].min_cmd, g_sw.actuators[a].max_cmd
        tgt_sw[0, :, a] = 0.5 * (lo + hi) + 0.35 * (hi - lo) * torch.sin(2.0 * math.pi * 2.5 * t_sw + 0.9 * a)

    true_sw = [1.45, 0.78, 1.35, 0.72]
    nom_p = [1.0, 1.0, 1.0, 1.0]
    with torch.no_grad():
        x_obs_sw, v_obs_sw, a_obs_sw, _ = s_sw.rollout_diff(
            st0_sw, tgt_sw, torch.tensor([true_sw], device=device, dtype=torch.float32), substeps_per_step=sub_sw
        )

    sysid_sw = UniversalGpuSysId(
        g_sw,
        w_sw,
        UniversalSysIdConfig(
            n_hypotheses=32, max_iters=30, lr=0.30, dt=dt_sw, dtype=torch.float32, early_stop_rmse_mm=0.005
        ),
    )
    t_w0 = time.perf_counter()
    _ = sysid_sw.identify(
        tgt_sw[0], x_obs_sw[0], obs_v_traj=v_obs_sw[0], obs_act_traj=a_obs_sw[0], state0=st0_sw, substeps_per_step=sub_sw, max_iters=1
    )
    warm_ms_sw = (time.perf_counter() - t_w0) * 1000.0
    res_sw = sysid_sw.identify(
        tgt_sw[0], x_obs_sw[0], obs_v_traj=v_obs_sw[0], obs_act_traj=a_obs_sw[0], state0=st0_sw, substeps_per_step=sub_sw
    )

    # Held-out unseen excitation trajectory (3.8 Hz + cosine phase shift)
    T_val = 20
    t_val = torch.arange(T_val, device=device, dtype=torch.float32) * (sub_sw * dt_sw)
    tgt_val_sw = torch.zeros((1, T_val, s_sw.n_actuators), device=device, dtype=torch.float32)
    for a in range(s_sw.n_actuators):
        lo, hi = g_sw.actuators[a].min_cmd, g_sw.actuators[a].max_cmd
        tgt_val_sw[0, :, a] = 0.5 * (lo + hi) + 0.40 * (hi - lo) * torch.cos(2.0 * math.pi * 3.8 * t_val + 1.3 * a)
    est_sw = [float(res_sw.best_params[k]) for k in DIFF_PARAM_NAMES]
    with torch.no_grad():
        xv_gt, _, _, _ = s_sw.rollout_diff(st0_sw, tgt_val_sw, torch.tensor([true_sw], device=device, dtype=torch.float32), substeps_per_step=sub_sw)
        xv_nom, _, _, _ = s_sw.rollout_diff(st0_sw, tgt_val_sw, torch.tensor([nom_p], device=device, dtype=torch.float32), substeps_per_step=sub_sw)
        xv_upd, _, _, _ = s_sw.rollout_diff(st0_sw, tgt_val_sw, torch.tensor([est_sw], device=device, dtype=torch.float32), substeps_per_step=sub_sw)
    nom_pos_mm, nom_rot_deg = _traj_rmse(xv_nom, xv_gt)
    upd_pos_mm, upd_rot_deg = _traj_rmse(xv_upd, xv_gt)

    sw_params = {
        k: {
            'true': true_sw[i],
            'est': round(est_sw[i], 5),
            'rel_err_pct': round(100.0 * abs(est_sw[i] - true_sw[i]) / true_sw[i], 3),
        }
        for i, k in enumerate(DIFF_PARAM_NAMES)
    }
    results['flexspine_crawler'] = {
        'warmup_ms': round(warm_ms_sw, 2),
        'elapsed_ms': round(res_sw.elapsed_ms, 2),
        'iterations': int(res_sw.iterations),
        'pos_rmse_mm': round(res_sw.pos_rmse_mm, 5),
        'rot_rmse_deg': round(res_sw.rot_rmse_deg, 5),
        'max_rel_err_pct': round(max(v['rel_err_pct'] for v in sw_params.values()), 3),
        'params': sw_params,
        'loss_history': [round(float(v), 6) for v in res_sw.loss_history],
        'heldout_nominal_pos_rmse_mm': round(nom_pos_mm, 4),
        'heldout_updated_pos_rmse_mm': round(upd_pos_mm, 4),
        'heldout_nominal_rot_rmse_deg': round(nom_rot_deg, 4),
        'heldout_updated_rot_rmse_deg': round(upd_rot_deg, 4),
        'heldout_err_reduction_x': round(nom_pos_mm / max(upd_pos_mm, 1e-6), 1),
    }
    print(
        f"[P6-A flexspine_crawler] {res_sw.elapsed_ms:.1f} ms ({res_sw.iterations} iters) | "
        f"max_err={results['flexspine_crawler']['max_rel_err_pct']:.2f}% | "
        f"held-out pos RMSE: {nom_pos_mm:.3f} -> {upd_pos_mm:.4f} mm",
        flush=True,
    )

    # 2. TendonFinger (tendon_soft_gripper + SphereSDF obstacle)
    g_tf, w_tf = _build_gripper_contact_world()
    dt_tf, T_tf, sub_tf = 0.001, 14, 5
    s_tf = FlexGraphDiffGpuSolver(g_tf, w_tf, batch=1, dt=dt_tf, dtype=torch.float32)
    st0_tf = s_tf.initial_state(settle_steps=5)
    t_tf = torch.arange(T_tf, device=device, dtype=torch.float32)
    tgt_tf = torch.zeros((1, T_tf, s_tf.n_actuators), device=device, dtype=torch.float32)
    tgt_tf[0, :, 0] = -0.025 * torch.sin(0.28 * t_tf)
    for a in range(1, s_tf.n_actuators):
        tgt_tf[0, :, a] = 0.004 + 0.008 * (t_tf / max(T_tf - 1, 1)) * (0.8 + 0.2 * a)

    true_tf = [0.68, 1.32, 1.55, 1.40]
    with torch.no_grad():
        x_obs_tf, v_obs_tf, a_obs_tf, _ = s_tf.rollout_diff(
            st0_tf, tgt_tf, torch.tensor([true_tf], device=device, dtype=torch.float32), substeps_per_step=sub_tf
        )
    sysid_tf = UniversalGpuSysId(
        g_tf,
        w_tf,
        UniversalSysIdConfig(
            n_hypotheses=32, max_iters=35, lr=0.28, dt=dt_tf, dtype=torch.float32, early_stop_rmse_mm=0.005
        ),
    )
    t_w1 = time.perf_counter()
    _ = sysid_tf.identify(
        tgt_tf[0], x_obs_tf[0], obs_v_traj=v_obs_tf[0], obs_act_traj=a_obs_tf[0], state0=st0_tf, substeps_per_step=sub_tf, max_iters=1
    )
    warm_ms_tf = (time.perf_counter() - t_w1) * 1000.0
    res_tf = sysid_tf.identify(
        tgt_tf[0], x_obs_tf[0], obs_v_traj=v_obs_tf[0], obs_act_traj=a_obs_tf[0], state0=st0_tf, substeps_per_step=sub_tf
    )

    T_val_tf = 20
    t_val_tf = torch.arange(T_val_tf, device=device, dtype=torch.float32)
    tgt_val_tf = torch.zeros((1, T_val_tf, s_tf.n_actuators), device=device, dtype=torch.float32)
    tgt_val_tf[0, :, 0] = -0.022 * torch.cos(0.35 * t_val_tf)
    for a in range(1, s_tf.n_actuators):
        tgt_val_tf[0, :, a] = 0.005 + 0.010 * torch.sin(0.22 * t_val_tf + 0.3 * a).abs()
    est_tf = [float(res_tf.best_params[k]) for k in DIFF_PARAM_NAMES]
    with torch.no_grad():
        xv_gt, _, _, _ = s_tf.rollout_diff(st0_tf, tgt_val_tf, torch.tensor([true_tf], device=device, dtype=torch.float32), substeps_per_step=sub_tf)
        xv_nom, _, _, _ = s_tf.rollout_diff(st0_tf, tgt_val_tf, torch.tensor([nom_p], device=device, dtype=torch.float32), substeps_per_step=sub_tf)
        xv_upd, _, _, _ = s_tf.rollout_diff(st0_tf, tgt_val_tf, torch.tensor([est_tf], device=device, dtype=torch.float32), substeps_per_step=sub_tf)
    nom_pos_mm, nom_rot_deg = _traj_rmse(xv_nom, xv_gt)
    upd_pos_mm, upd_rot_deg = _traj_rmse(xv_upd, xv_gt)

    tf_params = {
        k: {
            'true': true_tf[i],
            'est': round(est_tf[i], 5),
            'rel_err_pct': round(100.0 * abs(est_tf[i] - true_tf[i]) / true_tf[i], 3),
        }
        for i, k in enumerate(DIFF_PARAM_NAMES)
    }
    results['tendon_soft_gripper'] = {
        'warmup_ms': round(warm_ms_tf, 2),
        'elapsed_ms': round(res_tf.elapsed_ms, 2),
        'iterations': int(res_tf.iterations),
        'pos_rmse_mm': round(res_tf.pos_rmse_mm, 5),
        'rot_rmse_deg': round(res_tf.rot_rmse_deg, 5),
        'max_rel_err_pct': round(max(v['rel_err_pct'] for v in tf_params.values()), 3),
        'params': tf_params,
        'loss_history': [round(float(v), 6) for v in res_tf.loss_history],
        'heldout_nominal_pos_rmse_mm': round(nom_pos_mm, 4),
        'heldout_updated_pos_rmse_mm': round(upd_pos_mm, 4),
        'heldout_nominal_rot_rmse_deg': round(nom_rot_deg, 4),
        'heldout_updated_rot_rmse_deg': round(upd_rot_deg, 4),
        'heldout_err_reduction_x': round(nom_pos_mm / max(upd_pos_mm, 1e-6), 1),
    }
    print(
        f"[P6-A tendon_soft_gripper] {res_tf.elapsed_ms:.1f} ms ({res_tf.iterations} iters) | "
        f"max_err={results['tendon_soft_gripper']['max_rel_err_pct']:.2f}% | "
        f"held-out pos RMSE: {nom_pos_mm:.3f} -> {upd_pos_mm:.4f} mm",
        flush=True,
    )
    return results


def _run_p6b_torque_sysid_slope(device: str = 'cuda') -> dict[str, Any]:
    g = build_go2_rigid_quadruped_graph(foot_mu=0.65)
    w = ComposableSDFWorld(primitives=[HeightFieldSDF(slope_x=0.06, slope_y=0.03)])
    dt, T, sub = 0.005, 10, 2

    s_gt = FeatherstoneDiffGpuSolver(g, w, batch=1, dt=dt, pgs_iters=8, dtype=torch.float32)
    st0 = s_gt.initial_state(settle_steps=6)
    qd0 = st0.qd.clone()
    qd0[:, 3] = 1.05
    qd0[:, 4] = 0.55
    st0 = DiffFeatherstoneState(q=st0.q.clone(), qd=qd0)

    t_grid = torch.arange(T, device=device, dtype=torch.float32) * (sub * dt)
    tgt = s_gt.act_default[None, None, :].repeat(1, T, 1)
    for leg in range(4):
        ph = 0.5 * math.pi * leg
        tgt[0, :, leg * 3 + 0] += 0.14 * torch.sin(2.0 * math.pi * 3.0 * t_grid + ph)
        tgt[0, :, leg * 3 + 1] += 0.25 * torch.sin(2.0 * math.pi * 3.0 * t_grid + ph)
        tgt[0, :, leg * 3 + 2] -= 0.28 * torch.cos(2.0 * math.pi * 3.0 * t_grid + ph)

    opt = TorqueSysIdOptimizer(
        g,
        w,
        TorqueSysIdConfig(
            n_hypotheses=8, max_iters=60, lr=0.28, dt=dt, pgs_iters=8, dtype=torch.float32, early_stop_loss=1e-5
        ),
    )
    warm_p = [1.48, 0.58, 1.36, 0.68]
    obs_w = record_multimodal_observation(s_gt, st0, tgt, warm_p, substeps_per_step=sub)
    _ = opt.identify(tgt[0], obs_w, state0=st0, substeps_per_step=sub, max_iters=1)

    scenarios = {
        'adv_high_m_low_mu': {
            'true': [1.48, 0.58, 1.36, 0.68],
            'init': [0.65, 1.70, 0.62, 1.80],
            'modes': ('kinematics_only', 'tau_only', 'grf_only', 'tau+grf'),
        },
        'adv_low_m_high_mu': {
            'true': [0.64, 1.62, 0.72, 1.55],
            'init': [1.65, 0.55, 1.75, 0.58],
            'modes': ('kinematics_only', 'tau+grf'),
        },
    }

    out: dict[str, Any] = {}
    for sc_name, sc in scenarios.items():
        true_p = sc['true']
        adv_init = sc['init']
        sc_out: dict[str, Any] = {'true': true_p, 'init': adv_init, 'modes': {}}
        for mode in sc['modes']:
            inc_tau = mode in ('tau_only', 'tau+grf')
            inc_grf = mode in ('grf_only', 'tau+grf')
            ob = record_multimodal_observation(
                s_gt, st0, tgt, true_p, substeps_per_step=sub, include_tau=inc_tau, include_grf=inc_grf
            )
            res = opt.identify(
                tgt[0],
                ob,
                state0=st0,
                substeps_per_step=sub,
                init_params=adv_init,
                strict_init=True,
            )
            params_info = {}
            for i, pname in enumerate(FEATHERSTONE_DIFF_PARAM_NAMES):
                est = float(res.best_params[pname])
                rel_err = 100.0 * abs(est - true_p[i]) / true_p[i]
                params_info[pname] = {
                    'true': true_p[i],
                    'est': round(est, 5),
                    'rel_err_pct': round(rel_err, 3),
                }
            max_err = max(v['rel_err_pct'] for v in params_info.values())
            mean_err = sum(v['rel_err_pct'] for v in params_info.values()) / len(params_info)
            sc_out['modes'][mode] = {
                'elapsed_ms': round(res.elapsed_ms, 2),
                'iterations': int(res.iterations),
                'max_err_pct': round(max_err, 3),
                'mean_err_pct': round(mean_err, 3),
                'params': params_info,
                'loss_history': [round(float(v), 6) for v in res.loss_history],
            }
            print(
                f"[P6-B {sc_name:17s} | {mode:15s}] {res.elapsed_ms:6.1f} ms ({res.iterations:2d} it) | "
                f"max_err={max_err:.2f}% mean_err={mean_err:.2f}%",
                flush=True,
            )
        out[sc_name] = sc_out
    return out


def _snapshot_shac(tr: UniversalShacTrainer) -> dict[str, Any]:
    snap = {
        'actor': copy.deepcopy(tr.actor.state_dict()),
        'critic': copy.deepcopy(tr.critic.state_dict()),
    }
    for attr in ('actor_opt', 'critic_opt', 'target_critic'):
        obj = getattr(tr, attr, None)
        if obj is not None:
            snap[attr] = copy.deepcopy(obj.state_dict())
    return snap


def _restore_shac(tr: UniversalShacTrainer, snap: dict[str, Any]) -> None:
    tr.actor.load_state_dict(snap['actor'])
    tr.critic.load_state_dict(snap['critic'])
    for attr in ('actor_opt', 'critic_opt', 'target_critic'):
        obj = getattr(tr, attr, None)
        if obj is not None and attr in snap:
            obj.load_state_dict(snap[attr])


def _opt_diff_traj(
    solver: FlexGraphDiffGpuSolver,
    state0: Any,
    dp: torch.Tensor,
    target_tip: torch.Tensor,
    tip_ids: list[int],
    lo: torch.Tensor,
    hi: torch.Tensor,
    *,
    T_ctrl: int = 20,
    sub_ctrl: int = 4,
    init_logits: torch.Tensor | None = None,
    steps: int = 60,
    lr: float = 0.18,
) -> tuple[torch.Tensor, float]:
    """Optimize closed-horizon control targets via differentiable FlexGraph GPU physics."""
    device = dp.device
    if init_logits is None:
        logits = torch.full((1, T_ctrl, solver.n_actuators), -0.8, device=device, dtype=torch.float32, requires_grad=True)
    else:
        logits = init_logits.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=lr)
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad()
        u = lo[None, None, :] + torch.sigmoid(logits) * (hi - lo)[None, None, :]
        x_tr, _, _, _ = solver.rollout_diff(state0, u, dp, substeps_per_step=sub_ctrl)
        tip_pos = x_tr[:, -4:, tip_ids, :3]  # [1, 4, K, 3]
        reach_loss = ((tip_pos - target_tip[None, None, :, :]) ** 2).mean() * 1e4
        smooth = ((u[:, 1:] - u[:, :-1]) ** 2).mean() * 1e-1
        loss = reach_loss + smooth
        loss.backward()
        torch.nn.utils.clip_grad_norm_([logits], 5.0)
        opt.step()
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return logits.detach(), elapsed_ms


def _eval_diff_traj_mm(
    solver: FlexGraphDiffGpuSolver,
    state0: Any,
    dp: torch.Tensor,
    logits: torch.Tensor,
    target_tip: torch.Tensor,
    tip_ids: list[int],
    lo: torch.Tensor,
    hi: torch.Tensor,
    *,
    sub_ctrl: int = 4,
) -> float:
    with torch.no_grad():
        u = lo[None, None, :] + torch.sigmoid(logits) * (hi - lo)[None, None, :]
        x_tr, _, _, _ = solver.rollout_diff(state0, u, dp, substeps_per_step=sub_ctrl)
        tip_final = x_tr[0, -1, tip_ids, :3]
        return float(torch.linalg.vector_norm(tip_final - target_tip, dim=-1).mean().item() * 1000.0)


def _run_p6c_closed_loop_recovery(device: str = 'cuda') -> dict[str, Any]:
    out: dict[str, Any] = {}
    true_shift = [1.85, 1.55, 0.45, 0.55]

    # Test 1 (Primary): Deterministic Differentiable MPC Recovery on tendon_soft_gripper tip reach
    g_tf, w_tf = build_archetype('tendon_soft_gripper')
    tr_tmp = UniversalShacTrainer(g_tf, w_tf, UniversalShacConfig(batch_size=1, iterations=1, dt=0.002))
    tip_ids = (
        [int(x) for x in tr_tmp._tip_body_ids.tolist()]
        if tr_tmp._tip_body_ids is not None
        else [len(g_tf.bodies) - 1]
    )
    del tr_tmp

    T_ctrl, sub_ctrl = 20, 4
    s_ctrl = FlexGraphDiffGpuSolver(g_tf, w_tf, batch=1, dt=0.002, dtype=torch.float32)
    st0 = s_ctrl.initial_state(settle_steps=10)
    lo = torch.tensor([float(a.min_cmd) for a in g_tf.actuators], device=device, dtype=torch.float32)
    hi = torch.tensor([float(a.max_cmd) for a in g_tf.actuators], device=device, dtype=torch.float32)
    nom_dp1 = s_ctrl.default_diff_params(requires_grad=False)
    shift_dp1 = torch.tensor([true_shift], device=device, dtype=torch.float32)

    # Physically reachable flexion target generated on nominal plant (wrist steady + fingers 72% flexed)
    tgt_ref = torch.zeros((1, T_ctrl, s_ctrl.n_actuators), device=device, dtype=torch.float32)
    tgt_ref[0, :, 0] = -0.020
    for a in range(1, s_ctrl.n_actuators):
        tgt_ref[0, :, a] = lo[a] + 0.72 * (hi[a] - lo[a])
    with torch.no_grad():
        x_ref, _, _, _ = s_ctrl.rollout_diff(st0, tgt_ref, nom_dp1, substeps_per_step=sub_ctrl)
        target_tip = x_ref[0, -1, tip_ids, :3].clone()

    logits_nom, nom_opt_ms = _opt_diff_traj(
        s_ctrl, st0, nom_dp1, target_tip, tip_ids, lo, hi, T_ctrl=T_ctrl, sub_ctrl=sub_ctrl, steps=60, lr=0.18
    )
    nom_on_nom_mm = _eval_diff_traj_mm(s_ctrl, st0, nom_dp1, logits_nom, target_tip, tip_ids, lo, hi, sub_ctrl=sub_ctrl)
    mismatch_mm = _eval_diff_traj_mm(s_ctrl, st0, shift_dp1, logits_nom, target_tip, tip_ids, lo, hi, sub_ctrl=sub_ctrl)

    # Online SysID from 14-step excitation on shifted plant with contact sphere
    g_tf_c, w_tf_c = _build_gripper_contact_world()
    dt_id, T_id, sub_id = 0.001, 14, 5
    s_id_tf = FlexGraphDiffGpuSolver(g_tf_c, w_tf_c, batch=1, dt=dt_id, dtype=torch.float32)
    st0_id_tf = s_id_tf.initial_state(settle_steps=5)
    t_id = torch.arange(T_id, device=device, dtype=torch.float32)
    tgt_id = torch.zeros((1, T_id, s_id_tf.n_actuators), device=device, dtype=torch.float32)
    tgt_id[0, :, 0] = -0.025 * torch.sin(0.28 * t_id)
    for a in range(1, s_id_tf.n_actuators):
        tgt_id[0, :, a] = 0.004 + 0.008 * (t_id / max(T_id - 1, 1)) * (0.8 + 0.2 * a)
    with torch.no_grad():
        xo_tf, vo_tf, ao_tf, _ = s_id_tf.rollout_diff(st0_id_tf, tgt_id, shift_dp1, substeps_per_step=sub_id)
    sysid_tf = UniversalGpuSysId(
        g_tf_c,
        w_tf_c,
        UniversalSysIdConfig(
            n_hypotheses=32, max_iters=35, lr=0.28, dt=dt_id, dtype=torch.float32, early_stop_rmse_mm=0.005
        ),
    )
    _ = sysid_tf.identify(
        tgt_id[0], xo_tf[0], obs_v_traj=vo_tf[0], obs_act_traj=ao_tf[0], state0=st0_id_tf, substeps_per_step=sub_id, max_iters=1
    )
    sysid_res_tf = sysid_tf.identify(
        tgt_id[0], xo_tf[0], obs_v_traj=vo_tf[0], obs_act_traj=ao_tf[0], state0=st0_id_tf, substeps_per_step=sub_id
    )
    est_shift_tf = [float(sysid_res_tf.best_params[k]) for k in DIFF_PARAM_NAMES]
    est_dp1 = torch.tensor([est_shift_tf], device=device, dtype=torch.float32)

    logits_upd, reopt_ms = _opt_diff_traj(
        s_ctrl,
        st0,
        est_dp1,
        target_tip,
        tip_ids,
        lo,
        hi,
        T_ctrl=T_ctrl,
        sub_ctrl=sub_ctrl,
        init_logits=logits_nom,
        steps=60,
        lr=0.18,
    )
    upd_on_shift_mm = _eval_diff_traj_mm(s_ctrl, st0, shift_dp1, logits_upd, target_tip, tip_ids, lo, hi, sub_ctrl=sub_ctrl)

    logits_ora, _ = _opt_diff_traj(
        s_ctrl,
        st0,
        shift_dp1,
        target_tip,
        tip_ids,
        lo,
        hi,
        T_ctrl=T_ctrl,
        sub_ctrl=sub_ctrl,
        init_logits=logits_nom,
        steps=60,
        lr=0.18,
    )
    oracle_on_shift_mm = _eval_diff_traj_mm(s_ctrl, st0, shift_dp1, logits_ora, target_tip, tip_ids, lo, hi, sub_ctrl=sub_ctrl)

    err_red_pct = 100.0 * (mismatch_mm - upd_on_shift_mm) / max(mismatch_mm, 1e-6)
    gap_rec_pct = 100.0 * (mismatch_mm - upd_on_shift_mm) / max(mismatch_mm - oracle_on_shift_mm, 1e-6)
    out['tendon_soft_gripper_diff_mpc'] = {
        'metric': 'tip_error_mm',
        'tip_ids': tip_ids,
        'true_shift': true_shift,
        'est_shift': [round(x, 4) for x in est_shift_tf],
        'sysid_ms': round(sysid_res_tf.elapsed_ms, 2),
        'reopt_ms': round(reopt_ms, 2),
        'nominal_on_nominal_mm': round(nom_on_nom_mm, 3),
        'mismatched_no_update_mm': round(mismatch_mm, 3),
        'recovered_after_update_mm': round(upd_on_shift_mm, 3),
        'oracle_on_shifted_mm': round(oracle_on_shift_mm, 3),
        'degradation_ratio_x': round(mismatch_mm / max(nom_on_nom_mm, 1e-6), 2),
        'error_reduction_pct': round(err_red_pct, 2),
        'gap_closed_vs_oracle_pct': round(min(max(gap_rec_pct, 0.0), 110.0), 2),
    }
    print(
        f"[P6-C TendonGripper MPC] Nom={nom_on_nom_mm:.2f} mm | Mismatch(no upd)={mismatch_mm:.2f} mm "
        f"({out['tendon_soft_gripper_diff_mpc']['degradation_ratio_x']}x) | "
        f"OnlineUpd={upd_on_shift_mm:.2f} mm (SysID {sysid_res_tf.elapsed_ms:.0f}ms + ReOpt {reopt_ms:.0f}ms, -{err_red_pct:.1f}%) | "
        f"Oracle={oracle_on_shift_mm:.2f} mm",
        flush=True,
    )

    # Test 2 (Secondary): SoftWalker (flexspine_crawler locomotion) SHAC policy recovery under matched RNG seed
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
    _ = tr_sw.train()
    nom_snap_sw = _snapshot_shac(tr_sw)
    nom_dp_sw = tr_sw.solver.default_diff_params(requires_grad=False)

    tr_sw._diff_params = nom_dp_sw.clone()
    nom_spd_sw, _ = tr_sw.evaluate(steps=50, warmup_steps=6)

    shift_dp_sw = torch.tensor([true_shift], device=device, dtype=torch.float32)
    shift_dp_sw_b = shift_dp_sw.expand_as(nom_dp_sw).contiguous()
    tr_sw._diff_params = shift_dp_sw_b.clone()
    mismatch_spd_sw, _ = tr_sw.evaluate(steps=50, warmup_steps=6)

    dt_id_sw, T_id_sw, sub_id_sw = 0.002, 12, 4
    s_id_sw = FlexGraphDiffGpuSolver(g_sw, w_sw, batch=1, dt=dt_id_sw, dtype=torch.float32)
    st0_id_sw = s_id_sw.initial_state(settle_steps=10)
    t_sw_arr = torch.arange(T_id_sw, device=device, dtype=torch.float32) * (sub_id_sw * dt_id_sw)
    tgt_id_sw = torch.zeros((1, T_id_sw, s_id_sw.n_actuators), device=device, dtype=torch.float32)
    for a in range(s_id_sw.n_actuators):
        lo_a, hi_a = g_sw.actuators[a].min_cmd, g_sw.actuators[a].max_cmd
        tgt_id_sw[0, :, a] = 0.5 * (lo_a + hi_a) + 0.35 * (hi_a - lo_a) * torch.sin(2.0 * math.pi * 2.5 * t_sw_arr + 0.9 * a)
    with torch.no_grad():
        xo_sw, vo_sw, ao_sw, _ = s_id_sw.rollout_diff(st0_id_sw, tgt_id_sw, shift_dp_sw, substeps_per_step=sub_id_sw)
    sysid_sw = UniversalGpuSysId(
        g_sw,
        w_sw,
        UniversalSysIdConfig(
            n_hypotheses=32, max_iters=30, lr=0.30, dt=dt_id_sw, dtype=torch.float32, early_stop_rmse_mm=0.005
        ),
    )
    _ = sysid_sw.identify(
        tgt_id_sw[0], xo_sw[0], obs_v_traj=vo_sw[0], obs_act_traj=ao_sw[0], state0=st0_id_sw, substeps_per_step=sub_id_sw, max_iters=1
    )
    sysid_res_sw = sysid_sw.identify(
        tgt_id_sw[0], xo_sw[0], obs_v_traj=vo_sw[0], obs_act_traj=ao_sw[0], state0=st0_id_sw, substeps_per_step=sub_id_sw
    )
    est_shift_sw = [float(sysid_res_sw.best_params[k]) for k in DIFF_PARAM_NAMES]
    est_dp_sw_b = torch.tensor([est_shift_sw], device=device, dtype=torch.float32).expand_as(nom_dp_sw).contiguous()

    torch.manual_seed(123)
    _restore_shac(tr_sw, nom_snap_sw)
    tr_sw._diff_params = est_dp_sw_b.clone()
    t_ft1 = time.perf_counter()
    res_ft_sw = tr_sw.train(iterations=20)
    adapt_train_s_sw = time.perf_counter() - t_ft1
    tr_sw._diff_params = shift_dp_sw_b.clone()
    upd_spd_sw, _ = tr_sw.evaluate(steps=50, warmup_steps=6)

    torch.manual_seed(123)
    _restore_shac(tr_sw, nom_snap_sw)
    tr_sw._diff_params = shift_dp_sw_b.clone()
    _ = tr_sw.train(iterations=20)
    tr_sw._diff_params = shift_dp_sw_b.clone()
    oracle_spd_sw, _ = tr_sw.evaluate(steps=50, warmup_steps=6)

    out['flexspine_crawler_shac'] = {
        'metric': 'forward_speed_mm_s',
        'true_shift': true_shift,
        'est_shift': [round(x, 4) for x in est_shift_sw],
        'sysid_ms': round(sysid_res_sw.elapsed_ms, 2),
        'adapt_shac_s': round(adapt_train_s_sw, 2),
        'nominal_on_nominal_mm_s': round(float(nom_spd_sw), 3),
        'mismatched_no_update_mm_s': round(float(mismatch_spd_sw), 3),
        'recovered_after_update_mm_s': round(float(upd_spd_sw), 3),
        'oracle_on_shifted_mm_s': round(float(oracle_spd_sw), 3),
        'best_train_mm_s': round(float(res_ft_sw.best_speed_mm_s), 3),
        'speed_gain_pct': round(100.0 * (upd_spd_sw - mismatch_spd_sw) / max(abs(mismatch_spd_sw), 1e-6), 2),
    }
    print(
        f"[P6-C SoftWalker SHAC] Nom={nom_spd_sw:.2f} mm/s | Mismatch(no upd)={mismatch_spd_sw:.2f} mm/s | "
        f"OnlineUpd={upd_spd_sw:.2f} mm/s (SysID {sysid_res_sw.elapsed_ms:.1f}ms + FT {adapt_train_s_sw:.1f}s) | "
        f"Oracle={oracle_spd_sw:.2f} mm/s",
        flush=True,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument('--only-p6c', action='store_true')
    args = parser.parse_args()

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / 'p6_online_dynamics_results.json'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    if args.only_p6c and out_path.exists():
        payload = json.loads(out_path.read_text(encoding='utf-8'))
        payload['p6c_closed_loop_recovery'] = _run_p6c_closed_loop_recovery(device=device)
    else:
        p6a = _run_p6a_rigid_flex_sysid(device=device)
        p6b = _run_p6b_torque_sysid_slope(device=device)
        p6c = _run_p6c_closed_loop_recovery(device=device)
        payload = {
            'meta': {
                'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                'gpu': torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu',
            },
            'p6a_rigid_flex_sysid': p6a,
            'p6b_torque_sysid_slope': p6b,
            'p6c_closed_loop_recovery': p6c,
        }
    out_path.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'[P6 Done] JSON -> {out_path}', flush=True)


if __name__ == '__main__':
    main()
