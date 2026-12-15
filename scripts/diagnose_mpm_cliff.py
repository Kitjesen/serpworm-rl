"""Sprint 2B: 4-Branch Velocity-Cliff Causal Diagnosis & Grid-Phase Sensitivity for 393k Pure-MPM Sand.

Implements the exact joint Antigravity x Codex diagnostic protocol:
  1. Runs a baseline unified-V9 pure-MPM crawl (``ground_contact=False``) and snapshots the
     complete robot + MPM particle state right before the mid-run velocity drop (``t_fork``).
  2. Forks 4 strictly controlled branches from the identical snapshot:
       - Branch A: Original closed-loop policy.
       - Branch B: Clamp policy ``rel_z`` observation to pre-cliff level (isolates height-OOD feedback).
       - Branch C: Freeze/replay pre-cliff 1-cycle neural residual + CPG (isolates closed-loop drift).
       - Branch D: Identical physical particles, shift Eulerian MPM grid origin along +Z by ``0.5 * dx``
                   (isolates half-cell grid contact-layer switching artifacts).
  3. Runs a 2x2 XY Eulerian grid-phase shift sensitivity check (``delta_x, delta_y in {0, 0.5 * dx}``)
     comparing V9 Original CAD vs Co-Design Sand Specialist to test ranking robustness.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from flexgraph.engine.terramechanics import SerpWormFullBearingSandCfg, SerpWormFullBearingSandTask
from flexgraph.math3d import quat_rotate
from serpworm.config import HardwareConfig, SerpWormMorphologySpec
from serpworm.physics.rom_diff_gpu import DiffRomState
from serpworm.rl.codesign import (
    CODESIGN_OBS_DIM,
    CoDesignControlPolicy,
    MorphologyDesign,
    apply_morphology_to_mpm_task,
    compute_codesign_obs,
    load_codesign_checkpoint,
)


def _snapshot_task(task: SerpWormFullBearingSandTask) -> dict[str, Any]:
    r = task.rom
    m = task.mpm
    return {
        'sim_time_s': float(task.sim_time_s),
        'rom': {
            'x': r.x.detach().clone(),
            'v': r.v.detach().clone(),
            'servo': r.servo.detach().clone(),
            'target': r.target.detach().clone(),
            'yaw': r.yaw.detach().clone(),
            'spin': r.spin.detach().clone(),
            'angle': r.angle.detach().clone(),
            'memory': r.memory.detach().clone(),
            'ratchet_play': r.ratchet_play.detach().clone(),
            'soil_sinkage': r.soil_sinkage.detach().clone(),
            'tension': r.tension.detach().clone(),
            'support': r.support.detach().clone(),
        },
        'mpm': {
            'x': m.x.detach().clone(),
            'v': m.v.detach().clone(),
            'F': m.F.detach().clone(),
            'C': m.C.detach().clone(),
            'vc': m.vc.detach().clone(),
            'grid_origin': tuple(float(v) for v in m.grid_origin),
        },
    }


def _restore_task(task: SerpWormFullBearingSandTask, snap: dict[str, Any], *, z_grid_shift_m: float = 0.0) -> None:
    r = task.rom
    m = task.mpm
    for k, v in snap['rom'].items():
        getattr(r, k).copy_(v)
    for k in ('x', 'v', 'F', 'C', 'vc'):
        getattr(m, k).copy_(snap['mpm'][k])
    ox, oy, oz = snap['mpm']['grid_origin']
    if hasattr(m, 'shift_grid_origin'):
        m.grid_origin = (ox, oy, oz)
        if abs(z_grid_shift_m) > 0.0:
            m.shift_grid_origin((0.0, 0.0, float(z_grid_shift_m)))
    else:
        m.grid_origin = (ox, oy, oz + float(z_grid_shift_m))
    task.sim_time_s = float(snap['sim_time_s'])
    task._clamp_stats = {}
    if hasattr(m, 'reset_diagnostics'):
        m.reset_diagnostics()


def _ols_speed_mm_s(ts: list[float], xs_m: list[float], t0: float, t1: float) -> float:
    idx = [i for i, t in enumerate(ts) if t0 <= t <= t1]
    if len(idx) < 2:
        return 0.0
    tt = np.array([ts[i] for i in idx], dtype=np.float64)
    # Forward progress is -x
    dd = np.array([-(xs_m[i] - xs_m[idx[0]]) for i in idx], dtype=np.float64)
    slope = float(np.polyfit(tt - tt[0], dd, 1)[0])
    return slope * 1000.0


def _step_policy_tick(
    task: SerpWormFullBearingSandTask,
    policy: CoDesignControlPolicy | None,
    phase: torch.Tensor,
    *,
    ctrl_dt: float,
    clamped_rel_z: torch.Tensor | None = None,
    fixed_residual_act: torch.Tensor | None = None,
    use_heading_hold: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute one 50 Hz policy action on ``task``, returning ``(sv_tgt, yaw_tgt, residual_act)``."""
    hw = task.rom.hardware
    sv_min = float(hw.servo_min_rad) + 0.03
    sv_max = float(hw.servo_max_rad) - 0.03
    sv_neutral = float(hw.servo_neutral_rad)
    sv_half_span = 0.5 * (sv_max - sv_min)
    sv_step_cap = float(hw.servo_speed_limit_rad_s) * ctrl_dt

    t_gait = max(0.0, task.sim_time_s - float(task.cfg.settle_s))
    u_r = min(1.0, t_gait / 0.25)
    ramp = u_r * u_r * (3.0 - 2.0 * u_r)

    if policy is None:
        # Clean default V9 peristaltic wave
        ph = float(phase[0].item())
        tgt_list: list[float] = []
        for seg in range(5):
            ang = sv_neutral + 0.85 * sv_half_span * ramp * math.sin(ph + seg * math.radians(72.0))
            ang = max(sv_min, min(sv_max, ang))
            tgt_list.extend((ang, ang))
        sv_cmd = torch.tensor(tgt_list, device=task.device, dtype=torch.float32)[None, :]
        res_out = torch.zeros((1, 14), device=task.device, dtype=torch.float32)
    else:
        st_view = DiffRomState(
            x=task.rom.x,
            v=task.rom.v,
            servo=task.rom.servo,
            tension=task.rom.tension.reshape(1, 20),
            spin=task.rom.spin.reshape(1, 20),
            mem=task.rom.memory.reshape(1, 20, 3),
            rplay=task.rom.ratchet_play.reshape(1, 20),
            sink=task.rom.soil_sinkage.reshape(1, 20),
        )
        obs = compute_codesign_obs(
            st_view, phase,
            servo_neutral=sv_neutral,
            servo_half_span=sv_half_span,
            yaw_limit=float(hw.yaw_action_limit_rad) * 0.90,
            l_rest_eff=float(task.rom.rom.L_rest),
        )
        if clamped_rel_z is not None:
            obs = obs.clone()
            obs[:, 25:35] = clamped_rel_z
        if fixed_residual_act is not None:
            # Evaluate pure CPG + replayed pre-cliff residual
            with torch.no_grad():
                ph = phase[:, None]
                amp1 = torch.sigmoid(policy.seg_amp_logit)[None, :]
                amp2 = 0.35 * torch.tanh(policy.seg_amp2)[None, :]
                bias = 0.35 * torch.tanh(policy.seg_bias)[None, :]
                lr_d = 0.25 * torch.tanh(policy.seg_lr_diff)[None, :]
                wave_seg = bias + ramp * (
                    amp1 * torch.sin(ph + policy.seg_phase[None, :])
                    + amp2 * torch.sin(2.0 * ph + policy.seg_phase2[None, :])
                )
                sv_cpg = torch.stack((wave_seg + lr_d, wave_seg - lr_d), dim=-1).reshape(-1, 10)
                yw_cpg = torch.zeros((1, 4), device=task.device, dtype=torch.float32)
                act = torch.tanh(torch.cat((sv_cpg, yw_cpg), dim=-1) + ramp * fixed_residual_act)
                res_out = fixed_residual_act
        else:
            with torch.no_grad():
                res_out = policy.residual_scale * torch.tanh(policy.residual_net(obs))
                if not policy.allow_yaw_wave:
                    res_out = torch.cat((res_out[:, :10], torch.zeros_like(res_out[:, 10:])), dim=-1)
                act, _ = policy(obs, phase, ramp=ramp)
        sv_cmd = (sv_neutral + sv_half_span * act[:, :10]).clamp(sv_min, sv_max)

    d_sv = sv_step_cap * torch.tanh((sv_cmd - task.rom.servo) / max(sv_step_cap, 1e-4))
    cur_tgt = (task.rom.servo + d_sv).clamp(sv_min, sv_max)

    cur_yaw = torch.zeros((1, 4), device=task.device, dtype=torch.float32)
    if use_heading_hold:
        p_pl = task.rom.x[:, :, :3]
        q_pl = task.rom.x[:, :, 3:7]
        q_ex = q_pl[:, :, None, :].expand(1, 10, 2, 4)
        w_mid = (p_pl[:, :, None, :] + quat_rotate(q_ex, task.rom.mounts[None])).mean(dim=2)
        y_err = w_mid[:, 9, 1]
        dx_ht = (w_mid[:, 0, 0] - w_mid[:, 9, 0]).clamp_min(0.2)
        psi = torch.atan2(w_mid[:, 9, 1] - w_mid[:, 0, 1], dx_ht)
        steer = (task.cfg.heading_kp_y * y_err + task.cfg.heading_kp_psi * psi).clamp(-0.08, 0.08)
        cur_yaw[:, 2:4] = steer[:, None]

    return cur_tgt, cur_yaw, res_out


def run_four_branch_cliff_diagnosis(
    morph: MorphologyDesign,
    policy: CoDesignControlPolicy | None = None,
    *,
    t_fork_s: float = 2.60,
    t_end_s: float = 7.50,
    dx: float = 0.0115,
    device: str = 'cuda',
) -> dict[str, Any]:
    """Run Codex's exact 4-branch diagnostic fork (A/B/C/D) from ``t_fork_s`` to ``t_end_s``."""
    hw_v9 = HardwareConfig.v9_needle_clutch(tendon_pairing='independent_10d', terrain='soft_soil')
    spec = SerpWormMorphologySpec.from_hardware(
        hw_v9, alpha_t=morph.alpha_t, alpha_b=morph.alpha_b, alpha_L=morph.alpha_L, alpha_W=morph.alpha_W,
    )
    half_y = max(0.24, round(0.22 * max(1.0, morph.alpha_W) + 0.02, 3))
    cfg = SerpWormFullBearingSandCfg(
        batch=1,
        dx=float(dx),
        sand_x_range=(-2.10, 0.14),
        sand_y_range=(-half_y, half_y),
        hardware=spec.to_hardware_config(),
        loose_grain_count=512,
        device=device,
    )
    task = SerpWormFullBearingSandTask(cfg)
    nose_ref = -0.8195
    shift_x = nose_ref - float(task.rom.rest[0, 9, 0].item())
    max_tail_x = float(cfg.sand_x_range[1]) - 0.06
    if float(task.rom.rest[0, 0, 0].item()) + shift_x > max_tail_x:
        shift_x = max_tail_x - float(task.rom.rest[0, 0, 0].item())
    if abs(shift_x) > 1e-6:
        task.rom.rest[:, :, 0] += shift_x
        task.reset()
    if policy is not None:
        policy = policy.to(task.device).eval()
    ctrl_ticks = max(1, int(round(0.020 / task._dt_tick)))
    ctrl_dt = ctrl_ticks * task._dt_tick
    freq_hz = float(policy.gait_freq_hz.item()) if policy is not None else 1.45
    cyc_ticks = max(1, int(round((1.0 / max(freq_hz, 0.5)) / ctrl_dt)))

    # 1. Prefix run up to t_fork_s, buffering last 1-cycle neural residual & pre-cliff rel_z
    n_fork_ticks = int(round(t_fork_s / task._dt_tick))
    n_end_ticks = int(round(t_end_s / task._dt_tick))
    phase = torch.zeros((1,), device=task.device, dtype=torch.float32)
    res_ring: list[torch.Tensor] = []
    pre_ts: list[float] = []
    pre_xs: list[float] = []
    pre_zs: list[float] = []
    cur_tgt = torch.full((1, 10), float(task.hardware.servo_neutral_rad), device=task.device, dtype=torch.float32)
    cur_yaw = torch.zeros((1, 4), device=task.device, dtype=torch.float32)

    with torch.no_grad():
        for tick in range(n_fork_ticks):
            if tick % ctrl_ticks == 0:
                cur_tgt, cur_yaw, res_t = _step_policy_tick(task, policy, phase, ctrl_dt=ctrl_dt)
                res_ring.append(res_t.detach().clone())
                if len(res_ring) > cyc_ticks:
                    res_ring.pop(0)
                pre_ts.append(float(task.sim_time_s))
                pre_xs.append(float(task.rom.x[0, :, 0].mean().item()))
                pre_zs.append(float(task.rom.x[0, :, 2].mean().item()))
                if task.sim_time_s >= float(cfg.settle_s):
                    phase = phase + (2.0 * math.pi * ctrl_dt) * freq_hz
            task.step(cur_tgt, cur_yaw, ticks=1)

    snap = _snapshot_task(task)
    phase_fork = phase.detach().clone()
    clamped_rel_z = ((task.rom.x[:, :, 2] - 0.11) / 0.04).detach().clone()
    x_at_fork = float(task.rom.x[0, :, 0].mean().item())
    z_at_fork_mm = float(task.rom.x[0, :, 2].mean().item() * 1000.0)

    branches: dict[str, dict[str, Any]] = {}
    specs = {
        'A_closed_loop': dict(clamp_z=False, replay_res=False, z_shift=0.0),
        'B_clamp_rel_z': dict(clamp_z=True, replay_res=False, z_shift=0.0),
        'C_frozen_residual_cpg': dict(clamp_z=False, replay_res=True, z_shift=0.0),
        'D_grid_z_half_dx_shift': dict(clamp_z=False, replay_res=False, z_shift=0.5 * float(dx)),
    }

    for bname, bopt in specs.items():
        _restore_task(task, snap, z_grid_shift_m=bopt['z_shift'])
        ph_b = phase_fork.clone()
        ts_b = list(pre_ts)
        xs_b = list(pre_xs)
        zs_b = list(pre_zs)
        fz_post: list[float] = []
        res_idx = 0
        with torch.no_grad():
            for tick in range(n_fork_ticks, n_end_ticks):
                if tick % ctrl_ticks == 0:
                    fixed_res = res_ring[res_idx % len(res_ring)] if (bopt['replay_res'] and res_ring) else None
                    res_idx += 1
                    cur_tgt, cur_yaw, _ = _step_policy_tick(
                        task,
                        policy,
                        ph_b,
                        ctrl_dt=ctrl_dt,
                        clamped_rel_z=(clamped_rel_z if bopt['clamp_z'] else None),
                        fixed_residual_act=fixed_res,
                    )
                    ts_b.append(float(task.sim_time_s))
                    xs_b.append(float(task.rom.x[0, :, 0].mean().item()))
                    zs_b.append(float(task.rom.x[0, :, 2].mean().item()))
                    fz_post.append(float(task.last_wrench[0, :, 2].sum().item()))
                    if task.sim_time_s >= float(cfg.settle_s):
                        ph_b = ph_b + (2.0 * math.pi * ctrl_dt) * freq_hz
                task.step(cur_tgt, cur_yaw, ticks=1)

        summ = task.summary()
        x_end = float(task.rom.x[0, :, 0].mean().item())
        z_end_mm = float(task.rom.x[0, :, 2].mean().item() * 1000.0)
        # Sample 0.5 s trajectory checkpoints for exact velocity-vs-time profile
        t_samples: list[dict[str, float]] = []
        next_t = 0.0
        for ti, xi, zi in zip(ts_b, xs_b, zs_b):
            if ti + 1e-6 >= next_t:
                t_samples.append({
                    't_s': round(ti, 2),
                    'dist_mm': round((pre_xs[0] - xi) * 1000.0, 2),
                    'com_z_mm': round(zi * 1000.0, 2),
                })
                next_t += 0.5
        branches[bname] = {
            'post_fork_dist_mm': round((x_at_fork - x_end) * 1000.0, 2),
            'total_dist_mm': round((pre_xs[0] - x_end) * 1000.0, 2),
            'speed_pre_0_to_fork_mm_s': round(_ols_speed_mm_s(ts_b, xs_b, 0.5, t_fork_s), 2),
            'speed_mid_fork_to_5s_mm_s': round(_ols_speed_mm_s(ts_b, xs_b, t_fork_s, min(5.0, t_end_s)), 2),
            'speed_late_5s_to_end_mm_s': round(_ols_speed_mm_s(ts_b, xs_b, 5.0, t_end_s), 2),
            'com_z_at_fork_mm': round(z_at_fork_mm, 2),
            'com_z_end_mm': round(z_end_mm, 2),
            'com_z_drop_after_fork_mm': round(z_at_fork_mm - z_end_mm, 2),
            'mean_fz_post_n': round(float(np.mean(fz_post)) if fz_post else 0.0, 3),
            'robot_weight_n': round(float(task.robot_weight_n), 3),
            'min_belly_clearance_mm': round(float(summ['min_belly_clearance_mm']), 2),
            'n_strip_sand_penetrations': int(summ['n_strip_sand_penetrations']),
            'mpm_diagnostics': summ['mpm_diagnostics'],
            'clamp_stats': summ['clamp_stats'],
            'trajectory_0p5s': t_samples,
            'finite': bool(summ['finite']),
        }

    return {
        'morph': morph.as_dict(),
        'physical_dims_mm': spec.physical_dims_mm(),
        't_fork_s': float(t_fork_s),
        't_end_s': float(t_end_s),
        'dx_m': float(dx),
        'branches': branches,
    }


def run_grid_phase_sensitivity(
    morph_base: MorphologyDesign,
    morph_opt: MorphologyDesign,
    *,
    pol_base: CoDesignControlPolicy | None = None,
    pol_opt: CoDesignControlPolicy | None = None,
    duration_s: float = 5.0,
    dx: float = 0.0115,
    device: str = 'cuda',
) -> dict[str, Any]:
    """2x2 XY Eulerian grid-phase shift sensitivity comparing Original V9 vs Sand Opt."""
    hw_v9 = HardwareConfig.v9_needle_clutch(tendon_pairing='independent_10d', terrain='soft_soil')
    shifts = ((0.0, 0.0), (0.5 * dx, 0.0), (0.0, 0.5 * dx), (0.5 * dx, 0.5 * dx))
    results: list[dict[str, Any]] = []
    for sx, sy in shifts:
        row: dict[str, Any] = {'shift_xy_dx': [round(sx / dx, 2), round(sy / dx, 2)]}
        for tag, morph, pol in (('v9_base', morph_base, pol_base), ('sand_opt', morph_opt, pol_opt)):
            spec = SerpWormMorphologySpec.from_hardware(
                hw_v9, alpha_t=morph.alpha_t, alpha_b=morph.alpha_b, alpha_L=morph.alpha_L, alpha_W=morph.alpha_W,
            )
            half_y = max(0.24, round(0.22 * max(1.0, morph.alpha_W) + 0.02, 3))
            cfg = SerpWormFullBearingSandCfg(
                batch=1,
                dx=float(dx),
                sand_x_range=(-2.10, 0.14),
                sand_y_range=(-half_y, half_y),
                hardware=spec.to_hardware_config(),
                grid_origin_offset_m=(sx, sy, 0.0),
                loose_grain_count=256,
                device=device,
            )
            task = SerpWormFullBearingSandTask(cfg)
            nose_ref = -0.8195
            shift_x = nose_ref - float(task.rom.rest[0, 9, 0].item())
            max_tail_x = float(cfg.sand_x_range[1]) - 0.06
            if float(task.rom.rest[0, 0, 0].item()) + shift_x > max_tail_x:
                shift_x = max_tail_x - float(task.rom.rest[0, 0, 0].item())
            if abs(shift_x) > 1e-6:
                task.rom.rest[:, :, 0] += shift_x
                task.reset()

            n_ticks = int(round(duration_s / task._dt_tick))
            if pol is None:
                task.step(ticks=n_ticks)
            else:
                pol_dev = pol.to(task.device).eval()
                ctrl_ticks = max(1, int(round(0.020 / task._dt_tick)))
                ctrl_dt = ctrl_ticks * task._dt_tick
                freq_hz = float(pol_dev.gait_freq_hz.item())
                phase = torch.zeros((1,), device=task.device, dtype=torch.float32)
                cur_tgt = torch.full((1, 10), float(task.hardware.servo_neutral_rad), device=task.device, dtype=torch.float32)
                cur_yaw = torch.zeros((1, 4), device=task.device, dtype=torch.float32)
                with torch.no_grad():
                    for tick in range(n_ticks):
                        if tick % ctrl_ticks == 0:
                            cur_tgt, cur_yaw, _ = _step_policy_tick(task, pol_dev, phase, ctrl_dt=ctrl_dt)
                            if task.sim_time_s >= float(cfg.settle_s):
                                phase = phase + (2.0 * math.pi * ctrl_dt) * freq_hz
                        task.step(cur_tgt, cur_yaw, ticks=1)

            summ = task.summary()
            row[tag] = {
                'dist_mm': round(float(summ['forward_distance_m']) * 1000.0, 2),
                'speed_mm_s': round(float(summ['forward_distance_m']) / max(duration_s - cfg.settle_s, 1e-6) * 1000.0, 2),
                'fz_err_pct': round(float(summ['fz_rel_err']) * 100.0, 3),
                'min_belly_clr_mm': round(float(summ['min_belly_clearance_mm']), 2),
                'mpm_diagnostics': summ['mpm_diagnostics'],
            }
            del task
            torch.cuda.empty_cache()
        row['opt_leads'] = bool(row['sand_opt']['dist_mm'] > row['v9_base']['dist_mm'])
        results.append(row)
    return {
        'duration_s': float(duration_s),
        'dx_m': float(dx),
        'used_closed_loop_policies': bool(pol_base is not None and pol_opt is not None),
        'shifts': results,
        'opt_win_count': sum(1 for r in results if r['opt_leads']),
        'total_shifts': len(results),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--t-fork', type=float, default=2.60)
    ap.add_argument('--t-end', type=float, default=7.50)
    ap.add_argument('--phase-dur', type=float, default=4.5)
    ap.add_argument('--ckpt-base', type=Path, default=None)
    ap.add_argument('--ckpt-opt', type=Path, default=None)
    ap.add_argument('--out', type=Path, default=Path('benchmarks/results/mpm_cliff_diagnosis.json'))
    ap.add_argument('--device', type=str, default='cuda')
    args = ap.parse_args()

    t0 = time.perf_counter()
    pol_base: CoDesignControlPolicy | None = None
    pol_opt: CoDesignControlPolicy | None = None
    if args.ckpt_base is not None and args.ckpt_base.is_file():
        m_base, pol_base, _ = load_codesign_checkpoint(args.ckpt_base, device=args.device)
    else:
        m_base = MorphologyDesign(1.0, 1.0, 1.0, 1.0)
    if args.ckpt_opt is not None and args.ckpt_opt.is_file():
        m_opt, pol_opt, _ = load_codesign_checkpoint(args.ckpt_opt, device=args.device)
    else:
        m_opt = MorphologyDesign(0.815, 1.171, 1.088, 0.905)

    print('=== Running 4-Branch Velocity-Cliff Diagnosis (V9 Base & Sand Opt, Unified V9 Hardware) ===', flush=True)
    diag_base = run_four_branch_cliff_diagnosis(m_base, pol_base, t_fork_s=args.t_fork, t_end_s=args.t_end, device=args.device)
    print('  [V9 Base] branches:', json.dumps(diag_base['branches'], indent=2), flush=True)
    diag_opt = run_four_branch_cliff_diagnosis(m_opt, pol_opt, t_fork_s=args.t_fork, t_end_s=args.t_end, device=args.device)
    print('  [Sand Opt] branches:', json.dumps(diag_opt['branches'], indent=2), flush=True)

    print('=== Running 2x2 XY Grid-Phase Sensitivity (V9 Base vs Sand Opt) ===', flush=True)
    phase_sens = run_grid_phase_sensitivity(
        m_base, m_opt, pol_base=pol_base, pol_opt=pol_opt, duration_s=args.phase_dur, device=args.device,
    )
    print('  [Grid Phase] wins:', phase_sens['opt_win_count'], '/', phase_sens['total_shifts'], flush=True)

    payload = {
        'v9_base_4branch': diag_base,
        'sand_opt_4branch': diag_opt,
        'grid_phase_sensitivity': phase_sens,
        'wall_time_s': round(time.perf_counter() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'Wrote {args.out} in {payload["wall_time_s"]:.1f}s', flush=True)


if __name__ == '__main__':
    main()
