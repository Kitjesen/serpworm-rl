"""Comprehensive RTX 5060 verification suite for Phase-4 Track 2:
  1. Generalized-coordinate bilateral loop-closure / equality constraints (weld, connect, mimic, distance)
     jointly solved with SDF contacts & joint limits in NVRTC sm_120 (ConstrainedFeatherstoneGpuSolver).
  2. 2nd-order brushless FOC + back-EMF envelope + gearbox backlash/Stribeck + thermal derating + battery
     voltage sag actuator model (BrushlessActuatorModel, torch & NVRTC backends).
  3. 3D GPU Weakly-Compressible SPH fluid (dam-break, hydrostatic profile, Archimedes 50%-draft buoyancy,
     exact Newton's 3rd law two-way momentum conservation, 16,384-particle RTX 5060 benchmark) +
     batched GPU AeroHydroModel (lift, drag, Munk / added-mass parity).
"""
from __future__ import annotations

import math
import time

import pytest
import torch

from flexgraph.actuators import ActuatorElectroMechCfg, BrushlessActuatorModel, lipo_ocv_per_cell
from flexgraph.continuum.fluid_sph_gpu import (
    AeroHydroModel,
    AeroHydroSurfaceSpec,
    SphFluidGpuSolver,
    make_fluid_block,
    make_fluid_tank_world,
    sample_box_boundary_particles,
)
from flexgraph.featherstone.constraints import (
    ConstrainedFeatherstoneGpuSolver,
    EqualityConstraintSpec,
    build_fourbar_linkage_graph,
    build_mimic_parallel_gripper_graph,
    build_slider_crank_pushrod_graph,
    build_welded_dual_arm_graph,
)
from flexgraph.featherstone.tree import FeatherstoneRefSolver, build_go2_rigid_quadruped_graph
from flexgraph.sdf_world import BoxObstacleSDF, ComposableSDFWorld, HeightFieldSDF
from serpworm.physics.rom_nvrtc import is_nvrtc_available

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_nvrtc_available()),
    reason='CUDA GPU + NVRTC runtime required',
)


# ===========================================================================
# 1. Generalized-Coordinate Bilateral Equality & Loop-Closure Constraints
# ===========================================================================
@pytest.mark.parametrize('dtype', [torch.float64, torch.float32])
def test_fourbar_connect_loop_drift_and_cudagraph(dtype: torch.dtype) -> None:
    """Closed-loop 4-bar connect constraint: drift < 1e-4 m over 250 steps @ dt=5ms, zero sync, CUDAGraph parity."""
    g = build_fourbar_linkage_graph(kp=8.0, kd=0.2)
    B = 8
    eager = ConstrainedFeatherstoneGpuSolver(g, batch=B, dt=0.005, dtype=dtype, use_cuda_graph=False)
    graphed = ConstrainedFeatherstoneGpuSolver(g, batch=B, dt=0.005, dtype=dtype, use_cuda_graph=True)

    # Pre-build GPU target trajectory so step loop is 100% zero host sync
    t_steps = 250
    angles = eager.act_default[0] + 0.55 * torch.sin(
        torch.linspace(0.0, 2.0 * math.pi, t_steps, device='cuda', dtype=dtype)
    )
    tgts = angles[:, None, None].expand(t_steps, B, 1).contiguous()

    # Warm-up graph capture outside strict sync guard
    graphed.step(tgts[0], steps=1)
    graphed.reset()

    max_drift = torch.zeros((), device='cuda', dtype=dtype)
    max_motion = torch.zeros((), device='cuda', dtype=dtype)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode('error')
    try:
        for k in range(t_steps):
            eager.step(tgts[k], steps=1)
            graphed.step(tgts[k], steps=1)
            max_drift = torch.maximum(max_drift, eager.constraint_violation().abs().max())
            max_motion = torch.maximum(max_motion, (eager.q[:, 0] - eager.q_default[0]).abs().max())
    finally:
        torch.cuda.set_sync_debug_mode('default')

    torch.cuda.synchronize()
    drift_m = float(max_drift.item())
    q_diff = float((eager.q - graphed.q).abs().max().item())
    qd_diff = float((eager.qd - graphed.qd).abs().max().item())
    motion = float(max_motion.item())

    print(f'\n[fourbar {dtype}] max_drift={drift_m:.3e} m, cg_q_diff={q_diff:.3e}, motion={motion:.3f} rad')
    assert torch.isfinite(eager.q).all() and torch.isfinite(eager.qd).all()
    assert motion > 0.15, '4-bar crank must actually articulate'
    assert drift_m < 1e-4, f'4-bar connect drift {drift_m:.3e} m >= 1e-4 m'
    assert q_diff == 0.0 and qd_diff == 0.0, f'CUDAGraph parity mismatch: q={q_diff}, qd={qd_diff}'


def test_weld_6dof_loop_drift() -> None:
    """6-DoF welded dual-arm closed loop under gravity: position & orientation drift < 1e-4 over 250 steps."""
    g = build_welded_dual_arm_graph()
    solver = ConstrainedFeatherstoneGpuSolver(g, batch=4, dt=0.005, dtype=torch.float64)

    max_pos = 0.0
    max_rot = 0.0
    for _ in range(250):
        solver.step(steps=1)
        pos_err = float(solver.eq_violation[:, :3].norm(dim=-1).max().item())
        rot_err = float(solver.eq_violation[:, 3:6].norm(dim=-1).max().item())
        max_pos = max(max_pos, pos_err)
        max_rot = max(max_rot, rot_err)

    motion = float((solver.q - solver.q_default).abs().max().item())
    print(f'\n[weld 6-DoF] max_pos={max_pos:.3e} m, max_rot={max_rot:.3e} rad, motion={motion:.3f} rad')
    assert torch.isfinite(solver.q).all()
    assert motion > 0.05, 'Welded dual-arm loop should swing dynamically under gravity'
    assert max_pos < 1e-4 and max_rot < 1e-4


def test_mimic_parallel_gripper_joint_limits_and_contacts() -> None:
    """2-finger mimic gripper: |q_b - (-q_a)| < 1e-4 rad jointly with joint limits AND SDF obstacle contact."""
    g = build_mimic_parallel_gripper_graph(finger_limit=0.45)
    # Place capsule colliders on the two fingertips and an SDF cylinder/box pinch target between them
    g.metadata['capsule_colliders'] = [
        {'body_id': 2, 'p_a': (0.04, 0.0, 0.0), 'p_b': (0.09, 0.0, 0.0), 'radius_m': 0.012, 'mu': 0.8, 'name': 'fa'},
        {'body_id': 3, 'p_a': (0.04, 0.0, 0.0), 'p_b': (0.09, 0.0, 0.0), 'radius_m': 0.012, 'mu': 0.8, 'name': 'fb'},
    ]
    # Box block centered right between the two fingers at z = 0.43 m so closing fingers make real SDF contact
    world = ComposableSDFWorld(
        primitives=[
            HeightFieldSDF(z_offset_m=0.0),
            BoxObstacleSDF(center=(0.0, 0.0, 0.43), half_extents=(0.020, 0.04, 0.04)),
        ]
    )
    solver = ConstrainedFeatherstoneGpuSolver(g, world=world, batch=4, dt=0.005, dtype=torch.float64)

    max_mimic_err = 0.0
    max_contact_f = 0.0
    max_q_seen = 0.0
    min_q_seen = 0.0
    for k in range(250):
        # First open hard beyond joint limit (+0.9 > 0.45), then close firmly onto SDF block (-0.7)
        cmd_finger = 0.9 if k < 100 else -0.7
        tgt = torch.tensor([0.25 * math.sin(0.03 * k), cmd_finger], device='cuda', dtype=torch.float64)
        solver.step(tgt, steps=1)
        qa = solver.q[:, 1]
        qb = solver.q[:, 2]
        err = float((qb - (-qa)).abs().max().item())
        max_mimic_err = max(max_mimic_err, err)
        max_contact_f = max(max_contact_f, float(solver.body_contact_forces.norm(dim=-1).max().item()))
        max_q_seen = max(max_q_seen, float(qa.max().item()))
        min_q_seen = min(min_q_seen, float(qa.min().item()))

    print(
        f'\n[mimic gripper] max_err={max_mimic_err:.3e} rad, qa_range=[{min_q_seen:.3f}, {max_q_seen:.3f}], '
        f'max_contact_f={max_contact_f:.2f} N'
    )
    assert max_mimic_err < 1e-4, f'Mimic drift {max_mimic_err:.3e} >= 1e-4 rad'
    assert max_q_seen <= 0.45 + 2e-3, f'Joint upper limit violated: {max_q_seen:.4f} > 0.45'
    assert max_contact_f > 1.0, f'Expected active SDF pinch contact force, got {max_contact_f:.3f} N'


def test_distance_pushrod_slider_crank() -> None:
    """Slider-crank distance pushrod: length drift < 1e-4 m over 250 steps while spinning > 1 full revolution."""
    g = build_slider_crank_pushrod_graph(crank_len=0.06, rod_len=0.18)
    solver = ConstrainedFeatherstoneGpuSolver(g, batch=4, dt=0.005, dtype=torch.float64)

    max_dist_err = 0.0
    s_min, s_max = 1e9, -1e9
    for k in range(250):
        tgt = solver.act_default + 0.04 * k
        solver.step(tgt, steps=1)
        err = float(solver.constraint_violation().abs().max().item())
        max_dist_err = max(max_dist_err, err)
        sx = float(solver.q[0, 1].item())
        s_min = min(s_min, sx)
        s_max = max(s_max, sx)

    stroke = s_max - s_min
    print(f'\n[distance pushrod] max_err={max_dist_err:.3e} m, slider_stroke={stroke:.4f} m (expected ~0.12 m)')
    assert max_dist_err < 1e-4, f'Distance pushrod drift {max_dist_err:.3e} >= 1e-4 m'
    assert abs(stroke - 0.12) < 0.015, f'Expected ~2*crank_len=0.12 m stroke, got {stroke:.4f} m'


def test_unconstrained_parity_with_featherstone_ref() -> None:
    """ConstrainedFeatherstoneGpuSolver with no equalities matches FP64 FeatherstoneRefSolver on Go2."""
    g = build_go2_rigid_quadruped_graph()
    ref = FeatherstoneRefSolver(g, dt=0.005, pgs_iters=8, max_contacts=24)
    gpu = ConstrainedFeatherstoneGpuSolver(g, equalities=[], batch=2, dt=0.005, pgs_iters=8, max_contacts=24)

    q = ref.q.clone()
    qd = ref.qd.clone()
    tgt = ref.act_target.clone() + 0.08
    gpu.act_target.copy_(tgt.to(gpu.act_target)[None].expand(2, -1))
    for _ in range(30):
        q, qd, _ = ref.step_single(q, qd, tgt)
    gpu.step(steps=30)
    torch.cuda.synchronize()

    q_err = float((gpu.q[0].cpu() - q).abs().max().item())
    qd_err = float((gpu.qd[0].cpu() - qd).abs().max().item())
    print(f'\n[Go2 ref parity] q_err={q_err:.3e}, qd_err={qd_err:.3e}')
    assert q_err < 1e-11 and qd_err < 1e-10


def test_fourbar_simultaneous_sdf_contact_and_loop_closure() -> None:
    """Swinging 4-bar hitting an SDF floor: contact arrests link motion while loop closure stays < 1e-4 m."""
    g = build_fourbar_linkage_graph(height_m=0.22, crank_len=0.10, coupler_len=0.28, rocker_len=0.24, actuated_crank=False)
    g.metadata['capsule_colliders'] = [
        {'body_id': 1, 'p_a': (0.0, 0.0, 0.0), 'p_b': (0.10, 0.0, 0.0), 'radius_m': 0.02, 'mu': 0.7, 'name': 'crank_col'},
        {'body_id': 2, 'p_a': (0.0, 0.0, 0.0), 'p_b': (0.28, 0.0, 0.0), 'radius_m': 0.02, 'mu': 0.7, 'name': 'coupler_col'},
        {'body_id': 3, 'p_a': (0.0, 0.0, 0.0), 'p_b': (0.24, 0.0, 0.0), 'radius_m': 0.02, 'mu': 0.7, 'name': 'rocker_col'},
    ]
    # Place floor just below crank pivot so swinging crank/coupler genuinely impacts the SDF floor
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.12)])
    solver = ConstrainedFeatherstoneGpuSolver(g, world=world, batch=2, dt=0.005, dtype=torch.float64)

    max_drift = 0.0
    max_cf = 0.0
    for _ in range(250):
        solver.step(steps=1)
        max_drift = max(max_drift, float(solver.constraint_violation().abs().max().item()))
        max_cf = max(max_cf, float(solver.body_contact_forces.norm(dim=-1).max().item()))

    print(f'\n[4-bar + SDF contact] max_drift={max_drift:.3e} m, max_contact_f={max_cf:.2f} N')
    assert max_drift < 1e-4
    assert max_cf > 0.5, 'Expected ground floor impact on low-mounted 4-bar linkage'


# ===========================================================================
# 2. 2nd-Order Brushless FOC + Gearbox + Thermal + Battery Actuators
# ===========================================================================
def test_brushless_foc_back_emf_knee_curve_and_nvrtc_parity() -> None:
    """Brushless FOC speed-torque envelope (stall plateau -> knee -> no-load) + Torch/NVRTC parity + zero sync."""
    cfg = ActuatorElectroMechCfg(
        backlash_rad=0.0, c_th=1e9, r_bat_ohm=0.0, tau_coulomb=0.0, tau_static=0.0, viscous=0.0, capacity_ah=1e6
    )
    B = 36
    w = torch.linspace(0.0, 35.0, B, device='cuda', dtype=torch.float64)
    q = torch.zeros((B, 1), device='cuda', dtype=torch.float64)
    q_des = torch.full((B, 1), 100.0, device='cuda', dtype=torch.float64)

    m_torch = BrushlessActuatorModel(cfg, n_act=1, batch=B, dtype=torch.float64, backend='torch')
    m_nvrtc = BrushlessActuatorModel(cfg, n_act=1, batch=B, dtype=torch.float64, backend='nvrtc')

    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode('error')
    try:
        for _ in range(25):
            tau_t, tel_t = m_torch.step(q, w[:, None], q_des, 0.005)
            tau_n, tel_n = m_nvrtc.step(q, w[:, None], q_des, 0.005)
    finally:
        torch.cuda.set_sync_debug_mode('default')

    torch.cuda.synchronize()
    parity = max(float((tel_t[k] - tel_n[k]).abs().max().item()) for k in tel_t)
    w_no_load = (cfg.n_series * 4.20) / (cfg.gear_ratio * cfg.ke)  # ~29.32 rad/s
    w_knee = (cfg.n_series * 4.20 - cfg.i_max_a * cfg.r_phase_ohm) / (cfg.gear_ratio * cfg.ke)  # ~22.34 rad/s
    below_nl = w < w_no_load - 0.5
    env = m_torch.max_output_torque(w[:, None])
    curve_err = float((tau_t[below_nl] - env[below_nl]).abs().max().item())

    # Stall plateau constant below knee, strictly decreasing above knee, bounded current above no-load
    stall_tau = cfg.gear_ratio * cfg.kt * cfg.efficiency * cfg.i_max_a
    print(
        f'\n[FOC knee] stall={float(tau_t[0].item()):.3f} (ana={stall_tau:.3f}), '
        f'w_knee={w_knee:.2f}, w_nl={w_no_load:.2f}, curve_err={curve_err:.3e}, nvrtc_parity={parity:.3e}'
    )
    assert parity < 1e-10, f'Torch vs NVRTC actuator parity {parity:.3e}'
    assert curve_err < 1e-3, f'Speed-torque envelope mismatch {curve_err:.3e}'
    assert abs(float(tau_t[0].item()) - stall_tau) < 1e-3
    assert float(tau_t[w > w_knee + 2.0][0].item()) < 0.85 * stall_tau
    assert float(tel_t['i_q'].abs().max().item()) <= cfg.i_max_a + 1e-6


def test_gearbox_backlash_hysteresis_and_stribeck() -> None:
    """Gearbox backlash dead-zone: torque drops to 0 while crossing play; Stribeck shows breakaway drop."""
    cfg = ActuatorElectroMechCfg(
        backlash_rad=0.06, j_rotor=2.0e-4, kp=5.0, kd=0.0,
        tau_coulomb=0.40, tau_static=0.90, stribeck_vel=0.4, viscous=0.01, fric_eps=0.01,
    )
    m = BrushlessActuatorModel(cfg, n_act=1, batch=1, dtype=torch.float64, backend='nvrtc')
    q = torch.zeros((1, 1), device='cuda', dtype=torch.float64)
    qd = torch.zeros((1, 1), device='cuda', dtype=torch.float64)

    # 1. Drive positive until solidly engaged against +half_backlash (+0.03 rad)
    for _ in range(30):
        tau_pos, tel = m.step(q, qd, torch.tensor([[1.0]], device='cuda', dtype=torch.float64), 0.005)
    assert float(tel['gear_play'].item()) >= 0.03 - 1e-5
    assert float(tau_pos.item()) > 1.0

    # 2. Reverse command gently so rotor traverses the 0.06 rad dead-zone with zero transmitted torque
    saw_zero_torque = False
    for _ in range(60):
        tau_rev, tel = m.step(q, qd, torch.tensor([[-0.5]], device='cuda', dtype=torch.float64), 0.005)
        if abs(float(tau_rev.item())) < 1e-9 and float(tel['engaged'].item()) == 0.0:
            saw_zero_torque = True
    assert saw_zero_torque, 'Backlash reversal must exhibit zero-torque disengaged dead-zone'
    assert float(tel['gear_play'].item()) <= -0.03 + 1e-5, 'Rotor must engage opposite backlash flank'
    assert float(tau_rev.item()) < -0.5, 'Torque must resume after opposite-flank engagement'

    # 3. Stribeck curve: breakaway near v_slow > Coulomb valley at intermediate speed
    v_slow = torch.tensor([[0.05]], device='cuda', dtype=torch.float64)
    v_mid = torch.tensor([[1.2]], device='cuda', dtype=torch.float64)
    f_slow = float(m.stribeck(v_slow).item())
    f_mid = float(m.stribeck(v_mid).item())
    print(f'\n[backlash+stribeck] f_slow={f_slow:.3f} > f_mid={f_mid:.3f}, final_play={float(tel["gear_play"].item()):.4f}')
    assert f_slow > f_mid + 0.3, f'Expected Stribeck breakaway > Coulomb valley ({f_slow:.3f} vs {f_mid:.3f})'


def test_thermal_ode_and_automatic_derating() -> None:
    """Winding thermal ODE: temperature rises, R(T) grows linearly with alpha_Cu, torque derates above T_warn."""
    cfg = ActuatorElectroMechCfg(
        backlash_rad=0.0, c_th=4.0, r_th=4.0, t_amb=25.0, t_warn=65.0, t_max=105.0,
        r_phase_ohm=0.20, alpha_cu=0.00393, i_max_a=35.0,
        tau_coulomb=0.0, tau_static=0.0, viscous=0.0, r_bat_ohm=0.0,
    )
    m = BrushlessActuatorModel(cfg, n_act=1, batch=1, dtype=torch.float64, backend='nvrtc')
    q = torch.zeros((1, 1), device='cuda', dtype=torch.float64)
    qd = torch.zeros((1, 1), device='cuda', dtype=torch.float64)
    q_des = torch.full((1, 1), 100.0, device='cuda', dtype=torch.float64)

    # Let FOC current loop settle for 5 steps while still cold (~25 C) to measure cold stall torque
    for _ in range(5):
        tau_cold_t, _ = m.step(q, qd, q_des, 0.005)
    tau_cold_val = float(tau_cold_t.item())
    # Run under sustained stall current for 6 seconds so winding heats well past T_warn
    temps = []
    taus = []
    for _ in range(1200):
        tau_k, tel = m.step(q, qd, q_des, 0.005)
        temps.append(float(tel['temp'].item()))
        taus.append(float(tau_k.item()))

    T_end = temps[-1]
    R_end = float(tel['r_winding'].item())
    R_ana = cfg.r_phase_ohm * (1.0 + cfg.alpha_cu * (T_end - 25.0))
    der_end = float(tel['derate'].item())
    print(
        f'\n[thermal] T_end={T_end:.1f} C (T_warn={cfg.t_warn}, T_max={cfg.t_max}), '
        f'R={R_end:.4f} (ana={R_ana:.4f}), derate={der_end:.3f}, tau_cold={tau_cold_val:.2f} -> {taus[-1]:.2f}'
    )
    assert T_end > cfg.t_warn + 10.0, f'Expected heating past T_warn, got {T_end:.2f} C'
    assert T_end < cfg.t_max + 2.0, f'Automatic derating should prevent thermal runaway past T_max, got {T_end:.2f} C'
    assert abs(R_end - R_ana) < 1e-4
    assert der_end < 0.7 and taus[-1] < 0.5 * tau_cold_val


def test_battery_soc_voltage_sag_and_solver_coupling() -> None:
    """Battery bus voltage sag V_bus = V_oc(SoC) - I_tot*R_bat + direct torque coupling into Featherstone."""
    cfg = ActuatorElectroMechCfg(
        n_series=6, capacity_ah=2.0, r_bat_ohm=0.08, backlash_rad=0.0,
        tau_coulomb=0.0, tau_static=0.0, viscous=0.0, kp=40.0, kd=1.0,
    )
    m = BrushlessActuatorModel(cfg, n_act=4, batch=2, dtype=torch.float64, backend='torch')
    q = torch.zeros((2, 4), device='cuda', dtype=torch.float64)
    qd = torch.zeros((2, 4), device='cuda', dtype=torch.float64)
    # Env 0: idle; Env 1: heavy 4-joint stall load
    q_des = torch.tensor([[0.0, 0.0, 0.0, 0.0], [50.0, 50.0, 50.0, 50.0]], device='cuda', dtype=torch.float64)

    for _ in range(100):
        _, tel = m.step(q, qd, q_des, 0.01)

    # Check exact V_bus = V_oc(SoC_pre) - I_bus * R_bat (within 1-substep SoC delta < 5e-4 V)
    voc = cfg.n_series * lipo_ocv_per_cell(tel['soc'], cfg.ocv_table)
    v_pred = voc - tel['i_bus'] * cfg.r_bat_ohm
    sag_err = float((tel['v_bus'] - v_pred).abs().max().item())
    print(
        f'\n[battery] V_idle={float(tel["v_bus"][0].item()):.3f} V, V_load={float(tel["v_bus"][1].item()):.3f} V, '
        f'I_load={float(tel["i_bus"][1].item()):.1f} A, soc_load={float(tel["soc"][1].item()):.5f}, err={sag_err:.3e}'
    )
    assert sag_err < 5e-4
    assert float(tel['v_bus'][1].item()) < float(tel['v_bus'][0].item()) - 2.0
    assert float(tel['soc'][1].item()) < float(tel['soc'][0].item()) - 1e-4

    # Direct integration with ConstrainedFeatherstoneGpuSolver via tau_ext
    g = build_fourbar_linkage_graph(actuated_crank=True, kp=0.0, kd=0.0)
    sol = ConstrainedFeatherstoneGpuSolver(g, batch=2, dt=0.005, dtype=torch.float64)
    sol.use_tau_ext = True
    act = BrushlessActuatorModel(ActuatorElectroMechCfg(kp=15.0, kd=0.5), n_act=1, batch=2, dtype=torch.float64)
    target = sol.q_default[0] + 0.4
    for _ in range(80):
        tau_j, _ = act.step(sol.joint_pos, sol.joint_vel, torch.full((2, 1), target, device='cuda', dtype=torch.float64), 0.005)
        sol.tau_ext.zero_()
        sol.tau_ext[:, 0] = tau_j[:, 0]
        sol.step(steps=1)
    assert float(sol.constraint_violation().abs().max().item()) < 1e-4
    assert float((sol.joint_pos[:, 0] - target).abs().max().item()) < 0.15


# ===========================================================================
# 3. 3D GPU Weakly-Compressible SPH Fluid & Aerodynamics / Hydrodynamics
# ===========================================================================
def test_sph_dam_break_stability_and_cohesion() -> None:
    """3D GPU SPH dam-break collapse in SDF tank with cohesion + XSPH: 0 NaNs, spreads cleanly inside bounds."""
    sp = 0.025
    world = make_fluid_tank_world((0.0, 0.60), (-0.15, 0.15), z_min=0.0)
    pts = make_fluid_block((0.0, 0.20), (-0.15, 0.15), (0.0, 0.25), sp)
    sph = SphFluidGpuSolver(
        pts, world, spacing=sp, sound_speed=25.0, alpha_visc=0.20, nu_visc=1e-3, xsph_eps=0.10, cohesion=0.02
    )
    x_max0 = float(sph.x[0, :, 0].max().item())
    for _ in range(150):
        sph.step(0.004)
    torch.cuda.synchronize()

    x = sph.x[0]
    x_max1 = float(x[:, 0].max().item())
    print(
        f'\n[dam-break N={sph.N}] x_max: {x_max0:.3f} -> {x_max1:.3f} m, '
        f'z_min={float(x[:, 2].min().item()):.4f}, finite={sph.check_finite()}'
    )
    assert sph.check_finite()
    assert x_max1 > x_max0 + 0.22, f'Dam-break front failed to advance ({x_max0:.3f} -> {x_max1:.3f})'
    assert float(x[:, 0].min().item()) >= -1e-3 and float(x[:, 0].max().item()) <= 0.601
    assert float(x[:, 1].min().item()) >= -0.151 and float(x[:, 1].max().item()) <= 0.151
    assert float(x[:, 2].min().item()) >= -1e-3


def test_sph_hydrostatic_pressure_profile() -> None:
    """Settled 3D SPH tank reproduces linear hydrostatic pressure profile p(z) = rho0 * g * (z_surf - z)."""
    sp = 0.025
    world = make_fluid_tank_world((-0.15, 0.15), (-0.15, 0.15), z_min=0.0)
    pts = make_fluid_block((-0.15, 0.15), (-0.15, 0.15), (0.0, 0.25), sp)
    sph = SphFluidGpuSolver(
        pts, world, spacing=sp, sound_speed=25.0, alpha_visc=0.25, nu_visc=2e-3, xsph_eps=0.10, cohesion=0.0
    )
    for _ in range(200):
        sph.step(0.004)
    torch.cuda.synchronize()

    x = sph.x[0]
    z = x[:, 2]
    p = sph.pressure[0]
    z_surf = float(torch.quantile(z, 0.98).item()) + 0.5 * sp
    interior = (x[:, 0].abs() < 0.08) & (x[:, 1].abs() < 0.08) & (z > 0.03) & (z < z_surf - 0.045)
    z_i = z[interior]
    p_i = p[interior]
    p_ana = 1000.0 * 9.81 * (z_surf - z_i)
    rel_err = float((p_i.mean() - p_ana.mean()).abs().item() / p_ana.mean().item())
    # Pearson correlation between measured p(z) and analytical hydrostatic p_ana(z)
    pz = p_i - p_i.mean()
    pa = p_ana - p_ana.mean()
    corr = float((pz * pa).sum().item() / (pz.norm().item() * pa.norm().item() + 1e-12))

    # Layer-averaged hydrostatic profile correlation (removes discrete particle jitter)
    layer_z, layer_p, layer_ana = [], [], []
    for k_bin in range(1, 8):
        m_bin = interior & (z >= k_bin * sp) & (z < (k_bin + 1) * sp)
        if m_bin.any():
            zm = float(z[m_bin].mean().item())
            layer_z.append(zm)
            layer_p.append(float(p[m_bin].mean().item()))
            layer_ana.append(1000.0 * 9.81 * (z_surf - zm))
    lp = torch.tensor(layer_p)
    la = torch.tensor(layer_ana)
    layer_corr = float(((lp - lp.mean()) * (la - la.mean())).sum().item() / ((lp - lp.mean()).norm().item() * (la - la.mean()).norm().item() + 1e-12))

    print(
        f'\n[hydrostatic] p_mean={float(p_i.mean().item()):.1f} vs ana={float(p_ana.mean().item()):.1f} Pa, '
        f'rel_err={rel_err:.4f}, pt_corr={corr:.4f}, layer_corr={layer_corr:.4f}'
    )
    assert sph.check_finite()
    assert rel_err < 0.10, f'Hydrostatic mean pressure error {rel_err:.3f} >= 0.10'
    assert corr > 0.90 and layer_corr > 0.99, f'Hydrostatic linearity too low: pt={corr:.4f}, layer={layer_corr:.4f}'


def test_sph_archimedes_buoyancy_and_momentum_conservation() -> None:
    """Half-density rigid cube floats near 50% draft in 3D GPU SPH fluid + exact < 1e-4 momentum conservation."""
    # Part A: Exact Newton's 3rd law two-way linear momentum conservation (zero gravity, no wall contact)
    sp_m = 0.025
    free_world = make_fluid_tank_world((-10.0, 10.0), (-10.0, 10.0), z_min=-10.0, wall_height=20.0, gravity=(0.0, 0.0, 0.0))
    pts_m = make_fluid_block((-0.10, 0.10), (-0.10, 0.10), (0.0, 0.15), sp_m)
    cloud_m = sample_box_boundary_particles((0.05, 0.05, 0.05), sp_m, body_idx=0)
    for dt_t, tol in ((torch.float64, 1e-12), (torch.float32, 1e-4)):
        sph_m = SphFluidGpuSolver(
            pts_m, free_world, spacing=sp_m, sound_speed=20.0, gravity=(0.0, 0.0, 0.0),
            rigid_cloud=cloud_m, dtype=dt_t,
        )
        bx = torch.tensor([[[0.0, 0.0, 0.21]]], device='cuda', dtype=dt_t)
        bq = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]], device='cuda', dtype=dt_t)
        bv = torch.tensor([[[0.15, -0.10, -1.20, 0.2, -0.3, 0.1]]], device='cuda', dtype=dt_t)
        bm = torch.tensor([[0.5]], device='cuda', dtype=dt_t)
        bi = torch.tensor([[[100.0, 100.0, 100.0]]], device='cuda', dtype=dt_t)
        P0 = sph_m.linear_momentum()[0] + bm[0, 0] * bv[0, 0, :3]
        v0 = bv[0, 0, :3].clone()
        for _ in range(30):
            sph_m.step(0.002, body_x=bx, body_q=bq, body_v=bv, body_mass=bm, body_inv_inertia=bi, integrate_bodies=True)
        torch.cuda.synchronize()
        P1 = sph_m.linear_momentum()[0] + bm[0, 0] * bv[0, 0, :3]
        p_err = float((P1 - P0).norm().item())
        dv = float((bv[0, 0, :3] - v0).norm().item())
        print(f'\n[SPH momentum {dt_t}] |dP|={p_err:.3e} kg*m/s, |dv_body|={dv:.4f} m/s')
        assert dv > 0.2, 'Fluid-rigid impact must transfer substantial momentum'
        assert p_err < tol, f'Momentum conservation error {p_err:.3e} >= {tol}'

    # Also verify direct sphere impulse coupling (MultiPhysicsWorld-compatible API)
    sph_s = SphFluidGpuSolver(pts_m, free_world, spacing=sp_m, gravity=(0.0, 0.0, 0.0), dtype=torch.float64)
    bx_s = torch.tensor([[[0.0, 0.0, 0.12]]], device='cuda', dtype=torch.float64)
    bv_s = torch.tensor([[[0.0, 0.0, -1.0, 0.0, 0.0, 0.0]]], device='cuda', dtype=torch.float64)
    br_s = torch.tensor([[0.05]], device='cuda', dtype=torch.float64)
    bm_s = torch.tensor([[0.5]], device='cuda', dtype=torch.float64)
    Pf0 = sph_s.linear_momentum()[0].clone()
    w_s = sph_s.couple_rigid_bodies(bx_s, bv_s, br_s, bm_s, dt=0.002)
    Pf1 = sph_s.linear_momentum()[0]
    imp_err = float(((Pf1 - Pf0) + w_s[0, 0, :3] * 0.002).norm().item())
    assert imp_err < 1e-12

    # Part B: Archimedes 50%-draft buoyancy of half-density rigid cube in 3D GPU SPH tank
    sp = 0.020
    Lx = Ly = 0.48
    Hw = 0.28
    cube_L = 0.16
    hx = hy = hz = 0.5 * cube_L
    world_b = make_fluid_tank_world((-Lx / 2.0, Lx / 2.0), (-Ly / 2.0, Ly / 2.0), z_min=0.0)
    pts_all = make_fluid_block((-Lx / 2.0, Lx / 2.0), (-Ly / 2.0, Ly / 2.0), (0.0, Hw), sp)
    z0 = Hw + 0.02  # start too high (37.5% draft) so cube must sink into equilibrium!
    in_c = (
        (pts_all[:, 0].abs() < hx + 0.25 * sp)
        & (pts_all[:, 1].abs() < hy + 0.25 * sp)
        & ((pts_all[:, 2] - z0).abs() < hz + 0.25 * sp)
    )
    cloud = sample_box_boundary_particles((hx, hy, hz), sp, body_idx=0, shell_layers=2)
    sph_b = SphFluidGpuSolver(
        pts_all[~in_c], world_b, spacing=sp, sound_speed=30.0,
        alpha_visc=0.25, nu_visc=2e-3, xsph_eps=0.10, cohesion=0.0,
        rb_alpha=0.25, rb_nu=3e-3, rigid_cloud=cloud,
    )
    m_cube = 500.0 * (cube_L ** 3)  # exact half-density (500 vs 1000 kg/m^3)
    I_cube = m_cube * (cube_L ** 2) / 6.0
    bx = torch.tensor([[[0.0, 0.0, z0]]], device='cuda')
    bq = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]], device='cuda')
    bv = torch.zeros((1, 1, 6), device='cuda')
    bm = torch.tensor([[m_cube]], device='cuda')
    bi = torch.tensor([[[1.0 / I_cube, 1.0 / I_cube, 1.0 / I_cube]]], device='cuda')

    for _ in range(450):
        w = sph_b.step(
            0.004, body_x=bx, body_q=bq, body_v=bv, body_mass=bm, body_inv_inertia=bi,
            integrate_bodies=True, body_lin_damp=1.5, body_ang_damp=3.0,
        )
    torch.cuda.synchronize()

    x = sph_b.x[0]
    r_xy = torch.maximum((x[:, 0] - bx[0, 0, 0]).abs(), (x[:, 1] - bx[0, 0, 1]).abs())
    z_water = float(torch.quantile(x[r_xy > hx + 0.04, 2], 0.98).item()) + 0.5 * sp
    zc = float(bx[0, 0, 2].item())
    draft_frac = (z_water - (zc - hz)) / cube_L
    fz = float(w[0, 0, 2].item())
    weight = m_cube * 9.81

    print(
        f'\n[Archimedes 50% cube] zc={zc:.4f}, z_water={z_water:.4f}, draft={draft_frac:.4f} (target=0.5000), '
        f'Fz={fz:.2f}/{weight:.2f} N, vz={float(bv[0, 0, 2].item()):+.4f} m/s'
    )
    assert sph_b.check_finite()
    assert abs(draft_frac - 0.50) < 0.07, f'Archimedes 50% draft out of tolerance: {draft_frac:.4f}'
    assert abs(fz - weight) / weight < 0.08, f'Buoyancy force {fz:.2f} N != weight {weight:.2f} N'
    assert abs(float(bv[0, 0, 2].item())) < 0.03


def test_aero_hydro_model_lift_drag_added_mass_parity() -> None:
    """AeroHydroModel: exact analytical lift/drag polar, orthogonality, CP torque, added-mass & Munk moment."""
    alpha_deg = 8.0
    alpha = math.radians(alpha_deg)
    rho = 1000.0
    area = 0.08
    V = 2.5
    cp = (0.0, 0.25, 0.0)
    spec = AeroHydroSurfaceSpec(
        body_idx=0, area=area, local_pos=cp, local_normal=(0.0, 0.0, 1.0),
        fluid_density=rho, cl_slope=2.0 * math.pi, cd0=0.02, aspect_ratio=6.0, oswald_e=0.85,
        stall_angle_rad=-1.0,  # pure flat-plate C_L = sin(2a), C_D = cd0 + cd_perp*sin^2(a) for exact closed form
        cl_max_plate=1.0, cd_perp=1.28,
        added_mass_lin=(1.5, 4.0, 6.0), added_mass_ang=(0.1, 0.2, 0.3),
    )
    model = AeroHydroModel([spec], n_bodies=1, device='cuda', dtype=torch.float64)

    # Pitch body nose-up by +alpha around +y (in RHS: rotate +z normal backward -> n = (-sin a, 0, cos a) -> angle = -alpha about +y)
    half = -0.5 * alpha
    bx = torch.tensor([[[0.0, 0.0, 0.0, 0.0, math.sin(half), 0.0, math.cos(half)]]], device='cuda', dtype=torch.float64)
    bv = torch.tensor([[[V, 0.0, 0.0, 0.0, 0.0, 0.0]]], device='cuda', dtype=torch.float64)
    ba = torch.tensor([[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]], device='cuda', dtype=torch.float64)

    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode('error')
    try:
        f_w, t_w = model.compute_wrenches(bx, bv, body_acc=ba)
    finally:
        torch.cuda.set_sync_debug_mode('default')

    torch.cuda.synchronize()
    q_dyn = 0.5 * rho * V * V * area
    f_lift_ana = q_dyn * math.sin(2.0 * alpha)
    f_drag_ana = q_dyn * (0.02 + 1.28 * (math.sin(alpha) ** 2))
    # Added-mass Munk moment in body frame: R^T (V,0,0) = (V cos a, 0, -V sin a)
    # p_a = (1.5 V cos a, 0, -6.0 V sin a) -> (-v_r x p_a)_y = -(m_z - m_x) V^2 sin a cos a (nose-up destabilizing!)
    munk_y_ana = -(6.0 - 1.5) * V * V * math.sin(alpha) * math.cos(alpha)
    # Plus CP lever torque: r_cp = (0, 0.25, 0) x (-f_drag, 0, f_lift) = (0.25*f_lift, 0, 0.25*f_drag)
    fx, fy, fz = [float(v) for v in f_w[0, 0].tolist()]
    tx, ty, tz = [float(v) for v in t_w[0, 0].tolist()]

    print(
        f'\n[AeroHydro] Fx={fx:.3f} (ana={-f_drag_ana:.3f}), Fz={fz:.3f} (ana={f_lift_ana:.3f}), '
        f'Tx={tx:.3f} (ana={0.25*f_lift_ana:.3f}), Ty_munk={ty:.3f} (ana={munk_y_ana:.3f})'
    )
    assert abs(fx - (-f_drag_ana)) < 1e-6
    assert abs(fy) < 1e-9
    assert abs(fz - f_lift_ana) < 1e-6
    assert abs(tx - 0.25 * f_lift_ana) < 1e-6
    assert abs(ty - munk_y_ana) < 1e-6
    assert abs(tz - 0.25 * f_drag_ana) < 1e-6

    # Verify added-mass inertial resistance -M_A * a under pure acceleration
    bv0 = torch.zeros_like(bv)
    ba_x = torch.tensor([[[2.0, 0.0, 0.0, 0.0, 0.0, 0.0]]], device='cuda', dtype=torch.float64)
    bx_id = torch.tensor([[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]], device='cuda', dtype=torch.float64)
    w6 = model.compute_wrench_6d(bx_id, bv0, body_acc=ba_x)
    assert abs(float(w6[0, 0, 0].item()) - (-1.5 * 2.0)) < 1e-9


def test_sph_16k_rtx5060_benchmark() -> None:
    """Live RTX 5060 3D SPH throughput benchmark at N=16,384 particles (<10s, zero host sync)."""
    sp = 0.02
    pts = make_fluid_block((-0.32, 0.32), (-0.32, 0.32), (0.0, 0.32), sp)[:16384]
    assert pts.shape[0] == 16384
    world = make_fluid_tank_world((-0.50, 0.50), (-0.50, 0.50), z_min=0.0)
    sph = SphFluidGpuSolver(pts, world, spacing=sp, sound_speed=25.0)

    # Warmup
    for _ in range(5):
        sph.step(0.0004, substeps=1)
    torch.cuda.synchronize()

    n_steps = 200
    t0 = time.perf_counter()
    torch.cuda.set_sync_debug_mode('error')
    try:
        for _ in range(n_steps):
            sph.step(0.0004, substeps=1)
    finally:
        torch.cuda.set_sync_debug_mode('default')
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    pps = (pts.shape[0] * n_steps) / elapsed

    print(f'\n[SPH RTX 5060 bench] N={pts.shape[0]}, {n_steps} substeps in {elapsed*1000:.1f} ms -> {pps/1e6:.2f} M particles/s')
    assert sph.check_finite()
    assert elapsed < 10.0
    assert pps > 2.0e6, f'Expected > 2M particles/s on RTX 5060, got {pps/1e6:.2f}M'
