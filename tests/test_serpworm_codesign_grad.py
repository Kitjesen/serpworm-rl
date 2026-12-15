"""Exact Analytical Reverse-Mode IFT Verification for Phase-11 SerpWorm Morphology + Control Co-Design.

Verifies `rom_hyper_adjoint.cu` & `rom_diff_gpu.py` across:
  1. Exact backward compatibility: `[B, 6]` vs `[B, 10]` with trailing ones = bit-identical `0.0` diff,
     plus 20-step forward parity vs `RomCore` (`rom_physics.cu`) inside a curved 90-deg pipe with
     120-point strip-bow contact enabled (`max|dx| < 1e-5`).
  2. Open Ground (including strip-bow belly contact + asymmetric roll/yaw excitation) analytical IFT
     gradients vs Central Finite Differences for all 4 morphology params + controls (`cos >= 0.999`).
  3. Curved Pipe (90-deg L-bend, S-bend, sharp L-duct, cosine taper) analytical IFT gradients of
     trajectory + `wall_energy` vs Central FD for all 4 morphology params + controls (`cos >= 0.999`).
  4. Soft Bekker Sand (`arpc_soft_soil` with active rut sinkage & wavy slope) analytical IFT
     gradients vs Central FD for all 4 morphology params + controls (`cos >= 0.999`).
  5. Differentiable `build_morph_initial_state`, `work`, `total_mass_kg`, `CoT`, and `wall_energy`
     end-to-end multi-substep autograd gradients vs Central FD (`cos >= 0.999`, rel err `< 3%`).
  6. Multi-step joint Co-Design Adam descent (`speed + CoT + wall_energy`) across batched curved pipes.
"""
from __future__ import annotations

import math
import pytest
import torch

from serpworm.config import HardwareConfig
from serpworm.physics.pipe_geometry import (
    make_bend90_pipe,
    make_right_angle_duct,
    make_scurve_pipe,
    make_taper_pipe,
)
from serpworm.physics.rom_core import RomCore
from serpworm.physics.rom_diff_gpu import (
    ALL_DIFF_PARAM_NAMES,
    DIFF_PARAM_NAMES,
    MORPH_PARAM_NAMES,
    DiffRolloutMetrics,
    DiffRomHyperGpu,
    DiffRomState,
    MfRomTangentPack,
    build_morph_initial_state,
    compute_effective_total_mass_diff,
    fit_mf_local_rom_tangents,
    is_diff_rom_available,
)

pytestmark = pytest.mark.skipif(
    not is_diff_rom_available(),
    reason='CUDA GPU + NVRTC required for SerpWorm Co-Design gradient tests',
)


def _cosine_and_rel(g_an: torch.Tensor, g_fd: torch.Tensor) -> tuple[float, float]:
    a = g_an.detach().reshape(-1).double()
    b = g_fd.detach().reshape(-1).double()
    cos = float(torch.nn.functional.cosine_similarity(a[None], b[None]).item())
    rel = float((a - b).norm() / max(float(b.norm()), float(a.norm()), 1e-12))
    return cos, rel


def _v9_smooth_hw(terrain: str = 'hard', *, strip_node_contact: bool = False) -> HardwareConfig:
    hw = HardwareConfig.v9_needle_clutch(tendon_pairing='independent_10d', terrain=terrain)
    hw.servo_deadband_rad = 0.0
    hw.yaw_static_friction_nm = 0.0
    hw.strip_node_contact = bool(strip_node_contact)
    return hw


def _fd_check_morph_and_controls(
    label: str,
    sv_des: torch.Tensor,
    yw_des: torch.Tensor,
    dp10: torch.Tensor,
    eval_loss_fn,
    *,
    morph_eps: tuple[float, float, float, float] = (5e-4, 5e-4, 5e-4, 5e-4),
    ctrl_eps: float = 5e-4,
    cos_min: float = 0.999,
    rel_max: float = 0.03,
    min_abs_fd: float = 1e-3,
) -> dict[str, tuple[float, float, float]]:
    """Compare analytical reverse-mode IFT gradients against central FD for 4 morph params + controls."""
    dp_req = dp10.detach().clone().requires_grad_(True)
    sv_req = sv_des.detach().clone().requires_grad_(True)
    yw_req = yw_des.detach().clone().requires_grad_(True)
    loss = eval_loss_fn(dp_req, sv_req, yw_req)
    loss.backward()

    assert torch.isfinite(dp_req.grad).all(), f'{label}: non-finite dp grad'
    assert torch.isfinite(sv_req.grad).all(), f'{label}: non-finite servo_des grad'
    assert torch.isfinite(yw_req.grad).all(), f'{label}: non-finite yaw_des grad'

    an_morph = dp_req.grad[0, 6:10].detach().clone()
    fd_morph = torch.zeros(4, device=dp10.device, dtype=torch.float32)
    stats: dict[str, tuple[float, float, float]] = {}

    for m_idx, m_name in enumerate(MORPH_PARAM_NAMES):
        col = 6 + m_idx
        eps = morph_eps[m_idx]
        with torch.no_grad():
            dpp = dp10.clone(); dpp[0, col] += eps
            dpm = dp10.clone(); dpm[0, col] -= eps
            lp = float(eval_loss_fn(dpp, sv_des, yw_des).item())
            lm = float(eval_loss_fn(dpm, sv_des, yw_des).item())
            fd_val = (lp - lm) / (2.0 * eps)
        fd_morph[m_idx] = fd_val
        an_val = float(an_morph[m_idx].item())
        rel = abs(an_val - fd_val) / max(abs(fd_val), abs(an_val), 1e-8)
        stats[m_name] = (an_val, fd_val, rel)
        print(f'  [{label:14s}] {m_name:22s}: an={an_val:13.6f}, fd={fd_val:13.6f}, rel={rel:.3e}')
        assert abs(fd_val) > min_abs_fd, f'{label}/{m_name}: sensitivity too small ({fd_val:.3e})'
        assert rel < rel_max, f'{label}/{m_name}: rel_err {rel:.3e} >= {rel_max}'

    cos_m, rel_m = _cosine_and_rel(an_morph, fd_morph)
    print(f'  [{label:14s}] 4D morph vec          : cos={cos_m:.6f}, rel={rel_m:.3e}')
    assert cos_m >= cos_min, f'{label} morph cos={cos_m:.6f} < {cos_min}'
    assert rel_m < rel_max, f'{label} morph rel={rel_m:.3e} >= {rel_max}'

    # Central FD check for servo_des + yaw_des controls
    for cname, g_an, is_sv in (('servo_des', sv_req.grad, True), ('yaw_des', yw_req.grad, False)):
        ga = g_an.detach().reshape(-1)
        gf = torch.zeros_like(ga)
        base = sv_des if is_sv else yw_des
        for k in range(ga.numel()):
            with torch.no_grad():
                tp = base.clone(); tp.reshape(-1)[k] += ctrl_eps
                tm = base.clone(); tm.reshape(-1)[k] -= ctrl_eps
                if is_sv:
                    lp = float(eval_loss_fn(dp10, tp, yw_des).item())
                    lm = float(eval_loss_fn(dp10, tm, yw_des).item())
                else:
                    lp = float(eval_loss_fn(dp10, sv_des, tp).item())
                    lm = float(eval_loss_fn(dp10, sv_des, tm).item())
                gf[k] = (lp - lm) / (2.0 * ctrl_eps)
        cos_c, rel_c = _cosine_and_rel(ga, gf)
        print(f'  [{label:14s}] {cname:22s}: cos={cos_c:.6f}, rel={rel_c:.3e}')
        assert cos_c >= cos_min, f'{label}/{cname} cos={cos_c:.6f} < {cos_min}'
        assert rel_c < rel_max, f'{label}/{cname} rel={rel_c:.3e} >= {rel_max}'
    return stats


def test_backward_compat_6d_vs_10d_bit_identical_and_pipe_parity():
    """`[B, 6]` vs `[B, 10]` with trailing ones must be bit-identical (`0.0` diff) in forward & backward."""
    assert len(DIFF_PARAM_NAMES) == 6
    assert len(MORPH_PARAM_NAMES) == 4
    assert len(ALL_DIFF_PARAM_NAMES) == 10

    hw = _v9_smooth_hw('hard', strip_node_contact=False)
    B = 2
    sim = DiffRomHyperGpu(batch=B, dt=0.001, device='cuda', hardware=hw)
    st = sim.initial_state(settle_steps=200)

    gen = torch.Generator(device='cuda').manual_seed(7)
    sv_des = hw.servo_neutral_rad + 0.20 * torch.randn((B, 4, 10), device='cuda', generator=gen)
    yw_des = 0.25 * torch.randn((B, 4, 4), device='cuda', generator=gen)

    dp6 = sim.default_diff_params()
    dp6[:, 0] = torch.tensor([0.28, 0.45], device='cuda')
    dp6[:, 1] = torch.tensor([0.92, 1.14], device='cuda')
    dp6[:, 3] = torch.tensor([0.88, 1.08], device='cuda')
    dp10 = torch.cat((dp6, torch.ones((B, 4), device='cuda')), dim=-1)

    dp6_r = dp6.clone().requires_grad_(True)
    sv6_r = sv_des.clone().requires_grad_(True)
    yw6_r = yw_des.clone().requires_grad_(True)
    x0_6 = st.x.clone().requires_grad_(True)
    st6 = DiffRomState(x0_6, st.v, st.servo, st.tension, st.spin, st.mem, st.rplay, st.sink)
    x6, v6, sv6, sf6, m6 = sim.rollout_diff(st6, sv6_r, yw6_r, dp6_r, substeps_per_step=3, return_metrics=True)
    (x6.square().sum() + v6.square().sum() + m6.work.sum() + m6.cot.sum()).backward()

    dp10_r = dp10.clone().requires_grad_(True)
    sv10_r = sv_des.clone().requires_grad_(True)
    yw10_r = yw_des.clone().requires_grad_(True)
    x0_10 = st.x.clone().requires_grad_(True)
    st10 = DiffRomState(x0_10, st.v, st.servo, st.tension, st.spin, st.mem, st.rplay, st.sink)
    x10, v10, sv10, sf10, m10 = sim.rollout(st10, sv10_r, yw10_r, dp10_r, substeps_per_step=3, return_metrics=True)
    (x10.square().sum() + v10.square().sum() + m10.work.sum() + m10.cot.sum()).backward()

    assert isinstance(m6, DiffRolloutMetrics) and isinstance(m10, DiffRolloutMetrics)
    assert dp6_r.grad.shape == (B, 6)
    assert dp10_r.grad.shape == (B, 10)
    assert float((x6 - x10).abs().max().item()) == 0.0
    assert float((v6 - v10).abs().max().item()) == 0.0
    assert float((sv6 - sv10).abs().max().item()) == 0.0
    assert float((sf6.tension - sf10.tension).abs().max().item()) == 0.0
    assert float((m6.work - m10.work).abs().max().item()) == 0.0
    assert float((m6.wall_energy - m10.wall_energy).abs().max().item()) == 0.0
    assert float((m6.cot - m10.cot).abs().max().item()) == 0.0
    assert float((dp6_r.grad - dp10_r.grad[:, :6]).abs().max().item()) == 0.0
    assert float((sv6_r.grad - sv10_r.grad).abs().max().item()) == 0.0
    assert float((yw6_r.grad - yw10_r.grad).abs().max().item()) == 0.0
    assert float((x0_6.grad - x0_10.grad).abs().max().item()) == 0.0

    # Verify exact 20-step forward parity vs RomCore (rom_physics.cu, full 12x12 bow stiffness)
    # INSIDE a curved bend90 pipe with strip_node_contact=True at unit morphology (1, 1, 1, 1)!
    hw_p = _v9_smooth_hw('hard', strip_node_contact=True)
    sim_p = DiffRomHyperGpu(batch=1, dt=0.001, device='cuda', hardware=hw_p, rom=sim.rom)
    ref_p = RomCore(5, 1, dt=0.001, device='cuda', hardware=hw_p, rom=sim.rom, tangent_interval=1)
    pipe_bend = make_bend90_pipe(x_entry=0.25, x_bend=-0.50, R_bend=0.50, r_in=0.105, k_wall=3200.0)
    sim_p.pipe_cfg[0] = torch.tensor(pipe_bend, device='cuda', dtype=torch.float32)
    sim_p.mark_params_dirty()
    ref_p.pipe_cfg[0] = torch.tensor(pipe_bend, device='cuda', dtype=torch.float32)

    st_p = sim_p.initial_state(settle_steps=0)
    st_p.x[:, :, 1] += 0.025  # push plates & strips into active curved-pipe wall contact
    ref_p.x.copy_(st_p.x)

    sv_c = torch.full((1, 20, 10), hw_p.servo_neutral_rad + 0.35, device='cuda', dtype=torch.float32)
    yw_c = torch.tensor([[[0.25, -0.20, 0.18, -0.15]]], device='cuda', dtype=torch.float32).expand(1, 20, 4).contiguous()
    with torch.no_grad():
        _, _, _, sf_p, met_p = sim_p.rollout_diff(st_p, sv_c, yw_c, substeps_per_step=1, return_metrics=True)
        ref_p.target.copy_(sv_c[:, 0])
        ref_p.yaw.copy_(yw_c[:, 0])
        ref_p.advance_steps(20)

    dx_max = float((sf_p.x - ref_p.x).abs().max().item())
    dv_max = float((sf_p.v - ref_p.v).abs().max().item())
    assert float(met_p.wall_energy.item()) > 10.0, 'Expected active curved-pipe wall contact energy'
    assert dx_max < 1e-5, f'Curved-pipe parity dx={dx_max:.3e} >= 1e-5'
    assert dv_max < 1e-3, f'Curved-pipe parity dv={dv_max:.3e} >= 1e-3'
    print(f'\n  [Bend90 Pipe Parity 20-step] max|dx|={dx_max:.3e}, max|dv|={dv_max:.3e}, wall_E={float(met_p.wall_energy.item()):.3f}')


def test_open_ground_morph_and_control_fd_gradients():
    """Open Ground (with strip-bow belly contact + roll/yaw excitation): all 4 morph params + controls cos >= 0.999."""
    hw = _v9_smooth_hw('hard', strip_node_contact=True)
    sim = DiffRomHyperGpu(batch=1, dt=0.001, device='cuda', hardware=hw, ground_contact=True)
    st = sim.initial_state(settle_steps=300)

    # Warm up with asymmetric servo + yaw so wheels roll/slip, strips bow, and lateral wheel track lever arm is active
    with torch.no_grad():
        sv_w = torch.tensor(
            [[[1.75, 1.35, 1.80, 1.30, 1.70, 1.40, 1.85, 1.25, 1.75, 1.35]]],
            device='cuda',
            dtype=torch.float32,
        )
        yw_w = torch.tensor([[[0.28, -0.24, 0.26, -0.22]]], device='cuda', dtype=torch.float32)
        _, _, _, st = sim.rollout_diff(st, sv_w, yw_w, substeps_per_step=35)
    st = st.detach()
    # Lower slightly so bottom strip bows also engage ground belly clearance
    st.x[:, :, 2] -= 0.025

    sv_des = (st.servo + 0.004)[:, None, :].clone()
    yw_des = torch.tensor([[[0.30, -0.25, 0.22, -0.28]]], device='cuda', dtype=torch.float32)
    dp10 = sim.default_diff_params(include_morph=True)
    dp10[:, 0] = 0.28
    dp10[:, 6] = 1.05  # alpha_t
    dp10[:, 7] = 1.25  # alpha_b (engages both k_arch and strip-bow ground belly clearance!)
    dp10[:, 8] = 1.03  # alpha_L
    dp10[:, 9] = 1.07  # alpha_W

    w_v = torch.linspace(0.5, 2.0, 60, device='cuda').view(1, 1, 10, 6)
    with torch.no_grad():
        _, vt0, svt0, _, met0 = sim.rollout_diff(st, sv_des, yw_des, dp10, substeps_per_step=1, return_metrics=True)

    def eval_loss(dp_, sv_, yw_):
        _, vt, svt, _, met = sim.rollout_diff(
            st, sv_, yw_, dp_, substeps_per_step=1, return_metrics=True
        )
        return ((vt - vt0) * w_v).sum() + 2.0 * (svt - svt0).sum() + 25.0 * (met.work - met0.work).sum()

    print('\n[Test 2: Open Ground Morphology + Control FD]')
    _fd_check_morph_and_controls(
        'open_ground', sv_des, yw_des, dp10, eval_loss,
        morph_eps=(5e-4, 5e-4, 5e-4, 5e-4),
    )


def test_curved_pipe_lbend_sbend_lduct_taper_fd_gradients():
    """Curved Pipes (L-bend, S-bend, sharp L-duct, cosine taper): all 4 morph params + wall_energy + controls cos >= 0.999."""
    hw = _v9_smooth_hw('hard', strip_node_contact=True)
    sim = DiffRomHyperGpu(batch=1, dt=0.001, device='cuda', hardware=hw, ground_contact=True)

    base_st = sim.initial_state(settle_steps=200)
    with torch.no_grad():
        sv_w = torch.full((1, 1, 10), hw.servo_neutral_rad + 0.35, device='cuda', dtype=torch.float32)
        yw_w = torch.tensor([[[0.25, -0.22, 0.24, -0.20]]], device='cuda', dtype=torch.float32)
        _, _, _, base_st = sim.rollout_diff(base_st, sv_w, yw_w, substeps_per_step=25)
    base_st = base_st.detach()

    sv_des = (base_st.servo + 0.004)[:, None, :].clone()
    yw_des = torch.tensor([[[0.28, -0.24, 0.20, -0.26]]], device='cuda', dtype=torch.float32)
    w_v = torch.linspace(0.5, 2.0, 60, device='cuda').view(1, 1, 10, 6)

    pipe_cases = [
        (
            'pipe_bend90',
            make_bend90_pipe(x_entry=0.25, x_bend=-0.45, R_bend=0.45, r_in=0.104, bend_sgn=1.0, k_wall=3200.0),
            0.032,
        ),
        (
            'pipe_scurve',
            make_scurve_pipe(x_entry=0.25, x_bend=-0.40, R_bend=0.48, bend_angle_deg=65.0, r_in=0.104, bend_sgn=1.0, k_wall=3200.0),
            0.032,
        ),
        (
            'pipe_L_duct',
            make_right_angle_duct(x_entry=0.25, x_corner=-0.50, width=0.204, height=0.200, bend_sgn=1.0, k_wall=3200.0),
            0.030,
        ),
        (
            'pipe_taper',
            make_taper_pipe(x_entry=0.25, x_taper_start=-0.10, L_taper=0.65, r_in=0.112, r_out=0.095, k_wall=3200.0),
            0.025,
        ),
    ]

    print('\n[Test 3: Curved Pipe (L-bend, S-bend, L-duct, Taper) Morphology + Wall Energy FD]')
    for pname, pcfg, y_shift in pipe_cases:
        sim.pipe_cfg[0] = torch.tensor(pcfg, device='cuda', dtype=torch.float32)
        sim.mark_params_dirty()

        st_p = base_st.clone()
        st_p.x[:, :, 1] += y_shift  # ensure BOTH plate clearance (alpha_W) AND strip bows (alpha_b) hit pipe wall

        dp10 = sim.default_diff_params(include_morph=True)
        dp10[:, 0] = 0.30
        dp10[:, 6] = 1.06  # alpha_t
        dp10[:, 7] = 1.12  # alpha_b
        dp10[:, 8] = 1.03  # alpha_L
        dp10[:, 9] = 1.08  # alpha_W

        with torch.no_grad():
            _, vt0, svt0, _, met0 = sim.rollout_diff(st_p, sv_des, yw_des, dp10, substeps_per_step=1, return_metrics=True)
        wall_e = float(met0.wall_energy.item())
        print(f'  [{pname:14s}] active wall_energy = {wall_e:.4f} N^2*s')
        assert wall_e > 1e-2, f'{pname}: expected active pipe-wall contact, got wall_energy={wall_e}'

        def eval_loss(dp_, sv_, yw_, _st=st_p, _vt0=vt0, _svt0=svt0, _m0=met0):
            _, vt, svt, _, met = sim.rollout_diff(
                _st, sv_, yw_, dp_, substeps_per_step=1, return_metrics=True
            )
            return (
                ((vt - _vt0) * w_v).sum()
                + 2.0 * (svt - _svt0).sum()
                + 0.50 * (met.wall_energy - _m0.wall_energy).sum()
                + 10.0 * (met.work - _m0.work).sum()
            )

        _fd_check_morph_and_controls(
            pname, sv_des, yw_des, dp10, eval_loss,
            morph_eps=(5e-4, 5e-4, 5e-4, 5e-4),
        )


def test_soft_bekker_sand_morph_and_control_fd_gradients():
    """Soft Bekker Sand (`arpc_soft_soil`): all 4 morph params + controls + Bekker rut VJP cos >= 0.999."""
    hw = _v9_smooth_hw('soft_soil', strip_node_contact=True)
    sim = DiffRomHyperGpu(batch=1, dt=0.001, device='cuda', hardware=hw, ground_contact=True)
    # Add gentle slope/waves so uneven terrain + Bekker rut + wheel track height/lever arm all couple
    sim.ground_geom[0] = torch.tensor([0.015, -0.020, 0.0012, 6.0, 7.0], device='cuda', dtype=torch.float32)
    sim.mark_params_dirty()

    st = sim.initial_state(settle_steps=320)
    with torch.no_grad():
        sv_w = torch.tensor(
            [[[1.80, 1.35, 1.85, 1.30, 1.75, 1.40, 1.80, 1.35, 1.75, 1.40]]],
            device='cuda',
            dtype=torch.float32,
        )
        yw_w = torch.tensor([[[0.26, -0.22, 0.24, -0.25]]], device='cuda', dtype=torch.float32)
        _, _, _, st = sim.rollout_diff(st, sv_w, yw_w, substeps_per_step=40)
    st = st.detach()
    assert float(st.sink.max().item()) > 1e-4, 'Expected active Bekker soil sinkage rut'

    sv_des = (st.servo + 0.004)[:, None, :].clone()
    yw_des = torch.tensor([[[0.28, -0.24, 0.22, -0.26]]], device='cuda', dtype=torch.float32)
    dp10 = sim.default_diff_params(include_morph=True)
    dp10[:, 0] = 0.35
    dp10[:, 6] = 1.04
    dp10[:, 7] = 1.15
    dp10[:, 8] = 1.03
    dp10[:, 9] = 1.06

    w_v = torch.linspace(0.5, 2.0, 60, device='cuda').view(1, 1, 10, 6)
    w_s = torch.linspace(0.5, 1.5, 20, device='cuda').view(1, 20)
    with torch.no_grad():
        _, vt0, svt0, sf0, met0 = sim.rollout_diff(st, sv_des, yw_des, dp10, substeps_per_step=1, return_metrics=True)

    def eval_loss(dp_, sv_, yw_):
        _, vt, svt, sf, met = sim.rollout_diff(
            st, sv_, yw_, dp_, substeps_per_step=1, return_metrics=True
        )
        return (
            ((vt - vt0) * w_v).sum()
            + 2.0 * (svt - svt0).sum()
            + 50.0 * ((sf.sink - sf0.sink) * w_s).sum()
            + 20.0 * (met.work - met0.work).sum()
        )

    print(f'\n[Test 4: Soft Bekker Sand (max_sink={float(st.sink.max())*1e3:.2f} mm) Morphology + Control FD]')
    _fd_check_morph_and_controls(
        'soft_sand', sv_des, yw_des, dp10, eval_loss,
        morph_eps=(5e-4, 5e-4, 5e-4, 1e-3),
    )


def test_build_morph_initial_state_and_work_cot_wall_readouts_fd():
    """Verify `build_morph_initial_state` geometry + exact multi-substep FD gradients for `work`, `CoT`, & `wall_energy`."""
    hw = _v9_smooth_hw('hard', strip_node_contact=True)
    sim = DiffRomHyperGpu(batch=1, dt=0.001, device='cuda', hardware=hw, ground_contact=True)

    # 1. Exact geometric invariants of build_morph_initial_state
    base_rest = sim.initial_state(settle_steps=0)
    mp_unit = torch.tensor([[1.0, 1.0, 1.0, 1.0]], device='cuda', dtype=torch.float32)
    st_unit = build_morph_initial_state(sim, mp_unit, base_rest)
    assert float((st_unit.x - base_rest.x).abs().max().item()) == 0.0

    mp_scaled = torch.tensor([[1.10, 1.08, 1.14, 1.05]], device='cuda', dtype=torch.float32)
    st_scaled = build_morph_initial_state(sim, mp_scaled, base_rest)
    L_rest = float(sim.rom.L_rest)
    expected_seg_dx = 0.0165 + L_rest * 1.14
    for s in range(5):
        seg_dx = float((st_scaled.x[0, 2 * s, 0] - st_scaled.x[0, 2 * s + 1, 0]).item())
        assert abs(seg_dx - expected_seg_dx) < 1e-6, f'seg {s} dx={seg_dx} != {expected_seg_dx}'
    for j in range(4):
        conn_dx = float((st_scaled.x[0, 2 * j + 1, 0] - st_scaled.x[0, 2 * j + 2, 0]).item())
        assert abs(conn_dx - 0.058) < 1e-6, f'connector {j} dx={conn_dx} != 0.058'

    # Check total effective mass formula
    dp_check = sim.pack_diff_params(morph_params=mp_scaled)
    m_tot = float(compute_effective_total_mass_diff(sim, dp_check).item())
    m_nom = float(sim.plate_masses.sum().item())
    m_expected = m_nom + 10.0 * float(sim.rom.lumped_plate_mass_kg) * (1.10 * 1.14 - 1.0)
    assert abs(m_tot - m_expected) < 1e-5

    # 2. Settled-state end-to-end differentiable graph:
    #    morph_params -> build_morph_initial_state -> 6-substep rollout in curved pipe -> (work, CoT, wall_energy)
    st_set = sim.initial_state(settle_steps=250)
    with torch.no_grad():
        sv_w = torch.full((1, 1, 10), hw.servo_neutral_rad + 0.15, device='cuda', dtype=torch.float32)
        yw_w = torch.tensor([[[0.18, -0.15, 0.16, -0.14]]], device='cuda', dtype=torch.float32)
        _, _, _, st_set = sim.rollout_diff(st_set, sv_w, yw_w, substeps_per_step=25)
    st_set = st_set.detach()
    st_set.x[:, :, 1] += 0.028
    st_set.v[:, :, 0] -= 0.15  # forward crawling velocity along -X so forward_dist_m > cot_dist_eps

    pipe_bend = make_bend90_pipe(x_entry=0.25, x_bend=-0.50, R_bend=0.50, r_in=0.105, k_wall=3200.0)
    sim.pipe_cfg[0] = torch.tensor(pipe_bend, device='cuda', dtype=torch.float32)
    sim.mark_params_dirty()

    T = 2
    sv_des = (st_set.servo + 0.08)[:, None, :].expand(1, T, 10).contiguous()
    yw_des = torch.tensor([0.20, -0.18, 0.18, -0.16], device='cuda', dtype=torch.float32)[None, None].expand(1, T, 4).contiguous()
    mp0 = torch.tensor([[1.05, 1.12, 1.03, 1.07]], device='cuda', dtype=torch.float32)

    print('\n[Test 5: Isolated Readouts (work, CoT, wall_energy) + build_morph_initial_state 6-Substep FD]')
    for metric_name in ('work', 'cot', 'wall_energy'):
        with torch.no_grad():
            st0_m = build_morph_initial_state(sim, mp0, st_set)
            dp0_m = sim.pack_diff_params(morph_params=mp0)
            _, _, _, _, met0 = sim.rollout_diff(st0_m, sv_des, yw_des, dp0_m, substeps_per_step=3, return_metrics=True)
            v0 = getattr(met0, metric_name).clone()
        assert float(v0.item()) > 0.0, f'{metric_name} must be > 0, got {float(v0.item())}'

        def eval_metric(mp_, _m=metric_name, _v0=v0):
            st_m = build_morph_initial_state(sim, mp_, st_set)
            dp_m = sim.pack_diff_params(morph_params=mp_)
            _, _, _, _, met = sim.rollout_diff(
                st_m, sv_des, yw_des, dp_m, substeps_per_step=3, return_metrics=True
            )
            return (getattr(met, _m) - _v0).sum()

        mp_req = mp0.clone().requires_grad_(True)
        eval_metric(mp_req).backward()
        ga = mp_req.grad[0].detach().clone()
        gf = torch.zeros(4, device='cuda', dtype=torch.float32)
        eps = 2e-4
        for i in range(4):
            with torch.no_grad():
                mpp = mp0.clone(); mpp[0, i] += eps
                mpm = mp0.clone(); mpm[0, i] -= eps
                gf[i] = (float(eval_metric(mpp).item()) - float(eval_metric(mpm).item())) / (2.0 * eps)
        cos_v, rel_v = _cosine_and_rel(ga, gf)
        print(
            f'  [readout {metric_name:11s}] val={float(v0.item()):10.5f}, '
            f'cos={cos_v:.6f}, rel={rel_v:.3e} | an={[round(x, 5) for x in ga.tolist()]} vs fd={[round(x, 5) for x in gf.tolist()]}'
        )
        assert cos_v >= 0.999, f'{metric_name} cos={cos_v:.6f} < 0.999'
        assert rel_v < 0.03, f'{metric_name} rel={rel_v:.3e} >= 0.03'


def test_codesign_joint_objective_optimization_step():
    """Verify multi-step joint (speed + CoT + wall_energy) objective produces finite gradients & clean Adam step."""
    hw = _v9_smooth_hw('hard', strip_node_contact=True)
    sim = DiffRomHyperGpu(batch=2, dt=0.001, device='cuda', hardware=hw, ground_contact=True)
    sim.pipe_cfg[0] = torch.tensor(make_bend90_pipe(x_entry=0.25, x_bend=-0.45, R_bend=0.45, r_in=0.106), device='cuda')
    sim.pipe_cfg[1] = torch.tensor(make_scurve_pipe(x_entry=0.25, x_bend=-0.40, R_bend=0.48, r_in=0.106), device='cuda')
    sim.mark_params_dirty()

    base_st = sim.initial_state(settle_steps=0)
    base_st.x[:, :, 1] += 0.025
    base_st.servo.fill_(hw.servo_neutral_rad)
    base_st.v[:, :, 0] = -0.15

    morph = torch.tensor([1.0, 1.15, 1.0, 1.10], device='cuda', dtype=torch.float32, requires_grad=True)
    sv_cmd = torch.full((2, 6, 10), hw.servo_neutral_rad + 0.30, device='cuda', dtype=torch.float32, requires_grad=True)
    yw_cmd = torch.zeros((2, 6, 4), device='cuda', dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([morph, sv_cmd, yw_cmd], lr=0.02)

    losses: list[float] = []
    for _ in range(3):
        opt.zero_grad()
        st_m = build_morph_initial_state(sim, morph, base_st)
        dp_m = sim.pack_diff_params(morph_params=morph)
        xt, _, _, _, met = sim.rollout_diff(st_m, sv_cmd, yw_cmd, dp_m, substeps_per_step=5, return_metrics=True)
        loss = (-20.0 * met.forward_dist_m + 0.5 * met.cot + 0.02 * met.wall_energy).mean()
        loss.backward()
        assert torch.isfinite(morph.grad).all() and float(morph.grad.norm().item()) > 1e-4
        assert torch.isfinite(sv_cmd.grad).all()
        assert torch.isfinite(yw_cmd.grad).all()
        losses.append(float(loss.item()))
        opt.step()
    assert losses[-1] < losses[0], f'Expected joint Co-Design Adam descent, got {losses}'
    print(f'\n  [Co-Design Adam] loss {losses[0]:.4f} -> {losses[-1]:.4f}, morph={morph.detach().tolist()}')


def test_mf_tr_local_rom_directional_vjp_and_crank_work_fd():
    """Verify MF-TR FEM directional VJPs (dK0_u, dK0_std, dcoef_nl, parabolic arc mass, wheel dI_w, crank+yaw work, r_plate_min=0.074)."""
    hw = _v9_smooth_hw('soft_soil', strip_node_contact=True)
    sim = DiffRomHyperGpu(batch=1, dt=0.001, device='cuda', hardware=hw, ground_contact=True)
    sim.ground_geom[0] = torch.tensor([0.015, -0.020, 0.0012, 6.0, 7.0], device='cuda', dtype=torch.float32)
    sim.pipe_cfg[0] = torch.tensor(
        make_bend90_pipe(x_entry=0.25, x_bend=-0.45, R_bend=0.45, r_in=0.105, bend_sgn=1.0, k_wall=3200.0),
        device='cuda', dtype=torch.float32,
    )
    sim.mark_params_dirty()

    # Build real 7-point 16-element FP64 FEM local tangent pack around non-unit center alpha0
    alpha0 = (1.04, 1.08, 1.03, 1.05)
    pack = fit_mf_local_rom_tangents(hw, alpha0=alpha0, delta=(0.04, 0.04, 0.04), device='cuda', use_cache=True)
    assert isinstance(pack, MfRomTangentPack)
    assert pack.dK0_u.shape == (3, 6, 6)
    assert pack.dK0_std.shape == (3, 6, 6)
    assert pack.dcoef_nl.shape == (3, 31)
    assert torch.isfinite(pack.dK0_u).all() and torch.isfinite(pack.dcoef_nl).all()
    assert pack.sm_ratio0 > 1.0 and all(d > 0.0 for d in pack.d_sm_ratio)

    sim.set_mf_local_rom(pack, crank_work_mode=True, r_plate_min=0.074)

    # Warm up into active strip deflection, wheel slip, Bekker sinkage, yaw torque, and pipe contact
    st = sim.initial_state(settle_steps=220)
    with torch.no_grad():
        sv_w = torch.tensor(
            [[[1.82, 1.32, 1.85, 1.28, 1.78, 1.36, 1.84, 1.30, 1.80, 1.34]]],
            device='cuda', dtype=torch.float32,
        )
        yw_w = torch.tensor([[[0.26, -0.22, 0.24, -0.25]]], device='cuda', dtype=torch.float32)
        _, _, _, st = sim.rollout_diff(st, sv_w, yw_w, substeps_per_step=60)
    st = st.detach()
    st.x[:, :, 1] += 0.030

    # Keep delta_sv strictly inside the unclamped servo speed branch (max_inc = 8.2 * 0.001 = 0.0082 rad)
    # so central FD (ctrl_eps=5e-4) never straddles the speed-clamp kink while exercising full crank work VJP!
    sv_des = (st.servo + 0.005)[:, None, :].clone()
    yw_des = torch.tensor([[[0.30, -0.26, 0.24, -0.28]]], device='cuda', dtype=torch.float32)
    dp10 = sim.default_diff_params(include_morph=True)
    dp10[:, 0] = 0.34
    # Evaluate slightly off alpha0 inside the trust region so da != 0 exercises BOTH base + directional tangent terms!
    dp10[:, 6] = 1.06
    dp10[:, 7] = 1.11
    dp10[:, 8] = 1.05
    dp10[:, 9] = 1.08

    # Exact mass check in MF-TR mode matches linear arc-length tangent
    m_mf = float(compute_effective_total_mass_diff(sim, dp10).item())
    sm_exp = pack.sm_ratio0 + (1.06 - 1.04) * pack.d_sm_ratio[0] + (1.11 - 1.08) * pack.d_sm_ratio[1] + (1.05 - 1.03) * pack.d_sm_ratio[2]
    m_exp = float(sim.plate_masses.sum().item()) + 10.0 * float(sim._base_rom.lumped_plate_mass_kg) * (sm_exp - 1.0)
    assert abs(m_mf - m_exp) < 1e-4

    w_v = torch.linspace(0.5, 2.0, 60, device='cuda').view(1, 1, 10, 6)
    with torch.no_grad():
        _, vt0, svt0, _, met0 = sim.rollout_diff(st, sv_des, yw_des, dp10, substeps_per_step=2, return_metrics=True)
    assert float(met0.work.item()) > 1e-4, 'Expected active crank tendon + yaw shaft work'
    assert float(met0.wall_energy.item()) > 1e-2, 'Expected active pipe contact energy'

    def eval_mf_loss(dp_, sv_, yw_):
        _, vt, svt, _, met = sim.rollout_diff(st, sv_, yw_, dp_, substeps_per_step=2, return_metrics=True)
        return (
            ((vt - vt0) * w_v).sum()
            + 2.0 * (svt - svt0).sum()
            + 25.0 * (met.work - met0.work).sum()
            + 0.40 * (met.wall_energy - met0.wall_energy).sum()
        )

    print(f'\n[Test 7: MF-TR FEM Directional VJP + Crank/Yaw Work + Wheel dI_w FD (7-fit {pack.fit_wall_s:.1f}s)]')
    _fd_check_morph_and_controls(
        'mf_tr_full', sv_des, yw_des, dp10, eval_mf_loss,
        morph_eps=(5e-4, 5e-4, 5e-4, 5e-4),
    )

    # Also verify r_plate_min = 0.074 chassis hull floor clamps pipe-wall radius at alpha_W < 1.0
    dp_narrow = dp10.clone()
    dp_narrow[:, 9] = 0.85  # 0.074 + 0.06176*(0.85-1) = 0.0647 < 0.074 -> clamped to 0.074!
    with torch.no_grad():
        _, _, _, _, met_n0 = sim.rollout_diff(st, sv_des, yw_des, dp_narrow, substeps_per_step=1, return_metrics=True)
    dp_nreq = dp_narrow.clone().requires_grad_(True)
    _, _, _, _, met_n = sim.rollout_diff(st, sv_des, yw_des, dp_nreq, substeps_per_step=1, return_metrics=True)
    (met_n.wall_energy - met_n0.wall_energy).sum().backward()
    assert abs(float(dp_nreq.grad[0, 9].item())) < 1e-6, (
        f'Expected zero d(wall_energy)/d(alpha_W) below fixed 74 mm hull floor, got {float(dp_nreq.grad[0, 9].item())}'
    )

    # Verify clear_mf_local_rom cleanly restores legacy mode
    sim.clear_mf_local_rom()
    assert sim._mf_pack is None and sim._crank_work_mode is False
