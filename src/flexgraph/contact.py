"""Unified Implicit Anisotropic Patch Contact (ARPC) & Py-DiSMech C2 Self-Contact Plugin.

Provides two composable FP64 contact operators:
  1. ``eval_anisotropic_patch_contact`` -- unifies three physical contact regimes in one
     branch-minimal tensor kernel returning (force_w, torque_w, K_tan_6x6, normal, next_state)
     and optional backward-Euler damping RHS compensation (f_comp, t_comp):
       * ``ratchet_wheel``     : one-way clutch wheel with spin inertia, rolling drag,
                                 load-independent needle-clutch drag T_0 & backlash
       * ``anisotropic_scale`` : wheelless directional friction (mu_fwd << mu_rev, mu_lat)
                                 for limbless snakes, bristle earthworms, and inchworms
       * ``isotropic_pad``     : isotropic Coulomb stick-slip + circular patch pivot damping
                                 for legged feet, catheter rims, and beam wall nodes
  2. ``eval_c2_self_contact`` -- exact Py-DiSMech (arXiv:2512.09911, Eq. 25-27) piecewise C2
     smooth soft-barrier self-collision energy, analytical force, and PSD diagonal Hessian block.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import torch

from flexgraph.math3d import cross, norm, skew, unit

CONTACT_MODE_RATCHET_WHEEL = 0
CONTACT_MODE_ANISOTROPIC_SCALE = 1
CONTACT_MODE_ISOTROPIC_PAD = 2

CONTACT_MODE_MAP = {
    'ratchet_wheel': CONTACT_MODE_RATCHET_WHEEL,
    'anisotropic_scale': CONTACT_MODE_ANISOTROPIC_SCALE,
    'isotropic_pad': CONTACT_MODE_ISOTROPIC_PAD,
}


def _safe_orthonormal_tangent_basis(
    normal_w: torch.Tensor,
    axle_w: torch.Tensor,
    fwd_hint_w: torch.Tensor,
    is_wheel: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct unit (forward, lateral) tangent vectors orthogonal to ``normal_w`` even when ``axle_w || normal_w``."""
    ex = torch.zeros_like(normal_w)
    ex[..., 0] = 1.0
    ey = torch.zeros_like(normal_w)
    ey[..., 1] = 1.0
    alt = torch.where((normal_w[..., 0].abs() < 0.9)[..., None], ex, ey)
    fwd_fallback = unit(cross(normal_w, alt))

    fwd_proj = fwd_hint_w - (fwd_hint_w * normal_w).sum(-1, keepdim=True) * normal_w
    proj_n = norm(fwd_proj)[..., 0]
    fwd_other = torch.where((proj_n > 1e-8)[..., None], fwd_proj / proj_n.clamp_min(1e-15)[..., None], fwd_fallback)

    fwd_w_raw = cross(normal_w, axle_w)
    w_n = norm(fwd_w_raw)[..., 0]
    fwd_wheel = torch.where((w_n > 1e-8)[..., None], fwd_w_raw / w_n.clamp_min(1e-15)[..., None], fwd_other)

    forward = torch.where(is_wheel[..., None], fwd_wheel, fwd_other)
    lateral = unit(cross(normal_w, forward))
    return forward, lateral


def _assemble_contact_schur(
    arm_w: torch.Tensor,
    forward: torch.Tensor,
    lateral: torch.Tensor,
    normal_w: torch.Tensor,
    v_tan: torch.Tensor,
    vn: torch.Tensor,
    omega_n: torch.Tensor,
    c0: torch.Tensor,
    c1: torch.Tensor,
    cn_tan: torch.Tensor,
    kn_tan: torch.Tensor,
    k_piv: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble SPD 6x6 Contact-Schur stiffness ``K_6x6`` and explicit-damping RHS compensation."""
    f_comp = (
        (c0 * v_tan[..., 0])[..., None] * forward
        + (c1 * v_tan[..., 1])[..., None] * lateral
        + (cn_tan * vn)[..., None] * normal_w
    )
    t_comp = cross(arm_w, f_comp) + (k_piv * omega_n)[..., None] * normal_w

    k_n_eff = dt * kn_tan + cn_tan
    D_f = (
        k_n_eff[..., None, None] * (normal_w[..., :, None] * normal_w[..., None, :])
        + c0[..., None, None] * (forward[..., :, None] * forward[..., None, :])
        + c1[..., None, None] * (lateral[..., :, None] * lateral[..., None, :])
    ) * dt
    S_arm = skew(arm_w)
    K_6x6 = torch.zeros((*vn.shape, 6, 6), device=vn.device, dtype=vn.dtype)
    K_6x6[..., :3, :3] = D_f
    K_6x6[..., :3, 3:] = -D_f @ S_arm
    K_6x6[..., 3:, :3] = S_arm @ D_f
    K_6x6[..., 3:, 3:] = -(S_arm @ D_f @ S_arm) + (dt * k_piv)[..., None, None] * (
        normal_w[..., :, None] * normal_w[..., None, :]
    )
    return f_comp, t_comp, K_6x6


@dataclass
class ContactState:
    """Device-resident per-site implicit contact state for batch B and M sites."""

    rut: torch.Tensor          # (B, M) Bekker plastic sinkage depth (m)
    memory: torch.Tensor       # (B, M, 3) world-frame tangential stick-slip elastic deformation (m)
    spin: torch.Tensor         # (B, M) wheel angular velocity (rad/s) for ratchet_wheel mode
    angle: torch.Tensor        # (B, M) integrated wheel rotation angle (rad)
    ratchet_play: torch.Tensor # (B, M) backlash angle buffer in [0, backlash_rad]

    @classmethod
    def zeros(cls, batch: int, n_sites: int, device: torch.device, dtype: torch.dtype) -> 'ContactState':
        return cls(
            rut=torch.zeros((batch, n_sites), device=device, dtype=dtype),
            memory=torch.zeros((batch, n_sites, 3), device=device, dtype=dtype),
            spin=torch.zeros((batch, n_sites), device=device, dtype=dtype),
            angle=torch.zeros((batch, n_sites), device=device, dtype=dtype),
            ratchet_play=torch.zeros((batch, n_sites), device=device, dtype=dtype),
        )


def hunt_crossley_bekker_normal(
    pen: torch.Tensor,
    vn: torch.Tensor,
    v_horiz: torch.Tensor,
    rut: torch.Tensor,
    dt: float,
    hc_k: torch.Tensor,
    hc_alpha: torch.Tensor,
    soil_exp: torch.Tensor,
    unload_ratio: torch.Tensor,
    rut_relax_m: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-impulse Hunt-Crossley normal force with Bekker elasto-plastic rut hysteresis.

    Returns ``(normal_n, new_rut, kn_tan, cn_tan)`` with guaranteed non-negative ``kn_tan, cn_tan``.
    """
    zeros = torch.zeros_like(pen)
    pen_pos = pen.clamp_min(0.0)
    has_unload = unload_ratio > 1.0
    inv_relax = 1.0 / rut_relax_m.clamp_min(1e-6)
    rut_rel_u = rut * torch.exp(-v_horiz * dt * inv_relax)
    ur_safe = unload_ratio.clamp_min(1.0)
    plastic_frac = 1.0 - 1.0 / ur_safe
    new_rut_u = torch.maximum(rut_rel_u, plastic_frac * pen_pos)
    rut_rel = torch.where(has_unload, rut_rel_u, zeros)
    new_rut = torch.where(has_unload, new_rut_u, zeros)

    in_contact = (pen > rut_rel) & (pen > 0.0)
    pen_safe = torch.where(in_contact, pen, torch.ones_like(pen))
    pen_pm1 = torch.pow(pen_safe, soil_exp - 1.0)
    pen_pm2 = pen_pm1 / pen_safe

    virgin_el = hc_k * pen_safe * pen_pm1
    dpen = (pen_safe - rut_rel).clamp_min(0.0)
    unload_el = unload_ratio * hc_k * dpen * pen_pm1
    is_unload = has_unload & (unload_el < virgin_el)
    f_el = torch.where(in_contact, torch.where(is_unload, unload_el, virgin_el), zeros)
    df_unload = unload_ratio * hc_k * (pen_pm1 + (soil_exp - 1.0) * dpen * pen_pm2)
    df_virgin = soil_exp * hc_k * pen_pm1
    df_el = torch.where(in_contact, torch.where(is_unload, df_unload, df_virgin), zeros)

    damp_raw = 1.0 - hc_alpha * vn
    damp_pos = damp_raw > 0.0
    damp_mult = torch.where(damp_pos, damp_raw, zeros)

    normal = f_el * damp_mult
    active_tan = in_contact & damp_pos
    kn_tan = torch.where(active_tan, df_el * damp_mult, zeros)
    cn_tan = torch.where(active_tan, f_el * hc_alpha, zeros)
    return normal, new_rut, kn_tan, cn_tan


def eval_anisotropic_patch_contact(
    *,
    pen: torch.Tensor,            # (B, M) positive penetration depth (m)
    normal_w: torch.Tensor,       # (B, M, 3) outward unit surface normal
    vel_site: torch.Tensor,       # (B, M, 3) world linear velocity at contact patch
    omega_owner: torch.Tensor,    # (B, M, 3) world angular velocity of owner rigid body
    arm_w: torch.Tensor,          # (B, M, 3) lever arm from owner body CoM to contact patch
    rim_w: torch.Tensor,          # (B, M, 3) wheel rim vector (0 for non-wheel modes)
    axle_w: torch.Tensor,         # (B, M, 3) world axle direction (for ratchet_wheel)
    fwd_hint_w: torch.Tensor,     # (B, M, 3) preferred forward direction (projected onto tangent plane)
    mode_id: torch.Tensor,        # (M,) int64 in {0: ratchet_wheel, 1: anisotropic_scale, 2: isotropic_pad}
    radius_m: torch.Tensor,       # (M,)
    patch_radius_m: torch.Tensor, # (M,)
    mu_fwd: torch.Tensor,         # (B, M)
    mu_rev: torch.Tensor,         # (B, M)
    mu_lat: torch.Tensor,         # (B, M)
    rolling: torch.Tensor,        # (B, M)
    wheel_mass_kg: torch.Tensor,  # (M,)
    backlash_rad: torch.Tensor,   # (B, M)
    static_mu_ratio: torch.Tensor,# (B, M)
    pivot_mu: torch.Tensor,       # (M,)
    hc_k: torch.Tensor,           # (B, M)
    hc_alpha: torch.Tensor,       # (B, M)
    soil_exp: torch.Tensor,       # (B, M)
    unload_ratio: torch.Tensor,   # (B, M)
    rut_relax_m: torch.Tensor,    # (B, M)
    rut_lat_k: torch.Tensor,      # (B, M)
    state: ContactState,
    dt: float,
    use_kelvin_normal: bool = False,
    kelvin_kn: float = 5000.0,
    kelvin_cn: float = 8.0,
    clutch_drag_nm: torch.Tensor | float = 0.0,
    add_implicit_comp: bool = False,
    return_comp: bool = False,
) -> tuple[Any, ...]:
    """Unified implicit anisotropic patch contact returning force, torque, SPD 6x6 K_tan, normal, and next_state.

    Includes Option-1 load-independent needle-clutch drag ``clutch_drag_nm`` (``T_0``),
    airborne clutch spin braking, degenerate ``axle_w || normal_w`` frame guard, and
    backward-Euler explicit-damping RHS compensation ``(f_comp, t_comp)``.
    """
    device, dtype = pen.device, pen.dtype
    zeros = torch.zeros_like(pen)
    is_wheel = (mode_id == CONTACT_MODE_RATCHET_WHEEL)[None, :]
    is_scale = (mode_id == CONTACT_MODE_ANISOTROPIC_SCALE)[None, :]

    # Tangent plane orthonormal basis (fwd, lat) orthogonal to normal_w (guarded if axle_w || normal_w)
    forward, lateral = _safe_orthonormal_tangent_basis(normal_w, axle_w, fwd_hint_w, is_wheel)
    basis = torch.stack((forward, lateral), dim=-2)  # (B, M, 2, 3)

    vn = (vel_site * normal_w).sum(-1)
    v_tan = torch.einsum('bmkc,bmc->bmk', basis, vel_site)  # (B, M, 2)
    mem_loc = torch.einsum('bmkc,bmc->bmk', basis, state.memory)
    v_horiz = torch.hypot(v_tan[..., 0], v_tan[..., 1])

    # 1. Normal channel: Kelvin (parity mode) or Hunt-Crossley + Bekker elasto-plastic rut
    if use_kelvin_normal:
        raw_n = kelvin_kn * pen - kelvin_cn * vn
        active = (pen > 0.0) & (raw_n > 0.0)
        normal = torch.where(active, raw_n, zeros)
        kn_tan = torch.where(active, torch.full_like(pen, kelvin_kn), zeros)
        cn_tan = torch.where(active, torch.full_like(pen, kelvin_cn), zeros)
        new_rut = zeros
    else:
        normal, new_rut, kn_tan, cn_tan = hunt_crossley_bekker_normal(
            pen, vn, v_horiz, state.rut, dt, hc_k, hc_alpha, soil_exp, unload_ratio, rut_relax_m
        )
        active = normal > 0.0

    # 2. Tangential elastic-plastic stick-slip + optional ratchet wheel / needle-clutch spin
    k_t = 2000.0
    c_t = 8.0
    gain = k_t * dt + c_t
    base_f = -k_t * mem_loc - gain * v_tan  # (B, M, 2)
    smr_excess = (static_mu_ratio - 1.0).clamp_min(0.0)
    v_str = 0.03

    # Branch A: Ratchet Wheel (spin inertia + rolling drag + Option-1 needle-clutch T_0 + backlash play)
    rad = radius_m[None, :].clamp_min(1e-6)
    inertia = (0.5 * wheel_mass_kg[None, :] * rad * rad).clamp_min(1e-12)
    viscous = 2.0e-6
    inv_dt_i = inertia / max(dt, 1e-9)
    denom_coup = inv_dt_i + rad * rad * gain + viscous
    denom_sat = inv_dt_i + viscous
    t0_clutch = torch.as_tensor(clutch_drag_nm, device=device, dtype=dtype).clamp_min(0.0)
    if t0_clutch.ndim == 1:
        t0_clutch = t0_clutch[None, :]
    bl_t = backlash_rad.clamp_min(0.0)
    has_bl = bl_t > 0.0
    roll_lim = rolling * normal * rad + t0_clutch
    omega_min = torch.where(has_bl, -state.ratchet_play / max(dt, 1e-9), zeros)

    n_drive = inv_dt_i * state.spin - rad * base_f[..., 0]
    drive_net = torch.sign(n_drive) * (n_drive.abs() - roll_lim).clamp_min(0.0)
    omega_pre = torch.maximum(drive_net / denom_coup, omega_min)
    f0_w = base_f[..., 0] + gain * rad * omega_pre
    f1_w = base_f[..., 1]

    v_slip_w = torch.hypot(v_tan[..., 0] - rad * omega_pre, v_tan[..., 1])
    stribeck_w = 1.0 + smr_excess * torch.exp(-((v_slip_w / v_str) ** 2))
    cap_w_f = mu_fwd * stribeck_w * normal
    cap_w_l = mu_lat * stribeck_w * normal
    has_norm_w = (cap_w_f > 1e-15) & (cap_w_l > 1e-15)
    ell_w = torch.where(
        has_norm_w,
        torch.hypot(f0_w / cap_w_f.clamp_min(1e-15), f1_w / cap_w_l.clamp_min(1e-15)),
        zeros,
    )
    sliding_w = (~has_norm_w) | (ell_w > 1.0)
    scale_w = torch.where(has_norm_w, torch.minimum(torch.ones_like(ell_w), 1.0 / ell_w.clamp_min(1e-15)), zeros)
    f0_w = f0_w * scale_w
    f1_w = f1_w * scale_w
    f_wheel = torch.stack((f0_w, f1_w), dim=-1)

    n_drive_sat = inv_dt_i * state.spin - rad * f0_w
    drive_sat_net = torch.sign(n_drive_sat) * (n_drive_sat.abs() - roll_lim).clamp_min(0.0)
    omega_w = torch.maximum(drive_sat_net / denom_sat, omega_min)
    reaction_w = inv_dt_i * (omega_w - state.spin) + rad * f0_w
    slip_w = torch.stack((v_tan[..., 0] - rad * omega_w, v_tan[..., 1]), dim=-1)
    new_play_w = torch.where(
        has_bl,
        (state.ratchet_play + omega_w * dt).clamp(zeros, bl_t),
        zeros,
    )
    free_rolling = active & (n_drive_sat.abs() > roll_lim) & (omega_w > omega_min)
    g_roll = gain * (denom_sat / denom_coup)
    k_t0_w = torch.where(active, torch.where(free_rolling, g_roll, gain) * scale_w, zeros)
    k_t1_w = torch.where(active, gain * scale_w, zeros)

    # Branch B: Anisotropic Scale / Isotropic Pad (smooth directional friction mu_fwd vs mu_rev!)
    stribeck_s = 1.0 + smr_excess * torch.exp(-((v_horiz / v_str) ** 2))
    w_fwd = 0.5 * (1.0 + torch.tanh(-base_f[..., 0] / (0.05 * normal.clamp_min(1e-6) + 1e-6)))
    mu_long_s = torch.where(is_scale, (mu_rev + (mu_fwd - mu_rev) * w_fwd) * stribeck_s, mu_fwd * stribeck_s)
    cap_s_0 = (mu_long_s * normal).clamp_min(1e-15)
    cap_s_1 = (mu_lat * stribeck_s * normal).clamp_min(1e-15)
    ell_s = torch.hypot(base_f[..., 0] / cap_s_0, base_f[..., 1] / cap_s_1)
    sliding_s = ell_s > 1.0
    scale_s = torch.minimum(torch.ones_like(ell_s), 1.0 / ell_s.clamp_min(1e-15))
    f_pad = base_f * scale_s[..., None]
    slip_s = v_tan
    k_t0_s = torch.where(active, gain * scale_s, zeros)
    k_t1_s = torch.where(active, gain * scale_s, zeros)

    # Select active branch per site
    tang = torch.where(is_wheel[..., None], f_wheel, f_pad)
    sliding = torch.where(is_wheel, sliding_w, sliding_s)
    slip = torch.where(is_wheel[..., None], slip_w, slip_s)
    k_t0 = torch.where(is_wheel, k_t0_w, k_t0_s)
    k_t1 = torch.where(is_wheel, k_t1_w, k_t1_s)

    # Bekker lateral bulldozing rut wall resistance on soft soil (smooth tangent + RHS comp)
    rlk = rut_lat_k.clamp_min(0.0)
    rut_active = torch.where(active & (new_rut > 0.0), new_rut, zeros)
    th_lat = torch.tanh(v_tan[..., 1] / 0.02)
    rut_lat_f = -(rlk * rut_active) * th_lat
    c_rut_lat = torch.where(active & (rut_active > 0.0), (rlk * rut_active / 0.02) * (1.0 - th_lat * th_lat).clamp_min(0.0), zeros)
    tang = tang.clone()
    tang[..., 1] = tang[..., 1] + rut_lat_f
    k_t1 = k_t1 + c_rut_lat

    # Update tangential stick-slip memory
    mem_new_loc = torch.where(sliding[..., None], -(tang + c_t * slip) / k_t, mem_loc + dt * slip)
    mem_new_w = torch.where(active[..., None], torch.einsum('bmk,bmkc->bmc', mem_new_loc, basis), torch.zeros_like(state.memory))

    # Airborne wheel spin/play update (exact Option-1 T_0 needle-clutch braking matching arpc.rs:657-682)
    n_air = inv_dt_i * state.spin
    spin_air_t0 = torch.maximum(
        torch.sign(n_air) * (n_air.abs() - t0_clutch).clamp_min(0.0) / denom_sat,
        omega_min,
    )
    spin_air_legacy = state.spin * torch.clamp(1.0 - dt * viscous / inertia, min=0.0)
    has_t0 = t0_clutch > 0.0
    spin_air = torch.where(has_t0, spin_air_t0, spin_air_legacy)
    play_air_t0 = torch.where(has_bl, (state.ratchet_play + spin_air * dt).clamp(zeros, bl_t), zeros)
    play_air = torch.where(has_t0, play_air_t0, state.ratchet_play)

    next_spin = torch.where(is_wheel, torch.where(active, omega_w, spin_air), zeros)
    next_angle = state.angle + dt * next_spin
    next_play = torch.where(is_wheel, torch.where(active, new_play_w, play_air), zeros)

    # World force & torque (including circular patch vertical pivot resistance)
    force_w = torch.einsum('bmk,bmkc->bmc', tang, basis) + normal[..., None] * normal_w
    force_w = torch.where(active[..., None], force_w, torch.zeros_like(force_w))

    rt = cross(rim_w, force_w)
    offset_only = arm_w - rim_w
    torque_wheel = (
        cross(offset_only, force_w)
        + rt
        - axle_w * (rt * axle_w).sum(-1, keepdim=True)
        + torch.where(active, reaction_w, zeros)[..., None] * axle_w
    )
    torque_pad = cross(arm_w, force_w)
    torque_w = torch.where(is_wheel[..., None], torque_wheel, torque_pad)

    # Circular patch vertical pivot damping tau_n = -(2/3) * mu_piv * r_patch * F_n * tanh(omega_n / 0.15)
    omega_n = (omega_owner * normal_w).sum(-1)
    pr = patch_radius_m[None, :].clamp_min(0.0)
    piv_coeff = (2.0 / 3.0) * pivot_mu[None, :].clamp_min(0.0) * pr * normal
    th_wz = torch.tanh(omega_n / 0.15)
    tau_piv_mag = -piv_coeff * th_wz
    has_piv = active & (pr > 0.0)
    torque_w = torque_w + torch.where(has_piv, tau_piv_mag, zeros)[..., None] * normal_w
    k_piv = torch.where(has_piv, (piv_coeff / 0.15) * (1.0 - th_wz * th_wz).clamp_min(0.0), zeros)

    # Assemble SPD 6x6 Contact-Schur stiffness K_6x6 & exact explicit-damping compensation (f_comp, t_comp)
    f_comp, t_comp, K_6x6 = _assemble_contact_schur(
        arm_w, forward, lateral, normal_w, v_tan, vn, omega_n, k_t0, k_t1, cn_tan, kn_tan, k_piv, dt
    )

    next_state = ContactState(
        rut=new_rut,
        memory=mem_new_w,
        spin=next_spin,
        angle=next_angle,
        ratchet_play=next_play,
    )
    if return_comp:
        return force_w, torque_w, f_comp, t_comp, K_6x6, normal, next_state
    if add_implicit_comp:
        return force_w + f_comp, torque_w + t_comp, K_6x6, normal, next_state
    return force_w, torque_w, K_6x6, normal, next_state


# ---------------------------------------------------------------------------
# Py-DiSMech C2 Smooth Soft-Barrier Self-Contact (arXiv:2512.09911, Eq. 25-27)
# ---------------------------------------------------------------------------
def eval_c2_self_contact(
    pos: torch.Tensor,         # (B, N, 3) beam interior node world positions
    beam_ids: torch.Tensor,    # (N,) int64 owning beam index per node (skip same-beam adjacent pairs)
    radius_m: float | torch.Tensor = 0.002,
    delta_m: float = 0.002,
    stiffness_k: float = 2000.0,
    dt: float = 0.001,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Py-DiSMech piecewise C2 smooth self-collision repulsion + PSD diagonal Hessian blocks.

    Supports both scalar uniform ``radius_m`` and per-node tensor ``radius_m`` shape ``(N,)``.
    """
    B, N, _ = pos.shape
    device, dtype = pos.device, pos.dtype
    forces = torch.zeros((B, N, 3), device=device, dtype=dtype)
    diag_K = torch.zeros((B, N, 3, 3), device=device, dtype=dtype)
    energy = torch.zeros((B,), device=device, dtype=dtype)
    if N < 2:
        return forces, diag_K, energy

    if isinstance(radius_m, torch.Tensor):
        r_vec = radius_m.to(device=device, dtype=dtype).reshape(N)
        two_h = (r_vec[:, None] + r_vec[None, :])[None, :, :]  # (1, N, N)
    else:
        two_h = torch.full((1, N, N), 2.0 * float(radius_m), device=device, dtype=dtype)
    cutoff = two_h + float(delta_m)
    inner = (two_h - float(delta_m)).clamp_min(1e-6)
    k1 = 15.0 / max(float(delta_m), 1e-6)

    # Pairwise vector diff[b, i, j] = p_i - p_j; only keep cross-beam pairs (i < j)
    diff = pos[:, :, None, :] - pos[:, None, :, :]  # (B, N, N, 3)
    dist = torch.linalg.vector_norm(diff, dim=-1)   # (B, N, N)
    cross_beam = (beam_ids[:, None] != beam_ids[None, :])[None, :, :]
    triu_mask = torch.triu(torch.ones((N, N), device=device, dtype=torch.bool), diagonal=1)[None, :, :]
    active = cross_beam & triu_mask & (dist < cutoff)
    if not active.any():
        return forces, diag_K, energy

    d_safe = dist.clamp_min(1e-9)
    n_ij = diff / d_safe[..., None]  # unit vector from j -> i

    # Piecewise C2 energy E(d), dE/dd (<= 0), and d2E/dd2 (>= 0)
    gap = two_h - d_safe
    is_hard = d_safe <= inner
    # Softplus region: s = log(1 + exp(k1 * gap)) / k1, sig = sigmoid(k1 * gap)
    z = (k1 * gap).clamp(-40.0, 40.0)
    softp = torch.nn.functional.softplus(z) / k1
    sig = torch.sigmoid(z)

    e_hard = 0.5 * stiffness_k * gap * gap
    de_hard = -stiffness_k * gap
    d2e_hard = torch.full_like(gap, stiffness_k)

    e_soft = 0.5 * stiffness_k * softp * softp
    de_soft = -stiffness_k * softp * sig
    # d2E/dd2 = k * (sig^2 + k1 * softp * sig * (1 - sig)) >= 0 strictly!
    d2e_soft = stiffness_k * (sig * sig + k1 * softp * sig * (1.0 - sig))

    e_pair = torch.where(active, torch.where(is_hard, e_hard, e_soft), torch.zeros_like(gap))
    f_mag = torch.where(active, -torch.where(is_hard, de_hard, de_soft), torch.zeros_like(gap))  # >= 0 repulsive
    k_rad = torch.where(active, torch.where(is_hard, d2e_hard, d2e_soft), torch.zeros_like(gap))

    energy = e_pair.sum(dim=(1, 2))
    f_pair = f_mag[..., None] * n_ij  # repulsive force on i from j
    forces = f_pair.sum(dim=2) - f_pair.sum(dim=1)

    # PSD radial Hessian contribution dt^2 * k_rad * (n_ij n_ij^T) accumulated onto both i and j diagonals
    h_pair = (dt * dt * k_rad)[..., None, None] * (n_ij[..., :, None] * n_ij[..., None, :])
    diag_K = h_pair.sum(dim=2) + h_pair.sum(dim=1)
    return forces, diag_K, energy
