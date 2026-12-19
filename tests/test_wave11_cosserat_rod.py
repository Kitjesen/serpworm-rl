"""Wave 11 Verification Tests for GPU Cosserat Elastic Rod Solver."""
from __future__ import annotations

import math

import pytest
import torch

from flexgraph.continuum.cosserat_rod_gpu import CosseratRodGpuSolver, make_straight_rod
from flexgraph.gpu_nvrtc import is_gpu_nvrtc_available
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF

pytestmark = pytest.mark.skipif(
    not is_gpu_nvrtc_available(),
    reason='CUDA GPU + NVRTC runtime required',
)


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return torch.stack(
        (
            aw * bx + bw * ax + ay * bz - az * by,
            aw * by + bw * ay + az * bx - ax * bz,
            aw * bz + bw * az + ax * by - ay * bx,
            aw * bw - (ax * bx + ay * by + az * bz),
        ),
        dim=-1,
    )


def _quat_conj(q: torch.Tensor) -> torch.Tensor:
    return torch.cat((-q[..., :3], q[..., 3:4]), dim=-1)


def _quat_rot(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qv = q[..., :3]
    qw = q[..., 3:4]
    t = 2.0 * torch.linalg.cross(qv, v, dim=-1)
    return v + qw * t + torch.linalg.cross(qv, t, dim=-1)


def test_make_straight_rod_director_alignment() -> None:
    axes = [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.0, 0.0, -1.0),
        (1.0, 2.0, -1.0),
    ]
    for ax in axes:
        pos, quats, rlen = make_straight_rod(11, 0.5, axis=ax, origin=(0.1, -0.2, 0.3), twist_rad=0.4)
        assert pos.shape == (11, 3)
        assert quats.shape == (10, 4)
        assert rlen.shape == (10,)
        assert torch.allclose(torch.linalg.vector_norm(quats, dim=-1), torch.ones(10), atol=1e-6)

        e3 = torch.tensor([0.0, 0.0, 1.0], dtype=pos.dtype).expand(10, 3)
        d3 = _quat_rot(quats, e3)
        ax_t = torch.tensor(ax, dtype=pos.dtype)
        ax_unit = (ax_t / torch.linalg.vector_norm(ax_t)).expand(10, 3)
        assert torch.allclose(d3, ax_unit, atol=1e-5)
        assert torch.allclose(rlen, torch.full((10,), 0.05), atol=1e-6)


def test_euler_bernoulli_cantilever_tip_deflection() -> None:
    """Clamped cantilever tip deflection matches w = F L^3 / (3 E I) within < 3% (batch=2, N=21)."""
    B = 2
    N = 21
    L = 0.5
    radius = 0.02
    E = 5.0e7
    nu = 0.35
    rho = 1000.0

    pos, quats, rlen = make_straight_rod(N, L, axis=(1.0, 0.0, 0.0))
    world = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0))
    solver = CosseratRodGpuSolver(
        pos, quats, rlen, world=world,
        batch=B, dt=0.004, substeps=12, xpbd_iters=24, xpbd_omega=1.0,
        radius=radius, density=rho, youngs_modulus=E, poisson_ratio=nu,
        rayleigh_alpha=55.0, angular_damping=55.0,
        gravity=(0.0, 0.0, 0.0), dtype=torch.float32,
    )

    node_mask = torch.zeros((N,), dtype=torch.bool)
    node_mask[0] = True
    elem_mask = torch.zeros((N - 1,), dtype=torch.bool)
    elem_mask[0] = True
    solver.set_pins(node_mask, elem_mask=elem_mask)

    I = 0.25 * math.pi * (radius ** 4)
    k_tip = 3.0 * E * I / (L ** 3)
    w_target_0 = 0.008   # 1.6% of L (linear regime)
    w_target_1 = -0.010  # 2.0% of L along Y
    F0 = w_target_0 * k_tip
    F1 = w_target_1 * k_tip

    ext_f = torch.zeros((B, N, 3), device=solver.device, dtype=solver.dtype)
    ext_f[0, -1, 2] = F0
    ext_f[1, -1, 1] = F1

    for _ in range(120):
        solver.step(ext_forces=ext_f)

    assert solver.check_finite()
    tip = solver.x[:, -1, :]
    w_sim_0 = float(tip[0, 2].item())
    w_sim_1 = float(tip[1, 1].item())

    err_0 = abs(w_sim_0 - w_target_0) / abs(w_target_0)
    err_1 = abs(w_sim_1 - w_target_1) / abs(w_target_1)
    assert err_0 < 0.03, f'Env 0 cantilever error {err_0:.4%} >= 3% (sim={w_sim_0:.6f}, exact={w_target_0:.6f})'
    assert err_1 < 0.03, f'Env 1 cantilever error {err_1:.4%} >= 3% (sim={w_sim_1:.6f}, exact={w_target_1:.6f})'


def test_exact_torsional_twist_angle() -> None:
    """Clamped rod under tip torque matches theta = T L / (G J) within < 2%."""
    B = 2
    N = 21
    L = 0.5
    radius = 0.02
    E = 5.0e7
    nu = 0.35
    rho = 1000.0

    pos, quats, rlen = make_straight_rod(N, L, axis=(1.0, 0.0, 0.0))
    world = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0))
    solver = CosseratRodGpuSolver(
        pos, quats, rlen, world=world,
        batch=B, dt=0.0025, substeps=8, xpbd_iters=16, xpbd_omega=1.0,
        radius=radius, density=rho, youngs_modulus=E, poisson_ratio=nu,
        rayleigh_alpha=40.0, angular_damping=350.0,
        gravity=(0.0, 0.0, 0.0), dtype=torch.float32,
    )

    node_mask = torch.zeros((N,), dtype=torch.bool)
    node_mask[0] = True
    elem_mask = torch.zeros((N - 1,), dtype=torch.bool)
    elem_mask[0] = True
    solver.set_pins(node_mask, elem_mask=elem_mask)

    G = E / (2.0 * (1.0 + nu))
    J_t = 0.5 * math.pi * (radius ** 4)
    theta_exact = torch.tensor([0.60, -0.45], device=solver.device, dtype=torch.float64)
    T_vals = theta_exact * (G * J_t / L)

    ext_tau = torch.zeros((B, N - 1, 3), device=solver.device, dtype=solver.dtype)
    ext_tau[0, -1, 0] = float(T_vals[0].item())
    ext_tau[1, -1, 0] = float(T_vals[1].item())

    for _ in range(70):
        solver.step(ext_torques=ext_tau)

    assert solver.check_finite()
    u0 = solver.u[:, 0, :].to(torch.float64)
    u_tip = solver.u[:, -1, :].to(torch.float64)
    q_rel = _quat_mul(_quat_conj(u0), u_tip)
    q_rel = torch.where(q_rel[:, 3:4] < 0.0, -q_rel, q_rel)
    theta_sim = 2.0 * torch.atan2(q_rel[:, 2], q_rel[:, 3])

    rel_err = torch.abs(theta_sim - theta_exact) / torch.abs(theta_exact)
    for b in range(B):
        assert float(rel_err[b].item()) < 0.02, (
            f'Env {b} torsion error {float(rel_err[b].item()):.4%} >= 2% '
            f'(sim={float(theta_sim[b].item()):.5f}, exact={float(theta_exact[b].item()):.5f})'
        )


def test_twist_induced_helical_buckling() -> None:
    """High tip twist + subcritical compression + small radial kick triggers 3D helical buckling."""
    B = 2
    N = 25
    L = 0.4
    radius = 0.01
    E = 4.0e7
    nu = 0.35
    rho = 1000.0

    pos, quats, rlen = make_straight_rod(N, L, axis=(1.0, 0.0, 0.0))
    world = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0))
    solver = CosseratRodGpuSolver(
        pos, quats, rlen, world=world,
        batch=B, dt=0.0025, substeps=8, xpbd_iters=16, xpbd_omega=1.0,
        radius=radius, density=rho, youngs_modulus=E, poisson_ratio=nu,
        rayleigh_alpha=0.4, angular_damping=0.8,
        gravity=(0.0, 0.0, 0.0), dtype=torch.float32,
    )

    node_mask = torch.zeros((N,), dtype=torch.bool)
    node_mask[0] = True
    elem_mask = torch.zeros((N - 1,), dtype=torch.bool)
    elem_mask[0] = True
    solver.set_pins(node_mask, elem_mask=elem_mask)

    I = 0.25 * math.pi * (radius ** 4)
    P_euler = (math.pi ** 2) * E * I / (4.0 * L * L)
    # 65% of Euler critical load is stable untwisted, but destabilizes helically under high twist
    F_ax = -0.65 * P_euler
    T_low = 0.0
    T_high = 4.0 * math.pi * E * I / L

    ext_f = torch.zeros((B, N, 3), device=solver.device, dtype=solver.dtype)
    ext_f[:, -1, 0] = F_ax
    ext_tau = torch.zeros((B, N - 1, 3), device=solver.device, dtype=solver.dtype)

    # Small temporary radial perturbation in +Y only
    F_pert = 0.02 * P_euler
    for step_idx in range(200):
        _, _, d3 = solver.element_directors()
        d3_tip = d3[:, -1, :]
        ext_tau[0, -1, :] = T_low * d3_tip[0]
        ext_tau[1, -1, :] = T_high * d3_tip[1]
        ext_f[:, -1, 1] = F_pert if step_idx < 15 else 0.0
        solver.step(ext_forces=ext_f, ext_torques=ext_tau)

    assert solver.check_finite()
    lat_0 = torch.linalg.vector_norm(solver.x[0, :, 1:3], dim=-1).max().item()
    lat_1 = torch.linalg.vector_norm(solver.x[1, :, 1:3], dim=-1).max().item()
    z_out_1 = solver.x[1, :, 2].abs().max().item()

    assert lat_0 < 0.025 * L, f'Untwisted rod buckled unexpectedly: lat_0={lat_0:.5f}'
    assert lat_1 > 0.10 * L, f'High-twist rod failed to buckle laterally: lat_1={lat_1:.5f}'
    assert z_out_1 > 0.05 * L, f'High-twist rod did not buckle out-of-plane into 3D helix: z_out_1={z_out_1:.5f}'


def test_sdf_ground_drop_and_coulomb_friction() -> None:
    """Rod dropped onto SDF ground settles near radius with Coulomb friction decelerating slip."""
    B = 2
    N = 17
    L = 0.4
    radius = 0.01
    pos, quats, rlen = make_straight_rod(N, L, axis=(1.0, 0.0, 0.0), origin=(0.0, 0.0, 0.08))

    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)], gravity_m_s2=(0.0, 0.0, -9.81))
    solver = CosseratRodGpuSolver(
        pos, quats, rlen, world=world,
        batch=B, dt=0.004, substeps=8, xpbd_iters=14,
        radius=radius, density=1100.0, youngs_modulus=2.0e6, poisson_ratio=0.35,
        rayleigh_alpha=3.0, angular_damping=3.0, sdf_mu=0.7,
        dtype=torch.float32,
    )

    # Env 0: horizontal drop with initial X velocity; Env 1: tilted drop
    solver.v[0, :, 0] = 0.6
    tilt = torch.linspace(0.0, 0.06, N, device=solver.device, dtype=solver.dtype)
    solver.x[1, :, 2] += tilt

    for _ in range(180):
        solver.step()

    assert solver.check_finite()
    z_mean = solver.x[:, :, 2].mean(dim=-1)
    z_min = solver.x[:, :, 2].min(dim=-1).values
    assert torch.allclose(z_mean, torch.full((B,), radius, device=solver.device, dtype=solver.dtype), atol=0.003)
    assert (z_min >= radius - 0.002).all().item()

    vx_final = float(solver.v[0, :, 0].abs().mean().item())
    assert vx_final < 0.08, f'Coulomb friction failed to slow rod: vx_final={vx_final:.4f}'


def test_reset_envs_and_fp64() -> None:
    """Verify selective reset_envs and FP64 NVRTC execution."""
    pos, quats, rlen = make_straight_rod(11, 0.3, dtype=torch.float64)
    world = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=0.0)], gravity_m_s2=(0.0, 0.0, -9.81))
    solver = CosseratRodGpuSolver(
        pos, quats, rlen, world=world,
        batch=2, dt=0.002, substeps=4, xpbd_iters=8,
        radius=0.008, youngs_modulus=5.0e6, dtype=torch.float64,
    )
    for _ in range(20):
        solver.step()
    assert solver.check_finite()

    x1_before = solver.x[1].clone()
    solver.reset_envs([True, False])
    assert torch.allclose(solver.x[0], solver.rest_pos)
    assert torch.allclose(solver.x[1], x1_before)
