"""Verification suite for GPU exact SE(3) strain Jacobian, geometric stiffness K_geo,
symmetric 12x12 SPD Hessian projection, and inner Newton-Raphson solver in FlexGraphGpuSolver.
"""
from __future__ import annotations

import math

import pytest
import torch

from flexgraph import (
    BeamEdgeSpec,
    ComposableSDFWorld,
    FlexGraphGpuSolver,
    RigidBodySpec,
    RigidFlexGraph,
    RustGraphSolverBackend,
    is_gpu_nvrtc_available,
    load_flexgraph_ffi,
)
from flexgraph.gpu_nvrtc import _load_common_cuh, _pack_sparse26
from flexgraph.math3d import (
    beam_local_matrices,
    compute_section_properties,
    quat_exp_step,
    quat_rotate,
)
from flexgraph.trainer import build_archetype
from serpworm.physics.rom_nvrtc import NvrtcModule

pytestmark = pytest.mark.skipif(
    not is_gpu_nvrtc_available(),
    reason='CUDA GPU + NVRTC driver runtime required for GPU K_geo & buckling tests',
)


def _bisshopp_drucker_elliptic(force_n: float, ei: float, length: float) -> tuple[float, float, float]:
    """Exact Bisshopp & Drucker (1945) nonlinear Elastica tip (x_tip_m, dz_down_m, phi_tip_rad)."""
    if force_n <= 0.0:
        return length, 0.0, 0.0

    alpha = force_n / ei
    target = math.sqrt(alpha) * length

    def eval_elliptic(phi_l: float) -> tuple[float, float]:
        p2 = 0.5 * (1.0 + math.sin(phi_l))
        u0 = math.asin(max(-1.0, min(1.0, 1.0 / math.sqrt(2.0 * p2))))
        u1 = 0.5 * math.pi
        n = 512
        h = (u1 - u0) / n
        sum_f = 0.0
        sum_e = 0.0
        for i in range(n + 1):
            u = u0 + i * h
            s = math.sin(u)
            rad = math.sqrt(max(1e-15, 1.0 - p2 * s * s))
            w_q = 1.0 if (i == 0 or i == n) else (4.0 if i % 2 == 1 else 2.0)
            sum_f += w_q / rad
            sum_e += w_q * rad
        return sum_f * h / 3.0, sum_e * h / 3.0

    lo = 0.0
    hi = 0.5 * math.pi - 1e-12
    for _ in range(96):
        mid = 0.5 * (lo + hi)
        f_val, _ = eval_elliptic(mid)
        if f_val < target:
            lo = mid
        else:
            hi = mid
    phi_l = 0.5 * (lo + hi)
    _, e_val = eval_elliptic(phi_l)
    x_tip = math.sqrt(2.0 * math.sin(phi_l) / alpha)
    dz_down = max(0.0, length - 2.0 * e_val / math.sqrt(alpha))
    return x_tip, dz_down, phi_l


def _build_rod_graph(
    *,
    length: float = 0.20,
    n_elem: int = 8,
    section_type: str = 'circle',
    radius: float = 0.002,
    width: float = 0.016,
    thickness: float = 0.00022,
    E_pa: float = 2.0e9,
    nu: float = 0.30,
    rho: float = 10.0,
    rayleigh_alpha: float = 10.0,
    rayleigh_beta: float = 0.002,
    tip_mass: float = 0.005,
    tip_inertia: tuple[float, float, float] = (1.0e-6, 1.0e-6, 1.0e-6),
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81),
    name: str = 'cantilever_rod',
) -> RigidFlexGraph:
    dl = length / n_elem
    poses = [(i * dl, 0.0, 0.30, 0.0, 0.0, 0.0, 1.0) for i in range(n_elem + 1)]
    b0 = RigidBodySpec(
        name='base',
        mass_kg=1.0,
        inertia_diag=(1e-2, 1e-2, 1e-2),
        rest_pose_7d=poses[0],
        fixed=True,
        rayleigh_alpha=rayleigh_alpha,
    )
    b1 = RigidBodySpec(
        name='tip',
        mass_kg=tip_mass,
        inertia_diag=tip_inertia,
        rest_pose_7d=poses[-1],
        fixed=False,
        rayleigh_alpha=rayleigh_alpha,
    )
    beam = BeamEdgeSpec(
        name='beam',
        body_a=0,
        body_b=1,
        clamp_a_7d=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        clamp_b_7d=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        n_elem=n_elem,
        node_poses_7d=poses,
        element_lengths_m=[dl] * n_elem,
        section_type=section_type,
        width_m=width,
        thickness_m=thickness,
        radius_m=radius,
        youngs_modulus_pa=E_pa,
        poisson_ratio=nu,
        density_kg_m3=rho,
        rayleigh_alpha=rayleigh_alpha,
        rayleigh_beta=rayleigh_beta,
        thin_shell_compat=False,
        enable_node_contact=False,
    )
    return RigidFlexGraph(
        name=name,
        bodies=[b0, b1],
        beams=[beam],
        gravity=gravity,
    )


def test_device_strain_jacobian_and_kgeo_fd_hessian_and_spd_proj() -> None:
    """Verify GPU beam_strain_jacobian_12x12, beam_geometric_stiffness_12x12, and sym12_project_spd
    against central finite differences of SE(3) elastic energy & restoring force in FP64 (< 1e-7).
    """
    src = (
        "#define FG_USE_FP64 1\n"
        + _load_common_cuh()
        + """
extern "C" __global__ void test_beam_tangents_kernel(
    const real_t* __restrict__ x_pair,
    const real_t* __restrict__ off_pair,
    real_t L,
    const real_t* __restrict__ u_rest,
    const real_t* __restrict__ K26,
    real_t* __restrict__ energy_out,
    real_t* __restrict__ fel_out,
    real_t* __restrict__ J_out,
    real_t* __restrict__ Kmat_out,
    real_t* __restrict__ Kgeo_out,
    real_t* __restrict__ spd_io,
    real_t eps_spd
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    const real_t* p0 = x_pair + 0;
    const real_t* q0 = x_pair + 3;
    const real_t* p1 = x_pair + 7;
    const real_t* q1 = x_pair + 10;
    const real_t* o0 = off_pair + 0;
    const real_t* o1 = off_pair + 3;

    CorotKinematicsD kin;
    beam_corot_kinematics_d(p0, q0, o0, p1, q1, o1, L, kin);

    real_t dp0[3] = {p0[0] - kin.center[0], p0[1] - kin.center[1], p0[2] - kin.center[2]};
    real_t dp1[3] = {p1[0] - kin.center[0], p1[1] - kin.center[1], p1[2] - kin.center[2]};
    real_t u[12];
    for (int i = 0; i < 3; ++i) {
        u[0 + i] = kin.Rm[0 * 3 + i] * dp0[0] + kin.Rm[1 * 3 + i] * dp0[1] + kin.Rm[2 * 3 + i] * dp0[2];
        u[3 + i] = kin.phi0[i];
        u[6 + i] = kin.Rm[0 * 3 + i] * dp1[0] + kin.Rm[1 * 3 + i] * dp1[1] + kin.Rm[2 * 3 + i] * dp1[2];
        u[9 + i] = kin.phi1[i];
    }
    real_t du[12], f_loc[12];
    for (int i = 0; i < 12; ++i) du[i] = u[i] - u_rest[i];
    matvec26(K26, du, f_loc);
    real_t energy = R(0.0);
    for (int i = 0; i < 12; ++i) energy += R(0.5) * du[i] * f_loc[i];
    energy_out[0] = energy;

    beam_strain_jacobian_12x12(p0, q0, o0, p1, q1, o1, L, J_out);
    for (int j = 0; j < 12; ++j) {
        real_t s = R(0.0);
        for (int r = 0; r < 12; ++r) s += J_out[r * 12 + j] * f_loc[r];
        fel_out[j] = -s;
    }

    congruent_J_26_sym(K26, R(1.0), J_out, Kmat_out);
    beam_geometric_stiffness_12x12(p0, q0, o0, p1, q1, o1, L, f_loc, Kgeo_out);
    sym12_project_spd(spd_io, eps_spd);
}
"""
    )
    mod = NvrtcModule(src, 'test_kgeo_unit_fp64', extra_opts=(), use_cache=False)
    mod.func('test_beam_tangents_kernel')

    L = 0.05
    A_v, Iy_v, Iz_v, J_v = compute_section_properties('rect', width_m=0.016, thickness_m=0.002)
    K_e, _ = beam_local_matrices(
        torch.tensor([L], dtype=torch.float64),
        torch.tensor([A_v], dtype=torch.float64),
        torch.tensor([Iy_v], dtype=torch.float64),
        torch.tensor([Iz_v], dtype=torch.float64),
        torch.tensor([J_v], dtype=torch.float64),
        torch.tensor([1.0e7], dtype=torch.float64),
        torch.tensor([0.3], dtype=torch.float64),
        torch.tensor([1000.0], dtype=torch.float64),
    )
    K26_t = torch.tensor(_pack_sparse26(K_e[0]), device='cuda', dtype=torch.float64)

    # Rest state (straight horizontal segment of length L)
    u_rest = torch.zeros(12, device='cuda', dtype=torch.float64)
    u_rest[0] = -0.5 * L
    u_rest[6] = +0.5 * L

    # Deformed 3D configuration with axial stretch, bending, twist, and clamp offsets
    o0_loc = torch.tensor([0.004, -0.003, 0.002], dtype=torch.float64)
    o1_loc = torch.tensor([-0.005, 0.002, -0.003], dtype=torch.float64)
    q0 = quat_exp_step(torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64), torch.tensor([0.2, 0.5, -0.3], dtype=torch.float64), 1.0)
    q1 = quat_exp_step(torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64), torch.tensor([-0.15, -0.4, 0.45], dtype=torch.float64), 1.0)
    xb0 = torch.tensor([0.01, -0.02, 0.03], dtype=torch.float64)
    xb1 = torch.tensor([0.01 + 0.92 * L, -0.02 + 0.015, 0.03 - 0.012], dtype=torch.float64)
    o0_w = quat_rotate(q0, o0_loc)
    o1_w = quat_rotate(q1, o1_loc)
    p0_w = xb0 + o0_w
    p1_w = xb1 + o1_w

    # Build an indefinite symmetric test matrix for sym12_project_spd verification
    gen = torch.Generator().manual_seed(42)
    q_orth, _ = torch.linalg.qr(torch.randn(12, 12, generator=gen, dtype=torch.float64))
    eigs_in = torch.tensor([-500.0, -25.0, -0.5, 0.0, 0.0005, 2.0, 15.0, 40.0, 120.0, 300.0, 700.0, 1200.0], dtype=torch.float64)
    A_indef = q_orth @ torch.diag(eigs_in) @ q_orth.T

    def eval_gpu(p0: torch.Tensor, q0_: torch.Tensor, o0: torch.Tensor, p1: torch.Tensor, q1_: torch.Tensor, o1: torch.Tensor):
        x_pair = torch.cat((p0, q0_, p1, q1_)).cuda()
        off_pair = torch.cat((o0, o1)).cuda()
        energy_out = torch.empty(1, device='cuda', dtype=torch.float64)
        fel_out = torch.empty(12, device='cuda', dtype=torch.float64)
        J_out = torch.empty(144, device='cuda', dtype=torch.float64)
        Kmat_out = torch.empty(144, device='cuda', dtype=torch.float64)
        Kgeo_out = torch.empty(144, device='cuda', dtype=torch.float64)
        spd_io = A_indef.reshape(-1).cuda().clone()
        import ctypes

        args = [
            ctypes.c_void_p(x_pair.data_ptr()),
            ctypes.c_void_p(off_pair.data_ptr()),
            ctypes.c_double(L),
            ctypes.c_void_p(u_rest.data_ptr()),
            ctypes.c_void_p(K26_t.data_ptr()),
            ctypes.c_void_p(energy_out.data_ptr()),
            ctypes.c_void_p(fel_out.data_ptr()),
            ctypes.c_void_p(J_out.data_ptr()),
            ctypes.c_void_p(Kmat_out.data_ptr()),
            ctypes.c_void_p(Kgeo_out.data_ptr()),
            ctypes.c_void_p(spd_io.data_ptr()),
            ctypes.c_double(1e-2),
        ]
        mod.launch('test_beam_tangents_kernel', (1, 1, 1), (1, 1, 1), args)
        torch.cuda.synchronize()
        return (
            float(energy_out.item()),
            fel_out.cpu(),
            J_out.cpu().reshape(12, 12),
            Kmat_out.cpu().reshape(12, 12),
            Kgeo_out.cpu().reshape(12, 12),
            spd_io.cpu().reshape(12, 12),
        )

    E0, fel0, J0, Kmat0, Kgeo0, A_spd = eval_gpu(p0_w, q0, o0_w, p1_w, q1, o1_w)

    # Central finite differences over body twists xi = [dp0_body, dw0, dp1_body, dw1]
    eps = 1e-6
    grad_fd = torch.zeros(12, dtype=torch.float64)
    H_fd = torch.zeros(12, 12, dtype=torch.float64)

    def perturb_state(sign_eps: float, j: int):
        dp0 = torch.zeros(3, dtype=torch.float64)
        dw0 = torch.zeros(3, dtype=torch.float64)
        dp1 = torch.zeros(3, dtype=torch.float64)
        dw1 = torch.zeros(3, dtype=torch.float64)
        if j < 3:
            dp0[j] = sign_eps
        elif j < 6:
            dw0[j - 3] = sign_eps
        elif j < 9:
            dp1[j - 6] = sign_eps
        else:
            dw1[j - 9] = sign_eps
        q0_p = quat_exp_step(q0, dw0, 1.0)
        q1_p = quat_exp_step(q1, dw1, 1.0)
        o0_p = quat_rotate(q0_p, o0_loc)
        o1_p = quat_rotate(q1_p, o1_loc)
        return xb0 + dp0 + o0_p, q0_p, o0_p, xb1 + dp1 + o1_p, q1_p, o1_p

    for j in range(12):
        Ep, fp, *_ = eval_gpu(*perturb_state(+eps, j))
        Em, fm, *_ = eval_gpu(*perturb_state(-eps, j))
        grad_fd[j] = -(Ep - Em) / (2.0 * eps)
        H_fd[:, j] = -(fp - fm) / (2.0 * eps)

    grad_rel = float((fel0 - grad_fd).abs().max().item() / max(float(grad_fd.abs().max().item()), 1.0))
    assert grad_rel < 1e-7, f'f_el vs -dE/dxi mismatch: rel={grad_rel:.3e}'

    Ktan_gpu = Kmat0 + Kgeo0
    H_fd_sym = 0.5 * (H_fd + H_fd.T)
    hess_scale = max(float(H_fd_sym.abs().max().item()), 1.0)
    kmat_only_err = float((Kmat0 - H_fd_sym).abs().max().item() / hess_scale)
    ktan_err = float((Ktan_gpu - H_fd_sym).abs().max().item() / hess_scale)
    assert ktan_err < 1e-7, f'K_mat + K_geo vs sym(-df_el/dxi) mismatch: rel={ktan_err:.3e}'
    assert ktan_err < 1e-3 * kmat_only_err, f'K_geo did not remove tangent error cleanly: {ktan_err:.3e} vs {kmat_only_err:.3e}'
    assert float((Kgeo0 - Kgeo0.T).abs().max().item()) < 1e-12

    eigs_out = torch.linalg.eigvalsh(A_spd)
    expected_eigs = torch.clamp(eigs_in, min=1e-2)
    assert float((eigs_out - expected_eigs).abs().max().item()) < 1e-8


def test_fp64_parity_vs_rust_backend_exact_tangent() -> None:
    """Exact FP64 1-step LinearlyImplicitEuler parity between GPU FlexGraphGpuSolver
    and RustGraphSolverBackend (`solver_preset='default'`), plus GPU `newton_iters=8`
    nonlinear Backward Euler convergence check.
    """
    ffi = load_flexgraph_ffi()
    if not ffi.available:
        pytest.skip(f'Native fg_ffi unavailable: {ffi.reason}')

    graph = _build_rod_graph(
        length=0.16,
        n_elem=6,
        section_type='rect',
        width=0.016,
        thickness=0.0004,
        E_pa=2.0e10,
        rho=100.0,
        rayleigh_alpha=2.0,
        rayleigh_beta=0.002,
        tip_mass=0.02,
        gravity=(0.0, 0.0, -9.81),
        name='parity_cantilever',
    )
    world = ComposableSDFWorld(primitives=[])

    s_gpu = FlexGraphGpuSolver(
        graph,
        world=world,
        batch=1,
        dt=0.001,
        device='cuda',
        dtype=torch.float64,
        world_fixed_inertia=False,
        use_strain_jacobian=True,
        use_geometric_stiffness=True,
        project_corot_hessian_spd=False,
        newton_iters=1,
    )
    s_rs = RustGraphSolverBackend(
        graph,
        world=world,
        batch=1,
        dt=0.001,
        device='cpu',
        dtype=torch.float64,
        backend='rust',
        strict_rust=True,
        solver_preset='default',
        world_fixed_inertia=False,
        use_strain_jacobian=True,
        use_geometric_stiffness=True,
        project_corot_hessian_spd=False,
        newton_max_iters=1,
        newton_tol=1e-10,
    )

    s_gpu.step(steps=25)
    s_rs.step(steps=25)
    torch.cuda.synchronize()

    pos_err = float((s_gpu.x[0, :, :3].cpu() - s_rs.x[0, :, :3]).abs().max().item())
    quat_err = float(
        torch.minimum(
            (s_gpu.x[0, :, 3:].cpu() - s_rs.x[0, :, 3:]).abs(),
            (s_gpu.x[0, :, 3:].cpu() + s_rs.x[0, :, 3:]).abs(),
        )
        .max()
        .item()
    )
    vel_err = float((s_gpu.v[0].cpu() - s_rs.v[0]).abs().max().item())

    s_gpu.close()
    s_rs.close()

    assert pos_err < 1e-8, f'GPU vs Rust position parity failed: {pos_err:.3e}'
    assert quat_err < 1e-8, f'GPU vs Rust quaternion parity failed: {quat_err:.3e}'
    assert vel_err < 1e-7, f'GPU vs Rust velocity parity failed: {vel_err:.3e}'

    # GPU nonlinear damped Newton Backward Euler (newton_iters=8) convergence vs fine-dt reference
    s_n8 = FlexGraphGpuSolver(
        graph,
        world=world,
        batch=1,
        dt=0.001,
        device='cuda',
        dtype=torch.float64,
        world_fixed_inertia=False,
        use_strain_jacobian=True,
        use_geometric_stiffness=True,
        project_corot_hessian_spd=False,
        newton_iters=8,
    )
    s_fine = FlexGraphGpuSolver(
        graph,
        world=world,
        batch=1,
        dt=0.00025,
        device='cuda',
        dtype=torch.float64,
        world_fixed_inertia=False,
        use_strain_jacobian=True,
        use_geometric_stiffness=True,
        project_corot_hessian_spd=False,
        newton_iters=8,
    )
    s_n8.step(steps=25)
    s_fine.step(steps=100)
    torch.cuda.synchronize()

    assert bool(torch.isfinite(s_n8.x).all() and torch.isfinite(s_fine.x).all())
    assert bool(torch.isfinite(s_n8.v).all() and torch.isfinite(s_fine.v).all())
    n8_ref_err = float((s_n8.x[0, :, :3] - s_fine.x[0, :, :3]).abs().max().item())
    assert n8_ref_err < 2e-4, f'GPU newton_iters=8 diverged from fine-dt reference: {n8_ref_err:.3e}'
    s_n8.close()
    s_fine.close()


def test_euler_buckling_bifurcation_gpu() -> None:
    """Verify Euler buckling bifurcation on GPU:
    - 0.7 * P_cr stays straight
    - 1.3 * P_cr shows >50x lateral buckling amplification with K_geo enabled
    - project_corot_hessian_spd=True guarantees zero NaN / zero Cholesky failures.
    """
    L = 0.20
    r = 0.002
    E_pa = 2.0e9
    m_tip = 0.005
    _, Iy_v, _, _ = compute_section_properties('circle', radius_m=r)
    P_cr = (math.pi**2) * E_pa * Iy_v / (4.0 * L * L)

    def run_axial_load(load_frac: float, *, use_kgeo: bool, project_spd: bool, newton_iters: int) -> float:
        p_load = load_frac * P_cr
        gx = -p_load / m_tip
        gz = 2e-4 * abs(gx)  # tiny lateral imperfection
        graph = _build_rod_graph(
            length=L,
            n_elem=8,
            section_type='circle',
            radius=r,
            E_pa=E_pa,
            rho=10.0,
            rayleigh_alpha=10.0,
            rayleigh_beta=0.002,
            tip_mass=m_tip,
            gravity=(gx, 0.0, gz),
            name=f'euler_{load_frac:.2f}',
        )
        solver = FlexGraphGpuSolver(
            graph,
            world=ComposableSDFWorld(primitives=[], gravity_m_s2=(gx, 0.0, gz)),
            batch=1,
            dt=0.002,
            device='cuda',
            dtype=torch.float64,
            world_fixed_inertia=False,
            use_strain_jacobian=True,
            use_geometric_stiffness=use_kgeo,
            project_corot_hessian_spd=project_spd,
            newton_iters=newton_iters,
        )
        solver.step(steps=450)
        torch.cuda.synchronize()
        assert not bool(solver.failed.item())
        assert torch.isfinite(solver.x).all()
        assert torch.isfinite(solver.v).all()
        z_tip_disp = abs(float(solver.x[0, 1, 2].item()) - 0.30)
        solver.close()
        return z_tip_disp

    z_sub = run_axial_load(0.7, use_kgeo=True, project_spd=True, newton_iters=8)
    z_super = run_axial_load(1.3, use_kgeo=True, project_spd=True, newton_iters=8)

    assert z_sub < 1e-3, f'Sub-critical column should stay straight, got z={z_sub:.4e}m'
    assert z_super > 0.05, f'Super-critical column should post-buckle deeply, got z={z_super:.4e}m'
    assert z_super > 50.0 * z_sub, f'Expected >50x buckling amplification, got {z_super / max(z_sub, 1e-12):.1f}x'


def test_bisshopp_drucker_cantilever_gpu() -> None:
    """Verify Bisshopp-Drucker (1945) large-deflection cantilever elastica on GPU:
    both x_tip and vertical deflection dz match exact elliptic integral reference within < 1.5%.
    """
    L = 0.120
    w = 0.016
    t = 0.00022
    E_pa = 200e9
    F_tip = 0.25
    tip_mass = F_tip / 9.81
    _, Iy_v, _, _ = compute_section_properties('rect', width_m=w, thickness_m=t)
    ei = E_pa * Iy_v

    x_exact, dz_exact, _ = _bisshopp_drucker_elliptic(F_tip, ei, L)
    assert dz_exact > 0.03  # genuinely nonlinear large-deflection regime (>25% L)

    graph = _build_rod_graph(
        length=L,
        n_elem=12,
        section_type='rect',
        width=w,
        thickness=t,
        E_pa=E_pa,
        nu=0.30,
        rho=1.0,
        rayleigh_alpha=20.0,
        rayleigh_beta=0.002,
        tip_mass=tip_mass,
        tip_inertia=(1e-7, 1e-7, 1e-7),
        gravity=(0.0, 0.0, -9.81),
        name='bisshopp_drucker_65mn',
    )
    solver = FlexGraphGpuSolver(
        graph,
        world=ComposableSDFWorld(primitives=[]),
        batch=1,
        dt=0.002,
        device='cuda',
        dtype=torch.float64,
        world_fixed_inertia=False,
        use_strain_jacobian=True,
        use_geometric_stiffness=True,
        project_corot_hessian_spd=True,
        newton_iters=8,
    )
    solver.step(steps=600)
    torch.cuda.synchronize()

    assert not bool(solver.failed.item())
    assert torch.isfinite(solver.x).all()
    x_tip_gpu = float(solver.x[0, 1, 0].item())
    dz_gpu = abs(0.30 - float(solver.x[0, 1, 2].item()))

    err_x = abs(x_tip_gpu - x_exact) / x_exact
    err_dz = abs(dz_gpu - dz_exact) / dz_exact
    solver.close()

    assert err_x < 0.015, f'Bisshopp-Drucker x_tip err {err_x*100:.2f}% (gpu={x_tip_gpu:.6f}, exact={x_exact:.6f})'
    assert err_dz < 0.015, f'Bisshopp-Drucker dz err {err_dz*100:.2f}% (gpu={dz_gpu:.6f}, exact={dz_exact:.6f})'


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_batched_b128_kgeo_newton_cuda_graph_smoke(dtype: torch.dtype) -> None:
    """Verify B=128 batched FP32/FP64 smoke + CUDA Graph compatibility with K_geo + SPD + Newton."""
    graph, world = build_archetype('serpworm_N3', elements_per_beam=4)
    solver = FlexGraphGpuSolver(
        graph,
        world=world,
        batch=128,
        dt=0.001,
        device='cuda',
        dtype=dtype,
        use_cuda_graph=True,
        use_strain_jacobian=True,
        use_geometric_stiffness=True,
        project_corot_hessian_spd=True,
        newton_iters=4,
    )
    tgt = torch.full((128, len(graph.actuators)), 0.15, device='cuda', dtype=dtype)
    solver.step(tgt, steps=5)
    solver.step(tgt, steps=5)  # Replay captured CUDA Graph
    solver.step(tgt, steps=2)  # Different step count -> second cached CUDA Graph
    torch.cuda.synchronize()

    assert solver.x.shape[0] == 128
    assert solver.x.dtype == dtype
    assert solver.v.dtype == dtype
    assert not bool(solver.failed.item())
    assert torch.isfinite(solver.x).all()
    assert torch.isfinite(solver.v).all()
    solver.close()
