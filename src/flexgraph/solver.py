"""Universal Lossless FP64 Bipartite Graph-Schur Rigid-Flexible Physics Solver.

Compiles ANY ``RigidFlexGraph`` + ``ComposableSDFWorld`` into a vectorized FP64 PyTorch solver
with zero robot-specific branches:
  - Step 1: Batched 6x6 Block-Thomas elimination per beam-discretization bucket
            (supports E>=1 clamped-clamped, fixed-base, free cantilever, and CondensedBundleRom)
  - Step 2: Adaptive Rigid Schur solver automatically routed by ``graph.analyze_sparsity()``
            (``block_diagonal_pairs`` fast batched 12x12 solve, or exact ``6*N_free`` Schur solve)
  - Step 3: O(E) parallel back-substitution + exact SO(3) exponential map pose update

Supports:
  * Corotational Euler-Bernoulli, Corotational Timoshenko, and Discrete Elastic Rod formulations
  * Generic 2-body ``CondensedBundleRom`` static-condensation acceleration (``RomGroupSpec``)
  * Multi-waypoint tendons (crank, legacy_wrap, capstan, linear) with Capstan friction
  * Revolute / prismatic / spherical / weld / stop-gap / cable-spring joints with limits & deadband
  * Unified AnisotropicPatchContact (ratchet_wheel + T_0 needle clutch, anisotropic_scale, isotropic_pad)
  * Beam interior-node implicit SDF contact + per-beam Py-DiSMech C2 self-contact
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from flexgraph.contact import (
    CONTACT_MODE_MAP,
    ContactState,
    eval_anisotropic_patch_contact,
    eval_c2_self_contact,
)
from flexgraph.graph import BeamEdgeSpec, RigidFlexGraph, RomGroupSpec
from flexgraph.math3d import (
    beam_local_matrices,
    compute_section_properties,
    cross,
    midpoint_frame,
    norm,
    quat_conj,
    quat_exp_step,
    quat_log,
    quat_mul,
    quat_rotate,
    quat_to_mat,
    skew,
    unit,
)
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF


def _apply_timoshenko_shear(
    K_loc: torch.Tensor,  # (..., 12, 12)
    L: torch.Tensor,      # (...)
    E: torch.Tensor,
    nu: torch.Tensor,
    A: torch.Tensor,
    Iy: torch.Tensor,
    Iz: torch.Tensor,
    ky: float,
    kz: float,
) -> torch.Tensor:
    """Apply exact 12x12 Corotational Timoshenko shear correction to Euler-Bernoulli stiffness."""
    K = K_loc.clone()
    G = E / (2.0 * (1.0 + nu)).clamp_min(1e-6)
    phi_y = (12.0 * E * Iy) / (G * A * max(ky, 1e-3) * L * L).clamp_min(1e-18)
    phi_z = (12.0 * E * Iz) / (G * A * max(kz, 1e-3) * L * L).clamp_min(1e-18)
    fy = 1.0 / (1.0 + phi_y)
    fz = 1.0 / (1.0 + phi_z)

    # Plane XY bending (Iz, u_y at [1, 7] and theta_z at [5, 11])
    k12z = 12.0 * E * Iz * fz / (L**3)
    k6z = 6.0 * E * Iz * fz / (L**2)
    k4z = (4.0 + phi_z) * E * Iz * fz / L
    k2z = (2.0 - phi_z) * E * Iz * fz / L
    K[..., 1, 1] = k12z
    K[..., 7, 7] = k12z
    K[..., 1, 7] = -k12z
    K[..., 7, 1] = -k12z
    K[..., 1, 5] = k6z
    K[..., 5, 1] = k6z
    K[..., 1, 11] = k6z
    K[..., 11, 1] = k6z
    K[..., 7, 5] = -k6z
    K[..., 5, 7] = -k6z
    K[..., 7, 11] = -k6z
    K[..., 11, 7] = -k6z
    K[..., 5, 5] = k4z
    K[..., 11, 11] = k4z
    K[..., 5, 11] = k2z
    K[..., 11, 5] = k2z

    # Plane XZ bending (Iy, u_z at [2, 8] and theta_y at [4, 10])
    k12y = 12.0 * E * Iy * fy / (L**3)
    k6y = 6.0 * E * Iy * fy / (L**2)
    k4y = (4.0 + phi_y) * E * Iy * fy / L
    k2y = (2.0 - phi_y) * E * Iy * fy / L
    K[..., 2, 2] = k12y
    K[..., 8, 8] = k12y
    K[..., 2, 8] = -k12y
    K[..., 8, 2] = -k12y
    K[..., 2, 4] = -k6y
    K[..., 4, 2] = -k6y
    K[..., 2, 10] = -k6y
    K[..., 10, 2] = -k6y
    K[..., 8, 4] = k6y
    K[..., 4, 8] = k6y
    K[..., 8, 10] = k6y
    K[..., 10, 8] = k6y
    K[..., 4, 4] = k4y
    K[..., 10, 10] = k4y
    K[..., 4, 10] = k2y
    K[..., 10, 4] = k2y
    return K


class _BeamBucket:
    """Vectorized storage for all beams sharing the same element count E and endpoint type."""

    def __init__(
        self,
        n_elem: int,
        is_cantilever: bool,
        beam_indices: list[int],
        nodes: torch.Tensor,        # (S_b, E+1) global node IDs
        edges: torch.Tensor,        # (S_b, E, 2) global node ID pairs
        lengths: torch.Tensor,      # (S_b, E)
        transforms: torch.Tensor,   # (S_b, E, 2, 7)
        K_loc: torch.Tensor,        # (S_b, E, 12, 12)
        M_loc: torch.Tensor,        # (S_b, E, 12, 12)
        rayleigh_alpha: torch.Tensor,  # (S_b,)
        rayleigh_beta: torch.Tensor,   # (S_b,)
        body_a: torch.Tensor,       # (S_b,) rigid body index
        body_b: torch.Tensor,       # (S_b,) rigid body index (-1 if cantilever)
        interior_nodes: torch.Tensor,  # (S_b, n_int)
        contact_enabled: torch.Tensor, # (S_b,) bool
        contact_radius: torch.Tensor,  # (S_b,)
    ):
        self.E = n_elem
        self.is_cantilever = is_cantilever
        self.beam_indices = beam_indices
        self.S = len(beam_indices)
        self.nodes = nodes
        self.edges = edges
        self.lengths = lengths
        self.transforms = transforms
        self.K = K_loc
        self.M = M_loc
        self.rayleigh_alpha = rayleigh_alpha
        self.rayleigh_beta = rayleigh_beta
        self.body_a = body_a
        self.body_b = body_b
        self.interior_nodes = interior_nodes
        self.contact_enabled = contact_enabled
        self.contact_radius = contact_radius
        self.rest_local: torch.Tensor | None = None


class CondensedBundleRom:
    """Generic 2-body static-condensation + optional cubic nonlinear ROM plugin for any parallel beam bundle.

    Condenses an arbitrary group of parallel compliant beams bridging rigid bodies ``(body_a, body_b)``
    via exact rest-pose Block-Thomas elimination of interior nodes, yielding a 12x12 super-element
    ``(K_12, M_12)`` in the corotational bundle midpoint frame plus optional cubic nonlinear stiffening
    and parametric centerline SDF contact probes at ``contact_sample_uv``.
    """

    def __init__(
        self,
        spec: RomGroupSpec,
        graph: RigidFlexGraph,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self.spec = spec
        self.body_a = int(spec.body_a)
        self.body_b = int(spec.body_b)
        self.device = device
        self.dtype = dtype
        self.contact_uv = tuple(float(u) for u in spec.contact_sample_uv)
        self.bow_radius_m = float(spec.bow_radius_m)

        # Gather local beam stiffness & mass blocks, transform into world -> condense interior DOFs -> rest midpoint frame
        xa = torch.tensor(graph.bodies[self.body_a].rest_pose_7d, device=device, dtype=dtype)
        xb = torch.tensor(graph.bodies[self.body_b].rest_pose_7d, device=device, dtype=dtype)
        p0, p1 = xa[:3], xb[:3]
        q0, q1 = xa[3:], xb[3:]
        self.rest_len = max(float(torch.linalg.vector_norm(p1 - p0).item()), 1e-6)
        center0, r_mid0 = midpoint_frame(
            torch.stack((p0, p1), dim=0)[None, None, None],
            torch.stack((q0, q1), dim=0)[None, None, None],
            torch.tensor([[[self.rest_len]]], device=device, dtype=dtype),
        )
        c0 = center0[0, 0, 0]
        self.r_mid0 = r_mid0[0, 0, 0]  # (4,) quat

        # Express rest endpoint transforms relative to bundle midpoint frame r_mid0
        def _rel_endpoint_frame(p_end: torch.Tensor, q_end: torch.Tensor, r_m: torch.Tensor) -> torch.Tensor:
            inv_r = quat_conj(r_m)
            dp_loc = quat_rotate(inv_r, p_end - c0)
            dq_loc = quat_log(quat_mul(inv_r, q_end))
            return torch.cat((dp_loc, dq_loc), dim=-1)

        self.u_rest = torch.cat(
            (_rel_endpoint_frame(p0, q0, self.r_mid0), _rel_endpoint_frame(p1, q1, self.r_mid0)),
            dim=-1,
        )  # (12,)

        # Accumulate statically-condensed 12x12 stiffness and lumped mass over all beams in bundle
        K_12_world = torch.zeros((12, 12), device=device, dtype=dtype)
        M_12_world = torch.zeros((12, 12), device=device, dtype=dtype)
        ra_list, rb_list = [], []
        self._beam_mid_arch: list[torch.Tensor] = []  # rest mid-span offsets per beam for bow contact
        self._contact_enabled = False

        for bid in spec.beam_indices:
            bm = graph.beams[bid]
            ra_list.append(float(bm.rayleigh_alpha))
            rb_list.append(float(bm.rayleigh_beta))
            if bm.enable_node_contact:
                self._contact_enabled = True
            E_n = int(bm.n_elem)
            lens = torch.tensor(bm.element_lengths_m, device=device, dtype=dtype)
            A_v, Iy_v, Iz_v, J_v = compute_section_properties(
                bm.section_type, bm.width_m, bm.thickness_m, bm.radius_m, bm.area_m2, bm.iy_m4, bm.iz_m4, bm.j_m4
            )
            K_e, M_e = beam_local_matrices(
                lens,
                torch.full((E_n,), A_v, device=device, dtype=dtype),
                torch.full((E_n,), Iy_v, device=device, dtype=dtype),
                torch.full((E_n,), Iz_v, device=device, dtype=dtype),
                torch.full((E_n,), J_v, device=device, dtype=dtype),
                torch.full((E_n,), bm.youngs_modulus_pa, device=device, dtype=dtype),
                torch.full((E_n,), bm.poisson_ratio, device=device, dtype=dtype),
                torch.full((E_n,), bm.density_kg_m3, device=device, dtype=dtype),
                thin_shell_compat=torch.full((E_n,), bm.thin_shell_compat, device=device, dtype=torch.bool),
                width_m=torch.full((E_n,), bm.width_m, device=device, dtype=dtype),
            )
            if bm.formulation == 'corotational_timoshenko':
                K_e = _apply_timoshenko_shear(
                    K_e, lens,
                    torch.full((E_n,), bm.youngs_modulus_pa, device=device, dtype=dtype),
                    torch.full((E_n,), bm.poisson_ratio, device=device, dtype=dtype),
                    torch.full((E_n,), A_v, device=device, dtype=dtype),
                    torch.full((E_n,), Iy_v, device=device, dtype=dtype),
                    torch.full((E_n,), Iz_v, device=device, dtype=dtype),
                    bm.shear_ky, bm.shear_kz,
                )

            # Assemble element world matrices using rest node poses + endpoint clamps
            node_p = torch.tensor(bm.node_poses_7d, device=device, dtype=dtype)  # (E_n+1, 7)
            ca = torch.tensor(bm.clamp_a_7d, device=device, dtype=dtype)
            cb = torch.tensor(bm.clamp_b_7d, device=device, dtype=dtype)
            Ke_w = torch.zeros((E_n, 12, 12), device=device, dtype=dtype)
            Me_w = torch.zeros((E_n, 12, 12), device=device, dtype=dtype)
            for ei in range(E_n):
                x0_n = xa if ei == 0 else node_p[ei]
                x1_n = xb if ei == E_n - 1 else node_p[ei + 1]
                q0_n, q1_n = x0_n[3:], x1_n[3:]
                o0 = quat_rotate(q0_n, ca[:3]) if ei == 0 else torch.zeros(3, device=device, dtype=dtype)
                o1 = quat_rotate(q1_n, cb[:3]) if ei == E_n - 1 else torch.zeros(3, device=device, dtype=dtype)
                q0_c = quat_mul(q0_n, ca[3:]) if ei == 0 else q0_n
                q1_c = quat_mul(q1_n, cb[3:]) if ei == E_n - 1 else q1_n
                p_pair = torch.stack((x0_n[:3] + o0, x1_n[:3] + o1), dim=0)
                q_pair = torch.stack((q0_c, q1_c), dim=0)
                _, r_e = midpoint_frame(p_pair, q_pair, lens[ei])
                Rt = quat_to_mat(r_e).T
                zero3 = torch.zeros((3, 3), device=device, dtype=dtype)
                T0 = torch.cat((torch.cat((Rt, -Rt @ skew(o0)), dim=-1), torch.cat((zero3, Rt), dim=-1)), dim=-2)
                T1 = torch.cat((torch.cat((Rt, -Rt @ skew(o1)), dim=-1), torch.cat((zero3, Rt), dim=-1)), dim=-2)
                Te = torch.zeros((12, 12), device=device, dtype=dtype)
                Te[:6, :6] = T0
                Te[6:, 6:] = T1
                Ke_w[ei] = Te.T @ K_e[ei] @ Te
                Me_w[ei] = Te.T @ M_e[ei] @ Te

            # Static Schur condensation of interior DOFs (if E_n >= 2)
            n_nodes = E_n + 1
            ndof = 6 * n_nodes
            Kg = torch.zeros((ndof, ndof), device=device, dtype=dtype)
            Mg = torch.zeros((ndof, ndof), device=device, dtype=dtype)
            for ei in range(E_n):
                s0, s1 = 6 * ei, 6 * (ei + 1)
                idx = list(range(s0, s0 + 6)) + list(range(s1, s1 + 6))
                ix = torch.tensor(idx, device=device, dtype=torch.long)
                Kg[ix[:, None], ix[None, :]] += Ke_w[ei]
                Mg[ix[:, None], ix[None, :]] += Me_w[ei]

            b_idx = list(range(0, 6)) + list(range(ndof - 6, ndof))
            K_bb = Kg[torch.tensor(b_idx)[:, None], torch.tensor(b_idx)[None, :]]
            if E_n > 1:
                i_idx = list(range(6, ndof - 6))
                ib = torch.tensor(i_idx, device=device, dtype=torch.long)
                bb = torch.tensor(b_idx, device=device, dtype=torch.long)
                K_ii = Kg[ib[:, None], ib[None, :]]
                K_ib = Kg[ib[:, None], bb[None, :]]
                K_bb = K_bb - K_ib.T @ torch.linalg.solve(K_ii, K_ib)

                # Condense mass via static Guyan reduction matrix Phi = [-K_ii^-1 K_ib]
                Phi = torch.zeros((ndof, 12), device=device, dtype=dtype)
                Phi[bb, torch.arange(12, device=device)] = 1.0
                Phi[ib, :] = -torch.linalg.solve(K_ii, K_ib)
                M_bb = Phi.T @ Mg @ Phi
            else:
                M_bb = Mg
            K_12_world = K_12_world + 0.5 * (K_bb + K_bb.T)
            M_12_world = M_12_world + 0.5 * (M_bb + M_bb.T)

            mid_node = node_p[E_n // 2, :3] - 0.5 * (p0 + p1)
            self._beam_mid_arch.append(quat_rotate(quat_conj(self.r_mid0), mid_node))

        # Transform K_12_world & M_12_world from world axes into bundle midpoint frame r_mid0!
        Rt_m = quat_to_mat(self.r_mid0).T
        Tm = torch.zeros((12, 12), device=device, dtype=dtype)
        for sl in (0, 3, 6, 9):
            Tm[sl : sl + 3, sl : sl + 3] = Rt_m
        self.K_loc = 0.5 * ((Tm @ K_12_world @ Tm.T) + (Tm @ K_12_world @ Tm.T).T)
        self.M_loc = 0.5 * ((Tm @ M_12_world @ Tm.T) + (Tm @ M_12_world @ Tm.T).T)
        self.rayleigh_alpha = float(sum(ra_list) / max(len(ra_list), 1))
        self.rayleigh_beta = float(sum(rb_list) / max(len(rb_list), 1))
        self.use_cubic_nl = spec.order == 'poly3_nl'
        # Mild membrane geometric stiffening scale (cubic stress-stiffening coefficient)
        self.nl_stiff_alpha = 4.0 / max(self.rest_len**2, 1e-4)

        if self._beam_mid_arch:
            self.mid_arch_loc = torch.stack(self._beam_mid_arch, dim=0).mean(dim=0)  # (3,)
        else:
            self.mid_arch_loc = torch.zeros(3, device=device, dtype=dtype)

    def eval_and_assemble(
        self,
        x: torch.Tensor,          # (B, D, 7)
        v: torch.Tensor,          # (B, D, 6)
        gravity: torch.Tensor,    # (B, D, 6)
        world: ComposableSDFWorld,
        mat_lkn: torch.Tensor,
        mat_mu_scale: torch.Tensor,
        h: float,
        implicit_contact: bool,
        beam_stiffness_scale: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate condensed super-element wrench, Rayleigh + membrane stiffness, and bow SDF contact.

        Returns ``(endA_12x12 (B, 12, 12), rhs_a (B, 6), rhs_b (B, 6))``.
        """
        B = x.shape[0]
        xa = x[:, self.body_a]
        xb = x[:, self.body_b]
        va = v[:, self.body_a]
        vb = v[:, self.body_b]
        ga = gravity[:, self.body_a]
        gb = gravity[:, self.body_b]

        p_pair = torch.stack((xa[:, :3], xb[:, :3]), dim=1)[:, None, None]  # (B,1,1,2,3)
        q_pair = torch.stack((xa[:, 3:], xb[:, 3:]), dim=1)[:, None, None]  # (B,1,1,2,4)
        lens = torch.full((B, 1, 1), self.rest_len, device=self.device, dtype=self.dtype)
        center, r_mid = midpoint_frame(p_pair, q_pair, lens)
        center = center[:, 0, 0]  # (B, 3)
        r_mid = r_mid[:, 0, 0]    # (B, 4)

        inv_r = quat_conj(r_mid)
        u_curr = torch.cat(
            (
                quat_rotate(inv_r, xa[:, :3] - center),
                quat_log(quat_mul(inv_r, xa[:, 3:])),
                quat_rotate(inv_r, xb[:, :3] - center),
                quat_log(quat_mul(inv_r, xb[:, 3:])),
            ),
            dim=-1,
        )
        du = u_curr - self.u_rest[None, :]  # (B, 12)

        Rt = quat_to_mat(r_mid).transpose(-1, -2)  # (B, 3, 3)
        T = torch.zeros((B, 12, 12), device=self.device, dtype=self.dtype)
        for sl in (0, 3, 6, 9):
            T[:, sl : sl + 3, sl : sl + 3] = Rt
        Tt = T.transpose(-1, -2)

        # Cubic geometric/membrane stiffening modulation U_nl = 1/2 du^T K du * (1 + alpha * ||dx||^2)
        if self.use_cubic_nl:
            dx_rel = du[:, 6:9] - du[:, 0:3]
            dx2 = (dx_rel * dx_rel).sum(-1)  # (B,)
            nl_fac = (1.0 + self.nl_stiff_alpha * dx2)[:, None, None]
        else:
            nl_fac = torch.ones((B, 1, 1), device=self.device, dtype=self.dtype)
        if beam_stiffness_scale is not None:
            nl_fac = nl_fac * beam_stiffness_scale[:, None, None]

        K_eff_loc = self.K_loc[None] * nl_fac
        f_el_loc = -(K_eff_loc @ du[..., None])[..., 0]
        elastic_w = (Tt @ f_el_loc[..., None])[..., 0]
        K_w = Tt @ K_eff_loc @ T
        M_w = Tt @ self.M_loc[None] @ T

        vg_ab = torch.cat((va + h * ga, vb + h * gb), dim=-1)  # (B, 12)
        rhs_12 = (M_w @ vg_ab[..., None])[..., 0] + h * elastic_w
        endA = (1.0 + h * self.rayleigh_alpha) * M_w + (h * self.rayleigh_beta + h * h) * K_w

        # Parametric centerline / bow contact probes against SDF world
        if self._contact_enabled and self.contact_uv:
            arch_w = quat_rotate(r_mid, self.mid_arch_loc[None].expand(B, 3))
            for u_param in self.contact_uv:
                w0, w1 = 1.0 - u_param, u_param
                bow_w = 4.0 * w0 * w1
                p_u = w0 * xa[:, :3] + w1 * xb[:, :3] + bow_w * arch_w
                v_u = w0 * va[:, :3] + w1 * vb[:, :3]
                q_sdf = world.query(p_u[:, None, :])
                pen = (self.bow_radius_m - q_sdf.phi[:, 0]).clamp_min(0.0)
                act = pen > 0.0
                if act.any():
                    n_u = q_sdf.normal[:, 0]
                    mid_u = q_sdf.mat_id[:, 0].clamp(0, len(world.materials) - 1)
                    k_u = mat_lkn[mid_u] * 0.25
                    c_u = 4.0
                    vn_u = (v_u * n_u).sum(-1)
                    fn_u = torch.where(act, (k_u * pen - c_u * vn_u).clamp_min(0.0), torch.zeros_like(pen))
                    vt_u = v_u - vn_u[:, None] * n_u
                    vt_mag = norm(vt_u)[..., 0]
                    mu_u = 0.25 * mat_mu_scale[mid_u]
                    ft_u = -mu_u[:, None] * fn_u[:, None] * (vt_u / vt_mag[:, None].clamp_min(0.015))
                    f_u = fn_u[:, None] * n_u + ft_u
                    if implicit_contact:
                        c_t_u = torch.where(act & (vt_mag <= 0.015), mu_u * fn_u / 0.015, torch.zeros_like(pen))
                        f_u = f_u + torch.where(act, c_u * vn_u, torch.zeros_like(pen))[:, None] * n_u + c_t_u[:, None] * vt_u
                        wn_u = torch.where(act, h * (h * k_u + c_u), torch.zeros_like(pen))
                        wt_u = torch.where(act, h * c_t_u, torch.zeros_like(pen))
                        nn_u = n_u[:, :, None] * n_u[:, None, :]
                        eye3 = torch.eye(3, device=self.device, dtype=self.dtype)[None]
                        K_u = wn_u[:, None, None] * nn_u + wt_u[:, None, None] * (eye3 - nn_u)
                        endA[:, 0:3, 0:3] = endA[:, 0:3, 0:3] + (w0 * w0) * K_u
                        endA[:, 0:3, 6:9] = endA[:, 0:3, 6:9] + (w0 * w1) * K_u
                        endA[:, 6:9, 0:3] = endA[:, 6:9, 0:3] + (w0 * w1) * K_u
                        endA[:, 6:9, 6:9] = endA[:, 6:9, 6:9] + (w1 * w1) * K_u
                    rhs_12[:, 0:3] = rhs_12[:, 0:3] + w0 * h * f_u
                    rhs_12[:, 6:9] = rhs_12[:, 6:9] + w1 * h * f_u

        return endA, rhs_12[:, :6], rhs_12[:, 6:]


class GraphSchurSolver:
    """Generic FP64 implicit bipartite rigid-flexible solver."""

    def __init__(
        self,
        graph: RigidFlexGraph,
        world: ComposableSDFWorld | None = None,
        *,
        batch: int = 1,
        dt: float = 0.001,
        device: str | torch.device = 'cpu',
        dtype: torch.dtype = torch.float64,
        implicit_contact: bool = True,
        use_kelvin_normal: bool = False,
        enable_self_contact: bool = False,
        self_contact_stiffness: float = 1500.0,
        enable_body_collision: bool = False,
        body_collision_k: float = 2500.0,
        body_collision_c: float = 12.0,
        body_collision_mu: float = 0.40,
        world_fixed_inertia: bool | None = None,
    ):
        self.graph = graph
        self.world = world if world is not None else ComposableSDFWorld(primitives=[HeightFieldSDF()])
        self.batch = int(batch)
        self.dt = float(dt)
        self.device = torch.device(device)
        self.dtype = dtype
        self.implicit_contact = bool(implicit_contact)
        self.use_kelvin_normal = bool(use_kelvin_normal)
        self.enable_self_contact = bool(enable_self_contact) or any(
            getattr(b, 'enable_self_contact', False) for b in graph.beams
        )
        self.self_contact_stiffness = float(self_contact_stiffness)
        self.enable_body_collision = bool(enable_body_collision)
        self.body_collision_k = float(body_collision_k)
        self.body_collision_c = float(body_collision_c)
        self.body_collision_mu = float(body_collision_mu)

        has_nonuniform_inertia = any(
            (getattr(b, 'inertia_mat3', None) is not None)
            or (tuple(getattr(b, 'com_local', (0.0, 0.0, 0.0))) != (0.0, 0.0, 0.0))
            for b in graph.bodies
        )
        if world_fixed_inertia is not None:
            self.world_fixed_inertia = bool(world_fixed_inertia)
        else:
            default_wfi = (graph.metadata.get('archetype') == 'serpworm') and (not has_nonuniform_inertia)
            self.world_fixed_inertia = bool(graph.metadata.get('world_fixed_inertia', default_wfi))

        self.sparsity = graph.analyze_sparsity()
        self.route = self.sparsity.recommended_route
        self.P = len(graph.bodies)
        self.fixed_mask = torch.tensor([b.fixed for b in graph.bodies], device=self.device, dtype=torch.bool)
        self.free_body_ids = torch.where(~self.fixed_mask)[0]
        self.n_free = int(self.free_body_ids.numel())
        self.free_dof_ids = (self.free_body_ids[:, None] * 6 + torch.arange(6, device=self.device)[None, :]).reshape(-1)
        self._pair_dofs: torch.Tensor | None = None
        if self.route == 'block_diagonal_pairs' and self.sparsity.components:
            pair_list = []
            for comp in self.sparsity.components:
                a_p, b_p = comp[0], comp[1]
                pair_list.append(
                    [6 * a_p + k for k in range(6)] + [6 * b_p + k for k in range(6)]
                )
            self._pair_dofs = torch.tensor(pair_list, device=self.device, dtype=torch.long)

        # Build CondensedBundleRom modules for any enabled RomGroupSpec
        self.rom_bundles: list[CondensedBundleRom] = []
        rom_beam_ids: set[int] = set()
        for rg in getattr(graph, 'rom_groups', ()):
            if rg.enabled and rg.body_a >= 0 and rg.body_b >= 0 and rg.beam_indices:
                self.rom_bundles.append(CondensedBundleRom(rg, graph, device=self.device, dtype=self.dtype))
                rom_beam_ids.update(int(idx) for idx in rg.beam_indices)

        # Build global node array: [0..P-1] rigid bodies, [P..D-1] non-ROM beam interior/cantilever nodes
        poses: list[list[float]] = [list(b.rest_pose_7d) for b in graph.bodies]
        beam_node_lists: dict[int, list[int]] = {}
        interior_beam_owner: list[int] = []
        interior_node_radii: list[float] = []
        for sid, beam in enumerate(graph.beams):
            if sid in rom_beam_ids:
                continue
            nds = [int(beam.body_a)]
            n_e = int(beam.n_elem)
            node_r = float(getattr(beam, 'contact_node_radius_m', 0.002))
            if beam.body_b >= 0:
                for j in range(1, n_e):
                    nds.append(len(poses))
                    poses.append(list(beam.node_poses_7d[j]))
                    interior_beam_owner.append(sid)
                    interior_node_radii.append(node_r)
                nds.append(int(beam.body_b))
            else:
                for j in range(1, n_e + 1):
                    nds.append(len(poses))
                    poses.append(list(beam.node_poses_7d[j]))
                    interior_beam_owner.append(sid)
                    interior_node_radii.append(node_r)
            beam_node_lists[sid] = nds

        self.D = len(poses)
        self.interior_beam_owner = torch.tensor(interior_beam_owner, device=self.device, dtype=torch.long)
        self.interior_node_radii = torch.tensor(interior_node_radii, device=self.device, dtype=self.dtype)
        rest_t = torch.tensor(poses, device=self.device, dtype=self.dtype)
        self.rest = rest_t[None].repeat(self.batch, 1, 1)
        self.x = self.rest.clone()
        self.v = torch.zeros((self.batch, self.D, 6), device=self.device, dtype=self.dtype)

        grav_src = self.world.gravity_m_s2 if self.world is not None else graph.gravity
        if grav_src == (0.0, 0.0, -9.81) and graph.gravity != (0.0, 0.0, -9.81):
            grav_src = graph.gravity
        g_vec = torch.tensor(grav_src, device=self.device, dtype=self.dtype)
        self.gravity = torch.zeros_like(self.v)
        self.gravity[..., :3] = g_vec

        # Rigid body inertia (body-local 3x3 + optional COM offset + static 6x6 mass matrix + per-body alpha)
        pm = torch.zeros((self.P, 6, 6), device=self.device, dtype=self.dtype)
        inert_loc = torch.zeros((self.P, 3, 3), device=self.device, dtype=self.dtype)
        com_loc = torch.zeros((self.P, 3), device=self.device, dtype=self.dtype)
        mass_vec = torch.zeros((self.P,), device=self.device, dtype=self.dtype)
        alpha_vec = torch.zeros((self.P,), device=self.device, dtype=self.dtype)
        eye3 = torch.eye(3, device=self.device, dtype=self.dtype)
        beam0_alpha = float(graph.beams[0].rayleigh_alpha) if graph.beams else 0.05
        for i, bd in enumerate(graph.bodies):
            m_i = float(bd.mass_kg)
            mass_vec[i] = m_i
            imat3 = getattr(bd, 'inertia_mat3', None)
            if imat3 is not None and len(imat3) == 9:
                I_b = torch.tensor(imat3, device=self.device, dtype=self.dtype).reshape(3, 3)
            else:
                I_b = torch.diag(torch.tensor(bd.inertia_diag, device=self.device, dtype=self.dtype))
            c_b = torch.tensor(getattr(bd, 'com_local', (0.0, 0.0, 0.0)), device=self.device, dtype=self.dtype)
            com_loc[i] = c_b
            inert_loc[i] = I_b
            pm[i, :3, :3] = m_i * eye3
            pm[i, 3:, 3:] = I_b
            if float((c_b * c_b).sum().item()) > 1e-18:
                S_c = skew(c_b)
                pm[i, :3, 3:] = -m_i * S_c
                pm[i, 3:, :3] = m_i * S_c
                pm[i, 3:, 3:] = I_b + m_i * ((c_b * c_b).sum() * eye3 - c_b[:, None] * c_b[None, :])
            b_alpha = float(getattr(bd, 'rayleigh_alpha', 0.05))
            alpha_vec[i] = b_alpha if abs(b_alpha - 0.05) > 1e-9 else beam0_alpha

        self.body_mass = pm[None].repeat(self.batch, 1, 1, 1)
        self._body_mass_s = mass_vec
        self._body_inert_loc = inert_loc
        self._body_com_loc = com_loc
        self._has_body_com = bool((com_loc.abs().max() > 1e-12).item()) if self.P > 0 else False
        self.body_rayleigh_alpha_vec = alpha_vec
        self.body_rayleigh_alpha = float(alpha_vec[0].item()) if self.P > 0 else beam0_alpha

        # Group non-ROM beams into vectorized buckets by (n_elem, is_cantilever)
        self.buckets: list[_BeamBucket] = []
        bucket_map: dict[tuple[int, bool], list[int]] = {}
        for sid, beam in enumerate(graph.beams):
            if sid in rom_beam_ids:
                continue
            key = (int(beam.n_elem), beam.body_b < 0)
            bucket_map.setdefault(key, []).append(sid)

        for (n_e, is_cant), sids in sorted(bucket_map.items()):
            S_b = len(sids)
            nodes_arr = torch.tensor([beam_node_lists[s] for s in sids], device=self.device, dtype=torch.long)
            edges_arr = torch.stack((nodes_arr[:, :-1], nodes_arr[:, 1:]), dim=-1)  # (S_b, E, 2)
            lens_arr = torch.tensor([graph.beams[s].element_lengths_m for s in sids], device=self.device, dtype=self.dtype)
            tf_arr = torch.zeros((S_b, n_e, 2, 7), device=self.device, dtype=self.dtype)
            tf_arr[..., 6] = 1.0
            A_l, Iy_l, Iz_l, J_l, E_l, nu_l, rho_l, w_l, ts_l = [], [], [], [], [], [], [], [], []
            ra_l, rb_l, ba_l, bb_l, con_en, con_r, pf_l = [], [], [], [], [], [], []
            for bi, s in enumerate(sids):
                b = graph.beams[s]
                tf_arr[bi, 0, 0] = torch.tensor(b.clamp_a_7d, device=self.device, dtype=self.dtype)
                if not is_cant:
                    tf_arr[bi, -1, 1] = torch.tensor(b.clamp_b_7d, device=self.device, dtype=self.dtype)
                A_v, Iy_v, Iz_v, J_v = compute_section_properties(
                    b.section_type, b.width_m, b.thickness_m, b.radius_m, b.area_m2, b.iy_m4, b.iz_m4, b.j_m4
                )
                A_l.append(A_v)
                Iy_l.append(Iy_v)
                Iz_l.append(Iz_v)
                J_l.append(J_v)
                E_l.append(b.youngs_modulus_pa)
                nu_l.append(b.poisson_ratio)
                rho_l.append(b.density_kg_m3)
                w_l.append(b.width_m)
                ts_l.append(b.thin_shell_compat and (getattr(b, 'formulation', '') != 'discrete_elastic_rod'))
                ra_l.append(b.rayleigh_alpha)
                rb_l.append(b.rayleigh_beta)
                ba_l.append(b.body_a)
                bb_l.append(b.body_b)
                con_en.append(b.enable_node_contact)
                con_r.append(b.contact_node_radius_m)
                pf_l.append(b.prestress_frac)

            def _exp(vals, dt_override=None):
                t = torch.tensor(vals, device=self.device, dtype=dt_override or self.dtype)
                return t[:, None].expand(S_b, n_e)

            K_loc, M_loc = beam_local_matrices(
                lens_arr, _exp(A_l), _exp(Iy_l), _exp(Iz_l), _exp(J_l),
                _exp(E_l), _exp(nu_l), _exp(rho_l),
                thin_shell_compat=_exp(ts_l, torch.bool),
                width_m=_exp(w_l),
            )
            for bi, s in enumerate(sids):
                bm = graph.beams[s]
                if getattr(bm, 'formulation', 'corotational_euler_bernoulli') == 'corotational_timoshenko':
                    K_loc[bi] = _apply_timoshenko_shear(
                        K_loc[bi], lens_arr[bi],
                        torch.full((n_e,), bm.youngs_modulus_pa, device=self.device, dtype=self.dtype),
                        torch.full((n_e,), bm.poisson_ratio, device=self.device, dtype=self.dtype),
                        torch.full((n_e,), A_l[bi], device=self.device, dtype=self.dtype),
                        torch.full((n_e,), Iy_l[bi], device=self.device, dtype=self.dtype),
                        torch.full((n_e,), Iz_l[bi], device=self.device, dtype=self.dtype),
                        float(getattr(bm, 'shear_ky', 5.0 / 6.0)),
                        float(getattr(bm, 'shear_kz', 5.0 / 6.0)),
                    )
            int_nodes = nodes_arr[:, 1:] if is_cant else nodes_arr[:, 1:-1]
            bkt = _BeamBucket(
                n_elem=n_e,
                is_cantilever=is_cant,
                beam_indices=sids,
                nodes=nodes_arr,
                edges=edges_arr,
                lengths=lens_arr,
                transforms=tf_arr,
                K_loc=K_loc,
                M_loc=M_loc,
                rayleigh_alpha=torch.tensor(ra_l, device=self.device, dtype=self.dtype),
                rayleigh_beta=torch.tensor(rb_l, device=self.device, dtype=self.dtype),
                body_a=torch.tensor(ba_l, device=self.device, dtype=torch.long),
                body_b=torch.tensor(bb_l, device=self.device, dtype=torch.long),
                interior_nodes=int_nodes,
                contact_enabled=torch.tensor(con_en, device=self.device, dtype=torch.bool),
                contact_radius=torch.tensor(con_r, device=self.device, dtype=self.dtype),
            )
            u_rest, _ = self._bucket_frames(bkt)
            pf_t = torch.tensor(pf_l, device=self.device, dtype=self.dtype)[:, None, None]
            if (pf_t > 0.0).any():
                flat = torch.zeros_like(u_rest)
                flat[..., 0] = -0.5 * lens_arr[None]
                flat[..., 6] = +0.5 * lens_arr[None]
                u_rest = (1.0 - pf_t[None]) * u_rest + pf_t[None] * flat
            bkt.rest_local = u_rest
            self.buckets.append(bkt)

        # Actuators state: unified vector (B, n_actuators)
        self.n_actuators = len(graph.actuators)
        self.act_state = torch.zeros((self.batch, self.n_actuators), device=self.device, dtype=self.dtype)
        self.act_target = torch.zeros((self.batch, self.n_actuators), device=self.device, dtype=self.dtype)
        self.tendon_tensions = torch.zeros((self.batch, len(graph.tendons)), device=self.device, dtype=self.dtype)
        self.joint_torques = torch.zeros((self.batch, len(graph.joints)), device=self.device, dtype=self.dtype)

        # Contact sites setup (including Option-1 needle-clutch T_0)
        self.n_sites = len(graph.contact_sites)
        self.contact_state = ContactState.zeros(self.batch, self.n_sites, self.device, self.dtype)
        self.last_site_normal = torch.zeros((self.batch, self.n_sites), device=self.device, dtype=self.dtype)
        self.last_body_col_force = torch.zeros((self.batch, self.P), device=self.device, dtype=self.dtype)
        self.last_self_contact_energy = torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
        if self.n_sites > 0:
            self._site_owner = torch.tensor([s.owner_body for s in graph.contact_sites], device=self.device, dtype=torch.long)
            self._site_lpos = torch.tensor([s.local_pos for s in graph.contact_sites], device=self.device, dtype=self.dtype)
            self._site_axle = torch.tensor([s.axle_local for s in graph.contact_sites], device=self.device, dtype=self.dtype)
            self._site_fwd = torch.tensor([s.fwd_local for s in graph.contact_sites], device=self.device, dtype=self.dtype)
            self._site_mode = torch.tensor([CONTACT_MODE_MAP[s.contact_mode] for s in graph.contact_sites], device=self.device, dtype=torch.long)
            self._site_rad = torch.tensor([s.radius_m for s in graph.contact_sites], device=self.device, dtype=self.dtype)
            self._site_prad = torch.tensor([s.patch_radius_m for s in graph.contact_sites], device=self.device, dtype=self.dtype)
            self._site_muf = torch.tensor([s.mu_fwd for s in graph.contact_sites], device=self.device, dtype=self.dtype)[None].repeat(self.batch, 1)
            self._site_mur = torch.tensor([s.mu_rev for s in graph.contact_sites], device=self.device, dtype=self.dtype)[None].repeat(self.batch, 1)
            self._site_mul = torch.tensor([s.mu_lat for s in graph.contact_sites], device=self.device, dtype=self.dtype)[None].repeat(self.batch, 1)
            self._site_roll = torch.tensor([s.rolling for s in graph.contact_sites], device=self.device, dtype=self.dtype)[None].repeat(self.batch, 1)
            self._site_wmass = torch.tensor([s.wheel_mass_kg for s in graph.contact_sites], device=self.device, dtype=self.dtype)
            self._site_backlash = torch.tensor([s.backlash_rad for s in graph.contact_sites], device=self.device, dtype=self.dtype)[None].repeat(self.batch, 1)
            self._site_statr = torch.tensor([s.static_mu_ratio for s in graph.contact_sites], device=self.device, dtype=self.dtype)[None].repeat(self.batch, 1)
            self._site_pivmu = torch.tensor([s.pivot_mu for s in graph.contact_sites], device=self.device, dtype=self.dtype)
            self._site_clutch_drag = torch.tensor(
                [float(getattr(s, 'clutch_drag_nm', 0.0)) for s in graph.contact_sites],
                device=self.device, dtype=self.dtype,
            )[None].repeat(self.batch, 1)
            self._site_sdf_only = torch.tensor(
                [bool(getattr(s, 'sdf_only', False)) for s in graph.contact_sites],
                device=self.device, dtype=torch.bool,
            )

        # Pre-pack material library tables on device for vectorized SDF lookup
        mats = self.world.materials
        self._mat_hc_k = torch.tensor([m.hc_k for m in mats], device=self.device, dtype=self.dtype)
        self._mat_hc_alpha = torch.tensor([m.hc_alpha for m in mats], device=self.device, dtype=self.dtype)
        self._mat_soil_exp = torch.tensor([m.soil_exp for m in mats], device=self.device, dtype=self.dtype)
        self._mat_unload = torch.tensor([m.unload_ratio for m in mats], device=self.device, dtype=self.dtype)
        self._mat_relax = torch.tensor([m.rut_relax_m for m in mats], device=self.device, dtype=self.dtype)
        self._mat_rlatk = torch.tensor([m.rut_lat_k for m in mats], device=self.device, dtype=self.dtype)
        self._mat_mu_scale = torch.tensor([m.mu_scale for m in mats], device=self.device, dtype=self.dtype)
        self._mat_lkn = torch.tensor([m.linear_kn for m in mats], device=self.device, dtype=self.dtype)
        self._mat_lcn = torch.tensor([m.linear_cn for m in mats], device=self.device, dtype=self.dtype)

        # Precompute non-adjacent rigid-body pairs for dynamic sphere-sphere collision (exact Rust match)
        adj_pairs: set[tuple[int, int]] = set()
        for jt in graph.joints:
            a_i, b_i = int(jt.body_a), int(jt.body_b)
            if a_i >= 0 and b_i >= 0:
                adj_pairs.add((min(a_i, b_i), max(a_i, b_i)))
        for bm in graph.beams:
            if int(bm.body_b) >= 0:
                a_i, b_i = int(bm.body_a), int(bm.body_b)
                adj_pairs.add((min(a_i, b_i), max(a_i, b_i)))
        bc_pairs: list[tuple[int, int]] = []
        for i in range(self.P):
            if float(graph.bodies[i].collision_radius_m) <= 0.0:
                continue
            for j in range(i + 1, self.P):
                if float(graph.bodies[j].collision_radius_m) <= 0.0:
                    continue
                if graph.bodies[i].fixed and graph.bodies[j].fixed:
                    continue
                if (i, j) not in adj_pairs:
                    bc_pairs.append((i, j))
        self._body_col_pairs: list[tuple[int, int]] = bc_pairs
        if bc_pairs:
            self._bc_i = torch.tensor([p[0] for p in bc_pairs], device=self.device, dtype=torch.long)
            self._bc_j = torch.tensor([p[1] for p in bc_pairs], device=self.device, dtype=torch.long)
            self._bc_ri = torch.tensor(
                [float(graph.bodies[p[0]].collision_radius_m) for p in bc_pairs],
                device=self.device,
                dtype=self.dtype,
            )
            self._bc_rj = torch.tensor(
                [float(graph.bodies[p[1]].collision_radius_m) for p in bc_pairs],
                device=self.device,
                dtype=self.dtype,
            )
            self._bc_free_i = (~self.fixed_mask[self._bc_i]).to(dtype=self.dtype)
            self._bc_free_j = (~self.fixed_mask[self._bc_j]).to(dtype=self.dtype)
            self._bc_both_free = (~self.fixed_mask[self._bc_i]) & (~self.fixed_mask[self._bc_j])
        else:
            self._bc_i = torch.zeros((0,), device=self.device, dtype=torch.long)
            self._bc_j = torch.zeros((0,), device=self.device, dtype=torch.long)
            self._bc_ri = torch.zeros((0,), device=self.device, dtype=self.dtype)
            self._bc_rj = torch.zeros((0,), device=self.device, dtype=self.dtype)
            self._bc_free_i = torch.zeros((0,), device=self.device, dtype=self.dtype)
            self._bc_free_j = torch.zeros((0,), device=self.device, dtype=self.dtype)
            self._bc_both_free = torch.zeros((0,), device=self.device, dtype=torch.bool)

        # Baseline snapshots for repeatable domain randomization
        self._base_body_mass = self.body_mass[0].clone()
        if self.n_sites > 0:
            self._base_site_muf = self._site_muf[0].clone()
            self._base_site_mur = self._site_mur[0].clone()
            self._base_site_mul = self._site_mul[0].clone()
            self._base_site_roll = self._site_roll[0].clone()
            self._base_site_clutch = self._site_clutch_drag[0].clone()

        # Per-env continuum/tendon/joint DR multipliers (FP64 reference parity)
        self._beam_stiff_scale = torch.ones((self.batch,), device=self.device, dtype=self.dtype)
        self._ten_stiff_scale = torch.ones((self.batch,), device=self.device, dtype=self.dtype)
        self._ten_slack_delta = torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
        self._jnt_kp_scale = torch.ones((self.batch,), device=self.device, dtype=self.dtype)
        self._jnt_kd_scale = torch.ones((self.batch,), device=self.device, dtype=self.dtype)

        self.failed_mask = torch.zeros((self.batch,), device=self.device, dtype=torch.bool)
        self.failed = torch.zeros((), device=self.device, dtype=torch.bool)

    def reset(self) -> None:
        self.x.copy_(self.rest)
        self.v.zero_()
        self.act_state.zero_()
        self.act_target.zero_()
        self.tendon_tensions.zero_()
        self.joint_torques.zero_()
        self.last_site_normal.zero_()
        self.last_body_col_force.zero_()
        self.last_self_contact_energy.zero_()
        self.contact_state = ContactState.zeros(self.batch, self.n_sites, self.device, self.dtype)
        self.failed_mask.zero_()
        self.failed.zero_()

    def reset_envs(self, env_mask: torch.Tensor) -> None:
        """Selectively reset only environments where ``env_mask`` is True (isolating per-env failures)."""
        mask = env_mask.to(device=self.device, dtype=torch.bool)
        if not bool(mask.any().item()):
            return
        if bool(mask.all().item()):
            self.reset()
            return
        self.x[mask] = self.rest[mask]
        self.v[mask] = 0.0
        self.act_state[mask] = 0.0
        self.act_target[mask] = 0.0
        self.tendon_tensions[mask] = 0.0
        self.joint_torques[mask] = 0.0
        self.last_site_normal[mask] = 0.0
        self.last_body_col_force[mask] = 0.0
        self.last_self_contact_energy[mask] = 0.0
        self.contact_state.rut[mask] = 0.0
        self.contact_state.memory[mask] = 0.0
        self.contact_state.spin[mask] = 0.0
        self.contact_state.angle[mask] = 0.0
        self.contact_state.ratchet_play[mask] = 0.0
        self.failed_mask[mask] = False
        self.failed.fill_(bool(self.failed_mask.any().item()))

    def apply_domain_rand(
        self,
        env_mask: torch.Tensor | np.ndarray | list[bool],
        *,
        mass_scale: torch.Tensor | np.ndarray | list[float] | float | None = None,
        mu_scale: torch.Tensor | np.ndarray | list[float] | float | None = None,
        rolling_scale: torch.Tensor | np.ndarray | list[float] | float | None = None,
        clutch_drag: torch.Tensor | np.ndarray | list[float] | float | None = None,
        beam_stiffness_scale: torch.Tensor | np.ndarray | list[float] | float | None = None,
        tendon_stiffness_scale: torch.Tensor | np.ndarray | list[float] | float | None = None,
        tendon_slack_delta: torch.Tensor | np.ndarray | list[float] | float | None = None,
        joint_kp_scale: torch.Tensor | np.ndarray | list[float] | float | None = None,
        joint_kd_scale: torch.Tensor | np.ndarray | list[float] | float | None = None,
    ) -> None:
        """Apply per-environment domain randomization multipliers from immutable baseline snapshots."""
        mask = torch.as_tensor(env_mask, device=self.device, dtype=torch.bool).reshape(-1)
        if mask.shape != (self.batch,):
            raise ValueError(f'env_mask shape {tuple(mask.shape)} != {(self.batch,)}')
        ids = torch.where(mask)[0]
        nb = int(ids.numel())
        if nb == 0:
            return

        def _sel(val: Any) -> torch.Tensor | None:
            if val is None:
                return None
            if np.isscalar(val):
                return torch.full((nb,), float(val), device=self.device, dtype=self.dtype)
            t = torch.as_tensor(val, device=self.device, dtype=self.dtype).reshape(-1)
            if t.numel() == 1:
                return t.expand(nb)
            if t.numel() == self.batch:
                return t[ids]
            if t.numel() == nb:
                return t
            raise ValueError(f'DR tensor length {t.numel()} matches neither batch {self.batch} nor masked {nb}')

        ms = _sel(mass_scale)
        if ms is not None:
            self.body_mass[ids] = self._base_body_mass[None] * ms[:, None, None, None]
        if self.n_sites > 0:
            mu_s = _sel(mu_scale)
            if mu_s is not None:
                self._site_muf[ids] = self._base_site_muf[None] * mu_s[:, None]
                self._site_mur[ids] = self._base_site_mur[None] * mu_s[:, None]
                self._site_mul[ids] = self._base_site_mul[None] * mu_s[:, None]
            rl_s = _sel(rolling_scale)
            if rl_s is not None:
                self._site_roll[ids] = self._base_site_roll[None] * rl_s[:, None]
            cd = _sel(clutch_drag)
            if cd is not None:
                self._site_clutch_drag[ids] = cd[:, None]
        for attr_name, val in (
            ('_beam_stiff_scale', beam_stiffness_scale),
            ('_ten_stiff_scale', tendon_stiffness_scale),
            ('_ten_slack_delta', tendon_slack_delta),
            ('_jnt_kp_scale', joint_kp_scale),
            ('_jnt_kd_scale', joint_kd_scale),
        ):
            s_val = _sel(val)
            if s_val is not None:
                getattr(self, attr_name)[ids] = s_val

    def _bucket_frames(self, bkt: _BeamBucket) -> tuple[torch.Tensor, torch.Tensor]:
        xx = self.x[:, bkt.edges].reshape(self.batch, bkt.S, bkt.E, 2, 7)
        q = quat_mul(xx[..., 3:], bkt.transforms[..., 3:].expand(self.batch, -1, -1, -1, -1))
        offset = quat_rotate(xx[..., 3:], bkt.transforms[..., :3].expand(self.batch, -1, -1, -1, -1))
        p = xx[..., :3] + offset
        center, r = midpoint_frame(p, q, bkt.lengths)
        inv = quat_conj(r)[..., None, :].expand(-1, -1, -1, 2, -1)
        u = torch.cat((quat_rotate(inv, p - center[..., None, :]), quat_log(quat_mul(inv, q))), dim=-1).reshape(
            self.batch, bkt.S, bkt.E, 12
        )
        rt = quat_to_mat(r).transpose(-1, -2)[..., None, :, :].expand(-1, -1, -1, 2, -1, -1)
        zero = torch.zeros_like(rt)
        trans = torch.cat((torch.cat((rt, -rt @ skew(offset)), dim=-1), torch.cat((zero, rt), dim=-1)), dim=-2)
        T = torch.zeros((self.batch, bkt.S, bkt.E, 12, 12), device=self.device, dtype=self.dtype)
        T[..., :6, :6] = trans[..., 0, :, :]
        T[..., 6:, 6:] = trans[..., 1, :, :]
        return u, T

    def _accumulate_tendons(self, f: torch.Tensor, h: float) -> None:
        if not self.graph.tendons:
            return
        B = self.batch
        x_b = self.x[:, :self.P]
        v_b = self.v[:, :self.P]
        q_b = x_b[..., 3:]

        # Group tendons by actuator_idx so shared crank/capstan servo sums load across its tendon pair
        by_act: dict[int, list[int]] = {}
        for tid, ten in enumerate(self.graph.tendons):
            by_act.setdefault(ten.actuator_idx, []).append(tid)

        for act_id, tids in by_act.items():
            t0 = self.graph.tendons[tids[0]]
            sv = self.act_state[:, act_id]
            tgt = self.act_target[:, act_id]
            r, g = float(t0.horn_radius_m), float(t0.guide_dist_m)
            cap_mt = float(t0.capstan_mu_theta)

            if t0.drive_mode in ('crank', 'legacy_wrap'):
                chord = torch.sqrt((g * g + r * r - 2.0 * g * r * torch.cos(sv)).clamp_min(1e-18))
                if t0.drive_mode == 'crank':
                    lever = (r * g * torch.sin(sv).abs() / chord).clamp_max(r)
                else:
                    alpha = math.acos(min(1.0, max(-1.0, r / g)))
                    lever = torch.where(sv <= alpha, r * g * torch.sin(sv) / chord, torch.full_like(sv, r))
                load = self.tendon_tensions[:, tids].sum(-1) * lever * math.exp(cap_mt)
            elif t0.drive_mode == 'capstan':
                load = self.tendon_tensions[:, tids].sum(-1) * r * math.exp(cap_mt)
            else:  # 'linear'
                load = self.tendon_tensions[:, tids].sum(-1) * 0.01 * math.exp(cap_mt)

            s_max = float(t0.speed_limit_rad_s) * h
            raw_err = tgt - sv
            db = float(t0.deadband_rad)
            eff_err = torch.sign(raw_err) * (raw_err.abs() - db).clamp_min(0.0)
            inc = eff_err.clamp(-s_max, s_max)
            inc = inc * torch.where(inc > 0.0, (1.0 - load / max(float(t0.torque_limit_nm), 1e-9)).clamp(0.0, 1.0), 1.0)
            sv_vel = inc / h
            self.act_state[:, act_id] = sv + inc
            sv_new = self.act_state[:, act_id]

            if t0.drive_mode == 'crank':
                chord2 = torch.sqrt((g * g + r * r - 2.0 * g * r * torch.cos(sv_new)).clamp_min(1e-18))
                takeup = chord2 - (g - r)
            elif t0.drive_mode == 'legacy_wrap':
                chord2 = torch.sqrt((g * g + r * r - 2.0 * g * r * torch.cos(sv_new)).clamp_min(1e-18))
                alpha = math.acos(min(1.0, max(-1.0, r / g)))
                takeup = torch.where(
                    sv_new <= alpha, chord2, math.sqrt(max(g * g - r * r, 0.0)) + r * (sv_new - alpha)
                ) - (g - r)
            elif t0.drive_mode == 'capstan':
                takeup = r * sv_new
            else:
                takeup = sv_new  # linear stroke (m)

            pull_frac = torch.tanh(sv_vel.clamp_min(0.0) / 0.35)
            for tid in tids:
                ten = self.graph.tendons[tid]
                wps = ten.waypoints
                # Compute multi-waypoint path length & relative extension speed
                wp_pos = []
                wp_vel = []
                wp_arm = []
                for b_idx, l_xyz in wps:
                    lp = torch.tensor(l_xyz, device=self.device, dtype=self.dtype)[None].expand(B, 3)
                    arm = quat_rotate(q_b[:, b_idx], lp)
                    wp_arm.append(arm)
                    wp_pos.append(x_b[:, b_idx, :3] + arm)
                    wp_vel.append(v_b[:, b_idx, :3] + cross(v_b[:, b_idx, 3:], arm))

                total_len = torch.zeros((B,), device=self.device, dtype=self.dtype)
                total_spd = torch.zeros((B,), device=self.device, dtype=self.dtype)
                seg_dirs = []
                for k in range(len(wps) - 1):
                    delta = wp_pos[k + 1] - wp_pos[k]
                    seg_l = norm(delta)[..., 0]
                    d_hat = delta / seg_l[..., None].clamp_min(1e-15)
                    seg_dirs.append(d_hat)
                    total_len = total_len + seg_l
                    total_spd = total_spd + ((wp_vel[k + 1] - wp_vel[k]) * d_hat).sum(-1)

                rest_l = (float(ten.rest_length_m) + float(ten.slack_m) + self._ten_slack_delta) - takeup
                ext = total_len - rest_l
                c_eff = float(ten.damping_ns_m) + 12.0 * float(ten.capstan_mu_theta)
                k_ten_v = float(ten.stiffness_n_m) * self._ten_stiff_scale
                ten_raw = torch.where(ext >= 0.0, (k_ten_v * ext + c_eff * total_spd).clamp_min(0.0), 0.0)
                ten_eff = ten_raw * torch.exp(-float(ten.capstan_mu_theta) * pull_frac)
                self.tendon_tensions[:, tid] = ten_eff

                for k in range(len(wps) - 1):
                    ba, _ = wps[k]
                    bb, _ = wps[k + 1]
                    force_k = ten_eff[..., None] * seg_dirs[k]
                    f[:, ba, :3] = f[:, ba, :3] + force_k
                    f[:, bb, :3] = f[:, bb, :3] - force_k
                    f[:, ba, 3:] = f[:, ba, 3:] + cross(wp_arm[k], force_k)
                    f[:, bb, 3:] = f[:, bb, 3:] - cross(wp_arm[k + 1], force_k)

    @staticmethod
    def _assemble_pos_12x12(
        arm_a: torch.Tensor,
        arm_b: torch.Tensor | None,
        k_mat: torch.Tensor,  # (B, 3, 3) SPD translational weight matrix
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Assemble exact SPD 12x12 block ``J_p^T K_mat J_p`` for ``J_p = [-I, S_a, I, -S_b]``."""
        B = k_mat.shape[0]
        Sa = skew(arm_a)
        K_aa = torch.zeros((B, 6, 6), device=k_mat.device, dtype=k_mat.dtype)
        K_bb = torch.zeros((B, 6, 6), device=k_mat.device, dtype=k_mat.dtype)
        K_ab = torch.zeros((B, 6, 6), device=k_mat.device, dtype=k_mat.dtype)
        K_ba = torch.zeros((B, 6, 6), device=k_mat.device, dtype=k_mat.dtype)

        K_aa[:, :3, :3] = k_mat
        K_aa[:, :3, 3:] = -k_mat @ Sa
        K_aa[:, 3:, :3] = Sa @ k_mat
        K_aa[:, 3:, 3:] = -(Sa @ k_mat @ Sa)
        K_bb[:, :3, :3] = k_mat
        K_ab[:, :3, :3] = -k_mat
        K_ab[:, 3:, :3] = -Sa @ k_mat
        K_ba[:, :3, :3] = -k_mat
        K_ba[:, :3, 3:] = k_mat @ Sa
        if arm_b is not None:
            Sb = skew(arm_b)
            K_bb[:, :3, 3:] = -k_mat @ Sb
            K_bb[:, 3:, :3] = Sb @ k_mat
            K_bb[:, 3:, 3:] = -(Sb @ k_mat @ Sb)
            K_ab[:, :3, 3:] = k_mat @ Sb
            K_ab[:, 3:, 3:] = Sa @ k_mat @ Sb
            K_ba[:, 3:, :3] = -Sb @ k_mat
            K_ba[:, 3:, 3:] = Sb @ k_mat @ Sa
        return K_aa, K_bb, K_ab, K_ba

    def _accumulate_joints(
        self,
        f: torch.Tensor,
        h: float,
    ) -> list[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        implicit_blocks: list[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        if not self.graph.joints:
            return implicit_blocks
        B = self.batch
        x_b = self.x[:, :self.P]
        v_b = self.v[:, :self.P]
        q_b = x_b[..., 3:]
        R_b = quat_to_mat(q_b)
        I3 = torch.eye(3, device=self.device, dtype=self.dtype)[None].expand(B, 3, 3)

        for jid, jt in enumerate(self.graph.joints):
            a, b = jt.body_a, jt.body_b
            jtype = jt.joint_type
            if jtype == 'stop_gap':
                sep = x_b[:, b, :3] - x_b[:, a, :3]
                axis = -R_b[:, a, :, 0]
                gap = (sep * axis).sum(-1)
                push = float(jt.k_stop) * (float(jt.stop_gap_m) - gap).clamp_min(0.0)[..., None] * axis
                f[:, b, :3] = f[:, b, :3] + push
                f[:, a, :3] = f[:, a, :3] - push
                f[:, a, 3:] = f[:, a, 3:] - cross(sep, push)
                continue

            anchor_b_tup = tuple(getattr(jt, 'anchor_b', (0.0, 0.0, 0.0)))
            has_ab = any(abs(v) > 1e-12 for v in anchor_b_tup)
            arm_a = quat_rotate(q_b[:, a], torch.tensor(jt.anchor_a, device=self.device, dtype=self.dtype)[None].expand(B, 3))
            if has_ab:
                arm_b = quat_rotate(q_b[:, b], torch.tensor(anchor_b_tup, device=self.device, dtype=self.dtype)[None].expand(B, 3))
                err = (x_b[:, b, :3] + arm_b) - (x_b[:, a, :3] + arm_a)
                relv = (v_b[:, b, :3] + cross(v_b[:, b, 3:], arm_b)) - (v_b[:, a, :3] + cross(v_b[:, a, 3:], arm_a))
                eff_arm_a, eff_arm_b = arm_a, arm_b
            else:
                sep = x_b[:, b, :3] - x_b[:, a, :3]
                err = sep - arm_a
                relv = v_b[:, b, :3] - v_b[:, a, :3] - cross(v_b[:, a, 3:], sep)
                eff_arm_a, eff_arm_b = sep, None

            if jtype == 'cable_spring':
                d_vec = (x_b[:, b, :3] + (arm_b if has_ab else 0.0)) - (x_b[:, a, :3] + arm_a)
                d_len = norm(d_vec)[..., 0].clamp_min(1e-12)
                d_hat = d_vec / d_len[..., None]
                ext = d_len - float(jt.stop_gap_m)
                active_cab = torch.ones_like(ext, dtype=torch.bool) if getattr(jt, 'compression_allowed', False) else (ext > 0.0)
                spd = (relv * d_hat).sum(-1)
                f_mag = torch.where(active_cab, float(jt.k_stop) * ext + float(jt.c_pos) * spd, torch.zeros_like(ext))
                f_cab = f_mag[..., None] * d_hat
                f[:, b, :3] = f[:, b, :3] - f_cab
                f[:, a, :3] = f[:, a, :3] + f_cab
                if has_ab:
                    f[:, b, 3:] = f[:, b, 3:] - cross(arm_b, f_cab)
                    f[:, a, 3:] = f[:, a, 3:] + cross(arm_a, f_cab)
                else:
                    f[:, a, 3:] = f[:, a, 3:] + cross(sep, f_cab)
                continue

            ax_loc = torch.tensor(jt.axis_local, device=self.device, dtype=self.dtype)
            ax_loc = ax_loc / ax_loc.norm().clamp_min(1e-12)
            axis_a = torch.einsum('bij,j->bi', R_b[:, a], ax_loc)
            axis_b = torch.einsum('bij,j->bi', R_b[:, b], ax_loc)
            omega = v_b[:, b, 3:] - v_b[:, a, 3:]

            if jtype == 'spherical':
                f_pos = -float(jt.k_pos) * err if jt.implicit_coupling else (-float(jt.k_pos) * err - float(jt.c_pos) * relv)
                f[:, b, :3] = f[:, b, :3] + f_pos
                f[:, a, :3] = f[:, a, :3] - f_pos
                f[:, a, 3:] = f[:, a, 3:] - cross(eff_arm_a, f_pos)
                if eff_arm_b is not None:
                    f[:, b, 3:] = f[:, b, 3:] + cross(eff_arm_b, f_pos)
                if not jt.implicit_coupling:
                    t_c = -float(jt.c_align) * omega
                    f[:, b, 3:] = f[:, b, 3:] + t_c
                    f[:, a, 3:] = f[:, a, 3:] - t_c
                else:
                    kp_eff = h * (h * float(jt.k_pos) + float(jt.c_pos))
                    K_aa, K_bb, K_ab, K_ba = self._assemble_pos_12x12(eff_arm_a, eff_arm_b, kp_eff * I3)
                    k_al = h * float(jt.c_align) * I3
                    K_aa[:, 3:, 3:] += k_al
                    K_bb[:, 3:, 3:] += k_al
                    K_ab[:, 3:, 3:] -= k_al
                    K_ba[:, 3:, 3:] -= k_al
                    implicit_blocks.append((a, b, K_aa, K_bb, K_ab, K_ba))
                continue

            if jtype == 'weld':
                q_tgt = torch.tensor(getattr(jt, 'rel_pose_quat', (0.0, 0.0, 0.0, 1.0)), device=self.device, dtype=self.dtype)[None].expand(B, 4)
                q_err = quat_mul(quat_mul(quat_conj(q_b[:, a]), q_b[:, b]), quat_conj(q_tgt))
                rot_err = quat_rotate(q_b[:, a], quat_log(q_err))
                f_pos = -float(jt.k_pos) * err if jt.implicit_coupling else (-float(jt.k_pos) * err - float(jt.c_pos) * relv)
                t_rot = -float(jt.k_align) * rot_err if jt.implicit_coupling else (-float(jt.k_align) * rot_err - float(jt.c_align) * omega)
                f[:, b, :3] = f[:, b, :3] + f_pos
                f[:, a, :3] = f[:, a, :3] - f_pos
                f[:, a, 3:] = f[:, a, 3:] - cross(eff_arm_a, f_pos) - t_rot
                f[:, b, 3:] = f[:, b, 3:] + t_rot + (cross(eff_arm_b, f_pos) if eff_arm_b is not None else 0.0)
                if jt.implicit_coupling:
                    kp_eff = h * (h * float(jt.k_pos) + float(jt.c_pos))
                    K_aa, K_bb, K_ab, K_ba = self._assemble_pos_12x12(eff_arm_a, eff_arm_b, kp_eff * I3)
                    kr_eff = h * (h * float(jt.k_align) + float(jt.c_align)) * I3
                    K_aa[:, 3:, 3:] += kr_eff
                    K_bb[:, 3:, 3:] += kr_eff
                    K_ab[:, 3:, 3:] -= kr_eff
                    K_ba[:, 3:, 3:] -= kr_eff
                    implicit_blocks.append((a, b, K_aa, K_bb, K_ab, K_ba))
                continue

            if jtype == 'prismatic':
                q_slide = (err * axis_a).sum(-1)
                err_perp = err - q_slide[..., None] * axis_a
                rate_ax = (relv * axis_a).sum(-1)
                relv_perp = relv - rate_ax[..., None] * axis_a
                q_rel = quat_mul(quat_conj(q_b[:, a]), q_b[:, b])
                rot_err = quat_rotate(q_b[:, a], quat_log(q_rel))

                tgt = self.act_target[:, jt.actuator_idx] if jt.actuator_idx >= 0 else torch.zeros_like(q_slide)
                if jt.actuator_idx >= 0:
                    self.act_state[:, jt.actuator_idx] = q_slide
                db = max(0.0, float(getattr(jt, 'deadband', 0.0)))
                raw_e = tgt - q_slide
                eff_e = torch.sign(raw_e) * (raw_e.abs() - db).clamp_min(0.0)
                kp_j = float(jt.kp) * self._jnt_kp_scale
                kd_j = float(jt.kd) * self._jnt_kd_scale
                raw_f = kp_j * eff_e - kd_j * rate_ax
                sf = max(0.0, float(jt.tau_static_fric))
                tlim, slim = float(jt.tau_max), float(jt.omega_max)
                f_ax = (torch.sign(raw_f) * (raw_f.abs() - sf).clamp_min(0.0)).clamp(-tlim, tlim)
                if slim > 0.0:
                    cap = torch.where(f_ax * rate_ax > 0.0, tlim * (1.0 - rate_ax.abs() / slim).clamp(0.0, 1.0), tlim)
                    f_ax = torch.maximum(torch.minimum(f_ax, cap), -cap)
                else:
                    cap = torch.full_like(f_ax, tlim)

                # Soft bilateral stroke limits along prismatic axis
                f_lim = torch.zeros_like(q_slide)
                k_lim_on = torch.zeros_like(q_slide)
                if jt.limits is not None:
                    lo, hi = float(jt.limits[0]), float(jt.limits[1])
                    pen_lo = (lo - q_slide).clamp_min(0.0)
                    pen_hi = (q_slide - hi).clamp_min(0.0)
                    k_l = float(jt.k_stop)
                    f_lim = k_l * (pen_lo - pen_hi)
                    k_lim_on = ((pen_lo > 0.0) | (pen_hi > 0.0)).to(dtype=self.dtype) * k_l

                self.joint_torques[:, jid] = f_ax + f_lim
                if not jt.implicit_coupling:
                    f_tot = (f_ax + f_lim)[..., None] * axis_a - float(jt.k_pos) * err_perp - float(jt.c_pos) * relv_perp
                    t_rot = -float(jt.k_align) * rot_err - float(jt.c_align) * omega
                    f[:, b, :3] += f_tot
                    f[:, a, :3] -= f_tot
                    f[:, a, 3:] -= cross(eff_arm_a, f_tot) + t_rot
                    f[:, b, 3:] += t_rot + (cross(eff_arm_b, f_tot) if eff_arm_b is not None else 0.0)
                else:
                    raw_el = kp_j * eff_e
                    f_el = (torch.sign(raw_el) * (raw_el.abs() - sf).clamp_min(0.0)).clamp(-tlim, tlim)
                    if slim > 0.0:
                        cap_el = torch.where(f_el * rate_ax > 0.0, tlim * (1.0 - rate_ax.abs() / slim).clamp(0.0, 1.0), tlim)
                        f_el = torch.maximum(torch.minimum(f_el, cap_el), -cap_el)
                    f_tot = (f_el + f_lim)[..., None] * axis_a - float(jt.k_pos) * err_perp
                    t_rot = -float(jt.k_align) * rot_err
                    f[:, b, :3] += f_tot
                    f[:, a, :3] -= f_tot
                    f[:, a, 3:] -= cross(eff_arm_a, f_tot) + t_rot
                    f[:, b, 3:] += t_rot + (cross(eff_arm_b, f_tot) if eff_arm_b is not None else 0.0)

                    aa = axis_a[..., :, None] * axis_a[..., None, :]
                    perp = I3 - aa
                    unsat = ((raw_f.abs() <= cap) & (raw_f.abs() > sf)).to(dtype=self.dtype)
                    k_ax_tr = h * (kd_j + h * (kp_j * unsat + k_lim_on))
                    kp_perp = h * (h * float(jt.k_pos) + float(jt.c_pos))
                    k_mat = k_ax_tr[:, None, None] * aa + kp_perp * perp
                    K_aa, K_bb, K_ab, K_ba = self._assemble_pos_12x12(eff_arm_a, eff_arm_b, k_mat)
                    kr_eff = h * (h * float(jt.k_align) + float(jt.c_align)) * I3
                    K_aa[:, 3:, 3:] += kr_eff
                    K_bb[:, 3:, 3:] += kr_eff
                    K_ab[:, 3:, 3:] -= kr_eff
                    K_ba[:, 3:, 3:] -= kr_eff
                    implicit_blocks.append((a, b, K_aa, K_bb, K_ab, K_ba))
                continue

            # Default: 'connector_revolute' | 'revolute' (exact 3D axis angle + optional limits/deadband)
            q_rel = quat_mul(quat_conj(q_b[:, a]), q_b[:, b])
            ang = (quat_log(q_rel) * ax_loc[None, :]).sum(-1)
            rate = (omega * axis_a).sum(-1)
            tgt = self.act_target[:, jt.actuator_idx] if jt.actuator_idx >= 0 else torch.zeros_like(ang)
            if jt.actuator_idx >= 0:
                self.act_state[:, jt.actuator_idx] = ang

            db = max(0.0, float(getattr(jt, 'deadband', 0.0)))
            raw_e = tgt - ang
            eff_e = torch.sign(raw_e) * (raw_e.abs() - db).clamp_min(0.0)
            kp_j = float(jt.kp) * self._jnt_kp_scale
            kd_j = float(jt.kd) * self._jnt_kd_scale
            raw_t = kp_j * eff_e - kd_j * rate
            sf = max(0.0, float(jt.tau_static_fric))
            tlim = float(jt.tau_max)
            slim = float(jt.omega_max)
            tau = (torch.sign(raw_t) * (raw_t.abs() - sf).clamp_min(0.0)).clamp(-tlim, tlim)
            if slim > 0.0:
                cap = torch.where(tau * rate > 0.0, tlim * (1.0 - rate.abs() / slim).clamp(0.0, 1.0), tlim)
                tau = torch.maximum(torch.minimum(tau, cap), -cap)
            else:
                cap = torch.full_like(tau, tlim)

            tau_lim = torch.zeros_like(ang)
            k_lim_on = torch.zeros_like(ang)
            if jt.limits is not None:
                lo, hi = float(jt.limits[0]), float(jt.limits[1])
                pen_lo = (lo - ang).clamp_min(0.0)
                pen_hi = (ang - hi).clamp_min(0.0)
                k_lim_val = max(20.0 * float(jt.k_align), 100.0)
                tau_lim = k_lim_val * (pen_lo - pen_hi)
                k_lim_on = ((pen_lo > 0.0) | (pen_hi > 0.0)).to(dtype=self.dtype) * k_lim_val

            self.joint_torques[:, jid] = tau + tau_lim
            if not jt.implicit_coupling:
                f_pos = -float(jt.k_pos) * err - float(jt.c_pos) * relv
                f[:, b, :3] = f[:, b, :3] + f_pos
                f[:, a, :3] = f[:, a, :3] - f_pos
                f[:, a, 3:] = f[:, a, 3:] - cross(eff_arm_a, f_pos)
                if eff_arm_b is not None:
                    f[:, b, 3:] = f[:, b, 3:] + cross(eff_arm_b, f_pos)
                torque = (
                    (tau + tau_lim)[..., None] * axis_a
                    + float(jt.k_align) * cross(axis_b, axis_a)
                    - float(jt.c_align) * (omega - axis_a * rate[..., None])
                )
                f[:, b, 3:] = f[:, b, 3:] + torque
                f[:, a, 3:] = f[:, a, 3:] - torque
            else:
                f_pos_el = -float(jt.k_pos) * err
                f[:, b, :3] = f[:, b, :3] + f_pos_el
                f[:, a, :3] = f[:, a, :3] - f_pos_el
                f[:, a, 3:] = f[:, a, 3:] - cross(eff_arm_a, f_pos_el)
                if eff_arm_b is not None:
                    f[:, b, 3:] = f[:, b, 3:] + cross(eff_arm_b, f_pos_el)

                raw_el = kp_j * eff_e
                tau_el = (torch.sign(raw_el) * (raw_el.abs() - sf).clamp_min(0.0)).clamp(-tlim, tlim)
                if slim > 0.0:
                    cap_el = torch.where(
                        tau_el * rate > 0.0, tlim * (1.0 - rate.abs() / slim).clamp(0.0, 1.0), tlim
                    )
                    tau_el = torch.maximum(torch.minimum(tau_el, cap_el), -cap_el)
                torque_el = (tau_el + tau_lim)[..., None] * axis_a + float(jt.k_align) * cross(axis_b, axis_a)
                f[:, b, 3:] = f[:, b, 3:] + torque_el
                f[:, a, 3:] = f[:, a, 3:] - torque_el

                kp_eff = h * (h * float(jt.k_pos) + float(jt.c_pos))
                K_aa, K_bb, K_ab, K_ba = self._assemble_pos_12x12(eff_arm_a, eff_arm_b, kp_eff * I3)
                aa = axis_a[..., :, None] * axis_a[..., None, :]
                perp = I3 - aa
                unsat = ((raw_t.abs() <= cap) & (raw_t.abs() > sf)).to(dtype=self.dtype)
                k_ax = h * (kd_j + h * (kp_j * unsat + k_lim_on))
                k_al = h * (h * float(jt.k_align) + float(jt.c_align))
                K_rot = k_ax[:, None, None] * aa + k_al * perp
                K_aa[:, 3:, 3:] = K_aa[:, 3:, 3:] + K_rot
                K_bb[:, 3:, 3:] = K_bb[:, 3:, 3:] + K_rot
                K_ab[:, 3:, 3:] = K_ab[:, 3:, 3:] - K_rot
                K_ba[:, 3:, 3:] = K_ba[:, 3:, 3:] - K_rot
                implicit_blocks.append((a, b, K_aa, K_bb, K_ab, K_ba))
        return implicit_blocks

    def _accumulate_site_contacts(self, f: torch.Tensor, h: float) -> torch.Tensor:
        """Evaluate unified AnisotropicPatchContact for all rigid-body contact sites against ComposableSDFWorld."""
        plate_K = torch.zeros((self.batch, self.P, 6, 6), device=self.device, dtype=self.dtype)
        if self.n_sites == 0:
            return plate_K
        B, M = self.batch, self.n_sites
        owner = self._site_owner
        q_o = self.x[:, owner, 3:]  # (B, M, 4)
        p_o = self.x[:, owner, :3]
        v_o = self.v[:, owner, :3]
        w_o = self.v[:, owner, 3:]

        offset = quat_rotate(q_o, self._site_lpos[None].expand(B, M, 3))
        axle_w = quat_rotate(q_o, self._site_axle[None].expand(B, M, 3))
        fwd_w = quat_rotate(q_o, self._site_fwd[None].expand(B, M, 3))

        q_center = self.world.query(p_o + offset)
        n_w = q_center.normal
        is_wheel = (self._site_mode == 0)[None, :]
        # Guard degeneracy if axle_w becomes parallel to surface normal n_w
        rad_raw = n_w - axle_w * (n_w * axle_w).sum(-1, keepdim=True)
        rad_n = norm(rad_raw)[..., 0]
        rad_dir_wheel = torch.where((rad_n > 1e-8)[..., None], rad_raw / rad_n.clamp_min(1e-15)[..., None], n_w)
        rim_dir = torch.where(is_wheel[..., None], rad_dir_wheel, n_w)
        rim_w = -self._site_rad[None, :, None] * rim_dir
        arm_w = offset + rim_w
        contact_pos = p_o + arm_w

        q_patch = self.world.query(contact_pos)
        pen = -q_patch.phi
        mat_id = q_patch.mat_id.clamp(0, len(self.world.materials) - 1)
        vel_site = v_o + cross(w_o, arm_w)

        mu_s = self._mat_mu_scale[mat_id]
        if self._site_sdf_only.any():
            mu_s = torch.where(self._site_sdf_only[None, :], torch.zeros_like(mu_s), mu_s)

        f_w, t_w, f_comp, t_comp, K_6x6, normal_n, next_st = eval_anisotropic_patch_contact(
            pen=pen,
            normal_w=q_patch.normal,
            vel_site=vel_site,
            omega_owner=w_o,
            arm_w=arm_w,
            rim_w=torch.where(is_wheel[..., None], rim_w, torch.zeros_like(rim_w)),
            axle_w=axle_w,
            fwd_hint_w=fwd_w,
            mode_id=self._site_mode,
            radius_m=self._site_rad,
            patch_radius_m=self._site_prad,
            mu_fwd=self._site_muf * mu_s,
            mu_rev=self._site_mur * mu_s,
            mu_lat=self._site_mul * mu_s,
            rolling=self._site_roll,
            wheel_mass_kg=self._site_wmass,
            backlash_rad=self._site_backlash,
            static_mu_ratio=self._site_statr,
            pivot_mu=self._site_pivmu,
            hc_k=self._mat_hc_k[mat_id],
            hc_alpha=self._mat_hc_alpha[mat_id],
            soil_exp=self._mat_soil_exp[mat_id],
            unload_ratio=self._mat_unload[mat_id],
            rut_relax_m=self._mat_relax[mat_id],
            rut_lat_k=self._mat_rlatk[mat_id],
            state=self.contact_state,
            dt=h,
            use_kelvin_normal=self.use_kelvin_normal,
            clutch_drag_nm=self._site_clutch_drag,
            return_comp=True,
        )
        self.contact_state = next_st
        self.last_site_normal = normal_n
        if self.implicit_contact:
            f.index_add_(1, owner, torch.cat((f_w + f_comp, t_w + t_comp), dim=-1))
            plate_K.index_add_(1, owner, K_6x6)
        else:
            f.index_add_(1, owner, torch.cat((f_w, t_w), dim=-1))
        return plate_K

    def _beam_node_contacts(self, h: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Implicit SDF wall/ground contact + optional Py-DiSMech C2 self-contact on all beam interior nodes."""
        n_int = self.D - self.P
        f_int = torch.zeros((self.batch, n_int, 3), device=self.device, dtype=self.dtype)
        K_int = torch.zeros((self.batch, n_int, 3, 3), device=self.device, dtype=self.dtype)
        if n_int == 0:
            return f_int, K_int

        eye3 = torch.eye(3, device=self.device, dtype=self.dtype)[None, None]
        for bkt in self.buckets:
            if not bkt.contact_enabled.any():
                continue
            ids = bkt.interior_nodes[bkt.contact_enabled].reshape(-1)
            r_nodes = bkt.contact_radius[bkt.contact_enabled][:, None].expand(
                -1, bkt.interior_nodes.shape[1]
            ).reshape(-1)
            pos = self.x[:, ids, :3]
            vel = self.v[:, ids, :3]
            q = self.world.query(pos)
            pen = (r_nodes[None, :] - q.phi).clamp_min(0.0)
            active = pen > 0.0
            if not active.any():
                continue
            mat_id = q.mat_id.clamp(0, len(self.world.materials) - 1)
            k_w = self._mat_lkn[mat_id] * 0.20
            c_w = 4.0
            vn = (vel * q.normal).sum(-1)
            fn = torch.where(active, (k_w * pen - c_w * vn).clamp_min(0.0), torch.zeros_like(pen))
            pos_fn = active & (fn > 0.0)
            vt = vel - vn[..., None] * q.normal
            vt_n = norm(vt)[..., 0]
            v_reg = 0.015
            mu_w = 0.25 * self._mat_mu_scale[mat_id]
            th = torch.tanh(vt_n / v_reg)
            inv_vt = torch.where(vt_n > 1e-12, th / vt_n.clamp_min(1e-12), torch.full_like(vt_n, 1.0 / v_reg))
            ft = -mu_w[..., None] * fn[..., None] * (vt * inv_vt[..., None])
            f_tot = fn[..., None] * q.normal + ft
            nn = q.normal[..., :, None] * q.normal[..., None, :]
            if self.implicit_contact:
                c_t_eff = torch.where(pos_fn, (mu_w * fn / v_reg) * (1.0 - th * th).clamp_min(0.0), torch.zeros_like(pen))
                f_tot = f_tot + torch.where(pos_fn, c_w * vn, torch.zeros_like(pen))[..., None] * q.normal + c_t_eff[..., None] * vt
                wn_imp = torch.where(pos_fn, h * (h * k_w + c_w), torch.zeros_like(pen))
                wt_imp = torch.where(pos_fn, h * c_t_eff, torch.zeros_like(pen))
                k_mat = wn_imp[..., None, None] * nn + wt_imp[..., None, None] * (eye3 - nn)
            else:
                k_mat = torch.zeros_like(nn)
            rel_ids = ids - self.P
            f_int.index_add_(1, rel_ids, f_tot)
            K_int.index_add_(1, rel_ids, k_mat)

        if self.enable_self_contact and len(self.graph.beams) > 1 and n_int >= 2:
            pos_all = self.x[:, self.P:, :3]
            f_sc, k_sc, e_sc = eval_c2_self_contact(
                pos_all,
                self.interior_beam_owner,
                radius_m=self.interior_node_radii,
                delta_m=0.002,
                stiffness_k=self.self_contact_stiffness,
                dt=h,
            )
            f_int = f_int + f_sc
            K_int = K_int + k_sc
            self.last_self_contact_energy = e_sc
        return f_int, K_int

    def _eliminate_bucket(
        self,
        bkt: _BeamBucket,
        A: torch.Tensor,         # (B, S_b, E, 12, 12)
        rhs: torch.Tensor,       # (B, D, 6)
        K_int_all: torch.Tensor, # (B, D-P, 3, 3)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact batched 6x6 Block-Thomas elimination for clamped-clamped (E>=1) OR free-cantilever beams."""
        B, S_b, E = self.batch, bkt.S, bkt.E
        if (not bkt.is_cantilever) and E == 1:
            z = torch.empty((B, S_b, 0, 6, 13), device=self.device, dtype=self.dtype)
            endA = A[:, :, 0]
            endr = torch.zeros((B, S_b, 12), device=self.device, dtype=self.dtype)
            return z, endA, endr

        rel_ids = bkt.interior_nodes - self.P
        node_K = K_int_all[:, rel_ids]  # (B, S_b, n_int, 3, 3)

        if not bkt.is_cantilever:
            n_int = E - 1
            diag = (A[:, :, :-1, 6:, 6:] + A[:, :, 1:, :6, :6]).clone()
            diag[..., :3, :3] = diag[..., :3, :3] + node_K
            lower = A[:, :, 1:-1, 6:, :6]
            upper = A[:, :, 1:-1, :6, 6:]
            r = torch.zeros((B, S_b, n_int, 6, 13), device=self.device, dtype=self.dtype)
            r[..., 0] = rhs[:, bkt.interior_nodes]
            r[:, :, 0, :, 1:7] = A[:, :, 0, 6:, :6]
            r[:, :, -1, :, 7:13] = A[:, :, -1, :6, 6:]

            ds, rs = [], []
            for i in range(n_int):
                d = diag[:, :, i]
                b_rhs = r[:, :, i]
                if i:
                    fac = lower[:, :, i - 1] @ ds[-1]
                    d = d - fac @ upper[:, :, i - 1]
                    b_rhs = b_rhs - fac @ rs[-1]
                inv, info = torch.linalg.inv_ex(d, check_errors=False)
                self.failed_mask.logical_or_((info != 0).any(dim=1))
                ds.append(inv)
                rs.append(b_rhs)
            sol = [None] * n_int
            sol[-1] = ds[-1] @ rs[-1]
            for i in range(n_int - 2, -1, -1):
                sol[i] = ds[i] @ (rs[i] - upper[:, :, i] @ sol[i + 1])
            z = torch.stack(sol, dim=2)  # (B, S_b, E-1, 6, 13)

            endA = torch.zeros((B, S_b, 12, 12), device=self.device, dtype=self.dtype)
            endA[..., :6, :6] = A[:, :, 0, :6, :6]
            endA[..., 6:, 6:] = A[:, :, -1, 6:, 6:]
            left = A[:, :, 0, :6, 6:]
            right = A[:, :, -1, 6:, :6]
            endA[..., :6, :] = endA[..., :6, :] - left @ z[:, :, 0, :, 1:]
            endA[..., 6:, :] = endA[..., 6:, :] - right @ z[:, :, -1, :, 1:]
            endr = -torch.cat(
                ((left @ z[:, :, 0, :, 0:1])[..., 0], (right @ z[:, :, -1, :, 0:1])[..., 0]),
                dim=-1,
            )
            return z, endA, endr

        n_int = E
        diag = torch.empty((B, S_b, n_int, 6, 6), device=self.device, dtype=self.dtype)
        if E > 1:
            diag[:, :, :-1] = A[:, :, :-1, 6:, 6:] + A[:, :, 1:, :6, :6]
        diag[:, :, -1] = A[:, :, -1, 6:, 6:]
        diag[..., :3, :3] = diag[..., :3, :3] + node_K
        lower = A[:, :, 1:, 6:, :6]
        upper = A[:, :, 1:, :6, 6:]
        r = torch.zeros((B, S_b, n_int, 6, 7), device=self.device, dtype=self.dtype)
        r[..., 0] = rhs[:, bkt.interior_nodes]
        r[:, :, 0, :, 1:7] = A[:, :, 0, 6:, :6]

        ds, rs = [], []
        for i in range(n_int):
            d = diag[:, :, i]
            b_rhs = r[:, :, i]
            if i:
                fac = lower[:, :, i - 1] @ ds[-1]
                d = d - fac @ upper[:, :, i - 1]
                b_rhs = b_rhs - fac @ rs[-1]
            inv, info = torch.linalg.inv_ex(d, check_errors=False)
            self.failed_mask.logical_or_((info != 0).any(dim=1))
            ds.append(inv)
            rs.append(b_rhs)
        sol = [None] * n_int
        sol[-1] = ds[-1] @ rs[-1]
        for i in range(n_int - 2, -1, -1):
            sol[i] = ds[i] @ (rs[i] - upper[:, :, i] @ sol[i + 1])
        z = torch.stack(sol, dim=2)

        left = A[:, :, 0, :6, 6:]
        endA = A[:, :, 0, :6, :6] - left @ z[:, :, 0, :, 1:]
        endr = -(left @ z[:, :, 0, :, 0:1])[..., 0]
        return z, endA, endr

    def _accumulate_body_collisions(
        self,
        f_ext: torch.Tensor,
        plate_K_con: torch.Tensor,
        h: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Accumulate dynamic non-adjacent sphere-sphere contact forces and coupled 12x12 SPD tangents."""
        if not self.enable_body_collision or not self._body_col_pairs:
            return None
        k_bc = max(0.0, self.body_collision_k)
        c_bc = max(0.0, self.body_collision_c)
        mu_bc = max(0.0, self.body_collision_mu)
        inv_dt = 1.0 / max(h, 1e-12)

        x_i = self.x[:, self._bc_i, :3]  # (B, M, 3)
        x_j = self.x[:, self._bc_j, :3]
        v_i = self.v[:, self._bc_i]      # (B, M, 6)
        v_j = self.v[:, self._bc_j]
        r_i = self._bc_ri[None, :]       # (1, M)
        r_j = self._bc_rj[None, :]

        d_vec = x_i - x_j
        dist = torch.linalg.vector_norm(d_vec, dim=-1)  # (B, M)
        pen = (r_i + r_j) - dist
        geom_ok = (pen > 0.0) & (dist >= 1e-12)
        n = d_vec / dist.clamp_min(1e-12)[..., None]

        arm_i = (-r_i + 0.5 * pen)[..., None] * n
        arm_j = (r_j - 0.5 * pen)[..., None] * n
        v_ci = v_i[..., :3] + cross(v_i[..., 3:], arm_i)
        v_cj = v_j[..., :3] + cross(v_j[..., 3:], arm_j)
        v_rel = v_ci - v_cj
        vn = (v_rel * n).sum(dim=-1)
        fn_val = (k_bc * pen - c_bc * vn).clamp_min(0.0)
        active = geom_ok & (fn_val > 0.0)
        if not bool(active.any().item()):
            return None

        fn_act = torch.where(active, fn_val, torch.zeros_like(fn_val))
        self.last_body_col_force.index_add_(1, self._bc_i, fn_act)
        self.last_body_col_force.index_add_(1, self._bc_j, fn_act)

        vt = v_rel - vn[..., None] * n
        vt_mag = torch.linalg.vector_norm(vt, dim=-1)
        v_reg = 0.015
        th = torch.tanh(vt_mag / v_reg)
        inv_vt = torch.where(
            vt_mag > 1e-9,
            th / vt_mag.clamp_min(1e-9),
            torch.full_like(vt_mag, 1.0 / v_reg),
        )
        f_fric = -(mu_bc * fn_val * inv_vt)[..., None] * vt
        f_tot = torch.where(active[..., None], fn_val[..., None] * n + f_fric, torch.zeros_like(vt))
        w_i = torch.cat((f_tot, cross(arm_i, f_tot)), dim=-1)    # (B, M, 6)
        w_j = torch.cat((-f_tot, cross(arm_j, -f_tot)), dim=-1)

        free_i = self._bc_free_i[None, :, None]
        free_j = self._bc_free_j[None, :, None]
        if not self.implicit_contact:
            f_ext.index_add_(1, self._bc_i, free_i * w_i)
            f_ext.index_add_(1, self._bc_j, free_j * w_j)
            return None

        ct = (mu_bc * fn_val / v_reg) * (1.0 - th * th).clamp_min(0.0)
        n_outer = n[..., :, None] * n[..., None, :]              # (B, M, 3, 3)
        eye3 = torch.eye(3, device=self.device, dtype=self.dtype)[None, None]
        k_lin = torch.where(
            active[..., None, None],
            (k_bc * h * h + c_bc * h) * n_outer + (ct * h)[..., None, None] * (eye3 - n_outer),
            torch.zeros_like(n_outer),
        )

        B, M = k_lin.shape[:2]
        k_ii, k_jj, k_ij, k_ji = self._assemble_pos_12x12(
            arm_i.reshape(B * M, 3),
            arm_j.reshape(B * M, 3),
            k_lin.reshape(B * M, 3, 3),
        )
        k_ii = k_ii.reshape(B, M, 6, 6)
        k_jj = k_jj.reshape(B, M, 6, 6)
        k_ij = k_ij.reshape(B, M, 6, 6)
        k_ji = k_ji.reshape(B, M, 6, 6)

        w_i_eff = free_i * (w_i + (k_ii @ v_i[..., None] + k_ij @ v_j[..., None])[..., 0] * inv_dt)
        w_j_eff = free_j * (w_j + (k_ji @ v_i[..., None] + k_jj @ v_j[..., None])[..., 0] * inv_dt)
        f_ext.index_add_(1, self._bc_i, w_i_eff)
        f_ext.index_add_(1, self._bc_j, w_j_eff)
        plate_K_con.index_add_(1, self._bc_i, free_i[..., None] * k_ii)
        plate_K_con.index_add_(1, self._bc_j, free_j[..., None] * k_jj)
        if not bool(self._bc_both_free.any().item()):
            return None
        bf = self._bc_both_free
        return (self._bc_i[bf], self._bc_j[bf], k_ij[:, bf], k_ji[:, bf])

    def step(self, targets: torch.Tensor | None = None, steps: int = 1) -> None:
        """Advance batched rigid-flexible physics by ``steps`` implicit FP64 substeps."""
        if targets is not None:
            tgt = torch.as_tensor(targets, device=self.device, dtype=self.dtype)
            if tgt.ndim == 1:
                tgt = tgt[None].expand(self.batch, -1)
            self.act_target.copy_(tgt)
        for _ in range(int(steps)):
            self._substep()

    def _substep(self) -> None:
        h = self.dt
        B = self.batch
        f_ext = torch.zeros_like(self.v)
        self.last_body_col_force.zero_()
        self._accumulate_tendons(f_ext, h)
        joint_imp_blocks = self._accumulate_joints(f_ext, h)
        plate_K_con = self._accumulate_site_contacts(f_ext, h)
        bc_imp_blocks = self._accumulate_body_collisions(f_ext, plate_K_con, h)

        rhs = h * f_ext
        # Rigid body inertia RHS + world-rotated inertia & gyroscopic torque when enabled
        P = self.P
        P6 = 6 * P
        globalA = torch.zeros((B, P6, P6), device=self.device, dtype=self.dtype)
        vg_b = self.v[:, :P] + h * self.gravity[:, :P]
        if self.world_fixed_inertia:
            rhs[:, :P] = rhs[:, :P] + (self.body_mass @ vg_b[..., None])[..., 0]
            for p in range(P):
                ra_p = float(self.body_rayleigh_alpha_vec[p].item())
                globalA[:, 6 * p : 6 * p + 6, 6 * p : 6 * p + 6] = (
                    (1.0 + h * ra_p) * self.body_mass[:, p] + plate_K_con[:, p]
                )
        else:
            q_b = self.x[:, :P, 3:]
            w_b = self.v[:, :P, 3:]
            R_b = quat_to_mat(q_b)  # (B, P, 3, 3)
            m_eff = self.body_mass[:, :, 0, 0]  # (B, P), honors per-env DR mass scaling
            m0 = self._body_mass_s[None]
            m_scale = torch.where(m0 > 1e-12, m_eff / m0.clamp_min(1e-12), torch.ones_like(m_eff))
            I_w = (R_b @ self._body_inert_loc[None] @ R_b.transpose(-1, -2)) * m_scale[..., None, None]  # (B, P, 3, 3)
            eye3 = torch.eye(3, device=self.device, dtype=self.dtype)[None, None]
            m_s = m_eff[:, :, None, None]
            pm_w = torch.zeros((B, P, 6, 6), device=self.device, dtype=self.dtype)
            pm_w[..., :3, :3] = m_s * eye3
            pm_w[..., 3:, 3:] = I_w
            gyro_ang = cross(w_b, (I_w @ w_b[..., None])[..., 0])
            if self._has_body_com:
                c_w = quat_rotate(q_b, self._body_com_loc[None].expand(B, P, 3))
                S_cw = skew(c_w)
                pm_w[..., :3, 3:] = -m_s * S_cw
                pm_w[..., 3:, :3] = m_s * S_cw
                pm_w[..., 3:, 3:] = I_w - m_s * (S_cw @ S_cw)
                c_cross = cross(w_b, c_w)
                gyro_lin = m_s[..., 0] * cross(w_b, c_cross)
                gyro_ang = gyro_ang + m_s[..., 0] * cross(c_w, cross(w_b, c_cross))
                rhs[:, :P, :3] = rhs[:, :P, :3] - h * gyro_lin
            rhs[:, :P, 3:] = rhs[:, :P, 3:] - h * gyro_ang
            rhs[:, :P] = rhs[:, :P] + (pm_w @ vg_b[..., None])[..., 0]
            for p in range(P):
                ra_p = float(self.body_rayleigh_alpha_vec[p].item())
                globalA[:, 6 * p : 6 * p + 6, 6 * p : 6 * p + 6] = (
                    (1.0 + h * ra_p) * pm_w[:, p] + plate_K_con[:, p]
                )

        # Beam interior node contacts (SDF + optional Py-DiSMech C2 self-contact)
        f_int_con, K_int_con = self._beam_node_contacts(h)
        if self.D > P:
            rhs[:, P:, :3] = rhs[:, P:, :3] + h * f_int_con

        # Assemble per-bucket beam elastic forces, K, M, and A
        bucket_A: list[torch.Tensor] = []
        bs_w = self._beam_stiff_scale[:, None, None, None]
        bs_m = self._beam_stiff_scale[:, None, None, None, None]
        for bkt in self.buckets:
            u, T = self._bucket_frames(bkt)
            Tt = T.transpose(-1, -2)
            elastic_e = -(Tt @ (bkt.K @ (u - bkt.rest_local)[..., None]))[..., 0] * bs_w
            K_w = (Tt @ bkt.K @ T) * bs_m
            M_w = Tt @ bkt.M @ T
            vg_e = (self.v + h * self.gravity)[:, bkt.edges].reshape(B, bkt.S, bkt.E, 12)
            rhs_e = (M_w @ vg_e[..., None])[..., 0] + h * elastic_e
            rhs.index_add_(1, bkt.edges.reshape(-1), rhs_e.reshape(B, -1, 6))
            ra = bkt.rayleigh_alpha[None, :, None, None, None]
            rb = bkt.rayleigh_beta[None, :, None, None, None]
            A_b = (1.0 + h * ra) * M_w + (h * rb + h * h) * K_w
            bucket_A.append(A_b)

        globalr = rhs[:, :P].reshape(B, P6).clone()

        for a_id, b_id, K_aa, K_bb, K_ab, K_ba in joint_imp_blocks:
            sa, sb = 6 * a_id, 6 * b_id
            globalA[:, sa:sa + 6, sa:sa + 6] = globalA[:, sa:sa + 6, sa:sa + 6] + K_aa
            globalA[:, sb:sb + 6, sb:sb + 6] = globalA[:, sb:sb + 6, sb:sb + 6] + K_bb
            globalA[:, sa:sa + 6, sb:sb + 6] = globalA[:, sa:sa + 6, sb:sb + 6] + K_ab
            globalA[:, sb:sb + 6, sa:sa + 6] = globalA[:, sb:sb + 6, sa:sa + 6] + K_ba

        if bc_imp_blocks is not None:
            bi_f, bj_f, k_ij_f, k_ji_f = bc_imp_blocks
            rng6 = torch.arange(6, device=self.device)
            di = bi_f[:, None] * 6 + rng6[None, :]
            dj = bj_f[:, None] * 6 + rng6[None, :]
            scat_ij = (di[:, :, None] * P6 + dj[:, None, :]).reshape(-1)
            scat_ji = (dj[:, :, None] * P6 + di[:, None, :]).reshape(-1)
            g_flat = globalA.reshape(B, P6 * P6)
            g_flat.index_add_(1, scat_ij, k_ij_f.reshape(B, -1))
            g_flat.index_add_(1, scat_ji, k_ji_f.reshape(B, -1))

        # CondensedBundleRom contributions
        for rom in self.rom_bundles:
            endA_rom, ra_rom, rb_rom = rom.eval_and_assemble(
                self.x, self.v, self.gravity, self.world,
                self._mat_lkn, self._mat_mu_scale, h, self.implicit_contact,
                beam_stiffness_scale=self._beam_stiff_scale,
            )
            sa, sb = 6 * rom.body_a, 6 * rom.body_b
            globalA[:, sa:sa + 6, sa:sa + 6] = globalA[:, sa:sa + 6, sa:sa + 6] + endA_rom[:, :6, :6]
            globalA[:, sb:sb + 6, sb:sb + 6] = globalA[:, sb:sb + 6, sb:sb + 6] + endA_rom[:, 6:, 6:]
            globalA[:, sa:sa + 6, sb:sb + 6] = globalA[:, sa:sa + 6, sb:sb + 6] + endA_rom[:, :6, 6:]
            globalA[:, sb:sb + 6, sa:sa + 6] = globalA[:, sb:sb + 6, sa:sa + 6] + endA_rom[:, 6:, :6]
            globalr[:, sa:sa + 6] = globalr[:, sa:sa + 6] + ra_rom
            globalr[:, sb:sb + 6] = globalr[:, sb:sb + 6] + rb_rom

        # Stage 1: Eliminate beam interior nodes via batched 6x6 Block-Thomas
        elim_cache = []
        for bkt, A_b in zip(self.buckets, bucket_A):
            z, endA, endr = self._eliminate_bucket(bkt, A_b, rhs, K_int_con)
            elim_cache.append((bkt, z))
            if not bkt.is_cantilever:
                dofs = torch.stack((bkt.body_a, bkt.body_b), dim=-1)[..., None] * 6 + torch.arange(
                    6, device=self.device
                )
                dofs = dofs.reshape(bkt.S, 12)
                scat_m = (dofs[:, :, None] * P6 + dofs[:, None, :]).reshape(-1)
                globalA.reshape(B, P6 * P6).index_add_(1, scat_m, endA.reshape(B, -1))
                globalr.index_add_(1, dofs.reshape(-1), endr.reshape(B, -1))
            else:
                dofs = bkt.body_a[:, None] * 6 + torch.arange(6, device=self.device)[None, :]
                scat_m = (dofs[:, :, None] * P6 + dofs[:, None, :]).reshape(-1)
                globalA.reshape(B, P6 * P6).index_add_(1, scat_m, endA.reshape(B, -1))
                globalr.index_add_(1, dofs.reshape(-1), endr.reshape(B, -1))

        # Stage 2: Adaptive Rigid Schur Solve (respecting Dirichlet fixed bodies)
        vp = torch.zeros((B, P6), device=self.device, dtype=self.dtype)
        if self.n_free > 0:
            if self.route == 'block_diagonal_pairs' and self._pair_dofs is not None and bc_imp_blocks is None:
                pdofs = self._pair_dofs  # (n_pairs, 12)
                n_pairs = pdofs.shape[0]
                local = globalA[:, pdofs[:, :, None], pdofs[:, None, :]].reshape(B * n_pairs, 12, 12)
                r_loc = globalr[:, pdofs].reshape(B * n_pairs, 12, 1)
                sol_p, info = torch.linalg.solve_ex(local, r_loc, check_errors=False)
                self.failed_mask.logical_or_((info.reshape(B, n_pairs) != 0).any(dim=1))
                vp.scatter_(1, pdofs.reshape(1, -1).expand(B, -1), sol_p.reshape(B, P6))
            else:
                idx = self.free_dof_ids
                A_ff = globalA[:, idx][:, :, idx]
                r_ff = globalr[:, idx, None]
                sol_f, info = torch.linalg.solve_ex(A_ff, r_ff, check_errors=False)
                self.failed_mask.logical_or_(info != 0)
                vp[:, idx] = sol_f[..., 0]

        # Stage 3: Back-substitute rigid velocities to beam interior nodes + SO(3) exponential update
        vnew = torch.zeros_like(self.v)
        vnew[:, :P] = vp.reshape(B, P, 6)
        for bkt, z in elim_cache:
            if bkt.interior_nodes.numel() == 0:
                continue
            if not bkt.is_cantilever:
                dofs = (
                    torch.stack((bkt.body_a, bkt.body_b), dim=-1)[..., None] * 6
                    + torch.arange(6, device=self.device)
                ).reshape(bkt.S, 12)
                vp_end = vp[:, dofs][..., None, :, None]
            else:
                dofs = bkt.body_a[:, None] * 6 + torch.arange(6, device=self.device)[None, :]
                vp_end = vp[:, dofs][..., None, :, None]
            vi = z[..., 0] - (z[..., 1:] @ vp_end)[..., 0]
            vnew[:, bkt.interior_nodes] = vi

        if self.fixed_mask.any():
            vnew[:, :P] = torch.where(self.fixed_mask[None, :, None], torch.zeros_like(vnew[:, :P]), vnew[:, :P])

        non_fin = ~(torch.isfinite(vnew).all(dim=(1, 2)) & torch.isfinite(self.x).all(dim=(1, 2)))
        if non_fin.any():
            self.failed_mask.logical_or_(non_fin)
        self.failed.fill_(bool(self.failed_mask.any().item()))

        self.v.copy_(vnew)
        self.x[..., :3].add_(h * vnew[..., :3])
        self.x[..., 3:].copy_(quat_exp_step(self.x[..., 3:], vnew[..., 3:], h))
        if self.fixed_mask.any():
            self.x[:, :P] = torch.where(
                self.fixed_mask[None, :, None], self.rest[:, :P], self.x[:, :P]
            )


FlexGraphSolver = GraphSchurSolver
