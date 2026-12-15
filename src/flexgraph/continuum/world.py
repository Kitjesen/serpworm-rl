"""Newton-Style Unified Multi-Physics World (`MultiPhysicsWorld`).

Composes an articulated rigid-flexible ``FlexGraphGpuSolver`` robot with any combination
of GPU continuum solvers (``SoftTetGpuSolver``, ``ClothShellGpuSolver``,
``GranularDemGpuSolver``, ``MlsMpmSoilGpuSolver``) sharing a single ``ComposableSDFWorld``,
with exact Newton's 3rd law two-way impulse exchange at every coupling substep.
"""
from __future__ import annotations

from typing import Any, Sequence

import torch

from flexgraph.continuum.granular_gpu import GranularDemGpuSolver, MlsMpmSoilGpuSolver
from flexgraph.continuum.soft_fem_gpu import ClothShellGpuSolver, SoftTetGpuSolver
from flexgraph.gpu_nvrtc import FlexGraphGpuSolver
from flexgraph.math3d import quat_rotate, quat_to_mat
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF

__all__ = ['MultiPhysicsWorld']


class MultiPhysicsWorld:
    """Unified multi-physics coordinator with exact Newton's 3rd law two-way coupling.

    Orchestrates:
      * Optional articulated rigid + flexible beam/tendon robot (``FlexGraphGpuSolver``)
      * Zero or more 3D Stable Neo-Hookean tetrahedral FEM soft bodies (``SoftTetGpuSolver``)
      * Zero or more 2D thin-shell / cloth sheets (``ClothShellGpuSolver``)
      * Optional 3D Spatial-Hash DEM granular solver (``GranularDemGpuSolver``)
      * Optional 3D Drucker-Prager MLS-MPM soil/sand solver (``MlsMpmSoilGpuSolver``)
    """

    def __init__(
        self,
        world: ComposableSDFWorld | None = None,
        *,
        robot: FlexGraphGpuSolver | None = None,
        soft_bodies: Sequence[SoftTetGpuSolver] = (),
        cloths: Sequence[ClothShellGpuSolver] = (),
        dem: GranularDemGpuSolver | None = None,
        mpm: MlsMpmSoilGpuSolver | None = None,
        soft_body: SoftTetGpuSolver | None = None,
        cloth: ClothShellGpuSolver | None = None,
        body_mu: float = 0.65,
        body_restitution: float = 0.0,
        body_k: float | None = None,
        body_c: float | None = None,
        include_contact_site_colliders: bool = True,
        body_radii_override: torch.Tensor | Sequence[float] | None = None,
    ):
        self.robot: FlexGraphGpuSolver | None = robot
        sb_list = list(soft_bodies)
        if soft_body is not None:
            sb_list.append(soft_body)
        self.soft_bodies: list[SoftTetGpuSolver] = sb_list

        cl_list = list(cloths)
        if cloth is not None:
            cl_list.append(cloth)
        self.cloths: list[ClothShellGpuSolver] = cl_list
        self.dem: GranularDemGpuSolver | None = dem
        self.mpm: MlsMpmSoilGpuSolver | None = mpm

        if world is not None:
            self.world = world
        elif robot is not None:
            self.world = robot.world
        elif self.soft_bodies:
            self.world = self.soft_bodies[0].world
        elif self.cloths:
            self.world = self.cloths[0].world
        elif self.dem is not None:
            self.world = self.dem.world
        elif self.mpm is not None:
            self.world = self.mpm.world
        else:
            self.world = ComposableSDFWorld(primitives=[HeightFieldSDF()])

        self.body_mu = float(body_mu)
        self.body_restitution = float(body_restitution)
        self.body_k = float(body_k) if body_k is not None else None
        self.body_c = float(body_c) if body_c is not None else None
        self.include_contact_site_colliders = bool(include_contact_site_colliders)

        # Validate consistent batch size across all attached solvers
        solvers: list[Any] = []
        if self.robot is not None:
            solvers.append(self.robot)
        solvers.extend(self.soft_bodies)
        solvers.extend(self.cloths)
        if self.dem is not None:
            solvers.append(self.dem)
        if self.mpm is not None:
            solvers.append(self.mpm)
        if not solvers:
            raise ValueError('MultiPhysicsWorld requires at least one solver')

        batches = {int(s.batch) for s in solvers}
        if len(batches) != 1:
            raise ValueError(f'All coupled solvers must share the same batch size, got {sorted(batches)}')
        self.batch = int(solvers[0].batch)
        self.device = solvers[0].device

        self._body_radii: torch.Tensor | None = None
        self._site_owners: torch.Tensor | None = None
        self._site_local_pos: torch.Tensor | None = None
        self._site_radii: torch.Tensor | None = None
        self.last_body_wrench: torch.Tensor | None = None

        if self.robot is not None:
            P = self.robot.P
            r_dev = self.robot.device
            r_dt = self.robot.dtype
            if body_radii_override is not None:
                rad = torch.as_tensor(body_radii_override, device=r_dev, dtype=r_dt).reshape(P)
            else:
                rad = torch.tensor(
                    [float(b.collision_radius_m) for b in self.robot.graph.bodies],
                    device=r_dev,
                    dtype=r_dt,
                )
            self._body_radii = rad.contiguous()
            self.last_body_wrench = torch.zeros((self.batch, P, 6), device=r_dev, dtype=r_dt)

            # Collect offset contact sites (e.g. foot pads, wheels) as zero-length rigid-attached capsules
            if self.include_contact_site_colliders and self.robot.graph.contact_sites:
                owners: list[int] = []
                lpos: list[tuple[float, float, float]] = []
                srads: list[float] = []
                for site in self.robot.graph.contact_sites:
                    if getattr(site, 'attachment_kind', 'rigid_body') != 'rigid_body':
                        continue
                    ob = int(site.owner_body)
                    if ob < 0 or ob >= P:
                        continue
                    lp = tuple(float(v) for v in site.local_pos)
                    sr = float(site.radius_m)
                    if sr <= 0.0:
                        continue
                    # Skip sites co-located with body center when body sphere is at least as large
                    if (lp[0] * lp[0] + lp[1] * lp[1] + lp[2] * lp[2]) < 1e-10 and sr <= float(rad[ob].item()):
                        continue
                    owners.append(ob)
                    lpos.append(lp)
                    srads.append(sr)
                if owners:
                    self._site_owners = torch.tensor(owners, device=r_dev, dtype=torch.int32)
                    self._site_local_pos = torch.tensor(lpos, device=r_dev, dtype=r_dt)
                    self._site_radii = torch.tensor(srads, device=r_dev, dtype=r_dt)

    def _continuum_solvers(self) -> list[Any]:
        out: list[Any] = []
        out.extend(self.soft_bodies)
        out.extend(self.cloths)
        if self.dem is not None:
            out.append(self.dem)
        if self.mpm is not None:
            out.append(self.mpm)
        return out

    def _extract_robot_colliders(
        self,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ]:
        assert self.robot is not None and self._body_radii is not None
        P = self.robot.P
        bx = self.robot.x[:, :P, :3].contiguous()
        bq = self.robot.x[:, :P, 3:7].contiguous()
        bv = self.robot.v[:, :P, :6].contiguous()
        bm = self.robot.body_mass[:, :P, 0, 0].clone()
        # Fixed bodies have zero inverse mass (encoded as mass = 0.0 in eval_rigid_contact_impulse)
        if self.robot.fixed_mask.any():
            bm = torch.where(self.robot.fixed_mask[None, :], torch.zeros_like(bm), bm)
        bm = bm.contiguous()

        capsules = None
        if self._site_owners is not None and self._site_local_pos is not None and self._site_radii is not None:
            owners_l = self._site_owners.long()
            ox = bx[:, owners_l, :]  # (B, Ns, 3)
            oq = bq[:, owners_l, :]  # (B, Ns, 4)
            lp = self._site_local_pos[None, :, :].expand(self.batch, -1, -1)
            site_world = ox + quat_rotate(oq, lp)
            capsules = (site_world, site_world, self._site_radii, self._site_owners)

        return bx, bv, self._body_radii, bm, capsules

    def _compute_world_inertia(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute ``(I_world [B, P, 3, 3], I_safe [B, P, 3, 3], free_mask [1, P, 1])``."""
        assert self.robot is not None
        P = self.robot.P
        free_mask = (~self.robot.fixed_mask)[None, :, None].to(dtype=self.robot.dtype)
        I_body = self.robot.body_mass[:, :P, 3:6, 3:6]
        if self.robot.world_fixed_inertia:
            I_world = I_body
        else:
            R = quat_to_mat(self.robot.x[:, :P, 3:7])
            I_world = R @ I_body @ R.transpose(-1, -2)
        eye3 = torch.eye(3, device=self.robot.device, dtype=self.robot.dtype)
        I_safe = I_world + (1.0 - free_mask[..., None]) * eye3
        return I_world, I_safe, free_mask

    def _extract_robot_orient_and_inv_inertia(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return robot body orientations ``[B, P, 4]`` (xyzw) and world inverse inertia ``[B, P, 3, 3]``."""
        assert self.robot is not None
        P = self.robot.P
        bq = self.robot.x[:, :P, 3:7].contiguous()
        _, I_safe, free_mask = self._compute_world_inertia()
        b_inv_I = (torch.linalg.inv(I_safe) * free_mask[..., None]).contiguous()
        return bq, b_inv_I

    def _apply_wrench_to_robot(self, wrench: torch.Tensor, dt_c: float) -> None:
        """Apply exact Newton's 3rd law impulse ``dt_c * wrench`` directly onto free robot bodies."""
        assert self.robot is not None
        P = self.robot.P
        _, I_safe, free_mask = self._compute_world_inertia()

        # Linear velocity impulse: dV = (dt_c / m) * F
        mass = self.robot.body_mass[:, :P, 0, 0].clamp_min(1e-12)  # (B, P)
        dv_lin = (dt_c * wrench[..., :3] / mass[..., None]) * free_mask

        # Angular velocity impulse: dOmega = I_world^{-1} * (dt_c * tau)
        ang_imp = (dt_c * wrench[..., 3:6]) * free_mask
        d_omega = torch.linalg.solve(I_safe, ang_imp[..., None]).squeeze(-1) * free_mask

        # In-place update into zero-copy view of FlexGraphGpuSolver._v_soa
        self.robot.v[:, :P, :3].add_(dv_lin)
        self.robot.v[:, :P, 3:6].add_(d_omega)

    def reset(self) -> None:
        if self.robot is not None:
            self.robot.reset()
        for s in self._continuum_solvers():
            s.reset()
        if self.last_body_wrench is not None:
            self.last_body_wrench.zero_()

    def step(
        self,
        dt: float | None = None,
        *,
        targets: torch.Tensor | None = None,
        coupling_substeps: int | None = None,
        soft_substeps: int | None = None,
        cloth_substeps: int | None = None,
        dem_substeps: int | None = None,
        mpm_substeps: int | None = None,
    ) -> torch.Tensor | None:
        """Advance all coupled solvers by ``dt`` with exact action-reaction impulse transfer.

        Returns the time-averaged reaction wrench ``[B, P, 6]`` on the robot's rigid bodies
        (or ``None`` when no ``robot`` is attached).
        """
        if dt is None:
            if self.robot is not None:
                dt_tot = float(self.robot.dt)
            else:
                dt_tot = float(self._continuum_solvers()[0].dt)
        else:
            dt_tot = float(dt)
        if dt_tot <= 0.0:
            if self.robot is not None:
                return torch.zeros(
                    (self.batch, self.robot.P, 6),
                    device=self.robot.device,
                    dtype=self.robot.dtype,
                )
            return None

        if coupling_substeps is None:
            if self.robot is not None:
                n_coup = max(1, int(round(dt_tot / max(self.robot.dt, 1e-9))))
            else:
                n_coup = 1
        else:
            n_coup = max(1, int(coupling_substeps))

        dt_c = dt_tot / float(n_coup)
        robot_sub = (
            max(1, int(round(dt_c / max(self.robot.dt, 1e-9))))
            if self.robot is not None
            else 0
        )

        wrench_accum: torch.Tensor | None = None
        if self.robot is not None:
            wrench_accum = torch.zeros(
                (self.batch, self.robot.P, 6),
                device=self.robot.device,
                dtype=self.robot.dtype,
            )

        need_orient_inertia = bool(self.soft_bodies or self.cloths)
        for _ in range(n_coup):
            if self.robot is not None:
                bx, bv, br, bm, caps = self._extract_robot_colliders()
                if need_orient_inertia:
                    bq, b_inv_I = self._extract_robot_orient_and_inv_inertia()
                else:
                    bq = b_inv_I = None
                wrench_c = torch.zeros_like(wrench_accum)
            else:
                bx = bv = br = bm = caps = bq = b_inv_I = None
                wrench_c = None

            for sb in self.soft_bodies:
                ns = soft_substeps if soft_substeps is not None else max(1, int(round(sb.substeps * dt_c / max(sb.dt, 1e-9))))
                w = sb.step(
                    dt=dt_c,
                    substeps=ns,
                    body_x=bx,
                    body_q=bq,
                    body_v=bv,
                    body_radii=br,
                    body_mass=bm,
                    body_inv_inertia=b_inv_I,
                    capsules=caps,
                    body_mu=self.body_mu,
                    body_restitution=self.body_restitution,
                    body_k=self.body_k,
                    body_c=self.body_c,
                )
                if w is not None and wrench_c is not None:
                    wrench_c.add_(w.to(dtype=wrench_c.dtype))

            for cl in self.cloths:
                ns = cloth_substeps if cloth_substeps is not None else max(1, int(round(cl.substeps * dt_c / max(cl.dt, 1e-9))))
                w = cl.step(
                    dt=dt_c,
                    substeps=ns,
                    body_x=bx,
                    body_q=bq,
                    body_v=bv,
                    body_radii=br,
                    body_mass=bm,
                    body_inv_inertia=b_inv_I,
                    capsules=caps,
                    body_mu=self.body_mu,
                    body_restitution=self.body_restitution,
                    body_k=self.body_k,
                    body_c=self.body_c,
                )
                if w is not None and wrench_c is not None:
                    wrench_c.add_(w.to(dtype=wrench_c.dtype))

            if self.dem is not None:
                ns = dem_substeps if dem_substeps is not None else max(1, int(round(self.dem.substeps * dt_c / max(self.dem.dt, 1e-9))))
                w = self.dem.step(
                    dt=dt_c,
                    substeps=ns,
                    body_x=bx,
                    body_v=bv,
                    body_radii=br,
                    body_mass=bm,
                    capsules=caps,
                    body_mu=self.body_mu,
                    body_restitution=self.body_restitution,
                    body_k=self.body_k,
                    body_c=self.body_c,
                )
                if w is not None and wrench_c is not None:
                    wrench_c.add_(w.to(dtype=wrench_c.dtype))

            if self.mpm is not None:
                ns = mpm_substeps if mpm_substeps is not None else max(1, int(round(self.mpm.substeps * dt_c / max(self.mpm.dt, 1e-9))))
                w = self.mpm.step(
                    dt=dt_c,
                    substeps=ns,
                    body_x=bx,
                    body_v=bv,
                    body_radii=br,
                    body_mass=bm,
                    capsules=caps,
                    body_mu=self.body_mu,
                    body_restitution=self.body_restitution,
                    body_k=self.body_k,
                    body_c=self.body_c,
                )
                if w is not None and wrench_c is not None:
                    wrench_c.add_(w.to(dtype=wrench_c.dtype))

            if self.robot is not None and wrench_c is not None and wrench_accum is not None:
                self._apply_wrench_to_robot(wrench_c, dt_c)
                wrench_accum.add_(wrench_c)
                self.robot.step(targets=targets, steps=robot_sub)

        if wrench_accum is not None:
            wrench_accum.div_(float(n_coup))
            self.last_body_wrench = wrench_accum
        return wrench_accum

    def total_linear_momentum(self) -> torch.Tensor:
        """Total linear momentum ``[B, 3]`` (FP64) across robot free bodies and all continuum solvers."""
        p_tot = torch.zeros((self.batch, 3), device=self.device, dtype=torch.float64)
        if self.robot is not None:
            P = self.robot.P
            free_m = (~self.robot.fixed_mask)[None, :, None].to(dtype=torch.float64)
            m = self.robot.body_mass[:, :P, 0, 0].to(dtype=torch.float64)
            v = self.robot.v[:, :P, :3].to(dtype=torch.float64)
            p_tot.add_((m[..., None] * v * free_m).sum(dim=1))
        for s in self._continuum_solvers():
            p_tot.add_(s.linear_momentum().to(dtype=torch.float64))
        return p_tot

    def total_angular_momentum(self) -> torch.Tensor:
        """Total angular momentum about origin ``[B, 3]`` (FP64) across robot free bodies and continuum solvers."""
        L_tot = torch.zeros((self.batch, 3), device=self.device, dtype=torch.float64)
        if self.robot is not None:
            P = self.robot.P
            free_m = (~self.robot.fixed_mask)[None, :, None].to(dtype=torch.float64)
            m = self.robot.body_mass[:, :P, 0, 0].to(dtype=torch.float64)
            bx = self.robot.x[:, :P, :3].to(dtype=torch.float64)
            bv = self.robot.v[:, :P, :3].to(dtype=torch.float64)
            bw = self.robot.v[:, :P, 3:6].to(dtype=torch.float64)
            I_world, _, _ = self._compute_world_inertia()
            Iw64 = I_world.to(dtype=torch.float64)
            L_orb = torch.linalg.cross(bx, m[..., None] * bv, dim=-1)
            L_spin = (Iw64 @ bw[..., None]).squeeze(-1)
            L_tot.add_(((L_orb + L_spin) * free_m).sum(dim=1))
        for s in self._continuum_solvers():
            if hasattr(s, 'angular_momentum'):
                L_tot.add_(s.angular_momentum().to(dtype=torch.float64))
        return L_tot

    def check_finite(self) -> bool:
        if self.robot is not None:
            if bool(self.robot.failed.item()):
                return False
            if not (torch.isfinite(self.robot.x).all().item() and torch.isfinite(self.robot.v).all().item()):
                return False
        for s in self._continuum_solvers():
            if not s.check_finite():
                return False
        return True
