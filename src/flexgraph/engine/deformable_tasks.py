"""Coupled Multi-Physics Deformable Robotics Tasks on Unified GPU Runtime.

Provides three live, physically coupled robot + deformable continuum tasks built on
``UnifiedGpuWorld``, ``SoftTetGpuSolver``, ``ClothShellGpuSolver``, and
``MlsMpmSoilGpuSolver`` — all zero-host-sync on the steady step path, batched on GPU,
and exposing live zero-copy render tensors for deformable PBR visualization:

  * **Task A (``FrankaSoftGraspTask``)**: Franka Panda (``<mimic>`` parallel gripper)
    squeezing & lifting a deformable 3D Stable Neo-Hookean tetrahedral sponge off a
    tabletop via exact two-way OBB finger-pad coupling.
  * **Task B (``FrankaClothLiftTask``)**: Franka Panda pinching & lifting a deformable
    3D cloth sheet (``ClothShellGpuSolver``) off a tabletop purely through frictional
    two-way OBB pad contact (zero artificial vertex pinning), producing natural
    catenary draping & folding.
  * **Task C (``Go2MpmSandWalkTask``)**: Unitree Go2 running the trained GPU trot policy
    (``runs/go2_fast/go2_fast_policy.pt``) across a deformable 3D Drucker-Prager
    granular sand bed (``MlsMpmSoilGpuSolver``), leaving permanent sunken footprints
    measured directly from the GPU MPM surface heightfield.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from flexgraph.assets_zoo import load_zoo_robot
from flexgraph.collision.shapes import BoxShape
from flexgraph.continuum.granular_gpu import MlsMpmSoilGpuSolver
from flexgraph.continuum.soft_fem_gpu import (
    ClothShellGpuSolver,
    SoftTetGpuSolver,
    make_cloth_grid,
    make_tet_box,
)
from flexgraph.engine.world import UnifiedGpuWorld, WorldBuilder
from flexgraph.featherstone import build_go2_rigid_quadruped_graph
from flexgraph.lab.fast_ppo import AsymmetricActorCritic
from flexgraph.math3d import quat_conj, quat_rotate
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF

__all__ = [
    'DeformableRenderState',
    'FrankaSoftGraspCfg',
    'FrankaSoftGraspTask',
    'FrankaClothLiftCfg',
    'FrankaClothLiftTask',
    'Go2MpmSandWalkCfg',
    'Go2MpmSandWalkTask',
    'load_go2_trot_policy',
]

_DEFAULT_GO2_POLICY_REL = Path('runs/go2_fast/go2_fast_policy.pt')


# ---------------------------------------------------------------------------
# Shared Zero-Copy Render View & Robot COM/OBB Helpers (Zero Host Sync)
# ---------------------------------------------------------------------------
@dataclass
class DeformableRenderState:
    """Zero-copy GPU state view consumed by deformable PBR / 3DGS renderers."""

    kind: str  # 'soft_tet' | 'cloth' | 'mpm_sand'
    robot_x: torch.Tensor  # [B, N_bodies, 7] (xyz + xyzw)
    robot_q: torch.Tensor  # [B, N_q]
    surface_verts: torch.Tensor | None  # [B, V, 3]
    surface_faces: torch.Tensor | None  # [F, 3] int32
    particle_pos: torch.Tensor  # [B, N, 3]
    reaction_wrench: torch.Tensor  # [B, N_bodies, 6] world COM wrenches
    heightfield: torch.Tensor | None = None  # [B, nx, ny] (mpm_sand)
    heightfield_x: torch.Tensor | None = None  # [nx]
    heightfield_y: torch.Tensor | None = None  # [ny]


def _extract_robot_com_state(
    world: UnifiedGpuWorld,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(body_com_pos [B, N_b, 3], body_com_twist [B, N_b, 6])`` with zero host sync."""
    B = world.batch
    q_rb = world.x[:, :, 3:7]
    com_w = quat_rotate(q_rb, world._robot_com_local[None, :, :].expand(B, -1, -1))
    p_com = (world.x[:, :, :3] + com_w).contiguous()
    w_rb = world.v[:, :, 3:6]
    v_com = world.v[:, :, :3] + torch.linalg.cross(w_rb, com_w, dim=-1)
    bv = torch.cat((v_com, w_rb), dim=-1).contiguous()
    return p_com, bv


def _resolve_go2_policy_path(policy_path: str | Path | None) -> Path:
    if policy_path is not None:
        p = Path(policy_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f'Go2 policy checkpoint not found: {p}')
    candidates = (
        _DEFAULT_GO2_POLICY_REL,
        Path(__file__).resolve().parents[3] / _DEFAULT_GO2_POLICY_REL,
    )
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        f'Default Go2 policy checkpoint not found at {_DEFAULT_GO2_POLICY_REL}. '
        'Pass policy_path explicitly to Go2MpmSandWalkCfg.'
    )


def load_go2_trot_policy(
    policy_path: str | Path | None = None,
    *,
    device: str | torch.device = 'cuda',
) -> tuple[AsymmetricActorCritic, dict[str, Any]]:
    """Load the trained ``runs/go2_fast/go2_fast_policy.pt`` checkpoint into eval mode."""
    p = _resolve_go2_policy_path(policy_path)
    ckpt = torch.load(p, map_location=device, weights_only=False)
    cfg = ckpt.get('cfg', {})
    model = AsymmetricActorCritic(
        obs_dim=int(ckpt['obs_dim']),
        critic_obs_dim=int(ckpt['critic_obs_dim']),
        action_dim=int(ckpt['action_dim']),
        actor_hidden_dims=tuple(cfg.get('actor_hidden_dims', (512, 256, 128))),
        critic_hidden_dims=tuple(cfg.get('critic_hidden_dims', (512, 256, 128))),
        activation=str(cfg.get('activation', 'elu')),
        initial_std=float(cfg.get('initial_std', 0.8)),
        min_std=float(cfg.get('min_std', 0.12)),
        max_std=float(cfg.get('max_std', 1.5)),
        normalize_obs=bool(cfg.get('normalize_obs', True)),
        obs_clip=float(cfg.get('obs_clip', 10.0)),
    ).to(device)
    model.load_state_dict(ckpt['model'])
    model.eval()
    return model, ckpt


# ---------------------------------------------------------------------------
# Task A: Franka Panda Grasping & Lifting a 3D Soft Neo-Hookean Tet Sponge
# ---------------------------------------------------------------------------
@dataclass
class FrankaSoftGraspCfg:
    """Configuration for ``FrankaSoftGraspTask`` (Franka Panda + 3D SoftTet sponge)."""

    batch: int = 4
    dt: float = 0.002
    coupling_substeps: int = 2
    soft_substeps: int = 12
    pgs_iters: int = 36
    table_top_z: float = 0.488
    sponge_size: tuple[float, float, float] = (0.032, 0.052, 0.034)
    sponge_grid: tuple[int, int, int] = (4, 4, 4)
    sponge_center_xy: tuple[float, float] = (0.3069, 0.0)
    youngs_modulus: float = 1.0e4
    poisson_ratio: float = 0.25
    density: float = 450.0
    kelvin_beta: float = 0.0025
    rayleigh_alpha: float = 3.0
    vertex_radius: float = 0.0020
    finger_pad_half_extents: tuple[float, float, float] = (0.018, 0.0095, 0.018)
    finger_pad_local_pos: tuple[float, float, float] = (0.0, 0.0, 0.0258)
    contact_mu: float = 1.8
    finger_close_target: float = 0.0165
    lift_delta_q: float = 0.32
    wrench_force_clip: float = 80.0
    device: str = 'cuda'
    dtype: torch.dtype = torch.float32


class FrankaSoftGraspTask:
    """Franka Panda (``<mimic>`` gripper) squeezing & lifting a deformable 3D SoftTet sponge."""

    def __init__(self, cfg: FrankaSoftGraspCfg | None = None) -> None:
        self.cfg = cfg if cfg is not None else FrankaSoftGraspCfg()
        c = self.cfg
        self.device = torch.device(c.device)
        self.dtype = c.dtype
        self.batch = int(c.batch)

        franka = load_zoo_robot('franka_panda')
        table_hz = 0.020
        self.world = (
            WorldBuilder()
            .add_robot(franka)
            .add_rigid_object(
                BoxShape((0.22, 0.25, table_hz)),
                fixed=True,
                pose=(0.31, 0.0, c.table_top_z - table_hz),
                mu=0.8,
                name='table',
            )
            .set_sdf_world(None)
            .build(
                batch=self.batch,
                dt=c.dt,
                pgs_iters=c.pgs_iters,
                erp=0.25,
                device=self.device,
                dtype=self.dtype,
            )
        )

        sx, sy, sz = c.sponge_size
        cx, cy = c.sponge_center_xy
        cz = c.table_top_z + 0.5 * sz + c.vertex_radius
        verts, tets = make_tet_box(
            c.sponge_grid[0],
            c.sponge_grid[1],
            c.sponge_grid[2],
            size=(sx, sy, sz),
            center=(cx, cy, cz),
            dtype=torch.float64,
        )
        table_sdf = ComposableSDFWorld(
            primitives=[HeightFieldSDF(z_offset_m=c.table_top_z)],
            gravity_m_s2=(0.0, 0.0, -9.81),
        )
        dt_c = c.dt / float(max(1, c.coupling_substeps))
        self.soft = SoftTetGpuSolver(
            verts,
            tets,
            table_sdf,
            batch=self.batch,
            dt=dt_c,
            substeps=c.soft_substeps,
            youngs_modulus=c.youngs_modulus,
            poisson_ratio=c.poisson_ratio,
            density=c.density,
            kelvin_beta=c.kelvin_beta,
            rayleigh_alpha=c.rayleigh_alpha,
            sdf_k=6000.0,
            sdf_c=20.0,
            sdf_mu=0.65,
            vertex_radius=c.vertex_radius,
            device=self.device,
            dtype=self.dtype,
        )

        self.lf_idx = self.world.body_index('panda_leftfinger')
        self.rf_idx = self.world.body_index('panda_rightfinger')
        self.hand_idx = self.world.body_index('panda_hand')
        self._finger_idx_t = torch.tensor([self.lf_idx, self.rf_idx], device=self.device, dtype=torch.long)
        self._box_owner = torch.tensor([self.lf_idx, self.rf_idx], device=self.device, dtype=torch.int32)
        self._box_half = torch.tensor(
            [c.finger_pad_half_extents, c.finger_pad_half_extents],
            device=self.device,
            dtype=self.dtype,
        ).contiguous()
        self._pad_local = torch.tensor(c.finger_pad_local_pos, device=self.device, dtype=self.dtype).reshape(1, 1, 3)

        n_b = self.world.n_bodies
        self._zero_radii = torch.zeros((self.batch, n_b), device=self.device, dtype=self.dtype)
        # Use effective rigid-tree body mass so 15 g finger pads do not under-weight contact impulses
        base_m = self.world._all_body_mass[:, :n_b].clone()
        base_m[:, self.lf_idx].clamp_min_(0.25)
        base_m[:, self.rf_idx].clamp_min_(0.25)
        self._couple_mass = base_m.contiguous()
        self._wrench_buf = torch.zeros((self.batch, n_b, 6), device=self.device, dtype=self.dtype)
        self.last_wrench = torch.zeros((self.batch, n_b, 6), device=self.device, dtype=self.dtype)
        self._default_target = self.world.act_target.clone()

        # Rest reference measurements (pure GPU tensors)
        self._init_com_z = self.soft.x[:, :, 2].mean(dim=1).clone()
        self._init_width_y = (self.soft.x[:, :, 1].amax(dim=1) - self.soft.x[:, :, 1].amin(dim=1)).clone()
        # Also track central pinch-zone vertices directly between the finger pads
        rest_x = self.soft.rest_verts[:, 0]
        rest_z = self.soft.rest_verts[:, 2]
        pinch_sel = (rest_x - cx).abs() <= (0.65 * 0.5 * sx + 1e-4)
        pinch_sel = pinch_sel & ((rest_z - cz).abs() <= (0.65 * 0.5 * sz + 1e-4))
        self._pinch_idx = torch.nonzero(pinch_sel, as_tuple=False).reshape(-1)
        if self._pinch_idx.numel() < 2:
            self._pinch_idx = torch.arange(self.soft.V, device=self.device, dtype=torch.long)
        self._init_pinch_width_y = (
            self.soft.x[:, self._pinch_idx, 1].amax(dim=1) - self.soft.x[:, self._pinch_idx, 1].amin(dim=1)
        ).clone()
        self._min_pinched_width_y = self._init_width_y.clone()
        self._min_zone_width_y = self._init_pinch_width_y.clone()
        self._min_det_f_seen = torch.ones((self.batch,), device=self.device, dtype=self.dtype)
        self._peak_finger_fy = torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
        self._max_mimic_err = torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
        self.step_count = 0

    def reset(self) -> None:
        self.world.reset()
        self.soft.reset()
        self._wrench_buf.zero_()
        self.last_wrench.zero_()
        self._init_com_z.copy_(self.soft.x[:, :, 2].mean(dim=1))
        w0 = self.soft.x[:, :, 1].amax(dim=1) - self.soft.x[:, :, 1].amin(dim=1)
        wz0 = self.soft.x[:, self._pinch_idx, 1].amax(dim=1) - self.soft.x[:, self._pinch_idx, 1].amin(dim=1)
        self._init_width_y.copy_(w0)
        self._init_pinch_width_y.copy_(wz0)
        self._min_pinched_width_y.copy_(w0)
        self._min_zone_width_y.copy_(wz0)
        self._min_det_f_seen.fill_(1.0)
        self._peak_finger_fy.zero_()
        self._max_mimic_err.zero_()
        self.step_count = 0

    def reset_envs(self, env_mask: torch.Tensor | Sequence[bool] | None) -> None:
        """Zero-host-sync selective reset of environments where ``env_mask`` is True."""
        if env_mask is None:
            self.reset()
            return
        m = torch.as_tensor(env_mask, device=self.device, dtype=torch.bool).reshape(self.batch)
        self.world.reset_envs(m)
        self.soft.reset_envs(m)
        self._min_pinched_width_y.copy_(torch.where(m, self._init_width_y, self._min_pinched_width_y))
        self._min_zone_width_y.copy_(torch.where(m, self._init_pinch_width_y, self._min_zone_width_y))
        self._min_det_f_seen.copy_(torch.where(m, torch.ones_like(self._min_det_f_seen), self._min_det_f_seen))
        self._peak_finger_fy.masked_fill_(m, 0.0)
        self._max_mimic_err.masked_fill_(m, 0.0)

    def _finger_pad_boxes(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xf = self.world.x[:, self._finger_idx_t, :3]
        qf = self.world.x[:, self._finger_idx_t, 3:7].contiguous()
        pf = (xf + quat_rotate(qf, self._pad_local.expand(self.batch, 2, 3))).contiguous()
        return pf, qf, self._box_half, self._box_owner

    def step(
        self,
        targets: torch.Tensor | None = None,
        *,
        steps: int = 1,
        track_stats: bool = True,
    ) -> DeformableRenderState:
        """Advance coupled Franka + SoftTet sponge world by ``steps`` (zero host sync)."""
        c = self.cfg
        n_coup = max(1, int(c.coupling_substeps))
        dt_c = c.dt / float(n_coup)
        if targets is not None:
            self.world.set_act_targets(targets)

        clip_f = float(c.wrench_force_clip)
        for _ in range(int(steps)):
            self.last_wrench.zero_()
            for _ in range(n_coup):
                bx, bv = _extract_robot_com_state(self.world)
                boxes = self._finger_pad_boxes()
                self.soft.step(
                    dt=dt_c,
                    substeps=c.soft_substeps,
                    body_x=bx,
                    body_v=bv,
                    body_radii=self._zero_radii,
                    body_mass=self._couple_mass,
                    boxes=boxes,
                    body_mu=c.contact_mu,
                    body_restitution=0.0,
                    wrench_out=self._wrench_buf,
                )
                self.last_wrench.add_(self._wrench_buf, alpha=1.0 / float(n_coup))
                if clip_f > 0.0:
                    self.world.body_wrench_ext[:, :, :3].copy_(self._wrench_buf[:, :, :3].clamp(-clip_f, clip_f))
                    self.world.body_wrench_ext[:, :, 3:6].copy_(
                        self._wrench_buf[:, :, 3:6].clamp(-0.25 * clip_f, 0.25 * clip_f)
                    )
                else:
                    self.world.body_wrench_ext.copy_(self._wrench_buf)
                self.world.step(steps=1, dt=dt_c, use_external_forces=True)

            self.step_count += 1
            if track_stats:
                cur_w = self.soft.x[:, :, 1].amax(dim=1) - self.soft.x[:, :, 1].amin(dim=1)
                cur_zw = (
                    self.soft.x[:, self._pinch_idx, 1].amax(dim=1)
                    - self.soft.x[:, self._pinch_idx, 1].amin(dim=1)
                )
                self._min_pinched_width_y = torch.minimum(self._min_pinched_width_y, cur_w)
                self._min_zone_width_y = torch.minimum(self._min_zone_width_y, cur_zw)
                self._min_det_f_seen = torch.minimum(self._min_det_f_seen, self.soft.min_det_f())
                fy_mag = 0.5 * (
                    self.last_wrench[:, self.lf_idx, 1].abs() + self.last_wrench[:, self.rf_idx, 1].abs()
                )
                self._peak_finger_fy = torch.maximum(self._peak_finger_fy, fy_mag)
                if self.world.eq_violation.shape[1] > 0:
                    eq_e = self.world.eq_violation.abs().amax(dim=1)
                    self._max_mimic_err = torch.maximum(self._max_mimic_err, eq_e)

        return self.get_render_state()

    def run_grasp_and_lift(
        self,
        *,
        settle_steps: int = 30,
        close_steps: int = 120,
        lift_steps: int = 240,
        hold_steps: int = 60,
        record_every: int = 0,
    ) -> dict[str, Any]:
        """Run full staged grasp: settle -> close ``<mimic>`` jaws -> squeeze -> lift -> hold."""
        c = self.cfg
        self.reset()
        tgt = self._default_target.clone()
        q_open = float(self._default_target[0, 7].item())
        q_close = float(c.finger_close_target)
        q1_0 = float(self._default_target[0, 1].item())
        q3_0 = float(self._default_target[0, 3].item())

        snapshots: list[dict[str, torch.Tensor]] = []
        step_i = 0

        def _maybe_rec() -> None:
            nonlocal step_i
            if record_every > 0 and (step_i % record_every == 0):
                snapshots.append(
                    {
                        'robot_x': self.world.x[0].detach().clone(),
                        'surface_verts': self.soft.surface_verts[0].detach().clone(),
                        'wrench': self.last_wrench[0].detach().clone(),
                    }
                )
            step_i += 1

        # Stage 1: Settle sponge gently onto tabletop
        for _ in range(settle_steps):
            self.step(tgt, steps=1)
            _maybe_rec()
        self._init_com_z.copy_(self.soft.x[:, :, 2].mean(dim=1))
        w_settled = self.soft.x[:, :, 1].amax(dim=1) - self.soft.x[:, :, 1].amin(dim=1)
        wz_settled = (
            self.soft.x[:, self._pinch_idx, 1].amax(dim=1) - self.soft.x[:, self._pinch_idx, 1].amin(dim=1)
        )
        self._init_width_y.copy_(w_settled)
        self._init_pinch_width_y.copy_(wz_settled)
        self._min_pinched_width_y.copy_(w_settled)
        self._min_zone_width_y.copy_(wz_settled)

        # Stage 2: Smoothly close <mimic> parallel jaws to squeeze sponge
        for k in range(close_steps):
            a = min(1.0, (k + 1) / max(1.0, 0.75 * close_steps))
            tgt[:, 7] = q_open + (q_close - q_open) * a
            self.step(tgt, steps=1)
            _maybe_rec()

        # Stage 3: Lift vertically +20 cm while sustaining elastic grasp
        for k in range(lift_steps):
            a = min(1.0, (k + 1) / max(1.0, 0.85 * lift_steps))
            tgt[:, 1] = q1_0 - c.lift_delta_q * a
            tgt[:, 3] = q3_0 + c.lift_delta_q * a
            self.step(tgt, steps=1)
            _maybe_rec()

        # Stage 4: Hold lifted pose to verify sustained zero-slip grasp & weight balance
        for _ in range(hold_steps):
            self.step(tgt, steps=1)
            _maybe_rec()

        metrics = self.get_metrics()
        if record_every > 0:
            metrics['snapshots'] = snapshots
        return metrics

    def get_render_state(self) -> DeformableRenderState:
        return DeformableRenderState(
            kind='soft_tet',
            robot_x=self.world.x,
            robot_q=self.world.q,
            surface_verts=self.soft.surface_verts,
            surface_faces=self.soft.surface_faces,
            particle_pos=self.soft.particle_pos,
            reaction_wrench=self.last_wrench,
        )

    def get_metrics(self) -> dict[str, Any]:
        com_z = self.soft.x[:, :, 2].mean(dim=1)
        lift = com_z - self._init_com_z
        cur_w = self.soft.x[:, :, 1].amax(dim=1) - self.soft.x[:, :, 1].amin(dim=1)
        comp_ratio = (self._init_width_y - self._min_pinched_width_y) / self._init_width_y.clamp_min(1e-6)
        zone_comp_ratio = (
            (self._init_pinch_width_y - self._min_zone_width_y) / self._init_pinch_width_y.clamp_min(1e-6)
        )
        det_f_now = self.soft.min_det_f()
        lf_fy = self.last_wrench[:, self.lf_idx, 1]
        rf_fy = self.last_wrench[:, self.rf_idx, 1]
        tot_fz = self.last_wrench[:, self.lf_idx, 2] + self.last_wrench[:, self.rf_idx, 2]
        sponge_weight = float(self.soft.vertex_mass.sum().item()) * 9.81
        return {
            'initial_width_m': float(self._init_width_y.mean().item()),
            'pinched_width_m': float(self._min_pinched_width_y.mean().item()),
            'pinch_zone_width_m': float(self._min_zone_width_y.mean().item()),
            'current_width_m': float(cur_w.mean().item()),
            'compression_ratio': float(comp_ratio.mean().item()),
            'pinch_zone_compression_ratio': float(zone_comp_ratio.mean().item()),
            'lift_m': float(lift.mean().item()),
            'min_lift_m': float(lift.amin().item()),
            'min_det_f': float(torch.minimum(self._min_det_f_seen, det_f_now).amin().item()),
            'current_min_det_f': float(det_f_now.amin().item()),
            'left_finger_fy_N': float(lf_fy.mean().item()),
            'right_finger_fy_N': float(rf_fy.mean().item()),
            'peak_finger_fy_N': float(self._peak_finger_fy.mean().item()),
            'finger_fz_sum_N': float(tot_fz.mean().item()),
            'sponge_weight_N': sponge_weight,
            'mimic_err_rad': float(self._max_mimic_err.amax().item()),
            'finite': bool(self.world.check_finite() and self.soft.check_finite()),
        }


# ---------------------------------------------------------------------------
# Task B: Franka Panda Pinching & Lifting a Deformable 3D Cloth Sheet
# ---------------------------------------------------------------------------
@dataclass
class FrankaClothLiftCfg:
    """Configuration for ``FrankaClothLiftTask`` (Franka Panda + 3D ClothShell sheet)."""

    batch: int = 4
    dt: float = 0.002
    coupling_substeps: int = 2
    cloth_substeps: int = 16
    pgs_iters: int = 36
    table_top_z: float = 0.491
    cloth_size: tuple[float, float] = (0.24, 0.24)
    cloth_grid: tuple[int, int] = (15, 15)
    grasp_mode: str = 'center'  # 'center' | 'corner'
    area_density: float = 0.22
    k_stretch: float = 240.0
    c_stretch: float = 1.4
    k_shear: float = 70.0
    c_shear: float = 0.6
    k_bend: float = 5.0e-4
    c_bend: float = 1.2e-4
    rayleigh_alpha: float = 3.8
    thickness: float = 0.0045
    finger_pad_half_extents: tuple[float, float, float] = (0.012, 0.0095, 0.014)
    finger_pad_local_pos: tuple[float, float, float] = (0.0, 0.0, 0.0258)
    contact_mu: float = 2.2
    finger_open_target: float = 0.026
    finger_close_target: float = 0.0110
    lift_delta_q: float = 0.32
    wrench_force_clip: float = 60.0
    device: str = 'cuda'
    dtype: torch.dtype = torch.float32


class FrankaClothLiftTask:
    """Franka Panda pinching & lifting a deformable 3D cloth sheet purely via contact friction."""

    def __init__(self, cfg: FrankaClothLiftCfg | None = None) -> None:
        self.cfg = cfg if cfg is not None else FrankaClothLiftCfg()
        c = self.cfg
        self.device = torch.device(c.device)
        self.dtype = c.dtype
        self.batch = int(c.batch)

        franka = load_zoo_robot('franka_panda')
        table_hz = 0.020
        self.world = (
            WorldBuilder()
            .add_robot(franka)
            .add_rigid_object(
                BoxShape((0.26, 0.26, table_hz)),
                fixed=True,
                pose=(0.31, 0.0, c.table_top_z - table_hz),
                mu=0.8,
                name='table',
            )
            .set_sdf_world(None)
            .build(
                batch=self.batch,
                dt=c.dt,
                pgs_iters=c.pgs_iters,
                erp=0.25,
                device=self.device,
                dtype=self.dtype,
            )
        )

        sx, sy = c.cloth_size
        if c.grasp_mode == 'corner':
            cloth_center = (0.3069 - 0.38 * sx, -0.38 * sy)
        else:
            cloth_center = (0.3069, 0.0)

        verts, tris = make_cloth_grid(
            c.cloth_grid[0],
            c.cloth_grid[1],
            size=(sx, sy),
            z=c.table_top_z + c.thickness + 0.001,
            center=cloth_center,
            dtype=torch.float64,
        )
        # Gentle natural pinch ripple along y=0 (6 mm soft ridge, like folded fabric ready for pickup)
        dy_c = verts[:, 1] - 0.0
        dx_c = verts[:, 0] - 0.3069
        ridge = 0.006 * torch.exp(-((dy_c / 0.018) ** 2 + (dx_c / 0.045) ** 2))
        verts[:, 2] = verts[:, 2] + ridge

        table_sdf = ComposableSDFWorld(
            primitives=[HeightFieldSDF(z_offset_m=c.table_top_z)],
            gravity_m_s2=(0.0, 0.0, -9.81),
        )
        dt_c = c.dt / float(max(1, c.coupling_substeps))
        self.cloth = ClothShellGpuSolver(
            verts,
            tris,
            table_sdf,
            batch=self.batch,
            dt=dt_c,
            substeps=c.cloth_substeps,
            area_density=c.area_density,
            k_stretch=c.k_stretch,
            c_stretch=c.c_stretch,
            k_shear=c.k_shear,
            c_shear=c.c_shear,
            k_bend=c.k_bend,
            c_bend=c.c_bend,
            aero_rho=1.225,
            aero_cd=1.8,
            aero_cs=0.15,
            rayleigh_alpha=c.rayleigh_alpha,
            sdf_k=4500.0,
            sdf_c=18.0,
            sdf_mu=0.35,
            thickness=c.thickness,
            device=self.device,
            dtype=self.dtype,
        )

        nx_g, ny_g = int(c.cloth_grid[0]), int(c.cloth_grid[1])
        self._corner_idx = torch.tensor(
            [0, ny_g - 1, (nx_g - 1) * ny_g, nx_g * ny_g - 1],
            device=self.device,
            dtype=torch.long,
        )

        self.lf_idx = self.world.body_index('panda_leftfinger')
        self.rf_idx = self.world.body_index('panda_rightfinger')
        self._finger_idx_t = torch.tensor([self.lf_idx, self.rf_idx], device=self.device, dtype=torch.long)
        self._box_owner = torch.tensor([self.lf_idx, self.rf_idx], device=self.device, dtype=torch.int32)
        self._box_half = torch.tensor(
            [c.finger_pad_half_extents, c.finger_pad_half_extents],
            device=self.device,
            dtype=self.dtype,
        ).contiguous()
        self._pad_local = torch.tensor(c.finger_pad_local_pos, device=self.device, dtype=self.dtype).reshape(1, 1, 3)

        n_b = self.world.n_bodies
        self._zero_radii = torch.zeros((self.batch, n_b), device=self.device, dtype=self.dtype)
        base_m = self.world._all_body_mass[:, :n_b].clone()
        base_m[:, self.lf_idx].clamp_min_(0.25)
        base_m[:, self.rf_idx].clamp_min_(0.25)
        self._couple_mass = base_m.contiguous()
        self._wrench_buf = torch.zeros((self.batch, n_b, 6), device=self.device, dtype=self.dtype)
        self.last_wrench = torch.zeros((self.batch, n_b, 6), device=self.device, dtype=self.dtype)
        self._default_target = self.world.act_target.clone()

        self._init_peak_z = self.cloth.x[:, :, 2].amax(dim=1).clone()
        self._init_com_z = self.cloth.x[:, :, 2].mean(dim=1).clone()
        self._max_mimic_err = torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
        self.step_count = 0

    def reset(self) -> None:
        self.world.reset()
        self.cloth.reset()
        self._wrench_buf.zero_()
        self.last_wrench.zero_()
        self._init_peak_z.copy_(self.cloth.x[:, :, 2].amax(dim=1))
        self._init_com_z.copy_(self.cloth.x[:, :, 2].mean(dim=1))
        self._max_mimic_err.zero_()
        self.step_count = 0

    def reset_envs(self, env_mask: torch.Tensor | Sequence[bool] | None) -> None:
        if env_mask is None:
            self.reset()
            return
        m = torch.as_tensor(env_mask, device=self.device, dtype=torch.bool).reshape(self.batch)
        self.world.reset_envs(m)
        self.cloth.reset_envs(m)
        self._max_mimic_err.masked_fill_(m, 0.0)

    def _finger_pad_boxes(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xf = self.world.x[:, self._finger_idx_t, :3]
        qf = self.world.x[:, self._finger_idx_t, 3:7].contiguous()
        pf = (xf + quat_rotate(qf, self._pad_local.expand(self.batch, 2, 3))).contiguous()
        return pf, qf, self._box_half, self._box_owner

    def step(
        self,
        targets: torch.Tensor | None = None,
        *,
        steps: int = 1,
        track_stats: bool = True,
    ) -> DeformableRenderState:
        """Advance coupled Franka + ClothShell world by ``steps`` (zero host sync)."""
        c = self.cfg
        n_coup = max(1, int(c.coupling_substeps))
        dt_c = c.dt / float(n_coup)
        if targets is not None:
            self.world.set_act_targets(targets)

        clip_f = float(c.wrench_force_clip)
        for _ in range(int(steps)):
            self.last_wrench.zero_()
            for _ in range(n_coup):
                bx, bv = _extract_robot_com_state(self.world)
                boxes = self._finger_pad_boxes()
                self.cloth.step(
                    dt=dt_c,
                    substeps=c.cloth_substeps,
                    body_x=bx,
                    body_v=bv,
                    body_radii=self._zero_radii,
                    body_mass=self._couple_mass,
                    boxes=boxes,
                    body_mu=c.contact_mu,
                    body_restitution=0.0,
                    wrench_out=self._wrench_buf,
                )
                self.last_wrench.add_(self._wrench_buf, alpha=1.0 / float(n_coup))
                if clip_f > 0.0:
                    self.world.body_wrench_ext[:, :, :3].copy_(self._wrench_buf[:, :, :3].clamp(-clip_f, clip_f))
                    self.world.body_wrench_ext[:, :, 3:6].copy_(
                        self._wrench_buf[:, :, 3:6].clamp(-0.25 * clip_f, 0.25 * clip_f)
                    )
                else:
                    self.world.body_wrench_ext.copy_(self._wrench_buf)
                self.world.step(steps=1, dt=dt_c, use_external_forces=True)

            self.step_count += 1
            if track_stats and self.world.eq_violation.shape[1] > 0:
                eq_e = self.world.eq_violation.abs().amax(dim=1)
                self._max_mimic_err = torch.maximum(self._max_mimic_err, eq_e)

        return self.get_render_state()

    def run_pinch_and_lift(
        self,
        *,
        close_steps: int = 110,
        lift_steps: int = 260,
        hold_steps: int = 160,
        record_every: int = 0,
    ) -> dict[str, Any]:
        """Close ``<mimic>`` jaws to pinch cloth off tabletop and lift vertically +20+ cm."""
        c = self.cfg
        self.reset()
        tgt = self._default_target.clone()
        q_open = float(c.finger_open_target)
        q_close = float(c.finger_close_target)
        q1_0 = float(self._default_target[0, 1].item())
        q3_0 = float(self._default_target[0, 3].item())

        snapshots: list[dict[str, torch.Tensor]] = []
        step_i = 0

        def _maybe_rec() -> None:
            nonlocal step_i
            if record_every > 0 and (step_i % record_every == 0):
                snapshots.append(
                    {
                        'robot_x': self.world.x[0].detach().clone(),
                        'surface_verts': self.cloth.surface_verts[0].detach().clone(),
                        'wrench': self.last_wrench[0].detach().clone(),
                    }
                )
            step_i += 1

        # Stage 1: Close <mimic> jaws onto the cloth pinch fold
        tgt[:, 7] = q_open
        for k in range(close_steps):
            a = min(1.0, (k + 1) / max(1.0, 0.75 * close_steps))
            tgt[:, 7] = q_open + (q_close - q_open) * a
            self.step(tgt, steps=1)
            _maybe_rec()

        # Stage 2: Lift arm smoothly upward so cloth drapes into a natural catenary
        for k in range(lift_steps):
            a = min(1.0, (k + 1) / max(1.0, 0.85 * lift_steps))
            tgt[:, 1] = q1_0 - c.lift_delta_q * a
            tgt[:, 3] = q3_0 + c.lift_delta_q * a
            self.step(tgt, steps=1)
            _maybe_rec()

        # Stage 3: Hold suspended cloth to verify zero explosion & exact gravity balance
        fz_accum = torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
        for _ in range(hold_steps):
            self.step(tgt, steps=1)
            fz_accum.add_(self.last_wrench[:, self.lf_idx, 2] + self.last_wrench[:, self.rf_idx, 2])
            _maybe_rec()

        metrics = self.get_metrics()
        if hold_steps > 0:
            metrics['hold_finger_fz_N'] = float((fz_accum / float(hold_steps)).mean().item())
        if record_every > 0:
            metrics['snapshots'] = snapshots
        return metrics

    def get_render_state(self) -> DeformableRenderState:
        return DeformableRenderState(
            kind='cloth',
            robot_x=self.world.x,
            robot_q=self.world.q,
            surface_verts=self.cloth.surface_verts,
            surface_faces=self.cloth.surface_faces,
            particle_pos=self.cloth.particle_pos,
            reaction_wrench=self.last_wrench,
        )

    def get_metrics(self) -> dict[str, Any]:
        z_all = self.cloth.x[:, :, 2]
        z_peak = z_all.amax(dim=1)
        z_com = z_all.mean(dim=1)
        z_corners = z_all[:, self._corner_idx].mean(dim=1)
        peak_lift = z_peak - self._init_peak_z
        com_lift = z_com - self._init_com_z
        drape_drop = z_peak - z_corners
        max_speed = torch.linalg.vector_norm(self.cloth.v, dim=-1).amax(dim=1)
        tot_fz = self.last_wrench[:, self.lf_idx, 2] + self.last_wrench[:, self.rf_idx, 2]
        cloth_weight = float(self.cloth.vertex_mass.sum().item()) * 9.81
        return {
            'peak_lift_m': float(peak_lift.mean().item()),
            'min_peak_lift_m': float(peak_lift.amin().item()),
            'com_lift_m': float(com_lift.mean().item()),
            'drape_drop_m': float(drape_drop.mean().item()),
            'z_peak_m': float(z_peak.mean().item()),
            'z_corners_m': float(z_corners.mean().item()),
            'finger_fz_sum_N': float(tot_fz.mean().item()),
            'cloth_weight_N': cloth_weight,
            'max_vertex_speed_m_s': float(max_speed.amax().item()),
            'mimic_err_rad': float(self._max_mimic_err.amax().item()),
            'finite': bool(self.world.check_finite() and self.cloth.check_finite()),
        }


# ---------------------------------------------------------------------------
# Task C: Unitree Go2 Walking Across a 3D Drucker-Prager MPM Sand Bed
# ---------------------------------------------------------------------------
@dataclass
class Go2MpmSandWalkCfg:
    """Configuration for ``Go2MpmSandWalkTask`` (Unitree Go2 + 3D Drucker-Prager MPM sand)."""

    batch: int = 4
    dt: float = 0.005
    decimation: int = 4
    coupling_substeps: int = 2
    mpm_substeps: int = 6
    pgs_iters: int = 12
    action_scale: float = 0.30
    clip_actions: float = 5.0
    sand_depth_m: float = 0.044
    sand_x_range: tuple[float, float] = (-0.30, 1.55)
    sand_y_range: tuple[float, float] = (-0.32, 0.32)
    dx: float = 0.026
    density: float = 1750.0
    youngs_modulus: float = 2.8e5
    poisson_ratio: float = 0.30
    friction_angle_deg: float = 34.0
    cohesion: float = 0.006
    grid_damp: float = 0.35
    foot_radius: float = 0.024
    foot_mu: float = 1.05
    wrench_force_clip: float = 240.0
    policy_path: str | Path | None = None
    hf_nx: int = 72
    hf_ny: int = 28
    device: str = 'cuda'
    dtype: torch.dtype = torch.float32


def _make_mpm_sand_bed_particles(
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_bottom: float,
    z_top: float,
    dx: float,
) -> torch.Tensor:
    """Create uniform 2x2x2 per-cell MPM sand particles filling the deformable sandbox."""
    sp = 0.5 * float(dx)
    xs = torch.arange(x_range[0] + 0.5 * sp, x_range[1], sp, dtype=torch.float32)
    ys = torch.arange(y_range[0] + 0.5 * sp, y_range[1], sp, dtype=torch.float32)
    zs = torch.arange(z_bottom + 0.5 * sp, z_top, sp, dtype=torch.float32)
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing='ij')
    return torch.stack((gx, gy, gz), dim=-1).reshape(-1, 3).contiguous()


class Go2MpmSandWalkTask:
    """Unitree Go2 walking with trained trot policy on a 3D Drucker-Prager MPM sand bed."""

    def __init__(
        self,
        cfg: Go2MpmSandWalkCfg | None = None,
        *,
        policy: AsymmetricActorCritic | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else Go2MpmSandWalkCfg()
        c = self.cfg
        self.device = torch.device(c.device)
        self.dtype = c.dtype
        self.batch = int(c.batch)

        z_subbed = -float(c.sand_depth_m)
        subbed_sdf = ComposableSDFWorld(
            primitives=[HeightFieldSDF(z_offset_m=z_subbed)],
            gravity_m_s2=(0.0, 0.0, -9.81),
        )

        go2_graph = build_go2_rigid_quadruped_graph()
        self.world = (
            WorldBuilder()
            .add_robot(go2_graph)
            .set_sdf_world(subbed_sdf)
            .build(
                batch=self.batch,
                dt=c.dt,
                pgs_iters=c.pgs_iters,
                erp=0.20,
                device=self.device,
                dtype=self.dtype,
            )
        )

        # Build MPM Drucker-Prager sand bed resting on sub-bed z = -sand_depth_m, top surface z = 0.0
        pad_cells = 3
        dx = float(c.dx)
        ox = float(c.sand_x_range[0]) - pad_cells * dx
        oy = float(c.sand_y_range[0]) - pad_cells * dx
        oz = z_subbed - pad_cells * dx
        nx = int(math.ceil((c.sand_x_range[1] - c.sand_x_range[0]) / dx)) + 2 * pad_cells + 1
        ny = int(math.ceil((c.sand_y_range[1] - c.sand_y_range[0]) / dx)) + 2 * pad_cells + 1
        nz = int(math.ceil((c.sand_depth_m + 0.14) / dx)) + 2 * pad_cells + 1

        init_pts = _make_mpm_sand_bed_particles(
            c.sand_x_range, c.sand_y_range, z_subbed + 0.001, 0.0, dx
        )
        dt_c = c.dt / float(max(1, c.coupling_substeps))
        self.mpm = MlsMpmSoilGpuSolver(
            init_pts,
            subbed_sdf,
            batch=self.batch,
            dt=dt_c,
            substeps=c.mpm_substeps,
            grid_origin=(ox, oy, oz),
            grid_dims=(nx, ny, nz),
            dx=dx,
            density=c.density,
            youngs_modulus=c.youngs_modulus,
            poisson_ratio=c.poisson_ratio,
            friction_angle_deg=c.friction_angle_deg,
            cohesion=c.cohesion,
            particles_per_cell=8.0,
            sdf_mu=0.85,
            sdf_margin=0.0,
            grid_damp=c.grid_damp,
            enable_domain_walls=True,
            device=self.device,
            dtype=self.dtype,
        )

        # Load trained Go2 trot policy
        if policy is not None:
            self.policy = policy.to(self.device)
            self.policy.eval()
        else:
            self.policy, _ = load_go2_trot_policy(c.policy_path, device=self.device)

        # Foot collider geometry (exact Go2 calf-to-foot offsets from build_go2_rigid_quadruped_graph)
        foot_names = ('FL_calf', 'FR_calf', 'RL_calf', 'RR_calf')
        calf_ids = [self.world.body_index(nm) for nm in foot_names]
        self._calf_idx_t = torch.tensor(calf_ids, device=self.device, dtype=torch.long)
        self._foot_owner = torch.tensor(calf_ids, device=self.device, dtype=torch.int32)
        self._foot_radii = torch.full((4,), float(c.foot_radius), device=self.device, dtype=self.dtype)
        self._foot_local_pos = torch.tensor(
            [[0.0, 0.0, -0.213]] * 4, device=self.device, dtype=self.dtype
        ).reshape(1, 4, 3)

        n_b = self.world.n_bodies
        self._zero_radii = torch.zeros((self.batch, n_b), device=self.device, dtype=self.dtype)
        # Effective per-calf coupled mass (includes articulated leg + share of 15 kg torso inertia)
        base_m = self.world._all_body_mass[:, :n_b].clone()
        for cid in calf_ids:
            base_m[:, cid].clamp_min_(3.5)
        self._couple_mass = base_m.contiguous()
        self._wrench_buf = torch.zeros((self.batch, n_b, 6), device=self.device, dtype=self.dtype)
        self.last_wrench = torch.zeros((self.batch, n_b, 6), device=self.device, dtype=self.dtype)

        # Policy observation / action buffers (all zero-sync on GPU)
        self._q_def_j = self.world.act_target[0].clone()  # [12]
        self._last_action = torch.zeros((self.batch, 12), device=self.device, dtype=torch.float32)
        self._obs_buf = torch.zeros((self.batch, 48), device=self.device, dtype=torch.float32)
        self._cmd_buf = torch.zeros((self.batch, 3), device=self.device, dtype=torch.float32)
        self._g_world = torch.tensor([0.0, 0.0, -1.0], device=self.device, dtype=self.dtype).reshape(1, 3)

        self._init_base_x = self.world.q[:, 0].clone()
        self._init_hf, self._hf_x, self._hf_y = self.mpm.compute_heightfield(
            nx=c.hf_nx,
            ny=c.hf_ny,
            x_range=c.sand_x_range,
            y_range=c.sand_y_range,
            fill_value=z_subbed,
        )
        self._grf_z_accum = torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
        self._grf_steps = 0
        self._min_base_z = self.world.q[:, 2].clone()
        self._max_tilt_deg = torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
        self.step_count = 0

    def reset(self) -> None:
        self.world.reset()
        self.mpm.reset()
        self._wrench_buf.zero_()
        self.last_wrench.zero_()
        self._last_action.zero_()
        self._init_base_x.copy_(self.world.q[:, 0])
        self._min_base_z.copy_(self.world.q[:, 2])
        self._max_tilt_deg.zero_()
        self._grf_z_accum.zero_()
        self._grf_steps = 0
        self.step_count = 0
        c = self.cfg
        self._init_hf, self._hf_x, self._hf_y = self.mpm.compute_heightfield(
            nx=c.hf_nx,
            ny=c.hf_ny,
            x_range=c.sand_x_range,
            y_range=c.sand_y_range,
            fill_value=-float(c.sand_depth_m),
        )

    def reset_envs(self, env_mask: torch.Tensor | Sequence[bool] | None) -> None:
        if env_mask is None:
            self.reset()
            return
        m = torch.as_tensor(env_mask, device=self.device, dtype=torch.bool).reshape(self.batch)
        self.world.reset_envs(m)
        self.mpm.reset_envs(m)
        self._last_action.masked_fill_(m[:, None], 0.0)
        self._init_base_x.copy_(torch.where(m, self.world.q[:, 0], self._init_base_x))
        self._min_base_z.copy_(torch.where(m, self.world.q[:, 2], self._min_base_z))
        self._max_tilt_deg.masked_fill_(m, 0.0)

    def _foot_capsules(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xc = self.world.x[:, self._calf_idx_t, :3]
        qc = self.world.x[:, self._calf_idx_t, 3:7].contiguous()
        pf = (xc + quat_rotate(qc, self._foot_local_pos.expand(self.batch, 4, 3))).contiguous()
        return pf, pf, self._foot_radii, self._foot_owner

    def compute_obs(self, cmd: torch.Tensor | Sequence[float] | None = None) -> torch.Tensor:
        """Compute exact 48D body-frame Go2 policy observation on GPU (zero host sync)."""
        if cmd is not None:
            if isinstance(cmd, torch.Tensor) and cmd.device == self.device:
                ct = cmd.to(dtype=torch.float32)
            else:
                ct = torch.as_tensor(cmd, device=self.device, dtype=torch.float32)
            if ct.ndim == 1:
                self._cmd_buf.copy_(ct[None, :].expand(self.batch, 3))
            else:
                self._cmd_buf.copy_(ct)

        q_base = self.world.q[:, 3:7]
        # UnifiedGpuWorld.qd: [0:3]=w_ang_b, [3:6]=v_lin_b (already body-frame, matching FusedGo2QuadrupedEnv!)
        w_ang_b = self.world.qd[:, 0:3].to(dtype=torch.float32)
        v_lin_b = self.world.qd[:, 3:6].to(dtype=torch.float32)
        g_b = quat_rotate(quat_conj(q_base), self._g_world.expand(self.batch, 3)).to(dtype=torch.float32)

        obs = self._obs_buf
        obs[:, 0:3] = v_lin_b * 2.0
        obs[:, 3:6] = w_ang_b * 0.25
        obs[:, 6:9] = g_b
        obs[:, 9] = self._cmd_buf[:, 0] * 2.0
        obs[:, 10] = self._cmd_buf[:, 1] * 2.0
        obs[:, 11] = self._cmd_buf[:, 2] * 0.25
        obs[:, 12:24] = (self.world.joint_pos - self._q_def_j[None, :]).to(dtype=torch.float32)
        obs[:, 24:36] = self.world.joint_vel.to(dtype=torch.float32) * 0.05
        obs[:, 36:48] = self._last_action
        return obs

    def step_physics(
        self,
        targets: torch.Tensor | None = None,
        *,
        steps: int = 1,
        track_stats: bool = True,
    ) -> DeformableRenderState:
        """Advance coupled Go2 + MPM sand bed by ``steps`` physics ticks (zero host sync)."""
        c = self.cfg
        n_coup = max(1, int(c.coupling_substeps))
        dt_c = c.dt / float(n_coup)
        if targets is not None:
            self.world.set_act_targets(targets)

        clip_f = float(c.wrench_force_clip)
        for _ in range(int(steps)):
            self.last_wrench.zero_()
            for _ in range(n_coup):
                bx, bv = _extract_robot_com_state(self.world)
                caps = self._foot_capsules()
                self.mpm.step(
                    dt=dt_c,
                    substeps=c.mpm_substeps,
                    body_x=bx,
                    body_v=bv,
                    body_radii=self._zero_radii,
                    body_mass=self._couple_mass,
                    capsules=caps,
                    body_mu=c.foot_mu,
                    body_restitution=0.0,
                    wrench_out=self._wrench_buf,
                )
                self.last_wrench.add_(self._wrench_buf, alpha=1.0 / float(n_coup))
                if clip_f > 0.0:
                    self.world.body_wrench_ext[:, :, :3].copy_(self._wrench_buf[:, :, :3].clamp(-clip_f, clip_f))
                    self.world.body_wrench_ext[:, :, 3:6].copy_(
                        self._wrench_buf[:, :, 3:6].clamp(-0.30 * clip_f, 0.30 * clip_f)
                    )
                else:
                    self.world.body_wrench_ext.copy_(self._wrench_buf)
                self.world.step(steps=1, dt=dt_c, use_external_forces=True)

            self.step_count += 1
            if track_stats:
                # Total upward reaction force on calves from MPM sand (+ sub-bed contact if any)
                mpm_fz = self.last_wrench[:, self._calf_idx_t, 2].sum(dim=1)
                self._grf_z_accum.add_(mpm_fz)
                self._grf_steps += 1
                self._min_base_z = torch.minimum(self._min_base_z, self.world.q[:, 2])
                qx = self.world.q[:, 3]
                qy = self.world.q[:, 4]
                cos_t = (1.0 - 2.0 * (qx * qx + qy * qy)).clamp(-1.0, 1.0)
                tilt_d = torch.acos(cos_t) * (180.0 / math.pi)
                self._max_tilt_deg = torch.maximum(self._max_tilt_deg, tilt_d)

        return self.get_render_state(include_heightfield=False)

    @torch.no_grad()
    def step_policy(
        self,
        cmd: torch.Tensor | Sequence[float] = (0.7, 0.0, 0.0),
        *,
        track_stats: bool = True,
    ) -> DeformableRenderState:
        """Run one 50 Hz policy step (``decimation`` coupled Go2 + MPM ticks, zero host sync)."""
        c = self.cfg
        obs = self.compute_obs(cmd)
        act = self.policy.act_inference(obs).clamp(-c.clip_actions, c.clip_actions)
        self._last_action.copy_(act)
        targets = self._q_def_j[None, :] + float(c.action_scale) * act.to(dtype=self.dtype)
        return self.step_physics(targets, steps=c.decimation, track_stats=track_stats)

    @torch.no_grad()
    def run_walk(
        self,
        *,
        duration_s: float = 2.0,
        cmd: tuple[float, float, float] = (0.7, 0.0, 0.0),
        settle_s: float = 0.12,
        record_every: int = 0,
    ) -> dict[str, Any]:
        """Run trained Go2 policy across the MPM Drucker-Prager sand bed and return metrics."""
        c = self.cfg
        self.reset()
        step_dt = float(c.dt) * int(c.decimation)

        # Brief settle onto sand surface before commanding forward trot
        n_settle = max(0, int(round(settle_s / step_dt)))
        for _ in range(n_settle):
            self.step_physics(self._q_def_j[None, :].expand(self.batch, 12), steps=c.decimation, track_stats=False)
        self._init_base_x.copy_(self.world.q[:, 0])
        self._min_base_z.copy_(self.world.q[:, 2])
        self._max_tilt_deg.zero_()
        self._grf_z_accum.zero_()
        self._grf_steps = 0

        cmd_t = torch.tensor(cmd, device=self.device, dtype=torch.float32)
        n_steps = max(1, int(round(duration_s / step_dt)))
        snapshots: list[dict[str, torch.Tensor]] = []
        for k in range(n_steps):
            self.step_policy(cmd_t, track_stats=True)
            if record_every > 0 and (k % record_every == 0):
                snapshots.append(
                    {
                        'robot_x': self.world.x[0].detach().clone(),
                        'particle_pos': self.mpm.particle_pos[0].detach().clone(),
                        'wrench': self.last_wrench[0].detach().clone(),
                    }
                )

        metrics = self.get_metrics()
        if record_every > 0:
            metrics['snapshots'] = snapshots
        return metrics

    def get_render_state(self, *, include_heightfield: bool = True) -> DeformableRenderState:
        hf = hx = hy = None
        if include_heightfield:
            c = self.cfg
            hf, hx, hy = self.mpm.compute_heightfield(
                nx=c.hf_nx,
                ny=c.hf_ny,
                x_range=c.sand_x_range,
                y_range=c.sand_y_range,
                fill_value=-float(c.sand_depth_m),
            )
        return DeformableRenderState(
            kind='mpm_sand',
            robot_x=self.world.x,
            robot_q=self.world.q,
            surface_verts=self.mpm.surface_verts,
            surface_faces=None,
            particle_pos=self.mpm.particle_pos,
            reaction_wrench=self.last_wrench,
            heightfield=hf,
            heightfield_x=hx,
            heightfield_y=hy,
        )

    def get_metrics(self) -> dict[str, Any]:
        c = self.cfg
        hf_cur, hx, hy = self.mpm.compute_heightfield(
            nx=c.hf_nx,
            ny=c.hf_ny,
            x_range=c.sand_x_range,
            y_range=c.sand_y_range,
            fill_value=-float(c.sand_depth_m),
        )
        # Measure sunken footprints inside the sand corridor (excluding 2-cell boundary rim)
        sl_x = slice(2, max(3, c.hf_nx - 2))
        sl_y = slice(2, max(3, c.hf_ny - 2))
        depth_map = (self._init_hf[:, sl_x, sl_y] - hf_cur[:, sl_x, sl_y]).clamp_min(0.0)
        flat_d = depth_map.reshape(self.batch, -1)
        max_depth = flat_d.amax(dim=1)
        p99_depth = torch.quantile(flat_d, 0.99, dim=1)
        footprint_cells = (depth_map > 0.004).sum(dim=(1, 2)).float()

        dist_x = self.world.q[:, 0] - self._init_base_x
        base_z = self.world.q[:, 2]
        qx = self.world.q[:, 3]
        qy = self.world.q[:, 4]
        cur_tilt = torch.acos((1.0 - 2.0 * (qx * qx + qy * qy)).clamp(-1.0, 1.0)) * (180.0 / math.pi)
        mean_mpm_grf = self._grf_z_accum / float(max(1, self._grf_steps))
        survived = (self._min_base_z > 0.16) & (self._max_tilt_deg < 45.0)
        return {
            'distance_x_m': float(dist_x.mean().item()),
            'min_distance_x_m': float(dist_x.amin().item()),
            'base_z_m': float(base_z.mean().item()),
            'min_base_z_m': float(self._min_base_z.amin().item()),
            'tilt_deg': float(cur_tilt.mean().item()),
            'max_tilt_deg': float(self._max_tilt_deg.amax().item()),
            'footprint_depth_m': float(max_depth.mean().item()),
            'footprint_p99_depth_m': float(p99_depth.mean().item()),
            'footprint_area_cells': float(footprint_cells.mean().item()),
            'mean_mpm_grf_z_N': float(mean_mpm_grf.mean().item()),
            'survived_frac': float(survived.float().mean().item()),
            'finite': bool(self.world.check_finite() and self.mpm.check_finite()),
        }
