"""IsaacLab-compatible GPU Sensors for FlexGraph (``ContactSensor``, ``RayCaster``, ``TactileSensor``, ``DepthCamera``)."""
from __future__ import annotations

import math
from typing import Any, Sequence

import torch

from flexgraph.math3d import cross, quat_mul, quat_rotate, unit
from flexgraph.sensors import (
    GpuDepthCamera,
    GpuHeightScanner,
    GpuRayCaster,
    GpuTactileSkin,
    GpuTriangleBVH,
    is_gpu_sensors_available,
)
from flexgraph.lab.assets import _match_regex_names, _resolve_env_indices, _strip_prim_pattern
from flexgraph.lab.utils import configclass, quat_wxyz_to_xyzw, quat_xyzw_to_wxyz

__all__ = [
    'ContactSensor',
    'ContactSensorCfg',
    'ContactSensorData',
    'DepthCamera',
    'DepthCameraCfg',
    'DepthCameraData',
    'GridPatternCfg',
    'RayCaster',
    'RayCasterCfg',
    'RayCasterData',
    'TactileSensor',
    'TactileSensorCfg',
    'TactileSensorData',
]


# ---------------------------------------------------------------------------
# 1. ContactSensor (ARPC Sites + Dynamic Body-Body Collision Telemetry)
# ---------------------------------------------------------------------------
@configclass
class ContactSensorCfg:
    """Configuration for ``ContactSensor`` aggregating ARPC sites & body-body collisions."""

    prim_path: str = '{ENV_REGEX_NS}/Robot/.*'
    body_names_expr: str | tuple[str, ...] | list[str] | None = None
    site_names_expr: str | tuple[str, ...] | list[str] | None = None
    update_period: float = 0.0
    history_length: int = 1
    track_air_time: bool = True
    force_threshold: float = 0.5
    filter_prim_paths_expr: list[str] | tuple[str, ...] = ()
    include_site_contacts: bool = True
    include_body_collision: bool = True


class ContactSensorData:
    """Contact sensor output buffers with IsaacLab tensor shapes."""

    def __init__(
        self,
        num_envs: int,
        num_bodies: int,
        num_sites: int,
        history_length: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.net_forces_w = torch.zeros((num_envs, num_bodies, 3), device=device, dtype=dtype)
        self.net_forces_w_history = torch.zeros(
            (num_envs, max(1, history_length), num_bodies, 3), device=device, dtype=dtype
        )
        self.normal_force_magnitudes = torch.zeros((num_envs, num_bodies), device=device, dtype=dtype)
        self.site_forces_scalar = torch.zeros((num_envs, num_sites), device=device, dtype=dtype)
        self.body_col_forces_w = torch.zeros((num_envs, num_bodies, 3), device=device, dtype=dtype)
        self.last_air_time = torch.zeros((num_envs, num_bodies), device=device, dtype=dtype)
        self.current_air_time = torch.zeros((num_envs, num_bodies), device=device, dtype=dtype)
        self.last_contact_time = torch.zeros((num_envs, num_bodies), device=device, dtype=dtype)
        self.current_contact_time = torch.zeros((num_envs, num_bodies), device=device, dtype=dtype)
        self.force_matrix_w: torch.Tensor | None = None


class ContactSensor:
    """Aggregates ARPC site normal forces (``last_site_normal``) and dynamic body-body collisions."""

    def __init__(self, cfg: ContactSensorCfg, sim: Any) -> None:
        self.cfg = cfg
        self.sim = sim
        self.device: torch.device = sim.device
        self.dtype: torch.dtype = sim.dtype
        self.num_envs: int = sim.num_envs
        self.history_length: int = max(1, int(cfg.history_length))
        self.graph = sim.graph

        all_body_names = [b.name for b in self.graph.bodies]
        all_site_names = [s.name for s in self.graph.contact_sites]

        # Resolve tracked bodies and sites
        if cfg.body_names_expr is not None:
            b_ids, b_names = _match_regex_names(all_body_names, cfg.body_names_expr, preserve_order=True)
            site_filter_set: set[int] | None = None
        else:
            leaf = _strip_prim_pattern(cfg.prim_path)
            b_ids, b_names = _match_regex_names(all_body_names, leaf, preserve_order=True)
            site_filter_set = None
            if not b_ids and all_site_names:
                s_ids, _ = _match_regex_names(all_site_names, leaf, preserve_order=True)
                if s_ids:
                    site_filter_set = set(s_ids)
                    seen_b: dict[int, None] = {}
                    for sid in s_ids:
                        ob = int(self.graph.contact_sites[sid].owner_body)
                        if 0 <= ob < len(all_body_names):
                            seen_b.setdefault(ob, None)
                    b_ids = list(seen_b.keys())
                    b_names = [all_body_names[i] for i in b_ids]

        if cfg.site_names_expr is not None and all_site_names:
            s_ids, _ = _match_regex_names(all_site_names, cfg.site_names_expr, preserve_order=True)
            site_filter_set = set(s_ids)

        self.body_ids: list[int] = b_ids
        self.body_names: list[str] = b_names
        self.num_bodies: int = len(b_ids)
        self._body_ids_t = torch.tensor(b_ids, device=self.device, dtype=torch.long)
        self._body_to_local: dict[int, int] = {bid: idx for idx, bid in enumerate(b_ids)}

        # Map tracked contact sites -> local sensor body channel
        tracked_site_ids: list[int] = []
        tracked_site_local_body: list[int] = []
        tracked_site_owner: list[int] = []
        tracked_site_lpos: list[tuple[float, float, float]] = []
        for sid, site in enumerate(self.graph.contact_sites):
            if site_filter_set is not None and sid not in site_filter_set:
                continue
            ob = int(site.owner_body)
            if ob in self._body_to_local:
                tracked_site_ids.append(sid)
                tracked_site_local_body.append(self._body_to_local[ob])
                tracked_site_owner.append(ob)
                tracked_site_lpos.append(tuple(float(v) for v in site.local_pos))

        self.site_ids: list[int] = tracked_site_ids
        self.num_sites: int = len(tracked_site_ids)
        self._site_ids_t = torch.tensor(tracked_site_ids, device=self.device, dtype=torch.long)
        self._site_local_body_t = torch.tensor(tracked_site_local_body, device=self.device, dtype=torch.long)
        self._site_owner_t = torch.tensor(tracked_site_owner, device=self.device, dtype=torch.long)
        self._site_lpos_t = (
            torch.tensor(tracked_site_lpos, device=self.device, dtype=self.dtype)
            if tracked_site_lpos
            else torch.zeros((0, 3), device=self.device, dtype=self.dtype)
        )

        # Resolve optional filter_prim_paths_expr for body-body collision pairs
        self._filter_body_ids: set[int] | None = None
        if cfg.filter_prim_paths_expr:
            f_pats = [_strip_prim_pattern(p) for p in cfg.filter_prim_paths_expr]
            f_ids, _ = _match_regex_names(all_body_names, f_pats)
            self._filter_body_ids = set(f_ids)

        # Precompute non-adjacent body collision pairs touching tracked bodies (for fallback/filtering)
        P = len(self.graph.bodies)
        adj_pairs: set[tuple[int, int]] = set()
        for jt in self.graph.joints:
            a_i, b_i = int(jt.body_a), int(jt.body_b)
            if a_i >= 0 and b_i >= 0:
                adj_pairs.add((min(a_i, b_i), max(a_i, b_i)))
        for bm in self.graph.beams:
            if int(bm.body_b) >= 0:
                a_i, b_i = int(bm.body_a), int(bm.body_b)
                adj_pairs.add((min(a_i, b_i), max(a_i, b_i)))

        bc_i: list[int] = []
        bc_j: list[int] = []
        bc_ri: list[float] = []
        bc_rj: list[float] = []
        for i in range(P):
            ri = float(self.graph.bodies[i].collision_radius_m)
            if ri <= 0.0:
                continue
            for j in range(i + 1, P):
                rj = float(self.graph.bodies[j].collision_radius_m)
                if rj <= 0.0 or (self.graph.bodies[i].fixed and self.graph.bodies[j].fixed):
                    continue
                if (i, j) in adj_pairs:
                    continue
                i_tracked = i in self._body_to_local
                j_tracked = j in self._body_to_local
                if not (i_tracked or j_tracked):
                    continue
                if self._filter_body_ids is not None:
                    keep = (i_tracked and j in self._filter_body_ids) or (j_tracked and i in self._filter_body_ids)
                    if not keep:
                        continue
                bc_i.append(i)
                bc_j.append(j)
                bc_ri.append(ri)
                bc_rj.append(rj)

        self._bc_i = torch.tensor(bc_i, device=self.device, dtype=torch.long)
        self._bc_j = torch.tensor(bc_j, device=self.device, dtype=torch.long)
        self._bc_ri = torch.tensor(bc_ri, device=self.device, dtype=self.dtype)
        self._bc_rj = torch.tensor(bc_rj, device=self.device, dtype=self.dtype)

        self.data = ContactSensorData(
            self.num_envs, self.num_bodies, self.num_sites, self.history_length, self.device, self.dtype
        )

    def _compute_fallback_body_collision_forces(self) -> torch.Tensor:
        """Vectorized non-adjacent sphere-sphere contact forces ``[B, P, 3]`` matching solver physics."""
        B, P = self.num_envs, self.sim.P
        out = torch.zeros((B, P, 3), device=self.device, dtype=self.dtype)
        if self._bc_i.numel() == 0:
            return out

        k_bc = max(0.0, float(getattr(self.sim.solver, 'body_collision_k', self.sim.cfg.body_collision_k)))
        c_bc = max(0.0, float(getattr(self.sim.solver, 'body_collision_c', self.sim.cfg.body_collision_c)))
        mu_bc = max(0.0, float(getattr(self.sim.solver, 'body_collision_mu', self.sim.cfg.body_collision_mu)))

        x = self.sim.x
        v = self.sim.v
        xi = x[:, self._bc_i, :3]
        xj = x[:, self._bc_j, :3]
        vi = v[:, self._bc_i, :]
        vj = v[:, self._bc_j, :]
        d_vec = xi - xj
        dist = torch.linalg.vector_norm(d_vec, dim=-1)
        ri = self._bc_ri[None, :]
        rj = self._bc_rj[None, :]
        pen = (ri + rj) - dist
        geom_ok = (pen > 0.0) & (dist >= 1e-12)
        n = d_vec / dist.clamp_min(1e-12)[..., None]

        arm_i = -ri[..., None] * n
        arm_j = rj[..., None] * n
        v_ci = vi[..., :3] + cross(vi[..., 3:], arm_i)
        v_cj = vj[..., :3] + cross(vj[..., 3:], arm_j)
        v_rel = v_ci - v_cj
        vn = (v_rel * n).sum(dim=-1)
        fn_val = (k_bc * pen - c_bc * vn).clamp_min(0.0)
        active = geom_ok & (fn_val > 0.0)

        vt = v_rel - vn[..., None] * n
        vt_mag = torch.linalg.vector_norm(vt, dim=-1)
        v_reg = 0.015
        th = torch.tanh(vt_mag / v_reg)
        inv_vt = torch.where(vt_mag > 1e-9, th / vt_mag.clamp_min(1e-9), torch.full_like(vt_mag, 1.0 / v_reg))
        f_fric = -(mu_bc * fn_val * inv_vt)[..., None] * vt
        f_tot = torch.where(active[..., None], fn_val[..., None] * n + f_fric, torch.zeros_like(vt))

        out.index_add_(1, self._bc_i, f_tot)
        out.index_add_(1, self._bc_j, -f_tot)
        return out

    def update(self, dt: float) -> None:
        """Read site normals & body-body collision forces and update air/contact timers."""
        B = self.num_envs
        N_b = self.num_bodies
        net_f = torch.zeros((B, N_b, 3), device=self.device, dtype=self.dtype)
        bc_f_local = torch.zeros((B, N_b, 3), device=self.device, dtype=self.dtype)
        scalar_mag = torch.zeros((B, N_b), device=self.device, dtype=self.dtype)

        if N_b == 0:
            self.data.net_forces_w = net_f
            return

        # 1. ARPC contact site normal forces (`solver.last_site_normal`)
        if self.cfg.include_site_contacts and self.num_sites > 0 and self._filter_body_ids is None:
            raw_sn = getattr(self.sim.solver, 'last_site_normal', None)
            if raw_sn is None:
                raw_sn = self.sim.last_site_normal
            sn_tracked = torch.nan_to_num(raw_sn[:, self._site_ids_t], nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
            self.data.site_forces_scalar = sn_tracked

            if self.sim.world is not None and self.sim.world.primitives:
                p_o = self.sim.x[:, self._site_owner_t, :3]
                q_o = self.sim.x[:, self._site_owner_t, 3:7]
                lpos = self._site_lpos_t[None].expand(B, self.num_sites, 3)
                site_pos = torch.nan_to_num(p_o + quat_rotate(q_o, lpos), nan=0.0)
                n_w = self.sim.world.query(site_pos).normal
            else:
                n_w = torch.zeros((B, self.num_sites, 3), device=self.device, dtype=self.dtype)
                n_w[..., 2] = 1.0

            f_site_w = sn_tracked[..., None] * n_w
            net_f.index_add_(1, self._site_local_body_t, f_site_w)
            scalar_mag.index_add_(1, self._site_local_body_t, sn_tracked)

        # 2. Dynamic body-body collision telemetry (`solver.last_body_col_force` + fallback)
        if self.cfg.include_body_collision:
            native_bc = getattr(self.sim.solver, 'last_body_col_force', None)
            if native_bc is not None and self._filter_body_ids is None:
                bc_clean = torch.nan_to_num(native_bc, nan=0.0, posinf=0.0, neginf=0.0)
                if bc_clean.ndim == 3 and bc_clean.shape[1] == self.sim.P and bc_clean.shape[2] == 3:
                    bc_f_local = bc_clean[:, self._body_ids_t, :]
                elif bc_clean.ndim == 2 and bc_clean.shape[1] == self.sim.P:
                    up = torch.zeros((1, 1, 3), device=self.device, dtype=self.dtype)
                    up[..., 2] = 1.0
                    bc_f_local = bc_clean[:, self._body_ids_t, None] * up
                net_f = net_f + bc_f_local
                scalar_mag = scalar_mag + torch.linalg.vector_norm(bc_f_local, dim=-1)
            elif getattr(self.sim.solver, 'enable_body_collision', self.sim.cfg.enable_body_collision):
                bc_full = self._compute_fallback_body_collision_forces()
                bc_f_local = bc_full[:, self._body_ids_t, :]
                net_f = net_f + bc_f_local
                scalar_mag = scalar_mag + torch.linalg.vector_norm(bc_f_local, dim=-1)

        # 3. Continuum two-way coupling reaction forces (`MultiPhysicsWorld.last_body_wrench`)
        mp_w = getattr(self.sim, 'last_body_wrench', None)
        if mp_w is not None and mp_w.shape[1] == self.sim.P:
            w_sub = torch.nan_to_num(mp_w[:, self._body_ids_t, :3], nan=0.0, posinf=0.0, neginf=0.0)
            net_f = net_f + w_sub
            scalar_mag = scalar_mag + torch.linalg.vector_norm(w_sub, dim=-1)

        self.data.body_col_forces_w = bc_f_local
        self.data.net_forces_w = net_f
        self.data.normal_force_magnitudes = torch.maximum(
            scalar_mag, torch.linalg.vector_norm(net_f, dim=-1)
        )

        # Shift rolling history buffer (newest at index 0 matching IsaacLab)
        if self.history_length > 1:
            hist_shifted = torch.roll(self.data.net_forces_w_history, shifts=1, dims=1)
            hist_shifted[:, 0] = net_f
            self.data.net_forces_w_history = hist_shifted
        else:
            self.data.net_forces_w_history = net_f[:, None, :, :]

        # Air-time / contact-time tracking
        if self.cfg.track_air_time and dt > 0.0:
            dt_f = float(dt)
            in_contact = self.data.normal_force_magnitudes > float(self.cfg.force_threshold)
            first_contact = (self.data.current_contact_time == 0.0) & in_contact
            first_air = (self.data.current_air_time == 0.0) & (~in_contact)
            self.data.last_air_time = torch.where(
                first_contact, self.data.current_air_time + dt_f, self.data.last_air_time
            )
            self.data.last_contact_time = torch.where(
                first_air, self.data.current_contact_time + dt_f, self.data.last_contact_time
            )
            self.data.current_contact_time = torch.where(
                in_contact, self.data.current_contact_time + dt_f, torch.zeros_like(self.data.current_contact_time)
            )
            self.data.current_air_time = torch.where(
                ~in_contact, self.data.current_air_time + dt_f, torch.zeros_like(self.data.current_air_time)
            )

    def compute_first_contact(self, dt: float) -> torch.Tensor:
        """Return boolean mask ``[B, N_bodies]`` indicating bodies entering contact on this step."""
        return (self.data.current_contact_time > 0.0) & (self.data.current_contact_time <= float(dt) + 1e-6)

    def compute_first_air(self, dt: float) -> torch.Tensor:
        """Return boolean mask ``[B, N_bodies]`` indicating bodies leaving contact on this step."""
        return (self.data.current_air_time > 0.0) & (self.data.current_air_time <= float(dt) + 1e-6)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        eids = _resolve_env_indices(env_ids, self.num_envs, self.device)
        if eids is None:
            self.data.net_forces_w.zero_()
            self.data.net_forces_w_history.zero_()
            self.data.normal_force_magnitudes.zero_()
            self.data.site_forces_scalar.zero_()
            self.data.body_col_forces_w.zero_()
            self.data.last_air_time.zero_()
            self.data.current_air_time.zero_()
            self.data.last_contact_time.zero_()
            self.data.current_contact_time.zero_()
        elif eids.numel() > 0:
            self.data.net_forces_w[eids] = 0.0
            self.data.net_forces_w_history[eids] = 0.0
            self.data.normal_force_magnitudes[eids] = 0.0
            self.data.site_forces_scalar[eids] = 0.0
            self.data.body_col_forces_w[eids] = 0.0
            self.data.last_air_time[eids] = 0.0
            self.data.current_air_time[eids] = 0.0
            self.data.last_contact_time[eids] = 0.0
            self.data.current_contact_time[eids] = 0.0


# ---------------------------------------------------------------------------
# 2. RayCaster / HeightScanner
# ---------------------------------------------------------------------------
@configclass
class GridPatternCfg:
    """Grid ray pattern configuration matching IsaacLab ``patterns.GridPatternCfg``."""

    resolution: float = 0.08
    size: tuple[float, float] = (0.6, 0.4)
    grid_shape: tuple[int, int] | None = None
    ray_start_z: float = 1.5
    max_dist: float = 5.0


@configclass
class RayCasterCfg:
    """Configuration for GPU ``RayCaster`` backed by ``GpuHeightScanner`` / ``GpuRayCaster``."""

    prim_path: str = '{ENV_REGEX_NS}/Robot/torso_front'
    pattern_cfg: GridPatternCfg = GridPatternCfg()
    offset_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    max_distance: float = 5.0
    ray_alignment: str = 'yaw'  # 'yaw' | 'base'
    attach_yaw_only: bool = True
    mesh_prim_paths: list[str] | tuple[str, ...] = ()
    bvh: GpuTriangleBVH | None = None


class RayCasterData:
    """RayCaster sensor outputs (``quat_w`` in ``wxyz``, ``quat_xyzw`` in FlexGraph convention)."""

    def __init__(
        self,
        num_envs: int,
        grid_shape: tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        H, W = grid_shape
        R = H * W
        self.pos_w = torch.zeros((num_envs, 3), device=device, dtype=dtype)
        self.quat_w = torch.zeros((num_envs, 4), device=device, dtype=dtype)
        self.quat_w[..., 0] = 1.0
        self.quat_xyzw = torch.zeros((num_envs, 4), device=device, dtype=dtype)
        self.quat_xyzw[..., 3] = 1.0
        self.ray_hits_w = torch.zeros((num_envs, R, 3), device=device, dtype=dtype)
        self.height_grid = torch.zeros((num_envs, H, W), device=device, dtype=dtype)
        self.relative_heights = torch.zeros((num_envs, H, W), device=device, dtype=dtype)
        self.clearance = torch.zeros((num_envs, H, W), device=device, dtype=dtype)
        self.normals = torch.zeros((num_envs, R, 3), device=device, dtype=dtype)
        self.distances = torch.zeros((num_envs, R), device=device, dtype=dtype)
        self.hit_mask = torch.zeros((num_envs, R), device=device, dtype=torch.bool)


class RayCaster:
    """IsaacLab-compatible RayCaster / HeightScanner using NVRTC GPU raytracing + CPU SDF fallback."""

    def __init__(self, cfg: RayCasterCfg, sim: Any) -> None:
        self.cfg = cfg
        self.sim = sim
        self.device: torch.device = sim.device
        self.dtype: torch.dtype = sim.dtype
        self.num_envs: int = sim.num_envs
        self.graph = sim.graph

        body_names = [b.name for b in self.graph.bodies]
        leaf = _strip_prim_pattern(cfg.prim_path)
        b_ids, _ = _match_regex_names(body_names, leaf)
        if b_ids:
            self.body_idx = int(b_ids[0])
        else:
            free_ids = [i for i, b in enumerate(self.graph.bodies) if not b.fixed]
            self.body_idx = free_ids[0] if free_ids else 0

        pat = cfg.pattern_cfg
        mesh_bvh = cfg.bvh if cfg.bvh is not None else getattr(sim, 'bvh', None)
        use_gpu = (self.device.type == 'cuda') and is_gpu_sensors_available()
        yaw_mode = (str(cfg.ray_alignment).lower() == 'yaw') or bool(cfg.attach_yaw_only)

        self._scanner: GpuHeightScanner | None = None
        self._raycaster: GpuRayCaster | None = None
        if use_gpu and yaw_mode:
            self._scanner = GpuHeightScanner(
                world=sim.world,
                mesh=mesh_bvh,
                resolution=float(pat.resolution),
                size=pat.size,
                grid_shape=pat.grid_shape,
                ray_start_z=float(pat.ray_start_z),
                max_dist=float(min(pat.max_dist, cfg.max_distance)),
                offset_pos=cfg.offset_pos,
                dtype=self.dtype,
                device=self.device,
            )
            self.grid_shape = self._scanner.grid_shape
            self._local_xy = self._scanner.local_xy
        else:
            lx, ly = float(pat.size[0]), float(pat.size[1])
            if pat.grid_shape is not None:
                H, W = int(pat.grid_shape[0]), int(pat.grid_shape[1])
            else:
                res = max(float(pat.resolution), 1e-4)
                H = max(1, int(round(lx / res)) + 1)
                W = max(1, int(round(ly / res)) + 1)
            self.grid_shape = (H, W)
            xs = torch.linspace(-0.5 * lx, 0.5 * lx, H, device=self.device, dtype=self.dtype) if H > 1 else torch.zeros(1, device=self.device, dtype=self.dtype)
            ys = torch.linspace(-0.5 * ly, 0.5 * ly, W, device=self.device, dtype=self.dtype) if W > 1 else torch.zeros(1, device=self.device, dtype=self.dtype)
            gx, gy = torch.meshgrid(xs, ys, indexing='ij')
            self._local_xy = torch.stack((gx, gy), dim=-1)
            if use_gpu:
                self._raycaster = GpuRayCaster(
                    world=sim.world,
                    mesh=mesh_bvh,
                    t_min=0.0,
                    max_dist=float(cfg.max_distance),
                    dtype=self.dtype,
                    device=self.device,
                )
                ox = gx.reshape(-1) + float(cfg.offset_pos[0])
                oy = gy.reshape(-1) + float(cfg.offset_pos[1])
                oz = torch.full_like(ox, float(pat.ray_start_z) + float(cfg.offset_pos[2]))
                self._local_origins = torch.stack((ox, oy, oz), dim=-1).contiguous()
                self._local_dirs = torch.zeros_like(self._local_origins)
                self._local_dirs[:, 2] = -1.0

        self.data = RayCasterData(self.num_envs, self.grid_shape, self.device, self.dtype)
        self.update(0.0)

    def update(self, dt: float) -> None:
        poses = self.sim.x[:, self.body_idx, :7]
        B = self.num_envs
        H, W = self.grid_shape
        R = H * W

        self.data.pos_w = poses[:, :3]
        self.data.quat_xyzw = poses[:, 3:7]
        self.data.quat_w = quat_xyzw_to_wxyz(poses[:, 3:7])

        if self._scanner is not None:
            res = self._scanner.sense(poses)
            self.data.height_grid = res.heights
            self.data.relative_heights = res.relative_heights
            self.data.clearance = res.clearance
            self.data.ray_hits_w = res.hit_points.reshape(B, R, 3)
            self.data.normals = res.normals.reshape(B, R, 3)
            self.data.distances = res.distances.reshape(B, R)
            self.data.hit_mask = res.hit_mask.reshape(B, R)
            return

        if self._raycaster is not None:
            res = self._raycaster.cast_posed(
                poses,
                self._local_origins,
                self._local_dirs,
                yaw_only=bool(str(self.cfg.ray_alignment).lower() == 'yaw' or self.cfg.attach_yaw_only),
            )
            pts = res.hit_points.reshape(B, H, W, 3)
            heights = pts[..., 2]
            pose_z = poses[:, 2].reshape(B, 1, 1)
            self.data.height_grid = heights
            self.data.relative_heights = heights - pose_z
            self.data.clearance = pose_z - heights
            self.data.ray_hits_w = res.hit_points
            self.data.normals = res.normals
            self.data.distances = res.distances
            self.data.hit_mask = res.hit_mask
            return

        # Pure-PyTorch CPU SDF fallback (vertical downward height evaluation)
        q_xyzw = poses[:, 3:7]
        yaw_q = torch.zeros_like(q_xyzw)
        yaw_q[:, 2] = q_xyzw[:, 2]
        yaw_q[:, 3] = q_xyzw[:, 3]
        yaw_q = unit(yaw_q)
        local_3d = torch.zeros((B, R, 3), device=self.device, dtype=self.dtype)
        local_3d[..., 0] = self._local_xy[..., 0].reshape(1, R) + float(self.cfg.offset_pos[0])
        local_3d[..., 1] = self._local_xy[..., 1].reshape(1, R) + float(self.cfg.offset_pos[1])
        pts_q = poses[:, None, :3] + quat_rotate(yaw_q[:, None, :].expand(B, R, 4), local_3d)
        pts_q[..., 2] = 0.0
        q_sdf = self.sim.world.query(pts_q)
        # Approximate surface z at (x, y) by projecting along SDF normal
        nz = q_sdf.normal[..., 2].clamp_min(1e-3)
        z_surf = pts_q[..., 2] - q_sdf.phi / nz
        pts_hit = torch.stack((pts_q[..., 0], pts_q[..., 1], z_surf), dim=-1)
        heights = z_surf.reshape(B, H, W)
        pose_z = poses[:, 2].reshape(B, 1, 1)
        self.data.height_grid = heights
        self.data.relative_heights = heights - pose_z
        self.data.clearance = pose_z - heights
        self.data.ray_hits_w = pts_hit
        self.data.normals = q_sdf.normal
        self.data.distances = (poses[:, None, 2] + float(self.cfg.pattern_cfg.ray_start_z) - z_surf).clamp_min(0.0)
        self.data.hit_mask = torch.ones((B, R), device=self.device, dtype=torch.bool)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        self.update(0.0)


# ---------------------------------------------------------------------------
# 3. TactileSensor (GpuTactileSkin)
# ---------------------------------------------------------------------------
@configclass
class TactileSensorCfg:
    """Configuration for distributed body-mounted GPU tactile skin."""

    prim_path: str = '{ENV_REGEX_NS}/Robot/.*'
    local_taxel_pos: tuple[tuple[float, float, float], ...] = ((0.0, 0.0, 0.0),)
    taxel_radius_m: float = 0.005
    base_mu: float = 0.6
    contact_model: str = 'hunt_crossley'


class TactileSensorData:
    """Distributed tactile skin telemetry buffers."""

    def __init__(self, num_envs: int, num_taxels: int, device: torch.device, dtype: torch.dtype) -> None:
        self.phi = torch.zeros((num_envs, num_taxels), device=device, dtype=dtype)
        self.penetration = torch.zeros((num_envs, num_taxels), device=device, dtype=dtype)
        self.normal_force = torch.zeros((num_envs, num_taxels), device=device, dtype=dtype)
        self.normals = torch.zeros((num_envs, num_taxels, 3), device=device, dtype=dtype)
        self.force_normal = torch.zeros((num_envs, num_taxels, 3), device=device, dtype=dtype)
        self.force_shear = torch.zeros((num_envs, num_taxels, 3), device=device, dtype=dtype)
        self.force_total = torch.zeros((num_envs, num_taxels, 3), device=device, dtype=dtype)
        self.contact_mask = torch.zeros((num_envs, num_taxels), device=device, dtype=torch.bool)
        self.mat_ids = torch.zeros((num_envs, num_taxels), device=device, dtype=torch.int32)


class TactileSensor:
    """IsaacLab wrapper around ``flexgraph.sensors.GpuTactileSkin``."""

    def __init__(self, cfg: TactileSensorCfg, sim: Any) -> None:
        self.cfg = cfg
        self.sim = sim
        self.device: torch.device = sim.device
        self.dtype: torch.dtype = sim.dtype
        self.num_envs: int = sim.num_envs
        body_names = [b.name for b in sim.graph.bodies]
        leaf = _strip_prim_pattern(cfg.prim_path)
        b_ids, _ = _match_regex_names(body_names, leaf)
        if not b_ids:
            b_ids = [0]

        base_pts = torch.tensor(cfg.local_taxel_pos, device=self.device, dtype=self.dtype).reshape(-1, 3)
        rep_pos = base_pts.repeat(len(b_ids), 1).contiguous()
        rep_bids = torch.repeat_interleave(
            torch.tensor(b_ids, device=self.device, dtype=torch.int32), base_pts.shape[0]
        ).contiguous()
        self.num_taxels = int(rep_pos.shape[0])
        self._local_pos = rep_pos
        self._body_ids_l = rep_bids.long()

        self._skin: GpuTactileSkin | None = None
        if self.device.type == 'cuda' and is_gpu_sensors_available():
            self._skin = GpuTactileSkin(
                sim.world,
                local_taxel_pos=rep_pos,
                taxel_body_ids=rep_bids,
                taxel_radius_m=float(cfg.taxel_radius_m),
                base_mu=float(cfg.base_mu),
                contact_model=str(cfg.contact_model),
                dtype=self.dtype,
                device=self.device,
            )

        self.data = TactileSensorData(self.num_envs, self.num_taxels, self.device, self.dtype)
        self.update(0.0)

    def update(self, dt: float) -> None:
        P = self.sim.P
        if self._skin is not None:
            res = self._skin.sense_from_bodies(self.sim.x[:, :P, :7], self.sim.v[:, :P, :6])
            self.data.phi = res.phi
            self.data.penetration = res.penetration
            self.data.normal_force = res.normal_force
            self.data.normals = res.normals
            self.data.force_normal = res.force_normal
            self.data.force_shear = res.force_shear
            self.data.force_total = res.force_total
            self.data.contact_mask = res.contact_mask
            self.data.mat_ids = res.mat_ids
            return

        # CPU SDF fallback
        bx = self.sim.x[:, self._body_ids_l, :3]
        bq = self.sim.x[:, self._body_ids_l, 3:7]
        pos_w = bx + quat_rotate(bq, self._local_pos[None].expand(self.num_envs, -1, -1))
        q = self.sim.world.query(pos_w)
        pen = (float(self.cfg.taxel_radius_m) - q.phi).clamp_min(0.0)
        fn = 5000.0 * pen
        f_n = fn[..., None] * q.normal
        self.data.phi = q.phi
        self.data.penetration = pen
        self.data.normal_force = fn
        self.data.normals = q.normal
        self.data.force_normal = f_n
        self.data.force_shear = torch.zeros_like(f_n)
        self.data.force_total = f_n
        self.data.contact_mask = pen > 0.0
        self.data.mat_ids = q.mat_id.to(dtype=torch.int32)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        self.update(0.0)


# ---------------------------------------------------------------------------
# 4. DepthCamera (GpuDepthCamera)
# ---------------------------------------------------------------------------
@configclass
class DepthCameraCfg:
    """Configuration for pinhole perspective GPU ``DepthCamera``."""

    prim_path: str = '{ENV_REGEX_NS}/Robot/torso_front'
    width: int = 32
    height: int = 24
    fov_y_deg: float = 60.0
    min_depth: float = 0.01
    max_depth: float = 10.0
    convention: str = 'robotics'
    offset_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    offset_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)  # (w, x, y, z)
    bvh: GpuTriangleBVH | None = None


class DepthCameraData:
    """Depth camera output tensors."""

    def __init__(self, num_envs: int, height: int, width: int, device: torch.device, dtype: torch.dtype) -> None:
        self.depth = torch.zeros((num_envs, height, width), device=device, dtype=dtype)
        self.normals = torch.zeros((num_envs, height, width, 3), device=device, dtype=dtype)
        self.points = torch.zeros((num_envs, height, width, 3), device=device, dtype=dtype)
        self.hit_mask = torch.zeros((num_envs, height, width), device=device, dtype=torch.bool)
        self.distances = torch.zeros((num_envs, height, width), device=device, dtype=dtype)


class DepthCamera:
    """IsaacLab-compatible wrapper over ``flexgraph.sensors.GpuDepthCamera``."""

    def __init__(self, cfg: DepthCameraCfg, sim: Any) -> None:
        self.cfg = cfg
        self.sim = sim
        self.device: torch.device = sim.device
        self.dtype: torch.dtype = sim.dtype
        self.num_envs: int = sim.num_envs

        body_names = [b.name for b in sim.graph.bodies]
        leaf = _strip_prim_pattern(cfg.prim_path)
        b_ids, _ = _match_regex_names(body_names, leaf)
        self.body_idx = int(b_ids[0]) if b_ids else 0

        q_off_xyzw = quat_wxyz_to_xyzw(torch.tensor(cfg.offset_quat, dtype=torch.float64))
        mesh_bvh = cfg.bvh if cfg.bvh is not None else getattr(sim, 'bvh', None)
        self._cam: GpuDepthCamera | None = None
        if self.device.type == 'cuda' and is_gpu_sensors_available():
            self._cam = GpuDepthCamera(
                world=sim.world,
                mesh=mesh_bvh,
                width=int(cfg.width),
                height=int(cfg.height),
                fov_y_deg=float(cfg.fov_y_deg),
                min_depth=float(cfg.min_depth),
                max_depth=float(cfg.max_depth),
                convention=str(cfg.convention),
                offset_pos=cfg.offset_pos,
                offset_quat=tuple(float(v) for v in q_off_xyzw.tolist()),
                dtype=self.dtype,
                device=self.device,
            )

        self.data = DepthCameraData(self.num_envs, int(cfg.height), int(cfg.width), self.device, self.dtype)
        self.update(0.0)

    def update(self, dt: float) -> None:
        if self._cam is not None:
            res = self._cam.sense(self.sim.x[:, self.body_idx, :7])
            self.data.depth = res.depth
            self.data.normals = res.normals
            self.data.points = res.points
            self.data.hit_mask = res.hit_mask
            self.data.distances = res.distances
        else:
            # Lightweight CPU fallback filling max_depth
            self.data.depth.fill_(float(self.cfg.max_depth))
            self.data.distances.fill_(float(self.cfg.max_depth))
            self.data.hit_mask.zero_()

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        self.update(0.0)
