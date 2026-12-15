"""Simulation configuration, terrain SDF/BVH builder, and unified ``SimulationContext``."""
from __future__ import annotations

from typing import Any, Sequence

import torch

from flexgraph.diff_gpu import DiffFlexGraphState, FlexGraphDiffGpuSolver, is_diff_gpu_available
from flexgraph.featherstone import FeatherstoneGpuSolver, JOINT_FREE, is_featherstone_gpu_available
from flexgraph.gpu_nvrtc import FlexGraphGpuSolver, is_gpu_nvrtc_available
from flexgraph.graph import RigidFlexGraph
from flexgraph.math3d import quat_conj, quat_rotate, unit
from flexgraph.rust_backend import create_solver
from flexgraph.sdf_world import (
    BoxObstacleSDF,
    ComposableSDFWorld,
    HeightFieldSDF,
    MAT_ACRYLIC_WALL,
    MAT_CARPET,
    MAT_GRAVEL,
    MAT_HARD_FLOOR,
    MAT_SOFT_SOIL,
    SDFPrimitive,
    SplineTubeSDF,
)
from flexgraph.sensors import (
    GpuTriangleBVH,
    is_gpu_sensors_available,
    make_corrugated_pipe_mesh,
    make_rubble_field_mesh,
    make_stairs_mesh,
)
from flexgraph.lab.utils import configclass, resolve_device, resolve_dtype

__all__ = [
    'SimulationCfg',
    'SimulationContext',
    'TerrainCfg',
]

_MAT_NAME_MAP: dict[str, int] = {
    'hard_floor': MAT_HARD_FLOOR,
    'acrylic_wall': MAT_ACRYLIC_WALL,
    'soft_soil': MAT_SOFT_SOIL,
    'carpet': MAT_CARPET,
    'gravel': MAT_GRAVEL,
}


def _resolve_mat_id(mat: int | str) -> int:
    if isinstance(mat, int):
        return mat
    key = str(mat).lower().strip()
    if key not in _MAT_NAME_MAP:
        raise ValueError(f'Unknown terrain material {mat!r}; expected int or one of {sorted(_MAT_NAME_MAP)}')
    return _MAT_NAME_MAP[key]


@configclass
class TerrainCfg:
    """Declarative SDF + optional GPU Triangle-BVH terrain generator.

    Supports ``'flat'``, ``'rough'``, ``'slope'``, ``'sinusoid'``, ``'stairs'``, ``'rubble'``,
    ``'corrugated_pipe'``, ``'spline_tube'``, and ``'custom'``.
    """

    terrain_type: str = 'flat'
    mat_id: int | str = MAT_HARD_FLOOR
    slope_x: float = 0.0
    slope_y: float = 0.0
    z_offset_m: float = 0.0
    wave_amp_m: float = 0.03
    wave_kx: float = 4.0
    wave_ky: float = 4.0

    # Stairs parameters
    num_steps: int = 8
    step_run: float = 0.25
    step_rise: float = 0.08
    stair_width: float = 1.5
    stair_start_x: float = 0.20

    # Rubble parameters
    rubble_size: tuple[float, float] = (4.0, 4.0)
    rubble_nx: int = 32
    rubble_ny: int = 32
    rubble_height: float = 0.08
    rubble_seed: int = 42

    # Pipe / spline tube parameters
    pipe_length: float = 2.0
    pipe_radius: float = 0.10
    corrugation_amp: float = 0.01
    corrugation_freq: float = 8.0
    control_points: tuple[tuple[float, float, float], ...] = (
        (0.0, 0.0, 0.12),
        (0.25, 0.0, 0.12),
        (0.50, 0.04, 0.125),
    )
    radii_m: float | tuple[float, ...] = 0.03

    build_mesh_bvh: bool | None = None
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    sdf_world: ComposableSDFWorld | None = None

    def build(
        self,
        *,
        device: str | torch.device = 'cpu',
        dtype: torch.dtype = torch.float32,
        gravity_override: tuple[float, float, float] | None = None,
    ) -> tuple[ComposableSDFWorld, GpuTriangleBVH | None]:
        """Build ``(ComposableSDFWorld, optional GpuTriangleBVH)`` for this terrain."""
        grav = tuple(float(g) for g in (gravity_override or self.gravity))
        if self.sdf_world is not None:
            world = self.sdf_world
            if gravity_override is not None:
                world = ComposableSDFWorld(
                    primitives=list(world.primitives),
                    materials=list(world.materials),
                    gravity_m_s2=grav,
                )
            return world, None

        t_type = str(self.terrain_type).lower().strip()
        mid = _resolve_mat_id(self.mat_id)
        dev = resolve_device(device)
        want_bvh = self.build_mesh_bvh
        if want_bvh is None:
            want_bvh = t_type in ('stairs', 'rubble', 'corrugated_pipe')
        can_bvh = bool(want_bvh and dev.type == 'cuda' and is_gpu_sensors_available())

        prims: list[SDFPrimitive] = []
        bvh: GpuTriangleBVH | None = None

        if t_type == 'flat':
            prims.append(HeightFieldSDF(z_offset_m=self.z_offset_m, mat_id=mid))
        elif t_type == 'slope':
            sx = self.slope_x if abs(self.slope_x) > 1e-12 or abs(self.slope_y) > 1e-12 else 0.12
            prims.append(HeightFieldSDF(slope_x=sx, slope_y=self.slope_y, z_offset_m=self.z_offset_m, mat_id=mid))
        elif t_type == 'rough':
            amp = float(self.wave_amp_m) if abs(self.wave_amp_m) > 1e-12 else 0.03
            prims.append(
                HeightFieldSDF(
                    slope_x=self.slope_x,
                    slope_y=self.slope_y,
                    wave_amp_m=amp,
                    wave_kx=self.wave_kx,
                    wave_ky=self.wave_ky,
                    z_offset_m=self.z_offset_m,
                    mat_id=mid,
                )
            )
            if can_bvh and bool(self.build_mesh_bvh):
                verts, faces = make_rubble_field_mesh(
                    size_x=float(self.rubble_size[0]),
                    size_y=float(self.rubble_size[1]),
                    nx=int(self.rubble_nx),
                    ny=int(self.rubble_ny),
                    height_scale=float(self.rubble_height),
                    seed=int(self.rubble_seed),
                    center=(0.0, 0.0, float(self.z_offset_m)),
                    device='cpu',
                    dtype=torch.float32,
                )
                bvh = GpuTriangleBVH(verts, faces, mat_ids=mid, device=dev)
        elif t_type == 'sinusoid':
            prims.append(
                HeightFieldSDF(
                    slope_x=self.slope_x,
                    slope_y=self.slope_y,
                    wave_amp_m=self.wave_amp_m,
                    wave_kx=self.wave_kx,
                    wave_ky=self.wave_ky,
                    z_offset_m=self.z_offset_m,
                    mat_id=mid,
                )
            )
        elif t_type == 'stairs':
            prims.append(HeightFieldSDF(z_offset_m=self.z_offset_m, mat_id=mid))
            for k in range(int(self.num_steps)):
                cx = float(self.stair_start_x) + (k + 0.5) * float(self.step_run)
                h_k = (k + 1) * float(self.step_rise)
                prims.append(
                    BoxObstacleSDF(
                        center=(cx, 0.0, float(self.z_offset_m) + 0.5 * h_k),
                        half_extents=(0.5 * float(self.step_run), 0.5 * float(self.stair_width), 0.5 * h_k),
                        mat_id=mid,
                    )
                )
            if can_bvh:
                verts, faces = make_stairs_mesh(
                    num_steps=int(self.num_steps),
                    step_run=float(self.step_run),
                    step_rise=float(self.step_rise),
                    width=float(self.stair_width),
                    start_x=float(self.stair_start_x),
                    base_z=float(self.z_offset_m),
                    device='cpu',
                    dtype=torch.float32,
                )
                bvh = GpuTriangleBVH(verts, faces, mat_ids=mid, device=dev)
        elif t_type == 'rubble':
            prims.append(
                HeightFieldSDF(
                    slope_x=self.slope_x,
                    slope_y=self.slope_y,
                    wave_amp_m=0.25 * float(self.rubble_height),
                    wave_kx=4.0,
                    wave_ky=4.0,
                    z_offset_m=self.z_offset_m,
                    mat_id=mid,
                )
            )
            if can_bvh:
                verts, faces = make_rubble_field_mesh(
                    size_x=float(self.rubble_size[0]),
                    size_y=float(self.rubble_size[1]),
                    nx=int(self.rubble_nx),
                    ny=int(self.rubble_ny),
                    height_scale=float(self.rubble_height),
                    seed=int(self.rubble_seed),
                    center=(0.0, 0.0, float(self.z_offset_m)),
                    device='cpu',
                    dtype=torch.float32,
                )
                bvh = GpuTriangleBVH(verts, faces, mat_ids=mid, device=dev)
        elif t_type == 'corrugated_pipe':
            r_m = float(self.pipe_radius)
            prims.append(
                SplineTubeSDF(
                    control_points=[(0.0, 0.0, r_m), (float(self.pipe_length), 0.0, r_m)],
                    radii_m=r_m,
                    samples_per_span=8,
                    funnel_len_m=0.0,
                    funnel_flare_m=0.0,
                    mat_id=mid,
                )
            )
            if can_bvh:
                verts, faces = make_corrugated_pipe_mesh(
                    length=float(self.pipe_length),
                    radius_m=r_m,
                    corrugation_amp_m=float(self.corrugation_amp),
                    corrugation_freq=float(self.corrugation_freq),
                    center_yz=(0.0, r_m),
                    device='cpu',
                    dtype=torch.float32,
                )
                bvh = GpuTriangleBVH(verts, faces, mat_ids=mid, device=dev)
        elif t_type == 'spline_tube':
            rad_arg: float | list[float] = (
                list(self.radii_m) if isinstance(self.radii_m, (tuple, list)) else float(self.radii_m)
            )
            prims.append(
                SplineTubeSDF(
                    control_points=[tuple(p) for p in self.control_points],
                    radii_m=rad_arg,
                    samples_per_span=8,
                    funnel_len_m=0.0,
                    funnel_flare_m=0.0,
                    mat_id=mid,
                )
            )
        elif t_type == 'custom':
            prims.append(HeightFieldSDF(z_offset_m=self.z_offset_m, mat_id=mid))
        else:
            raise ValueError(
                f"Unknown terrain_type {self.terrain_type!r}; expected one of "
                "('flat', 'rough', 'slope', 'sinusoid', 'stairs', 'rubble', 'corrugated_pipe', 'spline_tube', 'custom')"
            )

        world = ComposableSDFWorld(primitives=prims, gravity_m_s2=grav)
        return world, bvh


@configclass
class SimulationCfg:
    """Configuration for ``SimulationContext`` spanning GPU NVRTC, Diff-GPU, Rust, and Python solvers."""

    dt: float = 0.001
    render_interval: int = 1
    substeps: int = 1
    device: str = 'cuda'
    backend: str = 'gpu_nvrtc'       # 'gpu_nvrtc' | 'featherstone' | 'auto_gpu' | 'diff_gpu' | 'rust' | 'python' | 'auto'
    physics_dtype: str = 'float32'   # 'float32' | 'float64'
    use_cuda_graph: bool = True
    enable_body_collision: bool = True
    enable_self_contact: bool = False
    implicit_contact: bool = True
    use_kelvin_normal: bool = False
    differentiable: bool = False
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    body_collision_k: float = 2500.0
    body_collision_c: float = 12.0
    body_collision_mu: float = 0.40
    self_contact_stiffness: float = 1500.0
    world_fixed_inertia: bool | None = None
    pgs_iters: int = 8
    erp: float = 0.25
    cfm: float = 1e-6
    speculative_margin: float = 0.002
    max_contacts: int = 16
    max_baumgarte_vel: float = 2.0
    terrain: TerrainCfg = TerrainCfg()


class SimulationContext:
    """IsaacLab-style simulation context wrapping FlexGraph solvers and continuum worlds."""

    def __init__(
        self,
        cfg: SimulationCfg | None = None,
        *,
        graph: RigidFlexGraph | None = None,
        world: ComposableSDFWorld | None = None,
        bvh: GpuTriangleBVH | None = None,
        num_envs: int = 1,
    ) -> None:
        self.cfg: SimulationCfg = cfg if cfg is not None else SimulationCfg()
        self.device: torch.device = resolve_device(self.cfg.device)
        self.dtype: torch.dtype = resolve_dtype(self.cfg.physics_dtype)
        self.dt: float = float(self.cfg.dt)
        self.physics_dt: float = self.dt
        self.num_envs: int = int(num_envs)
        self.batch: int = self.num_envs

        if world is None:
            built_world, built_bvh = self.cfg.terrain.build(
                device=self.device,
                dtype=self.dtype,
                gravity_override=self.cfg.gravity,
            )
            self.world: ComposableSDFWorld = built_world
            self.bvh: GpuTriangleBVH | None = bvh if bvh is not None else built_bvh
        else:
            self.world = world
            self.bvh = bvh

        self.graph: RigidFlexGraph | None = None
        self.solver: Any = None
        self.active_backend: str = 'uninitialized'
        self.is_differentiable: bool = bool(
            self.cfg.differentiable or str(self.cfg.backend).lower().strip() == 'diff_gpu'
        )
        self.diff_state: DiffFlexGraphState | None = None
        self.diff_params: torch.Tensor | None = None
        self._diff_act_target: torch.Tensor | None = None
        self._diff_rest: torch.Tensor | None = None
        self._diff_site_zeros: torch.Tensor | None = None
        self._diff_jnt_zeros: torch.Tensor | None = None
        self._diff_sc_zeros: torch.Tensor | None = None

        self._continuum_solvers: list[Any] = []
        self._continuum_coupled_flags: list[bool] = []
        self.multi_physics_world: Any = None
        self.last_body_wrench: torch.Tensor | None = None
        self._is_featherstone: bool = False
        self._fs_free_roots: list[tuple[int, int, int]] = []
        self._fs_free_graph_ids: torch.Tensor | None = None
        self._fs_act_q_cols: torch.Tensor | None = None
        self._fs_snap_root_x: torch.Tensor | None = None
        self._fs_snap_root_v: torch.Tensor | None = None
        self._fs_snap_act_state: torch.Tensor | None = None

        if graph is not None:
            self.build_solver(graph, num_envs=self.num_envs, world=self.world, bvh=self.bvh)

    def build_solver(
        self,
        graph: RigidFlexGraph,
        *,
        num_envs: int | None = None,
        world: ComposableSDFWorld | None = None,
        bvh: GpuTriangleBVH | None = None,
    ) -> Any:
        """Instantiate the configured FlexGraph backend solver for ``graph``."""
        if num_envs is not None:
            self.num_envs = int(num_envs)
            self.batch = self.num_envs
        if world is not None:
            self.world = world
        if bvh is not None:
            self.bvh = bvh

        self.graph = graph
        req_backend = str(self.cfg.backend).lower().strip()
        is_diff = bool(self.cfg.differentiable or req_backend == 'diff_gpu')
        self.is_differentiable = is_diff

        if is_diff:
            if self.device.type != 'cuda' or not is_diff_gpu_available():
                raise RuntimeError(
                    'Differentiable simulation (backend="diff_gpu" / differentiable=True) requires CUDA + NVRTC.'
                )
            self.solver = FlexGraphDiffGpuSolver(
                graph,
                world=self.world,
                batch=self.num_envs,
                dt=self.dt,
                device=self.device,
                dtype=self.dtype,
                implicit_contact=self.cfg.implicit_contact,
                use_kelvin_normal=self.cfg.use_kelvin_normal,
                enable_self_contact=self.cfg.enable_self_contact,
                self_contact_stiffness=self.cfg.self_contact_stiffness,
                enable_body_collision=self.cfg.enable_body_collision,
                body_collision_k=self.cfg.body_collision_k,
                body_collision_c=self.cfg.body_collision_c,
                body_collision_mu=self.cfg.body_collision_mu,
                world_fixed_inertia=self.cfg.world_fixed_inertia,
            )
            self.active_backend = 'diff_gpu_nvrtc'
            self.diff_state = self.solver.initial_state()
            self.diff_params = self.solver.default_diff_params()
            self._diff_act_target = torch.zeros(
                (self.num_envs, self.solver.n_actuators), device=self.device, dtype=self.dtype
            )
            self._diff_rest = self.solver.rest_x[None].expand(self.num_envs, -1, -1).contiguous()
            self._diff_site_zeros = torch.zeros(
                (self.num_envs, self.solver.n_sites), device=self.device, dtype=self.dtype
            )
            self._diff_jnt_zeros = torch.zeros(
                (self.num_envs, self.solver.n_joints), device=self.device, dtype=self.dtype
            )
            self._diff_sc_zeros = torch.zeros((self.num_envs,), device=self.device, dtype=self.dtype)
            return self.solver

        eff_backend = req_backend
        if eff_backend in ('gpu_nvrtc', 'nvrtc', 'gpu', 'auto'):
            if self.device.type == 'cuda' and is_gpu_nvrtc_available():
                eff_backend = 'gpu_nvrtc'
            else:
                eff_backend = 'python'
        elif eff_backend in ('featherstone', 'featherstone_gpu', 'fs_gpu'):
            if self.device.type == 'cuda' and is_featherstone_gpu_available():
                eff_backend = 'featherstone'
            else:
                eff_backend = 'python'
        elif eff_backend in ('auto_gpu', 'gpu_auto'):
            if self.device.type == 'cuda' and (is_featherstone_gpu_available() or is_gpu_nvrtc_available()):
                eff_backend = 'auto_gpu'
            else:
                eff_backend = 'python'

        common_kw: dict[str, Any] = {
            'world': self.world,
            'batch': self.num_envs,
            'dt': self.dt,
            'device': self.device,
            'dtype': self.dtype,
            'implicit_contact': self.cfg.implicit_contact,
            'use_kelvin_normal': self.cfg.use_kelvin_normal,
            'enable_self_contact': self.cfg.enable_self_contact,
            'self_contact_stiffness': self.cfg.self_contact_stiffness,
            'enable_body_collision': self.cfg.enable_body_collision,
            'body_collision_k': self.cfg.body_collision_k,
            'body_collision_c': self.cfg.body_collision_c,
            'body_collision_mu': self.cfg.body_collision_mu,
            'world_fixed_inertia': self.cfg.world_fixed_inertia,
        }
        if eff_backend in ('gpu_nvrtc', 'featherstone', 'auto_gpu'):
            common_kw['use_cuda_graph'] = bool(self.cfg.use_cuda_graph)
        if eff_backend in ('featherstone', 'auto_gpu'):
            common_kw['pgs_iters'] = int(self.cfg.pgs_iters)
            common_kw['erp'] = float(self.cfg.erp)
            common_kw['cfm'] = float(self.cfg.cfm)
            common_kw['speculative_margin'] = float(self.cfg.speculative_margin)
            common_kw['max_contacts'] = int(self.cfg.max_contacts)
            common_kw['max_baumgarte_vel'] = float(self.cfg.max_baumgarte_vel)
            common_kw['bvh'] = self.bvh

        self.solver = create_solver(graph, backend=eff_backend, **common_kw)
        self.active_backend = getattr(self.solver, 'active_backend', eff_backend)
        self._configure_featherstone_bridge()
        return self.solver

    def _configure_featherstone_bridge(self) -> None:
        self._is_featherstone = isinstance(self.solver, FeatherstoneGpuSolver)
        self._fs_free_roots = []
        self._fs_free_graph_ids = None
        self._fs_act_q_cols = None
        self._fs_snap_root_x = None
        self._fs_snap_root_v = None
        self._fs_snap_act_state = None
        if not self._is_featherstone or self.solver is None:
            return
        tree = self.solver.tree
        g_ids: list[int] = []
        for tb in range(tree.n_bodies):
            if tree.joint_type[tb] == JOINT_FREE:
                gb = int(tree.tree_to_graph_body[tb])
                self._fs_free_roots.append((gb, int(tree.q_offset[tb]), int(tree.v_offset[tb])))
                g_ids.append(gb)
        if g_ids:
            self._fs_free_graph_ids = torch.tensor(g_ids, device=self.device, dtype=torch.long)
        if self.solver.n_act > 0:
            self._fs_act_q_cols = torch.tensor(tree.q_idx_of_act, device=self.device, dtype=torch.long)
        self._fs_snapshot_state()

    def _fs_snapshot_state(self) -> None:
        if not self._is_featherstone or self.solver is None:
            return
        if self._fs_free_graph_ids is not None and self._fs_free_graph_ids.numel() > 0:
            self._fs_snap_root_x = self.solver.x[:, self._fs_free_graph_ids, :].clone()
            self._fs_snap_root_v = self.solver.v[:, self._fs_free_graph_ids, :].clone()
        else:
            self._fs_snap_root_x = None
            self._fs_snap_root_v = None
        if self.solver.n_act > 0:
            self._fs_snap_act_state = self.solver.act_state.clone()
        else:
            self._fs_snap_act_state = None

    def _fs_sync_external_edits(self) -> None:
        """Propagate external Cartesian/joint mutations (pushes, root/joint resets) into Featherstone (q, qd) with zero host sync."""
        if not self._is_featherstone or self.solver is None:
            return
        s = self.solver
        if self._fs_free_roots and self._fs_snap_root_x is not None and self._fs_snap_root_v is not None:
            assert self._fs_free_graph_ids is not None
            cur_rx_all = s.x[:, self._fs_free_graph_ids, :]
            cur_rv_all = s.v[:, self._fs_free_graph_ids, :]
            for idx, (_gb, qo, vo) in enumerate(self._fs_free_roots):
                cur_rx = cur_rx_all[:, idx, :]
                snap_rx = self._fs_snap_root_x[:, idx, :]
                dx_m = (cur_rx - snap_rx).abs().amax(dim=-1) > 1e-12
                cur_q_root = s.q[:, qo : qo + 7]
                new_q_root = torch.cat((cur_rx[:, :3], unit(cur_rx[:, 3:7])), dim=-1)
                eff_q_root = torch.where(dx_m[:, None], new_q_root, cur_q_root)
                s.q[:, qo : qo + 7] = eff_q_root

                cur_rv = cur_rv_all[:, idx, :]
                snap_rv = self._fs_snap_root_v[:, idx, :]
                dv_m = (cur_rv - snap_rv).abs().amax(dim=-1) > 1e-12
                need_v = dv_m | dx_m
                q_inv = quat_conj(eff_q_root[:, 3:7])
                wb = quat_rotate(q_inv, cur_rv[:, 3:6])
                vb = quat_rotate(q_inv, cur_rv[:, 0:3])
                new_qd_root = torch.cat((wb, vb), dim=-1)
                cur_qd_root = s.qd[:, vo : vo + 6]
                s.qd[:, vo : vo + 6] = torch.where(need_v[:, None], new_qd_root, cur_qd_root)

        if s.n_act > 0 and self._fs_snap_act_state is not None and self._fs_act_q_cols is not None:
            cur_as = s.act_state
            da_m = (cur_as - self._fs_snap_act_state).abs() > 1e-12
            cur_jq = s.q[:, self._fs_act_q_cols]
            s.q[:, self._fs_act_q_cols] = torch.where(da_m, cur_as, cur_jq)

    def attach_continuum_solvers(
        self,
        solvers: Sequence[Any],
        couple_flags: Sequence[bool] | None = None,
    ) -> None:
        """Attach GPU continuum solvers (optionally two-way coupled via ``MultiPhysicsWorld``)."""
        self._continuum_solvers = list(solvers)
        if couple_flags is None:
            self._continuum_coupled_flags = [True] * len(self._continuum_solvers)
        else:
            self._continuum_coupled_flags = [bool(f) for f in couple_flags]
        self.multi_physics_world = None
        if not self._continuum_solvers:
            return
        if isinstance(self.solver, FlexGraphGpuSolver) and any(self._continuum_coupled_flags):
            from flexgraph.continuum import (
                ClothShellGpuSolver,
                GranularDemGpuSolver,
                MlsMpmSoilGpuSolver,
                MultiPhysicsWorld,
                SoftTetGpuSolver,
            )

            softs, cloths, dem, mpm = [], [], None, None
            for cs, do_c in zip(self._continuum_solvers, self._continuum_coupled_flags):
                if not do_c:
                    continue
                if isinstance(cs, SoftTetGpuSolver):
                    softs.append(cs)
                elif isinstance(cs, ClothShellGpuSolver):
                    cloths.append(cs)
                elif isinstance(cs, GranularDemGpuSolver) and dem is None:
                    dem = cs
                elif isinstance(cs, MlsMpmSoilGpuSolver) and mpm is None:
                    mpm = cs
            if softs or cloths or dem is not None or mpm is not None:
                self.multi_physics_world = MultiPhysicsWorld(
                    self.world,
                    robot=self.solver,
                    soft_bodies=softs,
                    cloths=cloths,
                    dem=dem,
                    mpm=mpm,
                )

    # Unified solver state views
    @property
    def x(self) -> torch.Tensor:
        if self.is_differentiable:
            assert self.diff_state is not None
            return self.diff_state.x
        return self.solver.x

    @property
    def v(self) -> torch.Tensor:
        if self.is_differentiable:
            assert self.diff_state is not None
            return self.diff_state.v
        return self.solver.v

    @property
    def rest(self) -> torch.Tensor:
        if self.is_differentiable:
            assert self._diff_rest is not None
            return self._diff_rest
        return self.solver.rest

    @property
    def act_state(self) -> torch.Tensor:
        if self.is_differentiable:
            assert self.diff_state is not None
            return self.diff_state.act_state
        return self.solver.act_state

    @property
    def act_target(self) -> torch.Tensor:
        if self.is_differentiable:
            assert self._diff_act_target is not None
            return self._diff_act_target
        return self.solver.act_target

    @property
    def tendon_tensions(self) -> torch.Tensor:
        if self.is_differentiable:
            assert self.diff_state is not None
            return self.diff_state.ten_tens
        return self.solver.tendon_tensions

    @property
    def joint_torques(self) -> torch.Tensor:
        if self.is_differentiable:
            assert self._diff_jnt_zeros is not None
            return self._diff_jnt_zeros
        return self.solver.joint_torques

    @property
    def last_site_normal(self) -> torch.Tensor:
        if self.is_differentiable:
            assert self._diff_site_zeros is not None
            return self._diff_site_zeros
        return self.solver.last_site_normal

    @property
    def last_self_contact_energy(self) -> torch.Tensor:
        if self.is_differentiable:
            assert self._diff_sc_zeros is not None
            return self._diff_sc_zeros
        return self.solver.last_self_contact_energy

    @property
    def failed_mask(self) -> torch.Tensor:
        if self.solver is None:
            return torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        fm = getattr(self.solver, 'failed_mask', None)
        if fm is not None:
            return fm
        return torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)

    @property
    def P(self) -> int:
        return int(self.solver.P) if self.solver is not None else 0

    @property
    def D(self) -> int:
        return int(self.solver.D) if self.solver is not None else 0

    @property
    def n_actuators(self) -> int:
        return int(self.solver.n_actuators) if self.solver is not None else 0

    @property
    def n_sites(self) -> int:
        return int(self.solver.n_sites) if self.solver is not None else 0

    def reset(self, *, settle_steps: int = 0) -> None:
        """Reset all environments and continuum solvers to rest configuration."""
        if self.solver is not None:
            if self.is_differentiable:
                self.diff_state = self.solver.initial_state(settle_steps=settle_steps)
                if self.diff_params is None:
                    self.diff_params = self.solver.default_diff_params()
                assert self._diff_act_target is not None
                self._diff_act_target = torch.zeros_like(self._diff_act_target)
            else:
                self.solver.reset()
                self._fs_snapshot_state()
        for cs in self._continuum_solvers:
            cs.reset()
        self.last_body_wrench = None

    def reset_envs(self, env_mask: torch.Tensor | Sequence[int]) -> None:
        """Selectively reset environments indicated by a boolean mask ``[B]`` or integer indices."""
        mask = self._coerce_env_mask(env_mask)
        if self.solver is not None:
            if self.is_differentiable:
                assert self.diff_state is not None
                base = self.solver.initial_state()
                self.diff_state = self.diff_state.where_reset(mask, base)
                if self._diff_act_target is not None:
                    self._diff_act_target = torch.where(
                        mask[:, None], torch.zeros_like(self._diff_act_target), self._diff_act_target
                    )
            elif hasattr(self.solver, 'reset_envs'):
                self._fs_sync_external_edits()
                self.solver.reset_envs(mask)
                self._fs_snapshot_state()
            elif bool(mask.all().item()):
                self.solver.reset()
            elif bool(mask.any().item()):
                s = self.solver
                s.x[mask] = s.rest[mask]
                s.v[mask] = 0.0
                s.act_state[mask] = 0.0
                s.act_target[mask] = 0.0
                s.tendon_tensions[mask] = 0.0
                s.joint_torques[mask] = 0.0
                s.last_site_normal[mask] = 0.0
                s.last_self_contact_energy[mask] = 0.0
                if hasattr(s, 'contact_state'):
                    s.contact_state.rut[mask] = 0.0
                    s.contact_state.memory[mask] = 0.0
                    s.contact_state.spin[mask] = 0.0
                    s.contact_state.angle[mask] = 0.0
                    s.contact_state.ratchet_play[mask] = 0.0

        for cs in self._continuum_solvers:
            if bool(mask.all().item()):
                cs.reset()
            elif bool(mask.any().item()):
                if hasattr(cs, 'rest_verts'):
                    cs.x[mask] = cs.rest_verts[None]
                elif hasattr(cs, '_init_pos'):
                    cs.x[mask] = cs._init_pos[mask]
                cs.v[mask] = 0.0
                if hasattr(cs, 'omega'):
                    cs.omega[mask] = 0.0
                if hasattr(cs, 'C'):
                    cs.C[mask] = 0.0
                if hasattr(cs, 'F'):
                    eye9 = torch.eye(3, device=cs.device, dtype=cs.dtype).reshape(1, 1, 9)
                    cs.F[mask] = eye9

    def _coerce_env_mask(self, env_mask: torch.Tensor | Sequence[int] | Sequence[bool]) -> torch.Tensor:
        if isinstance(env_mask, torch.Tensor):
            if env_mask.dtype == torch.bool and env_mask.shape == (self.num_envs,):
                return env_mask.to(device=self.device)
            ids = env_mask.to(device=self.device, dtype=torch.long).reshape(-1)
            mask = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
            if ids.numel() > 0:
                mask[ids] = True
            return mask
        t = torch.as_tensor(list(env_mask), device=self.device)
        if t.dtype == torch.bool and t.shape == (self.num_envs,):
            return t
        mask = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        if t.numel() > 0:
            mask[t.long()] = True
        return mask

    def step(
        self,
        targets: torch.Tensor | None = None,
        substeps: int | None = None,
    ) -> None:
        """Advance physics by ``substeps`` (default ``cfg.substeps``) steps of size ``cfg.dt``."""
        n_sub = max(1, int(self.cfg.substeps if substeps is None else substeps))
        dt_tot = self.dt * n_sub

        if self.is_differentiable:
            assert self.solver is not None and self.diff_state is not None
            tgt = self._diff_act_target if targets is None else targets
            if tgt is not None:
                self._diff_act_target = tgt
            self.diff_state = self.solver.step_diff(
                self.diff_state,
                tgt,
                self.diff_params,
                substeps=n_sub,
            )
            return

        if self.multi_physics_world is not None:
            self.last_body_wrench = self.multi_physics_world.step(
                dt=dt_tot,
                targets=targets,
                coupling_substeps=n_sub,
            )
            coupled = set()
            mpw = self.multi_physics_world
            coupled.update(id(s) for s in mpw.soft_bodies)
            coupled.update(id(s) for s in mpw.cloths)
            if mpw.dem is not None:
                coupled.add(id(mpw.dem))
            if mpw.mpm is not None:
                coupled.add(id(mpw.mpm))
            for cs in self._continuum_solvers:
                if id(cs) not in coupled:
                    cs.step(dt=dt_tot)
            return

        if self.solver is not None:
            self._fs_sync_external_edits()
            self.solver.step(targets, steps=n_sub)
            self._fs_snapshot_state()
        for cs in self._continuum_solvers:
            cs.step(dt=dt_tot)

    def apply_domain_rand(
        self,
        env_mask: torch.Tensor | Sequence[bool] | Sequence[int],
        *,
        mass_scale: torch.Tensor | float | None = None,
        mu_scale: torch.Tensor | float | None = None,
        rolling_scale: torch.Tensor | float | None = None,
        clutch_drag: torch.Tensor | float | None = None,
        beam_stiffness_scale: torch.Tensor | float | None = None,
        tendon_stiffness_scale: torch.Tensor | float | None = None,
        tendon_slack_delta: torch.Tensor | float | None = None,
        joint_kp_scale: torch.Tensor | float | None = None,
        joint_kd_scale: torch.Tensor | float | None = None,
    ) -> None:
        """Apply FlexGraph 9-parameter GPU domain randomization without CPU-GPU sync."""
        if self.solver is None:
            return
        mask = self._coerce_env_mask(env_mask)
        if self.is_differentiable:
            base = self.diff_params if self.diff_params is not None else self.solver.default_diff_params()
            cur = self.solver.pack_diff_params(
                base,
                beam_E_scale=beam_stiffness_scale,
                body_mass_scale=mass_scale,
                contact_mu_scale=mu_scale,
                joint_kp_scale=joint_kp_scale,
            )
            self.diff_params = torch.where(mask[:, None], cur, base)
            return

        if hasattr(self.solver, 'apply_domain_rand'):
            self.solver.apply_domain_rand(
                mask,
                mass_scale=mass_scale,
                mu_scale=mu_scale,
                rolling_scale=rolling_scale,
                clutch_drag=clutch_drag,
                beam_stiffness_scale=beam_stiffness_scale,
                tendon_stiffness_scale=tendon_stiffness_scale,
                tendon_slack_delta=tendon_slack_delta,
                joint_kp_scale=joint_kp_scale,
                joint_kd_scale=joint_kd_scale,
            )

    def close(self) -> None:
        """Release backend solver resources and CUDA graphs."""
        if self.solver is not None and hasattr(self.solver, 'close'):
            self.solver.close()
