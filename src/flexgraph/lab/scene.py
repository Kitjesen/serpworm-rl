"""Declarative ``InteractiveSceneCfg`` and ``InteractiveScene`` unifying rigid-flex graphs, continuum & sensors."""
from __future__ import annotations

import dataclasses
from typing import Any, Sequence

import torch

from flexgraph.graph import ContactSiteSpec, RigidBodySpec, RigidFlexGraph
from flexgraph.lab.assets import (
    Articulation,
    ArticulationCfg,
    DeformableObject,
    DeformableObjectCfg,
    RigidObject,
    RigidObjectCfg,
    _normalize_quat_input,
)
from flexgraph.lab.sensors import (
    ContactSensor,
    ContactSensorCfg,
    DepthCamera,
    DepthCameraCfg,
    RayCaster,
    RayCasterCfg,
    TactileSensor,
    TactileSensorCfg,
)
from flexgraph.lab.sim import SimulationCfg, SimulationContext, TerrainCfg
from flexgraph.lab.utils import configclass

__all__ = [
    'InteractiveScene',
    'InteractiveSceneCfg',
]

_ENTITY_CFG_TYPES = (
    ArticulationCfg,
    RigidObjectCfg,
    DeformableObjectCfg,
    ContactSensorCfg,
    RayCasterCfg,
    TactileSensorCfg,
    DepthCameraCfg,
)


def _iter_scene_items(cfg: Any) -> list[tuple[str, Any]]:
    """Collect declared dataclass fields and dynamically attached entity configs in definition order."""
    items: dict[str, Any] = {}
    if dataclasses.is_dataclass(cfg):
        for f in dataclasses.fields(cfg):
            items[f.name] = getattr(cfg, f.name)
    for k, v in vars(cfg).items():
        if not k.startswith('_') and k not in items:
            items[k] = v
    return [(k, v) for k, v in items.items() if isinstance(v, _ENTITY_CFG_TYPES)]


@configclass
class InteractiveSceneCfg:
    """Base configuration for ``InteractiveScene``; subclasses add assets and sensors as fields."""

    num_envs: int = 1
    env_spacing: float = 2.0
    replicate_physics: bool = True
    terrain: TerrainCfg | None = None


class InteractiveScene:
    """Builds and synchronizes articulated robots, rigid objects, continuum solvers, and GPU sensors."""

    def __init__(
        self,
        cfg: InteractiveSceneCfg,
        sim: SimulationContext | None = None,
        *,
        sim_cfg: SimulationCfg | None = None,
    ) -> None:
        self.cfg = cfg
        self.num_envs: int = int(cfg.num_envs)
        if self.num_envs < 1:
            raise ValueError(f'num_envs must be >= 1, got {self.num_envs}')

        if sim is not None:
            self.sim = sim
            self.sim.num_envs = self.num_envs
            self.sim.batch = self.num_envs
        else:
            scfg = sim_cfg if sim_cfg is not None else SimulationCfg()
            if cfg.terrain is not None:
                scfg = scfg.replace(terrain=cfg.terrain)
            self.sim = SimulationContext(scfg, num_envs=self.num_envs)

        self.device: torch.device = self.sim.device
        self.dtype: torch.dtype = self.sim.dtype
        self.env_origins = torch.zeros((self.num_envs, 3), device=self.device, dtype=self.dtype)

        items = _iter_scene_items(cfg)
        art_cfgs = [(k, v) for k, v in items if isinstance(v, ArticulationCfg)]
        rigid_cfgs = [(k, v) for k, v in items if isinstance(v, RigidObjectCfg)]
        deform_cfgs = [(k, v) for k, v in items if isinstance(v, DeformableObjectCfg)]
        sensor_cfgs = [
            (k, v)
            for k, v in items
            if isinstance(v, (ContactSensorCfg, RayCasterCfg, TactileSensorCfg, DepthCameraCfg))
        ]

        self.articulations: dict[str, Articulation] = {}
        self.rigid_objects: dict[str, RigidObject] = {}
        self.deformable_objects: dict[str, DeformableObject] = {}
        self.sensors: dict[str, Any] = {}
        self._all_entities: dict[str, Any] = {}

        # 1. Assemble unified RigidFlexGraph from ArticulationCfg(s) + RigidObjectCfg(s)
        graph: RigidFlexGraph | None = None
        art_graphs: dict[str, RigidFlexGraph] = {}
        if art_cfgs:
            primary_name, primary_cfg = art_cfgs[0]
            graph = primary_cfg.build_graph()
            art_graphs[primary_name] = graph
            if len(art_cfgs) > 1:
                raise ValueError(
                    'InteractiveScene currently supports 1 primary ArticulationCfg per coupled RigidFlexGraph.'
                )

        rigid_body_indices: dict[str, int] = {}
        for rname, rcfg in rigid_cfgs:
            if graph is None:
                graph = RigidFlexGraph(name='rigid_scene', bodies=[], beams=[])
            idx = next((i for i, b in enumerate(graph.bodies) if b.name == rcfg.body_name), None)
            if idx is None:
                if not rcfg.spawn_if_missing and art_cfgs:
                    raise ValueError(
                        f"RigidObjectCfg {rname!r} targets body {rcfg.body_name!r}, which was not found in "
                        f"graph bodies {[b.name for b in graph.bodies]} (set spawn_if_missing=True to inject it)."
                    )
                r_obj = float(rcfg.radius_m if rcfg.radius_m is not None else 0.03)
                m_obj = float(rcfg.mass_kg if rcfg.mass_kg is not None else 0.05)
                i_obj = 0.4 * m_obj * r_obj * r_obj
                pos = rcfg.init_state.pos if rcfg.init_state.pos is not None else (0.0, 0.0, r_obj)
                if rcfg.init_state.rot is not None:
                    q_xyzw = _normalize_quat_input(
                        torch.tensor(rcfg.init_state.rot, dtype=torch.float64), 'wxyz'
                    ).tolist()
                else:
                    q_xyzw = [0.0, 0.0, 0.0, 1.0]
                idx = len(graph.bodies)
                graph.bodies.append(
                    RigidBodySpec(
                        name=rcfg.body_name,
                        mass_kg=m_obj,
                        inertia_diag=(i_obj, i_obj, i_obj),
                        rest_pose_7d=(float(pos[0]), float(pos[1]), float(pos[2]), *q_xyzw),
                        fixed=False,
                        collision_radius_m=r_obj,
                        tags=(rcfg.body_name,),
                    )
                )
                graph.contact_sites.append(
                    ContactSiteSpec(
                        name=f'{rcfg.body_name}_pad',
                        owner_body=idx,
                        local_pos=(0.0, 0.0, 0.0),
                        contact_mode='isotropic_pad',
                        radius_m=r_obj,
                        patch_radius_m=0.6 * r_obj,
                        mu_fwd=float(rcfg.collision_mu),
                        mu_rev=float(rcfg.collision_mu),
                        mu_lat=float(rcfg.collision_mu),
                    )
                )
            else:
                bd = graph.bodies[idx]
                if rcfg.radius_m is not None:
                    bd.collision_radius_m = float(rcfg.radius_m)
                    for site in graph.contact_sites:
                        if int(site.owner_body) == idx:
                            site.radius_m = float(rcfg.radius_m)
                if rcfg.mass_kg is not None:
                    old_m = max(float(bd.mass_kg), 1e-9)
                    new_m = float(rcfg.mass_kg)
                    scale = new_m / old_m
                    bd.mass_kg = new_m
                    bd.inertia_diag = tuple(float(v) * scale for v in bd.inertia_diag)
                if rcfg.init_state.pos is not None or rcfg.init_state.rot is not None:
                    cur_p = bd.rest_pose_7d
                    new_pos = rcfg.init_state.pos if rcfg.init_state.pos is not None else cur_p[:3]
                    if rcfg.init_state.rot is not None:
                        new_q = _normalize_quat_input(
                            torch.tensor(rcfg.init_state.rot, dtype=torch.float64), 'wxyz'
                        ).tolist()
                    else:
                        new_q = list(cur_p[3:7])
                    bd.rest_pose_7d = (
                        float(new_pos[0]), float(new_pos[1]), float(new_pos[2]),
                        float(new_q[0]), float(new_q[1]), float(new_q[2]), float(new_q[3]),
                    )
            rigid_body_indices[rname] = idx

        # 2. Build rigid-flexible solver if graph exists
        if graph is not None and self.sim.solver is None:
            self.sim.build_solver(graph, num_envs=self.num_envs)

        # 3. Construct high-level asset wrappers
        for aname, acfg in art_cfgs:
            art = Articulation(acfg, self.sim, graph=art_graphs[aname])
            self.articulations[aname] = art
            self._all_entities[aname] = art

        for rname, rcfg in rigid_cfgs:
            ro = RigidObject(rcfg, self.sim, body_idx=rigid_body_indices[rname])
            self.rigid_objects[rname] = ro
            self._all_entities[rname] = ro

        continuum_solvers: list[Any] = []
        continuum_couple: list[bool] = []
        for dname, dcfg in deform_cfgs:
            deform = DeformableObject(dcfg, self.sim)
            self.deformable_objects[dname] = deform
            self._all_entities[dname] = deform
            if deform.continuum_solver is not None:
                continuum_solvers.append(deform.continuum_solver)
                continuum_couple.append(bool(dcfg.couple_with_robot))
        if continuum_solvers:
            self.sim.attach_continuum_solvers(continuum_solvers, continuum_couple)

        # 4. Construct GPU / SDF sensors
        for sname, scfg in sensor_cfgs:
            if isinstance(scfg, ContactSensorCfg):
                sens: Any = ContactSensor(scfg, self.sim)
            elif isinstance(scfg, RayCasterCfg):
                sens = RayCaster(scfg, self.sim)
            elif isinstance(scfg, TactileSensorCfg):
                sens = TactileSensor(scfg, self.sim)
            elif isinstance(scfg, DepthCameraCfg):
                sens = DepthCamera(scfg, self.sim)
            else:
                raise TypeError(f'Unsupported sensor config {type(scfg).__name__}')
            self.sensors[sname] = sens
            self._all_entities[sname] = sens

    def __getitem__(self, key: str) -> Any:
        if key in self._all_entities:
            return self._all_entities[key]
        if key == 'terrain':
            return self.sim.world
        raise KeyError(f'Scene entity {key!r} not found; available={sorted(self._all_entities)}')

    def __contains__(self, key: str) -> bool:
        return key in self._all_entities or key == 'terrain'

    def keys(self) -> list[str]:
        return list(self._all_entities.keys())

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        """Reset simulation state, assets, and sensors for ``env_ids`` (or all environments)."""
        if env_ids is None:
            self.sim.reset()
        else:
            self.sim.reset_envs(env_ids)
        for art in self.articulations.values():
            art.reset(env_ids)
        for ro in self.rigid_objects.values():
            ro.reset(env_ids)
        for df in self.deformable_objects.values():
            df.reset(env_ids)
        for sens in self.sensors.values():
            sens.reset(env_ids)

    def write_data_to_sim(self) -> None:
        """Push buffered targets/commands from all assets to the solver."""
        for art in self.articulations.values():
            art.write_data_to_sim()
        for ro in self.rigid_objects.values():
            ro.write_data_to_sim()
        for df in self.deformable_objects.values():
            df.write_data_to_sim()

    def update(self, dt: float) -> None:
        """Synchronize asset telemetry and evaluate all sensors after physics step."""
        for art in self.articulations.values():
            art.update(dt)
        for ro in self.rigid_objects.values():
            ro.update(dt)
        for df in self.deformable_objects.values():
            df.update(dt)
        for sens in self.sensors.values():
            sens.update(dt)

    def close(self) -> None:
        self.sim.close()
