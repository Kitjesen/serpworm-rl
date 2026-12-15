"""Reusable IsaacLab MDP terms and runnable FlexGraph showcase environments."""
from __future__ import annotations

import dataclasses

import torch

from flexgraph.featherstone import build_go2_rigid_quadruped_graph, build_rigid_humanoid_graph
from flexgraph.math3d import quat_conj, quat_rotate
from flexgraph.lab.assets import ArticulationCfg, InitStateCfg, RigidObjectCfg
from flexgraph.lab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from flexgraph.lab.managers import (
    DeltaActuatorActionCfg,
    EventTermCfg,
    JointPositionActionCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TendonPullActionCfg,
    TerminationTermCfg,
    UniformVelocityCommandCfg,
    push_by_setting_velocity,
    randomize_flexgraph_physics,
)
from flexgraph.lab.scene import InteractiveSceneCfg
from flexgraph.lab.sensors import ContactSensorCfg, GridPatternCfg, RayCasterCfg
from flexgraph.lab.sim import SimulationCfg, TerrainCfg
from flexgraph.lab.utils import configclass

__all__ = [
    'DynamicSoftGripperEnv',
    'DynamicSoftGripperEnvCfg',
    'Go2RigidQuadrupedEnv',
    'Go2RigidQuadrupedEnvCfg',
    'QuadrupedFlexSpineEnv',
    'QuadrupedFlexSpineEnvCfg',
    'RigidHumanoidEnv',
    'RigidHumanoidEnvCfg',
    'SerpWormLocomotionEnv',
    'SerpWormLocomotionEnvCfg',
    'action_rate_l2',
    'alive_bonus',
    'ang_vel_xy_l2',
    'bad_orientation',
    'base_ang_vel',
    'base_height_below',
    'base_height_l2',
    'base_lin_vel',
    'body_contact_forces',
    'feet_air_time',
    'flat_orientation_l2',
    'gripper_grasp_contact_reward',
    'gripper_object_lift_reward',
    'gripper_object_reach_reward',
    'height_scan',
    'is_terminated',
    'joint_deviation_l1',
    'joint_pos_rel',
    'joint_torques_l2',
    'joint_vel_l2',
    'joint_vel_rel',
    'last_action',
    'lin_vel_z_l2',
    'object_dropped',
    'object_position_in_robot_root_frame',
    'projected_gravity',
    'serpentine_forward_progress',
    'solver_failed',
    'tendon_tension_obs',
    'time_out',
    'track_ang_vel_z_exp',
    'track_lin_vel_xy_exp',
    'undesired_contacts',
    'velocity_commands',
]


# ---------------------------------------------------------------------------
# MDP Observation Terms
# ---------------------------------------------------------------------------
def base_lin_vel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg('robot')) -> torch.Tensor:
    return env.scene[asset_cfg.name].data.root_lin_vel_b


def base_ang_vel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg('robot')) -> torch.Tensor:
    return env.scene[asset_cfg.name].data.root_ang_vel_b


def projected_gravity(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg('robot')) -> torch.Tensor:
    return env.scene[asset_cfg.name].data.projected_gravity_b


def velocity_commands(env: ManagerBasedRLEnv, command_name: str = 'base_velocity') -> torch.Tensor:
    return env.command_manager.get_command(command_name)


def joint_pos_rel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg('robot')) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]


def joint_vel_rel(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg('robot')) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return asset.data.joint_vel[:, asset_cfg.joint_ids] - asset.data.default_joint_vel[:, asset_cfg.joint_ids]


def last_action(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.action_manager.action


def height_scan(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg('height_scanner'),
    offset: float = 0.5,
) -> torch.Tensor:
    sensor = env.scene[sensor_cfg.name]
    rel_h = sensor.data.relative_heights.reshape(env.num_envs, -1)
    return torch.nan_to_num(rel_h + float(offset), nan=0.0, posinf=5.0, neginf=-5.0)


def body_contact_forces(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg('contact_forces'),
    scale: float = 0.1,
) -> torch.Tensor:
    sensor = env.scene[sensor_cfg.name]
    f = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    return torch.tanh(f.reshape(env.num_envs, -1) * float(scale))


def tendon_tension_obs(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg('robot'),
    scale: float = 0.02,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return torch.tanh(asset.data.tendon_tensions * float(scale))


def object_position_in_robot_root_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg('robot'),
    object_cfg: SceneEntityCfg = SceneEntityCfg('grasp_object'),
) -> torch.Tensor:
    robot = env.scene[robot_cfg.name]
    obj = env.scene[object_cfg.name]
    rel_w = obj.data.root_pos_w - robot.data.root_pos_w
    return quat_rotate(quat_conj(robot.data.root_quat_xyzw), rel_w)


# ---------------------------------------------------------------------------
# MDP Reward Terms
# ---------------------------------------------------------------------------
def track_lin_vel_xy_exp(
    env: ManagerBasedRLEnv,
    std: float = 0.25,
    command_name: str = 'base_velocity',
    forward_sign: float = -1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg('robot'),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name).to(dtype=asset.dtype)
    target_xy = torch.stack((float(forward_sign) * cmd[:, 0], cmd[:, 1]), dim=-1)
    lin_vel_err = (asset.data.root_lin_vel_b[:, :2] - target_xy).square().sum(dim=-1)
    return torch.exp(-lin_vel_err / max(float(std) ** 2, 1e-6))


def track_ang_vel_z_exp(
    env: ManagerBasedRLEnv,
    std: float = 0.5,
    command_name: str = 'base_velocity',
    asset_cfg: SceneEntityCfg = SceneEntityCfg('robot'),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name).to(dtype=asset.dtype)
    err = (asset.data.root_ang_vel_b[:, 2] - cmd[:, 2]).square()
    return torch.exp(-err / max(float(std) ** 2, 1e-6))


def lin_vel_z_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg('robot')) -> torch.Tensor:
    return env.scene[asset_cfg.name].data.root_lin_vel_b[:, 2].square()


def ang_vel_xy_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg('robot')) -> torch.Tensor:
    return env.scene[asset_cfg.name].data.root_ang_vel_b[:, :2].square().sum(dim=-1)


def flat_orientation_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg('robot')) -> torch.Tensor:
    return env.scene[asset_cfg.name].data.projected_gravity_b[:, :2].square().sum(dim=-1)


def joint_torques_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg('robot')) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return asset.data.applied_torque[:, asset_cfg.joint_ids].square().sum(dim=-1)


def action_rate_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    return (env.action_manager.action - env.action_manager.prev_action).square().sum(dim=-1)


def is_terminated(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.reset_terminated.float()


def alive_bonus(env: ManagerBasedRLEnv) -> torch.Tensor:
    return (~env.reset_terminated).float()


def base_height_l2(
    env: ManagerBasedRLEnv,
    target_height: float = 0.33,
    asset_cfg: SceneEntityCfg = SceneEntityCfg('robot'),
) -> torch.Tensor:
    return (env.scene[asset_cfg.name].data.root_pos_w[:, 2] - float(target_height)).square()


def joint_vel_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg('robot'),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return asset.data.joint_vel[:, asset_cfg.joint_ids].square().sum(dim=-1)


def joint_deviation_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg('robot'),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return (asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]).abs().sum(dim=-1)


def feet_air_time(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg('contact_forces'),
    command_name: str = 'base_velocity',
    threshold: float = 0.20,
) -> torch.Tensor:
    sensor = env.scene[sensor_cfg.name]
    first_contact = sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air = sensor.data.last_air_time[:, sensor_cfg.body_ids]
    rew = ((last_air - float(threshold)) * first_contact.to(dtype=last_air.dtype)).sum(dim=-1)
    cmd = env.command_manager.get_command(command_name)
    moving = (torch.linalg.vector_norm(cmd[:, :2], dim=-1) > 0.05).to(dtype=rew.dtype)
    return rew * moving


def undesired_contacts(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg('undesired_contact_forces'),
    threshold: float = 1.0,
) -> torch.Tensor:
    sensor = env.scene[sensor_cfg.name]
    mags = sensor.data.normal_force_magnitudes[:, sensor_cfg.body_ids]
    return (mags > float(threshold)).to(dtype=torch.float32).sum(dim=-1)


def serpentine_forward_progress(
    env: ManagerBasedRLEnv,
    forward_sign: float = -1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg('robot'),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    return float(forward_sign) * asset.data.root_lin_vel_w[:, 0]


def gripper_object_reach_reward(
    env: ManagerBasedRLEnv,
    std: float = 0.08,
    robot_cfg: SceneEntityCfg = SceneEntityCfg('robot'),
    object_cfg: SceneEntityCfg = SceneEntityCfg('grasp_object'),
) -> torch.Tensor:
    robot = env.scene[robot_cfg.name]
    obj = env.scene[object_cfg.name]
    dist = torch.linalg.vector_norm(robot.data.root_pos_w - obj.data.root_pos_w, dim=-1)
    return torch.exp(-dist / max(float(std), 1e-4))


def gripper_grasp_contact_reward(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg('finger_object_contacts'),
    scale: float = 4.0,
) -> torch.Tensor:
    sensor = env.scene[sensor_cfg.name]
    total_f = sensor.data.normal_force_magnitudes[:, sensor_cfg.body_ids].sum(dim=-1)
    return torch.tanh(total_f / max(float(scale), 1e-4))


def gripper_object_lift_reward(
    env: ManagerBasedRLEnv,
    target_z: float = 0.14,
    object_cfg: SceneEntityCfg = SceneEntityCfg('grasp_object'),
) -> torch.Tensor:
    obj = env.scene[object_cfg.name]
    z_now = obj.data.root_pos_w[:, 2]
    z_rest = obj.data.default_root_state[:, 2]
    lift = (z_now - z_rest).clamp_min(0.0)
    return lift + 0.25 * torch.exp(-15.0 * (z_now - float(target_z)).abs())


# ---------------------------------------------------------------------------
# MDP Termination Terms
# ---------------------------------------------------------------------------
def time_out(env: ManagerBasedRLEnv) -> torch.Tensor:
    return env.episode_length_buf >= env.max_episode_length


def bad_orientation(
    env: ManagerBasedRLEnv,
    limit_angle: float = 1.25,
    asset_cfg: SceneEntityCfg = SceneEntityCfg('robot'),
) -> torch.Tensor:
    grav_b = env.scene[asset_cfg.name].data.projected_gravity_b
    cos_tilt = (-grav_b[:, 2]).clamp(-1.0, 1.0)
    return torch.acos(cos_tilt) > float(limit_angle)


def base_height_below(
    env: ManagerBasedRLEnv,
    minimum_height: float = 0.04,
    asset_cfg: SceneEntityCfg = SceneEntityCfg('robot'),
) -> torch.Tensor:
    return env.scene[asset_cfg.name].data.root_pos_w[:, 2] < float(minimum_height)


def solver_failed(env: ManagerBasedRLEnv) -> torch.Tensor:
    fin_x = torch.isfinite(env.sim.x).all(dim=(1, 2)) if env.sim.solver is not None else torch.ones((env.num_envs,), device=env.device, dtype=torch.bool)
    fin_v = torch.isfinite(env.sim.v).all(dim=(1, 2)) if env.sim.solver is not None else torch.ones_like(fin_x)
    return env.sim.failed_mask | (~fin_x) | (~fin_v)


def object_dropped(
    env: ManagerBasedRLEnv,
    min_z: float = -0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg('grasp_object'),
) -> torch.Tensor:
    return env.scene[asset_cfg.name].data.root_pos_w[:, 2] < float(min_z)


# ---------------------------------------------------------------------------
# Showcase 1: QuadrupedFlexSpineEnvCfg & QuadrupedFlexSpineEnv
# ---------------------------------------------------------------------------
@configclass
class _QuadrupedSceneCfg(InteractiveSceneCfg):
    num_envs: int = 16
    robot: ArticulationCfg = ArticulationCfg(
        prim_path='{ENV_REGEX_NS}/Robot',
        archetype='quadruped_flex_spine',
        elements_per_beam=4,
    )
    contact_forces: ContactSensorCfg = ContactSensorCfg(
        prim_path='{ENV_REGEX_NS}/Robot/foot_.*',
        history_length=3,
        track_air_time=True,
        force_threshold=0.5,
    )
    undesired_contact_forces: ContactSensorCfg = ContactSensorCfg(
        prim_path='{ENV_REGEX_NS}/Robot/(?:torso_.*_belly_pad|knee_.*)',
        history_length=1,
        track_air_time=False,
        force_threshold=0.5,
    )
    height_scanner: RayCasterCfg = RayCasterCfg(
        prim_path='{ENV_REGEX_NS}/Robot/torso_front',
        pattern_cfg=GridPatternCfg(resolution=0.15, size=(0.45, 0.30)),
        ray_alignment='yaw',
    )


@configclass
class _QuadrupedCommandsCfg:
    base_velocity: UniformVelocityCommandCfg = UniformVelocityCommandCfg(
        resampling_time_range=(4.0, 8.0),
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.15, 0.45),
            lin_vel_y=(-0.05, 0.05),
            ang_vel_z=(-0.6, 0.6),
        ),
    )


@configclass
class _QuadrupedActionsCfg:
    joint_pos: JointPositionActionCfg = JointPositionActionCfg(
        asset_name='robot',
        joint_names=('.*',),
        scale=0.45,
        use_default_offset=True,
    )


@configclass
class _QuadrupedObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        base_lin_vel = ObservationTermCfg(func=base_lin_vel, scale=2.0)
        base_ang_vel = ObservationTermCfg(func=base_ang_vel, scale=0.25)
        projected_gravity = ObservationTermCfg(func=projected_gravity)
        velocity_commands = ObservationTermCfg(func=velocity_commands)
        joint_pos = ObservationTermCfg(func=joint_pos_rel)
        joint_vel = ObservationTermCfg(func=joint_vel_rel, scale=0.1)
        actions = ObservationTermCfg(func=last_action)
        height_scan = ObservationTermCfg(func=height_scan, params={'sensor_cfg': SceneEntityCfg('height_scanner')})

    policy: PolicyCfg = PolicyCfg()


@configclass
class _QuadrupedRewardsCfg:
    track_lin_vel_xy_exp = RewardTermCfg(func=track_lin_vel_xy_exp, weight=1.5, params={'std': 0.25})
    track_ang_vel_z_exp = RewardTermCfg(func=track_ang_vel_z_exp, weight=0.75, params={'std': 0.5})
    lin_vel_z_l2 = RewardTermCfg(func=lin_vel_z_l2, weight=-1.0)
    ang_vel_xy_l2 = RewardTermCfg(func=ang_vel_xy_l2, weight=-0.05)
    flat_orientation_l2 = RewardTermCfg(func=flat_orientation_l2, weight=-1.5)
    feet_air_time = RewardTermCfg(
        func=feet_air_time,
        weight=0.25,
        params={'sensor_cfg': SceneEntityCfg('contact_forces'), 'threshold': 0.20},
    )
    undesired_contacts = RewardTermCfg(
        func=undesired_contacts,
        weight=-0.5,
        params={'sensor_cfg': SceneEntityCfg('undesired_contact_forces'), 'threshold': 0.5},
    )
    action_rate_l2 = RewardTermCfg(func=action_rate_l2, weight=-0.01)
    joint_torques_l2 = RewardTermCfg(func=joint_torques_l2, weight=-1e-4)


@configclass
class _QuadrupedEventsCfg:
    physics_dr = EventTermCfg(
        func=randomize_flexgraph_physics,
        mode='reset',
        params={
            'mass_scale_range': (0.90, 1.10),
            'mu_scale_range': (0.75, 1.25),
            'rolling_scale_range': (0.85, 1.20),
            'beam_stiffness_scale_range': (0.85, 1.15),
            'tendon_stiffness_scale_range': (0.90, 1.10),
            'tendon_slack_delta_range': (0.0, 0.0),
            'joint_kp_scale_range': (0.85, 1.15),
            'joint_kd_scale_range': (0.85, 1.15),
        },
    )
    push_robot = EventTermCfg(
        func=push_by_setting_velocity,
        mode='interval',
        interval_range_s=(2.0, 4.0),
        params={'velocity_range': {'x': (-0.25, 0.25), 'y': (-0.25, 0.25)}},
    )


@configclass
class _QuadrupedTerminationsCfg:
    time_out = TerminationTermCfg(func=time_out, time_out=True)
    base_orientation = TerminationTermCfg(func=bad_orientation, params={'limit_angle': 1.25})
    solver_failed = TerminationTermCfg(func=solver_failed)


@configclass
class QuadrupedFlexSpineEnvCfg(ManagerBasedRLEnvCfg):
    """12-DoF Quadruped with compliant dual leaf-spring spine, terrain scan, DR, and pushes."""

    scene: _QuadrupedSceneCfg = _QuadrupedSceneCfg()
    sim: SimulationCfg = SimulationCfg(
        dt=0.001,
        device='cuda',
        backend='gpu_nvrtc',
        physics_dtype='float32',
        use_cuda_graph=True,
        enable_body_collision=False,
        terrain=TerrainCfg(terrain_type='sinusoid', mat_id='gravel', wave_amp_m=0.012, wave_kx=3.5, wave_ky=3.5),
    )
    observations: _QuadrupedObservationsCfg = _QuadrupedObservationsCfg()
    actions: _QuadrupedActionsCfg = _QuadrupedActionsCfg()
    rewards: _QuadrupedRewardsCfg = _QuadrupedRewardsCfg()
    terminations: _QuadrupedTerminationsCfg = _QuadrupedTerminationsCfg()
    events: _QuadrupedEventsCfg = _QuadrupedEventsCfg()
    commands: _QuadrupedCommandsCfg = _QuadrupedCommandsCfg()
    decimation: int = 10
    episode_length_s: float = 10.0


def _resolve_terrain_cfg(terrain: str | TerrainCfg) -> TerrainCfg:
    if isinstance(terrain, TerrainCfg):
        return terrain.copy()
    key = str(terrain).lower().strip()
    if key == 'flat':
        return TerrainCfg(terrain_type='flat', mat_id='hard_floor')
    if key == 'rough':
        return TerrainCfg(terrain_type='rough', mat_id='gravel', wave_amp_m=0.03, wave_kx=3.0, wave_ky=3.0)
    if key == 'stairs':
        return TerrainCfg(
            terrain_type='stairs',
            mat_id='hard_floor',
            num_steps=8,
            step_run=0.30,
            step_rise=0.08,
            stair_width=2.0,
            stair_start_x=0.60,
            build_mesh_bvh=True,
        )
    return TerrainCfg(terrain_type=key)


class QuadrupedFlexSpineEnv(ManagerBasedRLEnv):
    """Runnable ``ManagerBasedRLEnv`` for the leaf-spring quadruped showcase (supports ``backend='gpu_nvrtc'`` and ``'featherstone'``)."""

    def __init__(
        self,
        cfg: QuadrupedFlexSpineEnvCfg | None = None,
        *,
        backend: str | None = None,
        num_envs: int | None = None,
        dt: float | None = None,
        decimation: int | None = None,
        terrain: str | TerrainCfg | None = None,
        **kwargs,
    ) -> None:
        eff_cfg = cfg.copy() if (cfg is not None and any(x is not None for x in (backend, num_envs, dt, decimation, terrain))) else (
            cfg if cfg is not None else QuadrupedFlexSpineEnvCfg()
        )
        if backend is not None:
            eff_cfg.sim = eff_cfg.sim.replace(backend=str(backend))
        if dt is not None:
            eff_cfg.sim = eff_cfg.sim.replace(dt=float(dt))
        if terrain is not None:
            eff_cfg.sim = eff_cfg.sim.replace(terrain=_resolve_terrain_cfg(terrain))
        if num_envs is not None:
            eff_cfg.scene.num_envs = int(num_envs)
        if decimation is not None:
            eff_cfg.decimation = int(decimation)
        super().__init__(eff_cfg, **kwargs)


# ---------------------------------------------------------------------------
# Showcase 2: SerpWormLocomotionEnvCfg & SerpWormLocomotionEnv
# ---------------------------------------------------------------------------
@configclass
class _SerpWormSceneCfg(InteractiveSceneCfg):
    num_envs: int = 16
    robot: ArticulationCfg = ArticulationCfg(
        prim_path='{ENV_REGEX_NS}/Robot',
        archetype='serpworm_N3',
        elements_per_beam=6,
    )
    contact_forces: ContactSensorCfg = ContactSensorCfg(
        prim_path='{ENV_REGEX_NS}/Robot/plate_.*',
        history_length=2,
        track_air_time=False,
    )


@configclass
class _SerpWormCommandsCfg:
    base_velocity: UniformVelocityCommandCfg = UniformVelocityCommandCfg(
        resampling_time_range=(5.0, 10.0),
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.08, 0.25),
            lin_vel_y=(0.0, 0.0),
            ang_vel_z=(-0.5, 0.5),
        ),
    )


@configclass
class _SerpWormActionsCfg:
    actuators: DeltaActuatorActionCfg = DeltaActuatorActionCfg(
        asset_name='robot',
        actuator_names=('.*',),
        scale=0.35,
    )


@configclass
class _SerpWormObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        base_lin_vel = ObservationTermCfg(func=base_lin_vel, scale=4.0)
        base_ang_vel = ObservationTermCfg(func=base_ang_vel, scale=0.5)
        projected_gravity = ObservationTermCfg(func=projected_gravity)
        velocity_commands = ObservationTermCfg(func=velocity_commands)
        joint_pos = ObservationTermCfg(func=joint_pos_rel)
        joint_vel = ObservationTermCfg(func=joint_vel_rel, scale=0.1)
        actions = ObservationTermCfg(func=last_action)
        tendon_tensions = ObservationTermCfg(func=tendon_tension_obs)

    policy: PolicyCfg = PolicyCfg()


@configclass
class _SerpWormRewardsCfg:
    forward_progress = RewardTermCfg(func=serpentine_forward_progress, weight=2.0)
    track_lin_vel_xy_exp = RewardTermCfg(func=track_lin_vel_xy_exp, weight=1.0, params={'std': 0.15})
    track_ang_vel_z_exp = RewardTermCfg(func=track_ang_vel_z_exp, weight=0.5, params={'std': 0.5})
    flat_orientation_l2 = RewardTermCfg(func=flat_orientation_l2, weight=-1.0)
    action_rate_l2 = RewardTermCfg(func=action_rate_l2, weight=-0.01)


@configclass
class _SerpWormEventsCfg:
    physics_dr = EventTermCfg(
        func=randomize_flexgraph_physics,
        mode='reset',
        params={
            'mass_scale_range': (0.90, 1.10),
            'mu_scale_range': (0.75, 1.25),
            'rolling_scale_range': (0.75, 1.35),
            'clutch_drag_range': (0.0, 0.008),
            'beam_stiffness_scale_range': (0.85, 1.15),
            'tendon_stiffness_scale_range': (0.85, 1.15),
            'tendon_slack_delta_range': (-0.002, 0.002),
            'joint_kp_scale_range': (0.85, 1.15),
            'joint_kd_scale_range': (0.85, 1.15),
        },
    )


@configclass
class _SerpWormTerminationsCfg:
    time_out = TerminationTermCfg(func=time_out, time_out=True)
    flipped = TerminationTermCfg(func=bad_orientation, params={'limit_angle': 1.35})
    solver_failed = TerminationTermCfg(func=solver_failed)


@configclass
class SerpWormLocomotionEnvCfg(ManagerBasedRLEnvCfg):
    """Pre-curved steel-strip SerpWorm locomotion with anisotropic ratchet-wheel contact."""

    scene: _SerpWormSceneCfg = _SerpWormSceneCfg()
    sim: SimulationCfg = SimulationCfg(
        dt=0.001,
        device='cuda',
        backend='gpu_nvrtc',
        physics_dtype='float32',
        use_cuda_graph=True,
        enable_body_collision=False,
        terrain=TerrainCfg(terrain_type='flat', mat_id='hard_floor'),
    )
    observations: _SerpWormObservationsCfg = _SerpWormObservationsCfg()
    actions: _SerpWormActionsCfg = _SerpWormActionsCfg()
    rewards: _SerpWormRewardsCfg = _SerpWormRewardsCfg()
    terminations: _SerpWormTerminationsCfg = _SerpWormTerminationsCfg()
    events: _SerpWormEventsCfg = _SerpWormEventsCfg()
    commands: _SerpWormCommandsCfg = _SerpWormCommandsCfg()
    decimation: int = 10
    episode_length_s: float = 10.0


class SerpWormLocomotionEnv(ManagerBasedRLEnv):
    """Runnable ``ManagerBasedRLEnv`` for SerpWorm anisotropic serpentine locomotion."""

    def __init__(self, cfg: SerpWormLocomotionEnvCfg | None = None, **kwargs) -> None:
        super().__init__(cfg if cfg is not None else SerpWormLocomotionEnvCfg(), **kwargs)


# ---------------------------------------------------------------------------
# Showcase 3: DynamicSoftGripperEnvCfg & DynamicSoftGripperEnv
# ---------------------------------------------------------------------------
@configclass
class _DynamicSoftGripperSceneCfg(InteractiveSceneCfg):
    num_envs: int = 16
    robot: ArticulationCfg = ArticulationCfg(
        prim_path='{ENV_REGEX_NS}/Robot',
        archetype='tendon_soft_gripper',
        elements_per_beam=3,
        dynamic_object=True,
        root_body_name='palm',
    )
    grasp_object: RigidObjectCfg = RigidObjectCfg(
        prim_path='{ENV_REGEX_NS}/Object',
        body_name='grasp_object',
    )
    finger_object_contacts: ContactSensorCfg = ContactSensorCfg(
        prim_path='{ENV_REGEX_NS}/Robot/finger_.*',
        filter_prim_paths_expr=('grasp_object',),
        history_length=2,
        track_air_time=False,
        force_threshold=0.05,
    )


@configclass
class _DynamicSoftGripperActionsCfg:
    wrist: JointPositionActionCfg = JointPositionActionCfg(
        asset_name='robot',
        joint_names=('wrist_lift',),
        scale=0.06,
        use_default_offset=True,
    )
    fingers: TendonPullActionCfg = TendonPullActionCfg(
        asset_name='robot',
        tendon_names=('finger_.*',),
        scale=1.0,
        symmetric_input=True,
    )


@configclass
class _DynamicSoftGripperObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        joint_pos = ObservationTermCfg(func=joint_pos_rel)
        joint_vel = ObservationTermCfg(func=joint_vel_rel, scale=0.1)
        actions = ObservationTermCfg(func=last_action)
        object_rel = ObservationTermCfg(func=object_position_in_robot_root_frame, scale=5.0)
        grasp_forces = ObservationTermCfg(
            func=body_contact_forces,
            params={'sensor_cfg': SceneEntityCfg('finger_object_contacts'), 'scale': 0.2},
        )

    policy: PolicyCfg = PolicyCfg()


@configclass
class _DynamicSoftGripperRewardsCfg:
    reach_object = RewardTermCfg(func=gripper_object_reach_reward, weight=1.0, params={'std': 0.10})
    grasp_contact = RewardTermCfg(
        func=gripper_grasp_contact_reward,
        weight=1.5,
        params={'sensor_cfg': SceneEntityCfg('finger_object_contacts'), 'scale': 4.0},
    )
    lift_object = RewardTermCfg(func=gripper_object_lift_reward, weight=3.0, params={'target_z': 0.15})
    action_rate_l2 = RewardTermCfg(func=action_rate_l2, weight=-0.005)


@configclass
class _DynamicSoftGripperTerminationsCfg:
    time_out = TerminationTermCfg(func=time_out, time_out=True)
    solver_failed = TerminationTermCfg(func=solver_failed)


@configclass
class DynamicSoftGripperEnvCfg(ManagerBasedRLEnvCfg):
    """Tendon soft gripper + dynamic graspable object with body-body ContactSensor telemetry."""

    scene: _DynamicSoftGripperSceneCfg = _DynamicSoftGripperSceneCfg()
    sim: SimulationCfg = SimulationCfg(
        dt=0.001,
        device='cuda',
        backend='gpu_nvrtc',
        physics_dtype='float32',
        use_cuda_graph=True,
        enable_body_collision=True,
        terrain=TerrainCfg(terrain_type='flat', mat_id='hard_floor'),
    )
    observations: _DynamicSoftGripperObservationsCfg = _DynamicSoftGripperObservationsCfg()
    actions: _DynamicSoftGripperActionsCfg = _DynamicSoftGripperActionsCfg()
    rewards: _DynamicSoftGripperRewardsCfg = _DynamicSoftGripperRewardsCfg()
    terminations: _DynamicSoftGripperTerminationsCfg = _DynamicSoftGripperTerminationsCfg()
    decimation: int = 10
    episode_length_s: float = 4.0


class DynamicSoftGripperEnv(ManagerBasedRLEnv):
    """Runnable ``ManagerBasedRLEnv`` for compliant tendon soft gripper manipulation."""

    def __init__(self, cfg: DynamicSoftGripperEnvCfg | None = None, **kwargs) -> None:
        super().__init__(cfg if cfg is not None else DynamicSoftGripperEnvCfg(), **kwargs)


# ---------------------------------------------------------------------------
# Showcase 4: Go2RigidQuadrupedEnvCfg & Go2RigidQuadrupedEnv (Featherstone 5ms)
# ---------------------------------------------------------------------------
def _default_go2_articulation_cfg() -> ArticulationCfg:
    return ArticulationCfg(
        prim_path='{ENV_REGEX_NS}/Robot',
        graph=build_go2_rigid_quadruped_graph(),
        root_body_name='torso',
        init_state=InitStateCfg(
            joint_pos={
                '.*_hip_joint': 0.0,
                '.*_thigh_joint': 0.80,
                '.*_calf_joint': -1.50,
            },
        ),
    )


@configclass
class _Go2RigidSceneCfg(InteractiveSceneCfg):
    num_envs: int = 16
    robot: ArticulationCfg = dataclasses.field(default_factory=_default_go2_articulation_cfg)
    contact_forces: ContactSensorCfg = ContactSensorCfg(
        prim_path='{ENV_REGEX_NS}/Robot/.*_foot',
        history_length=3,
        track_air_time=True,
        force_threshold=1.0,
        include_site_contacts=True,
        include_body_collision=False,
    )
    undesired_contact_forces: ContactSensorCfg = ContactSensorCfg(
        prim_path='{ENV_REGEX_NS}/Robot/(?:torso|.*_hip|.*_thigh)',
        history_length=1,
        track_air_time=False,
        force_threshold=1.0,
        include_site_contacts=False,
        include_body_collision=True,
    )
    height_scanner: RayCasterCfg = RayCasterCfg(
        prim_path='{ENV_REGEX_NS}/Robot/torso',
        pattern_cfg=GridPatternCfg(resolution=0.15, size=(0.60, 0.45)),
        ray_alignment='yaw',
    )


@configclass
class _Go2RigidCommandsCfg:
    base_velocity: UniformVelocityCommandCfg = UniformVelocityCommandCfg(
        resampling_time_range=(4.0, 8.0),
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.4, 1.2),
            lin_vel_y=(-0.3, 0.3),
            ang_vel_z=(-0.8, 0.8),
        ),
    )


@configclass
class _Go2RigidActionsCfg:
    joint_pos: JointPositionActionCfg = JointPositionActionCfg(
        asset_name='robot',
        joint_names=('.*',),
        scale=0.25,
        use_default_offset=True,
    )


@configclass
class _Go2RigidObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        base_lin_vel = ObservationTermCfg(func=base_lin_vel, scale=2.0)
        base_ang_vel = ObservationTermCfg(func=base_ang_vel, scale=0.25)
        projected_gravity = ObservationTermCfg(func=projected_gravity)
        velocity_commands = ObservationTermCfg(func=velocity_commands)
        joint_pos = ObservationTermCfg(func=joint_pos_rel)
        joint_vel = ObservationTermCfg(func=joint_vel_rel, scale=0.05)
        actions = ObservationTermCfg(func=last_action)
        height_scan = ObservationTermCfg(
            func=height_scan,
            params={'sensor_cfg': SceneEntityCfg('height_scanner'), 'offset': 0.33},
        )

    policy: PolicyCfg = PolicyCfg()


@configclass
class _Go2RigidRewardsCfg:
    track_lin_vel_xy_exp = RewardTermCfg(
        func=track_lin_vel_xy_exp,
        weight=1.5,
        params={'std': 0.25, 'forward_sign': 1.0},
    )
    track_ang_vel_z_exp = RewardTermCfg(func=track_ang_vel_z_exp, weight=0.75, params={'std': 0.5})
    lin_vel_z_l2 = RewardTermCfg(func=lin_vel_z_l2, weight=-2.0)
    ang_vel_xy_l2 = RewardTermCfg(func=ang_vel_xy_l2, weight=-0.05)
    flat_orientation_l2 = RewardTermCfg(func=flat_orientation_l2, weight=-2.5)
    base_height_l2 = RewardTermCfg(func=base_height_l2, weight=-2.0, params={'target_height': 0.33})
    feet_air_time = RewardTermCfg(
        func=feet_air_time,
        weight=0.25,
        params={'sensor_cfg': SceneEntityCfg('contact_forces'), 'threshold': 0.25},
    )
    undesired_contacts = RewardTermCfg(
        func=undesired_contacts,
        weight=-1.0,
        params={'sensor_cfg': SceneEntityCfg('undesired_contact_forces'), 'threshold': 1.0},
    )
    action_rate_l2 = RewardTermCfg(func=action_rate_l2, weight=-0.01)
    joint_torques_l2 = RewardTermCfg(func=joint_torques_l2, weight=-2e-4)


@configclass
class _Go2RigidEventsCfg:
    physics_dr = EventTermCfg(
        func=randomize_flexgraph_physics,
        mode='reset',
        params={
            'mass_scale_range': (0.85, 1.15),
            'mu_scale_range': (0.60, 1.25),
            'rolling_scale_range': None,
            'beam_stiffness_scale_range': None,
            'tendon_stiffness_scale_range': None,
            'tendon_slack_delta_range': None,
            'joint_kp_scale_range': (0.85, 1.15),
            'joint_kd_scale_range': (0.85, 1.15),
        },
    )
    push_robot = EventTermCfg(
        func=push_by_setting_velocity,
        mode='interval',
        interval_range_s=(3.0, 6.0),
        params={'velocity_range': {'x': (-0.4, 0.4), 'y': (-0.4, 0.4)}},
    )


@configclass
class _Go2RigidTerminationsCfg:
    time_out = TerminationTermCfg(func=time_out, time_out=True)
    base_orientation = TerminationTermCfg(func=bad_orientation, params={'limit_angle': 1.20})
    base_height = TerminationTermCfg(func=base_height_below, params={'minimum_height': 0.14})
    solver_failed = TerminationTermCfg(func=solver_failed)


@configclass
class Go2RigidQuadrupedEnvCfg(ManagerBasedRLEnvCfg):
    """Unitree Go2-class 12-DoF rigid quadruped running on Featherstone NVRTC (``dt=5ms, decimation=4``)."""

    scene: _Go2RigidSceneCfg = _Go2RigidSceneCfg()
    sim: SimulationCfg = SimulationCfg(
        dt=0.005,
        device='cuda',
        backend='featherstone',
        physics_dtype='float32',
        use_cuda_graph=True,
        pgs_iters=8,
        enable_body_collision=False,
        terrain=TerrainCfg(terrain_type='flat', mat_id='hard_floor'),
    )
    observations: _Go2RigidObservationsCfg = _Go2RigidObservationsCfg()
    actions: _Go2RigidActionsCfg = _Go2RigidActionsCfg()
    rewards: _Go2RigidRewardsCfg = _Go2RigidRewardsCfg()
    terminations: _Go2RigidTerminationsCfg = _Go2RigidTerminationsCfg()
    events: _Go2RigidEventsCfg = _Go2RigidEventsCfg()
    commands: _Go2RigidCommandsCfg = _Go2RigidCommandsCfg()
    decimation: int = 4
    episode_length_s: float = 20.0


class Go2RigidQuadrupedEnv(ManagerBasedRLEnv):
    """Runnable ``ManagerBasedRLEnv`` for Unitree Go2 rigid quadruped (flat / rough / stairs)."""

    def __init__(
        self,
        cfg: Go2RigidQuadrupedEnvCfg | None = None,
        *,
        terrain: str | TerrainCfg | None = None,
        num_envs: int | None = None,
        backend: str | None = None,
        dt: float | None = None,
        decimation: int | None = None,
        **kwargs,
    ) -> None:
        eff_cfg = cfg.copy() if (cfg is not None and any(x is not None for x in (terrain, num_envs, backend, dt, decimation))) else (
            cfg if cfg is not None else Go2RigidQuadrupedEnvCfg()
        )
        if terrain is not None:
            eff_cfg.sim = eff_cfg.sim.replace(terrain=_resolve_terrain_cfg(terrain))
        if backend is not None:
            eff_cfg.sim = eff_cfg.sim.replace(backend=str(backend))
        if dt is not None:
            eff_cfg.sim = eff_cfg.sim.replace(dt=float(dt))
        if num_envs is not None:
            eff_cfg.scene.num_envs = int(num_envs)
        if decimation is not None:
            eff_cfg.decimation = int(decimation)
        super().__init__(eff_cfg, **kwargs)


# ---------------------------------------------------------------------------
# Showcase 5: RigidHumanoidEnvCfg & RigidHumanoidEnv (Featherstone 5ms)
# ---------------------------------------------------------------------------
def _default_humanoid_articulation_cfg(include_arms: bool = False) -> ArticulationCfg:
    return ArticulationCfg(
        prim_path='{ENV_REGEX_NS}/Robot',
        graph=build_rigid_humanoid_graph(include_arms=include_arms),
        root_body_name='pelvis',
        init_state=InitStateCfg(
            joint_pos={
                '.*_hip_yaw_joint': 0.0,
                '.*_hip_roll_joint': 0.0,
                '.*_thigh_joint': -0.20,
                '.*_shin_joint': 0.40,
                '.*_ankle_pitch_joint': -0.20,
                '.*_foot_joint': 0.0,
                'waist_.*': 0.0,
                '.*_shoulder_pitch_joint': 0.0,
                '.*_elbow_pitch_joint': -0.30,
            },
        ),
    )


@configclass
class _RigidHumanoidSceneCfg(InteractiveSceneCfg):
    num_envs: int = 16
    robot: ArticulationCfg = dataclasses.field(default_factory=_default_humanoid_articulation_cfg)
    contact_forces: ContactSensorCfg = ContactSensorCfg(
        prim_path='{ENV_REGEX_NS}/Robot/.*_foot',
        history_length=3,
        track_air_time=True,
        force_threshold=2.0,
        include_site_contacts=True,
        include_body_collision=False,
    )
    undesired_contact_forces: ContactSensorCfg = ContactSensorCfg(
        prim_path='{ENV_REGEX_NS}/Robot/(?:pelvis|torso|.*_thigh|.*_shin)',
        history_length=1,
        track_air_time=False,
        force_threshold=2.0,
        include_site_contacts=False,
        include_body_collision=True,
    )
    height_scanner: RayCasterCfg = RayCasterCfg(
        prim_path='{ENV_REGEX_NS}/Robot/pelvis',
        pattern_cfg=GridPatternCfg(resolution=0.20, size=(0.60, 0.40)),
        ray_alignment='yaw',
    )


@configclass
class _RigidHumanoidCommandsCfg:
    base_velocity: UniformVelocityCommandCfg = UniformVelocityCommandCfg(
        resampling_time_range=(4.0, 8.0),
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(0.3, 1.0),
            lin_vel_y=(-0.2, 0.2),
            ang_vel_z=(-0.6, 0.6),
        ),
    )


@configclass
class _RigidHumanoidActionsCfg:
    joint_pos: JointPositionActionCfg = JointPositionActionCfg(
        asset_name='robot',
        joint_names=('.*',),
        scale=0.25,
        use_default_offset=True,
    )


@configclass
class _RigidHumanoidObservationsCfg:
    @configclass
    class PolicyCfg(ObservationGroupCfg):
        base_lin_vel = ObservationTermCfg(func=base_lin_vel, scale=2.0)
        base_ang_vel = ObservationTermCfg(func=base_ang_vel, scale=0.25)
        projected_gravity = ObservationTermCfg(func=projected_gravity)
        velocity_commands = ObservationTermCfg(func=velocity_commands)
        joint_pos = ObservationTermCfg(func=joint_pos_rel)
        joint_vel = ObservationTermCfg(func=joint_vel_rel, scale=0.05)
        actions = ObservationTermCfg(func=last_action)
        height_scan = ObservationTermCfg(
            func=height_scan,
            params={'sensor_cfg': SceneEntityCfg('height_scanner'), 'offset': 0.77},
        )

    policy: PolicyCfg = PolicyCfg()


@configclass
class _RigidHumanoidRewardsCfg:
    alive_bonus = RewardTermCfg(func=alive_bonus, weight=0.5)
    track_lin_vel_xy_exp = RewardTermCfg(
        func=track_lin_vel_xy_exp,
        weight=1.5,
        params={'std': 0.30, 'forward_sign': 1.0},
    )
    track_ang_vel_z_exp = RewardTermCfg(func=track_ang_vel_z_exp, weight=0.75, params={'std': 0.5})
    lin_vel_z_l2 = RewardTermCfg(func=lin_vel_z_l2, weight=-1.0)
    ang_vel_xy_l2 = RewardTermCfg(func=ang_vel_xy_l2, weight=-0.05)
    flat_orientation_l2 = RewardTermCfg(func=flat_orientation_l2, weight=-3.0)
    base_height_l2 = RewardTermCfg(func=base_height_l2, weight=-2.0, params={'target_height': 0.77})
    feet_air_time = RewardTermCfg(
        func=feet_air_time,
        weight=0.30,
        params={'sensor_cfg': SceneEntityCfg('contact_forces'), 'threshold': 0.30},
    )
    undesired_contacts = RewardTermCfg(
        func=undesired_contacts,
        weight=-2.0,
        params={'sensor_cfg': SceneEntityCfg('undesired_contact_forces'), 'threshold': 2.0},
    )
    action_rate_l2 = RewardTermCfg(func=action_rate_l2, weight=-0.01)
    joint_torques_l2 = RewardTermCfg(func=joint_torques_l2, weight=-1e-4)


@configclass
class _RigidHumanoidEventsCfg:
    physics_dr = EventTermCfg(
        func=randomize_flexgraph_physics,
        mode='reset',
        params={
            'mass_scale_range': (0.90, 1.10),
            'mu_scale_range': (0.70, 1.25),
            'rolling_scale_range': None,
            'beam_stiffness_scale_range': None,
            'tendon_stiffness_scale_range': None,
            'tendon_slack_delta_range': None,
            'joint_kp_scale_range': (0.90, 1.10),
            'joint_kd_scale_range': (0.90, 1.10),
        },
    )
    push_robot = EventTermCfg(
        func=push_by_setting_velocity,
        mode='interval',
        interval_range_s=(3.0, 6.0),
        params={'velocity_range': {'x': (-0.3, 0.3), 'y': (-0.3, 0.3)}},
    )


@configclass
class _RigidHumanoidTerminationsCfg:
    time_out = TerminationTermCfg(func=time_out, time_out=True)
    base_orientation = TerminationTermCfg(func=bad_orientation, params={'limit_angle': 1.10})
    base_height = TerminationTermCfg(func=base_height_below, params={'minimum_height': 0.45})
    solver_failed = TerminationTermCfg(func=solver_failed)


@configclass
class RigidHumanoidEnvCfg(ManagerBasedRLEnvCfg):
    """Bipedal rigid humanoid running on Featherstone NVRTC (``dt=5ms, decimation=4``)."""

    scene: _RigidHumanoidSceneCfg = _RigidHumanoidSceneCfg()
    sim: SimulationCfg = SimulationCfg(
        dt=0.005,
        device='cuda',
        backend='featherstone',
        physics_dtype='float32',
        use_cuda_graph=True,
        pgs_iters=8,
        enable_body_collision=False,
        terrain=TerrainCfg(terrain_type='flat', mat_id='hard_floor'),
    )
    observations: _RigidHumanoidObservationsCfg = _RigidHumanoidObservationsCfg()
    actions: _RigidHumanoidActionsCfg = _RigidHumanoidActionsCfg()
    rewards: _RigidHumanoidRewardsCfg = _RigidHumanoidRewardsCfg()
    terminations: _RigidHumanoidTerminationsCfg = _RigidHumanoidTerminationsCfg()
    events: _RigidHumanoidEventsCfg = _RigidHumanoidEventsCfg()
    commands: _RigidHumanoidCommandsCfg = _RigidHumanoidCommandsCfg()
    decimation: int = 4
    episode_length_s: float = 20.0


class RigidHumanoidEnv(ManagerBasedRLEnv):
    """Runnable ``ManagerBasedRLEnv`` for bipedal rigid humanoid locomotion."""

    def __init__(
        self,
        cfg: RigidHumanoidEnvCfg | None = None,
        *,
        include_arms: bool | None = None,
        terrain: str | TerrainCfg | None = None,
        num_envs: int | None = None,
        backend: str | None = None,
        dt: float | None = None,
        decimation: int | None = None,
        **kwargs,
    ) -> None:
        eff_cfg = cfg.copy() if (cfg is not None and any(x is not None for x in (include_arms, terrain, num_envs, backend, dt, decimation))) else (
            cfg if cfg is not None else RigidHumanoidEnvCfg()
        )
        if include_arms is not None:
            eff_cfg.scene.robot = _default_humanoid_articulation_cfg(include_arms=bool(include_arms))
        if terrain is not None:
            eff_cfg.sim = eff_cfg.sim.replace(terrain=_resolve_terrain_cfg(terrain))
        if backend is not None:
            eff_cfg.sim = eff_cfg.sim.replace(backend=str(backend))
        if dt is not None:
            eff_cfg.sim = eff_cfg.sim.replace(dt=float(dt))
        if num_envs is not None:
            eff_cfg.scene.num_envs = int(num_envs)
        if decimation is not None:
            eff_cfg.decimation = int(decimation)
        super().__init__(eff_cfg, **kwargs)
