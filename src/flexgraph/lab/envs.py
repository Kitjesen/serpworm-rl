"""IsaacLab ``DirectRLEnv`` and ``ManagerBasedRLEnv`` built natively on FlexGraph."""
from __future__ import annotations

import math
from typing import Any, Sequence

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:  # pragma: no cover
    class _FallbackEnv:
        pass
    gym = type('gym', (), {'Env': _FallbackEnv})()  # type: ignore[assignment]
    spaces = None

import numpy as np
import torch

from flexgraph.lab.managers import (
    ActionManager,
    CommandManager,
    EventManager,
    ObservationManager,
    RewardManager,
    TerminationManager,
)
from flexgraph.lab.scene import InteractiveScene, InteractiveSceneCfg
from flexgraph.lab.sim import SimulationCfg
from flexgraph.lab.utils import MISSING, configclass

__all__ = [
    'DirectRLEnv',
    'DirectRLEnvCfg',
    'ManagerBasedRLEnv',
    'ManagerBasedRLEnvCfg',
]


def _make_box_space(shape: tuple[int, ...], low: float = -math.inf, high: float = math.inf) -> Any:
    if spaces is None:
        return {'shape': shape, 'low': low, 'high': high}
    return spaces.Box(low=low, high=high, shape=shape, dtype=np.float32)


def _make_batch_space(single_space: Any, num_envs: int) -> Any:
    if spaces is None:
        return single_space
    if isinstance(single_space, spaces.Dict):
        return spaces.Dict({k: _make_batch_space(v, num_envs) for k, v in single_space.spaces.items()})
    if isinstance(single_space, spaces.Box):
        return spaces.Box(
            low=np.broadcast_to(single_space.low, (num_envs, *single_space.shape)).copy(),
            high=np.broadcast_to(single_space.high, (num_envs, *single_space.shape)).copy(),
            shape=(num_envs, *single_space.shape),
            dtype=single_space.dtype,
        )
    return single_space


# ---------------------------------------------------------------------------
# 1. DirectRLEnvCfg & DirectRLEnv
# ---------------------------------------------------------------------------
@configclass
class DirectRLEnvCfg:
    """Configuration for high-throughput subclassable ``DirectRLEnv``."""

    episode_length_s: float = 10.0
    decimation: int = 10
    action_space: int = 0
    observation_space: int = 0
    state_space: int = 0
    per_substep_action: bool = False
    auto_reset: bool = True
    seed: int | None = None
    sim: SimulationCfg = SimulationCfg()
    scene: InteractiveSceneCfg = InteractiveSceneCfg()


class DirectRLEnv(gym.Env):
    """High-speed batched GPU RL base class matching IsaacLab ``DirectRLEnv``."""

    metadata = {'render_modes': []}

    def __init__(self, cfg: DirectRLEnvCfg, render_mode: str | None = None, **kwargs: Any) -> None:
        super().__init__()
        self.cfg = cfg
        self.render_mode = render_mode
        if cfg.seed is not None:
            torch.manual_seed(int(cfg.seed))

        self.num_envs: int = int(cfg.scene.num_envs)
        self.physics_dt: float = float(cfg.sim.dt)
        self.step_dt: float = self.physics_dt * max(1, int(cfg.decimation))
        self.max_episode_length_s: float = float(cfg.episode_length_s)
        self.max_episode_length: int = max(1, math.ceil(self.max_episode_length_s / max(self.step_dt, 1e-9)))
        self.common_step_counter: int = 0

        self.scene: InteractiveScene
        self._setup_scene()
        self.sim = self.scene.sim
        self.device: torch.device = self.sim.device
        self.dtype: torch.dtype = self.sim.dtype

        self.episode_length_buf = torch.zeros((self.num_envs,), device=self.device, dtype=torch.long)
        self.reset_terminated = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self.reset_time_outs = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self.reset_buf = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self.extras: dict[str, Any] = {}
        self.actions = torch.zeros((self.num_envs, int(cfg.action_space)), device=self.device, dtype=torch.float32)

        self._configure_gym_spaces()

    @property
    def unwrapped(self) -> 'DirectRLEnv':
        return self

    def _configure_gym_spaces(self) -> None:
        obs_dim = int(self.cfg.observation_space)
        act_dim = int(self.cfg.action_space)
        state_dim = int(self.cfg.state_space)
        obs_dict: dict[str, Any] = {'policy': _make_box_space((obs_dim,))}
        if state_dim > 0:
            obs_dict['critic'] = _make_box_space((state_dim,))
        self.single_observation_space = spaces.Dict(obs_dict) if spaces is not None else obs_dict
        self.single_action_space = _make_box_space((act_dim,), low=-1.0, high=1.0)
        self.observation_space = _make_batch_space(self.single_observation_space, self.num_envs)
        self.action_space = _make_batch_space(self.single_action_space, self.num_envs)

    def _setup_scene(self) -> None:
        """Build default ``InteractiveScene`` from ``cfg.scene`` and ``cfg.sim``."""
        self.scene = InteractiveScene(self.cfg.scene, sim_cfg=self.cfg.sim)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        self.actions = actions

    def _apply_action(self) -> None:
        raise NotImplementedError

    def _get_observations(self) -> dict[str, torch.Tensor] | torch.Tensor:
        raise NotImplementedError

    def _get_rewards(self) -> torch.Tensor:
        raise NotImplementedError

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        time_out = self.episode_length_buf >= self.max_episode_length
        terminated = torch.zeros_like(time_out)
        return terminated, time_out

    def _reset_idx(self, env_ids: Sequence[int] | torch.Tensor) -> None:
        self.scene.reset(env_ids)
        if isinstance(env_ids, torch.Tensor) and env_ids.dtype == torch.bool:
            self.episode_length_buf.masked_fill_(env_ids, 0)
        else:
            ids = torch.as_tensor(list(env_ids) if not isinstance(env_ids, torch.Tensor) else env_ids, device=self.device, dtype=torch.long)
            if ids.numel() > 0:
                self.episode_length_buf[ids] = 0

    def reset_idx(self, env_ids: Sequence[int] | torch.Tensor) -> None:
        self._reset_idx(env_ids)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        if seed is not None:
            torch.manual_seed(int(seed))
        all_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self._reset_idx(all_ids)
        self.scene.update(0.0)
        self.reset_terminated.zero_()
        self.reset_time_outs.zero_()
        self.reset_buf.zero_()
        self.obs_buf = self._get_observations()
        return self.obs_buf, self.extras

    def step_no_reset(self, action: torch.Tensor) -> tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Advance physics and compute reward/dones/obs WITHOUT resetting done envs (diff-safe)."""
        act = torch.as_tensor(action, device=self.device)
        if act.ndim == 1:
            act = act[None].expand(self.num_envs, -1)
        self._pre_physics_step(act)

        n_dec = max(1, int(self.cfg.decimation))
        if self.cfg.per_substep_action:
            for _ in range(n_dec):
                self._apply_action()
                self.scene.write_data_to_sim()
                self.sim.step(substeps=1)
        else:
            self._apply_action()
            self.scene.write_data_to_sim()
            self.sim.step(substeps=n_dec)

        self.scene.update(self.step_dt)
        self.episode_length_buf.add_(1)
        self.common_step_counter += 1

        self.reset_terminated, self.reset_time_outs = self._get_dones()
        self.reset_buf = self.reset_terminated | self.reset_time_outs
        self.reward_buf = self._get_rewards()
        self.obs_buf = self._get_observations()
        self.extras = {'time_outs': self.reset_time_outs}
        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras

    def step(self, action: torch.Tensor) -> tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        self.step_no_reset(action)
        if self.cfg.auto_reset and not self.sim.is_differentiable and bool(self.reset_buf.any().item()):
            self.extras['terminal_obs'] = (
                {k: v.clone() for k, v in self.obs_buf.items()}
                if isinstance(self.obs_buf, dict)
                else self.obs_buf.clone()
            )
            reset_ids = torch.where(self.reset_buf)[0]
            self._reset_idx(reset_ids)
            self.scene.update(0.0)
            self.obs_buf = self._get_observations()
        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras

    def close(self) -> None:
        self.scene.close()


# ---------------------------------------------------------------------------
# 2. ManagerBasedRLEnvCfg & ManagerBasedRLEnv
# ---------------------------------------------------------------------------
@configclass
class ManagerBasedRLEnvCfg:
    """Declarative IsaacLab configuration orchestrating ``InteractiveScene`` + 6 Managers."""

    scene: InteractiveSceneCfg = MISSING
    sim: SimulationCfg = SimulationCfg()
    observations: Any = MISSING
    actions: Any = MISSING
    rewards: Any = None
    terminations: Any = None
    events: Any = None
    commands: Any = None
    decimation: int = 10
    episode_length_s: float = 10.0
    is_finite_horizon: bool = False
    auto_reset: bool = True
    seed: int | None = None


class ManagerBasedRLEnv(gym.Env):
    """Full declarative IsaacLab Manager-Based RL Environment backed by FlexGraph."""

    metadata = {'render_modes': []}

    def __init__(self, cfg: ManagerBasedRLEnvCfg, render_mode: str | None = None, **kwargs: Any) -> None:
        super().__init__()
        self.cfg = cfg
        self.render_mode = render_mode
        if cfg.seed is not None:
            torch.manual_seed(int(cfg.seed))

        self.scene = InteractiveScene(cfg.scene, sim_cfg=cfg.sim)
        self.sim = self.scene.sim
        self.num_envs: int = self.scene.num_envs
        self.device: torch.device = self.scene.device
        self.dtype: torch.dtype = self.scene.dtype

        self.physics_dt: float = float(self.sim.dt)
        self.step_dt: float = self.physics_dt * max(1, int(cfg.decimation))
        self.max_episode_length_s: float = float(cfg.episode_length_s)
        self.max_episode_length: int = max(1, math.ceil(self.max_episode_length_s / max(self.step_dt, 1e-9)))
        self.common_step_counter: int = 0

        self.episode_length_buf = torch.zeros((self.num_envs,), device=self.device, dtype=torch.long)
        self.reset_terminated = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self.reset_time_outs = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self.reset_buf = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self.extras: dict[str, Any] = {'log': {}}

        # Instantiate the 6 IsaacLab managers
        self.event_manager = EventManager(cfg.events, self)
        self.action_manager = ActionManager(cfg.actions, self)
        self.command_manager = CommandManager(cfg.commands, self)
        self.observation_manager = ObservationManager(cfg.observations, self)
        self.reward_manager = RewardManager(cfg.rewards, self)
        self.termination_manager = TerminationManager(cfg.terminations, self)

        # Apply startup domain randomization / initialization events
        self.event_manager.apply(mode='startup')

        self._configure_gym_spaces()
        self.obs_buf: dict[str, Any] = {}
        self.reward_buf = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)

    @property
    def unwrapped(self) -> 'ManagerBasedRLEnv':
        return self

    def _configure_gym_spaces(self) -> None:
        obs_dict: dict[str, Any] = {}
        for gname, gdim in self.observation_manager.group_obs_dim.items():
            if isinstance(gdim, dict):
                sub = {tname: _make_box_space(td) for tname, td in gdim.items()}
                obs_dict[gname] = spaces.Dict(sub) if spaces is not None else sub
            else:
                obs_dict[gname] = _make_box_space(gdim)
        self.single_observation_space = spaces.Dict(obs_dict) if spaces is not None else obs_dict
        self.single_action_space = _make_box_space((self.action_manager.total_action_dim,), low=-1.0, high=1.0)
        self.observation_space = _make_batch_space(self.single_observation_space, self.num_envs)
        self.action_space = _make_batch_space(self.single_action_space, self.num_envs)

    def _reset_idx(self, env_ids: Sequence[int] | torch.Tensor) -> None:
        if isinstance(env_ids, torch.Tensor):
            eids = torch.where(env_ids)[0] if env_ids.dtype == torch.bool else env_ids.to(device=self.device, dtype=torch.long)
        else:
            eids = torch.as_tensor(list(env_ids), device=self.device, dtype=torch.long)
        if eids.numel() == 0:
            return

        self.scene.reset(eids)
        self.event_manager.apply(mode='reset', env_ids=eids)
        self.action_manager.reset(eids)
        self.command_manager.reset(eids)
        self.scene.write_data_to_sim()
        self.scene.update(0.0)
        self.observation_manager.reset(eids)

        log_dict: dict[str, Any] = {}
        log_dict.update(self.reward_manager.reset(eids))
        log_dict.update(self.termination_manager.reset(eids))
        self.extras['log'] = log_dict
        self.episode_length_buf[eids] = 0

    def reset_idx(self, env_ids: Sequence[int] | torch.Tensor) -> None:
        self._reset_idx(env_ids)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if seed is not None:
            torch.manual_seed(int(seed))
        all_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self._reset_idx(all_ids)
        self.reset_terminated.zero_()
        self.reset_time_outs.zero_()
        self.reset_buf.zero_()
        self.obs_buf = self.observation_manager.compute()
        return self.obs_buf, self.extras

    def step_no_reset(
        self, action: torch.Tensor
    ) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Execute 1 RL control step without auto-resetting done environments (autograd-safe)."""
        self.action_manager.process_action(action)
        self.action_manager.apply_action()
        self.scene.write_data_to_sim()

        n_dec = max(1, int(self.cfg.decimation))
        self.sim.step(substeps=n_dec)
        self.scene.update(self.step_dt)

        self.episode_length_buf.add_(1)
        self.common_step_counter += 1
        self.command_manager.compute(dt=self.step_dt)
        if not self.sim.is_differentiable:
            self.event_manager.apply(mode='interval', dt=self.step_dt)

        self.reset_buf = self.termination_manager.compute()
        self.reset_terminated = self.termination_manager.terminated
        self.reset_time_outs = self.termination_manager.time_outs
        self.reward_buf = self.reward_manager.compute(dt=self.step_dt)
        self.obs_buf = self.observation_manager.compute()
        self.extras['time_outs'] = self.reset_time_outs
        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras

    def step(
        self, action: torch.Tensor
    ) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        self.step_no_reset(action)
        if self.cfg.auto_reset and not self.sim.is_differentiable and bool(self.reset_buf.any().item()):
            self.extras['terminal_obs'] = {
                k: (v.clone() if isinstance(v, torch.Tensor) else {sk: sv.clone() for sk, sv in v.items()})
                for k, v in self.obs_buf.items()
            }
            reset_ids = torch.where(self.reset_buf)[0]
            self._reset_idx(reset_ids)
            self.obs_buf = self.observation_manager.compute()
        return self.obs_buf, self.reward_buf, self.reset_terminated, self.reset_time_outs, self.extras

    def close(self) -> None:
        self.scene.close()
