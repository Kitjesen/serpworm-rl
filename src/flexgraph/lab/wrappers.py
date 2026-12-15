"""RL framework wrappers (``RslRlVecEnvWrapper``, ``GymnasiumVecEnvWrapper``, ``UnitreeRslRlCompatWrapper``, ``DifferentiableEnvWrapper``) & ``isaaclab.*`` compat shim."""
from __future__ import annotations

import importlib.util
import math
import sys
from types import ModuleType
from typing import Any, Callable

import numpy as np
import torch

try:
    import gymnasium as _gym
    from gymnasium import spaces as _gym_spaces
    from gymnasium.vector import VectorEnv as _GymVectorEnvBase
    from gymnasium.vector.utils import batch_space as _gym_batch_space
    _HAS_GYMNASIUM = True
except Exception:  # pragma: no cover - optional dependency fallback
    _gym = None
    _gym_spaces = None
    _GymVectorEnvBase = object  # type: ignore[assignment,misc]
    _gym_batch_space = None
    _HAS_GYMNASIUM = False

from flexgraph.diff_gpu import DiffFlexGraphState
from flexgraph.lab.envs import DirectRLEnv, DirectRLEnvCfg, ManagerBasedRLEnv, ManagerBasedRLEnvCfg

__all__ = [
    'DifferentiableEnvWrapper',
    'GymnasiumVecEnvWrapper',
    'RslRlVecEnvWrapper',
    'UnitreeRslRlCompatWrapper',
    'install_isaaclab_compat_shim',
]


def _extract_obs_tensors(obs: Any, obs_key: str = 'policy') -> tuple[torch.Tensor, torch.Tensor | None]:
    if isinstance(obs, dict):
        pol = obs[obs_key] if obs_key in obs else (obs['policy'] if 'policy' in obs else next(iter(obs.values())))
        priv = obs.get('critic', None)
        return pol, priv
    if isinstance(obs, tuple) and len(obs) == 2 and torch.is_tensor(obs[0]):
        return obs[0], obs[1] if torch.is_tensor(obs[1]) else None
    return obs, None


def _env_dims(env: Any) -> tuple[int, int, int, int]:
    """Return ``(num_obs, num_privileged_obs, num_actions, max_episode_length)`` for any FlexGraph env."""
    if hasattr(env, 'action_manager') and hasattr(env, 'observation_manager'):
        num_actions = int(env.action_manager.total_action_dim)
        num_obs = int(env.observation_manager.group_obs_flat_dim('policy'))
        num_priv = (
            int(env.observation_manager.group_obs_flat_dim('critic'))
            if 'critic' in env.observation_manager.active_terms
            else 0
        )
    elif hasattr(env, 'obs_dim') and hasattr(env, 'action_dim'):
        num_obs = int(env.obs_dim)
        num_actions = int(env.action_dim)
        num_priv = int(getattr(env, 'critic_obs_dim', 0))
    else:
        num_actions = int(env.cfg.action_space)
        num_obs = int(env.cfg.observation_space)
        num_priv = int(getattr(env.cfg, 'state_space', 0))

    max_ep = int(
        getattr(
            env,
            'max_episode_length',
            getattr(env, 'max_episode_len', 1000),
        )
    )
    return num_obs, num_priv, num_actions, max_ep


def _env_ep_len_buf(env: Any) -> torch.Tensor:
    if hasattr(env, 'episode_length_buf'):
        return env.episode_length_buf
    if hasattr(env, 'episode_len_buf'):
        return env.episode_len_buf
    return torch.zeros((int(env.num_envs),), device=env.device, dtype=torch.long)


def _env_reset_normalized(
    env: Any,
    *,
    seed: int | None = None,
    options: dict[str, Any] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    if seed is not None:
        torch.manual_seed(int(seed))
    # ManagerBasedRLEnv / DirectRLEnv accept seed/options; zero-sync GPU envs take reset()
    try:
        res = env.reset(seed=seed, options=options) if (seed is not None or options is not None) else env.reset()
    except TypeError:
        res = env.reset()

    extras: dict[str, Any] = {}
    if isinstance(res, tuple) and len(res) == 2:
        first, second = res
        if isinstance(first, dict):
            obs_dict = dict(first)
            if isinstance(second, dict):
                extras = dict(second)
        elif torch.is_tensor(first) and torch.is_tensor(second):
            # Zero-sync GPU env convention: reset() -> (obs_buf, critic_obs_buf)
            obs_dict = {'policy': first, 'critic': second}
        elif torch.is_tensor(first):
            obs_dict = {'policy': first}
            if isinstance(second, dict):
                extras = dict(second)
        else:
            obs_dict = {'policy': torch.as_tensor(first, device=env.device)}
    elif isinstance(res, dict):
        obs_dict = dict(res)
    else:
        obs_dict = {'policy': res}

    if 'critic' not in obs_dict and hasattr(env, 'critic_obs_buf') and env.critic_obs_buf is not None:
        obs_dict['critic'] = env.critic_obs_buf
    return obs_dict, extras


def _env_step_normalized(
    env: Any,
    actions: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    if hasattr(env, 'step') and not getattr(env, '_prefer_step_inplace', False):
        res = env.step(actions)
        if isinstance(res, tuple) and len(res) == 5:
            obs, rew, term, trunc, extras = res
            if isinstance(obs, dict):
                obs_dict = dict(obs)
            else:
                obs_dict = {'policy': obs}
                if hasattr(env, 'critic_obs_buf') and env.critic_obs_buf is not None:
                    obs_dict['critic'] = env.critic_obs_buf
            return obs_dict, rew, term.bool(), trunc.bool(), dict(extras) if isinstance(extras, dict) else {}
    if hasattr(env, 'step_inplace'):
        env.step_inplace(actions)
        obs_dict = {'policy': env.obs_buf}
        if hasattr(env, 'critic_obs_buf') and env.critic_obs_buf is not None:
            obs_dict['critic'] = env.critic_obs_buf
        extras: dict[str, Any] = {}
        if hasattr(env, 'final_obs_buf') and env.final_obs_buf is not None:
            extras['final_obs_tensor'] = env.final_obs_buf
        if hasattr(env, 'get_log_metrics'):
            extras['log'] = dict(env.get_log_metrics())
        return obs_dict, env.rew_buf, env.term_buf.bool(), env.trunc_buf.bool(), extras
    raise TypeError(f'Unsupported FlexGraph environment type for wrapper: {type(env).__name__}')


class RslRlVecEnvWrapper:
    """Wraps any FlexGraph RL environment into the ``rsl_rl`` ``VecEnv`` API."""

    def __init__(self, env: Any, *, clip_actions: float | None = None) -> None:
        self.env = env
        self.clip_actions = float(clip_actions) if clip_actions is not None else None
        self.num_envs: int = int(env.num_envs)
        self.device: torch.device = torch.device(env.device)
        self.num_obs, self.num_privileged_obs, self.num_actions, self.max_episode_length = _env_dims(env)
        self.cfg = getattr(env, 'cfg', None)

        self.observation_space = getattr(env, 'observation_space', (self.num_obs,))
        self.action_space = getattr(env, 'action_space', (self.num_actions,))

        # Cache initial observations on construction (standard rsl_rl behavior)
        obs_dict, _ = _env_reset_normalized(self.env)
        self._last_obs_dict = obs_dict

    @property
    def unwrapped(self) -> Any:
        return getattr(self.env, 'unwrapped', self.env)

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return _env_ep_len_buf(self.env)

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        if hasattr(self.env, 'episode_length_buf'):
            self.env.episode_length_buf = value
        elif hasattr(self.env, 'episode_len_buf'):
            self.env.episode_len_buf = value

    def get_observations(self) -> tuple[torch.Tensor, dict[str, Any]]:
        pol, _ = _extract_obs_tensors(self._last_obs_dict)
        return pol, {'observations': self._last_obs_dict}

    def get_privileged_observations(self) -> torch.Tensor | None:
        _, priv = _extract_obs_tensors(self._last_obs_dict)
        return priv

    def reset(self) -> tuple[torch.Tensor, dict[str, Any]]:
        obs_dict, extras = _env_reset_normalized(self.env)
        self._last_obs_dict = obs_dict
        pol, _ = _extract_obs_tensors(self._last_obs_dict)
        out_extras = dict(extras)
        out_extras['observations'] = self._last_obs_dict
        return pol, out_extras

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        act = torch.as_tensor(actions, device=self.device, dtype=torch.float32)
        if self.clip_actions is not None:
            act = act.clamp(-self.clip_actions, self.clip_actions)
        obs_dict, rew, terminated, truncated, extras = _env_step_normalized(self.env, act)
        self._last_obs_dict = obs_dict
        pol, _ = _extract_obs_tensors(self._last_obs_dict)
        dones = (terminated | truncated).to(dtype=torch.long)
        out_extras = dict(extras)
        out_extras['observations'] = self._last_obs_dict
        out_extras['time_outs'] = truncated
        return pol, rew, dones, out_extras

    def close(self) -> None:
        if hasattr(self.env, 'close'):
            self.env.close()


class GymnasiumVecEnvWrapper(_GymVectorEnvBase):
    """Standard ``gymnasium.vector.VectorEnv`` wrapper for SB3, CleanRL, and skrl.

    Supports both standard NumPy mode (``as_numpy=True``, drop-in for SB3/CleanRL) and
    zero-copy GPU PyTorch tensor mode (``as_numpy=False``, drop-in for skrl/TorchRL).
    Populates ``infos['final_observation']`` and ``infos['_final_observation']`` whenever
    sub-environments auto-reset on termination or truncation.
    """

    metadata: dict[str, Any] = {'render_modes': []}

    def __init__(
        self,
        env: Any,
        *,
        as_numpy: bool = True,
        clip_actions: float | None = None,
        obs_key: str = 'policy',
        action_bound: float = 1.0,
    ) -> None:
        self.env = env
        self.as_numpy = bool(as_numpy)
        self.clip_actions = float(clip_actions) if clip_actions is not None else None
        self.obs_key = str(obs_key)
        self.device: torch.device = torch.device(env.device)
        self.num_envs: int = int(env.num_envs)
        self.num_obs, self.num_privileged_obs, self.num_actions, self.max_episode_length = _env_dims(env)
        self.cfg = getattr(env, 'cfg', None)

        act_lim = float(self.clip_actions) if self.clip_actions is not None else float(
            getattr(env, 'clip_actions', action_bound)
        )
        if _HAS_GYMNASIUM and _gym_spaces is not None and _gym_batch_space is not None:
            self.single_observation_space = _gym_spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(self.num_obs,),
                dtype=np.float32,
            )
            self.single_action_space = _gym_spaces.Box(
                low=-act_lim,
                high=act_lim,
                shape=(self.num_actions,),
                dtype=np.float32,
            )
            self.observation_space = _gym_batch_space(self.single_observation_space, self.num_envs)
            self.action_space = _gym_batch_space(self.single_action_space, self.num_envs)
        else:  # pragma: no cover
            self.single_observation_space = (self.num_obs,)
            self.single_action_space = (self.num_actions,)
            self.observation_space = (self.num_envs, self.num_obs)
            self.action_space = (self.num_envs, self.num_actions)

        self._closed = False
        self._last_obs_tensor: torch.Tensor | None = None

    @property
    def unwrapped(self) -> Any:
        return getattr(self.env, 'unwrapped', self.env)

    def _convert_out(self, tensor: torch.Tensor, *, dtype: Any = None) -> np.ndarray | torch.Tensor:
        if self.as_numpy:
            arr = tensor.detach().cpu().numpy()
            if dtype is not None:
                arr = arr.astype(dtype, copy=False)
            return arr
        return tensor.detach() if dtype is None else tensor.detach().to(dtype=dtype)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray | torch.Tensor, dict[str, Any]]:
        obs_dict, extras = _env_reset_normalized(self.env, seed=seed, options=options)
        pol, priv = _extract_obs_tensors(obs_dict, self.obs_key)
        self._last_obs_tensor = pol.detach().clone()
        info: dict[str, Any] = dict(extras)
        if priv is not None:
            info['critic_observation'] = self._convert_out(priv, dtype=np.float32 if self.as_numpy else None)
        return self._convert_out(pol, dtype=np.float32 if self.as_numpy else None), info

    def step(
        self,
        actions: np.ndarray | torch.Tensor,
    ) -> tuple[
        np.ndarray | torch.Tensor,
        np.ndarray | torch.Tensor,
        np.ndarray | torch.Tensor,
        np.ndarray | torch.Tensor,
        dict[str, Any],
    ]:
        if isinstance(actions, torch.Tensor):
            act = actions.to(device=self.device, dtype=torch.float32)
        else:
            act = torch.as_tensor(np.asarray(actions, dtype=np.float32), device=self.device, dtype=torch.float32)
        if act.ndim == 1 and self.num_envs == 1:
            act = act.unsqueeze(0)
        if self.clip_actions is not None:
            act = act.clamp(-self.clip_actions, self.clip_actions)

        obs_dict, rew, terminated, truncated, extras = _env_step_normalized(self.env, act)
        pol, priv = _extract_obs_tensors(obs_dict, self.obs_key)
        dones = terminated | truncated
        done_mask_np = dones.detach().cpu().numpy().astype(bool)

        infos: dict[str, Any] = {
            k: v for k, v in extras.items() if k not in ('final_obs_tensor',)
        }
        if priv is not None:
            infos['critic_observation'] = self._convert_out(priv, dtype=np.float32 if self.as_numpy else None)
        infos['time_outs'] = self._convert_out(truncated, dtype=bool if self.as_numpy else None)

        # Standard Gymnasium VectorEnv auto-reset terminal observation convention
        if bool(done_mask_np.any()):
            final_src = extras.get('final_obs_tensor', None)
            if final_src is None and hasattr(self.env, 'final_obs_buf'):
                final_src = getattr(self.env, 'final_obs_buf')
            if final_src is None:
                final_src = pol
            final_obs_arr = np.empty((self.num_envs,), dtype=object)
            final_obs_arr[:] = None
            if self.as_numpy:
                src_np = final_src.detach().cpu().numpy().astype(np.float32, copy=False)
                for idx in np.flatnonzero(done_mask_np):
                    final_obs_arr[int(idx)] = src_np[int(idx)].copy()
            else:
                src_t = final_src.detach().clone()
                for idx in np.flatnonzero(done_mask_np):
                    final_obs_arr[int(idx)] = src_t[int(idx)]
            infos['final_observation'] = final_obs_arr
            infos['_final_observation'] = done_mask_np

        self._last_obs_tensor = pol.detach().clone()

        if self.as_numpy:
            return (
                pol.detach().cpu().numpy().astype(np.float32, copy=False),
                rew.detach().cpu().numpy().astype(np.float32, copy=False),
                terminated.detach().cpu().numpy().astype(bool, copy=False),
                truncated.detach().cpu().numpy().astype(bool, copy=False),
                infos,
            )
        return (
            pol.detach(),
            rew.detach(),
            terminated.detach(),
            truncated.detach(),
            infos,
        )

    def close(self, **kwargs: Any) -> None:
        if not self._closed:
            self._closed = True
            if hasattr(self.env, 'close'):
                self.env.close()


class UnitreeRslRlCompatWrapper:
    """Drop-in ``unitree_rl_gym`` / ``rsl_rl`` v2 compatible vectorized environment wrapper.

    Exposes the exact buffer attributes and runner methods expected by ``unitree_rl_gym``
    and ``rsl_rl`` ``OnPolicyRunner``:
      * ``num_envs``, ``num_obs``, ``num_privileged_obs``, ``num_actions``, ``max_episode_length``, ``device``
      * ``obs_buf``, ``privileged_obs_buf``, ``rew_buf``, ``reset_buf``, ``episode_length_buf``, ``extras['log']``
      * ``get_observations()``, ``get_privileged_observations()``, ``reset()``, ``step(actions)``

    By default ``rsl_rl_v2=True`` matches ``rsl_rl`` v2 (``get_observations() -> (obs, extras)``,
    ``step(actions) -> (obs, rew, dones, extras)``). Pass ``rsl_rl_v2=False`` for legacy
    ``unitree_rl_gym`` / ``rsl_rl`` v1 tuple signatures.
    """

    def __init__(
        self,
        env: Any,
        *,
        clip_actions: float | None = None,
        rsl_rl_v2: bool = True,
    ) -> None:
        self.env = env
        self.clip_actions = float(clip_actions) if clip_actions is not None else None
        self.rsl_rl_v2 = bool(rsl_rl_v2)
        self.num_envs: int = int(env.num_envs)
        self.device: torch.device = torch.device(env.device)
        self.num_obs, priv_dim, self.num_actions, self.max_episode_length = _env_dims(env)
        self.num_privileged_obs: int | None = int(priv_dim) if priv_dim > 0 else None
        self.cfg = getattr(env, 'cfg', None)

        self.obs_buf: torch.Tensor = torch.zeros((self.num_envs, self.num_obs), device=self.device, dtype=torch.float32)
        self.privileged_obs_buf: torch.Tensor | None = (
            torch.zeros((self.num_envs, self.num_privileged_obs), device=self.device, dtype=torch.float32)
            if self.num_privileged_obs is not None
            else None
        )
        self.rew_buf: torch.Tensor = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        self.reset_buf: torch.Tensor = torch.zeros((self.num_envs,), device=self.device, dtype=torch.long)
        self.extras: dict[str, Any] = {'log': {}, 'observations': {}}

        self._ep_return_acc = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        self._last_obs_dict: dict[str, torch.Tensor] = {}
        self._refresh_from_reset()

    def _refresh_from_reset(self) -> None:
        obs_dict, raw_extras = _env_reset_normalized(self.env)
        self._last_obs_dict = obs_dict
        pol, priv = _extract_obs_tensors(obs_dict)
        self.obs_buf.copy_(pol.to(device=self.device, dtype=torch.float32))
        if priv is not None:
            if self.privileged_obs_buf is None or self.privileged_obs_buf.shape != priv.shape:
                self.privileged_obs_buf = priv.detach().clone().to(device=self.device, dtype=torch.float32)
                self.num_privileged_obs = int(priv.shape[-1])
            else:
                self.privileged_obs_buf.copy_(priv.to(device=self.device, dtype=torch.float32))
        self.rew_buf.zero_()
        self.reset_buf.zero_()
        self._ep_return_acc.zero_()
        log_dict = dict(raw_extras.get('log', {})) if isinstance(raw_extras.get('log'), dict) else {}
        if hasattr(self.env, 'get_log_metrics'):
            log_dict.update(self.env.get_log_metrics())
        self.extras = {
            **raw_extras,
            'log': log_dict,
            'observations': self._last_obs_dict,
            'time_outs': torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool),
        }

    @property
    def unwrapped(self) -> Any:
        return getattr(self.env, 'unwrapped', self.env)

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return _env_ep_len_buf(self.env)

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        if hasattr(self.env, 'episode_length_buf'):
            self.env.episode_length_buf = value
        elif hasattr(self.env, 'episode_len_buf'):
            self.env.episode_len_buf = value

    def get_observations(self) -> Any:
        if self.rsl_rl_v2:
            return self.obs_buf, self.extras
        return self.obs_buf

    def get_privileged_observations(self) -> torch.Tensor | None:
        return self.privileged_obs_buf

    def reset(self) -> Any:
        self._refresh_from_reset()
        if self.rsl_rl_v2:
            return self.obs_buf, self.extras
        return self.obs_buf, self.privileged_obs_buf

    def step(self, actions: torch.Tensor) -> Any:
        act = torch.as_tensor(actions, device=self.device, dtype=torch.float32)
        if self.clip_actions is not None:
            act = act.clamp(-self.clip_actions, self.clip_actions)

        obs_dict, rew, terminated, truncated, raw_extras = _env_step_normalized(self.env, act)
        self._last_obs_dict = obs_dict
        pol, priv = _extract_obs_tensors(obs_dict)
        self.obs_buf.copy_(pol.to(device=self.device, dtype=torch.float32))
        if priv is not None and self.privileged_obs_buf is not None:
            self.privileged_obs_buf.copy_(priv.to(device=self.device, dtype=torch.float32))
        self.rew_buf.copy_(rew.to(device=self.device, dtype=torch.float32))
        dones_bool = terminated | truncated
        self.reset_buf.copy_(dones_bool.to(dtype=torch.long))

        self._ep_return_acc.add_(self.rew_buf)
        log_dict: dict[str, Any] = dict(raw_extras.get('log', {})) if isinstance(raw_extras.get('log'), dict) else {}
        if hasattr(self.env, 'get_log_metrics'):
            log_dict.update(self.env.get_log_metrics())
        log_dict.setdefault('step_reward_mean', float(self.rew_buf.mean().item()))
        log_dict.setdefault('done_rate', float(dones_bool.float().mean().item()))
        if bool(dones_bool.any().item()):
            log_dict['episode_return_mean'] = float(self._ep_return_acc[dones_bool].mean().item())
            self._ep_return_acc.masked_fill_(dones_bool, 0.0)

        self.extras = {
            **raw_extras,
            'log': log_dict,
            'observations': self._last_obs_dict,
            'time_outs': truncated,
        }
        if self.rsl_rl_v2:
            return self.obs_buf, self.rew_buf, self.reset_buf, self.extras
        return self.obs_buf, self.privileged_obs_buf, self.rew_buf, self.reset_buf, self.extras

    def close(self) -> None:
        if hasattr(self.env, 'close'):
            self.env.close()


class DifferentiableEnvWrapper:
    """End-to-end PyTorch autograd rollout wrapper powered by ``FlexGraphDiffGpuSolver``.

    Preserves gradients across multi-step rollouts w.r.t. policy ``actions``, initial Markov
    state ``diff_state``, and physical parameters ``diff_params`` (``beam_E_scale``,
    ``body_mass_scale``, ``contact_mu_scale``, ``joint_kp_scale``).
    """

    def __init__(
        self,
        env_or_cfg: ManagerBasedRLEnv | DirectRLEnv | ManagerBasedRLEnvCfg | DirectRLEnvCfg,
        *,
        physics_dtype: str | None = None,
    ) -> None:
        if isinstance(env_or_cfg, (ManagerBasedRLEnvCfg, DirectRLEnvCfg)):
            sim_upd = env_or_cfg.sim.replace(
                backend='diff_gpu',
                differentiable=True,
                use_cuda_graph=False,
                **({'physics_dtype': physics_dtype} if physics_dtype is not None else {}),
            )
            cfg_use = env_or_cfg.replace(sim=sim_upd, auto_reset=False)
            if isinstance(cfg_use, ManagerBasedRLEnvCfg):
                self.env: ManagerBasedRLEnv | DirectRLEnv = ManagerBasedRLEnv(cfg_use)
            else:
                self.env = DirectRLEnv(cfg_use)
        else:
            self.env = env_or_cfg

        if not self.env.sim.is_differentiable:
            raise ValueError(
                'DifferentiableEnvWrapper requires an environment configured with '
                'SimulationCfg(backend="diff_gpu", differentiable=True).'
            )
        self.sim = self.env.sim
        self.scene = self.env.scene
        self.num_envs: int = int(self.env.num_envs)
        self.device: torch.device = self.env.device
        self.dtype: torch.dtype = self.env.dtype
        if hasattr(self.env, 'action_manager'):
            self.num_actions = int(self.env.action_manager.total_action_dim)
        else:
            self.num_actions = int(self.env.cfg.action_space)

    @property
    def unwrapped(self) -> Any:
        return self.env.unwrapped

    def reset_diff(
        self,
        diff_params: torch.Tensor | None = None,
        *,
        requires_grad_params: bool = False,
        settle_steps: int = 0,
    ) -> tuple[Any, DiffFlexGraphState]:
        """Reset differentiable state cleanly and optionally bind ``diff_params``."""
        obs, _ = self.env.reset()
        if settle_steps > 0:
            self.sim.reset(settle_steps=settle_steps)
            self.scene.update(0.0)
            obs = (
                self.env.observation_manager.compute()
                if hasattr(self.env, 'observation_manager')
                else self.env._get_observations()
            )
        if diff_params is not None:
            self.sim.diff_params = diff_params
        elif requires_grad_params:
            self.sim.diff_params = self.sim.solver.default_diff_params(requires_grad=True)
        else:
            self.sim.diff_params = self.sim.solver.default_diff_params(requires_grad=False)
        assert self.sim.diff_state is not None
        return obs, self.sim.diff_state

    def step_diff(
        self,
        actions: torch.Tensor,
        *,
        diff_params: torch.Tensor | None = None,
    ) -> tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Differentiable RL step preserving PyTorch autograd through IFT physics."""
        if diff_params is not None:
            self.sim.diff_params = diff_params
        return self.env.step_no_reset(actions)

    def rollout_diff(
        self,
        actions_or_policy: torch.Tensor | Callable[[Any, int], torch.Tensor],
        horizon: int | None = None,
        *,
        diff_params: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Execute a differentiable trajectory rollout over ``horizon`` RL steps."""
        if diff_params is not None:
            self.sim.diff_params = diff_params
        if callable(actions_or_policy):
            if horizon is None or horizon < 1:
                raise ValueError('horizon >= 1 is required when rolling out a callable policy')
            T = int(horizon)
            obs_cur = (
                self.env.observation_manager.compute()
                if hasattr(self.env, 'observation_manager')
                else self.env._get_observations()
            )
        else:
            seq = actions_or_policy
            if seq.ndim != 3:
                raise ValueError(f'action trajectory must have shape (B, T, A), got {tuple(seq.shape)}')
            T = int(seq.shape[1]) if horizon is None else int(horizon)
            obs_cur = None

        rewards: list[torch.Tensor] = []
        obs_list: list[Any] = []
        for t in range(T):
            act_t = actions_or_policy(obs_cur, t) if callable(actions_or_policy) else actions_or_policy[:, t, :]
            obs_cur, rew_t, _, _, _ = self.step_diff(act_t)
            rewards.append(rew_t)
            obs_list.append(obs_cur)

        rew_stack = torch.stack(rewards, dim=1) if rewards else torch.zeros((self.num_envs, 0), device=self.device)
        return {
            'obs_traj': obs_list,
            'rewards': rew_stack,
            'total_reward': rew_stack.sum(dim=1),
            'final_state': self.sim.diff_state,
        }

    def close(self) -> None:
        self.env.close()


# ---------------------------------------------------------------------------
# IsaacLab Compatibility Shim (`sys.modules['isaaclab*']`)
# ---------------------------------------------------------------------------
def _make_module(name: str, attrs: dict[str, Any], *, is_pkg: bool = False) -> ModuleType:
    mod = ModuleType(name)
    mod.__dict__.update(attrs)
    if is_pkg:
        mod.__path__ = []  # type: ignore[attr-defined]
    return mod


def install_isaaclab_compat_shim(*, force: bool = False) -> dict[str, ModuleType]:
    """Install virtual ``isaaclab.*`` modules backed by ``flexgraph.lab`` into ``sys.modules``.

    Skips installation if an official ``isaaclab`` package is already discoverable, unless
    ``force=True``. Returns the mapping of installed module names to ``ModuleType`` objects.
    """
    if not force and importlib.util.find_spec('isaaclab') is not None:
        return {}

    import flexgraph.lab as lab
    from flexgraph.lab import assets, envs, managers, scene, sensors, sim, tasks, utils, wrappers

    math_mod = _make_module(
        'isaaclab.utils.math',
        {
            'quat_mul': utils.quat_mul_wxyz,
            'quat_conjugate': utils.quat_conjugate_wxyz,
            'quat_rotate': utils.quat_rotate_wxyz,
            'quat_rotate_inverse': utils.quat_rotate_inverse_wxyz,
            'yaw_quat': utils.yaw_quat_wxyz,
            'quat_xyzw_to_wxyz': utils.quat_xyzw_to_wxyz,
            'quat_wxyz_to_xyzw': utils.quat_wxyz_to_xyzw,
        },
    )
    configclass_mod = _make_module(
        'isaaclab.utils.configclass',
        {'configclass': utils.configclass, 'MISSING': utils.MISSING},
    )
    utils_mod = _make_module(
        'isaaclab.utils',
        {
            'configclass': utils.configclass,
            'MISSING': utils.MISSING,
            'configclass_mod': configclass_mod,
            'math': math_mod,
        },
        is_pkg=True,
    )
    app_mod = _make_module('isaaclab.app', {'AppLauncher': utils.AppLauncher})
    sim_mod = _make_module(
        'isaaclab.sim',
        {
            'SimulationCfg': sim.SimulationCfg,
            'SimulationContext': sim.SimulationContext,
            'TerrainCfg': sim.TerrainCfg,
        },
    )
    terrains_mod = _make_module(
        'isaaclab.terrains',
        {'TerrainCfg': sim.TerrainCfg, 'TerrainImporterCfg': sim.TerrainCfg},
    )
    assets_mod = _make_module(
        'isaaclab.assets',
        {
            'ActuatorCfg': assets.ActuatorCfg,
            'Articulation': assets.Articulation,
            'ArticulationCfg': assets.ArticulationCfg,
            'ArticulationData': assets.ArticulationData,
            'AssetBaseCfg': assets.AssetBaseCfg,
            'DeformableObject': assets.DeformableObject,
            'DeformableObjectCfg': assets.DeformableObjectCfg,
            'DeformableObjectData': assets.DeformableObjectData,
            'InitStateCfg': assets.InitStateCfg,
            'RigidObject': assets.RigidObject,
            'RigidObjectCfg': assets.RigidObjectCfg,
            'RigidObjectData': assets.RigidObjectData,
        },
    )
    patterns_mod = _make_module(
        'isaaclab.sensors.ray_caster.patterns',
        {'GridPatternCfg': sensors.GridPatternCfg},
    )
    sensors_mod = _make_module(
        'isaaclab.sensors',
        {
            'ContactSensor': sensors.ContactSensor,
            'ContactSensorCfg': sensors.ContactSensorCfg,
            'ContactSensorData': sensors.ContactSensorData,
            'DepthCamera': sensors.DepthCamera,
            'DepthCameraCfg': sensors.DepthCameraCfg,
            'DepthCameraData': sensors.DepthCameraData,
            'GridPatternCfg': sensors.GridPatternCfg,
            'RayCaster': sensors.RayCaster,
            'RayCasterCfg': sensors.RayCasterCfg,
            'RayCasterData': sensors.RayCasterData,
            'TactileSensor': sensors.TactileSensor,
            'TactileSensorCfg': sensors.TactileSensorCfg,
            'TactileSensorData': sensors.TactileSensorData,
            'patterns': patterns_mod,
        },
        is_pkg=True,
    )
    scene_mod = _make_module(
        'isaaclab.scene',
        {'InteractiveScene': scene.InteractiveScene, 'InteractiveSceneCfg': scene.InteractiveSceneCfg},
    )
    managers_mod = _make_module(
        'isaaclab.managers',
        {
            'ActionManager': managers.ActionManager,
            'ActionTerm': managers.ActionTerm,
            'ActionTermCfg': managers.ActionTermCfg,
            'CommandManager': managers.CommandManager,
            'CommandTerm': managers.CommandTerm,
            'CommandTermCfg': managers.CommandTermCfg,
            'DoneTerm': managers.TerminationTermCfg,
            'EventManager': managers.EventManager,
            'EventTerm': managers.EventTermCfg,
            'EventTermCfg': managers.EventTermCfg,
            'ObsGroup': managers.ObservationGroupCfg,
            'ObsTerm': managers.ObservationTermCfg,
            'ObservationGroupCfg': managers.ObservationGroupCfg,
            'ObservationManager': managers.ObservationManager,
            'ObservationTermCfg': managers.ObservationTermCfg,
            'RewTerm': managers.RewardTermCfg,
            'RewardManager': managers.RewardManager,
            'RewardTermCfg': managers.RewardTermCfg,
            'SceneEntityCfg': managers.SceneEntityCfg,
            'TerminationManager': managers.TerminationManager,
            'TerminationTermCfg': managers.TerminationTermCfg,
        },
    )
    mdp_attrs: dict[str, Any] = {
        name: getattr(tasks, name) for name in tasks.__all__
    }
    mdp_attrs.update(
        {
            'ActionTermCfg': managers.ActionTermCfg,
            'DeltaActuatorActionCfg': managers.DeltaActuatorActionCfg,
            'JointPositionActionCfg': managers.JointPositionActionCfg,
            'TendonPullActionCfg': managers.TendonPullActionCfg,
            'UniformVelocityCommandCfg': managers.UniformVelocityCommandCfg,
            'push_by_setting_velocity': managers.push_by_setting_velocity,
            'randomize_flexgraph_physics': managers.randomize_flexgraph_physics,
            'reset_joints_by_offset': managers.reset_joints_by_offset,
            'reset_root_state_uniform': managers.reset_root_state_uniform,
        }
    )
    mdp_mod = _make_module('isaaclab.envs.mdp', mdp_attrs)
    envs_mod = _make_module(
        'isaaclab.envs',
        {
            'DirectRLEnv': envs.DirectRLEnv,
            'DirectRLEnvCfg': envs.DirectRLEnvCfg,
            'ManagerBasedRLEnv': envs.ManagerBasedRLEnv,
            'ManagerBasedRLEnvCfg': envs.ManagerBasedRLEnvCfg,
            'mdp': mdp_mod,
        },
        is_pkg=True,
    )
    wrappers_mod = _make_module(
        'isaaclab.wrappers',
        {
            'RslRlVecEnvWrapper': wrappers.RslRlVecEnvWrapper,
            'GymnasiumVecEnvWrapper': wrappers.GymnasiumVecEnvWrapper,
            'UnitreeRslRlCompatWrapper': wrappers.UnitreeRslRlCompatWrapper,
            'DifferentiableEnvWrapper': wrappers.DifferentiableEnvWrapper,
        },
    )
    root_mod = _make_module(
        'isaaclab',
        {
            '__version__': 'flexgraph-lab-compat',
            'app': app_mod,
            'assets': assets_mod,
            'envs': envs_mod,
            'managers': managers_mod,
            'scene': scene_mod,
            'sensors': sensors_mod,
            'sim': sim_mod,
            'terrains': terrains_mod,
            'utils': utils_mod,
            'wrappers': wrappers_mod,
            'flexgraph_lab': lab,
        },
        is_pkg=True,
    )

    installed: dict[str, ModuleType] = {
        'isaaclab': root_mod,
        'isaaclab.app': app_mod,
        'isaaclab.utils': utils_mod,
        'isaaclab.utils.configclass': configclass_mod,
        'isaaclab.utils.math': math_mod,
        'isaaclab.sim': sim_mod,
        'isaaclab.terrains': terrains_mod,
        'isaaclab.assets': assets_mod,
        'isaaclab.sensors': sensors_mod,
        'isaaclab.sensors.ray_caster': _make_module(
            'isaaclab.sensors.ray_caster', {'patterns': patterns_mod}, is_pkg=True
        ),
        'isaaclab.sensors.ray_caster.patterns': patterns_mod,
        'isaaclab.scene': scene_mod,
        'isaaclab.managers': managers_mod,
        'isaaclab.envs': envs_mod,
        'isaaclab.envs.mdp': mdp_mod,
        'isaaclab.wrappers': wrappers_mod,
    }
    for mod_name, mod_obj in installed.items():
        if force or mod_name not in sys.modules:
            sys.modules[mod_name] = mod_obj
    return installed
