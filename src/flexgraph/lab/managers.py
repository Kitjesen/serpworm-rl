"""IsaacLab 6-Manager architecture natively running on FlexGraph GPU & Diff-GPU states."""
from __future__ import annotations

import dataclasses
import math
from typing import Any, Callable, Sequence

import torch

from flexgraph.lab.assets import _match_regex_names, _resolve_env_indices
from flexgraph.lab.utils import configclass

__all__ = [
    'ActionManager',
    'ActionTerm',
    'ActionTermCfg',
    'CommandManager',
    'CommandTerm',
    'CommandTermCfg',
    'DeltaActuatorAction',
    'DeltaActuatorActionCfg',
    'EventManager',
    'EventTerm',
    'EventTermCfg',
    'JointPositionAction',
    'JointPositionActionCfg',
    'ObservationGroupCfg',
    'ObservationManager',
    'ObservationTermCfg',
    'RewardManager',
    'RewardTermCfg',
    'SceneEntityCfg',
    'TendonPullAction',
    'TendonPullActionCfg',
    'TerminationManager',
    'TerminationTermCfg',
    'UniformVelocityCommand',
    'UniformVelocityCommandCfg',
    'push_by_setting_velocity',
    'randomize_flexgraph_physics',
    'reset_joints_by_offset',
    'reset_root_state_uniform',
]


def _collect_cfg_terms(cfg: Any, expected_type: type[Any] | tuple[type[Any], ...]) -> list[tuple[str, Any]]:
    """Extract ordered ``(name, term_cfg)`` entries from a ``@configclass`` or plain dict."""
    if cfg is None:
        return []
    if isinstance(cfg, dict):
        return [(str(k), v) for k, v in cfg.items() if isinstance(v, expected_type)]
    out: dict[str, Any] = {}
    if dataclasses.is_dataclass(cfg):
        for f in dataclasses.fields(cfg):
            val = getattr(cfg, f.name)
            if isinstance(val, expected_type):
                out[f.name] = val
    for k, v in vars(cfg).items():
        if not k.startswith('_') and k not in out and isinstance(v, expected_type):
            out[k] = v
    terms_dict = getattr(cfg, 'terms', None)
    if isinstance(terms_dict, dict):
        for k, v in terms_dict.items():
            if k not in out and isinstance(v, expected_type):
                out[str(k)] = v
    return list(out.items())


@configclass
class SceneEntityCfg:
    """Reference to a scene entity with optional regex-resolved joint/body subsets."""

    name: str = 'robot'
    joint_names: str | tuple[str, ...] | list[str] | None = None
    body_names: str | tuple[str, ...] | list[str] | None = None
    joint_ids: slice | list[int] = slice(None)
    body_ids: slice | list[int] = slice(None)
    preserve_order: bool = False
    _resolved: bool = False

    def resolve(self, scene: Any) -> 'SceneEntityCfg':
        entity = scene[self.name]
        if self.joint_names is not None and hasattr(entity, 'find_joints'):
            jids, _ = entity.find_joints(self.joint_names, preserve_order=self.preserve_order)
            self.joint_ids = jids
        if self.body_names is not None:
            if hasattr(entity, 'find_bodies'):
                bids, _ = entity.find_bodies(self.body_names, preserve_order=self.preserve_order)
                self.body_ids = bids
            elif hasattr(entity, 'body_names'):
                bids, _ = _match_regex_names(entity.body_names, self.body_names, preserve_order=self.preserve_order)
                self.body_ids = bids
        self._resolved = True
        return self


def _resolve_params(params: dict[str, Any], scene: Any) -> dict[str, Any]:
    resolved: dict[str, Any] = {}
    for k, v in params.items():
        if isinstance(v, SceneEntityCfg):
            v_copy = v.copy()
            v_copy.resolve(scene)
            resolved[k] = v_copy
        else:
            resolved[k] = v
    return resolved


# ---------------------------------------------------------------------------
# 1. ObservationManager
# ---------------------------------------------------------------------------
@configclass
class ObservationTermCfg:
    """Configuration for a single observation term."""

    func: Callable[..., torch.Tensor] = lambda env: torch.zeros((env.num_envs, 0), device=env.device)
    params: dict[str, Any] = {}
    noise: tuple[Any, ...] | float | None = None
    clip: tuple[float, float] | None = None
    scale: float | tuple[float, ...] | torch.Tensor | None = None
    history_length: int = 0
    flatten_history_dim: bool = True


@configclass
class ObservationGroupCfg:
    """Configuration for a named observation group (e.g. ``policy`` or ``critic``)."""

    concatenate_terms: bool = True
    enable_corruption: bool = True
    history_length: int | None = None
    flatten_history_dim: bool = True
    terms: dict[str, ObservationTermCfg] = {}


def _apply_obs_noise(x: torch.Tensor, noise_cfg: Any) -> torch.Tensor:
    if noise_cfg is None:
        return x
    if isinstance(noise_cfg, (int, float)):
        std = float(noise_cfg)
        return x + std * torch.randn_like(x) if std > 0.0 else x
    if isinstance(noise_cfg, (tuple, list)) and noise_cfg:
        kind = str(noise_cfg[0]).lower()
        if kind in ('gaussian', 'normal'):
            std = float(noise_cfg[1])
            return x + std * torch.randn_like(x) if std > 0.0 else x
        if kind == 'uniform':
            lo = float(noise_cfg[1])
            hi = float(noise_cfg[2]) if len(noise_cfg) > 2 else -lo
            if hi < lo:
                lo, hi = hi, lo
            return x + torch.empty_like(x).uniform_(lo, hi)
    if callable(noise_cfg):
        return noise_cfg(x)
    return x


class ObservationManager:
    """Computes, corrupts, clips, scales, and stacks rolling observation histories per group."""

    def __init__(self, cfg: Any, env: Any) -> None:
        self.cfg = cfg
        self.env = env
        self.num_envs: int = env.num_envs
        self.device: torch.device = env.device

        groups = _collect_cfg_terms(cfg, ObservationGroupCfg)
        if not groups and isinstance(cfg, dict):
            groups = list(cfg.items())

        self._group_cfgs: dict[str, ObservationGroupCfg] = {}
        self._group_terms: dict[str, list[tuple[str, ObservationTermCfg, dict[str, Any]]]] = {}
        self._term_histories: dict[tuple[str, str], torch.Tensor] = {}
        self.active_terms: dict[str, list[str]] = {}
        self.group_obs_term_dim: dict[str, list[tuple[int, ...]]] = {}
        self.group_obs_dim: dict[str, Any] = {}

        for gname, gcfg in groups:
            self._group_cfgs[gname] = gcfg
            terms = _collect_cfg_terms(gcfg, ObservationTermCfg)
            resolved_list: list[tuple[str, ObservationTermCfg, dict[str, Any]]] = []
            term_names: list[str] = []
            for tname, tcfg in terms:
                rparams = _resolve_params(tcfg.params, env.scene)
                resolved_list.append((tname, tcfg, rparams))
                term_names.append(tname)
            self._group_terms[gname] = resolved_list
            self.active_terms[gname] = term_names

        self._prepare_dims()

    def _eff_history_len(self, gcfg: ObservationGroupCfg, tcfg: ObservationTermCfg) -> int:
        if tcfg.history_length > 0:
            return int(tcfg.history_length)
        if gcfg.history_length is not None and int(gcfg.history_length) > 0:
            return int(gcfg.history_length)
        return 0

    def _prepare_dims(self) -> None:
        with torch.no_grad():
            for gname, gcfg in self._group_cfgs.items():
                term_dims: list[tuple[int, ...]] = []
                flat_total = 0
                dict_dims: dict[str, tuple[int, ...]] = {}
                for tname, tcfg, rparams in self._group_terms[gname]:
                    raw = tcfg.func(self.env, **rparams)
                    h_len = self._eff_history_len(gcfg, tcfg)
                    if h_len > 1:
                        buf = raw[:, None].expand(self.num_envs, h_len, *raw.shape[1:]).clone()
                        self._term_histories[(gname, tname)] = buf
                        flatten = bool(tcfg.flatten_history_dim and gcfg.flatten_history_dim)
                        tdim = (h_len * int(raw[0].numel()),) if flatten else (h_len, *raw.shape[1:])
                    else:
                        tdim = tuple(raw.shape[1:])
                    term_dims.append(tdim)
                    dict_dims[tname] = tdim
                    flat_total += int(math.prod(tdim)) if tdim else 1
                self.group_obs_term_dim[gname] = term_dims
                self.group_obs_dim[gname] = (flat_total,) if gcfg.concatenate_terms else dict_dims

    def group_obs_flat_dim(self, group_name: str) -> int:
        dim = self.group_obs_dim[group_name]
        if isinstance(dim, dict):
            return sum(int(math.prod(v)) for v in dim.values())
        return int(math.prod(dim))

    def _eval_term(
        self,
        gname: str,
        gcfg: ObservationGroupCfg,
        tname: str,
        tcfg: ObservationTermCfg,
        rparams: dict[str, Any],
    ) -> torch.Tensor:
        val = tcfg.func(self.env, **rparams)
        if gcfg.enable_corruption and tcfg.noise is not None:
            val = _apply_obs_noise(val, tcfg.noise)
        if tcfg.clip is not None:
            val = val.clamp(float(tcfg.clip[0]), float(tcfg.clip[1]))
        if tcfg.scale is not None:
            sc = (
                tcfg.scale.to(device=val.device, dtype=val.dtype)
                if isinstance(tcfg.scale, torch.Tensor)
                else (
                    float(tcfg.scale)
                    if isinstance(tcfg.scale, (int, float))
                    else torch.tensor(tcfg.scale, device=val.device, dtype=val.dtype)
                )
            )
            val = val * sc

        h_len = self._eff_history_len(gcfg, tcfg)
        if h_len > 1:
            key = (gname, tname)
            prev = self._term_histories[key].to(device=val.device, dtype=val.dtype)
            buf = torch.cat((prev[:, 1:], val[:, None]), dim=1)
            self._term_histories[key] = buf if self.env.sim.is_differentiable else buf.detach()
            flatten = bool(tcfg.flatten_history_dim and gcfg.flatten_history_dim)
            return buf.reshape(self.num_envs, -1) if flatten else buf
        return val

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        eids = _resolve_env_indices(env_ids, self.num_envs, self.device)
        if not self._term_histories:
            return
        mask = None
        if eids is not None:
            if eids.numel() == 0:
                return
            mask = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
            mask[eids] = True

        for gname, gcfg in self._group_cfgs.items():
            for tname, tcfg, rparams in self._group_terms[gname]:
                key = (gname, tname)
                if key not in self._term_histories:
                    continue
                val = tcfg.func(self.env, **rparams)
                if tcfg.clip is not None:
                    val = val.clamp(float(tcfg.clip[0]), float(tcfg.clip[1]))
                if tcfg.scale is not None and isinstance(tcfg.scale, (int, float)):
                    val = val * float(tcfg.scale)
                h_len = self._eff_history_len(gcfg, tcfg)
                filled = val[:, None].expand(self.num_envs, h_len, *val.shape[1:])
                if mask is None:
                    self._term_histories[key] = filled.clone()
                else:
                    cur = self._term_histories[key]
                    expand_m = mask.reshape(self.num_envs, *([1] * (cur.ndim - 1)))
                    self._term_histories[key] = torch.where(expand_m, filled.to(dtype=cur.dtype), cur)

    def compute(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for gname, gcfg in self._group_cfgs.items():
            if gcfg.concatenate_terms:
                parts = [
                    self._eval_term(gname, gcfg, tname, tcfg, rparams).reshape(self.num_envs, -1).float()
                    for tname, tcfg, rparams in self._group_terms[gname]
                ]
                out[gname] = (
                    torch.cat(parts, dim=-1)
                    if parts
                    else torch.zeros((self.num_envs, 0), device=self.device, dtype=torch.float32)
                )
            else:
                out[gname] = {
                    tname: self._eval_term(gname, gcfg, tname, tcfg, rparams).float()
                    for tname, tcfg, rparams in self._group_terms[gname]
                }
        return out


# ---------------------------------------------------------------------------
# 2. RewardManager
# ---------------------------------------------------------------------------
@configclass
class RewardTermCfg:
    """Configuration for a single weighted MDP reward term."""

    func: Callable[..., torch.Tensor] = lambda env: torch.zeros((env.num_envs,), device=env.device)
    weight: float = 1.0
    params: dict[str, Any] = {}
    scale_by_dt: bool = True


class RewardManager:
    """Computes weighted reward sums and tracks per-term episodic returns."""

    def __init__(self, cfg: Any, env: Any) -> None:
        self.cfg = cfg
        self.env = env
        self.num_envs: int = env.num_envs
        self.device: torch.device = env.device

        terms = _collect_cfg_terms(cfg, RewardTermCfg)
        self._terms: list[tuple[str, RewardTermCfg, dict[str, Any]]] = [
            (name, tcfg, _resolve_params(tcfg.params, env.scene)) for name, tcfg in terms
        ]
        self.active_terms: list[str] = [name for name, _, _ in self._terms]
        self._episode_sums: dict[str, torch.Tensor] = {
            name: torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
            for name in self.active_terms
        }
        self._step_reward = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)

    def get_term_cfg(self, term_name: str) -> RewardTermCfg:
        for name, tcfg, _ in self._terms:
            if name == term_name:
                return tcfg
        raise KeyError(f'Reward term {term_name!r} not found')

    def compute(self, dt: float) -> torch.Tensor:
        dt_f = float(dt)
        total: torch.Tensor | None = None
        for name, tcfg, rparams in self._terms:
            if float(tcfg.weight) == 0.0:
                continue
            raw = tcfg.func(self.env, **rparams).float()
            mult = float(tcfg.weight) * (dt_f if tcfg.scale_by_dt else 1.0)
            val = raw * mult
            with torch.no_grad():
                self._episode_sums[name].add_(val.detach())
            total = val if total is None else (total + val)
        if total is None:
            total = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)
        self._step_reward = total
        return total

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        eids = _resolve_env_indices(env_ids, self.num_envs, self.device)
        extras: dict[str, torch.Tensor] = {}
        denom = max(float(getattr(self.env, 'max_episode_length_s', 1.0)), 1e-6)
        for name in self.active_terms:
            buf = self._episode_sums[name]
            if eids is None:
                extras[f'Episode_Reward/{name}'] = buf.mean() / denom
                buf.zero_()
            elif eids.numel() > 0:
                extras[f'Episode_Reward/{name}'] = buf[eids].mean() / denom
                buf[eids] = 0.0
            else:
                extras[f'Episode_Reward/{name}'] = torch.zeros((), device=self.device, dtype=torch.float32)
        return extras


# ---------------------------------------------------------------------------
# 3. TerminationManager
# ---------------------------------------------------------------------------
@configclass
class TerminationTermCfg:
    """Configuration for a termination or time-out truncation condition."""

    func: Callable[..., torch.Tensor] = lambda env: torch.zeros((env.num_envs,), device=env.device, dtype=torch.bool)
    time_out: bool = False
    params: dict[str, Any] = {}


class TerminationManager:
    """Tracks physical terminations vs time-limit truncations separately for exact GAE bootstrapping."""

    def __init__(self, cfg: Any, env: Any) -> None:
        self.cfg = cfg
        self.env = env
        self.num_envs: int = env.num_envs
        self.device: torch.device = env.device

        terms = _collect_cfg_terms(cfg, TerminationTermCfg)
        self._terms: list[tuple[str, TerminationTermCfg, dict[str, Any]]] = [
            (name, tcfg, _resolve_params(tcfg.params, env.scene)) for name, tcfg in terms
        ]
        self.active_terms: list[str] = [name for name, _, _ in self._terms]
        self.terminated = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self.time_outs = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self.dones = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self._term_dones: dict[str, torch.Tensor] = {
            name: torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
            for name in self.active_terms
        }

    def compute(self) -> torch.Tensor:
        self.terminated.zero_()
        self.time_outs.zero_()
        for name, tcfg, rparams in self._terms:
            val = tcfg.func(self.env, **rparams).to(device=self.device, dtype=torch.bool).reshape(self.num_envs)
            self._term_dones[name] = val
            if tcfg.time_out:
                self.time_outs.logical_or_(val)
            else:
                self.terminated.logical_or_(val)
        self.time_outs.logical_and_(~self.terminated)
        self.dones = self.terminated | self.time_outs
        return self.dones

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        eids = _resolve_env_indices(env_ids, self.num_envs, self.device)
        extras: dict[str, torch.Tensor] = {}
        for name, buf in self._term_dones.items():
            if eids is None:
                extras[f'Episode_Termination/{name}'] = buf.float().mean()
                buf.zero_()
            elif eids.numel() > 0:
                extras[f'Episode_Termination/{name}'] = buf[eids].float().mean()
                buf[eids] = False
            else:
                extras[f'Episode_Termination/{name}'] = torch.zeros((), device=self.device, dtype=torch.float32)
        return extras


# ---------------------------------------------------------------------------
# 4. EventManager + Built-in FlexGraph GPU Events
# ---------------------------------------------------------------------------
@configclass
class EventTermCfg:
    """Configuration for startup, reset, or interval domain randomization / disturbance events."""

    func: Callable[..., None] = lambda env, env_ids: None
    mode: str = 'reset'  # 'startup' | 'reset' | 'interval'
    interval_range_s: tuple[float, float] | None = None
    is_global_time: bool = False
    params: dict[str, Any] = {}


class EventTerm:
    """Runtime wrapper managing per-env timer scheduling for an ``EventTermCfg``."""

    def __init__(self, name: str, cfg: EventTermCfg, env: Any) -> None:
        self.name = name
        self.cfg = cfg
        self.env = env
        self.params = _resolve_params(cfg.params, env.scene)
        self.mode = str(cfg.mode).lower().strip()
        if self.mode not in ('startup', 'reset', 'interval'):
            raise ValueError(f'EventTerm {name!r} has invalid mode {cfg.mode!r}')
        self.time_left: torch.Tensor | None = None
        if self.mode == 'interval':
            self.time_left = torch.zeros((env.num_envs,), device=env.device, dtype=torch.float32)
            self._resample_timer(None)

    def _resample_timer(self, mask: torch.Tensor | None) -> None:
        assert self.time_left is not None
        rng = self.cfg.interval_range_s or (2.0, 4.0)
        lo, hi = float(rng[0]), float(rng[1])
        if mask is None:
            if lo == hi:
                self.time_left.fill_(lo)
            else:
                self.time_left.uniform_(lo, hi)
        else:
            sampled = (
                torch.full_like(self.time_left, lo)
                if lo == hi
                else torch.empty_like(self.time_left).uniform_(lo, hi)
            )
            self.time_left.copy_(torch.where(mask, sampled, self.time_left))


class EventManager:
    """Schedules and executes startup, reset, and interval events."""

    def __init__(self, cfg: Any, env: Any) -> None:
        self.cfg = cfg
        self.env = env
        self.num_envs: int = env.num_envs
        self.device: torch.device = env.device

        terms = _collect_cfg_terms(cfg, EventTermCfg)
        self._terms: list[EventTerm] = [EventTerm(name, tcfg, env) for name, tcfg in terms]
        self.active_terms: list[str] = [t.name for t in self._terms]

    def apply(
        self,
        mode: str,
        env_ids: Sequence[int] | torch.Tensor | None = None,
        dt: float | None = None,
    ) -> None:
        m = str(mode).lower().strip()
        if m == 'startup':
            all_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
            for term in self._terms:
                if term.mode == 'startup':
                    term.cfg.func(self.env, all_ids, **term.params)
            return

        if m == 'reset':
            eids = _resolve_env_indices(env_ids, self.num_envs, self.device)
            if eids is None:
                eids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
            if eids.numel() == 0:
                return
            mask = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
            mask[eids] = True
            for term in self._terms:
                if term.mode == 'reset':
                    term.cfg.func(self.env, eids, **term.params)
                elif term.mode == 'interval':
                    term._resample_timer(mask)
            return

        if m == 'interval':
            dt_f = float(dt if dt is not None else getattr(self.env, 'step_dt', 0.01))
            for term in self._terms:
                if term.mode != 'interval':
                    continue
                assert term.time_left is not None
                term.time_left.sub_(dt_f)
                ready = term.time_left <= 0.0
                if bool(ready.any().item()):
                    eids = torch.where(ready)[0]
                    term.cfg.func(self.env, eids, **term.params)
                    term._resample_timer(ready)
            return

        raise ValueError(f'Unknown EventManager mode: {mode!r}')


def randomize_flexgraph_physics(
    env: Any,
    env_ids: torch.Tensor,
    *,
    mass_scale_range: tuple[float, float] | None = (0.90, 1.10),
    mu_scale_range: tuple[float, float] | None = (0.75, 1.25),
    rolling_scale_range: tuple[float, float] | None = (0.80, 1.25),
    clutch_drag_range: tuple[float, float] | None = None,
    beam_stiffness_scale_range: tuple[float, float] | None = (0.85, 1.15),
    tendon_stiffness_scale_range: tuple[float, float] | None = (0.85, 1.15),
    tendon_slack_delta_range: tuple[float, float] | None = (0.0, 0.0),
    joint_kp_scale_range: tuple[float, float] | None = (0.85, 1.15),
    joint_kd_scale_range: tuple[float, float] | None = (0.85, 1.15),
) -> None:
    """Zero-sync GPU randomization across all 9 FlexGraph physical DR parameters."""
    sim = env.sim
    B, dev, dt = sim.num_envs, sim.device, sim.dtype
    mask = sim._coerce_env_mask(env_ids)
    if not bool(mask.any().item()):
        return

    def _sample(rng: tuple[float, float] | None) -> torch.Tensor | None:
        if rng is None:
            return None
        lo, hi = float(rng[0]), float(rng[1])
        if lo == hi:
            return torch.full((B,), lo, device=dev, dtype=dt)
        return torch.empty((B,), device=dev, dtype=dt).uniform_(lo, hi)

    sim.apply_domain_rand(
        mask,
        mass_scale=_sample(mass_scale_range),
        mu_scale=_sample(mu_scale_range),
        rolling_scale=_sample(rolling_scale_range),
        clutch_drag=_sample(clutch_drag_range),
        beam_stiffness_scale=_sample(beam_stiffness_scale_range),
        tendon_stiffness_scale=_sample(tendon_stiffness_scale_range),
        tendon_slack_delta=_sample(tendon_slack_delta_range),
        joint_kp_scale=_sample(joint_kp_scale_range),
        joint_kd_scale=_sample(joint_kd_scale_range),
    )


def push_by_setting_velocity(
    env: Any,
    env_ids: torch.Tensor,
    *,
    velocity_range: dict[str, tuple[float, float]] | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg('robot'),
) -> None:
    """Apply random velocity perturbations safely across free bodies using single-slice SoA writes."""
    eids = _resolve_env_indices(env_ids, env.num_envs, env.device)
    if eids is None or eids.numel() == 0:
        return
    vr = velocity_range or {'x': (-0.35, 0.35), 'y': (-0.35, 0.35)}
    asset = env.scene[asset_cfg.name]
    sim = env.sim
    dev, dt = sim.device, sim.dtype
    n_e = int(eids.numel())
    axis_map = {'x': 0, 'y': 1, 'z': 2, 'roll': 3, 'pitch': 4, 'yaw': 5}

    dv = torch.zeros((n_e, 1, 6), device=dev, dtype=dt)
    for k, (lo, hi) in vr.items():
        if k in axis_map:
            ax = axis_map[k]
            dv[:, 0, ax] = (
                torch.full((n_e,), float(lo), device=dev, dtype=dt)
                if lo == hi
                else torch.empty((n_e,), device=dev, dtype=dt).uniform_(float(lo), float(hi))
            )

    P = sim.P
    free_mask = (~sim.solver.fixed_mask)[None, :, None].to(dtype=dt) if hasattr(sim.solver, 'fixed_mask') else 1.0
    if sim.is_differentiable:
        v_cur = sim.v.clone()
        v_cur[eids, :P, :6] = v_cur[eids, :P, :6] + dv * free_mask
        assert sim.diff_state is not None
        sim.diff_state = sim.diff_state.__class__(
            x=sim.diff_state.x,
            v=v_cur,
            act_state=sim.diff_state.act_state,
            ten_tens=sim.diff_state.ten_tens,
            rut=sim.diff_state.rut,
            mem=sim.diff_state.mem,
            spin=sim.diff_state.spin,
            angle=sim.diff_state.angle,
            play=sim.diff_state.play,
        )
    else:
        # Single-bracket slice write directly updates FlexGraphGpuSolver._v_soa!
        cur_sub = sim.v[eids, :P, :6]
        sim.v[eids, :P, :6] = cur_sub + dv * free_mask


def reset_root_state_uniform(
    env: Any,
    env_ids: torch.Tensor,
    *,
    pose_range: dict[str, tuple[float, float]] | None = None,
    velocity_range: dict[str, tuple[float, float]] | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg('robot'),
) -> None:
    """Reset root pose and velocity with uniform perturbations around ``default_root_state``."""
    eids = _resolve_env_indices(env_ids, env.num_envs, env.device)
    if eids is None or eids.numel() == 0:
        return
    asset = env.scene[asset_cfg.name]
    dev, dt = asset.device, asset.dtype
    n_e = int(eids.numel())
    root_state = asset.data.default_root_state[eids].clone()

    pr = pose_range or {}
    for k, idx in (('x', 0), ('y', 1), ('z', 2)):
        if k in pr:
            lo, hi = float(pr[k][0]), float(pr[k][1])
            root_state[:, idx] += (
                lo if lo == hi else torch.empty((n_e,), device=dev, dtype=dt).uniform_(lo, hi)
            )
    if 'yaw' in pr:
        lo, hi = float(pr['yaw'][0]), float(pr['yaw'][1])
        yaw = (
            torch.full((n_e,), lo, device=dev, dtype=dt)
            if lo == hi
            else torch.empty((n_e,), device=dev, dtype=dt).uniform_(lo, hi)
        )
        half = 0.5 * yaw
        q_yaw = torch.stack((torch.cos(half), torch.zeros_like(half), torch.zeros_like(half), torch.sin(half)), dim=-1)
        from flexgraph.lab.utils import quat_mul_wxyz

        root_state[:, 3:7] = quat_mul_wxyz(q_yaw, root_state[:, 3:7])

    vr = velocity_range or {}
    for k, idx in (('x', 7), ('y', 8), ('z', 9), ('roll', 10), ('pitch', 11), ('yaw', 12)):
        if k in vr:
            lo, hi = float(vr[k][0]), float(vr[k][1])
            root_state[:, idx] += (
                lo if lo == hi else torch.empty((n_e,), device=dev, dtype=dt).uniform_(lo, hi)
            )

    asset.write_root_state_to_sim(root_state, env_ids=eids, quat_order='wxyz')


def reset_joints_by_offset(
    env: Any,
    env_ids: torch.Tensor,
    *,
    position_range: tuple[float, float] = (0.0, 0.0),
    velocity_range: tuple[float, float] = (0.0, 0.0),
    asset_cfg: SceneEntityCfg = SceneEntityCfg('robot'),
) -> None:
    """Reset joint positions and velocities with uniform offsets around defaults."""
    eids = _resolve_env_indices(env_ids, env.num_envs, env.device)
    if eids is None or eids.numel() == 0:
        return
    asset = env.scene[asset_cfg.name]
    if asset.num_joints == 0:
        return
    dev, dt = asset.device, asset.dtype
    j_pos = asset.data.default_joint_pos[eids].clone()
    j_vel = asset.data.default_joint_vel[eids].clone()
    p_lo, p_hi = float(position_range[0]), float(position_range[1])
    v_lo, v_hi = float(velocity_range[0]), float(velocity_range[1])
    if p_lo != 0.0 or p_hi != 0.0:
        j_pos = j_pos + torch.empty_like(j_pos).uniform_(p_lo, p_hi)
    if v_lo != 0.0 or v_hi != 0.0:
        j_vel = j_vel + torch.empty_like(j_vel).uniform_(v_lo, v_hi)
    j_pos = j_pos.clamp(
        asset.data.soft_joint_pos_limits[eids, :, 0],
        asset.data.soft_joint_pos_limits[eids, :, 1],
    )
    asset.write_joint_state_to_sim(j_pos, j_vel, env_ids=eids)


# ---------------------------------------------------------------------------
# 5. ActionManager & ActionTerm Subclasses
# ---------------------------------------------------------------------------
@configclass
class ActionTermCfg:
    """Base configuration for an action term."""

    asset_name: str = 'robot'
    scale: float | tuple[float, ...] = 1.0
    offset: float | tuple[float, ...] = 0.0
    clip: tuple[float, float] | None = None
    latency_steps_range: tuple[int, int] = (0, 0)
    noise_std: float = 0.0

    def create(self, env: Any) -> 'ActionTerm':
        raise NotImplementedError


@configclass
class JointPositionActionCfg(ActionTermCfg):
    """Absolute or default-offset position control over matched joints/actuators."""

    joint_names: tuple[str, ...] | list[str] = ('.*',)
    use_default_offset: bool = True
    preserve_order: bool = False

    def create(self, env: Any) -> 'JointPositionAction':
        return JointPositionAction(self, env)


@configclass
class DeltaActuatorActionCfg(ActionTermCfg):
    """Incremental normalized actuator control (SerpWorm / soft continuum style)."""

    actuator_names: tuple[str, ...] | list[str] = ('.*',)
    scale: float | tuple[float, ...] = 0.5
    delta_scale: float | None = None
    preserve_order: bool = False

    def create(self, env: Any) -> 'DeltaActuatorAction':
        return DeltaActuatorAction(self, env)


@configclass
class TendonPullActionCfg(ActionTermCfg):
    """Target position / stroke control specifically over tendon actuators."""

    tendon_names: tuple[str, ...] | list[str] = ('.*',)
    use_default_offset: bool = False
    symmetric_input: bool = True
    preserve_order: bool = False

    def create(self, env: Any) -> 'TendonPullAction':
        return TendonPullAction(self, env)


class ActionTerm:
    """Shared base class handling scaling, noise injection, clipping, and latency buffering."""

    def __init__(self, cfg: ActionTermCfg, env: Any, joint_ids: list[int]) -> None:
        self.cfg = cfg
        self.env = env
        self.asset = env.scene[cfg.asset_name]
        self.device: torch.device = env.device
        self.dtype: torch.dtype = self.asset.dtype
        self.num_envs: int = env.num_envs
        self.joint_ids: list[int] = list(joint_ids)
        self.action_dim: int = len(self.joint_ids)

        self._raw_actions = torch.zeros((self.num_envs, self.action_dim), device=self.device, dtype=self.dtype)
        self._processed_actions = torch.zeros_like(self._raw_actions)

        if isinstance(cfg.scale, (int, float)):
            self._scale = torch.full((1, self.action_dim), float(cfg.scale), device=self.device, dtype=self.dtype)
        else:
            self._scale = torch.tensor(cfg.scale, device=self.device, dtype=self.dtype).reshape(1, self.action_dim)

        if isinstance(cfg.offset, (int, float)):
            self._offset = torch.full((1, self.action_dim), float(cfg.offset), device=self.device, dtype=self.dtype)
        else:
            self._offset = torch.tensor(cfg.offset, device=self.device, dtype=self.dtype).reshape(1, self.action_dim)

        lat_lo = max(0, int(cfg.latency_steps_range[0]))
        lat_hi = max(lat_lo, int(cfg.latency_steps_range[1]))
        self._max_latency = lat_hi
        self._delay_slots = lat_hi + 1
        self._delay_buf = torch.zeros(
            (self.num_envs, self._delay_slots, self.action_dim), device=self.device, dtype=self.dtype
        )
        self._delay_cursor = torch.zeros((self.num_envs,), device=self.device, dtype=torch.long)
        self._env_latency = torch.zeros((self.num_envs,), device=self.device, dtype=torch.long)
        self._env_arange = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self._resample_latency(None)

    def _resample_latency(self, env_ids: torch.Tensor | None) -> None:
        if self._max_latency <= 0:
            return
        lo = max(0, int(self.cfg.latency_steps_range[0]))
        hi = max(lo, int(self.cfg.latency_steps_range[1]))
        if env_ids is None:
            if lo == hi:
                self._env_latency.fill_(lo)
            else:
                self._env_latency.random_(lo, hi + 1)
        elif env_ids.numel() > 0:
            if lo == hi:
                self._env_latency[env_ids] = lo
            else:
                self._env_latency[env_ids] = torch.randint(
                    lo, hi + 1, (int(env_ids.numel()),), device=self.device, dtype=torch.long
                )

    def _apply_noise_clip_latency(self, cmd: torch.Tensor) -> torch.Tensor:
        out = cmd
        if float(self.cfg.noise_std) > 0.0:
            out = out + float(self.cfg.noise_std) * torch.randn_like(out)
        if self.cfg.clip is not None:
            out = out.clamp(float(self.cfg.clip[0]), float(self.cfg.clip[1]))
        if self._max_latency > 0 and not self.env.sim.is_differentiable:
            cur = self._delay_cursor
            self._delay_buf[self._env_arange, cur] = out
            read_idx = (cur - self._env_latency) % self._delay_slots
            out = self._delay_buf[self._env_arange, read_idx]
            self._delay_cursor.copy_((cur + 1) % self._delay_slots)
        return out

    def process_actions(self, actions: torch.Tensor) -> None:
        raise NotImplementedError

    def apply_actions(self) -> None:
        if self.action_dim > 0:
            self.asset.set_joint_position_target(self._processed_actions, joint_ids=self.joint_ids)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        eids = _resolve_env_indices(env_ids, self.num_envs, self.device)
        if eids is None:
            self._raw_actions = torch.zeros((self.num_envs, self.action_dim), device=self.device, dtype=self.dtype)
            self._delay_buf.zero_()
            self._delay_cursor.zero_()
            self._resample_latency(None)
        elif eids.numel() > 0:
            if self.env.sim.is_differentiable:
                mask = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
                mask[eids] = True
                self._raw_actions = torch.where(mask[:, None], torch.zeros_like(self._raw_actions), self._raw_actions)
            else:
                self._raw_actions[eids] = 0.0
            self._delay_buf[eids] = 0.0
            self._delay_cursor[eids] = 0
            self._resample_latency(eids)


class JointPositionAction(ActionTerm):
    """Maps policy actions to joint target positions ``offset + scale * action``."""

    def __init__(self, cfg: JointPositionActionCfg, env: Any) -> None:
        asset = env.scene[cfg.asset_name]
        jids, _ = asset.find_joints(cfg.joint_names, preserve_order=cfg.preserve_order)
        super().__init__(cfg, env, jids)
        if cfg.use_default_offset and self.action_dim > 0:
            self._default_offset = asset.data.default_joint_pos[:, self.joint_ids]
        else:
            self._default_offset = torch.zeros((self.num_envs, self.action_dim), device=self.device, dtype=self.dtype)

    def process_actions(self, actions: torch.Tensor) -> None:
        a = actions.to(device=self.device, dtype=self.dtype)
        self._raw_actions = a
        if self.action_dim == 0:
            return
        tgt = self._default_offset + self._offset + self._scale * a
        self._processed_actions = self._apply_noise_clip_latency(tgt)


class DeltaActuatorAction(ActionTerm):
    """Incremental normalized action ``u_{t} = clip(u_{t-1} + scale * a_t, -1, 1) -> [min_cmd, max_cmd]``."""

    def __init__(self, cfg: DeltaActuatorActionCfg, env: Any) -> None:
        asset = env.scene[cfg.asset_name]
        aids, _ = asset.find_actuators(cfg.actuator_names, preserve_order=cfg.preserve_order)
        super().__init__(cfg, env, aids)
        if cfg.delta_scale is not None:
            self._scale = torch.full((1, self.action_dim), float(cfg.delta_scale), device=self.device, dtype=self.dtype)
        lims = asset.data.soft_joint_pos_limits[:, self.joint_ids, :] if self.action_dim > 0 else torch.zeros(
            (self.num_envs, 0, 2), device=self.device, dtype=self.dtype
        )
        self._cmd_mid = 0.5 * (lims[..., 0] + lims[..., 1])
        self._cmd_half = (0.5 * (lims[..., 1] - lims[..., 0])).clamp_min(1e-6)
        self._u_prev = torch.zeros((self.num_envs, self.action_dim), device=self.device, dtype=self.dtype)

    def process_actions(self, actions: torch.Tensor) -> None:
        a = actions.to(device=self.device, dtype=self.dtype).clamp(-1.0, 1.0)
        self._raw_actions = a
        if self.action_dim == 0:
            return
        u_next = (self._u_prev + self._scale * a).clamp(-1.0, 1.0)
        self._u_prev = u_next if self.env.sim.is_differentiable else u_next.detach()
        tgt = self._cmd_mid + u_next * self._cmd_half
        self._processed_actions = self._apply_noise_clip_latency(tgt)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        super().reset(env_ids)
        eids = _resolve_env_indices(env_ids, self.num_envs, self.device)
        if eids is None:
            self._u_prev = torch.zeros_like(self._u_prev)
        elif eids.numel() > 0:
            if self.env.sim.is_differentiable:
                mask = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
                mask[eids] = True
                self._u_prev = torch.where(mask[:, None], torch.zeros_like(self._u_prev), self._u_prev)
            else:
                self._u_prev[eids] = 0.0


class TendonPullAction(ActionTerm):
    """Maps policy actions onto tendon actuators (with optional symmetric ``[-1, 1] -> [min, max]`` scaling)."""

    def __init__(self, cfg: TendonPullActionCfg, env: Any) -> None:
        asset = env.scene[cfg.asset_name]
        tendon_act_ids = [i for i, a in enumerate(asset.graph.actuators) if a.act_type == 'tendon']
        tendon_act_names = [asset.actuator_names[i] for i in tendon_act_ids]
        rel_ids, _ = _match_regex_names(tendon_act_names, cfg.tendon_names, preserve_order=cfg.preserve_order)
        aids = [tendon_act_ids[i] for i in rel_ids]
        super().__init__(cfg, env, aids)
        if self.action_dim > 0:
            lims = asset.data.soft_joint_pos_limits[:, self.joint_ids, :]
            self._cmd_mid = 0.5 * (lims[..., 0] + lims[..., 1])
            self._cmd_half = (0.5 * (lims[..., 1] - lims[..., 0])).clamp_min(1e-6)
            self._default_offset = (
                asset.data.default_joint_pos[:, self.joint_ids]
                if cfg.use_default_offset
                else torch.zeros_like(self._cmd_mid)
            )
        else:
            self._cmd_mid = torch.zeros((self.num_envs, 0), device=self.device, dtype=self.dtype)
            self._cmd_half = torch.ones_like(self._cmd_mid)
            self._default_offset = torch.zeros_like(self._cmd_mid)

    def process_actions(self, actions: torch.Tensor) -> None:
        a = actions.to(device=self.device, dtype=self.dtype)
        self._raw_actions = a
        if self.action_dim == 0:
            return
        if self.cfg.symmetric_input:
            tgt = self._cmd_mid + self._offset + (self._scale * a).clamp(-1.0, 1.0) * self._cmd_half
        else:
            tgt = self._default_offset + self._offset + self._scale * a
        self._processed_actions = self._apply_noise_clip_latency(tgt)


class ActionManager:
    """Concatenates multiple ``ActionTerm`` slices into a single RL action vector."""

    def __init__(self, cfg: Any, env: Any) -> None:
        self.cfg = cfg
        self.env = env
        self.num_envs: int = env.num_envs
        self.device: torch.device = env.device

        term_cfgs = _collect_cfg_terms(cfg, ActionTermCfg)
        self._terms: dict[str, ActionTerm] = {name: tcfg.create(env) for name, tcfg in term_cfgs}
        self.active_terms: list[str] = list(self._terms.keys())
        self.action_term_dim: list[int] = [t.action_dim for t in self._terms.values()]
        self.total_action_dim: int = sum(self.action_term_dim)

        self._action = torch.zeros((self.num_envs, self.total_action_dim), device=self.device, dtype=torch.float32)
        self._prev_action = torch.zeros_like(self._action)

    @property
    def action(self) -> torch.Tensor:
        return self._action

    @property
    def prev_action(self) -> torch.Tensor:
        return self._prev_action

    def get_term(self, name: str) -> ActionTerm:
        return self._terms[name]

    def process_action(self, action: torch.Tensor) -> None:
        act = torch.as_tensor(action, device=self.device)
        if act.ndim == 1:
            act = act[None].expand(self.num_envs, -1)
        if act.shape != (self.num_envs, self.total_action_dim):
            raise ValueError(f'Action shape {tuple(act.shape)} != {(self.num_envs, self.total_action_dim)}')

        self._prev_action = self._action if self.env.sim.is_differentiable else self._action.clone()
        self._action = act
        cursor = 0
        for term in self._terms.values():
            dim = term.action_dim
            term.process_actions(act[:, cursor : cursor + dim])
            cursor += dim

    def apply_action(self) -> None:
        for term in self._terms.values():
            term.apply_actions()

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        eids = _resolve_env_indices(env_ids, self.num_envs, self.device)
        if eids is None:
            self._action = torch.zeros((self.num_envs, self.total_action_dim), device=self.device, dtype=torch.float32)
            self._prev_action = torch.zeros_like(self._action)
        elif eids.numel() > 0:
            if self.env.sim.is_differentiable:
                mask = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
                mask[eids] = True
                self._action = torch.where(mask[:, None], torch.zeros_like(self._action), self._action)
                self._prev_action = torch.where(mask[:, None], torch.zeros_like(self._prev_action), self._prev_action)
            else:
                self._action[eids] = 0.0
                self._prev_action[eids] = 0.0
        for term in self._terms.values():
            term.reset(eids)


# ---------------------------------------------------------------------------
# 6. CommandManager
# ---------------------------------------------------------------------------
@configclass
class CommandTermCfg:
    """Base configuration for goal/velocity command generators."""

    resampling_time_range: tuple[float, float] = (5.0, 10.0)

    def create(self, env: Any) -> 'CommandTerm':
        raise NotImplementedError


@configclass
class UniformVelocityCommandCfg(CommandTermCfg):
    """Uniform 3D base velocity command ``(lin_vel_x, lin_vel_y, ang_vel_z)``."""

    @configclass
    class Ranges:
        lin_vel_x: tuple[float, float] = (0.15, 0.45)
        lin_vel_y: tuple[float, float] = (0.0, 0.0)
        ang_vel_z: tuple[float, float] = (-0.6, 0.6)

    asset_name: str = 'robot'
    ranges: Ranges | dict[str, tuple[float, float]] = Ranges()
    rel_standing_envs: float = 0.0

    def create(self, env: Any) -> 'UniformVelocityCommand':
        return UniformVelocityCommand(self, env)


class CommandTerm:
    """Base runtime command generator managing timer resampling."""

    def __init__(self, cfg: CommandTermCfg, env: Any) -> None:
        self.cfg = cfg
        self.env = env
        self.num_envs: int = env.num_envs
        self.device: torch.device = env.device
        self.time_left = torch.zeros((self.num_envs,), device=self.device, dtype=torch.float32)

    @property
    def command(self) -> torch.Tensor:
        raise NotImplementedError

    def _resample_timer(self, mask: torch.Tensor | None) -> None:
        lo, hi = float(self.cfg.resampling_time_range[0]), float(self.cfg.resampling_time_range[1])
        if mask is None:
            if lo == hi:
                self.time_left.fill_(lo)
            else:
                self.time_left.uniform_(lo, hi)
        else:
            sampled = torch.full_like(self.time_left, lo) if lo == hi else torch.empty_like(self.time_left).uniform_(lo, hi)
            self.time_left.copy_(torch.where(mask, sampled, self.time_left))

    def _resample_command(self, mask: torch.Tensor) -> None:
        raise NotImplementedError

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> None:
        eids = _resolve_env_indices(env_ids, self.num_envs, self.device)
        if eids is None:
            mask = torch.ones((self.num_envs,), device=self.device, dtype=torch.bool)
        elif eids.numel() == 0:
            return
        else:
            mask = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
            mask[eids] = True
        self._resample_command(mask)
        self._resample_timer(mask)

    def compute(self, dt: float) -> None:
        self.time_left.sub_(float(dt))
        due = self.time_left <= 0.0
        if bool(due.any().item()):
            self._resample_command(due)
            self._resample_timer(due)


class UniformVelocityCommand(CommandTerm):
    """Generates batched ``[B, 3]`` velocity commands ``[vx, vy, wz]``."""

    def __init__(self, cfg: UniformVelocityCommandCfg, env: Any) -> None:
        super().__init__(cfg, env)
        self.vel_command_b = torch.zeros((self.num_envs, 3), device=self.device, dtype=torch.float32)
        self.reset(None)

    @property
    def command(self) -> torch.Tensor:
        return self.vel_command_b

    def _get_range(self, key: str, default: tuple[float, float]) -> tuple[float, float]:
        rng = self.cfg.ranges
        if isinstance(rng, dict):
            return tuple(float(v) for v in rng.get(key, default))  # type: ignore[return-value]
        return tuple(float(v) for v in getattr(rng, key, default))  # type: ignore[return-value]

    def _resample_command(self, mask: torch.Tensor) -> None:
        B = self.num_envs
        sampled = torch.empty((B, 3), device=self.device, dtype=torch.float32)
        for col, (k, dflt) in enumerate(
            (('lin_vel_x', (0.15, 0.45)), ('lin_vel_y', (0.0, 0.0)), ('ang_vel_z', (-0.6, 0.6)))
        ):
            lo, hi = self._get_range(k, dflt)
            if lo == hi:
                sampled[:, col].fill_(lo)
            else:
                sampled[:, col].uniform_(lo, hi)

        p_stand = float(getattr(self.cfg, 'rel_standing_envs', 0.0))
        if p_stand > 0.0:
            stand = torch.rand((B,), device=self.device) < p_stand
            sampled = torch.where(stand[:, None], torch.zeros_like(sampled), sampled)
        self.vel_command_b.copy_(torch.where(mask[:, None], sampled, self.vel_command_b))


class CommandManager:
    """Manages all named command terms in an RL environment."""

    def __init__(self, cfg: Any, env: Any) -> None:
        self.cfg = cfg
        self.env = env
        self.num_envs: int = env.num_envs
        self.device: torch.device = env.device

        term_cfgs = _collect_cfg_terms(cfg, CommandTermCfg)
        self._terms: dict[str, CommandTerm] = {name: tcfg.create(env) for name, tcfg in term_cfgs}
        self.active_terms: list[str] = list(self._terms.keys())

    def get_command(self, name: str) -> torch.Tensor:
        return self._terms[name].command

    def compute(self, dt: float) -> None:
        for term in self._terms.values():
            term.compute(dt)

    def reset(self, env_ids: Sequence[int] | torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        for term in self._terms.values():
            term.reset(env_ids)
        return {}
