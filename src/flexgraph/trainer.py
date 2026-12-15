"""Reproducible Multi-Morphology Asymmetric PPO + HIM-DreamWaQ Trainer for FlexGraph.

Trains a single shared ``TokenizedHIMDreamWaQ`` policy across one or multiple heterogeneous
rigid-flexible robot archetypes (``serpworm_N3``, ``serpworm_N5``, ``bristle_worm``,
``tendon_endoscope``, ``flexspine_crawler``) with:
  - Round-robin OR simultaneous mixture multi-morphology training schedules
  - Running entity-token/global/privileged observation normalization (``TokenRunningNorm``)
  - GAE with exact ``time_outs`` (truncation) bootstrapping and physical termination masks
  - ``rsl_rl``-style adaptive KL learning-rate scheduling + clipped Huber/MSE value loss
  - Coupled HIM-DreamWaQ auxiliary losses (7D EstNet + beta-VAE KL + reconstruction + InfoNCE + SwAV)
  - Dual-mode symmetry: exact ``FiniteGroupEquivariantWrapper`` OR fast rollout-time group-equivariant
    consistency regularization (across Z2, Z2xZ2, and D4 groups)
  - Progressive actuator fault-masking curriculum
  - Atomic checkpoints (``latest.pt``, ``best.pt``), strict JSON ``progress.json``, and deterministic
    cross-morphology evaluation summaries.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
import inspect
import json
import math
from pathlib import Path
import time
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from flexgraph.env import (
    DomainRandSpec,
    FlexGraphEnv,
    GripperGraspTask,
    LocomotionTask,
    QuadrupedLocomotionTask,
    PathTrackingTask,
    TaskSpec,
    TipReachTask,
)
from flexgraph.graph import (
    RigidFlexGraph,
    build_bristle_worm_graph,
    build_flexspine_crawler_graph,
    build_quadruped_flex_spine_graph,
    build_rigid_flex_grid_graph,
    build_serpworm_graph,
    build_soft_octopus_arm_graph,
    build_tendon_endoscope_graph,
    build_tendon_soft_gripper_graph,
    build_tensegrity_6bar_graph,
)
from flexgraph.policy import (
    FiniteGroupEquivariantWrapper,
    FlexWMConfig,
    TokenizedFlexWMActorCritic,
    TokenizedHIMDreamWaQ,
    TokenizedPolicyConfig,
    apply_signed_perm,
    build_policy,
    default_glob_rot_mats_for_group,
    default_glob_signs_for_group,
)
from flexgraph.rust_backend import benchmark_backend_parity, load_flexgraph_ffi
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF, MAT_GRAVEL, SphereSDF, SplineTubeSDF

__all__ = [
    'BUILTIN_ARCHETYPES',
    'CORE_ARCHETYPES',
    'FlexGraphPPOTrainer',
    'FlexGraphTrainConfig',
    'RolloutBatch',
    'build_archetype',
    'compute_gae',
    'main',
    'parse_morphologies',
]

CORE_ARCHETYPES: tuple[str, ...] = (
    'serpworm_N3',
    'serpworm_N5',
    'bristle_worm',
    'tendon_endoscope',
    'flexspine_crawler',
)

BUILTIN_ARCHETYPES: tuple[str, ...] = CORE_ARCHETYPES + (
    'tensegrity_6bar',
    'soft_octopus_arm',
    'rigid_flex_grid',
    'tendon_soft_gripper',
    'quadruped_flex_spine',
)


def parse_morphologies(spec: str | list[str] | tuple[str, ...]) -> tuple[str, ...]:
    """Parse CLI morphology selector (comma-separated string, list, ``'core'``, or ``'all'``)."""
    if isinstance(spec, str):
        raw = [tok.strip() for tok in spec.split(',') if tok.strip()]
    else:
        raw = []
        for item in spec:
            raw.extend(tok.strip() for tok in str(item).split(',') if tok.strip())
    if not raw or any(r.lower() == 'all' for r in raw):
        return BUILTIN_ARCHETYPES
    if len(raw) == 1 and raw[0].lower() == 'core':
        return CORE_ARCHETYPES
    resolved: list[str] = []
    for name in raw:
        if name not in BUILTIN_ARCHETYPES:
            raise ValueError(f'Unknown morphology {name!r}; expected one of {BUILTIN_ARCHETYPES}, "core", or "all"')
        if name not in resolved:
            resolved.append(name)
    return tuple(resolved)


def _make_gripper_grasp_task(dynamic_object: bool = False) -> GripperGraspTask:
    if 'observe_object' in inspect.signature(GripperGraspTask).parameters:
        return GripperGraspTask(observe_object=bool(dynamic_object))  # type: ignore[call-arg]
    return GripperGraspTask()


def _task_for_archetype(
    morph_name: str,
    task_kind: str = 'default',
    *,
    dynamic_object: bool = False,
) -> TaskSpec:
    kind = str(task_kind).lower().strip()
    if kind == 'locomotion':
        return LocomotionTask()
    if kind in ('quadruped', 'quadruped_locomotion'):
        return QuadrupedLocomotionTask()
    if kind == 'tip_reach':
        return TipReachTask()
    if kind == 'path_tracking':
        return PathTrackingTask()
    if kind == 'gripper_grasp':
        return _make_gripper_grasp_task(dynamic_object)
    if morph_name == 'tendon_soft_gripper':
        return _make_gripper_grasp_task(dynamic_object)
    if morph_name == 'quadruped_flex_spine':
        return QuadrupedLocomotionTask()
    if morph_name == 'soft_octopus_arm':
        return TipReachTask(workspace_radius_m=0.05)
    return TaskSpec()


def build_archetype(
    name: str,
    *,
    elements_per_beam: int | None = None,
    dynamic_object: bool = False,
) -> tuple[RigidFlexGraph, ComposableSDFWorld]:
    """Instantiate a built-in FlexGraph archetype and its matched SDF world."""
    if name == 'serpworm_N3':
        ne = int(elements_per_beam) if elements_per_beam is not None else 8
        g = build_serpworm_graph(n_segments=3, elements_per_strip=ne)
        w = ComposableSDFWorld(primitives=[HeightFieldSDF(mat_id=0)])
        return g, w
    if name == 'serpworm_N5':
        ne = int(elements_per_beam) if elements_per_beam is not None else 8
        g = build_serpworm_graph(n_segments=5, elements_per_strip=ne)
        w = ComposableSDFWorld(primitives=[HeightFieldSDF(mat_id=0)])
        return g, w
    if name == 'bristle_worm':
        ne = int(elements_per_beam) if elements_per_beam is not None else 8
        g = build_bristle_worm_graph(n_segments=3, elements_per_strip=ne)
        w = ComposableSDFWorld(primitives=[HeightFieldSDF(mat_id=0)])
        return g, w
    if name == 'tendon_endoscope':
        ne = int(elements_per_beam) if elements_per_beam is not None else 6
        g = build_tendon_endoscope_graph(n_sections=3, elements_per_section=ne, free_cantilever_tip=False)
        tube = SplineTubeSDF(
            control_points=[(0.0, 0.0, 0.12), (0.09, 0.0, 0.12), (0.18, 0.025, 0.125)],
            radii_m=[0.030, 0.028, 0.026],
            samples_per_span=8,
            funnel_len_m=0.0,
            funnel_flare_m=0.0,
            mat_id=1,
        )
        w = ComposableSDFWorld(primitives=[tube])
        return g, w
    if name == 'flexspine_crawler':
        ne = int(elements_per_beam) if elements_per_beam is not None else 6
        g = build_flexspine_crawler_graph(n_segments=2, elements_per_spine=ne)
        w = ComposableSDFWorld(primitives=[HeightFieldSDF(mat_id=0)])
        return g, w
    if name == 'tensegrity_6bar':
        g = build_tensegrity_6bar_graph()
        w = ComposableSDFWorld(primitives=[HeightFieldSDF(mat_id=0)])
        return g, w
    if name == 'soft_octopus_arm':
        ne = int(elements_per_beam) if elements_per_beam is not None else 6
        g = build_soft_octopus_arm_graph(elements_per_section=ne)
        w = ComposableSDFWorld(primitives=[HeightFieldSDF(z_offset_m=-0.5, mat_id=1)])
        return g, w
    if name == 'rigid_flex_grid':
        ne = int(elements_per_beam) if elements_per_beam is not None else 4
        g = build_rigid_flex_grid_graph(elements_per_beam=ne)
        w = ComposableSDFWorld(primitives=[HeightFieldSDF(mat_id=0)])
        return g, w
    if name == 'tendon_soft_gripper':
        ne = int(elements_per_beam) if elements_per_beam is not None else 4
        g = build_tendon_soft_gripper_graph(elements_per_hinge=ne, dynamic_object=bool(dynamic_object))
        if dynamic_object:
            w = ComposableSDFWorld(primitives=[HeightFieldSDF(mat_id=0)])
        else:
            w = ComposableSDFWorld(
                primitives=[
                    HeightFieldSDF(mat_id=0),
                    SphereSDF(center=(0.0, 0.0, 0.045), radius_m=0.032, mat_id=1),
                ]
            )
        return g, w
    if name == 'quadruped_flex_spine':
        ne = int(elements_per_beam) if elements_per_beam is not None else 4
        g = build_quadruped_flex_spine_graph(elements_per_spine=ne)
        w = ComposableSDFWorld(primitives=[HeightFieldSDF(mat_id=MAT_GRAVEL)])
        return g, w
    raise ValueError(f'Unknown archetype {name!r}; expected one of {BUILTIN_ARCHETYPES}')


def compute_gae(
    reward: torch.Tensor,
    value: torch.Tensor,
    next_value: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Generalized Advantage Estimation (GAE) with exact time-out bootstrapping.

    - Bootstraps ``next_value`` on time-limit ``truncated`` steps (``~terminated``).
    - Zeroes bootstrap on physical ``terminated`` failures.
    - Cuts the eligibility trace across both ``terminated`` and ``truncated``.
    """
    adv = torch.zeros_like(reward)
    running = torch.zeros_like(reward[0])
    not_term = (~terminated).to(dtype=reward.dtype)
    not_done = (~(terminated | truncated)).to(dtype=reward.dtype)
    for t in reversed(range(reward.shape[0])):
        delta = reward[t] + gamma * not_term[t] * next_value[t] - value[t]
        running = delta + gamma * gae_lambda * not_done[t] * running
        adv[t] = running
    return adv, adv + value


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


@dataclass
class FlexGraphTrainConfig:
    morphologies: tuple[str, ...] = ('serpworm_N3', 'bristle_worm', 'flexspine_crawler')
    schedule: str = 'round_robin'  # 'round_robin' | 'mixture'
    envs_per_morph: int = 32
    horizon: int = 24
    rollouts: int = 100
    epochs: int = 4
    minibatches: int = 4
    lr: float = 3e-4
    min_lr: float = 5e-5
    max_lr: float = 1e-3
    weight_decay: float = 0.0
    target_kl: float = 0.012
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    value_clip: bool = True
    use_huber_value_loss: bool = True
    huber_delta: float = 1.0
    entropy_coef: float = 0.005
    aux_coef: float = 0.5
    max_grad_norm: float = 1.0
    # Dual-mode symmetry & fault curriculum
    use_equivariant_wrapper: bool = False
    symmetry_reg_coef: float = 0.15
    fault_prob_start: float = 0.0
    fault_prob_end: float = 0.0
    fault_max_actuators: int = 1
    fault_warmup_frac: float = 0.2
    # Physics & observation setup
    dt: float = 0.001
    substeps_per_policy: int = 10
    history_len: int = 16
    max_episode_steps: int = 200
    elements_per_beam: int | None = None
    delta_scale: float = 0.50
    implicit_contact: bool = True
    enable_self_contact: bool = False
    enable_body_collision: bool = False
    solver_mode: str = 'full'
    # Runtime & logging
    device: str = 'auto'    # 'auto' | 'cpu' | 'cuda'
    backend: str = 'auto'   # 'auto' | 'python' | 'rust' | 'gpu_nvrtc'
    physics_dtype: str = 'float64'  # 'float64' | 'float32'
    use_cuda_graph: bool = False
    amp_bf16: bool = False
    seed: int = 7
    eval_every: int = 10
    eval_steps: int = 50
    save_every: int = 10
    policy_arch: str = 'him_dreamwaq'  # 'him_dreamwaq' | 'flexwm'
    task_kind: str = 'default'         # 'default' | 'locomotion' | 'tip_reach' | 'path_tracking' | 'gripper_grasp'
    include_spatial_tokens: bool = False
    dynamic_object: bool = False
    wm_seq_coef: float = 0.25
    dr_profile: str = 'static'
    action_latency_max: int = 0
    action_noise_std: float = 0.0
    push_interval_steps: int = 0
    push_vel_xy_range: float = 0.0
    obs_noise_std: float = 0.0
    dr_spec: DomainRandSpec = field(default_factory=DomainRandSpec)
    policy: TokenizedPolicyConfig = field(default_factory=TokenizedPolicyConfig)


def _resolve_dr_spec(cfg: FlexGraphTrainConfig) -> DomainRandSpec:
    prof = str(cfg.dr_profile).lower().strip()
    is_full = prof == 'full_sim2real'
    has_override = (
        int(cfg.action_latency_max) > 0
        or float(cfg.action_noise_std) > 0.0
        or int(cfg.push_interval_steps) > 0
        or float(cfg.push_vel_xy_range) > 0.0
        or float(cfg.obs_noise_std) > 0.0
    )
    base = cfg.dr_spec
    if prof == 'basic' and not base.enabled:
        base = replace(base, enabled=True)
    if (not is_full) and (not has_override):
        return base

    lat_hi = int(cfg.action_latency_max) if int(cfg.action_latency_max) > 0 else (2 if is_full else base.action_latency_steps_range[1])
    act_noise = float(cfg.action_noise_std) if float(cfg.action_noise_std) > 0.0 else (0.02 if is_full else base.action_noise_std)
    push_int = int(cfg.push_interval_steps) if int(cfg.push_interval_steps) > 0 else (80 if is_full else base.push_interval_steps)
    push_vel = float(cfg.push_vel_xy_range) if float(cfg.push_vel_xy_range) > 0.0 else (0.20 if is_full else base.push_vel_xy_range)
    if float(cfg.obs_noise_std) > 0.0:
        gyro_n = float(cfg.obs_noise_std)
        grav_n = 0.4 * float(cfg.obs_noise_std)
        joint_n = 0.2 * float(cfg.obs_noise_std)
    elif is_full:
        gyro_n = 0.05 if base.gyro_noise_std == 0.0 else base.gyro_noise_std
        grav_n = 0.02 if base.grav_noise_std == 0.0 else base.grav_noise_std
        joint_n = 0.01 if base.joint_noise_std == 0.0 else base.joint_noise_std
    else:
        gyro_n, grav_n, joint_n = base.gyro_noise_std, base.grav_noise_std, base.joint_noise_std
    slack_r = (-0.001, 0.001) if (is_full and base.tendon_slack_delta_range == (0.0, 0.0)) else base.tendon_slack_delta_range
    return replace(
        base,
        enabled=True,
        action_latency_steps_range=(0, max(0, lat_hi)),
        action_noise_std=act_noise,
        push_interval_steps=push_int,
        push_vel_xy_range=push_vel,
        gyro_noise_std=gyro_n,
        grav_noise_std=grav_n,
        joint_noise_std=joint_n,
        tendon_slack_delta_range=slack_r,
    )


@dataclass
class RolloutBatch:
    morph_name: str
    tokens: torch.Tensor          # (T, N, H, N_act, d_tok)
    glob: torch.Tensor            # (T, N, H, d_glob)
    active_mask: torch.Tensor     # (T, N, N_act)
    priv: torch.Tensor            # (T, N, d_priv)
    est_target: torch.Tensor      # (T, N, 7)
    next_glob_sens: torch.Tensor  # (T, N, 6)
    latent: torch.Tensor          # (T, N, N_act)
    old_logp: torch.Tensor        # (T, N)
    old_val: torch.Tensor         # (T, N)
    old_loc: torch.Tensor         # (T, N, N_act)
    old_std: torch.Tensor         # (T, N, N_act)
    advantages: torch.Tensor      # (T, N)
    returns: torch.Tensor         # (T, N)
    mean_reward: float
    mean_v_arc: float
    term_frac: float
    trunc_frac: float
    fault_frac: float
    actions: torch.Tensor | None = None
    rewards: torch.Tensor | None = None
    risks: torch.Tensor | None = None
    fault_prob: float = 0.0


class FlexGraphPPOTrainer:
    """Multi-morphology Asymmetric PPO + HIM-DreamWaQ Trainer over ``FlexGraphEnv``."""

    def __init__(
        self,
        cfg: FlexGraphTrainConfig,
        out_dir: str | Path,
        *,
        resume: str | Path | None = None,
    ):
        self.cfg = cfg
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        req_dev = str(cfg.device).lower().strip()
        if req_dev == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(req_dev)
            if self.device.type == 'cuda' and not torch.cuda.is_available():
                raise RuntimeError('CUDA device requested but torch.cuda.is_available() is False')

        if self.device.type == 'cpu':
            torch.set_num_threads(1)

        torch.manual_seed(int(cfg.seed))
        if self.device.type == 'cuda':
            torch.cuda.manual_seed_all(int(cfg.seed))
        self._rng = torch.Generator(device='cpu')
        self._rng.manual_seed(int(cfg.seed) + 1009)

        self.morphologies = parse_morphologies(cfg.morphologies)
        self.envs: dict[str, FlexGraphEnv] = {}
        self.eq_wrappers: dict[str, FiniteGroupEquivariantWrapper | None] = {}
        self.obs_cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        # Synchronize policy token/global dimensions with task & spatial token settings
        d_tok_eff = 11 if (cfg.include_spatial_tokens and cfg.policy.d_tok == 8) else int(cfg.policy.d_tok)
        max_extra_glob = max(
            _task_for_archetype(m, cfg.task_kind, dynamic_object=cfg.dynamic_object).extra_glob_dim
            for m in self.morphologies
        )
        d_glob_eff = (9 + max_extra_glob) if (max_extra_glob > 0 and cfg.policy.d_glob == 9) else int(cfg.policy.d_glob)
        pol_cfg = replace(cfg.policy, d_tok=d_tok_eff, d_glob=d_glob_eff)
        resolved_dr = _resolve_dr_spec(cfg)
        self.cfg = replace(cfg, policy=pol_cfg, dr_spec=resolved_dr)
        cfg = self.cfg

        self.policy = build_policy(cfg.policy_arch, cfg=pol_cfg, symmetry=None).to(self.device)
        adamw_kwargs: dict[str, Any] = {
            'lr': float(cfg.lr),
            'weight_decay': float(cfg.weight_decay),
            'eps': 1e-5,
        }
        if self.device.type == 'cuda':
            try:
                self.optimizer = torch.optim.AdamW(self.policy.parameters(), fused=True, **adamw_kwargs)
            except (TypeError, RuntimeError):
                self.optimizer = torch.optim.AdamW(self.policy.parameters(), **adamw_kwargs)
        else:
            self.optimizer = torch.optim.AdamW(self.policy.parameters(), **adamw_kwargs)

        pd = str(cfg.physics_dtype).lower().strip()
        if pd in ('float32', 'fp32'):
            phys_dtype = torch.float32
        elif pd in ('float64', 'fp64'):
            phys_dtype = torch.float64
        else:
            raise ValueError(f'Unsupported physics_dtype {cfg.physics_dtype!r}; expected float64 or float32')
        self._phys_dtype = phys_dtype

        spatial_sl = (8, 11) if cfg.include_spatial_tokens else None
        self._rollout_step_hi: dict[str, int] = {}
        for mname in self.morphologies:
            g, w = build_archetype(
                mname, elements_per_beam=cfg.elements_per_beam, dynamic_object=cfg.dynamic_object
            )
            tspec = _task_for_archetype(mname, cfg.task_kind, dynamic_object=cfg.dynamic_object)
            env = FlexGraphEnv(
                g,
                world=w,
                batch=cfg.envs_per_morph,
                dt=cfg.dt,
                substeps_per_policy=cfg.substeps_per_policy,
                history_len=cfg.history_len,
                device=self.device,
                dtype=phys_dtype,
                implicit_contact=cfg.implicit_contact,
                enable_self_contact=cfg.enable_self_contact,
                enable_body_collision=cfg.enable_body_collision,
                solver_mode=cfg.solver_mode,
                backend=cfg.backend,
                use_cuda_graph=bool(cfg.use_cuda_graph),
                max_episode_steps=cfg.max_episode_steps,
                auto_reset=True,
                return_done=True,
                task_spec=tspec,
                dr_spec=cfg.dr_spec,
                include_spatial_tokens=cfg.include_spatial_tokens,
            )
            self.envs[mname] = env
            self._rollout_step_hi[mname] = 0
            if g.symmetry is not None:
                rm = default_glob_rot_mats_for_group(g.symmetry)
                gs = None if rm is not None else default_glob_signs_for_group(g.symmetry, pol_cfg.d_glob)
                self.eq_wrappers[mname] = FiniteGroupEquivariantWrapper(
                    self.policy,
                    g.symmetry,
                    glob_signs=gs,
                    glob_rot_mats=rm,
                    spatial_tok_slice=spatial_sl,
                ).to(self.device)
            else:
                self.eq_wrappers[mname] = None

            tok, glob, mask = env.reset()
            priv = env.get_privileged_obs()
            self.obs_cache[mname] = (tok, glob, mask, priv)

        self.amp_ctx = (
            (lambda: torch.amp.autocast('cuda', dtype=torch.bfloat16))
            if (cfg.amp_bf16 and self.device.type == 'cuda')
            else nullcontext
        )

        self.current_lr: float = float(cfg.lr)
        self.start_rollout: int = 0
        self.total_samples: int = 0
        self.best_score: float = -1e9
        self.best_eval_score: float = -1e9
        self.progress_history: list[dict[str, Any]] = []
        self._ckpt_total_rollouts: int = 0
        self._min_fault_prob: float = 0.0
        self.total_rollouts_planned: int = int(cfg.rollouts)

        if resume is not None:
            self.load_checkpoint(resume)
        self.total_rollouts_planned = max(self._ckpt_total_rollouts, self.start_rollout + int(cfg.rollouts))

    def _actor_module_for(self, morph_name: str) -> nn.Module:
        if self.cfg.use_equivariant_wrapper and self.eq_wrappers.get(morph_name) is not None:
            return self.eq_wrappers[morph_name]  # type: ignore[return-value]
        return self.policy

    def _fault_prob_for_rollout(self, rollout_idx: int) -> float:
        c = self.cfg
        if c.fault_prob_end <= 0.0 and c.fault_prob_start <= 0.0:
            return 0.0
        total_r = max(1, self.total_rollouts_planned or (self.start_rollout + c.rollouts))
        frac = float(rollout_idx) / float(total_r)
        if frac < c.fault_warmup_frac:
            raw_p = float(c.fault_prob_start)
        else:
            ramp = min(1.0, (frac - c.fault_warmup_frac) / max(1e-6, 1.0 - c.fault_warmup_frac))
            raw_p = float(c.fault_prob_start + ramp * (c.fault_prob_end - c.fault_prob_start))
        prob = max(self._min_fault_prob, raw_p)
        self._min_fault_prob = prob
        return prob

    def _sample_commands(self, env: FlexGraphEnv) -> torch.Tensor:
        return env.task_spec.sample_commands(env)

    def collect_rollout(self, morph_name: str, *, rollout_idx: int = 1) -> RolloutBatch:
        """Collect one vectorized rollout horizon for ``morph_name`` with GAE computation."""
        env = self.envs[morph_name]
        actor = self._actor_module_for(morph_name)
        eq_wrap = self.eq_wrappers.get(morph_name)
        c = self.cfg
        T, B, H, N_act = c.horizon, env.batch, env.H, env.N_act

        use_fast_gpu = (self.device.type == 'cuda') and (env.active_backend == 'gpu_nvrtc')

        # Optional actuator fault curriculum applied at start of rollout
        f_prob = self._fault_prob_for_rollout(rollout_idx)
        has_faults = f_prob > 0.0
        tok, glob, mask, priv = self.obs_cache[morph_name]
        if has_faults:
            mask = env.sample_actuator_faults(
                f_prob,
                max_faults=c.fault_max_actuators,
                generator=(None if use_fast_gpu else self._rng),
            )
        else:
            env.active_mask.fill_(True)
            mask = env.active_mask.clone()

        sens_dim = 6 if c.policy.d_glob >= 6 else max(1, c.policy.d_glob - 3)
        tok_buf = torch.empty((T, B, H, N_act, c.policy.d_tok), device=self.device, dtype=torch.float32)
        glob_buf = torch.empty((T, B, H, c.policy.d_glob), device=self.device, dtype=torch.float32)
        mask_buf = torch.empty((T, B, N_act), device=self.device, dtype=torch.bool)
        priv_buf = torch.empty((T, B, c.policy.d_priv), device=self.device, dtype=torch.float32)
        est_buf = torch.empty((T, B, c.policy.est_dim), device=self.device, dtype=torch.float32)
        nglob_buf = torch.empty((T, B, sens_dim), device=self.device, dtype=torch.float32)
        act_buf = torch.empty((T, B, N_act), device=self.device, dtype=torch.float32)
        lat_buf = torch.empty((T, B, N_act), device=self.device, dtype=torch.float32)
        logp_buf = torch.empty((T, B), device=self.device, dtype=torch.float32)
        val_buf = torch.empty((T, B), device=self.device, dtype=torch.float32)
        nval_buf = torch.empty((T, B), device=self.device, dtype=torch.float32)
        loc_buf = torch.empty((T, B, N_act), device=self.device, dtype=torch.float32)
        std_buf = torch.empty((T, B, N_act), device=self.device, dtype=torch.float32)
        rew_buf = torch.empty((T, B), device=self.device, dtype=torch.float32)
        risk_buf = torch.empty((T, B), device=self.device, dtype=torch.float32)
        term_buf = torch.empty((T, B), device=self.device, dtype=torch.bool)
        trunc_buf = torch.empty((T, B), device=self.device, dtype=torch.bool)
        varc_acc = torch.zeros((), device=self.device, dtype=torch.float32)
        trunc_records: list[
            tuple[int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]
        ] = []
        max_ep_steps = int(env.max_episode_steps)

        self.policy.train()
        with torch.no_grad():
            for t in range(T):
                act_mask_eff = mask if has_faults else None
                # Update running normalizer (orbit-symmetrized when symmetry is active)
                if (c.use_equivariant_wrapper or c.symmetry_reg_coef > 0.0) and eq_wrap is not None:
                    eq_wrap.update_obs_norm(tok, glob, active_mask=act_mask_eff, priv=priv)
                else:
                    self.policy.update_obs_norm(tok, glob, active_mask=act_mask_eff, priv=priv)

                with self.amp_ctx():
                    samp = actor.sample_actions(tok, glob, active_mask=act_mask_eff, priv=priv, deterministic=False)
                raw_loc = samp.raw_loc.float()

                step_out = env.step_batch(
                    samp.action, delta_scale=c.delta_scale, auto_reset=True, fast_gpu=use_fast_gpu
                )

                tok_buf[t] = tok
                glob_buf[t] = glob
                mask_buf[t] = mask
                priv_buf[t] = priv
                est_buf[t] = step_out.est_target
                nglob_buf[t] = step_out.next_glob_sens[..., :sens_dim]
                act_buf[t] = samp.action.float()
                lat_buf[t] = samp.latent.float()
                logp_buf[t] = samp.log_prob.float()
                val_buf[t] = samp.value.float()
                loc_buf[t] = raw_loc
                std_buf[t] = samp.forward_out.action_std.float()
                rew_buf[t] = step_out.reward.float()
                risk_buf[t] = step_out.info['risk_target'].float()
                term_buf[t] = step_out.terminated
                trunc_buf[t] = step_out.truncated
                varc_acc.add_(step_out.info['v_arc_m_s'].float().mean())

                step_hi = self._rollout_step_hi.get(morph_name, 0) + 1
                self._rollout_step_hi[morph_name] = step_hi
                if step_hi >= max_ep_steps and bool(step_out.truncated.any().item()):
                    tr_idx = torch.where(step_out.truncated)[0]
                    trunc_records.append(
                        (
                            t,
                            tr_idx,
                            step_out.terminal_tokens[tr_idx],
                            step_out.terminal_glob[tr_idx],
                            act_mask_eff[tr_idx] if act_mask_eff is not None else None,
                            step_out.terminal_priv[tr_idx],
                        )
                    )

                tok, glob, mask = step_out.obs
                if use_fast_gpu:
                    done_m = step_out.done
                    new_cmd = self._sample_commands(env)
                    env.cmd.copy_(torch.where(done_m[:, None], new_cmd, env.cmd))
                    cmd_f = new_cmd[:, None, :].to(dtype=glob.dtype)
                    env.glob_hist[:, :, 6:9].copy_(
                        torch.where(done_m[:, None, None], cmd_f, env.glob_hist[:, :, 6:9])
                    )
                    glob[:, :, 6:9].copy_(
                        torch.where(done_m[:, None, None], cmd_f, glob[:, :, 6:9])
                    )
                    if has_faults:
                        mask = env.sample_actuator_faults(
                            f_prob, max_faults=c.fault_max_actuators, env_mask=done_m, generator=None
                        )
                        priv = env.get_privileged_obs()
                    else:
                        priv = step_out.priv
                else:
                    has_done = bool(step_out.done.any().item())
                    if has_done:
                        # Refresh commands and optional faults on newly reset episodes (updating glob_hist too!)
                        new_cmd = self._sample_commands(env)
                        env.cmd[step_out.done] = new_cmd[step_out.done]
                        cmd_f = new_cmd[step_out.done, None, :].to(dtype=glob.dtype)
                        env.glob_hist[step_out.done, :, 6:9] = cmd_f
                        glob[step_out.done, :, 6:9] = cmd_f
                        if has_faults:
                            mask = env.sample_actuator_faults(
                                f_prob, max_faults=c.fault_max_actuators, env_mask=step_out.done, generator=self._rng
                            )
                        priv = env.get_privileged_obs()
                    else:
                        priv = step_out.priv

            if T > 1:
                nval_buf[:-1] = val_buf[1:]
            end_mask_eff = mask if has_faults else None
            with self.amp_ctx():
                nval_buf[-1] = actor.evaluate_value(
                    tok, glob, active_mask=end_mask_eff, priv=priv
                ).float()
            if trunc_records:
                tr_t = torch.cat([torch.full_like(r[1], r[0]) for r in trunc_records])
                tr_b = torch.cat([r[1] for r in trunc_records])
                tr_tok = torch.cat([r[2] for r in trunc_records], dim=0)
                tr_glob = torch.cat([r[3] for r in trunc_records], dim=0)
                tr_priv = torch.cat([r[5] for r in trunc_records], dim=0)
                tr_mask = (
                    torch.cat([r[4] for r in trunc_records if r[4] is not None], dim=0)
                    if has_faults
                    else None
                )
                n_tr = int(tr_tok.shape[0])
                tr_chunks: list[torch.Tensor] = []
                with self.amp_ctx():
                    for c0 in range(0, n_tr, 2048):
                        c1 = min(n_tr, c0 + 2048)
                        m_sub = tr_mask[c0:c1] if tr_mask is not None else None
                        tr_chunks.append(
                            actor.evaluate_value(
                                tr_tok[c0:c1], tr_glob[c0:c1], active_mask=m_sub, priv=tr_priv[c0:c1]
                            ).float()
                        )
                nval_buf[tr_t, tr_b] = torch.cat(tr_chunks, dim=0)

            adv, ret = compute_gae(rew_buf, val_buf, nval_buf, term_buf, trunc_buf, c.gamma, c.gae_lambda)
            adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)

        self.obs_cache[morph_name] = (tok, glob, mask, priv)
        self.total_samples += T * B

        return RolloutBatch(
            morph_name=morph_name,
            tokens=tok_buf,
            glob=glob_buf,
            active_mask=mask_buf,
            priv=priv_buf,
            est_target=est_buf,
            next_glob_sens=nglob_buf,
            latent=lat_buf,
            old_logp=logp_buf,
            old_val=val_buf,
            old_loc=loc_buf,
            old_std=std_buf,
            advantages=adv,
            returns=ret,
            mean_reward=float(rew_buf.mean().item()),
            mean_v_arc=float(varc_acc.item()) / max(T, 1),
            term_frac=float(term_buf.float().mean().item()),
            trunc_frac=float(trunc_buf.float().mean().item()),
            fault_frac=float((~mask_buf).float().mean().item()),
            actions=act_buf,
            rewards=rew_buf,
            risks=risk_buf,
            fault_prob=float(f_prob),
        )

    def _compute_symmetry_reg(
        self,
        morph_name: str,
        tok: torch.Tensor,
        glob: torch.Tensor,
        mask: torch.Tensor | None,
        priv: torch.Tensor | None,
        raw_loc: torch.Tensor,
        value: torch.Tensor,
        est_pred: torch.Tensor,
    ) -> torch.Tensor:
        """Fast rollout-time symmetry consistency loss over a random non-identity g in G."""
        eq = self.eq_wrappers.get(morph_name)
        if eq is None or eq.order <= 1:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        g_idx = 1 if eq.order == 2 else int(torch.randint(1, eq.order, (), generator=self._rng).item())
        tg, gg, mg = eq.transform_inputs(tok, glob, g_idx, mask)
        priv_g = eq.transform_priv(priv, g_idx) if priv is not None else None
        raw_loc_g, _, val_g, fwd_g = self.policy.raw_actor_critic(tg, gg, active_mask=mg, priv=priv_g)

        loc_tgt = apply_signed_perm(
            raw_loc.detach(), eq.act_perms[g_idx], eq.act_signs[g_idx].to(dtype=raw_loc.dtype), dim=-1
        )
        loss_act = (raw_loc_g.float() - loc_tgt.float()).square().mean()
        loss_val = (val_g.float() - value.detach().float()).square().mean()
        loss_est = torch.zeros((), device=self.device, dtype=torch.float32)
        if eq.est_perms is not None and eq.est_signs is not None:
            est_tgt = apply_signed_perm(
                est_pred.detach(), eq.est_perms[g_idx], eq.est_signs[g_idx].to(dtype=est_pred.dtype), dim=-1
            )
            loss_est = (fwd_g.est_pred.float() - est_tgt.float()).square().mean()
        return loss_act + 0.25 * loss_val + 0.25 * loss_est

    def ppo_update(self, batches: list[RolloutBatch], *, rollout_idx: int = 1) -> dict[str, float]:
        """Run PPO + HIM-DreamWaQ + optional symmetry regularization updates over one or more morphologies."""
        c = self.cfg
        self.policy.train()

        # Flatten per-morphology rollout buffers cleanly
        flat_items: list[dict[str, Any]] = []
        for rb in batches:
            T, B = rb.old_logp.shape
            n_tot = T * B
            flat_items.append(
                {
                    'morph': rb.morph_name,
                    'n': n_tot,
                    'has_faults': rb.fault_frac > 0.0,
                    'tok': rb.tokens.reshape(n_tot, *rb.tokens.shape[2:]),
                    'glob': rb.glob.reshape(n_tot, *rb.glob.shape[2:]),
                    'mask': rb.active_mask.reshape(n_tot, *rb.active_mask.shape[2:]),
                    'priv': rb.priv.reshape(n_tot, *rb.priv.shape[2:]),
                    'est': rb.est_target.reshape(n_tot, *rb.est_target.shape[2:]),
                    'nglob': rb.next_glob_sens.reshape(n_tot, *rb.next_glob_sens.shape[2:]),
                    'lat': rb.latent.reshape(n_tot, *rb.latent.shape[2:]),
                    'logp': rb.old_logp.reshape(n_tot),
                    'val': rb.old_val.reshape(n_tot),
                    'loc': rb.old_loc.reshape(n_tot, *rb.old_loc.shape[2:]),
                    'std': rb.old_std.reshape(n_tot, *rb.old_std.shape[2:]),
                    'adv': rb.advantages.reshape(n_tot),
                    'ret': rb.returns.reshape(n_tot),
                    'rew': rb.rewards.reshape(n_tot) if rb.rewards is not None else None,
                    'risk': rb.risks.reshape(n_tot) if rb.risks is not None else None,
                }
            )

        log_std_lo = math.log(max(c.policy.min_std, 1e-3))
        log_std_hi = math.log(max(c.policy.max_std, c.policy.min_std + 1e-3))
        n_mb = max(1, int(c.minibatches))
        n_morphs = max(1, len(flat_items))

        metric_keys = (
            'policy_loss',
            'value_loss',
            'aux_loss',
            'est_loss',
            'kl_vae',
            'infonce_loss',
            'sym_loss',
            'entropy',
            'approx_kl',
            'clip_frac',
            'grad_norm',
        )
        sums_t = {k: torch.zeros((), device=self.device, dtype=torch.float32) for k in metric_keys}
        steps = 0
        stop_early = False

        for ep in range(int(c.epochs)):
            perms = [torch.randperm(item['n'], device=self.device) for item in flat_items]
            ep_kl_sum = 0.0
            ep_kl_n = 0

            for mb_idx in range(n_mb):
                self.optimizer.zero_grad(set_to_none=True)
                mb_kl_acc = torch.zeros((), device=self.device, dtype=torch.float32)
                mb_valid = 0

                for item, perm in zip(flat_items, perms):
                    n_tot = item['n']
                    mb_size = max(1, math.ceil(n_tot / n_mb))
                    start = mb_idx * mb_size
                    if start >= n_tot:
                        continue
                    idx = perm[start : min(n_tot, start + mb_size)]
                    idx_len = int(idx.numel())
                    if idx_len == 0:
                        continue

                    mname = item['morph']
                    actor = self._actor_module_for(mname)
                    has_item_faults = bool(item['has_faults'])
                    max_microbatch = 2048
                    item_valid_w = 0.0

                    for c0 in range(0, idx_len, max_microbatch):
                        c_idx = idx[c0 : min(idx_len, c0 + max_microbatch)]
                        chunk_w = float(c_idx.numel()) / float(idx_len)

                        tok = item['tok'][c_idx]
                        glob = item['glob'][c_idx]
                        mask = item['mask'][c_idx]
                        act_mask_eff = mask if has_item_faults else None
                        priv = item['priv'][c_idx]
                        est_tgt = item['est'][c_idx]
                        nglob = item['nglob'][c_idx]
                        lat = item['lat'][c_idx]
                        old_lp = item['logp'][c_idx]
                        old_v = item['val'][c_idx]
                        old_loc = item['loc'][c_idx]
                        old_std = item['std'][c_idx]
                        adv = item['adv'][c_idx]
                        ret = item['ret'][c_idx]

                        rew_t = item['rew'][c_idx] if item['rew'] is not None else None
                        risk_t = item['risk'][c_idx] if item['risk'] is not None else None

                        with self.amp_ctx():
                            ev, aux = actor.evaluate_actions_and_aux(
                                tok,
                                glob,
                                lat,
                                nglob,
                                est_tgt,
                                active_mask=act_mask_eff,
                                priv=priv,
                                risk_target=risk_t,
                                reward_target=rew_t,
                            )

                        new_lp = ev.log_prob.float()
                        ent = ev.entropy.float()
                        new_v = ev.value.float()
                        new_loc = ev.raw_loc.float()
                        new_std = ev.std.float()

                        # Exact PPO ratio & per-active-actuator closed-form Gaussian KL
                        log_ratio = (new_lp - old_lp).clamp(-8.0, 8.0)
                        ratio = log_ratio.exp()
                        kl_per_dim = (
                            torch.log((new_std / old_std.clamp_min(1e-5)).clamp_min(1e-6))
                            + (old_std.square() + (old_loc - new_loc).square())
                            / (2.0 * new_std.square().clamp_min(1e-8))
                            - 0.5
                        )
                        if has_item_faults:
                            w_act = mask.to(dtype=torch.float32)
                            n_act_eff = w_act.sum(dim=-1).clamp_min(1.0)
                            kl = ((kl_per_dim * w_act).sum(dim=-1) / n_act_eff).mean()
                        else:
                            kl = kl_per_dim.mean()
                        clip_frac = ((ratio - 1.0).abs() > c.clip_eps).float().mean()

                        surr1 = ratio * adv
                        surr2 = ratio.clamp(1.0 - c.clip_eps, 1.0 + c.clip_eps) * adv
                        pol_loss = -torch.minimum(surr1, surr2).mean()

                        # Clipped Huber (SmoothL1) or MSE value loss
                        if c.use_huber_value_loss:
                            v_err_raw = F.huber_loss(new_v, ret, reduction='none', delta=c.huber_delta)
                            if c.value_clip:
                                v_cl = old_v + (new_v - old_v).clamp(-c.clip_eps, c.clip_eps)
                                v_err_cl = F.huber_loss(v_cl, ret, reduction='none', delta=c.huber_delta)
                                v_loss = torch.maximum(v_err_raw, v_err_cl).mean()
                            else:
                                v_loss = v_err_raw.mean()
                        else:
                            if c.value_clip:
                                v_cl = old_v + (new_v - old_v).clamp(-c.clip_eps, c.clip_eps)
                                v_loss = 0.5 * torch.maximum((new_v - ret).square(), (v_cl - ret).square()).mean()
                            else:
                                v_loss = 0.5 * (new_v - ret).square().mean()

                        ent_mean = ent.mean()
                        aux_total = aux['total_aux'].float()
                        sym_loss = torch.zeros((), device=self.device, dtype=torch.float32)
                        if (not c.use_equivariant_wrapper) and c.symmetry_reg_coef > 0.0:
                            with self.amp_ctx():
                                sym_loss = self._compute_symmetry_reg(
                                    mname, tok, glob, act_mask_eff, priv, new_loc, new_v, ev.forward_out.est_pred
                                )

                        loss = (
                            pol_loss
                            + c.value_coef * v_loss
                            + c.aux_coef * aux_total
                            + c.symmetry_reg_coef * sym_loss
                            - c.entropy_coef * ent_mean
                        ) / float(n_morphs)

                        (loss * chunk_w).backward()

                        with torch.no_grad():
                            sums_t['policy_loss'].add_(pol_loss.detach() * chunk_w)
                            sums_t['value_loss'].add_(v_loss.detach() * chunk_w)
                            sums_t['aux_loss'].add_(aux_total.detach() * chunk_w)
                            sums_t['est_loss'].add_(aux['l_est'].detach().float() * chunk_w)
                            sums_t['kl_vae'].add_(aux['l_kl'].detach().float() * chunk_w)
                            contrast_term = aux.get('l_infonce', aux.get('l_vicreg', sym_loss * 0.0))
                            sums_t['infonce_loss'].add_(contrast_term.detach().float() * chunk_w)
                            sums_t['sym_loss'].add_(sym_loss.detach() * chunk_w)
                            sums_t['entropy'].add_(ent_mean.detach() * chunk_w)
                            sums_t['approx_kl'].add_(kl.detach() * chunk_w)
                            sums_t['clip_frac'].add_(clip_frac.detach() * chunk_w)
                            mb_kl_acc.add_(kl.detach() * chunk_w)
                        item_valid_w += chunk_w

                    if item_valid_w > 0.0:
                        mb_valid += 1

                if mb_valid == 0:
                    continue

                gnorm = nn.utils.clip_grad_norm_(self.policy.parameters(), c.max_grad_norm)
                if torch.isfinite(gnorm):
                    self.optimizer.step()
                    self.policy.log_std.data.clamp_(log_std_lo, log_std_hi)
                    if hasattr(self.policy, 'update_ema'):
                        self.policy.update_ema()
                    sums_t['grad_norm'].add_(gnorm.detach().float())
                else:
                    self.optimizer.zero_grad(set_to_none=True)
                    continue

                steps += mb_valid
                mb_kl = float(mb_kl_acc.item()) / mb_valid
                ep_kl_sum += mb_kl
                ep_kl_n += 1
                if c.target_kl > 0.0 and ep > 0 and (ep_kl_sum / max(1, ep_kl_n)) > 3.0 * c.target_kl:
                    stop_early = True
                    break
            if stop_early:
                break

        # World-model RSSM sequence update (when FlexWM is active), microbatched to cap peak VRAM
        if isinstance(self.policy, TokenizedFlexWMActorCritic) and c.wm_seq_coef > 0.0:
            max_seq_batch = 512
            for rb in batches:
                if rb.actions is None or rb.rewards is None or rb.risks is None or rb.tokens.shape[0] < 2:
                    continue
                T_w = min(8, rb.tokens.shape[0])
                B_rb = int(rb.tokens.shape[1])
                rb_mask = rb.active_mask[0] if rb.fault_frac > 0.0 else None
                self.optimizer.zero_grad(set_to_none=True)
                has_wm_grad = False
                for b0 in range(0, B_rb, max_seq_batch):
                    b1 = min(B_rb, b0 + max_seq_batch)
                    w_b = float(b1 - b0) / float(max(1, B_rb))
                    m_sub = rb_mask[b0:b1] if rb_mask is not None else None
                    with self.amp_ctx():
                        wm_out = self.policy.compute_sequence_loss(
                            rb.tokens[:T_w, b0:b1].transpose(0, 1),
                            rb.glob[:T_w, b0:b1].transpose(0, 1),
                            rb.actions[:T_w, b0:b1].transpose(0, 1),
                            rb.rewards[:T_w, b0:b1].transpose(0, 1),
                            rb.risks[:T_w, b0:b1].transpose(0, 1),
                            est_seq=rb.est_target[:T_w, b0:b1].transpose(0, 1),
                            active_mask=m_sub,
                        )
                        wm_loss = c.wm_seq_coef * wm_out['total_wm'] * w_b
                    wm_loss.backward()
                    has_wm_grad = True
                if has_wm_grad:
                    gn = nn.utils.clip_grad_norm_(self.policy.parameters(), c.max_grad_norm)
                    if torch.isfinite(gn):
                        self.optimizer.step()
                        self.policy.update_ema()
                    else:
                        self.optimizer.zero_grad(set_to_none=True)

        scalar_vals = torch.stack([sums_t[k] for k in metric_keys]).tolist()
        sums = dict(zip(metric_keys, scalar_vals))
        denom = float(max(1, steps))
        metrics = {k: v / denom for k, v in sums.items()}
        metrics['grad_norm'] = sums['grad_norm'] / float(max(1, steps // n_morphs)) if steps >= n_morphs else sums['grad_norm']

        # rsl_rl-style adaptive KL LR scheduling
        if c.target_kl > 0.0 and steps > 0:
            mean_kl = metrics['approx_kl']
            if mean_kl > 2.0 * c.target_kl:
                self.current_lr = max(c.min_lr, self.current_lr / 1.5)
            elif mean_kl < 0.5 * c.target_kl:
                self.current_lr = min(c.max_lr, self.current_lr * 1.2)
            for pg in self.optimizer.param_groups:
                pg['lr'] = self.current_lr

        metrics['lr'] = self.current_lr
        metrics['action_std'] = float(torch.exp(self.policy.log_std).clamp(c.policy.min_std, c.policy.max_std).item())
        return metrics

    @torch.no_grad()
    def evaluate(self, eval_steps: int | None = None) -> dict[str, Any]:
        """Deterministic evaluation across all configured robot morphologies."""
        n_steps = int(eval_steps if eval_steps is not None else self.cfg.eval_steps)
        was_training = self.policy.training
        self.policy.eval()
        per_morph: dict[str, dict[str, float]] = {}

        for mname in self.morphologies:
            g, w = build_archetype(
                mname, elements_per_beam=self.cfg.elements_per_beam, dynamic_object=bool(self.cfg.dynamic_object)
            )
            tspec = _task_for_archetype(mname, self.cfg.task_kind, dynamic_object=bool(self.cfg.dynamic_object))
            eval_env = FlexGraphEnv(
                g,
                world=w,
                batch=1,
                dt=self.cfg.dt,
                substeps_per_policy=self.cfg.substeps_per_policy,
                history_len=self.cfg.history_len,
                device=self.device,
                dtype=self._phys_dtype,
                implicit_contact=self.cfg.implicit_contact,
                enable_self_contact=self.cfg.enable_self_contact,
                enable_body_collision=self.cfg.enable_body_collision,
                solver_mode=self.cfg.solver_mode,
                backend=self.cfg.backend,
                use_cuda_graph=bool(self.cfg.use_cuda_graph),
                max_episode_steps=max(n_steps + 10, self.cfg.max_episode_steps),
                auto_reset=False,
                return_done=True,
                task_spec=tspec,
                include_spatial_tokens=self.cfg.include_spatial_tokens,
            )
            actor = self._actor_module_for(mname)
            tok, glob, mask = eval_env.reset()
            priv = eval_env.get_privileged_obs()
            rew_sum = 0.0
            varc_sum = 0.0
            est_err_sum = 0.0
            executed = 0
            failed_steps = 0
            arc_start = float(eval_env._prev_arc_s[0].item())
            arc_end = arc_start

            for _ in range(n_steps):
                with self.amp_ctx():
                    samp = actor.sample_actions(tok, glob, active_mask=mask, priv=priv, deterministic=True)
                step_out = eval_env.step_batch(samp.action, delta_scale=self.cfg.delta_scale, auto_reset=False)
                executed += 1
                rew_sum += float(step_out.reward.mean().item())
                varc_sum += float(step_out.info['v_arc_m_s'].mean().item())
                est_err_sum += float((samp.forward_out.est_pred.float() - step_out.est_target.float()).abs().mean().item())
                arc_end = float(step_out.info['arc_s_m'][0].item())
                if step_out.info['failed'] or bool(step_out.terminated.any().item()):
                    failed_steps += 1
                    break
                tok, glob, mask = step_out.obs
                priv = step_out.priv

            denom_exec = max(1, executed)
            per_morph[mname] = {
                'mean_reward': round(rew_sum / denom_exec, 5),
                'mean_v_arc_m_s': round(varc_sum / denom_exec, 5),
                'total_arc_m': round(arc_end - arc_start, 5),
                'est_mae': round(est_err_sum / denom_exec, 5),
                'failed_frac': round(float(failed_steps > 0), 4),
            }
            if hasattr(eval_env.solver, 'close'):
                eval_env.solver.close()

        if was_training:
            self.policy.train()

        agg_rew = sum(v['mean_reward'] for v in per_morph.values()) / max(1, len(per_morph))
        agg_varc = sum(v['mean_v_arc_m_s'] for v in per_morph.values()) / max(1, len(per_morph))
        return {
            'aggregate_mean_reward': round(agg_rew, 5),
            'aggregate_mean_v_arc_m_s': round(agg_varc, 5),
            'per_morphology': per_morph,
        }

    def save_checkpoint(self, path: str | Path, rollout: int, metrics: dict[str, Any]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            'schema': 'flexgraph_ppo_v1',
            'model': self.policy.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'policy_cfg': asdict(self.cfg.policy),
            'train_cfg': asdict(self.cfg),
            'morphologies': list(self.morphologies),
            'rollout': int(rollout),
            'total_samples': int(self.total_samples),
            'current_lr': float(self.current_lr),
            'best_score': float(self.best_score),
            'best_eval_score': float(self.best_eval_score),
            'progress_history': list(self.progress_history),
            'total_rollouts_planned': int(self.total_rollouts_planned),
            'min_fault_prob': float(self._min_fault_prob),
            'rng_state': torch.get_rng_state(),
            'cpu_rng_state': self._rng.get_state(),
            'metrics': metrics,
        }
        if self.device.type == 'cuda':
            payload['cuda_rng_state'] = torch.cuda.get_rng_state(self.device)
        tmp = target.with_suffix(target.suffix + '.tmp')
        torch.save(payload, tmp)
        tmp.replace(target)
        return target

    def load_checkpoint(self, path: str | Path) -> dict[str, Any]:
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.policy.load_state_dict(ckpt['model'])
        if 'optimizer' in ckpt:
            self.optimizer.load_state_dict(ckpt['optimizer'])
        self.start_rollout = int(ckpt.get('rollout', 0))
        self.total_samples = int(ckpt.get('total_samples', 0))
        self.current_lr = float(ckpt.get('current_lr', self.cfg.lr))
        self.best_score = float(ckpt.get('best_score', -1e9))
        self.best_eval_score = float(ckpt.get('best_eval_score', self.best_score))
        self.progress_history = list(ckpt.get('progress_history', []))
        self._ckpt_total_rollouts = int(ckpt.get('total_rollouts_planned', self.start_rollout))
        self._min_fault_prob = float(ckpt.get('min_fault_prob', 0.0))
        if 'rng_state' in ckpt:
            rng_t = ckpt['rng_state']
            torch.set_rng_state(rng_t.cpu() if isinstance(rng_t, torch.Tensor) else torch.as_tensor(rng_t, dtype=torch.uint8))
        if 'cpu_rng_state' in ckpt:
            crng = ckpt['cpu_rng_state']
            self._rng.set_state(crng.cpu() if isinstance(crng, torch.Tensor) else torch.as_tensor(crng, dtype=torch.uint8))
        if self.device.type == 'cuda' and 'cuda_rng_state' in ckpt:
            grng = ckpt['cuda_rng_state']
            torch.cuda.set_rng_state(
                grng.cpu() if isinstance(grng, torch.Tensor) else torch.as_tensor(grng, dtype=torch.uint8),
                self.device,
            )
        for pg in self.optimizer.param_groups:
            pg['lr'] = self.current_lr
        return ckpt

    def train(self) -> dict[str, Any]:
        """Run the full multi-morphology PPO training loop and return final summary."""
        c = self.cfg
        self.total_rollouts_planned = max(
            self._ckpt_total_rollouts,
            self.total_rollouts_planned,
            self.start_rollout + int(c.rollouts),
        )
        backends = {m: env.active_backend for m, env in self.envs.items()}
        _write_json_atomic(
            self.out_dir / 'config.json',
            {
                'schema': 'flexgraph_ppo_v1',
                'morphologies': list(self.morphologies),
                'device': str(self.device),
                'gpu': torch.cuda.get_device_name() if self.device.type == 'cuda' else 'cpu',
                'active_backends': backends,
                'ffi': load_flexgraph_ffi().summary_dict(),
                'train_cfg': asdict(c),
            },
        )

        t_start = time.monotonic()
        last_eval: dict[str, Any] | None = None

        for step_i in range(1, int(c.rollouts) + 1):
            rollout_idx = self.start_rollout + step_i
            t0 = time.monotonic()

            if c.schedule == 'mixture':
                selected = list(self.morphologies)
            else:
                selected = [self.morphologies[(rollout_idx - 1) % len(self.morphologies)]]

            batches = [self.collect_rollout(m, rollout_idx=rollout_idx) for m in selected]
            t_sim = time.monotonic() - t0

            t_opt0 = time.monotonic()
            opt_metrics = self.ppo_update(batches, rollout_idx=rollout_idx)
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            t_opt = time.monotonic() - t_opt0

            mean_rew = sum(b.mean_reward for b in batches) / max(1, len(batches))
            mean_varc = sum(b.mean_v_arc for b in batches) / max(1, len(batches))
            mean_fprob = sum(b.fault_prob for b in batches) / max(1, len(batches))
            step_samples = sum(b.old_logp.numel() for b in batches)
            sps = step_samples / max(t_sim + t_opt, 1e-6)

            rec: dict[str, Any] = {
                'rollout': rollout_idx,
                'samples': self.total_samples,
                'morphologies': selected,
                'mean_reward': round(mean_rew, 5),
                'mean_v_arc_m_s': round(mean_varc, 5),
                'term_frac': round(sum(b.term_frac for b in batches) / len(batches), 4),
                'fault_frac': round(sum(b.fault_frac for b in batches) / len(batches), 4),
                'fault_prob': round(mean_fprob, 4),
                'policy_loss': round(opt_metrics['policy_loss'], 5),
                'value_loss': round(opt_metrics['value_loss'], 5),
                'aux_loss': round(opt_metrics['aux_loss'], 5),
                'est_loss': round(opt_metrics['est_loss'], 5),
                'kl_vae': round(opt_metrics['kl_vae'], 5),
                'sym_loss': round(opt_metrics['sym_loss'], 5),
                'approx_kl': round(opt_metrics['approx_kl'], 6),
                'clip_frac': round(opt_metrics['clip_frac'], 4),
                'entropy': round(opt_metrics['entropy'], 5),
                'grad_norm': round(opt_metrics['grad_norm'], 4),
                'action_std': round(opt_metrics['action_std'], 4),
                'lr': round(opt_metrics['lr'], 7),
                'sim_s': round(t_sim, 3),
                'opt_s': round(t_opt, 3),
                'sps': round(sps, 1),
                'elapsed_s': round(time.monotonic() - t_start, 2),
                'per_morphology': {
                    b.morph_name: {
                        'mean_reward': round(b.mean_reward, 5),
                        'mean_v_arc_m_s': round(b.mean_v_arc, 5),
                        'term_frac': round(b.term_frac, 4),
                    }
                    for b in batches
                },
            }

            did_eval = c.eval_every > 0 and (step_i % c.eval_every == 0 or step_i == c.rollouts)
            if did_eval:
                last_eval = self.evaluate()
                rec['eval'] = last_eval
                score = float(last_eval['aggregate_mean_reward'])
                _write_json_atomic(self.out_dir / 'eval_summary.json', last_eval)
            else:
                score = mean_rew

            self.progress_history.append(rec)
            if did_eval:
                if score >= self.best_eval_score:
                    self.best_eval_score = score
                    self.best_score = max(self.best_score, score)
                    self.save_checkpoint(self.out_dir / 'best.pt', rollout_idx, rec)
            elif c.eval_every <= 0 and score >= self.best_score:
                self.best_score = score
                self.save_checkpoint(self.out_dir / 'best.pt', rollout_idx, rec)

            _write_json_atomic(
                self.out_dir / 'progress.json',
                {
                    'schema': 'flexgraph_ppo_v1',
                    'latest': rec,
                    'best_score': round(self.best_eval_score if c.eval_every > 0 else self.best_score, 5),
                    'history': self.progress_history,
                },
            )

            if c.save_every > 0 and (step_i % c.save_every == 0 or step_i == c.rollouts):
                self.save_checkpoint(self.out_dir / 'latest.pt', rollout_idx, rec)

            print(
                f"[flexgraph r={rollout_idx:04d} morph={','.join(selected)}] "
                f"rew={mean_rew:+.4f} v_arc={mean_varc:+.4f} "
                f"vloss={opt_metrics['value_loss']:.4f} aux={opt_metrics['aux_loss']:.4f} "
                f"kl={opt_metrics['approx_kl']:.5f} std={opt_metrics['action_std']:.3f} "
                f"lr={opt_metrics['lr']:.2e} sps={sps:.1f}",
                flush=True,
            )

        latest_rec = self.progress_history[-1] if self.progress_history else {}
        if c.rollouts > 0 or not (self.out_dir / 'latest.pt').exists():
            self.save_checkpoint(self.out_dir / 'latest.pt', self.start_rollout + c.rollouts, latest_rec)
        return {
            'out_dir': str(self.out_dir),
            'rollouts_completed': int(c.rollouts),
            'total_samples': int(self.total_samples),
            'best_score': float(self.best_eval_score if c.eval_every > 0 and self.best_eval_score > -1e8 else self.best_score),
            'latest': self.progress_history[-1] if self.progress_history else None,
            'eval': last_eval,
        }

    def close(self) -> None:
        for env in self.envs.values():
            if hasattr(env.solver, 'close'):
                env.solver.close()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='FlexGraph Multi-Morphology Asymmetric PPO + HIM-DreamWaQ Trainer',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        '--morphologies',
        type=str,
        default='serpworm_N3,bristle_worm,flexspine_crawler',
        help=f'Comma-separated archetypes from {list(BUILTIN_ARCHETYPES)} or "all".',
    )
    p.add_argument('--schedule', choices=('round_robin', 'mixture'), default='round_robin')
    p.add_argument('--out-dir', type=str, default='runs/flexgraph_multi_v1')
    p.add_argument('--resume', type=str, default=None, help='Path to checkpoint (.pt) to resume from.')
    p.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    p.add_argument('--backend', choices=('auto', 'python', 'rust', 'gpu_nvrtc'), default='auto')
    p.add_argument('--solver-mode', choices=('full', 'rom'), default='full')
    p.add_argument('--body-collision', action='store_true', help='Enable dynamic sphere-sphere rigid-body collision.')
    p.add_argument('--physics-dtype', choices=('float64', 'float32'), default='float64')
    p.add_argument('--cuda-graph', action='store_true', help='Enable CUDA Graph capture/replay on gpu_nvrtc solver.')
    p.add_argument('--envs', type=int, default=64, help='Batch environments per morphology.')
    p.add_argument('--horizon', type=int, default=24, help='Policy steps per rollout.')
    p.add_argument('--rollouts', type=int, default=100, help='Total PPO rollout iterations.')
    p.add_argument('--epochs', type=int, default=4, help='PPO epochs per rollout.')
    p.add_argument('--minibatches', type=int, default=4, help='PPO minibatches per epoch.')
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--min-lr', type=float, default=5e-5)
    p.add_argument('--max-lr', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=0.0, help='AdamW weight decay.')
    p.add_argument('--target-kl', type=float, default=0.012)
    p.add_argument('--gamma', type=float, default=0.99)
    p.add_argument('--gae-lambda', type=float, default=0.95)
    p.add_argument('--clip-eps', type=float, default=0.2)
    p.add_argument('--value-coef', type=float, default=0.5)
    p.add_argument('--entropy-coef', type=float, default=0.005)
    p.add_argument('--aux-coef', type=float, default=0.5)
    p.add_argument('--wm-seq-coef', type=float, default=0.25, help='FlexWM sequence world-model loss weight.')
    p.add_argument('--max-grad-norm', type=float, default=1.0)
    p.add_argument('--d-model', type=int, default=64)
    p.add_argument('--n-heads', type=int, default=4)
    p.add_argument('--n-attn-layers', type=int, default=2)
    p.add_argument('--history-len', type=int, default=16)
    p.add_argument('--dt', type=float, default=0.001)
    p.add_argument('--substeps', type=int, default=10, help='Physics substeps per policy step.')
    p.add_argument('--delta-scale', type=float, default=0.50, help='Action delta scale per policy step.')
    p.add_argument('--max-episode-steps', type=int, default=200)
    p.add_argument('--elements-per-beam', type=int, default=None, help='Override beam element count for speed/fidelity.')
    p.add_argument('--equivariant', action='store_true', help='Enable exact FiniteGroupEquivariantWrapper.')
    p.add_argument('--symmetry-reg', type=float, default=0.15, help='Group symmetry regularization weight (0 disables).')
    p.add_argument('--fault-prob-start', type=float, default=0.0)
    p.add_argument('--fault-prob-end', type=float, default=0.0, help='End probability of actuator fault curriculum.')
    p.add_argument('--fault-max-actuators', type=int, default=1)
    p.add_argument('--fault-warmup-frac', type=float, default=0.2, help='Fraction of rollouts before fault ramp starts.')
    p.add_argument('--policy-arch', choices=('him_dreamwaq', 'flexwm'), default='him_dreamwaq')
    p.add_argument(
        '--task',
        choices=('default', 'locomotion', 'quadruped', 'tip_reach', 'path_tracking', 'gripper_grasp'),
        default='default',
    )
    p.add_argument('--dynamic-object', action='store_true', help='Enable dynamic grasp object in gripper tasks.')
    p.add_argument('--spatial-tokens', action='store_true', help='Append 3D IMU-frame spatial coords to tokens.')
    p.add_argument('--domain-rand', action='store_true', help='Enable per-reset physics domain randomization.')
    p.add_argument('--dr-profile', choices=('static', 'basic', 'full_sim2real'), default='static')
    p.add_argument('--action-latency', type=int, default=0, help='Max action latency steps for domain randomization.')
    p.add_argument('--action-noise', type=float, default=0.0, help='Action noise std for domain randomization.')
    p.add_argument('--push-interval', type=int, default=0, help='Steps between random lateral velocity pushes.')
    p.add_argument('--push-vel', type=float, default=0.0, help='Max XY push velocity perturbation (m/s).')
    p.add_argument('--obs-noise', type=float, default=0.0, help='Observation noise std (gyro/grav/joint scaled).')
    p.add_argument('--amp-bf16', action='store_true', help='Enable CUDA BF16 autocast for policy forward/backward.')
    p.add_argument('--no-obs-norm', action='store_true', help='Disable TokenRunningNorm.')
    p.add_argument('--eval-every', type=int, default=10)
    p.add_argument('--eval-steps', type=int, default=50)
    p.add_argument('--save-every', type=int, default=10)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument(
        '--bench-backend',
        action='store_true',
        help='Run backend FFI parity/benchmark diagnostic on the first morphology and exit.',
    )
    return p


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = build_arg_parser().parse_args(argv)
    morphs = parse_morphologies(args.morphologies)

    if args.bench_backend:
        g, w = build_archetype(morphs[0], elements_per_beam=args.elements_per_beam or 6)
        rep = benchmark_backend_parity(g, world=w, steps=15, dt=args.dt, batch=1)
        print(json.dumps(rep, indent=2), flush=True)
        return rep

    policy_cfg = TokenizedPolicyConfig(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_attn_layers=args.n_attn_layers,
        use_obs_norm=not args.no_obs_norm,
    )
    train_cfg = FlexGraphTrainConfig(
        morphologies=morphs,
        schedule=args.schedule,
        envs_per_morph=args.envs,
        horizon=args.horizon,
        rollouts=args.rollouts,
        epochs=args.epochs,
        minibatches=args.minibatches,
        lr=args.lr,
        min_lr=args.min_lr,
        max_lr=args.max_lr,
        weight_decay=float(args.weight_decay),
        target_kl=args.target_kl,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_eps=args.clip_eps,
        value_coef=args.value_coef,
        entropy_coef=args.entropy_coef,
        aux_coef=args.aux_coef,
        wm_seq_coef=float(args.wm_seq_coef),
        max_grad_norm=args.max_grad_norm,
        use_equivariant_wrapper=bool(args.equivariant),
        symmetry_reg_coef=float(args.symmetry_reg),
        fault_prob_start=float(args.fault_prob_start),
        fault_prob_end=float(args.fault_prob_end),
        fault_max_actuators=int(args.fault_max_actuators),
        fault_warmup_frac=float(args.fault_warmup_frac),
        dt=float(args.dt),
        substeps_per_policy=int(args.substeps),
        delta_scale=float(args.delta_scale),
        history_len=int(args.history_len),
        max_episode_steps=int(args.max_episode_steps),
        elements_per_beam=args.elements_per_beam,
        device=args.device,
        backend=args.backend,
        solver_mode=str(args.solver_mode),
        enable_body_collision=bool(args.body_collision),
        physics_dtype=str(args.physics_dtype),
        use_cuda_graph=bool(args.cuda_graph),
        amp_bf16=bool(args.amp_bf16),
        seed=int(args.seed),
        eval_every=int(args.eval_every),
        eval_steps=int(args.eval_steps),
        save_every=int(args.save_every),
        policy_arch=str(args.policy_arch),
        task_kind=str(args.task),
        include_spatial_tokens=bool(args.spatial_tokens),
        dynamic_object=bool(args.dynamic_object),
        dr_profile=str(args.dr_profile),
        action_latency_max=int(args.action_latency),
        action_noise_std=float(args.action_noise),
        push_interval_steps=int(args.push_interval),
        push_vel_xy_range=float(args.push_vel),
        obs_noise_std=float(args.obs_noise),
        dr_spec=DomainRandSpec(enabled=bool(args.domain_rand) or str(args.dr_profile) != 'static'),
        policy=policy_cfg,
    )
    train_cfg = replace(train_cfg, dr_spec=_resolve_dr_spec(train_cfg))
    trainer = FlexGraphPPOTrainer(train_cfg, out_dir=args.out_dir, resume=args.resume)
    try:
        summary = trainer.train()
    finally:
        trainer.close()
    return summary


if __name__ == '__main__':
    main()
