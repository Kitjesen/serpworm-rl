"""Asymmetric Actor-Critic models, PPO primitives, trainers, and evaluators."""
from __future__ import annotations

from serpworm.rl.eval_unified import EVAL_SCENARIOS, evaluate_unified
from serpworm.rl.models import ActorCritic, ProprioceptiveEstimatorActorCritic, RunningMeanStd, RunningNorm, TemporalActorCritic
from serpworm.rl.ppo import DEFAULT_GAMMA, DEFAULT_LAMBDA, advantages, gradient_norm, write_json
from serpworm.rl.train_unified import save_checkpoint, train_unified
from serpworm.rl.world_model import (
    ImaginationOutput,
    ProprioWorldModelActorCritic,
    WorldModelConfig,
    WorldModelState,
    build_autonomous_model_from_ckpt,
    compute_risk_targets,
    extract_valid_sequence_chunks,
    mirror_world_model_chunks,
)

__all__ = [
    'DEFAULT_GAMMA',
    'DEFAULT_LAMBDA',
    'EVAL_SCENARIOS',
    'ActorCritic',
    'ImaginationOutput',
    'ProprioWorldModelActorCritic',
    'ProprioceptiveEstimatorActorCritic',
    'RunningMeanStd',
    'RunningNorm',
    'TemporalActorCritic',
    'WorldModelConfig',
    'WorldModelState',
    'advantages',
    'build_autonomous_model_from_ckpt',
    'compute_risk_targets',
    'evaluate_unified',
    'extract_valid_sequence_chunks',
    'gradient_norm',
    'mirror_world_model_chunks',
    'save_checkpoint',
    'train_unified',
    'write_json',
]
