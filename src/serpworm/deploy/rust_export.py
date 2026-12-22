"""Compact SWB1 binary model exporter and optional ctypes bridge for ``serpworm-deploy-rs``.

Exports trained PyTorch SerpWorm policies — ``ProprioceptiveEstimatorActorCritic`` (51D / 55D /
65D / 69D EstNet), ``ProprioWorldModelActorCritic`` (FlexWM v9.0 / v9.1), and
``TemporalActorCritic`` (v3 / v5 unified) — into self-contained, 64-byte-aligned,
CRC32-verified little-endian ``.swb`` binaries consumable by the zero-dependency pure-Rust
onboard runtime ``serpworm-deploy-rs``.

Binary layout (little-endian):
    [0..4)     magic            = b"SWB1"
    [4..8)     version          = u32(1)
    [8..12)    flags            = u32(0)
    [12..16)   header_json_len  = u32(len(header_json_utf8))
    [16..24)   weights_offset   = u64(align_up(32 + header_json_len, 64))
    [24..32)   weights_len      = u64(len(weights_blob))
    [32..)     header_json_utf8 + zero padding to weights_offset
    [weights_offset .. weights_offset + weights_len)
               contiguous little-endian FP32 tensor blobs (each tensor 16-byte aligned)
    [weights_offset + weights_len .. +4)
               crc32 = u32(zlib.crc32(all preceding bytes))
"""
from __future__ import annotations

import argparse
import ctypes
from dataclasses import asdict
import json
import math
from pathlib import Path
import platform
import struct
from typing import Any, Sequence
import zlib

import numpy as np
import torch
from torch import nn

from serpworm.config import HardwareConfig
from serpworm.deploy.hardware_io import SensorReading
from serpworm.deploy.policy_runtime import (
    DeployMetadata,
    EstNetPrediction,
    FlexWMRiskPrediction,
    PolicyStepResult,
    SafetyConfig,
    SafetyFault,
    SafetyStatus,
    ServoTickResult,
    load_checkpoint_model_and_meta,
)
from serpworm.rl.models import ProprioceptiveEstimatorActorCritic, TemporalActorCritic
from serpworm.rl.world_model import ProprioWorldModelActorCritic

__all__ = [
    'SWB_MAGIC',
    'SWB_VERSION',
    'SWB_HEADER_ALIGNMENT',
    'SWB_TENSOR_ALIGNMENT',
    'export_model_to_swb',
    'export_checkpoint_to_swb',
    'export_v2_checkpoint_to_swb',
    'read_swb_header',
    'find_rust_cdylib',
    'find_rust_cli_binary',
    'RustRuntimeBridge',
]

SWB_MAGIC = b'SWB1'
SWB_VERSION = 1
SWB_FIXED_HEADER_SIZE = 32
SWB_HEADER_ALIGNMENT = 64
SWB_TENSOR_ALIGNMENT = 16


def _align_up(n: int, align: int) -> int:
    return (n + align - 1) & ~(align - 1)


def _tensor_f32_le(t: torch.Tensor) -> tuple[list[int], bytes]:
    arr = np.ascontiguousarray(t.detach().cpu().to(dtype=torch.float32).numpy(), dtype='<f4')
    return [int(d) for d in arr.shape], arr.tobytes()


def _extract_hardware_contract(hw: HardwareConfig) -> dict[str, Any]:
    return {
        'name': str(hw.name),
        'servo_min_deg': float(hw.servo_min_deg),
        'servo_max_deg': float(hw.servo_max_deg),
        'servo_neutral_deg': float(hw.servo_neutral_deg),
        'servo_filter_tau_s': float(hw.servo_filter_tau_s),
        'servo_slew_rad_s': float(hw.servo_slew_rad_s),
        'servo_speed_limit_rad_s': float(hw.servo_speed_limit_rad_s),
        'servo_torque_limit_nm': float(hw.servo_torque_limit_nm),
        'yaw_action_limit_deg': float(hw.yaw_action_limit_deg),
        'yaw_hard_limit_deg': float(hw.yaw_hard_limit_deg),
        'yaw_filter_tau_s': float(hw.yaw_filter_tau_s),
        'yaw_slew_rad_s': float(hw.yaw_slew_rad_s),
        'yaw_speed_limit_rad_s': float(hw.yaw_speed_limit_rad_s),
        'yaw_torque_limit_nm': float(hw.yaw_torque_limit_nm),
        'min_upright_cos': float(hw.min_upright_cos),
        'tendon_pairing': str(hw.tendon_pairing),
    }


def _load_v2_derated_asset_limits() -> tuple[float, float, float]:
    """Read derated tendon torque, tendon speed, and yaw torque from V2 parameters.json."""
    params_path = Path(__file__).resolve().parents[3] / 'assets' / 'cad' / 'meshes' / 'integrated_head_v2' / 'parameters.json'
    t_lim, s_lim, y_lim = 0.5, 2.0, 0.5
    if params_path.exists():
        data = json.loads(params_path.read_text(encoding='utf-8'))
        t_lim = float(data.get('tendon_servo_torque_limit_nm', t_lim))
        s_lim = float(data.get('tendon_servo_speed_limit_rad_s', s_lim))
        y_lim = float(data.get('yaw_servo_torque_limit_nm', y_lim))
        if not (math.isfinite(t_lim) and t_lim > 0.0 and math.isfinite(s_lim) and s_lim > 0.0 and math.isfinite(y_lim) and y_lim > 0.0):
            raise ValueError(f'Invalid V2 asset limits in {params_path}: {(t_lim, s_lim, y_lim)!r}')
    return t_lim, s_lim, y_lim


def _extract_safety_contract(safety: SafetyConfig) -> dict[str, Any]:
    return {
        'yaw_hard_limit_deg': float(safety.yaw_hard_limit_deg),
        'servo_min_deg': float(safety.servo_min_deg),
        'servo_max_deg': float(safety.servo_max_deg),
        'servo_neutral_deg': float(safety.servo_neutral_deg),
        'min_upright_cos': float(safety.min_upright_cos),
        'bus_timeout_s': float(safety.bus_timeout_s),
        'hard_timeout_s': float(safety.hard_timeout_s),
        'timeout_mode': str(safety.timeout_mode),
        'neutral_ramp_rate_rad_s': float(safety.neutral_ramp_rate_rad_s),
        'estop_on_joint_limit': bool(safety.estop_on_joint_limit),
        'estop_on_tilt': bool(safety.estop_on_tilt),
        'risk_damping_enabled': bool(safety.risk_damping_enabled),
        'risk_damping_threshold': float(safety.risk_damping_threshold),
        'risk_damping_min_scale': float(safety.risk_damping_min_scale),
    }


def _default_meta_for_model(
    model: ProprioceptiveEstimatorActorCritic | ProprioWorldModelActorCritic | TemporalActorCritic,
) -> DeployMetadata:
    frame_size = int(model.frame_size)
    history_len = int(model.history_len)
    action_size = int(model.action_size)
    include_q_err = frame_size >= 65
    include_path_obs = frame_size in (55, 69)
    hw = HardwareConfig.v5_realistic(
        tendon_pairing='paired_5d' if action_size == 9 else 'independent_10d'
    )
    if isinstance(model, ProprioWorldModelActorCritic):
        return DeployMetadata(
            model_type='autonomous_flexwm',
            source_schema='serpworm_autonomous_v9_flexwm',
            frame_size=frame_size,
            history_len=history_len,
            action_size=action_size,
            est_size=int(model.est_size),
            risk_size=int(model.risk_size),
            include_q_err=include_q_err,
            include_path_obs=include_path_obs,
            tendon_pairing='independent_10d',
            action_mode='delta',
            delta_step_scale=0.50,
            mean_bound=float(model.mean_bound),
            hardware=hw.to_dict(),
            wm_config=asdict(model.cfg),
        )
    if isinstance(model, ProprioceptiveEstimatorActorCritic):
        return DeployMetadata(
            model_type='autonomous_est',
            source_schema='serpworm_autonomous_v6',
            frame_size=frame_size,
            history_len=history_len,
            action_size=action_size,
            est_size=int(model.est_size),
            risk_size=0,
            include_q_err=include_q_err,
            include_path_obs=include_path_obs,
            tendon_pairing='independent_10d',
            action_mode='delta',
            delta_step_scale=0.50,
            mean_bound=float(model.mean_bound),
            hardware=hw.to_dict(),
        )
    if isinstance(model, TemporalActorCritic):
        return DeployMetadata(
            model_type='unified_temporal',
            source_schema='serpworm_unified_ppo_v1',
            frame_size=frame_size,
            history_len=history_len,
            action_size=action_size,
            est_size=0,
            risk_size=0,
            include_q_err=False,
            include_path_obs=False,
            tendon_pairing='paired_5d' if action_size == 9 else 'independent_10d',
            action_mode='delta',
            delta_step_scale=0.38,
            mean_bound=0.0,
            vx_max_mm_s=90.0,
            wz_max_rad_s=0.22,
            vx_scale_floor=0.04,
            hardware=hw.to_dict(),
        )
    raise TypeError(f'Unsupported model class for SWB export: {type(model).__name__}')


def _collect_estnet_tensors(model: ProprioceptiveEstimatorActorCritic) -> tuple[dict[str, Any], list[tuple[str, torch.Tensor]]]:
    c1_e = int(model.est_tcn[0].out_channels)
    c2_e = int(model.est_tcn[2].out_channels)
    c1_a = int(model.actor_tcn[0].out_channels)
    c2_a = int(model.actor_tcn[2].out_channels)
    arch = {
        'est_tcn_c1': c1_e,
        'est_tcn_c2': c2_e,
        'actor_tcn_c1': c1_a,
        'actor_tcn_c2': c2_a,
        'est_mlp_h1': int(model.est_mlp[0].out_features),
        'est_mlp_h2': int(model.est_mlp[3].out_features),
        'actor_mlp_h1': int(model.actor_mlp[0].out_features),
        'actor_mlp_h2': int(model.actor_mlp[3].out_features),
    }
    tensors: list[tuple[str, torch.Tensor]] = [
        ('est_tcn.0.weight', model.est_tcn[0].weight),
        ('est_tcn.0.bias', model.est_tcn[0].bias),
        ('est_tcn.2.weight', model.est_tcn[2].weight),
        ('est_tcn.2.bias', model.est_tcn[2].bias),
        ('est_mlp.0.weight', model.est_mlp[0].weight),
        ('est_mlp.0.bias', model.est_mlp[0].bias),
        ('est_mlp.1.weight', model.est_mlp[1].weight),
        ('est_mlp.1.bias', model.est_mlp[1].bias),
        ('est_mlp.3.weight', model.est_mlp[3].weight),
        ('est_mlp.3.bias', model.est_mlp[3].bias),
        ('est_mlp.4.weight', model.est_mlp[4].weight),
        ('est_mlp.4.bias', model.est_mlp[4].bias),
        ('est_mlp.6.weight', model.est_mlp[6].weight),
        ('est_mlp.6.bias', model.est_mlp[6].bias),
        ('actor_tcn.0.weight', model.actor_tcn[0].weight),
        ('actor_tcn.0.bias', model.actor_tcn[0].bias),
        ('actor_tcn.2.weight', model.actor_tcn[2].weight),
        ('actor_tcn.2.bias', model.actor_tcn[2].bias),
        ('actor_mlp.0.weight', model.actor_mlp[0].weight),
        ('actor_mlp.0.bias', model.actor_mlp[0].bias),
        ('actor_mlp.1.weight', model.actor_mlp[1].weight),
        ('actor_mlp.1.bias', model.actor_mlp[1].bias),
        ('actor_mlp.3.weight', model.actor_mlp[3].weight),
        ('actor_mlp.3.bias', model.actor_mlp[3].bias),
        ('actor_mlp.4.weight', model.actor_mlp[4].weight),
        ('actor_mlp.4.bias', model.actor_mlp[4].bias),
        ('actor_mlp.6.weight', model.actor_mlp[6].weight),
        ('actor_mlp.6.bias', model.actor_mlp[6].bias),
    ]
    return arch, tensors


def _collect_temporal_tensors(model: TemporalActorCritic) -> tuple[dict[str, Any], list[tuple[str, torch.Tensor]]]:
    arch = {
        'actor_tcn_c1': int(model.actor_tcn[0].out_channels),
        'actor_tcn_c2': int(model.actor_tcn[2].out_channels),
        'actor_mlp_h1': int(model.actor_mlp[0].out_features),
        'actor_mlp_h2': int(model.actor_mlp[3].out_features),
    }
    tensors: list[tuple[str, torch.Tensor]] = [
        ('actor_tcn.0.weight', model.actor_tcn[0].weight),
        ('actor_tcn.0.bias', model.actor_tcn[0].bias),
        ('actor_tcn.2.weight', model.actor_tcn[2].weight),
        ('actor_tcn.2.bias', model.actor_tcn[2].bias),
        ('actor_mlp.0.weight', model.actor_mlp[0].weight),
        ('actor_mlp.0.bias', model.actor_mlp[0].bias),
        ('actor_mlp.1.weight', model.actor_mlp[1].weight),
        ('actor_mlp.1.bias', model.actor_mlp[1].bias),
        ('actor_mlp.3.weight', model.actor_mlp[3].weight),
        ('actor_mlp.3.bias', model.actor_mlp[3].bias),
        ('actor_mlp.4.weight', model.actor_mlp[4].weight),
        ('actor_mlp.4.bias', model.actor_mlp[4].bias),
        ('actor_mlp.6.weight', model.actor_mlp[6].weight),
        ('actor_mlp.6.bias', model.actor_mlp[6].bias),
    ]
    return arch, tensors


def _collect_flexwm_tensors(model: ProprioWorldModelActorCritic) -> tuple[dict[str, Any], list[tuple[str, torch.Tensor]]]:
    has_raw_skip = (model.raw_skip_proj is not None) and (int(model.raw_skip_frames) > 0)
    use_wm_gate = bool(model.use_wm_gate and model.wm_gate is not None and model.f_wm_norm is not None)
    arch = {
        'fast_c1': int(model.context_tcn.fast_branch[0].out_channels),
        'fast_c2': int(model.context_tcn.fast_branch[2].out_channels),
        'slow_c1': int(model.context_tcn.slow_branch[0].out_channels),
        'slow_c2': int(model.context_tcn.slow_branch[2].out_channels),
        'enc_h1': int(model.encoder_trunk[0].out_features),
        'enc_h2': int(model.encoder_trunk[3].out_features),
        'deter_dim': int(model.deter_dim),
        'latent_dim': int(model.latent_dim),
        'dyn_in_dim': int(model.dyn_in_proj[0].out_features),
        'dyn_delta_dim': int(model.dyn_delta[0].out_features),
        'est_h': int(model.est_head[0].out_features),
        'risk_h': int(model.risk_head[0].out_features),
        'la_h1': int(model.latent_action_head[0].out_features),
        'la_h2': int(model.latent_action_head[3].out_features),
        'plan_horizon': int(model.cfg.plan_horizon),
        'imagine_horizon': int(model.cfg.imagine_horizon),
        'cmd_dim': int(model.cmd_dim),
        'raw_skip_frames': int(model.raw_skip_frames) if has_raw_skip else 0,
        'raw_skip_dim': int(model.raw_skip_dim) if has_raw_skip else 0,
        'use_wm_gate': use_wm_gate,
        'num_experts': int(model.actor_moe.num_experts),
        'actor_stem_dim': int(model.actor_moe.stem_dim),
        'actor_expert_dim': int(model.actor_moe.expert_dim),
    }
    tensors: list[tuple[str, torch.Tensor]] = [
        ('context_tcn.fast_branch.0.weight', model.context_tcn.fast_branch[0].weight),
        ('context_tcn.fast_branch.0.bias', model.context_tcn.fast_branch[0].bias),
        ('context_tcn.fast_branch.2.weight', model.context_tcn.fast_branch[2].weight),
        ('context_tcn.fast_branch.2.bias', model.context_tcn.fast_branch[2].bias),
        ('context_tcn.slow_branch.0.weight', model.context_tcn.slow_branch[0].weight),
        ('context_tcn.slow_branch.0.bias', model.context_tcn.slow_branch[0].bias),
        ('context_tcn.slow_branch.2.weight', model.context_tcn.slow_branch[2].weight),
        ('context_tcn.slow_branch.2.bias', model.context_tcn.slow_branch[2].bias),
        ('encoder_trunk.0.weight', model.encoder_trunk[0].weight),
        ('encoder_trunk.0.bias', model.encoder_trunk[0].bias),
        ('encoder_trunk.1.weight', model.encoder_trunk[1].weight),
        ('encoder_trunk.1.bias', model.encoder_trunk[1].bias),
        ('encoder_trunk.3.weight', model.encoder_trunk[3].weight),
        ('encoder_trunk.3.bias', model.encoder_trunk[3].bias),
        ('encoder_trunk.4.weight', model.encoder_trunk[4].weight),
        ('encoder_trunk.4.bias', model.encoder_trunk[4].bias),
        ('init_h_head.weight', model.init_h_head.weight),
        ('init_h_head.bias', model.init_h_head.bias),
        ('latent_head.0.weight', model.latent_head[0].weight),
        ('latent_head.0.bias', model.latent_head[0].bias),
        ('latent_head.1.weight', model.latent_head[1].weight),
        ('latent_head.1.bias', model.latent_head[1].bias),
        ('dyn_in_proj.0.weight', model.dyn_in_proj[0].weight),
        ('dyn_in_proj.0.bias', model.dyn_in_proj[0].bias),
        ('dyn_in_proj.1.weight', model.dyn_in_proj[1].weight),
        ('dyn_in_proj.1.bias', model.dyn_in_proj[1].bias),
        ('dyn_gru.weight_ih', model.dyn_gru.weight_ih),
        ('dyn_gru.bias_ih', model.dyn_gru.bias_ih),
        ('dyn_gru.weight_hh', model.dyn_gru.weight_hh),
        ('dyn_gru.bias_hh', model.dyn_gru.bias_hh),
        ('dyn_delta.0.weight', model.dyn_delta[0].weight),
        ('dyn_delta.0.bias', model.dyn_delta[0].bias),
        ('dyn_delta.1.weight', model.dyn_delta[1].weight),
        ('dyn_delta.1.bias', model.dyn_delta[1].bias),
        ('dyn_delta.3.weight', model.dyn_delta[3].weight),
        ('dyn_delta.3.bias', model.dyn_delta[3].bias),
        ('dyn_z_norm.weight', model.dyn_z_norm.weight),
        ('dyn_z_norm.bias', model.dyn_z_norm.bias),
        ('est_head.0.weight', model.est_head[0].weight),
        ('est_head.0.bias', model.est_head[0].bias),
        ('est_head.2.weight', model.est_head[2].weight),
        ('est_head.2.bias', model.est_head[2].bias),
        ('risk_head.0.weight', model.risk_head[0].weight),
        ('risk_head.0.bias', model.risk_head[0].bias),
        ('risk_head.2.weight', model.risk_head[2].weight),
        ('risk_head.2.bias', model.risk_head[2].bias),
        ('latent_action_head.0.weight', model.latent_action_head[0].weight),
        ('latent_action_head.0.bias', model.latent_action_head[0].bias),
        ('latent_action_head.1.weight', model.latent_action_head[1].weight),
        ('latent_action_head.1.bias', model.latent_action_head[1].bias),
        ('latent_action_head.3.weight', model.latent_action_head[3].weight),
        ('latent_action_head.3.bias', model.latent_action_head[3].bias),
        ('latent_action_head.5.weight', model.latent_action_head[5].weight),
        ('latent_action_head.5.bias', model.latent_action_head[5].bias),
    ]
    if has_raw_skip:
        assert model.raw_skip_proj is not None
        tensors.extend([
            ('raw_skip_proj.0.weight', model.raw_skip_proj[0].weight),
            ('raw_skip_proj.0.bias', model.raw_skip_proj[0].bias),
            ('raw_skip_proj.1.weight', model.raw_skip_proj[1].weight),
            ('raw_skip_proj.1.bias', model.raw_skip_proj[1].bias),
        ])
    if use_wm_gate:
        assert model.wm_gate is not None
        tensors.append(('wm_gate', model.wm_gate))
    tensors.extend([
        ('actor_moe.in_norm.weight', model.actor_moe.in_norm.weight),
        ('actor_moe.in_norm.bias', model.actor_moe.in_norm.bias),
        ('actor_moe.router.weight', model.actor_moe.router.weight),
        ('actor_moe.router.bias', model.actor_moe.router.bias),
        ('actor_moe.stem.0.weight', model.actor_moe.stem[0].weight),
        ('actor_moe.stem.0.bias', model.actor_moe.stem[0].bias),
        ('actor_moe.stem.1.weight', model.actor_moe.stem[1].weight),
        ('actor_moe.stem.1.bias', model.actor_moe.stem[1].bias),
        ('actor_moe.exp_fc1.weight', model.actor_moe.exp_fc1.weight),
        ('actor_moe.exp_fc1.bias', model.actor_moe.exp_fc1.bias),
        ('actor_moe.exp_ln1.weight', model.actor_moe.exp_ln1.weight),
        ('actor_moe.exp_ln1.bias', model.actor_moe.exp_ln1.bias),
        ('actor_moe.w_out', model.actor_moe.w_out),
        ('actor_moe.b_out', model.actor_moe.b_out),
    ])
    return arch, tensors


def export_model_to_swb(
    model: ProprioceptiveEstimatorActorCritic | ProprioWorldModelActorCritic | TemporalActorCritic,
    meta: DeployMetadata | None,
    out_path: str | Path,
    *,
    safety_config: SafetyConfig | None = None,
) -> dict[str, Any]:
    """Export an in-memory PyTorch SerpWorm policy to a compact CRC32-verified ``.swb`` binary."""
    model.eval()
    resolved_meta = _default_meta_for_model(model) if meta is None else meta
    hw = resolved_meta.build_hardware_config()
    safety = safety_config if safety_config is not None else SafetyConfig.from_hardware(hw)

    obs_mean = model.obs_norm.mean.detach().to(dtype=torch.float32)
    obs_inv_std = model.obs_norm.var.detach().clamp_min(1e-8).rsqrt().to(dtype=torch.float32)
    obs_clip = float(model.obs_norm.clip)

    if isinstance(model, ProprioWorldModelActorCritic):
        model_type = 'autonomous_flexwm'
        arch_dict, model_tensors = _collect_flexwm_tensors(model)
        est_size = int(model.est_size)
        risk_size = int(model.risk_size)
        mean_bound = float(model.mean_bound)
        plan_horizon = int(model.cfg.plan_horizon)
    elif isinstance(model, ProprioceptiveEstimatorActorCritic):
        model_type = 'autonomous_est'
        arch_dict, model_tensors = _collect_estnet_tensors(model)
        est_size = int(model.est_size)
        risk_size = 0
        mean_bound = float(model.mean_bound)
        plan_horizon = 0
    elif isinstance(model, TemporalActorCritic):
        model_type = 'unified_temporal'
        arch_dict, model_tensors = _collect_temporal_tensors(model)
        est_size = 0
        risk_size = 0
        mean_bound = 0.0
        plan_horizon = 0
    else:
        raise TypeError(f'Unsupported model class for SWB export: {type(model).__name__}')

    all_tensors: list[tuple[str, torch.Tensor]] = [
        ('obs_mean', obs_mean),
        ('obs_inv_std', obs_inv_std),
    ] + model_tensors

    # Pack aligned FP32 weight blob
    blob_parts: list[bytes] = []
    tensor_manifest: list[dict[str, Any]] = []
    cur_offset = 0
    total_params = 0
    for name, tensor in all_tensors:
        aligned_off = _align_up(cur_offset, SWB_TENSOR_ALIGNMENT)
        if aligned_off > cur_offset:
            blob_parts.append(b'\x00' * (aligned_off - cur_offset))
            cur_offset = aligned_off
        shape, raw = _tensor_f32_le(tensor)
        numel = 1
        for d in shape:
            numel *= d
        assert len(raw) == numel * 4, f'Tensor {name} byte size mismatch'
        tensor_manifest.append({
            'name': name,
            'shape': shape,
            'offset': cur_offset,
            'numel': numel,
        })
        blob_parts.append(raw)
        cur_offset += len(raw)
        total_params += numel

    # Final pad of weights blob to 4-byte multiple (already guaranteed) and 16-byte alignment
    weights_blob = b''.join(blob_parts)
    weights_len = len(weights_blob)

    if int(model.action_size) == 17:
        ten_span = min(
            float(hw.servo_max_rad) - float(hw.servo_neutral_rad),
            float(hw.servo_neutral_rad) - float(hw.servo_min_rad),
        )
        if ten_span <= 1e-3 or ten_span > math.radians(64.0) + 1e-6:
            ten_span = math.radians(64.0)
        angle_scale = [max(ten_span, 1e-3)] * 12 + [max(float(hw.yaw_action_limit_rad), 1e-3)] * 5
        include_path_obs = False
        cmd_dim = 2 if int(model.frame_size) == 71 else (7 if include_path_obs else 3)
    else:
        angle_scale = [max(float(hw.servo_max_rad), 1e-3)] * 10 + [max(float(hw.yaw_action_limit_rad), 1e-3)] * 4
        include_path_obs = bool(resolved_meta.include_path_obs or int(model.frame_size) in (55, 69))
        cmd_dim = 7 if include_path_obs else 3

    header_obj: dict[str, Any] = {
        'format': 'serpworm_swb_v1',
        'model_type': model_type,
        'source_schema': str(resolved_meta.source_schema),
        'frame_size': int(model.frame_size),
        'history_len': int(model.history_len),
        'action_size': int(model.action_size),
        'est_size': est_size,
        'risk_size': risk_size,
        'include_q_err': bool(resolved_meta.include_q_err),
        'include_path_obs': include_path_obs,
        'cmd_dim': int(cmd_dim),
        'tendon_pairing': str(resolved_meta.tendon_pairing),
        'action_mode': str(resolved_meta.action_mode),
        'delta_step_scale': float(resolved_meta.delta_step_scale),
        'mean_bound': mean_bound,
        'obs_clip': obs_clip,
        'plan_horizon': plan_horizon,
        'policy_dt_s': float(resolved_meta.policy_dt_s),
        'sensor_dt_s': float(resolved_meta.sensor_dt_s),
        'vx_max_mm_s': float(resolved_meta.vx_max_mm_s),
        'wz_max_rad_s': float(resolved_meta.wz_max_rad_s),
        'vx_scale_floor': float(resolved_meta.vx_scale_floor),
        'dq_ema_alpha': float(resolved_meta.dq_ema_alpha),
        'frame_flip': [float(v) for v in resolved_meta.frame_flip],
        'angle_scale': angle_scale,
        'hardware': _extract_hardware_contract(hw),
        'safety': _extract_safety_contract(safety),
        'arch': arch_dict,
        'tensors': tensor_manifest,
    }

    header_json = json.dumps(header_obj, separators=(',', ':'), sort_keys=True).encode('utf-8')
    header_json_len = len(header_json)
    weights_offset = _align_up(SWB_FIXED_HEADER_SIZE + header_json_len, SWB_HEADER_ALIGNMENT)
    pad_len = weights_offset - (SWB_FIXED_HEADER_SIZE + header_json_len)

    prefix = struct.pack(
        '<4sIIIQQ',
        SWB_MAGIC,
        SWB_VERSION,
        0,
        header_json_len,
        weights_offset,
        weights_len,
    )
    payload_without_crc = prefix + header_json + (b'\x00' * pad_len) + weights_blob
    crc32 = zlib.crc32(payload_without_crc) & 0xFFFFFFFF
    full_bytes = payload_without_crc + struct.pack('<I', crc32)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(full_bytes)

    return {
        'swb_path': str(out),
        'model_type': model_type,
        'frame_size': int(model.frame_size),
        'history_len': int(model.history_len),
        'action_size': int(model.action_size),
        'est_size': est_size,
        'risk_size': risk_size,
        'plan_horizon': plan_horizon,
        'num_tensors': len(tensor_manifest),
        'num_params': total_params,
        'header_json_bytes': header_json_len,
        'weights_bytes': weights_len,
        'file_bytes': len(full_bytes),
        'crc32': crc32,
    }


def export_checkpoint_to_swb(
    ckpt_path: str | Path,
    out_path: str | Path,
    *,
    safety_config: SafetyConfig | None = None,
    device: str = 'cpu',
) -> dict[str, Any]:
    """Load any SerpWorm ``.pt`` checkpoint (EstNet / FlexWM / Temporal) and export to ``.swb``."""
    model, meta = load_checkpoint_model_and_meta(ckpt_path, device=device)
    report = export_model_to_swb(model, meta, out_path, safety_config=safety_config)
    report['checkpoint'] = str(ckpt_path)
    return report


def export_v2_checkpoint_to_swb(
    ckpt_path: str | Path,
    out_path: str | Path,
    *,
    device: str = 'cpu',
    validated_hw_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export a 6-segment 71D/72D PA12 v2 ``ProprioceptiveEstimatorActorCritic`` checkpoint to ``.swb``.

    Defaults to the derated actuator limits from ``assets/cad/meshes/integrated_head_v2/parameters.json``
    (0.5 N*m, 2.0 rad/s, 0.04 rad / 20 ms). Higher limits require an explicit ``validated_hw_profile``
    containing ``validated=True``, non-empty ``profile_name``, and non-empty ``validation_ref``.
    """
    from dataclasses import replace as dc_replace

    ckpt = torch.load(Path(ckpt_path), map_location=device, weights_only=False)
    state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt['model']
    frame_size = int(ckpt['frame_size'])
    history_len = int(ckpt['history_len'])
    privileged_size = int(ckpt['privileged_size'])
    est_size = int(ckpt['est_size'])
    action_size = int(ckpt['action_size'])
    mean_bound = float(ckpt.get('mean_bound', 2.5))

    model = ProprioceptiveEstimatorActorCritic(
        frame_size=frame_size,
        history_len=history_len,
        privileged_size=privileged_size,
        est_size=est_size,
        action_size=action_size,
        mean_bound=mean_bound,
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    asset_ten_t, asset_ten_s, asset_yaw_t = _load_v2_derated_asset_limits()
    if validated_hw_profile is None:
        servo_torque_limit_nm = asset_ten_t
        servo_speed_limit_rad_s = asset_ten_s
        servo_slew_rad_s = min(float(ckpt.get('servo_slew_rad_s', asset_ten_s)), asset_ten_s)
        yaw_torque_limit_nm = asset_yaw_t
        yaw_speed_limit_rad_s = asset_ten_s
        yaw_slew_rad_s = min(float(ckpt.get('yaw_slew_rad_s', asset_ten_s)), asset_ten_s)
        profile_name = 'parameters_json_derated'
    else:
        if (
            validated_hw_profile.get('validated') is not True
            or not str(validated_hw_profile.get('profile_name', '')).strip()
            or not str(validated_hw_profile.get('validation_ref', '')).strip()
        ):
            raise ValueError(
                'validated_hw_profile must set validated=True with non-empty profile_name and validation_ref'
            )
        servo_torque_limit_nm = float(validated_hw_profile.get('servo_torque_limit_nm', asset_ten_t))
        servo_speed_limit_rad_s = float(validated_hw_profile.get('servo_speed_limit_rad_s', asset_ten_s))
        servo_slew_rad_s = float(validated_hw_profile.get('servo_slew_rad_s', servo_speed_limit_rad_s))
        yaw_torque_limit_nm = float(validated_hw_profile.get('yaw_torque_limit_nm', asset_yaw_t))
        yaw_speed_limit_rad_s = float(validated_hw_profile.get('yaw_speed_limit_rad_s', asset_ten_s))
        yaw_slew_rad_s = float(validated_hw_profile.get('yaw_slew_rad_s', yaw_speed_limit_rad_s))
        lim_vals = (
            servo_torque_limit_nm,
            servo_speed_limit_rad_s,
            servo_slew_rad_s,
            yaw_torque_limit_nm,
            yaw_speed_limit_rad_s,
            yaw_slew_rad_s,
        )
        if not all(math.isfinite(v) and v > 0.0 for v in lim_vals):
            raise ValueError(f'Invalid actuator limits in validated_hw_profile: {lim_vals!r}')
        if servo_slew_rad_s > servo_speed_limit_rad_s or yaw_slew_rad_s > yaw_speed_limit_rad_s:
            raise ValueError('Slew limit must not exceed speed limit in validated_hw_profile')
        profile_name = str(validated_hw_profile['profile_name']).strip()

    yaw_lim_deg = float(ckpt.get('yaw_action_limit_deg', 29.0))
    hw = dc_replace(
        HardwareConfig.v9_needle_clutch(tendon_pairing='independent_12d', terrain='soft_soil'),
        name='integrated_head_v2',
        tendon_pairing='independent_12d',
        servo_min_deg=26.0,
        servo_max_deg=154.0,
        servo_neutral_deg=90.0,
        servo_filter_tau_s=float(ckpt.get('servo_filter_tau_s', 0.045)),
        servo_slew_rad_s=servo_slew_rad_s,
        servo_speed_limit_rad_s=servo_speed_limit_rad_s,
        servo_torque_limit_nm=servo_torque_limit_nm,
        yaw_action_limit_deg=yaw_lim_deg,
        yaw_hard_limit_deg=35.0,
        yaw_filter_tau_s=float(ckpt.get('yaw_filter_tau_s', 0.050)),
        yaw_slew_rad_s=yaw_slew_rad_s,
        yaw_speed_limit_rad_s=yaw_speed_limit_rad_s,
        yaw_torque_limit_nm=yaw_torque_limit_nm,
        min_upright_cos=0.35,
    )
    safety = SafetyConfig.from_hardware(
        hw,
        servo_min_deg=26.0,
        servo_max_deg=154.0,
        servo_neutral_deg=90.0,
        yaw_hard_limit_deg=35.0,
        min_upright_cos=0.35,
        bus_timeout_s=0.08,
        hard_timeout_s=0.25,
        timeout_mode='hold_last_safe',
        neutral_ramp_rate_rad_s=1.2,
        estop_on_joint_limit=True,
        estop_on_tilt=True,
    )
    meta = DeployMetadata(
        model_type='autonomous_est',
        source_schema='serpworm_v2_pa12_6seg_track' if frame_size == 72 else 'serpworm_v2_pa12_6seg',
        frame_size=frame_size,
        history_len=history_len,
        action_size=action_size,
        est_size=est_size,
        risk_size=0,
        include_q_err=True,
        include_path_obs=False,
        tendon_pairing='independent_12d',
        action_mode=str(ckpt.get('action_mode', 'delta')),  # type: ignore[arg-type]
        delta_step_scale=float(ckpt.get('delta_step_scale', 0.45)),
        mean_bound=mean_bound,
        policy_dt_s=float(ckpt.get('policy_dt_s', 0.06)),
        sensor_dt_s=0.02,
        vx_max_mm_s=float(ckpt.get('vx_max_m_s', 0.25)) * 1000.0,
        wz_max_rad_s=float(ckpt.get('wz_max_rad_s', 0.32)),
        vx_scale_floor=0.05,
        dq_ema_alpha=0.35,
        frame_flip=(1.0, 1.0, 1.0),
        hardware=hw.to_dict(),
        source_checkpoint=str(ckpt_path),
    )
    report = export_model_to_swb(model, meta, out_path, safety_config=safety)
    report['checkpoint'] = str(ckpt_path)
    report['actuator_profile'] = profile_name
    return report


def read_swb_header(swb_path: str | Path, *, verify_crc: bool = True) -> dict[str, Any]:
    """Parse and optionally CRC32-verify a ``.swb`` binary model header."""
    raw = Path(swb_path).read_bytes()
    if len(raw) < SWB_FIXED_HEADER_SIZE + 4:
        raise ValueError(f'SWB file too short: {len(raw)} bytes')
    magic, version, flags, header_json_len, weights_offset, weights_len = struct.unpack(
        '<4sIIIQQ', raw[:SWB_FIXED_HEADER_SIZE]
    )
    if magic != SWB_MAGIC:
        raise ValueError(f'Invalid SWB magic: {magic!r} (expected {SWB_MAGIC!r})')
    if version != SWB_VERSION:
        raise ValueError(f'Unsupported SWB version: {version} (expected {SWB_VERSION})')
    expected_total = weights_offset + weights_len + 4
    if len(raw) != expected_total:
        raise ValueError(f'SWB length mismatch: file has {len(raw)} bytes, header implies {expected_total}')
    if SWB_FIXED_HEADER_SIZE + header_json_len > weights_offset:
        raise ValueError('SWB header_json overlaps weights_offset')

    stored_crc = struct.unpack('<I', raw[-4:])[0]
    computed_crc = zlib.crc32(raw[:-4]) & 0xFFFFFFFF
    if verify_crc and stored_crc != computed_crc:
        raise ValueError(f'SWB CRC32 mismatch: stored=0x{stored_crc:08X}, computed=0x{computed_crc:08X}')

    header = json.loads(raw[SWB_FIXED_HEADER_SIZE : SWB_FIXED_HEADER_SIZE + header_json_len].decode('utf-8'))
    return {
        'version': version,
        'flags': flags,
        'header_json_len': header_json_len,
        'weights_offset': weights_offset,
        'weights_len': weights_len,
        'crc32': stored_crc,
        'crc_ok': stored_crc == computed_crc,
        'file_bytes': len(raw),
        'meta': header,
    }


# ---------------------------------------------------------------------------
# Optional Zero-Dependency ctypes Bridge to serpworm_deploy_rs cdylib
# ---------------------------------------------------------------------------

def _crate_dir() -> Path:
    return Path(__file__).resolve().parents[3] / 'rust' / 'serpworm-deploy-rs'


def find_rust_cdylib() -> Path:
    """Locate compiled ``serpworm_deploy_rs`` shared library (release preferred)."""
    sys_name = platform.system().lower()
    if sys_name == 'windows':
        lib_name = 'serpworm_deploy_rs.dll'
    elif sys_name == 'darwin':
        lib_name = 'libserpworm_deploy_rs.dylib'
    else:
        lib_name = 'libserpworm_deploy_rs.so'

    root = _crate_dir() / 'target'
    for profile in ('release', 'debug'):
        cand = root / profile / lib_name
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f'Compiled {lib_name} not found under {root}. Build with: '
        f'cargo build --release --manifest-path "{_crate_dir() / "Cargo.toml"}"'
    )


def find_rust_cli_binary() -> Path:
    """Locate compiled ``serpworm-rt`` CLI binary (release preferred)."""
    exe = 'serpworm-rt.exe' if platform.system().lower() == 'windows' else 'serpworm-rt'
    root = _crate_dir() / 'target'
    for profile in ('release', 'debug'):
        cand = root / profile / exe
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f'Compiled {exe} not found under {root}. Build with: '
        f'cargo build --release --manifest-path "{_crate_dir() / "Cargo.toml"}"'
    )


class _SwModelInfoC(ctypes.Structure):
    _fields_ = [
        ('model_type_id', ctypes.c_uint32),  # 0=estnet, 1=flexwm, 2=temporal
        ('frame_size', ctypes.c_uint32),
        ('history_len', ctypes.c_uint32),
        ('action_size', ctypes.c_uint32),
        ('est_size', ctypes.c_uint32),
        ('risk_size', ctypes.c_uint32),
        ('plan_horizon', ctypes.c_uint32),
        ('steps_per_action', ctypes.c_uint32),
        ('vx_scale', ctypes.c_double),
        ('wz_scale', ctypes.c_double),
    ]


class _SwSensorC(ctypes.Structure):
    _fields_ = [
        ('servo_rad', ctypes.c_double * 10),
        ('yaw_rad', ctypes.c_double * 4),
        ('gyro_rad_s', ctypes.c_double * 3),
        ('proj_g', ctypes.c_double * 3),
        ('timestamp_s', ctypes.c_double),
        ('bus_ok', ctypes.c_uint8),
    ]


class _SwSafetyConfigC(ctypes.Structure):
    _fields_ = [
        ('yaw_hard_limit_deg', ctypes.c_double),
        ('servo_min_deg', ctypes.c_double),
        ('servo_max_deg', ctypes.c_double),
        ('servo_neutral_deg', ctypes.c_double),
        ('min_upright_cos', ctypes.c_double),
        ('bus_timeout_s', ctypes.c_double),
        ('hard_timeout_s', ctypes.c_double),
        ('timeout_mode', ctypes.c_uint32),  # 0=hold_last_safe, 1=soft_neutral_ramp
        ('neutral_ramp_rate_rad_s', ctypes.c_double),
        ('estop_on_joint_limit', ctypes.c_uint8),
        ('estop_on_tilt', ctypes.c_uint8),
        ('risk_damping_enabled', ctypes.c_uint8),
        ('risk_damping_threshold', ctypes.c_double),
        ('risk_damping_min_scale', ctypes.c_double),
    ]


class _SwPolicyStepOutC(ctypes.Structure):
    _fields_ = [
        ('raw_action', ctypes.c_double * 16),
        ('physical_action', ctypes.c_double * 16),
        ('servo_des_rad', ctypes.c_double * 10),
        ('yaw_des_rad', ctypes.c_double * 4),
        ('est_raw', ctypes.c_double * 8),
        ('risk_raw', ctypes.c_double * 4),
        ('action_len', ctypes.c_uint32),
        ('est_len', ctypes.c_uint32),
        ('risk_len', ctypes.c_uint32),
        ('latency_us', ctypes.c_double),
    ]


class _SwServoTickOutC(ctypes.Structure):
    _fields_ = [
        ('servo_cmd_rad', ctypes.c_double * 10),
        ('yaw_cmd_rad', ctypes.c_double * 4),
        ('ok', ctypes.c_uint8),
        ('estop_active', ctypes.c_uint8),
        ('mode', ctypes.c_uint8),  # 0=normal, 1=hold_last_safe, 2=soft_neutral_ramp
        ('faults', ctypes.c_uint32),
        ('upright_cos', ctypes.c_double),
        ('max_abs_yaw_deg', ctypes.c_double),
        ('sensor_age_s', ctypes.c_double),
        ('latency_us', ctypes.c_double),
    ]


class _SwBenchStatsC(ctypes.Structure):
    _fields_ = [
        ('iters', ctypes.c_uint32),
        ('min_us', ctypes.c_double),
        ('mean_us', ctypes.c_double),
        ('p50_us', ctypes.c_double),
        ('p95_us', ctypes.c_double),
        ('p99_us', ctypes.c_double),
        ('max_us', ctypes.c_double),
    ]


def _load_cdylib(lib_path: str | Path | None = None) -> ctypes.CDLL:
    path = find_rust_cdylib() if lib_path is None else Path(lib_path)
    lib = ctypes.CDLL(str(path))

    lib.sw_runtime_load.argtypes = [ctypes.c_char_p, ctypes.c_uint8, ctypes.c_uint8]
    lib.sw_runtime_load.restype = ctypes.c_void_p

    lib.sw_runtime_free.argtypes = [ctypes.c_void_p]
    lib.sw_runtime_free.restype = None

    lib.sw_runtime_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_SwModelInfoC)]
    lib.sw_runtime_info.restype = ctypes.c_int32

    lib.sw_runtime_set_safety.argtypes = [ctypes.c_void_p, ctypes.POINTER(_SwSafetyConfigC)]
    lib.sw_runtime_set_safety.restype = ctypes.c_int32

    lib.sw_runtime_infer.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.sw_runtime_infer.restype = ctypes.c_int32

    lib.sw_runtime_reset.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_SwSensorC),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.sw_runtime_reset.restype = ctypes.c_int32

    lib.sw_runtime_begin_policy_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint8,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_uint8,
        ctypes.c_int32,
        ctypes.c_uint8,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(_SwPolicyStepOutC),
    ]
    lib.sw_runtime_begin_policy_step.restype = ctypes.c_int32

    lib.sw_runtime_compute_servo_command.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_SwSensorC),
        ctypes.c_uint8,
        ctypes.c_double,
        ctypes.c_uint8,
        ctypes.c_double,
        ctypes.POINTER(_SwServoTickOutC),
    ]
    lib.sw_runtime_compute_servo_command.restype = ctypes.c_int32

    lib.sw_runtime_ingest_sensor.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_SwSensorC),
        ctypes.c_uint8,
    ]
    lib.sw_runtime_ingest_sensor.restype = ctypes.c_int32

    lib.sw_runtime_end_policy_step.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint8,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_uint8,
        ctypes.c_int32,
        ctypes.c_uint8,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.sw_runtime_end_policy_step.restype = ctypes.c_int32

    lib.sw_runtime_trigger_manual_estop.argtypes = [ctypes.c_void_p]
    lib.sw_runtime_trigger_manual_estop.restype = ctypes.c_int32

    lib.sw_runtime_clear_estop.argtypes = [ctypes.c_void_p]
    lib.sw_runtime_clear_estop.restype = ctypes.c_int32

    lib.sw_runtime_get_history.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
    ]
    lib.sw_runtime_get_history.restype = ctypes.c_int32

    lib.sw_runtime_get_targets.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.sw_runtime_get_targets.restype = ctypes.c_int32

    lib.sw_runtime_bench_us.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_SwBenchStatsC),
    ]
    lib.sw_runtime_bench_us.restype = ctypes.c_int32

    lib.sw_last_error.argtypes = [ctypes.c_char_p, ctypes.c_uint32]
    lib.sw_last_error.restype = ctypes.c_int32

    return lib


def _to_c_sensor(sensor: SensorReading) -> _SwSensorC:
    s = _SwSensorC()
    for i in range(10):
        s.servo_rad[i] = float(sensor.servo_rad[i])
    for i in range(4):
        s.yaw_rad[i] = float(sensor.yaw_rad[i])
    for i in range(3):
        s.gyro_rad_s[i] = float(sensor.gyro_rad_s[i])
        s.proj_g[i] = float(sensor.proj_g[i])
    s.timestamp_s = float(sensor.timestamp_s)
    s.bus_ok = 1 if sensor.bus_ok else 0
    return s


def _to_c_safety(cfg: SafetyConfig) -> _SwSafetyConfigC:
    c = _SwSafetyConfigC()
    c.yaw_hard_limit_deg = float(cfg.yaw_hard_limit_deg)
    c.servo_min_deg = float(cfg.servo_min_deg)
    c.servo_max_deg = float(cfg.servo_max_deg)
    c.servo_neutral_deg = float(cfg.servo_neutral_deg)
    c.min_upright_cos = float(cfg.min_upright_cos)
    c.bus_timeout_s = float(cfg.bus_timeout_s)
    c.hard_timeout_s = float(cfg.hard_timeout_s)
    c.timeout_mode = 0 if cfg.timeout_mode == 'hold_last_safe' else 1
    c.neutral_ramp_rate_rad_s = float(cfg.neutral_ramp_rate_rad_s)
    c.estop_on_joint_limit = 1 if cfg.estop_on_joint_limit else 0
    c.estop_on_tilt = 1 if cfg.estop_on_tilt else 0
    c.risk_damping_enabled = 1 if cfg.risk_damping_enabled else 0
    c.risk_damping_threshold = float(cfg.risk_damping_threshold)
    c.risk_damping_min_scale = float(cfg.risk_damping_min_scale)
    return c


class RustRuntimeBridge:
    """Direct ctypes wrapper around ``serpworm_deploy_rs`` for Python parity & HIL verification."""

    _MODE_NAMES = {0: 'normal', 1: 'hold_last_safe', 2: 'soft_neutral_ramp'}
    _MODEL_TYPES = {0: 'autonomous_est', 1: 'autonomous_flexwm', 2: 'unified_temporal'}

    def __init__(
        self,
        swb_path: str | Path,
        *,
        apply_frame_flip: bool = True,
        simulate_bus_delay: bool = False,
        safety_config: SafetyConfig | None = None,
        lib_path: str | Path | None = None,
    ):
        self._lib = _load_cdylib(lib_path)
        self._handle = self._lib.sw_runtime_load(
            str(swb_path).encode('utf-8'),
            1 if apply_frame_flip else 0,
            1 if simulate_bus_delay else 0,
        )
        if not self._handle:
            raise RuntimeError(f'Failed to load SWB runtime ({swb_path}): {self._get_last_error()}')

        info = _SwModelInfoC()
        self._check(self._lib.sw_runtime_info(self._handle, ctypes.byref(info)))
        self.model_type = self._MODEL_TYPES.get(int(info.model_type_id), 'unknown')
        self.frame_size = int(info.frame_size)
        self.history_len = int(info.history_len)
        self.action_size = int(info.action_size)
        self.est_size = int(info.est_size)
        self.risk_size = int(info.risk_size)
        self.plan_horizon = int(info.plan_horizon)
        self.steps_per_action = int(info.steps_per_action)
        self.vx_scale = float(info.vx_scale)
        self.wz_scale = float(info.wz_scale)

        if safety_config is not None:
            self.set_safety_config(safety_config)

    def _get_last_error(self) -> str:
        buf = ctypes.create_string_buffer(1024)
        n = self._lib.sw_last_error(buf, len(buf))
        return buf.value.decode('utf-8', errors='replace') if n > 0 else 'unknown error'

    def _check(self, rc: int) -> None:
        if rc != 0:
            raise RuntimeError(f'serpworm_deploy_rs FFI error (code={rc}): {self._get_last_error()}')

    def close(self) -> None:
        if getattr(self, '_handle', None):
            self._lib.sw_runtime_free(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> RustRuntimeBridge:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def set_safety_config(self, cfg: SafetyConfig) -> None:
        c_cfg = _to_c_safety(cfg)
        self._check(self._lib.sw_runtime_set_safety(self._handle, ctypes.byref(c_cfg)))

    def infer(self, obs_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Run stateless FP32 neural network inference on ``[H, F]`` or ``[1, H, F]`` array."""
        arr = np.ascontiguousarray(obs_seq, dtype=np.float32)
        if arr.ndim == 3:
            if arr.shape[0] != 1:
                raise ValueError(f'Expected batch size 1, got {arr.shape}')
            arr = arr[0]
        if arr.shape != (self.history_len, self.frame_size):
            raise ValueError(f'Expected obs shape {(self.history_len, self.frame_size)}, got {arr.shape}')

        out_act = np.zeros(self.action_size, dtype=np.float32)
        out_est = np.zeros(max(1, self.est_size), dtype=np.float32)
        out_risk = np.zeros(max(1, self.risk_size), dtype=np.float32)

        self._check(
            self._lib.sw_runtime_infer(
                self._handle,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                arr.size,
                out_act.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_est.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                out_risk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        )
        est_res = out_est[: self.est_size].copy() if self.est_size > 0 else None
        risk_res = out_risk[: self.risk_size].copy() if self.risk_size > 0 else None
        return out_act, est_res, risk_res

    def reset(
        self,
        initial_sensor: SensorReading,
        cmd: Sequence[float] = (0.0, 0.0, 0.0),
        mode_id: int = 2,
        path_obs: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        c_s = _to_c_sensor(initial_sensor)
        c_cmd = (ctypes.c_double * 3)(float(cmd[0]), float(cmd[1]), float(cmd[2]))
        if path_obs is None:
            c_path = (ctypes.c_double * 4)(0.0, 0.0, 0.0, 0.0)
        else:
            p = np.asarray(path_obs, dtype=np.float64).reshape(4)
            c_path = (ctypes.c_double * 4)(float(p[0]), float(p[1]), float(p[2]), float(p[3]))
        self._check(self._lib.sw_runtime_reset(self._handle, ctypes.byref(c_s), c_cmd, int(mode_id), c_path))
        return self.get_history()

    def begin_policy_step(
        self,
        cmd: Sequence[float] | np.ndarray | None = None,
        mode_id: int | None = None,
        path_obs: Sequence[float] | np.ndarray | None = None,
    ) -> PolicyStepResult:
        has_cmd = 1 if cmd is not None else 0
        c_cmd = (ctypes.c_double * 3)(*(float(x) for x in (cmd if cmd is not None else (0.0, 0.0, 0.0))))
        has_mode = 1 if mode_id is not None else 0
        c_mode = int(mode_id) if mode_id is not None else 0
        has_path = 1 if path_obs is not None else 0
        c_path = (ctypes.c_double * 4)(*(float(x) for x in (path_obs if path_obs is not None else (0.0, 0.0, 0.0, 0.0))))

        out = _SwPolicyStepOutC()
        self._check(
            self._lib.sw_runtime_begin_policy_step(
                self._handle,
                has_cmd,
                c_cmd,
                has_mode,
                c_mode,
                has_path,
                c_path,
                ctypes.byref(out),
            )
        )
        act_n = int(out.action_len)
        raw_act = np.array([out.raw_action[i] for i in range(act_n)], dtype=np.float64)
        phys_act = np.array([out.physical_action[i] for i in range(act_n)], dtype=np.float64)
        servo_des = np.array([out.servo_des_rad[i] for i in range(10)], dtype=np.float64)
        yaw_des = np.array([out.yaw_des_rad[i] for i in range(4)], dtype=np.float64)
        est_pred = (
            EstNetPrediction.from_raw([out.est_raw[i] for i in range(int(out.est_len))], self.vx_scale, self.wz_scale)
            if int(out.est_len) >= 7
            else None
        )
        risk_pred = (
            FlexWMRiskPrediction.from_raw([out.risk_raw[i] for i in range(int(out.risk_len))])
            if int(out.risk_len) >= 3
            else None
        )
        return PolicyStepResult(
            raw_action=raw_act,
            physical_action=phys_act,
            servo_des_rad=servo_des,
            yaw_des_rad=yaw_des,
            est_pred=est_pred,
            latency_ms=float(out.latency_us) * 1e-3,
            risk_pred=risk_pred,
        )

    def compute_servo_command(
        self,
        sensor: SensorReading,
        *,
        dt_s: float | None = None,
        now_s: float | None = None,
    ) -> ServoTickResult:
        c_s = _to_c_sensor(sensor)
        out = _SwServoTickOutC()
        self._check(
            self._lib.sw_runtime_compute_servo_command(
                self._handle,
                ctypes.byref(c_s),
                1 if dt_s is not None else 0,
                float(dt_s) if dt_s is not None else 0.0,
                1 if now_s is not None else 0,
                float(now_s) if now_s is not None else 0.0,
                ctypes.byref(out),
            )
        )
        servo_cmd = np.array([out.servo_cmd_rad[i] for i in range(10)], dtype=np.float64)
        yaw_cmd = np.array([out.yaw_cmd_rad[i] for i in range(4)], dtype=np.float64)
        status = SafetyStatus(
            ok=bool(out.ok),
            estop_active=bool(out.estop_active),
            faults=SafetyFault(int(out.faults)),
            reasons=(),
            upright_cos=float(out.upright_cos),
            max_abs_yaw_deg=float(out.max_abs_yaw_deg),
            sensor_age_s=float(out.sensor_age_s),
            mode=self._MODE_NAMES.get(int(out.mode), 'soft_neutral_ramp'),  # type: ignore[arg-type]
        )
        return ServoTickResult(
            servo_cmd_rad=servo_cmd,
            yaw_cmd_rad=yaw_cmd,
            safety=status,
            latency_ms=float(out.latency_us) * 1e-3,
        )

    def ingest_sensor(self, sensor: SensorReading, *, is_reset: bool = False) -> None:
        c_s = _to_c_sensor(sensor)
        self._check(self._lib.sw_runtime_ingest_sensor(self._handle, ctypes.byref(c_s), 1 if is_reset else 0))

    def end_policy_step(
        self,
        cmd: Sequence[float] | np.ndarray | None = None,
        mode_id: int | None = None,
        path_obs: Sequence[float] | np.ndarray | None = None,
    ) -> np.ndarray:
        has_cmd = 1 if cmd is not None else 0
        c_cmd = (ctypes.c_double * 3)(*(float(x) for x in (cmd if cmd is not None else (0.0, 0.0, 0.0))))
        has_mode = 1 if mode_id is not None else 0
        c_mode = int(mode_id) if mode_id is not None else 0
        has_path = 1 if path_obs is not None else 0
        c_path = (ctypes.c_double * 4)(*(float(x) for x in (path_obs if path_obs is not None else (0.0, 0.0, 0.0, 0.0))))
        self._check(
            self._lib.sw_runtime_end_policy_step(
                self._handle, has_cmd, c_cmd, has_mode, c_mode, has_path, c_path
            )
        )
        return self.get_history()

    def trigger_manual_estop(self) -> None:
        self._check(self._lib.sw_runtime_trigger_manual_estop(self._handle))

    def clear_estop(self) -> None:
        self._check(self._lib.sw_runtime_clear_estop(self._handle))

    def get_history(self) -> np.ndarray:
        buf = np.zeros((self.history_len, self.frame_size), dtype=np.float32)
        self._check(
            self._lib.sw_runtime_get_history(
                self._handle,
                buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                buf.size,
            )
        )
        return buf

    def get_targets(self) -> tuple[np.ndarray, np.ndarray]:
        s = np.zeros(10, dtype=np.float64)
        y = np.zeros(4, dtype=np.float64)
        self._check(
            self._lib.sw_runtime_get_targets(
                self._handle,
                s.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            )
        )
        return s, y

    def bench_us(self, iters: int = 2000, warmup: int = 200) -> dict[str, float]:
        stats = _SwBenchStatsC()
        self._check(self._lib.sw_runtime_bench_us(self._handle, int(iters), int(warmup), ctypes.byref(stats)))
        return {
            'iters': float(stats.iters),
            'min_us': float(stats.min_us),
            'mean_us': float(stats.mean_us),
            'p50_us': float(stats.p50_us),
            'p95_us': float(stats.p95_us),
            'p99_us': float(stats.p99_us),
            'max_us': float(stats.max_us),
        }


def _cli_main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Export a SerpWorm .pt checkpoint to SWB1 binary (.swb).')
    parser.add_argument('checkpoint', type=str, help='Path to .pt checkpoint')
    parser.add_argument('output', type=str, help='Destination .swb file path')
    parser.add_argument('--device', type=str, default='cpu')
    args = parser.parse_args(argv)
    report = export_checkpoint_to_swb(args.checkpoint, args.output, device=args.device)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    _cli_main()
