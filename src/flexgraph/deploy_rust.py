"""Universal Zero-Dependency Pure-Rust Onboard Runtime Exporter & ctypes Bridge (`flexgraph.deploy_rust`).

Exports arbitrary-DoF ``FastGpuPPO`` / ``AsymmetricActorCritic`` (or generic PyTorch MLP)
policies — including ``unitree_go2`` (12-DoF), ``unitree_g1`` (23-DoF), ``franka_panda`` (8-DoF),
and custom morphologies — into compact, 64-byte-aligned, IEEE CRC32-verified ``SWB1`` binaries
(``model_type="mlp_actor"``) executable with zero external dependencies by ``serpworm-deploy-rs``.

``RustMlpPolicyRuntime``, ``find_deploy_rust_lib``, and ``benchmark_rust_swb`` have zero PyTorch
import requirements at runtime (pure ``ctypes`` + ``numpy`` + standard library).
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
from enum import IntFlag
import json
import math
from pathlib import Path
import platform
import socket
import struct
import subprocess
import time
from typing import Any, Mapping, Sequence
import zlib

import numpy as np

__all__ = [
    'SWB_MAGIC',
    'SWB_VERSION',
    'MAX_MLP_OBS_DIM',
    'MAX_MLP_ACT_DIM',
    'GenericSafetyFault',
    'GenericSafetyConfig',
    'GenericSafetyStatus',
    'MlpStepResult',
    'find_deploy_rust_lib',
    'find_deploy_rust_cli',
    'read_swb_header',
    'export_fast_ppo_to_swb',
    'export_robot_preset_to_swb',
    'ROBOT_CHECKPOINT_DEFAULTS',
    'RustMlpPolicyRuntime',
    'RustHilUdpServer',
    'RustHilUdpClient',
    'HilUdpReply',
    'benchmark_rust_swb',
    'run_rust_mujoco_hil',
    'find_fg_cli',
]

SWB_MAGIC = b'SWB1'
SWB_VERSION = 1
SWB_FIXED_HEADER_SIZE = 32
SWB_HEADER_ALIGNMENT = 64
SWB_TENSOR_ALIGNMENT = 16

MAX_MLP_OBS_DIM = 1024
MAX_MLP_ACT_DIM = 64


# ---------------------------------------------------------------------------
# Safety Configuration & Result Types (Mirror Rust `safety.rs` Bit-for-Bit)
# ---------------------------------------------------------------------------
class GenericSafetyFault(IntFlag):
    """Bitmask of active N-DoF safety watchdog conditions (matches Rust `safety_fault`)."""

    NONE = 0
    JOINT_LIMIT = 1 << 0
    TILT = 1 << 1
    BUS_TIMEOUT = 1 << 2
    NONFINITE = 1 << 3
    MANUAL_ESTOP = 1 << 4
    COMMAND_CLAMPED = 1 << 5
    VEL_LIMIT = 1 << 6
    TORQUE_CLAMPED = 1 << 7


@dataclass
class GenericSafetyConfig:
    """Per-joint limits, PD gains, torque caps, and watchdog settings for N-DoF robots."""

    q_min: list[float] | float = -math.pi
    q_max: list[float] | float = math.pi
    qd_max: list[float] | float = 0.0
    kp: list[float] | float = 25.0
    kd: list[float] | float = 0.5
    tau_max: list[float] | float = 40.0
    omega_max: list[float] | float = 0.0
    min_upright_cos: float = 0.50
    bus_timeout_s: float = 0.08
    hard_timeout_s: float = 0.25
    timeout_mode: str = 'soft_neutral_ramp'  # 'hold_last_safe' | 'soft_neutral_ramp'
    neutral_ramp_rate_rad_s: float = 2.0
    estop_on_joint_limit: bool = True
    estop_on_tilt: bool = True
    estop_on_vel_limit: bool = False
    clamp_q_target: bool = True

    def to_contract(self, act_dim: int, q_default: Sequence[float]) -> dict[str, Any]:
        return {
            'q_default': _expand_dof_list(q_default, act_dim, 'q_default'),
            'q_min': _expand_dof_list(self.q_min, act_dim, 'q_min'),
            'q_max': _expand_dof_list(self.q_max, act_dim, 'q_max'),
            'qd_max': _expand_dof_list(self.qd_max, act_dim, 'qd_max'),
            'kp': _expand_dof_list(self.kp, act_dim, 'kp'),
            'kd': _expand_dof_list(self.kd, act_dim, 'kd'),
            'tau_max': _expand_dof_list(self.tau_max, act_dim, 'tau_max'),
            'omega_max': _expand_dof_list(self.omega_max, act_dim, 'omega_max'),
            'min_upright_cos': float(self.min_upright_cos),
            'bus_timeout_s': float(self.bus_timeout_s),
            'hard_timeout_s': float(self.hard_timeout_s),
            'timeout_mode': str(self.timeout_mode),
            'neutral_ramp_rate_rad_s': float(self.neutral_ramp_rate_rad_s),
            'estop_on_joint_limit': bool(self.estop_on_joint_limit),
            'estop_on_tilt': bool(self.estop_on_tilt),
            'estop_on_vel_limit': bool(self.estop_on_vel_limit),
            'clamp_q_target': bool(self.clamp_q_target),
        }


@dataclass(frozen=True)
class GenericSafetyStatus:
    """Output status returned by ``GenericSafetyGuard`` on every guarded tick."""

    ok: bool
    estop_active: bool
    faults: GenericSafetyFault
    upright_cos: float
    max_joint_excess_rad: float
    sensor_age_s: float
    mode: str  # 'normal' | 'hold_last_safe' | 'soft_neutral_ramp'


@dataclass(frozen=True)
class MlpStepResult:
    """Result of one zero-allocation guarded Rust MLP inference + safety + PD step."""

    raw_action: np.ndarray       # float64 [act_dim]
    clamped_action: np.ndarray   # float64 [act_dim]
    q_target: np.ndarray         # float64 [act_dim]
    tau_cmd: np.ndarray          # float64 [act_dim]
    safety: GenericSafetyStatus
    latency_us: float


# ---------------------------------------------------------------------------
# Artifact & Library Discovery
# ---------------------------------------------------------------------------
def _crate_dir() -> Path:
    return Path(__file__).resolve().parents[2] / 'rust' / 'serpworm-deploy-rs'


def find_deploy_rust_lib() -> Path:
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


def find_deploy_rust_cli() -> Path:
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


def _align_up(n: int, align: int) -> int:
    return (n + align - 1) & ~(align - 1)


def _expand_dof_list(val: float | Sequence[float] | np.ndarray, n: int, name: str) -> list[float]:
    if isinstance(val, (int, float, np.floating, np.integer)):
        return [float(val)] * n
    arr = [float(x) for x in val]
    if len(arr) != n:
        raise ValueError(f'{name} length ({len(arr)}) != act_dim ({n})')
    return arr


def read_swb_header(swb_path: str | Path, *, verify_crc: bool = True) -> dict[str, Any]:
    """Parse and optionally IEEE CRC32-verify any ``SWB1`` binary model header."""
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
# Robot Kinematic & Safety Default Extraction (Lazy, Zero-CUDA)
# ---------------------------------------------------------------------------
def _infer_robot_defaults(robot_name: str, act_dim: int) -> tuple[list[float], GenericSafetyConfig]:
    """Extract authentic joint defaults, limits, and PD gains for built-in robots when matching ``act_dim``."""
    rname = str(robot_name).strip().lower()
    tree = None
    try:
        from flexgraph.featherstone import build_go2_rigid_quadruped_graph, compile_articulation_tree

        if rname in ('unitree_go2', 'go2', 'go2_rigid'):
            tree = compile_articulation_tree(build_go2_rigid_quadruped_graph())
        else:
            from flexgraph.assets_zoo import ZOO_ROBOTS, load_zoo_robot

            if rname in ZOO_ROBOTS:
                bundle = load_zoo_robot(rname)
                tree = compile_articulation_tree(bundle.graph)
    except Exception:
        tree = None

    if tree is not None and int(tree.n_act) == act_dim:
        q_def: list[float] = []
        q_min: list[float] = []
        q_max: list[float] = []
        kp: list[float] = []
        kd: list[float] = []
        tau_max: list[float] = []
        omega_max: list[float] = []
        for a in range(act_dim):
            b = int(tree.body_of_act[a])
            q_off = int(tree.q_offset[b])
            q_def.append(float(tree.q_default[q_off]))
            if bool(tree.has_limits[b]):
                q_min.append(float(tree.q_min[b]))
                q_max.append(float(tree.q_max[b]))
            else:
                q_min.append(-math.pi)
                q_max.append(math.pi)
            kp.append(float(tree.kp[b]))
            kd.append(float(tree.kd[b]))
            tau_max.append(float(tree.tau_max[b]))
            omega_max.append(float(tree.omega_max[b]))
        is_floating = bool(getattr(tree, 'has_floating_root', getattr(tree, 'is_floating', True)))
        return q_def, GenericSafetyConfig(
            q_min=q_min,
            q_max=q_max,
            qd_max=0.0,
            kp=kp,
            kd=kd,
            tau_max=tau_max,
            omega_max=omega_max,
            min_upright_cos=0.50,
            bus_timeout_s=0.08,
            hard_timeout_s=0.25,
            timeout_mode='soft_neutral_ramp',
            neutral_ramp_rate_rad_s=2.0,
            estop_on_joint_limit=True,
            estop_on_tilt=is_floating,
            estop_on_vel_limit=False,
            clamp_q_target=True,
        )

    # Generic fallback for arbitrary synthetic or user-defined morphologies
    return [0.0] * act_dim, GenericSafetyConfig(
        q_min=-math.pi,
        q_max=math.pi,
        qd_max=0.0,
        kp=25.0,
        kd=0.5,
        tau_max=40.0,
        omega_max=0.0,
        min_upright_cos=0.50,
        bus_timeout_s=0.08,
        hard_timeout_s=0.25,
        timeout_mode='soft_neutral_ramp',
        neutral_ramp_rate_rad_s=2.0,
        estop_on_joint_limit=True,
        estop_on_tilt=(rname not in ('franka_panda', 'franka', 'allegro_hand')),
        estop_on_vel_limit=False,
        clamp_q_target=True,
    )


# ---------------------------------------------------------------------------
# Universal FastGpuPPO / AsymmetricActorCritic / MLP -> SWB1 Exporter
# ---------------------------------------------------------------------------
def _np_f32_le(arr_like: Any) -> tuple[list[int], bytes]:
    if hasattr(arr_like, 'detach'):
        arr = np.ascontiguousarray(arr_like.detach().cpu().float().numpy(), dtype='<f4')
    else:
        arr = np.ascontiguousarray(np.asarray(arr_like, dtype=np.float32), dtype='<f4')
    return [int(d) for d in arr.shape], arr.tobytes()


def _extract_actor_spec_from_module(
    model: Any,
    *,
    activation_override: str | None,
    normalize_obs_override: bool | None,
    obs_clip_override: float | None,
    output_tanh_override: bool | None,
) -> dict[str, Any]:
    import torch
    from torch import nn

    if hasattr(model, 'model') and isinstance(model.model, nn.Module):
        model = model.model
    if not isinstance(model, nn.Module):
        raise TypeError(f'Unsupported model object for SWB export: {type(model).__name__}')

    actor_seq = model.actor if hasattr(model, 'actor') and isinstance(model.actor, nn.Sequential) else model
    if not isinstance(actor_seq, nn.Sequential):
        raise TypeError(f'Expected AsymmetricActorCritic or nn.Sequential actor, got {type(actor_seq).__name__}')

    linears: list[nn.Linear] = []
    detected_act: str | None = None
    elu_alpha = 1.0
    trailing_tanh = False

    mods = list(actor_seq.children())
    last_linear_idx = -1
    for idx, m in enumerate(mods):
        if isinstance(m, nn.Linear):
            linears.append(m)
            last_linear_idx = idx
        elif isinstance(m, nn.ELU):
            if detected_act is None:
                detected_act = 'elu'
                elu_alpha = float(m.alpha)
        elif isinstance(m, nn.SiLU):
            if detected_act is None:
                detected_act = 'silu'
        elif isinstance(m, nn.ReLU):
            if detected_act is None:
                detected_act = 'relu'
        elif isinstance(m, nn.Tanh):
            if idx > last_linear_idx and last_linear_idx >= 0 and idx == len(mods) - 1:
                trailing_tanh = True
            elif detected_act is None:
                detected_act = 'tanh'

    if not linears:
        raise ValueError('No nn.Linear layers found in actor network')

    obs_dim = int(linears[0].in_features)
    layer_dims = [int(lin.out_features) for lin in linears]
    act_dim = layer_dims[-1]

    # Validate contiguous layer shapes
    prev = obs_dim
    for i, lin in enumerate(linears):
        if int(lin.in_features) != prev:
            raise ValueError(f'Actor linear layer {i} expects in_features={lin.in_features}, previous was {prev}')
        if lin.bias is None:
            raise ValueError(f'Actor linear layer {i} must have a bias term')
        prev = int(lin.out_features)

    # Extract optional FastRunningNorm
    has_norm = hasattr(model, 'obs_norm') and bool(getattr(model, 'normalize_obs', True))
    normalize_obs = has_norm if normalize_obs_override is None else bool(normalize_obs_override)
    obs_mean = None
    obs_inv_std = None
    obs_clip = 10.0
    if normalize_obs:
        if not hasattr(model, 'obs_norm'):
            raise ValueError('normalize_obs=True requested but model has no obs_norm module')
        norm = model.obs_norm
        obs_mean = norm.mean.detach().cpu().to(dtype=torch.float32)
        if hasattr(norm, 'inv_std'):
            obs_inv_std = norm.inv_std.detach().cpu().to(dtype=torch.float32)
        elif hasattr(norm, 'var'):
            min_v = float(getattr(norm, 'min_var', 1e-8))
            obs_inv_std = norm.var.detach().cpu().clamp_min(min_v).rsqrt().to(dtype=torch.float32)
        else:
            raise ValueError('obs_norm missing inv_std/var buffer')
        obs_clip = float(getattr(norm, 'clip', 10.0))

    if obs_clip_override is not None:
        obs_clip = float(obs_clip_override)

    weights = [(lin.weight.detach().cpu(), lin.bias.detach().cpu()) for lin in linears]
    return {
        'source_schema': 'flexgraph_fast_ppo_v1',
        'obs_dim': obs_dim,
        'act_dim': act_dim,
        'layer_dims': layer_dims,
        'activation': (activation_override or detected_act or 'elu').lower(),
        'elu_alpha': elu_alpha,
        'normalize_obs': normalize_obs,
        'obs_mean': obs_mean,
        'obs_inv_std': obs_inv_std,
        'obs_clip': obs_clip,
        'output_tanh': trailing_tanh if output_tanh_override is None else bool(output_tanh_override),
        'weights': weights,
    }


def _extract_actor_spec_from_ckpt(
    ckpt_path: Path,
    *,
    device: str,
    activation_override: str | None,
    normalize_obs_override: bool | None,
    obs_clip_override: float | None,
    output_tanh_override: bool | None,
) -> dict[str, Any]:
    import torch

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if not isinstance(ckpt, Mapping):
        raise ValueError(f'Checkpoint {ckpt_path} did not deserialize to a mapping')

    cfg = ckpt.get('cfg', {}) if isinstance(ckpt.get('cfg', {}), Mapping) else {}
    sd = ckpt.get('model', ckpt)
    if not isinstance(sd, Mapping):
        raise ValueError(f'Checkpoint {ckpt_path} missing model state_dict')

    # Collect actor linear layers ordered by sequential index
    indexed: list[tuple[int, Any, Any]] = []
    for key, val in sd.items():
        if key.startswith('actor.') and key.endswith('.weight'):
            parts = key.split('.')
            if len(parts) == 3 and parts[1].isdigit():
                idx = int(parts[1])
                bkey = f'actor.{idx}.bias'
                if bkey not in sd:
                    raise ValueError(f'Missing bias tensor {bkey} in {ckpt_path}')
                indexed.append((idx, val, sd[bkey]))
    if not indexed:
        raise ValueError(f'No actor.<idx>.weight tensors found in checkpoint {ckpt_path}')
    indexed.sort(key=lambda item: item[0])

    obs_dim = int(indexed[0][1].shape[1])
    layer_dims = [int(w.shape[0]) for _, w, _ in indexed]
    act_dim = layer_dims[-1]

    prev = obs_dim
    for i, (_, w, b) in enumerate(indexed):
        if int(w.shape[1]) != prev or int(b.shape[0]) != int(w.shape[0]):
            raise ValueError(f'Inconsistent actor layer {i} shapes: weight={tuple(w.shape)}, bias={tuple(b.shape)}')
        prev = int(w.shape[0])

    has_norm_keys = ('obs_norm.mean' in sd) and (('obs_norm.inv_std' in sd) or ('obs_norm.var' in sd))
    cfg_norm = bool(cfg.get('normalize_obs', has_norm_keys))
    normalize_obs = (cfg_norm and has_norm_keys) if normalize_obs_override is None else bool(normalize_obs_override)

    obs_mean = None
    obs_inv_std = None
    if normalize_obs:
        if not has_norm_keys:
            raise ValueError(f'normalize_obs=True but obs_norm tensors missing in {ckpt_path}')
        obs_mean = sd['obs_norm.mean'].detach().cpu().to(dtype=torch.float32)
        if 'obs_norm.inv_std' in sd:
            obs_inv_std = sd['obs_norm.inv_std'].detach().cpu().to(dtype=torch.float32)
        else:
            obs_inv_std = sd['obs_norm.var'].detach().cpu().clamp_min(1e-3).rsqrt().to(dtype=torch.float32)

    obs_clip = float(obs_clip_override if obs_clip_override is not None else cfg.get('obs_clip', 10.0))
    activation = str(activation_override or cfg.get('activation', 'elu')).lower()
    output_tanh = bool(output_tanh_override) if output_tanh_override is not None else bool(cfg.get('output_tanh', False))

    return {
        'source_schema': str(ckpt.get('schema', 'flexgraph_fast_ppo_v1')),
        'obs_dim': obs_dim,
        'act_dim': act_dim,
        'layer_dims': layer_dims,
        'activation': activation,
        'elu_alpha': float(cfg.get('elu_alpha', 1.0)),
        'normalize_obs': normalize_obs,
        'obs_mean': obs_mean,
        'obs_inv_std': obs_inv_std,
        'obs_clip': obs_clip,
        'output_tanh': output_tanh,
        'weights': [(w.detach().cpu(), b.detach().cpu()) for _, w, b in indexed],
    }


def export_fast_ppo_to_swb(
    ckpt_or_model: str | Path | Any,
    out_path: str | Path,
    *,
    robot_name: str = 'unitree_go2',
    q_default: Sequence[float] | np.ndarray | None = None,
    action_scale: float | Sequence[float] = 0.25,
    safety_cfg: GenericSafetyConfig | Mapping[str, Any] | None = None,
    action_clip: float = 5.0,
    output_tanh: bool | None = None,
    activation: str | None = None,
    normalize_obs: bool | None = None,
    obs_clip: float | None = None,
    policy_dt_s: float = 0.02,
    sensor_dt_s: float = 0.005,
    device: str = 'cpu',
) -> dict[str, Any]:
    """Export any ``FastGpuPPO`` / ``AsymmetricActorCritic`` checkpoint or module to a compact ``.swb`` binary."""
    ckpt_str: str | None = None
    if isinstance(ckpt_or_model, (str, Path)):
        ckpt_path = Path(ckpt_or_model)
        ckpt_str = str(ckpt_path)
        spec = _extract_actor_spec_from_ckpt(
            ckpt_path,
            device=device,
            activation_override=activation,
            normalize_obs_override=normalize_obs,
            obs_clip_override=obs_clip,
            output_tanh_override=output_tanh,
        )
    else:
        spec = _extract_actor_spec_from_module(
            ckpt_or_model,
            activation_override=activation,
            normalize_obs_override=normalize_obs,
            obs_clip_override=obs_clip,
            output_tanh_override=output_tanh,
        )

    obs_dim = int(spec['obs_dim'])
    act_dim = int(spec['act_dim'])
    layer_dims = [int(d) for d in spec['layer_dims']]
    if obs_dim <= 0 or obs_dim > MAX_MLP_OBS_DIM:
        raise ValueError(f'obs_dim {obs_dim} out of range [1, {MAX_MLP_OBS_DIM}]')
    if act_dim <= 0 or act_dim > MAX_MLP_ACT_DIM:
        raise ValueError(f'act_dim {act_dim} out of range [1, {MAX_MLP_ACT_DIM}]')

    auto_q_def, auto_safety = _infer_robot_defaults(robot_name, act_dim)
    q_def_list = (
        auto_q_def
        if q_default is None
        else _expand_dof_list(q_default, act_dim, 'q_default')
    )
    act_scale_list = _expand_dof_list(action_scale, act_dim, 'action_scale')

    if safety_cfg is None:
        safety_contract = auto_safety.to_contract(act_dim, q_def_list)
    elif isinstance(safety_cfg, GenericSafetyConfig):
        safety_contract = safety_cfg.to_contract(act_dim, q_def_list)
    elif isinstance(safety_cfg, Mapping):
        base_contract = auto_safety.to_contract(act_dim, q_def_list)
        for k, v in safety_cfg.items():
            if k in ('q_default', 'q_min', 'q_max', 'qd_max', 'kp', 'kd', 'tau_max', 'omega_max'):
                base_contract[k] = _expand_dof_list(v, act_dim, k)
            else:
                base_contract[k] = v
        safety_contract = base_contract
    else:
        raise TypeError(f'Unsupported safety_cfg type: {type(safety_cfg).__name__}')

    # Assemble ordered tensor list
    all_tensors: list[tuple[str, Any]] = []
    if spec['normalize_obs']:
        all_tensors.append(('obs_mean', spec['obs_mean']))
        all_tensors.append(('obs_inv_std', spec['obs_inv_std']))
    for idx, (w, b) in enumerate(spec['weights']):
        all_tensors.append((f'mlp.{idx}.weight', w))
        all_tensors.append((f'mlp.{idx}.bias', b))

    # Pack 16-byte aligned FP32 weight blob
    blob_parts: list[bytes] = []
    tensor_manifest: list[dict[str, Any]] = []
    cur_offset = 0
    total_params = 0
    for name, tensor in all_tensors:
        aligned_off = _align_up(cur_offset, SWB_TENSOR_ALIGNMENT)
        if aligned_off > cur_offset:
            blob_parts.append(b'\x00' * (aligned_off - cur_offset))
            cur_offset = aligned_off
        shape, raw = _np_f32_le(tensor)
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

    weights_blob = b''.join(blob_parts)
    weights_len = len(weights_blob)

    header_obj: dict[str, Any] = {
        'format': 'serpworm_swb_v1',
        'model_type': 'mlp_actor',
        'source_schema': str(spec['source_schema']),
        'robot_name': str(robot_name),
        'obs_dim': obs_dim,
        'frame_size': obs_dim,
        'history_len': 1,
        'act_dim': act_dim,
        'action_size': act_dim,
        'obs_clip': float(spec['obs_clip']),
        'policy_dt_s': float(policy_dt_s),
        'sensor_dt_s': float(sensor_dt_s),
        'arch': {
            'arch': 'mlp_actor',
            'activation': str(spec['activation']),
            'elu_alpha': float(spec['elu_alpha']),
            'hidden_dims': layer_dims[:-1],
            'layer_dims': layer_dims,
            'normalize_obs': bool(spec['normalize_obs']),
            'output_tanh': bool(spec['output_tanh']),
            'action_clip': float(action_clip),
            'action_scale': act_scale_list,
            'q_default': q_def_list,
            'kp': safety_contract['kp'],
            'kd': safety_contract['kd'],
            'tau_max': safety_contract['tau_max'],
            'omega_max': safety_contract['omega_max'],
        },
        'generic_safety': safety_contract,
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

    report: dict[str, Any] = {
        'swb_path': str(out),
        'model_type': 'mlp_actor',
        'robot_name': str(robot_name),
        'obs_dim': obs_dim,
        'act_dim': act_dim,
        'layer_dims': layer_dims,
        'activation': str(spec['activation']),
        'normalize_obs': bool(spec['normalize_obs']),
        'output_tanh': bool(spec['output_tanh']),
        'num_tensors': len(tensor_manifest),
        'num_params': total_params,
        'header_json_bytes': header_json_len,
        'weights_bytes': weights_len,
        'file_bytes': len(full_bytes),
        'crc32': crc32,
    }
    if ckpt_str is not None:
        report['checkpoint'] = ckpt_str
    return report


# ---------------------------------------------------------------------------
# Zero-Dependency ctypes Bridge (`serpworm_deploy_rs.dll` / `.so` / `.dylib`)
# ---------------------------------------------------------------------------
class _SwMlpInfoC(ctypes.Structure):
    _fields_ = [
        ('obs_dim', ctypes.c_uint32),
        ('act_dim', ctypes.c_uint32),
        ('num_layers', ctypes.c_uint32),
        ('activation_id', ctypes.c_uint32),
        ('normalize_obs', ctypes.c_uint8),
        ('output_tanh', ctypes.c_uint8),
        ('_pad', ctypes.c_uint8 * 2),
        ('total_params', ctypes.c_uint32),
        ('file_bytes', ctypes.c_uint32),
        ('crc32', ctypes.c_uint32),
        ('action_clip', ctypes.c_double),
        ('policy_dt_s', ctypes.c_double),
        ('sensor_dt_s', ctypes.c_double),
        ('action_scale', ctypes.c_double * MAX_MLP_ACT_DIM),
        ('q_default', ctypes.c_double * MAX_MLP_ACT_DIM),
        ('robot_name', ctypes.c_char * 64),
    ]


class _SwMlpStepOutC(ctypes.Structure):
    _fields_ = [
        ('raw_action', ctypes.c_double * MAX_MLP_ACT_DIM),
        ('clamped_action', ctypes.c_double * MAX_MLP_ACT_DIM),
        ('q_target', ctypes.c_double * MAX_MLP_ACT_DIM),
        ('tau_cmd', ctypes.c_double * MAX_MLP_ACT_DIM),
        ('act_len', ctypes.c_uint32),
        ('faults', ctypes.c_uint32),
        ('ok', ctypes.c_uint8),
        ('estop_active', ctypes.c_uint8),
        ('mode', ctypes.c_uint8),
        ('_pad', ctypes.c_uint8 * 5),
        ('upright_cos', ctypes.c_double),
        ('max_joint_excess_rad', ctypes.c_double),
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


class _SwBenchStatsV2C(ctypes.Structure):
    _fields_ = [
        ('iters', ctypes.c_uint32),
        ('min_us', ctypes.c_double),
        ('mean_us', ctypes.c_double),
        ('p50_us', ctypes.c_double),
        ('p95_us', ctypes.c_double),
        ('p99_us', ctypes.c_double),
        ('p99_9_us', ctypes.c_double),
        ('max_us', ctypes.c_double),
    ]


class _SwHilUdpStatsC(ctypes.Structure):
    _fields_ = [
        ('packets_rx', ctypes.c_uint64),
        ('packets_tx', ctypes.c_uint64),
        ('crc_errors', ctypes.c_uint64),
        ('malformed_packets', ctypes.c_uint64),
        ('seq_gaps', ctypes.c_uint64),
        ('watchdog_faults', ctypes.c_uint64),
        ('min_proc_us', ctypes.c_double),
        ('mean_proc_us', ctypes.c_double),
        ('p50_proc_us', ctypes.c_double),
        ('p99_proc_us', ctypes.c_double),
        ('max_proc_us', ctypes.c_double),
    ]


_CDLL_CACHE: dict[str, ctypes.CDLL] = {}


def _load_mlp_cdylib(lib_path: str | Path | None = None) -> ctypes.CDLL:
    path = find_deploy_rust_lib() if lib_path is None else Path(lib_path)
    key = str(path.resolve())
    cached = _CDLL_CACHE.get(key)
    if cached is not None:
        return cached

    lib = ctypes.CDLL(key)

    lib.sw_last_error.argtypes = [ctypes.c_char_p, ctypes.c_uint32]
    lib.sw_last_error.restype = ctypes.c_int32

    lib.sw_mlp_load.argtypes = [ctypes.c_char_p]
    lib.sw_mlp_load.restype = ctypes.c_void_p

    lib.sw_mlp_free.argtypes = [ctypes.c_void_p]
    lib.sw_mlp_free.restype = None

    lib.sw_mlp_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_SwMlpInfoC)]
    lib.sw_mlp_info.restype = ctypes.c_int32

    lib.sw_mlp_reset.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_uint32,
        ctypes.c_uint8,
        ctypes.c_double,
    ]
    lib.sw_mlp_reset.restype = ctypes.c_int32

    lib.sw_mlp_infer.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
    ]
    lib.sw_mlp_infer.restype = ctypes.c_int32

    lib.sw_mlp_step_guarded.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_uint32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_uint8,
        ctypes.c_double,
        ctypes.c_uint8,
        ctypes.c_double,
        ctypes.c_uint8,
        ctypes.POINTER(_SwMlpStepOutC),
    ]
    lib.sw_mlp_step_guarded.restype = ctypes.c_int32

    lib.sw_mlp_trigger_manual_estop.argtypes = [ctypes.c_void_p]
    lib.sw_mlp_trigger_manual_estop.restype = ctypes.c_int32

    lib.sw_mlp_clear_estop.argtypes = [ctypes.c_void_p]
    lib.sw_mlp_clear_estop.restype = ctypes.c_int32

    lib.sw_mlp_bench_us.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_SwBenchStatsC),
    ]
    lib.sw_mlp_bench_us.restype = ctypes.c_int32

    if hasattr(lib, 'sw_mlp_bench_v2_us'):
        lib.sw_mlp_bench_v2_us.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(_SwBenchStatsV2C),
        ]
        lib.sw_mlp_bench_v2_us.restype = ctypes.c_int32

    if hasattr(lib, 'sw_hil_udp_start'):
        lib.sw_hil_udp_start.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        lib.sw_hil_udp_start.restype = ctypes.c_void_p
        lib.sw_hil_udp_port.argtypes = [ctypes.c_void_p]
        lib.sw_hil_udp_port.restype = ctypes.c_uint16
        lib.sw_hil_udp_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_SwHilUdpStatsC)]
        lib.sw_hil_udp_stats.restype = ctypes.c_int32
        lib.sw_hil_udp_stop.argtypes = [ctypes.c_void_p]
        lib.sw_hil_udp_stop.restype = None

    _CDLL_CACHE[key] = lib
    return lib


class RustMlpPolicyRuntime:
    """Zero-dependency pure-Rust onboard MLP inference & N-DoF watchdog runtime over ``ctypes``."""

    _ACTIVATION_NAMES = {0: 'elu', 1: 'silu', 2: 'tanh', 3: 'relu', 4: 'identity'}
    _MODE_NAMES = {0: 'normal', 1: 'hold_last_safe', 2: 'soft_neutral_ramp'}

    def __init__(self, swb_path: str | Path, *, lib_path: str | Path | None = None) -> None:
        self._lib = _load_mlp_cdylib(lib_path)
        self.swb_path = Path(swb_path)
        self._handle = self._lib.sw_mlp_load(str(self.swb_path).encode('utf-8'))
        if not self._handle:
            raise RuntimeError(f'Failed to load MLP SWB runtime ({swb_path}): {self._get_last_error()}')

        info = _SwMlpInfoC()
        self._check(self._lib.sw_mlp_info(self._handle, ctypes.byref(info)))
        self.obs_dim = int(info.obs_dim)
        self.act_dim = int(info.act_dim)
        self.num_layers = int(info.num_layers)
        self.activation = self._ACTIVATION_NAMES.get(int(info.activation_id), 'unknown')
        self.normalize_obs = bool(info.normalize_obs)
        self.output_tanh = bool(info.output_tanh)
        self.total_params = int(info.total_params)
        self.file_bytes = int(info.file_bytes)
        self.crc32 = int(info.crc32)
        self.action_clip = float(info.action_clip)
        self.policy_dt_s = float(info.policy_dt_s)
        self.sensor_dt_s = float(info.sensor_dt_s)
        self.action_scale = np.array([info.action_scale[i] for i in range(self.act_dim)], dtype=np.float64)
        self.q_default = np.array([info.q_default[i] for i in range(self.act_dim)], dtype=np.float64)
        self.robot_name = bytes(info.robot_name).split(b'\x00', 1)[0].decode('utf-8', errors='replace')

        # Reusable output scratch for zero-allocation hot loop
        self._out_act_buf = np.zeros(self.act_dim, dtype=np.float32)
        self._step_out_c = _SwMlpStepOutC()

    def _get_last_error(self) -> str:
        buf = ctypes.create_string_buffer(1024)
        n = self._lib.sw_last_error(buf, len(buf))
        return buf.value.decode('utf-8', errors='replace') if n > 0 else 'unknown error'

    def _check(self, rc: int) -> None:
        if rc != 0:
            raise RuntimeError(f'serpworm_deploy_rs MLP FFI error (code={rc}): {self._get_last_error()}')

    def close(self) -> None:
        if getattr(self, '_handle', None):
            self._lib.sw_mlp_free(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> RustMlpPolicyRuntime:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def reset(
        self,
        q_init: Sequence[float] | np.ndarray | None = None,
        timestamp_s: float | None = None,
    ) -> None:
        """Reset safety watchdog state and latched fault flags."""
        if q_init is not None:
            q_arr = np.ascontiguousarray(q_init, dtype=np.float64).reshape(-1)
            if q_arr.size != self.act_dim:
                raise ValueError(f'Expected q_init length {self.act_dim}, got {q_arr.size}')
            q_ptr = q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            q_len = int(q_arr.size)
        else:
            q_ptr = ctypes.POINTER(ctypes.c_double)()
            q_len = 0
        self._check(
            self._lib.sw_mlp_reset(
                self._handle,
                q_ptr,
                q_len,
                1 if timestamp_s is not None else 0,
                float(timestamp_s) if timestamp_s is not None else 0.0,
            )
        )

    def infer(self, obs_np: np.ndarray | Sequence[float]) -> np.ndarray:
        """Run stateless FP32 neural network inference on ``[obs_dim]`` or ``[1, obs_dim]``."""
        arr = np.ascontiguousarray(obs_np, dtype=np.float32)
        if arr.ndim == 2:
            if arr.shape[0] != 1:
                raise ValueError(f'Expected batch size 1, got {arr.shape}')
            arr = arr[0]
        if arr.ndim != 1 or arr.shape[0] != self.obs_dim:
            raise ValueError(f'Expected obs shape ({self.obs_dim},), got {arr.shape}')

        self._check(
            self._lib.sw_mlp_infer(
                self._handle,
                arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.obs_dim,
                self._out_act_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.act_dim,
            )
        )
        return self._out_act_buf.copy()

    def step_guarded(
        self,
        obs_np: np.ndarray | Sequence[float],
        q_meas: np.ndarray | Sequence[float],
        qd_meas: np.ndarray | Sequence[float],
        proj_g_z: float = -1.0,
        timestamp_s: float = 0.0,
        *,
        dt_s: float | None = None,
        now_s: float | None = None,
        bus_ok: bool = True,
    ) -> MlpStepResult:
        """Run inference + N-DoF safety watchdog + speed-derated PD torque clamp."""
        obs_arr = np.ascontiguousarray(obs_np, dtype=np.float32)
        if obs_arr.ndim == 2 and obs_arr.shape[0] == 1:
            obs_arr = obs_arr[0]
        if obs_arr.ndim != 1 or obs_arr.shape[0] != self.obs_dim:
            raise ValueError(f'Expected obs shape ({self.obs_dim},), got {obs_arr.shape}')

        q_arr = np.ascontiguousarray(q_meas, dtype=np.float64).reshape(-1)
        qd_arr = np.ascontiguousarray(qd_meas, dtype=np.float64).reshape(-1)
        if q_arr.size != self.act_dim or qd_arr.size != self.act_dim:
            raise ValueError(
                f'Expected q_meas/qd_meas length {self.act_dim}, got {q_arr.size}/{qd_arr.size}'
            )

        out = self._step_out_c
        self._check(
            self._lib.sw_mlp_step_guarded(
                self._handle,
                obs_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.obs_dim,
                q_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                qd_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                self.act_dim,
                float(proj_g_z),
                float(timestamp_s),
                1 if dt_s is not None else 0,
                float(dt_s) if dt_s is not None else 0.0,
                1 if now_s is not None else 0,
                float(now_s) if now_s is not None else 0.0,
                1 if bus_ok else 0,
                ctypes.byref(out),
            )
        )

        n = int(out.act_len)
        status = GenericSafetyStatus(
            ok=bool(out.ok),
            estop_active=bool(out.estop_active),
            faults=GenericSafetyFault(int(out.faults)),
            upright_cos=float(out.upright_cos),
            max_joint_excess_rad=float(out.max_joint_excess_rad),
            sensor_age_s=float(out.sensor_age_s),
            mode=self._MODE_NAMES.get(int(out.mode), 'soft_neutral_ramp'),
        )
        return MlpStepResult(
            raw_action=np.array([out.raw_action[i] for i in range(n)], dtype=np.float64),
            clamped_action=np.array([out.clamped_action[i] for i in range(n)], dtype=np.float64),
            q_target=np.array([out.q_target[i] for i in range(n)], dtype=np.float64),
            tau_cmd=np.array([out.tau_cmd[i] for i in range(n)], dtype=np.float64),
            safety=status,
            latency_us=float(out.latency_us),
        )

    def trigger_manual_estop(self) -> None:
        self._check(self._lib.sw_mlp_trigger_manual_estop(self._handle))

    def clear_estop(self) -> None:
        self._check(self._lib.sw_mlp_clear_estop(self._handle))

    def bench_us(self, iters: int = 5000, warmup: int = 300) -> dict[str, float]:
        """Run quiet single-thread zero-malloc latency benchmark inside Rust."""
        if hasattr(self._lib, 'sw_mlp_bench_v2_us'):
            stats2 = _SwBenchStatsV2C()
            self._check(
                self._lib.sw_mlp_bench_v2_us(self._handle, int(iters), int(warmup), ctypes.byref(stats2))
            )
            return {
                'iters': float(stats2.iters),
                'min_us': float(stats2.min_us),
                'mean_us': float(stats2.mean_us),
                'p50_us': float(stats2.p50_us),
                'p95_us': float(stats2.p95_us),
                'p99_us': float(stats2.p99_us),
                'p99_9_us': float(stats2.p99_9_us),
                'max_us': float(stats2.max_us),
            }
        stats = _SwBenchStatsC()
        self._check(self._lib.sw_mlp_bench_us(self._handle, int(iters), int(warmup), ctypes.byref(stats)))
        return {
            'iters': float(stats.iters),
            'min_us': float(stats.min_us),
            'mean_us': float(stats.mean_us),
            'p50_us': float(stats.p50_us),
            'p95_us': float(stats.p95_us),
            'p99_us': float(stats.p99_us),
            'p99_9_us': float(stats.max_us),
            'max_us': float(stats.max_us),
        }


# ---------------------------------------------------------------------------
# Zero-Dependency Pure-Rust UDP HIL Bridge (`FGH1` Binary Protocol)
# ---------------------------------------------------------------------------
HIL_UDP_MAGIC = b'FGH1'
HIL_UDP_VERSION = 1
_HIL_REQ_HDR = struct.Struct('<4sBBHIQdddHH')
_HIL_REP_HDR = struct.Struct('<4sBBBBIQfIHH')


@dataclass(frozen=True)
class HilUdpReply:
    """Decoded & CRC32-verified binary reply from ``RustHilUdpServer``."""

    status_code: int
    safety_mode: int
    ok: bool
    estop_active: bool
    seq_id: int
    client_send_ns: int
    server_proc_us: float
    safety_faults: GenericSafetyFault
    raw_action: np.ndarray
    q_target: np.ndarray
    tau_cmd: np.ndarray
    rtt_us: float


class RustHilUdpServer:
    """Managed real-time zero-dependency pure-Rust UDP HIL server over ``ctypes``."""

    def __init__(
        self,
        swb_path: str | Path,
        *,
        bind_addr: str = '127.0.0.1:0',
        lib_path: str | Path | None = None,
    ) -> None:
        self._lib = _load_mlp_cdylib(lib_path)
        if not hasattr(self._lib, 'sw_hil_udp_start'):
            raise RuntimeError('Loaded serpworm_deploy_rs library lacks sw_hil_udp_start; rebuild release crate.')
        self.swb_path = Path(swb_path)
        self._handle = self._lib.sw_hil_udp_start(
            str(self.swb_path).encode('utf-8'),
            str(bind_addr).encode('utf-8'),
        )
        if not self._handle:
            buf = ctypes.create_string_buffer(1024)
            n = self._lib.sw_last_error(buf, len(buf))
            msg = buf.value.decode('utf-8', errors='replace') if n > 0 else 'unknown error'
            raise RuntimeError(f'Failed to start Rust UDP HIL server ({swb_path}, {bind_addr}): {msg}')
        self.port: int = int(self._lib.sw_hil_udp_port(self._handle))
        self.host: str = str(bind_addr).rsplit(':', 1)[0]

    def stats(self) -> dict[str, float | int]:
        st = _SwHilUdpStatsC()
        rc = self._lib.sw_hil_udp_stats(self._handle, ctypes.byref(st))
        if rc != 0:
            raise RuntimeError(f'sw_hil_udp_stats failed (rc={rc})')
        return {
            'packets_rx': int(st.packets_rx),
            'packets_tx': int(st.packets_tx),
            'crc_errors': int(st.crc_errors),
            'malformed_packets': int(st.malformed_packets),
            'seq_gaps': int(st.seq_gaps),
            'watchdog_faults': int(st.watchdog_faults),
            'min_proc_us': float(st.min_proc_us),
            'mean_proc_us': float(st.mean_proc_us),
            'p50_proc_us': float(st.p50_proc_us),
            'p99_proc_us': float(st.p99_proc_us),
            'max_proc_us': float(st.max_proc_us),
        }

    def stop(self) -> None:
        if getattr(self, '_handle', None):
            self._lib.sw_hil_udp_stop(self._handle)
            self._handle = None

    def close(self) -> None:
        self.stop()

    def __del__(self) -> None:
        self.stop()

    def __enter__(self) -> RustHilUdpServer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


class RustHilUdpClient:
    """Lightweight stdlib-only binary UDP client speaking ``FGH1`` to ``RustHilUdpServer``."""

    def __init__(self, host: str = '127.0.0.1', port: int = 15000, *, timeout_s: float = 0.5) -> None:
        self.addr = (str(host), int(port))
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.settimeout(float(timeout_s))
        self._seq = 1
        self._t0 = time.perf_counter_ns()

    def close(self) -> None:
        if getattr(self, '_sock', None) is not None:
            self._sock.close()
            self._sock = None  # type: ignore[assignment]

    def __enter__(self) -> RustHilUdpClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _encode_packet(
        self,
        kind: int,
        *,
        flags: int = 1,
        seq_id: int | None = None,
        sim_timestamp_s: float = 0.0,
        dt_s: float = 0.002,
        proj_g_z: float = -1.0,
        obs: np.ndarray | None = None,
        q_meas: np.ndarray | None = None,
        qd_meas: np.ndarray | None = None,
    ) -> tuple[bytes, int, int]:
        if seq_id is None:
            seq = self._seq
            self._seq = (self._seq + 1) & 0xFFFFFFFF
            if self._seq == 0:
                self._seq = 1
        else:
            seq = int(seq_id) & 0xFFFFFFFF
            self._seq = (seq + 1) & 0xFFFFFFFF or 1

        send_ns = time.perf_counter_ns() - self._t0
        obs_arr = np.ascontiguousarray(obs, dtype='<f4').reshape(-1) if obs is not None else np.zeros(0, dtype='<f4')
        q_arr = np.ascontiguousarray(q_meas, dtype='<f8').reshape(-1) if q_meas is not None else np.zeros(0, dtype='<f8')
        qd_arr = np.ascontiguousarray(qd_meas, dtype='<f8').reshape(-1) if qd_meas is not None else np.zeros(0, dtype='<f8')

        hdr = _HIL_REQ_HDR.pack(
            HIL_UDP_MAGIC,
            HIL_UDP_VERSION,
            int(kind),
            int(flags),
            seq,
            int(send_ns),
            float(sim_timestamp_s),
            float(dt_s),
            float(proj_g_z),
            int(obs_arr.size),
            int(q_arr.size),
        )
        parts = [hdr]
        if kind in (1, 2) and obs_arr.size > 0:
            parts.append(obs_arr.tobytes())
        if kind in (1, 3) and q_arr.size > 0:
            parts.append(q_arr.tobytes())
        if kind == 1 and qd_arr.size > 0:
            parts.append(qd_arr.tobytes())
        body = b''.join(parts)
        crc = zlib.crc32(body) & 0xFFFFFFFF
        return body + struct.pack('<I', crc), seq, send_ns

    def _decode_reply(self, raw: bytes, rtt_us: float) -> HilUdpReply:
        if len(raw) < 36:
            raise ValueError(f'Short HIL UDP reply: {len(raw)} bytes')
        stored_crc = struct.unpack('<I', raw[-4:])[0]
        comp_crc = zlib.crc32(raw[:-4]) & 0xFFFFFFFF
        if stored_crc != comp_crc:
            raise ValueError(f'HIL UDP reply CRC32 mismatch: 0x{stored_crc:08X} != 0x{comp_crc:08X}')
        magic, ver, status, mode, sflags, seq_id, send_ns, proc_us, faults, act_dim, _res = (
            _HIL_REP_HDR.unpack(raw[:32])
        )
        if magic != HIL_UDP_MAGIC or ver != HIL_UDP_VERSION:
            raise ValueError(f'Invalid HIL UDP reply header: magic={magic!r} ver={ver}')
        cur = 32
        raw_act = np.frombuffer(raw, dtype='<f4', count=act_dim, offset=cur).copy()
        cur += act_dim * 4
        q_tgt = np.frombuffer(raw, dtype='<f8', count=act_dim, offset=cur).copy()
        cur += act_dim * 8
        tau = np.frombuffer(raw, dtype='<f8', count=act_dim, offset=cur).copy()
        return HilUdpReply(
            status_code=int(status),
            safety_mode=int(mode),
            ok=bool(sflags & 1),
            estop_active=bool(sflags & 2),
            seq_id=int(seq_id),
            client_send_ns=int(send_ns),
            server_proc_us=float(proc_us),
            safety_faults=GenericSafetyFault(int(faults)),
            raw_action=raw_act,
            q_target=q_tgt,
            tau_cmd=tau,
            rtt_us=float(rtt_us),
        )

    def _exchange(self, pkt: bytes, send_ns: int) -> HilUdpReply:
        self._sock.sendto(pkt, self.addr)
        raw, _ = self._sock.recvfrom(8192)
        rtt_us = (time.perf_counter_ns() - self._t0 - send_ns) * 1e-3
        return self._decode_reply(raw, rtt_us)

    def send_raw(self, raw_bytes: bytes) -> HilUdpReply:
        t0 = time.perf_counter_ns()
        self._sock.sendto(raw_bytes, self.addr)
        raw, _ = self._sock.recvfrom(8192)
        return self._decode_reply(raw, (time.perf_counter_ns() - t0) * 1e-3)

    def ping(self) -> HilUdpReply:
        pkt, _, send_ns = self._encode_packet(4)
        return self._exchange(pkt, send_ns)

    def reset(self, q_init: np.ndarray | Sequence[float] | None = None, sim_timestamp_s: float = 0.0) -> HilUdpReply:
        q_arr = np.asarray(q_init, dtype=np.float64) if q_init is not None else None
        pkt, _, send_ns = self._encode_packet(3, sim_timestamp_s=sim_timestamp_s, q_meas=q_arr)
        return self._exchange(pkt, send_ns)

    def infer_only(self, obs: np.ndarray | Sequence[float]) -> HilUdpReply:
        pkt, _, send_ns = self._encode_packet(2, obs=np.asarray(obs, dtype=np.float32))
        return self._exchange(pkt, send_ns)

    def step_guarded(
        self,
        obs: np.ndarray | Sequence[float],
        q_meas: np.ndarray | Sequence[float],
        qd_meas: np.ndarray | Sequence[float],
        *,
        proj_g_z: float = -1.0,
        sim_timestamp_s: float = 0.0,
        dt_s: float = 0.002,
        bus_ok: bool = True,
        manual_estop: bool = False,
        clear_estop: bool = False,
    ) -> HilUdpReply:
        flags = (1 if bus_ok else 0) | (2 if manual_estop else 0) | (4 if clear_estop else 0)
        pkt, _, send_ns = self._encode_packet(
            1,
            flags=flags,
            sim_timestamp_s=sim_timestamp_s,
            dt_s=dt_s,
            proj_g_z=proj_g_z,
            obs=np.asarray(obs, dtype=np.float32),
            q_meas=np.asarray(q_meas, dtype=np.float64),
            qd_meas=np.asarray(qd_meas, dtype=np.float64),
        )
        return self._exchange(pkt, send_ns)


# ---------------------------------------------------------------------------
# All-4-Robot Checkpoint Presets, Standalone fg-cli Discovery & Live MuJoCo HIL
# ---------------------------------------------------------------------------
ROBOT_CHECKPOINT_DEFAULTS: dict[str, dict[str, Any]] = {
    'go2_flat': {
        'checkpoint': 'runs/go2_fast/go2_fast_policy.pt',
        'robot_name': 'unitree_go2',
        'obs_dim': 48,
        'act_dim': 12,
        'action_scale': 0.30,
        'action_clip': 5.0,
        'policy_dt_s': 0.02,
        'sensor_dt_s': 0.005,
    },
    'go2_stairs': {
        'checkpoint': 'runs/go2_stairs_bvh/go2_stairs_bvh_policy.pt',
        'robot_name': 'unitree_go2',
        'obs_dim': 76,
        'act_dim': 12,
        'action_scale': 0.30,
        'action_clip': 5.0,
        'policy_dt_s': 0.02,
        'sensor_dt_s': 0.005,
    },
    'g1_walk': {
        'checkpoint': 'runs/g1_fast/g1_fast_policy.pt',
        'robot_name': 'unitree_g1',
        'obs_dim': 83,
        'act_dim': 23,
        'action_scale': 0.25,
        'action_clip': 4.0,
        'policy_dt_s': 0.02,
        'sensor_dt_s': 0.005,
    },
    'franka_grasp': {
        'checkpoint': 'runs/franka_grasp/franka_grasp_policy.pt',
        'robot_name': 'franka_panda',
        'obs_dim': 41,
        'act_dim': 8,
        'q_default': [0.0, -0.88, 0.0, -2.26, 0.0, 1.38, 0.785398163397, 0.022],
        'action_scale': [0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.018],
        'action_clip': 1.0,
        'policy_dt_s': 0.02,
        'sensor_dt_s': 0.002,
    },
}


def find_fg_cli() -> Path:
    """Locate compiled standalone zero-Python ``fg-cli`` binary under ``rust/flexgraph-rs``."""
    exe = 'fg-cli.exe' if platform.system().lower() == 'windows' else 'fg-cli'
    root = Path(__file__).resolve().parents[2] / 'rust' / 'flexgraph-rs' / 'target'
    for profile in ('release', 'debug'):
        cand = root / profile / exe
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f'Compiled {exe} not found under {root}. Build with: '
        f'cargo build --release --bin fg-cli --manifest-path "{root.parent / "Cargo.toml"}"'
    )


def export_robot_preset_to_swb(
    preset: str,
    out_path: str | Path,
    *,
    ckpt_path: str | Path | None = None,
    device: str = 'cpu',
) -> dict[str, Any]:
    """Export one of the 4 flagship trained checkpoints (``go2_flat``, ``go2_stairs``, ``g1_walk``, ``franka_grasp``) to ``.swb``."""
    if preset not in ROBOT_CHECKPOINT_DEFAULTS:
        raise KeyError(f'Unknown robot preset {preset!r}. Expected one of {sorted(ROBOT_CHECKPOINT_DEFAULTS)}')
    meta = ROBOT_CHECKPOINT_DEFAULTS[preset]
    src = Path(ckpt_path) if ckpt_path is not None else Path(meta['checkpoint'])
    if not src.exists():
        # Also resolve relative to repo root
        alt = Path(__file__).resolve().parents[2] / src
        if alt.exists():
            src = alt
    safety_override: dict[str, Any] | None = None
    if preset == 'franka_grasp':
        _, auto_s = _infer_robot_defaults('franka_panda', 8)
        sc = auto_s.to_contract(8, meta['q_default'])
        sc['q_min'][7] = 0.006
        sc['q_max'][7] = 0.040
        sc['estop_on_tilt'] = False
        sc['estop_on_joint_limit'] = False
        safety_override = sc
    elif preset == 'go2_stairs':
        _, auto_s = _infer_robot_defaults('unitree_go2', 12)
        sc = auto_s.to_contract(12, _infer_robot_defaults('unitree_go2', 12)[0])
        sc['kp'] = [30.0] * 12
        sc['kd'] = [0.8] * 12
        safety_override = sc

    return export_fast_ppo_to_swb(
        src,
        out_path,
        robot_name=str(meta['robot_name']),
        q_default=meta.get('q_default'),
        action_scale=meta['action_scale'],
        safety_cfg=safety_override,
        action_clip=float(meta['action_clip']),
        policy_dt_s=float(meta['policy_dt_s']),
        sensor_dt_s=float(meta['sensor_dt_s']),
        device=device,
    )


def run_rust_mujoco_hil(
    preset: str,
    swb_path: str | Path,
    *,
    use_udp: bool = False,
    duration_s: float | None = None,
    cmd_vx: float | None = None,
    cube_xy: tuple[float, float] = (0.33, 0.0),
) -> dict[str, Any]:
    """Execute an exported pure-Rust ``.swb`` policy live inside independent MuJoCo 4.1+ (ZERO PyTorch in control loop!)."""
    import sys
    import mujoco

    repo_root = Path(__file__).resolve().parents[2]
    scripts_dir = str(repo_root / 'scripts')
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    if preset not in ROBOT_CHECKPOINT_DEFAULTS:
        raise KeyError(f'Unknown preset {preset!r}')

    udp_srv: RustHilUdpServer | None = None
    udp_cli: RustHilUdpClient | None = None
    rt: RustMlpPolicyRuntime | None = None

    if use_udp:
        udp_srv = RustHilUdpServer(swb_path, bind_addr='127.0.0.1:0')
        udp_cli = RustHilUdpClient('127.0.0.1', udp_srv.port, timeout_s=5.0)
        udp_cli.reset()
    else:
        rt = RustMlpPolicyRuntime(swb_path)
        rt.reset()

    infer_us: list[float] = []

    def _infer(obs_np: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        if udp_cli is not None:
            rep = udp_cli.infer_only(obs_np)
            assert rep.status_code == 0, f'HIL UDP error status={rep.status_code}'
            infer_us.append(rep.rtt_us)
            return rep.raw_action
        assert rt is not None
        out = rt.infer(obs_np)
        infer_us.append((time.perf_counter() - t0) * 1e6)
        return out

    try:
        if preset == 'go2_flat':
            from eval_go2_sim2sim_mujoco import _extract_mujoco_obs_and_state, build_go2_mujoco_physics_xml
            vx_cmd = 1.0 if cmd_vx is None else float(cmd_vx)
            dur = 6.0 if duration_s is None else float(duration_s)
            dt, dec = 0.005, 4
            xml_str, specs = build_go2_mujoco_physics_xml(dt=dt, with_studio_visuals=False)
            mj_model = mujoco.MjModel.from_xml_string(xml_str)
            mj_data = mujoco.MjData(mj_model)
            torso_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, 'torso')
            q_def = specs['q_default']
            q_def_j = q_def[7:19].copy()
            mj_data.qpos[0:3] = q_def[0:3]
            mj_data.qpos[3:7] = [q_def[6], q_def[3], q_def[4], q_def[5]]
            mj_data.qpos[7:19] = q_def_j
            mj_data.qvel[:] = 0.0
            mujoco.mj_forward(mj_model, mj_data)

            kp, kd, tmax, wmax = specs['kp'], specs['kd'], specs['tau_max'], specs['omega_max']
            cmd = np.array([vx_cmd, 0.0, 0.0], dtype=np.float64)
            last_act = np.zeros(12, dtype=np.float32)
            n_steps = int(round(dur / (dt * dec)))
            ss_start = int(round(1.0 / (dt * dec)))
            start_x = float(mj_data.qpos[0])
            fell = False
            vxs: list[float] = []
            for t in range(n_steps):
                obs_np, info = _extract_mujoco_obs_and_state(mj_model, mj_data, torso_id, q_def_j, cmd, last_act)
                act_np = np.clip(_infer(obs_np), -5.0, 5.0).astype(np.float32)
                last_act = act_np
                q_tgt = q_def_j + 0.30 * act_np.astype(np.float64)
                for _ in range(dec):
                    qj, qdj = mj_data.qpos[7:19], mj_data.qvel[6:18]
                    tp = kp * (q_tgt - qj) - kd * qdj
                    tc = np.where(tp * qdj > 0.0, tmax * np.clip(1.0 - np.abs(qdj) / wmax, 0.0, 1.0), tmax)
                    mj_data.ctrl[:] = np.clip(tp, -tc, tc)
                    mujoco.mj_step(mj_model, mj_data)
                _, post = _extract_mujoco_obs_and_state(mj_model, mj_data, torso_id, q_def_j, cmd, last_act)
                if post['tilt_deg'] > 60.0 or post['pos'][2] < 0.14:
                    fell = True
                    break
                if t >= ss_start:
                    vxs.append(float(post['v_lin_b'][0]))
            res: dict[str, Any] = {
                'preset': preset,
                'transport': 'udp_hil' if use_udp else 'ctypes_cdylib',
                'mujoco_version': str(mujoco.__version__),
                'falls': 1 if fell else 0,
                'distance_x_m': float(mj_data.qpos[0] - start_x),
                'mean_vx_m_s': float(np.mean(vxs)) if vxs else 0.0,
            }

        elif preset == 'go2_stairs':
            from eval_go2_stairs_sim2sim_mujoco import (
                StairCourseCfg,
                _extract_mujoco_stairs_obs,
                build_go2_stairs_mujoco_xml,
            )
            vx_cmd = 0.65 if cmd_vx is None else float(cmd_vx)
            dur = 8.0 if duration_s is None else float(duration_s)
            dt, dec = 0.005, 4
            stair_cfg = StairCourseCfg()
            xml_str, specs = build_go2_stairs_mujoco_xml(stair_cfg=stair_cfg, dt=dt, kp=30.0, kd=0.8, foot_mu=1.0)
            mj_model = mujoco.MjModel.from_xml_string(xml_str)
            mj_data = mujoco.MjData(mj_model)
            torso_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, 'torso')
            q_def = specs['q_default']
            q_def_j = q_def[7:19].copy()
            mj_data.qpos[0:3] = [0.0, 0.0, stair_cfg.height_at_x(0.0) + float(q_def[2])]
            mj_data.qpos[3:7] = [q_def[6], q_def[3], q_def[4], q_def[5]]
            mj_data.qpos[7:19] = q_def_j
            mj_data.qvel[:] = 0.0
            mujoco.mj_forward(mj_model, mj_data)

            kp, kd, tmax, wmax = specs['kp'], specs['kd'], specs['tau_max'], specs['omega_max']
            cmd = np.array([vx_cmd, 0.0, 0.0], dtype=np.float64)
            last_act = np.zeros(12, dtype=np.float32)
            n_steps = int(round(dur / (dt * dec)))
            start_x, start_z = float(mj_data.qpos[0]), float(mj_data.qpos[2])
            max_x, max_z = start_x, start_z
            fell = False
            vxs = []
            for _ in range(n_steps):
                obs_np, _ = _extract_mujoco_stairs_obs(mj_model, mj_data, torso_id, q_def_j, cmd, last_act)
                act_np = np.clip(_infer(obs_np), -5.0, 5.0).astype(np.float32)
                last_act = act_np
                q_tgt = q_def_j + 0.30 * act_np.astype(np.float64)
                for _ in range(dec):
                    qj, qdj = mj_data.qpos[7:19], mj_data.qvel[6:18]
                    tp = kp * (q_tgt - qj) - kd * qdj
                    tc = np.where(tp * qdj > 0.0, tmax * np.clip(1.0 - np.abs(qdj) / wmax, 0.0, 1.0), tmax)
                    mj_data.ctrl[:] = np.clip(tp, -tc, tc)
                    mujoco.mj_step(mj_model, mj_data)
                _, post = _extract_mujoco_stairs_obs(mj_model, mj_data, torso_id, q_def_j, cmd, last_act)
                max_x = max(max_x, float(post['pos'][0]))
                max_z = max(max_z, float(post['pos'][2]))
                vxs.append(float(post['v_lin_b'][0]))
                if post['tilt_deg'] > 65.0 or post['z_rel'] < 0.13:
                    fell = True
                    break
            res = {
                'preset': preset,
                'transport': 'udp_hil' if use_udp else 'ctypes_cdylib',
                'mujoco_version': str(mujoco.__version__),
                'falls': 1 if fell else 0,
                'distance_x_m': float(max_x - start_x),
                'height_gain_m': float(max_z - start_z),
                'steps_climbed': int(stair_cfg.step_index_at_x(max_x)),
                'mean_vx_m_s': float(np.mean(vxs)) if vxs else 0.0,
            }

        elif preset == 'g1_walk':
            from eval_g1_sim2sim_mujoco import _extract_g1_mujoco_obs, build_g1_mujoco_physics_xml
            vx_cmd = 0.70 if cmd_vx is None else float(cmd_vx)
            dur = 6.0 if duration_s is None else float(duration_s)
            dt, dec = 0.005, 4
            gait_freq_hz = 1.35
            xml_str, specs = build_g1_mujoco_physics_xml(dt=dt)
            mj_model = mujoco.MjModel.from_xml_string(xml_str)
            mj_data = mujoco.MjData(mj_model)
            pelvis_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, 'pelvis')
            q_def = specs['q_default']
            q_def_j = q_def[7:].copy()
            n_act = specs['n_act']
            mj_data.qpos[0:3] = q_def[0:3]
            mj_data.qpos[3:7] = [q_def[6], q_def[3], q_def[4], q_def[5]]
            mj_data.qpos[7:] = q_def_j
            mj_data.qvel[:] = 0.0
            mujoco.mj_forward(mj_model, mj_data)

            kp, kd, tmax, wmax = specs['kp'], specs['kd'], specs['tau_max'], specs['omega_max']
            cmd = np.array([vx_cmd, 0.0, 0.0], dtype=np.float64)
            last_act = np.zeros(n_act, dtype=np.float32)
            step_dt = dt * dec
            n_steps = int(round(dur / step_dt))
            ss_start = int(round(0.8 / step_dt))
            phase = 0.0
            start_x = float(mj_data.qpos[0])
            fell = False
            vxs = []
            for t in range(n_steps):
                obs_np, _ = _extract_g1_mujoco_obs(mj_data, pelvis_id, q_def_j, cmd, phase, last_act)
                act_np = np.clip(_infer(obs_np), -4.0, 4.0).astype(np.float32)
                last_act = act_np
                q_tgt = q_def_j + 0.25 * act_np.astype(np.float64)
                for _ in range(dec):
                    qj, qdj = mj_data.qpos[7:], mj_data.qvel[6:]
                    tp = kp * (q_tgt - qj) - kd * qdj
                    tc = np.where(tp * qdj > 0.0, tmax * np.clip(1.0 - np.abs(qdj) / wmax, 0.0, 1.0), tmax)
                    mj_data.ctrl[:] = np.clip(tp, -tc, tc)
                    mujoco.mj_step(mj_model, mj_data)
                phase = (phase + gait_freq_hz * step_dt) % 1.0
                _, post = _extract_g1_mujoco_obs(mj_data, pelvis_id, q_def_j, cmd, phase, last_act)
                if post['tilt_deg'] > 48.0 or post['pos'][2] < 0.45:
                    fell = True
                    break
                if t >= ss_start:
                    vxs.append(float(post['v_lin_b'][0]))
            res = {
                'preset': preset,
                'transport': 'udp_hil' if use_udp else 'ctypes_cdylib',
                'mujoco_version': str(mujoco.__version__),
                'falls': 1 if fell else 0,
                'distance_x_m': float(mj_data.qpos[0] - start_x),
                'mean_vx_m_s': float(np.mean(vxs)) if vxs else 0.0,
            }

        else:  # franka_grasp
            from eval_franka_sim2sim_mujoco import (
                CUBE_REST_Z,
                FRANKA_READY_Q,
                LIFT_GOAL_Z,
                _extract_franka_mujoco_obs,
                build_franka_grasp_mujoco_xml,
            )
            dur = 2.4 if duration_s is None else float(duration_s)
            dt, dec = 0.002, 10
            q_ready = np.asarray(FRANKA_READY_Q, dtype=np.float64)
            xml_str, specs = build_franka_grasp_mujoco_xml(cube_xy=cube_xy, dt=dt, condim=4)
            mj_model = mujoco.MjModel.from_xml_string(xml_str)
            mj_data = mujoco.MjData(mj_model)
            q_idx = np.array([mj_model.jnt_qposadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, nm)] for nm in specs['joint_names']])
            v_idx = np.array([mj_model.jnt_dofadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, nm)] for nm in specs['joint_names']])
            cube_j = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, 'cube_free')
            cube_q_adr = int(mj_model.jnt_qposadr[cube_j])
            cube_v_adr = int(mj_model.jnt_dofadr[cube_j])
            lf_site = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, 'panda_leftfinger_pad_site')
            rf_site = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, 'panda_rightfinger_pad_site')

            mj_data.qpos[q_idx] = q_ready
            mj_data.qvel[:] = 0.0
            mj_data.qpos[cube_q_adr: cube_q_adr + 3] = [float(cube_xy[0]), float(cube_xy[1]), CUBE_REST_Z]
            mj_data.qpos[cube_q_adr + 3: cube_q_adr + 7] = [1.0, 0.0, 0.0, 0.0]
            mujoco.mj_forward(mj_model, mj_data)

            kp, kd, tmax, wmax = specs['kp'], specs['kd'], specs['tau_max'], specs['omega_max']
            q_lo, q_hi = specs['q_min'], specs['q_max']
            goal_pos = np.array([float(cube_xy[0]), float(cube_xy[1]), LIFT_GOAL_Z], dtype=np.float64)
            last_act = np.zeros(8, dtype=np.float32)
            n_steps = int(round(dur / (dt * dec)))
            z0 = float(mj_data.qpos[cube_q_adr + 2])
            max_z = z0
            max_mimic = 0.0
            for _ in range(n_steps):
                obs_np, _ = _extract_franka_mujoco_obs(
                    mj_model, mj_data, q_idx, v_idx, cube_q_adr, cube_v_adr, lf_site, rf_site,
                    q_ready, goal_pos, last_act,
                )
                act_np = np.clip(_infer(obs_np), -1.0, 1.0).astype(np.float32)
                last_act = act_np
                arm_t = np.clip(q_ready[:7] + 0.45 * act_np[:7].astype(np.float64), q_lo[:7], q_hi[:7])
                jaw_t = np.clip(0.022 + 0.018 * float(act_np[7]), 0.006, 0.040)
                q_tgt = np.concatenate([arm_t, [jaw_t]])
                for _ in range(dec):
                    qj_act, qdj_act = mj_data.qpos[q_idx[:8]], mj_data.qvel[v_idx[:8]]
                    tp = kp * (q_tgt - qj_act) - kd * qdj_act
                    tc = np.where(tp * qdj_act > 0.0, tmax * np.clip(1.0 - np.abs(qdj_act) / wmax, 0.0, 1.0), tmax)
                    mj_data.ctrl[:] = np.clip(tp, -tc, tc)
                    mujoco.mj_step(mj_model, mj_data)
                _, post = _extract_franka_mujoco_obs(
                    mj_model, mj_data, q_idx, v_idx, cube_q_adr, cube_v_adr, lf_site, rf_site,
                    q_ready, goal_pos, last_act,
                )
                max_z = max(max_z, float(post['p_cube'][2]))
                max_mimic = max(max_mimic, float(post['mimic_err']))
            _, fin = _extract_franka_mujoco_obs(
                mj_model, mj_data, q_idx, v_idx, cube_q_adr, cube_v_adr, lf_site, rf_site,
                q_ready, goal_pos, last_act,
            )
            z_fin = float(fin['p_cube'][2])
            ee_err_mm = float(np.linalg.norm(fin['p_cube'] - fin['p_ee']) * 1e3)
            res = {
                'preset': preset,
                'transport': 'udp_hil' if use_udp else 'ctypes_cdylib',
                'mujoco_version': str(mujoco.__version__),
                'cube_xy': list(cube_xy),
                'lift_final_m': float(z_fin - z0),
                'lift_max_m': float(max_z - z0),
                'ee_cube_err_mm': ee_err_mm,
                'max_mimic_err_rad': max_mimic,
                'success': bool((z_fin - z0) > 0.12 and ee_err_mm < 30.0),
            }

        arr_us = np.asarray(infer_us, dtype=np.float64)
        res['control_steps'] = int(arr_us.size)
        res['mean_rust_call_us'] = float(arr_us.mean()) if arr_us.size else 0.0
        res['p99_rust_call_us'] = float(np.percentile(arr_us, 99)) if arr_us.size else 0.0
        if udp_srv is not None:
            res['udp_server_stats'] = udp_srv.stats()
        return res
    finally:
        if udp_cli is not None:
            udp_cli.close()
        if udp_srv is not None:
            udp_srv.stop()
        if rt is not None:
            rt.close()


def benchmark_rust_swb(
    swb_path: str | Path,
    *,
    iters: int = 5000,
    warmup: int = 300,
    use_cli: bool = True,
) -> dict[str, Any]:
    """Benchmark any ``.swb`` model (MLP or SerpWorm) via ``serpworm-rt bench`` or ctypes."""
    path = Path(swb_path)
    if use_cli:
        cli = find_deploy_rust_cli()
        proc = subprocess.run(
            [str(cli), 'bench', '--model', str(path), '--iters', str(int(iters)), '--warmup', str(int(warmup)), '--json'],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout.strip())

    with RustMlpPolicyRuntime(path) as rt:
        stats = rt.bench_us(iters=iters, warmup=warmup)
        p50 = float(stats['p50_us'])
        return {
            'model_type': 'mlp_actor',
            'robot_name': rt.robot_name,
            'obs_dim': rt.obs_dim,
            'act_dim': rt.act_dim,
            'activation': rt.activation,
            'params': rt.total_params,
            'file_bytes': rt.file_bytes,
            **stats,
            'p50_hz': (1e6 / p50) if p50 > 0.0 else 0.0,
        }
