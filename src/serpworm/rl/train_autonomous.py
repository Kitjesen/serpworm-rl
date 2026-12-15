"""End-to-end Pure-Proprioceptive Autonomous Phase-Transition PPO + EstNet Trainer (v6).

Trains a single mode-free ProprioceptiveEstimatorActorCritic on real 40-strip FP64
UTM-calibrated steel physics across open hard floor, narrow pipes (entry + exit probing),
carpet, and soft soil. Supports exact ablation switch ``--include-q-err`` (51D vs 65D).
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
import time
import torch
from torch import nn
from torch.nn import functional as F

from serpworm.config import DomainRandConfig, HardwareConfig
from serpworm.envs.autonomous_env import AutonomousPhaseEnv, AutonomousTaskConfig, mirror_autonomous_batch
from serpworm.envs.autonomous_obs import _get_mirror_tables
from serpworm.envs.rewards import AutonomousRewardConfig
from serpworm.rl.models import ProprioceptiveEstimatorActorCritic
from serpworm.rl.ppo import advantages, write_json
from serpworm.rl.world_model import (
    ProprioWorldModelActorCritic,
    WorldFeatureCache,
    WorldModelConfig,
    compute_risk_targets,
    extract_valid_sequence_chunks,
    mirror_world_model_chunks,
)

__all__ = [
    'AutonomousTrainConfig',
    'build_train_config_from_cli',
    'save_v6_checkpoint',
    'train_autonomous',
    'main',
]


def _default_plate_solver() -> str:
    """Prefer zero-nvcc persistent SoA ``rom_hyper`` on CUDA when available, else ``fused_cuda``."""
    if torch.cuda.is_available():
        try:
            from serpworm.physics.rom_hyper import is_hyper_available
            if is_hyper_available():
                return 'rom_hyper'
        except Exception:
            pass
    return 'fused_cuda'


@dataclass
class AutonomousTrainConfig:
    hardware: HardwareConfig = field(default_factory=lambda: HardwareConfig.v5_realistic(tendon_pairing='independent_10d', terrain='hard'))
    task: AutonomousTaskConfig = field(default_factory=AutonomousTaskConfig)
    dr: DomainRandConfig = field(default_factory=DomainRandConfig)
    reward: AutonomousRewardConfig = field(default_factory=AutonomousRewardConfig)

    arch: str = 'estnet'             # 'estnet' (v6-v8) or 'flexwm' (v9.1 1.0s CDP-RSSM + 4-Expert MoE)
    wm_horizon: int = 10             # K = 10 steps @ 10 Hz = 1.0 s future prediction
    plan_horizon: int = 2            # K_plan = 2 steps (0.2 s) deployment anticipation
    moe_experts: int = 4             # MoE-Loco / WM-LOCO lightweight Soft-MoE experts
    wm_lr: float = 5e-4
    wm_epochs: int = 3
    wm_chunks: int = 8192
    wm_mb_size: int = 512
    wm_rec_coef: float = 0.0         # 0.0 = decoder-free Dreamer-CDP default
    moe_bal_coef: float = 2e-3       # Gentle Switch/CV^2 MoE load-balancing weight
    moe_z2_coef: float = 0.05        # Z2 mirror invariance weight on MoE router weights

    envs: int = 1024
    horizon: int = 48
    rollouts: int = 200
    epochs: int = 5
    minibatches: int = 24
    lr: float = 5e-4
    min_lr: float = 6e-5
    max_lr: float = 1.0e-3
    target_kl: float = 0.015
    gamma: float = 0.994
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    est_coef: float = 1.0
    entropy_coef: float = 0.003
    max_grad_norm: float = 0.8
    initial_std: float = 0.45
    stage_std_floor: float = 0.22
    seed: int = 7
    plate_solver: str = field(default_factory=_default_plate_solver)
    rom_tangent_interval: int = 4
    compile_model: bool = False
    cuda_graph: bool = True
    amp_bf16: bool = True
    symmetry_aug: bool = True
    stage2_rollout: int = 30
    stage3_rollout: int = 115
    eval_every: int = 25
    save_every: int = 5


def _schema_name(cfg: AutonomousTrainConfig) -> str:
    if cfg.arch.lower() == 'flexwm':
        return 'serpworm_autonomous_v9_flexwm'
    if cfg.task.diverse_v8:
        return 'serpworm_autonomous_v8'
    if cfg.task.curved_pipes:
        return 'serpworm_autonomous_v7'
    return 'serpworm_autonomous_v6'


def save_v6_checkpoint(
    path: Path,
    model: ProprioceptiveEstimatorActorCritic | ProprioWorldModelActorCritic,
    optimizer: torch.optim.Optimizer,
    cfg: AutonomousTrainConfig,
    rollout: int,
    samples: int,
    stage: int,
    metrics: dict,
    wm_optimizer: torch.optim.Optimizer | None = None,
) -> None:
    opt_sd = optimizer.state_dict()
    for pg in opt_sd.get('param_groups', ()):
        if isinstance(pg.get('lr'), torch.Tensor):
            pg['lr'] = float(pg['lr'].item())
        if pg.get('capturable', False):
            pg['capturable'] = False
    payload = {
        'schema': _schema_name(cfg),
        'arch': cfg.arch.lower(),
        'wm_config': asdict(model.cfg) if isinstance(model, ProprioWorldModelActorCritic) else None,
        'model': model.state_dict(),
        'optimizer': opt_sd,
        'wm_optimizer': wm_optimizer.state_dict() if wm_optimizer is not None else None,
        'frame_size': model.frame_size,
        'history_len': model.history_len,
        'privileged_size': model.privileged_size,
        'est_size': model.est_size,
        'action_size': model.action_size,
        'include_q_err': bool(cfg.task.include_q_err),
        'include_path_obs': bool(cfg.task.include_path_obs),
        'hardware': cfg.hardware.to_dict(),
        'task': asdict(cfg.task),
        'dr': asdict(cfg.dr),
        'reward': asdict(cfg.reward),
        'rollout': int(rollout),
        'samples': int(samples),
        'stage': int(stage),
        'metrics': metrics,
    }
    tmp = path.with_suffix('.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def _load_warm_start(model: nn.Module, ckpt_path: Path, device: str, initial_std: float) -> None:
    """Warm-start Actor, Critic, WorldModel/EstNet, and norms across obs/priv expansions (e.g. 65D->69D, 51D->65D)."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    src = ckpt['model']
    dst = model.state_dict()
    src_f = int(src['obs_norm.mean'].shape[0]) if 'obs_norm.mean' in src else int(ckpt.get('frame_size', 0))
    dst_f = int(getattr(model, 'frame_size', src_f))
    src_p = int(src['priv_norm.mean'].shape[0]) if 'priv_norm.mean' in src else int(ckpt.get('privileged_size', 0))
    dst_p = int(getattr(model, 'privileged_size', src_p))
    src_has_qerr = bool(ckpt.get('include_q_err', src_f >= 65))
    dst_has_qerr = dst_f >= 65

    def _copy_frame_slice(src_slice: torch.Tensor, dst_slice: torch.Tensor, zero_dst: bool = True) -> None:
        if zero_dst:
            dst_slice.zero_()
        n_src = min(src_slice.shape[-1], dst_slice.shape[-1])
        if (not src_has_qerr) and dst_has_qerr and src_slice.shape[-1] >= 28 and dst_slice.shape[-1] >= 42:
            # 51D->65D/69D inserts q_err(14) at index 28
            dst_slice[..., :28].copy_(src_slice[..., :28])
            rem = min(src_slice.shape[-1] - 28, dst_slice.shape[-1] - 42)
            if rem > 0:
                dst_slice[..., 42 : 42 + rem].copy_(src_slice[..., 28 : 28 + rem])
        else:
            dst_slice[..., :n_src].copy_(src_slice[..., :n_src])

    def _copy_mid_pad(src_t: torch.Tensor, dst_t: torch.Tensor, pre: int, tail: int, frame_len: int = 0) -> None:
        # Preserve default init on newly added cols (e.g. LayerNorm weight=1, bias=0; Linear=0)
        if dst_t.ndim == 2:
            dst_t.zero_()
        if frame_len > 0 and src_f > 0:
            if pre > 0:
                dst_t[..., :pre].copy_(src_t[..., :pre])
            _copy_frame_slice(
                src_t[..., pre : pre + src_f],
                dst_t[..., pre : pre + frame_len],
                zero_dst=False,
            )
            if tail > 0:
                dst_t[..., pre + frame_len : pre + frame_len + tail].copy_(
                    src_t[..., pre + src_f : pre + src_f + tail]
                )
        else:
            if pre > 0:
                dst_t[..., :pre].copy_(src_t[..., :pre])
            if tail > 0:
                pad = dst_t.shape[-1] - src_t.shape[-1]
                dst_t[..., pre + pad : pre + pad + tail].copy_(src_t[..., pre : pre + tail])

    loaded, padded = 0, 0
    with torch.no_grad():
        for k, v in src.items():
            if k not in dst:
                continue
            if k == 'logstd':
                dst[k].fill_(math.log(max(float(initial_std), 0.05)))
                continue
            dt = dst[k]
            if dt.shape == v.shape:
                dt.copy_(v)
                loaded += 1
                continue
            if src_f <= 0 or dst_f <= src_f and dt.shape == v.shape:
                continue
            df = dst_f - src_f
            # 1. 1D RunningNorm buffers
            if k in ('obs_norm.mean', 'obs_norm.var') and v.ndim == 1 and dt.shape[0] > v.shape[0]:
                _copy_frame_slice(v, dt, zero_dst=(k == 'obs_norm.mean'))
                padded += 1
            elif k in ('priv_norm.mean', 'priv_norm.var') and v.ndim == 1 and dt.shape[0] > v.shape[0]:
                dt[: v.shape[0]].copy_(v)
                padded += 1
            # 2. Causal Conv1d first layer weights (out, frame_size, kernel_size)
            elif (
                v.ndim == 3
                and dt.ndim == 3
                and dt.shape[0] == v.shape[0]
                and dt.shape[2] == v.shape[2]
                and v.shape[1] == src_f
                and dt.shape[1] == dst_f
            ):
                _copy_frame_slice(v.transpose(1, 2), dt.transpose(1, 2), zero_dst=True)
                padded += 1
            # 3. FlexWM raw_skip_proj.0.weight (out, k_skip * frame_size)
            elif (
                k == 'raw_skip_proj.0.weight'
                and v.ndim == 2
                and dt.ndim == 2
                and dt.shape[0] == v.shape[0]
                and src_f > 0
                and v.shape[1] % src_f == 0
                and dt.shape[1] % dst_f == 0
                and (v.shape[1] // src_f) == (dt.shape[1] // dst_f)
            ):
                k_skip = v.shape[1] // src_f
                _copy_frame_slice(v.reshape(v.shape[0], k_skip, src_f), dt.reshape(dt.shape[0], k_skip, dst_f))
                padded += 1
            # 4. Encoder/skip trunks: [tcn_flat, frame(F)]
            elif (
                k in (
                    'encoder_trunk.0.weight',
                    'ema_encoder_trunk.0.weight',
                    'cenet_trunk.0.weight',
                    'est_mlp.0.weight',
                )
                and v.ndim == 2
                and dt.ndim == 2
                and dt.shape[0] == v.shape[0]
                and df > 0
                and dt.shape[1] == v.shape[1] + df
            ):
                _copy_mid_pad(v, dt, v.shape[1] - src_f, 0, frame_len=dst_f)
                padded += 1
            # 5. Actor MLP (Models / HIMDreamWaQ)
            elif k == 'actor_mlp.0.weight' and v.ndim == 2 and dt.ndim == 2 and dt.shape[0] == v.shape[0] and df > 0 and dt.shape[1] == v.shape[1] + df:
                tail = int(getattr(model, 'est_size', 0)) + (
                    int(getattr(model, 'latent_dim', 0)) if hasattr(model, 'z_gate_head') else 0
                )
                _copy_mid_pad(v, dt, v.shape[1] - src_f - tail, tail, frame_len=dst_f)
                padded += 1
            # 6. FlexWM Soft-MoE actor input layers: [raw_skip_dim, tcn_flat, frame(F), deter, z, est, f_wm]
            elif (
                k in ('actor_moe.in_norm.weight', 'actor_moe.in_norm.bias', 'actor_moe.router.weight', 'actor_moe.stem.0.weight')
                and dt.shape[:-1] == v.shape[:-1]
                and df > 0
                and dt.shape[-1] == v.shape[-1] + df
                and hasattr(model, 'actor_moe')
            ):
                tail = int(model.deter_dim + model.latent_dim + model.est_size + model.f_wm_dim)
                pre = v.shape[-1] - src_f - tail
                _copy_mid_pad(v, dt, pre, tail, frame_len=dst_f)
                padded += 1
            # 7. FlexWM latent_action_head.0.weight: [deter, z, cmd(3->7), prev_act]
            elif (
                k == 'latent_action_head.0.weight'
                and v.ndim == 2
                and dt.ndim == 2
                and dt.shape[0] == v.shape[0]
                and dt.shape[1] > v.shape[1]
            ):
                tail = int(getattr(model, 'action_size', 14))
                _copy_mid_pad(v, dt, v.shape[1] - tail, tail, frame_len=0)
                padded += 1
            # 8. Critic MLP: [critic_tcn_flat, frame(F), priv(P)]
            elif k == 'critic_mlp.0.weight' and v.ndim == 2 and dt.ndim == 2 and dt.shape[0] == v.shape[0] and dt.shape[1] >= v.shape[1]:
                dp = max(0, dst_p - src_p)
                if df > 0 or dp > 0:
                    pre = v.shape[1] - src_f - src_p
                    dt.zero_()
                    if pre > 0:
                        dt[:, :pre].copy_(v[:, :pre])
                    if src_f > 0:
                        _copy_frame_slice(v[:, pre : pre + src_f], dt[:, pre : pre + dst_f], zero_dst=False)
                    if src_p > 0:
                        dt[:, pre + dst_f : pre + dst_f + src_p].copy_(v[:, pre + src_f : pre + src_f + src_p])
                else:
                    dt.zero_()
                    dt[:, : v.shape[1]].copy_(v)
                padded += 1
    model.load_state_dict(dst)
    print(f"[warm-start] loaded {loaded} tensors (+{padded} expanded critic/obs/wm tensors) from {ckpt_path}", flush=True)


def train_autonomous(
    cfg: AutonomousTrainConfig,
    out_dir: Path,
    resume: Path | None = None,
    init_from: Path | None = None,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(cfg.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        torch.set_float32_matmul_precision('high')
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True

    env = AutonomousPhaseEnv(
        n=cfg.envs,
        hardware=cfg.hardware,
        task=cfg.task,
        dr=cfg.dr,
        reward_config=cfg.reward,
        device=device,
        plate_solver=cfg.plate_solver,
        seed=cfg.seed,
        noise=True,
        rom_tangent_interval=cfg.rom_tangent_interval,
        zero_copy_step=True,
    )
    is_flexwm = cfg.arch.lower() == 'flexwm'
    use_compile = bool(cfg.compile_model and device == 'cuda')
    use_cuda_graph = bool(cfg.cuda_graph and device == 'cuda' and (not use_compile))
    if is_flexwm:
        wm_cfg = WorldModelConfig(
            imagine_horizon=int(cfg.wm_horizon),
            plan_horizon=int(cfg.plan_horizon),
            num_experts=int(cfg.moe_experts),
            moe_bal_coef=float(cfg.moe_bal_coef),
            moe_z2_coef=float(cfg.moe_z2_coef),
            est_coef=float(cfg.est_coef),
            rec_coef=float(cfg.wm_rec_coef),
            cmd_dim=7 if bool(cfg.task.include_path_obs) else 3,
        )
        model: ProprioceptiveEstimatorActorCritic | ProprioWorldModelActorCritic = ProprioWorldModelActorCritic(
            frame_size=env.frame_size,
            history_len=env.history_len,
            privileged_size=env.privileged_size,
            est_size=env.est_size,
            action_size=env.action_size,
            initial_std=cfg.initial_std,
            config=wm_cfg,
        ).to(device)
        adam_kw = {'fused': True} if device == 'cuda' else {}
        optimizer = torch.optim.Adam(model.policy_parameters(), lr=cfg.lr, eps=1e-5, **adam_kw)
        wm_optimizer: torch.optim.Optimizer | None = torch.optim.Adam(
            model.world_model_parameters(), lr=cfg.wm_lr, eps=1e-5, **adam_kw
        )
    else:
        model = ProprioceptiveEstimatorActorCritic(
            frame_size=env.frame_size,
            history_len=env.history_len,
            privileged_size=env.privileged_size,
            est_size=env.est_size,
            action_size=env.action_size,
            initial_std=cfg.initial_std,
        ).to(device)
        if use_cuda_graph:
            lr_init = torch.tensor(float(cfg.lr), device=device, dtype=torch.float32)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr_init, eps=1e-5, fused=True, capturable=True)
        else:
            adam_kw = {'fused': True} if device == 'cuda' else {}
            optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5, **adam_kw)
        wm_optimizer = None

    start_rollout = 0
    total_samples = 0
    if resume is not None:
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'])
        if 'optimizer' in ckpt:
            optimizer.load_state_dict(ckpt['optimizer'])
            if use_cuda_graph and (not is_flexwm):
                for pg in optimizer.param_groups:
                    pg['capturable'] = True
                    pg['fused'] = True
                    if not isinstance(pg['lr'], torch.Tensor):
                        pg['lr'] = torch.tensor(float(pg['lr']), device=device, dtype=torch.float32)
                    else:
                        pg['lr'] = pg['lr'].to(device=device, dtype=torch.float32)
            else:
                for pg in optimizer.param_groups:
                    pg['capturable'] = False
                    if isinstance(pg.get('lr'), torch.Tensor):
                        pg['lr'] = float(pg['lr'].item())
        if wm_optimizer is not None and ckpt.get('wm_optimizer') is not None:
            wm_optimizer.load_state_dict(ckpt['wm_optimizer'])
        start_rollout = int(ckpt.get('rollout', 0))
        total_samples = int(ckpt.get('samples', 0))
        env.set_stage(int(ckpt.get('stage', cfg.task.stage)))
    elif init_from is not None:
        _load_warm_start(model, init_from, device, cfg.initial_std)
        if isinstance(model, ProprioWorldModelActorCritic):
            model.update_ema_target(momentum=0.0)

    sym_perm = torch.tensor([1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 10, 11, 12, 13], device=device, dtype=torch.long)
    sym_sign = torch.tensor([1.0] * 10 + [-1.0] * 4, device=device, dtype=torch.float32)
    est_sym_sign = torch.tensor([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0], device=device, dtype=torch.float32)
    logstd_ceil = max(math.log(0.48), math.log(max(cfg.initial_std, 0.05)))
    vx_scale_mm = max(50.0, cfg.task.vx_max_mm_s)

    c_dims = (
        (model.ctx_in, model.deter_dim, model.latent_dim, model.est_size, model.f_wm_dim)
        if isinstance(model, ProprioWorldModelActorCritic)
        else None
    )
    num_experts = int(model.cfg.num_experts) if isinstance(model, ProprioWorldModelActorCritic) else 1
    moe_bal_coef = float(model.cfg.moe_bal_coef) if isinstance(model, ProprioWorldModelActorCritic) else 0.0
    moe_z2_coef = float(model.cfg.moe_z2_coef) if isinstance(model, ProprioWorldModelActorCritic) else 0.0
    inv_log_experts = 1.0 / max(math.log(max(num_experts, 2)), 1e-6)
    sym_aug = bool(cfg.symmetry_aug)
    inc_q_err = bool(cfg.task.include_q_err)
    inc_path_obs = bool(cfg.task.include_path_obs)
    clip_eps = float(cfg.clip_eps)
    val_coef = float(cfg.value_coef)

    def _ppo_mb_loss(
        ob_s: torch.Tensor,
        pr_s: torch.Tensor,
        es_s: torch.Tensor,
        la_s: torch.Tensor,
        ret_s: torch.Tensor,
        adv_s: torch.Tensor,
        old_lp: torch.Tensor,
        old_loc: torch.Tensor,
        old_std: torch.Tensor,
        val_old_o: torch.Tensor,
        val_old_m: torch.Tensor,
        pack_o: torch.Tensor,
        pack_m: torch.Tensor,
        ent_coef_t: torch.Tensor,
        est_w_t: torch.Tensor,
        mo_s: torch.Tensor | None = None,
        mp_s: torch.Tensor | None = None,
        me_s: torch.Tensor | None = None,
        ml_s: torch.Tensor | None = None,
    ):
        k_sub = ob_s.shape[0]
        if sym_aug:
            if mo_s is None or mp_s is None or me_s is None or ml_s is None:
                with torch.no_grad():
                    mo_s, mp_s, me_s, ml_s = mirror_autonomous_batch(
                        ob_s, pr_s, es_s, la_s, include_q_err=inc_q_err, include_path_obs=inc_path_obs
                    )
            ob_mb = torch.cat((ob_s, mo_s), dim=0)
            pr_mb = torch.cat((pr_s, mp_s), dim=0)
            es_mb = torch.cat((es_s, me_s), dim=0)
            la_mb = torch.cat((la_s, ml_s), dim=0)
            ret_mb = torch.cat((ret_s, ret_s), dim=0)
            val_old = torch.cat((val_old_o, val_old_m), dim=0)
        else:
            ob_mb, pr_mb, es_mb, la_mb, ret_mb, val_old = ob_s, pr_s, es_s, la_s, ret_s, val_old_o

        if is_flexwm:
            assert isinstance(model, ProprioWorldModelActorCritic) and c_dims is not None
            pack_mb = torch.cat((pack_o, pack_m), dim=0) if sym_aug else pack_o
            ctx_m, h_m, z_m, est_m, fwm_m = pack_mb.split(c_dims, dim=-1)
            wc_mb = WorldFeatureCache(
                ctx_enc=ctx_m,
                h=h_m,
                z=z_m,
                est_pred=est_m,
                f_wm=fwm_m,
                raw_skip=pack_mb.new_empty((ob_mb.shape[0], 0)),
            )
            new_logp_r, ent_r, new_val_r, loc_r, std_r, est_r, router_w_r = model.evaluate_from_world_cache(
                ob_mb, pr_mb, la_mb, wc_mb
            )
        else:
            new_logp_r, ent_r, new_val_r, loc_r, std_r, est_r = model.evaluate_full_dist(ob_mb, pr_mb, la_mb)
            router_w_r = None

        return _ppo_loss_from_eval(
            k_sub, new_logp_r, ent_r, new_val_r, loc_r, std_r, est_r, router_w_r,
            es_mb, ret_mb, adv_s, old_lp, old_loc, old_std, val_old, ent_coef_t, est_w_t,
        )

    def _ppo_loss_from_eval(
        k_sub: int,
        new_logp_r: torch.Tensor,
        ent_r: torch.Tensor,
        new_val_r: torch.Tensor,
        loc_r: torch.Tensor,
        std_r: torch.Tensor,
        est_r: torch.Tensor,
        router_w_r: torch.Tensor | None,
        es_mb: torch.Tensor,
        ret_mb: torch.Tensor,
        adv_s: torch.Tensor,
        old_lp: torch.Tensor,
        old_loc: torch.Tensor,
        old_std: torch.Tensor,
        val_old: torch.Tensor,
        ent_coef_t: torch.Tensor,
        est_w_t: torch.Tensor,
    ):
        new_logp = new_logp_r.float()
        ent = ent_r.float()
        new_val = new_val_r.float()
        loc = loc_r.float()
        std = std_r.float()
        est_pred = est_r.float()

        # Strictly on-policy PPO ratio & exact closed-form Gaussian KL (zero off-policy mirrored distortion!)
        log_ratio = (new_logp[:k_sub] - old_lp).clamp(-8.0, 8.0)
        ratio = log_ratio.exp()
        new_loc, new_std = loc[:k_sub], std[:k_sub]
        kl = (
            torch.log((new_std / old_std).clamp_min(1e-6))
            + (old_std.square() + (old_loc - new_loc).square()) / (2.0 * new_std.square().clamp_min(1e-8))
            - 0.5
        ).sum(-1).mean()
        clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mean()

        surr1 = ratio * adv_s
        surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_s
        pol_loss = -torch.minimum(surr1, surr2).mean()

        val_clip = val_old + (new_val - val_old).clamp(-clip_eps, clip_eps)
        v_loss = 0.5 * torch.maximum((new_val - ret_mb).square(), (val_clip - ret_mb).square()).mean()
        ent_mean = ent[:k_sub].mean()

        # Supervised proprioceptive EstNet loss (for legacy estnet; FlexWM updates world model separately!)
        est_loss = F.smooth_l1_loss(est_pred, es_mb, beta=0.15)
        if is_flexwm:
            loss = pol_loss + val_coef * v_loss - ent_coef_t * ent_mean
        else:
            loss = pol_loss + val_coef * v_loss + est_w_t * est_loss - ent_coef_t * ent_mean

        if sym_aug:
            loc_tgt = new_loc[:, sym_perm] * sym_sign
            sym_loss = (
                (loc[k_sub:] - loc_tgt).square().mean()
                + 0.25 * (new_val[k_sub:] - new_val[:k_sub]).square().mean()
            )
            if not is_flexwm:
                sym_loss = sym_loss + 0.25 * (est_pred[k_sub:] - est_pred[:k_sub] * est_sym_sign).square().mean()
            loss = loss + 0.50 * sym_loss

        if is_flexwm and router_w_r is not None:
            router_orig = router_w_r[:k_sub].float()
            p_bar = router_orig.mean(dim=0)
            moe_bal_loss = float(num_experts) * p_bar.square().sum() - 1.0
            loss = loss + moe_bal_coef * moe_bal_loss
            if sym_aug:
                router_mirr = router_w_r[k_sub:].float()
                moe_z2_loss = (router_mirr - router_orig.detach()).square().mean()
                loss = loss + moe_z2_coef * moe_z2_loss
                moe_z2_mb = (router_mirr - router_orig).abs().mean().detach()
            else:
                moe_z2_mb = torch.zeros((), device=device, dtype=torch.float32)
            with torch.no_grad():
                r_ent = -(router_orig * router_orig.clamp_min(1e-8).log()).sum(dim=-1).mean()
                r_ent_norm = r_ent * inv_log_experts
            moe_out = (p_bar.detach(), r_ent_norm.detach(), moe_z2_mb)
        else:
            moe_out = None

        with torch.no_grad():
            e_err = (est_pred - es_mb).abs()
            vx_mae = e_err[:, 0].mean() * vx_scale_mm
            wall_mae = e_err[:, 3].mean()
            drag_mae = e_err[:, 5].mean()
            stats = torch.stack((kl, clip_frac, ent_mean, v_loss, est_loss, vx_mae, wall_mae, drag_mae)).detach()

        return loss, kl.detach(), stats, moe_out

    # Compile actual hot-path methods with static shapes (dynamic=False) when --compile is explicitly requested:
    mark_cg_step = getattr(getattr(torch, 'compiler', None), 'cudagraph_mark_step_begin', None)
    if is_flexwm:
        assert isinstance(model, ProprioWorldModelActorCritic)
        sample_fn = torch.compile(model.sample_with_mean, dynamic=False) if use_compile else model.sample_with_mean
        wm_cache_fn = torch.compile(model.cache_world_features, dynamic=False) if use_compile else model.cache_world_features
        ref_eval_fn = torch.compile(model.evaluate_from_world_cache, dynamic=False) if use_compile else model.evaluate_from_world_cache
        wm_loss_fn = (
            torch.compile(model.compute_world_model_losses, dynamic=False, mode='reduce-overhead')
            if use_compile
            else model.compute_world_model_losses
        )
    else:
        sample_fn = torch.compile(model.sample, dynamic=False) if use_compile else model.sample
        wm_cache_fn = None
        ref_eval_fn = torch.compile(model.evaluate_full_dist, dynamic=False) if use_compile else model.evaluate_full_dist
        wm_loss_fn = None
    ppo_mb_fn = torch.compile(_ppo_mb_loss, dynamic=False) if use_compile else _ppo_mb_loss
    amp_ctx = (
        (lambda: torch.amp.autocast('cuda', dtype=torch.bfloat16))
        if (cfg.amp_bf16 and device == 'cuda')
        else nullcontext
    )

    H, N = cfg.horizon, cfg.envs
    base_b = H * N
    total_b = (2 * base_b) if sym_aug else base_b
    mb_size = max(64, total_b // cfg.minibatches)
    half_mb = max(1, min(base_b, mb_size // 2)) if sym_aug else max(1, min(base_b, mb_size))
    full_mb = (2 * half_mb) if sym_aug else half_mb

    obs_buf_dtype = torch.bfloat16 if (cfg.amp_bf16 and device == 'cuda') else torch.float32
    obs_buf = torch.zeros((H, N, env.history_len, env.frame_size), device=device, dtype=obs_buf_dtype)
    priv_buf = torch.zeros((H, N, env.privileged_size), device=device, dtype=torch.float32)
    est_buf = torch.zeros((H, N, env.est_size), device=device, dtype=torch.float32)
    lat_buf = torch.zeros((H, N, env.action_size), device=device, dtype=torch.float32)
    act_buf = torch.empty((H, N, env.action_size), device=device, dtype=torch.float32) if is_flexwm else None
    mu_buf = torch.empty((H, N, env.action_size), device=device, dtype=torch.float32) if is_flexwm else None
    risk_buf = torch.empty((H, N, 3), device=device, dtype=torch.float32) if is_flexwm else None
    next_risk_buf = torch.empty((H, N, 3), device=device, dtype=torch.float32) if is_flexwm else None
    cur_risk = torch.zeros((N, 3), device=device, dtype=torch.float32) if is_flexwm else None
    rew_buf = torch.empty((H, N), device=device, dtype=torch.float32)
    val_buf = torch.empty((H, N), device=device, dtype=torch.float32)
    nval_buf = torch.empty((H, N), device=device, dtype=torch.float32)
    term_buf = torch.empty((H, N), device=device, dtype=torch.bool)
    trunc_buf = torch.empty((H, N), device=device, dtype=torch.bool)
    zero_n = torch.zeros((N,), device=device, dtype=torch.float32)

    # Static flat views & persistent rollout buffers (fixed data_ptr across rollouts for CUDAGraph!)
    f_obs = obs_buf.reshape(base_b, env.history_len, env.frame_size)
    f_priv = priv_buf.reshape(base_b, env.privileged_size)
    f_est = est_buf.reshape(base_b, env.est_size)
    f_lat = lat_buf.reshape(base_b, env.action_size)
    f_adv = torch.zeros((base_b,), device=device, dtype=torch.float32)
    f_ret = torch.zeros((base_b,), device=device, dtype=torch.float32)
    f_logp = torch.zeros((base_b,), device=device, dtype=torch.float32)
    f_val = torch.zeros((total_b,), device=device, dtype=torch.float32)
    f_val_m = f_val[base_b:] if sym_aug else f_val[:0]
    f_loc = torch.zeros((base_b, env.action_size), device=device, dtype=torch.float32)
    f_std = torch.full((base_b, env.action_size), max(float(cfg.initial_std), 0.1), device=device, dtype=torch.float32)

    # VRAM-safe once-per-rollout Z2 mirror precomputation (replaces 120x+ redundant mirror calls!)
    mirror_bytes = base_b * (
        env.history_len * env.frame_size * obs_buf.element_size()
        + (env.privileged_size + env.est_size + env.action_size) * 4
    )
    precompute_mirror = bool(sym_aug and mirror_bytes <= 1024 * 1024 * 1024)
    if precompute_mirror:
        m_obs_buf: torch.Tensor | None = torch.zeros_like(f_obs)
        m_priv_buf: torch.Tensor | None = torch.zeros_like(f_priv)
        m_est_buf: torch.Tensor | None = torch.zeros_like(f_est)
        m_lat_buf: torch.Tensor | None = torch.zeros_like(f_lat)
        mir_obs_p, mir_obs_s, mir_priv_p, mir_priv_s, mir_est_s, mir_lat_p, mir_lat_s = _get_mirror_tables(
            obs_buf.device, inc_q_err, env.privileged_size, include_path_obs=inc_path_obs
        )
        mir_obs_s_cast = mir_obs_s.to(dtype=obs_buf_dtype)
    else:
        m_obs_buf = m_priv_buf = m_est_buf = m_lat_buf = None
        mir_obs_p = mir_obs_s_cast = mir_priv_p = mir_priv_s = mir_est_s = mir_lat_p = mir_lat_s = None

    cache_dtype = torch.bfloat16 if (cfg.amp_bf16 and device == 'cuda') else torch.float32
    grad_params = model.policy_parameters() if is_flexwm else list(model.parameters())
    ent_coef_t = torch.tensor(float(cfg.entropy_coef), device=device, dtype=torch.float32)
    est_w_t = torch.tensor(float(cfg.est_coef), device=device, dtype=torch.float32)
    opt_stats = torch.zeros(8, device=device, dtype=torch.float32)
    ep_kl_t = torch.zeros((), device=device, dtype=torch.float32)
    empty_pack = torch.empty((0, 0), device=device, dtype=cache_dtype)
    empty_val = torch.empty((0,), device=device, dtype=torch.float32)

    # Native torch.cuda.CUDAGraph capture (zero Triton required — full Windows Blackwell/Ada/Ampere support!)
    cg_sample: torch.cuda.CUDAGraph | None = None
    cg_value: torch.cuda.CUDAGraph | None = None
    cg_ref_eval: torch.cuda.CUDAGraph | None = None
    cg_ppo: torch.cuda.CUDAGraph | None = None
    cg_s_obs = cg_s_priv = cg_s_act = cg_s_lat = cg_s_val = cg_s_det = None
    cg_v_obs = cg_v_priv = cg_v_out = None
    cg_sub = cg_ref_lp = cg_ref_val = cg_ref_loc = cg_ref_std = None

    if use_cuda_graph:
        cg_stream = torch.cuda.Stream()
        cg_s_obs = torch.zeros((N, env.history_len, env.frame_size), device=device, dtype=torch.float32)
        cg_s_priv = torch.zeros((N, env.privileged_size), device=device, dtype=torch.float32)
        cg_v_obs = torch.zeros((N, env.history_len, env.frame_size), device=device, dtype=torch.float32)
        cg_v_priv = torch.zeros((N, env.privileged_size), device=device, dtype=torch.float32)
        try:
            cg_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(cg_stream):
                with torch.no_grad(), amp_ctx():
                    for _ in range(2):
                        if is_flexwm:
                            assert isinstance(model, ProprioWorldModelActorCritic)
                            _ = model.sample_with_mean(cg_s_obs, cg_s_priv)
                        else:
                            _ = model.sample(cg_s_obs, cg_s_priv)
                        _ = model.value(cg_v_obs, cg_v_priv)
            torch.cuda.current_stream().wait_stream(cg_stream)

            g_s = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_s, stream=cg_stream):
                with torch.no_grad(), amp_ctx():
                    if is_flexwm:
                        assert isinstance(model, ProprioWorldModelActorCritic)
                        cg_s_act, cg_s_lat, _, cg_s_val, cg_s_det = model.sample_with_mean(cg_s_obs, cg_s_priv)
                    else:
                        cg_s_act, cg_s_lat, _, cg_s_val = model.sample(cg_s_obs, cg_s_priv)
                        cg_s_det = None
            cg_sample = g_s

            g_v = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_v, stream=cg_stream):
                with torch.no_grad(), amp_ctx():
                    cg_v_out = model.value(cg_v_obs, cg_v_priv).float()
            cg_value = g_v
        except RuntimeError:
            cg_sample = None
            cg_value = None

        # Full CUDAGraph for estnet ref-eval + PPO update (gather + fwd + loss + bwd + clip + fused Adam + clamp)
        if (not is_flexwm) and (precompute_mirror or (not sym_aug)):
            cg_sub = torch.arange(half_mb, device=device, dtype=torch.long)
            cg_mb_obs = torch.zeros((full_mb, env.history_len, env.frame_size), device=device, dtype=obs_buf_dtype)
            cg_mb_priv = torch.zeros((full_mb, env.privileged_size), device=device, dtype=torch.float32)
            cg_mb_est = torch.zeros((full_mb, env.est_size), device=device, dtype=torch.float32)
            cg_mb_lat = torch.zeros((full_mb, env.action_size), device=device, dtype=torch.float32)
            cg_mb_ret = torch.zeros((full_mb,), device=device, dtype=torch.float32)
            cg_mb_val_old = torch.zeros((full_mb,), device=device, dtype=torch.float32)
            cg_mb_adv = torch.zeros((half_mb,), device=device, dtype=torch.float32)
            cg_mb_lp = torch.zeros((half_mb,), device=device, dtype=torch.float32)
            cg_mb_loc = torch.zeros((half_mb, env.action_size), device=device, dtype=torch.float32)
            cg_mb_std = torch.full((half_mb, env.action_size), 0.45, device=device, dtype=torch.float32)

            def _gather_ref_inputs() -> None:
                if sym_aug:
                    assert m_obs_buf is not None and m_priv_buf is not None and m_lat_buf is not None
                    torch.index_select(f_obs, 0, cg_sub, out=cg_mb_obs[:half_mb])
                    torch.index_select(m_obs_buf, 0, cg_sub, out=cg_mb_obs[half_mb:])
                    torch.index_select(f_priv, 0, cg_sub, out=cg_mb_priv[:half_mb])
                    torch.index_select(m_priv_buf, 0, cg_sub, out=cg_mb_priv[half_mb:])
                    torch.index_select(f_lat, 0, cg_sub, out=cg_mb_lat[:half_mb])
                    torch.index_select(m_lat_buf, 0, cg_sub, out=cg_mb_lat[half_mb:])
                else:
                    torch.index_select(f_obs, 0, cg_sub, out=cg_mb_obs)
                    torch.index_select(f_priv, 0, cg_sub, out=cg_mb_priv)
                    torch.index_select(f_lat, 0, cg_sub, out=cg_mb_lat)

            def _cg_ppo_one_step() -> None:
                _gather_ref_inputs()
                if sym_aug:
                    assert m_est_buf is not None
                    torch.index_select(f_est, 0, cg_sub, out=cg_mb_est[:half_mb])
                    torch.index_select(m_est_buf, 0, cg_sub, out=cg_mb_est[half_mb:])
                    torch.index_select(f_ret, 0, cg_sub, out=cg_mb_ret[:half_mb])
                    cg_mb_ret[half_mb:].copy_(cg_mb_ret[:half_mb])
                    torch.index_select(f_val, 0, cg_sub, out=cg_mb_val_old[:half_mb])
                    torch.index_select(f_val_m, 0, cg_sub, out=cg_mb_val_old[half_mb:])
                else:
                    torch.index_select(f_est, 0, cg_sub, out=cg_mb_est)
                    torch.index_select(f_ret, 0, cg_sub, out=cg_mb_ret)
                    torch.index_select(f_val, 0, cg_sub, out=cg_mb_val_old)
                torch.index_select(f_adv, 0, cg_sub, out=cg_mb_adv)
                torch.index_select(f_logp, 0, cg_sub, out=cg_mb_lp)
                torch.index_select(f_loc, 0, cg_sub, out=cg_mb_loc)
                torch.index_select(f_std, 0, cg_sub, out=cg_mb_std)

                optimizer.zero_grad(set_to_none=False)
                with amp_ctx():
                    new_lp, ent_r, new_v, loc_r, std_r, est_r = model.evaluate_full_dist(
                        cg_mb_obs, cg_mb_priv, cg_mb_lat
                    )
                    loss_g, kl_g, stats_g, _ = _ppo_loss_from_eval(
                        half_mb, new_lp, ent_r, new_v, loc_r, std_r, est_r, None,
                        cg_mb_est, cg_mb_ret, cg_mb_adv, cg_mb_lp, cg_mb_loc, cg_mb_std,
                        cg_mb_val_old, ent_coef_t, est_w_t,
                    )
                loss_g.backward()
                nn.utils.clip_grad_norm_(grad_params, cfg.max_grad_norm)
                optimizer.step()
                model.logstd.data.clamp_(-2.6, logstd_ceil)
                opt_stats.add_(stats_g)
                ep_kl_t.add_(kl_g)

            # Snapshot initial weights & optimizer state so warmup+capture is 100% side-effect free!
            param_snap = [p.detach().clone() for p in grad_params]
            opt_state_snap = {
                id(p): {k: v.detach().clone() for k, v in st.items() if isinstance(v, torch.Tensor)}
                for p, st in optimizer.state.items()
            }
            try:
                cg_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(cg_stream):
                    with torch.no_grad(), amp_ctx():
                        for _ in range(2):
                            _gather_ref_inputs()
                            _ = model.evaluate_full_dist(cg_mb_obs, cg_mb_priv, cg_mb_lat)
                    for _ in range(3):
                        _cg_ppo_one_step()
                torch.cuda.current_stream().wait_stream(cg_stream)

                g_ref = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_ref, stream=cg_stream):
                    with torch.no_grad(), amp_ctx():
                        _gather_ref_inputs()
                        _rlp, _, _rv, _rloc, _rstd, _ = model.evaluate_full_dist(cg_mb_obs, cg_mb_priv, cg_mb_lat)
                        cg_ref_lp = _rlp[:half_mb].float()
                        cg_ref_loc = _rloc[:half_mb].float()
                        cg_ref_std = _rstd[:half_mb].float()
                        cg_ref_val = _rv.float()
                cg_ref_eval = g_ref

                g_ppo = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_ppo, stream=cg_stream):
                    _cg_ppo_one_step()
                cg_ppo = g_ppo
                torch.cuda.current_stream().wait_stream(cg_stream)
            except RuntimeError:
                cg_ref_eval = None
                cg_ppo = None
            finally:
                # Restore weights & Adam state strictly IN-PLACE so all captured VRAM pointers remain identical!
                with torch.no_grad():
                    for p, snap in zip(grad_params, param_snap):
                        p.copy_(snap)
                        if p.grad is not None:
                            p.grad.zero_()
                    for p, st in optimizer.state.items():
                        saved_st = opt_state_snap.get(id(p))
                        for k, v in st.items():
                            if isinstance(v, torch.Tensor):
                                if saved_st is not None and k in saved_st:
                                    v.copy_(saved_st[k])
                                else:
                                    v.zero_()
                    opt_stats.zero_()
                    ep_kl_t.zero_()
                del param_snap, opt_state_snap

    write_json(out / 'config.json', {
        'schema': _schema_name(cfg),
        'arch': cfg.arch.lower(),
        'wm_config': asdict(model.cfg) if isinstance(model, ProprioWorldModelActorCritic) else None,
        'param_summary': model.parameter_summary() if isinstance(model, ProprioWorldModelActorCritic) else None,
        'include_q_err': bool(cfg.task.include_q_err),
        'include_path_obs': bool(cfg.task.include_path_obs),
        'hardware': cfg.hardware.to_dict(),
        'task': asdict(cfg.task),
        'dr': asdict(cfg.dr),
        'reward': asdict(cfg.reward),
        'train': {k: v for k, v in asdict(cfg).items() if k not in ('hardware', 'task', 'dr', 'reward')},
        'frame_size': env.frame_size,
        'privileged_size': env.privileged_size,
        'est_size': env.est_size,
        'action_size': env.action_size,
        'effective_plate_solver': env.c.plate_solver,
        'cuda_graph_steps': env.c.graph_steps,
        'cuda_graph_ppo': bool(cg_ppo is not None),
        'cuda_graph_sample': bool(cg_sample is not None),
        'device': device,
        'gpu': torch.cuda.get_device_name() if device == 'cuda' else 'cpu',
    })

    guard_names = ('joint_limit', 'tilt', 'height', 'wheel_clearance', 'nonfinite')

    obs, priv, est_tgt = env.obs, env.critic_obs, env.est_target
    current_lr = float(cfg.lr)
    best_stage = env.stage
    best_reward = -1e9
    history_log = []
    t_start = time.monotonic()

    # Prebuild static rollout telemetry buckets & masks once
    if cfg.task.diverse_v8:
        b_names = ('open', 'str', 'b90', 'scv', 'L90', 'U180', 'tap', 'Z2L', 'W3', 'grv', 'grs', 'soil')
    elif cfg.task.curved_pipes:
        b_names = ('open', 'straight', 'bend90', 'scurve', 'L_duct', 'soil')
    else:
        b_names = ('open', 'pipe', 'post_pipe', 'soil')
    nb = len(b_names)
    arc_buckets = (2, 3, 4, 5, 6, 7, 8) if cfg.task.diverse_v8 else (2, 3, 4)
    arc_mask_b = torch.tensor([bi in arc_buckets for bi in range(nb)], device=device, dtype=torch.bool)
    b_cnt = torch.zeros(nb, device=device, dtype=torch.float32)
    b_vx = torch.zeros(nb, device=device, dtype=torch.float32)
    b_yaw = torch.zeros(nb, device=device, dtype=torch.float32)
    b_ten = torch.zeros(nb, device=device, dtype=torch.float32)
    b_wall = torch.zeros(nb, device=device, dtype=torch.float32)
    b_slip = torch.zeros(nb, device=device, dtype=torch.float32)
    b_rlock = torch.zeros(nb, device=device, dtype=torch.float32)
    min_strip_z_t = torch.tensor(1.0, device=device, dtype=torch.float32)
    guard_totals = torch.zeros(len(guard_names), device=device, dtype=torch.long)
    arange_base = torch.arange(base_b, device=device, dtype=torch.long)

    for rollout in range(start_rollout + 1, start_rollout + cfg.rollouts + 1):
        prev_stage = env.stage
        if cfg.stage3_rollout > 0 and rollout >= cfg.stage3_rollout and env.stage < 3:
            ramp_n = int(getattr(cfg.dr, 'dr_ramp_rollouts', 20))
            env.set_stage(3, dr_scale=(1.0 / max(1, ramp_n)) if ramp_n > 0 else 1.0)
        elif cfg.stage2_rollout > 0 and rollout >= cfg.stage2_rollout and env.stage < 2:
            env.set_stage(2)
        if env.stage > prev_stage and cfg.stage_std_floor > 0.0:
            model.logstd.data.clamp_min_(math.log(cfg.stage_std_floor))
        if env.stage >= 3:
            ramp_n = int(getattr(cfg.dr, 'dr_ramp_rollouts', 20))
            if ramp_n > 0:
                s3_origin = cfg.stage3_rollout if cfg.stage3_rollout > 0 else (start_rollout + 1)
                env.set_dr_scale(min(1.0, max(1, rollout - s3_origin + 1) / float(ramp_n)))
            else:
                env.set_dr_scale(1.0)
        if env.stage > best_stage:
            best_stage = env.stage
            best_reward = -1e9

        progress = min(1.0, max(0.0, (rollout - start_rollout - 1) / max(1, cfg.rollouts - 1)))
        ent_floor = 0.16 * cfg.entropy_coef
        ent_coef = ent_floor + 0.5 * (cfg.entropy_coef - ent_floor) * (1.0 + math.cos(math.pi * progress))

        t0 = time.monotonic()
        b_cnt.zero_()
        b_vx.zero_()
        b_yaw.zero_()
        b_ten.zero_()
        b_wall.zero_()
        b_slip.zero_()
        b_rlock.zero_()
        has_rlock = False
        min_strip_z_t.fill_(1.0)
        guard_totals.zero_()

        with torch.no_grad():
            for t in range(H):
                model.obs_norm.update(obs[:, -1, :])
                model.priv_norm.update(priv)
                if cg_sample is not None:
                    assert cg_s_obs is not None and cg_s_priv is not None
                    assert cg_s_act is not None and cg_s_lat is not None and cg_s_val is not None
                    cg_s_obs.copy_(obs)
                    cg_s_priv.copy_(priv)
                    cg_sample.replay()
                    act, latent, val, det_act = cg_s_act, cg_s_lat, cg_s_val, cg_s_det
                else:
                    with amp_ctx():
                        if is_flexwm:
                            act, latent, _lp, val, det_act = sample_fn(obs, priv)
                        else:
                            act, latent, _lp, val = sample_fn(obs, priv)
                            det_act = None
                act_f = act.float()
                nobs, npriv, nest, rew, term, trunc, tobs, tpriv, info = env.step(act_f)
                done_m = term | trunc

                obs_buf[t] = obs
                priv_buf[t] = priv
                est_buf[t] = est_tgt
                lat_buf[t] = latent.float()
                if is_flexwm:
                    assert (
                        act_buf is not None
                        and mu_buf is not None
                        and risk_buf is not None
                        and next_risk_buf is not None
                        and cur_risk is not None
                        and det_act is not None
                    )
                    act_buf[t] = act_f
                    mu_buf[t] = det_act.float()
                    risk_buf[t] = cur_risk
                    next_risk = compute_risk_targets(info['wall_mean_n'], info['slip'], info['clearance'])
                    next_risk_buf[t] = next_risk
                    cur_risk = torch.where(done_m[:, None], 0.0, next_risk)
                rew_buf[t] = rew
                val_buf[t] = val.float()
                # Branchless zero-sync GAE bootstrap: exact V(tobs, tpriv) on (trunc & ~term), zero CPU sync!
                if cg_value is not None:
                    assert cg_v_obs is not None and cg_v_priv is not None and cg_v_out is not None
                    cg_v_obs.copy_(tobs)
                    cg_v_priv.copy_(tpriv)
                    cg_value.replay()
                    val_term = cg_v_out
                else:
                    with amp_ctx():
                        val_term = model.value(tobs, tpriv).float()
                nval_buf[t] = torch.where(trunc & (~term), val_term, zero_n)
                term_buf[t] = term
                trunc_buf[t] = trunc

                obs, priv, est_tgt = nobs, npriv, nest

                moving = info['cmd'][:, 2] < 0.5
                in_pipe = info['in_pipe']
                on_soil = (info['terrain_id'] == 2) & (~in_pipe)
                if cfg.task.diverse_v8:
                    pt = info['pipe_type']
                    open_hard = (info['terrain_id'] == 0) & (~in_pipe)
                    on_grv = (info['terrain_id'] == 3) & (~in_pipe)
                    on_grs = (info['terrain_id'] == 4) & (~in_pipe)
                    masks = (
                        open_hard & moving,
                        in_pipe & (pt == 1) & moving,
                        in_pipe & (pt == 2) & moving,
                        in_pipe & (pt == 3) & moving,
                        in_pipe & (pt == 4) & moving,
                        in_pipe & (pt == 5) & moving,
                        in_pipe & (pt == 6) & moving,
                        in_pipe & (pt == 7) & moving,
                        in_pipe & (pt == 8) & moving,
                        on_grv & moving,
                        on_grs & moving,
                        on_soil & moving,
                    )
                    if 'min_strip_z_m' in info:
                        min_strip_z_t = torch.minimum(min_strip_z_t, info['min_strip_z_m'].amin().float())
                elif cfg.task.curved_pipes:
                    pt = info['pipe_type']
                    open_hard = (info['terrain_id'] == 0) & (~in_pipe)
                    masks = (
                        open_hard & moving,
                        in_pipe & (pt == 1) & moving,
                        in_pipe & (pt == 2) & moving,
                        in_pipe & (pt == 3) & moving,
                        in_pipe & (pt == 4) & moving,
                        on_soil & moving,
                    )
                    if 'min_strip_z_m' in info:
                        min_strip_z_t = torch.minimum(min_strip_z_t, info['min_strip_z_m'].amin().float())
                else:
                    post_pipe = info['post_pipe'] & (~in_pipe)
                    open_hard = (info['terrain_id'] == 0) & (~in_pipe) & (~post_pipe)
                    masks = (open_hard & moving, in_pipe & moving, post_pipe & moving, on_soil & moving)
                rlock_t = info.get('ratchet_lock_pct')
                if rlock_t is not None:
                    has_rlock = True
                # Single fused FP32 matmul accumulates all 12 regime buckets x 7 metrics (zero FP64 on CUDA!)
                m_mat = torch.stack(masks, dim=0).float()  # [nb, N]
                b_cnt.add_(m_mat.sum(-1))
                use_arc_m = (cfg.task.diverse_v8 or cfg.task.curved_pipes) and ('arc_vel' in info)
                bv_clean = torch.nan_to_num(info['body_vel'][:, 0].float(), nan=0.0, posinf=0.0, neginf=0.0)
                if use_arc_m:
                    vx_b = m_mat @ bv_clean
                    va_b = m_mat @ torch.nan_to_num(info['arc_vel'].float(), nan=0.0, posinf=0.0, neginf=0.0)
                    b_vx.add_(torch.where(arc_mask_b, va_b, vx_b))
                else:
                    b_vx.add_(m_mat @ bv_clean)
                metric_cols = [
                    info['yaw_rms_deg'].float(),
                    info['ten_act'].float(),
                    info['wall_mean_n'].float(),
                    info['slip'].float(),
                ]
                if rlock_t is not None:
                    metric_cols.append((rlock_t * 100.0).float())
                m_vals = torch.nan_to_num(torch.stack(metric_cols, dim=-1), nan=0.0, posinf=0.0, neginf=0.0)
                m_sums = m_mat @ m_vals  # [nb, 4 or 5]
                b_yaw.add_(m_sums[:, 0])
                b_ten.add_(m_sums[:, 1])
                b_wall.add_(m_sums[:, 2])
                b_slip.add_(m_sums[:, 3])
                if rlock_t is not None:
                    b_rlock.add_(m_sums[:, 4])
                g_list = [env.last_guard_reasons.get(gname) for gname in guard_names]
                if all(g is not None for g in g_list):
                    guard_totals.add_(torch.stack(g_list, dim=0).sum(-1))
                else:
                    for gi, gmask in enumerate(g_list):
                        if gmask is not None:
                            guard_totals[gi].add_(gmask.sum())

            # Exact GAE bootstrap: non-done step t uses val_buf[t+1]; final step H-1 uses V(obs_H)
            done_all = term_buf | trunc_buf
            if H > 1:
                nval_buf[:-1] = torch.where(done_all[:-1], nval_buf[:-1], val_buf[1:])
            if cg_value is not None:
                assert cg_v_obs is not None and cg_v_priv is not None and cg_v_out is not None
                cg_v_obs.copy_(obs)
                cg_v_priv.copy_(priv)
                cg_value.replay()
                last_val = cg_v_out
            else:
                with amp_ctx():
                    last_val = model.value(obs, priv).float()
            nval_buf[-1] = torch.where(done_all[-1], nval_buf[-1], last_val)

            adv, ret = advantages(rew_buf, val_buf, nval_buf, term_buf, trunc_buf, cfg.gamma, cfg.gae_lambda)
            adv = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
            f_adv.copy_(adv.reshape(base_b))
            f_ret.copy_(ret.reshape(base_b))

        if device == 'cuda':
            torch.cuda.synchronize()
        t_sim = time.monotonic() - t0
        min_strip_z_roll = float(min_strip_z_t.item())
        total_samples += H * N

        t_opt0 = time.monotonic()

        # Precompute Z2 mirror ONCE per rollout directly into persistent buffers (zero temp allocs!)
        if precompute_mirror:
            assert (
                m_obs_buf is not None and m_priv_buf is not None
                and m_est_buf is not None and m_lat_buf is not None
                and mir_obs_p is not None and mir_obs_s_cast is not None
                and mir_priv_p is not None and mir_priv_s is not None
                and mir_est_s is not None and mir_lat_p is not None and mir_lat_s is not None
            )
            with torch.no_grad():
                torch.index_select(f_obs, -1, mir_obs_p, out=m_obs_buf)
                m_obs_buf.mul_(mir_obs_s_cast)
                torch.index_select(f_priv, -1, mir_priv_p, out=m_priv_buf)
                m_priv_buf.mul_(mir_priv_s)
                torch.mul(f_est, mir_est_s, out=m_est_buf)
                torch.index_select(f_lat, -1, mir_lat_p, out=m_lat_buf)
                m_lat_buf.mul_(mir_lat_s)
                model.obs_norm.update(m_obs_buf[:, -1, :].float())
                model.priv_norm.update(m_priv_buf)

        # Precompute reference policy stats (+ once-per-rollout packed contiguous BF16 WM feature cache)
        if is_flexwm:
            assert isinstance(model, ProprioWorldModelActorCritic) and wm_cache_fn is not None and c_dims is not None
            c_pack: torch.Tensor | None = torch.empty((total_b, sum(c_dims)), device=device, dtype=cache_dtype)
        else:
            c_pack = None

        with torch.no_grad():
            for s0 in range(0, base_b, half_mb):
                s1 = min(base_b, s0 + half_mb)
                k = s1 - s0
                if cg_ref_eval is not None and k == half_mb:
                    assert (
                        cg_sub is not None and cg_ref_lp is not None
                        and cg_ref_loc is not None and cg_ref_std is not None and cg_ref_val is not None
                    )
                    cg_sub.copy_(arange_base[s0:s1])
                    cg_ref_eval.replay()
                    f_logp[s0:s1].copy_(cg_ref_lp)
                    f_loc[s0:s1].copy_(cg_ref_loc)
                    f_std[s0:s1].copy_(cg_ref_std)
                    f_val[s0:s1].copy_(cg_ref_val[:k])
                    if sym_aug:
                        f_val_m[s0:s1].copy_(cg_ref_val[k:])
                    continue

                ob = f_obs[s0:s1]
                pr = f_priv[s0:s1]
                es = f_est[s0:s1]
                la = f_lat[s0:s1]
                if sym_aug:
                    if precompute_mirror:
                        assert m_obs_buf is not None and m_priv_buf is not None and m_lat_buf is not None
                        mo, mp, ml = m_obs_buf[s0:s1], m_priv_buf[s0:s1], m_lat_buf[s0:s1]
                    else:
                        mo, mp, _, ml = mirror_autonomous_batch(
                            ob, pr, es, la, include_q_err=inc_q_err, include_path_obs=inc_path_obs
                        )
                        model.obs_norm.update(mo[:, -1, :].float())
                        model.priv_norm.update(mp)
                    ob_in = torch.cat((ob, mo), dim=0)
                    pr_in = torch.cat((pr, mp), dim=0)
                    la_in = torch.cat((la, ml), dim=0)
                else:
                    ob_in, pr_in, la_in = ob, pr, la
                with amp_ctx():
                    use_c = (k == half_mb)
                    if is_flexwm:
                        assert isinstance(model, ProprioWorldModelActorCritic) and wm_cache_fn is not None and c_pack is not None
                        wc_mb = (wm_cache_fn if use_c else model.cache_world_features)(ob_in, include_raw_skip=False)
                        packed_mb = torch.cat(
                            (wc_mb.ctx_enc, wc_mb.h, wc_mb.z, wc_mb.est_pred, wc_mb.f_wm), dim=-1
                        ).to(cache_dtype)
                        c_pack[s0:s1] = packed_mb[:k]
                        if sym_aug:
                            c_pack[base_b + s0 : base_b + s1] = packed_mb[k:]
                        lp_ref, _, v_ref, loc_ref, std_ref, _, _ = (
                            ref_eval_fn if use_c else model.evaluate_from_world_cache
                        )(ob_in, pr_in, la_in, wc_mb)
                    else:
                        lp_ref, _, v_ref, loc_ref, std_ref, _ = (
                            ref_eval_fn if use_c else model.evaluate_full_dist
                        )(ob_in, pr_in, la_in)
                f_logp[s0:s1] = lp_ref[:k].float()
                f_loc[s0:s1] = loc_ref[:k].float()
                f_std[s0:s1] = std_ref[:k].float()
                f_val[s0:s1] = v_ref[:k].float()
                if sym_aug:
                    f_val_m[s0:s1] = v_ref[k:].float()

        opt_stats.zero_()
        opt_steps = 0
        moe_usage_acc = (
            torch.zeros(model.cfg.num_experts, device=device, dtype=torch.float32)
            if isinstance(model, ProprioWorldModelActorCritic)
            else None
        )
        moe_ent_acc = torch.zeros((), device=device, dtype=torch.float32)
        moe_z2_acc = torch.zeros((), device=device, dtype=torch.float32)
        ent_coef_t.fill_(ent_coef)
        est_w_t.fill_(cfg.est_coef * (0.5 if env.stage >= 3 else 1.0))
        zero_grad_none = (cg_ppo is None)
        stop_early = False
        for ep in range(cfg.epochs):
            perm = torch.randperm(base_b, device=device)
            ep_kl_t.zero_()
            ep_kl_n = 0
            for _mb_idx, start in enumerate(range(0, base_b, half_mb)):
                sub = perm[start:start + half_mb]
                k_sub = sub.shape[0]
                if cg_ppo is not None and k_sub == half_mb:
                    assert cg_sub is not None
                    cg_sub.copy_(sub)
                    cg_ppo.replay()
                    opt_steps += 1
                    ep_kl_n += 1
                else:
                    val_m = f_val_m[sub] if sym_aug else empty_val
                    if is_flexwm:
                        assert c_pack is not None
                        pack_o = c_pack[sub]
                        pack_m = c_pack[sub + base_b] if sym_aug else empty_pack
                    else:
                        pack_o = empty_pack
                        pack_m = empty_pack
                    if precompute_mirror:
                        assert m_obs_buf is not None and m_priv_buf is not None and m_est_buf is not None and m_lat_buf is not None
                        mo_s, mp_s, me_s, ml_s = m_obs_buf[sub], m_priv_buf[sub], m_est_buf[sub], m_lat_buf[sub]
                    else:
                        mo_s = mp_s = me_s = ml_s = None
                    fn_ppo = ppo_mb_fn if (k_sub == half_mb and not precompute_mirror) else _ppo_mb_loss
                    with amp_ctx():
                        if precompute_mirror:
                            loss, kl_det, mb_stats, moe_out = _ppo_mb_loss(
                                f_obs[sub], f_priv[sub], f_est[sub], f_lat[sub],
                                f_ret[sub], f_adv[sub], f_logp[sub], f_loc[sub], f_std[sub],
                                f_val[sub], val_m, pack_o, pack_m, ent_coef_t, est_w_t,
                                mo_s=mo_s, mp_s=mp_s, me_s=me_s, ml_s=ml_s,
                            )
                        else:
                            loss, kl_det, mb_stats, moe_out = fn_ppo(
                                f_obs[sub], f_priv[sub], f_est[sub], f_lat[sub],
                                f_ret[sub], f_adv[sub], f_logp[sub], f_loc[sub], f_std[sub],
                                f_val[sub], val_m, pack_o, pack_m, ent_coef_t, est_w_t,
                            )

                    optimizer.zero_grad(set_to_none=zero_grad_none)
                    loss.backward()
                    nn.utils.clip_grad_norm_(grad_params, cfg.max_grad_norm)
                    optimizer.step()
                    model.logstd.data.clamp_(-2.6, logstd_ceil)

                    if moe_out is not None and moe_usage_acc is not None:
                        p_bar_d, r_ent_d, moe_z2_d = moe_out
                        moe_usage_acc.add_(p_bar_d)
                        moe_ent_acc.add_(r_ent_d)
                        moe_z2_acc.add_(moe_z2_d)

                    opt_stats.add_(mb_stats)
                    opt_steps += 1
                    ep_kl_t.add_(kl_det)
                    ep_kl_n += 1
                # Check KL early-stop every 4 minibatches (or epoch end) to avoid per-minibatch GPU pipeline stalls
                if cfg.target_kl > 0 and ep > 0 and (ep_kl_n % 4 == 0):
                    if float(ep_kl_t.item()) / ep_kl_n > 3.0 * cfg.target_kl:
                        stop_early = True
                        break
            if cfg.target_kl > 0 and ep > 0 and (not stop_early) and ep_kl_n > 0 and (ep_kl_n % 4 != 0):
                if float(ep_kl_t.item()) / ep_kl_n > 3.0 * cfg.target_kl:
                    stop_early = True
            if stop_early:
                break

        # Dedicated multi-step K-horizon (default 1.0 s) FlexWM world-model optimization (strict WMR separation)
        wm_summary: dict[str, float] | None = None
        if is_flexwm and wm_optimizer is not None and H > cfg.wm_horizon:
            assert isinstance(model, ProprioWorldModelActorCritic)
            assert act_buf is not None and mu_buf is not None and risk_buf is not None and next_risk_buf is not None
            done_buf = term_buf | trunc_buf
            wm_acc = torch.zeros(12, device=device, dtype=torch.float32)
            wm_steps = 0
            # Smooth EMA momentum & closed-loop rollout warmup over rollouts 1..20 (resume-safe!)
            warmup_ramp = min(1.0, max(0.0, (rollout - 1) / 20.0))
            ema_m = 0.95 + (model.cfg.ema_momentum - 0.95) * warmup_ramp
            cl_scale = warmup_ramp
            cl_scale_t = torch.tensor(cl_scale, device=device, dtype=torch.float32)
            wm_params = model.world_model_parameters()
            per_ep_chunks = max(16, cfg.wm_chunks // 2) if cfg.symmetry_aug else max(16, cfg.wm_chunks)
            for _wm_ep in range(max(1, cfg.wm_epochs)):
                chunks = extract_valid_sequence_chunks(
                    obs_buf, act_buf, est_buf, risk_buf, rew_buf, done_buf,
                    horizon=cfg.wm_horizon, max_chunks=per_ep_chunks,
                    next_risk_buf=next_risk_buf, det_act_buf=mu_buf,
                )
                if chunks is None:
                    break
                if cfg.symmetry_aug:
                    m_chunks = mirror_world_model_chunks(
                        chunks, include_q_err=cfg.task.include_q_err, include_path_obs=cfg.task.include_path_obs
                    )
                    chunks = {k: torch.cat((chunks[k], m_chunks[k]), dim=0) for k in chunks}
                m_tot = chunks['obs_seq_chunks'].shape[0]
                wm_perm = torch.randperm(m_tot, device=device)
                wm_mb = max(16, min(m_tot, int(cfg.wm_mb_size)))
                for ws0 in range(0, m_tot, wm_mb):
                    widx = wm_perm[ws0 : ws0 + wm_mb]
                    assert wm_loss_fn is not None
                    use_wm_c = (widx.shape[0] == wm_mb)
                    fn_wm = wm_loss_fn if use_wm_c else model.compute_world_model_losses
                    if use_compile and use_wm_c and mark_cg_step is not None:
                        mark_cg_step()
                    with amp_ctx():
                        wm_loss, wm_m = fn_wm(
                            chunks['obs_seq_chunks'][widx],
                            chunks['actions'][widx],
                            chunks['est_targets'][widx],
                            risk_targets=chunks['risk_targets'][widx],
                            rew_targets=chunks['rew_targets'][widx],
                            valid_mask=chunks['valid_mask'][widx],
                            det_actions=chunks['det_actions'][widx] if 'det_actions' in chunks else None,
                            next_risk_targets=chunks['next_risk_targets'][widx] if 'next_risk_targets' in chunks else None,
                            valid_incl_term=chunks['valid_incl_term'][widx] if 'valid_incl_term' in chunks else None,
                            cl_coef_scale=cl_scale_t,
                        )
                    wm_optimizer.zero_grad(set_to_none=True)
                    wm_loss.backward()
                    nn.utils.clip_grad_norm_(wm_params, cfg.max_grad_norm)
                    wm_optimizer.step()
                    model.update_ema_target(momentum=ema_m)
                    wm_acc.add_(torch.stack((
                        wm_m['wm_total_loss'],
                        wm_m['cdp_loss'],
                        wm_m['fut_est_loss'],
                        wm_m['fut_risk_loss'],
                        wm_m['fut_rew_loss'],
                        wm_m['latent_act_loss'],
                        wm_m['vx_mae_k1'] * vx_scale_mm,
                        wm_m['vx_mae_kmid'] * vx_scale_mm,
                        wm_m['vx_mae_kend'] * vx_scale_mm,
                        wm_m['cl_vx_mae_kend'] * vx_scale_mm,
                        wm_m['risk_spike_mae'],
                        wm_m['clearance_risk_mae'],
                    )).float())
                    wm_steps += 1
            if wm_steps > 0:
                wvals = (wm_acc / float(wm_steps)).cpu().tolist()
                wm_summary = {
                    'wm_loss': round(wvals[0], 4),
                    'cdp_loss': round(wvals[1], 4),
                    'fut_est_loss': round(wvals[2], 4),
                    'fut_risk_loss': round(wvals[3], 4),
                    'fut_rew_loss': round(wvals[4], 4),
                    'latent_act_loss': round(wvals[5], 4),
                    'vx_mae_0.1s_mm_s': round(wvals[6], 2),
                    'vx_mae_0.5s_mm_s': round(wvals[7], 2),
                    'vx_mae_1.0s_mm_s': round(wvals[8], 2),
                    'cl_vx_mae_1.0s_mm_s': round(wvals[9], 2),
                    'risk_spike_mae': round(wvals[10], 4),
                    'clearance_risk_mae': round(wvals[11], 4),
                    'cl_coef': round(float(model.cfg.cl_rollout_coef) * cl_scale, 4),
                }

        if device == 'cuda':
            torch.cuda.synchronize()
        t_opt = time.monotonic() - t_opt0

        mean_kl, _clip, mean_ent, _vl, mean_el, est_vx_mae, est_wall_mae, est_drag_mae = (
            opt_stats / max(1, opt_steps)
        ).cpu().tolist()
        if cfg.target_kl > 0:
            lr_floor = max(cfg.min_lr, 0.25 * cfg.lr) if progress < 0.85 else cfg.min_lr
            # Hold full LR ceiling through first 60% of training (covers Stage 3 DR ramp), then cosine-decay over final 40%
            decay_u = max(0.0, (progress - 0.60) / 0.40)
            lr_ceil = max(lr_floor, cfg.min_lr + 0.5 * (cfg.max_lr - cfg.min_lr) * (1.0 + math.cos(math.pi * decay_u)))
            if mean_kl > 2.0 * cfg.target_kl:
                current_lr = max(lr_floor, current_lr / 1.35)
            elif mean_kl < 0.6 * cfg.target_kl:
                current_lr = min(lr_ceil, current_lr * 1.15)
            current_lr = min(current_lr, lr_ceil)
            for pg in optimizer.param_groups:
                if isinstance(pg['lr'], torch.Tensor):
                    pg['lr'].fill_(current_lr)
                else:
                    pg['lr'] = current_lr

        mean_rew = float(rew_buf.mean().item())
        sps = (H * N) / max(t_sim + t_opt, 1e-6)
        sim_sps = (H * N) / max(t_sim, 1e-6)
        total_guards = int(term_buf.sum().item())
        guard_counts = {gname: int(val) for gname, val in zip(guard_names, guard_totals.cpu().tolist())}

        bc, bvx, byw, bte, bwl, bsl, brl = (
            x.cpu().tolist() for x in (b_cnt, b_vx, b_yaw, b_ten, b_wall, b_slip, b_rlock)
        )
        regimes = {}
        for bi, bname in enumerate(b_names):
            if bc[bi] > 0:
                regimes[bname] = {
                    'vx_mm_s': round(bvx[bi] / bc[bi] * 1000.0, 1),
                    'yaw_rms_deg': round(byw[bi] / bc[bi], 1),
                    'ten_act': round(bte[bi] / bc[bi], 2),
                    'wall_n': round(bwl[bi] / bc[bi], 2),
                    'slip_mm_s': round(bsl[bi] / bc[bi] * 1000.0, 1),
                    'ratchet_lock_pct': round(brl[bi] / bc[bi], 1) if has_rlock else None,
                }

        rec: dict = {
            'rollout': rollout,
            'samples': total_samples,
            'stage': env.stage,
            'mean_reward': round(mean_rew, 4),
            'sps': round(sps, 1),
            'sim_sps': round(sim_sps, 1),
            'kl': round(mean_kl, 5),
            'lr': current_lr,
            'entropy': round(mean_ent, 3),
            'std_mean': round(float(model.logstd.exp().mean().item()), 3),
            'est_loss': round(mean_el, 4),
            'est_vx_mae_mm_s': round(est_vx_mae, 2),
            'est_wall_mae': round(est_wall_mae, 3),
            'est_drag_mae': round(est_drag_mae, 3),
            'world_model': wm_summary,
            'min_strip_z_mm': round(min_strip_z_roll * 1000.0, 1) if (cfg.task.curved_pipes or cfg.task.diverse_v8) else None,
            'guards': total_guards,
            'guard_breakdown': guard_counts,
            'regimes': regimes,
        }
        if is_flexwm and isinstance(model, ProprioWorldModelActorCritic) and moe_usage_acc is not None:
            denom = float(max(1, opt_steps))
            rec['moe_usage'] = [round(float(v), 4) for v in (moe_usage_acc / denom).cpu().tolist()]
            rec['moe_entropy'] = round(float((moe_ent_acc / denom).item()), 4)
            rec['moe_z2_diff'] = round(float((moe_z2_acc / denom).item()), 5)
            if model.wm_gate is not None:
                g_abs = torch.tanh(model.wm_gate.detach()).abs()
                rec['wm_gate_abs_mean'] = round(float(g_abs.mean().item()), 4)
                rec['wm_gate_max'] = round(float(g_abs.max().item()), 4)
            else:
                rec['wm_gate_abs_mean'] = None
                rec['wm_gate_max'] = None
        history_log.append(rec)

        pipe_keys = {'pipe', 'straight', 'bend90', 'scurve', 'L_duct', 'str', 'b90', 'scv', 'L90', 'U180', 'tap', 'Z2L', 'W3'}
        if cfg.task.diverse_v8:
            reg_str = ' '.join(
                f"{k}:{v['vx_mm_s']:.0f}" + (f"({v['wall_n']:.1f}N)" if k in pipe_keys else "")
                for k, v in regimes.items()
            )
        else:
            reg_str = ' '.join(
                f"{k}:{v['vx_mm_s']:.0f}mm/s(y={v['yaw_rms_deg']:.1f}°,t={v['ten_act']:.2f}"
                + (f",w={v['wall_n']:.1f}N)" if k in pipe_keys else ')')
                for k, v in regimes.items()
            )
        sz_str = f" sz={min_strip_z_roll*1000.0:.0f}mm" if (cfg.task.curved_pipes or cfg.task.diverse_v8) else ""
        wm_str = (
            f" wm(cdp={wm_summary['cdp_loss']:.3f},v0.1={wm_summary['vx_mae_0.1s_mm_s']:.1f},"
            f"v0.5={wm_summary['vx_mae_0.5s_mm_s']:.1f},v1.0={wm_summary['vx_mae_1.0s_mm_s']:.1f})"
            if wm_summary is not None
            else ""
        )
        moe_str = (
            f" moe(H={rec['moe_entropy']:.2f},g={rec['wm_gate_abs_mean']:.2f})"
            if is_flexwm and rec.get('wm_gate_abs_mean') is not None
            else ""
        )
        arch_tag = 'FlexWM' if is_flexwm else ('65D' if cfg.task.include_q_err else '51D')
        print(
            f"[r{rollout:04d}|S{env.stage}|{arch_tag}] "
            f"rew={mean_rew:+.4f} sps={sps:.0f} kl={mean_kl:.4f} std={rec['std_mean']:.2f} "
            f"est(v={est_vx_mae:.1f}mm/s,w={est_wall_mae:.2f},d={est_drag_mae:.2f}){wm_str}{moe_str} g={total_guards}{sz_str} | {reg_str}",
            flush=True,
        )

        is_last_roll = (rollout == start_rollout + cfg.rollouts)
        save_step = max(1, int(cfg.save_every))
        if rollout == start_rollout + 1 or is_last_roll or (rollout % save_step == 0):
            save_v6_checkpoint(out / 'latest.pt', model, optimizer, cfg, rollout, total_samples, env.stage, rec, wm_optimizer=wm_optimizer)
            write_json(out / 'progress.json', {
                'elapsed_s': round(time.monotonic() - t_start, 1),
                'latest': rec,
                'history': history_log,
            })
        if mean_rew > best_reward:
            best_reward = mean_rew
            save_v6_checkpoint(out / 'best.pt', model, optimizer, cfg, rollout, total_samples, env.stage, rec, wm_optimizer=wm_optimizer)
        if cfg.eval_every > 0 and rollout % cfg.eval_every == 0:
            save_v6_checkpoint(out / f'ckpt_r{rollout:04d}.pt', model, optimizer, cfg, rollout, total_samples, env.stage, rec, wm_optimizer=wm_optimizer)

    return {'out': str(out), 'elapsed_s': round(time.monotonic() - t_start, 1), 'latest': history_log[-1] if history_log else None}


def build_train_config_from_cli(argv=None) -> tuple[AutonomousTrainConfig, argparse.Namespace]:
    p = argparse.ArgumentParser(description='SerpWorm-RL Mode-Free Pure-Proprioceptive Autonomous Phase-Transition Trainer (v6-v9.1)')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--resume', type=Path, default=None)
    p.add_argument('--init-from', type=Path, default=None, help='Warm-start Actor+EstNet+Critic prefix from prior checkpoint')
    p.add_argument('--hardware-preset', choices=('v5_realistic', 'v9_needle_clutch'), default='v5_realistic',
                   help='Hardware physics profile (v5_realistic legacy vs v9_needle_clutch Option-1 calibrated)')
    p.add_argument('--arch', choices=('estnet', 'flexwm'), default='estnet', help='Policy architecture: legacy estnet (v6-v8) or flexwm (v9.1 1.0s CDP-RSSM + 4-Expert MoE)')
    p.add_argument('--wm-horizon', type=int, default=10, help='FlexWM imagination horizon K (10 @ 10Hz = 1.0 s)')
    p.add_argument('--plan-horizon', type=int, default=2, help='FlexWM closed-loop deploy anticipation steps (default 2 = 0.2 s)')
    p.add_argument('--moe-experts', type=int, default=4, help='FlexWM Soft-MoE actor expert count')
    p.add_argument('--moe-bal-coef', type=float, default=2e-3, help='FlexWM gentle MoE load-balancing penalty weight')
    p.add_argument('--moe-z2-coef', type=float, default=0.05, help='FlexWM Z2 router mirror invariance penalty weight')
    p.add_argument('--wm-lr', type=float, default=5e-4, help='FlexWM dedicated world-model optimizer learning rate')
    p.add_argument('--wm-epochs', type=int, default=3, help='FlexWM world-model chunk passes per rollout')
    p.add_argument('--wm-chunks', type=int, default=8192, help='FlexWM sequence chunks sampled per world-model epoch')
    p.add_argument('--wm-mb-size', type=int, default=512, help='FlexWM world-model minibatch size')
    p.add_argument('--wm-rec-coef', type=float, default=0.0, help='Optional step-1 sensor decoder weight (0.0 = decoder-free Dreamer-CDP)')
    p.add_argument('--start-stage', type=int, default=1, help='Initial curriculum stage (e.g. 2 when warm-starting)')
    p.add_argument('--initial-std', type=float, default=0.45)
    p.add_argument('--include-q-err', action=argparse.BooleanOptionalAction, default=False, help='Ablation: add 14D pure-software q_target-q (65D vs 51D)')
    p.add_argument('--include-path-obs', action=argparse.BooleanOptionalAction, default=False, help='Plan B: add 4D ego-frame path lookahead [cte,herr,look_herr,active] + GPU path guidance training (69D)')
    p.add_argument('--curved-pipes', action=argparse.BooleanOptionalAction, default=False, help='v7 mode: train across straight, 90-deg arc, S-curve & sharp 90-deg L-duct + 600-node strip contact')
    p.add_argument('--diverse-v8', action=argparse.BooleanOptionalAction, default=False, help='v8 mode: 10 regimes (8 long/wide-diameter pipe types + gravel & grass natural terrains, zero steps)')
    p.add_argument('--strip-node-contact', action=argparse.BooleanOptionalAction, default=None, help='Enable 600-node steel-strip ground+wall contact (defaults True if --curved-pipes or --diverse-v8)')
    p.add_argument('--strip-thin-shell', action=argparse.BooleanOptionalAction, default=False, help='Enable Kirchhoff-Love thin-ribbon bending + Vlasov restrained-warping correction')
    p.add_argument('--strip-prestress', type=float, default=0.0, help='Assembly prestress fraction in [0, 1]')
    p.add_argument('--strip-width-mm', type=float, default=None, help='Override spring-steel strip width (mm, e.g. 16 or 20)')
    p.add_argument('--strip-thickness-mm', type=float, default=None, help='Override spring-steel strip thickness (mm)')
    p.add_argument('--wheel-rolling', type=float, default=None, help='Override hard-floor wheel rolling resistance')
    p.add_argument('--work-weight', type=float, default=None, help='Override reward electrical/mechanical power weight')
    p.add_argument('--episode-seconds', type=float, default=24.0, help='Episode duration in seconds')
    p.add_argument('--curved-probs', type=str, default=None, help='Comma-separated 6 regime probabilities for --curved-pipes')
    p.add_argument('--v8-probs', type=str, default=None, help='Comma-separated 10 regime probabilities for --diverse-v8')
    p.add_argument('--envs', type=int, default=1024)
    p.add_argument('--horizon', type=int, default=48)
    p.add_argument('--minibatches', type=int, default=24)
    p.add_argument('--rollouts', type=int, default=200)
    p.add_argument('--stage2-rollout', type=int, default=30)
    p.add_argument('--stage3-rollout', type=int, default=115)
    p.add_argument('--dr-ramp-rollouts', type=int, default=20)
    p.add_argument('--eval-every', type=int, default=25)
    p.add_argument('--save-every', type=int, default=5, help='Save latest.pt and progress.json every N rollouts (always saves first, best, and last)')
    p.add_argument('--vx-min-mm-s', type=float, default=35.0)
    p.add_argument('--vx-max-mm-s', type=float, default=None,
                   help='Max forward speed command (mm/s); defaults to preset value (175.0 for v5_realistic, 135.0 for v9_needle_clutch)')
    p.add_argument('--wz-max-rad-s', type=float, default=0.26)
    p.add_argument('--delta-step-scale', type=float, default=None,
                   help='Per-step delta action scale; defaults to preset value (0.50 for v5_realistic, 0.35 for v9_needle_clutch)')
    p.add_argument('--yaw-slew-rad-s', type=float, default=None,
                   help='Override yaw slew rate limit (rad/s); defaults to preset value (6.8 for v5_realistic, 4.5 for v9_needle_clutch)')
    p.add_argument('--est-coef', type=float, default=None, help='Estimator supervision weight (defaults: 2.0 for flexwm, 1.0 for estnet)')
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--target-kl', type=float, default=0.015)
    p.add_argument('--seed', type=int, default=7)
    p.add_argument('--plate-solver', choices=('auto', 'fused_cuda', 'segment_lu', 'rom_cuda', 'rom_hyper', 'rom_torch', 'rom_rust'), default='auto',
                   help='Physics backend (auto picks persistent SoA rom_hyper on CUDA when available)')
    p.add_argument('--rom-tangent-interval', type=int, default=4, help='Elastic stiffness reuse interval for plate_solver=rom_cuda/rom_hyper/rom_torch/rom_rust (1=exact every substep, 4=fast elastic cache + exact per-substep wheel contact)')
    p.add_argument('--compile', action=argparse.BooleanOptionalAction, default=False, help='Enable torch.compile on CUDA policy/world-model hot paths')
    p.add_argument('--cuda-graph', action=argparse.BooleanOptionalAction, default=True, help='Enable native torch.cuda.CUDAGraph for static-shape policy sampling, value bootstrap, and PPO updates')
    p.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True)
    p.add_argument('--symmetry-aug', action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args(argv)

    if args.hardware_preset == 'v9_needle_clutch':
        hw = HardwareConfig.v9_needle_clutch(
            tendon_pairing='independent_10d',
            terrain='hard',
            wheel_rolling=args.wheel_rolling,
        )
        if args.yaw_slew_rad_s is not None:
            hw.yaw_slew_rad_s = float(args.yaw_slew_rad_s)
        vx_max_default = 135.0
        delta_step_default = 0.35
        dr = DomainRandConfig.v9_needle_clutch(enabled=False, dr_ramp_rollouts=int(args.dr_ramp_rollouts))
    else:
        hw = HardwareConfig.v5_realistic(
            tendon_pairing='independent_10d', terrain='hard', ratchet_backlash_deg=10.0,
            wheel_rolling=args.wheel_rolling,
        )
        hw.yaw_slew_rad_s = float(6.8 if args.yaw_slew_rad_s is None else args.yaw_slew_rad_s)
        vx_max_default = 175.0
        delta_step_default = 0.50
        dr = DomainRandConfig(enabled=False, dr_ramp_rollouts=int(args.dr_ramp_rollouts))
    hw.strip_node_contact = bool((args.curved_pipes or args.diverse_v8) if args.strip_node_contact is None else args.strip_node_contact)
    hw.strip_thin_shell_compat = bool(args.strip_thin_shell)
    hw.strip_prestress_frac = float(args.strip_prestress)
    if args.strip_width_mm is not None:
        hw.strip_width_m = float(args.strip_width_mm) * 1e-3
    if args.strip_thickness_mm is not None:
        hw.strip_thickness_m = float(args.strip_thickness_mm) * 1e-3
    task = AutonomousTaskConfig(
        include_q_err=bool(args.include_q_err),
        include_path_obs=bool(args.include_path_obs),
        curved_pipes=bool(args.curved_pipes),
        diverse_v8=bool(args.diverse_v8),
        episode_seconds=float(args.episode_seconds),
        vx_min_mm_s=float(args.vx_min_mm_s),
        vx_max_mm_s=float(vx_max_default if args.vx_max_mm_s is None else args.vx_max_mm_s),
        wz_max_rad_s=float(args.wz_max_rad_s),
        delta_step_scale=float(delta_step_default if args.delta_step_scale is None else args.delta_step_scale),
        stage=int(args.start_stage),
    )
    if args.curved_probs is not None:
        cp = tuple(float(x) for x in args.curved_probs.split(','))
        if len(cp) != 6:
            raise ValueError('--curved-probs expects 6 comma-separated floats')
        task.curved_regime_probs = cp
    if args.v8_probs is not None:
        vp = tuple(float(x) for x in args.v8_probs.split(','))
        if len(vp) != 10:
            raise ValueError('--v8-probs expects 10 comma-separated floats')
        task.diverse_v8_probs = vp
    reward = AutonomousRewardConfig()
    if args.work_weight is not None:
        reward.work_weight = float(args.work_weight)
    est_coef_eff = (2.0 if args.arch.lower() == 'flexwm' else 1.0) if args.est_coef is None else float(args.est_coef)
    eff_solver = _default_plate_solver() if args.plate_solver == 'auto' else args.plate_solver
    cfg = AutonomousTrainConfig(
        hardware=hw, task=task, dr=dr, reward=reward,
        arch=args.arch, wm_horizon=args.wm_horizon, plan_horizon=args.plan_horizon,
        moe_experts=args.moe_experts, moe_bal_coef=args.moe_bal_coef, moe_z2_coef=args.moe_z2_coef,
        wm_lr=args.wm_lr, wm_epochs=args.wm_epochs,
        wm_chunks=args.wm_chunks, wm_mb_size=args.wm_mb_size, wm_rec_coef=args.wm_rec_coef,
        envs=args.envs, horizon=args.horizon, minibatches=args.minibatches, rollouts=args.rollouts,
        stage2_rollout=args.stage2_rollout, stage3_rollout=args.stage3_rollout,
        eval_every=args.eval_every, save_every=args.save_every, est_coef=est_coef_eff,
        lr=args.lr, target_kl=args.target_kl, initial_std=args.initial_std, seed=args.seed,
        plate_solver=eff_solver, rom_tangent_interval=args.rom_tangent_interval,
        compile_model=bool(args.compile), cuda_graph=bool(args.cuda_graph),
        amp_bf16=args.amp, symmetry_aug=args.symmetry_aug,
    )
    return cfg, args


def main(argv=None) -> None:
    cfg, args = build_train_config_from_cli(argv)
    train_autonomous(cfg, args.out, resume=args.resume, init_from=args.init_from)


if __name__ == '__main__':
    main()
