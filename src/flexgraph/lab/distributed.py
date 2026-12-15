"""Multi-GPU / multi-rank data-parallel wrapper for ``FastGpuPPO`` (or any PyTorch RL actor-critic).

* Backend: ``nccl`` on multi-GPU Linux, ``gloo`` when supported by the PyTorch build, or ``local``
  (in-process barrier-synchronized multi-thread ``LocalMultiRankGroup`` for Windows / single-GPU CI where
  PyTorch's Windows wheel ships without a Gloo transport device).
* Deterministic per-rank seed sharding: ``seed + rank * 10007``.
* Exact parallel Welford: ``sync_running_norm`` / ``distributed_norm_update`` merge ``(count, mean, var)``
  across ranks with the Chan et al. formula in FP64 — mathematically identical to a single Welford pass over
  the concatenated batch.
* Gradient averaging: single coalesced flat-buffer ``sync_gradients(model, group)`` (SUM / world_size)
  in canonical parameter order *before* gradient clipping and the optimizer step (deadlock-free across
  threads/processes), plus rank-0 parameter/buffer broadcast and adaptive-LR KL all-reduce so every rank
  maintains bit-identical weights.
* Single-GPU / non-distributed (``world_size == 1``) is a zero-overhead pass-through: no collectives,
  CUDAGraph preserved untouched.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Callable, Sequence

import torch
from torch import nn
import torch.distributed as dist

__all__ = [
    'DistributedConfig',
    'DistributedFastPPO',
    'LocalMultiRankGroup',
    'broadcast_module',
    'distributed_norm_update',
    'init_distributed',
    'is_distributed',
    'launch_distributed',
    'make_local_groups',
    'merge_moments',
    'shard_seed',
    'sync_gradients',
    'sync_running_norm',
]

_SEED_STRIDE = 10007


def shard_seed(seed: int, rank: int, stride: int = _SEED_STRIDE) -> int:
    """Deterministic per-rank seed: ``seed + rank * 10007``."""
    return int(seed) + int(rank) * int(stride)


# ---------------------------------------------------------------------------
# In-process barrier-synchronized multi-rank collective group (CPU & CUDA)
# ---------------------------------------------------------------------------
class _LocalCollectiveBus:
    """Thread-safe shared rendezvous for ``LocalMultiRankGroup`` workers."""

    def __init__(self, world_size: int, timeout_s: float = 60.0) -> None:
        self.world_size = int(world_size)
        self.timeout_s = float(timeout_s)
        self.barrier_a = threading.Barrier(self.world_size)
        self.barrier_b = threading.Barrier(self.world_size)
        self.slots: list[Any] = [None] * self.world_size


class LocalMultiRankGroup:
    """Exact in-process multi-rank collective group matching ``torch.distributed`` semantics.

    Uses ``threading.Barrier`` synchronization across ``world_size`` worker threads so ``all_reduce``,
    ``all_gather``, ``broadcast``, and ``barrier`` execute real concurrent multi-rank collectives on both
    CPU and CUDA tensors even when PyTorch's Windows wheel lacks a compiled Gloo transport device.
    """

    def __init__(self, rank: int, bus: _LocalCollectiveBus) -> None:
        self.rank = int(rank)
        self.world_size = int(bus.world_size)
        self._bus = bus

    def barrier(self) -> None:
        self._bus.barrier_a.wait(timeout=self._bus.timeout_s)

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> None:
        if self.rank == src:
            self._bus.slots[0] = tensor.detach().cpu().clone()
        self._bus.barrier_a.wait(timeout=self._bus.timeout_s)
        if self.rank != src:
            tensor.copy_(self._bus.slots[0].to(device=tensor.device, dtype=tensor.dtype))
        self._bus.barrier_b.wait(timeout=self._bus.timeout_s)

    def all_reduce(self, tensor: torch.Tensor, op: Any = None) -> None:
        self._bus.slots[self.rank] = tensor.detach().cpu().clone()
        self._bus.barrier_a.wait(timeout=self._bus.timeout_s)
        stacked = torch.stack(self._bus.slots, dim=0)
        if op == dist.ReduceOp.MAX:
            out = stacked.max(dim=0).values
        elif op == dist.ReduceOp.MIN:
            out = stacked.min(dim=0).values
        else:
            out = stacked.sum(dim=0)
        tensor.copy_(out.to(device=tensor.device, dtype=tensor.dtype))
        self._bus.barrier_b.wait(timeout=self._bus.timeout_s)

    def all_gather(self, tensor_list: list[torch.Tensor], tensor: torch.Tensor) -> None:
        self._bus.slots[self.rank] = tensor.detach().cpu().clone()
        self._bus.barrier_a.wait(timeout=self._bus.timeout_s)
        for r in range(self.world_size):
            tensor_list[r].copy_(self._bus.slots[r].to(device=tensor_list[r].device, dtype=tensor_list[r].dtype))
        self._bus.barrier_b.wait(timeout=self._bus.timeout_s)


def make_local_groups(world_size: int, *, timeout_s: float = 60.0) -> list[LocalMultiRankGroup]:
    """Create ``world_size`` coupled :class:`LocalMultiRankGroup` handles sharing one barrier bus."""
    bus = _LocalCollectiveBus(int(world_size), timeout_s=timeout_s)
    return [LocalMultiRankGroup(r, bus) for r in range(int(world_size))]


# ---------------------------------------------------------------------------
# Unified collective dispatch (torch.distributed OR LocalMultiRankGroup)
# ---------------------------------------------------------------------------
def is_distributed(group: Any = None) -> bool:
    if isinstance(group, LocalMultiRankGroup):
        return group.world_size > 1
    return dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1


def _rank_world(group: Any = None) -> tuple[int, int]:
    if isinstance(group, LocalMultiRankGroup):
        return group.rank, group.world_size
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(group), dist.get_world_size(group)
    return 0, 1


def _c_all_reduce(tensor: torch.Tensor, op: Any = dist.ReduceOp.SUM, group: Any = None) -> None:
    if isinstance(group, LocalMultiRankGroup):
        group.all_reduce(tensor, op=op)
    elif is_distributed(group):
        dist.all_reduce(tensor, op=op, group=group)


def _c_all_gather(out_list: list[torch.Tensor], tensor: torch.Tensor, group: Any = None) -> None:
    if isinstance(group, LocalMultiRankGroup):
        group.all_gather(out_list, tensor)
    elif is_distributed(group):
        dist.all_gather(out_list, tensor, group=group)


def _c_broadcast(tensor: torch.Tensor, src: int = 0, group: Any = None) -> None:
    if isinstance(group, LocalMultiRankGroup):
        group.broadcast(tensor, src=src)
    elif is_distributed(group):
        dist.broadcast(tensor, src=src, group=group)


def _c_barrier(group: Any = None) -> None:
    if isinstance(group, LocalMultiRankGroup):
        group.barrier()
    elif is_distributed(group):
        dist.barrier(group=group)


# ---------------------------------------------------------------------------
# Configuration & initialization
# ---------------------------------------------------------------------------
@dataclass
class DistributedConfig:
    backend: str = 'auto'  # 'auto' | 'nccl' | 'gloo' | 'local'
    world_size: int | None = None  # None -> env WORLD_SIZE or 1
    rank: int | None = None  # None -> env RANK or 0
    local_rank: int | None = None  # None -> env LOCAL_RANK or rank
    init_method: str | None = None
    master_addr: str = '127.0.0.1'
    master_port: int = 29500
    timeout_s: float = 300.0
    seed: int = 42
    seed_stride: int = _SEED_STRIDE
    sync_obs_norm: bool = True
    grad_sync: bool = True

    def resolve(self) -> 'DistributedConfig':
        ws = self.world_size if self.world_size is not None else int(os.environ.get('WORLD_SIZE', '1'))
        rk = self.rank if self.rank is not None else int(os.environ.get('RANK', '0'))
        lr = self.local_rank if self.local_rank is not None else int(os.environ.get('LOCAL_RANK', str(rk)))
        return DistributedConfig(**{**self.__dict__, 'world_size': ws, 'rank': rk, 'local_rank': lr})

    def resolve_backend(self) -> str:
        if self.backend != 'auto':
            return self.backend
        if (
            torch.cuda.is_available()
            and dist.is_nccl_available()
            and os.name != 'nt'
            and torch.cuda.device_count() >= max(int(self.world_size or 1), 2)
        ):
            return 'nccl'
        if dist.is_available() and dist.is_gloo_available():
            try:
                dist.ProcessGroupGloo.create_default_device()
                return 'gloo'
            except RuntimeError:
                pass
        return 'local'

    @property
    def rank_seed(self) -> int:
        return shard_seed(self.seed, int(self.rank or 0), self.seed_stride)


def init_distributed(cfg: DistributedConfig | None = None, *, group: Any = None) -> tuple[int, int]:
    """Initialize ``torch.distributed`` when ``world_size > 1``; return ``(rank, world_size)``.

    Already-initialized process groups and ``LocalMultiRankGroup`` instances are reused;
    ``world_size == 1`` never creates a process group (zero overhead).
    """
    if isinstance(group, LocalMultiRankGroup):
        return group.rank, group.world_size
    c = (cfg or DistributedConfig()).resolve()
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(group), dist.get_world_size(group)
    if int(c.world_size) <= 1:
        return 0, 1
    backend = c.resolve_backend()
    if backend == 'local':
        raise RuntimeError(
            "PyTorch's Gloo/NCCL transport is unavailable on this host; use launch_distributed(..., backend='local') "
            "or pass a LocalMultiRankGroup via group=."
        )
    init_method = c.init_method or f'tcp://{c.master_addr}:{c.master_port}'
    dist.init_process_group(
        backend=backend,
        init_method=init_method,
        rank=int(c.rank),
        world_size=int(c.world_size),
        timeout=timedelta(seconds=float(c.timeout_s)),
    )
    return dist.get_rank(), dist.get_world_size()


# ---------------------------------------------------------------------------
# Exact parallel Welford
# ---------------------------------------------------------------------------
def merge_moments(
    counts: Sequence[float],
    means: Sequence[torch.Tensor],
    variances: Sequence[torch.Tensor],
    *,
    prior: tuple[float, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[float, torch.Tensor, torch.Tensor]:
    """Chan et al. parallel-Welford merge of ``(count_i, mean_i, biased var_i)`` in FP64.

    ``prior=(count0, mean0, var0)`` removes a shared starting state that every rank merged from so ``W`` rank
    states do not double-count the prior: ``N = sum(c_i) - (W - 1) * c0``.
    """
    c = [float(x) for x in counts]
    m = [torch.as_tensor(x, dtype=torch.float64) for x in means]
    v = [torch.as_tensor(x, dtype=torch.float64) for x in variances]
    w = list(c)
    if prior is not None:
        c0 = float(prior[0])
        m0 = torch.as_tensor(prior[1], dtype=torch.float64)
        v0 = torch.as_tensor(prior[2], dtype=torch.float64)
        extra = -(len(c) - 1) * c0
        w.append(extra)
        m.append(m0)
        v.append(v0)
    total = sum(w)
    if total <= 0.0:
        return 0.0, m[0].clone(), v[0].clone()
    mean = sum(wi * mi for wi, mi in zip(w, m)) / total
    var = sum(wi * (vi + (mi - mean) ** 2) for wi, mi, vi in zip(w, m, v)) / total
    return float(total), mean, var


def _norm_floor(norm: Any) -> float:
    return float(getattr(norm, 'min_var', 0.0))


@torch.no_grad()
def _write_norm(norm: Any, count: float, mean: torch.Tensor, var: torch.Tensor) -> None:
    dev = norm.mean.device
    dt = norm.mean.dtype
    norm.mean.copy_(mean.to(device=dev, dtype=dt))
    floor = _norm_floor(norm)
    norm.var.copy_(var.to(device=dev, dtype=dt).clamp_min(floor))
    if hasattr(norm, 'inv_std'):
        norm.inv_std.copy_(norm.var.clamp_min(max(floor, 1e-12)).rsqrt())
    norm.count.copy_(torch.as_tensor(count, device=dev, dtype=norm.count.dtype))


def _gather_stats(packed: torch.Tensor, group: Any) -> list[torch.Tensor]:
    _, ws = _rank_world(group)
    buf = [torch.empty_like(packed) for _ in range(ws)]
    _c_all_gather(buf, packed, group)
    return buf


@torch.no_grad()
def sync_running_norm(
    norm: Any,
    group: Any = None,
    *,
    prior: tuple[float, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[float, torch.Tensor, torch.Tensor]:
    """Exactly merge each rank's running ``(count, mean, var)`` into one global state (in place, all ranks).

    Matches a single Welford pass over the union of all rank batches. Pass ``prior=(c0, m0, v0)`` when each
    rank started from the same pre-existing normalizer state (e.g. initial ``eps``) so it is counted once.
    No-op when ``world_size == 1``.
    """
    count = float(norm.count.double().item())
    mean = norm.mean.detach().double().cpu()
    var = norm.var.detach().double().cpu()
    if not is_distributed(group):
        return count, mean, var
    use_cuda = norm.mean.is_cuda and not isinstance(group, LocalMultiRankGroup) and dist.get_backend(group) == 'nccl'
    dev = norm.mean.device if use_cuda else torch.device('cpu')
    dim = mean.numel()
    packed = torch.cat([torch.tensor([count], dtype=torch.float64), mean, var]).to(dev)
    rows = [r.cpu() for r in _gather_stats(packed, group)]
    cs = [float(r[0]) for r in rows]
    ms = [r[1:1 + dim] for r in rows]
    vs = [r[1 + dim:1 + 2 * dim] for r in rows]
    n, mu, va = merge_moments(cs, ms, vs, prior=prior)
    _write_norm(norm, n, mu, va)
    return n, mu, va


@torch.no_grad()
def distributed_norm_update(norm: Any, x: torch.Tensor, group: Any = None) -> None:
    """Welford-update ``norm`` with the global batch ``concat_r(x_r)`` identically on every rank."""
    dim = int(norm.mean.numel())
    flat = x.reshape(-1, dim).double()
    n_i = float(flat.shape[0])
    if flat.shape[0] > 0:
        bm_i, bv_i = flat.mean(dim=0), flat.var(dim=0, unbiased=False)
    else:
        bm_i = torch.zeros(dim, dtype=torch.float64, device=flat.device)
        bv_i = torch.zeros(dim, dtype=torch.float64, device=flat.device)
    if is_distributed(group):
        use_cuda = flat.is_cuda and not isinstance(group, LocalMultiRankGroup) and dist.get_backend(group) == 'nccl'
        dev = flat.device if use_cuda else torch.device('cpu')
        packed = torch.cat([torch.tensor([n_i], dtype=torch.float64, device=dev), bm_i.to(dev), bv_i.to(dev)])
        rows = [r.cpu() for r in _gather_stats(packed, group)]
        n_b, bm, bv = merge_moments(
            [float(r[0]) for r in rows],
            [r[1:1 + dim] for r in rows],
            [r[1 + dim:1 + 2 * dim] for r in rows],
        )
    else:
        n_b, bm, bv = n_i, bm_i.cpu(), bv_i.cpu()
    if n_b <= 0.0:
        return
    c0 = float(norm.count.double().item())
    m0 = norm.mean.detach().double().cpu()
    v0 = norm.var.detach().double().cpu()
    tot = c0 + n_b
    w = n_b / tot
    one_m_w = c0 / tot
    delta = bm - m0
    new_mean = m0 + delta * w
    new_var = v0 * one_m_w + bv * w + delta.square() * (one_m_w * w)
    _write_norm(norm, tot, new_mean, new_var)


@torch.no_grad()
def broadcast_module(module: nn.Module, src: int = 0, group: Any = None) -> None:
    """Broadcast every parameter and buffer from ``src`` (no-op unless distributed)."""
    if not is_distributed(group):
        return
    for t in list(module.parameters()) + list(module.buffers()):
        _c_broadcast(t.data, src=src, group=group)


@torch.no_grad()
def sync_gradients(module: nn.Module, group: Any = None) -> None:
    """Coalesced canonical-order gradient all-reduce (mean across ranks). No-op when ``world_size == 1``."""
    if not is_distributed(group):
        return
    _, ws = _rank_world(group)
    params = [p for p in module.parameters() if p.requires_grad]
    if not params:
        return
    parts = [
        (p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros(p.numel(), device=p.device, dtype=p.dtype))
        for p in params
    ]
    flat = torch.cat(parts, dim=0)
    _c_all_reduce(flat, op=dist.ReduceOp.SUM, group=group)
    flat.div_(float(ws))
    offset = 0
    for p in params:
        n = p.numel()
        if p.grad is None:
            p.grad = flat[offset:offset + n].reshape_as(p).clone()
        else:
            p.grad.copy_(flat[offset:offset + n].reshape_as(p))
        offset += n


# ---------------------------------------------------------------------------
# Trainer wrapper
# ---------------------------------------------------------------------------
class DistributedFastPPO:
    """Data-parallel wrapper around ``FastGpuPPO`` (or any PyTorch RL trainer with ``.model`` & ``.optimizer``).

    ``trainer`` may be an already-built trainer or a factory ``f(rank, world_size, rank_seed) -> trainer``
    invoked after distributed initialization so each rank constructs its own env shard with a unique seed.
    """

    def __init__(
        self,
        trainer: Any,
        cfg: DistributedConfig | None = None,
        *,
        group: Any = None,
    ) -> None:
        self.cfg = (cfg or DistributedConfig()).resolve()
        self.group = group
        self._owns_group = (not isinstance(group, LocalMultiRankGroup)) and not (
            dist.is_available() and dist.is_initialized()
        )
        self.rank, self.world_size = init_distributed(self.cfg, group=group)
        self.cfg.rank, self.cfg.world_size = self.rank, self.world_size
        self.is_distributed = self.world_size > 1
        self.rank_seed = shard_seed(self.cfg.seed, self.rank, self.cfg.seed_stride)
        if callable(trainer) and not hasattr(trainer, 'model'):
            if not isinstance(group, LocalMultiRankGroup):
                torch.manual_seed(self.rank_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(self.rank_seed)
            trainer = trainer(self.rank, self.world_size, self.rank_seed)
        self.trainer = trainer
        self.model: nn.Module = trainer.model
        dev = getattr(trainer, 'device', next(self.model.parameters()).device)
        self._perm_gen = torch.Generator(device=dev).manual_seed(self.rank_seed)
        if self.is_distributed:
            if getattr(self.trainer, 'cg_ppo', None) is not None:
                self.trainer.cg_ppo = None  # collectives cannot live inside the captured PPO update graph
            broadcast_module(self.model, 0, self.group)
        if not isinstance(group, LocalMultiRankGroup):
            self._reseed()

    def _reseed(self) -> None:
        torch.manual_seed(self.rank_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.rank_seed)

    def close(self) -> None:
        if self._owns_group and dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()

    def __enter__(self) -> 'DistributedFastPPO':
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __getattr__(self, name: str) -> Any:
        if name in ('trainer', '__setstate__'):
            raise AttributeError(name)
        return getattr(self.trainer, name)

    def _all_reduce_mean_(self, t: torch.Tensor) -> torch.Tensor:
        if self.is_distributed:
            _c_all_reduce(t, op=dist.ReduceOp.SUM, group=self.group)
            t.div_(float(self.world_size))
        return t

    def sync_parameters(self) -> None:
        broadcast_module(self.model, 0, self.group)

    def sync_grads(self) -> None:
        sync_gradients(self.model, self.group)

    def step_optimizer(self, loss: torch.Tensor, *, max_grad_norm: float | None = None) -> None:
        """Generic helper for arbitrary PyTorch RL trainers: backward -> all-reduce grads -> clip -> step."""
        opt = self.trainer.optimizer
        opt.zero_grad(set_to_none=False)
        loss.backward()
        if self.is_distributed and self.cfg.grad_sync:
            sync_gradients(self.model, self.group)
        if max_grad_norm is not None and max_grad_norm > 0.0:
            nn.utils.clip_grad_norm_(list(self.model.parameters()), float(max_grad_norm))
        opt.step()

    @torch.no_grad()
    def max_param_divergence(self) -> float:
        """Largest ``|theta_rank - theta_rank0|`` over all parameters and ranks (0.0 when in sync)."""
        flat = torch.cat([p.detach().reshape(-1).double() for p in self.model.parameters()])
        if not self.is_distributed:
            return 0.0
        ref = flat.clone()
        _c_broadcast(ref, src=0, group=self.group)
        d = (flat - ref).abs().max().reshape(1)
        _c_all_reduce(d, op=dist.ReduceOp.MAX, group=self.group)
        return float(d.item())

    def collect_rollout(self) -> None:
        self.trainer.collect_rollout()

    def update_obs_norm(self) -> None:
        tr = self.trainer
        if not self.is_distributed or not self.cfg.sync_obs_norm:
            tr.update_obs_norm()
            return
        if getattr(tr.cfg, 'normalize_obs', True):
            distributed_norm_update(self.model.obs_norm, tr.f_obs, self.group)
            distributed_norm_update(self.model.critic_norm, tr.f_cobs, self.group)

    def _ddp_minibatch_ops(self) -> None:
        """Exact ``FastGpuPPO`` minibatch update with coalesced gradient all-reduce before clip/Adam."""
        tr = self.trainer
        k_sub = tr.half_mb
        sub = tr._cg_sub
        if tr.sym_aug:
            assert tr.sym is not None
            torch.index_select(tr.f_obs, 0, sub, out=tr._mb_obs[:k_sub])
            tr.sym.mirror_obs(tr._mb_obs[:k_sub], out=tr._mb_obs[k_sub:])
            torch.index_select(tr.f_cobs, 0, sub, out=tr._mb_cobs[:k_sub])
            tr.sym.mirror_critic_obs(tr._mb_cobs[:k_sub], out=tr._mb_cobs[k_sub:])
            torch.index_select(tr.f_act, 0, sub, out=tr._mb_act[:k_sub])
            tr.sym.mirror_actions(tr._mb_act[:k_sub], out=tr._mb_act[k_sub:])
            torch.index_select(tr.f_ret, 0, sub, out=tr._mb_ret[:k_sub])
            tr._mb_ret[k_sub:].copy_(tr._mb_ret[:k_sub])
            torch.index_select(tr.f_val, 0, sub, out=tr._mb_val_old[:k_sub])
            tr._mb_val_old[k_sub:].copy_(tr._mb_val_old[:k_sub])
        else:
            torch.index_select(tr.f_obs, 0, sub, out=tr._mb_obs)
            torch.index_select(tr.f_cobs, 0, sub, out=tr._mb_cobs)
            torch.index_select(tr.f_act, 0, sub, out=tr._mb_act)
            torch.index_select(tr.f_ret, 0, sub, out=tr._mb_ret)
            torch.index_select(tr.f_val, 0, sub, out=tr._mb_val_old)

        torch.index_select(tr.f_adv, 0, sub, out=tr._mb_adv)
        torch.index_select(tr.f_logp, 0, sub, out=tr._mb_logp)
        torch.index_select(tr.f_loc, 0, sub, out=tr._mb_loc)
        torch.index_select(tr.f_std, 0, sub, out=tr._mb_std)

        tr.optimizer.zero_grad(set_to_none=False)
        with tr._amp_ctx():
            new_logp, ent, new_val, loc, std = tr.model.evaluate(tr._mb_obs, tr._mb_cobs, tr._mb_act)

        clip_eps = float(tr.cfg.clip_eps)
        new_lp_o, new_loc_o, new_std_o = new_logp[:k_sub], loc[:k_sub], std[:k_sub]
        old_std, old_loc = tr._mb_std, tr._mb_loc
        log_ratio = (new_lp_o - tr._mb_logp).clamp(-8.0, 8.0)
        ratio = log_ratio.exp()
        kl = (
            torch.log((new_std_o / old_std).clamp_min(1e-6))
            + (old_std.square() + (old_loc - new_loc_o).square()) / (2.0 * new_std_o.square().clamp_min(1e-8))
            - 0.5
        ).sum(dim=-1).mean()
        clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mean()
        surr1 = ratio * tr._mb_adv
        surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * tr._mb_adv
        pol_loss = -torch.minimum(surr1, surr2).mean()
        if tr.cfg.use_clipped_value_loss:
            val_clip = tr._mb_val_old + (new_val - tr._mb_val_old).clamp(-clip_eps, clip_eps)
            v_loss = 0.5 * torch.maximum(
                (new_val - tr._mb_ret).square(),
                (val_clip - tr._mb_ret).square(),
            ).mean()
        else:
            v_loss = 0.5 * (new_val - tr._mb_ret).square().mean()
        ent_mean = ent[:k_sub].mean()
        loss = pol_loss + float(tr.cfg.value_coef) * v_loss - tr._ent_coef_t * ent_mean
        if tr.sym_aug:
            assert tr.sym is not None
            loc_tgt = torch.index_select(new_loc_o, 1, tr.sym.act_perm) * tr.sym.act_sign
            sym_loss = (
                (loc[k_sub:] - loc_tgt).square().mean()
                + 0.25 * (new_val[k_sub:] - new_val[:k_sub]).square().mean()
            )
            loss = loss + float(tr.cfg.sym_coef) * sym_loss
        else:
            sym_loss = torch.zeros_like(pol_loss)

        loss.backward()
        if self.cfg.grad_sync:
            sync_gradients(tr.model, self.group)
        nn.utils.clip_grad_norm_(tr._grad_params, float(tr.cfg.max_grad_norm))
        tr.optimizer.step()
        tr.model.logstd.data.clamp_(tr.model.min_logstd, tr.model.max_logstd)

        with torch.no_grad():
            stats = torch.stack((kl, clip_frac, ent_mean, v_loss, pol_loss, sym_loss)).detach()
            tr._opt_stats.add_(stats)
            tr._ep_kl.add_(kl.detach())

    def update(self, *, sync_stats: bool = True) -> dict[str, float]:
        tr = self.trainer
        if not self.is_distributed:
            return tr.update(sync_stats=sync_stats)
        if not hasattr(tr, '_ppo_minibatch_ops'):
            return tr.update(sync_stats=sync_stats)
        cfg = tr.cfg
        tr._opt_stats.zero_()
        n_epochs, n_mb, half_mb = int(cfg.epochs), tr.num_minibatches, tr.half_mb
        ws = float(self.world_size)
        for _ep in range(n_epochs):
            tr._ep_kl.zero_()
            perm = torch.randperm(tr.base_batch, generator=self._perm_gen, device=tr.device)
            for mb in range(n_mb):
                tr._cg_sub.copy_(perm[mb * half_mb:(mb + 1) * half_mb])
                self._ddp_minibatch_ops()
            _c_all_reduce(tr._ep_kl, op=dist.ReduceOp.SUM, group=self.group)
            tr._ep_kl.div_(ws)
            if cfg.adaptive_lr and cfg.desired_kl > 0.0:
                if tr._lr_tensor is not None:
                    ep_kl_t = tr._ep_kl / float(max(n_mb, 1))
                    hi = ep_kl_t > (float(cfg.desired_kl) * 2.0)
                    lo = (ep_kl_t > 0.0) & (ep_kl_t < (float(cfg.desired_kl) * 0.5))
                    new_lr = torch.where(
                        hi,
                        (tr._lr_tensor / 1.5).clamp_min(float(cfg.min_lr)),
                        torch.where(lo, (tr._lr_tensor * 1.5).clamp_max(float(cfg.max_lr)), tr._lr_tensor),
                    )
                    tr._lr_tensor.copy_(new_lr)
                else:
                    ep_kl = float(tr._ep_kl.item()) / max(n_mb, 1)
                    if ep_kl > cfg.desired_kl * 2.0:
                        tr._set_lr(max(cfg.min_lr, tr.current_lr / 1.5))
                    elif 0.0 < ep_kl < cfg.desired_kl * 0.5:
                        tr._set_lr(min(cfg.max_lr, tr.current_lr * 1.5))
        _c_all_reduce(tr._opt_stats, op=dist.ReduceOp.SUM, group=self.group)
        tr._opt_stats.div_(ws)
        if not sync_stats:
            return {}
        if tr._lr_tensor is not None:
            tr.current_lr = float(tr._lr_tensor.item())
        s = (tr._opt_stats / max(n_epochs * n_mb, 1)).detach().cpu().tolist()
        return {
            'kl': float(s[0]),
            'clip_frac': float(s[1]),
            'entropy': float(s[2]),
            'value_loss': float(s[3]),
            'policy_loss': float(s[4]),
            'sym_loss': float(s[5]),
            'lr': float(tr.current_lr),
            'mean_std': float(self.model._clamped_logstd().exp().mean().item()),
        }

    def train_iteration(self, *, sync_metrics: bool = True) -> dict[str, float]:
        tr = self.trainer
        if not self.is_distributed:
            return tr.train_iteration(sync_metrics=sync_metrics)
        t0 = time.perf_counter()
        self.collect_rollout()
        t_roll = time.perf_counter()
        upd = self.update(sync_stats=sync_metrics)
        self.update_obs_norm()
        tr.iteration += 1
        if not sync_metrics:
            return {}
        dev = tr.device
        if dev.type == 'cuda':
            torch.cuda.synchronize(dev)
        iter_s = max(time.perf_counter() - t0, 1e-9)
        stats = torch.stack(
            (tr.buf_rew.mean(), tr.buf_term.float().mean(), tr.buf_trunc.float().mean())
        ).to(device=dev, dtype=torch.float32)
        self._all_reduce_mean_(stats)
        mr, tm, tc = (float(v) for v in stats.cpu().tolist())
        return {
            'iteration': float(tr.iteration),
            'total_steps': float(tr.total_steps) * float(self.world_size),
            'mean_reward': mr,
            'term_rate': tm,
            'trunc_rate': tc,
            'rollout_s': max(t_roll - t0, 1e-9),
            'iter_s': iter_s,
            'sps': float(tr.base_batch) * float(self.world_size) / iter_s,
            'world_size': float(self.world_size),
            **upd,
        }

    def train(self, num_iterations: int, *, log_interval: int = 10) -> list[dict[str, float]]:
        hist: list[dict[str, float]] = []
        for it in range(int(num_iterations)):
            m = self.train_iteration(sync_metrics=True)
            hist.append(m)
            if self.rank == 0 and log_interval > 0 and (it + 1) % log_interval == 0:
                print(
                    f"[ddp x{self.world_size}] it={it + 1} rew={m.get('mean_reward', 0.0):.4f} "
                    f"sps={m.get('sps', 0.0):,.0f}"
                )
        return hist

    def save(self, path: str | Path, extra: dict[str, Any] | None = None) -> None:
        if self.rank == 0:
            self.trainer.save(path, extra)
        if self.is_distributed:
            _c_barrier(self.group)


# ---------------------------------------------------------------------------
# Multi-rank launcher (process spawn for nccl/gloo; barrier threads for local)
# ---------------------------------------------------------------------------
def _worker_entry(
    rank: int,
    world_size: int,
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    init_uri: str,
    backend: str,
    result_dir: str,
    timeout_s: float,
) -> None:
    dist.init_process_group(
        backend=backend,
        init_method=init_uri,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=timeout_s),
    )
    try:
        res = fn(rank, world_size, None, *args)
        torch.save(res, os.path.join(result_dir, f'rank{rank}.pt'))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def launch_distributed(
    fn: Callable[..., Any],
    world_size: int,
    args: tuple[Any, ...] = (),
    *,
    backend: str = 'auto',
    timeout_s: float = 180.0,
) -> list[Any]:
    """Run ``fn(rank, world_size, group, *args)`` across ``world_size`` concurrent ranks and return results.

    * ``backend='nccl'`` / ``'gloo'``: spawns ``world_size`` OS processes with ``torch.distributed`` (``group=None``).
    * ``backend='local'``: spawns ``world_size`` concurrent threads coupled by :class:`LocalMultiRankGroup`.
    * ``backend='auto'``: picks ``nccl`` -> ``gloo`` (if transport works) -> ``local``.
    """
    eff_backend = DistributedConfig(backend=backend, world_size=world_size).resolve_backend()
    if eff_backend == 'local':
        groups = make_local_groups(world_size, timeout_s=min(timeout_s, 60.0))
        results: list[Any] = [None] * world_size
        errors: list[BaseException | None] = [None] * world_size

        def _run(r: int) -> None:
            try:
                results[r] = fn(r, world_size, groups[r], *args)
            except BaseException as exc:  # pragma: no cover - propagated to caller
                errors[r] = exc
                groups[r]._bus.barrier_a.abort()
                groups[r]._bus.barrier_b.abort()

        threads = [threading.Thread(target=_run, args=(r,), daemon=True) for r in range(world_size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=timeout_s)
        for r, err in enumerate(errors):
            if err is not None:
                raise RuntimeError(f'distributed worker rank {r} failed') from err
        return results

    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory(prefix='fg_ddp_') as td:
        init_file = Path(td) / 'rendezvous'
        mp.spawn(
            _worker_entry,
            args=(world_size, fn, args, init_file.as_uri(), eff_backend, td, timeout_s),
            nprocs=world_size,
            join=True,
        )
        return [torch.load(os.path.join(td, f'rank{r}.pt'), weights_only=False) for r in range(world_size)]
