"""MuJoCo-compatible Hill-type Muscle Actuator Model (batched GPU/CPU, zero host sync).

Implements the exact MuJoCo 4.1 Hill-type muscle force-length (FL), force-velocity (FV),
passive elastic (FP), and asymmetric smooth first-order activation dynamics ODEs:

* Normalized length & velocity:
  ``L0 = (lr1 - lr0) / (range_max - range_min)``,
  ``L = range_min + (length - lr0) / L0``, ``V = vel / (L0 * vmax)``.
* Active gain & passive bias force:
  ``F0 = force if force > 0 else scale / max(acc0, 1e-6)``,
  ``gain = -F0 * FL(L) * FV(V)``, ``bias = -F0 * FP(L)``,
  ``force_total = gain * act + bias``, ``tau_out = gear * force_total``.
* Activation dynamics:
  ``d(act)/dt = (clip(ctrl, 0, 1) - act) / tau(ctrl, act)`` with asymmetric activation/deactivation
  time constants and optional C^2 quintic smoothing across ``tau_smooth``.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

__all__ = [
    'MuscleActuatorCfg',
    'MuscleActuatorModel',
    'muscle_dynamics',
    'muscle_fl',
    'muscle_fp',
    'muscle_fv',
]


def _to_param(
    val: float | Sequence[float] | torch.Tensor,
    n: int,
    device: torch.device,
    dtype: torch.dtype,
    name: str,
) -> torch.Tensor:
    if isinstance(val, (int, float)):
        return torch.full((n,), float(val), device=device, dtype=dtype)
    t = torch.as_tensor(val, device=device, dtype=dtype).reshape(-1)
    if t.numel() == 1:
        return t.expand(n).clone()
    if t.numel() != n:
        raise ValueError(f'{name} expected length 1 or {n}, got {t.numel()}')
    return t.clone()


def _to_lengthrange(
    val: tuple[float, float] | Sequence[tuple[float, float]] | torch.Tensor,
    n: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    t = torch.as_tensor(val, device=device, dtype=dtype)
    if t.ndim == 1:
        if t.numel() != 2:
            raise ValueError(f'lengthrange expected (2,) or (n, 2), got {tuple(t.shape)}')
        lr = t[None, :].expand(n, 2).clone()
    elif t.ndim == 2 and t.shape[1] == 2:
        if t.shape[0] == 1:
            lr = t.expand(n, 2).clone()
        elif t.shape[0] == n:
            lr = t.clone()
        else:
            raise ValueError(f'lengthrange expected (n={n}, 2), got {tuple(t.shape)}')
    else:
        raise ValueError(f'lengthrange expected (2,) or (n, 2), got {tuple(t.shape)}')
    return lr[:, 0], lr[:, 1]


def muscle_fl(
    norm_len: torch.Tensor | float,
    lmin: torch.Tensor | float = 0.5,
    lmax: torch.Tensor | float = 1.6,
) -> torch.Tensor:
    """MuJoCo piecewise-quadratic active force-length curve ``FL(L)`` peaking at ``1.0`` at ``L=1``."""
    L = torch.as_tensor(norm_len)
    lmin_t = torch.as_tensor(lmin, device=L.device, dtype=L.dtype)
    lmax_t = torch.as_tensor(lmax, device=L.device, dtype=L.dtype)
    left = 0.5 * (lmin_t + 1.0)
    right = 0.5 * (1.0 + lmax_t)

    x_ll = ((L - lmin_t) / (left - lmin_t).clamp_min(1e-9)).clamp_min(0.0)
    x_lm = ((1.0 - L) / (1.0 - left).clamp_min(1e-9))
    x_mr = ((L - 1.0) / (right - 1.0).clamp_min(1e-9))
    x_rr = ((lmax_t - L) / (lmax_t - right).clamp_min(1e-9)).clamp_min(0.0)

    out = torch.where(L <= left, 0.5 * x_ll * x_ll, 1.0 - 0.5 * x_lm * x_lm)
    out = torch.where(L > 1.0, 1.0 - 0.5 * x_mr * x_mr, out)
    out = torch.where(L > right, 0.5 * x_rr * x_rr, out)
    return out


def muscle_fv(
    norm_vel: torch.Tensor | float,
    fvmax: torch.Tensor | float = 1.2,
) -> torch.Tensor:
    """MuJoCo active force-velocity curve ``FV(V)``."""
    V = torch.as_tensor(norm_vel)
    fvm = torch.as_tensor(fvmax, device=V.device, dtype=V.dtype)
    c = (fvm - 1.0).clamp_min(1e-9)

    conc = ((V + 1.0).clamp_min(0.0)) ** 2
    ecc = fvm - ((c - V.clamp_max(c)) ** 2) / c
    out = torch.where(V <= 0.0, conc, ecc)
    out = torch.where(V <= -1.0, torch.zeros_like(out), out)
    out = torch.where(V > c, fvm.expand_as(out), out)
    return out


def muscle_fp(
    norm_len: torch.Tensor | float,
    lmax: torch.Tensor | float = 1.6,
    fpmax: torch.Tensor | float = 1.3,
) -> torch.Tensor:
    """MuJoCo passive elastic force-length curve ``FP(L)`` (zero for ``L <= 1``)."""
    L = torch.as_tensor(norm_len)
    lmax_t = torch.as_tensor(lmax, device=L.device, dtype=L.dtype)
    fpm = torch.as_tensor(fpmax, device=L.device, dtype=L.dtype)
    b = 0.5 * (lmax_t + 1.0)
    span = (b - 1.0).clamp_min(1e-9)

    quad = 0.5 * fpm * (((L - 1.0).clamp_min(0.0) / span) ** 2)
    lin = fpm * (0.5 + (L - b) / span)
    out = torch.where(L <= b, quad, lin)
    return torch.where(L <= 1.0, torch.zeros_like(out), out)


def _muscle_tau(
    ctrl: torch.Tensor,
    act: torch.Tensor,
    tau_act: torch.Tensor,
    tau_deact: torch.Tensor,
    tau_smooth: torch.Tensor,
) -> torch.Tensor:
    ctrl_c = ctrl.clamp(0.0, 1.0)
    act_c = act.clamp(0.0, 1.0)
    scale = 0.5 + 1.5 * act_c
    tau_a = tau_act * scale
    tau_d = tau_deact / scale
    diff = ctrl_c - act_c

    step_tau = torch.where(diff > 0.0, tau_a, tau_d)
    x = (diff / tau_smooth.clamp_min(1e-12) + 0.5).clamp(0.0, 1.0)
    w = (x * x * x) * (10.0 + x * (-15.0 + 6.0 * x))
    smooth_tau = tau_d + (tau_a - tau_d) * w
    return torch.where(tau_smooth > 0.0, smooth_tau, step_tau).clamp_min(1e-9)


def muscle_dynamics(
    ctrl: torch.Tensor | float,
    act: torch.Tensor | float,
    tau_act: torch.Tensor | float = 0.01,
    tau_deact: torch.Tensor | float = 0.04,
    tau_smooth: torch.Tensor | float = 0.0,
) -> torch.Tensor:
    """Exact MuJoCo ``mju_muscleDynamics`` activation derivative ``d(act)/dt``."""
    u = torch.as_tensor(ctrl)
    a = torch.as_tensor(act, device=u.device, dtype=u.dtype)
    ta = torch.as_tensor(tau_act, device=u.device, dtype=u.dtype)
    td = torch.as_tensor(tau_deact, device=u.device, dtype=u.dtype)
    ts = torch.as_tensor(tau_smooth, device=u.device, dtype=u.dtype)
    tau = _muscle_tau(u, a, ta, td, ts)
    return (u.clamp(0.0, 1.0) - a.clamp(0.0, 1.0)) / tau


@dataclass
class MuscleActuatorCfg:
    """Physical parameters (scalars or per-actuator sequences) of Hill-type muscle actuators."""

    range_min: float | Sequence[float] = 0.75
    range_max: float | Sequence[float] = 1.05
    force: float | Sequence[float] = -1.0
    scale: float | Sequence[float] = 200.0
    lmin: float | Sequence[float] = 0.5
    lmax: float | Sequence[float] = 1.6
    vmax: float | Sequence[float] = 1.5
    fpmax: float | Sequence[float] = 1.3
    fvmax: float | Sequence[float] = 1.2
    tau_act: float | Sequence[float] = 0.01
    tau_deact: float | Sequence[float] = 0.04
    tau_smooth: float | Sequence[float] = 0.0
    gear: float | Sequence[float] = 1.0
    lengthrange: tuple[float, float] | Sequence[tuple[float, float]] = (-1.0, 1.0)
    acc0: float | Sequence[float] = 1.0


class MuscleActuatorModel:
    """Batched GPU/CPU Hill-type muscle actuator bank ``[B, n_muscles]``."""

    def __init__(
        self,
        cfg: MuscleActuatorCfg | None = None,
        *,
        n_muscles: int = 1,
        batch: int = 1,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.cfg = cfg if cfg is not None else MuscleActuatorCfg()
        self.n_muscles = int(n_muscles)
        self.batch = int(batch)
        if self.n_muscles < 1:
            raise ValueError(f'n_muscles must be >= 1, got {self.n_muscles}')
        if self.batch < 1:
            raise ValueError(f'batch must be >= 1, got {self.batch}')
        self.device = torch.device(device)
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            self.device = torch.device('cpu')
        self.dtype = dtype

        n = self.n_muscles
        dev = self.device
        dt = self.dtype
        self.range_min = _to_param(self.cfg.range_min, n, dev, dt, 'range_min')
        self.range_max = _to_param(self.cfg.range_max, n, dev, dt, 'range_max')
        self.force = _to_param(self.cfg.force, n, dev, dt, 'force')
        self.scale = _to_param(self.cfg.scale, n, dev, dt, 'scale')
        self.lmin = _to_param(self.cfg.lmin, n, dev, dt, 'lmin')
        self.lmax = _to_param(self.cfg.lmax, n, dev, dt, 'lmax')
        self.vmax = _to_param(self.cfg.vmax, n, dev, dt, 'vmax').clamp_min(1e-6)
        self.fpmax = _to_param(self.cfg.fpmax, n, dev, dt, 'fpmax')
        self.fvmax = _to_param(self.cfg.fvmax, n, dev, dt, 'fvmax')
        self.tau_act = _to_param(self.cfg.tau_act, n, dev, dt, 'tau_act').clamp_min(1e-6)
        self.tau_deact = _to_param(self.cfg.tau_deact, n, dev, dt, 'tau_deact').clamp_min(1e-6)
        self.tau_smooth = _to_param(self.cfg.tau_smooth, n, dev, dt, 'tau_smooth').clamp_min(0.0)
        self.gear = _to_param(self.cfg.gear, n, dev, dt, 'gear')
        self.lr0, self.lr1 = _to_lengthrange(self.cfg.lengthrange, n, dev, dt)
        self.acc0 = _to_param(self.cfg.acc0, n, dev, dt, 'acc0').clamp_min(1e-6)

        self.f0 = torch.where(self.force > 0.0, self.force, self.scale / self.acc0)
        self.l0 = ((self.lr1 - self.lr0) / (self.range_max - self.range_min).clamp_min(1e-6)).clamp_min(1e-6)

        self.act = torch.zeros((self.batch, self.n_muscles), device=self.device, dtype=self.dtype)

    @classmethod
    def from_mjcf_meta(
        cls,
        muscles_meta: Sequence[dict[str, object]],
        *,
        batch: int = 1,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype = torch.float32,
    ) -> MuscleActuatorModel:
        """Build a batched ``MuscleActuatorModel`` from ``bundle.meta['muscles']``."""
        if not muscles_meta:
            raise ValueError('muscles_meta must be non-empty')
        cfg = MuscleActuatorCfg(
            range_min=[float(m.get('range', (0.75, 1.05))[0]) for m in muscles_meta],
            range_max=[float(m.get('range', (0.75, 1.05))[1]) for m in muscles_meta],
            force=[float(m.get('force', -1.0)) for m in muscles_meta],
            scale=[float(m.get('scale', 200.0)) for m in muscles_meta],
            lmin=[float(m.get('lmin', 0.5)) for m in muscles_meta],
            lmax=[float(m.get('lmax', 1.6)) for m in muscles_meta],
            vmax=[float(m.get('vmax', 1.5)) for m in muscles_meta],
            fpmax=[float(m.get('fpmax', 1.3)) for m in muscles_meta],
            fvmax=[float(m.get('fvmax', 1.2)) for m in muscles_meta],
            tau_act=[float(m.get('tau_act', 0.01)) for m in muscles_meta],
            tau_deact=[float(m.get('tau_deact', 0.04)) for m in muscles_meta],
            tau_smooth=[float(m.get('tau_smooth', 0.0)) for m in muscles_meta],
            gear=[float(m.get('gear', 1.0)) for m in muscles_meta],
            lengthrange=[tuple(float(v) for v in m.get('lengthrange', (-1.0, 1.0))) for m in muscles_meta],
            acc0=[float(m.get('acc0', 1.0)) for m in muscles_meta],
        )
        return cls(cfg, n_muscles=len(muscles_meta), batch=batch, device=device, dtype=dtype)

    def reset(self, env_ids: torch.Tensor | None = None, init_act: float = 0.0) -> None:
        val = float(min(max(init_act, 0.0), 1.0))
        if env_ids is None:
            self.act.fill_(val)
        else:
            self.act[env_ids] = val

    def _norm(self, length: torch.Tensor, vel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        L = self.range_min[None, :] + (length - self.lr0[None, :]) / self.l0[None, :]
        V = vel / (self.l0[None, :] * self.vmax[None, :])
        return L, V

    def compute_gain_bias(
        self,
        length: torch.Tensor,
        vel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(gain, bias, fl, fv, fp, L, V)`` matching MuJoCo ``mju_muscleGain/Bias``."""
        len_t = torch.as_tensor(length, device=self.device, dtype=self.dtype)
        vel_t = torch.as_tensor(vel, device=self.device, dtype=self.dtype)
        if len_t.ndim == 1:
            len_t = len_t[None, :].expand(self.batch, self.n_muscles)
        if vel_t.ndim == 1:
            vel_t = vel_t[None, :].expand(self.batch, self.n_muscles)
        L, V = self._norm(len_t, vel_t)
        fl = muscle_fl(L, self.lmin[None, :], self.lmax[None, :])
        fv = muscle_fv(V, self.fvmax[None, :])
        fp = muscle_fp(L, self.lmax[None, :], self.fpmax[None, :])
        f0 = self.f0[None, :]
        gain = -f0 * fl * fv
        bias = -f0 * fp
        return gain, bias, fl, fv, fp, L, V

    def step(
        self,
        length: torch.Tensor,
        vel: torch.Tensor,
        ctrl: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Advance muscle activation by ``dt`` and return ``(tau_out, info)`` without host sync."""
        u = torch.as_tensor(ctrl, device=self.device, dtype=self.dtype)
        if u.ndim == 0:
            u = u[None, None].expand(self.batch, self.n_muscles)
        elif u.ndim == 1:
            u = u[None, :].expand(self.batch, self.n_muscles)
        u_c = u.clamp(0.0, 1.0)

        h = float(dt)
        if h > 0.0:
            ta = self.tau_act[None, :]
            td = self.tau_deact[None, :]
            ts = self.tau_smooth[None, :]
            tau1 = _muscle_tau(u_c, self.act, ta, td, ts)
            a_mid = (u_c + (self.act - u_c) * torch.exp(-0.5 * h / tau1)).clamp(0.0, 1.0)
            tau2 = _muscle_tau(u_c, a_mid, ta, td, ts)
            self.act.copy_((u_c + (self.act - u_c) * torch.exp(-h / tau2)).clamp(0.0, 1.0))

        gain, bias, fl, fv, fp, L, V = self.compute_gain_bias(length, vel)
        force = gain * self.act + bias
        tau_out = self.gear[None, :] * force
        return tau_out, {
            'act': self.act,
            'force': force,
            'gain': gain,
            'bias': bias,
            'fl': fl,
            'fv': fv,
            'fp': fp,
            'norm_len': L,
            'norm_vel': V,
        }
