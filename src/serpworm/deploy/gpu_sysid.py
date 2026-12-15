"""Millisecond GPU-Batched Online System Identification (`GpuSysIdOptimizer`).

Launches `B` multi-start physical parameter hypotheses in parallel on GPU via
`DiffRomHyperGpu` (1-thread-per-env NVRTC forward-tape + IFT reverse-mode adjoint)
and jointly optimizes physical parameters — by default:
    `(wheel_mu, stiffness_scale, clutch_drag_nm, mass_scale)`
(and optionally `yaw_kp`, `yaw_kd`) — against observed robot trajectories (e.g., Vicon 3D
plate poses + servo encoder angles) using batched Adam / vectorized L-BFGS, returning:
  - Best-fit physical parameters
  - Position / orientation / encoder residual RMSE
  - Local Laplace (Hessian curvature) + multi-start posterior 95% confidence bounds
  - End-to-end GPU wall-clock latency in milliseconds.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Literal, Sequence
import torch

from serpworm.config import HardwareConfig
from serpworm.physics.rom_diff_gpu import DIFF_PARAM_NAMES, DiffRomHyperGpu, DiffRomState

__all__ = [
    'DEFAULT_SYSID_PARAMS',
    'DEFAULT_PARAM_BOUNDS',
    'ObservedTrajectory',
    'GpuSysIdConfig',
    'GpuSysIdResult',
    'GpuSysIdOptimizer',
]

DEFAULT_SYSID_PARAMS: tuple[str, ...] = (
    'wheel_mu',
    'stiffness_scale',
    'clutch_drag_nm',
    'mass_scale',
)

DEFAULT_PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    'wheel_mu': (0.12, 1.40),
    'stiffness_scale': (0.50, 1.60),
    'clutch_drag_nm': (0.0001, 0.0100),
    'mass_scale': (0.65, 1.45),
    'yaw_kp': (4.0, 20.0),
    'yaw_kd': (0.02, 0.40),
}


def _halton_sequence(n: int, dim: int) -> torch.Tensor:
    """Deterministic low-discrepancy Halton points in `(0, 1)^{n x dim}` for multi-start coverage."""
    primes = (2, 3, 5, 7, 11, 13, 17, 19)
    if dim > len(primes):
        raise ValueError(f'Halton dim {dim} > {len(primes)}')
    out = torch.empty((n, dim), dtype=torch.float32)
    for d in range(dim):
        base = primes[d]
        for i in range(n):
            f = 1.0
            r = 0.0
            idx = i + 1
            while idx > 0:
                f /= base
                r += f * (idx % base)
                idx //= base
            out[i, d] = r
    return out


@dataclass
class ObservedTrajectory:
    """Observed robot trajectory segment (e.g., Vicon 3D plate poses + encoder angles)."""

    x0: torch.Tensor                         # [10, 7] initial plate poses
    v0: torch.Tensor                         # [10, 6] initial plate velocities
    servo0: torch.Tensor                     # [10]    initial servo angles (rad)
    servo_des: torch.Tensor                  # [T, 10] applied tendon servo commands (rad)
    yaw_des: torch.Tensor                    # [T, 4]  applied yaw joint commands (rad)
    obs_pos: torch.Tensor                    # [T, 10, 3] observed 3D plate positions (m)
    obs_quat: torch.Tensor | None = None     # [T, 10, 4] optional observed plate quaternions
    obs_servo: torch.Tensor | None = None    # [T, 10]    optional observed servo encoder angles (rad)
    obs_vel: torch.Tensor | None = None      # [T, 10, 6] optional observed plate velocities
    # Optional mid-rollout auxiliary Markov states
    tension0: torch.Tensor | None = None     # [20]
    spin0: torch.Tensor | None = None        # [20]
    mem0: torch.Tensor | None = None         # [20, 3]
    rplay0: torch.Tensor | None = None       # [20]
    sink0: torch.Tensor | None = None        # [20]
    substeps_per_step: int = 1


@dataclass
class GpuSysIdConfig:
    """Configuration for GPU-batched multi-start SysID optimization."""

    n_hypotheses: int = 32
    param_names: tuple[str, ...] = DEFAULT_SYSID_PARAMS
    bounds: dict[str, tuple[float, float]] = field(default_factory=lambda: dict(DEFAULT_PARAM_BOUNDS))
    optimizer: Literal['adam', 'lbfgs', 'hybrid'] = 'hybrid'
    max_iters: int = 30
    adam_lr: float = 0.22
    lbfgs_history: int = 6
    lbfgs_step_cap: float = 0.45
    grad_clip_norm: float = 10.0

    # Loss weights (positions are scaled to mm so MSE is O(1) at 1 mm error)
    w_pos: float = 1.0
    w_pos_vel: float = 0.08  # Vicon finite-difference velocity MSE (cm/s)^2 — sharpens friction/clutch identifiability
    w_rot: float = 250.0     # ~1 deg error -> (sin 1 deg)^2 * 250 ~ 0.08
    w_servo: float = 0.25    # deg^2 weight
    w_vel: float = 0.05      # (cm/s)^2 weight when explicit obs_vel provided

    early_stop_rmse_mm: float = 0.0015
    compute_confidence: bool = True
    dt: float = 0.001


@dataclass
class GpuSysIdResult:
    """Best-fit parameters, residual RMSEs, 95% confidence bounds, and timing telemetry."""

    best_params: dict[str, float]
    param_std: dict[str, float]
    confidence_95: dict[str, tuple[float, float]]
    pos_rmse_mm: float
    rot_rmse_deg: float
    servo_rmse_deg: float
    initial_loss: float
    final_loss: float
    elapsed_ms: float
    iterations: int
    n_hypotheses: int
    best_hypothesis_idx: int
    all_losses: torch.Tensor
    all_params: torch.Tensor


class GpuSysIdOptimizer:
    """Parallel multi-start GPU SysID optimizer using NVRTC reverse-mode ROM adjoint."""

    def __init__(
        self,
        cfg: GpuSysIdConfig | None = None,
        *,
        hardware: HardwareConfig | None = None,
        sim: DiffRomHyperGpu | None = None,
        device: str | torch.device = 'cuda',
    ) -> None:
        self.cfg = cfg if cfg is not None else GpuSysIdConfig()
        if self.cfg.n_hypotheses < 1:
            raise ValueError(f'n_hypotheses must be >= 1, got {self.cfg.n_hypotheses}')
        if self.cfg.max_iters < 1:
            raise ValueError(f'max_iters must be >= 1, got {self.cfg.max_iters}')
        if self.cfg.optimizer not in ('adam', 'lbfgs', 'hybrid'):
            raise ValueError(f'Unknown optimizer {self.cfg.optimizer!r}')
        if len(self.cfg.param_names) == 0:
            raise ValueError('param_names must be non-empty')
        self.device = torch.device(device)
        if hardware is None and sim is not None:
            hardware = sim.hardware
        if hardware is None:
            hardware = HardwareConfig.v9_needle_clutch(tendon_pairing='independent_10d', terrain='hard')
        self.hardware = hardware

        for pname in self.cfg.param_names:
            if pname not in DIFF_PARAM_NAMES:
                raise ValueError(f'Unknown differentiable parameter {pname!r}; expected one of {DIFF_PARAM_NAMES}')
            lo, hi = self.cfg.bounds[pname]
            if not (hi > lo):
                raise ValueError(f'Invalid bounds for {pname!r}: ({lo}, {hi})')

        self._param_indices = [DIFF_PARAM_NAMES.index(n) for n in self.cfg.param_names]
        self._n_opt = len(self._param_indices)
        self._lo = torch.tensor(
            [float(self.cfg.bounds[n][0]) for n in self.cfg.param_names],
            device=self.device,
            dtype=torch.float32,
        )
        self._hi = torch.tensor(
            [float(self.cfg.bounds[n][1]) for n in self.cfg.param_names],
            device=self.device,
            dtype=torch.float32,
        )
        self._span = self._hi - self._lo

        if sim is not None:
            if sim.batch != self.cfg.n_hypotheses:
                raise ValueError(f'Provided sim.batch={sim.batch} != n_hypotheses={self.cfg.n_hypotheses}')
            self.sim = sim
        else:
            self.sim = DiffRomHyperGpu(
                batch=self.cfg.n_hypotheses,
                dt=self.cfg.dt,
                device=self.device,
                hardware=self.hardware,
                ground_contact=True,
            )

    def _u_to_theta(self, u: torch.Tensor) -> torch.Tensor:
        return self._lo[None, :] + self._span[None, :] * torch.sigmoid(u)

    def _theta_to_u(self, theta: torch.Tensor) -> torch.Tensor:
        frac = ((theta - self._lo[None, :]) / self._span[None, :]).clamp(1e-4, 1.0 - 1e-4)
        return torch.log(frac / (1.0 - frac))

    def _assemble_full_diff_params(self, base_dp: torch.Tensor, theta_opt: torch.Tensor) -> torch.Tensor:
        cols = [base_dp[:, i] for i in range(6)]
        for k, pidx in enumerate(self._param_indices):
            cols[pidx] = theta_opt[:, k]
        return torch.stack(cols, dim=-1).contiguous()

    def _init_hypotheses(self, prior: dict[str, float] | None) -> torch.Tensor:
        """Create `[B, P]` initial unconstrained logits spanning bounds with Halton coverage."""
        B = self.cfg.n_hypotheses
        P = self._n_opt
        base_dp0 = self.sim.default_diff_params()[0]
        nom = torch.tensor(
            [
                float(prior[n]) if (prior is not None and n in prior) else float(base_dp0[pidx].item())
                for n, pidx in zip(self.cfg.param_names, self._param_indices)
            ],
            device=self.device,
            dtype=torch.float32,
        )
        theta0 = torch.empty((B, P), device=self.device, dtype=torch.float32)
        theta0[0] = nom.clamp(self._lo + 0.02 * self._span, self._hi - 0.02 * self._span)
        if B > 1:
            # Map low-discrepancy Halton points across [0.12, 0.88] of each bound range
            hal = _halton_sequence(B - 1, P).to(device=self.device)
            theta0[1:] = self._lo[None, :] + self._span[None, :] * (0.12 + 0.76 * hal)
        return self._theta_to_u(theta0)

    def _prepare_batch_inputs(
        self,
        obs: ObservedTrajectory,
    ) -> tuple[DiffRomState, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        B = self.cfg.n_hypotheses
        dev = self.device

        def _exp(t: torch.Tensor | None, shape_tail: tuple[int, ...]) -> torch.Tensor:
            if t is None:
                return torch.zeros((B, *shape_tail), device=dev, dtype=torch.float32)
            tt = t.to(device=dev, dtype=torch.float32)
            if tt.ndim == len(shape_tail):
                tt = tt[None]
            return tt.expand(B, *shape_tail).clone().contiguous()

        state0 = DiffRomState(
            x=_exp(obs.x0, (10, 7)),
            v=_exp(obs.v0, (10, 6)),
            servo=_exp(obs.servo0, (10,)),
            tension=_exp(obs.tension0, (20,)),
            spin=_exp(obs.spin0, (20,)),
            mem=_exp(obs.mem0, (20, 3)),
            rplay=_exp(obs.rplay0, (20,)),
            sink=_exp(obs.sink0, (20,)),
        )
        T = int(obs.servo_des.size(0))
        sv_des = obs.servo_des.to(device=dev, dtype=torch.float32)[None].expand(B, T, 10).contiguous()
        yw_des = obs.yaw_des.to(device=dev, dtype=torch.float32)[None].expand(B, T, 4).contiguous()
        obs_pos = obs.obs_pos.to(device=dev, dtype=torch.float32)[None]  # [1, T, 10, 3]
        obs_quat = None if obs.obs_quat is None else obs.obs_quat.to(device=dev, dtype=torch.float32)[None]
        obs_sv = None if obs.obs_servo is None else obs.obs_servo.to(device=dev, dtype=torch.float32)[None]
        obs_vel = None if obs.obs_vel is None else obs.obs_vel.to(device=dev, dtype=torch.float32)[None]
        return state0, sv_des, yw_des, obs_pos, obs_quat, obs_sv, obs_vel

    def _compute_per_env_loss(
        self,
        x_tr: torch.Tensor,
        v_tr: torch.Tensor,
        sv_tr: torch.Tensor,
        obs_pos: torch.Tensor,
        obs_quat: torch.Tensor | None,
        obs_sv: torch.Tensor | None,
        obs_vel: torch.Tensor | None,
        step_dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute per-hypothesis `[B]` scalar objective + diagnostic RMSEs."""
        cfg = self.cfg
        pos_diff_mm = (x_tr[..., :3] - obs_pos) * 1000.0
        pos_mse = pos_diff_mm.square().mean(dim=(1, 2, 3))
        loss = cfg.w_pos * pos_mse

        if cfg.w_pos_vel > 0.0 and x_tr.size(1) >= 2:
            inv_dt_cm = 100.0 / max(float(step_dt), 1e-6)
            pred_dp = (x_tr[:, 1:, :, :3] - x_tr[:, :-1, :, :3]) * inv_dt_cm
            obs_dp = (obs_pos[:, 1:] - obs_pos[:, :-1]) * inv_dt_cm
            loss = loss + cfg.w_pos_vel * (pred_dp - obs_dp).square().mean(dim=(1, 2, 3))

        if obs_quat is not None and cfg.w_rot > 0.0:
            q_dot = (x_tr[..., 3:] * obs_quat).sum(dim=-1).abs().clamp(0.0, 1.0)
            rot_err = (1.0 - q_dot * q_dot).mean(dim=(1, 2))
            loss = loss + cfg.w_rot * rot_err
            rot_rmse_deg = torch.sqrt(rot_err.clamp_min(0.0)) * (180.0 / math.pi)
        else:
            rot_rmse_deg = torch.zeros_like(pos_mse)

        if obs_sv is not None and cfg.w_servo > 0.0:
            sv_diff_deg = (sv_tr - obs_sv) * (180.0 / math.pi)
            sv_mse = sv_diff_deg.square().mean(dim=(1, 2))
            loss = loss + cfg.w_servo * sv_mse
            sv_rmse_deg = torch.sqrt(sv_mse.clamp_min(0.0))
        else:
            sv_rmse_deg = torch.zeros_like(pos_mse)

        if obs_vel is not None and cfg.w_vel > 0.0:
            vel_mse = ((v_tr - obs_vel) * 100.0).square().mean(dim=(1, 2, 3))
            loss = loss + cfg.w_vel * vel_mse

        pos_rmse_mm = torch.sqrt(pos_mse.clamp_min(0.0))
        return loss, pos_rmse_mm, rot_rmse_deg, sv_rmse_deg

    def identify(
        self,
        obs: ObservedTrajectory,
        *,
        prior: dict[str, float] | None = None,
        fixed_params: dict[str, float] | None = None,
    ) -> GpuSysIdResult:
        """Identify physical parameters on GPU across `B` parallel multi-start hypotheses."""
        cfg = self.cfg
        B = cfg.n_hypotheses
        P = self._n_opt
        sub = int(obs.substeps_per_step)

        state0, sv_des, yw_des, obs_pos, obs_quat, obs_sv, obs_vel = self._prepare_batch_inputs(obs)

        base_dp = self.sim.default_diff_params(requires_grad=False)
        if fixed_params:
            for k, val in fixed_params.items():
                if k in DIFF_PARAM_NAMES:
                    base_dp[:, DIFF_PARAM_NAMES.index(k)] = float(val)

        u = self._init_hypotheses(prior)
        best_loss = torch.full((B,), float('inf'), device=self.device, dtype=torch.float32)
        best_theta = self._u_to_theta(u).detach().clone()
        best_pos_rmse = torch.full((B,), float('inf'), device=self.device, dtype=torch.float32)
        best_rot_rmse = torch.zeros((B,), device=self.device, dtype=torch.float32)
        best_sv_rmse = torch.zeros((B,), device=self.device, dtype=torch.float32)

        # Batched Adam moments
        m_adam = torch.zeros_like(u)
        v_adam = torch.zeros_like(u)
        beta1, beta2, eps_adam = 0.80, 0.98, 1e-8

        # Vectorized batched L-BFGS history rings (all B hypotheses in parallel!)
        hist_s: list[torch.Tensor] = []
        hist_y: list[torch.Tensor] = []
        hist_rho: list[torch.Tensor] = []
        prev_u: torch.Tensor | None = None
        prev_g: torch.Tensor | None = None

        adam_end = (
            cfg.max_iters
            if cfg.optimizer == 'adam'
            else (0 if cfg.optimizer == 'lbfgs' else max(6, int(0.45 * cfg.max_iters)))
        )

        step_dt = float(sub) * float(self.sim.dt)
        # Diagonal preconditioner carried from Adam RMS into batched L-BFGS
        lbfgs_diag = torch.full((B, P), 0.15, device=self.device, dtype=torch.float32)

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        initial_loss_val = float('inf')
        iters_done = 0

        for it in range(cfg.max_iters):
            u_req = u.detach().requires_grad_(True)
            theta = self._u_to_theta(u_req)
            dp = self._assemble_full_diff_params(base_dp, theta)

            x_tr, v_tr, sv_tr, _ = self.sim.rollout_diff(state0, sv_des, yw_des, dp, substeps_per_step=sub)
            losses, pos_rmse, rot_rmse, sv_rmse = self._compute_per_env_loss(
                x_tr, v_tr, sv_tr, obs_pos, obs_quat, obs_sv, obs_vel, step_dt
            )
            valid = torch.isfinite(losses) & (self.sim.last_failed == 0)
            safe_losses = torch.where(valid, losses, torch.zeros_like(losses))
            safe_losses.sum().backward()

            g = torch.nan_to_num(u_req.grad.detach(), nan=0.0, posinf=0.0, neginf=0.0)
            # Per-hypothesis gradient norm clip
            gn = g.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            g = g * (cfg.grad_clip_norm / gn).clamp_max(1.0)

            with torch.no_grad():
                eff_loss = torch.where(valid, losses.detach(), torch.full_like(losses, float('inf')))
                if it == 0:
                    initial_loss_val = float(eff_loss.min().item())
                improved = eff_loss < best_loss
                best_loss = torch.where(improved, eff_loss, best_loss)
                best_theta = torch.where(improved[:, None], theta.detach(), best_theta)
                best_pos_rmse = torch.where(improved, pos_rmse.detach(), best_pos_rmse)
                best_rot_rmse = torch.where(improved, rot_rmse.detach(), best_rot_rmse)
                best_sv_rmse = torch.where(improved, sv_rmse.detach(), best_sv_rmse)
                iters_done = it + 1

                # Check early-stop convergence on best hypothesis periodically (minimal syncs)
                if it >= 8 and (it % 4 == 3 or it == cfg.max_iters - 1):
                    if float(best_pos_rmse.min().item()) <= cfg.early_stop_rmse_mm:
                        break

                if it < adam_end:
                    # Batched Adam update with smooth cosine decay
                    t_s = float(it + 1)
                    lr_t = cfg.adam_lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * it / max(adam_end, 1))))
                    m_adam.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v_adam.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    m_hat = m_adam / (1.0 - beta1 ** t_s)
                    v_hat = v_adam / (1.0 - beta2 ** t_s)
                    du = -lr_t * m_hat / (v_hat.sqrt() + eps_adam)
                    u = (u + du).clamp(-6.0, 6.0)
                    # Seed RMS-preconditioned L-BFGS at transition boundary
                    if it == adam_end - 1:
                        u = self._theta_to_u(best_theta)
                        inv_rms = (lr_t / (v_hat.sqrt() + 1e-4)).clamp(1e-3, 2.0)
                        # Normalize diagonal median scale to keep initial L-BFGS steps well-conditioned
                        lbfgs_diag = inv_rms
                        prev_u = None
                        prev_g = None
                        hist_s.clear()
                        hist_y.clear()
                        hist_rho.clear()
                else:
                    # Vectorized RMS-preconditioned batched two-loop L-BFGS across all B hypotheses
                    if prev_u is not None and prev_g is not None:
                        s_vec = u - prev_u
                        y_vec = g - prev_g
                        sy = (s_vec * y_vec).sum(dim=-1)  # [B]
                        curv_ok = sy > 1e-10
                        rho = torch.where(curv_ok, 1.0 / sy.clamp_min(1e-10), torch.zeros_like(sy))
                        hist_s.append(torch.where(curv_ok[:, None], s_vec, torch.zeros_like(s_vec)))
                        hist_y.append(torch.where(curv_ok[:, None], y_vec, torch.zeros_like(y_vec)))
                        hist_rho.append(rho)
                        if len(hist_s) > cfg.lbfgs_history:
                            hist_s.pop(0)
                            hist_y.pop(0)
                            hist_rho.pop(0)

                    q_vec = g.clone()
                    alphas: list[torch.Tensor] = []
                    for s_i, y_i, rho_i in zip(reversed(hist_s), reversed(hist_y), reversed(hist_rho)):
                        a_i = rho_i * (s_i * q_vec).sum(dim=-1)
                        alphas.append(a_i)
                        q_vec = q_vec - a_i[:, None] * y_i

                    if hist_s:
                        # Scale Adam diagonal preconditioner by Barzilai-Borwein curvature factor
                        y_d = hist_y[-1] * lbfgs_diag
                        yy_d = (y_d * hist_y[-1]).sum(dim=-1)
                        sy_last = (hist_s[-1] * hist_y[-1]).sum(dim=-1)
                        gamma_h = torch.where(
                            (yy_d > 1e-10) & (sy_last > 1e-10),
                            (sy_last / yy_d.clamp_min(1e-10)).clamp(0.05, 10.0),
                            torch.ones_like(yy_d),
                        )
                        r_vec = (gamma_h[:, None] * lbfgs_diag) * q_vec
                    else:
                        r_vec = lbfgs_diag * q_vec

                    for s_i, y_i, rho_i, a_i in zip(hist_s, hist_y, hist_rho, reversed(alphas)):
                        b_i = rho_i * (y_i * r_vec).sum(dim=-1)
                        r_vec = r_vec + (a_i - b_i)[:, None] * s_i

                    # Ensure descent direction (fallback to RMS-scaled gradient if non-descent)
                    desc = (r_vec * g).sum(dim=-1) > 0.0
                    step = torch.where(desc[:, None], -r_vec, -lbfgs_diag * g)
                    step_inf = step.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
                    step = step * (cfg.lbfgs_step_cap / step_inf).clamp_max(1.0)

                    prev_u = u.clone()
                    prev_g = g.clone()
                    u = (u + step).clamp(-6.0, 6.0)

        # Select global best hypothesis across all B parallel starts
        best_idx = int(torch.argmin(best_loss).item())
        best_th = best_theta[best_idx]
        final_loss_val = float(best_loss[best_idx].item())
        final_pos_rmse = float(best_pos_rmse[best_idx].item())
        final_rot_rmse = float(best_rot_rmse[best_idx].item())
        final_sv_rmse = float(best_sv_rmse[best_idx].item())

        # Compute 95% confidence bounds in ONE batched GPU forward pass (Laplace curvature + ensemble)
        param_std: dict[str, float] = {}
        conf_95: dict[str, tuple[float, float]] = {}
        if cfg.compute_confidence and B >= 2 * P + 1:
            with torch.no_grad():
                probe_th = best_th[None, :].repeat(B, 1)
                eps_vec = 0.008 * self._span  # ~0.8% of parameter span
                for k in range(P):
                    probe_th[1 + 2 * k, k] = (best_th[k] + eps_vec[k]).clamp(self._lo[k], self._hi[k])
                    probe_th[2 + 2 * k, k] = (best_th[k] - eps_vec[k]).clamp(self._lo[k], self._hi[k])
                dp_probe = self._assemble_full_diff_params(base_dp, probe_th)
                xp, vp, svp, _ = self.sim.rollout_diff(state0, sv_des, yw_des, dp_probe, substeps_per_step=sub)
                l_probe, _, _, _ = self._compute_per_env_loss(
                    xp, vp, svp, obs_pos, obs_quat, obs_sv, obs_vel, step_dt
                )

                l0 = float(l_probe[0].item())
                # Effective spatial degrees of freedom (10 plates x 3 coords) accounting for temporal correlation
                dof = max(30 - P, 1)
                sigma2 = max(l0 / dof, 1e-10)

                # Multi-start converged ensemble weights
                dl = (best_loss - final_loss_val).clamp_min(0.0)
                w_ens = torch.exp(-dl / max(2.0 * max(final_loss_val, 1e-4), 1e-4))
                w_ens = w_ens / w_ens.sum().clamp_min(1e-12)
                ens_mean = (w_ens[:, None] * best_theta).sum(dim=0)
                ens_std = torch.sqrt(((w_ens[:, None] * (best_theta - ens_mean[None, :]).square()).sum(dim=0)).clamp_min(0.0))

                for k, name in enumerate(self.cfg.param_names):
                    lp = float(l_probe[1 + 2 * k].item())
                    lm = float(l_probe[2 + 2 * k].item())
                    ek = float(eps_vec[k].item())
                    h_kk = (lp - 2.0 * l0 + lm) / max(ek * ek, 1e-14)
                    lap_std = math.sqrt(max(2.0 * sigma2 / max(h_kk, 1e-8), 0.0)) if h_kk > 1e-8 else float(self._span[k].item()) * 0.25
                    std_k = max(lap_std, float(ens_std[k].item()))
                    val_k = float(best_th[k].item())
                    lo_k = float(self._lo[k].item())
                    hi_k = float(self._hi[k].item())
                    param_std[name] = std_k
                    conf_95[name] = (max(lo_k, val_k - 1.96 * std_k), min(hi_k, val_k + 1.96 * std_k))
        else:
            for k, name in enumerate(self.cfg.param_names):
                val_k = float(best_th[k].item())
                param_std[name] = 0.0
                conf_95[name] = (val_k, val_k)

        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        best_dict = {name: float(best_th[k].item()) for k, name in enumerate(self.cfg.param_names)}
        return GpuSysIdResult(
            best_params=best_dict,
            param_std=param_std,
            confidence_95=conf_95,
            pos_rmse_mm=final_pos_rmse,
            rot_rmse_deg=final_rot_rmse,
            servo_rmse_deg=final_sv_rmse,
            initial_loss=initial_loss_val,
            final_loss=final_loss_val,
            elapsed_ms=elapsed_ms,
            iterations=iters_done,
            n_hypotheses=B,
            best_hypothesis_idx=best_idx,
            all_losses=best_loss.detach(),
            all_params=best_theta.detach(),
        )
