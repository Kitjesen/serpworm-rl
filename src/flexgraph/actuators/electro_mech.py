"""2nd-Order Brushless FOC + Gearbox Backlash/Stribeck + Winding Thermal + Battery Actuator Model.

``BrushlessActuatorModel`` is a batched ``[B, n_act]`` GPU actuator (PyTorch backend or a fused
NVRTC ``sm_120`` kernel with identical math, both zero host sync) converting joint-level position
commands into physically limited joint torques:

* **Battery & bus sag**: ``V_bus = V_oc(SoC) - I_tot R_bat`` solved exactly from the electrical
  power balance ``I_tot = P_tot / V_bus`` (quadratic), LiPo open-circuit curve, coulomb-counted SoC.
* **FOC q-axis current loop**: critically-damped 2nd-order closed-loop current dynamics (bandwidth
  ``current_bw_hz``) integrated exactly, with the back-EMF voltage envelope
  ``I_q^max(w) = clip((k_mod V_bus - K_e |w_motor|) / R(T), I_max * derate(T))`` reproducing the real
  stall / knee / no-load speed-torque curve (and the regenerative braking quadrant).
* **Gearbox**: ratio ``N`` + efficiency, stateful backlash ``gear_play`` (free rotor flight across the
  dead-zone, inelastic engagement), Stribeck friction ``(tau_c + (tau_s - tau_c) e^{-(w/v_s)^2}) sgn(w) + b w``.
* **Winding thermal ODE**: ``C_th dT/dt = I^2 R(T) - (T - T_amb)/R_th`` with copper
  ``R(T) = R_0 (1 + alpha_Cu (T - 25))`` (implicit, unconditionally stable) + smooth automatic current
  derating between ``T_warn`` and ``T_max``.

``step(q, qd, q_des, dt)`` returns ``(tau_out, telemetry)``; ``armature`` exposes the reflected rotor
inertia ``N^2 J_rotor`` for the rigid-body solver.
"""
from __future__ import annotations

import ctypes
import hashlib
import math
from dataclasses import dataclass, field
from typing import Sequence

import torch

__all__ = [
    'ActuatorElectroMechCfg',
    'BrushlessActuatorModel',
    'lipo_ocv_per_cell',
]

# LiPo per-cell open-circuit voltage at SoC = 0.0, 0.1, ..., 1.0
_LIPO_OCV: tuple[float, ...] = (3.27, 3.69, 3.71, 3.73, 3.77, 3.79, 3.82, 3.87, 3.95, 4.06, 4.20)

_PARAM_NAMES: tuple[str, ...] = (
    'kp', 'kd', 'gear_ratio', 'efficiency', 'kt', 'ke', 'r0', 'alpha_cu', 'i_max', 'wc',
    'tau_c', 'tau_s', 'v_s', 'b_v', 'fric_eps', 'half_backlash', 'j_out', 'c_th', 'r_th',
    't_amb', 't_warn', 't_max', 'k_mod',
)

_MOD_CACHE: dict[str, object] = {}


def lipo_ocv_per_cell(soc: torch.Tensor, table: Sequence[float] | torch.Tensor = _LIPO_OCV) -> torch.Tensor:
    """Piecewise-linear LiPo open-circuit voltage per cell for ``soc`` in [0, 1] (GPU, no sync)."""
    if isinstance(table, torch.Tensor) and table.device == soc.device and table.dtype == soc.dtype:
        tab = table
    else:
        tab = torch.as_tensor(table, device=soc.device, dtype=soc.dtype)
    k = tab.numel()
    f = soc.clamp(0.0, 1.0) * (k - 1)
    i0 = f.floor().clamp(max=k - 2).long()
    w = f - i0.to(f.dtype)
    return tab[i0] * (1.0 - w) + tab[i0 + 1] * w


@dataclass
class ActuatorElectroMechCfg:
    """Physical parameters (scalars or per-actuator sequences) of a geared BLDC joint actuator.

    Defaults describe a quadruped-knee class 100 KV outrunner + 9:1 planetary on a 6S LiPo
    (stall 30.9 N*m, knee ~22 rad/s, no-load ~29 rad/s at the output).
    """

    # Joint-level position controller (torque command = kp e + kd e_dot + tau_ff)
    kp: float | Sequence[float] = 30.0
    kd: float | Sequence[float] = 1.0
    # Motor (SI: kt [N*m/A] == ke [V*s/rad])
    kt: float | Sequence[float] = 0.0955
    ke: float | Sequence[float] = 0.0955
    r_phase_ohm: float | Sequence[float] = 0.15
    alpha_cu: float | Sequence[float] = 0.00393
    i_max_a: float | Sequence[float] = 40.0
    current_bw_hz: float | Sequence[float] = 1500.0
    k_mod: float | Sequence[float] = 1.0
    j_rotor: float | Sequence[float] = 6.0e-5
    # Gearbox
    gear_ratio: float | Sequence[float] = 9.0
    efficiency: float | Sequence[float] = 0.9
    backlash_rad: float | Sequence[float] = 0.002
    tau_coulomb: float | Sequence[float] = 0.30
    tau_static: float | Sequence[float] = 0.45
    stribeck_vel: float | Sequence[float] = 0.5
    viscous: float | Sequence[float] = 0.02
    fric_eps: float | Sequence[float] = 0.02
    # Thermal
    c_th: float | Sequence[float] = 30.0
    r_th: float | Sequence[float] = 2.0
    t_amb: float | Sequence[float] = 25.0
    t_warn: float | Sequence[float] = 80.0
    t_max: float | Sequence[float] = 120.0
    # Battery (shared per environment)
    n_series: int = 6
    capacity_ah: float = 5.0
    r_bat_ohm: float = 0.06
    eta_inverter: float = 0.97
    p_quiescent_w: float = 2.0
    soc0: float = 1.0
    ocv_table: tuple[float, ...] = field(default_factory=lambda: _LIPO_OCV)
    # Integration
    n_substeps: int = 4


_KERNEL_SRC = r"""
#define NPRM {nprm}
#define P_(name, k) prm[(name) * N + (k)]
enum {{ {enum} }};

__device__ __forceinline__ real_t bl_stribeck(real_t w, real_t tc, real_t ts, real_t vs, real_t bv, real_t eps) {{
    real_t r = w / vs;
    real_t mag = tc + (ts - tc) * r_exp(-r * r);
    return mag * r_tanh(w / eps) + bv * w;
}}

__device__ __forceinline__ real_t bl_ocv(real_t soc, const real_t* tab, int K) {{
    real_t f = r_clamp(soc, R(0.0), R(1.0)) * (real_t)(K - 1);
    int i0 = (int)f;
    if (i0 > K - 2) i0 = K - 2;
    if (i0 < 0) i0 = 0;
    real_t w = f - (real_t)i0;
    return tab[i0] * (R(1.0) - w) + tab[i0 + 1] * w;
}}

extern "C" __global__ void bldc_step_kernel(
    int B, int N, int n_sub, real_t h,
    const real_t* __restrict__ prm,
    const real_t* __restrict__ bat,
    const real_t* __restrict__ ocv, int K,
    const real_t* __restrict__ q, const real_t* __restrict__ qd,
    const real_t* __restrict__ q_des, const real_t* __restrict__ qd_des, const real_t* __restrict__ tau_ff,
    real_t* __restrict__ i_q, real_t* __restrict__ di_q, real_t* __restrict__ omega_m,
    real_t* __restrict__ play, real_t* __restrict__ temp,
    real_t* __restrict__ soc, real_t* __restrict__ v_bus, real_t* __restrict__ i_bus,
    real_t* __restrict__ tau_out, real_t* __restrict__ tau_motor, real_t* __restrict__ p_elec,
    real_t* __restrict__ derate, real_t* __restrict__ r_wind, real_t* __restrict__ i_ref_out,
    real_t* __restrict__ engaged
) {{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= B) return;
    const real_t n_s = bat[0], cap = bat[1], r_bat = bat[2], eta_inv = bat[3], p_q = bat[4];
    real_t vb = v_bus[e];
    real_t sc = soc[e];
    real_t ib = i_bus[e];
    const real_t inv_sub = R(1.0) / (real_t)n_sub;
    for (int k = 0; k < N; ++k) tau_out[(size_t)e * N + k] = R(0.0);
    for (int s = 0; s < n_sub; ++s) {{
        real_t psum = R(0.0);
        for (int k = 0; k < N; ++k) {{
            size_t ix = (size_t)e * N + k;
            real_t Ng = P_(P_gear_ratio, k), eta = P_(P_efficiency, k), kt = P_(P_kt, k), ke = P_(P_ke, k);
            real_t qv = q[ix], qdv = qd[ix];
            real_t tau_cmd = P_(P_kp, k) * (q_des[ix] - qv) + P_(P_kd, k) * ((qd_des != nullptr ? qd_des[ix] : R(0.0)) - qdv)
                           + (tau_ff != nullptr ? tau_ff[ix] : R(0.0));
            real_t i_cmd = tau_cmd / (Ng * kt * eta);
            real_t T = temp[ix];
            real_t RT = P_(P_r0, k) * (R(1.0) + P_(P_alpha_cu, k) * (T - R(25.0)));
            real_t sfrac = r_clamp((T - P_(P_t_warn, k)) / (P_(P_t_max, k) - P_(P_t_warn, k)), R(0.0), R(1.0));
            real_t der = R(1.0) - sfrac * sfrac * (R(3.0) - R(2.0) * sfrac);
            real_t wm = omega_m[ix];
            real_t wmot = Ng * wm;
            real_t vmax = P_(P_k_mod, k) * vb;
            real_t imd = P_(P_i_max, k) * der;
            real_t i_hi = r_clamp((vmax - ke * wmot) / RT, -imd, imd);
            real_t i_lo = r_clamp((-vmax - ke * wmot) / RT, -imd, imd);
            real_t iref = r_min(r_max(i_cmd, i_lo), i_hi);
            real_t wc = P_(P_wc, k);
            real_t x0 = i_q[ix] - iref, v0 = di_q[ix];
            real_t ex = r_exp(-wc * h);
            real_t ic = iref + (x0 + (v0 + wc * x0) * h) * ex;
            real_t dic = (v0 - wc * (v0 + wc * x0) * h) * ex;
            real_t taum = Ng * kt * eta * ic;
            real_t tc = P_(P_tau_c, k), ts = P_(P_tau_s, k), vs = P_(P_v_s, k), bv = P_(P_b_v, k), feps = P_(P_fric_eps, k);
            real_t hb = P_(P_half_backlash, k);
            real_t pp = play[ix];
            real_t tnet = taum - bl_stribeck(wm, tc, ts, vs, bv, feps);
            const real_t tol = R(1e-7);
            int eng = (hb <= R(0.0)) || ((pp >= hb - tol) && (tnet >= R(0.0))) || ((pp <= -hb + tol) && (tnet <= R(0.0)));
            real_t tsub;
            if (eng) {{
                tsub = taum - bl_stribeck(qdv, tc, ts, vs, bv, feps);
                wm = qdv;
                pp = r_clamp(pp, -hb, hb);
            }} else {{
                real_t J = P_(P_j_out, k);
                real_t kl = ts / feps + bv;
                real_t wf = (wm + h * (tnet + kl * wm) / J) / (R(1.0) + h * kl / J);
                real_t pf = pp + h * (wf - qdv);
                if (pf > hb) {{ pf = hb; wf = qdv; }}
                if (pf < -hb) {{ pf = -hb; wf = qdv; }}
                wm = wf;
                pp = pf;
                tsub = R(0.0);
            }}
            real_t pe = (RT * ic + ke * wmot) * ic;
            real_t I2 = ic * ic;
            real_t cth = P_(P_c_th, k), rth = P_(P_r_th, k), r0 = P_(P_r0, k), al = P_(P_alpha_cu, k);
            real_t den = r_max(cth / h - I2 * r0 * al + R(1.0) / rth, R(0.05) * cth / h);
            T = (cth * T / h + I2 * r0 * (R(1.0) - R(25.0) * al) + P_(P_t_amb, k) / rth) / den;
            i_q[ix] = ic; di_q[ix] = dic; omega_m[ix] = wm; play[ix] = pp; temp[ix] = T;
            tau_out[ix] += tsub * inv_sub;
            tau_motor[ix] = taum; p_elec[ix] = pe; derate[ix] = der; r_wind[ix] = RT; i_ref_out[ix] = iref;
            engaged[ix] = eng ? R(1.0) : R(0.0);
            psum += pe;
        }}
        real_t ptot = psum / eta_inv + p_q;
        real_t voc = n_s * bl_ocv(sc, ocv, K);
        real_t disc = r_max(voc * voc - R(4.0) * r_bat * ptot, R(0.0));
        vb = R(0.5) * (voc + r_sqrt(disc));
        ib = ptot / vb;
        sc = r_clamp(sc - ib * h / (R(3600.0) * cap), R(0.0), R(1.0));
    }}
    v_bus[e] = vb; soc[e] = sc; i_bus[e] = ib;
}}
"""


class BrushlessActuatorModel:
    """Batched GPU geared-BLDC actuator with FOC current envelope, backlash, thermal and battery state."""

    BLOCK_THREADS: int = 64

    def __init__(
        self,
        cfg: ActuatorElectroMechCfg | None = None,
        n_act: int = 1,
        batch: int = 1,
        *,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype = torch.float32,
        backend: str = 'torch',
    ) -> None:
        self.cfg = cfg if cfg is not None else ActuatorElectroMechCfg()
        self.n_act = int(n_act)
        self.batch = int(batch)
        self.device = torch.device(device)
        self.dtype = dtype
        if backend not in ('torch', 'nvrtc'):
            raise ValueError(f"backend must be 'torch' or 'nvrtc', got {backend!r}")
        self.backend = backend
        c = self.cfg
        if int(c.n_substeps) < 1:
            raise ValueError('n_substeps must be >= 1')

        def vec(val: float | Sequence[float]) -> torch.Tensor:
            t = torch.as_tensor(val, device=self.device, dtype=dtype).reshape(-1)
            if t.numel() == 1:
                t = t.expand(self.n_act)
            if t.numel() != self.n_act:
                raise ValueError(f'parameter length {t.numel()} != n_act {self.n_act}')
            return t.clone().contiguous()

        N = vec(c.gear_ratio)
        J = vec(c.j_rotor)
        self.p: dict[str, torch.Tensor] = {
            'kp': vec(c.kp), 'kd': vec(c.kd), 'gear_ratio': N, 'efficiency': vec(c.efficiency),
            'kt': vec(c.kt), 'ke': vec(c.ke), 'r0': vec(c.r_phase_ohm), 'alpha_cu': vec(c.alpha_cu),
            'i_max': vec(c.i_max_a), 'wc': 2.0 * math.pi * vec(c.current_bw_hz),
            'tau_c': vec(c.tau_coulomb), 'tau_s': vec(c.tau_static), 'v_s': vec(c.stribeck_vel),
            'b_v': vec(c.viscous), 'fric_eps': vec(c.fric_eps), 'half_backlash': 0.5 * vec(c.backlash_rad),
            'j_out': (N * N * J).clamp_min(1e-9), 'c_th': vec(c.c_th), 'r_th': vec(c.r_th),
            't_amb': vec(c.t_amb), 't_warn': vec(c.t_warn), 't_max': vec(c.t_max), 'k_mod': vec(c.k_mod),
        }
        self._prm = torch.stack([self.p[k] for k in _PARAM_NAMES], dim=0).contiguous()
        self._bat = torch.tensor(
            [float(c.n_series), float(c.capacity_ah), float(c.r_bat_ohm), float(c.eta_inverter), float(c.p_quiescent_w)],
            device=self.device, dtype=dtype,
        )
        self._ocv = torch.tensor(list(c.ocv_table), device=self.device, dtype=dtype)

        B, n, dev = self.batch, self.n_act, self.device
        z = lambda *s: torch.zeros(s, device=dev, dtype=dtype)  # noqa: E731
        self.i_q, self.di_q, self.omega_m, self.gear_play = z(B, n), z(B, n), z(B, n), z(B, n)
        self.temp = z(B, n)
        self.soc, self.v_bus, self.i_bus = z(B), z(B), z(B)
        self.tau_out, self.tau_motor, self.p_elec = z(B, n), z(B, n), z(B, n)
        self.derate, self.r_wind, self.i_ref, self.engaged = z(B, n), z(B, n), z(B, n), z(B, n)
        self._zeros_bn = z(B, n)
        self._mod = None
        if backend == 'nvrtc':
            self._compile()
        self.reset()

    # ------------------------------------------------------------------
    @property
    def armature(self) -> torch.Tensor:
        """Reflected rotor inertia ``N^2 J_rotor`` per actuator (add to joint armature)."""
        return self.p['j_out']

    def reset(self, env_mask: torch.Tensor | None = None) -> None:
        """Reset electrical/thermal/mechanical state (all envs, or where ``env_mask`` is True)."""
        c = self.cfg
        soc0 = torch.full_like(self.soc, float(c.soc0))
        voc = float(c.n_series) * lipo_ocv_per_cell(soc0, self._ocv)
        t_amb = self.p['t_amb'].expand_as(self.temp)
        if env_mask is None:
            for t in (self.i_q, self.di_q, self.omega_m, self.gear_play, self.tau_out, self.tau_motor,
                      self.p_elec, self.i_ref, self.engaged, self.i_bus):
                t.zero_()
            self.temp.copy_(t_amb)
            self.soc.copy_(soc0)
            self.v_bus.copy_(voc)
            self.derate.fill_(1.0)
            self.r_wind.copy_(self.p['r0'].expand_as(self.r_wind))
            return
        m = torch.as_tensor(env_mask, device=self.device, dtype=torch.bool).reshape(-1)
        m2 = m[:, None]
        for t in (self.i_q, self.di_q, self.omega_m, self.gear_play, self.tau_out, self.tau_motor,
                  self.p_elec, self.i_ref, self.engaged):
            t.copy_(torch.where(m2, torch.zeros_like(t), t))
        self.temp.copy_(torch.where(m2, t_amb, self.temp))
        self.soc.copy_(torch.where(m, soc0, self.soc))
        self.v_bus.copy_(torch.where(m, voc, self.v_bus))
        self.i_bus.copy_(torch.where(m, torch.zeros_like(self.i_bus), self.i_bus))

    def stribeck(self, w: torch.Tensor) -> torch.Tensor:
        p = self.p
        r = w / p['v_s']
        mag = p['tau_c'] + (p['tau_s'] - p['tau_c']) * torch.exp(-r * r)
        return mag * torch.tanh(w / p['fric_eps']) + p['b_v'] * w

    def max_output_torque(
        self, omega_out: torch.Tensor, v_bus: torch.Tensor | float | None = None, temp: torch.Tensor | float | None = None
    ) -> torch.Tensor:
        """Analytic motoring-quadrant envelope ``N kt eta clip((k_mod V - Ke N |w|)/R(T), 0, I_max derate(T))``."""
        p = self.p
        vb = self.v_bus[:, None] if v_bus is None else torch.as_tensor(v_bus, device=self.device, dtype=self.dtype)
        T = self.temp if temp is None else torch.as_tensor(temp, device=self.device, dtype=self.dtype)
        RT = p['r0'] * (1.0 + p['alpha_cu'] * (T - 25.0))
        s = ((T - p['t_warn']) / (p['t_max'] - p['t_warn'])).clamp(0.0, 1.0)
        der = 1.0 - s * s * (3.0 - 2.0 * s)
        i_env = ((p['k_mod'] * vb - p['ke'] * p['gear_ratio'] * omega_out.abs()) / RT)
        i_env = torch.minimum(i_env.clamp_min(0.0), p['i_max'] * der)
        return p['gear_ratio'] * p['kt'] * p['efficiency'] * i_env

    # ------------------------------------------------------------------
    def _compile(self) -> None:
        from flexgraph.gpu_nvrtc import _load_common_cuh
        from serpworm.physics.rom_nvrtc import NvrtcModule

        use_fp64 = self.dtype == torch.float64
        enum = ', '.join(f'P_{n} = {i}' for i, n in enumerate(_PARAM_NAMES))
        src = (
            f'#define FG_USE_FP64 {1 if use_fp64 else 0}\n'
            + _load_common_cuh()
            + _KERNEL_SRC.format(nprm=len(_PARAM_NAMES), enum=enum)
        )
        key = f'bldc_actuator_v1_{"fp64" if use_fp64 else "fp32"}_{hashlib.sha256(src.encode()).hexdigest()[:14]}'
        with torch.cuda.device(self.device):
            dev_idx = self.device.index if self.device.index is not None else int(torch.cuda.current_device())
            cache_key = f'{key}_dev{dev_idx}'
            mod = _MOD_CACHE.get(cache_key)
            if mod is None:
                mod = NvrtcModule(src, key, extra_opts=(), use_cache=True)
                mod.func('bldc_step_kernel')
                _MOD_CACHE[cache_key] = mod
        self._mod = mod

    @staticmethod
    def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
        return ctypes.c_void_p(0) if t is None else ctypes.c_void_p(int(t.data_ptr()))

    def _prep(self, t: torch.Tensor | float | None) -> torch.Tensor | None:
        if t is None:
            return None
        x = torch.as_tensor(t, device=self.device, dtype=self.dtype)
        return x.expand(self.batch, self.n_act).contiguous()

    def step(
        self,
        q: torch.Tensor,
        qd: torch.Tensor,
        q_des: torch.Tensor,
        dt: float,
        *,
        qd_des: torch.Tensor | None = None,
        tau_ff: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Advance actuator state over ``dt`` (joint ``q``/``qd`` held) and return ``(tau_out, telemetry)``."""
        q_ = self._prep(q)
        qd_ = self._prep(qd)
        qdes_ = self._prep(q_des)
        qdd_ = self._prep(qd_des)
        ff_ = self._prep(tau_ff)
        n_sub = int(self.cfg.n_substeps)
        h = float(dt) / n_sub
        if self.backend == 'nvrtc':
            cs = ctypes.c_double if self.dtype == torch.float64 else ctypes.c_float
            P = self._ptr
            blocks = (self.batch + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
            self._mod.launch(  # type: ignore[union-attr]
                'bldc_step_kernel', (blocks, 1, 1), (self.BLOCK_THREADS, 1, 1),
                [
                    ctypes.c_int(self.batch), ctypes.c_int(self.n_act), ctypes.c_int(n_sub), cs(h),
                    P(self._prm), P(self._bat), P(self._ocv), ctypes.c_int(self._ocv.numel()),
                    P(q_), P(qd_), P(qdes_), P(qdd_), P(ff_),
                    P(self.i_q), P(self.di_q), P(self.omega_m), P(self.gear_play), P(self.temp),
                    P(self.soc), P(self.v_bus), P(self.i_bus),
                    P(self.tau_out), P(self.tau_motor), P(self.p_elec), P(self.derate), P(self.r_wind),
                    P(self.i_ref), P(self.engaged),
                ],
            )
        else:
            self._step_torch(q_, qd_, qdes_, qdd_, ff_, h, n_sub)
        return self.tau_out, self.telemetry()

    def _step_torch(
        self,
        q: torch.Tensor,
        qd: torch.Tensor,
        q_des: torch.Tensor,
        qd_des: torch.Tensor | None,
        tau_ff: torch.Tensor | None,
        h: float,
        n_sub: int,
    ) -> None:
        p = self.p
        Ng, eta, kt, ke = p['gear_ratio'], p['efficiency'], p['kt'], p['ke']
        tau_cmd = p['kp'] * (q_des - q) + p['kd'] * ((qd_des if qd_des is not None else 0.0) - qd)
        if tau_ff is not None:
            tau_cmd = tau_cmd + tau_ff
        i_cmd = tau_cmd / (Ng * kt * eta)
        hb = p['half_backlash']
        wc = p['wc']
        ex = torch.exp(-wc * h)
        kl = p['tau_s'] / p['fric_eps'] + p['b_v']
        acc = torch.zeros_like(self.tau_out)
        i, di, wm, pp, T = self.i_q, self.di_q, self.omega_m, self.gear_play, self.temp
        vb, soc = self.v_bus, self.soc
        n_s, cap, r_bat, eta_inv, p_q = (float(v) for v in (
            self.cfg.n_series, self.cfg.capacity_ah, self.cfg.r_bat_ohm, self.cfg.eta_inverter, self.cfg.p_quiescent_w))
        for _ in range(n_sub):
            RT = p['r0'] * (1.0 + p['alpha_cu'] * (T - 25.0))
            sfrac = ((T - p['t_warn']) / (p['t_max'] - p['t_warn'])).clamp(0.0, 1.0)
            der = 1.0 - sfrac * sfrac * (3.0 - 2.0 * sfrac)
            wmot = Ng * wm
            vmax = p['k_mod'] * vb[:, None]
            imd = p['i_max'] * der
            i_hi = torch.clamp((vmax - ke * wmot) / RT, -imd, imd)
            i_lo = torch.clamp((-vmax - ke * wmot) / RT, -imd, imd)
            iref = torch.minimum(torch.maximum(i_cmd, i_lo), i_hi)
            x0 = i - iref
            ic = iref + (x0 + (di + wc * x0) * h) * ex
            dic = (di - wc * (di + wc * x0) * h) * ex
            taum = Ng * kt * eta * ic
            tnet = taum - self.stribeck(wm)
            tol = 1e-7
            eng = (hb <= 0.0) | ((pp >= hb - tol) & (tnet >= 0.0)) | ((pp <= -hb + tol) & (tnet <= 0.0))
            t_eng = taum - self.stribeck(qd)
            wf = (wm + h * (tnet + kl * wm) / p['j_out']) / (1.0 + h * kl / p['j_out'])
            pf = pp + h * (wf - qd)
            hit = (pf > hb) | (pf < -hb)
            pf = torch.maximum(torch.minimum(pf, hb), -hb)
            wf = torch.where(hit, qd, wf)
            wm_new = torch.where(eng, qd, wf)
            pp_new = torch.where(eng, torch.maximum(torch.minimum(pp, hb), -hb), pf)
            tsub = torch.where(eng, t_eng, torch.zeros_like(t_eng))
            pe = (RT * ic + ke * wmot) * ic
            I2 = ic * ic
            den = torch.maximum(
                p['c_th'] / h - I2 * p['r0'] * p['alpha_cu'] + 1.0 / p['r_th'], 0.05 * p['c_th'] / h
            )
            T = (p['c_th'] * T / h + I2 * p['r0'] * (1.0 - 25.0 * p['alpha_cu']) + p['t_amb'] / p['r_th']) / den
            i, di, wm, pp = ic, dic, wm_new, pp_new
            acc = acc + tsub / n_sub
            ptot = pe.sum(dim=-1) / eta_inv + p_q
            voc = n_s * lipo_ocv_per_cell(soc, self._ocv)
            disc = (voc * voc - 4.0 * r_bat * ptot).clamp_min(0.0)
            vb = 0.5 * (voc + torch.sqrt(disc))
            ib = ptot / vb
            soc = (soc - ib * h / (3600.0 * cap)).clamp(0.0, 1.0)
            self.tau_motor.copy_(taum)
            self.p_elec.copy_(pe)
            self.derate.copy_(der)
            self.r_wind.copy_(RT)
            self.i_ref.copy_(iref)
            self.engaged.copy_(eng.to(self.dtype))
            self.i_bus.copy_(ib)
        self.i_q.copy_(i)
        self.di_q.copy_(di)
        self.omega_m.copy_(wm)
        self.gear_play.copy_(pp)
        self.temp.copy_(T)
        self.v_bus.copy_(vb)
        self.soc.copy_(soc)
        self.tau_out.copy_(acc)

    def telemetry(self) -> dict[str, torch.Tensor]:
        return {
            'tau_out': self.tau_out,
            'tau_motor': self.tau_motor,
            'i_q': self.i_q,
            'i_ref': self.i_ref,
            'omega_motor': self.omega_m * self.p['gear_ratio'],
            'gear_play': self.gear_play,
            'engaged': self.engaged,
            'temp': self.temp,
            'r_winding': self.r_wind,
            'derate': self.derate,
            'p_elec': self.p_elec,
            'v_bus': self.v_bus,
            'i_bus': self.i_bus,
            'soc': self.soc,
        }
