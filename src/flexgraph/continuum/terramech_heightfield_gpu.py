"""High-Throughput NVRTC GPU Deformable Terramechanics Heightfield (`sm_120`).

Implements batched ``B``-environment deformable terrain on PyTorch's active CUDA stream
via zero-``nvcc`` NVRTC kernels:
  * **Bekker-Wong Pressure-Sinkage + Elasto-Plastic Unloading/Reloading**:
    Virgin loading along ``p = (k_c / b + k_phi) * z_tot^n`` and stiff elastic
    unloading/reloading ``p = k_unload * dz`` inside pre-compacted ruts, plus
    Wong-Reece slip-sinkage excavation ``k_slip_sink * |v_tan| * dt``.
  * **Janosi-Hanamoto Shear + Directional Anisotropy + Rankine Bulldozing**:
    Integrates cumulative shear displacement ``j`` for
    ``tau = (c + sigma * tan(phi)) * (1 - exp(-j / K))``, modulates by elliptic
    anisotropic multipliers ``(mu_fwd, mu_rev, mu_lat)`` with smooth stick
    regularization, and adds Rankine passive earth-pressure bulldozing drag
    ``0.5 * k_bulldoze * rho * g * K_p * w * h_berm^2`` from ahead berms.
  * **Exact Volume-Conserving Rut & Perimeter Rim Deposition**:
    Lock-free ``atomicCAS`` rut minimization guarantees zero double-excavation across
    overlapping patches and scatters displaced soil volume into the perimeter berm.
  * **Mass-Conserving Angle-of-Repose Avalanche Slumping**:
    8-neighbor pairwise checkerboard Gauss-Seidel relaxation transferring excess
    height above ``tan(phi_deg)`` while conserving total soil volume ``sum(rut + rim)``.
  * **MPM Calibration & SDF Bridge**:
    Includes ``fit_terramech_from_mpm_curves`` and ``to_grid_heightfield``.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
from typing import Any, NamedTuple, Sequence

import numpy as np
import torch

from flexgraph.continuum.soft_fem_gpu import (
    _compile_continuum_module,
    _ptr,
)
from flexgraph.gpu_nvrtc import is_gpu_nvrtc_available
from flexgraph.sdf_world import GridHeightFieldSDF
from flexgraph.shared_kernels import load_kernel_source

__all__ = [
    'TERRAMECH_PRESETS',
    'TerramechMaterialCfg',
    'TerramechContactResult',
    'GpuDeformableTerrain',
    'fit_terramech_from_mpm_curves',
]


@dataclass
class TerramechMaterialCfg:
    """Soil / deformable terrain constitutive parameters (Bekker-Wong + Janosi-Hanamoto)."""

    k_c: float = 990.0             # Cohesive sinkage modulus (N/m^{n+1})
    k_phi: float = 1.528e6         # Frictional sinkage modulus (N/m^{n+2})
    n_exp: float = 1.10            # Bekker-Wong sinkage exponent
    k_unload: float = 8.0e6        # Elastic unloading/reloading stiffness (N/m^3)
    k_slip_sink: float = 0.20      # Wong-Reece slip-sinkage gain
    cohesion_pa: float = 0.0       # Mohr-Coulomb cohesion c (Pa)
    phi_deg: float = 34.0          # Internal friction angle phi (deg)
    k_shear_m: float = 0.025       # Janosi-Hanamoto shear deformation modulus K (m)
    mu_fwd: float = 1.0            # Anisotropic forward tangential multiplier
    mu_rev: float = 1.0            # Anisotropic reverse tangential multiplier
    mu_lat: float = 1.0            # Anisotropic lateral tangential multiplier
    k_bulldoze: float = 1.0        # Rankine passive bulldozing drag coefficient
    damping_ns_m3: float = 3000.0  # Normal viscoelastic damping per unit area (N*s/m^3)
    rim_fraction: float = 1.0      # Fraction of displaced rut deposited into perimeter berm
    slump_rate: float = 0.35       # Fraction relaxing super-repose slopes per avalanche step
    rho_soil: float = 1650.0       # Soil bulk density (kg/m^3)


TERRAMECH_PRESETS: dict[str, TerramechMaterialCfg] = {
    'dry_sand': TerramechMaterialCfg(
        k_c=990.0,
        k_phi=1.528e6,
        n_exp=1.10,
        k_unload=8.0e6,
        k_slip_sink=0.20,
        cohesion_pa=0.0,
        phi_deg=34.0,
        k_shear_m=0.025,
        mu_fwd=1.0,
        mu_rev=1.0,
        mu_lat=1.0,
        k_bulldoze=1.0,
        damping_ns_m3=3000.0,
        rim_fraction=1.0,
        slump_rate=0.35,
        rho_soil=1650.0,
    ),
    'wet_clay': TerramechMaterialCfg(
        k_c=1.32e4,
        k_phi=6.92e5,
        n_exp=0.55,
        k_unload=3.0e7,
        k_slip_sink=0.10,
        cohesion_pa=12000.0,
        phi_deg=18.0,
        k_shear_m=0.015,
        mu_fwd=1.0,
        mu_rev=1.0,
        mu_lat=1.0,
        k_bulldoze=1.10,
        damping_ns_m3=5500.0,
        rim_fraction=1.0,
        slump_rate=0.15,
        rho_soil=1850.0,
    ),
    'loose_gravel': TerramechMaterialCfg(
        k_c=2.0e3,
        k_phi=2.20e6,
        n_exp=1.05,
        k_unload=1.2e7,
        k_slip_sink=0.22,
        cohesion_pa=0.0,
        phi_deg=38.0,
        k_shear_m=0.020,
        mu_fwd=1.0,
        mu_rev=1.0,
        mu_lat=1.0,
        k_bulldoze=1.20,
        damping_ns_m3=3500.0,
        rim_fraction=1.0,
        slump_rate=0.40,
        rho_soil=1750.0,
    ),
    'turf_grass': TerramechMaterialCfg(
        k_c=1.8e4,
        k_phi=1.20e6,
        n_exp=0.85,
        k_unload=1.5e7,
        k_slip_sink=0.08,
        cohesion_pa=6500.0,
        phi_deg=30.0,
        k_shear_m=0.030,
        mu_fwd=1.0,
        mu_rev=1.0,
        mu_lat=1.0,
        k_bulldoze=0.90,
        damping_ns_m3=4500.0,
        rim_fraction=1.0,
        slump_rate=0.10,
        rho_soil=1450.0,
    ),
    'snow_pack': TerramechMaterialCfg(
        k_c=4.37e3,
        k_phi=1.97e5,
        n_exp=1.45,
        k_unload=2.5e6,
        k_slip_sink=0.25,
        cohesion_pa=2200.0,
        phi_deg=22.0,
        k_shear_m=0.040,
        mu_fwd=1.0,
        mu_rev=1.0,
        mu_lat=1.0,
        k_bulldoze=0.85,
        damping_ns_m3=2200.0,
        rim_fraction=1.0,
        slump_rate=0.25,
        rho_soil=450.0,
    ),
}


class TerramechContactResult(NamedTuple):
    """Per-contact-site force, terrain normal, sinkage, and shear state tensors ``[B, M, ...]``."""

    force_w: torch.Tensor        # (B, M, 3) total contact force applied to body in world frame (N)
    normal_w: torch.Tensor       # (B, M, 3) terrain outward unit normal at contact point
    penetration: torch.Tensor    # (B, M) active penetration dz into current deformed surface (m)
    sinkage: torch.Tensor        # (B, M) total Bekker-Wong sinkage z_tot below reference (m)
    normal_force: torch.Tensor   # (B, M) scalar normal force F_n (N)
    shear_stress_pa: torch.Tensor  # (B, M) Janosi-Hanamoto shear stress tau_jh (Pa)
    slip_j: torch.Tensor         # (B, M) updated cumulative shear displacement j (m)
    in_contact: torch.Tensor     # (B, M) bool mask of active normal contact


def _resolve_material(material: TerramechMaterialCfg | str) -> TerramechMaterialCfg:
    if isinstance(material, str):
        key = material.strip().lower()
        if key not in TERRAMECH_PRESETS:
            raise ValueError(
                f'Unknown terramech preset {material!r}; expected one of {tuple(TERRAMECH_PRESETS)}'
            )
        cfg = TERRAMECH_PRESETS[key]
        return TerramechMaterialCfg(**vars(cfg))
    if isinstance(material, TerramechMaterialCfg):
        return TerramechMaterialCfg(**vars(material))
    raise TypeError(f'material must be TerramechMaterialCfg or preset name, got {type(material).__name__}')


def _generate_terramech_cuda_source(use_fp64: bool) -> str:
    return (
        f'#define FG_USE_FP64 {1 if use_fp64 else 0}\n'
        + load_kernel_source('wave_terramech.cu')
    )


class GpuDeformableTerrain:
    """High-throughput batched GPU deformable terramechanics heightfield (up to ``B >= 4096``)."""

    BLOCK_THREADS: int = 256

    def __init__(
        self,
        nx: int = 64,
        ny: int = 64,
        x_range: tuple[float, float] = (-1.0, 1.0),
        y_range: tuple[float, float] = (-1.0, 1.0),
        *,
        batch: int = 1,
        material: TerramechMaterialCfg | str = 'dry_sand',
        base_h: torch.Tensor | GridHeightFieldSDF | float | None = None,
        z_offset: float = 0.0,
        max_contacts: int | None = None,
        gravity: float = 9.81,
        erodible_base: bool = True,
        max_rut_depth: float = 0.5,
        j_decay_hz: float = 10.0,
        v_stick_m_s: float = 1e-3,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype = torch.float32,
    ):
        if not is_gpu_nvrtc_available():
            raise RuntimeError('CUDA GPU + NVRTC runtime required for GpuDeformableTerrain')
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(f'dtype must be float32 or float64, got {dtype}')
        if int(batch) <= 0:
            raise ValueError(f'batch must be >= 1, got {batch}')

        self.device = torch.device(device)
        if self.device.type != 'cuda':
            self.device = torch.device('cuda')
        self.device = torch.empty(0, device=self.device).device
        self.dtype = dtype
        self.batch = int(batch)
        self.material = _resolve_material(material)
        self.gravity = float(gravity)
        self.erodible_base = bool(erodible_base)
        self.max_rut_depth = max(1e-4, float(max_rut_depth))
        self.j_decay_hz = max(0.0, float(j_decay_hz))
        self.v_stick_m_s = max(1e-6, float(v_stick_m_s))

        if isinstance(base_h, GridHeightFieldSDF):
            h_src = base_h.heights + float(base_h.z_offset) + float(z_offset)
            x_range = base_h.x_range
            y_range = base_h.y_range
            nx, ny = int(h_src.shape[0]), int(h_src.shape[1])
            base_t = h_src.to(device=self.device, dtype=self.dtype).contiguous()
        elif isinstance(base_h, torch.Tensor):
            if base_h.ndim == 2:
                nx, ny = int(base_h.shape[0]), int(base_h.shape[1])
                base_t = (base_h.to(device=self.device, dtype=self.dtype) + float(z_offset)).contiguous()
            elif base_h.ndim == 3:
                if int(base_h.shape[0]) != self.batch:
                    raise ValueError(
                        f'Batched base_h leading dim {base_h.shape[0]} != batch {self.batch}'
                    )
                nx, ny = int(base_h.shape[1]), int(base_h.shape[2])
                base_t = (base_h.to(device=self.device, dtype=self.dtype) + float(z_offset)).contiguous()
            else:
                raise ValueError(f'base_h tensor must be 2D or 3D, got shape {tuple(base_h.shape)}')
        elif base_h is None:
            base_t = torch.full((int(nx), int(ny)), float(z_offset), device=self.device, dtype=self.dtype)
        else:
            base_t = torch.full(
                (int(nx), int(ny)), float(base_h) + float(z_offset), device=self.device, dtype=self.dtype
            )

        self.nx = int(nx)
        self.ny = int(ny)
        if self.nx < 2 or self.ny < 2:
            raise ValueError(f'Grid dimensions must be >= 2, got ({self.nx}, {self.ny})')
        x0, x1 = float(x_range[0]), float(x_range[1])
        y0, y1 = float(y_range[0]), float(y_range[1])
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f'Invalid terrain bounds x={x_range}, y={y_range}')
        self.x_range = (x0, x1)
        self.y_range = (y0, y1)
        self.dx = (x1 - x0) / float(self.nx - 1)
        self.dy = (y1 - y0) / float(self.ny - 1)
        self.d_diag = math.hypot(self.dx, self.dy)

        self.base_h = base_t
        self._base_batched = 1 if base_t.ndim == 3 else 0
        self.rut_grid = torch.zeros((self.batch, self.nx, self.ny), device=self.device, dtype=self.dtype)
        self.rim_grid = torch.zeros((self.batch, self.nx, self.ny), device=self.device, dtype=self.dtype)

        m_init = 0 if max_contacts is None else max(0, int(max_contacts))
        self.slip_j = torch.zeros((self.batch, m_init), device=self.device, dtype=self.dtype)
        self._rut_targets = torch.zeros((self.batch, m_init), device=self.device, dtype=self.dtype)

        use_fp64 = self.dtype == torch.float64
        src = _generate_terramech_cuda_source(use_fp64)
        self._mod = _compile_continuum_module(
            src,
            'fg_terramech_hf_v2',
            use_fp64=use_fp64,
            device=self.device,
            kernel_names=(
                'terramech_contact_kernel',
                'terramech_update_terrain_kernel',
                'terramech_avalanche_kernel',
            ),
        )
        self._c_scalar = ctypes.c_double if use_fp64 else ctypes.c_float
        self._avalanche_iter_parity = 0
        self._avalanche_graph_fwd: torch.cuda.CUDAGraph | None = None
        self._avalanche_graph_rev: torch.cuda.CUDAGraph | None = None

    @classmethod
    def from_grid_heightfield(
        cls,
        hf: GridHeightFieldSDF,
        *,
        batch: int = 1,
        material: TerramechMaterialCfg | str = 'dry_sand',
        max_contacts: int | None = None,
        gravity: float = 9.81,
        erodible_base: bool = True,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype = torch.float32,
    ) -> 'GpuDeformableTerrain':
        """Construct a ``GpuDeformableTerrain`` directly from a ``GridHeightFieldSDF``."""
        return cls(
            base_h=hf,
            batch=batch,
            material=material,
            max_contacts=max_contacts,
            gravity=gravity,
            erodible_base=erodible_base,
            device=device,
            dtype=dtype,
        )

    def _ensure_batched_vec3(self, t: torch.Tensor, name: str, m_expected: int | None = None) -> torch.Tensor:
        if t.device != self.device or t.dtype != self.dtype:
            t = t.to(device=self.device, dtype=self.dtype)
        if t.ndim == 2:
            if t.shape[1] != 3:
                raise ValueError(f'{name} must have last dim 3, got {tuple(t.shape)}')
            t = t[None].expand(self.batch, t.shape[0], 3)
        elif t.ndim == 3:
            if int(t.shape[0]) != self.batch or int(t.shape[2]) != 3:
                raise ValueError(f'{name} must have shape ({self.batch}, M, 3), got {tuple(t.shape)}')
        else:
            raise ValueError(f'{name} must be 2D or 3D, got shape {tuple(t.shape)}')
        if m_expected is not None and int(t.shape[1]) != m_expected:
            raise ValueError(f'{name} contact count {t.shape[1]} != expected {m_expected}')
        return t.contiguous()

    def _prepare_site_scalar_or_tensor(
        self,
        val: float | torch.Tensor,
        m: int,
        name: str,
    ) -> tuple[int, int, float, torch.Tensor | None]:
        if isinstance(val, (int, float)):
            return 0, 0, float(val), None
        t = torch.as_tensor(val, device=self.device, dtype=self.dtype)
        if t.ndim == 0:
            if t.is_cuda:
                # Keep 0-D CUDA scalars on device to avoid D2H .item() sync during CUDA Graph capture.
                return 1, 0, 0.0, t.reshape(1).expand(m).contiguous()
            return 0, 0, float(t.item()), None
        if t.ndim == 1:
            if int(t.shape[0]) != m:
                raise ValueError(f'{name} 1D shape {tuple(t.shape)} != ({m},)')
            return 1, 0, 0.0, t.contiguous()
        if t.ndim == 2:
            if int(t.shape[0]) != self.batch or int(t.shape[1]) != m:
                raise ValueError(f'{name} 2D shape {tuple(t.shape)} != ({self.batch}, {m})')
            return 1, 1, 0.0, t.contiguous()
        raise ValueError(f'{name} must be scalar, (M,), or (B, M), got shape {tuple(t.shape)}')

    def step_contacts(
        self,
        pos_w: torch.Tensor,
        vel_w: torch.Tensor,
        *,
        fwd_w: torch.Tensor | None = None,
        patch_radius: float | torch.Tensor = 0.03,
        patch_width: float | torch.Tensor | None = None,
        dt: float = 0.002,
        mu_aniso: torch.Tensor | Sequence[float] | None = None,
        slip_j: torch.Tensor | None = None,
        update_terrain: bool = True,
        avalanche_iters: int = 0,
    ) -> TerramechContactResult:
        """Evaluate batched terramechanics contact forces and update rut/rim grids with zero host sync."""
        pos_t = self._ensure_batched_vec3(pos_w, 'pos_w')
        M = int(pos_t.shape[1])
        vel_t = self._ensure_batched_vec3(vel_w, 'vel_w', M)
        fwd_t = self._ensure_batched_vec3(fwd_w, 'fwd_w', M) if fwd_w is not None else None

        has_r, r_batched, r_scalar, r_t = self._prepare_site_scalar_or_tensor(patch_radius, M, 'patch_radius')
        if patch_width is None:
            has_w, w_batched, w_scalar, w_t = has_r, r_batched, r_scalar, r_t
        else:
            has_w, w_batched, w_scalar, w_t = self._prepare_site_scalar_or_tensor(patch_width, M, 'patch_width')

        has_mu = 0
        mu_batched = 0
        mu_t: torch.Tensor | None = None
        if mu_aniso is not None:
            mt = torch.as_tensor(mu_aniso, device=self.device, dtype=self.dtype)
            if mt.ndim == 1:
                if int(mt.shape[0]) != 3:
                    raise ValueError(f'mu_aniso 1D shape must be (3,), got {tuple(mt.shape)}')
                mt = mt[None].expand(M, 3).contiguous()
                has_mu, mu_batched, mu_t = 1, 0, mt
            elif mt.ndim == 2:
                if mt.shape != (M, 3):
                    raise ValueError(f'mu_aniso 2D shape must be ({M}, 3), got {tuple(mt.shape)}')
                has_mu, mu_batched, mu_t = 1, 0, mt.contiguous()
            elif mt.ndim == 3:
                if mt.shape != (self.batch, M, 3):
                    raise ValueError(f'mu_aniso 3D shape must be ({self.batch}, {M}, 3), got {tuple(mt.shape)}')
                has_mu, mu_batched, mu_t = 1, 1, mt.contiguous()
            else:
                raise ValueError(f'mu_aniso must have shape (3,), (M, 3), or (B, M, 3), got {tuple(mt.shape)}')

        if slip_j is not None:
            if slip_j.device != self.device or slip_j.dtype != self.dtype or slip_j.shape != (self.batch, M):
                raise ValueError(
                    f'slip_j must be on {self.device} with dtype {self.dtype} and shape ({self.batch}, {M})'
                )
            if not slip_j.is_contiguous():
                raise ValueError('slip_j must be contiguous when passed in-place')
            j_buf = slip_j
        else:
            if self.slip_j.shape != (self.batch, M):
                self.slip_j = torch.zeros((self.batch, M), device=self.device, dtype=self.dtype)
            j_buf = self.slip_j

        if self._rut_targets.shape != (self.batch, M):
            self._rut_targets = torch.zeros((self.batch, M), device=self.device, dtype=self.dtype)
        rut_targets_buf = self._rut_targets

        out_force = torch.empty((self.batch, M, 3), device=self.device, dtype=self.dtype)
        out_normal = torch.empty((self.batch, M, 3), device=self.device, dtype=self.dtype)
        out_pen = torch.empty((self.batch, M), device=self.device, dtype=self.dtype)
        out_sink = torch.empty((self.batch, M), device=self.device, dtype=self.dtype)
        out_fn = torch.empty((self.batch, M), device=self.device, dtype=self.dtype)
        out_tau = torch.empty((self.batch, M), device=self.device, dtype=self.dtype)
        out_active_u8 = torch.empty((self.batch, M), device=self.device, dtype=torch.uint8)

        cfg = self.material
        phi_rad = math.radians(float(cfg.phi_deg))
        tan_phi = math.tan(phi_rad)
        sin_phi = math.sin(phi_rad)
        rankine_kp = (1.0 + sin_phi) / max(1.0 - sin_phi, 1e-6)

        cs = self._c_scalar
        n_blocks = (self.batch * M + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
        args = [
            ctypes.c_int(self.batch),
            ctypes.c_int(M),
            ctypes.c_int(self.nx),
            ctypes.c_int(self.ny),
            ctypes.c_int(self._base_batched),
            ctypes.c_int(1 if update_terrain else 0),
            ctypes.c_int(has_r),
            ctypes.c_int(r_batched),
            ctypes.c_int(has_w),
            ctypes.c_int(w_batched),
            ctypes.c_int(has_mu),
            ctypes.c_int(mu_batched),
            ctypes.c_int(1 if fwd_t is not None else 0),
            cs(self.x_range[0]),
            cs(self.x_range[1]),
            cs(self.y_range[0]),
            cs(self.y_range[1]),
            cs(self.dx),
            cs(self.dy),
            cs(float(dt)),
            cs(r_scalar),
            cs(w_scalar),
            cs(cfg.k_c),
            cs(cfg.k_phi),
            cs(cfg.n_exp),
            cs(cfg.k_unload),
            cs(cfg.k_slip_sink),
            cs(cfg.cohesion_pa),
            cs(tan_phi),
            cs(cfg.k_shear_m),
            cs(cfg.mu_fwd),
            cs(cfg.mu_rev),
            cs(cfg.mu_lat),
            cs(cfg.k_bulldoze),
            cs(cfg.damping_ns_m3),
            cs(cfg.rim_fraction),
            cs(cfg.rho_soil),
            cs(self.gravity),
            cs(rankine_kp),
            cs(self.max_rut_depth),
            cs(self.j_decay_hz),
            cs(self.v_stick_m_s),
            _ptr(self.base_h),
            _ptr(pos_t),
            _ptr(vel_t),
            _ptr(fwd_t),
            _ptr(r_t),
            _ptr(w_t),
            _ptr(mu_t),
            _ptr(self.rut_grid),
            _ptr(self.rim_grid),
            _ptr(j_buf),
            _ptr(out_force),
            _ptr(out_normal),
            _ptr(out_pen),
            _ptr(out_sink),
            _ptr(out_fn),
            _ptr(out_tau),
            _ptr(out_active_u8),
            _ptr(rut_targets_buf),
        ]
        if M > 0:
            self._mod.launch(
                'terramech_contact_kernel',
                (n_blocks, 1, 1),
                (self.BLOCK_THREADS, 1, 1),
                args,
            )
            if update_terrain:
                update_args = [
                    ctypes.c_int(self.batch),
                    ctypes.c_int(M),
                    ctypes.c_int(self.nx),
                    ctypes.c_int(self.ny),
                    ctypes.c_int(has_r),
                    ctypes.c_int(r_batched),
                    cs(self.x_range[0]),
                    cs(self.x_range[1]),
                    cs(self.y_range[0]),
                    cs(self.y_range[1]),
                    cs(self.dx),
                    cs(self.dy),
                    cs(r_scalar),
                    cs(cfg.rim_fraction),
                    _ptr(pos_t),
                    _ptr(r_t),
                    _ptr(rut_targets_buf),
                    _ptr(self.rut_grid),
                    _ptr(self.rim_grid),
                ]
                self._mod.launch(
                    'terramech_update_terrain_kernel',
                    (n_blocks, 1, 1),
                    (self.BLOCK_THREADS, 1, 1),
                    update_args,
                )

        if int(avalanche_iters) > 0:
            self.relax_avalanche(int(avalanche_iters))

        return TerramechContactResult(
            force_w=out_force,
            normal_w=out_normal,
            penetration=out_pen,
            sinkage=out_sink,
            normal_force=out_fn,
            shear_stress_pa=out_tau,
            slip_j=j_buf.clone(),
            in_contact=out_active_u8.bool(),
        )

    def _build_avalanche_launches(self) -> tuple[list[tuple[int, list[Any]]], list[tuple[int, list[Any]]]]:
        tan_phi = math.tan(math.radians(float(self.material.phi_deg)))
        cs = self._c_scalar
        c_B = ctypes.c_int(self.batch)
        c_Nx = ctypes.c_int(self.nx)
        c_Ny = ctypes.c_int(self.ny)
        c_bb = ctypes.c_int(self._base_batched)
        c_er = ctypes.c_int(1 if self.erodible_base else 0)
        c_sr = cs(float(self.material.slump_rate))
        c_mrd = cs(self.max_rut_depth)
        p_base = _ptr(self.base_h)
        p_rut = _ptr(self.rut_grid)
        p_rim = _ptr(self.rim_grid)

        # Precompute 8 disjoint pairwise checkerboard passes (4 axial + 4 diagonal)
        pass_specs = (
            (0, self.nx // 2, self.ny, self.dx * tan_phi),
            (1, (self.nx - 1) // 2, self.ny, self.dx * tan_phi),
            (2, self.nx, self.ny // 2, self.dy * tan_phi),
            (3, self.nx, (self.ny - 1) // 2, self.dy * tan_phi),
            (4, self.nx // 2, max(0, self.ny - 1), self.d_diag * tan_phi),
            (5, (self.nx - 1) // 2, max(0, self.ny - 1), self.d_diag * tan_phi),
            (6, self.nx // 2, max(0, self.ny - 1), self.d_diag * tan_phi),
            (7, (self.nx - 1) // 2, max(0, self.ny - 1), self.d_diag * tan_phi),
        )
        fwd_launches: list[tuple[int, list[Any]]] = []
        for pid, npx, npy, ds_tp in pass_specs:
            n_tot = self.batch * npx * npy
            if n_tot <= 0:
                continue
            n_blk = (n_tot + self.BLOCK_THREADS - 1) // self.BLOCK_THREADS
            fwd_launches.append((
                n_blk,
                [
                    c_B, c_Nx, c_Ny,
                    ctypes.c_int(pid),
                    ctypes.c_int(npx),
                    ctypes.c_int(npy),
                    c_bb, c_er,
                    cs(ds_tp), c_sr, c_mrd,
                    p_base, p_rut, p_rim,
                ],
            ))
        return fwd_launches, list(reversed(fwd_launches))

    def _launch_avalanche_seq(self, seq: Sequence[tuple[int, list[Any]]]) -> None:
        for n_blk, args in seq:
            self._mod.launch(
                'terramech_avalanche_kernel',
                (n_blk, 1, 1),
                (self.BLOCK_THREADS, 1, 1),
                args,
            )

    def capture_avalanche_graphs(self) -> None:
        """Capture alternating forward and reverse 8-pass avalanche CUDA Graphs (parity-safe)."""
        fwd_launches, rev_launches = self._build_avalanche_launches()
        with torch.cuda.device(self.device):
            g_fwd = torch.cuda.CUDAGraph()
            g_rev = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_fwd):
                self._launch_avalanche_seq(fwd_launches)
            with torch.cuda.graph(g_rev):
                self._launch_avalanche_seq(rev_launches)
        self._avalanche_graph_fwd = g_fwd
        self._avalanche_graph_rev = g_rev

    def replay_avalanche(self, n_iters: int = 1) -> None:
        """Replay captured dual forward/reverse avalanche CUDA Graphs with persistent parity."""
        iters = int(n_iters)
        if iters <= 0:
            return
        if self._avalanche_graph_fwd is None or self._avalanche_graph_rev is None:
            self.capture_avalanche_graphs()
        assert self._avalanche_graph_fwd is not None and self._avalanche_graph_rev is not None
        with torch.cuda.device(self.device):
            for _ in range(iters):
                g = (
                    self._avalanche_graph_fwd
                    if (self._avalanche_iter_parity & 1) == 0
                    else self._avalanche_graph_rev
                )
                self._avalanche_iter_parity += 1
                g.replay()

    def relax_avalanche(self, n_iters: int = 1) -> None:
        """Relax slopes exceeding angle of repose ``tan(phi_deg)`` while conserving ``sum(rut + rim)``.

        In eager mode alternates forward/reverse 8-pass sweeps using persistent parity.
        Under external single-graph CUDA stream capture, emits a fixed forward order
        without advancing host parity; use ``replay_avalanche()`` for dual-graph
        alternating CUDA Graph replay matching Rust ``gpu_wave_engines.rs``.
        """
        iters = int(n_iters)
        if iters <= 0:
            return
        fwd_launches, rev_launches = self._build_avalanche_launches()
        capturing = bool(torch.cuda.is_current_stream_capturing())
        for _ in range(iters):
            if capturing:
                self._launch_avalanche_seq(fwd_launches)
            else:
                seq = fwd_launches if (self._avalanche_iter_parity & 1) == 0 else rev_launches
                self._avalanche_iter_parity += 1
                self._launch_avalanche_seq(seq)

    def reset(self, env_mask: torch.Tensor | Sequence[bool] | None = None) -> None:
        """Reset deformed rut/rim grids and contact shear state (zero host sync with ``env_mask``)."""
        if env_mask is None:
            self.rut_grid.zero_()
            self.rim_grid.zero_()
            if self.slip_j.numel() > 0:
                self.slip_j.zero_()
            return
        mb = torch.as_tensor(env_mask, device=self.device, dtype=torch.bool).reshape(self.batch)
        m3 = mb.reshape(self.batch, 1, 1)
        self.rut_grid.copy_(torch.where(m3, torch.zeros_like(self.rut_grid), self.rut_grid))
        self.rim_grid.copy_(torch.where(m3, torch.zeros_like(self.rim_grid), self.rim_grid))
        if self.slip_j.numel() > 0:
            m2 = mb.reshape(self.batch, 1)
            self.slip_j.copy_(torch.where(m2, torch.zeros_like(self.slip_j), self.slip_j))

    def effective_height(self) -> torch.Tensor:
        """Return effective deformed heightfield ``base_h + rut_grid + rim_grid`` with shape ``[B, Nx, Ny]``."""
        base = self.base_h if self._base_batched else self.base_h[None]
        return base + self.rut_grid + self.rim_grid

    def to_grid_heightfield(
        self,
        env_idx: int = 0,
        *,
        interpolation: str = 'bilinear',
        mat_id: int = 2,
    ) -> GridHeightFieldSDF:
        """Export environment ``env_idx`` effective terrain as a ``GridHeightFieldSDF``."""
        idx = int(env_idx)
        if idx < 0 or idx >= self.batch:
            raise IndexError(f'env_idx {idx} out of range [0, {self.batch})')
        return GridHeightFieldSDF(
            heights=self.effective_height()[idx],
            x_range=self.x_range,
            y_range=self.y_range,
            z_offset=0.0,
            interpolation=interpolation,
            mat_id=mat_id,
        )

    def check_finite(self) -> bool:
        """Return True iff all terrain state tensors contain exclusively finite values."""
        return bool(
            torch.isfinite(self.base_h).all().item()
            and torch.isfinite(self.rut_grid).all().item()
            and torch.isfinite(self.rim_grid).all().item()
            and torch.isfinite(self.slip_j).all().item()
        )


def _to_f64_1d(arr: Sequence[float] | np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy().astype(np.float64).reshape(-1)
    return np.asarray(arr, dtype=np.float64).reshape(-1)


def _golden_min(fn: Any, lo: float, hi: float, n_iters: int = 50) -> float:
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    a, b = float(lo), float(hi)
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = fn(c), fn(d)
    for _ in range(n_iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = fn(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = fn(d)
    return 0.5 * (a + b)


def _fit_bekker_multi_width(
    b_arr: np.ndarray,
    z_arr: np.ndarray,
    p_arr: np.ndarray,
    base_cfg: TerramechMaterialCfg,
) -> tuple[float, float, float]:
    """Fit ``p = (k_c / b + k_phi) * z^n`` via variable projection minimizing relative squared error."""
    mask = (b_arr > 1e-6) & (z_arr > 1e-9) & (p_arr > 1e-6)
    b, z, p = b_arr[mask], z_arr[mask], p_arr[mask]
    if b.size < 2:
        raise ValueError('At least 2 valid (b, z, p) points required for Bekker-Wong fit')

    unique_b = np.unique(np.round(b, 9))
    if unique_b.size == 1:
        b0 = float(b[0])
        n_fit, ln_k = np.polyfit(np.log(z), np.log(p), 1)
        k_eq = math.exp(float(ln_k))
        denom = max(base_cfg.k_c / b0 + base_cfg.k_phi, 1e-12)
        frac_c = min(max((base_cfg.k_c / b0) / denom, 0.0), 1.0)
        return frac_c * k_eq * b0, (1.0 - frac_c) * k_eq, float(n_fit)

    inv_b = 1.0 / b
    inv_p = 1.0 / p

    def solve_kc_kphi(n_val: float) -> tuple[float, float, float]:
        zn = np.power(z, n_val)
        col0 = (zn * inv_b) * inv_p
        col1 = zn * inv_p
        A = np.column_stack((col0, col1))
        rhs = np.ones_like(p)
        sol, _, _, _ = np.linalg.lstsq(A, rhs, rcond=None)
        kc_v, kphi_v = float(sol[0]), float(sol[1])
        if kc_v < 0.0:
            kc_v = 0.0
            kphi_v = float(np.dot(col1, rhs) / max(float(np.dot(col1, col1)), 1e-30))
        if kphi_v < 0.0:
            kphi_v = 0.0
            kc_v = float(np.dot(col0, rhs) / max(float(np.dot(col0, col0)), 1e-30))
        res = (kc_v * col0 + kphi_v * col1) - rhs
        return kc_v, kphi_v, float(np.dot(res, res))

    grid_n = np.linspace(0.15, 2.50, 95)
    errs = [solve_kc_kphi(float(nv))[2] for nv in grid_n]
    idx_best = int(np.argmin(errs))
    lo = float(grid_n[max(0, idx_best - 1)])
    hi = float(grid_n[min(len(grid_n) - 1, idx_best + 1)])
    n_opt = _golden_min(lambda nv: solve_kc_kphi(nv)[2], lo, hi, n_iters=55)
    kc_opt, kphi_opt, _ = solve_kc_kphi(n_opt)
    return kc_opt, kphi_opt, n_opt


def _fit_janosi_hanamoto(
    j_arr: np.ndarray,
    tau_arr: np.ndarray,
    sigma_arr: np.ndarray,
    base_cfg: TerramechMaterialCfg,
) -> tuple[float, float, float]:
    """Fit ``tau = (c + sigma * tan(phi)) * (1 - exp(-j / K))`` via variable projection."""
    mask = (j_arr > 1e-9) & np.isfinite(tau_arr) & np.isfinite(sigma_arr)
    j, tau, sig = j_arr[mask], tau_arr[mask], sigma_arr[mask]
    if j.size < 2:
        raise ValueError('At least 2 valid (j, tau, sigma) points required for Janosi-Hanamoto fit')

    sig_var = float(np.std(sig)) > 1e-6 * max(float(np.mean(np.abs(sig))), 1.0)

    def solve_c_tanphi(k_val: float) -> tuple[float, float, float]:
        g = 1.0 - np.exp(-j / max(k_val, 1e-9))
        if sig_var:
            A = np.column_stack((g, sig * g))
            sol, _, _, _ = np.linalg.lstsq(A, tau, rcond=None)
            c_v, tphi_v = float(sol[0]), float(sol[1])
            if c_v < 0.0:
                c_v = 0.0
                sg = sig * g
                tphi_v = float(np.dot(sg, tau) / max(float(np.dot(sg, sg)), 1e-30))
            if tphi_v < 0.0:
                tphi_v = 0.0
                c_v = float(np.dot(g, tau) / max(float(np.dot(g, g)), 1e-30))
            pred = (c_v + tphi_v * sig) * g
        else:
            c_v = max(0.0, float(base_cfg.cohesion_pa))
            tau_max = float(np.dot(g, tau) / max(float(np.dot(g, g)), 1e-30))
            sig0 = max(float(np.mean(sig)), 1e-6)
            tphi_v = max(0.0, (tau_max - c_v) / sig0)
            pred = tau_max * g
        err = float(np.sum((tau - pred) ** 2))
        return c_v, tphi_v, err

    grid_k = np.geomspace(1e-4, 0.5, 80)
    errs = [solve_c_tanphi(float(kv))[2] for kv in grid_k]
    idx_best = int(np.argmin(errs))
    lo = float(grid_k[max(0, idx_best - 1)])
    hi = float(grid_k[min(len(grid_k) - 1, idx_best + 1)])
    k_opt = _golden_min(lambda kv: solve_c_tanphi(kv)[2], lo, hi, n_iters=55)
    c_opt, tphi_opt, _ = solve_c_tanphi(k_opt)
    phi_deg = math.degrees(math.atan(max(0.0, tphi_opt)))
    return c_opt, phi_deg, k_opt


def fit_terramech_from_mpm_curves(
    *,
    sinkage_m: Sequence[float] | np.ndarray | torch.Tensor | None = None,
    pressure_pa: Sequence[float] | np.ndarray | torch.Tensor | None = None,
    plate_width_m: float | Sequence[float] | np.ndarray | torch.Tensor = 0.06,
    sinkage_curves: Sequence[tuple[float, Sequence[float] | np.ndarray | torch.Tensor, Sequence[float] | np.ndarray | torch.Tensor]] | None = None,
    shear_disp_m: Sequence[float] | np.ndarray | torch.Tensor | None = None,
    shear_stress_pa: Sequence[float] | np.ndarray | torch.Tensor | None = None,
    normal_stress_pa: float | Sequence[float] | np.ndarray | torch.Tensor | None = None,
    bekker_result: dict[str, Any] | None = None,
    repose_deg: float | None = None,
    drawbar_result: dict[str, Any] | None = None,
    base_cfg: TerramechMaterialCfg | str = 'dry_sand',
) -> TerramechMaterialCfg:
    """Calibrate a ``TerramechMaterialCfg`` from MPM / analytical terramechanics curves.

    Supports:
      * Single- or multi-width Bekker-Wong pressure-sinkage curves (``sinkage_curves`` or
        ``sinkage_m`` / ``pressure_pa`` / ``plate_width_m``, or ``bekker_result`` dict).
      * Janosi-Hanamoto shear stress-displacement curves (``shear_disp_m``, ``shear_stress_pa``,
        ``normal_stress_pa``) jointly recovering ``cohesion_pa``, ``phi_deg``, and ``k_shear_m``.
      * Angle-of-repose measurements (``repose_deg``) and anisotropic drawbar ratios (``drawbar_result``).
    """
    cfg = _resolve_material(base_cfg)

    # 1) Bekker-Wong pressure-sinkage calibration
    b_list: list[np.ndarray] = []
    z_list: list[np.ndarray] = []
    p_list: list[np.ndarray] = []

    if bekker_result is not None:
        bw_w = float(bekker_result.get('plate_width_m', 0.06))
        bz = _to_f64_1d(bekker_result['sinkage_m'])
        bp = _to_f64_1d(bekker_result['pressures_pa'])
        b_list.append(np.full_like(bz, bw_w))
        z_list.append(bz)
        p_list.append(bp)

    if sinkage_curves is not None:
        for b_w, z_s, p_s in sinkage_curves:
            za = _to_f64_1d(z_s)
            pa = _to_f64_1d(p_s)
            b_list.append(np.full_like(za, float(b_w)))
            z_list.append(za)
            p_list.append(pa)

    if sinkage_m is not None and pressure_pa is not None:
        za = _to_f64_1d(sinkage_m)
        pa = _to_f64_1d(pressure_pa)
        if isinstance(plate_width_m, (int, float)):
            ba = np.full_like(za, float(plate_width_m))
        else:
            ba = _to_f64_1d(plate_width_m)
            if ba.size == 1:
                ba = np.full_like(za, float(ba[0]))
        b_list.append(ba)
        z_list.append(za)
        p_list.append(pa)

    if b_list:
        cfg.k_c, cfg.k_phi, cfg.n_exp = _fit_bekker_multi_width(
            np.concatenate(b_list),
            np.concatenate(z_list),
            np.concatenate(p_list),
            cfg,
        )

    # 2) Janosi-Hanamoto shear calibration
    if shear_disp_m is not None and shear_stress_pa is not None and normal_stress_pa is not None:
        ja = _to_f64_1d(shear_disp_m)
        ta = _to_f64_1d(shear_stress_pa)
        if isinstance(normal_stress_pa, (int, float)):
            sa = np.full_like(ja, float(normal_stress_pa))
        else:
            sa = _to_f64_1d(normal_stress_pa)
            if sa.size == 1:
                sa = np.full_like(ja, float(sa[0]))
        cfg.cohesion_pa, cfg.phi_deg, cfg.k_shear_m = _fit_janosi_hanamoto(ja, ta, sa, cfg)
    elif repose_deg is not None:
        cfg.phi_deg = float(repose_deg)

    # 3) Optional drawbar pull anisotropic ratio calibration
    if drawbar_result is not None and 'mean_active_ratio' in drawbar_result:
        ratio = max(float(drawbar_result['mean_active_ratio']), 1.0)
        cfg.mu_rev = 1.0
        cfg.mu_fwd = max(1e-3, 1.0 / ratio)

    return cfg
