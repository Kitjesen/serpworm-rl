"""Unified Composable Signed Distance Field (SDF) Environment Abstraction.

Single source of truth for ground terrain, 3D curved/variable-radius spline tubes,
analytical obstacles, and voxelized CAD/CT SDFs. Every query returns:
    SDFQuery(phi, normal, arc_s, tangent, mat_id)
where:
  - ``phi < 0`` indicates penetration into solid environment boundary
  - ``normal`` is the outward unit normal pointing into free space
  - ``arc_s`` and ``tangent`` provide curvilinear progression along tubes/corridors
  - ``mat_id`` indexes per-material terrain/wall physics properties (Hunt-Crossley / Bekker)
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import NamedTuple, Sequence

import torch
from torch.nn import functional as F

from flexgraph.math3d import norm, unit

MAT_HARD_FLOOR = 0
MAT_ACRYLIC_WALL = 1
MAT_SOFT_SOIL = 2
MAT_CARPET = 3
MAT_GRAVEL = 4


class SDFQuery(NamedTuple):
    phi: torch.Tensor       # (B, M) signed distance (>0 free, <0 penetrating)
    normal: torch.Tensor    # (B, M, 3) outward unit normal into free space
    arc_s: torch.Tensor     # (B, M) curvilinear progress along primary guide/tube (m)
    tangent: torch.Tensor   # (B, M, 3) local unit travel tangent
    mat_id: torch.Tensor    # (B, M) int64 material profile index


@dataclass
class MaterialProfile:
    name: str
    hc_k: float = 1.6e5
    hc_alpha: float = 3.5
    soil_exp: float = 1.5
    unload_ratio: float = 1.0      # >1.0 enables Bekker elasto-plastic rutting
    rut_relax_m: float = 0.025
    rut_lat_k: float = 400.0
    mu_scale: float = 1.0
    rolling_override: float | None = None
    linear_kn: float = 5000.0
    linear_cn: float = 8.0


def default_material_library() -> list[MaterialProfile]:
    """Return the standard 5-terrain material library aligned with ``fg-sdf`` & SerpWorm v9."""
    return [
        MaterialProfile(
            'hard_floor',
            hc_k=1.6e5, hc_alpha=3.5, soil_exp=1.5, unload_ratio=1.0,
            rut_lat_k=0.0, mu_scale=1.0, linear_kn=5000.0, linear_cn=8.0,
        ),
        MaterialProfile(
            'acrylic_wall',
            hc_k=8.0e4, hc_alpha=2.5, soil_exp=1.2, unload_ratio=1.0,
            rut_lat_k=0.0, mu_scale=0.225, linear_kn=3200.0, linear_cn=18.0,
        ),
        MaterialProfile(
            'soft_soil',
            hc_k=1.2e4, hc_alpha=3.5, soil_exp=1.4, unload_ratio=3.5,
            rut_relax_m=0.025, rut_lat_k=650.0, mu_scale=0.70, rolling_override=0.19,
        ),
        MaterialProfile(
            'carpet',
            hc_k=1.8e4, hc_alpha=5.0, soil_exp=1.4, unload_ratio=1.0,
            rut_lat_k=0.0, mu_scale=1.125, rolling_override=0.14, linear_kn=2200.0, linear_cn=12.0,
        ),
        MaterialProfile(
            'gravel',
            hc_k=2.8e4, hc_alpha=5.5, soil_exp=1.45, unload_ratio=2.4,
            rut_relax_m=0.028, rut_lat_k=480.0, mu_scale=0.95, rolling_override=0.18,
            linear_kn=2600.0, linear_cn=15.0,
        ),
    ]


def _default_tangent_and_mat(pos: torch.Tensor, mat_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    tangent = torch.zeros_like(pos)
    tangent[..., 0] = -1.0
    mat = torch.full(pos.shape[:-1], mat_id, device=pos.device, dtype=torch.long)
    return tangent, mat


def _union_queries(queries: Sequence[SDFQuery]) -> SDFQuery:
    best = queries[0]
    if len(queries) == 1:
        return best
    phi, normal, arc_s, tangent, mat_id = best
    for q in queries[1:]:
        take = q.phi < phi
        phi = torch.where(take, q.phi, phi)
        normal = torch.where(take[..., None], q.normal, normal)
        arc_s = torch.where(take, q.arc_s, arc_s)
        tangent = torch.where(take[..., None], q.tangent, tangent)
        mat_id = torch.where(take, q.mat_id, mat_id)
    return SDFQuery(phi=phi, normal=normal, arc_s=arc_s, tangent=tangent, mat_id=mat_id)


class SDFPrimitive:
    """Base interface for batched FP64 SDF environment primitives."""

    def query(self, pos: torch.Tensor) -> SDFQuery:
        raise NotImplementedError


class HeightFieldSDF(SDFPrimitive):
    """Exact sloped + sinusoidal undulating ground plane matching GPUCore.ground_height_and_normal."""

    def __init__(
        self,
        slope_x: float = 0.0,
        slope_y: float = 0.0,
        wave_amp_m: float = 0.0,
        wave_kx: float = 0.0,
        wave_ky: float = 0.0,
        z_offset_m: float = 0.0,
        mat_id: int = 0,
    ):
        self.slope_x = float(slope_x)
        self.slope_y = float(slope_y)
        self.wave_amp_m = float(wave_amp_m)
        self.wave_kx = float(wave_kx)
        self.wave_ky = float(wave_ky)
        self.z_offset_m = float(z_offset_m)
        self.mat_id = int(mat_id)

    def query(self, pos: torch.Tensor) -> SDFQuery:
        wx, wy, wz = pos[..., 0], pos[..., 1], pos[..., 2]
        sx, sy, amp, kx, ky = self.slope_x, self.slope_y, self.wave_amp_m, self.wave_kx, self.wave_ky
        if amp != 0.0:
            s_x, c_x = torch.sin(kx * wx), torch.cos(kx * wx)
            s_y, c_y = torch.sin(ky * wy), torch.cos(ky * wy)
            z_g = self.z_offset_m + sx * wx + sy * wy + amp * s_x * c_y
            dz_dx = sx + amp * kx * c_x * c_y
            dz_dy = sy - amp * ky * s_x * s_y
        else:
            z_g = self.z_offset_m + sx * wx + sy * wy
            dz_dx = torch.full_like(wx, sx)
            dz_dy = torch.full_like(wy, sy)
        up = unit(torch.stack((-dz_dx, -dz_dy, torch.ones_like(z_g)), dim=-1))
        phi = (wz - z_g) * up[..., 2]
        tangent = torch.zeros_like(pos)
        tangent[..., 0] = -1.0
        arc_s = -wx
        mat = torch.full(pos.shape[:-1], self.mat_id, device=pos.device, dtype=torch.long)
        return SDFQuery(phi=phi, normal=up, arc_s=arc_s, tangent=tangent, mat_id=mat)


class SplineTubeSDF(SDFPrimitive):
    """Generalized 3D variable-radius curved tube SDF from polyline/cubic-spline centerline.

    Subsumes straight cylinders, 90-deg arcs, S-curves, 180-deg U-turns, tapers, 3D helices,
    and vascular/industrial ducts via a single batched projection onto densely sampled spline segments.
    Inside the tube is free space (phi > 0); wall boundary is phi = 0; penetrating wall is phi < 0.
    """

    def __init__(
        self,
        control_points: list[tuple[float, float, float]] | torch.Tensor,
        radii_m: list[float] | float,
        samples_per_span: int = 16,
        funnel_len_m: float = 0.08,
        funnel_flare_m: float = 0.055,
        mat_id: int = 1,
        active_window_only: bool = True,
    ):
        pts = torch.as_tensor(control_points, dtype=torch.float64)
        if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] < 2:
            raise ValueError('control_points must have shape (K >= 2, 3)')
        if isinstance(radii_m, (int, float)):
            r_ctrl = torch.full((pts.shape[0],), float(radii_m), dtype=torch.float64)
        else:
            r_ctrl = torch.as_tensor(radii_m, dtype=torch.float64)
            if r_ctrl.shape != (pts.shape[0],):
                raise ValueError('radii_m length must match control_points')

        # Centripetal Catmull-Rom interpolation for C1-smooth 3D centerline
        sampled_p = []
        sampled_r = []
        n_ctrl = pts.shape[0]
        for i in range(n_ctrl - 1):
            p0 = pts[max(i - 1, 0)]
            p1 = pts[i]
            p2 = pts[i + 1]
            p3 = pts[min(i + 2, n_ctrl - 1)]
            r1, r2 = r_ctrl[i], r_ctrl[i + 1]
            n_sub = max(2, int(samples_per_span))
            ts = torch.linspace(0.0, 1.0, n_sub + 1, dtype=torch.float64)[:-1]
            for t in ts:
                t2 = t * t
                t3 = t2 * t
                pos_t = 0.5 * (
                    (2.0 * p1)
                    + (-p0 + p2) * t
                    + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                    + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
                )
                sampled_p.append(pos_t)
                sampled_r.append((1.0 - t) * r1 + t * r2)
        sampled_p.append(pts[-1])
        sampled_r.append(r_ctrl[-1])

        self._pts = torch.stack(sampled_p, dim=0)       # (N_s, 3)
        self._r = torch.stack(sampled_r, dim=0)         # (N_s,)
        diffs = self._pts[1:] - self._pts[:-1]          # (N_s-1, 3)
        seg_lens = torch.linalg.vector_norm(diffs, dim=-1).clamp_min(1e-12)
        self._seg_a = self._pts[:-1]
        self._seg_ab = diffs
        self._seg_len2 = (diffs * diffs).sum(-1).clamp_min(1e-24)
        self._seg_tan = diffs / seg_lens[:, None]
        arc = torch.zeros(self._pts.shape[0], dtype=torch.float64)
        arc[1:] = torch.cumsum(seg_lens, dim=0)
        self._arc = arc
        self._total_len = float(arc[-1].item())
        self.funnel_len_m = float(funnel_len_m)
        self.funnel_flare_m = float(funnel_flare_m)
        self.mat_id = int(mat_id)
        self.active_window_only = bool(active_window_only)
        self._dev_cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, ...]] = {}

    def _get_device_tensors(
        self, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (device, dtype)
        cached = self._dev_cache.get(key)
        if cached is None:
            cached = (
                self._seg_a.to(device=device, dtype=dtype),
                self._seg_ab.to(device=device, dtype=dtype),
                self._seg_len2.to(device=device, dtype=dtype),
                self._seg_tan.to(device=device, dtype=dtype),
                self._arc.to(device=device, dtype=dtype),
                self._r.to(device=device, dtype=dtype),
            )
            self._dev_cache[key] = cached
        return cached

    def query(self, pos: torch.Tensor) -> SDFQuery:
        device, dtype = pos.device, pos.dtype
        seg_a, seg_ab, seg_len2, seg_tan, arc, r_nodes = self._get_device_tensors(device, dtype)

        # pos: (B, M, 3) -> closest point over all K segments
        ap = pos[..., None, :] - seg_a[None, None, :, :]                    # (B, M, K, 3)
        u_raw = (ap * seg_ab[None, None, :, :]).sum(-1) / seg_len2[None, None, :]
        u = u_raw.clamp(0.0, 1.0)
        closest = seg_a[None, None, :, :] + u[..., None] * seg_ab[None, None, :, :]
        diff = pos[..., None, :] - closest                                  # (B, M, K, 3)
        dist2 = (diff * diff).sum(-1)
        idx = dist2.argmin(dim=-1)                                          # (B, M)

        # Gather winning segment quantities
        idx3 = idx[..., None, None].expand(*pos.shape[:-1], 1, 3)
        diff_best = diff.gather(-2, idx3).squeeze(-2)                       # (B, M, 3)
        u_best = u.gather(-1, idx[..., None]).squeeze(-1)                   # (B, M)
        tan_best = seg_tan[idx]                                             # (B, M, 3)
        arc_s = arc[idx] + u_best * (arc[idx + 1] - arc[idx])               # (B, M)
        r_local = (1.0 - u_best) * r_nodes[idx] + u_best * r_nodes[idx + 1]

        # Smooth entry/exit funnel flare
        if self.funnel_len_m > 1e-6 and self.funnel_flare_m > 0.0:
            s_in = (1.0 - (arc_s / self.funnel_len_m).clamp(0.0, 1.0))
            s_out = (1.0 - ((self._total_len - arc_s) / self.funnel_len_m).clamp(0.0, 1.0))
            flare = self.funnel_flare_m * (s_in * s_in + s_out * s_out)
            r_local = r_local + flare

        # Radial vector perpendicular to local centerline tangent
        radial_vec = diff_best - (diff_best * tan_best).sum(-1, keepdim=True) * tan_best
        r_dist = norm(radial_vec)[..., 0]
        # Outward normal points INTO free interior space (i.e. back toward centerline: -radial_vec)
        inward_n = -radial_vec / r_dist[..., None].clamp_min(1e-12)
        # Fallback arbitrary orthogonal normal right on exact centerline
        on_axis = r_dist < 1e-11
        if on_axis.any():
            fallback = torch.zeros_like(inward_n)
            fallback[..., 2] = 1.0
            inward_n = torch.where(on_axis[..., None], fallback, inward_n)

        phi = r_local - r_dist
        if self.active_window_only:
            # Outside tube ends (projected beyond start/end), free space phi = +1e3
            u_raw_best = u_raw.gather(-1, idx[..., None]).squeeze(-1)
            before_start = (idx == 0) & (u_raw_best < 0.0)
            after_end = (idx == (seg_a.shape[0] - 1)) & (u_raw_best > 1.0)
            outside = before_start | after_end
            phi = torch.where(outside, torch.full_like(phi, 1e3), phi)

        mat = torch.full(pos.shape[:-1], self.mat_id, device=device, dtype=torch.long)
        return SDFQuery(phi=phi, normal=inward_n, arc_s=arc_s, tangent=tan_best, mat_id=mat)


class BoxObstacleSDF(SDFPrimitive):
    """Axis-aligned solid box obstacle (outside is free phi > 0; inside solid is phi < 0)."""

    def __init__(self, center: tuple[float, float, float], half_extents: tuple[float, float, float], mat_id: int = 1):
        self.center = torch.tensor(center, dtype=torch.float64)
        self.half_extents = torch.tensor(half_extents, dtype=torch.float64)
        self.mat_id = int(mat_id)
        self._dev_cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    def query(self, pos: torch.Tensor) -> SDFQuery:
        key = (pos.device, pos.dtype)
        cached = self._dev_cache.get(key)
        if cached is None:
            cached = (
                self.center.to(device=pos.device, dtype=pos.dtype),
                self.half_extents.to(device=pos.device, dtype=pos.dtype),
            )
            self._dev_cache[key] = cached
        c, b = cached
        rel = pos - c
        q = rel.abs() - b
        outside_vec = q.clamp_min(0.0)
        out_dist = norm(outside_vec)[..., 0]
        in_dist = q.max(dim=-1).values.clamp_max(0.0)
        phi = out_dist + in_dist

        # Outward unit normal
        sgn = torch.where(rel >= 0.0, 1.0, -1.0)
        out_n = sgn * (outside_vec / out_dist[..., None].clamp_min(1e-12))
        max_axis = q.argmax(dim=-1)
        in_n = F.one_hot(max_axis, num_classes=3).to(dtype=pos.dtype) * sgn
        normal = torch.where((out_dist > 1e-12)[..., None], out_n, in_n)
        tangent = torch.zeros_like(pos)
        tangent[..., 0] = -1.0
        arc_s = -pos[..., 0]
        mat = torch.full(pos.shape[:-1], self.mat_id, device=pos.device, dtype=torch.long)
        return SDFQuery(phi=phi, normal=normal, arc_s=arc_s, tangent=tangent, mat_id=mat)


class VoxelGridSDF(SDFPrimitive):
    """3D trilinear-interpolated voxel SDF for arbitrary baked CAD / CT vascular meshes."""

    def __init__(
        self,
        grid_phi: torch.Tensor,  # (Nx, Ny, Nz) FP64 signed distances
        bounds_min: tuple[float, float, float],
        bounds_max: tuple[float, float, float],
        mat_id: int = 1,
    ):
        if grid_phi.ndim != 3:
            raise ValueError('grid_phi must be 3D tensor (Nx, Ny, Nz)')
        self._grid = grid_phi.to(dtype=torch.float64).contiguous()
        self._bmin = torch.tensor(bounds_min, dtype=torch.float64)
        self._bmax = torch.tensor(bounds_max, dtype=torch.float64)
        self.mat_id = int(mat_id)
        self._dev_cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, ...]] = {}

    def _get_device_tensors(
        self, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (device, dtype)
        cached = self._dev_cache.get(key)
        if cached is None:
            eps = 1e-4
            cached = (
                self._grid.to(device=device, dtype=dtype).permute(2, 1, 0)[None, None].contiguous(),
                self._bmin.to(device=device, dtype=dtype),
                self._bmax.to(device=device, dtype=dtype),
                torch.tensor([eps, 0.0, 0.0], device=device, dtype=dtype),
                torch.tensor([0.0, eps, 0.0], device=device, dtype=dtype),
                torch.tensor([0.0, 0.0, eps], device=device, dtype=dtype),
            )
            self._dev_cache[key] = cached
        return cached

    def _sample(self, pos: torch.Tensor) -> torch.Tensor:
        # grid_sample expects (N, C, D, H, W) and coords in [-1, 1] ordered (x, y, z) -> (W, H, D)
        grid, bmin, bmax, _, _, _ = self._get_device_tensors(pos.device, pos.dtype)
        norm_xyz = (2.0 * (pos - bmin) / (bmax - bmin).clamp_min(1e-12) - 1.0).clamp(-1.0, 1.0)
        B, M, _ = norm_xyz.shape
        g_in = norm_xyz.reshape(1, 1, B, M, 3)
        out = F.grid_sample(grid, g_in, mode='bilinear', padding_mode='border', align_corners=True)
        return out.reshape(B, M)

    def query(self, pos: torch.Tensor) -> SDFQuery:
        phi = self._sample(pos)
        eps = 1e-4
        _, _, _, ex, ey, ez = self._get_device_tensors(pos.device, pos.dtype)
        gx = (self._sample(pos + ex) - self._sample(pos - ex)) / (2.0 * eps)
        gy = (self._sample(pos + ey) - self._sample(pos - ey)) / (2.0 * eps)
        gz = (self._sample(pos + ez) - self._sample(pos - ez)) / (2.0 * eps)
        normal = unit(torch.stack((gx, gy, gz), dim=-1))
        tangent = torch.zeros_like(pos)
        tangent[..., 0] = -1.0
        arc_s = -pos[..., 0]
        mat = torch.full(pos.shape[:-1], self.mat_id, device=pos.device, dtype=torch.long)
        return SDFQuery(phi=phi, normal=normal, arc_s=arc_s, tangent=tangent, mat_id=mat)


class GridHeightFieldSDF(SDFPrimitive):
    """2D discrete heightfield ``z = z_offset + H(x, y)`` with analytical surface normals.

    Supports ``'bilinear'`` and $C^1$-smooth Catmull-Rom ``'bicubic'`` interpolation,
    optional per-cell material IDs, and IsaacLab / MuJoCo procedural terrain constructors.
    """

    def __init__(
        self,
        heights: torch.Tensor,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        z_offset: float = 0.0,
        interpolation: str = 'bilinear',
        mat_id: int = 1,
        mat_ids: torch.Tensor | None = None,
    ):
        h = torch.as_tensor(heights, dtype=torch.float64)
        if h.ndim != 2 or h.shape[0] < 2 or h.shape[1] < 2:
            raise ValueError(f'heights must have shape (Nx >= 2, Ny >= 2), got {tuple(h.shape)}')
        interp = str(interpolation).lower()
        if interp not in ('bilinear', 'bicubic'):
            raise ValueError(f"interpolation must be 'bilinear' or 'bicubic', got {interpolation!r}")
        x0, x1 = float(x_range[0]), float(x_range[1])
        y0, y1 = float(y_range[0]), float(y_range[1])
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f'Invalid heightfield bounds x={x_range}, y={y_range}')
        self.heights = h.detach().cpu().to(dtype=torch.float64).contiguous()
        self.x_range = (x0, x1)
        self.y_range = (y0, y1)
        self.z_offset = float(z_offset)
        self.interpolation = interp
        self.mat_id = int(mat_id)
        if mat_ids is not None:
            m = torch.as_tensor(mat_ids, dtype=torch.long).detach().cpu()
            if m.shape != self.heights.shape:
                raise ValueError(f'mat_ids shape {tuple(m.shape)} != heights {tuple(self.heights.shape)}')
            self.mat_ids: torch.Tensor | None = m.contiguous()
        else:
            self.mat_ids = None
        self._dev_cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor | None]] = {}

    @classmethod
    def from_stairs(
        cls,
        nx: int,
        ny: int,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        *,
        step_width: float = 0.30,
        step_height: float = 0.06,
        flat_start_x: float = 0.5,
        ascending: bool = True,
        mat_id: int = 0,
    ) -> 'GridHeightFieldSDF':
        xs = torch.linspace(float(x_range[0]), float(x_range[1]), int(nx), dtype=torch.float64)
        k = ((xs - float(flat_start_x)) / max(float(step_width), 1e-6)).floor().clamp_min(0.0)
        z = (k if ascending else -k) * float(step_height)
        return cls(z[:, None].expand(int(nx), int(ny)), x_range, y_range, interpolation='bilinear', mat_id=mat_id)

    @classmethod
    def from_rough_perlin(
        cls,
        nx: int,
        ny: int,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        *,
        amplitude: float = 0.05,
        octaves: int = 4,
        freq: float = 1.0,
        seed: int = 0,
        interpolation: str = 'bicubic',
        mat_id: int = 2,
    ) -> 'GridHeightFieldSDF':
        xs = torch.linspace(float(x_range[0]), float(x_range[1]), int(nx), dtype=torch.float64)
        ys = torch.linspace(float(y_range[0]), float(y_range[1]), int(ny), dtype=torch.float64)
        gx, gy = torch.meshgrid(xs, ys, indexing='ij')
        gen = torch.Generator(device='cpu').manual_seed(int(seed))
        z = torch.zeros((int(nx), int(ny)), dtype=torch.float64)
        amp_sum = 0.0
        cur_f = 2.0 * math.pi * float(freq)
        cur_a = 1.0
        for _ in range(max(1, int(octaves))):
            n_modes = 4
            for _m in range(n_modes):
                ang = float(torch.rand((), generator=gen).item()) * 2.0 * math.pi
                ph = float(torch.rand((), generator=gen).item()) * 2.0 * math.pi
                kx = cur_f * math.cos(ang)
                ky = cur_f * math.sin(ang)
                z = z + cur_a * torch.sin(kx * gx + ky * gy + ph)
                amp_sum += cur_a
            cur_f *= 2.0
            cur_a *= 0.5
        if amp_sum > 0.0:
            z = z * (float(amplitude) / (0.65 * amp_sum))
        return cls(z, x_range, y_range, interpolation=interpolation, mat_id=mat_id)

    @classmethod
    def from_stepping_stones(
        cls,
        nx: int,
        ny: int,
        x_range: tuple[float, float],
        y_range: tuple[float, float],
        *,
        stone_size: float = 0.25,
        gap_width: float = 0.12,
        pit_depth: float = 0.25,
        height_jitter: float = 0.03,
        seed: int = 0,
        mat_id: int = 0,
    ) -> 'GridHeightFieldSDF':
        xs = torch.linspace(float(x_range[0]), float(x_range[1]), int(nx), dtype=torch.float64)
        ys = torch.linspace(float(y_range[0]), float(y_range[1]), int(ny), dtype=torch.float64)
        gx, gy = torch.meshgrid(xs, ys, indexing='ij')
        pitch = max(float(stone_size) + float(gap_width), 1e-6)
        ix = torch.floor(gx / pitch).to(torch.long)
        iy = torch.floor(gy / pitch).to(torch.long)
        lx = gx - ix.to(torch.float64) * pitch
        ly = gy - iy.to(torch.float64) * pitch
        in_stone = (lx <= float(stone_size)) & (ly <= float(stone_size))
        h = ((ix * 73856093 ^ iy * 19349663 ^ int(seed) * 83492791) & 0xFFFF).to(torch.float64) / 65535.0
        stone_z = (2.0 * h - 1.0) * float(height_jitter)
        z = torch.where(in_stone, stone_z, torch.full_like(stone_z, -abs(float(pit_depth))))
        return cls(z, x_range, y_range, interpolation='bilinear', mat_id=mat_id)

    @classmethod
    def from_mjcf_hfield(
        cls,
        heights_norm: torch.Tensor,
        size_4: Sequence[float],
        pos: Sequence[float] = (0.0, 0.0, 0.0),
        interpolation: str = 'bilinear',
        mat_id: int = 0,
    ) -> 'GridHeightFieldSDF':
        """Construct from MuJoCo ``<hfield>`` (normalized elevations [0, 1], ``size=(rx, ry, z_top, z_base)``)."""
        h = torch.as_tensor(heights_norm, dtype=torch.float64)
        rx, ry, z_top = float(size_4[0]), float(size_4[1]), float(size_4[2])
        px, py, pz = float(pos[0]), float(pos[1]), float(pos[2])
        return cls(
            heights=h * z_top,
            x_range=(px - rx, px + rx),
            y_range=(py - ry, py + ry),
            z_offset=pz,
            interpolation=interpolation,
            mat_id=mat_id,
        )

    def _get_device(self, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor | None]:
        key = (device, dtype)
        cached = self._dev_cache.get(key)
        if cached is None:
            h_d = self.heights.to(device=device, dtype=dtype)
            m_d = self.mat_ids.to(device=device) if self.mat_ids is not None else None
            cached = (h_d, m_d)
            self._dev_cache[key] = cached
        return cached

    def query(self, pos: torch.Tensor) -> SDFQuery:
        H, M_ids = self._get_device(pos.device, pos.dtype)
        nx, ny = int(H.shape[0]), int(H.shape[1])
        x0, x1 = self.x_range
        y0, y1 = self.y_range
        px, py, pz = pos[..., 0], pos[..., 1], pos[..., 2]
        span_x = max(x1 - x0, 1e-12)
        span_y = max(y1 - y0, 1e-12)
        dx = span_x / float(nx - 1)
        dy = span_y / float(ny - 1)
        in_x = (px >= x0) & (px <= x1)
        in_y = (py >= y0) & (py <= y1)
        fx = ((px - x0) / span_x).clamp(0.0, 1.0) * float(nx - 1)
        fy = ((py - y0) / span_y).clamp(0.0, 1.0) * float(ny - 1)
        ix = fx.floor().to(torch.long).clamp(0, nx - 2)
        iy = fy.floor().to(torch.long).clamp(0, ny - 2)
        tx = fx - ix.to(pos.dtype)
        ty = fy - iy.to(pos.dtype)

        if self.interpolation == 'bilinear':
            h00 = H[ix, iy]
            h10 = H[ix + 1, iy]
            h01 = H[ix, iy + 1]
            h11 = H[ix + 1, iy + 1]
            zh = (
                (1.0 - tx) * (1.0 - ty) * h00
                + tx * (1.0 - ty) * h10
                + (1.0 - tx) * ty * h01
                + tx * ty * h11
            )
            hx = ((1.0 - ty) * (h10 - h00) + ty * (h11 - h01)) / dx
            hy = ((1.0 - tx) * (h01 - h00) + tx * (h11 - h10)) / dy
        else:
            tx2, tx3 = tx * tx, tx * tx * tx
            ty2, ty3 = ty * ty, ty * ty * ty
            wx = (
                -0.5 * tx + tx2 - 0.5 * tx3,
                1.0 - 2.5 * tx2 + 1.5 * tx3,
                0.5 * tx + 2.0 * tx2 - 1.5 * tx3,
                -0.5 * tx2 + 0.5 * tx3,
            )
            dwx = (
                -0.5 + 2.0 * tx - 1.5 * tx2,
                -5.0 * tx + 4.5 * tx2,
                0.5 + 4.0 * tx - 4.5 * tx2,
                -1.0 * tx + 1.5 * tx2,
            )
            wy = (
                -0.5 * ty + ty2 - 0.5 * ty3,
                1.0 - 2.5 * ty2 + 1.5 * ty3,
                0.5 * ty + 2.0 * ty2 - 1.5 * ty3,
                -0.5 * ty2 + 0.5 * ty3,
            )
            dwy = (
                -0.5 + 2.0 * ty - 1.5 * ty2,
                -5.0 * ty + 4.5 * ty2,
                0.5 + 4.0 * ty - 4.5 * ty2,
                -1.0 * ty + 1.5 * ty2,
            )
            zh = torch.zeros_like(px)
            hx_raw = torch.zeros_like(px)
            hy_raw = torch.zeros_like(px)
            for a in range(4):
                iax = (ix + (a - 1)).clamp(0, nx - 1)
                for b in range(4):
                    iby = (iy + (b - 1)).clamp(0, ny - 1)
                    hab = H[iax, iby]
                    zh = zh + (wx[a] * wy[b]) * hab
                    hx_raw = hx_raw + (dwx[a] * wy[b]) * hab
                    hy_raw = hy_raw + (wx[a] * dwy[b]) * hab
            hx = hx_raw / dx
            hy = hy_raw / dy

        hx = torch.where(in_x, hx, torch.zeros_like(hx))
        hy = torch.where(in_y, hy, torch.zeros_like(hy))
        inv_n = torch.rsqrt(1.0 + hx * hx + hy * hy)
        phi = (pz - (self.z_offset + zh)) * inv_n
        normal = torch.stack((-hx * inv_n, -hy * inv_n, inv_n), dim=-1)
        inv_tx = torch.rsqrt(1.0 + hx * hx)
        tangent = torch.stack((inv_tx, torch.zeros_like(hx), hx * inv_tx), dim=-1)
        arc_s = px
        if M_ids is not None:
            jmx = (fx + 0.5).floor().to(torch.long).clamp(0, nx - 1)
            jmy = (fy + 0.5).floor().to(torch.long).clamp(0, ny - 1)
            mat = M_ids[jmx, jmy]
        else:
            mat = torch.full(pos.shape[:-1], self.mat_id, device=pos.device, dtype=torch.long)
        return SDFQuery(phi=phi, normal=normal, arc_s=arc_s, tangent=tangent, mat_id=mat)


class SphereSDF(SDFPrimitive):
    """Exact sphere SDF (outside is free phi > 0 by default, or interior cavity when ``interior=True``)."""

    def __init__(
        self,
        center: tuple[float, float, float] = (0.0, 0.0, 0.0),
        radius_m: float = 0.05,
        mat_id: int = 1,
        interior: bool = False,
    ):
        self.center = torch.tensor(center, dtype=torch.float64)
        self.radius_m = float(radius_m)
        self.mat_id = int(mat_id)
        self.interior = bool(interior)
        self._dev_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def query(self, pos: torch.Tensor) -> SDFQuery:
        key = (pos.device, pos.dtype)
        c = self._dev_cache.get(key)
        if c is None:
            c = self.center.to(device=pos.device, dtype=pos.dtype)
            self._dev_cache[key] = c
        rel = pos - c
        r = norm(rel)[..., 0]
        fallback = torch.zeros_like(pos)
        fallback[..., 2] = 1.0
        dir_out = torch.where((r > 1e-12)[..., None], rel / r.clamp_min(1e-12)[..., None], fallback)
        if self.interior:
            phi = self.radius_m - r
            normal = -dir_out
        else:
            phi = r - self.radius_m
            normal = dir_out
        tangent, mat = _default_tangent_and_mat(pos, self.mat_id)
        return SDFQuery(phi=phi, normal=normal, arc_s=-pos[..., 0], tangent=tangent, mat_id=mat)


class CapsuleSDF(SDFPrimitive):
    """Finite line-segment capsule SDF with curvilinear arc progress along ``point_a -> point_b``."""

    def __init__(
        self,
        point_a: tuple[float, float, float],
        point_b: tuple[float, float, float],
        radius_m: float = 0.02,
        mat_id: int = 1,
    ):
        a = torch.tensor(point_a, dtype=torch.float64)
        b = torch.tensor(point_b, dtype=torch.float64)
        ab = b - a
        seg_len = float(torch.linalg.vector_norm(ab).item())
        self.a = a
        self.ab = ab
        self.ab_len2 = max(seg_len * seg_len, 1e-24)
        self.seg_len = seg_len
        self.tan_dir = ab / max(seg_len, 1e-12)
        self.radius_m = float(radius_m)
        self.mat_id = int(mat_id)
        self._dev_cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def query(self, pos: torch.Tensor) -> SDFQuery:
        key = (pos.device, pos.dtype)
        cached = self._dev_cache.get(key)
        if cached is None:
            cached = (
                self.a.to(device=pos.device, dtype=pos.dtype),
                self.ab.to(device=pos.device, dtype=pos.dtype),
                self.tan_dir.to(device=pos.device, dtype=pos.dtype),
            )
            self._dev_cache[key] = cached
        a, ab, tan = cached
        ap = pos - a
        u = ((ap * ab).sum(-1) / self.ab_len2).clamp(0.0, 1.0)
        rel = pos - (a + u[..., None] * ab)
        d = norm(rel)[..., 0]
        fallback = torch.zeros_like(pos)
        fallback[..., 2] = 1.0
        normal = torch.where((d > 1e-12)[..., None], rel / d.clamp_min(1e-12)[..., None], fallback)
        phi = d - self.radius_m
        arc_s = u * self.seg_len
        tangent = tan.expand_as(pos)
        mat = torch.full(pos.shape[:-1], self.mat_id, device=pos.device, dtype=torch.long)
        return SDFQuery(phi=phi, normal=normal, arc_s=arc_s, tangent=tangent, mat_id=mat)


class CylinderSDF(SDFPrimitive):
    """Exact oriented finite capped cylinder SDF."""

    def __init__(
        self,
        center: tuple[float, float, float] = (0.0, 0.0, 0.0),
        axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
        radius_m: float = 0.05,
        half_height_m: float = 0.10,
        mat_id: int = 1,
    ):
        self.center = torch.tensor(center, dtype=torch.float64)
        ax = torch.tensor(axis, dtype=torch.float64)
        ax_n = float(torch.linalg.vector_norm(ax).item())
        self.axis = ax / ax_n if ax_n > 1e-12 else torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
        self.radius_m = float(radius_m)
        self.half_height_m = float(half_height_m)
        self.mat_id = int(mat_id)
        self._fb_ref = torch.tensor(
            [0.0, 1.0, 0.0] if abs(float(self.axis[0].item())) > 0.9 else [1.0, 0.0, 0.0],
            dtype=torch.float64,
        )
        self._dev_cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def query(self, pos: torch.Tensor) -> SDFQuery:
        key = (pos.device, pos.dtype)
        cached = self._dev_cache.get(key)
        if cached is None:
            ax_d = self.axis.to(device=pos.device, dtype=pos.dtype)
            fb_d = self._fb_ref.to(device=pos.device, dtype=pos.dtype)
            rad_fb = unit(fb_d - (fb_d * ax_d).sum(-1, keepdim=True) * ax_d)
            cached = (
                self.center.to(device=pos.device, dtype=pos.dtype),
                ax_d,
                rad_fb,
            )
            self._dev_cache[key] = cached
        c, ax, rad_fb = cached
        rel = pos - c
        z_loc = (rel * ax).sum(-1)
        radial = rel - z_loc[..., None] * ax
        r_dist = norm(radial)[..., 0]

        rad_fallback = rad_fb.expand_as(pos)
        rad_dir = torch.where(
            (r_dist > 1e-12)[..., None],
            radial / r_dist.clamp_min(1e-12)[..., None],
            rad_fallback,
        )

        dx = r_dist - self.radius_m
        dy = z_loc.abs() - self.half_height_m
        out_r = dx.clamp_min(0.0)
        out_z = dy.clamp_min(0.0)
        out_dist = torch.hypot(out_r, out_z)
        in_dist = torch.maximum(dx, dy).clamp_max(0.0)
        phi = out_dist + in_dist

        z_sgn = torch.where(z_loc >= 0.0, 1.0, -1.0)
        outside_n = unit(out_r[..., None] * rad_dir + (out_z * z_sgn)[..., None] * ax)
        cap_wins = dy > dx
        inside_n = torch.where(cap_wins[..., None], z_sgn[..., None] * ax, rad_dir)
        normal = torch.where((out_dist > 1e-12)[..., None], outside_n, inside_n)
        mat = torch.full(pos.shape[:-1], self.mat_id, device=pos.device, dtype=torch.long)
        return SDFQuery(phi=phi, normal=normal, arc_s=z_loc + self.half_height_m, tangent=ax.expand_as(pos), mat_id=mat)


class UnionSDF(SDFPrimitive):
    """Exact boolean union of multiple SDF primitives."""

    def __init__(self, primitives: Sequence[SDFPrimitive]):
        if not primitives:
            raise ValueError('UnionSDF requires at least one primitive')
        self.primitives = list(primitives)

    def query(self, pos: torch.Tensor) -> SDFQuery:
        return _union_queries([p.query(pos) for p in self.primitives])


class SmoothUnionSDF(SDFPrimitive):
    """C1 polynomial smooth union of two SDF primitives with blend radius ``smoothness_k``."""

    def __init__(self, prim_a: SDFPrimitive, prim_b: SDFPrimitive, smoothness_k: float = 0.02):
        self.prim_a = prim_a
        self.prim_b = prim_b
        self.k = float(smoothness_k)

    def query(self, pos: torch.Tensor) -> SDFQuery:
        qa = self.prim_a.query(pos)
        qb = self.prim_b.query(pos)
        if self.k <= 1e-9:
            return _union_queries((qa, qb))
        h = (0.5 + 0.5 * (qb.phi - qa.phi) / self.k).clamp(0.0, 1.0)
        phi = qb.phi * (1.0 - h) + qa.phi * h - self.k * h * (1.0 - h)
        normal = unit((1.0 - h)[..., None] * qb.normal + h[..., None] * qa.normal)
        take_a = qa.phi < qb.phi
        return SDFQuery(
            phi=phi,
            normal=normal,
            arc_s=torch.where(take_a, qa.arc_s, qb.arc_s),
            tangent=torch.where(take_a[..., None], qa.tangent, qb.tangent),
            mat_id=torch.where(take_a, qa.mat_id, qb.mat_id),
        )


class DifferenceSDF(SDFPrimitive):
    """CSG subtraction ``base \\ cut`` (carves ``cut`` solid out of ``base`` solid)."""

    def __init__(self, base: SDFPrimitive, cut: SDFPrimitive):
        self.base = base
        self.cut = cut

    def query(self, pos: torch.Tensor) -> SDFQuery:
        qa = self.base.query(pos)
        qb = self.cut.query(pos)
        neg_b = -qb.phi
        use_cut = neg_b > qa.phi
        return SDFQuery(
            phi=torch.where(use_cut, neg_b, qa.phi),
            normal=torch.where(use_cut[..., None], -qb.normal, qa.normal),
            arc_s=torch.where(use_cut, qb.arc_s, qa.arc_s),
            tangent=torch.where(use_cut[..., None], qb.tangent, qa.tangent),
            mat_id=torch.where(use_cut, qb.mat_id, qa.mat_id),
        )


class IntersectionSDF(SDFPrimitive):
    """CSG intersection ``prim_a ∩ prim_b``."""

    def __init__(self, prim_a: SDFPrimitive, prim_b: SDFPrimitive):
        self.prim_a = prim_a
        self.prim_b = prim_b

    def query(self, pos: torch.Tensor) -> SDFQuery:
        qa = self.prim_a.query(pos)
        qb = self.prim_b.query(pos)
        use_b = qb.phi > qa.phi
        return SDFQuery(
            phi=torch.where(use_b, qb.phi, qa.phi),
            normal=torch.where(use_b[..., None], qb.normal, qa.normal),
            arc_s=torch.where(use_b, qb.arc_s, qa.arc_s),
            tangent=torch.where(use_b[..., None], qb.tangent, qa.tangent),
            mat_id=torch.where(use_b, qb.mat_id, qa.mat_id),
        )


@dataclass
class ComposableSDFWorld:
    """Boolean union of arbitrary SDF primitives + material property table.

    Evaluates ``min_i phi_i(x)`` (exact union of solid boundaries = intersection of free space)
    and tracks the winning primitive's outward normal, curvilinear arc progress, and material ID.
    """

    primitives: list[SDFPrimitive] = field(default_factory=list)
    materials: list[MaterialProfile] = field(default_factory=default_material_library)
    gravity_m_s2: tuple[float, float, float] = (0.0, 0.0, -9.81)

    def query(self, pos: torch.Tensor) -> SDFQuery:
        if not self.primitives:
            B, M, _ = pos.shape
            phi = torch.full((B, M), 1e3, device=pos.device, dtype=pos.dtype)
            normal = torch.zeros_like(pos)
            normal[..., 2] = 1.0
            tangent, mat_id = _default_tangent_and_mat(pos, 0)
            return SDFQuery(
                phi=phi,
                normal=normal,
                arc_s=-pos[..., 0],
                tangent=tangent,
                mat_id=mat_id,
            )

        return _union_queries([prim.query(pos) for prim in self.primitives])
