"""Batched GPU Mid-360 Forward Local Heightmap Sensor for ``integrated_head_v2``.

Provides zero-sync analytic ground + parametric obstacle heightmap queries aligned to the
head plate's horizontal heading frame (with exact Z2 left-right reflection symmetry), plus
optional hybrid 3D triangle mesh fusion via ``GpuTriangleBVH`` / ``GpuRayCaster``.
"""
from __future__ import annotations

import ctypes
import torch

from flexgraph.sensors.bvh import GpuTriangleBVH
from flexgraph.sensors.raycaster import GpuRayCaster
from serpworm.physics.gpu_core import matrix
from serpworm.physics.rom_nvrtc import NvrtcModule, _NVRTC_PREAMBLE, _ptr_val, is_nvrtc_available

__all__ = ['eval_obs_field_torch', 'V2Mid360HeightmapSensor']

_HEIGHTMAP_CU_SRC = _NVRTC_PREAMBLE + r"""
__device__ __forceinline__ float _hm_rng_u01(uint64_t& s) {
    s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return (float)(z >> 40) * (1.0f / 16777216.0f);
}

extern "C" __global__ void v2_mid360_heightmap_kernel(
    int B, int H, int W,
    float x_min, float x_max, float y_half, float wheel_bot_z,
    float range_noise_std, float dropout_prob_far,
    int noise_flag, uint64_t rng_seed,
    const float* __restrict__ head_pose,
    const float* __restrict__ ground_geom,
    const float* __restrict__ obs_field,
    const float* __restrict__ pitch_roll_bias,
    float* __restrict__ out_hmap
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int hw = H * W;
    const int total = B * hw;
    if (idx >= total) return;

    const int b = idx / hw;
    const int rem = idx - b * hw;
    const int hi = rem / W;
    const int wi = rem - hi * W;

    const float* hp = head_pose + (int64_t)b * 7;
    const float hx = hp[0], hy = hp[1], hz = hp[2];
    const float qx = hp[3], qy = hp[4], qz = hp[5], qw = hp[6];

    float fx = -(1.0f - 2.0f * (qy * qy + qz * qz));
    float fy = -(2.0f * (qx * qy + qw * qz));
    const float fn = fmaxf(sqrtf(fx * fx + fy * fy), 1e-6f);
    fx /= fn;
    fy /= fn;
    const float lx = -fy;
    const float ly = fx;

    const float u_norm = (H > 1) ? ((float)hi / (float)(H - 1)) : 0.0f;
    const float v_norm = (W > 1) ? ((float)wi / (float)(W - 1)) : 0.5f;
    const float u = x_min + (x_max - x_min) * u_norm;
    const float v = -y_half + (2.0f * y_half) * v_norm;

    const float wx = hx + u * fx + v * lx;
    const float wy = hy + u * fy + v * ly;

    const float* gg = ground_geom + (int64_t)b * 5;
    float z_g = gg[0] * wx + gg[1] * wy;
    if (gg[2] != 0.0f) {
        z_g += gg[2] * sinf(gg[3] * wx) * cosf(gg[4] * wy);
    }

    const float* obs = obs_field + (int64_t)b * 16;
    const float h0 = obs[0];
    const float sk0 = obs[3];
    if (h0 != 0.0f && sk0 > 0.0f) {
        const float u1 = fminf(fmaxf(sk0 * (obs[1] - wx), -30.0f), 30.0f);
        const float s1 = 1.0f / (1.0f + expf(-u1));
        float s2 = 0.0f;
        if (obs[2] > -1e3f) {
            const float u2 = fminf(fmaxf(sk0 * (obs[2] - wx), -30.0f), 30.0f);
            s2 = 1.0f / (1.0f + expf(-u2));
        }
        z_g += h0 * (s1 - s2);
    }
    #pragma unroll
    for (int slot = 1; slot < 4; ++slot) {
        const int sb = slot * 4;
        const float hi_s = obs[sb + 0];
        const float inv2r2 = obs[sb + 3];
        if (hi_s != 0.0f && inv2r2 > 0.0f) {
            const float dx = wx - obs[sb + 1];
            const float dy = wy - obs[sb + 2];
            const float arg = (dx * dx + dy * dy) * inv2r2;
            if (arg < 20.0f) {
                z_g += hi_s * expf(-arg);
            }
        }
    }

    float h_rel = z_g - (hz + wheel_bot_z);
    if (pitch_roll_bias != nullptr) {
        const float* pr = pitch_roll_bias + (int64_t)b * 2;
        h_rel += u * pr[0] + v * pr[1];
    }
    if (noise_flag != 0) {
        uint64_t st = rng_seed ^ ((uint64_t)(idx + 1) * 0x9e3779b97f4a7c15ULL + 0x517cc1b727220a95ULL);
        const float u1 = fmaxf(_hm_rng_u01(st), 1e-7f);
        const float u2 = _hm_rng_u01(st);
        const float g0 = sqrtf(-2.0f * logf(u1)) * cosf(6.28318530717958647692f * u2);
        const float scale = 1.0f + 0.5f * u_norm;
        h_rel += range_noise_std * scale * g0;
        if (dropout_prob_far > 0.0f) {
            if (_hm_rng_u01(st) < (dropout_prob_far * u_norm)) {
                h_rel = 0.0f;
            }
        }
    }
    out_hmap[idx] = fminf(fmaxf(h_rel, -0.25f), 0.25f);
}
"""

_HM_MOD: NvrtcModule | None = None


def _get_heightmap_module() -> NvrtcModule | None:
    global _HM_MOD
    if _HM_MOD is None and is_nvrtc_available():
        _HM_MOD = NvrtcModule.get_cached(
            _HEIGHTMAP_CU_SRC,
            'v2_mid360_heightmap_nvrtc',
            extra_opts=('--use_fast_math',),
        )
        _HM_MOD.func('v2_mid360_heightmap_kernel')
    return _HM_MOD


def eval_obs_field_torch(
    wx: torch.Tensor,
    wy: torch.Tensor,
    obs_field: torch.Tensor,
) -> torch.Tensor:
    """Evaluate parametric 4-slot obstacle elevation field matching CUDA ``eval_obs_field_*``.

    Args:
        wx, wy: World XY coordinates of shape ``[B, ...]`` (e.g. ``[B, H, W]`` or ``[B, N]``).
        obs_field: ``[B, 16]`` tensor where slot 0 is ``[h0, x_start, x_end, steep_k]``
            and slots 1..3 are ``[h_i, cx_i, cy_i, inv_2r_i_sq]``.
    """
    obs = obs_field.to(device=wx.device, dtype=wx.dtype)
    shape_b = (int(wx.shape[0]),) + (1,) * (wx.ndim - 1)
    z_out = torch.zeros_like(wx)

    h0 = obs[:, 0].reshape(shape_b)
    xs0 = obs[:, 1].reshape(shape_b)
    xe0 = obs[:, 2].reshape(shape_b)
    sk0 = obs[:, 3].reshape(shape_b)
    act0 = (h0 != 0.0) & (sk0 > 0.0)
    s1 = torch.sigmoid((sk0 * (xs0 - wx)).clamp(-30.0, 30.0))
    s2 = torch.where(xe0 > -1e3, torch.sigmoid((sk0 * (xe0 - wx)).clamp(-30.0, 30.0)), torch.zeros_like(s1))
    z_out = z_out + torch.where(act0, h0 * (s1 - s2), torch.zeros_like(z_out))

    for slot in (1, 2, 3):
        hi = obs[:, slot * 4 + 0].reshape(shape_b)
        cxi = obs[:, slot * 4 + 1].reshape(shape_b)
        cyi = obs[:, slot * 4 + 2].reshape(shape_b)
        inv2r2 = obs[:, slot * 4 + 3].reshape(shape_b)
        dx = wx - cxi
        dy = wy - cyi
        arg = (dx * dx + dy * dy) * inv2r2
        acti = (hi != 0.0) & (inv2r2 > 0.0) & (arg < 20.0)
        z_out = z_out + torch.where(acti, hi * torch.exp(-arg.clamp(0.0, 20.0)), torch.zeros_like(z_out))
    return z_out


class V2Mid360HeightmapSensor:
    """Head-yaw-aligned Mid-360 forward local elevation grid ``[B, 1, H, W]``."""

    def __init__(
        self,
        *,
        grid_shape: tuple[int, int] = (12, 8),
        x_range: tuple[float, float] = (0.12, 1.44),
        y_half: float = 0.42,
        wheel_bot_z_rel_plate_m: float = -0.07823,
        range_noise_std: float = 0.004,
        dropout_prob_far: float = 0.03,
        ray_start_z: float = 1.5,
        max_dist: float = 4.0,
        mesh_bvh: GpuTriangleBVH | None = None,
        device: str | torch.device = 'cuda',
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.device = torch.device(device)
        self.dtype = dtype
        H, W = int(grid_shape[0]), int(grid_shape[1])
        self.grid_shape: tuple[int, int] = (H, W)
        self.x_range: tuple[float, float] = (float(x_range[0]), float(x_range[1]))
        self.y_half: float = float(y_half)
        self.wheel_bot_z_rel_plate_m: float = float(wheel_bot_z_rel_plate_m)
        self.range_noise_std: float = float(range_noise_std)
        self.dropout_prob_far: float = float(dropout_prob_far)
        self.ray_start_z: float = float(ray_start_z)
        self.max_dist: float = float(max_dist)
        self.mesh_bvh = mesh_bvh

        xs = torch.linspace(self.x_range[0], self.x_range[1], H, device=self.device, dtype=self.dtype)
        ys = torch.linspace(-self.y_half, self.y_half, W, device=self.device, dtype=self.dtype)
        gx, gy = torch.meshgrid(xs, ys, indexing='ij')
        self.register_u = gx  # [H, W]
        self.register_v = gy  # [H, W]
        self._u_norm = ((xs - self.x_range[0]) / max(self.x_range[1] - self.x_range[0], 1e-6)).view(1, H, 1)

        if mesh_bvh is not None:
            self._raycaster = GpuRayCaster(
                world=None,
                mesh=mesh_bvh,
                t_min=0.0,
                max_dist=self.max_dist,
                dtype=torch.float32,
                device=self.device,
            )
            self._down_dir = torch.tensor([0.0, 0.0, -1.0], device=self.device, dtype=torch.float32)
        else:
            self._raycaster = None
            self._down_dir = None
        self._nvrtc = _get_heightmap_module() if (self.device.type == 'cuda' and self.dtype == torch.float32) else None
        self._out_buf: torch.Tensor | None = None
        self._rng_step: int = 1

    @torch.no_grad()
    def sense(
        self,
        head_pose: torch.Tensor,
        ground_geom: torch.Tensor,
        obs_field: torch.Tensor,
        *,
        noise: bool = False,
        rng: torch.Generator | None = None,
        pitch_roll_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Query forward local terrain elevation relative to head wheel bottom plane.

        Args:
            head_pose: ``[B, 7]`` head plate pose ``(x, y, z, qx, qy, qz, qw)``.
            ground_geom: ``[B, 5]`` ``[slope_x, slope_y, wave_amp, wave_kx, wave_ky]``.
            obs_field: ``[B, 16]`` compound geometric obstacle field.
            noise: Enable Mid-360 distance-dependent range noise and dropout.
            rng: Optional CUDA ``torch.Generator`` matching ``head_pose.device``.
            pitch_roll_bias: Optional ``[B, 2]`` ``(dpitch, droll)`` height tilt perturbation.

        Returns:
            Contiguous FP32 heightmap ``[B, 1, H, W]`` clamped to ``[-0.25, 0.25]`` m.
        """
        hp = head_pose.to(device=self.device, dtype=self.dtype).contiguous()
        gg = ground_geom.to(device=self.device, dtype=self.dtype).contiguous()
        obs = obs_field.to(device=self.device, dtype=self.dtype).contiguous()
        B = int(hp.shape[0])
        H, W = self.grid_shape

        if self._nvrtc is not None and self._raycaster is None:
            if self._out_buf is None or self._out_buf.shape != (B, 1, H, W):
                self._out_buf = torch.empty((B, 1, H, W), device=self.device, dtype=torch.float32)
            pr_arg = (
                None
                if pitch_roll_bias is None
                else pitch_roll_bias.to(device=self.device, dtype=torch.float32).contiguous()
            )
            total = B * H * W
            blocks = (total + 255) // 256
            seed_u64 = (self._rng_step * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
            if noise:
                self._rng_step += 1
            args = [
                ctypes.c_int(B), ctypes.c_int(H), ctypes.c_int(W),
                ctypes.c_float(self.x_range[0]), ctypes.c_float(self.x_range[1]),
                ctypes.c_float(self.y_half), ctypes.c_float(self.wheel_bot_z_rel_plate_m),
                ctypes.c_float(self.range_noise_std), ctypes.c_float(self.dropout_prob_far),
                ctypes.c_int(1 if noise else 0), ctypes.c_uint64(seed_u64),
                _ptr_val(hp), _ptr_val(gg), _ptr_val(obs), _ptr_val(pr_arg),
                _ptr_val(self._out_buf),
            ]
            self._nvrtc.launch('v2_mid360_heightmap_kernel', (blocks, 1, 1), (256, 1, 1), args)
            return self._out_buf.clone()

        # Head plate body local -X is robot forward; project onto horizontal XY plane
        R_h = matrix(hp[:, 3:7])
        fwd_raw = -R_h[:, 0:2, 0]
        fwd_n = torch.linalg.vector_norm(fwd_raw, dim=-1, keepdim=True).clamp_min(1e-6)
        fwd_xy = fwd_raw / fwd_n
        # Right-handed lateral axis in horizontal plane: up x fwd = (-fwd_y, fwd_x)
        lat_xy = torch.stack((-fwd_xy[:, 1], fwd_xy[:, 0]), dim=-1)

        u = self.register_u[None, :, :]  # [1, H, W]
        v = self.register_v[None, :, :]  # [1, H, W]
        head_xy = hp[:, :2]
        wx = head_xy[:, 0:1, None] + u * fwd_xy[:, 0:1, None] + v * lat_xy[:, 0:1, None]
        wy = head_xy[:, 1:2, None] + u * fwd_xy[:, 1:2, None] + v * lat_xy[:, 1:2, None]

        sx = gg[:, 0:1, None]
        sy = gg[:, 1:2, None]
        amp = gg[:, 2:3, None]
        kx = gg[:, 3:4, None]
        ky = gg[:, 4:5, None]
        z_g = sx * wx + sy * wy + amp * torch.sin(kx * wx) * torch.cos(ky * wy)
        z_g = z_g + eval_obs_field_torch(wx, wy, obs)

        if self._raycaster is not None and self._down_dir is not None:
            oz = torch.full_like(wx, self.ray_start_z) + hp[:, 2:3, None]
            origins = torch.stack((wx, wy, oz), dim=-1).reshape(B * H * W, 3).contiguous()
            dirs = self._down_dir.view(1, 3).expand(B * H * W, 3).contiguous()
            res = self._raycaster.cast(origins, dirs, max_dist=self.max_dist)
            hit_z = res.hit_points[:, 2].reshape(B, H, W)
            hit_m = res.hit_mask.reshape(B, H, W)
            z_g = torch.where(hit_m, torch.maximum(z_g, hit_z), z_g)

        ref_z = hp[:, 2:3, None] + self.wheel_bot_z_rel_plate_m
        h_rel = z_g - ref_z
        if pitch_roll_bias is not None:
            pr = pitch_roll_bias.to(device=self.device, dtype=self.dtype)
            h_rel = h_rel + u * pr[:, 0:1, None] + v * pr[:, 1:2, None]
        if noise:
            scale = 1.0 + 0.5 * self._u_norm
            n_t = torch.randn(h_rel.shape, generator=rng, device=self.device, dtype=self.dtype)
            h_rel = h_rel + self.range_noise_std * scale * n_t
            if self.dropout_prob_far > 0.0:
                p_drop = self.dropout_prob_far * self._u_norm
                drop = torch.rand(h_rel.shape, generator=rng, device=self.device, dtype=self.dtype) < p_drop
                h_rel = torch.where(drop, torch.zeros_like(h_rel), h_rel)

        return h_rel.clamp(-0.25, 0.25).unsqueeze(1).contiguous()

    @staticmethod
    def mirror_heightmap(hm: torch.Tensor) -> torch.Tensor:
        """Exact left-right Z2 reflection along symmetric lateral Y axis (last dim)."""
        return hm.flip(-1)
