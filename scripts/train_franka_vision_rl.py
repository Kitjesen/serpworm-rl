"""End-to-End GPU Pixel-Input Vision RL: Franka Panda Visual Cube Reaching & Grasping.

Trains a closed-loop visuomotor policy directly from ``GpuPbrCamera`` ``64x64`` RGB-D pixels
in CUDA VRAM (zero CPU image round-trip, zero ground-truth cube pose in actor observations!):
  * Physics: ``UnifiedGpuWorld`` (Franka Panda + oak-wood tabletop + dynamic ``condim=4`` cube)
  * Vision: ``GpuPbrCamera`` ``64x64`` RGB-D with ``TextureAtlas`` (oak wood + brushed aluminum),
    RealSense D435i quadratic depth noise + grazing-edge dropout (``CameraSensorNoiseCfg``),
    per-env lighting/exposure DR (``lighting_gain``), and per-env cube color DR (``obj_albedo``)
  * Policy: GPU ``Conv2d`` + ``SpatialSoftmax`` + proprioception MLP (actor sees ONLY RGB-D +
    robot proprioception; asymmetric critic uses privileged state during training only)
  * Evaluation: normal RGB-D evaluation vs blind-image ablation (zeroed RGB-D, identical proprio)
    proving pixels genuinely drive the closed-loop arm.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from flexgraph.assets_zoo import load_zoo_robot
from flexgraph.collision.shapes import BoxShape
from flexgraph.engine import RigidObjectSpec, UnifiedGpuWorld, WorldBuilder, is_unified_engine_available
from flexgraph.featherstone import compile_articulation_tree
from flexgraph.math3d import quat_rotate
from flexgraph.render.mesh_textures import build_default_texture_atlas, make_studio_softbox_hdri
from flexgraph.render.pbr_camera_gpu import (
    CameraSensorNoiseCfg,
    GpuPbrCamera,
    ObjectVisualSpec,
    PBR_PALETTE,
    PbrCameraCfg,
    PbrMaterial,
    build_robot_visuals_from_graph,
    look_at_pose,
)

DEFAULT_VISION_CKPT_PATH = Path('runs/franka_vision_rl/franka_vision_policy.pt')
DEFAULT_VISION_METRICS_PATH = Path('runs/franka_vision_rl/metrics.json')

# Shared Franka tabletop + dynamic cube physical constants
TABLE_HALF = (0.30, 0.30, 0.02)
TABLE_POS = (0.38, 0.0, 0.440)            # Top surface at z = 0.460 m
CUBE_HALF = (0.024, 0.024, 0.024)         # 4.8 cm dynamic cube (~6 px wide in 64x64 RGB-D)
CUBE_MASS_KG = 0.22
CUBE_MU = 1.15
CUBE_REST_Z = TABLE_POS[2] + TABLE_HALF[2] + CUBE_HALF[2]  # 0.484 m
PAD_LOCAL = (0.0, 0.0, 0.0258)

# Ready hover pose: EE pointing straight down (-Z) centered over tabletop workspace (~[0.37, 0.0, 0.59])
FRANKA_VISION_READY_Q = (
    0.0,
    -0.58,
    0.0,
    -2.02,
    0.0,
    1.44,
    0.785398163397,
    0.038,
    0.038,
)

# Vivid per-episode cube color DR palette (linear RGB) so policy cannot overfit to a single hue
CUBE_COLOR_PALETTE = (
    (0.82, 0.08, 0.06),  # crimson
    (0.92, 0.45, 0.05),  # amber orange
    (0.08, 0.62, 0.22),  # emerald
    (0.08, 0.32, 0.85),  # cobalt blue
    (0.75, 0.14, 0.68),  # magenta
    (0.88, 0.74, 0.08),  # gold
)


# ---------------------------------------------------------------------------
# Neural Visuomotor Policy: CNN + SpatialSoftmax + Proprioception MLP
# ---------------------------------------------------------------------------
class SpatialSoftmax(nn.Module):
    """Differentiable 2D Spatial Softmax mapping ``[B, C, H, W]`` feature maps -> ``[B, 2*C]`` coordinates."""

    def __init__(self, height: int, width: int, *, temperature: float = 0.5) -> None:
        super().__init__()
        self.height = int(height)
        self.width = int(width)
        self.log_temp = nn.Parameter(torch.tensor(math.log(float(temperature)), dtype=torch.float32))
        xs = torch.linspace(-1.0, 1.0, self.width, dtype=torch.float32)
        ys = torch.linspace(-1.0, 1.0, self.height, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing='ij')
        self.register_buffer('pos_x', gx.reshape(-1))  # [H*W]
        self.register_buffer('pos_y', gy.reshape(-1))  # [H*W]

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        temp = self.log_temp.clamp(-3.0, 2.0).exp()
        logits = feat.reshape(b, c, h * w) / temp
        attn = F.softmax(logits, dim=-1)
        exp_x = torch.sum(attn * self.pos_x[None, None, :], dim=-1)
        exp_y = torch.sum(attn * self.pos_y[None, None, :], dim=-1)
        return torch.cat((exp_x, exp_y), dim=-1)


class VisualActorCritic(nn.Module):
    """End-to-end RGB-D pixel Actor (CoordConv CNN + 16x16 SpatialSoftmax + proprio) + Asymmetric Critic.

    Actor inference uses strictly ``(rgbd, proprio)`` (ZERO privileged cube coordinates). During training,
    an asymmetric auxiliary head on the CNN bottleneck accelerates visual representation discovery under
    randomized cube colors, lighting DR, and RealSense D435i depth noise.
    """

    def __init__(
        self,
        proprio_dim: int,
        critic_obs_dim: int,
        action_dim: int,
        *,
        img_channels: int = 4,
        img_size: int = 64,
        init_noise_std: float = 0.55,
    ) -> None:
        super().__init__()
        self.proprio_dim = int(proprio_dim)
        self.critic_obs_dim = int(critic_obs_dim)
        self.action_dim = int(action_dim)
        self.img_channels = int(img_channels)
        self.img_size = int(img_size)

        # Fixed CoordConv (x, y) grid channels in [-1, 1] concatenated onto RGB-D -> 6 input channels
        xs = torch.linspace(-1.0, 1.0, self.img_size, dtype=torch.float32)
        ys = torch.linspace(-1.0, 1.0, self.img_size, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing='ij')
        self.register_buffer('coord_grid', torch.stack((gx, gy), dim=0)[None])  # [1, 2, H, W]

        # Fast Tensor-Core-friendly multi-scale CoordConv CNN (64 -> 32 -> 16 -> 8 -> 4)
        self.conv_stem = nn.Sequential(
            nn.Conv2d(self.img_channels + 2, 16, kernel_size=5, stride=2, padding=2),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
        )  # [B, 32, 16, 16]
        self.conv_deep = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
        )  # [B, 32, 4, 4]
        feat_hw = max(1, self.img_size // 4)
        deep_hw = max(1, self.img_size // 16)
        self.spatial_softmax = SpatialSoftmax(feat_hw, feat_hw, temperature=0.35)
        vis_dim = 32 * 2 + 32 * deep_hw * deep_hw  # 64D sub-pixel keypoints + 512D spatial map = 576D

        self.vis_proj = nn.Sequential(
            nn.Linear(vis_dim, 96),
            nn.LayerNorm(96),
            nn.ELU(inplace=True),
        )
        # Training-only asymmetric visual localization head (predicts normalized cube offset; unused at inference!)
        self.aux_cube_head = nn.Sequential(
            nn.Linear(96, 64),
            nn.SiLU(inplace=True),
            nn.Linear(64, 3),
        )

        self.actor_head = nn.Sequential(
            nn.Linear(96 + self.proprio_dim, 192),
            nn.ELU(inplace=True),
            nn.Linear(192, 128),
            nn.ELU(inplace=True),
            nn.Linear(128, self.action_dim),
        )
        self.log_std = nn.Parameter(torch.full((self.action_dim,), math.log(float(init_noise_std))))

        # Asymmetric critic sees clean privileged state during training (never deployed!)
        self.critic = nn.Sequential(
            nn.LayerNorm(self.critic_obs_dim),
            nn.Linear(self.critic_obs_dim, 192),
            nn.ELU(inplace=True),
            nn.Linear(192, 128),
            nn.ELU(inplace=True),
            nn.Linear(128, 1),
        )

        # Clean orthogonal init
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor_head[-1].weight, gain=0.05)
        nn.init.orthogonal_(self.critic[-1].weight, gain=1.0)

    def actor_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = [self.log_std]
        for mod in (self.conv_stem, self.conv_deep, self.spatial_softmax, self.vis_proj, self.aux_cube_head, self.actor_head):
            params.extend(mod.parameters())
        return params

    def encode_pixels(self, rgbd: torch.Tensor) -> torch.Tensor:
        coords = self.coord_grid.expand(rgbd.shape[0], -1, -1, -1)
        f16 = self.conv_stem(torch.cat((rgbd, coords), dim=1))
        kp = self.spatial_softmax(f16)
        f4 = self.conv_deep(f16).flatten(start_dim=1)
        return self.vis_proj(torch.cat((kp, f4), dim=-1))

    def actor_mean(self, rgbd: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        vis = self.encode_pixels(rgbd)
        return self.actor_head(torch.cat((vis, proprio), dim=-1))

    def act_inference(self, rgbd: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        """Deterministic RGB-D pixel policy inference (ZERO privileged state!)."""
        return self.actor_mean(rgbd, proprio)

    def act(
        self, rgbd: torch.Tensor, proprio: torch.Tensor, critic_obs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(rgbd, proprio)
        std = self.log_std.clamp(-3.5, 0.2).exp()
        dist = torch.distributions.Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        value = self.critic(critic_obs).squeeze(-1)
        return action, log_prob, value

    def evaluate(
        self,
        rgbd: torch.Tensor,
        proprio: torch.Tensor,
        critic_obs: torch.Tensor,
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        vis = self.encode_pixels(rgbd)
        mean = self.actor_head(torch.cat((vis, proprio), dim=-1))
        pred_cube = self.aux_cube_head(vis)
        std = self.log_std.clamp(-3.5, 0.2).exp()
        dist = torch.distributions.Normal(mean, std)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(critic_obs).squeeze(-1)
        return log_prob, entropy, value, pred_cube


# ---------------------------------------------------------------------------
# GPU-Native RGB-D Pixel RL Environment
# ---------------------------------------------------------------------------
class FrankaVisionReachEnv:
    """Zero-CPU-roundtrip GPU RGB-D vision RL environment for Franka cube reaching & grasping.

    Actor receives ONLY ``rgbd [B, 4, H, W]`` (from ``GpuPbrCamera`` in VRAM) + ``proprio [B, 29]``
    (robot joint states, EE pose, last action) — ZERO ground-truth cube coordinates!
    """

    def __init__(
        self,
        num_envs: int = 128,
        *,
        img_size: int = 64,
        dt: float = 0.004,
        decimation: int = 4,
        episode_length_s: float = 1.44,
        pgs_iters: int = 12,
        cube_xy_range: tuple[tuple[float, float], tuple[float, float]] = ((0.27, 0.47), (-0.16, 0.16)),
        randomize_visuals: bool = True,
        sensor_noise: bool = True,
        device: str | torch.device = 'cuda',
        seed: int = 42,
    ) -> None:
        if not (torch.cuda.is_available() and is_unified_engine_available()):
            raise RuntimeError('FrankaVisionReachEnv requires CUDA GPU + UnifiedGpuWorld')

        self.num_envs = int(num_envs)
        self.img_size = int(img_size)
        self.dt = float(dt)
        self.decimation = int(decimation)
        self.step_dt = self.dt * self.decimation
        self.max_episode_len = max(1, int(round(float(episode_length_s) / self.step_dt)))
        self.cube_xy_range = (
            (float(cube_xy_range[0][0]), float(cube_xy_range[0][1])),
            (float(cube_xy_range[1][0]), float(cube_xy_range[1][1])),
        )
        self.randomize_visuals = bool(randomize_visuals)
        self.sensor_noise = bool(sensor_noise)
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            self.device = torch.device('cuda')
        self.seed = int(seed)
        torch.manual_seed(self.seed)

        self.bundle = load_zoo_robot('franka_panda')
        self.graph = self.bundle.graph
        self.tree = compile_articulation_tree(self.graph)

        self.table_spec = RigidObjectSpec(
            shape=BoxShape(TABLE_HALF),
            fixed=True,
            pose=TABLE_POS,
            mu=0.85,
            condim=4,
            torsional_mu=0.02,
            name='oak_table',
        )
        self.cube_spec = RigidObjectSpec(
            shape=BoxShape(CUBE_HALF),
            mass=CUBE_MASS_KG,
            pose=(0.37, 0.0, CUBE_REST_Z, 0.0, 0.0, 0.0, 1.0),
            mu=CUBE_MU,
            condim=4,
            torsional_mu=0.02,
            name='target_cube',
        )

        self.world: UnifiedGpuWorld = (
            WorldBuilder()
            .add_robot(self.bundle)
            .add_rigid_object(self.table_spec)
            .add_rigid_object(self.cube_spec)
            .set_sdf_world(None)
            .build(
                batch=self.num_envs,
                dt=self.dt,
                device=self.device,
                dtype=torch.float32,
                pgs_iters=int(pgs_iters),
                erp=0.25,
                condim=4,
                torsional_mu=0.02,
                warm_start_factor=0.8,
                split_impulse=True,
                use_cuda_graph=False,
            )
        )

        self.lf_bid = self.world.body_index('panda_leftfinger')
        self.rf_bid = self.world.body_index('panda_rightfinger')
        self.hand_bid = self.world.body_index('panda_hand')
        self.table_oid = self.world.object_index('oak_table')
        self.cube_oid = self.world.object_index('target_cube')

        # Build GPU PBR camera with oak-wood textured table + brushed-aluminum Franka + RealSense D435i noise
        self.atlas = build_default_texture_atlas(size=128)
        self.hdri = make_studio_softbox_hdri(width=128, height=64, intensity=1.15)
        alu_tid = self.atlas.texture_id('brushed_aluminum')
        oak_tid = self.atlas.texture_id('oak_wood')

        robot_vis = build_robot_visuals_from_graph(self.graph, tree=self.tree)
        # Upgrade white shell links to brushed aluminum texture for photoreal training appearance
        textured_robot_vis = []
        for v in robot_vis:
            if v.material == PBR_PALETTE['white_shell']:
                v.material = v.material.with_texture(alu_tid, uv_scale=(2.0, 2.0), normal_strength=0.6)
            textured_robot_vis.append(v)

        table_mat = PbrMaterial((1.0, 1.0, 1.0), 0.0, 0.44).with_texture(
            oak_tid, uv_scale=(1.8, 1.8), normal_strength=0.9,
        )
        cube_mat = PbrMaterial((0.82, 0.08, 0.06), 0.05, 0.34)
        obj_vis = [
            ObjectVisualSpec.box(self.table_oid, TABLE_HALF, table_mat, name='oak_table'),
            ObjectVisualSpec.box(self.cube_oid, CUBE_HALF, cube_mat, name='target_cube'),
        ]

        noise_cfg = CameraSensorNoiseCfg(
            enabled=self.sensor_noise,
            depth_noise_base_m=0.0015,
            depth_noise_quad=0.0040,
            grazing_dropout_cos=0.18,
            grazing_dropout_prob=0.45,
            random_dropout_prob=0.004,
            dropout_value=0.0,
            rgb_shot_noise=0.014,
            rgb_read_noise=0.007,
        )
        cam_cfg = PbrCameraCfg.fast(
            width=self.img_size,
            height=self.img_size,
            fov_y_deg=50.0,
            min_depth=0.05,
            max_depth=3.0,
            shadows=True,
            shadow_samples=1,
            ao_samples=0,
            fog_density=0.0,
            noise_cfg=noise_cfg,
        )
        self.camera = GpuPbrCamera(
            cam_cfg,
            textured_robot_vis,
            object_visuals=obj_vis,
            texture_atlas=self.atlas,
            hdri=self.hdri,
            batch=self.num_envs,
            device=self.device,
        )

        # Fixed angled front-side tabletop camera seeing full workspace + arm with zero finger occlusion
        dev = self.device
        B = self.num_envs
        single_cam = look_at_pose((0.90, -0.30, 0.78), (0.37, 0.0, 0.49), device=dev)
        self.cam_pose = single_cam.expand(B, 7).contiguous()

        # Device-resident DR & sensor-noise state (zero host sync!)
        self._noise_seed = torch.tensor([self.seed + 17], device=dev, dtype=torch.int32)
        self._lighting_gain = torch.ones((B, 4), device=dev, dtype=torch.float32)
        self._obj_albedo = torch.ones((B, 2, 3), device=dev, dtype=torch.float32)
        self._obj_albedo[:, 1, :] = torch.tensor(CUBE_COLOR_PALETTE[0], device=dev, dtype=torch.float32)
        self._color_palette = torch.tensor(CUBE_COLOR_PALETTE, device=dev, dtype=torch.float32)

        # Action & observation dimensions (ZERO cube pose in actor proprio!)
        self.action_dim = 8  # 7 arm joints + 1 parallel gripper jaw
        # Proprio (29D): q_rel(9) + qd*0.2(9) + p_ee(3) + last_act(8)
        self.proprio_dim = 29
        # Critic privileged obs (39D): proprio(29) + p_cube(3) + (p_cube - p_ee)(3) + dist_xy(1) + dist_3d(1) + v_cube_xy(2)
        self.critic_obs_dim = 39

        self.q_ready = torch.tensor(FRANKA_VISION_READY_Q, device=dev, dtype=torch.float32)
        self.arm_scale = 0.72
        self.clip_actions = 1.0

        self._act_lo = torch.tensor(
            [float(self.tree.q_min[self.tree.body_of_act[a]]) for a in range(8)], device=dev, dtype=torch.float32
        )
        self._act_hi = torch.tensor(
            [float(self.tree.q_max[self.tree.body_of_act[a]]) for a in range(8)], device=dev, dtype=torch.float32
        )
        self._pad_local = torch.tensor(PAD_LOCAL, device=dev, dtype=torch.float32).expand(B, 3).contiguous()
        self._down_z = torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=torch.float32).expand(B, 3).contiguous()

        self.last_action_buf = torch.zeros((B, 8), device=dev, dtype=torch.float32)
        self.prev_action_buf = torch.zeros((B, 8), device=dev, dtype=torch.float32)
        self.episode_len_buf = torch.zeros((B,), device=dev, dtype=torch.int32)
        self._act_target_buf = torch.zeros((B, 8), device=dev, dtype=torch.float32)

        self.rgbd_buf = torch.zeros((B, 4, self.img_size, self.img_size), device=dev, dtype=torch.float32)
        self.proprio_buf = torch.zeros((B, self.proprio_dim), device=dev, dtype=torch.float32)
        self.critic_obs_buf = torch.zeros((B, self.critic_obs_dim), device=dev, dtype=torch.float32)
        self.rew_buf = torch.zeros((B,), device=dev, dtype=torch.float32)
        self.term_buf = torch.zeros((B,), device=dev, dtype=torch.bool)
        self.trunc_buf = torch.zeros((B,), device=dev, dtype=torch.bool)
        self.dist_3d_buf = torch.zeros((B,), device=dev, dtype=torch.float32)

        self.reset()

    def _ee_pad_mid(self) -> torch.Tensor:
        pl = self.world.x[:, self.lf_bid, :3] + quat_rotate(self.world.x[:, self.lf_bid, 3:7], self._pad_local)
        pr = self.world.x[:, self.rf_bid, :3] + quat_rotate(self.world.x[:, self.rf_bid, 3:7], self._pad_local)
        return 0.5 * (pl + pr)

    def _apply_masked_reset(self, mask: torch.Tensor, *, randomize: bool) -> None:
        B, dev = self.num_envs, self.device
        self.world.reset_envs(mask)

        q_new = self.q_ready[None, :].expand(B, 9).clone()
        qd_new = torch.zeros((B, 9), device=dev, dtype=torch.float32)
        if randomize:
            q_new[:, :7] = q_new[:, :7] + torch.empty((B, 7), device=dev).uniform_(-0.06, 0.06)
            cx = torch.empty((B,), device=dev).uniform_(self.cube_xy_range[0][0], self.cube_xy_range[0][1])
            cy = torch.empty((B,), device=dev).uniform_(self.cube_xy_range[1][0], self.cube_xy_range[1][1])
        else:
            # Deterministic grid covering entire workspace for reproducible eval
            gx = torch.linspace(self.cube_xy_range[0][0] + 0.01, self.cube_xy_range[0][1] - 0.01, B, device=dev)
            gy = torch.sin(torch.arange(B, device=dev, dtype=torch.float32) * 1.7) * (self.cube_xy_range[1][1] - 0.01)
            cx, cy = gx, gy

        cz = torch.full((B,), CUBE_REST_Z, device=dev, dtype=torch.float32)
        cube_pose = torch.zeros((B, 7), device=dev, dtype=torch.float32)
        cube_pose[:, 0] = cx
        cube_pose[:, 1] = cy
        cube_pose[:, 2] = cz
        cube_pose[:, 6] = 1.0

        self.world.q.copy_(torch.where(mask[:, None], q_new, self.world.q))
        self.world.qd.copy_(torch.where(mask[:, None], qd_new, self.world.qd))
        self.world.act_target.copy_(torch.where(mask[:, None], q_new[:, :8], self.world.act_target))
        self.world.obj_x[:, self.cube_oid, :].copy_(
            torch.where(mask[:, None], cube_pose, self.world.obj_x[:, self.cube_oid, :])
        )
        self.world.obj_v[:, self.cube_oid, :].masked_fill_(mask[:, None], 0.0)
        self.world.sync_fk()

        # Per-episode visual domain randomization (lighting/exposure + cube color) purely in VRAM
        if self.randomize_visuals and randomize:
            new_lg = torch.empty((B, 4), device=dev).uniform_(0.78, 1.24)
            c_idx = torch.randint(0, self._color_palette.shape[0], (B,), device=dev)
            jitter = torch.empty((B, 3), device=dev).uniform_(-0.05, 0.05)
            new_col = (self._color_palette[c_idx] + jitter).clamp(0.03, 0.98)
            self._lighting_gain.copy_(torch.where(mask[:, None], new_lg, self._lighting_gain))
            self._obj_albedo[:, 1, :].copy_(torch.where(mask[:, None], new_col, self._obj_albedo[:, 1, :]))
        else:
            ones = torch.ones((B, 4), device=dev, dtype=torch.float32)
            def_col = self._color_palette[0][None, :].expand(B, 3)
            self._lighting_gain.copy_(torch.where(mask[:, None], ones, self._lighting_gain))
            self._obj_albedo[:, 1, :].copy_(torch.where(mask[:, None], def_col, self._obj_albedo[:, 1, :]))

        self.last_action_buf.masked_fill_(mask[:, None], 0.0)
        self.prev_action_buf.masked_fill_(mask[:, None], 0.0)
        self.episode_len_buf.masked_fill_(mask, 0)

    def _render_and_write_obs(self) -> None:
        self._noise_seed.add_(1)
        res = self.camera.render(
            self.world.x,
            self.cam_pose,
            obj_x=self.world.obj_x,
            noise_seed=self._noise_seed,
            lighting_gain=self._lighting_gain,
            obj_albedo=self._obj_albedo,
        )
        # Pack RGB-D [B, 4, H, W] completely inside GPU VRAM (zero CPU round-trip!)
        self.rgbd_buf[:, 0:3, :, :].copy_(res.rgb.permute(0, 3, 1, 2))
        self.rgbd_buf[:, 3, :, :].copy_((res.depth * (1.0 / 1.5)).clamp(0.0, 1.0))

        q = self.world.q
        qd = self.world.qd
        p_ee = self._ee_pad_mid()
        p_cube = self.world.obj_x[:, self.cube_oid, :3]
        v_cube = self.world.obj_v[:, self.cube_oid, :3]

        # Actor proprioception: STRICTLY ZERO cube coordinates!
        q_rel = q - self.q_ready[None, :]
        proprio = torch.cat((q_rel, qd * 0.2, p_ee, self.last_action_buf), dim=-1)
        self.proprio_buf.copy_(proprio)

        # Privileged critic obs (training value baseline only)
        d_vec = p_cube - p_ee
        dist_xy = torch.linalg.vector_norm(d_vec[:, :2], dim=-1, keepdim=True)
        dist_3d = torch.linalg.vector_norm(d_vec, dim=-1, keepdim=True)
        self.dist_3d_buf.copy_(dist_3d.squeeze(-1))
        self.critic_obs_buf.copy_(torch.cat((proprio, p_cube, d_vec, dist_xy, dist_3d, v_cube[:, :2]), dim=-1))

    def reset(self, *, randomize: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        all_true = torch.ones((self.num_envs,), device=self.device, dtype=torch.bool)
        self._apply_masked_reset(all_true, randomize=randomize)
        self.rew_buf.zero_()
        self.term_buf.zero_()
        self.trunc_buf.zero_()
        self._render_and_write_obs()
        return self.rgbd_buf, self.proprio_buf, self.critic_obs_buf

    def action_to_targets(self, actions: torch.Tensor) -> torch.Tensor:
        act = actions.clamp(-self.clip_actions, self.clip_actions)
        arm_t = (self.q_ready[None, :7] + self.arm_scale * act[:, :7]).clamp(self._act_lo[:7], self._act_hi[:7])
        jaw_t = (0.024 + 0.016 * act[:, 7:8]).clamp(0.008, 0.040)
        return torch.cat((arm_t, jaw_t), dim=-1)

    @torch.no_grad()
    def step_inplace(self, actions: torch.Tensor, *, auto_reset: bool = True) -> None:
        act = actions.clamp(-self.clip_actions, self.clip_actions)
        self.prev_action_buf.copy_(self.last_action_buf)
        self.last_action_buf.copy_(act)
        self._act_target_buf.copy_(self.action_to_targets(act))

        self.world.step(targets=self._act_target_buf, steps=self.decimation)

        q = self.world.q
        qd = self.world.qd
        p_ee = self._ee_pad_mid()
        p_cube = self.world.obj_x[:, self.cube_oid, :3]
        v_cube = self.world.obj_v[:, self.cube_oid, :3]
        target_pt = p_cube.clone()
        target_pt[:, 2] = target_pt[:, 2] + 0.014  # straddle cube top cleanly without knocking it

        d_vec = target_pt - p_ee
        dist_3d = torch.linalg.vector_norm(d_vec, dim=-1)
        dist_xy = torch.linalg.vector_norm(d_vec[:, :2], dim=-1)

        hand_z_w = quat_rotate(self.world.x[:, self.hand_bid, 3:7], self._down_z)
        down_align = (-hand_z_w[:, 2]).clamp(0.0, 1.0)
        jaw_q = q[:, 7]

        # Dense smooth reaching + vertical orientation + precision settle/grasp bonus
        r_reach = 2.8 * torch.exp(-6.5 * dist_3d) + 1.8 * torch.exp(-11.0 * dist_xy) - 2.0 * dist_3d
        r_prec = 2.8 * torch.exp(-32.0 * dist_3d)
        r_orient = 0.45 * down_align
        r_touch = 2.0 * (dist_3d < 0.038).float() + 1.5 * (dist_3d < 0.022).float()
        near_cube = (dist_3d < 0.042).float()
        r_jaw = (1.0 - near_cube) * (0.20 * (jaw_q > 0.028).float()) + near_cube * (0.80 * (jaw_q < 0.028).float())
        cube_speed_xy = torch.linalg.vector_norm(v_cube[:, :2], dim=-1)
        r_settle = -1.6 * cube_speed_xy - 0.04 * near_cube * torch.sum(qd ** 2, dim=-1)
        r_reg = -0.02 * torch.sum((act - self.prev_action_buf) ** 2, dim=-1) - 0.003 * torch.sum(qd ** 2, dim=-1)
        fell_off = p_cube[:, 2] < (TABLE_POS[2] - 0.05)

        rew = r_reach + r_prec + r_orient + r_touch + r_jaw + r_settle + r_reg - 4.0 * fell_off.float()
        self.episode_len_buf.add_(1)
        failed = self.world.failed_mask.bool()
        term = failed | fell_off
        trunc = (self.episode_len_buf >= self.max_episode_len) & (~term)

        self.rew_buf.copy_(rew)
        self.term_buf.copy_(term)
        self.trunc_buf.copy_(trunc)

        if auto_reset:
            done_mask = term | trunc
            self._apply_masked_reset(done_mask, randomize=True)
        self._render_and_write_obs()


# ---------------------------------------------------------------------------
# Evaluation & Blind-Image Ablation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_vision_policy(
    env: FrankaVisionReachEnv,
    policy: VisualActorCritic,
    *,
    num_steps: int = 80,
    blind_pixels: bool = False,
    success_thresh_m: float = 0.040,
) -> dict[str, float]:
    """Evaluate visuomotor policy across all ``B`` envs (or blind-image ablation with zeroed RGB-D)."""
    policy.eval()
    rgbd, proprio, _ = env.reset(randomize=False)
    min_dist = torch.full((env.num_envs,), 10.0, device=env.device, dtype=torch.float32)
    for _ in range(int(num_steps)):
        inp_img = torch.zeros_like(rgbd) if blind_pixels else rgbd
        act = policy.act_inference(inp_img, proprio)
        env.step_inplace(act, auto_reset=False)
        rgbd, proprio = env.rgbd_buf, env.proprio_buf
        p_ee = env._ee_pad_mid()
        p_cube = env.world.obj_x[:, env.cube_oid, :3]
        target_pt = p_cube.clone()
        target_pt[:, 2] = target_pt[:, 2] + 0.014
        d = torch.linalg.vector_norm(target_pt - p_ee, dim=-1)
        min_dist = torch.minimum(min_dist, d)

    final_p_ee = env._ee_pad_mid()
    final_cube = env.world.obj_x[:, env.cube_oid, :3]
    final_tgt = final_cube.clone()
    final_tgt[:, 2] = final_tgt[:, 2] + 0.014
    final_dist = torch.linalg.vector_norm(final_tgt - final_p_ee, dim=-1)
    success = (final_dist < float(success_thresh_m)).float()
    best_success = (min_dist < float(success_thresh_m)).float()
    return {
        'mean_final_err_cm': float(final_dist.mean().item() * 100.0),
        'median_final_err_cm': float(final_dist.median().item() * 100.0),
        'mean_best_err_cm': float(min_dist.mean().item() * 100.0),
        'success_rate': float(success.mean().item()),
        'best_success_rate': float(best_success.mean().item()),
    }


# ---------------------------------------------------------------------------
# End-to-End On-GPU PPO Training Loop (FP16 VRAM Rollout + BF16 AMP)
# ---------------------------------------------------------------------------
def train_franka_vision_rl(
    *,
    num_envs: int = 128,
    updates: int = 120,
    horizon: int = 24,
    img_size: int = 64,
    lr: float = 6e-4,
    seed: int = 42,
    ckpt_path: Path = DEFAULT_VISION_CKPT_PATH,
    metrics_path: Path = DEFAULT_VISION_METRICS_PATH,
    verbose: bool = True,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device('cuda')
    torch.cuda.reset_peak_memory_stats(dev)

    env = FrankaVisionReachEnv(
        num_envs=num_envs,
        img_size=img_size,
        randomize_visuals=True,
        sensor_noise=True,
        device=dev,
        seed=seed,
    )
    policy = VisualActorCritic(
        proprio_dim=env.proprio_dim,
        critic_obs_dim=env.critic_obs_dim,
        action_dim=env.action_dim,
        img_channels=4,
        img_size=img_size,
        init_noise_std=0.55,
    ).to(dev)
    # Separate optimizers so unnormalized critic value loss never clips/crushes CNN + actor gradients!
    opt_actor = torch.optim.Adam(policy.actor_parameters(), lr=lr, eps=1e-5)
    opt_critic = torch.optim.Adam(policy.critic.parameters(), lr=lr * 1.5, eps=1e-5)

    B, H = env.num_envs, int(horizon)
    # Store RGB-D rollout buffer in float16 in GPU VRAM (~100 MB for B=128, H=24, 4x64x64)
    buf_rgbd = torch.empty((H, B, 4, img_size, img_size), device=dev, dtype=torch.float16)
    buf_prop = torch.empty((H, B, env.proprio_dim), device=dev, dtype=torch.float32)
    buf_cobs = torch.empty((H, B, env.critic_obs_dim), device=dev, dtype=torch.float32)
    buf_act = torch.empty((H, B, env.action_dim), device=dev, dtype=torch.float32)
    buf_logp = torch.empty((H, B), device=dev, dtype=torch.float32)
    buf_val = torch.empty((H, B), device=dev, dtype=torch.float32)
    buf_rew = torch.empty((H, B), device=dev, dtype=torch.float32)
    buf_done = torch.empty((H, B), device=dev, dtype=torch.float32)

    gamma = 0.96
    gae_lambda = 0.94
    clip_eps = 0.2
    ent_coef = 0.003
    ppo_epochs = 3
    n_minibatches = 4
    total_batch = H * B
    mb_size = total_batch // n_minibatches

    cube_center = torch.tensor([0.37, 0.0, CUBE_REST_Z], device=dev, dtype=torch.float32)
    cube_scale = torch.tensor([0.12, 0.16, 0.05], device=dev, dtype=torch.float32)

    rgbd, proprio, critic_obs = env.reset(randomize=True)
    torch.cuda.synchronize(dev)
    t_start = time.perf_counter()
    total_env_steps = 0

    history: list[dict[str, float]] = []
    for upd in range(1, int(updates) + 1):
        # Cosine LR decay
        frac = float(upd - 1) / max(float(updates - 1), 1.0)
        cur_lr = 1.5e-4 + 0.5 * (lr - 1.5e-4) * (1.0 + math.cos(math.pi * frac))
        for pg in opt_actor.param_groups:
            pg['lr'] = cur_lr
        for pg in opt_critic.param_groups:
            pg['lr'] = cur_lr * 1.5

        policy.eval()
        with torch.no_grad():
            for t in range(H):
                buf_rgbd[t].copy_(rgbd.to(torch.float16))
                buf_prop[t].copy_(proprio)
                buf_cobs[t].copy_(critic_obs)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    act, logp, val = policy.act(rgbd, proprio, critic_obs)
                act = act.float()
                buf_act[t].copy_(act)
                buf_logp[t].copy_(logp.float())
                buf_val[t].copy_(val.float())

                env.step_inplace(act, auto_reset=True)
                rgbd, proprio, critic_obs = env.rgbd_buf, env.proprio_buf, env.critic_obs_buf
                buf_rew[t].copy_(env.rew_buf * 0.25)
                buf_done[t].copy_((env.term_buf | env.trunc_buf).float())

            total_env_steps += total_batch
            last_val = policy.critic(critic_obs).squeeze(-1).float()
            adv = torch.zeros((H, B), device=dev, dtype=torch.float32)
            last_gae = torch.zeros((B,), device=dev, dtype=torch.float32)
            for t in reversed(range(H)):
                nonterm = 1.0 - buf_done[t]
                next_v = last_val if t == H - 1 else buf_val[t + 1]
                delta = buf_rew[t] + gamma * next_v * nonterm - buf_val[t]
                last_gae = delta + gamma * gae_lambda * nonterm * last_gae
                adv[t] = last_gae
            returns = adv + buf_val
            adv_norm = (adv - adv.mean()) / adv.std().clamp_min(1e-6)

        # Flatten for GPU minibatch PPO updates
        f_rgbd = buf_rgbd.reshape(total_batch, 4, img_size, img_size)
        f_prop = buf_prop.reshape(total_batch, env.proprio_dim)
        f_cobs = buf_cobs.reshape(total_batch, env.critic_obs_dim)
        f_act = buf_act.reshape(total_batch, env.action_dim)
        f_logp = buf_logp.reshape(total_batch)
        f_adv = adv_norm.reshape(total_batch)
        f_ret = returns.reshape(total_batch)

        policy.train()
        last_aux_err_cm = 0.0
        for _ in range(ppo_epochs):
            perm = torch.randperm(total_batch, device=dev)
            for start in range(0, total_batch, mb_size):
                mb = perm[start : start + mb_size]
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    new_logp, ent, val, pred_cube_norm = policy.evaluate(
                        f_rgbd[mb].float(), f_prop[mb], f_cobs[mb], f_act[mb]
                    )
                    ratio = torch.exp((new_logp - f_logp[mb]).clamp(-10.0, 10.0))
                    surr1 = ratio * f_adv[mb]
                    surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * f_adv[mb]
                    pi_loss = -torch.min(surr1, surr2).mean()
                    v_loss = 0.5 * ((val - f_ret[mb]) ** 2).mean()
                    true_cube = f_cobs[mb, env.proprio_dim : env.proprio_dim + 3]
                    true_cube_norm = (true_cube - cube_center) / cube_scale
                    aux_loss = 6.0 * F.mse_loss(pred_cube_norm, true_cube_norm)
                    actor_loss = pi_loss + aux_loss - ent_coef * ent.mean()
                opt_actor.zero_grad(set_to_none=True)
                actor_loss.backward()
                nn.utils.clip_grad_norm_(policy.actor_parameters(), 1.0)
                opt_actor.step()

                opt_critic.zero_grad(set_to_none=True)
                v_loss.backward()
                nn.utils.clip_grad_norm_(policy.critic.parameters(), 1.0)
                opt_critic.step()

        with torch.no_grad():
            pred_world = pred_cube_norm.float() * cube_scale + cube_center
            last_aux_err_cm = float(
                torch.linalg.vector_norm(pred_world - true_cube.float(), dim=-1).mean().item() * 100.0
            )

        if verbose and (upd == 1 or upd % 15 == 0 or upd == updates):
            torch.cuda.synchronize(dev)
            el = time.perf_counter() - t_start
            sps = total_env_steps / max(el, 1e-6)
            mean_r = float(buf_rew.mean().item())
            mean_d_cm = float(env.dist_3d_buf.mean().item() * 100.0)
            rec = {
                'update': float(upd), 'mean_rew': mean_r, 'mean_dist_cm': mean_d_cm,
                'aux_vis_err_cm': last_aux_err_cm, 'sps': sps, 'wall_s': el,
            }
            history.append(rec)
            print(
                f'[VisionRL upd {upd:3d}/{updates}] rew={mean_r:6.2f} | dist={mean_d_cm:5.2f} cm '
                f'| vis_loc={last_aux_err_cm:4.2f} cm | sps={sps:7.0f} | lr={cur_lr:.1e} | {el:5.1f}s',
                flush=True,
            )

    torch.cuda.synchronize(dev)
    train_wall_s = time.perf_counter() - t_start
    pixel_rl_sps = float(total_env_steps / max(train_wall_s, 1e-6))
    peak_vram_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0))

    # Evaluate on full workspace: RGB-D Vision vs Blind-Image Ablation (same proprio, zeroed pixels!)
    eval_vision = evaluate_vision_policy(env, policy, num_steps=80, blind_pixels=False)
    eval_blind = evaluate_vision_policy(env, policy, num_steps=80, blind_pixels=True)

    metrics = {
        'num_envs': num_envs,
        'img_size': img_size,
        'updates': updates,
        'horizon': horizon,
        'total_env_steps': total_env_steps,
        'train_wall_s': train_wall_s,
        'pixel_rl_sps': pixel_rl_sps,
        'peak_vram_mb': peak_vram_mb,
        'vision_eval': eval_vision,
        'blind_ablation_eval': eval_blind,
        'history': history,
    }

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            'model_state_dict': policy.state_dict(),
            'proprio_dim': env.proprio_dim,
            'critic_obs_dim': env.critic_obs_dim,
            'action_dim': env.action_dim,
            'img_channels': 4,
            'img_size': img_size,
            'metrics': metrics,
        },
        ckpt_path,
    )
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding='utf-8')

    if verbose:
        print(
            f'\n=== Franka GPU RGB-D Vision RL Complete ===\n'
            f'  Throughput : {pixel_rl_sps:,.0f} pixel-RL SPS ({total_env_steps:,} steps in {train_wall_s:.1f}s)\n'
            f'  Peak VRAM  : {peak_vram_mb:.1f} MB\n'
            f'  RGB-D Eval : success={eval_vision["success_rate"]*100:.1f}% '
            f'(best={eval_vision["best_success_rate"]*100:.1f}%), '
            f'mean_err={eval_vision["mean_final_err_cm"]:.2f} cm '
            f'(median={eval_vision["median_final_err_cm"]:.2f} cm)\n'
            f'  Blind Abl. : success={eval_blind["success_rate"]*100:.1f}%, '
            f'mean_err={eval_blind["mean_final_err_cm"]:.2f} cm\n'
            f'  Checkpoint : {ckpt_path}'
        )
    return metrics


def main() -> None:
    p = argparse.ArgumentParser(description='Train GPU-native 64x64 RGB-D Franka Vision RL policy')
    p.add_argument('--num-envs', type=int, default=128)
    p.add_argument('--updates', type=int, default=120)
    p.add_argument('--horizon', type=int, default=24)
    p.add_argument('--img-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=6e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--out', type=Path, default=DEFAULT_VISION_CKPT_PATH)
    p.add_argument('--metrics-out', type=Path, default=DEFAULT_VISION_METRICS_PATH)
    args = p.parse_args()
    train_franka_vision_rl(
        num_envs=args.num_envs,
        updates=args.updates,
        horizon=args.horizon,
        img_size=args.img_size,
        lr=args.lr,
        seed=args.seed,
        ckpt_path=args.out,
        metrics_path=args.metrics_out,
        verbose=True,
    )


if __name__ == '__main__':
    main()
