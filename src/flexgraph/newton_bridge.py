"""High-level PyTorch, PBR rendering, asset-import, and SysID bridges for FlexGraph-Newton v5."""
from __future__ import annotations

import copy
import csv
import dataclasses
import io
import json
import math
import re
from pathlib import Path
from typing import Any, Sequence
import zipfile

import numpy as np
import torch

from flexgraph.newton_rust import (
    RustNewtonV2BatchEnv,
    RustNewtonWorld,
    newton_kamino_vjp_rust,
    newton_sysid_fit_rust,
    newton_sysid_series_fit_rust,
    newton_vbd_cable_step_rust,
)

__all__ = [
    'NewtonGlRenderBridge',
    'NewtonKaminoFunction',
    'NewtonV2RLEnv',
    'asset_bundle_to_newton_model',
    'calibrate_strip_modulus_from_utm_csv',
    'fit_sysid_from_experimental_log',
    'load_asset_to_newton_model',
    'load_real_snake_aligned_trial',
    'newton_kamino_rollout_torch',
]


# ---------------------------------------------------------------------------
# Small FP64 quaternion helpers (xyzw matching fg-math & RigidFlexGraph)
# ---------------------------------------------------------------------------

def _q_normalize(q: Sequence[float] | np.ndarray) -> list[float]:
    arr = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(arr))
    if not math.isfinite(n) or n <= 1e-15:
        return [0.0, 0.0, 0.0, 1.0]
    return (arr / n).tolist()


def _q_conj(q: Sequence[float]) -> list[float]:
    return [-float(q[0]), -float(q[1]), -float(q[2]), float(q[3])]


def _q_mul(a: Sequence[float], b: Sequence[float]) -> list[float]:
    ax, ay, az, aw = (float(v) for v in a)
    bx, by, bz, bw = (float(v) for v in b)
    return _q_normalize([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def _q_rotate(q: Sequence[float], v: Sequence[float]) -> list[float]:
    qx, qy, qz, qw = _q_normalize(q)
    vx, vy, vz = (float(c) for c in v)
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return [
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    ]


def _q_to_mat(q: Sequence[float]) -> np.ndarray:
    x, y, z, w = _q_normalize(q)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _mat_to_q(R: np.ndarray) -> list[float]:
    m = np.asarray(R, dtype=np.float64).reshape(3, 3)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 1e-18)) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], 1e-18)) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], 1e-18)) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return _q_normalize([x, y, z, w])


def _quat_from_x_to(vec: np.ndarray) -> tuple[float, float, float, float]:
    """Minimal rotation mapping unit ``+X`` to ``vec`` (matching ``Quat::from_two_unit_vectors(EX, t)``)."""
    d = np.asarray(vec, dtype=np.float64)
    n = float(np.linalg.norm(d))
    if not math.isfinite(n) or n <= 1e-15:
        return (0.0, 0.0, 0.0, 1.0)
    u = d / n
    c = float(u[0])
    if c > 1.0 - 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    if c < -1.0 + 1e-12:
        return (0.0, 0.0, 1.0, 0.0)
    q = _q_normalize([0.0, -u[2], u[1], 1.0 + c])
    return (q[0], q[1], q[2], q[3])


def _quat_from_z_to(vec: np.ndarray) -> tuple[float, float, float, float]:
    d = np.asarray(vec, dtype=np.float64)
    n = float(np.linalg.norm(d))
    if not math.isfinite(n) or n <= 1e-15:
        return (0.0, 0.0, 0.0, 1.0)
    u = d / n
    c = float(u[2])
    if c > 1.0 - 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    if c < -1.0 + 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    q = _q_normalize([-u[1], u[0], 0.0, 1.0 + c])
    return (q[0], q[1], q[2], q[3])


def _make_unit_sphere_mesh(lat_segs: int = 8, lon_segs: int = 12) -> Any:
    from flexgraph.render.mesh_textures import TriangleMeshAsset

    verts: list[list[float]] = []
    uvs: list[list[float]] = []
    faces: list[list[int]] = []
    for iy in range(lat_segs + 1):
        v = iy / float(lat_segs)
        theta = v * math.pi
        st, ct = math.sin(theta), math.cos(theta)
        for ix in range(lon_segs + 1):
            u = ix / float(lon_segs)
            phi = u * 2.0 * math.pi
            verts.append([st * math.cos(phi), st * math.sin(phi), ct])
            uvs.append([u, v])
    stride = lon_segs + 1
    for iy in range(lat_segs):
        for ix in range(lon_segs):
            a = iy * stride + ix
            b = a + 1
            c = a + stride
            d = c + 1
            if iy > 0:
                faces.append([a, c, b])
            if iy < lat_segs - 1:
                faces.append([b, c, d])
    v_arr = np.asarray(verts, dtype=np.float32)
    return TriangleMeshAsset(
        name='newton_unit_sphere',
        vertices=v_arr,
        faces=np.asarray(faces, dtype=np.int32),
        normals=v_arr.copy(),
        uvs=np.asarray(uvs, dtype=np.float32),
    )


def _make_unit_cylinder_mesh(segs: int = 12) -> Any:
    """Closed unit-radius, half-height-1 cylinder aligned along local +Z."""
    from flexgraph.render.mesh_textures import TriangleMeshAsset

    verts: list[list[float]] = []
    faces: list[list[int]] = []
    for z in (-1.0, 1.0):
        for i in range(segs):
            ang = (2.0 * math.pi * i) / float(segs)
            verts.append([math.cos(ang), math.sin(ang), z])
    bot_ctr = len(verts)
    verts.append([0.0, 0.0, -1.0])
    top_ctr = len(verts)
    verts.append([0.0, 0.0, 1.0])

    for i in range(segs):
        nxt = (i + 1) % segs
        b0, b1 = i, nxt
        t0, t1 = segs + i, segs + nxt
        faces.append([b0, b1, t1])
        faces.append([b0, t1, t0])
        faces.append([bot_ctr, b1, b0])
        faces.append([top_ctr, t0, t1])
    return TriangleMeshAsset(
        name='newton_unit_cylinder',
        vertices=np.asarray(verts, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.int32),
    )


# ---------------------------------------------------------------------------
# 1. PyTorch PPO / EstNet-ready wrapper around RustNewtonV2BatchEnv
# ---------------------------------------------------------------------------

class NewtonV2RLEnv:
    """Batched SerpWorm V2 RL environment with causal observation history buffer."""

    def __init__(
        self,
        configs: list[dict[str, Any]],
        *,
        history_len: int = 24,
        v_cmd: float = 0.25,
        device: str | torch.device = 'cpu',
        lib_path: str | Path | None = None,
    ) -> None:
        if isinstance(history_len, bool) or int(history_len) <= 0:
            raise ValueError(f'history_len must be a positive integer, got {history_len!r}')
        self._batch = RustNewtonV2BatchEnv(configs, lib_path=lib_path)
        self.n_envs = len(configs)
        self.history_len = int(history_len)
        self.obs_dim = 71
        self.action_dim = 17
        self._last_v_cmd = float(v_cmd)
        self.device = torch.device(device)
        self._obs_hist = torch.zeros(
            (self.n_envs, self.history_len, self.obs_dim),
            dtype=torch.float32,
            device=self.device,
        )

    @property
    def batch(self) -> RustNewtonV2BatchEnv:
        return self._batch

    @property
    def closed(self) -> bool:
        return self._batch.closed

    def dims(self, env_idx: int = 0) -> tuple[int, int, int, int]:
        return self._batch.dims(env_idx)

    def reset(
        self,
        env_ids: Sequence[int] | np.ndarray | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reset selected environments (or all if ``None``) and return ``(N, H, 71)`` history."""
        if env_ids is None:
            self._batch.reset(None)
            obs0 = self._batch.get_obs(v_cmd=self._last_v_cmd)
            obs0_t = torch.as_tensor(obs0, dtype=torch.float32, device=self.device)
            self._obs_hist = obs0_t.unsqueeze(1).expand(-1, self.history_len, -1).contiguous()
            return self._obs_hist.clone()

        if torch.is_tensor(env_ids):
            raw = env_ids.detach().cpu().numpy()
        else:
            raw = np.asarray(env_ids)
        if raw.dtype == bool:
            if raw.shape != (self.n_envs,):
                raise ValueError(
                    f'bool env_ids mask must have shape ({self.n_envs},), got {raw.shape}'
                )
            mask = np.ascontiguousarray(raw, dtype=bool)
        else:
            ids = np.asarray(raw, dtype=np.int64).reshape(-1)
            mask = np.zeros((self.n_envs,), dtype=bool)
            if ids.size > 0:
                if int(ids.min()) < 0 or int(ids.max()) >= self.n_envs:
                    raise IndexError(f'env_ids out of range [0, {self.n_envs})')
                mask[ids] = True

        self._batch.reset(mask)
        if np.any(mask):
            obs0 = self._batch.get_obs(v_cmd=self._last_v_cmd)
            obs0_t = torch.as_tensor(obs0, dtype=torch.float32, device=self.device)
            mask_t = torch.as_tensor(mask, dtype=torch.bool, device=self.device)
            self._obs_hist[mask_t] = obs0_t[mask_t].unsqueeze(1).expand(-1, self.history_len, -1)
        return self._obs_hist.clone()

    def step(
        self,
        actions: torch.Tensor | np.ndarray,
        *,
        dt: float = 0.004,
        v_cmd: float = 0.25,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Advance all environments and auto-reset done lanes (preserving ``terminal_obs``)."""
        self._last_v_cmd = float(v_cmd)
        if torch.is_tensor(actions):
            act_np = np.ascontiguousarray(
                actions.detach().cpu().numpy(), dtype=np.float64
            )
        else:
            act_np = np.ascontiguousarray(actions, dtype=np.float64)

        obs_np, rew_np, done_np, tele_np = self._batch.step_raw(
            act_np, dt=dt, v_cmd=self._last_v_cmd, return_telemetry=True
        )
        obs_frame = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
        rewards = torch.as_tensor(rew_np, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(done_np, dtype=torch.bool, device=self.device)
        telemetry = torch.as_tensor(tele_np, dtype=torch.float64, device=self.device)

        self._obs_hist = torch.roll(self._obs_hist, shifts=-1, dims=1)
        self._obs_hist[:, -1, :] = obs_frame

        terminal_obs: torch.Tensor | None = None
        terminal_env_ids = np.flatnonzero(done_np)
        if terminal_env_ids.size > 0:
            terminal_obs = self._obs_hist[dones].clone()
            self._batch.reset(done_np)
            obs_reset = self._batch.get_obs(v_cmd=self._last_v_cmd)
            obs_reset_t = torch.as_tensor(obs_reset, dtype=torch.float32, device=self.device)
            self._obs_hist[dones] = (
                obs_reset_t[dones].unsqueeze(1).expand(-1, self.history_len, -1)
            )

        info: dict[str, Any] = {
            'telemetry': telemetry,
            'obs_frame': obs_frame,
            'terminal_obs': terminal_obs,
            'terminal_env_ids': terminal_env_ids,
        }
        return self._obs_hist.clone(), rewards, dones, info

    def get_lidar_batch(self, out_len: int = 96) -> torch.Tensor:
        """Return batched forward LiDAR heightmaps as ``(N, 12, 8)`` float32 tensor."""
        frames = [self._batch.get_lidar(i, out_len=out_len) for i in range(self.n_envs)]
        return torch.as_tensor(
            np.stack(frames, axis=0), dtype=torch.float32, device=self.device
        )

    def get_render_state(self, env_idx: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Copy live ``(body_poses, cable_pos, particle_pos)`` for ``env_idx``."""
        return self._batch.get_render_state(env_idx)

    def close(self) -> None:
        self._batch.close()

    def __enter__(self) -> NewtonV2RLEnv:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        del exc_type, exc, tb
        self.close()


# ---------------------------------------------------------------------------
# 2. Live PBR render bridge (RustNewtonWorld / RustNewtonV2BatchEnv -> GlPbrCamera)
# ---------------------------------------------------------------------------

def _extract_render_state(
    source: Any, env_idx: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if isinstance(source, RustNewtonWorld):
        return (
            source.body_poses_view.copy(),
            source.cable_pos_view.copy(),
            source.particle_pos_view.copy(),
        )
    if isinstance(source, (RustNewtonV2BatchEnv, NewtonV2RLEnv)):
        return source.get_render_state(env_idx)
    raise TypeError(
        'source must be RustNewtonWorld, RustNewtonV2BatchEnv, or NewtonV2RLEnv, '
        f'got {type(source).__name__}'
    )


class NewtonGlRenderBridge:
    """Converts live Newton v5 state buffers into ``MeshVisualSpec`` / ``ParticleCloudVisualSpec``."""

    def __init__(self) -> None:
        self._unit_box_mesh: Any | None = None
        self._unit_sphere_mesh: Any | None = None
        self._unit_cyl_mesh: Any | None = None
        self._cable_edges_active: list[tuple[int, int]] = []
        self._n_rigid_bodies: int = 0

    def _ensure_meshes(self) -> tuple[Any, Any, Any]:
        if self._unit_box_mesh is None:
            from flexgraph.render.mesh_textures import make_beveled_box_mesh

            self._unit_box_mesh = make_beveled_box_mesh(
                (1.0, 1.0, 1.0), bevel=0.06, segments=1, name='newton_unit_box'
            )
            self._unit_sphere_mesh = _make_unit_sphere_mesh()
            self._unit_cyl_mesh = _make_unit_cylinder_mesh()
        return self._unit_box_mesh, self._unit_sphere_mesh, self._unit_cyl_mesh

    def _append_body_shape_visual(
        self,
        mesh_specs: list[Any],
        bi: int,
        entry: dict[str, Any],
        unit_box: Any,
        unit_sphere: Any,
        unit_cyl: Any,
        b_mat: Any,
        seg_id: int,
        suffix: str = '',
    ) -> None:
        from flexgraph.render.pbr_camera_gpu import MeshVisualSpec

        if 'shape' in entry and isinstance(entry['shape'], dict):
            shape = entry['shape']
            lp = entry.get('local_pose') or {}
            l_pos = tuple(float(v) for v in lp.get('pos', (0.0, 0.0, 0.0)))
            l_quat = tuple(_q_normalize(lp.get('rot', (0.0, 0.0, 0.0, 1.0))))
        else:
            shape = entry
            l_pos = (0.0, 0.0, 0.0)
            l_quat = (0.0, 0.0, 0.0, 1.0)
        if 'Plane' in shape:
            return
        if 'Box' in shape:
            he = tuple(float(v) for v in shape['Box']['half_extents'])
            mesh_specs.append(
                MeshVisualSpec.for_body(
                    bi, unit_box, b_mat, local_pos=l_pos, local_quat=l_quat,
                    scale=he, seg_id=seg_id, name=f'body_{bi}{suffix}_box',
                )
            )
        elif 'Sphere' in shape:
            rad = float(shape['Sphere']['radius'])
            mesh_specs.append(
                MeshVisualSpec.for_body(
                    bi, unit_sphere, b_mat, local_pos=l_pos, local_quat=l_quat,
                    scale=rad, seg_id=seg_id, name=f'body_{bi}{suffix}_sphere',
                )
            )
        elif 'Capsule' in shape:
            rad = float(shape['Capsule']['radius'])
            hh = float(shape['Capsule']['half_height'])
            mesh_specs.append(
                MeshVisualSpec.for_body(
                    bi, unit_cyl, b_mat, local_pos=l_pos, local_quat=l_quat,
                    scale=(rad, rad, max(hh + rad, 1e-4)),
                    seg_id=seg_id, name=f'body_{bi}{suffix}_capsule',
                )
            )
        elif 'Cylinder' in shape:
            rad = float(shape['Cylinder']['radius'])
            hh = float(shape['Cylinder']['half_height'])
            mesh_specs.append(
                MeshVisualSpec.for_body(
                    bi, unit_cyl, b_mat, local_pos=l_pos, local_quat=l_quat,
                    scale=(rad, rad, max(hh, 1e-4)),
                    seg_id=seg_id, name=f'body_{bi}{suffix}_cylinder',
                )
            )
        else:
            mesh_specs.append(
                MeshVisualSpec.for_body(
                    bi, unit_box, b_mat, local_pos=l_pos, local_quat=l_quat,
                    scale=(0.03, 0.03, 0.02),
                    seg_id=seg_id, name=f'body_{bi}{suffix}',
                )
            )

    def build_visuals(
        self,
        source: RustNewtonWorld | RustNewtonV2BatchEnv | NewtonV2RLEnv,
        *,
        env_idx: int = 0,
        body_shapes: Sequence[dict[str, Any]] | None = None,
        body_material: Any | None = None,
        cable_material: Any | None = None,
        cable_radius: float = 0.004,
        cable_edges: Sequence[tuple[int, int]] | None = None,
        max_auto_edge_len: float = 0.5,
        particle_material: Any | None = None,
        particle_radius: float = 0.010,
        particle_grid_dims: tuple[int, int, int] = (32, 32, 12),
        seg_id_base: int = 1,
    ) -> tuple[list[Any], Any | None, np.ndarray, np.ndarray, np.ndarray]:
        """Extract live state and build ``(mesh_specs, particle_spec, poses, cable_pos, particle_pos)``."""
        from flexgraph.render.pbr_camera_gpu import (
            MeshVisualSpec,
            PBR_PALETTE,
            ParticleCloudVisualSpec,
        )

        unit_box, unit_sphere, unit_cyl = self._ensure_meshes()
        poses, cable_pos, particle_pos = _extract_render_state(source, env_idx=env_idx)

        b_mat = PBR_PALETTE['plate_blue'] if body_material is None else body_material
        c_mat = PBR_PALETTE['spring_steel'] if cable_material is None else cable_material
        p_mat = PBR_PALETTE['amber'] if particle_material is None else particle_material

        mesh_specs: list[Any] = []
        n_bodies = int(poses.shape[0])
        self._n_rigid_bodies = n_bodies

        has_body_id = bool(
            body_shapes
            and any(isinstance(e, dict) and 'body_id' in e for e in body_shapes)
        )
        if has_body_id and body_shapes is not None:
            entries_by_body: dict[int, list[dict[str, Any]]] = {}
            for entry in body_shapes:
                if isinstance(entry, dict) and 'body_id' in entry:
                    bid = int(entry['body_id'])
                    if 0 <= bid < n_bodies:
                        entries_by_body.setdefault(bid, []).append(entry)
            for bi in range(n_bodies):
                b_entries = entries_by_body.get(bi)
                if b_entries:
                    for ci, entry in enumerate(b_entries):
                        self._append_body_shape_visual(
                            mesh_specs, bi, entry, unit_box, unit_sphere, unit_cyl,
                            b_mat, seg_id_base + bi, suffix=f'_c{ci}' if len(b_entries) > 1 else '',
                        )
                else:
                    mesh_specs.append(
                        MeshVisualSpec.for_body(
                            bi, unit_box, b_mat, scale=(0.03, 0.03, 0.02),
                            seg_id=seg_id_base + bi, name=f'body_{bi}',
                        )
                    )
        else:
            for bi in range(n_bodies):
                if body_shapes is not None and bi < len(body_shapes) and body_shapes[bi] is not None:
                    self._append_body_shape_visual(
                        mesh_specs, bi, body_shapes[bi], unit_box, unit_sphere, unit_cyl,
                        b_mat, seg_id_base + bi,
                    )
                else:
                    mesh_specs.append(
                        MeshVisualSpec.for_body(
                            bi, unit_box, b_mat, scale=(0.03, 0.03, 0.02),
                            seg_id=seg_id_base + bi, name=f'body_{bi}',
                        )
                    )

        n_cv = int(cable_pos.shape[0])
        active_edges: list[tuple[int, int]] = []
        if n_cv >= 2:
            if cable_edges is not None:
                pairs: list[tuple[int, int]] = [(int(a), int(b)) for a, b in cable_edges]
                thresh = float('inf')
            else:
                pairs = [(i, i + 1) for i in range(n_cv - 1)]
                seg_lens: list[float] = []
                for i0, i1 in pairs:
                    d = float(np.linalg.norm(
                        np.asarray(cable_pos[i1], dtype=np.float64)
                        - np.asarray(cable_pos[i0], dtype=np.float64)
                    ))
                    if math.isfinite(d) and d > 1e-6:
                        seg_lens.append(d)
                med = float(np.median(seg_lens)) if seg_lens else 0.0
                thresh = min(float(max_auto_edge_len), 2.5 * med) if med > 1e-6 else float(max_auto_edge_len)
            for i0, i1 in pairs:
                if not (0 <= i0 < n_cv and 0 <= i1 < n_cv):
                    continue
                p0 = np.asarray(cable_pos[i0], dtype=np.float64)
                p1 = np.asarray(cable_pos[i1], dtype=np.float64)
                diff = p1 - p0
                seg_len = float(np.linalg.norm(diff))
                if not math.isfinite(seg_len) or seg_len <= 1e-6:
                    continue
                if cable_edges is None and seg_len > thresh:
                    continue
                e_idx = len(active_edges)
                active_edges.append((i0, i1))
                mesh_specs.append(
                    MeshVisualSpec.for_body(
                        n_bodies + e_idx,
                        unit_cyl,
                        c_mat,
                        scale=(float(cable_radius), float(cable_radius), 0.5 * seg_len),
                        seg_id=500 + e_idx,
                        name=f'cable_seg_{e_idx}',
                    )
                )
        self._cable_edges_active = active_edges

        n_p = int(particle_pos.shape[0])
        particle_spec: Any | None = None
        if n_p > 0:
            pad = 3.0 * float(particle_radius)
            lo = np.min(particle_pos, axis=0) - pad
            hi = np.max(particle_pos, axis=0) + pad
            particle_spec = ParticleCloudVisualSpec(
                max_particles=n_p,
                radius=float(particle_radius),
                material=p_mat,
                grid_min=(float(lo[0]), float(lo[1]), float(lo[2])),
                grid_max=(float(hi[0]), float(hi[1]), float(hi[2])),
                grid_dims=particle_grid_dims,
                seg_id=3000,
                name='mpm_particles',
            )

        return mesh_specs, particle_spec, poses, cable_pos, particle_pos

    def _compute_cable_poses(self, cable_pos: np.ndarray) -> np.ndarray:
        n_cv = int(cable_pos.shape[0])
        out = np.zeros((len(self._cable_edges_active), 7), dtype=np.float64)
        out[:, 6] = 1.0
        for e_idx, (i0, i1) in enumerate(self._cable_edges_active):
            if 0 <= i0 < n_cv and 0 <= i1 < n_cv:
                p0 = np.asarray(cable_pos[i0], dtype=np.float64)
                p1 = np.asarray(cable_pos[i1], dtype=np.float64)
                diff = p1 - p0
                seg_len = float(np.linalg.norm(diff))
                out[e_idx, :3] = 0.5 * (p0 + p1)
                if math.isfinite(seg_len) and seg_len > 1e-6:
                    out[e_idx, 3:7] = _quat_from_z_to(diff / seg_len)
        return out

    def render_frame(
        self,
        camera: Any,
        source: RustNewtonWorld | RustNewtonV2BatchEnv | NewtonV2RLEnv,
        *,
        env_idx: int = 0,
        cam_pose: torch.Tensor | np.ndarray | None = None,
        readback: str = 'full',
    ) -> Any:
        """Render the current live Newton v5 state (including dynamic cable segments)."""
        from flexgraph.render.pbr_camera_gpu import orbit_pose

        poses, cable_pos, particle_pos = _extract_render_state(source, env_idx=env_idx)
        dev = getattr(camera, 'device', torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
        all_poses = poses
        if self._cable_edges_active and cable_pos.shape[0] >= 2:
            cable_poses = self._compute_cable_poses(cable_pos)
            all_poses = (
                np.vstack([poses, cable_poses]) if poses.shape[0] > 0 else cable_poses
            )
        body_x: torch.Tensor | None = None
        if all_poses.shape[0] > 0:
            body_x = torch.as_tensor(
                np.ascontiguousarray(all_poses, dtype=np.float32), device=dev
            )[None]

        pt_t: torch.Tensor | None = None
        if particle_pos.shape[0] > 0 and getattr(camera, 'particle_visual', None) is not None:
            pt_t = torch.as_tensor(
                np.ascontiguousarray(particle_pos, dtype=np.float32), device=dev
            )[None]

        if cam_pose is None:
            if poses.shape[0] > 0:
                center = np.mean(poses[:, :3], axis=0)
            elif cable_pos.shape[0] > 0:
                center = np.mean(cable_pos, axis=0)
            elif particle_pos.shape[0] > 0:
                center = np.mean(particle_pos, axis=0)
            else:
                center = np.zeros(3, dtype=np.float64)
            cam_pose_t = orbit_pose(center.tolist(), distance=0.9, yaw=0.75, pitch=0.45, device=dev)
        else:
            cam_pose_t = torch.as_tensor(cam_pose, dtype=torch.float32, device=dev)
            if cam_pose_t.ndim == 1:
                cam_pose_t = cam_pose_t[None]

        return camera.render(body_x, cam_pose_t, particle_pos=pt_t, readback=readback)


# ---------------------------------------------------------------------------
# 3. URDF / MJCF / OpenUSD (.usda) -> NewtonModel conversion
# ---------------------------------------------------------------------------

def _joint_type_to_newton(joint_type: str) -> str | None:
    jt = str(joint_type).strip().lower()
    if jt in ('revolute', 'connector_revolute', 'continuous'):
        return 'Revolute'
    if jt == 'prismatic':
        return 'Prismatic'
    if jt in ('spherical', 'ball'):
        return 'Spherical'
    if jt in ('weld', 'fixed'):
        return 'Fixed'
    if jt == 'distance':
        return 'Distance'
    return None


def asset_bundle_to_newton_model(
    bundle: Any,
    *,
    gravity: Sequence[float] | None = None,
    add_ground_plane: bool = True,
    default_mu: float = 0.6,
    default_restitution: float = 0.0,
) -> dict[str, Any]:
    """Convert a FlexGraph ``AssetBundle`` or ``RigidFlexGraph`` into a validated ``NewtonModel`` dict."""
    graph = getattr(bundle, 'graph', bundle)
    equalities = list(getattr(bundle, 'equalities', ()))
    g_vec = tuple(float(v) for v in (graph.gravity if gravity is None else gravity))

    materials: list[dict[str, Any]] = []
    mat_cache: dict[tuple[float, float], int] = {}

    def get_mat(mu: float, rest: float) -> int:
        mu_f = max(0.0, float(mu))
        rest_f = min(1.0, max(0.0, float(rest)))
        key = (round(mu_f, 6), round(rest_f, 6))
        if key not in mat_cache:
            mat_cache[key] = len(materials)
            materials.append({
                'mu_fwd': mu_f,
                'mu_lat': mu_f,
                'mu_torsion': 0.01,
                'restitution': rest_f,
                'solref': [0.02, 1.0],
                'solimp': [0.9, 0.95, 0.001, 0.5, 2.0],
            })
        return mat_cache[key]

    default_mat_id = get_mat(default_mu, default_restitution)

    bodies: list[dict[str, Any]] = []
    colliders: list[dict[str, Any]] = []
    joints: list[dict[str, Any]] = []
    exclude_pairs: set[tuple[int, int]] = set()

    body_offset = 0
    if add_ground_plane:
        body_offset = 1
        bodies.append({
            'world_id': 0,
            'name': '__ground__',
            'mass': 0.0,
            'i_body': [0.0, 0.0, 0.0],
            'initial_pose': {'pos': [0.0, 0.0, 0.0], 'rot': [0.0, 0.0, 0.0, 1.0]},
            'initial_vel': [0.0] * 6,
            'is_static': True,
            'linear_damping': 0.0,
            'angular_damping': 0.0,
        })
        colliders.append({
            'body_id': 0,
            'world_id': 0,
            'shape': {'Plane': {'normal': [0.0, 0.0, 1.0], 'offset': 0.0}},
            'local_pose': {'pos': [0.0, 0.0, 0.0], 'rot': [0.0, 0.0, 0.0, 1.0]},
            'filter': {'contype': 1, 'conaffinity': 1, 'group': 0},
            'material_id': default_mat_id,
            'is_static': True,
            'margin': 0.0,
        })

    body_quats_orig: list[list[float]] = []
    body_quats: list[list[float]] = []
    body_com_local: list[np.ndarray] = []
    body_rp: list[np.ndarray] = []
    body_qp: list[list[float]] = []
    for b in graph.bodies:
        p_w = np.asarray(b.rest_pose_7d[:3], dtype=np.float64)
        q_w = _q_normalize(b.rest_pose_7d[3:7])
        com_l = np.asarray(getattr(b, 'com_local', (0.0, 0.0, 0.0)), dtype=np.float64).reshape(3)
        imat = getattr(b, 'inertia_mat3', None)
        if b.fixed:
            mass = 0.0
            i_body = [0.0, 0.0, 0.0]
            R_p = np.eye(3, dtype=np.float64)
            q_p = [0.0, 0.0, 0.0, 1.0]
            p_com = p_w + np.asarray(_q_rotate(q_w, com_l.tolist()), dtype=np.float64)
            q_com = q_w
        else:
            mass = max(float(b.mass_kg), 1e-4)
            if imat is not None and len(imat) == 9:
                i3 = np.asarray(imat, dtype=np.float64).reshape(3, 3)
                i3 = 0.5 * (i3 + i3.T)
                eigvals, eigvecs = np.linalg.eigh(i3)
                if float(np.linalg.det(eigvecs)) < 0.0:
                    eigvecs[:, 2] *= -1.0
                R_p = eigvecs
                q_p = _mat_to_q(R_p)
                i_body = [max(float(v), 1e-7) for v in eigvals.tolist()]
            else:
                R_p = np.eye(3, dtype=np.float64)
                q_p = [0.0, 0.0, 0.0, 1.0]
                i_body = [max(float(v), 1e-7) for v in b.inertia_diag]
            p_com = p_w + np.asarray(_q_rotate(q_w, com_l.tolist()), dtype=np.float64)
            q_com = _q_mul(q_w, q_p)
        body_quats_orig.append(q_w)
        body_quats.append(q_com)
        body_com_local.append(com_l)
        body_rp.append(R_p)
        body_qp.append(q_p)
        damping = max(0.0, float(getattr(b, 'rayleigh_alpha', 0.0)))
        bodies.append({
            'world_id': 0,
            'name': str(b.name),
            'mass': mass,
            'i_body': i_body,
            'initial_pose': {'pos': p_com.tolist(), 'rot': q_com},
            'initial_vel': [0.0] * 6,
            'is_static': bool(b.fixed),
            'linear_damping': damping,
            'angular_damping': damping,
        })

    def _to_principal_pt(body_idx: int, pt: Sequence[float]) -> list[float]:
        raw = body_idx - body_offset
        v = np.asarray(pt, dtype=np.float64).reshape(3)
        if raw < 0:
            return v.tolist()
        return (body_rp[raw].T @ (v - body_com_local[raw])).tolist()

    def _to_principal_dir(body_idx: int, vec: Sequence[float]) -> list[float]:
        raw = body_idx - body_offset
        v = np.asarray(vec, dtype=np.float64).reshape(3)
        if raw < 0:
            return v.tolist()
        return (body_rp[raw].T @ v).tolist()

    def _to_principal_rot(body_idx: int, q: Sequence[float]) -> list[float]:
        raw = body_idx - body_offset
        qn = _q_normalize(q)
        if raw < 0:
            return qn
        return _q_mul(_q_conj(body_qp[raw]), qn)

    def _add_joint(
        name: str,
        kind: str,
        ba_idx: int,
        bb_idx: int | None,
        anchor_a: Sequence[float],
        anchor_b: Sequence[float],
        axis_a: Sequence[float],
        *,
        rel_pose_quat: Sequence[float] | None = None,
        limit_lower: float | None = None,
        limit_upper: float | None = None,
        motor_kp: float = 0.0,
        motor_kd: float = 0.0,
        motor_max_force: float = 0.0,
        target_distance: float = 0.0,
        erp: float = 0.2,
        cfm: float = 0.0,
    ) -> None:
        if bb_idx is not None and ba_idx == bb_idx:
            return
        ax_a_arr = np.asarray(axis_a, dtype=np.float64)
        ax_n = float(np.linalg.norm(ax_a_arr))
        ax_a_orig = (ax_a_arr / ax_n).tolist() if ax_n > 1e-12 else [0.0, 0.0, 1.0]

        q_a_orig = (
            [0.0, 0.0, 0.0, 1.0]
            if ba_idx < body_offset
            else body_quats_orig[ba_idx - body_offset]
        )
        if bb_idx is None or bb_idx < body_offset:
            q_b_orig = [0.0, 0.0, 0.0, 1.0]
            q_b_com = [0.0, 0.0, 0.0, 1.0]
        else:
            q_b_orig = body_quats_orig[bb_idx - body_offset]
            q_b_com = body_quats[bb_idx - body_offset]

        q_rel = (
            _q_normalize(rel_pose_quat)
            if rel_pose_quat is not None
            else _q_mul(_q_conj(q_a_orig), q_b_orig)
        )
        local_rot_a = _to_principal_rot(ba_idx, q_rel)
        local_rot_b = _to_principal_rot(bb_idx, [0.0, 0.0, 0.0, 1.0]) if bb_idx is not None else [0.0, 0.0, 0.0, 1.0]

        ax_world = _q_rotate(q_a_orig, ax_a_orig)
        local_axis_a = _to_principal_dir(ba_idx, ax_a_orig)
        local_axis_b = _q_rotate(_q_conj(q_b_com), ax_world)
        anc_a_p = _to_principal_pt(ba_idx, anchor_a)
        anc_b_p = _to_principal_pt(bb_idx, anchor_b) if bb_idx is not None else [float(v) for v in anchor_b]

        joints.append({
            'world_id': 0,
            'name': str(name),
            'kind': kind,
            'body_a': int(ba_idx),
            'body_b': None if bb_idx is None else int(bb_idx),
            'local_anchor_a': anc_a_p,
            'local_anchor_b': anc_b_p,
            'local_axis_a': local_axis_a,
            'local_axis_b': local_axis_b,
            'local_rot_a': local_rot_a,
            'local_rot_b': local_rot_b,
            'target_distance': max(0.0, float(target_distance)),
            'limit_lower': None if limit_lower is None else float(limit_lower),
            'limit_upper': None if limit_upper is None else float(limit_upper),
            'motor_kp': max(0.0, float(motor_kp)),
            'motor_kd': max(0.0, float(motor_kd)),
            'motor_max_force': max(0.0, float(motor_max_force)),
            'erp': max(0.0, float(erp)),
            'cfm': max(0.0, float(cfm)),
        })
        if bb_idx is not None:
            pair = (ba_idx, bb_idx) if ba_idx <= bb_idx else (bb_idx, ba_idx)
            exclude_pairs.add(pair)

    for j in graph.joints:
        kind = _joint_type_to_newton(j.joint_type)
        if kind is None:
            continue
        ba = int(j.body_a) + body_offset
        bb = None if int(j.body_b) < 0 else int(j.body_b) + body_offset
        lo = j.limits[0] if j.limits is not None else None
        hi = j.limits[1] if j.limits is not None else None
        _add_joint(
            j.name,
            kind,
            ba,
            bb,
            j.anchor_a,
            j.anchor_b,
            j.axis_local,
            rel_pose_quat=getattr(j, 'rel_pose_quat', None),
            limit_lower=lo,
            limit_upper=hi,
            motor_kp=j.kp,
            motor_kd=j.kd,
            motor_max_force=j.tau_max,
            target_distance=getattr(j, 'stop_gap_m', 0.0) if kind == 'Distance' else 0.0,
        )

    for eq in equalities:
        ekind = str(getattr(eq, 'kind', '')).lower()
        eq_map = {'connect': 'Spherical', 'weld': 'Fixed', 'distance': 'Distance'}
        nkind = eq_map.get(ekind)
        if nkind is None:
            continue
        ba_raw = int(getattr(eq, 'body_a', -1))
        bb_raw = int(getattr(eq, 'body_b', -1))
        if ba_raw < 0 and bb_raw < 0:
            continue
        anc_a = getattr(eq, 'anchor_a', (0.0, 0.0, 0.0))
        anc_b = getattr(eq, 'anchor_b', (0.0, 0.0, 0.0))
        rel_q = getattr(eq, 'rel_quat_xyzw', None) if nkind == 'Fixed' else None
        if ba_raw < 0:
            if add_ground_plane:
                ba = 0
                bb: int | None = bb_raw + body_offset
            else:
                # Kamino anchors to world via body_b=None; swap A <-> B cleanly.
                ba = bb_raw + body_offset
                bb = None
                anc_a, anc_b = anc_b, anc_a
                if rel_q is not None:
                    rel_q = _q_conj(rel_q)
        else:
            ba = ba_raw + body_offset
            bb = (0 if add_ground_plane else None) if bb_raw < 0 else (bb_raw + body_offset)
        _add_joint(
            getattr(eq, 'name', '') or f'eq_{ekind}',
            nkind,
            ba,
            bb,
            anc_a,
            anc_b,
            (0.0, 0.0, 1.0),
            rel_pose_quat=rel_q,
            target_distance=float(getattr(eq, 'distance', 0.0)),
            erp=float(getattr(eq, 'erp', 0.2)),
            cfm=float(getattr(eq, 'cfm', 0.0)),
        )

    cap_meta = list(graph.metadata.get('capsule_colliders', ()))
    mat_by_name: dict[str, int] = {}
    for c in cap_meta:
        cname = str(c.get('name', ''))
        mid = get_mat(c.get('mu', default_mu), c.get('restitution', default_restitution))
        if cname:
            mat_by_name[cname] = mid

    mc_names: set[str] = set()
    mc_geom_by_body: dict[int, list[tuple[str, np.ndarray, float, float]]] = {}
    for mc in getattr(graph, 'mesh_colliders', ()):
        bi_raw = int(mc.body_id)
        bi = bi_raw + body_offset
        mc_name = str(mc.name)
        mc_names.add(mc_name)
        gtype = str(mc.geom_type).lower()
        dims = tuple(float(v) for v in mc.dims)
        if gtype == 'sphere':
            shape: dict[str, Any] = {'Sphere': {'radius': max(dims[0], 1e-4)}}
            g_rad, g_hh = max(dims[0], 1e-4), 0.0
        elif gtype == 'box' and len(dims) >= 3:
            shape = {'Box': {'half_extents': [max(d, 1e-4) for d in dims[:3]]}}
            g_rad, g_hh = min(max(d, 1e-4) for d in dims[:3]), max(max(d, 1e-4) for d in dims[:3])
        elif gtype == 'capsule' and len(dims) >= 2:
            shape = {'Capsule': {'radius': max(dims[0], 1e-4), 'half_height': max(dims[1], 0.0)}}
            g_rad, g_hh = max(dims[0], 1e-4), max(dims[1], 0.0)
        elif gtype == 'cylinder' and len(dims) >= 2:
            shape = {'Cylinder': {'radius': max(dims[0], 1e-4), 'half_height': max(dims[1], 1e-4)}}
            g_rad, g_hh = max(dims[0], 1e-4), max(dims[1], 1e-4)
        else:
            continue
        stripped = re.sub(r'_mc(?:_\d+)?$', '', mc_name)
        b_name = str(graph.bodies[bi_raw].name) if 0 <= bi_raw < len(graph.bodies) else ''
        mid = mat_by_name.get(mc_name, mat_by_name.get(stripped, mat_by_name.get(b_name, default_mat_id)))
        lp_pos_orig = np.asarray(mc.local_pose_7d[:3], dtype=np.float64)
        lp_rot_orig = _q_normalize(mc.local_pose_7d[3:7])
        mc_geom_by_body.setdefault(bi_raw, []).append((gtype, lp_pos_orig, g_rad, g_hh))
        lp_pos = _to_principal_pt(bi, lp_pos_orig)
        lp_rot = _to_principal_rot(bi, lp_rot_orig)
        colliders.append({
            'body_id': bi,
            'world_id': 0,
            'shape': shape,
            'local_pose': {'pos': lp_pos, 'rot': lp_rot},
            'filter': {'contype': 1, 'conaffinity': 1, 'group': 0},
            'material_id': mid,
            'is_static': bool(bodies[bi]['is_static']),
            'margin': 0.0,
        })

    for c in cap_meta:
        cname = str(c.get('name', ''))
        if cname in mc_names or f'{cname}_mc' in mc_names:
            continue
        bi_raw = int(c['body_id'])
        bi = bi_raw + body_offset
        pa = np.asarray(c['p_a'], dtype=np.float64)
        pb = np.asarray(c.get('p_b', c['p_a']), dtype=np.float64)
        rad = max(float(c['radius_m']), 1e-4)
        mid = get_mat(c.get('mu', default_mu), c.get('restitution', default_restitution))
        diff = pb - pa
        seg_len = float(np.linalg.norm(diff))
        center_orig = 0.5 * (pa + pb)
        hh_orig = 0.5 * seg_len
        is_dup = False
        for gtype, m_pos, m_rad, m_hh in mc_geom_by_body.get(bi_raw, ()):
            if float(np.linalg.norm(center_orig - m_pos)) > 1e-4:
                continue
            if abs(rad - m_rad) <= 1e-4 and (
                (seg_len <= 1e-12 and gtype == 'sphere')
                or (seg_len > 1e-12 and gtype in ('capsule', 'cylinder', 'box') and abs(hh_orig - m_hh) <= 1e-4)
                or (seg_len > 1e-12 and gtype == 'box')
            ):
                is_dup = True
                break
        if is_dup:
            continue
        if seg_len <= 1e-12:
            colliders.append({
                'body_id': bi,
                'world_id': 0,
                'shape': {'Sphere': {'radius': rad}},
                'local_pose': {
                    'pos': _to_principal_pt(bi, pa),
                    'rot': _to_principal_rot(bi, [0.0, 0.0, 0.0, 1.0]),
                },
                'filter': {'contype': 1, 'conaffinity': 1, 'group': 0},
                'material_id': mid,
                'is_static': bool(bodies[bi]['is_static']),
                'margin': 0.0,
            })
        else:
            q_cap = list(_quat_from_z_to(diff / seg_len))
            colliders.append({
                'body_id': bi,
                'world_id': 0,
                'shape': {'Capsule': {'radius': rad, 'half_height': hh_orig}},
                'local_pose': {
                    'pos': _to_principal_pt(bi, center_orig),
                    'rot': _to_principal_rot(bi, q_cap),
                },
                'filter': {'contype': 1, 'conaffinity': 1, 'group': 0},
                'material_id': mid,
                'is_static': bool(bodies[bi]['is_static']),
                'margin': 0.0,
            })

    return {
        'world_gravity': [list(g_vec)],
        'world_body_ranges': [[0, len(bodies)]],
        'world_joint_ranges': [[0, len(joints)]],
        'world_collider_ranges': [[0, len(colliders)]],
        'world_cable_ranges': [[0, 0]],
        'world_mpm_ranges': [[0, 0]],
        'materials': materials,
        'colliders': colliders,
        'sdf_terrains': [],
        'exclude_pairs': [list(pair) for pair in sorted(exclude_pairs)],
        'pair_overrides': [],
        'bodies': bodies,
        'joints': joints,
        'cables': [],
        'mpm_clouds': [],
        'cable_vertex_offsets': [0],
        'cable_edge_offsets': [0],
        'total_cable_vertices': 0,
        'total_cable_edges': 0,
        'mpm_particle_offsets': [0],
        'total_mpm_particles': 0,
        'particle_init_pos': [],
        'particle_mass': [],
        'particle_vol': [],
        'particle_cloud_id': [],
        'particle_world_id': [],
        'cable_init_pos': [],
        'cable_vertex_mass': [],
        'cable_vertex_radius': [],
        'cable_vertex_pinned': [],
        'cable_edge_rest_len': [],
        'cable_edge_pairs': [],
        'cable_rest_curvature': [],
    }


def load_asset_to_newton_model(
    path: str | Path,
    *,
    fixed_base: bool | None = None,
    gravity: Sequence[float] | None = None,
    add_ground_plane: bool = True,
    default_mu: float = 0.6,
    default_restitution: float = 0.0,
) -> dict[str, Any]:
    """Import a ``.urdf``, ``.xml``/``.mjcf``, or ``.usda``/``.usd`` file into a ``NewtonModel`` dict."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == '.urdf':
        from flexgraph.assets_zoo.importers import load_industrial_urdf

        bundle = load_industrial_urdf(p, fixed_base=fixed_base)
    elif ext in ('.xml', '.mjcf'):
        from flexgraph.assets_zoo.importers import load_industrial_mjcf

        bundle = load_industrial_mjcf(p)
        if fixed_base is not None:
            graph = getattr(bundle, 'graph', bundle)
            if graph.bodies:
                child_ids = {
                    int(j.body_b) for j in graph.joints if int(j.body_b) >= 0 and int(j.body_a) >= 0
                }
                roots = [i for i in range(len(graph.bodies)) if i not in child_ids] or [0]
                new_bodies = list(graph.bodies)
                for ri in roots:
                    b0 = new_bodies[ri]
                    if dataclasses.is_dataclass(b0):
                        new_bodies[ri] = dataclasses.replace(b0, fixed=bool(fixed_base))
                    else:
                        b0.fixed = bool(fixed_base)
                if dataclasses.is_dataclass(graph):
                    new_graph = dataclasses.replace(graph, bodies=new_bodies)
                    if dataclasses.is_dataclass(bundle) and hasattr(bundle, 'graph'):
                        bundle = dataclasses.replace(bundle, graph=new_graph)
                    else:
                        bundle = new_graph
                else:
                    graph.bodies = new_bodies
    elif ext in ('.usda', '.usd'):
        from flexgraph.assets_zoo.usd_importer import load_usda_robot

        bundle = load_usda_robot(p, fixed_base=fixed_base)
    else:
        raise ValueError(
            f'Unsupported asset extension {ext!r} (expected .urdf, .xml, .mjcf, .usda, or .usd)'
        )
    return asset_bundle_to_newton_model(
        bundle,
        gravity=gravity,
        add_ground_plane=add_ground_plane,
        default_mu=default_mu,
        default_restitution=default_restitution,
    )


# ---------------------------------------------------------------------------
# 4. Exact Reverse-Mode Kamino Active-Set Adjoint Autograd Function
# ---------------------------------------------------------------------------

def _apply_newton_param(model: dict[str, Any], param: dict[str, Any], val: float) -> None:
    if 'BodyMass' in param:
        bid = int(param['BodyMass']['body_id'])
        model['bodies'][bid]['mass'] = val
    elif 'MaterialMuFwd' in param:
        mid = int(param['MaterialMuFwd']['material_id'])
        model['materials'][mid]['mu_fwd'] = val
    elif 'MaterialMuBwd' in param:
        mid = int(param['MaterialMuBwd']['material_id'])
        model['materials'][mid]['mu_bwd'] = val
    elif 'MaterialMuLat' in param:
        mid = int(param['MaterialMuLat']['material_id'])
        model['materials'][mid]['mu_lat'] = val
    elif 'JointMotorKp' in param:
        jid = int(param['JointMotorKp']['joint_id'])
        model['joints'][jid]['motor_kp'] = val
    elif 'JointMotorKd' in param:
        jid = int(param['JointMotorKd']['joint_id'])
        model['joints'][jid]['motor_kd'] = val
    else:
        raise ValueError(f'Unsupported Kamino differentiable parameter spec: {param!r}')


def _zero_control_for_model(model: dict[str, Any]) -> dict[str, Any]:
    nj = len(model['joints'])
    nb = len(model['bodies'])
    return {
        'joint_target_pos': [0.0] * nj,
        'joint_target_vel': [0.0] * nj,
        'joint_torque_ff': [0.0] * nj,
        'body_wrench_ext': [[0.0] * 6 for _ in range(nb)],
    }


class NewtonKaminoFunction(torch.autograd.Function):
    """Exact reverse-mode IFT adjoint bridge for multi-step ``KaminoSolverRs`` rollouts."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        param_values: torch.Tensor,
        control_targets: torch.Tensor,
        model_dict: dict[str, Any],
        init_state_dict: dict[str, Any],
        param_specs: Sequence[dict[str, Any]],
        joint_ids: Sequence[int],
        base_controls: Sequence[dict[str, Any]] | None,
        kamino_cfg: dict[str, Any] | None,
        cell_size: float,
        dt: float,
        steps: int,
        loss_spec: dict[str, Any],
        lib_path: str | Path | None,
    ) -> torch.Tensor:
        model_run = copy.deepcopy(model_dict)
        pv_cpu = param_values.detach().cpu().to(dtype=torch.float64)
        for spec, v in zip(param_specs, pv_cpu.tolist()):
            _apply_newton_param(model_run, spec, float(v))

        ct_cpu = control_targets.detach().cpu().to(dtype=torch.float64)
        jids = [int(j) for j in joint_ids]
        n_steps = int(steps)
        controls: list[dict[str, Any]] = []
        for t in range(n_steps):
            if base_controls:
                src = base_controls[t] if t < len(base_controls) else base_controls[-1]
                ctrl = copy.deepcopy(src)
            else:
                ctrl = _zero_control_for_model(model_run)
            for k, jid in enumerate(jids):
                ctrl['joint_target_pos'][jid] = float(ct_cpu[t, k].item())
            controls.append(ctrl)

        res = newton_kamino_vjp_rust(
            model_run,
            init_state_dict,
            controls,
            kamino_cfg,
            cell_size=cell_size,
            dt=dt,
            steps=n_steps,
            loss=loss_spec,
            params=list(param_specs),
            lib_path=lib_path,
        )

        d_params = torch.tensor(
            res['d_params'], dtype=param_values.dtype, device=param_values.device
        ).reshape(param_values.shape)

        raw_d_jt = res.get('d_joint_target_pos') or []
        d_ctrl_rows: list[list[float]] = []
        for t in range(n_steps):
            row_src = raw_d_jt[t] if t < len(raw_d_jt) else ()
            d_ctrl_rows.append([float(row_src[jid]) if jid < len(row_src) else 0.0 for jid in jids])
        d_ctrl = torch.tensor(
            d_ctrl_rows, dtype=control_targets.dtype, device=control_targets.device
        ).reshape(control_targets.shape)

        out_ref = (
            param_values
            if param_values.requires_grad
            else (control_targets if control_targets.requires_grad else param_values)
        )
        ctx.save_for_backward(d_params, d_ctrl)
        return torch.tensor(
            float(res['loss']), dtype=out_ref.dtype, device=out_ref.device
        )

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:  # type: ignore[override]
        d_params, d_ctrl = ctx.saved_tensors
        g_params = None
        g_ctrl = None
        if ctx.needs_input_grad[0]:
            g_params = d_params * grad_output.to(dtype=d_params.dtype, device=d_params.device)
        if ctx.needs_input_grad[1]:
            g_ctrl = d_ctrl * grad_output.to(dtype=d_ctrl.dtype, device=d_ctrl.device)
        return (
            g_params,
            g_ctrl,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def newton_kamino_rollout_torch(
    model_dict: dict[str, Any],
    init_state_dict: dict[str, Any],
    param_specs: Sequence[dict[str, Any]],
    param_values: torch.Tensor,
    control_targets: torch.Tensor,
    *,
    joint_ids: Sequence[int] | None = None,
    base_controls: Sequence[dict[str, Any]] | None = None,
    kamino_cfg: dict[str, Any] | None = None,
    cell_size: float = 0.25,
    dt: float = 0.004,
    steps: int | None = None,
    loss_spec: dict[str, Any],
    lib_path: str | Path | None = None,
) -> torch.Tensor:
    """Evaluate a differentiable ``KaminoSolverRs`` rollout loss via ``NewtonKaminoFunction``."""
    jids = (
        list(range(len(model_dict['joints'])))
        if joint_ids is None
        else [int(j) for j in joint_ids]
    )
    n_joints_model = len(model_dict['joints'])
    if len(set(jids)) != len(jids):
        raise ValueError(f'joint_ids contains duplicates: {jids!r}')
    for jid in jids:
        if jid < 0 or jid >= n_joints_model:
            raise ValueError(f'joint_id {jid} out of range [0, {n_joints_model})')
    spec_keys = [json.dumps(s, sort_keys=True) for s in param_specs]
    if len(set(spec_keys)) != len(spec_keys):
        raise ValueError('param_specs contains duplicate parameter entries')
    n_steps = int(control_targets.shape[0]) if steps is None else int(steps)
    if base_controls is not None and len(base_controls) not in (1, n_steps):
        raise ValueError(
            f'base_controls length ({len(base_controls)}) must be 1 or n_steps ({n_steps})'
        )
    if param_values.shape != (len(param_specs),):
        raise ValueError(
            f'param_values shape {tuple(param_values.shape)} != ({len(param_specs)},)'
        )
    if control_targets.shape != (n_steps, len(jids)):
        raise ValueError(
            f'control_targets shape {tuple(control_targets.shape)} != ({n_steps}, {len(jids)})'
        )
    return NewtonKaminoFunction.apply(
        param_values,
        control_targets,
        model_dict,
        init_state_dict,
        list(param_specs),
        jids,
        base_controls,
        kamino_cfg,
        float(cell_size),
        float(dt),
        n_steps,
        loss_spec,
        lib_path,
    )


# ---------------------------------------------------------------------------
# 5. Experimental Log (CSV / JSON) -> NewtonSysIdOptimizer
# ---------------------------------------------------------------------------

def _subsample_steps(steps_sorted: list[int], max_checkpoints: int) -> list[int]:
    n = len(steps_sorted)
    if n <= max_checkpoints:
        return steps_sorted
    if max_checkpoints == 1:
        return [steps_sorted[-1]]
    selected: list[int] = []
    seen: set[int] = set()
    for i in range(max_checkpoints):
        idx = int(round((i * (n - 1)) / (max_checkpoints - 1)))
        idx = min(max(idx, 0), n - 1)
        if idx not in seen:
            seen.add(idx)
            selected.append(steps_sorted[idx])
    if selected[-1] != steps_sorted[-1]:
        selected[-1] = steps_sorted[-1]
    return selected


def _resolve_csv_pos_cols(fieldnames: Sequence[str] | None) -> tuple[str, str, str | None]:
    names = set(fieldnames or ())
    if {'x', 'y', 'z'}.issubset(names):
        return ('x', 'y', 'z')
    for x_col, y_col, z_col in (
        ('body_x_m', 'body_y_m', 'body_z_m'),
        ('actual_x_m', 'actual_y_m', 'actual_z_m'),
        ('head_x_m', 'head_y_m', 'head_z_m'),
    ):
        if x_col in names and y_col in names:
            return (x_col, y_col, z_col if z_col in names else None)
    raise ValueError(
        'CSV log must contain (x, y, z), (body_x_m, body_y_m[, body_z_m]), '
        '(actual_x_m, actual_y_m[, actual_z_m]), or (head_x_m, head_y_m[, head_z_m]) columns'
    )


def _load_log_series_checkpoints(
    log_path: Path,
    dt: float,
    *,
    body_id: int | None,
    cable_vertex_id: int | None,
    default_z: float | None,
    w_body_pos: float,
    w_cable_pos: float,
    max_checkpoints: int,
    init_body_poses: Sequence[dict[str, Any]] | None = None,
) -> tuple[list[tuple[int, dict[str, Any]]], int, int]:
    if isinstance(max_checkpoints, bool) or int(max_checkpoints) <= 0:
        raise ValueError(f'max_checkpoints must be a positive integer, got {max_checkpoints!r}')
    cap = int(max_checkpoints)

    def _fallback_z(bid: int | None) -> float:
        if default_z is not None:
            return float(default_z)
        if bid is not None and init_body_poses is not None and 0 <= bid < len(init_body_poses):
            return float(init_body_poses[bid]['pos'][2])
        return 0.0

    ext = log_path.suffix.lower()
    if ext == '.json':
        raw = json.loads(log_path.read_text(encoding='utf-8'))
        if isinstance(raw, dict) and 'checkpoints' in raw:
            raw_cps = list(raw['checkpoints'])
        elif isinstance(raw, list):
            raw_cps = raw
        elif isinstance(raw, dict):
            raw_cps = [raw]
        else:
            raise ValueError(f'Unsupported JSON log layout in {log_path}')
        if not raw_cps:
            raise ValueError(f'No checkpoints found in {log_path}')

        by_step: dict[int, dict[str, Any]] = {}
        for cp in raw_cps:
            raw_step = float(cp.get('step', 1))
            if not math.isfinite(raw_step):
                raise ValueError(f'Non-finite step value in {log_path}')
            step = int(round(raw_step))
            if step <= 0:
                continue
            if step > 10_000:
                raise ValueError(f'Step index {step} exceeds max_step=10000 in {log_path}')
            by_step[step] = {
                'body_pos_targets': list(cp.get('body_pos_targets', [])),
                'body_vel_targets': list(cp.get('body_vel_targets', [])),
                'cable_pos_targets': list(cp.get('cable_pos_targets', [])),
                'mpm_com_target': cp.get('mpm_com_target'),
                'w_body_pos': float(cp.get('w_body_pos', w_body_pos)),
                'w_body_vel': float(cp.get('w_body_vel', 1.0)),
                'w_cable_pos': float(cp.get('w_cable_pos', w_cable_pos)),
                'w_mpm_com': float(cp.get('w_mpm_com', 1.0)),
            }
        if not by_step:
            raise ValueError(f'Logged checkpoint steps must be >= 1 in {log_path}')
        sorted_steps = sorted(by_step)
        chosen_steps = _subsample_steps(sorted_steps, cap)
        checkpoints = [(int(s), by_step[s]) for s in chosen_steps]
        return checkpoints, int(sorted_steps[-1]), len(raw_cps)

    if ext == '.csv':
        body_by_step: dict[int, dict[int, list[float]]] = {}
        cable_by_step: dict[int, dict[int, list[float]]] = {}
        raw_rows: list[dict[str, Any]] = []
        with log_path.open('r', encoding='utf-8-sig', newline='') as fh:
            reader = csv.DictReader(fh)
            x_col, y_col, z_col = _resolve_csv_pos_cols(reader.fieldnames)
            raw_rows = list(reader)
        if not raw_rows:
            raise ValueError(f'CSV log {log_path} contains no data rows')

        t_vals: list[float] = []
        has_step_col = any(('step' in r and r['step'] not in (None, '')) for r in raw_rows)
        if not has_step_col:
            for r in raw_rows:
                if 'time' in r and r['time'] not in (None, ''):
                    tv = float(r['time'])
                elif 't_s' in r and r['t_s'] not in (None, ''):
                    tv = float(r['t_s'])
                else:
                    raise ValueError('CSV log must contain a "step", "time", or "t_s" column')
                if not math.isfinite(tv):
                    raise ValueError(f'Non-finite timestamp {tv!r} in {log_path}')
                if tv < 0.0:
                    raise ValueError(f'Negative timestamp {tv!r} in {log_path}')
                t_vals.append(tv)
        t_shift = min(t_vals) if (t_vals and min(t_vals) > 0.0) else 0.0

        n_rows = 0
        for row_idx, row in enumerate(raw_rows):
            n_rows += 1
            if 'step' in row and row['step'] not in (None, ''):
                s_val = float(row['step'])
                if not math.isfinite(s_val):
                    raise ValueError(f'Non-finite step {s_val!r} in {log_path}')
                step = int(round(s_val))
            elif 'time' in row and row['time'] not in (None, ''):
                tv = float(row['time'])
                if not math.isfinite(tv) or tv < 0.0:
                    raise ValueError(f'Invalid timestamp {tv!r} in {log_path}')
                step = int(round((tv - t_shift) / dt))
            elif 't_s' in row and row['t_s'] not in (None, ''):
                tv = float(row['t_s'])
                if not math.isfinite(tv) or tv < 0.0:
                    raise ValueError(f'Invalid timestamp {tv!r} in {log_path}')
                step = int(round((tv - t_shift) / dt))
            else:
                raise ValueError('CSV log must contain a "step", "time", or "t_s" column')

            if step > 10_000:
                raise ValueError(f'Step index {step} exceeds max_step=10000 in {log_path}')

            xv = float(row[x_col])
            yv = float(row[y_col])
            if not (math.isfinite(xv) and math.isfinite(yv)):
                raise ValueError(f'Non-finite coordinates at row {row_idx} in {log_path}')

            if 'vertex_id' in row and row['vertex_id'] not in (None, ''):
                vid = int(row['vertex_id'])
                z_val = float(row[z_col]) if z_col is not None and row[z_col] not in (None, '') else _fallback_z(None)
                if not math.isfinite(z_val):
                    raise ValueError(f'Non-finite z coordinate at row {row_idx} in {log_path}')
                cable_by_step.setdefault(step, {})[vid] = [xv, yv, z_val]
            elif 'body_id' in row and row['body_id'] not in (None, ''):
                bid = int(row['body_id'])
                z_val = float(row[z_col]) if z_col is not None and row[z_col] not in (None, '') else _fallback_z(bid)
                if not math.isfinite(z_val):
                    raise ValueError(f'Non-finite z coordinate at row {row_idx} in {log_path}')
                body_by_step.setdefault(step, {})[bid] = [xv, yv, z_val]
            elif cable_vertex_id is not None:
                z_val = float(row[z_col]) if z_col is not None and row[z_col] not in (None, '') else _fallback_z(None)
                if not math.isfinite(z_val):
                    raise ValueError(f'Non-finite z coordinate at row {row_idx} in {log_path}')
                cable_by_step.setdefault(step, {})[int(cable_vertex_id)] = [xv, yv, z_val]
            elif body_id is not None:
                bid = int(body_id)
                z_val = float(row[z_col]) if z_col is not None and row[z_col] not in (None, '') else _fallback_z(bid)
                if not math.isfinite(z_val):
                    raise ValueError(f'Non-finite z coordinate at row {row_idx} in {log_path}')
                body_by_step.setdefault(step, {})[bid] = [xv, yv, z_val]
            else:
                raise ValueError(
                    'CSV row lacks body_id/vertex_id and no default body_id/cable_vertex_id was given'
                )
        pos_steps = sorted(s for s in (set(body_by_step) | set(cable_by_step)) if s >= 1)
        if not pos_steps:
            raise ValueError(f'CSV log {log_path} contains no positive steps (>= 1)')
        chosen_steps = _subsample_steps(pos_steps, cap)
        checkpoints = [
            (
                int(s),
                {
                    'body_pos_targets': [
                        [bid, pos] for bid, pos in sorted(body_by_step.get(s, {}).items())
                    ],
                    'body_vel_targets': [],
                    'cable_pos_targets': [
                        [vid, pos] for vid, pos in sorted(cable_by_step.get(s, {}).items())
                    ],
                    'mpm_com_target': None,
                    'w_body_pos': float(w_body_pos),
                    'w_body_vel': 0.0,
                    'w_cable_pos': float(w_cable_pos),
                    'w_mpm_com': 0.0,
                },
            )
            for s in chosen_steps
        ]
        return checkpoints, int(pos_steps[-1]), n_rows

    raise ValueError(f'Unsupported experimental log format {ext!r} (expected .csv or .json)')


def _load_log_targets(
    log_path: Path,
    dt: float,
    *,
    body_id: int | None,
    cable_vertex_id: int | None,
    w_body_pos: float,
    w_cable_pos: float,
    default_z: float | None = None,
) -> tuple[int, dict[str, Any], int]:
    checkpoints, max_step, n_points = _load_log_series_checkpoints(
        log_path,
        dt,
        body_id=body_id,
        cable_vertex_id=cable_vertex_id,
        default_z=default_z,
        w_body_pos=w_body_pos,
        w_cable_pos=w_cable_pos,
        max_checkpoints=1,
    )
    return max_step, checkpoints[-1][1], n_points


def fit_sysid_from_experimental_log(
    log_path: str | Path,
    model_dict: dict[str, Any],
    init_state_dict: dict[str, Any],
    controls: list[dict[str, Any]] | None,
    solver_spec: dict[str, Any],
    dt: float,
    param_specs: list[dict[str, Any]],
    *,
    body_id: int | None = None,
    cable_vertex_id: int | None = None,
    default_z: float | None = None,
    use_series: bool = True,
    max_checkpoints: int = 8,
    sysid_cfg: dict[str, Any] | None = None,
    w_body_pos: float = 1.0,
    w_cable_pos: float = 1.0,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load a CSV or JSON experimental trajectory log and run ``NewtonSysIdOptimizer``."""
    p = Path(log_path)
    if not p.is_file():
        raise FileNotFoundError(f'Experimental log not found: {p}')
    dt_val = float(dt)
    if not math.isfinite(dt_val) or dt_val <= 0.0:
        raise ValueError(f'dt must be finite and > 0, got {dt!r}')

    checkpoints, steps, n_points = _load_log_series_checkpoints(
        p,
        dt_val,
        body_id=body_id,
        cable_vertex_id=cable_vertex_id,
        default_z=default_z,
        w_body_pos=w_body_pos,
        w_cable_pos=w_cable_pos,
        max_checkpoints=max_checkpoints,
        init_body_poses=init_state_dict.get('body_pose'),
    )
    if controls is not None and len(controls) not in (0, 1, steps):
        raise ValueError(
            f'controls length ({len(controls)}) must be 0, 1, or steps ({steps})'
        )
    ctrl_list = (
        []
        if not controls
        else list(controls)
    )
    if use_series and len(checkpoints) >= 2:
        req: dict[str, Any] = {
            'model': model_dict,
            'state': init_state_dict,
            'controls': ctrl_list,
            'solver_spec': solver_spec,
            'params': param_specs,
            'checkpoints': [[int(s), tgt] for s, tgt in checkpoints],
            'dt': dt_val,
        }
        if sysid_cfg is not None:
            req['config'] = sysid_cfg
        res = newton_sysid_series_fit_rust(req, lib_path=lib_path)
        checkpoints_used = len(checkpoints)
    else:
        req = {
            'model': model_dict,
            'state': init_state_dict,
            'controls': ctrl_list,
            'solver_spec': solver_spec,
            'params': param_specs,
            'targets': checkpoints[-1][1],
            'dt': dt_val,
            'steps': steps,
        }
        if sysid_cfg is not None:
            req['config'] = sysid_cfg
        res = newton_sysid_fit_rust(req, lib_path=lib_path)
        checkpoints_used = 1

    res['loss_drop'] = float(res['initial_loss']) - float(res['final_loss'])
    res['iterations'] = int(res['iters_run'])
    res['steps_fitted'] = int(steps)
    res['log_points_loaded'] = int(n_points)
    res['checkpoints_used'] = int(checkpoints_used)
    return res


def calibrate_strip_modulus_from_utm_csv(
    csv_path: str | Path,
    *,
    compression_col: str = 'comp_018_smooth_mm',
    tension_col: str = 't2_single_018_smooth_n',
    strip_length_m: float = 0.117468,
    strip_width_m: float = 0.012,
    strip_thickness_m: float = 0.0003,
    init_youngs_pa: float = 1.5e11,
    max_samples: int = 6,
    sysid_cfg: dict[str, Any] | None = None,
    lib_path: str | Path | None = None,
) -> dict[str, Any]:
    """Calibrate an effective VBD strip Young's modulus against a UTM force-compression CSV."""
    p = Path(csv_path)
    if not p.is_file():
        raise FileNotFoundError(f'UTM CSV not found: {p}')
    length_m = float(strip_length_m)
    width_m = float(strip_width_m)
    thick_m = float(strip_thickness_m)
    e_init = float(init_youngs_pa)
    if not (math.isfinite(length_m) and length_m > 0.0):
        raise ValueError(f'strip_length_m must be finite and > 0, got {strip_length_m!r}')
    if not (math.isfinite(width_m) and width_m > 0.0):
        raise ValueError(f'strip_width_m must be finite and > 0, got {strip_width_m!r}')
    if not (math.isfinite(thick_m) and thick_m > 0.0):
        raise ValueError(f'strip_thickness_m must be finite and > 0, got {strip_thickness_m!r}')
    if not (math.isfinite(e_init) and e_init > 0.0):
        raise ValueError(f'init_youngs_pa must be finite and > 0, got {init_youngs_pa!r}')
    if isinstance(max_samples, bool) or int(max_samples) <= 0:
        raise ValueError(f'max_samples must be a positive integer, got {max_samples!r}')
    cap = int(max_samples)

    raw_samples: list[tuple[float, float]] = []
    seen_buckets: set[tuple[int, int]] = set()
    with p.open('r', encoding='utf-8', newline='') as fh:
        reader = csv.DictReader(fh)
        names = set(reader.fieldnames or ())
        if compression_col not in names or tension_col not in names:
            raise ValueError(
                f'CSV {p} missing required columns {compression_col!r} / {tension_col!r}'
            )
        for row in reader:
            c_raw = row.get(compression_col)
            f_raw = row.get(tension_col)
            if c_raw in (None, '') or f_raw in (None, ''):
                continue
            comp_mm = float(c_raw)
            tension_n = float(f_raw)
            if not (math.isfinite(comp_mm) and math.isfinite(tension_n)):
                continue
            if comp_mm > 0.5 and tension_n > 0.2:
                key = (int(round(tension_n * 1000.0)), int(round(comp_mm * 1000.0)))
                if key not in seen_buckets:
                    seen_buckets.add(key)
                    raw_samples.append((comp_mm * 1.0e-3, tension_n))

    if not raw_samples:
        raise ValueError(
            f'No active UTM samples (comp_mm > 0.5 and tension_n > 0.2) found in {p}'
        )

    raw_samples.sort(key=lambda pair: (pair[1], pair[0]))
    if len(raw_samples) > cap:
        if cap == 1:
            samples = [raw_samples[-1]]
        else:
            idxs = _subsample_steps(list(range(len(raw_samples))), cap)
            samples = [raw_samples[i] for i in idxs]
    else:
        samples = raw_samples

    area = width_m * thick_m
    eq_radius = math.sqrt(area / math.pi)
    i_strip = width_m * (thick_m ** 3) / 12.0
    i_circle = math.pi * (eq_radius ** 4) / 4.0
    bend_scale = i_strip / max(i_circle, 1e-30)
    density = 7850.0
    lin_density = density * area

    # 11-vertex clamped-clamped pre-bowed cosine-arch VBD bending strip:
    # stub left [0, 1], arch [1..9] (9 vertices, 8 segments), stub right [9, 10].
    n_arch = 9
    bow_m = 0.022
    lo_c, hi_c = 0.5 * length_m, length_m
    for _ in range(24):
        mid_c = 0.5 * (lo_c + hi_c)
        arc = 0.0
        prev_x, prev_z = 0.0, 1.0
        for k in range(1, n_arch):
            s = k / float(n_arch - 1)
            xk = s * mid_c
            zk = 1.0 + 0.5 * bow_m * (1.0 - math.cos(2.0 * math.pi * s))
            arc += math.hypot(xk - prev_x, zk - prev_z)
            prev_x, prev_z = xk, zk
        if arc < length_m:
            lo_c = mid_c
        else:
            hi_c = mid_c
    chord_m = 0.5 * (lo_c + hi_c)
    dx_stub = chord_m / float(n_arch - 1)

    verts: list[list[float]] = [[-dx_stub, 0.0, 1.0]]
    for k in range(n_arch):
        s = k / float(n_arch - 1)
        verts.append([
            s * chord_m,
            0.0,
            1.0 + 0.5 * bow_m * (1.0 - math.cos(2.0 * math.pi * s)),
        ])
    verts.append([chord_m + dx_stub, 0.0, 1.0])
    n_verts = len(verts)
    n_edges = n_verts - 1
    edge_pairs = [[i, i + 1] for i in range(n_edges)]
    edge_rest_len = [
        float(math.dist(verts[i], verts[i + 1])) for i in range(n_edges)
    ]
    vert_mass = [0.0] * n_verts
    for i, elen in enumerate(edge_rest_len):
        hm = 0.5 * lin_density * elen
        vert_mass[i] += hm
        vert_mass[i + 1] += hm
    vert_pinned = [i in (0, 1) for i in range(n_verts)]
    tip_pos = [chord_m, 0.0, 1.0]

    model: dict[str, Any] = {
        'world_gravity': [[0.0, 0.0, 0.0]],
        'world_body_ranges': [[0, 1]],
        'world_joint_ranges': [[0, 0]],
        'world_collider_ranges': [[0, 0]],
        'world_cable_ranges': [[0, 1]],
        'world_mpm_ranges': [[0, 0]],
        'materials': [],
        'colliders': [],
        'sdf_terrains': [],
        'exclude_pairs': [],
        'pair_overrides': [],
        'bodies': [
            {
                'world_id': 0,
                'name': 'utm_load_head',
                'mass': 0.05,
                'i_body': [1.0e3, 1.0e3, 1.0e3],
                'initial_pose': {'pos': list(tip_pos), 'rot': [0.0, 0.0, 0.0, 1.0]},
                'initial_vel': [0.0] * 6,
                'is_static': False,
                'linear_damping': 40.0,
                'angular_damping': 40.0,
            }
        ],
        'joints': [],
        'cables': [
            {
                'world_id': 0,
                'name': 'utm_strip',
                'vertices': [list(v) for v in verts],
                'radius': eq_radius,
                'density': density,
                'youngs_modulus': e_init,
                'shear_modulus': e_init / 2.6,
                'damping': 40.0,
                'pinned_vertices': [0, 1],
                'body_attachments': [[9, 0, [0.0, 0.0, 0.0]], [10, 0, [dx_stub, 0.0, 0.0]]],
                'rest_curvature': True,
                'bending_stiffness_scale': bend_scale,
            }
        ],
        'mpm_clouds': [],
        'cable_vertex_offsets': [0, n_verts],
        'cable_edge_offsets': [0, n_edges],
        'total_cable_vertices': n_verts,
        'total_cable_edges': n_edges,
        'mpm_particle_offsets': [0],
        'total_mpm_particles': 0,
        'particle_init_pos': [],
        'particle_mass': [],
        'particle_vol': [],
        'particle_cloud_id': [],
        'particle_world_id': [],
        'cable_init_pos': [list(v) for v in verts],
        'cable_vertex_mass': vert_mass,
        'cable_vertex_radius': [eq_radius] * n_verts,
        'cable_vertex_pinned': vert_pinned,
        'cable_edge_rest_len': edge_rest_len,
        'cable_edge_pairs': edge_pairs,
        'cable_rest_curvature': [True],
    }
    state: dict[str, Any] = {
        'body_pose': [{'pos': list(tip_pos), 'rot': [0.0, 0.0, 0.0, 1.0]}],
        'body_vel': [[0.0] * 6],
        'body_ext_wrench': [[0.0] * 6],
        'particle_pos': [],
        'particle_vel': [],
        'particle_f': [],
        'particle_c': [],
        'particle_jp': [],
        'particle_vc': [],
        'cable_pos': [list(v) for v in verts],
        'cable_vel': [[0.0, 0.0, 0.0] for _ in range(n_verts)],
        'cable_edge_quat': [
            list(_quat_from_x_to(np.asarray(verts[i + 1]) - np.asarray(verts[i])))
            for i in range(n_edges)
        ],
        'cable_edge_omega': [[0.0, 0.0, 0.0] for _ in range(n_edges)],
        'time': 0.0,
        'step_count': 0,
    }
    vbd_cfg: dict[str, Any] = {
        'substeps': 8,
        'vbd_iters': 60,
        'chebyshev_rho': 0.0,
        'contact_k': 0.0,
        'contact_c': 0.0,
        'contact_mu': 0.0,
        'self_collision': False,
        'ground_z': 0.0,
        'enable_twist': False,
        'enforce_ground': False,
        'max_speed': 0.0,
        'attach_k': 5.0e5,
    }
    solver_spec: dict[str, Any] = {'cell_size': 0.25, 'vbd_cable': vbd_cfg}
    dt = 0.05

    controls: list[dict[str, Any]] = []
    checkpoints: list[list[Any]] = []
    for step_idx, (comp_m, tension_n) in enumerate(samples, start=1):
        controls.append({
            'joint_target_pos': [],
            'joint_target_vel': [],
            'joint_torque_ff': [],
            'body_wrench_ext': [[-tension_n, 0.0, 0.0, 0.0, 0.0, 0.0]],
        })
        checkpoints.append([
            step_idx,
            {
                'body_pos_targets': [],
                'body_vel_targets': [],
                'cable_pos_targets': [[9, [chord_m - comp_m, 0.0, 1.0]]],
                'mpm_com_target': None,
                'w_body_pos': 0.0,
                'w_body_vel': 0.0,
                'w_cable_pos': 1.0e4,
                'w_mpm_com': 0.0,
            },
        ])

    lo_bound = min(1.0e5, 0.1 * e_init)
    hi_bound = max(1.0e12, 10.0 * e_init)
    cfg = (
        {
            'lr': 0.6,
            'max_iters': 40,
            'fd_eps': 1.0e-3,
            'param_bounds': [[lo_bound, hi_bound]],
            'use_log_space': True,
            'tol_loss': 1.0e-12,
        }
        if sysid_cfg is None
        else dict(sysid_cfg)
    )
    res = newton_sysid_series_fit_rust(
        {
            'model': model,
            'state': state,
            'controls': controls,
            'solver_spec': solver_spec,
            'params': [{'CableYoungsModulus': {'cable_id': 0}}],
            'checkpoints': checkpoints,
            'dt': dt,
            'config': cfg,
        },
        lib_path=lib_path,
    )

    e_rec = float(res['recovered_params'][0])
    fitted_model = copy.deepcopy(model)
    fitted_model['cables'][0]['youngs_modulus'] = e_rec
    sim_state = copy.deepcopy(state)
    pred_comp: list[float] = []
    for ctrl in controls:
        step_resp = newton_vbd_cable_step_rust(
            {
                'model': fitted_model,
                'state': sim_state,
                'control': ctrl,
                'config': vbd_cfg,
                'cell_size': 0.25,
                'dt': dt,
                'steps': 1,
            },
            lib_path=lib_path,
        )
        sim_state = step_resp['state']
        pred_comp.append(chord_m - float(sim_state['cable_pos'][9][0]))

    obs_arr = np.asarray([c_m for c_m, _ in samples], dtype=np.float64)
    pred_arr = np.asarray(pred_comp, dtype=np.float64)
    f_arr = np.asarray([f_n for _, f_n in samples], dtype=np.float64)
    denom_k = float(np.dot(obs_arr, obs_arr))
    effective_stiffness = float(np.dot(f_arr, obs_arr) / denom_k) if denom_k > 1e-18 else 0.0
    ss_res = float(np.sum((obs_arr - pred_arr) ** 2))
    ss_tot = float(np.sum((obs_arr - float(np.mean(obs_arr))) ** 2))
    r2_fit = (1.0 - ss_res / ss_tot) if ss_tot > 1e-18 else (1.0 if ss_res <= 1e-18 else 0.0)

    init_loss = float(res['initial_loss'])
    final_loss = float(res['final_loss'])
    return {
        'recovered_youngs_pa': e_rec,
        'effective_stiffness_n_m': effective_stiffness,
        'initial_loss': init_loss,
        'final_loss': final_loss,
        'loss_drop': init_loss - final_loss,
        'samples_used': len(samples),
        'r2_fit': r2_fit,
        'csv_path': str(p),
    }


# ---------------------------------------------------------------------------
# 6. Read-only sanitizer/loader for real-robot 5-segment aligned trials
# ---------------------------------------------------------------------------

def _decode_zip_name(info: zipfile.ZipInfo) -> str:
    if info.flag_bits & 0x800:
        return info.filename
    try:
        return info.filename.encode('cp437').decode('gbk')
    except (UnicodeEncodeError, UnicodeDecodeError):
        return info.filename.encode('cp437', 'replace').decode('gbk', 'replace')


def _parse_opt_float(raw: str | None) -> float:
    if raw is None:
        return float('nan')
    s = raw.strip()
    if not s:
        return float('nan')
    val = float(s)
    return val if math.isfinite(val) else float('nan')


def _parse_bool_flag(raw: str | None) -> bool:
    if raw is None:
        return False
    return raw.strip().lower() in ('1', 'true', 'yes')


def load_real_snake_aligned_trial(
    source_path: str | Path,
    *,
    member_name: str | None = None,
    fix_chirality: bool = True,
    rotate_imu_to_z_up: bool = True,
    observed_only: bool = False,
    shift_time_to_zero: bool = True,
    export_sysid_csv: str | Path | None = None,
) -> dict[str, Any]:
    """Read-only loader and frame sanitizer for real-robot ``五节对齐.csv`` trials.

    Accepts either a direct ``.csv`` path or a ``.zip`` archive (never modifies the source).
    Applies:
    * Local MoCap chirality fix (``py_m = -py_m``, ``pz_m = -pz_m``) restoring right-handed
      Z-up / Y-left (``L30 -> +Y / +yaw``, ``R30 -> -Y / -yaw``).
    * Proper right-handed ``det=+1`` IMU rotation ``(x, y, z)_zup = (z_imu, -x_imu, -y_imu)``
      so static specific force is ``+9.8 m/s^2`` along ``+Z`` and ``omega_z = -gy`` is CCW-positive.
    """
    src = Path(source_path)
    if not src.is_file():
        raise FileNotFoundError(f'Real-robot dataset not found: {src}')

    chosen_member: str | None = None
    if src.suffix.lower() == '.zip':
        with zipfile.ZipFile(src, 'r') as zf:
            entries = [(info, _decode_zip_name(info)) for info in zf.infolist()]
            if member_name is not None:
                exact = [(i, d) for i, d in entries if d == member_name or i.filename == member_name]
                if exact:
                    info_sel, chosen_member = exact[0]
                else:
                    sub = [(i, d) for i, d in entries if member_name in d]
                    preferred = [(i, d) for i, d in sub if d.endswith('五节对齐.csv')]
                    pool = preferred or sub
                    if not pool:
                        raise FileNotFoundError(
                            f'No zip member matching {member_name!r} in {src}'
                        )
                    info_sel, chosen_member = pool[0]
            else:
                aligned = [(i, d) for i, d in entries if d.endswith('五节对齐.csv')]
                if not aligned:
                    raise ValueError(f'No *五节对齐.csv member found in {src}')
                info_sel, chosen_member = aligned[0]
            csv_text = zf.read(info_sel.filename).decode('utf-8-sig', 'replace')
    else:
        chosen_member = src.name
        csv_text = src.read_text(encoding='utf-8-sig', errors='replace')

    required_cols = {
        'time_s', 'frame_number', 'frontend_segment',
        'px_m', 'py_m', 'pz_m',
        'ax_mps2', 'ay_mps2', 'az_mps2',
        'gx_radps', 'gy_radps', 'gz_radps',
    }
    reader = csv.DictReader(io.StringIO(csv_text))
    fieldnames = set(reader.fieldnames or ())
    missing = sorted(required_cols - fieldnames)
    if missing:
        raise ValueError(f'Aligned trial CSV missing required columns: {missing}')

    frames_map: dict[tuple[int, float], dict[str, Any]] = {}
    for row in reader:
        t_val = _parse_opt_float(row.get('time_s'))
        if not math.isfinite(t_val):
            continue
        seg_raw = (row.get('frontend_segment') or '').strip()
        try:
            seg_idx = int(seg_raw) - 1
        except ValueError:
            continue
        if not (0 <= seg_idx < 5):
            continue
        fr_raw = (row.get('frame_number') or '').strip()
        try:
            fr_num = int(fr_raw) if fr_raw else int(round(t_val * 100.0))
        except ValueError:
            fr_num = int(round(t_val * 100.0))

        key = (fr_num, t_val)
        slot = frames_map.get(key)
        if slot is None:
            slot = {
                'pos': np.full((5, 3), np.nan, dtype=np.float64),
                'acc': np.full((5, 3), np.nan, dtype=np.float64),
                'gyro': np.full((5, 3), np.nan, dtype=np.float64),
                'obs': np.zeros((5,), dtype=bool),
                'interp': np.zeros((5,), dtype=bool),
                'imu_ok': np.zeros((5,), dtype=bool),
            }
            frames_map[key] = slot

        slot['pos'][seg_idx] = [
            _parse_opt_float(row.get('px_m')),
            _parse_opt_float(row.get('py_m')),
            _parse_opt_float(row.get('pz_m')),
        ]
        slot['acc'][seg_idx] = [
            _parse_opt_float(row.get('ax_mps2')),
            _parse_opt_float(row.get('ay_mps2')),
            _parse_opt_float(row.get('az_mps2')),
        ]
        slot['gyro'][seg_idx] = [
            _parse_opt_float(row.get('gx_radps')),
            _parse_opt_float(row.get('gy_radps')),
            _parse_opt_float(row.get('gz_radps')),
        ]
        slot['obs'][seg_idx] = _parse_bool_flag(row.get('mocap_observed_usable'))
        slot['interp'][seg_idx] = _parse_bool_flag(row.get('mocap_interpolated'))
        slot['imu_ok'][seg_idx] = _parse_bool_flag(row.get('imu_valid'))

    if not frames_map:
        raise ValueError(f'No valid frames parsed from {chosen_member!r}')

    sorted_keys = sorted(frames_map.keys(), key=lambda kv: (kv[1], kv[0]))
    frame_numbers = np.asarray([k[0] for k in sorted_keys], dtype=np.int64)
    time_raw_s = np.asarray([k[1] for k in sorted_keys], dtype=np.float64)
    pos_m = np.stack([frames_map[k]['pos'] for k in sorted_keys], axis=0)
    acc_mps2 = np.stack([frames_map[k]['acc'] for k in sorted_keys], axis=0)
    gyro_radps = np.stack([frames_map[k]['gyro'] for k in sorted_keys], axis=0)
    mocap_observed = np.stack([frames_map[k]['obs'] for k in sorted_keys], axis=0)
    mocap_interpolated = np.stack([frames_map[k]['interp'] for k in sorted_keys], axis=0)
    imu_valid = np.stack([frames_map[k]['imu_ok'] for k in sorted_keys], axis=0)

    if observed_only:
        keep = mocap_observed.all(axis=1) & np.all(np.isfinite(pos_m), axis=(1, 2))
        frame_numbers = frame_numbers[keep]
        time_raw_s = time_raw_s[keep]
        pos_m = pos_m[keep]
        acc_mps2 = acc_mps2[keep]
        gyro_radps = gyro_radps[keep]
        mocap_observed = mocap_observed[keep]
        mocap_interpolated = mocap_interpolated[keep]
        imu_valid = imu_valid[keep]

    if fix_chirality and pos_m.size > 0:
        pos_m[:, :, 1] *= -1.0
        pos_m[:, :, 2] *= -1.0

    if rotate_imu_to_z_up and acc_mps2.size > 0:
        # Proper right-handed rotation (det = +1): (x, y, z)_zup = (z_imu, -x_imu, -y_imu)
        r_imu_to_zup = np.array(
            [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
            dtype=np.float64,
        )
        acc_mps2 = np.einsum('ij,tsj->tsi', r_imu_to_zup, acc_mps2)
        gyro_radps = np.einsum('ij,tsj->tsi', r_imu_to_zup, gyro_radps)

    time_s = (
        (time_raw_s - time_raw_s[0]).copy()
        if (shift_time_to_zero and time_raw_s.size > 0)
        else time_raw_s.copy()
    )

    n_frames = int(time_s.size)
    dt_arr = np.diff(time_s) if n_frames >= 2 else np.empty((0,), dtype=np.float64)
    dt_pos = dt_arr[np.isfinite(dt_arr) & (dt_arr > 0.0)]
    dt_median = float(np.median(dt_pos)) if dt_pos.size > 0 else 0.0
    duration_s = float(time_s[-1] - time_s[0]) if n_frames >= 2 else 0.0

    obs_rates = {
        f'S{i + 1}': float(np.mean(mocap_observed[:, i])) if n_frames > 0 else 0.0
        for i in range(5)
    }
    imu_valid_rates = {
        f'S{i + 1}': float(np.mean(imu_valid[:, i])) if n_frames > 0 else 0.0
        for i in range(5)
    }

    head_valid = np.all(np.isfinite(pos_m[:, 4, :]), axis=1) if n_frames > 0 else np.zeros((0,), dtype=bool)
    if np.count_nonzero(head_valid) >= 2:
        h_pos = pos_m[head_valid, 4, :]
        h_t = time_s[head_valid]
        disp_xy = h_pos[-1, :2] - h_pos[0, :2]
        head_disp_xy_m = [float(disp_xy[0]), float(disp_xy[1])]
        heading_deg = float(math.degrees(math.atan2(disp_xy[1], disp_xy[0])))
        h_dur = max(float(h_t[-1] - h_t[0]), 1e-9)
        mean_speed_mps = float(np.linalg.norm(disp_xy) / h_dur)
    else:
        head_disp_xy_m = [0.0, 0.0]
        heading_deg = 0.0
        mean_speed_mps = 0.0

    # Restrict omega_z summary to active motion frames when IMU data is present.
    gz_all = gyro_radps[:, :, 2] if n_frames > 0 else np.empty((0, 5), dtype=np.float64)
    gz_fin = gz_all[np.isfinite(gz_all) & imu_valid] if n_frames > 0 else np.empty((0,), dtype=np.float64)
    mean_omega_z = float(np.mean(gz_fin)) if gz_fin.size > 0 else float('nan')

    if export_sysid_csv is not None:
        out_p = Path(export_sysid_csv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open('w', encoding='utf-8', newline='') as fh:
            writer = csv.writer(fh)
            writer.writerow(['t_s', 'body_x_m', 'body_y_m', 'body_z_m'])
            h_idxs = np.flatnonzero(head_valid)
            t0_exp = float(time_s[h_idxs[0]]) if h_idxs.size > 0 else 0.0
            for idx in h_idxs:
                writer.writerow([
                    f'{float(time_s[idx]) - t0_exp:.6f}',
                    f'{float(pos_m[idx, 4, 0]):.8f}',
                    f'{float(pos_m[idx, 4, 1]):.8f}',
                    f'{float(pos_m[idx, 4, 2]):.8f}',
                ])

    return {
        'member_name': chosen_member,
        'time_s': time_s,
        'time_raw_s': time_raw_s,
        'frame_number': frame_numbers,
        'pos_m': pos_m,
        'acc_mps2': acc_mps2,
        'gyro_radps': gyro_radps,
        'mocap_observed': mocap_observed,
        'mocap_interpolated': mocap_interpolated,
        'imu_valid': imu_valid,
        'quality': {
            'n_frames': n_frames,
            'dt_median_s': dt_median,
            'duration_s': duration_s,
            'obs_rates': obs_rates,
            'imu_valid_rates': imu_valid_rates,
            'head_disp_xy_m': head_disp_xy_m,
            'heading_deg': heading_deg,
            'mean_speed_mps': mean_speed_mps,
            'mean_omega_z_radps': mean_omega_z,
            'chirality_fixed': bool(fix_chirality),
            'imu_z_up': bool(rotate_imu_to_z_up),
            'member_name': chosen_member,
        },
    }
