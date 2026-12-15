"""Unified Rigid-Soft Robotics Runtime & Flagship Coupled Tasks (`flexgraph.engine.rigid_soft_coupled`).

Provides a clean monolithic two-way coupling wrapper ``RigidSoftUnifiedWorld``
connecting ``UnifiedGpuWorld`` (Featherstone articulated skeletons + free dynamic
rigid objects + PGS contact) with XPBD ``SoftTetGpuSolver`` / ``ClothShellGpuSolver``
deformable bodies via exact Newton's 3rd law contact & bonded attachment wrenches.

Also provides two flagship coupled rigid-soft robotics tasks:
  * ``RigidSoftPadGripperTask``: articulated parallel-jaw gripper with bonded
    XPBD ``SoftTet`` silicone finger pads grasping and lifting a dynamic rigid
    box off a tabletop (no fake vertex pins).
  * ``RigidSkeletonSoftTailTask``: actuated multi-link rigid skeleton bonded to
    an elastic XPBD ``SoftTet`` swimmer tail under anisotropic fluid drag.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import math
from typing import Any, Callable, Sequence

import numpy as np
import torch

from flexgraph.collision.shapes import (
    BoxShape,
    CapsuleShape,
    CylinderShape,
    SphereShape,
)
from flexgraph.continuum.soft_fem_gpu import (
    ClothShellGpuSolver,
    MultiSoftContactGpuSolver,
    SoftTetGpuSolver,
    _build_continuum_preamble,
    _compile_continuum_module,
    _ptr,
    extract_tet_surface_faces,
    make_tet_box,
)
from flexgraph.engine.deformable_tasks import DeformableRenderState
from flexgraph.engine.world import RigidObjectSpec, UnifiedGpuWorld, WorldBuilder
from flexgraph.featherstone.tree import (
    JOINT_FIXED,
    JOINT_FREE,
    JOINT_PRISMATIC,
    JOINT_REVOLUTE,
)
from flexgraph.graph import (
    ActuatorMeta,
    JointEdgeSpec,
    MeshColliderSpec,
    RigidBodySpec,
    RigidFlexGraph,
)
from flexgraph.math3d import quat_conj, quat_mul, quat_rotate, quat_to_mat
from flexgraph.sdf_world import ComposableSDFWorld, HeightFieldSDF

__all__ = [
    'BondedAttachmentSpec',
    'RigidSkeletonSoftTailCfg',
    'RigidSkeletonSoftTailTask',
    'RigidSoftPadGripperCfg',
    'RigidSoftPadGripperTask',
    'RigidSoftUnifiedWorld',
]


# ---------------------------------------------------------------------------
# Specifications & Internal Helpers
# ---------------------------------------------------------------------------
@dataclass
class BondedAttachmentSpec:
    """Specification binding deformable vertices to a rigid body in ``UnifiedGpuWorld``.

    Attributes:
        vertex_ids: Deformable vertex indices ``[N_att]``.
        body: Rigid body name (robot link or free object name) or unified body index.
        local_offsets: Local offsets ``[N_att, 3]`` relative to ``frame``.
            If ``None``, offsets are inferred automatically from the solver's
            ``rest_verts`` and the body's current COM pose.
        compliance: XPBD compliance (`0.0` for rigid/zero-compliance bonding).
        frame: Reference frame for user-supplied ``local_offsets``:
            ``'com'`` (body COM frame, default) or ``'link'`` (robot link origin).
        kind: Name resolution scope when ``body`` is a ``str``:
            ``'auto'``, ``'body'`` (robot link), or ``'object'`` (free rigid object).
    """

    vertex_ids: torch.Tensor | Sequence[int]
    body: int | str
    local_offsets: torch.Tensor | Sequence[Sequence[float]] | None = None
    compliance: float = 0.0
    frame: str = 'com'
    kind: str = 'auto'


@dataclass
class _CapsuleDesc:
    owner: int
    p_a_local: tuple[float, float, float]
    p_b_local: tuple[float, float, float]
    radius: float


@dataclass
class _BoxDesc:
    owner: int
    local_pos: tuple[float, float, float]
    local_quat: tuple[float, float, float, float]
    half_extents: tuple[float, float, float]


class _WorldColliderTemplates:
    """Pre-extracted local-frame collision geometry for all robot links and free objects."""

    def __init__(self, world: UnifiedGpuWorld) -> None:
        self.world = world
        dev = world.device
        dt_t = world.dtype
        n_b = int(world.n_bodies)
        n_o = int(world.n_objects)
        n_all = n_b + n_o

        self.base_radii = torch.zeros((n_all,), device=dev, dtype=dt_t)
        self.cap_descs: list[_CapsuleDesc] = []
        self.box_descs: list[_BoxDesc] = []

        com_local = world._robot_com_local.detach().to(device='cpu', dtype=torch.float64)

        # Robot links (0 .. n_bodies - 1) in graph body order
        for rsl in world.robot_slices:
            g = getattr(rsl.tree, 'source_graph', None)
            if g is None:
                continue
            body_offset = int(rsl.graph_body_start)
            n_rb = len(g.bodies)
            has_detailed = [False] * n_rb

            for mc in getattr(g, 'mesh_colliders', ()):
                lb = int(mc.body_id)
                owner = body_offset + lb
                if not (0 <= owner < n_b):
                    continue
                has_detailed[lb] = True
                lpose = getattr(mc, 'local_pose_7d', (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0))
                lpos = (float(lpose[0]), float(lpose[1]), float(lpose[2]))
                lquat = (float(lpose[3]), float(lpose[4]), float(lpose[5]), float(lpose[6]))
                gtype = str(getattr(mc, 'geom_type', '')).lower()
                dims = tuple(float(v) for v in getattr(mc, 'dims', ()))

                if gtype == 'box' and len(dims) >= 3:
                    self.box_descs.append(
                        _BoxDesc(owner=owner, local_pos=lpos, local_quat=lquat, half_extents=dims[:3])
                    )
                elif gtype in ('capsule', 'cylinder') and len(dims) >= 1:
                    r = dims[0]
                    hh = dims[1] if len(dims) >= 2 else 0.0
                    lt = torch.tensor(lpos, dtype=torch.float64)
                    lq = torch.tensor(lquat, dtype=torch.float64)
                    ea = lt + quat_rotate(lq, torch.tensor([0.0, 0.0, -hh], dtype=torch.float64))
                    eb = lt + quat_rotate(lq, torch.tensor([0.0, 0.0, hh], dtype=torch.float64))
                    self.cap_descs.append(
                        _CapsuleDesc(
                            owner=owner,
                            p_a_local=(float(ea[0]), float(ea[1]), float(ea[2])),
                            p_b_local=(float(eb[0]), float(eb[1]), float(eb[2])),
                            radius=r,
                        )
                    )
                elif gtype == 'sphere' and len(dims) >= 1:
                    self.cap_descs.append(
                        _CapsuleDesc(owner=owner, p_a_local=lpos, p_b_local=lpos, radius=dims[0])
                    )

            for cs in getattr(g, 'contact_sites', ()):
                lb = int(cs.owner_body)
                r = float(getattr(cs, 'radius_m', 0.0))
                if r <= 0.0 or not (0 <= lb < n_rb):
                    continue
                owner = body_offset + lb
                has_detailed[lb] = True
                lpos = tuple(float(v) for v in cs.local_pos)
                self.cap_descs.append(
                    _CapsuleDesc(owner=owner, p_a_local=lpos, p_b_local=lpos, radius=r)
                )

            for lb, bd in enumerate(g.bodies):
                if has_detailed[lb]:
                    continue
                r = float(getattr(bd, 'collision_radius_m', 0.0))
                if r <= 0.0:
                    continue
                owner = body_offset + lb
                if float(torch.linalg.vector_norm(com_local[owner]).item()) < 1e-6:
                    self.base_radii[owner] = r
                else:
                    self.cap_descs.append(
                        _CapsuleDesc(owner=owner, p_a_local=(0.0, 0.0, 0.0), p_b_local=(0.0, 0.0, 0.0), radius=r)
                    )

        # Free rigid objects (n_bodies .. n_bodies + n_objects - 1) in COM frame
        for o, obj in enumerate(getattr(world.scene, 'objects', ())):
            owner = n_b + o
            shp = obj.shape
            if isinstance(shp, SphereShape):
                self.base_radii[owner] = float(shp.radius)
            elif isinstance(shp, BoxShape):
                self.box_descs.append(
                    _BoxDesc(
                        owner=owner,
                        local_pos=(0.0, 0.0, 0.0),
                        local_quat=(0.0, 0.0, 0.0, 1.0),
                        half_extents=tuple(float(v) for v in shp.half_extents),
                    )
                )
            elif isinstance(shp, (CapsuleShape, CylinderShape)):
                hh = float(shp.half_height)
                self.cap_descs.append(
                    _CapsuleDesc(
                        owner=owner,
                        p_a_local=(0.0, 0.0, -hh),
                        p_b_local=(0.0, 0.0, hh),
                        radius=float(shp.radius),
                    )
                )
            else:
                br = float(getattr(shp, 'bounding_radius', 0.0))
                if br > 0.0:
                    self.base_radii[owner] = br

        # Prepack GPU template tensors for vectorized per-step transforms
        self.n_caps = len(self.cap_descs)
        if self.n_caps > 0:
            self.cap_owner = torch.tensor([c.owner for c in self.cap_descs], device=dev, dtype=torch.int32)
            self.cap_owner_long = self.cap_owner.long()
            self.cap_pa_loc = torch.tensor([c.p_a_local for c in self.cap_descs], device=dev, dtype=dt_t)
            self.cap_pb_loc = torch.tensor([c.p_b_local for c in self.cap_descs], device=dev, dtype=dt_t)
            self.cap_radii = torch.tensor([c.radius for c in self.cap_descs], device=dev, dtype=dt_t)
        else:
            self.cap_owner = torch.empty((0,), device=dev, dtype=torch.int32)
            self.cap_owner_long = self.cap_owner.long()
            self.cap_pa_loc = torch.empty((0, 3), device=dev, dtype=dt_t)
            self.cap_pb_loc = torch.empty((0, 3), device=dev, dtype=dt_t)
            self.cap_radii = torch.empty((0,), device=dev, dtype=dt_t)

        self.n_boxes = len(self.box_descs)
        if self.n_boxes > 0:
            self.box_owner = torch.tensor([b.owner for b in self.box_descs], device=dev, dtype=torch.int32)
            self.box_owner_long = self.box_owner.long()
            self.box_pos_loc = torch.tensor([b.local_pos for b in self.box_descs], device=dev, dtype=dt_t)
            self.box_quat_loc = torch.tensor([b.local_quat for b in self.box_descs], device=dev, dtype=dt_t)
            self.box_half = torch.tensor([b.half_extents for b in self.box_descs], device=dev, dtype=dt_t)
        else:
            self.box_owner = torch.empty((0,), device=dev, dtype=torch.int32)
            self.box_owner_long = self.box_owner.long()
            self.box_pos_loc = torch.empty((0, 3), device=dev, dtype=dt_t)
            self.box_quat_loc = torch.empty((0, 4), device=dev, dtype=dt_t)
            self.box_half = torch.empty((0, 3), device=dev, dtype=dt_t)

    def world_poses(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return world-frame link/object origin ``(pos [B, N_all, 3], quat [B, N_all, 4])``."""
        w = self.world
        B = w.batch
        n_b, n_o = w.n_bodies, w.n_objects
        if n_b > 0 and n_o > 0:
            p = torch.cat((w.x[:, :, :3], w.obj_x[:, :, :3]), dim=1)
            q = torch.cat((w.x[:, :, 3:7], w.obj_x[:, :, 3:7]), dim=1)
        elif n_b > 0:
            p = w.x[:, :, :3]
            q = w.x[:, :, 3:7]
        elif n_o > 0:
            p = w.obj_x[:, :, :3]
            q = w.obj_x[:, :, 3:7]
        else:
            p = torch.empty((B, 0, 3), device=w.device, dtype=w.dtype)
            q = torch.empty((B, 0, 4), device=w.device, dtype=w.dtype)
        return p, q

    def eval_colliders(
        self,
        link_p: torch.Tensor,
        link_q: torch.Tensor,
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor] | None,
        tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        """Compute world-space capsule endpoints and box OBB poses for all bodies."""
        B = link_p.shape[0]
        caps_world = None
        if self.n_caps > 0:
            pc = link_p[:, self.cap_owner_long, :]
            qc = link_q[:, self.cap_owner_long, :].contiguous()
            pa = (pc + quat_rotate(qc, self.cap_pa_loc[None].expand(B, self.n_caps, 3))).contiguous()
            pb = (pc + quat_rotate(qc, self.cap_pb_loc[None].expand(B, self.n_caps, 3))).contiguous()
            caps_world = (pa, pb)

        boxes_world = None
        if self.n_boxes > 0:
            p_own = link_p[:, self.box_owner_long, :]
            q_own = link_q[:, self.box_owner_long, :].contiguous()
            bp = (p_own + quat_rotate(q_own, self.box_pos_loc[None].expand(B, self.n_boxes, 3))).contiguous()
            bq = quat_mul(q_own, self.box_quat_loc[None].expand(B, self.n_boxes, 4)).contiguous()
            boxes_world = (bp, bq)

        return caps_world, boxes_world


@dataclass
class _SoftBodyEntry:
    solver: SoftTetGpuSolver | ClothShellGpuSolver
    substeps: int | None
    body_mu: float
    body_restitution: float
    body_k: float | None
    body_c: float | None
    radii: torch.Tensor
    cap_keep_idx: torch.Tensor | None
    cap_pa_buf: torch.Tensor | None
    cap_pb_buf: torch.Tensor | None
    cap_radii: torch.Tensor
    cap_owner: torch.Tensor
    box_keep_idx: torch.Tensor | None
    box_p_buf: torch.Tensor | None
    box_q_buf: torch.Tensor | None
    box_half: torch.Tensor
    box_owner: torch.Tensor
    attached_bodies: tuple[int, ...]
    att_vids: torch.Tensor | None
    att_bids: torch.Tensor | None
    att_local: torch.Tensor | None
    surface_faces: torch.Tensor | None
    cw_buf: torch.Tensor
    aw_buf: torch.Tensor
    ext_force_fn: Callable[
        [SoftTetGpuSolver | ClothShellGpuSolver, torch.Tensor, torch.Tensor, torch.Tensor, float],
        torch.Tensor | None,
    ] | None


def _invert_local_inertias(world: UnifiedGpuWorld) -> torch.Tensor:
    """Extract local COM-frame 3x3 inverse inertia matrices ``[N_all, 3, 3]`` on GPU."""
    dev, dt_t = world.device, world.dtype
    n_b, n_o = int(world.n_bodies), int(world.n_objects)
    n_all = n_b + n_o
    if n_all == 0:
        return torch.empty((0, 3, 3), device=dev, dtype=dt_t)

    inv_mats = torch.zeros((n_all, 3, 3), device='cpu', dtype=torch.float64)
    scene = world.scene
    for b in range(n_b):
        if bool(scene.body_fixed_graph[b]):
            continue
        tb = int(scene.graph_to_tree[b])
        I_loc = torch.as_tensor(scene.I_body[tb], device='cpu', dtype=torch.float64).reshape(3, 3)
        if float(torch.linalg.matrix_norm(I_loc).item()) > 1e-14:
            inv_mats[b] = torch.linalg.inv(I_loc + 1e-12 * torch.eye(3, dtype=torch.float64))

    for o, obj in enumerate(getattr(scene, 'objects', ())):
        if bool(getattr(obj, 'fixed', False)):
            continue
        inv_o = getattr(obj, 'inv_inertia', None)
        if inv_o is not None:
            inv_mats[n_b + o] = torch.as_tensor(inv_o, device='cpu', dtype=torch.float64).reshape(3, 3)

    return inv_mats.to(device=dev, dtype=dt_t).contiguous()


def _extract_surface_faces(
    solver: SoftTetGpuSolver | ClothShellGpuSolver,
    device: torch.device,
) -> torch.Tensor | None:
    """Return surface triangle indices ``[F, 3]`` (int32 on ``device``) for a deformable solver."""
    sf = getattr(solver, 'surface_faces', None)
    if sf is None and hasattr(solver, 'tets'):
        sf = extract_tet_surface_faces(solver.tets)
    elif sf is None:
        sf = getattr(solver, 'faces', getattr(solver, 'tris', None))
    if sf is None:
        return None
    return torch.as_tensor(sf, device=device, dtype=torch.int32).contiguous()


_OUTER_COUPLING_CUDA_BODY = r"""
__device__ __forceinline__ void rsc_rotate_tensor(const real_t R_m[9], const real_t T_in[9], real_t T_out[9]) {
    real_t tmp[9];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            tmp[r * 3 + c] = R_m[r * 3 + 0] * T_in[0 * 3 + c]
                           + R_m[r * 3 + 1] * T_in[1 * 3 + c]
                           + R_m[r * 3 + 2] * T_in[2 * 3 + c];
        }
    }
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            T_out[r * 3 + c] = tmp[r * 3 + 0] * R_m[c * 3 + 0]
                             + tmp[r * 3 + 1] * R_m[c * 3 + 1]
                             + tmp[r * 3 + 2] * R_m[c * 3 + 2];
        }
    }
}

extern "C" __global__ void fused_art_compliance_objects_kernel(
    int B, int n_b, int n_o, int N_all,
    const real_t* __restrict__ obj_x,
    const real_t* __restrict__ obj_inv_m,
    const real_t* __restrict__ obj_inv_I_loc,
    real_t* __restrict__ out_w6x6
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * n_o) return;
    int e = tid / n_o;
    int o = tid - e * n_o;

    real_t q[4] = {
        obj_x[tid * 7 + 3], obj_x[tid * 7 + 4], obj_x[tid * 7 + 5], obj_x[tid * 7 + 6]
    };
    real_t qn[4], Rm[9], Iw[9];
    unit4(q, qn);
    qto_mat(qn, Rm);
    rsc_rotate_tensor(Rm, obj_inv_I_loc + o * 9, Iw);
    real_t im = obj_inv_m[o];

    real_t* W = out_w6x6 + (e * N_all + n_b + o) * 36;
    #pragma unroll
    for (int k = 0; k < 36; ++k) W[k] = R(0.0);
    W[0 * 6 + 0] = im;
    W[1 * 6 + 1] = im;
    W[2 * 6 + 2] = im;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            W[(3 + r) * 6 + (3 + c)] = R(0.5) * (Iw[r * 3 + c] + Iw[c * 3 + r]);
        }
    }
}

extern "C" __global__ void fused_art_compliance_robot_kernel(
    int B, int n_b_world, int N_all, int n_tb, int nv,
    real_t dt_c, real_t reg,
    const real_t* __restrict__ world_x,
    const int* __restrict__ gb_ids,
    const real_t* __restrict__ com_spec,
    const real_t* __restrict__ anchor_b,
    const real_t* __restrict__ axis_loc,
    const real_t* __restrict__ mass,
    const real_t* __restrict__ I_body,
    const int* __restrict__ jt_code,
    const int* __restrict__ v_off,
    const uint8_t* __restrict__ desc_mask,
    const real_t* __restrict__ arm_diag,
    const real_t* __restrict__ kd_diag,
    const real_t* __restrict__ kp_diag,
    real_t* __restrict__ body_tmp,
    real_t* __restrict__ J_buf,
    real_t* __restrict__ H_ws,
    real_t* __restrict__ L_ws,
    real_t* __restrict__ X_ws,
    real_t* __restrict__ out_w6x6
) {
    int e = blockIdx.x;
    if (e >= B || n_tb <= 0 || nv <= 0) return;
    int tid = threadIdx.x;
    int bd = blockDim.x;

    real_t* bt_env = body_tmp + (size_t)(e * n_tb) * 27;
    real_t* J_e = J_buf + (size_t)(e * n_tb) * 6 * nv;
    real_t* He = H_ws + (size_t)(e * nv) * nv;
    real_t* L = L_ws + (size_t)(e * nv) * nv;
    int M = 6 * n_tb;
    real_t* X = X_ws + (size_t)(e * nv) * M;

    // Phase A: World COM/joint positions, axes, R_b, and I_w
    for (int b = tid; b < n_tb; b += bd) {
        int gb = gb_ids[b];
        const real_t* wx = world_x + (size_t)(e * n_b_world + gb) * 7;
        real_t p_spec[3] = {wx[0], wx[1], wx[2]};
        real_t q[4] = {wx[3], wx[4], wx[5], wx[6]};
        real_t qn[4], Rm[9], cm_w[3], an_w[3], ax_w[3], Iw[9];
        unit4(q, qn);
        qto_mat(qn, Rm);
        qrot(qn, com_spec + b * 3, cm_w);
        qrot(qn, anchor_b + b * 3, an_w);
        qrot(qn, axis_loc + b * 3, ax_w);
        rsc_rotate_tensor(Rm, I_body + b * 9, Iw);

        real_t* dst = bt_env + b * 27;
        dst[0] = p_spec[0] + cm_w[0]; dst[1] = p_spec[1] + cm_w[1]; dst[2] = p_spec[2] + cm_w[2];
        dst[3] = p_spec[0] + an_w[0]; dst[4] = p_spec[1] + an_w[1]; dst[5] = p_spec[2] + an_w[2];
        dst[6] = ax_w[0]; dst[7] = ax_w[1]; dst[8] = ax_w[2];
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            dst[9 + k] = Rm[k];
            dst[18 + k] = Iw[k];
        }
    }

    int j_total = n_tb * 6 * nv;
    for (int idx = tid; idx < j_total; idx += bd) J_e[idx] = R(0.0);
    __syncthreads();

    // Phase B: Assemble COM spatial Jacobian J [n_tb, 6, nv]
    for (int b = tid; b < n_tb; b += bd) {
        const real_t* p_com = bt_env + b * 27;
        real_t* J_b = J_e + b * 6 * nv;
        for (int j = 0; j < n_tb; ++j) {
            if (desc_mask[j * n_tb + b] == 0) continue;
            int jc = jt_code[j];
            if (jc == 0) continue;
            int vo = v_off[j];
            const real_t* j_bt = bt_env + j * 27;
            if (jc == 1) {
                const real_t* p_jnt = j_bt + 3;
                const real_t* ax_w = j_bt + 6;
                real_t r_rb[3] = {p_com[0] - p_jnt[0], p_com[1] - p_jnt[1], p_com[2] - p_jnt[2]};
                real_t j_lin[3];
                cross3(ax_w, r_rb, j_lin);
                J_b[0 * nv + vo] = j_lin[0];
                J_b[1 * nv + vo] = j_lin[1];
                J_b[2 * nv + vo] = j_lin[2];
                J_b[3 * nv + vo] = ax_w[0];
                J_b[4 * nv + vo] = ax_w[1];
                J_b[5 * nv + vo] = ax_w[2];
            } else if (jc == 2) {
                const real_t* ax_w = j_bt + 6;
                J_b[0 * nv + vo] = ax_w[0];
                J_b[1 * nv + vo] = ax_w[1];
                J_b[2 * nv + vo] = ax_w[2];
            } else if (jc == 3) {
                const real_t* p_jnt = j_bt + 3;
                const real_t* Rj = j_bt + 9;
                real_t r_fb[3] = {p_com[0] - p_jnt[0], p_com[1] - p_jnt[1], p_com[2] - p_jnt[2]};
                #pragma unroll
                for (int c = 0; c < 3; ++c) {
                    real_t e_w[3] = {Rj[0 * 3 + c], Rj[1 * 3 + c], Rj[2 * 3 + c]};
                    real_t jl[3];
                    cross3(e_w, r_fb, jl);
                    J_b[0 * nv + vo + c] = jl[0];
                    J_b[1 * nv + vo + c] = jl[1];
                    J_b[2 * nv + vo + c] = jl[2];
                    J_b[3 * nv + vo + c] = e_w[0];
                    J_b[4 * nv + vo + c] = e_w[1];
                    J_b[5 * nv + vo + c] = e_w[2];
                    J_b[0 * nv + vo + 3 + c] = e_w[0];
                    J_b[1 * nv + vo + 3 + c] = e_w[1];
                    J_b[2 * nv + vo + 3 + c] = e_w[2];
                }
            }
        }
    }
    __syncthreads();

    // Phase C: Symmetric joint-space inertia H = J^T M J + diag_eff
    int h_total = nv * nv;
    for (int idx = tid; idx < h_total; idx += bd) {
        int i = idx / nv;
        int j = idx - i * nv;
        if (j > i) continue;
        real_t sum = R(0.0);
        for (int b = 0; b < n_tb; ++b) {
            const real_t* J_b = J_e + b * 6 * nv;
            real_t mb = mass[b];
            sum += mb * (
                J_b[0 * nv + i] * J_b[0 * nv + j]
              + J_b[1 * nv + i] * J_b[1 * nv + j]
              + J_b[2 * nv + i] * J_b[2 * nv + j]
            );
            const real_t* Iw = bt_env + b * 27 + 18;
            real_t aj0 = J_b[3 * nv + j], aj1 = J_b[4 * nv + j], aj2 = J_b[5 * nv + j];
            real_t iw0 = Iw[0] * aj0 + Iw[1] * aj1 + Iw[2] * aj2;
            real_t iw1 = Iw[3] * aj0 + Iw[4] * aj1 + Iw[5] * aj2;
            real_t iw2 = Iw[6] * aj0 + Iw[7] * aj1 + Iw[8] * aj2;
            sum += J_b[3 * nv + i] * iw0 + J_b[4 * nv + i] * iw1 + J_b[5 * nv + i] * iw2;
        }
        if (i == j) {
            sum += arm_diag[i] + dt_c * kd_diag[i] + (dt_c * dt_c) * kp_diag[i] + reg;
        }
        He[i * nv + j] = sum;
        He[j * nv + i] = sum;
    }
    __syncthreads();

    // Phase D: Thread 0 Cholesky factorization H = L L^T
    if (tid == 0) {
        for (int i = 0; i < nv; ++i) {
            for (int j = 0; j <= i; ++j) {
                real_t s = R(0.5) * (He[i * nv + j] + He[j * nv + i]);
                for (int k = 0; k < j; ++k) s -= L[i * nv + k] * L[j * nv + k];
                if (i == j) {
                    L[i * nv + i] = r_sqrt(r_max(s, R(1e-20)));
                } else {
                    L[i * nv + j] = s / L[j * nv + j];
                }
            }
        }
    }
    __syncthreads();

    // Phase E: Solve L L^T X[:, col] = J^T[:, col] directly (no transpose copy!)
    for (int col = tid; col < M; col += bd) {
        int b_col = col / 6;
        int d_col = col - b_col * 6;
        const real_t* J_row = J_e + (b_col * 6 + d_col) * nv;
        for (int i = 0; i < nv; ++i) {
            real_t s = J_row[i];
            for (int k = 0; k < i; ++k) s -= L[i * nv + k] * X[k * M + col];
            X[i * M + col] = s / L[i * nv + i];
        }
        for (int i = nv - 1; i >= 0; --i) {
            real_t s = X[i * M + col];
            for (int k = i + 1; k < nv; ++k) s -= L[k * nv + i] * X[k * M + col];
            X[i * M + col] = s / L[i * nv + i];
        }
    }
    __syncthreads();

    // Phase F: Symmetric operational-space compliance W = J X -> out_w6x6
    int w_total = n_tb * 36;
    for (int idx = tid; idx < w_total; idx += bd) {
        int b = idx / 36;
        int rem = idx - b * 36;
        int r = rem / 6;
        int c = rem - r * 6;
        const real_t* J_b = J_e + b * 6 * nv;
        real_t w_rc = R(0.0), w_cr = R(0.0);
        for (int i = 0; i < nv; ++i) {
            w_rc += J_b[r * nv + i] * X[i * M + b * 6 + c];
            w_cr += J_b[c * nv + i] * X[i * M + b * 6 + r];
        }
        int gb = gb_ids[b];
        out_w6x6[(e * N_all + gb) * 36 + rem] = R(0.5) * (w_rc + w_cr);
    }
}

extern "C" __global__ void fused_gather_rigid_state_kernel(
    int B, int n_b, int n_o, int N_all, int compute_inv_I,
    const real_t* __restrict__ world_x,
    const real_t* __restrict__ world_v,
    const real_t* __restrict__ robot_com_local,
    const real_t* __restrict__ obj_x,
    const real_t* __restrict__ obj_v,
    const real_t* __restrict__ inv_I_loc,
    real_t* __restrict__ bx_out,
    real_t* __restrict__ bq_out,
    real_t* __restrict__ bv_out,
    real_t* __restrict__ binvI_out
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= B * N_all) return;
    int e = tid / N_all;
    int b = tid - e * N_all;

    real_t p_com[3], q[4], v_com[3], w_rb[3];
    if (b < n_b) {
        int off7 = (e * n_b + b) * 7;
        int off6 = (e * n_b + b) * 6;
        q[0] = world_x[off7 + 3]; q[1] = world_x[off7 + 4]; q[2] = world_x[off7 + 5]; q[3] = world_x[off7 + 6];
        real_t com_w[3];
        qrot(q, robot_com_local + b * 3, com_w);
        p_com[0] = world_x[off7 + 0] + com_w[0];
        p_com[1] = world_x[off7 + 1] + com_w[1];
        p_com[2] = world_x[off7 + 2] + com_w[2];
        w_rb[0] = world_v[off6 + 3]; w_rb[1] = world_v[off6 + 4]; w_rb[2] = world_v[off6 + 5];
        real_t wxcom[3];
        cross3(w_rb, com_w, wxcom);
        v_com[0] = world_v[off6 + 0] + wxcom[0];
        v_com[1] = world_v[off6 + 1] + wxcom[1];
        v_com[2] = world_v[off6 + 2] + wxcom[2];
    } else {
        int o = b - n_b;
        int off7 = (e * n_o + o) * 7;
        int off6 = (e * n_o + o) * 6;
        p_com[0] = obj_x[off7 + 0]; p_com[1] = obj_x[off7 + 1]; p_com[2] = obj_x[off7 + 2];
        q[0] = obj_x[off7 + 3]; q[1] = obj_x[off7 + 4]; q[2] = obj_x[off7 + 5]; q[3] = obj_x[off7 + 6];
        v_com[0] = obj_v[off6 + 0]; v_com[1] = obj_v[off6 + 1]; v_com[2] = obj_v[off6 + 2];
        w_rb[0] = obj_v[off6 + 3]; w_rb[1] = obj_v[off6 + 4]; w_rb[2] = obj_v[off6 + 5];
    }

    if (bx_out != nullptr) {
        bx_out[tid * 3 + 0] = p_com[0]; bx_out[tid * 3 + 1] = p_com[1]; bx_out[tid * 3 + 2] = p_com[2];
    }
    if (bq_out != nullptr) {
        bq_out[tid * 4 + 0] = q[0]; bq_out[tid * 4 + 1] = q[1]; bq_out[tid * 4 + 2] = q[2]; bq_out[tid * 4 + 3] = q[3];
    }
    if (bv_out != nullptr) {
        bv_out[tid * 6 + 0] = v_com[0]; bv_out[tid * 6 + 1] = v_com[1]; bv_out[tid * 6 + 2] = v_com[2];
        bv_out[tid * 6 + 3] = w_rb[0];  bv_out[tid * 6 + 4] = w_rb[1];  bv_out[tid * 6 + 5] = w_rb[2];
    }
    if (compute_inv_I && binvI_out != nullptr) {
        real_t qn[4], Rm[9];
        unit4(q, qn);
        qto_mat(qn, Rm);
        rsc_rotate_tensor(Rm, inv_I_loc + b * 9, binvI_out + tid * 9);
    }
}

extern "C" __global__ void fused_bv_eff_kernel(
    int total_b, real_t dt_c,
    const real_t* __restrict__ bv_pred,
    const real_t* __restrict__ w6x6,
    const real_t* __restrict__ w_est,
    real_t* __restrict__ bv_eff
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_b) return;
    const real_t* W = w6x6 + tid * 36;
    const real_t* we = w_est + tid * 6;
    const real_t* bp = bv_pred + tid * 6;
    real_t* out = bv_eff + tid * 6;
    #pragma unroll
    for (int r = 0; r < 6; ++r) {
        real_t dw = W[r*6+0]*we[0] + W[r*6+1]*we[1] + W[r*6+2]*we[2]
                  + W[r*6+3]*we[3] + W[r*6+4]*we[4] + W[r*6+5]*we[5];
        out[r] = bp[r] - dt_c * dw;
    }
}

extern "C" __global__ void fused_clip_wrench_accum_kernel(
    int total_b, int is_first,
    real_t max_f, real_t max_t,
    real_t* __restrict__ cw_buf,
    real_t* __restrict__ aw_buf,
    const real_t* __restrict__ w_est,
    real_t* __restrict__ w_new,
    real_t* __restrict__ r_cur,
    real_t* __restrict__ last_scw,
    real_t* __restrict__ last_saw,
    real_t* __restrict__ last_cw,
    real_t* __restrict__ last_aw,
    real_t* __restrict__ total_w
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_b) return;
    int off = tid * 6;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        real_t v_c = cw_buf[off + k];
        real_t v_a = aw_buf[off + k];
        if (k < 3 && max_f > R(0.0)) {
            v_c = r_clamp(v_c, -max_f, max_f);
            v_a = r_clamp(v_a, -max_f, max_f);
        } else if (k >= 3 && max_t > R(0.0)) {
            v_c = r_clamp(v_c, -max_t, max_t);
            v_a = r_clamp(v_a, -max_t, max_t);
        }
        cw_buf[off + k] = v_c;
        aw_buf[off + k] = v_a;
        w_new[off + k] = v_c;
        r_cur[off + k] = v_c - w_est[off + k];
        real_t co = v_c - v_a;
        last_scw[off + k] = co;
        last_saw[off + k] = v_a;
        if (is_first) {
            last_cw[off + k] = co;
            last_aw[off + k] = v_a;
            total_w[off + k] = v_c;
        } else {
            last_cw[off + k] += co;
            last_aw[off + k] += v_a;
            total_w[off + k] += v_c;
        }
    }
}

extern "C" __global__ void fused_aitken_update_single_kernel(
    int B, int N_all, int n_b, int n_o, int it_idx,
    real_t max_f, real_t max_t,
    const real_t* __restrict__ r_cur,
    real_t* __restrict__ r_prev,
    real_t* __restrict__ w_est,
    real_t* __restrict__ w_est_sum,
    real_t* __restrict__ aitken_om,
    real_t* __restrict__ body_w_ext,
    real_t* __restrict__ obj_w_ext
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= B) return;

    real_t om = aitken_om[e];
    int base = e * N_all * 6;
    if (it_idx >= 1) {
        real_t num = R(0.0), den = R(0.0), r2p = R(0.0);
        for (int k = 0; k < N_all * 6; ++k) {
            real_t rp = r_prev[base + k];
            real_t dr = r_cur[base + k] - rp;
            num += rp * dr;
            den += dr * dr;
            r2p += rp * rp;
        }
        bool valid_dr = den > (R(1e-16) * r2p + R(1e-24));
        real_t om_raw = valid_dr ? (-om * (num / r_max(den, R(1e-24)))) : R(1.0);
        om = r_clamp(om_raw, R(0.15), R(1.0));
        aitken_om[e] = om;
    }

    for (int b = 0; b < N_all; ++b) {
        int off = base + b * 6;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            real_t rc = r_cur[off + k];
            real_t wn = w_est[off + k] + om * rc;
            w_est[off + k] = wn;
            r_prev[off + k] = rc;
            real_t wc = wn;
            if (k < 3 && max_f > R(0.0)) wc = r_clamp(wc, -max_f, max_f);
            else if (k >= 3 && max_t > R(0.0)) wc = r_clamp(wc, -max_t, max_t);
            w_est_sum[off + k] = wc;
            if (b < n_b && body_w_ext != nullptr) {
                body_w_ext[(e * n_b + b) * 6 + k] = wc;
            } else if (b >= n_b && n_o > 0 && obj_w_ext != nullptr) {
                obj_w_ext[(e * n_o + (b - n_b)) * 6 + k] = wc;
            }
        }
    }
}

extern "C" __global__ void fused_aitken_accum_kernel(
    int B, int N_all, int is_first,
    const real_t* __restrict__ r_cur,
    const real_t* __restrict__ r_prev,
    real_t* __restrict__ aitken_num,
    real_t* __restrict__ aitken_den,
    real_t* __restrict__ aitken_r2p
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= B) return;
    int base = e * N_all * 6;
    real_t num = R(0.0), den = R(0.0), r2p = R(0.0);
    for (int k = 0; k < N_all * 6; ++k) {
        real_t rp = r_prev[base + k];
        real_t dr = r_cur[base + k] - rp;
        num += rp * dr;
        den += dr * dr;
        r2p += rp * rp;
    }
    if (is_first) {
        aitken_num[e] = num;
        aitken_den[e] = den;
        aitken_r2p[e] = r2p;
    } else {
        aitken_num[e] += num;
        aitken_den[e] += den;
        aitken_r2p[e] += r2p;
    }
}

extern "C" __global__ void fused_aitken_apply_entry_kernel(
    int B, int N_all, int update_om, int is_first,
    real_t max_f, real_t max_t, int is_last, int n_b, int n_o,
    const real_t* __restrict__ aitken_num,
    const real_t* __restrict__ aitken_den,
    const real_t* __restrict__ aitken_r2p,
    real_t* __restrict__ aitken_om,
    const real_t* __restrict__ r_cur,
    real_t* __restrict__ r_prev,
    real_t* __restrict__ w_est,
    real_t* __restrict__ w_est_sum,
    real_t* __restrict__ body_w_ext,
    real_t* __restrict__ obj_w_ext
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= B) return;
    real_t om = aitken_om[e];
    if (update_om) {
        real_t den = aitken_den[e];
        real_t r2p = aitken_r2p[e];
        bool valid_dr = den > (R(1e-16) * r2p + R(1e-24));
        real_t om_raw = valid_dr ? (-om * (aitken_num[e] / r_max(den, R(1e-24)))) : R(1.0);
        om = r_clamp(om_raw, R(0.15), R(1.0));
        aitken_om[e] = om;
    }
    int base = e * N_all * 6;
    for (int b = 0; b < N_all; ++b) {
        int off = base + b * 6;
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            real_t rc = r_cur[off + k];
            real_t wn = w_est[off + k] + om * rc;
            w_est[off + k] = wn;
            r_prev[off + k] = rc;
            real_t ws = is_first ? wn : (w_est_sum[off + k] + wn);
            if (is_last) {
                if (k < 3 && max_f > R(0.0)) ws = r_clamp(ws, -max_f, max_f);
                else if (k >= 3 && max_t > R(0.0)) ws = r_clamp(ws, -max_t, max_t);
                if (b < n_b && body_w_ext != nullptr) {
                    body_w_ext[(e * n_b + b) * 6 + k] = ws;
                } else if (b >= n_b && n_o > 0 && obj_w_ext != nullptr) {
                    obj_w_ext[(e * n_o + (b - n_b)) * 6 + k] = ws;
                }
            }
            w_est_sum[off + k] = ws;
        }
    }
}

extern "C" __global__ void fused_multi_copy_kernel(
    int n_pairs,
    const int64_t* __restrict__ dst_ptrs,
    const int64_t* __restrict__ src_ptrs,
    const int64_t* __restrict__ nbytes_arr
) {
    int p = blockIdx.x;
    if (p >= n_pairs) return;
    int64_t nb = nbytes_arr[p];
    if (nb <= 0) return;
    unsigned char* dst = (unsigned char*)(uint64_t)dst_ptrs[p];
    const unsigned char* src = (const unsigned char*)(uint64_t)src_ptrs[p];
    int tid = threadIdx.x;
    int bd = blockDim.x;
    if ((((uint64_t)dst_ptrs[p] | (uint64_t)src_ptrs[p]) & (uint64_t)3u) == 0u) {
        int64_t n4 = nb >> 2;
        uint32_t* d4 = (uint32_t*)dst;
        const uint32_t* s4 = (const uint32_t*)src;
        for (int64_t i = tid; i < n4; i += bd) d4[i] = s4[i];
        int64_t tail_start = n4 << 2;
        for (int64_t i = tail_start + tid; i < nb; i += bd) dst[i] = src[i];
    } else {
        for (int64_t i = tid; i < nb; i += bd) dst[i] = src[i];
    }
}
"""


def _compile_outer_coupling_module(use_fp64: bool):
    pre, _ = _build_continuum_preamble(ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0)), use_fp64)
    return _compile_continuum_module(
        pre + _OUTER_COUPLING_CUDA_BODY,
        'fg_rigid_soft_outer_v1',
        use_fp64=use_fp64,
        kernel_names=(
            'fused_art_compliance_objects_kernel',
            'fused_art_compliance_robot_kernel',
            'fused_gather_rigid_state_kernel',
            'fused_bv_eff_kernel',
            'fused_clip_wrench_accum_kernel',
            'fused_aitken_update_single_kernel',
            'fused_aitken_accum_kernel',
            'fused_aitken_apply_entry_kernel',
            'fused_multi_copy_kernel',
        ),
    )


@dataclass
class _RobotComplianceMeta:
    n_tb: int
    n_v: int
    bd: int
    gb_ids_i32: torch.Tensor      # [n_tb] int32
    com_spec: torch.Tensor        # [n_tb, 3]
    anchor_b: torch.Tensor        # [n_tb, 3]
    axis_loc: torch.Tensor        # [n_tb, 3]
    mass: torch.Tensor            # [n_tb]
    I_body: torch.Tensor          # [n_tb, 3, 3]
    jt_code_i32: torch.Tensor     # [n_tb] int32
    v_off_i32: torch.Tensor       # [n_tb] int32
    desc_u8: torch.Tensor         # [n_tb, n_tb] uint8
    arm_diag: torch.Tensor        # [n_v]
    kd_diag: torch.Tensor         # [n_v]
    kp_diag: torch.Tensor         # [n_v]
    body_tmp: torch.Tensor        # [B, n_tb, 27]
    J_buf: torch.Tensor           # [B, n_tb, 6, n_v]
    H_ws: torch.Tensor            # [B, n_v, n_v]
    L_ws: torch.Tensor            # [B, n_v, n_v]
    X_ws: torch.Tensor            # [B, n_v, 6 * n_tb]


class _ArticulatedComplianceEvaluator:
    """Zero-host-sync, CUDAGraph-safe fused NVRTC 6x6 COM spatial inverse inertia evaluator."""

    def __init__(self, world: UnifiedGpuWorld, outer_mod=None) -> None:
        self.world = world
        self.batch = int(world.batch)
        self.device = world.device
        self.dtype = world.dtype
        self.n_b = int(world.n_bodies)
        self.n_o = int(world.n_objects)
        self.n_all = self.n_b + self.n_o
        use_fp64 = self.dtype == torch.float64
        self._c_scalar = ctypes.c_double if use_fp64 else ctypes.c_float
        self._reg = 1e-14 if use_fp64 else 1e-10
        self._mod = outer_mod if outer_mod is not None else _compile_outer_coupling_module(use_fp64)

        scene = world.scene
        if self.n_o > 0:
            inv_m_list = [0.0 if bool(getattr(o, 'fixed', False)) else float(o.inv_mass) for o in scene.objects]
            inv_i_list = [
                np.zeros((3, 3), dtype=np.float64) if bool(getattr(o, 'fixed', False))
                else np.asarray(o.inv_inertia, dtype=np.float64).reshape(3, 3)
                for o in scene.objects
            ]
            self._obj_inv_m = torch.tensor(inv_m_list, device=self.device, dtype=self.dtype).contiguous()
            self._obj_inv_I_loc = torch.tensor(np.stack(inv_i_list, axis=0), device=self.device, dtype=self.dtype).contiguous()
        else:
            self._obj_inv_m = torch.empty((0,), device=self.device, dtype=self.dtype)
            self._obj_inv_I_loc = torch.empty((0, 3, 3), device=self.device, dtype=self.dtype)

        self._robots: list[_RobotComplianceMeta] = []
        covered: set[int] = set()
        for rsl in world.robot_slices:
            n_tb = int(rsl.body_count)
            n_v = int(rsl.v_count)
            if n_tb == 0 or n_v == 0:
                continue
            tb0 = int(rsl.body_start)
            vo0 = int(rsl.v_start)

            gb_ids_list: list[int] = []
            com_spec_list: list[tuple[float, float, float]] = []
            anc_list: list[tuple[float, float, float]] = []
            ax_list: list[tuple[float, float, float]] = []
            mass_list: list[float] = []
            ib_list: list[np.ndarray] = []
            jt_list: list[int] = []
            vo_list: list[int] = []

            desc = np.zeros((n_tb, n_tb), dtype=np.uint8)
            arm_l = [float(scene.armature[vo0 + k]) for k in range(n_v)]
            kd_l = [0.0] * n_v
            kp_l = [0.0] * n_v

            for b in range(n_tb):
                tb_g = tb0 + b
                gb_g = int(scene.tree_to_graph[tb_g])
                gb_ids_list.append(gb_g)
                covered.add(gb_g)
                ab_loc = tuple(float(v) for v in scene.anchor_b[tb_g])
                cm_loc = tuple(float(v) for v in scene.com[tb_g])
                com_spec_list.append((ab_loc[0] + cm_loc[0], ab_loc[1] + cm_loc[1], ab_loc[2] + cm_loc[2]))
                anc_list.append(ab_loc)
                ax_list.append(tuple(float(v) for v in scene.axis_local[tb_g]))
                mass_list.append(float(scene.mass[tb_g]))
                ib_list.append(np.asarray(scene.I_body[tb_g], dtype=np.float64).reshape(3, 3))

                cur = tb_g
                while cur >= tb0 and cur < tb0 + n_tb:
                    j = cur - tb0
                    desc[j, b] = 1
                    par_g = int(scene.parent[cur])
                    if par_g < tb0:
                        break
                    cur = par_g

                jt = int(scene.joint_type[tb_g])
                vo_loc = int(scene.v_offset[tb_g]) - vo0
                if jt == JOINT_REVOLUTE:
                    jt_list.append(1)
                elif jt == JOINT_PRISMATIC:
                    jt_list.append(2)
                elif jt == JOINT_FREE:
                    jt_list.append(3)
                else:
                    jt_list.append(0)
                vo_list.append(vo_loc)

                nvb = int(scene.n_v_body[tb_g])
                if nvb == 1:
                    kd_l[vo_loc] = float(scene.kd[tb_g])
                    aid_g = int(scene.act_idx_of_body[tb_g])
                    if aid_g >= 0 and int(scene.use_internal_pd[tb_g]) != 0:
                        kp_l[vo_loc] = float(scene.kp[tb_g])

            bd = 128 if (n_tb > 16 or n_v > 16) else 64
            self._robots.append(
                _RobotComplianceMeta(
                    n_tb=n_tb,
                    n_v=n_v,
                    bd=bd,
                    gb_ids_i32=torch.tensor(gb_ids_list, device=self.device, dtype=torch.int32).contiguous(),
                    com_spec=torch.tensor(com_spec_list, device=self.device, dtype=self.dtype).contiguous(),
                    anchor_b=torch.tensor(anc_list, device=self.device, dtype=self.dtype).contiguous(),
                    axis_loc=torch.tensor(ax_list, device=self.device, dtype=self.dtype).contiguous(),
                    mass=torch.tensor(mass_list, device=self.device, dtype=self.dtype).contiguous(),
                    I_body=torch.tensor(np.stack(ib_list, axis=0), device=self.device, dtype=self.dtype).contiguous(),
                    jt_code_i32=torch.tensor(jt_list, device=self.device, dtype=torch.int32).contiguous(),
                    v_off_i32=torch.tensor(vo_list, device=self.device, dtype=torch.int32).contiguous(),
                    desc_u8=torch.tensor(desc, device=self.device, dtype=torch.uint8).contiguous(),
                    arm_diag=torch.tensor(arm_l, device=self.device, dtype=self.dtype).contiguous(),
                    kd_diag=torch.tensor(kd_l, device=self.device, dtype=self.dtype).contiguous(),
                    kp_diag=torch.tensor(kp_l, device=self.device, dtype=self.dtype).contiguous(),
                    body_tmp=torch.empty((self.batch, n_tb, 27), device=self.device, dtype=self.dtype),
                    J_buf=torch.empty((self.batch, n_tb, 6, n_v), device=self.device, dtype=self.dtype),
                    H_ws=torch.empty((self.batch, n_v, n_v), device=self.device, dtype=self.dtype),
                    L_ws=torch.empty((self.batch, n_v, n_v), device=self.device, dtype=self.dtype),
                    X_ws=torch.empty((self.batch, n_v, 6 * n_tb), device=self.device, dtype=self.dtype),
                )
            )
        self._all_covered = (len(covered) + self.n_o == self.n_all)

    def eval_into(self, dt_c: float, out_w6x6: torch.Tensor) -> None:
        """Compute batched 6x6 COM spatial inverse inertia ``[B, N_all, 6, 6]`` strictly in-place."""
        B = self.batch
        if not self._all_covered:
            out_w6x6.zero_()
        if self.n_all == 0:
            return
        cs = self._c_scalar

        if self.n_o > 0:
            tot_o = B * self.n_o
            blocks_o = (tot_o + 255) // 256
            self._mod.launch(
                'fused_art_compliance_objects_kernel',
                (blocks_o, 1, 1), (256, 1, 1),
                [
                    ctypes.c_int(B), ctypes.c_int(self.n_b), ctypes.c_int(self.n_o), ctypes.c_int(self.n_all),
                    _ptr(self.world.obj_x), _ptr(self._obj_inv_m), _ptr(self._obj_inv_I_loc), _ptr(out_w6x6),
                ],
            )

        for rm in self._robots:
            self._mod.launch(
                'fused_art_compliance_robot_kernel',
                (B, 1, 1), (rm.bd, 1, 1),
                [
                    ctypes.c_int(B), ctypes.c_int(self.n_b), ctypes.c_int(self.n_all),
                    ctypes.c_int(rm.n_tb), ctypes.c_int(rm.n_v),
                    cs(dt_c), cs(self._reg),
                    _ptr(self.world.x), _ptr(rm.gb_ids_i32),
                    _ptr(rm.com_spec), _ptr(rm.anchor_b), _ptr(rm.axis_loc),
                    _ptr(rm.mass), _ptr(rm.I_body),
                    _ptr(rm.jt_code_i32), _ptr(rm.v_off_i32), _ptr(rm.desc_u8),
                    _ptr(rm.arm_diag), _ptr(rm.kd_diag), _ptr(rm.kp_diag),
                    _ptr(rm.body_tmp), _ptr(rm.J_buf), _ptr(rm.H_ws), _ptr(rm.L_ws), _ptr(rm.X_ws),
                    _ptr(out_w6x6),
                ],
            )


# ---------------------------------------------------------------------------
# RigidSoftUnifiedWorld
# ---------------------------------------------------------------------------
class RigidSoftUnifiedWorld:
    """Two-way coupled rigid-soft runtime uniting ``UnifiedGpuWorld`` & XPBD continuum FEM.

    Manages:
      * Exact rigid body COM state & world-frame ``body_inv_inertia`` computation
      * Exact OBB, capsule, and sphere collider extraction from ``UnifiedGpuWorld``
      * Bonded attachment registration onto XPBD ``SoftTetGpuSolver`` / ``ClothShellGpuSolver``
      * Zero-copy Newton's 3rd law contact & attachment wrench injection per substep
      * ``DeformableRenderState`` export for rendering / diagnostics
    """

    def __init__(
        self,
        world: UnifiedGpuWorld,
        *,
        coupling_substeps: int = 1,
        strong_coupling: bool = False,
        coupling_iters: int | None = None,
        coupling_omega: float = 0.65,
        use_articulated_compliance: bool | None = None,
        enable_soft_to_soft_contact: bool = False,
        enable_surface_contact: bool = True,
        use_cuda_graph: bool = False,
        max_wrench_force: float | None = None,
        max_wrench_torque: float | None = None,
    ) -> None:
        self.world = world
        self.batch = int(world.batch)
        self.dt = float(world.dt)
        self.device = world.device
        self.dtype = world.dtype
        self.coupling_substeps = max(1, int(coupling_substeps))
        self.strong_coupling = bool(strong_coupling)
        self.coupling_iters = max(
            1,
            int((4 if self.strong_coupling else 1) if coupling_iters is None else coupling_iters),
        )
        self.coupling_omega = float(coupling_omega)
        self.use_articulated_compliance = bool(
            self.strong_coupling if use_articulated_compliance is None else use_articulated_compliance
        )
        self.enable_soft_to_soft_contact = bool(enable_soft_to_soft_contact)
        self.enable_surface_contact = bool(enable_surface_contact)
        self.use_cuda_graph = bool(use_cuda_graph)

        if max_wrench_force is None:
            self.max_wrench_force = 0.0 if self.strong_coupling else 1000.0
        else:
            self.max_wrench_force = float(max_wrench_force)
        if max_wrench_torque is None:
            self.max_wrench_torque = 0.0 if self.strong_coupling else 200.0
        else:
            self.max_wrench_torque = float(max_wrench_torque)

        self._colliders = _WorldColliderTemplates(world)
        self._inv_inertia_local = _invert_local_inertias(world)
        self._outer_mod = _compile_outer_coupling_module(self.dtype == torch.float64)
        self._outer_cs = ctypes.c_double if self.dtype == torch.float64 else ctypes.c_float
        self._compliance_eval = _ArticulatedComplianceEvaluator(world, outer_mod=self._outer_mod)
        self._soft_entries: list[_SoftBodyEntry] = []
        self._multi_soft: MultiSoftContactGpuSolver | None = None

        n_all = int(world.n_bodies) + int(world.n_objects)
        self._n_all = n_all
        self._body_w6x6_buf = torch.zeros((self.batch, n_all, 6, 6), device=self.device, dtype=self.dtype)
        self._contact_wrench_buf = torch.zeros((self.batch, n_all, 6), device=self.device, dtype=self.dtype)
        self._attach_wrench_buf = torch.zeros((self.batch, n_all, 6), device=self.device, dtype=self.dtype)
        self._total_wrench_buf = torch.zeros((self.batch, n_all, 6), device=self.device, dtype=self.dtype)

        self.last_contact_wrench = torch.zeros((self.batch, n_all, 6), device=self.device, dtype=self.dtype)
        self.last_attachment_wrench = torch.zeros((self.batch, n_all, 6), device=self.device, dtype=self.dtype)
        self.last_wrench = torch.zeros((self.batch, n_all, 6), device=self.device, dtype=self.dtype)
        self.last_solver_contact_wrenches: list[torch.Tensor] = []
        self.last_solver_attach_wrenches: list[torch.Tensor] = []

        # Pre-allocated buffers for strong implicit fixed-point + Aitken coupling (zero alloc/sync)
        self._rigid_snap = self.world._snapshot_for_graph()
        self._snap_save_n, self._snap_save_dst, self._snap_save_src, self._snap_save_nb = self._build_snap_copy_meta(save=True)
        self._snap_rest_n, self._snap_rest_dst, self._snap_rest_src, self._snap_rest_nb = self._build_snap_copy_meta(save=False)
        self._soft_snaps: list[dict[str, torch.Tensor]] = []
        self._w_est_per: list[torch.Tensor] = []
        self._w_new_per: list[torch.Tensor] = []
        self._w_warm_per: list[torch.Tensor] = []
        self._r_cur_per: list[torch.Tensor] = []
        self._r_prev_per: list[torch.Tensor] = []
        self._w_est_sum = torch.zeros((self.batch, n_all, 6), device=self.device, dtype=self.dtype)
        self._bv_pred_buf = torch.zeros((self.batch, n_all, 6), device=self.device, dtype=self.dtype)
        self._bv_eff_buf = torch.zeros((self.batch, n_all, 6), device=self.device, dtype=self.dtype)
        self._bx0_buf = torch.zeros((self.batch, n_all, 3), device=self.device, dtype=self.dtype)
        self._bq0_buf = torch.zeros((self.batch, n_all, 4), device=self.device, dtype=self.dtype)
        if n_all > 0:
            self._bm0_buf = self.world._all_body_mass.to(device=self.device, dtype=self.dtype).contiguous()
        else:
            self._bm0_buf = torch.zeros((self.batch, 0), device=self.device, dtype=self.dtype)
        self._binvI0_buf = torch.zeros((self.batch, n_all, 3, 3), device=self.device, dtype=self.dtype)
        self._dw_tmp = torch.zeros((self.batch, n_all, 6, 1), device=self.device, dtype=self.dtype)
        self._aitken_om = torch.full((self.batch, 1, 1), self.coupling_omega, device=self.device, dtype=self.dtype)
        self._aitken_num = torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
        self._aitken_den = torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
        self._aitken_r2p = torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
        self._aitken_dr = torch.zeros((self.batch, n_all, 6), device=self.device, dtype=self.dtype)
        self._step_graphs: dict[tuple[int, float, int, int, bool, bool], torch.cuda.CUDAGraph] = {}

    def _build_snap_copy_meta(
        self,
        *,
        save: bool,
    ) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepack non-empty pointer pairs for single-launch fused rigid snapshot save/restore."""
        w = self.world
        s = self._rigid_snap
        pairs: list[tuple[torch.Tensor, torch.Tensor]] = [
            (w.q, s['q']),
            (w.qd, s['qd']),
            (w.x, s['x']),
            (w.v, s['v']),
            (w.joint_pos, s['joint_pos']),
            (w.joint_vel, s['joint_vel']),
            (w.joint_torque, s['joint_torque']),
            (w.body_contact_forces, s['body_f']),
            (w.foot_contact_forces, s['foot_f']),
            (w.eq_violation, s['eqC']),
            (w.eq_force, s['eqF']),
            (w.obj_x, s['obj_x']),
            (w.obj_v, s['obj_v']),
            (w.obj_contact_forces, s['obj_f']),
            (w.beam_x, s['beam_x']),
            (w.beam_v, s['beam_v']),
            (w.ten_state, s['ten_state']),
            (w.ten_tensions, s['ten_tensions']),
            (w.n_active_contacts, s['nc']),
            (w.max_penetration, s['mpen']),
            (w.failed_mask, s['failed']),
            (w._con_cache_cnt, s['cc_cnt']),
            (w._con_cache_key, s['cc_key']),
            (w._con_cache_data, s['cc_data']),
            (w._obj_sleep_t, s['sleep_t']),
            (w._obj_asleep_buf, s['asleep']),
        ]
        for r_idx, m in w._actuators.items():
            for live, buf in zip(
                (
                    m.i_q, m.di_q, m.omega_m, m.gear_play, m.temp, m.soc, m.v_bus, m.i_bus,
                    m.tau_out, m.tau_motor, m.p_elec, m.derate, m.r_wind, m.i_ref, m.engaged,
                ),
                s['acts'][r_idx],
            ):
                pairs.append((live, buf))

        dst_l: list[int] = []
        src_l: list[int] = []
        nb_l: list[int] = []
        for live, buf in pairs:
            if live.numel() <= 0:
                continue
            dst_t, src_t = (buf, live) if save else (live, buf)
            dst_l.append(int(dst_t.data_ptr()))
            src_l.append(int(src_t.data_ptr()))
            nb_l.append(int(dst_t.numel() * dst_t.element_size()))
        if not dst_l:
            z = torch.empty((0,), device=self.device, dtype=torch.int64)
            return 0, z, z, z
        return (
            len(dst_l),
            torch.tensor(dst_l, device=self.device, dtype=torch.int64).contiguous(),
            torch.tensor(src_l, device=self.device, dtype=torch.int64).contiguous(),
            torch.tensor(nb_l, device=self.device, dtype=torch.int64).contiguous(),
        )

    def resolve_body_id(self, body: int | str, kind: str = 'auto') -> int:
        """Resolve a body name or integer index into unified ``[0, n_bodies + n_objects)`` space."""
        if isinstance(body, (int, torch.SymInt)):
            idx = int(body)
            if not (0 <= idx < self._n_all):
                raise IndexError(f'Body index {idx} out of range [0, {self._n_all})')
            return idx

        name = str(body)
        if kind == 'body':
            return int(self.world.body_index(name))
        if kind == 'object':
            return int(self.world.n_bodies) + int(self.world.object_index(name))
        if kind != 'auto':
            raise ValueError(f"Unsupported kind={kind!r}; expected 'auto', 'body', or 'object'")

        try:
            return int(self.world.body_index(name))
        except (KeyError, ValueError):
            return int(self.world.n_bodies) + int(self.world.object_index(name))

    def _gather_rigid_state_into(
        self,
        bx_out: torch.Tensor | None,
        bq_out: torch.Tensor | None,
        bv_out: torch.Tensor | None,
        binvI_out: torch.Tensor | None,
        *,
        compute_inv_I: bool = True,
    ) -> None:
        if self._n_all == 0:
            return
        tot = self.batch * self._n_all
        blocks = (tot + 255) // 256
        w = self.world
        self._outer_mod.launch(
            'fused_gather_rigid_state_kernel',
            (blocks, 1, 1), (256, 1, 1),
            [
                ctypes.c_int(self.batch), ctypes.c_int(w.n_bodies), ctypes.c_int(w.n_objects),
                ctypes.c_int(self._n_all), ctypes.c_int(1 if (compute_inv_I and binvI_out is not None) else 0),
                _ptr(w.x), _ptr(w.v), _ptr(w._robot_com_local),
                _ptr(w.obj_x), _ptr(w.obj_v), _ptr(self._inv_inertia_local),
                _ptr(bx_out), _ptr(bq_out), _ptr(bv_out), _ptr(binvI_out),
            ],
        )

    def _gather_rigid_state(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather ``(body_x, body_q, body_v, body_mass, body_inv_inertia_world)``."""
        if self._n_all == 0:
            B = self.batch
            dev, dt_t = self.device, self.dtype
            return (
                torch.empty((B, 0, 3), device=dev, dtype=dt_t),
                torch.empty((B, 0, 4), device=dev, dtype=dt_t),
                torch.empty((B, 0, 6), device=dev, dtype=dt_t),
                torch.empty((B, 0), device=dev, dtype=dt_t),
                torch.empty((B, 0, 3, 3), device=dev, dtype=dt_t),
            )
        self._gather_rigid_state_into(
            self._bx0_buf, self._bq0_buf, self._bv_pred_buf, self._binvI0_buf, compute_inv_I=True
        )
        return (
            self._bx0_buf,
            self._bq0_buf,
            self._bv_pred_buf,
            self._bm0_buf,
            self._binvI0_buf,
        )

    def _normalize_specs(
        self,
        attachment_specs: BondedAttachmentSpec
        | dict[str, Any]
        | Sequence[BondedAttachmentSpec | dict[str, Any]]
        | None,
    ) -> list[BondedAttachmentSpec]:
        if attachment_specs is None:
            return []
        if isinstance(attachment_specs, (BondedAttachmentSpec, dict)):
            raw_list = [attachment_specs]
        else:
            raw_list = list(attachment_specs)

        out: list[BondedAttachmentSpec] = []
        for item in raw_list:
            if isinstance(item, BondedAttachmentSpec):
                out.append(item)
            elif isinstance(item, dict):
                out.append(BondedAttachmentSpec(**item))
            else:
                raise TypeError(f'Unsupported attachment spec type: {type(item).__name__}')
        return out

    def attach_soft_body(
        self,
        solver: SoftTetGpuSolver | ClothShellGpuSolver,
        attachment_specs: BondedAttachmentSpec
        | dict[str, Any]
        | Sequence[BondedAttachmentSpec | dict[str, Any]]
        | None = None,
        *,
        substeps: int | None = None,
        body_mu: float = 0.8,
        body_restitution: float = 0.0,
        body_k: float | None = None,
        body_c: float | None = None,
        collide_with_attached_bodies: bool = False,
        ext_force_fn: Callable[
            [SoftTetGpuSolver | ClothShellGpuSolver, torch.Tensor, torch.Tensor, torch.Tensor, float],
            torch.Tensor | None,
        ]
        | None = None,
    ) -> int:
        """Register a deformable solver and optional bonded rigid-body attachments.

        Returns the integer solver index inside ``RigidSoftUnifiedWorld``.
        """
        specs = self._normalize_specs(attachment_specs)
        body_x0, body_q0, _, _, _ = self._gather_rigid_state()
        com_local = self.world._robot_com_local

        att_v_parts: list[torch.Tensor] = []
        att_b_parts: list[torch.Tensor] = []
        att_off_parts: list[torch.Tensor] = []
        compliances: list[float] = []

        for sp in specs:
            vids = torch.as_tensor(sp.vertex_ids, device=self.device, dtype=torch.int32).reshape(-1)
            n_att = int(vids.numel())
            if n_att == 0:
                continue
            bid = self.resolve_body_id(sp.body, kind=sp.kind)
            bids = torch.full((n_att,), bid, device=self.device, dtype=torch.int32)

            if sp.local_offsets is None:
                p_rest = solver.rest_verts[vids.long()].to(device=self.device, dtype=solver.dtype)
                pb = body_x0[0, bid, :].to(dtype=solver.dtype)
                qb = body_q0[0, bid, :].to(dtype=solver.dtype)
                delta = p_rest - pb[None, :]
                offs = quat_rotate(quat_conj(qb)[None, :].expand(n_att, 4), delta)
            else:
                offs = torch.as_tensor(sp.local_offsets, device=self.device, dtype=solver.dtype).reshape(n_att, 3)
                if sp.frame == 'link' and bid < int(self.world.n_bodies):
                    offs = offs - com_local[bid].to(device=self.device, dtype=solver.dtype)[None, :]
                elif sp.frame not in ('com', 'link'):
                    raise ValueError(f"Unsupported frame={sp.frame!r}; expected 'com' or 'link'")

            att_v_parts.append(vids)
            att_b_parts.append(bids)
            att_off_parts.append(offs)
            compliances.append(float(sp.compliance))

        if att_v_parts:
            all_v = torch.cat(att_v_parts, dim=0).contiguous()
            all_b = torch.cat(att_b_parts, dim=0).contiguous()
            all_off = torch.cat(att_off_parts, dim=0).contiguous()
            comp = compliances[0]
            if any(abs(c - comp) > 1e-12 for c in compliances):
                raise ValueError(f'All attachments on one solver share scalar compliance; got {compliances}')
            solver.attach_to_rigid_bodies(all_v, all_b, all_off, compliance=comp)
            attached_ids = tuple(sorted({int(x) for x in all_b.tolist()}))
            att_vids_ref, att_bids_ref, att_local_ref = all_v, all_b, all_off
        elif getattr(solver, 'has_rigid_attachments', False):
            # Support solvers whose attach_to_rigid_bodies() was already called directly
            att = getattr(solver, '_att', None)
            av = getattr(solver, '_att_v', None)
            if av is None and att is not None:
                av = getattr(att, 'att_vert_ids', None)
            ab = getattr(solver, '_att_b', None)
            if ab is None and att is not None:
                ab = getattr(att, 'att_body_ids', None)
            al = getattr(solver, '_att_local', None)
            if al is None and att is not None:
                al = getattr(att, 'att_local_offsets', None)
            attached_ids = tuple(sorted({int(x) for x in ab.tolist()})) if ab is not None and ab.numel() > 0 else ()
            att_vids_ref, att_bids_ref, att_local_ref = av, ab, al
        else:
            attached_ids = ()
            att_vids_ref, att_bids_ref, att_local_ref = None, None, None

        # Pre-filter colliders so bonded vertices never collide-fight their host rigid body
        c = self._colliders
        sol_radii = c.base_radii.clone()
        attached_set = set(attached_ids) if not collide_with_attached_bodies else set()
        for aid in attached_set:
            sol_radii[aid] = 0.0

        if c.n_caps > 0 and attached_set:
            keep_c = torch.tensor(
                [int(o) not in attached_set for o in c.cap_owner.tolist()],
                device=self.device,
                dtype=torch.bool,
            )
            if not bool(keep_c.all().item()):
                cap_keep_idx = torch.nonzero(keep_c, as_tuple=False).reshape(-1).to(dtype=torch.long)
                n_ck = int(cap_keep_idx.numel())
                cap_pa_buf = torch.empty((self.batch, n_ck, 3), device=self.device, dtype=solver.dtype)
                cap_pb_buf = torch.empty((self.batch, n_ck, 3), device=self.device, dtype=solver.dtype)
                cap_r = c.cap_radii[cap_keep_idx].contiguous()
                cap_o = c.cap_owner[cap_keep_idx].contiguous()
            else:
                cap_keep_idx = cap_pa_buf = cap_pb_buf = None
                cap_r = c.cap_radii
                cap_o = c.cap_owner
        else:
            cap_keep_idx = cap_pa_buf = cap_pb_buf = None
            cap_r = c.cap_radii
            cap_o = c.cap_owner

        if c.n_boxes > 0 and attached_set:
            keep_b = torch.tensor(
                [int(o) not in attached_set for o in c.box_owner.tolist()],
                device=self.device,
                dtype=torch.bool,
            )
            if not bool(keep_b.all().item()):
                box_keep_idx = torch.nonzero(keep_b, as_tuple=False).reshape(-1).to(dtype=torch.long)
                n_bk = int(box_keep_idx.numel())
                box_p_buf = torch.empty((self.batch, n_bk, 3), device=self.device, dtype=solver.dtype)
                box_q_buf = torch.empty((self.batch, n_bk, 4), device=self.device, dtype=solver.dtype)
                box_h = c.box_half[box_keep_idx].contiguous()
                box_o = c.box_owner[box_keep_idx].contiguous()
            else:
                box_keep_idx = box_p_buf = box_q_buf = None
                box_h = c.box_half
                box_o = c.box_owner
        else:
            box_keep_idx = box_p_buf = box_q_buf = None
            box_h = c.box_half
            box_o = c.box_owner

        entry = _SoftBodyEntry(
            solver=solver,
            substeps=substeps,
            body_mu=float(body_mu),
            body_restitution=float(body_restitution),
            body_k=None if body_k is None else float(body_k),
            body_c=None if body_c is None else float(body_c),
            radii=sol_radii.to(dtype=solver.dtype)[None, :].expand(self.batch, -1).contiguous(),
            cap_keep_idx=cap_keep_idx,
            cap_pa_buf=cap_pa_buf,
            cap_pb_buf=cap_pb_buf,
            cap_radii=cap_r.to(dtype=solver.dtype),
            cap_owner=cap_o,
            box_keep_idx=box_keep_idx,
            box_p_buf=box_p_buf,
            box_q_buf=box_q_buf,
            box_half=box_h.to(dtype=solver.dtype),
            box_owner=box_o,
            attached_bodies=attached_ids,
            att_vids=att_vids_ref,
            att_bids=att_bids_ref,
            att_local=att_local_ref,
            surface_faces=_extract_surface_faces(solver, self.device),
            cw_buf=torch.zeros((self.batch, self._n_all, 6), device=self.device, dtype=solver.dtype),
            aw_buf=torch.zeros((self.batch, self._n_all, 6), device=self.device, dtype=solver.dtype),
            ext_force_fn=ext_force_fn,
        )
        self._soft_entries.append(entry)
        self.last_solver_contact_wrenches.append(
            torch.zeros((self.batch, self._n_all, 6), device=self.device, dtype=self.dtype)
        )
        self.last_solver_attach_wrenches.append(
            torch.zeros((self.batch, self._n_all, 6), device=self.device, dtype=self.dtype)
        )
        self._soft_snaps.append(solver.alloc_step_snapshot())
        self._w_est_per.append(torch.zeros((self.batch, self._n_all, 6), device=self.device, dtype=self.dtype))
        self._w_new_per.append(torch.zeros((self.batch, self._n_all, 6), device=self.device, dtype=self.dtype))
        self._w_warm_per.append(torch.zeros((self.batch, self._n_all, 6), device=self.device, dtype=self.dtype))
        self._r_cur_per.append(torch.zeros((self.batch, self._n_all, 6), device=self.device, dtype=self.dtype))
        self._r_prev_per.append(torch.zeros((self.batch, self._n_all, 6), device=self.device, dtype=self.dtype))
        if self.enable_soft_to_soft_contact and len(self._soft_entries) >= 2:
            mu_ms = max(0.7, max(float(entry_i.body_mu) for entry_i in self._soft_entries))
            self._multi_soft = MultiSoftContactGpuSolver(
                [entry_i.solver for entry_i in self._soft_entries],
                contact_radius=0.004,
                mu=mu_ms,
                iters=4,
            )
        self._step_graphs.clear()
        return len(self._soft_entries) - 1

    add_soft_body = attach_soft_body

    def clear_cuda_graphs(self) -> None:
        """Release cached step CUDAGraphs."""
        self._step_graphs.clear()

    def clear_soft_attachments(self, solver_idx: int | None = None) -> None:
        """Clear bonded attachments on one registered soft solver or all registered solvers."""
        entries = self._soft_entries if solver_idx is None else [self._soft_entries[int(solver_idx)]]
        for e in entries:
            e.solver.clear_rigid_attachments()
            e.attached_bodies = ()
            e.att_vids = None
            e.att_bids = None
            e.att_local = None
        self._step_graphs.clear()

    def attachment_tracking_error(self, solver_idx: int = 0) -> torch.Tensor:
        """Return max Euclidean bonded attachment drift ``[B]`` in meters."""
        e = self._soft_entries[int(solver_idx)]
        if e.att_vids is None or e.att_vids.numel() == 0:
            return torch.zeros((self.batch,), device=self.device, dtype=self.dtype)

        body_x, body_q, _, _, _ = self._gather_rigid_state()
        v_pos = e.solver.x[:, e.att_vids.long(), :]
        b_idx = e.att_bids.long()
        bx = body_x[:, b_idx, :]
        bq = body_q[:, b_idx, :]
        loc = e.att_local[None].expand(self.batch, e.att_vids.numel(), 3).to(dtype=self.dtype)
        p_tgt = bx + quat_rotate(bq, loc)
        return torch.linalg.vector_norm(v_pos.to(dtype=self.dtype) - p_tgt, dim=-1).amax(dim=-1)

    def reset(self) -> None:
        """Reset rigid world, all coupled soft solvers, and external wrench buffers."""
        self.world.reset()
        for e in self._soft_entries:
            e.solver.reset()
        self._zero_wrenches()

    def reset_envs(self, env_mask: torch.Tensor | Sequence[bool] | None) -> None:
        """Selectively reset masked environments across rigid world and soft solvers."""
        if env_mask is None:
            self.reset()
            return
        m = torch.as_tensor(env_mask, device=self.device, dtype=torch.bool).reshape(self.batch)
        self.world.reset_envs(m)
        for e in self._soft_entries:
            e.solver.reset_envs(m)
        m6 = m[:, None, None]
        self._contact_wrench_buf.masked_fill_(m6, 0.0)
        self._attach_wrench_buf.masked_fill_(m6, 0.0)
        self._total_wrench_buf.masked_fill_(m6, 0.0)
        self.last_contact_wrench.masked_fill_(m6, 0.0)
        self.last_attachment_wrench.masked_fill_(m6, 0.0)
        self.last_wrench.masked_fill_(m6, 0.0)
        for buf in self.last_solver_contact_wrenches:
            buf.masked_fill_(m6, 0.0)
        for buf in self.last_solver_attach_wrenches:
            buf.masked_fill_(m6, 0.0)
        for lst in (self._w_est_per, self._w_new_per, self._w_warm_per, self._r_cur_per, self._r_prev_per):
            for buf in lst:
                buf.masked_fill_(m6, 0.0)
        self._w_est_sum.masked_fill_(m6, 0.0)
        self._aitken_om.masked_fill_(m6, self.coupling_omega)
        if self.world.n_bodies > 0:
            self.world.body_wrench_ext.masked_fill_(m6, 0.0)
        if self.world.n_objects > 0:
            self.world.obj_wrench_ext.masked_fill_(m6, 0.0)

    def _zero_wrenches(self) -> None:
        self._contact_wrench_buf.zero_()
        self._attach_wrench_buf.zero_()
        self._total_wrench_buf.zero_()
        self.last_contact_wrench.zero_()
        self.last_attachment_wrench.zero_()
        self.last_wrench.zero_()
        for buf in self.last_solver_contact_wrenches:
            buf.zero_()
        for buf in self.last_solver_attach_wrenches:
            buf.zero_()
        for lst in (self._w_est_per, self._w_new_per, self._w_warm_per, self._r_cur_per, self._r_prev_per):
            for buf in lst:
                buf.zero_()
        self._w_est_sum.zero_()
        self._aitken_om.fill_(self.coupling_omega)
        if self.world.n_bodies > 0:
            self.world.body_wrench_ext.zero_()
        if self.world.n_objects > 0:
            self.world.obj_wrench_ext.zero_()

    def _clip_wrench(self, w: torch.Tensor) -> None:
        """Clamp force and torque vectors cleanly without changing their direction when below bound."""
        if self.max_wrench_force > 0.0:
            w[:, :, :3].clamp_(-self.max_wrench_force, self.max_wrench_force)
        if self.max_wrench_torque > 0.0:
            w[:, :, 3:6].clamp_(-self.max_wrench_torque, self.max_wrench_torque)

    def _save_rigid_snap(self) -> None:
        """Save live rigid UnifiedGpuWorld state into pre-allocated ``_rigid_snap`` via 1 fused launch."""
        if self._snap_save_n > 0:
            self._outer_mod.launch(
                'fused_multi_copy_kernel',
                (self._snap_save_n, 1, 1), (256, 1, 1),
                [
                    ctypes.c_int(self._snap_save_n),
                    _ptr(self._snap_save_dst),
                    _ptr(self._snap_save_src),
                    _ptr(self._snap_save_nb),
                ],
            )

    def _restore_rigid_snap(self) -> None:
        if self._snap_rest_n > 0:
            self._outer_mod.launch(
                'fused_multi_copy_kernel',
                (self._snap_rest_n, 1, 1), (256, 1, 1),
                [
                    ctypes.c_int(self._snap_rest_n),
                    _ptr(self._snap_rest_dst),
                    _ptr(self._snap_rest_src),
                    _ptr(self._snap_rest_nb),
                ],
            )

    def _snapshot_all_for_graph(self) -> dict[str, Any]:
        """Clone all mutable rigid/soft state into independent snapshot buffers for CUDAGraph capture."""
        soft_snaps: list[dict[str, torch.Tensor]] = []
        for e in self._soft_entries:
            sp = e.solver.alloc_step_snapshot()
            e.solver.save_step_snapshot(sp)
            soft_snaps.append(sp)
        return {
            'rigid': self.world._snapshot_for_graph(),
            'body_wrench_ext': self.world.body_wrench_ext.clone() if self.world.n_bodies > 0 else None,
            'obj_wrench_ext': self.world.obj_wrench_ext.clone() if self.world.n_objects > 0 else None,
            'soft': soft_snaps,
            'w_warm': [w.clone() for w in self._w_warm_per],
            'last_w': self.last_wrench.clone(),
            'last_cw': self.last_contact_wrench.clone(),
            'last_aw': self.last_attachment_wrench.clone(),
            'last_scw': [t.clone() for t in self.last_solver_contact_wrenches],
            'last_saw': [t.clone() for t in self.last_solver_attach_wrenches],
        }

    def _restore_all_from_snapshot(self, snap: dict[str, Any]) -> None:
        """Restore live rigid/soft state in-place after CUDAGraph warmup or capture."""
        self.world._restore_from_snapshot(snap['rigid'])
        if snap['body_wrench_ext'] is not None:
            self.world.body_wrench_ext.copy_(snap['body_wrench_ext'])
        if snap['obj_wrench_ext'] is not None:
            self.world.obj_wrench_ext.copy_(snap['obj_wrench_ext'])
        for e, sp in zip(self._soft_entries, snap['soft']):
            e.solver.restore_step_snapshot(sp)
        for dst, src in zip(self._w_warm_per, snap['w_warm']):
            dst.copy_(src)
        self.last_wrench.copy_(snap['last_w'])
        self.last_contact_wrench.copy_(snap['last_cw'])
        self.last_attachment_wrench.copy_(snap['last_aw'])
        for dst, src in zip(self.last_solver_contact_wrenches, snap['last_scw']):
            dst.copy_(src)
        for dst, src in zip(self.last_solver_attach_wrenches, snap['last_saw']):
            dst.copy_(src)

    def _entry_colliders(
        self,
        e: _SoftBodyEntry,
        caps_world: tuple[torch.Tensor, torch.Tensor] | None,
        boxes_world: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
    ]:
        sol_dtype = e.solver.dtype
        caps_arg = None
        if caps_world is not None and e.cap_owner.numel() > 0:
            pa, pb = caps_world
            if e.cap_keep_idx is not None:
                assert e.cap_pa_buf is not None and e.cap_pb_buf is not None
                if sol_dtype == pa.dtype:
                    torch.index_select(pa, 1, e.cap_keep_idx, out=e.cap_pa_buf)
                    torch.index_select(pb, 1, e.cap_keep_idx, out=e.cap_pb_buf)
                else:
                    e.cap_pa_buf.copy_(torch.index_select(pa, 1, e.cap_keep_idx).to(dtype=sol_dtype))
                    e.cap_pb_buf.copy_(torch.index_select(pb, 1, e.cap_keep_idx).to(dtype=sol_dtype))
                pa_use, pb_use = e.cap_pa_buf, e.cap_pb_buf
            else:
                pa_use = pa if sol_dtype == pa.dtype else pa.to(dtype=sol_dtype)
                pb_use = pb if sol_dtype == pb.dtype else pb.to(dtype=sol_dtype)
            caps_arg = (pa_use, pb_use, e.cap_radii, e.cap_owner)

        boxes_arg = None
        if boxes_world is not None and e.box_owner.numel() > 0:
            bp, bq = boxes_world
            if e.box_keep_idx is not None:
                assert e.box_p_buf is not None and e.box_q_buf is not None
                if sol_dtype == bp.dtype:
                    torch.index_select(bp, 1, e.box_keep_idx, out=e.box_p_buf)
                    torch.index_select(bq, 1, e.box_keep_idx, out=e.box_q_buf)
                else:
                    e.box_p_buf.copy_(torch.index_select(bp, 1, e.box_keep_idx).to(dtype=sol_dtype))
                    e.box_q_buf.copy_(torch.index_select(bq, 1, e.box_keep_idx).to(dtype=sol_dtype))
                bp_use, bq_use = e.box_p_buf, e.box_q_buf
            else:
                bp_use = bp if sol_dtype == bp.dtype else bp.to(dtype=sol_dtype)
                bq_use = bq if sol_dtype == bq.dtype else bq.to(dtype=sol_dtype)
            boxes_arg = (bp_use, bq_use, e.box_half, e.box_owner)

        return caps_arg, boxes_arg

    def _step_substep(self, dt_c: float) -> None:
        n_b, n_o = int(self.world.n_bodies), int(self.world.n_objects)
        use_tau = (self.world.n_v > 0)
        use_bw = (n_b > 0)
        use_ow = (n_o > 0)

        if self.coupling_iters <= 1 or self._n_all == 0 or not self._soft_entries:
            body_x, body_q, body_v, body_mass, body_inv_inertia = self._gather_rigid_state()
            link_p, link_q = self._colliders.world_poses()
            caps_world, boxes_world = self._colliders.eval_colliders(link_p, link_q)

            w6_arg: torch.Tensor | None = None
            if self.use_articulated_compliance and self._n_all > 0:
                self._compliance_eval.eval_into(dt_c, self._body_w6x6_buf)
                w6_arg = self._body_w6x6_buf

            self._total_wrench_buf.zero_()
            self.last_contact_wrench.zero_()
            self.last_attachment_wrench.zero_()

            for idx, e in enumerate(self._soft_entries):
                sol = e.solver
                caps_arg, boxes_arg = self._entry_colliders(e, caps_world, boxes_world)

                ext_f = None
                if e.ext_force_fn is not None:
                    ext_f = e.ext_force_fn(sol, body_x, body_q, body_v, dt_c)
                    if ext_f is not None:
                        ext_f = ext_f.to(dtype=sol.dtype)

                cw_arg = e.cw_buf if self._n_all > 0 else None
                aw_arg = e.aw_buf if self._n_all > 0 else None
                sol.step(
                    dt_c,
                    substeps=e.substeps,
                    ext_forces=ext_f,
                    body_x=body_x.to(dtype=sol.dtype) if self._n_all > 0 else None,
                    body_v=body_v.to(dtype=sol.dtype) if self._n_all > 0 else None,
                    body_radii=e.radii if self._n_all > 0 else None,
                    body_mass=body_mass.to(dtype=sol.dtype) if self._n_all > 0 else None,
                    capsules=caps_arg,
                    boxes=boxes_arg,
                    body_mu=e.body_mu,
                    body_restitution=e.body_restitution,
                    body_k=e.body_k,
                    body_c=e.body_c,
                    wrench_out=cw_arg,
                    body_q=body_q.to(dtype=sol.dtype) if self._n_all > 0 else None,
                    body_inv_inertia=body_inv_inertia.to(dtype=sol.dtype) if self._n_all > 0 else None,
                    body_inv_spatial_inertia=w6_arg.to(dtype=sol.dtype) if w6_arg is not None else None,
                    attachment_wrench_out=aw_arg,
                    enable_surface_contact=self.enable_surface_contact,
                )

                if self._n_all > 0:
                    cw_total = e.cw_buf.to(dtype=self.dtype)
                    aw = e.aw_buf.to(dtype=self.dtype)
                    self._clip_wrench(cw_total)
                    self._clip_wrench(aw)
                    contact_only = cw_total - aw
                    self.last_solver_contact_wrenches[idx].copy_(contact_only)
                    self.last_solver_attach_wrenches[idx].copy_(aw)
                    self.last_contact_wrench.add_(contact_only)
                    self.last_attachment_wrench.add_(aw)
                    self._total_wrench_buf.add_(cw_total)

            self.last_wrench.copy_(self._total_wrench_buf)
            if n_b > 0:
                self.world.body_wrench_ext[:, :n_b, :].copy_(self._total_wrench_buf[:, :n_b, :])
            if n_o > 0:
                self.world.obj_wrench_ext[:, :n_o, :].copy_(self._total_wrench_buf[:, n_b:n_b + n_o, :])

            self.world._run_coupled_body_step(1, dt_c, use_tau, use_bw, use_ow)
            if self._multi_soft is not None:
                self._multi_soft.solve(dt_c)
            return

        # Strong Implicit Coupling + Articulated 6x6 Operational-Space Compliance + Aitken Relaxation
        self._save_rigid_snap()
        for idx, e in enumerate(self._soft_entries):
            e.solver.save_step_snapshot(self._soft_snaps[idx])

        self._gather_rigid_state_into(
            self._bx0_buf, self._bq0_buf, None, self._binvI0_buf, compute_inv_I=True
        )
        link_p0, link_q0 = self._colliders.world_poses()
        caps_world0, boxes_world0 = self._colliders.eval_colliders(link_p0, link_q0)
        self._compliance_eval.eval_into(dt_c, self._body_w6x6_buf)

        n_soft = len(self._soft_entries)
        tot_b = self.batch * self._n_all
        b_blocks = (tot_b + 255) // 256
        e_blocks = (self.batch + 255) // 256
        cs = self._outer_cs
        c_max_f = cs(self.max_wrench_force)
        c_max_t = cs(self.max_wrench_torque)
        all_same_dtype = all(e.solver.dtype == self.dtype for e in self._soft_entries)

        self._w_est_sum.zero_()
        for idx in range(n_soft):
            self._w_est_per[idx].copy_(self._w_warm_per[idx])
            self._w_est_sum.add_(self._w_est_per[idx])
        self._clip_wrench(self._w_est_sum)
        self._aitken_om.fill_(self.coupling_omega)

        for it in range(self.coupling_iters):
            self._restore_rigid_snap()
            if n_b > 0:
                self.world.body_wrench_ext[:, :n_b, :].copy_(self._w_est_sum[:, :n_b, :])
            if n_o > 0:
                self.world.obj_wrench_ext[:, :n_o, :].copy_(self._w_est_sum[:, n_b:n_b + n_o, :])

            self.world._run_coupled_body_step(1, dt_c, use_tau, use_bw, use_ow)
            self._gather_rigid_state_into(
                None, None, self._bv_pred_buf, None, compute_inv_I=False
            )

            if not all_same_dtype:
                self._total_wrench_buf.zero_()
                self.last_contact_wrench.zero_()
                self.last_attachment_wrench.zero_()

            for idx, e in enumerate(self._soft_entries):
                sol = e.solver
                sol.restore_step_snapshot(self._soft_snaps[idx])

                # Remove solver idx's own linearized compliance kick so its reaction is never double-counted
                self._outer_mod.launch(
                    'fused_bv_eff_kernel',
                    (b_blocks, 1, 1), (256, 1, 1),
                    [
                        ctypes.c_int(tot_b), cs(dt_c),
                        _ptr(self._bv_pred_buf), _ptr(self._body_w6x6_buf),
                        _ptr(self._w_est_per[idx]), _ptr(self._bv_eff_buf),
                    ],
                )
                caps_arg, boxes_arg = self._entry_colliders(e, caps_world0, boxes_world0)

                ext_f = None
                if e.ext_force_fn is not None:
                    ext_f = e.ext_force_fn(sol, self._bx0_buf, self._bq0_buf, self._bv_eff_buf, dt_c)
                    if ext_f is not None:
                        ext_f = ext_f.to(dtype=sol.dtype)

                same_dt = (sol.dtype == self.dtype)
                sol.step(
                    dt_c,
                    substeps=e.substeps,
                    ext_forces=ext_f,
                    body_x=self._bx0_buf if same_dt else self._bx0_buf.to(dtype=sol.dtype),
                    body_v=self._bv_eff_buf if same_dt else self._bv_eff_buf.to(dtype=sol.dtype),
                    body_radii=e.radii,
                    body_mass=self._bm0_buf if same_dt else self._bm0_buf.to(dtype=sol.dtype),
                    capsules=caps_arg,
                    boxes=boxes_arg,
                    body_mu=e.body_mu,
                    body_restitution=e.body_restitution,
                    body_k=e.body_k,
                    body_c=e.body_c,
                    wrench_out=e.cw_buf,
                    body_q=self._bq0_buf if same_dt else self._bq0_buf.to(dtype=sol.dtype),
                    body_inv_inertia=self._binvI0_buf if same_dt else self._binvI0_buf.to(dtype=sol.dtype),
                    body_inv_spatial_inertia=self._body_w6x6_buf if same_dt else self._body_w6x6_buf.to(dtype=sol.dtype),
                    attachment_wrench_out=e.aw_buf,
                    enable_surface_contact=self.enable_surface_contact,
                )

                if all_same_dtype:
                    self._outer_mod.launch(
                        'fused_clip_wrench_accum_kernel',
                        (b_blocks, 1, 1), (256, 1, 1),
                        [
                            ctypes.c_int(tot_b), ctypes.c_int(1 if idx == 0 else 0),
                            c_max_f, c_max_t,
                            _ptr(e.cw_buf), _ptr(e.aw_buf),
                            _ptr(self._w_est_per[idx]), _ptr(self._w_new_per[idx]),
                            _ptr(self._r_cur_per[idx]),
                            _ptr(self.last_solver_contact_wrenches[idx]),
                            _ptr(self.last_solver_attach_wrenches[idx]),
                            _ptr(self.last_contact_wrench),
                            _ptr(self.last_attachment_wrench),
                            _ptr(self._total_wrench_buf),
                        ],
                    )
                else:
                    cw_total = e.cw_buf.to(dtype=self.dtype)
                    aw = e.aw_buf.to(dtype=self.dtype)
                    self._clip_wrench(cw_total)
                    self._clip_wrench(aw)
                    self._w_new_per[idx].copy_(cw_total)
                    self._r_cur_per[idx].copy_(cw_total).sub_(self._w_est_per[idx])
                    contact_only = cw_total - aw
                    self.last_solver_contact_wrenches[idx].copy_(contact_only)
                    self.last_solver_attach_wrenches[idx].copy_(aw)
                    self.last_contact_wrench.add_(contact_only)
                    self.last_attachment_wrench.add_(aw)
                    self._total_wrench_buf.add_(cw_total)

            if it < self.coupling_iters - 1:
                if n_soft == 1:
                    self._outer_mod.launch(
                        'fused_aitken_update_single_kernel',
                        (e_blocks, 1, 1), (256, 1, 1),
                        [
                            ctypes.c_int(self.batch), ctypes.c_int(self._n_all),
                            ctypes.c_int(n_b), ctypes.c_int(n_o), ctypes.c_int(it),
                            c_max_f, c_max_t,
                            _ptr(self._r_cur_per[0]), _ptr(self._r_prev_per[0]),
                            _ptr(self._w_est_per[0]), _ptr(self._w_est_sum),
                            _ptr(self._aitken_om),
                            _ptr(self.world.body_wrench_ext if n_b > 0 else None),
                            _ptr(self.world.obj_wrench_ext if n_o > 0 else None),
                        ],
                    )
                else:
                    if it >= 1:
                        for idx in range(n_soft):
                            self._outer_mod.launch(
                                'fused_aitken_accum_kernel',
                                (e_blocks, 1, 1), (256, 1, 1),
                                [
                                    ctypes.c_int(self.batch), ctypes.c_int(self._n_all),
                                    ctypes.c_int(1 if idx == 0 else 0),
                                    _ptr(self._r_cur_per[idx]), _ptr(self._r_prev_per[idx]),
                                    _ptr(self._aitken_num), _ptr(self._aitken_den), _ptr(self._aitken_r2p),
                                ],
                            )
                    for idx in range(n_soft):
                        self._outer_mod.launch(
                            'fused_aitken_apply_entry_kernel',
                            (e_blocks, 1, 1), (256, 1, 1),
                            [
                                ctypes.c_int(self.batch), ctypes.c_int(self._n_all),
                                ctypes.c_int(1 if (it >= 1 and idx == 0) else 0),
                                ctypes.c_int(1 if idx == 0 else 0),
                                c_max_f, c_max_t,
                                ctypes.c_int(1 if idx == n_soft - 1 else 0),
                                ctypes.c_int(n_b), ctypes.c_int(n_o),
                                _ptr(self._aitken_num), _ptr(self._aitken_den), _ptr(self._aitken_r2p),
                                _ptr(self._aitken_om),
                                _ptr(self._r_cur_per[idx]), _ptr(self._r_prev_per[idx]),
                                _ptr(self._w_est_per[idx]), _ptr(self._w_est_sum),
                                _ptr(self.world.body_wrench_ext if n_b > 0 else None),
                                _ptr(self.world.obj_wrench_ext if n_o > 0 else None),
                            ],
                        )

        # Finalize rigid world with exact converged soft wrenches & update warm start
        for idx in range(n_soft):
            self._w_warm_per[idx].copy_(self._w_new_per[idx])
        self.last_wrench.copy_(self._total_wrench_buf)

        self._restore_rigid_snap()
        if n_b > 0:
            self.world.body_wrench_ext[:, :n_b, :].copy_(self._total_wrench_buf[:, :n_b, :])
        if n_o > 0:
            self.world.obj_wrench_ext[:, :n_o, :].copy_(self._total_wrench_buf[:, n_b:n_b + n_o, :])
        self.world._run_coupled_body_step(1, dt_c, use_tau, use_bw, use_ow)
        if self._multi_soft is not None:
            self._multi_soft.solve(dt_c)

    def _run_steps(self, n_steps: int, dt_c: float) -> None:
        n_sub = self.coupling_substeps
        for _ in range(n_steps):
            for _ in range(n_sub):
                self._step_substep(dt_c)

    def step(
        self,
        targets: torch.Tensor | None = None,
        *,
        steps: int = 1,
        dt: float | None = None,
    ) -> None:
        """Advance coupled rigid-soft world for ``steps`` control steps."""
        n_steps = int(steps)
        if n_steps <= 0:
            return
        dt_step = float(self.dt if dt is None else dt)
        n_sub = self.coupling_substeps
        dt_c = dt_step / float(n_sub)

        if targets is not None and self.world.n_act > 0:
            self.world.set_act_targets(targets)
            ten_tids = getattr(self.world, '_ten_act_tids', None)
            if ten_tids is not None and ten_tids.numel() > 0:
                self.world.tendon_target.index_copy_(
                    1, ten_tids, self.world.act_target.index_select(1, self.world._ten_act_aids)
                )

        if self.use_cuda_graph and self.device.type == 'cuda':
            key = (
                n_steps,
                dt_step,
                n_sub,
                len(self._soft_entries),
                self.strong_coupling,
                self.enable_surface_contact,
            )
            g = self._step_graphs.get(key)
            if g is None:
                snap = self._snapshot_all_for_graph()
                stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(stream):
                    self._run_steps(n_steps, dt_c)
                torch.cuda.current_stream(self.device).wait_stream(stream)
                self._restore_all_from_snapshot(snap)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self._run_steps(n_steps, dt_c)
                self._restore_all_from_snapshot(snap)
                self._step_graphs[key] = g
            g.replay()
        else:
            self._run_steps(n_steps, dt_c)
        self.world.step_count += n_steps

    def render_state(self, solver_idx: int | None = None) -> DeformableRenderState:
        """Export zero-copy GPU ``DeformableRenderState`` across one or all soft meshes."""
        n_b = int(self.world.n_bodies)
        react = self.last_wrench[:, :n_b, :]

        if not self._soft_entries:
            return DeformableRenderState(
                kind='soft_tet',
                robot_x=self.world.x,
                robot_q=self.world.q,
                surface_verts=None,
                surface_faces=None,
                particle_pos=torch.empty((self.batch, 0, 3), device=self.device, dtype=self.dtype),
                reaction_wrench=react,
            )

        if solver_idx is not None:
            e = self._soft_entries[int(solver_idx)]
            kind = 'cloth' if isinstance(e.solver, ClothShellGpuSolver) else 'soft_tet'
            verts = e.solver.x
            faces = e.surface_faces
            return DeformableRenderState(
                kind=kind,
                robot_x=self.world.x,
                robot_q=self.world.q,
                surface_verts=verts if faces is not None else None,
                surface_faces=faces,
                particle_pos=verts,
                reaction_wrench=react,
            )

        if len(self._soft_entries) == 1:
            return self.render_state(solver_idx=0)

        verts_all = torch.cat([e.solver.x.to(dtype=self.dtype) for e in self._soft_entries], dim=1)
        faces_list: list[torch.Tensor] = []
        v_offset = 0
        has_cloth = False
        has_tet = False
        for e in self._soft_entries:
            if isinstance(e.solver, ClothShellGpuSolver):
                has_cloth = True
            else:
                has_tet = True
            if e.surface_faces is not None and e.surface_faces.numel() > 0:
                faces_list.append(e.surface_faces + v_offset)
            v_offset += int(e.solver.V)

        merged_faces = torch.cat(faces_list, dim=0) if faces_list else None
        kind = 'cloth' if (has_cloth and not has_tet) else 'soft_tet'
        return DeformableRenderState(
            kind=kind,
            robot_x=self.world.x,
            robot_q=self.world.q,
            surface_verts=verts_all if merged_faces is not None else None,
            surface_faces=merged_faces,
            particle_pos=verts_all,
            reaction_wrench=react,
        )

    def check_finite(self) -> bool:
        """Return True iff the rigid world and every coupled soft solver are finite."""
        if not self.world.check_finite():
            return False
        return all(e.solver.check_finite() for e in self._soft_entries)

    def total_linear_momentum(self) -> torch.Tensor:
        """Return combined rigid + deformable world linear momentum ``[B, 3]``."""
        p_tot = self.world.total_linear_momentum().to(dtype=self.dtype)
        for e in self._soft_entries:
            m = e.solver.vertex_mass.to(dtype=self.dtype)[None, :, None]
            p_tot = p_tot + torch.sum(m * e.solver.v.to(dtype=self.dtype), dim=1)
        return p_tot


# ---------------------------------------------------------------------------
# Flagship Task A: Articulated Parallel Gripper + Bonded XPBD SoftTet Finger Pads
# ---------------------------------------------------------------------------
@dataclass
class RigidSoftPadGripperCfg:
    """Configuration for ``RigidSoftPadGripperTask``."""

    batch: int = 4
    dt: float = 0.002
    coupling_substeps: int = 1
    soft_substeps: int = 10
    xpbd_iters: int = 8
    xpbd_omega: float = 0.5
    pad_youngs_modulus: float = 4.5e4
    pad_poisson_ratio: float = 0.35
    pad_density: float = 1400.0
    pad_kelvin_beta: float = 0.002
    pad_mu: float = 1.4
    pad_contact_k: float = 1500.0
    pad_contact_c: float = 25.0
    box_half_extents: tuple[float, float, float] = (0.024, 0.022, 0.024)
    box_mass: float = 0.08
    jaw_close_target: float = 0.011
    lift_height_m: float = 0.095
    device: str = 'cuda'
    dtype: torch.dtype = torch.float32


def _build_parallel_pad_gripper_graph() -> RigidFlexGraph:
    """Build 3-DoF articulated parallel gripper (`wrist_lift`, `left_jaw_slide`, `right_jaw_slide`)."""
    bodies = [
        RigidBodySpec(
            name='gripper_base',
            mass_kg=5.0,
            inertia_diag=(0.02, 0.02, 0.02),
            rest_pose_7d=(0.0, 0.0, 0.30, 0.0, 0.0, 0.0, 1.0),
            fixed=True,
            collision_radius_m=0.0,
        ),
        RigidBodySpec(
            name='wrist_carriage',
            mass_kg=1.2,
            inertia_diag=(0.005, 0.005, 0.005),
            rest_pose_7d=(0.0, 0.0, 0.14, 0.0, 0.0, 0.0, 1.0),
            fixed=False,
            collision_radius_m=0.0,
        ),
        RigidBodySpec(
            name='left_jaw',
            mass_kg=0.25,
            inertia_diag=(0.0005, 0.0005, 0.0005),
            rest_pose_7d=(0.0, 0.042, 0.028, 0.0, 0.0, 0.0, 1.0),
            fixed=False,
            collision_radius_m=0.0,
        ),
        RigidBodySpec(
            name='right_jaw',
            mass_kg=0.25,
            inertia_diag=(0.0005, 0.0005, 0.0005),
            rest_pose_7d=(0.0, -0.042, 0.028, 0.0, 0.0, 0.0, 1.0),
            fixed=False,
            collision_radius_m=0.0,
        ),
    ]
    joints = [
        JointEdgeSpec(
            name='wrist_lift',
            body_a=0,
            body_b=1,
            joint_type='prismatic',
            anchor_a=(0.0, 0.0, -0.16),
            anchor_b=(0.0, 0.0, 0.0),
            axis_local=(0.0, 0.0, 1.0),
            actuator_idx=0,
            kp=3600.0,
            kd=180.0,
            tau_max=200.0,
            omega_max=10.0,
            limits=(-0.05, 0.25),
        ),
        JointEdgeSpec(
            name='left_jaw_slide',
            body_a=1,
            body_b=2,
            joint_type='prismatic',
            anchor_a=(0.0, 0.042, -0.112),
            anchor_b=(0.0, 0.0, 0.0),
            axis_local=(0.0, -1.0, 0.0),
            actuator_idx=1,
            kp=800.0,
            kd=34.0,
            tau_max=80.0,
            omega_max=5.0,
            limits=(-0.03, 0.03),
        ),
        JointEdgeSpec(
            name='right_jaw_slide',
            body_a=1,
            body_b=3,
            joint_type='prismatic',
            anchor_a=(0.0, -0.042, -0.112),
            anchor_b=(0.0, 0.0, 0.0),
            axis_local=(0.0, 1.0, 0.0),
            actuator_idx=2,
            kp=800.0,
            kd=34.0,
            tau_max=80.0,
            omega_max=5.0,
            limits=(-0.03, 0.03),
        ),
    ]
    actuators = [
        ActuatorMeta(
            name='wrist_lift', act_type='joint', segment_norm=0.0, side=0.0,
            min_cmd=-0.05, max_cmd=0.25, body_id=1,
        ),
        ActuatorMeta(
            name='left_jaw_slide', act_type='joint', segment_norm=0.5, side=1.0,
            min_cmd=-0.03, max_cmd=0.03, body_id=2,
        ),
        ActuatorMeta(
            name='right_jaw_slide', act_type='joint', segment_norm=0.5, side=-1.0,
            min_cmd=-0.03, max_cmd=0.03, body_id=3,
        ),
    ]
    mesh_colliders = [
        MeshColliderSpec(
            name='left_jaw_backing',
            body_id=2,
            geom_type='box',
            dims=(0.020, 0.008, 0.020),
            local_pose_7d=(0.0, 0.014, 0.0, 0.0, 0.0, 0.0, 1.0),
        ),
        MeshColliderSpec(
            name='right_jaw_backing',
            body_id=3,
            geom_type='box',
            dims=(0.020, 0.008, 0.020),
            local_pose_7d=(0.0, -0.014, 0.0, 0.0, 0.0, 0.0, 1.0),
        ),
    ]
    return RigidFlexGraph(
        name='parallel_pad_gripper',
        bodies=bodies,
        beams=[],
        joints=joints,
        actuators=actuators,
        mesh_colliders=mesh_colliders,
        gravity=(0.0, 0.0, -9.81),
    )


class RigidSoftPadGripperTask:
    """Articulated rigid 2-jaw parallel gripper carrying bonded XPBD ``SoftTet`` silicone pads.

    Left and right silicone finger pads are bonded (zero fake pins) to the articulated
    rigid jaws via ``attach_to_rigid_bodies(..., compliance=0.0)`` and pinch/lift a
    free dynamic rigid box off the tabletop purely through soft-pad contact friction.
    """

    def __init__(self, cfg: RigidSoftPadGripperCfg | None = None) -> None:
        self.cfg = cfg if cfg is not None else RigidSoftPadGripperCfg()
        c = self.cfg
        self.batch = int(c.batch)
        self.device = torch.device(c.device)
        self.dtype = c.dtype

        table_sdf = ComposableSDFWorld(
            primitives=[HeightFieldSDF(z_offset_m=0.0)],
            gravity_m_s2=(0.0, 0.0, -9.81),
        )
        hx, hy, hz = (float(v) for v in c.box_half_extents)
        gripper_graph = _build_parallel_pad_gripper_graph()
        base_world = (
            WorldBuilder()
            .add_robot(gripper_graph)
            .add_rigid_object(
                RigidObjectSpec(
                    shape=BoxShape((hx, hy, hz)),
                    mass=float(c.box_mass),
                    pose=(0.0, 0.0, hz, 0.0, 0.0, 0.0, 1.0),
                    mu=float(c.pad_mu),
                    restitution=0.0,
                    name='grasp_box',
                )
            )
            .set_sdf_world(table_sdf)
            .build(
                batch=self.batch,
                dt=float(c.dt),
                pgs_iters=24,
                erp=0.25,
                device=self.device,
                dtype=self.dtype,
            )
        )

        # Build left & right XPBD SoftTet silicone pads (outer face flush at jaw COM y=+/-0.042)
        pad_size = (0.040, 0.014, 0.036)
        l_verts, l_tets = make_tet_box(3, 2, 3, size=pad_size, center=(0.0, 0.035, 0.028))
        r_verts, r_tets = make_tet_box(3, 2, 3, size=pad_size, center=(0.0, -0.035, 0.028))
        dt_c = float(c.dt) / float(max(1, c.coupling_substeps))

        def _make_pad(verts: torch.Tensor, tets: torch.Tensor) -> SoftTetGpuSolver:
            return SoftTetGpuSolver(
                verts,
                tets,
                table_sdf,
                batch=self.batch,
                dt=dt_c,
                substeps=int(c.soft_substeps),
                youngs_modulus=float(c.pad_youngs_modulus),
                poisson_ratio=float(c.pad_poisson_ratio),
                density=float(c.pad_density),
                rayleigh_alpha=1.5,
                kelvin_beta=float(c.pad_kelvin_beta),
                sdf_k=2000.0,
                sdf_c=20.0,
                sdf_mu=1.0,
                integrator='xpbd',
                xpbd_iters=int(c.xpbd_iters),
                xpbd_omega=float(c.xpbd_omega),
                enable_self_collision=False,
                device=self.device,
                dtype=self.dtype,
            )

        self.left_pad = _make_pad(l_verts, l_tets)
        self.right_pad = _make_pad(r_verts, r_tets)

        self.coupled = RigidSoftUnifiedWorld(
            base_world,
            coupling_substeps=int(c.coupling_substeps),
            max_wrench_force=300.0,
            max_wrench_torque=60.0,
        )
        self.world = base_world

        l_attach_ids = torch.nonzero(l_verts[:, 1] >= (0.042 - 1e-4), as_tuple=False).reshape(-1)
        r_attach_ids = torch.nonzero(r_verts[:, 1] <= (-0.042 + 1e-4), as_tuple=False).reshape(-1)
        self.left_pad_idx = self.coupled.attach_soft_body(
            self.left_pad,
            BondedAttachmentSpec(
                vertex_ids=l_attach_ids,
                body='left_jaw',
                local_offsets=None,
                compliance=0.0,
            ),
            substeps=int(c.soft_substeps),
            body_mu=float(c.pad_mu),
            body_restitution=0.0,
            body_k=float(c.pad_contact_k),
            body_c=float(c.pad_contact_c),
            collide_with_attached_bodies=False,
        )
        self.right_pad_idx = self.coupled.attach_soft_body(
            self.right_pad,
            BondedAttachmentSpec(
                vertex_ids=r_attach_ids,
                body='right_jaw',
                local_offsets=None,
                compliance=0.0,
            ),
            substeps=int(c.soft_substeps),
            body_mu=float(c.pad_mu),
            body_restitution=0.0,
            body_k=float(c.pad_contact_k),
            body_c=float(c.pad_contact_c),
            collide_with_attached_bodies=False,
        )

        self.lift_j_idx = self.world.joint_index('wrist_lift')
        self.left_j_idx = self.world.joint_index('left_jaw_slide')
        self.right_j_idx = self.world.joint_index('right_jaw_slide')
        self.left_body_idx = self.world.body_index('left_jaw')
        self.right_body_idx = self.world.body_index('right_jaw')
        self.box_obj_idx = self.world.object_index('grasp_box')
        self.box_owner_idx = int(self.world.n_bodies) + self.box_obj_idx

        self._init_box_z = self.world.obj_x[:, self.box_obj_idx, 2].clone()
        self.max_attach_err_m = torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
        self.min_pad_det_f = torch.ones((self.batch,), device=self.device, dtype=self.dtype)
        self.peak_pad_normal_force_N = torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
        self.step_count = 0

    def reset(self) -> None:
        """Reset task across all batched environments."""
        self.coupled.reset()
        self._init_box_z.copy_(self.world.obj_x[:, self.box_obj_idx, 2])
        self.max_attach_err_m.zero_()
        self.min_pad_det_f.fill_(1.0)
        self.peak_pad_normal_force_N.zero_()
        self.step_count = 0

    def reset_envs(self, env_mask: torch.Tensor | Sequence[bool] | None) -> None:
        """Selectively reset masked environments."""
        if env_mask is None:
            self.reset()
            return
        m = torch.as_tensor(env_mask, device=self.device, dtype=torch.bool).reshape(self.batch)
        self.coupled.reset_envs(m)
        self._init_box_z.copy_(torch.where(m, self.world.obj_x[:, self.box_obj_idx, 2], self._init_box_z))
        self.max_attach_err_m.masked_fill_(m, 0.0)
        self.min_pad_det_f.masked_fill_(m, 1.0)
        self.peak_pad_normal_force_N.masked_fill_(m, 0.0)

    def step(self, targets: torch.Tensor | None = None, *, steps: int = 1) -> None:
        """Advance coupled gripper simulation and update diagnostic metrics."""
        for _ in range(int(steps)):
            self.coupled.step(targets=targets, steps=1)
            self.step_count += 1
            err = torch.maximum(
                self.coupled.attachment_tracking_error(self.left_pad_idx),
                self.coupled.attachment_tracking_error(self.right_pad_idx),
            )
            self.max_attach_err_m = torch.maximum(self.max_attach_err_m, err)
            det_min = torch.minimum(self.left_pad.min_det_f(), self.right_pad.min_det_f())
            self.min_pad_det_f = torch.minimum(self.min_pad_det_f, det_min.to(dtype=self.dtype))

            lw = self.coupled.last_solver_contact_wrenches[self.left_pad_idx][:, self.box_owner_idx, 1].abs()
            rw = self.coupled.last_solver_contact_wrenches[self.right_pad_idx][:, self.box_owner_idx, 1].abs()
            self.peak_pad_normal_force_N = torch.maximum(
                self.peak_pad_normal_force_N, 0.5 * (lw + rw)
            )

    def run_grasp_and_lift(
        self,
        *,
        close_steps: int = 80,
        lift_steps: int = 140,
        hold_steps: int = 40,
    ) -> dict[str, Any]:
        """Run open -> pinch -> lift -> hold script and return comprehensive metrics."""
        c = self.cfg
        tgt = torch.zeros((self.batch, self.world.n_act), device=self.device, dtype=self.dtype)

        for k in range(int(close_steps)):
            alpha = float(k + 1) / float(max(1, close_steps))
            tgt[:, self.lift_j_idx] = 0.0
            tgt[:, self.left_j_idx] = c.jaw_close_target * alpha
            tgt[:, self.right_j_idx] = c.jaw_close_target * alpha
            self.step(targets=tgt, steps=1)

        for k in range(int(lift_steps)):
            alpha = float(k + 1) / float(max(1, lift_steps))
            tgt[:, self.lift_j_idx] = c.lift_height_m * alpha
            tgt[:, self.left_j_idx] = c.jaw_close_target
            tgt[:, self.right_j_idx] = c.jaw_close_target
            self.step(targets=tgt, steps=1)

        for _ in range(int(hold_steps)):
            self.step(targets=tgt, steps=1)

        return self.get_metrics()

    def get_render_state(self) -> DeformableRenderState:
        """Return merged GPU ``DeformableRenderState`` covering both silicone finger pads."""
        return self.coupled.render_state(solver_idx=None)

    def get_metrics(self) -> dict[str, Any]:
        """Return scalar & batched metrics covering lift, pad contact wrench, det(F), and attachment error."""
        obj_z = self.world.obj_x[:, self.box_obj_idx, 2]
        lift = obj_z - self._init_box_z
        w_box_tot = self.coupled.last_contact_wrench[:, self.box_owner_idx, :]
        w_left_pad = self.coupled.last_solver_contact_wrenches[self.left_pad_idx][:, self.box_owner_idx, :]
        w_right_pad = self.coupled.last_solver_contact_wrenches[self.right_pad_idx][:, self.box_owner_idx, :]
        att_l = self.coupled.last_attachment_wrench[:, self.left_body_idx, :]
        att_r = self.coupled.last_attachment_wrench[:, self.right_body_idx, :]
        return {
            'object_z_m': float(obj_z.mean().item()),
            'min_object_z_m': float(obj_z.amin().item()),
            'lift_m': float(lift.mean().item()),
            'min_lift_m': float(lift.amin().item()),
            'pad_contact_wrench_box_fz_N': float(w_box_tot[:, 2].mean().item()),
            'pad_left_contact_fy_N': float(w_left_pad[:, 1].mean().item()),
            'pad_right_contact_fy_N': float(w_right_pad[:, 1].mean().item()),
            'peak_pad_normal_force_N': float(self.peak_pad_normal_force_N.mean().item()),
            'jaw_attach_wrench_fz_sum_N': float((att_l[:, 2] + att_r[:, 2]).mean().item()),
            'min_det_f': float(self.min_pad_det_f.amin().item()),
            'max_attach_err_m': float(self.max_attach_err_m.amax().item()),
            'uses_fake_pins': bool(
                self.left_pad._pin_mask is not None or self.right_pad._pin_mask is not None
            ),
            'has_rigid_attachments': bool(
                self.left_pad.has_rigid_attachments and self.right_pad.has_rigid_attachments
            ),
            'finite': bool(self.coupled.check_finite()),
        }


# ---------------------------------------------------------------------------
# Flagship Task B: Articulated Rigid Spine + Bonded XPBD SoftTet Swimmer Tail
# ---------------------------------------------------------------------------
@dataclass
class RigidSkeletonSoftTailCfg:
    """Configuration for ``RigidSkeletonSoftTailTask``."""

    batch: int = 4
    dt: float = 0.002
    coupling_substeps: int = 1
    soft_substeps: int = 8
    xpbd_iters: int = 8
    xpbd_omega: float = 0.5
    tail_youngs_modulus: float = 4.0e4
    tail_poisson_ratio: float = 0.35
    tail_density: float = 1050.0
    tail_kelvin_beta: float = 0.002
    drag_axial: float = 0.002
    drag_lateral: float = 0.06
    drag_quad_lateral: float = 0.12
    drag_vertical: float = 0.004
    drive_amp_rad: float = 0.45
    drive_freq_hz: float = 2.5
    device: str = 'cuda'
    dtype: torch.dtype = torch.float32


def _build_swimmer_skeleton_graph() -> RigidFlexGraph:
    """Build 2-link floating rigid skeleton (`head_base` + yaw-actuated `tail_base`)."""
    bodies = [
        RigidBodySpec(
            name='head_base',
            mass_kg=0.45,
            inertia_diag=(0.0010, 0.0020, 0.0025),
            rest_pose_7d=(0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 1.0),
            fixed=False,
            collision_radius_m=0.0,
        ),
        RigidBodySpec(
            name='tail_base',
            mass_kg=0.25,
            inertia_diag=(0.0006, 0.0008, 0.0010),
            rest_pose_7d=(-0.06, 0.0, 0.20, 0.0, 0.0, 0.0, 1.0),
            fixed=False,
            collision_radius_m=0.0,
        ),
    ]
    joints = [
        JointEdgeSpec(
            name='spine_yaw',
            body_a=0,
            body_b=1,
            joint_type='revolute',
            anchor_a=(-0.06, 0.0, 0.0),
            anchor_b=(0.0, 0.0, 0.0),
            axis_local=(0.0, 0.0, 1.0),
            actuator_idx=0,
            kp=18.0,
            kd=0.5,
            tau_max=10.0,
            omega_max=25.0,
            limits=(-1.2, 1.2),
        ),
    ]
    actuators = [
        ActuatorMeta(
            name='spine_yaw', act_type='joint', segment_norm=0.5, side=0.0,
            min_cmd=-1.2, max_cmd=1.2, body_id=1,
        ),
    ]
    return RigidFlexGraph(
        name='rigid_skeleton_swimmer',
        bodies=bodies,
        beams=[],
        joints=joints,
        actuators=actuators,
        gravity=(0.0, 0.0, 0.0),
    )


def _estimate_traveling_lag_steps(sig_mid: list[float], sig_tip: list[float]) -> int:
    """Return positive sample lag ``k >= 0`` maximizing normalized cross-correlation ``mid(t) * tip(t + k)``."""
    n = min(len(sig_mid), len(sig_tip))
    if n < 8:
        return 0
    m = torch.tensor(sig_mid[:n], dtype=torch.float64)
    t = torch.tensor(sig_tip[:n], dtype=torch.float64)
    m = m - m.mean()
    t = t - t.mean()
    norm = float(torch.linalg.vector_norm(m).item() * torch.linalg.vector_norm(t).item())
    if norm < 1e-12:
        return 0
    best_lag = 0
    best_corr = -1e30
    max_lag = min(n // 4, 60)
    for k in range(max_lag + 1):
        c = float(torch.sum(m[: n - k] * t[k:]).item())
        if c > best_corr:
            best_corr = c
            best_lag = k
    return best_lag


class RigidSkeletonSoftTailTask:
    """Actuated rigid swimmer skeleton bonded to an XPBD ``SoftTet`` flexible caudal fin.

    Demonstrates traveling-wave elastic tail bending under anisotropic Morison fluid drag
    and exact Newton's 3rd law reaction torque transfer onto the actuated rigid joint.
    """

    def __init__(self, cfg: RigidSkeletonSoftTailCfg | None = None) -> None:
        self.cfg = cfg if cfg is not None else RigidSkeletonSoftTailCfg()
        c = self.cfg
        self.batch = int(c.batch)
        self.device = torch.device(c.device)
        self.dtype = c.dtype

        empty_sdf = ComposableSDFWorld(primitives=[], gravity_m_s2=(0.0, 0.0, 0.0))
        skel_graph = _build_swimmer_skeleton_graph()
        base_world = (
            WorldBuilder()
            .add_robot(skel_graph)
            .set_sdf_world(empty_sdf)
            .build(
                batch=self.batch,
                dt=float(c.dt),
                pgs_iters=16,
                erp=0.20,
                device=self.device,
                dtype=self.dtype,
            )
        )

        # Tail fin spans x in [-0.20, -0.06], anterior root at x = -0.06 bonded to tail_base
        t_verts, t_tets = make_tet_box(
            6, 2, 2, size=(0.14, 0.014, 0.048), center=(-0.13, 0.0, 0.20)
        )
        dt_c = float(c.dt) / float(max(1, c.coupling_substeps))
        self.tail = SoftTetGpuSolver(
            t_verts,
            t_tets,
            empty_sdf,
            batch=self.batch,
            dt=dt_c,
            substeps=int(c.soft_substeps),
            youngs_modulus=float(c.tail_youngs_modulus),
            poisson_ratio=float(c.tail_poisson_ratio),
            density=float(c.tail_density),
            rayleigh_alpha=0.8,
            kelvin_beta=float(c.tail_kelvin_beta),
            integrator='xpbd',
            xpbd_iters=int(c.xpbd_iters),
            xpbd_omega=float(c.xpbd_omega),
            enable_self_collision=False,
            gravity=(0.0, 0.0, 0.0),
            device=self.device,
            dtype=self.dtype,
        )

        self.coupled = RigidSoftUnifiedWorld(
            base_world,
            coupling_substeps=int(c.coupling_substeps),
            max_wrench_force=200.0,
            max_wrench_torque=50.0,
        )
        self.world = base_world
        self.head_body_idx = self.world.body_index('head_base')
        self.tail_body_idx = self.world.body_index('tail_base')
        self.spine_j_idx = self.world.joint_index('spine_yaw')

        root_ids = torch.nonzero(t_verts[:, 0] >= (-0.06 - 1e-4), as_tuple=False).reshape(-1)
        self.mid_ids = torch.nonzero(
            (t_verts[:, 0] >= (-0.13 - 0.015)) & (t_verts[:, 0] <= (-0.13 + 0.015)),
            as_tuple=False,
        ).reshape(-1).to(device=self.device, dtype=torch.long)
        self.tip_ids = torch.nonzero(t_verts[:, 0] <= (-0.20 + 1e-4), as_tuple=False).reshape(-1).to(
            device=self.device, dtype=torch.long
        )

        self.tail_idx = self.coupled.attach_soft_body(
            self.tail,
            BondedAttachmentSpec(
                vertex_ids=root_ids,
                body=self.tail_body_idx,
                local_offsets=None,
                compliance=0.0,
            ),
            substeps=int(c.soft_substeps),
            collide_with_attached_bodies=False,
            ext_force_fn=self._fluid_drag_forces,
        )

        self.max_attach_err_m = torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
        self.min_tail_det_f = torch.ones((self.batch,), device=self.device, dtype=self.dtype)
        self.max_mid_bend_m = torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
        self.max_tip_bend_m = torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
        self.torque_min_Nm = torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
        self.torque_max_Nm = torch.zeros((self.batch,), device=self.device, dtype=self.dtype)
        self._mid_hist: list[float] = []
        self._tip_hist: list[float] = []
        self.sim_time_s = 0.0
        self.step_count = 0

    def _fluid_drag_forces(
        self,
        solver: SoftTetGpuSolver | ClothShellGpuSolver,
        body_x: torch.Tensor,
        body_q: torch.Tensor,
        body_v: torch.Tensor,
        dt_step: float,
    ) -> torch.Tensor:
        """Compute anisotropic Morison/slender-body fluid drag in ``tail_base`` frame."""
        c = self.cfg
        qt = body_q[:, self.tail_body_idx, :]  # [B, 4]
        qt_conj = quat_conj(qt)[:, None, :].expand(self.batch, solver.V, 4)
        v_loc = quat_rotate(qt_conj, solver.v.to(dtype=self.dtype))
        fx = -c.drag_axial * v_loc[:, :, 0]
        vy = v_loc[:, :, 1]
        fy = -(c.drag_lateral + c.drag_quad_lateral * vy.abs()) * vy
        fz = -c.drag_vertical * v_loc[:, :, 2]
        f_loc = torch.stack((fx, fy, fz), dim=-1).clamp(-0.5, 0.5)
        return quat_rotate(qt[:, None, :].expand(self.batch, solver.V, 4), f_loc)

    def reset(self) -> None:
        """Reset swimmer skeleton, soft tail, and wave/torque diagnostics."""
        self.coupled.reset()
        self.max_attach_err_m.zero_()
        self.min_tail_det_f.fill_(1.0)
        self.max_mid_bend_m.zero_()
        self.max_tip_bend_m.zero_()
        self.torque_min_Nm.zero_()
        self.torque_max_Nm.zero_()
        self._mid_hist.clear()
        self._tip_hist.clear()
        self.sim_time_s = 0.0
        self.step_count = 0

    def reset_envs(self, env_mask: torch.Tensor | Sequence[bool] | None) -> None:
        """Selectively reset masked environments."""
        if env_mask is None:
            self.reset()
            return
        m = torch.as_tensor(env_mask, device=self.device, dtype=torch.bool).reshape(self.batch)
        self.coupled.reset_envs(m)
        self.max_attach_err_m.masked_fill_(m, 0.0)
        self.min_tail_det_f.masked_fill_(m, 1.0)
        self.max_mid_bend_m.masked_fill_(m, 0.0)
        self.max_tip_bend_m.masked_fill_(m, 0.0)
        self.torque_min_Nm.masked_fill_(m, 0.0)
        self.torque_max_Nm.masked_fill_(m, 0.0)

    def _local_lateral_deflections(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return mid-tail and tip lateral bending ``y_local [B]`` in ``tail_base`` frame."""
        pt = self.world.x[:, self.tail_body_idx, :3]
        qt = self.world.x[:, self.tail_body_idx, 3:7]
        qt_conj = quat_conj(qt)

        x_mid = self.tail.x[:, self.mid_ids, :].to(dtype=self.dtype) - pt[:, None, :]
        y_mid = quat_rotate(qt_conj[:, None, :].expand(-1, self.mid_ids.numel(), 4), x_mid)[:, :, 1].mean(dim=1)

        x_tip = self.tail.x[:, self.tip_ids, :].to(dtype=self.dtype) - pt[:, None, :]
        y_tip = quat_rotate(qt_conj[:, None, :].expand(-1, self.tip_ids.numel(), 4), x_tip)[:, :, 1].mean(dim=1)
        return y_mid, y_tip

    def step(self, targets: torch.Tensor | None = None, *, steps: int = 1) -> None:
        """Step rigid-soft swimmer simulation and record bending/torque diagnostics."""
        for _ in range(int(steps)):
            self.coupled.step(targets=targets, steps=1)
            self.step_count += 1
            self.sim_time_s += float(self.cfg.dt)

            err = self.coupled.attachment_tracking_error(self.tail_idx)
            self.max_attach_err_m = torch.maximum(self.max_attach_err_m, err)
            self.min_tail_det_f = torch.minimum(self.min_tail_det_f, self.tail.min_det_f().to(dtype=self.dtype))

            y_mid, y_tip = self._local_lateral_deflections()
            self.max_mid_bend_m = torch.maximum(self.max_mid_bend_m, y_mid.abs())
            self.max_tip_bend_m = torch.maximum(self.max_tip_bend_m, y_tip.abs())
            self._mid_hist.append(float(y_mid[0].item()))
            self._tip_hist.append(float(y_tip[0].item()))

            tau_z = self.coupled.last_attachment_wrench[:, self.tail_body_idx, 5]
            self.torque_min_Nm = torch.minimum(self.torque_min_Nm, tau_z)
            self.torque_max_Nm = torch.maximum(self.torque_max_Nm, tau_z)

    def run_swim(self, *, steps: int = 360) -> dict[str, Any]:
        """Drive oscillatory yaw swimming for ``steps`` timesteps and return metrics."""
        c = self.cfg
        omega = 2.0 * math.pi * float(c.drive_freq_hz)
        tgt = torch.zeros((self.batch, self.world.n_act), device=self.device, dtype=self.dtype)
        for _ in range(int(steps)):
            q_des = float(c.drive_amp_rad) * math.sin(omega * (self.sim_time_s + float(c.dt)))
            tgt[:, self.spine_j_idx] = q_des
            self.step(targets=tgt, steps=1)
        return self.get_metrics()

    def get_render_state(self) -> DeformableRenderState:
        """Return GPU ``DeformableRenderState`` for swimmer skeleton & soft tail."""
        return self.coupled.render_state(solver_idx=self.tail_idx)

    def get_metrics(self) -> dict[str, Any]:
        """Return swimmer bending wave, reaction torque, det(F), and attachment metrics."""
        lag_steps = _estimate_traveling_lag_steps(self._mid_hist, self._tip_hist)
        lag_ms = float(lag_steps) * float(self.cfg.dt) * 1e3
        return {
            'max_mid_bend_m': float(self.max_mid_bend_m.mean().item()),
            'max_tip_bend_m': float(self.max_tip_bend_m.mean().item()),
            'traveling_wave_lag_steps': int(lag_steps),
            'traveling_wave_lag_ms': float(lag_ms),
            'reaction_torque_min_Nm': float(self.torque_min_Nm.mean().item()),
            'reaction_torque_max_Nm': float(self.torque_max_Nm.mean().item()),
            'reaction_torque_p2p_Nm': float((self.torque_max_Nm - self.torque_min_Nm).mean().item()),
            'min_det_f': float(self.min_tail_det_f.amin().item()),
            'max_attach_err_m': float(self.max_attach_err_m.amax().item()),
            'uses_fake_pins': bool(self.tail._pin_mask is not None),
            'has_rigid_attachments': bool(self.tail.has_rigid_attachments),
            'finite': bool(self.coupled.check_finite()),
        }
