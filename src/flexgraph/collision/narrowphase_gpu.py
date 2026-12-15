"""Zero-``nvcc`` NVRTC GPU narrowphase, contact manifolds and batched rigid-body stacking solver.

All geometry runs as native CUDA C++ compiled at runtime through
``serpworm.physics.rom_nvrtc.NvrtcModule`` (e.g. Blackwell ``sm_120``) and launched on PyTorch's current
stream (zero host sync, ``torch.cuda.CUDAGraph``-capturable):

``COLLISION_DEVICE_CUH`` (reusable device header)
  - exact box-box SAT (15 axes) + Sutherland-Hodgman reference/incident face clipping -> 4-point manifolds
  - exact 3D GJK (Johnson sub-simplex closest point) + EPA (expanding polytope, horizon re-triangulation,
    bounded capacity, degenerate-simplex blow-up) for spheres/capsules (core + radius), boxes, cylinders and
    arbitrary convex hulls, followed by reference-face clipping of the incident feature (multi-point manifolds)
  - shape vs ``GpuTriangleBVH`` triangle mesh: iterative stack-based AABB BVH traversal over the packed
    node / triangle VRAM layout, exact closest-point-on-triangle, one-sided face-normal filtering and
    internal-edge suppression (no snags on flat / stair meshes), streaming 4-point manifold reduction
  - built-in ground plane and ``ComposableSDFWorld`` probe contacts

``GpuNarrowphaseEngine``: batched pair / distance / mesh queries (1 thread = 1 pair).
``GpuRigidStackSolver``: ``B`` parallel multi-body scenes: broadphase + narrowphase kernel (1 thread = 1 scene
pair slot, persistent warm-start matching) + scene solver kernel (1 thread = 1 scene: Delassus-diagonal
projected Gauss-Seidel with Coulomb friction disc, warm starting, Baumgarte ERP + speculative contacts,
restitution, relax pass, semi-implicit integration).

Conventions: quaternions are ``(w, x, y, z)``; manifold normals point from shape A to shape B (for
environment contacts: from the environment into the body); ``pen > 0`` means overlap.
"""
from __future__ import annotations

import ctypes
from typing import Any, NamedTuple, Sequence

import numpy as np
import torch

from flexgraph.collision.shapes import (
    SHAPE_BOX,
    SHAPE_CAPSULE,
    SHAPE_COMPOUND,
    SHAPE_CYLINDER,
    SHAPE_HULL,
    SHAPE_SPHERE,
    BoxShape,
    CapsuleShape,
    CollisionShape,
    CompoundShape,
    ConvexHullShape,
    CylinderShape,
    RigidBodyCollider,
    SphereShape,
    TriangleMeshShape,
)

__all__ = [
    'COLLISION_DEVICE_CUH',
    'ContactManifold',
    'DistanceResult',
    'GpuNarrowphaseEngine',
    'GpuRigidStackSolver',
    'is_gpu_collision_available',
]


# ---------------------------------------------------------------------------
# CUDA device header
# ---------------------------------------------------------------------------
COLLISION_DEVICE_CUH = r"""
#ifndef FG_COLLISION_DEVICE_CUH
#define FG_COLLISION_DEVICE_CUH

#define SH_SPHERE 0
#define SH_CAPSULE 1
#define SH_BOX 2
#define SH_CYLINDER 3
#define SH_HULL 4
#define SH_COMPOUND 6

#define MAN_MAX 4
#define POLY_MAX 40
#define FACE_MAXV 20
#define CYL_RIM 12
#define CAND_MAX 24
#define EPA_MAXV 48
#define EPA_MAXF 96
#define EPA_MAXE 96
#define BVH_QSTACK 64
#define FG_BIG 3.0e38f

struct V3 { float x, y, z; };
__device__ __forceinline__ V3 mk3(float x, float y, float z) { V3 r; r.x = x; r.y = y; r.z = z; return r; }
__device__ __forceinline__ V3 add3(V3 a, V3 b) { return mk3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ V3 sub3(V3 a, V3 b) { return mk3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ V3 scl3(V3 a, float s) { return mk3(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ V3 mad3(V3 a, V3 b, float s) { return mk3(a.x + b.x * s, a.y + b.y * s, a.z + b.z * s); }
__device__ __forceinline__ V3 neg3(V3 a) { return mk3(-a.x, -a.y, -a.z); }
__device__ __forceinline__ float dot3(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ V3 crs3(V3 a, V3 b) { return mk3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
__device__ __forceinline__ float len2_3(V3 a) { return dot3(a, a); }
__device__ __forceinline__ float len3(V3 a) { return sqrtf(dot3(a, a)); }
__device__ __forceinline__ V3 nrm3(V3 a, V3 fb) { float l2 = dot3(a, a); if (l2 > 1e-30f) return scl3(a, 1.0f / sqrtf(l2)); return fb; }
__device__ __forceinline__ V3 mid3(V3 a, V3 b) { return mk3(0.5f * (a.x + b.x), 0.5f * (a.y + b.y), 0.5f * (a.z + b.z)); }
__device__ __forceinline__ float comp3(V3 a, int k) { return k == 0 ? a.x : (k == 1 ? a.y : a.z); }
__device__ __forceinline__ V3 axis3(int k, float s) { return mk3(k == 0 ? s : 0.0f, k == 1 ? s : 0.0f, k == 2 ? s : 0.0f); }
__device__ __forceinline__ V3 ld3(const float* p) { return mk3(p[0], p[1], p[2]); }
__device__ __forceinline__ void st3(float* p, V3 v) { p[0] = v.x; p[1] = v.y; p[2] = v.z; }
__device__ __forceinline__ V3 zero3() { return mk3(0.0f, 0.0f, 0.0f); }

struct M3 { float m[9]; };
__device__ __forceinline__ V3 mul_m3(const M3& R, V3 v) {
    return mk3(R.m[0] * v.x + R.m[1] * v.y + R.m[2] * v.z,
               R.m[3] * v.x + R.m[4] * v.y + R.m[5] * v.z,
               R.m[6] * v.x + R.m[7] * v.y + R.m[8] * v.z);
}
__device__ __forceinline__ V3 mulT_m3(const M3& R, V3 v) {
    return mk3(R.m[0] * v.x + R.m[3] * v.y + R.m[6] * v.z,
               R.m[1] * v.x + R.m[4] * v.y + R.m[7] * v.z,
               R.m[2] * v.x + R.m[5] * v.y + R.m[8] * v.z);
}
__device__ __forceinline__ V3 col_m3(const M3& R, int k) { return mk3(R.m[k], R.m[3 + k], R.m[6 + k]); }
__device__ __forceinline__ M3 quat_to_m3(float w, float x, float y, float z) {
    const float n = w * w + x * x + y * y + z * z;
    const float s = (n > 1e-30f) ? 2.0f / n : 0.0f;
    M3 R;
    R.m[0] = 1.0f - s * (y * y + z * z); R.m[1] = s * (x * y - w * z); R.m[2] = s * (x * z + w * y);
    R.m[3] = s * (x * y + w * z); R.m[4] = 1.0f - s * (x * x + z * z); R.m[5] = s * (y * z - w * x);
    R.m[6] = s * (x * z - w * y); R.m[7] = s * (y * z + w * x); R.m[8] = 1.0f - s * (x * x + y * y);
    return R;
}

struct Pose { V3 p; M3 R; };
__device__ __forceinline__ Pose make_pose(const float* p, const float* q) {
    Pose T; T.p = ld3(p); T.R = quat_to_m3(q[0], q[1], q[2], q[3]); return T;
}
__device__ __forceinline__ V3 xf_pt(const Pose& T, V3 v) { return add3(mul_m3(T.R, v), T.p); }
__device__ __forceinline__ V3 ixf_pt(const Pose& T, V3 v) { return mulT_m3(T.R, sub3(v, T.p)); }

// Shape: sphere(r) | capsule(r, hz = half segment) | box(hx,hy,hz) | cylinder(r, hz) | hull(hull id) | compound(child_off, child_cnt)
struct Shape { int type; int hull; int aux; float r; float hx; float hy; float hz; };
// Hull & compound tables:
//   meta[h*8] = {v_off, nv, f_off, nf, fi_off, 0, 0, 0}; verts [*,4]; planes [*,4] (n, d) with
//   n.x <= d inside; faces [*,2] = {start (relative to fi_off), count}; fidx = local vertex ids (CCW from outside).
//   comp_sid[c] = child shape index into (si, sf);
//   comp_xf[c*16] = {px, py, pz, brad, R0..R8, hx, hy, hz} in parent local COM frame.
struct HullTabs {
    const int* meta; const float* verts; const float* planes; const int* faces; const int* fidx;
    const int* si; const float* sf; const int* comp_sid; const float* comp_xf;
};

struct Manifold { V3 p[MAN_MAX]; V3 n[MAN_MAX]; float pen[MAN_MAX]; int count; };
struct CandBuf { V3 p[CAND_MAX]; V3 n[CAND_MAX]; float pen[CAND_MAX]; int flag[CAND_MAX]; int cnt; };

__device__ __forceinline__ Shape load_shape(const int* si, const float* sf, int k) {
    Shape s;
    s.type = si[k * 4 + 0]; s.hull = si[k * 4 + 1]; s.aux = si[k * 4 + 2];
    s.r = sf[k * 4 + 0]; s.hx = sf[k * 4 + 1]; s.hy = sf[k * 4 + 2]; s.hz = sf[k * 4 + 3];
    return s;
}
__device__ __forceinline__ HullTabs make_hull_tabs(
    const int* m, const float* v, const float* p, const int* f, const int* fi,
    const int* si = nullptr, const float* sf = nullptr,
    const int* csid = nullptr, const float* cxf = nullptr
) {
    HullTabs H;
    H.meta = m; H.verts = v; H.planes = p; H.faces = f; H.fidx = fi;
    H.si = si; H.sf = sf; H.comp_sid = csid; H.comp_xf = cxf;
    return H;
}
__device__ __forceinline__ Pose comp_child_pose(const Pose& Tp, const HullTabs& H, int c) {
    const float* xf = H.comp_xf + c * 16;
    Pose Tc;
    Tc.p = xf_pt(Tp, mk3(xf[0], xf[1], xf[2]));
    for (int r = 0; r < 3; ++r) {
        const float a0 = Tp.R.m[r * 3 + 0], a1 = Tp.R.m[r * 3 + 1], a2 = Tp.R.m[r * 3 + 2];
        Tc.R.m[r * 3 + 0] = a0 * xf[4] + a1 * xf[7] + a2 * xf[10];
        Tc.R.m[r * 3 + 1] = a0 * xf[5] + a1 * xf[8] + a2 * xf[11];
        Tc.R.m[r * 3 + 2] = a0 * xf[6] + a1 * xf[9] + a2 * xf[12];
    }
    return Tc;
}
__device__ __forceinline__ void comp_child_aabb(const Pose& Tc, const HullTabs& H, int c, float pad, V3& lo, V3& hi) {
    const float* xf = H.comp_xf + c * 16;
    const float hx = xf[13], hy = xf[14], hz = xf[15];
    const float ex = fabsf(Tc.R.m[0]) * hx + fabsf(Tc.R.m[1]) * hy + fabsf(Tc.R.m[2]) * hz + pad;
    const float ey = fabsf(Tc.R.m[3]) * hx + fabsf(Tc.R.m[4]) * hy + fabsf(Tc.R.m[5]) * hz + pad;
    const float ez = fabsf(Tc.R.m[6]) * hx + fabsf(Tc.R.m[7]) * hy + fabsf(Tc.R.m[8]) * hz + pad;
    lo = mk3(Tc.p.x - ex, Tc.p.y - ey, Tc.p.z - ez);
    hi = mk3(Tc.p.x + ex, Tc.p.y + ey, Tc.p.z + ez);
}
__device__ __forceinline__ float shape_round_radius(const Shape& s) {
    return (s.type == SH_SPHERE || s.type == SH_CAPSULE) ? s.r : 0.0f;
}
__device__ __forceinline__ int shape_is_poly(const Shape& s) { return (s.type == SH_BOX || s.type == SH_HULL) ? 1 : 0; }
__device__ __forceinline__ V3 box_half(const Shape& s) { return mk3(s.hx, s.hy, s.hz); }

// ---------------------------------------------------------------------------- support mappings
__device__ V3 support_core_local(const Shape& s, const HullTabs& H, V3 d) {
    if (s.type == SH_SPHERE) return zero3();
    if (s.type == SH_CAPSULE) return mk3(0.0f, 0.0f, d.z >= 0.0f ? s.hz : -s.hz);
    if (s.type == SH_BOX) return mk3(d.x >= 0.0f ? s.hx : -s.hx, d.y >= 0.0f ? s.hy : -s.hy, d.z >= 0.0f ? s.hz : -s.hz);
    if (s.type == SH_CYLINDER) {
        const float rxy = sqrtf(d.x * d.x + d.y * d.y);
        const float zz = d.z >= 0.0f ? s.hz : -s.hz;
        if (rxy > 1e-12f) return mk3(s.r * d.x / rxy, s.r * d.y / rxy, zz);
        return mk3(0.0f, 0.0f, zz);
    }
    const int* mt = H.meta + s.hull * 8;
    const int vo = mt[0], nv = mt[1];
    float best = -FG_BIG;
    V3 bv = zero3();
    for (int i = 0; i < nv; ++i) {
        const float* vp = H.verts + (vo + i) * 4;
        const float dd = vp[0] * d.x + vp[1] * d.y + vp[2] * d.z;
        if (dd > best) { best = dd; bv = mk3(vp[0], vp[1], vp[2]); }
    }
    return bv;
}
__device__ __forceinline__ V3 support_core_world(const Shape& s, const HullTabs& H, const Pose& T, V3 d) {
    return xf_pt(T, support_core_local(s, H, mulT_m3(T.R, d)));
}
__device__ __forceinline__ V3 support_full_world(const Shape& s, const HullTabs& H, const Pose& T, V3 d) {
    V3 p = support_core_world(s, H, T, d);
    const float r = shape_round_radius(s);
    if (r > 0.0f) p = mad3(p, nrm3(d, mk3(0.0f, 0.0f, 1.0f)), r);
    return p;
}
__device__ void shape_world_aabb(const Shape& s, const HullTabs& H, const Pose& T, float pad, V3& lo, V3& hi) {
    if (s.type == SH_COMPOUND && H.comp_xf != nullptr && s.aux > 0) {
        lo = mk3(FG_BIG, FG_BIG, FG_BIG);
        hi = mk3(-FG_BIG, -FG_BIG, -FG_BIG);
        for (int ic = 0; ic < s.aux; ++ic) {
            const int cid = s.hull + ic;
            const Pose Tc = comp_child_pose(T, H, cid);
            V3 clo, chi;
            comp_child_aabb(Tc, H, cid, pad, clo, chi);
            lo.x = fminf(lo.x, clo.x); lo.y = fminf(lo.y, clo.y); lo.z = fminf(lo.z, clo.z);
            hi.x = fmaxf(hi.x, chi.x); hi.y = fmaxf(hi.y, chi.y); hi.z = fmaxf(hi.z, chi.z);
        }
        return;
    }
    const V3 px = support_full_world(s, H, T, mk3(1.0f, 0.0f, 0.0f));
    const V3 nx = support_full_world(s, H, T, mk3(-1.0f, 0.0f, 0.0f));
    const V3 py = support_full_world(s, H, T, mk3(0.0f, 1.0f, 0.0f));
    const V3 ny = support_full_world(s, H, T, mk3(0.0f, -1.0f, 0.0f));
    const V3 pz = support_full_world(s, H, T, mk3(0.0f, 0.0f, 1.0f));
    const V3 nz = support_full_world(s, H, T, mk3(0.0f, 0.0f, -1.0f));
    lo = mk3(nx.x - pad, ny.y - pad, nz.z - pad);
    hi = mk3(px.x + pad, py.y + pad, pz.z + pad);
}

// ---------------------------------------------------------------------------- vertex enumeration
__device__ __forceinline__ int shape_nverts(const Shape& s, const HullTabs& H) {
    if (s.type == SH_BOX) return 8;
    if (s.type == SH_HULL) return H.meta[s.hull * 8 + 1];
    if (s.type == SH_CYLINDER) return 2 * CYL_RIM;
    return 0;
}
__device__ __forceinline__ V3 shape_vert_local(const Shape& s, const HullTabs& H, int i) {
    if (s.type == SH_BOX) return mk3((i & 1) ? s.hx : -s.hx, (i & 2) ? s.hy : -s.hy, (i & 4) ? s.hz : -s.hz);
    if (s.type == SH_CYLINDER) {
        const int k = i % CYL_RIM;
        const float th = 6.28318530718f * (float)k / (float)CYL_RIM;
        return mk3(s.r * cosf(th), s.r * sinf(th), (i < CYL_RIM) ? -s.hz : s.hz);
    }
    const float* vp = H.verts + (H.meta[s.hull * 8 + 0] + i) * 4;
    return mk3(vp[0], vp[1], vp[2]);
}

// ---------------------------------------------------------------------------- polytope face views
__device__ __forceinline__ int poly_nfaces(const Shape& s, const HullTabs& H) {
    return (s.type == SH_BOX) ? 6 : H.meta[s.hull * 8 + 3];
}
__device__ __forceinline__ void poly_plane_local(const Shape& s, const HullTabs& H, int f, V3& n, float& d) {
    if (s.type == SH_BOX) {
        const int k = f >> 1;
        const float sg = (f & 1) ? -1.0f : 1.0f;
        n = axis3(k, sg);
        d = (k == 0) ? s.hx : ((k == 1) ? s.hy : s.hz);
    } else {
        const float* pl = H.planes + (H.meta[s.hull * 8 + 2] + f) * 4;
        n = mk3(pl[0], pl[1], pl[2]);
        d = pl[3];
    }
}
__device__ int poly_face_verts_local(const Shape& s, const HullTabs& H, int f, V3* out) {
    if (s.type == SH_BOX) {
        const int k = f >> 1;
        const float sg = (f & 1) ? -1.0f : 1.0f;
        const int u = (k + 1) % 3, w = (k + 2) % 3;
        const V3 h = box_half(s);
        const float hk = comp3(h, k), hu = comp3(h, u), hw = comp3(h, w);
        for (int i = 0; i < 4; ++i) {
            const int ii = (sg > 0.0f) ? i : (3 - i);
            const float su = (ii == 0 || ii == 3) ? 1.0f : -1.0f;
            const float sw = (ii < 2) ? 1.0f : -1.0f;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
            const float vk = sg * hk, vu = su * hu, vw = sw * hw;
            if (k == 0) { c0 = vk; c1 = vu; c2 = vw; }
            else if (k == 1) { c1 = vk; c2 = vu; c0 = vw; }
            else { c2 = vk; c0 = vu; c1 = vw; }
            out[i] = mk3(c0, c1, c2);
        }
        return 4;
    }
    const int* mt = H.meta + s.hull * 8;
    const int* fr = H.faces + (mt[2] + f) * 2;
    const int st = fr[0];
    int cnt = fr[1];
    if (cnt > FACE_MAXV) cnt = FACE_MAXV;
    for (int i = 0; i < cnt; ++i) {
        const int vi = H.fidx[mt[4] + st + i];
        const float* vp = H.verts + (mt[0] + vi) * 4;
        out[i] = mk3(vp[0], vp[1], vp[2]);
    }
    return cnt;
}
__device__ int poly_best_face(const Shape& s, const HullTabs& H, const Pose& T, V3 dirW, float& align) {
    const V3 dl = mulT_m3(T.R, dirW);
    if (s.type == SH_BOX) {
        const float ax = fabsf(dl.x), ay = fabsf(dl.y), az = fabsf(dl.z);
        const int k = (ax >= ay && ax >= az) ? 0 : ((ay >= az) ? 1 : 2);
        const float c = comp3(dl, k);
        align = fabsf(c);
        return 2 * k + ((c >= 0.0f) ? 0 : 1);
    }
    const int nf = poly_nfaces(s, H);
    int best = 0;
    float bd = -FG_BIG;
    for (int f = 0; f < nf; ++f) {
        V3 n; float d;
        poly_plane_local(s, H, f, n, d);
        const float dd = dot3(n, dl);
        if (dd > bd) { bd = dd; best = f; }
    }
    align = bd;
    return best;
}

// ---------------------------------------------------------------------------- manifold reduction
__device__ __noinline__ int reduce4(const V3* p, const float* pen, int cnt, int* sel) {
    if (cnt <= 0) return 0;
    int i0 = 0;
    for (int i = 1; i < cnt; ++i) if (pen[i] > pen[i0]) i0 = i;
    sel[0] = i0;
    if (cnt == 1) return 1;
    int i1 = -1;
    float bd = 1e-12f;
    for (int i = 0; i < cnt; ++i) {
        const float d = len2_3(sub3(p[i], p[i0]));
        if (d > bd) { bd = d; i1 = i; }
    }
    if (i1 < 0) return 1;
    sel[1] = i1;
    const V3 e01 = sub3(p[i1], p[i0]);
    int i2 = -1;
    float ba = 1e-20f;
    for (int i = 0; i < cnt; ++i) {
        const float a = len2_3(crs3(e01, sub3(p[i], p[i0])));
        if (a > ba) { ba = a; i2 = i; }
    }
    if (i2 < 0) return 2;
    sel[2] = i2;
    const V3 nt = nrm3(crs3(e01, sub3(p[i2], p[i0])), mk3(0.0f, 0.0f, 1.0f));
    int i3 = -1;
    float bs = 1e-12f;
    for (int i = 0; i < cnt; ++i) {
        const float s01 = dot3(crs3(sub3(p[i1], p[i0]), sub3(p[i], p[i0])), nt);
        const float s12 = dot3(crs3(sub3(p[i2], p[i1]), sub3(p[i], p[i1])), nt);
        const float s20 = dot3(crs3(sub3(p[i0], p[i2]), sub3(p[i], p[i2])), nt);
        const float sc = -fminf(s01, fminf(s12, s20));
        if (sc > bs) { bs = sc; i3 = i; }
    }
    if (i3 < 0) return 3;
    sel[3] = i3;
    return 4;
}

__device__ __noinline__ void cand_filter(CandBuf& C) {
    // Internal-edge suppression: drop edge/vertex-region (flag 0) contacts explained by a face contact
    int has_face = 0;
    for (int i = 0; i < C.cnt; ++i) if (C.flag[i] == 1) { has_face = 1; break; }
    if (!has_face) return;
    int keep[CAND_MAX];
    for (int i = 0; i < C.cnt; ++i) {
        int k = 1;
        if (C.flag[i] == 0) {
            for (int j = 0; j < C.cnt; ++j) {
                if (C.flag[j] == 1 && dot3(C.n[i], C.n[j]) > 0.7f) { k = 0; break; }
            }
        }
        keep[i] = k;
    }
    int w = 0;
    for (int i = 0; i < C.cnt; ++i) {
        if (keep[i]) {
            if (w != i) { C.p[w] = C.p[i]; C.n[w] = C.n[i]; C.pen[w] = C.pen[i]; C.flag[w] = C.flag[i]; }
            ++w;
        }
    }
    C.cnt = w;
}
__device__ __noinline__ void cand_dedupe(CandBuf& C) {
    int w = 0;
    for (int i = 0; i < C.cnt; ++i) {
        int dup = 0;
        for (int j = 0; j < w; ++j) {
            if (len2_3(sub3(C.p[i], C.p[j])) < 1e-10f && dot3(C.n[i], C.n[j]) > 0.999f) {
                if (C.pen[i] > C.pen[j]) { C.p[j] = C.p[i]; C.pen[j] = C.pen[i]; C.n[j] = C.n[i]; C.flag[j] = C.flag[i]; }
                dup = 1; break;
            }
        }
        if (!dup) {
            if (w != i) { C.p[w] = C.p[i]; C.n[w] = C.n[i]; C.pen[w] = C.pen[i]; C.flag[w] = C.flag[i]; }
            ++w;
        }
    }
    C.cnt = w;
}
__device__ __noinline__ void cand_reduce(CandBuf& C) {
    if (C.cnt <= MAN_MAX) return;
    int sel[4];
    const int k = reduce4(C.p, C.pen, C.cnt, sel);
    V3 tp[4]; V3 tn[4]; float tpen[4]; int tf[4];
    for (int j = 0; j < k; ++j) { tp[j] = C.p[sel[j]]; tn[j] = C.n[sel[j]]; tpen[j] = C.pen[sel[j]]; tf[j] = C.flag[sel[j]]; }
    for (int j = 0; j < k; ++j) { C.p[j] = tp[j]; C.n[j] = tn[j]; C.pen[j] = tpen[j]; C.flag[j] = tf[j]; }
    C.cnt = k;
}
__device__ __noinline__ void cand_push(CandBuf& C, V3 p, V3 n, float pen, int flag) {
    if (C.cnt >= CAND_MAX) {
        cand_filter(C);
        cand_dedupe(C);
        if (C.cnt >= CAND_MAX) cand_reduce(C);
    }
    const int k = C.cnt++;
    C.p[k] = p; C.n[k] = n; C.pen[k] = pen; C.flag[k] = flag;
}
__device__ __noinline__ void cand_finalize(CandBuf& C, Manifold& M) {
    cand_filter(C);
    cand_dedupe(C);
    cand_reduce(C);
    M.count = C.cnt;
    for (int j = 0; j < C.cnt; ++j) { M.p[j] = C.p[j]; M.n[j] = C.n[j]; M.pen[j] = C.pen[j]; }
}

// Multi-normal-preserving 4-point reduction for non-convex CompoundShape manifolds:
// - If all candidates share a common normal (e.g., flat cup bottom on floor), uses exact max-area reduce4().
// - If contacts span distinct wall/floor normals (e.g., inside a cup cavity or U-channel), preserves the
//   deepest contact per distinct normal direction first, then maximizes spatial spread up to MAN_MAX=4.
__device__ __noinline__ void cand_reduce_compound(CandBuf& C) {
    if (C.cnt <= MAN_MAX) return;
    int sel[MAN_MAX];
    int i0 = 0;
    for (int i = 1; i < C.cnt; ++i) if (C.pen[i] > C.pen[i0]) i0 = i;
    sel[0] = i0;
    int k = 1;
    while (k < MAN_MAX) {
        int best = -1;
        float bpen = -FG_BIG;
        for (int i = 0; i < C.cnt; ++i) {
            int used = 0;
            float max_dot = -2.0f;
            for (int m = 0; m < k; ++m) {
                if (sel[m] == i) { used = 1; break; }
                const float dp = dot3(C.n[i], C.n[sel[m]]);
                if (dp > max_dot) max_dot = dp;
            }
            if (used || max_dot >= 0.7f) continue;
            if (C.pen[i] > bpen) { bpen = C.pen[i]; best = i; }
        }
        if (best < 0) break;
        sel[k++] = best;
    }
    if (k == 1) {
        k = reduce4(C.p, C.pen, C.cnt, sel);
    } else {
        while (k < MAN_MAX) {
            int best = -1;
            float bscore = -1.0f;
            for (int i = 0; i < C.cnt; ++i) {
                int used = 0;
                float md2 = FG_BIG;
                for (int m = 0; m < k; ++m) {
                    if (sel[m] == i) { used = 1; break; }
                    const float d2 = len2_3(sub3(C.p[i], C.p[sel[m]]));
                    if (d2 < md2) md2 = d2;
                }
                if (used || md2 <= 1e-12f) continue;
                const float sc = md2 + ((C.pen[i] > 0.0f) ? 1e-3f * C.pen[i] : 0.0f);
                if (sc > bscore) { bscore = sc; best = i; }
            }
            if (best < 0) break;
            sel[k++] = best;
        }
    }
    V3 tp[MAN_MAX]; V3 tn[MAN_MAX]; float tpen[MAN_MAX]; int tf[MAN_MAX];
    for (int j = 0; j < k; ++j) { tp[j] = C.p[sel[j]]; tn[j] = C.n[sel[j]]; tpen[j] = C.pen[sel[j]]; tf[j] = C.flag[sel[j]]; }
    for (int j = 0; j < k; ++j) { C.p[j] = tp[j]; C.n[j] = tn[j]; C.pen[j] = tpen[j]; C.flag[j] = tf[j]; }
    C.cnt = k;
}
__device__ __noinline__ void cand_push_compound(CandBuf& C, V3 p, V3 n, float pen) {
    if (C.cnt >= CAND_MAX) {
        cand_dedupe(C);
        if (C.cnt >= CAND_MAX) cand_reduce_compound(C);
    }
    const int k = C.cnt++;
    C.p[k] = p; C.n[k] = n; C.pen[k] = pen; C.flag[k] = 1;
}
__device__ __noinline__ void cand_finalize_compound(CandBuf& C, Manifold& M) {
    cand_dedupe(C);
    cand_reduce_compound(C);
    M.count = C.cnt;
    for (int j = 0; j < C.cnt; ++j) { M.p[j] = C.p[j]; M.n[j] = C.n[j]; M.pen[j] = C.pen[j]; }
}

// ---------------------------------------------------------------------------- polygon clipping
__device__ int clip_poly_plane(const V3* in, int nin, V3* out, V3 pn, float pd) {
    if (nin <= 0) return 0;
    const float eps_clip = 1e-5f;
    if (nin == 1) {
        if (dot3(pn, in[0]) <= pd + eps_clip) { out[0] = in[0]; return 1; }
        return 0;
    }
    int no = 0;
    V3 prev = in[nin - 1];
    float dp = dot3(pn, prev) - pd;
    for (int i = 0; i < nin; ++i) {
        const V3 cur = in[i];
        const float dc = dot3(pn, cur) - pd;
        if (dc <= eps_clip) {
            if (dp > eps_clip) {
                const float t = fminf(fmaxf((dp - eps_clip) / (dp - dc), 0.0f), 1.0f);
                if (no < POLY_MAX) out[no++] = mad3(prev, sub3(cur, prev), t);
            }
            if (no < POLY_MAX) out[no++] = cur;
        } else if (dp <= eps_clip) {
            const float t = fminf(fmaxf((dp - eps_clip) / (dp - dc), 0.0f), 1.0f);
            if (no < POLY_MAX) out[no++] = mad3(prev, sub3(cur, prev), t);
        }
        prev = cur;
        dp = dc;
    }
    return no;
}

// Clip incident polygon against the side planes of the reference face; emit <= 4 deepest/spread points.
__device__ __noinline__ void clip_emit(const V3* refv, int nref, V3 nR, float dR, const V3* incv, int ninc,
                                       float margin, float nsign, Manifold& M) {
    V3 bufA[POLY_MAX];
    V3 bufB[POLY_MAX];
    int n = (ninc > POLY_MAX) ? POLY_MAX : ninc;
    for (int i = 0; i < n; ++i) bufA[i] = incv[i];
    V3 c = zero3();
    for (int e = 0; e < nref; ++e) c = add3(c, refv[e]);
    c = scl3(c, 1.0f / (float)nref);
    int inA = 1;
    for (int e = 0; e < nref && n > 0; ++e) {
        const V3 a = refv[e];
        const V3 b = refv[(e + 1) % nref];
        V3 sn = crs3(sub3(b, a), nR);
        const float l2 = dot3(sn, sn);
        if (l2 < 1e-24f) continue;
        sn = scl3(sn, 1.0f / sqrtf(l2));
        if (dot3(sn, sub3(c, a)) > 0.0f) sn = neg3(sn);
        const float sd = dot3(sn, a);
        if (inA) n = clip_poly_plane(bufA, n, bufB, sn, sd);
        else n = clip_poly_plane(bufB, n, bufA, sn, sd);
        inA = !inA;
    }
    M.count = 0;
    CandBuf C;
    C.cnt = 0;
    const V3 nm = scl3(nR, nsign);
    for (int i = 0; i < n; ++i) {
        const V3 p = inA ? bufA[i] : bufB[i];
        const float depth = dR - dot3(nR, p);
        if (depth >= -margin - 1e-6f) cand_push(C, mad3(p, nR, 0.5f * depth), nm, fmaxf(depth, -margin), 1);
    }
    if (C.cnt == 0) return;
    cand_finalize(C, M);
}

// Incident feature of a shape facing a reference plane with outward normal nR (world points).
__device__ int incident_feature(const Shape& s, const HullTabs& H, const Pose& T, V3 nR, V3* out) {
    const V3 d = neg3(nR);
    if (shape_is_poly(s)) {
        float al;
        const int f = poly_best_face(s, H, T, d, al);
        const int nv = poly_face_verts_local(s, H, f, out);
        for (int i = 0; i < nv; ++i) out[i] = xf_pt(T, out[i]);
        return nv;
    }
    if (s.type == SH_SPHERE) { out[0] = mad3(T.p, d, s.r); return 1; }
    const V3 ax = col_m3(T.R, 2);
    const float c = dot3(ax, d);
    if (s.type == SH_CAPSULE) {
        out[0] = mad3(mad3(T.p, ax, s.hz), d, s.r);
        out[1] = mad3(mad3(T.p, ax, -s.hz), d, s.r);
        return 2;
    }
    if (fabsf(c) > 0.9f) {
        const V3 cc = mad3(T.p, ax, (c > 0.0f) ? s.hz : -s.hz);
        const V3 ux = col_m3(T.R, 0), uy = col_m3(T.R, 1);
        for (int i = 0; i < CYL_RIM; ++i) {
            const float th = 6.28318530718f * (float)i / (float)CYL_RIM;
            out[i] = mad3(mad3(cc, ux, s.r * cosf(th)), uy, s.r * sinf(th));
        }
        return CYL_RIM;
    }
    const V3 rad = nrm3(sub3(d, scl3(ax, c)), col_m3(T.R, 0));
    out[0] = mad3(mad3(T.p, ax, s.hz), rad, s.r);
    out[1] = mad3(mad3(T.p, ax, -s.hz), rad, s.r);
    return 2;
}

// Build a multi-point manifold from a separating/penetration normal n (A->B) by reference-face clipping.
__device__ __noinline__ void convex_manifold(const Shape& A, const Pose& TA, const Shape& B, const Pose& TB,
                                             const HullTabs& H, V3 n, float pen, V3 pa, V3 pb, float margin,
                                             Manifold& M) {
    M.count = 1; M.p[0] = mid3(pa, pb); M.n[0] = n; M.pen[0] = pen;
    const int polyA = shape_is_poly(A), polyB = shape_is_poly(B);
    if (!polyA && !polyB) return;
    float fa = -2.0f, fb = -2.0f;
    int faceA = -1, faceB = -1;
    if (polyA) faceA = poly_best_face(A, H, TA, n, fa);
    if (polyB) faceB = poly_best_face(B, H, TB, neg3(n), fb);
    const int refIsA = (polyA && (!polyB || fa >= fb - 0.02f)) ? 1 : 0;
    const float fbest = refIsA ? fa : fb;
    if (fbest < 0.92f) return;
    const Shape& RS = refIsA ? A : B;
    const Pose& RT = refIsA ? TA : TB;
    const Shape& IS = refIsA ? B : A;
    const Pose& IT = refIsA ? TB : TA;
    if (IS.type == SH_SPHERE) return;
    const int rf = refIsA ? faceA : faceB;
    V3 nl; float dl;
    poly_plane_local(RS, H, rf, nl, dl);
    const V3 nR = mul_m3(RT.R, nl);
    const float dR = dl + dot3(nR, RT.p);
    V3 refv[FACE_MAXV];
    const int nref = poly_face_verts_local(RS, H, rf, refv);
    for (int i = 0; i < nref; ++i) refv[i] = xf_pt(RT, refv[i]);
    V3 incv[POLY_MAX];
    const int ninc = incident_feature(IS, H, IT, nR, incv);
    Manifold T2;
    T2.count = 0;
    clip_emit(refv, nref, nR, dR, incv, ninc, margin, refIsA ? 1.0f : -1.0f, T2);
    if (T2.count > 0) M = T2;
}

// ---------------------------------------------------------------------------- segment / triangle closest points
__device__ void closest_seg_seg(V3 p1, V3 q1, V3 p2, V3 q2, float& s, float& t, V3& c1, V3& c2) {
    const V3 d1 = sub3(q1, p1), d2 = sub3(q2, p2), r = sub3(p1, p2);
    const float a = dot3(d1, d1), e = dot3(d2, d2), f = dot3(d2, r);
    const float eps = 1e-18f;
    if (a <= eps && e <= eps) { s = 0.0f; t = 0.0f; }
    else if (a <= eps) { s = 0.0f; t = fminf(fmaxf(f / e, 0.0f), 1.0f); }
    else {
        const float c = dot3(d1, r);
        if (e <= eps) { t = 0.0f; s = fminf(fmaxf(-c / a, 0.0f), 1.0f); }
        else {
            const float bb = dot3(d1, d2);
            const float den = a * e - bb * bb;
            s = (den > 1e-12f * a * e) ? fminf(fmaxf((bb * f - c * e) / den, 0.0f), 1.0f) : 0.0f;
            t = (bb * s + f) / e;
            if (t < 0.0f) { t = 0.0f; s = fminf(fmaxf(-c / a, 0.0f), 1.0f); }
            else if (t > 1.0f) { t = 1.0f; s = fminf(fmaxf((bb - c) / a, 0.0f), 1.0f); }
        }
    }
    c1 = mad3(p1, d1, s);
    c2 = mad3(p2, d2, t);
}
__device__ __forceinline__ V3 closest_pt_seg(V3 p, V3 a, V3 b) {
    const V3 ab = sub3(b, a);
    const float den = dot3(ab, ab);
    float t = (den > 1e-30f) ? dot3(sub3(p, a), ab) / den : 0.0f;
    t = fminf(fmaxf(t, 0.0f), 1.0f);
    return mad3(a, ab, t);
}
// Ericson closest point on triangle; region = 0 face interior, 1 edge / vertex
__device__ V3 closest_pt_tri(V3 p, V3 a, V3 b, V3 c, int& region) {
    const V3 ab = sub3(b, a), ac = sub3(c, a), ap = sub3(p, a);
    const float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
    region = 1;
    if (d1 <= 0.0f && d2 <= 0.0f) return a;
    const V3 bp = sub3(p, b);
    const float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return b;
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float den = d1 - d3;
        return mad3(a, ab, (den > 1e-30f) ? d1 / den : 0.0f);
    }
    const V3 cp = sub3(p, c);
    const float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return c;
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float den = d2 - d6;
        return mad3(a, ac, (den > 1e-30f) ? d2 / den : 0.0f);
    }
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float den = (d4 - d3) + (d5 - d6);
        return mad3(b, sub3(c, b), (den > 1e-30f) ? (d4 - d3) / den : 0.0f);
    }
    const float sum = va + vb + vc;
    const float inv = (sum > 1e-30f) ? 1.0f / sum : 0.0f;
    region = 0;
    return add3(a, add3(scl3(ab, vb * inv), scl3(ac, vc * inv)));
}
__device__ __forceinline__ int point_in_tri(V3 q, V3 a, V3 b, V3 c, V3 nt) {
    const float tol = -1e-6f;
    if (dot3(crs3(sub3(b, a), sub3(q, a)), nt) < tol * len3(sub3(b, a))) return 0;
    if (dot3(crs3(sub3(c, b), sub3(q, b)), nt) < tol * len3(sub3(c, b))) return 0;
    if (dot3(crs3(sub3(a, c), sub3(q, c)), nt) < tol * len3(sub3(a, c))) return 0;
    return 1;
}

// ---------------------------------------------------------------------------- analytic round / sphere-box
__device__ void emit_round_pair(V3 c1, float r1, V3 c2, float r2, float margin, V3 fb, Manifold& M) {
    const V3 d = sub3(c2, c1);
    const float dist = len3(d);
    const V3 n = (dist > 1e-9f) ? scl3(d, 1.0f / dist) : fb;
    const float pen = r1 + r2 - dist;
    if (pen < -margin || M.count >= MAN_MAX) return;
    const int k = M.count++;
    M.p[k] = mid3(mad3(c1, n, r1), mad3(c2, n, -r2));
    M.n[k] = n;
    M.pen[k] = pen;
}
__device__ void round_round(const Shape& A, const Pose& TA, const Shape& B, const Pose& TB, float margin, Manifold& M) {
    M.count = 0;
    const V3 axA = col_m3(TA.R, 2), axB = col_m3(TB.R, 2);
    const float hA = (A.type == SH_CAPSULE) ? A.hz : 0.0f;
    const float hB = (B.type == SH_CAPSULE) ? B.hz : 0.0f;
    const V3 p1 = mad3(TA.p, axA, -hA), q1 = mad3(TA.p, axA, hA);
    const V3 p2 = mad3(TB.p, axB, -hB), q2 = mad3(TB.p, axB, hB);
    const V3 fb = nrm3(sub3(TB.p, TA.p), mk3(0.0f, 0.0f, 1.0f));
    if (hA > 0.0f && hB > 0.0f && fabsf(dot3(axA, axB)) > 0.995f) {
        const V3 d1 = sub3(q1, p1);
        const float a = dot3(d1, d1);
        const float u0 = dot3(sub3(p2, p1), d1) / a, u1 = dot3(sub3(q2, p1), d1) / a;
        const float lo = fmaxf(0.0f, fminf(u0, u1)), hi = fminf(1.0f, fmaxf(u0, u1));
        if (hi - lo > 1e-4f) {
            for (int k = 0; k < 2; ++k) {
                const V3 ca = mad3(p1, d1, (k == 0) ? lo : hi);
                emit_round_pair(ca, A.r, closest_pt_seg(ca, p2, q2), B.r, margin, fb, M);
            }
            if (M.count > 0) return;
        }
    }
    float s, t; V3 c1, c2;
    closest_seg_seg(p1, q1, p2, q2, s, t, c1, c2);
    emit_round_pair(c1, A.r, c2, B.r, margin, fb, M);
}
// sgn = +1 if box is shape A (normal = box outward), -1 if sphere is shape A
__device__ void sphere_box(V3 c, float r, const Shape& Bx, const Pose& T, float margin, float sgn, Manifold& M) {
    M.count = 0;
    const V3 cl = ixf_pt(T, c);
    const V3 h = box_half(Bx);
    const V3 q = mk3(fminf(fmaxf(cl.x, -h.x), h.x), fminf(fmaxf(cl.y, -h.y), h.y), fminf(fmaxf(cl.z, -h.z), h.z));
    const V3 d = sub3(cl, q);
    const float d2 = dot3(d, d);
    V3 nl, ql;
    float pen;
    if (d2 > 1e-20f) {
        const float dist = sqrtf(d2);
        nl = scl3(d, 1.0f / dist); pen = r - dist; ql = q;
    } else {
        const float px = h.x - fabsf(cl.x), py = h.y - fabsf(cl.y), pz = h.z - fabsf(cl.z);
        const int k = (px <= py && px <= pz) ? 0 : ((py <= pz) ? 1 : 2);
        const float pk = (k == 0) ? px : ((k == 1) ? py : pz);
        nl = axis3(k, (comp3(cl, k) >= 0.0f) ? 1.0f : -1.0f);
        pen = r + pk;
        ql = mad3(cl, nl, pk);
    }
    if (pen < -margin) return;
    const V3 n = mul_m3(T.R, nl);
    M.count = 1;
    M.p[0] = mid3(xf_pt(T, ql), mad3(c, n, -r));
    M.n[0] = scl3(n, sgn);
    M.pen[0] = pen;
}

// ---------------------------------------------------------------------------- box-box SAT
__device__ __noinline__ void box_box_sat(const Shape& A, const Pose& TA, const Shape& B, const Pose& TB,
                                         const HullTabs& H, float margin, Manifold& M) {
    M.count = 0;
    const V3 hA = box_half(A), hB = box_half(B);
    V3 Ax[3]; V3 Bx[3];
    for (int k = 0; k < 3; ++k) { Ax[k] = col_m3(TA.R, k); Bx[k] = col_m3(TB.R, k); }
    const V3 t = sub3(TB.p, TA.p);
    float Ca[9];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) Ca[i * 3 + j] = fabsf(dot3(Ax[i], Bx[j])) + 1e-7f;
    float best = FG_BIG;
    int btype = -1, bi = 0, bj = 0;
    V3 bn = mk3(0.0f, 0.0f, 1.0f);
    for (int i = 0; i < 3; ++i) {
        const float ra = comp3(hA, i);
        const float rb = hB.x * Ca[i * 3 + 0] + hB.y * Ca[i * 3 + 1] + hB.z * Ca[i * 3 + 2];
        const float d = dot3(t, Ax[i]);
        const float pen = ra + rb - fabsf(d);
        if (pen < -margin) return;
        if (pen < best) { best = pen; btype = 0; bi = i; bn = (d >= 0.0f) ? Ax[i] : neg3(Ax[i]); }
    }
    for (int j = 0; j < 3; ++j) {
        const float ra = hA.x * Ca[0 * 3 + j] + hA.y * Ca[1 * 3 + j] + hA.z * Ca[2 * 3 + j];
        const float rb = comp3(hB, j);
        const float d = dot3(t, Bx[j]);
        const float pen = ra + rb - fabsf(d);
        if (pen < -margin) return;
        if (pen < best - 1e-6f) { best = pen; btype = 1; bj = j; bn = (d >= 0.0f) ? Bx[j] : neg3(Bx[j]); }
    }
    const float fbest = best;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            V3 L = crs3(Ax[i], Bx[j]);
            const float l = len3(L);
            if (l < 1e-4f) continue;
            L = scl3(L, 1.0f / l);
            const float ra = hA.x * fabsf(dot3(Ax[0], L)) + hA.y * fabsf(dot3(Ax[1], L)) + hA.z * fabsf(dot3(Ax[2], L));
            const float rb = hB.x * fabsf(dot3(Bx[0], L)) + hB.y * fabsf(dot3(Bx[1], L)) + hB.z * fabsf(dot3(Bx[2], L));
            const float d = dot3(t, L);
            const float pen = ra + rb - fabsf(d);
            if (pen < -margin) return;
            if (pen < fbest - (1e-4f + 0.05f * fabsf(fbest)) && pen < best) {
                best = pen; btype = 2; bi = i; bj = j; bn = (d >= 0.0f) ? L : neg3(L);
            }
        }
    }
    if (btype == 2) {
        V3 pA = TA.p, pB = TB.p;
        for (int k = 0; k < 3; ++k) {
            if (k != bi) pA = mad3(pA, Ax[k], ((dot3(bn, Ax[k]) >= 0.0f) ? 1.0f : -1.0f) * comp3(hA, k));
            if (k != bj) pB = mad3(pB, Bx[k], ((dot3(bn, Bx[k]) >= 0.0f) ? -1.0f : 1.0f) * comp3(hB, k));
        }
        const V3 a0 = mad3(pA, Ax[bi], -comp3(hA, bi)), a1 = mad3(pA, Ax[bi], comp3(hA, bi));
        const V3 b0 = mad3(pB, Bx[bj], -comp3(hB, bj)), b1 = mad3(pB, Bx[bj], comp3(hB, bj));
        float s, tt; V3 c1, c2;
        closest_seg_seg(a0, a1, b0, b1, s, tt, c1, c2);
        M.count = 1; M.p[0] = mid3(c1, c2); M.n[0] = bn; M.pen[0] = best;
        return;
    }
    const int refIsA = (btype == 0) ? 1 : 0;
    const Shape& RS = refIsA ? A : B;
    const Pose& RT = refIsA ? TA : TB;
    const Shape& IS = refIsA ? B : A;
    const Pose& IT = refIsA ? TB : TA;
    const V3 nRdir = refIsA ? bn : neg3(bn);
    float al;
    const int rf = poly_best_face(RS, H, RT, nRdir, al);
    V3 nl; float dl;
    poly_plane_local(RS, H, rf, nl, dl);
    const V3 nR = mul_m3(RT.R, nl);
    const float dR = dl + dot3(nR, RT.p);
    V3 refv[4];
    poly_face_verts_local(RS, H, rf, refv);
    for (int i = 0; i < 4; ++i) refv[i] = xf_pt(RT, refv[i]);
    V3 incv[4];
    const int fi = poly_best_face(IS, H, IT, neg3(nR), al);
    poly_face_verts_local(IS, H, fi, incv);
    for (int i = 0; i < 4; ++i) incv[i] = xf_pt(IT, incv[i]);
    clip_emit(refv, 4, nR, dR, incv, 4, margin, refIsA ? 1.0f : -1.0f, M);
    if (M.count == 0) {
        // Fallback: single support-point contact along bn
        const V3 sa = support_full_world(A, H, TA, bn);
        const V3 sb = support_full_world(B, H, TB, neg3(bn));
        M.count = 1; M.p[0] = mid3(sa, sb); M.n[0] = bn; M.pen[0] = best;
    }
}

// ---------------------------------------------------------------------------- GJK
struct Simplex { V3 w[4]; V3 a[4]; float lam[4]; int n; };

__device__ __forceinline__ void sx_set1(Simplex& S, int i) {
    const V3 w = S.w[i], a = S.a[i];
    S.w[0] = w; S.a[0] = a; S.lam[0] = 1.0f; S.n = 1;
}
__device__ __forceinline__ void sx_set2(Simplex& S, int i, int j, float li, float lj) {
    const V3 wi = S.w[i], ai = S.a[i], wj = S.w[j], aj = S.a[j];
    S.w[0] = wi; S.a[0] = ai; S.w[1] = wj; S.a[1] = aj; S.lam[0] = li; S.lam[1] = lj; S.n = 2;
}
__device__ __forceinline__ void sx_set3(Simplex& S, int i, int j, int k, float li, float lj, float lk) {
    const V3 wi = S.w[i], ai = S.a[i], wj = S.w[j], aj = S.a[j], wk = S.w[k], ak = S.a[k];
    S.w[0] = wi; S.a[0] = ai; S.w[1] = wj; S.a[1] = aj; S.w[2] = wk; S.a[2] = ak;
    S.lam[0] = li; S.lam[1] = lj; S.lam[2] = lk; S.n = 3;
}
__device__ __forceinline__ V3 sx_eval(const Simplex& S) {
    V3 v = zero3();
    for (int i = 0; i < S.n; ++i) v = mad3(v, S.w[i], S.lam[i]);
    return v;
}
__device__ void sx_seg(Simplex& S, int i, int j) {
    const V3 A = S.w[i], Bv = S.w[j];
    const V3 ab = sub3(Bv, A);
    const float den = dot3(ab, ab);
    if (den < 1e-30f) { sx_set1(S, i); return; }
    const float t = -dot3(A, ab) / den;
    if (t <= 0.0f) sx_set1(S, i);
    else if (t >= 1.0f) sx_set1(S, j);
    else sx_set2(S, i, j, 1.0f - t, t);
}
__device__ void sx_tri(Simplex& S, int ia, int ib, int ic) {
    const V3 a = S.w[ia], b = S.w[ib], c = S.w[ic];
    const V3 ab = sub3(b, a), ac = sub3(c, a), ap = neg3(a);
    const float area2 = len2_3(crs3(ab, ac));
    const float scale2 = fmaxf(len2_3(ab), len2_3(ac));
    if (area2 <= 1e-12f * scale2 * scale2) {
        // Degenerate triangle: best of its three edges
        Simplex T0 = S; sx_seg(T0, ia, ib); const float d0 = len2_3(sx_eval(T0));
        Simplex T1 = S; sx_seg(T1, ia, ic); const float d1 = len2_3(sx_eval(T1));
        Simplex T2 = S; sx_seg(T2, ib, ic); const float d2 = len2_3(sx_eval(T2));
        if (d0 <= d1 && d0 <= d2) S = T0; else if (d1 <= d2) S = T1; else S = T2;
        return;
    }
    const float d1 = dot3(ab, ap), d2 = dot3(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) { sx_set1(S, ia); return; }
    const V3 bp = neg3(b);
    const float d3 = dot3(ab, bp), d4 = dot3(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) { sx_set1(S, ib); return; }
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float den = d1 - d3;
        const float v = (den > 1e-30f) ? d1 / den : 0.0f;
        sx_set2(S, ia, ib, 1.0f - v, v); return;
    }
    const V3 cp = neg3(c);
    const float d5 = dot3(ab, cp), d6 = dot3(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) { sx_set1(S, ic); return; }
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        const float den = d2 - d6;
        const float w = (den > 1e-30f) ? d2 / den : 0.0f;
        sx_set2(S, ia, ic, 1.0f - w, w); return;
    }
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        const float den = (d4 - d3) + (d5 - d6);
        const float w = (den > 1e-30f) ? (d4 - d3) / den : 0.0f;
        sx_set2(S, ib, ic, 1.0f - w, w); return;
    }
    const float inv = 1.0f / (va + vb + vc);
    const float v = vb * inv, w = vc * inv;
    sx_set3(S, ia, ib, ic, 1.0f - v - w, v, w);
}
// Returns 1 if the origin lies inside the tetrahedron (overlap); otherwise reduces S to the closest face feature.
__device__ int sx_tet(Simplex& S) {
    const V3 w0 = S.w[0], w1 = S.w[1], w2 = S.w[2], w3 = S.w[3];
    float L = len2_3(sub3(w1, w0));
    L = fmaxf(L, len2_3(sub3(w2, w0)));
    L = fmaxf(L, len2_3(sub3(w3, w0)));
    const float vol = dot3(crs3(sub3(w1, w0), sub3(w2, w0)), sub3(w3, w0));
    const int degenerate = (fabsf(vol) <= 1e-9f * L * sqrtf(L)) ? 1 : 0;
    float best = FG_BIG;
    Simplex bestS = S;
    int any_out = 0;
    for (int f = 0; f < 4; ++f) {
        const int ia = (f == 3) ? 1 : 0;
        const int ib = (f == 0) ? 1 : ((f == 1) ? 3 : ((f == 2) ? 2 : 3));
        const int ic = (f == 0) ? 2 : ((f == 1) ? 1 : ((f == 2) ? 3 : 2));
        const int io = 3 - f;
        const V3 a = S.w[ia], b = S.w[ib], c = S.w[ic];
        const V3 n = crs3(sub3(b, a), sub3(c, a));
        const float so = dot3(n, sub3(S.w[io], a));
        const float s0 = dot3(n, neg3(a));
        if (degenerate || so * s0 < 0.0f) {
            any_out = 1;
            Simplex T = S;
            sx_tri(T, ia, ib, ic);
            const float d = len2_3(sx_eval(T));
            if (d < best) { best = d; bestS = T; }
        }
    }
    if (!any_out) return 1;
    S = bestS;
    return 0;
}

struct GjkOut { float dist; V3 pa; V3 pb; int overlap; Simplex S; };

__device__ __noinline__ void gjk_run(const Shape& A, const Pose& TA, const Shape& B, const Pose& TB, const HullTabs& H, GjkOut& o) {
    Simplex S;
    S.n = 0;
    V3 v = sub3(TA.p, TB.p);
    if (len2_3(v) < 1e-20f) v = mk3(1.0f, 0.0f, 0.0f);
    float vv = FG_BIG;
    o.overlap = 0;
    for (int it = 0; it < 64; ++it) {
        const V3 a = support_core_world(A, H, TA, neg3(v));
        const V3 b = support_core_world(B, H, TB, v);
        const V3 w = sub3(a, b);
        if (S.n > 0) {
            const float vw = dot3(v, w);
            if (vv - vw <= 1e-6f * vv + 1e-13f) break;
            int dup = 0;
            for (int i = 0; i < S.n; ++i) if (len2_3(sub3(S.w[i], w)) < 1e-14f) dup = 1;
            if (dup) break;
        }
        S.w[S.n] = w; S.a[S.n] = a; S.lam[S.n] = 1.0f; S.n += 1;
        int inside = 0;
        if (S.n == 1) S.lam[0] = 1.0f;
        else if (S.n == 2) sx_seg(S, 0, 1);
        else if (S.n == 3) sx_tri(S, 0, 1, 2);
        else inside = sx_tet(S);
        if (inside) { o.overlap = 1; vv = 0.0f; break; }
        const V3 nv = sx_eval(S);
        const float nvv = dot3(nv, nv);
        const int no_progress = (nvv >= vv) ? 1 : 0;
        v = nv; vv = nvv;
        if (nvv < 1e-12f) { o.overlap = 1; break; }
        if (no_progress) break;
    }
    V3 pa = zero3(), pw = zero3();
    for (int i = 0; i < S.n; ++i) { pa = mad3(pa, S.a[i], S.lam[i]); pw = mad3(pw, S.w[i], S.lam[i]); }
    o.pa = pa;
    o.pb = sub3(pa, pw);
    o.dist = o.overlap ? 0.0f : sqrtf(fmaxf(vv, 0.0f));
    o.S = S;
}

// ---------------------------------------------------------------------------- EPA
struct EpaPoly {
    V3 w[EPA_MAXV]; V3 a[EPA_MAXV]; int nv;
    int fv[EPA_MAXF * 3]; V3 fn[EPA_MAXF]; float fd[EPA_MAXF]; int alive[EPA_MAXF]; int nf;
    int ev[EPA_MAXE * 2]; int ne;
    V3 inner;
};
struct EpaOut { float depth; V3 n; V3 pa; V3 pb; int ok; };

__device__ int epa_add_face(EpaPoly& P, int i, int j, int k) {
    int slot = -1;
    if (P.nf < EPA_MAXF) { slot = P.nf; P.nf += 1; }
    else { for (int f = 0; f < P.nf; ++f) if (!P.alive[f]) { slot = f; break; } }
    if (slot < 0) return 0;
    V3 n = crs3(sub3(P.w[j], P.w[i]), sub3(P.w[k], P.w[i]));
    const float l2 = dot3(n, n);
    int jj = j, kk = k;
    float fd = FG_BIG;
    if (l2 > 1e-30f) {
        n = scl3(n, 1.0f / sqrtf(l2));
        if (dot3(n, sub3(P.w[i], P.inner)) < 0.0f) { n = neg3(n); jj = k; kk = j; }
        fd = dot3(n, P.w[i]);
    } else {
        n = zero3();
    }
    P.fv[slot * 3 + 0] = i; P.fv[slot * 3 + 1] = jj; P.fv[slot * 3 + 2] = kk;
    P.fn[slot] = n; P.fd[slot] = fd; P.alive[slot] = 1;
    return 1;
}
__device__ void epa_witness(const EpaPoly& P, int f, EpaOut& o) {
    const int i = P.fv[f * 3 + 0], j = P.fv[f * 3 + 1], k = P.fv[f * 3 + 2];
    const V3 n = P.fn[f];
    const float d = P.fd[f];
    const V3 p = scl3(n, d);
    const V3 v0 = sub3(P.w[j], P.w[i]), v1 = sub3(P.w[k], P.w[i]), v2 = sub3(p, P.w[i]);
    const float d00 = dot3(v0, v0), d01 = dot3(v0, v1), d11 = dot3(v1, v1);
    const float d20 = dot3(v2, v0), d21 = dot3(v2, v1);
    const float den = d00 * d11 - d01 * d01;
    float lv = 1.0f / 3.0f, lw = 1.0f / 3.0f;
    if (den > 1e-30f) { lv = (d11 * d20 - d01 * d21) / den; lw = (d00 * d21 - d01 * d20) / den; }
    const float lu = 1.0f - lv - lw;
    const V3 pa = add3(add3(scl3(P.a[i], lu), scl3(P.a[j], lv)), scl3(P.a[k], lw));
    o.pa = pa;
    o.pb = sub3(pa, p);
    o.n = n;
    o.depth = fmaxf(d, 0.0f);
    o.ok = 1;
}
__device__ int epa_try_add(EpaPoly& P, const Shape& A, const Pose& TA, const Shape& B, const Pose& TB, const HullTabs& H, V3 d) {
    const V3 a = support_core_world(A, H, TA, d);
    const V3 w = sub3(a, support_core_world(B, H, TB, neg3(d)));
    for (int i = 0; i < P.nv; ++i) if (len2_3(sub3(P.w[i], w)) < 1e-12f) return 0;
    P.w[P.nv] = w; P.a[P.nv] = a; P.nv += 1;
    return 1;
}
__device__ __noinline__ void epa_run(const Shape& A, const Pose& TA, const Shape& B, const Pose& TB, const HullTabs& H,
                                     const Simplex& S0, EpaOut& o) {
    EpaPoly P;
    o.ok = 0; o.depth = 0.0f; o.n = mk3(0.0f, 0.0f, 1.0f); o.pa = TA.p; o.pb = TB.p;
    P.nv = 0; P.nf = 0; P.ne = 0;
    for (int i = 0; i < S0.n; ++i) {
        int dup = 0;
        for (int j = 0; j < P.nv; ++j) if (len2_3(sub3(P.w[j], S0.w[i])) < 1e-12f) dup = 1;
        if (!dup) { P.w[P.nv] = S0.w[i]; P.a[P.nv] = S0.a[i]; P.nv += 1; }
    }
    if (P.nv == 0) {
        epa_try_add(P, A, TA, B, TB, H, mk3(1.0f, 0.0f, 0.0f));
    }
    if (P.nv == 1) {
        for (int k = 0; k < 6 && P.nv < 2; ++k) epa_try_add(P, A, TA, B, TB, H, axis3(k >> 1, (k & 1) ? -1.0f : 1.0f));
    }
    if (P.nv == 2) {
        const V3 dl = sub3(P.w[1], P.w[0]);
        const float ax = fabsf(dl.x), ay = fabsf(dl.y), az = fabsf(dl.z);
        const int k = (ax <= ay && ax <= az) ? 0 : ((ay <= az) ? 1 : 2);
        const V3 e1 = nrm3(crs3(dl, axis3(k, 1.0f)), mk3(0.0f, 0.0f, 1.0f));
        const V3 e2 = nrm3(crs3(dl, e1), mk3(0.0f, 1.0f, 0.0f));
        const float dl2 = fmaxf(dot3(dl, dl), 1e-30f);
        for (int q = 0; q < 8 && P.nv < 3; ++q) {
            const float th = 0.785398163f * (float)q;
            const V3 dd = add3(scl3(e1, cosf(th)), scl3(e2, sinf(th)));
            const int nv0 = P.nv;
            if (epa_try_add(P, A, TA, B, TB, H, dd)) {
                const float off2 = len2_3(crs3(sub3(P.w[nv0], P.w[0]), dl)) / dl2;
                if (off2 < 1e-12f) P.nv = nv0;
            }
        }
    }
    if (P.nv == 3) {
        const V3 nn = crs3(sub3(P.w[1], P.w[0]), sub3(P.w[2], P.w[0]));
        const V3 un = nrm3(nn, mk3(0.0f, 0.0f, 1.0f));
        for (int q = 0; q < 2 && P.nv < 4; ++q) {
            const int nv0 = P.nv;
            if (epa_try_add(P, A, TA, B, TB, H, (q == 0) ? un : neg3(un))) {
                if (fabsf(dot3(un, sub3(P.w[nv0], P.w[0]))) < 1e-7f) P.nv = nv0;
            }
        }
    }
    if (P.nv < 4) return;
    {
        const float vol = dot3(crs3(sub3(P.w[1], P.w[0]), sub3(P.w[2], P.w[0])), sub3(P.w[3], P.w[0]));
        if (fabsf(vol) < 1e-18f) return;
    }
    P.inner = scl3(add3(add3(P.w[0], P.w[1]), add3(P.w[2], P.w[3])), 0.25f);
    epa_add_face(P, 0, 1, 2);
    epa_add_face(P, 0, 3, 1);
    epa_add_face(P, 0, 2, 3);
    epa_add_face(P, 1, 3, 2);
    for (int it = 0; it < 64; ++it) {
        int best = -1;
        float bd = FG_BIG;
        for (int f = 0; f < P.nf; ++f) if (P.alive[f] && P.fd[f] < bd) { bd = P.fd[f]; best = f; }
        if (best < 0 || bd >= 1e37f) break;
        epa_witness(P, best, o);
        const V3 n = P.fn[best];
        const V3 a = support_core_world(A, H, TA, n);
        const V3 w = sub3(a, support_core_world(B, H, TB, neg3(n)));
        const float dw = dot3(w, n);
        if (dw - bd <= 2e-6f + 1e-4f * fabsf(bd)) break;
        if (P.nv >= EPA_MAXV) break;
        int dup = 0;
        for (int i = 0; i < P.nv; ++i) if (len2_3(sub3(P.w[i], w)) < 1e-14f) dup = 1;
        if (dup) break;
        const int iw = P.nv;
        P.w[iw] = w; P.a[iw] = a; P.nv += 1;
        P.ne = 0;
        int overflow = 0;
        for (int f = 0; f < P.nf && !overflow; ++f) {
            if (!P.alive[f]) continue;
            if (dot3(P.fn[f], sub3(w, P.w[P.fv[f * 3]])) <= 1e-7f && f != best) continue;
            P.alive[f] = 0;
            for (int e = 0; e < 3; ++e) {
                const int u = P.fv[f * 3 + e];
                const int vv = P.fv[f * 3 + ((e + 1) % 3)];
                int found = -1;
                for (int q = 0; q < P.ne; ++q) {
                    const int eu = P.ev[q * 2], evv = P.ev[q * 2 + 1];
                    if ((eu == vv && evv == u) || (eu == u && evv == vv)) { found = q; break; }
                }
                if (found >= 0) {
                    P.ev[found * 2] = P.ev[(P.ne - 1) * 2];
                    P.ev[found * 2 + 1] = P.ev[(P.ne - 1) * 2 + 1];
                    P.ne -= 1;
                } else if (P.ne < EPA_MAXE) {
                    P.ev[P.ne * 2] = u; P.ev[P.ne * 2 + 1] = vv; P.ne += 1;
                } else {
                    overflow = 1;
                }
            }
        }
        if (overflow) break;
        for (int q = 0; q < P.ne; ++q) {
            if (!epa_add_face(P, P.ev[q * 2], P.ev[q * 2 + 1], iw)) { overflow = 1; break; }
        }
        if (overflow) break;
    }
}

// ---------------------------------------------------------------------------- convex dispatcher
__device__ __noinline__ void collide_convex(const Shape& A, const Pose& TA, const Shape& B, const Pose& TB,
                                            const HullTabs& H, float margin, int force_gjk, Manifold& M) {
    M.count = 0;
    if (!isfinite(TA.p.x) || !isfinite(TA.p.y) || !isfinite(TA.p.z) ||
        !isfinite(TB.p.x) || !isfinite(TB.p.y) || !isfinite(TB.p.z)) return;
    const int ta = A.type, tb = B.type;
    const int roundA = (ta == SH_SPHERE || ta == SH_CAPSULE) ? 1 : 0;
    const int roundB = (tb == SH_SPHERE || tb == SH_CAPSULE) ? 1 : 0;
    if (roundA && roundB) { round_round(A, TA, B, TB, margin, M); return; }
    if (!force_gjk) {
        if (ta == SH_BOX && tb == SH_BOX) { box_box_sat(A, TA, B, TB, H, margin, M); return; }
        if (ta == SH_SPHERE && tb == SH_BOX) { sphere_box(TA.p, A.r, B, TB, margin, -1.0f, M); return; }
        if (ta == SH_BOX && tb == SH_SPHERE) { sphere_box(TB.p, B.r, A, TA, margin, 1.0f, M); return; }
    }
    GjkOut g;
    gjk_run(A, TA, B, TB, H, g);
    const float rA = shape_round_radius(A), rB = shape_round_radius(B);
    V3 n, pa, pb;
    float pen;
    if (!g.overlap && g.dist > 1e-6f) {
        n = scl3(sub3(g.pb, g.pa), 1.0f / g.dist);
        const float sep = g.dist - rA - rB;
        if (sep > margin) return;
        pen = -sep;
        pa = mad3(g.pa, n, rA);
        pb = mad3(g.pb, n, -rB);
    } else {
        EpaOut e;
        epa_run(A, TA, B, TB, H, g.S, e);
        if (e.ok) {
            n = e.n;
            pen = e.depth + rA + rB;
            pa = mad3(e.pa, n, rA);
            pb = mad3(e.pb, n, -rB);
        } else {
            n = nrm3(sub3(TB.p, TA.p), mk3(0.0f, 0.0f, 1.0f));
            pa = support_full_world(A, H, TA, n);
            pb = support_full_world(B, H, TB, neg3(n));
            pen = dot3(sub3(pa, pb), n);
        }
    }
    convex_manifold(A, TA, B, TB, H, n, pen, pa, pb, margin, M);
}

// Signed distance (GJK separated / EPA penetration): returns status 0 separated, 1 penetrating, 2 fallback
__device__ __noinline__ int convex_distance(const Shape& A, const Pose& TA, const Shape& B, const Pose& TB,
                                            const HullTabs& H, float& dist, V3& n, V3& pa, V3& pb) {
    if (!isfinite(TA.p.x) || !isfinite(TA.p.y) || !isfinite(TA.p.z) ||
        !isfinite(TB.p.x) || !isfinite(TB.p.y) || !isfinite(TB.p.z)) {
        dist = 0.0f; n = mk3(0.0f, 0.0f, 1.0f); pa = zero3(); pb = zero3(); return 2;
    }
    const int roundA = (A.type == SH_SPHERE || A.type == SH_CAPSULE) ? 1 : 0;
    const int roundB = (B.type == SH_SPHERE || B.type == SH_CAPSULE) ? 1 : 0;
    if (roundA && roundB) {
        const V3 axA = col_m3(TA.R, 2), axB = col_m3(TB.R, 2);
        const float hA = (A.type == SH_CAPSULE) ? A.hz : 0.0f, hB = (B.type == SH_CAPSULE) ? B.hz : 0.0f;
        float s, t; V3 c1, c2;
        closest_seg_seg(mad3(TA.p, axA, -hA), mad3(TA.p, axA, hA), mad3(TB.p, axB, -hB), mad3(TB.p, axB, hB), s, t, c1, c2);
        const float d = len3(sub3(c2, c1));
        n = (d > 1e-9f) ? scl3(sub3(c2, c1), 1.0f / d) : nrm3(sub3(TB.p, TA.p), mk3(0.0f, 0.0f, 1.0f));
        dist = d - A.r - B.r;
        pa = mad3(c1, n, A.r); pb = mad3(c2, n, -B.r);
        return dist < 0.0f ? 1 : 0;
    }
    GjkOut g;
    gjk_run(A, TA, B, TB, H, g);
    const float rA = shape_round_radius(A), rB = shape_round_radius(B);
    if (!g.overlap && g.dist > 1e-6f) {
        n = scl3(sub3(g.pb, g.pa), 1.0f / g.dist);
        dist = g.dist - rA - rB;
        pa = mad3(g.pa, n, rA); pb = mad3(g.pb, n, -rB);
        return dist < 0.0f ? 1 : 0;
    }
    EpaOut e;
    epa_run(A, TA, B, TB, H, g.S, e);
    if (e.ok) {
        n = e.n; dist = -(e.depth + rA + rB);
        pa = mad3(e.pa, n, rA); pb = mad3(e.pb, n, -rB);
        return 1;
    }
    n = nrm3(sub3(TB.p, TA.p), mk3(0.0f, 0.0f, 1.0f));
    pa = support_full_world(A, H, TA, n);
    pb = support_full_world(B, H, TB, neg3(n));
    dist = -dot3(sub3(pa, pb), n);
    return 2;
}

// ---------------------------------------------------------------------------- triangle-mesh narrowphase
__device__ int shape_point_pen(const Shape& S, const HullTabs& H, const Pose& T, V3 q, V3 nt, float& pen, V3& push) {
    const V3 ql = ixf_pt(T, q);
    float best = FG_BIG;
    V3 bn = zero3();
    if (S.type == SH_CYLINDER) {
        const float rr = sqrtf(ql.x * ql.x + ql.y * ql.y);
        if (fabsf(ql.z) >= S.hz || rr >= S.r) return 0;
        const V3 ez = col_m3(T.R, 2);
        const float p1 = S.hz - ql.z;
        if (dot3(neg3(ez), nt) > 0.3f && p1 < best) { best = p1; bn = neg3(ez); }
        const float p2 = S.hz + ql.z;
        if (dot3(ez, nt) > 0.3f && p2 < best) { best = p2; bn = ez; }
        if (rr > 1e-9f) {
            const float p3 = S.r - rr;
            const V3 d3 = neg3(mul_m3(T.R, mk3(ql.x / rr, ql.y / rr, 0.0f)));
            if (dot3(d3, nt) > 0.3f && p3 < best) { best = p3; bn = d3; }
        }
    } else {
        const int nf = poly_nfaces(S, H);
        for (int f = 0; f < nf; ++f) {
            V3 n; float d;
            poly_plane_local(S, H, f, n, d);
            const float s = d - dot3(n, ql);
            if (s <= 0.0f) return 0;
            const V3 pw = neg3(mul_m3(T.R, n));
            if (dot3(pw, nt) > 0.3f && s < best) { best = s; bn = pw; }
        }
    }
    if (best >= 1e37f) return 0;
    pen = best;
    push = bn;
    return 1;
}
__device__ int seg_clip_poly(const Shape& S, const HullTabs& H, const Pose& T, V3 s0, V3 s1, V3& mid) {
    const V3 a = ixf_pt(T, s0), b = ixf_pt(T, s1);
    const V3 d = sub3(b, a);
    float t0 = 0.0f, t1 = 1.0f;
    const int nf = poly_nfaces(S, H);
    for (int f = 0; f < nf; ++f) {
        V3 n; float dd;
        poly_plane_local(S, H, f, n, dd);
        const float num = dd - dot3(n, a);
        const float den = dot3(n, d);
        if (fabsf(den) < 1e-12f) { if (num < 0.0f) return 0; continue; }
        const float t = num / den;
        if (den > 0.0f) t1 = fminf(t1, t); else t0 = fmaxf(t0, t);
        if (t0 >= t1) return 0;
    }
    if (t0 <= 0.0f && t1 >= 1.0f) return 0;
    mid = mad3(s0, sub3(s1, s0), 0.5f * (t0 + t1));
    return 1;
}
__device__ void sphere_tri(V3 c, float r, V3 a, V3 b, V3 cc, V3 nt, float margin, CandBuf& C) {
    const float sd = dot3(nt, sub3(c, a));
    if (sd < 0.0f || sd > r + margin) return;
    int region;
    const V3 q = closest_pt_tri(c, a, b, cc, region);
    const V3 d = sub3(c, q);
    const float dist = len3(d);
    if (dist > r + margin) return;
    const V3 n = (region == 0 || dist < 1e-9f) ? nt : scl3(d, 1.0f / dist);
    const float pen = r - dist;
    const int is_face = (region == 0 || dot3(n, nt) > 0.9999f) ? 1 : 0;
    cand_push(C, mid3(mad3(c, n, -r), q), n, pen, is_face);
}
__device__ void tri_collide(const Shape& S, const HullTabs& H, const Pose& T, V3 a, V3 b, V3 c, float margin, float maxd, CandBuf& C) {
    V3 nt = crs3(sub3(b, a), sub3(c, a));
    const float l2 = dot3(nt, nt);
    if (l2 < 1e-24f) return;
    nt = scl3(nt, 1.0f / sqrtf(l2));
    if (S.type == SH_SPHERE) { sphere_tri(T.p, S.r, a, b, c, nt, margin, C); return; }
    if (S.type == SH_CAPSULE) {
        const V3 ax = col_m3(T.R, 2);
        const V3 p0 = mad3(T.p, ax, -S.hz), p1 = mad3(T.p, ax, S.hz);
        sphere_tri(p0, S.r, a, b, c, nt, margin, C);
        sphere_tri(p1, S.r, a, b, c, nt, margin, C);
        for (int e = 0; e < 3; ++e) {
            const V3 e0 = (e == 0) ? a : ((e == 1) ? b : c);
            const V3 e1 = (e == 0) ? b : ((e == 1) ? c : a);
            float s, t; V3 c1, c2;
            closest_seg_seg(p0, p1, e0, e1, s, t, c1, c2);
            if (s > 1e-4f && s < 1.0f - 1e-4f) sphere_tri(c1, S.r, a, b, c, nt, margin, C);
        }
        return;
    }
    const float cs = dot3(nt, sub3(T.p, a));
    if (cs <= 0.0f) return;  // one-sided: body center must be in front of the triangle
    const int nv = shape_nverts(S, H);
    for (int i = 0; i < nv; ++i) {
        const V3 w = xf_pt(T, shape_vert_local(S, H, i));
        const float s = dot3(nt, sub3(w, a));
        if (s < margin && s > -maxd) {
            if (point_in_tri(mad3(w, nt, -s), a, b, c, nt)) cand_push(C, mad3(w, nt, -0.5f * s), nt, -s, 1);
        }
    }
    for (int k = 0; k < 3; ++k) {
        const V3 q = (k == 0) ? a : ((k == 1) ? b : c);
        float pen; V3 push;
        if (shape_point_pen(S, H, T, q, nt, pen, push)) cand_push(C, q, push, pen, 2);
    }
    if (S.type != SH_CYLINDER) {
        for (int e = 0; e < 3; ++e) {
            const V3 e0 = (e == 0) ? a : ((e == 1) ? b : c);
            const V3 e1 = (e == 0) ? b : ((e == 1) ? c : a);
            V3 mid;
            if (seg_clip_poly(S, H, T, e0, e1, mid)) {
                float pen; V3 push;
                if (shape_point_pen(S, H, T, mid, nt, pen, push)) cand_push(C, mid, push, pen, 2);
            }
        }
    }
}
__device__ __noinline__ void mesh_collide(const Shape& S, const HullTabs& H, const Pose& T, const int4* __restrict__ nodes,
                                          const int4* __restrict__ tris, float margin, Manifold& M) {
    M.count = 0;
    if (nodes == nullptr || tris == nullptr ||
        !isfinite(T.p.x) || !isfinite(T.p.y) || !isfinite(T.p.z)) return;
    V3 lo, hi;
    shape_world_aabb(S, H, T, margin, lo, hi);
    const float maxd = len3(sub3(hi, lo));
    CandBuf C;
    C.cnt = 0;
    int stack[BVH_QSTACK];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        const int nd = stack[--sp];
        const int4 n0 = nodes[nd * 2 + 0];
        const int4 n1 = nodes[nd * 2 + 1];
        if (__int_as_float(n0.x) > hi.x || __int_as_float(n1.x) < lo.x ||
            __int_as_float(n0.y) > hi.y || __int_as_float(n1.y) < lo.y ||
            __int_as_float(n0.z) > hi.z || __int_as_float(n1.z) < lo.z) continue;
        if (n1.w < 0) {
            const int t0 = n0.w, t1 = n0.w - n1.w;
            for (int ti = t0; ti < t1; ++ti) {
                const int4 r0 = tris[ti * 3 + 0];
                const int4 r1 = tris[ti * 3 + 1];
                const int4 r2 = tris[ti * 3 + 2];
                const V3 v0 = mk3(__int_as_float(r0.x), __int_as_float(r0.y), __int_as_float(r0.z));
                const V3 v1 = add3(v0, mk3(__int_as_float(r1.x), __int_as_float(r1.y), __int_as_float(r1.z)));
                const V3 v2 = add3(v0, mk3(__int_as_float(r2.x), __int_as_float(r2.y), __int_as_float(r2.z)));
                const V3 tlo = mk3(fminf(v0.x, fminf(v1.x, v2.x)), fminf(v0.y, fminf(v1.y, v2.y)), fminf(v0.z, fminf(v1.z, v2.z)));
                const V3 thi = mk3(fmaxf(v0.x, fmaxf(v1.x, v2.x)), fmaxf(v0.y, fmaxf(v1.y, v2.y)), fmaxf(v0.z, fmaxf(v1.z, v2.z)));
                if (tlo.x > hi.x || thi.x < lo.x || tlo.y > hi.y || thi.y < lo.y || tlo.z > hi.z || thi.z < lo.z) continue;
                tri_collide(S, H, T, v0, v1, v2, margin, maxd, C);
            }
        } else if (sp + 2 <= BVH_QSTACK) {
            stack[sp++] = n1.w;
            stack[sp++] = n0.w;
        }
    }
    cand_finalize(C, M);
}

// ---------------------------------------------------------------------------- ground plane z = gz
__device__ void ground_collide(const Shape& S, const HullTabs& H, const Pose& T, float gz, float margin, Manifold& M) {
    CandBuf C;
    C.cnt = 0;
    const V3 up = mk3(0.0f, 0.0f, 1.0f);
    if (S.type == SH_SPHERE || S.type == SH_CAPSULE) {
        const int np = (S.type == SH_SPHERE) ? 1 : 2;
        const V3 ax = col_m3(T.R, 2);
        for (int k = 0; k < np; ++k) {
            const V3 c = (np == 1) ? T.p : mad3(T.p, ax, (k == 0) ? S.hz : -S.hz);
            const float s = c.z - S.r - gz;
            if (s < margin) cand_push(C, mk3(c.x, c.y, c.z - S.r - 0.5f * s), up, -s, 1);
        }
    } else {
        const int nv = shape_nverts(S, H);
        for (int i = 0; i < nv; ++i) {
            const V3 w = xf_pt(T, shape_vert_local(S, H, i));
            const float s = w.z - gz;
            if (s < margin) cand_push(C, mk3(w.x, w.y, w.z - 0.5f * s), up, -s, 1);
        }
    }
    cand_finalize(C, M);
}

// ---------------------------------------------------------------------------- compound-aware dispatchers
__device__ __noinline__ void collide_shape(const Shape& A, const Pose& TA, const Shape& B, const Pose& TB,
                                           const HullTabs& H, float margin, int force_gjk, Manifold& M) {
    if (A.type != SH_COMPOUND && B.type != SH_COMPOUND) {
        collide_convex(A, TA, B, TB, H, margin, force_gjk, M);
        return;
    }
    M.count = 0;
    if (H.si == nullptr || H.sf == nullptr || H.comp_sid == nullptr || H.comp_xf == nullptr) return;
    if (!isfinite(TA.p.x) || !isfinite(TA.p.y) || !isfinite(TA.p.z) ||
        !isfinite(TB.p.x) || !isfinite(TB.p.y) || !isfinite(TB.p.z)) return;
    const int is_ca = (A.type == SH_COMPOUND) ? 1 : 0;
    const int is_cb = (B.type == SH_COMPOUND) ? 1 : 0;
    const int na = is_ca ? A.aux : 1;
    const int nb = is_cb ? B.aux : 1;
    V3 alo0, ahi0, blo0, bhi0;
    if (!is_ca) shape_world_aabb(A, H, TA, margin, alo0, ahi0);
    if (!is_cb) shape_world_aabb(B, H, TB, margin, blo0, bhi0);
    CandBuf C;
    C.cnt = 0;
    for (int ia = 0; ia < na; ++ia) {
        Shape SAc = A;
        Pose TAc = TA;
        V3 alo = alo0, ahi = ahi0;
        if (is_ca) {
            const int ca = A.hull + ia;
            SAc = load_shape(H.si, H.sf, H.comp_sid[ca]);
            TAc = comp_child_pose(TA, H, ca);
            comp_child_aabb(TAc, H, ca, margin, alo, ahi);
        }
        for (int ib = 0; ib < nb; ++ib) {
            Shape SBc = B;
            Pose TBc = TB;
            V3 blo = blo0, bhi = bhi0;
            if (is_cb) {
                const int cb = B.hull + ib;
                SBc = load_shape(H.si, H.sf, H.comp_sid[cb]);
                TBc = comp_child_pose(TB, H, cb);
                comp_child_aabb(TBc, H, cb, 0.0f, blo, bhi);
            }
            if (alo.x > bhi.x || ahi.x < blo.x ||
                alo.y > bhi.y || ahi.y < blo.y ||
                alo.z > bhi.z || ahi.z < blo.z) continue;
            Manifold Ms;
            collide_convex(SAc, TAc, SBc, TBc, H, margin, force_gjk, Ms);
            for (int k = 0; k < Ms.count; ++k) cand_push_compound(C, Ms.p[k], Ms.n[k], Ms.pen[k]);
        }
    }
    cand_finalize_compound(C, M);
}

__device__ __noinline__ int shape_distance(const Shape& A, const Pose& TA, const Shape& B, const Pose& TB,
                                           const HullTabs& H, float& dist, V3& n, V3& pa, V3& pb) {
    if (A.type != SH_COMPOUND && B.type != SH_COMPOUND) {
        return convex_distance(A, TA, B, TB, H, dist, n, pa, pb);
    }
    dist = FG_BIG; n = mk3(0.0f, 0.0f, 1.0f); pa = TA.p; pb = TB.p;
    int best_st = 2;
    if (H.si == nullptr || H.sf == nullptr || H.comp_sid == nullptr || H.comp_xf == nullptr) return 2;
    const int is_ca = (A.type == SH_COMPOUND) ? 1 : 0;
    const int is_cb = (B.type == SH_COMPOUND) ? 1 : 0;
    const int na = is_ca ? A.aux : 1;
    const int nb = is_cb ? B.aux : 1;
    for (int ia = 0; ia < na; ++ia) {
        Shape SAc = A; Pose TAc = TA;
        if (is_ca) {
            const int ca = A.hull + ia;
            SAc = load_shape(H.si, H.sf, H.comp_sid[ca]);
            TAc = comp_child_pose(TA, H, ca);
        }
        for (int ib = 0; ib < nb; ++ib) {
            Shape SBc = B; Pose TBc = TB;
            if (is_cb) {
                const int cb = B.hull + ib;
                SBc = load_shape(H.si, H.sf, H.comp_sid[cb]);
                TBc = comp_child_pose(TB, H, cb);
            }
            float dc; V3 nc, pac, pbc;
            const int stc = convex_distance(SAc, TAc, SBc, TBc, H, dc, nc, pac, pbc);
            if (dc < dist) { dist = dc; n = nc; pa = pac; pb = pbc; best_st = stc; }
        }
    }
    return best_st;
}

__device__ __noinline__ void mesh_collide_shape(const Shape& S, const HullTabs& H, const Pose& T,
                                                const int4* __restrict__ nodes, const int4* __restrict__ tris,
                                                float margin, Manifold& M) {
    if (S.type != SH_COMPOUND) {
        mesh_collide(S, H, T, nodes, tris, margin, M);
        return;
    }
    M.count = 0;
    if (nodes == nullptr || tris == nullptr ||
        H.si == nullptr || H.sf == nullptr || H.comp_sid == nullptr || H.comp_xf == nullptr) return;
    CandBuf C;
    C.cnt = 0;
    for (int ic = 0; ic < S.aux; ++ic) {
        const int cid = S.hull + ic;
        const Shape Sc = load_shape(H.si, H.sf, H.comp_sid[cid]);
        const Pose Tc = comp_child_pose(T, H, cid);
        Manifold Ms;
        mesh_collide(Sc, H, Tc, nodes, tris, margin, Ms);
        for (int k = 0; k < Ms.count; ++k) cand_push_compound(C, Ms.p[k], Ms.n[k], Ms.pen[k]);
    }
    cand_finalize_compound(C, M);
}

__device__ __noinline__ void ground_collide_shape(const Shape& S, const HullTabs& H, const Pose& T,
                                                  float gz, float margin, Manifold& M) {
    if (S.type != SH_COMPOUND) {
        ground_collide(S, H, T, gz, margin, M);
        return;
    }
    M.count = 0;
    if (H.si == nullptr || H.sf == nullptr || H.comp_sid == nullptr || H.comp_xf == nullptr) return;
    CandBuf C;
    C.cnt = 0;
    for (int ic = 0; ic < S.aux; ++ic) {
        const int cid = S.hull + ic;
        const Pose Tc = comp_child_pose(T, H, cid);
        const float brad_c = H.comp_xf[cid * 16 + 3];
        if (Tc.p.z - brad_c > gz + margin) continue;
        const Shape Sc = load_shape(H.si, H.sf, H.comp_sid[cid]);
        Manifold Ms;
        ground_collide(Sc, H, Tc, gz, margin, Ms);
        for (int k = 0; k < Ms.count; ++k) cand_push_compound(C, Ms.p[k], Ms.n[k], Ms.pen[k]);
    }
    cand_finalize_compound(C, M);
}

__device__ __forceinline__ void write_manifold(const Manifold& M, int i, float* op, float* on, float* opn, int* oc) {
    oc[i] = M.count;
    for (int k = 0; k < MAN_MAX; ++k) {
        if (k < M.count) {
            st3(op + (i * 4 + k) * 3, M.p[k]); st3(on + (i * 4 + k) * 3, M.n[k]); opn[i * 4 + k] = M.pen[k];
        } else {
            st3(op + (i * 4 + k) * 3, zero3()); st3(on + (i * 4 + k) * 3, zero3()); opn[i * 4 + k] = 0.0f;
        }
    }
}

#endif  // FG_COLLISION_DEVICE_CUH
"""


_ENGINE_KERNELS = r"""
extern "C" __global__ void np_pair_kernel(
    int P, int force_gjk, float margin,
    const int* __restrict__ ia, const float* __restrict__ pa, const float* __restrict__ qa,
    const int* __restrict__ ib, const float* __restrict__ pb, const float* __restrict__ qb,
    const int* __restrict__ si, const float* __restrict__ sf,
    const int* __restrict__ hm, const float* __restrict__ hv, const float* __restrict__ hp,
    const int* __restrict__ hf, const int* __restrict__ hfi,
    const int* __restrict__ csid, const float* __restrict__ cxf,
    float* __restrict__ out_p, float* __restrict__ out_n, float* __restrict__ out_pen, int* __restrict__ out_cnt)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P) return;
    const HullTabs H = make_hull_tabs(hm, hv, hp, hf, hfi, si, sf, csid, cxf);
    const Shape A = load_shape(si, sf, ia[i]);
    const Shape B = load_shape(si, sf, ib[i]);
    const Pose TA = make_pose(pa + 3 * i, qa + 4 * i);
    const Pose TB = make_pose(pb + 3 * i, qb + 4 * i);
    Manifold M;
    collide_shape(A, TA, B, TB, H, margin, force_gjk, M);
    write_manifold(M, i, out_p, out_n, out_pen, out_cnt);
}

extern "C" __global__ void np_distance_kernel(
    int P,
    const int* __restrict__ ia, const float* __restrict__ pa, const float* __restrict__ qa,
    const int* __restrict__ ib, const float* __restrict__ pb, const float* __restrict__ qb,
    const int* __restrict__ si, const float* __restrict__ sf,
    const int* __restrict__ hm, const float* __restrict__ hv, const float* __restrict__ hp,
    const int* __restrict__ hf, const int* __restrict__ hfi,
    const int* __restrict__ csid, const float* __restrict__ cxf,
    float* __restrict__ out_d, float* __restrict__ out_n, float* __restrict__ out_pa, float* __restrict__ out_pb,
    int* __restrict__ out_status)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P) return;
    const HullTabs H = make_hull_tabs(hm, hv, hp, hf, hfi, si, sf, csid, cxf);
    const Shape A = load_shape(si, sf, ia[i]);
    const Shape B = load_shape(si, sf, ib[i]);
    const Pose TA = make_pose(pa + 3 * i, qa + 4 * i);
    const Pose TB = make_pose(pb + 3 * i, qb + 4 * i);
    float d; V3 n, wa, wb;
    const int st = shape_distance(A, TA, B, TB, H, d, n, wa, wb);
    out_d[i] = d;
    st3(out_n + 3 * i, n); st3(out_pa + 3 * i, wa); st3(out_pb + 3 * i, wb);
    out_status[i] = st;
}

extern "C" __global__ void np_mesh_kernel(
    int P, float margin,
    const int* __restrict__ ia, const float* __restrict__ pa, const float* __restrict__ qa,
    const int* __restrict__ mesh_id, const long long* __restrict__ mesh_nodes, const long long* __restrict__ mesh_tris,
    const int* __restrict__ si, const float* __restrict__ sf,
    const int* __restrict__ hm, const float* __restrict__ hv, const float* __restrict__ hp,
    const int* __restrict__ hf, const int* __restrict__ hfi,
    const int* __restrict__ csid, const float* __restrict__ cxf,
    float* __restrict__ out_p, float* __restrict__ out_n, float* __restrict__ out_pen, int* __restrict__ out_cnt)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P) return;
    const HullTabs H = make_hull_tabs(hm, hv, hp, hf, hfi, si, sf, csid, cxf);
    const Shape A = load_shape(si, sf, ia[i]);
    const Pose TA = make_pose(pa + 3 * i, qa + 4 * i);
    const int m = mesh_id[i];
    Manifold M;
    mesh_collide_shape(A, H, TA, (const int4*)mesh_nodes[m], (const int4*)mesh_tris[m], margin, M);
    write_manifold(M, i, out_p, out_n, out_pen, out_cnt);
}
"""


_SOLVER_KERNELS = r"""
#ifndef RS_NB
#define RS_NB 1
#endif
#define RS_F 26
#define CSI(c, f) ((((c) * RS_F) + (f)) * B + b)

// slot_info[s*4] = {kind (0 pair, 1 ground, 2 mesh, 3 sdf), ia (-1 = environment), ib, aux (mesh id)}
extern "C" __global__ void rs_narrowphase_kernel(
    int B, int S, float margin, float ground_z, float match_tol,
    const float* __restrict__ pos, const float* __restrict__ quat,
    const int* __restrict__ si, const float* __restrict__ sf,
    const int* __restrict__ hm, const float* __restrict__ hv, const float* __restrict__ hp,
    const int* __restrict__ hf, const int* __restrict__ hfi,
    const int* __restrict__ csid, const float* __restrict__ cxf,
    const float* __restrict__ body_rad, const int* __restrict__ slot_info,
    const long long* __restrict__ mesh_nodes, const long long* __restrict__ mesh_tris, const float* __restrict__ mesh_aabb,
    int KS, const float* __restrict__ samp_local, const float* __restrict__ sdf_buf,
    int* __restrict__ m_cnt, float* __restrict__ m_p, float* __restrict__ m_n, float* __restrict__ m_pen,
    float* __restrict__ m_lam, float* __restrict__ m_anchor)
{
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= B * S) return;
    const int b = gid / S;
    const int s = gid - b * S;
    const int kind = slot_info[s * 4 + 0];
    const int ia = slot_info[s * 4 + 1];
    const int ib = slot_info[s * 4 + 2];
    const int aux = slot_info[s * 4 + 3];
    const HullTabs H = make_hull_tabs(hm, hv, hp, hf, hfi, si, sf, csid, cxf);
    const int ob = b * RS_NB + ib;
    const Pose TB = make_pose(pos + 3 * ob, quat + 4 * ob);
    const Shape SB = load_shape(si, sf, ib);
    const float rb = body_rad[ib];
    Manifold M;
    M.count = 0;
    if (kind == 0) {
        const int oa = b * RS_NB + ia;
        const Pose TA = make_pose(pos + 3 * oa, quat + 4 * oa);
        if (len3(sub3(TB.p, TA.p)) <= body_rad[ia] + rb + margin) {
            const Shape SA = load_shape(si, sf, ia);
            collide_shape(SA, TA, SB, TB, H, margin, 0, M);
        }
    } else if (kind == 1) {
        if (TB.p.z - rb <= ground_z + margin) ground_collide_shape(SB, H, TB, ground_z, margin, M);
    } else if (kind == 2) {
        const float* bb = mesh_aabb + aux * 6;
        const float pad = rb + margin;
        if (TB.p.x + pad >= bb[0] && TB.p.x - pad <= bb[3] && TB.p.y + pad >= bb[1] && TB.p.y - pad <= bb[4] &&
            TB.p.z + pad >= bb[2] && TB.p.z - pad <= bb[5]) {
            mesh_collide_shape(SB, H, TB, (const int4*)mesh_nodes[aux], (const int4*)mesh_tris[aux], margin, M);
        }
    } else {
        CandBuf C;
        C.cnt = 0;
        for (int k = 0; k < KS; ++k) {
            const float* sl = samp_local + (ib * KS + k) * 4;
            const float rs = sl[3];
            if (rs < 0.0f) continue;
            const V3 x = xf_pt(TB, mk3(sl[0], sl[1], sl[2]));
            const float* q = sdf_buf + ((b * RS_NB + ib) * KS + k) * 4;
            const float pen = rs - q[0];
            if (!(pen >= -margin)) continue;
            const V3 n = nrm3(mk3(q[1], q[2], q[3]), mk3(0.0f, 0.0f, 1.0f));
            cand_push(C, mad3(x, n, -(rs - 0.5f * pen)), n, pen, 1);
        }
        cand_finalize(C, M);
    }
    // Persistent warm-start matching in body-B local frame
    const int oc = m_cnt[gid];
    V3 oan[MAN_MAX];
    float olam[MAN_MAX * 3];
    int used[MAN_MAX];
    for (int j = 0; j < MAN_MAX; ++j) {
        used[j] = 0;
        oan[j] = ld3(m_anchor + (gid * 4 + j) * 3);
        olam[j * 3 + 0] = m_lam[(gid * 4 + j) * 3 + 0];
        olam[j * 3 + 1] = m_lam[(gid * 4 + j) * 3 + 1];
        olam[j * 3 + 2] = m_lam[(gid * 4 + j) * 3 + 2];
    }
    const float tol2 = match_tol * match_tol;
    for (int k = 0; k < MAN_MAX; ++k) {
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f;
        V3 an = zero3();
        if (k < M.count) {
            an = ixf_pt(TB, M.p[k]);
            int bj = -1;
            float bd = tol2;
            for (int j = 0; j < oc; ++j) {
                if (used[j]) continue;
                const float d2 = len2_3(sub3(an, oan[j]));
                if (d2 < bd) { bd = d2; bj = j; }
            }
            if (bj >= 0) { used[bj] = 1; l0 = olam[bj * 3 + 0]; l1 = olam[bj * 3 + 1]; l2 = olam[bj * 3 + 2]; }
            st3(m_p + (gid * 4 + k) * 3, M.p[k]);
            st3(m_n + (gid * 4 + k) * 3, M.n[k]);
            m_pen[gid * 4 + k] = M.pen[k];
        } else {
            st3(m_p + (gid * 4 + k) * 3, zero3());
            st3(m_n + (gid * 4 + k) * 3, zero3());
            m_pen[gid * 4 + k] = 0.0f;
        }
        st3(m_anchor + (gid * 4 + k) * 3, an);
        m_lam[(gid * 4 + k) * 3 + 0] = l0;
        m_lam[(gid * 4 + k) * 3 + 1] = l1;
        m_lam[(gid * 4 + k) * 3 + 2] = l2;
    }
    m_cnt[gid] = M.count;
}

__device__ __forceinline__ void rs_tangents(V3 n, V3& t1, V3& t2) {
    if (fabsf(n.z) < 0.9f) t1 = nrm3(crs3(n, mk3(0.0f, 0.0f, 1.0f)), mk3(1.0f, 0.0f, 0.0f));
    else t1 = nrm3(crs3(n, mk3(1.0f, 0.0f, 0.0f)), mk3(0.0f, 1.0f, 0.0f));
    t2 = crs3(n, t1);
}
__device__ __forceinline__ float rs_kdir(int ia, int ib, V3 rA, V3 rB, V3 d, const float* im, const M3* Iw) {
    float k = 0.0f;
    if (ib >= 0) { const V3 c = crs3(rB, d); k += im[ib] + dot3(c, mul_m3(Iw[ib], c)); }
    if (ia >= 0) { const V3 c = crs3(rA, d); k += im[ia] + dot3(c, mul_m3(Iw[ia], c)); }
    return (k > 1e-12f) ? 1.0f / k : 0.0f;
}

extern "C" __global__ void rs_solve_kernel(
    int B, int S, float dt, float gx, float gy, float gz,
    int iters, int relax_iters, float beta, float slop, float max_corr, float rest_thresh,
    float lin_damp, float ang_damp, float env_mu, float env_rest, float max_lin, float max_ang,
    float* __restrict__ pos, float* __restrict__ quat, float* __restrict__ vel, float* __restrict__ omg,
    const float* __restrict__ inv_mass, const float* __restrict__ inv_inertia,
    const float* __restrict__ mu_b, const float* __restrict__ rest_b,
    const int* __restrict__ slot_info, const int* __restrict__ m_cnt, const float* __restrict__ m_p,
    const float* __restrict__ m_n, const float* __restrict__ m_pen, float* __restrict__ m_lam,
    float* __restrict__ cs)
{
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    V3 lv[RS_NB]; V3 av[RS_NB]; V3 xp[RS_NB]; M3 Iw[RS_NB]; float im[RS_NB];
    for (int i = 0; i < RS_NB; ++i) {
        const int o = b * RS_NB + i;
        xp[i] = ld3(pos + 3 * o);
        lv[i] = ld3(vel + 3 * o);
        av[i] = ld3(omg + 3 * o);
        im[i] = inv_mass[i];
        const M3 R = quat_to_m3(quat[4 * o + 0], quat[4 * o + 1], quat[4 * o + 2], quat[4 * o + 3]);
        const float* Il = inv_inertia + 9 * i;
        M3 RI;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                RI.m[r * 3 + c] = R.m[r * 3 + 0] * Il[0 * 3 + c] + R.m[r * 3 + 1] * Il[1 * 3 + c] + R.m[r * 3 + 2] * Il[2 * 3 + c];
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                Iw[i].m[r * 3 + c] = RI.m[r * 3 + 0] * R.m[c * 3 + 0] + RI.m[r * 3 + 1] * R.m[c * 3 + 1] + RI.m[r * 3 + 2] * R.m[c * 3 + 2];
        if (im[i] > 0.0f) lv[i] = add3(lv[i], mk3(gx * dt, gy * dt, gz * dt));
    }
    // ---------------- constraint setup
    int C = 0;
    for (int s = 0; s < S; ++s) {
        const int cnt = m_cnt[b * S + s];
        if (cnt <= 0) continue;
        const int ia = slot_info[s * 4 + 1];
        const int ib = slot_info[s * 4 + 2];
        const float mu = (ia >= 0) ? sqrtf(mu_b[ia] * mu_b[ib]) : sqrtf(env_mu * mu_b[ib]);
        const float e = (ia >= 0) ? fmaxf(rest_b[ia], rest_b[ib]) : fmaxf(env_rest, rest_b[ib]);
        for (int k = 0; k < cnt; ++k) {
            const int mi = (b * S + s) * 4 + k;
            const V3 p = ld3(m_p + 3 * mi);
            const V3 n = ld3(m_n + 3 * mi);
            const float pen = m_pen[mi];
            const V3 rA = (ia >= 0) ? sub3(p, xp[ia]) : zero3();
            const V3 rB = sub3(p, xp[ib]);
            V3 t1, t2;
            rs_tangents(n, t1, t2);
            V3 vrel = add3(lv[ib], crs3(av[ib], rB));
            if (ia >= 0) vrel = sub3(vrel, add3(lv[ia], crs3(av[ia], rA)));
            const float vn0 = dot3(vrel, n);
            float bias = 0.0f;
            if (pen > slop) bias = fminf(beta * (pen - slop) / dt, max_corr);
            else if (pen < 0.0f) bias = pen / dt;
            float rbias = -FG_BIG;
            if (e > 0.0f && vn0 < -rest_thresh && pen > vn0 * dt) rbias = -e * vn0;
            cs[CSI(C, 0)] = rA.x; cs[CSI(C, 1)] = rA.y; cs[CSI(C, 2)] = rA.z;
            cs[CSI(C, 3)] = rB.x; cs[CSI(C, 4)] = rB.y; cs[CSI(C, 5)] = rB.z;
            cs[CSI(C, 6)] = n.x; cs[CSI(C, 7)] = n.y; cs[CSI(C, 8)] = n.z;
            cs[CSI(C, 9)] = t1.x; cs[CSI(C, 10)] = t1.y; cs[CSI(C, 11)] = t1.z;
            cs[CSI(C, 12)] = t2.x; cs[CSI(C, 13)] = t2.y; cs[CSI(C, 14)] = t2.z;
            cs[CSI(C, 15)] = rs_kdir(ia, ib, rA, rB, n, im, Iw);
            cs[CSI(C, 16)] = rs_kdir(ia, ib, rA, rB, t1, im, Iw);
            cs[CSI(C, 17)] = rs_kdir(ia, ib, rA, rB, t2, im, Iw);
            cs[CSI(C, 18)] = bias;
            cs[CSI(C, 19)] = rbias;
            cs[CSI(C, 20)] = mu;
            cs[CSI(C, 21)] = m_lam[mi * 3 + 0];
            cs[CSI(C, 22)] = m_lam[mi * 3 + 1];
            cs[CSI(C, 23)] = m_lam[mi * 3 + 2];
            cs[CSI(C, 24)] = __int_as_float(ia);
            cs[CSI(C, 25)] = __int_as_float(ib);
            ++C;
        }
    }
    // ---------------- warm start
    for (int c = 0; c < C; ++c) {
        const int ia = __float_as_int(cs[CSI(c, 24)]);
        const int ib = __float_as_int(cs[CSI(c, 25)]);
        const V3 rA = mk3(cs[CSI(c, 0)], cs[CSI(c, 1)], cs[CSI(c, 2)]);
        const V3 rB = mk3(cs[CSI(c, 3)], cs[CSI(c, 4)], cs[CSI(c, 5)]);
        const V3 n = mk3(cs[CSI(c, 6)], cs[CSI(c, 7)], cs[CSI(c, 8)]);
        const V3 t1 = mk3(cs[CSI(c, 9)], cs[CSI(c, 10)], cs[CSI(c, 11)]);
        const V3 t2 = mk3(cs[CSI(c, 12)], cs[CSI(c, 13)], cs[CSI(c, 14)]);
        const V3 P = add3(add3(scl3(n, cs[CSI(c, 21)]), scl3(t1, cs[CSI(c, 22)])), scl3(t2, cs[CSI(c, 23)]));
        if (im[ib] > 0.0f) { lv[ib] = mad3(lv[ib], P, im[ib]); av[ib] = add3(av[ib], mul_m3(Iw[ib], crs3(rB, P))); }
        if (ia >= 0 && im[ia] > 0.0f) { lv[ia] = mad3(lv[ia], P, -im[ia]); av[ia] = sub3(av[ia], mul_m3(Iw[ia], crs3(rA, P))); }
    }
    // ---------------- projected Gauss-Seidel (biased solve, then position integration, then relax)
    const int total = iters + relax_iters;
    for (int it = 0; it < total; ++it) {
        const int use_bias = (it < iters) ? 1 : 0;
        if (it == iters) {
            for (int i = 0; i < RS_NB; ++i) {
                if (im[i] <= 0.0f) continue;
                const float ll = len3(lv[i]);
                if (ll > max_lin) lv[i] = scl3(lv[i], max_lin / ll);
                const float aa = len3(av[i]);
                if (aa > max_ang) av[i] = scl3(av[i], max_ang / aa);
                xp[i] = mad3(xp[i], lv[i], dt);
                const int o = b * RS_NB + i;
                float qw = quat[4 * o + 0], qx = quat[4 * o + 1], qy = quat[4 * o + 2], qz = quat[4 * o + 3];
                const V3 w = av[i];
                const float hw = 0.5f * dt;
                const float dw = -(w.x * qx + w.y * qy + w.z * qz);
                const float dx = qw * w.x + (w.y * qz - w.z * qy);
                const float dy = qw * w.y + (w.z * qx - w.x * qz);
                const float dz = qw * w.z + (w.x * qy - w.y * qx);
                qw += hw * dw; qx += hw * dx; qy += hw * dy; qz += hw * dz;
                const float qn2 = qw * qw + qx * qx + qy * qy + qz * qz;
                if (qn2 > 1e-24f) {
                    const float qn = rsqrtf(qn2);
                    quat[4 * o + 0] = qw * qn; quat[4 * o + 1] = qx * qn; quat[4 * o + 2] = qy * qn; quat[4 * o + 3] = qz * qn;
                } else {
                    quat[4 * o + 0] = 1.0f; quat[4 * o + 1] = 0.0f; quat[4 * o + 2] = 0.0f; quat[4 * o + 3] = 0.0f;
                }
            }
        }
        for (int c = 0; c < C; ++c) {
            const int ia = __float_as_int(cs[CSI(c, 24)]);
            const int ib = __float_as_int(cs[CSI(c, 25)]);
            const V3 rA = mk3(cs[CSI(c, 0)], cs[CSI(c, 1)], cs[CSI(c, 2)]);
            const V3 rB = mk3(cs[CSI(c, 3)], cs[CSI(c, 4)], cs[CSI(c, 5)]);
            const V3 n = mk3(cs[CSI(c, 6)], cs[CSI(c, 7)], cs[CSI(c, 8)]);
            const float bias = cs[CSI(c, 18)];
            const float rbias = cs[CSI(c, 19)];
            float ln = cs[CSI(c, 21)];
            V3 vrel = add3(lv[ib], crs3(av[ib], rB));
            if (ia >= 0) vrel = sub3(vrel, add3(lv[ia], crs3(av[ia], rA)));
            const float target = use_bias ? fmaxf(bias, rbias) : fmaxf(fminf(bias, 0.0f), rbias);
            const float vn = dot3(vrel, n);
            const float nl = fmaxf(ln + cs[CSI(c, 15)] * (target - vn), 0.0f);
            const float dl = nl - ln;
            ln = nl;
            cs[CSI(c, 21)] = ln;
            if (dl != 0.0f) {
                const V3 P = scl3(n, dl);
                if (im[ib] > 0.0f) { lv[ib] = mad3(lv[ib], P, im[ib]); av[ib] = add3(av[ib], mul_m3(Iw[ib], crs3(rB, P))); }
                if (ia >= 0 && im[ia] > 0.0f) { lv[ia] = mad3(lv[ia], P, -im[ia]); av[ia] = sub3(av[ia], mul_m3(Iw[ia], crs3(rA, P))); }
            }
            // Coulomb friction disc |lambda_t| <= mu * lambda_n
            const V3 t1 = mk3(cs[CSI(c, 9)], cs[CSI(c, 10)], cs[CSI(c, 11)]);
            const V3 t2 = mk3(cs[CSI(c, 12)], cs[CSI(c, 13)], cs[CSI(c, 14)]);
            vrel = add3(lv[ib], crs3(av[ib], rB));
            if (ia >= 0) vrel = sub3(vrel, add3(lv[ia], crs3(av[ia], rA)));
            const float l1 = cs[CSI(c, 22)], l2 = cs[CSI(c, 23)];
            float n1 = l1 - cs[CSI(c, 16)] * dot3(vrel, t1);
            float n2 = l2 - cs[CSI(c, 17)] * dot3(vrel, t2);
            const float maxf = cs[CSI(c, 20)] * ln;
            const float mag = sqrtf(n1 * n1 + n2 * n2);
            if (mag > maxf) { const float sc = (mag > 1e-20f) ? maxf / mag : 0.0f; n1 *= sc; n2 *= sc; }
            cs[CSI(c, 22)] = n1; cs[CSI(c, 23)] = n2;
            const V3 P = add3(scl3(t1, n1 - l1), scl3(t2, n2 - l2));
            if (im[ib] > 0.0f) { lv[ib] = mad3(lv[ib], P, im[ib]); av[ib] = add3(av[ib], mul_m3(Iw[ib], crs3(rB, P))); }
            if (ia >= 0 && im[ia] > 0.0f) { lv[ia] = mad3(lv[ia], P, -im[ia]); av[ia] = sub3(av[ia], mul_m3(Iw[ia], crs3(rA, P))); }
        }
    }
    if (total == iters) {
        // no relax pass requested: integrate positions with final velocities
        for (int i = 0; i < RS_NB; ++i) {
            if (im[i] <= 0.0f) continue;
            xp[i] = mad3(xp[i], lv[i], dt);
            const int o = b * RS_NB + i;
            float qw = quat[4 * o + 0], qx = quat[4 * o + 1], qy = quat[4 * o + 2], qz = quat[4 * o + 3];
            const V3 w = av[i];
            const float hw = 0.5f * dt;
            const float dw = -(w.x * qx + w.y * qy + w.z * qz);
            const float dx = qw * w.x + (w.y * qz - w.z * qy);
            const float dy = qw * w.y + (w.z * qx - w.x * qz);
            const float dz = qw * w.z + (w.x * qy - w.y * qx);
            qw += hw * dw; qx += hw * dx; qy += hw * dy; qz += hw * dz;
            const float qn = rsqrtf(qw * qw + qx * qx + qy * qy + qz * qz);
            quat[4 * o + 0] = qw * qn; quat[4 * o + 1] = qx * qn; quat[4 * o + 2] = qy * qn; quat[4 * o + 3] = qz * qn;
        }
    }
    // ---------------- store impulses for warm starting
    int c = 0;
    for (int s = 0; s < S; ++s) {
        const int cnt = m_cnt[b * S + s];
        for (int k = 0; k < cnt; ++k) {
            const int mi = (b * S + s) * 4 + k;
            m_lam[mi * 3 + 0] = cs[CSI(c, 21)];
            m_lam[mi * 3 + 1] = cs[CSI(c, 22)];
            m_lam[mi * 3 + 2] = cs[CSI(c, 23)];
            ++c;
        }
    }
    const float ld = 1.0f / (1.0f + dt * lin_damp);
    const float ad = 1.0f / (1.0f + dt * ang_damp);
    for (int i = 0; i < RS_NB; ++i) {
        const int o = b * RS_NB + i;
        if (im[i] > 0.0f) {
            st3(pos + 3 * o, xp[i]);
            st3(vel + 3 * o, scl3(lv[i], ld));
            st3(omg + 3 * o, scl3(av[i], ad));
        }
    }
}
"""

_NVRTC_HEADER = r"""
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
"""

_NVRTC_OPTS = ('--std=c++17',)


def is_gpu_collision_available() -> bool:
    """True if a CUDA GPU and the bundled NVRTC runtime are usable."""
    try:
        from serpworm.physics.rom_nvrtc import is_nvrtc_available

        return bool(is_nvrtc_available())
    except Exception:
        return False


def _get_module(source: str, name: str) -> Any:
    from serpworm.physics.rom_nvrtc import NvrtcModule

    # NvrtcModule.get_cached keys on a SHA-256 of the source + arch + options (content hash, never data_ptr)
    return NvrtcModule.get_cached(source, name, extra_opts=_NVRTC_OPTS)


def _engine_module() -> Any:
    return _get_module(_NVRTC_HEADER + COLLISION_DEVICE_CUH + _ENGINE_KERNELS, 'fg_collision_engine_v2')


def _solver_module(n_bodies: int) -> Any:
    src = _NVRTC_HEADER + f'#define RS_NB {int(n_bodies)}\n' + COLLISION_DEVICE_CUH + _SOLVER_KERNELS
    return _get_module(src, f'fg_collision_solver_v2_nb{int(n_bodies)}')


def _p(t: torch.Tensor | None) -> ctypes.c_void_p:
    return ctypes.c_void_p(0 if t is None else int(t.data_ptr()))


# ---------------------------------------------------------------------------
# Shape table packing
# ---------------------------------------------------------------------------
class _ShapeTables:
    """Packs convex & compound shapes into flat GPU tables (``si, sf`` + hull & compound child tables)."""

    def __init__(self, shapes: Sequence[CollisionShape], device: torch.device) -> None:
        n_top = len(shapes)
        n_extra = sum(sh.num_children for sh in shapes if isinstance(sh, CompoundShape))
        n_tot = max(n_top + n_extra, 1)
        si = np.zeros((n_tot, 4), dtype=np.int32)
        sf = np.zeros((n_tot, 4), dtype=np.float32)
        hulls: list[ConvexHullShape] = []
        hull_ids: dict[int, int] = {}
        comp_sid: list[int] = []
        comp_xf: list[list[float]] = []

        def _pack_convex(sh: CollisionShape, slot: int) -> None:
            if isinstance(sh, SphereShape):
                si[slot] = (SHAPE_SPHERE, -1, 0, 0)
                sf[slot] = (sh.radius, 0.0, 0.0, 0.0)
            elif isinstance(sh, CapsuleShape):
                si[slot] = (SHAPE_CAPSULE, -1, 0, 0)
                sf[slot] = (sh.radius, 0.0, 0.0, sh.half_height)
            elif isinstance(sh, BoxShape):
                si[slot] = (SHAPE_BOX, -1, 0, 0)
                sf[slot] = (0.0, *sh.half_extents)
            elif isinstance(sh, CylinderShape):
                si[slot] = (SHAPE_CYLINDER, -1, 0, 0)
                sf[slot] = (sh.radius, 0.0, 0.0, sh.half_height)
            elif isinstance(sh, ConvexHullShape):
                hid = hull_ids.get(id(sh))
                if hid is None:
                    hid = len(hulls)
                    hull_ids[id(sh)] = hid
                    hulls.append(sh)
                si[slot] = (SHAPE_HULL, hid, 0, 0)
                sf[slot] = (0.0, 0.0, 0.0, 0.0)
            else:
                raise TypeError(f'unsupported shape {type(sh).__name__}')

        child_slot = n_top
        for k, sh in enumerate(shapes):
            if isinstance(sh, CompoundShape):
                c_off = len(comp_sid)
                c_rots = sh.child_rotations()
                for (c_sh, c_pos, _), R_c in zip(sh.children, c_rots):
                    cid = child_slot
                    child_slot += 1
                    _pack_convex(c_sh, cid)
                    comp_sid.append(cid)
                    lo_c, hi_c = c_sh.local_aabb()
                    hx = max(abs(float(lo_c[0])), abs(float(hi_c[0])), 1e-4)
                    hy = max(abs(float(lo_c[1])), abs(float(hi_c[1])), 1e-4)
                    hz = max(abs(float(lo_c[2])), abs(float(hi_c[2])), 1e-4)
                    comp_xf.append(
                        [
                            float(c_pos[0]), float(c_pos[1]), float(c_pos[2]), float(c_sh.bounding_radius),
                            *[float(v) for v in R_c.reshape(9)],
                            hx, hy, hz,
                        ]
                    )
                si[k] = (SHAPE_COMPOUND, c_off, sh.num_children, 0)
                sf[k] = (float(sh.bounding_radius), 0.0, 0.0, 0.0)
            else:
                _pack_convex(sh, k)

        meta = np.zeros((max(len(hulls), 1), 8), dtype=np.int32)
        verts: list[np.ndarray] = []
        planes: list[np.ndarray] = []
        faces: list[tuple[int, int]] = []
        fidx: list[int] = []
        v_off = f_off = fi_off = 0
        for h_i, h in enumerate(hulls):
            nv, nf = h.num_vertices, h.num_faces
            v4 = np.zeros((nv, 4), dtype=np.float32)
            v4[:, :3] = h.vertices
            verts.append(v4)
            planes.append(h.planes.astype(np.float32))
            local_fi = 0
            for f in h.faces:
                faces.append((local_fi, int(f.size)))
                fidx.extend(int(x) for x in f)
                local_fi += int(f.size)
            meta[h_i] = (v_off, nv, f_off, nf, fi_off, 0, 0, 0)
            v_off += nv
            f_off += nf
            fi_off += local_fi
        verts_np = np.concatenate(verts, axis=0) if verts else np.zeros((1, 4), dtype=np.float32)
        planes_np = np.concatenate(planes, axis=0) if planes else np.zeros((1, 4), dtype=np.float32)
        faces_np = np.asarray(faces, dtype=np.int32).reshape(-1, 2) if faces else np.zeros((1, 2), dtype=np.int32)
        fidx_np = np.asarray(fidx, dtype=np.int32) if fidx else np.zeros((1,), dtype=np.int32)
        csid_np = np.asarray(comp_sid, dtype=np.int32) if comp_sid else np.zeros((1,), dtype=np.int32)
        cxf_np = np.asarray(comp_xf, dtype=np.float32).reshape(-1, 16) if comp_xf else np.zeros((1, 16), dtype=np.float32)
        self.num_shapes = n_top
        self.si = torch.from_numpy(si).to(device).contiguous()
        self.sf = torch.from_numpy(sf).to(device).contiguous()
        self.hmeta = torch.from_numpy(meta).to(device).contiguous()
        self.hverts = torch.from_numpy(verts_np).to(device).contiguous()
        self.hplanes = torch.from_numpy(planes_np).to(device).contiguous()
        self.hfaces = torch.from_numpy(faces_np).to(device).contiguous()
        self.hfidx = torch.from_numpy(fidx_np).to(device).contiguous()
        self.csid = torch.from_numpy(csid_np).to(device).contiguous()
        self.cxf = torch.from_numpy(cxf_np).to(device).contiguous()

    def args(self) -> list[ctypes.c_void_p]:
        return [
            _p(self.si), _p(self.sf), _p(self.hmeta), _p(self.hverts), _p(self.hplanes),
            _p(self.hfaces), _p(self.hfidx), _p(self.csid), _p(self.cxf),
        ]


class _MeshTables:
    """Device pointer table over ``GpuTriangleBVH`` packed buffers (references held to keep memory alive)."""

    def __init__(self, meshes: Sequence[Any], device: torch.device) -> None:
        self.bvhs = []
        for m in meshes:
            bvh = m.bvh if isinstance(m, TriangleMeshShape) else m
            if not hasattr(bvh, 'nodes_gpu') or not hasattr(bvh, 'tris_gpu'):
                raise TypeError('meshes must be TriangleMeshShape or GpuTriangleBVH')
            self.bvhs.append(bvh)
        self._keep = [(b.nodes_gpu.to(device).contiguous(), b.tris_gpu.to(device).contiguous()) for b in self.bvhs]
        n = max(len(self._keep), 1)
        nodes_ptr = [int(k[0].data_ptr()) for k in self._keep] or [0]
        tris_ptr = [int(k[1].data_ptr()) for k in self._keep] or [0]
        aabb = np.zeros((n, 6), dtype=np.float32)
        for i, b in enumerate(self.bvhs):
            aabb[i, :3] = b.bounds_min
            aabb[i, 3:] = b.bounds_max
        self.num_meshes = len(self._keep)
        self.nodes_ptr = torch.tensor(nodes_ptr, dtype=torch.int64, device=device)
        self.tris_ptr = torch.tensor(tris_ptr, dtype=torch.int64, device=device)
        self.aabb = torch.from_numpy(aabb).to(device).contiguous()


# ---------------------------------------------------------------------------
# Public result types
# ---------------------------------------------------------------------------
class ContactManifold(NamedTuple):
    pos: torch.Tensor           # [P, 4, 3] world contact points (midpoint between surfaces)
    normal: torch.Tensor        # [P, 3]    primary normal (A -> B) of the deepest point
    point_normal: torch.Tensor  # [P, 4, 3] per-point normals (differ only for triangle-mesh manifolds)
    pen: torch.Tensor           # [P, 4]    penetration depth (> 0 overlap, < 0 speculative gap)
    count: torch.Tensor         # [P]       number of valid points (0..4)


class DistanceResult(NamedTuple):
    distance: torch.Tensor   # [P] signed distance (< 0 = penetration depth from EPA)
    normal: torch.Tensor     # [P, 3] unit normal A -> B
    point_a: torch.Tensor    # [P, 3] witness point on A
    point_b: torch.Tensor    # [P, 3] witness point on B
    status: torch.Tensor     # [P] 0 separated (GJK), 1 penetrating (EPA), 2 fallback


def _primary_normal(pn: torch.Tensor, pen: torch.Tensor, cnt: torch.Tensor) -> torch.Tensor:
    k = torch.arange(pen.shape[1], device=pen.device)
    masked = torch.where(k[None, :] < cnt[:, None], pen, torch.full_like(pen, -3.0e38))
    idx = masked.argmax(dim=1)
    return torch.gather(pn, 1, idx[:, None, None].expand(-1, 1, 3)).squeeze(1)


class GpuNarrowphaseEngine:
    """Batched NVRTC narrowphase queries over a registered shape table (1 GPU thread = 1 query)."""

    BLOCK = 64

    def __init__(self, shapes: Sequence[CollisionShape], meshes: Sequence[Any] = (), *, device: str | torch.device = 'cuda') -> None:
        self.device = torch.device(device)
        self.shapes = list(shapes)
        self._tabs = _ShapeTables(self.shapes, self.device)
        self._meshes = _MeshTables(meshes, self.device)
        self._mod = _engine_module()

    # -- helpers -----------------------------------------------------------------
    @staticmethod
    def _to_tensor(x: Any, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            return x.to(device=device, dtype=dtype)
        return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)

    def _batch(self, n: int, idx: Any, pos: Any, quat: Any | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = self.device
        it = self._to_tensor(idx, torch.int32, dev).reshape(-1)
        pt = self._to_tensor(pos, torch.float32, dev).reshape(-1, 3)
        if quat is None:
            qt = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32, device=dev)
        else:
            qt = self._to_tensor(quat, torch.float32, dev).reshape(-1, 4)
        return (
            it.expand(n).contiguous() if it.numel() == 1 else it.contiguous(),
            pt.expand(n, 3).contiguous() if pt.shape[0] == 1 else pt.contiguous(),
            qt.expand(n, 4).contiguous() if qt.shape[0] == 1 else qt.contiguous(),
        )

    @staticmethod
    def _count(index_items: Sequence[Any], vec_items: Sequence[Any]) -> int:
        n = 1
        for x in index_items:
            if x is None:
                continue
            if isinstance(x, torch.Tensor):
                if x.dim() >= 1:
                    n = max(n, int(x.shape[0]))
            else:
                arr = np.asarray(x)
                if arr.ndim >= 1:
                    n = max(n, int(arr.shape[0]))
        for x in vec_items:
            if x is None:
                continue
            if isinstance(x, torch.Tensor):
                if x.dim() >= 2:
                    n = max(n, int(x.shape[0]))
            else:
                arr = np.asarray(x)
                if arr.ndim >= 2:
                    n = max(n, int(arr.shape[0]))
        return n

    def _alloc_manifold(self, n: int) -> tuple[torch.Tensor, ...]:
        dev = self.device
        return (
            torch.empty((n, 4, 3), dtype=torch.float32, device=dev),
            torch.empty((n, 4, 3), dtype=torch.float32, device=dev),
            torch.empty((n, 4), dtype=torch.float32, device=dev),
            torch.empty((n,), dtype=torch.int32, device=dev),
        )

    # -- queries -----------------------------------------------------------------
    def collide(
        self,
        a: Any, pos_a: Any, quat_a: Any,
        b: Any, pos_b: Any, quat_b: Any,
        *, margin: float = 0.0, force_gjk: bool = False, num: int | None = None,
    ) -> ContactManifold:
        """Convex-convex contact manifold (box-box SAT, sphere/capsule analytic, otherwise GJK/EPA + clipping)."""
        n = int(num) if num is not None else self._count((a, b), (pos_a, quat_a, pos_b, quat_b))
        ia, pa, qa = self._batch(n, a, pos_a, quat_a)
        ib, pb, qb = self._batch(n, b, pos_b, quat_b)
        op, on, opn, oc = self._alloc_manifold(n)
        args = [
            ctypes.c_int(n), ctypes.c_int(1 if force_gjk else 0), ctypes.c_float(float(margin)),
            _p(ia), _p(pa), _p(qa), _p(ib), _p(pb), _p(qb),
            *self._tabs.args(),
            _p(op), _p(on), _p(opn), _p(oc),
        ]
        self._mod.launch('np_pair_kernel', ((n + self.BLOCK - 1) // self.BLOCK, 1, 1), (self.BLOCK, 1, 1), args)
        cnt = oc.long()
        return ContactManifold(op, _primary_normal(on, opn, cnt), on, opn, cnt)

    def distance(self, a: Any, pos_a: Any, quat_a: Any, b: Any, pos_b: Any, quat_b: Any, *, num: int | None = None) -> DistanceResult:
        """Signed distance via GJK (separated) / EPA (penetrating) with witness points and normal (A -> B)."""
        n = int(num) if num is not None else self._count((a, b), (pos_a, quat_a, pos_b, quat_b))
        ia, pa, qa = self._batch(n, a, pos_a, quat_a)
        ib, pb, qb = self._batch(n, b, pos_b, quat_b)
        dev = self.device
        od = torch.empty((n,), dtype=torch.float32, device=dev)
        onr = torch.empty((n, 3), dtype=torch.float32, device=dev)
        owa = torch.empty((n, 3), dtype=torch.float32, device=dev)
        owb = torch.empty((n, 3), dtype=torch.float32, device=dev)
        ost = torch.empty((n,), dtype=torch.int32, device=dev)
        args = [
            ctypes.c_int(n), _p(ia), _p(pa), _p(qa), _p(ib), _p(pb), _p(qb),
            *self._tabs.args(),
            _p(od), _p(onr), _p(owa), _p(owb), _p(ost),
        ]
        self._mod.launch('np_distance_kernel', ((n + self.BLOCK - 1) // self.BLOCK, 1, 1), (self.BLOCK, 1, 1), args)
        return DistanceResult(od, onr, owa, owb, ost)

    def collide_mesh(self, a: Any, pos: Any, quat: Any, mesh: Any = 0, *, margin: float = 0.0, num: int | None = None) -> ContactManifold:
        """Convex shape vs static triangle mesh (``GpuTriangleBVH``) manifold; normals push the shape out."""
        if self._meshes.num_meshes == 0:
            raise ValueError('engine was created without meshes')
        n = int(num) if num is not None else self._count((a, mesh), (pos, quat))
        ia, pa, qa = self._batch(n, a, pos, quat)
        mt = self._to_tensor(mesh, torch.int32, self.device).reshape(-1)
        mt = mt.expand(n).contiguous() if mt.numel() == 1 else mt.contiguous()
        op, on, opn, oc = self._alloc_manifold(n)
        args = [
            ctypes.c_int(n), ctypes.c_float(float(margin)),
            _p(ia), _p(pa), _p(qa), _p(mt), _p(self._meshes.nodes_ptr), _p(self._meshes.tris_ptr),
            *self._tabs.args(),
            _p(op), _p(on), _p(opn), _p(oc),
        ]
        self._mod.launch('np_mesh_kernel', ((n + self.BLOCK - 1) // self.BLOCK, 1, 1), (self.BLOCK, 1, 1), args)
        cnt = oc.long()
        return ContactManifold(op, _primary_normal(on, opn, cnt), on, opn, cnt)


# ---------------------------------------------------------------------------
# Batched multi-body rigid stacking solver
# ---------------------------------------------------------------------------
def _quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w = q[..., :1]
    u = q[..., 1:]
    t = 2.0 * torch.cross(u.expand_as(v), v, dim=-1)
    return v + w * t + torch.cross(u.expand_as(v), t, dim=-1)


def _sdf_samples(shape: CollisionShape, max_k: int) -> np.ndarray:
    """Local probe points ``(x, y, z, radius)`` for ``ComposableSDFWorld`` contacts."""
    if isinstance(shape, SphereShape):
        pts = np.array([[0.0, 0.0, 0.0, shape.radius]])
    elif isinstance(shape, CapsuleShape):
        pts = np.array([[0.0, 0.0, -shape.half_height, shape.radius], [0.0, 0.0, shape.half_height, shape.radius]])
    elif isinstance(shape, BoxShape):
        c = shape.sample_points()
        h = np.asarray(shape.half_extents)
        fc = np.concatenate([np.diag(h), -np.diag(h)], axis=0)
        pts = np.c_[np.concatenate([c, fc], axis=0), np.zeros(14)]
    elif isinstance(shape, CylinderShape):
        p = shape.sample_points(n_rim=6)
        pts = np.c_[np.concatenate([p, [[0, 0, -shape.half_height], [0, 0, shape.half_height]]], axis=0), np.zeros(14)]
    elif isinstance(shape, ConvexHullShape):
        v = shape.vertices
        if v.shape[0] > max_k:  # farthest-point subsample
            sel = [int(np.argmax(np.linalg.norm(v, axis=1)))]
            d = np.linalg.norm(v - v[sel[0]], axis=1)
            while len(sel) < max_k:
                j = int(np.argmax(d))
                sel.append(j)
                d = np.minimum(d, np.linalg.norm(v - v[j], axis=1))
            v = v[sel]
        pts = np.c_[v, np.zeros(v.shape[0])]
    elif isinstance(shape, CompoundShape):
        all_pts: list[np.ndarray] = []
        for (c_sh, c_pos, _), R_c in zip(shape.children, shape.child_rotations()):
            cp = _sdf_samples(c_sh, max_k)
            xyz = cp[:, :3] @ R_c.T + np.asarray(c_pos, dtype=np.float64)[None, :]
            all_pts.append(np.c_[xyz, cp[:, 3]])
        pts = np.concatenate(all_pts, axis=0) if all_pts else np.zeros((0, 4))
        if pts.shape[0] > max_k:
            v = pts[:, :3]
            sel = [int(np.argmax(np.linalg.norm(v, axis=1)))]
            d = np.linalg.norm(v - v[sel[0]], axis=1)
            while len(sel) < max_k:
                j = int(np.argmax(d))
                sel.append(j)
                d = np.minimum(d, np.linalg.norm(v - v[j], axis=1))
            pts = pts[sel]
    else:
        raise TypeError(type(shape).__name__)
    return pts[:max_k]


class GpuRigidStackSolver:
    """``B`` parallel scenes of ``N`` rigid bodies with GPU narrowphase + warm-started PGS friction solver.

    State tensors (``[B, N, ...]`` float32, CUDA): ``pos`` (COM), ``quat`` ``(w,x,y,z)``, ``linvel``,
    ``angvel`` (world frame). Environment: optional ground plane ``z = ground_z``, static triangle meshes
    (``TriangleMeshShape`` / ``GpuTriangleBVH``) and an optional ``ComposableSDFWorld``.
    """

    NP_BLOCK = 64
    SOLVE_BLOCK = 64
    MAX_BODIES = 64
    SDF_MAX_SAMPLES = 16

    def __init__(
        self,
        bodies: Sequence[RigidBodyCollider],
        num_envs: int = 1,
        *,
        dt: float = 0.005,
        gravity: Sequence[float] = (0.0, 0.0, -9.81),
        ground_z: float | None = 0.0,
        meshes: Sequence[Any] = (),
        sdf_world: Any = None,
        iterations: int = 20,
        relax_iterations: int = 4,
        baumgarte: float = 0.2,
        slop: float = 5e-4,
        max_correction: float = 2.0,
        margin: float = 0.02,
        restitution_threshold: float = 0.5,
        linear_damping: float = 0.0,
        angular_damping: float = 0.05,
        env_friction: float = 0.8,
        env_restitution: float = 0.0,
        max_linear_speed: float = 100.0,
        max_angular_speed: float = 200.0,
        match_tolerance: float = 0.02,
        excluded_pairs: Sequence[tuple[int, int]] = (),
        device: str | torch.device = 'cuda',
    ) -> None:
        self.bodies = list(bodies)
        n = len(self.bodies)
        if not 1 <= n <= self.MAX_BODIES:
            raise ValueError(f'number of bodies must be in [1, {self.MAX_BODIES}]')
        if int(num_envs) < 1:
            raise ValueError('num_envs must be >= 1')
        if float(dt) <= 0.0:
            raise ValueError('dt must be > 0')
        self.device = torch.device(device)
        self.num_envs = int(num_envs)
        self.num_bodies = n
        self.dt = float(dt)
        self.gravity = tuple(float(g) for g in gravity)
        self.ground_z = None if ground_z is None else float(ground_z)
        self.sdf_world = sdf_world
        self.iterations = int(iterations)
        self.relax_iterations = int(relax_iterations)
        self.baumgarte = float(baumgarte)
        self.slop = float(slop)
        self.max_correction = float(max_correction)
        self.margin = float(margin)
        self.restitution_threshold = float(restitution_threshold)
        self.linear_damping = float(linear_damping)
        self.angular_damping = float(angular_damping)
        self.env_friction = float(env_friction)
        self.env_restitution = float(env_restitution)
        self.max_linear_speed = float(max_linear_speed)
        self.max_angular_speed = float(max_angular_speed)
        self.match_tolerance = float(match_tolerance)
        dev = self.device
        B = self.num_envs

        self._tabs = _ShapeTables([b.shape for b in self.bodies], dev)
        self._meshes = _MeshTables(meshes, dev)
        excl = {(min(i, j), max(i, j)) for i, j in excluded_pairs}
        slots: list[tuple[int, int, int, int]] = []
        for i in range(n):
            for j in range(i + 1, n):
                if self.bodies[i].fixed and self.bodies[j].fixed:
                    continue
                if (i, j) in excl:
                    continue
                slots.append((0, i, j, 0))
        dyn = [i for i in range(n) if not self.bodies[i].fixed]
        if self.ground_z is not None:
            slots += [(1, -1, i, 0) for i in dyn]
        for m in range(self._meshes.num_meshes):
            slots += [(2, -1, i, m) for i in dyn]
        if sdf_world is not None:
            slots += [(3, -1, i, 0) for i in dyn]
        if not slots:
            slots = [(1, -1, 0, 0)]
            self._dummy_slot = True
        else:
            self._dummy_slot = False
        self.num_slots = len(slots)
        self.slot_info = torch.tensor(slots, dtype=torch.int32, device=dev).contiguous()
        if self._dummy_slot:
            self.slot_info[0, 0] = 1
        S = self.num_slots

        self.body_radius = torch.tensor([b.shape.bounding_radius for b in self.bodies], dtype=torch.float32, device=dev)
        self.inv_mass = torch.tensor([b.inverse_mass for b in self.bodies], dtype=torch.float32, device=dev)
        self.inv_inertia = torch.tensor(np.stack([b.inverse_inertia for b in self.bodies]).reshape(n, 9), dtype=torch.float32, device=dev)
        self.friction = torch.tensor([b.friction for b in self.bodies], dtype=torch.float32, device=dev)
        self.restitution = torch.tensor([b.restitution for b in self.bodies], dtype=torch.float32, device=dev)

        init_pos = torch.tensor([list(b.position) for b in self.bodies], dtype=torch.float32, device=dev)
        init_quat = torch.tensor([list(b.orientation) for b in self.bodies], dtype=torch.float32, device=dev)
        init_v = torch.tensor([list(b.linear_velocity) for b in self.bodies], dtype=torch.float32, device=dev)
        init_w = torch.tensor([list(b.angular_velocity) for b in self.bodies], dtype=torch.float32, device=dev)
        self._init = (init_pos, init_quat, init_v, init_w)
        self.pos = init_pos[None].repeat(B, 1, 1).contiguous()
        self.quat = init_quat[None].repeat(B, 1, 1).contiguous()
        self.linvel = init_v[None].repeat(B, 1, 1).contiguous()
        self.angvel = init_w[None].repeat(B, 1, 1).contiguous()

        self.m_cnt = torch.zeros((B, S), dtype=torch.int32, device=dev)
        self.m_p = torch.zeros((B, S, 4, 3), dtype=torch.float32, device=dev)
        self.m_n = torch.zeros((B, S, 4, 3), dtype=torch.float32, device=dev)
        self.m_pen = torch.zeros((B, S, 4), dtype=torch.float32, device=dev)
        self.m_lam = torch.zeros((B, S, 4, 3), dtype=torch.float32, device=dev)
        self.m_anchor = torch.zeros((B, S, 4, 3), dtype=torch.float32, device=dev)
        self._cscr = torch.zeros((S * 4 * 26 * B,), dtype=torch.float32, device=dev)

        if sdf_world is not None:
            ks = self.SDF_MAX_SAMPLES
            samp = np.full((n, ks, 4), -1.0, dtype=np.float32)
            for i, bd in enumerate(self.bodies):
                pts = _sdf_samples(bd.shape, ks)
                samp[i, : pts.shape[0]] = pts
            self.sdf_samples = torch.from_numpy(samp).to(dev).contiguous()
            self.sdf_buf = torch.zeros((B, n, ks, 4), dtype=torch.float32, device=dev)
            self._ks = ks
        else:
            self.sdf_samples = torch.full((1, 1, 4), -1.0, dtype=torch.float32, device=dev)
            self.sdf_buf = torch.zeros((1, 1, 1, 4), dtype=torch.float32, device=dev)
            self._ks = 0

        self._mod = _solver_module(n)
        self._np_args = self._build_np_args()
        self._solve_args = self._build_solve_args()

    # -- launch argument packs (persistent buffers owned by this solver) ---------
    def _build_np_args(self) -> list:
        return [
            ctypes.c_int(self.num_envs), ctypes.c_int(self.num_slots), ctypes.c_float(self.margin),
            ctypes.c_float(-1e30 if self.ground_z is None else self.ground_z), ctypes.c_float(self.match_tolerance),
            _p(self.pos), _p(self.quat),
            *self._tabs.args(),
            _p(self.body_radius), _p(self.slot_info),
            _p(self._meshes.nodes_ptr), _p(self._meshes.tris_ptr), _p(self._meshes.aabb),
            ctypes.c_int(self._ks), _p(self.sdf_samples), _p(self.sdf_buf),
            _p(self.m_cnt), _p(self.m_p), _p(self.m_n), _p(self.m_pen), _p(self.m_lam), _p(self.m_anchor),
        ]

    def _build_solve_args(self) -> list:
        g = self.gravity
        return [
            ctypes.c_int(self.num_envs), ctypes.c_int(self.num_slots), ctypes.c_float(self.dt),
            ctypes.c_float(g[0]), ctypes.c_float(g[1]), ctypes.c_float(g[2]),
            ctypes.c_int(self.iterations), ctypes.c_int(self.relax_iterations),
            ctypes.c_float(self.baumgarte), ctypes.c_float(self.slop), ctypes.c_float(self.max_correction),
            ctypes.c_float(self.restitution_threshold), ctypes.c_float(self.linear_damping), ctypes.c_float(self.angular_damping),
            ctypes.c_float(self.env_friction), ctypes.c_float(self.env_restitution),
            ctypes.c_float(self.max_linear_speed), ctypes.c_float(self.max_angular_speed),
            _p(self.pos), _p(self.quat), _p(self.linvel), _p(self.angvel),
            _p(self.inv_mass), _p(self.inv_inertia), _p(self.friction), _p(self.restitution),
            _p(self.slot_info), _p(self.m_cnt), _p(self.m_p), _p(self.m_n), _p(self.m_pen), _p(self.m_lam),
            _p(self._cscr),
        ]

    # -- state management ----------------------------------------------------------
    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Restore the initial body state (all envs, or ``env_ids``) and clear warm-start caches."""
        p0, q0, v0, w0 = self._init
        if env_ids is None:
            self.pos.copy_(p0.expand_as(self.pos))
            self.quat.copy_(q0.expand_as(self.quat))
            self.linvel.copy_(v0.expand_as(self.linvel))
            self.angvel.copy_(w0.expand_as(self.angvel))
            self.m_cnt.zero_()
            self.m_lam.zero_()
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
            self.pos[ids] = p0
            self.quat[ids] = q0
            self.linvel[ids] = v0
            self.angvel[ids] = w0
            self.m_cnt[ids] = 0
            self.m_lam[ids] = 0.0

    def set_state(self, pos: Any = None, quat: Any = None, linvel: Any = None, angvel: Any = None) -> None:
        for buf, val in ((self.pos, pos), (self.quat, quat), (self.linvel, linvel), (self.angvel, angvel)):
            if val is not None:
                buf.copy_(torch.as_tensor(val, dtype=torch.float32, device=self.device).expand_as(buf))
        self.m_cnt.zero_()
        self.m_lam.zero_()

    # -- stepping ------------------------------------------------------------------
    def _update_sdf(self) -> None:
        B, n, ks = self.num_envs, self.num_bodies, self._ks
        local = self.sdf_samples[None, :, :, :3]
        world = self.pos[:, :, None, :] + _quat_rotate(self.quat[:, :, None, :], local.expand(B, n, ks, 3))
        q = self.sdf_world.query(world.reshape(B, n * ks, 3))
        self.sdf_buf[..., 0].copy_(q.phi.reshape(B, n, ks).to(torch.float32))
        self.sdf_buf[..., 1:4].copy_(q.normal.reshape(B, n, ks, 3).to(torch.float32))

    def collide(self) -> None:
        """Run broadphase + narrowphase for the current state (fills ``m_*`` manifold buffers)."""
        if self.sdf_world is not None:
            self._update_sdf()
        total = self.num_envs * self.num_slots
        self._mod.launch('rs_narrowphase_kernel', ((total + self.NP_BLOCK - 1) // self.NP_BLOCK, 1, 1), (self.NP_BLOCK, 1, 1), self._np_args)

    def step(self, num_steps: int = 1) -> None:
        """Advance all scenes by ``num_steps * dt`` (zero host sync; CUDA-graph capturable)."""
        blocks = (self.num_envs + self.SOLVE_BLOCK - 1) // self.SOLVE_BLOCK
        for _ in range(int(num_steps)):
            self.collide()
            self._mod.launch('rs_solve_kernel', (blocks, 1, 1), (self.SOLVE_BLOCK, 1, 1), self._solve_args)

    # -- diagnostics (device tensors, no sync) -------------------------------------
    def contact_count(self) -> torch.Tensor:
        return self.m_cnt.sum(dim=1)

    def max_penetration(self) -> torch.Tensor:
        """Per-env maximum penetration depth over all active manifold points ``[B]``."""
        k = torch.arange(4, device=self.device)
        valid = k[None, None, :] < self.m_cnt[:, :, None]
        pen = torch.where(valid, self.m_pen, torch.full_like(self.m_pen, -1.0))
        return pen.reshape(self.num_envs, -1).max(dim=1).values.clamp_min(0.0)

    def kinetic_energy(self) -> torch.Tensor:
        m = torch.where(self.inv_mass > 0, 1.0 / self.inv_mass.clamp_min(1e-12), torch.zeros_like(self.inv_mass))
        return 0.5 * (m[None, :] * (self.linvel ** 2).sum(-1)).sum(-1)
