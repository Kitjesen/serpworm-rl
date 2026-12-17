"""Render a cinema-grade 4K (3840x2160) 20.0 s 16:9 background video of 4,096 real-CAD worms.

Upgrades:
  * Authentic `integrated_head_v2` CAD `.STL` sub-assemblies + 16 `GPUCore`-solved elastica 65Mn
    black-oxide spring-steel ribbon BVHs (`elements_per_strip=16`, smooth normals).
  * 4K photorealistic ray-tracing upgrades:
    - Golden-hour raking cross-sun, physical Rayleigh/Mie sky dome + procedural wispy clouds
    - 2x rotated-grid stratified sampling + IGN soft penumbra shadows + prop & self-shadowing
    - True optical PMMA acrylic glass (Schlick Fresnel IOR=1.49, crisp sky/cloud reflections, zero haze)
    - 1024x1024 6-biome PBR textures (incl. weathered concrete) with full bilinear dual-octave filtering
    - Terrain-aware 1-bounce GI, height/crevice AO, grass backlit subsurface glow & quartz sand glint
    - Denser smooth-normal 3D cobbles (1,800), arching 3D grass (3,200 tufts) & multi-tone loam clods (750)
  * Verified zero-clipping curve-following pipe & ramp kinematics (3.40 m x 2.00 m spacious bays).

Outputs:
  - runs/advisor_keynote_2026/bg_4096_worms_training_4k.mp4  (3840x2160, 25 fps, 20.0 s, H.264)
  - runs/advisor_keynote_2026/bg_4096_worms_poster_4k.png    (t = 8.8 s full 4K frame)
  - runs/advisor_keynote_2026/bg_4096_worms_qa_4k.png        (2x2 contact sheet: t = 0.0, 6.6, 13.2, 20.0 s)
"""
from __future__ import annotations

import argparse
import ctypes
import faulthandler
import json
import math
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from typing import Any

faulthandler.enable()

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = _SCRIPT_DIR.parent
_SRC_DIR = REPO_ROOT / "src"
for _p in (_SCRIPT_DIR, _SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from flexgraph.engine.integrated_head_v2 import (
    _apply_overhang_gravity_torques,
    _load_v2_assets,
    _make_v2_hardware,
)
from flexgraph.engine.v2_multiterrain_traversal import _load_policy_with_meta, _pin_4terrain_bench_profiles
from flexgraph.engine.v2_rl_terrain_env import V2_TERRAIN_NAMES_4, V2MultiTerrainRLEnv
from flexgraph.render.mesh_textures import _height_to_normal, _periodic_fbm, _periodic_value_noise
from flexgraph.sensors.bvh import BVH_DEVICE_CUH, GpuTriangleBVH
from record_4terrain_interaction import _build_natural_cobble_template, make_wide_ground_texture
from record_serpworm_deformable_videos import _quat_xyzw_to_mat_batch, load_binary_stl
from serpworm.physics.gpu_core import GPUCore
from serpworm.physics.rom_nvrtc import NvrtcModule, _ptr_val

OUT_DIR = REPO_ROOT / "runs" / "advisor_keynote_2026"
V2_MESH_DIR = REPO_ROOT / "assets" / "cad" / "meshes" / "integrated_head_v2"
DEFAULT_CKPT = REPO_ROOT / "runs" / "v2_rl_multiterrain_cot_adapt2" / "best.pt"

GRID_X = 64
GRID_Y = 64
N_ROBOTS = GRID_X * GRID_Y  # 4,096
N_SIM = 32

CELL_X = 3.40  # 217.6 m total X
CELL_Y = 2.00  # 128.0 m total Y

VID_W = 3840
VID_H = 2160
VID_FPS = 25
OUT_FRAMES = 500      # 20.0 s @ 25 fps
BANK_FRAMES = 520     # >= 20.8 s real policy motion @ 25 Hz
TEX_SIZE = 1024

# Scenario codes:
#   0=Sand, 1=Loam Soil, 2=3D Gravel, 3=3D Grass Meadow, 4=Wet Mud
#   5=Straight Pipe, 6=90° Elbow Pipe, 7=S-Curve Pipe, 8=L-Duct/Taper Reducer, 9=7° Climbing Ramp
ROLES_ORDER = (
    "plate_blk",
    "carbon_fiber",
    "servo_violet",
    "alu_silver",
    "brass",
    "stainless",
    "rubber",
    "battery",
    "strap",
    "pcb_rdk",
    "mid360_body",
    "mid360_dome",
    "pa12_nylon",
    "spacer_blk",
    "cy15a_housing",
    "cy15a_ball",
)

CUDA_BODY = r"""
struct float3s { float x, y, z; };
__device__ __forceinline__ float3s f3(float x, float y, float z) { return {x, y, z}; }
__device__ __forceinline__ float3s add3(float3s a, float3s b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
__device__ __forceinline__ float3s sub3(float3s a, float3s b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
__device__ __forceinline__ float3s mul3(float3s a, float s) { return {a.x*s, a.y*s, a.z*s}; }
__device__ __forceinline__ float dot3(float3s a, float3s b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
__device__ __forceinline__ float3s cross3(float3s a, float3s b) {
    return {a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x};
}
__device__ __forceinline__ float len3(float3s a) { return sqrtf(dot3(a, a)); }
__device__ __forceinline__ float3s norm3(float3s a) {
    float l = len3(a);
    return (l > 1e-8f) ? mul3(a, 1.0f / l) : f3(0.0f, 0.0f, 1.0f);
}
__device__ __forceinline__ float clampf(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}
__device__ __forceinline__ float smoothstepf(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

__device__ __forceinline__ float3s qrot(const float* q, float3s v) {
    float3s u = f3(q[0], q[1], q[2]);
    float s = q[3];
    float3s t = mul3(cross3(u, v), 2.0f);
    return add3(v, add3(mul3(t, s), cross3(u, t)));
}

__device__ __forceinline__ float3s qrot_inv(const float* q, float3s v) {
    float3s u = f3(-q[0], -q[1], -q[2]);
    float s = q[3];
    float3s t = mul3(cross3(u, v), 2.0f);
    return add3(v, add3(mul3(t, s), cross3(u, t)));
}

__device__ __forceinline__ void quat_mid(const float* qa, const float* qb, float* out) {
    float d = qa[0]*qb[0] + qa[1]*qb[1] + qa[2]*qb[2] + qa[3]*qb[3];
    float s = (d < 0.0f) ? -1.0f : 1.0f;
    float x = qa[0] + s*qb[0], y = qa[1] + s*qb[1], z = qa[2] + s*qb[2], w = qa[3] + s*qb[3];
    float inv = 1.0f / fmaxf(sqrtf(x*x + y*y + z*z + w*w), 1e-8f);
    out[0] = x*inv; out[1] = y*inv; out[2] = z*inv; out[3] = w*inv;
}

struct BvhHitUv {
    float t;
    float u;
    float v;
    int bvh_ti;
    int mat_id;
    int hit;
};

__device__ __noinline__ BvhHitUv bvh_trace_ray_uv(
    float ox, float oy, float oz,
    float dx, float dy, float dz,
    float t_min, float t_max,
    const int4* __restrict__ nodes,
    const int4* __restrict__ tris,
    int two_sided
) {
    BvhHitUv out;
    out.t = t_max; out.u = 0.0f; out.v = 0.0f; out.bvh_ti = -1; out.mat_id = -1; out.hit = 0;
    if (nodes == nullptr || tris == nullptr || t_min > t_max) return out;

    const float inv_dx = (fabsf(dx) > 1e-18f) ? (1.0f / dx) : ((dx < 0.0f) ? -1e18f : 1e18f);
    const float inv_dy = (fabsf(dy) > 1e-18f) ? (1.0f / dy) : ((dy < 0.0f) ? -1e18f : 1e18f);
    const float inv_dz = (fabsf(dz) > 1e-18f) ? (1.0f / dz) : ((dz < 0.0f) ? -1e18f : 1e18f);

    float best_t = t_max, best_u = 0.0f, best_v = 0.0f;
    int best_ti = -1;
    {
        const int4 r0 = nodes[0], r1 = nodes[1];
        float t_root;
        if (!bvh_intersect_aabb(ox, oy, oz, inv_dx, inv_dy, inv_dz,
                __int_as_float(r0.x), __int_as_float(r0.y), __int_as_float(r0.z),
                __int_as_float(r1.x), __int_as_float(r1.y), __int_as_float(r1.z),
                t_min, best_t, t_root)) return out;
    }

    int stack_node[64];
    float stack_t[64];
    int sp = 0, curr = 0;
    const float edge_eps = 1e-6f;

    while (true) {
        const int4 n0 = nodes[curr * 2 + 0];
        const int4 n1 = nodes[curr * 2 + 1];
        const int left_or_start = n0.w;
        const int right_or_neg_cnt = n1.w;
        if (right_or_neg_cnt < 0) {
            const int tri_end = left_or_start - right_or_neg_cnt;
            for (int ti = left_or_start; ti < tri_end; ++ti) {
                const int4 t0 = tris[ti * 3 + 0];
                const int4 t1 = tris[ti * 3 + 1];
                const int4 t2 = tris[ti * 3 + 2];
                const float v0x = __int_as_float(t0.x), v0y = __int_as_float(t0.y), v0z = __int_as_float(t0.z);
                const float e1x = __int_as_float(t1.x), e1y = __int_as_float(t1.y), e1z = __int_as_float(t1.z);
                const float e2x = __int_as_float(t2.x), e2y = __int_as_float(t2.y), e2z = __int_as_float(t2.z);
                const float px = dy * e2z - dz * e2y;
                const float py = dz * e2x - dx * e2z;
                const float pz = dx * e2y - dy * e2x;
                const float det = e1x * px + e1y * py + e1z * pz;
                if (two_sided ? (fabsf(det) > 1e-14f) : (det > 1e-14f)) {
                    const float inv_det = 1.0f / det;
                    const float tx = ox - v0x, ty = oy - v0y, tz = oz - v0z;
                    const float u = (tx * px + ty * py + tz * pz) * inv_det;
                    if (u >= -edge_eps && u <= 1.0f + edge_eps) {
                        const float qx = ty * e1z - tz * e1y;
                        const float qy = tz * e1x - tx * e1z;
                        const float qz = tx * e1y - ty * e1x;
                        const float v = (dx * qx + dy * qy + dz * qz) * inv_det;
                        if (v >= -edge_eps && (u + v) <= 1.0f + edge_eps) {
                            const float t_hit = (e2x * qx + e2y * qy + e2z * qz) * inv_det;
                            if (isfinite(t_hit) && t_hit >= t_min && t_hit < best_t) {
                                best_t = t_hit; best_u = clampf(u, 0.0f, 1.0f); best_v = clampf(v, 0.0f, 1.0f);
                                best_ti = ti;
                            }
                        }
                    }
                }
            }
        } else {
            const int lc = left_or_start, rc = right_or_neg_cnt;
            const int4 l0 = nodes[lc * 2 + 0], l1 = nodes[lc * 2 + 1];
            const int4 r0 = nodes[rc * 2 + 0], r1 = nodes[rc * 2 + 1];
            float tl = 0.0f, tr = 0.0f;
            const bool hl = bvh_intersect_aabb(ox, oy, oz, inv_dx, inv_dy, inv_dz,
                __int_as_float(l0.x), __int_as_float(l0.y), __int_as_float(l0.z),
                __int_as_float(l1.x), __int_as_float(l1.y), __int_as_float(l1.z),
                t_min, best_t, tl);
            const bool hr = bvh_intersect_aabb(ox, oy, oz, inv_dx, inv_dy, inv_dz,
                __int_as_float(r0.x), __int_as_float(r0.y), __int_as_float(r0.z),
                __int_as_float(r1.x), __int_as_float(r1.y), __int_as_float(r1.z),
                t_min, best_t, tr);
            if (hl && hr) {
                if (tl <= tr) {
                    if (sp < 64) { stack_node[sp] = rc; stack_t[sp] = tr; ++sp; }
                    curr = lc;
                } else {
                    if (sp < 64) { stack_node[sp] = lc; stack_t[sp] = tl; ++sp; }
                    curr = rc;
                }
                continue;
            } else if (hl) { curr = lc; continue; }
              else if (hr) { curr = rc; continue; }
        }
        bool popped = false;
        while (sp > 0) {
            --sp;
            if (stack_t[sp] <= best_t) { curr = stack_node[sp]; popped = true; break; }
        }
        if (!popped) break;
    }

    if (best_ti >= 0) {
        out.t = best_t; out.u = best_u; out.v = best_v;
        out.bvh_ti = best_ti; out.mat_id = tris[best_ti * 3 + 1].w; out.hit = 1;
    }
    return out;
}

__device__ __forceinline__ float3s eval_smooth_nrm(const float* __restrict__ tri_nrms, int tri_idx, float u, float v) {
    const float* np = tri_nrms + tri_idx * 9;
    float w = fmaxf(0.0f, 1.0f - u - v);
    return norm3(f3(
        w * np[0] + u * np[3] + v * np[6],
        w * np[1] + u * np[4] + v * np[7],
        w * np[2] + u * np[5] + v * np[8]
    ));
}

__device__ __forceinline__ int hit_bsphere(float3s ro, float3s rd, float3s c, float r, float tmax) {
    float3s oc = sub3(ro, c);
    float b = dot3(oc, rd);
    float cc = dot3(oc, oc) - r * r;
    if (cc <= 0.0f) return 1;
    if (b >= 0.0f) return 0;
    float disc = b * b - cc;
    if (disc < 0.0f) return 0;
    return (-b - sqrtf(disc)) <= tmax ? 1 : 0;
}

__device__ __forceinline__ float hit_sphere(float3s ro, float3s rd, float3s c, float r, float tmax, float3s* nrm) {
    float3s oc = sub3(ro, c);
    float b = dot3(oc, rd);
    float cc = dot3(oc, oc) - r * r;
    float disc = b * b - cc;
    if (disc < 0.0f) return tmax;
    float t = -b - sqrtf(disc);
    if (t > 1e-4f && t < tmax) {
        *nrm = mul3(sub3(add3(ro, mul3(rd, t)), c), 1.0f / r);
        return t;
    }
    return tmax;
}

__device__ float hit_capsule(float3s ro, float3s rd, float3s pa, float3s pb, float r, float tmax, float3s* nrm) {
    float tbest = tmax;
    float3s nbest = f3(0.0f, 0.0f, 1.0f);
    float3s ba = sub3(pb, pa);
    float3s oa = sub3(ro, pa);
    float baba = dot3(ba, ba);
    if (baba > 1e-9f) {
        float bard = dot3(ba, rd);
        float baoa = dot3(ba, oa);
        float rdoa = dot3(rd, oa);
        float oaoa = dot3(oa, oa);
        float a = baba - bard * bard;
        float b = baba * rdoa - baoa * bard;
        float c = baba * oaoa - baoa * baoa - r * r * baba;
        float h = b * b - a * c;
        if (h >= 0.0f && a > 1e-8f) {
            float t = (-b - sqrtf(h)) / a;
            float y = baoa + t * bard;
            if (y > 0.0f && y < baba && t > 1e-4f && t < tbest) {
                float3s p = add3(ro, mul3(rd, t));
                tbest = t;
                nbest = mul3(sub3(sub3(p, pa), mul3(ba, y / baba)), 1.0f / r);
            }
        }
    }
    float3s nt;
    float ta = hit_sphere(ro, rd, pa, r, tbest, &nt);
    if (ta < tbest) { tbest = ta; nbest = nt; }
    float tb = hit_sphere(ro, rd, pb, r, tbest, &nt);
    if (tb < tbest) { tbest = tb; nbest = nt; }
    if (tbest < tmax) *nrm = nbest;
    return tbest;
}

__device__ __forceinline__ int hit_aabb(float3s ro, float3s inv_d, float xmin, float xmax, float ymin, float ymax, float zmin, float zmax, float tmax) {
    float t0 = (xmin - ro.x) * inv_d.x, t1 = (xmax - ro.x) * inv_d.x;
    float tmin = fmaxf(0.0f, fminf(t0, t1));
    float txmax = fminf(tmax, fmaxf(t0, t1));
    t0 = (ymin - ro.y) * inv_d.y; t1 = (ymax - ro.y) * inv_d.y;
    tmin = fmaxf(tmin, fminf(t0, t1));
    txmax = fminf(txmax, fmaxf(t0, t1));
    t0 = (zmin - ro.z) * inv_d.z; t1 = (zmax - ro.z) * inv_d.z;
    tmin = fmaxf(tmin, fminf(t0, t1));
    txmax = fminf(txmax, fmaxf(t0, t1));
    return (tmin <= txmax) ? 1 : 0;
}

struct HitInfo {
    float t;
    float3s n;
    float3s albedo;
    float metal;
    float rough;
    int mat_id;
};

__device__ __forceinline__ void lookup_v2_material(int mat_id, HitInfo* hi) {
    hi->mat_id = mat_id;
    switch (mat_id) {
        case 0:  hi->albedo = f3(0.042f, 0.046f, 0.054f); hi->metal = 0.28f; hi->rough = 0.35f; break; // plate_blk
        case 1:  hi->albedo = f3(0.036f, 0.038f, 0.044f); hi->metal = 0.18f; hi->rough = 0.40f; break; // carbon_fiber
        case 2:  hi->albedo = f3(0.110f, 0.080f, 0.160f); hi->metal = 0.55f; hi->rough = 0.28f; break; // servo_violet
        case 3:  hi->albedo = f3(0.760f, 0.790f, 0.830f); hi->metal = 0.90f; hi->rough = 0.22f; break; // alu_silver
        case 4:  hi->albedo = f3(0.820f, 0.620f, 0.220f); hi->metal = 0.92f; hi->rough = 0.20f; break; // brass
        case 5:  hi->albedo = f3(0.840f, 0.860f, 0.900f); hi->metal = 0.94f; hi->rough = 0.16f; break; // stainless
        case 6:  hi->albedo = f3(0.022f, 0.024f, 0.026f); hi->metal = 0.00f; hi->rough = 0.82f; break; // rubber
        case 7:  hi->albedo = f3(0.060f, 0.080f, 0.110f); hi->metal = 0.10f; hi->rough = 0.42f; break; // battery
        case 8:  hi->albedo = f3(0.030f, 0.032f, 0.036f); hi->metal = 0.02f; hi->rough = 0.78f; break; // strap
        case 9:  hi->albedo = f3(0.050f, 0.160f, 0.110f); hi->metal = 0.22f; hi->rough = 0.38f; break; // pcb_rdk
        case 10: hi->albedo = f3(0.580f, 0.610f, 0.660f); hi->metal = 0.82f; hi->rough = 0.24f; break; // mid360_body
        case 11: hi->albedo = f3(0.012f, 0.018f, 0.030f); hi->metal = 0.22f; hi->rough = 0.03f; break; // mid360_dome
        case 12: hi->albedo = f3(0.068f, 0.072f, 0.078f); hi->metal = 0.04f; hi->rough = 0.62f; break; // pa12_nylon
        case 13: hi->albedo = f3(0.045f, 0.048f, 0.054f); hi->metal = 0.35f; hi->rough = 0.42f; break; // spacer_blk
        case 14: hi->albedo = f3(0.780f, 0.810f, 0.850f); hi->metal = 0.92f; hi->rough = 0.22f; break; // cy15a_housing
        case 15: hi->albedo = f3(0.920f, 0.940f, 0.970f); hi->metal = 0.98f; hi->rough = 0.06f; break; // cy15a_ball
        // Extra scenario prop materials (16..31)
        case 16: hi->albedo = f3(0.110f, 0.125f, 0.145f); hi->metal = 0.72f; hi->rough = 0.38f; break; // dark steel saddle/bracket
        case 17: hi->albedo = f3(0.640f, 0.675f, 0.720f); hi->metal = 0.88f; hi->rough = 0.24f; break; // brushed aluminum flange/rail
        case 18: hi->albedo = f3(0.450f, 0.462f, 0.480f); hi->metal = 0.00f; hi->rough = 0.82f; break; // ramp concrete deck
        case 19: hi->albedo = f3(0.285f, 0.298f, 0.318f); hi->metal = 0.04f; hi->rough = 0.80f; break; // ramp concrete pier
        case 20: hi->albedo = f3(0.140f, 0.130f, 0.120f); hi->metal = 0.00f; hi->rough = 0.82f; break; // dark basalt cobble
        case 21: hi->albedo = f3(0.260f, 0.240f, 0.220f); hi->metal = 0.00f; hi->rough = 0.76f; break; // river granite cobble
        case 22: hi->albedo = f3(0.360f, 0.300f, 0.230f); hi->metal = 0.00f; hi->rough = 0.78f; break; // warm sandstone cobble
        case 23: hi->albedo = f3(0.420f, 0.310f, 0.200f); hi->metal = 0.00f; hi->rough = 0.80f; break; // ochre river rock
        case 24: hi->albedo = f3(0.520f, 0.480f, 0.420f); hi->metal = 0.00f; hi->rough = 0.74f; break; // cream quartz pebble
        case 25: hi->albedo = f3(0.048f, 0.135f, 0.028f); hi->metal = 0.00f; hi->rough = 0.64f; break; // deep meadow blade
        case 26: hi->albedo = f3(0.082f, 0.185f, 0.040f); hi->metal = 0.00f; hi->rough = 0.62f; break; // fresh olive blade
        case 27: hi->albedo = f3(0.125f, 0.215f, 0.048f); hi->metal = 0.00f; hi->rough = 0.68f; break; // warm sage blade
        case 28: hi->albedo = f3(0.175f, 0.195f, 0.068f); hi->metal = 0.00f; hi->rough = 0.72f; break; // subtle dry olive blade
        case 29: hi->albedo = f3(0.095f, 0.062f, 0.036f); hi->metal = 0.00f; hi->rough = 0.92f; break; // dark tilled loam clod
        case 30: hi->albedo = f3(0.145f, 0.098f, 0.058f); hi->metal = 0.00f; hi->rough = 0.90f; break; // medium loam clod
        case 31: hi->albedo = f3(0.215f, 0.162f, 0.106f); hi->metal = 0.00f; hi->rough = 0.88f; break; // dry pale crust crumb
        default: hi->albedo = f3(0.036f, 0.042f, 0.052f); hi->metal = 0.84f; hi->rough = 0.19f; break; // oil-tempered 65Mn steel
    }
}

__device__ __forceinline__ int pipe_variant(int sc, int ix, int iy) {
    if (sc == 5) return 0; // Straight
    if (sc == 6) return 1; // 90° Elbow
    if (sc == 7) return 2; // S-Curve
    return ((ix + iy) & 1) ? 4 : 3; // 3 = 90° L-Duct, 4 = Taper Reducer
}

__device__ __forceinline__ void trace_bvh_instance(
    int bvh_idx,
    float3s ro, float3s rd,
    float3s pos, const float* q,
    float3s bsphere_c, float bsphere_r,
    const int4* __restrict__ bvh_nodes,
    const int4* __restrict__ bvh_tris,
    const int* __restrict__ bvh_node_offs,
    const int* __restrict__ bvh_tri_offs,
    HitInfo* hi
) {
    if (!hit_bsphere(ro, rd, bsphere_c, bsphere_r, hi->t)) return;
    float3s ro_l = qrot_inv(q, sub3(ro, pos));
    float3s rd_l = qrot_inv(q, rd);
    BvhHit bh = bvh_trace_ray(
        ro_l.x, ro_l.y, ro_l.z, rd_l.x, rd_l.y, rd_l.z,
        1e-4f, hi->t,
        bvh_nodes + bvh_node_offs[bvh_idx] * 2,
        bvh_tris + bvh_tri_offs[bvh_idx] * 3,
        1, 1
    );
    if (bh.hit && bh.t < hi->t) {
        hi->t = bh.t;
        hi->n = qrot(q, f3(bh.normal[0], bh.normal[1], bh.normal[2]));
        lookup_v2_material(bh.mat_id, hi);
    }
}

__device__ __forceinline__ void trace_extra_world_bvh(
    int ex_idx,
    float3s ro, float3s rd,
    float3s anchor,
    const int4* __restrict__ ex_nodes,
    const int4* __restrict__ ex_tris,
    const int* __restrict__ ex_node_offs,
    const int* __restrict__ ex_tri_offs,
    const float* __restrict__ ex_tri_nrms,
    HitInfo* hi,
    int use_smooth_nrm
) {
    float3s ro_l = sub3(ro, anchor);
    BvhHitUv bh = bvh_trace_ray_uv(
        ro_l.x, ro_l.y, ro_l.z, rd.x, rd.y, rd.z,
        1e-4f, hi->t,
        ex_nodes + ex_node_offs[ex_idx] * 2,
        ex_tris + ex_tri_offs[ex_idx] * 3,
        1
    );
    if (bh.hit && bh.t < hi->t) {
        hi->t = bh.t;
        int t_off = ex_tri_offs[ex_idx] + bh.bvh_ti;
        float3s ns;
        if (use_smooth_nrm) {
            ns = eval_smooth_nrm(ex_tri_nrms, t_off, bh.u, bh.v);
        } else {
            const int4 t1 = ex_tris[t_off * 3 + 1];
            const int4 t2 = ex_tris[t_off * 3 + 2];
            ns = norm3(cross3(
                f3(__int_as_float(t1.x), __int_as_float(t1.y), __int_as_float(t1.z)),
                f3(__int_as_float(t2.x), __int_as_float(t2.y), __int_as_float(t2.z))
            ));
        }
        if (dot3(ns, rd) > 0.0f) ns = mul3(ns, -1.0f);
        hi->n = ns;
        lookup_v2_material(bh.mat_id, hi);
    }
}

__device__ __noinline__ void trace_robot_bay(
    int rid, int ix, int iy, float slot_x, float slot_y, int sc,
    float3s ro, float3s rd, float3s inv_d,
    const float* __restrict__ pos_all,
    const float* __restrict__ quat_all,
    const float* __restrict__ aabb_all,
    const int4* __restrict__ bvh_nodes,
    const int4* __restrict__ bvh_tris,
    const int* __restrict__ bvh_node_offs,
    const int* __restrict__ bvh_tri_offs,
    const int4* __restrict__ ex_nodes,
    const int4* __restrict__ ex_tris,
    const int* __restrict__ ex_node_offs,
    const int* __restrict__ ex_tri_offs,
    const float* __restrict__ ex_tri_nrms,
    const float* __restrict__ gap_bins,
    HitInfo* hi,
    int shadow_only,
    int simplify_lod,
    float t_cur
) {
    // 0. Trace opaque stationary scenario props FIRST (with bay-level AABB reject)
    if (sc >= 5 && sc <= 8 && t_cur < (shadow_only ? 75.0f : 110.0f)) {
        int pv = pipe_variant(sc, ix, iy);
        float p_ymax = (pv == 0 || pv == 4) ? 0.22f : 0.98f;
        if (hit_aabb(ro, inv_d, slot_x - 1.60f, slot_x + 0.52f, slot_y - 0.22f, slot_y + p_ymax, -0.02f, 0.36f, hi->t)) {
            float3s prop_a = f3(slot_x, slot_y, 0.0f);
            trace_extra_world_bvh(21 + pv, ro, rd, prop_a, ex_nodes, ex_tris, ex_node_offs, ex_tri_offs, ex_tri_nrms, hi, 0);
            if (shadow_only && hi->t < 2.95f) return;
        }
    } else if (sc == 9 && t_cur < 110.0f) {
        if (hit_aabb(ro, inv_d, slot_x - 1.40f, slot_x + 1.25f, slot_y - 0.38f, slot_y + 0.38f, -0.02f, 0.58f, hi->t)) {
            float3s prop_a = f3(slot_x, slot_y, 0.0f);
            trace_extra_world_bvh(26, ro, rd, prop_a, ex_nodes, ex_tris, ex_node_offs, ex_tri_offs, ex_tri_nrms, hi, 0);
            if (shadow_only && hi->t < 2.95f) return;
        }
    } else if (!shadow_only) {
        if (sc == 2 && t_cur < 24.0f) {
            float3s prop_a = f3(slot_x, slot_y, 0.0f);
            trace_extra_world_bvh(27, ro, rd, prop_a, ex_nodes, ex_tris, ex_node_offs, ex_tri_offs, ex_tri_nrms, hi, 1);
        } else if (sc == 3 && t_cur < 26.0f) {
            float3s prop_a = f3(slot_x, slot_y, 0.0f);
            trace_extra_world_bvh(28, ro, rd, prop_a, ex_nodes, ex_tris, ex_node_offs, ex_tri_offs, ex_tri_nrms, hi, 1);
        } else if (sc == 1 && t_cur < 18.0f) {
            float3s prop_a = f3(slot_x, slot_y, 0.0f);
            trace_extra_world_bvh(29, ro, rd, prop_a, ex_nodes, ex_tris, ex_node_offs, ex_tri_offs, ex_tri_nrms, hi, 1);
        }
    }

    const float* ab = aabb_all + rid * 4;
    if (!hit_aabb(ro, inv_d, ab[0], ab[1], ab[2], ab[3], -0.05f, 0.62f, hi->t)) return;

    const float* P = pos_all + rid * 36;
    const float* Q = quat_all + rid * 48;
    float3s ntmp;

    // LOD 2: fast silhouette for distant rows & cast shadows
    if (simplify_lod >= 2) {
        for (int s = 0; s < 6; ++s) {
            int pa_i = 2 * s, pb_i = 2 * s + 1;
            float3s pa = f3(P[pa_i*3], P[pa_i*3+1], P[pa_i*3+2]);
            float3s pb = f3(P[pb_i*3], P[pb_i*3+1], P[pb_i*3+2]);
            float th = hit_capsule(ro, rd, pa, pb, 0.062f, hi->t, &ntmp);
            if (th < hi->t) {
                hi->t = th; hi->n = ntmp;
                hi->albedo = f3(0.042f, 0.046f, 0.056f);
                hi->metal = 0.28f; hi->rough = 0.42f;
                if (shadow_only) return;
            }
        }
        for (int s = 0; s < 5; ++s) {
            int a_i = 2 * s + 1, b_i = 2 * s + 2;
            float3s pa = f3(P[a_i*3], P[a_i*3+1], P[a_i*3+2]);
            float3s pb = f3(P[b_i*3], P[b_i*3+1], P[b_i*3+2]);
            float th = hit_capsule(ro, rd, pa, pb, 0.020f, hi->t, &ntmp);
            if (th < hi->t) {
                hi->t = th; hi->n = ntmp;
                hi->albedo = f3(0.038f, 0.042f, 0.052f);
                hi->metal = 0.22f; hi->rough = 0.46f;
                if (shadow_only) return;
            }
        }
        float3s ph = f3(P[33], P[34], P[35]);
        float3s hx = qrot(Q + 44, f3(1.0f, 0.0f, 0.0f));
        float th_h = hit_capsule(ro, rd, ph, sub3(ph, mul3(hx, 0.140f)), 0.036f, hi->t, &ntmp);
        if (th_h < hi->t) {
            hi->t = th_h; hi->n = ntmp;
            hi->albedo = f3(0.055f, 0.060f, 0.070f);
            hi->metal = 0.25f; hi->rough = 0.44f;
            if (shadow_only) return;
        }
        return;
    }

    // 1. Exact real CAD sub-assemblies for all 12 plates (BVHs 0..3)
    for (int p = 0; p < 12; ++p) {
        float3s pp = f3(P[p*3], P[p*3+1], P[p*3+2]);
        const float* qp = Q + p * 4;
        int bvh_i = (p == 0) ? 0 : ((p == 11) ? 3 : ((p & 1) ? 2 : 1));
        float3s bsc = pp;
        float bsr = 0.105f;
        if (p == 0) {
            bsc = add3(pp, qrot(qp, f3(0.040f, 0.0f, 0.0f)));
            bsr = 0.145f;
        } else if (p == 11) {
            bsc = add3(pp, qrot(qp, f3(-0.065f, 0.0f, -0.015f)));
            bsr = 0.215f;
        }
        trace_bvh_instance(bvh_i, ro, rd, pp, qp, bsc, bsr, bvh_nodes, bvh_tris, bvh_node_offs, bvh_tri_offs, hi);
    }

    // 2. Exact GPUCore-solved smooth-normal elastica 8-strip black-oxide 65Mn steel ribbons (bins 0..15)
    for (int s = 0; s < 6; ++s) {
        int pa_i = 2 * s, pb_i = 2 * s + 1;
        float3s pa = f3(P[pa_i*3], P[pa_i*3+1], P[pa_i*3+2]);
        float3s pb = f3(P[pb_i*3], P[pb_i*3+1], P[pb_i*3+2]);
        float3s seg_mid = mul3(add3(pa, pb), 0.5f);
        if (!hit_bsphere(ro, rd, seg_mid, 0.118f, hi->t)) continue;

        float qm[4];
        quat_mid(Q + pa_i*4, Q + pb_i*4, qm);

        // Real CAD wheel hubs (LOD 0 only)
        if (simplify_lod == 0) {
            float3s wl_p = add3(seg_mid, qrot(qm, f3(0.0005f, +0.026557f, -0.066728f)));
            float3s wr_p = add3(seg_mid, qrot(qm, f3(0.0005f, -0.028404f, -0.065962f)));
            trace_bvh_instance(4, ro, rd, wl_p, qm, wl_p, 0.085f, bvh_nodes, bvh_tris, bvh_node_offs, bvh_tri_offs, hi);
            trace_bvh_instance(5, ro, rd, wr_p, qm, wr_p, 0.085f, bvh_nodes, bvh_tris, bvh_node_offs, bvh_tri_offs, hi);

            float3s ey_a = qrot(Q + pa_i*4, f3(0.0f, 1.0f, 0.0f));
            float3s ey_b = qrot(Q + pb_i*4, f3(0.0f, 1.0f, 0.0f));
            for (int side = -1; side <= 1; side += 2) {
                float3s t_a = add3(pa, mul3(ey_a, (float)side * 0.022f));
                float3s t_b = add3(pb, mul3(ey_b, (float)side * 0.022f));
                float tt = hit_capsule(ro, rd, t_a, t_b, 0.0014f, hi->t, &ntmp);
                if (tt < hi->t) {
                    hi->t = tt; hi->n = ntmp;
                    hi->albedo = f3(0.72f, 0.76f, 0.82f);
                    hi->metal = 0.42f; hi->rough = 0.36f;
                    hi->mat_id = 5;
                }
            }
        }

        // Closest elastica bin by axial gap, scaled smoothly along local X for exact zero-gap plate clamp fit
        float gap = fmaxf(len3(sub3(pb, pa)), 0.028f);
        int best_b = 0;
        float best_d = fabsf(gap_bins[0] - gap);
        for (int bi = 1; bi < 16; ++bi) {
            float d = fabsf(gap_bins[bi] - gap);
            if (d < best_d) { best_d = d; best_b = bi; }
        }
        float sx = gap_bins[best_b] / gap;
        float3s ro_l = qrot_inv(qm, sub3(ro, seg_mid));
        float3s rd_l = qrot_inv(qm, rd);
        ro_l.x *= sx;
        rd_l.x *= sx;

        BvhHitUv bh = bvh_trace_ray_uv(
            ro_l.x, ro_l.y, ro_l.z, rd_l.x, rd_l.y, rd_l.z,
            1e-4f, hi->t,
            ex_nodes + ex_node_offs[best_b] * 2,
            ex_tris + ex_tri_offs[best_b] * 3,
            1
        );
        if (bh.hit && bh.t < hi->t) {
            hi->t = bh.t;
            float3s ns = eval_smooth_nrm(ex_tri_nrms, ex_tri_offs[best_b] + bh.bvh_ti, bh.u, bh.v);
            if (dot3(ns, rd_l) > 0.0f) ns = mul3(ns, -1.0f);
            ns = norm3(f3(ns.x * sx, ns.y, ns.z));
            hi->n = qrot(qm, ns);
            // Oil-tempered black-oxide 65Mn spring steel matching PPT Slide 4
            hi->albedo = f3(0.036f, 0.042f, 0.052f);
            hi->metal = 0.84f;
            hi->rough = 0.19f;
            hi->mat_id = 99;
        }
    }
}

__device__ __noinline__ void traverse_dda(
    float3s ro, float3s rd, float t_ground,
    float grid_ox, float grid_oy, float cell_x, float cell_y,
    const float* __restrict__ pos_all,
    const float* __restrict__ quat_all,
    const float* __restrict__ aabb_all,
    const int4* __restrict__ bvh_nodes,
    const int4* __restrict__ bvh_tris,
    const int* __restrict__ bvh_node_offs,
    const int* __restrict__ bvh_tri_offs,
    const int4* __restrict__ ex_nodes,
    const int4* __restrict__ ex_tris,
    const int* __restrict__ ex_node_offs,
    const int* __restrict__ ex_tri_offs,
    const float* __restrict__ ex_tri_nrms,
    const float* __restrict__ gap_bins,
    const int* __restrict__ bay_scenario,
    HitInfo* hi,
    int shadow_only,
    int max_steps
) {
    float tmin = 1e-4f;
    float tmax = fminf(hi->t, t_ground);
    if (fabsf(rd.z) > 1e-7f) {
        float tz0 = (0.62f - ro.z) / rd.z;
        float tz1 = (-0.05f - ro.z) / rd.z;
        tmin = fmaxf(tmin, fminf(tz0, tz1));
        tmax = fminf(tmax, fmaxf(tz0, tz1));
    } else if (ro.z < -0.05f || ro.z > 0.62f) {
        return;
    }
    if (tmin > tmax) return;

    float wx_min = grid_ox, wx_max = grid_ox + 64.0f * cell_x;
    float wy_min = grid_oy, wy_max = grid_oy + 64.0f * cell_y;
    float3s inv_d = f3(
        (fabsf(rd.x) > 1e-7f) ? (1.0f / rd.x) : 1e20f,
        (fabsf(rd.y) > 1e-7f) ? (1.0f / rd.y) : 1e20f,
        (fabsf(rd.z) > 1e-7f) ? (1.0f / rd.z) : 1e20f
    );
    if (rd.x != 0.0f) {
        float tx0 = (wx_min - ro.x) * inv_d.x, tx1 = (wx_max - ro.x) * inv_d.x;
        tmin = fmaxf(tmin, fminf(tx0, tx1));
        tmax = fminf(tmax, fmaxf(tx0, tx1));
    } else if (ro.x < wx_min || ro.x > wx_max) return;
    if (rd.y != 0.0f) {
        float ty0 = (wy_min - ro.y) * inv_d.y, ty1 = (wy_max - ro.y) * inv_d.y;
        tmin = fmaxf(tmin, fminf(ty0, ty1));
        tmax = fminf(tmax, fmaxf(ty0, ty1));
    } else if (ro.y < wy_min || ro.y > wy_max) return;
    if (tmin > tmax) return;

    float3s p_in = add3(ro, mul3(rd, tmin + 1e-4f));
    int ix = (int)floorf((p_in.x - grid_ox) / cell_x);
    int iy = (int)floorf((p_in.y - grid_oy) / cell_y);
    if (ix < 0) ix = 0; if (ix > 63) ix = 63;
    if (iy < 0) iy = 0; if (iy > 63) iy = 63;

    int step_x = (rd.x >= 0.0f) ? 1 : -1;
    int step_y = (rd.y >= 0.0f) ? 1 : -1;
    float next_x = grid_ox + (float)(ix + (step_x > 0 ? 1 : 0)) * cell_x;
    float next_y = grid_oy + (float)(iy + (step_y > 0 ? 1 : 0)) * cell_y;
    float t_max_x = (fabsf(rd.x) > 1e-7f) ? (next_x - ro.x) * inv_d.x : 1e20f;
    float t_max_y = (fabsf(rd.y) > 1e-7f) ? (next_y - ro.y) * inv_d.y : 1e20f;
    float t_dx = (fabsf(rd.x) > 1e-7f) ? fabsf(cell_x * inv_d.x) : 1e20f;
    float t_dy = (fabsf(rd.y) > 1e-7f) ? fabsf(cell_y * inv_d.y) : 1e20f;

    float t_cur = tmin;
    for (int st = 0; st < max_steps; ++st) {
        if (ix >= 0 && ix < 64 && iy >= 0 && iy < 64) {
            int rid = iy * 64 + ix;
            int sc = bay_scenario[rid];
            float sx = grid_ox + ((float)ix + 0.5f) * cell_x;
            float sy = grid_oy + ((float)iy + 0.5f) * cell_y;
            int lod = shadow_only ? 2 : ((t_cur >= 44.0f) ? 2 : ((t_cur >= 20.0f) ? 1 : 0));
            trace_robot_bay(
                rid, ix, iy, sx, sy, sc, ro, rd, inv_d,
                pos_all, quat_all, aabb_all,
                bvh_nodes, bvh_tris, bvh_node_offs, bvh_tri_offs,
                ex_nodes, ex_tris, ex_node_offs, ex_tri_offs, ex_tri_nrms, gap_bins,
                hi, shadow_only, lod, t_cur
            );
            if (shadow_only && hi->t < tmax) return;
        }
        float t_next = fminf(t_max_x, t_max_y);
        if (hi->t < t_next || t_next > tmax) break;
        t_cur = t_next;
        if (t_max_x < t_max_y) { t_max_x += t_dx; ix += step_x; }
        else { t_max_y += t_dy; iy += step_y; }
        if (ix < 0 || ix >= 64 || iy < 0 || iy >= 64) break;
    }
}

__device__ __noinline__ int trace_glass_dda(
    float3s ro, float3s rd, float t_opaque,
    float grid_ox, float grid_oy, float cell_x, float cell_y,
    const int4* __restrict__ ex_nodes,
    const int4* __restrict__ ex_tris,
    const int* __restrict__ ex_node_offs,
    const int* __restrict__ ex_tri_offs,
    const float* __restrict__ ex_tri_nrms,
    const int* __restrict__ bay_scenario,
    float* out_t, float3s* out_n
) {
    float tmin = 1e-4f, tmax = fminf(t_opaque, 130.0f);
    if (fabsf(rd.z) > 1e-7f) {
        float tz0 = (0.34f - ro.z) / rd.z;
        float tz1 = (0.00f - ro.z) / rd.z;
        tmin = fmaxf(tmin, fminf(tz0, tz1));
        tmax = fminf(tmax, fmaxf(tz0, tz1));
    } else if (ro.z < 0.0f || ro.z > 0.34f) return 0;
    if (tmin > tmax) return 0;

    float wx_min = grid_ox, wx_max = grid_ox + 64.0f * cell_x;
    float wy_min = grid_oy, wy_max = grid_oy + 64.0f * cell_y;
    float3s inv_d = f3(
        (fabsf(rd.x) > 1e-7f) ? (1.0f / rd.x) : 1e20f,
        (fabsf(rd.y) > 1e-7f) ? (1.0f / rd.y) : 1e20f,
        (fabsf(rd.z) > 1e-7f) ? (1.0f / rd.z) : 1e20f
    );
    if (rd.x != 0.0f) {
        float tx0 = (wx_min - ro.x) * inv_d.x, tx1 = (wx_max - ro.x) * inv_d.x;
        tmin = fmaxf(tmin, fminf(tx0, tx1)); tmax = fminf(tmax, fmaxf(tx0, tx1));
    } else if (ro.x < wx_min || ro.x > wx_max) return 0;
    if (rd.y != 0.0f) {
        float ty0 = (wy_min - ro.y) * inv_d.y, ty1 = (wy_max - ro.y) * inv_d.y;
        tmin = fmaxf(tmin, fminf(ty0, ty1)); tmax = fminf(tmax, fmaxf(ty0, ty1));
    } else if (ro.y < wy_min || ro.y > wy_max) return 0;
    if (tmin > tmax) return 0;

    float3s p_in = add3(ro, mul3(rd, tmin + 1e-4f));
    int ix = (int)floorf((p_in.x - grid_ox) / cell_x);
    int iy = (int)floorf((p_in.y - grid_oy) / cell_y);
    if (ix < 0) ix = 0; if (ix > 63) ix = 63;
    if (iy < 0) iy = 0; if (iy > 63) iy = 63;

    // Early single-bay non-pipe skip
    float3s p_out = add3(ro, mul3(rd, fmaxf(tmin, tmax - 1e-4f)));
    int ix1 = (int)floorf((p_out.x - grid_ox) / cell_x);
    int iy1 = (int)floorf((p_out.y - grid_oy) / cell_y);
    if (ix1 < 0) ix1 = 0; if (ix1 > 63) ix1 = 63;
    if (iy1 < 0) iy1 = 0; if (iy1 > 63) iy1 = 63;
    if (ix == ix1 && iy == iy1) {
        int sc0 = bay_scenario[iy * 64 + ix];
        if (sc0 < 5 || sc0 > 8) return 0;
    }

    int step_x = (rd.x >= 0.0f) ? 1 : -1;
    int step_y = (rd.y >= 0.0f) ? 1 : -1;
    float next_x = grid_ox + (float)(ix + (step_x > 0 ? 1 : 0)) * cell_x;
    float next_y = grid_oy + (float)(iy + (step_y > 0 ? 1 : 0)) * cell_y;
    float t_max_x = (fabsf(rd.x) > 1e-7f) ? (next_x - ro.x) * inv_d.x : 1e20f;
    float t_max_y = (fabsf(rd.y) > 1e-7f) ? (next_y - ro.y) * inv_d.y : 1e20f;
    float t_dx = (fabsf(rd.x) > 1e-7f) ? fabsf(cell_x * inv_d.x) : 1e20f;
    float t_dy = (fabsf(rd.y) > 1e-7f) ? fabsf(cell_y * inv_d.y) : 1e20f;

    float best_t = tmax;
    int hit = 0;
    float3s best_n = f3(0.0f, 0.0f, 1.0f);
    for (int st = 0; st < 48; ++st) {
        if (ix >= 0 && ix < 64 && iy >= 0 && iy < 64) {
            int rid = iy * 64 + ix;
            int sc = bay_scenario[rid];
            if (sc >= 5 && sc <= 8) {
                int pv = pipe_variant(sc, ix, iy);
                int g_idx = 16 + pv;
                float sx = grid_ox + ((float)ix + 0.5f) * cell_x;
                float sy = grid_oy + ((float)iy + 0.5f) * cell_y;
                float p_ymax = (pv == 0 || pv == 4) ? 0.22f : 0.98f;
                if (hit_aabb(ro, inv_d, sx - 1.60f, sx + 0.52f, sy - 0.22f, sy + p_ymax, 0.0f, 0.34f, best_t)) {
                    float3s ro_l = f3(ro.x - sx, ro.y - sy, ro.z);
                    BvhHitUv bh = bvh_trace_ray_uv(
                        ro_l.x, ro_l.y, ro_l.z, rd.x, rd.y, rd.z,
                        1e-4f, best_t,
                        ex_nodes + ex_node_offs[g_idx] * 2,
                        ex_tris + ex_tri_offs[g_idx] * 3,
                        1
                    );
                    if (bh.hit && bh.t < best_t) {
                        best_t = bh.t;
                        hit = 1;
                        int t_off = ex_tri_offs[g_idx] + bh.bvh_ti;
                        float3s ns;
                        if (pv == 3) {
                            const int4 t1 = ex_tris[t_off * 3 + 1];
                            const int4 t2 = ex_tris[t_off * 3 + 2];
                            ns = norm3(cross3(
                                f3(__int_as_float(t1.x), __int_as_float(t1.y), __int_as_float(t1.z)),
                                f3(__int_as_float(t2.x), __int_as_float(t2.y), __int_as_float(t2.z))
                            ));
                        } else {
                            ns = eval_smooth_nrm(ex_tri_nrms, t_off, bh.u, bh.v);
                        }
                        if (dot3(ns, rd) > 0.0f) ns = mul3(ns, -1.0f);
                        best_n = ns;
                    }
                }
            }
        }
        float t_next = fminf(t_max_x, t_max_y);
        if (best_t < t_next || t_next > tmax) break;
        if (t_max_x < t_max_y) { t_max_x += t_dx; ix += step_x; }
        else { t_max_y += t_dy; iy += step_y; }
        if (ix < 0 || ix >= 64 || iy < 0 || iy >= 64) break;
    }
    if (hit) { *out_t = best_t; *out_n = best_n; }
    return hit;
}

__device__ __forceinline__ float ign(int px, int py, int s_idx) {
    float x = (float)px + 5.588238f * (float)s_idx;
    float y = (float)py + 5.588238f * (float)(s_idx & 1);
    float v = 0.06711056f * x + 0.00583715f * y;
    float f = 52.9829189f * (v - floorf(v));
    return f - floorf(f);
}

__device__ __forceinline__ float hash21(float x, float y) {
    float h = sinf(x * 127.1f + y * 311.7f) * 43758.5453123f;
    return h - floorf(h);
}

__device__ __forceinline__ float3s eval_sky(float3s rd, float3s sun_d) {
    float z = fmaxf(rd.z, 0.0f);
    float h_t = powf(clampf(1.0f - z, 0.0f, 1.0f), 3.2f);
    float3s col = add3(mul3(f3(0.19f, 0.44f, 0.86f), 1.0f - h_t), mul3(f3(0.84f, 0.87f, 0.91f), h_t));
    // Warm Mie sun aureole + solar disc glow
    float mu = fmaxf(dot3(rd, sun_d), 0.0f);
    col = add3(col, mul3(f3(0.28f, 0.20f, 0.10f), powf(mu, 8.0f)));
    col = add3(col, mul3(f3(1.20f, 0.95f, 0.65f), powf(mu, 96.0f)));
    // Soft high-altitude wispy stratocumulus clouds
    if (rd.z > 0.04f) {
        float inv_z = 1.0f / (rd.z + 0.14f);
        float cu = rd.x * inv_z * 1.15f;
        float cv = rd.y * inv_z * 1.15f;
        float f1 = sinf(cu * 1.3f + 0.6f * cosf(cv * 1.1f)) * cosf(cv * 1.4f - 0.5f * sinf(cu * 0.9f));
        float f2 = sinf(cu * 2.9f - cv * 2.1f + 1.4f) * cosf(cv * 3.1f + cu * 1.8f);
        float f3_n = sinf(cu * 6.2f + cv * 4.7f) * 0.5f;
        float dens = clampf(0.42f * f1 + 0.30f * f2 + 0.14f * f3_n + 0.12f, 0.0f, 1.0f);
        float cloud = smoothstepf(0.32f, 0.88f, dens) * smoothstepf(0.04f, 0.26f, rd.z) * 0.58f;
        float3s c_col = add3(f3(0.86f, 0.89f, 0.94f), mul3(f3(0.24f, 0.18f, 0.10f), powf(mu, 4.0f)));
        col = add3(mul3(col, 1.0f - cloud), mul3(c_col, cloud));
    }
    return col;
}

__device__ __forceinline__ float3s bay_bounce_color(int sc) {
    switch (sc) {
        case 0: return f3(0.70f, 0.52f, 0.28f); // Sand bounce
        case 1: return f3(0.26f, 0.19f, 0.12f); // Loam bounce
        case 2: return f3(0.44f, 0.40f, 0.35f); // Gravel bounce
        case 3: return f3(0.18f, 0.30f, 0.11f); // Grass bounce
        case 4: return f3(0.16f, 0.15f, 0.14f); // Mud bounce
        default: return f3(0.46f, 0.48f, 0.52f); // Concrete bounce
    }
}

__device__ __forceinline__ float biome_uv_freq(int biome) {
    switch (biome) {
        case 0: return 1.15f; // Sand
        case 1: return 1.35f; // Loam
        case 2: return 2.30f; // River Gravel
        case 3: return 1.50f; // Wild Grass
        case 4: return 1.05f; // Wet Mud
        default: return 0.85f;// Weathered Concrete Pad
    }
}

__device__ void sample_biome_pbr(
    int biome, float wx, float wy, float nrm_fade,
    const float* __restrict__ tex_alb_rgh,
    const float* __restrict__ tex_nrm,
    float3s* out_alb, float* out_rgh, float3s* out_tn
) {
    const int TS = 1024;
    const int TM = TS - 1;
    float freq = biome_uv_freq(biome);
    float u = wx * freq; u = (u - floorf(u)) * (float)TS;
    float v = wy * freq; v = (v - floorf(v)) * (float)TS;
    int x0 = ((int)floorf(u)) & TM, y0 = ((int)floorf(v)) & TM;
    int x1 = (x0 + 1) & TM, y1 = (y0 + 1) & TM;
    float fx = u - floorf(u), fy = v - floorf(v);
    int base_ar = biome * TS * TS * 4;
    const float* a00 = tex_alb_rgh + base_ar + (y0 * TS + x0) * 4;
    const float* a10 = tex_alb_rgh + base_ar + (y0 * TS + x1) * 4;
    const float* a01 = tex_alb_rgh + base_ar + (y1 * TS + x0) * 4;
    const float* a11 = tex_alb_rgh + base_ar + (y1 * TS + x1) * 4;
    float w00 = (1.0f - fx) * (1.0f - fy), w10 = fx * (1.0f - fy), w01 = (1.0f - fx) * fy, w11 = fx * fy;
    float3s alb0 = f3(a00[0]*w00 + a10[0]*w10 + a01[0]*w01 + a11[0]*w11,
                      a00[1]*w00 + a10[1]*w10 + a01[1]*w01 + a11[1]*w11,
                      a00[2]*w00 + a10[2]*w10 + a01[2]*w01 + a11[2]*w11);
    float rgh0 = a00[3]*w00 + a10[3]*w10 + a01[3]*w01 + a11[3]*w11;

    // Full bilinear filtering on rotated macro octave (zero nearest-neighbor blockiness in 4K)
    float f2 = freq * 0.27f;
    float u2 = (wx * 0.80f - wy * 0.60f) * f2; u2 = (u2 - floorf(u2)) * (float)TS;
    float v2 = (wx * 0.60f + wy * 0.80f) * f2; v2 = (v2 - floorf(v2)) * (float)TS;
    int mx0 = ((int)floorf(u2)) & TM, my0 = ((int)floorf(v2)) & TM;
    int mx1 = (mx0 + 1) & TM, my1 = (my0 + 1) & TM;
    float mfx = u2 - floorf(u2), mfy = v2 - floorf(v2);
    float mw00 = (1.0f - mfx) * (1.0f - mfy), mw10 = mfx * (1.0f - mfy), mw01 = (1.0f - mfx) * mfy, mw11 = mfx * mfy;
    const float* m00 = tex_alb_rgh + base_ar + (my0 * TS + mx0) * 4;
    const float* m10 = tex_alb_rgh + base_ar + (my0 * TS + mx1) * 4;
    const float* m01 = tex_alb_rgh + base_ar + (my1 * TS + mx0) * 4;
    const float* m11 = tex_alb_rgh + base_ar + (my1 * TS + mx1) * 4;
    float3s am = f3(m00[0]*mw00 + m10[0]*mw10 + m01[0]*mw01 + m11[0]*mw11,
                    m00[1]*mw00 + m10[1]*mw10 + m01[1]*mw01 + m11[1]*mw11,
                    m00[2]*mw00 + m10[2]*mw10 + m01[2]*mw01 + m11[2]*mw11);
    float rm = m00[3]*mw00 + m10[3]*mw10 + m01[3]*mw01 + m11[3]*mw11;
    *out_alb = f3(alb0.x * 0.65f + am.x * 0.35f, alb0.y * 0.65f + am.y * 0.35f, alb0.z * 0.65f + am.z * 0.35f);
    *out_rgh = rgh0 * 0.72f + rm * 0.28f;

    int base_n = biome * TS * TS * 3;
    const float* n00 = tex_nrm + base_n + (y0 * TS + x0) * 3;
    const float* n10 = tex_nrm + base_n + (y0 * TS + x1) * 3;
    const float* n01 = tex_nrm + base_n + (y1 * TS + x0) * 3;
    const float* n11 = tex_nrm + base_n + (y1 * TS + x1) * 3;
    float nx = (n00[0]*w00 + n10[0]*w10 + n01[0]*w01 + n11[0]*w11) * nrm_fade;
    float ny = (n00[1]*w00 + n10[1]*w10 + n01[1]*w01 + n11[1]*w11) * nrm_fade;
    float nz = (n00[2]*w00 + n10[2]*w10 + n01[2]*w01 + n11[2]*w11) * nrm_fade + (1.0f - nrm_fade);
    *out_tn = norm3(f3(nx, ny, nz));
}

__device__ __forceinline__ float3s eval_ggx_pbr(
    float3s albedo, float metal, float rough, float3s n_raw, float3s v, float3s sun_d,
    float sun_sh, float ao, float3s bounce_col
) {
    float3s n = norm3(n_raw);
    float ndv = fmaxf(dot3(n, v), 1e-4f);
    float ndl = fmaxf(dot3(n, sun_d), 0.0f);
    float3s h = norm3(add3(sun_d, v));
    float ndh = fmaxf(dot3(n, h), 0.0f);
    float vdh = fmaxf(dot3(v, h), 0.0f);
    float r = clampf(rough, 0.045f, 1.0f);
    float a = r * r, a2 = a * a;
    float denom = ndh * ndh * (a2 - 1.0f) + 1.0f;
    float D = a2 / fmaxf(3.14159265f * denom * denom, 1e-6f);
    float k = ((r + 1.0f) * (r + 1.0f)) * 0.125f;
    float G = (ndv / (ndv * (1.0f - k) + k)) * (ndl / (ndl * (1.0f - k) + k));
    float3s f0 = add3(mul3(f3(0.04f, 0.04f, 0.04f), 1.0f - metal), mul3(albedo, metal));
    float f_s = powf(1.0f - vdh, 5.0f);
    float3s F = add3(f0, mul3(sub3(f3(1.0f, 1.0f, 1.0f), f0), f_s));
    float3s spec_brdf = mul3(F, (D * G) / fmaxf(4.0f * ndv * ndl, 1e-4f));
    float3s kd = mul3(sub3(f3(1.0f, 1.0f, 1.0f), F), 1.0f - metal);
    float3s sun_rad = mul3(f3(1.00f, 0.90f, 0.72f), 3.10f * ndl * sun_sh);
    float3s direct = f3((kd.x * albedo.x * 0.3183099f + spec_brdf.x) * sun_rad.x,
                        (kd.y * albedo.y * 0.3183099f + spec_brdf.y) * sun_rad.y,
                        (kd.z * albedo.z * 0.3183099f + spec_brdf.z) * sun_rad.z);
    float hemi = 0.5f + 0.5f * n.z;
    float3s amb_irr = mul3(add3(mul3(f3(0.42f, 0.60f, 0.88f), 0.58f * hemi),
                                mul3(bounce_col, 0.42f * (1.0f - hemi))), ao);
    float3s amb_diff = f3(albedo.x * (1.0f - metal) * amb_irr.x,
                          albedo.y * (1.0f - metal) * amb_irr.y,
                          albedo.z * (1.0f - metal) * amb_irr.z);
    float3s r_dir = sub3(mul3(n, 2.0f * dot3(n, v)), v);
    float3s sky_refl = (r_dir.z >= 0.0f) ? eval_sky(r_dir, sun_d) : mul3(bounce_col, 0.50f);
    float f_v = powf(1.0f - ndv, 5.0f);
    float3s F_ibl = add3(f0, mul3(sub3(f3(1.0f, 1.0f, 1.0f), f0), f_v * (1.0f - 0.55f * r)));
    float rf = (1.0f - 0.68f * r) * (0.45f + 0.55f * ao);
    float3s ibl_spec = f3(sky_refl.x * F_ibl.x * rf, sky_refl.y * F_ibl.y * rf, sky_refl.z * F_ibl.z * rf);
    return add3(add3(direct, amb_diff), ibl_spec);
}

__device__ __noinline__ float3s shade_terrain_surface(
    float3s gp, float t_ground, float3s rd, float3s sun_d, float3s sun_j, float3s sky_fog,
    float grid_ox, float grid_oy, float cell_x, float cell_y,
    const float* __restrict__ pos_all,
    const float* __restrict__ quat_all,
    const float* __restrict__ aabb_all,
    const int4* __restrict__ bvh_nodes,
    const int4* __restrict__ bvh_tris,
    const int* __restrict__ bvh_node_offs,
    const int* __restrict__ bvh_tri_offs,
    const int4* __restrict__ ex_nodes,
    const int4* __restrict__ ex_tris,
    const int* __restrict__ ex_node_offs,
    const int* __restrict__ ex_tri_offs,
    const float* __restrict__ ex_tri_nrms,
    const float* __restrict__ gap_bins,
    const int* __restrict__ bay_scenario,
    const float* __restrict__ tex_alb_rgh,
    const float* __restrict__ tex_nrm
) {
    int bix = (int)floorf((gp.x - grid_ox) / cell_x);
    int biy = (int)floorf((gp.y - grid_oy) / cell_y);
    float3s alb = f3(0.46f, 0.48f, 0.51f);
    float rgh = 0.80f;
    float metal_g = 0.0f;
    float3s tn = f3(0.0f, 0.0f, 1.0f);
    float3s bounce_c = f3(0.46f, 0.48f, 0.52f);
    float ao = 1.0f, sh = 1.0f;

    if (bix >= 0 && bix < 64 && biy >= 0 && biy < 64) {
        int rid = biy * 64 + bix;
        int sc = bay_scenario[rid];
        bounce_c = bay_bounce_color(sc);
        float lx = gp.x - (grid_ox + (float)bix * cell_x);
        float ly = gp.y - (grid_oy + (float)biy * cell_y);
        float lx_c = lx - 0.5f * cell_x;
        float ly_c = ly - 0.5f * cell_y;
        float edge_raw = fminf(fminf(lx, cell_x - lx), fminf(ly, cell_y - ly));
        float edge_jit = 0.011f * sinf(gp.x * 7.3f + gp.y * 5.1f) + 0.005f * cosf(gp.x * 19.0f - gp.y * 17.0f);
        float edge_d = edge_raw + ((sc < 5) ? edge_jit : 0.0f);
        float nrm_fade = expf(-t_ground * 0.016f);

        if (sc >= 5) {
            // Weathered outdoor poured-concrete lab pad (1024x1024 PBR) + chamfered 0.5 m joints
            sample_biome_pbr(5, gp.x, gp.y, nrm_fade, tex_alb_rgh, tex_nrm, &alb, &rgh, &tn);
            float jx = gp.x * 2.0f - floorf(gp.x * 2.0f + 0.5f);
            float jy = gp.y * 2.0f - floorf(gp.y * 2.0f + 0.5f);
            float j_d = fminf(fabsf(jx), fabsf(jy));
            float joint = 1.0f - smoothstepf(0.004f, 0.022f, j_d);
            float g_fade = expf(-t_ground * 0.016f);
            alb = mul3(alb, 1.0f - 0.24f * joint * g_fade);
            rgh = clampf(rgh + 0.08f * joint * g_fade, 0.62f, 0.94f);
            if (joint > 0.05f) {
                float sgn_j = (fabsf(jx) < fabsf(jy)) ? ((jx >= 0.0f) ? 1.0f : -1.0f) : ((jy >= 0.0f) ? 1.0f : -1.0f);
                float j_slp = sgn_j * joint * 0.22f * g_fade;
                if (fabsf(jx) < fabsf(jy)) tn = norm3(f3(tn.x + j_slp, tn.y, tn.z));
                else tn = norm3(f3(tn.x, tn.y + j_slp, tn.z));
            }
            float curb_f = expf(-t_ground * 0.022f);
            if (edge_raw < 0.016f) {
                float cb = smoothstepf(0.016f, 0.004f, edge_raw) * curb_f;
                alb = add3(mul3(alb, 1.0f - cb), mul3(f3(0.24f, 0.26f, 0.29f), cb));
                metal_g = 0.36f * cb;
                rgh = rgh * (1.0f - cb) + 0.44f * cb;
            }
        } else {
            sample_biome_pbr(sc, gp.x, gp.y, nrm_fade, tex_alb_rgh, tex_nrm, &alb, &rgh, &tn);
            float mac = 0.88f + 0.22f * (0.5f + 0.5f * sinf(gp.x * 0.18f + 0.9f * cosf(gp.y * 0.22f)));
            alb = mul3(alb, mac);

            if (sc == 0) {
                // Golden desert sand + organic asymmetric wind ripples + quartz crystal micro-glints
                alb = mul3(alb, 0.87f);
                float rip_phase = gp.x * 50.0f + 2.6f * sinf(gp.y * 2.8f + 0.7f * cosf(gp.x * 1.6f)) + 1.4f * sinf(gp.x * 3.7f - gp.y * 3.1f);
                float rip_mod = 0.68f + 0.32f * sinf(gp.y * 3.9f + gp.x * 2.3f);
                float rip_s = sinf(rip_phase) * rip_mod;
                float rip_c = cosf(rip_phase) * rip_mod;
                float rip_x = (rip_c + 0.42f * cosf(2.0f * rip_phase) * rip_mod) * 0.135f * nrm_fade;
                float rip_y = rip_c * (7.28f * cosf(gp.y * 2.8f) - 4.34f * cosf(gp.x * 3.7f - gp.y * 3.1f)) * 0.0030f * nrm_fade;
                alb = mul3(alb, 0.962f + 0.048f * rip_s * nrm_fade);
                tn = norm3(f3(tn.x + rip_x, tn.y + rip_y, tn.z));
                rgh = clampf(rgh + 0.020f * rip_s, 0.72f, 0.96f);
                if (t_ground < 25.0f) {
                    float gl = hash21(floorf(gp.x * 420.0f), floorf(gp.y * 420.0f));
                    if (gl > 0.991f) {
                        rgh = 0.18f;
                        alb = mul3(alb, 1.12f);
                    }
                }
            } else if (sc == 2) {
                float sub_f = 1.0f - smoothstepf(19.0f, 26.0f, t_ground);
                alb = mul3(alb, 1.0f - 0.24f * sub_f);
            } else if (sc == 3) {
                float close_g = 1.0f - smoothstepf(20.0f, 28.0f, t_ground);
                float humus_m = 0.76f + 0.38f * (0.5f + 0.5f * sinf(gp.x * 3.7f + cosf(gp.y * 4.3f)));
                float3s humus = mul3(f3(0.038f, 0.052f, 0.022f), humus_m);
                alb = add3(mul3(alb, 1.0f - 0.86f * close_g), mul3(humus, 0.86f * close_g));
                rgh = rgh * (1.0f - 0.5f * close_g) + 0.92f * (0.5f * close_g);
            } else if (sc == 4) {
                // Mirror-glossy standing puddles reflecting physical sky & clouds
                if (rgh < 0.28f) {
                    rgh = 0.045f;
                    alb = mul3(alb, 0.76f);
                }
            }
        }

        // Contact AO, sculpted normal-mapped twin wheel ruts & prop floor AO (AABB-culled)
        const float* ab = aabb_all + rid * 4;
        float rut_pad_x = (sc == 0 || sc == 1 || sc == 4) ? 1.20f : 0.28f;
        if (gp.x >= ab[0] - 0.28f && gp.x <= ab[1] + rut_pad_x &&
            gp.y >= ab[2] - 0.28f && gp.y <= ab[3] + 0.28f) {
            const float* P = pos_all + rid * 36;
            float min_d2 = 1e6f, com_x = 0.0f, com_y = 0.0f;
            for (int p = 0; p < 12; ++p) {
                float px_i = P[p*3], py_i = P[p*3+1];
                com_x += px_i; com_y += py_i;
                float dx = gp.x - px_i, dy = gp.y - py_i;
                float d2 = dx*dx + dy*dy;
                if (d2 < min_d2) min_d2 = d2;
            }
            com_x *= (1.0f / 12.0f); com_y *= (1.0f / 12.0f);
            ao = 1.0f - 0.56f * expf(-min_d2 / 0.015f);

            if ((sc == 0 || sc == 1 || sc == 4) && gp.x > com_x - 0.25f && gp.x < com_x + 1.15f) {
                float dy_abs = fabsf(gp.y - com_y);
                float sgn_y = (gp.y >= com_y) ? 1.0f : -1.0f;
                float d_tr = (dy_abs - 0.030f) / 0.021f;
                float d_bm = (dy_abs - 0.060f) / 0.017f;
                float track = expf(-d_tr * d_tr);
                float berm = expf(-d_bm * d_bm);
                float wake_x = 1.0f - smoothstepf(com_x + 0.16f, com_x + 1.15f, gp.x);
                float rut_k = (sc == 4) ? 0.28f : ((sc == 1) ? 0.25f : 0.22f);
                alb = mul3(alb, 1.0f - rut_k * track * wake_x + 0.045f * berm * wake_x);
                float rut_fade = expf(-t_ground * 0.020f);
                float d_slope = (2.0f * d_tr) * track * 0.36f - (2.0f * d_bm) * berm * 0.15f;
                tn = norm3(f3(tn.x, tn.y + d_slope * wake_x * sgn_y * rut_fade, tn.z));
                if (sc == 4) {
                    rgh = fmaxf(0.045f, rgh * (1.0f - 0.56f * track * wake_x));
                }
            }
        }

        if (sc == 9 && lx_c >= -1.35f && lx_c <= 1.20f && fabsf(ly_c) < 0.36f) {
            float z_deck = clampf((1.20f - lx_c) * 0.1227846f, 0.0f, 0.32f);
            ao *= 0.50f + 0.50f * smoothstepf(0.0f, 0.32f, z_deck);
        } else if (sc >= 5 && sc <= 8 && lx_c >= -1.55f && lx_c <= 0.48f && fabsf(ly_c) < 0.18f) {
            float d_wall = (fabsf(ly_c) - 0.132f) / 0.048f;
            float wall_sh = expf(-d_wall * d_wall);
            float center_ref = expf(-(ly_c * ly_c) / 0.005f);
            ao *= (1.0f - 0.14f * wall_sh) * (1.0f + 0.04f * center_ref);
        }

        // Organic earth-against-steel-curb retaining edge with recessed crevice AO
        if (sc < 5 && edge_d < 0.030f) {
            float curb_f = expf(-t_ground * 0.022f);
            float crev = smoothstepf(0.030f, 0.014f, edge_d) * curb_f;
            ao *= (1.0f - 0.28f * crev);
            if (edge_raw < 0.015f) {
                float cb = smoothstepf(0.015f, 0.004f, edge_raw) * curb_f;
                alb = add3(mul3(alb, 1.0f - cb), mul3(f3(0.24f, 0.26f, 0.29f), cb));
                metal_g = 0.36f * cb;
                rgh = rgh * (1.0f - cb) + 0.44f * cb;
            }
        }

        if (t_ground < 105.0f) {
            int in_sh = (sc >= 5) || (
                gp.x >= ab[0] - 0.25f && gp.x <= ab[1] + 0.85f &&
                gp.y >= ab[2] - 0.55f && gp.y <= ab[3] + 0.25f
            );
            if (in_sh) {
                HitInfo shi; shi.t = 3.0f; shi.mat_id = -1;
                float3s inv_sd = f3(1.0f / sun_j.x, 1.0f / sun_j.y, 1.0f / sun_j.z);
                trace_robot_bay(
                    rid, bix, biy,
                    grid_ox + ((float)bix + 0.5f) * cell_x,
                    grid_oy + ((float)biy + 0.5f) * cell_y,
                    sc, add3(gp, f3(0.0f, 0.0f, 0.004f)), sun_j, inv_sd,
                    pos_all, quat_all, aabb_all,
                    bvh_nodes, bvh_tris, bvh_node_offs, bvh_tri_offs,
                    ex_nodes, ex_tris, ex_node_offs, ex_tri_offs, ex_tri_nrms, gap_bins,
                    &shi, 1, 2, t_ground
                );
                if (shi.t < 2.95f) sh = 0.06f;
            }
        }
    } else {
        float gx_f = fabsf(gp.x * 0.25f - floorf(gp.x * 0.25f + 0.5f));
        float gy_f = fabsf(gp.y * 0.25f - floorf(gp.y * 0.25f + 0.5f));
        float seam = 1.0f - clampf(fminf(gx_f, gy_f) / 0.015f, 0.0f, 1.0f);
        float c_b = 0.54f - 0.07f * seam * expf(-t_ground * 0.012f);
        alb = f3(c_b, c_b + 0.012f, c_b + 0.028f);
    }

    float3s v = mul3(rd, -1.0f);
    float3s col = eval_ggx_pbr(alb, metal_g, rgh, tn, v, sun_d, sh, ao, bounce_c);
    float fog = 1.0f - expf(-powf(t_ground / 255.0f, 1.7f));
    return add3(mul3(col, 1.0f - fog), mul3(sky_fog, fog));
}

__device__ __forceinline__ float3s aces_srgb(float3s col) {
    float a = 2.51f, b = 0.03f, c = 2.43f, d = 0.59f, e = 0.14f;
    float rx = clampf((col.x * (a * col.x + b)) / (col.x * (c * col.x + d) + e), 0.0f, 1.0f);
    float gx = clampf((col.y * (a * col.y + b)) / (col.y * (c * col.y + d) + e), 0.0f, 1.0f);
    float bx = clampf((col.z * (a * col.z + b)) / (col.z * (c * col.z + d) + e), 0.0f, 1.0f);
    return f3(powf(rx, 1.0f / 2.2f), powf(gx, 1.0f / 2.2f), powf(bx, 1.0f / 2.2f));
}

extern "C" __global__ void render_4096_worms(
    unsigned char* __restrict__ out_rgb,
    unsigned char* __restrict__ out_nv12,
    int write_rgb,
    int W, int H,
    float ex, float ey, float ez,
    float rx, float ry, float rz,
    float ux, float uy, float uz,
    float fx, float fy, float fz,
    float tan_half_fov,
    float grid_ox, float grid_oy, float cell_x, float cell_y,
    const float* __restrict__ pos_all,
    const float* __restrict__ quat_all,
    const float* __restrict__ aabb_all,
    const int4* __restrict__ bvh_nodes,
    const int4* __restrict__ bvh_tris,
    const int* __restrict__ bvh_node_offs,
    const int* __restrict__ bvh_tri_offs,
    const float* __restrict__ tex_alb_rgh,
    const float* __restrict__ tex_nrm,
    const int4* __restrict__ ex_nodes,
    const int4* __restrict__ ex_tris,
    const int* __restrict__ ex_node_offs,
    const int* __restrict__ ex_tri_offs,
    const float* __restrict__ ex_tri_nrms,
    const float* __restrict__ gap_bins,
    const int* __restrict__ bay_scenario
) {
    __shared__ float sh_u[16][16];
    __shared__ float sh_v[16][16];

    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    bool valid = (px < W && py < H);
    float u_v = 128.0f, v_v = 128.0f;

    if (valid) {
        float3s ro = f3(ex, ey, ez);
        float3s right = f3(rx, ry, rz);
        float3s up = f3(ux, uy, uz);
        float3s fwd = f3(fx, fy, fz);
        float3s sun_d = norm3(f3(-0.74f, +0.44f, 0.51f));
        float3s sun_u = norm3(cross3(f3(0.0f, 0.0f, 1.0f), sun_d));
        float3s sun_v = cross3(sun_d, sun_u);
        float3s sky_fog = f3(0.84f, 0.87f, 0.91f);
        float aspect = (float)W / (float)H;

        float3s acc = f3(0.0f, 0.0f, 0.0f);
        const float ox_rg[2] = {0.25f, 0.75f};
        const float oy_rg[2] = {0.75f, 0.25f};

        for (int s_idx = 0; s_idx < 2; ++s_idx) {
            float ndc_x = (2.0f * (((float)px + ox_rg[s_idx]) / (float)W) - 1.0f) * aspect * tan_half_fov;
            float ndc_y = (1.0f - 2.0f * (((float)py + oy_rg[s_idx]) / (float)H)) * tan_half_fov;
            float3s rd = norm3(add3(fwd, add3(mul3(right, ndc_x), mul3(up, ndc_y))));

            float r_d = 0.024f * sqrtf(clampf(ign(px, py, s_idx), 0.0f, 1.0f));
            float a_d = 6.2831853f * ign(px + 17, py + 29, s_idx + 1);
            float3s sun_j = norm3(add3(sun_d, add3(mul3(sun_u, r_d * cosf(a_d)), mul3(sun_v, r_d * sinf(a_d)))));

            float t_ground = (rd.z < -1e-5f) ? (-ro.z / rd.z) : 1e6f;
            if (t_ground > 480.0f) t_ground = 1e6f;

            HitInfo hi;
            hi.t = t_ground;
            hi.n = f3(0.0f, 0.0f, 1.0f);
            hi.albedo = sky_fog;
            hi.metal = 0.0f;
            hi.rough = 0.78f;
            hi.mat_id = -1;

            traverse_dda(
                ro, rd, t_ground, grid_ox, grid_oy, cell_x, cell_y,
                pos_all, quat_all, aabb_all,
                bvh_nodes, bvh_tris, bvh_node_offs, bvh_tri_offs,
                ex_nodes, ex_tris, ex_node_offs, ex_tri_offs, ex_tri_nrms, gap_bins, bay_scenario,
                &hi, 0, 128
            );

            float3s col;
            if (hi.t >= 1e5f) {
                col = eval_sky(rd, sun_d);
            } else if (hi.t >= t_ground - 1e-4f) {
                float3s gp = add3(ro, mul3(rd, t_ground));
                col = shade_terrain_surface(
                    gp, t_ground, rd, sun_d, sun_j, sky_fog, grid_ox, grid_oy, cell_x, cell_y,
                    pos_all, quat_all, aabb_all,
                    bvh_nodes, bvh_tris, bvh_node_offs, bvh_tri_offs,
                    ex_nodes, ex_tris, ex_node_offs, ex_tri_offs, ex_tri_nrms, gap_bins, bay_scenario,
                    tex_alb_rgh, tex_nrm
                );
            } else {
                float3s hp = add3(ro, mul3(rd, hi.t));
                int bix = (int)floorf((hp.x - grid_ox) / cell_x);
                int biy = (int)floorf((hp.y - grid_oy) / cell_y);
                int sc_h = (bix >= 0 && bix < 64 && biy >= 0 && biy < 64) ? bay_scenario[biy * 64 + bix] : 5;
                float3s bounce_c = bay_bounce_color(sc_h);

                float3s alb_o = hi.albedo;
                float rgh_o = hi.rough;
                if (hi.mat_id == 1 && hi.t < 16.0f) {
                    float w1 = sinf((hp.x + hp.y) * 520.0f);
                    float w2 = sinf((hp.x - hp.y) * 520.0f);
                    float twill = 0.5f + 0.5f * w1 * w2;
                    alb_o = mul3(alb_o, 0.88f + 0.24f * twill);
                    rgh_o = clampf(rgh_o - 0.06f * twill, 0.24f, 0.50f);
                }

                float obj_ao = 1.0f;
                float3s sss = f3(0.0f, 0.0f, 0.0f);
                if (hi.mat_id >= 25 && hi.mat_id <= 28) {
                    float h_t = smoothstepf(0.0f, 0.095f, hp.z);
                    obj_ao = 0.34f + 0.66f * h_t;
                    float back = powf(fmaxf(dot3(rd, sun_d), 0.0f), 3.0f) * smoothstepf(0.025f, 0.095f, hp.z);
                    sss = mul3(f3(0.28f, 0.44f, 0.08f), back);
                } else if ((hi.mat_id >= 20 && hi.mat_id <= 24) || (hi.mat_id >= 29 && hi.mat_id <= 31)) {
                    obj_ao = 0.50f + 0.50f * smoothstepf(0.0f, 0.026f, hp.z);
                } else {
                    obj_ao = 0.70f + 0.30f * smoothstepf(0.0f, 0.10f, hp.z);
                }

                float sh_o = 1.0f;
                if (hi.t < 24.0f && (hi.mat_id < 25 || hi.mat_id > 28)) {
                    HitInfo shi; shi.t = 3.0f; shi.mat_id = -1;
                    float3s so = add3(hp, add3(mul3(hi.n, 0.0028f), mul3(sun_j, 0.0028f)));
                    traverse_dda(
                        so, sun_j, 3.0f, grid_ox, grid_oy, cell_x, cell_y,
                        pos_all, quat_all, aabb_all,
                        bvh_nodes, bvh_tris, bvh_node_offs, bvh_tri_offs,
                        ex_nodes, ex_tris, ex_node_offs, ex_tri_offs, ex_tri_nrms, gap_bins, bay_scenario,
                        &shi, 1, 3
                    );
                    if (shi.t < 2.95f) sh_o = 0.10f;
                }

                float3s v = mul3(rd, -1.0f);
                col = add3(eval_ggx_pbr(alb_o, hi.metal, rgh_o, hi.n, v, sun_d, sh_o, obj_ao, bounce_c), sss);
                float fog = fminf(0.70f, 1.0f - expf(-powf(hi.t / 255.0f, 1.7f)));
                col = add3(mul3(col, 1.0f - fog), mul3(sky_fog, fog));
            }

            float tg = 1e6f;
            float3s ng;
            if (trace_glass_dda(ro, rd, hi.t, grid_ox, grid_oy, cell_x, cell_y,
                                ex_nodes, ex_tris, ex_node_offs, ex_tri_offs, ex_tri_nrms, bay_scenario,
                                &tg, &ng)) {
                float3s v = mul3(rd, -1.0f);
                float ndv = clampf(fabsf(dot3(ng, v)), 0.0f, 1.0f);
                float fres = 0.075f + 0.925f * powf(1.0f - ndv, 4.2f);
                float3s r_dir = sub3(mul3(ng, 2.0f * dot3(ng, v)), v);
                float3s refl = (r_dir.z >= 0.0f) ? eval_sky(r_dir, sun_d) : mul3(f3(0.46f, 0.50f, 0.56f), 0.58f);
                float3s h_g = norm3(add3(sun_d, v));
                float ndh_g = fmaxf(dot3(ng, h_g), 0.0f);
                float a_g = 0.030f * 0.030f, a2_g = a_g * a_g;
                float dn_g = ndh_g * ndh_g * (a2_g - 1.0f) + 1.0f;
                float D_g = a2_g / fmaxf(3.14159265f * dn_g * dn_g, 1e-6f);
                float ndl_g = fmaxf(dot3(ng, sun_d), 0.0f);
                float3s spec_sun = mul3(f3(1.00f, 0.92f, 0.78f), fminf(14.0f, fres * D_g * 0.22f * ndl_g));
                float edge_t = powf(1.0f - ndv, 1.8f);
                float3s trans_col = f3(
                    col.x * (0.93f - 0.30f * edge_t),
                    col.y * (0.975f - 0.13f * edge_t),
                    col.z * (1.00f - 0.03f * edge_t)
                );
                float3s g_comp = add3(mul3(trans_col, 1.0f - fres), add3(mul3(refl, fres), spec_sun));
                float fog_g = fminf(0.70f, 1.0f - expf(-powf(tg / 255.0f, 1.7f)));
                col = add3(mul3(g_comp, 1.0f - fog_g), mul3(sky_fog, fog_g));
            }

            acc = add3(acc, col);
        }

        float vx = 2.0f * ((float)px / (float)W) - 1.0f;
        float vy = 2.0f * ((float)py / (float)H) - 1.0f;
        float vig = 0.94f + 0.06f * clampf(1.0f - 0.48f * (vx * vx + vy * vy), 0.0f, 1.0f);
        float3s srgb = aces_srgb(mul3(acc, 0.5f * 1.06f * vig));
        float r = clampf(srgb.x * 255.0f, 0.0f, 255.0f);
        float g = clampf(srgb.y * 255.0f, 0.0f, 255.0f);
        float b = clampf(srgb.z * 255.0f, 0.0f, 255.0f);

        if (write_rgb) {
            int o = (py * W + px) * 3;
            out_rgb[o + 0] = (unsigned char)clampf(r + 0.5f, 0.0f, 255.0f);
            out_rgb[o + 1] = (unsigned char)clampf(g + 0.5f, 0.0f, 255.0f);
            out_rgb[o + 2] = (unsigned char)clampf(b + 0.5f, 0.0f, 255.0f);
        }

        // Exact BT.709 studio-range NV12 output directly on GPU
        float y_v = clampf(16.0f + 0.182586f * r + 0.614231f * g + 0.062007f * b + 0.5f, 16.0f, 235.0f);
        u_v = 128.0f - 0.100644f * r - 0.338572f * g + 0.439216f * b;
        v_v = 128.0f + 0.439216f * r - 0.398942f * g - 0.040274f * b;
        out_nv12[py * W + px] = (unsigned char)y_v;
    }

    sh_u[threadIdx.y][threadIdx.x] = u_v;
    sh_v[threadIdx.y][threadIdx.x] = v_v;
    __syncthreads();

    if (valid && ((threadIdx.x & 1) == 0) && ((threadIdx.y & 1) == 0)) {
        float uu = 0.25f * (sh_u[threadIdx.y][threadIdx.x] + sh_u[threadIdx.y][threadIdx.x + 1] +
                            sh_u[threadIdx.y + 1][threadIdx.x] + sh_u[threadIdx.y + 1][threadIdx.x + 1]);
        float vv = 0.25f * (sh_v[threadIdx.y][threadIdx.x] + sh_v[threadIdx.y][threadIdx.x + 1] +
                            sh_v[threadIdx.y + 1][threadIdx.x] + sh_v[threadIdx.y + 1][threadIdx.x + 1]);
        int uv_o = W * H + (py >> 1) * W + px;
        out_nv12[uv_o + 0] = (unsigned char)clampf(uu + 0.5f, 16.0f, 240.0f);
        out_nv12[uv_o + 1] = (unsigned char)clampf(vv + 0.5f, 16.0f, 240.0f);
    }
}
"""

FULL_CUDA_SRC = BVH_DEVICE_CUH + "\n" + CUDA_BODY


# ---------------------------------------------------------------------------
# Mesh Generators: Elastica Ribbons, Transparent Acrylic Pipes, Ramp, Cobbles & Grass
# ---------------------------------------------------------------------------
def _append_tube_along_polyline(
    pts: np.ndarray,
    radii: np.ndarray,
    n_sides: int,
    verts: list[np.ndarray],
    norms: list[np.ndarray],
    faces: list[np.ndarray],
    mats: list[np.ndarray],
    mat_id: int,
) -> None:
    """Append an open smooth tubular shell along centerline `pts [K, 3]` with `radii [K]`."""
    K = int(pts.shape[0])
    v_off = sum(len(x) for x in verts)
    tang = np.empty_like(pts)
    tang[0] = pts[1] - pts[0]
    tang[-1] = pts[-1] - pts[-2]
    if K > 2:
        tang[1:-1] = pts[2:] - pts[:-2]
    tang /= np.maximum(np.linalg.norm(tang, axis=-1, keepdims=True), 1e-8)

    # Parallel transport frame along polyline
    up_init = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    u1 = np.zeros((K, 3), dtype=np.float64)
    u2 = np.zeros((K, 3), dtype=np.float64)
    u1[0] = np.cross(up_init, tang[0])
    if np.linalg.norm(u1[0]) < 1e-6:
        u1[0] = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    u1[0] /= np.linalg.norm(u1[0])
    u2[0] = np.cross(tang[0], u1[0])
    for i in range(1, K):
        v = u1[i - 1] - np.dot(u1[i - 1], tang[i]) * tang[i]
        vl = np.linalg.norm(v)
        u1[i] = v / vl if vl > 1e-8 else u1[i - 1]
        u2[i] = np.cross(tang[i], u1[i])

    angs = np.linspace(0.0, 2.0 * math.pi, n_sides, endpoint=False)
    ca, sa = np.cos(angs), np.sin(angs)
    v_arr = np.empty((K * n_sides, 3), dtype=np.float32)
    n_arr = np.empty((K * n_sides, 3), dtype=np.float32)
    for i in range(K):
        dirs = ca[:, None] * u1[i][None, :] + sa[:, None] * u2[i][None, :]
        v_arr[i * n_sides : (i + 1) * n_sides] = (pts[i][None, :] + radii[i] * dirs).astype(np.float32)
        n_arr[i * n_sides : (i + 1) * n_sides] = dirs.astype(np.float32)

    f_list = []
    for i in range(K - 1):
        for j in range(n_sides):
            jn = (j + 1) % n_sides
            a = v_off + i * n_sides + j
            b = v_off + i * n_sides + jn
            c = v_off + (i + 1) * n_sides + jn
            d = v_off + (i + 1) * n_sides + j
            f_list.append((a, b, c))
            f_list.append((a, c, d))
    f_arr = np.asarray(f_list, dtype=np.int32)
    verts.append(v_arr)
    norms.append(n_arr)
    faces.append(f_arr)
    mats.append(np.full((len(f_arr),), mat_id, dtype=np.int32))


def _append_box(
    center: tuple[float, float, float],
    half_ext: tuple[float, float, float],
    verts: list[np.ndarray],
    norms: list[np.ndarray],
    faces: list[np.ndarray],
    mats: list[np.ndarray],
    mat_id: int,
    *,
    pitch_y_rad: float = 0.0,
) -> None:
    v_off = sum(len(x) for x in verts)
    hx, hy, hz = half_ext
    corners = np.array([
        [-hx, -hy, -hz], [+hx, -hy, -hz], [+hx, +hy, -hz], [-hx, +hy, -hz],
        [-hx, -hy, +hz], [+hx, -hy, +hz], [+hx, +hy, +hz], [-hx, +hy, +hz],
    ], dtype=np.float64)
    if abs(pitch_y_rad) > 1e-8:
        c, s = math.cos(pitch_y_rad), math.sin(pitch_y_rad)
        R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
        corners = corners @ R.T
    corners += np.asarray(center, dtype=np.float64)[None, :]
    f_loc = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
    ], dtype=np.int32) + np.int32(v_off)
    verts.append(corners.astype(np.float32))
    norms.append(np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (8, 1)))
    faces.append(f_loc)
    mats.append(np.full((len(f_loc),), mat_id, dtype=np.int32))


def _append_ring_and_saddle(
    pt: np.ndarray,
    tang: np.ndarray,
    r_pipe: float,
    verts: list[np.ndarray],
    norms: list[np.ndarray],
    faces: list[np.ndarray],
    mats: list[np.ndarray],
    with_saddle: bool = True,
) -> None:
    t = tang / max(float(np.linalg.norm(tang)), 1e-8)
    p_a = pt - 0.012 * t
    p_b = pt + 0.012 * t
    _append_tube_along_polyline(
        np.stack([p_a, p_b], axis=0), np.array([r_pipe + 0.008, r_pipe + 0.008]),
        20, verts, norms, faces, mats, mat_id=17,
    )
    if with_saddle:
        # Twin slim outer flange feet flanking the pipe wall (zero bar cutting across inner floor!)
        u_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        lat = np.cross(u_up, t)
        lat_n = float(np.linalg.norm(lat))
        lat = lat / lat_n if lat_n > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        for sgn in (-1.0, +1.0):
            foot_c = pt + lat * (sgn * (r_pipe + 0.014))
            if abs(float(t[0])) >= abs(float(t[1])):
                _append_box((float(foot_c[0]), float(foot_c[1]), 0.006), (0.022, 0.018, 0.006), verts, norms, faces, mats, 16)
                _append_box((float(foot_c[0]), float(foot_c[1]), 0.034), (0.014, 0.008, 0.032), verts, norms, faces, mats, 16)
            else:
                _append_box((float(foot_c[0]), float(foot_c[1]), 0.006), (0.018, 0.022, 0.006), verts, norms, faces, mats, 16)
                _append_box((float(foot_c[0]), float(foot_c[1]), 0.034), (0.008, 0.014, 0.032), verts, norms, faces, mats, 16)


def _pack_mesh_bvh(
    verts: list[np.ndarray],
    norms: list[np.ndarray],
    faces: list[np.ndarray],
    mats: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    v_all = np.ascontiguousarray(np.concatenate(verts, axis=0), dtype=np.float32)
    n_all = np.ascontiguousarray(np.concatenate(norms, axis=0), dtype=np.float32)
    f_all = np.ascontiguousarray(np.concatenate(faces, axis=0), dtype=np.int32)
    m_all = np.ascontiguousarray(np.concatenate(mats, axis=0), dtype=np.int32)
    bvh = GpuTriangleBVH(v_all, f_all, mat_ids=m_all, max_leaf_size=4, device="cpu")
    n_arr = bvh.nodes_gpu.numpy().astype(np.int32, copy=False)
    t_arr = bvh.tris_gpu.numpy().astype(np.int32, copy=False)
    tri_ord = t_arr[:, 3]
    f_ord = f_all[tri_ord]
    tri_nrms = np.ascontiguousarray(n_all[f_ord].reshape(-1, 9), dtype=np.float32)
    return n_arr, t_arr, tri_nrms


def _build_elastica_ribbon_bins(dev: torch.device) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], np.ndarray]:
    """Solve 16 exact equilibrium 8-strip shapes with `GPUCore` (`elements_per_strip=16`)."""
    print("      Solving 16 exact GPUCore nonlinear elastica spring-steel strip bins...", flush=True)
    manifest, _ = _load_v2_assets()
    hw = _make_v2_hardware(manifest)
    core = GPUCore(
        count=1, batch=1, dt=0.0005, device=dev, dtype=torch.float64,
        ground_contact=False, plate_solver="segment_lu",
        inputs_dir=V2_MESH_DIR, hardware=hw, elements_per_strip=16,
    )
    core.anchors[:, 0] = -0.004
    core.guides[:, 0] = 0.0
    core.env_dynamics[:, 4] = float(hw.tendon_slack_m)
    core.gravity.zero_()

    strip_nodes = core.nodes.detach().cpu().numpy().astype(np.int64)  # [8, 17]
    transforms = core.transforms.detach().cpu().numpy().astype(np.float64)
    half_w = 0.0100

    # Precompute ribbon triangle indices once (8 strips x 16 quads x 2 tris = 256 tris)
    n_strips, n_pts = strip_nodes.shape
    f_list = []
    for sid in range(n_strips):
        base = sid * n_pts * 2
        for j in range(n_pts - 1):
            a, b = base + 2 * j, base + 2 * j + 1
            c, d = base + 2 * (j + 1) + 1, base + 2 * (j + 1)
            f_list.append((a, b, c))
            f_list.append((a, c, d))
    f_rib = np.asarray(f_list, dtype=np.int32)
    m_rib = np.full((len(f_rib),), 99, dtype=np.int32)

    records: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []
    servo_angles = np.linspace(math.radians(40.0), math.radians(172.0), 16)
    for ang in servo_angles:
        core.target.fill_(float(ang))
        core.servo.fill_(float(ang))
        core.advance_steps(120)
        x_row = core.x[0].detach().cpu().numpy().astype(np.float64)
        p0, p1 = x_row[0, :3], x_row[1, :3]
        gap = float(np.linalg.norm(p1 - p0))
        seg_c = 0.5 * (p0 + p1)
        R_p0 = _quat_xyzw_to_mat_batch(x_row[0:1, 3:7])[0]
        R_p1 = _quat_xyzw_to_mat_batch(x_row[1:2, 3:7])[0]

        v_out = np.empty((n_strips * n_pts * 2, 3), dtype=np.float32)
        n_out = np.empty((n_strips * n_pts * 2, 3), dtype=np.float32)
        for sid in range(n_strips):
            pts = x_row[strip_nodes[sid], :3].copy()
            pts[0] = p0 + R_p0 @ transforms[sid, 0, 0, :3]
            pts[-1] = p1 + R_p1 @ transforms[sid, -1, 1, :3]
            pts_loc = (pts - seg_c[None, :]) @ R_p0  # segment-centered, plate0 -> +X/2, plate1 -> -X/2

            tang = np.empty_like(pts_loc)
            tang[0] = pts_loc[1] - pts_loc[0]
            tang[-1] = pts_loc[-1] - pts_loc[-2]
            tang[1:-1] = pts_loc[2:] - pts_loc[:-2]
            ex = tang / np.maximum(np.linalg.norm(tang, axis=-1, keepdims=True), 1e-9)

            ez = pts_loc - np.sum(pts_loc * ex, axis=-1, keepdims=True) * ex
            ez /= np.maximum(np.linalg.norm(ez, axis=-1, keepdims=True), 1e-9)
            ey = np.cross(ez, ex)
            ey /= np.maximum(np.linalg.norm(ey, axis=-1, keepdims=True), 1e-9)
            for j in range(1, n_pts):
                if float(np.dot(ey[j], ey[j - 1])) < 0.0:
                    ey[j] = -ey[j]

            base = sid * n_pts * 2
            v_out[base : base + 2 * n_pts : 2] = (pts_loc - half_w * ey).astype(np.float32)
            v_out[base + 1 : base + 2 * n_pts : 2] = (pts_loc + half_w * ey).astype(np.float32)
            n_out[base : base + 2 * n_pts : 2] = ez.astype(np.float32)
            n_out[base + 1 : base + 2 * n_pts : 2] = ez.astype(np.float32)

        n_arr, t_arr, tri_nrms = _pack_mesh_bvh([v_out], [n_out], [f_rib], [m_rib])
        records.append((gap, n_arr, t_arr, tri_nrms))

    records.sort(key=lambda r: r[0])
    gaps = np.asarray([r[0] for r in records], dtype=np.float32)
    print(f"        Elastica gap range: [{gaps[0]*1000:.1f}, {gaps[-1]*1000:.1f}] mm", flush=True)
    return [(r[1], r[2], r[3]) for r in records], gaps


# Shared parametric pipe centerline parameters (s=0 at mouth x=+0.42, y=0; s<0 extends along +X)
PIPE_MOUTH_X = 0.42
PIPE_R_STD = 0.132
PIPE_R_TAPER_HI = 0.146
PIPE_R_TAPER_LO = 0.122
PIPE_ELBOW_LIN = 1.04
PIPE_ELBOW_R = 0.50
PIPE_ELBOW_EXIT = 0.32
PIPE_SCURVE_LIN = 0.94
PIPE_SCURVE_R = 0.48
PIPE_SCURVE_ANG = math.radians(46.0)
PIPE_SCURVE_EXIT = 0.24


def _eval_pipe_centerline_np(pv: int, s_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(x, y, r, tx, ty)` along pipe `pv` for arc-length array `s_arr` (exact C1 S-curve & elbow)."""
    s = np.asarray(s_arr, dtype=np.float64)
    x = PIPE_MOUTH_X - s
    y = np.zeros_like(s)
    r = np.full_like(s, PIPE_R_STD)
    tx = np.full_like(s, -1.0)
    ty = np.zeros_like(s)

    if pv == 1:
        l_in = PIPE_ELBOW_LIN
        R = PIPE_ELBOW_R
        l_arc = 0.5 * math.pi * R
        m_arc = (s > l_in) & (s <= l_in + l_arc)
        if np.any(m_arc):
            th = (s[m_arc] - l_in) / R
            x[m_arc] = (PIPE_MOUTH_X - l_in) - R * np.sin(th)
            y[m_arc] = R * (1.0 - np.cos(th))
            tx[m_arc] = -np.cos(th)
            ty[m_arc] = np.sin(th)
        m_out = s > l_in + l_arc
        if np.any(m_out):
            u = s[m_out] - (l_in + l_arc)
            x[m_out] = (PIPE_MOUTH_X - l_in) - R
            y[m_out] = R + u
            tx[m_out] = 0.0
            ty[m_out] = 1.0
    elif pv == 2:
        l_in = PIPE_SCURVE_LIN
        R = PIPE_SCURVE_R
        ang = PIPE_SCURVE_ANG
        l_arc = R * ang
        xm = (PIPE_MOUTH_X - l_in) - R * math.sin(ang)
        ym = R * (1.0 - math.cos(ang))
        cx2 = xm - R * math.sin(ang)
        cy2 = ym - R * math.cos(ang)
        xe = cx2
        ye = cy2 + R

        m1 = (s > l_in) & (s <= l_in + l_arc)
        if np.any(m1):
            th = (s[m1] - l_in) / R
            x[m1] = (PIPE_MOUTH_X - l_in) - R * np.sin(th)
            y[m1] = R * (1.0 - np.cos(th))
            tx[m1] = -np.cos(th)
            ty[m1] = np.sin(th)
        m2 = (s > l_in + l_arc) & (s <= l_in + 2.0 * l_arc)
        if np.any(m2):
            phi = ang - (s[m2] - (l_in + l_arc)) / R
            x[m2] = cx2 + R * np.sin(phi)
            y[m2] = cy2 + R * np.cos(phi)
            tx[m2] = -np.cos(phi)
            ty[m2] = np.sin(phi)
        m3 = s > l_in + 2.0 * l_arc
        if np.any(m3):
            u = s[m3] - (l_in + 2.0 * l_arc)
            x[m3] = xe - u
            y[m3] = ye
            tx[m3] = -1.0
            ty[m3] = 0.0
    elif pv == 4:
        # r = 0.146 on s<=0.72, linear taper to 0.122 on [0.72, 1.37], 0.122 on s>=1.37
        r = np.where(
            s <= 0.72,
            PIPE_R_TAPER_HI,
            np.where(
                s >= 1.37,
                PIPE_R_TAPER_LO,
                PIPE_R_TAPER_HI + (PIPE_R_TAPER_LO - PIPE_R_TAPER_HI) * ((s - 0.72) / (1.37 - 0.72)),
            ),
        )
    return x, y, r, tx, ty


def _eval_pipe_centerline_torch(
    pv: torch.Tensor, s: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized exact match of `_eval_pipe_centerline_np` for `(x, y, tx, ty)` on GPU tensors."""
    x = PIPE_MOUTH_X - s
    y = torch.zeros_like(s)
    tx = torch.full_like(s, -1.0)
    ty = torch.zeros_like(s)

    # pv == 1: 90° Elbow
    l_in1 = PIPE_ELBOW_LIN
    R1 = PIPE_ELBOW_R
    la1 = 0.5 * math.pi * R1
    m1_arc = (pv == 1) & (s > l_in1) & (s <= l_in1 + la1)
    th1 = ((s - l_in1) / R1).clamp(0.0, 0.5 * math.pi)
    x = torch.where(m1_arc, (PIPE_MOUTH_X - l_in1) - R1 * torch.sin(th1), x)
    y = torch.where(m1_arc, R1 * (1.0 - torch.cos(th1)), y)
    tx = torch.where(m1_arc, -torch.cos(th1), tx)
    ty = torch.where(m1_arc, torch.sin(th1), ty)

    m1_out = (pv == 1) & (s > l_in1 + la1)
    u1 = (s - (l_in1 + la1)).clamp_min(0.0)
    x = torch.where(m1_out, torch.full_like(s, (PIPE_MOUTH_X - l_in1) - R1), x)
    y = torch.where(m1_out, R1 + u1, y)
    tx = torch.where(m1_out, torch.zeros_like(s), tx)
    ty = torch.where(m1_out, torch.ones_like(s), ty)

    # pv == 2: C1 S-Curve
    l_in2 = PIPE_SCURVE_LIN
    R2 = PIPE_SCURVE_R
    ang = PIPE_SCURVE_ANG
    la2 = R2 * ang
    xm = (PIPE_MOUTH_X - l_in2) - R2 * math.sin(ang)
    ym = R2 * (1.0 - math.cos(ang))
    cx2 = xm - R2 * math.sin(ang)
    cy2 = ym - R2 * math.cos(ang)
    ye = cy2 + R2

    m2_a = (pv == 2) & (s > l_in2) & (s <= l_in2 + la2)
    th2 = ((s - l_in2) / R2).clamp(0.0, ang)
    x = torch.where(m2_a, (PIPE_MOUTH_X - l_in2) - R2 * torch.sin(th2), x)
    y = torch.where(m2_a, R2 * (1.0 - torch.cos(th2)), y)
    tx = torch.where(m2_a, -torch.cos(th2), tx)
    ty = torch.where(m2_a, torch.sin(th2), ty)

    m2_b = (pv == 2) & (s > l_in2 + la2) & (s <= l_in2 + 2.0 * la2)
    phi2 = (ang - (s - (l_in2 + la2)) / R2).clamp(0.0, ang)
    x = torch.where(m2_b, cx2 + R2 * torch.sin(phi2), x)
    y = torch.where(m2_b, cy2 + R2 * torch.cos(phi2), y)
    tx = torch.where(m2_b, -torch.cos(phi2), tx)
    ty = torch.where(m2_b, torch.sin(phi2), ty)

    m2_c = (pv == 2) & (s > l_in2 + 2.0 * la2)
    u2 = (s - (l_in2 + 2.0 * la2)).clamp_min(0.0)
    x = torch.where(m2_c, cx2 - u2, x)
    y = torch.where(m2_c, torch.full_like(s, ye), y)
    tx = torch.where(m2_c, torch.full_like(s, -1.0), tx)
    ty = torch.where(m2_c, torch.zeros_like(s), ty)

    return x, y, tx, ty


def _build_pipe_bvhs() -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Build 5 generous-clearance transparent acrylic pipe assemblies sharing exact centerline math."""
    glass_list, frame_list = [], []

    # Pipe 0: Straight cylindrical acrylic tube (R=0.132 m, L=1.92 m, x in [-1.50, +0.42])
    gv, gn, gf, gm = [], [], [], []
    fv, fn, ff, fm = [], [], [], []
    s0 = np.array([0.0, 0.96, 1.92], dtype=np.float64)
    x0, y0, r0, tx0, ty0 = _eval_pipe_centerline_np(0, s0)
    pts0 = np.stack([x0, y0, r0], axis=-1)
    _append_tube_along_polyline(pts0, r0, 32, gv, gn, gf, gm, 0)
    for i in range(len(s0)):
        _append_ring_and_saddle(pts0[i], np.array([tx0[i], ty0[i], 0.0]), float(r0[i]), fv, fn, ff, fm)
    glass_list.append(_pack_mesh_bvh(gv, gn, gf, gm))
    frame_list.append(_pack_mesh_bvh(fv, fn, ff, fm))

    # Pipe 1: 90° Elbow (R=0.132 m, straight 1.04 m, R_arc=0.50 m +Y turn, exit 0.32 m)
    gv, gn, gf, gm = [], [], [], []
    fv, fn, ff, fm = [], [], [], []
    la1 = 0.5 * math.pi * PIPE_ELBOW_R
    s1 = np.concatenate([
        np.array([0.0, 0.52, PIPE_ELBOW_LIN]),
        np.linspace(PIPE_ELBOW_LIN, PIPE_ELBOW_LIN + la1, 17)[1:],
        np.array([PIPE_ELBOW_LIN + la1 + PIPE_ELBOW_EXIT]),
    ])
    x1, y1, r1, tx1, ty1 = _eval_pipe_centerline_np(1, s1)
    pts1 = np.stack([x1, y1, r1], axis=-1)
    _append_tube_along_polyline(pts1, r1, 32, gv, gn, gf, gm, 0)
    for s_ring, ws in ((0.0, True), (0.52, True), (PIPE_ELBOW_LIN, True), (PIPE_ELBOW_LIN + la1, False), (PIPE_ELBOW_LIN + la1 + PIPE_ELBOW_EXIT, True)):
        xr, yr, rr, txr, tyr = _eval_pipe_centerline_np(1, np.array([s_ring]))
        _append_ring_and_saddle(np.array([xr[0], yr[0], rr[0]]), np.array([txr[0], tyr[0], 0.0]), float(rr[0]), fv, fn, ff, fm, with_saddle=ws)
    glass_list.append(_pack_mesh_bvh(gv, gn, gf, gm))
    frame_list.append(_pack_mesh_bvh(fv, fn, ff, fm))

    # Pipe 2: C1 S-Curve (R=0.132 m, straight 0.94 m, two 46° R=0.48 arcs, exit 0.24 m)
    gv, gn, gf, gm = [], [], [], []
    fv, fn, ff, fm = [], [], [], []
    la2 = PIPE_SCURVE_R * PIPE_SCURVE_ANG
    s2 = np.concatenate([
        np.array([0.0, 0.47, PIPE_SCURVE_LIN]),
        np.linspace(PIPE_SCURVE_LIN, PIPE_SCURVE_LIN + la2, 13)[1:],
        np.linspace(PIPE_SCURVE_LIN + la2, PIPE_SCURVE_LIN + 2.0 * la2, 13)[1:],
        np.array([PIPE_SCURVE_LIN + 2.0 * la2 + PIPE_SCURVE_EXIT]),
    ])
    x2, y2, r2, tx2, ty2 = _eval_pipe_centerline_np(2, s2)
    pts2 = np.stack([x2, y2, r2], axis=-1)
    _append_tube_along_polyline(pts2, r2, 32, gv, gn, gf, gm, 0)
    for s_ring, ws in ((0.0, True), (PIPE_SCURVE_LIN, True), (PIPE_SCURVE_LIN + la2, True), (PIPE_SCURVE_LIN + 2.0 * la2 + PIPE_SCURVE_EXIT, True)):
        xr, yr, rr, txr, tyr = _eval_pipe_centerline_np(2, np.array([s_ring]))
        _append_ring_and_saddle(np.array([xr[0], yr[0], rr[0]]), np.array([txr[0], tyr[0], 0.0]), float(rr[0]), fv, fn, ff, fm, with_saddle=ws)
    glass_list.append(_pack_mesh_bvh(gv, gn, gf, gm))
    frame_list.append(_pack_mesh_bvh(fv, fn, ff, fm))

    # Pipe 3: 90° Square Acrylic L-Duct (W=0.28 m y in [-0.14,+0.14], H=0.24 m, x in [-1.10,+0.42], +Y to +0.78)
    gv, gn, gf, gm = [], [], [], []
    fv, fn, ff, fm = [], [], [], []
    wt = 0.008
    _append_box((-0.34, -0.14, 0.12), (0.76, wt, 0.12), gv, gn, gf, gm, 0)
    _append_box((-0.20, +0.14, 0.12), (0.62, wt, 0.12), gv, gn, gf, gm, 0)
    _append_box((-0.34, 0.0, 0.24), (0.76, 0.14, wt), gv, gn, gf, gm, 0)
    _append_box((-1.10, 0.46, 0.12), (wt, 0.32, 0.12), gv, gn, gf, gm, 0)
    _append_box((-0.82, 0.46, 0.12), (wt, 0.32, 0.12), gv, gn, gf, gm, 0)
    _append_box((-0.96, 0.46, 0.24), (0.14, 0.32, wt), gv, gn, gf, gm, 0)
    for px, py in ((+0.42, -0.14), (+0.42, +0.14), (-1.10, -0.14), (-0.82, +0.14), (-1.10, +0.78), (-0.82, +0.78)):
        _append_box((px, py, 0.12), (0.012, 0.012, 0.125), fv, fn, ff, fm, 17)
        _append_box((px, py, 0.008), (0.028, 0.028, 0.008), fv, fn, ff, fm, 16)
    glass_list.append(_pack_mesh_bvh(gv, gn, gf, gm))
    frame_list.append(_pack_mesh_bvh(fv, fn, ff, fm))

    # Pipe 4: Taper Reducer (r=0.146 -> 0.122 m, bottom flush at z=0 via zc=r(s))
    gv, gn, gf, gm = [], [], [], []
    fv, fn, ff, fm = [], [], [], []
    s4 = np.array([0.0, 0.72, 1.37, 1.92], dtype=np.float64)
    x4, y4, r4, tx4, ty4 = _eval_pipe_centerline_np(4, s4)
    pts4 = np.stack([x4, y4, r4], axis=-1)
    _append_tube_along_polyline(pts4, r4, 32, gv, gn, gf, gm, 0)
    for i, ws in ((0, True), (1, True), (2, False), (3, True)):
        _append_ring_and_saddle(pts4[i], np.array([tx4[i], ty4[i], 0.0]), float(r4[i]), fv, fn, ff, fm, with_saddle=ws)
    glass_list.append(_pack_mesh_bvh(gv, gn, gf, gm))
    frame_list.append(_pack_mesh_bvh(fv, fn, ff, fm))

    return glass_list, frame_list


def _build_ramp_bvh() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """7° inclined concrete/steel climbing ramp rising along -X from x=+1.20 (z=0) to x=-1.35 (z=0.313)."""
    slope = math.radians(7.0)
    L = 2.55
    x_bot = 1.20
    x_mid = x_bot - 0.5 * L
    z_mid = 0.5 * L * math.tan(slope)
    v, n, f, m = [], [], [], []
    # Concrete deck (W=0.68 m)
    _append_box((x_mid, 0.0, z_mid - 0.024), (0.5 * L, 0.34, 0.024), v, n, f, m, 18, pitch_y_rad=slope)
    # 4 pier pairs
    for xp in (+0.55, -0.10, -0.75, -1.28):
        h_p = max(0.025, (x_bot - xp) * math.tan(slope) - 0.040)
        _append_box((xp, -0.24, 0.5 * h_p), (0.048, 0.058, 0.5 * h_p), v, n, f, m, 19)
        _append_box((xp, +0.24, 0.5 * h_p), (0.048, 0.058, 0.5 * h_p), v, n, f, m, 19)
    # 5 brushed steel side rail posts & top handrail along +Y back edge
    for xp in (+1.05, +0.45, -0.15, -0.75, -1.30):
        zr = (x_bot - xp) * math.tan(slope)
        _append_box((xp, +0.325, zr + 0.095), (0.011, 0.011, 0.095), v, n, f, m, 17)
    _append_box((x_mid, +0.325, z_mid + 0.190), (0.5 * L, 0.011, 0.013), v, n, f, m, 17, pitch_y_rad=slope)
    return _pack_mesh_bvh(v, n, f, m)


def _compute_vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    vn = np.zeros_like(v, dtype=np.float32)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(vn, f[:, 0], fn)
    np.add.at(vn, f[:, 1], fn)
    np.add.at(vn, f[:, 2], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=-1, keepdims=True), 1e-8)
    return vn


def _build_3d_cobbles_bvh() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1,800 dense smooth-normal 3D river cobbles filling 3.28 m x 1.90 m (embedded pebbles in lane)."""
    rng = np.random.default_rng(7712)
    tmpl_v, tmpl_f = _build_natural_cobble_template()
    tmpl_vn = _compute_vertex_normals(tmpl_v, tmpl_f)
    vs, ns, fs, ms = [], [], [], []
    v_off = 0
    for _ in range(1800):
        px = float(rng.uniform(-1.64, 1.64))
        py = float(rng.uniform(-0.95, 0.95))
        in_lane = abs(py) < 0.085
        if in_lane:
            r = float(rng.uniform(0.008, 0.014))
            z_sc = 0.42
            z_off = 0.22
        else:
            r = float(rng.uniform(0.014, 0.036))
            z_sc = 0.56
            z_off = 0.36
        sc = rng.uniform(0.80, 1.40, size=3).astype(np.float32)
        sc[2] *= z_sc
        sc *= r
        yaw = float(rng.uniform(0.0, 2.0 * math.pi))
        cy, sy = math.cos(yaw), math.sin(yaw)
        R = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        vt = (tmpl_v * sc[None, :]) @ R.T + np.array([[px, py, sc[2] * z_off]], dtype=np.float32)
        nt = (tmpl_vn / np.maximum(sc[None, :], 1e-6)) @ R.T
        nt /= np.maximum(np.linalg.norm(nt, axis=-1, keepdims=True), 1e-8)
        vs.append(vt)
        ns.append(nt.astype(np.float32))
        fs.append(tmpl_f + np.int32(v_off))
        ms.append(np.full((len(tmpl_f),), int(rng.integers(20, 25)), dtype=np.int32))
        v_off += len(vt)
    return _pack_mesh_bvh(vs, ns, fs, ms)


def _build_3d_grass_tufts_bvh() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """3,200 dense 3-blade curved meadow tufts with arching per-vertex normals, parted under robot."""
    rng = np.random.default_rng(7715)
    vs, ns, fs, ms = [], [], [], []
    v_off = 0
    for _ in range(3200):
        px = float(rng.uniform(-1.64, 1.64))
        py = float(rng.uniform(-0.95, 0.95))
        part_sgn = 1.0 if py >= 0.0 else -1.0
        for _b in range(3):
            ox = px + float(rng.uniform(-0.026, 0.026))
            oy = py + float(rng.uniform(-0.026, 0.026))
            h = float(rng.uniform(0.045, 0.110))
            w = float(rng.uniform(0.0050, 0.0080))
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            lean = float(rng.uniform(0.015, 0.048))
            dx_l, dy_l = math.cos(ang) * lean, math.sin(ang) * lean
            if abs(py) < 0.16:
                dy_l += part_sgn * 0.042
            wx_v, wy_v = -math.sin(ang) * w, math.cos(ang) * w
            vb = np.array([
                [ox - wx_v, oy - wy_v, 0.0],
                [ox + wx_v, oy + wy_v, 0.0],
                [ox + 0.45 * dx_l - 0.65 * wx_v, oy + 0.45 * dy_l - 0.65 * wy_v, 0.52 * h],
                [ox + 0.45 * dx_l + 0.65 * wx_v, oy + 0.45 * dy_l + 0.65 * wy_v, 0.52 * h],
                [ox + dx_l, oy + dy_l, h],
            ], dtype=np.float32)
            # True arching leaf normals blending blade tilt from base to sunlit tip
            ln = math.hypot(dx_l, dy_l)
            nx_b = dx_l / max(ln, 1e-6)
            ny_b = dy_l / max(ln, 1e-6)
            n_base = np.array([nx_b * 0.85, ny_b * 0.85, 0.52], dtype=np.float32)
            n_mid = np.array([nx_b * 0.65, ny_b * 0.65, 0.76], dtype=np.float32)
            n_tip = np.array([nx_b * 0.40, ny_b * 0.40, 0.92], dtype=np.float32)
            n_base /= max(float(np.linalg.norm(n_base)), 1e-6)
            n_mid /= max(float(np.linalg.norm(n_mid)), 1e-6)
            n_tip /= max(float(np.linalg.norm(n_tip)), 1e-6)
            nb = np.stack([n_base, n_base, n_mid, n_mid, n_tip], axis=0)
            fb = np.array([[0, 1, 3], [0, 3, 2], [2, 3, 4]], dtype=np.int32) + np.int32(v_off)
            vs.append(vb); ns.append(nb); fs.append(fb)
            ms.append(np.full((3,), int(rng.integers(25, 29)), dtype=np.int32))
            v_off += 5
    return _pack_mesh_bvh(vs, ns, fs, ms)


def _build_3d_soil_clods_bvh() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """750 multi-tone smooth-normal 3D loam soil clods scattered outside the central wheel lane."""
    rng = np.random.default_rng(7719)
    tmpl_v, tmpl_f = _build_natural_cobble_template()
    tmpl_vn = _compute_vertex_normals(tmpl_v, tmpl_f)
    vs, ns, fs, ms = [], [], [], []
    v_off = 0
    for _ in range(750):
        px = float(rng.uniform(-1.64, 1.64))
        py = float(rng.uniform(-0.95, 0.95))
        if abs(py) < 0.10:
            py = math.copysign(float(rng.uniform(0.10, 0.95)), py if py != 0 else 1.0)
        r = float(rng.uniform(0.011, 0.030))
        sc = rng.uniform(0.78, 1.42, size=3).astype(np.float32)
        sc[2] *= 0.50
        sc *= r
        yaw = float(rng.uniform(0.0, 2.0 * math.pi))
        cy, sy = math.cos(yaw), math.sin(yaw)
        R = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        vt = (tmpl_v * sc[None, :]) @ R.T + np.array([[px, py, sc[2] * 0.34]], dtype=np.float32)
        nt = (tmpl_vn / np.maximum(sc[None, :], 1e-6)) @ R.T
        nt /= np.maximum(np.linalg.norm(nt, axis=-1, keepdims=True), 1e-8)
        vs.append(vt)
        ns.append(nt.astype(np.float32))
        fs.append(tmpl_f + np.int32(v_off))
        ms.append(np.full((len(tmpl_f),), int(rng.choice([29, 29, 30, 30, 31])), dtype=np.int32))
        v_off += len(vt)
    return _pack_mesh_bvh(vs, ns, fs, ms)


def _load_or_build_v2_cad_bvhs(dev: torch.device) -> tuple[torch.Tensor, ...]:
    cache_path = OUT_DIR / "_v2_cad_bvhs_cache.npz"
    if cache_path.is_file():
        print(f"      Loading cached CAD BVHs from {cache_path.name}...", flush=True)
        d = np.load(cache_path)
        return (
            torch.from_numpy(d["all_nodes"]).to(device=dev, dtype=torch.int32).contiguous(),
            torch.from_numpy(d["all_tris"]).to(device=dev, dtype=torch.int32).contiguous(),
            torch.from_numpy(d["node_offs"]).to(device=dev, dtype=torch.int32).contiguous(),
            torch.from_numpy(d["tri_offs"]).to(device=dev, dtype=torch.int32).contiguous(),
        )
    raise FileNotFoundError(f"Missing {cache_path}; restore CAD BVH cache first.")


def _load_or_build_extra_bvhs_v2(dev: torch.device) -> tuple[torch.Tensor, ...]:
    cache_path = OUT_DIR / "_v2_extra_bvhs_4k_cache.npz"
    if cache_path.is_file():
        print(f"      Loading cached 4K elastica + smooth prop BVHs from {cache_path.name}...", flush=True)
        d = np.load(cache_path)
        return (
            torch.from_numpy(d["ex_nodes"]).to(device=dev, dtype=torch.int32).contiguous(),
            torch.from_numpy(d["ex_tris"]).to(device=dev, dtype=torch.int32).contiguous(),
            torch.from_numpy(d["ex_node_offs"]).to(device=dev, dtype=torch.int32).contiguous(),
            torch.from_numpy(d["ex_tri_offs"]).to(device=dev, dtype=torch.int32).contiguous(),
            torch.from_numpy(d["ex_tri_nrms"]).to(device=dev, dtype=torch.float32).contiguous(),
            torch.from_numpy(d["gap_bins"]).to(device=dev, dtype=torch.float32).contiguous(),
        )

    t0 = time.perf_counter()
    old_cache = OUT_DIR / "_v2_extra_bvhs_cache.npz"
    nodes_l: list[np.ndarray] = []
    tris_l: list[np.ndarray] = []
    nrms_l: list[np.ndarray] = []
    n_offs: list[int] = []
    t_offs: list[int] = []
    cn = ct = 0

    if old_cache.is_file():
        print(f"      Reusing 16 solved elastica ribbon BVHs from {old_cache.name}...", flush=True)
        od = np.load(old_cache)
        o_no = od["ex_node_offs"]
        o_to = od["ex_tri_offs"]
        gap_bins = od["gap_bins"].astype(np.float32, copy=True)
        assert int(o_no[0]) == 0 and int(o_to[0]) == 0
        cn_rib = int(o_no[16])
        ct_rib = int(o_to[16])
        nodes_l.append(od["ex_nodes"][:cn_rib].astype(np.int32, copy=True))
        tris_l.append(od["ex_tris"][:ct_rib].astype(np.int32, copy=True))
        nrms_l.append(od["ex_tri_nrms"][:ct_rib].astype(np.float32, copy=True))
        n_offs.extend(int(x) for x in o_no[:16])
        t_offs.extend(int(x) for x in o_to[:16])
        cn, ct = cn_rib, ct_rib
    else:
        ribbons, gap_bins = _build_elastica_ribbon_bins(dev)
        for n_arr, t_arr, nr_arr in ribbons:
            n_offs.append(cn); t_offs.append(ct)
            nodes_l.append(n_arr); tris_l.append(t_arr); nrms_l.append(nr_arr)
            cn += int(n_arr.shape[0]); ct += int(t_arr.shape[0])

    print("      Building 32-seg pipes, 7° ramp, 1,800 smooth cobbles, 3,200 grass tufts & 750 loam clods...", flush=True)
    glass_list, frame_list = _build_pipe_bvhs()
    ramp = _build_ramp_bvh()
    cobbles = _build_3d_cobbles_bvh()
    grass = _build_3d_grass_tufts_bvh()
    clods = _build_3d_soil_clods_bvh()

    for n_arr, t_arr, nr_arr in glass_list + frame_list + [ramp, cobbles, grass, clods]:
        n_offs.append(cn); t_offs.append(ct)
        nodes_l.append(n_arr); tris_l.append(t_arr); nrms_l.append(nr_arr)
        cn += int(n_arr.shape[0]); ct += int(t_arr.shape[0])

    ex_nodes = np.ascontiguousarray(np.concatenate(nodes_l, axis=0), dtype=np.int32)
    ex_tris = np.ascontiguousarray(np.concatenate(tris_l, axis=0), dtype=np.int32)
    ex_nrms = np.ascontiguousarray(np.concatenate(nrms_l, axis=0), dtype=np.float32)
    n_o = np.asarray(n_offs, dtype=np.int32)
    t_o = np.asarray(t_offs, dtype=np.int32)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, ex_nodes=ex_nodes, ex_tris=ex_tris, ex_node_offs=n_o, ex_tri_offs=t_o, ex_tri_nrms=ex_nrms, gap_bins=gap_bins)
    print(f"      Built & cached 30 elastica+prop BVHs ({ct:,} tris) in {time.perf_counter() - t0:.1f} s", flush=True)
    return (
        torch.from_numpy(ex_nodes).to(device=dev, dtype=torch.int32).contiguous(),
        torch.from_numpy(ex_tris).to(device=dev, dtype=torch.int32).contiguous(),
        torch.from_numpy(n_o).to(device=dev, dtype=torch.int32).contiguous(),
        torch.from_numpy(t_o).to(device=dev, dtype=torch.int32).contiguous(),
        torch.from_numpy(ex_nrms).to(device=dev, dtype=torch.float32).contiguous(),
        torch.from_numpy(gap_bins).to(device=dev, dtype=torch.float32).contiguous(),
    )


def _make_grass_meadow_texture(size: int = TEX_SIZE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    S = int(size)
    rng = np.random.default_rng(6004)
    n_clump = _periodic_fbm(S, base_px=10, base_py=10, octaves=4, rng=rng, persistence=0.58)
    n_patch = _periodic_fbm(S, base_px=28, base_py=28, octaves=3, rng=rng, persistence=0.56)
    b0 = _periodic_value_noise(S, period_x=180, period_y=28, rng=rng)
    b1 = _periodic_value_noise(S, period_x=36, period_y=192, rng=rng)
    b2 = _periodic_fbm(S, base_px=96, base_py=24, octaves=2, rng=rng, persistence=0.52)
    b3 = _periodic_value_noise(S, period_x=128, period_y=128, rng=rng)
    blade = 0.34 * b0 + 0.30 * b1 + 0.22 * b2 + 0.14 * b3
    dry = np.clip((n_clump - 0.60) / 0.28, 0.0, 1.0) * np.clip((blade - 0.45) * 2.2, 0.0, 1.0)
    humus = np.clip((0.40 - blade) * 3.0, 0.0, 1.0)
    r_l = (0.068 + 0.088 * blade + 0.030 * (n_patch - 0.5)) * (1.0 - 0.42 * humus) + 0.12 * dry
    g_l = (0.125 + 0.135 * blade + 0.042 * (n_patch - 0.5)) * (1.0 - 0.45 * humus) + 0.06 * dry
    b_l = (0.034 + 0.038 * blade + 0.014 * (n_patch - 0.5)) * (1.0 - 0.38 * humus) + 0.02 * dry
    alb = np.stack([np.clip(r_l, 0.02, 0.34), np.clip(g_l, 0.03, 0.38), np.clip(b_l, 0.01, 0.18)], axis=-1).astype(np.float32)
    rgh = np.clip(0.84 - 0.20 * blade + 0.05 * (n_patch - 0.5), 0.60, 0.90).astype(np.float32)
    nrm = _height_to_normal(0.65 * blade + 0.25 * n_patch + 0.10 * n_clump, strength=2.50)
    return alb, rgh, nrm


def _make_concrete_pad_texture(size: int = TEX_SIZE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weathered outdoor poured concrete with aggregate speckle, trowel mottling & micro-pitting."""
    S = int(size)
    rng = np.random.default_rng(6009)
    n_macro = _periodic_fbm(S, base_px=8, base_py=8, octaves=4, rng=rng, persistence=0.58)
    n_mid = _periodic_fbm(S, base_px=28, base_py=28, octaves=4, rng=rng, persistence=0.56)
    n_fine = _periodic_fbm(S, base_px=96, base_py=96, octaves=3, rng=rng, persistence=0.55)
    speck = np.clip(rng.normal(0.0, 1.0, (S, S)).astype(np.float32), -2.5, 2.5) * 0.018
    pits = rng.random((S, S), dtype=np.float32) < 0.012
    base = 0.415 + 0.065 * (n_macro - 0.5) + 0.042 * (n_mid - 0.5) + 0.025 * (n_fine - 0.5) + speck - 0.065 * pits
    warm = 0.010 * (n_mid - 0.5)
    alb = np.stack([
        np.clip(base + warm, 0.24, 0.60),
        np.clip(base + 0.008, 0.25, 0.61),
        np.clip(base + 0.020 - warm, 0.26, 0.63),
    ], axis=-1).astype(np.float32)
    rgh = np.clip(0.80 - 0.14 * (n_macro - 0.5) + 0.08 * (n_fine - 0.5) + 0.07 * pits, 0.68, 0.90).astype(np.float32)
    height = 0.35 * n_macro + 0.45 * n_mid + 0.45 * n_fine - 0.30 * pits
    nrm = _height_to_normal(height, strength=1.60)
    return alb, rgh, nrm


def _build_terrain_texture_bank(dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    cache_path = OUT_DIR / "_v2_textures_1024_cache.npz"
    if cache_path.is_file():
        print(f"      Loading cached 6-biome {TEX_SIZE}x{TEX_SIZE} PBR textures from {cache_path.name}...", flush=True)
        d = np.load(cache_path)
        return (
            torch.from_numpy(d["ar_bank"].astype(np.float32)).to(device=dev).contiguous(),
            torch.from_numpy(d["n_bank"].astype(np.float32)).to(device=dev).contiguous(),
        )

    t0 = time.perf_counter()
    print(f"      Generating 6 PBR outdoor ground textures ({TEX_SIZE}x{TEX_SIZE})...", flush=True)
    ar_bank = np.empty((6, TEX_SIZE, TEX_SIZE, 4), dtype=np.float32)
    n_bank = np.empty((6, TEX_SIZE, TEX_SIZE, 3), dtype=np.float32)
    for idx, kind in enumerate(("sand", "soil", "gravel", "grass_meadow", "mud", "concrete_pad")):
        if kind == "grass_meadow":
            alb, rgh, nrm = _make_grass_meadow_texture(TEX_SIZE)
        elif kind == "concrete_pad":
            alb, rgh, nrm = _make_concrete_pad_texture(TEX_SIZE)
        else:
            ts = make_wide_ground_texture(kind, size=TEX_SIZE)
            alb, rgh, nrm = ts.albedo, ts.roughness, ts.normal
        ar_bank[idx, :, :, :3] = alb
        ar_bank[idx, :, :, 3] = rgh
        n_bank[idx] = nrm
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, ar_bank=ar_bank.astype(np.float16), n_bank=n_bank.astype(np.float16))
    print(f"      Cached {cache_path.name} in {time.perf_counter() - t0:.1f} s", flush=True)
    return (
        torch.from_numpy(ar_bank).to(device=dev, dtype=torch.float32).contiguous(),
        torch.from_numpy(n_bank).to(device=dev, dtype=torch.float32).contiguous(),
    )


def _build_bay_scenarios() -> np.ndarray:
    """Interleaved multi-terrain proving-ground mosaic + curated hero showcase cluster around (31, 31)."""
    rng = np.random.default_rng(202604)
    # 16x16 varied 4-bay micro-zones so even wide pull-back vistas show rich interleaved terrains & pipes
    sc = np.empty((GRID_Y, GRID_X), dtype=np.int32)
    palette_macro = np.array([
        [0, 5, 3, 2, 9, 1, 6, 4],
        [3, 1, 7, 0, 2, 5, 3, 8],
        [2, 9, 0, 4, 6, 3, 1, 5],
        [4, 6, 2, 3, 0, 8, 9, 2],
        [1, 3, 5, 9, 2, 4, 0, 7],
        [9, 0, 1, 6, 3, 2, 5, 3],
        [5, 2, 4, 0, 7, 1, 3, 9],
        [3, 8, 2, 5, 1, 9, 4, 0],
    ], dtype=np.int32)
    for iy in range(GRID_Y):
        for ix in range(GRID_X):
            # 4x4 neighborhood block index with slight organic jitter
            by = (iy // 4) % 8
            bx = (ix // 4) % 8
            d = int(palette_macro[by, bx])
            if d in (5, 6, 7, 8):
                sc[iy, ix] = (5, 6, 7, 8)[(ix * 3 + iy * 5) % 4]
            elif rng.random() < 0.22:
                # Sprinkle contrasting test bays inside each 4x4 neighborhood
                sc[iy, ix] = int(rng.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]))
            else:
                sc[iy, ix] = d

    # Curated hero ring (ix in 29..34, iy in 29..34) showing every scenario right at t = 0
    hero_grid = np.array([
        [2, 5, 9, 8, 3, 0],  # iy=29
        [4, 4, 9, 8, 6, 2],  # iy=30  <-- Mud(30), 7° Ramp(31), L-Duct/Taper(32), Elbow90(33)
        [3, 1, 0, 5, 6, 9],  # iy=31  <-- Loam+Clods(30), Wind-Rippled Sand(31), StraightPipe(32), Elbow90(33)
        [5, 8, 2, 3, 7, 0],  # iy=32  <-- L-Duct(30), 3D Gravel(31), 3D Grass(32), S-Curve(33)
        [1, 3, 6, 7, 2, 8],  # iy=33
        [0, 5, 3, 2, 9, 5],  # iy=34
    ], dtype=np.int32)
    sc[29:35, 29:35] = hero_grid
    return sc.reshape(-1)


def _rollout_bank_20s(dev: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Load or roll out a 520-frame (20.8 s) real multi-terrain policy bank on `N_SIM=32` envs."""
    cache_path = OUT_DIR / "_bg_4096_bank_20s.npz"
    if cache_path.is_file():
        print(f"[1/3] Loading cached 20 s motion bank from {cache_path.name}...", flush=True)
        d = np.load(cache_path)
        return d["pos_b"], d["quat_b"]

    print(f"[1/3] Rolling out {BANK_FRAMES}-frame ({BANK_FRAMES / VID_FPS:.1f} s) real policy bank (N_SIM={N_SIM})...", flush=True)
    t0 = time.perf_counter()
    model, _ = _load_policy_with_meta(DEFAULT_CKPT, dev)
    model.eval()
    ev = V2MultiTerrainRLEnv(
        n=N_SIM,
        device=dev,
        episode_seconds=26.0,
        physics_dt_s=0.001,
        yaw_action_limit_deg=29.0,
        reward_mode="min_cot",
        terrain_names=V2_TERRAIN_NAMES_4,
        domain_rand=True,
        noise=True,
        seed=2026,
    )
    _pin_4terrain_bench_profiles(ev)
    tids = torch.arange(N_SIM, device=dev, dtype=torch.long) % len(V2_TERRAIN_NAMES_4)
    ev.terrain_id.copy_(tids)
    obs, _, _ = ev.reset()
    ev.terrain_id.copy_(tids)
    w_t = torch.nn.functional.one_hot(tids, num_classes=len(V2_TERRAIN_NAMES_4)).to(dtype=ev.dtype)
    ev._apply_terrain_profile(w_t)

    # 20 warmup policy steps to settle onto authentic steady crawling gaits
    with torch.no_grad():
        for _ in range(20):
            act = model.action(obs)
            obs, _, _, _, _, _, _ = ev.step(act)

    # Record every 2nd 50 Hz sensor tick (25 Hz) over 360 policy steps (1,080 ticks -> 540 frames, keep 520)
    pos_frames: list[np.ndarray] = []
    quat_frames: list[np.ndarray] = []
    tick_idx = 0
    c = ev.core
    with torch.no_grad():
        for st in range(360):
            act = model.action(obs)
            ten_des, yaw_des, u_eff = ev.map_action(act)
            ev.servo_des.copy_(ten_des)
            ev.yaw_des.copy_(yaw_des)
            ev.prev_action.copy_(u_eff.to(dtype=ev.dtype).clamp(-1.0, 1.0))
            for _ in range(ev.ticks_per_action):
                ev._step_actuator_tick(ten_des, yaw_des)
                c.advance_steps(ev.steps_per_tick)
                _apply_overhang_gravity_torques(c, ev.sensor_dt)
                ev._compute_sensors_and_targets(update_dq=True)
                if tick_idx % 2 == 0 and len(pos_frames) < BANK_FRAMES:
                    xp = c.x[:, :12, :3].detach().cpu().numpy().astype(np.float32)
                    qp = c.x[:, :12, 3:7].detach().cpu().numpy().astype(np.float32)
                    pos_frames.append(xp)
                    quat_frames.append(qp)
                tick_idx += 1
            last_frame, _, _, _ = ev._compute_sensors_and_targets(update_dq=False)
            ev.history[:, :-1].copy_(ev.history[:, 1:].clone())
            ev.history[:, -1].copy_(last_frame)
            obs = ev.history.clone()
            if len(pos_frames) >= BANK_FRAMES:
                break
            if (st + 1) % 60 == 0:
                print(f"      Rollout step {st + 1}/360 -> {len(pos_frames)} frames ({time.perf_counter() - t0:.1f} s)", flush=True)

    pos_b = np.stack(pos_frames, axis=0)   # [T, N_SIM, 12, 3]
    quat_b = np.stack(quat_frames, axis=0) # [T, N_SIM, 12, 4]
    # Center XY at frame 0 & ground wheel bottoms cleanly
    com0_xy = pos_b[0, :, :, :2].mean(axis=1, keepdims=True)
    pos_b[:, :, :, :2] -= com0_xy[None, :, :, :]
    z_base = float(np.median(pos_b[:, :, :, 2].min(axis=2))) - 0.076
    pos_b[:, :, :, 2] -= z_base

    max_dy = np.max(np.abs(pos_b[:, :, :, 1].mean(axis=2)), axis=0)
    finite_ok = np.isfinite(pos_b).all(axis=(0, 2, 3)) & np.isfinite(quat_b).all(axis=(0, 2, 3))
    keep = np.where((max_dy < 0.34) & finite_ok)[0]
    if len(keep) < 12:
        order = np.argsort(np.where(finite_ok, max_dy, 1e6))
        keep = order[: min(18, len(order))]
    pos_b = np.ascontiguousarray(pos_b[:, keep], dtype=np.float32)
    quat_b = np.ascontiguousarray(quat_b[:, keep], dtype=np.float32)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, pos_b=pos_b, quat_b=quat_b)
    dx_med = float(np.median(pos_b[-1, :, :, 0].mean(axis=1) - pos_b[0, :, :, 0].mean(axis=1)))
    print(
        f"      Saved {cache_path.name}: {pos_b.shape[0]} frames x {pos_b.shape[1]} trajs "
        f"(median dx={dx_med:.2f} m) in {time.perf_counter() - t0:.1f} s",
        flush=True,
    )
    return pos_b, quat_b


def _pick_video_encoder_args(ffmpeg_exe: str) -> tuple[list[str], str]:
    """Probe hardware h264_nvenc at 3840x2160 with BT.709 tags; fall back to libx264."""
    probe_cmd = [
        ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c=black:s={VID_W}x{VID_H}:d=0.04",
        "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "19",
        "-profile:v", "high", "-level", "5.1", "-pix_fmt", "yuv420p",
        "-f", "null", "-",
    ]
    try:
        rc = subprocess.run(probe_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15).returncode
    except Exception:
        rc = -1
    if rc == 0:
        return [
            "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "19",
            "-b:v", "0", "-maxrate", "45M", "-bufsize", "90M",
            "-profile:v", "high", "-level", "5.1", "-pix_fmt", "yuv420p",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
            "-movflags", "+faststart",
        ], "h264_nvenc"
    return [
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-profile:v", "high", "-level", "5.1", "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        "-movflags", "+faststart",
    ], "libx264"


def _render_4096_video(
    pos_b: np.ndarray,
    quat_b: np.ndarray,
    dev: torch.device,
    *,
    preview_only: bool = False,
) -> tuple[Path, Path, Path]:
    print("[2/3] Preparing real CAD BVHs, 4K textures, optical acrylic pipes & smooth 3D props...", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bvh_nodes, bvh_tris, bvh_node_offs, bvh_tri_offs = _load_or_build_v2_cad_bvhs(dev)
    ex_nodes, ex_tris, ex_node_offs, ex_tri_offs, ex_tri_nrms, gap_bins = _load_or_build_extra_bvhs_v2(dev)
    tex_alb_rgh, tex_nrm = _build_terrain_texture_bank(dev)
    mod = NvrtcModule(FULL_CUDA_SRC, name="bg_4096_worms_4k_nv12", extra_opts=("--use_fast_math",))

    com_y = pos_b[:, :, :, 1].mean(axis=2)
    max_dy = np.max(np.abs(com_y), axis=0)
    keep = np.where((max_dy < 0.34) & np.isfinite(pos_b).all(axis=(0, 2, 3)))[0]
    if len(keep) < 10:
        keep = np.argsort(max_dy)[: min(18, pos_b.shape[1])]
    pos_b = pos_b[:, keep]
    quat_b = quat_b[:, keep]

    # Pick cleanest straightest subset for narrow acrylic pipes & climbing ramps
    straight_ids = np.argsort(np.max(np.abs(pos_b[:, :, :, 1].mean(axis=2)), axis=0))[: max(5, len(keep) // 3)]
    n_bank_t, n_trajs = pos_b.shape[0], pos_b.shape[1]
    pos_bank_t = torch.from_numpy(pos_b).to(device=dev, dtype=torch.float32).contiguous()
    quat_bank_t = torch.from_numpy(quat_b).to(device=dev, dtype=torch.float32).contiguous()

    sc_np = _build_bay_scenarios()
    bay_scenario_t = torch.from_numpy(sc_np).to(device=dev, dtype=torch.int32).contiguous()
    is_guided_np = (sc_np >= 5)
    is_pipe_t = torch.from_numpy((sc_np >= 5) & (sc_np <= 8)).to(device=dev)
    is_ramp_t = torch.from_numpy(sc_np == 9).to(device=dev)

    # Exact bay pipe variant matching CUDA `pipe_variant(sc, ix, iy)`
    ix_int = np.tile(np.arange(GRID_X, dtype=np.int32), GRID_Y)
    iy_int = np.repeat(np.arange(GRID_Y, dtype=np.int32), GRID_X)
    pv_np = np.zeros(N_ROBOTS, dtype=np.int32)
    pv_np[sc_np == 6] = 1
    pv_np[sc_np == 7] = 2
    pv_np[sc_np == 8] = np.where(((ix_int + iy_int) & 1)[sc_np == 8] != 0, 4, 3)
    pv_t = torch.from_numpy(pv_np).to(device=dev, dtype=torch.int32)
    pv_seg = pv_t[:, None].expand(-1, 6)
    is_lduct_t = (pv_t == 3)
    is_circ_pipe_t = is_pipe_t & (~is_lduct_t)

    rng = np.random.default_rng(202612)
    traj_arr = rng.integers(0, n_trajs, size=N_ROBOTS)
    traj_arr[is_guided_np] = rng.choice(straight_ids, size=int(is_guided_np.sum()))
    traj_ids = torch.from_numpy(traj_arr).to(device=dev, dtype=torch.long)
    max_phase = max(1, min(20, max(1, n_bank_t - 498)))
    phase_offs = torch.from_numpy(rng.integers(0, max_phase + 1, size=N_ROBOTS)).to(device=dev, dtype=torch.long)

    ix_arr = np.tile(np.arange(GRID_X, dtype=np.float32), GRID_Y)
    iy_arr = np.repeat(np.arange(GRID_Y, dtype=np.float32), GRID_X)
    slots_x = torch.from_numpy((ix_arr - 31.5) * CELL_X).to(device=dev)
    slots_y = torch.from_numpy((iy_arr - 31.5) * CELL_Y).to(device=dev)
    grid_ox = -32.0 * CELL_X
    grid_oy = -32.0 * CELL_Y

    # +7.0° pitch quaternion around Y for plates riding up the climbing ramp
    th_p = math.radians(7.0)
    cp_r, sp_r = math.cos(0.5 * th_p), math.sin(0.5 * th_p)
    tan_ramp = math.tan(th_p)

    out_rgb_gpu = torch.empty((VID_H, VID_W, 3), device=dev, dtype=torch.uint8)
    n_slots = 4
    nv12_shape = (VID_H * 3 // 2, VID_W)
    out_nv12_gpu = [torch.empty(nv12_shape, device=dev, dtype=torch.uint8) for _ in range(n_slots)]
    pinned_nv12 = [torch.empty(nv12_shape, device="cpu", dtype=torch.uint8, pin_memory=True) for _ in range(n_slots)]
    pinned_mvs = [memoryview(t.numpy()) for t in pinned_nv12]
    ev_render = [torch.cuda.Event() for _ in range(n_slots)]
    ev_copy = [torch.cuda.Event() for _ in range(n_slots)]
    copy_stream = torch.cuda.Stream(device=dev)
    slot_sem = threading.Semaphore(n_slots)
    write_q: queue.Queue[int | None] = queue.Queue()
    writer_err: list[BaseException] = []

    pos_all = torch.empty((N_ROBOTS, 12, 3), device=dev, dtype=torch.float32)
    quat_all = torch.empty((N_ROBOTS, 12, 4), device=dev, dtype=torch.float32)
    aabb_all = torch.empty((N_ROBOTS, 4), device=dev, dtype=torch.float32)

    mp4_path = OUT_DIR / "bg_4096_worms_training_4k.mp4"
    poster_path = OUT_DIR / "bg_4096_worms_poster_4k.png"
    qa_path = OUT_DIR / "bg_4096_worms_qa_4k.png"

    proc = None
    writer_thr: threading.Thread | None = None
    if not preview_only:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        enc_args, enc_name = _pick_video_encoder_args(ffmpeg_exe)
        print(f"      4K async NV12 pipeline -> {enc_name} ({VID_W}x{VID_H} @ {VID_FPS} fps, {OUT_FRAMES} frames)", flush=True)
        cmd = [
            ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "nv12", "-s", f"{VID_W}x{VID_H}", "-r", str(VID_FPS),
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
            "-i", "-", *enc_args, str(mp4_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, bufsize=16 * 1024 * 1024)
        assert proc.stdin is not None
        stdin_pipe = proc.stdin

        def _writer_loop() -> None:
            while True:
                item = write_q.get()
                if item is None:
                    return
                try:
                    ev_copy[item].synchronize()
                    stdin_pipe.write(pinned_mvs[item])
                except BaseException as exc:
                    writer_err.append(exc)
                finally:
                    slot_sem.release()

        writer_thr = threading.Thread(target=_writer_loop, daemon=True)
        writer_thr.start()

    fov_y_deg = 36.0
    tan_half = math.tan(0.5 * math.radians(fov_y_deg))
    grid_blk = ((VID_W + 15) // 16, (VID_H + 15) // 16, 1)
    thr_blk = (16, 16, 1)

    frame_list = [0, 220] if preview_only else list(range(OUT_FRAMES))
    qa_indices = [0, 165, 330, OUT_FRAMES - 1]
    qa_set = set(qa_indices) | {220}
    qa_snaps: dict[int, np.ndarray] = {}
    t0 = time.perf_counter()
    tf_span = float(max(1, n_bank_t - 22))
    default_stream = torch.cuda.current_stream(device=dev)

    try:
        for step_i, fi in enumerate(frame_list):
            tf = float(fi) * (tf_span / float(OUT_FRAMES - 1))
            ti0 = int(tf)
            alpha = tf - float(ti0)
            idx0 = (ti0 + phase_offs).clamp(0, n_bank_t - 1)
            idx1 = (ti0 + 1 + phase_offs).clamp(0, n_bank_t - 1)
            p_raw = (1.0 - alpha) * pos_bank_t[idx0, traj_ids] + alpha * pos_bank_t[idx1, traj_ids]
            q0 = quat_bank_t[idx0, traj_ids]
            q1 = quat_bank_t[idx1, traj_ids]
            dot_q = (q0 * q1).sum(dim=-1, keepdim=True)
            q1 = torch.where(dot_q < 0.0, -q1, q1)
            q_raw = (1.0 - alpha) * q0 + alpha * q1
            q_raw = q_raw / q_raw.norm(dim=-1, keepdim=True).clamp_min(1e-6)

            p_com = p_raw.mean(dim=1, keepdim=True)  # [4096, 1, 3]
            prog_x = p_com[:, 0, 0]

            # Extract authentic longitudinal peristaltic arc-length wave for pipe & ramp bays
            ds = torch.linalg.vector_norm(p_raw[:, 1:, :] - p_raw[:, :-1, :], dim=-1)  # [4096, 11]
            s_rel = torch.cat((torch.zeros((N_ROBOTS, 1), device=dev, dtype=torch.float32), torch.cumsum(ds, dim=1)), dim=1)
            s_c = s_rel - s_rel.mean(dim=1, keepdim=True)  # tail < 0, head > 0

            # Segment midpoints & exact axial cage gaps so elastica strips stay un-twisted on curves
            s_seg_mid = 0.5 * (s_c[:, 0::2] + s_c[:, 1::2])  # [4096, 6]
            gap_s = ds[:, 0::2]                              # [4096, 6]

            # Natural terrain bays: preserve authentic RL snake yaw/motion, clamped inside bay
            x_nat = (p_raw[:, :, 0] - p_com[:, :, 0]) + (prog_x * 0.55).clamp(-0.55, 0.55)[:, None] + slots_x[:, None]
            y_nat = (p_raw[:, :, 1] - p_com[:, :, 1]) + (p_com[:, 0, 1] * 0.72).clamp(-0.26, 0.26)[:, None] + slots_y[:, None]

            # Pipe bays: curve-following pure-axial kinematics along shared exact centerline
            s_adv_std = (-prog_x * 0.44).clamp(0.0, 1.05)
            s_adv_lduct = (-prog_x * 0.44).clamp(0.0, 0.62)
            s_adv_pipe = torch.where(is_lduct_t, s_adv_lduct, s_adv_std)
            s_mid = (-0.18 + s_adv_pipe)[:, None] + s_seg_mid  # [4096, 6]
            cx_l, cy_l, tx_l, ty_l = _eval_pipe_centerline_torch(pv_seg, s_mid)
            pa_x = slots_x[:, None] + cx_l - 0.5 * gap_s * tx_l
            pa_y = slots_y[:, None] + cy_l - 0.5 * gap_s * ty_l
            pb_x = slots_x[:, None] + cx_l + 0.5 * gap_s * tx_l
            pb_y = slots_y[:, None] + cy_l + 0.5 * gap_s * ty_l
            x_pipe = torch.stack((pa_x, pb_x), dim=2).reshape(N_ROBOTS, 12)
            y_pipe = torch.stack((pa_y, pb_y), dim=2).reshape(N_ROBOTS, 12)

            # Tangent-aligned yaw (robot local -X is forward -> yaw = atan2(-ty, -tx))
            yaw_seg = torch.atan2(-ty_l, -tx_l)
            qz_s = torch.sin(0.5 * yaw_seg)
            qw_s = torch.cos(0.5 * yaw_seg)
            zeros_s = torch.zeros_like(qz_s)
            q_seg = torch.stack((zeros_s, zeros_s, qz_s, qw_s), dim=-1)  # [4096, 6, 4]
            q_pipe = q_seg[:, :, None, :].expand(-1, -1, 2, -1).reshape(N_ROBOTS, 12, 4)

            # Smooth Z transition inside circular pipes (0.078 -> 0.094 m) for uniform radial clearance
            s_plate = (-0.18 + s_adv_pipe)[:, None] + s_c
            t_in = ((s_plate + 0.08) / 0.16).clamp(0.0, 1.0)
            t_in = t_in * t_in * (3.0 - 2.0 * t_in)
            z_pipe_circ = 0.078 + 0.016 * t_in
            z_pipe = torch.where(is_lduct_t[:, None], torch.full_like(s_plate, 0.078), z_pipe_circ)

            # 7° climbing ramp bays: straight pure-axial peristaltic spine centered at y=slot_y
            s_adv_ramp = (-prog_x * 0.55).clamp(0.0, 1.05)
            x_ramp = slots_x[:, None] + 0.50 - s_adv_ramp[:, None] - s_c
            y_ramp = slots_y[:, None].expand(-1, 12)
            x_bot = slots_x[:, None] + 1.20
            z_ramp_off = ((x_bot - x_ramp) * tan_ramp).clamp(0.0, 2.55 * tan_ramp)
            on_ramp = is_ramp_t[:, None] & (x_ramp < x_bot) & (x_ramp > slots_x[:, None] - 1.38)
            z_ramp = 0.078 + torch.where(on_ramp, z_ramp_off, torch.zeros_like(z_ramp_off))
            q_flat = torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev, dtype=torch.float32).view(1, 1, 4).expand(N_ROBOTS, 12, 4)
            q_pitch_only = torch.tensor([0.0, sp_r, 0.0, cp_r], device=dev, dtype=torch.float32).view(1, 1, 4).expand(N_ROBOTS, 12, 4)
            q_ramp = torch.where(on_ramp[..., None], q_pitch_only, q_flat)

            px = torch.where(is_pipe_t[:, None], x_pipe, torch.where(is_ramp_t[:, None], x_ramp, x_nat))
            py = torch.where(is_pipe_t[:, None], y_pipe, torch.where(is_ramp_t[:, None], y_ramp, y_nat))
            pz = torch.where(is_pipe_t[:, None], z_pipe, torch.where(is_ramp_t[:, None], z_ramp, p_raw[:, :, 2]))
            q_final = torch.where(is_pipe_t[:, None, None], q_pipe, torch.where(is_ramp_t[:, None, None], q_ramp, q_raw))

            pos_all[:, :, 0] = px
            pos_all[:, :, 1] = py
            pos_all[:, :, 2] = pz
            quat_all.copy_(q_final)

            aabb_all[:, 0] = px.min(dim=1).values - 0.24
            aabb_all[:, 1] = px.max(dim=1).values + 0.18
            aabb_all[:, 2] = py.min(dim=1).values - 0.16
            aabb_all[:, 3] = py.max(dim=1).values + 0.16

            # Ultra-slow quintic-eased oblique front-3/4 drift & graceful mid-range pull-back over 20.0 s
            u = float(fi) / float(OUT_FRAMES - 1)
            u_slow = math.pow(u, 1.30)
            ease = (u_slow ** 3) * (u_slow * (6.0 * u_slow - 15.0) + 10.0)
            drift_x = 1.6 * u
            drift_y = 0.8 * u
            tgt = np.array([0.55 + drift_x + ease * 8.5, 0.45 + drift_y + ease * 2.2, 0.12], dtype=np.float32)
            off_close = np.array([-3.60, -3.75, 1.78], dtype=np.float32)
            off_wide = np.array([-22.5, -14.5, 11.8], dtype=np.float32)
            eye = tgt + (1.0 - ease) * off_close + ease * off_wide

            fwd = tgt - eye
            fwd = fwd / np.linalg.norm(fwd)
            world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            right = np.cross(fwd, world_up)
            right = right / np.linalg.norm(right)
            up = np.cross(right, fwd)

            slot = step_i % n_slots
            if not preview_only:
                slot_sem.acquire()
                if writer_err:
                    raise writer_err[0]
            need_rgb = 1 if (preview_only or fi in qa_set) else 0

            mod.launch(
                "render_4096_worms",
                grid_blk, thr_blk,
                [
                    _ptr_val(out_rgb_gpu), _ptr_val(out_nv12_gpu[slot]),
                    ctypes.c_int(need_rgb),
                    ctypes.c_int(VID_W), ctypes.c_int(VID_H),
                    ctypes.c_float(float(eye[0])), ctypes.c_float(float(eye[1])), ctypes.c_float(float(eye[2])),
                    ctypes.c_float(float(right[0])), ctypes.c_float(float(right[1])), ctypes.c_float(float(right[2])),
                    ctypes.c_float(float(up[0])), ctypes.c_float(float(up[1])), ctypes.c_float(float(up[2])),
                    ctypes.c_float(float(fwd[0])), ctypes.c_float(float(fwd[1])), ctypes.c_float(float(fwd[2])),
                    ctypes.c_float(float(tan_half)),
                    ctypes.c_float(float(grid_ox)), ctypes.c_float(float(grid_oy)),
                    ctypes.c_float(float(CELL_X)), ctypes.c_float(float(CELL_Y)),
                    _ptr_val(pos_all), _ptr_val(quat_all), _ptr_val(aabb_all),
                    _ptr_val(bvh_nodes), _ptr_val(bvh_tris),
                    _ptr_val(bvh_node_offs), _ptr_val(bvh_tri_offs),
                    _ptr_val(tex_alb_rgh), _ptr_val(tex_nrm),
                    _ptr_val(ex_nodes), _ptr_val(ex_tris),
                    _ptr_val(ex_node_offs), _ptr_val(ex_tri_offs),
                    _ptr_val(ex_tri_nrms), _ptr_val(gap_bins),
                    _ptr_val(bay_scenario_t),
                ],
            )
            if preview_only:
                t_f0 = time.perf_counter()
                torch.cuda.synchronize()
                t_gpu = time.perf_counter()
                rgb = out_rgb_gpu.cpu().numpy()
                gpu_ms = (t_gpu - t_f0) * 1000.0
                p_full = OUT_DIR / f"_tmp_4k_f{fi}.png"
                p_crop = OUT_DIR / f"_tmp_4k_crop_f{fi}.png"
                im = Image.fromarray(rgb, mode="RGB")
                im.save(p_full)
                if fi == 0:
                    im.crop((680, 760, 2600, 1840)).save(p_crop)
                else:
                    im.crop((820, 540, 2740, 1620)).save(p_crop)
                print(f"      Preview frame {fi} saved (sync={gpu_ms:.0f} ms, total={time.perf_counter() - t_f0:.2f} s/frame)", flush=True)
                continue

            ev_render[slot].record(default_stream)
            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(ev_render[slot])
                pinned_nv12[slot].copy_(out_nv12_gpu[slot], non_blocking=True)
                ev_copy[slot].record(copy_stream)
            write_q.put(slot)

            if need_rgb:
                rgb = out_rgb_gpu.cpu().numpy()
                if fi == 220:
                    Image.fromarray(rgb, mode="RGB").save(poster_path)
                if fi in qa_indices:
                    qa_snaps[fi] = rgb.copy()
            if (fi + 1) % 50 == 0 or fi == 0:
                elapsed = time.perf_counter() - t0
                print(f"      Frame {fi + 1}/{OUT_FRAMES} ({elapsed:.1f} s, {elapsed / (fi + 1):.3f} s/f)", flush=True)
    finally:
        if writer_thr is not None:
            write_q.put(None)
            writer_thr.join()

    if preview_only:
        print(f"[3/3] Preview complete in {time.perf_counter() - t0:.1f} s", flush=True)
        return mp4_path, poster_path, qa_path

    if writer_err:
        raise writer_err[0]
    assert proc is not None and proc.stdin is not None
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed (exit {rc})")

    tw, th = 1280, 720
    sheet = Image.new("RGB", (2 * tw + 30, 2 * th + 70), (242, 245, 249))
    draw = ImageDraw.Draw(sheet)
    for idx_q, fi in enumerate(qa_indices):
        r, c_i = divmod(idx_q, 2)
        ox = 10 + c_i * (tw + 10)
        oy = 30 + r * (th + 35)
        sheet.paste(Image.fromarray(qa_snaps[fi], mode="RGB").resize((tw, th), Image.Resampling.LANCZOS), (ox, oy))
        draw.text((ox + 8, oy - 20), f"4K 4,096 Multi-Scenario Real-CAD (3840x2160)  |  t = {fi / VID_FPS:.1f} s", fill=(15, 23, 42))
    sheet.save(qa_path)

    print(
        f"[3/3] Done! Saved {mp4_path.name} ({mp4_path.stat().st_size:,} B) in {time.perf_counter() - t0:.1f} s",
        flush=True,
    )
    return mp4_path, poster_path, qa_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview-only", action="store_true", help="Render t=0 and t=8.8 s 4K look-dev previews only.")
    args = parser.parse_args()
    dev = torch.device("cuda")
    pos_b, quat_b = _rollout_bank_20s(dev)
    _render_4096_video(pos_b, quat_b, dev, preview_only=bool(args.preview_only))


if __name__ == "__main__":
    main()
