"""Python AST -> CUDA C++ Kernel Compiler & Source-to-Source Reverse-Mode Auto-Diff (`flexgraph.warp.codegen`).

Compiles Python functions decorated with ``@fg_kernel`` and ``@fg_func`` into
specialized CUDA C++ translation units targeting ``serpworm.physics.rom_nvrtc.NvrtcModule``
(zero ``nvcc``, native Blackwell ``sm_120`` CUBIN execution).

Architecture:
  1. Source capture & namespace resolution (handles module globals, closure freevars,
     stringified ``from __future__ import annotations``, and ``wp.op(...)`` module calls).
  2. Single-exit return normalization (structured ``if/else`` lowering for early returns).
  3. Typed SSA IR lowering with phi-merges for ``if / elif / else`` and loop-carried
     state tracking for counted ``for i in range(...)`` loops.
  4. Forward codegen (``<name>_fwd``) + exact source-to-source reverse-mode adjoint
     codegen (``<name>_bwd``) with strided loop checkpointing (bounded local memory,
     O(N) replay for <= 64 iterations, exact for arbitrary trip counts), adjoint
     ``@fg_func`` device helpers, and ``atomicAdd`` scatter-add for gather read gradients.
  5. Monotonic content-addressed compilation cache (source SHA-256 + resolved types +
     dim rank + precision + diff/fast_math flags — never raw ``data_ptr()`` or ``id()``).
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import math
import re
import textwrap
from dataclasses import dataclass, field
from typing import Any, Callable

from flexgraph.warp.types import (
    BOOL_,
    FLOAT32,
    FLOAT64,
    INT32,
    MAT33,
    QUAT,
    REAL_T,
    TRANSFORM,
    UINT32,
    VEC2,
    VEC3,
    VEC4,
    ArrayType,
    MatrixType,
    QuatType,
    ScalarType,
    TransformType,
    VectorType,
    WarpType,
    _TypeSymbol,
    resolve_type,
    specialize_type,
)

__all__ = [
    'WarpCompileError',
    'KernelParamSpec',
    'CompiledSource',
    'FuncDef',
    'KernelDef',
    'fg_func',
    'fg_kernel',
    'compile_kernel_source',
]


class WarpCompileError(RuntimeError):
    """Raised when a ``@fg_kernel`` or ``@fg_func`` fails parsing, type checking, or codegen."""


# ---------------------------------------------------------------------------
# CUDA C++ Device Runtime & Exact Adjoint Library Preamble
# ---------------------------------------------------------------------------
_CUDA_RUNTIME_PREAMBLE = r"""
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;

#if FG_USE_FP64
typedef double real_t;
#define R(x) ((double)(x))
#define r_sqrt(x) sqrt(x)
#define r_sin(x) sin(x)
#define r_cos(x) cos(x)
#define r_tan(x) tan(x)
#define r_asin(x) asin(x)
#define r_acos(x) acos(x)
#define r_atan2(y, x) atan2(y, x)
#define r_exp(x) exp(x)
#define r_log(x) log(x)
#define r_tanh(x) tanh(x)
#define r_pow(a, b) pow(a, b)
#define r_abs(x) fabs(x)
#define r_min(a, b) fmin(a, b)
#define r_max(a, b) fmax(a, b)
#define r_floor(x) floor(x)
#define r_ceil(x) ceil(x)
#define FG_EPS_NORM 1e-15
#define FG_EPS_SQRT 1e-30
#define FG_EPS_DET  1e-18
#else
typedef float real_t;
#define R(x) ((float)(x))
#define r_sqrt(x) sqrtf(x)
#define r_sin(x) sinf(x)
#define r_cos(x) cosf(x)
#define r_tan(x) tanf(x)
#define r_asin(x) asinf(x)
#define r_acos(x) acosf(x)
#define r_atan2(y, x) atan2f(y, x)
#define r_exp(x) expf(x)
#define r_log(x) logf(x)
#define r_tanh(x) tanhf(x)
#define r_pow(a, b) powf(a, b)
#define r_abs(x) fabsf(x)
#define r_min(a, b) fminf(a, b)
#define r_max(a, b) fmaxf(a, b)
#define r_floor(x) floorf(x)
#define r_ceil(x) ceilf(x)
#define FG_EPS_NORM 1e-12f
#define FG_EPS_SQRT 1e-24f
#define FG_EPS_DET  1e-12f
#endif

// ---------------------------------------------------------------------------
// POD Vector / Matrix / Quaternion / SE(3) Transform / Array Structs
// ---------------------------------------------------------------------------
struct fg_vec2 { real_t x, y; };
struct fg_vec3 { real_t x, y, z; };
struct fg_vec4 { real_t x, y, z, w; };
struct fg_quat { real_t x, y, z, w; };
struct fg_mat33 { real_t m[9]; };
struct fg_transform { fg_vec3 p; fg_quat q; };

static_assert(sizeof(fg_vec2) == 2 * sizeof(real_t), "fg_vec2 layout");
static_assert(sizeof(fg_vec3) == 3 * sizeof(real_t), "fg_vec3 layout");
static_assert(sizeof(fg_vec4) == 4 * sizeof(real_t), "fg_vec4 layout");
static_assert(sizeof(fg_quat) == 4 * sizeof(real_t), "fg_quat layout");
static_assert(sizeof(fg_mat33) == 9 * sizeof(real_t), "fg_mat33 layout");
static_assert(sizeof(fg_transform) == 7 * sizeof(real_t), "fg_transform layout");

template <typename T> struct fg_array1d { T* data; int32_t shape0; };
template <typename T> struct fg_array2d { T* data; int32_t shape0; int32_t shape1; };
template <typename T> struct fg_array3d { T* data; int32_t shape0; int32_t shape1; int32_t shape2; };

// ---------------------------------------------------------------------------
// Zero-initializers & Generic Adjoint Accumulation
// ---------------------------------------------------------------------------
template <typename T> __device__ __forceinline__ T fg_zero();
template <> __device__ __forceinline__ float fg_zero<float>() { return 0.0f; }
template <> __device__ __forceinline__ double fg_zero<double>() { return 0.0; }
template <> __device__ __forceinline__ int32_t fg_zero<int32_t>() { return 0; }
template <> __device__ __forceinline__ uint32_t fg_zero<uint32_t>() { return 0u; }
template <> __device__ __forceinline__ bool fg_zero<bool>() { return false; }
template <> __device__ __forceinline__ fg_vec2 fg_zero<fg_vec2>() { return fg_vec2{R(0.0), R(0.0)}; }
template <> __device__ __forceinline__ fg_vec3 fg_zero<fg_vec3>() { return fg_vec3{R(0.0), R(0.0), R(0.0)}; }
template <> __device__ __forceinline__ fg_vec4 fg_zero<fg_vec4>() { return fg_vec4{R(0.0), R(0.0), R(0.0), R(0.0)}; }
template <> __device__ __forceinline__ fg_quat fg_zero<fg_quat>() { return fg_quat{R(0.0), R(0.0), R(0.0), R(0.0)}; }
template <> __device__ __forceinline__ fg_mat33 fg_zero<fg_mat33>() {
    fg_mat33 r;
    #pragma unroll
    for (int i = 0; i < 9; ++i) r.m[i] = R(0.0);
    return r;
}
template <> __device__ __forceinline__ fg_transform fg_zero<fg_transform>() {
    return fg_transform{fg_zero<fg_vec3>(), fg_zero<fg_quat>()};
}

__device__ __forceinline__ void fg_acc(float& d, float v) { d += v; }
__device__ __forceinline__ void fg_acc(double& d, double v) { d += v; }
__device__ __forceinline__ void fg_acc(int32_t& d, int32_t v) { d += v; }
__device__ __forceinline__ void fg_acc(uint32_t& d, uint32_t v) { d += v; }
__device__ __forceinline__ void fg_acc(fg_vec2& d, fg_vec2 v) { d.x += v.x; d.y += v.y; }
__device__ __forceinline__ void fg_acc(fg_vec3& d, fg_vec3 v) { d.x += v.x; d.y += v.y; d.z += v.z; }
__device__ __forceinline__ void fg_acc(fg_vec4& d, fg_vec4 v) { d.x += v.x; d.y += v.y; d.z += v.z; d.w += v.w; }
__device__ __forceinline__ void fg_acc(fg_quat& d, fg_quat v) { d.x += v.x; d.y += v.y; d.z += v.z; d.w += v.w; }
__device__ __forceinline__ void fg_acc(fg_mat33& d, fg_mat33 v) {
    #pragma unroll
    for (int i = 0; i < 9; ++i) d.m[i] += v.m[i];
}
__device__ __forceinline__ void fg_acc(fg_transform& d, fg_transform v) {
    fg_acc(d.p, v.p); fg_acc(d.q, v.q);
}

// ---------------------------------------------------------------------------
// Atomic Add (Scalar + Double CAS fallback for < sm_60 + Composite Types)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float fg_atomic_add_raw(float* addr, float val) {
    return atomicAdd(addr, val);
}
__device__ __forceinline__ int32_t fg_atomic_add_raw(int32_t* addr, int32_t val) {
    return atomicAdd(addr, val);
}
__device__ __forceinline__ uint32_t fg_atomic_add_raw(uint32_t* addr, uint32_t val) {
    return atomicAdd(addr, val);
}
__device__ __forceinline__ double fg_atomic_add_raw(double* addr, double val) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
    return atomicAdd(addr, val);
#else
    unsigned long long int* address_as_ull = (unsigned long long int*)addr;
    unsigned long long int old = *address_as_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
    return __longlong_as_double(old);
#endif
}

__device__ __forceinline__ float fg_atomic_add_val(float* p, float v) { return fg_atomic_add_raw(p, v); }
__device__ __forceinline__ double fg_atomic_add_val(double* p, double v) { return fg_atomic_add_raw(p, v); }
__device__ __forceinline__ int32_t fg_atomic_add_val(int32_t* p, int32_t v) { return fg_atomic_add_raw(p, v); }
__device__ __forceinline__ uint32_t fg_atomic_add_val(uint32_t* p, uint32_t v) { return fg_atomic_add_raw(p, v); }
__device__ __forceinline__ fg_vec2 fg_atomic_add_val(fg_vec2* p, fg_vec2 v) {
    return fg_vec2{fg_atomic_add_raw(&p->x, v.x), fg_atomic_add_raw(&p->y, v.y)};
}
__device__ __forceinline__ fg_vec3 fg_atomic_add_val(fg_vec3* p, fg_vec3 v) {
    return fg_vec3{fg_atomic_add_raw(&p->x, v.x), fg_atomic_add_raw(&p->y, v.y), fg_atomic_add_raw(&p->z, v.z)};
}
__device__ __forceinline__ fg_vec4 fg_atomic_add_val(fg_vec4* p, fg_vec4 v) {
    return fg_vec4{fg_atomic_add_raw(&p->x, v.x), fg_atomic_add_raw(&p->y, v.y), fg_atomic_add_raw(&p->z, v.z), fg_atomic_add_raw(&p->w, v.w)};
}
__device__ __forceinline__ fg_quat fg_atomic_add_val(fg_quat* p, fg_quat v) {
    return fg_quat{fg_atomic_add_raw(&p->x, v.x), fg_atomic_add_raw(&p->y, v.y), fg_atomic_add_raw(&p->z, v.z), fg_atomic_add_raw(&p->w, v.w)};
}
__device__ __forceinline__ fg_mat33 fg_atomic_add_val(fg_mat33* p, fg_mat33 v) {
    fg_mat33 out;
    #pragma unroll
    for (int i = 0; i < 9; ++i) out.m[i] = fg_atomic_add_raw(&p->m[i], v.m[i]);
    return out;
}
__device__ __forceinline__ fg_transform fg_atomic_add_val(fg_transform* p, fg_transform v) {
    return fg_transform{fg_atomic_add_val(&p->p, v.p), fg_atomic_add_val(&p->q, v.q)};
}

__device__ __forceinline__ void fg_adj_atomic_add(float* p, float v) { if (v != 0.0f) fg_atomic_add_raw(p, v); }
__device__ __forceinline__ void fg_adj_atomic_add(double* p, double v) { if (v != 0.0) fg_atomic_add_raw(p, v); }
__device__ __forceinline__ void fg_adj_atomic_add(fg_vec2* p, fg_vec2 v) {
    fg_adj_atomic_add(&p->x, v.x); fg_adj_atomic_add(&p->y, v.y);
}
__device__ __forceinline__ void fg_adj_atomic_add(fg_vec3* p, fg_vec3 v) {
    fg_adj_atomic_add(&p->x, v.x); fg_adj_atomic_add(&p->y, v.y); fg_adj_atomic_add(&p->z, v.z);
}
__device__ __forceinline__ void fg_adj_atomic_add(fg_vec4* p, fg_vec4 v) {
    fg_adj_atomic_add(&p->x, v.x); fg_adj_atomic_add(&p->y, v.y); fg_adj_atomic_add(&p->z, v.z); fg_adj_atomic_add(&p->w, v.w);
}
__device__ __forceinline__ void fg_adj_atomic_add(fg_quat* p, fg_quat v) {
    fg_adj_atomic_add(&p->x, v.x); fg_adj_atomic_add(&p->y, v.y); fg_adj_atomic_add(&p->z, v.z); fg_adj_atomic_add(&p->w, v.w);
}
__device__ __forceinline__ void fg_adj_atomic_add(fg_mat33* p, fg_mat33 v) {
    #pragma unroll
    for (int i = 0; i < 9; ++i) fg_adj_atomic_add(&p->m[i], v.m[i]);
}
__device__ __forceinline__ void fg_adj_atomic_add(fg_transform* p, fg_transform v) {
    fg_adj_atomic_add(&p->p, v.p); fg_adj_atomic_add(&p->q, v.q);
}

// ---------------------------------------------------------------------------
// Component Indexing & Constructors
// ---------------------------------------------------------------------------
__device__ __forceinline__ real_t fg_get_comp(fg_vec2 v, int32_t k) { return (k == 0) ? v.x : v.y; }
__device__ __forceinline__ real_t fg_get_comp(fg_vec3 v, int32_t k) { return (k == 0) ? v.x : ((k == 1) ? v.y : v.z); }
__device__ __forceinline__ real_t fg_get_comp(fg_vec4 v, int32_t k) { return (k == 0) ? v.x : ((k == 1) ? v.y : ((k == 2) ? v.z : v.w)); }
__device__ __forceinline__ real_t fg_get_comp(fg_quat v, int32_t k) { return (k == 0) ? v.x : ((k == 1) ? v.y : ((k == 2) ? v.z : v.w)); }

__device__ __forceinline__ void fg_add_comp(fg_vec2& v, int32_t k, real_t a) { if (k == 0) v.x += a; else if (k == 1) v.y += a; }
__device__ __forceinline__ void fg_add_comp(fg_vec3& v, int32_t k, real_t a) { if (k == 0) v.x += a; else if (k == 1) v.y += a; else if (k == 2) v.z += a; }
__device__ __forceinline__ void fg_add_comp(fg_vec4& v, int32_t k, real_t a) { if (k == 0) v.x += a; else if (k == 1) v.y += a; else if (k == 2) v.z += a; else if (k == 3) v.w += a; }
__device__ __forceinline__ void fg_add_comp(fg_quat& v, int32_t k, real_t a) { if (k == 0) v.x += a; else if (k == 1) v.y += a; else if (k == 2) v.z += a; else if (k == 3) v.w += a; }

// ---------------------------------------------------------------------------
// Basic Arithmetic Operators (Forward + Adjoint)
// ---------------------------------------------------------------------------
__device__ __forceinline__ real_t fg_neg(real_t a) { return -a; }
__device__ __forceinline__ int32_t fg_neg(int32_t a) { return -a; }
__device__ __forceinline__ fg_vec2 fg_neg(fg_vec2 a) { return fg_vec2{-a.x, -a.y}; }
__device__ __forceinline__ fg_vec3 fg_neg(fg_vec3 a) { return fg_vec3{-a.x, -a.y, -a.z}; }
__device__ __forceinline__ fg_vec4 fg_neg(fg_vec4 a) { return fg_vec4{-a.x, -a.y, -a.z, -a.w}; }
__device__ __forceinline__ fg_quat fg_neg(fg_quat a) { return fg_quat{-a.x, -a.y, -a.z, -a.w}; }
__device__ __forceinline__ fg_mat33 fg_neg(fg_mat33 a) {
    fg_mat33 r;
    #pragma unroll
    for (int i = 0; i < 9; ++i) r.m[i] = -a.m[i];
    return r;
}

__device__ __forceinline__ real_t fg_add(real_t a, real_t b) { return a + b; }
__device__ __forceinline__ int32_t fg_add(int32_t a, int32_t b) { return a + b; }
__device__ __forceinline__ uint32_t fg_add(uint32_t a, uint32_t b) { return a + b; }
__device__ __forceinline__ fg_vec2 fg_add(fg_vec2 a, fg_vec2 b) { return fg_vec2{a.x + b.x, a.y + b.y}; }
__device__ __forceinline__ fg_vec3 fg_add(fg_vec3 a, fg_vec3 b) { return fg_vec3{a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ __forceinline__ fg_vec4 fg_add(fg_vec4 a, fg_vec4 b) { return fg_vec4{a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; }
__device__ __forceinline__ fg_quat fg_add(fg_quat a, fg_quat b) { return fg_quat{a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w}; }
__device__ __forceinline__ fg_mat33 fg_add(fg_mat33 a, fg_mat33 b) {
    fg_mat33 r;
    #pragma unroll
    for (int i = 0; i < 9; ++i) r.m[i] = a.m[i] + b.m[i];
    return r;
}

__device__ __forceinline__ real_t fg_sub(real_t a, real_t b) { return a - b; }
__device__ __forceinline__ int32_t fg_sub(int32_t a, int32_t b) { return a - b; }
__device__ __forceinline__ uint32_t fg_sub(uint32_t a, uint32_t b) { return a - b; }
__device__ __forceinline__ fg_vec2 fg_sub(fg_vec2 a, fg_vec2 b) { return fg_vec2{a.x - b.x, a.y - b.y}; }
__device__ __forceinline__ fg_vec3 fg_sub(fg_vec3 a, fg_vec3 b) { return fg_vec3{a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ __forceinline__ fg_vec4 fg_sub(fg_vec4 a, fg_vec4 b) { return fg_vec4{a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w}; }
__device__ __forceinline__ fg_quat fg_sub(fg_quat a, fg_quat b) { return fg_quat{a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w}; }
__device__ __forceinline__ fg_mat33 fg_sub(fg_mat33 a, fg_mat33 b) {
    fg_mat33 r;
    #pragma unroll
    for (int i = 0; i < 9; ++i) r.m[i] = a.m[i] - b.m[i];
    return r;
}

// Dot products
__device__ __forceinline__ real_t fg_dot(fg_vec2 a, fg_vec2 b) { return a.x * b.x + a.y * b.y; }
__device__ __forceinline__ real_t fg_dot(fg_vec3 a, fg_vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ real_t fg_dot(fg_vec4 a, fg_vec4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
__device__ __forceinline__ real_t fg_dot(fg_quat a, fg_quat b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
__device__ __forceinline__ real_t fg_mat33_frob_dot(fg_mat33 a, fg_mat33 b) {
    real_t s = R(0.0);
    #pragma unroll
    for (int i = 0; i < 9; ++i) s += a.m[i] * b.m[i];
    return s;
}

// Multiplication overloads
__device__ __forceinline__ real_t fg_mul(real_t a, real_t b) { return a * b; }
__device__ __forceinline__ int32_t fg_mul(int32_t a, int32_t b) { return a * b; }
__device__ __forceinline__ uint32_t fg_mul(uint32_t a, uint32_t b) { return a * b; }
__device__ __forceinline__ fg_vec2 fg_mul(fg_vec2 a, real_t s) { return fg_vec2{a.x * s, a.y * s}; }
__device__ __forceinline__ fg_vec2 fg_mul(real_t s, fg_vec2 a) { return fg_vec2{s * a.x, s * a.y}; }
__device__ __forceinline__ fg_vec2 fg_mul(fg_vec2 a, fg_vec2 b) { return fg_vec2{a.x * b.x, a.y * b.y}; }
__device__ __forceinline__ fg_vec3 fg_mul(fg_vec3 a, real_t s) { return fg_vec3{a.x * s, a.y * s, a.z * s}; }
__device__ __forceinline__ fg_vec3 fg_mul(real_t s, fg_vec3 a) { return fg_vec3{s * a.x, s * a.y, s * a.z}; }
__device__ __forceinline__ fg_vec3 fg_mul(fg_vec3 a, fg_vec3 b) { return fg_vec3{a.x * b.x, a.y * b.y, a.z * b.z}; }
__device__ __forceinline__ fg_vec4 fg_mul(fg_vec4 a, real_t s) { return fg_vec4{a.x * s, a.y * s, a.z * s, a.w * s}; }
__device__ __forceinline__ fg_vec4 fg_mul(real_t s, fg_vec4 a) { return fg_vec4{s * a.x, s * a.y, s * a.z, s * a.w}; }
__device__ __forceinline__ fg_vec4 fg_mul(fg_vec4 a, fg_vec4 b) { return fg_vec4{a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w}; }
__device__ __forceinline__ fg_quat fg_mul(fg_quat a, real_t s) { return fg_quat{a.x * s, a.y * s, a.z * s, a.w * s}; }
__device__ __forceinline__ fg_quat fg_mul(real_t s, fg_quat a) { return fg_quat{s * a.x, s * a.y, s * a.z, s * a.w}; }
__device__ __forceinline__ fg_mat33 fg_mul(fg_mat33 a, real_t s) {
    fg_mat33 r;
    #pragma unroll
    for (int i = 0; i < 9; ++i) r.m[i] = a.m[i] * s;
    return r;
}
__device__ __forceinline__ fg_mat33 fg_mul(real_t s, fg_mat33 a) { return fg_mul(a, s); }

// Matrix ops (forward)
__device__ __forceinline__ fg_mat33 fg_mat33_identity() {
    return fg_mat33{{R(1.0), R(0.0), R(0.0), R(0.0), R(1.0), R(0.0), R(0.0), R(0.0), R(1.0)}};
}
__device__ __forceinline__ fg_mat33 fg_mat33_transpose(fg_mat33 a) {
    return fg_mat33{{
        a.m[0], a.m[3], a.m[6],
        a.m[1], a.m[4], a.m[7],
        a.m[2], a.m[5], a.m[8]
    }};
}
__device__ __forceinline__ fg_vec3 fg_mat33_mul_vec(fg_mat33 a, fg_vec3 v) {
    return fg_vec3{
        a.m[0] * v.x + a.m[1] * v.y + a.m[2] * v.z,
        a.m[3] * v.x + a.m[4] * v.y + a.m[5] * v.z,
        a.m[6] * v.x + a.m[7] * v.y + a.m[8] * v.z
    };
}
__device__ __forceinline__ fg_mat33 fg_mat33_mul(fg_mat33 a, fg_mat33 b) {
    fg_mat33 c;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            c.m[r * 3 + k] = a.m[r * 3 + 0] * b.m[0 * 3 + k]
                           + a.m[r * 3 + 1] * b.m[1 * 3 + k]
                           + a.m[r * 3 + 2] * b.m[2 * 3 + k];
        }
    }
    return c;
}
__device__ __forceinline__ fg_vec3 fg_mul(fg_mat33 a, fg_vec3 v) { return fg_mat33_mul_vec(a, v); }
__device__ __forceinline__ fg_mat33 fg_mul(fg_mat33 a, fg_mat33 b) { return fg_mat33_mul(a, b); }

__device__ __forceinline__ fg_mat33 fg_mat33_cofactor(fg_mat33 a) {
    fg_mat33 c;
    c.m[0] =  (a.m[4] * a.m[8] - a.m[5] * a.m[7]);
    c.m[1] = -(a.m[3] * a.m[8] - a.m[5] * a.m[6]);
    c.m[2] =  (a.m[3] * a.m[7] - a.m[4] * a.m[6]);
    c.m[3] = -(a.m[1] * a.m[8] - a.m[2] * a.m[7]);
    c.m[4] =  (a.m[0] * a.m[8] - a.m[2] * a.m[6]);
    c.m[5] = -(a.m[0] * a.m[7] - a.m[1] * a.m[6]);
    c.m[6] =  (a.m[1] * a.m[5] - a.m[2] * a.m[4]);
    c.m[7] = -(a.m[0] * a.m[5] - a.m[2] * a.m[3]);
    c.m[8] =  (a.m[0] * a.m[4] - a.m[1] * a.m[3]);
    return c;
}
__device__ __forceinline__ real_t fg_mat33_det(fg_mat33 a) {
    return a.m[0] * (a.m[4] * a.m[8] - a.m[5] * a.m[7])
         - a.m[1] * (a.m[3] * a.m[8] - a.m[5] * a.m[6])
         + a.m[2] * (a.m[3] * a.m[7] - a.m[4] * a.m[6]);
}
__device__ __forceinline__ fg_mat33 fg_mat33_inv(fg_mat33 a) {
    real_t d = fg_mat33_det(a);
    if (r_abs(d) <= FG_EPS_DET) return fg_zero<fg_mat33>();
    fg_mat33 adj = fg_mat33_transpose(fg_mat33_cofactor(a));
    return fg_mul(adj, R(1.0) / d);
}

// Matrix ops (adjoint)
__device__ __forceinline__ void fg_mat33_transpose_adj(fg_mat33 a, fg_mat33 adj_out, fg_mat33& adj_a) {
    fg_acc(adj_a, fg_mat33_transpose(adj_out));
}
__device__ __forceinline__ void fg_mat33_mul_vec_adj(fg_mat33 a, fg_vec3 v, fg_vec3 adj_out, fg_mat33& adj_a, fg_vec3& adj_v) {
    adj_a.m[0] += adj_out.x * v.x; adj_a.m[1] += adj_out.x * v.y; adj_a.m[2] += adj_out.x * v.z;
    adj_a.m[3] += adj_out.y * v.x; adj_a.m[4] += adj_out.y * v.y; adj_a.m[5] += adj_out.y * v.z;
    adj_a.m[6] += adj_out.z * v.x; adj_a.m[7] += adj_out.z * v.y; adj_a.m[8] += adj_out.z * v.z;
    fg_acc(adj_v, fg_mat33_mul_vec(fg_mat33_transpose(a), adj_out));
}
__device__ __forceinline__ void fg_mat33_mul_adj(fg_mat33 a, fg_mat33 b, fg_mat33 adj_out, fg_mat33& adj_a, fg_mat33& adj_b) {
    fg_acc(adj_a, fg_mat33_mul(adj_out, fg_mat33_transpose(b)));
    fg_acc(adj_b, fg_mat33_mul(fg_mat33_transpose(a), adj_out));
}
__device__ __forceinline__ void fg_mat33_det_adj(fg_mat33 a, real_t adj_out, fg_mat33& adj_a) {
    fg_acc(adj_a, fg_mul(fg_mat33_cofactor(a), adj_out));
}
__device__ __forceinline__ void fg_mat33_inv_adj(fg_mat33 a, fg_mat33 adj_out, fg_mat33& adj_a) {
    real_t d = fg_mat33_det(a);
    if (r_abs(d) <= FG_EPS_DET) return;
    fg_mat33 inv_a = fg_mat33_inv(a);
    fg_mat33 inv_t = fg_mat33_transpose(inv_a);
    fg_mat33 g = fg_neg(fg_mat33_mul(fg_mat33_mul(inv_t, adj_out), inv_t));
    fg_acc(adj_a, g);
}

// Multiplication adjoints
__device__ __forceinline__ void fg_mul_adj(real_t a, real_t b, real_t adj_out, real_t& adj_a, real_t& adj_b) {
    adj_a += b * adj_out; adj_b += a * adj_out;
}
__device__ __forceinline__ void fg_mul_adj(fg_vec2 a, real_t s, fg_vec2 adj_out, fg_vec2& adj_a, real_t& adj_s) {
    fg_acc(adj_a, fg_mul(adj_out, s)); adj_s += fg_dot(a, adj_out);
}
__device__ __forceinline__ void fg_mul_adj(real_t s, fg_vec2 a, fg_vec2 adj_out, real_t& adj_s, fg_vec2& adj_a) {
    fg_mul_adj(a, s, adj_out, adj_a, adj_s);
}
__device__ __forceinline__ void fg_mul_adj(fg_vec2 a, fg_vec2 b, fg_vec2 adj_out, fg_vec2& adj_a, fg_vec2& adj_b) {
    fg_acc(adj_a, fg_mul(b, adj_out)); fg_acc(adj_b, fg_mul(a, adj_out));
}
__device__ __forceinline__ void fg_mul_adj(fg_vec3 a, real_t s, fg_vec3 adj_out, fg_vec3& adj_a, real_t& adj_s) {
    fg_acc(adj_a, fg_mul(adj_out, s)); adj_s += fg_dot(a, adj_out);
}
__device__ __forceinline__ void fg_mul_adj(real_t s, fg_vec3 a, fg_vec3 adj_out, real_t& adj_s, fg_vec3& adj_a) {
    fg_mul_adj(a, s, adj_out, adj_a, adj_s);
}
__device__ __forceinline__ void fg_mul_adj(fg_vec3 a, fg_vec3 b, fg_vec3 adj_out, fg_vec3& adj_a, fg_vec3& adj_b) {
    fg_acc(adj_a, fg_mul(b, adj_out)); fg_acc(adj_b, fg_mul(a, adj_out));
}
__device__ __forceinline__ void fg_mul_adj(fg_vec4 a, real_t s, fg_vec4 adj_out, fg_vec4& adj_a, real_t& adj_s) {
    fg_acc(adj_a, fg_mul(adj_out, s)); adj_s += fg_dot(a, adj_out);
}
__device__ __forceinline__ void fg_mul_adj(real_t s, fg_vec4 a, fg_vec4 adj_out, real_t& adj_s, fg_vec4& adj_a) {
    fg_mul_adj(a, s, adj_out, adj_a, adj_s);
}
__device__ __forceinline__ void fg_mul_adj(fg_vec4 a, fg_vec4 b, fg_vec4 adj_out, fg_vec4& adj_a, fg_vec4& adj_b) {
    fg_acc(adj_a, fg_mul(b, adj_out)); fg_acc(adj_b, fg_mul(a, adj_out));
}
__device__ __forceinline__ void fg_mul_adj(fg_quat a, real_t s, fg_quat adj_out, fg_quat& adj_a, real_t& adj_s) {
    fg_acc(adj_a, fg_mul(adj_out, s)); adj_s += fg_dot(a, adj_out);
}
__device__ __forceinline__ void fg_mul_adj(real_t s, fg_quat a, fg_quat adj_out, real_t& adj_s, fg_quat& adj_a) {
    fg_mul_adj(a, s, adj_out, adj_a, adj_s);
}
__device__ __forceinline__ void fg_mul_adj(fg_mat33 a, real_t s, fg_mat33 adj_out, fg_mat33& adj_a, real_t& adj_s) {
    fg_acc(adj_a, fg_mul(adj_out, s)); adj_s += fg_mat33_frob_dot(a, adj_out);
}
__device__ __forceinline__ void fg_mul_adj(real_t s, fg_mat33 a, fg_mat33 adj_out, real_t& adj_s, fg_mat33& adj_a) {
    fg_mul_adj(a, s, adj_out, adj_a, adj_s);
}
__device__ __forceinline__ void fg_mul_adj(fg_mat33 a, fg_vec3 v, fg_vec3 adj_out, fg_mat33& adj_a, fg_vec3& adj_v) {
    fg_mat33_mul_vec_adj(a, v, adj_out, adj_a, adj_v);
}
__device__ __forceinline__ void fg_mul_adj(fg_mat33 a, fg_mat33 b, fg_mat33 adj_out, fg_mat33& adj_a, fg_mat33& adj_b) {
    fg_mat33_mul_adj(a, b, adj_out, adj_a, adj_b);
}

// Division overloads (forward + adjoint)
__device__ __forceinline__ real_t fg_div(real_t a, real_t b) { return a / b; }
__device__ __forceinline__ fg_vec2 fg_div(fg_vec2 a, real_t s) { real_t inv = R(1.0) / s; return fg_vec2{a.x * inv, a.y * inv}; }
__device__ __forceinline__ fg_vec2 fg_div(fg_vec2 a, fg_vec2 b) { return fg_vec2{a.x / b.x, a.y / b.y}; }
__device__ __forceinline__ fg_vec3 fg_div(fg_vec3 a, real_t s) { real_t inv = R(1.0) / s; return fg_vec3{a.x * inv, a.y * inv, a.z * inv}; }
__device__ __forceinline__ fg_vec3 fg_div(fg_vec3 a, fg_vec3 b) { return fg_vec3{a.x / b.x, a.y / b.y, a.z / b.z}; }
__device__ __forceinline__ fg_vec4 fg_div(fg_vec4 a, real_t s) { real_t inv = R(1.0) / s; return fg_vec4{a.x * inv, a.y * inv, a.z * inv, a.w * inv}; }
__device__ __forceinline__ fg_vec4 fg_div(fg_vec4 a, fg_vec4 b) { return fg_vec4{a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w}; }
__device__ __forceinline__ fg_quat fg_div(fg_quat a, real_t s) { real_t inv = R(1.0) / s; return fg_quat{a.x * inv, a.y * inv, a.z * inv, a.w * inv}; }
__device__ __forceinline__ fg_mat33 fg_div(fg_mat33 a, real_t s) { return fg_mul(a, R(1.0) / s); }

__device__ __forceinline__ void fg_div_adj(real_t a, real_t b, real_t adj_out, real_t& adj_a, real_t& adj_b) {
    real_t inv = R(1.0) / b;
    adj_a += adj_out * inv;
    adj_b -= adj_out * (a * inv) * inv;
}
__device__ __forceinline__ void fg_div_adj(fg_vec2 a, real_t s, fg_vec2 adj_out, fg_vec2& adj_a, real_t& adj_s) {
    real_t inv = R(1.0) / s;
    fg_acc(adj_a, fg_mul(adj_out, inv));
    adj_s -= fg_dot(a, adj_out) * inv * inv;
}
__device__ __forceinline__ void fg_div_adj(fg_vec2 a, fg_vec2 b, fg_vec2 adj_out, fg_vec2& adj_a, fg_vec2& adj_b) {
    fg_div_adj(a.x, b.x, adj_out.x, adj_a.x, adj_b.x);
    fg_div_adj(a.y, b.y, adj_out.y, adj_a.y, adj_b.y);
}
__device__ __forceinline__ void fg_div_adj(fg_vec3 a, real_t s, fg_vec3 adj_out, fg_vec3& adj_a, real_t& adj_s) {
    real_t inv = R(1.0) / s;
    fg_acc(adj_a, fg_mul(adj_out, inv));
    adj_s -= fg_dot(a, adj_out) * inv * inv;
}
__device__ __forceinline__ void fg_div_adj(fg_vec3 a, fg_vec3 b, fg_vec3 adj_out, fg_vec3& adj_a, fg_vec3& adj_b) {
    fg_div_adj(a.x, b.x, adj_out.x, adj_a.x, adj_b.x);
    fg_div_adj(a.y, b.y, adj_out.y, adj_a.y, adj_b.y);
    fg_div_adj(a.z, b.z, adj_out.z, adj_a.z, adj_b.z);
}
__device__ __forceinline__ void fg_div_adj(fg_vec4 a, real_t s, fg_vec4 adj_out, fg_vec4& adj_a, real_t& adj_s) {
    real_t inv = R(1.0) / s;
    fg_acc(adj_a, fg_mul(adj_out, inv));
    adj_s -= fg_dot(a, adj_out) * inv * inv;
}
__device__ __forceinline__ void fg_div_adj(fg_vec4 a, fg_vec4 b, fg_vec4 adj_out, fg_vec4& adj_a, fg_vec4& adj_b) {
    fg_div_adj(a.x, b.x, adj_out.x, adj_a.x, adj_b.x);
    fg_div_adj(a.y, b.y, adj_out.y, adj_a.y, adj_b.y);
    fg_div_adj(a.z, b.z, adj_out.z, adj_a.z, adj_b.z);
    fg_div_adj(a.w, b.w, adj_out.w, adj_a.w, adj_b.w);
}
__device__ __forceinline__ void fg_div_adj(fg_quat a, real_t s, fg_quat adj_out, fg_quat& adj_a, real_t& adj_s) {
    real_t inv = R(1.0) / s;
    fg_acc(adj_a, fg_mul(adj_out, inv));
    adj_s -= fg_dot(a, adj_out) * inv * inv;
}
__device__ __forceinline__ void fg_div_adj(fg_mat33 a, real_t s, fg_mat33 adj_out, fg_mat33& adj_a, real_t& adj_s) {
    real_t inv = R(1.0) / s;
    fg_acc(adj_a, fg_mul(adj_out, inv));
    adj_s -= fg_mat33_frob_dot(a, adj_out) * inv * inv;
}

// ---------------------------------------------------------------------------
// Vector Ops (dot, cross, length, length_sq, normalize) - Forward & Adjoint
// ---------------------------------------------------------------------------
template <typename V>
__device__ __forceinline__ void fg_dot_adj(V a, V b, real_t adj_out, V& adj_a, V& adj_b) {
    fg_acc(adj_a, fg_mul(b, adj_out));
    fg_acc(adj_b, fg_mul(a, adj_out));
}

__device__ __forceinline__ fg_vec3 fg_cross(fg_vec3 a, fg_vec3 b) {
    return fg_vec3{
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}
__device__ __forceinline__ void fg_cross_adj(fg_vec3 a, fg_vec3 b, fg_vec3 adj_out, fg_vec3& adj_a, fg_vec3& adj_b) {
    fg_acc(adj_a, fg_cross(b, adj_out));
    fg_acc(adj_b, fg_cross(adj_out, a));
}

template <typename V>
__device__ __forceinline__ real_t fg_length_sq(V a) { return fg_dot(a, a); }
template <typename V>
__device__ __forceinline__ void fg_length_sq_adj(V a, real_t adj_out, V& adj_a) {
    fg_acc(adj_a, fg_mul(a, R(2.0) * adj_out));
}

template <typename V>
__device__ __forceinline__ real_t fg_length(V a) { return r_sqrt(fg_dot(a, a)); }
template <typename V>
__device__ __forceinline__ void fg_length_adj(V a, real_t adj_out, V& adj_a) {
    real_t len = fg_length(a);
    if (len > FG_EPS_NORM) {
        fg_acc(adj_a, fg_mul(a, adj_out / len));
    }
}

template <typename V>
__device__ __forceinline__ V fg_normalize(V a) {
    real_t len = fg_length(a);
    if (len > FG_EPS_NORM) return fg_mul(a, R(1.0) / len);
    return fg_zero<V>();
}
template <typename V>
__device__ __forceinline__ void fg_normalize_adj(V a, V adj_out, V& adj_a) {
    real_t len = fg_length(a);
    if (len > FG_EPS_NORM) {
        real_t inv = R(1.0) / len;
        V u = fg_mul(a, inv);
        real_t d = fg_dot(u, adj_out);
        fg_acc(adj_a, fg_mul(fg_sub(adj_out, fg_mul(u, d)), inv));
    }
}

// ---------------------------------------------------------------------------
// Scalar / Elementwise Math Ops - Forward & Adjoint
// ---------------------------------------------------------------------------
__device__ __forceinline__ real_t fg_abs(real_t x) { return r_abs(x); }
__device__ __forceinline__ int32_t fg_abs(int32_t x) { return (x < 0) ? -x : x; }
__device__ __forceinline__ fg_vec2 fg_abs(fg_vec2 v) { return fg_vec2{r_abs(v.x), r_abs(v.y)}; }
__device__ __forceinline__ fg_vec3 fg_abs(fg_vec3 v) { return fg_vec3{r_abs(v.x), r_abs(v.y), r_abs(v.z)}; }
__device__ __forceinline__ fg_vec4 fg_abs(fg_vec4 v) { return fg_vec4{r_abs(v.x), r_abs(v.y), r_abs(v.z), r_abs(v.w)}; }
__device__ __forceinline__ void fg_abs_adj(real_t x, real_t adj_out, real_t& adj_x) {
    if (x > R(0.0)) adj_x += adj_out; else if (x < R(0.0)) adj_x -= adj_out;
}
__device__ __forceinline__ void fg_abs_adj(fg_vec2 v, fg_vec2 adj_out, fg_vec2& adj_v) {
    fg_abs_adj(v.x, adj_out.x, adj_v.x); fg_abs_adj(v.y, adj_out.y, adj_v.y);
}
__device__ __forceinline__ void fg_abs_adj(fg_vec3 v, fg_vec3 adj_out, fg_vec3& adj_v) {
    fg_abs_adj(v.x, adj_out.x, adj_v.x); fg_abs_adj(v.y, adj_out.y, adj_v.y); fg_abs_adj(v.z, adj_out.z, adj_v.z);
}
__device__ __forceinline__ void fg_abs_adj(fg_vec4 v, fg_vec4 adj_out, fg_vec4& adj_v) {
    fg_abs_adj(v.x, adj_out.x, adj_v.x); fg_abs_adj(v.y, adj_out.y, adj_v.y);
    fg_abs_adj(v.z, adj_out.z, adj_v.z); fg_abs_adj(v.w, adj_out.w, adj_v.w);
}

__device__ __forceinline__ real_t fg_sign(real_t x) { return (x > R(0.0)) ? R(1.0) : ((x < R(0.0)) ? R(-1.0) : R(0.0)); }
__device__ __forceinline__ void fg_sign_adj(real_t x, real_t adj_out, real_t& adj_x) {}

__device__ __forceinline__ real_t fg_min(real_t a, real_t b) { return (a <= b) ? a : b; }
__device__ __forceinline__ int32_t fg_min(int32_t a, int32_t b) { return (a <= b) ? a : b; }
__device__ __forceinline__ uint32_t fg_min(uint32_t a, uint32_t b) { return (a <= b) ? a : b; }
__device__ __forceinline__ fg_vec2 fg_min(fg_vec2 a, fg_vec2 b) { return fg_vec2{fg_min(a.x, b.x), fg_min(a.y, b.y)}; }
__device__ __forceinline__ fg_vec3 fg_min(fg_vec3 a, fg_vec3 b) { return fg_vec3{fg_min(a.x, b.x), fg_min(a.y, b.y), fg_min(a.z, b.z)}; }
__device__ __forceinline__ fg_vec4 fg_min(fg_vec4 a, fg_vec4 b) { return fg_vec4{fg_min(a.x, b.x), fg_min(a.y, b.y), fg_min(a.z, b.z), fg_min(a.w, b.w)}; }
__device__ __forceinline__ void fg_min_adj(real_t a, real_t b, real_t adj_out, real_t& adj_a, real_t& adj_b) {
    if (a <= b) adj_a += adj_out; else adj_b += adj_out;
}
__device__ __forceinline__ void fg_min_adj(fg_vec2 a, fg_vec2 b, fg_vec2 adj_out, fg_vec2& adj_a, fg_vec2& adj_b) {
    fg_min_adj(a.x, b.x, adj_out.x, adj_a.x, adj_b.x); fg_min_adj(a.y, b.y, adj_out.y, adj_a.y, adj_b.y);
}
__device__ __forceinline__ void fg_min_adj(fg_vec3 a, fg_vec3 b, fg_vec3 adj_out, fg_vec3& adj_a, fg_vec3& adj_b) {
    fg_min_adj(a.x, b.x, adj_out.x, adj_a.x, adj_b.x); fg_min_adj(a.y, b.y, adj_out.y, adj_a.y, adj_b.y); fg_min_adj(a.z, b.z, adj_out.z, adj_a.z, adj_b.z);
}
__device__ __forceinline__ void fg_min_adj(fg_vec4 a, fg_vec4 b, fg_vec4 adj_out, fg_vec4& adj_a, fg_vec4& adj_b) {
    fg_min_adj(a.x, b.x, adj_out.x, adj_a.x, adj_b.x); fg_min_adj(a.y, b.y, adj_out.y, adj_a.y, adj_b.y);
    fg_min_adj(a.z, b.z, adj_out.z, adj_a.z, adj_b.z); fg_min_adj(a.w, b.w, adj_out.w, adj_a.w, adj_b.w);
}

__device__ __forceinline__ real_t fg_max(real_t a, real_t b) { return (a >= b) ? a : b; }
__device__ __forceinline__ int32_t fg_max(int32_t a, int32_t b) { return (a >= b) ? a : b; }
__device__ __forceinline__ uint32_t fg_max(uint32_t a, uint32_t b) { return (a >= b) ? a : b; }
__device__ __forceinline__ fg_vec2 fg_max(fg_vec2 a, fg_vec2 b) { return fg_vec2{fg_max(a.x, b.x), fg_max(a.y, b.y)}; }
__device__ __forceinline__ fg_vec3 fg_max(fg_vec3 a, fg_vec3 b) { return fg_vec3{fg_max(a.x, b.x), fg_max(a.y, b.y), fg_max(a.z, b.z)}; }
__device__ __forceinline__ fg_vec4 fg_max(fg_vec4 a, fg_vec4 b) { return fg_vec4{fg_max(a.x, b.x), fg_max(a.y, b.y), fg_max(a.z, b.z), fg_max(a.w, b.w)}; }
__device__ __forceinline__ void fg_max_adj(real_t a, real_t b, real_t adj_out, real_t& adj_a, real_t& adj_b) {
    if (a >= b) adj_a += adj_out; else adj_b += adj_out;
}
__device__ __forceinline__ void fg_max_adj(fg_vec2 a, fg_vec2 b, fg_vec2 adj_out, fg_vec2& adj_a, fg_vec2& adj_b) {
    fg_max_adj(a.x, b.x, adj_out.x, adj_a.x, adj_b.x); fg_max_adj(a.y, b.y, adj_out.y, adj_a.y, adj_b.y);
}
__device__ __forceinline__ void fg_max_adj(fg_vec3 a, fg_vec3 b, fg_vec3 adj_out, fg_vec3& adj_a, fg_vec3& adj_b) {
    fg_max_adj(a.x, b.x, adj_out.x, adj_a.x, adj_b.x); fg_max_adj(a.y, b.y, adj_out.y, adj_a.y, adj_b.y); fg_max_adj(a.z, b.z, adj_out.z, adj_a.z, adj_b.z);
}
__device__ __forceinline__ void fg_max_adj(fg_vec4 a, fg_vec4 b, fg_vec4 adj_out, fg_vec4& adj_a, fg_vec4& adj_b) {
    fg_max_adj(a.x, b.x, adj_out.x, adj_a.x, adj_b.x); fg_max_adj(a.y, b.y, adj_out.y, adj_a.y, adj_b.y);
    fg_max_adj(a.z, b.z, adj_out.z, adj_a.z, adj_b.z); fg_max_adj(a.w, b.w, adj_out.w, adj_a.w, adj_b.w);
}

__device__ __forceinline__ real_t fg_clamp(real_t x, real_t lo, real_t hi) { return fg_min(fg_max(x, lo), hi); }
__device__ __forceinline__ int32_t fg_clamp(int32_t x, int32_t lo, int32_t hi) { return fg_min(fg_max(x, lo), hi); }
__device__ __forceinline__ fg_vec3 fg_clamp(fg_vec3 x, fg_vec3 lo, fg_vec3 hi) {
    return fg_vec3{fg_clamp(x.x, lo.x, hi.x), fg_clamp(x.y, lo.y, hi.y), fg_clamp(x.z, lo.z, hi.z)};
}
__device__ __forceinline__ void fg_clamp_adj(real_t x, real_t lo, real_t hi, real_t adj_out, real_t& adj_x, real_t& adj_lo, real_t& adj_hi) {
    if (x < lo) adj_lo += adj_out;
    else if (x > hi) adj_hi += adj_out;
    else adj_x += adj_out;
}
__device__ __forceinline__ void fg_clamp_adj(fg_vec3 x, fg_vec3 lo, fg_vec3 hi, fg_vec3 adj_out, fg_vec3& adj_x, fg_vec3& adj_lo, fg_vec3& adj_hi) {
    fg_clamp_adj(x.x, lo.x, hi.x, adj_out.x, adj_x.x, adj_lo.x, adj_hi.x);
    fg_clamp_adj(x.y, lo.y, hi.y, adj_out.y, adj_x.y, adj_lo.y, adj_hi.y);
    fg_clamp_adj(x.z, lo.z, hi.z, adj_out.z, adj_x.z, adj_lo.z, adj_hi.z);
}

__device__ __forceinline__ real_t fg_sqrt(real_t x) { return r_sqrt(r_max(x, R(0.0))); }
__device__ __forceinline__ void fg_sqrt_adj(real_t x, real_t adj_out, real_t& adj_x) {
    real_t y = r_sqrt(r_max(x, R(0.0)));
    if (x > FG_EPS_SQRT && y > FG_EPS_NORM) adj_x += adj_out / (R(2.0) * y);
}
__device__ __forceinline__ real_t fg_sin(real_t x) { return r_sin(x); }
__device__ __forceinline__ void fg_sin_adj(real_t x, real_t adj_out, real_t& adj_x) { adj_x += r_cos(x) * adj_out; }
__device__ __forceinline__ real_t fg_cos(real_t x) { return r_cos(x); }
__device__ __forceinline__ void fg_cos_adj(real_t x, real_t adj_out, real_t& adj_x) { adj_x -= r_sin(x) * adj_out; }
__device__ __forceinline__ real_t fg_tan(real_t x) { return r_tan(x); }
__device__ __forceinline__ void fg_tan_adj(real_t x, real_t adj_out, real_t& adj_x) {
    real_t c = r_cos(x);
    real_t c2 = c * c;
    if (c2 > FG_EPS_SQRT) adj_x += adj_out / c2;
}
__device__ __forceinline__ real_t fg_asin(real_t x) { return r_asin(fg_clamp(x, R(-1.0), R(1.0))); }
__device__ __forceinline__ void fg_asin_adj(real_t x, real_t adj_out, real_t& adj_x) {
    real_t omx2 = R(1.0) - x * x;
    if (omx2 > FG_EPS_SQRT) adj_x += adj_out / r_sqrt(omx2);
}
__device__ __forceinline__ real_t fg_acos(real_t x) { return r_acos(fg_clamp(x, R(-1.0), R(1.0))); }
__device__ __forceinline__ void fg_acos_adj(real_t x, real_t adj_out, real_t& adj_x) {
    real_t omx2 = R(1.0) - x * x;
    if (omx2 > FG_EPS_SQRT) adj_x -= adj_out / r_sqrt(omx2);
}
__device__ __forceinline__ real_t fg_atan2(real_t y, real_t x) { return r_atan2(y, x); }
__device__ __forceinline__ void fg_atan2_adj(real_t y, real_t x, real_t adj_out, real_t& adj_y, real_t& adj_x) {
    real_t denom = x * x + y * y;
    if (denom > FG_EPS_SQRT) {
        adj_y += (x / denom) * adj_out;
        adj_x -= (y / denom) * adj_out;
    }
}
__device__ __forceinline__ real_t fg_exp(real_t x) { return r_exp(x); }
__device__ __forceinline__ void fg_exp_adj(real_t x, real_t adj_out, real_t& adj_x) { adj_x += r_exp(x) * adj_out; }
__device__ __forceinline__ real_t fg_log(real_t x) { return r_log(x); }
__device__ __forceinline__ void fg_log_adj(real_t x, real_t adj_out, real_t& adj_x) {
    if (x > FG_EPS_SQRT) adj_x += adj_out / x;
}
__device__ __forceinline__ real_t fg_tanh(real_t x) { return r_tanh(x); }
__device__ __forceinline__ void fg_tanh_adj(real_t x, real_t adj_out, real_t& adj_x) {
    real_t t = r_tanh(x); adj_x += (R(1.0) - t * t) * adj_out;
}
__device__ __forceinline__ real_t fg_pow(real_t a, real_t b) {
    if (b == R(2.0)) return a * a;
    if (b == R(3.0)) return a * a * a;
    return r_pow(a, b);
}
__device__ __forceinline__ void fg_pow_adj(real_t a, real_t b, real_t adj_out, real_t& adj_a, real_t& adj_b) {
    if (b == R(0.0)) {
        // d/da = 0
    } else if (b == R(1.0)) {
        adj_a += adj_out;
    } else if (b == R(2.0)) {
        adj_a += R(2.0) * a * adj_out;
    } else if (b == R(3.0)) {
        adj_a += R(3.0) * a * a * adj_out;
    } else if (a != R(0.0) || b > R(1.0)) {
        adj_a += b * r_pow(a, b - R(1.0)) * adj_out;
    }
    if (a > FG_EPS_SQRT) {
        adj_b += fg_pow(a, b) * r_log(a) * adj_out;
    }
}
__device__ __forceinline__ real_t fg_floor(real_t x) { return r_floor(x); }
__device__ __forceinline__ void fg_floor_adj(real_t x, real_t adj_out, real_t& adj_x) {}
__device__ __forceinline__ real_t fg_ceil(real_t x) { return r_ceil(x); }
__device__ __forceinline__ void fg_ceil_adj(real_t x, real_t adj_out, real_t& adj_x) {}

template <typename T>
__device__ __forceinline__ T fg_select(bool cond, T a, T b) { return cond ? a : b; }
template <typename T>
__device__ __forceinline__ void fg_select_adj(bool cond, T a, T b, T adj_out, T& adj_a, T& adj_b) {
    if (cond) fg_acc(adj_a, adj_out); else fg_acc(adj_b, adj_out);
}

// ---------------------------------------------------------------------------
// Quaternion [x, y, z, w] & SE(3) Transform Ops - Forward & Exact Adjoint
// ---------------------------------------------------------------------------
__device__ __forceinline__ fg_quat fg_quat_identity() { return fg_quat{R(0.0), R(0.0), R(0.0), R(1.0)}; }

__device__ __forceinline__ fg_quat fg_quat_conj(fg_quat q) { return fg_quat{-q.x, -q.y, -q.z, q.w}; }
__device__ __forceinline__ void fg_quat_conj_adj(fg_quat q, fg_quat adj_out, fg_quat& adj_q) {
    adj_q.x -= adj_out.x; adj_q.y -= adj_out.y; adj_q.z -= adj_out.z; adj_q.w += adj_out.w;
}

__device__ __forceinline__ fg_quat fg_quat_mul(fg_quat a, fg_quat b) {
    return fg_quat{
        a.w * b.x + b.w * a.x + (a.y * b.z - a.z * b.y),
        a.w * b.y + b.w * a.y + (a.z * b.x - a.x * b.z),
        a.w * b.z + b.w * a.z + (a.x * b.y - a.y * b.x),
        a.w * b.w - (a.x * b.x + a.y * b.y + a.z * b.z)
    };
}
__device__ __forceinline__ void fg_quat_mul_adj(fg_quat a, fg_quat b, fg_quat adj_out, fg_quat& adj_a, fg_quat& adj_b) {
    fg_acc(adj_a, fg_quat_mul(adj_out, fg_quat_conj(b)));
    fg_acc(adj_b, fg_quat_mul(fg_quat_conj(a), adj_out));
}

__device__ __forceinline__ fg_vec3 fg_quat_rotate(fg_quat q, fg_vec3 v) {
    fg_vec3 qv{q.x, q.y, q.z};
    fg_vec3 t = fg_mul(fg_cross(qv, v), R(2.0));
    return fg_add(fg_add(v, fg_mul(t, q.w)), fg_cross(qv, t));
}
__device__ __forceinline__ void fg_quat_rotate_adj(fg_quat q, fg_vec3 v, fg_vec3 adj_out, fg_quat& adj_q, fg_vec3& adj_v) {
    fg_vec3 qv{q.x, q.y, q.z};
    fg_vec3 t = fg_mul(fg_cross(qv, v), R(2.0));
    fg_acc(adj_v, adj_out);
    adj_q.w += fg_dot(t, adj_out);
    fg_vec3 adj_t = fg_add(fg_mul(adj_out, q.w), fg_cross(adj_out, qv));
    fg_vec3 adj_qv = fg_add(fg_cross(t, adj_out), fg_mul(fg_cross(v, adj_t), R(2.0)));
    fg_acc(adj_v, fg_mul(fg_cross(adj_t, qv), R(2.0)));
    adj_q.x += adj_qv.x; adj_q.y += adj_qv.y; adj_q.z += adj_qv.z;
}

__device__ __forceinline__ fg_vec3 fg_quat_rotate_inv(fg_quat q, fg_vec3 v) {
    return fg_quat_rotate(fg_quat_conj(q), v);
}
__device__ __forceinline__ void fg_quat_rotate_inv_adj(fg_quat q, fg_vec3 v, fg_vec3 adj_out, fg_quat& adj_q, fg_vec3& adj_v) {
    fg_quat qc = fg_quat_conj(q);
    fg_quat adj_qc = fg_zero<fg_quat>();
    fg_quat_rotate_adj(qc, v, adj_out, adj_qc, adj_v);
    fg_quat_conj_adj(q, adj_qc, adj_q);
}

__device__ __forceinline__ fg_quat fg_quat_from_axis_angle(fg_vec3 axis, real_t angle) {
    fg_vec3 u = fg_normalize(axis);
    real_t half = R(0.5) * angle;
    real_t s = r_sin(half);
    real_t c = r_cos(half);
    return fg_quat{u.x * s, u.y * s, u.z * s, c};
}
__device__ __forceinline__ void fg_quat_from_axis_angle_adj(fg_vec3 axis, real_t angle, fg_quat adj_out, fg_vec3& adj_axis, real_t& adj_angle) {
    fg_vec3 u = fg_normalize(axis);
    real_t half = R(0.5) * angle;
    real_t s = r_sin(half);
    real_t c = r_cos(half);
    fg_vec3 adj_qxyz{adj_out.x, adj_out.y, adj_out.z};
    real_t adj_s = fg_dot(u, adj_qxyz);
    real_t adj_c = adj_out.w;
    adj_angle += R(0.5) * (c * adj_s - s * adj_c);
    fg_vec3 adj_u = fg_mul(adj_qxyz, s);
    fg_normalize_adj(axis, adj_u, adj_axis);
}

__device__ __forceinline__ fg_mat33 fg_quat_to_mat33(fg_quat q) {
    real_t x = q.x, y = q.y, z = q.z, w = q.w;
    real_t xx = x * x, yy = y * y, zz = z * z;
    real_t xy = x * y, xz = x * z, yz = y * z;
    real_t wx = w * x, wy = w * y, wz = w * z;
    return fg_mat33{{
        R(1.0) - R(2.0) * (yy + zz), R(2.0) * (xy - wz),          R(2.0) * (xz + wy),
        R(2.0) * (xy + wz),          R(1.0) - R(2.0) * (xx + zz), R(2.0) * (yz - wx),
        R(2.0) * (xz - wy),          R(2.0) * (yz + wx),          R(1.0) - R(2.0) * (xx + yy)
    }};
}
__device__ __forceinline__ void fg_quat_to_mat33_adj(fg_quat q, fg_mat33 a, fg_quat& adj_q) {
    real_t x = q.x, y = q.y, z = q.z, w = q.w;
    adj_q.x += R(2.0) * (-R(2.0) * x * (a.m[4] + a.m[8]) + y * (a.m[1] + a.m[3]) + z * (a.m[2] + a.m[6]) + w * (a.m[7] - a.m[5]));
    adj_q.y += R(2.0) * (-R(2.0) * y * (a.m[0] + a.m[8]) + x * (a.m[1] + a.m[3]) + z * (a.m[5] + a.m[7]) + w * (a.m[2] - a.m[6]));
    adj_q.z += R(2.0) * (-R(2.0) * z * (a.m[0] + a.m[4]) + x * (a.m[2] + a.m[6]) + y * (a.m[5] + a.m[7]) + w * (a.m[3] - a.m[1]));
    adj_q.w += R(2.0) * ( x * (a.m[7] - a.m[5]) + y * (a.m[2] - a.m[6]) + z * (a.m[3] - a.m[1]));
}

__device__ __forceinline__ fg_transform fg_transform_identity() {
    return fg_transform{fg_zero<fg_vec3>(), fg_quat_identity()};
}
__device__ __forceinline__ fg_vec3 fg_transform_point(fg_transform t, fg_vec3 v) {
    return fg_add(t.p, fg_quat_rotate(t.q, v));
}
__device__ __forceinline__ void fg_transform_point_adj(fg_transform t, fg_vec3 v, fg_vec3 adj_out, fg_transform& adj_t, fg_vec3& adj_v) {
    fg_acc(adj_t.p, adj_out);
    fg_quat_rotate_adj(t.q, v, adj_out, adj_t.q, adj_v);
}
__device__ __forceinline__ fg_vec3 fg_transform_vector(fg_transform t, fg_vec3 v) {
    return fg_quat_rotate(t.q, v);
}
__device__ __forceinline__ void fg_transform_vector_adj(fg_transform t, fg_vec3 v, fg_vec3 adj_out, fg_transform& adj_t, fg_vec3& adj_v) {
    fg_quat_rotate_adj(t.q, v, adj_out, adj_t.q, adj_v);
}
__device__ __forceinline__ fg_transform fg_transform_mul(fg_transform a, fg_transform b) {
    return fg_transform{fg_add(a.p, fg_quat_rotate(a.q, b.p)), fg_quat_mul(a.q, b.q)};
}
__device__ __forceinline__ void fg_transform_mul_adj(fg_transform a, fg_transform b, fg_transform adj_out, fg_transform& adj_a, fg_transform& adj_b) {
    fg_acc(adj_a.p, adj_out.p);
    fg_quat_rotate_adj(a.q, b.p, adj_out.p, adj_a.q, adj_b.p);
    fg_quat_mul_adj(a.q, b.q, adj_out.q, adj_a.q, adj_b.q);
}
__device__ __forceinline__ fg_transform fg_transform_inverse(fg_transform t) {
    fg_quat qi = fg_quat_conj(t.q);
    return fg_transform{fg_neg(fg_quat_rotate(qi, t.p)), qi};
}
__device__ __forceinline__ void fg_transform_inverse_adj(fg_transform t, fg_transform adj_out, fg_transform& adj_t) {
    fg_quat qi = fg_quat_conj(t.q);
    fg_quat adj_qi = adj_out.q;
    fg_quat_rotate_adj(qi, t.p, fg_neg(adj_out.p), adj_qi, adj_t.p);
    fg_quat_conj_adj(t.q, adj_qi, adj_t.q);
}
"""


# ---------------------------------------------------------------------------
# Decorated Function / Kernel Metadata Containers
# ---------------------------------------------------------------------------
def _extract_source_and_ns(fn: Callable[..., Any]) -> tuple[str, dict[str, Any]]:
    try:
        raw_src = inspect.getsource(fn)
    except OSError as exc:
        raise WarpCompileError(f'Cannot retrieve Python source for {fn!r}: {exc}') from exc
    src = textwrap.dedent(raw_src)
    ns: dict[str, Any] = {}
    if hasattr(fn, '__globals__') and isinstance(fn.__globals__, dict):
        ns.update(fn.__globals__)
    if getattr(fn, '__closure__', None):
        for name, cell in zip(fn.__code__.co_freevars, fn.__closure__):
            try:
                ns[name] = cell.cell_contents
            except ValueError:
                pass
    return src, ns


def _eval_annotation(ann: Any, ns: dict[str, Any]) -> WarpType:
    if isinstance(ann, str):
        from flexgraph.warp import types as _warp_types

        eval_ns: dict[str, Any] = {k: getattr(_warp_types, k) for k in _warp_types.__all__}
        eval_ns.update(ns)
        try:
            obj = eval(ann, eval_ns)  # noqa: S307
        except Exception as exc:
            raise WarpCompileError(f'Failed to evaluate type annotation {ann!r}: {exc}') from exc
        return resolve_type(obj)
    return resolve_type(ann)


class FuncDef:
    """Decorated ``@fg_func`` device helper definition."""

    def __init__(self, fn: Callable[..., Any]) -> None:
        self.fn = fn
        self.name = fn.__name__
        self.qualname = getattr(fn, '__qualname__', fn.__name__)
        self.source, self.namespace = _extract_source_and_ns(fn)
        self.sig = inspect.signature(fn)
        self.param_names: tuple[str, ...] = tuple(self.sig.parameters.keys())
        self.param_types: tuple[WarpType, ...] = tuple(
            self._resolve_param(p) for p in self.sig.parameters.values()
        )
        if self.sig.return_annotation is inspect.Signature.empty:
            self.return_type: WarpType | tuple[WarpType, ...] | None = None
        else:
            self.return_type = self._resolve_return(self.sig.return_annotation)

    def _resolve_param(self, p: inspect.Parameter) -> WarpType:
        if p.annotation is inspect.Parameter.empty:
            raise WarpCompileError(f'@fg_func {self.name!r}: parameter {p.name!r} requires a type annotation')
        return _eval_annotation(p.annotation, self.namespace)

    def _resolve_return(self, ann: Any) -> WarpType | tuple[WarpType, ...]:
        if isinstance(ann, str):
            from flexgraph.warp import types as _warp_types

            eval_ns: dict[str, Any] = {k: getattr(_warp_types, k) for k in _warp_types.__all__}
            eval_ns.update(self.namespace)
            obj = eval(ann, eval_ns)  # noqa: S307
        else:
            obj = ann
        if isinstance(obj, tuple):
            return tuple(resolve_type(x) for x in obj)
        origin = getattr(obj, '__origin__', None)
        if origin is tuple:
            return tuple(resolve_type(x) for x in obj.__args__)
        return resolve_type(obj)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(f'@fg_func {self.name!r} is a GPU device function and cannot be called directly on CPU.')


class KernelDef:
    """Decorated ``@fg_kernel`` GPU kernel definition."""

    def __init__(
        self,
        fn: Callable[..., Any],
        *,
        diff: bool = True,
        fast_math: bool | None = None,
    ) -> None:
        self.fn = fn
        self.name = fn.__name__
        self.qualname = getattr(fn, '__qualname__', fn.__name__)
        self.diff = bool(diff)
        self.fast_math = fast_math
        self.source, self.namespace = _extract_source_and_ns(fn)
        self.sig = inspect.signature(fn)
        self.param_names: tuple[str, ...] = tuple(self.sig.parameters.keys())
        self.param_types: tuple[WarpType, ...] = tuple(
            self._resolve_param(p) for p in self.sig.parameters.values()
        )
        self._compiled_cache: dict[tuple, Any] = {}

    def _resolve_param(self, p: inspect.Parameter) -> WarpType:
        if p.annotation is inspect.Parameter.empty:
            raise WarpCompileError(f'@fg_kernel {self.name!r}: parameter {p.name!r} requires a type annotation')
        return _eval_annotation(p.annotation, self.namespace)

    def cuda_source(
        self,
        *,
        real_dtype: str = 'float32',
        dim_ndim: int = 1,
        diff: bool | None = None,
        force_real_precision: bool = False,
    ) -> str:
        """Inspect generated CUDA C++ source for debugging/verification."""
        cs = compile_kernel_source(
            self,
            real_dtype=real_dtype,
            dim_ndim=dim_ndim,
            diff=self.diff if diff is None else diff,
            force_real_precision=force_real_precision,
        )
        return cs.cuda_source

    def __repr__(self) -> str:
        params = ', '.join(f'{n}: {t.name}' for n, t in zip(self.param_names, self.param_types))
        return f'KernelDef({self.name}({params}), diff={self.diff})'


def fg_func(fn: Callable[..., Any]) -> FuncDef:
    """Decorator marking a Python function as an inlineable/callable GPU device helper."""
    return FuncDef(fn)


def fg_kernel(
    fn: Callable[..., Any] | None = None,
    *,
    diff: bool = True,
    fast_math: bool | None = None,
) -> Any:
    """Decorator marking a Python function as a differentiable GPU NVRTC kernel."""

    def _wrap(f: Callable[..., Any]) -> KernelDef:
        return KernelDef(f, diff=diff, fast_math=fast_math)

    if fn is not None:
        return _wrap(fn)
    return _wrap


# ---------------------------------------------------------------------------
# Compiled Kernel Metadata
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class KernelParamSpec:
    name: str
    warp_type: WarpType
    access: str  # 'read_only' | 'write_only' | 'read_write' | 'unused' | 'scalar'
    has_overwrite: bool = False  # True if array has direct arr[idx] = val assignment
    unconditional_full_overwrite: bool = False  # True if top-level unconditional arr[tid] = val exists


@dataclass
class CompiledSource:
    kernel_name: str
    fwd_name: str
    bwd_name: str | None
    real_dtype: str
    dim_ndim: int
    diff: bool
    fast_math: bool
    params: tuple[KernelParamSpec, ...]
    cuda_source: str
    cache_key: str


# ---------------------------------------------------------------------------
# Structured Typed SSA IR
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SSAVal:
    name: str
    vtype: WarpType
    is_const: bool = False


class IRStmt:
    pass


@dataclass
class IRPrimOp(IRStmt):
    out: SSAVal
    op: str
    args: tuple[SSAVal, ...]
    extra: Any = None


@dataclass
class IRArrayStore(IRStmt):
    arr_name: str
    arr_type: ArrayType
    indices: tuple[SSAVal, ...]
    value: SSAVal
    is_atomic: bool = False
    is_add_assign: bool = False


@dataclass
class IRFuncCall(IRStmt):
    outs: tuple[SSAVal, ...]
    func_c_name: str
    args: tuple[SSAVal, ...]  # non-array value args
    array_args: tuple[tuple[str, ArrayType], ...]  # (caller_arr_name, arr_type)
    arg_order: tuple[tuple[str, int], ...]  # ('val', idx) or ('arr', idx)


@dataclass
class IRIf(IRStmt):
    cond: SSAVal
    then_stmts: list[IRStmt]
    else_stmts: list[IRStmt]
    merges: list[tuple[SSAVal, SSAVal, SSAVal]]  # (post_val, then_val, else_val)
    if_id: int


@dataclass
class IRFor(IRStmt):
    loop_var: SSAVal
    start: SSAVal
    stop: SSAVal
    step: SSAVal
    const_trip: int | None
    loop_carried: list[tuple[SSAVal, SSAVal, SSAVal, SSAVal]]  # (pre, iter_in, iter_out, post)
    body_stmts: list[IRStmt]
    loop_id: int


# ---------------------------------------------------------------------------
# AST Normalization (Early Returns -> Structured If/Else)
# ---------------------------------------------------------------------------
def _normalize_early_returns(stmts: list[ast.stmt], ret_var: str | None) -> list[ast.stmt]:
    """Rewrite early returns inside ``if``/``elif``/``else`` blocks into structured single-exit form."""
    import copy

    out: list[ast.stmt] = []
    i = 0
    while i < len(stmts):
        st = stmts[i]
        # Skip docstrings
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
            i += 1
            continue
        if isinstance(st, ast.Return):
            if ret_var is not None and st.value is not None:
                out.append(
                    ast.Assign(
                        targets=[ast.Name(id=ret_var, ctx=ast.Store())],
                        value=st.value,
                        lineno=st.lineno,
                        col_offset=st.col_offset,
                    )
                )
            break
        if isinstance(st, ast.If):
            then_always = _block_always_returns(st.body)
            else_always = _block_always_returns(st.orelse) if st.orelse else False
            then_may = _block_may_return(st.body)
            else_may = _block_may_return(st.orelse) if st.orelse else False
            remaining = stmts[i + 1 :]
            if then_always and not else_always and remaining:
                new_body = _normalize_early_returns(st.body, ret_var)
                new_else = _normalize_early_returns(list(st.orelse) + remaining, ret_var)
                out.append(
                    ast.If(
                        test=st.test,
                        body=new_body if new_body else [ast.Pass(lineno=st.lineno, col_offset=st.col_offset)],
                        orelse=new_else,
                        lineno=st.lineno,
                        col_offset=st.col_offset,
                    )
                )
                break
            if else_always and not then_always and remaining:
                new_body = _normalize_early_returns(list(st.body) + remaining, ret_var)
                new_else = _normalize_early_returns(st.orelse, ret_var)
                out.append(
                    ast.If(
                        test=st.test,
                        body=new_body,
                        orelse=new_else if new_else else [ast.Pass(lineno=st.lineno, col_offset=st.col_offset)],
                        lineno=st.lineno,
                        col_offset=st.col_offset,
                    )
                )
                break
            if not (then_always and else_always) and (then_may or else_may) and remaining:
                # Partial/nested return inside a branch: push continuation into every non-always-returning branch
                t_seq = list(st.body) + copy.deepcopy(remaining) if not then_always else list(st.body)
                e_seq = list(st.orelse) + copy.deepcopy(remaining) if not else_always else list(st.orelse)
                new_body = _normalize_early_returns(t_seq, ret_var)
                new_else = _normalize_early_returns(e_seq, ret_var)
                out.append(
                    ast.If(
                        test=st.test,
                        body=new_body if new_body else [ast.Pass(lineno=st.lineno, col_offset=st.col_offset)],
                        orelse=new_else,
                        lineno=st.lineno,
                        col_offset=st.col_offset,
                    )
                )
                break
            new_body = _normalize_early_returns(st.body, ret_var)
            new_else = _normalize_early_returns(st.orelse, ret_var)
            out.append(
                ast.If(
                    test=st.test,
                    body=new_body if new_body else [ast.Pass(lineno=st.lineno, col_offset=st.col_offset)],
                    orelse=new_else,
                    lineno=st.lineno,
                    col_offset=st.col_offset,
                )
            )
            if then_always and else_always:
                break
            i += 1
            continue
        if isinstance(st, ast.For):
            if _block_may_return(st.body):
                raise WarpCompileError(
                    f'Line {st.lineno}: `return` inside a `for` loop is not supported in @fg_kernel/@fg_func'
                )
            new_body = _normalize_early_returns(st.body, ret_var)
            out.append(
                ast.For(
                    target=st.target,
                    iter=st.iter,
                    body=new_body,
                    orelse=[],
                    lineno=st.lineno,
                    col_offset=st.col_offset,
                )
            )
            i += 1
            continue
        out.append(st)
        i += 1
    return out


def _block_always_returns(stmts: list[ast.stmt]) -> bool:
    for st in stmts:
        if isinstance(st, ast.Return):
            return True
        if isinstance(st, ast.If) and st.orelse:
            if _block_always_returns(st.body) and _block_always_returns(st.orelse):
                return True
    return False


def _block_may_return(stmts: list[ast.stmt]) -> bool:
    for st in stmts:
        if isinstance(st, ast.Return):
            return True
        if isinstance(st, ast.If):
            if _block_may_return(st.body) or _block_may_return(st.orelse):
                return True
        if isinstance(st, ast.For):
            if _block_may_return(st.body):
                return True
    return False


def _collect_assigned_names(stmts: list[ast.stmt]) -> list[str]:
    """Collect local variable names assigned anywhere in ``stmts`` (in order)."""
    seen: dict[str, None] = {}

    def _visit_target(t: ast.expr) -> None:
        if isinstance(t, ast.Name):
            seen.setdefault(t.id, None)
        elif isinstance(t, (ast.Tuple, ast.List)):
            for elt in t.elts:
                _visit_target(elt)
        elif isinstance(t, ast.Attribute):
            # v.x = expr mutates base variable v
            base = t.value
            while isinstance(base, ast.Attribute):
                base = base.value
            if isinstance(base, ast.Name):
                seen.setdefault(base.id, None)

    def _walk(body: list[ast.stmt]) -> None:
        for st in body:
            if isinstance(st, ast.Assign):
                for tgt in st.targets:
                    _visit_target(tgt)
            elif isinstance(st, ast.AnnAssign):
                _visit_target(st.target)
            elif isinstance(st, ast.AugAssign):
                _visit_target(st.target)
            elif isinstance(st, ast.If):
                _walk(st.body)
                _walk(st.orelse)
            elif isinstance(st, ast.For):
                _visit_target(st.target)
                _walk(st.body)

    _walk(stmts)
    return list(seen.keys())


# ---------------------------------------------------------------------------
# AST -> Typed SSA IR Lowering
# ---------------------------------------------------------------------------
_BUILTIN_NAMES = frozenset({
    'tid', 'block_dim', 'thread_idx', 'block_idx',
    'dot', 'cross', 'length', 'length_sq', 'normalize',
    'clamp', 'min', 'max', 'abs', 'sign',
    'sqrt', 'sin', 'cos', 'tan', 'asin', 'acos', 'atan2', 'exp', 'log', 'tanh', 'pow', 'floor', 'ceil',
    'select', 'where',
    'quat_identity', 'quat_rotate', 'quat_rotate_inv', 'quat_mul', 'quat_conj',
    'quat_from_axis_angle', 'quat_to_mat33',
    'mat33_identity', 'mat33_mul', 'mat33_mul_vec', 'mat33_transpose', 'mat33_det', 'mat33_inv',
    'transform_identity', 'transform_point', 'transform_vector', 'transform_mul', 'transform_inverse',
    'atomic_add',
    'float32', 'float64', 'real_t', 'int32', 'uint32', 'bool_', 'float', 'int', 'bool',
    'vec2', 'vec3', 'vec4', 'mat33', 'quat', 'transform',
    'vec2f', 'vec2d', 'vec3f', 'vec3d', 'vec4f', 'vec4d',
    'mat33f', 'mat33d', 'quatf', 'quatd', 'transformf', 'transformd',
})


@dataclass
class _CompiledFuncUnit:
    func_def: FuncDef
    c_name: str
    param_specs: list[tuple[str, WarpType]]
    ret_types: tuple[WarpType, ...]  # empty for void, 1 for single, >1 for tuple
    ret_struct_name: str | None
    ret_ssa_vals: tuple[SSAVal, ...]
    ir_stmts: list[IRStmt]
    param_access: dict[str, tuple[bool, bool, bool]]  # arr_name -> (read, write, atomic)


class _UnitLowerer:
    """Lowers one ``@fg_kernel`` or ``@fg_func`` AST into typed SSA IR."""

    def __init__(
        self,
        *,
        name: str,
        namespace: dict[str, Any],
        real_dtype: str,
        dim_ndim: int,
        force_real_precision: bool,
        compiler: _TranslationUnitCompiler,
        is_func: bool = False,
    ) -> None:
        self.name = name
        self.namespace = namespace
        self.real_dtype = real_dtype
        self.real_scalar = FLOAT64 if real_dtype == 'float64' else FLOAT32
        self.dim_ndim = dim_ndim
        self.force_real_precision = force_real_precision
        self.compiler = compiler
        self.is_func = is_func

        self._tmp_counter = 0
        self._if_counter = 0
        self._loop_counter = 0

        self.array_params: dict[str, ArrayType] = {}
        self.param_access: dict[str, list[bool]] = {}  # [read, write, atomic]
        self.const_values: dict[str, int | float | bool] = {}  # SSA name -> compile-time scalar if known
        self.captured_consts: dict[str, Any] = {}  # hashed into cache key!

    def _fresh(self, vtype: WarpType, prefix: str = '_t', is_const: bool = False) -> SSAVal:
        self._tmp_counter += 1
        return SSAVal(f'{prefix}{self._tmp_counter}', vtype, is_const=is_const)

    def _spec(self, wt: WarpType) -> WarpType:
        return specialize_type(wt, self.real_dtype, force_real_precision=self.force_real_precision)

    def _mark_arr(self, arr_name: str, *, read: bool = False, write: bool = False, atomic: bool = False) -> None:
        flags = self.param_access.setdefault(arr_name, [False, False, False])
        if read:
            flags[0] = True
        if write:
            flags[1] = True
        if atomic:
            flags[2] = True

    def _resolve_callable(self, func_node: ast.expr) -> tuple[str, Any]:
        """Resolve a Call.func AST node to ('builtin', name) or ('func', FuncDef)."""
        if isinstance(func_node, ast.Name):
            fname = func_node.id
            obj = self.namespace.get(fname)
            if isinstance(obj, FuncDef):
                return ('func', obj)
            if hasattr(obj, '_fg_builtin_name'):
                return ('builtin', obj._fg_builtin_name)
            if isinstance(obj, _TypeSymbol):
                return ('builtin', obj.warp_type.name)
            if fname in _BUILTIN_NAMES:
                return ('builtin', fname)
            raise WarpCompileError(f'In {self.name!r}: unknown function call {fname!r}')
        if isinstance(func_node, ast.Attribute):
            # Support module-qualified calls like wp.vec3(...), wp.dot(...), math.sin(...)
            base_obj = self._resolve_host_object(func_node.value)
            attr_name = func_node.attr
            if base_obj is not None and hasattr(base_obj, attr_name):
                target = getattr(base_obj, attr_name)
                if isinstance(target, FuncDef):
                    return ('func', target)
                if hasattr(target, '_fg_builtin_name'):
                    return ('builtin', target._fg_builtin_name)
                if isinstance(target, _TypeSymbol):
                    return ('builtin', target.warp_type.name)
                if base_obj is math and attr_name in _BUILTIN_NAMES:
                    return ('builtin', attr_name)
            if attr_name in _BUILTIN_NAMES:
                return ('builtin', attr_name)
            raise WarpCompileError(f'In {self.name!r}: unsupported attribute call .{attr_name}')
        raise WarpCompileError(f'In {self.name!r}: unsupported call target {ast.dump(func_node)}')

    def _resolve_host_object(self, node: ast.expr) -> Any:
        if isinstance(node, ast.Name):
            return self.namespace.get(node.id)
        if isinstance(node, ast.Attribute):
            parent = self._resolve_host_object(node.value)
            if parent is not None and hasattr(parent, node.attr):
                return getattr(parent, node.attr)
        return None

    def _coerce(self, val: SSAVal, target: WarpType, stmts: list[IRStmt]) -> SSAVal:
        if val.vtype == target:
            return val
        if isinstance(val.vtype, ScalarType) and isinstance(target, ScalarType):
            out = self._fresh(target)
            stmts.append(IRPrimOp(out, 'cast', (val,), extra=target))
            if val.name in self.const_values:
                cv = self.const_values[val.name]
                self.const_values[out.name] = float(cv) if target.is_float_based else (bool(cv) if target.is_bool else int(cv))
            return out
        raise WarpCompileError(f'In {self.name!r}: cannot coerce {val.vtype.name} to {target.name}')

    def _promote_scalars(self, a: SSAVal, b: SSAVal, stmts: list[IRStmt]) -> tuple[SSAVal, SSAVal, ScalarType]:
        assert isinstance(a.vtype, ScalarType) and isinstance(b.vtype, ScalarType)
        if a.vtype == b.vtype:
            return a, b, a.vtype
        if a.vtype.is_float_based or b.vtype.is_float_based:
            t = self.real_scalar
            return self._coerce(a, t, stmts), self._coerce(b, t, stmts), t
        if a.vtype == UINT32 or b.vtype == UINT32:
            return self._coerce(a, UINT32, stmts), self._coerce(b, UINT32, stmts), UINT32
        return self._coerce(a, INT32, stmts), self._coerce(b, INT32, stmts), INT32

    def _emit_const(self, value: int | float | bool, stmts: list[IRStmt], vtype: ScalarType | None = None) -> SSAVal:
        if vtype is None:
            if isinstance(value, bool):
                vtype = BOOL_
            elif isinstance(value, int):
                vtype = INT32
            elif isinstance(value, float):
                vtype = self.real_scalar
            else:
                raise WarpCompileError(f'Unsupported constant literal: {value!r}')
        out = self._fresh(vtype, prefix='_c', is_const=True)
        stmts.append(IRPrimOp(out, 'const', (), extra=value))
        self.const_values[out.name] = value
        return out

    def lower_block(self, py_stmts: list[ast.stmt], env: dict[str, SSAVal]) -> tuple[list[IRStmt], dict[str, SSAVal]]:
        ir: list[IRStmt] = []
        cur = dict(env)
        for st in py_stmts:
            if isinstance(st, ast.Pass):
                continue
            if isinstance(st, ast.Expr):
                if isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
                    continue
                if isinstance(st.value, ast.Call):
                    self._lower_call_stmt_or_expr(st.value, cur, ir, as_stmt=True)
                    continue
                raise WarpCompileError(f'In {self.name!r} line {st.lineno}: unsupported standalone expression statement')

            if isinstance(st, ast.Assign):
                self._lower_assign(st, cur, ir)
                continue

            if isinstance(st, ast.AnnAssign):
                if st.value is None:
                    # Declaration only: default-initialize to zero
                    ann_t = self._spec(_eval_annotation(ast.unparse(st.annotation), self.namespace))
                    val = self._fresh(ann_t)
                    ir.append(IRPrimOp(val, 'zero', ()))
                else:
                    val = self.lower_expr(st.value, cur, ir)
                    ann_t = self._spec(_eval_annotation(ast.unparse(st.annotation), self.namespace))
                    if isinstance(val.vtype, ScalarType) and isinstance(ann_t, ScalarType) and val.vtype != ann_t:
                        val = self._coerce(val, ann_t, ir)
                self._assign_target(st.target, val, cur, ir, st.lineno)
                continue

            if isinstance(st, ast.AugAssign):
                self._lower_aug_assign(st, cur, ir)
                continue

            if isinstance(st, ast.If):
                self._lower_if(st, cur, ir)
                continue

            if isinstance(st, ast.For):
                self._lower_for(st, cur, ir)
                continue

            raise WarpCompileError(f'In {self.name!r} line {st.lineno}: unsupported statement {type(st).__name__}')
        return ir, cur

    def _lower_assign(self, st: ast.Assign, env: dict[str, SSAVal], ir: list[IRStmt]) -> None:
        # Handle tuple unpacking: i, j = tid() or a, b = my_func(...) or a, b = x, y
        if len(st.targets) == 1 and isinstance(st.targets[0], (ast.Tuple, ast.List)):
            elts = st.targets[0].elts
            if isinstance(st.value, ast.Call):
                kind, target = self._resolve_callable(st.value.func)
                if kind == 'builtin' and target == 'tid':
                    if len(elts) != self.dim_ndim:
                        raise WarpCompileError(
                            f'In {self.name!r} line {st.lineno}: tid() unpacked into {len(elts)} vars, '
                            f'but kernel launched with dim_ndim={self.dim_ndim}'
                        )
                    for idx, elt in enumerate(elts):
                        v = self._fresh(INT32, prefix='_tid')
                        ir.append(IRPrimOp(v, 'tid_comp', (), extra=idx))
                        self._assign_target(elt, v, env, ir, st.lineno)
                    return
                if kind == 'func':
                    vals = self._lower_func_call(target, st.value.args, env, ir, st.lineno)
                    if len(vals) != len(elts):
                        raise WarpCompileError(
                            f'In {self.name!r} line {st.lineno}: @fg_func {target.name!r} returns '
                            f'{len(vals)} values, unpacked into {len(elts)}'
                        )
                    for elt, v in zip(elts, vals):
                        self._assign_target(elt, v, env, ir, st.lineno)
                    return
            if isinstance(st.value, (ast.Tuple, ast.List)):
                if len(st.value.elts) != len(elts):
                    raise WarpCompileError(f'In {self.name!r} line {st.lineno}: tuple unpack length mismatch')
                vals = [self.lower_expr(e, env, ir) for e in st.value.elts]
                for elt, v in zip(elts, vals):
                    self._assign_target(elt, v, env, ir, st.lineno)
                return
            raise WarpCompileError(f'In {self.name!r} line {st.lineno}: unsupported tuple unpack RHS')

        val = self.lower_expr(st.value, env, ir)
        for tgt in st.targets:
            self._assign_target(tgt, val, env, ir, st.lineno)

    def _assign_target(
        self,
        tgt: ast.expr,
        val: SSAVal,
        env: dict[str, SSAVal],
        ir: list[IRStmt],
        lineno: int,
    ) -> None:
        if isinstance(tgt, ast.Name):
            # Create a fresh copy SSA so variable identity is clean across branches/loops
            if val.is_const or tgt.id in env:
                # Reusing val directly is valid SSA (values are immutable!)
                env[tgt.id] = val
            else:
                env[tgt.id] = val
            return
        if isinstance(tgt, ast.Subscript):
            arr_name, arr_type, idx_vals = self._lower_array_subscript(tgt, env, ir, lineno)
            if isinstance(val.vtype, ScalarType) and isinstance(arr_type.dtype, ScalarType) and val.vtype != arr_type.dtype:
                val = self._coerce(val, arr_type.dtype, ir)
            if val.vtype != arr_type.dtype:
                raise WarpCompileError(
                    f'In {self.name!r} line {lineno}: cannot store {val.vtype.name} into {arr_name} ({arr_type.name})'
                )
            self._mark_arr(arr_name, write=True)
            ir.append(IRArrayStore(arr_name, arr_type, idx_vals, val, is_atomic=False, is_add_assign=False))
            return
        if isinstance(tgt, ast.Attribute):
            # Functional update of struct field (supports nested t.p.x = val!)
            self._assign_attribute(tgt, val, env, ir, lineno)
            return
        raise WarpCompileError(f'In {self.name!r} line {lineno}: unsupported assignment target {ast.dump(tgt)}')

    def _assign_attribute(
        self,
        tgt: ast.Attribute,
        val: SSAVal,
        env: dict[str, SSAVal],
        ir: list[IRStmt],
        lineno: int,
    ) -> None:
        # Build chain from root Name -> [attr0, attr1, ...]
        chain: list[str] = []
        node: ast.expr = tgt
        while isinstance(node, ast.Attribute):
            chain.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name) or node.id not in env:
            raise WarpCompileError(f'In {self.name!r} line {lineno}: cannot assign attribute on unknown target')
        chain.reverse()
        root_name = node.id
        # Extract intermediate values down the chain
        objs: list[SSAVal] = [env[root_name]]
        for attr in chain[:-1]:
            sub = self._lower_getattr_val(objs[-1], attr, ir, lineno)
            objs.append(sub)
        cur_val = val
        # Rebuild bottom-up with immutable setattr
        for parent, attr in zip(reversed(objs), reversed(chain)):
            expected_t = self._field_type(parent.vtype, attr, lineno)
            if isinstance(cur_val.vtype, ScalarType) and isinstance(expected_t, ScalarType) and cur_val.vtype != expected_t:
                cur_val = self._coerce(cur_val, expected_t, ir)
            if cur_val.vtype != expected_t:
                raise WarpCompileError(
                    f'In {self.name!r} line {lineno}: attribute .{attr} expects {expected_t.name}, got {cur_val.vtype.name}'
                )
            updated = self._fresh(parent.vtype)
            ir.append(IRPrimOp(updated, 'setattr', (parent, cur_val), extra=attr))
            cur_val = updated
        env[root_name] = cur_val

    def _lower_aug_assign(self, st: ast.AugAssign, env: dict[str, SSAVal], ir: list[IRStmt]) -> None:
        # Special-case `arr[idx] += val` for clean accumulation & exact AD inside loops
        if isinstance(st.target, ast.Subscript) and isinstance(st.op, ast.Add):
            arr_name, arr_type, idx_vals = self._lower_array_subscript(st.target, env, ir, st.lineno)
            rhs = self.lower_expr(st.value, env, ir)
            if isinstance(rhs.vtype, ScalarType) and isinstance(arr_type.dtype, ScalarType) and rhs.vtype != arr_type.dtype:
                rhs = self._coerce(rhs, arr_type.dtype, ir)
            if rhs.vtype != arr_type.dtype:
                raise WarpCompileError(
                    f'In {self.name!r} line {st.lineno}: += type mismatch for {arr_name}: {rhs.vtype.name} vs {arr_type.dtype.name}'
                )
            self._mark_arr(arr_name, atomic=True)
            ir.append(IRArrayStore(arr_name, arr_type, idx_vals, rhs, is_atomic=False, is_add_assign=True))
            return

        # General augmented assignment: target = target <op> value
        lhs_expr = _load_copy(st.target)
        lhs_val = self.lower_expr(lhs_expr, env, ir)
        rhs_val = self.lower_expr(st.value, env, ir)
        res = self._lower_binop_vals(lhs_val, st.op, rhs_val, ir, st.lineno)
        self._assign_target(st.target, res, env, ir, st.lineno)

    def _lower_if(self, st: ast.If, env: dict[str, SSAVal], ir: list[IRStmt]) -> None:
        cond_val = self.lower_expr(st.test, env, ir)
        if cond_val.vtype != BOOL_:
            cond_val = self._coerce(cond_val, BOOL_, ir)
        pre_env = dict(env)
        then_stmts, then_env = self.lower_block(st.body, pre_env)
        else_stmts, else_env = self.lower_block(st.orelse, pre_env) if st.orelse else ([], dict(pre_env))

        self._if_counter += 1
        if_id = self._if_counter

        # Collect all variables modified or introduced in either branch
        all_names = list(dict.fromkeys([*pre_env.keys(), *then_env.keys(), *else_env.keys()]))
        merges: list[tuple[SSAVal, SSAVal, SSAVal]] = []
        for vname in all_names:
            in_pre = vname in pre_env
            in_t = vname in then_env
            in_e = vname in else_env
            tv = then_env.get(vname)
            ev = else_env.get(vname)
            pv = pre_env.get(vname)
            if in_pre and tv == pv and ev == pv:
                continue
            if in_t and in_e:
                assert tv is not None and ev is not None
                if tv.vtype != ev.vtype:
                    if isinstance(tv.vtype, ScalarType) and isinstance(ev.vtype, ScalarType):
                        common_t = self.real_scalar if (tv.vtype.is_float_based or ev.vtype.is_float_based) else (
                            UINT32 if (tv.vtype == UINT32 or ev.vtype == UINT32) else INT32
                        )
                        tv = self._coerce(tv, common_t, then_stmts)
                        ev = self._coerce(ev, common_t, else_stmts)
                    else:
                        raise WarpCompileError(
                            f'In {self.name!r} line {st.lineno}: variable {vname!r} has incompatible branch types '
                            f'{tv.vtype.name} vs {ev.vtype.name}'
                        )
                merged = self._fresh(tv.vtype, prefix=f'_m_{vname}_')
                merges.append((merged, tv, ev))
                env[vname] = merged
            elif in_t and not in_e:
                # Variable defined only in then branch (not before if): default 0 in else
                assert tv is not None
                zero_v = self._fresh(tv.vtype, prefix=f'_z_{vname}_', is_const=True)
                else_stmts.append(IRPrimOp(zero_v, 'zero', ()))
                merged = self._fresh(tv.vtype, prefix=f'_m_{vname}_')
                merges.append((merged, tv, zero_v))
                env[vname] = merged
            elif in_e and not in_t:
                assert ev is not None
                zero_v = self._fresh(ev.vtype, prefix=f'_z_{vname}_', is_const=True)
                then_stmts.append(IRPrimOp(zero_v, 'zero', ()))
                merged = self._fresh(ev.vtype, prefix=f'_m_{vname}_')
                merges.append((merged, zero_v, ev))
                env[vname] = merged

        ir.append(IRIf(cond_val, then_stmts, else_stmts, merges, if_id))

    def _lower_for(self, st: ast.For, env: dict[str, SSAVal], ir: list[IRStmt]) -> None:
        if not isinstance(st.target, ast.Name):
            raise WarpCompileError(f'In {self.name!r} line {st.lineno}: for loop target must be a simple variable name')
        if not (isinstance(st.iter, ast.Call) and isinstance(st.iter.func, ast.Name) and st.iter.func.id == 'range'):
            raise WarpCompileError(f'In {self.name!r} line {st.lineno}: only counted `for i in range(...)` loops are supported')
        rargs = st.iter.args
        if len(rargs) == 1:
            start_v = self._emit_const(0, ir, INT32)
            stop_v = self._coerce(self.lower_expr(rargs[0], env, ir), INT32, ir)
            step_v = self._emit_const(1, ir, INT32)
        elif len(rargs) == 2:
            start_v = self._coerce(self.lower_expr(rargs[0], env, ir), INT32, ir)
            stop_v = self._coerce(self.lower_expr(rargs[1], env, ir), INT32, ir)
            step_v = self._emit_const(1, ir, INT32)
        elif len(rargs) == 3:
            start_v = self._coerce(self.lower_expr(rargs[0], env, ir), INT32, ir)
            stop_v = self._coerce(self.lower_expr(rargs[1], env, ir), INT32, ir)
            step_v = self._coerce(self.lower_expr(rargs[2], env, ir), INT32, ir)
        else:
            raise WarpCompileError(f'In {self.name!r} line {st.lineno}: range() expects 1..3 arguments')

        const_trip: int | None = None
        if start_v.name in self.const_values and stop_v.name in self.const_values and step_v.name in self.const_values:
            s0 = int(self.const_values[start_v.name])
            s1 = int(self.const_values[stop_v.name])
            sp = int(self.const_values[step_v.name])
            if sp == 0:
                raise WarpCompileError(f'In {self.name!r} line {st.lineno}: range() step cannot be 0')
            const_trip = len(range(s0, s1, sp))

        self._loop_counter += 1
        loop_id = self._loop_counter

        loop_var_name = st.target.id
        assigned_in_body = _collect_assigned_names(st.body)
        # Loop-carried variables: existing variables in env that are reassigned inside loop body
        lc_names = [n for n in assigned_in_body if n in env and n != loop_var_name]

        loop_var_ssa = self._fresh(INT32, prefix=f'_lv_{loop_var_name}_')
        body_env = dict(env)
        body_env[loop_var_name] = loop_var_ssa

        iter_in_map: dict[str, SSAVal] = {}
        for vname in lc_names:
            pre_v = env[vname]
            in_v = self._fresh(pre_v.vtype, prefix=f'_lcin_{vname}_')
            iter_in_map[vname] = in_v
            body_env[vname] = in_v

        body_stmts, end_env = self.lower_block(st.body, body_env)

        loop_carried: list[tuple[SSAVal, SSAVal, SSAVal, SSAVal]] = []
        for vname in lc_names:
            pre_v = env[vname]
            in_v = iter_in_map[vname]
            out_v = end_env[vname]
            if out_v.vtype != pre_v.vtype:
                if isinstance(out_v.vtype, ScalarType) and isinstance(pre_v.vtype, ScalarType):
                    out_v = self._coerce(out_v, pre_v.vtype, body_stmts)
                else:
                    raise WarpCompileError(
                        f'In {self.name!r} line {st.lineno}: loop-carried variable {vname!r} changed type '
                        f'from {pre_v.vtype.name} to {out_v.vtype.name}'
                    )
            if out_v == in_v:
                # Ensure iter_out is a distinct SSA name from iter_in
                copy_v = self._fresh(pre_v.vtype, prefix=f'_lcout_{vname}_')
                body_stmts.append(IRPrimOp(copy_v, 'copy', (out_v,)))
                out_v = copy_v
            post_v = self._fresh(pre_v.vtype, prefix=f'_lcpost_{vname}_')
            loop_carried.append((pre_v, in_v, out_v, post_v))
            env[vname] = post_v

        ir.append(IRFor(loop_var_ssa, start_v, stop_v, step_v, const_trip, loop_carried, body_stmts, loop_id))

    def lower_expr(self, node: ast.expr, env: dict[str, SSAVal], ir: list[IRStmt]) -> SSAVal:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (bool, int, float)):
                return self._emit_const(node.value, ir)
            raise WarpCompileError(f'In {self.name!r} line {node.lineno}: unsupported constant {node.value!r}')

        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            # Check compile-time scalar constants from globals / closure
            if node.id in self.namespace:
                val = self.namespace[node.id]
                if isinstance(val, (bool, int, float)):
                    self.captured_consts[node.id] = (type(val).__name__, val)
                    return self._emit_const(val, ir)
            raise WarpCompileError(f'In {self.name!r} line {node.lineno}: undefined variable {node.id!r}')

        if isinstance(node, ast.UnaryOp):
            operand = self.lower_expr(node.operand, env, ir)
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.USub):
                out = self._fresh(operand.vtype)
                ir.append(IRPrimOp(out, 'unary', (operand,), extra='-'))
                if operand.name in self.const_values:
                    self.const_values[out.name] = -self.const_values[operand.name]
                return out
            if isinstance(node.op, ast.Not):
                op_b = self._coerce(operand, BOOL_, ir)
                out = self._fresh(BOOL_)
                ir.append(IRPrimOp(out, 'unary', (op_b,), extra='not'))
                return out
            raise WarpCompileError(f'In {self.name!r} line {node.lineno}: unsupported unary op {type(node.op).__name__}')

        if isinstance(node, ast.BinOp):
            lhs = self.lower_expr(node.left, env, ir)
            rhs = self.lower_expr(node.right, env, ir)
            return self._lower_binop_vals(lhs, node.op, rhs, ir, node.lineno)

        if isinstance(node, ast.BoolOp):
            op_str = 'and' if isinstance(node.op, ast.And) else 'or'
            cur = self._coerce(self.lower_expr(node.values[0], env, ir), BOOL_, ir)
            for nxt_node in node.values[1:]:
                nxt = self._coerce(self.lower_expr(nxt_node, env, ir), BOOL_, ir)
                out = self._fresh(BOOL_)
                ir.append(IRPrimOp(out, 'boolop', (cur, nxt), extra=op_str))
                cur = out
            return cur

        if isinstance(node, ast.Compare):
            cur_l = self.lower_expr(node.left, env, ir)
            acc_bool: SSAVal | None = None
            for op, comp_node in zip(node.ops, node.comparators):
                cur_r = self.lower_expr(comp_node, env, ir)
                if not (isinstance(cur_l.vtype, ScalarType) and isinstance(cur_r.vtype, ScalarType)):
                    raise WarpCompileError(
                        f'In {self.name!r} line {node.lineno}: comparison only supports scalar types, '
                        f'got {cur_l.vtype.name} and {cur_r.vtype.name}'
                    )
                al, ar, _ = self._promote_scalars(cur_l, cur_r, ir)
                op_str = _CMP_MAP.get(type(op))
                if op_str is None:
                    raise WarpCompileError(f'In {self.name!r} line {node.lineno}: unsupported comparison {type(op).__name__}')
                c = self._fresh(BOOL_)
                ir.append(IRPrimOp(c, 'cmp', (al, ar), extra=op_str))
                if acc_bool is None:
                    acc_bool = c
                else:
                    merged = self._fresh(BOOL_)
                    ir.append(IRPrimOp(merged, 'boolop', (acc_bool, c), extra='and'))
                    acc_bool = merged
                cur_l = cur_r
            assert acc_bool is not None
            return acc_bool

        if isinstance(node, ast.IfExp):
            cond = self._coerce(self.lower_expr(node.test, env, ir), BOOL_, ir)
            a = self.lower_expr(node.body, env, ir)
            b = self.lower_expr(node.orelse, env, ir)
            return self._lower_select(cond, a, b, ir, node.lineno)

        if isinstance(node, ast.Attribute):
            # Could be module constant (e.g., math.pi)
            if isinstance(node.value, ast.Name) and node.value.id not in env and node.value.id not in self.array_params:
                host_obj = self._resolve_host_object(node)
                if isinstance(host_obj, (bool, int, float)):
                    self.captured_consts[f'{node.value.id}.{node.attr}'] = (type(host_obj).__name__, host_obj)
                    return self._emit_const(host_obj, ir)
            # Array shape attribute (arr.shape0 / arr.shape1 / arr.shape2)
            if isinstance(node.value, ast.Name) and node.value.id in self.array_params:
                if node.attr in ('shape0', 'shape1', 'shape2'):
                    out = self._fresh(INT32)
                    ir.append(IRPrimOp(out, 'arr_shape', (), extra=(node.value.id, node.attr)))
                    return out
            base = self.lower_expr(node.value, env, ir)
            return self._lower_getattr_val(base, node.attr, ir, node.lineno)

        if isinstance(node, ast.Subscript):
            # Array load OR vector/matrix element index
            if isinstance(node.value, ast.Name) and node.value.id in self.array_params:
                arr_name, arr_type, idx_vals = self._lower_array_subscript(node, env, ir, node.lineno)
                self._mark_arr(arr_name, read=True)
                out = self._fresh(arr_type.dtype)
                ir.append(IRPrimOp(out, 'arr_load', idx_vals, extra=(arr_name, arr_type)))
                return out
            base = self.lower_expr(node.value, env, ir)
            if isinstance(base.vtype, (VectorType, QuatType)):
                idx_v = self._coerce(self.lower_expr(node.slice, env, ir), INT32, ir)
                out = self._fresh(self.real_scalar)
                ir.append(IRPrimOp(out, 'vec_getitem', (base, idx_v)))
                return out
            if isinstance(base.vtype, MatrixType):
                if isinstance(node.slice, ast.Tuple) and len(node.slice.elts) == 2:
                    r_v = self._coerce(self.lower_expr(node.slice.elts[0], env, ir), INT32, ir)
                    c_v = self._coerce(self.lower_expr(node.slice.elts[1], env, ir), INT32, ir)
                    out = self._fresh(self.real_scalar)
                    ir.append(IRPrimOp(out, 'mat_getitem', (base, r_v, c_v)))
                    return out
                raise WarpCompileError(f'In {self.name!r} line {node.lineno}: mat33 indexing requires 2 indices M[r, c]')
            raise WarpCompileError(f'In {self.name!r} line {node.lineno}: cannot subscript {base.vtype.name}')

        if isinstance(node, ast.Call):
            res = self._lower_call_stmt_or_expr(node, env, ir, as_stmt=False)
            assert res is not None
            return res

        raise WarpCompileError(f'In {self.name!r} line {node.lineno}: unsupported expression {type(node).__name__}')

    def _field_type(self, vt: WarpType, attr: str, lineno: int) -> WarpType:
        if isinstance(vt, VectorType):
            valid = ('x', 'y', 'z', 'w')[: vt.dim]
            if attr in valid:
                return self.real_scalar
        elif isinstance(vt, QuatType):
            if attr in ('x', 'y', 'z', 'w'):
                return self.real_scalar
        elif isinstance(vt, TransformType):
            if attr == 'p':
                return self._spec(VEC3)
            if attr == 'q':
                return self._spec(QUAT)
        raise WarpCompileError(f'In {self.name!r} line {lineno}: type {vt.name} has no attribute .{attr}')

    def _lower_getattr_val(self, base: SSAVal, attr: str, ir: list[IRStmt], lineno: int) -> SSAVal:
        ft = self._field_type(base.vtype, attr, lineno)
        out = self._fresh(ft)
        ir.append(IRPrimOp(out, 'getattr', (base,), extra=attr))
        return out

    def _lower_array_subscript(
        self, node: ast.Subscript, env: dict[str, SSAVal], ir: list[IRStmt], lineno: int
    ) -> tuple[str, ArrayType, tuple[SSAVal, ...]]:
        if not isinstance(node.value, ast.Name) or node.value.id not in self.array_params:
            raise WarpCompileError(f'In {self.name!r} line {lineno}: subscript target is not an array parameter')
        arr_name = node.value.id
        arr_type = self.array_params[arr_name]
        if isinstance(node.slice, ast.Tuple):
            idx_nodes = list(node.slice.elts)
        else:
            idx_nodes = [node.slice]
        if len(idx_nodes) != arr_type.ndim:
            raise WarpCompileError(
                f'In {self.name!r} line {lineno}: {arr_name} is {arr_type.ndim}D, got {len(idx_nodes)} indices'
            )
        idx_vals = tuple(self._coerce(self.lower_expr(n, env, ir), INT32, ir) for n in idx_nodes)
        return arr_name, arr_type, idx_vals

    def _lower_binop_vals(
        self, a: SSAVal, op: ast.operator, b: SSAVal, ir: list[IRStmt], lineno: int
    ) -> SSAVal:
        # Matrix multiply (@)
        if isinstance(op, ast.MatMult):
            if isinstance(a.vtype, MatrixType) and isinstance(b.vtype, VectorType) and b.vtype.dim == 3:
                out = self._fresh(self._spec(VEC3))
                ir.append(IRPrimOp(out, 'builtin', (a, b), extra='mat33_mul_vec'))
                return out
            if isinstance(a.vtype, MatrixType) and isinstance(b.vtype, MatrixType):
                out = self._fresh(self._spec(MAT33))
                ir.append(IRPrimOp(out, 'builtin', (a, b), extra='mat33_mul'))
                return out
            raise WarpCompileError(f'In {self.name!r} line {lineno}: @ unsupported for {a.vtype.name} @ {b.vtype.name}')

        # Scalar OP Scalar
        if isinstance(a.vtype, ScalarType) and isinstance(b.vtype, ScalarType):
            if isinstance(op, ast.Div):
                af = self._coerce(a, self.real_scalar, ir)
                bf = self._coerce(b, self.real_scalar, ir)
                out = self._fresh(self.real_scalar)
                ir.append(IRPrimOp(out, 'binop', (af, bf), extra='/'))
                return out
            if isinstance(op, ast.Pow):
                af = self._coerce(a, self.real_scalar, ir)
                bf = self._coerce(b, self.real_scalar, ir)
                out = self._fresh(self.real_scalar)
                ir.append(IRPrimOp(out, 'builtin', (af, bf), extra='pow'))
                return out
            if isinstance(op, (ast.FloorDiv, ast.Mod, ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift)):
                al, ar, rt = self._promote_scalars(a, b, ir)
                if not rt.is_integer:
                    raise WarpCompileError(f'In {self.name!r} line {lineno}: integer op {type(op).__name__} on float')
                op_s = _BINOP_MAP[type(op)]
                out = self._fresh(rt)
                ir.append(IRPrimOp(out, 'binop', (al, ar), extra=op_s))
                return out
            al, ar, rt = self._promote_scalars(a, b, ir)
            op_s = _BINOP_MAP.get(type(op))
            if op_s is None:
                raise WarpCompileError(f'In {self.name!r} line {lineno}: unsupported binop {type(op).__name__}')
            out = self._fresh(rt)
            ir.append(IRPrimOp(out, 'binop', (al, ar), extra=op_s))
            if al.name in self.const_values and ar.name in self.const_values:
                va, vb = self.const_values[al.name], self.const_values[ar.name]
                if op_s == '+':
                    self.const_values[out.name] = va + vb
                elif op_s == '-':
                    self.const_values[out.name] = va - vb
                elif op_s == '*':
                    self.const_values[out.name] = va * vb
            return out

        # Composite OP Composite / Scalar
        if isinstance(op, (ast.Add, ast.Sub)):
            if a.vtype == b.vtype and isinstance(a.vtype, (VectorType, QuatType, MatrixType)):
                out = self._fresh(a.vtype)
                ir.append(IRPrimOp(out, 'binop', (a, b), extra='+' if isinstance(op, ast.Add) else '-'))
                return out
        if isinstance(op, ast.Mult):
            if isinstance(a.vtype, MatrixType) and isinstance(b.vtype, VectorType) and b.vtype.dim == 3:
                out = self._fresh(self._spec(VEC3))
                ir.append(IRPrimOp(out, 'builtin', (a, b), extra='mat33_mul_vec'))
                return out
            if isinstance(a.vtype, MatrixType) and isinstance(b.vtype, MatrixType):
                out = self._fresh(self._spec(MAT33))
                ir.append(IRPrimOp(out, 'builtin', (a, b), extra='mat33_mul'))
                return out
            if isinstance(a.vtype, (VectorType, QuatType, MatrixType)) and isinstance(b.vtype, ScalarType):
                bs = self._coerce(b, self.real_scalar, ir)
                out = self._fresh(a.vtype)
                ir.append(IRPrimOp(out, 'binop', (a, bs), extra='*'))
                return out
            if isinstance(a.vtype, ScalarType) and isinstance(b.vtype, (VectorType, QuatType, MatrixType)):
                as_ = self._coerce(a, self.real_scalar, ir)
                out = self._fresh(b.vtype)
                ir.append(IRPrimOp(out, 'binop', (as_, b), extra='*'))
                return out
            if isinstance(a.vtype, VectorType) and a.vtype == b.vtype:
                out = self._fresh(a.vtype)
                ir.append(IRPrimOp(out, 'binop', (a, b), extra='*'))
                return out
        if isinstance(op, ast.Div):
            if isinstance(a.vtype, (VectorType, QuatType, MatrixType)) and isinstance(b.vtype, ScalarType):
                bs = self._coerce(b, self.real_scalar, ir)
                out = self._fresh(a.vtype)
                ir.append(IRPrimOp(out, 'binop', (a, bs), extra='/'))
                return out
            if isinstance(a.vtype, VectorType) and a.vtype == b.vtype:
                out = self._fresh(a.vtype)
                ir.append(IRPrimOp(out, 'binop', (a, b), extra='/'))
                return out
        raise WarpCompileError(
            f'In {self.name!r} line {lineno}: unsupported operator {type(op).__name__} '
            f'between {a.vtype.name} and {b.vtype.name}'
        )

    def _lower_select(
        self, cond: SSAVal, a: SSAVal, b: SSAVal, ir: list[IRStmt], lineno: int
    ) -> SSAVal:
        if a.vtype != b.vtype:
            if isinstance(a.vtype, ScalarType) and isinstance(b.vtype, ScalarType):
                a, b, _ = self._promote_scalars(a, b, ir)
            else:
                raise WarpCompileError(
                    f'In {self.name!r} line {lineno}: select/where branches have mismatched types '
                    f'{a.vtype.name} vs {b.vtype.name}'
                )
        out = self._fresh(a.vtype)
        ir.append(IRPrimOp(out, 'builtin', (cond, a, b), extra='select'))
        return out

    def _lower_call_stmt_or_expr(
        self, node: ast.Call, env: dict[str, SSAVal], ir: list[IRStmt], *, as_stmt: bool
    ) -> SSAVal | None:
        if node.keywords:
            raise WarpCompileError(f'In {self.name!r} line {node.lineno}: keyword arguments in device calls are not supported')
        kind, target = self._resolve_callable(node.func)
        if kind == 'func':
            vals = self._lower_func_call(target, node.args, env, ir, node.lineno)
            if as_stmt:
                return None
            if len(vals) != 1:
                raise WarpCompileError(
                    f'In {self.name!r} line {node.lineno}: @fg_func {target.name!r} returned {len(vals)} values'
                )
            return vals[0]

        op = target
        args_ast = node.args

        # atomic_add(arr, idx, val) or atomic_add(arr, i, j, val) or atomic_add(arr, (i, j), val)
        if op == 'atomic_add':
            return self._lower_atomic_add(args_ast, env, ir, node.lineno, as_stmt=as_stmt)

        # Thread/block intrinsics
        if op == 'tid':
            if self.dim_ndim != 1:
                raise WarpCompileError(
                    f'In {self.name!r} line {node.lineno}: scalar tid() requires 1D dim; '
                    f'use tuple unpack (i, j = tid()) for {self.dim_ndim}D launch'
                )
            out = self._fresh(INT32, prefix='_tid')
            ir.append(IRPrimOp(out, 'tid_comp', (), extra=0))
            return out
        if op in ('block_dim', 'thread_idx', 'block_idx'):
            out = self._fresh(INT32)
            ir.append(IRPrimOp(out, op, ()))
            return out

        vals = [self.lower_expr(a, env, ir) for a in args_ast]

        # Type casts / scalar constructors
        if op in ('float32', 'float64', 'real_t', 'float'):
            if len(vals) == 0:
                return self._emit_const(0.0, ir, self.real_scalar)
            return self._coerce(vals[0], self.real_scalar, ir)
        if op in ('int32', 'int'):
            if len(vals) == 0:
                return self._emit_const(0, ir, INT32)
            return self._coerce(vals[0], INT32, ir)
        if op == 'uint32':
            if len(vals) == 0:
                return self._emit_const(0, ir, UINT32)
            return self._coerce(vals[0], UINT32, ir)
        if op in ('bool_', 'bool'):
            if len(vals) == 0:
                return self._emit_const(False, ir, BOOL_)
            return self._coerce(vals[0], BOOL_, ir)

        # Composite constructors
        if op in ('vec2', 'vec2f', 'vec2d'):
            return self._lower_vec_ctor(2, vals, ir, node.lineno)
        if op in ('vec3', 'vec3f', 'vec3d'):
            return self._lower_vec_ctor(3, vals, ir, node.lineno)
        if op in ('vec4', 'vec4f', 'vec4d'):
            return self._lower_vec_ctor(4, vals, ir, node.lineno)
        if op in ('quat', 'quatf', 'quatd'):
            if len(vals) == 0:
                out = self._fresh(self._spec(QUAT))
                ir.append(IRPrimOp(out, 'builtin', (), extra='quat_identity'))
                return out
            if len(vals) == 4:
                cvals = tuple(self._coerce(v, self.real_scalar, ir) for v in vals)
                out = self._fresh(self._spec(QUAT))
                ir.append(IRPrimOp(out, 'ctor_quat', cvals))
                return out
            raise WarpCompileError(f'In {self.name!r} line {node.lineno}: quat() expects 0 or 4 args')
        if op in ('mat33', 'mat33f', 'mat33d'):
            if len(vals) == 0:
                out = self._fresh(self._spec(MAT33))
                ir.append(IRPrimOp(out, 'zero', ()))
                return out
            if len(vals) == 1:
                s = self._coerce(vals[0], self.real_scalar, ir)
                z = self._emit_const(0.0, ir, self.real_scalar)
                out = self._fresh(self._spec(MAT33))
                ir.append(IRPrimOp(out, 'ctor_mat33', (s, z, z, z, s, z, z, z, s)))
                return out
            if len(vals) == 9:
                cvals = tuple(self._coerce(v, self.real_scalar, ir) for v in vals)
                out = self._fresh(self._spec(MAT33))
                ir.append(IRPrimOp(out, 'ctor_mat33', cvals))
                return out
            raise WarpCompileError(f'In {self.name!r} line {node.lineno}: mat33() expects 0, 1, or 9 args')
        if op in ('transform', 'transformf', 'transformd'):
            if len(vals) == 0:
                out = self._fresh(self._spec(TRANSFORM))
                ir.append(IRPrimOp(out, 'builtin', (), extra='transform_identity'))
                return out
            if len(vals) == 2 and isinstance(vals[0].vtype, VectorType) and vals[0].vtype.dim == 3 and isinstance(vals[1].vtype, QuatType):
                out = self._fresh(self._spec(TRANSFORM))
                ir.append(IRPrimOp(out, 'ctor_transform', (vals[0], vals[1])))
                return out
            raise WarpCompileError(f'In {self.name!r} line {node.lineno}: transform() expects 0 or 2 args (vec3, quat)')

        # Identity helpers
        if op == 'quat_identity':
            out = self._fresh(self._spec(QUAT))
            ir.append(IRPrimOp(out, 'builtin', (), extra='quat_identity'))
            return out
        if op == 'mat33_identity':
            out = self._fresh(self._spec(MAT33))
            ir.append(IRPrimOp(out, 'builtin', (), extra='mat33_identity'))
            return out
        if op == 'transform_identity':
            out = self._fresh(self._spec(TRANSFORM))
            ir.append(IRPrimOp(out, 'builtin', (), extra='transform_identity'))
            return out

        # select / where
        if op in ('select', 'where'):
            if len(vals) != 3:
                raise WarpCompileError(f'In {self.name!r} line {node.lineno}: {op}() expects 3 args (cond, a, b)')
            cond = self._coerce(vals[0], BOOL_, ir)
            return self._lower_select(cond, vals[1], vals[2], ir, node.lineno)

        # Vector ops
        if op == 'dot':
            assert len(vals) == 2 and vals[0].vtype == vals[1].vtype
            out = self._fresh(self.real_scalar)
            ir.append(IRPrimOp(out, 'builtin', (vals[0], vals[1]), extra='dot'))
            return out
        if op == 'cross':
            assert len(vals) == 2
            out = self._fresh(self._spec(VEC3))
            ir.append(IRPrimOp(out, 'builtin', (vals[0], vals[1]), extra='cross'))
            return out
        if op in ('length', 'length_sq'):
            assert len(vals) == 1
            out = self._fresh(self.real_scalar)
            ir.append(IRPrimOp(out, 'builtin', (vals[0],), extra=op))
            return out
        if op == 'normalize':
            assert len(vals) == 1
            out = self._fresh(vals[0].vtype)
            ir.append(IRPrimOp(out, 'builtin', (vals[0],), extra='normalize'))
            return out

        # Scalar/elementwise math
        if op in ('min', 'max'):
            assert len(vals) == 2
            a, b = vals
            if isinstance(a.vtype, ScalarType) and isinstance(b.vtype, ScalarType):
                a, b, rt = self._promote_scalars(a, b, ir)
                out = self._fresh(rt)
            elif a.vtype == b.vtype and isinstance(a.vtype, VectorType):
                out = self._fresh(a.vtype)
            else:
                raise WarpCompileError(f'In {self.name!r} line {node.lineno}: {op}() type mismatch {a.vtype.name}, {b.vtype.name}')
            ir.append(IRPrimOp(out, 'builtin', (a, b), extra=op))
            return out
        if op == 'clamp':
            assert len(vals) == 3
            x, lo, hi = vals
            if isinstance(x.vtype, ScalarType):
                if x.vtype.is_float_based or lo.vtype.is_float_based or hi.vtype.is_float_based:
                    rt = self.real_scalar
                else:
                    rt = INT32
                x, lo, hi = self._coerce(x, rt, ir), self._coerce(lo, rt, ir), self._coerce(hi, rt, ir)
                out = self._fresh(rt)
            elif isinstance(x.vtype, VectorType) and x.vtype == lo.vtype == hi.vtype:
                out = self._fresh(x.vtype)
            else:
                raise WarpCompileError(f'In {self.name!r} line {node.lineno}: clamp() type mismatch')
            ir.append(IRPrimOp(out, 'builtin', (x, lo, hi), extra='clamp'))
            return out
        if op == 'abs':
            assert len(vals) == 1
            out = self._fresh(vals[0].vtype)
            ir.append(IRPrimOp(out, 'builtin', (vals[0],), extra='abs'))
            return out
        if op in ('sign', 'sqrt', 'sin', 'cos', 'tan', 'asin', 'acos', 'exp', 'log', 'tanh', 'floor', 'ceil'):
            assert len(vals) == 1
            x = self._coerce(vals[0], self.real_scalar, ir)
            out = self._fresh(self.real_scalar)
            ir.append(IRPrimOp(out, 'builtin', (x,), extra=op))
            return out
        if op in ('atan2', 'pow'):
            assert len(vals) == 2
            a = self._coerce(vals[0], self.real_scalar, ir)
            b = self._coerce(vals[1], self.real_scalar, ir)
            out = self._fresh(self.real_scalar)
            ir.append(IRPrimOp(out, 'builtin', (a, b), extra=op))
            return out

        # Quaternion ops
        if op == 'quat_conj':
            assert len(vals) == 1
            out = self._fresh(self._spec(QUAT))
            ir.append(IRPrimOp(out, 'builtin', (vals[0],), extra='quat_conj'))
            return out
        if op == 'quat_mul':
            assert len(vals) == 2
            out = self._fresh(self._spec(QUAT))
            ir.append(IRPrimOp(out, 'builtin', (vals[0], vals[1]), extra='quat_mul'))
            return out
        if op in ('quat_rotate', 'quat_rotate_inv'):
            assert len(vals) == 2
            out = self._fresh(self._spec(VEC3))
            ir.append(IRPrimOp(out, 'builtin', (vals[0], vals[1]), extra=op))
            return out
        if op == 'quat_from_axis_angle':
            assert len(vals) == 2
            ang = self._coerce(vals[1], self.real_scalar, ir)
            out = self._fresh(self._spec(QUAT))
            ir.append(IRPrimOp(out, 'builtin', (vals[0], ang), extra='quat_from_axis_angle'))
            return out
        if op == 'quat_to_mat33':
            assert len(vals) == 1
            out = self._fresh(self._spec(MAT33))
            ir.append(IRPrimOp(out, 'builtin', (vals[0],), extra='quat_to_mat33'))
            return out

        # Mat33 ops
        if op in ('mat33_transpose', 'mat33_inv'):
            assert len(vals) == 1
            out = self._fresh(self._spec(MAT33))
            ir.append(IRPrimOp(out, 'builtin', (vals[0],), extra=op))
            return out
        if op == 'mat33_det':
            assert len(vals) == 1
            out = self._fresh(self.real_scalar)
            ir.append(IRPrimOp(out, 'builtin', (vals[0],), extra='mat33_det'))
            return out
        if op == 'mat33_mul':
            assert len(vals) == 2
            out = self._fresh(self._spec(MAT33))
            ir.append(IRPrimOp(out, 'builtin', (vals[0], vals[1]), extra='mat33_mul'))
            return out
        if op == 'mat33_mul_vec':
            assert len(vals) == 2
            out = self._fresh(self._spec(VEC3))
            ir.append(IRPrimOp(out, 'builtin', (vals[0], vals[1]), extra='mat33_mul_vec'))
            return out

        # Transform ops
        if op in ('transform_point', 'transform_vector'):
            assert len(vals) == 2
            out = self._fresh(self._spec(VEC3))
            ir.append(IRPrimOp(out, 'builtin', (vals[0], vals[1]), extra=op))
            return out
        if op == 'transform_mul':
            assert len(vals) == 2
            out = self._fresh(self._spec(TRANSFORM))
            ir.append(IRPrimOp(out, 'builtin', (vals[0], vals[1]), extra='transform_mul'))
            return out
        if op == 'transform_inverse':
            assert len(vals) == 1
            out = self._fresh(self._spec(TRANSFORM))
            ir.append(IRPrimOp(out, 'builtin', (vals[0],), extra='transform_inverse'))
            return out

        raise WarpCompileError(f'In {self.name!r} line {node.lineno}: unhandled built-in {op!r}')

    def _lower_vec_ctor(self, dim: int, vals: list[SSAVal], ir: list[IRStmt], lineno: int) -> SSAVal:
        vt = self._spec(VectorType(dim, None))
        if len(vals) == 0:
            out = self._fresh(vt)
            ir.append(IRPrimOp(out, 'zero', ()))
            return out
        if len(vals) == 1:
            s = self._coerce(vals[0], self.real_scalar, ir)
            out = self._fresh(vt)
            ir.append(IRPrimOp(out, f'ctor_vec{dim}', (s,) * dim))
            return out
        if dim == 4 and len(vals) == 2 and isinstance(vals[0].vtype, VectorType) and vals[0].vtype.dim == 3:
            v3 = vals[0]
            w = self._coerce(vals[1], self.real_scalar, ir)
            vx = self._lower_getattr_val(v3, 'x', ir, lineno)
            vy = self._lower_getattr_val(v3, 'y', ir, lineno)
            vz = self._lower_getattr_val(v3, 'z', ir, lineno)
            out = self._fresh(vt)
            ir.append(IRPrimOp(out, 'ctor_vec4', (vx, vy, vz, w)))
            return out
        if len(vals) == dim:
            cvals = tuple(self._coerce(v, self.real_scalar, ir) for v in vals)
            out = self._fresh(vt)
            ir.append(IRPrimOp(out, f'ctor_vec{dim}', cvals))
            return out
        raise WarpCompileError(f'In {self.name!r} line {lineno}: vec{dim}() expects 0, 1, or {dim} args, got {len(vals)}')

    def _lower_atomic_add(
        self, args_ast: list[ast.expr], env: dict[str, SSAVal], ir: list[IRStmt], lineno: int, *, as_stmt: bool
    ) -> SSAVal | None:
        if len(args_ast) < 3:
            raise WarpCompileError(f'In {self.name!r} line {lineno}: atomic_add expects (arr, idx..., val)')
        arr_node = args_ast[0]
        if not isinstance(arr_node, ast.Name) or arr_node.id not in self.array_params:
            raise WarpCompileError(f'In {self.name!r} line {lineno}: atomic_add first arg must be an array parameter')
        arr_name = arr_node.id
        arr_type = self.array_params[arr_name]
        # Support atomic_add(arr, (i, j), val) OR atomic_add(arr, i, j, val)
        if len(args_ast) == 3 and isinstance(args_ast[1], (ast.Tuple, ast.List)):
            idx_nodes = list(args_ast[1].elts)
            val_node = args_ast[2]
        else:
            idx_nodes = list(args_ast[1:-1])
            val_node = args_ast[-1]
        if len(idx_nodes) != arr_type.ndim:
            raise WarpCompileError(
                f'In {self.name!r} line {lineno}: atomic_add on {arr_type.ndim}D array {arr_name!r} got {len(idx_nodes)} indices'
            )
        idx_vals = tuple(self._coerce(self.lower_expr(n, env, ir), INT32, ir) for n in idx_nodes)
        val = self.lower_expr(val_node, env, ir)
        if isinstance(val.vtype, ScalarType) and isinstance(arr_type.dtype, ScalarType) and val.vtype != arr_type.dtype:
            val = self._coerce(val, arr_type.dtype, ir)
        if val.vtype != arr_type.dtype:
            raise WarpCompileError(
                f'In {self.name!r} line {lineno}: atomic_add value type {val.vtype.name} != {arr_type.dtype.name}'
            )
        self._mark_arr(arr_name, atomic=True)
        if as_stmt:
            ir.append(IRArrayStore(arr_name, arr_type, idx_vals, val, is_atomic=True))
            return None
        if self.compiler.diff:
            raise WarpCompileError(
                f'In {self.name!r} line {lineno}: expression-form `old = atomic_add(...)` has '
                f'nondeterministic GPU thread ordering and cannot be replayed in diff=True kernels; '
                f'use statement-form `atomic_add(arr, idx, val)` or decorate with `@fg_kernel(diff=False)`.'
            )
        out = self._fresh(arr_type.dtype)
        ir.append(IRPrimOp(out, 'atomic_add_expr', (*idx_vals, val), extra=(arr_name, arr_type)))
        return out

    def _lower_func_call(
        self, func_def: FuncDef, args_ast: list[ast.expr], env: dict[str, SSAVal], ir: list[IRStmt], lineno: int
    ) -> tuple[SSAVal, ...]:
        if len(args_ast) != len(func_def.param_names):
            raise WarpCompileError(
                f'In {self.name!r} line {lineno}: @fg_func {func_def.name!r} expects '
                f'{len(func_def.param_names)} args, got {len(args_ast)}'
            )
        unit = self.compiler.ensure_func_compiled(func_def)
        val_args: list[SSAVal] = []
        arr_args: list[tuple[str, ArrayType]] = []
        arg_order: list[tuple[str, int]] = []
        for (pname, expected_t), arg_node in zip(unit.param_specs, args_ast):
            if isinstance(expected_t, ArrayType):
                if not isinstance(arg_node, ast.Name) or arg_node.id not in self.array_params:
                    raise WarpCompileError(
                        f'In {self.name!r} line {lineno}: @fg_func {func_def.name!r} arg {pname!r} requires array parameter'
                    )
                caller_arr = arg_node.id
                caller_at = self.array_params[caller_arr]
                if caller_at != expected_t:
                    raise WarpCompileError(
                        f'In {self.name!r} line {lineno}: @fg_func {func_def.name!r} arg {pname!r} expects '
                        f'{expected_t.name}, got {caller_at.name}'
                    )
                # Propagate array access flags from callee to caller!
                r, w, a = unit.param_access.get(pname, (False, False, False))
                self._mark_arr(caller_arr, read=r, write=w, atomic=a)
                arg_order.append(('arr', len(arr_args)))
                arr_args.append((caller_arr, caller_at))
            else:
                v = self.lower_expr(arg_node, env, ir)
                if isinstance(v.vtype, ScalarType) and isinstance(expected_t, ScalarType) and v.vtype != expected_t:
                    v = self._coerce(v, expected_t, ir)
                if v.vtype != expected_t:
                    raise WarpCompileError(
                        f'In {self.name!r} line {lineno}: @fg_func {func_def.name!r} arg {pname!r} expects '
                        f'{expected_t.name}, got {v.vtype.name}'
                    )
                arg_order.append(('val', len(val_args)))
                val_args.append(v)

        outs = tuple(self._fresh(rt, prefix=f'_fn_{func_def.name}_') for rt in unit.ret_types)
        ir.append(IRFuncCall(outs, unit.c_name, tuple(val_args), tuple(arr_args), tuple(arg_order)))
        return outs


_CMP_MAP = {
    ast.Lt: '<',
    ast.LtE: '<=',
    ast.Gt: '>',
    ast.GtE: '>=',
    ast.Eq: '==',
    ast.NotEq: '!=',
}

_BINOP_MAP = {
    ast.Add: '+',
    ast.Sub: '-',
    ast.Mult: '*',
    ast.Div: '/',
    ast.FloorDiv: '/',
    ast.Mod: '%',
    ast.BitAnd: '&',
    ast.BitOr: '|',
    ast.BitXor: '^',
    ast.LShift: '<<',
    ast.RShift: '>>',
}


def _load_copy(expr: ast.expr) -> ast.expr:
    """Deep-copy an assignment target AST node with ``ast.Load()`` context."""
    import copy

    cp = copy.deepcopy(expr)
    for sub in ast.walk(cp):
        if hasattr(sub, 'ctx'):
            sub.ctx = ast.Load()  # type: ignore[attr-defined]
    return cp


# ---------------------------------------------------------------------------
# CUDA C++ Emitter (Forward & Source-to-Source Reverse-Mode Adjoint)
# ---------------------------------------------------------------------------
_LOOP_CKPT_MAX = 64


class _CudaEmitter:
    """Emits forward and source-to-source reverse-mode CUDA C++ code from typed SSA IR."""

    def __init__(self, real_dtype: str, compiled_funcs: dict[str, _CompiledFuncUnit]) -> None:
        self.real_dtype = real_dtype
        self.compiled_funcs = compiled_funcs

    def ctype(self, wt: WarpType) -> str:
        return wt.cuda_type(self.real_dtype)

    def _flat_idx(self, arr_name: str, arr_type: ArrayType, indices: tuple[SSAVal, ...]) -> str:
        if arr_type.ndim == 1:
            return indices[0].name
        if arr_type.ndim == 2:
            return f'(({indices[0].name}) * {arr_name}.shape1 + ({indices[1].name}))'
        return f'((({indices[0].name}) * {arr_name}.shape1 + ({indices[1].name})) * {arr_name}.shape2 + ({indices[2].name}))'

    def _lit(self, value: int | float | bool, vtype: WarpType) -> str:
        if isinstance(vtype, ScalarType):
            if vtype.is_bool:
                return 'true' if value else 'false'
            if vtype == INT32:
                return f'((int32_t){int(value)})'
            if vtype == UINT32:
                return f'((uint32_t){int(value)}u)'
            # Float literal
            f = float(value)
            if math.isnan(f):
                return 'R(0.0) / R(0.0)'
            if math.isinf(f):
                return 'R(1e38)' if f > 0 else 'R(-1e38)'
            return f'R({repr(f)})'
        raise WarpCompileError(f'Cannot format literal of type {vtype.name}')

    # -- Collect all SSA declarations needed before an if-branch or block in _bwd --
    def _collect_block_decls(
        self,
        stmts: list[IRStmt],
        *,
        include_loop_ckpts: bool,
    ) -> tuple[list[SSAVal], list[tuple[IRFor, int]]]:
        """Collect SSA vals & loop checkpoint specs that must remain in scope across fwd->bwd."""
        vals: list[SSAVal] = []
        loops: list[tuple[IRFor, int]] = []
        seen: set[str] = set()

        def _add(v: SSAVal) -> None:
            if v.name not in seen:
                seen.add(v.name)
                vals.append(v)

        for st in stmts:
            if isinstance(st, IRPrimOp):
                _add(st.out)
            elif isinstance(st, IRFuncCall):
                for o in st.outs:
                    _add(o)
            elif isinstance(st, IRIf):
                # Inside `if`, forward SSA values of both branches stay in scope for reverse `if`
                t_vals, t_loops = self._collect_block_decls(st.then_stmts, include_loop_ckpts=include_loop_ckpts)
                e_vals, e_loops = self._collect_block_decls(st.else_stmts, include_loop_ckpts=include_loop_ckpts)
                for v in t_vals + e_vals:
                    _add(v)
                loops.extend(t_loops)
                loops.extend(e_loops)
                for m, _, _ in st.merges:
                    _add(m)
            elif isinstance(st, IRFor):
                for _, _, _, post_v in st.loop_carried:
                    _add(post_v)
                if include_loop_ckpts:
                    cap = st.const_trip if (st.const_trip is not None and 0 < st.const_trip <= _LOOP_CKPT_MAX) else _LOOP_CKPT_MAX
                    if st.const_trip == 0:
                        cap = 0
                    loops.append((st, cap))
        return vals, loops

    def _collect_adj_vals(self, stmts: list[IRStmt]) -> list[SSAVal]:
        """Collect all differentiable SSA values in ``stmts`` (excluding inner loop bodies)."""
        vals: list[SSAVal] = []
        seen: set[str] = set()

        def _add(v: SSAVal) -> None:
            if v.vtype.is_differentiable and v.name not in seen:
                seen.add(v.name)
                vals.append(v)

        for st in stmts:
            if isinstance(st, IRPrimOp):
                _add(st.out)
            elif isinstance(st, IRFuncCall):
                for o in st.outs:
                    _add(o)
            elif isinstance(st, IRIf):
                for v in self._collect_adj_vals(st.then_stmts):
                    _add(v)
                for v in self._collect_adj_vals(st.else_stmts):
                    _add(v)
                for m, _, _ in st.merges:
                    _add(m)
            elif isinstance(st, IRFor):
                for _, _, _, post_v in st.loop_carried:
                    _add(post_v)
        return vals

    def emit_fwd_stmts(
        self,
        stmts: list[IRStmt],
        indent: str,
        *,
        predeclared: set[str],
        emit_stores: bool,
        emit_loop_ckpts: bool,
    ) -> list[str]:
        lines: list[str] = []
        for st in stmts:
            if isinstance(st, IRPrimOp):
                lines.append(self._emit_prim_fwd(st, indent, predeclared, emit_stores=emit_stores))
            elif isinstance(st, IRArrayStore):
                if emit_stores:
                    flat = self._flat_idx(st.arr_name, st.arr_type, st.indices)
                    if st.is_atomic:
                        lines.append(f'{indent}fg_atomic_add_val(&{st.arr_name}.data[{flat}], {st.value.name});')
                    elif st.is_add_assign:
                        lines.append(
                            f'{indent}{st.arr_name}.data[{flat}] = fg_add({st.arr_name}.data[{flat}], {st.value.name});'
                        )
                    else:
                        lines.append(f'{indent}{st.arr_name}.data[{flat}] = {st.value.name};')
            elif isinstance(st, IRFuncCall):
                lines.extend(self._emit_func_call_fwd(st, indent, predeclared, emit_stores=emit_stores))
            elif isinstance(st, IRIf):
                # Ensure any branch-local SSA vals referenced by st.merges are declared before `if`
                then_defined = {v.name for v in self._collect_block_decls(st.then_stmts, include_loop_ckpts=False)[0]}
                else_defined = {v.name for v in self._collect_block_decls(st.else_stmts, include_loop_ckpts=False)[0]}
                then_pre = set(predeclared)
                else_pre = set(predeclared)
                for _, tv, ev in st.merges:
                    if tv.name in then_defined and tv.name not in then_pre:
                        lines.append(f'{indent}{self.ctype(tv.vtype)} {tv.name} = fg_zero<{self.ctype(tv.vtype)}>();')
                        then_pre.add(tv.name)
                    if ev.name in else_defined and ev.name not in else_pre:
                        lines.append(f'{indent}{self.ctype(ev.vtype)} {ev.name} = fg_zero<{self.ctype(ev.vtype)}>();')
                        else_pre.add(ev.name)
                lines.append(f'{indent}if ({st.cond.name}) {{')
                lines.extend(
                    self.emit_fwd_stmts(
                        st.then_stmts,
                        indent + '    ',
                        predeclared=then_pre,
                        emit_stores=emit_stores,
                        emit_loop_ckpts=emit_loop_ckpts,
                    )
                )
                if st.else_stmts:
                    lines.append(f'{indent}}} else {{')
                    lines.extend(
                        self.emit_fwd_stmts(
                            st.else_stmts,
                            indent + '    ',
                            predeclared=else_pre,
                            emit_stores=emit_stores,
                            emit_loop_ckpts=emit_loop_ckpts,
                        )
                    )
                lines.append(f'{indent}}}')
                for m, tv, ev in st.merges:
                    decl = '' if m.name in predeclared else f'{self.ctype(m.vtype)} '
                    lines.append(f'{indent}{decl}{m.name} = ({st.cond.name}) ? ({tv.name}) : ({ev.name});')
            elif isinstance(st, IRFor):
                lines.extend(
                    self._emit_for_fwd(
                        st,
                        indent,
                        predeclared=predeclared,
                        emit_stores=emit_stores,
                        emit_loop_ckpts=emit_loop_ckpts,
                    )
                )
        return lines

    def _emit_prim_fwd(self, st: IRPrimOp, indent: str, predeclared: set[str], *, emit_stores: bool = True) -> str:
        out = st.out
        decl = '' if out.name in predeclared else f'{self.ctype(out.vtype)} '
        op = st.op
        args = st.args
        extra = st.extra

        if op == 'const':
            expr = self._lit(extra, out.vtype)
        elif op == 'zero':
            expr = f'fg_zero<{self.ctype(out.vtype)}>()'
        elif op == 'copy':
            expr = args[0].name
        elif op == 'cast':
            expr = f'static_cast<{self.ctype(out.vtype)}>({args[0].name})'
        elif op == 'tid_comp':
            expr = f'_fg_tid{extra}'
        elif op == 'block_dim':
            expr = 'static_cast<int32_t>(blockDim.x)'
        elif op == 'thread_idx':
            expr = 'static_cast<int32_t>(threadIdx.x)'
        elif op == 'block_idx':
            expr = 'static_cast<int32_t>(blockIdx.x)'
        elif op == 'arr_shape':
            arr_n, s_attr = extra
            expr = f'{arr_n}.{s_attr}'
        elif op == 'unary':
            if extra == '-':
                expr = f'fg_neg({args[0].name})'
            elif extra == 'not':
                expr = f'(!({args[0].name}))'
            else:
                raise WarpCompileError(f'Unknown unary op {extra!r}')
        elif op == 'binop':
            a, b = args[0].name, args[1].name
            if extra == '+':
                expr = f'fg_add({a}, {b})'
            elif extra == '-':
                expr = f'fg_sub({a}, {b})'
            elif extra == '*':
                expr = f'fg_mul({a}, {b})'
            elif extra == '/':
                if isinstance(out.vtype, ScalarType) and out.vtype.is_integer:
                    expr = f'({a} / {b})'
                else:
                    expr = f'fg_div({a}, {b})'
            else:
                expr = f'(({a}) {extra} ({b}))'
        elif op == 'cmp':
            expr = f'(({args[0].name}) {extra} ({args[1].name}))'
        elif op == 'boolop':
            cop = '&&' if extra == 'and' else '||'
            expr = f'(({args[0].name}) {cop} ({args[1].name}))'
        elif op == 'getattr':
            expr = f'({args[0].name}.{extra})'
        elif op == 'setattr':
            parent, new_val = args
            return (
                f'{indent}{decl}{out.name} = {parent.name}; '
                f'{out.name}.{extra} = {new_val.name};'
            )
        elif op == 'vec_getitem':
            expr = f'fg_get_comp({args[0].name}, {args[1].name})'
        elif op == 'mat_getitem':
            expr = f'({args[0].name}.m[({args[1].name}) * 3 + ({args[2].name})])'
        elif op == 'arr_load':
            arr_name, arr_type = extra
            flat = self._flat_idx(arr_name, arr_type, args)
            expr = f'{arr_name}.data[{flat}]'
        elif op == 'atomic_add_expr':
            arr_name, arr_type = extra
            idx_vals = args[:-1]
            val = args[-1]
            flat = self._flat_idx(arr_name, arr_type, idx_vals)
            if emit_stores:
                expr = f'fg_atomic_add_val(&{arr_name}.data[{flat}], {val.name})'
            else:
                # Defense-in-depth: never mutate primal buffers during backward replay
                expr = f'fg_zero<{self.ctype(out.vtype)}>()'
        elif op == 'ctor_vec2':
            expr = f'fg_vec2{{{args[0].name}, {args[1].name}}}'
        elif op == 'ctor_vec3':
            expr = f'fg_vec3{{{args[0].name}, {args[1].name}, {args[2].name}}}'
        elif op == 'ctor_vec4':
            expr = f'fg_vec4{{{args[0].name}, {args[1].name}, {args[2].name}, {args[3].name}}}'
        elif op == 'ctor_quat':
            expr = f'fg_quat{{{args[0].name}, {args[1].name}, {args[2].name}, {args[3].name}}}'
        elif op == 'ctor_mat33':
            comps = ', '.join(a.name for a in args)
            expr = f'fg_mat33{{{{{comps}}}}}'
        elif op == 'ctor_transform':
            expr = f'fg_transform{{{args[0].name}, {args[1].name}}}'
        elif op == 'builtin':
            a_str = ', '.join(a.name for a in args)
            expr = f'fg_{extra}({a_str})'
        else:
            raise WarpCompileError(f'Unknown IRPrimOp {op!r}')
        return f'{indent}{decl}{out.name} = {expr};'

    def _emit_func_call_fwd(
        self, st: IRFuncCall, indent: str, predeclared: set[str], *, emit_stores: bool = True
    ) -> list[str]:
        unit = self.compiled_funcs[st.func_c_name]
        call_args: list[str] = []
        for kind, idx in st.arg_order:
            if kind == 'val':
                call_args.append(st.args[idx].name)
            else:
                call_args.append(st.array_args[idx][0])
        arg_str = ', '.join(call_args)
        callee = st.func_c_name if emit_stores else f'{st.func_c_name}_replay'
        if len(st.outs) == 0:
            return [f'{indent}{callee}({arg_str});']
        if len(st.outs) == 1:
            o = st.outs[0]
            decl = '' if o.name in predeclared else f'{self.ctype(o.vtype)} '
            return [f'{indent}{decl}{o.name} = {callee}({arg_str});']
        tmp_s = f'_fret_{st.outs[0].name}'
        lines = [f'{indent}{unit.ret_struct_name} {tmp_s} = {callee}({arg_str});']
        for k, o in enumerate(st.outs):
            decl = '' if o.name in predeclared else f'{self.ctype(o.vtype)} '
            lines.append(f'{indent}{decl}{o.name} = {tmp_s}.r{k};')
        return lines

    def _emit_for_fwd(
        self,
        st: IRFor,
        indent: str,
        *,
        predeclared: set[str],
        emit_stores: bool,
        emit_loop_ckpts: bool,
    ) -> list[str]:
        lid = st.loop_id
        lines: list[str] = []
        trip_var = f'_trip_{lid}'
        stride_var = f'_stride_{lid}'
        trip_decl = '' if trip_var in predeclared else 'int32_t '
        lines.append(
            f'{indent}{trip_decl}{trip_var} = ({st.step.name} > 0) ? '
            f'(({st.stop.name} > {st.start.name}) ? (({st.stop.name} - {st.start.name} + {st.step.name} - 1) / {st.step.name}) : 0) : '
            f'((({st.step.name} < 0) && ({st.start.name} > {st.stop.name})) ? '
            f'(({st.start.name} - {st.stop.name} - {st.step.name} - 1) / (-{st.step.name})) : 0);'
        )
        cap = st.const_trip if (st.const_trip is not None and 0 < st.const_trip <= _LOOP_CKPT_MAX) else _LOOP_CKPT_MAX
        if st.const_trip == 0:
            cap = 0
        do_ckpt = emit_loop_ckpts and len(st.loop_carried) > 0 and cap > 0
        if do_ckpt:
            s_decl = '' if stride_var in predeclared else 'int32_t '
            lines.append(
                f'{indent}{s_decl}{stride_var} = ({trip_var} <= {cap}) ? 1 : (({trip_var} + {cap - 1}) / {cap});'
            )

        for k, (pre_v, _, _, _) in enumerate(st.loop_carried):
            lines.append(f'{indent}{self.ctype(pre_v.vtype)} _lc_{lid}_{k} = {pre_v.name};')

        lines.append(f'{indent}for (int32_t _it_{lid} = 0; _it_{lid} < {trip_var}; ++_it_{lid}) {{')
        inner = indent + '    '
        if do_ckpt:
            lines.append(f'{inner}if (_it_{lid} % {stride_var} == 0) {{')
            lines.append(f'{inner}    int32_t _cs_{lid} = _it_{lid} / {stride_var};')
            for k in range(len(st.loop_carried)):
                lines.append(f'{inner}    _ckpt_{lid}_{k}[_cs_{lid}] = _lc_{lid}_{k};')
            lines.append(f'{inner}}}')

        lines.append(f'{inner}int32_t {st.loop_var.name} = {st.start.name} + _it_{lid} * {st.step.name};')
        for k, (_, in_v, _, _) in enumerate(st.loop_carried):
            lines.append(f'{inner}{self.ctype(in_v.vtype)} {in_v.name} = _lc_{lid}_{k};')

        # Loop body has its own local lexical scope
        lines.extend(
            self.emit_fwd_stmts(
                st.body_stmts,
                inner,
                predeclared=set(),
                emit_stores=emit_stores,
                emit_loop_ckpts=False,
            )
        )
        for k, (_, _, out_v, _) in enumerate(st.loop_carried):
            lines.append(f'{inner}_lc_{lid}_{k} = {out_v.name};')
        lines.append(f'{indent}}}')

        for k, (_, _, _, post_v) in enumerate(st.loop_carried):
            decl = '' if post_v.name in predeclared else f'{self.ctype(post_v.vtype)} '
            lines.append(f'{indent}{decl}{post_v.name} = _lc_{lid}_{k};')
        return lines

    # -- Reverse-Mode Adjoint Emission --
    def emit_bwd_stmts(
        self,
        stmts: list[IRStmt],
        indent: str,
        *,
        arr_adj_in_names: dict[str, str | None],
        arr_adj_out_names: dict[str, str | None],
        arr_adj_clear_names: dict[str, str | None],
    ) -> list[str]:
        lines: list[str] = []
        for st in reversed(stmts):
            if isinstance(st, IRPrimOp):
                lines.extend(self._emit_prim_bwd(st, indent, arr_adj_in_names, arr_adj_out_names))
            elif isinstance(st, IRArrayStore):
                if st.arr_type.dtype.is_differentiable:
                    flat = self._flat_idx(st.arr_name, st.arr_type, st.indices)
                    adj_out_ptr = arr_adj_out_names.get(st.arr_name)
                    if adj_out_ptr is not None:
                        lines.append(
                            f'{indent}if ({adj_out_ptr} != nullptr) '
                            f'fg_acc(adj_{st.value.name}, {adj_out_ptr}[{flat}]);'
                        )
                    if not st.is_atomic and not st.is_add_assign:
                        adj_clear_ptr = arr_adj_clear_names.get(st.arr_name)
                        if adj_clear_ptr is not None:
                            et = self.ctype(st.arr_type.dtype)
                            lines.append(
                                f'{indent}if ({adj_clear_ptr} != nullptr) '
                                f'{adj_clear_ptr}[{flat}] = fg_zero<{et}>();'
                            )
            elif isinstance(st, IRFuncCall):
                lines.extend(
                    self._emit_func_call_bwd(st, indent, arr_adj_in_names, arr_adj_out_names, arr_adj_clear_names)
                )
            elif isinstance(st, IRIf):
                lines.append(f'{indent}if ({st.cond.name}) {{')
                inner = indent + '    '
                for m, tv, _ in st.merges:
                    if m.vtype.is_differentiable and not tv.is_const:
                        lines.append(f'{inner}fg_acc(adj_{tv.name}, adj_{m.name});')
                lines.extend(
                    self.emit_bwd_stmts(
                        st.then_stmts,
                        inner,
                        arr_adj_in_names=arr_adj_in_names,
                        arr_adj_out_names=arr_adj_out_names,
                        arr_adj_clear_names=arr_adj_clear_names,
                    )
                )
                lines.append(f'{indent}}} else {{')
                for m, _, ev in st.merges:
                    if m.vtype.is_differentiable and not ev.is_const:
                        lines.append(f'{inner}fg_acc(adj_{ev.name}, adj_{m.name});')
                lines.extend(
                    self.emit_bwd_stmts(
                        st.else_stmts,
                        inner,
                        arr_adj_in_names=arr_adj_in_names,
                        arr_adj_out_names=arr_adj_out_names,
                        arr_adj_clear_names=arr_adj_clear_names,
                    )
                )
                lines.append(f'{indent}}}')
            elif isinstance(st, IRFor):
                lines.extend(
                    self._emit_for_bwd(
                        st,
                        indent,
                        arr_adj_in_names=arr_adj_in_names,
                        arr_adj_out_names=arr_adj_out_names,
                        arr_adj_clear_names=arr_adj_clear_names,
                    )
                )
        return lines

    def _emit_prim_bwd(
        self,
        st: IRPrimOp,
        indent: str,
        arr_adj_in_names: dict[str, str | None],
        arr_adj_out_names: dict[str, str | None],
    ) -> list[str]:
        out = st.out
        if not out.vtype.is_differentiable:
            return []
        op = st.op
        args = st.args
        extra = st.extra
        ao = f'adj_{out.name}'

        def _acc(arg: SSAVal, expr: str) -> str | None:
            if not arg.vtype.is_differentiable or arg.is_const:
                return None
            return f'{indent}fg_acc(adj_{arg.name}, {expr});'

        def _ref(arg: SSAVal, dummy_prefix: str) -> tuple[str | None, str]:
            """Return (optional dummy decl line, lvalue ref string) for an adjoint out-param."""
            if not arg.vtype.is_differentiable or arg.is_const:
                dn = f'_dadj_{out.name}_{dummy_prefix}'
                return f'{indent}{self.ctype(arg.vtype)} {dn} = fg_zero<{self.ctype(arg.vtype)}>();', dn
            return None, f'adj_{arg.name}'

        if op in ('const', 'zero', 'tid_comp', 'block_dim', 'thread_idx', 'block_idx', 'arr_shape', 'cmp', 'boolop'):
            return []
        if op == 'copy':
            line = _acc(args[0], ao)
            return [line] if line else []
        if op == 'cast':
            if args[0].vtype.is_differentiable and not args[0].is_const:
                return [f'{indent}fg_acc(adj_{args[0].name}, static_cast<{self.ctype(args[0].vtype)}>({ao}));']
            return []
        if op == 'unary':
            if extra == '-':
                line = _acc(args[0], f'fg_neg({ao})')
                return [line] if line else []
            return []
        if op == 'binop':
            a, b = args
            lines: list[str] = []
            if extra == '+':
                for x in (a, b):
                    ln = _acc(x, ao)
                    if ln:
                        lines.append(ln)
            elif extra == '-':
                la = _acc(a, ao)
                lb = _acc(b, f'fg_neg({ao})')
                if la:
                    lines.append(la)
                if lb:
                    lines.append(lb)
            elif extra == '*':
                da, ra = _ref(a, 'a')
                db, rb = _ref(b, 'b')
                if da:
                    lines.append(da)
                if db:
                    lines.append(db)
                lines.append(f'{indent}fg_mul_adj({a.name}, {b.name}, {ao}, {ra}, {rb});')
            elif extra == '/':
                da, ra = _ref(a, 'a')
                db, rb = _ref(b, 'b')
                if da:
                    lines.append(da)
                if db:
                    lines.append(db)
                lines.append(f'{indent}fg_div_adj({a.name}, {b.name}, {ao}, {ra}, {rb});')
            return lines
        if op == 'getattr':
            base = args[0]
            if not base.vtype.is_differentiable or base.is_const:
                return []
            return [f'{indent}fg_acc(adj_{base.name}.{extra}, {ao});']
        if op == 'setattr':
            parent, new_val = args
            lines = []
            if new_val.vtype.is_differentiable and not new_val.is_const:
                lines.append(f'{indent}fg_acc(adj_{new_val.name}, {ao}.{extra});')
            if parent.vtype.is_differentiable and not parent.is_const:
                tmp_n = f'_sa_{out.name}'
                lines.append(f'{indent}{self.ctype(parent.vtype)} {tmp_n} = {ao};')
                lines.append(f'{indent}{tmp_n}.{extra} = fg_zero<{self.ctype(new_val.vtype)}>();')
                lines.append(f'{indent}fg_acc(adj_{parent.name}, {tmp_n});')
            return lines
        if op == 'vec_getitem':
            base, idx = args
            if not base.vtype.is_differentiable or base.is_const:
                return []
            return [f'{indent}fg_add_comp(adj_{base.name}, {idx.name}, {ao});']
        if op == 'mat_getitem':
            base, r, c = args
            if not base.vtype.is_differentiable or base.is_const:
                return []
            return [f'{indent}adj_{base.name}.m[({r.name}) * 3 + ({c.name})] += {ao};']
        if op == 'arr_load':
            arr_name, arr_type = extra
            adj_in_ptr = arr_adj_in_names.get(arr_name)
            if adj_in_ptr is None:
                return []
            flat = self._flat_idx(arr_name, arr_type, args)
            return [f'{indent}if ({adj_in_ptr} != nullptr) fg_adj_atomic_add(&{adj_in_ptr}[{flat}], {ao});']
        if op == 'atomic_add_expr':
            arr_name, arr_type = extra
            idx_vals = args[:-1]
            val = args[-1]
            adj_out_ptr = arr_adj_out_names.get(arr_name)
            if adj_out_ptr is None or not val.vtype.is_differentiable or val.is_const:
                return []
            flat = self._flat_idx(arr_name, arr_type, idx_vals)
            return [f'{indent}if ({adj_out_ptr} != nullptr) fg_acc(adj_{val.name}, {adj_out_ptr}[{flat}]);']
        if op == 'ctor_vec2':
            lines = []
            for a, f in zip(args, ('x', 'y')):
                ln = _acc(a, f'{ao}.{f}')
                if ln:
                    lines.append(ln)
            return lines
        if op == 'ctor_vec3':
            lines = []
            for a, f in zip(args, ('x', 'y', 'z')):
                ln = _acc(a, f'{ao}.{f}')
                if ln:
                    lines.append(ln)
            return lines
        if op in ('ctor_vec4', 'ctor_quat'):
            lines = []
            for a, f in zip(args, ('x', 'y', 'z', 'w')):
                ln = _acc(a, f'{ao}.{f}')
                if ln:
                    lines.append(ln)
            return lines
        if op == 'ctor_mat33':
            lines = []
            for k, a in enumerate(args):
                ln = _acc(a, f'{ao}.m[{k}]')
                if ln:
                    lines.append(ln)
            return lines
        if op == 'ctor_transform':
            lines = []
            lp = _acc(args[0], f'{ao}.p')
            lq = _acc(args[1], f'{ao}.q')
            if lp:
                lines.append(lp)
            if lq:
                lines.append(lq)
            return lines
        if op == 'builtin':
            if extra in ('quat_identity', 'mat33_identity', 'transform_identity'):
                return []
            if extra == 'select':
                cond, a, b = args
                lines = []
                da, ra = _ref(a, 'a')
                db, rb = _ref(b, 'b')
                if da:
                    lines.append(da)
                if db:
                    lines.append(db)
                lines.append(f'{indent}fg_select_adj({cond.name}, {a.name}, {b.name}, {ao}, {ra}, {rb});')
                return lines
            # Standard built-in: fg_<op>_adj(arg0, ..., adj_out, adj_arg0, ...)
            lines = []
            fwd_args = [a.name for a in args]
            adj_refs: list[str] = []
            for idx, a in enumerate(args):
                d, r = _ref(a, f'p{idx}')
                if d:
                    lines.append(d)
                adj_refs.append(r)
            all_a = ', '.join([*fwd_args, ao, *adj_refs])
            lines.append(f'{indent}fg_{extra}_adj({all_a});')
            return lines
        return []

    def _emit_func_call_bwd(
        self,
        st: IRFuncCall,
        indent: str,
        arr_adj_in_names: dict[str, str | None],
        arr_adj_out_names: dict[str, str | None],
        arr_adj_clear_names: dict[str, str | None],
    ) -> list[str]:
        unit = self.compiled_funcs[st.func_c_name]
        lines: list[str] = []
        call_args: list[str] = []
        # Primal args (exact match to forward order)
        for kind, idx in st.arg_order:
            if kind == 'val':
                call_args.append(st.args[idx].name)
            else:
                call_args.append(st.array_args[idx][0])
        # Upstream adjoints for return values
        for o in st.outs:
            if o.vtype.is_differentiable:
                call_args.append(f'adj_{o.name}')
        # Output adjoint refs/pointers for params
        for kind, idx in st.arg_order:
            if kind == 'val':
                v = st.args[idx]
                if v.vtype.is_differentiable:
                    if v.is_const:
                        dn = f'_dfadj_{st.func_c_name}_{idx}_{st.outs[0].name if st.outs else "v"}'
                        lines.append(f'{indent}{self.ctype(v.vtype)} {dn} = fg_zero<{self.ctype(v.vtype)}>();')
                        call_args.append(dn)
                    else:
                        call_args.append(f'adj_{v.name}')
            else:
                caller_arr, caller_at = st.array_args[idx]
                if caller_at.dtype.is_differentiable:
                    callee_pname = unit.param_specs[self._param_idx_of(st.arg_order, kind, idx)][0]
                    r, w, a = unit.param_access.get(callee_pname, (False, False, False))
                    if r:
                        call_args.append(arr_adj_in_names.get(caller_arr) or 'nullptr')
                    if w or a:
                        call_args.append(arr_adj_out_names.get(caller_arr) or 'nullptr')
                    if w:
                        call_args.append(arr_adj_clear_names.get(caller_arr) or 'nullptr')
        lines.append(f'{indent}{st.func_c_name}_adj({", ".join(call_args)});')
        return lines

    @staticmethod
    def _param_idx_of(arg_order: tuple[tuple[str, int], ...], kind: str, idx: int) -> int:
        for p_i, (k, i) in enumerate(arg_order):
            if k == kind and i == idx:
                return p_i
        raise AssertionError('Unreachable')

    def _emit_for_bwd(
        self,
        st: IRFor,
        indent: str,
        *,
        arr_adj_in_names: dict[str, str | None],
        arr_adj_out_names: dict[str, str | None],
        arr_adj_clear_names: dict[str, str | None],
    ) -> list[str]:
        lid = st.loop_id
        trip_var = f'_trip_{lid}'
        stride_var = f'_stride_{lid}'
        if st.const_trip == 0:
            lines_zero: list[str] = []
            for pre_v, _, _, post_v in st.loop_carried:
                if pre_v.vtype.is_differentiable and not pre_v.is_const:
                    lines_zero.append(f'{indent}fg_acc(adj_{pre_v.name}, adj_{post_v.name});')
            return lines_zero
        cap = st.const_trip if (st.const_trip is not None and 0 < st.const_trip <= _LOOP_CKPT_MAX) else _LOOP_CKPT_MAX
        do_ckpt = len(st.loop_carried) > 0 and cap > 0

        lines: list[str] = []
        # Initialize reverse loop-carried adjoints from post_v
        for k, (pre_v, _, _, post_v) in enumerate(st.loop_carried):
            if pre_v.vtype.is_differentiable:
                lines.append(f'{indent}{self.ctype(pre_v.vtype)} adj__lc_{lid}_{k} = adj_{post_v.name};')

        lines.append(f'{indent}for (int32_t _it_{lid} = {trip_var} - 1; _it_{lid} >= 0; --_it_{lid}) {{')
        inner = indent + '    '

        # 1. Restore exact loop-carried state at start of iteration `_it`
        if do_ckpt:
            lines.append(f'{inner}int32_t _cidx_{lid} = _it_{lid} / {stride_var};')
            lines.append(f'{inner}int32_t _base_{lid} = _cidx_{lid} * {stride_var};')
            for k, (pre_v, _, _, _) in enumerate(st.loop_carried):
                lines.append(f'{inner}{self.ctype(pre_v.vtype)} _rep_{lid}_{k} = _ckpt_{lid}_{k}[_cidx_{lid}];')
            lines.append(f'{inner}for (int32_t _rp_{lid} = _base_{lid}; _rp_{lid} < _it_{lid}; ++_rp_{lid}) {{')
            rp_in = inner + '    '
            lines.append(f'{rp_in}int32_t {st.loop_var.name} = {st.start.name} + _rp_{lid} * {st.step.name};')
            for k, (_, in_v, _, _) in enumerate(st.loop_carried):
                lines.append(f'{rp_in}{self.ctype(in_v.vtype)} {in_v.name} = _rep_{lid}_{k};')
            lines.extend(
                self.emit_fwd_stmts(
                    st.body_stmts,
                    rp_in,
                    predeclared=set(),
                    emit_stores=False,
                    emit_loop_ckpts=False,
                )
            )
            for k, (_, _, out_v, _) in enumerate(st.loop_carried):
                lines.append(f'{rp_in}_rep_{lid}_{k} = {out_v.name};')
            lines.append(f'{inner}}}')

        # 2. Single-iteration forward replay + reverse body in fresh lexical scope
        lines.append(f'{inner}{{')
        b_in = inner + '    '
        lines.append(f'{b_in}int32_t {st.loop_var.name} = {st.start.name} + _it_{lid} * {st.step.name};')
        for k, (_, in_v, _, _) in enumerate(st.loop_carried):
            lines.append(f'{b_in}{self.ctype(in_v.vtype)} {in_v.name} = _rep_{lid}_{k};')

        # Pre-declare body SSA vars and any nested loop checkpoints so fwd->bwd shares scope
        body_decls, inner_loops = self._collect_block_decls(st.body_stmts, include_loop_ckpts=True)
        predecl_names: set[str] = set()
        for v in body_decls:
            lines.append(f'{b_in}{self.ctype(v.vtype)} {v.name} = fg_zero<{self.ctype(v.vtype)}>();')
            predecl_names.add(v.name)
        for iloop, icap in inner_loops:
            lines.append(f'{b_in}int32_t _trip_{iloop.loop_id} = 0;')
            predecl_names.add(f'_trip_{iloop.loop_id}')
            if len(iloop.loop_carried) > 0 and icap > 0:
                lines.append(f'{b_in}int32_t _stride_{iloop.loop_id} = 1;')
                predecl_names.add(f'_stride_{iloop.loop_id}')
                for ik, (ipre, _, _, _) in enumerate(iloop.loop_carried):
                    lines.append(f'{b_in}{self.ctype(ipre.vtype)} _ckpt_{iloop.loop_id}_{ik}[{icap}];')

        # Forward replay of single iteration
        lines.extend(
            self.emit_fwd_stmts(
                st.body_stmts,
                b_in,
                predeclared=predecl_names,
                emit_stores=False,
                emit_loop_ckpts=True,
            )
        )

        # Declare iteration-local adjoint variables (zero-initialized)
        adj_in_declared: set[str] = set()
        for _, in_v, _, _ in st.loop_carried:
            if in_v.vtype.is_differentiable:
                lines.append(f'{b_in}{self.ctype(in_v.vtype)} adj_{in_v.name} = fg_zero<{self.ctype(in_v.vtype)}>();')
                adj_in_declared.add(in_v.name)
        for v in self._collect_adj_vals(st.body_stmts):
            if v.name not in adj_in_declared:
                lines.append(f'{b_in}{self.ctype(v.vtype)} adj_{v.name} = fg_zero<{self.ctype(v.vtype)}>();')
                adj_in_declared.add(v.name)

        # Seed iteration output adjoints from adj__lc
        for k, (_, _, out_v, _) in enumerate(st.loop_carried):
            if out_v.vtype.is_differentiable:
                lines.append(f'{b_in}fg_acc(adj_{out_v.name}, adj__lc_{lid}_{k});')

        # Reverse pass of single iteration
        lines.extend(
            self.emit_bwd_stmts(
                st.body_stmts,
                b_in,
                arr_adj_in_names=arr_adj_in_names,
                arr_adj_out_names=arr_adj_out_names,
                arr_adj_clear_names=arr_adj_clear_names,
            )
        )

        # Propagate iteration input adjoints back to adj__lc
        for k, (_, in_v, _, _) in enumerate(st.loop_carried):
            if in_v.vtype.is_differentiable:
                lines.append(f'{b_in}adj__lc_{lid}_{k} = adj_{in_v.name};')

        lines.append(f'{inner}}}')
        lines.append(f'{indent}}}')

        # Propagate loop-entry adjoints to pre_v
        for k, (pre_v, _, _, _) in enumerate(st.loop_carried):
            if pre_v.vtype.is_differentiable and not pre_v.is_const:
                lines.append(f'{indent}fg_acc(adj_{pre_v.name}, adj__lc_{lid}_{k});')
        return lines


# ---------------------------------------------------------------------------
# Whole Translation Unit Compiler (@fg_kernel + referenced @fg_func helpers)
# ---------------------------------------------------------------------------
class _TranslationUnitCompiler:
    def __init__(
        self,
        kernel_def: KernelDef,
        *,
        real_dtype: str,
        dim_ndim: int,
        diff: bool,
        force_real_precision: bool,
    ) -> None:
        self.kernel_def = kernel_def
        self.real_dtype = real_dtype
        self.dim_ndim = dim_ndim
        self.diff = diff
        self.force_real_precision = force_real_precision
        self.compiled_funcs: dict[str, _CompiledFuncUnit] = {}
        self.func_order: list[str] = []
        self._func_by_key: dict[tuple[str, str], str] = {}
        self.func_sources_hash: list[tuple[str, str]] = []
        self.captured_consts: dict[str, Any] = {}

    def _sanitize(self, name: str) -> str:
        return re.sub(r'[^0-9a-zA-Z_]', '_', name)

    def ensure_func_compiled(self, fdef: FuncDef) -> _CompiledFuncUnit:
        key = (fdef.qualname, hashlib.sha256(fdef.source.encode('utf-8')).hexdigest()[:12])
        if key in self._func_by_key:
            return self.compiled_funcs[self._func_by_key[key]]

        c_name = f'fg_fn_{self._sanitize(fdef.name)}_{len(self.func_order)}'
        self._func_by_key[key] = c_name
        self.func_sources_hash.append((fdef.qualname, fdef.source))

        mod_ast = ast.parse(fdef.source)
        if not mod_ast.body or not isinstance(mod_ast.body[0], ast.FunctionDef):
            raise WarpCompileError(f'@fg_func {fdef.name!r}: expected function definition')
        fn_ast = mod_ast.body[0]

        lowerer = _UnitLowerer(
            name=fdef.name,
            namespace=fdef.namespace,
            real_dtype=self.real_dtype,
            dim_ndim=self.dim_ndim,
            force_real_precision=self.force_real_precision,
            compiler=self,
            is_func=True,
        )

        param_specs: list[tuple[str, WarpType]] = []
        env: dict[str, SSAVal] = {}
        for pname, ptype in zip(fdef.param_names, fdef.param_types):
            st = specialize_type(ptype, self.real_dtype, force_real_precision=self.force_real_precision)
            param_specs.append((pname, st))
            if isinstance(st, ArrayType):
                lowerer.array_params[pname] = st
            else:
                env[pname] = SSAVal(pname, st)

        # Normalize returns into `_fg_ret`
        has_ret = any(isinstance(n, ast.Return) and n.value is not None for n in ast.walk(fn_ast))
        ret_var = '_fg_ret' if has_ret else None

        # Detect tuple return syntax `return a, b`
        norm_body = _normalize_early_returns(fn_ast.body, ret_var)
        # If tuple returns exist, split into `_fg_ret_0`, `_fg_ret_1`, ...
        norm_body, tuple_len = _split_tuple_returns(norm_body, ret_var)

        ir_stmts, end_env = lowerer.lower_block(norm_body, env)
        self.captured_consts.update(lowerer.captured_consts)

        if not has_ret:
            ret_ssa_vals: tuple[SSAVal, ...] = ()
            ret_types: tuple[WarpType, ...] = ()
            ret_struct_name = None
        elif tuple_len is not None:
            ret_ssa_vals = tuple(end_env[f'_fg_ret_{k}'] for k in range(tuple_len))
            ret_types = tuple(v.vtype for v in ret_ssa_vals)
            ret_struct_name = f'{c_name}_ret_t'
        else:
            rv = end_env['_fg_ret']
            if fdef.return_type is not None and not isinstance(fdef.return_type, tuple):
                expected_rt = specialize_type(
                    fdef.return_type, self.real_dtype, force_real_precision=self.force_real_precision
                )
                if isinstance(rv.vtype, ScalarType) and isinstance(expected_rt, ScalarType) and rv.vtype != expected_rt:
                    rv = lowerer._coerce(rv, expected_rt, ir_stmts)
            ret_ssa_vals = (rv,)
            ret_types = (rv.vtype,)
            ret_struct_name = None

        access_map = {k: (v[0], v[1], v[2]) for k, v in lowerer.param_access.items()}
        unit = _CompiledFuncUnit(
            func_def=fdef,
            c_name=c_name,
            param_specs=param_specs,
            ret_types=ret_types,
            ret_struct_name=ret_struct_name,
            ret_ssa_vals=ret_ssa_vals,
            ir_stmts=ir_stmts,
            param_access=access_map,
        )
        self.compiled_funcs[c_name] = unit
        self.func_order.append(c_name)
        return unit

    def compile(self) -> CompiledSource:
        kdef = self.kernel_def
        mod_ast = ast.parse(kdef.source)
        if not mod_ast.body or not isinstance(mod_ast.body[0], ast.FunctionDef):
            raise WarpCompileError(f'@fg_kernel {kdef.name!r}: expected function definition')
        fn_ast = mod_ast.body[0]

        lowerer = _UnitLowerer(
            name=kdef.name,
            namespace=kdef.namespace,
            real_dtype=self.real_dtype,
            dim_ndim=self.dim_ndim,
            force_real_precision=self.force_real_precision,
            compiler=self,
            is_func=False,
        )

        param_specs_raw: list[tuple[str, WarpType]] = []
        env: dict[str, SSAVal] = {}
        for pname, ptype in zip(kdef.param_names, kdef.param_types):
            st = specialize_type(ptype, self.real_dtype, force_real_precision=self.force_real_precision)
            param_specs_raw.append((pname, st))
            if isinstance(st, ArrayType):
                lowerer.array_params[pname] = st
            else:
                env[pname] = SSAVal(pname, st)

        norm_body = _normalize_early_returns(fn_ast.body, ret_var=None)
        ir_stmts, _ = lowerer.lower_block(norm_body, env)
        self.captured_consts.update(lowerer.captured_consts)

        # Classify every kernel parameter's access mode & detect unconditional full-grid overwrites
        full_overwrites = _find_unconditional_full_overwrites(ir_stmts, self.dim_ndim)
        param_specs: list[KernelParamSpec] = []
        for pname, st in param_specs_raw:
            if isinstance(st, ArrayType):
                r, w, a = lowerer.param_access.get(pname, [False, False, False])
                if r and (w or a):
                    acc = 'read_write'
                elif w or a:
                    acc = 'write_only'
                elif r:
                    acc = 'read_only'
                else:
                    acc = 'unused'
                param_specs.append(
                    KernelParamSpec(
                        pname,
                        st,
                        acc,
                        has_overwrite=w,
                        unconditional_full_overwrite=(w and pname in full_overwrites),
                    )
                )
            else:
                param_specs.append(KernelParamSpec(pname, st, 'scalar', has_overwrite=False))

        emitter = _CudaEmitter(self.real_dtype, self.compiled_funcs)

        # Assemble CUDA source
        parts: list[str] = [
            f'#define FG_USE_FP64 {1 if self.real_dtype == "float64" else 0}',
            _CUDA_RUNTIME_PREAMBLE,
        ]

        # Emit all referenced @fg_func helpers (forward + optional adjoint)
        for c_name in self.func_order:
            unit = self.compiled_funcs[c_name]
            parts.append(self._emit_func_unit(unit, emitter))

        # Emit forward kernel
        safe_kname = self._sanitize(kdef.name)
        fwd_name = f'{safe_kname}_fwd'
        bwd_name = f'{safe_kname}_bwd' if self.diff else None
        parts.append(self._emit_kernel_fwd(fwd_name, param_specs, ir_stmts, emitter))

        # Emit backward kernel
        if self.diff:
            assert bwd_name is not None
            parts.append(self._emit_kernel_bwd(bwd_name, param_specs, ir_stmts, emitter))

        cuda_src = '\n'.join(parts) + '\n'

        fast_math = bool(kdef.fast_math) if kdef.fast_math is not None else False

        # Monotonic content-addressed cache key (NEVER uses data_ptr() or id()!)
        h = hashlib.sha256()
        h.update(kdef.qualname.encode('utf-8'))
        h.update(b'|')
        h.update(kdef.source.encode('utf-8'))
        for fq, fs in self.func_sources_hash:
            h.update(b'|fn|')
            h.update(fq.encode('utf-8'))
            h.update(fs.encode('utf-8'))
        for ck in sorted(self.captured_consts.keys()):
            h.update(f'|c:{ck}={self.captured_consts[ck]!r}'.encode('utf-8'))
        for ps in param_specs:
            h.update(f'|p:{ps.name}:{ps.warp_type.cache_key()}'.encode('utf-8'))
        h.update(f'|real={self.real_dtype}|ndim={self.dim_ndim}|diff={self.diff}|fm={fast_math}'.encode('utf-8'))
        cache_key = h.hexdigest()[:24]

        return CompiledSource(
            kernel_name=kdef.name,
            fwd_name=fwd_name,
            bwd_name=bwd_name,
            real_dtype=self.real_dtype,
            dim_ndim=self.dim_ndim,
            diff=self.diff,
            fast_math=fast_math,
            params=tuple(param_specs),
            cuda_source=cuda_src,
            cache_key=cache_key,
        )

    def _emit_func_unit(self, unit: _CompiledFuncUnit, emitter: _CudaEmitter) -> str:
        lines: list[str] = []
        if unit.ret_struct_name is not None:
            fields = ' '.join(f'{emitter.ctype(t)} r{k};' for k, t in enumerate(unit.ret_types))
            lines.append(f'struct {unit.ret_struct_name} {{ {fields} }};')

        # Forward device helper
        ret_c = (
            'void'
            if len(unit.ret_types) == 0
            else (emitter.ctype(unit.ret_types[0]) if len(unit.ret_types) == 1 else unit.ret_struct_name)
        )
        p_sig = ', '.join(f'{emitter.ctype(pt)} {pn}' for pn, pt in unit.param_specs)
        lines.append(f'__device__ __forceinline__ {ret_c} {unit.c_name}({p_sig}) {{')
        lines.extend(
            emitter.emit_fwd_stmts(
                unit.ir_stmts,
                '    ',
                predeclared=set(),
                emit_stores=True,
                emit_loop_ckpts=False,
            )
        )
        if len(unit.ret_ssa_vals) == 1:
            lines.append(f'    return {unit.ret_ssa_vals[0].name};')
        elif len(unit.ret_ssa_vals) > 1:
            vals = ', '.join(v.name for v in unit.ret_ssa_vals)
            lines.append(f'    return {unit.ret_struct_name}{{{vals}}};')
        lines.append('}')

        if not self.diff:
            return '\n'.join(lines)

        # No-store replay variant (called by _bwd forward replay so primal buffers are never mutated!)
        lines.append(f'__device__ __forceinline__ {ret_c} {unit.c_name}_replay({p_sig}) {{')
        lines.extend(
            emitter.emit_fwd_stmts(
                unit.ir_stmts,
                '    ',
                predeclared=set(),
                emit_stores=False,
                emit_loop_ckpts=False,
            )
        )
        if len(unit.ret_ssa_vals) == 1:
            lines.append(f'    return {unit.ret_ssa_vals[0].name};')
        elif len(unit.ret_ssa_vals) > 1:
            vals = ', '.join(v.name for v in unit.ret_ssa_vals)
            lines.append(f'    return {unit.ret_struct_name}{{{vals}}};')
        lines.append('}')

        # Adjoint device helper
        adj_sig_parts: list[str] = [f'{emitter.ctype(pt)} {pn}' for pn, pt in unit.param_specs]
        for k, rt in enumerate(unit.ret_types):
            if rt.is_differentiable:
                adj_sig_parts.append(f'{emitter.ctype(rt)} _adj_ret_{k}')

        arr_adj_in: dict[str, str | None] = {}
        arr_adj_out: dict[str, str | None] = {}
        arr_adj_clear: dict[str, str | None] = {}
        for pn, pt in unit.param_specs:
            if isinstance(pt, ArrayType):
                if pt.dtype.is_differentiable:
                    r, w, a = unit.param_access.get(pn, (False, False, False))
                    et = emitter.ctype(pt.dtype)
                    if r:
                        adj_sig_parts.append(f'{et}* adj_{pn}_in_ptr')
                        arr_adj_in[pn] = f'adj_{pn}_in_ptr'
                    if w or a:
                        adj_sig_parts.append(f'const {et}* adj_{pn}_out_ptr')
                        arr_adj_out[pn] = f'adj_{pn}_out_ptr'
                    if w:
                        adj_sig_parts.append(f'{et}* adj_{pn}_clear_ptr')
                        arr_adj_clear[pn] = f'adj_{pn}_clear_ptr'
            elif pt.is_differentiable:
                adj_sig_parts.append(f'{emitter.ctype(pt)}& adj_{pn}')

        lines.append(f'__device__ __forceinline__ void {unit.c_name}_adj({", ".join(adj_sig_parts)}) {{')

        # Pre-declare forward SSA values & loop checkpoints so fwd->bwd share lexical scope
        decls, loops = emitter._collect_block_decls(unit.ir_stmts, include_loop_ckpts=True)
        predecl: set[str] = set()
        for v in decls:
            lines.append(f'    {emitter.ctype(v.vtype)} {v.name} = fg_zero<{emitter.ctype(v.vtype)}>();')
            predecl.add(v.name)
        for lp, cap in loops:
            lines.append(f'    int32_t _trip_{lp.loop_id} = 0;')
            predecl.add(f'_trip_{lp.loop_id}')
            if len(lp.loop_carried) > 0 and cap > 0:
                lines.append(f'    int32_t _stride_{lp.loop_id} = 1;')
                predecl.add(f'_stride_{lp.loop_id}')
                for ik, (ipre, _, _, _) in enumerate(lp.loop_carried):
                    lines.append(f'    {emitter.ctype(ipre.vtype)} _ckpt_{lp.loop_id}_{ik}[{cap}];')

        # Forward replay (no array stores)
        lines.extend(
            emitter.emit_fwd_stmts(
                unit.ir_stmts,
                '    ',
                predeclared=predecl,
                emit_stores=False,
                emit_loop_ckpts=True,
            )
        )

        # Declare local adjoints for all differentiable SSA temps
        param_val_names = {pn for pn, pt in unit.param_specs if not isinstance(pt, ArrayType)}
        for v in emitter._collect_adj_vals(unit.ir_stmts):
            if v.name not in param_val_names:
                lines.append(f'    {emitter.ctype(v.vtype)} adj_{v.name} = fg_zero<{emitter.ctype(v.vtype)}>();')

        # Seed return adjoints
        for k, rv in enumerate(unit.ret_ssa_vals):
            if rv.vtype.is_differentiable and not rv.is_const:
                lines.append(f'    fg_acc(adj_{rv.name}, _adj_ret_{k});')

        # Reverse pass
        lines.extend(
            emitter.emit_bwd_stmts(
                unit.ir_stmts,
                '    ',
                arr_adj_in_names=arr_adj_in,
                arr_adj_out_names=arr_adj_out,
                arr_adj_clear_names=arr_adj_clear,
            )
        )
        lines.append('}')
        return '\n'.join(lines)

    def _kernel_primal_sig_and_unpack(
        self, param_specs: list[KernelParamSpec], emitter: _CudaEmitter, *, const_arrays: bool
    ) -> tuple[list[str], list[str]]:
        sig: list[str] = [f'int32_t _fg_dim{d}' for d in range(self.dim_ndim)]
        unpack: list[str] = []

        # Thread index calculation & launch bounds guard
        if self.dim_ndim == 1:
            unpack.append('    int32_t _fg_tid0 = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);')
            unpack.append('    if (_fg_tid0 >= _fg_dim0) return;')
        elif self.dim_ndim == 2:
            unpack.append('    int64_t _fg_gidx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;')
            unpack.append('    int64_t _fg_total = static_cast<int64_t>(_fg_dim0) * static_cast<int64_t>(_fg_dim1);')
            unpack.append('    if (_fg_gidx >= _fg_total) return;')
            unpack.append('    int32_t _fg_tid0 = static_cast<int32_t>(_fg_gidx / _fg_dim1);')
            unpack.append('    int32_t _fg_tid1 = static_cast<int32_t>(_fg_gidx % _fg_dim1);')
        else:
            unpack.append('    int64_t _fg_gidx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;')
            unpack.append(
                '    int64_t _fg_total = static_cast<int64_t>(_fg_dim0) * static_cast<int64_t>(_fg_dim1) * static_cast<int64_t>(_fg_dim2);'
            )
            unpack.append('    if (_fg_gidx >= _fg_total) return;')
            unpack.append('    int64_t _fg_s12 = static_cast<int64_t>(_fg_dim1) * static_cast<int64_t>(_fg_dim2);')
            unpack.append('    int32_t _fg_tid0 = static_cast<int32_t>(_fg_gidx / _fg_s12);')
            unpack.append('    int32_t _fg_rem = static_cast<int32_t>(_fg_gidx % _fg_s12);')
            unpack.append('    int32_t _fg_tid1 = _fg_rem / _fg_dim2;')
            unpack.append('    int32_t _fg_tid2 = _fg_rem % _fg_dim2;')

        for ps in param_specs:
            wt = ps.warp_type
            pn = ps.name
            if isinstance(wt, ArrayType):
                et = emitter.ctype(wt.dtype)
                qual = 'const ' if const_arrays else ''
                sig.append(f'{qual}{et}* {pn}_ptr')
                for d in range(wt.ndim):
                    sig.append(f'int32_t {pn}_s{d}')
                shapes = ', '.join(f'{pn}_s{d}' for d in range(wt.ndim))
                # Inside _bwd primal arrays are never mutated; cast away const only for uniform fg_array wrapper
                ptr_expr = f'const_cast<{et}*>({pn}_ptr)' if const_arrays else f'{pn}_ptr'
                unpack.append(f'    fg_array{wt.ndim}d<{et}> {pn}{{{ptr_expr}, {shapes}}};')
            elif isinstance(wt, ScalarType):
                sig.append(f'{emitter.ctype(wt)} {pn}')
            elif isinstance(wt, VectorType):
                for c in range(wt.dim):
                    sig.append(f'real_t {pn}_c{c}')
                comps = ', '.join(f'{pn}_c{c}' for c in range(wt.dim))
                unpack.append(f'    {emitter.ctype(wt)} {pn}{{{comps}}};')
            elif isinstance(wt, QuatType):
                for c in range(4):
                    sig.append(f'real_t {pn}_c{c}')
                unpack.append(f'    fg_quat {pn}{{{pn}_c0, {pn}_c1, {pn}_c2, {pn}_c3}};')
            elif isinstance(wt, MatrixType):
                for c in range(9):
                    sig.append(f'real_t {pn}_c{c}')
                comps = ', '.join(f'{pn}_c{c}' for c in range(9))
                unpack.append(f'    fg_mat33 {pn}{{{{{comps}}}}};')
            elif isinstance(wt, TransformType):
                for c in range(7):
                    sig.append(f'real_t {pn}_c{c}')
                unpack.append(
                    f'    fg_transform {pn}{{fg_vec3{{{pn}_c0, {pn}_c1, {pn}_c2}}, '
                    f'fg_quat{{{pn}_c3, {pn}_c4, {pn}_c5, {pn}_c6}}}};'
                )
            else:
                raise WarpCompileError(f'Unsupported kernel parameter type {wt}')

        return sig, unpack

    def _emit_kernel_fwd(
        self,
        fwd_name: str,
        param_specs: list[KernelParamSpec],
        ir_stmts: list[IRStmt],
        emitter: _CudaEmitter,
    ) -> str:
        sig, unpack = self._kernel_primal_sig_and_unpack(param_specs, emitter, const_arrays=False)
        lines = [
            f'extern "C" __global__ void {fwd_name}(',
            '    ' + ',\n    '.join(sig),
            ') {',
            *unpack,
        ]
        lines.extend(
            emitter.emit_fwd_stmts(
                ir_stmts,
                '    ',
                predeclared=set(),
                emit_stores=True,
                emit_loop_ckpts=False,
            )
        )
        lines.append('}')
        return '\n'.join(lines)

    def _emit_kernel_bwd(
        self,
        bwd_name: str,
        param_specs: list[KernelParamSpec],
        ir_stmts: list[IRStmt],
        emitter: _CudaEmitter,
    ) -> str:
        sig, unpack = self._kernel_primal_sig_and_unpack(param_specs, emitter, const_arrays=True)

        arr_adj_in: dict[str, str | None] = {}
        arr_adj_out: dict[str, str | None] = {}
        arr_adj_clear: dict[str, str | None] = {}
        scalar_adj_params: list[KernelParamSpec] = []

        for ps in param_specs:
            wt = ps.warp_type
            pn = ps.name
            if isinstance(wt, ArrayType):
                if not wt.dtype.is_differentiable:
                    continue
                et = emitter.ctype(wt.dtype)
                if ps.access == 'read_only':
                    sig.append(f'{et}* adj_{pn}_in_ptr')
                    arr_adj_in[pn] = f'adj_{pn}_in_ptr'
                elif ps.access == 'write_only':
                    sig.append(f'const {et}* adj_{pn}_out_ptr')
                    arr_adj_out[pn] = f'adj_{pn}_out_ptr'
                    if ps.has_overwrite:
                        sig.append(f'{et}* adj_{pn}_clear_ptr')
                        arr_adj_clear[pn] = f'adj_{pn}_clear_ptr'
                elif ps.access == 'read_write':
                    sig.append(f'{et}* adj_{pn}_in_ptr')
                    sig.append(f'const {et}* adj_{pn}_out_ptr')
                    arr_adj_in[pn] = f'adj_{pn}_in_ptr'
                    arr_adj_out[pn] = f'adj_{pn}_out_ptr'
                    if ps.has_overwrite:
                        sig.append(f'{et}* adj_{pn}_clear_ptr')
                        arr_adj_clear[pn] = f'adj_{pn}_clear_ptr'
            elif wt.is_differentiable:
                et = emitter.ctype(wt)
                sig.append(f'{et}* adj_{pn}_ptr')
                scalar_adj_params.append(ps)

        lines = [
            f'extern "C" __global__ void {bwd_name}(',
            '    ' + ',\n    '.join(sig),
            ') {',
            *unpack,
        ]

        # Pre-declare forward SSA values & loop checkpoints so fwd->bwd share lexical scope
        decls, loops = emitter._collect_block_decls(ir_stmts, include_loop_ckpts=True)
        predecl: set[str] = set()
        for v in decls:
            lines.append(f'    {emitter.ctype(v.vtype)} {v.name} = fg_zero<{emitter.ctype(v.vtype)}>();')
            predecl.add(v.name)
        for lp, cap in loops:
            lines.append(f'    int32_t _trip_{lp.loop_id} = 0;')
            predecl.add(f'_trip_{lp.loop_id}')
            if len(lp.loop_carried) > 0 and cap > 0:
                lines.append(f'    int32_t _stride_{lp.loop_id} = 1;')
                predecl.add(f'_stride_{lp.loop_id}')
                for ik, (ipre, _, _, _) in enumerate(lp.loop_carried):
                    lines.append(f'    {emitter.ctype(ipre.vtype)} _ckpt_{lp.loop_id}_{ik}[{cap}];')

        # 1. Forward replay (computes all SSA values & loop checkpoints, NEVER writes primal arrays!)
        lines.extend(
            emitter.emit_fwd_stmts(
                ir_stmts,
                '    ',
                predeclared=predecl,
                emit_stores=False,
                emit_loop_ckpts=True,
            )
        )

        # 2. Declare local adjoints for differentiable scalar params & SSA temporaries
        for ps in scalar_adj_params:
            et = emitter.ctype(ps.warp_type)
            lines.append(f'    {et} adj_{ps.name} = fg_zero<{et}>();')
        for v in emitter._collect_adj_vals(ir_stmts):
            et = emitter.ctype(v.vtype)
            lines.append(f'    {et} adj_{v.name} = fg_zero<{et}>();')

        # 3. Reverse-mode adjoint statements
        lines.extend(
            emitter.emit_bwd_stmts(
                ir_stmts,
                '    ',
                arr_adj_in_names=arr_adj_in,
                arr_adj_out_names=arr_adj_out,
                arr_adj_clear_names=arr_adj_clear,
            )
        )

        # 4. Scatter-add differentiable scalar/struct parameter adjoints if requested
        for ps in scalar_adj_params:
            lines.append(f'    if (adj_{ps.name}_ptr != nullptr) fg_adj_atomic_add(adj_{ps.name}_ptr, adj_{ps.name});')

        lines.append('}')
        return '\n'.join(lines)


def _find_unconditional_full_overwrites(ir_stmts: list[IRStmt], dim_ndim: int) -> set[str]:
    """Identify array params overwritten unconditionally at exact ``tid()`` coordinates at top level."""
    tid_map: dict[str, int] = {}
    full: set[str] = set()
    for st in ir_stmts:
        if isinstance(st, IRPrimOp):
            if st.op == 'tid_comp':
                tid_map[st.out.name] = int(st.extra)
            elif st.op == 'copy' and st.args[0].name in tid_map:
                tid_map[st.out.name] = tid_map[st.args[0].name]
        elif isinstance(st, IRArrayStore):
            if not st.is_atomic and not st.is_add_assign and st.arr_type.ndim == dim_ndim:
                if all(
                    idx.name in tid_map and tid_map[idx.name] == d
                    for d, idx in enumerate(st.indices)
                ):
                    full.add(st.arr_name)
    return full


def _split_tuple_returns(stmts: list[ast.stmt], ret_var: str | None) -> tuple[list[ast.stmt], int | None]:
    """If ``_fg_ret = (a, b, ...)`` assignments exist, split into ``_fg_ret_0, _fg_ret_1, ...``."""
    if ret_var is None:
        return stmts, None
    tuple_len: int | None = None

    def _scan(body: list[ast.stmt]) -> None:
        nonlocal tuple_len
        for st in body:
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
                and st.targets[0].id == ret_var
                and isinstance(st.value, ast.Tuple)
            ):
                n = len(st.value.elts)
                if tuple_len is not None and tuple_len != n:
                    raise WarpCompileError(f'Inconsistent tuple return lengths: {tuple_len} vs {n}')
                tuple_len = n
            elif isinstance(st, ast.If):
                _scan(st.body)
                _scan(st.orelse)
            elif isinstance(st, ast.For):
                _scan(st.body)

    _scan(stmts)
    if tuple_len is None:
        return stmts, None

    def _rewrite(body: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for st in body:
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
                and st.targets[0].id == ret_var
                and isinstance(st.value, ast.Tuple)
            ):
                for k, elt in enumerate(st.value.elts):
                    out.append(
                        ast.Assign(
                            targets=[ast.Name(id=f'{ret_var}_{k}', ctx=ast.Store())],
                            value=elt,
                            lineno=st.lineno,
                            col_offset=st.col_offset,
                        )
                    )
            elif isinstance(st, ast.If):
                out.append(
                    ast.If(
                        test=st.test,
                        body=_rewrite(st.body),
                        orelse=_rewrite(st.orelse),
                        lineno=st.lineno,
                        col_offset=st.col_offset,
                    )
                )
            elif isinstance(st, ast.For):
                out.append(
                    ast.For(
                        target=st.target,
                        iter=st.iter,
                        body=_rewrite(st.body),
                        orelse=[],
                        lineno=st.lineno,
                        col_offset=st.col_offset,
                    )
                )
            else:
                out.append(st)
        return out

    return _rewrite(stmts), tuple_len


def compile_kernel_source(
    kernel_def: KernelDef,
    *,
    real_dtype: str = 'float32',
    dim_ndim: int = 1,
    diff: bool = True,
    force_real_precision: bool = False,
) -> CompiledSource:
    """Compile a ``@fg_kernel`` AST (and all called ``@fg_func``s) into CUDA C++ source."""
    if not isinstance(kernel_def, KernelDef):
        raise TypeError(f'Expected KernelDef decorated with @fg_kernel, got {type(kernel_def).__name__}')
    if real_dtype not in ('float32', 'float64'):
        raise ValueError(f'real_dtype must be "float32" or "float64", got {real_dtype!r}')
    if dim_ndim not in (1, 2, 3):
        raise ValueError(f'dim_ndim must be 1, 2, or 3, got {dim_ndim}')
    compiler = _TranslationUnitCompiler(
        kernel_def,
        real_dtype=real_dtype,
        dim_ndim=dim_ndim,
        diff=diff,
        force_real_precision=force_real_precision,
    )
    return compiler.compile()
