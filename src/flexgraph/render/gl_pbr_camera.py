"""Hardware OpenGL 4.6 Core PBR Rasterizer (``GlPbrCamera``) with zero-copy CUDA-GL interop.

Drop-in companion to ``GpuPbrCamera`` targeting 50x-200x faster rendering on RTX GPUs:
  - Zero BVH startup stall (no pure-Python SAH build on ``TriangleMeshAsset``).
  - Instanced ``MeshVisualSpec`` & ``LinkVisualSpec`` rendering (< 25 draw calls/frame).
  - Compute-shader smooth normal accumulation for ``DeformableMeshSpec``.
  - Analytic ray-sphere impostor billboards for ``ParticleCloudVisualSpec``.
  - 2048^2 texel-snapped PCF shadow map, 4x MSAA split-lighting forward PBR (Cook-Torrance GGX
    + Karis split-sum HDRI IBL), bilateral-filtered SSAO, exponential fog, ACES filmic + sRGB.
  - Zero-copy CUDA <-> OpenGL buffer interop via ``nvcuda.dll`` / ``libcuda.so.1`` with automatic
    host-staged fallback if interop is unavailable.
  - Fast ``rgb_uint8_numpy()`` direct PBO readback for hardware-accelerated video encoding.
"""
from __future__ import annotations

import atexit
import ctypes
import math
import sys
from typing import Any, Sequence

import numpy as np
import torch

from flexgraph.render.mesh_textures import (
    HdriEnvMap,
    TextureAtlas,
    TriangleMeshAsset,
)
from flexgraph.render.pbr_camera_gpu import (
    DeformableMeshSpec,
    LinkVisualSpec,
    MeshVisualSpec,
    ParticleCloudVisualSpec,
    PbrCameraCfg,
    PbrMaterial,
    PbrRenderResult,
    _expand_visuals,
    build_object_visuals,
)
from flexgraph.sdf_world import (
    BoxObstacleSDF,
    ComposableSDFWorld,
    HeightFieldSDF,
    SphereSDF,
)

__all__ = ['GlPbrCamera', 'is_gl_pbr_available']

# Optional OpenGL / GLFW imports (graceful fallback when headless without GL stack)
try:
    import glfw  # type: ignore[import-untyped]
    import OpenGL  # type: ignore[import-untyped]
    OpenGL.ERROR_CHECKING = False
    from OpenGL import GL  # type: ignore[import-untyped]
    _HAS_PYOPENGL = True
except Exception:
    glfw = None  # type: ignore[assignment]
    OpenGL = None  # type: ignore[assignment]
    GL = None  # type: ignore[assignment]
    _HAS_PYOPENGL = False

_GL_CTX: '_GlContext | None' = None
_GL_PROBE_RESULT: bool | None = None
_CUDA_API: '_CudaInteropApi | None' = None
_CUDA_API_PROBED = False
_GL_TEXTURE_MAX_ANISOTROPY_EXT = 0x84FE
_GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT = 0x84FF


# ---------------------------------------------------------------------------
# Singleton Headless GLFW / OpenGL 4.6 Core Context
# ---------------------------------------------------------------------------
class _GlContext:
    """Single process-wide hidden OpenGL 4.6 Core context (destroyed cleanly atexit)."""

    def __init__(self) -> None:
        if not _HAS_PYOPENGL:
            raise RuntimeError('glfw / PyOpenGL required for GlPbrCamera')
        if not glfw.init():
            raise RuntimeError('glfw.init() failed')
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 4)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 6)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.SRGB_CAPABLE, glfw.TRUE)
        win = glfw.create_window(64, 64, 'fg_gl_pbr_hidden', None, None)
        if not win:
            # Fallback to 4.3 Core (minimum for compute shaders + SSBO + 2D array)
            glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 4)
            glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
            win = glfw.create_window(64, 64, 'fg_gl_pbr_hidden', None, None)
        if not win:
            glfw.terminate()
            raise RuntimeError('Failed to create headless OpenGL 4.3+ Core context')
        self.window = win
        glfw.make_context_current(win)
        ver_str = (GL.glGetString(GL.GL_VERSION) or b'0.0').decode('ascii', errors='ignore')
        parts = ver_str.split()[0].split('.')
        self.major = int(parts[0]) if parts and parts[0].isdigit() else 0
        self.minor = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
        if (self.major, self.minor) < (4, 3):
            glfw.destroy_window(win)
            glfw.terminate()
            raise RuntimeError(f'OpenGL >= 4.3 required, got {ver_str}')

        self.max_aniso = 1.0
        try:
            self.max_aniso = float(GL.glGetFloatv(_GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT))
        except Exception:
            self.max_aniso = 1.0

        self.max_msaa = 1
        try:
            self.max_msaa = int(GL.glGetIntegerv(GL.GL_MAX_SAMPLES))
        except Exception:
            self.max_msaa = 1

        self.alive = True
        atexit.register(self.destroy)

    def make_current(self) -> None:
        if not self.alive:
            raise RuntimeError('OpenGL context has been destroyed')
        if glfw.get_current_context() != self.window:
            glfw.make_context_current(self.window)

    def destroy(self) -> None:
        if self.alive:
            self.alive = False
            try:
                glfw.destroy_window(self.window)
            except Exception:
                pass
            try:
                glfw.terminate()
            except Exception:
                pass


def _get_gl_context() -> _GlContext:
    global _GL_CTX
    if _GL_CTX is None or not _GL_CTX.alive:
        _GL_CTX = _GlContext()
    _GL_CTX.make_current()
    return _GL_CTX


def is_gl_pbr_available() -> bool:
    """Return True if a headless OpenGL 4.3+ Core context can be initialized on this machine."""
    global _GL_PROBE_RESULT
    if _GL_PROBE_RESULT is not None:
        return _GL_PROBE_RESULT
    if not _HAS_PYOPENGL:
        _GL_PROBE_RESULT = False
        return False
    try:
        ctx = _get_gl_context()
        _GL_PROBE_RESULT = (ctx.major, ctx.minor) >= (4, 3)
    except Exception:
        _GL_PROBE_RESULT = False
    return _GL_PROBE_RESULT


# ---------------------------------------------------------------------------
# CUDA Driver API Interop (zero-copy CUDA VRAM <-> OpenGL Buffer)
# ---------------------------------------------------------------------------
class _CudaInteropApi:
    def __init__(self) -> None:
        if sys.platform.startswith('win'):
            dll = ctypes.WinDLL('nvcuda.dll')
        else:
            dll = ctypes.CDLL('libcuda.so.1')

        self.cuGraphicsGLRegisterBuffer = dll.cuGraphicsGLRegisterBuffer
        self.cuGraphicsGLRegisterBuffer.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_uint]
        self.cuGraphicsGLRegisterBuffer.restype = ctypes.c_int

        self.cuGraphicsUnregisterResource = dll.cuGraphicsUnregisterResource
        self.cuGraphicsUnregisterResource.argtypes = [ctypes.c_void_p]
        self.cuGraphicsUnregisterResource.restype = ctypes.c_int

        self.cuGraphicsMapResources = dll.cuGraphicsMapResources
        self.cuGraphicsMapResources.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.cuGraphicsMapResources.restype = ctypes.c_int

        self.cuGraphicsUnmapResources = dll.cuGraphicsUnmapResources
        self.cuGraphicsUnmapResources.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.cuGraphicsUnmapResources.restype = ctypes.c_int

        self.cuGraphicsResourceGetMappedPointer_v2 = dll.cuGraphicsResourceGetMappedPointer_v2
        self.cuGraphicsResourceGetMappedPointer_v2.argtypes = [
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p
        ]
        self.cuGraphicsResourceGetMappedPointer_v2.restype = ctypes.c_int

        self.cuMemcpyDtoDAsync_v2 = dll.cuMemcpyDtoDAsync_v2
        self.cuMemcpyDtoDAsync_v2.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p]
        self.cuMemcpyDtoDAsync_v2.restype = ctypes.c_int


def _get_cuda_api() -> _CudaInteropApi | None:
    global _CUDA_API, _CUDA_API_PROBED
    if _CUDA_API_PROBED:
        return _CUDA_API
    _CUDA_API_PROBED = True
    try:
        if torch.cuda.is_available():
            _ = torch.empty(1, device='cuda', dtype=torch.float32)
            _CUDA_API = _CudaInteropApi()
    except Exception:
        _CUDA_API = None
    return _CUDA_API


class _CudaGlBuffer:
    """OpenGL buffer registered for zero-copy CUDA D2D copies (with host fallback)."""

    def __init__(self, target: int, nbytes: int, usage: int = 0x88E8, *, register_flags: int = 0) -> None:
        self.target = int(target)
        self.nbytes = max(int(nbytes), 16)
        self.buf_id = int(GL.glGenBuffers(1))
        GL.glBindBuffer(self.target, self.buf_id)
        GL.glBufferData(self.target, self.nbytes, None, usage)
        GL.glBindBuffer(self.target, 0)

        self._api = _get_cuda_api()
        self._res = ctypes.c_void_p(0)
        self.interop_ok = False
        if self._api is not None:
            res = ctypes.c_void_p(0)
            rc = self._api.cuGraphicsGLRegisterBuffer(
                ctypes.byref(res), ctypes.c_uint(self.buf_id), ctypes.c_uint(register_flags)
            )
            if rc == 0 and res.value:
                self._res = res
                self.interop_ok = True

    def ensure_size(self, nbytes: int) -> None:
        need = max(int(nbytes), 16)
        if need <= self.nbytes:
            return
        self.release_interop()
        self.nbytes = need
        GL.glBindBuffer(self.target, self.buf_id)
        GL.glBufferData(self.target, self.nbytes, None, GL.GL_DYNAMIC_DRAW)
        GL.glBindBuffer(self.target, 0)
        if self._api is not None:
            res = ctypes.c_void_p(0)
            rc = self._api.cuGraphicsGLRegisterBuffer(
                ctypes.byref(res), ctypes.c_uint(self.buf_id), ctypes.c_uint(0)
            )
            if rc == 0 and res.value:
                self._res = res
                self.interop_ok = True

    def copy_from_torch(self, tensor: torch.Tensor) -> None:
        nbytes = int(tensor.numel() * tensor.element_size())
        if nbytes <= 0:
            return
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        self.ensure_size(nbytes)
        if self.interop_ok and self._api is not None and tensor.is_cuda:
            stream = ctypes.c_void_p(int(torch.cuda.current_stream(tensor.device).cuda_stream))
            res = self._res
            if self._api.cuGraphicsMapResources(1, ctypes.byref(res), stream) == 0:
                dptr = ctypes.c_uint64(0)
                sz = ctypes.c_size_t(0)
                rc_p = self._api.cuGraphicsResourceGetMappedPointer_v2(ctypes.byref(dptr), ctypes.byref(sz), res)
                if rc_p == 0 and int(sz.value) >= nbytes:
                    self._api.cuMemcpyDtoDAsync_v2(dptr, ctypes.c_uint64(int(tensor.data_ptr())), ctypes.c_size_t(nbytes), stream)
                    self._api.cuGraphicsUnmapResources(1, ctypes.byref(res), stream)
                    return
                self._api.cuGraphicsUnmapResources(1, ctypes.byref(res), stream)
        # Host fallback
        arr = np.ascontiguousarray(tensor.detach().cpu().numpy())
        GL.glBindBuffer(self.target, self.buf_id)
        GL.glBufferSubData(self.target, 0, nbytes, arr)
        GL.glBindBuffer(self.target, 0)

    def copy_to_torch(self, dst: torch.Tensor) -> None:
        nbytes = int(dst.numel() * dst.element_size())
        if nbytes <= 0:
            return
        assert dst.is_contiguous()
        if self.interop_ok and self._api is not None and dst.is_cuda:
            stream = ctypes.c_void_p(int(torch.cuda.current_stream(dst.device).cuda_stream))
            res = self._res
            if self._api.cuGraphicsMapResources(1, ctypes.byref(res), stream) == 0:
                dptr = ctypes.c_uint64(0)
                sz = ctypes.c_size_t(0)
                rc_p = self._api.cuGraphicsResourceGetMappedPointer_v2(ctypes.byref(dptr), ctypes.byref(sz), res)
                if rc_p == 0 and int(sz.value) >= nbytes:
                    self._api.cuMemcpyDtoDAsync_v2(ctypes.c_uint64(int(dst.data_ptr())), dptr, ctypes.c_size_t(nbytes), stream)
                    self._api.cuGraphicsUnmapResources(1, ctypes.byref(res), stream)
                    return
                self._api.cuGraphicsUnmapResources(1, ctypes.byref(res), stream)
        # Host fallback
        arr = np.empty(dst.shape, dtype=_torch_to_np_dtype(dst.dtype))
        GL.glBindBuffer(self.target, self.buf_id)
        GL.glGetBufferSubData(self.target, 0, nbytes, arr)
        GL.glBindBuffer(self.target, 0)
        dst.copy_(torch.from_numpy(arr), non_blocking=False)

    def release_interop(self) -> None:
        if self.interop_ok and self._api is not None and self._res.value:
            try:
                self._api.cuGraphicsUnregisterResource(self._res)
            except Exception:
                pass
            self._res = ctypes.c_void_p(0)
            self.interop_ok = False

    def delete(self) -> None:
        self.release_interop()
        if self.buf_id:
            try:
                GL.glDeleteBuffers(1, [self.buf_id])
            except Exception:
                pass
            self.buf_id = 0


def _torch_to_np_dtype(dt: torch.dtype) -> np.dtype:
    return {
        torch.float32: np.dtype(np.float32),
        torch.int32: np.dtype(np.int32),
        torch.uint8: np.dtype(np.uint8),
    }[dt]


# ---------------------------------------------------------------------------
# Shader Compilation Helpers
# ---------------------------------------------------------------------------
def _compile_shader(src: str, stype: int, label: str) -> int:
    sid = int(GL.glCreateShader(stype))
    GL.glShaderSource(sid, src)
    GL.glCompileShader(sid)
    if not GL.glGetShaderiv(sid, GL.GL_COMPILE_STATUS):
        log = GL.glGetShaderInfoLog(sid).decode('utf-8', errors='replace')
        GL.glDeleteShader(sid)
        raise RuntimeError(f'GLSL compile error ({label}):\n{log}')
    return sid


def _link_program(shaders: Sequence[int], label: str) -> int:
    pid = int(GL.glCreateProgram())
    for s in shaders:
        GL.glAttachShader(pid, s)
    GL.glLinkProgram(pid)
    for s in shaders:
        GL.glDeleteShader(s)
    if not GL.glGetProgramiv(pid, GL.GL_LINK_STATUS):
        log = GL.glGetProgramInfoLog(pid).decode('utf-8', errors='replace')
        GL.glDeleteProgram(pid)
        raise RuntimeError(f'GLSL link error ({label}):\n{log}')
    return pid


# ---------------------------------------------------------------------------
# GLSL 4.30 Core Shaders (Exact PBR / HDRI / Terrain / Soft Shadow / SSAO Parity)
# ---------------------------------------------------------------------------
_GLSL_COMMON = r"""
const float PI = 3.14159265359;
const float INV_PI = 0.31830988618;

float sat(float x) { return clamp(x, 0.0, 1.0); }
vec3 sat3(vec3 v) { return clamp(v, 0.0, 1.0); }

vec3 qrot(vec4 q, vec3 v) {
    vec3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

float pbr_hf(int x, int y) {
    uint h = uint(x) * 374761393u + uint(y) * 668265263u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return float(h ^ (h >> 16u)) * (1.0 / 4294967296.0);
}

float pbr_vnoise(float x, float y) {
    float ix = floor(x), iy = floor(y);
    float fx = x - ix, fy = y - iy;
    fx = fx * fx * (3.0 - 2.0 * fx);
    fy = fy * fy * (3.0 - 2.0 * fy);
    int i = int(ix), j = int(iy);
    float a = pbr_hf(i, j), b = pbr_hf(i + 1, j);
    float c = pbr_hf(i, j + 1), d = pbr_hf(i + 1, j + 1);
    return mix(mix(a, b, fx), mix(c, d, fx), fy);
}

float pbr_fbm(float x, float y, int oct) {
    float s = 0.0, a = 0.5, f = 1.0, norm_v = 0.0;
    for (int k = 0; k < oct; ++k) {
        s += a * pbr_vnoise(x * f, y * f);
        norm_v += a;
        f *= 2.03;
        a *= 0.5;
    }
    return s / max(norm_v, 1e-6);
}

float pbr_ign(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

vec3 sample_equirect_2d(sampler2D tex, vec3 d) {
    float u = fract(0.5 + atan(d.y, d.x) * 0.15915494309);
    float v = clamp(acos(clamp(d.z, -1.0, 1.0)) * INV_PI, 0.0, 1.0);
    return texture(tex, vec2(u, v)).rgb;
}

vec3 sample_equirect_arr(sampler2DArray tex, vec3 d, float rough) {
    float u = fract(0.5 + atan(d.y, d.x) * 0.15915494309);
    float v = clamp(acos(clamp(d.z, -1.0, 1.0)) * INV_PI, 0.0, 1.0);
    float mf = clamp(rough, 0.0, 1.0) * 2.0;
    if (mf <= 1.0) {
        vec3 c0 = texture(tex, vec3(u, v, 0.0)).rgb;
        vec3 c1 = texture(tex, vec3(u, v, 1.0)).rgb;
        return mix(c0, c1, mf);
    }
    vec3 c1 = texture(tex, vec3(u, v, 1.0)).rgb;
    vec3 c2 = texture(tex, vec3(u, v, 2.0)).rgb;
    return mix(c1, c2, mf - 1.0);
}

vec3 pbr_sky(vec3 d, bool with_sun, vec3 sun_dir, vec3 sun_rad, float tan_half, vec3 zen, vec3 hor, vec3 gro) {
    vec3 c;
    if (d.z >= 0.0) {
        c = mix(hor, zen, sqrt(sat(d.z)));
    } else {
        c = mix(hor, gro, smoothstep(0.0, 0.35, -d.z));
    }
    if (with_sun) {
        float cosang = sat(dot(d, sun_dir));
        float ah = atan(max(tan_half, 0.012));
        float ang = acos(clamp(cosang, 0.0, 1.0));
        float disc = 1.0 - smoothstep(ah, ah * 1.25, ang);
        float glow = pow(cosang, 48.0) * 0.20;
        c += sun_rad * (disc * 0.9 + glow);
    }
    return c;
}

vec2 env_brdf_approx(float rough, float NdV) {
    float c0x = -1.0 * rough + 1.0;
    float c0y = -0.0275 * rough + 0.0425;
    float c0z = -0.572 * rough + 1.04;
    float c0w = 0.022 * rough - 0.04;
    float a004 = min(c0x * c0x, exp2(-9.28 * NdV)) * c0x + c0y;
    return vec2(-1.04 * a004 + c0z, 1.04 * a004 + c0w);
}

vec3 pbr_brdf(vec3 n, vec3 v, vec3 l, vec3 albedo, float metallic, float rough, vec3 radiance) {
    float NdL = dot(n, l);
    if (NdL <= 0.0) return vec3(0.0);
    vec3 hv = normalize(v + l);
    float NdH = sat(dot(n, hv));
    float NdV = max(dot(n, v), 1e-3);
    float VdH = sat(dot(v, hv));
    float a = max(rough * rough, 0.003);
    float a2 = a * a;
    float dd = NdH * NdH * (a2 - 1.0) + 1.0;
    float D = a2 / (PI * dd * dd);
    float k = (rough + 1.0) * (rough + 1.0) * 0.125;
    float G = (NdL / (NdL * (1.0 - k) + k)) * (NdV / (NdV * (1.0 - k) + k));
    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    float fr = 1.0 - VdH;
    float fr2 = fr * fr;
    vec3 F = F0 + (vec3(1.0) - F0) * (fr2 * fr2 * fr);
    // Multi-scattering GGX energy compensation (Turquin / Fdez-Aguera)
    vec2 dfg = env_brdf_approx(rough, NdV);
    float Ess = clamp(dfg.x + dfg.y, 1e-4, 1.0);
    float Ems = 1.0 - Ess;
    vec3 Favg = F0 + (vec3(1.0) - F0) * (1.0 / 21.0);
    vec3 Fms = F0 * Favg / max(vec3(1e-4), vec3(1.0) - Favg * Ems);
    vec3 ms_comp = vec3(1.0) + F0 * (Ems / Ess);
    vec3 spec = F * (D * G / (4.0 * NdL * NdV)) * ms_comp;
    vec3 kd = max(vec3(0.0), (vec3(1.0) - F - Fms * Ems) * (1.0 - metallic));
    vec3 diff = kd * albedo * INV_PI;
    return (diff + spec) * radiance * NdL;
}

void pbr_env_split(vec3 n, vec3 v, vec3 albedo, float metallic, float rough, out vec3 kd_alb, out vec3 spec_col, out float NdV) {
    NdV = max(dot(n, v), 1e-3);
    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    vec2 ab = env_brdf_approx(rough, NdV);
    float Ess = clamp(ab.x + ab.y, 1e-4, 1.0);
    float Ems = 1.0 - Ess;
    vec3 Favg = F0 + (vec3(1.0) - F0) * (1.0 / 21.0);
    vec3 Fms = F0 * Favg / max(vec3(1e-4), vec3(1.0) - Favg * Ems);
    spec_col = (F0 * ab.x + vec3(ab.y)) + Fms * Ems;
    kd_alb = albedo * max(vec3(0.0), (vec3(1.0) - spec_col) * (1.0 - metallic));
}

float pbr_aces1(float x) {
    return sat((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}

vec3 pbr_srgb(vec3 c) {
    vec3 lo = 12.92 * c;
    vec3 hi = 1.055 * pow(max(c, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return vec3(c.r <= 0.0031308 ? lo.r : hi.r, c.g <= 0.0031308 ? lo.g : hi.g, c.b <= 0.0031308 ? lo.b : hi.b);
}
"""

_GLSL_SHADOW_FUNC = r"""
uniform mat4 u_light_vp;
uniform int u_shadows_on;
uniform int u_shadow_samples;
uniform float u_shadow_texel;
uniform float u_shadow_world_texel;
uniform float u_sun_tan_half;
uniform float u_shadow_depth_span;
layout(binding = 4) uniform sampler2DShadow u_shadow_map;

float eval_shadow(vec3 pos_w, vec3 ng, vec3 sun_dir) {
    if (u_shadows_on == 0) return 1.0;
    float NdL = dot(ng, sun_dir);
    if (NdL <= -0.05) return 0.0;
    float slope = clamp(1.0 - max(NdL, 0.0), 0.0, 1.0);
    float n_bias = (0.65 + 2.1 * slope) * max(u_shadow_world_texel, 0.00025);
    vec4 ls = u_light_vp * vec4(pos_w + ng * n_bias, 1.0);
    vec3 proj = ls.xyz / max(ls.w, 1e-6) * 0.5 + 0.5;
    if (proj.x < 0.001 || proj.x > 0.999 || proj.y < 0.001 || proj.y > 0.999 || proj.z > 1.0 || proj.z < 0.0) {
        return 1.0;
    }
    float z_bias = (0.00035 + 0.0010 * slope) / max(u_shadow_depth_span, 0.5);
    float ref_z = proj.z - z_bias;
    int taps = (u_shadow_samples <= 1) ? 1 : 16;
    if (taps == 1) {
        return texture(u_shadow_map, vec3(proj.xy, ref_z));
    }
    float rot = 6.2831853 * pbr_ign(gl_FragCoord.xy);
    float cr = cos(rot), sr = sin(rot);
    float pen = max(1.4 * u_shadow_texel, min(6.0 * u_shadow_texel, 0.015 * u_sun_tan_half * 25.0 + 1.4 * u_shadow_texel));
    float vis = 0.0;
    const float GOLDEN = 2.39996323;
    for (int i = 0; i < 16; ++i) {
        float rr = sqrt((float(i) + 0.5) / 16.0) * pen;
        float ang = float(i) * GOLDEN;
        vec2 o = vec2(cos(ang), sin(ang)) * rr;
        vec2 off = vec2(cr * o.x - sr * o.y, sr * o.x + cr * o.y);
        vis += texture(u_shadow_map, vec3(proj.xy + off, ref_z));
    }
    return vis * (1.0 / 16.0);
}
"""

_GLSL_INST_STRUCT = r"""
struct MeshInst {
    vec4 pos_sx;
    vec4 quat;
    vec4 sy_sz_seg_pad;
    vec4 alb_met;
    vec4 rgh_em_tid_ns;
    vec4 uv_pad;
};
"""

_CS_ACCUM_NRM = r"""#version 430 core
layout(local_size_x = 256) in;
uniform int u_F;
layout(std430, binding = 1) readonly buffer PosBuf { float pos[]; };
layout(std430, binding = 4) readonly buffer FaceBuf { int faces[]; };
layout(std430, binding = 2) buffer NrmIntBuf { int vnrm[]; };

void main() {
    int f = int(gl_GlobalInvocationID.x);
    if (f >= u_F) return;
    int i0 = faces[f * 3 + 0];
    int i1 = faces[f * 3 + 1];
    int i2 = faces[f * 3 + 2];
    vec3 v0 = vec3(pos[i0 * 3 + 0], pos[i0 * 3 + 1], pos[i0 * 3 + 2]);
    vec3 v1 = vec3(pos[i1 * 3 + 0], pos[i1 * 3 + 1], pos[i1 * 3 + 2]);
    vec3 v2 = vec3(pos[i2 * 3 + 0], pos[i2 * 3 + 1], pos[i2 * 3 + 2]);
    vec3 cr = cross(v1 - v0, v2 - v0);
    float cl = length(cr);
    if (cl <= 1e-18) return;
    float s = 131072.0 / cl;
    int nx = int(round(cr.x * s));
    int ny = int(round(cr.y * s));
    int nz = int(round(cr.z * s));
    atomicAdd(vnrm[i0 * 3 + 0], nx); atomicAdd(vnrm[i0 * 3 + 1], ny); atomicAdd(vnrm[i0 * 3 + 2], nz);
    atomicAdd(vnrm[i1 * 3 + 0], nx); atomicAdd(vnrm[i1 * 3 + 1], ny); atomicAdd(vnrm[i1 * 3 + 2], nz);
    atomicAdd(vnrm[i2 * 3 + 0], nx); atomicAdd(vnrm[i2 * 3 + 1], ny); atomicAdd(vnrm[i2 * 3 + 2], nz);
}
"""

_CS_NORM_NRM = r"""#version 430 core
layout(local_size_x = 256) in;
uniform int u_V;
layout(std430, binding = 2) readonly buffer NrmIntBuf { int vnrm[]; };
layout(std430, binding = 3) writeonly buffer NrmOutBuf { float nrm_out[]; };

void main() {
    int v = int(gl_GlobalInvocationID.x);
    if (v >= u_V) return;
    vec3 n = vec3(float(vnrm[v * 3 + 0]), float(vnrm[v * 3 + 1]), float(vnrm[v * 3 + 2]));
    float nl = length(n);
    n = (nl > 1.0) ? (n / nl) : vec3(0.0, 0.0, 1.0);
    nrm_out[v * 3 + 0] = n.x;
    nrm_out[v * 3 + 1] = n.y;
    nrm_out[v * 3 + 2] = n.z;
}
"""

_CS_NV12 = r"""#version 430 core
layout(local_size_x = 16, local_size_y = 16) in;
layout(binding = 0) uniform sampler2D u_rgb8;
layout(std430, binding = 0) writeonly buffer Nv12Out { uint words[]; };
uniform int u_w;
uniform int u_h;

void main() {
    int x4 = int(gl_GlobalInvocationID.x);
    int y  = int(gl_GlobalInvocationID.y);
    int w4 = u_w >> 2;
    if (x4 >= w4 || y >= u_h) return;
    int x = x4 << 2;
    uint yw = 0u;
    for (int k = 0; k < 4; ++k) {
        vec3 c = texelFetch(u_rgb8, ivec2(x + k, y), 0).rgb;
        float luma = 16.0 + 219.0 * (0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b);
        uint yv = uint(clamp(floor(luma + 0.5), 0.0, 255.0));
        yw |= (yv << uint(k * 8));
    }
    words[y * w4 + x4] = yw;
    if ((y & 1) == 0) {
        int uy = y >> 1;
        vec3 a0 = 0.25 * (
            texelFetch(u_rgb8, ivec2(x + 0, y + 0), 0).rgb +
            texelFetch(u_rgb8, ivec2(x + 1, y + 0), 0).rgb +
            texelFetch(u_rgb8, ivec2(x + 0, y + 1), 0).rgb +
            texelFetch(u_rgb8, ivec2(x + 1, y + 1), 0).rgb
        );
        vec3 a1 = 0.25 * (
            texelFetch(u_rgb8, ivec2(x + 2, y + 0), 0).rgb +
            texelFetch(u_rgb8, ivec2(x + 3, y + 0), 0).rgb +
            texelFetch(u_rgb8, ivec2(x + 2, y + 1), 0).rgb +
            texelFetch(u_rgb8, ivec2(x + 3, y + 1), 0).rgb
        );
        uint cb0 = uint(clamp(floor(128.0 + 224.0 * (-0.114572 * a0.r - 0.385428 * a0.g + 0.500000 * a0.b) + 0.5), 0.0, 255.0));
        uint cr0 = uint(clamp(floor(128.0 + 224.0 * ( 0.500000 * a0.r - 0.454153 * a0.g - 0.045847 * a0.b) + 0.5), 0.0, 255.0));
        uint cb1 = uint(clamp(floor(128.0 + 224.0 * (-0.114572 * a1.r - 0.385428 * a1.g + 0.500000 * a1.b) + 0.5), 0.0, 255.0));
        uint cr1 = uint(clamp(floor(128.0 + 224.0 * ( 0.500000 * a1.r - 0.454153 * a1.g - 0.045847 * a1.b) + 0.5), 0.0, 255.0));
        words[(u_h + uy) * w4 + x4] = cb0 | (cr0 << 8u) | (cb1 << 16u) | (cr1 << 24u);
    }
}
"""

# Shadow pass vertex shaders
_VS_SHADOW_INST = r"""#version 430 core
layout(location = 0) in vec3 in_pos;
""" + _GLSL_INST_STRUCT + _GLSL_COMMON + r"""
layout(std430, binding = 0) readonly buffer InstBuf { MeshInst inst[]; };
uniform mat4 u_light_vp;
void main() {
    MeshInst mi = inst[gl_InstanceID];
    vec3 sc = vec3(mi.pos_sx.w, mi.sy_sz_seg_pad.x, mi.sy_sz_seg_pad.y);
    vec3 pw = mi.pos_sx.xyz + qrot(mi.quat, in_pos * sc);
    gl_Position = u_light_vp * vec4(pw, 1.0);
}
"""

_VS_SHADOW_DEFORM = r"""#version 430 core
layout(location = 0) in vec3 in_pos;
uniform mat4 u_light_vp;
void main() {
    gl_Position = u_light_vp * vec4(in_pos, 1.0);
}
"""

_FS_SHADOW_EMPTY = r"""#version 430 core
void main() {}
"""

_VS_SHADOW_PARTICLE = r"""#version 430 core
layout(std430, binding = 5) readonly buffer PtBuf { float pt_pos[]; };
uniform mat4 u_light_v;
uniform mat4 u_light_p;
uniform float u_pt_rad;
flat out vec3 v_c_ls;
out vec3 v_q_ls;
void main() {
    int id = gl_InstanceID;
    vec3 c_w = vec3(pt_pos[id * 3 + 0], pt_pos[id * 3 + 1], pt_pos[id * 3 + 2]);
    vec3 c_ls = (u_light_v * vec4(c_w, 1.0)).xyz;
    vec2 corner = vec2((gl_VertexID & 1) * 2 - 1, ((gl_VertexID >> 1) & 1) * 2 - 1);
    vec3 q_ls = c_ls + vec3(corner * (u_pt_rad * 1.15), u_pt_rad);
    v_c_ls = c_ls;
    v_q_ls = q_ls;
    gl_Position = u_light_p * vec4(q_ls, 1.0);
}
"""

_FS_SHADOW_PARTICLE = r"""#version 430 core
uniform mat4 u_light_p;
uniform float u_pt_rad;
flat in vec3 v_c_ls;
in vec3 v_q_ls;
void main() {
    vec2 d = v_q_ls.xy - v_c_ls.xy;
    float d2 = dot(d, d);
    float r2 = u_pt_rad * u_pt_rad;
    if (d2 > r2) discard;
    float dz = sqrt(r2 - d2);
    vec4 clip = u_light_p * vec4(v_c_ls.xy + d, v_c_ls.z + dz, 1.0);
    gl_FragDepth = 0.5 * (clip.z / clip.w) + 0.5;
}
"""

# Forward Split-Lighting Geometry Shaders
_MRT_OUTPUTS = r"""
layout(location = 0) out vec4 out_rt0; // direct rgb + hit_flag (1.0)
layout(location = 1) out vec4 out_rt1; // ambient diffuse rgb + roughness
layout(location = 2) out vec4 out_rt2; // ambient specular rgb + NdV
layout(location = 3) out vec4 out_rt3; // world normal xyz + planar depth
layout(location = 4) out int  out_rt4; // seg_id
"""

_PBR_FRAG_UNIFORMS = r"""
layout(binding = 0) uniform sampler2DArray u_tex_ar;
layout(binding = 1) uniform sampler2DArray u_tex_nm;
layout(binding = 2) uniform sampler2DArray u_hdri_spec;
layout(binding = 3) uniform sampler2D u_hdri_irr;
uniform int u_has_tex;
uniform int u_n_tex;
uniform int u_has_hdri;
uniform float u_hdri_intensity;
uniform vec3 u_cam_pos;
uniform vec3 u_sun_dir;
uniform vec3 u_sun_rad;
uniform vec3 u_fill_dir;
uniform vec3 u_fill_rad;
uniform vec3 u_sky_zen;
uniform vec3 u_sky_hor;
uniform vec3 u_sky_gro;
uniform float u_ambient_scale;
uniform vec4 u_lg; // rgb gain, w exposure (exposure applied in composite)
uniform float u_min_depth;
uniform float u_max_depth;

void write_pbr_mrts(vec3 pos_w, vec3 d_view, vec3 ng, vec3 sn, vec3 albedo, float metallic, float rough, float emis, float depth_pl, int seg_id) {
    vec3 v = -d_view;
    vec3 lg = u_lg.rgb;
    vec3 sun_r = u_sun_rad * lg;
    vec3 fill_r = u_fill_rad * lg;
    float r = max(rough, 0.04);

    float vis = 0.0;
    if (dot(sn, u_sun_dir) > 0.0 && dot(ng, u_sun_dir) > -0.05) {
        vis = eval_shadow(pos_w, ng, u_sun_dir);
    }
    vec3 sun_direct = pbr_brdf(sn, v, u_sun_dir, albedo, metallic, r, sun_r * vis);
    vec3 fill_direct = pbr_brdf(sn, v, u_fill_dir, albedo, metallic, r, fill_r);
    vec3 emis_col = albedo * emis;

    vec3 irr;
    if (u_has_hdri != 0) {
        irr = sample_equirect_2d(u_hdri_irr, sn) * u_hdri_intensity * u_ambient_scale * lg;
    } else {
        vec3 sky_hemi = u_sky_hor * 0.55 + u_sky_zen * 0.45;
        irr = mix(u_sky_gro * 0.8, sky_hemi, 0.5 + 0.5 * sn.z) * u_ambient_scale * lg;
    }
    vec3 bounce = u_sky_gro * (0.22 * max(0.0, -sn.z) * (1.0 - metallic)) * albedo * INV_PI * u_ambient_scale * lg;
    vec3 kd_alb, spec_col;
    float NdV;
    pbr_env_split(sn, v, albedo, metallic, r, kd_alb, spec_col, NdV);
    vec3 rdir = reflect(d_view, sn);
    vec3 env_spec;
    if (u_has_hdri != 0) {
        env_spec = sample_equirect_arr(u_hdri_spec, rdir, r) * u_hdri_intensity * lg;
    } else {
        env_spec = mix(pbr_sky(rdir, false, u_sun_dir, u_sun_rad, u_sun_tan_half, u_sky_zen, u_sky_hor, u_sky_gro) * lg, irr, sat(r * r * 1.3));
    }

    out_rt0 = vec4(sun_direct + emis_col, (emis > 0.01) ? 2.0 : 1.0);
    out_rt1 = vec4(kd_alb * irr + bounce + fill_direct, r);
    out_rt2 = vec4(env_spec * spec_col, NdV);
    out_rt3 = vec4(sn, clamp(depth_pl, u_min_depth, u_max_depth));
    out_rt4 = seg_id;
}
"""

_VS_INST = r"""#version 430 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_nrm;
layout(location = 2) in vec2 in_uv;
layout(location = 3) in vec4 in_tan;
""" + _GLSL_INST_STRUCT + _GLSL_COMMON + r"""
layout(std430, binding = 0) readonly buffer InstBuf { MeshInst inst[]; };
uniform mat4 u_view;
uniform mat4 u_proj;

out vec3 v_pos_w;
out vec3 v_nrm_w;
out vec3 v_tan_w;
out float v_tsign;
out vec2 v_uv;
out float v_depth_pl;
flat out vec4 v_alb_met;
flat out vec4 v_rgh_em_tid_ns;
flat out vec3 v_uv_scale_alpha;
flat out int v_seg;

void main() {
    MeshInst mi = inst[gl_InstanceID];
    vec3 sc = vec3(mi.pos_sx.w, mi.sy_sz_seg_pad.x, mi.sy_sz_seg_pad.y);
    vec3 isc = 1.0 / max(sc, vec3(1e-5));
    vec3 pw = mi.pos_sx.xyz + qrot(mi.quat, in_pos * sc);
    vec3 nw = normalize(qrot(mi.quat, in_nrm * isc));
    vec3 tw = qrot(mi.quat, in_tan.xyz * sc);
    tw = tw - nw * dot(tw, nw);
    float tl = length(tw);
    tw = (tl > 1e-6) ? (tw / tl) : vec3(1.0, 0.0, 0.0);

    vec4 pv = u_view * vec4(pw, 1.0);
    v_pos_w = pw;
    v_nrm_w = nw;
    v_tan_w = tw;
    v_tsign = (in_tan.w < 0.0) ? -1.0 : 1.0;
    v_uv = in_uv;
    v_depth_pl = -pv.z;
    v_alb_met = mi.alb_met;
    v_rgh_em_tid_ns = mi.rgh_em_tid_ns;
    float alpha_v = (mi.uv_pad.z > 0.0) ? mi.uv_pad.z : 1.0;
    v_uv_scale_alpha = vec3(mi.uv_pad.xy, alpha_v);
    v_seg = int(round(mi.sy_sz_seg_pad.z));
    gl_Position = u_proj * pv;
}
"""

_FS_INST = r"""#version 430 core
""" + _GLSL_COMMON + _GLSL_SHADOW_FUNC + _MRT_OUTPUTS + _PBR_FRAG_UNIFORMS + r"""
uniform int u_two_sided;

in vec3 v_pos_w;
in vec3 v_nrm_w;
in vec3 v_tan_w;
in float v_tsign;
in vec2 v_uv;
in float v_depth_pl;
flat in vec4 v_alb_met;
flat in vec4 v_rgh_em_tid_ns;
flat in vec3 v_uv_scale_alpha;
flat in int v_seg;

void main() {
    if (v_depth_pl < u_min_depth || v_depth_pl > u_max_depth) discard;
    vec3 d_view = normalize(v_pos_w - u_cam_pos);
    vec3 ng_raw = cross(dFdx(v_pos_w), dFdy(v_pos_w));
    vec3 ng = (dot(ng_raw, ng_raw) > 1e-20) ? normalize(ng_raw) : normalize(v_nrm_w);
    if (u_two_sided != 0 && dot(ng, d_view) > 0.0) ng = -ng;
    vec3 sn = normalize(v_nrm_w);
    if (dot(sn, ng) < 0.0) sn = -sn;

    vec3 alb = v_alb_met.rgb;
    float met = v_alb_met.w;
    float rgh = v_rgh_em_tid_ns.x;
    float em = v_rgh_em_tid_ns.y;
    int tid = int(round(v_rgh_em_tid_ns.z));
    float ns = v_rgh_em_tid_ns.w;

    if (u_has_tex != 0 && tid >= 0 && tid < u_n_tex) {
        vec2 uv_s = v_uv * v_uv_scale_alpha.xy;
        vec4 ar = texture(u_tex_ar, vec3(uv_s, float(tid)));
        vec4 nm = texture(u_tex_nm, vec3(uv_s, float(tid)));
        alb *= ar.rgb;
        rgh = max(ar.a, 0.04);
        met = nm.a;
        if (ns > 1e-4) {
            vec3 ttn = normalize(nm.rgb);
            vec3 T = normalize(v_tan_w - sn * dot(v_tan_w, sn));
            vec3 B = normalize(cross(sn, T)) * v_tsign;
            vec3 pn = normalize(T * (ttn.x * ns) + B * (ttn.y * ns) + sn * max(ttn.z, 0.05));
            sn = (dot(pn, ng) > 0.0) ? pn : sn;
        }
    }
    write_pbr_mrts(v_pos_w, d_view, ng, sn, alb, met, rgh, em, v_depth_pl, v_seg);
}
"""

_FS_INST_TRANS = r"""#version 430 core
""" + _GLSL_COMMON + r"""
layout(binding = 2) uniform sampler2DArray u_hdri_spec;
layout(binding = 6) uniform sampler2D u_hdri_irr;
uniform int u_has_hdri;
uniform float u_hdri_intensity;
uniform vec3 u_cam_pos;
uniform vec3 u_sun_dir;
uniform vec3 u_sun_rad;
uniform vec3 u_sky_zen;
uniform vec3 u_sky_hor;
uniform vec3 u_sky_gro;
uniform float u_sun_tan_half;
uniform float u_fog_density;
uniform vec4 u_lg;
uniform float u_min_depth;
uniform float u_max_depth;

in vec3 v_pos_w;
in vec3 v_nrm_w;
in float v_depth_pl;
flat in vec4 v_alb_met;
flat in vec4 v_rgh_em_tid_ns;
flat in vec3 v_uv_scale_alpha;

layout(location = 0) out vec4 out_rt0;

void main() {
    if (v_depth_pl < u_min_depth || v_depth_pl > u_max_depth) discard;
    vec3 d_view = normalize(v_pos_w - u_cam_pos);
    vec3 v = -d_view;
    vec3 n = normalize(v_nrm_w);
    if (dot(n, v) < 0.0) n = -n;
    float ndv = clamp(dot(n, v), 0.0, 1.0);
    float base_a = clamp(v_uv_scale_alpha.z, 0.02, 0.99);
    float f0_g = 0.04 + 0.10 * base_a;
    float fres = f0_g + (1.0 - f0_g) * pow(1.0 - ndv, 4.2);
    vec3 rdir = reflect(d_view, n);
    vec3 lg = u_lg.rgb;
    float r = max(v_rgh_em_tid_ns.x, 0.04);
    vec3 refl = (u_has_hdri != 0)
        ? sample_equirect_arr(u_hdri_spec, rdir, r) * u_hdri_intensity * lg
        : pbr_sky(rdir, false, u_sun_dir, u_sun_rad, u_sun_tan_half, u_sky_zen, u_sky_hor, u_sky_gro) * lg;
    vec3 h = normalize(u_sun_dir + v);
    float ndh = max(dot(n, h), 0.0);
    float a = r * r;
    float a2 = a * a;
    float dn = ndh * ndh * (a2 - 1.0) + 1.0;
    float D = a2 / max(PI * dn * dn, 1e-6);
    float ndl = max(dot(n, u_sun_dir), 0.0);
    vec3 spec = u_sun_rad * lg * min(12.0, fres * D * 0.22 * ndl);
    vec3 rgb_pre = refl * fres + spec + v_alb_met.rgb * (0.04 * base_a);
    float out_a = clamp(fres + 0.12 * base_a, 0.0, 0.98);
    if (u_fog_density > 0.0) {
        float fog = 1.0 - exp(-u_fog_density * v_depth_pl);
        vec3 fog_c = (u_has_hdri != 0)
            ? sample_equirect_2d(u_hdri_irr, vec3(d_view.x, d_view.y, 0.05)) * u_hdri_intensity * lg
            : mix(u_sky_hor, u_sky_zen, 0.15) * lg;
        rgb_pre = mix(rgb_pre, fog_c * out_a, fog);
    }
    out_rt0 = vec4(rgb_pre, out_a);
}
"""

_VS_DEFORM = r"""#version 430 core
layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_nrm;
layout(location = 2) in vec2 in_uv;
uniform mat4 u_view;
uniform mat4 u_proj;
out vec3 v_pos_w;
out vec3 v_nrm_w;
out vec2 v_uv;
out float v_depth_pl;
void main() {
    vec4 pv = u_view * vec4(in_pos, 1.0);
    v_pos_w = in_pos;
    v_nrm_w = in_nrm;
    v_uv = in_uv;
    v_depth_pl = -pv.z;
    gl_Position = u_proj * pv;
}
"""

_FS_DEFORM = r"""#version 430 core
""" + _GLSL_COMMON + _GLSL_SHADOW_FUNC + _MRT_OUTPUTS + _PBR_FRAG_UNIFORMS + r"""
uniform vec4 u_def_alb_met;
uniform vec4 u_def_rgh_em_tid_ns;
uniform vec2 u_def_uv_scale;
uniform int u_def_two_sided;
uniform int u_def_seg;

in vec3 v_pos_w;
in vec3 v_nrm_w;
in vec2 v_uv;
in float v_depth_pl;

void main() {
    if (v_depth_pl < u_min_depth || v_depth_pl > u_max_depth) discard;
    vec3 d_view = normalize(v_pos_w - u_cam_pos);
    vec3 ng_raw = cross(dFdx(v_pos_w), dFdy(v_pos_w));
    vec3 ng = (dot(ng_raw, ng_raw) > 1e-20) ? normalize(ng_raw) : normalize(v_nrm_w);
    if (u_def_two_sided != 0 && dot(ng, d_view) > 0.0) ng = -ng;
    vec3 sn = (dot(v_nrm_w, v_nrm_w) > 1e-12) ? normalize(v_nrm_w) : ng;
    if (dot(sn, ng) < 0.0) sn = -sn;

    vec3 alb = u_def_alb_met.rgb;
    float met = u_def_alb_met.w;
    float rgh = u_def_rgh_em_tid_ns.x;
    float em = u_def_rgh_em_tid_ns.y;
    int tid = int(round(u_def_rgh_em_tid_ns.z));
    float ns = u_def_rgh_em_tid_ns.w;

    if (u_has_tex != 0 && tid >= 0 && tid < u_n_tex) {
        vec2 uv_s = v_uv * u_def_uv_scale;
        vec4 ar = texture(u_tex_ar, vec3(uv_s, float(tid)));
        vec4 nm = texture(u_tex_nm, vec3(uv_s, float(tid)));
        alb *= ar.rgb;
        rgh = max(ar.a, 0.04);
        met = nm.a;
        if (ns > 1e-4) {
            vec3 ttn = normalize(nm.rgb);
            vec3 dp1 = dFdx(v_pos_w);
            vec3 dp2 = dFdy(v_pos_w);
            vec2 duv1 = dFdx(uv_s);
            vec2 duv2 = dFdy(uv_s);
            float det = duv1.x * duv2.y - duv1.y * duv2.x;
            vec3 T;
            vec3 B;
            if (abs(det) > 1e-10) {
                float inv_d = 1.0 / det;
                vec3 t_raw = (dp1 * duv2.y - dp2 * duv1.y) * inv_d;
                vec3 b_raw = (dp2 * duv1.x - dp1 * duv2.x) * inv_d;
                t_raw = t_raw - sn * dot(t_raw, sn);
                float tl = length(t_raw);
                if (tl > 1e-6) {
                    T = t_raw / tl;
                    float sgn = (dot(cross(sn, T), b_raw) < 0.0) ? -1.0 : 1.0;
                    B = cross(sn, T) * sgn;
                } else {
                    vec3 ref_v = (abs(sn.x) < 0.9) ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
                    T = normalize(cross(sn, ref_v));
                    B = cross(sn, T);
                }
            } else {
                vec3 ref_v = (abs(sn.x) < 0.9) ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
                T = normalize(cross(sn, ref_v));
                B = cross(sn, T);
            }
            vec3 pn = normalize(T * (ttn.x * ns) + B * (ttn.y * ns) + sn * max(ttn.z, 0.05));
            sn = (dot(pn, ng) > 0.0) ? pn : sn;
        }
    }
    write_pbr_mrts(v_pos_w, d_view, ng, sn, alb, met, rgh, em, v_depth_pl, u_def_seg);
}
"""

_VS_PARTICLE = r"""#version 430 core
layout(std430, binding = 5) readonly buffer PtBuf { float pt_pos[]; };
uniform mat4 u_view;
uniform mat4 u_proj;
uniform float u_pt_rad;
flat out vec3 v_c_view;
flat out int v_pid;
out vec3 v_q_view;
void main() {
    int id = gl_InstanceID;
    vec3 c_w = vec3(pt_pos[id * 3 + 0], pt_pos[id * 3 + 1], pt_pos[id * 3 + 2]);
    vec3 c_v = (u_view * vec4(c_w, 1.0)).xyz;
    vec2 corner = vec2((gl_VertexID & 1) * 2 - 1, ((gl_VertexID >> 1) & 1) * 2 - 1);
    float r_exp = u_pt_rad * 1.25;
    vec3 q_v = vec3(c_v.xy + corner * r_exp, c_v.z + u_pt_rad);
    v_c_view = c_v;
    v_q_view = q_v;
    v_pid = id;
    gl_Position = u_proj * vec4(q_v, 1.0);
}
"""

_FS_PARTICLE = r"""#version 430 core
""" + _GLSL_COMMON + _GLSL_SHADOW_FUNC + _MRT_OUTPUTS + _PBR_FRAG_UNIFORMS + r"""
uniform mat4 u_proj;
uniform mat4 u_inv_view;
uniform float u_pt_rad;
uniform float u_pt_jitter;
uniform int u_pt_seg;
uniform vec4 u_pt_alb_met;
uniform vec2 u_pt_rgh_em;

flat in vec3 v_c_view;
flat in int v_pid;
in vec3 v_q_view;

void main() {
    vec3 rd = normalize(v_q_view);
    float b = dot(v_c_view, rd);
    float c = dot(v_c_view, v_c_view) - u_pt_rad * u_pt_rad;
    float disc = b * b - c;
    if (disc < 0.0) discard;
    float t = b - sqrt(disc);
    if (t <= 0.0) discard;
    vec3 p_v = t * rd;
    float depth_pl = -p_v.z;
    if (depth_pl < u_min_depth || depth_pl > u_max_depth) discard;
    vec4 clip = u_proj * vec4(p_v, 1.0);
    gl_FragDepth = 0.5 * (clip.z / clip.w) + 0.5;

    vec3 n_v = normalize(p_v - v_c_view);
    vec3 p_w = (u_inv_view * vec4(p_v, 1.0)).xyz;
    vec3 n_w = normalize(mat3(u_inv_view) * n_v);
    vec3 d_view = normalize(p_w - u_cam_pos);
    float jv = 1.0 + u_pt_jitter * (pbr_hf(v_pid, 17) - 0.5) * 2.0;
    vec3 alb = sat3(u_pt_alb_met.rgb * jv);
    write_pbr_mrts(p_w, d_view, n_w, n_w, alb, u_pt_alb_met.w, u_pt_rgh_em.x, u_pt_rgh_em.y, depth_pl, u_pt_seg);
}
"""

_VS_TERRAIN = r"""#version 430 core
layout(location = 0) in vec2 in_xy;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform vec2 u_center_xy;
uniform float u_half_extent;
uniform vec4 u_hf_params; // slope_x, slope_y, z_offset, wave_amp
uniform vec2 u_hf_wave_k; // wave_kx, wave_ky
out vec3 v_pos_w;
out vec3 v_nrm_w;
out float v_depth_pl;
void main() {
    vec2 pxy = u_center_xy + in_xy * u_half_extent;
    float sx = u_hf_params.x, sy = u_hf_params.y, z0 = u_hf_params.z, amp = u_hf_params.w;
    float kx = u_hf_wave_k.x, ky = u_hf_wave_k.y;
    float z = z0 + sx * pxy.x + sy * pxy.y;
    float dzdx = sx, dzdy = sy;
    if (amp != 0.0) {
        float sx_w = sin(kx * pxy.x), cx_w = cos(kx * pxy.x);
        float sy_w = sin(ky * pxy.y), cy_w = cos(ky * pxy.y);
        z += amp * sx_w * cy_w;
        dzdx += amp * kx * cx_w * cy_w;
        dzdy -= amp * ky * sx_w * sy_w;
    }
    vec3 pw = vec3(pxy.x, pxy.y, z);
    vec4 pv = u_view * vec4(pw, 1.0);
    v_pos_w = pw;
    v_nrm_w = normalize(vec3(-dzdx, -dzdy, 1.0));
    v_depth_pl = -pv.z;
    gl_Position = u_proj * pv;
}
"""

_FS_TERRAIN = r"""#version 430 core
""" + _GLSL_COMMON + _GLSL_SHADOW_FUNC + _MRT_OUTPUTS + _PBR_FRAG_UNIFORMS + r"""
uniform int u_mat_id;
uniform float u_fy;
in vec3 v_pos_w;
in vec3 v_nrm_w;
in float v_depth_pl;

float pbr_fade(float fw, float scale) {
    return 1.0 - smoothstep(0.25 * scale, 0.9 * scale, fw);
}

float pbr_gravel_voronoi(float u, float v, out float tone, out float edge_dist) {
    const float cs = 0.028;
    float gu = u / cs, gv = v / cs;
    int ci = int(floor(gu)), cj = int(floor(gv));
    float d1 = 1e9, d2 = 1e9;
    int bi = ci, bj = cj;
    for (int dj = -1; dj <= 1; ++dj) {
        for (int di = -1; di <= 1; ++di) {
            int ni = ci + di, nj = cj + dj;
            float px = float(ni) + 0.15 + 0.70 * pbr_hf(ni, nj);
            float py = float(nj) + 0.15 + 0.70 * pbr_hf(ni + 101, nj - 37);
            float dx = gu - px, dy = gv - py;
            float d = sqrt(dx * dx + dy * dy);
            if (d < d1) { d2 = d1; d1 = d; bi = ni; bj = nj; }
            else if (d < d2) { d2 = d; }
        }
    }
    edge_dist = sat((d2 - d1) * 1.4);
    tone = 0.20 + 0.24 * pbr_hf(bi + 7, bj + 3);
    return sat(1.0 - 0.55 * d1) * smoothstep(0.0, 0.28, edge_dist);
}

void main() {
    if (v_depth_pl < u_min_depth || v_depth_pl > u_max_depth) discard;
    vec3 d_view = normalize(v_pos_w - u_cam_pos);
    vec3 ng = normalize(v_nrm_w);
    if (dot(ng, d_view) > 0.0) ng = -ng;
    float cosv = max(abs(dot(ng, d_view)), 0.12);
    float fw = length(v_pos_w - u_cam_pos) * (1.0 / max(u_fy, 1.0)) / cosv;

    vec3 an = abs(ng);
    float u, v;
    vec3 tu, tv;
    if (an.z >= an.x && an.z >= an.y) { u = v_pos_w.x; v = v_pos_w.y; tu = vec3(1,0,0); tv = vec3(0,1,0); }
    else if (an.x >= an.y) { u = v_pos_w.y; v = v_pos_w.z; tu = vec3(0,1,0); tv = vec3(0,0,1); }
    else { u = v_pos_w.x; v = v_pos_w.z; tu = vec3(1,0,0); tv = vec3(0,0,1); }

    vec3 alb;
    vec3 sn = ng;
    float rgh = 0.85;
    if (u_mat_id == 4) {
        float tone, edge, td, ed;
        float h0 = pbr_gravel_voronoi(u, v, tone, edge);
        float e = 0.0025;
        float hu = pbr_gravel_voronoi(u + e, v, td, ed);
        float hv = pbr_gravel_voronoi(u, v + e, td, ed);
        float fade = pbr_fade(fw, 0.028);
        float k = 0.65 * fade;
        sn = normalize(ng - tu * ((hu - h0) / e * 0.006 * k) - tv * ((hv - h0) / e * 0.006 * k));
        float grain = mix(0.5, pbr_fbm(u * 120.0, v * 120.0, 2), fade);
        float macro = pbr_fbm(u * 3.5, v * 3.5, 3);
        float crevice = mix(0.65, 0.42 + 0.58 * h0, fade);
        float t = mix(0.30, tone, fade) * (0.78 + 0.44 * grain) * (0.85 + 0.30 * macro) * crevice;
        float warm = pbr_hf(int(floor(u / 0.028)) + 19, int(floor(v / 0.028)) - 13);
        alb = vec3(t * (1.00 + 0.08 * warm), t * 0.96, t * (0.90 - 0.06 * warm));
        rgh = 0.88;
    } else if (u_mat_id == 2) {
        float fade = pbr_fade(fw, 0.03);
        float g = pbr_fbm(u * 0.9, v * 0.9, 4);
        float blade = mix(0.5, pbr_fbm(u * 55.0, v * 55.0, 2), fade);
        vec3 col = mix(vec3(0.045, 0.12, 0.025), vec3(0.20, 0.33, 0.065), g) * (0.65 + 0.7 * blade);
        float dirt = smoothstep(0.60, 0.72, pbr_fbm(u * 0.35 + 31.0, v * 0.35 - 7.0, 3));
        alb = mix(col, vec3(0.19, 0.125, 0.065) * (0.8 + 0.4 * blade), dirt);
        rgh = 0.93;
    } else if (u_mat_id == 3) {
        float fade = pbr_fade(fw, 0.005);
        float weave = mix(0.5, pbr_vnoise(u * 220.0, v * 220.0), fade);
        const float T = 0.60;
        float fu = fract(u / T), fv = fract(v / T);
        float ee = min(min(fu, 1.0 - fu), min(fv, 1.0 - fv)) * T;
        float seam = 1.0 - smoothstep(0.002, 0.006, ee);
        int ci = int(floor(u / T)), cj = int(floor(v / T));
        float tv_ = (((ci + cj) & 1) != 0) ? 1.04 : 0.96;
        vec3 base = vec3(0.14, 0.17, 0.22) * tv_ * (0.86 + 0.28 * weave) * (0.90 + 0.20 * pbr_fbm(u * 2.5, v * 2.5, 3));
        alb = mix(base, vec3(0.08, 0.09, 0.12), seam * 0.5);
        rgh = 0.95;
    } else if (u_mat_id == 1) {
        const float T = 0.5;
        float fu = fract(u / T), fv = fract(v / T);
        float e = min(min(fu, 1.0 - fu), min(fv, 1.0 - fv)) * T;
        float aa = max(fw, 1e-4);
        float seam = 1.0 - smoothstep(0.003 - aa, 0.003 + aa, e);
        alb = mix(vec3(0.55, 0.74, 0.86), vec3(0.10, 0.14, 0.18), seam);
        rgh = mix(0.10, 0.50, seam);
    } else {
        const float T = 0.5;
        float uu = u / T, vv = v / T;
        float cu = floor(uu), cv = floor(vv);
        float fu = uu - cu, fv = vv - cv;
        float e = min(min(fu, 1.0 - fu), min(fv, 1.0 - fv)) * T;
        float aa = max(fw, 1e-4);
        float grout = 1.0 - smoothstep(0.0045 - aa, 0.0045 + aa, e);
        int ci = int(cu), cj = int(cv);
        float ch = pbr_hf(ci, cj);
        float chk = (((ci + cj) & 1) != 0) ? 0.018 : -0.018;
        float tone = 0.31 + 0.06 * ch + chk;
        float fade1 = pbr_fade(fw, 0.08);
        float fade2 = pbr_fade(fw, 0.012);
        float mott = (pbr_fbm(u * 2.5, v * 2.5, 3) - 0.5) * 0.12 * fade1
                   + (pbr_fbm(u * 38.0, v * 38.0, 2) - 0.5) * 0.10 * fade2;
        float g = tone + mott;
        alb = mix(vec3(g * 1.02, g, g * 0.96), vec3(0.085, 0.082, 0.08), grout);
        rgh = mix(0.72 + 0.12 * ch, 0.95, grout);
    }
    if (dot(sn, ng) < 0.0) sn = ng;
    write_pbr_mrts(v_pos_w, d_view, ng, sn, alb, 0.0, rgh, 0.0, v_depth_pl, 0);
}
"""

_VS_QUAD = r"""#version 430 core
out vec2 v_uv;
void main() {
    vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    v_uv = p * 0.5 + 0.5;
    gl_Position = vec4(p, 0.0, 1.0);
}
"""

_FS_SSAO = r"""#version 430 core
""" + _GLSL_COMMON + r"""
layout(binding = 0) uniform sampler2D u_nrm_depth;
layout(binding = 1) uniform sampler2D u_depth_gl;
uniform mat4 u_proj;
uniform mat4 u_inv_proj;
uniform mat4 u_view;
uniform float u_ao_radius;
uniform int u_ao_samples;
uniform vec2 u_res;
in vec2 v_uv;
out float out_ao;

vec3 reconstruct_view_pos(vec2 uv, float depth_gl) {
    vec4 ndc = vec4(uv * 2.0 - 1.0, depth_gl * 2.0 - 1.0, 1.0);
    vec4 pv = u_inv_proj * ndc;
    return pv.xyz / max(pv.w, 1e-6);
}

void main() {
    if (u_ao_samples <= 0) { out_ao = 1.0; return; }
    float d0 = texture(u_depth_gl, v_uv).r;
    if (d0 >= 0.99999) { out_ao = 1.0; return; }
    vec3 pv = reconstruct_view_pos(v_uv, d0);
    vec3 nw = texture(u_nrm_depth, v_uv).xyz;
    vec3 nv = normalize(mat3(u_view) * nw);

    vec3 ref_v = (abs(nv.x) < 0.9) ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
    vec3 T = normalize(cross(nv, ref_v));
    vec3 B = cross(nv, T);

    float rx = pbr_ign(gl_FragCoord.xy);
    float ry = pbr_ign(gl_FragCoord.xy + vec2(5.588238, 11.37));
    int n_s = clamp(u_ao_samples, 1, 16);
    float occ = 0.0;
    float bias = 0.002 + 0.0004 * (-pv.z);
    for (int i = 0; i < 16; ++i) {
        if (i >= n_s) break;
        float u1 = fract(float(i) * 0.61803399 + rx);
        float u2 = fract(float(i) * 0.75487767 + ry);
        float u3 = fract(float(i) * 0.38196601 + rx * 0.7 + ry * 0.3);
        float rr = sqrt(u1);
        float ph = 6.2831853 * u2;
        vec3 sdir = T * (rr * cos(ph)) + B * (rr * sin(ph)) + nv * sqrt(max(1.0 - u1, 0.0));
        float dist = u_ao_radius * (0.15 + 0.85 * u3 * u3);
        vec3 sp = pv + nv * bias + sdir * dist;
        vec4 sc = u_proj * vec4(sp, 1.0);
        vec2 suv = (sc.xy / max(sc.w, 1e-6)) * 0.5 + 0.5;
        if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) continue;
        float sd = texture(u_depth_gl, suv).r;
        if (sd >= 0.99999) continue;
        vec3 sv = reconstruct_view_pos(suv, sd);
        float dz = sv.z - sp.z;
        float rn = dist / max(u_ao_radius, 1e-5);
        float quad_w = max(0.0, 1.0 - rn * rn);
        float range_w = smoothstep(0.0, 1.0, u_ao_radius / max(abs(pv.z - sv.z), 1e-4));
        vec3 dv = sv - pv;
        float dvl = length(dv);
        float n_ang = (dvl > 1e-5) ? dot(dv / dvl, nv) : 0.0;
        if (dz > bias && n_ang > 0.08) {
            occ += range_w * quad_w * 0.85;
        }
    }
    out_ao = clamp(1.0 - occ / float(n_s), 0.08, 1.0);
}
"""

_FS_AO_BLUR = r"""#version 430 core
layout(binding = 0) uniform sampler2D u_ao_raw;
layout(binding = 1) uniform sampler2D u_nrm_depth;
uniform vec2 u_texel;
in vec2 v_uv;
out float out_ao;

void main() {
    vec4 nd_c = texture(u_nrm_depth, v_uv);
    float zc = nd_c.w;
    if (zc <= 0.0) { out_ao = 1.0; return; }
    vec3 nc = (dot(nd_c.xyz, nd_c.xyz) > 1e-8) ? normalize(nd_c.xyz) : vec3(0.0, 0.0, 1.0);
    float sum = 0.0, wsum = 0.0;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            vec2 uv = v_uv + vec2(float(dx), float(dy)) * u_texel;
            vec4 nd_t = texture(u_nrm_depth, uv);
            float z = nd_t.w;
            float dz = abs(z - zc) / max(zc * 0.06, 0.006);
            vec3 nt = (dot(nd_t.xyz, nd_t.xyz) > 1e-8) ? normalize(nd_t.xyz) : nc;
            float nw = pow(max(dot(nc, nt), 0.0), 6.0);
            float w = exp(-0.18 * float(dx * dx + dy * dy) - dz * dz) * nw;
            sum += texture(u_ao_raw, uv).r * w;
            wsum += w;
        }
    }
    out_ao = sum / max(wsum, 1e-6);
}
"""

_FS_COMPOSITE = r"""#version 430 core
""" + _GLSL_COMMON + r"""
layout(binding = 0) uniform sampler2D u_rt0;
layout(binding = 1) uniform sampler2D u_rt1;
layout(binding = 2) uniform sampler2D u_rt2;
layout(binding = 3) uniform sampler2D u_rt3;
layout(binding = 4) uniform isampler2D u_rt4;
layout(binding = 5) uniform sampler2D u_ao;
layout(binding = 6) uniform sampler2D u_hdri_irr;
layout(binding = 7) uniform sampler2DArray u_hdri_spec;
layout(binding = 8) uniform sampler2D u_depth_gl;

uniform mat4 u_view;
uniform mat4 u_proj;
uniform mat4 u_inv_view;
uniform mat4 u_inv_proj;
uniform int u_shadows_on;
uniform int u_has_hdri;
uniform float u_hdri_intensity;
uniform vec3 u_sun_dir;
uniform vec3 u_sun_rad;
uniform float u_sun_tan_half;
uniform vec3 u_sky_zen;
uniform vec3 u_sky_hor;
uniform vec3 u_sky_gro;
uniform float u_exposure;
uniform float u_fog_density;
uniform vec4 u_lg;
uniform float u_max_depth;

in vec2 v_uv;
layout(location = 0) out vec4 out_rgba32f;  // sRGB float [0,1] (flipped Y -> row 0 = top)
layout(location = 1) out vec4 out_rgba8;    // sRGB uint8 [0,1] (fast video readback)
layout(location = 2) out vec4 out_nrm_dep;  // world normal xyz, planar depth w (flipped Y)
layout(location = 3) out int  out_seg_flip; // seg_id (flipped Y)

vec3 reconstruct_view_pos_c(vec2 uv, float depth_gl) {
    vec4 ndc = vec4(uv * 2.0 - 1.0, depth_gl * 2.0 - 1.0, 1.0);
    vec4 pv = u_inv_proj * ndc;
    return pv.xyz / max(pv.w, 1e-6);
}

float eval_contact_shadow(vec2 uv, vec3 nw) {
    float ndl = dot(nw, u_sun_dir);
    if (ndl <= 0.02) return 1.0;
    float d0 = texture(u_depth_gl, uv).r;
    if (d0 >= 0.99999) return 1.0;
    vec3 pv = reconstruct_view_pos_c(uv, d0);
    float view_z = -pv.z;
    if (view_z <= 0.01 || view_z > 3.5) return 1.0;
    float z_fade = 1.0 - smoothstep(2.4, 3.5, view_z);
    float march_len = clamp(view_z * 0.032, 0.012, 0.045);
    vec3 sun_v = normalize(mat3(u_view) * u_sun_dir);
    vec3 nv = normalize(mat3(u_view) * nw);
    vec3 start_p = pv + nv * max(0.0008, view_z * 0.0006);
    float ign = pbr_ign(gl_FragCoord.xy);
    float thick_max = clamp(view_z * 0.016, 0.010, 0.024);
    float hit = 0.0;
    for (int i = 0; i < 8; ++i) {
        float frac = (float(i) + 0.5 + (ign - 0.5) * 0.6) / 8.0;
        float t = max(0.0020, frac * march_len);
        vec3 sp = start_p + sun_v * t;
        vec4 sc = u_proj * vec4(sp, 1.0);
        vec2 suv = (sc.xy / max(sc.w, 1e-6)) * 0.5 + 0.5;
        if (suv.x < 0.001 || suv.x > 0.999 || suv.y < 0.001 || suv.y > 0.999) break;
        float sd = texture(u_depth_gl, suv).r;
        if (sd >= 0.99999) continue;
        vec3 sv = reconstruct_view_pos_c(suv, sd);
        float dz = sv.z - sp.z;
        if (dz > 0.0012 && dz < thick_max) {
            float e_fade = smoothstep(0.001, 0.04, min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y)));
            float d_fade = 1.0 - smoothstep(0.65, 1.0, frac);
            hit = max(hit, e_fade * z_fade * mix(0.45, 1.0, d_fade));
            break;
        }
    }
    float ndl_fade = smoothstep(0.02, 0.14, ndl);
    return mix(1.0, mix(0.22, 1.0, 1.0 - hit), ndl_fade);
}

void main() {
    vec2 uv = vec2(v_uv.x, 1.0 - v_uv.y);
    vec4 rt0 = texture(u_rt0, uv);
    vec4 rt3 = texture(u_rt3, uv);
    int seg = texture(u_rt4, uv).r;

    vec3 lg = u_lg.rgb;
    float expo = u_exposure * u_lg.w;

    // World ray direction matching flipped pixel coordinate
    vec4 ndc = vec4(uv * 2.0 - 1.0, 1.0, 1.0);
    vec4 dv = u_inv_proj * ndc;
    vec3 d_view = normalize(mat3(u_inv_view) * normalize(dv.xyz / max(dv.w, 1e-6)));

    bool is_emis = (rt0.a > 1.25);
    float cov = clamp(is_emis ? (rt0.a * 0.5) : rt0.a, 0.0, 1.0);
    vec3 sky_col = vec3(0.0);
    if (cov < 0.995) {
        if (u_has_hdri != 0) {
            sky_col = sample_equirect_arr(u_hdri_spec, d_view, 0.0) * u_hdri_intensity * lg;
        } else {
            sky_col = pbr_sky(d_view, true, u_sun_dir, u_sun_rad, u_sun_tan_half, u_sky_zen, u_sky_hor, u_sky_gro) * lg;
        }
    }
    vec3 col;
    if (cov <= 0.01) {
        col = sky_col;
        out_nrm_dep = vec4(0.0, 0.0, 0.0, u_max_depth);
        out_seg_flip = -1;
    } else {
        float inv_cov = 1.0 / cov;
        vec4 rt1 = texture(u_rt1, uv);
        vec4 rt2 = texture(u_rt2, uv);
        float ao_raw = texture(u_ao, uv).r;
        float full_cov = smoothstep(0.85, 0.99, cov);
        float ao = mix(1.0, ao_raw, full_cov);
        float rough = clamp(rt1.a * inv_cov, 0.04, 1.0);
        float NdV = clamp(rt2.a * inv_cov, 0.001, 1.0);
        float so = sat(pow(max(NdV + ao, 1e-4), exp2(-16.0 * rough - 1.0)) - 1.0 + ao);
        vec3 nw_g = (dot(rt3.xyz, rt3.xyz) > 1e-8) ? normalize(rt3.xyz) : vec3(0.0, 0.0, 1.0);
        float sun_sscs = (u_shadows_on != 0 && !is_emis && full_cov > 0.01) ? mix(1.0, eval_contact_shadow(uv, nw_g), full_cov) : 1.0;
        vec3 geom_col = (rt0.rgb * inv_cov) * sun_sscs + (rt1.rgb * inv_cov) * ao + (rt2.rgb * inv_cov) * so;
        if (u_fog_density > 0.0) {
            float z_lin = rt3.w * inv_cov;
            float fog = 1.0 - exp(-u_fog_density * z_lin);
            vec3 fog_c = (u_has_hdri != 0)
                ? sample_equirect_2d(u_hdri_irr, vec3(d_view.x, d_view.y, 0.05)) * u_hdri_intensity * lg
                : mix(u_sky_hor, u_sky_zen, 0.15) * lg;
            geom_col = mix(geom_col, fog_c, fog);
        }
        col = mix(sky_col, geom_col, cov);
        out_nrm_dep = vec4(nw_g, rt3.w * inv_cov);
        out_seg_flip = seg;
    }
    vec3 tm = vec3(pbr_aces1(max(col.r * expo, 0.0)), pbr_aces1(max(col.g * expo, 0.0)), pbr_aces1(max(col.b * expo, 0.0)));
    vec3 sr = pbr_srgb(tm);
    out_rgba32f = vec4(sr, 1.0);
    out_rgba8 = vec4(sr, 1.0);
}
"""

_FS_HDR_SHADE = r"""#version 430 core
""" + _GLSL_COMMON + r"""
layout(binding = 0) uniform sampler2D u_rt0;
layout(binding = 1) uniform sampler2D u_rt1;
layout(binding = 2) uniform sampler2D u_rt2;
layout(binding = 3) uniform sampler2D u_rt3;
layout(binding = 4) uniform isampler2D u_rt4;
layout(binding = 5) uniform sampler2D u_ao;
layout(binding = 6) uniform sampler2D u_hdri_irr;
layout(binding = 7) uniform sampler2DArray u_hdri_spec;
layout(binding = 8) uniform sampler2D u_depth_gl;

uniform mat4 u_view;
uniform mat4 u_proj;
uniform mat4 u_inv_view;
uniform mat4 u_inv_proj;
uniform int u_shadows_on;
uniform int u_has_hdri;
uniform float u_hdri_intensity;
uniform vec3 u_sun_dir;
uniform vec3 u_sun_rad;
uniform float u_sun_tan_half;
uniform vec3 u_sky_zen;
uniform vec3 u_sky_hor;
uniform vec3 u_sky_gro;
uniform float u_fog_density;
uniform vec4 u_lg;
uniform float u_max_depth;

in vec2 v_uv;
layout(location = 0) out vec4 out_hdr;

vec3 reconstruct_view_pos_h(vec2 uv, float depth_gl) {
    vec4 ndc = vec4(uv * 2.0 - 1.0, depth_gl * 2.0 - 1.0, 1.0);
    vec4 pv = u_inv_proj * ndc;
    return pv.xyz / max(pv.w, 1e-6);
}

float eval_contact_shadow_h(vec2 uv, vec3 nw) {
    float ndl = dot(nw, u_sun_dir);
    if (ndl <= 0.02) return 1.0;
    float d0 = texture(u_depth_gl, uv).r;
    if (d0 >= 0.99999) return 1.0;
    vec3 pv = reconstruct_view_pos_h(uv, d0);
    float view_z = -pv.z;
    if (view_z <= 0.01 || view_z > 3.5) return 1.0;
    float z_fade = 1.0 - smoothstep(2.4, 3.5, view_z);
    float march_len = clamp(view_z * 0.032, 0.012, 0.045);
    vec3 sun_v = normalize(mat3(u_view) * u_sun_dir);
    vec3 nv = normalize(mat3(u_view) * nw);
    vec3 start_p = pv + nv * max(0.0008, view_z * 0.0006);
    float ign = pbr_ign(gl_FragCoord.xy);
    float thick_max = clamp(view_z * 0.016, 0.010, 0.024);
    float hit = 0.0;
    for (int i = 0; i < 8; ++i) {
        float frac = (float(i) + 0.5 + (ign - 0.5) * 0.6) / 8.0;
        float t = max(0.0020, frac * march_len);
        vec3 sp = start_p + sun_v * t;
        vec4 sc = u_proj * vec4(sp, 1.0);
        vec2 suv = (sc.xy / max(sc.w, 1e-6)) * 0.5 + 0.5;
        if (suv.x < 0.001 || suv.x > 0.999 || suv.y < 0.001 || suv.y > 0.999) break;
        float sd = texture(u_depth_gl, suv).r;
        if (sd >= 0.99999) continue;
        vec3 sv = reconstruct_view_pos_h(suv, sd);
        float dz = sv.z - sp.z;
        if (dz > 0.0012 && dz < thick_max) {
            float e_fade = smoothstep(0.001, 0.04, min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y)));
            float d_fade = 1.0 - smoothstep(0.65, 1.0, frac);
            hit = max(hit, e_fade * z_fade * mix(0.45, 1.0, d_fade));
            break;
        }
    }
    float ndl_fade = smoothstep(0.02, 0.14, ndl);
    return mix(1.0, mix(0.22, 1.0, 1.0 - hit), ndl_fade);
}

void main() {
    vec2 uv = v_uv;
    vec4 rt0 = texture(u_rt0, uv);
    vec4 rt3 = texture(u_rt3, uv);
    vec3 lg = u_lg.rgb;
    vec4 ndc = vec4(uv * 2.0 - 1.0, 1.0, 1.0);
    vec4 dv = u_inv_proj * ndc;
    vec3 d_view = normalize(mat3(u_inv_view) * normalize(dv.xyz / max(dv.w, 1e-6)));
    bool is_emis = (rt0.a > 1.25);
    float cov = clamp(is_emis ? (rt0.a * 0.5) : rt0.a, 0.0, 1.0);
    vec3 sky_col = vec3(0.0);
    if (cov < 0.995) {
        if (u_has_hdri != 0) {
            sky_col = sample_equirect_arr(u_hdri_spec, d_view, 0.0) * u_hdri_intensity * lg;
        } else {
            sky_col = pbr_sky(d_view, true, u_sun_dir, u_sun_rad, u_sun_tan_half, u_sky_zen, u_sky_hor, u_sky_gro) * lg;
        }
    }
    vec3 col;
    if (cov <= 0.01) {
        col = sky_col;
    } else {
        float inv_cov = 1.0 / cov;
        vec4 rt1 = texture(u_rt1, uv);
        vec4 rt2 = texture(u_rt2, uv);
        float ao_raw = texture(u_ao, uv).r;
        float full_cov = smoothstep(0.85, 0.99, cov);
        float ao = mix(1.0, ao_raw, full_cov);
        float rough = clamp(rt1.a * inv_cov, 0.04, 1.0);
        float NdV = clamp(rt2.a * inv_cov, 0.001, 1.0);
        float so = sat(pow(max(NdV + ao, 1e-4), exp2(-16.0 * rough - 1.0)) - 1.0 + ao);
        vec3 nw_g = (dot(rt3.xyz, rt3.xyz) > 1e-8) ? normalize(rt3.xyz) : vec3(0.0, 0.0, 1.0);
        float sun_sscs = (u_shadows_on != 0 && !is_emis && full_cov > 0.01) ? mix(1.0, eval_contact_shadow_h(uv, nw_g), full_cov) : 1.0;
        vec3 geom_col = (rt0.rgb * inv_cov) * sun_sscs + (rt1.rgb * inv_cov) * ao + (rt2.rgb * inv_cov) * so;
        if (u_fog_density > 0.0) {
            float z_lin = rt3.w * inv_cov;
            float fog = 1.0 - exp(-u_fog_density * z_lin);
            vec3 fog_c = (u_has_hdri != 0)
                ? sample_equirect_2d(u_hdri_irr, vec3(d_view.x, d_view.y, 0.05)) * u_hdri_intensity * lg
                : mix(u_sky_hor, u_sky_zen, 0.15) * lg;
            geom_col = mix(geom_col, fog_c, fog);
        }
        col = mix(sky_col, geom_col, cov);
    }
    out_hdr = vec4(col, 1.0);
}
"""

_FS_HDR_TONEMAP = r"""#version 430 core
""" + _GLSL_COMMON + r"""
layout(binding = 0) uniform sampler2D u_hdr;
layout(binding = 3) uniform sampler2D u_rt3;
layout(binding = 4) uniform isampler2D u_rt4;
uniform float u_exposure;
uniform vec4 u_lg;
uniform float u_max_depth;
uniform vec2 u_inv_res;
in vec2 v_uv;
layout(location = 0) out vec4 out_rgba32f;
layout(location = 1) out vec4 out_rgba8;
layout(location = 2) out vec4 out_nrm_dep;
layout(location = 3) out int  out_seg_flip;

vec3 tonemap_hdr_srgb(vec2 p_uv, float expo) {
    vec3 c = texture(u_hdr, p_uv).rgb;
    vec3 tm = vec3(pbr_aces1(max(c.r * expo, 0.0)), pbr_aces1(max(c.g * expo, 0.0)), pbr_aces1(max(c.b * expo, 0.0)));
    return pbr_srgb(tm);
}

void main() {
    vec2 uv = vec2(v_uv.x, 1.0 - v_uv.y);
    int seg = texture(u_rt4, uv).r;
    if (seg < 0) {
        out_nrm_dep = vec4(0.0, 0.0, 0.0, u_max_depth);
        out_seg_flip = -1;
    } else {
        out_nrm_dep = texture(u_rt3, uv);
        out_seg_flip = seg;
    }
    float expo = u_exposure * u_lg.w;
    vec3 sr = tonemap_hdr_srgb(uv, expo);
    const vec3 LUMA_W = vec3(0.299, 0.587, 0.114);
    float lC = dot(sr, LUMA_W);
    vec3 srN = tonemap_hdr_srgb(uv + vec2(0.0, u_inv_res.y), expo);
    vec3 srS = tonemap_hdr_srgb(uv - vec2(0.0, u_inv_res.y), expo);
    vec3 srE = tonemap_hdr_srgb(uv + vec2(u_inv_res.x, 0.0), expo);
    vec3 srW = tonemap_hdr_srgb(uv - vec2(u_inv_res.x, 0.0), expo);
    float lN = dot(srN, LUMA_W);
    float lS = dot(srS, LUMA_W);
    float lE = dot(srE, LUMA_W);
    float lW = dot(srW, LUMA_W);
    float lMin = min(lC, min(min(lN, lS), min(lE, lW)));
    float lMax = max(lC, max(max(lN, lS), max(lE, lW)));
    float lRange = lMax - lMin;
    if (lRange >= max(0.0312, lMax * 0.125)) {
        float grad_h = abs(lE + lW - 2.0 * lC);
        float grad_v = abs(lN + lS - 2.0 * lC);
        vec3 avg_edge = (grad_h >= grad_v) ? 0.5 * (srE + srW) : 0.5 * (srN + srS);
        float lAvg = 0.25 * (lN + lS + lE + lW);
        float blend = clamp(abs(lAvg - lC) / max(lRange, 1e-4), 0.0, 1.0);
        blend = blend * blend * 0.5;
        sr = mix(sr, avg_edge, blend);
    }
    out_rgba32f = vec4(sr, 1.0);
    out_rgba8 = vec4(sr, 1.0);
}
"""


# ---------------------------------------------------------------------------
# Unit Template Mesh Builders (CCW outward winding, smooth normals, UVs, tangents)
# ---------------------------------------------------------------------------
def _compute_vertex_tangents_from_faces(
    vertices: np.ndarray, faces: np.ndarray, face_tangents: np.ndarray | None
) -> np.ndarray:
    V = int(vertices.shape[0])
    out = np.zeros((V, 4), dtype=np.float32)
    if face_tangents is not None and face_tangents.shape[0] == faces.shape[0]:
        ft = np.asarray(face_tangents, dtype=np.float32)
        for k in range(3):
            np.add.at(out[:, :3], faces[:, k], ft[:, :3])
            np.add.at(out[:, 3], faces[:, k], ft[:, 3])
        ln = np.linalg.norm(out[:, :3], axis=-1, keepdims=True)
        good = ln[:, 0] > 1e-6
        out[good, :3] /= ln[good]
        out[~good, :3] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        out[:, 3] = np.where(out[:, 3] < 0.0, -1.0, 1.0)
    else:
        out[:, 0] = 1.0
        out[:, 3] = 1.0
    return np.ascontiguousarray(out, dtype=np.float32)


def _make_unit_sphere(stacks: int = 14, slices: int = 22) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    verts, norms, uvs, tans = [], [], [], []
    for i in range(stacks + 1):
        phi = math.pi * float(i) / float(stacks)
        sp, cp = math.sin(phi), math.cos(phi)
        v = float(i) / float(stacks)
        for j in range(slices + 1):
            th = 2.0 * math.pi * float(j) / float(slices)
            st, ct = math.sin(th), math.cos(th)
            x, y, z = sp * ct, sp * st, cp
            verts.append((x, y, z))
            norms.append((x, y, z))
            uvs.append((float(j) / float(slices), v))
            tans.append((-st, ct, 0.0, 1.0))
    faces = []
    stride = slices + 1
    for i in range(stacks):
        for j in range(slices):
            a = i * stride + j
            b = a + 1
            c = (i + 1) * stride + j
            d = c + 1
            if i > 0:
                faces.append((a, c, b))
            if i < stacks - 1:
                faces.append((b, c, d))
    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(norms, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(tans, dtype=np.float32),
        np.asarray(faces, dtype=np.int32),
    )


def _make_unit_box() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Half-extents = (1, 1, 1), CCW outward faces
    face_defs = [
        ((0, 0, 1),  ((-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)), (1, 0, 0)),
        ((0, 0, -1), ((-1, 1, -1), (1, 1, -1), (1, -1, -1), (-1, -1, -1)), (1, 0, 0)),
        ((1, 0, 0),  ((1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)), (0, 1, 0)),
        ((-1, 0, 0), ((-1, 1, -1), (-1, -1, -1), (-1, -1, 1), (-1, 1, 1)), (0, -1, 0)),
        ((0, 1, 0),  ((1, 1, -1), (-1, 1, -1), (-1, 1, 1), (1, 1, 1)), (-1, 0, 0)),
        ((0, -1, 0), ((-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)), (1, 0, 0)),
    ]
    verts, norms, uvs, tans, faces = [], [], [], [], []
    uv4 = ((0, 0), (1, 0), (1, 1), (0, 1))
    for k, (n, pts, t) in enumerate(face_defs):
        base = k * 4
        for p, uv in zip(pts, uv4):
            verts.append(p)
            norms.append(n)
            uvs.append(uv)
            tans.append((t[0], t[1], t[2], 1.0))
        faces.append((base, base + 1, base + 2))
        faces.append((base, base + 2, base + 3))
    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(norms, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(tans, dtype=np.float32),
        np.asarray(faces, dtype=np.int32),
    )


def _make_unit_cylinder(slices: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Radius 1.0, Z in [-1, 1], smooth side + flat caps
    verts, norms, uvs, tans, faces = [], [], [], [], []
    # Side
    for j in range(slices + 1):
        th = 2.0 * math.pi * float(j) / float(slices)
        ct, st = math.cos(th), math.sin(th)
        u = float(j) / float(slices)
        verts.append((ct, st, -1.0)); norms.append((ct, st, 0.0)); uvs.append((u, 0.0)); tans.append((-st, ct, 0.0, 1.0))
        verts.append((ct, st, +1.0)); norms.append((ct, st, 0.0)); uvs.append((u, 1.0)); tans.append((-st, ct, 0.0, 1.0))
    for j in range(slices):
        a = j * 2
        faces.append((a, a + 2, a + 3))
        faces.append((a, a + 3, a + 1))
    # Top cap (+Z)
    ct_top = len(verts)
    verts.append((0.0, 0.0, 1.0)); norms.append((0.0, 0.0, 1.0)); uvs.append((0.5, 0.5)); tans.append((1.0, 0.0, 0.0, 1.0))
    ring_top = len(verts)
    for j in range(slices + 1):
        th = 2.0 * math.pi * float(j) / float(slices)
        ct, st = math.cos(th), math.sin(th)
        verts.append((ct, st, 1.0)); norms.append((0.0, 0.0, 1.0)); uvs.append((0.5 + 0.5 * ct, 0.5 + 0.5 * st)); tans.append((1.0, 0.0, 0.0, 1.0))
    for j in range(slices):
        faces.append((ct_top, ring_top + j, ring_top + j + 1))
    # Bottom cap (-Z)
    ct_bot = len(verts)
    verts.append((0.0, 0.0, -1.0)); norms.append((0.0, 0.0, -1.0)); uvs.append((0.5, 0.5)); tans.append((1.0, 0.0, 0.0, 1.0))
    ring_bot = len(verts)
    for j in range(slices + 1):
        th = 2.0 * math.pi * float(j) / float(slices)
        ct, st = math.cos(th), math.sin(th)
        verts.append((ct, st, -1.0)); norms.append((0.0, 0.0, -1.0)); uvs.append((0.5 + 0.5 * ct, 0.5 + 0.5 * st)); tans.append((1.0, 0.0, 0.0, 1.0))
    for j in range(slices):
        faces.append((ct_bot, ring_bot + j + 1, ring_bot + j))
    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(norms, dtype=np.float32),
        np.asarray(uvs, dtype=np.float32),
        np.asarray(tans, dtype=np.float32),
        np.asarray(faces, dtype=np.int32),
    )


def _upload_static_mesh_vao(
    pos: np.ndarray, nrm: np.ndarray, uv: np.ndarray, tan: np.ndarray, faces: np.ndarray
) -> tuple[int, list[int], int]:
    vao = int(GL.glGenVertexArrays(1))
    GL.glBindVertexArray(vao)
    bufs = [int(b) for b in GL.glGenBuffers(5)]
    pos_c = np.ascontiguousarray(pos, dtype=np.float32)
    nrm_c = np.ascontiguousarray(nrm, dtype=np.float32)
    uv_c = np.ascontiguousarray(uv, dtype=np.float32)
    tan_c = np.ascontiguousarray(tan, dtype=np.float32)
    f_c = np.ascontiguousarray(faces, dtype=np.int32)

    for loc, buf, arr, comps in (
        (0, bufs[0], pos_c, 3),
        (1, bufs[1], nrm_c, 3),
        (2, bufs[2], uv_c, 2),
        (3, bufs[3], tan_c, 4),
    ):
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, buf)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, arr.nbytes, arr, GL.GL_STATIC_DRAW)
        GL.glEnableVertexAttribArray(loc)
        GL.glVertexAttribPointer(loc, comps, GL.GL_FLOAT, GL.GL_FALSE, 0, ctypes.c_void_p(0))

    GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, bufs[4])
    GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, f_c.nbytes, f_c, GL.GL_STATIC_DRAW)
    GL.glBindVertexArray(0)
    return vao, bufs, int(f_c.size)


# ---------------------------------------------------------------------------
# Fast Torch Quaternion Helpers (for GPU-side per-frame instance updates)
# ---------------------------------------------------------------------------
def _qrot_t(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    t = 2.0 * torch.cross(q[..., :3], v, dim=-1)
    return v + q[..., 3:4] * t + torch.cross(q[..., :3], t, dim=-1)


def _qmul_t(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return torch.stack((
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ), dim=-1)


def _q_from_z_to_vec_t(d: torch.Tensor) -> torch.Tensor:
    """Unit quaternion rotating (0,0,1) -> unit vector d [..., 3]."""
    z = d[..., 2]
    # Standard half-angle formula with anti-parallel fallback
    w = 1.0 + z
    x = -d[..., 1]
    y = d[..., 0]
    anti = w < 1e-5
    q = torch.stack((
        torch.where(anti, torch.ones_like(x), x),
        torch.where(anti, torch.zeros_like(y), y),
        torch.zeros_like(z),
        torch.where(anti, torch.zeros_like(w), w),
    ), dim=-1)
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _mat_to_quat_t(R: torch.Tensor) -> torch.Tensor:
    """Batched [..., 3, 3] rotation matrix -> xyzw quaternion."""
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    tr = m00 + m11 + m22
    s0 = torch.sqrt((tr + 1.0).clamp_min(1e-12)) * 2.0
    q0 = torch.stack(((m21 - m12) / s0, (m02 - m20) / s0, (m10 - m01) / s0, 0.25 * s0), dim=-1)
    s1 = torch.sqrt((1.0 + m00 - m11 - m22).clamp_min(1e-12)) * 2.0
    q1 = torch.stack((0.25 * s1, (m01 + m10) / s1, (m02 + m20) / s1, (m21 - m12) / s1), dim=-1)
    s2 = torch.sqrt((1.0 + m11 - m00 - m22).clamp_min(1e-12)) * 2.0
    q2 = torch.stack(((m01 + m10) / s2, 0.25 * s2, (m12 + m21) / s2, (m02 - m20) / s2), dim=-1)
    s3 = torch.sqrt((1.0 + m22 - m00 - m11).clamp_min(1e-12)) * 2.0
    q3 = torch.stack(((m02 + m20) / s3, (m12 + m21) / s3, 0.25 * s3, (m10 - m01) / s3), dim=-1)
    q = torch.where(
        (tr > 0.0)[..., None], q0,
        torch.where(((m00 > m11) & (m00 > m22))[..., None], q1, torch.where((m11 > m22)[..., None], q2, q3)),
    )
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _quat_to_rot_np(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q / max(float(np.linalg.norm(q)), 1e-12)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float32)


def _qrot_np(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    t = 2.0 * np.cross(q[..., :3], v, axis=-1)
    return v + q[..., 3:4] * t + np.cross(q[..., :3], t, axis=-1)


def _qmul_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack((
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ), axis=-1)


def _q_from_z_to_vec_np(d: np.ndarray) -> np.ndarray:
    z = d[..., 2]
    w = 1.0 + z
    x = -d[..., 1]
    y = d[..., 0]
    anti = w < 1e-5
    q = np.stack((
        np.where(anti, 1.0, x),
        np.where(anti, 0.0, y),
        np.zeros_like(z),
        np.where(anti, 0.0, w),
    ), axis=-1)
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)


def _mat_to_quat_np(R: np.ndarray) -> np.ndarray:
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]
    tr = m00 + m11 + m22
    s0 = np.sqrt(np.maximum(tr + 1.0, 1e-12)) * 2.0
    q0 = np.stack(((m21 - m12) / s0, (m02 - m20) / s0, (m10 - m01) / s0, 0.25 * s0), axis=-1)
    s1 = np.sqrt(np.maximum(1.0 + m00 - m11 - m22, 1e-12)) * 2.0
    q1 = np.stack((0.25 * s1, (m01 + m10) / s1, (m02 + m20) / s1, (m21 - m12) / s1), axis=-1)
    s2 = np.sqrt(np.maximum(1.0 + m11 - m00 - m22, 1e-12)) * 2.0
    q2 = np.stack(((m01 + m10) / s2, 0.25 * s2, (m12 + m21) / s2, (m02 - m20) / s2), axis=-1)
    s3 = np.sqrt(np.maximum(1.0 + m22 - m00 - m11, 1e-12)) * 2.0
    q3 = np.stack(((m02 + m20) / s3, (m12 + m21) / s3, 0.25 * s3, (m10 - m01) / s3), axis=-1)
    q = np.where(
        (tr > 0.0)[..., None], q0,
        np.where(((m00 > m11) & (m00 > m22))[..., None], q1, np.where((m11 > m22)[..., None], q2, q3)),
    )
    return (q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-8)).astype(np.float32, copy=False)


def _align_up(n: int, align: int) -> int:
    return ((n + align - 1) // align) * align


def _pack_inst_rows_np(
    pos: np.ndarray,
    quat: np.ndarray,
    scale: np.ndarray,
    albedo: np.ndarray,
    metallic: np.ndarray,
    roughness: np.ndarray,
    emissive: np.ndarray,
    tex_id: np.ndarray,
    normal_strength: np.ndarray,
    uv_scale: np.ndarray,
    seg_id: np.ndarray,
    alpha: np.ndarray | None = None,
) -> np.ndarray:
    n = int(pos.shape[0])
    arr = np.zeros((n, 24), dtype=np.float32)
    arr[:, 0:3] = pos
    arr[:, 3] = scale[:, 0]
    arr[:, 4:8] = quat
    arr[:, 8] = scale[:, 1]
    arr[:, 9] = scale[:, 2]
    arr[:, 10] = seg_id
    arr[:, 12:15] = albedo
    arr[:, 15] = metallic
    arr[:, 16] = roughness
    arr[:, 17] = emissive
    arr[:, 18] = tex_id
    arr[:, 19] = normal_strength
    arr[:, 20:22] = uv_scale
    arr[:, 22] = 1.0 if alpha is None else alpha
    return arr


# ---------------------------------------------------------------------------
# GlPbrCamera
# ---------------------------------------------------------------------------
class _MeshInstGroup:
    """One unique TriangleMeshAsset shared across static or dynamic instances."""

    __slots__ = (
        'vao', 'mesh_bufs', 'n_indices', 'count', 'is_static',
        'ssbo', 'dyn_offset_bytes', 'dyn_row_start', 'centroid',
    )

    def __init__(self) -> None:
        self.vao = 0
        self.mesh_bufs: list[int] = []
        self.n_indices = 0
        self.count = 0
        self.is_static = True
        self.ssbo: _CudaGlBuffer | None = None
        self.dyn_offset_bytes = 0
        self.dyn_row_start = 0
        self.centroid: np.ndarray | None = None


class GlPbrCamera:
    """Hardware OpenGL 4.6 Core PBR rasterizer with drop-in ``GpuPbrCamera`` API parity."""

    def __init__(
        self,
        cfg: PbrCameraCfg | None = None,
        visuals: Sequence[LinkVisualSpec] = (),
        *,
        object_visuals: Sequence[Any] = (),
        mesh_visuals: Sequence[MeshVisualSpec] = (),
        deformable_mesh: DeformableMeshSpec | None = None,
        particle_visual: ParticleCloudVisualSpec | None = None,
        gaussian_cloud: Any | None = None,
        gs_exclude_floor_seg0: bool = True,
        texture_atlas: TextureAtlas | None = None,
        hdri: HdriEnvMap | None = None,
        world: ComposableSDFWorld | None = None,
        mesh: Any | None = None,
        batch: int = 1,
        device: str | torch.device = 'cuda',
        obj_seg_id_base: int = 1000,
        msaa_samples: int | None = None,
        shadow_map_size: int | None = None,
        sample_shading: bool = False,
        shadow_focus_stride: int = 1,
    ) -> None:
        if not is_gl_pbr_available():
            raise RuntimeError('OpenGL 4.3+ Core context (glfw + PyOpenGL) required for GlPbrCamera')
        self._ctx = _get_gl_context()

        self.cfg = cfg if cfg is not None else PbrCameraCfg()
        cfg = self.cfg
        if cfg.convention not in ('robotics', 'opencv', 'opengl'):
            raise ValueError(f'unsupported camera convention {cfg.convention!r}')
        self.device = torch.device(device)
        if self.device.type != 'cuda' and torch.cuda.is_available():
            self.device = torch.device('cuda')
        self.batch = int(batch)
        self.height = int(cfg.height)
        self.width = int(cfg.width)
        self.world = world
        self.mesh = mesh
        self.visuals: list[LinkVisualSpec] = list(visuals)
        self.object_visuals = build_object_visuals(object_visuals, seg_id_base=int(obj_seg_id_base))
        self.mesh_visuals: list[MeshVisualSpec] = list(mesh_visuals)
        self.deformable_mesh: DeformableMeshSpec | None = deformable_mesh
        self.particle_visual: ParticleCloudVisualSpec | None = particle_visual
        self.gaussian_cloud = gaussian_cloud
        self.gs_exclude_floor_seg0 = bool(gs_exclude_floor_seg0)
        self.texture_atlas = texture_atlas
        self.hdri = hdri
        self.n_mesh_inst = len(self.mesh_visuals)
        px_count = self.width * self.height
        if shadow_map_size is None:
            self.shadow_size = 2048
        else:
            self.shadow_size = max(512, int(shadow_map_size))
        if msaa_samples is None:
            auto_msaa = 4 if px_count <= 1920 * 1080 else (2 if px_count < 3840 * 2160 else 1)
            want_msaa = auto_msaa if int(cfg.supersample) >= 2 else 1
        else:
            want_msaa = int(msaa_samples) if int(cfg.supersample) >= 2 else 1
        self.msaa_samples = max(1, min(want_msaa, self._ctx.max_msaa))
        self._sample_shading = bool(sample_shading)
        self._shadow_focus_stride = max(1, int(shadow_focus_stride))
        self._shadow_focus_frame = 0
        self._cached_focus: np.ndarray | None = None
        self._cached_half_ext_raw: float | None = None
        self._closed = False
        self._owned_vaos: list[int] = []
        self._owned_bufs: list[int] = []
        self._owned_texs: list[int] = []
        self._owned_fbos: list[int] = []
        self._owned_progs: list[int] = []
        self._cuda_gl_bufs: list[_CudaGlBuffer] = []

        # Intrinsics (matching GpuPbrCamera line 3131)
        fy = 0.5 * self.height / math.tan(0.5 * math.radians(cfg.fov_y_deg))
        self.fy = fy
        self.fx = fy
        self.cx = 0.5 * self.width
        self.cy = 0.5 * self.height

        # Output tensors (identical contract to GpuPbrCamera)
        B, H, W = self.batch, self.height, self.width
        dev = self.device
        self.rgb = torch.zeros((B, H, W, 3), device=dev, dtype=torch.float32)
        self.depth = torch.full((B, H, W), float(cfg.max_depth), device=dev, dtype=torch.float32)
        self.normals = torch.zeros((B, H, W, 3), device=dev, dtype=torch.float32)
        self.seg_id = torch.full((B, H, W), -1, device=dev, dtype=torch.int32)
        self.result = PbrRenderResult(self.rgb, self.depth, self.normals, self.seg_id)
        self._env_vec = cfg.env_vector()

        # Pre-allocated clear arrays (zero per-frame allocations)
        self._clr_zero = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self._clr_rt3 = np.array([0.0, 0.0, 0.0, float(cfg.max_depth)], dtype=np.float32)
        self._clr_seg = np.array([-1, 0, 0, 0], dtype=np.int32)
        self._zero_i32 = np.array([0], dtype=np.int32)

        # Scratch host buffers for fast uint8 MP4 export
        self._rgb_u8_np = np.empty((H, W, 3), dtype=np.uint8)
        self._rgba_f32_cuda = torch.empty((H, W, 4), device=dev, dtype=torch.float32)
        self._nrm_dep_cuda = torch.empty((H, W, 4), device=dev, dtype=torch.float32)
        self._seg_cuda = torch.empty((H, W), device=dev, dtype=torch.int32)
        self._nv12_capable = (W % 4 == 0) and (H % 2 == 0)
        self._nv12_cuda: torch.Tensor | None = (
            torch.empty((B, H * 3 // 2, W), device=dev, dtype=torch.uint8) if self._nv12_capable else None
        )
        self._last_readback = 'none'
        self._ssbo_nv12: _CudaGlBuffer | None = None
        self._z_up_gpu = torch.tensor([0.0, 0.0, 1.0], device=dev, dtype=torch.float32)
        self._x_up_gpu = torch.tensor([1.0, 0.0, 0.0], device=dev, dtype=torch.float32)
        self._fbo_hdr = 0
        self._tex_hdr = 0
        self._prog_hdr_shade = 0
        self._prog_hdr_tonemap = 0
        self._u_hdr_shade: dict[str, int] = {}
        self._u_hdr_tm: dict[str, int] = {}

        # Compile GLSL shaders
        self._compile_programs()

        # Create framebuffers & PBOs
        self._create_framebuffers()
        self._create_readback_pbos()

        # Fullscreen quad VAO (vertex-less)
        self._quad_vao = int(GL.glGenVertexArrays(1))
        self._owned_vaos.append(self._quad_vao)

        # Upload TextureAtlas & HDRI textures
        self._init_textures()

        # Build unit primitive templates & Link/Object visual tables
        self._ssbo_align = max(256, int(GL.glGetIntegerv(GL.GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT)))
        self._init_unit_templates()
        self._init_link_and_object_visuals(obj_seg_id_base)

        # Build instanced MeshVisualSpec groups (ZERO BVH builds!)
        self._mesh_groups: list[_MeshInstGroup] = []
        self._trans_mesh_groups: list[_MeshInstGroup] = []
        self._mesh_needs_body = False
        self._mesh_needs_obj = False
        self._mesh_max_body_idx = -1
        self._mesh_max_obj_idx = -1
        self._init_mesh_groups(obj_seg_id_base)
        if self._trans_mesh_groups:
            self._init_hdr_glass_pipeline()

        # Optional static GpuTriangleBVH mesh
        self._static_bvh_group: _MeshInstGroup | None = None
        if self.mesh is not None and hasattr(self.mesh, 'tris_gpu'):
            self._init_static_bvh_mesh(self.mesh)

        # Optional SDF World ground plane + box/sphere obstacles
        self._init_sdf_world()

        # Optional DeformableMeshSpec (compute-shader normals + zero-copy VBOs)
        self._def_uvs: torch.Tensor | None = None
        self.has_deform = False
        self._def_F = 0
        self._def_V = 0
        self._def_vao = 0
        self._def_pos_buf: _CudaGlBuffer | None = None
        self._def_uv_buf: _CudaGlBuffer | None = None
        self._def_nrm_buf = 0
        self._def_nrm_int_buf = 0
        self._def_face_buf = 0
        if self.deformable_mesh is not None:
            self._init_deformable_mesh(self.deformable_mesh)

        # Optional ParticleCloudVisualSpec (ray-sphere impostors)
        self.has_particles = False
        self._pt_max = 0
        self._pt_vao = 0
        self._pt_pos_buf: _CudaGlBuffer | None = None
        if self.particle_visual is not None:
            self._init_particles(self.particle_visual)

        # Optional 3DGS compositor
        self._gs_renderer: Any | None = None
        if self.gaussian_cloud is not None:
            from flexgraph.render.gaussian_splat_gpu import GaussianSplatCfg, GpuGaussianSplatRenderer
            gs_cfg = GaussianSplatCfg(
                width=self.width, height=self.height, fov_y_deg=float(cfg.fov_y_deg),
                min_depth=float(cfg.min_depth), max_depth=float(cfg.max_depth), convention=str(cfg.convention),
            )
            self._gs_renderer = GpuGaussianSplatRenderer(self.gaussian_cloud, gs_cfg, batch=self.batch, device=dev)

        # Cache uniform locations once (zero per-frame string lookups)
        self._cache_uniforms()

        # Static focus fallback + shadow half-extent hysteresis (prevents per-frame frustum breathing)
        self._last_focus = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self._shadow_half_ext: float | None = None

        # Single explicit GL error check at the end of init (no per-call overhead)
        err = int(GL.glGetError())
        assert err == 0, f'GL init error {err}'

    # ------------------------------------------------------------------
    # Init Helpers
    # ------------------------------------------------------------------
    def _compile_programs(self) -> None:
        self._prog_accum_nrm = _link_program([_compile_shader(_CS_ACCUM_NRM, GL.GL_COMPUTE_SHADER, 'cs_accum_nrm')], 'cs_accum_nrm')
        self._prog_norm_nrm = _link_program([_compile_shader(_CS_NORM_NRM, GL.GL_COMPUTE_SHADER, 'cs_norm_nrm')], 'cs_norm_nrm')
        self._prog_nv12 = _link_program([_compile_shader(_CS_NV12, GL.GL_COMPUTE_SHADER, 'cs_nv12')], 'cs_nv12')
        self._prog_sh_inst = _link_program([
            _compile_shader(_VS_SHADOW_INST, GL.GL_VERTEX_SHADER, 'vs_sh_inst'),
            _compile_shader(_FS_SHADOW_EMPTY, GL.GL_FRAGMENT_SHADER, 'fs_sh_empty'),
        ], 'sh_inst')
        self._prog_sh_def = _link_program([
            _compile_shader(_VS_SHADOW_DEFORM, GL.GL_VERTEX_SHADER, 'vs_sh_def'),
            _compile_shader(_FS_SHADOW_EMPTY, GL.GL_FRAGMENT_SHADER, 'fs_sh_empty'),
        ], 'sh_def')
        self._prog_sh_pt = _link_program([
            _compile_shader(_VS_SHADOW_PARTICLE, GL.GL_VERTEX_SHADER, 'vs_sh_pt'),
            _compile_shader(_FS_SHADOW_PARTICLE, GL.GL_FRAGMENT_SHADER, 'fs_sh_pt'),
        ], 'sh_pt')
        self._prog_inst = _link_program([
            _compile_shader(_VS_INST, GL.GL_VERTEX_SHADER, 'vs_inst'),
            _compile_shader(_FS_INST, GL.GL_FRAGMENT_SHADER, 'fs_inst'),
        ], 'inst')
        self._prog_inst_trans = _link_program([
            _compile_shader(_VS_INST, GL.GL_VERTEX_SHADER, 'vs_inst_trans'),
            _compile_shader(_FS_INST_TRANS, GL.GL_FRAGMENT_SHADER, 'fs_inst_trans'),
        ], 'inst_trans')
        self._prog_def = _link_program([
            _compile_shader(_VS_DEFORM, GL.GL_VERTEX_SHADER, 'vs_def'),
            _compile_shader(_FS_DEFORM, GL.GL_FRAGMENT_SHADER, 'fs_def'),
        ], 'def')
        self._prog_pt = _link_program([
            _compile_shader(_VS_PARTICLE, GL.GL_VERTEX_SHADER, 'vs_pt'),
            _compile_shader(_FS_PARTICLE, GL.GL_FRAGMENT_SHADER, 'fs_pt'),
        ], 'pt')
        self._prog_terrain = _link_program([
            _compile_shader(_VS_TERRAIN, GL.GL_VERTEX_SHADER, 'vs_terrain'),
            _compile_shader(_FS_TERRAIN, GL.GL_FRAGMENT_SHADER, 'fs_terrain'),
        ], 'terrain')
        self._prog_ssao = _link_program([
            _compile_shader(_VS_QUAD, GL.GL_VERTEX_SHADER, 'vs_quad_ssao'),
            _compile_shader(_FS_SSAO, GL.GL_FRAGMENT_SHADER, 'fs_ssao'),
        ], 'ssao')
        self._prog_ao_blur = _link_program([
            _compile_shader(_VS_QUAD, GL.GL_VERTEX_SHADER, 'vs_quad_aoblur'),
            _compile_shader(_FS_AO_BLUR, GL.GL_FRAGMENT_SHADER, 'fs_ao_blur'),
        ], 'ao_blur')
        self._prog_comp = _link_program([
            _compile_shader(_VS_QUAD, GL.GL_VERTEX_SHADER, 'vs_quad_comp'),
            _compile_shader(_FS_COMPOSITE, GL.GL_FRAGMENT_SHADER, 'fs_comp'),
        ], 'comp')
        self._owned_progs.extend([
            self._prog_accum_nrm, self._prog_norm_nrm, self._prog_nv12,
            self._prog_sh_inst, self._prog_sh_def, self._prog_sh_pt,
            self._prog_inst, self._prog_inst_trans, self._prog_def, self._prog_pt, self._prog_terrain,
            self._prog_ssao, self._prog_ao_blur, self._prog_comp,
        ])

    def _make_tex2d(self, w: int, h: int, internal: int, filt: int = GL.GL_NEAREST) -> int:
        tid = int(GL.glGenTextures(1))
        self._owned_texs.append(tid)
        GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
        GL.glTexStorage2D(GL.GL_TEXTURE_2D, 1, internal, w, h)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, filt)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, filt)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        return tid

    def _make_ms_rbo(self, w: int, h: int, internal: int, samples: int) -> int:
        rid = int(GL.glGenRenderbuffers(1))
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, rid)
        GL.glRenderbufferStorageMultisample(GL.GL_RENDERBUFFER, samples, internal, w, h)
        return rid

    def _create_framebuffers(self) -> None:
        W, H, S = self.width, self.height, self.msaa_samples

        # 1. Shadow map FBO (2048^2 depth with hardware PCF comparison)
        self._tex_shadow = int(GL.glGenTextures(1))
        self._owned_texs.append(self._tex_shadow)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_shadow)
        GL.glTexStorage2D(GL.GL_TEXTURE_2D, 1, GL.GL_DEPTH_COMPONENT32F, self.shadow_size, self.shadow_size)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_COMPARE_MODE, GL.GL_COMPARE_REF_TO_TEXTURE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_COMPARE_FUNC, GL.GL_LEQUAL)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_BORDER)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_BORDER)
        GL.glTexParameterfv(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_BORDER_COLOR, np.array([1, 1, 1, 1], dtype=np.float32))
        self._fbo_shadow = int(GL.glGenFramebuffers(1))
        self._owned_fbos.append(self._fbo_shadow)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo_shadow)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_TEXTURE_2D, self._tex_shadow, 0)
        GL.glDrawBuffer(GL.GL_NONE)
        GL.glReadBuffer(GL.GL_NONE)
        assert GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) == GL.GL_FRAMEBUFFER_COMPLETE

        # 2. Resolved MRT FBO (also used directly if msaa == 1)
        self._tex_rt0 = self._make_tex2d(W, H, GL.GL_RGBA16F, GL.GL_NEAREST)
        self._tex_rt1 = self._make_tex2d(W, H, GL.GL_RGBA16F, GL.GL_NEAREST)
        self._tex_rt2 = self._make_tex2d(W, H, GL.GL_RGBA16F, GL.GL_NEAREST)
        self._tex_rt3 = self._make_tex2d(W, H, GL.GL_RGBA32F, GL.GL_NEAREST)
        self._tex_rt4 = self._make_tex2d(W, H, GL.GL_R32I, GL.GL_NEAREST)
        self._tex_depth = self._make_tex2d(W, H, GL.GL_DEPTH_COMPONENT32F, GL.GL_NEAREST)

        self._fbo_res = int(GL.glGenFramebuffers(1))
        self._owned_fbos.append(self._fbo_res)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo_res)
        for i, tex in enumerate((self._tex_rt0, self._tex_rt1, self._tex_rt2, self._tex_rt3, self._tex_rt4)):
            GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0 + i, GL.GL_TEXTURE_2D, tex, 0)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_TEXTURE_2D, self._tex_depth, 0)
        GL.glDrawBuffers(5, [GL.GL_COLOR_ATTACHMENT0 + i for i in range(5)])
        assert GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) == GL.GL_FRAMEBUFFER_COMPLETE

        # 3. MSAA Geometry FBO
        self._ms_rbos: list[int] = []
        if S > 1:
            self._fbo_ms = int(GL.glGenFramebuffers(1))
            self._owned_fbos.append(self._fbo_ms)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo_ms)
            fmts = (GL.GL_RGBA16F, GL.GL_RGBA16F, GL.GL_RGBA16F, GL.GL_RGBA32F, GL.GL_R32I)
            for i, fmt in enumerate(fmts):
                rbo = self._make_ms_rbo(W, H, fmt, S)
                self._ms_rbos.append(rbo)
                GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0 + i, GL.GL_RENDERBUFFER, rbo)
            drbo = self._make_ms_rbo(W, H, GL.GL_DEPTH_COMPONENT32F, S)
            self._ms_rbos.append(drbo)
            GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_RENDERBUFFER, drbo)
            GL.glDrawBuffers(5, [GL.GL_COLOR_ATTACHMENT0 + i for i in range(5)])
            assert GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) == GL.GL_FRAMEBUFFER_COMPLETE
        else:
            self._fbo_ms = self._fbo_res

        # 4. SSAO + Blur FBOs (half-res >= 1080p for 4x faster AO while full-res SSCS keeps sub-mm contact sharp)
        self._ao_w = W // 2 if (W * H >= 1920 * 1080) else W
        self._ao_h = H // 2 if (W * H >= 1920 * 1080) else H
        self._tex_ao_raw = self._make_tex2d(self._ao_w, self._ao_h, GL.GL_R16F, GL.GL_LINEAR)
        self._fbo_ao_raw = int(GL.glGenFramebuffers(1))
        self._owned_fbos.append(self._fbo_ao_raw)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo_ao_raw)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self._tex_ao_raw, 0)
        assert GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) == GL.GL_FRAMEBUFFER_COMPLETE

        self._tex_ao = self._make_tex2d(self._ao_w, self._ao_h, GL.GL_R16F, GL.GL_LINEAR)
        self._fbo_ao = int(GL.glGenFramebuffers(1))
        self._owned_fbos.append(self._fbo_ao)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo_ao)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self._tex_ao, 0)
        assert GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) == GL.GL_FRAMEBUFFER_COMPLETE

        # 5. Final Composite FBO (Y-flipped outputs matching GpuPbrCamera layout)
        self._tex_out_f32 = self._make_tex2d(W, H, GL.GL_RGBA32F, GL.GL_NEAREST)
        self._tex_out_u8 = self._make_tex2d(W, H, GL.GL_RGBA8, GL.GL_NEAREST)
        self._tex_out_nd = self._make_tex2d(W, H, GL.GL_RGBA32F, GL.GL_NEAREST)
        self._tex_out_seg = self._make_tex2d(W, H, GL.GL_R32I, GL.GL_NEAREST)
        self._fbo_comp = int(GL.glGenFramebuffers(1))
        self._owned_fbos.append(self._fbo_comp)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo_comp)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self._tex_out_f32, 0)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT1, GL.GL_TEXTURE_2D, self._tex_out_u8, 0)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT2, GL.GL_TEXTURE_2D, self._tex_out_nd, 0)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT3, GL.GL_TEXTURE_2D, self._tex_out_seg, 0)
        GL.glDrawBuffers(4, [GL.GL_COLOR_ATTACHMENT0 + i for i in range(4)])
        assert GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) == GL.GL_FRAMEBUFFER_COMPLETE

        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)

    def _create_readback_pbos(self) -> None:
        W, H = self.width, self.height
        # Lazy-allocate float/int readback PBOs on first 'rgb'/'full' request (saves ~300 MB VRAM at 4K video!)
        self._pbo_f32: _CudaGlBuffer | None = None
        self._pbo_nd: _CudaGlBuffer | None = None
        self._pbo_seg: _CudaGlBuffer | None = None
        if self._nv12_capable:
            self._ssbo_nv12 = _CudaGlBuffer(GL.GL_SHADER_STORAGE_BUFFER, (H * 3 // 2) * W, GL.GL_DYNAMIC_DRAW)
            self._cuda_gl_bufs.append(self._ssbo_nv12)

    def _ensure_readback_pbos(self, need_aux: bool) -> None:
        W, H = self.width, self.height
        if self._pbo_f32 is None:
            self._pbo_f32 = _CudaGlBuffer(GL.GL_PIXEL_PACK_BUFFER, W * H * 16, GL.GL_STREAM_READ)
            self._cuda_gl_bufs.append(self._pbo_f32)
        if need_aux:
            if self._pbo_nd is None:
                self._pbo_nd = _CudaGlBuffer(GL.GL_PIXEL_PACK_BUFFER, W * H * 16, GL.GL_STREAM_READ)
                self._cuda_gl_bufs.append(self._pbo_nd)
            if self._pbo_seg is None:
                self._pbo_seg = _CudaGlBuffer(GL.GL_PIXEL_PACK_BUFFER, W * H * 4, GL.GL_STREAM_READ)
                self._cuda_gl_bufs.append(self._pbo_seg)

    def _init_textures(self) -> None:
        GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
        # TextureAtlas -> 2 GL_TEXTURE_2D_ARRAY with GL_TEXTURE_MAX_LEVEL = 2 (ZERO band bleed!)
        if self.texture_atlas is not None and len(self.texture_atlas) > 0:
            n = len(self.texture_atlas)
            t = int(self.texture_atlas.tex_size)
            ar_np = np.empty((n, t, t, 4), dtype=np.float32)
            nm_np = np.empty((n, t, t, 4), dtype=np.float32)
            for i, tex in enumerate(self.texture_atlas._textures):
                ar_np[i, :, :, 0:3] = tex.albedo
                ar_np[i, :, :, 3] = tex.roughness
                nm_np[i, :, :, 0:3] = tex.normal
                nm_np[i, :, :, 3] = tex.metallic
            self.n_textures = n
            self.tex_size = t
            mip_max = min(4, max(0, int(math.floor(math.log2(max(t, 1))))))
            self._tex_ar = self._upload_tex_array(ar_np, max_level=mip_max)
            self._tex_nm = self._upload_tex_array(nm_np, max_level=mip_max)
        else:
            self.n_textures = 0
            self.tex_size = 0
            dummy_ar = np.ones((1, 1, 1, 4), dtype=np.float32)
            dummy_nm = np.array([[[[0.0, 0.0, 1.0, 0.0]]]], dtype=np.float32)
            self._tex_ar = self._upload_tex_array(dummy_ar, max_level=0)
            self._tex_nm = self._upload_tex_array(dummy_nm, max_level=0)

        # HDRI environment map
        if self.hdri is not None:
            self.has_hdri = True
            hw, hh = self.hdri.width, self.hdri.height
            mips4 = np.ones((3, hh, hw, 4), dtype=np.float32)
            mips4[..., :3] = self.hdri.env_mips
            self._tex_hdri_spec = self._upload_hdri_array(mips4)

            iw, ih = self.hdri.irr_width, self.hdri.irr_height
            irr4 = np.ones((ih, iw, 4), dtype=np.float32)
            irr4[..., :3] = self.hdri.irradiance
            self._tex_hdri_irr = self._upload_hdri_2d(irr4)
        else:
            self.has_hdri = False
            self._tex_hdri_spec = self._upload_hdri_array(np.zeros((3, 2, 2, 4), dtype=np.float32))
            self._tex_hdri_irr = self._upload_hdri_2d(np.zeros((2, 2, 4), dtype=np.float32))

    def _upload_tex_array(self, data: np.ndarray, *, max_level: int = 2) -> int:
        n, h, w, _ = data.shape
        tid = int(GL.glGenTextures(1))
        self._owned_texs.append(tid)
        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, tid)
        GL.glTexImage3D(GL.GL_TEXTURE_2D_ARRAY, 0, GL.GL_RGBA32F, w, h, n, 0, GL.GL_RGBA, GL.GL_FLOAT, data)
        GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_BASE_LEVEL, 0)
        GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_MAX_LEVEL, max_level)
        if max_level > 0:
            GL.glGenerateMipmap(GL.GL_TEXTURE_2D_ARRAY)
            GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
        else:
            GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_WRAP_S, GL.GL_REPEAT)
        GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_WRAP_T, GL.GL_REPEAT)
        if self._ctx.max_aniso > 1.0:
            GL.glTexParameterf(GL.GL_TEXTURE_2D_ARRAY, _GL_TEXTURE_MAX_ANISOTROPY_EXT, min(16.0, self._ctx.max_aniso))
        return tid

    def _upload_hdri_array(self, data: np.ndarray) -> int:
        n, h, w, _ = data.shape
        tid = int(GL.glGenTextures(1))
        self._owned_texs.append(tid)
        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, tid)
        GL.glTexImage3D(GL.GL_TEXTURE_2D_ARRAY, 0, GL.GL_RGBA16F, w, h, n, 0, GL.GL_RGBA, GL.GL_FLOAT, data)
        GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_WRAP_S, GL.GL_REPEAT)
        GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        return tid

    def _upload_hdri_2d(self, data: np.ndarray) -> int:
        h, w, _ = data.shape
        tid = int(GL.glGenTextures(1))
        self._owned_texs.append(tid)
        GL.glBindTexture(GL.GL_TEXTURE_2D, tid)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA16F, w, h, 0, GL.GL_RGBA, GL.GL_FLOAT, data)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_REPEAT)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        return tid

    def _init_unit_templates(self) -> None:
        self._tpl_sphere = _upload_static_mesh_vao(*_make_unit_sphere(14, 22))
        self._tpl_box = _upload_static_mesh_vao(*_make_unit_box())
        self._tpl_cyl = _upload_static_mesh_vao(*_make_unit_cylinder(24))
        for vao, bufs, _ in (self._tpl_sphere, self._tpl_box, self._tpl_cyl):
            self._owned_vaos.append(vao)
            self._owned_bufs.extend(bufs)

    def _init_link_and_object_visuals(self, obj_seg_id_base: int) -> None:
        ps_np = _expand_visuals(self.visuals)
        obj_links = [ov.to_link_visual(seg_id_base=int(obj_seg_id_base)) for ov in self.object_visuals]
        ops_np = _expand_visuals(obj_links)
        self.n_prims = int(ps_np.shape[0])
        self.n_obj_prims = int(ops_np.shape[0])
        self.max_node_index = int(max(ps_np[:, 1].max(), ps_np[:, 2].max())) if self.n_prims else -1
        self.max_object_index = int(ops_np[:, 1].max()) if self.n_obj_prims else -1

        def _preindex(arr: np.ndarray | None) -> tuple[np.ndarray, ...] | None:
            if arr is None or arr.shape[0] == 0:
                return None
            t = arr[:, 0].astype(np.int64)
            return tuple(np.nonzero(t == k)[0] for k in range(5))

        self._ps_np: np.ndarray | None = np.ascontiguousarray(ps_np, dtype=np.float32) if self.n_prims else None
        self._ops_np: np.ndarray | None = np.ascontiguousarray(ops_np, dtype=np.float32) if self.n_obj_prims else None
        self._ps_idx = _preindex(self._ps_np)
        self._ops_idx = _preindex(self._ops_np)

        # Single shared GL_DYNAMIC_DRAW SSBO (CUDA-GL interop zero-copy!) with offset-aligned slices for sphere/box/cyl
        dev = self.device
        max_s = max(self.n_prims + self.n_obj_prims, 1) * 3
        row_bytes = 96
        slice_lcm = math.lcm(self._ssbo_align, row_bytes)
        slice_bytes = _align_up(max_s * row_bytes, slice_lcm)
        assert slice_bytes % row_bytes == 0 and slice_bytes % self._ssbo_align == 0
        self._prim_slice_bytes = slice_bytes
        self._prim_slice_rows = slice_bytes // row_bytes
        self._prim_offsets = {'sphere': 0, 'box': slice_bytes, 'cyl': 2 * slice_bytes}
        self._prim_row_offs = {'sphere': 0, 'box': self._prim_slice_rows, 'cyl': 2 * self._prim_slice_rows}
        self._prim_ssbo = _CudaGlBuffer(GL.GL_SHADER_STORAGE_BUFFER, 3 * slice_bytes, GL.GL_DYNAMIC_DRAW)
        self._cuda_gl_bufs.append(self._prim_ssbo)
        self._prim_ssbo_id = self._prim_ssbo.buf_id
        self._prim_stage_np: dict[str, np.ndarray] = {
            k: np.zeros((self._prim_slice_rows, 24), dtype=np.float32) for k in ('sphere', 'box', 'cyl')
        }
        self._prim_stage_gpu: torch.Tensor = torch.zeros((3 * self._prim_slice_rows, 24), device=dev, dtype=torch.float32)
        self._ps_gpu: torch.Tensor | None = torch.from_numpy(self._ps_np).to(dev) if self._ps_np is not None else None
        self._ops_gpu: torch.Tensor | None = torch.from_numpy(self._ops_np).to(dev) if self._ops_np is not None else None
        self._ps_idx_gpu: tuple[torch.Tensor, ...] | None = (
            tuple(torch.from_numpy(idx).to(dev, dtype=torch.long) for idx in self._ps_idx)
            if self._ps_idx is not None else None
        )
        self._ops_idx_gpu: tuple[torch.Tensor, ...] | None = (
            tuple(torch.from_numpy(idx).to(dev, dtype=torch.long) for idx in self._ops_idx)
            if self._ops_idx is not None else None
        )
        self._ps_ia_gpu: torch.Tensor | None = (
            self._ps_gpu[:, 1].to(torch.long) if self._ps_gpu is not None else None
        )
        self._ops_ia_gpu: torch.Tensor | None = (
            self._ops_gpu[:, 1].to(torch.long) if self._ops_gpu is not None else None
        )

    def _init_mesh_groups(self, obj_seg_id_base: int) -> None:
        self._dyn_mesh_ssbo: _CudaGlBuffer | None = None
        self._dyn_mesh_ssbo_id = 0
        self._dyn_mesh_packed: np.ndarray | None = None
        self._dyn_mesh_okind: np.ndarray | None = None
        self._dyn_mesh_oid: np.ndarray | None = None
        self._dyn_mesh_lpos: np.ndarray | None = None
        self._dyn_mesh_lquat: np.ndarray | None = None
        self._dyn_mesh_row_idx: np.ndarray | None = None
        self._dyn_mesh_packed_gpu: torch.Tensor | None = None
        self._dyn_mesh_okind_gpu: torch.Tensor | None = None
        self._dyn_mesh_oid_gpu: torch.Tensor | None = None
        self._dyn_mesh_lpos_gpu: torch.Tensor | None = None
        self._dyn_mesh_lquat_gpu: torch.Tensor | None = None
        self._dyn_mesh_row_idx_gpu: torch.Tensor | None = None
        self._dyn_mesh_all_body = False
        self._dyn_mesh_all_obj = False
        if not self.mesh_visuals:
            return
        kind_map = {'body': 0, 'object': 1, 'static': 2}
        grouped: dict[int, tuple[TriangleMeshAsset, list[MeshVisualSpec]]] = {}
        for mv in self.mesh_visuals:
            kc = kind_map.get(mv.owner_kind)
            if kc is None:
                raise ValueError(f'Invalid owner_kind {mv.owner_kind!r}')
            if kc == 0:
                self._mesh_needs_body = True
                self._mesh_max_body_idx = max(self._mesh_max_body_idx, int(mv.owner_id))
            elif kc == 1:
                self._mesh_needs_obj = True
                self._mesh_max_obj_idx = max(self._mesh_max_obj_idx, int(mv.owner_id))
            muid = mv.mesh.uid
            if muid not in grouped:
                grouped[muid] = (mv.mesh, [])
            grouped[muid][1].append(mv)

        dyn_packed_list: list[np.ndarray] = []
        dyn_okind_list: list[np.ndarray] = []
        dyn_oid_list: list[np.ndarray] = []
        dyn_lpos_list: list[np.ndarray] = []
        dyn_lquat_list: list[np.ndarray] = []
        dyn_row_idx_list: list[np.ndarray] = []
        dyn_byte_cursor = 0
        slice_lcm = math.lcm(self._ssbo_align, 96)

        for mesh_asset, items in grouped.values():
            v_tan = _compute_vertex_tangents_from_faces(mesh_asset.vertices, mesh_asset.faces, mesh_asset.tangents)
            vao, bufs, n_idx = _upload_static_mesh_vao(
                mesh_asset.vertices, mesh_asset.normals, mesh_asset.uvs, v_tan, mesh_asset.faces
            )
            self._owned_vaos.append(vao)
            self._owned_bufs.extend(bufs)

            # Split into (static/dynamic) x (opaque/transparent)
            buckets = (
                (True, False, [mv for mv in items if mv.owner_kind == 'static' and float(getattr(mv.material, 'alpha', 1.0)) >= 0.999]),
                (True, True,  [mv for mv in items if mv.owner_kind == 'static' and float(getattr(mv.material, 'alpha', 1.0)) < 0.999]),
                (False, False, [mv for mv in items if mv.owner_kind != 'static' and float(getattr(mv.material, 'alpha', 1.0)) >= 0.999]),
                (False, True,  [mv for mv in items if mv.owner_kind != 'static' and float(getattr(mv.material, 'alpha', 1.0)) < 0.999]),
            )

            for is_stat, is_trans, sub_items in buckets:
                if not sub_items:
                    continue
                k = len(sub_items)
                pos = np.asarray([mv.local_pos for mv in sub_items], dtype=np.float32)
                quat = np.asarray([mv.local_quat for mv in sub_items], dtype=np.float32)
                qn = np.linalg.norm(quat, axis=-1, keepdims=True)
                quat = quat / np.maximum(qn, 1e-8)
                scale = np.maximum(np.abs(np.asarray([mv.scale for mv in sub_items], dtype=np.float32)), 1e-5)
                alb = np.asarray([mv.material.albedo for mv in sub_items], dtype=np.float32)
                met = np.asarray([mv.material.metallic for mv in sub_items], dtype=np.float32)
                rgh = np.asarray([mv.material.roughness for mv in sub_items], dtype=np.float32)
                em = np.asarray([mv.material.emissive for mv in sub_items], dtype=np.float32)
                tid = np.asarray([mv.material.tex_id for mv in sub_items], dtype=np.float32)
                ns = np.asarray([mv.material.normal_strength for mv in sub_items], dtype=np.float32)
                uvs = np.asarray([mv.material.uv_scale for mv in sub_items], dtype=np.float32)
                alphas = np.asarray([float(getattr(mv.material, 'alpha', 1.0)) for mv in sub_items], dtype=np.float32)
                segs = np.asarray([
                    int(mv.seg_id) if mv.seg_id is not None else (
                        int(mv.owner_id) + 1 if mv.owner_kind == 'body' else (
                            int(obj_seg_id_base) + int(mv.owner_id) if mv.owner_kind == 'object' else 0
                        )
                    )
                    for mv in sub_items
                ], dtype=np.float32)
                packed = _pack_inst_rows_np(pos, quat, scale, alb, met, rgh, em, tid, ns, uvs, segs, alpha=alphas)

                grp = _MeshInstGroup()
                grp.vao = vao
                grp.mesh_bufs = bufs
                grp.n_indices = n_idx
                grp.count = k
                grp.is_static = is_stat
                if is_stat:
                    ssbo = _CudaGlBuffer(GL.GL_SHADER_STORAGE_BUFFER, packed.nbytes, GL.GL_STATIC_DRAW)
                    GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, ssbo.buf_id)
                    GL.glBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, packed.nbytes, packed)
                    GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
                    grp.ssbo = ssbo
                    grp.centroid = pos.mean(axis=0).astype(np.float32)
                    self._cuda_gl_bufs.append(ssbo)
                else:
                    row_start = dyn_byte_cursor // 96
                    grp.dyn_offset_bytes = dyn_byte_cursor
                    grp.dyn_row_start = row_start
                    pad_bytes = _align_up(k * 96, slice_lcm)
                    pad_rows = pad_bytes // 96
                    padded = np.zeros((pad_rows, 24), dtype=np.float32)
                    padded[:k] = packed
                    dyn_packed_list.append(padded)
                    dyn_okind_list.append(np.array([0 if mv.owner_kind == 'body' else 1 for mv in sub_items], dtype=np.int64))
                    dyn_oid_list.append(np.array([int(mv.owner_id) for mv in sub_items], dtype=np.int64))
                    dyn_lpos_list.append(pos)
                    dyn_lquat_list.append(quat)
                    dyn_row_idx_list.append(np.arange(row_start, row_start + k, dtype=np.int64))
                    dyn_byte_cursor += pad_bytes
                if is_trans:
                    self._trans_mesh_groups.append(grp)
                else:
                    self._mesh_groups.append(grp)

        if dyn_packed_list:
            dev = self.device
            self._dyn_mesh_packed = np.ascontiguousarray(np.concatenate(dyn_packed_list, axis=0), dtype=np.float32)
            self._dyn_mesh_okind = np.concatenate(dyn_okind_list, axis=0)
            self._dyn_mesh_oid = np.concatenate(dyn_oid_list, axis=0)
            self._dyn_mesh_lpos = np.ascontiguousarray(np.concatenate(dyn_lpos_list, axis=0), dtype=np.float32)
            self._dyn_mesh_lquat = np.ascontiguousarray(np.concatenate(dyn_lquat_list, axis=0), dtype=np.float32)
            self._dyn_mesh_row_idx = np.concatenate(dyn_row_idx_list, axis=0)
            self._dyn_mesh_all_body = bool(np.all(self._dyn_mesh_okind == 0))
            self._dyn_mesh_all_obj = bool(np.all(self._dyn_mesh_okind == 1))
            self._dyn_mesh_packed_gpu = torch.from_numpy(self._dyn_mesh_packed).to(dev)
            self._dyn_mesh_okind_gpu = torch.from_numpy(self._dyn_mesh_okind).to(dev, dtype=torch.long)
            self._dyn_mesh_oid_gpu = torch.from_numpy(self._dyn_mesh_oid).to(dev, dtype=torch.long)
            self._dyn_mesh_lpos_gpu = torch.from_numpy(self._dyn_mesh_lpos).to(dev)
            self._dyn_mesh_lquat_gpu = torch.from_numpy(self._dyn_mesh_lquat).to(dev)
            self._dyn_mesh_row_idx_gpu = torch.from_numpy(self._dyn_mesh_row_idx).to(dev, dtype=torch.long)
            self._dyn_mesh_ssbo = _CudaGlBuffer(GL.GL_SHADER_STORAGE_BUFFER, self._dyn_mesh_packed.nbytes, GL.GL_DYNAMIC_DRAW)
            self._cuda_gl_bufs.append(self._dyn_mesh_ssbo)
            self._dyn_mesh_ssbo_id = self._dyn_mesh_ssbo.buf_id
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, self._dyn_mesh_ssbo_id)
            GL.glBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, self._dyn_mesh_packed.nbytes, self._dyn_mesh_packed)
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)

    def _init_static_bvh_mesh(self, bvh: Any) -> None:
        tris_i = bvh.tris_gpu.detach().cpu().numpy().reshape(-1, 12)
        if tris_i.shape[0] == 0:
            return
        v0 = tris_i[:, 0:3].view(np.float32)
        e1 = tris_i[:, 4:7].view(np.float32)
        e2 = tris_i[:, 8:11].view(np.float32)
        v1 = v0 + e1
        v2 = v0 + e2
        fn = np.cross(e1, e2)
        fn /= np.maximum(np.linalg.norm(fn, axis=-1, keepdims=True), 1e-12)
        F = tris_i.shape[0]
        pos = np.empty((F * 3, 3), dtype=np.float32)
        pos[0::3], pos[1::3], pos[2::3] = v0, v1, v2
        nrm = np.repeat(fn, 3, axis=0).astype(np.float32)
        uv = np.zeros((F * 3, 2), dtype=np.float32)
        tan = np.zeros((F * 3, 4), dtype=np.float32); tan[:, 0] = 1.0; tan[:, 3] = 1.0
        faces = np.arange(F * 3, dtype=np.int32).reshape(-1, 3)
        vao, bufs, n_idx = _upload_static_mesh_vao(pos, nrm, uv, tan, faces)
        self._owned_vaos.append(vao)
        self._owned_bufs.extend(bufs)
        packed = _pack_inst_rows_np(
            np.zeros((1, 3), dtype=np.float32),
            np.array([[0, 0, 0, 1]], dtype=np.float32),
            np.ones((1, 3), dtype=np.float32),
            np.array([[0.62, 0.64, 0.68]], dtype=np.float32),
            np.array([0.05], dtype=np.float32),
            np.array([0.78], dtype=np.float32),
            np.array([0.0], dtype=np.float32),
            np.array([-1.0], dtype=np.float32),
            np.array([0.0], dtype=np.float32),
            np.ones((1, 2), dtype=np.float32),
            np.array([0.0], dtype=np.float32),
        )
        ssbo = _CudaGlBuffer(GL.GL_SHADER_STORAGE_BUFFER, packed.nbytes, GL.GL_STATIC_DRAW)
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, ssbo.buf_id)
        GL.glBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, packed.nbytes, packed)
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
        self._cuda_gl_bufs.append(ssbo)
        grp = _MeshInstGroup()
        grp.vao = vao; grp.mesh_bufs = bufs; grp.n_indices = n_idx; grp.count = 1; grp.is_static = True; grp.ssbo = ssbo
        self._static_bvh_group = grp

    def _init_sdf_world(self) -> None:
        self._hf_prims: list[HeightFieldSDF] = []
        self._sdf_obs_rows: list[np.ndarray] = []
        if self.world is not None:
            for pr in self.world.primitives:
                if isinstance(pr, HeightFieldSDF):
                    self._hf_prims.append(pr)
                elif isinstance(pr, BoxObstacleSDF):
                    c = pr.center.detach().cpu().numpy().astype(np.float32)
                    he = pr.half_extents.detach().cpu().numpy().astype(np.float32)
                    self._sdf_obs_rows.append(
                        np.concatenate([c, [he[0]], [0, 0, 0, 1], [he[1], he[2], 0, 0], [0.46, 0.48, 0.52, 0.0, 0.72, 0.0, -1.0, 0.0, 1.0, 1.0, 0.0, 0.0]])
                    )
                elif isinstance(pr, SphereSDF) and not pr.interior:
                    c = pr.center.detach().cpu().numpy().astype(np.float32)
                    r = float(pr.radius_m)
                    self._sdf_obs_rows.append(('sphere', c, r))

        # Terrain plane grid (16x16 verts covers wavy HeightField smoothly)
        self._hf_vao = 0
        self._hf_n_idx = 0
        if self._hf_prims:
            g = 24
            lin = np.linspace(-1.0, 1.0, g + 1, dtype=np.float32)
            gx, gy = np.meshgrid(lin, lin, indexing='ij')
            xy = np.ascontiguousarray(np.stack((gx, gy), axis=-1).reshape(-1, 2), dtype=np.float32)
            ii = np.arange(g, dtype=np.int32)[:, None]
            jj = np.arange(g, dtype=np.int32)[None, :]
            st = g + 1
            a = (ii * st + jj).reshape(-1)
            b = ((ii + 1) * st + jj).reshape(-1)
            c = ((ii + 1) * st + jj + 1).reshape(-1)
            d = (ii * st + jj + 1).reshape(-1)
            faces = np.ascontiguousarray(np.concatenate([np.stack((a, b, c), -1), np.stack((a, c, d), -1)], 0), dtype=np.int32)
            self._hf_vao = int(GL.glGenVertexArrays(1))
            vb, eb = [int(x) for x in GL.glGenBuffers(2)]
            self._owned_vaos.append(self._hf_vao)
            self._owned_bufs.extend([vb, eb])
            GL.glBindVertexArray(self._hf_vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vb)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, xy.nbytes, xy, GL.GL_STATIC_DRAW)
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, GL.GL_FALSE, 0, ctypes.c_void_p(0))
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, eb)
            GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, faces.nbytes, faces, GL.GL_STATIC_DRAW)
            GL.glBindVertexArray(0)
            self._hf_n_idx = int(faces.size)

        # Split box/sphere SDF obstacles into static SSBOs
        box_rows = [r for r in self._sdf_obs_rows if isinstance(r, np.ndarray)]
        sph_rows = [r for r in self._sdf_obs_rows if isinstance(r, tuple)]
        self._sdf_box_ssbo: _CudaGlBuffer | None = None
        self._sdf_box_cnt = len(box_rows)
        if box_rows:
            arr = np.ascontiguousarray(np.stack(box_rows, axis=0), dtype=np.float32)
            buf = _CudaGlBuffer(GL.GL_SHADER_STORAGE_BUFFER, arr.nbytes, GL.GL_STATIC_DRAW)
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, buf.buf_id)
            GL.glBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, arr.nbytes, arr)
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
            self._sdf_box_ssbo = buf
            self._cuda_gl_bufs.append(buf)
        self._sdf_sph_ssbo: _CudaGlBuffer | None = None
        self._sdf_sph_cnt = len(sph_rows)
        if sph_rows:
            arr = _pack_inst_rows_np(
                np.stack([x[1] for x in sph_rows], 0),
                np.tile(np.array([[0, 0, 0, 1]], dtype=np.float32), (len(sph_rows), 1)),
                np.stack([[x[2], x[2], x[2]] for x in sph_rows], 0).astype(np.float32),
                np.tile(np.array([[0.58, 0.56, 0.54]], dtype=np.float32), (len(sph_rows), 1)),
                np.zeros(len(sph_rows), dtype=np.float32),
                np.full(len(sph_rows), 0.72, dtype=np.float32),
                np.zeros(len(sph_rows), dtype=np.float32),
                np.full(len(sph_rows), -1.0, dtype=np.float32),
                np.zeros(len(sph_rows), dtype=np.float32),
                np.ones((len(sph_rows), 2), dtype=np.float32),
                np.zeros(len(sph_rows), dtype=np.float32),
            )
            buf = _CudaGlBuffer(GL.GL_SHADER_STORAGE_BUFFER, arr.nbytes, GL.GL_STATIC_DRAW)
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, buf.buf_id)
            GL.glBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, arr.nbytes, arr)
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
            self._sdf_sph_ssbo = buf
            self._cuda_gl_bufs.append(buf)

    def _init_deformable_mesh(self, dm: DeformableMeshSpec) -> None:
        faces_np = (
            dm.faces.detach().cpu().numpy() if isinstance(dm.faces, torch.Tensor) else np.asarray(dm.faces)
        ).astype(np.int32, copy=False).reshape(-1, 3)
        faces_c = np.ascontiguousarray(faces_np, dtype=np.int32)
        self._def_F = int(faces_c.shape[0])
        self._def_V = int(dm.num_vertices)
        self.has_deform = True

        dev = self.device
        if dm.uvs is not None:
            uv_np = (
                dm.uvs.detach().cpu().numpy() if isinstance(dm.uvs, torch.Tensor) else np.asarray(dm.uvs)
            ).astype(np.float32, copy=False).reshape(self._def_V, 2)
            self._def_uvs = torch.from_numpy(np.ascontiguousarray(uv_np)).to(dev)
        else:
            self._def_uvs = torch.zeros((self._def_V, 2), device=dev, dtype=torch.float32)

        self._def_pos_buf = _CudaGlBuffer(GL.GL_ARRAY_BUFFER, self._def_V * 12, GL.GL_DYNAMIC_DRAW)
        self._def_uv_buf = _CudaGlBuffer(GL.GL_ARRAY_BUFFER, self._def_V * 8, GL.GL_DYNAMIC_DRAW)
        self._cuda_gl_bufs.extend([self._def_pos_buf, self._def_uv_buf])
        self._def_uv_buf.copy_from_torch(self._def_uvs)

        self._def_nrm_buf = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._def_nrm_buf)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, self._def_V * 12, None, GL.GL_DYNAMIC_DRAW)

        self._def_nrm_int_buf = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, self._def_nrm_int_buf)
        GL.glBufferData(GL.GL_SHADER_STORAGE_BUFFER, self._def_V * 12, None, GL.GL_DYNAMIC_DRAW)

        self._def_face_buf = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._def_face_buf)
        GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, faces_c.nbytes, faces_c, GL.GL_STATIC_DRAW)
        self._owned_bufs.extend([self._def_nrm_buf, self._def_nrm_int_buf, self._def_face_buf])

        self._def_vao = int(GL.glGenVertexArrays(1))
        self._owned_vaos.append(self._def_vao)
        GL.glBindVertexArray(self._def_vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._def_pos_buf.buf_id)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, ctypes.c_void_p(0))
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._def_nrm_buf)
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, ctypes.c_void_p(0))
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._def_uv_buf.buf_id)
        GL.glEnableVertexAttribArray(2)
        GL.glVertexAttribPointer(2, 2, GL.GL_FLOAT, GL.GL_FALSE, 0, ctypes.c_void_p(0))
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, self._def_face_buf)
        GL.glBindVertexArray(0)

    def _init_hdr_glass_pipeline(self) -> None:
        if self._fbo_hdr:
            return
        W, H = self.width, self.height
        self._tex_hdr = self._make_tex2d(W, H, GL.GL_RGBA16F, GL.GL_NEAREST)
        self._fbo_hdr = int(GL.glGenFramebuffers(1))
        self._owned_fbos.append(self._fbo_hdr)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo_hdr)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self._tex_hdr, 0)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_TEXTURE_2D, self._tex_depth, 0)
        GL.glDrawBuffers(1, [GL.GL_COLOR_ATTACHMENT0])
        assert GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) == GL.GL_FRAMEBUFFER_COMPLETE
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        self._prog_hdr_shade = _link_program([
            _compile_shader(_VS_QUAD, GL.GL_VERTEX_SHADER, 'vs_quad_hdr_shade'),
            _compile_shader(_FS_HDR_SHADE, GL.GL_FRAGMENT_SHADER, 'fs_hdr_shade'),
        ], 'hdr_shade')
        self._prog_hdr_tonemap = _link_program([
            _compile_shader(_VS_QUAD, GL.GL_VERTEX_SHADER, 'vs_quad_hdr_tm'),
            _compile_shader(_FS_HDR_TONEMAP, GL.GL_FRAGMENT_SHADER, 'fs_hdr_tm'),
        ], 'hdr_tm')
        self._owned_progs.extend([self._prog_hdr_shade, self._prog_hdr_tonemap])
        self._u_hdr_shade = {n: int(GL.glGetUniformLocation(self._prog_hdr_shade, n)) for n in (
            'u_view', 'u_proj', 'u_inv_view', 'u_inv_proj', 'u_shadows_on',
            'u_has_hdri', 'u_hdri_intensity',
            'u_sun_dir', 'u_sun_rad', 'u_sun_tan_half', 'u_sky_zen', 'u_sky_hor', 'u_sky_gro',
            'u_fog_density', 'u_lg', 'u_max_depth',
        )}
        self._u_hdr_tm = {n: int(GL.glGetUniformLocation(self._prog_hdr_tonemap, n)) for n in (
            'u_exposure', 'u_lg', 'u_max_depth', 'u_inv_res',
        )}

    def _init_particles(self, pv: ParticleCloudVisualSpec) -> None:
        self.has_particles = True
        self._pt_max = max(int(pv.max_particles), 1)
        self._pt_pos_buf = _CudaGlBuffer(GL.GL_SHADER_STORAGE_BUFFER, self._pt_max * 12, GL.GL_DYNAMIC_DRAW)
        self._cuda_gl_bufs.append(self._pt_pos_buf)
        self._pt_vao = int(GL.glGenVertexArrays(1))
        self._owned_vaos.append(self._pt_vao)

    def _cache_uniforms(self) -> None:
        def _loc(pid: int, names: Sequence[str]) -> dict[str, int]:
            return {n: int(GL.glGetUniformLocation(pid, n)) for n in names}

        common_pbr = (
            'u_view', 'u_proj', 'u_light_vp', 'u_shadows_on', 'u_shadow_samples',
            'u_shadow_texel', 'u_shadow_world_texel', 'u_sun_tan_half', 'u_shadow_depth_span',
            'u_has_tex', 'u_n_tex', 'u_has_hdri', 'u_hdri_intensity',
            'u_cam_pos', 'u_sun_dir', 'u_sun_rad', 'u_fill_dir', 'u_fill_rad',
            'u_sky_zen', 'u_sky_hor', 'u_sky_gro', 'u_ambient_scale', 'u_lg',
            'u_min_depth', 'u_max_depth',
        )
        self._u_accum = _loc(self._prog_accum_nrm, ('u_F',))
        self._u_norm = _loc(self._prog_norm_nrm, ('u_V',))
        self._u_nv12 = _loc(self._prog_nv12, ('u_w', 'u_h'))
        self._u_sh_inst = _loc(self._prog_sh_inst, ('u_light_vp',))
        self._u_sh_def = _loc(self._prog_sh_def, ('u_light_vp',))
        self._u_sh_pt = _loc(self._prog_sh_pt, ('u_light_v', 'u_light_p', 'u_pt_rad'))
        self._u_inst = _loc(self._prog_inst, common_pbr + ('u_two_sided',))
        self._u_inst_trans = _loc(self._prog_inst_trans, (
            'u_view', 'u_proj', 'u_has_hdri', 'u_hdri_intensity', 'u_cam_pos',
            'u_sun_dir', 'u_sun_rad', 'u_sky_zen', 'u_sky_hor', 'u_sky_gro',
            'u_sun_tan_half', 'u_fog_density', 'u_lg', 'u_min_depth', 'u_max_depth',
        ))
        self._u_def = _loc(self._prog_def, common_pbr + (
            'u_def_alb_met', 'u_def_rgh_em_tid_ns', 'u_def_uv_scale', 'u_def_two_sided', 'u_def_seg',
        ))
        self._u_pt = _loc(self._prog_pt, common_pbr + (
            'u_inv_view', 'u_pt_rad', 'u_pt_jitter', 'u_pt_seg', 'u_pt_alb_met', 'u_pt_rgh_em',
        ))
        self._u_ter = _loc(self._prog_terrain, common_pbr + (
            'u_center_xy', 'u_half_extent', 'u_hf_params', 'u_hf_wave_k', 'u_mat_id', 'u_fy',
        ))
        self._u_ssao = _loc(self._prog_ssao, ('u_proj', 'u_inv_proj', 'u_view', 'u_ao_radius', 'u_ao_samples', 'u_res'))
        self._u_aoblur = _loc(self._prog_ao_blur, ('u_texel',))
        self._u_comp = _loc(self._prog_comp, (
            'u_view', 'u_proj', 'u_inv_view', 'u_inv_proj', 'u_shadows_on',
            'u_has_hdri', 'u_hdri_intensity',
            'u_sun_dir', 'u_sun_rad', 'u_sun_tan_half', 'u_sky_zen', 'u_sky_hor', 'u_sky_gro',
            'u_exposure', 'u_fog_density', 'u_lg', 'u_max_depth',
        ))

    # ------------------------------------------------------------------
    # Public API Parity
    # ------------------------------------------------------------------
    @property
    def intrinsics(self) -> tuple[float, float, float, float]:
        return (self.fx, self.fy, self.cx, self.cy)

    def set_lighting(self, **kwargs: Any) -> None:
        for k, v in kwargs.items():
            if not hasattr(self.cfg, k):
                raise AttributeError(f'PbrCameraCfg has no field {k!r}')
            setattr(self.cfg, k, v)
        self._env_vec = self.cfg.env_vector()

    def _compute_camera_matrices(self, cam_pose_row: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        o = cam_pose_row[:3].astype(np.float32)
        q = cam_pose_row[3:7].astype(np.float32)
        R_c2w = _quat_to_rot_np(q)
        conv = self.cfg.convention
        if conv == 'robotics':
            # +X fwd (-Z_v), +Y left (-X_v), +Z up (+Y_v)
            R_gl2c = np.array([
                [0.0, 0.0, -1.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ], dtype=np.float32)
        elif conv == 'opencv':
            R_gl2c = np.array([
                [1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, -1.0],
            ], dtype=np.float32)
        else:
            R_gl2c = np.eye(3, dtype=np.float32)
        R_v2w = R_c2w @ R_gl2c
        R_w2v = R_v2w.T
        t_v = -R_w2v @ o

        V = np.eye(4, dtype=np.float32)
        V[:3, :3] = R_w2v
        V[:3, 3] = t_v
        inv_V = np.eye(4, dtype=np.float32)
        inv_V[:3, :3] = R_v2w
        inv_V[:3, 3] = o

        near = max(float(self.cfg.min_depth), 0.005)
        far = max(float(self.cfg.max_depth), near + 1.0)
        P = np.zeros((4, 4), dtype=np.float32)
        P[0, 0] = 2.0 * self.fx / float(self.width)
        P[1, 1] = 2.0 * self.fy / float(self.height)
        P[2, 2] = -(far + near) / (far - near)
        P[2, 3] = -2.0 * far * near / (far - near)
        P[3, 2] = -1.0
        inv_P = np.linalg.inv(P).astype(np.float32)
        return V, P, inv_V, inv_P, o

    def _compute_light_matrices(
        self, focus: np.ndarray, half_ext: float, sun_dir: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        s = sun_dir / max(float(np.linalg.norm(sun_dir)), 1e-6)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32) if abs(float(s[2])) < 0.95 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
        right = np.cross(up, s)
        right /= max(float(np.linalg.norm(right)), 1e-6)
        true_up = np.cross(s, right)

        R_w2l = np.stack((right, true_up, s), axis=0).astype(np.float32)
        half = float(np.clip(half_ext, 0.65, 4.5))
        world_per_texel = (2.0 * half) / float(self.shadow_size)

        # Snap shadow frustum center in light space to texel grid -> ZERO shadow swimming!
        c_ls = R_w2l @ focus
        c_ls[0] = math.floor(float(c_ls[0]) / world_per_texel) * world_per_texel
        c_ls[1] = math.floor(float(c_ls[1]) / world_per_texel) * world_per_texel
        snapped_focus = R_w2l.T @ c_ls

        depth_half = max(3.5, half * 2.4)
        eye = snapped_focus + s * depth_half
        V_l = np.eye(4, dtype=np.float32)
        V_l[:3, :3] = R_w2l
        V_l[:3, 3] = -R_w2l @ eye

        n_l, f_l = 0.05, 2.0 * depth_half + 1.5
        P_l = np.zeros((4, 4), dtype=np.float32)
        P_l[0, 0] = 1.0 / half
        P_l[1, 1] = 1.0 / half
        P_l[2, 2] = -2.0 / (f_l - n_l)
        P_l[2, 3] = -(f_l + n_l) / (f_l - n_l)
        P_l[3, 3] = 1.0
        return V_l, P_l, (P_l @ V_l).astype(np.float32), (f_l - n_l)

    def _upload_common_uniforms(
        self, pid: int, umap: dict[str, int],
        V: np.ndarray, P: np.ndarray, LVP: np.ndarray, cam_o: np.ndarray,
        depth_span: float, lg_vec: tuple[float, float, float, float],
    ) -> None:
        ev = self._env_vec
        GL.glUseProgram(pid)
        GL.glUniformMatrix4fv(umap['u_view'], 1, GL.GL_TRUE, V)
        GL.glUniformMatrix4fv(umap['u_proj'], 1, GL.GL_TRUE, P)
        GL.glUniformMatrix4fv(umap['u_light_vp'], 1, GL.GL_TRUE, LVP)
        GL.glUniform1i(umap['u_shadows_on'], 1 if self.cfg.shadows else 0)
        GL.glUniform1i(umap['u_shadow_samples'], max(1, int(self.cfg.shadow_samples)))
        GL.glUniform1f(umap['u_shadow_texel'], 1.0 / float(self.shadow_size))
        GL.glUniform1f(umap['u_shadow_world_texel'], (2.0 * float(self._shadow_half_ext or 1.0)) / float(self.shadow_size))
        GL.glUniform1f(umap['u_sun_tan_half'], float(ev[6]))
        GL.glUniform1f(umap['u_shadow_depth_span'], float(depth_span))
        GL.glUniform1i(umap['u_has_tex'], 1 if self.n_textures > 0 else 0)
        GL.glUniform1i(umap['u_n_tex'], self.n_textures)
        GL.glUniform1i(umap['u_has_hdri'], 1 if self.has_hdri else 0)
        GL.glUniform1f(umap['u_hdri_intensity'], float(self.hdri.intensity) if self.hdri is not None else 1.0)
        GL.glUniform3f(umap['u_cam_pos'], float(cam_o[0]), float(cam_o[1]), float(cam_o[2]))
        GL.glUniform3f(umap['u_sun_dir'], float(ev[0]), float(ev[1]), float(ev[2]))
        GL.glUniform3f(umap['u_sun_rad'], float(ev[3]), float(ev[4]), float(ev[5]))
        GL.glUniform3f(umap['u_fill_dir'], float(ev[18]), float(ev[19]), float(ev[20]))
        GL.glUniform3f(umap['u_fill_rad'], float(ev[21]), float(ev[22]), float(ev[23]))
        GL.glUniform3f(umap['u_sky_zen'], float(ev[7]), float(ev[8]), float(ev[9]))
        GL.glUniform3f(umap['u_sky_hor'], float(ev[10]), float(ev[11]), float(ev[12]))
        GL.glUniform3f(umap['u_sky_gro'], float(ev[13]), float(ev[14]), float(ev[15]))
        GL.glUniform1f(umap['u_ambient_scale'], float(ev[16]))
        GL.glUniform4f(umap['u_lg'], lg_vec[0], lg_vec[1], lg_vec[2], lg_vec[3])
        GL.glUniform1f(umap['u_min_depth'], float(self.cfg.min_depth))
        GL.glUniform1f(umap['u_max_depth'], float(self.cfg.max_depth))

    def _update_dynamic_primitives_np(
        self,
        ps_np: np.ndarray | None,
        idx_groups: tuple[np.ndarray, ...] | None,
        poses_np: np.ndarray | None,
        albedo_override_np: np.ndarray | None,
        out_counts: dict[str, int],
    ) -> None:
        if ps_np is None or idx_groups is None or poses_np is None or ps_np.shape[0] == 0:
            return
        ia_all = ps_np[:, 1].astype(np.int64)
        pa_all = poses_np[ia_all, :3]
        qa_all = poses_np[ia_all, 3:7]
        qa_all = qa_all / np.maximum(np.linalg.norm(qa_all, axis=-1, keepdims=True), 1e-8)

        alb_all = ps_np[:, 18:21] if albedo_override_np is None else albedo_override_np
        met_all = ps_np[:, 21]
        rgh_all = ps_np[:, 22]
        em_all = ps_np[:, 23]
        tid_all = ps_np[:, 24]
        uvs_all = ps_np[:, 25:27]
        ns_all = ps_np[:, 27]
        seg_all = ps_np[:, 3]

        def _append(key: str, idx: np.ndarray, p: np.ndarray, q: np.ndarray, sc: np.ndarray) -> None:
            k = int(idx.shape[0])
            if k == 0:
                return
            off = out_counts[key]
            buf = self._prim_stage_np[key]
            if off + k > buf.shape[0]:
                return
            sl = buf[off:off + k]
            sl[:, 0:3] = p
            sl[:, 3] = sc[:, 0]
            sl[:, 4:8] = q
            sl[:, 8] = sc[:, 1]
            sl[:, 9] = sc[:, 2]
            sl[:, 10] = seg_all[idx]
            sl[:, 11] = 0.0
            sl[:, 12:15] = alb_all[idx]
            sl[:, 15] = met_all[idx]
            sl[:, 16] = rgh_all[idx]
            sl[:, 17] = em_all[idx]
            sl[:, 18] = tid_all[idx]
            sl[:, 19] = ns_all[idx]
            sl[:, 20:22] = uvs_all[idx]
            sl[:, 22:24] = 0.0
            out_counts[key] = off + k

        # Type 0: Sphere
        i0 = idx_groups[0]
        if i0.size:
            p = pa_all[i0] + _qrot_np(qa_all[i0], ps_np[i0, 4:7])
            r = np.broadcast_to(ps_np[i0, 10:11], (i0.size, 3))
            _append('sphere', i0, p, qa_all[i0], r)

        # Type 1: Capsule -> 1 cylinder + 2 spheres
        i1 = idx_groups[1]
        if i1.size:
            p0 = pa_all[i1] + _qrot_np(qa_all[i1], ps_np[i1, 4:7])
            p1 = pa_all[i1] + _qrot_np(qa_all[i1], ps_np[i1, 7:10])
            d = p1 - p0
            ln = np.linalg.norm(d, axis=-1, keepdims=True)
            q_c = _q_from_z_to_vec_np(d / np.maximum(ln, 1e-8))
            r = ps_np[i1, 10:11]
            _append('cyl', i1, 0.5 * (p0 + p1), q_c, np.concatenate((r, r, 0.5 * ln), axis=-1))
            r3 = np.broadcast_to(r, (i1.size, 3))
            _append('sphere', i1, p0, qa_all[i1], r3)
            _append('sphere', i1, p1, qa_all[i1], r3)

        # Type 2: Box
        i2 = idx_groups[2]
        if i2.size:
            p = pa_all[i2] + _qrot_np(qa_all[i2], ps_np[i2, 4:7])
            ql = ps_np[i2, 14:18]
            ql = ql / np.maximum(np.linalg.norm(ql, axis=-1, keepdims=True), 1e-8)
            _append('box', i2, p, _qmul_np(qa_all[i2], ql), ps_np[i2, 11:14])

        # Type 3: Cylinder
        i3 = idx_groups[3]
        if i3.size:
            p = pa_all[i3] + _qrot_np(qa_all[i3], ps_np[i3, 4:7])
            ql = ps_np[i3, 14:18]
            ql = ql / np.maximum(np.linalg.norm(ql, axis=-1, keepdims=True), 1e-8)
            r = ps_np[i3, 10:11]
            _append('cyl', i3, p, _qmul_np(qa_all[i3], ql), np.concatenate((r, r, ps_np[i3, 11:12]), axis=-1))

        # Type 4: Ribbon segment -> oriented box
        i4 = idx_groups[4]
        if i4.size:
            ib = np.maximum(ps_np[i4, 2].astype(np.int64), 0)
            pb = poses_np[ib, :3]
            qb = poses_np[ib, 3:7]
            qb = qb / np.maximum(np.linalg.norm(qb, axis=-1, keepdims=True), 1e-8)
            p0 = pa_all[i4] + _qrot_np(qa_all[i4], ps_np[i4, 4:7])
            p1 = pb + _qrot_np(qb, ps_np[i4, 7:10])
            e = p1 - p0
            ln = np.linalg.norm(e, axis=-1, keepdims=True)
            u = e / np.maximum(ln, 1e-8)
            side = _qrot_np(qa_all[i4], ps_np[i4, 14:17])
            side = side - u * np.sum(side * u, axis=-1, keepdims=True)
            alt = np.where(np.abs(u[:, 2:3]) < 0.9, np.array([[0.0, 0.0, 1.0]], dtype=np.float32), np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
            s_fb = np.cross(alt, u, axis=-1)
            side = np.where(np.linalg.norm(side, axis=-1, keepdims=True) < 1e-6, s_fb, side)
            v_ax = side / np.maximum(np.linalg.norm(side, axis=-1, keepdims=True), 1e-8)
            w_ax = np.cross(u, v_ax, axis=-1)
            R = np.stack((u, v_ax, w_ax), axis=-1)
            sc = np.concatenate((0.5 * ln * 1.04 + 1e-5, ps_np[i4, 11:13]), axis=-1)
            _append('box', i4, 0.5 * (p0 + p1), _mat_to_quat_np(R), sc)

    def _update_dynamic_primitives_gpu(
        self,
        ps_t: torch.Tensor | None,
        idx_groups: tuple[torch.Tensor, ...] | None,
        ia_all: torch.Tensor | None,
        poses_t: torch.Tensor | None,
        albedo_override_t: torch.Tensor | None,
        out_counts: dict[str, int],
    ) -> None:
        if ps_t is None or idx_groups is None or ia_all is None or poses_t is None or ps_t.shape[0] == 0:
            return
        pa_all = poses_t[ia_all, :3]
        qa_all = poses_t[ia_all, 3:7]
        qa_all = qa_all / qa_all.norm(dim=-1, keepdim=True).clamp_min(1e-8)

        alb_all = ps_t[:, 18:21] if albedo_override_t is None else albedo_override_t
        met_all = ps_t[:, 21]
        rgh_all = ps_t[:, 22]
        em_all = ps_t[:, 23]
        tid_all = ps_t[:, 24]
        uvs_all = ps_t[:, 25:27]
        ns_all = ps_t[:, 27]
        seg_all = ps_t[:, 3]
        stage = self._prim_stage_gpu
        srows = self._prim_slice_rows

        def _append(key: str, idx: torch.Tensor, p: torch.Tensor, q: torch.Tensor, sc: torch.Tensor) -> None:
            k = int(idx.shape[0])
            if k == 0:
                return
            off = out_counts[key]
            if off + k > srows:
                return
            base = self._prim_row_offs[key] + off
            sl = stage[base:base + k]
            sl[:, 0:3] = p
            sl[:, 3] = sc[:, 0]
            sl[:, 4:8] = q
            sl[:, 8] = sc[:, 1]
            sl[:, 9] = sc[:, 2]
            sl[:, 10] = seg_all[idx]
            sl[:, 11] = 0.0
            sl[:, 12:15] = alb_all[idx]
            sl[:, 15] = met_all[idx]
            sl[:, 16] = rgh_all[idx]
            sl[:, 17] = em_all[idx]
            sl[:, 18] = tid_all[idx]
            sl[:, 19] = ns_all[idx]
            sl[:, 20:22] = uvs_all[idx]
            sl[:, 22] = 1.0
            sl[:, 23] = 0.0
            out_counts[key] = off + k

        # Type 0: Sphere
        i0 = idx_groups[0]
        if i0.numel():
            p = pa_all[i0] + _qrot_t(qa_all[i0], ps_t[i0, 4:7])
            r = ps_t[i0, 10:11].expand(-1, 3)
            _append('sphere', i0, p, qa_all[i0], r)

        # Type 1: Capsule -> 1 cylinder + 2 spheres
        i1 = idx_groups[1]
        if i1.numel():
            p0 = pa_all[i1] + _qrot_t(qa_all[i1], ps_t[i1, 4:7])
            p1 = pa_all[i1] + _qrot_t(qa_all[i1], ps_t[i1, 7:10])
            d = p1 - p0
            ln = d.norm(dim=-1, keepdim=True)
            q_c = _q_from_z_to_vec_t(d / ln.clamp_min(1e-8))
            r = ps_t[i1, 10:11]
            _append('cyl', i1, 0.5 * (p0 + p1), q_c, torch.cat((r, r, 0.5 * ln), dim=-1))
            r3 = r.expand(-1, 3)
            _append('sphere', i1, p0, qa_all[i1], r3)
            _append('sphere', i1, p1, qa_all[i1], r3)

        # Type 2: Box
        i2 = idx_groups[2]
        if i2.numel():
            p = pa_all[i2] + _qrot_t(qa_all[i2], ps_t[i2, 4:7])
            ql = ps_t[i2, 14:18]
            ql = ql / ql.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            _append('box', i2, p, _qmul_t(qa_all[i2], ql), ps_t[i2, 11:14])

        # Type 3: Cylinder
        i3 = idx_groups[3]
        if i3.numel():
            p = pa_all[i3] + _qrot_t(qa_all[i3], ps_t[i3, 4:7])
            ql = ps_t[i3, 14:18]
            ql = ql / ql.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            r = ps_t[i3, 10:11]
            _append('cyl', i3, p, _qmul_t(qa_all[i3], ql), torch.cat((r, r, ps_t[i3, 11:12]), dim=-1))

        # Type 4: Ribbon segment -> oriented box
        i4 = idx_groups[4]
        if i4.numel():
            ib = ps_t[i4, 2].to(torch.long).clamp_min(0)
            pb = poses_t[ib, :3]
            qb = poses_t[ib, 3:7]
            qb = qb / qb.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            p0 = pa_all[i4] + _qrot_t(qa_all[i4], ps_t[i4, 4:7])
            p1 = pb + _qrot_t(qb, ps_t[i4, 7:10])
            e = p1 - p0
            ln = e.norm(dim=-1, keepdim=True)
            u = e / ln.clamp_min(1e-8)
            side = _qrot_t(qa_all[i4], ps_t[i4, 14:17])
            side = side - u * (side * u).sum(dim=-1, keepdim=True)
            z_up = self._z_up_gpu.expand_as(u)
            x_up = self._x_up_gpu.expand_as(u)
            alt = torch.where((u[:, 2:3].abs() < 0.9), z_up, x_up)
            s_fb = torch.cross(alt, u, dim=-1)
            side = torch.where(side.norm(dim=-1, keepdim=True) < 1e-6, s_fb, side)
            v_ax = side / side.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            w_ax = torch.cross(u, v_ax, dim=-1)
            R = torch.stack((u, v_ax, w_ax), dim=-1)
            sc = torch.cat((0.5 * ln * 1.04 + 1e-5, ps_t[i4, 11:13]), dim=-1)
            _append('box', i4, 0.5 * (p0 + p1), _mat_to_quat_t(R), sc)

    def _update_dynamic_meshes_gpu(self, bx_t: torch.Tensor | None, ox_t: torch.Tensor | None) -> bool:
        if self._dyn_mesh_packed_gpu is None or self._dyn_mesh_ssbo is None:
            return False
        ok = self._dyn_mesh_okind_gpu
        oid = self._dyn_mesh_oid_gpu
        lpos = self._dyn_mesh_lpos_gpu
        lquat = self._dyn_mesh_lquat_gpu
        ridx = self._dyn_mesh_row_idx_gpu
        assert ok is not None and oid is not None and lpos is not None and lquat is not None and ridx is not None
        pa = None
        qa = None
        if bx_t is not None and ox_t is not None:
            is_obj = (ok == 1)[:, None]
            bo = oid.clamp_max(bx_t.shape[0] - 1)
            oo = oid.clamp_max(ox_t.shape[0] - 1)
            pa = torch.where(is_obj, ox_t[oo, :3], bx_t[bo, :3])
            qa = torch.where(is_obj, ox_t[oo, 3:7], bx_t[bo, 3:7])
        elif bx_t is not None and self._dyn_mesh_all_body:
            pa = bx_t[oid, :3]
            qa = bx_t[oid, 3:7]
        elif ox_t is not None and self._dyn_mesh_all_obj:
            pa = ox_t[oid, :3]
            qa = ox_t[oid, 3:7]
        if pa is None or qa is None:
            return False
        qa = qa / qa.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        pw = pa + _qrot_t(qa, lpos)
        qw = _qmul_t(qa, lquat)
        self._dyn_mesh_packed_gpu[ridx, 0:3] = pw
        self._dyn_mesh_packed_gpu[ridx, 4:8] = qw
        return True

    def _dispatch_nv12(self, b: int) -> None:
        assert self._ssbo_nv12 is not None and self._nv12_cuda is not None
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        GL.glUseProgram(self._prog_nv12)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_out_u8)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, self._ssbo_nv12.buf_id)
        GL.glUniform1i(self._u_nv12['u_w'], int(self.width))
        GL.glUniform1i(self._u_nv12['u_h'], int(self.height))
        gx = ((self.width >> 2) + 15) // 16
        gy = (self.height + 15) // 16
        GL.glDispatchCompute(gx, gy, 1)
        GL.glMemoryBarrier(GL.GL_SHADER_STORAGE_BARRIER_BIT | GL.GL_BUFFER_UPDATE_BARRIER_BIT)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        self._ssbo_nv12.copy_to_torch(self._nv12_cuda[b])

    def render(
        self,
        body_x: torch.Tensor | None,
        cam_pose: torch.Tensor,
        *,
        obj_x: torch.Tensor | None = None,
        noise_seed: torch.Tensor | None = None,
        lighting_gain: torch.Tensor | None = None,
        obj_albedo: torch.Tensor | None = None,
        deform_verts: torch.Tensor | None = None,
        particle_pos: torch.Tensor | None = None,
        readback: str = 'full',
        rgb_only: bool = False,
    ) -> PbrRenderResult:
        _ = noise_seed
        mode = str(readback).lower()
        if rgb_only and mode == 'full':
            mode = 'rgb'
        if mode not in ('full', 'rgb', 'nv12', 'none'):
            raise ValueError(f'Invalid readback mode {readback!r}; expected full/rgb/nv12/none')
        if self._gs_renderer is not None and mode != 'full':
            mode = 'full'
        if mode == 'none' and self.batch > 1:
            raise ValueError("readback='none' is only supported for batch == 1; use 'rgb', 'nv12', or 'full' for batched cameras")
        if mode == 'nv12' and (not self._nv12_capable or self._ssbo_nv12 is None or not self._ssbo_nv12.interop_ok):
            mode = 'rgb'

        self._ctx.make_current()
        B = self.batch
        dev = self.device

        use_gpu_prim = bool(self._prim_ssbo.interop_ok)
        use_gpu_mesh = bool(self._dyn_mesh_ssbo is not None and self._dyn_mesh_ssbo.interop_ok)

        bx_gpu_all = body_x.to(device=dev, dtype=torch.float32) if body_x is not None else None
        ox_gpu_all = obj_x.to(device=dev, dtype=torch.float32) if obj_x is not None else None
        oa_gpu_all = obj_albedo.to(device=dev, dtype=torch.float32) if obj_albedo is not None else None
        bx_cpu_all = None if (bx_gpu_all is None or (use_gpu_prim and (self._dyn_mesh_ssbo is None or use_gpu_mesh))) else bx_gpu_all.detach().cpu().numpy()
        ox_cpu_all = None if (ox_gpu_all is None or (use_gpu_prim and (self._dyn_mesh_ssbo is None or use_gpu_mesh))) else ox_gpu_all.detach().cpu().numpy()
        oa_cpu_all = None if (oa_gpu_all is None or use_gpu_prim) else oa_gpu_all.detach().cpu().numpy()

        dv_in = None
        if self.has_deform and deform_verts is not None:
            dv_in = deform_verts[None].expand(B, -1, -1) if deform_verts.ndim == 2 else deform_verts
            dv_in = dv_in.to(device=dev, dtype=torch.float32)
        pt_in = None
        if self.has_particles and particle_pos is not None:
            pt_in = particle_pos[None].expand(B, -1, -1) if particle_pos.ndim == 2 else particle_pos
            pt_in = pt_in.to(device=dev, dtype=torch.float32)

        # Single fused D2H transfer for cam_pose + lighting_gain + shadow-focus bounds
        recompute_focus = (
            (B > 1)
            or (self._cached_focus is None)
            or (self._shadow_focus_frame % self._shadow_focus_stride == 0)
        )
        self._shadow_focus_frame += 1
        focus_src = ''
        mm_gpu: torch.Tensor | None = None
        if recompute_focus:
            if bx_gpu_all is not None and bx_gpu_all.shape[1] > 0:
                focus_src = 'body'
                if bx_cpu_all is None:
                    mm_gpu = torch.cat((bx_gpu_all[:, :, :3].amin(dim=1), bx_gpu_all[:, :, :3].amax(dim=1)), dim=-1)
            elif self.particle_visual is not None and pt_in is not None and pt_in.shape[1] > 0:
                gm0 = np.asarray(self.particle_visual.grid_min, dtype=np.float32)
                gm1 = np.asarray(self.particle_visual.grid_max, dtype=np.float32)
                if np.all(np.isfinite(gm0)) and np.all(np.isfinite(gm1)):
                    focus_src = 'pt_static'
                else:
                    focus_src = 'pt'
                    pt_s = pt_in[:, :self._pt_max]
                    mm_gpu = torch.cat((pt_s.amin(dim=1), pt_s.amax(dim=1)), dim=-1)
            elif ox_gpu_all is not None and ox_gpu_all.shape[1] > 0:
                focus_src = 'obj'
                if ox_cpu_all is None:
                    mm_gpu = torch.cat((ox_gpu_all[:, :, :3].amin(dim=1), ox_gpu_all[:, :, :3].amax(dim=1)), dim=-1)

        sync_parts: list[torch.Tensor] = []
        cam_off: tuple[int, int] | None = None
        lg_off: tuple[int, int] | None = None
        mm_off: tuple[int, int] | None = None
        cursor = 0
        if cam_pose.is_cuda:
            cf = cam_pose.detach().to(dtype=torch.float32).reshape(-1)
            cam_off = (cursor, cursor + int(cf.numel()))
            sync_parts.append(cf)
            cursor = cam_off[1]
        if lighting_gain is not None and lighting_gain.is_cuda:
            lf = lighting_gain.detach().to(dtype=torch.float32).reshape(-1)
            lg_off = (cursor, cursor + int(lf.numel()))
            sync_parts.append(lf)
            cursor = lg_off[1]
        if mm_gpu is not None and mm_gpu.is_cuda:
            mf = mm_gpu.detach().to(dtype=torch.float32).reshape(-1)
            mm_off = (cursor, cursor + int(mf.numel()))
            sync_parts.append(mf)
            cursor = mm_off[1]
        fused_np = torch.cat(sync_parts, dim=0).cpu().numpy() if sync_parts else None

        if cam_off is not None and fused_np is not None:
            cam_cpu = fused_np[cam_off[0]:cam_off[1]].reshape(cam_pose.shape)
        else:
            cam_cpu = cam_pose.detach().float().cpu().numpy()
        if cam_cpu.ndim == 1:
            cam_cpu = cam_cpu[None, :]
        if lg_off is not None and fused_np is not None and lighting_gain is not None:
            lg_cpu_all = fused_np[lg_off[0]:lg_off[1]].reshape(lighting_gain.shape)
        elif lighting_gain is not None:
            lg_cpu_all = lighting_gain.detach().float().cpu().numpy()
        else:
            lg_cpu_all = None
        if mm_off is not None and fused_np is not None:
            mm_cpu_all = fused_np[mm_off[0]:mm_off[1]].reshape(B, 6)
        elif mm_gpu is not None:
            mm_cpu_all = mm_gpu.detach().float().cpu().numpy().reshape(B, 6)
        else:
            mm_cpu_all = None

        for b in range(B):
            bx_t = bx_gpu_all[b] if bx_gpu_all is not None else None
            ox_t = ox_gpu_all[b] if ox_gpu_all is not None else None
            oa_t = oa_gpu_all[b] if oa_gpu_all is not None else None
            bx_np = bx_cpu_all[b] if bx_cpu_all is not None else None
            ox_np = ox_cpu_all[b] if ox_cpu_all is not None else None
            oa_np = oa_cpu_all[b] if oa_cpu_all is not None else None
            dv_b = dv_in[b].contiguous() if dv_in is not None else None
            pt_b = pt_in[b, :self._pt_max].contiguous() if pt_in is not None else None
            pt_n = int(pt_b.shape[0]) if pt_b is not None else 0
            lg_vec = (1.0, 1.0, 1.0, 1.0)
            if lg_cpu_all is not None:
                lg_np = lg_cpu_all[b]
                lg_vec = (float(lg_np[0]), float(lg_np[1]), float(lg_np[2]), float(lg_np[3]))

            V, P, inv_V, inv_P, cam_o = self._compute_camera_matrices(cam_cpu[b])

            # 1. Tight shadow-map focus (fused into single D2H sync above, stride-cached when enabled)
            if not recompute_focus and self._cached_focus is not None and self._cached_half_ext_raw is not None:
                focus = self._cached_focus
                half_ext = self._cached_half_ext_raw
            else:
                fwd_w = -inv_V[:3, 2]
                focus = cam_o + fwd_w * 0.85
                half_ext = 1.15
                if focus_src == 'body':
                    if bx_np is not None:
                        p_min = bx_np[:, :3].min(axis=0)
                        p_max = bx_np[:, :3].max(axis=0)
                    else:
                        assert mm_cpu_all is not None
                        p_min, p_max = mm_cpu_all[b, :3], mm_cpu_all[b, 3:]
                    if np.all(np.isfinite(p_min)) and np.all(np.isfinite(p_max)):
                        focus = 0.5 * (p_min + p_max)
                        half_ext = max(float(np.linalg.norm(p_max - p_min)) * 0.85 + 0.55, 0.90)
                elif focus_src == 'pt_static' and self.particle_visual is not None:
                    gm0 = np.asarray(self.particle_visual.grid_min, dtype=np.float32)
                    gm1 = np.asarray(self.particle_visual.grid_max, dtype=np.float32)
                    focus = 0.5 * (gm0 + gm1)
                    half_ext = max(float(np.linalg.norm(gm1 - gm0)) * 0.75 + 0.25, 0.65)
                elif focus_src == 'pt' and mm_cpu_all is not None:
                    p_min, p_max = mm_cpu_all[b, :3], mm_cpu_all[b, 3:]
                    if np.all(np.isfinite(p_min)) and np.all(np.isfinite(p_max)):
                        focus = 0.5 * (p_min + p_max)
                        half_ext = max(float(np.linalg.norm(p_max - p_min)) * 0.75 + 0.25, 0.65)
                elif focus_src == 'obj':
                    if ox_np is not None:
                        p_min = ox_np[:, :3].min(axis=0)
                        p_max = ox_np[:, :3].max(axis=0)
                    else:
                        assert mm_cpu_all is not None
                        p_min, p_max = mm_cpu_all[b, :3], mm_cpu_all[b, 3:]
                    if np.all(np.isfinite(p_min)) and np.all(np.isfinite(p_max)):
                        focus = 0.5 * (p_min + p_max)
                        half_ext = max(float(np.linalg.norm(p_max - p_min)) * 0.80 + 0.45, 0.90)
                if B == 1:
                    self._cached_focus = focus.copy()
                    self._cached_half_ext_raw = float(half_ext)
            sun_dir = np.asarray(self._env_vec[0:3], dtype=np.float32)
            q_ext = math.ceil(float(half_ext) * 4.0) * 0.25
            if self._shadow_half_ext is None or q_ext > self._shadow_half_ext or q_ext < self._shadow_half_ext - 0.50:
                self._shadow_half_ext = q_ext
            half_ext = self._shadow_half_ext
            V_l, P_l, LVP, depth_span = self._compute_light_matrices(focus, half_ext, sun_dir)

            # 2. Zero-copy GPU-side dynamic primitive & mesh instance packing (NumPy fallback if no interop)
            prim_counts = {'sphere': 0, 'box': 0, 'cyl': 0}
            if use_gpu_prim:
                self._update_dynamic_primitives_gpu(self._ps_gpu, self._ps_idx_gpu, self._ps_ia_gpu, bx_t, None, prim_counts)
                self._update_dynamic_primitives_gpu(self._ops_gpu, self._ops_idx_gpu, self._ops_ia_gpu, ox_t, oa_t, prim_counts)
                if prim_counts['sphere'] or prim_counts['box'] or prim_counts['cyl']:
                    self._prim_ssbo.copy_from_torch(self._prim_stage_gpu)
            else:
                self._update_dynamic_primitives_np(self._ps_np, self._ps_idx, bx_np, None, prim_counts)
                self._update_dynamic_primitives_np(self._ops_np, self._ops_idx, ox_np, oa_np, prim_counts)
                if prim_counts['sphere'] or prim_counts['box'] or prim_counts['cyl']:
                    GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, self._prim_ssbo_id)
                    for k, cnt in prim_counts.items():
                        if cnt > 0:
                            GL.glBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, self._prim_offsets[k], cnt * 96, self._prim_stage_np[k][:cnt])
                    GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)

            if self._dyn_mesh_ssbo is not None and self._dyn_mesh_ssbo_id:
                if use_gpu_mesh:
                    if self._update_dynamic_meshes_gpu(bx_t, ox_t):
                        assert self._dyn_mesh_packed_gpu is not None
                        self._dyn_mesh_ssbo.copy_from_torch(self._dyn_mesh_packed_gpu)
                elif self._dyn_mesh_packed is not None:
                    ok = self._dyn_mesh_okind
                    oid = self._dyn_mesh_oid
                    assert ok is not None and oid is not None
                    assert self._dyn_mesh_lpos is not None and self._dyn_mesh_lquat is not None and self._dyn_mesh_row_idx is not None
                    pa = None
                    qa = None
                    if bx_np is not None and ox_np is not None:
                        is_obj = (ok == 1)[:, None]
                        bo = np.minimum(oid, bx_np.shape[0] - 1)
                        oo = np.minimum(oid, ox_np.shape[0] - 1)
                        pa = np.where(is_obj, ox_np[oo, :3], bx_np[bo, :3])
                        qa = np.where(is_obj, ox_np[oo, 3:7], bx_np[bo, 3:7])
                    elif bx_np is not None and self._dyn_mesh_all_body:
                        pa = bx_np[oid, :3]; qa = bx_np[oid, 3:7]
                    elif ox_np is not None and self._dyn_mesh_all_obj:
                        pa = ox_np[oid, :3]; qa = ox_np[oid, 3:7]
                    if pa is not None and qa is not None:
                        qa = qa / np.maximum(np.linalg.norm(qa, axis=-1, keepdims=True), 1e-8)
                        pw = pa + _qrot_np(qa, self._dyn_mesh_lpos)
                        qw = _qmul_np(qa, self._dyn_mesh_lquat)
                        ridx = self._dyn_mesh_row_idx
                        self._dyn_mesh_packed[ridx, 0:3] = pw
                        self._dyn_mesh_packed[ridx, 4:8] = qw
                        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, self._dyn_mesh_ssbo_id)
                        GL.glBufferSubData(GL.GL_SHADER_STORAGE_BUFFER, 0, self._dyn_mesh_packed.nbytes, self._dyn_mesh_packed)
                        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)

            # 3. Stream DeformableMeshSpec vertices + dynamic _def_uvs & compute smooth normals
            if dv_b is not None and self._def_pos_buf is not None and self._def_uv_buf is not None:
                self._def_pos_buf.copy_from_torch(dv_b)
                if self._def_uvs is not None:
                    self._def_uv_buf.copy_from_torch(self._def_uvs)
                # Zero int normal accumulator
                GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, self._def_nrm_int_buf)
                GL.glClearBufferData(GL.GL_SHADER_STORAGE_BUFFER, GL.GL_R32I, GL.GL_RED_INTEGER, GL.GL_INT, self._zero_i32)
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 1, self._def_pos_buf.buf_id)
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 2, self._def_nrm_int_buf)
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 3, self._def_nrm_buf)
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 4, self._def_face_buf)
                GL.glUseProgram(self._prog_accum_nrm)
                GL.glUniform1i(self._u_accum['u_F'], self._def_F)
                GL.glDispatchCompute((self._def_F + 255) // 256, 1, 1)
                GL.glMemoryBarrier(GL.GL_SHADER_STORAGE_BARRIER_BIT)
                GL.glUseProgram(self._prog_norm_nrm)
                GL.glUniform1i(self._u_norm['u_V'], self._def_V)
                GL.glDispatchCompute((self._def_V + 255) // 256, 1, 1)
                GL.glMemoryBarrier(GL.GL_SHADER_STORAGE_BARRIER_BIT | GL.GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT)

            # 4. Stream ParticleCloudVisualSpec positions
            if pt_b is not None and pt_n > 0 and self._pt_pos_buf is not None:
                self._pt_pos_buf.copy_from_torch(pt_b)

            # 5. Pass 1: Shadow Map
            if self.cfg.shadows:
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo_shadow)
                GL.glViewport(0, 0, self.shadow_size, self.shadow_size)
                GL.glEnable(GL.GL_DEPTH_TEST)
                GL.glDepthFunc(GL.GL_LESS)
                GL.glDepthMask(GL.GL_TRUE)
                GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
                GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
                GL.glPolygonOffset(1.5, 2.0)

                GL.glUseProgram(self._prog_sh_inst)
                GL.glUniformMatrix4fv(self._u_sh_inst['u_light_vp'], 1, GL.GL_TRUE, LVP)
                for k, tpl in (('sphere', self._tpl_sphere), ('box', self._tpl_box), ('cyl', self._tpl_cyl)):
                    cnt = prim_counts[k]
                    if cnt > 0:
                        GL.glBindBufferRange(GL.GL_SHADER_STORAGE_BUFFER, 0, self._prim_ssbo_id, self._prim_offsets[k], cnt * 96)
                        GL.glBindVertexArray(tpl[0])
                        GL.glDrawElementsInstanced(GL.GL_TRIANGLES, tpl[2], GL.GL_UNSIGNED_INT, None, cnt)
                if self._sdf_box_ssbo is not None and self._sdf_box_cnt > 0:
                    GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, self._sdf_box_ssbo.buf_id)
                    GL.glBindVertexArray(self._tpl_box[0])
                    GL.glDrawElementsInstanced(GL.GL_TRIANGLES, self._tpl_box[2], GL.GL_UNSIGNED_INT, None, self._sdf_box_cnt)
                if self._sdf_sph_ssbo is not None and self._sdf_sph_cnt > 0:
                    GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, self._sdf_sph_ssbo.buf_id)
                    GL.glBindVertexArray(self._tpl_sphere[0])
                    GL.glDrawElementsInstanced(GL.GL_TRIANGLES, self._tpl_sphere[2], GL.GL_UNSIGNED_INT, None, self._sdf_sph_cnt)
                for grp in self._mesh_groups:
                    if grp.is_static and grp.ssbo is not None:
                        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, grp.ssbo.buf_id)
                    elif not grp.is_static and self._dyn_mesh_ssbo_id:
                        GL.glBindBufferRange(GL.GL_SHADER_STORAGE_BUFFER, 0, self._dyn_mesh_ssbo_id, grp.dyn_offset_bytes, grp.count * 96)
                    else:
                        continue
                    GL.glBindVertexArray(grp.vao)
                    GL.glDrawElementsInstanced(GL.GL_TRIANGLES, grp.n_indices, GL.GL_UNSIGNED_INT, None, grp.count)
                if self._static_bvh_group is not None and self._static_bvh_group.ssbo is not None:
                    GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, self._static_bvh_group.ssbo.buf_id)
                    GL.glBindVertexArray(self._static_bvh_group.vao)
                    GL.glDrawElementsInstanced(GL.GL_TRIANGLES, self._static_bvh_group.n_indices, GL.GL_UNSIGNED_INT, None, 1)
                if dv_b is not None and self._def_F > 0:
                    GL.glUseProgram(self._prog_sh_def)
                    GL.glUniformMatrix4fv(self._u_sh_def['u_light_vp'], 1, GL.GL_TRUE, LVP)
                    GL.glBindVertexArray(self._def_vao)
                    GL.glDrawElements(GL.GL_TRIANGLES, self._def_F * 3, GL.GL_UNSIGNED_INT, None)
                if pt_b is not None and pt_n > 0 and self._pt_pos_buf is not None and self.particle_visual is not None:
                    GL.glUseProgram(self._prog_sh_pt)
                    GL.glUniformMatrix4fv(self._u_sh_pt['u_light_v'], 1, GL.GL_TRUE, V_l)
                    GL.glUniformMatrix4fv(self._u_sh_pt['u_light_p'], 1, GL.GL_TRUE, P_l)
                    GL.glUniform1f(self._u_sh_pt['u_pt_rad'], float(self.particle_visual.radius))
                    GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 5, self._pt_pos_buf.buf_id)
                    GL.glBindVertexArray(self._pt_vao)
                    GL.glDrawArraysInstanced(GL.GL_TRIANGLE_STRIP, 0, 4, pt_n)
                GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)

            # 6. Pass 2: Forward Split-Lighting MSAA Geometry Pass
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo_ms)
            GL.glViewport(0, 0, self.width, self.height)
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glDepthFunc(GL.GL_LESS)
            GL.glDepthMask(GL.GL_TRUE)
            GL.glDisable(GL.GL_CULL_FACE)
            sample_shading_on = (
                self._sample_shading
                and self.msaa_samples > 1
                and hasattr(GL, 'GL_SAMPLE_SHADING')
                and hasattr(GL, 'glMinSampleShading')
            )
            if sample_shading_on:
                GL.glEnable(GL.GL_SAMPLE_SHADING)
                GL.glMinSampleShading(1.0)
            GL.glClearBufferfv(GL.GL_COLOR, 0, self._clr_zero)
            GL.glClearBufferfv(GL.GL_COLOR, 1, self._clr_zero)
            GL.glClearBufferfv(GL.GL_COLOR, 2, self._clr_zero)
            self._clr_rt3[3] = float(self.cfg.max_depth)
            GL.glClearBufferfv(GL.GL_COLOR, 3, self._clr_rt3)
            GL.glClearBufferiv(GL.GL_COLOR, 4, self._clr_seg)
            GL.glClear(GL.GL_DEPTH_BUFFER_BIT)

            # Bind shared textures once
            GL.glActiveTexture(GL.GL_TEXTURE0); GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, self._tex_ar)
            GL.glActiveTexture(GL.GL_TEXTURE1); GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, self._tex_nm)
            GL.glActiveTexture(GL.GL_TEXTURE2); GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, self._tex_hdri_spec)
            GL.glActiveTexture(GL.GL_TEXTURE3); GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_hdri_irr)
            GL.glActiveTexture(GL.GL_TEXTURE4); GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_shadow)

            # 6a. Instanced primitives + MeshVisualSpec + SDF obstacles + static BVH
            self._upload_common_uniforms(self._prog_inst, self._u_inst, V, P, LVP, cam_o, depth_span, lg_vec)
            GL.glUniform1i(self._u_inst['u_two_sided'], 1 if self.cfg.bvh_two_sided else 0)
            for k, tpl in (('sphere', self._tpl_sphere), ('box', self._tpl_box), ('cyl', self._tpl_cyl)):
                cnt = prim_counts[k]
                if cnt > 0:
                    GL.glBindBufferRange(GL.GL_SHADER_STORAGE_BUFFER, 0, self._prim_ssbo_id, self._prim_offsets[k], cnt * 96)
                    GL.glBindVertexArray(tpl[0])
                    GL.glDrawElementsInstanced(GL.GL_TRIANGLES, tpl[2], GL.GL_UNSIGNED_INT, None, cnt)
            if self._sdf_box_ssbo is not None and self._sdf_box_cnt > 0:
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, self._sdf_box_ssbo.buf_id)
                GL.glBindVertexArray(self._tpl_box[0])
                GL.glDrawElementsInstanced(GL.GL_TRIANGLES, self._tpl_box[2], GL.GL_UNSIGNED_INT, None, self._sdf_box_cnt)
            if self._sdf_sph_ssbo is not None and self._sdf_sph_cnt > 0:
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, self._sdf_sph_ssbo.buf_id)
                GL.glBindVertexArray(self._tpl_sphere[0])
                GL.glDrawElementsInstanced(GL.GL_TRIANGLES, self._tpl_sphere[2], GL.GL_UNSIGNED_INT, None, self._sdf_sph_cnt)
            for grp in self._mesh_groups:
                if grp.is_static and grp.ssbo is not None:
                    GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, grp.ssbo.buf_id)
                elif not grp.is_static and self._dyn_mesh_ssbo_id:
                    GL.glBindBufferRange(GL.GL_SHADER_STORAGE_BUFFER, 0, self._dyn_mesh_ssbo_id, grp.dyn_offset_bytes, grp.count * 96)
                else:
                    continue
                GL.glBindVertexArray(grp.vao)
                GL.glDrawElementsInstanced(GL.GL_TRIANGLES, grp.n_indices, GL.GL_UNSIGNED_INT, None, grp.count)
            if self._static_bvh_group is not None and self._static_bvh_group.ssbo is not None:
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, self._static_bvh_group.ssbo.buf_id)
                GL.glBindVertexArray(self._static_bvh_group.vao)
                GL.glDrawElementsInstanced(GL.GL_TRIANGLES, self._static_bvh_group.n_indices, GL.GL_UNSIGNED_INT, None, 1)

            # 6b. DeformableMeshSpec
            if dv_b is not None and self._def_F > 0 and self.deformable_mesh is not None:
                dm = self.deformable_mesh
                m = dm.material
                self._upload_common_uniforms(self._prog_def, self._u_def, V, P, LVP, cam_o, depth_span, lg_vec)
                GL.glUniform4f(self._u_def['u_def_alb_met'], m.albedo[0], m.albedo[1], m.albedo[2], m.metallic)
                GL.glUniform4f(self._u_def['u_def_rgh_em_tid_ns'], m.roughness, m.emissive, float(m.tex_id), m.normal_strength)
                GL.glUniform2f(self._u_def['u_def_uv_scale'], m.uv_scale[0], m.uv_scale[1])
                GL.glUniform1i(self._u_def['u_def_two_sided'], 1 if dm.two_sided else 0)
                GL.glUniform1i(self._u_def['u_def_seg'], int(dm.seg_id))
                GL.glBindVertexArray(self._def_vao)
                GL.glDrawElements(GL.GL_TRIANGLES, self._def_F * 3, GL.GL_UNSIGNED_INT, None)

            # 6c. ParticleCloudVisualSpec ray-sphere impostors
            if pt_b is not None and pt_n > 0 and self._pt_pos_buf is not None and self.particle_visual is not None:
                pv = self.particle_visual
                pm = pv.material
                self._upload_common_uniforms(self._prog_pt, self._u_pt, V, P, LVP, cam_o, depth_span, lg_vec)
                GL.glUniformMatrix4fv(self._u_pt['u_inv_view'], 1, GL.GL_TRUE, inv_V)
                GL.glUniform1f(self._u_pt['u_pt_rad'], float(pv.radius))
                GL.glUniform1f(self._u_pt['u_pt_jitter'], float(pv.color_jitter))
                GL.glUniform1i(self._u_pt['u_pt_seg'], int(pv.seg_id))
                GL.glUniform4f(self._u_pt['u_pt_alb_met'], pm.albedo[0], pm.albedo[1], pm.albedo[2], pm.metallic)
                GL.glUniform2f(self._u_pt['u_pt_rgh_em'], pm.roughness, pm.emissive)
                GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 5, self._pt_pos_buf.buf_id)
                GL.glBindVertexArray(self._pt_vao)
                GL.glDrawArraysInstanced(GL.GL_TRIANGLE_STRIP, 0, 4, pt_n)

            # 6d. HeightFieldSDF ground planes
            if self._hf_prims and self._hf_vao:
                self._upload_common_uniforms(self._prog_terrain, self._u_ter, V, P, LVP, cam_o, depth_span, lg_vec)
                GL.glUniform1f(self._u_ter['u_fy'], float(self.fy))
                GL.glBindVertexArray(self._hf_vao)
                hf_ext = min(float(self.cfg.max_depth), 26.0)
                for pr in self._hf_prims:
                    GL.glUniform2f(self._u_ter['u_center_xy'], float(cam_o[0]), float(cam_o[1]))
                    GL.glUniform1f(self._u_ter['u_half_extent'], hf_ext)
                    GL.glUniform4f(self._u_ter['u_hf_params'], pr.slope_x, pr.slope_y, pr.z_offset_m, pr.wave_amp_m)
                    GL.glUniform2f(self._u_ter['u_hf_wave_k'], pr.wave_kx, pr.wave_ky)
                    GL.glUniform1i(self._u_ter['u_mat_id'], int(pr.mat_id))
                    GL.glDrawElements(GL.GL_TRIANGLES, self._hf_n_idx, GL.GL_UNSIGNED_INT, None)

            if sample_shading_on:
                GL.glDisable(GL.GL_SAMPLE_SHADING)

            # 7. Resolve MSAA MRTs (GL_NEAREST required for integer seg_id & exact for same-size MRTs)
            if self.msaa_samples > 1:
                W, H = self.width, self.height
                GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, self._fbo_ms)
                GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, self._fbo_res)
                for i in range(5):
                    GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT0 + i)
                    GL.glDrawBuffer(GL.GL_COLOR_ATTACHMENT0 + i)
                    GL.glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL.GL_COLOR_BUFFER_BIT, GL.GL_NEAREST)
                GL.glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL.GL_DEPTH_BUFFER_BIT, GL.GL_NEAREST)
                GL.glDrawBuffers(5, [GL.GL_COLOR_ATTACHMENT0 + i for i in range(5)])
                GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, 0)
                GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, 0)

            # 8. Pass 3: Bilateral-filtered SSAO (half-res at >= 1080p)
            GL.glDisable(GL.GL_DEPTH_TEST)
            GL.glBindVertexArray(self._quad_vao)
            GL.glViewport(0, 0, self._ao_w, self._ao_h)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo_ao_raw)
            GL.glUseProgram(self._prog_ssao)
            GL.glActiveTexture(GL.GL_TEXTURE0); GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_rt3)
            GL.glActiveTexture(GL.GL_TEXTURE1); GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_depth)
            GL.glUniformMatrix4fv(self._u_ssao['u_proj'], 1, GL.GL_TRUE, P)
            GL.glUniformMatrix4fv(self._u_ssao['u_inv_proj'], 1, GL.GL_TRUE, inv_P)
            GL.glUniformMatrix4fv(self._u_ssao['u_view'], 1, GL.GL_TRUE, V)
            GL.glUniform1f(self._u_ssao['u_ao_radius'], float(self.cfg.ao_radius))
            GL.glUniform1i(self._u_ssao['u_ao_samples'], max(0, int(self.cfg.ao_samples)))
            GL.glUniform2f(self._u_ssao['u_res'], float(self._ao_w), float(self._ao_h))
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)

            if int(self.cfg.ao_samples) > 0:
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo_ao)
                GL.glUseProgram(self._prog_ao_blur)
                GL.glActiveTexture(GL.GL_TEXTURE0); GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_ao_raw)
                GL.glActiveTexture(GL.GL_TEXTURE1); GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_rt3)
                GL.glUniform2f(self._u_aoblur['u_texel'], 1.0 / float(self._ao_w), 1.0 / float(self._ao_h))
                GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
                ao_tex_final = self._tex_ao
            else:
                ao_tex_final = self._tex_ao_raw

            # 9. Pass 4: Linear-HDR Transparent Glass (if present) + Final Composite + SSCS + Fog + ACES + sRGB + Y-Flip
            GL.glViewport(0, 0, self.width, self.height)
            ev = self._env_vec
            if self._trans_mesh_groups and self._fbo_hdr:
                # 4a: Lit opaque scene + sky + fog -> linear HDR buffer (no Y-flip, aligned to resolved _tex_depth)
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo_hdr)
                GL.glDisable(GL.GL_DEPTH_TEST)
                GL.glDepthMask(GL.GL_FALSE)
                GL.glUseProgram(self._prog_hdr_shade)
                GL.glActiveTexture(GL.GL_TEXTURE0); GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_rt0)
                GL.glActiveTexture(GL.GL_TEXTURE1); GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_rt1)
                GL.glActiveTexture(GL.GL_TEXTURE2); GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_rt2)
                GL.glActiveTexture(GL.GL_TEXTURE3); GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_rt3)
                GL.glActiveTexture(GL.GL_TEXTURE4); GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_rt4)
                GL.glActiveTexture(GL.GL_TEXTURE5); GL.glBindTexture(GL.GL_TEXTURE_2D, ao_tex_final)
                GL.glActiveTexture(GL.GL_TEXTURE6); GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_hdri_irr)
                GL.glActiveTexture(GL.GL_TEXTURE7); GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, self._tex_hdri_spec)
                GL.glActiveTexture(GL.GL_TEXTURE8); GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_depth)
                uh = self._u_hdr_shade
                GL.glUniformMatrix4fv(uh['u_view'], 1, GL.GL_TRUE, V)
                GL.glUniformMatrix4fv(uh['u_proj'], 1, GL.GL_TRUE, P)
                GL.glUniformMatrix4fv(uh['u_inv_view'], 1, GL.GL_TRUE, inv_V)
                GL.glUniformMatrix4fv(uh['u_inv_proj'], 1, GL.GL_TRUE, inv_P)
                GL.glUniform1i(uh['u_shadows_on'], 1 if self.cfg.shadows else 0)
                GL.glUniform1i(uh['u_has_hdri'], 1 if self.has_hdri else 0)
                GL.glUniform1f(uh['u_hdri_intensity'], float(self.hdri.intensity) if self.hdri is not None else 1.0)
                GL.glUniform3f(uh['u_sun_dir'], float(ev[0]), float(ev[1]), float(ev[2]))
                GL.glUniform3f(uh['u_sun_rad'], float(ev[3]), float(ev[4]), float(ev[5]))
                GL.glUniform1f(uh['u_sun_tan_half'], float(ev[6]))
                GL.glUniform3f(uh['u_sky_zen'], float(ev[7]), float(ev[8]), float(ev[9]))
                GL.glUniform3f(uh['u_sky_hor'], float(ev[10]), float(ev[11]), float(ev[12]))
                GL.glUniform3f(uh['u_sky_gro'], float(ev[13]), float(ev[14]), float(ev[15]))
                GL.glUniform1f(uh['u_fog_density'], float(ev[24]))
                GL.glUniform4f(uh['u_lg'], lg_vec[0], lg_vec[1], lg_vec[2], lg_vec[3])
                GL.glUniform1f(uh['u_max_depth'], float(self.cfg.max_depth))
                GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)

                # Unbind _tex_depth before enabling depth testing on _fbo_hdr!
                GL.glActiveTexture(GL.GL_TEXTURE8)
                GL.glBindTexture(GL.GL_TEXTURE_2D, 0)

                # 4b: Premultiplied linear-HDR Fresnel glass pass depth-tested against resolved opaque depth
                GL.glEnable(GL.GL_DEPTH_TEST)
                GL.glDepthFunc(GL.GL_LESS)
                GL.glDepthMask(GL.GL_FALSE)
                GL.glEnable(GL.GL_BLEND)
                GL.glBlendFunc(GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA)
                GL.glUseProgram(self._prog_inst_trans)
                GL.glActiveTexture(GL.GL_TEXTURE2); GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, self._tex_hdri_spec)
                GL.glActiveTexture(GL.GL_TEXTURE6); GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_hdri_irr)
                GL.glUniformMatrix4fv(self._u_inst_trans['u_view'], 1, GL.GL_TRUE, V)
                GL.glUniformMatrix4fv(self._u_inst_trans['u_proj'], 1, GL.GL_TRUE, P)
                GL.glUniform1i(self._u_inst_trans['u_has_hdri'], 1 if self.has_hdri else 0)
                GL.glUniform1f(self._u_inst_trans['u_hdri_intensity'], float(self.hdri.intensity) if self.hdri is not None else 1.0)
                GL.glUniform3f(self._u_inst_trans['u_cam_pos'], float(cam_o[0]), float(cam_o[1]), float(cam_o[2]))
                GL.glUniform3f(self._u_inst_trans['u_sun_dir'], float(ev[0]), float(ev[1]), float(ev[2]))
                GL.glUniform3f(self._u_inst_trans['u_sun_rad'], float(ev[3]), float(ev[4]), float(ev[5]))
                GL.glUniform3f(self._u_inst_trans['u_sky_zen'], float(ev[7]), float(ev[8]), float(ev[9]))
                GL.glUniform3f(self._u_inst_trans['u_sky_hor'], float(ev[10]), float(ev[11]), float(ev[12]))
                GL.glUniform3f(self._u_inst_trans['u_sky_gro'], float(ev[13]), float(ev[14]), float(ev[15]))
                GL.glUniform1f(self._u_inst_trans['u_sun_tan_half'], float(ev[6]))
                GL.glUniform1f(self._u_inst_trans['u_fog_density'], float(ev[24]))
                GL.glUniform4f(self._u_inst_trans['u_lg'], lg_vec[0], lg_vec[1], lg_vec[2], lg_vec[3])
                GL.glUniform1f(self._u_inst_trans['u_min_depth'], float(self.cfg.min_depth))
                GL.glUniform1f(self._u_inst_trans['u_max_depth'], float(self.cfg.max_depth))
                trans_groups = (
                    sorted(
                        self._trans_mesh_groups,
                        key=lambda g: float(np.sum((g.centroid - cam_o) ** 2)) if g.centroid is not None else 0.0,
                        reverse=True,
                    )
                    if len(self._trans_mesh_groups) > 1
                    else self._trans_mesh_groups
                )
                for grp in trans_groups:
                    if grp.is_static and grp.ssbo is not None:
                        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, grp.ssbo.buf_id)
                    elif not grp.is_static and self._dyn_mesh_ssbo_id:
                        GL.glBindBufferRange(GL.GL_SHADER_STORAGE_BUFFER, 0, self._dyn_mesh_ssbo_id, grp.dyn_offset_bytes, grp.count * 96)
                    else:
                        continue
                    GL.glBindVertexArray(grp.vao)
                    GL.glDrawElementsInstanced(GL.GL_TRIANGLES, grp.n_indices, GL.GL_UNSIGNED_INT, None, grp.count)
                GL.glDisable(GL.GL_BLEND)
                GL.glDisable(GL.GL_DEPTH_TEST)
                GL.glDepthMask(GL.GL_TRUE)

                # 4c: Tonemap linear HDR -> sRGB + Y-flip into _fbo_comp
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo_comp)
                GL.glBindVertexArray(self._quad_vao)
                GL.glUseProgram(self._prog_hdr_tonemap)
                GL.glActiveTexture(GL.GL_TEXTURE0); GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_hdr)
                GL.glActiveTexture(GL.GL_TEXTURE3); GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_rt3)
                GL.glActiveTexture(GL.GL_TEXTURE4); GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_rt4)
                GL.glUniform1f(self._u_hdr_tm['u_exposure'], float(ev[17]))
                GL.glUniform4f(self._u_hdr_tm['u_lg'], lg_vec[0], lg_vec[1], lg_vec[2], lg_vec[3])
                GL.glUniform1f(self._u_hdr_tm['u_max_depth'], float(self.cfg.max_depth))
                GL.glUniform2f(self._u_hdr_tm['u_inv_res'], 1.0 / float(self.width), 1.0 / float(self.height))
                GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
            else:
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo_comp)
                GL.glUseProgram(self._prog_comp)
                GL.glActiveTexture(GL.GL_TEXTURE0); GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_rt0)
                GL.glActiveTexture(GL.GL_TEXTURE1); GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_rt1)
                GL.glActiveTexture(GL.GL_TEXTURE2); GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_rt2)
                GL.glActiveTexture(GL.GL_TEXTURE3); GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_rt3)
                GL.glActiveTexture(GL.GL_TEXTURE4); GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_rt4)
                GL.glActiveTexture(GL.GL_TEXTURE5); GL.glBindTexture(GL.GL_TEXTURE_2D, ao_tex_final)
                GL.glActiveTexture(GL.GL_TEXTURE6); GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_hdri_irr)
                GL.glActiveTexture(GL.GL_TEXTURE7); GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, self._tex_hdri_spec)
                GL.glActiveTexture(GL.GL_TEXTURE8); GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex_depth)
                GL.glUniformMatrix4fv(self._u_comp['u_view'], 1, GL.GL_TRUE, V)
                GL.glUniformMatrix4fv(self._u_comp['u_proj'], 1, GL.GL_TRUE, P)
                GL.glUniformMatrix4fv(self._u_comp['u_inv_view'], 1, GL.GL_TRUE, inv_V)
                GL.glUniformMatrix4fv(self._u_comp['u_inv_proj'], 1, GL.GL_TRUE, inv_P)
                GL.glUniform1i(self._u_comp['u_shadows_on'], 1 if self.cfg.shadows else 0)
                GL.glUniform1i(self._u_comp['u_has_hdri'], 1 if self.has_hdri else 0)
                GL.glUniform1f(self._u_comp['u_hdri_intensity'], float(self.hdri.intensity) if self.hdri is not None else 1.0)
                GL.glUniform3f(self._u_comp['u_sun_dir'], float(ev[0]), float(ev[1]), float(ev[2]))
                GL.glUniform3f(self._u_comp['u_sun_rad'], float(ev[3]), float(ev[4]), float(ev[5]))
                GL.glUniform1f(self._u_comp['u_sun_tan_half'], float(ev[6]))
                GL.glUniform3f(self._u_comp['u_sky_zen'], float(ev[7]), float(ev[8]), float(ev[9]))
                GL.glUniform3f(self._u_comp['u_sky_hor'], float(ev[10]), float(ev[11]), float(ev[12]))
                GL.glUniform3f(self._u_comp['u_sky_gro'], float(ev[13]), float(ev[14]), float(ev[15]))
                GL.glUniform1f(self._u_comp['u_exposure'], float(ev[17]))
                GL.glUniform1f(self._u_comp['u_fog_density'], float(ev[24]))
                GL.glUniform4f(self._u_comp['u_lg'], lg_vec[0], lg_vec[1], lg_vec[2], lg_vec[3])
                GL.glUniform1f(self._u_comp['u_max_depth'], float(self.cfg.max_depth))
                GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)

            # Unbind MRT/AO textures from sampling units to avoid FBO feedback hazards
            for unit in (
                GL.GL_TEXTURE0, GL.GL_TEXTURE1, GL.GL_TEXTURE2,
                GL.GL_TEXTURE3, GL.GL_TEXTURE4, GL.GL_TEXTURE5, GL.GL_TEXTURE8,
            ):
                GL.glActiveTexture(unit)
                GL.glBindTexture(GL.GL_TEXTURE_2D, 0)

            # 10. Selective readback (full: 36 B/px, rgb: 16 B/px, nv12: 1.5 B/px, none: 0 B/px)
            if mode == 'full':
                self._ensure_readback_pbos(need_aux=True)
                assert self._pbo_f32 is not None and self._pbo_nd is not None and self._pbo_seg is not None
                GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
                GL.glBindBuffer(GL.GL_PIXEL_PACK_BUFFER, self._pbo_f32.buf_id)
                GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT0)
                GL.glReadPixels(0, 0, self.width, self.height, GL.GL_RGBA, GL.GL_FLOAT, ctypes.c_void_p(0))
                GL.glBindBuffer(GL.GL_PIXEL_PACK_BUFFER, self._pbo_nd.buf_id)
                GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT2)
                GL.glReadPixels(0, 0, self.width, self.height, GL.GL_RGBA, GL.GL_FLOAT, ctypes.c_void_p(0))
                GL.glBindBuffer(GL.GL_PIXEL_PACK_BUFFER, self._pbo_seg.buf_id)
                GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT3)
                GL.glReadPixels(0, 0, self.width, self.height, GL.GL_RED_INTEGER, GL.GL_INT, ctypes.c_void_p(0))
                GL.glBindBuffer(GL.GL_PIXEL_PACK_BUFFER, 0)

                self._pbo_f32.copy_to_torch(self._rgba_f32_cuda)
                self._pbo_nd.copy_to_torch(self._nrm_dep_cuda)
                self._pbo_seg.copy_to_torch(self._seg_cuda)
                self.rgb[b].copy_(self._rgba_f32_cuda[..., :3])
                self.normals[b].copy_(self._nrm_dep_cuda[..., :3])
                self.depth[b].copy_(self._nrm_dep_cuda[..., 3])
                self.seg_id[b].copy_(self._seg_cuda)
            elif mode == 'rgb':
                self._ensure_readback_pbos(need_aux=False)
                assert self._pbo_f32 is not None
                GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
                GL.glBindBuffer(GL.GL_PIXEL_PACK_BUFFER, self._pbo_f32.buf_id)
                GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT0)
                GL.glReadPixels(0, 0, self.width, self.height, GL.GL_RGBA, GL.GL_FLOAT, ctypes.c_void_p(0))
                GL.glBindBuffer(GL.GL_PIXEL_PACK_BUFFER, 0)
                self._pbo_f32.copy_to_torch(self._rgba_f32_cuda)
                self.rgb[b].copy_(self._rgba_f32_cuda[..., :3])
            elif mode == 'nv12':
                self._dispatch_nv12(b)

        self._last_readback = mode
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        if self._gs_renderer is not None:
            cam_t = cam_pose.to(device=dev, dtype=torch.float32)
            if cam_t.ndim == 1:
                cam_t = cam_t[None, :]
            shadow_mask: torch.Tensor | None = None
            if self.gs_exclude_floor_seg0 and self.cfg.shadows:
                flr_mask = self.seg_id == 0
                luma = self.rgb.mean(dim=-1)
                lit_ref = (luma * flr_mask.float()).amax(dim=(1, 2), keepdim=True).clamp_min(0.35)
                sh_est = 0.40 + 0.60 * ((luma / lit_ref - 0.52) / 0.30).clamp(0.0, 1.0)
                shadow_mask = torch.where(flr_mask, sh_est, torch.ones_like(sh_est))
            gs_res = self._gs_renderer.composite_with_pbr(
                self.result, cam_t, shadow_mask=shadow_mask, exclude_floor_seg0=self.gs_exclude_floor_seg0,
            )
            self.rgb.copy_(gs_res.rgb)
            self.depth.copy_(gs_res.depth)
        return self.result

    def _materialize_rgb_b0(self) -> None:
        self._ctx.make_current()
        self._ensure_readback_pbos(need_aux=False)
        assert self._pbo_f32 is not None
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo_comp)
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        GL.glBindBuffer(GL.GL_PIXEL_PACK_BUFFER, self._pbo_f32.buf_id)
        GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT0)
        GL.glReadPixels(0, 0, self.width, self.height, GL.GL_RGBA, GL.GL_FLOAT, ctypes.c_void_p(0))
        GL.glBindBuffer(GL.GL_PIXEL_PACK_BUFFER, 0)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        self._pbo_f32.copy_to_torch(self._rgba_f32_cuda)
        self.rgb[0].copy_(self._rgba_f32_cuda[..., :3])

    def _nv12_to_rgb_u8_torch(self, nv12: torch.Tensor) -> torch.Tensor:
        B, H2, W = nv12.shape
        H = self.height
        y = (nv12[:, :H, :].to(torch.float32) - 16.0) * (1.0 / 219.0)
        uv = nv12[:, H:, :].view(B, H // 2, W // 2, 2).to(torch.float32)
        cb = ((uv[..., 0] - 128.0) * (1.0 / 224.0)).repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
        cr = ((uv[..., 1] - 128.0) * (1.0 / 224.0)).repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
        r = y + 1.5748 * cr
        g = y - 0.187324 * cb - 0.468124 * cr
        b = y + 1.8556 * cb
        rgb = torch.stack((r, g, b), dim=-1).clamp_(0.0, 1.0)
        return (rgb * 255.0 + 0.5).clamp_(0.0, 255.0).to(torch.uint8)

    def rgb_uint8(self) -> torch.Tensor:
        if self._last_readback == 'none' and self.batch == 1:
            self._materialize_rgb_b0()
            self._last_readback = 'rgb'
        elif self._last_readback == 'nv12':
            if self.batch == 1 and self._gs_renderer is None:
                self._materialize_rgb_b0()
                self._last_readback = 'rgb'
            elif self._nv12_cuda is not None:
                return self._nv12_to_rgb_u8_torch(self._nv12_cuda)
        return (self.rgb * 255.0 + 0.5).clamp_(0.0, 255.0).to(torch.uint8)

    def rgb_nv12(self) -> torch.Tensor:
        """Return latest frame as BT.709 limited-range NV12 ``[B, H*3//2, W] uint8`` CUDA tensor (fresh copy)."""
        B, H, W = self.batch, self.height, self.width
        if (H & 1) != 0 or (W & 1) != 0:
            raise ValueError(f'rgb_nv12 requires even height and width, got ({H}, {W})')
        if self._gs_renderer is None and self._nv12_cuda is not None:
            if self._last_readback == 'nv12':
                return self._nv12_cuda.clone()
            if self._last_readback == 'none' and B == 1 and self._ssbo_nv12 is not None and self._ssbo_nv12.interop_ok:
                self._ctx.make_current()
                self._dispatch_nv12(0)
                self._last_readback = 'nv12'
                return self._nv12_cuda.clone()
        if self._last_readback == 'none' and B == 1:
            self._materialize_rgb_b0()
            self._last_readback = 'rgb'
        r = self.rgb[..., 0]
        g = self.rgb[..., 1]
        b = self.rgb[..., 2]
        y = (16.0 + 219.0 * (0.2126 * r + 0.7152 * g + 0.0722 * b)).add_(0.5).clamp_(0.0, 255.0).to(torch.uint8)
        rgb2 = self.rgb.view(B, H // 2, 2, W // 2, 2, 3).mean(dim=(2, 4))
        r2, g2, b2 = rgb2[..., 0], rgb2[..., 1], rgb2[..., 2]
        cb = (128.0 + 224.0 * (-0.114572 * r2 - 0.385428 * g2 + 0.500000 * b2)).add_(0.5).clamp_(0.0, 255.0).to(torch.uint8)
        cr = (128.0 + 224.0 * (0.500000 * r2 - 0.454153 * g2 - 0.045847 * b2)).add_(0.5).clamp_(0.0, 255.0).to(torch.uint8)
        uv = torch.stack((cb, cr), dim=-1).view(B, H // 2, W)
        return torch.cat((y, uv), dim=1).contiguous()

    def rgb_uint8_numpy(self, batch_idx: int = 0, *, copy: bool = True) -> np.ndarray:
        """Fast ``[H, W, 3] uint8`` host image directly from the GL_RGBA8 composite target."""
        if self._gs_renderer is not None or int(batch_idx) != 0 or self.batch > 1:
            return self.rgb_uint8()[int(batch_idx)].cpu().numpy()
        self._ctx.make_current()
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo_comp)
        GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT1)
        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        GL.glReadPixels(0, 0, self.width, self.height, GL.GL_RGB, GL.GL_UNSIGNED_BYTE, self._rgb_u8_np)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        return self._rgb_u8_np.copy() if copy else self._rgb_u8_np

    def unproject(self, cam_pose: torch.Tensor, depth: torch.Tensor | None = None) -> torch.Tensor:
        cam_t = cam_pose.to(device=self.device, dtype=torch.float32)
        if cam_t.ndim == 1:
            cam_t = cam_t[None, :]
        if depth is None:
            if self._last_readback != 'full':
                if self.batch == 1:
                    self._ctx.make_current()
                    self._ensure_readback_pbos(need_aux=True)
                    assert self._pbo_nd is not None
                    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo_comp)
                    GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
                    GL.glBindBuffer(GL.GL_PIXEL_PACK_BUFFER, self._pbo_nd.buf_id)
                    GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT2)
                    GL.glReadPixels(0, 0, self.width, self.height, GL.GL_RGBA, GL.GL_FLOAT, ctypes.c_void_p(0))
                    GL.glBindBuffer(GL.GL_PIXEL_PACK_BUFFER, 0)
                    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
                    self._pbo_nd.copy_to_torch(self._nrm_dep_cuda)
                    self.normals[0].copy_(self._nrm_dep_cuda[..., :3])
                    self.depth[0].copy_(self._nrm_dep_cuda[..., 3])
                else:
                    raise RuntimeError("unproject() without explicit depth requires render(..., readback='full') for batch > 1")
            d = self.depth
        else:
            d = depth
        H, W = self.height, self.width
        us = torch.arange(W, device=self.device, dtype=torch.float32) + 0.5
        vs = torch.arange(H, device=self.device, dtype=torch.float32) + 0.5
        vv, uu = torch.meshgrid(vs, us, indexing='ij')
        xn, yn = (uu - self.cx) / self.fx, (vv - self.cy) / self.fy
        if self.cfg.convention == 'robotics':
            loc = torch.stack((torch.ones_like(xn), -xn, -yn), dim=-1)
        elif self.cfg.convention == 'opencv':
            loc = torch.stack((xn, yn, torch.ones_like(xn)), dim=-1)
        else:
            loc = torch.stack((xn, -yn, -torch.ones_like(xn)), dim=-1)
        axis_comp = {'robotics': 0, 'opencv': 2, 'opengl': 2}[self.cfg.convention]
        pts = loc[None] * (d[..., None] / loc[..., axis_comp][None, ..., None].abs())
        q = cam_t[:, 3:7]
        q = q / q.norm(dim=-1, keepdim=True)
        qv = q[:, None, None, :3].expand(-1, H, W, -1)
        qw = q[:, None, None, 3:4]
        t = 2.0 * torch.cross(qv, pts, dim=-1)
        return cam_t[:, None, None, :3] + pts + qw * t + torch.cross(qv, t, dim=-1)

    def __enter__(self) -> 'GlPbrCamera':
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if _GL_CTX is None or not _GL_CTX.alive:
            return
        try:
            _GL_CTX.make_current()
            for cb in self._cuda_gl_bufs:
                cb.delete()
            self._cuda_gl_bufs.clear()
            if self._owned_fbos:
                GL.glDeleteFramebuffers(len(self._owned_fbos), self._owned_fbos)
                self._owned_fbos.clear()
            if self._ms_rbos:
                GL.glDeleteRenderbuffers(len(self._ms_rbos), self._ms_rbos)
                self._ms_rbos.clear()
            if self._owned_texs:
                GL.glDeleteTextures(self._owned_texs)
                self._owned_texs.clear()
            if self._owned_bufs:
                GL.glDeleteBuffers(len(self._owned_bufs), self._owned_bufs)
                self._owned_bufs.clear()
            if self._owned_vaos:
                GL.glDeleteVertexArrays(len(self._owned_vaos), self._owned_vaos)
                self._owned_vaos.clear()
            for pid in self._owned_progs:
                GL.glDeleteProgram(pid)
            self._owned_progs.clear()
        except Exception:
            pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
