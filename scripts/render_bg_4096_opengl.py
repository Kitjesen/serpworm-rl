"""OpenGL 3.3 hardware-instanced renderer for 4,096 real-CAD multi-scenario worms.

Modes:
  * `--interactive`: live 1280x720 GLFW window (WASD/QE fly, left-drag orbit, Space pause/play).
  * `--record` (default headless): offscreen FBO + double-PBO async readback -> `h264_nvenc` MP4.

Reuses all cached assets from `runs/advisor_keynote_2026/`:
  - `_bg_4096_bank_20s.npz`
  - `_v2_cad_bvhs_cache.npz`
  - `_v2_extra_bvhs_4k_cache.npz`
  - `_v2_textures_1024_cache.npz`
"""
from __future__ import annotations

import argparse
import ctypes
import math
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

import glfw
import imageio_ffmpeg
import numpy as np
from OpenGL import GL
from PIL import Image
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = _SCRIPT_DIR.parent
_SRC_DIR = REPO_ROOT / "src"
for _p in (_SCRIPT_DIR, _SRC_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from render_bg_4096_worms import (
    CELL_X,
    CELL_Y,
    GRID_X,
    GRID_Y,
    N_ROBOTS,
    OUT_DIR,
    OUT_FRAMES,
    VID_FPS,
    _build_bay_scenarios,
    _eval_pipe_centerline_torch,
)

# ---------------------------------------------------------------------------
# GLSL 3.30 Shaders (shared golden-hour sun, Rayleigh sky + clouds, ACES)
# ---------------------------------------------------------------------------
_COMMON_GLSL = r"""
const vec3 SUN_D = normalize(vec3(-0.74, 0.44, 0.51));
const vec3 SKY_FOG = vec3(0.84, 0.87, 0.91);

vec3 evalSky(vec3 rd) {
    float z = max(rd.z, 0.0);
    float h_t = pow(clamp(1.0 - z, 0.0, 1.0), 3.2);
    vec3 col = mix(vec3(0.19, 0.44, 0.86), vec3(0.84, 0.87, 0.91), h_t);
    float mu = max(dot(rd, SUN_D), 0.0);
    col += vec3(0.28, 0.20, 0.10) * pow(mu, 8.0);
    col += vec3(1.20, 0.95, 0.65) * pow(mu, 96.0);
    if (rd.z > 0.04) {
        float inv_z = 1.0 / (rd.z + 0.14);
        vec2 c = rd.xy * inv_z * 1.15;
        float f1 = sin(c.x * 1.3 + 0.6 * cos(c.y * 1.1)) * cos(c.y * 1.4 - 0.5 * sin(c.x * 0.9));
        float f2 = sin(c.x * 2.9 - c.y * 2.1 + 1.4) * cos(c.y * 3.1 + c.x * 1.8);
        float dens = clamp(0.42 * f1 + 0.30 * f2 + 0.14, 0.0, 1.0);
        float cl = smoothstep(0.32, 0.88, dens) * smoothstep(0.04, 0.26, rd.z) * 0.55;
        vec3 cCol = vec3(0.86, 0.89, 0.94) + vec3(0.24, 0.18, 0.10) * pow(mu, 4.0);
        col = mix(col, cCol, cl);
    }
    return col;
}

vec3 bounceCol(int sc) {
    if (sc == 0) return vec3(0.70, 0.52, 0.28);
    if (sc == 1) return vec3(0.26, 0.19, 0.12);
    if (sc == 2) return vec3(0.44, 0.40, 0.35);
    if (sc == 3) return vec3(0.18, 0.30, 0.11);
    if (sc == 4) return vec3(0.16, 0.15, 0.14);
    return vec3(0.46, 0.48, 0.52);
}

float _ign4k(vec2 p) {
    return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

vec2 _envBrdfApprox(float rough, float ndv) {
    float c0x = -1.0 * rough + 1.0;
    float c0y = -0.0275 * rough + 0.0425;
    float c0z = -0.572 * rough + 1.04;
    float c0w = 0.022 * rough - 0.04;
    float a004 = min(c0x * c0x, exp2(-9.28 * ndv)) * c0x + c0y;
    return vec2(-1.04 * a004 + c0z, 1.04 * a004 + c0w);
}

float evalShadow(vec3 wPos, vec3 n, mat4 lightVP, sampler2D shMap) {
    vec4 ls = lightVP * vec4(wPos, 1.0);
    vec3 p = ls.xyz / max(ls.w, 1e-6);
    vec3 uvc = p * 0.5 + 0.5;
    if (uvc.x <= 0.01 || uvc.x >= 0.99 || uvc.y <= 0.01 || uvc.y >= 0.99 || uvc.z <= 0.0 || uvc.z >= 1.0) {
        return 1.0;
    }
    float ndl = max(dot(n, SUN_D), 0.0);
    float bias = 0.00028 + 0.00095 * (1.0 - ndl);
    float rot = 6.2831853 * _ign4k(gl_FragCoord.xy);
    float cr = cos(rot), sr = sin(rot);
    float pen = 2.0 / 4096.0;
    float vis = 0.0;
    const float GOLDEN = 2.39996323;
    for (int i = 0; i < 9; ++i) {
        float rr = sqrt((float(i) + 0.5) / 9.0) * pen;
        float ang = float(i) * GOLDEN;
        vec2 o = vec2(cos(ang), sin(ang)) * rr;
        vec2 off = vec2(cr * o.x - sr * o.y, sr * o.x + cr * o.y);
        float d = texture(shMap, uvc.xy + off).r;
        vis += (uvc.z - bias <= d) ? 1.0 : 0.0;
    }
    vis *= (1.0 / 9.0);
    float edge = min(min(uvc.x, 1.0 - uvc.x), min(uvc.y, 1.0 - uvc.y));
    float fade = smoothstep(0.01, 0.05, edge);
    return mix(1.0, vis, fade);
}

vec3 evalGGX(vec3 albedo, float metal, float rough, vec3 n_raw, vec3 v, float sun_sh, float ao, vec3 bc) {
    vec3 n = normalize(n_raw);
    float ndv = max(dot(n, v), 1e-4);
    float ndl = max(dot(n, SUN_D), 0.0);
    vec3 h = normalize(SUN_D + v);
    float ndh = max(dot(n, h), 0.0);
    float vdh = max(dot(v, h), 0.0);
    float r = clamp(rough, 0.045, 1.0);
    float a = r * r;
    float a2 = a * a;
    float dn = ndh * ndh * (a2 - 1.0) + 1.0;
    float D = a2 / max(3.14159265 * dn * dn, 1e-6);
    float k = ((r + 1.0) * (r + 1.0)) * 0.125;
    float G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
    vec3 f0 = mix(vec3(0.04), albedo, metal);
    vec3 F = f0 + (1.0 - f0) * pow(1.0 - vdh, 5.0);
    // Multi-scattering GGX energy compensation (aligned with GlPbrCamera)
    vec2 dfg = _envBrdfApprox(r, ndv);
    float Ess = clamp(dfg.x + dfg.y, 1e-4, 1.0);
    float Ems = 1.0 - Ess;
    vec3 Favg = f0 + (vec3(1.0) - f0) * (1.0 / 21.0);
    vec3 Fms = f0 * Favg / max(vec3(1e-4), vec3(1.0) - Favg * Ems);
    vec3 spec = F * (D * G) / max(4.0 * ndv * ndl, 1e-4) * (vec3(1.0) + f0 * (Ems / Ess));
    vec3 kd = max(vec3(0.0), (1.0 - F - Fms * Ems) * (1.0 - metal));
    vec3 sunRad = vec3(1.00, 0.90, 0.72) * (3.10 * ndl * sun_sh);
    vec3 direct = (kd * albedo * 0.3183099 + spec) * sunRad;
    float hemi = 0.5 + 0.5 * n.z;
    vec3 bounce = bc * (0.20 * max(0.0, -n.z) * (1.0 - metal));
    vec3 ambIrr = (vec3(0.42, 0.60, 0.88) * (0.58 * hemi) + bc * (0.42 * (1.0 - hemi)) + bounce) * ao;
    vec3 amb = albedo * (1.0 - metal) * ambIrr;
    vec3 rDir = reflect(-v, n);
    vec3 skyRefl = (rDir.z >= 0.0) ? evalSky(rDir) : bc * 0.50;
    vec3 spec_ibl = (f0 * dfg.x + vec3(dfg.y)) + Fms * Ems;
    vec3 ibl = skyRefl * spec_ibl * ((1.0 - 0.55 * r) * (0.45 + 0.55 * ao));
    return direct + amb + ibl;
}

vec3 acesSrgb(vec3 col) {
    col = clamp((col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14), 0.0, 1.0);
    return pow(col, vec3(1.0 / 2.2));
}
"""

_SKY_VS = r"""#version 330 core
out vec2 vNdc;
void main() {
    vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    vNdc = p;
    gl_Position = vec4(p, 0.9999, 1.0);
}
"""

_SKY_FS = "#version 330 core\n" + _COMMON_GLSL + r"""
in vec2 vNdc;
out vec4 FragColor;
uniform vec3 uRight;
uniform vec3 uUp;
uniform vec3 uFwd;
uniform float uAspect;
uniform float uTanHalf;
uniform float uFlipY;
void main() {
    float ny = vNdc.y * uFlipY;
    vec3 rd = normalize(uFwd + uRight * (vNdc.x * uAspect * uTanHalf) + uUp * (ny * uTanHalf));
    vec3 col = evalSky(rd);
    FragColor = vec4(col, 1.0);
}
"""

_GROUND_VS = r"""#version 330 core
layout(location = 0) in vec3 aPos;
uniform mat4 uVP;
out vec3 vWPos;
void main() {
    vWPos = aPos;
    gl_Position = uVP * vec4(aPos, 1.0);
}
"""

_GROUND_FS = "#version 330 core\n" + _COMMON_GLSL + r"""
in vec3 vWPos;
out vec4 FragColor;
uniform usampler2D uBaySc;
uniform sampler2DArray uTexAlbRgh;
uniform sampler2DArray uTexNrm;
uniform sampler2D uShadowMap;
uniform mat4 uLightVP;
uniform vec3 uEye;
uniform vec2 uGridOrigin;
uniform vec2 uCellSize;

float biomeFreq(int b) {
    if (b == 0) return 1.15;
    if (b == 1) return 1.35;
    if (b == 2) return 2.30;
    if (b == 3) return 1.50;
    if (b == 4) return 1.05;
    return 0.85;
}

void main() {
    vec3 gp = vWPos;
    float tDist = length(gp - uEye);
    vec3 v = normalize(uEye - gp);
    int bix = int(floor((gp.x - uGridOrigin.x) / uCellSize.x));
    int biy = int(floor((gp.y - uGridOrigin.y) / uCellSize.y));

    vec3 alb = vec3(0.54, 0.55, 0.57);
    float rgh = 0.82;
    float metal = 0.0;
    vec3 tn = vec3(0.0, 0.0, 1.0);
    vec3 bc = vec3(0.46, 0.48, 0.52);
    float ao = 1.0;

    if (bix >= 0 && bix < 64 && biy >= 0 && biy < 64) {
        int sc = int(texelFetch(uBaySc, ivec2(bix, biy), 0).r);
        bc = bounceCol(sc);
        float lx = gp.x - (uGridOrigin.x + float(bix) * uCellSize.x);
        float ly = gp.y - (uGridOrigin.y + float(biy) * uCellSize.y);
        float lx_c = lx - 0.5 * uCellSize.x;
        float ly_c = ly - 0.5 * uCellSize.y;
        float edgeRaw = min(min(lx, uCellSize.x - lx), min(ly, uCellSize.y - ly));
        float nrmFade = exp(-tDist * 0.016);
        int biome = (sc >= 5) ? 5 : sc;
        float freq = biomeFreq(biome);
        vec2 uv0 = gp.xy * freq;
        vec2 uv1 = vec2(gp.x * 0.80 - gp.y * 0.60, gp.x * 0.60 + gp.y * 0.80) * (freq * 0.27);
        vec4 ar0 = texture(uTexAlbRgh, vec3(uv0, float(biome)));
        vec4 ar1 = texture(uTexAlbRgh, vec3(uv1, float(biome)));
        alb = mix(ar0.rgb, ar1.rgb, 0.35);
        rgh = mix(ar0.a, ar1.a, 0.28);
        vec3 nS = texture(uTexNrm, vec3(uv0, float(biome))).rgb;
        tn = normalize(vec3(nS.xy * nrmFade, mix(1.0, nS.z, nrmFade)));

        if (sc >= 5) {
            float jx = gp.x * 2.0 - floor(gp.x * 2.0 + 0.5);
            float jy = gp.y * 2.0 - floor(gp.y * 2.0 + 0.5);
            float joint = 1.0 - smoothstep(0.004, 0.022, min(abs(jx), abs(jy)));
            alb *= 1.0 - 0.24 * joint * nrmFade;
            rgh = clamp(rgh + 0.08 * joint * nrmFade, 0.62, 0.94);
            if (edgeRaw < 0.016) {
                float cb = smoothstep(0.016, 0.004, edgeRaw) * exp(-tDist * 0.022);
                alb = mix(alb, vec3(0.24, 0.26, 0.29), cb);
                metal = 0.36 * cb;
                rgh = mix(rgh, 0.44, cb);
            }
        } else {
            alb *= 0.88 + 0.22 * (0.5 + 0.5 * sin(gp.x * 0.18 + 0.9 * cos(gp.y * 0.22)));
            if (sc == 0) {
                alb *= 0.87;
                float rip = gp.x * 50.0 + 2.6 * sin(gp.y * 2.8 + 0.7 * cos(gp.x * 1.6)) + 1.4 * sin(gp.x * 3.7 - gp.y * 3.1);
                float rm = 0.68 + 0.32 * sin(gp.y * 3.9 + gp.x * 2.3);
                float rip_x = (cos(rip) + 0.42 * cos(2.0 * rip)) * rm * 0.135 * nrmFade;
                float rip_y = cos(rip) * rm * (7.28 * cos(gp.y * 2.8) - 4.34 * cos(gp.x * 3.7 - gp.y * 3.1)) * 0.0030 * nrmFade;
                tn = normalize(tn + vec3(rip_x, rip_y, 0.0));
                alb *= 0.962 + 0.048 * sin(rip) * rm * nrmFade;
                rgh = clamp(rgh + 0.020 * sin(rip) * rm, 0.72, 0.96);
            } else if (sc == 2) {
                float subF = 1.0 - smoothstep(19.0, 26.0, tDist);
                alb *= 1.0 - 0.24 * subF;
            } else if (sc == 3) {
                float closeG = 1.0 - smoothstep(20.0, 28.0, tDist);
                float humusM = 0.76 + 0.38 * (0.5 + 0.5 * sin(gp.x * 3.7 + cos(gp.y * 4.3)));
                vec3 humus = vec3(0.038, 0.052, 0.022) * humusM;
                alb = mix(alb, humus, 0.86 * closeG);
                rgh = mix(rgh, 0.92, 0.5 * closeG);
            } else if (sc == 4 && rgh < 0.28) {
                rgh = 0.045;
                alb *= 0.76;
            }
            if (edgeRaw < 0.030) {
                float curbF = exp(-tDist * 0.022);
                ao *= 1.0 - 0.28 * smoothstep(0.030, 0.014, edgeRaw) * curbF;
                if (edgeRaw < 0.015) {
                    float cb = smoothstep(0.015, 0.004, edgeRaw) * curbF;
                    alb = mix(alb, vec3(0.24, 0.26, 0.29), cb);
                    metal = 0.36 * cb;
                    rgh = mix(rgh, 0.44, cb);
                }
            }
        }

        if (sc == 9 && lx_c >= -1.35 && lx_c <= 1.20 && abs(ly_c) < 0.36) {
            float zDeck = clamp((1.20 - lx_c) * 0.1227846, 0.0, 0.32);
            ao *= 0.50 + 0.50 * smoothstep(0.0, 0.32, zDeck);
        } else if (sc >= 5 && sc <= 8 && lx_c >= -1.55 && lx_c <= 0.48 && abs(ly_c) < 0.18) {
            float dWall = (abs(ly_c) - 0.132) / 0.048;
            float wallSh = exp(-dWall * dWall);
            float centerRef = exp(-(ly_c * ly_c) / 0.005);
            ao *= (1.0 - 0.14 * wallSh) * (1.0 + 0.04 * centerRef);
        }
    } else {
        float gxF = abs(gp.x * 0.25 - floor(gp.x * 0.25 + 0.5));
        float gyF = abs(gp.y * 0.25 - floor(gp.y * 0.25 + 0.5));
        float seam = 1.0 - clamp(min(gxF, gyF) / 0.015, 0.0, 1.0);
        float cB = 0.54 - 0.07 * seam * exp(-tDist * 0.012);
        alb = vec3(cB, cB + 0.012, cB + 0.028);
    }

    float vis = evalShadow(gp + vec3(0.0, 0.0, 0.002), tn, uLightVP, uShadowMap);
    float sunSh = mix(0.08, 1.0, vis);
    vec3 col = evalGGX(alb, metal, rgh, tn, v, sunSh, ao, bc);
    float fog = 1.0 - exp(-pow(tDist / 255.0, 1.7));
    col = mix(col, SKY_FOG, fog);
    FragColor = vec4(col, 1.0);
}
"""

_MESH_VS = r"""#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNrm;
layout(location = 2) in float aMatId;
layout(location = 3) in vec4 iM0;
layout(location = 4) in vec4 iM1;
layout(location = 5) in vec4 iM2;
layout(location = 6) in vec4 iM3;
uniform mat4 uVP;
out vec3 vWPos;
out vec3 vWNrm;
flat out int vMatId;
void main() {
    mat4 M = mat4(iM0, iM1, iM2, iM3);
    vec4 wp = M * vec4(aPos, 1.0);
    vWPos = wp.xyz;
    float invSx2 = 1.0 / max(dot(iM0.xyz, iM0.xyz), 1e-6);
    vWNrm = mat3(iM0.xyz * invSx2, iM1.xyz, iM2.xyz) * aNrm;
    vMatId = int(aMatId + 0.5);
    gl_Position = uVP * wp;
}
"""

_MESH_FS = "#version 330 core\n" + _COMMON_GLSL + r"""
in vec3 vWPos;
in vec3 vWNrm;
flat in int vMatId;
out vec4 FragColor;
uniform vec3 uEye;
uniform int uForceMat;
uniform mat4 uLightVP;
uniform sampler2D uShadowMap;
uniform usampler2D uBaySc;
uniform vec2 uGridOrigin;
uniform vec2 uCellSize;

void lookupMat(int m, out vec3 alb, out float metal, out float rgh) {
    if (m == 0)      { alb = vec3(0.042, 0.046, 0.054); metal = 0.28; rgh = 0.35; }
    else if (m == 1) { alb = vec3(0.036, 0.038, 0.044); metal = 0.18; rgh = 0.40; }
    else if (m == 2) { alb = vec3(0.110, 0.080, 0.160); metal = 0.55; rgh = 0.28; }
    else if (m == 3) { alb = vec3(0.760, 0.790, 0.830); metal = 0.90; rgh = 0.22; }
    else if (m == 4) { alb = vec3(0.820, 0.620, 0.220); metal = 0.92; rgh = 0.20; }
    else if (m == 5) { alb = vec3(0.840, 0.860, 0.900); metal = 0.94; rgh = 0.16; }
    else if (m == 6) { alb = vec3(0.022, 0.024, 0.026); metal = 0.00; rgh = 0.82; }
    else if (m == 7) { alb = vec3(0.060, 0.080, 0.110); metal = 0.10; rgh = 0.42; }
    else if (m == 8) { alb = vec3(0.030, 0.032, 0.036); metal = 0.02; rgh = 0.78; }
    else if (m == 9) { alb = vec3(0.050, 0.160, 0.110); metal = 0.22; rgh = 0.38; }
    else if (m == 10){ alb = vec3(0.580, 0.610, 0.660); metal = 0.82; rgh = 0.24; }
    else if (m == 11){ alb = vec3(0.012, 0.018, 0.030); metal = 0.22; rgh = 0.03; }
    else if (m == 12){ alb = vec3(0.068, 0.072, 0.078); metal = 0.04; rgh = 0.62; }
    else if (m == 13){ alb = vec3(0.045, 0.048, 0.054); metal = 0.35; rgh = 0.42; }
    else if (m == 14){ alb = vec3(0.780, 0.810, 0.850); metal = 0.92; rgh = 0.22; }
    else if (m == 15){ alb = vec3(0.920, 0.940, 0.970); metal = 0.98; rgh = 0.06; }
    else if (m == 16){ alb = vec3(0.110, 0.125, 0.145); metal = 0.72; rgh = 0.38; }
    else if (m == 17){ alb = vec3(0.640, 0.675, 0.720); metal = 0.88; rgh = 0.24; }
    else if (m == 18){ alb = vec3(0.450, 0.462, 0.480); metal = 0.00; rgh = 0.82; }
    else if (m == 19){ alb = vec3(0.285, 0.298, 0.318); metal = 0.04; rgh = 0.80; }
    else if (m == 20){ alb = vec3(0.140, 0.130, 0.120); metal = 0.00; rgh = 0.82; }
    else if (m == 21){ alb = vec3(0.260, 0.240, 0.220); metal = 0.00; rgh = 0.76; }
    else if (m == 22){ alb = vec3(0.360, 0.300, 0.230); metal = 0.00; rgh = 0.78; }
    else if (m == 23){ alb = vec3(0.420, 0.310, 0.200); metal = 0.00; rgh = 0.80; }
    else if (m == 24){ alb = vec3(0.520, 0.480, 0.420); metal = 0.00; rgh = 0.74; }
    else if (m == 25){ alb = vec3(0.048, 0.135, 0.028); metal = 0.00; rgh = 0.64; }
    else if (m == 26){ alb = vec3(0.082, 0.185, 0.040); metal = 0.00; rgh = 0.62; }
    else if (m == 27){ alb = vec3(0.125, 0.215, 0.048); metal = 0.00; rgh = 0.68; }
    else if (m == 28){ alb = vec3(0.175, 0.195, 0.068); metal = 0.00; rgh = 0.72; }
    else if (m == 29){ alb = vec3(0.095, 0.062, 0.036); metal = 0.00; rgh = 0.92; }
    else if (m == 30){ alb = vec3(0.145, 0.098, 0.058); metal = 0.00; rgh = 0.90; }
    else if (m == 31){ alb = vec3(0.215, 0.162, 0.106); metal = 0.00; rgh = 0.88; }
    else             { alb = vec3(0.036, 0.042, 0.052); metal = 0.84; rgh = 0.19; }
}

void main() {
    int mid = (uForceMat >= 0) ? uForceMat : vMatId;
    vec3 alb; float metal; float rgh;
    lookupMat(mid, alb, metal, rgh);
    vec3 toEye = uEye - vWPos;
    float tDist = length(toEye);
    vec3 v = toEye / max(tDist, 1e-5);
    vec3 n = normalize(vWNrm);
    if (dot(n, v) < 0.0) n = -n;
    if (mid == 1 && tDist < 16.0) {
        float w1 = sin((vWPos.x + vWPos.y) * 520.0);
        float w2 = sin((vWPos.x - vWPos.y) * 520.0);
        float twill = 0.5 + 0.5 * w1 * w2;
        alb *= 0.88 + 0.24 * twill;
        rgh = clamp(rgh - 0.06 * twill, 0.24, 0.50);
    }
    float ao = 1.0;
    vec3 sss = vec3(0.0);
    if (mid >= 25 && mid <= 28) {
        ao = 0.34 + 0.66 * smoothstep(0.0, 0.095, vWPos.z);
        float back = pow(max(dot(-v, SUN_D), 0.0), 3.0) * smoothstep(0.025, 0.095, vWPos.z);
        sss = vec3(0.28, 0.44, 0.08) * back;
    } else if ((mid >= 20 && mid <= 24) || (mid >= 29 && mid <= 31)) {
        ao = 0.50 + 0.50 * smoothstep(0.0, 0.026, vWPos.z);
    } else {
        ao = 0.70 + 0.30 * smoothstep(0.0, 0.10, vWPos.z);
    }
    int bix = int(floor((vWPos.x - uGridOrigin.x) / uCellSize.x));
    int biy = int(floor((vWPos.y - uGridOrigin.y) / uCellSize.y));
    int sc = (bix >= 0 && bix < 64 && biy >= 0 && biy < 64) ? int(texelFetch(uBaySc, ivec2(bix, biy), 0).r) : 5;
    float sunSh = (mid >= 25 && mid <= 28) ? 1.0 : mix(0.14, 1.0, evalShadow(vWPos + n * 0.002, n, uLightVP, uShadowMap));
    vec3 col = evalGGX(alb, metal, rgh, n, v, sunSh, ao, bounceCol(sc)) + sss;
    float fog = min(0.70, 1.0 - exp(-pow(tDist / 255.0, 1.7)));
    col = mix(col, SKY_FOG, fog);
    FragColor = vec4(col, 1.0);
}
"""

_GLASS_FS = "#version 330 core\n" + _COMMON_GLSL + r"""
in vec3 vWPos;
in vec3 vWNrm;
flat in int vMatId;
out vec4 FragColor;
uniform vec3 uEye;
void main() {
    vec3 toEye = uEye - vWPos;
    float tDist = length(toEye);
    vec3 v = toEye / max(tDist, 1e-5);
    vec3 n = normalize(vWNrm);
    if (dot(n, v) < 0.0) n = -n;
    float ndv = clamp(abs(dot(n, v)), 0.0, 1.0);
    float fres = 0.075 + 0.925 * pow(1.0 - ndv, 4.2);
    vec3 rDir = reflect(-v, n);
    vec3 refl = (rDir.z >= 0.0) ? evalSky(rDir) : vec3(0.46, 0.50, 0.56) * 0.58;
    vec3 h = normalize(SUN_D + v);
    float ndh = max(dot(n, h), 0.0);
    float a = 0.030 * 0.030;
    float a2 = a * a;
    float dn = ndh * ndh * (a2 - 1.0) + 1.0;
    float D = a2 / max(3.14159265 * dn * dn, 1e-6);
    float ndl = max(dot(n, SUN_D), 0.0);
    vec3 spec = vec3(1.0, 0.92, 0.78) * min(14.0, fres * D * 0.22 * ndl);
    float fog = min(0.70, 1.0 - exp(-pow(tDist / 255.0, 1.7)));
    float a_eff = 1.0 - (1.0 - fres) * (1.0 - fog);
    vec3 rgb_out = (refl * fres + spec) * (1.0 - fog) + SKY_FOG * fog;
    FragColor = vec4(rgb_out, a_eff);
}
"""

_SHADOW_VS = r"""#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 3) in vec4 iM0;
layout(location = 4) in vec4 iM1;
layout(location = 5) in vec4 iM2;
layout(location = 6) in vec4 iM3;
uniform mat4 uLightVP;
void main() {
    mat4 M = mat4(iM0, iM1, iM2, iM3);
    gl_Position = uLightVP * (M * vec4(aPos, 1.0));
}
"""

_SHADOW_FS = r"""#version 330 core
void main() {}
"""

_TONEMAP_FS = "#version 330 core\n" + _COMMON_GLSL + r"""
uniform sampler2D uColorTex;
uniform int uWidth;
uniform int uHeight;
out vec4 FragColor;
void main() {
    ivec2 tc = ivec2(int(gl_FragCoord.x), int(gl_FragCoord.y));
    vec3 hdr = texelFetch(uColorTex, tc, 0).rgb;
    float vx = 2.0 * (float(tc.x) / float(uWidth)) - 1.0;
    float vy = 2.0 * (float(uHeight - 1 - tc.y) / float(uHeight)) - 1.0;
    float vig = 0.94 + 0.06 * clamp(1.0 - 0.48 * (vx * vx + vy * vy), 0.0, 1.0);
    FragColor = vec4(acesSrgb(hdr * (1.06 * vig)), 1.0);
}
"""


_NV12_VS = r"""#version 330 core
void main() {
    vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
    gl_Position = vec4(p, 0.0, 1.0);
}
"""

_NV12_FS = "#version 330 core\n" + _COMMON_GLSL + r"""
uniform sampler2D uColorTex;
uniform int uWidth;
uniform int uHeight;
out float FragOut;

vec3 tonemapPix(ivec2 tc) {
    vec3 hdr = texelFetch(uColorTex, tc, 0).rgb;
    float vx = 2.0 * (float(tc.x) / float(uWidth)) - 1.0;
    float vy = 2.0 * (float(uHeight - 1 - tc.y) / float(uHeight)) - 1.0;
    float vig = 0.94 + 0.06 * clamp(1.0 - 0.48 * (vx * vx + vy * vy), 0.0, 1.0);
    return acesSrgb(hdr * (1.06 * vig));
}

void main() {
    int ix = int(gl_FragCoord.x);
    int iy = int(gl_FragCoord.y);
    if (iy < uHeight) {
        int src_y = uHeight - 1 - iy;
        vec3 rgb = tonemapPix(ivec2(ix, src_y));
        float y = (16.0 + 219.0 * (0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b)) / 255.0;
        FragOut = clamp(y, 16.0 / 255.0, 235.0 / 255.0);
    } else {
        int uv_y = iy - uHeight;
        int bx = (ix >> 1) << 1;
        int sy0 = uHeight - 1 - (uv_y << 1);
        int sy1 = uHeight - 2 - (uv_y << 1);
        vec3 c00 = tonemapPix(ivec2(bx,     sy0));
        vec3 c10 = tonemapPix(ivec2(bx + 1, sy0));
        vec3 c01 = tonemapPix(ivec2(bx,     sy1));
        vec3 c11 = tonemapPix(ivec2(bx + 1, sy1));
        vec3 rgb = 0.25 * (c00 + c10 + c01 + c11);
        float v;
        if ((ix & 1) == 0) {
            v = (128.0 + 224.0 * (-0.114572 * rgb.r - 0.385428 * rgb.g + 0.5 * rgb.b)) / 255.0;
        } else {
            v = (128.0 + 224.0 * (0.5 * rgb.r - 0.454153 * rgb.g - 0.045847 * rgb.b)) / 255.0;
        }
        FragOut = clamp(v, 16.0 / 255.0, 240.0 / 255.0);
    }
}
"""


def _compile_program(vs_src: str, fs_src: str) -> int:
    vs = GL.glCreateShader(GL.GL_VERTEX_SHADER)
    GL.glShaderSource(vs, vs_src)
    GL.glCompileShader(vs)
    if not GL.glGetShaderiv(vs, GL.GL_COMPILE_STATUS):
        raise RuntimeError("VS compile error:\n" + GL.glGetShaderInfoLog(vs).decode())
    fs = GL.glCreateShader(GL.GL_FRAGMENT_SHADER)
    GL.glShaderSource(fs, fs_src)
    GL.glCompileShader(fs)
    if not GL.glGetShaderiv(fs, GL.GL_COMPILE_STATUS):
        raise RuntimeError("FS compile error:\n" + GL.glGetShaderInfoLog(fs).decode())
    prog = GL.glCreateProgram()
    GL.glAttachShader(prog, vs)
    GL.glAttachShader(prog, fs)
    GL.glLinkProgram(prog)
    if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
        raise RuntimeError("Program link error:\n" + GL.glGetProgramInfoLog(prog).decode())
    GL.glDeleteShader(vs)
    GL.glDeleteShader(fs)
    return int(prog)


class _InstancedMesh:
    def __init__(self, verts: np.ndarray, max_instances: int) -> None:
        self.vert_count = int(verts.shape[0])
        self.vao = GL.glGenVertexArrays(1)
        self.vbo = GL.glGenBuffers(1)
        self.ibo = GL.glGenBuffers(1)
        self.max_instances = max(1, int(max_instances))
        self._interop_api = None
        self._interop_res = ctypes.c_void_p(0)
        self.interop_ok = False

        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, verts.nbytes, verts, GL.GL_STATIC_DRAW)
        stride = 7 * 4
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(1)
        GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(12))
        GL.glEnableVertexAttribArray(2)
        GL.glVertexAttribPointer(2, 1, GL.GL_FLOAT, GL.GL_FALSE, stride, ctypes.c_void_p(24))

        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.ibo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, self.max_instances * 64, None, GL.GL_DYNAMIC_DRAW)
        for col_i in range(4):
            loc = 3 + col_i
            GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribPointer(loc, 4, GL.GL_FLOAT, GL.GL_FALSE, 64, ctypes.c_void_p(col_i * 16))
            GL.glVertexAttribDivisor(loc, 1)
        GL.glBindVertexArray(0)

    def _ensure_cap(self, n: int) -> None:
        if n <= self.max_instances:
            return
        self.max_instances = n
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.ibo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, self.max_instances * 64, None, GL.GL_DYNAMIC_DRAW)

    def upload(self, mats_col_major: np.ndarray) -> int:
        n = int(mats_col_major.shape[0])
        if n <= 0:
            return 0
        self._ensure_cap(n)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self.ibo)
        # Buffer orphaning prevents implicit GPU stall without CUDA-GL interop flush overhead
        GL.glBufferData(GL.GL_ARRAY_BUFFER, self.max_instances * 64, None, GL.GL_DYNAMIC_DRAW)
        GL.glBufferSubData(GL.GL_ARRAY_BUFFER, 0, mats_col_major.nbytes, mats_col_major)
        return n

    def draw_uploaded(self, n: int) -> None:
        if n <= 0:
            return
        GL.glBindVertexArray(self.vao)
        GL.glDrawArraysInstanced(GL.GL_TRIANGLES, 0, self.vert_count, n)

    def draw(self, mats_col_major: np.ndarray) -> None:
        n = self.upload(mats_col_major)
        self.draw_uploaded(n)


def _extract_bvh_verts(
    tris: np.ndarray,
    t_start: int,
    t_end: int,
    smooth_nrms: np.ndarray | None = None,
    force_mat: int | None = None,
) -> np.ndarray:
    """Convert packed BVH `[F, 12]` int32 slice into `[F*3, 7]` (`pos3, nrm3, mat_id`)."""
    t = tris[t_start:t_end]
    v0 = np.ascontiguousarray(t[:, 0:3]).view(np.float32)
    e1 = np.ascontiguousarray(t[:, 4:7]).view(np.float32)
    e2 = np.ascontiguousarray(t[:, 8:11]).view(np.float32)
    v1 = v0 + e1
    v2 = v0 + e2
    if smooth_nrms is not None:
        nrm = smooth_nrms[t_start:t_end].reshape(-1, 3, 3)
    else:
        fn = np.cross(e1, e2)
        fn /= np.maximum(np.linalg.norm(fn, axis=-1, keepdims=True), 1e-8)
        nrm = np.repeat(fn[:, None, :], 3, axis=1)
    if force_mat is not None:
        mid = np.full((t.shape[0], 3, 1), float(force_mat), dtype=np.float32)
    else:
        m = t[:, 7].astype(np.float32)
        mid = np.repeat(m[:, None, None], 3, axis=1)
    pos = np.stack([v0, v1, v2], axis=1)
    out = np.concatenate([pos, nrm.astype(np.float32), mid], axis=-1).reshape(-1, 7)
    return np.ascontiguousarray(out, dtype=np.float32)


def _build_capsule_proxy_verts(sides: int = 10, radius: float = 0.062, length: float = 0.090) -> np.ndarray:
    angs = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    ca, sa = np.cos(angs), np.sin(angs)
    hx = 0.5 * length
    rows = []
    for j in range(sides):
        jn = (j + 1) % sides
        p0 = np.array([-hx, radius * ca[j], radius * sa[j]], dtype=np.float32)
        p1 = np.array([+hx, radius * ca[j], radius * sa[j]], dtype=np.float32)
        p2 = np.array([+hx, radius * ca[jn], radius * sa[jn]], dtype=np.float32)
        p3 = np.array([-hx, radius * ca[jn], radius * sa[jn]], dtype=np.float32)
        n0 = np.array([0.0, ca[j], sa[j]], dtype=np.float32)
        n1 = np.array([0.0, ca[jn], sa[jn]], dtype=np.float32)
        for p, n in ((p0, n0), (p1, n0), (p2, n1), (p0, n0), (p2, n1), (p3, n1)):
            rows.append(np.concatenate([p, n, [0.0]]).astype(np.float32))
    return np.asarray(rows, dtype=np.float32)


def _quats_to_gl_mats(pos: np.ndarray, q: np.ndarray, sx: np.ndarray | None = None) -> np.ndarray:
    """Build column-major OpenGL `mat4` array `[N, 16]` from `pos [N, 3]` and xyzw `q [N, 4]`."""
    n = pos.shape[0]
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    M = np.zeros((n, 4, 4), dtype=np.float32)
    scale_x = 1.0 if sx is None else sx
    # Column-major storage: M[:, col, row]
    M[:, 0, 0] = (1.0 - 2.0 * (yy + zz)) * scale_x
    M[:, 0, 1] = (2.0 * (xy + wz)) * scale_x
    M[:, 0, 2] = (2.0 * (xz - wy)) * scale_x
    M[:, 1, 0] = 2.0 * (xy - wz)
    M[:, 1, 1] = 1.0 - 2.0 * (xx + zz)
    M[:, 1, 2] = 2.0 * (yz + wx)
    M[:, 2, 0] = 2.0 * (xz + wy)
    M[:, 2, 1] = 2.0 * (yz - wx)
    M[:, 2, 2] = 1.0 - 2.0 * (xx + yy)
    M[:, 3, 0] = pos[:, 0]
    M[:, 3, 1] = pos[:, 1]
    M[:, 3, 2] = pos[:, 2]
    M[:, 3, 3] = 1.0
    return M.reshape(n, 16)


def _translations_to_gl_mats(pts: np.ndarray) -> np.ndarray:
    n = pts.shape[0]
    M = np.zeros((n, 4, 4), dtype=np.float32)
    M[:, 0, 0] = 1.0
    M[:, 1, 1] = 1.0
    M[:, 2, 2] = 1.0
    M[:, 3, 0:3] = pts
    M[:, 3, 3] = 1.0
    return M.reshape(n, 16)


def _look_at_vp(
    eye: np.ndarray,
    tgt: np.ndarray,
    fov_y_deg: float,
    aspect: float,
    znear: float = 0.08,
    zfar: float = 480.0,
    flip_y: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    fwd = tgt - eye
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-8)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    right = np.cross(fwd, world_up)
    right = right / max(float(np.linalg.norm(right)), 1e-8)
    up = np.cross(right, fwd)

    V = np.eye(4, dtype=np.float32)
    V[0, :3] = right
    V[1, :3] = up
    V[2, :3] = -fwd
    V[0, 3] = -float(np.dot(right, eye))
    V[1, 3] = -float(np.dot(up, eye))
    V[2, 3] = float(np.dot(fwd, eye))

    tan_half = math.tan(0.5 * math.radians(fov_y_deg))
    f = 1.0 / tan_half
    P = np.zeros((4, 4), dtype=np.float32)
    P[0, 0] = f / aspect
    P[1, 1] = -f if flip_y else f
    P[2, 2] = (zfar + znear) / (znear - zfar)
    P[2, 3] = (2.0 * zfar * znear) / (znear - zfar)
    P[3, 2] = -1.0
    VP = np.ascontiguousarray((P @ V).T, dtype=np.float32)  # column-major for glUniformMatrix4fv(transpose=False)
    return VP, right, up, fwd, tan_half


def _quat_rotate_vec_np(q: np.ndarray, v: tuple[float, float, float]) -> np.ndarray:
    """Rotate constant 3-vector `v` by batch of xyzw quaternions `q [N, 4]`."""
    qx, qy, qz, qw = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    rx = vx + qw * tx + (qy * tz - qz * ty)
    ry = vy + qw * ty + (qz * tx - qx * tz)
    rz = vz + qw * tz + (qx * ty - qy * tx)
    return np.stack((rx, ry, rz), axis=-1).astype(np.float32)


def _ortho_light_vp(
    center: np.ndarray,
    sun_d: np.ndarray,
    half_ext: float = 28.0,
    znear: float = 1.0,
    zfar: float = 120.0,
) -> np.ndarray:
    """Column-major orthographic light VP matrix for directional sun shadow mapping."""
    eye = center + sun_d * 60.0
    fwd = center - eye
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-8)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    right = np.cross(fwd, world_up)
    right = right / max(float(np.linalg.norm(right)), 1e-8)
    up = np.cross(right, fwd)

    V = np.eye(4, dtype=np.float32)
    V[0, :3] = right
    V[1, :3] = up
    V[2, :3] = -fwd
    V[0, 3] = -float(np.dot(right, eye))
    V[1, 3] = -float(np.dot(up, eye))
    V[2, 3] = float(np.dot(fwd, eye))

    P = np.zeros((4, 4), dtype=np.float32)
    P[0, 0] = 1.0 / half_ext
    P[1, 1] = 1.0 / half_ext
    P[2, 2] = -2.0 / (zfar - znear)
    P[2, 3] = -(zfar + znear) / (zfar - znear)
    P[3, 3] = 1.0
    return np.ascontiguousarray((P @ V).T, dtype=np.float32)


def _quat_mid_np(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    d = np.sum(qa * qb, axis=-1, keepdims=True)
    qm = qa + np.where(d < 0.0, -qb, qb)
    qm /= np.maximum(np.linalg.norm(qm, axis=-1, keepdims=True), 1e-8)
    return qm


def _pick_nv12_encoder_args(ffmpeg_exe: str, width: int, height: int) -> tuple[list[str], str]:
    probe_cmd = [
        ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c=black:s={width}x{height}:d=0.04",
        "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "19",
        "-profile:v", "high", "-level", "5.1", "-pix_fmt", "nv12", "-f", "null", "-",
    ]
    try:
        rc = subprocess.run(probe_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15).returncode
    except Exception:
        rc = -1
    if rc == 0:
        return [
            "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "19",
            "-b:v", "0", "-maxrate", "45M", "-bufsize", "90M",
            "-profile:v", "high", "-level", "5.1", "-pix_fmt", "nv12",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
            "-movflags", "+faststart",
        ], "h264_nvenc(nv12)"
    return [
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-profile:v", "high", "-level", "5.1", "-pix_fmt", "yuv420p",
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        "-movflags", "+faststart",
    ], "libx264"


def _nv12_to_rgb_u8(nv12: np.ndarray, width: int, height: int) -> np.ndarray:
    """Exact limited-range BT.709 NV12 `[H*3//2, W]` -> RGB `[H, W, 3]` uint8."""
    y = nv12[:height, :].astype(np.float32)
    uv = nv12[height:, :].reshape(height // 2, width // 2, 2).astype(np.float32)
    u = np.repeat(np.repeat(uv[:, :, 0], 2, axis=0), 2, axis=1)
    v = np.repeat(np.repeat(uv[:, :, 1], 2, axis=0), 2, axis=1)
    cy = (y - 16.0) * (255.0 / 219.0)
    cu = (u - 128.0) * (255.0 / 224.0)
    cv = (v - 128.0) * (255.0 / 224.0)
    r = np.clip(cy + 1.5748 * cv + 0.5, 0.0, 255.0)
    g = np.clip(cy - 0.187324 * cu - 0.468124 * cv + 0.5, 0.0, 255.0)
    b = np.clip(cy + 1.8556 * cu + 0.5, 0.0, 255.0)
    return np.stack((r, g, b), axis=-1).astype(np.uint8)


def _frustum_cull_spheres(vp_col_major: np.ndarray, centers: np.ndarray, radius: float = 2.2) -> np.ndarray:
    """Exact normalized 6-plane Euclidean sphere-frustum test from column-major OpenGL VP matrix."""
    M = vp_col_major.T  # row-major P @ V
    planes = np.stack([
        M[3] + M[0],  # left
        M[3] - M[0],  # right
        M[3] + M[1],  # bottom (or top if flip_y)
        M[3] - M[1],  # top (or bottom if flip_y)
        M[3] + M[2],  # near
        M[3] - M[2],  # far
    ], axis=0)
    n_len = np.maximum(np.linalg.norm(planes[:, :3], axis=-1, keepdims=True), 1e-8)
    planes = planes / n_len
    signed_dist = centers @ planes[:, :3].T + planes[:, 3][None, :]
    return np.all(signed_dist >= -float(radius), axis=-1)


def _compute_pose_frame(
    fi: int,
    n_frames_total: int,
    pos_bank_t: torch.Tensor,
    quat_bank_t: torch.Tensor,
    traj_ids: torch.Tensor,
    phase_offs: torch.Tensor,
    slots_x: torch.Tensor,
    slots_y: torch.Tensor,
    is_pipe_t: torch.Tensor,
    is_ramp_t: torch.Tensor,
    is_lduct_t: torch.Tensor,
    pv_seg: torch.Tensor,
    cp_r: float,
    sp_r: float,
    tan_ramp: float,
) -> tuple[np.ndarray, np.ndarray]:
    dev = pos_bank_t.device
    n_bank_t = pos_bank_t.shape[0]
    tf_span = float(max(1, n_bank_t - 22))
    tf = float(fi) * (tf_span / float(max(1, n_frames_total - 1)))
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

    p_com = p_raw.mean(dim=1, keepdim=True)
    prog_x = p_com[:, 0, 0]
    ds = torch.linalg.vector_norm(p_raw[:, 1:, :] - p_raw[:, :-1, :], dim=-1)
    s_rel = torch.cat((torch.zeros((N_ROBOTS, 1), device=dev, dtype=torch.float32), torch.cumsum(ds, dim=1)), dim=1)
    s_c = s_rel - s_rel.mean(dim=1, keepdim=True)
    s_seg_mid = 0.5 * (s_c[:, 0::2] + s_c[:, 1::2])
    gap_s = ds[:, 0::2]

    x_nat = (p_raw[:, :, 0] - p_com[:, :, 0]) + (prog_x * 0.55).clamp(-0.55, 0.55)[:, None] + slots_x[:, None]
    y_nat = (p_raw[:, :, 1] - p_com[:, :, 1]) + (p_com[:, 0, 1] * 0.72).clamp(-0.26, 0.26)[:, None] + slots_y[:, None]

    s_adv_pipe = torch.where(is_lduct_t, (-prog_x * 0.44).clamp(0.0, 0.62), (-prog_x * 0.44).clamp(0.0, 1.05))
    s_mid = (-0.18 + s_adv_pipe)[:, None] + s_seg_mid
    cx_l, cy_l, tx_l, ty_l = _eval_pipe_centerline_torch(pv_seg, s_mid)
    pa_x = slots_x[:, None] + cx_l - 0.5 * gap_s * tx_l
    pa_y = slots_y[:, None] + cy_l - 0.5 * gap_s * ty_l
    pb_x = slots_x[:, None] + cx_l + 0.5 * gap_s * tx_l
    pb_y = slots_y[:, None] + cy_l + 0.5 * gap_s * ty_l
    x_pipe = torch.stack((pa_x, pb_x), dim=2).reshape(N_ROBOTS, 12)
    y_pipe = torch.stack((pa_y, pb_y), dim=2).reshape(N_ROBOTS, 12)
    yaw_seg = torch.atan2(-ty_l, -tx_l)
    qz_s, qw_s = torch.sin(0.5 * yaw_seg), torch.cos(0.5 * yaw_seg)
    zeros_s = torch.zeros_like(qz_s)
    q_pipe = torch.stack((zeros_s, zeros_s, qz_s, qw_s), dim=-1)[:, :, None, :].expand(-1, -1, 2, -1).reshape(N_ROBOTS, 12, 4)

    s_plate = (-0.18 + s_adv_pipe)[:, None] + s_c
    t_in = ((s_plate + 0.08) / 0.16).clamp(0.0, 1.0)
    t_in = t_in * t_in * (3.0 - 2.0 * t_in)
    z_pipe = torch.where(is_lduct_t[:, None], torch.full_like(s_plate, 0.078), 0.078 + 0.016 * t_in)

    s_adv_ramp = (-prog_x * 0.55).clamp(0.0, 1.05)
    x_ramp = slots_x[:, None] + 0.50 - s_adv_ramp[:, None] - s_c
    y_ramp = slots_y[:, None].expand(-1, 12)
    x_bot = slots_x[:, None] + 1.20
    on_ramp = is_ramp_t[:, None] & (x_ramp < x_bot) & (x_ramp > slots_x[:, None] - 1.38)
    z_ramp = 0.078 + torch.where(on_ramp, ((x_bot - x_ramp) * tan_ramp).clamp(0.0, 2.55 * tan_ramp), torch.zeros_like(x_ramp))
    q_flat = torch.tensor([0.0, 0.0, 0.0, 1.0], device=dev, dtype=torch.float32).view(1, 1, 4).expand(N_ROBOTS, 12, 4)
    q_pitch = torch.tensor([0.0, sp_r, 0.0, cp_r], device=dev, dtype=torch.float32).view(1, 1, 4).expand(N_ROBOTS, 12, 4)
    q_ramp = torch.where(on_ramp[..., None], q_pitch, q_flat)

    px = torch.where(is_pipe_t[:, None], x_pipe, torch.where(is_ramp_t[:, None], x_ramp, x_nat))
    py = torch.where(is_pipe_t[:, None], y_pipe, torch.where(is_ramp_t[:, None], y_ramp, y_nat))
    pz = torch.where(is_pipe_t[:, None], z_pipe, torch.where(is_ramp_t[:, None], z_ramp, p_raw[:, :, 2]))
    q_final = torch.where(is_pipe_t[:, None, None], q_pipe, torch.where(is_ramp_t[:, None, None], q_ramp, q_raw))
    pos = torch.stack((px, py, pz), dim=-1)
    return pos, q_final


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interactive", action="store_true", help="Open interactive 1280x720 preview window.")
    parser.add_argument("--record", action="store_true", help="Headless offscreen MP4 recording (default).")
    parser.add_argument("--width", type=int, default=3840)
    parser.add_argument("--height", type=int, default=2160)
    parser.add_argument("--frames", type=int, default=OUT_FRAMES)
    parser.add_argument("--out", type=str, default="", help="Optional output MP4 path override.")
    args = parser.parse_args()

    interactive = bool(args.interactive)
    W = 1280 if interactive else int(args.width)
    H = 720 if interactive else int(args.height)
    n_frames = int(args.frames)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load cached assets
    t_init = time.perf_counter()
    print("[1/3] Loading cached CAD, elastica, textures & 20 s motion bank...", flush=True)
    bank = np.load(OUT_DIR / "_bg_4096_bank_20s.npz")
    pos_b, quat_b = bank["pos_b"], bank["quat_b"]
    cad = np.load(OUT_DIR / "_v2_cad_bvhs_cache.npz")
    ex = np.load(OUT_DIR / "_v2_extra_bvhs_4k_cache.npz")
    tex = np.load(OUT_DIR / "_v2_textures_1024_cache.npz")
    ar_bank = np.ascontiguousarray(tex["ar_bank"].astype(np.float32))
    n_bank = np.ascontiguousarray(tex["n_bank"].astype(np.float32))
    gap_bins_all = ex["gap_bins"].astype(np.float32)
    el_sel = tuple(range(16))
    el_gaps = gap_bins_all[list(el_sel)]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    com_y = pos_b[:, :, :, 1].mean(axis=2)
    max_dy = np.max(np.abs(com_y), axis=0)
    keep = np.where((max_dy < 0.34) & np.isfinite(pos_b).all(axis=(0, 2, 3)))[0]
    if len(keep) < 10:
        keep = np.argsort(max_dy)[: min(18, pos_b.shape[1])]
    pos_b, quat_b = pos_b[:, keep], quat_b[:, keep]
    straight_ids = np.argsort(np.max(np.abs(pos_b[:, :, :, 1].mean(axis=2)), axis=0))[: max(5, len(keep) // 3)]

    pos_bank_t = torch.from_numpy(pos_b).to(dev, dtype=torch.float32).contiguous()
    quat_bank_t = torch.from_numpy(quat_b).to(dev, dtype=torch.float32).contiguous()
    sc_np = _build_bay_scenarios()
    is_guided_np = sc_np >= 5
    is_pipe_t = torch.from_numpy((sc_np >= 5) & (sc_np <= 8)).to(dev)
    is_ramp_t = torch.from_numpy(sc_np == 9).to(dev)

    ix_int = np.tile(np.arange(GRID_X, dtype=np.int32), GRID_Y)
    iy_int = np.repeat(np.arange(GRID_Y, dtype=np.int32), GRID_X)
    pv_np = np.zeros(N_ROBOTS, dtype=np.int32)
    pv_np[sc_np == 6] = 1
    pv_np[sc_np == 7] = 2
    pv_np[sc_np == 8] = np.where(((ix_int + iy_int) & 1)[sc_np == 8] != 0, 4, 3)
    pv_t = torch.from_numpy(pv_np).to(dev, dtype=torch.int32)
    pv_seg = pv_t[:, None].expand(-1, 6)
    is_lduct_t = pv_t == 3

    rng = np.random.default_rng(202612)
    traj_arr = rng.integers(0, pos_b.shape[1], size=N_ROBOTS)
    traj_arr[is_guided_np] = rng.choice(straight_ids, size=int(is_guided_np.sum()))
    traj_ids = torch.from_numpy(traj_arr).to(dev, dtype=torch.long)
    max_phase = max(1, min(20, max(1, pos_b.shape[0] - 498)))
    phase_offs = torch.from_numpy(rng.integers(0, max_phase + 1, size=N_ROBOTS)).to(dev, dtype=torch.long)

    slots_x_np = (ix_int.astype(np.float32) - 31.5) * CELL_X
    slots_y_np = (iy_int.astype(np.float32) - 31.5) * CELL_Y
    slots_x = torch.from_numpy(slots_x_np).to(dev)
    slots_y = torch.from_numpy(slots_y_np).to(dev)
    bay_centers = np.stack([slots_x_np, slots_y_np, np.zeros(N_ROBOTS, dtype=np.float32)], axis=-1)
    grid_ox, grid_oy = -32.0 * CELL_X, -32.0 * CELL_Y

    th_p = math.radians(7.0)
    cp_r, sp_r, tan_ramp = math.cos(0.5 * th_p), math.sin(0.5 * th_p), math.tan(th_p)

    # 2. Init OpenGL 3.3 Core window/context
    assert glfw.init(), "GLFW init failed"
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.VISIBLE, glfw.TRUE if interactive else glfw.FALSE)
    win = glfw.create_window(W, H, "4,096 Real-CAD Worms (OpenGL 3.3)", None, None)
    assert win, "GLFW create_window failed"
    glfw.make_context_current(win)
    glfw.swap_interval(0)
    print(f"[2/3] OpenGL: {GL.glGetString(GL.GL_RENDERER).decode()} | {W}x{H}", flush=True)

    sky_prog = _compile_program(_SKY_VS, _SKY_FS)
    ground_prog = _compile_program(_GROUND_VS, _GROUND_FS)
    mesh_prog = _compile_program(_MESH_VS, _MESH_FS)
    glass_prog = _compile_program(_MESH_VS, _GLASS_FS)
    shadow_prog = _compile_program(_SHADOW_VS, _SHADOW_FS)
    tonemap_prog = _compile_program(_NV12_VS, _TONEMAP_FS) if interactive else 0
    nv12_prog = _compile_program(_NV12_VS, _NV12_FS) if not interactive else 0

    # Upload 6x1024x1024 linear-HDR float16 PBR texture arrays + 64x64 bay scenario ID map
    tex_bay = GL.glGenTextures(1)
    GL.glBindTexture(GL.GL_TEXTURE_2D, tex_bay)
    GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
    GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_R8UI, GRID_X, GRID_Y, 0, GL.GL_RED_INTEGER, GL.GL_UNSIGNED_BYTE, sc_np.astype(np.uint8).reshape(GRID_Y, GRID_X))
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)

    tex_ar = GL.glGenTextures(1)
    GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, tex_ar)
    GL.glTexImage3D(GL.GL_TEXTURE_2D_ARRAY, 0, GL.GL_RGBA16F, ar_bank.shape[2], ar_bank.shape[1], ar_bank.shape[0], 0, GL.GL_RGBA, GL.GL_FLOAT, ar_bank)
    GL.glGenerateMipmap(GL.GL_TEXTURE_2D_ARRAY)
    GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
    GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
    GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_WRAP_S, GL.GL_REPEAT)
    GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_WRAP_T, GL.GL_REPEAT)

    tex_nm = GL.glGenTextures(1)
    GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, tex_nm)
    GL.glTexImage3D(GL.GL_TEXTURE_2D_ARRAY, 0, GL.GL_RGB16F, n_bank.shape[2], n_bank.shape[1], n_bank.shape[0], 0, GL.GL_RGB, GL.GL_FLOAT, n_bank)
    GL.glGenerateMipmap(GL.GL_TEXTURE_2D_ARRAY)
    GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR_MIPMAP_LINEAR)
    GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
    GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_WRAP_S, GL.GL_REPEAT)
    GL.glTexParameteri(GL.GL_TEXTURE_2D_ARRAY, GL.GL_TEXTURE_WRAP_T, GL.GL_REPEAT)

    # Sky dummy VAO + Ground quad VAO
    sky_vao = GL.glGenVertexArrays(1)
    g_verts = np.array([
        [-420.0, -420.0, 0.0], [+420.0, -420.0, 0.0], [+420.0, +420.0, 0.0],
        [-420.0, -420.0, 0.0], [+420.0, +420.0, 0.0], [-420.0, +420.0, 0.0],
    ], dtype=np.float32)
    g_vao = GL.glGenVertexArrays(1)
    g_vbo = GL.glGenBuffers(1)
    GL.glBindVertexArray(g_vao)
    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, g_vbo)
    GL.glBufferData(GL.GL_ARRAY_BUFFER, g_verts.nbytes, g_verts, GL.GL_STATIC_DRAW)
    GL.glEnableVertexAttribArray(0)
    GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 12, ctypes.c_void_p(0))
    GL.glBindVertexArray(0)

    # Extract static OpenGL meshes from cached BVHs
    c_tris, c_to = cad["all_tris"], cad["tri_offs"]
    cad_meshes = [
        _InstancedMesh(_extract_bvh_verts(c_tris, int(c_to[i]), int(c_to[i + 1]) if i + 1 < len(c_to) else len(c_tris)), 512)
        for i in range(len(c_to))
    ]
    e_tris, e_to, e_nrm = ex["ex_tris"], ex["ex_tri_offs"], ex["ex_tri_nrms"]

    def _ex_mesh(idx: int, max_inst: int, *, smooth: bool = False, force_mat: int | None = None) -> _InstancedMesh:
        s0 = int(e_to[idx])
        s1 = int(e_to[idx + 1]) if idx + 1 < len(e_to) else len(e_tris)
        return _InstancedMesh(_extract_bvh_verts(e_tris, s0, s1, e_nrm if smooth else None, force_mat), max_inst)

    el_meshes = [_ex_mesh(bi, 1024, smooth=True, force_mat=99) for bi in el_sel]
    glass_meshes = [_ex_mesh(16 + pv, 512, smooth=(pv != 3)) for pv in range(5)]
    frame_meshes = [_ex_mesh(21 + pv, 512) for pv in range(5)]
    ramp_mesh = _ex_mesh(26, 512)
    cobble_mesh = _ex_mesh(27, 128, smooth=True)
    grass_mesh = _ex_mesh(28, 128, smooth=True)
    clod_mesh = _ex_mesh(29, 128, smooth=True)
    proxy_seg_mesh = _InstancedMesh(_build_capsule_proxy_verts(), N_ROBOTS * 6)

    # Precompute static bay transform indices for props
    bay_mats_all = _translations_to_gl_mats(bay_centers)
    pipe_bay_ids = [np.where((sc_np >= 5) & (sc_np <= 8) & (pv_np == pv))[0] for pv in range(5)]
    ramp_bay_ids = np.where(sc_np == 9)[0]
    cobble_bay_ids = np.where(sc_np == 2)[0]
    grass_bay_ids = np.where(sc_np == 3)[0]
    clod_bay_ids = np.where(sc_np == 1)[0]

    # 4096x4096 directional sun shadow map FBO
    SHADOW_SIZE = 4096
    shadow_fbo = GL.glGenFramebuffers(1)
    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, shadow_fbo)
    shadow_tex = GL.glGenTextures(1)
    GL.glBindTexture(GL.GL_TEXTURE_2D, shadow_tex)
    GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_DEPTH_COMPONENT24, SHADOW_SIZE, SHADOW_SIZE, 0, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT, None)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_BORDER)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_BORDER)
    GL.glTexParameterfv(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_BORDER_COLOR, np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32))
    GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_TEXTURE_2D, shadow_tex, 0)
    GL.glDrawBuffer(GL.GL_NONE)
    GL.glReadBuffer(GL.GL_NONE)
    assert GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) == GL.GL_FRAMEBUFFER_COMPLETE, "Shadow FBO incomplete"

    # 4x MSAA linear-HDR scene FBO + resolved RGBA16F texture FBO
    msaa_samples = min(4, int(GL.glGetIntegerv(GL.GL_MAX_SAMPLES)))
    msaa_fbo = GL.glGenFramebuffers(1)
    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, msaa_fbo)
    msaa_color_rb = GL.glGenRenderbuffers(1)
    GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, msaa_color_rb)
    GL.glRenderbufferStorageMultisample(GL.GL_RENDERBUFFER, msaa_samples, GL.GL_RGBA16F, W, H)
    GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_RENDERBUFFER, msaa_color_rb)
    msaa_depth_rb = GL.glGenRenderbuffers(1)
    GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, msaa_depth_rb)
    GL.glRenderbufferStorageMultisample(GL.GL_RENDERBUFFER, msaa_samples, GL.GL_DEPTH_COMPONENT24, W, H)
    GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_RENDERBUFFER, msaa_depth_rb)
    assert GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) == GL.GL_FRAMEBUFFER_COMPLETE, "MSAA HDR FBO incomplete"

    resolve_fbo = GL.glGenFramebuffers(1)
    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, resolve_fbo)
    c_tex = GL.glGenTextures(1)
    GL.glBindTexture(GL.GL_TEXTURE_2D, c_tex)
    GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA16F, W, H, 0, GL.GL_RGBA, GL.GL_FLOAT, None)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
    GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, c_tex, 0)
    assert GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) == GL.GL_FRAMEBUFFER_COMPLETE, "Resolve HDR FBO incomplete"

    # GL_R8 NV12 conversion FBO + double PBO for headless recording
    nv12_fbo = 0
    nv12_h = (H * 3) // 2
    pbos: list[int] = []
    if not interactive:
        assert (W & 1) == 0 and (H & 1) == 0, f"NV12 requires even dimensions, got {W}x{H}"
        nv12_fbo = GL.glGenFramebuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, nv12_fbo)
        nv12_tex = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, nv12_tex)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_R8, W, nv12_h, 0, GL.GL_RED, GL.GL_UNSIGNED_BYTE, None)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, nv12_tex, 0)
        assert GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) == GL.GL_FRAMEBUFFER_COMPLETE, "NV12 FBO incomplete"

        GL.glPixelStorei(GL.GL_PACK_ALIGNMENT, 1)
        pbos = [int(x) for x in GL.glGenBuffers(2)]
        for pbo in pbos:
            GL.glBindBuffer(GL.GL_PIXEL_PACK_BUFFER, pbo)
            GL.glBufferData(GL.GL_PIXEL_PACK_BUFFER, W * nv12_h, None, GL.GL_STREAM_READ)
        GL.glBindBuffer(GL.GL_PIXEL_PACK_BUFFER, 0)
    GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)

    sun_d_np = np.array([-0.74, 0.44, 0.51], dtype=np.float32)
    sun_d_np = sun_d_np / float(np.linalg.norm(sun_d_np))

    # Cache uniform locations
    sky_u = {k: GL.glGetUniformLocation(sky_prog, k) for k in ("uRight", "uUp", "uFwd", "uAspect", "uTanHalf", "uFlipY")}
    grd_u = {k: GL.glGetUniformLocation(ground_prog, k) for k in ("uVP", "uLightVP", "uBaySc", "uTexAlbRgh", "uTexNrm", "uShadowMap", "uEye", "uGridOrigin", "uCellSize")}
    msh_u = {k: GL.glGetUniformLocation(mesh_prog, k) for k in ("uVP", "uLightVP", "uBaySc", "uShadowMap", "uEye", "uForceMat", "uGridOrigin", "uCellSize")}
    gls_u = {k: GL.glGetUniformLocation(glass_prog, k) for k in ("uVP", "uEye")}
    shd_u = {"uLightVP": GL.glGetUniformLocation(shadow_prog, "uLightVP")}
    tm_u = {k: GL.glGetUniformLocation(tonemap_prog, k) for k in ("uColorTex", "uWidth", "uHeight")} if tonemap_prog else {}
    nv12_u = {k: GL.glGetUniformLocation(nv12_prog, k) for k in ("uColorTex", "uWidth", "uHeight")} if nv12_prog else {}

    print(f"      Scene loaded & uploaded in {time.perf_counter() - t_init:.2f} s", flush=True)

    # Interactive camera state
    cam_eye = np.array([-3.05, -3.30, 1.90], dtype=np.float32)
    cam_yaw = math.atan2(3.75, 3.60)
    cam_pitch = -0.40
    paused = False
    dragging = [False]
    last_xy = [0.0, 0.0]
    if interactive:
        def _mouse_btn(w, btn, act, mods):
            if btn == glfw.MOUSE_BUTTON_LEFT:
                dragging[0] = (act == glfw.PRESS)
                if dragging[0]:
                    last_xy[0], last_xy[1] = glfw.get_cursor_pos(w)
        def _cursor_pos(w, x, y):
            nonlocal cam_yaw, cam_pitch
            if dragging[0]:
                dx, dy = x - last_xy[0], y - last_xy[1]
                last_xy[0], last_xy[1] = x, y
                cam_yaw -= dx * 0.004
                cam_pitch = max(-1.45, min(0.8, cam_pitch - dy * 0.004))
        def _key_cb(w, key, scancode, act, mods):
            nonlocal paused
            if key == glfw.KEY_SPACE and act == glfw.PRESS:
                paused = not paused
            elif key == glfw.KEY_ESCAPE and act == glfw.PRESS:
                glfw.set_window_should_close(w, True)
        glfw.set_mouse_button_callback(win, _mouse_btn)
        glfw.set_cursor_pos_callback(win, _cursor_pos)
        glfw.set_key_callback(win, _key_cb)

    def _render_frame(fi: int, eye: np.ndarray, tgt: np.ndarray) -> None:
        aspect = float(W) / float(H)
        # Always render upright (flip_y=False) so triangle winding & front-facing stay intact
        VP, right, up, fwd, tan_half = _look_at_vp(eye, tgt, 36.0, aspect, flip_y=False)
        sh_center = tgt + np.array([2.5, 1.0, 0.0], dtype=np.float32)
        light_VP = _ortho_light_vp(sh_center, sun_d_np, half_ext=28.0, znear=1.0, zfar=120.0)

        # Compute animated poses on GPU, then pull ONLY frustum-visible subset in ONE compact copy (zero interop flush!)
        pos_t, quat_t = _compute_pose_frame(
            fi, n_frames, pos_bank_t, quat_bank_t, traj_ids, phase_offs,
            slots_x, slots_y, is_pipe_t, is_ramp_t, is_lduct_t, pv_seg, cp_r, sp_r, tan_ramp,
        )
        dvec = bay_centers - eye[None, :]
        dist = np.linalg.norm(dvec, axis=-1)
        in_front = _frustum_cull_spheres(VP, bay_centers, radius=2.2)

        vis_mask = in_front & (dist < 220.0)
        vis_ids = np.where(vis_mask)[0]
        near_cad_n: list[int] = []
        near_el_n: list[tuple[int, int]] = []
        mid_sh_mats: np.ndarray | None = None
        far_mats: np.ndarray | None = None
        if len(vis_ids):
            vi_t = torch.from_numpy(vis_ids).to(dev, dtype=torch.long)
            pos_vis = pos_t[vi_t].cpu().numpy()
            quat_vis = quat_t[vi_t].cpu().numpy()
            d_vis = dist[vis_ids]
            near_loc = np.where(d_vis < 18.0)[0]
            mid_sh_loc = np.where((d_vis >= 18.0) & (d_vis < 52.0))[0]
            far_loc = np.where(d_vis >= 18.0)[0]

            if len(near_loc):
                pn = pos_vis[near_loc]
                qn = quat_vis[near_loc]
                cad_mats = [
                    _quats_to_gl_mats(pn[:, 0], qn[:, 0]),
                    _quats_to_gl_mats(pn[:, 2:11:2].reshape(-1, 3), qn[:, 2:11:2].reshape(-1, 4)),
                    _quats_to_gl_mats(pn[:, 1:10:2].reshape(-1, 3), qn[:, 1:10:2].reshape(-1, 4)),
                    _quats_to_gl_mats(pn[:, 11], qn[:, 11]),
                ]
                pa = pn[:, 0::2].reshape(-1, 3)
                pb = pn[:, 1::2].reshape(-1, 3)
                qa = qn[:, 0::2].reshape(-1, 4)
                qb = qn[:, 1::2].reshape(-1, 4)
                seg_mid = 0.5 * (pa + pb)
                qm = _quat_mid_np(qa, qb)
                if len(cad_meshes) > 5:
                    wl_p = seg_mid + _quat_rotate_vec_np(qm, (0.0005, +0.026557, -0.066728))
                    wr_p = seg_mid + _quat_rotate_vec_np(qm, (0.0005, -0.028404, -0.065962))
                    cad_mats.append(_quats_to_gl_mats(wl_p, qm))
                    cad_mats.append(_quats_to_gl_mats(wr_p, qm))
                # Upload ONCE before Pass 1; Pass 1 & Pass 2 both call draw_uploaded()!
                for ci, cmats in enumerate(cad_mats):
                    near_cad_n.append(cad_meshes[ci].upload(cmats))
                gaps = np.maximum(np.linalg.norm(pb - pa, axis=-1), 0.028)
                bi = np.argmin(np.abs(gaps[:, None] - el_gaps[None, :]), axis=1)
                for k in range(len(el_meshes)):
                    mk = (bi == k)
                    if np.any(mk):
                        emats = _quats_to_gl_mats(seg_mid[mk], qm[mk], sx=gaps[mk] / el_gaps[k])
                        near_el_n.append((k, el_meshes[k].upload(emats)))

            def _make_proxy_mats(loc_ids: np.ndarray) -> np.ndarray | None:
                if not len(loc_ids):
                    return None
                pf = pos_vis[loc_ids]
                qf = quat_vis[loc_ids]
                p_mid = (0.5 * (pf[:, 0::2] + pf[:, 1::2])).reshape(-1, 3)
                q_mid = _quat_mid_np(qf[:, 0::2].reshape(-1, 4), qf[:, 1::2].reshape(-1, 4))
                return _quats_to_gl_mats(p_mid, q_mid)

            mid_sh_mats = _make_proxy_mats(mid_sh_loc)
            far_mats = _make_proxy_mats(far_loc)

        # ---- Pass 1: 4096x4096 Directional Sun Shadow Map ----
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, shadow_fbo)
        GL.glViewport(0, 0, SHADOW_SIZE, SHADOW_SIZE)
        GL.glDisable(GL.GL_CULL_FACE)
        GL.glDisable(GL.GL_BLEND)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glColorMask(GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE, GL.GL_FALSE)
        GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
        GL.glEnable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glPolygonOffset(1.8, 3.0)
        GL.glUseProgram(shadow_prog)
        GL.glUniformMatrix4fv(shd_u["uLightVP"], 1, GL.GL_FALSE, light_VP)
        for pv in range(5):
            ids = pipe_bay_ids[pv]
            sel = ids[in_front[ids] & (dist[ids] < 52.0)]
            if len(sel):
                frame_meshes[pv].draw(bay_mats_all[sel])
        sel_r_sh = ramp_bay_ids[in_front[ramp_bay_ids] & (dist[ramp_bay_ids] < 52.0)]
        if len(sel_r_sh):
            ramp_mesh.draw(bay_mats_all[sel_r_sh])
        sel_c = cobble_bay_ids[in_front[cobble_bay_ids] & (dist[cobble_bay_ids] < 28.0)]
        cobble_n = cobble_mesh.upload(bay_mats_all[sel_c]) if len(sel_c) else 0
        if cobble_n:
            cobble_mesh.draw_uploaded(cobble_n)
        for ci, cn in enumerate(near_cad_n):
            cad_meshes[ci].draw_uploaded(cn)
        for k, en in near_el_n:
            el_meshes[k].draw_uploaded(en)
        if mid_sh_mats is not None:
            proxy_seg_mesh.draw(mid_sh_mats)
        GL.glDisable(GL.GL_POLYGON_OFFSET_FILL)
        GL.glColorMask(GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE, GL.GL_TRUE)

        # ---- Pass 2: 4x MSAA Linear-HDR Main Pass ----
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, msaa_fbo)
        GL.glViewport(0, 0, W, H)
        GL.glDisable(GL.GL_CULL_FACE)
        GL.glDisable(GL.GL_BLEND)
        GL.glDepthMask(GL.GL_TRUE)
        GL.glClear(GL.GL_DEPTH_BUFFER_BIT)

        # Sky dome
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glUseProgram(sky_prog)
        GL.glUniform3f(sky_u["uRight"], float(right[0]), float(right[1]), float(right[2]))
        GL.glUniform3f(sky_u["uUp"], float(up[0]), float(up[1]), float(up[2]))
        GL.glUniform3f(sky_u["uFwd"], float(fwd[0]), float(fwd[1]), float(fwd[2]))
        GL.glUniform1f(sky_u["uAspect"], aspect)
        GL.glUniform1f(sky_u["uTanHalf"], tan_half)
        GL.glUniform1f(sky_u["uFlipY"], 1.0)
        GL.glBindVertexArray(sky_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)

        # Ground
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glUseProgram(ground_prog)
        GL.glUniformMatrix4fv(grd_u["uVP"], 1, GL.GL_FALSE, VP)
        GL.glUniformMatrix4fv(grd_u["uLightVP"], 1, GL.GL_FALSE, light_VP)
        GL.glUniform3f(grd_u["uEye"], float(eye[0]), float(eye[1]), float(eye[2]))
        GL.glUniform2f(grd_u["uGridOrigin"], grid_ox, grid_oy)
        GL.glUniform2f(grd_u["uCellSize"], CELL_X, CELL_Y)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, tex_bay)
        GL.glUniform1i(grd_u["uBaySc"], 0)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, tex_ar)
        GL.glUniform1i(grd_u["uTexAlbRgh"], 1)
        GL.glActiveTexture(GL.GL_TEXTURE2)
        GL.glBindTexture(GL.GL_TEXTURE_2D_ARRAY, tex_nm)
        GL.glUniform1i(grd_u["uTexNrm"], 2)
        GL.glActiveTexture(GL.GL_TEXTURE3)
        GL.glBindTexture(GL.GL_TEXTURE_2D, shadow_tex)
        GL.glUniform1i(grd_u["uShadowMap"], 3)
        GL.glBindVertexArray(g_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)

        # Opaque props + hero CAD robots + distant proxy robots
        GL.glUseProgram(mesh_prog)
        GL.glUniformMatrix4fv(msh_u["uVP"], 1, GL.GL_FALSE, VP)
        GL.glUniformMatrix4fv(msh_u["uLightVP"], 1, GL.GL_FALSE, light_VP)
        GL.glUniform3f(msh_u["uEye"], float(eye[0]), float(eye[1]), float(eye[2]))
        GL.glUniform1i(msh_u["uForceMat"], -1)
        GL.glUniform2f(msh_u["uGridOrigin"], grid_ox, grid_oy)
        GL.glUniform2f(msh_u["uCellSize"], CELL_X, CELL_Y)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, tex_bay)
        GL.glUniform1i(msh_u["uBaySc"], 0)
        GL.glActiveTexture(GL.GL_TEXTURE3)
        GL.glBindTexture(GL.GL_TEXTURE_2D, shadow_tex)
        GL.glUniform1i(msh_u["uShadowMap"], 3)

        for pv in range(5):
            ids = pipe_bay_ids[pv]
            sel = ids[in_front[ids] & (dist[ids] < 110.0)]
            if len(sel):
                frame_meshes[pv].draw(bay_mats_all[sel])
        sel_r = ramp_bay_ids[in_front[ramp_bay_ids] & (dist[ramp_bay_ids] < 110.0)]
        if len(sel_r):
            ramp_mesh.draw(bay_mats_all[sel_r])
        if cobble_n:
            cobble_mesh.draw_uploaded(cobble_n)
        sel_g = grass_bay_ids[in_front[grass_bay_ids] & (dist[grass_bay_ids] < 30.0)]
        if len(sel_g):
            grass_mesh.draw(bay_mats_all[sel_g])
        sel_l = clod_bay_ids[in_front[clod_bay_ids] & (dist[clod_bay_ids] < 20.0)]
        if len(sel_l):
            clod_mesh.draw(bay_mats_all[sel_l])

        for ci, cn in enumerate(near_cad_n):
            cad_meshes[ci].draw_uploaded(cn)
        for k, en in near_el_n:
            el_meshes[k].draw_uploaded(en)
        if far_mats is not None:
            proxy_seg_mesh.draw(far_mats)

        # Transparent optical acrylic pipe pass (linear HDR premultiplied alpha)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_ONE, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glDepthMask(GL.GL_FALSE)
        GL.glUseProgram(glass_prog)
        GL.glUniformMatrix4fv(gls_u["uVP"], 1, GL.GL_FALSE, VP)
        GL.glUniform3f(gls_u["uEye"], float(eye[0]), float(eye[1]), float(eye[2]))
        for pv in range(5):
            ids = pipe_bay_ids[pv]
            sel = ids[in_front[ids] & (dist[ids] < 110.0)]
            if len(sel):
                glass_meshes[pv].draw(bay_mats_all[sel])
        GL.glDepthMask(GL.GL_TRUE)
        GL.glDisable(GL.GL_BLEND)

        # Resolve 4x MSAA HDR buffer -> c_tex
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, msaa_fbo)
        GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, resolve_fbo)
        GL.glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL.GL_COLOR_BUFFER_BIT, GL.GL_NEAREST)

    if interactive:
        fi = 0
        t_prev = time.perf_counter()
        fps_acc, fps_n = 0.0, 0
        while not glfw.window_should_close(win):
            glfw.poll_events()
            now = time.perf_counter()
            dt = min(0.1, now - t_prev)
            t_prev = now
            fwd = np.array([math.cos(cam_pitch) * math.cos(cam_yaw), math.cos(cam_pitch) * math.sin(cam_yaw), math.sin(cam_pitch)], dtype=np.float32)
            right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float32))
            right /= max(float(np.linalg.norm(right)), 1e-6)
            spd = 8.0 * dt
            if glfw.get_key(win, glfw.KEY_W) == glfw.PRESS: cam_eye += fwd * spd
            if glfw.get_key(win, glfw.KEY_S) == glfw.PRESS: cam_eye -= fwd * spd
            if glfw.get_key(win, glfw.KEY_D) == glfw.PRESS: cam_eye += right * spd
            if glfw.get_key(win, glfw.KEY_A) == glfw.PRESS: cam_eye -= right * spd
            if glfw.get_key(win, glfw.KEY_E) == glfw.PRESS: cam_eye[2] += spd
            if glfw.get_key(win, glfw.KEY_Q) == glfw.PRESS: cam_eye[2] -= spd
            _render_frame(fi % n_frames, cam_eye, cam_eye + fwd * 5.0)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
            GL.glViewport(0, 0, W, H)
            GL.glDisable(GL.GL_DEPTH_TEST)
            GL.glDisable(GL.GL_BLEND)
            GL.glUseProgram(tonemap_prog)
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, c_tex)
            GL.glUniform1i(tm_u["uColorTex"], 0)
            GL.glUniform1i(tm_u["uWidth"], W)
            GL.glUniform1i(tm_u["uHeight"], H)
            GL.glBindVertexArray(sky_vao)
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)
            glfw.swap_buffers(win)
            if not paused:
                fi += 1
            fps_acc += 1.0 / max(dt, 1e-4); fps_n += 1
            if fps_n >= 20:
                glfw.set_window_title(win, f"4,096 Real-CAD Worms (OpenGL 3.3) | {fps_acc / fps_n:.1f} FPS")
                fps_acc, fps_n = 0.0, 0
        glfw.destroy_window(win)
        glfw.terminate()
        return

    # Headless offscreen recording with GLSL NV12 FBO + double-PBO async readback -> writer thread -> h264_nvenc
    mp4_path = Path(args.out) if args.out else (OUT_DIR / "bg_4096_worms_opengl_4k.mp4")
    poster_path = mp4_path.with_name(mp4_path.stem + "_poster.png") if args.out else (OUT_DIR / "bg_4096_worms_opengl_poster.png")
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    enc_args, enc_name = _pick_nv12_encoder_args(ffmpeg_exe, W, H)
    print(f"[3/3] Recording {n_frames} frames ({W}x{H} @ {VID_FPS} fps) via OpenGL NV12 + double-PBO -> {enc_name}...", flush=True)
    cmd = [
        ffmpeg_exe, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "nv12", "-s", f"{W}x{H}", "-r", str(VID_FPS),
        "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
        "-i", "-",
        *enc_args, str(mp4_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, bufsize=16 * 1024 * 1024)
    assert proc.stdin is not None
    stdin_pipe = proc.stdin

    n_host = 4
    host_bufs = [np.empty((nv12_h, W), dtype=np.uint8) for _ in range(n_host)]
    host_mvs = [memoryview(b) for b in host_bufs]
    slot_sem = threading.Semaphore(n_host)
    write_q: queue.Queue[int | None] = queue.Queue()
    writer_err: list[BaseException] = []

    def _writer() -> None:
        while True:
            item = write_q.get()
            if item is None:
                return
            try:
                stdin_pipe.write(host_mvs[item])
            except BaseException as exc:
                writer_err.append(exc)
            finally:
                slot_sem.release()

    thr = threading.Thread(target=_writer, daemon=True)
    thr.start()

    t0 = time.perf_counter()
    bytes_per_frame = W * nv12_h
    poster_fi = min(220, max(0, n_frames - 1))

    try:
        for fi in range(n_frames):
            u = float(fi) / float(max(1, n_frames - 1))
            u_slow = math.pow(u, 1.30)
            ease = (u_slow ** 3) * (u_slow * (6.0 * u_slow - 15.0) + 10.0)
            tgt = np.array([0.55 + 1.6 * u + ease * 8.5, 0.45 + 0.8 * u + ease * 2.2, 0.12], dtype=np.float32)
            off_close = np.array([-3.60, -3.75, 1.78], dtype=np.float32)
            off_wide = np.array([-22.5, -14.5, 11.8], dtype=np.float32)
            eye = tgt + (1.0 - ease) * off_close + ease * off_wide

            _render_frame(fi, eye, tgt)

            # GPU-side vertical flip + vignette + ACES sRGB + BT.709 limited-range NV12 pass
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, nv12_fbo)
            GL.glViewport(0, 0, W, nv12_h)
            GL.glDisable(GL.GL_DEPTH_TEST)
            GL.glDisable(GL.GL_BLEND)
            GL.glUseProgram(nv12_prog)
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, c_tex)
            GL.glUniform1i(nv12_u["uColorTex"], 0)
            GL.glUniform1i(nv12_u["uWidth"], W)
            GL.glUniform1i(nv12_u["uHeight"], H)
            GL.glBindVertexArray(sky_vao)
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, 3)

            cur = fi % 2
            prev = (fi + 1) % 2
            GL.glBindBuffer(GL.GL_PIXEL_PACK_BUFFER, pbos[cur])
            GL.glReadPixels(0, 0, W, nv12_h, GL.GL_RED, GL.GL_UNSIGNED_BYTE, ctypes.c_void_p(0))

            if fi >= 1:
                src_fi = fi - 1
                GL.glBindBuffer(GL.GL_PIXEL_PACK_BUFFER, pbos[prev])
                ptr = GL.glMapBuffer(GL.GL_PIXEL_PACK_BUFFER, GL.GL_READ_ONLY)
                if ptr:
                    slot_sem.acquire()
                    if writer_err:
                        GL.glUnmapBuffer(GL.GL_PIXEL_PACK_BUFFER)
                        raise writer_err[0]
                    hs = src_fi % n_host
                    ctypes.memmove(host_bufs[hs].ctypes.data, ptr, bytes_per_frame)
                    GL.glUnmapBuffer(GL.GL_PIXEL_PACK_BUFFER)
                    if src_fi == poster_fi:
                        Image.fromarray(_nv12_to_rgb_u8(host_bufs[hs], W, H), mode="RGB").save(poster_path)
                    write_q.put(hs)

            if (fi + 1) % 100 == 0 or fi == 0:
                el = time.perf_counter() - t0
                print(f"      Frame {fi + 1}/{n_frames} ({el:.1f} s, {(fi + 1) / max(el, 1e-4):.1f} FPS)", flush=True)

        # Drain final PBO frame
        GL.glBindBuffer(GL.GL_PIXEL_PACK_BUFFER, pbos[(n_frames - 1) % 2])
        ptr = GL.glMapBuffer(GL.GL_PIXEL_PACK_BUFFER, GL.GL_READ_ONLY)
        if ptr:
            slot_sem.acquire()
            hs = (n_frames - 1) % n_host
            ctypes.memmove(host_bufs[hs].ctypes.data, ptr, bytes_per_frame)
            GL.glUnmapBuffer(GL.GL_PIXEL_PACK_BUFFER)
            if (n_frames - 1) == poster_fi:
                Image.fromarray(_nv12_to_rgb_u8(host_bufs[hs], W, H), mode="RGB").save(poster_path)
            write_q.put(hs)
    finally:
        GL.glBindBuffer(GL.GL_PIXEL_PACK_BUFFER, 0)
        write_q.put(None)
        thr.join()

    if writer_err:
        raise writer_err[0]
    stdin_pipe.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed (exit {rc})")
    total = time.perf_counter() - t0
    print(f"      Done! Saved {mp4_path.name} ({mp4_path.stat().st_size:,} B) in {total:.1f} s ({n_frames / total:.1f} FPS)", flush=True)
    glfw.destroy_window(win)
    glfw.terminate()


if __name__ == "__main__":
    main()
