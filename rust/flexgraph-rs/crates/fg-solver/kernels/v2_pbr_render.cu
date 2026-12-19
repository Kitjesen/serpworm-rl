// Pure-CUDA Zero-Dependency Visibility-Buffer PBR Renderer for SerpWorm PA12 v2.
//
// Operates zero-copy on live GPU simulation buffers (core_x, wheel_poses_12, MPM d_hf,
// DEM stones, Cosserat grass blades) and outputs uint8 RGB [H*W*3] straight to FFmpeg/PNG.
// Zero external headers; strict NVRTC C++17 compatible.

typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;

extern "C" {

// Primitive tags packed into top 4 bits of 32-bit prim_id inside 64-bit vis buffer:
//   vis = ((uint64_t)depth_u32 << 32) | (uint64_t)prim_id
#define R_TAG_NONE    0xFu
#define R_TAG_CAD     0u
#define R_TAG_STRIP   1u
#define R_TAG_STONE   2u
#define R_TAG_GRASS   3u
#define R_TAG_TERRAIN 4u
#define R_VIS_EMPTY   0xFFFFFFFFFFFFFFFFULL

#define R_PI 3.14159265358979323846f

struct RenderCamera {
    int W, H;
    float eye[3];
    float right[3];
    float up[3];
    float fwd[3];
    float tan_half_x;
    float tan_half_y;
    float z_far;

    // Orthographic directional sun shadow camera
    int shadow_res;
    float sun_dir[3];       // unit vector FROM surface TO sun
    float sh_center[3];
    float sh_right[3];
    float sh_up[3];
    float sh_fwd[3];        // points toward -sun_dir (into scene)
    float sh_half_ext;
    float sh_z_range;
};

struct RenderMaterial {
    float albedo[3];
    float metallic;
    float roughness;
    float _pad[3];
};

struct CadInstanceDesc {
    int body_id;      // 0..11 plates (core_x f64), 12..23 wheels (wheel_poses_12 f32)
    int tri_start;
    int tri_count;
    int mat_id;
    float local_pos[3];
    float local_quat[4]; // xyzw
};

struct CadInstancePose {
    float pos[3];
    float R[9];       // row-major 3x3
    int tri_start;
    int tri_count;
    int mat_id;
    int _pad;
};

struct TerrainRenderParams {
    int kind;         // 0=sand, 1=soil, 2=mud, 3=gravel, 4=grass
    int hf_nx, hf_ny;
    float hx0, hx1, hy0, hy1;
    float z_rest;
    int n_path_pts;
    int n_trail_pts;
};

__device__ __forceinline__ float3 rf3(float x, float y, float z) {
    return make_float3(x, y, z);
}
__device__ __forceinline__ float3 r_add(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}
__device__ __forceinline__ float3 r_sub(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}
__device__ __forceinline__ float3 r_mul(float3 a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}
__device__ __forceinline__ float r_dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
__device__ __forceinline__ float3 r_cross(float3 a, float3 b) {
    return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ float3 r_norm(float3 a) {
    float d = sqrtf(a.x * a.x + a.y * a.y + a.z * a.z);
    if (d < 1e-12f) return make_float3(0.0f, 0.0f, 1.0f);
    float inv = 1.0f / d;
    return make_float3(a.x * inv, a.y * inv, a.z * inv);
}
__device__ __forceinline__ float r_clamp01(float x) {
    return fmaxf(0.0f, fminf(1.0f, x));
}
__device__ __forceinline__ float3 r_lerp3(float3 a, float3 b, float t) {
    return make_float3(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t);
}

__device__ __forceinline__ void r_qmul(const float a[4], const float b[4], float o[4]) {
    o[0] = a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1];
    o[1] = a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0];
    o[2] = a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3];
    o[3] = a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2];
    float n = sqrtf(o[0] * o[0] + o[1] * o[1] + o[2] * o[2] + o[3] * o[3]);
    if (n > 1e-12f) {
        float inv = 1.0f / n;
        o[0] *= inv; o[1] *= inv; o[2] *= inv; o[3] *= inv;
    } else {
        o[0] = 0.0f; o[1] = 0.0f; o[2] = 0.0f; o[3] = 1.0f;
    }
}

__device__ __forceinline__ void r_qmat(const float q[4], float R[9]) {
    float x = q[0], y = q[1], z = q[2], w = q[3];
    R[0] = 1.0f - 2.0f * (y * y + z * z); R[1] = 2.0f * (x * y - z * w);         R[2] = 2.0f * (x * z + y * w);
    R[3] = 2.0f * (x * y + z * w);         R[4] = 1.0f - 2.0f * (x * x + z * z); R[5] = 2.0f * (y * z - x * w);
    R[6] = 2.0f * (x * z - y * w);         R[7] = 2.0f * (y * z + x * w);         R[8] = 1.0f - 2.0f * (x * x + y * y);
}

__device__ __forceinline__ float3 r_xform(const float R[9], const float p[3], float3 v) {
    return make_float3(
        p[0] + R[0] * v.x + R[1] * v.y + R[2] * v.z,
        p[1] + R[3] * v.x + R[4] * v.y + R[5] * v.z,
        p[2] + R[6] * v.x + R[7] * v.y + R[8] * v.z
    );
}

__device__ __forceinline__ float3 r_rot3(const float R[9], float3 v) {
    return make_float3(
        R[0] * v.x + R[1] * v.y + R[2] * v.z,
        R[3] * v.x + R[4] * v.y + R[5] * v.z,
        R[6] * v.x + R[7] * v.y + R[8] * v.z
    );
}

__device__ __forceinline__ float r_hash21(float x, float y) {
    float h = sinf(x * 127.1f + y * 311.7f) * 43758.5453123f;
    return h - floorf(h);
}

__device__ __forceinline__ float r_noise2(float x, float y) {
    float ix = floorf(x), iy = floorf(y);
    float fx = x - ix, fy = y - iy;
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uy = fy * fy * (3.0f - 2.0f * fy);
    float a = r_hash21(ix, iy);
    float b = r_hash21(ix + 1.0f, iy);
    float c = r_hash21(ix, iy + 1.0f);
    float d = r_hash21(ix + 1.0f, iy + 1.0f);
    return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}

__device__ __forceinline__ float r_fbm2(float x, float y) {
    float v = 0.0f, amp = 0.5f;
    for (int i = 0; i < 4; ++i) {
        v += amp * r_noise2(x, y);
        x = x * 2.03f + 13.7f;
        y = y * 2.01f - 9.1f;
        amp *= 0.5f;
    }
    return v;
}

__device__ __forceinline__ float r_hash1(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352dU;
    x ^= x >> 15;
    x *= 0x846ca68bU;
    x ^= x >> 16;
    return (float)(x & 0x00FFFFFFU) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ uint32_t r_depth_to_u32(float z, float z_far) {
    float zn = r_clamp01(z / fmaxf(z_far, 1e-4f));
    return (uint32_t)(zn * 4294967040.0f);
}

__device__ __forceinline__ float r_u32_to_depth(uint32_t d, float z_far) {
    return ((float)d / 4294967040.0f) * z_far;
}

__device__ __forceinline__ bool r_project(const RenderCamera& cam, float3 pw, float& sx, float& sy, float& zc) {
    float3 d = r_sub(pw, rf3(cam.eye[0], cam.eye[1], cam.eye[2]));
    zc = r_dot(d, rf3(cam.fwd[0], cam.fwd[1], cam.fwd[2]));
    if (zc <= 0.03f || zc >= cam.z_far) return false;
    float xc = r_dot(d, rf3(cam.right[0], cam.right[1], cam.right[2]));
    float yc = r_dot(d, rf3(cam.up[0], cam.up[1], cam.up[2]));
    float ndc_x = xc / (zc * cam.tan_half_x);
    float ndc_y = yc / (zc * cam.tan_half_y);
    sx = (ndc_x * 0.5f + 0.5f) * (float)cam.W;
    sy = (0.5f - ndc_y * 0.5f) * (float)cam.H;
    return isfinite(sx) && isfinite(sy);
}

__device__ __forceinline__ bool r_project_shadow(const RenderCamera& cam, float3 pw, float& sx, float& sy, float& zs) {
    float3 d = r_sub(pw, rf3(cam.sh_center[0], cam.sh_center[1], cam.sh_center[2]));
    float xc = r_dot(d, rf3(cam.sh_right[0], cam.sh_right[1], cam.sh_right[2]));
    float yc = r_dot(d, rf3(cam.sh_up[0], cam.sh_up[1], cam.sh_up[2]));
    float zc = r_dot(d, rf3(cam.sh_fwd[0], cam.sh_fwd[1], cam.sh_fwd[2])) + 0.5f * cam.sh_z_range;
    zs = r_clamp01(zc / fmaxf(cam.sh_z_range, 1e-4f));
    float u = xc / (2.0f * cam.sh_half_ext) + 0.5f;
    float v = 0.5f - yc / (2.0f * cam.sh_half_ext);
    sx = u * (float)cam.shadow_res;
    sy = v * (float)cam.shadow_res;
    return isfinite(sx) && isfinite(sy);
}

__device__ __forceinline__ void r_raster_tri_vis(
    const RenderCamera& cam,
    float3 v0, float3 v1, float3 v2,
    uint32_t prim_id,
    unsigned long long* __restrict__ vis
) {
    float x0, y0, z0, x1, y1, z1, x2, y2, z2;
    if (!r_project(cam, v0, x0, y0, z0) ||
        !r_project(cam, v1, x1, y1, z1) ||
        !r_project(cam, v2, x2, y2, z2)) return;

    float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    if (fabsf(area) < 0.05f) return;
    if (area < 0.0f) {
        float tx = x1, ty = y1, tz = z1; x1 = x2; y1 = y2; z1 = z2; x2 = tx; y2 = ty; z2 = tz;
        area = -area;
    }
    int min_x = max(0, (int)floorf(fminf(x0, fminf(x1, x2))));
    int max_x = min(cam.W - 1, (int)ceilf(fmaxf(x0, fmaxf(x1, x2))));
    int min_y = max(0, (int)floorf(fminf(y0, fminf(y1, y2))));
    int max_y = min(cam.H - 1, (int)ceilf(fmaxf(y0, fmaxf(y1, y2))));
    if (min_x > max_x || min_y > max_y) return;
    if ((max_x - min_x) > 512 || (max_y - min_y) > 512) return;

    float inv_area = 1.0f / area;
    float iz0 = 1.0f / z0, iz1 = 1.0f / z1, iz2 = 1.0f / z2;
    for (int py = min_y; py <= max_y; ++py) {
        float fpy = (float)py + 0.5f;
        for (int px = min_x; px <= max_x; ++px) {
            float fpx = (float)px + 0.5f;
            float w0 = ((x1 - fpx) * (y2 - fpy) - (y1 - fpy) * (x2 - fpx)) * inv_area;
            float w1 = ((x2 - fpx) * (y0 - fpy) - (y2 - fpy) * (x0 - fpx)) * inv_area;
            float w2 = 1.0f - w0 - w1;
            if (w0 >= -1e-4f && w1 >= -1e-4f && w2 >= -1e-4f) {
                float z = 1.0f / fmaxf(w0 * iz0 + w1 * iz1 + w2 * iz2, 1e-6f);
                uint32_t dz = r_depth_to_u32(z, cam.z_far);
                unsigned long long key = ((unsigned long long)dz << 32) | (unsigned long long)prim_id;
                atomicMin(vis + py * cam.W + px, key);
            }
        }
    }
}

__device__ __forceinline__ void r_raster_tri_shadow(
    const RenderCamera& cam,
    float3 v0, float3 v1, float3 v2,
    unsigned int* __restrict__ sh_z
) {
    float x0, y0, z0, x1, y1, z1, x2, y2, z2;
    if (!r_project_shadow(cam, v0, x0, y0, z0) ||
        !r_project_shadow(cam, v1, x1, y1, z1) ||
        !r_project_shadow(cam, v2, x2, y2, z2)) return;

    float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
    if (fabsf(area) < 0.04f) return;
    if (area < 0.0f) {
        float tx = x1, ty = y1, tz = z1; x1 = x2; y1 = y2; z1 = z2; x2 = tx; y2 = ty; z2 = tz;
        area = -area;
    }
    int S = cam.shadow_res;
    int min_x = max(0, (int)floorf(fminf(x0, fminf(x1, x2))));
    int max_x = min(S - 1, (int)ceilf(fmaxf(x0, fmaxf(x1, x2))));
    int min_y = max(0, (int)floorf(fminf(y0, fminf(y1, y2))));
    int max_y = min(S - 1, (int)ceilf(fmaxf(y0, fmaxf(y1, y2))));
    if (min_x > max_x || min_y > max_y) return;
    if ((max_x - min_x) > 256 || (max_y - min_y) > 256) return;

    float inv_area = 1.0f / area;
    for (int py = min_y; py <= max_y; ++py) {
        float fpy = (float)py + 0.5f;
        for (int px = min_x; px <= max_x; ++px) {
            float fpx = (float)px + 0.5f;
            float w0 = ((x1 - fpx) * (y2 - fpy) - (y1 - fpy) * (x2 - fpx)) * inv_area;
            float w1 = ((x2 - fpx) * (y0 - fpy) - (y2 - fpy) * (x0 - fpx)) * inv_area;
            float w2 = 1.0f - w0 - w1;
            if (w0 >= -1e-4f && w1 >= -1e-4f && w2 >= -1e-4f) {
                float z = w0 * z0 + w1 * z1 + w2 * z2;
                unsigned int dz = (unsigned int)(r_clamp01(z) * 4294967040.0f);
                atomicMin(sh_z + py * S + px, dz);
            }
        }
    }
}

__device__ __forceinline__ float r_sample_hf_bilinear(
    const float* __restrict__ hf,
    int nx, int ny,
    float hx0, float hx1, float hy0, float hy1,
    float wx, float wy
) {
    float fx = r_clamp01((wx - hx0) / fmaxf(hx1 - hx0, 1e-6f)) * (float)(nx - 1);
    float fy = r_clamp01((wy - hy0) / fmaxf(hy1 - hy0, 1e-6f)) * (float)(ny - 1);
    int i0 = max(0, min(nx - 2, (int)floorf(fx)));
    int j0 = max(0, min(ny - 2, (int)floorf(fy)));
    float tx = fx - (float)i0;
    float ty = fy - (float)j0;
    float h00 = hf[i0 * ny + j0];
    float h10 = hf[(i0 + 1) * ny + j0];
    float h01 = hf[i0 * ny + (j0 + 1)];
    float h11 = hf[(i0 + 1) * ny + (j0 + 1)];
    return (h00 * (1.0f - tx) + h10 * tx) * (1.0f - ty) + (h01 * (1.0f - tx) + h11 * tx) * ty;
}

__device__ __forceinline__ float r_terrain_height(
    const TerrainRenderParams& tp,
    const float* __restrict__ hf,
    float wx, float wy
) {
    if (hf != nullptr && (tp.kind == 0 || tp.kind == 1 || tp.kind == 2 || tp.kind == 4)) {
        if (wx >= tp.hx0 && wx <= tp.hx1 && wy >= tp.hy0 && wy <= tp.hy1) {
            return r_sample_hf_bilinear(hf, tp.hf_nx, tp.hf_ny, tp.hx0, tp.hx1, tp.hy0, tp.hy1, wx, wy);
        }
    }
    return tp.z_rest;
}

// Clear visibility buffer and shadow map.
__global__ void v2_ren_clear_kernel(
    int n_pix,
    int n_sh,
    unsigned long long* __restrict__ vis,
    unsigned int* __restrict__ sh_z
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_pix) vis[idx] = R_VIS_EMPTY;
    if (idx < n_sh) sh_z[idx] = 0xFFFFFFFFU;
}

// Precompute world-space transforms for every CAD mesh instance.
__global__ void v2_ren_build_inst_poses_kernel(
    int n_inst,
    const CadInstanceDesc* __restrict__ descs,
    const double* __restrict__ core_x,       // [D, 7]
    const float* __restrict__ wheel_poses,   // [12, 7]
    CadInstancePose* __restrict__ out_poses
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_inst) return;
    CadInstanceDesc d = descs[i];
    float bp[3], bq[4];
    if (d.body_id < 12) {
        const double* p = core_x + d.body_id * 7;
        bp[0] = (float)p[0]; bp[1] = (float)p[1]; bp[2] = (float)p[2];
        bq[0] = (float)p[3]; bq[1] = (float)p[4]; bq[2] = (float)p[5]; bq[3] = (float)p[6];
    } else {
        int wid = d.body_id - 12;
        const float* p = wheel_poses + wid * 7;
        bp[0] = p[0]; bp[1] = p[1]; bp[2] = p[2];
        bq[0] = p[3]; bq[1] = p[4]; bq[2] = p[5]; bq[3] = p[6];
    }
    float bR[9];
    r_qmat(bq, bR);
    float3 lp = r_xform(bR, bp, rf3(d.local_pos[0], d.local_pos[1], d.local_pos[2]));
    float wq[4];
    r_qmul(bq, d.local_quat, wq);

    CadInstancePose op;
    op.pos[0] = lp.x; op.pos[1] = lp.y; op.pos[2] = lp.z;
    r_qmat(wq, op.R);
    op.tri_start = d.tri_start;
    op.tri_count = d.tri_count;
    op.mat_id = d.mat_id;
    op._pad = 0;
    out_poses[i] = op;
}

// Build 48 dynamic 8-segment bowed spring-steel ribbon triangles (48 * 8 * 2 = 768 tris) from core_x.
__global__ void v2_ren_build_strips_kernel(
    const double* __restrict__ core_x,        // [348, 7]
    const int* __restrict__ strip_nodes,      // [48, 9]
    float half_width,                         // 0.010 m (20 mm wide strip)
    float* __restrict__ out_tri_v             // [768 * 9]
) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= 48 * 8) return;
    int s = q / 8;
    int e = q - s * 8;
    int n0 = strip_nodes[s * 9 + e];
    int n1 = strip_nodes[s * 9 + e + 1];
    const double* x0 = core_x + n0 * 7;
    const double* x1 = core_x + n1 * 7;
    float q0[4] = { (float)x0[3], (float)x0[4], (float)x0[5], (float)x0[6] };
    float q1[4] = { (float)x1[3], (float)x1[4], (float)x1[5], (float)x1[6] };
    float R0[9], R1[9];
    r_qmat(q0, R0); r_qmat(q1, R1);
    float3 side0 = r_mul(rf3(R0[1], R0[4], R0[7]), half_width);
    float3 side1 = r_mul(rf3(R1[1], R1[4], R1[7]), half_width);
    float3 p0 = rf3((float)x0[0], (float)x0[1], (float)x0[2]);
    float3 p1 = rf3((float)x1[0], (float)x1[1], (float)x1[2]);

    float3 a = r_sub(p0, side0);
    float3 b = r_add(p0, side0);
    float3 c = r_add(p1, side1);
    float3 d = r_sub(p1, side1);

    int t0 = (q * 2) * 9;
    out_tri_v[t0 + 0] = a.x; out_tri_v[t0 + 1] = a.y; out_tri_v[t0 + 2] = a.z;
    out_tri_v[t0 + 3] = b.x; out_tri_v[t0 + 4] = b.y; out_tri_v[t0 + 5] = b.z;
    out_tri_v[t0 + 6] = c.x; out_tri_v[t0 + 7] = c.y; out_tri_v[t0 + 8] = c.z;
    int t1 = (q * 2 + 1) * 9;
    out_tri_v[t1 + 0] = a.x; out_tri_v[t1 + 1] = a.y; out_tri_v[t1 + 2] = a.z;
    out_tri_v[t1 + 3] = c.x; out_tri_v[t1 + 4] = c.y; out_tri_v[t1 + 5] = c.z;
    out_tri_v[t1 + 6] = d.x; out_tri_v[t1 + 7] = d.y; out_tri_v[t1 + 8] = d.z;
}

// Rasterize all instanced CAD mesh triangles into shadow map and visibility buffer.
__global__ void v2_ren_raster_cad_kernel(
    RenderCamera cam,
    int total_inst_tris,
    const CadInstancePose* __restrict__ poses,
    const int* __restrict__ tri_inst_id,      // [total_inst_tris]
    const int* __restrict__ tri_local_idx,    // [total_inst_tris]
    const float* __restrict__ proto_v,        // [n_proto_tris * 9]
    unsigned long long* __restrict__ vis,
    unsigned int* __restrict__ sh_z
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_inst_tris) return;
    int inst_id = tri_inst_id[idx];
    int ltri = tri_local_idx[idx];
    CadInstancePose ip = poses[inst_id];
    int base = (ip.tri_start + ltri) * 9;
    float3 v0 = r_xform(ip.R, ip.pos, rf3(proto_v[base + 0], proto_v[base + 1], proto_v[base + 2]));
    float3 v1 = r_xform(ip.R, ip.pos, rf3(proto_v[base + 3], proto_v[base + 4], proto_v[base + 5]));
    float3 v2 = r_xform(ip.R, ip.pos, rf3(proto_v[base + 6], proto_v[base + 7], proto_v[base + 8]));

    r_raster_tri_shadow(cam, v0, v1, v2, sh_z);
    uint32_t prim_id = (R_TAG_CAD << 28) | ((uint32_t)inst_id << 18) | ((uint32_t)ltri & 0x3FFFFU);
    r_raster_tri_vis(cam, v0, v1, v2, prim_id, vis);
}

// Rasterize dynamic spring-steel strip triangles.
__global__ void v2_ren_raster_strips_kernel(
    RenderCamera cam,
    int n_tris,
    const float* __restrict__ strip_v,
    unsigned long long* __restrict__ vis,
    unsigned int* __restrict__ sh_z
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tris) return;
    int base = t * 9;
    float3 v0 = rf3(strip_v[base + 0], strip_v[base + 1], strip_v[base + 2]);
    float3 v1 = rf3(strip_v[base + 3], strip_v[base + 4], strip_v[base + 5]);
    float3 v2 = rf3(strip_v[base + 6], strip_v[base + 7], strip_v[base + 8]);
    r_raster_tri_shadow(cam, v0, v1, v2, sh_z);
    uint32_t prim_id = (R_TAG_STRIP << 28) | (uint32_t)t;
    r_raster_tri_vis(cam, v0, v1, v2, prim_id, vis);
}

// Rasterize 3D DEM stones as analytic ray-sphere impostors (crisp smooth pebbles + shadow stamps).
__global__ void v2_ren_raster_stones_kernel(
    RenderCamera cam,
    int n_stones,
    const float* __restrict__ stone_x,
    const float* __restrict__ stone_r,
    unsigned long long* __restrict__ vis,
    unsigned int* __restrict__ sh_z
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_stones) return;
    float3 c = rf3(stone_x[i * 3 + 0], stone_x[i * 3 + 1], stone_x[i * 3 + 2]);
    float rad = stone_r[i];

    // Shadow disc stamp
    float sx_s, sy_s, zs;
    if (r_project_shadow(cam, c, sx_s, sy_s, zs)) {
        float px_r = rad / (2.0f * cam.sh_half_ext) * (float)cam.shadow_res;
        int ir = max(1, min(16, (int)ceilf(px_r)));
        int cx_i = (int)floorf(sx_s), cy_i = (int)floorf(sy_s);
        int S = cam.shadow_res;
        unsigned int dzs = (unsigned int)(r_clamp01(zs - rad / cam.sh_z_range) * 4294967040.0f);
        for (int dy = -ir; dy <= ir; ++dy) {
            int py = cy_i + dy;
            if (py < 0 || py >= S) continue;
            for (int dx = -ir; dx <= ir; ++dx) {
                int px = cx_i + dx;
                if (px < 0 || px >= S) continue;
                if (dx * dx + dy * dy <= ir * ir) atomicMin(sh_z + py * S + px, dzs);
            }
        }
    }

    // Main camera analytic ray-sphere billboard
    float sx, sy, zc;
    if (!r_project(cam, c, sx, sy, zc)) return;
    float pr_y = rad / (zc * cam.tan_half_y) * (0.5f * (float)cam.H);
    float pr_x = rad / (zc * cam.tan_half_x) * (0.5f * (float)cam.W);
    int rx = max(1, min(48, (int)ceilf(pr_x * 1.15f)));
    int ry = max(1, min(48, (int)ceilf(pr_y * 1.15f)));
    int min_x = max(0, (int)floorf(sx) - rx);
    int max_x = min(cam.W - 1, (int)ceilf(sx) + rx);
    int min_y = max(0, (int)floorf(sy) - ry);
    int max_y = min(cam.H - 1, (int)ceilf(sy) + ry);
    if (min_x > max_x || min_y > max_y) return;

    float3 eye = rf3(cam.eye[0], cam.eye[1], cam.eye[2]);
    float3 cr = rf3(cam.right[0], cam.right[1], cam.right[2]);
    float3 cu = rf3(cam.up[0], cam.up[1], cam.up[2]);
    float3 cf = rf3(cam.fwd[0], cam.fwd[1], cam.fwd[2]);
    float3 oc = r_sub(eye, c);
    float oc2_r2 = r_dot(oc, oc) - rad * rad;
    uint32_t prim_id = (R_TAG_STONE << 28) | (uint32_t)i;

    for (int py = min_y; py <= max_y; ++py) {
        float ndc_y = 1.0f - 2.0f * (((float)py + 0.5f) / (float)cam.H);
        for (int px = min_x; px <= max_x; ++px) {
            float ndc_x = 2.0f * (((float)px + 0.5f) / (float)cam.W) - 1.0f;
            float3 rd = r_norm(r_add(cf, r_add(r_mul(cr, ndc_x * cam.tan_half_x), r_mul(cu, ndc_y * cam.tan_half_y))));
            float b = r_dot(oc, rd);
            float disc = b * b - oc2_r2;
            if (disc >= 0.0f) {
                float t = -b - sqrtf(disc);
                if (t > 0.03f) {
                    float z_cam = t * r_dot(rd, cf);
                    if (z_cam > 0.03f && z_cam < cam.z_far) {
                        uint32_t dz = r_depth_to_u32(z_cam, cam.z_far);
                        unsigned long long key = ((unsigned long long)dz << 32) | (unsigned long long)prim_id;
                        atomicMin(vis + py * cam.W + px, key);
                    }
                }
            }
        }
    }
}

// Rasterize living Cosserat grass blades straight from d_root_xy, d_blade_len, d_dpsi, d_soil_z.
__global__ void v2_ren_raster_grass_kernel(
    RenderCamera cam,
    TerrainRenderParams tp,
    int n_blades,
    int m_seg,
    const float* __restrict__ root_xy,
    const float* __restrict__ blade_len,
    const float* __restrict__ dpsi,
    const float* __restrict__ soil_z,
    unsigned long long* __restrict__ vis,
    unsigned int* __restrict__ sh_z
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_blades) return;
    float rx = root_xy[i * 2 + 0];
    float ry = root_xy[i * 2 + 1];
    float rz = r_terrain_height(tp, soil_z, rx, ry) - 0.002f;
    float blen = blade_len[i];
    float ds = blen / (float)max(m_seg, 1);

    float az = r_hash1((uint32_t)i * 2654435761U) * (2.0f * R_PI);
    float3 side_dir = rf3(-sinf(az), cosf(az), 0.0f);
    float half_w0 = 0.0038f;

    float3 cur = rf3(rx, ry, rz);
    float cum_x = 0.0f, cum_y = 0.0f;
    for (int k = 0; k < m_seg; ++k) {
        int b_off = (i * m_seg + k) * 2;
        cum_x += dpsi[b_off + 0];
        cum_y += dpsi[b_off + 1];
        float phi = sqrtf(cum_x * cum_x + cum_y * cum_y);
        float sp = (phi > 1e-5f) ? (sinf(phi) / phi) : 1.0f;
        float3 tang = rf3(sp * cum_x, sp * cum_y, cosf(phi));
        float3 nxt = r_add(cur, r_mul(tang, ds));

        float w0 = half_w0 * (1.0f - 0.72f * ((float)k / (float)m_seg));
        float w1 = half_w0 * (1.0f - 0.72f * ((float)(k + 1) / (float)m_seg));
        float3 a = r_sub(cur, r_mul(side_dir, w0));
        float3 b = r_add(cur, r_mul(side_dir, w0));
        float3 c = r_add(nxt, r_mul(side_dir, w1));
        float3 d = r_sub(nxt, r_mul(side_dir, w1));

        uint32_t prim_id = (R_TAG_GRASS << 28) | ((uint32_t)i * 8U + (uint32_t)k);
        r_raster_tri_vis(cam, a, b, c, prim_id, vis);
        r_raster_tri_vis(cam, a, c, d, prim_id, vis);
        if (k == m_seg - 1) {
            r_raster_tri_shadow(cam, a, b, c, sh_z);
        }
        cur = nxt;
    }
}

__device__ __forceinline__ float r_shadow_pcf(
    const RenderCamera& cam,
    float3 pw,
    float ndl,
    const unsigned int* __restrict__ sh_z
) {
    float sx, sy, zs;
    if (!r_project_shadow(cam, pw, sx, sy, zs)) return 1.0f;
    int S = cam.shadow_res;
    if (sx < 1.0f || sx >= (float)(S - 2) || sy < 1.0f || sy >= (float)(S - 2)) return 1.0f;
    float bias = fmaxf(0.0022f, 0.006f * (1.0f - ndl));
    int cx = (int)floorf(sx), cy = (int)floorf(sy);
    float lit = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            unsigned int stored = sh_z[(cy + dy) * S + (cx + dx)];
            float sz = (stored == 0xFFFFFFFFU) ? 1.0f : ((float)stored / 4294967040.0f);
            lit += ((zs - bias) <= sz) ? 1.0f : 0.0f;
        }
    }
    return lit * (1.0f / 9.0f);
}

__device__ __forceinline__ float3 r_shade_pbr(
    float3 albedo,
    float metallic,
    float roughness,
    float3 N,
    float3 V,
    float3 L,
    float shadow
) {
    roughness = fmaxf(0.04f, fminf(1.0f, roughness));
    float3 H = r_norm(r_add(L, V));
    float ndl = fmaxf(r_dot(N, L), 0.0f);
    float ndv = fmaxf(r_dot(N, V), 1e-4f);
    float ndh = fmaxf(r_dot(N, H), 0.0f);
    float hdv = fmaxf(r_dot(H, V), 0.0f);

    float3 F0 = r_lerp3(rf3(0.04f, 0.04f, 0.04f), albedo, metallic);
    float fres = powf(1.0f - hdv, 5.0f);
    float3 F = rf3(F0.x + (1.0f - F0.x) * fres, F0.y + (1.0f - F0.y) * fres, F0.z + (1.0f - F0.z) * fres);

    float a = roughness * roughness;
    float a2 = a * a;
    float denom = ndh * ndh * (a2 - 1.0f) + 1.0f;
    float D = a2 / fmaxf(R_PI * denom * denom, 1e-6f);

    float k = ((roughness + 1.0f) * (roughness + 1.0f)) * 0.125f;
    float g1 = ndv / (ndv * (1.0f - k) + k);
    float g2 = ndl / (ndl * (1.0f - k) + k);
    float G = g1 * g2;

    float3 spec = r_mul(F, (D * G) / fmaxf(4.0f * ndv * ndl, 1e-4f));
    float3 kd = rf3((1.0f - F.x) * (1.0f - metallic), (1.0f - F.y) * (1.0f - metallic), (1.0f - F.z) * (1.0f - metallic));
    float3 diff = rf3(kd.x * albedo.x / R_PI, kd.y * albedo.y / R_PI, kd.z * albedo.z / R_PI);

    float3 sun_col = rf3(3.1f, 2.98f, 2.75f);
    float3 direct = rf3((diff.x + spec.x) * sun_col.x * ndl * shadow,
                        (diff.y + spec.y) * sun_col.y * ndl * shadow,
                        (diff.z + spec.z) * sun_col.z * ndl * shadow);

    // Warm-cool studio/sky hemisphere IBL
    float hemi = 0.5f * N.z + 0.5f;
    float3 sky_amb = rf3(0.56f, 0.64f, 0.78f);
    float3 gnd_amb = rf3(0.28f, 0.25f, 0.22f);
    float3 amb_irr = r_lerp3(gnd_amb, sky_amb, hemi);
    float3 env_spec = r_mul(r_lerp3(rf3(0.32f, 0.30f, 0.28f), rf3(0.75f, 0.82f, 0.94f), r_clamp01(0.5f + 0.5f * (2.0f * r_dot(N, V) * N.z - V.z))), 0.45f * (1.0f - 0.65f * roughness));
    float3 indirect = rf3(
        (1.0f - metallic) * albedo.x * amb_irr.x + F0.x * env_spec.x,
        (1.0f - metallic) * albedo.y * amb_irr.y + F0.y * env_spec.y,
        (1.0f - metallic) * albedo.z * amb_irr.z + F0.z * env_spec.z
    );
    return r_add(direct, indirect);
}

__device__ __forceinline__ float3 r_aces_srgb(float3 c) {
    float r = r_clamp01((c.x * (2.51f * c.x + 0.03f)) / (c.x * (2.43f * c.x + 0.59f) + 0.14f));
    float g = r_clamp01((c.y * (2.51f * c.y + 0.03f)) / (c.y * (2.43f * c.y + 0.59f) + 0.14f));
    float b = r_clamp01((c.z * (2.51f * c.z + 0.03f)) / (c.z * (2.43f * c.z + 0.59f) + 0.14f));
    r = (r <= 0.0031308f) ? (12.92f * r) : (1.055f * powf(r, 1.0f / 2.4f) - 0.055f);
    g = (g <= 0.0031308f) ? (12.92f * g) : (1.055f * powf(g, 1.0f / 2.4f) - 0.055f);
    b = (b <= 0.0031308f) ? (12.92f * b) : (1.055f * powf(b, 1.0f / 2.4f) - 0.055f);
    return rf3(r_clamp01(r), r_clamp01(g), r_clamp01(b));
}

__device__ __forceinline__ float r_dist_to_polyline(const float* __restrict__ pts, int n_pts, float wx, float wy) {
    if (pts == nullptr || n_pts < 2) return 1e9f;
    float best = 1e9f;
    for (int i = 0; i < n_pts - 1; ++i) {
        float ax = pts[i * 2 + 0], ay = pts[i * 2 + 1];
        float bx = pts[(i + 1) * 2 + 0], by = pts[(i + 1) * 2 + 1];
        float abx = bx - ax, aby = by - ay;
        float ab2 = abx * abx + aby * aby;
        float u = (ab2 > 1e-10f) ? r_clamp01(((wx - ax) * abx + (wy - ay) * aby) / ab2) : 0.0f;
        float dx = wx - (ax + u * abx), dy = wy - (ay + u * aby);
        float d = sqrtf(dx * dx + dy * dy);
        if (d < best) best = d;
    }
    return best;
}

// Pass 3: Full-screen visibility resolve, terrain heightfield ray-march, PBR shading, PCF shadows & ACES.
__global__ void v2_ren_shade_kernel(
    RenderCamera cam,
    TerrainRenderParams tp,
    const unsigned long long* __restrict__ vis,
    const unsigned int* __restrict__ sh_z,
    const CadInstancePose* __restrict__ poses,
    const float* __restrict__ proto_v,
    const RenderMaterial* __restrict__ mats,
    const float* __restrict__ strip_v,
    const float* __restrict__ stone_x,
    const float* __restrict__ stone_q,
    const float* __restrict__ stone_r,
    const float* __restrict__ hf_cur,
    const float* __restrict__ hf_init,
    const float* __restrict__ path_xy,
    const float* __restrict__ trail_xy,
    unsigned char* __restrict__ out_rgb
) {
    int pix = blockIdx.x * blockDim.x + threadIdx.x;
    int total = cam.W * cam.H;
    if (pix >= total) return;

    int py = pix / cam.W;
    int px = pix - py * cam.W;
    float ndc_x = 2.0f * (((float)px + 0.5f) / (float)cam.W) - 1.0f;
    float ndc_y = 1.0f - 2.0f * (((float)py + 0.5f) / (float)cam.H);

    float3 eye = rf3(cam.eye[0], cam.eye[1], cam.eye[2]);
    float3 cr = rf3(cam.right[0], cam.right[1], cam.right[2]);
    float3 cu = rf3(cam.up[0], cam.up[1], cam.up[2]);
    float3 cf = rf3(cam.fwd[0], cam.fwd[1], cam.fwd[2]);
    float3 rd = r_norm(r_add(cf, r_add(r_mul(cr, ndc_x * cam.tan_half_x), r_mul(cu, ndc_y * cam.tan_half_y))));
    float3 V = r_mul(rd, -1.0f);
    float3 L = rf3(cam.sun_dir[0], cam.sun_dir[1], cam.sun_dir[2]);

    unsigned long long key = vis[pix];
    bool has_geom = (key != R_VIS_EMPTY);
    float z_geom = has_geom ? r_u32_to_depth((uint32_t)(key >> 32), cam.z_far) : cam.z_far;
    float t_geom = z_geom / fmaxf(r_dot(rd, cf), 1e-4f);

    // Analytic terrain intersection (deformed MPM/Grass heightfield rays never fall back to flat plane
    // inside the bed domain, so sunken wheels/strips inside ruts remain visible).
    bool hit_terrain = false;
    float t_ter = cam.z_far;
    float3 P_ter = rf3(0.0f, 0.0f, 0.0f);
    if (rd.z < -1e-4f) {
        float t_hi = (tp.z_rest + 0.025f - eye.z) / rd.z;
        float t_lo = (tp.z_rest - 0.065f - eye.z) / rd.z;
        float t_plane = (tp.z_rest - eye.z) / rd.z;
        bool has_hf = (hf_cur != nullptr && (tp.kind == 0 || tp.kind == 1 || tp.kind == 2 || tp.kind == 4));
        float px_p = eye.x + t_plane * rd.x;
        float py_p = eye.y + t_plane * rd.y;
        bool in_hf_box = has_hf && t_plane > 0.03f
            && px_p >= tp.hx0 - 0.05f && px_p <= tp.hx1 + 0.05f
            && py_p >= tp.hy0 - 0.05f && py_p <= tp.hy1 + 0.05f;
        if (in_hf_box) {
            float ts = fmaxf(0.03f, t_hi);
            float te = fminf(t_geom, t_lo);
            if (ts < te) {
                float h0 = r_terrain_height(tp, hf_cur, eye.x + ts * rd.x, eye.y + ts * rd.y);
                if ((eye.z + ts * rd.z) <= h0) {
                    hit_terrain = true;
                    t_ter = ts;
                } else {
                    const int STEPS = 18;
                    float dt_s = (te - ts) / (float)STEPS;
                    float prev_t = ts;
                    for (int s = 1; s <= STEPS; ++s) {
                        float tc = ts + dt_s * (float)s;
                        float hc = r_terrain_height(tp, hf_cur, eye.x + tc * rd.x, eye.y + tc * rd.y);
                        float diff = (eye.z + tc * rd.z) - hc;
                        if (diff <= 0.0f) {
                            float a = prev_t, b = tc;
                            for (int bi = 0; bi < 4; ++bi) {
                                float mid = 0.5f * (a + b);
                                float hm = r_terrain_height(tp, hf_cur, eye.x + mid * rd.x, eye.y + mid * rd.y);
                                if ((eye.z + mid * rd.z) - hm <= 0.0f) b = mid; else a = mid;
                            }
                            hit_terrain = true;
                            t_ter = 0.5f * (a + b);
                            break;
                        }
                        prev_t = tc;
                    }
                }
            }
        } else if (t_plane > 0.03f && t_plane < t_geom) {
            hit_terrain = true;
            t_ter = t_plane;
        }
        if (hit_terrain) {
            if (t_ter >= t_geom) {
                hit_terrain = false;
            } else {
                P_ter = r_add(eye, r_mul(rd, t_ter));
            }
        }
    }

    float3 col;
    float fog_dist = cam.z_far;
    float3 sky_bot = rf3(0.76f, 0.81f, 0.87f);
    float3 sky_top = rf3(0.36f, 0.50f, 0.72f);

    if (hit_terrain) {
        fog_dist = t_ter;
        float eps = 0.008f;
        float h_l = r_terrain_height(tp, hf_cur, P_ter.x - eps, P_ter.y);
        float h_r = r_terrain_height(tp, hf_cur, P_ter.x + eps, P_ter.y);
        float h_d = r_terrain_height(tp, hf_cur, P_ter.x, P_ter.y - eps);
        float h_u = r_terrain_height(tp, hf_cur, P_ter.x, P_ter.y + eps);
        float3 N = r_norm(rf3(h_l - h_r, h_d - h_u, 2.0f * eps));

        float dh = 0.0f;
        if (hf_cur != nullptr && hf_init != nullptr && (tp.kind == 0 || tp.kind == 1 || tp.kind == 2)
            && P_ter.x >= tp.hx0 && P_ter.x <= tp.hx1 && P_ter.y >= tp.hy0 && P_ter.y <= tp.hy1) {
            dh = r_terrain_height(tp, hf_cur, P_ter.x, P_ter.y) - r_sample_hf_bilinear(hf_init, tp.hf_nx, tp.hf_ny, tp.hx0, tp.hx1, tp.hy0, tp.hy1, P_ter.x, P_ter.y);
        }

        float nf = r_fbm2(P_ter.x * 18.0f, P_ter.y * 18.0f);
        float ng = r_hash21(floorf(P_ter.x * 420.0f), floorf(P_ter.y * 420.0f));
        float3 alb;
        float rough = 0.85f;
        float metal = 0.0f;
        if (tp.kind == 0) {
            // Dry quartz sand with gentle wind ripples & rut darkening
            float rip = 0.5f + 0.5f * sinf(P_ter.x * 42.0f + nf * 2.4f);
            float tint = 0.88f + 0.14f * nf + 0.04f * rip + 0.06f * (ng - 0.5f);
            alb = rf3(0.76f * tint, 0.65f * tint, 0.45f * tint);
            float rut_k = r_clamp01(-dh * 220.0f);
            alb = r_lerp3(alb, r_mul(alb, 0.72f), rut_k);
            N = r_norm(r_add(N, rf3(0.06f * cosf(P_ter.x * 42.0f + nf * 2.4f), 0.04f * (ng - 0.5f), 0.0f)));
            rough = 0.88f - 0.08f * ng;
        } else if (tp.kind == 1) {
            // Cohesive wet loam soil
            float tint = 0.80f + 0.24f * nf + 0.08f * (ng - 0.5f);
            alb = rf3(0.28f * tint, 0.20f * tint, 0.14f * tint);
            float rut_k = r_clamp01(-dh * 260.0f);
            alb = r_lerp3(alb, r_mul(alb, 0.66f), rut_k);
            N = r_norm(r_add(N, rf3(0.09f * (nf - 0.5f), 0.09f * (ng - 0.5f), 0.0f)));
            rough = 0.72f - 0.18f * rut_k;
        } else if (tp.kind == 2) {
            // Saturated glistening mud
            float tint = 0.78f + 0.26f * nf;
            alb = rf3(0.18f * tint, 0.13f * tint, 0.095f * tint);
            float wet = r_clamp01(0.45f + (-dh) * 280.0f + 0.35f * (1.0f - nf));
            alb = r_lerp3(alb, r_mul(alb, 0.62f), wet);
            N = r_norm(r_add(N, rf3(0.07f * (nf - 0.5f), 0.07f * (r_noise2(P_ter.x * 26.0f, P_ter.y * 26.0f) - 0.5f), 0.0f)));
            rough = 0.34f - 0.20f * wet;
        } else if (tp.kind == 3) {
            // Compacted gravel sub-bed beneath 3D stones
            float tint = 0.75f + 0.28f * nf + 0.14f * (ng - 0.5f);
            alb = rf3(0.24f * tint, 0.23f * tint, 0.21f * tint);
            rough = 0.90f;
        } else {
            // Organic grass root-mat topsoil
            float tint = 0.78f + 0.26f * nf;
            alb = rf3(0.14f * tint, 0.22f * tint, 0.09f * tint);
            rough = 0.86f;
        }

        // Optional crisp path & trail overlay on ground
        if (tp.n_path_pts >= 2 && path_xy != nullptr) {
            float d_path = r_dist_to_polyline(path_xy, tp.n_path_pts, P_ter.x, P_ter.y);
            if (d_path < 0.012f) {
                float aa = r_clamp01((0.012f - d_path) / 0.003f);
                alb = r_lerp3(alb, rf3(0.95f, 0.62f, 0.12f), 0.85f * aa);
                rough = r_lerp3(rf3(rough, 0, 0), rf3(0.4f, 0, 0), aa).x;
            }
        }
        if (tp.n_trail_pts >= 2 && trail_xy != nullptr) {
            float d_tr = r_dist_to_polyline(trail_xy, tp.n_trail_pts, P_ter.x, P_ter.y);
            if (d_tr < 0.008f) {
                float aa = r_clamp01((0.008f - d_tr) / 0.0025f);
                alb = r_lerp3(alb, rf3(0.14f, 0.78f, 0.92f), 0.85f * aa);
            }
        }

        float sh = r_shadow_pcf(cam, P_ter, fmaxf(r_dot(N, L), 0.0f), sh_z);
        col = r_shade_pbr(alb, metal, rough, N, V, L, sh);
    } else if (has_geom) {
        fog_dist = t_geom;
        uint32_t prim_id = (uint32_t)(key & 0xFFFFFFFFULL);
        uint32_t tag = prim_id >> 28;
        uint32_t payload = prim_id & 0x0FFFFFFFU;
        float3 P = r_add(eye, r_mul(rd, t_geom));
        float3 N = rf3(0.0f, 0.0f, 1.0f);
        float3 alb = rf3(0.5f, 0.5f, 0.5f);
        float metal = 0.1f, rough = 0.5f;

        if (tag == R_TAG_CAD) {
            int inst_id = (int)(payload >> 18);
            int ltri = (int)(payload & 0x3FFFFU);
            CadInstancePose ip = poses[inst_id];
            int base = (ip.tri_start + ltri) * 9;
            float3 v0 = r_xform(ip.R, ip.pos, rf3(proto_v[base + 0], proto_v[base + 1], proto_v[base + 2]));
            float3 v1 = r_xform(ip.R, ip.pos, rf3(proto_v[base + 3], proto_v[base + 4], proto_v[base + 5]));
            float3 v2 = r_xform(ip.R, ip.pos, rf3(proto_v[base + 6], proto_v[base + 7], proto_v[base + 8]));
            N = r_norm(r_cross(r_sub(v1, v0), r_sub(v2, v0)));
            if (r_dot(N, V) < 0.0f) N = r_mul(N, -1.0f);
            RenderMaterial m = mats[ip.mat_id];
            alb = rf3(m.albedo[0], m.albedo[1], m.albedo[2]);
            metal = m.metallic;
            rough = m.roughness;
        } else if (tag == R_TAG_STRIP) {
            int base = (int)payload * 9;
            float3 v0 = rf3(strip_v[base + 0], strip_v[base + 1], strip_v[base + 2]);
            float3 v1 = rf3(strip_v[base + 3], strip_v[base + 4], strip_v[base + 5]);
            float3 v2 = rf3(strip_v[base + 6], strip_v[base + 7], strip_v[base + 8]);
            N = r_norm(r_cross(r_sub(v1, v0), r_sub(v2, v0)));
            if (r_dot(N, V) < 0.0f) N = r_mul(N, -1.0f);
            // Blued 65Mn spring steel ribbons (crisp dark metallic blue-gunmetal)
            alb = rf3(0.08f, 0.11f, 0.15f);
            metal = 0.90f;
            rough = 0.22f;
        } else if (tag == R_TAG_STONE) {
            int i = (int)payload;
            float3 c = rf3(stone_x[i * 3 + 0], stone_x[i * 3 + 1], stone_x[i * 3 + 2]);
            N = r_norm(r_sub(P, c));
            float q[4] = { stone_q[i * 4 + 0], stone_q[i * 4 + 1], stone_q[i * 4 + 2], stone_q[i * 4 + 3] };
            float R_s[9];
            r_qmat(q, R_s);
            // Rotate normal into stone local frame so rolling/tumbling reveals stone speckle motion!
            float3 nl = rf3(
                R_s[0] * N.x + R_s[3] * N.y + R_s[6] * N.z,
                R_s[1] * N.x + R_s[4] * N.y + R_s[7] * N.z,
                R_s[2] * N.x + R_s[5] * N.y + R_s[8] * N.z
            );
            float tone = r_hash1((uint32_t)i * 747796405U + 2891336453U);
            float warm = r_hash1((uint32_t)i * 2246822519U + 3266489917U);
            float speck = r_fbm2(nl.x * 5.0f + nl.z * 3.0f, nl.y * 5.0f - nl.z * 2.0f);
            float base_v = (0.28f + 0.34f * tone) * (0.78f + 0.42f * speck);
            alb = rf3(base_v * (1.02f + 0.14f * warm), base_v * (0.98f + 0.06f * warm), base_v * (0.95f - 0.10f * warm));
            metal = 0.02f;
            rough = 0.78f - 0.14f * speck;
            (void)stone_r;
        } else if (tag == R_TAG_GRASS) {
            uint32_t b_id = payload >> 3;
            uint32_t seg = payload & 7U;
            float ht = ((float)seg + 0.5f) * 0.25f;
            float hv = r_hash1(b_id * 1597334677U);
            alb = r_lerp3(rf3(0.06f, 0.14f, 0.03f), rf3(0.24f + 0.12f * hv, 0.42f + 0.10f * hv, 0.09f), ht);
            N = r_norm(rf3(0.2f * (hv - 0.5f), -0.35f, 0.90f));
            metal = 0.0f;
            rough = 0.62f;
        }

        float sh = r_shadow_pcf(cam, P, fmaxf(r_dot(N, L), 0.0f), sh_z);
        col = r_shade_pbr(alb, metal, rough, N, V, L, sh);
    } else {
        float t_sky = r_clamp01(rd.z * 1.6f + 0.05f);
        col = r_lerp3(sky_bot, sky_top, t_sky);
    }

    // Distance atmospheric horizon blend
    float fog = 1.0f - expf(-0.085f * fmaxf(fog_dist - 1.4f, 0.0f));
    col = r_lerp3(col, sky_bot, r_clamp01(fog));

    float3 srgb = r_aces_srgb(col);
    out_rgb[pix * 3 + 0] = (unsigned char)min(255, max(0, (int)rintf(srgb.x * 255.0f)));
    out_rgb[pix * 3 + 1] = (unsigned char)min(255, max(0, (int)rintf(srgb.y * 255.0f)));
    out_rgb[pix * 3 + 2] = (unsigned char)min(255, max(0, (int)rintf(srgb.z * 255.0f)));
}

} // extern "C"
