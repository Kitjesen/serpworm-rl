//! Pure-Rust zero-dependency CUDA visibility-buffer PBR video & PNG renderer for SerpWorm PA12 v2.
//!
//! Features:
//! - Binary STL loader + `manifest.json` assembly parser matching `integrated_head_v2`.
//! - Zero-copy GPU rendering straight from live simulation VRAM (`core_x`, `wheel_poses_12`,
//!   `strip_nodes`, MPM `d_hf`/`d_hf_init`, DEM stones, Cosserat grass blades) via `v2_pbr_render.cu`.
//! - Minimal 5x7 bitmap HUD overlay (plain short metrics only).
//! - Zero-dep uncompressed-DEFLATE RGB PNG writer (`write_rgb_png`).
//! - `ffmpeg` stdin rawvideo H.264 pipe encoder (`h264_nvenc` auto-probe with `libx264` fallback).

use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, OnceLock};

use fg_robots::{V2_NUM_PLATES, V2_NUM_SEGMENTS, V2_NUM_STRIPS};
use serde::Deserialize;

use crate::kernels::build_v2_pbr_render_source;
use crate::nvrtc_driver::{CudaDeviceBuf, CudaFunction, CudaModule, NvrtcCudaRuntime};

// ============================================================================
// Public Configuration
// ============================================================================

/// Rendering outputs requested for a `RustV2CoupledEngine` episode.
#[derive(Clone, Debug)]
pub struct V2RenderConfig {
    pub width: u32,
    pub height: u32,
    pub mp4_path: Option<PathBuf>,
    pub keyframe_prefix: Option<PathBuf>,
    pub show_hud: bool,
    pub shadow_res: u32,
}

impl Default for V2RenderConfig {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            mp4_path: None,
            keyframe_prefix: None,
            show_hud: true,
            shadow_res: 2048,
        }
    }
}

/// Live GPU buffer view passed to [`V2CudaRenderer::render_frame`] each frame.
pub struct V2RenderFrameInput<'a> {
    pub terrain_kind: i32, // 0=sand, 1=soil, 2=mud, 3=gravel, 4=grass
    pub z_rest: f32,
    pub sim_time_s: f64,
    pub dist_m: f64,
    pub speed_cm_s: f64,
    pub core_x_ptr: u64,
    pub wheel_poses_ptr: u64,
    pub plate_centers_xy: &'a [[f64; 3]; V2_NUM_PLATES],

    // MPM / Grass heightfield (0 if unused)
    pub hf_cur_ptr: u64,
    pub hf_init_ptr: u64,
    pub hf_nx: i32,
    pub hf_ny: i32,
    pub hx0: f32,
    pub hx1: f32,
    pub hy0: f32,
    pub hy1: f32,

    // DEM stones (0 if unused)
    pub n_stones: i32,
    pub stone_x_ptr: u64,
    pub stone_q_ptr: u64,
    pub stone_r_ptr: u64,

    // Grass blades (0 if unused)
    pub n_blades: i32,
    pub grass_m_seg: i32,
    pub grass_root_xy_ptr: u64,
    pub grass_blade_len_ptr: u64,
    pub grass_dpsi_ptr: u64,
    pub grass_soil_z_ptr: u64,

    // Optional ground path & trail overlays
    pub path_xy: &'a [[f32; 2]],
    pub trail_xy: &'a [[f32; 2]],
}

// ============================================================================
// CUDA ABI Structs (exact match to `kernels/v2_pbr_render.cu`)
// ============================================================================

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct RenderCamera {
    w: i32,
    h: i32,
    eye: [f32; 3],
    right: [f32; 3],
    up: [f32; 3],
    fwd: [f32; 3],
    tan_half_x: f32,
    tan_half_y: f32,
    z_far: f32,
    shadow_res: i32,
    sun_dir: [f32; 3],
    sh_center: [f32; 3],
    sh_right: [f32; 3],
    sh_up: [f32; 3],
    sh_fwd: [f32; 3],
    sh_half_ext: f32,
    sh_z_range: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct RenderMaterial {
    albedo: [f32; 3],
    metallic: f32,
    roughness: f32,
    _pad: [f32; 3],
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct CadInstanceDesc {
    body_id: i32,
    tri_start: i32,
    tri_count: i32,
    mat_id: i32,
    local_pos: [f32; 3],
    local_quat: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug)]
struct TerrainRenderParams {
    kind: i32,
    hf_nx: i32,
    hf_ny: i32,
    hx0: f32,
    hx1: f32,
    hy0: f32,
    hy1: f32,
    z_rest: f32,
    n_path_pts: i32,
    n_trail_pts: i32,
}

// ============================================================================
// Manifest & Binary STL Loader
// ============================================================================

#[derive(Deserialize)]
struct ManifestPart {
    pos: [f32; 3],
    quat: [f32; 4],
    stl: String,
    role: String,
}

#[derive(Deserialize)]
struct ManifestAssembly {
    #[serde(default = "default_inter_gap")]
    inter_gap_m: f32,
    #[serde(default = "default_num_plates")]
    num_plates: usize,
    #[serde(default = "default_num_segments")]
    num_segments: usize,
    plate_even_tail_parts: Vec<ManifestPart>,
    plate_even_parts: Vec<ManifestPart>,
    plate_odd_parts: Vec<ManifestPart>,
    plate_odd_head_parts: Vec<ManifestPart>,
    head_parts: Vec<ManifestPart>,
    tail_parts: Vec<ManifestPart>,
    wheel_hub_left: Vec<ManifestPart>,
    wheel_hub_right: Vec<ManifestPart>,
}

fn default_inter_gap() -> f32 {
    0.0745
}
fn default_num_plates() -> usize {
    V2_NUM_PLATES
}
fn default_num_segments() -> usize {
    V2_NUM_SEGMENTS
}

fn build_material_palette() -> (Vec<RenderMaterial>, HashMap<&'static str, i32>) {
    let entries: &[(&'static str, [f32; 3], f32, f32)] = &[
        ("plate_blk", [0.10, 0.11, 0.13], 0.28, 0.35),
        ("carbon_fiber", [0.065, 0.072, 0.085], 0.14, 0.34),
        ("servo_violet", [0.11, 0.08, 0.16], 0.55, 0.28),
        ("alu_silver", [0.80, 0.83, 0.87], 0.92, 0.20),
        ("brass", [0.82, 0.62, 0.22], 0.92, 0.20),
        ("stainless", [0.84, 0.86, 0.90], 0.94, 0.16),
        ("rubber", [0.09, 0.095, 0.105], 0.00, 0.80),
        ("battery", [0.06, 0.08, 0.11], 0.10, 0.42),
        ("strap", [0.03, 0.032, 0.036], 0.02, 0.78),
        ("pcb_rdk", [0.05, 0.16, 0.11], 0.22, 0.38),
        ("mid360_body", [0.64, 0.68, 0.73], 0.88, 0.22),
        ("mid360_dome", [0.012, 0.018, 0.028], 0.08, 0.04),
        ("pa12_nylon", [0.075, 0.080, 0.088], 0.03, 0.56),
        ("spacer_blk", [0.045, 0.048, 0.054], 0.35, 0.42),
        ("cy15a_housing", [0.78, 0.81, 0.85], 0.92, 0.22),
        ("cy15a_ball", [0.92, 0.94, 0.97], 0.98, 0.06),
    ];
    let mut mats = Vec::with_capacity(entries.len());
    let mut map = HashMap::with_capacity(entries.len());
    for (idx, &(name, alb, m, r)) in entries.iter().enumerate() {
        mats.push(RenderMaterial {
            albedo: alb,
            metallic: m,
            roughness: r,
            _pad: [0.0; 3],
        });
        map.insert(name, idx as i32);
    }
    (mats, map)
}

fn load_binary_stl_verts(path: &Path) -> Result<(Vec<f32>, Vec<f32>, usize), String> {
    let bytes = fs::read(path).map_err(|e| format!("read STL {}: {e}", path.display()))?;
    if bytes.len() < 84 {
        return Err(format!("STL too short: {}", path.display()));
    }
    let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
    let expected = 84 + tri_count * 50;
    if bytes.len() < expected {
        return Err(format!(
            "STL {} truncated: got {} B, expected {} B ({} tris)",
            path.display(),
            bytes.len(),
            expected,
            tri_count
        ));
    }
    let mut verts = Vec::with_capacity(tri_count * 9);
    let mut face_n_unit = vec![[0.0_f32; 3]; tri_count];
    let mut adj: HashMap<[i64; 3], Vec<(usize, [f32; 3])>> = HashMap::new();
    let quant = |x: f32, y: f32, z: f32| -> [i64; 3] {
        [
            (x * 20000.0).round() as i64,
            (y * 20000.0).round() as i64,
            (z * 20000.0).round() as i64,
        ]
    };
    for t in 0..tri_count {
        let base = 84 + t * 50 + 12; // skip 3*f32 face normal
        let mut tv = [0.0_f32; 9];
        for c in 0..9 {
            let off = base + c * 4;
            let v = f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
            tv[c] = v;
            verts.push(v);
        }
        let e1 = [tv[3] - tv[0], tv[4] - tv[1], tv[5] - tv[2]];
        let e2 = [tv[6] - tv[0], tv[7] - tv[1], tv[8] - tv[2]];
        let fn_aw = v3_cross(e1, e2); // area-weighted face normal
        let len = (fn_aw[0] * fn_aw[0] + fn_aw[1] * fn_aw[1] + fn_aw[2] * fn_aw[2]).sqrt();
        let fn_u = if len > 1e-12 {
            [fn_aw[0] / len, fn_aw[1] / len, fn_aw[2] / len]
        } else {
            [0.0, 0.0, 1.0]
        };
        face_n_unit[t] = fn_u;
        for c in 0..3 {
            let key = quant(tv[c * 3], tv[c * 3 + 1], tv[c * 3 + 2]);
            adj.entry(key).or_default().push((t, fn_aw));
        }
    }
    let mut normals = Vec::with_capacity(tri_count * 9);
    const COS_CREASE: f32 = 0.788; // cos(38 deg)
    for t in 0..tri_count {
        let fn_t = face_n_unit[t];
        let b = t * 9;
        for c in 0..3 {
            let key = quant(verts[b + c * 3], verts[b + c * 3 + 1], verts[b + c * 3 + 2]);
            let mut sum = [0.0_f32; 3];
            if let Some(list) = adj.get(&key) {
                for &(ot, fn_o) in list {
                    let on = face_n_unit[ot];
                    let dp = fn_t[0] * on[0] + fn_t[1] * on[1] + fn_t[2] * on[2];
                    if dp >= COS_CREASE {
                        sum[0] += fn_o[0];
                        sum[1] += fn_o[1];
                        sum[2] += fn_o[2];
                    }
                }
            }
            let sl = (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]).sqrt();
            if sl > 1e-12 {
                normals.extend_from_slice(&[sum[0] / sl, sum[1] / sl, sum[2] / sl]);
            } else {
                normals.extend_from_slice(&fn_t);
            }
        }
    }
    Ok((verts, normals, tri_count))
}

struct LoadedCadAssembly {
    mats: Vec<RenderMaterial>,
    proto_v: Vec<f32>,
    proto_n: Vec<f32>,
    descs: Vec<CadInstanceDesc>,
    tri_inst_id: Vec<i32>,
    tri_local_idx: Vec<i32>,
}

fn load_v2_cad_assembly(assets_dir: &Path) -> Result<LoadedCadAssembly, String> {
    let manifest_path = assets_dir.join("manifest.json");
    let raw = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("read manifest {}: {e}", manifest_path.display()))?;
    let manifest: ManifestAssembly =
        serde_json::from_str(&raw).map_err(|e| format!("parse manifest.json: {e}"))?;

    let (mats, role_map) = build_material_palette();
    let mut proto_v = Vec::<f32>::new();
    let mut proto_n = Vec::<f32>::new();
    let mut mesh_ranges: HashMap<String, (i32, i32)> = HashMap::new();
    let mut descs = Vec::<CadInstanceDesc>::new();
    let mut tri_inst_id = Vec::<i32>::new();
    let mut tri_local_idx = Vec::<i32>::new();

    let mut get_mesh = |stl_name: &str| -> Result<(i32, i32), String> {
        if let Some(&pair) = mesh_ranges.get(stl_name) {
            return Ok(pair);
        }
        let path = assets_dir.join(stl_name);
        let (verts, norms, tc) = load_binary_stl_verts(&path)?;
        if tc > 0x3FFFF {
            return Err(format!("STL {stl_name} has {tc} tris > 262143 visibility pack limit"));
        }
        let start = (proto_v.len() / 9) as i32;
        proto_v.extend_from_slice(&verts);
        proto_n.extend_from_slice(&norms);
        let pair = (start, tc as i32);
        mesh_ranges.insert(stl_name.to_string(), pair);
        Ok(pair)
    };

    let mut emit_part = |body_id: i32,
                         stl: &str,
                         role: &str,
                         pos: [f32; 3],
                         quat: [f32; 4]|
     -> Result<(), String> {
        let (tri_start, tri_count) = get_mesh(stl)?;
        let mat_id = *role_map.get(role).unwrap_or(&0);
        let inst_id = descs.len() as i32;
        if inst_id >= 1024 {
            return Err("CAD instance count exceeds 10-bit visibility pack limit (1024)".into());
        }
        descs.push(CadInstanceDesc {
            body_id,
            tri_start,
            tri_count,
            mat_id,
            local_pos: pos,
            local_quat: quat,
        });
        for lt in 0..tri_count {
            tri_inst_id.push(inst_id);
            tri_local_idx.push(lt);
        }
        Ok(())
    };

    let dual_horns: Vec<&ManifestPart> = manifest
        .plate_even_parts
        .iter()
        .filter(|p| p.stl == "horn_dual_25t.stl")
        .collect();
    let n_plates = manifest.num_plates.min(V2_NUM_PLATES);
    let n_segs = manifest.num_segments.min(V2_NUM_SEGMENTS);

    for p in 0..n_plates {
        let bid = p as i32;
        if p == 0 {
            for it in &manifest.plate_even_tail_parts {
                emit_part(bid, &it.stl, &it.role, it.pos, it.quat)?;
            }
            for it in &manifest.tail_parts {
                emit_part(bid, &it.stl, &it.role, it.pos, it.quat)?;
            }
        } else if p % 2 == 0 {
            for it in &manifest.plate_even_parts {
                if it.stl == "horn_dual_25t.stl" {
                    continue;
                }
                emit_part(bid, &it.stl, &it.role, it.pos, it.quat)?;
            }
        } else if p < n_plates - 1 {
            for it in &manifest.plate_odd_parts {
                emit_part(bid, &it.stl, &it.role, it.pos, it.quat)?;
            }
            for hp in &dual_horns {
                let shifted = [hp.pos[0] - manifest.inter_gap_m, hp.pos[1], hp.pos[2]];
                emit_part(bid, &hp.stl, &hp.role, shifted, hp.quat)?;
            }
        } else {
            for it in &manifest.plate_odd_head_parts {
                emit_part(bid, &it.stl, &it.role, it.pos, it.quat)?;
            }
            for it in &manifest.head_parts {
                emit_part(bid, &it.stl, &it.role, it.pos, it.quat)?;
            }
        }
    }

    // Keep wheel.stl at its manifest hub-local offset on bodies 12..23 (wheel_poses_12).
    for s in 0..n_segs {
        let bid_l = (12 + 2 * s) as i32;
        let bid_r = (12 + 2 * s + 1) as i32;
        for it in &manifest.wheel_hub_left {
            emit_part(bid_l, &it.stl, &it.role, it.pos, it.quat)?;
        }
        for it in &manifest.wheel_hub_right {
            emit_part(bid_r, &it.stl, &it.role, it.pos, it.quat)?;
        }
    }

    Ok(LoadedCadAssembly {
        mats,
        proto_v,
        proto_n,
        descs,
        tri_inst_id,
        tri_local_idx,
    })
}

// ============================================================================
// Camera Framing
// ============================================================================

#[inline]
fn v3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn v3_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
#[inline]
fn v3_norm(a: [f32; 3]) -> [f32; 3] {
    let d = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    if d < 1e-12 {
        [0.0, 0.0, 1.0]
    } else {
        [a[0] / d, a[1] / d, a[2] / d]
    }
}

fn build_camera(
    w: u32,
    h: u32,
    shadow_res: u32,
    target: [f32; 3],
    eye: [f32; 3],
    fov_y_deg: f32,
) -> RenderCamera {
    let fwd = v3_norm(v3_sub(target, eye));
    let world_up = [0.0_f32, 0.0, 1.0];
    let right = v3_norm(v3_cross(fwd, world_up));
    let up = v3_norm(v3_cross(right, fwd));
    let tan_half_y = (fov_y_deg.to_radians() * 0.5).tan();
    let aspect = (w as f32) / (h.max(1) as f32);
    let tan_half_x = tan_half_y * aspect;

    // Cross-raking 3/4 golden-hour key light from upper-left (27.4 deg elev, 76 deg cross angle)
    // so robot casts sculpted shadows to screen-right and wheel trenches show strong 3D relief
    let sun_dir = v3_norm([-0.72_f32, 0.52, 0.46]);
    let sh_fwd = [-sun_dir[0], -sun_dir[1], -sun_dir[2]];
    let sh_right = v3_norm(v3_cross(sh_fwd, world_up));
    let sh_up = v3_norm(v3_cross(sh_right, sh_fwd));

    RenderCamera {
        w: w as i32,
        h: h as i32,
        eye,
        right,
        up,
        fwd,
        tan_half_x,
        tan_half_y,
        z_far: 18.0,
        shadow_res: shadow_res as i32,
        sun_dir,
        sh_center: [target[0], target[1], target[2] + 0.02],
        sh_right,
        sh_up,
        sh_fwd,
        sh_half_ext: 1.15,
        sh_z_range: 2.0,
    }
}

// ============================================================================
// Zero-Dependency PNG Writer (uncompressed DEFLATE stored blocks + CRC-32)
// ============================================================================

fn crc32_ieee(data: &[u8]) -> u32 {
    static TABLE: OnceLock<[u32; 256]> = OnceLock::new();
    let tbl = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for i in 0..256 {
            let mut c = i as u32;
            for _ in 0..8 {
                if (c & 1) != 0 {
                    c = 0xEDB8_8320 ^ (c >> 1);
                } else {
                    c >>= 1;
                }
            }
            t[i] = c;
        }
        t
    });
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c = tbl[((c ^ (b as u32)) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65521;
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in data {
        a = (a + byte as u32) % MOD_ADLER;
        b = (b + a) % MOD_ADLER;
    }
    (b << 16) | a
}

fn write_png_chunk(out: &mut impl Write, tag: &[u8; 4], payload: &[u8]) -> Result<(), String> {
    out.write_all(&(payload.len() as u32).to_be_bytes())
        .map_err(|e| format!("png write len: {e}"))?;
    out.write_all(tag)
        .map_err(|e| format!("png write tag: {e}"))?;
    out.write_all(payload)
        .map_err(|e| format!("png write data: {e}"))?;
    let mut crc_buf = Vec::with_capacity(4 + payload.len());
    crc_buf.extend_from_slice(tag);
    crc_buf.extend_from_slice(payload);
    let crc = crc32_ieee(&crc_buf);
    out.write_all(&crc.to_be_bytes())
        .map_err(|e| format!("png write crc: {e}"))
}

/// Write an RGB8 (`[height * width * 3]`) frame as a valid standalone PNG file.
pub fn write_rgb_png(path: &Path, width: u32, height: u32, rgb: &[u8]) -> Result<(), String> {
    let row_bytes = (width as usize) * 3;
    if rgb.len() != row_bytes * (height as usize) {
        return Err(format!(
            "write_rgb_png size mismatch: got {} B for {}x{}",
            rgb.len(),
            width,
            height
        ));
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("png mkdir: {e}"))?;
        }
    }
    let file = File::create(path).map_err(|e| format!("create png {}: {e}", path.display()))?;
    let mut out = BufWriter::new(file);
    out.write_all(b"\x89PNG\r\n\x1a\n")
        .map_err(|e| format!("png sig: {e}"))?;

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // RGB
    write_png_chunk(&mut out, b"IHDR", &ihdr)?;

    let raw_len = (row_bytes + 1) * (height as usize);
    let mut raw = Vec::with_capacity(raw_len);
    for y in 0..(height as usize) {
        raw.push(0); // filter type None
        let start = y * row_bytes;
        raw.extend_from_slice(&rgb[start..start + row_bytes]);
    }

    // Wrap raw scanlines in valid zlib stream with stored DEFLATE blocks (max 65535 B/block).
    let mut zlib = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 2) * 5 + 6);
    zlib.push(0x78); // CMF: DEFLATE, 32K window
    zlib.push(0x01); // FLG: no dict, check bits valid
    let mut offset = 0usize;
    while offset < raw.len() {
        let rem = raw.len() - offset;
        let chunk_len = rem.min(65535);
        let is_last = offset + chunk_len >= raw.len();
        zlib.push(if is_last { 1 } else { 0 });
        let len_u16 = chunk_len as u16;
        zlib.extend_from_slice(&len_u16.to_le_bytes());
        zlib.extend_from_slice(&(!len_u16).to_le_bytes());
        zlib.extend_from_slice(&raw[offset..offset + chunk_len]);
        offset += chunk_len;
    }
    zlib.extend_from_slice(&adler32(&raw).to_be_bytes());
    write_png_chunk(&mut out, b"IDAT", &zlib)?;
    write_png_chunk(&mut out, b"IEND", &[])?;
    out.flush().map_err(|e| format!("png flush: {e}"))
}

// ============================================================================
// Minimal 5x7 Bitmap Font HUD Stamp
// ============================================================================

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '=' => [0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000],
        _ => [0; 7],
    }
}

fn stamp_hud_text(rgb: &mut [u8], w: usize, h: usize, text: &str) {
    let scale = 2usize;
    let pad_x = 12usize;
    let pad_y = 8usize;
    let char_adv = 6 * scale;
    let box_x0 = 18usize;
    let box_y0 = 16usize;
    let box_w = text.len() * char_adv + pad_x * 2;
    let box_h = 7 * scale + pad_y * 2;
    let box_x1 = (box_x0 + box_w).min(w);
    let box_y1 = (box_y0 + box_h).min(h);
    if box_x0 >= w || box_y0 >= h {
        return;
    }

    for py in box_y0..box_y1 {
        for px in box_x0..box_x1 {
            let idx = (py * w + px) * 3;
            rgb[idx] = (rgb[idx] as u32 * 38 / 100 + 12) as u8;
            rgb[idx + 1] = (rgb[idx + 1] as u32 * 38 / 100 + 15) as u8;
            rgb[idx + 2] = (rgb[idx + 2] as u32 * 38 / 100 + 20) as u8;
        }
    }

    for (ci, ch) in text.chars().enumerate() {
        let rows = glyph_5x7(ch);
        let gx0 = box_x0 + pad_x + ci * char_adv;
        let gy0 = box_y0 + pad_y;
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5usize {
                if (bits & (1u8 << (4 - rx))) != 0 {
                    for sy in 0..scale {
                        let py = gy0 + ry * scale + sy;
                        if py >= h {
                            continue;
                        }
                        for sx in 0..scale {
                            let px = gx0 + rx * scale + sx;
                            if px >= w {
                                continue;
                            }
                            let idx = (py * w + px) * 3;
                            rgb[idx] = 242;
                            rgb[idx + 1] = 245;
                            rgb[idx + 2] = 248;
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// FFmpeg H.264 Stdin Pipe Encoder (`h264_nvenc` w/ `libx264` fallback)
// ============================================================================

fn detect_h264_encoder() -> &'static str {
    static ENC: OnceLock<&'static str> = OnceLock::new();
    *ENC.get_or_init(|| {
        let ok = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=black:s=128x128:d=0.04",
                "-frames:v",
                "1",
                "-c:v",
                "h264_nvenc",
                "-f",
                "null",
                "-",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        if ok { "h264_nvenc" } else { "libx264" }
    })
}

struct Mp4PipeEncoder {
    child: Child,
    stdin: Option<ChildStdin>,
    encoder: &'static str,
}

impl Mp4PipeEncoder {
    fn open(path: &Path, width: u32, height: u32, fps: f64) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| format!("mp4 mkdir: {e}"))?;
            }
        }
        let enc = detect_h264_encoder();
        let size_s = format!("{width}x{height}");
        let fps_s = format!("{fps:.3}");
        let mut cmd = Command::new("ffmpeg");
        cmd.args([
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            &size_s,
            "-r",
            &fps_s,
            "-i",
            "-",
            "-c:v",
            enc,
        ]);
        if enc == "h264_nvenc" {
            cmd.args(["-preset", "p4", "-cq", "19"]);
        } else {
            cmd.args(["-preset", "fast", "-crf", "19"]);
        }
        cmd.args(["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
            .arg(path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("spawn ffmpeg ({enc}) failed: {e}"))?;
        let stdin = child.stdin.take();
        Ok(Self {
            child,
            stdin,
            encoder: enc,
        })
    }

    fn write_frame(&mut self, rgb: &[u8]) -> Result<(), String> {
        let Some(stdin) = self.stdin.as_mut() else {
            return Err("ffmpeg stdin closed".into());
        };
        stdin
            .write_all(rgb)
            .map_err(|e| format!("ffmpeg write frame ({}) failed: {e}", self.encoder))
    }

    fn finish(mut self) -> Result<&'static str, String> {
        drop(self.stdin.take());
        let out = self
            .child
            .wait_with_output()
            .map_err(|e| format!("ffmpeg wait failed: {e}"))?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            return Err(format!("ffmpeg ({}) exited {}: {err}", self.encoder, out.status));
        }
        Ok(self.encoder)
    }
}

// ============================================================================
// Pure-Rust CUDA Visibility-Buffer PBR Renderer
// ============================================================================

/// Zero-Python CUDA visibility-buffer PBR renderer operating directly on simulation VRAM.
pub struct V2CudaRenderer {
    rt: Arc<NvrtcCudaRuntime>,
    _module: CudaModule,
    fn_clear: CudaFunction,
    fn_build_inst_poses: CudaFunction,
    fn_build_strips: CudaFunction,
    fn_raster_cad: CudaFunction,
    fn_raster_strips: CudaFunction,
    fn_raster_stones: CudaFunction,
    fn_raster_grass: CudaFunction,
    fn_shade: CudaFunction,
    fn_resolve_ssaa: CudaFunction,

    cfg: V2RenderConfig,
    n_inst: usize,
    total_inst_tris: usize,

    // Persistent GPU scene buffers
    d_mats: CudaDeviceBuf,
    d_proto_v: CudaDeviceBuf,
    d_proto_n: CudaDeviceBuf,
    d_inst_descs: CudaDeviceBuf,
    d_inst_poses: CudaDeviceBuf,
    d_tri_inst_id: CudaDeviceBuf,
    d_tri_local_idx: CudaDeviceBuf,
    d_strip_nodes: CudaDeviceBuf,
    d_strip_v: CudaDeviceBuf,
    d_strip_n: CudaDeviceBuf,
    d_vis: CudaDeviceBuf,
    d_sh_z: CudaDeviceBuf,
    d_ss_hdr: CudaDeviceBuf,
    d_out_rgb: CudaDeviceBuf,
    d_path_xy: Option<CudaDeviceBuf>,
    d_trail_xy: Option<CudaDeviceBuf>,
    host_rgb: Vec<u8>,

    encoder: Option<Mp4PipeEncoder>,
    pub frames_rendered: usize,
    pub total_render_ms: f64,
    first_frame_rgb: Option<Vec<u8>>,
    mid_frame_rgb: Option<Vec<u8>>,
    last_frame_rgb: Option<Vec<u8>>,
}

impl V2CudaRenderer {
    pub fn new(
        rt: Arc<NvrtcCudaRuntime>,
        assets_dir: &Path,
        strip_nodes: &[[i32; 9]],
        cfg: V2RenderConfig,
        fps: f64,
    ) -> Result<Self, String> {
        let width = (cfg.width & !1).max(64);
        let height = (cfg.height & !1).max(64);
        let shadow_res = cfg.shadow_res.max(256);
        let mut cfg_even = cfg;
        cfg_even.width = width;
        cfg_even.height = height;
        cfg_even.shadow_res = shadow_res;

        let cad = load_v2_cad_assembly(assets_dir)?;
        let n_inst = cad.descs.len();
        let total_inst_tris = cad.tri_inst_id.len();
        if strip_nodes.len() != V2_NUM_STRIPS {
            return Err(format!("expected {V2_NUM_STRIPS} strip rows, got {}", strip_nodes.len()));
        }
        let strip_flat: Vec<i32> = strip_nodes.iter().flat_map(|r| *r).collect();

        let art = rt.compile_cached(
            build_v2_pbr_render_source(),
            "fg_v2_pbr_render_f32",
            None,
            &["--std=c++17"],
            None,
            true,
        )?;
        let module = rt.load_module(&art.binary)?;
        let fn_clear = module.get_function("v2_ren_clear_kernel")?;
        let fn_build_inst_poses = module.get_function("v2_ren_build_inst_poses_kernel")?;
        let fn_build_strips = module.get_function("v2_ren_build_strips_kernel")?;
        let fn_raster_cad = module.get_function("v2_ren_raster_cad_kernel")?;
        let fn_raster_strips = module.get_function("v2_ren_raster_strips_kernel")?;
        let fn_raster_stones = module.get_function("v2_ren_raster_stones_kernel")?;
        let fn_raster_grass = module.get_function("v2_ren_raster_grass_kernel")?;
        let fn_shade = module.get_function("v2_ren_shade_kernel")?;
        let fn_resolve_ssaa = module.get_function("v2_ren_resolve_ssaa_kernel")?;

        let n_pix = (width as usize) * (height as usize);
        let n_ss_pix = ((width * 2) as usize) * ((height * 2) as usize);
        let n_sh = (shadow_res as usize) * (shadow_res as usize);

        let encoder = match &cfg_even.mp4_path {
            Some(p) => Some(Mp4PipeEncoder::open(p, width, height, fps)?),
            None => None,
        };

        Ok(Self {
            _module: module,
            fn_clear,
            fn_build_inst_poses,
            fn_build_strips,
            fn_raster_cad,
            fn_raster_strips,
            fn_raster_stones,
            fn_raster_grass,
            fn_shade,
            fn_resolve_ssaa,
            d_mats: rt.alloc_slice(&cad.mats)?,
            d_proto_v: rt.alloc_slice(&cad.proto_v)?,
            d_proto_n: rt.alloc_slice(&cad.proto_n)?,
            d_inst_descs: rt.alloc_slice(&cad.descs)?,
            d_inst_poses: rt.alloc_zeros(n_inst * 64)?,
            d_tri_inst_id: rt.alloc_slice(&cad.tri_inst_id)?,
            d_tri_local_idx: rt.alloc_slice(&cad.tri_local_idx)?,
            d_strip_nodes: rt.alloc_slice(&strip_flat)?,
            d_strip_v: rt.alloc_zeros(48 * 8 * 2 * 9 * 4)?,
            d_strip_n: rt.alloc_zeros(48 * 8 * 2 * 9 * 4)?,
            d_vis: rt.alloc_zeros(n_ss_pix * 8)?,
            d_sh_z: rt.alloc_zeros(n_sh * 4)?,
            d_ss_hdr: rt.alloc_zeros(n_ss_pix * 3 * 4)?,
            d_out_rgb: rt.alloc_zeros(n_pix * 3)?,
            d_path_xy: None,
            d_trail_xy: None,
            host_rgb: vec![0u8; n_pix * 3],
            rt,
            cfg: cfg_even,
            n_inst,
            total_inst_tris,
            encoder,
            frames_rendered: 0,
            total_render_ms: 0.0,
            first_frame_rgb: None,
            mid_frame_rgb: None,
            last_frame_rgb: None,
        })
    }

    pub fn render_frame(
        &mut self,
        inp: &V2RenderFrameInput<'_>,
        frame_idx: usize,
        total_frames: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let t0 = std::time::Instant::now();
        let w = self.cfg.width;
        let h = self.cfg.height;
        let ss_w = w * 2;
        let ss_h = h * 2;
        let n_pix = (w as usize) * (h as usize);
        let n_ss_pix = (ss_w as usize) * (ss_h as usize);
        let n_sh = (self.cfg.shadow_res as usize) * (self.cfg.shadow_res as usize);

        // Track robot center smoothly in 3/4 isometric studio view (front is -X).
        let mut cx = 0.0_f32;
        let mut cy = 0.0_f32;
        let mut cz = 0.0_f32;
        for p in inp.plate_centers_xy {
            cx += p[0] as f32;
            cy += p[1] as f32;
            cz += p[2] as f32;
        }
        let inv12 = 1.0_f32 / 12.0;
        let target = [cx * inv12 - 0.04, cy * inv12, cz * inv12 - 0.01];
        let eye = [target[0] - 0.78, target[1] - 0.96, target[2] + 0.56];
        let cam = build_camera(ss_w, ss_h, self.cfg.shadow_res, target, eye, 38.0);

        // Upload optional path/trail polylines (tiny).
        let mut n_path = 0i32;
        let mut p_path = 0u64;
        if inp.path_xy.len() >= 2 {
            let flat: Vec<f32> = inp.path_xy.iter().flat_map(|p| [p[0], p[1]]).collect();
            let buf = self.rt.alloc_slice(&flat)?;
            n_path = inp.path_xy.len() as i32;
            p_path = buf.device_ptr();
            self.d_path_xy = Some(buf);
        }
        let mut n_trail = 0i32;
        let mut p_trail = 0u64;
        if inp.trail_xy.len() >= 2 {
            let flat: Vec<f32> = inp.trail_xy.iter().flat_map(|p| [p[0], p[1]]).collect();
            let buf = self.rt.alloc_slice(&flat)?;
            n_trail = inp.trail_xy.len() as i32;
            p_trail = buf.device_ptr();
            self.d_trail_xy = Some(buf);
        }

        let mut tp = TerrainRenderParams {
            kind: inp.terrain_kind,
            hf_nx: inp.hf_nx,
            hf_ny: inp.hf_ny,
            hx0: inp.hx0,
            hx1: inp.hx1,
            hy0: inp.hy0,
            hy1: inp.hy1,
            z_rest: inp.z_rest,
            n_path_pts: n_path,
            n_trail_pts: n_trail,
        };

        // 1. Clear 2x2 SSAA visibility & shadow buffers
        let n_max = n_ss_pix.max(n_sh);
        let mut np_i = n_ss_pix as i32;
        let mut ns_i = n_sh as i32;
        let mut p_vis = self.d_vis.device_ptr();
        let mut p_shz = self.d_sh_z.device_ptr();
        let mut args_clr: [*mut c_void; 4] = [
            (&mut np_i as *mut i32).cast(),
            (&mut ns_i as *mut i32).cast(),
            (&mut p_vis as *mut u64).cast(),
            (&mut p_shz as *mut u64).cast(),
        ];
        unsafe {
            self.rt.launch_kernel(
                self.fn_clear,
                [(n_max as u32).div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut args_clr,
            )?;
        }

        // 2. Build CAD instance world transforms
        let mut ni_i = self.n_inst as i32;
        let mut p_desc = self.d_inst_descs.device_ptr();
        let mut p_cx = inp.core_x_ptr;
        let mut p_wp = inp.wheel_poses_ptr;
        let mut p_ip = self.d_inst_poses.device_ptr();
        let mut args_ip: [*mut c_void; 5] = [
            (&mut ni_i as *mut i32).cast(),
            (&mut p_desc as *mut u64).cast(),
            (&mut p_cx as *mut u64).cast(),
            (&mut p_wp as *mut u64).cast(),
            (&mut p_ip as *mut u64).cast(),
        ];
        unsafe {
            self.rt.launch_kernel(
                self.fn_build_inst_poses,
                [(self.n_inst as u32).div_ceil(128), 1, 1],
                [128, 1, 1],
                0,
                stream,
                &mut args_ip,
            )?;
        }

        // 3. Build 48 bowed spring-steel ribbons (768 tris) + smooth vertex normals
        let mut p_sn = self.d_strip_nodes.device_ptr();
        let mut hw = 0.010_f32;
        let mut p_sv = self.d_strip_v.device_ptr();
        let mut p_stn = self.d_strip_n.device_ptr();
        let mut args_st: [*mut c_void; 5] = [
            (&mut p_cx as *mut u64).cast(),
            (&mut p_sn as *mut u64).cast(),
            (&mut hw as *mut f32).cast(),
            (&mut p_sv as *mut u64).cast(),
            (&mut p_stn as *mut u64).cast(),
        ];
        unsafe {
            self.rt.launch_kernel(
                self.fn_build_strips,
                [(48u32 * 8).div_ceil(128), 1, 1],
                [128, 1, 1],
                0,
                stream,
                &mut args_st,
            )?;
        }

        // 4. Rasterize CAD triangles
        let mut cam_arg = cam;
        let mut tot_tri_i = self.total_inst_tris as i32;
        let mut p_ti = self.d_tri_inst_id.device_ptr();
        let mut p_tl = self.d_tri_local_idx.device_ptr();
        let mut p_pv = self.d_proto_v.device_ptr();
        let mut args_cad: [*mut c_void; 8] = [
            (&mut cam_arg as *mut RenderCamera).cast(),
            (&mut tot_tri_i as *mut i32).cast(),
            (&mut p_ip as *mut u64).cast(),
            (&mut p_ti as *mut u64).cast(),
            (&mut p_tl as *mut u64).cast(),
            (&mut p_pv as *mut u64).cast(),
            (&mut p_vis as *mut u64).cast(),
            (&mut p_shz as *mut u64).cast(),
        ];
        unsafe {
            self.rt.launch_kernel(
                self.fn_raster_cad,
                [(self.total_inst_tris as u32).div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut args_cad,
            )?;
        }

        // 5. Rasterize spring-steel strips
        let mut n_st_tris = (48 * 8 * 2) as i32;
        let mut args_rs: [*mut c_void; 5] = [
            (&mut cam_arg as *mut RenderCamera).cast(),
            (&mut n_st_tris as *mut i32).cast(),
            (&mut p_sv as *mut u64).cast(),
            (&mut p_vis as *mut u64).cast(),
            (&mut p_shz as *mut u64).cast(),
        ];
        unsafe {
            self.rt.launch_kernel(
                self.fn_raster_strips,
                [(n_st_tris as u32).div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut args_rs,
            )?;
        }

        // 6. Rasterize optional DEM stones
        if inp.n_stones > 0 && inp.stone_x_ptr != 0 && inp.stone_r_ptr != 0 {
            let mut n_stones = inp.n_stones;
            let mut p_sx = inp.stone_x_ptr;
            let mut p_sr = inp.stone_r_ptr;
            let mut args_st_r: [*mut c_void; 6] = [
                (&mut cam_arg as *mut RenderCamera).cast(),
                (&mut n_stones as *mut i32).cast(),
                (&mut p_sx as *mut u64).cast(),
                (&mut p_sr as *mut u64).cast(),
                (&mut p_vis as *mut u64).cast(),
                (&mut p_shz as *mut u64).cast(),
            ];
            unsafe {
                self.rt.launch_kernel(
                    self.fn_raster_stones,
                    [(n_stones as u32).div_ceil(256), 1, 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut args_st_r,
                )?;
            }
        }

        // 7. Rasterize optional Cosserat grass blades
        if inp.n_blades > 0 && inp.grass_root_xy_ptr != 0 && inp.grass_dpsi_ptr != 0 {
            let mut n_bl = inp.n_blades;
            let mut m_seg = inp.grass_m_seg;
            let mut p_rxy = inp.grass_root_xy_ptr;
            let mut p_bl = inp.grass_blade_len_ptr;
            let mut p_dp = inp.grass_dpsi_ptr;
            let mut p_sz = inp.grass_soil_z_ptr;
            let mut args_gr: [*mut c_void; 10] = [
                (&mut cam_arg as *mut RenderCamera).cast(),
                (&mut tp as *mut TerrainRenderParams).cast(),
                (&mut n_bl as *mut i32).cast(),
                (&mut m_seg as *mut i32).cast(),
                (&mut p_rxy as *mut u64).cast(),
                (&mut p_bl as *mut u64).cast(),
                (&mut p_dp as *mut u64).cast(),
                (&mut p_sz as *mut u64).cast(),
                (&mut p_vis as *mut u64).cast(),
                (&mut p_shz as *mut u64).cast(),
            ];
            unsafe {
                self.rt.launch_kernel(
                    self.fn_raster_grass,
                    [(n_bl as u32).div_ceil(256), 1, 1],
                    [256, 1, 1],
                    0,
                    stream,
                    &mut args_gr,
                )?;
            }
        }

        // 8. Full-screen 2x2 SSAA visibility resolve + linear HDR PBR shade
        let mut p_pn = self.d_proto_n.device_ptr();
        let mut p_mats = self.d_mats.device_ptr();
        let mut p_sx = inp.stone_x_ptr;
        let mut p_sq = inp.stone_q_ptr;
        let mut p_sr = inp.stone_r_ptr;
        let mut p_hfc = inp.hf_cur_ptr;
        let mut p_hfi = inp.hf_init_ptr;
        let mut p_hdr = self.d_ss_hdr.device_ptr();
        let mut args_sh: [*mut c_void; 20] = [
            (&mut cam_arg as *mut RenderCamera).cast(),
            (&mut tp as *mut TerrainRenderParams).cast(),
            (&mut p_vis as *mut u64).cast(),
            (&mut p_shz as *mut u64).cast(),
            (&mut p_ip as *mut u64).cast(),
            (&mut p_pv as *mut u64).cast(),
            (&mut p_pn as *mut u64).cast(),
            (&mut p_mats as *mut u64).cast(),
            (&mut p_sv as *mut u64).cast(),
            (&mut p_stn as *mut u64).cast(),
            (&mut p_cx as *mut u64).cast(),
            (&mut p_wp as *mut u64).cast(),
            (&mut p_sx as *mut u64).cast(),
            (&mut p_sq as *mut u64).cast(),
            (&mut p_sr as *mut u64).cast(),
            (&mut p_hfc as *mut u64).cast(),
            (&mut p_hfi as *mut u64).cast(),
            (&mut p_path as *mut u64).cast(),
            (&mut p_trail as *mut u64).cast(),
            (&mut p_hdr as *mut u64).cast(),
        ];
        unsafe {
            self.rt.launch_kernel(
                self.fn_shade,
                [(n_ss_pix as u32).div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut args_sh,
            )?;
        }

        // 9. 2x2 linear HDR box downsample + vignette + ACES filmic tonemap + sRGB encode
        let mut ow_i = w as i32;
        let mut oh_i = h as i32;
        let mut p_out = self.d_out_rgb.device_ptr();
        let mut args_ss: [*mut c_void; 4] = [
            (&mut ow_i as *mut i32).cast(),
            (&mut oh_i as *mut i32).cast(),
            (&mut p_hdr as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
        ];
        unsafe {
            self.rt.launch_kernel(
                self.fn_resolve_ssaa,
                [(n_pix as u32).div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                stream,
                &mut args_ss,
            )?;
            self.rt.synchronize_stream(stream)?;
        }

        self.d_out_rgb.copy_to_host(&mut self.host_rgb)?;

        if self.cfg.show_hud {
            let tname = match inp.terrain_kind {
                0 => "SAND",
                1 => "SOIL",
                2 => "MUD",
                3 => "GRAVEL",
                _ => "GRASS",
            };
            let label = format!(
                "{tname}  {:.1}S  {:.2}M  {:.1}CM/S",
                inp.sim_time_s, inp.dist_m, inp.speed_cm_s
            );
            stamp_hud_text(&mut self.host_rgb, w as usize, h as usize, &label);
        }

        if let Some(enc) = &mut self.encoder {
            enc.write_frame(&self.host_rgb)?;
        }
        if self.cfg.keyframe_prefix.is_some() {
            if frame_idx == 0 {
                self.first_frame_rgb = Some(self.host_rgb.clone());
            } else if frame_idx == total_frames / 2 {
                self.mid_frame_rgb = Some(self.host_rgb.clone());
            }
            if frame_idx + 1 == total_frames {
                self.last_frame_rgb = Some(self.host_rgb.clone());
            }
        }

        self.frames_rendered += 1;
        self.total_render_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(())
    }

    pub fn finish(mut self) -> Result<Option<&'static str>, String> {
        let w = self.cfg.width;
        let h = self.cfg.height;
        if let Some(prefix) = &self.cfg.keyframe_prefix {
            let prefix_s = prefix.to_string_lossy();
            if let Some(rgb) = &self.first_frame_rgb {
                write_rgb_png(Path::new(&format!("{prefix_s}_start.png")), w, h, rgb)?;
            }
            if let Some(rgb) = &self.mid_frame_rgb {
                write_rgb_png(Path::new(&format!("{prefix_s}_mid.png")), w, h, rgb)?;
            }
            if let Some(rgb) = &self.last_frame_rgb {
                write_rgb_png(Path::new(&format!("{prefix_s}_end.png")), w, h, rgb)?;
            }
        }
        let enc_used = match self.encoder.take() {
            Some(enc) => Some(enc.finish()?),
            None => None,
        };
        Ok(enc_used)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_write_rgb_png_signature_and_chunks() {
        let w = 16u32;
        let h = 12u32;
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 3) as usize;
                rgb[idx] = (x * 16) as u8;
                rgb[idx + 1] = (y * 20) as u8;
                rgb[idx + 2] = 120;
            }
        }
        stamp_hud_text(&mut rgb, w as usize, h as usize, "OK");
        let tmp = std::env::temp_dir().join("fg_v2_renderer_unit_test.png");
        write_rgb_png(&tmp, w, h, &rgb).expect("write png");
        let bytes = fs::read(&tmp).expect("read png");
        assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert_eq!(&bytes[12..16], b"IHDR");
        assert!(bytes.ends_with(b"IEND\xae\x42\x60\x82"));
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn test_v2_pbr_render_nvrtc_compile_and_smoke() {
        let rt = match NvrtcCudaRuntime::init(0, &[]) {
            Ok(r) => Arc::new(r),
            Err(_) => return,
        };
        let art = rt
            .compile_cached(
                build_v2_pbr_render_source(),
                "fg_v2_pbr_render_test",
                None,
                &["--std=c++17"],
                None,
                true,
            )
            .expect("v2_pbr_render.cu must compile with NVRTC");
        let module = rt.load_module(&art.binary).expect("load v2_pbr_render");
        for sym in [
            "v2_ren_clear_kernel",
            "v2_ren_build_inst_poses_kernel",
            "v2_ren_build_strips_kernel",
            "v2_ren_raster_cad_kernel",
            "v2_ren_raster_strips_kernel",
            "v2_ren_raster_stones_kernel",
            "v2_ren_raster_grass_kernel",
            "v2_ren_shade_kernel",
            "v2_ren_resolve_ssaa_kernel",
        ] {
            module.get_function(sym).expect(sym);
        }
        // Quick smoke check against real assets if present.
        let assets = Path::new("../../../assets/cad/meshes/integrated_head_v2");
        if !assets.join("manifest.json").is_file() {
            return;
        }
        let strip_nodes = [[0i32; 9]; V2_NUM_STRIPS];
        let cfg = V2RenderConfig {
            width: 320,
            height: 180,
            mp4_path: None,
            keyframe_prefix: None,
            show_hud: true,
            shadow_res: 256,
        };
        let mut ren = V2CudaRenderer::new(Arc::clone(&rt), assets, &strip_nodes, cfg, 30.0)
            .expect("init renderer");
        let d_core_x = rt.alloc_zeros(348 * 7 * 8).expect("alloc core_x");
        let d_wp = rt.alloc_zeros(12 * 7 * 4).expect("alloc wp");
        let plates = [[0.0_f64; 3]; V2_NUM_PLATES];
        let inp = V2RenderFrameInput {
            terrain_kind: 0,
            z_rest: -0.08,
            sim_time_s: 0.0,
            dist_m: 0.0,
            speed_cm_s: 0.0,
            core_x_ptr: d_core_x.device_ptr(),
            wheel_poses_ptr: d_wp.device_ptr(),
            plate_centers_xy: &plates,
            hf_cur_ptr: 0,
            hf_init_ptr: 0,
            hf_nx: 0,
            hf_ny: 0,
            hx0: 0.0,
            hx1: 0.0,
            hy0: 0.0,
            hy1: 0.0,
            n_stones: 0,
            stone_x_ptr: 0,
            stone_q_ptr: 0,
            stone_r_ptr: 0,
            n_blades: 0,
            grass_m_seg: 0,
            grass_root_xy_ptr: 0,
            grass_blade_len_ptr: 0,
            grass_dpsi_ptr: 0,
            grass_soil_z_ptr: 0,
            path_xy: &[],
            trail_xy: &[],
        };
        ren.render_frame(&inp, 0, 1, std::ptr::null_mut())
            .expect("render smoke frame");
        let non_zero = ren.host_rgb.iter().any(|&v| v != 0);
        assert!(non_zero, "rendered frame should not be all zeros");
        let _ = ren.finish().expect("finish renderer");
    }
}
