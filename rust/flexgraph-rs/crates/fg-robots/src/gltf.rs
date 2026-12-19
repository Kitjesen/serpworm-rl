//! Pure-Rust glTF 2.0 (`.gltf` JSON + base64 data URIs + external `.bin` URIs) and
//! binary `.glb` container (`0x46546C67`) parser, exporter, and `RigidFlexGraph` converter.
//!
//! Zero Python, zero extra crate dependencies (uses only `std`, `serde`, `serde_json`,
//! `thiserror`, `fg-math`, and `fg-ir`).
//!
//! Mirrors the conventions of `flexgraph/assets_zoo/gltf_importer.py`:
//! - Optional glTF Y-up (`+X` right, `+Y` up, `+Z` front) to robotics Z-up (`+X` right,
//!   `-Y` front, `+Z` up) root transform (`+90°` about `+X`).
//! - Full scene-graph `nodes` hierarchy traversal supporting both column-major `matrix`
//!   and TRS (`translation`, `rotation` `[x,y,z,w]`, `scale`) composition.
//! - All glTF 2.0 accessor component types (`BYTE`, `UNSIGNED_BYTE`, `SHORT`,
//!   `UNSIGNED_SHORT`, `UNSIGNED_INT`, `FLOAT`), normalized integer attributes,
//!   interleaved `byteStride`, indexed and non-indexed `TRIANGLES` primitives, and
//!   automatic smooth vertex normals when `NORMAL` is omitted.
//! - `pbrMetallicRoughness` material extraction and binary `.glb` round-trip encoding.

use fg_ir::{ColliderGeometry, IrError, MeshColliderSpec, RigidBodySpec, RigidFlexGraph};
use fg_math::{Mat3, Quat, Se3, Vec3};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::path::Path;
use thiserror::Error;

/// Binary `.glb` header magic (`b"glTF"` in little-endian: `0x46546C67`).
pub const GLB_MAGIC: u32 = 0x4654_6C67;
/// Supported glTF binary container version.
pub const GLB_VERSION: u32 = 2;
/// Binary `.glb` JSON chunk type (`b"JSON"` in little-endian: `0x4E4F534A`).
pub const GLB_CHUNK_JSON: u32 = 0x4E4F_534A;
/// Binary `.glb` BIN chunk type (`b"BIN\0"` in little-endian: `0x004E4942`).
pub const GLB_CHUNK_BIN: u32 = 0x004E_4942;

const COMP_BYTE: u32 = 5120;
const COMP_UNSIGNED_BYTE: u32 = 5121;
const COMP_SHORT: u32 = 5122;
const COMP_UNSIGNED_SHORT: u32 = 5123;
const COMP_UNSIGNED_INT: u32 = 5125;
const COMP_FLOAT: u32 = 5126;

const PRIM_MODE_TRIANGLES: u32 = 4;

/// Exact +90° rotation around `+X` mapping glTF Y-up to robotics Z-up (row-major 4x4).
const M_YUP_TO_ZUP: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// Exact -90° rotation around `+X` mapping robotics Z-up back to glTF Y-up (row-major 4x4).
const M_ZUP_TO_YUP: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

const EYE4: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// Errors returned by glTF 2.0 / binary `.glb` parsing, encoding, or graph conversion.
#[derive(Debug, Error)]
pub enum GltfError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("glTF JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("IR validation error: {0}")]
    Ir(#[from] IrError),
    #[error("invalid GLB container: {0}")]
    InvalidGlb(String),
    #[error("invalid glTF URI: {0}")]
    InvalidUri(String),
    #[error("invalid glTF accessor/buffer: {0}")]
    InvalidAccessor(String),
    #[error("invalid glTF scene hierarchy: {0}")]
    InvalidScene(String),
    #[error("unsupported glTF feature: {0}")]
    Unsupported(String),
}

/// Options controlling coordinate conversion during glTF / GLB import.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GltfParseOptions {
    /// Rotate root frame by `+90°` about `+X` to map glTF Y-up to robotics Z-up.
    pub convert_y_up_to_z_up: bool,
}

impl Default for GltfParseOptions {
    fn default() -> Self {
        Self {
            convert_y_up_to_z_up: true,
        }
    }
}

/// glTF 2.0 alpha rendering mode.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum GltfAlphaMode {
    #[default]
    Opaque,
    Mask,
    Blend,
}

/// Extracted glTF 2.0 `pbrMetallicRoughness` material descriptor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GltfMaterial {
    pub name: String,
    pub base_color_factor: [f64; 4],
    pub metallic_factor: f64,
    pub roughness_factor: f64,
    pub emissive_factor: [f64; 3],
    pub alpha_mode: GltfAlphaMode,
    pub alpha_cutoff: f64,
    pub double_sided: bool,
    pub base_color_texture_index: Option<usize>,
    pub metallic_roughness_texture_index: Option<usize>,
    pub normal_texture_index: Option<usize>,
}

impl Default for GltfMaterial {
    fn default() -> Self {
        Self {
            name: String::new(),
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            metallic_factor: 1.0,
            roughness_factor: 1.0,
            emissive_factor: [0.0, 0.0, 0.0],
            alpha_mode: GltfAlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
            base_color_texture_index: None,
            metallic_roughness_texture_index: None,
            normal_texture_index: None,
        }
    }
}

/// One decoded `TRIANGLES` mesh primitive paired with its resolved PBR material.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GltfMeshPrimitive {
    pub name: String,
    pub mesh_name: String,
    pub node_name: String,
    pub positions: Vec<[f64; 3]>,
    pub normals: Vec<[f64; 3]>,
    pub has_authored_normals: bool,
    pub uvs: Vec<[f64; 2]>,
    pub indices: Vec<[u32; 3]>,
    pub material_index: Option<usize>,
    pub material: GltfMaterial,
}

impl GltfMeshPrimitive {
    /// Number of vertices in this primitive.
    #[inline]
    pub fn num_vertices(&self) -> usize {
        self.positions.len()
    }

    /// Number of triangles in this primitive.
    #[inline]
    pub fn num_triangles(&self) -> usize {
        self.indices.len()
    }

    /// Axis-aligned bounding box `(min, max)` of vertex positions, if non-empty.
    pub fn aabb(&self) -> Option<([f64; 3], [f64; 3])> {
        let first = *self.positions.first()?;
        let mut lo = first;
        let mut hi = first;
        for p in &self.positions[1..] {
            for k in 0..3 {
                if p[k] < lo[k] {
                    lo[k] = p[k];
                }
                if p[k] > hi[k] {
                    hi[k] = p[k];
                }
            }
        }
        Some((lo, hi))
    }

    /// Bounding sphere `(center, radius)` enclosing all vertices, if non-empty.
    pub fn bounding_sphere(&self) -> Option<([f64; 3], f64)> {
        let (lo, hi) = self.aabb()?;
        let center = [
            0.5 * (lo[0] + hi[0]),
            0.5 * (lo[1] + hi[1]),
            0.5 * (lo[2] + hi[2]),
        ];
        let mut r2 = 0.0_f64;
        for p in &self.positions {
            let dx = p[0] - center[0];
            let dy = p[1] - center[1];
            let dz = p[2] - center[2];
            r2 = r2.max(dx * dx + dy * dy + dz * dz);
        }
        Some((center, r2.sqrt()))
    }
}

/// Scene-graph node storing authored TRS / matrix transform and resolved matrices.
///
/// `local_matrix` and `world_matrix` use standard column-vector row-major 4x4 layout
/// (`p_world = world_matrix * p_local`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GltfNode {
    pub index: usize,
    pub name: String,
    pub translation: [f64; 3],
    /// Unit quaternion `[x, y, z, w]` (glTF 2.0 convention).
    pub rotation_xyzw: [f64; 4],
    pub scale: [f64; 3],
    /// Optional authored 4x4 matrix converted from glTF column-major into row-major layout.
    pub matrix: Option<[[f64; 4]; 4]>,
    pub local_matrix: [[f64; 4]; 4],
    pub world_matrix: [[f64; 4]; 4],
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub mesh_index: Option<usize>,
    /// Indices into [`GltfSceneAsset::primitives`] emitted by this node.
    pub primitive_indices: Vec<usize>,
}

/// Decoded glTF 2.0 / `.glb` scene asset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GltfSceneAsset {
    pub name: String,
    pub version: String,
    pub generator: Option<String>,
    pub y_up_converted: bool,
    pub default_scene: Option<usize>,
    pub root_nodes: Vec<usize>,
    pub materials: Vec<GltfMaterial>,
    pub nodes: Vec<GltfNode>,
    /// World-space baked triangle primitives produced by traversing the scene graph.
    pub primitives: Vec<GltfMeshPrimitive>,
    /// Local-space triangle primitives grouped by glTF mesh index (`node.mesh_index`).
    pub local_meshes: Vec<Vec<GltfMeshPrimitive>>,
}

impl GltfSceneAsset {
    /// Total vertex count across all world-space primitives.
    pub fn num_vertices(&self) -> usize {
        self.primitives.iter().map(GltfMeshPrimitive::num_vertices).sum()
    }

    /// Total triangle count across all world-space primitives.
    pub fn num_triangles(&self) -> usize {
        self.primitives.iter().map(GltfMeshPrimitive::num_triangles).sum()
    }

    /// Combine all world-space primitives into a single `(positions, indices)` triangle mesh.
    pub fn combined_mesh(&self) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let mut verts = Vec::with_capacity(self.num_vertices());
        let mut tris = Vec::with_capacity(self.num_triangles());
        for prim in &self.primitives {
            let offset = verts.len() as u32;
            verts.extend_from_slice(&prim.positions);
            for &[a, b, c] in &prim.indices {
                tris.push([a + offset, b + offset, c + offset]);
            }
        }
        (verts, tris)
    }

    /// Axis-aligned bounding box `(min, max)` across all world-space primitives.
    pub fn aabb(&self) -> Option<([f64; 3], [f64; 3])> {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut any = false;
        for prim in &self.primitives {
            if let Some((plo, phi)) = prim.aabb() {
                any = true;
                for k in 0..3 {
                    lo[k] = lo[k].min(plo[k]);
                    hi[k] = hi[k].max(phi[k]);
                }
            }
        }
        if any {
            Some((lo, hi))
        } else {
            None
        }
    }
}

/// Options for converting a [`GltfSceneAsset`] into a [`RigidFlexGraph`].
#[derive(Clone, Debug, PartialEq)]
pub struct GltfGraphOptions {
    /// Material density (kg/m^3) used to compute mass and inertia from geometry volume.
    pub density: f64,
    /// Use bounding-sphere mass/inertia instead of AABB box approximation.
    pub use_bounding_sphere_mass: bool,
    /// Mark all generated rigid bodies as fixed (static environment geometry).
    pub fixed: bool,
    /// Lower bound on auto-computed body mass (kg) for thin/degenerate meshes.
    pub min_mass: f64,
    /// Lower bound on half-extents / sphere radius (m) for thin/degenerate meshes.
    pub min_half_extent: f64,
    /// Optional graph name override.
    pub name: Option<String>,
    /// Material profile ID assigned to generated `MeshColliderSpec` entries.
    pub material_profile_id: usize,
}

impl Default for GltfGraphOptions {
    fn default() -> Self {
        Self {
            density: 1000.0,
            use_bounding_sphere_mass: false,
            fixed: false,
            min_mass: 1e-3,
            min_half_extent: 1e-3,
            name: None,
            material_profile_id: 0,
        }
    }
}

// ============================================================================
// Pure-Rust Base64 & URI Decoding
// ============================================================================

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' | b'-' => Some(62),
        b'/' | b'_' => Some(63),
        _ => None,
    }
}

fn decode_base64(input: &str) -> Result<Vec<u8>, GltfError> {
    let filtered: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if filtered.is_empty() {
        return Ok(Vec::new());
    }
    if filtered.len() % 4 == 1 {
        return Err(GltfError::InvalidUri("invalid base64 length".into()));
    }
    let mut out = Vec::with_capacity((filtered.len() / 4 + 1) * 3);
    let mut i = 0;
    while i < filtered.len() {
        let b0 = filtered[i];
        let b1 = if i + 1 < filtered.len() {
            filtered[i + 1]
        } else {
            return Err(GltfError::InvalidUri("truncated base64 quantum".into()));
        };
        let v0 = b64_val(b0).ok_or_else(|| {
            GltfError::InvalidUri(format!("invalid base64 character '{}'", b0 as char))
        })?;
        let v1 = b64_val(b1).ok_or_else(|| {
            GltfError::InvalidUri(format!("invalid base64 character '{}'", b1 as char))
        })?;

        let b2 = filtered.get(i + 2).copied().unwrap_or(b'=');
        let b3 = filtered.get(i + 3).copied().unwrap_or(b'=');

        out.push((v0 << 2) | (v1 >> 4));
        if b2 == b'=' {
            if b3 != b'=' {
                return Err(GltfError::InvalidUri("malformed base64 padding".into()));
            }
            if i + 4 < filtered.len() {
                return Err(GltfError::InvalidUri(
                    "unexpected trailing data after base64 padding".into(),
                ));
            }
            break;
        }
        let v2 = b64_val(b2).ok_or_else(|| {
            GltfError::InvalidUri(format!("invalid base64 character '{}'", b2 as char))
        })?;
        out.push((v1 << 4) | (v2 >> 2));
        if b3 == b'=' {
            if i + 4 < filtered.len() {
                return Err(GltfError::InvalidUri(
                    "unexpected trailing data after base64 padding".into(),
                ));
            }
            break;
        }
        let v3 = b64_val(b3).ok_or_else(|| {
            GltfError::InvalidUri(format!("invalid base64 character '{}'", b3 as char))
        })?;
        out.push((v2 << 6) | v3);
        i += 4;
    }
    Ok(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode(s: &str) -> Result<Vec<u8>, GltfError> {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err(GltfError::InvalidUri(format!(
                    "truncated percent-escape in URI '{s}'"
                )));
            }
            let hi = hex_nibble(bytes[i + 1])
                .ok_or_else(|| GltfError::InvalidUri(format!("bad percent-escape in '{s}'")))?;
            let lo = hex_nibble(bytes[i + 2])
                .ok_or_else(|| GltfError::InvalidUri(format!("bad percent-escape in '{s}'")))?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    Ok(out)
}

fn decode_uri_bytes(uri: &str, base_dir: Option<&Path>) -> Result<Vec<u8>, GltfError> {
    if let Some(rest) = uri.strip_prefix("data:") {
        let (header, payload) = rest
            .split_once(',')
            .ok_or_else(|| GltfError::InvalidUri("data URI missing ',' separator".into()))?;
        if header.to_ascii_lowercase().ends_with(";base64") {
            return decode_base64(payload);
        }
        return percent_decode(payload);
    }
    let dir = base_dir.ok_or_else(|| {
        GltfError::InvalidUri(format!(
            "cannot resolve relative glTF URI '{uri}' without base directory"
        ))
    })?;
    let rel_bytes = percent_decode(uri)?;
    let rel_str = std::str::from_utf8(&rel_bytes)
        .map_err(|_| GltfError::InvalidUri(format!("non-UTF-8 glTF URI '{uri}'")))?;
    let p = dir.join(rel_str);
    if !p.is_file() {
        return Err(GltfError::InvalidUri(format!(
            "glTF external buffer not found: {}",
            p.display()
        )));
    }
    Ok(std::fs::read(p)?)
}

// ============================================================================
// Pure-Rust Base64 Encoder (used by unit tests / helpers)
// ============================================================================

#[cfg(test)]
fn encode_base64(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(((data.len() + 2) / 3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0];
        let b1 = chunk.get(1).copied().unwrap_or(0);
        let b2 = chunk.get(2).copied().unwrap_or(0);
        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[(((b1 & 0x0F) << 2) | (b2 >> 6)) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(b2 & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

// ============================================================================
// 4x4 Affine Matrix & Geometry Helpers
// ============================================================================

fn mat4_mul(a: &[[f64; 4]; 4], b: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut c = [[0.0; 4]; 4];
    for i in 0..4 {
        for k in 0..4 {
            let aik = a[i][k];
            for j in 0..4 {
                c[i][j] += aik * b[k][j];
            }
        }
    }
    c
}

fn mat4_linear3(m: &[[f64; 4]; 4]) -> Mat3 {
    Mat3([
        [m[0][0], m[0][1], m[0][2]],
        [m[1][0], m[1][1], m[1][2]],
        [m[2][0], m[2][1], m[2][2]],
    ])
}

fn mat4_translation(m: &[[f64; 4]; 4]) -> Vec3 {
    Vec3::new(m[0][3], m[1][3], m[2][3])
}

fn mat4_transform_point(m: &[[f64; 4]; 4], p: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

fn mat4_from_trs(t: [f64; 3], q_xyzw: [f64; 4], s: [f64; 3]) -> [[f64; 4]; 4] {
    let r = Quat::new(q_xyzw[0], q_xyzw[1], q_xyzw[2], q_xyzw[3])
        .normalized()
        .to_mat3()
        .0;
    [
        [r[0][0] * s[0], r[0][1] * s[1], r[0][2] * s[2], t[0]],
        [r[1][0] * s[0], r[1][1] * s[1], r[1][2] * s[2], t[1]],
        [r[2][0] * s[0], r[2][1] * s[1], r[2][2] * s[2], t[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Polar re-orthogonalization projecting a near-rotation 3x3 matrix onto `SO(3)`.
fn polar_so3(a: Mat3) -> Mat3 {
    let mut r = a;
    for _ in 0..12 {
        let Some(ri) = r.inv() else {
            break;
        };
        let next = 0.5 * (r + ri.transpose());
        let diff = (next - r).max_abs();
        r = next;
        if diff < 1e-13 {
            break;
        }
    }
    if r.det() < 0.0 {
        let c0 = -r.col(0);
        r = Mat3::from_cols(c0, r.col(1), r.col(2));
    }
    // Fallback Gram-Schmidt if singular input prevented polar convergence.
    let err = (r.transpose().mul_mat(r) - Mat3::IDENTITY).max_abs();
    if err > 1e-6 || !err.is_finite() {
        let c0 = a.col(0).normalized_or(Vec3::EX);
        let c1_raw = a.col(1) - c0 * c0.dot(a.col(1));
        let helper = if c0.x().abs() < 0.9 { Vec3::EX } else { Vec3::EY };
        let c1 = c1_raw.normalized_or(c0.cross(helper).normalized());
        let c2 = c0.cross(c1).normalized();
        r = Mat3::from_cols(c0, c1, c2);
    }
    r
}

/// Decompose a row-major 4x4 affine matrix into `(translation, rotation_so3, scale)`.
fn decompose_mat4(m: &[[f64; 4]; 4]) -> (Vec3, Quat, [f64; 3]) {
    let pos = mat4_translation(m);
    let a = mat4_linear3(m);
    let c0 = a.col(0);
    let c1 = a.col(1);
    let c2 = a.col(2);
    let mut sx = c0.norm();
    let sy = c1.norm();
    let sz = c2.norm();
    let sx_safe = if sx > 1e-12 { sx } else { 1.0 };
    let sy_safe = if sy > 1e-12 { sy } else { 1.0 };
    let sz_safe = if sz > 1e-12 { sz } else { 1.0 };
    let mut r = Mat3::from_cols(c0 / sx_safe, c1 / sy_safe, c2 / sz_safe);
    if r.det() < 0.0 {
        sx = -sx;
        r = Mat3::from_cols(-r.col(0), r.col(1), r.col(2));
    }
    let r_ortho = polar_so3(r);
    let q = Quat::from_mat3(r_ortho);
    (pos, q, [sx, sy, sz])
}

/// Compute smooth area-weighted vertex normals for a triangle mesh.
fn compute_vertex_normals(positions: &[[f64; 3]], indices: &[[u32; 3]]) -> Vec<[f64; 3]> {
    let mut accum = vec![Vec3::ZERO; positions.len()];
    for &[i0, i1, i2] in indices {
        let p0 = Vec3(positions[i0 as usize]);
        let p1 = Vec3(positions[i1 as usize]);
        let p2 = Vec3(positions[i2 as usize]);
        let n = (p1 - p0).cross(p2 - p0);
        accum[i0 as usize] += n;
        accum[i1 as usize] += n;
        accum[i2 as usize] += n;
    }
    accum
        .into_iter()
        .map(|n| n.normalized_or(Vec3::EZ).0)
        .collect()
}

// ============================================================================
// Internal Serde Schema for glTF 2.0 JSON
// ============================================================================

#[derive(Debug, Deserialize)]
struct RawGltf {
    #[serde(default)]
    asset: RawAsset,
    scene: Option<usize>,
    #[serde(default)]
    scenes: Vec<RawScene>,
    #[serde(default)]
    nodes: Vec<RawNode>,
    #[serde(default)]
    meshes: Vec<RawMesh>,
    #[serde(default)]
    materials: Vec<RawMaterial>,
    #[serde(default)]
    accessors: Vec<RawAccessor>,
    #[serde(default, rename = "bufferViews")]
    buffer_views: Vec<RawBufferView>,
    #[serde(default)]
    buffers: Vec<RawBuffer>,
}

#[derive(Debug, Default, Deserialize)]
struct RawAsset {
    #[serde(default)]
    version: String,
    generator: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct RawScene {
    #[serde(default)]
    nodes: Vec<usize>,
}

#[derive(Debug, Default, Deserialize)]
struct RawNode {
    name: Option<String>,
    mesh: Option<usize>,
    #[serde(default)]
    children: Vec<usize>,
    translation: Option<[f64; 3]>,
    rotation: Option<[f64; 4]>,
    scale: Option<[f64; 3]>,
    matrix: Option<[f64; 16]>,
}

#[derive(Debug, Default, Deserialize)]
struct RawMesh {
    name: Option<String>,
    #[serde(default)]
    primitives: Vec<RawPrimitive>,
}

#[derive(Debug, Default, Deserialize)]
struct RawPrimitive {
    #[serde(default)]
    attributes: std::collections::BTreeMap<String, usize>,
    indices: Option<usize>,
    material: Option<usize>,
    mode: Option<u32>,
}

#[derive(Debug, Default, Deserialize)]
struct RawMaterial {
    name: Option<String>,
    #[serde(rename = "pbrMetallicRoughness")]
    pbr_metallic_roughness: Option<RawPbrMetallicRoughness>,
    #[serde(rename = "emissiveFactor")]
    emissive_factor: Option<[f64; 3]>,
    #[serde(rename = "alphaMode")]
    alpha_mode: Option<GltfAlphaMode>,
    #[serde(rename = "alphaCutoff")]
    alpha_cutoff: Option<f64>,
    #[serde(default, rename = "doubleSided")]
    double_sided: bool,
    #[serde(rename = "normalTexture")]
    normal_texture: Option<RawTextureInfo>,
}

#[derive(Debug, Default, Deserialize)]
struct RawPbrMetallicRoughness {
    #[serde(rename = "baseColorFactor")]
    base_color_factor: Option<[f64; 4]>,
    #[serde(rename = "metallicFactor")]
    metallic_factor: Option<f64>,
    #[serde(rename = "roughnessFactor")]
    roughness_factor: Option<f64>,
    #[serde(rename = "baseColorTexture")]
    base_color_texture: Option<RawTextureInfo>,
    #[serde(rename = "metallicRoughnessTexture")]
    metallic_roughness_texture: Option<RawTextureInfo>,
}

#[derive(Debug, Deserialize)]
struct RawTextureInfo {
    index: usize,
}

#[derive(Debug, Deserialize)]
struct RawAccessor {
    #[serde(rename = "bufferView")]
    buffer_view: Option<usize>,
    #[serde(default, rename = "byteOffset")]
    byte_offset: usize,
    #[serde(rename = "componentType")]
    component_type: u32,
    #[serde(default)]
    normalized: bool,
    count: usize,
    #[serde(rename = "type")]
    acc_type: String,
}

#[derive(Debug, Deserialize)]
struct RawBufferView {
    buffer: usize,
    #[serde(default, rename = "byteOffset")]
    byte_offset: usize,
    #[serde(rename = "byteLength")]
    byte_length: usize,
    #[serde(rename = "byteStride")]
    byte_stride: Option<usize>,
}

#[derive(Debug, Default, Deserialize)]
struct RawBuffer {
    uri: Option<String>,
    #[serde(default, rename = "byteLength")]
    byte_length: usize,
}

// ============================================================================
// Accessor Decoding
// ============================================================================

fn component_byte_size(comp_type: u32) -> Result<usize, GltfError> {
    match comp_type {
        COMP_BYTE | COMP_UNSIGNED_BYTE => Ok(1),
        COMP_SHORT | COMP_UNSIGNED_SHORT => Ok(2),
        COMP_UNSIGNED_INT | COMP_FLOAT => Ok(4),
        _ => Err(GltfError::InvalidAccessor(format!(
            "unsupported componentType {comp_type}"
        ))),
    }
}

fn type_component_count(acc_type: &str) -> Result<usize, GltfError> {
    match acc_type {
        "SCALAR" => Ok(1),
        "VEC2" => Ok(2),
        "VEC3" => Ok(3),
        "VEC4" | "MAT2" => Ok(4),
        "MAT3" => Ok(9),
        "MAT4" => Ok(16),
        _ => Err(GltfError::InvalidAccessor(format!(
            "unsupported accessor type '{acc_type}'"
        ))),
    }
}

fn read_component_f64(slice: &[u8], comp_type: u32, normalized: bool) -> Result<f64, GltfError> {
    match comp_type {
        COMP_BYTE => {
            let v = slice[0] as i8;
            Ok(if normalized {
                ((v as f64) / 127.0).max(-1.0)
            } else {
                v as f64
            })
        }
        COMP_UNSIGNED_BYTE => {
            let v = slice[0];
            Ok(if normalized {
                (v as f64) / 255.0
            } else {
                v as f64
            })
        }
        COMP_SHORT => {
            let v = i16::from_le_bytes([slice[0], slice[1]]);
            Ok(if normalized {
                ((v as f64) / 32767.0).max(-1.0)
            } else {
                v as f64
            })
        }
        COMP_UNSIGNED_SHORT => {
            let v = u16::from_le_bytes([slice[0], slice[1]]);
            Ok(if normalized {
                (v as f64) / 65535.0
            } else {
                v as f64
            })
        }
        COMP_UNSIGNED_INT => {
            let v = u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
            Ok(v as f64)
        }
        COMP_FLOAT => {
            let v = f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
            Ok(v as f64)
        }
        _ => Err(GltfError::InvalidAccessor(format!(
            "unsupported componentType {comp_type}"
        ))),
    }
}

fn read_component_u32(slice: &[u8], comp_type: u32) -> Result<u32, GltfError> {
    match comp_type {
        COMP_UNSIGNED_BYTE => Ok(slice[0] as u32),
        COMP_UNSIGNED_SHORT => Ok(u16::from_le_bytes([slice[0], slice[1]]) as u32),
        COMP_UNSIGNED_INT => Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])),
        _ => Err(GltfError::InvalidAccessor(format!(
            "index accessor requires integer unsigned componentType, got {comp_type}"
        ))),
    }
}

fn accessor_layout<'a>(
    raw: &RawGltf,
    buffers: &'a [Vec<u8>],
    acc_idx: usize,
) -> Result<(usize, usize, usize, usize, bool, u32, Option<(&'a [u8], usize)>), GltfError> {
    let acc = raw
        .accessors
        .get(acc_idx)
        .ok_or_else(|| GltfError::InvalidAccessor(format!("accessor index {acc_idx} out of bounds")))?;
    let comp_bytes = component_byte_size(acc.component_type)?;
    let n_comp = type_component_count(&acc.acc_type)?;
    let elem_bytes = comp_bytes * n_comp;
    let Some(bv_idx) = acc.buffer_view else {
        return Ok((acc.count, n_comp, comp_bytes, elem_bytes, acc.normalized, acc.component_type, None));
    };
    let bv = raw.buffer_views.get(bv_idx).ok_or_else(|| {
        GltfError::InvalidAccessor(format!("bufferView index {bv_idx} out of bounds"))
    })?;
    let buf = buffers.get(bv.buffer).ok_or_else(|| {
        GltfError::InvalidAccessor(format!("buffer index {} out of bounds", bv.buffer))
    })?;
    let bv_end = bv
        .byte_offset
        .checked_add(bv.byte_length)
        .ok_or_else(|| GltfError::InvalidAccessor("bufferView offset overflow".into()))?;
    if bv_end > buf.len() {
        return Err(GltfError::InvalidAccessor(format!(
            "bufferView {bv_idx} exceeds buffer {} length ({bv_end} > {})",
            bv.buffer,
            buf.len()
        )));
    }
    let stride = match bv.byte_stride {
        Some(0) | None => elem_bytes,
        Some(s) if s < elem_bytes => {
            return Err(GltfError::InvalidAccessor(format!(
                "bufferView {bv_idx} byteStride {s} < element size {elem_bytes}"
            )));
        }
        Some(s) => s,
    };
    let start = bv
        .byte_offset
        .checked_add(acc.byte_offset)
        .ok_or_else(|| GltfError::InvalidAccessor("accessor byteOffset overflow".into()))?;
    if acc.count > 0 {
        let last_off = (acc.count - 1)
            .checked_mul(stride)
            .and_then(|d| start.checked_add(d))
            .and_then(|d| d.checked_add(elem_bytes))
            .ok_or_else(|| GltfError::InvalidAccessor("accessor span overflow".into()))?;
        if last_off > bv_end {
            return Err(GltfError::InvalidAccessor(format!(
                "accessor {acc_idx} exceeds bufferView {bv_idx} bounds ({last_off} > {bv_end})"
            )));
        }
    }
    Ok((
        acc.count,
        n_comp,
        comp_bytes,
        stride,
        acc.normalized,
        acc.component_type,
        Some((&buf[start..bv_end], stride)),
    ))
}

fn read_accessor_vec3(
    raw: &RawGltf,
    buffers: &[Vec<u8>],
    acc_idx: usize,
) -> Result<Vec<[f64; 3]>, GltfError> {
    let (count, n_comp, comp_bytes, _stride, normalized, comp_type, slice_opt) =
        accessor_layout(raw, buffers, acc_idx)?;
    if n_comp != 3 {
        return Err(GltfError::InvalidAccessor(format!(
            "expected VEC3 accessor at {acc_idx}, got {n_comp} components"
        )));
    }
    let Some((data, stride)) = slice_opt else {
        return Ok(vec![[0.0, 0.0, 0.0]; count]);
    };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = i * stride;
        let x = read_component_f64(&data[base..base + comp_bytes], comp_type, normalized)?;
        let y = read_component_f64(
            &data[base + comp_bytes..base + 2 * comp_bytes],
            comp_type,
            normalized,
        )?;
        let z = read_component_f64(
            &data[base + 2 * comp_bytes..base + 3 * comp_bytes],
            comp_type,
            normalized,
        )?;
        out.push([x, y, z]);
    }
    Ok(out)
}

fn read_accessor_vec2(
    raw: &RawGltf,
    buffers: &[Vec<u8>],
    acc_idx: usize,
) -> Result<Vec<[f64; 2]>, GltfError> {
    let (count, n_comp, comp_bytes, _stride, normalized, comp_type, slice_opt) =
        accessor_layout(raw, buffers, acc_idx)?;
    if n_comp != 2 {
        return Err(GltfError::InvalidAccessor(format!(
            "expected VEC2 accessor at {acc_idx}, got {n_comp} components"
        )));
    }
    let Some((data, stride)) = slice_opt else {
        return Ok(vec![[0.0, 0.0]; count]);
    };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = i * stride;
        let u = read_component_f64(&data[base..base + comp_bytes], comp_type, normalized)?;
        let v = read_component_f64(
            &data[base + comp_bytes..base + 2 * comp_bytes],
            comp_type,
            normalized,
        )?;
        out.push([u, v]);
    }
    Ok(out)
}

fn read_accessor_indices(
    raw: &RawGltf,
    buffers: &[Vec<u8>],
    acc_idx: usize,
) -> Result<Vec<u32>, GltfError> {
    let (count, n_comp, comp_bytes, _stride, _normalized, comp_type, slice_opt) =
        accessor_layout(raw, buffers, acc_idx)?;
    if n_comp != 1 {
        return Err(GltfError::InvalidAccessor(format!(
            "expected SCALAR index accessor at {acc_idx}, got {n_comp} components"
        )));
    }
    let Some((data, stride)) = slice_opt else {
        return Ok(vec![0; count]);
    };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let base = i * stride;
        out.push(read_component_u32(&data[base..base + comp_bytes], comp_type)?);
    }
    Ok(out)
}

// ============================================================================
// Core glTF Document Parsing
// ============================================================================

fn parse_gltf_document(
    raw: RawGltf,
    buffers: Vec<Vec<u8>>,
    name: &str,
    opts: &GltfParseOptions,
) -> Result<GltfSceneAsset, GltfError> {
    // 1. Resolve PBR materials
    let mut materials = Vec::with_capacity(raw.materials.len());
    for (idx, rm) in raw.materials.iter().enumerate() {
        let mut mat = GltfMaterial {
            name: rm
                .name
                .clone()
                .unwrap_or_else(|| format!("{name}_mat{idx}")),
            alpha_mode: rm.alpha_mode.unwrap_or(GltfAlphaMode::Opaque),
            alpha_cutoff: rm.alpha_cutoff.unwrap_or(0.5),
            double_sided: rm.double_sided,
            emissive_factor: rm.emissive_factor.unwrap_or([0.0, 0.0, 0.0]),
            normal_texture_index: rm.normal_texture.as_ref().map(|t| t.index),
            ..Default::default()
        };
        if let Some(ref pbr) = rm.pbr_metallic_roughness {
            if let Some(bcf) = pbr.base_color_factor {
                mat.base_color_factor = bcf;
            }
            if let Some(mf) = pbr.metallic_factor {
                mat.metallic_factor = mf;
            }
            if let Some(rf) = pbr.roughness_factor {
                mat.roughness_factor = rf;
            }
            mat.base_color_texture_index = pbr.base_color_texture.as_ref().map(|t| t.index);
            mat.metallic_roughness_texture_index =
                pbr.metallic_roughness_texture.as_ref().map(|t| t.index);
        }
        materials.push(mat);
    }

    // 2. Decode all mesh primitives once in mesh-local space
    let mut local_meshes = Vec::with_capacity(raw.meshes.len());
    for (m_idx, rm) in raw.meshes.iter().enumerate() {
        let mesh_name = rm.name.clone().unwrap_or_else(|| format!("mesh_{m_idx}"));
        let multi = rm.primitives.len() > 1;
        let mut prims = Vec::with_capacity(rm.primitives.len());
        for (p_idx, rp) in rm.primitives.iter().enumerate() {
            let mode = rp.mode.unwrap_or(PRIM_MODE_TRIANGLES);
            if mode != PRIM_MODE_TRIANGLES {
                continue;
            }
            let Some(&pos_acc) = rp.attributes.get("POSITION") else {
                continue;
            };
            let positions = read_accessor_vec3(&raw, &buffers, pos_acc)?;
            let flat_idx = match rp.indices {
                Some(idx_acc) => read_accessor_indices(&raw, &buffers, idx_acc)?,
                None => (0..positions.len() as u32).collect(),
            };
            let n_tri = flat_idx.len() / 3;
            let mut indices = Vec::with_capacity(n_tri);
            let nv = positions.len() as u32;
            for t in 0..n_tri {
                let a = flat_idx[3 * t];
                let b = flat_idx[3 * t + 1];
                let c = flat_idx[3 * t + 2];
                if a >= nv || b >= nv || c >= nv {
                    return Err(GltfError::InvalidAccessor(format!(
                        "mesh '{mesh_name}' triangle {t} index [{a}, {b}, {c}] >= vertex count {nv}"
                    )));
                }
                indices.push([a, b, c]);
            }
            let (normals, has_authored_normals) = match rp.attributes.get("NORMAL") {
                Some(&n_acc) => {
                    let ns = read_accessor_vec3(&raw, &buffers, n_acc)?;
                    if ns.len() != positions.len() {
                        return Err(GltfError::InvalidAccessor(format!(
                            "mesh '{mesh_name}' NORMAL count {} != POSITION count {}",
                            ns.len(),
                            positions.len()
                        )));
                    }
                    (ns, true)
                }
                None => (compute_vertex_normals(&positions, &indices), false),
            };
            let uvs = match rp.attributes.get("TEXCOORD_0") {
                Some(&uv_acc) => {
                    let u = read_accessor_vec2(&raw, &buffers, uv_acc)?;
                    if u.len() != positions.len() {
                        return Err(GltfError::InvalidAccessor(format!(
                            "mesh '{mesh_name}' TEXCOORD_0 count {} != POSITION count {}",
                            u.len(),
                            positions.len()
                        )));
                    }
                    u
                }
                None => Vec::new(),
            };
            let material = match rp.material {
                Some(mi) if mi < materials.len() => materials[mi].clone(),
                Some(mi) => {
                    return Err(GltfError::InvalidScene(format!(
                        "mesh '{mesh_name}' references out-of-bounds material {mi}"
                    )));
                }
                None => GltfMaterial::default(),
            };
            let pname = if multi {
                format!("{mesh_name}_p{p_idx}")
            } else {
                mesh_name.clone()
            };
            prims.push(GltfMeshPrimitive {
                name: pname,
                mesh_name: mesh_name.clone(),
                node_name: String::new(),
                positions,
                normals,
                has_authored_normals,
                uvs,
                indices,
                material_index: rp.material,
                material,
            });
        }
        local_meshes.push(prims);
    }

    // 3. Build scene nodes (synthesizing bare mesh nodes if `nodes` is empty)
    let mut nodes = Vec::new();
    if !raw.nodes.is_empty() {
        nodes.reserve(raw.nodes.len());
        for (idx, rn) in raw.nodes.iter().enumerate() {
            let translation = rn.translation.unwrap_or([0.0, 0.0, 0.0]);
            let rotation_xyzw = rn.rotation.unwrap_or([0.0, 0.0, 0.0, 1.0]);
            let scale = rn.scale.unwrap_or([1.0, 1.0, 1.0]);
            // glTF stores 4x4 matrices in column-major order -> transpose to row-major.
            let matrix = rn.matrix.map(|cm| {
                [
                    [cm[0], cm[4], cm[8], cm[12]],
                    [cm[1], cm[5], cm[9], cm[13]],
                    [cm[2], cm[6], cm[10], cm[14]],
                    [cm[3], cm[7], cm[11], cm[15]],
                ]
            });
            let local_matrix = matrix.unwrap_or_else(|| mat4_from_trs(translation, rotation_xyzw, scale));
            for &ch in &rn.children {
                if ch >= raw.nodes.len() {
                    return Err(GltfError::InvalidScene(format!(
                        "node {idx} child index {ch} out of bounds (nodes={})",
                        raw.nodes.len()
                    )));
                }
            }
            if let Some(mi) = rn.mesh {
                if mi >= local_meshes.len() {
                    return Err(GltfError::InvalidScene(format!(
                        "node {idx} mesh index {mi} out of bounds (meshes={})",
                        local_meshes.len()
                    )));
                }
            }
            nodes.push(GltfNode {
                index: idx,
                name: rn.name.clone().unwrap_or_else(|| format!("node_{idx}")),
                translation,
                rotation_xyzw,
                scale,
                matrix,
                local_matrix,
                world_matrix: EYE4,
                parent: None,
                children: rn.children.clone(),
                mesh_index: rn.mesh,
                primitive_indices: Vec::new(),
            });
        }
        // Populate parent links.
        let child_pairs: Vec<(usize, usize)> = nodes
            .iter()
            .flat_map(|n| n.children.iter().map(move |&ch| (n.index, ch)))
            .collect();
        for (parent_idx, child_idx) in child_pairs {
            nodes[child_idx].parent = Some(parent_idx);
        }
    } else if !local_meshes.is_empty() {
        for (m_idx, prims) in local_meshes.iter().enumerate() {
            let mname = prims
                .first()
                .map(|p| p.mesh_name.clone())
                .unwrap_or_else(|| format!("mesh_{m_idx}"));
            nodes.push(GltfNode {
                index: m_idx,
                name: mname,
                translation: [0.0, 0.0, 0.0],
                rotation_xyzw: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0, 1.0, 1.0],
                matrix: None,
                local_matrix: EYE4,
                world_matrix: EYE4,
                parent: None,
                children: Vec::new(),
                mesh_index: Some(m_idx),
                primitive_indices: Vec::new(),
            });
        }
    }

    // 4. Determine root nodes from active scene or unparented nodes
    let default_scene = if !raw.scenes.is_empty() {
        let s_idx = raw.scene.unwrap_or(0);
        if s_idx >= raw.scenes.len() {
            return Err(GltfError::InvalidScene(format!(
                "default scene index {s_idx} out of bounds (scenes={})",
                raw.scenes.len()
            )));
        }
        Some(s_idx)
    } else {
        None
    };

    let root_nodes = if let Some(s_idx) = default_scene {
        for &rn in &raw.scenes[s_idx].nodes {
            if rn >= nodes.len() {
                return Err(GltfError::InvalidScene(format!(
                    "scene {s_idx} root node index {rn} out of bounds (nodes={})",
                    nodes.len()
                )));
            }
        }
        raw.scenes[s_idx].nodes.clone()
    } else {
        nodes
            .iter()
            .filter(|n| n.parent.is_none())
            .map(|n| n.index)
            .collect()
    };

    // 5. Traverse hierarchy and bake world-space primitives
    let root_xf = if opts.convert_y_up_to_z_up {
        M_YUP_TO_ZUP
    } else {
        EYE4
    };
    let mut primitives = Vec::new();
    let mut visiting = vec![false; nodes.len()];

    fn visit_node(
        node_idx: usize,
        parent_xf: &[[f64; 4]; 4],
        nodes: &mut [GltfNode],
        local_meshes: &[Vec<GltfMeshPrimitive>],
        primitives: &mut Vec<GltfMeshPrimitive>,
        visiting: &mut [bool],
    ) -> Result<(), GltfError> {
        if visiting[node_idx] {
            return Err(GltfError::InvalidScene(format!(
                "cycle detected in glTF node hierarchy at node {node_idx}"
            )));
        }
        visiting[node_idx] = true;

        let local_xf = nodes[node_idx].local_matrix;
        let world_xf = mat4_mul(parent_xf, &local_xf);
        nodes[node_idx].world_matrix = world_xf;

        let node_name = nodes[node_idx].name.clone();
        let mesh_index = nodes[node_idx].mesh_index;
        let children = nodes[node_idx].children.clone();

        if let Some(mi) = mesh_index {
            let lin = mat4_linear3(&world_xf);
            let det = lin.det();
            let norm_mat = if det.abs() > 1e-12 {
                lin.inv().map(Mat3::transpose).unwrap_or(Mat3::IDENTITY)
            } else {
                Mat3::IDENTITY
            };
            let flip_winding = det < 0.0;

            for lp in &local_meshes[mi] {
                let positions: Vec<[f64; 3]> = lp
                    .positions
                    .iter()
                    .map(|&p| mat4_transform_point(&world_xf, p))
                    .collect();
                let indices: Vec<[u32; 3]> = if flip_winding {
                    lp.indices.iter().map(|&[a, b, c]| [a, c, b]).collect()
                } else {
                    lp.indices.clone()
                };
                let normals: Vec<[f64; 3]> = if lp.has_authored_normals {
                    lp.normals
                        .iter()
                        .map(|&n| norm_mat.mul_vec(Vec3(n)).normalized_or(Vec3::EZ).0)
                        .collect()
                } else {
                    compute_vertex_normals(&positions, &indices)
                };
                let p_global_idx = primitives.len();
                primitives.push(GltfMeshPrimitive {
                    name: lp.name.clone(),
                    mesh_name: lp.mesh_name.clone(),
                    node_name: node_name.clone(),
                    positions,
                    normals,
                    has_authored_normals: lp.has_authored_normals,
                    uvs: lp.uvs.clone(),
                    indices,
                    material_index: lp.material_index,
                    material: lp.material.clone(),
                });
                nodes[node_idx].primitive_indices.push(p_global_idx);
            }
        }

        for ch in children {
            visit_node(ch, &world_xf, nodes, local_meshes, primitives, visiting)?;
        }
        visiting[node_idx] = false;
        Ok(())
    }

    for &r_idx in &root_nodes {
        visit_node(
            r_idx,
            &root_xf,
            &mut nodes,
            &local_meshes,
            &mut primitives,
            &mut visiting,
        )?;
    }

    Ok(GltfSceneAsset {
        name: name.to_string(),
        version: raw.asset.version,
        generator: raw.asset.generator,
        y_up_converted: opts.convert_y_up_to_z_up,
        default_scene,
        root_nodes,
        materials,
        nodes,
        primitives,
        local_meshes,
    })
}

fn resolve_buffers(
    raw: &RawGltf,
    bin_chunk: Option<&[u8]>,
    base_dir: Option<&Path>,
) -> Result<Vec<Vec<u8>>, GltfError> {
    let mut buffers = Vec::with_capacity(raw.buffers.len());
    for (i, bdef) in raw.buffers.iter().enumerate() {
        let data = if let Some(ref uri) = bdef.uri {
            decode_uri_bytes(uri, base_dir)?
        } else if i == 0 {
            if let Some(bin) = bin_chunk {
                bin.to_vec()
            } else {
                return Err(GltfError::InvalidAccessor(
                    "buffer 0 has no URI and no GLB BIN chunk is present".into(),
                ));
            }
        } else {
            Vec::new()
        };
        if bdef.byte_length > data.len() {
            return Err(GltfError::InvalidAccessor(format!(
                "buffer {i} declares byteLength {} but only {} bytes available",
                bdef.byte_length,
                data.len()
            )));
        }
        buffers.push(data);
    }
    Ok(buffers)
}

// ============================================================================
// Public Parsers & Loaders
// ============================================================================

/// Parse a glTF 2.0 JSON string (with embedded `data:...;base64,...` buffers) using
/// default options (`convert_y_up_to_z_up = true`).
pub fn parse_gltf_json_str(json: &str) -> Result<GltfSceneAsset, GltfError> {
    parse_gltf_json_str_with_options(json, None, &GltfParseOptions::default())
}

/// Parse a glTF 2.0 JSON string with optional external-buffer base directory and options.
pub fn parse_gltf_json_str_with_options(
    json: &str,
    base_dir: Option<&Path>,
    opts: &GltfParseOptions,
) -> Result<GltfSceneAsset, GltfError> {
    let raw: RawGltf = serde_json::from_str(json)?;
    let buffers = resolve_buffers(&raw, None, base_dir)?;
    parse_gltf_document(raw, buffers, "gltf_asset", opts)
}

/// Parse a binary glTF 2.0 (`.glb`) container from raw bytes using default options
/// (`convert_y_up_to_z_up = true`).
pub fn parse_glb_bytes(bytes: &[u8]) -> Result<GltfSceneAsset, GltfError> {
    parse_glb_bytes_with_options(bytes, None, &GltfParseOptions::default())
}

/// Parse a binary glTF 2.0 (`.glb`) container with optional base directory and options.
pub fn parse_glb_bytes_with_options(
    bytes: &[u8],
    base_dir: Option<&Path>,
    opts: &GltfParseOptions,
) -> Result<GltfSceneAsset, GltfError> {
    if bytes.len() < 12 {
        return Err(GltfError::InvalidGlb(format!(
            "GLB header truncated ({} < 12 bytes)",
            bytes.len()
        )));
    }
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if magic != GLB_MAGIC {
        return Err(GltfError::InvalidGlb(format!(
            "invalid GLB magic 0x{magic:08X} (expected 0x{GLB_MAGIC:08X})"
        )));
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != GLB_VERSION {
        return Err(GltfError::InvalidGlb(format!(
            "unsupported GLB version {version} (expected {GLB_VERSION})"
        )));
    }
    let total_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if total_len < 12 {
        return Err(GltfError::InvalidGlb(format!(
            "invalid GLB declared length {total_len} (< 12 bytes)"
        )));
    }
    if bytes.len() < total_len {
        return Err(GltfError::InvalidGlb(format!(
            "GLB buffer truncated (declared {total_len} bytes, got {} bytes)",
            bytes.len()
        )));
    }

    let mut pos = 12usize;
    let mut json_chunk: Option<&[u8]> = None;
    let mut bin_chunk: Option<&[u8]> = None;

    while pos < total_len {
        if total_len - pos < 8 {
            return Err(GltfError::InvalidGlb(format!(
                "truncated GLB chunk header at offset {pos}"
            )));
        }
        let chunk_len = u32::from_le_bytes([
            bytes[pos],
            bytes[pos + 1],
            bytes[pos + 2],
            bytes[pos + 3],
        ]) as usize;
        let chunk_type = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]);
        pos += 8;
        if chunk_len > total_len - pos {
            return Err(GltfError::InvalidGlb(format!(
                "truncated GLB chunk payload (offset {pos}, declared {chunk_len} bytes, remaining {})",
                total_len - pos
            )));
        }
        let data = &bytes[pos..pos + chunk_len];
        pos += chunk_len;
        if chunk_type == GLB_CHUNK_JSON && json_chunk.is_none() {
            json_chunk = Some(data);
        } else if chunk_type == GLB_CHUNK_BIN && bin_chunk.is_none() {
            bin_chunk = Some(data);
        }
    }

    let json_bytes = json_chunk
        .ok_or_else(|| GltfError::InvalidGlb("GLB container missing JSON chunk".into()))?;
    let raw: RawGltf = serde_json::from_slice(json_bytes)?;
    let buffers = resolve_buffers(&raw, bin_chunk, base_dir)?;
    parse_gltf_document(raw, buffers, "glb_asset", opts)
}

/// Load a `.gltf` or `.glb` file from disk (auto-detecting by extension or magic bytes).
pub fn load_gltf_file(path: impl AsRef<Path>) -> Result<GltfSceneAsset, GltfError> {
    load_gltf_file_with_options(path, &GltfParseOptions::default())
}

/// Load a `.gltf` or `.glb` file from disk with explicit coordinate-conversion options.
pub fn load_gltf_file_with_options(
    path: impl AsRef<Path>,
    opts: &GltfParseOptions,
) -> Result<GltfSceneAsset, GltfError> {
    let p = path.as_ref();
    let stem = p
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("gltf_asset");
    let ext = p
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let raw_bytes = std::fs::read(p)?;
    let is_glb = ext == "glb"
        || (raw_bytes.len() >= 4
            && u32::from_le_bytes([raw_bytes[0], raw_bytes[1], raw_bytes[2], raw_bytes[3]])
                == GLB_MAGIC);

    let mut asset = if is_glb {
        parse_glb_bytes_with_options(&raw_bytes, p.parent(), opts)?
    } else {
        let text = std::str::from_utf8(&raw_bytes)
            .map_err(|e| GltfError::InvalidGlb(format!("invalid UTF-8 in .gltf file: {e}")))?;
        parse_gltf_json_str_with_options(text, p.parent(), opts)?
    };
    asset.name = stem.to_string();
    Ok(asset)
}

// ============================================================================
// Binary .glb Exporter (Round-Trip Verification & Asset Interop)
// ============================================================================

/// Encode a [`GltfSceneAsset`]'s world-space primitives into a valid binary `.glb` buffer.
pub fn encode_glb_bytes(
    asset: &GltfSceneAsset,
    convert_z_up_to_y_up: bool,
) -> Result<Vec<u8>, GltfError> {
    if asset.primitives.is_empty() {
        return Err(GltfError::InvalidScene(
            "encode_glb_bytes requires at least one primitive".into(),
        ));
    }

    let mut bin = Vec::new();
    let mut append_bin = |bytes: &[u8]| -> (usize, usize) {
        let pad = (4 - (bin.len() % 4)) % 4;
        bin.resize(bin.len() + pad, 0u8);
        let off = bin.len();
        bin.extend_from_slice(bytes);
        (off, bytes.len())
    };

    let rot = if convert_z_up_to_y_up {
        M_ZUP_TO_YUP
    } else {
        EYE4
    };
    let rot3 = mat4_linear3(&rot);

    let mut buffer_views = Vec::new();
    let mut accessors = Vec::new();
    let mut meshes_json = Vec::new();
    let mut nodes_json = Vec::new();
    let mut materials_json = Vec::new();

    for (idx, prim) in asset.primitives.iter().enumerate() {
        // POSITION (VEC3 f32)
        let mut pos_bytes = Vec::with_capacity(prim.positions.len() * 12);
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for &p in &prim.positions {
            let pw = mat4_transform_point(&rot, p);
            for k in 0..3 {
                let f = pw[k] as f32;
                lo[k] = lo[k].min(f);
                hi[k] = hi[k].max(f);
                pos_bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
        let (off_p, len_p) = append_bin(&pos_bytes);
        let bv_p = buffer_views.len();
        buffer_views.push(serde_json::json!({
            "buffer": 0, "byteOffset": off_p, "byteLength": len_p, "target": 34962
        }));
        let acc_p = accessors.len();
        let mut acc_pos_obj = serde_json::json!({
            "bufferView": bv_p,
            "componentType": COMP_FLOAT,
            "count": prim.positions.len(),
            "type": "VEC3"
        });
        if !prim.positions.is_empty() {
            acc_pos_obj["min"] = serde_json::json!([lo[0], lo[1], lo[2]]);
            acc_pos_obj["max"] = serde_json::json!([hi[0], hi[1], hi[2]]);
        }
        accessors.push(acc_pos_obj);

        let mut attrs = serde_json::Map::new();
        attrs.insert("POSITION".to_string(), serde_json::json!(acc_p));

        // NORMAL (VEC3 f32)
        if !prim.normals.is_empty() {
            let mut nrm_bytes = Vec::with_capacity(prim.normals.len() * 12);
            for &n in &prim.normals {
                let nw = rot3.mul_vec(Vec3(n)).normalized_or(Vec3::EY);
                for k in 0..3 {
                    nrm_bytes.extend_from_slice(&(nw[k] as f32).to_le_bytes());
                }
            }
            let (off_n, len_n) = append_bin(&nrm_bytes);
            let bv_n = buffer_views.len();
            buffer_views.push(serde_json::json!({
                "buffer": 0, "byteOffset": off_n, "byteLength": len_n, "target": 34962
            }));
            let acc_n = accessors.len();
            accessors.push(serde_json::json!({
                "bufferView": bv_n,
                "componentType": COMP_FLOAT,
                "count": prim.normals.len(),
                "type": "VEC3"
            }));
            attrs.insert("NORMAL".to_string(), serde_json::json!(acc_n));
        }

        // TEXCOORD_0 (VEC2 f32)
        if !prim.uvs.is_empty() {
            let mut uv_bytes = Vec::with_capacity(prim.uvs.len() * 8);
            for &uv in &prim.uvs {
                uv_bytes.extend_from_slice(&(uv[0] as f32).to_le_bytes());
                uv_bytes.extend_from_slice(&(uv[1] as f32).to_le_bytes());
            }
            let (off_u, len_u) = append_bin(&uv_bytes);
            let bv_u = buffer_views.len();
            buffer_views.push(serde_json::json!({
                "buffer": 0, "byteOffset": off_u, "byteLength": len_u, "target": 34962
            }));
            let acc_u = accessors.len();
            accessors.push(serde_json::json!({
                "bufferView": bv_u,
                "componentType": COMP_FLOAT,
                "count": prim.uvs.len(),
                "type": "VEC2"
            }));
            attrs.insert("TEXCOORD_0".to_string(), serde_json::json!(acc_u));
        }

        // INDICES (SCALAR u32)
        let mut ind_bytes = Vec::with_capacity(prim.indices.len() * 12);
        for &[a, b, c] in &prim.indices {
            ind_bytes.extend_from_slice(&a.to_le_bytes());
            ind_bytes.extend_from_slice(&b.to_le_bytes());
            ind_bytes.extend_from_slice(&c.to_le_bytes());
        }
        let (off_i, len_i) = append_bin(&ind_bytes);
        let bv_i = buffer_views.len();
        buffer_views.push(serde_json::json!({
            "buffer": 0, "byteOffset": off_i, "byteLength": len_i, "target": 34963
        }));
        let acc_i = accessors.len();
        accessors.push(serde_json::json!({
            "bufferView": bv_i,
            "componentType": COMP_UNSIGNED_INT,
            "count": prim.indices.len() * 3,
            "type": "SCALAR"
        }));

        let m = &prim.material;
        let mat_i = materials_json.len();
        materials_json.push(serde_json::json!({
            "name": if m.name.is_empty() { format!("{}_mat", prim.name) } else { m.name.clone() },
            "pbrMetallicRoughness": {
                "baseColorFactor": m.base_color_factor,
                "metallicFactor": m.metallic_factor,
                "roughnessFactor": m.roughness_factor,
            },
            "emissiveFactor": m.emissive_factor,
            "doubleSided": m.double_sided,
        }));

        meshes_json.push(serde_json::json!({
            "name": prim.name,
            "primitives": [{
                "attributes": attrs,
                "indices": acc_i,
                "material": mat_i,
                "mode": PRIM_MODE_TRIANGLES,
            }]
        }));
        nodes_json.push(serde_json::json!({
            "name": if prim.node_name.is_empty() { prim.name.clone() } else { prim.node_name.clone() },
            "mesh": idx,
        }));
    }

    let pad_bin = (4 - (bin.len() % 4)) % 4;
    bin.resize(bin.len() + pad_bin, 0u8);

    let root_indices: Vec<usize> = (0..nodes_json.len()).collect();
    let doc = serde_json::json!({
        "asset": { "version": "2.0", "generator": "fg-robots::gltf" },
        "scene": 0,
        "scenes": [{ "nodes": root_indices }],
        "nodes": nodes_json,
        "meshes": meshes_json,
        "materials": materials_json,
        "bufferViews": buffer_views,
        "accessors": accessors,
        "buffers": [{ "byteLength": bin.len() }],
    });
    let mut json_bytes = serde_json::to_vec(&doc)?;
    let pad_json = (4 - (json_bytes.len() % 4)) % 4;
    json_bytes.resize(json_bytes.len() + pad_json, b' ');

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    out.extend_from_slice(&GLB_VERSION.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&GLB_CHUNK_JSON.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&GLB_CHUNK_BIN.to_le_bytes());
    out.extend_from_slice(&bin);
    Ok(out)
}

// ============================================================================
// Conversion to RigidFlexGraph
// ============================================================================

fn compute_aabb_or_sphere_mass(
    verts: &[Vec3],
    opts: &GltfGraphOptions,
) -> (f64, Mat3, Vec3, f64) {
    let min_he = opts.min_half_extent.max(1e-6);
    let min_mass = opts.min_mass.max(1e-9);
    let density = opts.density.max(1e-9);

    let mut lo = verts[0];
    let mut hi = verts[0];
    for &v in &verts[1..] {
        for k in 0..3 {
            if v[k] < lo[k] {
                lo[k] = v[k];
            }
            if v[k] > hi[k] {
                hi[k] = v[k];
            }
        }
    }
    let com = 0.5 * (lo + hi);
    let hx = (0.5 * (hi[0] - lo[0])).max(min_he);
    let hy = (0.5 * (hi[1] - lo[1])).max(min_he);
    let hz = (0.5 * (hi[2] - lo[2])).max(min_he);

    if opts.use_bounding_sphere_mass {
        let mut r2 = 0.0_f64;
        for &v in verts {
            r2 = r2.max((v - com).norm_sq());
        }
        let r = r2.sqrt().max(min_he);
        let vol = (4.0 / 3.0) * PI * r * r * r;
        let mass = (density * vol).max(min_mass);
        let i_sph = (0.4 * mass * r * r).max(1e-7);
        (mass, Mat3::diag([i_sph, i_sph, i_sph]), com, r)
    } else {
        let lx = 2.0 * hx;
        let ly = 2.0 * hy;
        let lz = 2.0 * hz;
        let vol = lx * ly * lz;
        let mass = (density * vol).max(min_mass);
        let ixx = (mass / 12.0 * (ly * ly + lz * lz)).max(1e-7);
        let iyy = (mass / 12.0 * (lx * lx + lz * lz)).max(1e-7);
        let izz = (mass / 12.0 * (lx * lx + ly * ly)).max(1e-7);
        let col_r = (hx * hx + hy * hy + hz * hz).sqrt();
        (mass, Mat3::diag([ixx, iyy, izz]), com, col_r)
    }
}

/// Convert mesh nodes of a [`GltfSceneAsset`] into a validated [`RigidFlexGraph`] with
/// auto-computed AABB or bounding-sphere mass & inertia properties and `TriMesh` colliders.
pub fn gltf_to_rigid_flex_graph(
    asset: &GltfSceneAsset,
    opts: &GltfGraphOptions,
) -> Result<RigidFlexGraph, GltfError> {
    let mut bodies = Vec::new();
    let mut mesh_colliders = Vec::new();

    for node in &asset.nodes {
        if node.primitive_indices.is_empty() {
            continue;
        }
        let Some(mi) = node.mesh_index else {
            continue;
        };
        let Some(local_prims) = asset.local_meshes.get(mi) else {
            continue;
        };
        if local_prims.is_empty() {
            continue;
        }
        let (pos, rot, scale) = decompose_mat4(&node.world_matrix);
        let flip_winding = scale[0] * scale[1] * scale[2] < 0.0;

        let mut all_verts = Vec::new();
        let mut node_meshes: Vec<(String, Vec<Vec3>, Vec<[u32; 3]>)> = Vec::new();
        for lp in local_prims {
            if lp.positions.is_empty() || lp.indices.is_empty() {
                continue;
            }
            let verts: Vec<Vec3> = lp
                .positions
                .iter()
                .map(|&p| Vec3::new(p[0] * scale[0], p[1] * scale[1], p[2] * scale[2]))
                .collect();
            let tris: Vec<[u32; 3]> = if flip_winding {
                lp.indices.iter().map(|&[a, b, c]| [a, c, b]).collect()
            } else {
                lp.indices.clone()
            };
            all_verts.extend_from_slice(&verts);
            node_meshes.push((lp.name.clone(), verts, tris));
        }
        if all_verts.is_empty() {
            continue;
        }

        let (mass, inertia, com_local, collision_radius) =
            compute_aabb_or_sphere_mass(&all_verts, opts);
        let body_id = bodies.len();
        bodies.push(RigidBodySpec {
            id: body_id,
            name: node.name.clone(),
            is_fixed: opts.fixed,
            mass,
            inertia,
            com_local,
            rest_pose: Se3::new(pos, rot),
            collision_radius,
            rayleigh_alpha: 0.05,
            tags: vec!["gltf".to_string()],
        });

        for (pname, vertices, indices) in node_meshes {
            mesh_colliders.push(MeshColliderSpec {
                id: mesh_colliders.len(),
                name: format!("{}_{}", node.name, pname),
                body_id: Some(body_id),
                local_pose: Se3::IDENTITY,
                geometry: ColliderGeometry::TriMesh { vertices, indices },
                material_profile_id: opts.material_profile_id,
                solref_imp: None,
                margin: 0.0,
                collision_group: u32::MAX,
                collision_mask: u32::MAX,
            });
        }
    }

    // Fallback: if scene nodes were skipped or empty, emit one body per world-space primitive.
    if bodies.is_empty() && !asset.primitives.is_empty() {
        for prim in &asset.primitives {
            if prim.positions.is_empty() || prim.indices.is_empty() {
                continue;
            }
            let verts: Vec<Vec3> = prim.positions.iter().map(|&p| Vec3(p)).collect();
            let (mass, inertia, com_local, collision_radius) =
                compute_aabb_or_sphere_mass(&verts, opts);
            let body_id = bodies.len();
            let body_name = if prim.node_name.is_empty() {
                prim.name.clone()
            } else {
                prim.node_name.clone()
            };
            bodies.push(RigidBodySpec {
                id: body_id,
                name: body_name.clone(),
                is_fixed: opts.fixed,
                mass,
                inertia,
                com_local,
                rest_pose: Se3::IDENTITY,
                collision_radius,
                rayleigh_alpha: 0.05,
                tags: vec!["gltf".to_string()],
            });
            mesh_colliders.push(MeshColliderSpec {
                id: mesh_colliders.len(),
                name: format!("{body_name}_{}", prim.name),
                body_id: Some(body_id),
                local_pose: Se3::IDENTITY,
                geometry: ColliderGeometry::TriMesh {
                    vertices: verts,
                    indices: prim.indices.clone(),
                },
                material_profile_id: opts.material_profile_id,
                solref_imp: None,
                margin: 0.0,
                collision_group: u32::MAX,
                collision_mask: u32::MAX,
            });
        }
    }

    let graph = RigidFlexGraph {
        name: opts.name.clone().unwrap_or_else(|| asset.name.clone()),
        bodies,
        mesh_colliders,
        ..Default::default()
    };
    graph.validate()?;
    Ok(graph)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_f32_le(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn pack_u16_le(vals: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn minimal_triangle_and_cube_gltf_json() -> String {
        // Mesh 0: unit triangle in XY plane (non-indexed, no normals -> auto-computed)
        let tri_pos: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let tri_uv: [f32; 6] = [0.0, 0.0, 1.0, 0.0, 0.0, 1.0];

        // Mesh 1: 0.2m cube centered at origin (indexed u16, 8 corners, 12 triangles)
        let h = 0.1_f32;
        let cube_pos: [f32; 24] = [
            -h, -h, -h, h, -h, -h, h, h, -h, -h, h, -h,
            -h, -h, h, h, -h, h, h, h, h, -h, h, h,
        ];
        let cube_idx: [u16; 36] = [
            0, 2, 1, 0, 3, 2, // -Z
            4, 5, 6, 4, 6, 7, // +Z
            0, 1, 5, 0, 5, 4, // -Y
            2, 3, 7, 2, 7, 6, // +Y
            0, 4, 7, 0, 7, 3, // -X
            1, 2, 6, 1, 6, 5, // +X
        ];

        let mut bin = Vec::new();
        let off_tp = bin.len();
        let tp_b = pack_f32_le(&tri_pos);
        bin.extend_from_slice(&tp_b);

        let off_tu = bin.len();
        let tu_b = pack_f32_le(&tri_uv);
        bin.extend_from_slice(&tu_b);

        let off_cp = bin.len();
        let cp_b = pack_f32_le(&cube_pos);
        bin.extend_from_slice(&cp_b);

        let off_ci = bin.len();
        let ci_b = pack_u16_le(&cube_idx);
        bin.extend_from_slice(&ci_b);

        let uri = format!(
            "data:application/octet-stream;base64,{}",
            encode_base64(&bin)
        );
        let doc = serde_json::json!({
            "asset": { "version": "2.0", "generator": "fg-robots-test" },
            "scene": 0,
            "scenes": [{ "nodes": [0, 1] }],
            "nodes": [
                {
                    "name": "tri_node",
                    "mesh": 0,
                    "translation": [0.5, 0.0, 0.0]
                },
                {
                    "name": "cube_node",
                    "mesh": 1,
                    "translation": [0.0, 1.0, 2.0],
                    "scale": [1.0, 2.0, 0.5]
                }
            ],
            "materials": [{
                "name": "red_metal",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.85, 0.15, 0.1, 1.0],
                    "metallicFactor": 0.9,
                    "roughnessFactor": 0.25
                },
                "doubleSided": true
            }],
            "meshes": [
                {
                    "name": "triangle",
                    "primitives": [{
                        "attributes": { "POSITION": 0, "TEXCOORD_0": 1 },
                        "material": 0
                    }]
                },
                {
                    "name": "cube",
                    "primitives": [{
                        "attributes": { "POSITION": 2 },
                        "indices": 3,
                        "material": 0
                    }]
                }
            ],
            "bufferViews": [
                { "buffer": 0, "byteOffset": off_tp, "byteLength": tp_b.len() },
                { "buffer": 0, "byteOffset": off_tu, "byteLength": tu_b.len() },
                { "buffer": 0, "byteOffset": off_cp, "byteLength": cp_b.len() },
                { "buffer": 0, "byteOffset": off_ci, "byteLength": ci_b.len() }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2" },
                { "bufferView": 2, "componentType": 5126, "count": 8, "type": "VEC3" },
                { "bufferView": 3, "componentType": 5123, "count": 36, "type": "SCALAR" }
            ],
            "buffers": [{ "uri": uri, "byteLength": bin.len() }]
        });
        doc.to_string()
    }

    #[test]
    fn parses_embedded_base64_triangle_and_cube_gltf() {
        let json = minimal_triangle_and_cube_gltf_json();
        let asset = parse_gltf_json_str(&json).expect("valid embedded glTF");

        assert_eq!(asset.version, "2.0");
        assert!(asset.y_up_converted);
        assert_eq!(asset.nodes.len(), 2);
        assert_eq!(asset.materials.len(), 1);
        assert_eq!(asset.primitives.len(), 2);
        assert_eq!(asset.num_triangles(), 1 + 12);
        assert_eq!(asset.num_vertices(), 3 + 8);

        let mat = &asset.materials[0];
        assert_eq!(mat.name, "red_metal");
        assert!((mat.base_color_factor[0] - 0.85).abs() < 1e-12);
        assert!((mat.metallic_factor - 0.9).abs() < 1e-12);
        assert!((mat.roughness_factor - 0.25).abs() < 1e-12);
        assert!(mat.double_sided);

        // Y-up -> Z-up rotates (0, 0, 1) normal of XY triangle to (0, -1, 0)
        let tri = &asset.primitives[0];
        assert!(!tri.has_authored_normals);
        assert_eq!(tri.uvs.len(), 3);
        assert!((tri.normals[0][0]).abs() < 1e-12);
        assert!((tri.normals[0][1] + 1.0).abs() < 1e-12);
        assert!((tri.normals[0][2]).abs() < 1e-12);

        // Verify gltf_to_rigid_flex_graph AABB & sphere mass properties
        let graph = gltf_to_rigid_flex_graph(
            &asset,
            &GltfGraphOptions {
                density: 1000.0,
                use_bounding_sphere_mass: false,
                ..Default::default()
            },
        )
        .expect("valid graph");
        assert_eq!(graph.bodies.len(), 2);
        assert_eq!(graph.mesh_colliders.len(), 2);

        // Cube scaled [1, 2, 0.5] -> sides [0.2, 0.4, 0.1] m -> vol = 0.008 m^3 -> mass = 8.0 kg
        let cube_body = &graph.bodies[1];
        assert_eq!(cube_body.name, "cube_node");
        assert!((cube_body.mass - 8.0).abs() < 1e-5);
        // glTF (0, 1, 2) under Rx(+90 deg) -> (0, -2, 1)
        assert!((cube_body.rest_pose.pos.x()).abs() < 1e-9);
        assert!((cube_body.rest_pose.pos.y() + 2.0).abs() < 1e-9);
        assert!((cube_body.rest_pose.pos.z() - 1.0).abs() < 1e-9);
        // Check analytical box inertia: Ixx = m/12*(0.4^2 + 0.1^2)
        let expected_ixx = 8.0 / 12.0 * (0.4_f64 * 0.4 + 0.1 * 0.1);
        assert!((cube_body.inertia.0[0][0] - expected_ixx).abs() < 1e-6);

        // Sphere mass mode check
        let sph_graph = gltf_to_rigid_flex_graph(
            &asset,
            &GltfGraphOptions {
                density: 1000.0,
                use_bounding_sphere_mass: true,
                ..Default::default()
            },
        )
        .expect("valid sphere mass graph");
        let r = (0.1_f64 * 0.1 + 0.2 * 0.2 + 0.05 * 0.05).sqrt();
        let expected_m_sph = 1000.0 * (4.0 / 3.0) * PI * r.powi(3);
        assert!((sph_graph.bodies[1].mass - expected_m_sph).abs() < 1e-4);
    }

    #[test]
    fn glb_binary_container_round_trip() {
        let json = minimal_triangle_and_cube_gltf_json();
        let orig = parse_gltf_json_str(&json).expect("parse gltf");
        let glb = encode_glb_bytes(&orig, true).expect("encode glb");

        assert_eq!(u32::from_le_bytes([glb[0], glb[1], glb[2], glb[3]]), GLB_MAGIC);
        assert_eq!(u32::from_le_bytes([glb[4], glb[5], glb[6], glb[7]]), GLB_VERSION);

        let rt = parse_glb_bytes(&glb).expect("decode glb");
        assert_eq!(rt.primitives.len(), orig.primitives.len());
        assert_eq!(rt.num_triangles(), orig.num_triangles());
        for (p0, p1) in orig.primitives.iter().zip(rt.primitives.iter()) {
            assert_eq!(p0.positions.len(), p1.positions.len());
            assert_eq!(p0.indices, p1.indices);
            for (v0, v1) in p0.positions.iter().zip(p1.positions.iter()) {
                for k in 0..3 {
                    assert!((v0[k] - v1[k]).abs() < 1e-6);
                }
            }
            for (n0, n1) in p0.normals.iter().zip(p1.normals.iter()) {
                for k in 0..3 {
                    assert!((n0[k] - n1[k]).abs() < 1e-6);
                }
            }
            for k in 0..4 {
                assert!((p0.material.base_color_factor[k] - p1.material.base_color_factor[k]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn glb_rejects_invalid_magic_version_and_truncated_chunks() {
        // Too short header
        assert!(matches!(parse_glb_bytes(&[0u8; 8]), Err(GltfError::InvalidGlb(_))));

        // Invalid magic
        let mut bad_magic = vec![0u8; 12];
        bad_magic[0..4].copy_from_slice(&0xDEADBEEFu32.to_le_bytes());
        bad_magic[4..8].copy_from_slice(&GLB_VERSION.to_le_bytes());
        bad_magic[8..12].copy_from_slice(&12u32.to_le_bytes());
        assert!(matches!(parse_glb_bytes(&bad_magic), Err(GltfError::InvalidGlb(_))));

        // Invalid version
        let mut bad_ver = vec![0u8; 12];
        bad_ver[0..4].copy_from_slice(&GLB_MAGIC.to_le_bytes());
        bad_ver[4..8].copy_from_slice(&1u32.to_le_bytes());
        bad_ver[8..12].copy_from_slice(&12u32.to_le_bytes());
        assert!(matches!(parse_glb_bytes(&bad_ver), Err(GltfError::InvalidGlb(_))));

        // Truncated chunk payload
        let mut trunc_chunk = Vec::new();
        trunc_chunk.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        trunc_chunk.extend_from_slice(&GLB_VERSION.to_le_bytes());
        trunc_chunk.extend_from_slice(&28u32.to_le_bytes()); // header(12) + ch_hdr(8) + 8 payload
        trunc_chunk.extend_from_slice(&100u32.to_le_bytes()); // claims 100 bytes
        trunc_chunk.extend_from_slice(&GLB_CHUNK_JSON.to_le_bytes());
        trunc_chunk.extend_from_slice(b"{}      ");
        assert!(matches!(parse_glb_bytes(&trunc_chunk), Err(GltfError::InvalidGlb(_))));

        // Missing JSON chunk
        let mut no_json = Vec::new();
        no_json.extend_from_slice(&GLB_MAGIC.to_le_bytes());
        no_json.extend_from_slice(&GLB_VERSION.to_le_bytes());
        no_json.extend_from_slice(&24u32.to_le_bytes());
        no_json.extend_from_slice(&4u32.to_le_bytes());
        no_json.extend_from_slice(&GLB_CHUNK_BIN.to_le_bytes());
        no_json.extend_from_slice(&[0u8; 4]);
        assert!(matches!(parse_glb_bytes(&no_json), Err(GltfError::InvalidGlb(_))));
    }

    #[test]
    fn interleaved_byte_stride_and_matrix_node_supported() {
        // Interleaved stride = 24 bytes: [pos f32x3, pad u8x4, uv f32x2]
        let mut bin = Vec::new();
        let verts = [
            ([0.0f32, 0.0, 0.0], [0.0f32, 0.0]),
            ([1.0f32, 0.0, 0.0], [1.0f32, 0.0]),
            ([0.0f32, 1.0, 0.0], [0.0f32, 1.0]),
        ];
        for (p, uv) in verts {
            for c in p {
                bin.extend_from_slice(&c.to_le_bytes());
            }
            bin.extend_from_slice(&[1, 2, 3, 4]);
            for c in uv {
                bin.extend_from_slice(&c.to_le_bytes());
            }
        }
        let uri = format!("data:application/octet-stream;base64,{}", encode_base64(&bin));
        // Column-major translation matrix (3, 4, 5)
        let doc = serde_json::json!({
            "asset": { "version": "2.0" },
            "nodes": [{
                "name": "mat_node",
                "mesh": 0,
                "matrix": [1,0,0,0, 0,1,0,0, 0,0,1,0, 3,4,5,1]
            }],
            "meshes": [{
                "name": "interleaved_tri",
                "primitives": [{ "attributes": { "POSITION": 0, "TEXCOORD_0": 1 } }]
            }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": bin.len(), "byteStride": 24 }
            ],
            "accessors": [
                { "bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 0, "byteOffset": 16, "componentType": 5126, "count": 3, "type": "VEC2" }
            ],
            "buffers": [{ "uri": uri, "byteLength": bin.len() }]
        });
        let opts = GltfParseOptions {
            convert_y_up_to_z_up: false,
        };
        let asset = parse_gltf_json_str_with_options(&doc.to_string(), None, &opts)
            .expect("parse interleaved glTF");
        let p = &asset.primitives[0];
        assert!((p.positions[1][0] - 4.0).abs() < 1e-6);
        assert!((p.positions[1][1] - 4.0).abs() < 1e-6);
        assert!((p.positions[1][2] - 5.0).abs() < 1e-6);
        assert!((p.uvs[2][1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn resolves_external_buffer_relative_path() {
        let dir = std::env::temp_dir().join(format!("fg_gltf_ext_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let bin_path = dir.join("tri.bin");
        let gltf_path = dir.join("tri.gltf");
        let pos_bytes = pack_f32_le(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        std::fs::write(&bin_path, &pos_bytes).expect("write bin");
        let doc = serde_json::json!({
            "asset": { "version": "2.0" },
            "meshes": [{ "name": "ext_tri", "primitives": [{ "attributes": { "POSITION": 0 } }] }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": pos_bytes.len() }],
            "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }],
            "buffers": [{ "uri": "tri.bin", "byteLength": pos_bytes.len() }]
        });
        std::fs::write(&gltf_path, doc.to_string()).expect("write gltf");

        let asset = load_gltf_file(&gltf_path).expect("load external buffer glTF");
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(asset.name, "tri");
        assert_eq!(asset.num_triangles(), 1);
    }
}
