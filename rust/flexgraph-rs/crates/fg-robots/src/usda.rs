//! Pure-Rust OpenUSD ASCII (`.usda`) tokenizer, stage/prim parser, material & joint
//! extractor, and `RigidFlexGraph` converter.
//!
//! Zero Omniverse/`pxr`, zero Python, zero extra crate dependencies (uses only `std`,
//! `serde`, `thiserror`, `fg-math`, and `fg-ir`).
//!
//! Mirrors the conventions of `flexgraph/assets_zoo/usd_importer.py`:
//! - Parses `#usda 1.0` headers, stage metadata (`upAxis`, `metersPerUnit`, `defaultPrim`),
//!   nested `def`/`over`/`class` prim blocks, `apiSchemas`, `rel` relationships,
//!   `timeSamples`, `customData` dicts, `prepend`/`append`/`add`/`delete`/`reorder`
//!   list-op modifiers, and gracefully skips `variantSet` blocks.
//! - Evaluates full `xformOpOrder` transform stacks (`xformOp:translate`,
//!   `xformOp:orient` `[w,x,y,z]`, `xformOp:rotateX/Y/Z`,
//!   `xformOp:rotateXYZ/XZY/YXZ/YZX/ZXY/ZYX` in degrees, `xformOp:scale`,
//!   row-vector `xformOp:transform`, `!invert!`, `metersPerUnit`, and `upAxis` Y→Z).
//! - Extracts `UsdMaterial` (`Material` + `UsdPreviewSurface` + `PhysicsMaterialAPI`),
//!   `UsdMeshData` (with polygon fan triangulation, normals, UVs, and material binding),
//!   and `UsdJointSpec` (`Revolute`, `Prismatic`, `Spherical`, `Fixed`, `Distance`).
//! - Gracefully rejects binary OpenUSD Crate (`.usdc`, magic `PXR-USDC`) and ZIP-packaged
//!   `.usdz` archives with a descriptive error.

use fg_ir::{
    ColliderGeometry, IrError, JointEdgeSpec, JointType, MeshColliderSpec, RigidBodySpec,
    RigidFlexGraph,
};
use fg_math::{Mat3, Quat, Se3, Vec3};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::f64::consts::PI;
use std::path::Path;
use thiserror::Error;

/// Binary OpenUSD Crate (`.usdc`) magic header bytes.
pub const USDC_MAGIC: &[u8; 8] = b"PXR-USDC";
/// ZIP local file header magic used by `.usdz` archives.
const USDZ_ZIP_MAGIC: &[u8; 4] = b"PK\x03\x04";

const EYE4: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// Errors returned by OpenUSD ASCII (`.usda`) parsing or graph conversion.
#[derive(Debug, Error)]
pub enum UsdaError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("IR validation error: {0}")]
    Ir(#[from] IrError),
    #[error("binary USD format unsupported: {0}")]
    BinaryUnsupported(String),
    #[error("USDA syntax error at byte {offset}: {message}")]
    Syntax { offset: usize, message: String },
    #[error("invalid USD scene: {0}")]
    InvalidScene(String),
}

/// Typed value AST produced by the `.usda` parser.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum UsdValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Ident(String),
    Asset(String),
    Path(String),
    None,
    Tuple(Vec<UsdValue>),
    List(Vec<UsdValue>),
    Dict(BTreeMap<String, UsdValue>),
}

impl UsdValue {
    /// Extract numeric value as `f64`.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(v) => Some(*v),
            Self::Int(v) => Some(*v as f64),
            _ => None,
        }
    }

    /// Extract integer value as `i64`.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            _ => None,
        }
    }

    /// Extract boolean value.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }

    /// Extract text slice from string, identifier, asset reference, or Sdf path.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) | Self::Ident(s) | Self::Asset(s) | Self::Path(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Extract first string target from a single value or list/tuple of values.
    pub fn first_path_or_string(&self) -> Option<String> {
        match self {
            Self::Path(s) | Self::String(s) | Self::Asset(s) | Self::Ident(s) => Some(s.clone()),
            Self::List(items) | Self::Tuple(items) => {
                items.first().and_then(Self::first_path_or_string)
            }
            _ => None,
        }
    }

    /// Extract a vector of strings (used for `apiSchemas`, `xformOpOrder`, etc.).
    pub fn as_string_list(&self) -> Vec<String> {
        match self {
            Self::String(s) | Self::Ident(s) | Self::Asset(s) | Self::Path(s) => vec![s.clone()],
            Self::List(items) | Self::Tuple(items) => items
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect(),
            _ => Vec::new(),
        }
    }

    /// Extract a 3-element float vector.
    pub fn as_vec3(&self) -> Option<[f64; 3]> {
        let items = match self {
            Self::Tuple(v) | Self::List(v) if v.len() == 3 => v,
            _ => return None,
        };
        Some([items[0].as_f64()?, items[1].as_f64()?, items[2].as_f64()?])
    }

    /// Extract a 4-element float vector (e.g. USD `wxyz` quaternion).
    pub fn as_vec4(&self) -> Option<[f64; 4]> {
        let items = match self {
            Self::Tuple(v) | Self::List(v) if v.len() == 4 => v,
            _ => return None,
        };
        Some([
            items[0].as_f64()?,
            items[1].as_f64()?,
            items[2].as_f64()?,
            items[3].as_f64()?,
        ])
    }

    /// Extract a 4x4 matrix stored in row-major order (supports nested 4x4 tuples or flat 16 values).
    pub fn as_mat4(&self) -> Option<[[f64; 4]; 4]> {
        let items = match self {
            Self::Tuple(v) | Self::List(v) => v,
            _ => return None,
        };
        if items.len() == 4 {
            let mut out = [[0.0; 4]; 4];
            for r in 0..4 {
                out[r] = items[r].as_vec4()?;
            }
            return Some(out);
        }
        if items.len() == 16 {
            let mut out = [[0.0; 4]; 4];
            for r in 0..4 {
                for c in 0..4 {
                    out[r][c] = items[4 * r + c].as_f64()?;
                }
            }
            return Some(out);
        }
        None
    }

    /// Extract a flat list of `f64` values.
    pub fn as_f64_list(&self) -> Option<Vec<f64>> {
        let items = match self {
            Self::List(v) | Self::Tuple(v) => v,
            _ => return None,
        };
        items.iter().map(Self::as_f64).collect()
    }

    /// Extract a flat list of `i64` values.
    pub fn as_i64_list(&self) -> Option<Vec<i64>> {
        let items = match self {
            Self::List(v) | Self::Tuple(v) => v,
            _ => return None,
        };
        items.iter().map(Self::as_i64).collect()
    }

    /// Extract a list of 3D vectors (`point3f[]`, `normal3f[]`).
    pub fn as_vec3_list(&self) -> Option<Vec<[f64; 3]>> {
        let items = match self {
            Self::List(v) | Self::Tuple(v) => v,
            _ => return None,
        };
        if items.is_empty() {
            return Some(Vec::new());
        }
        if matches!(items[0], Self::Tuple(_) | Self::List(_)) {
            return items.iter().map(Self::as_vec3).collect();
        }
        if items.len() % 3 != 0 {
            return None;
        }
        let mut out = Vec::with_capacity(items.len() / 3);
        for chunk in items.chunks_exact(3) {
            out.push([chunk[0].as_f64()?, chunk[1].as_f64()?, chunk[2].as_f64()?]);
        }
        Some(out)
    }

    /// Extract a list of 2D vectors (`texCoord2f[]`).
    pub fn as_vec2_list(&self) -> Option<Vec<[f64; 2]>> {
        let items = match self {
            Self::List(v) | Self::Tuple(v) => v,
            _ => return None,
        };
        if items.is_empty() {
            return Some(Vec::new());
        }
        if matches!(items[0], Self::Tuple(_) | Self::List(_)) {
            let mut out = Vec::with_capacity(items.len());
            for it in items {
                let pair = match it {
                    Self::Tuple(p) | Self::List(p) if p.len() == 2 => p,
                    _ => return None,
                };
                out.push([pair[0].as_f64()?, pair[1].as_f64()?]);
            }
            return Some(out);
        }
        if items.len() % 2 != 0 {
            return None;
        }
        let mut out = Vec::with_capacity(items.len() / 2);
        for chunk in items.chunks_exact(2) {
            out.push([chunk[0].as_f64()?, chunk[1].as_f64()?]);
        }
        Some(out)
    }
}

/// Supported geometric / transform prim kinds extracted from OpenUSD.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UsdShapeKind {
    Sphere,
    Cube,
    Cylinder,
    Capsule,
    Mesh,
    Xform,
}

/// Single parsed OpenUSD prim node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UsdPrim {
    /// Prim specifier: `"def"`, `"over"`, or `"class"`.
    pub specifier: String,
    /// Prim schema type (e.g. `"Xform"`, `"Mesh"`, `"PhysicsRevoluteJoint"`).
    pub type_name: String,
    pub name: String,
    /// Full hierarchical Sdf path (e.g. `"/World/Robot/Link1"`).
    pub path: String,
    pub metadata: BTreeMap<String, UsdValue>,
    pub properties: BTreeMap<String, UsdValue>,
    pub prop_metadata: BTreeMap<String, BTreeMap<String, UsdValue>>,
    pub children: Vec<UsdPrim>,
}

impl UsdPrim {
    /// Map this prim's `type_name` to a [`UsdShapeKind`], if it is a geometry or xform prim.
    pub fn shape_kind(&self) -> Option<UsdShapeKind> {
        match self.type_name.as_str() {
            "Sphere" => Some(UsdShapeKind::Sphere),
            "Cube" => Some(UsdShapeKind::Cube),
            "Cylinder" => Some(UsdShapeKind::Cylinder),
            "Capsule" => Some(UsdShapeKind::Capsule),
            "Mesh" => Some(UsdShapeKind::Mesh),
            "Xform" => Some(UsdShapeKind::Xform),
            _ => None,
        }
    }

    /// Return all applied API schema names from `apiSchemas` metadata.
    pub fn api_schemas(&self) -> Vec<String> {
        self.metadata
            .get("apiSchemas")
            .map(UsdValue::as_string_list)
            .unwrap_or_default()
    }

    /// Return `true` if any of `names` (or multi-apply prefix `"Name:instance"`) is applied.
    pub fn has_api(&self, names: &[&str]) -> bool {
        let schemas = self.api_schemas();
        for &target in names {
            for s in &schemas {
                if s == target
                    || s.strip_prefix(target)
                        .map(|rest| rest.starts_with(':'))
                        .unwrap_or(false)
                {
                    return true;
                }
            }
        }
        false
    }

    /// Return the first matching property among `names`.
    pub fn get_prop(&self, names: &[&str]) -> Option<&UsdValue> {
        for &n in names {
            if let Some(v) = self.properties.get(n) {
                return Some(v);
            }
        }
        None
    }

    /// Preorder traversal of this prim and all descendants.
    pub fn walk(&self) -> Vec<&UsdPrim> {
        let mut out = Vec::new();
        self.collect_preorder(&mut out);
        out
    }

    fn collect_preorder<'a>(&'a self, out: &mut Vec<&'a UsdPrim>) {
        out.push(self);
        for ch in &self.children {
            ch.collect_preorder(out);
        }
    }
}

/// Raw parsed OpenUSD ASCII stage AST.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UsdStage {
    pub metadata: BTreeMap<String, UsdValue>,
    pub root_prims: Vec<UsdPrim>,
}

impl UsdStage {
    /// Stage `upAxis` metadata (`"Z"` default when unspecified).
    pub fn up_axis(&self) -> String {
        self.metadata
            .get("upAxis")
            .and_then(UsdValue::as_str)
            .map(|s| s.to_ascii_uppercase())
            .unwrap_or_else(|| "Z".to_string())
    }

    /// Stage `metersPerUnit` metadata (`1.0` default when unspecified).
    pub fn meters_per_unit(&self) -> f64 {
        self.metadata
            .get("metersPerUnit")
            .and_then(UsdValue::as_f64)
            .unwrap_or(1.0)
    }

    /// Stage `defaultPrim` metadata.
    pub fn default_prim(&self) -> String {
        self.metadata
            .get("defaultPrim")
            .and_then(UsdValue::as_str)
            .unwrap_or("")
            .to_string()
    }

    /// Preorder list of all prims in the stage.
    pub fn all_prims(&self) -> Vec<&UsdPrim> {
        let mut out = Vec::new();
        for r in &self.root_prims {
            out.extend(r.walk());
        }
        out
    }

    /// Lookup a prim by full Sdf path.
    pub fn get_prim(&self, path: &str) -> Option<&UsdPrim> {
        self.all_prims().into_iter().find(|p| p.path == path)
    }
}

/// PBR & physics material extracted from `Material` + `UsdPreviewSurface`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UsdMaterial {
    pub name: String,
    pub path: String,
    pub diffuse_color: [f64; 3],
    pub metallic: f64,
    pub roughness: f64,
    pub opacity: f64,
    pub static_friction: f64,
    pub dynamic_friction: f64,
    pub restitution: f64,
}

impl Default for UsdMaterial {
    fn default() -> Self {
        Self {
            name: String::new(),
            path: String::new(),
            diffuse_color: [0.7, 0.7, 0.7],
            metallic: 0.0,
            roughness: 0.5,
            opacity: 1.0,
            static_friction: 0.8,
            dynamic_friction: 0.8,
            restitution: 0.0,
        }
    }
}

/// Physics joint type extracted from `UsdPhysics*Joint` prims.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UsdJointKind {
    Revolute,
    Prismatic,
    Spherical,
    Fixed,
    Distance,
}

/// Parsed OpenUSD physics joint specification.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UsdJointSpec {
    pub name: String,
    pub path: String,
    pub kind: UsdJointKind,
    pub body0_path: Option<String>,
    pub body1_path: Option<String>,
    /// Joint axis token (`"X"`, `"Y"`, or `"Z"`).
    pub axis: String,
    /// Local anchor on `body0` in meters (scaled by `metersPerUnit`).
    pub local_pos0: [f64; 3],
    /// Local anchor on `body1` in meters (scaled by `metersPerUnit`).
    pub local_pos1: [f64; 3],
    /// Joint frame rotation relative to `body0` in USD `[w, x, y, z]` layout.
    pub local_rot0_wxyz: [f64; 4],
    /// Joint frame rotation relative to `body1` in USD `[w, x, y, z]` layout.
    pub local_rot1_wxyz: [f64; 4],
    /// Lower joint limit (radians for `Revolute`, meters for `Prismatic`/`Distance`).
    pub lower_limit: Option<f64>,
    /// Upper joint limit (radians for `Revolute`, meters for `Prismatic`/`Distance`).
    pub upper_limit: Option<f64>,
    pub stiffness: f64,
    pub damping: f64,
    pub max_force: f64,
    /// Target joint position (radians for `Revolute`, meters for `Prismatic`).
    pub target_position: f64,
    /// Minimum distance for `Distance` joints (meters).
    pub min_distance: Option<f64>,
    /// Maximum distance for `Distance` joints (meters).
    pub max_distance: Option<f64>,
    pub actuated: bool,
}

/// Triangulated OpenUSD `Mesh` geometry extracted from a stage.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UsdMeshData {
    pub name: String,
    pub path: String,
    pub vertices: Vec<[f64; 3]>,
    pub indices: Vec<[u32; 3]>,
    pub normals: Vec<[f64; 3]>,
    pub uvs: Vec<[f64; 2]>,
    pub material_path: String,
    pub is_collider: bool,
}

/// Complete parsed OpenUSD ASCII scene asset.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UsdSceneAsset {
    pub name: String,
    pub up_axis: String,
    pub meters_per_unit: f64,
    pub default_prim: String,
    pub gravity: [f64; 3],
    pub metadata: BTreeMap<String, UsdValue>,
    pub root_prims: Vec<UsdPrim>,
    /// Resolved world-space 4x4 column-vector row-major transform keyed by prim path.
    pub world_transforms: BTreeMap<String, [[f64; 4]; 4]>,
    /// Extracted PBR & physics materials keyed by prim path.
    pub materials: BTreeMap<String, UsdMaterial>,
    pub joints: Vec<UsdJointSpec>,
    /// World-space triangulated meshes present in the stage.
    pub meshes: Vec<UsdMeshData>,
}

impl UsdSceneAsset {
    /// Preorder list of all prims in this scene asset.
    pub fn all_prims(&self) -> Vec<&UsdPrim> {
        let mut out = Vec::new();
        for r in &self.root_prims {
            out.extend(r.walk());
        }
        out
    }

    /// Lookup a prim by full Sdf path.
    pub fn get_prim(&self, path: &str) -> Option<&UsdPrim> {
        self.all_prims().into_iter().find(|p| p.path == path)
    }
}

/// Options controlling conversion from [`UsdSceneAsset`] to [`RigidFlexGraph`].
#[derive(Clone, Debug, PartialEq)]
pub struct UsdaGraphOptions {
    /// Optional override for the kinematic root body's `is_fixed` flag.
    pub fixed_base: Option<bool>,
    pub default_kp: f64,
    pub default_kd: f64,
    pub default_density: f64,
    pub min_mass: f64,
    pub default_pos_stiffness: f64,
    pub default_pos_damping: f64,
    pub default_align_stiffness: f64,
    pub default_align_damping: f64,
    pub default_rot_stiffness: f64,
}

impl Default for UsdaGraphOptions {
    fn default() -> Self {
        Self {
            fixed_base: None,
            default_kp: 25.0,
            default_kd: 0.5,
            default_density: 1000.0,
            min_mass: 1e-4,
            default_pos_stiffness: 10_000.0,
            default_pos_damping: 10.0,
            default_align_stiffness: 20.0,
            default_align_damping: 0.1,
            default_rot_stiffness: 200.0,
        }
    }
}

// ============================================================================
// Binary Format Detection
// ============================================================================

fn check_not_binary_usd(bytes: &[u8], hint: &str) -> Result<(), UsdaError> {
    if bytes.starts_with(USDC_MAGIC) {
        return Err(UsdaError::BinaryUnsupported(format!(
            "{hint}: detected binary OpenUSD Crate magic 'PXR-USDC' (.usdc); convert to ASCII .usda via `usdcat` first"
        )));
    }
    if bytes.starts_with(USDZ_ZIP_MAGIC) {
        return Err(UsdaError::BinaryUnsupported(format!(
            "{hint}: detected ZIP archive magic (.usdz); extract and convert inner crate to ASCII .usda first"
        )));
    }
    Ok(())
}

// ============================================================================
// Pure-Rust USDA Lexer & Recursive-Descent Parser
// ============================================================================

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum TokKind {
    TripleStr,
    Str,
    Asset,
    Path,
    Number,
    Ident,
    Punct,
}

#[derive(Clone, Debug)]
struct Tok {
    kind: TokKind,
    val: String,
    pos: usize,
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_' || b == b'!'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b':' | b'.' | b'!' | b'-')
}

fn try_scan_number(bytes: &[u8], start: usize) -> Option<usize> {
    let n = bytes.len();
    let mut i = start;
    if i < n && (bytes[i] == b'+' || bytes[i] == b'-') {
        i += 1;
    }
    let digits_start = i;
    while i < n && bytes[i].is_ascii_digit() {
        i += 1;
    }
    let has_int = i > digits_start;
    let mut has_frac = false;
    if i < n && bytes[i] == b'.' {
        i += 1;
        let frac_start = i;
        while i < n && bytes[i].is_ascii_digit() {
            i += 1;
        }
        has_frac = i > frac_start;
    }
    if !has_int && !has_frac {
        return None;
    }
    if i < n && (bytes[i] == b'e' || bytes[i] == b'E') {
        let e_pos = i;
        i += 1;
        if i < n && (bytes[i] == b'+' || bytes[i] == b'-') {
            i += 1;
        }
        let exp_start = i;
        while i < n && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i == exp_start {
            i = e_pos;
        }
    }
    Some(i)
}

fn unescape_usd_str(inner: &str) -> String {
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some('\'') => out.push('\''),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn tokenize_usda(text: &str) -> Result<Vec<Tok>, UsdaError> {
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut pos = 0usize;
    let mut tokens = Vec::new();

    while pos < n {
        let b = bytes[pos];
        // Whitespace
        if b.is_ascii_whitespace() {
            pos += 1;
            continue;
        }
        // Line comment (`#...`, including `#usda 1.0`)
        if b == b'#' {
            while pos < n && bytes[pos] != b'\n' {
                pos += 1;
            }
            continue;
        }
        // Triple-quoted strings
        if (bytes[pos..].starts_with(b"\"\"\"") || bytes[pos..].starts_with(b"'''")) && pos + 3 <= n
        {
            let delim = &bytes[pos..pos + 3];
            let start = pos;
            pos += 3;
            let content_start = pos;
            let mut found = false;
            while pos + 3 <= n {
                if bytes[pos] == b'\\' && pos + 1 < n {
                    pos += 2;
                    continue;
                }
                if &bytes[pos..pos + 3] == delim {
                    let val = text[content_start..pos].to_string();
                    pos += 3;
                    tokens.push(Tok {
                        kind: TokKind::TripleStr,
                        val,
                        pos: start,
                    });
                    found = true;
                    break;
                }
                pos += 1;
            }
            if !found {
                return Err(UsdaError::Syntax {
                    offset: start,
                    message: "unterminated triple-quoted string".into(),
                });
            }
            continue;
        }
        // Single / double quoted string
        if b == b'"' || b == b'\'' {
            let quote = b;
            let start = pos;
            pos += 1;
            let content_start = pos;
            let mut found = false;
            while pos < n {
                if bytes[pos] == b'\\' && pos + 1 < n {
                    pos += 2;
                    continue;
                }
                if bytes[pos] == quote {
                    let val = unescape_usd_str(&text[content_start..pos]);
                    pos += 1;
                    tokens.push(Tok {
                        kind: TokKind::Str,
                        val,
                        pos: start,
                    });
                    found = true;
                    break;
                }
                pos += 1;
            }
            if !found {
                return Err(UsdaError::Syntax {
                    offset: start,
                    message: "unterminated string literal".into(),
                });
            }
            continue;
        }
        // Asset path (`@@...@@` or `@...@`)
        if b == b'@' {
            let start = pos;
            if pos + 1 < n && bytes[pos + 1] == b'@' {
                pos += 2;
                let content_start = pos;
                let mut found = false;
                while pos + 1 < n {
                    if bytes[pos] == b'@' && bytes[pos + 1] == b'@' {
                        tokens.push(Tok {
                            kind: TokKind::Asset,
                            val: text[content_start..pos].to_string(),
                            pos: start,
                        });
                        pos += 2;
                        found = true;
                        break;
                    }
                    pos += 1;
                }
                if !found {
                    return Err(UsdaError::Syntax {
                        offset: start,
                        message: "unterminated '@@' asset reference".into(),
                    });
                }
            } else {
                pos += 1;
                let content_start = pos;
                let mut found = false;
                while pos < n && bytes[pos] != b'\n' {
                    if bytes[pos] == b'@' {
                        tokens.push(Tok {
                            kind: TokKind::Asset,
                            val: text[content_start..pos].to_string(),
                            pos: start,
                        });
                        pos += 1;
                        found = true;
                        break;
                    }
                    pos += 1;
                }
                if !found {
                    return Err(UsdaError::Syntax {
                        offset: start,
                        message: "unterminated '@' asset reference".into(),
                    });
                }
            }
            continue;
        }
        // Sdf path (`<...>`)
        if b == b'<' {
            let start = pos;
            pos += 1;
            let content_start = pos;
            let mut found = false;
            while pos < n {
                if bytes[pos] == b'>' {
                    tokens.push(Tok {
                        kind: TokKind::Path,
                        val: text[content_start..pos].trim().to_string(),
                        pos: start,
                    });
                    pos += 1;
                    found = true;
                    break;
                }
                pos += 1;
            }
            if !found {
                return Err(UsdaError::Syntax {
                    offset: start,
                    message: "unterminated '<...>' path".into(),
                });
            }
            continue;
        }
        // Number literal
        if let Some(end) = try_scan_number(bytes, pos) {
            tokens.push(Tok {
                kind: TokKind::Number,
                val: text[pos..end].to_string(),
                pos,
            });
            pos = end;
            continue;
        }
        // Signed special float keywords (`-inf`, `+inf`, `-nan`, `+nan`)
        if (b == b'-' || b == b'+') && pos + 4 <= n {
            let tail = &bytes[pos + 1..pos + 4];
            if tail == b"inf" || tail == b"nan" || tail == b"NaN" {
                let end = pos + 4;
                if end == n || !is_ident_cont(bytes[end]) {
                    tokens.push(Tok {
                        kind: TokKind::Ident,
                        val: text[pos..end].to_string(),
                        pos,
                    });
                    pos = end;
                    continue;
                }
            }
        }
        // Identifier
        if is_ident_start(b) {
            let start = pos;
            pos += 1;
            while pos < n && is_ident_cont(bytes[pos]) {
                pos += 1;
            }
            tokens.push(Tok {
                kind: TokKind::Ident,
                val: text[start..pos].to_string(),
                pos: start,
            });
            continue;
        }
        // Punctuation (include ':' for `0: value` in timeSamples)
        if matches!(
            b,
            b'{' | b'}' | b'[' | b']' | b'(' | b')' | b'=' | b',' | b';' | b':'
        ) {
            tokens.push(Tok {
                kind: TokKind::Punct,
                val: (b as char).to_string(),
                pos,
            });
            pos += 1;
            continue;
        }
        // Handle leading `-inf` / `+inf` already covered via ident/sign; fallback error
        let end_snip = text.len().min(pos + 24);
        let snippet = text[pos..end_snip].replace('\n', "\\n");
        return Err(UsdaError::Syntax {
            offset: pos,
            message: format!("unexpected token near '{snippet}'"),
        });
    }

    Ok(tokens)
}

fn is_modifier(s: &str) -> bool {
    matches!(
        s,
        "prepend" | "append" | "delete" | "add" | "reorder" | "custom" | "uniform" | "varying"
    )
}

fn is_list_op(s: &str) -> bool {
    matches!(s, "prepend" | "append" | "add" | "delete" | "reorder")
}

fn is_specifier(s: &str) -> bool {
    matches!(s, "def" | "over" | "class")
}

struct UsdaParser {
    toks: Vec<Tok>,
    i: usize,
}

impl UsdaParser {
    fn new(toks: Vec<Tok>) -> Self {
        Self { toks, i: 0 }
    }

    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.i)
    }

    fn next(&mut self) -> Result<Tok, UsdaError> {
        if self.i >= self.toks.len() {
            return Err(UsdaError::Syntax {
                offset: self.toks.last().map(|t| t.pos).unwrap_or(0),
                message: "unexpected EOF while parsing .usda".into(),
            });
        }
        let tok = self.toks[self.i].clone();
        self.i += 1;
        Ok(tok)
    }

    fn is_punct(&self, ch: &str) -> bool {
        self.peek()
            .map(|t| t.kind == TokKind::Punct && t.val == ch)
            .unwrap_or(false)
    }

    fn match_punct(&mut self, ch: &str) -> bool {
        if self.is_punct(ch) {
            self.i += 1;
            true
        } else {
            false
        }
    }

    fn expect_punct(&mut self, ch: &str) -> Result<(), UsdaError> {
        let tok = self.next()?;
        if tok.kind == TokKind::Punct && tok.val == ch {
            Ok(())
        } else {
            Err(UsdaError::Syntax {
                offset: tok.pos,
                message: format!("expected '{ch}', got '{}'", tok.val),
            })
        }
    }

    fn parse_stage(&mut self) -> Result<UsdStage, UsdaError> {
        let metadata = if self.is_punct("(") {
            self.parse_metadata_block()?
        } else {
            BTreeMap::new()
        };
        let mut root_prims = Vec::new();
        while let Some(t) = self.peek() {
            if t.kind == TokKind::Ident && is_specifier(&t.val) {
                root_prims.push(self.parse_prim("")?);
            } else {
                self.i += 1;
            }
        }
        Ok(UsdStage {
            metadata,
            root_prims,
        })
    }

    fn merge_list_op(
        map: &mut BTreeMap<String, UsdValue>,
        op: Option<&str>,
        key: String,
        val: UsdValue,
    ) {
        if matches!(op, Some("prepend" | "append" | "add")) {
            if let (Some(UsdValue::List(existing)), UsdValue::List(new_items)) =
                (map.get(&key).cloned(), val.clone())
            {
                let mut combined = if op == Some("prepend") {
                    let mut c = new_items;
                    c.extend(existing);
                    c
                } else {
                    let mut c = existing;
                    c.extend(new_items);
                    c
                };
                combined.shrink_to_fit();
                map.insert(key, UsdValue::List(combined));
                return;
            }
        }
        map.insert(key, val);
    }

    fn parse_metadata_block(&mut self) -> Result<BTreeMap<String, UsdValue>, UsdaError> {
        self.expect_punct("(")?;
        let mut meta = BTreeMap::new();
        while self.i < self.toks.len() {
            if self.match_punct(")") {
                break;
            }
            if self.match_punct(";") || self.match_punct(",") {
                continue;
            }
            let Some(t) = self.peek().cloned() else {
                break;
            };
            if matches!(t.kind, TokKind::Str | TokKind::TripleStr) {
                let doc = self.next()?;
                meta.insert("doc".to_string(), UsdValue::String(doc.val));
                continue;
            }
            let mut op: Option<String> = None;
            if t.kind == TokKind::Ident && is_modifier(&t.val) {
                op = Some(self.next()?.val);
                if self.peek().is_none() || self.is_punct(")") {
                    break;
                }
            }
            let key = self.next()?.val;
            if self.match_punct("=") {
                let val = self.parse_value()?;
                Self::merge_list_op(&mut meta, op.as_deref(), key, val);
            } else {
                meta.insert(key, UsdValue::Bool(true));
            }
        }
        Ok(meta)
    }

    fn parse_prim(&mut self, parent_path: &str) -> Result<UsdPrim, UsdaError> {
        let specifier = self.next()?.val;
        let t1 = self.peek().cloned().ok_or_else(|| UsdaError::Syntax {
            offset: 0,
            message: "expected prim type or name".into(),
        })?;
        let (type_name, name) = if matches!(t1.kind, TokKind::Str | TokKind::TripleStr) {
            (String::new(), self.next()?.val)
        } else {
            let ty = self.next()?.val;
            let nm = self.next()?.val;
            (ty, nm)
        };
        let path = if parent_path.is_empty() {
            format!("/{name}")
        } else {
            format!("{parent_path}/{name}")
        };
        let metadata = if self.is_punct("(") {
            self.parse_metadata_block()?
        } else {
            BTreeMap::new()
        };

        let mut prim = UsdPrim {
            specifier,
            type_name,
            name,
            path: path.clone(),
            metadata,
            properties: BTreeMap::new(),
            prop_metadata: BTreeMap::new(),
            children: Vec::new(),
        };

        if self.match_punct("{") {
            while self.i < self.toks.len() {
                if self.match_punct("}") {
                    break;
                }
                if self.match_punct(";") {
                    continue;
                }
                let Some(cur) = self.peek().cloned() else {
                    break;
                };
                if cur.kind == TokKind::Ident && is_specifier(&cur.val) {
                    prim.children.push(self.parse_prim(&path)?);
                } else if cur.kind == TokKind::Ident && cur.val == "variantSet" {
                    self.next()?;
                    if self.peek().is_some() {
                        self.next()?;
                    }
                    if self.match_punct("=") {
                        self.skip_balanced("{", "}")?;
                    }
                } else {
                    self.parse_property(&mut prim)?;
                }
            }
        }
        Ok(prim)
    }

    fn skip_balanced(&mut self, open_ch: &str, close_ch: &str) -> Result<(), UsdaError> {
        if !self.match_punct(open_ch) {
            return Ok(());
        }
        let mut depth = 1usize;
        while self.i < self.toks.len() && depth > 0 {
            let t = self.next()?;
            if t.kind == TokKind::Punct {
                if t.val == open_ch {
                    depth += 1;
                } else if t.val == close_ch {
                    depth -= 1;
                }
            }
        }
        Ok(())
    }

    fn parse_property(&mut self, prim: &mut UsdPrim) -> Result<(), UsdaError> {
        let mut op: Option<String> = None;
        let mut parts: Vec<String> = Vec::new();
        while let Some(t) = self.peek() {
            if t.kind == TokKind::Punct && matches!(t.val.as_str(), "=" | "(" | ";" | "}") {
                break;
            }
            if t.kind == TokKind::Punct && t.val == "[" {
                self.next()?;
                self.match_punct("]");
                if let Some(last) = parts.last_mut() {
                    last.push_str("[]");
                }
                continue;
            }
            let tok = self.next()?;
            if parts.is_empty() && tok.kind == TokKind::Ident && is_modifier(&tok.val) {
                if is_list_op(&tok.val) {
                    op = Some(tok.val);
                }
                continue;
            }
            if tok.kind == TokKind::Ident && matches!(tok.val.as_str(), "uniform" | "custom" | "varying") {
                continue;
            }
            parts.push(tok.val);
        }

        let Some(raw_name) = parts.pop() else {
            if self.peek().is_some() && !self.is_punct("}") {
                self.i += 1;
            }
            return Ok(());
        };
        let is_time_samples = raw_name.ends_with(".timeSamples");
        let prop_name = if is_time_samples {
            raw_name[..raw_name.len() - ".timeSamples".len()].to_string()
        } else {
            raw_name
        };

        let val = if self.match_punct("=") {
            if is_time_samples && self.is_punct("{") {
                Some(self.parse_time_samples()?)
            } else {
                Some(self.parse_value()?)
            }
        } else {
            None
        };

        if self.is_punct("(") {
            let pmeta = self.parse_metadata_block()?;
            prim.prop_metadata.insert(prop_name.clone(), pmeta);
        }

        if let Some(v) = val {
            if !matches!(v, UsdValue::None) {
                Self::merge_list_op(&mut prim.properties, op.as_deref(), prop_name, v);
            }
        }
        Ok(())
    }

    fn parse_time_samples(&mut self) -> Result<UsdValue, UsdaError> {
        self.expect_punct("{")?;
        let mut first_val: Option<UsdValue> = None;
        while self.i < self.toks.len() {
            if self.match_punct("}") {
                break;
            }
            if self.match_punct(",") || self.match_punct(";") {
                continue;
            }
            // Consume time key and optional ':' separator.
            self.next()?;
            self.match_punct(":");
            let v = self.parse_value()?;
            if first_val.is_none() {
                first_val = Some(v);
            }
        }
        Ok(first_val.unwrap_or(UsdValue::None))
    }

    fn parse_value(&mut self) -> Result<UsdValue, UsdaError> {
        let Some(t) = self.peek().cloned() else {
            return Ok(UsdValue::None);
        };
        if t.kind == TokKind::Punct {
            if t.val == "[" {
                return self.parse_list();
            }
            if t.val == "(" {
                return self.parse_tuple();
            }
            if t.val == "{" {
                return self.parse_dict();
            }
        }
        let tok = self.next()?;
        match tok.kind {
            TokKind::Number => {
                if tok.val.contains('.') || tok.val.contains('e') || tok.val.contains('E') {
                    let f = tok.val.parse::<f64>().map_err(|e| UsdaError::Syntax {
                        offset: tok.pos,
                        message: format!("invalid float '{}': {e}", tok.val),
                    })?;
                    Ok(UsdValue::Float(f))
                } else {
                    match tok.val.parse::<i64>() {
                        Ok(iv) => Ok(UsdValue::Int(iv)),
                        Err(_) => {
                            let f = tok.val.parse::<f64>().map_err(|e| UsdaError::Syntax {
                                offset: tok.pos,
                                message: format!("invalid number '{}': {e}", tok.val),
                            })?;
                            Ok(UsdValue::Float(f))
                        }
                    }
                }
            }
            TokKind::Str | TokKind::TripleStr => Ok(UsdValue::String(tok.val)),
            TokKind::Asset => Ok(UsdValue::Asset(tok.val)),
            TokKind::Path => Ok(UsdValue::Path(tok.val)),
            TokKind::Ident => match tok.val.as_str() {
                "true" => Ok(UsdValue::Bool(true)),
                "false" => Ok(UsdValue::Bool(false)),
                "None" => Ok(UsdValue::None),
                "inf" | "+inf" => Ok(UsdValue::Float(f64::INFINITY)),
                "-inf" => Ok(UsdValue::Float(f64::NEG_INFINITY)),
                "nan" | "NaN" | "+nan" | "-nan" | "+NaN" | "-NaN" => Ok(UsdValue::Float(f64::NAN)),
                _ => Ok(UsdValue::Ident(tok.val)),
            },
            TokKind::Punct => Ok(UsdValue::Ident(tok.val)),
        }
    }

    fn parse_list(&mut self) -> Result<UsdValue, UsdaError> {
        self.expect_punct("[")?;
        let mut items = Vec::new();
        while self.i < self.toks.len() {
            if self.match_punct("]") {
                break;
            }
            if self.match_punct(",") {
                continue;
            }
            items.push(self.parse_value()?);
        }
        Ok(UsdValue::List(items))
    }

    fn parse_tuple(&mut self) -> Result<UsdValue, UsdaError> {
        self.expect_punct("(")?;
        let mut items = Vec::new();
        while self.i < self.toks.len() {
            if self.match_punct(")") {
                break;
            }
            if self.match_punct(",") {
                continue;
            }
            items.push(self.parse_value()?);
        }
        Ok(UsdValue::Tuple(items))
    }

    fn parse_dict(&mut self) -> Result<UsdValue, UsdaError> {
        self.expect_punct("{")?;
        let mut out = BTreeMap::new();
        while self.i < self.toks.len() {
            if self.match_punct("}") {
                break;
            }
            if self.match_punct(",") || self.match_punct(";") {
                continue;
            }
            let mut parts = Vec::new();
            while let Some(tk) = self.peek() {
                if tk.kind == TokKind::Punct && matches!(tk.val.as_str(), "=" | "}" | ";" | ",") {
                    break;
                }
                parts.push(self.next()?.val);
            }
            let Some(key) = parts.pop() else {
                continue;
            };
            if self.match_punct("=") {
                out.insert(key, self.parse_value()?);
            } else {
                out.insert(key, UsdValue::Bool(true));
            }
        }
        Ok(UsdValue::Dict(out))
    }
}

// ============================================================================
// FP64 SE(3) / xformOp Transform Stack Evaluation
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

fn mat4_transpose(m: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut t = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            t[i][j] = m[j][i];
        }
    }
    t
}

fn mat4_from_rot3(r: Mat3) -> [[f64; 4]; 4] {
    let m = r.0;
    [
        [m[0][0], m[0][1], m[0][2], 0.0],
        [m[1][0], m[1][1], m[1][2], 0.0],
        [m[2][0], m[2][1], m[2][2], 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

fn mat4_inv_affine(m: &[[f64; 4]; 4]) -> Option<[[f64; 4]; 4]> {
    let a = Mat3([
        [m[0][0], m[0][1], m[0][2]],
        [m[1][0], m[1][1], m[1][2]],
        [m[2][0], m[2][1], m[2][2]],
    ]);
    let ai = a.inv()?;
    let t = Vec3::new(m[0][3], m[1][3], m[2][3]);
    let nt = -(ai.mul_vec(t));
    Some([
        [ai.0[0][0], ai.0[0][1], ai.0[0][2], nt.x()],
        [ai.0[1][0], ai.0[1][1], ai.0[1][2], nt.y()],
        [ai.0[2][0], ai.0[2][1], ai.0[2][2], nt.z()],
        [0.0, 0.0, 0.0, 1.0],
    ])
}

fn mat4_transform_point(m: &[[f64; 4]; 4], p: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    ]
}

fn rot_axis_mat3(axis: char, rad: f64) -> Mat3 {
    let (s, c) = rad.sin_cos();
    match axis {
        'X' => Mat3([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]),
        'Y' => Mat3([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]),
        _ => Mat3([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]),
    }
}

fn quat_wxyz_to_fg(q: [f64; 4]) -> Quat {
    Quat::new(q[1], q[2], q[3], q[0]).normalized()
}

fn axis_token_to_vec(axis: &str) -> Vec3 {
    match axis.trim().to_ascii_uppercase().as_str() {
        "X" => Vec3::EX,
        "Y" => Vec3::EY,
        _ => Vec3::EZ,
    }
}

fn axis_align_z_to_token(axis: &str) -> Mat3 {
    match axis.trim().to_ascii_uppercase().as_str() {
        "X" => rot_axis_mat3('Y', 0.5 * PI),
        "Y" => rot_axis_mat3('X', -0.5 * PI),
        _ => Mat3::IDENTITY,
    }
}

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
        r = Mat3::from_cols(-r.col(0), r.col(1), r.col(2));
    }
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

fn decompose_mat4(m: &[[f64; 4]; 4]) -> (Vec3, Mat3, [f64; 3]) {
    let pos = Vec3::new(m[0][3], m[1][3], m[2][3]);
    let a = Mat3([
        [m[0][0], m[0][1], m[0][2]],
        [m[1][0], m[1][1], m[1][2]],
        [m[2][0], m[2][1], m[2][2]],
    ]);
    let c0 = a.col(0);
    let c1 = a.col(1);
    let c2 = a.col(2);
    let mut sx = c0.norm();
    let sy = c1.norm();
    let sz = c2.norm();
    let sx_s = if sx > 1e-12 { sx } else { 1.0 };
    let sy_s = if sy > 1e-12 { sy } else { 1.0 };
    let sz_s = if sz > 1e-12 { sz } else { 1.0 };
    let mut r = Mat3::from_cols(c0 / sx_s, c1 / sy_s, c2 / sz_s);
    if r.det() < 0.0 {
        sx = -sx;
        r = Mat3::from_cols(-r.col(0), r.col(1), r.col(2));
    }
    (pos, polar_so3(r), [sx, sy, sz])
}

fn eval_single_xform_op(op_name: &str, val: &UsdValue, unit_scale: f64) -> [[f64; 4]; 4] {
    let (invert, base) = match op_name.strip_prefix("!invert!") {
        Some(rest) => (true, rest),
        None => (false, op_name),
    };
    let mut m = EYE4;
    if base.starts_with("xformOp:translate") {
        if let Some(v) = val.as_vec3() {
            m[0][3] = v[0] * unit_scale;
            m[1][3] = v[1] * unit_scale;
            m[2][3] = v[2] * unit_scale;
        }
    } else if base.starts_with("xformOp:orient") {
        if let Some(q) = val.as_vec4() {
            m = mat4_from_rot3(quat_wxyz_to_fg(q).to_mat3());
        }
    } else if base.starts_with("xformOp:scale") {
        if let Some(sc) = val.as_vec3() {
            m[0][0] = sc[0];
            m[1][1] = sc[1];
            m[2][2] = sc[2];
        }
    } else if base.starts_with("xformOp:transform") {
        // USD matrix4d uses row-vector convention (translation in row 3) -> transpose to column-vector.
        if let Some(raw) = val.as_mat4() {
            let mut tr = mat4_transpose(&raw);
            tr[0][3] *= unit_scale;
            tr[1][3] *= unit_scale;
            tr[2][3] *= unit_scale;
            m = tr;
        }
    } else if let Some(after) = base.strip_prefix("xformOp:rotate") {
        let suffix = after.split(':').next().unwrap_or("");
        if suffix.len() == 1 {
            if let (Some(ax), Some(deg)) = (suffix.chars().next(), val.as_f64()) {
                if matches!(ax, 'X' | 'Y' | 'Z') {
                    m = mat4_from_rot3(rot_axis_mat3(ax, deg.to_radians()));
                }
            }
        } else if suffix.len() == 3 && suffix.chars().all(|c| matches!(c, 'X' | 'Y' | 'Z')) {
            if let Some(degs) = val.as_vec3() {
                // USD rotateXYZ applies Rx then Ry then Rz in row-vector order -> col-vector Rz * Ry * Rx.
                let mut r = Mat3::IDENTITY;
                for (ax, deg) in suffix.chars().zip(degs) {
                    r = rot_axis_mat3(ax, deg.to_radians()).mul_mat(r);
                }
                m = mat4_from_rot3(r);
            }
        }
    }
    if invert {
        mat4_inv_affine(&m).unwrap_or(EYE4)
    } else {
        m
    }
}

fn prim_local_matrix(prim: &UsdPrim, unit_scale: f64) -> [[f64; 4]; 4] {
    let ops: Vec<String> = prim
        .properties
        .get("xformOpOrder")
        .map(UsdValue::as_string_list)
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| {
            prim.properties
                .keys()
                .filter(|k| k.starts_with("xformOp:") && k.as_str() != "xformOpOrder")
                .cloned()
                .collect()
        });
    let mut m = EYE4;
    for op_name in ops {
        let base = op_name.strip_prefix("!invert!").unwrap_or(&op_name);
        if let Some(val) = prim.properties.get(base) {
            m = mat4_mul(&m, &eval_single_xform_op(&op_name, val, unit_scale));
        }
    }
    m
}

fn compute_world_transforms(stage: &UsdStage) -> BTreeMap<String, [[f64; 4]; 4]> {
    let unit_scale = stage.meters_per_unit();
    let root_m = if stage.up_axis() == "Y" {
        mat4_from_rot3(rot_axis_mat3('X', 0.5 * PI))
    } else {
        EYE4
    };
    let mut out = BTreeMap::new();

    fn visit(
        prim: &UsdPrim,
        parent_m: &[[f64; 4]; 4],
        unit_scale: f64,
        out: &mut BTreeMap<String, [[f64; 4]; 4]>,
    ) {
        let local_m = prim_local_matrix(prim, unit_scale);
        let world_m = mat4_mul(parent_m, &local_m);
        out.insert(prim.path.clone(), world_m);
        for ch in &prim.children {
            visit(ch, &world_m, unit_scale, out);
        }
    }

    for r in &stage.root_prims {
        visit(r, &root_m, unit_scale, &mut out);
    }
    out
}

// ============================================================================
// Scene Extraction (Gravity, Materials, Meshes, Joints)
// ============================================================================

fn extract_gravity(stage: &UsdStage) -> [f64; 3] {
    let unit_scale = stage.meters_per_unit();
    for p in stage.all_prims() {
        if matches!(p.type_name.as_str(), "PhysicsScene" | "UsdPhysicsScene") {
            let gdir = p
                .get_prop(&["physics:gravityDirection"])
                .and_then(UsdValue::as_vec3)
                .unwrap_or([0.0, 0.0, -1.0]);
            let gmag = p
                .get_prop(&["physics:gravityMagnitude"])
                .and_then(UsdValue::as_f64)
                .unwrap_or(9.81 / unit_scale)
                * unit_scale;
            let mut v = Vec3(gdir).normalized_or(Vec3::new(0.0, 0.0, -1.0)) * gmag;
            if stage.up_axis() == "Y" {
                v = rot_axis_mat3('X', 0.5 * PI).mul_vec(v);
            }
            return v.0;
        }
    }
    [0.0, 0.0, -9.81]
}

fn extract_materials(stage: &UsdStage) -> BTreeMap<String, UsdMaterial> {
    let mut mats = BTreeMap::new();
    for prim in stage.all_prims() {
        if prim.type_name != "Material" {
            continue;
        }
        let mut spec = UsdMaterial {
            name: prim.name.clone(),
            path: prim.path.clone(),
            ..Default::default()
        };
        if let Some(v) = prim
            .get_prop(&["physics:staticFriction"])
            .and_then(UsdValue::as_f64)
        {
            spec.static_friction = v;
        }
        if let Some(v) = prim
            .get_prop(&["physics:dynamicFriction"])
            .and_then(UsdValue::as_f64)
        {
            spec.dynamic_friction = v;
        }
        if let Some(v) = prim
            .get_prop(&["physics:restitution"])
            .and_then(UsdValue::as_f64)
        {
            spec.restitution = v;
        }
        for ch in prim.walk() {
            if ch.type_name != "Shader" {
                continue;
            }
            let sid = ch
                .get_prop(&["info:id"])
                .and_then(UsdValue::as_str)
                .unwrap_or("UsdPreviewSurface");
            let has_diffuse = ch.properties.keys().any(|k| k.contains("diffuseColor"));
            if sid.contains("PreviewSurface") || has_diffuse {
                if let Some(dc) = ch
                    .get_prop(&["inputs:diffuseColor"])
                    .and_then(UsdValue::as_vec3)
                {
                    spec.diffuse_color = dc;
                }
                if let Some(met) = ch.get_prop(&["inputs:metallic"]).and_then(UsdValue::as_f64) {
                    spec.metallic = met;
                }
                if let Some(rgh) = ch
                    .get_prop(&["inputs:roughness"])
                    .and_then(UsdValue::as_f64)
                {
                    spec.roughness = rgh;
                }
                if let Some(op) = ch.get_prop(&["inputs:opacity"]).and_then(UsdValue::as_f64) {
                    spec.opacity = op;
                }
            }
        }
        mats.insert(prim.path.clone(), spec);
    }
    mats
}

fn extract_mesh_prim(
    prim: &UsdPrim,
    unit_scale: f64,
    transform_m: Option<&[[f64; 4]; 4]>,
) -> UsdMeshData {
    let mut vertices: Vec<[f64; 3]> = prim
        .get_prop(&["points"])
        .and_then(UsdValue::as_vec3_list)
        .unwrap_or_default()
        .into_iter()
        .map(|p| [p[0] * unit_scale, p[1] * unit_scale, p[2] * unit_scale])
        .collect();
    let counts = prim
        .get_prop(&["faceVertexCounts"])
        .and_then(UsdValue::as_i64_list)
        .unwrap_or_default();
    let raw_indices = prim
        .get_prop(&["faceVertexIndices"])
        .and_then(UsdValue::as_i64_list)
        .unwrap_or_default();
    let nv = vertices.len();
    let mut indices = Vec::new();
    let mut cur = 0usize;
    for c in counts {
        if c < 0 {
            continue;
        }
        let ci = c as usize;
        if cur + ci > raw_indices.len() {
            break;
        }
        if ci >= 3 {
            let p0 = raw_indices[cur];
            for k in 1..(ci - 1) {
                let p1 = raw_indices[cur + k];
                let p2 = raw_indices[cur + k + 1];
                if p0 >= 0
                    && p1 >= 0
                    && p2 >= 0
                    && (p0 as usize) < nv
                    && (p1 as usize) < nv
                    && (p2 as usize) < nv
                {
                    indices.push([p0 as u32, p1 as u32, p2 as u32]);
                }
            }
        }
        cur += ci;
    }

    let mut normals = prim
        .get_prop(&["normals"])
        .and_then(UsdValue::as_vec3_list)
        .unwrap_or_default();
    let uvs = prim
        .get_prop(&["primvars:st", "primvars:uv"])
        .and_then(UsdValue::as_vec2_list)
        .unwrap_or_default();

    if let Some(m) = transform_m {
        let (_, r, scale) = decompose_mat4(m);
        for v in &mut vertices {
            *v = mat4_transform_point(m, *v);
        }
        for n in &mut normals {
            *n = r.mul_vec(Vec3(*n)).normalized_or(Vec3::EZ).0;
        }
        if scale[0] * scale[1] * scale[2] < 0.0 {
            for tri in &mut indices {
                tri.swap(1, 2);
            }
        }
    }

    let material_path = prim
        .get_prop(&["material:binding"])
        .and_then(UsdValue::first_path_or_string)
        .unwrap_or_default();
    let is_collider = prim.has_api(&["PhysicsCollisionAPI", "UsdPhysicsCollisionAPI"])
        || prim
            .get_prop(&["physics:collisionEnabled"])
            .and_then(UsdValue::as_bool)
            .unwrap_or(true);

    UsdMeshData {
        name: prim.name.clone(),
        path: prim.path.clone(),
        vertices,
        indices,
        normals,
        uvs,
        material_path,
        is_collider,
    }
}

fn joint_kind_from_type_name(type_name: &str) -> Option<UsdJointKind> {
    match type_name {
        "PhysicsRevoluteJoint" | "UsdPhysicsRevoluteJoint" => Some(UsdJointKind::Revolute),
        "PhysicsPrismaticJoint" | "UsdPhysicsPrismaticJoint" => Some(UsdJointKind::Prismatic),
        "PhysicsSphericalJoint" | "UsdPhysicsSphericalJoint" => Some(UsdJointKind::Spherical),
        "PhysicsFixedJoint" | "UsdPhysicsFixedJoint" => Some(UsdJointKind::Fixed),
        "PhysicsDistanceJoint" | "UsdPhysicsDistanceJoint" => Some(UsdJointKind::Distance),
        _ => None,
    }
}

fn extract_joints(stage: &UsdStage) -> Vec<UsdJointSpec> {
    let unit_scale = stage.meters_per_unit();
    let mut joints = Vec::new();
    for prim in stage.all_prims() {
        let Some(kind) = joint_kind_from_type_name(&prim.type_name) else {
            continue;
        };
        let body0_path = prim
            .get_prop(&["physics:body0"])
            .and_then(UsdValue::first_path_or_string);
        let body1_path = prim
            .get_prop(&["physics:body1"])
            .and_then(UsdValue::first_path_or_string);
        let axis = prim
            .get_prop(&["physics:axis"])
            .and_then(UsdValue::as_str)
            .map(|s| s.trim().to_ascii_uppercase())
            .unwrap_or_else(|| "X".to_string());
        let lp0_raw = prim
            .get_prop(&["physics:localPos0"])
            .and_then(UsdValue::as_vec3)
            .unwrap_or([0.0, 0.0, 0.0]);
        let lp1_raw = prim
            .get_prop(&["physics:localPos1"])
            .and_then(UsdValue::as_vec3)
            .unwrap_or([0.0, 0.0, 0.0]);
        let local_pos0 = [
            lp0_raw[0] * unit_scale,
            lp0_raw[1] * unit_scale,
            lp0_raw[2] * unit_scale,
        ];
        let local_pos1 = [
            lp1_raw[0] * unit_scale,
            lp1_raw[1] * unit_scale,
            lp1_raw[2] * unit_scale,
        ];
        let local_rot0_wxyz = prim
            .get_prop(&["physics:localRot0"])
            .and_then(UsdValue::as_vec4)
            .unwrap_or([1.0, 0.0, 0.0, 0.0]);
        let local_rot1_wxyz = prim
            .get_prop(&["physics:localRot1"])
            .and_then(UsdValue::as_vec4)
            .unwrap_or([1.0, 0.0, 0.0, 0.0]);

        let is_linear = matches!(kind, UsdJointKind::Prismatic | UsdJointKind::Distance);
        let lo_raw = prim
            .get_prop(&["physics:lowerLimit"])
            .and_then(UsdValue::as_f64);
        let hi_raw = prim
            .get_prop(&["physics:upperLimit"])
            .and_then(UsdValue::as_f64);
        let lower_limit = lo_raw.filter(|v| v.is_finite()).map(|v| {
            if is_linear {
                v * unit_scale
            } else {
                v.to_radians()
            }
        });
        let upper_limit = hi_raw.filter(|v| v.is_finite()).map(|v| {
            if is_linear {
                v * unit_scale
            } else {
                v.to_radians()
            }
        });

        let (stiff_key, damp_key, maxf_key, tgt_key) = if is_linear {
            (
                "drive:linear:physics:stiffness",
                "drive:linear:physics:damping",
                "drive:linear:physics:maxForce",
                "drive:linear:physics:targetPosition",
            )
        } else {
            (
                "drive:angular:physics:stiffness",
                "drive:angular:physics:damping",
                "drive:angular:physics:maxForce",
                "drive:angular:physics:targetPosition",
            )
        };
        let stiffness = prim
            .get_prop(&[stiff_key, "physics:stiffness"])
            .and_then(UsdValue::as_f64)
            .unwrap_or(0.0);
        let damping = prim
            .get_prop(&[damp_key, "physics:damping"])
            .and_then(UsdValue::as_f64)
            .unwrap_or(0.0);
        let max_force = prim
            .get_prop(&[maxf_key, "physics:maxForce"])
            .and_then(UsdValue::as_f64)
            .filter(|v| v.is_finite())
            .unwrap_or(100.0);
        let target_position = prim
            .get_prop(&[tgt_key])
            .and_then(UsdValue::as_f64)
            .map(|v| if is_linear { v * unit_scale } else { v.to_radians() })
            .unwrap_or(0.0);

        let min_distance = prim
            .get_prop(&["physics:minDistance"])
            .and_then(UsdValue::as_f64)
            .filter(|v| v.is_finite())
            .map(|v| v * unit_scale);
        let max_distance = prim
            .get_prop(&["physics:maxDistance"])
            .and_then(UsdValue::as_f64)
            .filter(|v| v.is_finite())
            .map(|v| v * unit_scale);

        let default_actuated = matches!(kind, UsdJointKind::Revolute | UsdJointKind::Prismatic);
        let actuated = prim
            .get_prop(&["flexgraph:actuated"])
            .and_then(UsdValue::as_bool)
            .unwrap_or(default_actuated);

        joints.push(UsdJointSpec {
            name: prim.name.clone(),
            path: prim.path.clone(),
            kind,
            body0_path,
            body1_path,
            axis,
            local_pos0,
            local_pos1,
            local_rot0_wxyz,
            local_rot1_wxyz,
            lower_limit,
            upper_limit,
            stiffness,
            damping,
            max_force,
            target_position,
            min_distance,
            max_distance,
            actuated,
        });
    }
    joints
}

// ============================================================================
// Public Parsers & Loaders
// ============================================================================

/// Parse an OpenUSD ASCII (`.usda`) string into the raw [`UsdStage`] prim AST.
pub fn parse_usda_stage(text: &str) -> Result<UsdStage, UsdaError> {
    check_not_binary_usd(text.as_bytes(), "USDA input")?;
    let tokens = tokenize_usda(text)?;
    UsdaParser::new(tokens).parse_stage()
}

/// Parse an OpenUSD ASCII (`.usda`) string into a structured [`UsdSceneAsset`] with
/// evaluated world transforms, materials, triangulated meshes, and physics joints.
pub fn parse_usda_str(text: &str) -> Result<UsdSceneAsset, UsdaError> {
    let stage = parse_usda_stage(text)?;
    let world_transforms = compute_world_transforms(&stage);
    let materials = extract_materials(&stage);
    let joints = extract_joints(&stage);
    let gravity = extract_gravity(&stage);
    let unit_scale = stage.meters_per_unit();
    let up_axis = stage.up_axis();
    let default_prim = stage.default_prim();

    let meshes: Vec<UsdMeshData> = stage
        .all_prims()
        .into_iter()
        .filter(|p| p.type_name == "Mesh")
        .map(|p| {
            let wm = world_transforms.get(&p.path);
            extract_mesh_prim(p, unit_scale, wm)
        })
        .collect();

    let name = if !default_prim.is_empty() {
        default_prim.clone()
    } else {
        stage
            .root_prims
            .first()
            .map(|p| p.name.clone())
            .unwrap_or_else(|| "usd_scene".to_string())
    };

    Ok(UsdSceneAsset {
        name,
        up_axis,
        meters_per_unit: unit_scale,
        default_prim,
        gravity,
        metadata: stage.metadata,
        root_prims: stage.root_prims,
        world_transforms,
        materials,
        joints,
        meshes,
    })
}

/// Load an OpenUSD ASCII (`.usda`) file from disk.
///
/// Returns [`UsdaError::BinaryUnsupported`] cleanly if given a `.usdc` (`PXR-USDC`) or
/// `.usdz` (ZIP) file.
pub fn load_usda_file(path: impl AsRef<Path>) -> Result<UsdSceneAsset, UsdaError> {
    let p = path.as_ref();
    let ext = p
        .extension()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let bytes = std::fs::read(p)?;
    check_not_binary_usd(&bytes, &p.display().to_string())?;
    if matches!(ext.as_str(), "usdc" | "usdz") {
        return Err(UsdaError::BinaryUnsupported(format!(
            "{}: extension '.{ext}' is binary OpenUSD; convert to ASCII .usda via `usdcat`",
            p.display()
        )));
    }
    let text = std::str::from_utf8(&bytes).map_err(|_| {
        UsdaError::BinaryUnsupported(format!(
            "{}: file is not valid UTF-8 ASCII .usda",
            p.display()
        ))
    })?;
    parse_usda_str(text)
}

// ============================================================================
// RigidFlexGraph Conversion
// ============================================================================

fn shape_mass_inertia(geom: &ColliderGeometry, density: f64) -> (f64, Mat3) {
    let rho = density.max(1e-6);
    match geom {
        ColliderGeometry::Box { half_extents } => {
            let hx = half_extents.x();
            let hy = half_extents.y();
            let hz = half_extents.z();
            let vol = 8.0 * hx * hy * hz;
            let m = (rho * vol).max(1e-9);
            let ixx = m / 3.0 * (hy * hy + hz * hz);
            let iyy = m / 3.0 * (hx * hx + hz * hz);
            let izz = m / 3.0 * (hx * hx + hy * hy);
            (m, Mat3::diag([ixx, iyy, izz]))
        }
        ColliderGeometry::Sphere { radius } => {
            let r = *radius;
            let vol = (4.0 / 3.0) * PI * r * r * r;
            let m = (rho * vol).max(1e-9);
            let i = 0.4 * m * r * r;
            (m, Mat3::diag([i, i, i]))
        }
        ColliderGeometry::Cylinder {
            radius,
            half_height,
        } => {
            let r = *radius;
            let hh = *half_height;
            let vol = 2.0 * PI * r * r * hh;
            let m = (rho * vol).max(1e-9);
            let ixy = m / 12.0 * (3.0 * r * r + 4.0 * hh * hh);
            let izz = 0.5 * m * r * r;
            (m, Mat3::diag([ixy, ixy, izz]))
        }
        ColliderGeometry::Capsule {
            radius,
            half_height,
        } => {
            let r = *radius;
            let hh = *half_height;
            let v_cyl = 2.0 * PI * r * r * hh;
            let v_sph = (4.0 / 3.0) * PI * r * r * r;
            let m_cyl = rho * v_cyl;
            let m_sph = rho * v_sph;
            let m = (m_cyl + m_sph).max(1e-9);
            // Cylinder + two hemispheres shifted by +/- (hh + 3r/8) along Z
            let i_cyl_xy = m_cyl / 12.0 * (3.0 * r * r + 4.0 * hh * hh);
            let i_cyl_z = 0.5 * m_cyl * r * r;
            let i_sph_c = 0.4 * m_sph * r * r;
            let shift = hh + 0.375 * r;
            let ixy = i_cyl_xy + i_sph_c + m_sph * (shift * shift - (0.375 * r) * (0.375 * r));
            let izz = i_cyl_z + i_sph_c;
            (m, Mat3::diag([ixy, ixy, izz]))
        }
        ColliderGeometry::TriMesh { vertices, .. }
        | ColliderGeometry::ConvexHull { points: vertices } => {
            if vertices.is_empty() {
                return (1.0, Mat3::diag([1e-2, 1e-2, 1e-2]));
            }
            let mut lo = vertices[0];
            let mut hi = vertices[0];
            for &v in &vertices[1..] {
                for k in 0..3 {
                    lo[k] = lo[k].min(v[k]);
                    hi[k] = hi[k].max(v[k]);
                }
            }
            let hx = (0.5 * (hi[0] - lo[0])).max(1e-3);
            let hy = (0.5 * (hi[1] - lo[1])).max(1e-3);
            let hz = (0.5 * (hi[2] - lo[2])).max(1e-3);
            let m = (rho * 8.0 * hx * hy * hz).max(1e-9);
            let ixx = m / 3.0 * (hy * hy + hz * hz);
            let iyy = m / 3.0 * (hx * hx + hz * hz);
            let izz = m / 3.0 * (hx * hx + hy * hy);
            (m, Mat3::diag([ixx, iyy, izz]))
        }
        ColliderGeometry::ExternalMesh { .. } => (1.0, Mat3::diag([1e-2, 1e-2, 1e-2])),
    }
}

fn shape_bounding_radius(geom: &ColliderGeometry) -> f64 {
    match geom {
        ColliderGeometry::Sphere { radius } => *radius,
        ColliderGeometry::Box { half_extents } => half_extents.norm(),
        ColliderGeometry::Cylinder {
            radius,
            half_height,
        } => (radius * radius + half_height * half_height).sqrt(),
        ColliderGeometry::Capsule {
            radius,
            half_height,
        } => radius + half_height,
        ColliderGeometry::TriMesh { vertices, .. }
        | ColliderGeometry::ConvexHull { points: vertices } => vertices
            .iter()
            .map(|v| v.norm())
            .fold(0.0_f64, f64::max),
        ColliderGeometry::ExternalMesh { .. } => 0.0,
    }
}

fn geom_prim_to_collider(
    prim: &UsdPrim,
    scale: [f64; 3],
    unit_scale: f64,
) -> Option<(ColliderGeometry, Mat3)> {
    let sx = scale[0].abs().max(1e-6);
    let sy = scale[1].abs().max(1e-6);
    let sz = scale[2].abs().max(1e-6);
    match prim.type_name.as_str() {
        "Cube" => {
            let size = prim
                .get_prop(&["size"])
                .and_then(UsdValue::as_f64)
                .unwrap_or(2.0)
                * unit_scale;
            let he = Vec3::new(
                (0.5 * size * sx).max(1e-6),
                (0.5 * size * sy).max(1e-6),
                (0.5 * size * sz).max(1e-6),
            );
            Some((ColliderGeometry::Box { half_extents: he }, Mat3::IDENTITY))
        }
        "Sphere" => {
            let r = prim
                .get_prop(&["radius"])
                .and_then(UsdValue::as_f64)
                .unwrap_or(1.0)
                * unit_scale
                * sx.max(sy).max(sz);
            Some((ColliderGeometry::Sphere { radius: r.max(1e-6) }, Mat3::IDENTITY))
        }
        "Capsule" => {
            let r = prim
                .get_prop(&["radius"])
                .and_then(UsdValue::as_f64)
                .unwrap_or(0.5)
                * unit_scale;
            let h = prim
                .get_prop(&["height"])
                .and_then(UsdValue::as_f64)
                .unwrap_or(1.0)
                * unit_scale;
            let ax = prim
                .get_prop(&["axis"])
                .and_then(UsdValue::as_str)
                .unwrap_or("Z")
                .to_ascii_uppercase();
            let extra_r = axis_align_z_to_token(&ax);
            let (r_sc, h_sc) = match ax.as_str() {
                "X" => (r * sy.max(sz), h * sx),
                "Y" => (r * sx.max(sz), h * sy),
                _ => (r * sx.max(sy), h * sz),
            };
            Some((
                ColliderGeometry::Capsule {
                    radius: r_sc.max(1e-6),
                    half_height: (0.5 * h_sc).max(1e-6),
                },
                extra_r,
            ))
        }
        "Cylinder" => {
            let r = prim
                .get_prop(&["radius"])
                .and_then(UsdValue::as_f64)
                .unwrap_or(1.0)
                * unit_scale;
            let h = prim
                .get_prop(&["height"])
                .and_then(UsdValue::as_f64)
                .unwrap_or(2.0)
                * unit_scale;
            let ax = prim
                .get_prop(&["axis"])
                .and_then(UsdValue::as_str)
                .unwrap_or("Z")
                .to_ascii_uppercase();
            let extra_r = axis_align_z_to_token(&ax);
            let (r_sc, h_sc) = match ax.as_str() {
                "X" => (r * sy.max(sz), h * sx),
                "Y" => (r * sx.max(sz), h * sy),
                _ => (r * sx.max(sy), h * sz),
            };
            Some((
                ColliderGeometry::Cylinder {
                    radius: r_sc.max(1e-6),
                    half_height: (0.5 * h_sc).max(1e-6),
                },
                extra_r,
            ))
        }
        "Mesh" => {
            let scale_m = [
                [scale[0], 0.0, 0.0, 0.0],
                [0.0, scale[1], 0.0, 0.0],
                [0.0, 0.0, scale[2], 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ];
            let md = extract_mesh_prim(prim, unit_scale, Some(&scale_m));
            if md.vertices.is_empty() || md.indices.is_empty() {
                return None;
            }
            let vertices: Vec<Vec3> = md.vertices.into_iter().map(Vec3).collect();
            Some((
                ColliderGeometry::TriMesh {
                    vertices,
                    indices: md.indices,
                },
                Mat3::IDENTITY,
            ))
        }
        _ => None,
    }
}

/// Convert a parsed [`UsdSceneAsset`] (rigid bodies with `PhysicsMassAPI`/geometry inertia,
/// colliders, and `UsdPhysics*Joint` constraints) into a validated [`RigidFlexGraph`].
pub fn usda_to_rigid_flex_graph(
    asset: &UsdSceneAsset,
    opts: &UsdaGraphOptions,
) -> Result<RigidFlexGraph, UsdaError> {
    let all_prims = asset.all_prims();
    if all_prims.is_empty() {
        return Err(UsdaError::InvalidScene("OpenUSD scene contains no prims".into()));
    }
    let prim_map: BTreeMap<&str, &UsdPrim> =
        all_prims.iter().map(|&p| (p.path.as_str(), p)).collect();

    // 1. Collect rigid body prims (explicit PhysicsRigidBodyAPI + any prim referenced by a joint).
    let mut rb_prims: Vec<&UsdPrim> = Vec::new();
    let mut rb_set: HashSet<String> = HashSet::new();
    for &p in &all_prims {
        if p.has_api(&["PhysicsRigidBodyAPI", "UsdPhysicsRigidBodyAPI"])
            && rb_set.insert(p.path.clone())
        {
            rb_prims.push(p);
        }
    }
    for j in &asset.joints {
        for opt_path in [&j.body0_path, &j.body1_path] {
            if let Some(ref bp) = opt_path {
                if let Some(&p) = prim_map.get(bp.as_str()) {
                    if rb_set.insert(p.path.clone()) {
                        rb_prims.push(p);
                    }
                }
            }
        }
    }
    if rb_prims.is_empty() {
        let fallback = all_prims
            .iter()
            .copied()
            .find(|p| p.has_api(&["PhysicsArticulationRootAPI", "UsdPhysicsArticulationRootAPI"]))
            .or_else(|| {
                asset
                    .root_prims
                    .iter()
                    .find(|p| !matches!(p.type_name.as_str(), "PhysicsScene" | "Material"))
            })
            .unwrap_or(all_prims[0]);
        rb_set.insert(fallback.path.clone());
        rb_prims.push(fallback);
    }

    // 2. Identify fixed-to-world links and internal joints connecting distinct rigid bodies.
    let mut fixed_to_world: HashSet<String> = HashSet::new();
    let mut child_has_parent: HashSet<String> = HashSet::new();
    let mut internal_joints: Vec<(&UsdJointSpec, &str, &str)> = Vec::new();
    for j in &asset.joints {
        let b0 = j.body0_path.as_deref();
        let b1 = j.body1_path.as_deref();
        let b0_in = b0.map(|p| rb_set.contains(p)).unwrap_or(false);
        let b1_in = b1.map(|p| rb_set.contains(p)).unwrap_or(false);
        if !b0_in && b1_in {
            if j.kind == UsdJointKind::Fixed {
                if let Some(p1) = b1 {
                    fixed_to_world.insert(p1.to_string());
                }
            }
            continue;
        }
        if let (Some(p0), Some(p1)) = (b0, b1) {
            if b0_in && b1_in && p0 != p1 {
                internal_joints.push((j, p0, p1));
                if j.kind != UsdJointKind::Distance {
                    child_has_parent.insert(p1.to_string());
                }
            }
        }
    }

    // Order root bodies first so body 0 is the kinematic root.
    let mut ordered_rbs: Vec<&UsdPrim> = rb_prims
        .iter()
        .copied()
        .filter(|p| !child_has_parent.contains(&p.path))
        .collect();
    ordered_rbs.extend(
        rb_prims
            .iter()
            .copied()
            .filter(|p| child_has_parent.contains(&p.path)),
    );
    let path_to_bid: BTreeMap<&str, usize> = ordered_rbs
        .iter()
        .enumerate()
        .map(|(i, p)| (p.path.as_str(), i))
        .collect();

    // 3. Build RigidBodySpec + MeshColliderSpec entries
    let unit_scale = asset.meters_per_unit;
    let mut bodies = Vec::with_capacity(ordered_rbs.len());
    let mut mesh_colliders = Vec::new();

    for (bid, bp) in ordered_rbs.iter().enumerate() {
        let w_m = asset.world_transforms.get(&bp.path).copied().unwrap_or(EYE4);
        let (pos, rot_m, _) = decompose_mat4(&w_m);
        let rot_q = Quat::from_mat3(rot_m);
        let inv_w_m = mat4_inv_affine(&w_m).unwrap_or(EYE4);

        // Gather geometry prims belonging to this rigid body (stopping at child rigid bodies).
        let mut geom_prims: Vec<&UsdPrim> = Vec::new();
        fn collect_geoms<'a>(
            cur: &'a UsdPrim,
            owner_path: &str,
            rb_set: &HashSet<String>,
            out: &mut Vec<&'a UsdPrim>,
        ) {
            if cur.path != owner_path && rb_set.contains(&cur.path) {
                return;
            }
            if matches!(
                cur.type_name.as_str(),
                "Cube" | "Sphere" | "Capsule" | "Cylinder" | "Mesh"
            ) {
                out.push(cur);
            }
            for ch in &cur.children {
                collect_geoms(ch, owner_path, rb_set, out);
            }
        }
        collect_geoms(bp, &bp.path, &rb_set, &mut geom_prims);

        let any_explicit_col = geom_prims
            .iter()
            .any(|g| g.has_api(&["PhysicsCollisionAPI", "UsdPhysicsCollisionAPI"]));

        let mut body_shapes: Vec<(ColliderGeometry, Vec3, Mat3)> = Vec::new();
        for gp in geom_prims {
            let enabled = gp
                .get_prop(&["physics:collisionEnabled"])
                .and_then(UsdValue::as_bool)
                .unwrap_or(true);
            if !enabled {
                continue;
            }
            let is_col = gp.has_api(&["PhysicsCollisionAPI", "UsdPhysicsCollisionAPI"])
                || (bp.has_api(&["PhysicsCollisionAPI", "UsdPhysicsCollisionAPI"])
                    && gp.path == bp.path)
                || !any_explicit_col;
            if !is_col {
                continue;
            }
            let gw_m = asset.world_transforms.get(&gp.path).copied().unwrap_or(w_m);
            let rel_m = mat4_mul(&inv_w_m, &gw_m);
            let (g_pos, g_rot, g_scale) = decompose_mat4(&rel_m);
            if let Some((geom, extra_r)) = geom_prim_to_collider(gp, g_scale, unit_scale) {
                let local_r = g_rot.mul_mat(extra_r);
                let local_q = Quat::from_mat3(polar_so3(local_r));
                mesh_colliders.push(MeshColliderSpec {
                    id: mesh_colliders.len(),
                    name: format!("{}_{}", bp.name, gp.name),
                    body_id: Some(bid),
                    local_pose: Se3::new(g_pos, local_q),
                    geometry: geom.clone(),
                    material_profile_id: 0,
                    solref_imp: None,
                    margin: 0.0,
                    collision_group: u32::MAX,
                    collision_mask: u32::MAX,
                });
                body_shapes.push((geom, g_pos, local_r));
            }
        }

        // Mass & inertia from UsdPhysicsMassAPI or geometry fallback
        let density = bp
            .get_prop(&["physics:density"])
            .and_then(UsdValue::as_f64)
            .unwrap_or(opts.default_density);
        let com_local = bp
            .get_prop(&["physics:centerOfMass"])
            .and_then(UsdValue::as_vec3)
            .map(|c| Vec3::new(c[0] * unit_scale, c[1] * unit_scale, c[2] * unit_scale))
            .unwrap_or(Vec3::ZERO);

        let mass = if let Some(m) = bp.get_prop(&["physics:mass"]).and_then(UsdValue::as_f64) {
            m.max(opts.min_mass)
        } else if !body_shapes.is_empty() {
            body_shapes
                .iter()
                .map(|(g, _, _)| shape_mass_inertia(g, density).0)
                .sum::<f64>()
                .max(opts.min_mass)
        } else {
            1.0
        };

        let inertia = if let Some(di) = bp
            .get_prop(&["physics:diagonalInertia"])
            .and_then(UsdValue::as_vec3)
        {
            let us2 = unit_scale * unit_scale;
            let mut i_mat = Mat3::diag([
                (di[0] * us2).max(1e-7),
                (di[1] * us2).max(1e-7),
                (di[2] * us2).max(1e-7),
            ]);
            if let Some(pa) = bp
                .get_prop(&["physics:principalAxes"])
                .and_then(UsdValue::as_vec4)
            {
                let rp = quat_wxyz_to_fg(pa).to_mat3();
                i_mat = rp.mul_mat(i_mat).mul_mat(rp.transpose()).symmetrize();
            }
            i_mat.project_spd(1e-7)
        } else if let Some((first_geom, _, _)) = body_shapes.first() {
            let (m_u, i_u) = shape_mass_inertia(first_geom, 1.0);
            (i_u * (mass / m_u.max(1e-12))).project_spd(1e-7)
        } else {
            let d = (0.01 * mass).max(1e-4);
            Mat3::diag([d, d, d])
        };

        let collision_radius = body_shapes
            .iter()
            .map(|(g, gpos, _)| gpos.norm() + shape_bounding_radius(g))
            .fold(0.0_f64, f64::max);

        let is_root = !child_has_parent.contains(&bp.path);
        let kinematic = bp
            .get_prop(&["physics:kinematicEnabled"])
            .and_then(UsdValue::as_bool)
            .unwrap_or(false);
        let is_fixed = if is_root {
            opts.fixed_base
                .unwrap_or_else(|| kinematic || fixed_to_world.contains(&bp.path))
        } else {
            kinematic || fixed_to_world.contains(&bp.path)
        };

        bodies.push(RigidBodySpec {
            id: bid,
            name: bp.name.clone(),
            is_fixed,
            mass,
            inertia,
            com_local,
            rest_pose: Se3::new(pos, rot_q),
            collision_radius,
            rayleigh_alpha: 0.01,
            tags: vec!["usda".to_string()],
        });
    }

    // 4. Convert joints into JointEdgeSpec
    let mut joints = Vec::with_capacity(internal_joints.len());
    let mut next_aid = 0usize;
    for (j, b0_path, b1_path) in internal_joints {
        let body_a = path_to_bid[b0_path];
        let body_b = path_to_bid[b1_path];
        let q_j0 = quat_wxyz_to_fg(j.local_rot0_wxyz);
        let q_j1 = quat_wxyz_to_fg(j.local_rot1_wxyz);
        let q_rel = q_j0.mul(q_j1.conj()).normalized();
        let axis_parent = q_j0.rotate(axis_token_to_vec(&j.axis)).normalized();
        let lp0 = Vec3(j.local_pos0);
        let lp1 = Vec3(j.local_pos1);

        let kp = if j.stiffness > 0.0 {
            j.stiffness
        } else {
            opts.default_kp
        };
        let kd = if j.damping > 0.0 {
            j.damping
        } else {
            opts.default_kd
        };
        let limits = match (j.lower_limit, j.upper_limit) {
            (Some(lo), Some(hi)) if lo.is_finite() && hi.is_finite() => Some([lo, hi]),
            _ => None,
        };

        let (joint_type, actuator_id, j_kp, j_kd, torque_limit) = match j.kind {
            UsdJointKind::Revolute => {
                let aid = if j.actuated {
                    let id = next_aid;
                    next_aid += 1;
                    Some(id)
                } else {
                    None
                };
                (
                    JointType::Revolute {
                        axis_local_a: axis_parent,
                        anchor_a: lp0,
                        anchor_b: lp1,
                        pos_stiffness: opts.default_pos_stiffness,
                        pos_damping: opts.default_pos_damping,
                        align_stiffness: opts.default_align_stiffness,
                        align_damping: opts.default_align_damping,
                    },
                    aid,
                    kp,
                    kd,
                    j.max_force,
                )
            }
            UsdJointKind::Prismatic => {
                let aid = if j.actuated {
                    let id = next_aid;
                    next_aid += 1;
                    Some(id)
                } else {
                    None
                };
                (
                    JointType::Prismatic {
                        axis_local_a: axis_parent,
                        anchor_a: lp0,
                        anchor_b: lp1,
                        perp_stiffness: opts.default_pos_stiffness,
                        perp_damping: opts.default_pos_damping,
                    },
                    aid,
                    kp,
                    kd,
                    j.max_force,
                )
            }
            UsdJointKind::Spherical => (
                JointType::Spherical {
                    anchor_a: lp0,
                    anchor_b: lp1,
                    pos_stiffness: opts.default_pos_stiffness,
                    pos_damping: opts.default_pos_damping,
                },
                None,
                0.0,
                0.0,
                0.0,
            ),
            UsdJointKind::Fixed => {
                let rel_pos = lp0 - q_rel.rotate(lp1);
                (
                    JointType::Weld {
                        rel_pose: Se3::new(rel_pos, q_rel),
                        pos_stiffness: opts.default_pos_stiffness,
                        rot_stiffness: opts.default_rot_stiffness,
                    },
                    None,
                    0.0,
                    0.0,
                    0.0,
                )
            }
            UsdJointKind::Distance => {
                let (rest_length, compression_allowed) = match (j.min_distance, j.max_distance) {
                    (Some(mn), Some(mx)) => (0.5 * (mn + mx), true),
                    (None, Some(mx)) => (mx, false),
                    (Some(mn), None) => (mn, true),
                    (None, None) => {
                        let pa = bodies[body_a].rest_pose.transform_point(lp0);
                        let pb = bodies[body_b].rest_pose.transform_point(lp1);
                        ((pb - pa).norm(), true)
                    }
                };
                (
                    JointType::CableSpring {
                        anchor_a: lp0,
                        anchor_b: lp1,
                        rest_length: rest_length.max(0.0),
                        stiffness: kp,
                        damping: kd,
                        compression_allowed,
                    },
                    None,
                    kp,
                    kd,
                    j.max_force,
                )
            }
        };

        joints.push(JointEdgeSpec {
            id: joints.len(),
            name: j.name.clone(),
            body_a,
            body_b,
            joint_type,
            actuator_id,
            kp: j_kp,
            kd: j_kd,
            torque_limit,
            speed_limit: 30.0,
            static_friction: 0.0,
            deadband: 0.0,
            limits,
            implicit_coupling: true,
            solref_imp: None,
        });
    }

    let graph = RigidFlexGraph {
        name: asset.name.clone(),
        gravity: Vec3(asset.gravity),
        bodies,
        joints,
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

    const SAMPLE_ARTICULATION_USDA: &str = r#"#usda 1.0
(
    defaultPrim = "ArmRobot"
    metersPerUnit = 1
    upAxis = "Z"
)

def PhysicsScene "PhysicsScene"
{
    vector3f physics:gravityDirection = (0, 0, -1)
    float physics:gravityMagnitude = 9.81
}

def Xform "ArmRobot" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
)
{
    def Scope "Looks"
    {
        def Material "BrushedSteel"
        {
            float physics:staticFriction = 0.75
            float physics:dynamicFriction = 0.65
            float physics:restitution = 0.1
            def Shader "PreviewSurface"
            {
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor = (0.72, 0.74, 0.78)
                float inputs:metallic = 0.85
                float inputs:roughness = 0.28
                float inputs:opacity = 1.0
            }
        }
    }

    def Xform "base_link" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        double3 xformOp:translate = (0, 0, 0.5)
        quatf xformOp:orient = (1, 0, 0, 0)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient"]
        bool physics:kinematicEnabled = true
        float physics:mass = 4.5
        float3 physics:diagonalInertia = (0.08, 0.08, 0.05)

        def Cube "base_col" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double size = 0.4
            rel material:binding = </ArmRobot/Looks/BrushedSteel>
        }
    }

    def Xform "arm_link" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        double3 xformOp:translate = (0.5, 0, 0.5)
        float xformOp:rotateZ = 90
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"]
        float physics:mass = 1.25
        float3 physics:diagonalInertia = (0.02, 0.03, 0.03)

        def Capsule "arm_col" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 0.05
            double height = 0.6
            uniform token axis = "X"
        }
    }

    def Xform "slider_link" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        double3 xformOp:translate = (0.5, 0.4, 0.5)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        float physics:mass = 0.6

        def Sphere "slider_col" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 0.08
        }
    }

    def Xform "tip_link" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI"]
    )
    {
        double3 xformOp:translate = (0.5, 0.7, 0.5)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Mesh "tip_mesh" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            point3f[] points = [(0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.1)]
            int[] faceVertexCounts = [3, 3, 3, 3]
            int[] faceVertexIndices = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]
            rel material:binding = </ArmRobot/Looks/BrushedSteel>
        }
    }

    def PhysicsRevoluteJoint "shoulder_rev" (
        prepend apiSchemas = ["PhysicsDriveAPI:angular"]
    )
    {
        rel physics:body0 = </ArmRobot/base_link>
        rel physics:body1 = </ArmRobot/arm_link>
        uniform token physics:axis = "Z"
        point3f physics:localPos0 = (0.2, 0, 0)
        point3f physics:localPos1 = (-0.3, 0, 0)
        float physics:lowerLimit = -90
        float physics:upperLimit = 90
        float drive:angular:physics:stiffness = 45.0
        float drive:angular:physics:damping = 2.5
        float drive:angular:physics:maxForce = 12.0
    }

    def PhysicsPrismaticJoint "boom_pris" (
        prepend apiSchemas = ["PhysicsDriveAPI:linear"]
    )
    {
        rel physics:body0 = </ArmRobot/arm_link>
        rel physics:body1 = </ArmRobot/slider_link>
        uniform token physics:axis = "X"
        point3f physics:localPos0 = (0.3, 0, 0)
        point3f physics:localPos1 = (0, 0, 0)
        float physics:lowerLimit = 0.0
        float physics:upperLimit = 0.35
        float drive:linear:physics:stiffness = 120.0
        float drive:linear:physics:damping = 6.0
        float drive:linear:physics:maxForce = 50.0
    }

    def PhysicsSphericalJoint "wrist_sph"
    {
        rel physics:body0 = </ArmRobot/slider_link>
        rel physics:body1 = </ArmRobot/tip_link>
        point3f physics:localPos0 = (0.1, 0, 0)
        point3f physics:localPos1 = (0, 0, 0)
    }

    def PhysicsDistanceJoint "tendon_limit"
    {
        rel physics:body0 = </ArmRobot/base_link>
        rel physics:body1 = </ArmRobot/tip_link>
        float physics:minDistance = 0.2
        float physics:maxDistance = 1.0
        float physics:stiffness = 80.0
        float physics:damping = 1.5
    }
}
"#;

    #[test]
    fn parses_multi_link_usda_articulation_and_converts_graph() {
        let asset = parse_usda_str(SAMPLE_ARTICULATION_USDA).expect("parse USDA");
        assert_eq!(asset.name, "ArmRobot");
        assert_eq!(asset.up_axis, "Z");
        assert!((asset.meters_per_unit - 1.0).abs() < 1e-12);
        assert!((asset.gravity[2] + 9.81).abs() < 1e-12);

        // Material checks
        let mat = asset
            .materials
            .get("/ArmRobot/Looks/BrushedSteel")
            .expect("material present");
        assert!((mat.diffuse_color[0] - 0.72).abs() < 1e-12);
        assert!((mat.metallic - 0.85).abs() < 1e-12);
        assert!((mat.roughness - 0.28).abs() < 1e-12);
        assert!((mat.dynamic_friction - 0.65).abs() < 1e-12);
        assert!((mat.restitution - 0.1).abs() < 1e-12);

        // Shape kinds check
        assert_eq!(
            asset.get_prim("/ArmRobot/base_link/base_col").unwrap().shape_kind(),
            Some(UsdShapeKind::Cube)
        );
        assert_eq!(
            asset.get_prim("/ArmRobot/arm_link/arm_col").unwrap().shape_kind(),
            Some(UsdShapeKind::Capsule)
        );
        assert_eq!(
            asset.get_prim("/ArmRobot/slider_link/slider_col").unwrap().shape_kind(),
            Some(UsdShapeKind::Sphere)
        );
        assert_eq!(
            asset.get_prim("/ArmRobot/tip_link/tip_mesh").unwrap().shape_kind(),
            Some(UsdShapeKind::Mesh)
        );

        // Mesh check (tetrahedron: 4 verts, 4 tris)
        assert_eq!(asset.meshes.len(), 1);
        assert_eq!(asset.meshes[0].vertices.len(), 4);
        assert_eq!(asset.meshes[0].indices.len(), 4);
        assert_eq!(asset.meshes[0].material_path, "/ArmRobot/Looks/BrushedSteel");

        // Joint specs check
        assert_eq!(asset.joints.len(), 4);
        assert_eq!(asset.joints[0].kind, UsdJointKind::Revolute);
        assert_eq!(asset.joints[1].kind, UsdJointKind::Prismatic);
        assert_eq!(asset.joints[2].kind, UsdJointKind::Spherical);
        assert_eq!(asset.joints[3].kind, UsdJointKind::Distance);

        // Convert to RigidFlexGraph and validate
        let graph = usda_to_rigid_flex_graph(&asset, &UsdaGraphOptions::default())
            .expect("convert USDA to RigidFlexGraph");
        assert_eq!(graph.bodies.len(), 4);
        assert_eq!(graph.joints.len(), 4);
        assert_eq!(graph.mesh_colliders.len(), 4);

        let base = &graph.bodies[0];
        assert_eq!(base.name, "base_link");
        assert!(base.is_fixed);
        assert!((base.mass - 4.5).abs() < 1e-12);
        assert!((base.inertia.0[0][0] - 0.08).abs() < 1e-12);
        assert!((base.rest_pose.pos.z() - 0.5).abs() < 1e-12);

        let arm = &graph.bodies[1];
        assert_eq!(arm.name, "arm_link");
        assert!(!arm.is_fixed);
        assert!((arm.mass - 1.25).abs() < 1e-12);
        assert!((arm.rest_pose.pos.x() - 0.5).abs() < 1e-12);
        // rotateZ(90 deg) maps local +X to +Y
        let rotated_x = arm.rest_pose.rot.rotate(Vec3::EX);
        assert!(rotated_x.x().abs() < 1e-12);
        assert!((rotated_x.y() - 1.0).abs() < 1e-12);

        let slider = &graph.bodies[2];
        assert!((slider.mass - 0.6).abs() < 1e-12);

        // Check converted JointType variants and angular limit rad conversion
        match graph.joints[0].joint_type {
            JointType::Revolute { axis_local_a, .. } => {
                assert!((axis_local_a.z() - 1.0).abs() < 1e-12);
            }
            other => panic!("expected Revolute, got {other:?}"),
        }
        let rev_lim = graph.joints[0].limits.expect("revolute limits");
        assert!((rev_lim[0] + 0.5 * PI).abs() < 1e-12);
        assert!((rev_lim[1] - 0.5 * PI).abs() < 1e-12);
        assert!((graph.joints[0].kp - 45.0).abs() < 1e-12);

        assert!(matches!(graph.joints[1].joint_type, JointType::Prismatic { .. }));
        assert_eq!(graph.joints[1].limits, Some([0.0, 0.35]));
        assert!(matches!(graph.joints[2].joint_type, JointType::Spherical { .. }));
        match graph.joints[3].joint_type {
            JointType::CableSpring {
                rest_length,
                compression_allowed,
                ..
            } => {
                assert!((rest_length - 0.6).abs() < 1e-12);
                assert!(compression_allowed);
            }
            other => panic!("expected CableSpring for Distance joint, got {other:?}"),
        }
    }

    #[test]
    fn rejects_binary_pxr_usdc_and_usdz_gracefully() {
        let mut fake_usdc = b"PXR-USDC".to_vec();
        fake_usdc.extend_from_slice(&[0u8; 32]);
        let dir = std::env::temp_dir().join(format!("fg_usda_bin_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let usdc_path = dir.join("model.usdc");
        std::fs::write(&usdc_path, &fake_usdc).expect("write fake usdc");
        let err = load_usda_file(&usdc_path).expect_err("must reject binary usdc");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(matches!(err, UsdaError::BinaryUnsupported(_)));
        assert!(err.to_string().contains("PXR-USDC"));

        let str_err = parse_usda_str("PXR-USDC\x00\x00").expect_err("must reject binary str");
        assert!(matches!(str_err, UsdaError::BinaryUnsupported(_)));
    }

    #[test]
    fn handles_y_up_axis_meters_per_unit_and_fixed_joint() {
        let usda = r#"#usda 1.0
(
    defaultPrim = "Rig"
    metersPerUnit = 0.01
    upAxis = "Y"
)
def Xform "Rig"
{
    def Xform "body_a" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        double3 xformOp:translate = (0, 100, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        float physics:mass = 2.0
        def Cylinder "cyl" (
            prepend apiSchemas = ["PhysicsCollisionAPI"]
        )
        {
            double radius = 10
            double height = 40
            uniform token axis = "Y"
        }
    }
    def Xform "body_b" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {
        double3 xformOp:translate = (50, 100, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
        float physics:mass = 1.0
    }
    def PhysicsFixedJoint "ground_weld"
    {
        rel physics:body1 = </Rig/body_a>
    }
    def PhysicsFixedJoint "link_weld"
    {
        rel physics:body0 = </Rig/body_a>
        rel physics:body1 = </Rig/body_b>
        point3f physics:localPos0 = (50, 0, 0)
        point3f physics:localPos1 = (0, 0, 0)
    }
}
"#;
        let asset = parse_usda_str(usda).expect("parse y-up cm usda");
        let graph = usda_to_rigid_flex_graph(&asset, &UsdaGraphOptions::default())
            .expect("convert y-up cm graph");
        assert_eq!(graph.bodies.len(), 2);
        assert!(graph.bodies[0].is_fixed); // welded to world
        // (0, 100cm, 0) -> (0, 1m, 0) -> Rx(+90 deg) -> (0, 0, 1m)
        assert!((graph.bodies[0].rest_pose.pos.z() - 1.0).abs() < 1e-12);
        assert_eq!(graph.joints.len(), 1);
        assert!(matches!(graph.joints[0].joint_type, JointType::Weld { .. }));
        match &graph.mesh_colliders[0].geometry {
            ColliderGeometry::Cylinder {
                radius,
                half_height,
            } => {
                assert!((radius - 0.1).abs() < 1e-12);
                assert!((half_height - 0.2).abs() < 1e-12);
            }
            other => panic!("expected Cylinder collider, got {other:?}"),
        }
    }
}
