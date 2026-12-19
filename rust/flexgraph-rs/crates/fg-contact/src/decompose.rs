//! Pure-Rust concave triangle-mesh convex decomposition, AABB, and PCA OBB fitting.
//!
//! Direct zero-dependency port of `flexgraph.collision.decompose` (exact Jordan-parity
//! Z-column ray voxelization, surface fallback for open thin shells, greedy
//! maximal-inscribed-box partitioning via 2D histogram largest-rectangle, and
//! concavity-minimizing adjacent cluster merging without cavity bridging), paired with
//! pure-Rust incremental 3D convex hull construction matching `flexgraph.collision.shapes`.

use crate::narrowphase::NpShape;
use fg_math::{Mat3, Quat, Se3, Vec3};
use serde::{Deserialize, Serialize};

#[inline]
fn vec3_is_finite(v: Vec3) -> bool {
    v.x().is_finite() && v.y().is_finite() && v.z().is_finite()
}

/// Axis-aligned bounding box `[min, max]` in FP64.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshAabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl MeshAabb {
    #[inline]
    pub fn center(&self) -> Vec3 {
        0.5 * (self.min + self.max)
    }

    #[inline]
    pub fn extents(&self) -> Vec3 {
        self.max - self.min
    }

    #[inline]
    pub fn half_extents(&self) -> Vec3 {
        0.5 * (self.max - self.min)
    }

    #[inline]
    pub fn volume(&self) -> f64 {
        let e = self.extents();
        e.x().max(0.0) * e.y().max(0.0) * e.z().max(0.0)
    }

    #[inline]
    pub fn contains(&self, p: Vec3) -> bool {
        p.x() >= self.min.x()
            && p.x() <= self.max.x()
            && p.y() >= self.min.y()
            && p.y() <= self.max.y()
            && p.z() >= self.min.z()
            && p.z() <= self.max.z()
    }

    #[inline]
    pub fn union(&self, other: &Self) -> Self {
        Self {
            min: Vec3::new(
                self.min.x().min(other.min.x()),
                self.min.y().min(other.min.y()),
                self.min.z().min(other.min.z()),
            ),
            max: Vec3::new(
                self.max.x().max(other.max.x()),
                self.max.y().max(other.max.y()),
                self.max.z().max(other.max.z()),
            ),
        }
    }
}

/// Compute the tight axis-aligned bounding box over all finite vertices in `vertices`.
/// Returns `None` if no finite vertices exist.
pub fn compute_mesh_aabb(vertices: &[Vec3]) -> Option<MeshAabb> {
    let mut lo = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut hi = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    let mut found = false;
    for &v in vertices {
        if !vec3_is_finite(v) {
            continue;
        }
        found = true;
        lo = Vec3::new(lo.x().min(v.x()), lo.y().min(v.y()), lo.z().min(v.z()));
        hi = Vec3::new(hi.x().max(v.x()), hi.y().max(v.y()), hi.z().max(v.z()));
    }
    if found {
        Some(MeshAabb { min: lo, max: hi })
    } else {
        None
    }
}

/// Principal-Component-Analysis oriented bounding box (OBB).
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PcaObb {
    /// Center of the tight oriented box in input world/mesh frame.
    pub center: Vec3,
    /// Right-handed orthonormal basis columns sorted by descending covariance eigenvalue.
    pub rotation: Mat3,
    /// Box half-extents along the 3 columns of `rotation`.
    pub half_extents: Vec3,
    /// Sample covariance eigenvalues sorted descending (`eigenvalues[0] >= [1] >= [2]`).
    pub eigenvalues: [f64; 3],
}

impl PcaObb {
    /// Volume of the oriented bounding box (`8 * hx * hy * hz`).
    #[inline]
    pub fn volume(&self) -> f64 {
        8.0 * self.half_extents.x() * self.half_extents.y() * self.half_extents.z()
    }

    /// World-space SE(3) pose of the OBB center frame.
    #[inline]
    pub fn to_se3(&self) -> Se3 {
        Se3::new(self.center, Quat::from_mat3(self.rotation))
    }

    /// The 8 world-space corners of this oriented box.
    pub fn corners(&self) -> [Vec3; 8] {
        let h = self.half_extents;
        let mut out = [Vec3::ZERO; 8];
        for i in 0..8 {
            let local = Vec3::new(
                if (i & 1) != 0 { h.x() } else { -h.x() },
                if (i & 2) != 0 { h.y() } else { -h.y() },
                if (i & 4) != 0 { h.z() } else { -h.z() },
            );
            out[i] = self.center + self.rotation.mul_vec(local);
        }
        out
    }

    /// Convert to an [`NpShape::Box`] with pose `self.to_se3()`.
    #[inline]
    pub fn to_np_box(&self) -> (NpShape, Se3) {
        (NpShape::box_shape(self.half_extents), self.to_se3())
    }
}

/// Fit a tight oriented bounding box to a point cloud via covariance PCA.
/// Returns `None` if `points` contains no finite points.
pub fn pca_obb_fit(points: &[Vec3]) -> Option<PcaObb> {
    let mut sum = Vec3::ZERO;
    let mut count = 0usize;
    for &p in points {
        if vec3_is_finite(p) {
            sum += p;
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }
    let mu = sum / (count as f64);

    let mut cov = [[0.0_f64; 3]; 3];
    for &p in points {
        if !vec3_is_finite(p) {
            continue;
        }
        let d = p - mu;
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] += d[i] * d[j];
            }
        }
    }
    let inv_n = 1.0 / (count as f64);
    for i in 0..3 {
        for j in 0..3 {
            cov[i][j] *= inv_n;
        }
    }

    let (raw_evals, raw_evecs) = Mat3(cov).sym_eigen();
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| {
        raw_evals[b]
            .partial_cmp(&raw_evals[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let evals = [
        raw_evals[order[0]].max(0.0),
        raw_evals[order[1]].max(0.0),
        raw_evals[order[2]].max(0.0),
    ];
    let c0 = raw_evecs.col(order[0]).normalized_or(Vec3::EX);
    let c1 = raw_evecs.col(order[1]).normalized_or(Vec3::EY);
    let mut c2 = raw_evecs.col(order[2]).normalized_or(Vec3::EZ);
    if c0.cross(c1).dot(c2) < 0.0 {
        c2 = -c2;
    }
    let rot = Mat3::from_cols(c0, c1, c2);
    let rt = rot.transpose();

    let mut q_lo = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut q_hi = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &p in points {
        if !vec3_is_finite(p) {
            continue;
        }
        let q = rt.mul_vec(p - mu);
        q_lo = Vec3::new(q_lo.x().min(q.x()), q_lo.y().min(q.y()), q_lo.z().min(q.z()));
        q_hi = Vec3::new(q_hi.x().max(q.x()), q_hi.y().max(q.y()), q_hi.z().max(q.z()));
    }
    let local_mid = 0.5 * (q_lo + q_hi);
    let half_extents = 0.5 * (q_hi - q_lo);
    Some(PcaObb {
        center: mu + rot.mul_vec(local_mid),
        rotation: rot,
        half_extents,
        eigenvalues: evals,
    })
}

/// Geometry classification of a decomposed [`ConvexPart`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConvexPartKind {
    /// Exact solid rectangular box aligned with the decomposition frame.
    Box,
    /// General convex polyhedral cluster produced by merging adjacent voxel regions.
    ConvexHull,
}

/// One convex piece produced by [`decompose_mesh_into_convex_parts`].
///
/// All vertex positions, `center`, `aabb`, and `obb` are expressed in the input mesh frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConvexPart {
    pub kind: ConvexPartKind,
    /// Volume-weighted center of mass (or box center) in input mesh frame.
    pub center: Vec3,
    /// Half-extents of the part's axis-aligned bounding box (exact box half-size for `Box`).
    pub half_extents: Vec3,
    /// Tight axis-aligned bounding box in input mesh frame.
    pub aabb: MeshAabb,
    /// Principal-component oriented bounding box fitted to the part's vertices.
    pub obb: PcaObb,
    /// Exact box or polyhedral volume.
    pub volume: f64,
    /// Convex polyhedron vertices in input mesh frame.
    pub vertices: Vec<Vec3>,
    /// Outward-oriented triangle indices into `vertices`.
    pub faces: Vec<[usize; 3]>,
}

impl ConvexPart {
    /// Convert this part to a primitive [`NpShape::Box`] and its pose
    /// (exact for `ConvexPartKind::Box`, PCA-OBB approximation for `ConvexHull`).
    pub fn to_np_box(&self) -> (NpShape, Se3) {
        match self.kind {
            ConvexPartKind::Box => (
                NpShape::box_shape(self.half_extents),
                Se3::new(self.center, Quat::IDENTITY),
            ),
            ConvexPartKind::ConvexHull => self.obb.to_np_box(),
        }
    }
}

/// Configuration for [`decompose_mesh_into_convex_parts`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshDecompConfig {
    /// Upper bound on returned convex parts (default `12`).
    pub max_parts: usize,
    /// Longest-axis voxel grid resolution (clamped to `>= 4`, default `16`).
    pub resolution: usize,
    /// Optional cap on raw maximal-box extraction (default `max(max_parts * 3, 24)`).
    pub max_raw_boxes: Option<usize>,
    /// Minimum bounding-box extent below which a mesh is treated as degenerate.
    pub min_extent: f64,
    /// Penalty multiplier for inter-cluster empty gap during concavity merging (default `4.0`).
    pub gap_penalty_scale: f64,
    /// Tie-break centroid distance weight during merging (default `1e-4`).
    pub merge_dist_weight: f64,
}

impl Default for MeshDecompConfig {
    fn default() -> Self {
        Self {
            max_parts: 12,
            resolution: 16,
            max_raw_boxes: None,
            min_extent: 1e-9,
            gap_penalty_scale: 4.0,
            merge_dist_weight: 1e-4,
        }
    }
}

// ---------------------------------------------------------------------------
// Voxelization + Maximal-Box Extraction (ported from collision/decompose.py)
// ---------------------------------------------------------------------------

/// Maximum allowed voxel grid resolution per axis in mesh convex decomposition.
pub const MAX_DECOMP_RESOLUTION: usize = 256;
/// Maximum allowed total voxels (`nx * ny * nz`) in mesh convex decomposition (`16M` bools = 16 MB).
pub const MAX_DECOMP_VOXELS: usize = 16_777_216;
/// Maximum allowed output convex parts (`config.max_parts`).
pub const MAX_DECOMP_PARTS: usize = 4_096;
/// Maximum allowed raw maximal boxes before merging.
pub const MAX_DECOMP_RAW_BOXES: usize = 16_384;

#[inline]
fn grid_idx(x: usize, y: usize, z: usize, ny: usize, nz: usize) -> usize {
    (x * ny + y) * nz + z
}

fn checked_voxel_count(dims: (usize, usize, usize)) -> Result<usize, String> {
    let (nx, ny, nz) = dims;
    let total = nx
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nz))
        .ok_or_else(|| format!("voxel grid dimensions ({nx}, {ny}, {nz}) overflow usize"))?;
    if total > MAX_DECOMP_VOXELS {
        return Err(format!(
            "voxel grid count {total} ({nx}x{ny}x{nz}) exceeds budget {MAX_DECOMP_VOXELS}"
        ));
    }
    Ok(total)
}

fn try_alloc_bool_grid(total: usize, what: &str) -> Result<Vec<bool>, String> {
    let mut v = Vec::new();
    v.try_reserve_exact(total)
        .map_err(|e| format!("failed to allocate {what} ({total} bools): {e}"))?;
    v.resize(total, false);
    Ok(v)
}

fn validate_mesh_faces(n_verts: usize, faces: &[[usize; 3]]) -> Result<(), String> {
    for (fi, tri) in faces.iter().enumerate() {
        let (i0, i1, i2) = (tri[0], tri[1], tri[2]);
        if i0 >= n_verts || i1 >= n_verts || i2 >= n_verts {
            return Err(format!(
                "face {fi} index out of bounds [{i0}, {i1}, {i2}] for {n_verts} vertices"
            ));
        }
    }
    Ok(())
}

fn voxelize_mesh_parity(
    verts: &[Vec3],
    faces: &[[usize; 3]],
    lo: Vec3,
    cell: Vec3,
    dims: (usize, usize, usize),
    scale: f64,
) -> Result<Vec<bool>, String> {
    let (nx, ny, nz) = dims;
    let total = checked_voxel_count(dims)?;
    let mut occ = try_alloc_bool_grid(total, "parity voxel grid")?;
    if cell.x() <= 1e-12 || cell.y() <= 1e-12 || cell.z() <= 1e-12 {
        return Ok(occ);
    }
    let det_eps = 1e-14 * scale * scale;
    let inv_cx = 1.0 / cell.x();
    let inv_cy = 1.0 / cell.y();

    for (fi, tri) in faces.iter().enumerate() {
        let (i0, i1, i2) = (tri[0], tri[1], tri[2]);
        if i0 >= verts.len() || i1 >= verts.len() || i2 >= verts.len() {
            return Err(format!(
                "face {fi} index out of bounds [{i0}, {i1}, {i2}] for {} vertices",
                verts.len()
            ));
        }
        let (v0, v1, v2) = (verts[i0], verts[i1], verts[i2]);
        if !vec3_is_finite(v0) || !vec3_is_finite(v1) || !vec3_is_finite(v2) {
            continue;
        }
        let e1x = v1.x() - v0.x();
        let e1y = v1.y() - v0.y();
        let e2x = v2.x() - v0.x();
        let e2y = v2.y() - v0.y();
        let det = e1x * e2y - e1y * e2x;
        if det.abs() <= det_eps {
            continue;
        }
        let inv_det = 1.0 / det;
        let e1z = v1.z() - v0.z();
        let e2z = v2.z() - v0.z();

        let tx_lo = v0.x().min(v1.x()).min(v2.x());
        let tx_hi = v0.x().max(v1.x()).max(v2.x());
        let ty_lo = v0.y().min(v1.y()).min(v2.y());
        let ty_hi = v0.y().max(v1.y()).max(v2.y());

        let ix0 = (((tx_lo - lo.x()) * inv_cx).floor() as isize - 1).clamp(0, nx as isize - 1) as usize;
        let ix1 = (((tx_hi - lo.x()) * inv_cx).ceil() as isize + 1).clamp(0, nx as isize - 1) as usize;
        let iy0 = (((ty_lo - lo.y()) * inv_cy).floor() as isize - 1).clamp(0, ny as isize - 1) as usize;
        let iy1 = (((ty_hi - lo.y()) * inv_cy).ceil() as isize + 1).clamp(0, ny as isize - 1) as usize;

        for ix in ix0..=ix1 {
            let qx = lo.x() + (ix as f64 + 0.5 + 1.37e-6) * cell.x();
            if qx < tx_lo || qx > tx_hi {
                continue;
            }
            let dx_h = qx - v0.x();
            for iy in iy0..=iy1 {
                let qy = lo.y() + (iy as f64 + 0.5 + 2.91e-6) * cell.y();
                if qy < ty_lo || qy > ty_hi {
                    continue;
                }
                let dy_h = qy - v0.y();
                let u = (dx_h * e2y - dy_h * e2x) * inv_det;
                let v = (e1x * dy_h - e1y * dx_h) * inv_det;
                if u >= -1e-12 && v >= -1e-12 && u + v <= 1.0 + 1e-12 {
                    let z_hit = v0.z() + u * e1z + v * e2z;
                    let base = (ix * ny + iy) * nz;
                    for iz in 0..nz {
                        let zc = lo.z() + (iz as f64 + 0.5) * cell.z();
                        if z_hit > zc {
                            occ[base + iz] = !occ[base + iz];
                        }
                    }
                }
            }
        }
    }
    Ok(occ)
}

fn voxelize_mesh_surface_fallback(
    verts: &[Vec3],
    faces: &[[usize; 3]],
    lo: Vec3,
    cell: Vec3,
    dims: (usize, usize, usize),
) -> Result<Vec<bool>, String> {
    let (nx, ny, nz) = dims;
    let total = checked_voxel_count(dims)?;
    let mut occ = try_alloc_bool_grid(total, "surface fallback voxel grid")?;
    let min_cell = cell.x().max(1e-12).min(cell.y().max(1e-12)).min(cell.z().max(1e-12));
    let cx = cell.x().max(1e-12);
    let cy = cell.y().max(1e-12);
    let cz = cell.z().max(1e-12);

    for (fi, tri) in faces.iter().enumerate() {
        let (i0, i1, i2) = (tri[0], tri[1], tri[2]);
        if i0 >= verts.len() || i1 >= verts.len() || i2 >= verts.len() {
            return Err(format!(
                "face {fi} index out of bounds [{i0}, {i1}, {i2}] for {} vertices",
                verts.len()
            ));
        }
        let (v0, v1, v2) = (verts[i0], verts[i1], verts[i2]);
        if !vec3_is_finite(v0) || !vec3_is_finite(v1) || !vec3_is_finite(v2) {
            continue;
        }
        let edge_max = (v1 - v0).norm().max((v2 - v0).norm()).max((v2 - v1).norm());
        if !edge_max.is_finite() {
            continue;
        }
        let steps_f = (edge_max / (0.5 * min_cell)).ceil();
        let steps = if steps_f.is_finite() && steps_f > 2.0 {
            (steps_f as usize).min(MAX_DECOMP_RESOLUTION * 4)
        } else {
            2
        };
        for i in 0..=steps {
            let a = (i as f64) / (steps as f64);
            for j in 0..=(steps - i) {
                let b = (j as f64) / (steps as f64);
                let p = v0 * (1.0 - a - b) + v1 * a + v2 * b;
                let ix = (((p.x() - lo.x()) / cx).floor() as isize).clamp(0, nx as isize - 1) as usize;
                let iy = (((p.y() - lo.y()) / cy).floor() as isize).clamp(0, ny as isize - 1) as usize;
                let iz = (((p.z() - lo.z()) / cz).floor() as isize).clamp(0, nz as isize - 1) as usize;
                occ[grid_idx(ix, iy, iz, ny, nz)] = true;
            }
        }
    }
    Ok(occ)
}

/// Largest solid rectangle in a 2D boolean mask `(nx, ny)` -> `(area, x0, x1, y0, y1)`.
fn largest_rect_2d(mask: &[bool], nx: usize, ny: usize) -> (usize, usize, usize, usize, usize) {
    let mut heights = vec![0usize; ny];
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(ny);
    let mut best_area = 0usize;
    let mut best_box = (0usize, 0usize, 0usize, 0usize);

    for x in 0..nx {
        let row_off = x * ny;
        for y in 0..ny {
            heights[y] = if mask[row_off + y] {
                heights[y] + 1
            } else {
                0
            };
        }
        stack.clear();
        for y in 0..=ny {
            let h = if y < ny { heights[y] } else { 0 };
            let mut start = y;
            while let Some(&(sy, sh)) = stack.last() {
                if sh <= h {
                    break;
                }
                stack.pop();
                let area = sh * (y - sy);
                if area > best_area {
                    best_area = area;
                    best_box = (x + 1 - sh, x + 1, sy, y);
                }
                start = sy;
            }
            if h > 0 {
                stack.push((start, h));
            }
        }
    }
    (best_area, best_box.0, best_box.1, best_box.2, best_box.3)
}

type GridBox = (usize, usize, usize, usize, usize, usize);

fn extract_maximal_boxes(
    occ: &[bool],
    dims: (usize, usize, usize),
    max_boxes: usize,
) -> (Vec<GridBox>, Vec<bool>) {
    let (nx, ny, nz) = dims;
    let mut rem = occ.to_vec();
    let mut boxes: Vec<GridBox> = Vec::new();
    let mut slab = vec![false; nx * ny];
    let mut z_nonempty = vec![false; nz];

    while boxes.len() < max_boxes {
        let mut any_rem = false;
        for z in 0..nz {
            let mut non = false;
            'scan: for x in 0..nx {
                for y in 0..ny {
                    if rem[grid_idx(x, y, z, ny, nz)] {
                        non = true;
                        break 'scan;
                    }
                }
            }
            z_nonempty[z] = non;
            any_rem |= non;
        }
        if !any_rem {
            break;
        }

        let mut best_vol = 0usize;
        let mut best_b: GridBox = (0, 0, 0, 0, 0, 0);
        for z0 in 0..nz {
            if !z_nonempty[z0] {
                continue;
            }
            for x in 0..nx {
                for y in 0..ny {
                    slab[x * ny + y] = rem[grid_idx(x, y, z0, ny, nz)];
                }
            }
            for z1 in (z0 + 1)..=nz {
                if z1 > z0 + 1 {
                    if !z_nonempty[z1 - 1] {
                        break;
                    }
                    for x in 0..nx {
                        for y in 0..ny {
                            slab[x * ny + y] &= rem[grid_idx(x, y, z1 - 1, ny, nz)];
                        }
                    }
                }
                let slab_sum: usize = slab.iter().filter(|&&b| b).count();
                if slab_sum == 0 {
                    break;
                }
                let dz = z1 - z0;
                if slab_sum * dz <= best_vol {
                    continue;
                }
                let (area, x0, x1, y0, y1) = largest_rect_2d(&slab, nx, ny);
                let vol = area * dz;
                if vol > best_vol {
                    best_vol = vol;
                    best_b = (x0, x1, y0, y1, z0, z1);
                }
            }
        }
        if best_vol == 0 {
            break;
        }
        let (x0, x1, y0, y1, z0, z1) = best_b;
        for x in x0..x1 {
            for y in y0..y1 {
                for z in z0..z1 {
                    rem[grid_idx(x, y, z, ny, nz)] = false;
                }
            }
        }
        boxes.push(best_b);
    }
    (boxes, rem)
}

// ---------------------------------------------------------------------------
// Pure-Rust incremental 3D convex hull (ported from collision/shapes.py)
// ---------------------------------------------------------------------------

fn build_box_mesh(lo: Vec3, hi: Vec3) -> (Vec<Vec3>, Vec<[usize; 3]>) {
    let verts = vec![
        Vec3::new(lo.x(), lo.y(), lo.z()), // 0
        Vec3::new(hi.x(), lo.y(), lo.z()), // 1
        Vec3::new(lo.x(), hi.y(), lo.z()), // 2
        Vec3::new(hi.x(), hi.y(), lo.z()), // 3
        Vec3::new(lo.x(), lo.y(), hi.z()), // 4
        Vec3::new(hi.x(), lo.y(), hi.z()), // 5
        Vec3::new(lo.x(), hi.y(), hi.z()), // 6
        Vec3::new(hi.x(), hi.y(), hi.z()), // 7
    ];
    // Outward CCW triangles
    let faces = vec![
        [0, 2, 1], [1, 2, 3], // -Z
        [4, 5, 6], [5, 7, 6], // +Z
        [0, 1, 4], [1, 5, 4], // -Y
        [2, 6, 3], [3, 6, 7], // +Y
        [0, 4, 2], [2, 4, 6], // -X
        [1, 3, 5], [3, 7, 5], // +X
    ];
    (verts, faces)
}

fn orient_and_plane(pts: &[Vec3], f: [usize; 3], interior: Vec3) -> ([usize; 3], Vec3, f64) {
    let a = pts[f[0]];
    let b = pts[f[1]];
    let c = pts[f[2]];
    let mut n = (b - a).cross(c - a);
    let mut ff = f;
    if n.dot(a - interior) < 0.0 {
        ff = [f[0], f[2], f[1]];
        n = -n;
    }
    let ln = n.norm();
    if ln > 1e-30 {
        n = n / ln;
        (ff, n, n.dot(a))
    } else {
        (ff, Vec3::ZERO, 0.0)
    }
}

fn convex_hull_3d(pts: &[Vec3]) -> Option<(Vec<Vec3>, Vec<[usize; 3]>)> {
    let n = pts.len();
    if n < 4 {
        return None;
    }
    let aabb = compute_mesh_aabb(pts)?;
    let ext = aabb.extents();
    let scale = ext.x().max(ext.y()).max(ext.z());
    if scale <= 1e-12 {
        return None;
    }
    let tol = 1e-10 * scale;

    // Initial non-degenerate tetrahedron from extreme vertices
    let mut i0 = 0usize;
    for i in 1..n {
        if pts[i].x() < pts[i0].x() {
            i0 = i;
        }
    }
    let mut i1 = i0;
    let mut max_d2 = -1.0_f64;
    for i in 0..n {
        let d2 = (pts[i] - pts[i0]).norm_sq();
        if d2 > max_d2 {
            max_d2 = d2;
            i1 = i;
        }
    }
    let ab = pts[i1] - pts[i0];
    let mut i2 = i0;
    let mut max_cr = -1.0_f64;
    for i in 0..n {
        let cr = ab.cross(pts[i] - pts[i0]).norm();
        if cr > max_cr {
            max_cr = cr;
            i2 = i;
        }
    }
    let nrm = ab.cross(pts[i2] - pts[i0]);
    let mut i3 = i0;
    let mut max_vol_abs = -1.0_f64;
    let mut max_vol = 0.0_f64;
    for i in 0..n {
        let v = (pts[i] - pts[i0]).dot(nrm);
        if v.abs() > max_vol_abs {
            max_vol_abs = v.abs();
            max_vol = v;
            i3 = i;
        }
    }
    if max_cr <= tol * scale || max_vol_abs <= tol * scale * scale {
        return None;
    }
    if max_vol > 0.0 {
        std::mem::swap(&mut i1, &mut i2);
    }

    let interior = (pts[i0] + pts[i1] + pts[i2] + pts[i3]) * 0.25;
    let mut faces: Vec<[usize; 3]> = Vec::new();
    let mut planes: Vec<(Vec3, f64)> = Vec::new();
    for raw in [
        [i0, i1, i2],
        [i0, i3, i1],
        [i1, i3, i2],
        [i2, i3, i0],
    ] {
        let (f, nn, dd) = orient_and_plane(pts, raw, interior);
        faces.push(f);
        planes.push((nn, dd));
    }

    let mut used = vec![false; n];
    used[i0] = true;
    used[i1] = true;
    used[i2] = true;
    used[i3] = true;

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        let da = (pts[a] - interior).norm_sq();
        let db = (pts[b] - interior).norm_sq();
        db.partial_cmp(&da).unwrap_or(std::cmp::Ordering::Equal)
    });

    for pi in order {
        if used[pi] {
            continue;
        }
        let p = pts[pi];
        let mut is_vis = vec![false; faces.len()];
        let mut vis_count = 0usize;
        for (k, &(nn, dd)) in planes.iter().enumerate() {
            if nn.norm_sq() > 0.0 && nn.dot(p) - dd > tol {
                is_vis[k] = true;
                vis_count += 1;
            }
        }
        if vis_count == 0 {
            continue;
        }
        use std::collections::HashMap;
        let mut edge_count: HashMap<(usize, usize), usize> = HashMap::new();
        for (k, f) in faces.iter().enumerate() {
            if !is_vis[k] {
                continue;
            }
            for e in 0..3 {
                let u = f[e];
                let v = f[(e + 1) % 3];
                let key = if u <= v { (u, v) } else { (v, u) };
                *edge_count.entry(key).or_insert(0) += 1;
            }
        }
        let mut horizon: Vec<(usize, usize)> = Vec::new();
        for (k, f) in faces.iter().enumerate() {
            if !is_vis[k] {
                continue;
            }
            for e in 0..3 {
                let u = f[e];
                let v = f[(e + 1) % 3];
                let key = if u <= v { (u, v) } else { (v, u) };
                if edge_count.get(&key).copied().unwrap_or(0) == 1 {
                    horizon.push((u, v));
                }
            }
        }
        let mut new_faces = Vec::with_capacity(faces.len() - vis_count + horizon.len());
        let mut new_planes = Vec::with_capacity(new_faces.capacity());
        for k in 0..faces.len() {
            if !is_vis[k] {
                new_faces.push(faces[k]);
                new_planes.push(planes[k]);
            }
        }
        for (u, v) in horizon {
            let (f, nn, dd) = orient_and_plane(pts, [u, v, pi], interior);
            new_faces.push(f);
            new_planes.push((nn, dd));
        }
        faces = new_faces;
        planes = new_planes;
        used[pi] = true;
    }

    if faces.len() < 4 {
        return None;
    }

    // Compact referenced vertices only
    let mut remap: Vec<Option<usize>> = vec![None; n];
    let mut out_verts: Vec<Vec3> = Vec::new();
    let mut out_faces: Vec<[usize; 3]> = Vec::with_capacity(faces.len());
    for f in faces {
        let mut nf = [0usize; 3];
        for c in 0..3 {
            let old = f[c];
            let new_idx = match remap[old] {
                Some(idx) => idx,
                None => {
                    let idx = out_verts.len();
                    out_verts.push(pts[old]);
                    remap[old] = Some(idx);
                    idx
                }
            };
            nf[c] = new_idx;
        }
        out_faces.push(nf);
    }
    Some((out_verts, out_faces))
}

fn polyhedral_volume_and_com(verts: &[Vec3], faces: &[[usize; 3]]) -> (f64, Vec3) {
    if verts.is_empty() || faces.is_empty() {
        return (0.0, Vec3::ZERO);
    }
    let mut o = Vec3::ZERO;
    for &v in verts {
        o += v;
    }
    o = o / (verts.len() as f64);

    let mut vol = 0.0_f64;
    let mut first = Vec3::ZERO;
    for f in faces {
        let a = verts[f[0]];
        let b = verts[f[1]];
        let c = verts[f[2]];
        let dv = (a - o).dot((b - o).cross(c - o)) / 6.0;
        vol += dv;
        first += (o + a + b + c) * (0.25 * dv);
    }
    if vol.abs() > 1e-18 {
        (vol.abs(), first / vol)
    } else {
        (0.0, o)
    }
}

fn make_box_part(lo: Vec3, hi: Vec3) -> ConvexPart {
    let (verts, faces) = build_box_mesh(lo, hi);
    let aabb = MeshAabb { min: lo, max: hi };
    let center = aabb.center();
    let half_extents = aabb.half_extents();
    let volume = aabb.volume();
    let obb = pca_obb_fit(&verts).unwrap_or(PcaObb {
        center,
        rotation: Mat3::IDENTITY,
        half_extents,
        eigenvalues: [0.0; 3],
    });
    ConvexPart {
        kind: ConvexPartKind::Box,
        center,
        half_extents,
        aabb,
        obb,
        volume,
        vertices: verts,
        faces,
    }
}

fn voxel_corners_world(voxels: &[[usize; 3]], lo: Vec3, cell: Vec3) -> Vec<Vec3> {
    use std::collections::HashSet;
    let mut unique: HashSet<(usize, usize, usize)> = HashSet::with_capacity(voxels.len() * 4);
    for &[vx, vy, vz] in voxels {
        for dx in 0..=1 {
            for dy in 0..=1 {
                for dz in 0..=1 {
                    unique.insert((vx + dx, vy + dy, vz + dz));
                }
            }
        }
    }
    unique
        .into_iter()
        .map(|(ix, iy, iz)| {
            Vec3::new(
                lo.x() + (ix as f64) * cell.x(),
                lo.y() + (iy as f64) * cell.y(),
                lo.z() + (iz as f64) * cell.z(),
            )
        })
        .collect()
}

struct VoxelCluster {
    is_box: bool,
    vox: Vec<[usize; 3]>,
    lo: [usize; 3],
    hi: [usize; 3],
    sum: Vec3,
    cnt: usize,
}

/// Fallible variant of [`decompose_mesh_into_convex_parts`] that validates face indices
/// against `vertices.len()` and enforces strict voxel/part/box allocation budgets.
pub fn try_decompose_mesh_into_convex_parts(
    vertices: &[Vec3],
    faces: &[[usize; 3]],
    config: &MeshDecompConfig,
) -> Result<Vec<ConvexPart>, String> {
    validate_mesh_faces(vertices.len(), faces)?;
    if config.resolution > MAX_DECOMP_RESOLUTION {
        return Err(format!(
            "mesh decomposition resolution {} exceeds budget {MAX_DECOMP_RESOLUTION}",
            config.resolution
        ));
    }
    if config.max_parts > MAX_DECOMP_PARTS {
        return Err(format!(
            "mesh decomposition max_parts {} exceeds budget {MAX_DECOMP_PARTS}",
            config.max_parts
        ));
    }
    if let Some(mr) = config.max_raw_boxes {
        if mr > MAX_DECOMP_RAW_BOXES {
            return Err(format!(
                "mesh decomposition max_raw_boxes {mr} exceeds budget {MAX_DECOMP_RAW_BOXES}"
            ));
        }
    }
    if vertices.len() < 4 || faces.is_empty() {
        return Ok(Vec::new());
    }
    let Some(mesh_aabb) = compute_mesh_aabb(vertices) else {
        return Ok(Vec::new());
    };
    let lo = mesh_aabb.min;
    let ext = mesh_aabb.extents();
    let max_ext = ext.x().max(ext.y()).max(ext.z());
    if !max_ext.is_finite() || max_ext <= config.min_extent.max(1e-12) {
        return Ok(Vec::new());
    }

    let res = config.resolution.max(4);
    let cap = config.max_parts.max(1);
    let max_raw = match config.max_raw_boxes {
        Some(mr) => mr,
        None => cap
            .checked_mul(3)
            .ok_or_else(|| "overflow computing default max_raw_boxes".to_string())?
            .max(24)
            .min(MAX_DECOMP_RAW_BOXES),
    };

    let dx = max_ext / (res as f64);
    if !dx.is_finite() || dx <= 0.0 {
        return Err(format!("invalid voxel step dx={dx}"));
    }
    let nx = ((ext.x() / dx).round() as usize).clamp(2, res);
    let ny = ((ext.y() / dx).round() as usize).clamp(2, res);
    let nz = ((ext.z() / dx).round() as usize).clamp(2, res);
    let _total_voxels = checked_voxel_count((nx, ny, nz))?;
    let cell = Vec3::new(ext.x() / (nx as f64), ext.y() / (ny as f64), ext.z() / (nz as f64));

    let mut occ = voxelize_mesh_parity(vertices, faces, lo, cell, (nx, ny, nz), max_ext)?;
    if !occ.iter().any(|&b| b) {
        occ = voxelize_mesh_surface_fallback(vertices, faces, lo, cell, (nx, ny, nz))?;
    }
    if !occ.iter().any(|&b| b) {
        if let Some((hv, hf)) = convex_hull_3d(vertices) {
            let (vol, com) = polyhedral_volume_and_com(&hv, &hf);
            if vol > 1e-18 {
                let aabb = compute_mesh_aabb(&hv).unwrap_or(mesh_aabb);
                let obb = pca_obb_fit(&hv).unwrap_or(PcaObb {
                    center: aabb.center(),
                    rotation: Mat3::IDENTITY,
                    half_extents: aabb.half_extents(),
                    eigenvalues: [0.0; 3],
                });
                return Ok(vec![ConvexPart {
                    kind: ConvexPartKind::ConvexHull,
                    center: com,
                    half_extents: aabb.half_extents(),
                    aabb,
                    obb,
                    volume: vol,
                    vertices: hv,
                    faces: hf,
                }]);
            }
        }
        return Ok(vec![make_box_part(mesh_aabb.min, mesh_aabb.max)]);
    }

    let (raw_boxes, rem_occ) = extract_maximal_boxes(&occ, (nx, ny, nz), max_raw);
    let mut parts: Vec<VoxelCluster> = Vec::with_capacity(raw_boxes.len());
    for (x0, x1, y0, y1, z0, z1) in raw_boxes {
        let cnt = (x1 - x0)
            .checked_mul(y1 - y0)
            .and_then(|v| v.checked_mul(z1 - z0))
            .ok_or_else(|| "overflow computing box voxel count".to_string())?;
        let mut vox = Vec::new();
        vox.try_reserve_exact(cnt)
            .map_err(|e| format!("failed to allocate box cluster voxels ({cnt}): {e}"))?;
        let mut sum = Vec3::ZERO;
        for x in x0..x1 {
            for y in y0..y1 {
                for z in z0..z1 {
                    vox.push([x, y, z]);
                    sum += Vec3::new(x as f64, y as f64, z as f64);
                }
            }
        }
        parts.push(VoxelCluster {
            is_box: true,
            vox,
            lo: [x0, y0, z0],
            hi: [x1, y1, z1],
            sum,
            cnt,
        });
    }

    // Assign any leftover curved-surface voxels to their nearest existing cluster.
    if !parts.is_empty() {
        let mut leftovers: Vec<[usize; 3]> = Vec::new();
        for x in 0..nx {
            for y in 0..ny {
                for z in 0..nz {
                    if rem_occ[grid_idx(x, y, z, ny, nz)] {
                        leftovers.push([x, y, z]);
                    }
                }
            }
        }
        if !leftovers.is_empty() {
            let cens: Vec<Vec3> = parts.iter().map(|p| p.sum / (p.cnt as f64)).collect();
            for v in leftovers {
                let vf = Vec3::new(v[0] as f64, v[1] as f64, v[2] as f64);
                let mut best_pid = 0usize;
                let mut best_d2 = f64::MAX;
                for (pid, &c) in cens.iter().enumerate() {
                    let d2 = (vf - c).norm_sq();
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_pid = pid;
                    }
                }
                let p = &mut parts[best_pid];
                p.vox.push(v);
                p.sum += vf;
                p.cnt += 1;
                for k in 0..3 {
                    p.lo[k] = p.lo[k].min(v[k]);
                    p.hi[k] = p.hi[k].max(v[k] + 1);
                }
                let box_vol = (p.hi[0] - p.lo[0]) * (p.hi[1] - p.lo[1]) * (p.hi[2] - p.lo[2]);
                p.is_box = box_vol == p.cnt;
            }
        }
    }

    // Greedily merge clusters minimizing cavity-fill excess until <= max_parts.
    while parts.len() > cap {
        let np = parts.len();
        let mut best_i = 0usize;
        let mut best_j = 1usize;
        let mut best_score = f64::MAX;
        for i in 0..np {
            let ci = parts[i].sum / (parts[i].cnt as f64);
            for j in (i + 1)..np {
                let cj = parts[j].sum / (parts[j].cnt as f64);
                let mut vol_u = 1.0_f64;
                let mut gap_sum = 0.0_f64;
                for k in 0..3 {
                    let lo_u = parts[i].lo[k].min(parts[j].lo[k]);
                    let hi_u = parts[i].hi[k].max(parts[j].hi[k]);
                    vol_u *= (hi_u - lo_u) as f64;
                    let g1 = parts[i].lo[k].saturating_sub(parts[j].hi[k]);
                    let g2 = parts[j].lo[k].saturating_sub(parts[i].hi[k]);
                    gap_sum += g1.max(g2) as f64;
                }
                let occ_u = (parts[i].cnt + parts[j].cnt) as f64;
                let excess = (vol_u - occ_u).max(0.0)
                    + gap_sum * vol_u.max(10.0) * config.gap_penalty_scale;
                let score = excess + config.merge_dist_weight * (ci - cj).norm_sq();
                if score < best_score {
                    best_score = score;
                    best_i = i;
                    best_j = j;
                }
            }
        }

        let pj = parts.swap_remove(best_j);
        let pi = &mut parts[best_i];
        pi.vox.extend(pj.vox);
        pi.sum += pj.sum;
        pi.cnt += pj.cnt;
        for k in 0..3 {
            pi.lo[k] = pi.lo[k].min(pj.lo[k]);
            pi.hi[k] = pi.hi[k].max(pj.hi[k]);
        }
        let box_vol = (pi.hi[0] - pi.lo[0]) * (pi.hi[1] - pi.lo[1]) * (pi.hi[2] - pi.lo[2]);
        pi.is_box = box_vol == pi.cnt;
    }

    // Convert finalized clusters into ConvexPart entries.
    let mut out = Vec::with_capacity(parts.len());
    for p in parts {
        let b_lo = Vec3::new(
            lo.x() + (p.lo[0] as f64) * cell.x(),
            lo.y() + (p.lo[1] as f64) * cell.y(),
            lo.z() + (p.lo[2] as f64) * cell.z(),
        );
        let b_hi = Vec3::new(
            lo.x() + (p.hi[0] as f64) * cell.x(),
            lo.y() + (p.hi[1] as f64) * cell.y(),
            lo.z() + (p.hi[2] as f64) * cell.z(),
        );
        if p.is_box {
            out.push(make_box_part(b_lo, b_hi));
        } else {
            let pts = voxel_corners_world(&p.vox, lo, cell);
            if let Some((hv, hf)) = convex_hull_3d(&pts) {
                let (vol, com) = polyhedral_volume_and_com(&hv, &hf);
                if vol > 1e-18 {
                    let aabb = compute_mesh_aabb(&hv).unwrap_or(MeshAabb { min: b_lo, max: b_hi });
                    let obb = pca_obb_fit(&hv).unwrap_or(PcaObb {
                        center: aabb.center(),
                        rotation: Mat3::IDENTITY,
                        half_extents: aabb.half_extents(),
                        eigenvalues: [0.0; 3],
                    });
                    out.push(ConvexPart {
                        kind: ConvexPartKind::ConvexHull,
                        center: com,
                        half_extents: aabb.half_extents(),
                        aabb,
                        obb,
                        volume: vol,
                        vertices: hv,
                        faces: hf,
                    });
                    continue;
                }
            }
            out.push(make_box_part(b_lo, b_hi));
        }
    }
    Ok(out)
}

/// Decompose a triangle mesh into convex parts (`Box` or `ConvexHull`) matching
/// `flexgraph.collision.decompose.decompose_concave_mesh`.
///
/// Exact on axis-aligned L-brackets, U-channels, and rectangular bins while
/// preserving hollow cavities without bridging disconnected walls.
///
/// Returns an empty vector if validation fails (e.g. out-of-bounds face index or
/// allocation budget exceeded); prefer [`try_decompose_mesh_into_convex_parts`]
/// when explicit error reporting is required.
pub fn decompose_mesh_into_convex_parts(
    vertices: &[Vec3],
    faces: &[[usize; 3]],
    config: &MeshDecompConfig,
) -> Vec<ConvexPart> {
    try_decompose_mesh_into_convex_parts(vertices, faces, config).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a watertight extruded L-bracket triangle mesh matching `decompose.py::make_l_bracket_mesh`.
    fn make_l_bracket(arm_x: f64, arm_z: f64, width_y: f64, t: f64) -> (Vec<Vec3>, Vec<[usize; 3]>, f64) {
        let poly_xz = [
            (0.0, 0.0),
            (arm_x, 0.0),
            (arm_x, t),
            (t, t),
            (t, arm_z),
            (0.0, arm_z),
        ];
        let n = poly_xz.len();
        let hy = 0.5 * width_y;
        let mut verts = Vec::with_capacity(2 * n);
        for &(x, z) in &poly_xz {
            verts.push(Vec3::new(x, -hy, z));
        }
        for &(x, z) in &poly_xz {
            verts.push(Vec3::new(x, hy, z));
        }
        // Two-box decomposition of the 6-vertex L polygon in (x, z):
        // horizontal base (0, 1, 2, 3) + vertical upright (0, 3, 4, 5).
        let tris_2d = [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5]];
        let mut faces = Vec::new();
        for [i0, i1, i2] in tris_2d {
            faces.push([i0, i1, i2]); // y = -hy face (normal -Y)
            faces.push([n + i0, n + i2, n + i1]); // y = +hy face (normal +Y)
        }
        for k in 0..n {
            let k1 = (k + 1) % n;
            faces.push([k, n + k, n + k1]);
            faces.push([k, n + k1, k1]);
        }
        let exact_vol = (arm_x * t + t * (arm_z - t)) * width_y;
        (verts, faces, exact_vol)
    }

    #[test]
    fn test_compute_mesh_aabb_and_degenerate_inputs() {
        assert!(compute_mesh_aabb(&[]).is_none());
        assert!(compute_mesh_aabb(&[Vec3::new(f64::NAN, 0.0, 0.0)]).is_none());

        let pts = [
            Vec3::new(-1.0, 2.0, 0.5),
            Vec3::new(3.0, -0.5, 4.0),
            Vec3::new(f64::INFINITY, 0.0, 0.0),
        ];
        let aabb = compute_mesh_aabb(&pts).unwrap();
        assert!((aabb.min - Vec3::new(-1.0, -0.5, 0.5)).norm() < 1e-12);
        assert!((aabb.max - Vec3::new(3.0, 2.0, 4.0)).norm() < 1e-12);
        assert!((aabb.volume() - 4.0 * 2.5 * 3.5).abs() < 1e-12);
    }

    #[test]
    fn test_pca_obb_fit_recovers_rotated_box_tightly() {
        let half = Vec3::new(0.8, 0.3, 0.15);
        let center_true = Vec3::new(1.2, -0.5, 0.7);
        let rot_true = Quat::from_axis_angle(Vec3::new(1.0, 2.0, 1.5).normalized(), 0.73).to_mat3();

        let mut pts = Vec::with_capacity(8);
        for sx in [-1.0_f64, 1.0] {
            for sy in [-1.0_f64, 1.0] {
                for sz in [-1.0_f64, 1.0] {
                    let local = Vec3::new(sx * half.x(), sy * half.y(), sz * half.z());
                    pts.push(center_true + rot_true.mul_vec(local));
                }
            }
        }
        let obb = pca_obb_fit(&pts).unwrap();
        // Right-handed orthonormal basis
        assert!((obb.rotation.det() - 1.0).abs() < 1e-12);
        assert!((obb.rotation.transpose().mul_mat(obb.rotation).0[0][0] - 1.0).abs() < 1e-12);
        // Descending eigenvalues matching box half-extents (0.8 > 0.3 > 0.15)
        assert!(obb.eigenvalues[0] >= obb.eigenvalues[1]);
        assert!(obb.eigenvalues[1] >= obb.eigenvalues[2]);
        assert!((obb.center - center_true).norm() < 1e-11);
        assert!((obb.half_extents - half).norm() < 1e-11);
        assert!((obb.volume() - 8.0 * half.x() * half.y() * half.z()).abs() < 1e-11);

        // Tighter than axis-aligned bounding box!
        let aabb = compute_mesh_aabb(&pts).unwrap();
        assert!(obb.volume() < aabb.volume() * 0.9);
    }

    #[test]
    fn test_decompose_l_bracket_preserves_concavity_and_coverage() {
        let (verts, faces, exact_vol) = make_l_bracket(0.14, 0.14, 0.056, 0.028);
        let mesh_aabb = compute_mesh_aabb(&verts).unwrap();
        let cfg = MeshDecompConfig {
            max_parts: 12,
            resolution: 10,
            ..MeshDecompConfig::default()
        };
        let parts = decompose_mesh_into_convex_parts(&verts, &faces, &cfg);
        assert!(
            parts.len() >= 2,
            "concave L-bracket must yield >= 2 convex parts, got {}",
            parts.len()
        );
        assert_eq!(parts.len(), 2, "axis-aligned L-bracket should split into 2 exact boxes");

        let total_vol: f64 = parts.iter().map(|p| p.volume).sum();
        assert!(
            (total_vol - exact_vol).abs() / exact_vol < 1e-2,
            "decomposed volume {total_vol:.6e} should match exact L-bracket volume {exact_vol:.6e}"
        );
        // Union of part AABBs must match mesh AABB tightly
        let mut union = parts[0].aabb;
        for p in &parts[1..] {
            union = union.union(&p.aabb);
        }
        assert!((union.min - mesh_aabb.min).norm() < 1e-10);
        assert!((union.max - mesh_aabb.max).norm() < 1e-10);

        // Concave empty notch corner (0.10, 0.0, 0.10) must NOT lie inside any convex part!
        let notch = Vec3::new(0.10, 0.0, 0.10);
        assert!(
            parts.iter().all(|p| !p.aabb.contains(notch)),
            "decomposition bridged the concave L-bracket notch"
        );

        // Verify forcing max_parts = 1 triggers hull merging with ConvexHull output
        let cfg_merge = MeshDecompConfig {
            max_parts: 1,
            resolution: 10,
            ..MeshDecompConfig::default()
        };
        let merged = decompose_mesh_into_convex_parts(&verts, &faces, &cfg_merge);
        assert_eq!(merged.len(), 1);
        assert_eq!(merged[0].kind, ConvexPartKind::ConvexHull);
        assert!(merged[0].volume > exact_vol);
        assert!(!merged[0].faces.is_empty());

        // Degenerate empty mesh safely returns empty
        assert!(decompose_mesh_into_convex_parts(&[], &[], &cfg).is_empty());
    }

    #[test]
    fn test_decompose_rejects_oob_faces_and_excessive_budgets() {
        let (verts, mut faces, _exact_vol) = make_l_bracket(0.14, 0.14, 0.056, 0.028);
        let cfg = MeshDecompConfig::default();

        // Out-of-bounds triangle index must return Err, never silently skip.
        faces.push([0, 1, verts.len()]);
        let err_oob = try_decompose_mesh_into_convex_parts(&verts, &faces, &cfg).unwrap_err();
        assert!(err_oob.contains("out of bounds"), "unexpected error: {err_oob}");
        // Even with < 4 vertices, an OOB face must be rejected.
        assert!(try_decompose_mesh_into_convex_parts(&verts[..2], &[[0, 1, 5]], &cfg).is_err());
        // Legacy non-fallible wrapper returns empty instead of silently skipping bad face.
        assert!(decompose_mesh_into_convex_parts(&verts, &faces, &cfg).is_empty());

        faces.pop();
        // Huge resolution, max_parts, and max_raw_boxes rejected before allocation.
        let cfg_res = MeshDecompConfig {
            resolution: MAX_DECOMP_RESOLUTION + 1,
            ..cfg
        };
        assert!(try_decompose_mesh_into_convex_parts(&verts, &faces, &cfg_res)
            .unwrap_err()
            .contains("budget"));

        let cfg_parts = MeshDecompConfig {
            max_parts: MAX_DECOMP_PARTS + 1,
            ..cfg
        };
        assert!(try_decompose_mesh_into_convex_parts(&verts, &faces, &cfg_parts)
            .unwrap_err()
            .contains("budget"));

        let cfg_raw = MeshDecompConfig {
            max_raw_boxes: Some(MAX_DECOMP_RAW_BOXES + 1),
            ..cfg
        };
        assert!(try_decompose_mesh_into_convex_parts(&verts, &faces, &cfg_raw)
            .unwrap_err()
            .contains("budget"));

        // Direct voxel count overflow / budget check.
        assert!(checked_voxel_count((usize::MAX, 2, 2)).is_err());
        assert!(checked_voxel_count((256, 256, 257)).is_err());
    }
}
