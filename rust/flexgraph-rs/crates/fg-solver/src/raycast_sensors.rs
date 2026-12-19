//! Raycasting, LiDAR Heightmap, and Visuo-Tactile GelSight Sensor Suite (`raycast_sensors`).
//!
//! Pure-Rust FP64 CPU/Rayon reference ports of:
//! - `flexgraph.sensors.bvh`: Binned-SAH binary triangle-mesh BVH ([`TriMeshBvh`]) with bounded
//!   depth, iterative near-child-first traversal, and watertight Möller-Trumbore intersection.
//! - `flexgraph.sensors.raycaster`: Lipschitz-safe SDF sphere-tracing raycaster with Keinert
//!   empty-sphere over-relaxation invariant and bisection refinement over `&dyn SdfField`.
//! - `flexgraph.sensors.v2_lidar_heightmap`: Head-yaw-aligned Mid-360 forward local elevation
//!   grid sampler (analytic ground + 4-slot obstacle field, `GridHeightFieldSdf`, `TriMeshBvh`,
//!   or `&dyn SdfField`, with exact Z2 left-right mirror symmetry and SplitMix64 range noise).
//! - `flexgraph.sensors.visuotactile_gpu`: GelSight Mini / DIGIT optical elastomer pad sensor
//!   producing smoothed normal contact depth map, surface normals, dense 2D tangential shear/slip
//!   field, discrete tracking marker displacements, 3-LED photometric RGB, integrated 3D force,
//!   and Coulomb slip ratio.

#![allow(clippy::needless_range_loop)]

use fg_math::{Quat, Vec3};
use fg_sdf::{finite_diff_gradient, GridHeightFieldSdf, SdfField};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

const AABB_PAD: f64 = 1e-6;
const SAH_BINS: usize = 16;
const MAX_SAFE_DEPTH: usize = 32;
const MT_EDGE_EPS: f64 = 1e-9;
const MT_DET_EPS: f64 = 1e-14;

#[inline]
fn v3_min(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(a.x().min(b.x()), a.y().min(b.y()), a.z().min(b.z()))
}

#[inline]
fn v3_max(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(a.x().max(b.x()), a.y().max(b.y()), a.z().max(b.z()))
}

#[inline]
fn v3_is_finite(v: Vec3) -> bool {
    v.x().is_finite() && v.y().is_finite() && v.z().is_finite()
}

#[inline]
fn q_is_finite(q: Quat) -> bool {
    q.0[0].is_finite() && q.0[1].is_finite() && q.0[2].is_finite() && q.0[3].is_finite()
}

#[inline]
fn aabb_surface_area(bmin: Vec3, bmax: Vec3) -> f64 {
    let ex = (bmax.x() - bmin.x()).max(0.0);
    let ey = (bmax.y() - bmin.y()).max(0.0);
    let ez = (bmax.z() - bmin.z()).max(0.0);
    2.0 * (ex * ey + ey * ez + ez * ex)
}

/// Precomputed unit ray direction and reciprocal slab metadata (computed once per ray).
#[derive(Copy, Clone)]
struct PrecompDir {
    dir: Vec3,
    inv_dir: [f64; 3],
    neg: [bool; 3],
    parallel: [bool; 3],
}

impl PrecompDir {
    #[inline]
    fn from_unit(d: Vec3) -> Self {
        let mut inv_dir = [0.0_f64; 3];
        let mut neg = [false; 3];
        let mut parallel = [false; 3];
        for a in 0..3 {
            let da = d[a];
            if da.abs() <= 1e-18 {
                parallel[a] = true;
            } else {
                inv_dir[a] = 1.0 / da;
                neg[a] = da < 0.0;
            }
        }
        Self {
            dir: d,
            inv_dir,
            neg,
            parallel,
        }
    }
}

#[inline]
fn intersect_aabb_precomp(
    origin: Vec3,
    ray: &PrecompDir,
    bmin: Vec3,
    bmax: Vec3,
    t_min: f64,
    t_max: f64,
) -> Option<f64> {
    let mut tmin = t_min;
    let mut tmax = t_max;
    for a in 0..3 {
        let oa = origin[a];
        if ray.parallel[a] {
            if oa < bmin[a] || oa > bmax[a] {
                return None;
            }
        } else {
            let inv = ray.inv_dir[a];
            let (lo, hi) = if ray.neg[a] {
                (bmax[a], bmin[a])
            } else {
                (bmin[a], bmax[a])
            };
            let tn = (lo - oa) * inv;
            let tf = (hi - oa) * inv;
            if tn > tmin {
                tmin = tn;
            }
            if tf < tmax {
                tmax = tf;
            }
            if tmin > tmax {
                return None;
            }
        }
    }
    Some(tmin)
}

#[inline]
fn normalize_ray_dir(dir: Vec3) -> Option<Vec3> {
    if !v3_is_finite(dir) {
        return None;
    }
    let n2 = dir.norm_sq();
    if n2 <= 1e-30 {
        return None;
    }
    Some(dir / n2.sqrt())
}

// ============================================================================
// Unified Ray Hit Result
// ============================================================================

/// Unified FP64 ray intersection hit record for triangle-mesh BVH and SDF raycasters.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RayHit {
    /// True if the ray intersected geometry within `[t_min, t_max]`.
    pub hit: bool,
    /// Euclidean distance along the unit ray direction (`t_max` on miss).
    pub dist: f64,
    /// World-space intersection point (`Vec3::ZERO` on miss).
    pub point: Vec3,
    /// Unit outward/facing surface normal (`Vec3::ZERO` on miss).
    pub normal: Vec3,
    /// Original triangle index in input `faces` (`-1` on miss or SDF hit).
    pub tri_idx: i32,
}

impl RayHit {
    /// Construct a miss sentinel record storing `max_dist`.
    #[inline]
    pub const fn miss(max_dist: f64) -> Self {
        Self {
            hit: false,
            dist: max_dist,
            point: Vec3::ZERO,
            normal: Vec3::ZERO,
            tri_idx: -1,
        }
    }
}

// ============================================================================
// 1. SAH Triangle Mesh BVH (`TriMeshBvh`)
// ============================================================================

#[derive(Copy, Clone, Debug)]
struct BvhNode {
    bmin: Vec3,
    bmax: Vec3,
    left_or_start: usize,
    /// Non-negative: right child node index. Negative: `-leaf_tri_count`.
    right_or_neg_count: isize,
}

#[derive(Copy, Clone, Debug)]
struct BvhTri {
    v0: Vec3,
    e1: Vec3,
    e2: Vec3,
    orig_idx: i32,
    mat_id: i32,
}

/// Configuration for [`TriMeshBvh`] construction and intersection semantics.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TriMeshBvhCfg {
    /// Maximum number of triangles packed into each leaf node.
    pub max_leaf_size: usize,
    /// Intersect both front-facing and back-facing triangles when `true`.
    pub two_sided: bool,
    /// Flip returned surface normal so `normal.dot(dir) <= 0` when `true`.
    pub flip_backface: bool,
}

impl Default for TriMeshBvhCfg {
    fn default() -> Self {
        Self {
            max_leaf_size: 4,
            two_sided: true,
            flip_backface: true,
        }
    }
}

/// Binned-SAH binary Bounding Volume Hierarchy over a 3D triangle mesh (FP64).
#[derive(Clone, Debug)]
pub struct TriMeshBvh {
    nodes: Vec<BvhNode>,
    tris: Vec<BvhTri>,
    max_depth: usize,
    num_vertices: usize,
    bounds_min: Vec3,
    bounds_max: Vec3,
    cfg: TriMeshBvhCfg,
}

#[inline]
fn moller_trumbore(
    origin: Vec3,
    dir: Vec3,
    v0: Vec3,
    e1: Vec3,
    e2: Vec3,
    t_min: f64,
    best_t: f64,
    has_hit: bool,
    two_sided: bool,
) -> Option<f64> {
    let p = dir.cross(e2);
    let det = e1.dot(p);
    let det_ok = if two_sided {
        det.abs() > MT_DET_EPS
    } else {
        det > MT_DET_EPS
    };
    if !det_ok {
        return None;
    }
    let inv_det = 1.0 / det;
    let tv = origin - v0;
    let u = tv.dot(p) * inv_det;
    if u < -MT_EDGE_EPS || u > 1.0 + MT_EDGE_EPS {
        return None;
    }
    let q = tv.cross(e1);
    let v = dir.dot(q) * inv_det;
    if v < -MT_EDGE_EPS || u + v > 1.0 + MT_EDGE_EPS {
        return None;
    }
    let t_hit = e2.dot(q) * inv_det;
    if t_hit.is_finite() && t_hit >= t_min && (t_hit < best_t || (!has_hit && t_hit <= best_t)) {
        Some(t_hit)
    } else {
        None
    }
}

impl TriMeshBvh {
    /// Build a binned-SAH BVH using default [`TriMeshBvhCfg`] (`max_leaf_size = 4`, two-sided).
    pub fn build(vertices: &[Vec3], faces: &[[usize; 3]]) -> Self {
        Self::build_with_cfg(vertices, faces, None, TriMeshBvhCfg::default())
    }

    /// Build a binned-SAH BVH with explicit configuration and optional per-triangle material IDs.
    pub fn build_with_cfg(
        vertices: &[Vec3],
        faces: &[[usize; 3]],
        mat_ids: Option<&[i32]>,
        cfg: TriMeshBvhCfg,
    ) -> Self {
        if faces.is_empty() {
            return Self {
                nodes: Vec::new(),
                tris: Vec::new(),
                max_depth: 0,
                num_vertices: vertices.len(),
                bounds_min: Vec3::ZERO,
                bounds_max: Vec3::ZERO,
                cfg,
            };
        }
        assert!(
            vertices.len() >= 3,
            "TriMeshBvh requires at least 3 vertices when faces are non-empty"
        );
        if let Some(m) = mat_ids {
            assert_eq!(
                m.len(),
                faces.len(),
                "mat_ids length {} != faces length {}",
                m.len(),
                faces.len()
            );
        }
        for (vi, &v) in vertices.iter().enumerate() {
            assert!(v3_is_finite(v), "vertex {vi} is non-finite: {v:?}");
        }

        let n_tris = faces.len();
        let leaf_sz = cfg.max_leaf_size.max(1);
        let mut tri_min = Vec::with_capacity(n_tris);
        let mut tri_max = Vec::with_capacity(n_tris);
        let mut tri_cent = Vec::with_capacity(n_tris);
        let mut raw_tris = Vec::with_capacity(n_tris);
        let mut global_min = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut global_max = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);

        for (fi, &[i0, i1, i2]) in faces.iter().enumerate() {
            assert!(
                i0 < vertices.len() && i1 < vertices.len() && i2 < vertices.len(),
                "face {fi} index out of bounds [{i0}, {i1}, {i2}] for {} vertices",
                vertices.len()
            );
            let v0 = vertices[i0];
            let v1 = vertices[i1];
            let v2 = vertices[i2];
            let bmin = v3_min(v3_min(v0, v1), v2);
            let bmax = v3_max(v3_max(v0, v1), v2);
            global_min = v3_min(global_min, bmin);
            global_max = v3_max(global_max, bmax);
            tri_min.push(bmin);
            tri_max.push(bmax);
            tri_cent.push((v0 + v1 + v2) * (1.0 / 3.0));
            raw_tris.push(BvhTri {
                v0,
                e1: v1 - v0,
                e2: v2 - v0,
                orig_idx: fi as i32,
                mat_id: mat_ids.map_or(0, |m| m[fi]),
            });
        }

        let mut order: Vec<usize> = (0..n_tris).collect();
        let max_nodes = (2 * n_tris).saturating_sub(1).max(1);
        let mut nodes = vec![
            BvhNode {
                bmin: Vec3::ZERO,
                bmax: Vec3::ZERO,
                left_or_start: 0,
                right_or_neg_count: 0,
            };
            max_nodes
        ];
        let mut node_count = 1usize;
        let mut max_depth = 0usize;
        let mut stack: Vec<(usize, usize, usize, usize)> = vec![(0, 0, n_tris, 0)];
        let mut scratch = Vec::with_capacity(n_tris);

        while let Some((nid, start, end, depth)) = stack.pop() {
            if depth > max_depth {
                max_depth = depth;
            }
            let count = end - start;
            let mut bmin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
            let mut bmax = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            let mut cmin = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
            let mut cmax = Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            for &ti in &order[start..end] {
                bmin = v3_min(bmin, tri_min[ti]);
                bmax = v3_max(bmax, tri_max[ti]);
                cmin = v3_min(cmin, tri_cent[ti]);
                cmax = v3_max(cmax, tri_cent[ti]);
            }
            let pad = Vec3::new(AABB_PAD, AABB_PAD, AABB_PAD);
            nodes[nid].bmin = bmin - pad;
            nodes[nid].bmax = bmax + pad;

            if count <= leaf_sz {
                nodes[nid].left_or_start = start;
                nodes[nid].right_or_neg_count = -(count as isize);
                continue;
            }

            let cext = cmax - cmin;
            let cext_max = cext.max_abs();
            let mut best_axis: Option<usize> = None;
            let mut best_split_pos = 0.0;
            let mut best_cost = f64::INFINITY;

            if count > SAH_BINS && depth < MAX_SAFE_DEPTH && cext_max > 1e-9 {
                let parent_sa = aabb_surface_area(bmin, bmax).max(1e-18);
                for axis in 0..3 {
                    let ext = cext[axis];
                    if ext <= 1e-9 {
                        continue;
                    }
                    let inv_ext = SAH_BINS as f64 / ext;
                    let mut bin_cnt = [0usize; SAH_BINS];
                    let mut bin_min = [Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY); SAH_BINS];
                    let mut bin_max =
                        [Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY); SAH_BINS];
                    for &ti in &order[start..end] {
                        let b = (((tri_cent[ti][axis] - cmin[axis]) * inv_ext) as isize)
                            .clamp(0, (SAH_BINS - 1) as isize) as usize;
                        bin_cnt[b] += 1;
                        bin_min[b] = v3_min(bin_min[b], tri_min[ti]);
                        bin_max[b] = v3_max(bin_max[b], tri_max[ti]);
                    }

                    let mut left_min = [Vec3::ZERO; SAH_BINS - 1];
                    let mut left_max = [Vec3::ZERO; SAH_BINS - 1];
                    let mut left_cnt = [0usize; SAH_BINS - 1];
                    let mut acc_min = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
                    let mut acc_max =
                        Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
                    let mut acc_cnt = 0usize;
                    for k in 0..(SAH_BINS - 1) {
                        acc_min = v3_min(acc_min, bin_min[k]);
                        acc_max = v3_max(acc_max, bin_max[k]);
                        acc_cnt += bin_cnt[k];
                        left_min[k] = acc_min;
                        left_max[k] = acc_max;
                        left_cnt[k] = acc_cnt;
                    }

                    let mut r_min = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
                    let mut r_max =
                        Vec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
                    let mut r_cnt = 0usize;
                    let bin_w = ext * (1.0 / SAH_BINS as f64);
                    for k in (0..(SAH_BINS - 1)).rev() {
                        r_min = v3_min(r_min, bin_min[k + 1]);
                        r_max = v3_max(r_max, bin_max[k + 1]);
                        r_cnt += bin_cnt[k + 1];
                        if left_cnt[k] == 0 || r_cnt == 0 {
                            continue;
                        }
                        let cost = (left_cnt[k] as f64 * aabb_surface_area(left_min[k], left_max[k])
                            + r_cnt as f64 * aabb_surface_area(r_min, r_max))
                            / parent_sa;
                        if cost < best_cost {
                            best_cost = cost;
                            best_axis = Some(axis);
                            best_split_pos = cmin[axis] + (k + 1) as f64 * bin_w;
                        }
                    }
                }
            }

            let mid = if let Some(axis) = best_axis {
                scratch.clear();
                let mut n_left = 0usize;
                for idx in start..end {
                    let ti = order[idx];
                    if tri_cent[ti][axis] < best_split_pos {
                        order[start + n_left] = ti;
                        n_left += 1;
                    } else {
                        scratch.push(ti);
                    }
                }
                if n_left > 0 && n_left < count {
                    order[start + n_left..end].copy_from_slice(&scratch);
                    start + n_left
                } else {
                    // Restore partition order and fall back to median split
                    order[start + n_left..end].copy_from_slice(&scratch);
                    let fallback_axis = if cext.x() >= cext.y() && cext.x() >= cext.z() {
                        0
                    } else if cext.y() >= cext.z() {
                        1
                    } else {
                        2
                    };
                    if cext[fallback_axis] > 1e-12 {
                        let m_local = count / 2;
                        order[start..end].select_nth_unstable_by(m_local, |&a, &b| {
                            tri_cent[a][fallback_axis]
                                .partial_cmp(&tri_cent[b][fallback_axis])
                                .unwrap_or(std::cmp::Ordering::Equal)
                        });
                    }
                    start + count / 2
                }
            } else {
                let axis = if cext.x() >= cext.y() && cext.x() >= cext.z() {
                    0
                } else if cext.y() >= cext.z() {
                    1
                } else {
                    2
                };
                if cext[axis] > 1e-12 {
                    let m_local = count / 2;
                    order[start..end].select_nth_unstable_by(m_local, |&a, &b| {
                        tri_cent[a][axis]
                            .partial_cmp(&tri_cent[b][axis])
                            .unwrap_or(std::cmp::Ordering::Equal)
                    });
                }
                start + count / 2
            };

            let left_id = node_count;
            let right_id = node_count + 1;
            node_count += 2;
            nodes[nid].left_or_start = left_id;
            nodes[nid].right_or_neg_count = right_id as isize;
            // Push right first so left is visited first (DFS pre-order locality)
            stack.push((right_id, mid, end, depth + 1));
            stack.push((left_id, start, mid, depth + 1));
        }

        nodes.truncate(node_count);
        let tris: Vec<BvhTri> = order.into_iter().map(|idx| raw_tris[idx]).collect();
        Self {
            nodes,
            tris,
            max_depth,
            num_vertices: vertices.len(),
            bounds_min: global_min,
            bounds_max: global_max,
            cfg,
        }
    }

    #[inline]
    pub fn num_vertices(&self) -> usize {
        self.num_vertices
    }

    #[inline]
    pub fn num_triangles(&self) -> usize {
        self.tris.len()
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    #[inline]
    pub fn max_depth(&self) -> usize {
        self.max_depth
    }

    #[inline]
    pub fn bounds(&self) -> (Vec3, Vec3) {
        (self.bounds_min, self.bounds_max)
    }

    #[inline]
    pub fn cfg(&self) -> TriMeshBvhCfg {
        self.cfg
    }

    /// Return the material ID stored on original triangle `tri_idx`, or `-1` if not found.
    pub fn material_for_triangle(&self, tri_idx: i32) -> i32 {
        self.tris
            .iter()
            .find(|t| t.orig_idx == tri_idx)
            .map_or(-1, |t| t.mat_id)
    }

    /// Trace one ray through the SAH BVH using the stored [`TriMeshBvhCfg`] options.
    #[inline]
    pub fn raycast_single(&self, origin: Vec3, dir: Vec3, t_min: f64, t_max: f64) -> RayHit {
        self.raycast_single_opts(
            origin,
            dir,
            t_min,
            t_max,
            self.cfg.two_sided,
            self.cfg.flip_backface,
        )
    }

    /// Trace one ray through the SAH BVH with explicit culling/normal-flip overrides.
    pub fn raycast_single_opts(
        &self,
        origin: Vec3,
        dir: Vec3,
        t_min: f64,
        t_max: f64,
        two_sided: bool,
        flip_backface: bool,
    ) -> RayHit {
        if self.nodes.is_empty()
            || !v3_is_finite(origin)
            || !t_min.is_finite()
            || !t_max.is_finite()
            || t_min > t_max
        {
            return RayHit::miss(t_max);
        }
        let Some(d) = normalize_ray_dir(dir) else {
            return RayHit::miss(t_max);
        };
        let pre = PrecompDir::from_unit(d);
        self.raycast_precomp_opts(origin, &pre, t_min, t_max, two_sided, flip_backface)
    }

    #[inline]
    fn finalize_hit(
        &self,
        best_ti: Option<usize>,
        best_t: f64,
        origin: Vec3,
        d: Vec3,
        t_max: f64,
        flip_backface: bool,
    ) -> RayHit {
        match best_ti {
            Some(ti) => {
                let tri = &self.tris[ti];
                let mut n = tri.e1.cross(tri.e2);
                let nlen = n.norm();
                n = if nlen > 1e-18 { n / nlen } else { Vec3::EZ };
                if flip_backface && n.dot(d) > 0.0 {
                    n = -n;
                }
                RayHit {
                    hit: true,
                    dist: best_t,
                    point: origin + d * best_t,
                    normal: n,
                    tri_idx: tri.orig_idx,
                }
            }
            None => RayHit::miss(t_max),
        }
    }

    fn raycast_precomp_opts_deep(
        &self,
        origin: Vec3,
        ray: &PrecompDir,
        t_min: f64,
        t_max: f64,
        two_sided: bool,
        flip_backface: bool,
    ) -> RayHit {
        let d = ray.dir;
        let mut best_t = t_max;
        let mut best_ti: Option<usize> = None;
        let mut stack: Vec<(usize, f64)> = Vec::with_capacity(self.max_depth + 2);
        let mut curr = 0usize;

        loop {
            let node = &self.nodes[curr];
            if node.right_or_neg_count < 0 {
                let start = node.left_or_start;
                let end = start + (-node.right_or_neg_count) as usize;
                for ti in start..end {
                    let tri = &self.tris[ti];
                    if let Some(t_hit) = moller_trumbore(
                        origin,
                        d,
                        tri.v0,
                        tri.e1,
                        tri.e2,
                        t_min,
                        best_t,
                        best_ti.is_some(),
                        two_sided,
                    ) {
                        best_t = t_hit;
                        best_ti = Some(ti);
                    }
                }
            } else {
                let lc = node.left_or_start;
                let rc = node.right_or_neg_count as usize;
                let ln = &self.nodes[lc];
                let rn = &self.nodes[rc];
                let tl = intersect_aabb_precomp(origin, ray, ln.bmin, ln.bmax, t_min, best_t);
                let tr = intersect_aabb_precomp(origin, ray, rn.bmin, rn.bmax, t_min, best_t);
                match (tl, tr) {
                    (Some(tl_v), Some(tr_v)) => {
                        if tl_v <= tr_v {
                            stack.push((rc, tr_v));
                            curr = lc;
                        } else {
                            stack.push((lc, tl_v));
                            curr = rc;
                        }
                        continue;
                    }
                    (Some(_), None) => {
                        curr = lc;
                        continue;
                    }
                    (None, Some(_)) => {
                        curr = rc;
                        continue;
                    }
                    (None, None) => {}
                }
            }

            let mut popped = false;
            while let Some((nid, t_enter)) = stack.pop() {
                if t_enter <= best_t {
                    curr = nid;
                    popped = true;
                    break;
                }
            }
            if !popped {
                break;
            }
        }
        self.finalize_hit(best_ti, best_t, origin, d, t_max, flip_backface)
    }

    /// Fast BVH traversal using a precomputed reciprocal ray direction and fixed stack array.
    fn raycast_precomp_opts(
        &self,
        origin: Vec3,
        ray: &PrecompDir,
        t_min: f64,
        t_max: f64,
        two_sided: bool,
        flip_backface: bool,
    ) -> RayHit {
        if self.nodes.is_empty()
            || !v3_is_finite(origin)
            || !t_min.is_finite()
            || !t_max.is_finite()
            || t_min > t_max
        {
            return RayHit::miss(t_max);
        }
        let d = ray.dir;
        let mut best_t = t_max;
        let mut best_ti: Option<usize> = None;

        let root = &self.nodes[0];
        if intersect_aabb_precomp(origin, ray, root.bmin, root.bmax, t_min, best_t).is_none() {
            return RayHit::miss(t_max);
        }

        // Fixed stack eliminates per-ray heap allocation for all practical BVH depths (< 64).
        if self.max_depth >= 64 {
            return self.raycast_precomp_opts_deep(
                origin,
                ray,
                t_min,
                t_max,
                two_sided,
                flip_backface,
            );
        }
        let mut stack = [(0usize, 0.0_f64); 64];
        let mut sp = 0usize;
        let mut curr = 0usize;

        loop {
            let node = &self.nodes[curr];
            if node.right_or_neg_count < 0 {
                let start = node.left_or_start;
                let end = start + (-node.right_or_neg_count) as usize;
                for ti in start..end {
                    let tri = &self.tris[ti];
                    if let Some(t_hit) = moller_trumbore(
                        origin,
                        d,
                        tri.v0,
                        tri.e1,
                        tri.e2,
                        t_min,
                        best_t,
                        best_ti.is_some(),
                        two_sided,
                    ) {
                        best_t = t_hit;
                        best_ti = Some(ti);
                    }
                }
            } else {
                let lc = node.left_or_start;
                let rc = node.right_or_neg_count as usize;
                let ln = &self.nodes[lc];
                let rn = &self.nodes[rc];
                let tl = intersect_aabb_precomp(origin, ray, ln.bmin, ln.bmax, t_min, best_t);
                let tr = intersect_aabb_precomp(origin, ray, rn.bmin, rn.bmax, t_min, best_t);
                match (tl, tr) {
                    (Some(tl_v), Some(tr_v)) => {
                        if tl_v <= tr_v {
                            stack[sp] = (rc, tr_v);
                            sp += 1;
                            curr = lc;
                        } else {
                            stack[sp] = (lc, tl_v);
                            sp += 1;
                            curr = rc;
                        }
                        continue;
                    }
                    (Some(_), None) => {
                        curr = lc;
                        continue;
                    }
                    (None, Some(_)) => {
                        curr = rc;
                        continue;
                    }
                    (None, None) => {}
                }
            }

            let mut popped = false;
            while sp > 0 {
                sp -= 1;
                let (nid, t_enter) = stack[sp];
                if t_enter <= best_t {
                    curr = nid;
                    popped = true;
                    break;
                }
            }
            if !popped {
                break;
            }
        }

        self.finalize_hit(best_ti, best_t, origin, d, t_max, flip_backface)
    }

    /// Brute-force O(F) ray-triangle intersection (reference oracle for BVH parity tests).
    pub fn raycast_brute_force(
        &self,
        origin: Vec3,
        dir: Vec3,
        t_min: f64,
        t_max: f64,
    ) -> RayHit {
        if self.tris.is_empty()
            || !v3_is_finite(origin)
            || !t_min.is_finite()
            || !t_max.is_finite()
            || t_min > t_max
        {
            return RayHit::miss(t_max);
        }
        let Some(d) = normalize_ray_dir(dir) else {
            return RayHit::miss(t_max);
        };
        let mut best_t = t_max;
        let mut best_ti: Option<usize> = None;
        for (ti, tri) in self.tris.iter().enumerate() {
            if let Some(t_hit) = moller_trumbore(
                origin,
                d,
                tri.v0,
                tri.e1,
                tri.e2,
                t_min,
                best_t,
                best_ti.is_some(),
                self.cfg.two_sided,
            ) {
                best_t = t_hit;
                best_ti = Some(ti);
            }
        }
        match best_ti {
            Some(ti) => {
                let tri = &self.tris[ti];
                let mut n = tri.e1.cross(tri.e2);
                let nlen = n.norm();
                n = if nlen > 1e-18 { n / nlen } else { Vec3::EZ };
                if self.cfg.flip_backface && n.dot(d) > 0.0 {
                    n = -n;
                }
                RayHit {
                    hit: true,
                    dist: best_t,
                    point: origin + d * best_t,
                    normal: n,
                    tri_idx: tri.orig_idx,
                }
            }
            None => RayHit::miss(t_max),
        }
    }

    /// Parallel Rayon batch raycast over matching `origins` and `dirs` slices.
    pub fn raycast_batch(
        &self,
        origins: &[Vec3],
        dirs: &[Vec3],
        t_min: f64,
        t_max: f64,
    ) -> Vec<RayHit> {
        assert_eq!(
            origins.len(),
            dirs.len(),
            "origins length {} != dirs length {}",
            origins.len(),
            dirs.len()
        );
        origins
            .par_iter()
            .zip(dirs.par_iter())
            .map(|(&o, &d)| self.raycast_single(o, d, t_min, t_max))
            .collect()
    }
}

/// Generate a watertight axis-aligned box mesh (8 vertices, 12 triangles, outward normals)
/// matching `flexgraph.sensors.bvh.make_box_mesh`.
pub fn make_box_mesh(center: Vec3, half_extents: Vec3) -> (Vec<Vec3>, Vec<[usize; 3]>) {
    let hx = half_extents.x();
    let hy = half_extents.y();
    let hz = half_extents.z();
    assert!(
        hx > 0.0 && hy > 0.0 && hz > 0.0,
        "half_extents must be strictly positive"
    );
    let cx = center.x();
    let cy = center.y();
    let cz = center.z();
    let verts = vec![
        Vec3::new(cx - hx, cy - hy, cz - hz), // 0
        Vec3::new(cx + hx, cy - hy, cz - hz), // 1
        Vec3::new(cx + hx, cy + hy, cz - hz), // 2
        Vec3::new(cx - hx, cy + hy, cz - hz), // 3
        Vec3::new(cx - hx, cy - hy, cz + hz), // 4
        Vec3::new(cx + hx, cy - hy, cz + hz), // 5
        Vec3::new(cx + hx, cy + hy, cz + hz), // 6
        Vec3::new(cx - hx, cy + hy, cz + hz), // 7
    ];
    let faces = vec![
        [4, 5, 6],
        [4, 6, 7], // +Z top
        [0, 2, 1],
        [0, 3, 2], // -Z bottom
        [1, 2, 6],
        [1, 6, 5], // +X front
        [0, 4, 7],
        [0, 7, 3], // -X back
        [2, 3, 7],
        [2, 7, 6], // +Y left
        [0, 1, 5],
        [0, 5, 4], // -Y right
    ];
    (verts, faces)
}

// ============================================================================
// 2. Lipschitz-Safe SDF Sphere-Tracing Raycaster
// ============================================================================

/// Parameters controlling SDF sphere-tracing accuracy and Lipschitz safety.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SdfRaycastCfg {
    /// Minimum ray travel distance (m).
    pub t_min: f64,
    /// Maximum ray travel distance (m).
    pub t_max: f64,
    /// Maximum sphere-tracing iterations per ray.
    pub max_steps: usize,
    /// Surface hit threshold `|phi| <= hit_eps` (m).
    pub hit_eps: f64,
    /// Bisection refinement stopping tolerance (m).
    pub bisect_tol: f64,
    /// Maximum bisection steps when crossing `phi = 0`.
    pub bisect_iters: usize,
    /// Base step fraction of `phi` (automatically reduced when `sdf.lipschitz() > 1`).
    pub step_scale: f64,
    /// Maximum allowed step length (m) to prevent tunneling across thin features.
    pub max_step_m: f64,
    /// Enable Keinert over-relaxation (`omega = 1.5`) when `sdf.lipschitz() <= 1.0`.
    pub use_overrelax: bool,
    /// Recompute hit normal via central finite differences instead of `SdfQuery::normal`.
    pub use_central_diff_normal: bool,
}

impl Default for SdfRaycastCfg {
    fn default() -> Self {
        Self {
            t_min: 0.0,
            t_max: 10.0,
            max_steps: 256,
            hit_eps: 1e-7,
            bisect_tol: 1e-11,
            bisect_iters: 40,
            step_scale: 1.0,
            max_step_m: 1.0e9,
            use_overrelax: true,
            use_central_diff_normal: false,
        }
    }
}

/// Trace a single ray against any [`SdfField`] using Lipschitz-safe sphere tracing with the
/// Keinert empty-sphere over-relaxation invariant and bisection refinement.
pub fn raycast_sdf_single(
    sdf: &dyn SdfField,
    origin: Vec3,
    dir: Vec3,
    cfg: &SdfRaycastCfg,
) -> RayHit {
    if !v3_is_finite(origin)
        || !cfg.t_min.is_finite()
        || !cfg.t_max.is_finite()
        || cfg.t_min > cfg.t_max
    {
        return RayHit::miss(cfg.t_max);
    }
    let Some(d) = normalize_ray_dir(dir) else {
        return RayHit::miss(cfg.t_max);
    };

    let t_min = cfg.t_min;
    let t_max = cfg.t_max;
    let hit_eps = cfg.hit_eps.max(1e-12);
    let bisect_tol = cfg.bisect_tol.max(1e-13);
    let max_step_m = cfg.max_step_m.max(hit_eps);

    let lip = sdf.lipschitz().max(1.0);
    let is_exact = lip <= 1.0 + 1e-9;
    let step_scale = if is_exact {
        cfg.step_scale.clamp(0.05, 1.0)
    } else {
        cfg.step_scale.min(0.85 / lip).clamp(0.05, 0.7)
    };

    let finalize_hit = |t_hit: f64, q_normal: Vec3| -> RayHit {
        let p = origin + d * t_hit;
        let normal = if cfg.use_central_diff_normal {
            finite_diff_gradient(sdf, p, 1e-6).normalized_or(q_normal)
        } else {
            q_normal
        };
        RayHit {
            hit: true,
            dist: t_hit,
            point: p,
            normal,
            tri_idx: -1,
        }
    };

    let mut t = t_min;
    let mut h = sdf.query(origin + d * t);
    if !h.phi.is_finite() {
        return RayHit::miss(t_max);
    }
    if h.phi <= hit_eps {
        if h.phi > 0.0 {
            let denom = -d.dot(h.normal);
            if denom > 0.05 {
                let t_ref = (t + h.phi / denom).min(t_max);
                let hr = sdf.query(origin + d * t_ref);
                if hr.phi.is_finite() && hr.phi.abs() <= h.phi.abs() {
                    t = t_ref;
                    h = hr;
                }
            }
        }
        return finalize_hit(t, h.normal);
    }

    let mut omega = if cfg.use_overrelax && is_exact {
        1.5
    } else {
        1.0
    };

    for _ in 0..cfg.max_steps {
        let base_step = step_scale * h.phi;
        let mut cand_step = if omega > 1.0 {
            omega * base_step
        } else {
            base_step
        };
        let mut overrelaxed = omega > 1.0;
        if cand_step > max_step_m {
            cand_step = max_step_m;
            overrelaxed = false;
        }
        if cand_step < hit_eps * 0.25 {
            cand_step = hit_eps * 0.25;
            overrelaxed = false;
        }

        let prev_t = t;
        let prev_phi = h.phi;
        let mut t_next = t + cand_step;
        let mut clamped_end = false;
        if t_next > t_max {
            if t >= t_max {
                break;
            }
            t_next = t_max;
            cand_step = t_next - t;
            clamped_end = true;
            overrelaxed = omega > 1.0 && cand_step > base_step;
        }

        let mut h_next = sdf.query(origin + d * t_next);
        if !h_next.phi.is_finite() {
            return RayHit::miss(t_max);
        }

        // Keinert empty-sphere overlap invariant prevents tunneling under over-relaxation.
        if overrelaxed && (h_next.phi < 0.0 || prev_phi + h_next.phi < cand_step) {
            omega = 1.0;
            let safe_step = base_step.min(max_step_m);
            t_next = prev_t + safe_step;
            clamped_end = false;
            if t_next >= t_max {
                t_next = t_max;
                clamped_end = true;
            }
            h_next = sdf.query(origin + d * t_next);
            if !h_next.phi.is_finite() {
                return RayHit::miss(t_max);
            }
        }

        t = t_next;
        h = h_next;

        if h.phi <= 0.0 {
            if h.phi < -bisect_tol && (t - prev_t) > bisect_tol {
                let mut lo = prev_t;
                let mut hi = t;
                for _ in 0..cfg.bisect_iters {
                    if hi - lo <= bisect_tol {
                        break;
                    }
                    let mid = 0.5 * (lo + hi);
                    let hm = sdf.query(origin + d * mid);
                    if hm.phi <= 0.0 {
                        hi = mid;
                        if hm.phi.abs() <= bisect_tol {
                            lo = mid;
                            break;
                        }
                    } else {
                        lo = mid;
                        if hm.phi.abs() <= bisect_tol {
                            hi = mid;
                            break;
                        }
                    }
                }
                t = 0.5 * (lo + hi);
                h = sdf.query(origin + d * t);
            }
            return finalize_hit(t, h.normal);
        }

        if h.phi <= hit_eps {
            let denom = -d.dot(h.normal);
            if denom > 0.05 {
                let t_ref = t + h.phi / denom;
                if t_ref <= t_max {
                    let hr = sdf.query(origin + d * t_ref);
                    if hr.phi.is_finite() && hr.phi.abs() <= h.phi.abs() {
                        t = t_ref;
                        h = hr;
                    }
                }
            }
            return finalize_hit(t, h.normal);
        }

        if clamped_end {
            break;
        }
    }

    RayHit::miss(t_max)
}

/// Parallel Rayon batch SDF raycast over matching `origins` and `dirs` slices.
pub fn raycast_sdf_batch(
    sdf: &dyn SdfField,
    origins: &[Vec3],
    dirs: &[Vec3],
    cfg: &SdfRaycastCfg,
) -> Vec<RayHit> {
    assert_eq!(
        origins.len(),
        dirs.len(),
        "origins length {} != dirs length {}",
        origins.len(),
        dirs.len()
    );
    origins
        .par_iter()
        .zip(dirs.par_iter())
        .map(|(&o, &d)| raycast_sdf_single(sdf, o, d, cfg))
        .collect()
}

// ============================================================================
// 3. Multi-Beam LiDAR Forward Local Heightmap Sampler (`v2_lidar_heightmap`)
// ============================================================================

/// Configuration for the head-yaw-aligned forward local heightmap grid sensor
/// matching `flexgraph.sensors.v2_lidar_heightmap.V2Mid360HeightmapSensor`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LidarHeightmapCfg {
    /// Longitudinal grid samples (`H`, forward direction).
    pub rows: usize,
    /// Lateral grid samples (`W`, left-right symmetric axis).
    pub cols: usize,
    /// Longitudinal forward range `[x_min, x_max]` (m).
    pub x_range: [f64; 2],
    /// Lateral half-span `y_half` (m); samples span `[-y_half, +y_half]`.
    pub y_half: f64,
    /// Wheel-bottom reference elevation relative to the head plate origin (m).
    pub wheel_bot_z_rel_plate_m: f64,
    /// Baseline Gaussian range noise standard deviation at near edge (m).
    pub range_noise_std: f64,
    /// Dropout probability at the far edge (`u_norm = 1.0`).
    pub dropout_prob_far: f64,
    /// Downward ray start offset above head Z when querying BVH or SDF (m).
    pub ray_start_z: f64,
    /// Maximum downward ray travel distance (m).
    pub max_dist: f64,
    /// Minimum clamped relative height output (m).
    pub h_min: f64,
    /// Maximum clamped relative height output (m).
    pub h_max: f64,
    /// When `true` (default, matches `v2_lidar_heightmap.py`), body local `-X` is forward.
    pub forward_is_neg_x: bool,
}

impl Default for LidarHeightmapCfg {
    fn default() -> Self {
        Self {
            rows: 12,
            cols: 8,
            x_range: [0.12, 1.44],
            y_half: 0.42,
            wheel_bot_z_rel_plate_m: -0.07823,
            range_noise_std: 0.004,
            dropout_prob_far: 0.03,
            ray_start_z: 1.5,
            max_dist: 4.0,
            h_min: -0.25,
            h_max: 0.25,
            forward_is_neg_x: true,
        }
    }
}

/// Evaluate the 4-slot parametric obstacle elevation field matching `eval_obs_field_torch`.
///
/// - Slot 0 (`obs[0..4]`): `[h0, x_start, x_end, steep_k]` sigmoid step/slab.
/// - Slots 1..=3 (`obs[4*k..4*k+4]`): `[h_i, cx_i, cy_i, inv_2r2_i]` Gaussian bumps.
#[inline]
pub fn eval_obs_field(wx: f64, wy: f64, obs_field: &[f64; 16]) -> f64 {
    let mut z = 0.0;
    let h0 = obs_field[0];
    let sk0 = obs_field[3];
    if h0 != 0.0 && sk0 > 0.0 {
        let u1 = (sk0 * (obs_field[1] - wx)).clamp(-30.0, 30.0);
        let s1 = 1.0 / (1.0 + (-u1).exp());
        let s2 = if obs_field[2] > -1e3 {
            let u2 = (sk0 * (obs_field[2] - wx)).clamp(-30.0, 30.0);
            1.0 / (1.0 + (-u2).exp())
        } else {
            0.0
        };
        z += h0 * (s1 - s2);
    }
    for slot in 1..4 {
        let sb = slot * 4;
        let hi = obs_field[sb];
        let inv2r2 = obs_field[sb + 3];
        if hi != 0.0 && inv2r2 > 0.0 {
            let dx = wx - obs_field[sb + 1];
            let dy = wy - obs_field[sb + 2];
            let arg = (dx * dx + dy * dy) * inv2r2;
            if arg < 20.0 {
                z += hi * (-arg).exp();
            }
        }
    }
    z
}

#[inline]
fn hm_splitmix_u01(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Extract horizontal forward (`fwd_xy`) and left-lateral (`lat_xy`) unit vectors from head quat.
#[inline]
fn head_yaw_axes(head_quat: Quat, forward_is_neg_x: bool) -> ((f64, f64), (f64, f64)) {
    let q = if q_is_finite(head_quat) {
        head_quat.normalized()
    } else {
        Quat::IDENTITY
    };
    let [qx, qy, qz, qw] = q.0;
    let sign = if forward_is_neg_x { -1.0 } else { 1.0 };
    let fx_raw = sign * (1.0 - 2.0 * (qy * qy + qz * qz));
    let fy_raw = sign * (2.0 * (qx * qy + qw * qz));
    let fnrm = (fx_raw * fx_raw + fy_raw * fy_raw).sqrt();
    let (fx, fy) = if fnrm > 1e-6 {
        (fx_raw / fnrm, fy_raw / fnrm)
    } else {
        (sign, 0.0)
    };
    // Right-handed lateral axis in horizontal plane: up x fwd = (-fy, fx)
    ((fx, fy), (-fy, fx))
}

#[allow(clippy::too_many_arguments)]
fn sample_lidar_heightmap_into(
    cfg: &LidarHeightmapCfg,
    head_pos: Vec3,
    head_quat: Quat,
    ground_geom: &[f64; 5],
    obs_field: &[f64; 16],
    pitch_roll_bias: Option<[f64; 2]>,
    noise: bool,
    rng_seed: u64,
    out: &mut [f64],
) {
    let h = cfg.rows;
    let w = cfg.cols;
    let total = h * w;
    if total == 0 || !v3_is_finite(head_pos) {
        out.fill(0.0);
        return;
    }
    let ((fx, fy), (lx, ly)) = head_yaw_axes(head_quat, cfg.forward_is_neg_x);
    let ref_z = head_pos.z() + cfg.wheel_bot_z_rel_plate_m;
    let [x_min, x_max] = cfg.x_range;
    let inv_hm1 = if h > 1 { 1.0 / (h - 1) as f64 } else { 0.0 };
    let inv_wm1 = if w > 1 { 1.0 / (w - 1) as f64 } else { 0.0 };

    for hi in 0..h {
        let u_norm = if h > 1 { hi as f64 * inv_hm1 } else { 0.0 };
        let u = x_min + (x_max - x_min) * u_norm;
        let row = hi * w;
        for wi in 0..w {
            let v_norm = if w > 1 { wi as f64 * inv_wm1 } else { 0.5 };
            let v = -cfg.y_half + 2.0 * cfg.y_half * v_norm;
            let wx = head_pos.x() + u * fx + v * lx;
            let wy = head_pos.y() + u * fy + v * ly;

            let mut z_g = ground_geom[0] * wx + ground_geom[1] * wy;
            if ground_geom[2] != 0.0 {
                z_g += ground_geom[2] * (ground_geom[3] * wx).sin() * (ground_geom[4] * wy).cos();
            }
            z_g += eval_obs_field(wx, wy, obs_field);

            let mut h_rel = z_g - ref_z;
            if let Some([dpitch, droll]) = pitch_roll_bias {
                h_rel += u * dpitch + v * droll;
            }
            if noise {
                let idx = (row + wi + 1) as u64;
                let mut st = rng_seed
                    ^ idx
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        .wrapping_add(0x517C_C1B7_2722_0A95);
                let u1 = hm_splitmix_u01(&mut st).max(1e-12);
                let u2 = hm_splitmix_u01(&mut st);
                let g0 = (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos();
                let scale = 1.0 + 0.5 * u_norm;
                h_rel += cfg.range_noise_std * scale * g0;
                if cfg.dropout_prob_far > 0.0
                    && hm_splitmix_u01(&mut st) < cfg.dropout_prob_far * u_norm
                {
                    h_rel = 0.0;
                }
            }
            out[row + wi] = h_rel.clamp(cfg.h_min, cfg.h_max);
        }
    }
}

/// Sample one head-yaw-aligned analytic local heightmap (`[rows * cols]` row-major `hi * cols + wi`)
/// matching `v2_lidar_heightmap.py`.
#[allow(clippy::too_many_arguments)]
pub fn sample_lidar_heightmap(
    cfg: &LidarHeightmapCfg,
    head_pos: Vec3,
    head_quat: Quat,
    ground_geom: &[f64; 5],
    obs_field: &[f64; 16],
    pitch_roll_bias: Option<[f64; 2]>,
    noise: bool,
    rng_seed: u64,
) -> Vec<f64> {
    let mut out = vec![0.0; cfg.rows * cfg.cols];
    sample_lidar_heightmap_into(
        cfg,
        head_pos,
        head_quat,
        ground_geom,
        obs_field,
        pitch_roll_bias,
        noise,
        rng_seed,
        &mut out,
    );
    out
}

/// Parallel Rayon batch version of [`sample_lidar_heightmap`].
///
/// Returns flat `[B * rows * cols]` elevation grid in row-major `[b, hi, wi]` order.
#[allow(clippy::too_many_arguments)]
pub fn sample_lidar_heightmap_batch(
    cfg: &LidarHeightmapCfg,
    head_poses: &[(Vec3, Quat)],
    ground_geoms: &[[f64; 5]],
    obs_fields: &[[f64; 16]],
    pitch_roll_biases: Option<&[[f64; 2]]>,
    noise: bool,
    rng_seed: u64,
) -> Vec<f64> {
    let b = head_poses.len();
    assert_eq!(
        ground_geoms.len(),
        b,
        "ground_geoms len {} != batch {b}",
        ground_geoms.len()
    );
    assert_eq!(
        obs_fields.len(),
        b,
        "obs_fields len {} != batch {b}",
        obs_fields.len()
    );
    if let Some(pr) = pitch_roll_biases {
        assert_eq!(pr.len(), b, "pitch_roll_biases len {} != batch {b}", pr.len());
    }
    let hw = cfg.rows * cfg.cols;
    let mut out = vec![0.0; b * hw];
    // Write directly into each output chunk (zero per-item temporary Vec allocation/copy).
    out.par_chunks_mut(hw.max(1))
        .enumerate()
        .for_each(|(bi, chunk)| {
            if bi >= b {
                return;
            }
            let pr = pitch_roll_biases.map(|s| s[bi]);
            let seed_b = rng_seed ^ ((bi as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
            sample_lidar_heightmap_into(
                cfg,
                head_poses[bi].0,
                head_poses[bi].1,
                &ground_geoms[bi],
                &obs_fields[bi],
                pr,
                noise,
                seed_b,
                chunk,
            );
        });
    out
}

/// Sample a head-yaw-aligned heightmap directly from a [`GridHeightFieldSdf`] with optional
/// hybrid [`TriMeshBvh`] downward ray fusion (taking `max(z_grid, z_mesh_hit)`).
pub fn sample_lidar_heightmap_from_grid(
    cfg: &LidarHeightmapCfg,
    head_pos: Vec3,
    head_quat: Quat,
    grid: &GridHeightFieldSdf,
    mesh_bvh: Option<&TriMeshBvh>,
) -> Vec<f64> {
    let h = cfg.rows;
    let w = cfg.cols;
    let total = h * w;
    if total == 0 || !v3_is_finite(head_pos) {
        return vec![0.0; total];
    }
    let ((fx, fy), (lx, ly)) = head_yaw_axes(head_quat, cfg.forward_is_neg_x);
    let ref_z = head_pos.z() + cfg.wheel_bot_z_rel_plate_m;
    let [x_min, x_max] = cfg.x_range;
    let down_pre = PrecompDir::from_unit(Vec3::new(0.0, 0.0, -1.0));
    let ray_z = head_pos.z() + cfg.ray_start_z;
    let mut out = Vec::with_capacity(total);

    for hi in 0..h {
        let u_norm = if h > 1 {
            hi as f64 / (h - 1) as f64
        } else {
            0.0
        };
        let u = x_min + (x_max - x_min) * u_norm;
        for wi in 0..w {
            let v_norm = if w > 1 {
                wi as f64 / (w - 1) as f64
            } else {
                0.5
            };
            let v = -cfg.y_half + 2.0 * cfg.y_half * v_norm;
            let wx = head_pos.x() + u * fx + v * lx;
            let wy = head_pos.y() + u * fy + v * ly;
            let (mut z_g, _nrm) = grid.sample_height_and_normal(wx, wy);
            if let Some(bvh) = mesh_bvh {
                let ray_o = Vec3::new(wx, wy, ray_z);
                let hit = bvh.raycast_precomp_opts(
                    ray_o,
                    &down_pre,
                    0.0,
                    cfg.max_dist,
                    bvh.cfg.two_sided,
                    bvh.cfg.flip_backface,
                );
                if hit.hit {
                    z_g = z_g.max(hit.point.z());
                }
            }
            out.push((z_g - ref_z).clamp(cfg.h_min, cfg.h_max));
        }
    }
    out
}

/// Sample a head-yaw-aligned heightmap by casting downward vertical rays against any [`SdfField`].
pub fn sample_lidar_heightmap_from_sdf(
    cfg: &LidarHeightmapCfg,
    head_pos: Vec3,
    head_quat: Quat,
    sdf: &dyn SdfField,
    ray_cfg: &SdfRaycastCfg,
) -> Vec<f64> {
    let h = cfg.rows;
    let w = cfg.cols;
    let total = h * w;
    if total == 0 || !v3_is_finite(head_pos) {
        return vec![0.0; total];
    }
    let ((fx, fy), (lx, ly)) = head_yaw_axes(head_quat, cfg.forward_is_neg_x);
    let ref_z = head_pos.z() + cfg.wheel_bot_z_rel_plate_m;
    let [x_min, x_max] = cfg.x_range;
    let down = Vec3::new(0.0, 0.0, -1.0);
    let mut local_cfg = *ray_cfg;
    local_cfg.t_min = 0.0;
    local_cfg.t_max = cfg.max_dist.max(ray_cfg.hit_eps);

    let mut out = Vec::with_capacity(total);
    for hi in 0..h {
        let u_norm = if h > 1 {
            hi as f64 / (h - 1) as f64
        } else {
            0.0
        };
        let u = x_min + (x_max - x_min) * u_norm;
        for wi in 0..w {
            let v_norm = if w > 1 {
                wi as f64 / (w - 1) as f64
            } else {
                0.5
            };
            let v = -cfg.y_half + 2.0 * cfg.y_half * v_norm;
            let wx = head_pos.x() + u * fx + v * lx;
            let wy = head_pos.y() + u * fy + v * ly;
            let ray_o = Vec3::new(wx, wy, head_pos.z() + cfg.ray_start_z);
            let hit = raycast_sdf_single(sdf, ray_o, down, &local_cfg);
            let h_rel = if hit.hit {
                hit.point.z() - ref_z
            } else {
                0.0
            };
            out.push(h_rel.clamp(cfg.h_min, cfg.h_max));
        }
    }
    out
}

/// Exact left-right Z2 reflection along the lateral Y axis (`cols`) matching `mirror_heightmap`.
pub fn mirror_lidar_heightmap(hm: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    assert_eq!(
        hm.len(),
        rows * cols,
        "heightmap length {} != rows * cols ({})",
        hm.len(),
        rows * cols
    );
    let mut out = vec![0.0; hm.len()];
    for hi in 0..rows {
        let base = hi * cols;
        for wi in 0..cols {
            out[base + wi] = hm[base + (cols - 1 - wi)];
        }
    }
    out
}

// ============================================================================
// 4. Visuo-Tactile GelSight-Style Elastomer Pad Sensor
// ============================================================================

/// Configuration for the optical elastomer tactile pad matching `GelSightCfg`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VisuotactileCfg {
    /// Taxel image width (`W`, local `+X` axis).
    pub width: usize,
    /// Taxel image height (`H`, local `+Y` axis).
    pub height: usize,
    /// Physical pad width along local `+X` (m).
    pub pad_width_m: f64,
    /// Physical pad height along local `+Y` (m).
    pub pad_height_m: f64,
    /// Elastomer silicone gel thickness (m).
    pub gel_thickness_m: f64,
    /// Ray launch distance behind gel backing (m).
    pub probe_back_m: f64,
    /// Separable Gaussian elastomer membrane smoothing radius (px).
    pub elastomer_sigma_px: f64,
    /// Number of discrete optical marker rows.
    pub marker_rows: usize,
    /// Number of discrete optical marker columns.
    pub marker_cols: usize,
    /// Tangential slip-to-shear compliance gain (s).
    pub shear_compliance: f64,
    /// Maximum tangential elastomer displacement clamp (m).
    pub max_shear_m: f64,
    /// Poisson lateral bulge coupling coefficient under normal indentation gradient.
    pub poisson_ratio: f64,
    /// Photometric slope gain for surface normal computation.
    pub normal_gain: f64,
    /// Calibrated normal force integration stiffness scale (N/m^3).
    pub stiffness_n_per_m3: f64,
    /// Shear-to-normal integration stiffness factor (matches `0.45` in `visuotactile_gpu.py`).
    pub shear_force_scale: f64,
    /// Coulomb friction coefficient used to compute incipient [`VisuotactileReading::slip_ratio`].
    pub friction_mu: f64,
    /// Base elastomer diffuse albedo `[r, g, b]`.
    pub base_albedo: [f64; 3],
    /// Draw anti-aliased optical tracking marker dots into the RGB image.
    pub draw_markers: bool,
    /// Optical marker dot radius (px).
    pub marker_radius_px: f64,
}

impl Default for VisuotactileCfg {
    fn default() -> Self {
        Self {
            width: 64,
            height: 64,
            pad_width_m: 0.024,
            pad_height_m: 0.024,
            gel_thickness_m: 0.0040,
            probe_back_m: 0.025,
            elastomer_sigma_px: 1.4,
            marker_rows: 7,
            marker_cols: 7,
            shear_compliance: 0.006,
            max_shear_m: 0.0025,
            poisson_ratio: 0.42,
            normal_gain: 2.6,
            stiffness_n_per_m3: 1.8e7,
            shear_force_scale: 0.45,
            friction_mu: 0.8,
            base_albedo: [0.40, 0.41, 0.43],
            draw_markers: true,
            marker_radius_px: 1.4,
        }
    }
}

/// Relative rigid-body kinematics between the tactile pad and the contacting indenter object.
#[derive(Copy, Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TactileMotion {
    /// Sensor world linear velocity (m/s).
    pub sensor_lin_vel: Vec3,
    /// Sensor world angular velocity (rad/s).
    pub sensor_ang_vel: Vec3,
    /// Contacting object reference origin in world coordinates (m).
    pub obj_pos: Vec3,
    /// Contacting object world linear velocity (m/s).
    pub obj_lin_vel: Vec3,
    /// Contacting object world angular velocity (rad/s).
    pub obj_ang_vel: Vec3,
}

/// Output fields from [`eval_visuotactile_pad`] and [`eval_visuotactile_pad_mesh`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisuotactileReading {
    pub width: usize,
    pub height: usize,
    /// Smoothed indentation depth map `[H * W]` (m, in `[0, gel_thickness_m]`).
    pub depth: Vec<f64>,
    /// Local elastomer unit surface normals `[H * W]`.
    pub normals: Vec<Vec3>,
    /// Dense 2D tangential shear displacement field `[H * W]` `(du, dv)` (m).
    pub shear_field: Vec<[f64; 2]>,
    /// Smoothed relative tangential slip velocity field `[H * W]` `(su, sv)` (m/s).
    pub slip_vel: Vec<[f64; 2]>,
    /// Displaced discrete marker coordinates `[marker_rows * marker_cols]` `(u, v)` (m).
    pub marker_pos: Vec<[f64; 2]>,
    /// Displaced discrete marker shear vectors `[marker_rows * marker_cols]` `(du, dv)` (m).
    pub marker_disp: Vec<[f64; 2]>,
    /// 3-LED photometric RGB shading `[H * W]` in `[0, 1]`.
    pub rgb: Vec<[f64; 3]>,
    /// Integrated normal contact force `F_z` (N).
    pub total_normal_force: f64,
    /// Integrated tangential shear force `(F_x, F_y)` (N).
    pub total_shear_force: [f64; 2],
    /// Integrated 3D tactile force estimate `[F_x, F_y, F_z]` (N).
    pub contact_force_est: Vec3,
    /// Coulomb slip utilization ratio `||F_shear|| / (mu * F_normal)` (`0.0` when unloaded).
    pub slip_ratio: f64,
    /// Fraction of taxels in active contact (`depth > 1e-6` m).
    pub contact_area_frac: f64,
    /// Peak smoothed indentation depth across the pad (m).
    pub max_depth: f64,
}

/// Maximum allowed taxel count (`width * height`) for visuotactile pad evaluation (`2048 x 2048`).
pub const MAX_VISUOTACTILE_PIXELS: usize = 4_194_304;
/// Maximum allowed discrete marker count (`marker_rows * marker_cols`) for visuotactile evaluation (`256 x 256`).
pub const MAX_VISUOTACTILE_MARKERS: usize = 65_536;

/// Validate visuotactile pixel and marker allocation budgets using checked arithmetic.
pub fn validate_visuotactile_budget(cfg: &VisuotactileCfg) -> Result<(usize, usize), String> {
    let hw = cfg
        .width
        .checked_mul(cfg.height)
        .ok_or_else(|| format!("overflow computing visuotactile width * height ({} * {})", cfg.width, cfg.height))?;
    if hw > MAX_VISUOTACTILE_PIXELS {
        return Err(format!(
            "visuotactile pixel count {hw} ({}x{}) exceeds budget {MAX_VISUOTACTILE_PIXELS}",
            cfg.width, cfg.height
        ));
    }
    let mm = cfg.marker_rows.checked_mul(cfg.marker_cols).ok_or_else(|| {
        format!(
            "overflow computing visuotactile marker_rows * marker_cols ({} * {})",
            cfg.marker_rows, cfg.marker_cols
        )
    })?;
    if mm > MAX_VISUOTACTILE_MARKERS {
        return Err(format!(
            "visuotactile marker count {mm} ({}x{}) exceeds budget {MAX_VISUOTACTILE_MARKERS}",
            cfg.marker_rows, cfg.marker_cols
        ));
    }
    let rgb_bytes = hw
        .checked_mul(std::mem::size_of::<[f64; 3]>())
        .ok_or_else(|| "overflow computing visuotactile RGB buffer byte size".to_string())?;
    if rgb_bytes > isize::MAX as usize {
        return Err(format!("visuotactile RGB buffer byte size {rgb_bytes} exceeds isize::MAX"));
    }
    Ok((hw, mm))
}

fn try_alloc_zeroed<T: Copy>(len: usize, default_val: T, what: &str) -> Result<Vec<T>, String> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|e| format!("failed to allocate {what} ({len} elements): {e}"))?;
    v.resize(len, default_val);
    Ok(v)
}

fn try_with_capacity<T>(cap: usize, what: &str) -> Result<Vec<T>, String> {
    let mut v = Vec::new();
    v.try_reserve_exact(cap)
        .map_err(|e| format!("failed to allocate {what} (capacity {cap}): {e}"))?;
    Ok(v)
}

impl VisuotactileReading {
    fn empty(width: usize, height: usize, mr: usize, mc: usize) -> Self {
        let (hw, mm, ow, oh) = match (width.checked_mul(height), mr.checked_mul(mc)) {
            (Some(hw), Some(mm)) if hw <= MAX_VISUOTACTILE_PIXELS && mm <= MAX_VISUOTACTILE_MARKERS => {
                (hw, mm, width, height)
            }
            _ => (0, 0, 0, 0),
        };
        Self {
            width: ow,
            height: oh,
            depth: vec![0.0; hw],
            normals: vec![Vec3::EZ; hw],
            shear_field: vec![[0.0, 0.0]; hw],
            slip_vel: vec![[0.0, 0.0]; hw],
            marker_pos: vec![[0.0, 0.0]; mm],
            marker_disp: vec![[0.0, 0.0]; mm],
            rgb: vec![[0.0, 0.0, 0.0]; hw],
            total_normal_force: 0.0,
            total_shear_force: [0.0, 0.0],
            contact_force_est: Vec3::ZERO,
            slip_ratio: 0.0,
            contact_area_frac: 0.0,
            max_depth: 0.0,
        }
    }
}

#[inline]
fn compute_local_slip(
    hit_w: Vec3,
    sensor_pos: Vec3,
    sx_ax: Vec3,
    sy_ax: Vec3,
    motion: &TactileMotion,
) -> [f64; 2] {
    let v_sen = motion.sensor_lin_vel + motion.sensor_ang_vel.cross(hit_w - sensor_pos);
    let v_obj = motion.obj_lin_vel + motion.obj_ang_vel.cross(hit_w - motion.obj_pos);
    let v_rel = v_obj - v_sen;
    [v_rel.dot(sx_ax), v_rel.dot(sy_ax)]
}

#[inline]
fn pow22(x: f64) -> f64 {
    let x2 = x * x;
    let x4 = x2 * x2;
    let x8 = x4 * x4;
    let x16 = x8 * x8;
    x16 * x4 * x2
}

fn finish_visuotactile_pad(
    cfg: &VisuotactileCfg,
    mut raw_depth: Vec<f64>,
    mut raw_slip: Vec<[f64; 2]>,
) -> Result<VisuotactileReading, String> {
    let w = cfg.width;
    let h = cfg.height;
    let (hw, mm) = validate_visuotactile_budget(cfg)?;
    let mr = cfg.marker_rows;
    let mc = cfg.marker_cols;
    let smooth_rad = if cfg.elastomer_sigma_px > 1e-4 {
        ((2.5 * cfg.elastomer_sigma_px).ceil() as isize).clamp(0, 6)
    } else {
        0
    };

    // Separable Gaussian elastomer membrane smoothing in-place via a single temp buffer pair
    // (stack kernel weights, constant border-clamped weight sum hoisted outside both loops).
    let (depth, slip_vel) = if smooth_rad > 0 {
        let inv2s2 = 0.5 / (cfg.elastomer_sigma_px * cfg.elastomer_sigma_px);
        let mut weights = [0.0_f64; 13];
        let mut wsum = 0.0_f64;
        for (ki, k) in (-smooth_rad..=smooth_rad).enumerate() {
            let wt = (-((k * k) as f64) * inv2s2).exp();
            weights[ki] = wt;
            wsum += wt;
        }
        let inv_wsum = 1.0 / wsum.max(1e-12);
        let w_max = (w - 1) as isize;
        let h_max = (h - 1) as isize;

        let mut tmp_d = try_alloc_zeroed(hw, 0.0_f64, "visuotactile tmp_d")?;
        let mut tmp_s = try_alloc_zeroed(hw, [0.0_f64, 0.0_f64], "visuotactile tmp_s")?;
        for py in 0..h {
            let row = py * w;
            for px in 0..w {
                let mut wd = 0.0;
                let mut wsu = 0.0;
                let mut wsv = 0.0;
                for (ki, k) in (-smooth_rad..=smooth_rad).enumerate() {
                    let x = (px as isize + k).clamp(0, w_max) as usize;
                    let wt = weights[ki];
                    let ii = row + x;
                    wd += wt * raw_depth[ii];
                    wsu += wt * raw_slip[ii][0];
                    wsv += wt * raw_slip[ii][1];
                }
                tmp_d[row + px] = wd * inv_wsum;
                tmp_s[row + px] = [wsu * inv_wsum, wsv * inv_wsum];
            }
        }

        for py in 0..h {
            let row = py * w;
            for px in 0..w {
                let mut wd = 0.0;
                let mut wsu = 0.0;
                let mut wsv = 0.0;
                for (ki, k) in (-smooth_rad..=smooth_rad).enumerate() {
                    let y = (py as isize + k).clamp(0, h_max) as usize;
                    let wt = weights[ki];
                    let ii = y * w + px;
                    wd += wt * tmp_d[ii];
                    wsu += wt * tmp_s[ii][0];
                    wsv += wt * tmp_s[ii][1];
                }
                let idx = row + px;
                raw_depth[idx] = wd * inv_wsum;
                raw_slip[idx] = [wsu * inv_wsum, wsv * inv_wsum];
            }
        }
        (raw_depth, raw_slip)
    } else {
        (raw_depth, raw_slip)
    };

    let dx_m = cfg.pad_width_m / w as f64;
    let dy_m = cfg.pad_height_m / h as f64;
    let gel_t = cfg.gel_thickness_m.max(1e-9);
    let inv_gel_t = 1.0 / gel_t;
    let inv_018_gel = 1.0 / (0.18 * gel_t).max(1e-9);
    let max_sh = cfg.max_shear_m.max(0.0);
    let inv_w = 1.0 / w as f64;
    let inv_h = 1.0 / h as f64;
    let inv_pad_w = 1.0 / cfg.pad_width_m;
    let inv_pad_h = 1.0 / cfg.pad_height_m;
    let mc_f = mc as f64;
    let mr_f = mr as f64;
    let w_per_mc = if mc > 0 { w as f64 / mc_f } else { 0.0 };
    let h_per_mr = if mr > 0 { h as f64 / mr_f } else { 0.0 };
    let draw_markers = cfg.draw_markers && mr > 0 && mc > 0;

    // 3-LED directional grazing illumination geometry (~22 deg elevation, 0/120/240 deg azimuth).
    let el = 0.384_f64;
    let ce = el.cos();
    let se = el.sin();
    let l0 = Vec3::new(ce, 0.0, se);
    let l1 = Vec3::new(-0.5 * ce, 0.866_025_403_784_438_6 * ce, se);
    let l2 = Vec3::new(-0.5 * ce, -0.866_025_403_784_438_6 * ce, se);
    let view = Vec3::EZ;
    let h0 = (l0 + view).normalized();
    let h1 = (l1 + view).normalized();
    let h2 = (l2 + view).normalized();

    let mut normals = try_with_capacity(hw, "visuotactile normals")?;
    let mut shear_field = try_with_capacity(hw, "visuotactile shear_field")?;
    let mut rgb = try_with_capacity(hw, "visuotactile rgb")?;

    let mut sum_depth = 0.0;
    let mut sum_su = 0.0;
    let mut sum_sv = 0.0;
    let mut max_depth = 0.0_f64;
    let mut contact_cnt = 0usize;

    for py in 0..h {
        let ym = py.saturating_sub(1);
        let yp = (py + 1).min(h - 1);
        let inv_dy_span = 1.0 / (((yp - ym) as f64) * dy_m).max(1e-9);
        let v_m = ((py as f64 + 0.5) * inv_h - 0.5) * cfg.pad_height_m;
        let row = py * w;
        let row_ym = ym * w;
        let row_yp = yp * w;
        for px in 0..w {
            let xm = px.saturating_sub(1);
            let xp = (px + 1).min(w - 1);
            let idx = row + px;
            let d0 = depth[idx];
            sum_depth += d0;
            if d0 > max_depth {
                max_depth = d0;
            }
            if d0 > 1e-6 {
                contact_cnt += 1;
            }

            let gx = (depth[row + xp] - depth[row + xm]) / (((xp - xm) as f64) * dx_m).max(1e-9);
            let gy = (depth[row_yp + px] - depth[row_ym + px]) * inv_dy_span;
            let n = Vec3::new(gx * cfg.normal_gain, gy * cfg.normal_gain, 1.0).normalized();
            normals.push(n);

            // Tangential shear displacement: slip traction + normal-load Poisson lateral bulge.
            let c_w = (d0 * inv_018_gel).clamp(0.0, 1.0);
            let su = slip_vel[idx][0];
            let sv = slip_vel[idx][1];
            let mut sh_u = c_w * cfg.shear_compliance * su - cfg.poisson_ratio * d0 * gx * 0.35;
            let mut sh_v = c_w * cfg.shear_compliance * sv - cfg.poisson_ratio * d0 * gy * 0.35;
            let sh_len2 = sh_u * sh_u + sh_v * sh_v;
            if sh_len2 > max_sh * max_sh && sh_len2 > 0.0 {
                let sc = max_sh / sh_len2.sqrt();
                sh_u *= sc;
                sh_v *= sc;
            }
            sum_su += sh_u;
            sum_sv += sh_v;
            shear_field.push([sh_u, sh_v]);

            // 3-LED photometric RGB shading (pow22 avoids 3x exp(22*ln(x)) per taxel).
            let i0 = n.dot(l0).max(0.0) + pow22(n.dot(h0).max(0.0)) * 0.42;
            let i1 = n.dot(l1).max(0.0) + pow22(n.dot(h1).max(0.0)) * 0.42;
            let i2 = n.dot(l2).max(0.0) + pow22(n.dot(h2).max(0.0)) * 0.42;

            let vig = 1.0 - 0.16 * (d0 * inv_gel_t);
            let mut cr =
                ((cfg.base_albedo[0] * 0.34 + (1.00 * i0 + 0.10 * i1 + 0.12 * i2) * 0.88) * vig)
                    .clamp(0.0, 1.0);
            let mut cg =
                ((cfg.base_albedo[1] * 0.34 + (0.12 * i0 + 0.96 * i1 + 0.24 * i2) * 0.88) * vig)
                    .clamp(0.0, 1.0);
            let mut cb =
                ((cfg.base_albedo[2] * 0.34 + (0.10 * i0 + 0.18 * i1 + 1.02 * i2) * 0.88) * vig)
                    .clamp(0.0, 1.0);

            if draw_markers {
                let u_m = ((px as f64 + 0.5) * inv_w - 0.5) * cfg.pad_width_m;
                let uu_ref = (u_m - sh_u) * inv_pad_w + 0.5;
                let vv_ref = (v_m - sh_v) * inv_pad_h + 0.5;
                let gx_c = uu_ref * mc_f - 0.5;
                let gy_r = vv_ref * mr_f - 0.5;
                let ic = (gx_c + 0.5).floor() as isize;
                let ir = (gy_r + 0.5).floor() as isize;
                if ic >= 0 && ic < mc as isize && ir >= 0 && ir < mr as isize {
                    let dpx = (gx_c - ic as f64) * w_per_mc;
                    let dpy = (gy_r - ir as f64) * h_per_mr;
                    let dist_px = (dpx * dpx + dpy * dpy).sqrt();
                    let dot_m = 1.0 - (dist_px - (cfg.marker_radius_px - 0.5)).clamp(0.0, 1.0);
                    let k_dark = 1.0 - 0.86 * dot_m;
                    cr *= k_dark;
                    cg *= k_dark;
                    cb *= k_dark;
                }
            }
            rgb.push([cr, cg, cb]);
        }
    }

    // Discrete Mr x Mc optical tracking marker positions and shear displacements.
    let mut marker_pos = try_with_capacity(mm, "visuotactile marker_pos")?;
    let mut marker_disp = try_with_capacity(mm, "visuotactile marker_disp")?;
    for r in 0..mr {
        let v_frac = (r as f64 + 0.5) / mr as f64;
        let py = ((v_frac * h as f64) as usize).min(h - 1);
        let v0 = (v_frac - 0.5) * cfg.pad_height_m;
        for c in 0..mc {
            let u_frac = (c as f64 + 0.5) / mc as f64;
            let px = ((u_frac * w as f64) as usize).min(w - 1);
            let u0 = (u_frac - 0.5) * cfg.pad_width_m;
            let sh = shear_field[py * w + px];
            marker_pos.push([u0 + sh[0], v0 + sh[1]]);
            marker_disp.push(sh);
        }
    }

    // Integrated tactile force estimate & Coulomb incipient-slip ratio.
    let k_area = cfg.stiffness_n_per_m3 * dx_m * dy_m;
    let fz = sum_depth * k_area;
    let fx = sum_su * (cfg.shear_force_scale * k_area);
    let fy = sum_sv * (cfg.shear_force_scale * k_area);
    let shear_mag = (fx * fx + fy * fy).sqrt();
    let slip_ratio = if fz > 1e-12 {
        shear_mag / (cfg.friction_mu.max(1e-9) * fz)
    } else {
        0.0
    };

    Ok(VisuotactileReading {
        width: w,
        height: h,
        depth,
        normals,
        shear_field,
        slip_vel,
        marker_pos,
        marker_disp,
        rgb,
        total_normal_force: fz,
        total_shear_force: [fx, fy],
        contact_force_est: Vec3::new(fx, fy, fz),
        slip_ratio,
        contact_area_frac: contact_cnt as f64 / hw as f64,
        max_depth,
    })
}

/// Fallible variant of [`eval_visuotactile_pad`] enforcing pixel/marker allocation budgets.
pub fn try_eval_visuotactile_pad(
    cfg: &VisuotactileCfg,
    sensor_pos: Vec3,
    sensor_quat: Quat,
    motion: &TactileMotion,
    sdf: &dyn SdfField,
) -> Result<VisuotactileReading, String> {
    let w = cfg.width;
    let h = cfg.height;
    let (hw, _mm) = validate_visuotactile_budget(cfg)?;
    if w == 0
        || h == 0
        || cfg.pad_width_m <= 0.0
        || cfg.pad_height_m <= 0.0
        || cfg.gel_thickness_m <= 0.0
        || !v3_is_finite(sensor_pos)
        || !q_is_finite(sensor_quat)
    {
        return Ok(VisuotactileReading::empty(w, h, cfg.marker_rows, cfg.marker_cols));
    }

    let q = sensor_quat.normalized();
    let sx_ax = q.rotate(Vec3::EX);
    let sy_ax = q.rotate(Vec3::EY);
    let sz_ax = q.rotate(Vec3::EZ);
    let probe_total = cfg.gel_thickness_m + cfg.probe_back_m.max(0.0);
    let gel_t = cfg.gel_thickness_m;

    let ray_cfg = SdfRaycastCfg {
        t_min: 0.0,
        t_max: probe_total,
        max_steps: 256,
        hit_eps: 1e-7,
        bisect_tol: 1e-11,
        bisect_iters: 40,
        step_scale: 1.0,
        max_step_m: 1.0e9,
        use_overrelax: true,
        use_central_diff_normal: false,
    };

    let inv_w = 1.0 / w as f64;
    let inv_h = 1.0 / h as f64;
    let base_o = sensor_pos - sz_ax * probe_total;
    // Write directly into depth/slip buffers (eliminates intermediate tuple Vec + copy loop).
    let mut raw_depth = try_alloc_zeroed(hw, 0.0_f64, "visuotactile raw_depth")?;
    let mut raw_slip = try_alloc_zeroed(hw, [0.0_f64; 2], "visuotactile raw_slip")?;
    let eval_taxel = |idx: usize, d_out: &mut f64, s_out: &mut [f64; 2]| {
        let py = idx / w;
        let px = idx - py * w;
        let u = ((px as f64 + 0.5) * inv_w - 0.5) * cfg.pad_width_m;
        let v = ((py as f64 + 0.5) * inv_h - 0.5) * cfg.pad_height_m;
        let ray_o = base_o + sx_ax * u + sy_ax * v;
        let hit = raycast_sdf_single(sdf, ray_o, sz_ax, &ray_cfg);
        if hit.hit && hit.dist <= probe_total {
            let indent = (probe_total - hit.dist).clamp(0.0, gel_t);
            *d_out = indent;
            if indent > 1e-6 {
                *s_out = compute_local_slip(hit.point, sensor_pos, sx_ax, sy_ax, motion);
            }
        }
    };
    if hw < 256 {
        for idx in 0..hw {
            eval_taxel(idx, &mut raw_depth[idx], &mut raw_slip[idx]);
        }
    } else {
        raw_depth
            .par_iter_mut()
            .zip(raw_slip.par_iter_mut())
            .enumerate()
            .for_each(|(idx, (d_out, s_out))| eval_taxel(idx, d_out, s_out));
    }
    finish_visuotactile_pad(cfg, raw_depth, raw_slip)
}

/// Evaluate a GelSight-style deformable elastomer pad against any [`SdfField`].
///
/// The undeformed elastomer outer face lies at local `z = 0` (`sensor_pos`) and indents along
/// `-Z` (`gel_thickness_m`). Orthographic rays shoot from `-gel_thickness_m - probe_back_m`
/// along `+sensor_z` up to `sensor_pos`.
pub fn eval_visuotactile_pad(
    cfg: &VisuotactileCfg,
    sensor_pos: Vec3,
    sensor_quat: Quat,
    motion: &TactileMotion,
    sdf: &dyn SdfField,
) -> VisuotactileReading {
    try_eval_visuotactile_pad(cfg, sensor_pos, sensor_quat, motion, sdf)
        .unwrap_or_else(|_| VisuotactileReading::empty(0, 0, 0, 0))
}

/// Fallible variant of [`eval_visuotactile_pad_mesh`] enforcing pixel/marker allocation budgets.
pub fn try_eval_visuotactile_pad_mesh(
    cfg: &VisuotactileCfg,
    sensor_pos: Vec3,
    sensor_quat: Quat,
    motion: &TactileMotion,
    mesh: &TriMeshBvh,
) -> Result<VisuotactileReading, String> {
    let w = cfg.width;
    let h = cfg.height;
    let (hw, _mm) = validate_visuotactile_budget(cfg)?;
    if w == 0
        || h == 0
        || cfg.pad_width_m <= 0.0
        || cfg.pad_height_m <= 0.0
        || cfg.gel_thickness_m <= 0.0
        || !v3_is_finite(sensor_pos)
        || !q_is_finite(sensor_quat)
    {
        return Ok(VisuotactileReading::empty(w, h, cfg.marker_rows, cfg.marker_cols));
    }

    let q = sensor_quat.normalized();
    let sx_ax = q.rotate(Vec3::EX);
    let sy_ax = q.rotate(Vec3::EY);
    let sz_ax = q.rotate(Vec3::EZ);
    let probe_total = cfg.gel_thickness_m + cfg.probe_back_m.max(0.0);
    let gel_t = cfg.gel_thickness_m;
    // Precompute reciprocal direction once for all orthographic taxel rays.
    let pre_sz = PrecompDir::from_unit(sz_ax);

    let inv_w = 1.0 / w as f64;
    let inv_h = 1.0 / h as f64;
    let base_o = sensor_pos - sz_ax * probe_total;
    let mut raw_depth = try_alloc_zeroed(hw, 0.0_f64, "visuotactile raw_depth")?;
    let mut raw_slip = try_alloc_zeroed(hw, [0.0_f64; 2], "visuotactile raw_slip")?;
    let eval_taxel = |idx: usize, d_out: &mut f64, s_out: &mut [f64; 2]| {
        let py = idx / w;
        let px = idx - py * w;
        let u = ((px as f64 + 0.5) * inv_w - 0.5) * cfg.pad_width_m;
        let v = ((py as f64 + 0.5) * inv_h - 0.5) * cfg.pad_height_m;
        let ray_o = base_o + sx_ax * u + sy_ax * v;
        let hit = mesh.raycast_precomp_opts(ray_o, &pre_sz, 0.0, probe_total, true, true);
        if hit.hit && hit.dist <= probe_total {
            let indent = (probe_total - hit.dist).clamp(0.0, gel_t);
            *d_out = indent;
            if indent > 1e-6 {
                *s_out = compute_local_slip(hit.point, sensor_pos, sx_ax, sy_ax, motion);
            }
        }
    };
    if hw < 256 {
        for idx in 0..hw {
            eval_taxel(idx, &mut raw_depth[idx], &mut raw_slip[idx]);
        }
    } else {
        raw_depth
            .par_iter_mut()
            .zip(raw_slip.par_iter_mut())
            .enumerate()
            .for_each(|(idx, (d_out, s_out))| eval_taxel(idx, d_out, s_out));
    }
    finish_visuotactile_pad(cfg, raw_depth, raw_slip)
}

/// Evaluate a GelSight-style deformable elastomer pad against a [`TriMeshBvh`] indenter.
pub fn eval_visuotactile_pad_mesh(
    cfg: &VisuotactileCfg,
    sensor_pos: Vec3,
    sensor_quat: Quat,
    motion: &TactileMotion,
    mesh: &TriMeshBvh,
) -> VisuotactileReading {
    try_eval_visuotactile_pad_mesh(cfg, sensor_pos, sensor_quat, motion, mesh)
        .unwrap_or_else(|_| VisuotactileReading::empty(0, 0, 0, 0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fg_sdf::{HeightFieldInterp, PlaneSdf, SphereSdf, MAT_HARD_FLOOR};

    #[test]
    fn test_cube_and_plane_ray_hits_misses_and_normals() {
        // Watertight box centered at (1, 0, 0) with half-extents (0.5, 0.5, 0.5) -> x in [0.5, 1.5]
        let (verts, faces) = make_box_mesh(Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.5, 0.5, 0.5));
        let bvh = TriMeshBvh::build(&verts, &faces);

        let hit = bvh.raycast_single(Vec3::new(-1.0, 0.1, -0.1), Vec3::EX, 0.0, 10.0);
        assert!(hit.hit);
        assert!((hit.dist - 1.5).abs() < 1e-12);
        assert!((hit.point - Vec3::new(0.5, 0.1, -0.1)).norm() < 1e-12);
        assert!((hit.normal - Vec3::new(-1.0, 0.0, 0.0)).norm() < 1e-12);
        assert!(hit.tri_idx >= 0);

        let miss = bvh.raycast_single(Vec3::new(-1.0, 2.0, 0.0), Vec3::EX, 0.0, 10.0);
        assert!(!miss.hit);
        assert_eq!(miss.tri_idx, -1);
        assert!((miss.dist - 10.0).abs() < 1e-12);

        // Tilted quad plane normal parity
        let tilt = 0.42_f64;
        let q_tilt = Quat::from_axis_angle(Vec3::new(0.3, -0.7, 0.2), tilt);
        let plane_v = vec![
            q_tilt.rotate(Vec3::new(-1.0, -1.0, 0.0)),
            q_tilt.rotate(Vec3::new(1.0, -1.0, 0.0)),
            q_tilt.rotate(Vec3::new(1.0, 1.0, 0.0)),
            q_tilt.rotate(Vec3::new(-1.0, 1.0, 0.0)),
        ];
        let plane_f = vec![[0, 1, 2], [0, 2, 3]];
        let plane_bvh = TriMeshBvh::build(&plane_v, &plane_f);
        let n_expected = q_tilt.rotate(Vec3::EZ).normalized();

        let h_plane = plane_bvh.raycast_single(n_expected * 2.5, -n_expected, 0.0, 10.0);
        assert!(h_plane.hit);
        assert!((h_plane.dist - 2.5).abs() < 1e-12);
        assert!((h_plane.normal - n_expected).norm() < 1e-12);

        // Back-face ray gets flipped normal when flip_backface=true
        let h_back = plane_bvh.raycast_single(-n_expected * 1.8, n_expected, 0.0, 10.0);
        assert!(h_back.hit);
        assert!((h_back.dist - 1.8).abs() < 1e-12);
        assert!((h_back.normal - (-n_expected)).norm() < 1e-12);
    }

    #[test]
    fn test_bvh_matches_brute_force_under_1e12() {
        // Build a 12x12 bumpy terrain triangle mesh (288 triangles) to exercise SAH splitting
        let nx = 12usize;
        let ny = 12usize;
        let mut verts = Vec::with_capacity((nx + 1) * (ny + 1));
        for ix in 0..=nx {
            let x = -2.0 + 4.0 * ix as f64 / nx as f64;
            for iy in 0..=ny {
                let y = -2.0 + 4.0 * iy as f64 / ny as f64;
                let z = 0.25 * (2.3 * x).sin() * (1.7 * y).cos() + 0.1 * x;
                verts.push(Vec3::new(x, y, z));
            }
        }
        let stride = ny + 1;
        let mut faces = Vec::with_capacity(2 * nx * ny);
        for ix in 0..nx {
            for iy in 0..ny {
                let v00 = ix * stride + iy;
                let v10 = (ix + 1) * stride + iy;
                let v11 = (ix + 1) * stride + (iy + 1);
                let v01 = ix * stride + (iy + 1);
                faces.push([v00, v10, v11]);
                faces.push([v00, v11, v01]);
            }
        }
        let bvh = TriMeshBvh::build(&verts, &faces);
        assert!(bvh.num_nodes() > 1);
        assert!(bvh.max_depth() < 32);

        // Deterministic spray of oblique, vertical, and missing rays
        let mut origins = Vec::new();
        let mut dirs = Vec::new();
        let mut seed = 0x1234_5678_9ABC_DEF0_u64;
        for _ in 0..200 {
            let ox = -3.0 + 6.0 * hm_splitmix_u01(&mut seed);
            let oy = -3.0 + 6.0 * hm_splitmix_u01(&mut seed);
            let oz = 1.0 + 2.0 * hm_splitmix_u01(&mut seed);
            let dx = -0.6 + 1.2 * hm_splitmix_u01(&mut seed);
            let dy = -0.6 + 1.2 * hm_splitmix_u01(&mut seed);
            let dz = -1.0;
            origins.push(Vec3::new(ox, oy, oz));
            dirs.push(Vec3::new(dx, dy, dz).normalized());
        }

        let bvh_hits = bvh.raycast_batch(&origins, &dirs, 0.0, 20.0);
        for (i, hb) in bvh_hits.iter().enumerate() {
            let hr = bvh.raycast_brute_force(origins[i], dirs[i], 0.0, 20.0);
            assert_eq!(hb.hit, hr.hit, "hit mismatch on ray {i}");
            if hb.hit {
                assert!(
                    (hb.dist - hr.dist).abs() < 1e-12,
                    "dist mismatch on ray {i}: {} vs {}",
                    hb.dist,
                    hr.dist
                );
                assert!((hb.point - hr.point).norm() < 1e-12);
                assert!((hb.normal - hr.normal).norm() < 1e-12);
                assert_eq!(hb.tri_idx, hr.tri_idx);
            }
        }
    }

    #[test]
    fn test_sdf_sphere_tracing_exact_distance() {
        let sphere = SphereSdf::new(Vec3::new(2.0, -0.5, 1.0), 0.35, MAT_HARD_FLOOR);
        let cfg = SdfRaycastCfg::default();

        // Central hit
        let h = raycast_sdf_single(&sphere, Vec3::new(0.0, -0.5, 1.0), Vec3::EX, &cfg);
        assert!(h.hit);
        assert!((h.dist - 1.65).abs() < 1e-10, "got dist {}", h.dist);
        assert!((h.normal - Vec3::new(-1.0, 0.0, 0.0)).norm() < 1e-10);
        assert_eq!(h.tri_idx, -1);

        // Oblique batch compared against analytic sphere-ray quadratic solution
        let origins = vec![
            Vec3::new(-1.0, -0.3, 1.1),
            Vec3::new(2.0, -0.5, 3.0),
            Vec3::new(0.0, 2.0, 1.0), // miss
        ];
        let dirs = vec![
            Vec3::new(1.0, -0.05, -0.02).normalized(),
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::EX,
        ];
        let hits = raycast_sdf_batch(&sphere, &origins, &dirs, &cfg);
        for i in 0..3 {
            let oc = origins[i] - sphere.center;
            let b = oc.dot(dirs[i]);
            let c = oc.norm_sq() - sphere.radius * sphere.radius;
            let disc = b * b - c;
            if disc >= 0.0 && -b - disc.sqrt() >= 0.0 {
                let exact = -b - disc.sqrt();
                assert!(hits[i].hit);
                assert!((hits[i].dist - exact).abs() < 1e-9, "ray {i}: {} vs {exact}", hits[i].dist);
            } else {
                assert!(!hits[i].hit);
            }
        }
    }

    #[test]
    fn test_lidar_yaw_rotated_grid_symmetry_and_grid_sdf() {
        let cfg = LidarHeightmapCfg::default();
        let obs = [0.0; 16];
        let flat = [0.0; 5];
        let yaw = 0.73_f64;
        let q_yaw = Quat::from_axis_angle(Vec3::EZ, yaw);
        let head_pos = Vec3::new(0.5, -0.3, 0.12);

        // Flat ground: all heights equal -ref_z identically
        let hm_flat = sample_lidar_heightmap(&cfg, head_pos, q_yaw, &flat, &obs, None, false, 1);
        let expected_flat = (0.0 - (head_pos.z() + cfg.wheel_bot_z_rel_plate_m)).clamp(cfg.h_min, cfg.h_max);
        for &v in &hm_flat {
            assert!((v - expected_flat).abs() < 1e-13);
        }

        // Exact Z2 lateral reflection symmetry when a Gaussian bump sits directly on the yawed heading line
        let ((fx, fy), _) = head_yaw_axes(q_yaw, cfg.forward_is_neg_x);
        let mut obs_center = [0.0; 16];
        obs_center[4] = 0.08;
        obs_center[5] = head_pos.x() + 0.7 * fx;
        obs_center[6] = head_pos.y() + 0.7 * fy;
        obs_center[7] = 1.0 / (2.0 * 0.25 * 0.25);
        let hm_sym = sample_lidar_heightmap(&cfg, head_pos, q_yaw, &flat, &obs_center, None, false, 1);
        let hm_mir = mirror_lidar_heightmap(&hm_sym, cfg.rows, cfg.cols);
        for i in 0..hm_sym.len() {
            assert!(
                (hm_sym[i] - hm_mir[i]).abs() < 1e-13,
                "symmetry violation at {i}: {} vs {}",
                hm_sym[i],
                hm_mir[i]
            );
        }

        // Batch Rayon determinism check
        let poses = vec![(head_pos, q_yaw), (Vec3::new(0.0, 0.0, 0.1), Quat::IDENTITY)];
        let geoms = vec![flat, flat];
        let obss = vec![obs_center, obs];
        let batch = sample_lidar_heightmap_batch(&cfg, &poses, &geoms, &obss, None, true, 42);
        let hw = cfg.rows * cfg.cols;
        let single0 = sample_lidar_heightmap(&cfg, poses[0].0, poses[0].1, &geoms[0], &obss[0], None, true, 42);
        for i in 0..hw {
            assert_eq!(batch[i].to_bits(), single0[i].to_bits());
        }

        // GridHeightFieldSdf sampler parity
        let grid = GridHeightFieldSdf::from_fn(
            21,
            21,
            [-3.0, 3.0],
            [-3.0, 3.0],
            0.0,
            HeightFieldInterp::Bilinear,
            MAT_HARD_FLOOR,
            |x, y| 0.05 * x + 0.02 * y,
        );
        let hm_g = sample_lidar_heightmap_from_grid(&cfg, Vec3::new(0.0, 0.0, 0.1), Quat::IDENTITY, &grid, None);
        let g_geom = [0.05, 0.02, 0.0, 0.0, 0.0];
        let hm_a = sample_lidar_heightmap(&cfg, Vec3::new(0.0, 0.0, 0.1), Quat::IDENTITY, &g_geom, &obs, None, false, 1);
        for i in 0..hm_g.len() {
            assert!((hm_g[i] - hm_a[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn test_visuotactile_indentation_shear_and_slip_invariants() {
        let cfg = VisuotactileCfg {
            width: 32,
            height: 32,
            marker_rows: 5,
            marker_cols: 5,
            ..VisuotactileCfg::default()
        };
        let motion_zero = TactileMotion::default();

        // 1. Out of contact -> strictly zero depth, zero force, zero slip ratio
        let sphere_far = SphereSdf::new(Vec3::new(0.0, 0.0, 0.05), 0.008, MAT_HARD_FLOOR);
        let r_far = eval_visuotactile_pad(&cfg, Vec3::ZERO, Quat::IDENTITY, &motion_zero, &sphere_far);
        assert_eq!(r_far.total_normal_force, 0.0);
        assert_eq!(r_far.slip_ratio, 0.0);
        assert_eq!(r_far.max_depth, 0.0);

        // 2. Centered sphere indentation (1.0 mm vs 2.2 mm) -> monotonic normal force, symmetric ~0 net shear
        let sphere_1 = SphereSdf::new(Vec3::new(0.0, 0.0, 0.0070), 0.008, MAT_HARD_FLOOR); // lowest point z = -0.0010
        let sphere_2 = SphereSdf::new(Vec3::new(0.0, 0.0, 0.0058), 0.008, MAT_HARD_FLOOR); // lowest point z = -0.0022
        let r1 = eval_visuotactile_pad(&cfg, Vec3::ZERO, Quat::IDENTITY, &motion_zero, &sphere_1);
        let r2 = eval_visuotactile_pad(&cfg, Vec3::ZERO, Quat::IDENTITY, &motion_zero, &sphere_2);

        assert!(r1.max_depth > 0.0007 && r1.max_depth < 0.0011);
        assert!(r2.total_normal_force > r1.total_normal_force);
        assert!(r2.contact_area_frac > r1.contact_area_frac);
        assert!(
            r2.total_shear_force[0].abs() < 1e-11 && r2.total_shear_force[1].abs() < 1e-11,
            "symmetric normal indentation must yield zero net shear: {:?}",
            r2.total_shear_force
        );
        assert!(r2.slip_ratio < 1e-10);
        assert_eq!(r2.marker_disp.len(), 25);

        // 3. Tangential slip velocity along +X produces +X shear force and positive slip ratio
        let motion_slip = TactileMotion {
            obj_pos: sphere_2.center,
            obj_lin_vel: Vec3::new(0.08, 0.0, 0.0),
            ..TactileMotion::default()
        };
        let r_slip = eval_visuotactile_pad(&cfg, Vec3::ZERO, Quat::IDENTITY, &motion_slip, &sphere_2);
        assert!((r_slip.total_normal_force - r2.total_normal_force).abs() < 1e-12);
        assert!(r_slip.total_shear_force[0] > 0.0);
        assert!(r_slip.total_shear_force[1].abs() < 1e-11);
        assert!(r_slip.slip_ratio > 0.0);

        // 4. Flat plane via TriMeshBvh matches SDF plane indentation exactly
        let plane_sdf = PlaneSdf::new(Vec3::new(0.0, 0.0, -0.0015), Vec3::new(0.0, 0.0, -1.0), MAT_HARD_FLOOR);
        let plane_v = vec![
            Vec3::new(-0.05, -0.05, -0.0015),
            Vec3::new(0.05, -0.05, -0.0015),
            Vec3::new(0.05, 0.05, -0.0015),
            Vec3::new(-0.05, 0.05, -0.0015),
        ];
        let plane_f = vec![[0, 2, 1], [0, 3, 2]];
        let plane_bvh = TriMeshBvh::build(&plane_v, &plane_f);
        let r_psdf = eval_visuotactile_pad(&cfg, Vec3::ZERO, Quat::IDENTITY, &motion_zero, &plane_sdf);
        let r_pmesh = eval_visuotactile_pad_mesh(&cfg, Vec3::ZERO, Quat::IDENTITY, &motion_zero, &plane_bvh);
        assert!((r_psdf.max_depth - 0.0015).abs() < 1e-6);
        assert!((r_psdf.total_normal_force - r_pmesh.total_normal_force).abs() < 1e-6);

        // 5. Serde default deserialization
        let l_def: LidarHeightmapCfg = serde_json::from_str("{}").unwrap();
        let v_def: VisuotactileCfg = serde_json::from_str("{}").unwrap();
        let s_def: SdfRaycastCfg = serde_json::from_str("{}").unwrap();
        let b_def: TriMeshBvhCfg = serde_json::from_str("{}").unwrap();
        assert_eq!(l_def, LidarHeightmapCfg::default());
        assert_eq!(v_def, VisuotactileCfg::default());
        assert_eq!(s_def, SdfRaycastCfg::default());
        assert_eq!(b_def, TriMeshBvhCfg::default());
    }
}
