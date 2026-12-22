//! Unified Vertex Block Descent (VBD) cable & cable-rigid coupling solver (`SolverVbdUnified`).
//!
//! Provides:
//! - [`VbdCableConfig`]: Serializable configuration with physical defaults.
//! - [`VbdUnifiedSolverRs`]: Pure-Rust FP64 CPU solver implementing [`PhysicsSolver`] with:
//!   - Inertial + implicit mass-proportional Rayleigh damping (zero static gravity bias)
//!   - Exact axial stretch gradient and strictly SPD `3x3` Hessian
//!   - Discrete curvature bending (`0.5 * k_b * ||t_1 - t_0||^2`) with SPD Gauss-Newton `3x3` Hessian
//!   - Cosserat Bishop-frame parallel transport & implicit twist relaxation (`cable_edge_quat`)
//!   - Broadphase/narrowphase cable-cable self-collision (`SpatialHashGrid::find_segment_pairs` +
//!     `segment_segment_distance`) with normal penalty + smooth Coulomb friction (`FRICTION_TAN_REG`)
//!   - Symmetric implicit cable-rigid body attachments (`body_attachments`) and `NpShape` collider
//!     contact coupling (exact Newton's 3rd law force & torque exchange)
//!   - Welsh-Powell greedy graph coloring, Rayon parallel color sweeps (`>= 256` vertices/color),
//!     and contact-aware post-sweep Chebyshev acceleration
//!   - Preserved `particle_*` state passthrough
//! - [`RustVbdCableGpu`]: Zero-`nvcc` NVRTC GPU runner executing `kernels/newton_vbd_cable.cu`
//!   in strict IEEE FP64 (`-DFG_USE_FP64=1`) or FP32 (`-DFG_USE_FP64=0`).

#![allow(clippy::needless_range_loop)]

use crate::newton_arch::{
    make_vec6, vec6_lin_ang, NewtonControl, NewtonModel, NewtonState, NewtonStepStats,
    PhysicsSolver,
};
use crate::nvrtc_driver::{CudaDeviceBuf, CudaFunction, CudaModule, NvrtcCudaRuntime};
use crate::vbd_tet::solve_sym3x3_ldlt;
use fg_contact::broadphase::SpatialHashGrid;
use fg_contact::distance::segment_segment_distance;
use fg_contact::narrowphase::NpShape;
use fg_contact::pipeline::ContactsBuffer;
use fg_math::{Mat3, Quat, Se3, Vec3, Vec6};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

/// Embedded NVRTC CUDA source for colored VBD cable integration (`newton_vbd_cable.cu`).
pub const VBD_CABLE_CUDA_SRC: &str = include_str!("../kernels/newton_vbd_cable.cu");

const EPS_SAFE: f64 = 1e-12;
const EPS_NORM: f64 = 1e-15;
const FRICTION_TAN_REG: f64 = 0.999;
const VBD_COLOR_PAR_THRESHOLD: usize = 256;
const VBD_CHEB_PAR_THRESHOLD: usize = 1024;
const GPU_BLOCK_THREADS: u32 = 256;

/// Configuration parameters for [`VbdUnifiedSolverRs`] and [`RustVbdCableGpu`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct VbdCableConfig {
    /// Number of implicit substeps per macro step.
    pub substeps: usize,
    /// Number of colored VBD Gauss-Seidel sweeps per substep.
    pub vbd_iters: usize,
    /// Chebyshev spectral radius estimate in `[0, 1)`. Set `0.0` to disable acceleration.
    pub chebyshev_rho: f64,
    /// Normal contact penalty stiffness (N/m) for ground, colliders, and self-collision.
    pub contact_k: f64,
    /// Normal contact damping coefficient (N*s/m).
    pub contact_c: f64,
    /// Coulomb friction coefficient for ground, collider, and self-collision contacts.
    pub contact_mu: f64,
    /// Enable cable-cable segment self-collision detection and resolution.
    pub self_collision: bool,
    /// Flat horizontal ground plane height `z = ground_z` (m) when `enforce_ground` is `true`.
    pub ground_z: f64,
    /// Enable Cosserat material quaternion parallel transport and implicit twist relaxation.
    pub enable_twist: bool,
    /// Enforce flat ground plane contact at `z = ground_z`.
    pub enforce_ground: bool,
    /// Optional per-vertex / rigid-body linear speed clamp (m/s); `<= 0.0` disables clamping.
    pub max_speed: f64,
    /// Symmetric penalty stiffness (N/m) for cable-rigid `body_attachments`.
    pub attach_k: f64,
}

impl Default for VbdCableConfig {
    fn default() -> Self {
        Self {
            substeps: 4,
            vbd_iters: 20,
            chebyshev_rho: 0.7,
            contact_k: 1e4,
            contact_c: 20.0,
            contact_mu: 0.5,
            self_collision: true,
            ground_z: 0.0,
            enable_twist: true,
            enforce_ground: true,
            max_speed: 50.0,
            attach_k: 5e5,
        }
    }
}

#[derive(Copy, Clone, Debug)]
struct BendTriple {
    a: usize,
    b: usize,
    c: usize,
    e0: usize,
    e1: usize,
    k_b: f64,
    k_t: f64,
    rest_kappa_local: Vec3,
    has_rest_curvature: bool,
}

#[derive(Copy, Clone, Debug)]
struct AttachmentRef {
    global_v: usize,
    body_id: usize,
    local_anchor: Vec3,
    c_damp: f64,
}

#[derive(Copy, Clone, Debug)]
struct SelfCollisionEntry {
    verts: [usize; 4],
    weights: [f64; 4],
    normal: Vec3,
    r_sum: f64,
}

struct CableTopology {
    fingerprint: u64,
    attach_k_used: f64,
    n_verts: usize,
    n_edges: usize,
    edges: Vec<(usize, usize)>,
    edge_rest_len: Vec<f64>,
    edge_ks: Vec<f64>,
    edge_mass: Vec<f64>,
    edge_radius: Vec<f64>,
    edge_cable: Vec<usize>,
    edge_alpha: Vec<f64>,
    vert_world: Vec<usize>,
    vert_alpha: Vec<f64>,
    v2e_ptr: Vec<usize>,
    v2e_edge: Vec<usize>,
    triples: Vec<BendTriple>,
    v2b_ptr: Vec<usize>,
    v2b_triple: Vec<usize>,
    v2b_loc: Vec<u8>,
    attachments: Vec<AttachmentRef>,
    v2a_ptr: Vec<usize>,
    v2a_idx: Vec<usize>,
    b2a_ptr: Vec<usize>,
    b2a_idx: Vec<usize>,
    base_adj: Vec<Vec<usize>>,
    base_color_groups: Vec<Vec<usize>>,
    world_edges: Vec<Vec<(usize, usize, usize)>>,
    has_any_rest_curvature: bool,
}

#[inline]
fn vec_is_finite(v: Vec3) -> bool {
    v.0[0].is_finite() && v.0[1].is_finite() && v.0[2].is_finite()
}

#[inline]
fn clamp_speed(v: Vec3, max_speed: f64) -> Vec3 {
    if max_speed > 0.0 && max_speed.is_finite() {
        let sp2 = v.norm_sq();
        if !sp2.is_finite() {
            return Vec3::ZERO;
        }
        if sp2 > max_speed * max_speed {
            return v * (max_speed / sp2.sqrt());
        }
    }
    v
}

#[inline]
fn chebyshev_omega(it: usize, rho2: f64, prev_omega: f64) -> f64 {
    if it == 0 {
        1.0
    } else if it == 1 {
        2.0 / (2.0 - rho2)
    } else {
        4.0 / (4.0 - rho2 * prev_omega)
    }
}

#[inline]
fn sym_spd_solve(h: Mat3, g: Vec3) -> Option<Vec3> {
    solve_sym3x3_ldlt(h, g).or_else(|| {
        let h_max = h.max_abs();
        if !h_max.is_finite() {
            return None;
        }
        let min_eig = EPS_SAFE.max(1e-9 * h_max);
        let h_spd = h.project_spd(min_eig);
        solve_sym3x3_ldlt(h_spd, g)
    })
}

fn fnv_mix(hash: &mut u64, val: u64) {
    *hash ^= val;
    *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
}

fn model_fingerprint(model: &NewtonModel) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    fnv_mix(&mut h, model.total_cable_vertices as u64);
    fnv_mix(&mut h, model.total_cable_edges as u64);
    fnv_mix(&mut h, model.cables.len() as u64);
    fnv_mix(&mut h, model.bodies.len() as u64);
    fnv_mix(&mut h, model.colliders.len() as u64);
    fnv_mix(&mut h, model.sdf_terrains.len() as u64);
    fnv_mix(&mut h, model.world_gravity.len() as u64);
    for b in &model.bodies {
        fnv_mix(&mut h, b.mass.to_bits());
        fnv_mix(&mut h, u64::from(b.is_static));
    }
    for &o in &model.cable_vertex_offsets {
        fnv_mix(&mut h, o as u64);
    }
    for &o in &model.cable_edge_offsets {
        fnv_mix(&mut h, o as u64);
    }
    for &l0 in &model.cable_edge_rest_len {
        fnv_mix(&mut h, l0.to_bits());
    }
    for &m in &model.cable_vertex_mass {
        fnv_mix(&mut h, m.to_bits());
    }
    for &(u, v) in &model.cable_edge_pairs {
        fnv_mix(&mut h, u as u64);
        fnv_mix(&mut h, v as u64);
    }
    for &p in &model.cable_vertex_pinned {
        fnv_mix(&mut h, u64::from(p));
    }
    for spec in &model.cables {
        fnv_mix(&mut h, spec.world_id as u64);
        fnv_mix(&mut h, spec.vertices.len() as u64);
        fnv_mix(&mut h, spec.body_attachments.len() as u64);
        fnv_mix(&mut h, spec.radius.to_bits());
        fnv_mix(&mut h, spec.youngs_modulus.to_bits());
        fnv_mix(&mut h, spec.shear_modulus.to_bits());
        fnv_mix(&mut h, spec.density.to_bits());
        fnv_mix(&mut h, spec.damping.to_bits());
        fnv_mix(
            &mut h,
            spec.bending_stiffness_scale.map(f64::to_bits).unwrap_or(0),
        );
        fnv_mix(&mut h, u64::from(spec.rest_curvature));
        if spec.rest_curvature {
            for v in &spec.vertices {
                fnv_mix(&mut h, v.0[0].to_bits());
                fnv_mix(&mut h, v.0[1].to_bits());
                fnv_mix(&mut h, v.0[2].to_bits());
            }
        }
        for &(lv, bi, anc) in &spec.body_attachments {
            fnv_mix(&mut h, lv as u64);
            fnv_mix(&mut h, bi as u64);
            fnv_mix(&mut h, anc.0[0].to_bits());
            fnv_mix(&mut h, anc.0[1].to_bits());
            fnv_mix(&mut h, anc.0[2].to_bits());
        }
    }
    h
}

fn welsh_powell_color(nv: usize, adj: &[Vec<usize>]) -> Vec<Vec<usize>> {
    if nv == 0 {
        return Vec::new();
    }
    let mut order: Vec<usize> = (0..nv).collect();
    order.sort_unstable_by(|&a, &b| adj[b].len().cmp(&adj[a].len()).then_with(|| a.cmp(&b)));
    let mut colors: Vec<Option<usize>> = vec![None; nv];
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut used_mark: Vec<usize> = Vec::new();
    for (stamp_idx, &u) in order.iter().enumerate() {
        let stamp = stamp_idx + 1;
        for &nb in &adj[u] {
            if let Some(c) = colors[nb] {
                if c >= used_mark.len() {
                    used_mark.resize(c + 1, 0);
                }
                used_mark[c] = stamp;
            }
        }
        let mut chosen = used_mark.len();
        for (c, &m) in used_mark.iter().enumerate() {
            if m != stamp {
                chosen = c;
                break;
            }
        }
        colors[u] = Some(chosen);
        if chosen >= groups.len() {
            groups.resize_with(chosen + 1, Vec::new);
        }
        groups[chosen].push(u);
    }
    for grp in &mut groups {
        grp.sort_unstable();
    }
    groups.retain(|g| !g.is_empty());
    groups
}

fn build_cable_topology(model: &NewtonModel, attach_k: f64) -> CableTopology {
    let n_verts = model.total_cable_vertices;
    let n_edges = model.cable_edge_pairs.len().min(model.total_cable_edges);
    let n_worlds = model.world_gravity.len().max(1);
    let n_bodies = model.bodies.len();

    let mut vert_world = vec![0usize; n_verts];
    let mut vert_alpha = vec![0.0_f64; n_verts];
    let mut edges = Vec::with_capacity(n_edges);
    let mut edge_rest_len = Vec::with_capacity(n_edges);
    let mut edge_ks = Vec::with_capacity(n_edges);
    let mut edge_mass = Vec::with_capacity(n_edges);
    let mut edge_radius = Vec::with_capacity(n_edges);
    let mut edge_cable = Vec::with_capacity(n_edges);
    let mut edge_alpha = Vec::with_capacity(n_edges);
    let mut world_edges: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new(); n_worlds];

    // Map each global edge and vertex back to its owning cable specification.
    let mut edge_ei_bend = vec![0.0_f64; n_edges];
    let mut edge_gj_twist = vec![0.0_f64; n_edges];
    let mut cable_edge_ranges: Vec<(usize, usize)> = Vec::with_capacity(model.cables.len());

    for (ci, spec) in model.cables.iter().enumerate() {
        let v_off = model.cable_vertex_offsets.get(ci).copied().unwrap_or(0);
        let n_cv = spec.vertices.len();
        let v_end = (v_off + n_cv).min(n_verts);
        let wid = spec.world_id.min(n_worlds - 1);
        let alpha = spec.damping.max(0.0);
        for gv in v_off..v_end {
            vert_world[gv] = wid;
            vert_alpha[gv] = alpha;
        }

        let e_off = model.cable_edge_offsets.get(ci).copied().unwrap_or(0);
        let e_end = model
            .cable_edge_offsets
            .get(ci + 1)
            .copied()
            .unwrap_or(n_edges)
            .min(n_edges);
        cable_edge_ranges.push((e_off.min(n_edges), e_end));

        let r = spec.radius.max(1e-6);
        let area = PI * r * r;
        let i_area = PI * r * r * r * r * 0.25;
        let j_polar = PI * r * r * r * r * 0.5;
        let e_mod = spec.youngs_modulus.max(0.0);
        let g_mod = spec.shear_modulus.max(0.0);
        let bend_scale = spec.bending_stiffness_scale.unwrap_or(1.0).max(0.0);
        let rho = spec.density.max(1e-6);

        for ei in e_off.min(n_edges)..e_end {
            let (u, v) = model.cable_edge_pairs[ei];
            let l0 = model
                .cable_edge_rest_len
                .get(ei)
                .copied()
                .unwrap_or_else(|| {
                    let pu = model.cable_init_pos.get(u).copied().unwrap_or(Vec3::ZERO);
                    let pv = model.cable_init_pos.get(v).copied().unwrap_or(Vec3::ZERO);
                    (pv - pu).norm()
                })
                .max(1e-9);
            let ks = (e_mod * area) / l0;
            edges.push((u, v));
            edge_rest_len.push(l0);
            edge_ks.push(ks);
            edge_mass.push((rho * area * l0).max(1e-9));
            edge_radius.push(r);
            edge_cable.push(ci);
            edge_alpha.push(alpha);
            edge_ei_bend[ei] = e_mod * i_area * bend_scale;
            edge_gj_twist[ei] = g_mod * j_polar * bend_scale;
            if u < n_verts && v < n_verts {
                world_edges[wid].push((ei, u, v));
            }
        }
    }

    // Build CSR vertex-to-edge incidence.
    let mut v2e_lists: Vec<Vec<usize>> = vec![Vec::new(); n_verts];
    for (ei, &(u, v)) in edges.iter().enumerate() {
        if u < n_verts && v < n_verts && u != v {
            v2e_lists[u].push(ei);
            v2e_lists[v].push(ei);
        }
    }
    let mut v2e_ptr = Vec::with_capacity(n_verts + 1);
    let mut v2e_edge = Vec::with_capacity(n_edges * 2);
    v2e_ptr.push(0);
    for list in &v2e_lists {
        v2e_edge.extend_from_slice(list);
        v2e_ptr.push(v2e_edge.len());
    }

    // Build discrete bending triples per cable from consecutive edge pairs sharing a vertex.
    let mut triples: Vec<BendTriple> = Vec::new();
    for (ci, &(e_off, e_end)) in cable_edge_ranges.iter().enumerate() {
        let spec = &model.cables[ci];
        let v_off = model.cable_vertex_offsets.get(ci).copied().unwrap_or(0);
        let n_cv = spec.vertices.len();
        if e_end <= e_off + 1 || n_cv < 3 {
            continue;
        }
        let mut local_inc: Vec<Vec<usize>> = vec![Vec::new(); n_cv];
        for ei in e_off..e_end {
            let (u, v) = edges[ei];
            if u >= v_off && u < v_off + n_cv && v >= v_off && v < v_off + n_cv && u != v {
                local_inc[u - v_off].push(ei);
                local_inc[v - v_off].push(ei);
            }
        }
        for lv in 0..n_cv {
            let inc = &local_inc[lv];
            if inc.len() < 2 {
                continue;
            }
            let vb = v_off + lv;
            // Pair adjacent edges cleanly (primary chain case: len == 2).
            let mut e0 = inc[0];
            let mut e1 = inc[1];
            if e0 > e1 {
                std::mem::swap(&mut e0, &mut e1);
            }
            let (u0, v0) = edges[e0];
            let (u1, v1) = edges[e1];
            let va = if u0 == vb { v0 } else { u0 };
            let vc = if u1 == vb { v1 } else { u1 };
            if va == vc {
                continue;
            }
            let l_bar = (0.5 * (edge_rest_len[e0] + edge_rest_len[e1])).max(1e-9);
            let k_b = (0.5 * (edge_ei_bend[e0] + edge_ei_bend[e1])) / l_bar;
            let k_t = (0.5 * (edge_gj_twist[e0] + edge_gj_twist[e1])) / l_bar;
            let (rest_kappa_local, has_rest_curvature) = if spec.rest_curvature {
                let e0_init = spec.vertices[vb - v_off] - spec.vertices[va - v_off];
                let e1_init = spec.vertices[vc - v_off] - spec.vertices[vb - v_off];
                let l0_sq = e0_init.norm_sq();
                let l1_sq = e1_init.norm_sq();
                if l0_sq > EPS_NORM * EPS_NORM && l1_sq > EPS_NORM * EPS_NORM {
                    let t0_init = e0_init / l0_sq.sqrt();
                    let t1_init = e1_init / l1_sq.sqrt();
                    let q_e0_init = Quat::from_two_unit_vectors(Vec3::EX, t0_init);
                    (q_e0_init.inv_rotate(t1_init - t0_init), true)
                } else {
                    (Vec3::ZERO, false)
                }
            } else {
                (Vec3::ZERO, false)
            };
            triples.push(BendTriple {
                a: va,
                b: vb,
                c: vc,
                e0,
                e1,
                k_b,
                k_t,
                rest_kappa_local,
                has_rest_curvature,
            });
        }
    }

    // Build CSR vertex-to-bend-triple incidence.
    let mut v2b_lists: Vec<Vec<(usize, u8)>> = vec![Vec::new(); n_verts];
    for (ti, tr) in triples.iter().enumerate() {
        v2b_lists[tr.a].push((ti, 0));
        v2b_lists[tr.b].push((ti, 1));
        v2b_lists[tr.c].push((ti, 2));
    }
    let mut v2b_ptr = Vec::with_capacity(n_verts + 1);
    let mut v2b_triple = Vec::with_capacity(triples.len() * 3);
    let mut v2b_loc = Vec::with_capacity(triples.len() * 3);
    v2b_ptr.push(0);
    for list in &v2b_lists {
        for &(ti, loc) in list {
            v2b_triple.push(ti);
            v2b_loc.push(loc);
        }
        v2b_ptr.push(v2b_triple.len());
    }

    // Build cable-rigid attachments & CSR maps for vertices and bodies.
    let mut attachments: Vec<AttachmentRef> = Vec::new();
    let mut v2a_lists: Vec<Vec<usize>> = vec![Vec::new(); n_verts];
    let mut b2a_lists: Vec<Vec<usize>> = vec![Vec::new(); n_bodies];
    let k_att = attach_k.max(0.0);
    for (ci, spec) in model.cables.iter().enumerate() {
        let v_off = model.cable_vertex_offsets.get(ci).copied().unwrap_or(0);
        for &(lv, bi, local_anchor) in &spec.body_attachments {
            let gv = v_off + lv;
            if gv >= n_verts || bi >= n_bodies {
                continue;
            }
            let m_v = model
                .cable_vertex_mass
                .get(gv)
                .copied()
                .unwrap_or(1e-3)
                .max(1e-9);
            let body = &model.bodies[bi];
            let m_eff = if body.is_static {
                m_v
            } else {
                let m_b = body.mass.max(1e-9);
                (m_v * m_b) / (m_v + m_b)
            };
            // Critically scaled relative damping (zeta ~ 0.5) kills spring ringing with zero static bias.
            let c_damp = if k_att > 0.0 {
                (k_att * m_eff).sqrt()
            } else {
                0.0
            };
            let idx = attachments.len();
            attachments.push(AttachmentRef {
                global_v: gv,
                body_id: bi,
                local_anchor,
                c_damp,
            });
            v2a_lists[gv].push(idx);
            b2a_lists[bi].push(idx);
        }
    }
    let mut v2a_ptr = Vec::with_capacity(n_verts + 1);
    let mut v2a_idx = Vec::with_capacity(attachments.len());
    v2a_ptr.push(0);
    for list in &v2a_lists {
        v2a_idx.extend_from_slice(list);
        v2a_ptr.push(v2a_idx.len());
    }
    let mut b2a_ptr = Vec::with_capacity(n_bodies + 1);
    let mut b2a_idx = Vec::with_capacity(attachments.len());
    b2a_ptr.push(0);
    for list in &b2a_lists {
        b2a_idx.extend_from_slice(list);
        b2a_ptr.push(b2a_idx.len());
    }

    // Build base coloring adjacency covering every stretch edge and every bend triple.
    let mut base_adj: Vec<Vec<usize>> = vec![Vec::new(); n_verts];
    for &(u, v) in &edges {
        if u < n_verts && v < n_verts && u != v {
            base_adj[u].push(v);
            base_adj[v].push(u);
        }
    }
    for tr in &triples {
        let vs = [tr.a, tr.b, tr.c];
        for i in 0..3 {
            for j in (i + 1)..3 {
                base_adj[vs[i]].push(vs[j]);
                base_adj[vs[j]].push(vs[i]);
            }
        }
    }
    for list in &mut base_adj {
        list.sort_unstable();
        list.dedup();
    }
    let base_color_groups = welsh_powell_color(n_verts, &base_adj);

    let has_any_rest_curvature = triples.iter().any(|t| t.has_rest_curvature);
    CableTopology {
        fingerprint: model_fingerprint(model),
        attach_k_used: k_att,
        n_verts,
        n_edges,
        edges,
        edge_rest_len,
        edge_ks,
        edge_mass,
        edge_radius,
        edge_cable,
        edge_alpha,
        vert_world,
        vert_alpha,
        v2e_ptr,
        v2e_edge,
        triples,
        v2b_ptr,
        v2b_triple,
        v2b_loc,
        attachments,
        v2a_ptr,
        v2a_idx,
        b2a_ptr,
        b2a_idx,
        base_adj,
        base_color_groups,
        world_edges,
        has_any_rest_curvature,
    }
}

/// Evaluate signed distance `phi` (positive outside) and outward unit normal in world frame
/// for a cable vertex `x_w` against an analytical [`NpShape`].
fn collider_sdf_world(shape: NpShape, pose: Se3, x_w: Vec3) -> (f64, Vec3) {
    match shape {
        NpShape::Plane { normal, offset } => {
            let n_l = normal.normalized_or(Vec3::EZ);
            let n_w = pose.rot.rotate(n_l).normalized_or(Vec3::EZ);
            let p0_w = pose.transform_point(n_l * offset);
            ((x_w - p0_w).dot(n_w), n_w)
        }
        NpShape::Sphere { radius } => {
            let rel = x_w - pose.pos;
            let d = rel.norm();
            if d > EPS_NORM {
                (d - radius, rel / d)
            } else {
                (-radius, Vec3::EZ)
            }
        }
        NpShape::Box { half_extents: h } => {
            let p_l = pose.rot.inv_rotate(x_w - pose.pos);
            let qx = p_l.0[0].abs() - h.0[0].max(0.0);
            let qy = p_l.0[1].abs() - h.0[1].max(0.0);
            let qz = p_l.0[2].abs() - h.0[2].max(0.0);
            let ox = qx.max(0.0);
            let oy = qy.max(0.0);
            let oz = qz.max(0.0);
            let out_d = (ox * ox + oy * oy + oz * oz).sqrt();
            let in_d = qx.max(qy).max(qz).min(0.0);
            let sx = if p_l.0[0] >= 0.0 { 1.0 } else { -1.0 };
            let sy = if p_l.0[1] >= 0.0 { 1.0 } else { -1.0 };
            let sz = if p_l.0[2] >= 0.0 { 1.0 } else { -1.0 };
            let n_l = if out_d > EPS_SAFE {
                Vec3::new(sx * ox / out_d, sy * oy / out_d, sz * oz / out_d)
            } else if qx >= qy && qx >= qz {
                Vec3::new(sx, 0.0, 0.0)
            } else if qy >= qz {
                Vec3::new(0.0, sy, 0.0)
            } else {
                Vec3::new(0.0, 0.0, sz)
            };
            (out_d + in_d, pose.rot.rotate(n_l).normalized_or(Vec3::EZ))
        }
        NpShape::Capsule {
            radius,
            half_height,
        } => {
            let p_l = pose.rot.inv_rotate(x_w - pose.pos);
            let z_c = p_l.0[2].clamp(-half_height.max(0.0), half_height.max(0.0));
            let rel = Vec3::new(p_l.0[0], p_l.0[1], p_l.0[2] - z_c);
            let d = rel.norm();
            let n_l = if d > EPS_NORM { rel / d } else { Vec3::EX };
            (d - radius, pose.rot.rotate(n_l).normalized_or(Vec3::EZ))
        }
        NpShape::Cylinder {
            radius,
            half_height,
        } => {
            let p_l = pose.rot.inv_rotate(x_w - pose.pos);
            let r_xy = p_l.0[0].hypot(p_l.0[1]);
            let dr = r_xy - radius.max(0.0);
            let dz = p_l.0[2].abs() - half_height.max(0.0);
            let or = dr.max(0.0);
            let oz = dz.max(0.0);
            let out_d = or.hypot(oz);
            let in_d = dr.max(dz).min(0.0);
            let sz = if p_l.0[2] >= 0.0 { 1.0 } else { -1.0 };
            let n_l = if out_d > EPS_SAFE {
                let (ux, uy) = if r_xy > EPS_NORM {
                    (p_l.0[0] / r_xy, p_l.0[1] / r_xy)
                } else {
                    (1.0, 0.0)
                };
                Vec3::new(ux * or / out_d, uy * or / out_d, sz * oz / out_d)
            } else if dr >= dz {
                if r_xy > EPS_NORM {
                    Vec3::new(p_l.0[0] / r_xy, p_l.0[1] / r_xy, 0.0)
                } else {
                    Vec3::EX
                }
            } else {
                Vec3::new(0.0, 0.0, sz)
            };
            (out_d + in_d, pose.rot.rotate(n_l).normalized_or(Vec3::EZ))
        }
    }
}

/// Add regularized SPD contact normal penalty + normal damping + smooth Coulomb friction
/// along unit outward normal `n` into `(g, h)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn accumulate_contact_grad_hess(
    pen: f64,
    n: Vec3,
    u_rel: Vec3,
    weight: f64,
    dt_safe: f64,
    inv_dt: f64,
    contact_k: f64,
    contact_c: f64,
    contact_mu: f64,
    g: &mut Vec3,
    h: &mut Mat3,
) {
    let w2 = weight * weight;
    let kd_c = if contact_c > 0.0 {
        contact_c * inv_dt
    } else {
        0.0
    };
    let u_n = u_rel.dot(n);
    let gn = -contact_k * pen + kd_c * u_n;
    *g += n * (weight * gn);
    let kn_tot = (contact_k + kd_c) * w2;
    *h += n.outer(n) * kn_tot;

    if contact_mu > 0.0 {
        let u_t = u_rel - n * u_n;
        let s2 = u_t.norm_sq();
        let eps_v = (dt_safe * 1e-3).max(EPS_SAFE);
        let denom2 = s2 + eps_v * eps_v;
        let denom = denom2.sqrt();
        let kf = (contact_mu * contact_k * pen) / denom;
        let kf_tan = (kf * FRICTION_TAN_REG) / denom2;
        *g += u_t * (weight * kf);
        let p_tan = Mat3::IDENTITY - n.outer(n);
        *h += (p_tan * kf - u_t.outer(u_t) * kf_tan) * w2;
    }
}

/// Compute exact vertex gradient, strictly SPD `3x3` Hessian, and contact flag.
#[allow(clippy::too_many_arguments)]
fn eval_vertex_block(
    vi: usize,
    topo: &CableTopology,
    cfg: &VbdCableConfig,
    model: &NewtonModel,
    x: &[Vec3],
    x_prev: &[Vec3],
    x_tilde: &[Vec3],
    edge_quat: &[Quat],
    body_pose: &[Se3],
    body_vel: &[Vec6],
    sc_entries: &[SelfCollisionEntry],
    v2sc_ptr: &[usize],
    v2sc_idx: &[usize],
    v2sc_slot: &[u8],
    terrain_sdf: Option<&dyn fg_sdf::SdfField>,
    model_sdfs: &[Option<Arc<dyn fg_sdf::SdfField>>],
    dt_sub: f64,
    inv_dt: f64,
    inv_h2: f64,
) -> (Option<Vec3>, bool) {
    let xi = x[vi];
    let xpi = x_prev[vi];
    let yi = x_tilde[vi];
    let dt_safe = dt_sub.max(EPS_SAFE);
    let m_i = model
        .cable_vertex_mass
        .get(vi)
        .copied()
        .unwrap_or(1e-3)
        .max(1e-9);
    let w_m = m_i * inv_h2;
    let alpha = topo.vert_alpha[vi];
    let w_d = alpha * m_i * inv_dt;

    // 1. Inertial + implicit mass-proportional Rayleigh damping (zero gravity shift at rest).
    let mut g = (xi - yi) * w_m + (xi - xpi) * w_d;
    let mut h = Mat3::diag([w_m + w_d, w_m + w_d, w_m + w_d]);
    let mut in_contact = false;

    // 2. Axial stretch edges.
    for p in topo.v2e_ptr[vi]..topo.v2e_ptr[vi + 1] {
        let ei = topo.v2e_edge[p];
        let (i0, i1) = topo.edges[ei];
        let other = if i0 == vi { i1 } else { i0 };
        let diff = xi - x[other];
        let l2 = diff.norm_sq();
        if l2 <= EPS_NORM * EPS_NORM {
            continue;
        }
        let l = l2.sqrt();
        let inv_l = 1.0 / l;
        let d = diff * inv_l;
        let l0 = topo.edge_rest_len[ei];
        let ks = topo.edge_ks[ei];
        g += d * (ks * (l - l0));

        let c_perp = (1.0 - l0 * inv_l).max(0.0);
        let k_perp = ks * c_perp;
        h += d.outer(d) * (ks - k_perp) + Mat3::diag([k_perp, k_perp, k_perp]);
    }

    // 3. Discrete curvature bending triples:
    //    - Straight rest (`rest_d0 <= 0.0`): E_b = 0.5 * k_b * ||t_1 - t_0||^2
    //    - Pre-curved rest (`rest_d0 > 0.0`): E_b = 0.5 * k_b * (||t_1 - t_0|| - rest_d0)^2
    for p in topo.v2b_ptr[vi]..topo.v2b_ptr[vi + 1] {
        let ti = topo.v2b_triple[p];
        let loc = topo.v2b_loc[p];
        let tr = topo.triples[ti];
        let e0 = x[tr.b] - x[tr.a];
        let e1 = x[tr.c] - x[tr.b];
        let l0sq = e0.norm_sq();
        let l1sq = e1.norm_sq();
        if l0sq <= EPS_NORM * EPS_NORM || l1sq <= EPS_NORM * EPS_NORM {
            continue;
        }
        let inv_l0 = 1.0 / l0sq.sqrt();
        let inv_l1 = 1.0 / l1sq.sqrt();
        let t0 = e0 * inv_l0;
        let t1 = e1 * inv_l1;
        let kappa = t1 - t0;
        let kb = tr.k_b;
        if kb <= 0.0 {
            continue;
        }
        let p0 = Mat3::IDENTITY - t0.outer(t0);
        let p1 = Mat3::IDENTITY - t1.outer(t1);
        if !tr.has_rest_curvature {
            match loc {
                0 => {
                    // J_a = +P0 / l0, H_a = kb * P0 / l0^2
                    g += p0.mul_vec(kappa) * (kb * inv_l0);
                    h += p0 * (kb * inv_l0 * inv_l0);
                }
                2 => {
                    // J_c = +P1 / l1, H_c = kb * P1 / l1^2
                    g += p1.mul_vec(kappa) * (kb * inv_l1);
                    h += p1 * (kb * inv_l1 * inv_l1);
                }
                _ => {
                    // J_b = -(P0 / l0 + P1 / l1), H_b = kb * J_b^2 (exact symmetric PSD)
                    let jb = p0 * inv_l0 + p1 * inv_l1;
                    g -= jb.mul_vec(kappa) * kb;
                    h += jb.mul_mat(jb) * kb;
                }
            }
        } else {
            // Signed oriented rest-curvature vector rotated by material frame `edge_quat[e0]`:
            // E_b = 0.5 * k_b * ||(t1 - t0) - R(q_e0) * rest_kappa_local||^2 (zero 1/d singularity,
            // zero 180-deg inversion trap, exact zero preload at rest).
            let q_prev = edge_quat
                .get(tr.e0)
                .copied()
                .unwrap_or(Quat::IDENTITY)
                .normalized();
            let q_e0 = (Quat::from_two_unit_vectors(q_prev.rotate(Vec3::EX), t0) * q_prev)
                .normalized();
            let kappa_rest_w = q_e0.rotate(tr.rest_kappa_local);
            let diff = kappa - kappa_rest_w;
            let j_v = match loc {
                0 => p0 * inv_l0,
                2 => p1 * inv_l1,
                _ => -(p0 * inv_l0 + p1 * inv_l1),
            };
            g += j_v.mul_vec(diff) * kb;
            h += j_v.mul_mat(j_v) * kb;
        }
    }

    // 4. Active cable-cable self-collision pairs (penalty + normal damping + smooth Coulomb friction).
    if cfg.self_collision && cfg.contact_k > 0.0 && !sc_entries.is_empty() {
        for p in v2sc_ptr[vi]..v2sc_ptr[vi + 1] {
            let entry = sc_entries[v2sc_idx[p]];
            let slot = v2sc_slot[p] as usize;
            let wv = entry.weights[slot];
            let mut rel = Vec3::ZERO;
            let mut u_rel = Vec3::ZERO;
            for k in 0..4 {
                let vk = entry.verts[k];
                let wk = entry.weights[k];
                rel += x[vk] * wk;
                u_rel += (x[vk] - x_prev[vk]) * wk;
            }
            let pen = entry.r_sum - rel.dot(entry.normal);
            if pen > 0.0 {
                in_contact = true;
                accumulate_contact_grad_hess(
                    pen,
                    entry.normal,
                    u_rel,
                    wv,
                    dt_safe,
                    inv_dt,
                    cfg.contact_k,
                    cfg.contact_c,
                    cfg.contact_mu,
                    &mut g,
                    &mut h,
                );
            }
        }
    }

    // 5. Cable-rigid body attachments (symmetric penalty + critically scaled relative damping).
    if cfg.attach_k > 0.0 {
        for p in topo.v2a_ptr[vi]..topo.v2a_ptr[vi + 1] {
            let att = topo.attachments[topo.v2a_idx[p]];
            in_contact = true;
            let pose = body_pose[att.body_id];
            let r_b = pose.rot.rotate(att.local_anchor);
            let anc_w = pose.pos + r_b;
            let (v_b, omega_b) = vec6_lin_ang(body_vel[att.body_id]);
            let v_anc = v_b + omega_b.cross(r_b);

            let c_h = att.c_damp * inv_dt;
            let disp = xi - anc_w;
            let u_rel = (xi - xpi) - v_anc * dt_safe;
            g += disp * cfg.attach_k + u_rel * c_h;
            let k_tot = cfg.attach_k + c_h;
            h += Mat3::diag([k_tot, k_tot, k_tot]);
        }
    }

    let rad = model.cable_vertex_radius.get(vi).copied().unwrap_or(0.0);

    // 6. Flat horizontal ground plane contact (`z = ground_z`).
    if cfg.enforce_ground && cfg.contact_k > 0.0 {
        let phi = xi.0[2] - cfg.ground_z;
        if phi < rad {
            in_contact = true;
            let pen = rad - phi;
            accumulate_contact_grad_hess(
                pen,
                Vec3::EZ,
                xi - xpi,
                1.0,
                dt_safe,
                inv_dt,
                cfg.contact_k,
                cfg.contact_c,
                cfg.contact_mu,
                &mut g,
                &mut h,
            );
        }
    }

    // 7. Analytical NpShape rigid collider contacts in the same world.
    if cfg.contact_k > 0.0 {
        let wid = topo.vert_world[vi];
        let (c_start, c_end) = model
            .world_collider_ranges
            .get(wid)
            .copied()
            .unwrap_or((0, model.colliders.len()));
        for col in &model.colliders[c_start.min(model.colliders.len())..c_end.min(model.colliders.len())] {
            if col.body_id >= body_pose.len() {
                continue;
            }
            let c_pose = body_pose[col.body_id].compose(col.local_pose);
            let (phi, n_w) = collider_sdf_world(col.shape, c_pose, xi);
            if phi < rad + col.margin.max(0.0) {
                in_contact = true;
                let pen = rad + col.margin.max(0.0) - phi;
                let (v_b, omega_b) = vec6_lin_ang(body_vel[col.body_id]);
                let r_b = xi - body_pose[col.body_id].pos;
                let v_pt = v_b + omega_b.cross(r_b);
                accumulate_contact_grad_hess(
                    pen,
                    n_w,
                    (xi - xpi) - v_pt * dt_safe,
                    1.0,
                    dt_safe,
                    inv_dt,
                    cfg.contact_k,
                    cfg.contact_c,
                    cfg.contact_mu,
                    &mut g,
                    &mut h,
                );
            }
        }
    }

    // 8. Optional terrain or interior-cavity pipe SDF contact on cable vertices.
    if cfg.contact_k > 0.0 {
        let active_sdf: Option<&dyn fg_sdf::SdfField> = terrain_sdf.or_else(|| {
            let wid = topo.vert_world[vi];
            model_sdfs.get(wid).and_then(|o| o.as_deref())
        });
        if let Some(sdf) = active_sdf {
            let q = sdf.query(xi);
            if q.phi.is_finite() && q.normal.norm_sq() > 1e-24 && q.phi < rad {
                in_contact = true;
                let pen = rad - q.phi;
                accumulate_contact_grad_hess(
                    pen,
                    q.normal.normalized(),
                    xi - xpi,
                    1.0,
                    dt_safe,
                    inv_dt,
                    cfg.contact_k,
                    cfg.contact_c,
                    cfg.contact_mu,
                    &mut g,
                    &mut h,
                );
            }
        }
    }

    let x_new = sym_spd_solve(h, g).map(|dx| xi + dx);
    (x_new, in_contact)
}

/// Parallel-transport Cosserat edge quaternions along the updated cable centerline and relax
/// discrete twist angles implicitly with torsional stiffness `k_t = G * J / L_bar`.
fn update_and_relax_twist(
    topo: &CableTopology,
    x_prev: &[Vec3],
    x_cur: &[Vec3],
    edge_quat: &mut [Quat],
    edge_omega: &mut [Vec3],
    dt_sub: f64,
) {
    let n_e = topo.n_edges.min(edge_quat.len()).min(edge_omega.len());
    if n_e == 0 {
        return;
    }
    let dt_safe = dt_sub.max(EPS_SAFE);
    let inv_dt = 1.0 / dt_safe;
    let inv_h2 = inv_dt * inv_dt;

    // Step 1: Parallel-transport each edge material frame from previous tangent to new tangent.
    let mut tangents = vec![Vec3::EX; n_e];
    for ei in 0..n_e {
        let (u, v) = topo.edges[ei];
        let t_old = (x_prev[v] - x_prev[u]).normalized_or(Vec3::EX);
        let t_new = (x_cur[v] - x_cur[u]).normalized_or(t_old);
        tangents[ei] = t_new;
        let q_pt = Quat::from_two_unit_vectors(t_old, t_new) * edge_quat[ei];
        edge_quat[ei] = q_pt.normalized();
    }

    if topo.triples.is_empty() {
        return;
    }

    // Step 2: Assemble torsional torques and diagonal stiffnesses across interior triples.
    let mut torque = vec![0.0_f64; n_e];
    let mut stiff = vec![0.0_f64; n_e];
    for tr in &topo.triples {
        if tr.k_t <= 0.0 || tr.e0 >= n_e || tr.e1 >= n_e {
            continue;
        }
        let t0 = tangents[tr.e0];
        let t1 = tangents[tr.e1];
        let q_pt0 = (Quat::from_two_unit_vectors(t0, t1) * edge_quat[tr.e0]).normalized();
        let dq = (edge_quat[tr.e1] * q_pt0.conj()).canonical();
        let theta = dq.log().dot(t1);
        let tau = tr.k_t * theta;
        torque[tr.e0] += tau;
        torque[tr.e1] -= tau;
        stiff[tr.e0] += tr.k_t;
        stiff[tr.e1] += tr.k_t;
    }

    // Step 3: Implicit rotational edge relaxation preserving unit quaternion norm.
    for ei in 0..n_e {
        let r = topo.edge_radius[ei];
        let i_edge = (0.5 * topo.edge_mass[ei] * r * r).max(1e-12);
        let w_i = i_edge * inv_h2;
        let w_d = topo.edge_alpha[ei] * i_edge * inv_dt;
        let denom = w_i + w_d + stiff[ei];
        if denom <= EPS_SAFE {
            continue;
        }
        let t_e = tangents[ei];
        let omega_par = edge_omega[ei].dot(t_e);
        let d_theta = (w_i * omega_par * dt_safe + torque[ei]) / denom;
        if d_theta.is_finite() {
            let dq = Quat::exp(t_e * d_theta);
            edge_quat[ei] = (dq * edge_quat[ei]).normalized();
            edge_omega[ei] = t_e * (d_theta * inv_dt);
        }
    }
}

/// CPU FP64 unified VBD cable + cable-rigid coupling solver implementing [`PhysicsSolver`].
pub struct VbdUnifiedSolverRs {
    /// Solver configuration parameters.
    pub config: VbdCableConfig,
    topo: Option<CableTopology>,
    // Reusable scratch buffers (zero steady-state heap allocations per step).
    x_prev: Vec<Vec3>,
    x_tilde: Vec<Vec3>,
    x_k: Vec<Vec3>,
    x_cheb_prev: Vec<Vec3>,
    in_contact_mask: Vec<bool>,
    color_updates: Vec<Option<Vec3>>,
    body_pose_prev: Vec<Se3>,
    body_p_tilde: Vec<Vec3>,
    body_w_tilde: Vec<Vec3>,
    body_force_col: Vec<Vec3>,
    body_torque_col: Vec<Vec3>,
    sc_entries: Vec<SelfCollisionEntry>,
    v2sc_ptr: Vec<usize>,
    v2sc_idx: Vec<usize>,
    v2sc_slot: Vec<u8>,
    sc_active_verts: Vec<usize>,
    sc_color_groups: Vec<Vec<usize>>,
    clean_color_groups: Vec<Vec<usize>>,
    sc_vert_flag: Vec<bool>,
    last_attachment_wrenches: Vec<Vec6>,
    terrain_sdf: Option<Arc<dyn fg_sdf::SdfField>>,
    model_sdfs: Vec<Option<Arc<dyn fg_sdf::SdfField>>>,
}

impl Default for VbdUnifiedSolverRs {
    fn default() -> Self {
        Self::new(VbdCableConfig::default())
    }
}

impl VbdUnifiedSolverRs {
    /// Construct a new CPU FP64 VBD unified cable solver with `config`.
    pub fn new(config: VbdCableConfig) -> Self {
        Self {
            config,
            topo: None,
            x_prev: Vec::new(),
            x_tilde: Vec::new(),
            x_k: Vec::new(),
            x_cheb_prev: Vec::new(),
            in_contact_mask: Vec::new(),
            color_updates: Vec::new(),
            body_pose_prev: Vec::new(),
            body_p_tilde: Vec::new(),
            body_w_tilde: Vec::new(),
            body_force_col: Vec::new(),
            body_torque_col: Vec::new(),
            sc_entries: Vec::new(),
            v2sc_ptr: Vec::new(),
            v2sc_idx: Vec::new(),
            v2sc_slot: Vec::new(),
            sc_active_verts: Vec::new(),
            sc_color_groups: Vec::new(),
            clean_color_groups: Vec::new(),
            sc_vert_flag: Vec::new(),
            last_attachment_wrenches: Vec::new(),
            terrain_sdf: None,
            model_sdfs: Vec::new(),
        }
    }

    /// Return per-body attachment reaction wrenches `[f; tau]` exerted by cables on bodies,
    /// averaged across substeps of the most recent [`PhysicsSolver::step`].
    #[inline]
    pub fn last_attachment_wrenches(&self) -> &[Vec6] {
        &self.last_attachment_wrenches
    }

    /// Attach or clear an optional terrain or interior-cavity pipe SDF for cable vertex contacts.
    #[inline]
    pub fn set_terrain_sdf(&mut self, sdf: Option<Arc<dyn fg_sdf::SdfField>>) {
        self.terrain_sdf = sdf;
    }

    fn ensure_topology(&mut self, model: &NewtonModel) {
        let fp = model_fingerprint(model);
        let k_att = self.config.attach_k.max(0.0);
        let need_rebuild = match &self.topo {
            Some(t) => t.fingerprint != fp || (t.attach_k_used - k_att).abs() > 1e-12,
            None => true,
        };
        if need_rebuild {
            let built = build_cable_topology(model, k_att);
            let nv = built.n_verts;
            self.x_prev.resize(nv, Vec3::ZERO);
            self.x_tilde.resize(nv, Vec3::ZERO);
            self.x_k.resize(nv, Vec3::ZERO);
            self.x_cheb_prev.resize(nv, Vec3::ZERO);
            self.in_contact_mask.resize(nv, false);
            self.v2sc_ptr.resize(nv + 1, 0);
            self.sc_vert_flag.resize(nv, false);
            let max_col = built
                .base_color_groups
                .iter()
                .map(|g| g.len())
                .max()
                .unwrap_or(0);
            if max_col >= VBD_COLOR_PAR_THRESHOLD && self.color_updates.len() < max_col {
                self.color_updates.resize(max_col, None);
            }
            self.model_sdfs = vec![None; model.n_worlds()];
            for spec in &model.sdf_terrains {
                if spec.world_id < self.model_sdfs.len() && self.model_sdfs[spec.world_id].is_none()
                {
                    if let Ok(sdf) = spec.to_sdf() {
                        self.model_sdfs[spec.world_id] = Some(sdf);
                    }
                }
            }
            self.topo = Some(built);
        }
    }

    fn detect_self_collisions(&mut self, model: &NewtonModel, x: &[Vec3]) -> f64 {
        self.sc_entries.clear();
        self.v2sc_idx.clear();
        self.v2sc_slot.clear();
        self.sc_active_verts.clear();
        self.sc_color_groups.clear();
        self.clean_color_groups.clear();

        let topo = match &self.topo {
            Some(t) => t,
            None => return 0.0,
        };
        let nv = topo.n_verts;
        self.v2sc_ptr.fill(0);
        self.sc_vert_flag.fill(false);

        if !self.config.self_collision || self.config.contact_k <= 0.0 || topo.n_edges < 2 {
            return 0.0;
        }

        let mut max_pen = 0.0_f64;
        for w_edges in &topo.world_edges {
            if w_edges.len() < 2 {
                continue;
            }
            let mut max_r = 0.0_f64;
            let mut segs: Vec<(usize, usize)> = Vec::with_capacity(w_edges.len());
            for &(ei, u, v) in w_edges {
                max_r = max_r.max(topo.edge_radius[ei]);
                segs.push((u, v));
            }
            let pad = (max_r * 1.5).max(1e-4);
            let cell = (4.0 * max_r).max(0.01);
            let mut grid = SpatialHashGrid::new(cell);
            let cand_pairs = grid.find_segment_pairs(x, &segs, pad);
            for (s0, s1) in cand_pairs {
                let (e0, a0, a1) = w_edges[s0];
                let (e1, b0, b1) = w_edges[s1];
                let r_sum = topo.edge_radius[e0] + topo.edge_radius[e1];

                // Skip same-cable near-adjacent edges whose rest separation is already below r_sum.
                if topo.edge_cable[e0] == topo.edge_cable[e1] && !model.cable_init_pos.is_empty() {
                    let rest_d = segment_segment_distance(
                        model.cable_init_pos[a0],
                        model.cable_init_pos[a1],
                        model.cable_init_pos[b0],
                        model.cable_init_pos[b1],
                    )
                    .dist;
                    if rest_d < r_sum {
                        continue;
                    }
                }

                let ssd = segment_segment_distance(x[a0], x[a1], x[b0], x[b1]);
                if ssd.dist < r_sum {
                    let pen = r_sum - ssd.dist;
                    if pen > max_pen {
                        max_pen = pen;
                    }
                    let normal = ssd.normal.normalized_or(Vec3::EZ);
                    let om_s = 1.0 - ssd.s;
                    let om_t = 1.0 - ssd.t;
                    self.sc_entries.push(SelfCollisionEntry {
                        verts: [a0, a1, b0, b1],
                        weights: [om_s, ssd.s, -om_t, -ssd.t],
                        normal,
                        r_sum,
                    });
                }
            }
        }

        if self.sc_entries.is_empty() {
            return max_pen;
        }

        // Build vertex-to-self-collision CSR & conflict-free dynamic coloring.
        let mut v2sc_lists: Vec<Vec<(usize, u8)>> = vec![Vec::new(); nv];
        for (sci, entry) in self.sc_entries.iter().enumerate() {
            for (slot, &vk) in entry.verts.iter().enumerate() {
                if vk < nv {
                    v2sc_lists[vk].push((sci, slot as u8));
                    if !self.sc_vert_flag[vk] {
                        self.sc_vert_flag[vk] = true;
                        self.sc_active_verts.push(vk);
                    }
                }
            }
        }
        self.v2sc_ptr[0] = 0;
        for vi in 0..nv {
            for &(sci, slot) in &v2sc_lists[vi] {
                self.v2sc_idx.push(sci);
                self.v2sc_slot.push(slot);
            }
            self.v2sc_ptr[vi + 1] = self.v2sc_idx.len();
        }

        // Partition base colors into untouched vertices (parallel-safe) and collision-affected vertices.
        self.clean_color_groups = topo
            .base_color_groups
            .iter()
            .map(|grp| {
                grp.iter()
                    .copied()
                    .filter(|&vi| !self.sc_vert_flag[vi])
                    .collect()
            })
            .filter(|g: &Vec<usize>| !g.is_empty())
            .collect();

        let n_sc = self.sc_active_verts.len();
        let mut g2l = vec![usize::MAX; nv];
        for (li, &gv) in self.sc_active_verts.iter().enumerate() {
            g2l[gv] = li;
        }
        let mut sc_adj: Vec<Vec<usize>> = vec![Vec::new(); n_sc];
        for (li, &gv) in self.sc_active_verts.iter().enumerate() {
            for &nb in &topo.base_adj[gv] {
                let lnb = g2l[nb];
                if lnb != usize::MAX && lnb != li {
                    sc_adj[li].push(lnb);
                }
            }
        }
        for entry in &self.sc_entries {
            for i in 0..4 {
                let li = g2l[entry.verts[i]];
                if li == usize::MAX {
                    continue;
                }
                for j in (i + 1)..4 {
                    let lj = g2l[entry.verts[j]];
                    if lj != usize::MAX && lj != li {
                        sc_adj[li].push(lj);
                        sc_adj[lj].push(li);
                    }
                }
            }
        }
        for list in &mut sc_adj {
            list.sort_unstable();
            list.dedup();
        }
        let local_colors = welsh_powell_color(n_sc, &sc_adj);
        self.sc_color_groups = local_colors
            .into_iter()
            .map(|g| g.into_iter().map(|li| self.sc_active_verts[li]).collect())
            .collect();

        max_pen
    }

    /// Advance cables while optionally interpolating `is_static` kinematic anchor bodies from
    /// `prev_static_poses` to `state_in.body_pose` across substeps for Galilean invariance.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_kinematic_poses(
        &mut self,
        model: &NewtonModel,
        state_in: &NewtonState,
        state_out: &mut NewtonState,
        control: &NewtonControl,
        contacts: &ContactsBuffer,
        dt: f64,
        prev_static_poses: Option<&[Se3]>,
    ) -> Result<NewtonStepStats, String> {
        if !(dt.is_finite() && dt >= 0.0) {
            return Err(format!("dt must be finite and >= 0, got {dt}"));
        }

        // Preserve all MPM particle fields and copy baseline rigid/cable states into state_out.
        state_out.body_pose.clone_from(&state_in.body_pose);
        state_out.body_vel.clone_from(&state_in.body_vel);
        state_out
            .body_ext_wrench
            .clone_from(&state_in.body_ext_wrench);
        if control.body_wrench_ext.len() == model.bodies.len() {
            for bi in 0..model.bodies.len().min(state_out.body_ext_wrench.len()) {
                if !model.bodies[bi].is_static {
                    state_out.body_ext_wrench[bi] = control.body_wrench_ext[bi];
                }
            }
        }
        state_out.particle_pos.clone_from(&state_in.particle_pos);
        state_out.particle_vel.clone_from(&state_in.particle_vel);
        state_out.particle_f.clone_from(&state_in.particle_f);
        state_out.particle_c.clone_from(&state_in.particle_c);
        state_out.particle_jp.clone_from(&state_in.particle_jp);
        state_out.particle_vc.clone_from(&state_in.particle_vc);
        state_out.cable_pos.clone_from(&state_in.cable_pos);
        state_out.cable_vel.clone_from(&state_in.cable_vel);
        state_out
            .cable_edge_quat
            .clone_from(&state_in.cable_edge_quat);
        state_out
            .cable_edge_omega
            .clone_from(&state_in.cable_edge_omega);
        state_out.time = state_in.time + dt;
        state_out.step_count = state_in.step_count + 1;

        let n_bodies_init = model.bodies.len().min(state_out.body_pose.len());
        self.last_attachment_wrenches.resize(n_bodies_init, Vec6::ZERO);
        self.last_attachment_wrenches.fill(Vec6::ZERO);

        if dt == 0.0 {
            return Ok(NewtonStepStats {
                solver_name: self.name().to_string(),
                substeps: 0,
                iterations: 0,
                primal_residual: 0.0,
                dual_residual: 0.0,
                n_contacts: contacts.contacts.len(),
                kinetic_energy: 0.0,
                max_penetration: contacts.max_penetration(),
                converged: true,
            });
        }

        self.ensure_topology(model);
        let n_sub = self.config.substeps.max(1);
        let vbd_iters = self.config.vbd_iters.max(1);
        let dt_sub = dt / (n_sub as f64);
        let inv_dt = 1.0 / dt_sub.max(EPS_SAFE);
        let inv_h2 = inv_dt * inv_dt;

        let n_bodies = model.bodies.len().min(state_out.body_pose.len());
        let n_verts = model.total_cable_vertices.min(state_out.cable_pos.len());
        let rho = self.config.chebyshev_rho;
        let use_cheb = rho.is_finite() && rho > 0.0 && rho < 1.0;
        let rho2 = rho * rho;
        let max_sp = self.config.max_speed;

        let kin_interp = prev_static_poses.filter(|prev| prev.len() >= n_bodies);
        let end_poses = kin_interp.map(|_| state_in.body_pose[..n_bodies].to_vec());
        let end_vels = kin_interp.map(|_| state_in.body_vel[..n_bodies].to_vec());

        self.body_pose_prev.resize(n_bodies, Se3::IDENTITY);
        self.body_p_tilde.resize(n_bodies, Vec3::ZERO);
        self.body_w_tilde.resize(n_bodies, Vec3::ZERO);
        self.body_force_col.resize(n_bodies, Vec3::ZERO);
        self.body_torque_col.resize(n_bodies, Vec3::ZERO);

        let mut last_primal_res = 0.0_f64;
        let mut last_dual_res = 0.0_f64;
        let mut max_pen = contacts.max_penetration();
        let mut n_active_contacts = contacts.contacts.len();

        for sub in 0..n_sub {
            // Smoothly interpolate kinematic (`is_static`) anchor bodies across substeps.
            if let (Some(prev), Some(ref end_p)) = (kin_interp, &end_poses) {
                let a0 = (sub as f64) / (n_sub as f64);
                let a1 = ((sub + 1) as f64) / (n_sub as f64);
                for bi in 0..n_bodies {
                    if !model.bodies[bi].is_static {
                        continue;
                    }
                    let p0 = prev[bi].pos;
                    let p1 = end_p[bi].pos;
                    let q0 = prev[bi].rot.normalized();
                    let q1 = end_p[bi].rot.normalized();
                    let p_sub0 = p0 + (p1 - p0) * a0;
                    let p_sub1 = p0 + (p1 - p0) * a1;
                    let dphi = (q1 * q0.conj()).canonical().log();
                    let q_sub1 = (Quat::exp(dphi * a1) * q0).normalized();
                    let v_sub = (p_sub1 - p_sub0) * inv_dt;
                    let w_sub = dphi / dt;
                    state_out.body_pose[bi] = Se3::new(p_sub1, q_sub1);
                    state_out.body_vel[bi] = make_vec6(v_sub, w_sub);
                }
            }
            // 1. Detect cable-cable self-collisions at substep start and update dynamic coloring.
            let sc_pen = self.detect_self_collisions(model, &state_out.cable_pos[..n_verts]);
            if sc_pen > max_pen {
                max_pen = sc_pen;
            }
            if !self.sc_entries.is_empty() {
                n_active_contacts = n_active_contacts.max(self.sc_entries.len());
            }

            let topo = self.topo.as_ref().expect("topology ensured");
            let terrain_sdf = self.terrain_sdf.as_deref();
            let model_sdfs = &self.model_sdfs;

            // 2. Predict cable vertices (un-damped inertial target; Rayleigh damping is implicit).
            for vi in 0..n_verts {
                let is_pin = model.cable_vertex_pinned.get(vi).copied().unwrap_or(false);
                if is_pin {
                    let p = state_out.cable_pos[vi];
                    self.x_prev[vi] = p;
                    self.x_tilde[vi] = p;
                    self.x_cheb_prev[vi] = p;
                    if vi < state_out.cable_vel.len() {
                        state_out.cable_vel[vi] = Vec3::ZERO;
                    }
                    continue;
                }
                let x0 = state_out.cable_pos[vi];
                let v0 = state_out.cable_vel.get(vi).copied().unwrap_or(Vec3::ZERO);
                let wid = topo.vert_world[vi];
                let grav = model
                    .world_gravity
                    .get(wid)
                    .copied()
                    .unwrap_or(Vec3::new(0.0, 0.0, -9.81));
                let vn = clamp_speed(v0 + grav * dt_sub, max_sp);
                let tx = x0 + vn * dt_sub;
                self.x_prev[vi] = x0;
                self.x_tilde[vi] = tx;
                state_out.cable_pos[vi] = tx;
                if use_cheb {
                    self.x_cheb_prev[vi] = tx;
                }
            }

            // 3. Accumulate rigid-rigid contact forces & cable-collider reaction forces for dynamic bodies.
            self.body_force_col.fill(Vec3::ZERO);
            self.body_torque_col.fill(Vec3::ZERO);
            if self.config.contact_k > 0.0 {
                for cp in &contacts.contacts {
                    if cp.penetration <= 0.0 {
                        continue;
                    }
                    let n = cp.normal_a_to_b.normalized_or(Vec3::EZ);
                    let va = if !cp.is_static_a && cp.body_a < n_bodies {
                        let (vl, wa) = vec6_lin_ang(state_out.body_vel[cp.body_a]);
                        vl + wa.cross(cp.point_world - state_out.body_pose[cp.body_a].pos)
                    } else {
                        Vec3::ZERO
                    };
                    let vb = if !cp.is_static_b && cp.body_b < n_bodies {
                        let (vl, wb) = vec6_lin_ang(state_out.body_vel[cp.body_b]);
                        vl + wb.cross(cp.point_world - state_out.body_pose[cp.body_b].pos)
                    } else {
                        Vec3::ZERO
                    };
                    let vn_rel = (vb - va).dot(n);
                    let f_n = (self.config.contact_k * cp.penetration - self.config.contact_c * vn_rel)
                        .max(0.0);
                    let f_on_b = n * f_n;
                    if !cp.is_static_a && cp.body_a < n_bodies {
                        self.body_force_col[cp.body_a] -= f_on_b;
                        self.body_torque_col[cp.body_a] -=
                            (cp.point_world - state_out.body_pose[cp.body_a].pos).cross(f_on_b);
                    }
                    if !cp.is_static_b && cp.body_b < n_bodies {
                        self.body_force_col[cp.body_b] += f_on_b;
                        self.body_torque_col[cp.body_b] +=
                            (cp.point_world - state_out.body_pose[cp.body_b].pos).cross(f_on_b);
                    }
                }
            }

            // Predict dynamic rigid bodies.
            for bi in 0..n_bodies {
                let b_spec = &model.bodies[bi];
                self.body_pose_prev[bi] = state_out.body_pose[bi];
                if b_spec.is_static {
                    self.body_p_tilde[bi] = state_out.body_pose[bi].pos;
                    self.body_w_tilde[bi] = Vec3::ZERO;
                    continue;
                }
                let p0 = state_out.body_pose[bi].pos;
                let q0 = state_out.body_pose[bi].rot;
                let (v0, w0) = vec6_lin_ang(state_out.body_vel[bi]);
                let wid = b_spec.world_id.min(model.world_gravity.len().saturating_sub(1));
                let grav = model
                    .world_gravity
                    .get(wid)
                    .copied()
                    .unwrap_or(Vec3::new(0.0, 0.0, -9.81));
                let ext = control
                    .body_wrench_ext
                    .get(bi)
                    .copied()
                    .unwrap_or(Vec6::ZERO);
                let (f_ext, tau_ext) = vec6_lin_ang(ext);
                let m_b = b_spec.mass.max(1e-9);
                let lin_damp = b_spec.linear_damping.max(0.0);
                let ang_damp = b_spec.angular_damping.max(0.0);

                let f_tot = f_ext + self.body_force_col[bi];
                let tau_tot = tau_ext + self.body_torque_col[bi];
                let v_pred = clamp_speed(v0 + (grav + f_tot / m_b) * dt_sub, max_sp);
                let p_tilde = p0 + v_pred * dt_sub;

                let r = q0.to_mat3();
                let ix = b_spec.i_body[0].max(1e-9);
                let iy = b_spec.i_body[1].max(1e-9);
                let iz = b_spec.i_body[2].max(1e-9);
                let i_w = r.mul_mat(Mat3::diag([ix, iy, iz])).mul_mat(r.transpose());
                let i_inv_w = r
                    .mul_mat(Mat3::diag([1.0 / ix, 1.0 / iy, 1.0 / iz]))
                    .mul_mat(r.transpose());
                let gyro = w0.cross(i_w.mul_vec(w0));
                let w_tilde = w0 + i_inv_w.mul_vec(tau_tot - gyro) * dt_sub;

                self.body_p_tilde[bi] = p_tilde;
                self.body_w_tilde[bi] = w_tilde;

                // Bodies without cable attachments advance immediately with implicit damping.
                if topo.b2a_ptr[bi] == topo.b2a_ptr[bi + 1] {
                    let v_new = clamp_speed(
                        (v0 + (grav + f_tot / m_b) * dt_sub) / (1.0 + lin_damp * dt_sub),
                        max_sp,
                    );
                    let w_new = w_tilde / (1.0 + ang_damp * dt_sub);
                    let p_new = p0 + v_new * dt_sub;
                    let q_new = (Quat::exp(w_new * dt_sub) * q0).normalized();
                    state_out.body_pose[bi] = Se3::new(p_new, q_new);
                    state_out.body_vel[bi] = make_vec6(v_new, w_new);
                } else {
                    let p_init = p0 + (v_pred / (1.0 + lin_damp * dt_sub)) * dt_sub;
                    let w_init = w_tilde / (1.0 + ang_damp * dt_sub);
                    let q_init = (Quat::exp(w_init * dt_sub) * q0).normalized();
                    state_out.body_pose[bi] = Se3::new(p_init, q_init);
                    state_out.body_vel[bi] = make_vec6(v_pred / (1.0 + lin_damp * dt_sub), w_init);
                }
            }

            // 4. Colored VBD sweeps + coupled implicit dynamic rigid body attachment updates.
            self.in_contact_mask.fill(false);
            let mut omega = 1.0_f64;
            let has_sc = !self.sc_entries.is_empty();
            let cfg_ref = &self.config;

            for it in 0..vbd_iters {
                if use_cheb {
                    omega = chebyshev_omega(it, rho2, omega);
                    if it > 0 {
                        self.x_k[..n_verts].copy_from_slice(&state_out.cable_pos[..n_verts]);
                    }
                } else if it + 1 == vbd_iters {
                    self.x_k[..n_verts].copy_from_slice(&state_out.cable_pos[..n_verts]);
                }

                let color_sets: &[&[Vec<usize>]] = if has_sc {
                    &[&self.clean_color_groups, &self.sc_color_groups]
                } else {
                    &[&topo.base_color_groups]
                };

                for color_list in color_sets {
                    for color_verts in *color_list {
                        let n_c = color_verts.len();
                        if n_c < VBD_COLOR_PAR_THRESHOLD {
                            for &vi in color_verts {
                                if vi >= n_verts
                                    || model.cable_vertex_pinned.get(vi).copied().unwrap_or(false)
                                {
                                    continue;
                                }
                                let (x_new_opt, hit) = eval_vertex_block(
                                    vi,
                                    topo,
                                    cfg_ref,
                                    model,
                                    &state_out.cable_pos[..n_verts],
                                    &self.x_prev[..n_verts],
                                    &self.x_tilde[..n_verts],
                                    &state_out.cable_edge_quat,
                                    &state_out.body_pose[..n_bodies],
                                    &state_out.body_vel[..n_bodies],
                                    &self.sc_entries,
                                    &self.v2sc_ptr,
                                    &self.v2sc_idx,
                                    &self.v2sc_slot,
                                    terrain_sdf,
                                    model_sdfs,
                                    dt_sub,
                                    inv_dt,
                                    inv_h2,
                                );
                                if hit {
                                    self.in_contact_mask[vi] = true;
                                }
                                if let Some(xn) = x_new_opt {
                                    state_out.cable_pos[vi] = xn;
                                }
                            }
                        } else {
                            if self.color_updates.len() < n_c {
                                self.color_updates.resize(n_c, None);
                            }
                            let x_ref = &state_out.cable_pos[..n_verts];
                            let xp_ref = &self.x_prev[..n_verts];
                            let xt_ref = &self.x_tilde[..n_verts];
                            let eq_ref = &state_out.cable_edge_quat;
                            let bp_ref = &state_out.body_pose[..n_bodies];
                            let bv_ref = &state_out.body_vel[..n_bodies];
                            let sc_ref = &self.sc_entries;
                            let v2sc_p = &self.v2sc_ptr;
                            let v2sc_i = &self.v2sc_idx;
                            let v2sc_s = &self.v2sc_slot;
                            let out_slice = &mut self.color_updates[..n_c];
                            let contact_flags: Vec<bool> = color_verts
                                .par_iter()
                                .zip(out_slice.par_iter_mut())
                                .map(|(&vi, slot)| {
                                    if vi >= n_verts
                                        || model
                                            .cable_vertex_pinned
                                            .get(vi)
                                            .copied()
                                            .unwrap_or(false)
                                    {
                                        *slot = None;
                                        return false;
                                    }
                                    let (x_new_opt, hit) = eval_vertex_block(
                                        vi,
                                        topo,
                                        cfg_ref,
                                        model,
                                        x_ref,
                                        xp_ref,
                                        xt_ref,
                                        eq_ref,
                                        bp_ref,
                                        bv_ref,
                                        sc_ref,
                                        v2sc_p,
                                        v2sc_i,
                                        v2sc_s,
                                        terrain_sdf,
                                        model_sdfs,
                                        dt_sub,
                                        inv_dt,
                                        inv_h2,
                                    );
                                    *slot = x_new_opt;
                                    hit
                                })
                                .collect();
                            for ((&vi, opt), hit) in color_verts
                                .iter()
                                .zip(&self.color_updates[..n_c])
                                .zip(contact_flags)
                            {
                                if hit {
                                    self.in_contact_mask[vi] = true;
                                }
                                if let Some(xn) = *opt {
                                    state_out.cable_pos[vi] = xn;
                                }
                            }
                        }
                    }
                }

                // Coupled implicit update for dynamic rigid bodies carrying cable attachments
                // (exact equal-and-opposite penalty force + torque exchange).
                if cfg_ref.attach_k > 0.0 && !topo.attachments.is_empty() {
                    for bi in 0..n_bodies {
                        let b_spec = &model.bodies[bi];
                        if b_spec.is_static || topo.b2a_ptr[bi] == topo.b2a_ptr[bi + 1] {
                            continue;
                        }
                        let m_b = b_spec.mass.max(1e-9);
                        let p_prev = self.body_pose_prev[bi].pos;
                        let q_prev = self.body_pose_prev[bi].rot;
                        let p_cur = state_out.body_pose[bi].pos;
                        let q_cur = state_out.body_pose[bi].rot;
                        let lin_damp = b_spec.linear_damping.max(0.0);
                        let ang_damp = b_spec.angular_damping.max(0.0);

                        // Implicit linear solve: H_lin * dp = -g_lin
                        let w_m = m_b * inv_h2;
                        let w_d = lin_damp * m_b * inv_dt;
                        let mut g_lin = (p_cur - self.body_p_tilde[bi]) * w_m + (p_cur - p_prev) * w_d;
                        let mut h_lin = w_m + w_d;

                        for p in topo.b2a_ptr[bi]..topo.b2a_ptr[bi + 1] {
                            let att = topo.attachments[topo.b2a_idx[p]];
                            if att.global_v >= n_verts {
                                continue;
                            }
                            let r_b = q_cur.rotate(att.local_anchor);
                            let anc_w = p_cur + r_b;
                            let xv = state_out.cable_pos[att.global_v];
                            let vv = (xv - self.x_prev[att.global_v]) * inv_dt;
                            let (_, omega_b) = vec6_lin_ang(state_out.body_vel[bi]);
                            let v_anc = (p_cur - p_prev) * inv_dt + omega_b.cross(r_b);
                            let f_b = (xv - anc_w) * cfg_ref.attach_k + (vv - v_anc) * att.c_damp;
                            g_lin -= f_b;
                            h_lin += cfg_ref.attach_k + att.c_damp * inv_dt;
                        }
                        let dp = if h_lin > EPS_SAFE && h_lin.is_finite() {
                            -g_lin / h_lin
                        } else {
                            Vec3::ZERO
                        };
                        let p_next = if vec_is_finite(dp) {
                            p_cur + dp
                        } else {
                            p_cur
                        };

                        // Implicit angular solve: H_ang * d_theta = -g_ang
                        let r_mat = q_cur.to_mat3();
                        let ix = b_spec.i_body[0].max(1e-9);
                        let iy = b_spec.i_body[1].max(1e-9);
                        let iz = b_spec.i_body[2].max(1e-9);
                        let i_w = r_mat
                            .mul_mat(Mat3::diag([ix, iy, iz]))
                            .mul_mat(r_mat.transpose());
                        let dtheta_cur = (q_cur * q_prev.conj()).log();
                        let w_ang_m = i_w * inv_h2;
                        let w_ang_d = i_w * (ang_damp * inv_dt);
                        let mut g_ang = w_ang_m.mul_vec(dtheta_cur - self.body_w_tilde[bi] * dt_sub)
                            + w_ang_d.mul_vec(dtheta_cur);
                        let mut h_ang = w_ang_m + w_ang_d;
                        let v_lin_next = (p_next - p_prev) * inv_dt;

                        for p in topo.b2a_ptr[bi]..topo.b2a_ptr[bi + 1] {
                            let att = topo.attachments[topo.b2a_idx[p]];
                            if att.global_v >= n_verts {
                                continue;
                            }
                            let r_b = q_cur.rotate(att.local_anchor);
                            let anc_w = p_next + r_b;
                            let xv = state_out.cable_pos[att.global_v];
                            let vv = (xv - self.x_prev[att.global_v]) * inv_dt;
                            let (_, omega_b) = vec6_lin_ang(state_out.body_vel[bi]);
                            let v_anc = v_lin_next + omega_b.cross(r_b);
                            let f_b = (xv - anc_w) * cfg_ref.attach_k + (vv - v_anc) * att.c_damp;
                            g_ang -= r_b.cross(f_b);
                            let r_skew = r_b.skew();
                            let k_eff = cfg_ref.attach_k + att.c_damp * inv_dt;
                            // -[r_b]_x^2 = [r_b]_x^T [r_b]_x is symmetric PSD.
                            h_ang += r_skew.transpose().mul_mat(r_skew) * k_eff;
                        }
                        let q_next = match sym_spd_solve(h_ang, g_ang) {
                            Some(d_th) if vec_is_finite(d_th) => {
                                (Quat::exp(d_th) * q_cur).normalized()
                            }
                            _ => q_cur,
                        };
                        let w_next = (q_next * q_prev.conj()).log() * inv_dt;
                        state_out.body_pose[bi] = Se3::new(p_next, q_next);
                        state_out.body_vel[bi] = make_vec6(clamp_speed(v_lin_next, max_sp), w_next);
                    }
                }

                // Post-sweep contact-aware Chebyshev acceleration (skip contact/attached/pinned vertices).
                if use_cheb && it > 0 {
                    let contact_ref = &self.in_contact_mask;
                    let x_k_ref = &self.x_k;
                    let pin_ref = &model.cable_vertex_pinned;
                    if n_verts < VBD_CHEB_PAR_THRESHOLD {
                        for vi in 0..n_verts {
                            if pin_ref.get(vi).copied().unwrap_or(false) {
                                continue;
                            }
                            let gx = state_out.cable_pos[vi];
                            if !vec_is_finite(gx) {
                                self.x_cheb_prev[vi] = x_k_ref[vi];
                                continue;
                            }
                            if contact_ref[vi] {
                                self.x_cheb_prev[vi] = gx;
                                continue;
                            }
                            let old_km1 = self.x_cheb_prev[vi];
                            self.x_cheb_prev[vi] = x_k_ref[vi];
                            state_out.cable_pos[vi] = old_km1 + (gx - old_km1) * omega;
                        }
                    } else {
                        state_out.cable_pos[..n_verts]
                            .par_iter_mut()
                            .zip(self.x_cheb_prev[..n_verts].par_iter_mut())
                            .enumerate()
                            .for_each(|(vi, (x_i, x_km1_i))| {
                                if pin_ref.get(vi).copied().unwrap_or(false) {
                                    return;
                                }
                                let gx = *x_i;
                                if !vec_is_finite(gx) {
                                    *x_km1_i = x_k_ref[vi];
                                    return;
                                }
                                if contact_ref[vi] {
                                    *x_km1_i = gx;
                                    return;
                                }
                                let old_km1 = *x_km1_i;
                                *x_km1_i = x_k_ref[vi];
                                *x_i = old_km1 + (gx - old_km1) * omega;
                            });
                    }
                }
            }

            // Accumulate bidirectional reaction wrenches exerted BY cable ON attached rigid bodies.
            let k_att = self.config.attach_k.max(0.0);
            if k_att > 0.0 && !topo.attachments.is_empty() {
                let inv_n_sub = 1.0 / (n_sub as f64);
                for att in &topo.attachments {
                    if att.global_v >= n_verts || att.body_id >= n_bodies {
                        continue;
                    }
                    let pose = state_out.body_pose[att.body_id];
                    let p_att = pose.transform_point(att.local_anchor);
                    let r_b = p_att - pose.pos;
                    let (v_b, omega_b) = vec6_lin_ang(state_out.body_vel[att.body_id]);
                    let v_att = v_b + omega_b.cross(r_b);
                    let x_v = state_out.cable_pos[att.global_v];
                    let v_v = (x_v - self.x_prev[att.global_v]) * inv_dt;
                    let f_raw = (x_v - p_att) * k_att + (v_v - v_att) * att.c_damp;
                    let tau_raw = r_b.cross(f_raw);
                    let f_on_body = if vec_is_finite(f_raw) {
                        f_raw
                    } else {
                        Vec3::ZERO
                    };
                    let tau_on_body = if vec_is_finite(tau_raw) {
                        tau_raw
                    } else {
                        Vec3::ZERO
                    };
                    self.last_attachment_wrenches[att.body_id] +=
                        make_vec6(f_on_body * inv_n_sub, tau_on_body * inv_n_sub);
                }
            }

            // 5. Finalize cable velocities, track residuals, and relax Cosserat twist.
            let mut max_dx = 0.0_f64;
            let mut sub_contacts = 0usize;
            for vi in 0..n_verts {
                if self.in_contact_mask[vi] {
                    sub_contacts += 1;
                }
                if model.cable_vertex_pinned.get(vi).copied().unwrap_or(false) {
                    state_out.cable_pos[vi] = self.x_prev[vi];
                    if vi < state_out.cable_vel.len() {
                        state_out.cable_vel[vi] = Vec3::ZERO;
                    }
                    continue;
                }
                let dx = (state_out.cable_pos[vi] - self.x_k[vi]).norm();
                if dx > max_dx {
                    max_dx = dx;
                }
                let vn = clamp_speed((state_out.cable_pos[vi] - self.x_prev[vi]) * inv_dt, max_sp);
                if vi < state_out.cable_vel.len() {
                    state_out.cable_vel[vi] = vn;
                }
                if self.config.enforce_ground {
                    let rad = model.cable_vertex_radius.get(vi).copied().unwrap_or(0.0);
                    let pen = rad - (state_out.cable_pos[vi].0[2] - self.config.ground_z);
                    if pen > max_pen {
                        max_pen = pen;
                    }
                }
                let active_sdf: Option<&dyn fg_sdf::SdfField> = terrain_sdf.or_else(|| {
                    let wid = topo.vert_world[vi];
                    model_sdfs.get(wid).and_then(|o| o.as_deref())
                });
                if let Some(sdf) = active_sdf {
                    let rad = model.cable_vertex_radius.get(vi).copied().unwrap_or(0.0);
                    let q = sdf.query(state_out.cable_pos[vi]);
                    if q.phi.is_finite() {
                        let pen = rad - q.phi;
                        if pen > max_pen {
                            max_pen = pen;
                        }
                    }
                }
            }
            n_active_contacts = n_active_contacts.max(sub_contacts);
            last_primal_res = max_dx;

            // Compute maximum cable-rigid attachment error as dual residual.
            let mut max_att_err = 0.0_f64;
            for att in &topo.attachments {
                if att.global_v < n_verts && att.body_id < n_bodies {
                    let anc_w = state_out.body_pose[att.body_id].transform_point(att.local_anchor);
                    let err = (state_out.cable_pos[att.global_v] - anc_w).norm();
                    if err > max_att_err {
                        max_att_err = err;
                    }
                }
            }
            last_dual_res = max_att_err;

            // Accumulate cable-collider reaction impulses on dynamic rigid bodies not updated via attachments.
            if self.config.contact_k > 0.0 && !model.colliders.is_empty() {
                self.body_force_col.fill(Vec3::ZERO);
                self.body_torque_col.fill(Vec3::ZERO);
                for vi in 0..n_verts {
                    let wid = topo.vert_world[vi];
                    let rad = model.cable_vertex_radius.get(vi).copied().unwrap_or(0.0);
                    let xi = state_out.cable_pos[vi];
                    let (c_start, c_end) = model
                        .world_collider_ranges
                        .get(wid)
                        .copied()
                        .unwrap_or((0, model.colliders.len()));
                    for col in &model.colliders
                        [c_start.min(model.colliders.len())..c_end.min(model.colliders.len())]
                    {
                        if col.is_static || col.body_id >= n_bodies {
                            continue;
                        }
                        let c_pose = state_out.body_pose[col.body_id].compose(col.local_pose);
                        let (phi, n_w) = collider_sdf_world(col.shape, c_pose, xi);
                        let pen = rad + col.margin.max(0.0) - phi;
                        if pen > 0.0 {
                            if pen > max_pen {
                                max_pen = pen;
                            }
                            let (v_b, omega_b) = vec6_lin_ang(state_out.body_vel[col.body_id]);
                            let r_b = xi - state_out.body_pose[col.body_id].pos;
                            let v_pt = v_b + omega_b.cross(r_b);
                            let v_rel = state_out.cable_vel[vi] - v_pt;
                            let f_n =
                                (self.config.contact_k * pen - self.config.contact_c * v_rel.dot(n_w))
                                    .max(0.0);
                            let f_on_body = -n_w * f_n;
                            self.body_force_col[col.body_id] += f_on_body;
                            self.body_torque_col[col.body_id] += r_b.cross(f_on_body);
                        }
                    }
                }
                for bi in 0..n_bodies {
                    let b_spec = &model.bodies[bi];
                    if b_spec.is_static {
                        continue;
                    }
                    let f_c = self.body_force_col[bi];
                    let t_c = self.body_torque_col[bi];
                    if f_c.norm_sq() == 0.0 && t_c.norm_sq() == 0.0 {
                        continue;
                    }
                    let (v_b, w_b) = vec6_lin_ang(state_out.body_vel[bi]);
                    let v_new = clamp_speed(v_b + (f_c / b_spec.mass.max(1e-9)) * dt_sub, max_sp);
                    let r_mat = state_out.body_pose[bi].rot.to_mat3();
                    let i_inv_w = r_mat
                        .mul_mat(Mat3::diag([
                            1.0 / b_spec.i_body[0].max(1e-9),
                            1.0 / b_spec.i_body[1].max(1e-9),
                            1.0 / b_spec.i_body[2].max(1e-9),
                        ]))
                        .mul_mat(r_mat.transpose());
                    let w_new = w_b + i_inv_w.mul_vec(t_c) * dt_sub;
                    state_out.body_vel[bi] = make_vec6(v_new, w_new);
                }
            }

            if self.config.enable_twist || topo.has_any_rest_curvature {
                update_and_relax_twist(
                    topo,
                    &self.x_prev[..n_verts],
                    &state_out.cable_pos[..n_verts],
                    &mut state_out.cable_edge_quat,
                    &mut state_out.cable_edge_omega,
                    dt_sub,
                );
            }
        }

        // Restore authoritative end-of-step kinematic anchor poses/velocities if interpolated.
        if let (Some(ref end_p), Some(ref end_v)) = (end_poses, end_vels) {
            for bi in 0..n_bodies {
                if model.bodies[bi].is_static {
                    state_out.body_pose[bi] = end_p[bi];
                    state_out.body_vel[bi] = end_v[bi];
                }
            }
        }

        // Compute total kinetic energy and finiteness check.
        let mut ke = 0.0_f64;
        let mut all_finite = true;
        for vi in 0..n_verts {
            let p = state_out.cable_pos[vi];
            let v = state_out.cable_vel.get(vi).copied().unwrap_or(Vec3::ZERO);
            if !vec_is_finite(p) || !vec_is_finite(v) {
                all_finite = false;
            }
            let m = model.cable_vertex_mass.get(vi).copied().unwrap_or(0.0);
            ke += 0.5 * m * v.norm_sq();
        }
        for bi in 0..n_bodies {
            let b_spec = &model.bodies[bi];
            if b_spec.is_static {
                continue;
            }
            let p = state_out.body_pose[bi].pos;
            let (vl, wl) = vec6_lin_ang(state_out.body_vel[bi]);
            if !vec_is_finite(p) || !vec_is_finite(vl) || !vec_is_finite(wl) {
                all_finite = false;
            }
            let wl_b = state_out.body_pose[bi].rot.inv_rotate(wl);
            let rot_ke = 0.5
                * (b_spec.i_body[0] * wl_b.0[0] * wl_b.0[0]
                    + b_spec.i_body[1] * wl_b.0[1] * wl_b.0[1]
                    + b_spec.i_body[2] * wl_b.0[2] * wl_b.0[2]);
            ke += 0.5 * b_spec.mass * vl.norm_sq() + rot_ke;
        }

        Ok(NewtonStepStats {
            solver_name: self.name().to_string(),
            substeps: n_sub,
            iterations: n_sub * vbd_iters,
            primal_residual: last_primal_res,
            dual_residual: last_dual_res,
            n_contacts: n_active_contacts,
            kinetic_energy: ke,
            max_penetration: max_pen,
            converged: all_finite,
        })
    }
}

impl PhysicsSolver for VbdUnifiedSolverRs {
    fn name(&self) -> &'static str {
        "VbdUnified"
    }

    fn step(
        &mut self,
        model: &NewtonModel,
        state_in: &NewtonState,
        state_out: &mut NewtonState,
        control: &NewtonControl,
        contacts: &ContactsBuffer,
        dt: f64,
    ) -> Result<NewtonStepStats, String> {
        self.step_with_kinematic_poses(model, state_in, state_out, control, contacts, dt, None)
    }
}

/// GPU NVRTC runner for colored VBD cable integration (`newton_vbd_cable.cu`).
pub struct RustVbdCableGpu {
    rt: Arc<NvrtcCudaRuntime>,
    _module: CudaModule,
    fn_predict: CudaFunction,
    fn_color_sweep: CudaFunction,
    fn_chebyshev: CudaFunction,
    fn_finalize: CudaFunction,
    fp64: bool,
    /// Solver configuration parameters.
    pub config: VbdCableConfig,
    n_verts: usize,
    n_edges: usize,
    n_triples: usize,
    color_groups: Vec<(CudaDeviceBuf, usize)>,
    d_mass: Option<CudaDeviceBuf>,
    d_vert_radius: Option<CudaDeviceBuf>,
    d_pin_mask: Option<CudaDeviceBuf>,
    d_pin_pos: Option<CudaDeviceBuf>,
    d_v2e_ptr: Option<CudaDeviceBuf>,
    d_v2e_edge: Option<CudaDeviceBuf>,
    d_edges: Option<CudaDeviceBuf>,
    d_edge_rest_len: Option<CudaDeviceBuf>,
    d_edge_ks: Option<CudaDeviceBuf>,
    d_v2b_ptr: Option<CudaDeviceBuf>,
    d_v2b_triple: Option<CudaDeviceBuf>,
    d_v2b_loc: Option<CudaDeviceBuf>,
    d_triples: Option<CudaDeviceBuf>,
    d_triple_kb: Option<CudaDeviceBuf>,
    d_triple_rest_d0: Option<CudaDeviceBuf>,
    d_x: Option<CudaDeviceBuf>,
    d_v: Option<CudaDeviceBuf>,
    d_x_prev: Option<CudaDeviceBuf>,
    d_x_tilde: Option<CudaDeviceBuf>,
    d_x_k: Option<CudaDeviceBuf>,
    d_x_cheb_prev: Option<CudaDeviceBuf>,
}

impl RustVbdCableGpu {
    /// Compile `newton_vbd_cable.cu` via NVRTC and load all kernel entry points.
    pub fn new(
        rt: Arc<NvrtcCudaRuntime>,
        config: VbdCableConfig,
        fp64: bool,
    ) -> Result<Self, String> {
        let flag = if fp64 { "-DFG_USE_FP64=1" } else { "-DFG_USE_FP64=0" };
        let kname = if fp64 {
            "newton_vbd_cable_f64"
        } else {
            "newton_vbd_cable_f32"
        };
        let art = rt.compile_cached(VBD_CABLE_CUDA_SRC, kname, None, &[flag], None, true)?;
        let module = rt.load_module(&art.binary)?;
        let fn_predict = module.get_function("vbd_cable_predict_kernel")?;
        let fn_color_sweep = module.get_function("vbd_cable_color_sweep_kernel")?;
        let fn_chebyshev = module.get_function("vbd_cable_chebyshev_kernel")?;
        let fn_finalize = module.get_function("vbd_cable_finalize_kernel")?;
        Ok(Self {
            rt,
            _module: module,
            fn_predict,
            fn_color_sweep,
            fn_chebyshev,
            fn_finalize,
            fp64,
            config,
            n_verts: 0,
            n_edges: 0,
            n_triples: 0,
            color_groups: Vec::new(),
            d_mass: None,
            d_vert_radius: None,
            d_pin_mask: None,
            d_pin_pos: None,
            d_v2e_ptr: None,
            d_v2e_edge: None,
            d_edges: None,
            d_edge_rest_len: None,
            d_edge_ks: None,
            d_v2b_ptr: None,
            d_v2b_triple: None,
            d_v2b_loc: None,
            d_triples: None,
            d_triple_kb: None,
            d_triple_rest_d0: None,
            d_x: None,
            d_v: None,
            d_x_prev: None,
            d_x_tilde: None,
            d_x_k: None,
            d_x_cheb_prev: None,
        })
    }

    /// Return `true` when compiled in strict IEEE FP64 mode.
    #[inline]
    pub fn is_fp64(&self) -> bool {
        self.fp64
    }

    fn alloc_real_slice(&self, data: &[f64]) -> Result<CudaDeviceBuf, String> {
        if self.fp64 {
            if data.is_empty() {
                self.rt.alloc_zeros(std::mem::size_of::<f64>())
            } else {
                self.rt.alloc_slice(data)
            }
        } else if data.is_empty() {
            self.rt.alloc_zeros(std::mem::size_of::<f32>())
        } else {
            let f32_data: Vec<f32> = data.iter().map(|&v| v as f32).collect();
            self.rt.alloc_slice(&f32_data)
        }
    }

    /// Upload cable topology and initial state from `model` and `state` onto the GPU.
    pub fn upload_model(&mut self, model: &NewtonModel, state: &NewtonState) -> Result<(), String> {
        let topo = build_cable_topology(model, self.config.attach_k);
        let nv = topo.n_verts;
        let ne = topo.n_edges;
        let nt = topo.triples.len();
        self.n_verts = nv;
        self.n_edges = ne;
        self.n_triples = nt;
        if nv == 0 {
            return Ok(());
        }

        let mut x_flat = vec![0.0_f64; nv * 3];
        let mut v_flat = vec![0.0_f64; nv * 3];
        let mut mass = vec![1e-3_f64; nv];
        let mut rad = vec![0.0_f64; nv];
        let mut pin_mask = vec![0u8; nv];
        for vi in 0..nv {
            let p = state.cable_pos.get(vi).copied().unwrap_or(Vec3::ZERO);
            let v = state.cable_vel.get(vi).copied().unwrap_or(Vec3::ZERO);
            x_flat[vi * 3] = p.0[0];
            x_flat[vi * 3 + 1] = p.0[1];
            x_flat[vi * 3 + 2] = p.0[2];
            v_flat[vi * 3] = v.0[0];
            v_flat[vi * 3 + 1] = v.0[1];
            v_flat[vi * 3 + 2] = v.0[2];
            mass[vi] = model.cable_vertex_mass.get(vi).copied().unwrap_or(1e-3).max(1e-9);
            rad[vi] = model.cable_vertex_radius.get(vi).copied().unwrap_or(0.0);
            pin_mask[vi] = u8::from(model.cable_vertex_pinned.get(vi).copied().unwrap_or(false));
        }

        let v2e_ptr_u32: Vec<u32> = topo.v2e_ptr.iter().map(|&x| x as u32).collect();
        let v2e_edge_u32: Vec<u32> = topo.v2e_edge.iter().map(|&x| x as u32).collect();
        let mut edges_u32 = Vec::with_capacity(ne * 2);
        for &(u, v) in &topo.edges {
            edges_u32.push(u as u32);
            edges_u32.push(v as u32);
        }

        self.color_groups.clear();
        for grp in &topo.base_color_groups {
            let ids_u32: Vec<u32> = grp.iter().map(|&x| x as u32).collect();
            let buf = self.rt.alloc_slice(&ids_u32)?;
            self.color_groups.push((buf, ids_u32.len()));
        }

        self.d_mass = Some(self.alloc_real_slice(&mass)?);
        self.d_vert_radius = Some(self.alloc_real_slice(&rad)?);
        self.d_pin_mask = Some(self.rt.alloc_slice(&pin_mask)?);
        self.d_pin_pos = Some(self.alloc_real_slice(&x_flat)?);
        self.d_v2e_ptr = Some(self.rt.alloc_slice(&v2e_ptr_u32)?);
        self.d_v2e_edge = if v2e_edge_u32.is_empty() {
            Some(self.rt.alloc_zeros(std::mem::size_of::<u32>())?)
        } else {
            Some(self.rt.alloc_slice(&v2e_edge_u32)?)
        };
        self.d_edges = if edges_u32.is_empty() {
            Some(self.rt.alloc_zeros(std::mem::size_of::<u32>())?)
        } else {
            Some(self.rt.alloc_slice(&edges_u32)?)
        };
        self.d_edge_rest_len = Some(self.alloc_real_slice(&topo.edge_rest_len)?);
        self.d_edge_ks = Some(self.alloc_real_slice(&topo.edge_ks)?);

        if nt > 0 {
            let v2b_ptr_u32: Vec<u32> = topo.v2b_ptr.iter().map(|&x| x as u32).collect();
            let v2b_tri_u32: Vec<u32> = topo.v2b_triple.iter().map(|&x| x as u32).collect();
            let mut triples_u32 = Vec::with_capacity(nt * 3);
            let mut triple_kb = Vec::with_capacity(nt);
            let mut triple_rest_d0 = Vec::with_capacity(nt);
            let mut any_rest_curv = false;
            for tr in &topo.triples {
                triples_u32.push(tr.a as u32);
                triples_u32.push(tr.b as u32);
                triples_u32.push(tr.c as u32);
                triple_kb.push(tr.k_b);
                if tr.has_rest_curvature {
                    any_rest_curv = true;
                    let xa = state.cable_pos.get(tr.a).copied().unwrap_or(Vec3::ZERO);
                    let xb = state.cable_pos.get(tr.b).copied().unwrap_or(Vec3::ZERO);
                    let xc = state.cable_pos.get(tr.c).copied().unwrap_or(Vec3::ZERO);
                    let t0 = (xb - xa).normalized_or(Vec3::EX);
                    let t1 = (xc - xb).normalized_or(Vec3::EX);
                    let d0 = (t1 - t0).norm();
                    triple_rest_d0.push(d0);
                } else {
                    triple_rest_d0.push(0.0);
                }
            }
            self.d_v2b_ptr = Some(self.rt.alloc_slice(&v2b_ptr_u32)?);
            self.d_v2b_triple = Some(self.rt.alloc_slice(&v2b_tri_u32)?);
            self.d_v2b_loc = Some(self.rt.alloc_slice(&topo.v2b_loc)?);
            self.d_triples = Some(self.rt.alloc_slice(&triples_u32)?);
            self.d_triple_kb = Some(self.alloc_real_slice(&triple_kb)?);
            self.d_triple_rest_d0 = if any_rest_curv {
                Some(self.alloc_real_slice(&triple_rest_d0)?)
            } else {
                None
            };
        } else {
            self.d_v2b_ptr = None;
            self.d_v2b_triple = None;
            self.d_v2b_loc = None;
            self.d_triples = None;
            self.d_triple_kb = None;
            self.d_triple_rest_d0 = None;
        }

        let elem_bytes = if self.fp64 {
            std::mem::size_of::<f64>()
        } else {
            std::mem::size_of::<f32>()
        };
        let pos_bytes = nv * 3 * elem_bytes;
        self.d_x = Some(self.alloc_real_slice(&x_flat)?);
        self.d_v = Some(self.alloc_real_slice(&v_flat)?);
        self.d_x_prev = Some(self.rt.alloc_zeros(pos_bytes)?);
        self.d_x_tilde = Some(self.rt.alloc_zeros(pos_bytes)?);
        self.d_x_k = Some(self.rt.alloc_zeros(pos_bytes)?);
        self.d_x_cheb_prev = Some(self.rt.alloc_zeros(pos_bytes)?);
        Ok(())
    }

    /// Execute one macro step (`substeps` × `vbd_iters`) on the GPU using `gravity` and `dt`.
    pub fn step_gpu(&mut self, gravity: Vec3, dt: f64, rayleigh_alpha: f64) -> Result<(), String> {
        if !(dt.is_finite() && dt >= 0.0) {
            return Err(format!("dt must be finite and >= 0, got {dt}"));
        }
        if self.n_verts == 0 || dt == 0.0 {
            return Ok(());
        }
        let d_mass = self.d_mass.as_ref().ok_or("model not uploaded")?.device_ptr();
        let d_rad = self
            .d_vert_radius
            .as_ref()
            .ok_or("model not uploaded")?
            .device_ptr();
        let d_pin_mask = self
            .d_pin_mask
            .as_ref()
            .ok_or("model not uploaded")?
            .device_ptr();
        let d_pin_pos = self
            .d_pin_pos
            .as_ref()
            .ok_or("model not uploaded")?
            .device_ptr();
        let d_v2e_ptr = self
            .d_v2e_ptr
            .as_ref()
            .ok_or("model not uploaded")?
            .device_ptr();
        let d_v2e_edge = self
            .d_v2e_edge
            .as_ref()
            .ok_or("model not uploaded")?
            .device_ptr();
        let d_edges = self
            .d_edges
            .as_ref()
            .ok_or("model not uploaded")?
            .device_ptr();
        let d_edge_len = self
            .d_edge_rest_len
            .as_ref()
            .ok_or("model not uploaded")?
            .device_ptr();
        let d_edge_ks = self
            .d_edge_ks
            .as_ref()
            .ok_or("model not uploaded")?
            .device_ptr();
        let d_v2b_ptr = self.d_v2b_ptr.as_ref().map_or(0u64, |b| b.device_ptr());
        let d_v2b_tri = self.d_v2b_triple.as_ref().map_or(0u64, |b| b.device_ptr());
        let d_v2b_loc = self.d_v2b_loc.as_ref().map_or(0u64, |b| b.device_ptr());
        let d_triples = self.d_triples.as_ref().map_or(0u64, |b| b.device_ptr());
        let d_triple_kb = self.d_triple_kb.as_ref().map_or(0u64, |b| b.device_ptr());
        let d_triple_rest_d0 = self
            .d_triple_rest_d0
            .as_ref()
            .map_or(0u64, |b| b.device_ptr());
        let d_x = self.d_x.as_ref().ok_or("model not uploaded")?.device_ptr();
        let d_v = self.d_v.as_ref().ok_or("model not uploaded")?.device_ptr();
        let d_xp = self
            .d_x_prev
            .as_ref()
            .ok_or("model not uploaded")?
            .device_ptr();
        let d_xt = self
            .d_x_tilde
            .as_ref()
            .ok_or("model not uploaded")?
            .device_ptr();
        let d_xk_buf = self.d_x_k.as_ref().ok_or("model not uploaded")?;
        let d_x_buf = self.d_x.as_ref().ok_or("model not uploaded")?;
        let d_xk = d_xk_buf.device_ptr();
        let d_xcp = self
            .d_x_cheb_prev
            .as_ref()
            .ok_or("model not uploaded")?
            .device_ptr();

        let n_sub = self.config.substeps.max(1);
        let vbd_iters = self.config.vbd_iters.max(1);
        let dt_sub = dt / (n_sub as f64);
        let rho = self.config.chebyshev_rho;
        let use_cheb = rho.is_finite() && rho > 0.0 && rho < 1.0;
        let rho2 = rho * rho;
        let enforce_g: i32 = i32::from(self.config.enforce_ground);
        let nv_u64 = self.n_verts as u64;
        let elem_bytes = if self.fp64 {
            std::mem::size_of::<f64>()
        } else {
            std::mem::size_of::<f32>()
        };
        let pos_bytes = self.n_verts * 3 * elem_bytes;
        let grid_v = [(self.n_verts as u32).div_ceil(GPU_BLOCK_THREADS), 1, 1];
        let block = [GPU_BLOCK_THREADS, 1, 1];

        for _ in 0..n_sub {
            self.launch_predict(
                nv_u64,
                dt_sub,
                gravity,
                self.config.max_speed,
                d_mass,
                d_pin_mask,
                d_pin_pos,
                d_xp,
                d_xt,
                if use_cheb { d_xcp } else { 0 },
                d_x,
                d_v,
                grid_v,
                block,
            )?;

            let mut omega = 1.0_f64;
            for it in 0..vbd_iters {
                if use_cheb {
                    omega = chebyshev_omega(it, rho2, omega);
                    if it > 0 {
                        d_xk_buf.copy_from_device(d_x_buf, pos_bytes)?;
                    }
                }
                for (c_buf, c_len) in &self.color_groups {
                    if *c_len == 0 {
                        continue;
                    }
                    let grid_c = [(*c_len as u32).div_ceil(GPU_BLOCK_THREADS), 1, 1];
                    self.launch_color_sweep(
                        nv_u64,
                        *c_len as u64,
                        c_buf.device_ptr(),
                        dt_sub,
                        rayleigh_alpha.max(0.0),
                        enforce_g,
                        self.config.ground_z,
                        self.config.contact_k,
                        self.config.contact_c,
                        self.config.contact_mu,
                        d_mass,
                        d_rad,
                        d_pin_mask,
                        d_xp,
                        d_xt,
                        d_v2e_ptr,
                        d_v2e_edge,
                        d_edges,
                        d_edge_len,
                        d_edge_ks,
                        d_v2b_ptr,
                        d_v2b_tri,
                        d_v2b_loc,
                        d_triples,
                        d_triple_kb,
                        d_triple_rest_d0,
                        d_x,
                        grid_c,
                        block,
                    )?;
                }
                if use_cheb && it > 0 {
                    self.launch_chebyshev(
                        nv_u64,
                        omega,
                        enforce_g,
                        self.config.ground_z,
                        self.config.contact_k,
                        d_rad,
                        d_pin_mask,
                        d_xk,
                        d_xcp,
                        d_x,
                        grid_v,
                        block,
                    )?;
                }
            }

            self.launch_finalize(
                nv_u64,
                dt_sub,
                self.config.max_speed,
                d_pin_mask,
                d_pin_pos,
                d_xp,
                d_x,
                d_v,
                grid_v,
                block,
            )?;
        }
        self.rt.synchronize()
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_predict(
        &self,
        mut nv: u64,
        dt_sub: f64,
        g: Vec3,
        max_speed: f64,
        mut d_mass: u64,
        mut d_pin_mask: u64,
        mut d_pin_pos: u64,
        mut d_xp: u64,
        mut d_xt: u64,
        mut d_xcp: u64,
        mut d_x: u64,
        mut d_v: u64,
        grid: [u32; 3],
        block: [u32; 3],
    ) -> Result<(), String> {
        let mut p_null: u64 = 0;
        if self.fp64 {
            let mut dt_r = dt_sub;
            let mut gx = g.0[0];
            let mut gy = g.0[1];
            let mut gz = g.0[2];
            let mut ms = max_speed;
            let mut pin_alpha = 1.0_f64;
            let mut params: [*mut c_void; 17] = [
                (&mut nv as *mut u64).cast(),
                (&mut dt_r as *mut f64).cast(),
                (&mut gx as *mut f64).cast(),
                (&mut gy as *mut f64).cast(),
                (&mut gz as *mut f64).cast(),
                (&mut ms as *mut f64).cast(),
                (&mut d_mass as *mut u64).cast(),
                (&mut d_pin_mask as *mut u64).cast(),
                (&mut p_null as *mut u64).cast(),
                (&mut d_pin_pos as *mut u64).cast(),
                (&mut pin_alpha as *mut f64).cast(),
                (&mut p_null as *mut u64).cast(),
                (&mut d_xp as *mut u64).cast(),
                (&mut d_xt as *mut u64).cast(),
                (&mut d_xcp as *mut u64).cast(),
                (&mut d_x as *mut u64).cast(),
                (&mut d_v as *mut u64).cast(),
            ];
            unsafe {
                self.rt.launch_kernel(
                    self.fn_predict,
                    grid,
                    block,
                    0,
                    ptr::null_mut(),
                    &mut params,
                )
            }
        } else {
            let mut dt_r = dt_sub as f32;
            let mut gx = g.0[0] as f32;
            let mut gy = g.0[1] as f32;
            let mut gz = g.0[2] as f32;
            let mut ms = max_speed as f32;
            let mut pin_alpha = 1.0_f32;
            let mut params: [*mut c_void; 17] = [
                (&mut nv as *mut u64).cast(),
                (&mut dt_r as *mut f32).cast(),
                (&mut gx as *mut f32).cast(),
                (&mut gy as *mut f32).cast(),
                (&mut gz as *mut f32).cast(),
                (&mut ms as *mut f32).cast(),
                (&mut d_mass as *mut u64).cast(),
                (&mut d_pin_mask as *mut u64).cast(),
                (&mut p_null as *mut u64).cast(),
                (&mut d_pin_pos as *mut u64).cast(),
                (&mut pin_alpha as *mut f32).cast(),
                (&mut p_null as *mut u64).cast(),
                (&mut d_xp as *mut u64).cast(),
                (&mut d_xt as *mut u64).cast(),
                (&mut d_xcp as *mut u64).cast(),
                (&mut d_x as *mut u64).cast(),
                (&mut d_v as *mut u64).cast(),
            ];
            unsafe {
                self.rt.launch_kernel(
                    self.fn_predict,
                    grid,
                    block,
                    0,
                    ptr::null_mut(),
                    &mut params,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_color_sweep(
        &self,
        mut nv: u64,
        mut c_len: u64,
        mut c_ids: u64,
        dt_sub: f64,
        rayleigh_alpha: f64,
        mut enforce_g: i32,
        ground_z: f64,
        contact_k: f64,
        contact_c: f64,
        contact_mu: f64,
        mut d_mass: u64,
        mut d_rad: u64,
        mut d_pin_mask: u64,
        mut d_xp: u64,
        mut d_xt: u64,
        mut d_v2e_ptr: u64,
        mut d_v2e_edge: u64,
        mut d_edges: u64,
        mut d_edge_len: u64,
        mut d_edge_ks: u64,
        mut d_v2b_ptr: u64,
        mut d_v2b_tri: u64,
        mut d_v2b_loc: u64,
        mut d_triples: u64,
        mut d_triple_kb: u64,
        mut d_triple_rest_d0: u64,
        mut d_x: u64,
        grid: [u32; 3],
        block: [u32; 3],
    ) -> Result<(), String> {
        if self.fp64 {
            let mut dt_r = dt_sub;
            let mut ra = rayleigh_alpha;
            let mut gz = ground_z;
            let mut ck = contact_k;
            let mut cc = contact_c;
            let mut cm = contact_mu;
            let mut params: [*mut c_void; 27] = [
                (&mut nv as *mut u64).cast(),
                (&mut c_len as *mut u64).cast(),
                (&mut c_ids as *mut u64).cast(),
                (&mut dt_r as *mut f64).cast(),
                (&mut ra as *mut f64).cast(),
                (&mut enforce_g as *mut i32).cast(),
                (&mut gz as *mut f64).cast(),
                (&mut ck as *mut f64).cast(),
                (&mut cc as *mut f64).cast(),
                (&mut cm as *mut f64).cast(),
                (&mut d_mass as *mut u64).cast(),
                (&mut d_rad as *mut u64).cast(),
                (&mut d_pin_mask as *mut u64).cast(),
                (&mut d_xp as *mut u64).cast(),
                (&mut d_xt as *mut u64).cast(),
                (&mut d_v2e_ptr as *mut u64).cast(),
                (&mut d_v2e_edge as *mut u64).cast(),
                (&mut d_edges as *mut u64).cast(),
                (&mut d_edge_len as *mut u64).cast(),
                (&mut d_edge_ks as *mut u64).cast(),
                (&mut d_v2b_ptr as *mut u64).cast(),
                (&mut d_v2b_tri as *mut u64).cast(),
                (&mut d_v2b_loc as *mut u64).cast(),
                (&mut d_triples as *mut u64).cast(),
                (&mut d_triple_kb as *mut u64).cast(),
                (&mut d_triple_rest_d0 as *mut u64).cast(),
                (&mut d_x as *mut u64).cast(),
            ];
            unsafe {
                self.rt.launch_kernel(
                    self.fn_color_sweep,
                    grid,
                    block,
                    0,
                    ptr::null_mut(),
                    &mut params,
                )
            }
        } else {
            let mut dt_r = dt_sub as f32;
            let mut ra = rayleigh_alpha as f32;
            let mut gz = ground_z as f32;
            let mut ck = contact_k as f32;
            let mut cc = contact_c as f32;
            let mut cm = contact_mu as f32;
            let mut params: [*mut c_void; 27] = [
                (&mut nv as *mut u64).cast(),
                (&mut c_len as *mut u64).cast(),
                (&mut c_ids as *mut u64).cast(),
                (&mut dt_r as *mut f32).cast(),
                (&mut ra as *mut f32).cast(),
                (&mut enforce_g as *mut i32).cast(),
                (&mut gz as *mut f32).cast(),
                (&mut ck as *mut f32).cast(),
                (&mut cc as *mut f32).cast(),
                (&mut cm as *mut f32).cast(),
                (&mut d_mass as *mut u64).cast(),
                (&mut d_rad as *mut u64).cast(),
                (&mut d_pin_mask as *mut u64).cast(),
                (&mut d_xp as *mut u64).cast(),
                (&mut d_xt as *mut u64).cast(),
                (&mut d_v2e_ptr as *mut u64).cast(),
                (&mut d_v2e_edge as *mut u64).cast(),
                (&mut d_edges as *mut u64).cast(),
                (&mut d_edge_len as *mut u64).cast(),
                (&mut d_edge_ks as *mut u64).cast(),
                (&mut d_v2b_ptr as *mut u64).cast(),
                (&mut d_v2b_tri as *mut u64).cast(),
                (&mut d_v2b_loc as *mut u64).cast(),
                (&mut d_triples as *mut u64).cast(),
                (&mut d_triple_kb as *mut u64).cast(),
                (&mut d_triple_rest_d0 as *mut u64).cast(),
                (&mut d_x as *mut u64).cast(),
            ];
            unsafe {
                self.rt.launch_kernel(
                    self.fn_color_sweep,
                    grid,
                    block,
                    0,
                    ptr::null_mut(),
                    &mut params,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_chebyshev(
        &self,
        mut nv: u64,
        omega: f64,
        mut enforce_g: i32,
        ground_z: f64,
        contact_k: f64,
        mut d_rad: u64,
        mut d_pin_mask: u64,
        mut d_xk: u64,
        mut d_xcp: u64,
        mut d_x: u64,
        grid: [u32; 3],
        block: [u32; 3],
    ) -> Result<(), String> {
        if self.fp64 {
            let mut om = omega;
            let mut gz = ground_z;
            let mut ck = contact_k;
            let mut params: [*mut c_void; 10] = [
                (&mut nv as *mut u64).cast(),
                (&mut om as *mut f64).cast(),
                (&mut enforce_g as *mut i32).cast(),
                (&mut gz as *mut f64).cast(),
                (&mut ck as *mut f64).cast(),
                (&mut d_rad as *mut u64).cast(),
                (&mut d_pin_mask as *mut u64).cast(),
                (&mut d_xk as *mut u64).cast(),
                (&mut d_xcp as *mut u64).cast(),
                (&mut d_x as *mut u64).cast(),
            ];
            unsafe {
                self.rt.launch_kernel(
                    self.fn_chebyshev,
                    grid,
                    block,
                    0,
                    ptr::null_mut(),
                    &mut params,
                )
            }
        } else {
            let mut om = omega as f32;
            let mut gz = ground_z as f32;
            let mut ck = contact_k as f32;
            let mut params: [*mut c_void; 10] = [
                (&mut nv as *mut u64).cast(),
                (&mut om as *mut f32).cast(),
                (&mut enforce_g as *mut i32).cast(),
                (&mut gz as *mut f32).cast(),
                (&mut ck as *mut f32).cast(),
                (&mut d_rad as *mut u64).cast(),
                (&mut d_pin_mask as *mut u64).cast(),
                (&mut d_xk as *mut u64).cast(),
                (&mut d_xcp as *mut u64).cast(),
                (&mut d_x as *mut u64).cast(),
            ];
            unsafe {
                self.rt.launch_kernel(
                    self.fn_chebyshev,
                    grid,
                    block,
                    0,
                    ptr::null_mut(),
                    &mut params,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_finalize(
        &self,
        mut nv: u64,
        dt_sub: f64,
        max_speed: f64,
        mut d_pin_mask: u64,
        mut d_pin_pos: u64,
        mut d_xp: u64,
        mut d_x: u64,
        mut d_v: u64,
        grid: [u32; 3],
        block: [u32; 3],
    ) -> Result<(), String> {
        let mut p_null: u64 = 0;
        if self.fp64 {
            let mut dt_r = dt_sub;
            let mut ms = max_speed;
            let mut pin_alpha = 1.0_f64;
            let mut params: [*mut c_void; 10] = [
                (&mut nv as *mut u64).cast(),
                (&mut dt_r as *mut f64).cast(),
                (&mut ms as *mut f64).cast(),
                (&mut d_pin_mask as *mut u64).cast(),
                (&mut p_null as *mut u64).cast(),
                (&mut d_pin_pos as *mut u64).cast(),
                (&mut pin_alpha as *mut f64).cast(),
                (&mut d_xp as *mut u64).cast(),
                (&mut d_x as *mut u64).cast(),
                (&mut d_v as *mut u64).cast(),
            ];
            unsafe {
                self.rt.launch_kernel(
                    self.fn_finalize,
                    grid,
                    block,
                    0,
                    ptr::null_mut(),
                    &mut params,
                )
            }
        } else {
            let mut dt_r = dt_sub as f32;
            let mut ms = max_speed as f32;
            let mut pin_alpha = 1.0_f32;
            let mut params: [*mut c_void; 10] = [
                (&mut nv as *mut u64).cast(),
                (&mut dt_r as *mut f32).cast(),
                (&mut ms as *mut f32).cast(),
                (&mut d_pin_mask as *mut u64).cast(),
                (&mut p_null as *mut u64).cast(),
                (&mut d_pin_pos as *mut u64).cast(),
                (&mut pin_alpha as *mut f32).cast(),
                (&mut d_xp as *mut u64).cast(),
                (&mut d_x as *mut u64).cast(),
                (&mut d_v as *mut u64).cast(),
            ];
            unsafe {
                self.rt.launch_kernel(
                    self.fn_finalize,
                    grid,
                    block,
                    0,
                    ptr::null_mut(),
                    &mut params,
                )
            }
        }
    }

    /// Download GPU cable positions and velocities back into `state_out`.
    pub fn download_state(&self, state_out: &mut NewtonState) -> Result<(), String> {
        let nv = self.n_verts;
        if nv == 0 {
            return Ok(());
        }
        let d_x = self.d_x.as_ref().ok_or("model not uploaded")?;
        let d_v = self.d_v.as_ref().ok_or("model not uploaded")?;
        state_out.cable_pos.resize(nv, Vec3::ZERO);
        state_out.cable_vel.resize(nv, Vec3::ZERO);
        if self.fp64 {
            let mut hx = vec![0.0_f64; nv * 3];
            let mut hv = vec![0.0_f64; nv * 3];
            d_x.copy_to_host(&mut hx)?;
            d_v.copy_to_host(&mut hv)?;
            for vi in 0..nv {
                state_out.cable_pos[vi] = Vec3::new(hx[vi * 3], hx[vi * 3 + 1], hx[vi * 3 + 2]);
                state_out.cable_vel[vi] = Vec3::new(hv[vi * 3], hv[vi * 3 + 1], hv[vi * 3 + 2]);
            }
        } else {
            let mut hx = vec![0.0_f32; nv * 3];
            let mut hv = vec![0.0_f32; nv * 3];
            d_x.copy_to_host(&mut hx)?;
            d_v.copy_to_host(&mut hv)?;
            for vi in 0..nv {
                state_out.cable_pos[vi] = Vec3::new(
                    hx[vi * 3] as f64,
                    hx[vi * 3 + 1] as f64,
                    hx[vi * 3 + 2] as f64,
                );
                state_out.cable_vel[vi] = Vec3::new(
                    hv[vi * 3] as f64,
                    hv[vi * 3 + 1] as f64,
                    hv[vi * 3 + 2] as f64,
                );
            }
        }
        Ok(())
    }

    /// Return the number of uploaded cable vertices, edges, and bending triples.
    #[inline]
    pub fn topology_counts(&self) -> (usize, usize, usize) {
        (self.n_verts, self.n_edges, self.n_triples)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::newton_arch::{NewtonBodySpec, NewtonCableSpec};

    fn build_single_world_model(
        gravity: Vec3,
        bodies: Vec<NewtonBodySpec>,
        cables: Vec<NewtonCableSpec>,
    ) -> (NewtonModel, NewtonState, NewtonControl) {
        let mut cable_vertex_offsets = Vec::with_capacity(cables.len());
        let mut cable_edge_offsets = Vec::with_capacity(cables.len());
        let mut cable_init_pos = Vec::new();
        let mut cable_vertex_mass = Vec::new();
        let mut cable_vertex_radius = Vec::new();
        let mut cable_vertex_pinned = Vec::new();
        let mut cable_edge_rest_len = Vec::new();
        let mut cable_edge_pairs = Vec::new();

        for spec in &cables {
            let v_off = cable_init_pos.len();
            let e_off = cable_edge_pairs.len();
            cable_vertex_offsets.push(v_off);
            cable_edge_offsets.push(e_off);

            let nv = spec.vertices.len();
            let area = PI * spec.radius * spec.radius;
            let mut local_mass = vec![0.0_f64; nv];
            for k in 0..nv.saturating_sub(1) {
                let p0 = spec.vertices[k];
                let p1 = spec.vertices[k + 1];
                let l0 = (p1 - p0).norm();
                let em = spec.density * area * l0;
                local_mass[k] += 0.5 * em;
                local_mass[k + 1] += 0.5 * em;
                cable_edge_pairs.push((v_off + k, v_off + k + 1));
                cable_edge_rest_len.push(l0);
            }
            let mut pinned = vec![false; nv];
            for &pv in &spec.pinned_vertices {
                if pv < nv {
                    pinned[pv] = true;
                }
            }
            cable_init_pos.extend_from_slice(&spec.vertices);
            cable_vertex_mass.extend_from_slice(&local_mass);
            cable_vertex_radius.resize(v_off + nv, spec.radius);
            cable_vertex_pinned.extend_from_slice(&pinned);
        }

        let total_cable_vertices = cable_init_pos.len();
        let total_cable_edges = cable_edge_pairs.len();
        let n_bodies = bodies.len();
        let n_cables = cables.len();

        let state = NewtonState {
            body_pose: bodies.iter().map(|b| b.initial_pose).collect(),
            body_vel: bodies.iter().map(|b| b.initial_vel).collect(),
            body_ext_wrench: vec![Vec6::ZERO; n_bodies],
            particle_pos: Vec::new(),
            particle_vel: Vec::new(),
            particle_f: Vec::new(),
            particle_c: Vec::new(),
            particle_jp: Vec::new(),
            particle_vc: Vec::new(),
            cable_pos: cable_init_pos.clone(),
            cable_vel: vec![Vec3::ZERO; total_cable_vertices],
            cable_edge_quat: vec![Quat::IDENTITY; total_cable_edges],
            cable_edge_omega: vec![Vec3::ZERO; total_cable_edges],
            time: 0.0,
            step_count: 0,
        };
        let control = NewtonControl {
            joint_target_pos: Vec::new(),
            joint_target_vel: Vec::new(),
            joint_torque_ff: Vec::new(),
            body_wrench_ext: vec![Vec6::ZERO; n_bodies],
        };
        let model = NewtonModel {
            world_gravity: vec![gravity],
            world_body_ranges: vec![(0, n_bodies)],
            world_joint_ranges: vec![(0, 0)],
            world_collider_ranges: vec![(0, 0)],
            world_cable_ranges: vec![(0, n_cables)],
            world_mpm_ranges: vec![(0, 0)],
            materials: Vec::new(),
            colliders: Vec::new(),
            sdf_terrains: Vec::new(),
            exclude_pairs: Vec::new(),
            pair_overrides: Vec::new(),
            bodies,
            joints: Vec::new(),
            cable_rest_curvature: cables.iter().map(|c| c.rest_curvature).collect(),
            cables,
            mpm_clouds: Vec::new(),
            cable_vertex_offsets,
            cable_edge_offsets,
            total_cable_vertices,
            total_cable_edges,
            mpm_particle_offsets: Vec::new(),
            total_mpm_particles: 0,
            particle_init_pos: Vec::new(),
            particle_mass: Vec::new(),
            particle_vol: Vec::new(),
            particle_cloud_id: Vec::new(),
            particle_world_id: Vec::new(),
            cable_init_pos,
            cable_vertex_mass,
            cable_vertex_radius,
            cable_vertex_pinned,
            cable_edge_rest_len,
            cable_edge_pairs,
        };
        (model, state, control)
    }

    #[test]
    fn test_vbd_cable_cantilever_euler_bernoulli() {
        // Note: For L=0.5 m, n=16, r=0.005 m, rho=1200 kg/m^3, g=-9.81 m/s^2:
        // E=2e7 Pa yields linear Euler-Bernoulli w = 0.648 m > L (large-deflection elastica regime).
        // Using E=2e9 Pa places the beam in true small-deflection Euler-Bernoulli theory (w/L ~ 0.013),
        // where midpoint-clamped effective span L_eff = (n - 0.5) * h matches discrete curvature to 0.21%.
        let l_tot = 0.5_f64;
        let n_seg = 16usize;
        let h = l_tot / (n_seg as f64);
        let r = 0.005_f64;
        let e_mod = 2.0e9_f64;
        let rho = 1200.0_f64;
        let g = 9.81_f64;

        let verts: Vec<Vec3> = (0..=n_seg)
            .map(|i| Vec3::new((i as f64) * h, 0.0, 1.0))
            .collect();
        let cable = NewtonCableSpec {
            world_id: 0,
            name: "cantilever".to_string(),
            vertices: verts,
            radius: r,
            density: rho,
            youngs_modulus: e_mod,
            shear_modulus: e_mod / 2.6,
            damping: 60.0,
            pinned_vertices: vec![0, 1],
            body_attachments: Vec::new(),
            rest_curvature: false,
            bending_stiffness_scale: None,
        };
        let (model, mut state_in, control) =
            build_single_world_model(Vec3::new(0.0, 0.0, -g), Vec::new(), vec![cable]);
        let mut state_out = state_in.clone();
        let contacts = ContactsBuffer::new();

        let cfg = VbdCableConfig {
            substeps: 4,
            vbd_iters: 40,
            chebyshev_rho: 0.8,
            self_collision: false,
            enforce_ground: false,
            enable_twist: false,
            ..Default::default()
        };
        let mut solver = VbdUnifiedSolverRs::new(cfg);
        for _ in 0..150 {
            let stats = solver
                .step(&model, &state_in, &mut state_out, &control, &contacts, 0.002)
                .expect("cantilever step");
            assert!(stats.converged);
            std::mem::swap(&mut state_in, &mut state_out);
        }

        let area = PI * r * r;
        let i_area = PI * r * r * r * r * 0.25;
        let q = rho * area * g;
        let l_eff = ((n_seg as f64) - 0.5) * h;
        let w_ana = q * l_eff.powi(4) / (8.0 * e_mod * i_area);
        let w_sim = 1.0 - state_in.cable_pos[n_seg].0[2];
        let rel_err = (w_sim - w_ana).abs() / w_ana;
        assert!(
            rel_err < 0.05,
            "Euler-Bernoulli cantilever deflection mismatch: sim={w_sim:.6} m, ana={w_ana:.6} m, rel_err={:.2}%",
            rel_err * 100.0
        );
    }

    #[test]
    fn test_vbd_cable_self_collision() {
        let r = 0.01_f64;
        let n_seg = 6usize;
        let cable_a_verts: Vec<Vec3> = (0..=n_seg)
            .map(|i| Vec3::new(-0.3 + 0.6 * (i as f64) / (n_seg as f64), 0.0, 0.515))
            .collect();
        let cable_b_verts: Vec<Vec3> = (0..=n_seg)
            .map(|i| Vec3::new(0.0, -0.3 + 0.6 * (i as f64) / (n_seg as f64), 0.485))
            .collect();

        let cable_a = NewtonCableSpec {
            world_id: 0,
            name: "cable_x".to_string(),
            vertices: cable_a_verts,
            radius: r,
            density: 1200.0,
            youngs_modulus: 2.0e7,
            shear_modulus: 8.0e6,
            damping: 6.0,
            pinned_vertices: Vec::new(), // free to fall onto crossing cable_b
            body_attachments: Vec::new(),
            rest_curvature: false,
            bending_stiffness_scale: None,
        };
        let cable_b = NewtonCableSpec {
            world_id: 0,
            name: "cable_y".to_string(),
            vertices: cable_b_verts,
            radius: r,
            density: 1200.0,
            youngs_modulus: 2.0e7,
            shear_modulus: 8.0e6,
            damping: 6.0,
            pinned_vertices: vec![0, n_seg],
            body_attachments: Vec::new(),
            rest_curvature: false,
            bending_stiffness_scale: None,
        };

        let (model, mut state_in, control) = build_single_world_model(
            Vec3::new(0.0, 0.0, -25.0),
            Vec::new(),
            vec![cable_a, cable_b],
        );
        let mut state_out = state_in.clone();
        let contacts = ContactsBuffer::new();

        let cfg = VbdCableConfig {
            substeps: 8,
            vbd_iters: 25,
            chebyshev_rho: 0.7,
            contact_k: 2.0e4,
            contact_c: 40.0,
            contact_mu: 0.4,
            self_collision: true,
            enforce_ground: false,
            enable_twist: true,
            ..Default::default()
        };
        let mut solver = VbdUnifiedSolverRs::new(cfg);
        let r_sum = 2.0 * r;
        let mut min_dist_seen = f64::INFINITY;
        for _ in 0..120 {
            let stats = solver
                .step(&model, &state_in, &mut state_out, &control, &contacts, 0.002)
                .expect("self-collision step");
            assert!(stats.converged);
            std::mem::swap(&mut state_in, &mut state_out);
            let mut min_d_step = f64::INFINITY;
            for ea in 0..n_seg {
                let (a0, a1) = model.cable_edge_pairs[ea];
                for eb in n_seg..(2 * n_seg) {
                    let (b0, b1) = model.cable_edge_pairs[eb];
                    let d = segment_segment_distance(
                        state_in.cable_pos[a0],
                        state_in.cable_pos[a1],
                        state_in.cable_pos[b0],
                        state_in.cable_pos[b1],
                    )
                    .dist;
                    if d < min_d_step {
                        min_d_step = d;
                    }
                }
            }
            if min_d_step < min_dist_seen {
                min_dist_seen = min_d_step;
            }
        }
        assert!(
            min_dist_seen < 1.15 * r_sum,
            "crossing cables never made contact: min_dist_seen={min_dist_seen:.6}, r_sum={r_sum:.6}"
        );
        assert!(
            min_dist_seen >= 0.85 * r_sum,
            "crossing cables penetrated excessively: min_dist_seen={min_dist_seen:.6}, threshold={:.6}",
            0.85 * r_sum
        );
        assert!(
            state_in.cable_pos[n_seg / 2].0[2] > state_in.cable_pos[n_seg + 1 + n_seg / 2].0[2],
            "cable_x tunneled below cable_y"
        );
    }

    #[test]
    fn test_vbd_cable_rigid_suspension() {
        let n_seg = 8usize;
        let l_tot = 0.5_f64;
        let h = l_tot / (n_seg as f64);
        let r = 0.005_f64;
        let e_mod = 5.0e7_f64;
        let rho = 1200.0_f64;
        let g = 9.81_f64;
        let m_body = 1.0_f64;

        let verts: Vec<Vec3> = (0..=n_seg)
            .map(|i| Vec3::new(0.0, 0.0, 1.0 - (i as f64) * h))
            .collect();
        let body = NewtonBodySpec {
            world_id: 0,
            name: "payload".to_string(),
            mass: m_body,
            i_body: [0.01, 0.01, 0.01],
            initial_pose: Se3::new(Vec3::new(0.0, 0.0, 1.0 - l_tot), Quat::IDENTITY),
            initial_vel: Vec6::ZERO,
            is_static: false,
            linear_damping: 8.0,
            angular_damping: 4.0,
        };
        let cable = NewtonCableSpec {
            world_id: 0,
            name: "tether".to_string(),
            vertices: verts,
            radius: r,
            density: rho,
            youngs_modulus: e_mod,
            shear_modulus: e_mod / 2.6,
            damping: 4.0,
            pinned_vertices: vec![0],
            body_attachments: vec![(n_seg, 0, Vec3::ZERO)],
            rest_curvature: false,
            bending_stiffness_scale: None,
        };
        let (model, mut state_in, control) =
            build_single_world_model(Vec3::new(0.0, 0.0, -g), vec![body], vec![cable]);
        let mut state_out = state_in.clone();
        let contacts = ContactsBuffer::new();

        let cfg = VbdCableConfig {
            substeps: 8,
            vbd_iters: 25,
            chebyshev_rho: 0.7,
            self_collision: false,
            enforce_ground: false,
            enable_twist: true,
            attach_k: 5.0e5,
            ..Default::default()
        };
        let mut solver = VbdUnifiedSolverRs::new(cfg);
        for _ in 0..450 {
            let stats = solver
                .step(&model, &state_in, &mut state_out, &control, &contacts, 0.002)
                .expect("suspension step");
            assert!(stats.converged);
            std::mem::swap(&mut state_in, &mut state_out);
        }

        let anc_w = state_in.body_pose[0].transform_point(Vec3::ZERO);
        let attach_err = (state_in.cable_pos[n_seg] - anc_w).norm();
        assert!(
            attach_err < 2.0e-3,
            "cable-rigid attachment error too large: {attach_err:.6} m"
        );

        let area = PI * r * r;
        let k_s = e_mod * area / h;
        let top_len = (state_in.cable_pos[1] - state_in.cable_pos[0]).norm();
        let tension = k_s * (top_len - h);
        let free_cable_mass: f64 = model.cable_vertex_mass[1..].iter().sum();
        let expected_weight = (m_body + free_cable_mass) * g;
        let rel_err = (tension - expected_weight).abs() / expected_weight;
        assert!(
            rel_err < 0.05,
            "suspension tension mismatch: tension={tension:.4} N, expected={expected_weight:.4} N, rel_err={:.2}%",
            rel_err * 100.0
        );
    }

    #[test]
    fn test_vbd_cable_gpu_compile_and_step() {
        let rt = match NvrtcCudaRuntime::init(0, &[]) {
            Ok(r) => Arc::new(r),
            Err(e) => {
                eprintln!("[vbd_unified] CUDA/NVRTC unavailable on host: {e}");
                return;
            }
        };
        let n_seg = 12usize;
        let h = 0.5 / (n_seg as f64);
        let verts: Vec<Vec3> = (0..=n_seg)
            .map(|i| Vec3::new((i as f64) * h, 0.0, 0.5))
            .collect();
        let cable = NewtonCableSpec {
            world_id: 0,
            name: "gpu_cable".to_string(),
            vertices: verts,
            radius: 0.005,
            density: 1200.0,
            youngs_modulus: 2.0e7,
            shear_modulus: 8.0e6,
            damping: 2.0,
            pinned_vertices: vec![0, 1],
            body_attachments: Vec::new(),
            rest_curvature: false,
            bending_stiffness_scale: None,
        };
        let (model, mut state, _control) =
            build_single_world_model(Vec3::new(0.0, 0.0, -9.81), Vec::new(), vec![cable]);

        let cfg = VbdCableConfig {
            substeps: 4,
            vbd_iters: 16,
            chebyshev_rho: 0.7,
            enforce_ground: true,
            ground_z: 0.0,
            ..Default::default()
        };
        let mut gpu = RustVbdCableGpu::new(rt, cfg, true).expect("compile FP64 newton_vbd_cable.cu");
        assert!(gpu.is_fp64());
        gpu.upload_model(&model, &state).expect("upload cable model");
        for _ in 0..5 {
            gpu.step_gpu(Vec3::new(0.0, 0.0, -9.81), 0.002, 2.0)
                .expect("GPU VBD cable step");
        }
        gpu.download_state(&mut state).expect("download state");
        for (i, p) in state.cable_pos.iter().enumerate() {
            assert!(
                vec_is_finite(*p),
                "GPU cable vertex {i} non-finite: {:?}",
                p
            );
        }
        assert!(state.cable_pos[n_seg].0[2] < 0.5, "free tip should sag under gravity");
        assert!(
            (state.cable_pos[0] - model.cable_init_pos[0]).norm() < 1e-12,
            "pinned root moved on GPU"
        );
    }

    #[test]
    fn test_vbd_rest_curvature_zero_preload_and_compression_reaction() {
        let n_seg = 10usize;
        let half_span = 0.10_f64;
        let rise = 0.04_f64;
        let verts: Vec<Vec3> = (0..=n_seg)
            .map(|i| {
                let u = (i as f64) / (n_seg as f64);
                let x = -half_span + 2.0 * half_span * u;
                let z = rise * (PI * u).sin();
                Vec3::new(x, 0.0, z)
            })
            .collect();
        let left_plate = NewtonBodySpec {
            world_id: 0,
            name: "left_plate".to_string(),
            mass: 1.0,
            i_body: [0.01, 0.01, 0.01],
            initial_pose: Se3::new(Vec3::new(-half_span, 0.0, 0.0), Quat::IDENTITY),
            initial_vel: Vec6::ZERO,
            is_static: true,
            linear_damping: 0.0,
            angular_damping: 0.0,
        };
        let right_plate = NewtonBodySpec {
            world_id: 0,
            name: "right_plate".to_string(),
            mass: 1.0,
            i_body: [0.01, 0.01, 0.01],
            initial_pose: Se3::new(Vec3::new(half_span, 0.0, 0.0), Quat::IDENTITY),
            initial_vel: Vec6::ZERO,
            is_static: true,
            linear_damping: 0.0,
            angular_damping: 0.0,
        };
        let arch = NewtonCableSpec {
            world_id: 0,
            name: "arch_strip".to_string(),
            vertices: verts.clone(),
            radius: 0.005,
            density: 1200.0,
            youngs_modulus: 2.0e7,
            shear_modulus: 8.0e6,
            damping: 10.0,
            pinned_vertices: Vec::new(),
            body_attachments: vec![(0, 0, Vec3::ZERO), (n_seg, 1, Vec3::ZERO)],
            rest_curvature: true,
            bending_stiffness_scale: None,
        };
        let (model, mut state_in, control) =
            build_single_world_model(Vec3::ZERO, vec![left_plate, right_plate], vec![arch]);
        let mut state_out = state_in.clone();
        let contacts = ContactsBuffer::new();

        let cfg = VbdCableConfig {
            substeps: 4,
            vbd_iters: 30,
            chebyshev_rho: 0.7,
            self_collision: false,
            enforce_ground: false,
            enable_twist: false,
            attach_k: 5.0e5,
            ..Default::default()
        };
        let mut solver = VbdUnifiedSolverRs::new(cfg);

        // Phase 1: held at neutral arched rest chord under zero gravity -> zero preload & zero drift.
        for _ in 0..50 {
            let stats = solver
                .step(&model, &state_in, &mut state_out, &control, &contacts, 0.002)
                .expect("neutral arch step");
            assert!(stats.converged);
            std::mem::swap(&mut state_in, &mut state_out);
        }
        let max_drift = state_in
            .cable_pos
            .iter()
            .zip(verts.iter())
            .map(|(a, b)| (*a - *b).norm())
            .fold(0.0_f64, f64::max);
        assert!(
            max_drift < 1e-9,
            "pre-curved arch drifted at neutral rest chord: max_drift={max_drift:.3e} m"
        );
        let wrenches_neutral = solver.last_attachment_wrenches();
        assert_eq!(wrenches_neutral.len(), 2);
        assert!(
            wrenches_neutral[0].lin().norm() < 1e-6 && wrenches_neutral[1].lin().norm() < 1e-6,
            "unexpected preload wrenches at neutral rest chord: {:?}",
            wrenches_neutral
        );

        // Phase 2: smoothly compress the arch inward by 1 cm per plate and settle.
        let delta_end = 0.01_f64;
        let ramp_steps = 40usize;
        for step_idx in 1..=ramp_steps {
            let frac = (step_idx as f64) / (ramp_steps as f64);
            let x_end = half_span - delta_end * frac;
            state_in.body_pose[0].pos = Vec3::new(-x_end, 0.0, 0.0);
            state_in.body_pose[1].pos = Vec3::new(x_end, 0.0, 0.0);
            let stats = solver
                .step(&model, &state_in, &mut state_out, &control, &contacts, 0.002)
                .expect("compress ramp step");
            assert!(stats.converged);
            std::mem::swap(&mut state_in, &mut state_out);
        }
        for _ in 0..250 {
            let stats = solver
                .step(&model, &state_in, &mut state_out, &control, &contacts, 0.002)
                .expect("compress hold step");
            assert!(stats.converged);
            std::mem::swap(&mut state_in, &mut state_out);
        }

        let wrenches = solver.last_attachment_wrenches();
        let f_left_x = wrenches[0].lin().0[0];
        let f_right_x = wrenches[1].lin().0[0];
        let f_outward = 0.5 * (f_right_x - f_left_x);
        assert!(
            f_left_x < -1e-2 && f_right_x > 1e-2 && f_outward > 1e-2,
            "compressed arch must push plates apart outward: f_left_x={f_left_x:.6} N, f_right_x={f_right_x:.6} N"
        );
        assert!(
            (f_left_x + f_right_x).abs() < 0.1 * (f_right_x - f_left_x),
            "plate reaction forces not balanced: f_left_x={f_left_x:.6} N, f_right_x={f_right_x:.6} N"
        );
        assert!(
            state_in.cable_pos[n_seg / 2].0[2] > rise,
            "compressed arch apex should bow higher than initial rise {rise}: got {}",
            state_in.cable_pos[n_seg / 2].0[2]
        );
    }

    #[test]
    fn test_vbd_cable_spline_pipe_interior_containment() {
        use fg_sdf::{
            CrossSection, FunnelConfig, RadiusProfile, SdfField, SplineKind, SplineTubeSdf,
            TubeWallMode, MAT_ACRYLIC_WALL,
        };

        let pipe = Arc::new(SplineTubeSdf::new(
            vec![
                Vec3::new(-0.30, 0.0, 0.20),
                Vec3::new(-0.10, 0.02, 0.20),
                Vec3::new(0.10, -0.02, 0.20),
                Vec3::new(0.30, 0.0, 0.20),
            ],
            SplineKind::CubicBSpline,
            RadiusProfile::Constant(0.06),
            CrossSection::Circular,
            TubeWallMode::InteriorCavity,
            FunnelConfig::NONE,
            MAT_ACRYLIC_WALL,
            64,
        ));

        let n_seg = 8usize;
        let verts: Vec<Vec3> = (0..=n_seg)
            .map(|i| Vec3::new(-0.20 + 0.40 * (i as f64) / (n_seg as f64), 0.0, 0.20))
            .collect();
        for (i, p) in verts.iter().enumerate() {
            assert!(
                pipe.query(*p).phi > 0.02,
                "initial vertex {i} not safely inside lumen: phi={}",
                pipe.query(*p).phi
            );
        }

        let cable = NewtonCableSpec {
            world_id: 0,
            name: "pipe_cable".to_string(),
            vertices: verts,
            radius: 0.005,
            density: 1200.0,
            youngs_modulus: 2.0e7,
            shear_modulus: 8.0e6,
            damping: 8.0,
            pinned_vertices: Vec::new(),
            body_attachments: Vec::new(),
            rest_curvature: false,
            bending_stiffness_scale: None,
        };
        let (model, mut state_in, control) =
            build_single_world_model(Vec3::new(0.0, 0.0, -9.81), Vec::new(), vec![cable]);
        let mut state_out = state_in.clone();
        let contacts = ContactsBuffer::new();

        let cfg = VbdCableConfig {
            substeps: 8,
            vbd_iters: 25,
            chebyshev_rho: 0.7,
            contact_k: 2.0e4,
            contact_c: 40.0,
            contact_mu: 0.3,
            self_collision: false,
            enforce_ground: false,
            enable_twist: false,
            ..Default::default()
        };
        let mut solver = VbdUnifiedSolverRs::new(cfg);
        solver.set_terrain_sdf(Some(pipe.clone()));

        let mut min_phi = f64::INFINITY;
        for _ in 0..150 {
            let stats = solver
                .step(&model, &state_in, &mut state_out, &control, &contacts, 0.002)
                .expect("pipe containment step");
            assert!(stats.converged);
            std::mem::swap(&mut state_in, &mut state_out);
            for (i, p) in state_in.cable_pos.iter().enumerate() {
                let phi = pipe.query(*p).phi;
                if phi < min_phi {
                    min_phi = phi;
                }
                assert!(
                    phi >= -0.005,
                    "cable vertex {i} escaped spline pipe lumen: pos={:?}, phi={phi:.6}",
                    p
                );
            }
        }
        assert!(
            state_in.cable_pos.iter().all(|p| p.0[2] < 0.18),
            "free cable should drop under gravity onto the bottom lumen wall"
        );
        assert!(
            min_phi >= -0.005,
            "minimum lumen phi violated containment threshold: min_phi={min_phi:.6}"
        );
    }
}
