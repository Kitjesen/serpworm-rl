//! Zero-Python Rust NVRTC + CUDA Graph Execution Engines for FlexGraph Waves 8, 13A, and 16.
//!
//! Reuses [`crate::nvrtc_driver`] directly with standalone NVRTC `.cu` kernels (`sm_120`-safe,
//! zero `nvcc`, zero Python/`ctypes` dispatch overhead, and strict IEEE FP32/FP64 arithmetic):
//! - [`RustCudaPipeline`]: Reusable cached `CudaModule` + `CudaFunction` map + `CudaStream` +
//!   optional `CudaGraphExec` wrapper for arbitrary multi-kernel sequences.
//! - [`RustCcdGpu`]: Wave 8 batched GPU Continuous Collision Detection / TOI (`wave_ccd_toi.cu`).
//! - [`RustDeformableTerrainGpu`]: Wave 16 Bekker-Wong / Janosi-Hanamoto deformable heightfield
//!   with 8-pass checkerboard avalanche slumping (`wave_terramech.cu`) + CUDA Graph replay.
//! - [`RustVbdTetGpu`]: Wave 13A shared-memory fused Stable Neo-Hookean Tet FEM VBD + Chebyshev
//!   acceleration (`wave_vbd_mega.cu`) + CUDA Graph replay.
//! - [`RustCosseratRodGpu`]: Wave 13A shared-memory fused Cosserat elastic rod XPBD
//!   (`wave_cosserat_mega.cu`) + CUDA Graph replay.

use crate::nvrtc_driver::{
    CudaDeviceBuf, CudaEvent, CudaFunction, CudaGraphExec, CudaModule, CudaStream,
    NvrtcCudaRuntime,
};
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};

pub const WAVE_CCD_TOI_SRC: &str = include_str!("../kernels/wave_ccd_toi.cu");
pub const WAVE_TERRAMECH_SRC: &str = include_str!("../kernels/wave_terramech.cu");
pub const WAVE_VBD_MEGA_SRC: &str = include_str!("../kernels/wave_vbd_mega.cu");
pub const WAVE_COSSERAT_MEGA_SRC: &str = include_str!("../kernels/wave_cosserat_mega.cu");

const BLOCK_THREADS: u32 = 256;
const MAX_MEGA_SMEM_BYTES: usize = 46_080;

#[inline]
fn grid_1d(n: usize) -> [u32; 3] {
    [((n.max(1)) as u32).div_ceil(BLOCK_THREADS), 1, 1]
}

#[inline]
fn checked_align8(bytes: usize) -> Result<usize, String> {
    bytes
        .checked_add(7)
        .map(|b| b & !7)
        .ok_or_else(|| "shared memory size overflow".to_string())
}

#[inline]
fn ensure_finite(val: f64, name: &str) -> Result<(), String> {
    if val.is_finite() {
        Ok(())
    } else {
        Err(format!("non-finite parameter '{name}': {val}"))
    }
}

#[inline]
fn ensure_nonzero_ptr(ptr: u64, name: &str) -> Result<(), String> {
    if ptr != 0 {
        Ok(())
    } else {
        Err(format!("required device pointer '{name}' is null"))
    }
}

fn validate_terramech_params(p: &FgTerramechGpuStepParams, need_contact: bool) -> Result<(), String> {
    if p.batch < 0 {
        return Err(format!("terramech batch must be >= 0, got {}", p.batch));
    }
    if p.m_contacts < 0 {
        return Err(format!(
            "terramech m_contacts must be >= 0, got {}",
            p.m_contacts
        ));
    }
    if p.avalanche_iters < 0 {
        return Err(format!(
            "terramech avalanche_iters must be >= 0, got {}",
            p.avalanche_iters
        ));
    }
    if p.nx < 2 || p.ny < 2 {
        return Err(format!(
            "terramech grid dims must be >= 2x2, got {}x{}",
            p.nx, p.ny
        ));
    }
    for (name, val) in [
        ("x0", p.x0),
        ("x1", p.x1),
        ("y0", p.y0),
        ("y1", p.y1),
        ("dx", p.dx),
        ("dy", p.dy),
        ("dt", p.dt),
        ("r_scalar", p.r_scalar),
        ("w_scalar", p.w_scalar),
        ("k_c", p.k_c),
        ("k_phi", p.k_phi),
        ("n_exp", p.n_exp),
        ("k_unload", p.k_unload),
        ("k_slip_sink", p.k_slip_sink),
        ("cohesion_pa", p.cohesion_pa),
        ("tan_phi", p.tan_phi),
        ("k_shear_m", p.k_shear_m),
        ("mu_fwd", p.mu_fwd),
        ("mu_rev", p.mu_rev),
        ("mu_lat", p.mu_lat),
        ("k_bulldoze", p.k_bulldoze),
        ("damping_ns_m3", p.damping_ns_m3),
        ("rim_fraction", p.rim_fraction),
        ("rho_soil", p.rho_soil),
        ("gravity", p.gravity),
        ("rankine_kp", p.rankine_kp),
        ("max_rut_depth", p.max_rut_depth),
        ("j_decay_hz", p.j_decay_hz),
        ("v_stick", p.v_stick),
        ("slump_rate", p.slump_rate),
    ] {
        ensure_finite(val, name)?;
    }
    if p.dx <= 0.0 || p.dy <= 0.0 {
        return Err(format!(
            "terramech cell spacing must be > 0, got dx={}, dy={}",
            p.dx, p.dy
        ));
    }
    if p.x1 <= p.x0 || p.y1 <= p.y0 {
        return Err(format!(
            "terramech domain span must be positive, got x=[{}, {}], y=[{}, {}]",
            p.x0, p.x1, p.y0, p.y1
        ));
    }
    if p.dt < 0.0 {
        return Err(format!("terramech dt must be >= 0, got {}", p.dt));
    }
    ensure_nonzero_ptr(p.base_h, "base_h")?;
    ensure_nonzero_ptr(p.rut_grid, "rut_grid")?;
    ensure_nonzero_ptr(p.rim_grid, "rim_grid")?;
    if need_contact && p.m_contacts > 0 {
        ensure_nonzero_ptr(p.pos_w, "pos_w")?;
        ensure_nonzero_ptr(p.vel_w, "vel_w")?;
        ensure_nonzero_ptr(p.slip_j, "slip_j")?;
        ensure_nonzero_ptr(p.out_force, "out_force")?;
        ensure_nonzero_ptr(p.out_normal, "out_normal")?;
        ensure_nonzero_ptr(p.out_pen, "out_pen")?;
        ensure_nonzero_ptr(p.out_sink, "out_sink")?;
        ensure_nonzero_ptr(p.out_fn, "out_fn")?;
        ensure_nonzero_ptr(p.out_tau, "out_tau")?;
        ensure_nonzero_ptr(p.out_active, "out_active")?;
        if p.has_r_arr != 0 {
            ensure_nonzero_ptr(p.r_arr, "r_arr")?;
        }
        if p.has_w_arr != 0 {
            ensure_nonzero_ptr(p.w_arr, "w_arr")?;
        }
        if p.has_mu_arr != 0 {
            ensure_nonzero_ptr(p.mu_arr, "mu_arr")?;
        }
        if p.has_fwd != 0 {
            ensure_nonzero_ptr(p.fwd_w, "fwd_w")?;
        }
    }
    Ok(())
}

fn validate_vbd_params(p: &FgVbdTetGpuStepParams, need_color_offsets: bool) -> Result<(), String> {
    if p.batch < 0 || p.n_verts < 0 || p.n_colors < 0 || p.n_sub < 0 || p.vbd_iters < 0 {
        return Err(format!(
            "VBD counts must be >= 0 (batch={}, n_verts={}, n_colors={}, n_sub={}, vbd_iters={})",
            p.batch, p.n_verts, p.n_colors, p.n_sub, p.vbd_iters
        ));
    }
    for (name, val) in [
        ("dt_sub", p.dt_sub),
        ("gx", p.gx),
        ("gy", p.gy),
        ("gz", p.gz),
        ("rayleigh_alpha", p.rayleigh_alpha),
        ("max_speed", p.max_speed),
        ("mu", p.mu),
        ("lam_snh", p.lam_snh),
        ("alpha_snh", p.alpha_snh),
        ("kelvin_beta", p.kelvin_beta),
        ("sdf_k", p.sdf_k),
        ("sdf_c", p.sdf_c),
        ("sdf_mu", p.sdf_mu),
        ("vertex_radius", p.vertex_radius),
        ("vbd_cheb_rho", p.vbd_cheb_rho),
    ] {
        ensure_finite(val, name)?;
    }
    if p.dt_sub <= 0.0 {
        return Err(format!("VBD dt_sub must be > 0, got {}", p.dt_sub));
    }
    if !(0.0..1.0).contains(&p.vbd_cheb_rho) {
        return Err(format!(
            "VBD vbd_cheb_rho must lie in [0, 1), got {}",
            p.vbd_cheb_rho
        ));
    }
    if p.n_colors > 0 {
        if need_color_offsets {
            ensure_nonzero_ptr(p.v_color_offsets, "v_color_offsets")?;
        }
        ensure_nonzero_ptr(p.v_color_ids, "v_color_ids")?;
    }
    ensure_nonzero_ptr(p.v2t_ptr, "v2t_ptr")?;
    ensure_nonzero_ptr(p.v2t_tet, "v2t_tet")?;
    ensure_nonzero_ptr(p.v2t_loc, "v2t_loc")?;
    ensure_nonzero_ptr(p.tets, "tets")?;
    ensure_nonzero_ptr(p.bm, "bm")?;
    ensure_nonzero_ptr(p.v0, "v0")?;
    ensure_nonzero_ptr(p.m_v, "m_v")?;
    ensure_nonzero_ptr(p.x_prev_glb, "x_prev_glb")?;
    ensure_nonzero_ptr(p.x_tilde_glb, "x_tilde_glb")?;
    ensure_nonzero_ptr(p.x, "x")?;
    ensure_nonzero_ptr(p.v, "v")?;
    if p.has_pins != 0 {
        ensure_nonzero_ptr(p.pin_mask, "pin_mask")?;
        ensure_nonzero_ptr(p.pin_pos, "pin_pos")?;
    }
    if p.has_ext_f != 0 {
        ensure_nonzero_ptr(p.ext_f, "ext_f")?;
    }
    Ok(())
}

fn validate_cosserat_params(p: &FgCosseratRodGpuStepParams) -> Result<(), String> {
    if p.batch < 0 || p.n_nodes < 0 || p.n_elems < 0 || p.n_joints < 0 || p.n_sub < 0 || p.xpbd_iters < 0 {
        return Err(format!(
            "Cosserat counts must be >= 0 (batch={}, n_nodes={}, n_elems={}, n_joints={}, n_sub={}, xpbd_iters={})",
            p.batch, p.n_nodes, p.n_elems, p.n_joints, p.n_sub, p.xpbd_iters
        ));
    }
    if p.n_nodes >= 2 && (p.n_elems < 1 || p.n_elems >= p.n_nodes) {
        return Err(format!(
            "Cosserat n_elems={} must satisfy 1 <= n_elems < n_nodes={}",
            p.n_elems, p.n_nodes
        ));
    }
    if p.n_elems >= 1 && p.n_joints >= p.n_elems {
        return Err(format!(
            "Cosserat n_joints={} must satisfy 0 <= n_joints < n_elems={}",
            p.n_joints, p.n_elems
        ));
    }
    for (name, val) in [
        ("dt_sub", p.dt_sub),
        ("gx", p.gx),
        ("gy", p.gy),
        ("gz", p.gz),
        ("rayleigh_alpha", p.rayleigh_alpha),
        ("ang_damping", p.ang_damping),
        ("max_speed", p.max_speed),
        ("max_ang_speed", p.max_ang_speed),
        ("ea", p.ea),
        ("ga", p.ga),
        ("strain_damping", p.strain_damping),
        ("ei_x", p.ei_x),
        ("ei_y", p.ei_y),
        ("gj_t", p.gj_t),
        ("bend_damping", p.bend_damping),
        ("xpbd_omega", p.xpbd_omega),
        ("radius", p.radius),
        ("sdf_mu", p.sdf_mu),
    ] {
        ensure_finite(val, name)?;
    }
    if p.dt_sub <= 0.0 {
        return Err(format!("Cosserat dt_sub must be > 0, got {}", p.dt_sub));
    }
    ensure_nonzero_ptr(p.rest_len, "rest_len")?;
    ensure_nonzero_ptr(p.inv_m_node, "inv_m_node")?;
    ensure_nonzero_ptr(p.inv_i_elem, "inv_i_elem")?;
    ensure_nonzero_ptr(p.x, "x")?;
    ensure_nonzero_ptr(p.v, "v")?;
    ensure_nonzero_ptr(p.u, "u")?;
    ensure_nonzero_ptr(p.w, "w")?;
    if p.n_joints > 0 {
        ensure_nonzero_ptr(p.rest_phi, "rest_phi")?;
    }
    if p.has_node_pins != 0 {
        ensure_nonzero_ptr(p.node_pin_mask, "node_pin_mask")?;
        ensure_nonzero_ptr(p.node_pin_pos, "node_pin_pos")?;
    }
    if p.has_elem_pins != 0 {
        ensure_nonzero_ptr(p.elem_pin_mask, "elem_pin_mask")?;
        ensure_nonzero_ptr(p.elem_pin_quat, "elem_pin_quat")?;
    }
    if p.has_ext_f != 0 {
        ensure_nonzero_ptr(p.ext_f, "ext_f")?;
    }
    if p.has_ext_tau != 0 {
        ensure_nonzero_ptr(p.ext_tau, "ext_tau")?;
    }
    Ok(())
}

#[inline]
fn fp64_flag(is_fp64: bool) -> &'static str {
    if is_fp64 {
        "-DFG_USE_FP64=1"
    } else {
        "-DFG_USE_FP64=0"
    }
}

/// Scalar argument slot supporting FP32 or FP64 kernel ABI without heap allocation.
#[derive(Copy, Clone)]
enum ScalarArg {
    F32(f32),
    F64(f64),
}

impl ScalarArg {
    #[inline]
    fn from_f64(val: f64, is_fp64: bool) -> Self {
        if is_fp64 {
            Self::F64(val)
        } else {
            Self::F32(val as f32)
        }
    }

    #[inline]
    fn as_mut_ptr(&mut self) -> *mut c_void {
        match self {
            Self::F32(v) => (v as *mut f32).cast::<c_void>(),
            Self::F64(v) => (v as *mut f64).cast::<c_void>(),
        }
    }
}

struct StreamHandoff<'a> {
    rt: &'a NvrtcCudaRuntime,
    engine_stream: &'a CudaStream,
    ev_in: &'a CudaEvent,
    ev_out: &'a CudaEvent,
    caller_stream: *mut c_void,
}

impl<'a> StreamHandoff<'a> {
    unsafe fn begin(
        rt: &'a NvrtcCudaRuntime,
        engine_stream: &'a CudaStream,
        ev_in: &'a CudaEvent,
        ev_out: &'a CudaEvent,
        caller_stream: *mut c_void,
    ) -> Result<Self, String> {
        rt.record_event(ev_in, caller_stream)?;
        rt.stream_wait_event(engine_stream.raw(), ev_in)?;
        Ok(Self {
            rt,
            engine_stream,
            ev_in,
            ev_out,
            caller_stream,
        })
    }

    unsafe fn finish(self) -> Result<(), String> {
        let _ = self.ev_in;
        self.rt.record_event(self.ev_out, self.engine_stream.raw())?;
        self.rt.stream_wait_event(self.caller_stream, self.ev_out)?;
        Ok(())
    }
}

// ============================================================================
// Runtime-Tagged SDF Buffer Builder (matches wave_ccd_toi/vbd/cosserat `.cu`)
// ============================================================================

/// Flat runtime-tagged SDF world descriptor matching `sdf_world_query` in `wave_*.cu`.
#[derive(Clone, Debug, Default)]
pub struct SdfWorldBuf {
    n_prims: usize,
    data: Vec<f64>,
}

impl SdfWorldBuf {
    pub fn new() -> Self {
        Self {
            n_prims: 0,
            data: vec![0.0],
        }
    }

    fn bump(&mut self) {
        self.n_prims += 1;
        self.data[0] = self.n_prims as f64;
    }

    pub fn push_heightfield(
        &mut self,
        mat_id: i32,
        slope_x: f64,
        slope_y: f64,
        wave_amp: f64,
        wave_kx: f64,
        wave_ky: f64,
        z_offset: f64,
    ) -> &mut Self {
        self.bump();
        self.data.extend_from_slice(&[
            1.0,
            mat_id as f64,
            slope_x,
            slope_y,
            wave_amp,
            wave_kx,
            wave_ky,
            z_offset,
        ]);
        self
    }

    pub fn push_box(&mut self, mat_id: i32, center: [f64; 3], half_ext: [f64; 3]) -> &mut Self {
        self.bump();
        self.data.extend_from_slice(&[
            2.0,
            mat_id as f64,
            center[0],
            center[1],
            center[2],
            half_ext[0],
            half_ext[1],
            half_ext[2],
        ]);
        self
    }

    pub fn push_sphere(
        &mut self,
        mat_id: i32,
        center: [f64; 3],
        radius: f64,
        interior: bool,
    ) -> &mut Self {
        self.bump();
        self.data.extend_from_slice(&[
            3.0,
            mat_id as f64,
            center[0],
            center[1],
            center[2],
            radius,
            if interior { 1.0 } else { 0.0 },
            0.0,
        ]);
        self
    }

    pub fn push_capsule(&mut self, mat_id: i32, a: [f64; 3], b: [f64; 3], radius: f64) -> &mut Self {
        let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let ab_len2 = (ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]).max(1.0e-24);
        let seg_len = ab_len2.sqrt();
        let inv = 1.0 / seg_len;
        self.bump();
        self.data.extend_from_slice(&[
            4.0,
            mat_id as f64,
            a[0],
            a[1],
            a[2],
            ab[0],
            ab[1],
            ab[2],
            ab_len2,
            seg_len,
            ab[0] * inv,
            ab[1] * inv,
            ab[2] * inv,
            radius,
        ]);
        self
    }

    pub fn push_cylinder(
        &mut self,
        mat_id: i32,
        center: [f64; 3],
        axis: [f64; 3],
        radius: f64,
        half_height: f64,
    ) -> &mut Self {
        let n = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        let inv = if n > 1.0e-15 { 1.0 / n } else { 1.0 };
        let ax = if n > 1.0e-15 {
            [axis[0] * inv, axis[1] * inv, axis[2] * inv]
        } else {
            [0.0, 0.0, 1.0]
        };
        self.bump();
        self.data.extend_from_slice(&[
            5.0,
            mat_id as f64,
            center[0],
            center[1],
            center[2],
            ax[0],
            ax[1],
            ax[2],
            radius,
            half_height,
        ]);
        self
    }

    pub fn push_plane(&mut self, mat_id: i32, normal: [f64; 3], offset: f64) -> &mut Self {
        self.bump();
        self.data.extend_from_slice(&[
            6.0,
            mat_id as f64,
            normal[0],
            normal[1],
            normal[2],
            offset,
        ]);
        self
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n_prims == 0
    }

    #[inline]
    pub fn num_prims(&self) -> usize {
        self.n_prims
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Validate header count, primitive tags, record stride bounds, finiteness, and geometry dimensions.
    pub fn validate(&self) -> Result<(), String> {
        if self.data.is_empty() {
            return Err("SdfWorldBuf is empty (missing header)".into());
        }
        let header = self.data[0];
        if !header.is_finite() || header < 0.0 || header.fract() != 0.0 {
            return Err(format!("SdfWorldBuf invalid header count: {header}"));
        }
        let declared = header as usize;
        if declared != self.n_prims {
            return Err(format!(
                "SdfWorldBuf header count {declared} mismatches internal n_prims {}",
                self.n_prims
            ));
        }
        let mut off = 1usize;
        for k in 0..declared {
            if off + 2 > self.data.len() {
                return Err(format!(
                    "SdfWorldBuf truncated before primitive {k} header (off={off}, len={})",
                    self.data.len()
                ));
            }
            let tag_f = self.data[off];
            if !tag_f.is_finite() || tag_f.fract() != 0.0 {
                return Err(format!("SdfWorldBuf primitive {k} has invalid tag {tag_f}"));
            }
            let tag = tag_f as i32;
            let rec_len = match tag {
                1 => 8usize,
                2 => 8usize,
                3 => 8usize,
                4 => 14usize,
                5 => 10usize,
                6 => 6usize,
                other => {
                    return Err(format!(
                        "SdfWorldBuf primitive {k} has unknown tag {other}"
                    ));
                }
            };
            if off + rec_len > self.data.len() {
                return Err(format!(
                    "SdfWorldBuf truncated inside primitive {k} (tag={tag}, need={}, len={})",
                    off + rec_len,
                    self.data.len()
                ));
            }
            let rec = &self.data[off..off + rec_len];
            if let Some((idx, &bad)) = rec.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return Err(format!(
                    "SdfWorldBuf primitive {k} (tag={tag}) has non-finite field[{idx}]={bad}"
                ));
            }
            match tag {
                2 => {
                    if rec[5] < 0.0 || rec[6] < 0.0 || rec[7] < 0.0 {
                        return Err(format!(
                            "SdfWorldBuf box {k} has negative half-extent [{}, {}, {}]",
                            rec[5], rec[6], rec[7]
                        ));
                    }
                }
                3 => {
                    if rec[5] < 0.0 {
                        return Err(format!("SdfWorldBuf sphere {k} has negative radius {}", rec[5]));
                    }
                }
                4 => {
                    if rec[8] <= 0.0 || rec[13] < 0.0 {
                        return Err(format!(
                            "SdfWorldBuf capsule {k} invalid ab_len2={} or radius={}",
                            rec[8], rec[13]
                        ));
                    }
                }
                5 => {
                    let ax_n = (rec[5] * rec[5] + rec[6] * rec[6] + rec[7] * rec[7]).sqrt();
                    if ax_n <= 1.0e-12 || rec[8] < 0.0 || rec[9] < 0.0 {
                        return Err(format!(
                            "SdfWorldBuf cylinder {k} invalid axis_norm={ax_n}, radius={}, half_h={}",
                            rec[8], rec[9]
                        ));
                    }
                }
                6 => {
                    let n_len = (rec[2] * rec[2] + rec[3] * rec[3] + rec[4] * rec[4]).sqrt();
                    if n_len <= 1.0e-12 {
                        return Err(format!(
                            "SdfWorldBuf plane {k} has degenerate normal norm {n_len}"
                        ));
                    }
                }
                _ => {}
            }
            off += rec_len;
        }
        if off != self.data.len() {
            return Err(format!(
                "SdfWorldBuf trailing bytes after {declared} primitives (off={off}, len={})",
                self.data.len()
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn as_f64_slice(&self) -> &[f64] {
        &self.data
    }

    #[inline]
    pub fn to_f32_vec(&self) -> Vec<f32> {
        self.data.iter().map(|&v| v as f32).collect()
    }

    /// Validate buffer integrity and convert to FP32, rejecting overflow to infinity.
    pub fn try_to_f32_vec(&self) -> Result<Vec<f32>, String> {
        self.validate()?;
        let mut out = Vec::with_capacity(self.data.len());
        for (i, &v) in self.data.iter().enumerate() {
            let f = v as f32;
            if !f.is_finite() {
                return Err(format!("SdfWorldBuf field[{i}]={v} overflows FP32"));
            }
            out.push(f);
        }
        Ok(out)
    }
}

// ============================================================================
// Reusable Zero-Python Multi-Kernel CUDA Graph Pipeline
// ============================================================================

/// Reusable NVRTC module/function/stream/graph cache for arbitrary multi-kernel GPU sequences.
pub struct RustCudaPipeline {
    rt: NvrtcCudaRuntime,
    _module: CudaModule,
    functions: HashMap<String, CudaFunction>,
    stream: CudaStream,
    ev_in: CudaEvent,
    ev_out: CudaEvent,
    cached_graph: Option<CudaGraphExec>,
    cached_key: Option<u64>,
}

impl RustCudaPipeline {
    pub fn compile(
        source: &str,
        name: &str,
        kernel_names: &[&str],
        extra_flags: &[&str],
        device_ordinal: i32,
        extra_search_dirs: &[PathBuf],
    ) -> Result<Self, String> {
        let rt = NvrtcCudaRuntime::init(device_ordinal, extra_search_dirs)?;
        let art = rt.compile_cached(source, name, None, extra_flags, None, true)?;
        let module = rt.load_module(&art.binary)?;
        let mut functions = HashMap::with_capacity(kernel_names.len());
        for &kn in kernel_names {
            let f = module.get_function(kn)?;
            functions.insert(kn.to_string(), f);
        }
        let stream = rt.create_stream()?;
        let ev_in = rt.create_event()?;
        let ev_out = rt.create_event()?;
        Ok(Self {
            rt,
            _module: module,
            functions,
            stream,
            ev_in,
            ev_out,
            cached_graph: None,
            cached_key: None,
        })
    }

    #[inline]
    pub fn runtime(&self) -> &NvrtcCudaRuntime {
        &self.rt
    }

    #[inline]
    pub fn stream(&self) -> &CudaStream {
        &self.stream
    }

    #[inline]
    pub fn function(&self, name: &str) -> Result<CudaFunction, String> {
        self.functions
            .get(name)
            .copied()
            .ok_or_else(|| format!("kernel '{name}' not registered in RustCudaPipeline"))
    }

    #[inline]
    pub fn has_graph(&self) -> bool {
        self.cached_graph.is_some()
    }

    #[inline]
    pub fn cached_graph_key(&self) -> Option<u64> {
        self.cached_key
    }

    #[inline]
    pub fn invalidate_graph(&mut self) {
        self.cached_graph = None;
        self.cached_key = None;
    }

    #[inline]
    pub fn synchronize(&self) -> Result<(), String> {
        self.rt.synchronize()
    }

    /// Launch a cached kernel on the pipeline's engine stream (used inside graph capture).
    ///
    /// # Safety
    /// Caller must ensure `params` match the target CUDA kernel ABI and remain valid during launch.
    pub unsafe fn launch_on_engine_stream(
        &self,
        fn_name: &str,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem_bytes: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        let func = self.function(fn_name)?;
        self.rt
            .launch_kernel(func, grid, block, shared_mem_bytes, self.stream.raw(), params)
    }

    /// Launch a cached kernel synchronized via event handoff against `caller_stream`.
    ///
    /// # Safety
    /// Caller must ensure `params` match the target CUDA kernel ABI and `caller_stream` is valid.
    pub unsafe fn launch(
        &self,
        fn_name: &str,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem_bytes: u32,
        params: &mut [*mut c_void],
        caller_stream: *mut c_void,
    ) -> Result<(), String> {
        let func = self.function(fn_name)?;
        let handoff = StreamHandoff::begin(
            &self.rt,
            &self.stream,
            &self.ev_in,
            &self.ev_out,
            caller_stream,
        )?;
        self.rt
            .launch_kernel(func, grid, block, shared_mem_bytes, self.stream.raw(), params)?;
        handoff.finish()
    }

    /// Capture an arbitrary sequence of operations enqueued on the pipeline's stream into a graph.
    ///
    /// # Safety
    /// Closure `f` may only enqueue graph-capturable operations on the provided `CudaStream`.
    pub unsafe fn capture_graph<F>(&mut self, key: u64, f: F) -> Result<(), String>
    where
        F: FnOnce(&NvrtcCudaRuntime, &CudaStream) -> Result<(), String>,
    {
        self.cached_graph = None;
        self.cached_key = None;
        let rt = &self.rt;
        let stream = &self.stream;
        let graph = rt.capture_graph(stream, || f(rt, stream))?;
        self.cached_graph = Some(graph);
        self.cached_key = Some(key);
        Ok(())
    }

    /// Replay the cached executable graph on `caller_stream` via zero-sync event handoff.
    ///
    /// # Safety
    /// All device buffers referenced by the captured graph must remain valid and allocated.
    pub unsafe fn replay_graph(&self, caller_stream: *mut c_void) -> Result<(), String> {
        self.replay_graph_many(1, caller_stream)
    }

    /// Replay the cached executable graph `n_replays` times on `caller_stream`.
    ///
    /// # Safety
    /// All device buffers referenced by the captured graph must remain valid and allocated.
    pub unsafe fn replay_graph_many(
        &self,
        n_replays: usize,
        caller_stream: *mut c_void,
    ) -> Result<(), String> {
        if n_replays == 0 {
            return Ok(());
        }
        let graph = self
            .cached_graph
            .as_ref()
            .ok_or_else(|| "no CUDA graph captured in RustCudaPipeline".to_string())?;
        let handoff = StreamHandoff::begin(
            &self.rt,
            &self.stream,
            &self.ev_in,
            &self.ev_out,
            caller_stream,
        )?;
        for _ in 0..n_replays {
            self.rt.launch_graph(graph, self.stream.raw())?;
        }
        handoff.finish()
    }
}

// ============================================================================
// 1. Wave 8: RustCcdGpu (`wave_ccd_toi.cu`)
// ============================================================================

/// Zero-Python NVRTC GPU Continuous Collision Detection / TOI engine (`wave_ccd_toi.cu`).
pub struct RustCcdGpu {
    rt: NvrtcCudaRuntime,
    _module: CudaModule,
    fn_sphere_pair: CudaFunction,
    fn_sphere_plane: CudaFunction,
    fn_sphere_box: CudaFunction,
    fn_capsule_plane: CudaFunction,
    fn_capsule_sphere: CudaFunction,
    fn_capsule_box: CudaFunction,
    fn_sphere_mesh: CudaFunction,
    fn_sphere_sdf: CudaFunction,
    stream: CudaStream,
    ev_in: CudaEvent,
    ev_out: CudaEvent,
    is_fp64: bool,
}

impl RustCcdGpu {
    pub fn new(
        is_fp64: bool,
        device_ordinal: i32,
        extra_search_dirs: &[PathBuf],
    ) -> Result<Self, String> {
        let rt = NvrtcCudaRuntime::init(device_ordinal, extra_search_dirs)?;
        let flags = [fp64_flag(is_fp64)];
        let name = if is_fp64 {
            "fg_wave_ccd_toi_fp64"
        } else {
            "fg_wave_ccd_toi_fp32"
        };
        let art = rt.compile_cached(WAVE_CCD_TOI_SRC, name, None, &flags, None, true)?;
        let module = rt.load_module(&art.binary)?;
        Ok(Self {
            fn_sphere_pair: module.get_function("ccd_sphere_pair_kernel")?,
            fn_sphere_plane: module.get_function("ccd_sphere_plane_kernel")?,
            fn_sphere_box: module.get_function("ccd_sphere_box_kernel")?,
            fn_capsule_plane: module.get_function("ccd_capsule_plane_kernel")?,
            fn_capsule_sphere: module.get_function("ccd_capsule_sphere_kernel")?,
            fn_capsule_box: module.get_function("ccd_capsule_box_kernel")?,
            fn_sphere_mesh: module.get_function("ccd_sphere_mesh_kernel")?,
            fn_sphere_sdf: module.get_function("ccd_sphere_sdf_kernel")?,
            stream: rt.create_stream()?,
            ev_in: rt.create_event()?,
            ev_out: rt.create_event()?,
            rt,
            _module: module,
            is_fp64,
        })
    }

    #[inline]
    pub fn runtime(&self) -> &NvrtcCudaRuntime {
        &self.rt
    }

    #[inline]
    pub fn is_fp64(&self) -> bool {
        self.is_fp64
    }

    /// Launch batched closed-form swept sphere-vs-sphere TOI query.
    ///
    /// # Safety
    /// Device pointers must remain valid on `caller_stream` (`ra_buf`/`rb_buf` may be 0).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_sphere_pair(
        &self,
        n: i32,
        a0: u64,
        a1: u64,
        ra_buf: u64,
        ra_scalar: f64,
        b0: u64,
        b1: u64,
        rb_buf: u64,
        rb_scalar: f64,
        out_hit: u64,
        out_toi: u64,
        out_pt: u64,
        out_n: u64,
        caller_stream: *mut c_void,
    ) -> Result<(), String> {
        if n < 0 {
            return Err(format!("launch_sphere_pair: n must be >= 0, got {n}"));
        }
        if n == 0 {
            return Ok(());
        }
        ensure_finite(ra_scalar, "ra_scalar")?;
        ensure_finite(rb_scalar, "rb_scalar")?;
        ensure_nonzero_ptr(a0, "a0")?;
        ensure_nonzero_ptr(a1, "a1")?;
        ensure_nonzero_ptr(b0, "b0")?;
        ensure_nonzero_ptr(b1, "b1")?;
        ensure_nonzero_ptr(out_hit, "out_hit")?;
        ensure_nonzero_ptr(out_toi, "out_toi")?;
        ensure_nonzero_ptr(out_pt, "out_pt")?;
        ensure_nonzero_ptr(out_n, "out_n")?;
        let is64 = self.is_fp64;
        let mut n_i = n;
        let mut p_a0 = a0;
        let mut p_a1 = a1;
        let mut p_ra = ra_buf;
        let mut s_ra = ScalarArg::from_f64(ra_scalar, is64);
        let mut p_b0 = b0;
        let mut p_b1 = b1;
        let mut p_rb = rb_buf;
        let mut s_rb = ScalarArg::from_f64(rb_scalar, is64);
        let mut p_hit = out_hit;
        let mut p_toi = out_toi;
        let mut p_pt = out_pt;
        let mut p_n = out_n;
        let mut args: [*mut c_void; 13] = [
            (&mut n_i as *mut i32).cast(),
            (&mut p_a0 as *mut u64).cast(),
            (&mut p_a1 as *mut u64).cast(),
            (&mut p_ra as *mut u64).cast(),
            s_ra.as_mut_ptr(),
            (&mut p_b0 as *mut u64).cast(),
            (&mut p_b1 as *mut u64).cast(),
            (&mut p_rb as *mut u64).cast(),
            s_rb.as_mut_ptr(),
            (&mut p_hit as *mut u64).cast(),
            (&mut p_toi as *mut u64).cast(),
            (&mut p_pt as *mut u64).cast(),
            (&mut p_n as *mut u64).cast(),
        ];
        let handoff = StreamHandoff::begin(
            &self.rt,
            &self.stream,
            &self.ev_in,
            &self.ev_out,
            caller_stream,
        )?;
        self.rt.launch_kernel(
            self.fn_sphere_pair,
            grid_1d(n as usize),
            [BLOCK_THREADS, 1, 1],
            0,
            self.stream.raw(),
            &mut args,
        )?;
        handoff.finish()
    }

    /// Launch batched closed-form swept sphere-vs-plane TOI query.
    ///
    /// # Safety
    /// Device pointers must remain valid on `caller_stream` (`r_buf` may be 0).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_sphere_plane(
        &self,
        n: i32,
        a0: u64,
        a1: u64,
        r_buf: u64,
        r_scalar: f64,
        plane_normal: [f64; 3],
        plane_offset: f64,
        out_hit: u64,
        out_toi: u64,
        out_pt: u64,
        out_n: u64,
        caller_stream: *mut c_void,
    ) -> Result<(), String> {
        if n < 0 {
            return Err(format!("launch_sphere_plane: n must be >= 0, got {n}"));
        }
        if n == 0 {
            return Ok(());
        }
        ensure_finite(r_scalar, "r_scalar")?;
        ensure_finite(plane_normal[0], "plane_normal[0]")?;
        ensure_finite(plane_normal[1], "plane_normal[1]")?;
        ensure_finite(plane_normal[2], "plane_normal[2]")?;
        ensure_finite(plane_offset, "plane_offset")?;
        ensure_nonzero_ptr(a0, "a0")?;
        ensure_nonzero_ptr(a1, "a1")?;
        ensure_nonzero_ptr(out_hit, "out_hit")?;
        ensure_nonzero_ptr(out_toi, "out_toi")?;
        ensure_nonzero_ptr(out_pt, "out_pt")?;
        ensure_nonzero_ptr(out_n, "out_n")?;
        let is64 = self.is_fp64;
        let mut n_i = n;
        let mut p_a0 = a0;
        let mut p_a1 = a1;
        let mut p_r = r_buf;
        let mut s_r = ScalarArg::from_f64(r_scalar, is64);
        let mut s_nx = ScalarArg::from_f64(plane_normal[0], is64);
        let mut s_ny = ScalarArg::from_f64(plane_normal[1], is64);
        let mut s_nz = ScalarArg::from_f64(plane_normal[2], is64);
        let mut s_d = ScalarArg::from_f64(plane_offset, is64);
        let mut p_hit = out_hit;
        let mut p_toi = out_toi;
        let mut p_pt = out_pt;
        let mut p_n = out_n;
        let mut args: [*mut c_void; 13] = [
            (&mut n_i as *mut i32).cast(),
            (&mut p_a0 as *mut u64).cast(),
            (&mut p_a1 as *mut u64).cast(),
            (&mut p_r as *mut u64).cast(),
            s_r.as_mut_ptr(),
            s_nx.as_mut_ptr(),
            s_ny.as_mut_ptr(),
            s_nz.as_mut_ptr(),
            s_d.as_mut_ptr(),
            (&mut p_hit as *mut u64).cast(),
            (&mut p_toi as *mut u64).cast(),
            (&mut p_pt as *mut u64).cast(),
            (&mut p_n as *mut u64).cast(),
        ];
        let handoff = StreamHandoff::begin(
            &self.rt,
            &self.stream,
            &self.ev_in,
            &self.ev_out,
            caller_stream,
        )?;
        self.rt.launch_kernel(
            self.fn_sphere_plane,
            grid_1d(n as usize),
            [BLOCK_THREADS, 1, 1],
            0,
            self.stream.raw(),
            &mut args,
        )?;
        handoff.finish()
    }

    /// Launch batched swept sphere-vs-rotating-OBB TOI query.
    ///
    /// # Safety
    /// Device pointers must remain valid on `caller_stream` (`r_buf`/`h_buf` may be 0).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_sphere_box(
        &self,
        n: i32,
        max_steps: i32,
        q_wxyz: i32,
        s0: u64,
        s1: u64,
        r_buf: u64,
        r_scalar: f64,
        bx0: u64,
        bq0: u64,
        bx1: u64,
        bq1: u64,
        h_buf: u64,
        h_scalar: [f64; 3],
        out_hit: u64,
        out_toi: u64,
        out_pt: u64,
        out_n: u64,
        caller_stream: *mut c_void,
    ) -> Result<(), String> {
        if n < 0 {
            return Err(format!("launch_sphere_box: n must be >= 0, got {n}"));
        }
        if n == 0 {
            return Ok(());
        }
        ensure_finite(r_scalar, "r_scalar")?;
        ensure_finite(h_scalar[0], "h_scalar[0]")?;
        ensure_finite(h_scalar[1], "h_scalar[1]")?;
        ensure_finite(h_scalar[2], "h_scalar[2]")?;
        ensure_nonzero_ptr(s0, "s0")?;
        ensure_nonzero_ptr(s1, "s1")?;
        ensure_nonzero_ptr(bx0, "bx0")?;
        ensure_nonzero_ptr(bq0, "bq0")?;
        ensure_nonzero_ptr(bx1, "bx1")?;
        ensure_nonzero_ptr(bq1, "bq1")?;
        ensure_nonzero_ptr(out_hit, "out_hit")?;
        ensure_nonzero_ptr(out_toi, "out_toi")?;
        ensure_nonzero_ptr(out_pt, "out_pt")?;
        ensure_nonzero_ptr(out_n, "out_n")?;
        let is64 = self.is_fp64;
        let mut n_i = n;
        let mut ms = max_steps;
        let mut qw = q_wxyz;
        let mut p_s0 = s0;
        let mut p_s1 = s1;
        let mut p_r = r_buf;
        let mut s_r = ScalarArg::from_f64(r_scalar, is64);
        let mut p_bx0 = bx0;
        let mut p_bq0 = bq0;
        let mut p_bx1 = bx1;
        let mut p_bq1 = bq1;
        let mut p_h = h_buf;
        let mut s_hx = ScalarArg::from_f64(h_scalar[0], is64);
        let mut s_hy = ScalarArg::from_f64(h_scalar[1], is64);
        let mut s_hz = ScalarArg::from_f64(h_scalar[2], is64);
        let mut p_hit = out_hit;
        let mut p_toi = out_toi;
        let mut p_pt = out_pt;
        let mut p_n = out_n;
        let mut args: [*mut c_void; 19] = [
            (&mut n_i as *mut i32).cast(),
            (&mut ms as *mut i32).cast(),
            (&mut qw as *mut i32).cast(),
            (&mut p_s0 as *mut u64).cast(),
            (&mut p_s1 as *mut u64).cast(),
            (&mut p_r as *mut u64).cast(),
            s_r.as_mut_ptr(),
            (&mut p_bx0 as *mut u64).cast(),
            (&mut p_bq0 as *mut u64).cast(),
            (&mut p_bx1 as *mut u64).cast(),
            (&mut p_bq1 as *mut u64).cast(),
            (&mut p_h as *mut u64).cast(),
            s_hx.as_mut_ptr(),
            s_hy.as_mut_ptr(),
            s_hz.as_mut_ptr(),
            (&mut p_hit as *mut u64).cast(),
            (&mut p_toi as *mut u64).cast(),
            (&mut p_pt as *mut u64).cast(),
            (&mut p_n as *mut u64).cast(),
        ];
        let handoff = StreamHandoff::begin(
            &self.rt,
            &self.stream,
            &self.ev_in,
            &self.ev_out,
            caller_stream,
        )?;
        self.rt.launch_kernel(
            self.fn_sphere_box,
            grid_1d(n as usize),
            [BLOCK_THREADS, 1, 1],
            0,
            self.stream.raw(),
            &mut args,
        )?;
        handoff.finish()
    }

    /// Launch batched closed-form swept capsule-vs-plane TOI query.
    ///
    /// # Safety
    /// Device pointers must remain valid on `caller_stream` (`r_buf` may be 0).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_capsule_plane(
        &self,
        n: i32,
        a0: u64,
        b0: u64,
        a1: u64,
        b1: u64,
        r_buf: u64,
        r_scalar: f64,
        plane_normal: [f64; 3],
        plane_offset: f64,
        out_hit: u64,
        out_toi: u64,
        out_pt: u64,
        out_n: u64,
        caller_stream: *mut c_void,
    ) -> Result<(), String> {
        if n < 0 {
            return Err(format!("launch_capsule_plane: n must be >= 0, got {n}"));
        }
        if n == 0 {
            return Ok(());
        }
        ensure_finite(r_scalar, "r_scalar")?;
        ensure_finite(plane_normal[0], "plane_normal[0]")?;
        ensure_finite(plane_normal[1], "plane_normal[1]")?;
        ensure_finite(plane_normal[2], "plane_normal[2]")?;
        ensure_finite(plane_offset, "plane_offset")?;
        ensure_nonzero_ptr(a0, "a0")?;
        ensure_nonzero_ptr(b0, "b0")?;
        ensure_nonzero_ptr(a1, "a1")?;
        ensure_nonzero_ptr(b1, "b1")?;
        ensure_nonzero_ptr(out_hit, "out_hit")?;
        ensure_nonzero_ptr(out_toi, "out_toi")?;
        ensure_nonzero_ptr(out_pt, "out_pt")?;
        ensure_nonzero_ptr(out_n, "out_n")?;
        let is64 = self.is_fp64;
        let mut n_i = n;
        let mut p_a0 = a0;
        let mut p_b0 = b0;
        let mut p_a1 = a1;
        let mut p_b1 = b1;
        let mut p_r = r_buf;
        let mut s_r = ScalarArg::from_f64(r_scalar, is64);
        let mut s_nx = ScalarArg::from_f64(plane_normal[0], is64);
        let mut s_ny = ScalarArg::from_f64(plane_normal[1], is64);
        let mut s_nz = ScalarArg::from_f64(plane_normal[2], is64);
        let mut s_d = ScalarArg::from_f64(plane_offset, is64);
        let mut p_hit = out_hit;
        let mut p_toi = out_toi;
        let mut p_pt = out_pt;
        let mut p_n = out_n;
        let mut args: [*mut c_void; 15] = [
            (&mut n_i as *mut i32).cast(),
            (&mut p_a0 as *mut u64).cast(),
            (&mut p_b0 as *mut u64).cast(),
            (&mut p_a1 as *mut u64).cast(),
            (&mut p_b1 as *mut u64).cast(),
            (&mut p_r as *mut u64).cast(),
            s_r.as_mut_ptr(),
            s_nx.as_mut_ptr(),
            s_ny.as_mut_ptr(),
            s_nz.as_mut_ptr(),
            s_d.as_mut_ptr(),
            (&mut p_hit as *mut u64).cast(),
            (&mut p_toi as *mut u64).cast(),
            (&mut p_pt as *mut u64).cast(),
            (&mut p_n as *mut u64).cast(),
        ];
        let handoff = StreamHandoff::begin(
            &self.rt,
            &self.stream,
            &self.ev_in,
            &self.ev_out,
            caller_stream,
        )?;
        self.rt.launch_kernel(
            self.fn_capsule_plane,
            grid_1d(n as usize),
            [BLOCK_THREADS, 1, 1],
            0,
            self.stream.raw(),
            &mut args,
        )?;
        handoff.finish()
    }

    /// Launch batched swept capsule-vs-moving-sphere TOI query.
    ///
    /// # Safety
    /// Device pointers must remain valid on `caller_stream` (`rcap_buf`/`rsph_buf` may be 0).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_capsule_sphere(
        &self,
        n: i32,
        max_steps: i32,
        a0: u64,
        b0: u64,
        a1: u64,
        b1: u64,
        rcap_buf: u64,
        rcap_scalar: f64,
        s0: u64,
        s1: u64,
        rsph_buf: u64,
        rsph_scalar: f64,
        out_hit: u64,
        out_toi: u64,
        out_pt: u64,
        out_n: u64,
        caller_stream: *mut c_void,
    ) -> Result<(), String> {
        if n < 0 {
            return Err(format!("launch_capsule_sphere: n must be >= 0, got {n}"));
        }
        if n == 0 {
            return Ok(());
        }
        ensure_finite(rcap_scalar, "rcap_scalar")?;
        ensure_finite(rsph_scalar, "rsph_scalar")?;
        ensure_nonzero_ptr(a0, "a0")?;
        ensure_nonzero_ptr(b0, "b0")?;
        ensure_nonzero_ptr(a1, "a1")?;
        ensure_nonzero_ptr(b1, "b1")?;
        ensure_nonzero_ptr(s0, "s0")?;
        ensure_nonzero_ptr(s1, "s1")?;
        ensure_nonzero_ptr(out_hit, "out_hit")?;
        ensure_nonzero_ptr(out_toi, "out_toi")?;
        ensure_nonzero_ptr(out_pt, "out_pt")?;
        ensure_nonzero_ptr(out_n, "out_n")?;
        let is64 = self.is_fp64;
        let mut n_i = n;
        let mut ms = max_steps;
        let mut p_a0 = a0;
        let mut p_b0 = b0;
        let mut p_a1 = a1;
        let mut p_b1 = b1;
        let mut p_rc = rcap_buf;
        let mut s_rc = ScalarArg::from_f64(rcap_scalar, is64);
        let mut p_s0 = s0;
        let mut p_s1 = s1;
        let mut p_rs = rsph_buf;
        let mut s_rs = ScalarArg::from_f64(rsph_scalar, is64);
        let mut p_hit = out_hit;
        let mut p_toi = out_toi;
        let mut p_pt = out_pt;
        let mut p_n = out_n;
        let mut args: [*mut c_void; 16] = [
            (&mut n_i as *mut i32).cast(),
            (&mut ms as *mut i32).cast(),
            (&mut p_a0 as *mut u64).cast(),
            (&mut p_b0 as *mut u64).cast(),
            (&mut p_a1 as *mut u64).cast(),
            (&mut p_b1 as *mut u64).cast(),
            (&mut p_rc as *mut u64).cast(),
            s_rc.as_mut_ptr(),
            (&mut p_s0 as *mut u64).cast(),
            (&mut p_s1 as *mut u64).cast(),
            (&mut p_rs as *mut u64).cast(),
            s_rs.as_mut_ptr(),
            (&mut p_hit as *mut u64).cast(),
            (&mut p_toi as *mut u64).cast(),
            (&mut p_pt as *mut u64).cast(),
            (&mut p_n as *mut u64).cast(),
        ];
        let handoff = StreamHandoff::begin(
            &self.rt,
            &self.stream,
            &self.ev_in,
            &self.ev_out,
            caller_stream,
        )?;
        self.rt.launch_kernel(
            self.fn_capsule_sphere,
            grid_1d(n as usize),
            [BLOCK_THREADS, 1, 1],
            0,
            self.stream.raw(),
            &mut args,
        )?;
        handoff.finish()
    }

    /// Launch batched swept capsule-vs-rotating-OBB TOI query.
    ///
    /// # Safety
    /// Device pointers must remain valid on `caller_stream` (`r_buf`/`h_buf` may be 0).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_capsule_box(
        &self,
        n: i32,
        max_steps: i32,
        q_wxyz: i32,
        a0: u64,
        b0: u64,
        a1: u64,
        b1: u64,
        r_buf: u64,
        r_scalar: f64,
        bx0: u64,
        bq0: u64,
        bx1: u64,
        bq1: u64,
        h_buf: u64,
        h_scalar: [f64; 3],
        out_hit: u64,
        out_toi: u64,
        out_pt: u64,
        out_n: u64,
        caller_stream: *mut c_void,
    ) -> Result<(), String> {
        if n < 0 {
            return Err(format!("launch_capsule_box: n must be >= 0, got {n}"));
        }
        if n == 0 {
            return Ok(());
        }
        ensure_finite(r_scalar, "r_scalar")?;
        ensure_finite(h_scalar[0], "h_scalar[0]")?;
        ensure_finite(h_scalar[1], "h_scalar[1]")?;
        ensure_finite(h_scalar[2], "h_scalar[2]")?;
        ensure_nonzero_ptr(a0, "a0")?;
        ensure_nonzero_ptr(b0, "b0")?;
        ensure_nonzero_ptr(a1, "a1")?;
        ensure_nonzero_ptr(b1, "b1")?;
        ensure_nonzero_ptr(bx0, "bx0")?;
        ensure_nonzero_ptr(bq0, "bq0")?;
        ensure_nonzero_ptr(bx1, "bx1")?;
        ensure_nonzero_ptr(bq1, "bq1")?;
        ensure_nonzero_ptr(out_hit, "out_hit")?;
        ensure_nonzero_ptr(out_toi, "out_toi")?;
        ensure_nonzero_ptr(out_pt, "out_pt")?;
        ensure_nonzero_ptr(out_n, "out_n")?;
        let is64 = self.is_fp64;
        let mut n_i = n;
        let mut ms = max_steps;
        let mut qw = q_wxyz;
        let mut p_a0 = a0;
        let mut p_b0 = b0;
        let mut p_a1 = a1;
        let mut p_b1 = b1;
        let mut p_r = r_buf;
        let mut s_r = ScalarArg::from_f64(r_scalar, is64);
        let mut p_bx0 = bx0;
        let mut p_bq0 = bq0;
        let mut p_bx1 = bx1;
        let mut p_bq1 = bq1;
        let mut p_h = h_buf;
        let mut s_hx = ScalarArg::from_f64(h_scalar[0], is64);
        let mut s_hy = ScalarArg::from_f64(h_scalar[1], is64);
        let mut s_hz = ScalarArg::from_f64(h_scalar[2], is64);
        let mut p_hit = out_hit;
        let mut p_toi = out_toi;
        let mut p_pt = out_pt;
        let mut p_n = out_n;
        let mut args: [*mut c_void; 21] = [
            (&mut n_i as *mut i32).cast(),
            (&mut ms as *mut i32).cast(),
            (&mut qw as *mut i32).cast(),
            (&mut p_a0 as *mut u64).cast(),
            (&mut p_b0 as *mut u64).cast(),
            (&mut p_a1 as *mut u64).cast(),
            (&mut p_b1 as *mut u64).cast(),
            (&mut p_r as *mut u64).cast(),
            s_r.as_mut_ptr(),
            (&mut p_bx0 as *mut u64).cast(),
            (&mut p_bq0 as *mut u64).cast(),
            (&mut p_bx1 as *mut u64).cast(),
            (&mut p_bq1 as *mut u64).cast(),
            (&mut p_h as *mut u64).cast(),
            s_hx.as_mut_ptr(),
            s_hy.as_mut_ptr(),
            s_hz.as_mut_ptr(),
            (&mut p_hit as *mut u64).cast(),
            (&mut p_toi as *mut u64).cast(),
            (&mut p_pt as *mut u64).cast(),
            (&mut p_n as *mut u64).cast(),
        ];
        let handoff = StreamHandoff::begin(
            &self.rt,
            &self.stream,
            &self.ev_in,
            &self.ev_out,
            caller_stream,
        )?;
        self.rt.launch_kernel(
            self.fn_capsule_box,
            grid_1d(n as usize),
            [BLOCK_THREADS, 1, 1],
            0,
            self.stream.raw(),
            &mut args,
        )?;
        handoff.finish()
    }

    /// Launch batched swept sphere-vs-BVH-triangle-mesh TOI query.
    ///
    /// # Safety
    /// Device pointers must remain valid on `caller_stream`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_sphere_mesh(
        &self,
        n: i32,
        x0: u64,
        x1: u64,
        r_buf: u64,
        r_scalar: f64,
        bvh_nodes: u64,
        bvh_tris: u64,
        out_hit: u64,
        out_toi: u64,
        out_pt: u64,
        out_n: u64,
        caller_stream: *mut c_void,
    ) -> Result<(), String> {
        if n < 0 {
            return Err(format!("launch_sphere_mesh: n must be >= 0, got {n}"));
        }
        if n == 0 {
            return Ok(());
        }
        ensure_finite(r_scalar, "r_scalar")?;
        ensure_nonzero_ptr(x0, "x0")?;
        ensure_nonzero_ptr(x1, "x1")?;
        ensure_nonzero_ptr(bvh_nodes, "bvh_nodes")?;
        ensure_nonzero_ptr(bvh_tris, "bvh_tris")?;
        ensure_nonzero_ptr(out_hit, "out_hit")?;
        ensure_nonzero_ptr(out_toi, "out_toi")?;
        ensure_nonzero_ptr(out_pt, "out_pt")?;
        ensure_nonzero_ptr(out_n, "out_n")?;
        let is64 = self.is_fp64;
        let mut n_i = n;
        let mut p_x0 = x0;
        let mut p_x1 = x1;
        let mut p_r = r_buf;
        let mut s_r = ScalarArg::from_f64(r_scalar, is64);
        let mut p_nodes = bvh_nodes;
        let mut p_tris = bvh_tris;
        let mut p_hit = out_hit;
        let mut p_toi = out_toi;
        let mut p_pt = out_pt;
        let mut p_n = out_n;
        let mut args: [*mut c_void; 11] = [
            (&mut n_i as *mut i32).cast(),
            (&mut p_x0 as *mut u64).cast(),
            (&mut p_x1 as *mut u64).cast(),
            (&mut p_r as *mut u64).cast(),
            s_r.as_mut_ptr(),
            (&mut p_nodes as *mut u64).cast(),
            (&mut p_tris as *mut u64).cast(),
            (&mut p_hit as *mut u64).cast(),
            (&mut p_toi as *mut u64).cast(),
            (&mut p_pt as *mut u64).cast(),
            (&mut p_n as *mut u64).cast(),
        ];
        let handoff = StreamHandoff::begin(
            &self.rt,
            &self.stream,
            &self.ev_in,
            &self.ev_out,
            caller_stream,
        )?;
        self.rt.launch_kernel(
            self.fn_sphere_mesh,
            grid_1d(n as usize),
            [BLOCK_THREADS, 1, 1],
            0,
            self.stream.raw(),
            &mut args,
        )?;
        handoff.finish()
    }

    /// Launch batched swept sphere-vs-runtime-tagged-SDF TOI query.
    ///
    /// # Safety
    /// Device pointers must remain valid on `caller_stream` (`r_buf`/`sdf_buf` may be 0).
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_sphere_sdf(
        &self,
        n: i32,
        max_steps: i32,
        step_scale: f64,
        x0: u64,
        x1: u64,
        r_buf: u64,
        r_scalar: f64,
        sdf_buf: u64,
        out_hit: u64,
        out_toi: u64,
        out_pt: u64,
        out_n: u64,
        caller_stream: *mut c_void,
    ) -> Result<(), String> {
        if n < 0 {
            return Err(format!("launch_sphere_sdf: n must be >= 0, got {n}"));
        }
        if n == 0 {
            return Ok(());
        }
        ensure_finite(step_scale, "step_scale")?;
        ensure_finite(r_scalar, "r_scalar")?;
        ensure_nonzero_ptr(x0, "x0")?;
        ensure_nonzero_ptr(x1, "x1")?;
        ensure_nonzero_ptr(out_hit, "out_hit")?;
        ensure_nonzero_ptr(out_toi, "out_toi")?;
        ensure_nonzero_ptr(out_pt, "out_pt")?;
        ensure_nonzero_ptr(out_n, "out_n")?;
        let is64 = self.is_fp64;
        let mut n_i = n;
        let mut ms = max_steps;
        let mut s_sc = ScalarArg::from_f64(step_scale, is64);
        let mut p_x0 = x0;
        let mut p_x1 = x1;
        let mut p_r = r_buf;
        let mut s_r = ScalarArg::from_f64(r_scalar, is64);
        let mut p_sdf = sdf_buf;
        let mut p_hit = out_hit;
        let mut p_toi = out_toi;
        let mut p_pt = out_pt;
        let mut p_n = out_n;
        let mut args: [*mut c_void; 12] = [
            (&mut n_i as *mut i32).cast(),
            (&mut ms as *mut i32).cast(),
            s_sc.as_mut_ptr(),
            (&mut p_x0 as *mut u64).cast(),
            (&mut p_x1 as *mut u64).cast(),
            (&mut p_r as *mut u64).cast(),
            s_r.as_mut_ptr(),
            (&mut p_sdf as *mut u64).cast(),
            (&mut p_hit as *mut u64).cast(),
            (&mut p_toi as *mut u64).cast(),
            (&mut p_pt as *mut u64).cast(),
            (&mut p_n as *mut u64).cast(),
        ];
        let handoff = StreamHandoff::begin(
            &self.rt,
            &self.stream,
            &self.ev_in,
            &self.ev_out,
            caller_stream,
        )?;
        self.rt.launch_kernel(
            self.fn_sphere_sdf,
            grid_1d(n as usize),
            [BLOCK_THREADS, 1, 1],
            0,
            self.stream.raw(),
            &mut args,
        )?;
        handoff.finish()
    }
}

// ============================================================================
// 2. Wave 16: RustDeformableTerrainGpu (`wave_terramech.cu`)
// ============================================================================

/// C-ABI parameter block for [`RustDeformableTerrainGpu::step_many`].
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FgTerramechGpuStepParams {
    pub batch: i32,
    pub m_contacts: i32,
    pub nx: i32,
    pub ny: i32,
    pub base_batched: i32,
    pub update_terrain: i32,
    pub has_r_arr: i32,
    pub r_batched: i32,
    pub has_w_arr: i32,
    pub w_batched: i32,
    pub has_mu_arr: i32,
    pub mu_batched: i32,
    pub has_fwd: i32,
    pub erodible_base: i32,
    pub avalanche_iters: i32,
    pub _pad: i32,

    pub x0: f64,
    pub x1: f64,
    pub y0: f64,
    pub y1: f64,
    pub dx: f64,
    pub dy: f64,
    pub dt: f64,
    pub r_scalar: f64,
    pub w_scalar: f64,
    pub k_c: f64,
    pub k_phi: f64,
    pub n_exp: f64,
    pub k_unload: f64,
    pub k_slip_sink: f64,
    pub cohesion_pa: f64,
    pub tan_phi: f64,
    pub k_shear_m: f64,
    pub mu_fwd: f64,
    pub mu_rev: f64,
    pub mu_lat: f64,
    pub k_bulldoze: f64,
    pub damping_ns_m3: f64,
    pub rim_fraction: f64,
    pub rho_soil: f64,
    pub gravity: f64,
    pub rankine_kp: f64,
    pub max_rut_depth: f64,
    pub j_decay_hz: f64,
    pub v_stick: f64,
    pub slump_rate: f64,

    // Device pointers (0 = nullptr)
    pub base_h: u64,
    pub pos_w: u64,
    pub vel_w: u64,
    pub fwd_w: u64,
    pub r_arr: u64,
    pub w_arr: u64,
    pub mu_arr: u64,
    pub rut_grid: u64,
    pub rim_grid: u64,
    pub slip_j: u64,
    pub out_force: u64,
    pub out_normal: u64,
    pub out_pen: u64,
    pub out_sink: u64,
    pub out_fn: u64,
    pub out_tau: u64,
    pub out_active: u64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct TerramechGraphKey {
    ints: [i32; 15],
    bits: [u64; 30],
    ptrs: [u64; 18],
}

impl TerramechGraphKey {
    fn from_params(p: &FgTerramechGpuStepParams, rut_targets_ptr: u64) -> Self {
        Self {
            ints: [
                p.batch,
                p.m_contacts,
                p.nx,
                p.ny,
                p.base_batched,
                p.update_terrain,
                p.has_r_arr,
                p.r_batched,
                p.has_w_arr,
                p.w_batched,
                p.has_mu_arr,
                p.mu_batched,
                p.has_fwd,
                p.erodible_base,
                p.avalanche_iters,
            ],
            bits: [
                p.x0.to_bits(),
                p.x1.to_bits(),
                p.y0.to_bits(),
                p.y1.to_bits(),
                p.dx.to_bits(),
                p.dy.to_bits(),
                p.dt.to_bits(),
                p.r_scalar.to_bits(),
                p.w_scalar.to_bits(),
                p.k_c.to_bits(),
                p.k_phi.to_bits(),
                p.n_exp.to_bits(),
                p.k_unload.to_bits(),
                p.k_slip_sink.to_bits(),
                p.cohesion_pa.to_bits(),
                p.tan_phi.to_bits(),
                p.k_shear_m.to_bits(),
                p.mu_fwd.to_bits(),
                p.mu_rev.to_bits(),
                p.mu_lat.to_bits(),
                p.k_bulldoze.to_bits(),
                p.damping_ns_m3.to_bits(),
                p.rim_fraction.to_bits(),
                p.rho_soil.to_bits(),
                p.gravity.to_bits(),
                p.rankine_kp.to_bits(),
                p.max_rut_depth.to_bits(),
                p.j_decay_hz.to_bits(),
                p.v_stick.to_bits(),
                p.slump_rate.to_bits(),
            ],
            ptrs: [
                p.base_h,
                p.pos_w,
                p.vel_w,
                p.fwd_w,
                p.r_arr,
                p.w_arr,
                p.mu_arr,
                p.rut_grid,
                p.rim_grid,
                p.slip_j,
                p.out_force,
                p.out_normal,
                p.out_pen,
                p.out_sink,
                p.out_fn,
                p.out_tau,
                p.out_active,
                rut_targets_ptr,
            ],
        }
    }
}

/// Zero-Python NVRTC CUDA-Graph deformable terramechanics heightfield engine (`wave_terramech.cu`).
pub struct RustDeformableTerrainGpu {
    rt: NvrtcCudaRuntime,
    _module: CudaModule,
    fn_contact: CudaFunction,
    fn_update_terrain: CudaFunction,
    fn_avalanche: CudaFunction,
    stream: CudaStream,
    ev_in: CudaEvent,
    ev_out: CudaEvent,
    is_fp64: bool,
    d_rut_targets: Option<(usize, CudaDeviceBuf)>,
    avalanche_parity: AtomicU32,
    cached_key: Option<TerramechGraphKey>,
    cached_graph_fwd: Option<CudaGraphExec>,
    cached_graph_rev: Option<CudaGraphExec>,
}

impl RustDeformableTerrainGpu {
    pub fn new(
        is_fp64: bool,
        device_ordinal: i32,
        extra_search_dirs: &[PathBuf],
    ) -> Result<Self, String> {
        let rt = NvrtcCudaRuntime::init(device_ordinal, extra_search_dirs)?;
        let flags = [fp64_flag(is_fp64)];
        let name = if is_fp64 {
            "fg_wave_terramech_fp64"
        } else {
            "fg_wave_terramech_fp32"
        };
        let art = rt.compile_cached(WAVE_TERRAMECH_SRC, name, None, &flags, None, true)?;
        let module = rt.load_module(&art.binary)?;
        Ok(Self {
            fn_contact: module.get_function("terramech_contact_kernel")?,
            fn_update_terrain: module.get_function("terramech_update_terrain_kernel")?,
            fn_avalanche: module.get_function("terramech_avalanche_kernel")?,
            stream: rt.create_stream()?,
            ev_in: rt.create_event()?,
            ev_out: rt.create_event()?,
            rt,
            _module: module,
            is_fp64,
            d_rut_targets: None,
            avalanche_parity: AtomicU32::new(0),
            cached_key: None,
            cached_graph_fwd: None,
            cached_graph_rev: None,
        })
    }

    #[inline]
    pub fn runtime(&self) -> &NvrtcCudaRuntime {
        &self.rt
    }

    #[inline]
    pub fn is_fp64(&self) -> bool {
        self.is_fp64
    }

    #[inline]
    pub fn invalidate_graph(&mut self) {
        self.cached_graph_fwd = None;
        self.cached_graph_rev = None;
        self.cached_key = None;
    }

    fn ensure_rut_targets_buf(&mut self, p: &FgTerramechGpuStepParams) -> Result<u64, String> {
        if p.update_terrain == 0 || p.batch <= 0 || p.m_contacts <= 0 {
            return Ok(0);
        }
        let total = (p.batch as usize)
            .checked_mul(p.m_contacts as usize)
            .ok_or_else(|| "terramech contact buffer count overflow".to_string())?;
        let need_alloc = match &self.d_rut_targets {
            Some((cap, _)) => *cap < total,
            None => true,
        };
        if need_alloc {
            let elem_bytes = if self.is_fp64 {
                std::mem::size_of::<f64>()
            } else {
                std::mem::size_of::<f32>()
            };
            let nbytes = total
                .checked_mul(elem_bytes)
                .ok_or_else(|| "terramech rut_targets byte size overflow".to_string())?;
            let buf = self.rt.alloc_zeros(nbytes)?;
            self.d_rut_targets = Some((total, buf));
            self.invalidate_graph();
        }
        Ok(self.d_rut_targets.as_ref().unwrap().1.device_ptr())
    }

    unsafe fn launch_contact(
        &self,
        p: &FgTerramechGpuStepParams,
        rut_targets_ptr: u64,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let total = (p.batch as usize).saturating_mul(p.m_contacts as usize);
        if total == 0 {
            return Ok(());
        }
        let is64 = self.is_fp64;
        let mut b = p.batch;
        let mut m = p.m_contacts;
        let mut nx = p.nx;
        let mut ny = p.ny;
        let mut bb = p.base_batched;
        let mut ut = p.update_terrain;
        let mut hra = p.has_r_arr;
        let mut rb = p.r_batched;
        let mut hwa = p.has_w_arr;
        let mut wb = p.w_batched;
        let mut hma = p.has_mu_arr;
        let mut mb = p.mu_batched;
        let mut hf = p.has_fwd;

        let mut x0 = ScalarArg::from_f64(p.x0, is64);
        let mut x1 = ScalarArg::from_f64(p.x1, is64);
        let mut y0 = ScalarArg::from_f64(p.y0, is64);
        let mut y1 = ScalarArg::from_f64(p.y1, is64);
        let mut dx = ScalarArg::from_f64(p.dx, is64);
        let mut dy = ScalarArg::from_f64(p.dy, is64);
        let mut dt = ScalarArg::from_f64(p.dt, is64);
        let mut r_sc = ScalarArg::from_f64(p.r_scalar, is64);
        let mut w_sc = ScalarArg::from_f64(p.w_scalar, is64);
        let mut k_c = ScalarArg::from_f64(p.k_c, is64);
        let mut k_phi = ScalarArg::from_f64(p.k_phi, is64);
        let mut n_exp = ScalarArg::from_f64(p.n_exp, is64);
        let mut k_un = ScalarArg::from_f64(p.k_unload, is64);
        let mut k_ss = ScalarArg::from_f64(p.k_slip_sink, is64);
        let mut coh = ScalarArg::from_f64(p.cohesion_pa, is64);
        let mut tphi = ScalarArg::from_f64(p.tan_phi, is64);
        let mut k_sh = ScalarArg::from_f64(p.k_shear_m, is64);
        let mut mf = ScalarArg::from_f64(p.mu_fwd, is64);
        let mut mr = ScalarArg::from_f64(p.mu_rev, is64);
        let mut ml = ScalarArg::from_f64(p.mu_lat, is64);
        let mut k_bul = ScalarArg::from_f64(p.k_bulldoze, is64);
        let mut damp = ScalarArg::from_f64(p.damping_ns_m3, is64);
        let mut rim_f = ScalarArg::from_f64(p.rim_fraction, is64);
        let mut rho = ScalarArg::from_f64(p.rho_soil, is64);
        let mut grav = ScalarArg::from_f64(p.gravity, is64);
        let mut kp = ScalarArg::from_f64(p.rankine_kp, is64);
        let mut mrd = ScalarArg::from_f64(p.max_rut_depth, is64);
        let mut jd = ScalarArg::from_f64(p.j_decay_hz, is64);
        let mut vs = ScalarArg::from_f64(p.v_stick, is64);

        let mut p_base = p.base_h;
        let mut p_pos = p.pos_w;
        let mut p_vel = p.vel_w;
        let mut p_fwd = p.fwd_w;
        let mut p_ra = p.r_arr;
        let mut p_wa = p.w_arr;
        let mut p_ma = p.mu_arr;
        let mut p_rut = p.rut_grid;
        let mut p_rim = p.rim_grid;
        let mut p_j = p.slip_j;
        let mut p_of = p.out_force;
        let mut p_on = p.out_normal;
        let mut p_op = p.out_pen;
        let mut p_os = p.out_sink;
        let mut p_ofn = p.out_fn;
        let mut p_ot = p.out_tau;
        let mut p_oa = p.out_active;
        let mut p_rt = rut_targets_ptr;

        let mut args: [*mut c_void; 60] = [
            (&mut b as *mut i32).cast(),
            (&mut m as *mut i32).cast(),
            (&mut nx as *mut i32).cast(),
            (&mut ny as *mut i32).cast(),
            (&mut bb as *mut i32).cast(),
            (&mut ut as *mut i32).cast(),
            (&mut hra as *mut i32).cast(),
            (&mut rb as *mut i32).cast(),
            (&mut hwa as *mut i32).cast(),
            (&mut wb as *mut i32).cast(),
            (&mut hma as *mut i32).cast(),
            (&mut mb as *mut i32).cast(),
            (&mut hf as *mut i32).cast(),
            x0.as_mut_ptr(),
            x1.as_mut_ptr(),
            y0.as_mut_ptr(),
            y1.as_mut_ptr(),
            dx.as_mut_ptr(),
            dy.as_mut_ptr(),
            dt.as_mut_ptr(),
            r_sc.as_mut_ptr(),
            w_sc.as_mut_ptr(),
            k_c.as_mut_ptr(),
            k_phi.as_mut_ptr(),
            n_exp.as_mut_ptr(),
            k_un.as_mut_ptr(),
            k_ss.as_mut_ptr(),
            coh.as_mut_ptr(),
            tphi.as_mut_ptr(),
            k_sh.as_mut_ptr(),
            mf.as_mut_ptr(),
            mr.as_mut_ptr(),
            ml.as_mut_ptr(),
            k_bul.as_mut_ptr(),
            damp.as_mut_ptr(),
            rim_f.as_mut_ptr(),
            rho.as_mut_ptr(),
            grav.as_mut_ptr(),
            kp.as_mut_ptr(),
            mrd.as_mut_ptr(),
            jd.as_mut_ptr(),
            vs.as_mut_ptr(),
            (&mut p_base as *mut u64).cast(),
            (&mut p_pos as *mut u64).cast(),
            (&mut p_vel as *mut u64).cast(),
            (&mut p_fwd as *mut u64).cast(),
            (&mut p_ra as *mut u64).cast(),
            (&mut p_wa as *mut u64).cast(),
            (&mut p_ma as *mut u64).cast(),
            (&mut p_rut as *mut u64).cast(),
            (&mut p_rim as *mut u64).cast(),
            (&mut p_j as *mut u64).cast(),
            (&mut p_of as *mut u64).cast(),
            (&mut p_on as *mut u64).cast(),
            (&mut p_op as *mut u64).cast(),
            (&mut p_os as *mut u64).cast(),
            (&mut p_ofn as *mut u64).cast(),
            (&mut p_ot as *mut u64).cast(),
            (&mut p_oa as *mut u64).cast(),
            (&mut p_rt as *mut u64).cast(),
        ];
        self.rt.launch_kernel(
            self.fn_contact,
            grid_1d(total),
            [BLOCK_THREADS, 1, 1],
            0,
            stream,
            &mut args,
        )
    }

    unsafe fn launch_update_terrain(
        &self,
        p: &FgTerramechGpuStepParams,
        rut_targets_ptr: u64,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if p.update_terrain == 0 || p.batch <= 0 || p.m_contacts <= 0 || rut_targets_ptr == 0 {
            return Ok(());
        }
        let total = (p.batch as usize).saturating_mul(p.m_contacts as usize);
        let is64 = self.is_fp64;
        let mut b = p.batch;
        let mut m = p.m_contacts;
        let mut nx = p.nx;
        let mut ny = p.ny;
        let mut hra = p.has_r_arr;
        let mut rb = p.r_batched;
        let mut x0 = ScalarArg::from_f64(p.x0, is64);
        let mut x1 = ScalarArg::from_f64(p.x1, is64);
        let mut y0 = ScalarArg::from_f64(p.y0, is64);
        let mut y1 = ScalarArg::from_f64(p.y1, is64);
        let mut dx = ScalarArg::from_f64(p.dx, is64);
        let mut dy = ScalarArg::from_f64(p.dy, is64);
        let mut r_sc = ScalarArg::from_f64(p.r_scalar, is64);
        let mut rim_f = ScalarArg::from_f64(p.rim_fraction, is64);
        let mut p_pos = p.pos_w;
        let mut p_ra = p.r_arr;
        let mut p_rt = rut_targets_ptr;
        let mut p_rut = p.rut_grid;
        let mut p_rim = p.rim_grid;

        let mut args: [*mut c_void; 19] = [
            (&mut b as *mut i32).cast(),
            (&mut m as *mut i32).cast(),
            (&mut nx as *mut i32).cast(),
            (&mut ny as *mut i32).cast(),
            (&mut hra as *mut i32).cast(),
            (&mut rb as *mut i32).cast(),
            x0.as_mut_ptr(),
            x1.as_mut_ptr(),
            y0.as_mut_ptr(),
            y1.as_mut_ptr(),
            dx.as_mut_ptr(),
            dy.as_mut_ptr(),
            r_sc.as_mut_ptr(),
            rim_f.as_mut_ptr(),
            (&mut p_pos as *mut u64).cast(),
            (&mut p_ra as *mut u64).cast(),
            (&mut p_rt as *mut u64).cast(),
            (&mut p_rut as *mut u64).cast(),
            (&mut p_rim as *mut u64).cast(),
        ];
        self.rt.launch_kernel(
            self.fn_update_terrain,
            grid_1d(total),
            [BLOCK_THREADS, 1, 1],
            0,
            stream,
            &mut args,
        )
    }

    unsafe fn launch_avalanche_iters(
        &self,
        p: &FgTerramechGpuStepParams,
        iters: i32,
        start_parity: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if iters <= 0 || p.batch <= 0 || p.nx < 2 || p.ny < 2 {
            return Ok(());
        }
        let is64 = self.is_fp64;
        let d_diag = p.dx.hypot(p.dy);
        let tan_phi_s = p.tan_phi.max(0.0);
        let ny_m1 = (p.ny - 1).max(0);
        let passes: [(i32, i32, i32, f64); 8] = [
            (0, p.nx / 2, p.ny, p.dx * tan_phi_s),
            (1, (p.nx - 1) / 2, p.ny, p.dx * tan_phi_s),
            (2, p.nx, p.ny / 2, p.dy * tan_phi_s),
            (3, p.nx, (p.ny - 1) / 2, p.dy * tan_phi_s),
            (4, p.nx / 2, ny_m1, d_diag * tan_phi_s),
            (5, (p.nx - 1) / 2, ny_m1, d_diag * tan_phi_s),
            (6, p.nx / 2, ny_m1, d_diag * tan_phi_s),
            (7, (p.nx - 1) / 2, ny_m1, d_diag * tan_phi_s),
        ];
        for it in 0..iters {
            let rev = (((start_parity as i32) + it) & 1) != 0;
            for k in 0..8 {
                let (pid, npx, npy, ds_tp) = if rev { passes[7 - k] } else { passes[k] };
                let n_tot = (p.batch as usize)
                    .saturating_mul(npx.max(0) as usize)
                    .saturating_mul(npy.max(0) as usize);
                if n_tot == 0 {
                    continue;
                }
                let mut b = p.batch;
                let mut nx = p.nx;
                let mut ny = p.ny;
                let mut pid_i = pid;
                let mut npx_i = npx;
                let mut npy_i = npy;
                let mut bb = p.base_batched;
                let mut er = p.erodible_base;
                let mut ds = ScalarArg::from_f64(ds_tp, is64);
                let mut sr = ScalarArg::from_f64(p.slump_rate, is64);
                let mut mrd = ScalarArg::from_f64(p.max_rut_depth, is64);
                let mut p_base = p.base_h;
                let mut p_rut = p.rut_grid;
                let mut p_rim = p.rim_grid;
                let mut args: [*mut c_void; 14] = [
                    (&mut b as *mut i32).cast(),
                    (&mut nx as *mut i32).cast(),
                    (&mut ny as *mut i32).cast(),
                    (&mut pid_i as *mut i32).cast(),
                    (&mut npx_i as *mut i32).cast(),
                    (&mut npy_i as *mut i32).cast(),
                    (&mut bb as *mut i32).cast(),
                    (&mut er as *mut i32).cast(),
                    ds.as_mut_ptr(),
                    sr.as_mut_ptr(),
                    mrd.as_mut_ptr(),
                    (&mut p_base as *mut u64).cast(),
                    (&mut p_rut as *mut u64).cast(),
                    (&mut p_rim as *mut u64).cast(),
                ];
                self.rt.launch_kernel(
                    self.fn_avalanche,
                    grid_1d(n_tot),
                    [BLOCK_THREADS, 1, 1],
                    0,
                    stream,
                    &mut args,
                )?;
            }
        }
        Ok(())
    }

    /// Capture (on first call or param/ptr change) and replay `n_steps` via CUDA Graph,
    /// maintaining persistent alternating forward/reverse checkerboard avalanche parity across calls.
    ///
    /// # Safety
    /// All nonzero device pointers in `p` must remain valid and allocated across replays.
    pub unsafe fn step_many(
        &mut self,
        p: &FgTerramechGpuStepParams,
        n_steps: usize,
        caller_stream: *mut c_void,
    ) -> Result<(), String> {
        validate_terramech_params(p, true)?;
        if n_steps == 0 || p.batch == 0 || (p.m_contacts == 0 && p.avalanche_iters == 0) {
            return Ok(());
        }
        let rut_targets_ptr = self.ensure_rut_targets_buf(p)?;
        let key = TerramechGraphKey::from_params(p, rut_targets_ptr);
        if self.cached_key != Some(key) {
            self.invalidate_graph();
            self.cached_key = Some(key);
        }
        let start_parity = self.avalanche_parity.load(Ordering::Relaxed) & 1;
        let odd_av = (p.avalanche_iters & 1) != 0;
        let need_fwd = start_parity == 0 || (odd_av && n_steps >= 2);
        let need_rev = start_parity == 1 || (odd_av && n_steps >= 2);

        if need_fwd && self.cached_graph_fwd.is_none() {
            let graph = self.rt.capture_graph(&self.stream, || {
                self.launch_contact(p, rut_targets_ptr, self.stream.raw())?;
                self.launch_update_terrain(p, rut_targets_ptr, self.stream.raw())?;
                self.launch_avalanche_iters(p, p.avalanche_iters, 0, self.stream.raw())?;
                Ok(())
            })?;
            self.cached_graph_fwd = Some(graph);
        }
        if need_rev && self.cached_graph_rev.is_none() {
            let graph = self.rt.capture_graph(&self.stream, || {
                self.launch_contact(p, rut_targets_ptr, self.stream.raw())?;
                self.launch_update_terrain(p, rut_targets_ptr, self.stream.raw())?;
                self.launch_avalanche_iters(p, p.avalanche_iters, 1, self.stream.raw())?;
                Ok(())
            })?;
            self.cached_graph_rev = Some(graph);
        }
        let handoff = StreamHandoff::begin(
            &self.rt,
            &self.stream,
            &self.ev_in,
            &self.ev_out,
            caller_stream,
        )?;
        let mut parity = start_parity;
        let step_av = p.avalanche_iters.max(0) as u32;
        for _ in 0..n_steps {
            let graph = if parity == 0 {
                self.cached_graph_fwd.as_ref().unwrap()
            } else {
                self.cached_graph_rev.as_ref().unwrap()
            };
            self.rt.launch_graph(graph, self.stream.raw())?;
            parity = (parity + step_av) & 1;
        }
        self.avalanche_parity.store(parity, Ordering::Relaxed);
        handoff.finish()
    }

    /// Execute standalone angle-of-repose avalanche relaxation without contact evaluation,
    /// advancing the persistent checkerboard scan parity across calls.
    ///
    /// # Safety
    /// `p.base_h`, `p.rut_grid`, and `p.rim_grid` must be valid device pointers.
    pub unsafe fn relax_avalanche(
        &self,
        p: &FgTerramechGpuStepParams,
        n_iters: i32,
        caller_stream: *mut c_void,
    ) -> Result<(), String> {
        if n_iters < 0 {
            return Err(format!("relax_avalanche: n_iters must be >= 0, got {n_iters}"));
        }
        validate_terramech_params(p, false)?;
        if n_iters == 0 || p.batch == 0 {
            return Ok(());
        }
        let handoff = StreamHandoff::begin(
            &self.rt,
            &self.stream,
            &self.ev_in,
            &self.ev_out,
            caller_stream,
        )?;
        let start_parity = self.avalanche_parity.load(Ordering::Relaxed) & 1;
        self.launch_avalanche_iters(p, n_iters, start_parity, self.stream.raw())?;
        self.avalanche_parity
            .store((start_parity + (n_iters as u32)) & 1, Ordering::Relaxed);
        handoff.finish()
    }
}

// ============================================================================
// 3. Wave 13A: RustVbdTetGpu (`wave_vbd_mega.cu`)
// ============================================================================

/// C-ABI parameter block for [`RustVbdTetGpu::step_many`].
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FgVbdTetGpuStepParams {
    pub batch: i32,
    pub n_verts: i32,
    pub n_colors: i32,
    pub max_color_count: i32,
    pub n_sub: i32,
    pub vbd_iters: i32,
    pub has_pins: i32,
    pub has_ext_f: i32,
    pub use_cheb: i32,
    pub _pad: i32,

    pub dt_sub: f64,
    pub gx: f64,
    pub gy: f64,
    pub gz: f64,
    pub rayleigh_alpha: f64,
    pub max_speed: f64,
    pub mu: f64,
    pub lam_snh: f64,
    pub alpha_snh: f64,
    pub kelvin_beta: f64,
    pub sdf_k: f64,
    pub sdf_c: f64,
    pub sdf_mu: f64,
    pub vertex_radius: f64,
    /// Chebyshev spectral radius in `[0, 1)`. Always passed to kernel as IEEE `double`.
    pub vbd_cheb_rho: f64,

    // Device pointers (0 = nullptr)
    pub v_color_offsets: u64,
    pub v_color_ids: u64,
    pub v2t_ptr: u64,
    pub v2t_tet: u64,
    pub v2t_loc: u64,
    pub tets: u64,
    pub bm: u64,
    pub v0: u64,
    pub m_v: u64,
    pub pin_mask: u64,
    pub pin_pos: u64,
    pub ext_f: u64,
    pub sdf_buf: u64,
    pub x_prev_glb: u64,
    pub x_tilde_glb: u64,
    pub x_cheb_glb: u64,
    pub x: u64,
    pub v: u64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct VbdGraphKey {
    ints: [i32; 9],
    bits: [u64; 15],
    ptrs: [u64; 18],
    sdf_len: usize,
}

impl VbdGraphKey {
    fn from_params(p: &FgVbdTetGpuStepParams, sdf_len: usize) -> Self {
        Self {
            ints: [
                p.batch,
                p.n_verts,
                p.n_colors,
                p.max_color_count,
                p.n_sub,
                p.vbd_iters,
                p.has_pins,
                p.has_ext_f,
                p.use_cheb,
            ],
            bits: [
                p.dt_sub.to_bits(),
                p.gx.to_bits(),
                p.gy.to_bits(),
                p.gz.to_bits(),
                p.rayleigh_alpha.to_bits(),
                p.max_speed.to_bits(),
                p.mu.to_bits(),
                p.lam_snh.to_bits(),
                p.alpha_snh.to_bits(),
                p.kelvin_beta.to_bits(),
                p.sdf_k.to_bits(),
                p.sdf_c.to_bits(),
                p.sdf_mu.to_bits(),
                p.vertex_radius.to_bits(),
                p.vbd_cheb_rho.to_bits(),
            ],
            ptrs: [
                p.v_color_offsets,
                p.v_color_ids,
                p.v2t_ptr,
                p.v2t_tet,
                p.v2t_loc,
                p.tets,
                p.bm,
                p.v0,
                p.m_v,
                p.pin_mask,
                p.pin_pos,
                p.ext_f,
                p.sdf_buf,
                p.x_prev_glb,
                p.x_tilde_glb,
                p.x_cheb_glb,
                p.x,
                p.v,
            ],
            sdf_len,
        }
    }
}

/// Zero-Python NVRTC CUDA-Graph Stable Neo-Hookean Tet FEM VBD + Chebyshev engine (`wave_vbd_mega.cu`).
pub struct RustVbdTetGpu {
    rt: NvrtcCudaRuntime,
    _module: CudaModule,
    fn_mega: CudaFunction,
    fn_predict: CudaFunction,
    fn_color: CudaFunction,
    fn_cheb: CudaFunction,
    fn_copy: CudaFunction,
    fn_finalize: CudaFunction,
    stream: CudaStream,
    ev_in: CudaEvent,
    ev_out: CudaEvent,
    is_fp64: bool,
    cached_key: Option<VbdGraphKey>,
    cached_graph: Option<CudaGraphExec>,
}

impl RustVbdTetGpu {
    pub fn new(
        is_fp64: bool,
        device_ordinal: i32,
        extra_search_dirs: &[PathBuf],
    ) -> Result<Self, String> {
        let rt = NvrtcCudaRuntime::init(device_ordinal, extra_search_dirs)?;
        let flags = [fp64_flag(is_fp64)];
        let name = if is_fp64 {
            "fg_wave_vbd_mega_fp64"
        } else {
            "fg_wave_vbd_mega_fp32"
        };
        // Strict IEEE: no --use_fast_math for Chebyshev spectral acceleration stability.
        let art = rt.compile_cached(WAVE_VBD_MEGA_SRC, name, None, &flags, None, true)?;
        let module = rt.load_module(&art.binary)?;
        Ok(Self {
            fn_mega: module.get_function("soft_tet_vbd_fused_mega_kernel")?,
            fn_predict: module.get_function("soft_tet_vbd_predict_kernel")?,
            fn_color: module.get_function("soft_tet_vbd_color_kernel")?,
            fn_cheb: module.get_function("soft_tet_vbd_cheb_kernel")?,
            fn_copy: module.get_function("soft_tet_vbd_copy_kernel")?,
            fn_finalize: module.get_function("soft_tet_vbd_finalize_kernel")?,
            stream: rt.create_stream()?,
            ev_in: rt.create_event()?,
            ev_out: rt.create_event()?,
            rt,
            _module: module,
            is_fp64,
            cached_key: None,
            cached_graph: None,
        })
    }

    #[inline]
    pub fn runtime(&self) -> &NvrtcCudaRuntime {
        &self.rt
    }

    #[inline]
    pub fn is_fp64(&self) -> bool {
        self.is_fp64
    }

    #[inline]
    pub fn invalidate_graph(&mut self) {
        self.cached_graph = None;
        self.cached_key = None;
    }

    fn checked_mega_shared_mem_bytes(&self, p: &FgVbdTetGpuStepParams) -> Result<usize, String> {
        let v = p.n_verts.max(0) as usize;
        let r_sz = if self.is_fp64 { 8usize } else { 4usize };
        let v_r = v
            .checked_mul(r_sz)
            .ok_or_else(|| "VBD shared memory size overflow".to_string())?;
        let v3_r = v_r
            .checked_mul(3)
            .ok_or_else(|| "VBD shared memory size overflow".to_string())?;
        let mut smem = 0usize;
        for chunk in [v3_r, v3_r, v3_r, v3_r, v_r] {
            smem = checked_align8(
                smem.checked_add(chunk)
                    .ok_or_else(|| "VBD shared memory size overflow".to_string())?,
            )?;
        }
        if p.use_cheb != 0 {
            for chunk in [v3_r, v3_r] {
                smem = checked_align8(
                    smem.checked_add(chunk)
                        .ok_or_else(|| "VBD shared memory size overflow".to_string())?,
                )?;
            }
        }
        if p.has_pins != 0 {
            smem = checked_align8(
                smem.checked_add(v)
                    .ok_or_else(|| "VBD shared memory size overflow".to_string())?,
            )?;
        }
        Ok(smem)
    }

    /// Compute exact dynamic shared-memory byte budget for `soft_tet_vbd_fused_mega_kernel`.
    pub fn mega_shared_mem_bytes(&self, p: &FgVbdTetGpuStepParams) -> usize {
        self.checked_mega_shared_mem_bytes(p).unwrap_or(usize::MAX)
    }

    unsafe fn launch_mega(
        &self,
        p: &FgVbdTetGpuStepParams,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let smem = self.checked_mega_shared_mem_bytes(p)?;
        if smem > MAX_MEGA_SMEM_BYTES {
            return Err(format!(
                "VBD mega-kernel requires {smem} bytes shared memory (> {MAX_MEGA_SMEM_BYTES}); use multi-kernel fallback"
            ));
        }
        let smem_u32 = u32::try_from(smem)
            .map_err(|_| format!("VBD shared memory {smem} exceeds u32"))?;
        let max_cnt = p.n_verts.max(p.max_color_count).max(1) as u32;
        let bd = max_cnt.next_multiple_of(32).clamp(64, 256);
        let is64 = self.is_fp64;

        let mut b = p.batch;
        let mut v_n = p.n_verts;
        let mut nc = p.n_colors;
        let mut nsub = p.n_sub;
        let mut vit = p.vbd_iters;
        let mut hp = p.has_pins;
        let mut he = p.has_ext_f;
        let mut uc = p.use_cheb;

        let mut dt_sub = ScalarArg::from_f64(p.dt_sub, is64);
        let mut gx = ScalarArg::from_f64(p.gx, is64);
        let mut gy = ScalarArg::from_f64(p.gy, is64);
        let mut gz = ScalarArg::from_f64(p.gz, is64);
        let mut ra = ScalarArg::from_f64(p.rayleigh_alpha, is64);
        let mut ms = ScalarArg::from_f64(p.max_speed, is64);
        let mut mu = ScalarArg::from_f64(p.mu, is64);
        let mut lam = ScalarArg::from_f64(p.lam_snh, is64);
        let mut alpha = ScalarArg::from_f64(p.alpha_snh, is64);
        let mut kb = ScalarArg::from_f64(p.kelvin_beta, is64);
        let mut sk = ScalarArg::from_f64(p.sdf_k, is64);
        let mut sc = ScalarArg::from_f64(p.sdf_c, is64);
        let mut smu = ScalarArg::from_f64(p.sdf_mu, is64);
        let mut vr = ScalarArg::from_f64(p.vertex_radius, is64);
        // Always double per soft_tet_vbd_fused_mega_kernel signature.
        let mut rho_d: f64 = p.vbd_cheb_rho;

        let mut p_co = p.v_color_offsets;
        let mut p_ci = p.v_color_ids;
        let mut p_vp = p.v2t_ptr;
        let mut p_vt = p.v2t_tet;
        let mut p_vl = p.v2t_loc;
        let mut p_tets = p.tets;
        let mut p_bm = p.bm;
        let mut p_v0 = p.v0;
        let mut p_mv = p.m_v;
        let mut p_pm = p.pin_mask;
        let mut p_pp = p.pin_pos;
        let mut p_ef = p.ext_f;
        let mut p_sdf = p.sdf_buf;
        let mut p_xp = p.x_prev_glb;
        let mut p_xt = p.x_tilde_glb;
        let mut p_xc = p.x_cheb_glb;
        let mut p_x = p.x;
        let mut p_v = p.v;

        let mut args: [*mut c_void; 41] = [
            (&mut b as *mut i32).cast(),
            (&mut v_n as *mut i32).cast(),
            (&mut nc as *mut i32).cast(),
            (&mut nsub as *mut i32).cast(),
            (&mut vit as *mut i32).cast(),
            (&mut hp as *mut i32).cast(),
            (&mut he as *mut i32).cast(),
            (&mut uc as *mut i32).cast(),
            dt_sub.as_mut_ptr(),
            gx.as_mut_ptr(),
            gy.as_mut_ptr(),
            gz.as_mut_ptr(),
            ra.as_mut_ptr(),
            ms.as_mut_ptr(),
            mu.as_mut_ptr(),
            lam.as_mut_ptr(),
            alpha.as_mut_ptr(),
            kb.as_mut_ptr(),
            sk.as_mut_ptr(),
            sc.as_mut_ptr(),
            smu.as_mut_ptr(),
            vr.as_mut_ptr(),
            (&mut rho_d as *mut f64).cast(),
            (&mut p_co as *mut u64).cast(),
            (&mut p_ci as *mut u64).cast(),
            (&mut p_vp as *mut u64).cast(),
            (&mut p_vt as *mut u64).cast(),
            (&mut p_vl as *mut u64).cast(),
            (&mut p_tets as *mut u64).cast(),
            (&mut p_bm as *mut u64).cast(),
            (&mut p_v0 as *mut u64).cast(),
            (&mut p_mv as *mut u64).cast(),
            (&mut p_pm as *mut u64).cast(),
            (&mut p_pp as *mut u64).cast(),
            (&mut p_ef as *mut u64).cast(),
            (&mut p_sdf as *mut u64).cast(),
            (&mut p_xp as *mut u64).cast(),
            (&mut p_xt as *mut u64).cast(),
            (&mut p_xc as *mut u64).cast(),
            (&mut p_x as *mut u64).cast(),
            (&mut p_v as *mut u64).cast(),
        ];
        self.rt.launch_kernel(
            self.fn_mega,
            [p.batch as u32, 1, 1],
            [bd, 1, 1],
            smem_u32,
            stream,
            &mut args,
        )
    }

    /// Capture (on first call or param/ptr change) and replay `n_steps` of `soft_tet_vbd_fused_mega_kernel`.
    ///
    /// # Safety
    /// All nonzero device pointers in `p` must remain valid across graph replays.
    pub unsafe fn step_many(
        &mut self,
        p: &FgVbdTetGpuStepParams,
        n_steps: usize,
        caller_stream: *mut c_void,
    ) -> Result<(), String> {
        self.step_many_with_sdf_len(p, n_steps, 0, caller_stream)
    }

    /// Like [`Self::step_many`], but also incorporates `sdf_buf_len` into the CUDA Graph cache key.
    ///
    /// # Safety
    /// All nonzero device pointers in `p` must remain valid across graph replays.
    pub unsafe fn step_many_with_sdf_len(
        &mut self,
        p: &FgVbdTetGpuStepParams,
        n_steps: usize,
        sdf_buf_len: usize,
        caller_stream: *mut c_void,
    ) -> Result<(), String> {
        validate_vbd_params(p, true)?;
        if n_steps == 0 || p.batch == 0 || p.n_verts == 0 || p.n_sub == 0 {
            return Ok(());
        }
        let key = VbdGraphKey::from_params(p, sdf_buf_len);
        if self.cached_key != Some(key) || self.cached_graph.is_none() {
            self.cached_graph = None;
            self.cached_key = None;
            let graph = self.rt.capture_graph(&self.stream, || {
                self.launch_mega(p, self.stream.raw())
            })?;
            self.cached_graph = Some(graph);
            self.cached_key = Some(key);
        }
        let handoff = StreamHandoff::begin(
            &self.rt,
            &self.stream,
            &self.ev_in,
            &self.ev_out,
            caller_stream,
        )?;
        let graph = self.cached_graph.as_ref().unwrap();
        for _ in 0..n_steps {
            self.rt.launch_graph(graph, self.stream.raw())?;
        }
        handoff.finish()
    }

    /// Multi-kernel fallback for large tetrahedral meshes exceeding shared-memory budget.
    ///
    /// # Safety
    /// All nonzero device pointers in `p` and `x_k_scratch` (required when `use_cheb != 0`) must be valid.
    pub unsafe fn step_multi_kernel(
        &self,
        p: &FgVbdTetGpuStepParams,
        color_ranges: &[(i32, i32)],
        x_k_scratch: u64,
        caller_stream: *mut c_void,
    ) -> Result<(), String> {
        validate_vbd_params(p, false)?;
        if p.batch == 0 || p.n_verts == 0 || p.n_sub == 0 {
            return Ok(());
        }
        let total_v = (p.batch as usize).saturating_mul(p.n_verts as usize);
        let v_grid = grid_1d(total_v);
        let is64 = self.is_fp64;
        let rho2 = p.vbd_cheb_rho * p.vbd_cheb_rho;
        let use_cheb =
            p.use_cheb != 0 && p.x_cheb_glb != 0 && x_k_scratch != 0 && p.vbd_cheb_rho > 0.0;
        let x_scalars = total_v.saturating_mul(3);

        let handoff = StreamHandoff::begin(
            &self.rt,
            &self.stream,
            &self.ev_in,
            &self.ev_out,
            caller_stream,
        )?;
        let s = self.stream.raw();
        for _ in 0..p.n_sub.max(1) {
            let mut b = p.batch;
            let mut v_n = p.n_verts;
            let mut dt_sub = ScalarArg::from_f64(p.dt_sub, is64);
            let mut gx = ScalarArg::from_f64(p.gx, is64);
            let mut gy = ScalarArg::from_f64(p.gy, is64);
            let mut gz = ScalarArg::from_f64(p.gz, is64);
            let mut ra = ScalarArg::from_f64(p.rayleigh_alpha, is64);
            let mut ms = ScalarArg::from_f64(p.max_speed, is64);
            let mut hp = p.has_pins;
            let mut he = p.has_ext_f;
            let mut p_mv = p.m_v;
            let mut p_pm = p.pin_mask;
            let mut p_pp = p.pin_pos;
            let mut p_ef = p.ext_f;
            let mut p_xp = p.x_prev_glb;
            let mut p_xt = p.x_tilde_glb;
            let mut p_xc = if use_cheb { p.x_cheb_glb } else { 0 };
            let mut p_x = p.x;
            let mut p_v = p.v;
            let mut pred_args: [*mut c_void; 19] = [
                (&mut b as *mut i32).cast(),
                (&mut v_n as *mut i32).cast(),
                dt_sub.as_mut_ptr(),
                gx.as_mut_ptr(),
                gy.as_mut_ptr(),
                gz.as_mut_ptr(),
                ra.as_mut_ptr(),
                ms.as_mut_ptr(),
                (&mut hp as *mut i32).cast(),
                (&mut he as *mut i32).cast(),
                (&mut p_mv as *mut u64).cast(),
                (&mut p_pm as *mut u64).cast(),
                (&mut p_pp as *mut u64).cast(),
                (&mut p_ef as *mut u64).cast(),
                (&mut p_xp as *mut u64).cast(),
                (&mut p_xt as *mut u64).cast(),
                (&mut p_xc as *mut u64).cast(),
                (&mut p_x as *mut u64).cast(),
                (&mut p_v as *mut u64).cast(),
            ];
            self.rt
                .launch_kernel(self.fn_predict, v_grid, [BLOCK_THREADS, 1, 1], 0, s, &mut pred_args)?;

            let mut omega_cheb = 1.0_f64;
            for it in 0..p.vbd_iters.max(0) {
                if use_cheb {
                    omega_cheb = if it == 0 {
                        1.0
                    } else if it == 1 {
                        2.0 / (2.0 - rho2)
                    } else {
                        4.0 / (4.0 - rho2 * omega_cheb)
                    };
                    if it > 0 {
                        let mut n_sc = x_scalars as i32;
                        let mut p_src = p.x;
                        let mut p_dst = x_k_scratch;
                        let mut cp_args: [*mut c_void; 3] = [
                            (&mut n_sc as *mut i32).cast(),
                            (&mut p_src as *mut u64).cast(),
                            (&mut p_dst as *mut u64).cast(),
                        ];
                        self.rt.launch_kernel(
                            self.fn_copy,
                            grid_1d(x_scalars),
                            [BLOCK_THREADS, 1, 1],
                            0,
                            s,
                            &mut cp_args,
                        )?;
                    }
                }
                for &(c_start, c_cnt) in color_ranges {
                    if c_cnt <= 0 {
                        continue;
                    }
                    let mut b_c = p.batch;
                    let mut v_c = p.n_verts;
                    let mut cs_i = c_start;
                    let mut cc_i = c_cnt;
                    let mut mu = ScalarArg::from_f64(p.mu, is64);
                    let mut lam = ScalarArg::from_f64(p.lam_snh, is64);
                    let mut alpha = ScalarArg::from_f64(p.alpha_snh, is64);
                    let mut kb = ScalarArg::from_f64(p.kelvin_beta, is64);
                    let mut dt_c = ScalarArg::from_f64(p.dt_sub, is64);
                    let mut sk = ScalarArg::from_f64(p.sdf_k, is64);
                    let mut sc = ScalarArg::from_f64(p.sdf_c, is64);
                    let mut smu = ScalarArg::from_f64(p.sdf_mu, is64);
                    let mut vr = ScalarArg::from_f64(p.vertex_radius, is64);
                    let mut hp_c = p.has_pins;
                    let mut p_ci = p.v_color_ids;
                    let mut p_vp = p.v2t_ptr;
                    let mut p_vt = p.v2t_tet;
                    let mut p_vl = p.v2t_loc;
                    let mut p_tets = p.tets;
                    let mut p_bm = p.bm;
                    let mut p_v0 = p.v0;
                    let mut p_mvc = p.m_v;
                    let mut p_pmc = p.pin_mask;
                    let mut p_sdf = p.sdf_buf;
                    let mut p_xpc = p.x_prev_glb;
                    let mut p_xtc = p.x_tilde_glb;
                    let mut p_xc_pos = p.x;
                    let mut c_args: [*mut c_void; 27] = [
                        (&mut b_c as *mut i32).cast(),
                        (&mut v_c as *mut i32).cast(),
                        (&mut cs_i as *mut i32).cast(),
                        (&mut cc_i as *mut i32).cast(),
                        mu.as_mut_ptr(),
                        lam.as_mut_ptr(),
                        alpha.as_mut_ptr(),
                        kb.as_mut_ptr(),
                        dt_c.as_mut_ptr(),
                        sk.as_mut_ptr(),
                        sc.as_mut_ptr(),
                        smu.as_mut_ptr(),
                        vr.as_mut_ptr(),
                        (&mut hp_c as *mut i32).cast(),
                        (&mut p_ci as *mut u64).cast(),
                        (&mut p_vp as *mut u64).cast(),
                        (&mut p_vt as *mut u64).cast(),
                        (&mut p_vl as *mut u64).cast(),
                        (&mut p_tets as *mut u64).cast(),
                        (&mut p_bm as *mut u64).cast(),
                        (&mut p_v0 as *mut u64).cast(),
                        (&mut p_mvc as *mut u64).cast(),
                        (&mut p_pmc as *mut u64).cast(),
                        (&mut p_sdf as *mut u64).cast(),
                        (&mut p_xpc as *mut u64).cast(),
                        (&mut p_xtc as *mut u64).cast(),
                        (&mut p_xc_pos as *mut u64).cast(),
                    ];
                    let cg = grid_1d((p.batch as usize).saturating_mul(c_cnt as usize));
                    self.rt
                        .launch_kernel(self.fn_color, cg, [BLOCK_THREADS, 1, 1], 0, s, &mut c_args)?;
                }
                if use_cheb && it > 0 {
                    let mut b_ch = p.batch;
                    let mut v_ch = p.n_verts;
                    let mut om_s = ScalarArg::from_f64(omega_cheb, is64);
                    let mut vr_ch = ScalarArg::from_f64(p.vertex_radius, is64);
                    let mut sk_ch = ScalarArg::from_f64(p.sdf_k, is64);
                    let mut hp_ch = p.has_pins;
                    let mut p_pmch = p.pin_mask;
                    let mut p_sdfch = p.sdf_buf;
                    let mut p_xk = x_k_scratch;
                    let mut p_xkm1 = p.x_cheb_glb;
                    let mut p_xch = p.x;
                    let mut ch_args: [*mut c_void; 11] = [
                        (&mut b_ch as *mut i32).cast(),
                        (&mut v_ch as *mut i32).cast(),
                        om_s.as_mut_ptr(),
                        vr_ch.as_mut_ptr(),
                        sk_ch.as_mut_ptr(),
                        (&mut hp_ch as *mut i32).cast(),
                        (&mut p_pmch as *mut u64).cast(),
                        (&mut p_sdfch as *mut u64).cast(),
                        (&mut p_xk as *mut u64).cast(),
                        (&mut p_xkm1 as *mut u64).cast(),
                        (&mut p_xch as *mut u64).cast(),
                    ];
                    self.rt.launch_kernel(
                        self.fn_cheb,
                        v_grid,
                        [BLOCK_THREADS, 1, 1],
                        0,
                        s,
                        &mut ch_args,
                    )?;
                }
            }

            let mut b_f = p.batch;
            let mut v_f = p.n_verts;
            let mut dt_f = ScalarArg::from_f64(p.dt_sub, is64);
            let mut ms_f = ScalarArg::from_f64(p.max_speed, is64);
            let mut hp_f = p.has_pins;
            let mut p_pmf = p.pin_mask;
            let mut p_ppf = p.pin_pos;
            let mut p_xpf = p.x_prev_glb;
            let mut p_xf = p.x;
            let mut p_vf = p.v;
            let mut fin_args: [*mut c_void; 10] = [
                (&mut b_f as *mut i32).cast(),
                (&mut v_f as *mut i32).cast(),
                dt_f.as_mut_ptr(),
                ms_f.as_mut_ptr(),
                (&mut hp_f as *mut i32).cast(),
                (&mut p_pmf as *mut u64).cast(),
                (&mut p_ppf as *mut u64).cast(),
                (&mut p_xpf as *mut u64).cast(),
                (&mut p_xf as *mut u64).cast(),
                (&mut p_vf as *mut u64).cast(),
            ];
            self.rt
                .launch_kernel(self.fn_finalize, v_grid, [BLOCK_THREADS, 1, 1], 0, s, &mut fin_args)?;
        }
        handoff.finish()
    }
}

// ============================================================================
// 4. Wave 13A: RustCosseratRodGpu (`wave_cosserat_mega.cu`)
// ============================================================================

/// C-ABI parameter block for [`RustCosseratRodGpu::step_many`].
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FgCosseratRodGpuStepParams {
    pub batch: i32,
    pub n_nodes: i32,
    pub n_elems: i32,
    pub n_joints: i32,
    pub n_sub: i32,
    pub xpbd_iters: i32,
    pub has_node_pins: i32,
    pub has_elem_pins: i32,
    pub has_ext_f: i32,
    pub has_ext_tau: i32,

    pub dt_sub: f64,
    pub gx: f64,
    pub gy: f64,
    pub gz: f64,
    pub rayleigh_alpha: f64,
    pub ang_damping: f64,
    pub max_speed: f64,
    pub max_ang_speed: f64,
    pub ea: f64,
    pub ga: f64,
    pub strain_damping: f64,
    pub ei_x: f64,
    pub ei_y: f64,
    pub gj_t: f64,
    pub bend_damping: f64,
    pub xpbd_omega: f64,
    pub radius: f64,
    pub sdf_mu: f64,

    // Device pointers (0 = nullptr)
    pub rest_len: u64,
    pub rest_phi: u64,
    pub inv_m_node: u64,
    pub inv_i_elem: u64,
    pub node_pin_mask: u64,
    pub node_pin_pos: u64,
    pub elem_pin_mask: u64,
    pub elem_pin_quat: u64,
    pub ext_f: u64,
    pub ext_tau: u64,
    pub sdf_buf: u64,
    pub x: u64,
    pub v: u64,
    pub u: u64,
    pub w: u64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct CosseratGraphKey {
    ints: [i32; 10],
    bits: [u64; 18],
    ptrs: [u64; 15],
    sdf_len: usize,
}

impl CosseratGraphKey {
    fn from_params(p: &FgCosseratRodGpuStepParams, sdf_len: usize) -> Self {
        Self {
            ints: [
                p.batch,
                p.n_nodes,
                p.n_elems,
                p.n_joints,
                p.n_sub,
                p.xpbd_iters,
                p.has_node_pins,
                p.has_elem_pins,
                p.has_ext_f,
                p.has_ext_tau,
            ],
            bits: [
                p.dt_sub.to_bits(),
                p.gx.to_bits(),
                p.gy.to_bits(),
                p.gz.to_bits(),
                p.rayleigh_alpha.to_bits(),
                p.ang_damping.to_bits(),
                p.max_speed.to_bits(),
                p.max_ang_speed.to_bits(),
                p.ea.to_bits(),
                p.ga.to_bits(),
                p.strain_damping.to_bits(),
                p.ei_x.to_bits(),
                p.ei_y.to_bits(),
                p.gj_t.to_bits(),
                p.bend_damping.to_bits(),
                p.xpbd_omega.to_bits(),
                p.radius.to_bits(),
                p.sdf_mu.to_bits(),
            ],
            ptrs: [
                p.rest_len,
                p.rest_phi,
                p.inv_m_node,
                p.inv_i_elem,
                p.node_pin_mask,
                p.node_pin_pos,
                p.elem_pin_mask,
                p.elem_pin_quat,
                p.ext_f,
                p.ext_tau,
                p.sdf_buf,
                p.x,
                p.v,
                p.u,
                p.w,
            ],
            sdf_len,
        }
    }
}

/// Zero-Python NVRTC CUDA-Graph Cosserat elastic rod XPBD engine (`wave_cosserat_mega.cu`).
pub struct RustCosseratRodGpu {
    rt: NvrtcCudaRuntime,
    _module: CudaModule,
    fn_mega: CudaFunction,
    stream: CudaStream,
    ev_in: CudaEvent,
    ev_out: CudaEvent,
    is_fp64: bool,
    cached_key: Option<CosseratGraphKey>,
    cached_graph: Option<CudaGraphExec>,
}

impl RustCosseratRodGpu {
    pub fn new(
        is_fp64: bool,
        device_ordinal: i32,
        extra_search_dirs: &[PathBuf],
    ) -> Result<Self, String> {
        let rt = NvrtcCudaRuntime::init(device_ordinal, extra_search_dirs)?;
        let flags = [fp64_flag(is_fp64)];
        let name = if is_fp64 {
            "fg_wave_cosserat_mega_fp64"
        } else {
            "fg_wave_cosserat_mega_fp32"
        };
        let art = rt.compile_cached(WAVE_COSSERAT_MEGA_SRC, name, None, &flags, None, true)?;
        let module = rt.load_module(&art.binary)?;
        Ok(Self {
            fn_mega: module.get_function("cosserat_rod_fused_mega_kernel")?,
            stream: rt.create_stream()?,
            ev_in: rt.create_event()?,
            ev_out: rt.create_event()?,
            rt,
            _module: module,
            is_fp64,
            cached_key: None,
            cached_graph: None,
        })
    }

    #[inline]
    pub fn runtime(&self) -> &NvrtcCudaRuntime {
        &self.rt
    }

    #[inline]
    pub fn is_fp64(&self) -> bool {
        self.is_fp64
    }

    #[inline]
    pub fn invalidate_graph(&mut self) {
        self.cached_graph = None;
        self.cached_key = None;
    }

    fn checked_mega_shared_mem_bytes(
        &self,
        p: &FgCosseratRodGpuStepParams,
    ) -> Result<usize, String> {
        let n = p.n_nodes.max(0) as usize;
        let m = p.n_elems.max(0) as usize;
        let j_alloc = p.n_joints.max(1) as usize;
        let r_sz = if self.is_fp64 { 8usize } else { 4usize };
        let mut smem = 0usize;
        for count in [
            3usize.checked_mul(n),
            3usize.checked_mul(n),
            3usize.checked_mul(n),
            4usize.checked_mul(m),
            4usize.checked_mul(m),
            3usize.checked_mul(m),
            3usize.checked_mul(m),
            3usize.checked_mul(j_alloc),
            Some(n),
            3usize.checked_mul(m),
            Some(m),
            3usize.checked_mul(j_alloc),
        ] {
            let bytes = count
                .and_then(|c| c.checked_mul(r_sz))
                .ok_or_else(|| "Cosserat shared memory size overflow".to_string())?;
            smem = checked_align8(
                smem.checked_add(bytes)
                    .ok_or_else(|| "Cosserat shared memory size overflow".to_string())?,
            )?;
        }
        if p.has_node_pins != 0 {
            smem = checked_align8(
                smem.checked_add(n)
                    .ok_or_else(|| "Cosserat shared memory size overflow".to_string())?,
            )?;
        }
        if p.has_elem_pins != 0 {
            smem = checked_align8(
                smem.checked_add(m)
                    .ok_or_else(|| "Cosserat shared memory size overflow".to_string())?,
            )?;
        }
        Ok(smem)
    }

    /// Compute exact dynamic shared-memory byte budget for `cosserat_rod_fused_mega_kernel`.
    pub fn mega_shared_mem_bytes(&self, p: &FgCosseratRodGpuStepParams) -> usize {
        self.checked_mega_shared_mem_bytes(p).unwrap_or(usize::MAX)
    }

    unsafe fn launch_mega(
        &self,
        p: &FgCosseratRodGpuStepParams,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let smem = self.checked_mega_shared_mem_bytes(p)?;
        if smem > MAX_MEGA_SMEM_BYTES {
            return Err(format!(
                "Cosserat mega-kernel requires {smem} bytes shared memory (> {MAX_MEGA_SMEM_BYTES})"
            ));
        }
        let smem_u32 = u32::try_from(smem)
            .map_err(|_| format!("Cosserat shared memory {smem} exceeds u32"))?;
        let bd = (p.n_nodes.max(1) as u32).next_multiple_of(32).clamp(32, 256);
        let is64 = self.is_fp64;

        let mut b = p.batch;
        let mut n = p.n_nodes;
        let mut m = p.n_elems;
        let mut j = p.n_joints;
        let mut nsub = p.n_sub;
        let mut xit = p.xpbd_iters;

        let mut dt_sub = ScalarArg::from_f64(p.dt_sub, is64);
        let mut gx = ScalarArg::from_f64(p.gx, is64);
        let mut gy = ScalarArg::from_f64(p.gy, is64);
        let mut gz = ScalarArg::from_f64(p.gz, is64);
        let mut ra = ScalarArg::from_f64(p.rayleigh_alpha, is64);
        let mut ad = ScalarArg::from_f64(p.ang_damping, is64);
        let mut ms = ScalarArg::from_f64(p.max_speed, is64);
        let mut mas = ScalarArg::from_f64(p.max_ang_speed, is64);
        let mut ea = ScalarArg::from_f64(p.ea, is64);
        let mut ga = ScalarArg::from_f64(p.ga, is64);
        let mut sd = ScalarArg::from_f64(p.strain_damping, is64);
        let mut eix = ScalarArg::from_f64(p.ei_x, is64);
        let mut eiy = ScalarArg::from_f64(p.ei_y, is64);
        let mut gjt = ScalarArg::from_f64(p.gj_t, is64);
        let mut bdamp = ScalarArg::from_f64(p.bend_damping, is64);
        let mut om = ScalarArg::from_f64(p.xpbd_omega, is64);
        let mut rad = ScalarArg::from_f64(p.radius, is64);
        let mut smu = ScalarArg::from_f64(p.sdf_mu, is64);

        let mut hnp = p.has_node_pins;
        let mut hep = p.has_elem_pins;
        let mut hef = p.has_ext_f;
        let mut het = p.has_ext_tau;

        let mut p_rlen = p.rest_len;
        let mut p_rphi = p.rest_phi;
        let mut p_invm = p.inv_m_node;
        let mut p_invi = p.inv_i_elem;
        let mut p_npm = p.node_pin_mask;
        let mut p_npp = p.node_pin_pos;
        let mut p_epm = p.elem_pin_mask;
        let mut p_epq = p.elem_pin_quat;
        let mut p_ef = p.ext_f;
        let mut p_et = p.ext_tau;
        let mut p_sdf = p.sdf_buf;
        let mut p_x = p.x;
        let mut p_v = p.v;
        let mut p_u = p.u;
        let mut p_w = p.w;

        let mut args: [*mut c_void; 43] = [
            (&mut b as *mut i32).cast(),
            (&mut n as *mut i32).cast(),
            (&mut m as *mut i32).cast(),
            (&mut j as *mut i32).cast(),
            (&mut nsub as *mut i32).cast(),
            (&mut xit as *mut i32).cast(),
            dt_sub.as_mut_ptr(),
            gx.as_mut_ptr(),
            gy.as_mut_ptr(),
            gz.as_mut_ptr(),
            ra.as_mut_ptr(),
            ad.as_mut_ptr(),
            ms.as_mut_ptr(),
            mas.as_mut_ptr(),
            ea.as_mut_ptr(),
            ga.as_mut_ptr(),
            sd.as_mut_ptr(),
            eix.as_mut_ptr(),
            eiy.as_mut_ptr(),
            gjt.as_mut_ptr(),
            bdamp.as_mut_ptr(),
            om.as_mut_ptr(),
            rad.as_mut_ptr(),
            smu.as_mut_ptr(),
            (&mut hnp as *mut i32).cast(),
            (&mut hep as *mut i32).cast(),
            (&mut hef as *mut i32).cast(),
            (&mut het as *mut i32).cast(),
            (&mut p_rlen as *mut u64).cast(),
            (&mut p_rphi as *mut u64).cast(),
            (&mut p_invm as *mut u64).cast(),
            (&mut p_invi as *mut u64).cast(),
            (&mut p_npm as *mut u64).cast(),
            (&mut p_npp as *mut u64).cast(),
            (&mut p_epm as *mut u64).cast(),
            (&mut p_epq as *mut u64).cast(),
            (&mut p_ef as *mut u64).cast(),
            (&mut p_et as *mut u64).cast(),
            (&mut p_sdf as *mut u64).cast(),
            (&mut p_x as *mut u64).cast(),
            (&mut p_v as *mut u64).cast(),
            (&mut p_u as *mut u64).cast(),
            (&mut p_w as *mut u64).cast(),
        ];
        self.rt.launch_kernel(
            self.fn_mega,
            [p.batch as u32, 1, 1],
            [bd, 1, 1],
            smem_u32,
            stream,
            &mut args,
        )
    }

    /// Capture (on first call or param/ptr change) and replay `n_steps` of `cosserat_rod_fused_mega_kernel`.
    ///
    /// # Safety
    /// All nonzero device pointers in `p` must remain valid across graph replays.
    pub unsafe fn step_many(
        &mut self,
        p: &FgCosseratRodGpuStepParams,
        n_steps: usize,
        caller_stream: *mut c_void,
    ) -> Result<(), String> {
        self.step_many_with_sdf_len(p, n_steps, 0, caller_stream)
    }

    /// Like [`Self::step_many`], but also incorporates `sdf_buf_len` into the CUDA Graph cache key.
    ///
    /// # Safety
    /// All nonzero device pointers in `p` must remain valid across graph replays.
    pub unsafe fn step_many_with_sdf_len(
        &mut self,
        p: &FgCosseratRodGpuStepParams,
        n_steps: usize,
        sdf_buf_len: usize,
        caller_stream: *mut c_void,
    ) -> Result<(), String> {
        validate_cosserat_params(p)?;
        if n_steps == 0 || p.batch == 0 || p.n_nodes < 2 || p.n_sub == 0 {
            return Ok(());
        }
        let key = CosseratGraphKey::from_params(p, sdf_buf_len);
        if self.cached_key != Some(key) || self.cached_graph.is_none() {
            self.cached_graph = None;
            self.cached_key = None;
            let graph = self.rt.capture_graph(&self.stream, || {
                self.launch_mega(p, self.stream.raw())
            })?;
            self.cached_graph = Some(graph);
            self.cached_key = Some(key);
        }
        let handoff = StreamHandoff::begin(
            &self.rt,
            &self.stream,
            &self.ev_in,
            &self.ev_out,
            caller_stream,
        )?;
        let graph = self.cached_graph.as_ref().unwrap();
        for _ in 0..n_steps {
            self.rt.launch_graph(graph, self.stream.raw())?;
        }
        handoff.finish()
    }
}

// ============================================================================
// GPU Smoke Tests (gracefully skip when CUDA/NVRTC unavailable)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr;

    #[test]
    fn test_wave_ccd_toi_gpu_compile_and_accuracy() {
        let rt = match NvrtcCudaRuntime::init(0, &[]) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[gpu_wave_engines] skip CCD GPU test: {e}");
                return;
            }
        };
        let ccd = RustCcdGpu::new(true, 0, &[]).expect("wave_ccd_toi.cu FP64 compile");

        let a0 = rt.alloc_slice(&[-1.0_f64, 0.0, 0.0, 0.0, 2.0, 0.0]).unwrap();
        let a1 = rt.alloc_slice(&[1.0_f64, 0.0, 0.0, 0.0, 2.0, 0.0]).unwrap();
        let b0 = rt.alloc_slice(&[1.0_f64, 0.0, 0.0, 1.0, 0.0, 0.0]).unwrap();
        let b1 = rt.alloc_slice(&[-1.0_f64, 0.0, 0.0, 1.0, 0.0, 0.0]).unwrap();
        let out_hit = rt.alloc_zeros(2).unwrap();
        let out_toi = rt.alloc_zeros(2 * 8).unwrap();
        let out_pt = rt.alloc_zeros(2 * 3 * 8).unwrap();
        let out_n = rt.alloc_zeros(2 * 3 * 8).unwrap();

        unsafe {
            ccd.launch_sphere_pair(
                2,
                a0.device_ptr(),
                a1.device_ptr(),
                0,
                0.05,
                b0.device_ptr(),
                b1.device_ptr(),
                0,
                0.07,
                out_hit.device_ptr(),
                out_toi.device_ptr(),
                out_pt.device_ptr(),
                out_n.device_ptr(),
                ptr::null_mut(),
            )
            .expect("launch_sphere_pair");
            rt.synchronize().unwrap();
        }
        let mut h_hit = [0u8; 2];
        let mut h_toi = [0.0_f64; 2];
        out_hit.copy_to_host(&mut h_hit).unwrap();
        out_toi.copy_to_host(&mut h_toi).unwrap();
        assert_eq!(h_hit, [1, 0]);
        assert!((h_toi[0] - (2.0 - 0.12) / 4.0).abs() < 1.0e-12);
        assert_eq!(h_toi[1], 1.0);

        // Sphere vs plane via tagged SDF buffer fast path.
        let mut sdf = SdfWorldBuf::new();
        sdf.push_plane(0, [0.0, 0.0, 1.0], 0.0);
        let d_sdf = rt.alloc_slice(sdf.as_f64_slice()).unwrap();
        let p0 = rt.alloc_slice(&[0.0_f64, 0.0, 1.0]).unwrap();
        let p1 = rt.alloc_slice(&[0.0_f64, 0.0, -9.0]).unwrap();
        unsafe {
            ccd.launch_sphere_sdf(
                1,
                128,
                0.9,
                p0.device_ptr(),
                p1.device_ptr(),
                0,
                0.01,
                d_sdf.device_ptr(),
                out_hit.device_ptr(),
                out_toi.device_ptr(),
                out_pt.device_ptr(),
                out_n.device_ptr(),
                ptr::null_mut(),
            )
            .expect("launch_sphere_sdf");
            rt.synchronize().unwrap();
        }
        let mut sh = [0u8; 1];
        let mut st = [0.0_f64; 1];
        out_hit.copy_to_host(&mut sh).unwrap();
        out_toi.copy_to_host(&mut st).unwrap();
        assert_eq!(sh[0], 1);
        assert!((st[0] - 0.099).abs() < 1.0e-12);
    }

    #[test]
    fn test_wave_terramech_gpu_compile_and_graph_step() {
        let rt = match NvrtcCudaRuntime::init(0, &[]) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[gpu_wave_engines] skip terramech GPU test: {e}");
                return;
            }
        };
        let mut eng = RustDeformableTerrainGpu::new(true, 0, &[])
            .expect("wave_terramech.cu FP64 compile");

        let nx = 16usize;
        let ny = 16usize;
        let dx = 2.0 / ((nx - 1) as f64);
        let dy = 2.0 / ((ny - 1) as f64);
        let n_cells = nx * ny;
        let base_h = rt.alloc_zeros(n_cells * 8).unwrap();
        let rut = rt.alloc_zeros(n_cells * 8).unwrap();
        let rim = rt.alloc_zeros(n_cells * 8).unwrap();
        let pos = rt.alloc_slice(&[0.0_f64, 0.0, 0.015]).unwrap();
        let vel = rt.alloc_slice(&[0.25_f64, 0.0, -0.05]).unwrap();
        let slip_j = rt.alloc_zeros(8).unwrap();
        let out_f = rt.alloc_zeros(3 * 8).unwrap();
        let out_n = rt.alloc_zeros(3 * 8).unwrap();
        let out_pen = rt.alloc_zeros(8).unwrap();
        let out_sink = rt.alloc_zeros(8).unwrap();
        let out_fn = rt.alloc_zeros(8).unwrap();
        let out_tau = rt.alloc_zeros(8).unwrap();
        let out_act = rt.alloc_zeros(1).unwrap();

        let phi_rad = 34.0_f64.to_radians();
        let tan_phi = phi_rad.tan();
        let kp = (1.0 + phi_rad.sin()) / (1.0 - phi_rad.sin());
        let p = FgTerramechGpuStepParams {
            batch: 1,
            m_contacts: 1,
            nx: nx as i32,
            ny: ny as i32,
            base_batched: 0,
            update_terrain: 1,
            has_r_arr: 0,
            r_batched: 0,
            has_w_arr: 0,
            w_batched: 0,
            has_mu_arr: 0,
            mu_batched: 0,
            has_fwd: 0,
            erodible_base: 1,
            avalanche_iters: 2,
            _pad: 0,
            x0: -1.0,
            x1: 1.0,
            y0: -1.0,
            y1: 1.0,
            dx,
            dy,
            dt: 0.002,
            r_scalar: 0.04,
            w_scalar: 0.04,
            k_c: 990.0,
            k_phi: 1.528e6,
            n_exp: 1.1,
            k_unload: 8.0e6,
            k_slip_sink: 0.2,
            cohesion_pa: 0.0,
            tan_phi,
            k_shear_m: 0.025,
            mu_fwd: 1.0,
            mu_rev: 1.0,
            mu_lat: 1.0,
            k_bulldoze: 1.0,
            damping_ns_m3: 3000.0,
            rim_fraction: 1.0,
            rho_soil: 1650.0,
            gravity: 9.81,
            rankine_kp: kp,
            max_rut_depth: 0.5,
            j_decay_hz: 10.0,
            v_stick: 1.0e-3,
            slump_rate: 0.35,
            base_h: base_h.device_ptr(),
            pos_w: pos.device_ptr(),
            vel_w: vel.device_ptr(),
            fwd_w: 0,
            r_arr: 0,
            w_arr: 0,
            mu_arr: 0,
            rut_grid: rut.device_ptr(),
            rim_grid: rim.device_ptr(),
            slip_j: slip_j.device_ptr(),
            out_force: out_f.device_ptr(),
            out_normal: out_n.device_ptr(),
            out_pen: out_pen.device_ptr(),
            out_sink: out_sink.device_ptr(),
            out_fn: out_fn.device_ptr(),
            out_tau: out_tau.device_ptr(),
            out_active: out_act.device_ptr(),
        };

        unsafe {
            eng.step_many(&p, 3, ptr::null_mut()).expect("terramech step_many");
            rt.synchronize().unwrap();
        }
        let mut h_act = [0u8; 1];
        let mut h_fn = [0.0_f64; 1];
        let mut h_rut = vec![0.0_f64; n_cells];
        let mut h_rim = vec![0.0_f64; n_cells];
        out_act.copy_to_host(&mut h_act).unwrap();
        out_fn.copy_to_host(&mut h_fn).unwrap();
        rut.copy_to_host(&mut h_rut).unwrap();
        rim.copy_to_host(&mut h_rim).unwrap();
        assert_eq!(h_act[0], 1);
        assert!(h_fn[0] > 0.0 && h_fn[0].is_finite());
        let vol_rut: f64 = h_rut.iter().sum();
        let vol_rim: f64 = h_rim.iter().sum();
        assert!(vol_rut < 0.0 && vol_rim > 0.0);
        assert!((vol_rut + vol_rim).abs() < 1.0e-10, "volume drift = {}", vol_rut + vol_rim);
    }

    #[test]
    fn test_wave_vbd_mega_gpu_compile_and_graph_step() {
        let rt = match NvrtcCudaRuntime::init(0, &[]) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[gpu_wave_engines] skip VBD GPU test: {e}");
                return;
            }
        };
        let mut eng = RustVbdTetGpu::new(true, 0, &[]).expect("wave_vbd_mega.cu FP64 compile");

        // Single right-corner unit-scale tetrahedron: Dm = s * I, Bm = I / s, V0 = s^3 / 6.
        let s = 0.1_f64;
        let verts = [0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, s];
        let tets = [0i32, 1, 2, 3];
        let inv_s = 1.0 / s;
        let bm = [inv_s, 0.0, 0.0, 0.0, inv_s, 0.0, 0.0, 0.0, inv_s];
        let v0 = [s * s * s / 6.0];
        let m_v = [0.01_f64; 4];
        let color_offsets = [0i32, 1, 2, 3, 4];
        let color_ids = [0i32, 1, 2, 3];
        let v2t_ptr = [0i32, 1, 2, 3, 4];
        let v2t_tet = [0i32, 0, 0, 0];
        let v2t_loc = [0i32, 1, 2, 3];
        let pin_mask = [1u8, 1, 1, 0];

        let d_co = rt.alloc_slice(&color_offsets).unwrap();
        let d_ci = rt.alloc_slice(&color_ids).unwrap();
        let d_vp = rt.alloc_slice(&v2t_ptr).unwrap();
        let d_vt = rt.alloc_slice(&v2t_tet).unwrap();
        let d_vl = rt.alloc_slice(&v2t_loc).unwrap();
        let d_tets = rt.alloc_slice(&tets).unwrap();
        let d_bm = rt.alloc_slice(&bm).unwrap();
        let d_v0 = rt.alloc_slice(&v0).unwrap();
        let d_mv = rt.alloc_slice(&m_v).unwrap();
        let d_pm = rt.alloc_slice(&pin_mask).unwrap();
        let d_pp = rt.alloc_slice(&verts).unwrap();
        let d_xp = rt.alloc_zeros(12 * 8).unwrap();
        let d_xt = rt.alloc_zeros(12 * 8).unwrap();
        let d_xc = rt.alloc_zeros(12 * 8).unwrap();
        let d_x = rt.alloc_slice(&verts).unwrap();
        let d_v = rt.alloc_zeros(12 * 8).unwrap();

        let p = FgVbdTetGpuStepParams {
            batch: 1,
            n_verts: 4,
            n_colors: 4,
            max_color_count: 1,
            n_sub: 2,
            vbd_iters: 4,
            has_pins: 1,
            has_ext_f: 0,
            use_cheb: 1,
            _pad: 0,
            dt_sub: 0.002,
            gx: 0.0,
            gy: 0.0,
            gz: -9.81,
            rayleigh_alpha: 0.5,
            max_speed: 20.0,
            mu: 1.0e4,
            lam_snh: 2.0e4,
            alpha_snh: 1.0 + 1.0e4 / 2.0e4,
            kelvin_beta: 0.0,
            sdf_k: 0.0,
            sdf_c: 0.0,
            sdf_mu: 0.0,
            vertex_radius: 0.002,
            vbd_cheb_rho: 0.5,
            v_color_offsets: d_co.device_ptr(),
            v_color_ids: d_ci.device_ptr(),
            v2t_ptr: d_vp.device_ptr(),
            v2t_tet: d_vt.device_ptr(),
            v2t_loc: d_vl.device_ptr(),
            tets: d_tets.device_ptr(),
            bm: d_bm.device_ptr(),
            v0: d_v0.device_ptr(),
            m_v: d_mv.device_ptr(),
            pin_mask: d_pm.device_ptr(),
            pin_pos: d_pp.device_ptr(),
            ext_f: 0,
            sdf_buf: 0,
            x_prev_glb: d_xp.device_ptr(),
            x_tilde_glb: d_xt.device_ptr(),
            x_cheb_glb: d_xc.device_ptr(),
            x: d_x.device_ptr(),
            v: d_v.device_ptr(),
        };

        unsafe {
            eng.step_many(&p, 5, ptr::null_mut()).expect("vbd step_many");
            rt.synchronize().unwrap();
        }
        let mut h_x = [0.0_f64; 12];
        d_x.copy_to_host(&mut h_x).unwrap();
        assert!(h_x.iter().all(|v| v.is_finite()));
        assert!((h_x[0]).abs() < 1.0e-12 && (h_x[3] - s).abs() < 1.0e-12);
        assert!(h_x[11] < s, "top vertex should sag under gravity: z={}", h_x[11]);
    }

    #[test]
    fn test_wave_cosserat_mega_gpu_compile_and_graph_step() {
        let rt = match NvrtcCudaRuntime::init(0, &[]) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[gpu_wave_engines] skip Cosserat GPU test: {e}");
                return;
            }
        };
        let mut eng =
            RustCosseratRodGpu::new(true, 0, &[]).expect("wave_cosserat_mega.cu FP64 compile");

        let n = 5usize;
        let m = n - 1;
        let j = m - 1;
        let l_seg = 0.05_f64;
        let mut x0 = Vec::with_capacity(3 * n);
        for i in 0..n {
            x0.extend_from_slice(&[i as f64 * l_seg, 0.0, 0.2]);
        }
        // Quaternion rotating local +Z onto +X: (0, +sin(pi/4), 0, cos(pi/4)).
        let s45 = std::f64::consts::FRAC_1_SQRT_2;
        let mut u0 = Vec::with_capacity(4 * m);
        for _ in 0..m {
            u0.extend_from_slice(&[0.0, s45, 0.0, s45]);
        }
        let rest_len = vec![l_seg; m];
        let rest_phi = vec![0.0_f64; 3 * j];
        let inv_m = vec![10.0_f64; n];
        let inv_i = vec![100.0_f64; 3 * m];
        let mut npm = vec![0u8; n];
        npm[0] = 1;
        let mut epm = vec![0u8; m];
        epm[0] = 1;

        let d_rl = rt.alloc_slice(&rest_len).unwrap();
        let d_rp = rt.alloc_slice(&rest_phi).unwrap();
        let d_im = rt.alloc_slice(&inv_m).unwrap();
        let d_ii = rt.alloc_slice(&inv_i).unwrap();
        let d_npm = rt.alloc_slice(&npm).unwrap();
        let d_npp = rt.alloc_slice(&x0).unwrap();
        let d_epm = rt.alloc_slice(&epm).unwrap();
        let d_epq = rt.alloc_slice(&u0).unwrap();
        let d_x = rt.alloc_slice(&x0).unwrap();
        let d_v = rt.alloc_zeros(3 * n * 8).unwrap();
        let d_u = rt.alloc_slice(&u0).unwrap();
        let d_w = rt.alloc_zeros(3 * m * 8).unwrap();

        let p = FgCosseratRodGpuStepParams {
            batch: 1,
            n_nodes: n as i32,
            n_elems: m as i32,
            n_joints: j as i32,
            n_sub: 2,
            xpbd_iters: 6,
            has_node_pins: 1,
            has_elem_pins: 1,
            has_ext_f: 0,
            has_ext_tau: 0,
            dt_sub: 0.001,
            gx: 0.0,
            gy: 0.0,
            gz: -9.81,
            rayleigh_alpha: 0.5,
            ang_damping: 0.5,
            max_speed: 20.0,
            max_ang_speed: 100.0,
            ea: 5.0e3,
            ga: 2.0e3,
            strain_damping: 0.0,
            ei_x: 0.1,
            ei_y: 0.1,
            gj_t: 0.08,
            bend_damping: 0.0,
            xpbd_omega: 1.0,
            radius: 0.005,
            sdf_mu: 0.0,
            rest_len: d_rl.device_ptr(),
            rest_phi: d_rp.device_ptr(),
            inv_m_node: d_im.device_ptr(),
            inv_i_elem: d_ii.device_ptr(),
            node_pin_mask: d_npm.device_ptr(),
            node_pin_pos: d_npp.device_ptr(),
            elem_pin_mask: d_epm.device_ptr(),
            elem_pin_quat: d_epq.device_ptr(),
            ext_f: 0,
            ext_tau: 0,
            sdf_buf: 0,
            x: d_x.device_ptr(),
            v: d_v.device_ptr(),
            u: d_u.device_ptr(),
            w: d_w.device_ptr(),
        };

        unsafe {
            eng.step_many(&p, 10, ptr::null_mut())
                .expect("cosserat step_many");
            rt.synchronize().unwrap();
        }
        let mut h_x = vec![0.0_f64; 3 * n];
        let mut h_u = vec![0.0_f64; 4 * m];
        d_x.copy_to_host(&mut h_x).unwrap();
        d_u.copy_to_host(&mut h_u).unwrap();
        assert!(h_x.iter().all(|v| v.is_finite()));
        assert!((h_x[2] - 0.2).abs() < 1.0e-12);
        assert!(h_x[3 * (n - 1) + 2] < 0.2, "rod tip must droop under gravity");
        for k in 0..m {
            let qn = (h_u[4 * k].powi(2)
                + h_u[4 * k + 1].powi(2)
                + h_u[4 * k + 2].powi(2)
                + h_u[4 * k + 3].powi(2))
            .sqrt();
            assert!((qn - 1.0).abs() < 1.0e-10, "non-unit quat {k}: {qn}");
        }
    }

    #[test]
    fn test_rust_cuda_pipeline_capture_replay() {
        let mut pipe = match RustCudaPipeline::compile(
            WAVE_CCD_TOI_SRC,
            "fg_wave_ccd_pipeline_fp64",
            &["ccd_sphere_plane_kernel"],
            &["-DFG_USE_FP64=1"],
            0,
            &[],
        ) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("[gpu_wave_engines] skip pipeline test: {e}");
                return;
            }
        };
        let rt = pipe.runtime();
        let a0 = rt.alloc_slice(&[0.0_f64, 0.0, 1.0]).unwrap();
        let a1 = rt.alloc_slice(&[0.0_f64, 0.0, -1.0]).unwrap();
        let out_hit = rt.alloc_zeros(1).unwrap();
        let out_toi = rt.alloc_zeros(8).unwrap();
        let out_pt = rt.alloc_zeros(24).unwrap();
        let out_n = rt.alloc_zeros(24).unwrap();

        let mut n_i = 1i32;
        let mut p_a0 = a0.device_ptr();
        let mut p_a1 = a1.device_ptr();
        let mut p_r = 0u64;
        let mut r_s = 0.2_f64;
        let mut nx = 0.0_f64;
        let mut ny = 0.0_f64;
        let mut nz = 1.0_f64;
        let mut d_off = 0.0_f64;
        let mut p_hit = out_hit.device_ptr();
        let mut p_toi = out_toi.device_ptr();
        let mut p_pt = out_pt.device_ptr();
        let mut p_n = out_n.device_ptr();
        let mut args: [*mut c_void; 13] = [
            (&mut n_i as *mut i32).cast(),
            (&mut p_a0 as *mut u64).cast(),
            (&mut p_a1 as *mut u64).cast(),
            (&mut p_r as *mut u64).cast(),
            (&mut r_s as *mut f64).cast(),
            (&mut nx as *mut f64).cast(),
            (&mut ny as *mut f64).cast(),
            (&mut nz as *mut f64).cast(),
            (&mut d_off as *mut f64).cast(),
            (&mut p_hit as *mut u64).cast(),
            (&mut p_toi as *mut u64).cast(),
            (&mut p_pt as *mut u64).cast(),
            (&mut p_n as *mut u64).cast(),
        ];

        unsafe {
            let fn_sp = pipe.function("ccd_sphere_plane_kernel").unwrap();
            pipe.capture_graph(42, |rt_cap, stream| {
                rt_cap.launch_kernel(fn_sp, [1, 1, 1], [256, 1, 1], 0, stream.raw(), &mut args)
            })
            .expect("pipeline capture");
            pipe.replay_graph(ptr::null_mut()).expect("pipeline replay");
            pipe.synchronize().unwrap();
        }
        let mut h_t = [0.0_f64; 1];
        out_toi.copy_to_host(&mut h_t).unwrap();
        assert!((h_t[0] - 0.4).abs() < 1.0e-12);
        assert!(pipe.has_graph() && pipe.cached_graph_key() == Some(42));
    }

    #[test]
    fn test_sdf_world_buf_validation_and_edge_cases() {
        let mut sdf = SdfWorldBuf::new();
        assert!(sdf.is_empty());
        assert_eq!(sdf.num_prims(), 0);
        assert!(sdf.validate().is_ok());

        sdf.push_plane(0, [0.0, 0.0, 1.0], 0.0)
            .push_box(1, [0.0, 0.0, 0.5], [0.2, 0.3, 0.4])
            .push_sphere(2, [1.0, 0.0, 0.5], 0.25, false)
            .push_capsule(3, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0.1)
            .push_cylinder(4, [0.0, 1.0, 0.0], [0.0, 2.0, 0.0], 0.1, 0.5)
            .push_heightfield(5, 0.05, -0.02, 0.01, 2.0, 1.5, -0.1);
        assert_eq!(sdf.num_prims(), 6);
        assert!(sdf.validate().is_ok());
        assert!(sdf.try_to_f32_vec().is_ok());

        let mut bad_plane = SdfWorldBuf::new();
        bad_plane.push_plane(0, [0.0, 0.0, 0.0], 1.0);
        assert!(bad_plane.validate().is_err());

        let mut bad_box = SdfWorldBuf::new();
        bad_box.push_box(0, [0.0, 0.0, 0.0], [-0.1, 0.2, 0.3]);
        assert!(bad_box.validate().is_err());

        let mut bad_sph = SdfWorldBuf::new();
        bad_sph.push_sphere(0, [0.0, 0.0, 0.0], -0.5, false);
        assert!(bad_sph.validate().is_err());
    }

    #[test]
    fn test_graph_keys_and_param_validators() {
        let tp = FgTerramechGpuStepParams {
            batch: 1,
            m_contacts: 1,
            nx: 8,
            ny: 8,
            base_batched: 0,
            update_terrain: 1,
            has_r_arr: 0,
            r_batched: 0,
            has_w_arr: 0,
            w_batched: 0,
            has_mu_arr: 0,
            mu_batched: 0,
            has_fwd: 0,
            erodible_base: 0,
            avalanche_iters: 1,
            _pad: 0,
            x0: -1.0,
            x1: 1.0,
            y0: -1.0,
            y1: 1.0,
            dx: 2.0 / 7.0,
            dy: 2.0 / 7.0,
            dt: 0.002,
            r_scalar: 0.05,
            w_scalar: 0.05,
            k_c: 990.0,
            k_phi: 1.5e6,
            n_exp: 1.1,
            k_unload: 8e6,
            k_slip_sink: 0.2,
            cohesion_pa: 0.0,
            tan_phi: 0.67,
            k_shear_m: 0.0, // allowed by validator, safely clamped in kernel
            mu_fwd: 1.0,
            mu_rev: 1.0,
            mu_lat: 1.0,
            k_bulldoze: 1.0,
            damping_ns_m3: 1000.0,
            rim_fraction: 1.0,
            rho_soil: 1600.0,
            gravity: 9.81,
            rankine_kp: 3.5,
            max_rut_depth: 0.5,
            j_decay_hz: 10.0,
            v_stick: 1e-3,
            slump_rate: 0.3,
            base_h: 1,
            pos_w: 2,
            vel_w: 3,
            fwd_w: 0,
            r_arr: 0,
            w_arr: 0,
            mu_arr: 0,
            rut_grid: 4,
            rim_grid: 5,
            slip_j: 6,
            out_force: 7,
            out_normal: 8,
            out_pen: 9,
            out_sink: 10,
            out_fn: 11,
            out_tau: 12,
            out_active: 13,
        };
        assert!(validate_terramech_params(&tp, true).is_ok());

        let mut tp_bad_grid = tp;
        tp_bad_grid.nx = 1;
        assert!(validate_terramech_params(&tp_bad_grid, true).is_err());

        let mut tp_bad_rarr = tp;
        tp_bad_rarr.has_r_arr = 1;
        assert!(validate_terramech_params(&tp_bad_rarr, true).is_err());

        let vp = FgVbdTetGpuStepParams {
            batch: 1,
            n_verts: 4,
            n_colors: 4,
            max_color_count: 1,
            n_sub: 1,
            vbd_iters: 4,
            has_pins: 0,
            has_ext_f: 0,
            use_cheb: 1,
            _pad: 0,
            dt_sub: 0.001,
            gx: 0.0,
            gy: 0.0,
            gz: -9.81,
            rayleigh_alpha: 0.1,
            max_speed: 20.0,
            mu: 1e4,
            lam_snh: 2e4,
            alpha_snh: 1.5,
            kelvin_beta: 0.0,
            sdf_k: 5000.0,
            sdf_c: 10.0,
            sdf_mu: 0.5,
            vertex_radius: 0.01,
            vbd_cheb_rho: 0.5,
            v_color_offsets: 1,
            v_color_ids: 2,
            v2t_ptr: 3,
            v2t_tet: 4,
            v2t_loc: 5,
            tets: 6,
            bm: 7,
            v0: 8,
            m_v: 9,
            pin_mask: 0,
            pin_pos: 0,
            ext_f: 0,
            sdf_buf: 100,
            x_prev_glb: 10,
            x_tilde_glb: 11,
            x_cheb_glb: 12,
            x: 13,
            v: 14,
        };
        assert!(validate_vbd_params(&vp, true).is_ok());
        assert_ne!(
            VbdGraphKey::from_params(&vp, 15),
            VbdGraphKey::from_params(&vp, 23)
        );
        let mut vp_bad_rho = vp;
        vp_bad_rho.vbd_cheb_rho = 1.0;
        assert!(validate_vbd_params(&vp_bad_rho, true).is_err());

        let rp = FgCosseratRodGpuStepParams {
            batch: 1,
            n_nodes: 5,
            n_elems: 4,
            n_joints: 3,
            n_sub: 1,
            xpbd_iters: 4,
            has_node_pins: 0,
            has_elem_pins: 0,
            has_ext_f: 0,
            has_ext_tau: 0,
            dt_sub: 0.001,
            gx: 0.0,
            gy: 0.0,
            gz: -9.81,
            rayleigh_alpha: 0.5,
            ang_damping: 0.5,
            max_speed: 20.0,
            max_ang_speed: 100.0,
            ea: 5e3,
            ga: 2e3,
            strain_damping: 0.0,
            ei_x: 0.1,
            ei_y: 0.1,
            gj_t: 0.08,
            bend_damping: 0.0,
            xpbd_omega: 1.0,
            radius: 0.005,
            sdf_mu: 0.4,
            rest_len: 1,
            rest_phi: 2,
            inv_m_node: 3,
            inv_i_elem: 4,
            node_pin_mask: 0,
            node_pin_pos: 0,
            elem_pin_mask: 0,
            elem_pin_quat: 0,
            ext_f: 0,
            ext_tau: 0,
            sdf_buf: 200,
            x: 5,
            v: 6,
            u: 7,
            w: 8,
        };
        assert!(validate_cosserat_params(&rp).is_ok());
        assert_ne!(
            CosseratGraphKey::from_params(&rp, 7),
            CosseratGraphKey::from_params(&rp, 15)
        );
        let mut rp_bad_m = rp;
        rp_bad_m.n_elems = 5; // must be < n_nodes
        assert!(validate_cosserat_params(&rp_bad_m).is_err());
    }

    #[test]
    fn test_wave_ccd_edge_cases_and_vbd_cheb_overshoot_guard_gpu() {
        let rt = match NvrtcCudaRuntime::init(0, &[]) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[gpu_wave_engines] skip edge-case GPU test: {e}");
                return;
            }
        };
        let ccd = RustCcdGpu::new(true, 0, &[]).expect("wave_ccd_toi.cu FP64 compile");

        // 0: zero-displacement miss; 1: already penetrating (t=0); 2: grazing miss; 3: hit
        let a0 = rt
            .alloc_slice(&[
                0.0_f64, 0.0, 1.0, 0.0, 0.0, 0.05, -1.0, 0.0, 0.2001, 0.0, 0.0, 1.0,
            ])
            .unwrap();
        let a1 = rt
            .alloc_slice(&[
                0.0_f64, 0.0, 1.0, 0.0, 0.0, 0.05, 1.0, 0.0, 0.2001, 0.0, 0.0, -1.0,
            ])
            .unwrap();
        let out_hit = rt.alloc_zeros(4).unwrap();
        let out_toi = rt.alloc_zeros(4 * 8).unwrap();
        let out_pt = rt.alloc_zeros(4 * 3 * 8).unwrap();
        let out_n = rt.alloc_zeros(4 * 3 * 8).unwrap();

        unsafe {
            ccd.launch_sphere_plane(
                4,
                a0.device_ptr(),
                a1.device_ptr(),
                0,
                0.2,
                [0.0, 0.0, 1.0],
                0.0,
                out_hit.device_ptr(),
                out_toi.device_ptr(),
                out_pt.device_ptr(),
                out_n.device_ptr(),
                ptr::null_mut(),
            )
            .expect("launch_sphere_plane edge cases");
            rt.synchronize().unwrap();
        }
        let mut h_hit = [0u8; 4];
        let mut h_toi = [0.0_f64; 4];
        out_hit.copy_to_host(&mut h_hit).unwrap();
        out_toi.copy_to_host(&mut h_toi).unwrap();
        assert_eq!(h_hit, [0, 1, 0, 1]);
        assert_eq!(h_toi[0], 1.0);
        assert_eq!(h_toi[1], 0.0);
        assert_eq!(h_toi[2], 1.0);
        assert!((h_toi[3] - 0.4).abs() < 1.0e-12);

        // Sphere-pair grazing miss & zero-displacement penetration
        let b0 = rt
            .alloc_slice(&[0.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2001, 0.0, 1.0, 0.0, 0.0])
            .unwrap();
        let b1 = rt
            .alloc_slice(&[0.0_f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2001, 0.0, 1.0, 0.0, 0.0])
            .unwrap();
        let sp_a0 = rt
            .alloc_slice(&[0.0_f64, 0.0, 1.0, 0.0, 0.0, 0.05, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0])
            .unwrap();
        let sp_a1 = rt
            .alloc_slice(&[0.0_f64, 0.0, 1.0, 0.0, 0.0, 0.05, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
            .unwrap();
        unsafe {
            ccd.launch_sphere_pair(
                4,
                sp_a0.device_ptr(),
                sp_a1.device_ptr(),
                0,
                0.1,
                b0.device_ptr(),
                b1.device_ptr(),
                0,
                0.1,
                out_hit.device_ptr(),
                out_toi.device_ptr(),
                out_pt.device_ptr(),
                out_n.device_ptr(),
                ptr::null_mut(),
            )
            .expect("launch_sphere_pair edge cases");
            rt.synchronize().unwrap();
        }
        out_hit.copy_to_host(&mut h_hit).unwrap();
        out_toi.copy_to_host(&mut h_toi).unwrap();
        assert_eq!(h_hit, [0, 1, 0, 1]);
        assert_eq!(h_toi[1], 0.0);
        assert!((h_toi[3] - 0.9).abs() < 1.0e-12);

        // Ensure wave_vbd_mega.cu and wave_cosserat_mega.cu also compile cleanly in FP32!
        let _vbd32 = RustVbdTetGpu::new(false, 0, &[]).expect("wave_vbd_mega.cu FP32 compile");
        let _rod32 =
            RustCosseratRodGpu::new(false, 0, &[]).expect("wave_cosserat_mega.cu FP32 compile");
        let _ter32 = RustDeformableTerrainGpu::new(false, 0, &[])
            .expect("wave_terramech.cu FP32 compile");
        let _ccd32 = RustCcdGpu::new(false, 0, &[]).expect("wave_ccd_toi.cu FP32 compile");

        // Verify VBD Chebyshev post-sweep SDF overshoot guard rejects penetrating candidate.
        let vbd = RustVbdTetGpu::new(true, 0, &[]).expect("wave_vbd_mega.cu FP64 compile");
        let mut sdf = SdfWorldBuf::new();
        sdf.push_plane(0, [0.0, 0.0, 1.0], 0.0);
        let d_sdf = rt.alloc_slice(sdf.as_f64_slice()).unwrap();
        let d_pm = rt.alloc_slice(&[0u8]).unwrap();
        let d_xk = rt.alloc_slice(&[0.0_f64, 0.0, 0.04]).unwrap();
        let d_xkm1 = rt.alloc_slice(&[0.0_f64, 0.0, 0.06]).unwrap();
        let d_x = rt.alloc_slice(&[0.0_f64, 0.0, 0.015]).unwrap(); // above r=0.01, but extrapolated z = 0.06 + 1.8*(0.015-0.06) = -0.021 < 0.01!
        let mut b_i = 1i32;
        let mut v_i = 1i32;
        let mut om = 1.8_f64;
        let mut vr = 0.01_f64;
        let mut sk = 1.0e4_f64;
        let mut hp = 0i32;
        let mut p_pm = d_pm.device_ptr();
        let mut p_sdf = d_sdf.device_ptr();
        let mut p_xk = d_xk.device_ptr();
        let mut p_xkm1 = d_xkm1.device_ptr();
        let mut p_x = d_x.device_ptr();
        let mut args: [*mut c_void; 11] = [
            (&mut b_i as *mut i32).cast(),
            (&mut v_i as *mut i32).cast(),
            (&mut om as *mut f64).cast(),
            (&mut vr as *mut f64).cast(),
            (&mut sk as *mut f64).cast(),
            (&mut hp as *mut i32).cast(),
            (&mut p_pm as *mut u64).cast(),
            (&mut p_sdf as *mut u64).cast(),
            (&mut p_xk as *mut u64).cast(),
            (&mut p_xkm1 as *mut u64).cast(),
            (&mut p_x as *mut u64).cast(),
        ];
        unsafe {
            rt.launch_kernel(vbd.fn_cheb, [1, 1, 1], [32, 1, 1], 0, ptr::null_mut(), &mut args)
                .expect("launch soft_tet_vbd_cheb_kernel");
            rt.synchronize().unwrap();
        }
        let mut h_x = [0.0_f64; 3];
        let mut h_xkm1 = [0.0_f64; 3];
        d_x.copy_to_host(&mut h_x).unwrap();
        d_xkm1.copy_to_host(&mut h_xkm1).unwrap();
        assert!((h_x[2] - 0.015).abs() < 1.0e-12, "overshoot must be rejected: z={}", h_x[2]);
        assert!((h_xkm1[2] - 0.015).abs() < 1.0e-12, "x_km1 must reset to g: z={}", h_xkm1[2]);
    }
}
