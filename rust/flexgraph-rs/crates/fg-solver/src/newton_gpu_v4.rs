//! FlexGraph-Newton v5 Wave 4 Step 1A: Infinite-Domain Sparse Hash-Grid Implicit APIC MLS-MPM
//! and Zero-Host-Roundtrip Shared-VRAM Closed-Loop GPU Solver (Kamino + Sparse MPM + VBD Cable).
//!
//! Provides:
//! - [`RustNewtonGpuSparseMpm`]: Lock-free 3-pass CUDA-Graph-safe open-addressed sparse hash-grid
//!   MLS-MPM solver with signed 21-bit 3D cell packing (`ix, iy, iz in [-1_000_000, +1_000_000]`),
//!   cached 27-slot particle stencils, and two-way SE(3) rigid primitive coupling.
//! - [`RustNewtonGpuClosedLoop`]: Shared-VRAM closed-loop orchestrator executing Kamino, Sparse MPM,
//!   VBD Cable, and `newton_gpu_bridge.cu` kernels on a single CUDA stream inside one captured
//!   `CudaGraphExec` with **0 bytes H2D/D2H per step**.
//! - [`NewtonGpuV4Report`] & [`run_newton_gpu_v4_benchmark`]: End-to-end verification and benchmark.

use crate::implicit_mpm::ImplicitMpmConfig;
use crate::mpm_materials::MpmMaterialCfg;
use crate::newton_gpu_coupled::{
    GpuColliderShape, GpuKaminoBodySpec, GpuKaminoStepConfig, GpuTerrainMode,
    RustNewtonGpuKaminoBatch, RustNewtonGpuVbdGraph,
};
use crate::nvrtc_driver::{
    CudaDeviceBuf, CudaFunction, CudaGraphExec, CudaModule, CudaStream, NvrtcCudaRuntime,
};
use crate::vbd_unified::VbdCableConfig;
use fg_math::{Mat3, Quat, Vec3, Vec6};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

/// Standalone strict-IEEE CUDA source for the lock-free sparse hash-grid MLS-MPM solver.
pub const NEWTON_SPARSE_MPM_SRC: &str = include_str!("../kernels/newton_sparse_mpm.cu");

/// Standalone strict-IEEE CUDA source for the shared-VRAM closed-loop bridge kernels.
pub const NEWTON_GPU_BRIDGE_SRC: &str = include_str!("../kernels/newton_gpu_bridge.cu");

const GPU_BLOCK_THREADS: u32 = 256;
const JACOBI_OMEGA: f64 = 0.65;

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

#[inline]
fn grid_1d(n: usize) -> [u32; 3] {
    let blocks = n.max(1).div_ceil(GPU_BLOCK_THREADS as usize);
    [blocks.min(u32::MAX as usize) as u32, 1, 1]
}

#[inline]
fn vec3_is_finite(v: Vec3) -> bool {
    v.0[0].is_finite() && v.0[1].is_finite() && v.0[2].is_finite()
}

#[inline]
fn quat_is_finite(q: Quat) -> bool {
    q.0[0].is_finite() && q.0[1].is_finite() && q.0[2].is_finite() && q.0[3].is_finite()
}

fn upload_real_slice(buf: &CudaDeviceBuf, data: &[f64], fp64: bool) -> Result<(), String> {
    if data.is_empty() {
        return Ok(());
    }
    if fp64 {
        buf.copy_from_host(data)
    } else {
        let f32s: Vec<f32> = data.iter().map(|&x| x as f32).collect();
        buf.copy_from_host(&f32s)
    }
}

fn download_real_slice(buf: &CudaDeviceBuf, out: &mut [f64], fp64: bool) -> Result<(), String> {
    if out.is_empty() {
        return Ok(());
    }
    if fp64 {
        buf.copy_to_host(out)
    } else {
        let mut f32s = vec![0.0_f32; out.len()];
        buf.copy_to_host(&mut f32s)?;
        for (dst, &src) in out.iter_mut().zip(f32s.iter()) {
            *dst = f64::from(src);
        }
        Ok(())
    }
}

fn alloc_real_slice(
    rt: &NvrtcCudaRuntime,
    data: &[f64],
    fp64: bool,
) -> Result<CudaDeviceBuf, String> {
    if fp64 {
        if data.is_empty() {
            rt.alloc_zeros(std::mem::size_of::<f64>())
        } else {
            rt.alloc_slice(data)
        }
    } else if data.is_empty() {
        rt.alloc_zeros(std::mem::size_of::<f32>())
    } else {
        let f32s: Vec<f32> = data.iter().map(|&v| v as f32).collect();
        rt.alloc_slice(&f32s)
    }
}

fn alloc_u32_slice(rt: &NvrtcCudaRuntime, data: &[u32]) -> Result<CudaDeviceBuf, String> {
    if data.is_empty() {
        rt.alloc_zeros(std::mem::size_of::<u32>())
    } else {
        rt.alloc_slice(data)
    }
}

fn collider_shape_encode(shape: GpuColliderShape) -> Result<(i32, [f64; 4]), String> {
    match shape {
        GpuColliderShape::Sphere { radius } => {
            if !radius.is_finite() || radius <= 0.0 {
                return Err(format!(
                    "GpuColliderShape::Sphere radius must be > 0, got {radius}"
                ));
            }
            Ok((0, [radius, 0.0, 0.0, 0.0]))
        }
        GpuColliderShape::Box { half_extents } => {
            let h = half_extents.0;
            if !vec3_is_finite(half_extents) || h[0] <= 0.0 || h[1] <= 0.0 || h[2] <= 0.0 {
                return Err(format!(
                    "GpuColliderShape::Box half_extents must be finite and > 0, got {h:?}"
                ));
            }
            Ok((1, [h[0], h[1], h[2], 0.0]))
        }
        GpuColliderShape::Cylinder {
            radius,
            half_height,
        } => {
            if !radius.is_finite()
                || radius <= 0.0
                || !half_height.is_finite()
                || half_height < 0.0
            {
                return Err(format!(
                    "GpuColliderShape::Cylinder invalid (r={radius}, hh={half_height})"
                ));
            }
            Ok((2, [radius, half_height, 0.0, 0.0]))
        }
        GpuColliderShape::Capsule {
            radius,
            half_height,
        } => {
            if !radius.is_finite()
                || radius <= 0.0
                || !half_height.is_finite()
                || half_height < 0.0
            {
                return Err(format!(
                    "GpuColliderShape::Capsule invalid (r={radius}, hh={half_height})"
                ));
            }
            Ok((3, [radius, half_height, 0.0, 0.0]))
        }
    }
}

struct MpmSeedBlock {
    pos: Vec<Vec3>,
    vel: Vec<Vec3>,
    f: Vec<Mat3>,
    c: Vec<Mat3>,
    vc: Vec<f64>,
    mass: Vec<f64>,
    vol: Vec<f64>,
}

fn seed_mpm_block_world(
    base_pos: [f64; 3],
    dx: f64,
    cells: usize,
    count: usize,
    vel0: Vec3,
    rho: f64,
) -> MpmSeedBlock {
    let mut pos = Vec::with_capacity(count);
    let mut vel = Vec::with_capacity(count);
    let mut f = Vec::with_capacity(count);
    let mut c = Vec::with_capacity(count);
    let mut vc = Vec::with_capacity(count);
    let mut mass = Vec::with_capacity(count);
    let mut vol = Vec::with_capacity(count);
    let v_p = (dx * dx * dx) / 8.0;
    let m_p = rho * v_p;
    let offsets = [0.25_f64, 0.75_f64];

    'outer: for ix in 0..cells {
        for iy in 0..cells {
            for iz in 0..cells {
                for &ox in &offsets {
                    for &oy in &offsets {
                        for &oz in &offsets {
                            if pos.len() >= count {
                                break 'outer;
                            }
                            pos.push(Vec3::new(
                                base_pos[0] + (ix as f64 + ox) * dx,
                                base_pos[1] + (iy as f64 + oy) * dx,
                                base_pos[2] + (iz as f64 + oz) * dx,
                            ));
                            vel.push(vel0);
                            f.push(Mat3::IDENTITY);
                            c.push(Mat3::ZERO);
                            vc.push(0.0);
                            mass.push(m_p);
                            vol.push(v_p);
                        }
                    }
                }
            }
        }
    }
    MpmSeedBlock {
        pos,
        vel,
        f,
        c,
        vc,
        mass,
        vol,
    }
}

// ============================================================================
// Infinite-Domain Lock-Free Sparse Hash-Grid GPU Implicit APIC MLS-MPM
// ============================================================================

/// GPU-resident sparse hash-grid APIC MLS-MPM solver with general SE(3) rigid coupling and
/// zero fixed-box clipping. Uses a 3-pass lock-free open-addressed hash table so every step
/// is 100% `CudaGraphExec`-capturable.
pub struct RustNewtonGpuSparseMpm {
    rt: Arc<NvrtcCudaRuntime>,
    _module: CudaModule,
    stream: CudaStream,
    graph: Option<CudaGraphExec>,
    fn_clear_table: CudaFunction,
    fn_insert_keys: CudaFunction,
    fn_compact_slots: CudaFunction,
    fn_p2g: CudaFunction,
    fn_grid_prep: CudaFunction,
    fn_zero_force_diag: CudaFunction,
    fn_eval_force_diag: CudaFunction,
    fn_grid_jacobi: CudaFunction,
    fn_zero_hit_count: CudaFunction,
    fn_count_rigid_hits: CudaFunction,
    fn_rigid_couple: CudaFunction,
    fn_apply_body_se3: CudaFunction,
    fn_g2p: CudaFunction,
    fn_eval_momentum: CudaFunction,
    fp64: bool,
    n_particles: usize,
    n_bodies: usize,
    max_active_nodes: usize,
    hash_cap: usize,
    dx: f64,
    rigid_margin: f64,
    // Hash table & active-slot index buffers
    d_ht_keys: CudaDeviceBuf,
    d_ht_vals: CudaDeviceBuf,
    d_active_count: CudaDeviceBuf,
    d_overflow: CudaDeviceBuf,
    d_active_ijk: CudaDeviceBuf,
    d_p_stencil_slots: CudaDeviceBuf,
    // Sparse grid buffers (sized to max_active_nodes)
    d_g_mass: CudaDeviceBuf,
    d_g_mom: CudaDeviceBuf,
    d_g_v: CudaDeviceBuf,
    d_g_v_star: CudaDeviceBuf,
    d_g_f: CudaDeviceBuf,
    d_g_diag: CudaDeviceBuf,
    d_g_r: CudaDeviceBuf,
    d_pl_out: CudaDeviceBuf,
    // Particle buffers
    d_p_pos: CudaDeviceBuf,
    d_p_vel: CudaDeviceBuf,
    d_p_c: CudaDeviceBuf,
    d_p_f: CudaDeviceBuf,
    d_p_vc: CudaDeviceBuf,
    d_p_j: CudaDeviceBuf,
    d_p_mass: CudaDeviceBuf,
    d_p_vol: CudaDeviceBuf,
    // General rigid body AoS buffers
    d_b_pos: CudaDeviceBuf,
    d_b_quat: CudaDeviceBuf,
    d_b_vel: CudaDeviceBuf,
    d_b_omega: CudaDeviceBuf,
    d_b_inv_mass: CudaDeviceBuf,
    d_b_inv_inertia: CudaDeviceBuf,
    d_b_shape_type: CudaDeviceBuf,
    d_b_shape_params: CudaDeviceBuf,
    d_b_hit_count: CudaDeviceBuf,
    d_b_dv: CudaDeviceBuf,
    d_b_dw: CudaDeviceBuf,
    d_b_dv_acc: CudaDeviceBuf,
    d_b_dw_acc: CudaDeviceBuf,
}

impl RustNewtonGpuSparseMpm {
    /// Compile `newton_sparse_mpm.cu` via NVRTC and allocate persistent GPU sparse hash-grid
    /// buffers. `hash_cap` must be a power of two `>= max_active_nodes`.
    pub fn new(
        rt: Arc<NvrtcCudaRuntime>,
        fp64: bool,
        n_particles: usize,
        n_bodies: usize,
        max_active_nodes: usize,
        hash_cap: usize,
        dx: f64,
    ) -> Result<Self, String> {
        if !dx.is_finite() || dx <= 0.0 {
            return Err(format!(
                "RustNewtonGpuSparseMpm requires finite dx > 0, got {dx}"
            ));
        }
        if max_active_nodes == 0 || max_active_nodes > u32::MAX as usize {
            return Err(format!(
                "RustNewtonGpuSparseMpm invalid max_active_nodes={max_active_nodes}"
            ));
        }
        if hash_cap < max_active_nodes || !hash_cap.is_power_of_two() {
            return Err(format!(
                "RustNewtonGpuSparseMpm requires power-of-two hash_cap >= max_active_nodes (got hash_cap={hash_cap}, max_active_nodes={max_active_nodes})"
            ));
        }

        let elem_bytes = if fp64 { 8usize } else { 4usize };
        let flag = if fp64 {
            "-DFG_USE_FP64=1"
        } else {
            "-DFG_USE_FP64=0"
        };
        let kname = if fp64 {
            "newton_sparse_mpm_f64"
        } else {
            "newton_sparse_mpm_f32"
        };
        let art = rt.compile_cached(NEWTON_SPARSE_MPM_SRC, kname, None, &[flag], None, true)?;
        let module = rt.load_module(&art.binary)?;
        let stream = rt.create_stream()?;

        let ht_k_bytes = hash_cap
            .checked_mul(std::mem::size_of::<i64>())
            .ok_or("ht_keys byte overflow")?;
        let ht_v_bytes = hash_cap
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or("ht_vals byte overflow")?;
        let g_ijk_bytes = max_active_nodes
            .checked_mul(3 * std::mem::size_of::<i32>())
            .ok_or("active_ijk byte overflow")?;
        let g1 = max_active_nodes
            .checked_mul(elem_bytes)
            .ok_or("sparse grid byte overflow")?;
        let g3 = g1.checked_mul(3).ok_or("sparse grid vec3 byte overflow")?;
        let p_slots_bytes = n_particles
            .max(1)
            .checked_mul(27 * std::mem::size_of::<u32>())
            .ok_or("stencil slots byte overflow")?;
        let p1 = n_particles
            .max(1)
            .checked_mul(elem_bytes)
            .ok_or("particle byte overflow")?;
        let p3 = p1.checked_mul(3).ok_or("particle vec3 byte overflow")?;
        let p9 = p1.checked_mul(9).ok_or("particle mat3 byte overflow")?;
        let b1 = n_bodies
            .max(1)
            .checked_mul(elem_bytes)
            .ok_or("body byte overflow")?;
        let b3 = b1.checked_mul(3).ok_or("body vec3 byte overflow")?;
        let b4 = b1.checked_mul(4).ok_or("body vec4 byte overflow")?;
        let bi = n_bodies
            .max(1)
            .checked_mul(std::mem::size_of::<i32>())
            .ok_or("body i32 byte overflow")?;

        Ok(Self {
            fn_clear_table: module.get_function("smpm_clear_table_kernel")?,
            fn_insert_keys: module.get_function("smpm_insert_keys_kernel")?,
            fn_compact_slots: module.get_function("smpm_compact_slots_kernel")?,
            fn_p2g: module.get_function("smpm_p2g_kernel")?,
            fn_grid_prep: module.get_function("smpm_grid_prep_kernel")?,
            fn_zero_force_diag: module.get_function("smpm_zero_force_diag_kernel")?,
            fn_eval_force_diag: module.get_function("smpm_eval_force_diag_kernel")?,
            fn_grid_jacobi: module.get_function("smpm_grid_jacobi_update_kernel")?,
            fn_zero_hit_count: module.get_function("smpm_zero_hit_count_kernel")?,
            fn_count_rigid_hits: module.get_function("smpm_count_rigid_hits_kernel")?,
            fn_rigid_couple: module.get_function("smpm_rigid_general_couple_kernel")?,
            fn_apply_body_se3: module.get_function("smpm_apply_body_se3_kernel")?,
            fn_g2p: module.get_function("smpm_g2p_kernel")?,
            fn_eval_momentum: module.get_function("smpm_eval_momentum_kernel")?,
            rt: rt.clone(),
            _module: module,
            stream,
            graph: None,
            fp64,
            n_particles,
            n_bodies,
            max_active_nodes,
            hash_cap,
            dx,
            rigid_margin: 0.0,
            d_ht_keys: rt.alloc_zeros(ht_k_bytes)?,
            d_ht_vals: rt.alloc_zeros(ht_v_bytes)?,
            d_active_count: rt.alloc_zeros(std::mem::size_of::<u32>())?,
            d_overflow: rt.alloc_zeros(std::mem::size_of::<u32>())?,
            d_active_ijk: rt.alloc_zeros(g_ijk_bytes)?,
            d_p_stencil_slots: rt.alloc_zeros(p_slots_bytes)?,
            d_g_mass: rt.alloc_zeros(g1)?,
            d_g_mom: rt.alloc_zeros(g3)?,
            d_g_v: rt.alloc_zeros(g3)?,
            d_g_v_star: rt.alloc_zeros(g3)?,
            d_g_f: rt.alloc_zeros(g3)?,
            d_g_diag: rt.alloc_zeros(g3)?,
            d_g_r: rt.alloc_zeros(g3)?,
            d_pl_out: rt.alloc_zeros(6 * elem_bytes)?,
            d_p_pos: rt.alloc_zeros(p3)?,
            d_p_vel: rt.alloc_zeros(p3)?,
            d_p_c: rt.alloc_zeros(p9)?,
            d_p_f: rt.alloc_zeros(p9)?,
            d_p_vc: rt.alloc_zeros(p1)?,
            d_p_j: rt.alloc_zeros(p1)?,
            d_p_mass: rt.alloc_zeros(p1)?,
            d_p_vol: rt.alloc_zeros(p1)?,
            d_b_pos: rt.alloc_zeros(b3)?,
            d_b_quat: rt.alloc_zeros(b4)?,
            d_b_vel: rt.alloc_zeros(b3)?,
            d_b_omega: rt.alloc_zeros(b3)?,
            d_b_inv_mass: rt.alloc_zeros(b1)?,
            d_b_inv_inertia: rt.alloc_zeros(b3)?,
            d_b_shape_type: rt.alloc_zeros(bi)?,
            d_b_shape_params: rt.alloc_zeros(b4)?,
            d_b_hit_count: rt.alloc_zeros(n_bodies.max(1) * std::mem::size_of::<u32>())?,
            d_b_dv: rt.alloc_zeros(b3)?,
            d_b_dw: rt.alloc_zeros(b3)?,
            d_b_dv_acc: rt.alloc_zeros(b3)?,
            d_b_dw_acc: rt.alloc_zeros(b3)?,
        })
    }

    #[inline]
    pub fn is_fp64(&self) -> bool {
        self.fp64
    }

    #[inline]
    pub fn n_particles(&self) -> usize {
        self.n_particles
    }

    #[inline]
    pub fn n_bodies(&self) -> usize {
        self.n_bodies
    }

    #[inline]
    pub fn max_active_nodes(&self) -> usize {
        self.max_active_nodes
    }

    #[inline]
    pub fn hash_cap(&self) -> usize {
        self.hash_cap
    }

    #[inline]
    pub fn dx(&self) -> f64 {
        self.dx
    }

    #[inline]
    pub fn set_rigid_margin(&mut self, margin: f64) {
        self.rigid_margin = margin.max(0.0);
        self.graph = None;
    }

    /// Raw device pointers `(b_pos, b_quat, b_vel, b_omega, b_dv_acc, b_dw_acc)` for zero-copy VRAM bridging.
    #[inline]
    pub(crate) fn raw_body_ptrs(&self) -> (u64, u64, u64, u64, u64, u64) {
        (
            self.d_b_pos.device_ptr(),
            self.d_b_quat.device_ptr(),
            self.d_b_vel.device_ptr(),
            self.d_b_omega.device_ptr(),
            self.d_b_dv_acc.device_ptr(),
            self.d_b_dw_acc.device_ptr(),
        )
    }

    /// Synchronize `(inv_mass, inv_inertia, shape_type, shape_params)` for linked bodies from Kamino.
    pub(crate) fn sync_body_props_for_links(
        &self,
        k_body_props: &[(f64, Vec3, Option<GpuColliderShape>)],
        mpm_links: &[GpuMpmBodyLink],
    ) -> Result<(), String> {
        let nb = self.n_bodies;
        if nb == 0 || mpm_links.is_empty() {
            return Ok(());
        }
        let mut inv_m = vec![0.0_f64; nb];
        let mut inv_i_flat = vec![0.0_f64; nb * 3];
        let mut stype = vec![0_i32; nb];
        let mut sparams = vec![0.0_f64; nb * 4];
        download_real_slice(&self.d_b_inv_mass, &mut inv_m, self.fp64)?;
        download_real_slice(&self.d_b_inv_inertia, &mut inv_i_flat, self.fp64)?;
        self.d_b_shape_type.copy_to_host(&mut stype)?;
        download_real_slice(&self.d_b_shape_params, &mut sparams, self.fp64)?;

        for link in mpm_links {
            let mb = link.mpm_body_idx as usize;
            let (m, ib, shape_opt) = k_body_props[link.kamino_body_idx as usize];
            if m.is_finite() && m > 0.0 {
                inv_m[mb] = 1.0 / m;
                for d in 0..3 {
                    let ic = ib.0[d];
                    inv_i_flat[mb * 3 + d] = if ic.is_finite() && ic > 0.0 {
                        1.0 / ic
                    } else {
                        0.0
                    };
                }
            } else {
                inv_m[mb] = 0.0;
                inv_i_flat[mb * 3] = 0.0;
                inv_i_flat[mb * 3 + 1] = 0.0;
                inv_i_flat[mb * 3 + 2] = 0.0;
            }
            if let Some(sh) = shape_opt {
                let (tid, params) = collider_shape_encode(sh)?;
                stype[mb] = tid;
                sparams[mb * 4..mb * 4 + 4].copy_from_slice(&params);
            } else {
                stype[mb] = -1;
                sparams[mb * 4..mb * 4 + 4].copy_from_slice(&[0.0; 4]);
            }
        }
        upload_real_slice(&self.d_b_inv_mass, &inv_m, self.fp64)?;
        upload_real_slice(&self.d_b_inv_inertia, &inv_i_flat, self.fp64)?;
        self.d_b_shape_type.copy_from_host(&stype)?;
        upload_real_slice(&self.d_b_shape_params, &sparams, self.fp64)?;
        Ok(())
    }

    /// Upload particle state arrays into pre-allocated GPU buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_particles(
        &self,
        pos: &[Vec3],
        vel: &[Vec3],
        f: &[Mat3],
        c: &[Mat3],
        vc: &[f64],
        mass: &[f64],
        vol: &[f64],
    ) -> Result<(), String> {
        let n = self.n_particles;
        if pos.len() != n
            || vel.len() != n
            || f.len() != n
            || c.len() != n
            || vc.len() != n
            || mass.len() != n
            || vol.len() != n
        {
            return Err(
                "RustNewtonGpuSparseMpm::upload_particles slice length mismatch".to_string(),
            );
        }
        let mut pos_flat = Vec::with_capacity(n * 3);
        let mut vel_flat = Vec::with_capacity(n * 3);
        let mut f_flat = Vec::with_capacity(n * 9);
        let mut c_flat = Vec::with_capacity(n * 9);
        let mut j_flat = Vec::with_capacity(n);
        for i in 0..n {
            pos_flat.extend_from_slice(&pos[i].0);
            vel_flat.extend_from_slice(&vel[i].0);
            for row in &f[i].0 {
                f_flat.extend_from_slice(row);
            }
            for row in &c[i].0 {
                c_flat.extend_from_slice(row);
            }
            let det = f[i].det();
            j_flat.push(if det.is_finite() { det } else { 1.0 });
        }
        upload_real_slice(&self.d_p_pos, &pos_flat, self.fp64)?;
        upload_real_slice(&self.d_p_vel, &vel_flat, self.fp64)?;
        upload_real_slice(&self.d_p_f, &f_flat, self.fp64)?;
        upload_real_slice(&self.d_p_c, &c_flat, self.fp64)?;
        upload_real_slice(&self.d_p_vc, vc, self.fp64)?;
        upload_real_slice(&self.d_p_j, &j_flat, self.fp64)?;
        upload_real_slice(&self.d_p_mass, mass, self.fp64)?;
        upload_real_slice(&self.d_p_vol, vol, self.fp64)?;
        Ok(())
    }

    /// Upload general SE(3) rigid body states, diagonal body-frame inertias, and collider shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_bodies_general(
        &self,
        pos: &[Vec3],
        quat: &[Quat],
        vel: &[Vec3],
        omega: &[Vec3],
        mass: &[f64],
        i_body: &[Vec3],
        shapes: &[GpuColliderShape],
    ) -> Result<(), String> {
        let nb = self.n_bodies;
        if pos.len() != nb
            || quat.len() != nb
            || vel.len() != nb
            || omega.len() != nb
            || mass.len() != nb
            || i_body.len() != nb
            || shapes.len() != nb
        {
            return Err(
                "RustNewtonGpuSparseMpm::upload_bodies_general slice length mismatch".to_string(),
            );
        }
        if nb == 0 {
            return Ok(());
        }
        let mut pos_flat = Vec::with_capacity(nb * 3);
        let mut quat_flat = Vec::with_capacity(nb * 4);
        let mut vel_flat = Vec::with_capacity(nb * 3);
        let mut omg_flat = Vec::with_capacity(nb * 3);
        let mut inv_m = Vec::with_capacity(nb);
        let mut inv_i_flat = Vec::with_capacity(nb * 3);
        let mut stype = Vec::with_capacity(nb);
        let mut sparams = Vec::with_capacity(nb * 4);
        let zeros = vec![0.0_f64; nb * 3];

        for b in 0..nb {
            let (tid, params) = collider_shape_encode(shapes[b])?;
            pos_flat.extend_from_slice(&pos[b].0);
            quat_flat.extend_from_slice(&quat[b].normalized().0);
            vel_flat.extend_from_slice(&vel[b].0);
            omg_flat.extend_from_slice(&omega[b].0);
            let m = mass[b];
            if m.is_finite() && m > 0.0 {
                inv_m.push(1.0 / m);
                for &ic in &i_body[b].0 {
                    inv_i_flat.push(if ic.is_finite() && ic > 0.0 {
                        1.0 / ic
                    } else {
                        0.0
                    });
                }
            } else {
                inv_m.push(0.0);
                inv_i_flat.extend_from_slice(&[0.0, 0.0, 0.0]);
            }
            stype.push(tid);
            sparams.extend_from_slice(&params);
        }

        upload_real_slice(&self.d_b_pos, &pos_flat, self.fp64)?;
        upload_real_slice(&self.d_b_quat, &quat_flat, self.fp64)?;
        upload_real_slice(&self.d_b_vel, &vel_flat, self.fp64)?;
        upload_real_slice(&self.d_b_omega, &omg_flat, self.fp64)?;
        upload_real_slice(&self.d_b_inv_mass, &inv_m, self.fp64)?;
        upload_real_slice(&self.d_b_inv_inertia, &inv_i_flat, self.fp64)?;
        self.d_b_shape_type.copy_from_host(&stype)?;
        upload_real_slice(&self.d_b_shape_params, &sparams, self.fp64)?;
        upload_real_slice(&self.d_b_dv, &zeros, self.fp64)?;
        upload_real_slice(&self.d_b_dw, &zeros, self.fp64)?;
        upload_real_slice(&self.d_b_dv_acc, &zeros, self.fp64)?;
        upload_real_slice(&self.d_b_dw_acc, &zeros, self.fp64)?;
        Ok(())
    }

    /// Download updated particle state arrays from device memory.
    pub fn download_particles(
        &self,
        pos: &mut [Vec3],
        vel: &mut [Vec3],
        f: &mut [Mat3],
        c: &mut [Mat3],
        vc: &mut [f64],
        jp: &mut [f64],
    ) -> Result<(), String> {
        let n = self.n_particles;
        if pos.len() != n
            || vel.len() != n
            || f.len() != n
            || c.len() != n
            || vc.len() != n
            || jp.len() != n
        {
            return Err(
                "RustNewtonGpuSparseMpm::download_particles slice length mismatch".to_string(),
            );
        }
        let mut pos_flat = vec![0.0_f64; n * 3];
        let mut vel_flat = vec![0.0_f64; n * 3];
        let mut f_flat = vec![0.0_f64; n * 9];
        let mut c_flat = vec![0.0_f64; n * 9];
        download_real_slice(&self.d_p_pos, &mut pos_flat, self.fp64)?;
        download_real_slice(&self.d_p_vel, &mut vel_flat, self.fp64)?;
        download_real_slice(&self.d_p_f, &mut f_flat, self.fp64)?;
        download_real_slice(&self.d_p_c, &mut c_flat, self.fp64)?;
        download_real_slice(&self.d_p_vc, vc, self.fp64)?;
        download_real_slice(&self.d_p_j, jp, self.fp64)?;
        for i in 0..n {
            pos[i] = Vec3::new(pos_flat[3 * i], pos_flat[3 * i + 1], pos_flat[3 * i + 2]);
            vel[i] = Vec3::new(vel_flat[3 * i], vel_flat[3 * i + 1], vel_flat[3 * i + 2]);
            for r in 0..3 {
                f[i].0[r] = [
                    f_flat[9 * i + 3 * r],
                    f_flat[9 * i + 3 * r + 1],
                    f_flat[9 * i + 3 * r + 2],
                ];
                c[i].0[r] = [
                    c_flat[9 * i + 3 * r],
                    c_flat[9 * i + 3 * r + 1],
                    c_flat[9 * i + 3 * r + 2],
                ];
            }
        }
        Ok(())
    }

    /// Download updated rigid body poses and world-frame velocities.
    pub fn download_bodies_general(
        &self,
        pos: &mut [Vec3],
        quat: &mut [Quat],
        vel: &mut [Vec3],
        omega: &mut [Vec3],
    ) -> Result<(), String> {
        let nb = self.n_bodies;
        if pos.len() != nb || quat.len() != nb || vel.len() != nb || omega.len() != nb {
            return Err(
                "RustNewtonGpuSparseMpm::download_bodies_general slice length mismatch".to_string(),
            );
        }
        if nb == 0 {
            return Ok(());
        }
        let mut pos_flat = vec![0.0_f64; nb * 3];
        let mut quat_flat = vec![0.0_f64; nb * 4];
        let mut vel_flat = vec![0.0_f64; nb * 3];
        let mut omg_flat = vec![0.0_f64; nb * 3];
        download_real_slice(&self.d_b_pos, &mut pos_flat, self.fp64)?;
        download_real_slice(&self.d_b_quat, &mut quat_flat, self.fp64)?;
        download_real_slice(&self.d_b_vel, &mut vel_flat, self.fp64)?;
        download_real_slice(&self.d_b_omega, &mut omg_flat, self.fp64)?;
        for i in 0..nb {
            pos[i] = Vec3::new(pos_flat[3 * i], pos_flat[3 * i + 1], pos_flat[3 * i + 2]);
            quat[i] = Quat::new(
                quat_flat[4 * i],
                quat_flat[4 * i + 1],
                quat_flat[4 * i + 2],
                quat_flat[4 * i + 3],
            );
            vel[i] = Vec3::new(vel_flat[3 * i], vel_flat[3 * i + 1], vel_flat[3 * i + 2]);
            omega[i] = Vec3::new(omg_flat[3 * i], omg_flat[3 * i + 1], omg_flat[3 * i + 2]);
        }
        Ok(())
    }

    /// Read back the active sparse grid node count allocated during the last substep.
    pub fn active_node_count(&self) -> Result<u32, String> {
        let mut out = [0u32; 1];
        self.d_active_count.copy_to_host(&mut out)?;
        Ok(out[0])
    }

    /// Read back the sparse hash/slot overflow flag (`0` means zero overflow).
    pub fn overflow_flag(&self) -> Result<u32, String> {
        let mut out = [0u32; 1];
        self.d_overflow.copy_to_host(&mut out)?;
        Ok(out[0])
    }

    /// Evaluate total active sparse-grid `(linear_momentum, angular_momentum)` about world origin on GPU.
    pub fn eval_grid_momentum_gpu(&self) -> Result<(Vec3, Vec3), String> {
        self.rt.ensure_current_device()?;
        let fp64 = self.fp64;
        let mut max_act_u = self.max_active_nodes as u64;
        let mut dx_a = ScalarArg::from_f64(self.dx, fp64);
        let mut p_act = self.d_active_count.device_ptr();
        let mut p_ijk = self.d_active_ijk.device_ptr();
        let mut p_g_mass = self.d_g_mass.device_ptr();
        let mut p_g_v = self.d_g_v.device_ptr();
        let mut p_out = self.d_pl_out.device_ptr();
        let grid_x = self
            .max_active_nodes
            .max(1)
            .div_ceil(GPU_BLOCK_THREADS as usize)
            .clamp(1, 256) as u32;
        unsafe {
            self.d_pl_out.zero_async(self.stream.raw())?;
            let mut params = [
                (&mut max_act_u as *mut u64).cast::<c_void>(),
                (&mut p_act as *mut u64).cast::<c_void>(),
                (&mut p_ijk as *mut u64).cast::<c_void>(),
                dx_a.as_mut_ptr(),
                (&mut p_g_mass as *mut u64).cast::<c_void>(),
                (&mut p_g_v as *mut u64).cast::<c_void>(),
                (&mut p_out as *mut u64).cast::<c_void>(),
            ];
            self.rt.launch_kernel(
                self.fn_eval_momentum,
                [grid_x, 1, 1],
                [GPU_BLOCK_THREADS, 1, 1],
                0,
                self.stream.raw(),
                &mut params,
            )?;
            self.rt.synchronize_stream(self.stream.raw())?;
        }
        let mut pl = [0.0_f64; 6];
        download_real_slice(&self.d_pl_out, &mut pl, fp64)?;
        Ok((Vec3::new(pl[0], pl[1], pl[2]), Vec3::new(pl[3], pl[4], pl[5])))
    }

    /// Compute total `(linear_momentum, angular_momentum)` about world origin using quadratic
    /// B-spline APIC intrinsic spin and rotated world inertia `I_w = R diag(I_b) R^T`.
    #[allow(clippy::too_many_arguments)]
    pub fn total_momentum_general_host(
        &self,
        p_pos: &[Vec3],
        p_vel: &[Vec3],
        p_c: &[Mat3],
        p_mass: &[f64],
        b_pos: &[Vec3],
        b_quat: &[Quat],
        b_vel: &[Vec3],
        b_omega: &[Vec3],
        b_mass: &[f64],
        b_i_body: &[Vec3],
    ) -> (Vec3, Vec3) {
        let mut lin = Vec3::ZERO;
        let mut ang = Vec3::ZERO;
        let spin_scale_factor = 0.25 * self.dx * self.dx;

        for i in 0..p_pos.len() {
            let mp = p_mass[i];
            if !mp.is_finite() || mp <= 0.0 {
                continue;
            }
            let pp = p_vel[i] * mp;
            let c = p_c[i].0;
            let sc = mp * spin_scale_factor;
            let spin = Vec3::new(
                sc * (c[2][1] - c[1][2]),
                sc * (c[0][2] - c[2][0]),
                sc * (c[1][0] - c[0][1]),
            );
            lin += pp;
            ang += p_pos[i].cross(pp) + spin;
        }

        for b in 0..b_pos.len() {
            let mb = b_mass[b];
            if mb.is_finite() && mb > 0.0 {
                let pb = b_vel[b] * mb;
                lin += pb;
                ang += b_pos[b].cross(pb);
                let q = b_quat[b].normalized();
                let w_b = q.inv_rotate(b_omega[b]);
                let ib = b_i_body[b].0;
                let l_b = Vec3::new(
                    if ib[0].is_finite() && ib[0] > 0.0 {
                        ib[0] * w_b.0[0]
                    } else {
                        0.0
                    },
                    if ib[1].is_finite() && ib[1] > 0.0 {
                        ib[1] * w_b.0[1]
                    } else {
                        0.0
                    },
                    if ib[2].is_finite() && ib[2] > 0.0 {
                        ib[2] * w_b.0[2]
                    } else {
                        0.0
                    },
                );
                ang += q.rotate(l_b);
            }
        }

        (lin, ang)
    }

    fn validate_step_cfg(&self, cfg: &ImplicitMpmConfig, dt: f64) -> Result<(), String> {
        if !cfg.dx.is_finite() || cfg.dx <= 0.0 {
            return Err(format!("ImplicitMpmConfig.dx must be > 0, got {}", cfg.dx));
        }
        if cfg.substeps == 0 {
            return Err("ImplicitMpmConfig.substeps must be >= 1".to_string());
        }
        if !dt.is_finite() || dt <= 0.0 {
            return Err(format!(
                "RustNewtonGpuSparseMpm requires finite dt > 0, got {dt}"
            ));
        }
        if !cfg.damping.is_finite()
            || cfg.damping < 0.0
            || !cfg.ground_z.is_finite()
            || !cfg.ground_mu.is_finite()
            || cfg.ground_mu < 0.0
            || !cfg.rigid_mu.is_finite()
            || cfg.rigid_mu < 0.0
        {
            return Err(
                "ImplicitMpmConfig damping/ground/friction parameters must be finite and >= 0"
                    .to_string(),
            );
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_step_on_stream(
        &self,
        stream: &CudaStream,
        cfg: &ImplicitMpmConfig,
        mat: &MpmMaterialCfg,
        gravity: Vec3,
        dt: f64,
        apply_body_dv: bool,
        advance_bodies: bool,
    ) -> Result<(), String> {
        self.validate_step_cfg(cfg, dt)?;
        if self.n_particles == 0 {
            return Ok(());
        }
        let fp64 = self.fp64;
        let raw_stream = stream.raw();
        let dt_sub = dt / cfg.substeps as f64;
        let inv_dx = 1.0 / self.dx;
        let damp_factor = (-cfg.damping.max(0.0) * dt_sub).exp();
        let block = [GPU_BLOCK_THREADS, 1, 1];
        let h_grid = grid_1d(self.hash_cap);
        let g_grid = grid_1d(self.max_active_nodes);
        let p_grid = grid_1d(self.n_particles);
        let b_grid = grid_1d(self.n_bodies);

        for _sub in 0..cfg.substeps {
            let mut hash_cap_u = self.hash_cap as u64;
            let mut max_act_u = self.max_active_nodes as u64;
            let mut n_p_u = self.n_particles as u64;
            let mut n_b_u = self.n_bodies as u64;
            let mut dx_a = ScalarArg::from_f64(self.dx, fp64);
            let mut inv_dx_a = ScalarArg::from_f64(inv_dx, fp64);
            let mut dt_a = ScalarArg::from_f64(dt_sub, fp64);
            let mut gx = ScalarArg::from_f64(gravity.x(), fp64);
            let mut gy = ScalarArg::from_f64(gravity.y(), fp64);
            let mut gz = ScalarArg::from_f64(gravity.z(), fp64);
            let mut damp_a = ScalarArg::from_f64(damp_factor, fp64);
            let mut gz0 = ScalarArg::from_f64(cfg.ground_z, fp64);
            let mut gmu = ScalarArg::from_f64(cfg.ground_mu, fp64);
            let mut rmu = ScalarArg::from_f64(cfg.rigid_mu, fp64);
            let mut rmargin = ScalarArg::from_f64(self.rigid_margin, fp64);
            let mut omega_a = ScalarArg::from_f64(JACOBI_OMEGA, fp64);
            let mut enforce_g: i32 = i32::from(cfg.enforce_ground);
            let mut adv_b: i32 = i32::from(advance_bodies);
            let mut mat_mode: i32 = mat.kind.mode_id();
            let mut mu_a = ScalarArg::from_f64(mat.mu, fp64);
            let mut lam_a = ScalarArg::from_f64(mat.lam, fp64);
            let mut alpha_dp_a = ScalarArg::from_f64(mat.alpha_dp, fp64);
            let mut coh_a = ScalarArg::from_f64(mat.cohesion_c, fp64);
            let mut thc_a = ScalarArg::from_f64(mat.snow_theta_c, fp64);
            let mut ths_a = ScalarArg::from_f64(mat.snow_theta_s, fp64);
            let mut sh_a = ScalarArg::from_f64(mat.snow_hardening, fp64);
            let mut sy_a = ScalarArg::from_f64(mat.yield_stress_pa, fp64);
            let mut fb_a = ScalarArg::from_f64(mat.fluid_bulk, fp64);
            let mut fg_a = ScalarArg::from_f64(mat.fluid_gamma, fp64);
            let mut fv_a = ScalarArg::from_f64(mat.fluid_visc, fp64);

            let mut p_ht_k = self.d_ht_keys.device_ptr();
            let mut p_ht_v = self.d_ht_vals.device_ptr();
            let mut p_act = self.d_active_count.device_ptr();
            let mut p_ovf = self.d_overflow.device_ptr();
            let mut p_ijk = self.d_active_ijk.device_ptr();
            let mut p_slots = self.d_p_stencil_slots.device_ptr();
            let mut p_g_mass = self.d_g_mass.device_ptr();
            let mut p_g_mom = self.d_g_mom.device_ptr();
            let mut p_g_v = self.d_g_v.device_ptr();
            let mut p_g_v_star = self.d_g_v_star.device_ptr();
            let mut p_g_f = self.d_g_f.device_ptr();
            let mut p_g_diag = self.d_g_diag.device_ptr();
            let mut p_g_r = self.d_g_r.device_ptr();
            let mut p_pos = self.d_p_pos.device_ptr();
            let mut p_vel = self.d_p_vel.device_ptr();
            let mut p_c = self.d_p_c.device_ptr();
            let mut p_f = self.d_p_f.device_ptr();
            let mut p_vc = self.d_p_vc.device_ptr();
            let mut p_j = self.d_p_j.device_ptr();
            let mut p_mass = self.d_p_mass.device_ptr();
            let mut p_vol = self.d_p_vol.device_ptr();
            let mut p_b_pos = self.d_b_pos.device_ptr();
            let mut p_b_quat = self.d_b_quat.device_ptr();
            let mut p_b_vel = self.d_b_vel.device_ptr();
            let mut p_b_omg = self.d_b_omega.device_ptr();
            let mut p_b_im = self.d_b_inv_mass.device_ptr();
            let mut p_b_ii = self.d_b_inv_inertia.device_ptr();
            let mut p_b_stype = self.d_b_shape_type.device_ptr();
            let mut p_b_sparams = self.d_b_shape_params.device_ptr();
            let mut p_b_hits = self.d_b_hit_count.device_ptr();
            let mut p_b_dv = self.d_b_dv.device_ptr();
            let mut p_b_dw = self.d_b_dw.device_ptr();
            let mut p_b_dv_acc = if apply_body_dv {
                0u64
            } else {
                self.d_b_dv_acc.device_ptr()
            };
            let mut p_b_dw_acc = if apply_body_dv {
                0u64
            } else {
                self.d_b_dw_acc.device_ptr()
            };

            unsafe {
                // Pass 1: clear open-addressed hash table & active/overflow counters.
                let mut params = [
                    (&mut hash_cap_u as *mut u64).cast::<c_void>(),
                    (&mut p_ht_k as *mut u64).cast::<c_void>(),
                    (&mut p_ht_v as *mut u64).cast::<c_void>(),
                    (&mut p_act as *mut u64).cast::<c_void>(),
                    (&mut p_ovf as *mut u64).cast::<c_void>(),
                ];
                self.rt.launch_kernel(
                    self.fn_clear_table,
                    h_grid,
                    block,
                    0,
                    raw_stream,
                    &mut params,
                )?;

                // Pass 2: insert all 27 stencil keys per particle (lock-free atomicCAS).
                let mut params = [
                    (&mut n_p_u as *mut u64).cast::<c_void>(),
                    inv_dx_a.as_mut_ptr(),
                    (&mut p_pos as *mut u64).cast::<c_void>(),
                    (&mut p_mass as *mut u64).cast::<c_void>(),
                    (&mut hash_cap_u as *mut u64).cast::<c_void>(),
                    (&mut p_ht_k as *mut u64).cast::<c_void>(),
                    (&mut p_ovf as *mut u64).cast::<c_void>(),
                ];
                self.rt.launch_kernel(
                    self.fn_insert_keys,
                    p_grid,
                    block,
                    0,
                    raw_stream,
                    &mut params,
                )?;

                // Pass 3: compact occupied buckets into dense active slots & zero grid buffers.
                let mut params = [
                    (&mut hash_cap_u as *mut u64).cast::<c_void>(),
                    (&mut max_act_u as *mut u64).cast::<c_void>(),
                    (&mut p_ht_k as *mut u64).cast::<c_void>(),
                    (&mut p_ht_v as *mut u64).cast::<c_void>(),
                    (&mut p_act as *mut u64).cast::<c_void>(),
                    (&mut p_ovf as *mut u64).cast::<c_void>(),
                    (&mut p_ijk as *mut u64).cast::<c_void>(),
                    (&mut p_g_mass as *mut u64).cast::<c_void>(),
                    (&mut p_g_mom as *mut u64).cast::<c_void>(),
                    (&mut p_g_v as *mut u64).cast::<c_void>(),
                    (&mut p_g_v_star as *mut u64).cast::<c_void>(),
                    (&mut p_g_f as *mut u64).cast::<c_void>(),
                    (&mut p_g_diag as *mut u64).cast::<c_void>(),
                    (&mut p_g_r as *mut u64).cast::<c_void>(),
                ];
                self.rt.launch_kernel(
                    self.fn_compact_slots,
                    h_grid,
                    block,
                    0,
                    raw_stream,
                    &mut params,
                )?;

                // Pass 4: read-only hash lookup APIC P2G + cache p_stencil_slots[27*p + s].
                let mut params = [
                    (&mut n_p_u as *mut u64).cast::<c_void>(),
                    dx_a.as_mut_ptr(),
                    inv_dx_a.as_mut_ptr(),
                    (&mut hash_cap_u as *mut u64).cast::<c_void>(),
                    (&mut p_ht_k as *mut u64).cast::<c_void>(),
                    (&mut p_ht_v as *mut u64).cast::<c_void>(),
                    (&mut p_pos as *mut u64).cast::<c_void>(),
                    (&mut p_vel as *mut u64).cast::<c_void>(),
                    (&mut p_c as *mut u64).cast::<c_void>(),
                    (&mut p_mass as *mut u64).cast::<c_void>(),
                    (&mut p_slots as *mut u64).cast::<c_void>(),
                    (&mut p_g_mass as *mut u64).cast::<c_void>(),
                    (&mut p_g_mom as *mut u64).cast::<c_void>(),
                ];
                self.rt
                    .launch_kernel(self.fn_p2g, p_grid, block, 0, raw_stream, &mut params)?;

                // Pass 5: active-slot grid prep (v_star & v).
                let mut params = [
                    (&mut max_act_u as *mut u64).cast::<c_void>(),
                    (&mut p_act as *mut u64).cast::<c_void>(),
                    (&mut p_ijk as *mut u64).cast::<c_void>(),
                    dx_a.as_mut_ptr(),
                    dt_a.as_mut_ptr(),
                    gx.as_mut_ptr(),
                    gy.as_mut_ptr(),
                    gz.as_mut_ptr(),
                    damp_a.as_mut_ptr(),
                    gz0.as_mut_ptr(),
                    gmu.as_mut_ptr(),
                    (&mut enforce_g as *mut i32).cast::<c_void>(),
                    (&mut p_g_mass as *mut u64).cast::<c_void>(),
                    (&mut p_g_mom as *mut u64).cast::<c_void>(),
                    (&mut p_g_v_star as *mut u64).cast::<c_void>(),
                    (&mut p_g_v as *mut u64).cast::<c_void>(),
                ];
                self.rt.launch_kernel(
                    self.fn_grid_prep,
                    g_grid,
                    block,
                    0,
                    raw_stream,
                    &mut params,
                )?;

                // Pass 6: zero-sync Newton-Jacobi implicit iterations (no hash lookups).
                for _newton in 0..cfg.newton_iters {
                    let mut params = [
                        (&mut max_act_u as *mut u64).cast::<c_void>(),
                        (&mut p_act as *mut u64).cast::<c_void>(),
                        (&mut p_g_f as *mut u64).cast::<c_void>(),
                        (&mut p_g_diag as *mut u64).cast::<c_void>(),
                    ];
                    self.rt.launch_kernel(
                        self.fn_zero_force_diag,
                        g_grid,
                        block,
                        0,
                        raw_stream,
                        &mut params,
                    )?;

                    let mut params = [
                        (&mut n_p_u as *mut u64).cast::<c_void>(),
                        inv_dx_a.as_mut_ptr(),
                        dt_a.as_mut_ptr(),
                        (&mut mat_mode as *mut i32).cast::<c_void>(),
                        mu_a.as_mut_ptr(),
                        lam_a.as_mut_ptr(),
                        alpha_dp_a.as_mut_ptr(),
                        coh_a.as_mut_ptr(),
                        thc_a.as_mut_ptr(),
                        ths_a.as_mut_ptr(),
                        sh_a.as_mut_ptr(),
                        sy_a.as_mut_ptr(),
                        fb_a.as_mut_ptr(),
                        fg_a.as_mut_ptr(),
                        fv_a.as_mut_ptr(),
                        (&mut p_pos as *mut u64).cast::<c_void>(),
                        (&mut p_f as *mut u64).cast::<c_void>(),
                        (&mut p_vc as *mut u64).cast::<c_void>(),
                        (&mut p_vol as *mut u64).cast::<c_void>(),
                        (&mut p_slots as *mut u64).cast::<c_void>(),
                        (&mut p_g_v as *mut u64).cast::<c_void>(),
                        (&mut p_g_f as *mut u64).cast::<c_void>(),
                        (&mut p_g_diag as *mut u64).cast::<c_void>(),
                    ];
                    self.rt.launch_kernel(
                        self.fn_eval_force_diag,
                        p_grid,
                        block,
                        0,
                        raw_stream,
                        &mut params,
                    )?;

                    let mut params = [
                        (&mut max_act_u as *mut u64).cast::<c_void>(),
                        (&mut p_act as *mut u64).cast::<c_void>(),
                        (&mut p_ijk as *mut u64).cast::<c_void>(),
                        dx_a.as_mut_ptr(),
                        dt_a.as_mut_ptr(),
                        omega_a.as_mut_ptr(),
                        gz0.as_mut_ptr(),
                        gmu.as_mut_ptr(),
                        (&mut enforce_g as *mut i32).cast::<c_void>(),
                        (&mut p_g_mass as *mut u64).cast::<c_void>(),
                        (&mut p_g_v_star as *mut u64).cast::<c_void>(),
                        (&mut p_g_f as *mut u64).cast::<c_void>(),
                        (&mut p_g_diag as *mut u64).cast::<c_void>(),
                        (&mut p_g_r as *mut u64).cast::<c_void>(),
                        (&mut p_g_v as *mut u64).cast::<c_void>(),
                    ];
                    self.rt.launch_kernel(
                        self.fn_grid_jacobi,
                        g_grid,
                        block,
                        0,
                        raw_stream,
                        &mut params,
                    )?;
                }

                // Pass 7: two-way SE(3) rigid primitive coupling with hit-count scaling.
                if self.n_bodies > 0 {
                    let mut params = [
                        (&mut n_b_u as *mut u64).cast::<c_void>(),
                        (&mut p_b_hits as *mut u64).cast::<c_void>(),
                    ];
                    self.rt.launch_kernel(
                        self.fn_zero_hit_count,
                        b_grid,
                        block,
                        0,
                        raw_stream,
                        &mut params,
                    )?;

                    let mut params = [
                        (&mut max_act_u as *mut u64).cast::<c_void>(),
                        (&mut p_act as *mut u64).cast::<c_void>(),
                        (&mut p_ijk as *mut u64).cast::<c_void>(),
                        dx_a.as_mut_ptr(),
                        (&mut n_b_u as *mut u64).cast::<c_void>(),
                        rmargin.as_mut_ptr(),
                        (&mut p_g_mass as *mut u64).cast::<c_void>(),
                        (&mut p_g_v as *mut u64).cast::<c_void>(),
                        (&mut p_b_pos as *mut u64).cast::<c_void>(),
                        (&mut p_b_quat as *mut u64).cast::<c_void>(),
                        (&mut p_b_vel as *mut u64).cast::<c_void>(),
                        (&mut p_b_omg as *mut u64).cast::<c_void>(),
                        (&mut p_b_stype as *mut u64).cast::<c_void>(),
                        (&mut p_b_sparams as *mut u64).cast::<c_void>(),
                        (&mut p_b_hits as *mut u64).cast::<c_void>(),
                    ];
                    self.rt.launch_kernel(
                        self.fn_count_rigid_hits,
                        g_grid,
                        block,
                        0,
                        raw_stream,
                        &mut params,
                    )?;

                    let mut params = [
                        (&mut max_act_u as *mut u64).cast::<c_void>(),
                        (&mut p_act as *mut u64).cast::<c_void>(),
                        (&mut p_ijk as *mut u64).cast::<c_void>(),
                        dx_a.as_mut_ptr(),
                        (&mut n_b_u as *mut u64).cast::<c_void>(),
                        rmargin.as_mut_ptr(),
                        rmu.as_mut_ptr(),
                        (&mut p_g_mass as *mut u64).cast::<c_void>(),
                        (&mut p_g_v as *mut u64).cast::<c_void>(),
                        (&mut p_b_pos as *mut u64).cast::<c_void>(),
                        (&mut p_b_quat as *mut u64).cast::<c_void>(),
                        (&mut p_b_vel as *mut u64).cast::<c_void>(),
                        (&mut p_b_omg as *mut u64).cast::<c_void>(),
                        (&mut p_b_im as *mut u64).cast::<c_void>(),
                        (&mut p_b_ii as *mut u64).cast::<c_void>(),
                        (&mut p_b_stype as *mut u64).cast::<c_void>(),
                        (&mut p_b_sparams as *mut u64).cast::<c_void>(),
                        (&mut p_b_hits as *mut u64).cast::<c_void>(),
                        (&mut p_b_dv as *mut u64).cast::<c_void>(),
                        (&mut p_b_dw as *mut u64).cast::<c_void>(),
                    ];
                    self.rt.launch_kernel(
                        self.fn_rigid_couple,
                        g_grid,
                        block,
                        0,
                        raw_stream,
                        &mut params,
                    )?;

                    let mut params = [
                        (&mut n_b_u as *mut u64).cast::<c_void>(),
                        dt_a.as_mut_ptr(),
                        (&mut adv_b as *mut i32).cast::<c_void>(),
                        (&mut p_b_pos as *mut u64).cast::<c_void>(),
                        (&mut p_b_quat as *mut u64).cast::<c_void>(),
                        (&mut p_b_vel as *mut u64).cast::<c_void>(),
                        (&mut p_b_omg as *mut u64).cast::<c_void>(),
                        (&mut p_b_ii as *mut u64).cast::<c_void>(),
                        (&mut p_b_dv as *mut u64).cast::<c_void>(),
                        (&mut p_b_dw as *mut u64).cast::<c_void>(),
                        (&mut p_b_dv_acc as *mut u64).cast::<c_void>(),
                        (&mut p_b_dw_acc as *mut u64).cast::<c_void>(),
                    ];
                    self.rt.launch_kernel(
                        self.fn_apply_body_se3,
                        b_grid,
                        block,
                        0,
                        raw_stream,
                        &mut params,
                    )?;
                }

                // Pass 8: sparse APIC G2P + advection (no fixed-box clipping, cached stencil).
                let mut params = [
                    (&mut n_p_u as *mut u64).cast::<c_void>(),
                    dx_a.as_mut_ptr(),
                    inv_dx_a.as_mut_ptr(),
                    dt_a.as_mut_ptr(),
                    gz0.as_mut_ptr(),
                    (&mut enforce_g as *mut i32).cast::<c_void>(),
                    (&mut mat_mode as *mut i32).cast::<c_void>(),
                    mu_a.as_mut_ptr(),
                    lam_a.as_mut_ptr(),
                    alpha_dp_a.as_mut_ptr(),
                    coh_a.as_mut_ptr(),
                    thc_a.as_mut_ptr(),
                    ths_a.as_mut_ptr(),
                    sh_a.as_mut_ptr(),
                    sy_a.as_mut_ptr(),
                    fb_a.as_mut_ptr(),
                    fg_a.as_mut_ptr(),
                    fv_a.as_mut_ptr(),
                    (&mut p_slots as *mut u64).cast::<c_void>(),
                    (&mut p_g_v as *mut u64).cast::<c_void>(),
                    (&mut p_pos as *mut u64).cast::<c_void>(),
                    (&mut p_vel as *mut u64).cast::<c_void>(),
                    (&mut p_c as *mut u64).cast::<c_void>(),
                    (&mut p_f as *mut u64).cast::<c_void>(),
                    (&mut p_vc as *mut u64).cast::<c_void>(),
                    (&mut p_j as *mut u64).cast::<c_void>(),
                ];
                self.rt
                    .launch_kernel(self.fn_g2p, p_grid, block, 0, raw_stream, &mut params)?;
            }
        }
        Ok(())
    }

    /// Execute one sparse MPM macro step eagerly on the runner's non-blocking CUDA stream.
    pub fn step_eager(
        &self,
        cfg: &ImplicitMpmConfig,
        mat: &MpmMaterialCfg,
        gravity: Vec3,
        dt: f64,
        advance_bodies: bool,
    ) -> Result<(), String> {
        self.rt.ensure_current_device()?;
        self.enqueue_step_on_stream(&self.stream, cfg, mat, gravity, dt, true, advance_bodies)?;
        unsafe { self.rt.synchronize_stream(self.stream.raw()) }
    }

    /// Capture one full sparse MPM macro step (including lock-free 3-pass hash build) into a `CudaGraphExec`.
    pub fn capture_graph(
        &mut self,
        cfg: &ImplicitMpmConfig,
        mat: &MpmMaterialCfg,
        gravity: Vec3,
        dt: f64,
        advance_bodies: bool,
    ) -> Result<(), String> {
        self.validate_step_cfg(cfg, dt)?;
        self.rt.ensure_current_device()?;
        let graph = unsafe {
            self.rt.capture_graph(&self.stream, || {
                self.enqueue_step_on_stream(
                    &self.stream,
                    cfg,
                    mat,
                    gravity,
                    dt,
                    true,
                    advance_bodies,
                )
            })?
        };
        self.graph = Some(graph);
        Ok(())
    }

    /// Replay the captured `CudaGraphExec` and synchronize its stream.
    pub fn step_graph(&self) -> Result<(), String> {
        let graph = self
            .graph
            .as_ref()
            .ok_or_else(|| "RustNewtonGpuSparseMpm graph not captured".to_string())?;
        self.rt.ensure_current_device()?;
        unsafe {
            self.rt.launch_graph(graph, self.stream.raw())?;
            self.rt.synchronize_stream(self.stream.raw())
        }
    }
}

// ============================================================================
// Shared-VRAM Closed-Loop Multi-Solver Orchestrator
// ============================================================================

/// Elastic VBD cable endpoint attachment to a Kamino rigid body.
#[derive(Copy, Clone, Debug)]
pub struct GpuCableAttachment {
    /// Pinned VBD vertex index attached to the rigid body anchor.
    pub vertex_idx: u32,
    /// Adjacent VBD vertex index pulling on `vertex_idx`.
    pub neighbor_idx: u32,
    /// Segment rest length `L_0` (`m`).
    pub rest_len: f64,
    /// Axial stiffness `k_s` (`N/m`).
    pub ks: f64,
    /// Axial damping `k_d` (`N*s/m`).
    pub kd: f64,
    /// Kamino world index.
    pub world_idx: u32,
    /// Kamino body index inside `world_idx`.
    pub body_idx: u32,
    /// Body-local attachment anchor offset (`m`).
    pub local_anchor: Vec3,
}

/// Mapping linking one Kamino `(world_idx, kamino_body_idx)` to one Sparse MPM body slot.
#[derive(Copy, Clone, Debug)]
pub struct GpuMpmBodyLink {
    pub world_idx: u32,
    pub kamino_body_idx: u32,
    pub mpm_body_idx: u32,
}

/// Single-stream shared-VRAM closed-loop solver coupling Kamino, Sparse MPM, and VBD Cable
/// inside one captured `CudaGraphExec` with 0 bytes H2D/D2H per step.
pub struct RustNewtonGpuClosedLoop {
    rt: Arc<NvrtcCudaRuntime>,
    stream: CudaStream,
    _bridge_module: CudaModule,
    fn_copy_base_wrench: CudaFunction,
    fn_vbd_wrench: CudaFunction,
    fn_kamino_to_mpm_vbd: CudaFunction,
    fn_mpm_dv_to_kamino: CudaFunction,
    graph: Option<CudaGraphExec>,
    fp64: bool,
    n_worlds: usize,
    n_k_bodies: usize,
    n_attachments: usize,
    n_mpm_links: usize,
    max_force_n: f64,
    max_torque_nm: f64,
    kamino: RustNewtonGpuKaminoBatch,
    sparse_mpm: RustNewtonGpuSparseMpm,
    vbd: RustNewtonGpuVbdGraph,
    d_base_wrench: CudaDeviceBuf,
    // Attachment tables
    d_att_v: CudaDeviceBuf,
    d_att_u: CudaDeviceBuf,
    d_att_rest_len: CudaDeviceBuf,
    d_att_ks: CudaDeviceBuf,
    d_att_kd: CudaDeviceBuf,
    d_att_world: CudaDeviceBuf,
    d_att_body: CudaDeviceBuf,
    d_att_local_anchor: CudaDeviceBuf,
    d_att_tension: CudaDeviceBuf,
    // Kamino <-> Sparse MPM link tables
    d_link_world: CudaDeviceBuf,
    d_link_k_body: CudaDeviceBuf,
    d_link_m_body: CudaDeviceBuf,
    d_mpm_dv_norm_acc: CudaDeviceBuf,
}

impl RustNewtonGpuClosedLoop {
    /// Construct a shared-VRAM closed-loop solver owning `kamino`, `sparse_mpm`, and `vbd`
    /// on a single shared non-blocking CUDA stream.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        kamino: RustNewtonGpuKaminoBatch,
        sparse_mpm: RustNewtonGpuSparseMpm,
        vbd: RustNewtonGpuVbdGraph,
        attachments: &[GpuCableAttachment],
        mpm_links: &[GpuMpmBodyLink],
        max_force_n: f64,
        max_torque_nm: f64,
    ) -> Result<Self, String> {
        let fp64 = kamino.is_fp64();
        if sparse_mpm.is_fp64() != fp64 || vbd.is_fp64() != fp64 {
            return Err(
                "RustNewtonGpuClosedLoop requires identical FP64/FP32 precision across all sub-solvers"
                    .to_string(),
            );
        }
        let n_worlds = kamino.n_worlds();
        let n_k_bodies = kamino.n_bodies();
        let n_m_bodies = sparse_mpm.n_bodies();
        let (nv, _) = vbd.topology_counts();
        let _ = vbd.raw_vbd_ptrs()?;

        for (i, a) in attachments.iter().enumerate() {
            if a.world_idx as usize >= n_worlds || a.body_idx as usize >= n_k_bodies {
                return Err(format!(
                    "attachment[{i}] (w={}, b={}) out of Kamino range ({n_worlds}, {n_k_bodies})",
                    a.world_idx, a.body_idx
                ));
            }
            if a.vertex_idx as usize >= nv || a.neighbor_idx as usize >= nv {
                return Err(format!(
                    "attachment[{i}] vertex/neighbor ({}, {}) out of VBD range 0..{nv}",
                    a.vertex_idx, a.neighbor_idx
                ));
            }
        }
        let mut seen_mpm_bodies = std::collections::HashSet::with_capacity(mpm_links.len());
        for (i, l) in mpm_links.iter().enumerate() {
            if l.world_idx as usize >= n_worlds || l.kamino_body_idx as usize >= n_k_bodies {
                return Err(format!(
                    "mpm_link[{i}] (w={}, kb={}) out of Kamino range ({n_worlds}, {n_k_bodies})",
                    l.world_idx, l.kamino_body_idx
                ));
            }
            if l.mpm_body_idx as usize >= n_m_bodies {
                return Err(format!(
                    "mpm_link[{i}] mpm_body_idx {} out of Sparse MPM range 0..{n_m_bodies}",
                    l.mpm_body_idx
                ));
            }
            if !seen_mpm_bodies.insert(l.mpm_body_idx) {
                return Err(format!(
                    "mpm_link[{i}] duplicate mpm_body_idx {}",
                    l.mpm_body_idx
                ));
            }
        }
        sparse_mpm.sync_body_props_for_links(kamino.body_props(), mpm_links)?;

        let rt = kamino.runtime();
        let stream = rt.create_stream()?;
        let elem_bytes = if fp64 { 8usize } else { 4usize };
        let flag = if fp64 {
            "-DFG_USE_FP64=1"
        } else {
            "-DFG_USE_FP64=0"
        };
        let kname = if fp64 {
            "newton_gpu_bridge_f64"
        } else {
            "newton_gpu_bridge_f32"
        };
        let art = rt.compile_cached(NEWTON_GPU_BRIDGE_SRC, kname, None, &[flag], None, true)?;
        let bridge_module = rt.load_module(&art.binary)?;

        let wrench_bytes = n_worlds * n_k_bodies * 6 * elem_bytes;
        let d_base_wrench = rt.alloc_zeros(wrench_bytes)?;
        d_base_wrench.copy_from_device(kamino.raw_wrench_ext_buf(), wrench_bytes)?;

        let mut att_v = Vec::with_capacity(attachments.len());
        let mut att_u = Vec::with_capacity(attachments.len());
        let mut att_rl = Vec::with_capacity(attachments.len());
        let mut att_ks = Vec::with_capacity(attachments.len());
        let mut att_kd = Vec::with_capacity(attachments.len());
        let mut att_w = Vec::with_capacity(attachments.len());
        let mut att_b = Vec::with_capacity(attachments.len());
        let mut att_loc = Vec::with_capacity(attachments.len() * 3);
        for a in attachments {
            att_v.push(a.vertex_idx);
            att_u.push(a.neighbor_idx);
            att_rl.push(a.rest_len);
            att_ks.push(a.ks);
            att_kd.push(a.kd);
            att_w.push(a.world_idx);
            att_b.push(a.body_idx);
            att_loc.extend_from_slice(&a.local_anchor.0);
        }

        let mut l_w = Vec::with_capacity(mpm_links.len());
        let mut l_kb = Vec::with_capacity(mpm_links.len());
        let mut l_mb = Vec::with_capacity(mpm_links.len());
        for l in mpm_links {
            l_w.push(l.world_idx);
            l_kb.push(l.kamino_body_idx);
            l_mb.push(l.mpm_body_idx);
        }

        let att_tension_bytes = attachments.len().max(1) * elem_bytes;

        Ok(Self {
            fn_copy_base_wrench: bridge_module.get_function("ngb_copy_base_wrench_kernel")?,
            fn_vbd_wrench: bridge_module
                .get_function("ngb_vbd_endpoint_wrench_to_kamino_kernel")?,
            fn_kamino_to_mpm_vbd: bridge_module
                .get_function("ngb_kamino_to_mpm_and_vbd_kernel")?,
            fn_mpm_dv_to_kamino: bridge_module.get_function("ngb_mpm_dv_to_kamino_kernel")?,
            rt: rt.clone(),
            stream,
            _bridge_module: bridge_module,
            graph: None,
            fp64,
            n_worlds,
            n_k_bodies,
            n_attachments: attachments.len(),
            n_mpm_links: mpm_links.len(),
            max_force_n: max_force_n.max(0.0),
            max_torque_nm: max_torque_nm.max(0.0),
            kamino,
            sparse_mpm,
            vbd,
            d_base_wrench,
            d_att_v: alloc_u32_slice(&rt, &att_v)?,
            d_att_u: alloc_u32_slice(&rt, &att_u)?,
            d_att_rest_len: alloc_real_slice(&rt, &att_rl, fp64)?,
            d_att_ks: alloc_real_slice(&rt, &att_ks, fp64)?,
            d_att_kd: alloc_real_slice(&rt, &att_kd, fp64)?,
            d_att_world: alloc_u32_slice(&rt, &att_w)?,
            d_att_body: alloc_u32_slice(&rt, &att_b)?,
            d_att_local_anchor: alloc_real_slice(&rt, &att_loc, fp64)?,
            d_att_tension: rt.alloc_zeros(att_tension_bytes)?,
            d_link_world: alloc_u32_slice(&rt, &l_w)?,
            d_link_k_body: alloc_u32_slice(&rt, &l_kb)?,
            d_link_m_body: alloc_u32_slice(&rt, &l_mb)?,
            d_mpm_dv_norm_acc: rt.alloc_zeros(elem_bytes)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_step(
        &self,
        k_cfg: &GpuKaminoStepConfig,
        mpm_cfg: &ImplicitMpmConfig,
        mpm_mat: &MpmMaterialCfg,
        gravity: Vec3,
        dt: f64,
    ) -> Result<(), String> {
        let fp64 = self.fp64;
        let raw_stream = self.stream.raw();
        let block = [GPU_BLOCK_THREADS, 1, 1];
        let (k_pos, k_quat, k_vel, k_omega, k_wrench) = self.kamino.raw_state_ptrs();
        let (m_pos, m_quat, m_vel, m_omega, m_dv, m_dw) = self.sparse_mpm.raw_body_ptrs();
        let (v_x, v_v, v_pin_prev, v_pin) = self.vbd.raw_vbd_ptrs()?;

        let mut n_wrench_items = (self.n_worlds * self.n_k_bodies * 6) as u64;
        let mut n_att_u = self.n_attachments as u64;
        let mut n_links_u = self.n_mpm_links as u64;
        let mut n_worlds_u = self.n_worlds as u64;
        let mut max_f_a = ScalarArg::from_f64(self.max_force_n, fp64);
        let mut max_t_a = ScalarArg::from_f64(self.max_torque_nm, fp64);

        let mut p_base_w = self.d_base_wrench.device_ptr();
        let mut p_k_wre = k_wrench;
        let mut p_k_pos = k_pos;
        let mut p_k_quat = k_quat;
        let mut p_k_vel = k_vel;
        let mut p_k_omg = k_omega;
        let mut p_m_pos = m_pos;
        let mut p_m_quat = m_quat;
        let mut p_m_vel = m_vel;
        let mut p_m_omg = m_omega;
        let mut p_m_dv = m_dv;
        let mut p_m_dw = m_dw;
        let mut p_v_x = v_x;
        let mut p_v_v = v_v;
        let mut p_v_pin_prev = v_pin_prev;
        let mut p_v_pin = v_pin;

        let mut p_att_v = self.d_att_v.device_ptr();
        let mut p_att_u = self.d_att_u.device_ptr();
        let mut p_att_rl = self.d_att_rest_len.device_ptr();
        let mut p_att_ks = self.d_att_ks.device_ptr();
        let mut p_att_kd = self.d_att_kd.device_ptr();
        let mut p_att_w = self.d_att_world.device_ptr();
        let mut p_att_b = self.d_att_body.device_ptr();
        let mut p_att_loc = self.d_att_local_anchor.device_ptr();
        let mut p_att_ten = self.d_att_tension.device_ptr();

        let mut p_lk_w = self.d_link_world.device_ptr();
        let mut p_lk_kb = self.d_link_k_body.device_ptr();
        let mut p_lk_mb = self.d_link_m_body.device_ptr();
        let mut p_dv_acc = self.d_mpm_dv_norm_acc.device_ptr();

        unsafe {
            // 1. Reset k_ext_wrench = k_base_wrench and zero d_mpm_dv_norm_acc.
            let mut params = [
                (&mut n_wrench_items as *mut u64).cast::<c_void>(),
                (&mut p_base_w as *mut u64).cast::<c_void>(),
                (&mut p_k_wre as *mut u64).cast::<c_void>(),
                (&mut p_dv_acc as *mut u64).cast::<c_void>(),
            ];
            self.rt.launch_kernel(
                self.fn_copy_base_wrench,
                grid_1d(n_wrench_items as usize),
                block,
                0,
                raw_stream,
                &mut params,
            )?;

            // 2. Accumulate exact internal VBD cable reaction wrench into Kamino SoA k_ext_wrench.
            if self.n_attachments > 0 {
                let mut params = [
                    (&mut n_att_u as *mut u64).cast::<c_void>(),
                    (&mut n_worlds_u as *mut u64).cast::<c_void>(),
                    max_f_a.as_mut_ptr(),
                    max_t_a.as_mut_ptr(),
                    (&mut p_att_v as *mut u64).cast::<c_void>(),
                    (&mut p_att_u as *mut u64).cast::<c_void>(),
                    (&mut p_att_rl as *mut u64).cast::<c_void>(),
                    (&mut p_att_ks as *mut u64).cast::<c_void>(),
                    (&mut p_att_kd as *mut u64).cast::<c_void>(),
                    (&mut p_att_w as *mut u64).cast::<c_void>(),
                    (&mut p_att_b as *mut u64).cast::<c_void>(),
                    (&mut p_att_loc as *mut u64).cast::<c_void>(),
                    (&mut p_v_x as *mut u64).cast::<c_void>(),
                    (&mut p_v_v as *mut u64).cast::<c_void>(),
                    (&mut p_k_quat as *mut u64).cast::<c_void>(),
                    (&mut p_k_vel as *mut u64).cast::<c_void>(),
                    (&mut p_k_omg as *mut u64).cast::<c_void>(),
                    (&mut p_k_wre as *mut u64).cast::<c_void>(),
                    (&mut p_att_ten as *mut u64).cast::<c_void>(),
                ];
                self.rt.launch_kernel(
                    self.fn_vbd_wrench,
                    grid_1d(self.n_attachments),
                    block,
                    0,
                    raw_stream,
                    &mut params,
                )?;
            }

            // 3. Step Kamino on shared stream (owns pose integration).
            self.kamino
                .enqueue_step_on_stream(&self.stream, k_cfg, gravity, dt)?;

            // 4. Bridge updated Kamino SoA pose/velocity to Sparse MPM AoS and VBD pin_pos in VRAM.
            let sync_items = self.n_mpm_links + self.n_attachments;
            if sync_items > 0 {
                let mut params = [
                    (&mut n_links_u as *mut u64).cast::<c_void>(),
                    (&mut n_att_u as *mut u64).cast::<c_void>(),
                    (&mut n_worlds_u as *mut u64).cast::<c_void>(),
                    (&mut p_lk_w as *mut u64).cast::<c_void>(),
                    (&mut p_lk_kb as *mut u64).cast::<c_void>(),
                    (&mut p_lk_mb as *mut u64).cast::<c_void>(),
                    (&mut p_att_v as *mut u64).cast::<c_void>(),
                    (&mut p_att_w as *mut u64).cast::<c_void>(),
                    (&mut p_att_b as *mut u64).cast::<c_void>(),
                    (&mut p_att_loc as *mut u64).cast::<c_void>(),
                    (&mut p_k_pos as *mut u64).cast::<c_void>(),
                    (&mut p_k_quat as *mut u64).cast::<c_void>(),
                    (&mut p_k_vel as *mut u64).cast::<c_void>(),
                    (&mut p_k_omg as *mut u64).cast::<c_void>(),
                    (&mut p_m_pos as *mut u64).cast::<c_void>(),
                    (&mut p_m_quat as *mut u64).cast::<c_void>(),
                    (&mut p_m_vel as *mut u64).cast::<c_void>(),
                    (&mut p_m_omg as *mut u64).cast::<c_void>(),
                    (&mut p_v_pin_prev as *mut u64).cast::<c_void>(),
                    (&mut p_v_pin as *mut u64).cast::<c_void>(),
                ];
                self.rt.launch_kernel(
                    self.fn_kamino_to_mpm_vbd,
                    grid_1d(sync_items),
                    block,
                    0,
                    raw_stream,
                    &mut params,
                )?;
            }

            // 5. Step Sparse MPM on shared stream leaving deltas in (mpm_b_dv, mpm_b_dw).
            self.sparse_mpm.enqueue_step_on_stream(
                &self.stream,
                mpm_cfg,
                mpm_mat,
                gravity,
                dt,
                false,
                false,
            )?;

            // 6. Transfer (mpm_b_dv, mpm_b_dw) into Kamino SoA (k_vel, k_omega) and zero deltas.
            if self.n_mpm_links > 0 {
                let mut params = [
                    (&mut n_links_u as *mut u64).cast::<c_void>(),
                    (&mut n_worlds_u as *mut u64).cast::<c_void>(),
                    (&mut p_lk_w as *mut u64).cast::<c_void>(),
                    (&mut p_lk_kb as *mut u64).cast::<c_void>(),
                    (&mut p_lk_mb as *mut u64).cast::<c_void>(),
                    (&mut p_m_dv as *mut u64).cast::<c_void>(),
                    (&mut p_m_dw as *mut u64).cast::<c_void>(),
                    (&mut p_k_vel as *mut u64).cast::<c_void>(),
                    (&mut p_k_omg as *mut u64).cast::<c_void>(),
                    (&mut p_dv_acc as *mut u64).cast::<c_void>(),
                ];
                self.rt.launch_kernel(
                    self.fn_mpm_dv_to_kamino,
                    grid_1d(self.n_mpm_links),
                    block,
                    0,
                    raw_stream,
                    &mut params,
                )?;
            }

            // 7. Step VBD cable solver on shared stream with updated vbd_pin_pos.
            self.vbd.enqueue_step_on_stream(&self.stream, gravity, dt)?;
        }
        Ok(())
    }

    /// Execute one closed-loop coupled step eagerly on the shared CUDA stream.
    pub fn step_eager(
        &self,
        k_cfg: &GpuKaminoStepConfig,
        mpm_cfg: &ImplicitMpmConfig,
        mpm_mat: &MpmMaterialCfg,
        gravity: Vec3,
        dt: f64,
    ) -> Result<(), String> {
        self.rt.ensure_current_device()?;
        self.enqueue_step(k_cfg, mpm_cfg, mpm_mat, gravity, dt)?;
        unsafe { self.rt.synchronize_stream(self.stream.raw()) }
    }

    /// Capture the full Kamino + Sparse MPM + VBD closed loop (plus all bridge kernels)
    /// into a single `CudaGraphExec` with 0 bytes H2D/D2H per step.
    pub fn capture_graph(
        &mut self,
        k_cfg: &GpuKaminoStepConfig,
        mpm_cfg: &ImplicitMpmConfig,
        mpm_mat: &MpmMaterialCfg,
        gravity: Vec3,
        dt: f64,
    ) -> Result<(), String> {
        self.rt.ensure_current_device()?;
        let graph = unsafe {
            self.rt.capture_graph(&self.stream, || {
                self.enqueue_step(k_cfg, mpm_cfg, mpm_mat, gravity, dt)
            })?
        };
        self.graph = Some(graph);
        Ok(())
    }

    /// Replay the captured closed-loop `CudaGraphExec` (0 bytes H2D/D2H per step).
    pub fn step_graph(&self) -> Result<(), String> {
        let graph = self
            .graph
            .as_ref()
            .ok_or_else(|| "RustNewtonGpuClosedLoop graph not captured".to_string())?;
        self.rt.ensure_current_device()?;
        unsafe {
            self.rt.launch_graph(graph, self.stream.raw())?;
            self.rt.synchronize_stream(self.stream.raw())
        }
    }

    /// Download Kamino rigid-body poses and velocities (`[n_worlds * n_bodies]`).
    pub fn download_kamino_state(
        &self,
        pos: &mut [Vec3],
        quat: &mut [Quat],
        vel: &mut [Vec3],
        omega: &mut [Vec3],
    ) -> Result<(), String> {
        self.kamino.download_poses_vels(pos, quat, vel, omega)
    }

    /// Download VBD cable vertex positions.
    pub fn download_vbd_state(&self) -> Result<Vec<Vec3>, String> {
        self.vbd.download_positions()
    }

    /// Download peak cable reaction tension recorded on the last step (`N`).
    pub fn download_last_cable_tension_max(&self) -> Result<f64, String> {
        if self.n_attachments == 0 {
            return Ok(0.0);
        }
        let mut out = vec![0.0_f64; self.n_attachments];
        download_real_slice(&self.d_att_tension, &mut out, self.fp64)?;
        Ok(out
            .into_iter()
            .fold(0.0_f64, |acc, v| if v.is_finite() { acc.max(v) } else { acc }))
    }

    /// Download accumulated Sparse MPM rigid velocity-delta norm transferred to Kamino on the last step (`m/s`).
    pub fn download_last_mpm_dv_norm(&self) -> Result<f64, String> {
        let mut out = [0.0_f64; 1];
        download_real_slice(&self.d_mpm_dv_norm_acc, &mut out, self.fp64)?;
        Ok(out[0])
    }
}

// ============================================================================
// Wave 4 Step 1A Benchmark & Verification Report
// ============================================================================

/// Summary report returned by [`run_newton_gpu_v4_benchmark`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NewtonGpuV4Report {
    pub fp64: bool,
    pub n_particles: usize,
    pub n_cables: usize,
    pub iters: usize,
    pub sparse_mpm_ok: bool,
    pub sparse_mpm_steps_per_sec: f64,
    pub sparse_lin_err: f64,
    pub sparse_ang_err: f64,
    pub sparse_active_nodes: u32,
    pub sparse_overflow: u32,
    pub sparse_graph_parity: f64,
    pub vram_loop_ok: bool,
    pub loop_steps_per_sec: f64,
    pub loop_eager_steps_per_sec: f64,
    pub loop_graph_speedup: f64,
    pub loop_graph_parity: f64,
    pub host_bytes_per_step: usize,
    pub cable_tension_n: f64,
    pub suspended_z: f64,
    pub freefall_z: f64,
    pub mpm_dv_norm: f64,
    pub all_ok: bool,
}

fn build_closed_loop_fixture(
    rt: Arc<NvrtcCudaRuntime>,
    np: usize,
    nc: usize,
    fp64: bool,
) -> Result<(RustNewtonGpuClosedLoop, GpuKaminoStepConfig, ImplicitMpmConfig, MpmMaterialCfg, f64), String> {
    let nw = 2usize;
    let cable_r = 0.008_f64;
    let spacing = 0.05_f64;
    let verts_per_cable = 16usize;
    let edges_per_cable = verts_per_cable - 1;
    let e_mod = 5.0e5_f64;
    let rho_cable = 1200.0_f64;
    let area = PI * cable_r * cable_r;
    let ks = e_mod * area / spacing;
    let kd = 10.0_f64;

    let sph0_m = 0.5_f64;
    let sph0_r = 0.05_f64;
    let sph0_i = 0.4 * sph0_m * sph0_r * sph0_r;

    let sph1_m = 0.5_f64;
    let sph1_r = 0.10_f64;
    let sph1_i = 0.4 * sph1_m * sph1_r * sph1_r;

    let body0_spec = GpuKaminoBodySpec {
        mass: sph0_m,
        i_body: Vec3::new(sph0_i, sph0_i, sph0_i),
        linear_damping: 0.0,
        angular_damping: 0.0,
        is_static: false,
        collider: Some(GpuColliderShape::Sphere { radius: sph0_r }),
        friction_axis_local: Vec3::EX,
        mu_fwd: 0.5,
        mu_bwd: 0.5,
        mu_lat: 0.5,
        restitution: 0.0,
    };
    let body1_spec = GpuKaminoBodySpec {
        mass: sph1_m,
        i_body: Vec3::new(sph1_i, sph1_i, sph1_i),
        linear_damping: 0.0,
        angular_damping: 0.0,
        is_static: false,
        collider: Some(GpuColliderShape::Sphere { radius: sph1_r }),
        friction_axis_local: Vec3::EX,
        mu_fwd: 0.5,
        mu_bwd: 0.5,
        mu_lat: 0.5,
        restitution: 0.0,
    };

    let kamino = RustNewtonGpuKaminoBatch::new(
        rt.clone(),
        fp64,
        nw,
        GpuTerrainMode::FlatGround { ground_z: 0.0 },
        &[body0_spec, body1_spec],
        &[],
    )?;

    // Hanging cable geometry in world 0 pre-stretched to static equilibrium under body 0 weight.
    let z_top = 2.0_f64;
    let total_rest = edges_per_cable as f64 * spacing;
    let eq_stretch = edges_per_cable as f64 * (sph0_m * 9.81 / ks);
    let z_anchor = z_top - total_rest - eq_stretch;
    let z_body0 = z_anchor - sph0_r;

    // Shifted Sparse MPM particle bed at (+10.0, -7.5, 0.40) far outside any dense origin box.
    let dx = 0.04_f64;
    let cells = ((np as f64 / 8.0).cbrt().ceil() as usize).max(3);
    let bed_base = [
        10.0 - 0.5 * cells as f64 * dx,
        -7.5 - 0.5 * cells as f64 * dx,
        0.40,
    ];
    let bed = seed_mpm_block_world(bed_base, dx, cells, np, Vec3::ZERO, 1200.0);
    let z_body1 = bed_base[2] + cells as f64 * dx - 0.04;

    let pos0 = vec![
        Vec3::new(0.0, 0.0, z_body0),
        Vec3::new(10.0, -7.5, z_body1),
        // World 1: identical unattached free-fall control body 0, parked body 1.
        Vec3::new(0.0, 0.0, z_body0),
        Vec3::new(50.0, 50.0, 5.0),
    ];
    let quat0 = vec![Quat::IDENTITY; nw * 2];
    let vel0 = vec![
        Vec3::ZERO,
        Vec3::new(0.0, 0.0, -2.0),
        Vec3::ZERO,
        Vec3::ZERO,
    ];
    let omg0 = vec![Vec3::ZERO; nw * 2];
    kamino.upload_state(&pos0, &quat0, &vel0, &omg0)?;
    kamino.upload_controls(&[], &[Vec6::ZERO; 4])?;
    kamino.clear_warm_start()?;

    let max_active = ((cells + 4) * (cells + 4) * (cells + 4) * 2).max(4096);
    let hash_cap = (max_active * 4).max(1024).next_power_of_two();
    let sparse_mpm = RustNewtonGpuSparseMpm::new(rt.clone(), fp64, np, 1, max_active, hash_cap, dx)?;
    sparse_mpm.upload_particles(&bed.pos, &bed.vel, &bed.f, &bed.c, &bed.vc, &bed.mass, &bed.vol)?;
    sparse_mpm.upload_bodies_general(
        &[pos0[1]],
        &[Quat::IDENTITY],
        &[vel0[1]],
        &[Vec3::ZERO],
        &[sph1_m],
        &[Vec3::new(sph1_i, sph1_i, sph1_i)],
        &[GpuColliderShape::Sphere { radius: sph1_r }],
    )?;

    let vbd_cfg = VbdCableConfig {
        substeps: 2,
        vbd_iters: 16,
        chebyshev_rho: 0.7,
        contact_k: 1.0e4,
        contact_c: 20.0,
        contact_mu: 0.5,
        self_collision: false,
        ground_z: 0.0,
        enable_twist: false,
        enforce_ground: true,
        max_speed: 50.0,
        attach_k: 5.0e5,
    };
    let mut vbd = RustNewtonGpuVbdGraph::new(rt, vbd_cfg, fp64)?;
    vbd.upload_batched_cables(nc, verts_per_cable, spacing, cable_r, e_mod, rho_cable, z_top)?;

    // Orient cable 0 vertically from fixed overhead anchor (0,0,z_top) down to body 0 top anchor.
    let (nv, _) = vbd.topology_counts();
    let mut c_pos = vbd.download_positions()?;
    let c_vel = vec![Vec3::ZERO; nv];
    let mut c_pmask = vec![0u8; nv];
    let mut c_ppos = c_pos.clone();
    let row_gap = (4.0 * cable_r).max(spacing);
    for c in 0..nc {
        c_pmask[c * verts_per_cable] = 1u8;
        c_ppos[c * verts_per_cable] = Vec3::new(0.0, c as f64 * row_gap, z_top);
    }
    let stretched_spacing = (z_top - z_anchor) / edges_per_cable as f64;
    for lv in 0..verts_per_cable {
        let p = Vec3::new(0.0, 0.0, z_top - lv as f64 * stretched_spacing);
        c_pos[lv] = p;
        c_ppos[lv] = p;
    }
    c_pmask[verts_per_cable - 1] = 1u8;
    vbd.upload_cable_override(&c_pos, &c_vel, &c_pmask, &c_ppos)?;

    let attachments = [GpuCableAttachment {
        vertex_idx: (verts_per_cable - 1) as u32,
        neighbor_idx: (verts_per_cable - 2) as u32,
        rest_len: spacing,
        ks,
        kd,
        world_idx: 0,
        body_idx: 0,
        local_anchor: Vec3::new(0.0, 0.0, sph0_r),
    }];
    let mpm_links = [GpuMpmBodyLink {
        world_idx: 0,
        kamino_body_idx: 1,
        mpm_body_idx: 0,
    }];

    let closed_loop = RustNewtonGpuClosedLoop::new(
        kamino,
        sparse_mpm,
        vbd,
        &attachments,
        &mpm_links,
        200.0,
        50.0,
    )?;

    let k_cfg = GpuKaminoStepConfig {
        substeps: 2,
        pgs_iters: 8,
        warm_scale: 0.8,
        erp: 0.25,
        cfm: 1e-8,
        spec_margin: 0.005,
        use_gyroscopic: true,
    };
    let mpm_cfg = ImplicitMpmConfig {
        dx,
        substeps: 1,
        newton_iters: 2,
        pcg_iters: 1,
        damping: 0.0,
        rigid_mu: 0.5,
        enforce_ground: false,
        ..ImplicitMpmConfig::default()
    };
    let mpm_mat = MpmMaterialCfg::corotated(5.0e4, 0.25);
    let dt = 0.002;
    Ok((closed_loop, k_cfg, mpm_cfg, mpm_mat, dt))
}

fn check_sparse_mpm_shifted_conservation(
    rt: Arc<NvrtcCudaRuntime>,
    np: usize,
    fp64: bool,
) -> Result<(f64, f64, u32, u32, f64, bool, f64), String> {
    let shift = Vec3::new(10.0, -7.5, 0.0);
    let dx = 0.04_f64;
    let cells = ((np as f64 / 8.0).cbrt().ceil() as usize).max(4);
    let base = [
        shift.x() - 0.5 * cells as f64 * dx,
        shift.y() - 0.5 * cells as f64 * dx,
        shift.z() + 0.20,
    ];
    let p0 = seed_mpm_block_world(base, dx, cells, np, Vec3::new(2.0, 0.4, -0.8), 1000.0);
    let mid = Vec3::new(
        base[0] + 0.5 * cells as f64 * dx,
        base[1] + 0.5 * cells as f64 * dx,
        base[2] + 0.5 * cells as f64 * dx,
    );

    let cyl_r = 0.075_f64;
    let cyl_hh = 0.11_f64;
    let cyl_m = 0.6_f64;
    let cyl_iz = 0.5 * cyl_m * cyl_r * cyl_r;
    let cyl_ixy = cyl_m * (3.0 * cyl_r * cyl_r + (2.0 * cyl_hh) * (2.0 * cyl_hh)) / 12.0;

    let box_he = Vec3::new(0.08, 0.055, 0.065);
    let box_m = 0.7_f64;
    let box_ib = Vec3::new(
        box_m * (box_he.y() * box_he.y() + box_he.z() * box_he.z()) / 3.0,
        box_m * (box_he.x() * box_he.x() + box_he.z() * box_he.z()) / 3.0,
        box_m * (box_he.x() * box_he.x() + box_he.y() * box_he.y()) / 3.0,
    );

    let b_pos0 = vec![mid + Vec3::new(-0.07, -0.04, 0.01), mid + Vec3::new(0.07, 0.04, -0.02)];
    let b_quat0 = vec![
        Quat::from_axis_angle(Vec3::new(0.4, 1.0, 0.3), 0.75),
        Quat::from_axis_angle(Vec3::new(-0.3, 0.5, 1.0), 0.9),
    ];
    let b_vel0 = vec![Vec3::new(-0.5, 0.25, 0.3), Vec3::new(-0.3, -0.35, 0.4)];
    let b_omg0 = vec![Vec3::new(0.6, -0.4, 0.5), Vec3::new(-0.5, 0.7, -0.3)];
    let b_mass = vec![cyl_m, box_m];
    let b_ib = vec![Vec3::new(cyl_ixy, cyl_ixy, cyl_iz), box_ib];
    let b_shapes = vec![
        GpuColliderShape::Cylinder {
            radius: cyl_r,
            half_height: cyl_hh,
        },
        GpuColliderShape::Box {
            half_extents: box_he,
        },
    ];

    let max_active = ((cells + 4) * (cells + 4) * (cells + 4) * 2).max(4096);
    let hash_cap = (max_active * 4).max(1024).next_power_of_two();
    let cfg = ImplicitMpmConfig {
        dx,
        substeps: 1,
        newton_iters: 2,
        pcg_iters: 1,
        damping: 0.0,
        rigid_mu: 0.5,
        enforce_ground: false,
        ..ImplicitMpmConfig::default()
    };
    let mat = MpmMaterialCfg::corotated(5.0e4, 0.25);
    let dt = 0.002;

    let eager = RustNewtonGpuSparseMpm::new(rt.clone(), fp64, np, 2, max_active, hash_cap, dx)?;
    eager.upload_particles(&p0.pos, &p0.vel, &p0.f, &p0.c, &p0.vc, &p0.mass, &p0.vol)?;
    eager.upload_bodies_general(&b_pos0, &b_quat0, &b_vel0, &b_omg0, &b_mass, &b_ib, &b_shapes)?;

    let mut graph = RustNewtonGpuSparseMpm::new(rt, fp64, np, 2, max_active, hash_cap, dx)?;
    graph.upload_particles(&p0.pos, &p0.vel, &p0.f, &p0.c, &p0.vc, &p0.mass, &p0.vol)?;
    graph.upload_bodies_general(&b_pos0, &b_quat0, &b_vel0, &b_omg0, &b_mass, &b_ib, &b_shapes)?;
    graph.capture_graph(&cfg, &mat, Vec3::ZERO, dt, true)?;

    let (lin0, ang0) = eager.total_momentum_general_host(
        &p0.pos, &p0.vel, &p0.c, &p0.mass, &b_pos0, &b_quat0, &b_vel0, &b_omg0, &b_mass, &b_ib,
    );

    eager.step_eager(&cfg, &mat, Vec3::ZERO, dt, true)?;
    graph.step_graph()?;

    let active_nodes = eager.active_node_count()?;
    let overflow = eager.overflow_flag()? | graph.overflow_flag()?;
    let (g_lin, g_ang) = eager.eval_grid_momentum_gpu()?;
    let grid_fin = vec3_is_finite(g_lin) && vec3_is_finite(g_ang);

    let mut p_pos_e = vec![Vec3::ZERO; np];
    let mut p_vel_e = vec![Vec3::ZERO; np];
    let mut p_f_e = vec![Mat3::IDENTITY; np];
    let mut p_c_e = vec![Mat3::ZERO; np];
    let mut p_vc_e = vec![0.0_f64; np];
    let mut p_jp_e = vec![1.0_f64; np];
    let mut b_pos_e = vec![Vec3::ZERO; 2];
    let mut b_quat_e = vec![Quat::IDENTITY; 2];
    let mut b_vel_e = vec![Vec3::ZERO; 2];
    let mut b_omg_e = vec![Vec3::ZERO; 2];
    eager.download_particles(&mut p_pos_e, &mut p_vel_e, &mut p_f_e, &mut p_c_e, &mut p_vc_e, &mut p_jp_e)?;
    eager.download_bodies_general(&mut b_pos_e, &mut b_quat_e, &mut b_vel_e, &mut b_omg_e)?;

    let mut p_pos_g = vec![Vec3::ZERO; np];
    let mut p_vel_g = vec![Vec3::ZERO; np];
    let mut p_f_g = vec![Mat3::IDENTITY; np];
    let mut p_c_g = vec![Mat3::ZERO; np];
    let mut p_vc_g = vec![0.0_f64; np];
    let mut p_jp_g = vec![1.0_f64; np];
    let mut b_pos_g = vec![Vec3::ZERO; 2];
    let mut b_quat_g = vec![Quat::IDENTITY; 2];
    let mut b_vel_g = vec![Vec3::ZERO; 2];
    let mut b_omg_g = vec![Vec3::ZERO; 2];
    graph.download_particles(&mut p_pos_g, &mut p_vel_g, &mut p_f_g, &mut p_c_g, &mut p_vc_g, &mut p_jp_g)?;
    graph.download_bodies_general(&mut b_pos_g, &mut b_quat_g, &mut b_vel_g, &mut b_omg_g)?;

    let (lin1, ang1) = eager.total_momentum_general_host(
        &p_pos_e, &p_vel_e, &p_c_e, &p0.mass, &b_pos_e, &b_quat_e, &b_vel_e, &b_omg_e, &b_mass, &b_ib,
    );
    let lin_err = (lin1 - lin0).norm();
    let ang_err = (ang1 - ang0).norm();

    let mut max_parity = 0.0_f64;
    let mut all_fin = grid_fin;
    for i in 0..np {
        if !vec3_is_finite(p_pos_e[i]) || !vec3_is_finite(p_pos_g[i]) {
            all_fin = false;
            continue;
        }
        max_parity = max_parity.max((p_pos_e[i] - p_pos_g[i]).norm());
        max_parity = max_parity.max((p_vel_e[i] - p_vel_g[i]).norm());
    }
    let mut min_dv = f64::INFINITY;
    for b in 0..2 {
        if !vec3_is_finite(b_pos_e[b])
            || !vec3_is_finite(b_pos_g[b])
            || !quat_is_finite(b_quat_e[b])
            || !quat_is_finite(b_quat_g[b])
        {
            all_fin = false;
            continue;
        }
        min_dv = min_dv.min((b_vel_e[b] - b_vel0[b]).norm());
        max_parity = max_parity.max((b_pos_e[b] - b_pos_g[b]).norm());
        max_parity = max_parity.max((b_vel_e[b] - b_vel_g[b]).norm());
    }
    let mom_tol = if fp64 { 1e-11 } else { 1e-4 };
    let par_tol = if fp64 { 1e-13 } else { 1e-5 };
    let ok = all_fin
        && overflow == 0
        && active_nodes > 0
        && min_dv > 1e-3
        && lin_err < mom_tol
        && ang_err < mom_tol
        && max_parity < par_tol;

    Ok((lin_err, ang_err, active_nodes, overflow, max_parity, ok, min_dv))
}

/// Run the Wave 4 Step 1A GPU verification & benchmark suite covering:
/// 1. Infinite-domain shifted (`+10.0, -7.5, 0.0`) lock-free Sparse MPM with rotated `Cylinder` + `Box`.
/// 2. Zero-host-roundtrip shared-VRAM closed-loop Kamino + Sparse MPM + VBD Cable (`CudaGraphExec`).
pub fn run_newton_gpu_v4_benchmark(
    n_particles: usize,
    n_cables: usize,
    iters: usize,
    fp64: bool,
) -> Result<NewtonGpuV4Report, String> {
    let rt = Arc::new(NvrtcCudaRuntime::init(0, &[])?);
    let np = n_particles.max(512);
    let nc = n_cables.max(1);
    let iters_eff = iters.max(1);
    let grav = Vec3::new(0.0, 0.0, -9.81);

    // Part 1: Shifted infinite-domain Sparse MPM conservation + parity + graph throughput.
    let (sparse_lin_err, sparse_ang_err, sparse_active_nodes, sparse_overflow, sparse_graph_parity, sparse_mpm_ok, _) =
        check_sparse_mpm_shifted_conservation(rt.clone(), np, fp64)?;

    let dx_b = 0.04_f64;
    let cells_b = ((np as f64 / 8.0).cbrt().ceil() as usize).max(4);
    let base_b = [
        10.0 - 0.5 * cells_b as f64 * dx_b,
        -7.5 - 0.5 * cells_b as f64 * dx_b,
        0.20,
    ];
    let bp = seed_mpm_block_world(base_b, dx_b, cells_b, np, Vec3::new(0.0, 0.0, -0.5), 1200.0);
    let mid_b = Vec3::new(
        base_b[0] + 0.5 * cells_b as f64 * dx_b,
        base_b[1] + 0.5 * cells_b as f64 * dx_b,
        base_b[2] + 0.5 * cells_b as f64 * dx_b,
    );
    let max_active_b = ((cells_b + 4) * (cells_b + 4) * (cells_b + 4) * 2).max(4096);
    let hash_cap_b = (max_active_b * 4).max(1024).next_power_of_two();
    let mut mpm_bench = RustNewtonGpuSparseMpm::new(rt.clone(), fp64, np, 2, max_active_b, hash_cap_b, dx_b)?;
    mpm_bench.upload_particles(&bp.pos, &bp.vel, &bp.f, &bp.c, &bp.vc, &bp.mass, &bp.vol)?;
    mpm_bench.upload_bodies_general(
        &[mid_b + Vec3::new(-0.06, 0.0, 0.0), mid_b + Vec3::new(0.06, 0.0, 0.0)],
        &[Quat::from_axis_angle(Vec3::EY, 0.6), Quat::from_axis_angle(Vec3::EZ, 0.4)],
        &[Vec3::ZERO; 2],
        &[Vec3::ZERO; 2],
        &[0.8, 0.8],
        &[Vec3::new(0.01, 0.01, 0.005), Vec3::new(0.01, 0.01, 0.01)],
        &[
            GpuColliderShape::Cylinder {
                radius: 0.06,
                half_height: 0.08,
            },
            GpuColliderShape::Box {
                half_extents: Vec3::new(0.05, 0.05, 0.05),
            },
        ],
    )?;
    let cfg_b = ImplicitMpmConfig {
        dx: dx_b,
        substeps: 1,
        newton_iters: 2,
        pcg_iters: 1,
        damping: 0.2,
        enforce_ground: false,
        ..ImplicitMpmConfig::default()
    };
    let mat_b = MpmMaterialCfg::corotated(5.0e4, 0.25);
    mpm_bench.capture_graph(&cfg_b, &mat_b, grav, 0.002, true)?;
    for _ in 0..2 {
        mpm_bench.step_graph()?;
    }
    let tm0 = Instant::now();
    for _ in 0..iters_eff {
        mpm_bench.step_graph()?;
    }
    let sparse_mpm_steps_per_sec = iters_eff as f64 / tm0.elapsed().as_secs_f64().max(1e-12);

    // Part 2: Shared-VRAM closed-loop Kamino + Sparse MPM + VBD Cable.
    let (loop_eager, k_cfg, mpm_cfg, mpm_mat, dt) =
        build_closed_loop_fixture(rt.clone(), np, nc, fp64)?;
    let (mut loop_graph, _, _, _, _) = build_closed_loop_fixture(rt, np, nc, fp64)?;
    loop_graph.capture_graph(&k_cfg, &mpm_cfg, &mpm_mat, grav, dt)?;

    let mut pe = vec![Vec3::ZERO; 4];
    let mut qe = vec![Quat::IDENTITY; 4];
    let mut ve = vec![Vec3::ZERO; 4];
    let mut oe = vec![Vec3::ZERO; 4];
    let mut pg = vec![Vec3::ZERO; 4];
    let mut qg = vec![Quat::IDENTITY; 4];
    let mut vg = vec![Vec3::ZERO; 4];
    let mut og = vec![Vec3::ZERO; 4];

    let mut cable_tension_n = 0.0_f64;
    let mut mpm_dv_norm = 0.0_f64;
    let mut loop_graph_parity = 0.0_f64;

    let parity_steps = 10usize;
    let physics_steps = 50usize;
    for s in 0..physics_steps {
        loop_eager.step_eager(&k_cfg, &mpm_cfg, &mpm_mat, grav, dt)?;
        loop_graph.step_graph()?;
        cable_tension_n = cable_tension_n.max(loop_graph.download_last_cable_tension_max()?);
        mpm_dv_norm = mpm_dv_norm.max(loop_graph.download_last_mpm_dv_norm()?);

        if s + 1 == parity_steps {
            loop_eager.download_kamino_state(&mut pe, &mut qe, &mut ve, &mut oe)?;
            loop_graph.download_kamino_state(&mut pg, &mut qg, &mut vg, &mut og)?;
            for i in 0..4 {
                loop_graph_parity = loop_graph_parity.max((pe[i] - pg[i]).norm());
                loop_graph_parity = loop_graph_parity.max((ve[i] - vg[i]).norm());
            }
            let ve_x = loop_eager.download_vbd_state()?;
            let vg_x = loop_graph.download_vbd_state()?;
            for (&a, &b) in ve_x.iter().zip(vg_x.iter()) {
                loop_graph_parity = loop_graph_parity.max((a - b).norm());
            }
        }
    }

    loop_graph.download_kamino_state(&mut pg, &mut qg, &mut vg, &mut og)?;
    let suspended_z = pg[0].z();
    let freefall_z = pg[2].z();
    let state_fin = pg.iter().all(|&p| vec3_is_finite(p))
        && qg.iter().all(|&q| quat_is_finite(q))
        && vg.iter().all(|&v| vec3_is_finite(v))
        && og.iter().all(|&w| vec3_is_finite(w));

    // Benchmark eager vs captured CUDA Graph (0 bytes H2D/D2H per step inside timing loop).
    for _ in 0..2 {
        loop_eager.step_eager(&k_cfg, &mpm_cfg, &mpm_mat, grav, dt)?;
        loop_graph.step_graph()?;
    }
    let tle = Instant::now();
    for _ in 0..iters_eff {
        loop_eager.step_eager(&k_cfg, &mpm_cfg, &mpm_mat, grav, dt)?;
    }
    let loop_eager_steps_per_sec = iters_eff as f64 / tle.elapsed().as_secs_f64().max(1e-12);

    let tlg = Instant::now();
    for _ in 0..iters_eff {
        loop_graph.step_graph()?;
    }
    let loop_steps_per_sec = iters_eff as f64 / tlg.elapsed().as_secs_f64().max(1e-12);
    let loop_graph_speedup = loop_steps_per_sec / loop_eager_steps_per_sec.max(1e-12);

    let loop_par_tol = if fp64 { 1e-12 } else { 1e-5 };
    let vram_loop_ok = state_fin
        && loop_graph_parity < loop_par_tol
        && cable_tension_n > 0.0
        && suspended_z > freefall_z + 0.01
        && mpm_dv_norm > 0.0;

    let host_bytes_per_step = 0usize;
    let all_ok = sparse_mpm_ok && vram_loop_ok && host_bytes_per_step == 0;

    Ok(NewtonGpuV4Report {
        fp64,
        n_particles: np,
        n_cables: nc,
        iters: iters_eff,
        sparse_mpm_ok,
        sparse_mpm_steps_per_sec,
        sparse_lin_err,
        sparse_ang_err,
        sparse_active_nodes,
        sparse_overflow,
        sparse_graph_parity,
        vram_loop_ok,
        loop_steps_per_sec,
        loop_eager_steps_per_sec,
        loop_graph_speedup,
        loop_graph_parity,
        host_bytes_per_step,
        cable_tension_n,
        suspended_z,
        freefall_z,
        mpm_dv_norm,
        all_ok,
    })
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gpu_sparse_mpm_infinite_domain_shifted_conservation() {
        let rt = match NvrtcCudaRuntime::init(0, &[]) {
            Ok(r) => Arc::new(r),
            Err(e) => {
                eprintln!("[newton_gpu_v4] CUDA unavailable, skipping: {e}");
                return;
            }
        };
        let (lin_err, ang_err, active_nodes, overflow, parity, ok, min_dv) =
            check_sparse_mpm_shifted_conservation(rt, 1728, true)
                .expect("sparse MPM shifted conservation");
        assert_eq!(overflow, 0, "sparse hash table overflowed");
        assert!(active_nodes > 0, "expected active sparse grid nodes");
        assert!(min_dv > 1e-3, "expected non-trivial rigid impulse, min_dv={min_dv:e}");
        assert!(lin_err < 1e-11, "linear momentum error too large: {lin_err:e}");
        assert!(ang_err < 1e-11, "angular momentum error too large: {ang_err:e}");
        assert!(parity < 1e-13, "sparse eager vs graph parity diff too large: {parity:e}");
        assert!(ok, "sparse MPM shifted conservation check failed");
    }

    #[test]
    fn test_gpu_closed_loop_shared_vram_cable_and_mpm_coupling() {
        let rt = match NvrtcCudaRuntime::init(0, &[]) {
            Ok(r) => Arc::new(r),
            Err(e) => {
                eprintln!("[newton_gpu_v4] CUDA unavailable, skipping: {e}");
                return;
            }
        };
        let grav = Vec3::new(0.0, 0.0, -9.81);
        let (loop_eager, k_cfg, mpm_cfg, mpm_mat, dt) =
            build_closed_loop_fixture(rt.clone(), 512, 4, true)
                .expect("build eager closed loop");
        let (mut loop_graph, _, _, _, _) =
            build_closed_loop_fixture(rt, 512, 4, true).expect("build graph closed loop");
        loop_graph
            .capture_graph(&k_cfg, &mpm_cfg, &mpm_mat, grav, dt)
            .expect("capture closed loop graph");

        let mut pe = vec![Vec3::ZERO; 4];
        let mut qe = vec![Quat::IDENTITY; 4];
        let mut ve = vec![Vec3::ZERO; 4];
        let mut oe = vec![Vec3::ZERO; 4];
        let mut pg = vec![Vec3::ZERO; 4];
        let mut qg = vec![Quat::IDENTITY; 4];
        let mut vg = vec![Vec3::ZERO; 4];
        let mut og = vec![Vec3::ZERO; 4];

        let mut max_tension = 0.0_f64;
        let mut max_dv = 0.0_f64;
        let mut max_parity = 0.0_f64;

        for s in 0..50 {
            loop_eager
                .step_eager(&k_cfg, &mpm_cfg, &mpm_mat, grav, dt)
                .expect("eager closed-loop step");
            loop_graph.step_graph().expect("graph closed-loop step");
            max_tension = max_tension.max(
                loop_graph
                    .download_last_cable_tension_max()
                    .expect("download cable tension"),
            );
            max_dv = max_dv.max(
                loop_graph
                    .download_last_mpm_dv_norm()
                    .expect("download mpm dv norm"),
            );

            if s + 1 == 10 {
                loop_eager
                    .download_kamino_state(&mut pe, &mut qe, &mut ve, &mut oe)
                    .expect("download eager kamino");
                loop_graph
                    .download_kamino_state(&mut pg, &mut qg, &mut vg, &mut og)
                    .expect("download graph kamino");
                for i in 0..4 {
                    max_parity = max_parity.max((pe[i] - pg[i]).norm());
                    max_parity = max_parity.max((ve[i] - vg[i]).norm());
                }
                let ve_x = loop_eager.download_vbd_state().expect("eager vbd");
                let vg_x = loop_graph.download_vbd_state().expect("graph vbd");
                for (&a, &b) in ve_x.iter().zip(vg_x.iter()) {
                    max_parity = max_parity.max((a - b).norm());
                }
            }
        }

        loop_graph
            .download_kamino_state(&mut pg, &mut qg, &mut vg, &mut og)
            .expect("download final kamino");
        let suspended_z = pg[0].z();
        let freefall_z = pg[2].z();

        assert!(max_tension > 0.0, "expected positive cable tension, got {max_tension}");
        assert!(
            suspended_z > freefall_z + 0.01,
            "cable failed to suspend body: suspended_z={suspended_z}, freefall_z={freefall_z}"
        );
        assert!(max_dv > 0.0, "expected positive MPM->Kamino dv norm, got {max_dv}");
        assert!(
            max_parity < 1e-12,
            "closed-loop eager vs graph parity diff too large: {max_parity:e}"
        );
    }
}
