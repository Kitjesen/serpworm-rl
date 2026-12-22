//! Pillar 8: GPU Coupled Two-Way MLS-MPM + CUDA-Graph Batched VBD Cable Solvers.
//!
//! Provides:
//! - [`RustNewtonGpuMpmCoupled`]: GPU-resident quadratic B-spline APIC MLS-MPM runner coupled
//!   two-way with dynamic rigid spheres via exact linear/angular momentum-conserving impulses
//!   (`impm_rigid_sphere_couple_kernel`, `impm_apply_body_dv_kernel`), supporting both eager
//!   execution and zero-sync `CudaGraphExec` replay.
//! - [`RustNewtonGpuVbdGraph`]: Batched multi-cable colored VBD runner executing full
//!   `substeps * vbd_iters` sweeps (stretch, discrete bending, ground contact, Chebyshev
//!   acceleration via `vbd_cable_copy_vec3_kernel`, and finalize) inside a single captured
//!   `CudaGraphExec` with zero host syncs or allocations per replay.
//! - [`NewtonGpuBenchReport`] & [`run_newton_gpu_benchmark`]: Self-contained GPU throughput,
//!   conservation, eager-vs-graph parity, and speedup benchmark.

use crate::implicit_mpm::{ImplicitMpmConfig, NEWTON_IMPLICIT_MPM_SRC};
use crate::mpm_materials::MpmMaterialCfg;
use crate::nvrtc_driver::{
    CudaDeviceBuf, CudaFunction, CudaGraphExec, CudaModule, CudaStream, NvrtcCudaRuntime,
};
use crate::vbd_unified::{VbdCableConfig, VBD_CABLE_CUDA_SRC};
use fg_math::{Mat3, Quat, Vec3, Vec6};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;
use std::ffi::c_void;
use std::sync::Arc;
use std::time::Instant;

const GPU_BLOCK_THREADS: u32 = 256;
const KAMINO_BLOCK_THREADS: u32 = 128;
const JACOBI_OMEGA: f64 = 0.65;
const EPS_INV_VAL: f64 = 1e-18;

/// Standalone strict-IEEE CUDA source for the batched multi-world GPU Kamino/PGS solver.
pub const NEWTON_KAMINO_GPU_SRC: &str = include_str!("../kernels/newton_kamino_gpu.cu");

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
fn vec3_is_finite(v: Vec3) -> bool {
    v.0[0].is_finite() && v.0[1].is_finite() && v.0[2].is_finite()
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

// ============================================================================
// GPU Coupled Two-Way MLS-MPM + Dynamic Rigid Spheres
// ============================================================================

/// GPU-resident Implicit/APIC MLS-MPM runner coupled two-way with dynamic rigid spheres,
/// supporting eager execution and zero-sync `CudaGraphExec` replay.
pub struct RustNewtonGpuMpmCoupled {
    rt: Arc<NvrtcCudaRuntime>,
    _module: CudaModule,
    stream: CudaStream,
    graph: Option<CudaGraphExec>,
    fn_zero_grid: CudaFunction,
    fn_p2g: CudaFunction,
    fn_grid_prep: CudaFunction,
    fn_zero_force_diag: CudaFunction,
    fn_eval_force_diag: CudaFunction,
    fn_init_pcg: CudaFunction,
    fn_grid_jacobi: CudaFunction,
    fn_rigid_couple: CudaFunction,
    fn_apply_body_dv: CudaFunction,
    fn_eval_momentum: CudaFunction,
    fn_g2p: CudaFunction,
    fp64: bool,
    n_particles: usize,
    n_bodies: usize,
    grid_dims: [usize; 3],
    n_nodes: usize,
    dx: f64,
    origin: [f64; 3],
    rigid_margin: f64,
    // Grid buffers
    d_g_mass: CudaDeviceBuf,
    d_g_mom: CudaDeviceBuf,
    d_g_v: CudaDeviceBuf,
    d_g_v_star: CudaDeviceBuf,
    d_g_f: CudaDeviceBuf,
    d_g_diag: CudaDeviceBuf,
    d_g_dv: CudaDeviceBuf,
    d_g_r: CudaDeviceBuf,
    d_g_z: CudaDeviceBuf,
    d_g_p: CudaDeviceBuf,
    d_g_hp: CudaDeviceBuf,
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
    // Rigid sphere buffers
    d_b_pos: CudaDeviceBuf,
    d_b_vel: CudaDeviceBuf,
    d_b_omega: CudaDeviceBuf,
    d_b_inv_mass: CudaDeviceBuf,
    d_b_inv_inertia: CudaDeviceBuf,
    d_b_radius: CudaDeviceBuf,
    d_b_dv: CudaDeviceBuf,
    d_b_dw: CudaDeviceBuf,
}

impl RustNewtonGpuMpmCoupled {
    /// Compile `newton_implicit_mpm.cu` via NVRTC and allocate persistent GPU buffers for
    /// `n_particles` MPM particles, `n_bodies` rigid spheres, and a dense `grid_dims` grid.
    pub fn new(
        rt: Arc<NvrtcCudaRuntime>,
        fp64: bool,
        n_particles: usize,
        n_bodies: usize,
        grid_dims: [usize; 3],
        dx: f64,
    ) -> Result<Self, String> {
        if !dx.is_finite() || dx <= 0.0 {
            return Err(format!(
                "RustNewtonGpuMpmCoupled requires finite dx > 0, got {dx}"
            ));
        }
        if grid_dims[0] == 0 || grid_dims[1] == 0 || grid_dims[2] == 0 {
            return Err(format!(
                "RustNewtonGpuMpmCoupled grid_dims must be > 0, got {grid_dims:?}"
            ));
        }
        let n_nodes = grid_dims[0]
            .checked_mul(grid_dims[1])
            .and_then(|v| v.checked_mul(grid_dims[2]))
            .ok_or_else(|| "RustNewtonGpuMpmCoupled grid node count overflow".to_string())?;
        let elem_bytes = if fp64 { 8usize } else { 4usize };
        let flag = if fp64 {
            "-DFG_USE_FP64=1"
        } else {
            "-DFG_USE_FP64=0"
        };
        let kname = if fp64 {
            "newton_implicit_mpm_coupled_f64"
        } else {
            "newton_implicit_mpm_coupled_f32"
        };
        let art = rt.compile_cached(NEWTON_IMPLICIT_MPM_SRC, kname, None, &[flag], None, true)?;
        let module = rt.load_module(&art.binary)?;
        let stream = rt.create_stream()?;

        let g1 = n_nodes.checked_mul(elem_bytes).ok_or("grid byte overflow")?;
        let g3 = g1.checked_mul(3).ok_or("grid vec3 byte overflow")?;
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

        Ok(Self {
            fn_zero_grid: module.get_function("impm_zero_grid_kernel")?,
            fn_p2g: module.get_function("impm_p2g_kernel")?,
            fn_grid_prep: module.get_function("impm_grid_prep_kernel")?,
            fn_zero_force_diag: module.get_function("impm_zero_force_diag_kernel")?,
            fn_eval_force_diag: module.get_function("impm_eval_force_diag_kernel")?,
            fn_init_pcg: module.get_function("impm_init_pcg_kernel")?,
            fn_grid_jacobi: module.get_function("impm_grid_jacobi_pcg_kernel")?,
            fn_rigid_couple: module.get_function("impm_rigid_sphere_couple_kernel")?,
            fn_apply_body_dv: module.get_function("impm_apply_body_dv_kernel")?,
            fn_eval_momentum: module.get_function("impm_eval_momentum_kernel")?,
            fn_g2p: module.get_function("impm_g2p_kernel")?,
            rt: rt.clone(),
            _module: module,
            stream,
            graph: None,
            fp64,
            n_particles,
            n_bodies,
            grid_dims,
            n_nodes,
            dx,
            origin: [0.0, 0.0, 0.0],
            rigid_margin: 0.0,
            d_g_mass: rt.alloc_zeros(g1)?,
            d_g_mom: rt.alloc_zeros(g3)?,
            d_g_v: rt.alloc_zeros(g3)?,
            d_g_v_star: rt.alloc_zeros(g3)?,
            d_g_f: rt.alloc_zeros(g3)?,
            d_g_diag: rt.alloc_zeros(g3)?,
            d_g_dv: rt.alloc_zeros(g3)?,
            d_g_r: rt.alloc_zeros(g3)?,
            d_g_z: rt.alloc_zeros(g3)?,
            d_g_p: rt.alloc_zeros(g3)?,
            d_g_hp: rt.alloc_zeros(g3)?,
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
            d_b_vel: rt.alloc_zeros(b3)?,
            d_b_omega: rt.alloc_zeros(b3)?,
            d_b_inv_mass: rt.alloc_zeros(b1)?,
            d_b_inv_inertia: rt.alloc_zeros(b3)?,
            d_b_radius: rt.alloc_zeros(b1)?,
            d_b_dv: rt.alloc_zeros(b3)?,
            d_b_dw: rt.alloc_zeros(b3)?,
        })
    }

    /// Set the world-space origin of grid cell `(0, 0, 0)`. Invalidates any captured graph.
    pub fn set_origin(&mut self, origin: [f64; 3]) {
        self.origin = origin;
        self.graph = None;
    }

    /// Set optional contact margin added to rigid sphere radii. Invalidates any captured graph.
    pub fn set_rigid_margin(&mut self, margin: f64) {
        self.rigid_margin = margin.max(0.0);
        self.graph = None;
    }

    /// Return `true` when compiled in strict IEEE FP64 mode.
    #[inline]
    pub fn is_fp64(&self) -> bool {
        self.fp64
    }

    /// Number of MPM particles bound to this runner.
    #[inline]
    pub fn n_particles(&self) -> usize {
        self.n_particles
    }

    /// Number of rigid spheres bound to this runner.
    #[inline]
    pub fn n_bodies(&self) -> usize {
        self.n_bodies
    }

    /// Background grid dimensions `[nx, ny, nz]`.
    #[inline]
    pub fn grid_dims(&self) -> [usize; 3] {
        self.grid_dims
    }

    /// Grid spacing `dx`.
    #[inline]
    pub fn dx(&self) -> f64 {
        self.dx
    }

    /// World-space grid origin.
    #[inline]
    pub fn origin(&self) -> [f64; 3] {
        self.origin
    }

    /// Return `true` if a `CudaGraphExec` has been captured.
    #[inline]
    pub fn has_captured_graph(&self) -> bool {
        self.graph.is_some()
    }

    /// Upload particle state arrays into pre-allocated device buffers (preserving graph validity).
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
                "RustNewtonGpuMpmCoupled::upload_particles slice length mismatch".to_string(),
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

    /// Upload rigid sphere state and inertia arrays into pre-allocated device buffers
    /// and zero accumulated impulse delta buffers (`body_dv`, `body_dw`).
    #[allow(clippy::too_many_arguments)]
    pub fn upload_bodies(
        &self,
        pos: &[Vec3],
        vel: &[Vec3],
        omega: &[Vec3],
        inv_mass: &[f64],
        inv_inertia: &[Vec3],
        radius: &[f64],
    ) -> Result<(), String> {
        let nb = self.n_bodies;
        if pos.len() != nb
            || vel.len() != nb
            || omega.len() != nb
            || inv_mass.len() != nb
            || inv_inertia.len() != nb
            || radius.len() != nb
        {
            return Err("RustNewtonGpuMpmCoupled::upload_bodies slice length mismatch".to_string());
        }
        if nb == 0 {
            return Ok(());
        }
        let mut pos_flat = Vec::with_capacity(nb * 3);
        let mut vel_flat = Vec::with_capacity(nb * 3);
        let mut omg_flat = Vec::with_capacity(nb * 3);
        let mut inv_i_flat = Vec::with_capacity(nb * 3);
        let zeros = vec![0.0_f64; nb * 3];
        for i in 0..nb {
            pos_flat.extend_from_slice(&pos[i].0);
            vel_flat.extend_from_slice(&vel[i].0);
            omg_flat.extend_from_slice(&omega[i].0);
            inv_i_flat.extend_from_slice(&inv_inertia[i].0);
        }
        upload_real_slice(&self.d_b_pos, &pos_flat, self.fp64)?;
        upload_real_slice(&self.d_b_vel, &vel_flat, self.fp64)?;
        upload_real_slice(&self.d_b_omega, &omg_flat, self.fp64)?;
        upload_real_slice(&self.d_b_inv_mass, inv_mass, self.fp64)?;
        upload_real_slice(&self.d_b_inv_inertia, &inv_i_flat, self.fp64)?;
        upload_real_slice(&self.d_b_radius, radius, self.fp64)?;
        upload_real_slice(&self.d_b_dv, &zeros, self.fp64)?;
        upload_real_slice(&self.d_b_dw, &zeros, self.fp64)?;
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
                "RustNewtonGpuMpmCoupled::download_particles slice length mismatch".to_string(),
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

    /// Download updated rigid sphere positions, linear velocities, and angular velocities.
    pub fn download_bodies(
        &self,
        pos: &mut [Vec3],
        vel: &mut [Vec3],
        omega: &mut [Vec3],
    ) -> Result<(), String> {
        let nb = self.n_bodies;
        if pos.len() != nb || vel.len() != nb || omega.len() != nb {
            return Err(
                "RustNewtonGpuMpmCoupled::download_bodies slice length mismatch".to_string(),
            );
        }
        if nb == 0 {
            return Ok(());
        }
        let mut pos_flat = vec![0.0_f64; nb * 3];
        let mut vel_flat = vec![0.0_f64; nb * 3];
        let mut omg_flat = vec![0.0_f64; nb * 3];
        download_real_slice(&self.d_b_pos, &mut pos_flat, self.fp64)?;
        download_real_slice(&self.d_b_vel, &mut vel_flat, self.fp64)?;
        download_real_slice(&self.d_b_omega, &mut omg_flat, self.fp64)?;
        for i in 0..nb {
            pos[i] = Vec3::new(pos_flat[3 * i], pos_flat[3 * i + 1], pos_flat[3 * i + 2]);
            vel[i] = Vec3::new(vel_flat[3 * i], vel_flat[3 * i + 1], vel_flat[3 * i + 2]);
            omega[i] = Vec3::new(omg_flat[3 * i], omg_flat[3 * i + 1], omg_flat[3 * i + 2]);
        }
        Ok(())
    }

    /// Evaluate total active grid `(linear_momentum, angular_momentum)` about the world origin
    /// on the GPU via `impm_eval_momentum_kernel`.
    pub fn eval_grid_momentum_gpu(&self) -> Result<(Vec3, Vec3), String> {
        self.rt.ensure_current_device()?;
        let fp64 = self.fp64;
        let mut n_nodes_u = self.n_nodes as u64;
        let mut ny_u = self.grid_dims[1] as u64;
        let mut nz_u = self.grid_dims[2] as u64;
        let mut ox = ScalarArg::from_f64(self.origin[0], fp64);
        let mut oy = ScalarArg::from_f64(self.origin[1], fp64);
        let mut oz = ScalarArg::from_f64(self.origin[2], fp64);
        let mut dx_a = ScalarArg::from_f64(self.dx, fp64);
        let mut p_g_mass = self.d_g_mass.device_ptr();
        let mut p_g_v = self.d_g_v.device_ptr();
        let mut p_out = self.d_pl_out.device_ptr();
        let grid_x = self
            .n_nodes
            .max(1)
            .div_ceil(GPU_BLOCK_THREADS as usize)
            .clamp(1, 256) as u32;
        unsafe {
            self.d_pl_out.zero_async(self.stream.raw())?;
            let mut params = [
                (&mut n_nodes_u as *mut u64).cast::<c_void>(),
                (&mut ny_u as *mut u64).cast::<c_void>(),
                (&mut nz_u as *mut u64).cast::<c_void>(),
                ox.as_mut_ptr(),
                oy.as_mut_ptr(),
                oz.as_mut_ptr(),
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

    fn validate_step_cfg(&self, cfg: &ImplicitMpmConfig, dt: f64) -> Result<(), String> {
        if !cfg.dx.is_finite() || cfg.dx <= 0.0 {
            return Err(format!("ImplicitMpmConfig.dx must be > 0, got {}", cfg.dx));
        }
        if cfg.substeps == 0 {
            return Err("ImplicitMpmConfig.substeps must be >= 1".to_string());
        }
        if !dt.is_finite() || dt <= 0.0 {
            return Err(format!(
                "RustNewtonGpuMpmCoupled requires finite dt > 0, got {dt}"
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

    fn enqueue_step(
        &self,
        cfg: &ImplicitMpmConfig,
        mat: &MpmMaterialCfg,
        gravity: Vec3,
        dt: f64,
        advance_bodies: bool,
    ) -> Result<(), String> {
        if self.n_particles == 0 {
            return Ok(());
        }
        let fp64 = self.fp64;
        let stream = self.stream.raw();
        let dt_sub = dt / cfg.substeps as f64;
        let inv_dx = 1.0 / self.dx;
        let damp_factor = (-cfg.damping.max(0.0) * dt_sub).exp();
        let block = [GPU_BLOCK_THREADS, 1, 1];
        let g_grid = grid_1d(self.n_nodes);
        let p_grid = grid_1d(self.n_particles);
        let b_grid = grid_1d(self.n_bodies);

        for _sub in 0..cfg.substeps {
            let mut n_nodes_u = self.n_nodes as u64;
            let mut n_p_u = self.n_particles as u64;
            let mut n_b_u = self.n_bodies as u64;
            let mut nx_u = self.grid_dims[0] as u64;
            let mut ny_u = self.grid_dims[1] as u64;
            let mut nz_u = self.grid_dims[2] as u64;
            let mut ox = ScalarArg::from_f64(self.origin[0], fp64);
            let mut oy = ScalarArg::from_f64(self.origin[1], fp64);
            let mut oz = ScalarArg::from_f64(self.origin[2], fp64);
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

            let mut p_g_mass = self.d_g_mass.device_ptr();
            let mut p_g_mom = self.d_g_mom.device_ptr();
            let mut p_g_v = self.d_g_v.device_ptr();
            let mut p_g_v_star = self.d_g_v_star.device_ptr();
            let mut p_g_f = self.d_g_f.device_ptr();
            let mut p_g_diag = self.d_g_diag.device_ptr();
            let mut p_g_dv = self.d_g_dv.device_ptr();
            let mut p_g_r = self.d_g_r.device_ptr();
            let mut p_g_z = self.d_g_z.device_ptr();
            let mut p_g_p = self.d_g_p.device_ptr();
            let mut p_g_hp = self.d_g_hp.device_ptr();
            let mut p_pos = self.d_p_pos.device_ptr();
            let mut p_vel = self.d_p_vel.device_ptr();
            let mut p_c = self.d_p_c.device_ptr();
            let mut p_f = self.d_p_f.device_ptr();
            let mut p_vc = self.d_p_vc.device_ptr();
            let mut p_j = self.d_p_j.device_ptr();
            let mut p_mass = self.d_p_mass.device_ptr();
            let mut p_vol = self.d_p_vol.device_ptr();
            let mut p_b_pos = self.d_b_pos.device_ptr();
            let mut p_b_vel = self.d_b_vel.device_ptr();
            let mut p_b_omg = self.d_b_omega.device_ptr();
            let mut p_b_im = self.d_b_inv_mass.device_ptr();
            let mut p_b_ii = self.d_b_inv_inertia.device_ptr();
            let mut p_b_rad = self.d_b_radius.device_ptr();
            let mut p_b_dv = self.d_b_dv.device_ptr();
            let mut p_b_dw = self.d_b_dw.device_ptr();

            unsafe {
                // 1. Zero grid
                let mut params = [
                    (&mut n_nodes_u as *mut u64).cast::<c_void>(),
                    (&mut p_g_mass as *mut u64).cast::<c_void>(),
                    (&mut p_g_mom as *mut u64).cast::<c_void>(),
                    (&mut p_g_v as *mut u64).cast::<c_void>(),
                    (&mut p_g_v_star as *mut u64).cast::<c_void>(),
                    (&mut p_g_f as *mut u64).cast::<c_void>(),
                    (&mut p_g_diag as *mut u64).cast::<c_void>(),
                    (&mut p_g_dv as *mut u64).cast::<c_void>(),
                    (&mut p_g_r as *mut u64).cast::<c_void>(),
                    (&mut p_g_z as *mut u64).cast::<c_void>(),
                    (&mut p_g_p as *mut u64).cast::<c_void>(),
                    (&mut p_g_hp as *mut u64).cast::<c_void>(),
                ];
                self.rt
                    .launch_kernel(self.fn_zero_grid, g_grid, block, 0, stream, &mut params)?;

                // 2. APIC P2G
                let mut params = [
                    (&mut n_p_u as *mut u64).cast::<c_void>(),
                    (&mut nx_u as *mut u64).cast::<c_void>(),
                    (&mut ny_u as *mut u64).cast::<c_void>(),
                    (&mut nz_u as *mut u64).cast::<c_void>(),
                    ox.as_mut_ptr(),
                    oy.as_mut_ptr(),
                    oz.as_mut_ptr(),
                    dx_a.as_mut_ptr(),
                    inv_dx_a.as_mut_ptr(),
                    (&mut p_pos as *mut u64).cast::<c_void>(),
                    (&mut p_vel as *mut u64).cast::<c_void>(),
                    (&mut p_c as *mut u64).cast::<c_void>(),
                    (&mut p_mass as *mut u64).cast::<c_void>(),
                    (&mut p_g_mass as *mut u64).cast::<c_void>(),
                    (&mut p_g_mom as *mut u64).cast::<c_void>(),
                ];
                self.rt
                    .launch_kernel(self.fn_p2g, p_grid, block, 0, stream, &mut params)?;

                // 3. Grid free velocity v_star
                let mut params = [
                    (&mut n_nodes_u as *mut u64).cast::<c_void>(),
                    (&mut ny_u as *mut u64).cast::<c_void>(),
                    (&mut nz_u as *mut u64).cast::<c_void>(),
                    oz.as_mut_ptr(),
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
                self.rt
                    .launch_kernel(self.fn_grid_prep, g_grid, block, 0, stream, &mut params)?;

                // 4. Zero-sync Newton-Jacobi implicit grid solves (fully graph-capturable)
                for _newton in 0..cfg.newton_iters {
                    let mut params = [
                        (&mut n_nodes_u as *mut u64).cast::<c_void>(),
                        (&mut p_g_f as *mut u64).cast::<c_void>(),
                        (&mut p_g_diag as *mut u64).cast::<c_void>(),
                    ];
                    self.rt.launch_kernel(
                        self.fn_zero_force_diag,
                        g_grid,
                        block,
                        0,
                        stream,
                        &mut params,
                    )?;

                    let mut p_null_spd: u64 = 0;
                    let mut params = [
                        (&mut n_p_u as *mut u64).cast::<c_void>(),
                        (&mut nx_u as *mut u64).cast::<c_void>(),
                        (&mut ny_u as *mut u64).cast::<c_void>(),
                        (&mut nz_u as *mut u64).cast::<c_void>(),
                        ox.as_mut_ptr(),
                        oy.as_mut_ptr(),
                        oz.as_mut_ptr(),
                        dx_a.as_mut_ptr(),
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
                        (&mut p_g_v as *mut u64).cast::<c_void>(),
                        (&mut p_g_f as *mut u64).cast::<c_void>(),
                        (&mut p_g_diag as *mut u64).cast::<c_void>(),
                        (&mut p_null_spd as *mut u64).cast::<c_void>(),
                        (&mut p_null_spd as *mut u64).cast::<c_void>(),
                    ];
                    self.rt.launch_kernel(
                        self.fn_eval_force_diag,
                        p_grid,
                        block,
                        0,
                        stream,
                        &mut params,
                    )?;

                    let mut params = [
                        (&mut n_nodes_u as *mut u64).cast::<c_void>(),
                        (&mut nz_u as *mut u64).cast::<c_void>(),
                        oz.as_mut_ptr(),
                        dx_a.as_mut_ptr(),
                        dt_a.as_mut_ptr(),
                        gz0.as_mut_ptr(),
                        (&mut enforce_g as *mut i32).cast::<c_void>(),
                        (&mut p_g_mass as *mut u64).cast::<c_void>(),
                        (&mut p_g_v as *mut u64).cast::<c_void>(),
                        (&mut p_g_v_star as *mut u64).cast::<c_void>(),
                        (&mut p_g_f as *mut u64).cast::<c_void>(),
                        (&mut p_g_diag as *mut u64).cast::<c_void>(),
                        (&mut p_g_dv as *mut u64).cast::<c_void>(),
                        (&mut p_g_r as *mut u64).cast::<c_void>(),
                        (&mut p_g_z as *mut u64).cast::<c_void>(),
                        (&mut p_g_p as *mut u64).cast::<c_void>(),
                    ];
                    self.rt.launch_kernel(
                        self.fn_init_pcg,
                        g_grid,
                        block,
                        0,
                        stream,
                        &mut params,
                    )?;

                    let mut params = [
                        (&mut n_nodes_u as *mut u64).cast::<c_void>(),
                        (&mut nz_u as *mut u64).cast::<c_void>(),
                        oz.as_mut_ptr(),
                        dx_a.as_mut_ptr(),
                        omega_a.as_mut_ptr(),
                        gz0.as_mut_ptr(),
                        gmu.as_mut_ptr(),
                        (&mut enforce_g as *mut i32).cast::<c_void>(),
                        (&mut p_g_mass as *mut u64).cast::<c_void>(),
                        (&mut p_g_diag as *mut u64).cast::<c_void>(),
                        (&mut p_g_r as *mut u64).cast::<c_void>(),
                        (&mut p_g_v as *mut u64).cast::<c_void>(),
                    ];
                    self.rt.launch_kernel(
                        self.fn_grid_jacobi,
                        g_grid,
                        block,
                        0,
                        stream,
                        &mut params,
                    )?;
                }

                // 5. Two-way exact momentum-conserving grid <-> rigid sphere impulse coupling
                if self.n_bodies > 0 {
                    let mut params = [
                        (&mut n_nodes_u as *mut u64).cast::<c_void>(),
                        (&mut ny_u as *mut u64).cast::<c_void>(),
                        (&mut nz_u as *mut u64).cast::<c_void>(),
                        ox.as_mut_ptr(),
                        oy.as_mut_ptr(),
                        oz.as_mut_ptr(),
                        dx_a.as_mut_ptr(),
                        (&mut n_b_u as *mut u64).cast::<c_void>(),
                        rmargin.as_mut_ptr(),
                        rmu.as_mut_ptr(),
                        (&mut p_g_mass as *mut u64).cast::<c_void>(),
                        (&mut p_g_v as *mut u64).cast::<c_void>(),
                        (&mut p_b_pos as *mut u64).cast::<c_void>(),
                        (&mut p_b_vel as *mut u64).cast::<c_void>(),
                        (&mut p_b_omg as *mut u64).cast::<c_void>(),
                        (&mut p_b_im as *mut u64).cast::<c_void>(),
                        (&mut p_b_ii as *mut u64).cast::<c_void>(),
                        (&mut p_b_rad as *mut u64).cast::<c_void>(),
                        (&mut p_b_dv as *mut u64).cast::<c_void>(),
                        (&mut p_b_dw as *mut u64).cast::<c_void>(),
                    ];
                    self.rt.launch_kernel(
                        self.fn_rigid_couple,
                        g_grid,
                        block,
                        0,
                        stream,
                        &mut params,
                    )?;

                    // 6. Apply body impulse deltas, optionally advance positions, and zero dv/dw
                    let mut params = [
                        (&mut n_b_u as *mut u64).cast::<c_void>(),
                        dt_a.as_mut_ptr(),
                        (&mut adv_b as *mut i32).cast::<c_void>(),
                        (&mut p_b_pos as *mut u64).cast::<c_void>(),
                        (&mut p_b_vel as *mut u64).cast::<c_void>(),
                        (&mut p_b_omg as *mut u64).cast::<c_void>(),
                        (&mut p_b_dv as *mut u64).cast::<c_void>(),
                        (&mut p_b_dw as *mut u64).cast::<c_void>(),
                    ];
                    self.rt.launch_kernel(
                        self.fn_apply_body_dv,
                        b_grid,
                        block,
                        0,
                        stream,
                        &mut params,
                    )?;
                }

                // 7. APIC G2P + advection + constitutive return mapping
                let mut params = [
                    (&mut n_p_u as *mut u64).cast::<c_void>(),
                    (&mut nx_u as *mut u64).cast::<c_void>(),
                    (&mut ny_u as *mut u64).cast::<c_void>(),
                    (&mut nz_u as *mut u64).cast::<c_void>(),
                    ox.as_mut_ptr(),
                    oy.as_mut_ptr(),
                    oz.as_mut_ptr(),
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
                    (&mut p_g_v as *mut u64).cast::<c_void>(),
                    (&mut p_pos as *mut u64).cast::<c_void>(),
                    (&mut p_vel as *mut u64).cast::<c_void>(),
                    (&mut p_c as *mut u64).cast::<c_void>(),
                    (&mut p_f as *mut u64).cast::<c_void>(),
                    (&mut p_vc as *mut u64).cast::<c_void>(),
                    (&mut p_j as *mut u64).cast::<c_void>(),
                ];
                self.rt
                    .launch_kernel(self.fn_g2p, p_grid, block, 0, stream, &mut params)?;
            }
        }
        Ok(())
    }

    /// Execute one coupled macro step eagerly on the runner's non-blocking CUDA stream.
    pub fn step_eager(
        &self,
        cfg: &ImplicitMpmConfig,
        mat: &MpmMaterialCfg,
        gravity: Vec3,
        dt: f64,
        advance_bodies: bool,
    ) -> Result<(), String> {
        self.validate_step_cfg(cfg, dt)?;
        self.rt.ensure_current_device()?;
        self.enqueue_step(cfg, mat, gravity, dt, advance_bodies)?;
        unsafe { self.rt.synchronize_stream(self.stream.raw()) }
    }

    /// Capture one full coupled macro step (`substeps` including two-way rigid coupling and G2P)
    /// into an executable `CudaGraphExec` with zero host syncs or allocations during replay.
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
            self.rt
                .capture_graph(&self.stream, || self.enqueue_step(cfg, mat, gravity, dt, advance_bodies))?
        };
        self.graph = Some(graph);
        Ok(())
    }

    /// Replay the previously captured `CudaGraphExec` and synchronize its stream.
    pub fn step_graph(&self) -> Result<(), String> {
        let graph = self
            .graph
            .as_ref()
            .ok_or_else(|| "RustNewtonGpuMpmCoupled graph not captured".to_string())?;
        self.rt.ensure_current_device()?;
        unsafe {
            self.rt.launch_graph(graph, self.stream.raw())?;
            self.rt.synchronize_stream(self.stream.raw())
        }
    }

    /// Compute total `(linear_momentum, angular_momentum)` about the world origin combining MPM
    /// particles (including quadratic B-spline APIC intrinsic spin `m_p * (dx^2/4) * skew(C_p)`)
    /// and dynamic rigid spheres (`inv_mass > 0`, diagonal inertia `I_b = 1 / inv_inertia`).
    #[allow(clippy::too_many_arguments)]
    pub fn total_momentum_host(
        &self,
        p_pos: &[Vec3],
        p_vel: &[Vec3],
        p_c: &[Mat3],
        p_mass: &[f64],
        b_pos: &[Vec3],
        b_vel: &[Vec3],
        b_omega: &[Vec3],
        b_inv_mass: &[f64],
        b_inv_inertia: &[Vec3],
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
            let inv_m = b_inv_mass[b];
            if inv_m.is_finite() && inv_m > EPS_INV_VAL {
                let mb = 1.0 / inv_m;
                let pb = b_vel[b] * mb;
                lin += pb;
                ang += b_pos[b].cross(pb);
            }
            let ii = b_inv_inertia[b].0;
            let wx = if ii[0].is_finite() && ii[0] > EPS_INV_VAL {
                b_omega[b].0[0] / ii[0]
            } else {
                0.0
            };
            let wy = if ii[1].is_finite() && ii[1] > EPS_INV_VAL {
                b_omega[b].0[1] / ii[1]
            } else {
                0.0
            };
            let wz = if ii[2].is_finite() && ii[2] > EPS_INV_VAL {
                b_omega[b].0[2] / ii[2]
            } else {
                0.0
            };
            ang += Vec3::new(wx, wy, wz);
        }

        (lin, ang)
    }
}

// ============================================================================
// CUDA-Graph Batched VBD Cable Runner
// ============================================================================

/// Batched GPU colored VBD cable runner supporting full `substeps * vbd_iters` CUDA Graph capture
/// and replay with zero host syncs or allocations per step.
pub struct RustNewtonGpuVbdGraph {
    rt: Arc<NvrtcCudaRuntime>,
    _module: CudaModule,
    stream: CudaStream,
    graph: Option<CudaGraphExec>,
    fn_predict: CudaFunction,
    fn_copy_vec3: CudaFunction,
    fn_color_sweep: CudaFunction,
    fn_chebyshev: CudaFunction,
    fn_finalize: CudaFunction,
    fp64: bool,
    config: VbdCableConfig,
    rayleigh_alpha: f64,
    n_cables: usize,
    n_verts: usize,
    n_edges: usize,
    n_triples: usize,
    color_groups: Vec<(CudaDeviceBuf, usize)>,
    d_mass: Option<CudaDeviceBuf>,
    d_vert_radius: Option<CudaDeviceBuf>,
    d_pin_mask: Option<CudaDeviceBuf>,
    d_pin_pos_prev: Option<CudaDeviceBuf>,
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

impl RustNewtonGpuVbdGraph {
    /// Compile `newton_vbd_cable.cu` via NVRTC and load all kernel entry points.
    pub fn new(
        rt: Arc<NvrtcCudaRuntime>,
        config: VbdCableConfig,
        fp64: bool,
    ) -> Result<Self, String> {
        let flag = if fp64 {
            "-DFG_USE_FP64=1"
        } else {
            "-DFG_USE_FP64=0"
        };
        let kname = if fp64 {
            "newton_vbd_cable_graph_f64"
        } else {
            "newton_vbd_cable_graph_f32"
        };
        let art = rt.compile_cached(VBD_CABLE_CUDA_SRC, kname, None, &[flag], None, true)?;
        let module = rt.load_module(&art.binary)?;
        let stream = rt.create_stream()?;
        Ok(Self {
            fn_predict: module.get_function("vbd_cable_predict_kernel")?,
            fn_copy_vec3: module.get_function("vbd_cable_copy_vec3_kernel")?,
            fn_color_sweep: module.get_function("vbd_cable_color_sweep_kernel")?,
            fn_chebyshev: module.get_function("vbd_cable_chebyshev_kernel")?,
            fn_finalize: module.get_function("vbd_cable_finalize_kernel")?,
            rt,
            _module: module,
            stream,
            graph: None,
            fp64,
            config,
            rayleigh_alpha: 0.2,
            n_cables: 0,
            n_verts: 0,
            n_edges: 0,
            n_triples: 0,
            color_groups: Vec::new(),
            d_mass: None,
            d_vert_radius: None,
            d_pin_mask: None,
            d_pin_pos_prev: None,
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

    /// Return a read-only reference to the solver configuration.
    #[inline]
    pub fn config(&self) -> &VbdCableConfig {
        &self.config
    }

    /// Replace the solver configuration and invalidate any previously captured CUDA Graph.
    #[inline]
    pub fn set_config(&mut self, cfg: VbdCableConfig) {
        self.config = cfg;
        self.graph = None;
    }

    /// Return the default mass-proportional Rayleigh damping coefficient (`1/s`).
    #[inline]
    pub fn rayleigh_alpha(&self) -> f64 {
        self.rayleigh_alpha
    }

    /// Update the Rayleigh damping coefficient used inside closed-loop graph steps.
    /// Invalidates any previously captured CUDA Graph.
    #[inline]
    pub fn set_rayleigh_alpha(&mut self, alpha: f64) {
        self.rayleigh_alpha = if alpha.is_finite() { alpha.max(0.0) } else { 0.0 };
        self.graph = None;
    }

    /// Upload SO(3)-invariant per-triple scalar rest curvature magnitudes `d0 = ||t1_0 - t0_0|| >= 0` (`[n_triples]`).
    /// Invalidates any previously captured CUDA Graph.
    pub fn upload_triple_rest_d0(&mut self, rest_d0: &[f64]) -> Result<(), String> {
        if rest_d0.len() != self.n_triples {
            return Err(format!(
                "upload_triple_rest_d0 len {} != n_triples {}",
                rest_d0.len(),
                self.n_triples
            ));
        }
        for (ti, &val) in rest_d0.iter().enumerate() {
            if !val.is_finite() || val < 0.0 {
                return Err(format!(
                    "upload_triple_rest_d0[{ti}] must be finite and >= 0, got {val}"
                ));
            }
        }
        self.graph = None;
        if rest_d0.is_empty() || rest_d0.iter().all(|&v| v == 0.0) {
            self.d_triple_rest_d0 = None;
            return Ok(());
        }
        self.d_triple_rest_d0 = Some(alloc_real_slice(&self.rt, rest_d0, self.fp64)?);
        Ok(())
    }

    /// Return `true` when compiled in strict IEEE FP64 mode.
    #[inline]
    pub fn is_fp64(&self) -> bool {
        self.fp64
    }

    /// Return `(n_verts, n_edges)` for the currently uploaded batched cables.
    #[inline]
    pub fn topology_counts(&self) -> (usize, usize) {
        (self.n_verts, self.n_edges)
    }

    /// Return the number of uploaded cables.
    #[inline]
    pub fn n_cables(&self) -> usize {
        self.n_cables
    }

    /// Build and upload `n_cables` disjoint cantilevered elastic cables arranged side-by-side.
    /// Uses exact 3-coloring (`lv % 3`) which is race-free across both stretch edges and
    /// consecutive 3-vertex bending triples. Invalidates any previously captured CUDA Graph.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_batched_cables(
        &mut self,
        n_cables: usize,
        verts_per_cable: usize,
        spacing: f64,
        r: f64,
        e_mod: f64,
        rho: f64,
        base_z: f64,
    ) -> Result<(), String> {
        if n_cables == 0 {
            return Err("upload_batched_cables requires n_cables >= 1".to_string());
        }
        if verts_per_cable < 2 {
            return Err("upload_batched_cables requires verts_per_cable >= 2".to_string());
        }
        if !spacing.is_finite() || spacing <= 0.0 || !r.is_finite() || r <= 0.0 {
            return Err("upload_batched_cables requires finite spacing > 0 and r > 0".to_string());
        }
        if !e_mod.is_finite() || e_mod < 0.0 || !rho.is_finite() || rho <= 0.0 || !base_z.is_finite()
        {
            return Err("upload_batched_cables material/height parameters invalid".to_string());
        }

        // Invalidate stale graph pointing to old allocations.
        self.graph = None;

        let nv = n_cables
            .checked_mul(verts_per_cable)
            .ok_or("batched cable vertex count overflow")?;
        let edges_per = verts_per_cable - 1;
        let ne = n_cables
            .checked_mul(edges_per)
            .ok_or("batched cable edge count overflow")?;
        let triples_per = verts_per_cable.saturating_sub(2);
        let nt = n_cables
            .checked_mul(triples_per)
            .ok_or("batched cable triple count overflow")?;

        let area = PI * r * r;
        let i_area = PI * r * r * r * r * 0.25;
        let ks = (e_mod * area) / spacing;
        let kb = (e_mod * i_area) / spacing;
        let edge_mass = (rho * area * spacing).max(1e-9);
        let row_gap = (4.0 * r).max(spacing);

        let mut x_flat = vec![0.0_f64; nv * 3];
        let v_flat = vec![0.0_f64; nv * 3];
        let mut mass = vec![0.0_f64; nv];
        let rad = vec![r; nv];
        let mut pin_mask = vec![0u8; nv];

        let mut edges_u32 = Vec::with_capacity(ne * 2);
        let edge_rest_len = vec![spacing; ne];
        let edge_ks = vec![ks; ne];
        let mut v2e_lists: Vec<Vec<u32>> = vec![Vec::with_capacity(2); nv];

        let mut triples_u32 = Vec::with_capacity(nt * 3);
        let triple_kb = vec![kb; nt];
        let mut v2b_lists: Vec<Vec<(u32, u8)>> = vec![Vec::with_capacity(3); nv];

        let mut colors: [Vec<u32>; 3] = [
            Vec::with_capacity(nv.div_ceil(3)),
            Vec::with_capacity(nv.div_ceil(3)),
            Vec::with_capacity(nv.div_ceil(3)),
        ];

        for c in 0..n_cables {
            let v_off = c * verts_per_cable;
            let y_c = c as f64 * row_gap;
            for lv in 0..verts_per_cable {
                let gv = v_off + lv;
                x_flat[gv * 3] = lv as f64 * spacing;
                x_flat[gv * 3 + 1] = y_c;
                x_flat[gv * 3 + 2] = base_z;
                if lv == 0 {
                    pin_mask[gv] = 1u8;
                }
                colors[lv % 3].push(gv as u32);
            }
            for le in 0..edges_per {
                let ei = (c * edges_per + le) as u32;
                let u = v_off + le;
                let v = u + 1;
                edges_u32.push(u as u32);
                edges_u32.push(v as u32);
                v2e_lists[u].push(ei);
                v2e_lists[v].push(ei);
                mass[u] += 0.5 * edge_mass;
                mass[v] += 0.5 * edge_mass;
            }
            for lt in 0..triples_per {
                let ti = (c * triples_per + lt) as u32;
                let a = v_off + lt;
                let b = a + 1;
                let cc = a + 2;
                triples_u32.push(a as u32);
                triples_u32.push(b as u32);
                triples_u32.push(cc as u32);
                v2b_lists[a].push((ti, 0u8));
                v2b_lists[b].push((ti, 1u8));
                v2b_lists[cc].push((ti, 2u8));
            }
        }

        for m in &mut mass {
            if *m < 1e-9 {
                *m = 1e-9;
            }
        }

        let mut v2e_ptr = Vec::with_capacity(nv + 1);
        let mut v2e_edge = Vec::with_capacity(ne * 2);
        v2e_ptr.push(0u32);
        for list in &v2e_lists {
            v2e_edge.extend_from_slice(list);
            v2e_ptr.push(v2e_edge.len() as u32);
        }

        self.color_groups.clear();
        for ids in &colors {
            if !ids.is_empty() {
                let buf = self.rt.alloc_slice(ids)?;
                self.color_groups.push((buf, ids.len()));
            }
        }

        self.d_mass = Some(alloc_real_slice(&self.rt, &mass, self.fp64)?);
        self.d_vert_radius = Some(alloc_real_slice(&self.rt, &rad, self.fp64)?);
        self.d_pin_mask = Some(self.rt.alloc_slice(&pin_mask)?);
        self.d_pin_pos_prev = Some(alloc_real_slice(&self.rt, &x_flat, self.fp64)?);
        self.d_pin_pos = Some(alloc_real_slice(&self.rt, &x_flat, self.fp64)?);
        self.d_v2e_ptr = Some(self.rt.alloc_slice(&v2e_ptr)?);
        self.d_v2e_edge = Some(self.rt.alloc_slice(&v2e_edge)?);
        self.d_edges = Some(self.rt.alloc_slice(&edges_u32)?);
        self.d_edge_rest_len = Some(alloc_real_slice(&self.rt, &edge_rest_len, self.fp64)?);
        self.d_edge_ks = Some(alloc_real_slice(&self.rt, &edge_ks, self.fp64)?);

        if nt > 0 {
            let mut v2b_ptr = Vec::with_capacity(nv + 1);
            let mut v2b_triple = Vec::with_capacity(nt * 3);
            let mut v2b_loc = Vec::with_capacity(nt * 3);
            v2b_ptr.push(0u32);
            for list in &v2b_lists {
                for &(ti, loc) in list {
                    v2b_triple.push(ti);
                    v2b_loc.push(loc);
                }
                v2b_ptr.push(v2b_triple.len() as u32);
            }
            self.d_v2b_ptr = Some(self.rt.alloc_slice(&v2b_ptr)?);
            self.d_v2b_triple = Some(self.rt.alloc_slice(&v2b_triple)?);
            self.d_v2b_loc = Some(self.rt.alloc_slice(&v2b_loc)?);
            self.d_triples = Some(self.rt.alloc_slice(&triples_u32)?);
            self.d_triple_kb = Some(alloc_real_slice(&self.rt, &triple_kb, self.fp64)?);
            self.d_triple_rest_d0 = None;
        } else {
            self.d_v2b_ptr = None;
            self.d_v2b_triple = None;
            self.d_v2b_loc = None;
            self.d_triples = None;
            self.d_triple_kb = None;
            self.d_triple_rest_d0 = None;
        }

        let elem_bytes = if self.fp64 { 8usize } else { 4usize };
        let pos_bytes = nv * 3 * elem_bytes;
        self.d_x = Some(alloc_real_slice(&self.rt, &x_flat, self.fp64)?);
        self.d_v = Some(alloc_real_slice(&self.rt, &v_flat, self.fp64)?);
        self.d_x_prev = Some(self.rt.alloc_zeros(pos_bytes)?);
        self.d_x_tilde = Some(self.rt.alloc_zeros(pos_bytes)?);
        self.d_x_k = Some(self.rt.alloc_zeros(pos_bytes)?);
        self.d_x_cheb_prev = Some(self.rt.alloc_zeros(pos_bytes)?);

        self.n_cables = n_cables;
        self.n_verts = nv;
        self.n_edges = ne;
        self.n_triples = nt;
        Ok(())
    }

    fn enqueue_macro_step(
        &self,
        gravity: Vec3,
        dt: f64,
        rayleigh_alpha: f64,
    ) -> Result<(), String> {
        self.enqueue_macro_step_internal(self.stream.raw(), gravity, dt, rayleigh_alpha)
    }

    pub(crate) fn enqueue_step_on_stream(
        &self,
        stream: &CudaStream,
        gravity: Vec3,
        dt: f64,
    ) -> Result<(), String> {
        self.enqueue_macro_step_internal(stream.raw(), gravity, dt, self.rayleigh_alpha)
    }

    pub(crate) fn raw_vbd_ptrs(&self) -> Result<(u64, u64, u64, u64), String> {
        let d_x = self.d_x.as_ref().ok_or("cables not uploaded")?.device_ptr();
        let d_v = self.d_v.as_ref().ok_or("cables not uploaded")?.device_ptr();
        let d_pin_prev = self
            .d_pin_pos_prev
            .as_ref()
            .ok_or("cables not uploaded")?
            .device_ptr();
        let d_pin = self
            .d_pin_pos
            .as_ref()
            .ok_or("cables not uploaded")?
            .device_ptr();
        Ok((d_x, d_v, d_pin_prev, d_pin))
    }

    pub(crate) fn upload_cable_override(
        &self,
        pos: &[Vec3],
        vel: &[Vec3],
        pin_mask: &[u8],
        pin_pos: &[Vec3],
    ) -> Result<(), String> {
        let nv = self.n_verts;
        if pos.len() != nv || vel.len() != nv || pin_mask.len() != nv || pin_pos.len() != nv {
            return Err(
                "RustNewtonGpuVbdGraph::upload_cable_override slice length mismatch".to_string(),
            );
        }
        let d_x = self.d_x.as_ref().ok_or("cables not uploaded")?;
        let d_v = self.d_v.as_ref().ok_or("cables not uploaded")?;
        let d_pm = self.d_pin_mask.as_ref().ok_or("cables not uploaded")?;
        let d_ppp = self.d_pin_pos_prev.as_ref().ok_or("cables not uploaded")?;
        let d_pp = self.d_pin_pos.as_ref().ok_or("cables not uploaded")?;
        let d_xp = self.d_x_prev.as_ref().ok_or("cables not uploaded")?;
        let d_xt = self.d_x_tilde.as_ref().ok_or("cables not uploaded")?;
        let d_xcp = self.d_x_cheb_prev.as_ref().ok_or("cables not uploaded")?;
        let mut x_flat = Vec::with_capacity(nv * 3);
        let mut v_flat = Vec::with_capacity(nv * 3);
        let mut pp_flat = Vec::with_capacity(nv * 3);
        for i in 0..nv {
            x_flat.extend_from_slice(&pos[i].0);
            v_flat.extend_from_slice(&vel[i].0);
            pp_flat.extend_from_slice(&pin_pos[i].0);
        }
        upload_real_slice(d_x, &x_flat, self.fp64)?;
        upload_real_slice(d_v, &v_flat, self.fp64)?;
        d_pm.copy_from_host(pin_mask)?;
        upload_real_slice(d_ppp, &pp_flat, self.fp64)?;
        upload_real_slice(d_pp, &pp_flat, self.fp64)?;
        upload_real_slice(d_xp, &x_flat, self.fp64)?;
        upload_real_slice(d_xt, &x_flat, self.fp64)?;
        upload_real_slice(d_xcp, &x_flat, self.fp64)?;
        Ok(())
    }

    fn enqueue_macro_step_internal(
        &self,
        stream: *mut c_void,
        gravity: Vec3,
        dt: f64,
        rayleigh_alpha: f64,
    ) -> Result<(), String> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(format!("dt must be finite and > 0, got {dt}"));
        }
        if self.n_verts == 0 {
            return Ok(());
        }
        let d_mass = self.d_mass.as_ref().ok_or("cables not uploaded")?.device_ptr();
        let d_rad = self
            .d_vert_radius
            .as_ref()
            .ok_or("cables not uploaded")?
            .device_ptr();
        let d_pin_mask = self
            .d_pin_mask
            .as_ref()
            .ok_or("cables not uploaded")?
            .device_ptr();
        let d_pin_pos_prev = self
            .d_pin_pos_prev
            .as_ref()
            .ok_or("cables not uploaded")?
            .device_ptr();
        let d_pin_pos = self
            .d_pin_pos
            .as_ref()
            .ok_or("cables not uploaded")?
            .device_ptr();
        let d_v2e_ptr = self
            .d_v2e_ptr
            .as_ref()
            .ok_or("cables not uploaded")?
            .device_ptr();
        let d_v2e_edge = self
            .d_v2e_edge
            .as_ref()
            .ok_or("cables not uploaded")?
            .device_ptr();
        let d_edges = self
            .d_edges
            .as_ref()
            .ok_or("cables not uploaded")?
            .device_ptr();
        let d_edge_len = self
            .d_edge_rest_len
            .as_ref()
            .ok_or("cables not uploaded")?
            .device_ptr();
        let d_edge_ks = self
            .d_edge_ks
            .as_ref()
            .ok_or("cables not uploaded")?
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
        let d_x = self.d_x.as_ref().ok_or("cables not uploaded")?.device_ptr();
        let d_v = self.d_v.as_ref().ok_or("cables not uploaded")?.device_ptr();
        let d_xp = self
            .d_x_prev
            .as_ref()
            .ok_or("cables not uploaded")?
            .device_ptr();
        let d_xt = self
            .d_x_tilde
            .as_ref()
            .ok_or("cables not uploaded")?
            .device_ptr();
        let d_xk = self.d_x_k.as_ref().ok_or("cables not uploaded")?.device_ptr();
        let d_xcp = self
            .d_x_cheb_prev
            .as_ref()
            .ok_or("cables not uploaded")?
            .device_ptr();

        let fp64 = self.fp64;
        let n_sub = self.config.substeps.max(1);
        let vbd_iters = self.config.vbd_iters.max(1);
        let dt_sub = dt / n_sub as f64;
        let rho = self.config.chebyshev_rho;
        let use_cheb = rho.is_finite() && rho > 0.0 && rho < 1.0;
        let rho2 = rho * rho;
        let mut enforce_g: i32 = i32::from(self.config.enforce_ground);
        let mut nv_u64 = self.n_verts as u64;
        let grid_v = grid_1d(self.n_verts);
        let block = [GPU_BLOCK_THREADS, 1, 1];

        let mut dt_a = ScalarArg::from_f64(dt_sub, fp64);
        let mut gx_a = ScalarArg::from_f64(gravity.x(), fp64);
        let mut gy_a = ScalarArg::from_f64(gravity.y(), fp64);
        let mut gz_a = ScalarArg::from_f64(gravity.z(), fp64);
        let mut ms_a = ScalarArg::from_f64(self.config.max_speed, fp64);
        let mut ra_a = ScalarArg::from_f64(rayleigh_alpha.max(0.0), fp64);
        let mut gz0_a = ScalarArg::from_f64(self.config.ground_z, fp64);
        let mut ck_a = ScalarArg::from_f64(self.config.contact_k, fp64);
        let mut cc_a = ScalarArg::from_f64(self.config.contact_c, fp64);
        let mut cm_a = ScalarArg::from_f64(self.config.contact_mu, fp64);

        let mut p_null: u64 = 0;
        let mut p_mass = d_mass;
        let mut p_rad = d_rad;
        let mut p_pin_mask = d_pin_mask;
        let mut p_pin_pos_prev = d_pin_pos_prev;
        let mut p_pin_pos = d_pin_pos;
        let mut p_v2e_ptr = d_v2e_ptr;
        let mut p_v2e_edge = d_v2e_edge;
        let mut p_edges = d_edges;
        let mut p_edge_len = d_edge_len;
        let mut p_edge_ks = d_edge_ks;
        let mut p_v2b_ptr = d_v2b_ptr;
        let mut p_v2b_tri = d_v2b_tri;
        let mut p_v2b_loc = d_v2b_loc;
        let mut p_triples = d_triples;
        let mut p_triple_kb = d_triple_kb;
        let mut p_triple_rest_d0 = d_triple_rest_d0;
        let mut p_x = d_x;
        let mut p_v = d_v;
        let mut p_xp = d_xp;
        let mut p_xt = d_xt;
        let mut p_xk = d_xk;
        let mut p_xcp = if use_cheb { d_xcp } else { 0u64 };

        for sub in 0..n_sub {
            let mut pin_alpha_a = ScalarArg::from_f64((sub + 1) as f64 / n_sub as f64, fp64);
            unsafe {
                let mut params = [
                    (&mut nv_u64 as *mut u64).cast::<c_void>(),
                    dt_a.as_mut_ptr(),
                    gx_a.as_mut_ptr(),
                    gy_a.as_mut_ptr(),
                    gz_a.as_mut_ptr(),
                    ms_a.as_mut_ptr(),
                    (&mut p_mass as *mut u64).cast::<c_void>(),
                    (&mut p_pin_mask as *mut u64).cast::<c_void>(),
                    (&mut p_pin_pos_prev as *mut u64).cast::<c_void>(),
                    (&mut p_pin_pos as *mut u64).cast::<c_void>(),
                    pin_alpha_a.as_mut_ptr(),
                    (&mut p_null as *mut u64).cast::<c_void>(),
                    (&mut p_xp as *mut u64).cast::<c_void>(),
                    (&mut p_xt as *mut u64).cast::<c_void>(),
                    (&mut p_xcp as *mut u64).cast::<c_void>(),
                    (&mut p_x as *mut u64).cast::<c_void>(),
                    (&mut p_v as *mut u64).cast::<c_void>(),
                ];
                self.rt
                    .launch_kernel(self.fn_predict, grid_v, block, 0, stream, &mut params)?;
            }

            let mut omega = 1.0_f64;
            for it in 0..vbd_iters {
                if use_cheb {
                    omega = chebyshev_omega(it, rho2, omega);
                    if it > 0 {
                        unsafe {
                            let mut params = [
                                (&mut nv_u64 as *mut u64).cast::<c_void>(),
                                (&mut p_x as *mut u64).cast::<c_void>(),
                                (&mut p_xk as *mut u64).cast::<c_void>(),
                            ];
                            self.rt.launch_kernel(
                                self.fn_copy_vec3,
                                grid_v,
                                block,
                                0,
                                stream,
                                &mut params,
                            )?;
                        }
                    }
                }

                for (c_buf, c_len) in &self.color_groups {
                    if *c_len == 0 {
                        continue;
                    }
                    let mut c_len_u = *c_len as u64;
                    let mut c_ids = c_buf.device_ptr();
                    let grid_c = grid_1d(*c_len);
                    unsafe {
                        let mut params = [
                            (&mut nv_u64 as *mut u64).cast::<c_void>(),
                            (&mut c_len_u as *mut u64).cast::<c_void>(),
                            (&mut c_ids as *mut u64).cast::<c_void>(),
                            dt_a.as_mut_ptr(),
                            ra_a.as_mut_ptr(),
                            (&mut enforce_g as *mut i32).cast::<c_void>(),
                            gz0_a.as_mut_ptr(),
                            ck_a.as_mut_ptr(),
                            cc_a.as_mut_ptr(),
                            cm_a.as_mut_ptr(),
                            (&mut p_mass as *mut u64).cast::<c_void>(),
                            (&mut p_rad as *mut u64).cast::<c_void>(),
                            (&mut p_pin_mask as *mut u64).cast::<c_void>(),
                            (&mut p_xp as *mut u64).cast::<c_void>(),
                            (&mut p_xt as *mut u64).cast::<c_void>(),
                            (&mut p_v2e_ptr as *mut u64).cast::<c_void>(),
                            (&mut p_v2e_edge as *mut u64).cast::<c_void>(),
                            (&mut p_edges as *mut u64).cast::<c_void>(),
                            (&mut p_edge_len as *mut u64).cast::<c_void>(),
                            (&mut p_edge_ks as *mut u64).cast::<c_void>(),
                            (&mut p_v2b_ptr as *mut u64).cast::<c_void>(),
                            (&mut p_v2b_tri as *mut u64).cast::<c_void>(),
                            (&mut p_v2b_loc as *mut u64).cast::<c_void>(),
                            (&mut p_triples as *mut u64).cast::<c_void>(),
                            (&mut p_triple_kb as *mut u64).cast::<c_void>(),
                            (&mut p_triple_rest_d0 as *mut u64).cast::<c_void>(),
                            (&mut p_x as *mut u64).cast::<c_void>(),
                        ];
                        self.rt.launch_kernel(
                            self.fn_color_sweep,
                            grid_c,
                            block,
                            0,
                            stream,
                            &mut params,
                        )?;
                    }
                }

                if use_cheb && it > 0 {
                    let mut om_a = ScalarArg::from_f64(omega, fp64);
                    unsafe {
                        let mut params = [
                            (&mut nv_u64 as *mut u64).cast::<c_void>(),
                            om_a.as_mut_ptr(),
                            (&mut enforce_g as *mut i32).cast::<c_void>(),
                            gz0_a.as_mut_ptr(),
                            ck_a.as_mut_ptr(),
                            (&mut p_rad as *mut u64).cast::<c_void>(),
                            (&mut p_pin_mask as *mut u64).cast::<c_void>(),
                            (&mut p_xk as *mut u64).cast::<c_void>(),
                            (&mut p_xcp as *mut u64).cast::<c_void>(),
                            (&mut p_x as *mut u64).cast::<c_void>(),
                        ];
                        self.rt.launch_kernel(
                            self.fn_chebyshev,
                            grid_v,
                            block,
                            0,
                            stream,
                            &mut params,
                        )?;
                    }
                }
            }

            unsafe {
                let mut params = [
                    (&mut nv_u64 as *mut u64).cast::<c_void>(),
                    dt_a.as_mut_ptr(),
                    ms_a.as_mut_ptr(),
                    (&mut p_pin_mask as *mut u64).cast::<c_void>(),
                    (&mut p_pin_pos_prev as *mut u64).cast::<c_void>(),
                    (&mut p_pin_pos as *mut u64).cast::<c_void>(),
                    pin_alpha_a.as_mut_ptr(),
                    (&mut p_xp as *mut u64).cast::<c_void>(),
                    (&mut p_x as *mut u64).cast::<c_void>(),
                    (&mut p_v as *mut u64).cast::<c_void>(),
                ];
                self.rt
                    .launch_kernel(self.fn_finalize, grid_v, block, 0, stream, &mut params)?;
            }
        }
        Ok(())
    }

    /// Execute one full macro step (`substeps * vbd_iters`) eagerly on the runner's CUDA stream.
    pub fn step_eager(
        &self,
        gravity: Vec3,
        dt: f64,
        rayleigh_alpha: f64,
    ) -> Result<(), String> {
        self.rt.ensure_current_device()?;
        self.enqueue_macro_step(gravity, dt, rayleigh_alpha)?;
        unsafe { self.rt.synchronize_stream(self.stream.raw()) }
    }

    /// Capture one full macro step (`substeps * vbd_iters` colored sweeps, Chebyshev snapshots,
    /// and finalize) into a `CudaGraphExec` with zero host syncs or allocations during replay.
    pub fn capture_graph(
        &mut self,
        gravity: Vec3,
        dt: f64,
        rayleigh_alpha: f64,
    ) -> Result<(), String> {
        self.rt.ensure_current_device()?;
        let graph = unsafe {
            self.rt
                .capture_graph(&self.stream, || self.enqueue_macro_step(gravity, dt, rayleigh_alpha))?
        };
        self.graph = Some(graph);
        Ok(())
    }

    /// Replay the captured `CudaGraphExec` and synchronize its stream.
    pub fn step_graph(&self) -> Result<(), String> {
        let graph = self
            .graph
            .as_ref()
            .ok_or_else(|| "RustNewtonGpuVbdGraph graph not captured".to_string())?;
        self.rt.ensure_current_device()?;
        unsafe {
            self.rt.launch_graph(graph, self.stream.raw())?;
            self.rt.synchronize_stream(self.stream.raw())
        }
    }

    /// Download all batched cable vertex positions from GPU memory.
    pub fn download_positions(&self) -> Result<Vec<Vec3>, String> {
        let nv = self.n_verts;
        if nv == 0 {
            return Ok(Vec::new());
        }
        let d_x = self.d_x.as_ref().ok_or("cables not uploaded")?;
        let mut flat = vec![0.0_f64; nv * 3];
        download_real_slice(d_x, &mut flat, self.fp64)?;
        let mut out = Vec::with_capacity(nv);
        for vi in 0..nv {
            out.push(Vec3::new(flat[vi * 3], flat[vi * 3 + 1], flat[vi * 3 + 2]));
        }
        Ok(out)
    }
}

// ============================================================================
// General SE(3) Rigid Primitive Shapes & GPU MPM Two-Way Coupling
// ============================================================================

/// Primitive rigid collider shapes shared by [`RustNewtonGpuMpmGeneral`] and
/// [`RustNewtonGpuKaminoBatch`]. Cylinders and capsules are aligned along local `+Z`.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum GpuColliderShape {
    Sphere { radius: f64 },
    Box { half_extents: Vec3 },
    Cylinder { radius: f64, half_height: f64 },
    Capsule { radius: f64, half_height: f64 },
}

impl GpuColliderShape {
    #[inline]
    fn shape_type_id(self) -> i32 {
        match self {
            Self::Sphere { .. } => 0,
            Self::Box { .. } => 1,
            Self::Cylinder { .. } => 2,
            Self::Capsule { .. } => 3,
        }
    }

    #[inline]
    fn params4(self) -> [f64; 4] {
        match self {
            Self::Sphere { radius } => [radius, 0.0, 0.0, 0.0],
            Self::Box { half_extents } => {
                [half_extents.0[0], half_extents.0[1], half_extents.0[2], 0.0]
            }
            Self::Cylinder {
                radius,
                half_height,
            } => [radius, half_height, 0.0, 0.0],
            Self::Capsule {
                radius,
                half_height,
            } => [radius, half_height, 0.0, 0.0],
        }
    }

    #[inline]
    fn max_contacts(self) -> usize {
        match self {
            Self::Sphere { .. } => 1,
            Self::Box { .. } => 8,
            Self::Cylinder { .. } => 4,
            Self::Capsule { .. } => 2,
        }
    }

    fn validate(self) -> Result<(), String> {
        match self {
            Self::Sphere { radius } => {
                if !radius.is_finite() || radius <= 0.0 {
                    return Err(format!("GpuColliderShape::Sphere radius must be > 0, got {radius}"));
                }
            }
            Self::Box { half_extents } => {
                let h = half_extents.0;
                if !vec3_is_finite(half_extents) || h[0] <= 0.0 || h[1] <= 0.0 || h[2] <= 0.0 {
                    return Err(format!(
                        "GpuColliderShape::Box half_extents must be finite and > 0, got {h:?}"
                    ));
                }
            }
            Self::Cylinder {
                radius,
                half_height,
            }
            | Self::Capsule {
                radius,
                half_height,
            } => {
                if !radius.is_finite()
                    || radius <= 0.0
                    || !half_height.is_finite()
                    || half_height < 0.0
                {
                    return Err(format!(
                        "GpuColliderShape cylinder/capsule invalid (r={radius}, hh={half_height})"
                    ));
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn quat_is_finite(q: Quat) -> bool {
    q.0[0].is_finite() && q.0[1].is_finite() && q.0[2].is_finite() && q.0[3].is_finite()
}

fn alloc_i32_slice(rt: &NvrtcCudaRuntime, data: &[i32]) -> Result<CudaDeviceBuf, String> {
    if data.is_empty() {
        rt.alloc_zeros(std::mem::size_of::<i32>())
    } else {
        rt.alloc_slice(data)
    }
}

/// GPU-resident Implicit/APIC MLS-MPM runner coupled two-way with general SE(3) rigid primitive
/// colliders (`Sphere`, `Box`, `Cylinder`, `Capsule`) with rotated inertia tensors.
pub struct RustNewtonGpuMpmGeneral {
    rt: Arc<NvrtcCudaRuntime>,
    _module: CudaModule,
    stream: CudaStream,
    graph: Option<CudaGraphExec>,
    fn_zero_grid: CudaFunction,
    fn_p2g: CudaFunction,
    fn_grid_prep: CudaFunction,
    fn_zero_force_diag: CudaFunction,
    fn_eval_force_diag: CudaFunction,
    fn_init_pcg: CudaFunction,
    fn_grid_jacobi: CudaFunction,
    fn_zero_hit_count: CudaFunction,
    fn_count_rigid_hits: CudaFunction,
    fn_rigid_general_couple: CudaFunction,
    fn_apply_body_se3: CudaFunction,
    fn_eval_momentum: CudaFunction,
    fn_g2p: CudaFunction,
    fp64: bool,
    n_particles: usize,
    n_bodies: usize,
    grid_dims: [usize; 3],
    n_nodes: usize,
    dx: f64,
    origin: [f64; 3],
    rigid_margin: f64,
    // Grid buffers
    d_g_mass: CudaDeviceBuf,
    d_g_mom: CudaDeviceBuf,
    d_g_v: CudaDeviceBuf,
    d_g_v_star: CudaDeviceBuf,
    d_g_f: CudaDeviceBuf,
    d_g_diag: CudaDeviceBuf,
    d_g_dv: CudaDeviceBuf,
    d_g_r: CudaDeviceBuf,
    d_g_z: CudaDeviceBuf,
    d_g_p: CudaDeviceBuf,
    d_g_hp: CudaDeviceBuf,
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
    // General rigid body buffers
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
}

impl RustNewtonGpuMpmGeneral {
    /// Compile `newton_implicit_mpm.cu` (cached NVRTC) and allocate GPU buffers for
    /// `n_particles` MPM particles and `n_bodies` general rigid primitive colliders.
    pub fn new(
        rt: Arc<NvrtcCudaRuntime>,
        fp64: bool,
        n_particles: usize,
        n_bodies: usize,
        grid_dims: [usize; 3],
        dx: f64,
    ) -> Result<Self, String> {
        if !dx.is_finite() || dx <= 0.0 {
            return Err(format!(
                "RustNewtonGpuMpmGeneral requires finite dx > 0, got {dx}"
            ));
        }
        if grid_dims[0] == 0 || grid_dims[1] == 0 || grid_dims[2] == 0 {
            return Err(format!(
                "RustNewtonGpuMpmGeneral grid_dims must be > 0, got {grid_dims:?}"
            ));
        }
        let n_nodes = grid_dims[0]
            .checked_mul(grid_dims[1])
            .and_then(|v| v.checked_mul(grid_dims[2]))
            .ok_or_else(|| "RustNewtonGpuMpmGeneral grid node count overflow".to_string())?;
        let elem_bytes = if fp64 { 8usize } else { 4usize };
        let flag = if fp64 {
            "-DFG_USE_FP64=1"
        } else {
            "-DFG_USE_FP64=0"
        };
        let kname = if fp64 {
            "newton_implicit_mpm_coupled_f64"
        } else {
            "newton_implicit_mpm_coupled_f32"
        };
        let art = rt.compile_cached(NEWTON_IMPLICIT_MPM_SRC, kname, None, &[flag], None, true)?;
        let module = rt.load_module(&art.binary)?;
        let stream = rt.create_stream()?;

        let g1 = n_nodes.checked_mul(elem_bytes).ok_or("grid byte overflow")?;
        let g3 = g1.checked_mul(3).ok_or("grid vec3 byte overflow")?;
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
            fn_zero_grid: module.get_function("impm_zero_grid_kernel")?,
            fn_p2g: module.get_function("impm_p2g_kernel")?,
            fn_grid_prep: module.get_function("impm_grid_prep_kernel")?,
            fn_zero_force_diag: module.get_function("impm_zero_force_diag_kernel")?,
            fn_eval_force_diag: module.get_function("impm_eval_force_diag_kernel")?,
            fn_init_pcg: module.get_function("impm_init_pcg_kernel")?,
            fn_grid_jacobi: module.get_function("impm_grid_jacobi_pcg_kernel")?,
            fn_zero_hit_count: module.get_function("impm_zero_hit_count_kernel")?,
            fn_count_rigid_hits: module.get_function("impm_count_rigid_general_hits_kernel")?,
            fn_rigid_general_couple: module.get_function("impm_rigid_general_couple_kernel")?,
            fn_apply_body_se3: module.get_function("impm_apply_body_se3_kernel")?,
            fn_eval_momentum: module.get_function("impm_eval_momentum_kernel")?,
            fn_g2p: module.get_function("impm_g2p_kernel")?,
            rt: rt.clone(),
            _module: module,
            stream,
            graph: None,
            fp64,
            n_particles,
            n_bodies,
            grid_dims,
            n_nodes,
            dx,
            origin: [0.0, 0.0, 0.0],
            rigid_margin: 0.0,
            d_g_mass: rt.alloc_zeros(g1)?,
            d_g_mom: rt.alloc_zeros(g3)?,
            d_g_v: rt.alloc_zeros(g3)?,
            d_g_v_star: rt.alloc_zeros(g3)?,
            d_g_f: rt.alloc_zeros(g3)?,
            d_g_diag: rt.alloc_zeros(g3)?,
            d_g_dv: rt.alloc_zeros(g3)?,
            d_g_r: rt.alloc_zeros(g3)?,
            d_g_z: rt.alloc_zeros(g3)?,
            d_g_p: rt.alloc_zeros(g3)?,
            d_g_hp: rt.alloc_zeros(g3)?,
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
        })
    }

    /// Update the world-space grid origin `(0, 0, 0)`. Invalidates any captured graph.
    pub fn set_origin(&mut self, origin: [f64; 3]) {
        self.origin = origin;
        self.graph = None;
    }

    /// Recenter the dense background grid origin around a new world coordinate.
    /// Invalidates any captured graph because the origin is baked as a kernel parameter.
    pub fn recenter_origin(&mut self, new_origin: [f64; 3]) {
        self.origin = new_origin;
        self.graph = None;
    }

    /// Set optional contact margin added to collider SDF evaluations. Invalidates any captured graph.
    pub fn set_rigid_margin(&mut self, margin: f64) {
        self.rigid_margin = margin.max(0.0);
        self.graph = None;
    }

    /// Return `true` when compiled in strict IEEE FP64 mode.
    #[inline]
    pub fn is_fp64(&self) -> bool {
        self.fp64
    }

    /// Number of MPM particles bound to this runner.
    #[inline]
    pub fn n_particles(&self) -> usize {
        self.n_particles
    }

    /// Number of general rigid bodies bound to this runner.
    #[inline]
    pub fn n_bodies(&self) -> usize {
        self.n_bodies
    }

    /// Background grid dimensions `[nx, ny, nz]`.
    #[inline]
    pub fn grid_dims(&self) -> [usize; 3] {
        self.grid_dims
    }

    /// Grid spacing `dx`.
    #[inline]
    pub fn dx(&self) -> f64 {
        self.dx
    }

    /// World-space grid origin.
    #[inline]
    pub fn origin(&self) -> [f64; 3] {
        self.origin
    }

    /// Return `true` if a `CudaGraphExec` has been captured.
    #[inline]
    pub fn has_captured_graph(&self) -> bool {
        self.graph.is_some()
    }

    /// Upload particle state arrays into pre-allocated device buffers (preserving graph validity).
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
                "RustNewtonGpuMpmGeneral::upload_particles slice length mismatch".to_string(),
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

    /// Upload general rigid body SE(3) states, diagonal body-frame inertias, and collider shapes.
    /// Non-positive or non-finite mass designates a static body (`inv_mass = 0`, `inv_inertia = 0`).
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
                "RustNewtonGpuMpmGeneral::upload_bodies_general slice length mismatch".to_string(),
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
            shapes[b].validate()?;
            pos_flat.extend_from_slice(&pos[b].0);
            let qn = quat[b].normalized();
            quat_flat.extend_from_slice(&qn.0);
            vel_flat.extend_from_slice(&vel[b].0);
            omg_flat.extend_from_slice(&omega[b].0);
            let m = mass[b];
            if m.is_finite() && m > 0.0 {
                inv_m.push(1.0 / m);
                let ib = i_body[b].0;
                for &ic in &ib {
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
            stype.push(shapes[b].shape_type_id());
            sparams.extend_from_slice(&shapes[b].params4());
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
                "RustNewtonGpuMpmGeneral::download_particles slice length mismatch".to_string(),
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

    /// Download updated rigid body positions, unit quaternions, linear velocities, and world angular velocities.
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
                "RustNewtonGpuMpmGeneral::download_bodies_general slice length mismatch"
                    .to_string(),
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

    /// Evaluate total active grid `(linear_momentum, angular_momentum)` about the world origin on GPU.
    pub fn eval_grid_momentum_gpu(&self) -> Result<(Vec3, Vec3), String> {
        self.rt.ensure_current_device()?;
        let fp64 = self.fp64;
        let mut n_nodes_u = self.n_nodes as u64;
        let mut ny_u = self.grid_dims[1] as u64;
        let mut nz_u = self.grid_dims[2] as u64;
        let mut ox = ScalarArg::from_f64(self.origin[0], fp64);
        let mut oy = ScalarArg::from_f64(self.origin[1], fp64);
        let mut oz = ScalarArg::from_f64(self.origin[2], fp64);
        let mut dx_a = ScalarArg::from_f64(self.dx, fp64);
        let mut p_g_mass = self.d_g_mass.device_ptr();
        let mut p_g_v = self.d_g_v.device_ptr();
        let mut p_out = self.d_pl_out.device_ptr();
        let grid_x = self
            .n_nodes
            .max(1)
            .div_ceil(GPU_BLOCK_THREADS as usize)
            .clamp(1, 256) as u32;
        unsafe {
            self.d_pl_out.zero_async(self.stream.raw())?;
            let mut params = [
                (&mut n_nodes_u as *mut u64).cast::<c_void>(),
                (&mut ny_u as *mut u64).cast::<c_void>(),
                (&mut nz_u as *mut u64).cast::<c_void>(),
                ox.as_mut_ptr(),
                oy.as_mut_ptr(),
                oz.as_mut_ptr(),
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

    fn validate_step_cfg(&self, cfg: &ImplicitMpmConfig, dt: f64) -> Result<(), String> {
        if !cfg.dx.is_finite() || cfg.dx <= 0.0 {
            return Err(format!("ImplicitMpmConfig.dx must be > 0, got {}", cfg.dx));
        }
        if cfg.substeps == 0 {
            return Err("ImplicitMpmConfig.substeps must be >= 1".to_string());
        }
        if !dt.is_finite() || dt <= 0.0 {
            return Err(format!(
                "RustNewtonGpuMpmGeneral requires finite dt > 0, got {dt}"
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

    fn enqueue_step(
        &self,
        cfg: &ImplicitMpmConfig,
        mat: &MpmMaterialCfg,
        gravity: Vec3,
        dt: f64,
        advance_bodies: bool,
    ) -> Result<(), String> {
        if self.n_particles == 0 {
            return Ok(());
        }
        let fp64 = self.fp64;
        let stream = self.stream.raw();
        let dt_sub = dt / cfg.substeps as f64;
        let inv_dx = 1.0 / self.dx;
        let damp_factor = (-cfg.damping.max(0.0) * dt_sub).exp();
        let block = [GPU_BLOCK_THREADS, 1, 1];
        let g_grid = grid_1d(self.n_nodes);
        let p_grid = grid_1d(self.n_particles);
        let b_grid = grid_1d(self.n_bodies);

        for _sub in 0..cfg.substeps {
            let mut n_nodes_u = self.n_nodes as u64;
            let mut n_p_u = self.n_particles as u64;
            let mut n_b_u = self.n_bodies as u64;
            let mut nx_u = self.grid_dims[0] as u64;
            let mut ny_u = self.grid_dims[1] as u64;
            let mut nz_u = self.grid_dims[2] as u64;
            let mut ox = ScalarArg::from_f64(self.origin[0], fp64);
            let mut oy = ScalarArg::from_f64(self.origin[1], fp64);
            let mut oz = ScalarArg::from_f64(self.origin[2], fp64);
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

            let mut p_g_mass = self.d_g_mass.device_ptr();
            let mut p_g_mom = self.d_g_mom.device_ptr();
            let mut p_g_v = self.d_g_v.device_ptr();
            let mut p_g_v_star = self.d_g_v_star.device_ptr();
            let mut p_g_f = self.d_g_f.device_ptr();
            let mut p_g_diag = self.d_g_diag.device_ptr();
            let mut p_g_dv = self.d_g_dv.device_ptr();
            let mut p_g_r = self.d_g_r.device_ptr();
            let mut p_g_z = self.d_g_z.device_ptr();
            let mut p_g_p = self.d_g_p.device_ptr();
            let mut p_g_hp = self.d_g_hp.device_ptr();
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

            unsafe {
                let mut params = [
                    (&mut n_nodes_u as *mut u64).cast::<c_void>(),
                    (&mut p_g_mass as *mut u64).cast::<c_void>(),
                    (&mut p_g_mom as *mut u64).cast::<c_void>(),
                    (&mut p_g_v as *mut u64).cast::<c_void>(),
                    (&mut p_g_v_star as *mut u64).cast::<c_void>(),
                    (&mut p_g_f as *mut u64).cast::<c_void>(),
                    (&mut p_g_diag as *mut u64).cast::<c_void>(),
                    (&mut p_g_dv as *mut u64).cast::<c_void>(),
                    (&mut p_g_r as *mut u64).cast::<c_void>(),
                    (&mut p_g_z as *mut u64).cast::<c_void>(),
                    (&mut p_g_p as *mut u64).cast::<c_void>(),
                    (&mut p_g_hp as *mut u64).cast::<c_void>(),
                ];
                self.rt
                    .launch_kernel(self.fn_zero_grid, g_grid, block, 0, stream, &mut params)?;

                let mut params = [
                    (&mut n_p_u as *mut u64).cast::<c_void>(),
                    (&mut nx_u as *mut u64).cast::<c_void>(),
                    (&mut ny_u as *mut u64).cast::<c_void>(),
                    (&mut nz_u as *mut u64).cast::<c_void>(),
                    ox.as_mut_ptr(),
                    oy.as_mut_ptr(),
                    oz.as_mut_ptr(),
                    dx_a.as_mut_ptr(),
                    inv_dx_a.as_mut_ptr(),
                    (&mut p_pos as *mut u64).cast::<c_void>(),
                    (&mut p_vel as *mut u64).cast::<c_void>(),
                    (&mut p_c as *mut u64).cast::<c_void>(),
                    (&mut p_mass as *mut u64).cast::<c_void>(),
                    (&mut p_g_mass as *mut u64).cast::<c_void>(),
                    (&mut p_g_mom as *mut u64).cast::<c_void>(),
                ];
                self.rt
                    .launch_kernel(self.fn_p2g, p_grid, block, 0, stream, &mut params)?;

                let mut params = [
                    (&mut n_nodes_u as *mut u64).cast::<c_void>(),
                    (&mut ny_u as *mut u64).cast::<c_void>(),
                    (&mut nz_u as *mut u64).cast::<c_void>(),
                    oz.as_mut_ptr(),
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
                self.rt
                    .launch_kernel(self.fn_grid_prep, g_grid, block, 0, stream, &mut params)?;

                for _newton in 0..cfg.newton_iters {
                    let mut params = [
                        (&mut n_nodes_u as *mut u64).cast::<c_void>(),
                        (&mut p_g_f as *mut u64).cast::<c_void>(),
                        (&mut p_g_diag as *mut u64).cast::<c_void>(),
                    ];
                    self.rt.launch_kernel(
                        self.fn_zero_force_diag,
                        g_grid,
                        block,
                        0,
                        stream,
                        &mut params,
                    )?;

                    let mut p_null_spd: u64 = 0;
                    let mut params = [
                        (&mut n_p_u as *mut u64).cast::<c_void>(),
                        (&mut nx_u as *mut u64).cast::<c_void>(),
                        (&mut ny_u as *mut u64).cast::<c_void>(),
                        (&mut nz_u as *mut u64).cast::<c_void>(),
                        ox.as_mut_ptr(),
                        oy.as_mut_ptr(),
                        oz.as_mut_ptr(),
                        dx_a.as_mut_ptr(),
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
                        (&mut p_g_v as *mut u64).cast::<c_void>(),
                        (&mut p_g_f as *mut u64).cast::<c_void>(),
                        (&mut p_g_diag as *mut u64).cast::<c_void>(),
                        (&mut p_null_spd as *mut u64).cast::<c_void>(),
                        (&mut p_null_spd as *mut u64).cast::<c_void>(),
                    ];
                    self.rt.launch_kernel(
                        self.fn_eval_force_diag,
                        p_grid,
                        block,
                        0,
                        stream,
                        &mut params,
                    )?;

                    let mut params = [
                        (&mut n_nodes_u as *mut u64).cast::<c_void>(),
                        (&mut nz_u as *mut u64).cast::<c_void>(),
                        oz.as_mut_ptr(),
                        dx_a.as_mut_ptr(),
                        dt_a.as_mut_ptr(),
                        gz0.as_mut_ptr(),
                        (&mut enforce_g as *mut i32).cast::<c_void>(),
                        (&mut p_g_mass as *mut u64).cast::<c_void>(),
                        (&mut p_g_v as *mut u64).cast::<c_void>(),
                        (&mut p_g_v_star as *mut u64).cast::<c_void>(),
                        (&mut p_g_f as *mut u64).cast::<c_void>(),
                        (&mut p_g_diag as *mut u64).cast::<c_void>(),
                        (&mut p_g_dv as *mut u64).cast::<c_void>(),
                        (&mut p_g_r as *mut u64).cast::<c_void>(),
                        (&mut p_g_z as *mut u64).cast::<c_void>(),
                        (&mut p_g_p as *mut u64).cast::<c_void>(),
                    ];
                    self.rt.launch_kernel(
                        self.fn_init_pcg,
                        g_grid,
                        block,
                        0,
                        stream,
                        &mut params,
                    )?;

                    let mut params = [
                        (&mut n_nodes_u as *mut u64).cast::<c_void>(),
                        (&mut nz_u as *mut u64).cast::<c_void>(),
                        oz.as_mut_ptr(),
                        dx_a.as_mut_ptr(),
                        omega_a.as_mut_ptr(),
                        gz0.as_mut_ptr(),
                        gmu.as_mut_ptr(),
                        (&mut enforce_g as *mut i32).cast::<c_void>(),
                        (&mut p_g_mass as *mut u64).cast::<c_void>(),
                        (&mut p_g_diag as *mut u64).cast::<c_void>(),
                        (&mut p_g_r as *mut u64).cast::<c_void>(),
                        (&mut p_g_v as *mut u64).cast::<c_void>(),
                    ];
                    self.rt.launch_kernel(
                        self.fn_grid_jacobi,
                        g_grid,
                        block,
                        0,
                        stream,
                        &mut params,
                    )?;
                }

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
                        stream,
                        &mut params,
                    )?;

                    let mut params = [
                        (&mut n_nodes_u as *mut u64).cast::<c_void>(),
                        (&mut ny_u as *mut u64).cast::<c_void>(),
                        (&mut nz_u as *mut u64).cast::<c_void>(),
                        ox.as_mut_ptr(),
                        oy.as_mut_ptr(),
                        oz.as_mut_ptr(),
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
                        stream,
                        &mut params,
                    )?;

                    let mut params = [
                        (&mut n_nodes_u as *mut u64).cast::<c_void>(),
                        (&mut ny_u as *mut u64).cast::<c_void>(),
                        (&mut nz_u as *mut u64).cast::<c_void>(),
                        ox.as_mut_ptr(),
                        oy.as_mut_ptr(),
                        oz.as_mut_ptr(),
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
                        self.fn_rigid_general_couple,
                        g_grid,
                        block,
                        0,
                        stream,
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
                    ];
                    self.rt.launch_kernel(
                        self.fn_apply_body_se3,
                        b_grid,
                        block,
                        0,
                        stream,
                        &mut params,
                    )?;
                }

                let mut params = [
                    (&mut n_p_u as *mut u64).cast::<c_void>(),
                    (&mut nx_u as *mut u64).cast::<c_void>(),
                    (&mut ny_u as *mut u64).cast::<c_void>(),
                    (&mut nz_u as *mut u64).cast::<c_void>(),
                    ox.as_mut_ptr(),
                    oy.as_mut_ptr(),
                    oz.as_mut_ptr(),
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
                    (&mut p_g_v as *mut u64).cast::<c_void>(),
                    (&mut p_pos as *mut u64).cast::<c_void>(),
                    (&mut p_vel as *mut u64).cast::<c_void>(),
                    (&mut p_c as *mut u64).cast::<c_void>(),
                    (&mut p_f as *mut u64).cast::<c_void>(),
                    (&mut p_vc as *mut u64).cast::<c_void>(),
                    (&mut p_j as *mut u64).cast::<c_void>(),
                ];
                self.rt
                    .launch_kernel(self.fn_g2p, p_grid, block, 0, stream, &mut params)?;
            }
        }
        Ok(())
    }

    /// Execute one coupled macro step eagerly on the runner's non-blocking CUDA stream.
    pub fn step_eager(
        &self,
        cfg: &ImplicitMpmConfig,
        mat: &MpmMaterialCfg,
        gravity: Vec3,
        dt: f64,
        advance_bodies: bool,
    ) -> Result<(), String> {
        self.validate_step_cfg(cfg, dt)?;
        self.rt.ensure_current_device()?;
        self.enqueue_step(cfg, mat, gravity, dt, advance_bodies)?;
        unsafe { self.rt.synchronize_stream(self.stream.raw()) }
    }

    /// Capture one full coupled macro step into a `CudaGraphExec` with zero host syncs on replay.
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
            self.rt
                .capture_graph(&self.stream, || self.enqueue_step(cfg, mat, gravity, dt, advance_bodies))?
        };
        self.graph = Some(graph);
        Ok(())
    }

    /// Replay the previously captured `CudaGraphExec` and synchronize its stream.
    pub fn step_graph(&self) -> Result<(), String> {
        let graph = self
            .graph
            .as_ref()
            .ok_or_else(|| "RustNewtonGpuMpmGeneral graph not captured".to_string())?;
        self.rt.ensure_current_device()?;
        unsafe {
            self.rt.launch_graph(graph, self.stream.raw())?;
            self.rt.synchronize_stream(self.stream.raw())
        }
    }

    /// Compute total `(linear_momentum, angular_momentum)` about the world origin using rotated
    /// world inertia `I_w = R diag(I_b) R^T` for each general rigid body.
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
}

// ============================================================================
// Batched Multi-World GPU Kamino / Asymmetric Ratchet PGS Solver
// ============================================================================

/// Analytic terrain mode supported by [`RustNewtonGpuKaminoBatch`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum GpuTerrainMode {
    /// Flat horizontal ground plane `z = ground_z`.
    FlatGround { ground_z: f64 },
    /// Sinusoidal heightfield `z = ground_z + amp * sin(kx * x) * cos(ky * y)`.
    WavyHeightfield {
        ground_z: f64,
        amp: f64,
        kx: f64,
        ky: f64,
    },
    /// Straight cylindrical interior pipe along world `X`: `y^2 + (z - center_z)^2 <= radius^2`.
    StraightPipe { radius: f64, center_z: f64 },
}

impl GpuTerrainMode {
    fn encode(self) -> (i32, f64, f64, f64, f64) {
        match self {
            Self::FlatGround { ground_z } => (0, ground_z, 0.0, 0.0, 0.0),
            Self::WavyHeightfield {
                ground_z,
                amp,
                kx,
                ky,
            } => (1, ground_z, amp, kx, ky),
            Self::StraightPipe { radius, center_z } => (2, 0.0, radius, center_z, 0.0),
        }
    }
}

/// Static rigid body specification shared across all worlds in [`RustNewtonGpuKaminoBatch`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GpuKaminoBodySpec {
    pub mass: f64,
    pub i_body: Vec3,
    pub linear_damping: f64,
    pub angular_damping: f64,
    pub is_static: bool,
    pub collider: Option<GpuColliderShape>,
    pub friction_axis_local: Vec3,
    pub mu_fwd: f64,
    pub mu_bwd: f64,
    pub mu_lat: f64,
    pub restitution: f64,
}

/// Bilateral joint kind supported by [`RustNewtonGpuKaminoBatch`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GpuKaminoJointKind {
    Revolute,
    Prismatic,
}

/// Static joint specification shared across all worlds in [`RustNewtonGpuKaminoBatch`].
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GpuKaminoJointSpec {
    pub kind: GpuKaminoJointKind,
    pub body_a: usize,
    pub body_b: Option<usize>,
    pub local_anchor_a: Vec3,
    pub local_anchor_b: Vec3,
    pub local_axis_a: Vec3,
    pub local_axis_b: Vec3,
    pub local_rot_a: Quat,
    pub local_rot_b: Quat,
    pub erp: f64,
    pub cfm: f64,
    pub kp: f64,
    pub kd: f64,
    pub max_force: f64,
    pub limit_lower: Option<f64>,
    pub limit_upper: Option<f64>,
}

/// Stepping configuration for [`RustNewtonGpuKaminoBatch`].
#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
pub struct GpuKaminoStepConfig {
    pub substeps: usize,
    pub pgs_iters: usize,
    pub warm_scale: f64,
    pub erp: f64,
    pub cfm: f64,
    pub spec_margin: f64,
    pub use_gyroscopic: bool,
}

impl Default for GpuKaminoStepConfig {
    fn default() -> Self {
        Self {
            substeps: 2,
            pgs_iters: 24,
            warm_scale: 0.8,
            erp: 0.2,
            cfm: 1e-8,
            spec_margin: 0.005,
            use_gyroscopic: true,
        }
    }
}

/// Batched multi-world GPU articulated rigid-body + bilateral joint + asymmetric ratchet contact
/// PGS runner capable of running 4,096+ parallel worlds inside a single `CudaGraphExec` replay.
pub struct RustNewtonGpuKaminoBatch {
    rt: Arc<NvrtcCudaRuntime>,
    _module: CudaModule,
    stream: CudaStream,
    graph: Option<CudaGraphExec>,
    fn_step: CudaFunction,
    fp64: bool,
    n_worlds: usize,
    n_bodies: usize,
    n_joints: usize,
    max_contacts_per_world: usize,
    terrain: GpuTerrainMode,
    body_props: Vec<(f64, Vec3, Option<GpuColliderShape>)>,
    // Static body specs
    d_body_inv_mass: CudaDeviceBuf,
    d_body_i_body: CudaDeviceBuf,
    d_body_inv_i_body: CudaDeviceBuf,
    d_body_lin_damp: CudaDeviceBuf,
    d_body_ang_damp: CudaDeviceBuf,
    d_body_shape_type: CudaDeviceBuf,
    d_body_shape_params: CudaDeviceBuf,
    d_body_ct_offset: CudaDeviceBuf,
    d_body_fric_axis: CudaDeviceBuf,
    d_body_mu_fwd: CudaDeviceBuf,
    d_body_mu_bwd: CudaDeviceBuf,
    d_body_mu_lat: CudaDeviceBuf,
    d_body_restitution: CudaDeviceBuf,
    // Static joint specs
    d_joint_kind: CudaDeviceBuf,
    d_joint_body_a: CudaDeviceBuf,
    d_joint_body_b: CudaDeviceBuf,
    d_joint_anchor_a: CudaDeviceBuf,
    d_joint_anchor_b: CudaDeviceBuf,
    d_joint_axis_a: CudaDeviceBuf,
    d_joint_axis_b: CudaDeviceBuf,
    d_joint_rot_a: CudaDeviceBuf,
    d_joint_rot_b: CudaDeviceBuf,
    d_joint_erp: CudaDeviceBuf,
    d_joint_cfm: CudaDeviceBuf,
    d_joint_kp: CudaDeviceBuf,
    d_joint_kd: CudaDeviceBuf,
    d_joint_max_force: CudaDeviceBuf,
    d_joint_limit_lower: CudaDeviceBuf,
    d_joint_limit_upper: CudaDeviceBuf,
    // Per-world SoA dynamic buffers
    d_pos: CudaDeviceBuf,
    d_quat: CudaDeviceBuf,
    d_vel: CudaDeviceBuf,
    d_omega: CudaDeviceBuf,
    d_wrench_ext: CudaDeviceBuf,
    d_joint_target_pos: CudaDeviceBuf,
    d_joint_target_vel: CudaDeviceBuf,
    // Per-world SoA warm-start & scratch workspace
    d_vel_pre: CudaDeviceBuf,
    d_omega_pre: CudaDeviceBuf,
    d_warm_joint: CudaDeviceBuf,
    d_warm_contact: CudaDeviceBuf,
    d_iw_inv: CudaDeviceBuf,
    d_ct_body: CudaDeviceBuf,
    d_ct_geom: CudaDeviceBuf,
    d_ct_meta: CudaDeviceBuf,
}

impl RustNewtonGpuKaminoBatch {
    /// Compile `newton_kamino_gpu.cu` via NVRTC and allocate coalesced SoA GPU buffers for
    /// `n_worlds` parallel articulated rigid-body worlds.
    pub fn new(
        rt: Arc<NvrtcCudaRuntime>,
        fp64: bool,
        n_worlds: usize,
        terrain: GpuTerrainMode,
        bodies: &[GpuKaminoBodySpec],
        joints: &[GpuKaminoJointSpec],
    ) -> Result<Self, String> {
        if n_worlds == 0 {
            return Err("RustNewtonGpuKaminoBatch requires n_worlds >= 1".to_string());
        }
        if bodies.is_empty() {
            return Err("RustNewtonGpuKaminoBatch requires at least 1 body".to_string());
        }
        let n_bodies = bodies.len();
        let n_joints = joints.len();

        let mut b_inv_mass = Vec::with_capacity(n_bodies);
        let mut b_i_body = Vec::with_capacity(n_bodies * 3);
        let mut b_inv_i_body = Vec::with_capacity(n_bodies * 3);
        let mut b_ld = Vec::with_capacity(n_bodies);
        let mut b_ad = Vec::with_capacity(n_bodies);
        let mut b_stype = Vec::with_capacity(n_bodies);
        let mut b_sparams = Vec::with_capacity(n_bodies * 4);
        let mut b_ct_off = Vec::with_capacity(n_bodies);
        let mut b_fax = Vec::with_capacity(n_bodies * 3);
        let mut b_mu_f = Vec::with_capacity(n_bodies);
        let mut b_mu_b = Vec::with_capacity(n_bodies);
        let mut b_mu_l = Vec::with_capacity(n_bodies);
        let mut b_rest = Vec::with_capacity(n_bodies);

        let mut body_props = Vec::with_capacity(n_bodies);
        let mut ct_cursor = 0usize;
        for (bi, spec) in bodies.iter().enumerate() {
            let stat = spec.is_static || !spec.mass.is_finite() || spec.mass <= 0.0;
            body_props.push((
                if stat { 0.0 } else { spec.mass },
                spec.i_body,
                spec.collider,
            ));
            if stat {
                b_inv_mass.push(0.0);
                b_i_body.extend_from_slice(&[1.0, 1.0, 1.0]);
                b_inv_i_body.extend_from_slice(&[0.0, 0.0, 0.0]);
            } else {
                b_inv_mass.push(1.0 / spec.mass);
                let ib = [
                    spec.i_body.0[0].max(1e-12),
                    spec.i_body.0[1].max(1e-12),
                    spec.i_body.0[2].max(1e-12),
                ];
                b_i_body.extend_from_slice(&ib);
                b_inv_i_body.extend_from_slice(&[1.0 / ib[0], 1.0 / ib[1], 1.0 / ib[2]]);
            }
            b_ld.push(if spec.linear_damping.is_finite() {
                spec.linear_damping.max(0.0)
            } else {
                0.0
            });
            b_ad.push(if spec.angular_damping.is_finite() {
                spec.angular_damping.max(0.0)
            } else {
                0.0
            });
            b_ct_off.push(ct_cursor as i32);
            if let Some(sh) = spec.collider {
                sh.validate()?;
                b_stype.push(sh.shape_type_id());
                b_sparams.extend_from_slice(&sh.params4());
                if !stat {
                    ct_cursor += sh.max_contacts();
                }
            } else {
                b_stype.push(-1);
                b_sparams.extend_from_slice(&[0.0; 4]);
            }
            let fax = spec.friction_axis_local.normalized_or(Vec3::EX);
            b_fax.extend_from_slice(&fax.0);
            b_mu_f.push(if spec.mu_fwd.is_finite() {
                spec.mu_fwd.max(0.0)
            } else {
                0.0
            });
            b_mu_b.push(if spec.mu_bwd.is_finite() {
                spec.mu_bwd.max(0.0)
            } else {
                0.0
            });
            b_mu_l.push(if spec.mu_lat.is_finite() {
                spec.mu_lat.max(0.0)
            } else {
                0.0
            });
            b_rest.push(if spec.restitution.is_finite() {
                spec.restitution.clamp(0.0, 1.0)
            } else {
                0.0
            });
            let _ = bi;
        }
        let max_contacts_per_world = ct_cursor.max(1);

        let mut j_kind = Vec::with_capacity(n_joints);
        let mut j_ba = Vec::with_capacity(n_joints);
        let mut j_bb = Vec::with_capacity(n_joints);
        let mut j_aa = Vec::with_capacity(n_joints * 3);
        let mut j_ab = Vec::with_capacity(n_joints * 3);
        let mut j_axa = Vec::with_capacity(n_joints * 3);
        let mut j_axb = Vec::with_capacity(n_joints * 3);
        let mut j_ra = Vec::with_capacity(n_joints * 4);
        let mut j_rb = Vec::with_capacity(n_joints * 4);
        let mut j_erp = Vec::with_capacity(n_joints);
        let mut j_cfm = Vec::with_capacity(n_joints);
        let mut j_kp = Vec::with_capacity(n_joints);
        let mut j_kd = Vec::with_capacity(n_joints);
        let mut j_fmax = Vec::with_capacity(n_joints);
        let mut j_lim_lo = Vec::with_capacity(n_joints);
        let mut j_lim_hi = Vec::with_capacity(n_joints);

        for (ji, j) in joints.iter().enumerate() {
            if j.body_a >= n_bodies {
                return Err(format!(
                    "joint[{ji}] body_a {} out of range 0..{n_bodies}",
                    j.body_a
                ));
            }
            let bb_i32 = match j.body_b {
                Some(bb) => {
                    if bb >= n_bodies {
                        return Err(format!(
                            "joint[{ji}] body_b {bb} out of range 0..{n_bodies}"
                        ));
                    }
                    bb as i32
                }
                None => -1,
            };
            j_kind.push(match j.kind {
                GpuKaminoJointKind::Revolute => 0,
                GpuKaminoJointKind::Prismatic => 1,
            });
            j_ba.push(j.body_a as i32);
            j_bb.push(bb_i32);
            j_aa.extend_from_slice(&j.local_anchor_a.0);
            j_ab.extend_from_slice(&j.local_anchor_b.0);
            j_axa.extend_from_slice(&j.local_axis_a.normalized_or(Vec3::EZ).0);
            j_axb.extend_from_slice(&j.local_axis_b.normalized_or(Vec3::EZ).0);
            j_ra.extend_from_slice(&j.local_rot_a.normalized().0);
            j_rb.extend_from_slice(&j.local_rot_b.normalized().0);
            j_erp.push(j.erp);
            j_cfm.push(j.cfm);
            j_kp.push(j.kp);
            j_kd.push(j.kd);
            j_fmax.push(j.max_force);
            j_lim_lo.push(match j.limit_lower {
                Some(v) if v.is_finite() => v,
                _ => f64::NAN,
            });
            j_lim_hi.push(match j.limit_upper {
                Some(v) if v.is_finite() => v,
                _ => f64::NAN,
            });
        }

        let elem_bytes = if fp64 { 8usize } else { 4usize };
        let flag = if fp64 {
            "-DFG_USE_FP64=1"
        } else {
            "-DFG_USE_FP64=0"
        };
        let kname = if fp64 {
            "newton_kamino_gpu_f64"
        } else {
            "newton_kamino_gpu_f32"
        };
        let art = rt.compile_cached(NEWTON_KAMINO_GPU_SRC, kname, None, &[flag], None, true)?;
        let module = rt.load_module(&art.binary)?;
        let stream = rt.create_stream()?;
        let fn_step = module.get_function("nk_gpu_step_worlds_kernel")?;

        let wb = n_worlds
            .checked_mul(n_bodies)
            .ok_or("kamino batch n_worlds * n_bodies overflow")?;
        let wj = n_worlds
            .checked_mul(n_joints.max(1))
            .ok_or("kamino batch n_worlds * n_joints overflow")?;
        let wc = n_worlds
            .checked_mul(max_contacts_per_world)
            .ok_or("kamino batch n_worlds * max_contacts overflow")?;

        let wb3 = wb.checked_mul(3).and_then(|v| v.checked_mul(elem_bytes)).ok_or("buf overflow")?;
        let wb4 = wb.checked_mul(4).and_then(|v| v.checked_mul(elem_bytes)).ok_or("buf overflow")?;
        let wb6 = wb.checked_mul(6).and_then(|v| v.checked_mul(elem_bytes)).ok_or("buf overflow")?;
        let wb9 = wb.checked_mul(9).and_then(|v| v.checked_mul(elem_bytes)).ok_or("buf overflow")?;
        let wj1 = wj.checked_mul(elem_bytes).ok_or("buf overflow")?;
        let wj8 = wj.checked_mul(8).and_then(|v| v.checked_mul(elem_bytes)).ok_or("buf overflow")?;
        let wc_i = wc.checked_mul(std::mem::size_of::<i32>()).ok_or("buf overflow")?;
        let wc3 = wc.checked_mul(3).and_then(|v| v.checked_mul(elem_bytes)).ok_or("buf overflow")?;
        let wc4 = wc.checked_mul(4).and_then(|v| v.checked_mul(elem_bytes)).ok_or("buf overflow")?;
        let wc12 = wc.checked_mul(12).and_then(|v| v.checked_mul(elem_bytes)).ok_or("buf overflow")?;

        let batch = Self {
            d_body_inv_mass: alloc_real_slice(&rt, &b_inv_mass, fp64)?,
            d_body_i_body: alloc_real_slice(&rt, &b_i_body, fp64)?,
            d_body_inv_i_body: alloc_real_slice(&rt, &b_inv_i_body, fp64)?,
            d_body_lin_damp: alloc_real_slice(&rt, &b_ld, fp64)?,
            d_body_ang_damp: alloc_real_slice(&rt, &b_ad, fp64)?,
            d_body_shape_type: alloc_i32_slice(&rt, &b_stype)?,
            d_body_shape_params: alloc_real_slice(&rt, &b_sparams, fp64)?,
            d_body_ct_offset: alloc_i32_slice(&rt, &b_ct_off)?,
            d_body_fric_axis: alloc_real_slice(&rt, &b_fax, fp64)?,
            d_body_mu_fwd: alloc_real_slice(&rt, &b_mu_f, fp64)?,
            d_body_mu_bwd: alloc_real_slice(&rt, &b_mu_b, fp64)?,
            d_body_mu_lat: alloc_real_slice(&rt, &b_mu_l, fp64)?,
            d_body_restitution: alloc_real_slice(&rt, &b_rest, fp64)?,
            d_joint_kind: alloc_i32_slice(&rt, &j_kind)?,
            d_joint_body_a: alloc_i32_slice(&rt, &j_ba)?,
            d_joint_body_b: alloc_i32_slice(&rt, &j_bb)?,
            d_joint_anchor_a: alloc_real_slice(&rt, &j_aa, fp64)?,
            d_joint_anchor_b: alloc_real_slice(&rt, &j_ab, fp64)?,
            d_joint_axis_a: alloc_real_slice(&rt, &j_axa, fp64)?,
            d_joint_axis_b: alloc_real_slice(&rt, &j_axb, fp64)?,
            d_joint_rot_a: alloc_real_slice(&rt, &j_ra, fp64)?,
            d_joint_rot_b: alloc_real_slice(&rt, &j_rb, fp64)?,
            d_joint_erp: alloc_real_slice(&rt, &j_erp, fp64)?,
            d_joint_cfm: alloc_real_slice(&rt, &j_cfm, fp64)?,
            d_joint_kp: alloc_real_slice(&rt, &j_kp, fp64)?,
            d_joint_kd: alloc_real_slice(&rt, &j_kd, fp64)?,
            d_joint_max_force: alloc_real_slice(&rt, &j_fmax, fp64)?,
            d_joint_limit_lower: alloc_real_slice(&rt, &j_lim_lo, fp64)?,
            d_joint_limit_upper: alloc_real_slice(&rt, &j_lim_hi, fp64)?,
            d_pos: rt.alloc_zeros(wb3)?,
            d_quat: rt.alloc_zeros(wb4)?,
            d_vel: rt.alloc_zeros(wb3)?,
            d_omega: rt.alloc_zeros(wb3)?,
            d_wrench_ext: rt.alloc_zeros(wb6)?,
            d_joint_target_pos: rt.alloc_zeros(wj1)?,
            d_joint_target_vel: rt.alloc_zeros(wj1)?,
            d_vel_pre: rt.alloc_zeros(wb3)?,
            d_omega_pre: rt.alloc_zeros(wb3)?,
            d_warm_joint: rt.alloc_zeros(wj8)?,
            d_warm_contact: rt.alloc_zeros(wc3)?,
            d_iw_inv: rt.alloc_zeros(wb9)?,
            d_ct_body: rt.alloc_zeros(wc_i)?,
            d_ct_geom: rt.alloc_zeros(wc12)?,
            d_ct_meta: rt.alloc_zeros(wc4)?,
            rt,
            _module: module,
            stream,
            graph: None,
            fn_step,
            fp64,
            n_worlds,
            n_bodies,
            n_joints,
            max_contacts_per_world,
            terrain,
            body_props,
        };
        Ok(batch)
    }

    #[inline]
    pub fn is_fp64(&self) -> bool {
        self.fp64
    }

    #[inline]
    pub fn n_worlds(&self) -> usize {
        self.n_worlds
    }

    #[inline]
    pub fn n_bodies(&self) -> usize {
        self.n_bodies
    }

    #[inline]
    pub fn n_joints(&self) -> usize {
        self.n_joints
    }

    #[inline]
    pub fn max_contacts_per_world(&self) -> usize {
        self.max_contacts_per_world
    }

    #[inline]
    pub fn has_captured_graph(&self) -> bool {
        self.graph.is_some()
    }

    /// Update terrain geometry mode. Invalidates any previously captured CUDA Graph.
    pub fn set_terrain(&mut self, terrain: GpuTerrainMode) {
        self.terrain = terrain;
        self.graph = None;
    }

    /// Upload initial or reset rigid-body poses and velocities laid out as `[n_worlds * n_bodies]`.
    pub fn upload_state(
        &self,
        pos: &[Vec3],
        quat: &[Quat],
        vel: &[Vec3],
        omega: &[Vec3],
    ) -> Result<(), String> {
        let wb = self.n_worlds * self.n_bodies;
        if pos.len() != wb || quat.len() != wb || vel.len() != wb || omega.len() != wb {
            return Err("RustNewtonGpuKaminoBatch::upload_state slice length mismatch".to_string());
        }
        let nw = self.n_worlds;
        let nb = self.n_bodies;
        let mut p_soa = vec![0.0_f64; wb * 3];
        let mut q_soa = vec![0.0_f64; wb * 4];
        let mut v_soa = vec![0.0_f64; wb * 3];
        let mut o_soa = vec![0.0_f64; wb * 3];
        for w in 0..nw {
            for b in 0..nb {
                let src = w * nb + b;
                let qn = quat[src].normalized();
                for d in 0..3 {
                    let dst = (b * 3 + d) * nw + w;
                    p_soa[dst] = pos[src].0[d];
                    v_soa[dst] = vel[src].0[d];
                    o_soa[dst] = omega[src].0[d];
                }
                for d in 0..4 {
                    q_soa[(b * 4 + d) * nw + w] = qn.0[d];
                }
            }
        }
        upload_real_slice(&self.d_pos, &p_soa, self.fp64)?;
        upload_real_slice(&self.d_quat, &q_soa, self.fp64)?;
        upload_real_slice(&self.d_vel, &v_soa, self.fp64)?;
        upload_real_slice(&self.d_omega, &o_soa, self.fp64)?;
        Ok(())
    }

    /// Upload per-world joint target positions (`[n_worlds * n_joints]`) and external wrenches
    /// (`[n_worlds * n_bodies]`). Preserves captured graph validity.
    pub fn upload_controls(&self, target_pos: &[f64], ext_wrench: &[Vec6]) -> Result<(), String> {
        let nw = self.n_worlds;
        let nb = self.n_bodies;
        let nj = self.n_joints;
        if nj > 0 && target_pos.len() != nw * nj {
            return Err(format!(
                "RustNewtonGpuKaminoBatch::upload_controls target_pos len {} != {}",
                target_pos.len(),
                nw * nj
            ));
        }
        if ext_wrench.len() != nw * nb {
            return Err(format!(
                "RustNewtonGpuKaminoBatch::upload_controls ext_wrench len {} != {}",
                ext_wrench.len(),
                nw * nb
            ));
        }
        if nj > 0 {
            let mut t_soa = vec![0.0_f64; nw * nj];
            for w in 0..nw {
                for j in 0..nj {
                    t_soa[j * nw + w] = target_pos[w * nj + j];
                }
            }
            upload_real_slice(&self.d_joint_target_pos, &t_soa, self.fp64)?;
        }
        let mut w_soa = vec![0.0_f64; nw * nb * 6];
        for w in 0..nw {
            for b in 0..nb {
                let src = w * nb + b;
                for d in 0..6 {
                    w_soa[(b * 6 + d) * nw + w] = ext_wrench[src].0[d];
                }
            }
        }
        upload_real_slice(&self.d_wrench_ext, &w_soa, self.fp64)?;
        Ok(())
    }

    /// Upload per-world joint target velocities (`[n_worlds * n_joints]`).
    /// Preserves captured graph validity.
    pub fn upload_joint_target_vel(&self, vals: &[f64]) -> Result<(), String> {
        let nw = self.n_worlds;
        let nj = self.n_joints;
        if nj == 0 {
            return Ok(());
        }
        if vals.len() != nw * nj {
            return Err(format!(
                "RustNewtonGpuKaminoBatch::upload_joint_target_vel len {} != {}",
                vals.len(),
                nw * nj
            ));
        }
        let mut t_soa = vec![0.0_f64; nw * nj];
        for w in 0..nw {
            for j in 0..nj {
                t_soa[j * nw + w] = vals[w * nj + j];
            }
        }
        upload_real_slice(&self.d_joint_target_vel, &t_soa, self.fp64)
    }

    #[inline]
    pub(crate) fn body_props(&self) -> &[(f64, Vec3, Option<GpuColliderShape>)] {
        &self.body_props
    }

    /// Zero persistent PGS warm-start impulse buffers (`d_warm_joint`, `d_warm_contact`).
    pub fn clear_warm_start(&self) -> Result<(), String> {
        self.rt.ensure_current_device()?;
        unsafe {
            self.d_warm_joint.zero_async(self.stream.raw())?;
            self.d_warm_contact.zero_async(self.stream.raw())?;
            self.rt.synchronize_stream(self.stream.raw())
        }
    }

    fn validate_step_cfg(&self, cfg: &GpuKaminoStepConfig, dt: f64) -> Result<(), String> {
        if cfg.substeps == 0 {
            return Err("GpuKaminoStepConfig.substeps must be >= 1".to_string());
        }
        if cfg.pgs_iters == 0 {
            return Err("GpuKaminoStepConfig.pgs_iters must be >= 1".to_string());
        }
        if !dt.is_finite() || dt <= 0.0 {
            return Err(format!("RustNewtonGpuKaminoBatch requires finite dt > 0, got {dt}"));
        }
        if !cfg.warm_scale.is_finite()
            || !cfg.erp.is_finite()
            || !cfg.cfm.is_finite()
            || cfg.cfm < 0.0
            || !cfg.spec_margin.is_finite()
        {
            return Err("GpuKaminoStepConfig contains invalid non-finite parameter".to_string());
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn runtime(&self) -> Arc<NvrtcCudaRuntime> {
        self.rt.clone()
    }

    pub(crate) fn enqueue_step_on_stream(
        &self,
        stream: &CudaStream,
        cfg: &GpuKaminoStepConfig,
        gravity: Vec3,
        dt: f64,
    ) -> Result<(), String> {
        self.validate_step_cfg(cfg, dt)?;
        self.enqueue_step_internal(stream.raw(), cfg, gravity, dt)
    }

    #[inline]
    pub(crate) fn raw_state_ptrs(&self) -> (u64, u64, u64, u64, u64) {
        (
            self.d_pos.device_ptr(),
            self.d_quat.device_ptr(),
            self.d_vel.device_ptr(),
            self.d_omega.device_ptr(),
            self.d_wrench_ext.device_ptr(),
        )
    }

    #[inline]
    pub(crate) fn raw_wrench_ext_buf(&self) -> &CudaDeviceBuf {
        &self.d_wrench_ext
    }

    fn enqueue_step(
        &self,
        cfg: &GpuKaminoStepConfig,
        gravity: Vec3,
        dt: f64,
    ) -> Result<(), String> {
        self.enqueue_step_internal(self.stream.raw(), cfg, gravity, dt)
    }

    fn enqueue_step_internal(
        &self,
        stream: *mut c_void,
        cfg: &GpuKaminoStepConfig,
        gravity: Vec3,
        dt: f64,
    ) -> Result<(), String> {
        let fp64 = self.fp64;
        let (t_mode, gz0, tp0, tp1, tp2) = self.terrain.encode();

        let mut n_worlds_u = self.n_worlds as u64;
        let mut n_bodies_u = self.n_bodies as u64;
        let mut n_joints_u = self.n_joints as u64;
        let mut max_ct_u = self.max_contacts_per_world as u64;
        let mut substeps_i = cfg.substeps as i32;
        let mut pgs_i = cfg.pgs_iters as i32;
        let mut gyro_i = i32::from(cfg.use_gyroscopic);
        let mut t_mode_i = t_mode;
        let mut dt_a = ScalarArg::from_f64(dt, fp64);
        let mut gx = ScalarArg::from_f64(gravity.x(), fp64);
        let mut gy = ScalarArg::from_f64(gravity.y(), fp64);
        let mut gz = ScalarArg::from_f64(gravity.z(), fp64);
        let mut gz0_a = ScalarArg::from_f64(gz0, fp64);
        let mut tp0_a = ScalarArg::from_f64(tp0, fp64);
        let mut tp1_a = ScalarArg::from_f64(tp1, fp64);
        let mut tp2_a = ScalarArg::from_f64(tp2, fp64);
        let mut warm_a = ScalarArg::from_f64(cfg.warm_scale.clamp(0.0, 1.0), fp64);
        let mut erp_a = ScalarArg::from_f64(cfg.erp.clamp(0.0, 1.0), fp64);
        let mut cfm_a = ScalarArg::from_f64(cfg.cfm.max(0.0), fp64);
        let mut margin_a = ScalarArg::from_f64(cfg.spec_margin.max(0.0), fp64);

        let mut p_b_im = self.d_body_inv_mass.device_ptr();
        let mut p_b_ib = self.d_body_i_body.device_ptr();
        let mut p_b_iib = self.d_body_inv_i_body.device_ptr();
        let mut p_b_ld = self.d_body_lin_damp.device_ptr();
        let mut p_b_ad = self.d_body_ang_damp.device_ptr();
        let mut p_b_st = self.d_body_shape_type.device_ptr();
        let mut p_b_sp = self.d_body_shape_params.device_ptr();
        let mut p_b_co = self.d_body_ct_offset.device_ptr();
        let mut p_b_fa = self.d_body_fric_axis.device_ptr();
        let mut p_b_mf = self.d_body_mu_fwd.device_ptr();
        let mut p_b_mb = self.d_body_mu_bwd.device_ptr();
        let mut p_b_ml = self.d_body_mu_lat.device_ptr();
        let mut p_b_rs = self.d_body_restitution.device_ptr();

        let mut p_j_k = self.d_joint_kind.device_ptr();
        let mut p_j_ba = self.d_joint_body_a.device_ptr();
        let mut p_j_bb = self.d_joint_body_b.device_ptr();
        let mut p_j_aa = self.d_joint_anchor_a.device_ptr();
        let mut p_j_ab = self.d_joint_anchor_b.device_ptr();
        let mut p_j_xa = self.d_joint_axis_a.device_ptr();
        let mut p_j_xb = self.d_joint_axis_b.device_ptr();
        let mut p_j_ra = self.d_joint_rot_a.device_ptr();
        let mut p_j_rb = self.d_joint_rot_b.device_ptr();
        let mut p_j_erp = self.d_joint_erp.device_ptr();
        let mut p_j_cfm = self.d_joint_cfm.device_ptr();
        let mut p_j_kp = self.d_joint_kp.device_ptr();
        let mut p_j_kd = self.d_joint_kd.device_ptr();
        let mut p_j_fm = self.d_joint_max_force.device_ptr();
        let mut p_j_llo = self.d_joint_limit_lower.device_ptr();
        let mut p_j_lhi = self.d_joint_limit_upper.device_ptr();

        let mut p_pos = self.d_pos.device_ptr();
        let mut p_quat = self.d_quat.device_ptr();
        let mut p_vel = self.d_vel.device_ptr();
        let mut p_omg = self.d_omega.device_ptr();
        let mut p_wre = self.d_wrench_ext.device_ptr();
        let mut p_jtp = if self.n_joints > 0 {
            self.d_joint_target_pos.device_ptr()
        } else {
            0u64
        };
        let mut p_jtv = if self.n_joints > 0 {
            self.d_joint_target_vel.device_ptr()
        } else {
            0u64
        };
        let mut p_vel_pre = self.d_vel_pre.device_ptr();
        let mut p_omg_pre = self.d_omega_pre.device_ptr();
        let mut p_wj = self.d_warm_joint.device_ptr();
        let mut p_wc = self.d_warm_contact.device_ptr();
        let mut p_iwi = self.d_iw_inv.device_ptr();
        let mut p_cb = self.d_ct_body.device_ptr();
        let mut p_cg = self.d_ct_geom.device_ptr();
        let mut p_cm = self.d_ct_meta.device_ptr();

        let blocks = self
            .n_worlds
            .max(1)
            .div_ceil(KAMINO_BLOCK_THREADS as usize)
            .min(u32::MAX as usize) as u32;
        let grid = [blocks, 1, 1];
        let block = [KAMINO_BLOCK_THREADS, 1, 1];

        unsafe {
            let mut params = [
                (&mut n_worlds_u as *mut u64).cast::<c_void>(),
                (&mut n_bodies_u as *mut u64).cast::<c_void>(),
                (&mut n_joints_u as *mut u64).cast::<c_void>(),
                (&mut max_ct_u as *mut u64).cast::<c_void>(),
                (&mut substeps_i as *mut i32).cast::<c_void>(),
                (&mut pgs_i as *mut i32).cast::<c_void>(),
                (&mut gyro_i as *mut i32).cast::<c_void>(),
                (&mut t_mode_i as *mut i32).cast::<c_void>(),
                dt_a.as_mut_ptr(),
                gx.as_mut_ptr(),
                gy.as_mut_ptr(),
                gz.as_mut_ptr(),
                gz0_a.as_mut_ptr(),
                tp0_a.as_mut_ptr(),
                tp1_a.as_mut_ptr(),
                tp2_a.as_mut_ptr(),
                warm_a.as_mut_ptr(),
                erp_a.as_mut_ptr(),
                cfm_a.as_mut_ptr(),
                margin_a.as_mut_ptr(),
                (&mut p_b_im as *mut u64).cast::<c_void>(),
                (&mut p_b_ib as *mut u64).cast::<c_void>(),
                (&mut p_b_iib as *mut u64).cast::<c_void>(),
                (&mut p_b_ld as *mut u64).cast::<c_void>(),
                (&mut p_b_ad as *mut u64).cast::<c_void>(),
                (&mut p_b_st as *mut u64).cast::<c_void>(),
                (&mut p_b_sp as *mut u64).cast::<c_void>(),
                (&mut p_b_co as *mut u64).cast::<c_void>(),
                (&mut p_b_fa as *mut u64).cast::<c_void>(),
                (&mut p_b_mf as *mut u64).cast::<c_void>(),
                (&mut p_b_mb as *mut u64).cast::<c_void>(),
                (&mut p_b_ml as *mut u64).cast::<c_void>(),
                (&mut p_b_rs as *mut u64).cast::<c_void>(),
                (&mut p_j_k as *mut u64).cast::<c_void>(),
                (&mut p_j_ba as *mut u64).cast::<c_void>(),
                (&mut p_j_bb as *mut u64).cast::<c_void>(),
                (&mut p_j_aa as *mut u64).cast::<c_void>(),
                (&mut p_j_ab as *mut u64).cast::<c_void>(),
                (&mut p_j_xa as *mut u64).cast::<c_void>(),
                (&mut p_j_xb as *mut u64).cast::<c_void>(),
                (&mut p_j_ra as *mut u64).cast::<c_void>(),
                (&mut p_j_rb as *mut u64).cast::<c_void>(),
                (&mut p_j_erp as *mut u64).cast::<c_void>(),
                (&mut p_j_cfm as *mut u64).cast::<c_void>(),
                (&mut p_j_kp as *mut u64).cast::<c_void>(),
                (&mut p_j_kd as *mut u64).cast::<c_void>(),
                (&mut p_j_fm as *mut u64).cast::<c_void>(),
                (&mut p_j_llo as *mut u64).cast::<c_void>(),
                (&mut p_j_lhi as *mut u64).cast::<c_void>(),
                (&mut p_pos as *mut u64).cast::<c_void>(),
                (&mut p_quat as *mut u64).cast::<c_void>(),
                (&mut p_vel as *mut u64).cast::<c_void>(),
                (&mut p_omg as *mut u64).cast::<c_void>(),
                (&mut p_wre as *mut u64).cast::<c_void>(),
                (&mut p_jtp as *mut u64).cast::<c_void>(),
                (&mut p_jtv as *mut u64).cast::<c_void>(),
                (&mut p_vel_pre as *mut u64).cast::<c_void>(),
                (&mut p_omg_pre as *mut u64).cast::<c_void>(),
                (&mut p_wj as *mut u64).cast::<c_void>(),
                (&mut p_wc as *mut u64).cast::<c_void>(),
                (&mut p_iwi as *mut u64).cast::<c_void>(),
                (&mut p_cb as *mut u64).cast::<c_void>(),
                (&mut p_cg as *mut u64).cast::<c_void>(),
                (&mut p_cm as *mut u64).cast::<c_void>(),
            ];
            self.rt
                .launch_kernel(self.fn_step, grid, block, 0, stream, &mut params)
        }
    }

    /// Execute one batched macro step eagerly across all parallel worlds.
    pub fn step_eager(
        &self,
        cfg: &GpuKaminoStepConfig,
        gravity: Vec3,
        dt: f64,
    ) -> Result<(), String> {
        self.validate_step_cfg(cfg, dt)?;
        self.rt.ensure_current_device()?;
        self.enqueue_step(cfg, gravity, dt)?;
        unsafe { self.rt.synchronize_stream(self.stream.raw()) }
    }

    /// Capture one batched macro step into a `CudaGraphExec` with zero host syncs or allocations on replay.
    pub fn capture_graph(
        &mut self,
        cfg: &GpuKaminoStepConfig,
        gravity: Vec3,
        dt: f64,
    ) -> Result<(), String> {
        self.validate_step_cfg(cfg, dt)?;
        self.rt.ensure_current_device()?;
        let graph = unsafe {
            self.rt
                .capture_graph(&self.stream, || self.enqueue_step(cfg, gravity, dt))?
        };
        self.graph = Some(graph);
        Ok(())
    }

    /// Replay the captured `CudaGraphExec` across all worlds with zero allocations.
    pub fn step_graph(&self) -> Result<(), String> {
        let graph = self
            .graph
            .as_ref()
            .ok_or_else(|| "RustNewtonGpuKaminoBatch graph not captured".to_string())?;
        self.rt.ensure_current_device()?;
        unsafe {
            self.rt.launch_graph(graph, self.stream.raw())?;
            self.rt.synchronize_stream(self.stream.raw())
        }
    }

    /// Download poses and velocities laid out as `[n_worlds * n_bodies]`.
    pub fn download_poses_vels(
        &self,
        pos: &mut [Vec3],
        quat: &mut [Quat],
        vel: &mut [Vec3],
        omega: &mut [Vec3],
    ) -> Result<(), String> {
        let nw = self.n_worlds;
        let nb = self.n_bodies;
        let wb = nw * nb;
        if pos.len() != wb || quat.len() != wb || vel.len() != wb || omega.len() != wb {
            return Err(
                "RustNewtonGpuKaminoBatch::download_poses_vels slice length mismatch".to_string(),
            );
        }
        let mut p_soa = vec![0.0_f64; wb * 3];
        let mut q_soa = vec![0.0_f64; wb * 4];
        let mut v_soa = vec![0.0_f64; wb * 3];
        let mut o_soa = vec![0.0_f64; wb * 3];
        download_real_slice(&self.d_pos, &mut p_soa, self.fp64)?;
        download_real_slice(&self.d_quat, &mut q_soa, self.fp64)?;
        download_real_slice(&self.d_vel, &mut v_soa, self.fp64)?;
        download_real_slice(&self.d_omega, &mut o_soa, self.fp64)?;
        for w in 0..nw {
            for b in 0..nb {
                let dst = w * nb + b;
                pos[dst] = Vec3::new(
                    p_soa[(b * 3) * nw + w],
                    p_soa[(b * 3 + 1) * nw + w],
                    p_soa[(b * 3 + 2) * nw + w],
                );
                quat[dst] = Quat::new(
                    q_soa[(b * 4) * nw + w],
                    q_soa[(b * 4 + 1) * nw + w],
                    q_soa[(b * 4 + 2) * nw + w],
                    q_soa[(b * 4 + 3) * nw + w],
                );
                vel[dst] = Vec3::new(
                    v_soa[(b * 3) * nw + w],
                    v_soa[(b * 3 + 1) * nw + w],
                    v_soa[(b * 3 + 2) * nw + w],
                );
                omega[dst] = Vec3::new(
                    o_soa[(b * 3) * nw + w],
                    o_soa[(b * 3 + 1) * nw + w],
                    o_soa[(b * 3 + 2) * nw + w],
                );
            }
        }
        Ok(())
    }
}

/// Unified Wave 3 GPU benchmark report returned by [`run_newton_gpu_full_benchmark`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NewtonGpuFullBenchReport {
    pub fp64: bool,
    pub n_worlds: usize,
    pub n_particles: usize,
    pub n_cables: usize,
    pub iters: usize,
    pub kamino_eager_world_steps_per_sec: f64,
    pub kamino_graph_world_steps_per_sec: f64,
    pub kamino_graph_speedup: f64,
    pub kamino_max_parity_diff: f64,
    pub ratchet_asym_ok: bool,
    pub mpm_general_steps_per_sec: f64,
    pub mpm_general_lin_err: f64,
    pub mpm_general_ang_err: f64,
    pub mpm_general_ok: bool,
    pub unified_steps_per_sec: f64,
    pub vbd_graph_steps_per_sec: f64,
    pub all_ok: bool,
}

fn verify_gpu_ratchet_asymmetry(rt: Arc<NvrtcCudaRuntime>, fp64: bool) -> Result<bool, String> {
    let rad = 0.04_f64;
    let hh = 0.08_f64;
    let mass = 0.6_f64;
    let i_z = 0.5 * mass * rad * rad;
    let i_xy = mass * (3.0 * rad * rad + (2.0 * hh) * (2.0 * hh)) / 12.0;
    let body = GpuKaminoBodySpec {
        mass,
        i_body: Vec3::new(i_xy, i_xy, i_z),
        linear_damping: 0.0,
        angular_damping: 0.0,
        is_static: false,
        collider: Some(GpuColliderShape::Cylinder {
            radius: rad,
            half_height: hh,
        }),
        friction_axis_local: Vec3::EZ,
        mu_fwd: 0.1,
        mu_bwd: 0.9,
        mu_lat: 0.5,
        restitution: 0.0,
    };
    let runner = RustNewtonGpuKaminoBatch::new(
        rt,
        fp64,
        4,
        GpuTerrainMode::FlatGround { ground_z: 0.0 },
        &[body],
        &[],
    )?;
    // Lay cylinder horizontally along +X (0 deg) and +Y (90 deg yaw) so axial slip never rolls.
    let q_lay_x = Quat::from_axis_angle(Vec3::EY, 0.5 * PI);
    let q_lay_y = Quat::from_axis_angle(Vec3::EZ, 0.5 * PI) * q_lay_x;
    let pos0 = vec![
        Vec3::new(0.0, 0.0, rad),
        Vec3::new(0.0, 2.0, rad),
        Vec3::new(0.0, 4.0, rad),
        Vec3::new(0.0, 6.0, rad),
    ];
    let quat0 = vec![q_lay_x, q_lay_x, q_lay_y, q_lay_y];
    let vel0 = vec![
        Vec3::new(1.5, 0.0, 0.0),
        Vec3::new(-1.5, 0.0, 0.0),
        Vec3::new(0.0, 1.5, 0.0),
        Vec3::new(0.0, -1.5, 0.0),
    ];
    let omg0 = vec![Vec3::ZERO; 4];
    runner.upload_state(&pos0, &quat0, &vel0, &omg0)?;
    runner.clear_warm_start()?;
    let cfg = GpuKaminoStepConfig {
        substeps: 2,
        pgs_iters: 20,
        warm_scale: 0.8,
        erp: 0.25,
        cfm: 1e-8,
        spec_margin: 0.005,
        use_gyroscopic: true,
    };
    let grav = Vec3::new(0.0, 0.0, -9.81);
    for _ in 0..40 {
        runner.step_eager(&cfg, grav, 0.005)?;
    }
    let mut pos1 = vec![Vec3::ZERO; 4];
    let mut quat1 = vec![Quat::IDENTITY; 4];
    let mut vel1 = vec![Vec3::ZERO; 4];
    let mut omg1 = vec![Vec3::ZERO; 4];
    runner.download_poses_vels(&mut pos1, &mut quat1, &mut vel1, &mut omg1)?;
    let all_fin = pos1.iter().all(|&p| vec3_is_finite(p))
        && quat1.iter().all(|&q| quat_is_finite(q))
        && vel1.iter().all(|&v| vec3_is_finite(v))
        && omg1.iter().all(|&w| vec3_is_finite(w));
    let dx_fwd = pos1[0].x() - pos0[0].x();
    let dx_bwd = pos0[1].x() - pos1[1].x();
    let dy_fwd = pos1[2].y() - pos0[2].y();
    let dy_bwd = pos0[3].y() - pos1[3].y();
    Ok(all_fin
        && dx_fwd > 0.0
        && dx_bwd > 0.0
        && dy_fwd > 0.0
        && dy_bwd > 0.0
        && dx_fwd > 1.3 * dx_bwd
        && dy_fwd > 1.3 * dy_bwd)
}

fn check_mpm_general_conservation(
    rt: Arc<NvrtcCudaRuntime>,
    fp64: bool,
) -> Result<(f64, f64, bool, f64, f64, f64, f64), String> {
    let dx = 0.04;
    let origin = [-0.5, -0.4, 0.1];
    let dims = [24, 20, 20];
    let cells = 6usize;
    let n_p = cells * cells * cells * 8;
    let p0 = seed_mpm_block(
        origin,
        dx,
        [4, 5, 5],
        cells,
        n_p,
        Vec3::new(2.0, 0.4, -0.8),
        1000.0,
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

    let b_pos0 = vec![Vec3::new(-0.29, -0.10, 0.43), Vec3::new(-0.13, -0.02, 0.40)];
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

    let mut runner = RustNewtonGpuMpmGeneral::new(rt, fp64, n_p, 2, dims, dx)?;
    runner.set_origin(origin);
    runner.upload_particles(&p0.pos, &p0.vel, &p0.f, &p0.c, &p0.vc, &p0.mass, &p0.vol)?;
    runner.upload_bodies_general(&b_pos0, &b_quat0, &b_vel0, &b_omg0, &b_mass, &b_ib, &b_shapes)?;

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
    let (lin0, ang0) = runner.total_momentum_general_host(
        &p0.pos, &p0.vel, &p0.c, &p0.mass, &b_pos0, &b_quat0, &b_vel0, &b_omg0, &b_mass, &b_ib,
    );
    runner.step_eager(&cfg, &mat, Vec3::ZERO, 0.002, true)?;

    let mut p_pos1 = vec![Vec3::ZERO; n_p];
    let mut p_vel1 = vec![Vec3::ZERO; n_p];
    let mut p_f1 = vec![Mat3::IDENTITY; n_p];
    let mut p_c1 = vec![Mat3::ZERO; n_p];
    let mut p_vc1 = vec![0.0_f64; n_p];
    let mut p_jp1 = vec![1.0_f64; n_p];
    let mut b_pos1 = vec![Vec3::ZERO; 2];
    let mut b_quat1 = vec![Quat::IDENTITY; 2];
    let mut b_vel1 = vec![Vec3::ZERO; 2];
    let mut b_omg1 = vec![Vec3::ZERO; 2];
    runner.download_particles(&mut p_pos1, &mut p_vel1, &mut p_f1, &mut p_c1, &mut p_vc1, &mut p_jp1)?;
    runner.download_bodies_general(&mut b_pos1, &mut b_quat1, &mut b_vel1, &mut b_omg1)?;

    let (lin1, ang1) = runner.total_momentum_general_host(
        &p_pos1, &p_vel1, &p_c1, &p0.mass, &b_pos1, &b_quat1, &b_vel1, &b_omg1, &b_mass, &b_ib,
    );
    let lin_err = (lin1 - lin0).norm();
    let ang_err = (ang1 - ang0).norm();
    let dv0 = (b_vel1[0] - b_vel0[0]).norm();
    let dw0 = (b_omg1[0] - b_omg0[0]).norm();
    let dv1 = (b_vel1[1] - b_vel0[1]).norm();
    let dw1 = (b_omg1[1] - b_omg0[1]).norm();
    let all_fin = p_pos1.iter().all(|&v| vec3_is_finite(v))
        && b_pos1.iter().all(|&v| vec3_is_finite(v))
        && b_quat1.iter().all(|&q| quat_is_finite(q))
        && b_vel1.iter().all(|&v| vec3_is_finite(v))
        && b_omg1.iter().all(|&w| vec3_is_finite(w));
    Ok((lin_err, ang_err, all_fin, dv0, dw0, dv1, dw1))
}

/// Run the Wave 3 Step 1C unified GPU benchmark covering:
/// 1. `n_worlds` batched GPU Kamino/PGS eager vs CUDA Graph throughput, parity, and ratchet asymmetry.
/// 2. `RustNewtonGpuMpmGeneral` two-way dynamic `Cylinder` + `Box` momentum conservation and graph throughput.
/// 3. Unified tick combining GPU Kamino batch + General MPM + batched VBD cable CUDA Graphs.
pub fn run_newton_gpu_full_benchmark(
    n_worlds: usize,
    n_particles: usize,
    n_cables: usize,
    iters: usize,
    fp64: bool,
) -> Result<NewtonGpuFullBenchReport, String> {
    let rt = Arc::new(NvrtcCudaRuntime::init(0, &[])?);
    let nw = n_worlds.max(4);
    let np = n_particles.max(64);
    let nc = n_cables.max(1);
    let iters_eff = iters.max(1);
    let grav = Vec3::new(0.0, 0.0, -9.81);

    // 1. Ratchet asymmetry verification + batched Kamino eager vs graph benchmark.
    let ratchet_asym_ok = verify_gpu_ratchet_asymmetry(rt.clone(), fp64)?;

    let rad = 0.04_f64;
    let hh = 0.08_f64;
    let link_m = 0.5_f64;
    let iz = 0.5 * link_m * rad * rad;
    let ixy = link_m * (3.0 * rad * rad + (2.0 * hh) * (2.0 * hh)) / 12.0;
    let link_spec = GpuKaminoBodySpec {
        mass: link_m,
        i_body: Vec3::new(ixy, ixy, iz),
        linear_damping: 0.05,
        angular_damping: 0.05,
        is_static: false,
        collider: Some(GpuColliderShape::Cylinder {
            radius: rad,
            half_height: hh,
        }),
        friction_axis_local: Vec3::EZ,
        mu_fwd: 0.15,
        mu_bwd: 0.85,
        mu_lat: 0.6,
        restitution: 0.0,
    };
    let joint_spec = GpuKaminoJointSpec {
        kind: GpuKaminoJointKind::Revolute,
        body_a: 0,
        body_b: Some(1),
        local_anchor_a: Vec3::new(0.0, 0.0, hh),
        local_anchor_b: Vec3::new(0.0, 0.0, -hh),
        local_axis_a: Vec3::EY,
        local_axis_b: Vec3::EY,
        local_rot_a: Quat::IDENTITY,
        local_rot_b: Quat::IDENTITY,
        erp: 0.25,
        cfm: 1e-8,
        kp: 8.0,
        kd: 0.8,
        max_force: 4.0,
        limit_lower: None,
        limit_upper: None,
    };
    let q_lay = Quat::from_axis_angle(Vec3::EY, 0.5 * PI);
    let mut k_pos0 = Vec::with_capacity(nw * 2);
    let mut k_quat0 = Vec::with_capacity(nw * 2);
    let k_vel0 = vec![Vec3::ZERO; nw * 2];
    let k_omg0 = vec![Vec3::ZERO; nw * 2];
    let mut k_tgt = Vec::with_capacity(nw);
    let k_wre = vec![Vec6::ZERO; nw * 2];
    for w in 0..nw {
        let phase = 0.25 * (w as f64 * 0.013).sin();
        k_pos0.push(Vec3::new(0.0, 0.0, rad));
        k_pos0.push(Vec3::new(2.0 * hh, 0.0, rad));
        k_quat0.push(q_lay);
        k_quat0.push(q_lay);
        k_tgt.push(phase);
    }
    let k_cfg = GpuKaminoStepConfig {
        substeps: 2,
        pgs_iters: 16,
        warm_scale: 0.8,
        erp: 0.25,
        cfm: 1e-8,
        spec_margin: 0.005,
        use_gyroscopic: true,
    };
    let dt_k = 0.005;

    let kamino_eager = RustNewtonGpuKaminoBatch::new(
        rt.clone(),
        fp64,
        nw,
        GpuTerrainMode::FlatGround { ground_z: 0.0 },
        &[link_spec, link_spec],
        &[joint_spec],
    )?;
    let mut kamino_graph = RustNewtonGpuKaminoBatch::new(
        rt.clone(),
        fp64,
        nw,
        GpuTerrainMode::FlatGround { ground_z: 0.0 },
        &[link_spec, link_spec],
        &[joint_spec],
    )?;
    kamino_eager.upload_state(&k_pos0, &k_quat0, &k_vel0, &k_omg0)?;
    kamino_eager.upload_controls(&k_tgt, &k_wre)?;
    kamino_eager.clear_warm_start()?;
    kamino_graph.upload_state(&k_pos0, &k_quat0, &k_vel0, &k_omg0)?;
    kamino_graph.upload_controls(&k_tgt, &k_wre)?;
    kamino_graph.clear_warm_start()?;
    kamino_graph.capture_graph(&k_cfg, grav, dt_k)?;

    for _ in 0..10 {
        kamino_eager.step_eager(&k_cfg, grav, dt_k)?;
        kamino_graph.step_graph()?;
    }
    let mut pe = vec![Vec3::ZERO; nw * 2];
    let mut qe = vec![Quat::IDENTITY; nw * 2];
    let mut ve = vec![Vec3::ZERO; nw * 2];
    let mut oe = vec![Vec3::ZERO; nw * 2];
    let mut pg = vec![Vec3::ZERO; nw * 2];
    let mut qg = vec![Quat::IDENTITY; nw * 2];
    let mut vg = vec![Vec3::ZERO; nw * 2];
    let mut og = vec![Vec3::ZERO; nw * 2];
    kamino_eager.download_poses_vels(&mut pe, &mut qe, &mut ve, &mut oe)?;
    kamino_graph.download_poses_vels(&mut pg, &mut qg, &mut vg, &mut og)?;
    let mut kamino_max_parity_diff = 0.0_f64;
    let mut kamino_finite = true;
    for i in 0..(nw * 2) {
        if !vec3_is_finite(pe[i]) || !vec3_is_finite(pg[i]) || !quat_is_finite(qg[i]) {
            kamino_finite = false;
            continue;
        }
        kamino_max_parity_diff = kamino_max_parity_diff.max((pe[i] - pg[i]).norm());
    }

    for _ in 0..2 {
        kamino_eager.step_eager(&k_cfg, grav, dt_k)?;
        kamino_graph.step_graph()?;
    }
    let tk0 = Instant::now();
    for _ in 0..iters_eff {
        kamino_eager.step_eager(&k_cfg, grav, dt_k)?;
    }
    let kamino_eager_world_steps_per_sec =
        (nw * iters_eff) as f64 / tk0.elapsed().as_secs_f64().max(1e-12);
    let tk1 = Instant::now();
    for _ in 0..iters_eff {
        kamino_graph.step_graph()?;
    }
    let kamino_graph_world_steps_per_sec =
        (nw * iters_eff) as f64 / tk1.elapsed().as_secs_f64().max(1e-12);
    let kamino_graph_speedup =
        kamino_graph_world_steps_per_sec / kamino_eager_world_steps_per_sec.max(1e-12);

    // 2. General MPM conservation & throughput benchmark.
    let (mpm_general_lin_err, mpm_general_ang_err, mpm_cons_fin, dv0, dw0, dv1, dw1) =
        check_mpm_general_conservation(rt.clone(), fp64)?;
    let mpm_tol = if fp64 { 1e-11 } else { 1e-4 };
    let mpm_general_ok = mpm_cons_fin
        && dv0 > 1e-3
        && dw0 > 1e-3
        && dv1 > 1e-3
        && dw1 > 1e-3
        && mpm_general_lin_err < mpm_tol
        && mpm_general_ang_err < mpm_tol;

    let cells_b = ((np as f64 / 8.0).cbrt().ceil() as usize).max(3);
    let pad = 4usize;
    let g_dim = cells_b + 2 * pad;
    let dx_b = 0.025;
    let orig_b = [-0.5, -0.5, 0.0];
    let bp = seed_mpm_block(
        orig_b,
        dx_b,
        [pad, pad, pad],
        cells_b,
        np,
        Vec3::new(0.0, 0.0, -0.2),
        1200.0,
    );
    let mid = orig_b[0] + (pad as f64 + 0.5 * cells_b as f64) * dx_b;
    let b_pos_b = vec![
        Vec3::new(mid - 0.02, mid, (pad as f64 + 0.5 * cells_b as f64) * dx_b),
        Vec3::new(mid + 0.03, mid, (pad as f64 + 0.5 * cells_b as f64) * dx_b),
    ];
    let b_quat_b = vec![Quat::IDENTITY, Quat::from_axis_angle(Vec3::EZ, 0.4)];
    let b_vel_b = vec![Vec3::ZERO; 2];
    let b_omg_b = vec![Vec3::ZERO; 2];
    let b_mass_b = vec![1.0, 1.0];
    let b_ib_b = vec![Vec3::new(0.01, 0.01, 0.005), Vec3::new(0.01, 0.01, 0.01)];
    let b_shapes_b = vec![
        GpuColliderShape::Cylinder {
            radius: 1.4 * dx_b,
            half_height: 1.6 * dx_b,
        },
        GpuColliderShape::Box {
            half_extents: Vec3::new(1.2 * dx_b, 1.1 * dx_b, 1.0 * dx_b),
        },
    ];
    let mut mpm_gen = RustNewtonGpuMpmGeneral::new(rt.clone(), fp64, np, 2, [g_dim, g_dim, g_dim], dx_b)?;
    mpm_gen.set_origin(orig_b);
    mpm_gen.upload_particles(&bp.pos, &bp.vel, &bp.f, &bp.c, &bp.vc, &bp.mass, &bp.vol)?;
    mpm_gen.upload_bodies_general(
        &b_pos_b,
        &b_quat_b,
        &b_vel_b,
        &b_omg_b,
        &b_mass_b,
        &b_ib_b,
        &b_shapes_b,
    )?;
    let cfg_b = ImplicitMpmConfig {
        dx: dx_b,
        substeps: 1,
        newton_iters: 2,
        pcg_iters: 1,
        damping: 0.5,
        ground_z: orig_b[2] + 2.0 * dx_b,
        enforce_ground: true,
        ..ImplicitMpmConfig::default()
    };
    let mat_b = MpmMaterialCfg::corotated(5.0e4, 0.25);
    mpm_gen.capture_graph(&cfg_b, &mat_b, grav, 0.001, true)?;
    for _ in 0..2 {
        mpm_gen.step_graph()?;
    }
    let tm0 = Instant::now();
    for _ in 0..iters_eff {
        mpm_gen.step_graph()?;
    }
    let mpm_general_steps_per_sec = iters_eff as f64 / tm0.elapsed().as_secs_f64().max(1e-12);

    // 3. VBD cable CUDA Graph benchmark.
    let vbd_cfg = VbdCableConfig {
        substeps: 2,
        vbd_iters: 12,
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
    let mut vbd_graph = RustNewtonGpuVbdGraph::new(rt, vbd_cfg, fp64)?;
    vbd_graph.upload_batched_cables(nc, 16, 0.05, 0.008, 1.0e6, 1200.0, 1.0)?;
    vbd_graph.capture_graph(grav, 1.0 / 120.0, 0.2)?;
    for _ in 0..2 {
        vbd_graph.step_graph()?;
    }
    let tv0 = Instant::now();
    for _ in 0..iters_eff {
        vbd_graph.step_graph()?;
    }
    let vbd_graph_steps_per_sec = iters_eff as f64 / tv0.elapsed().as_secs_f64().max(1e-12);
    let vbd_pos = vbd_graph.download_positions()?;
    let vbd_ok = vbd_pos.iter().all(|&p| vec3_is_finite(p));

    // 4. Unified tick (Kamino batch + General MPM + VBD cable graph).
    for _ in 0..2 {
        kamino_graph.step_graph()?;
        mpm_gen.step_graph()?;
        vbd_graph.step_graph()?;
    }
    let tu0 = Instant::now();
    for _ in 0..iters_eff {
        kamino_graph.step_graph()?;
        mpm_gen.step_graph()?;
        vbd_graph.step_graph()?;
    }
    let unified_steps_per_sec = iters_eff as f64 / tu0.elapsed().as_secs_f64().max(1e-12);

    let k_tol = if fp64 { 1e-11 } else { 1e-4 };
    let all_ok = kamino_finite
        && kamino_max_parity_diff < k_tol
        && ratchet_asym_ok
        && mpm_general_ok
        && vbd_ok;

    Ok(NewtonGpuFullBenchReport {
        fp64,
        n_worlds: nw,
        n_particles: np,
        n_cables: nc,
        iters: iters_eff,
        kamino_eager_world_steps_per_sec,
        kamino_graph_world_steps_per_sec,
        kamino_graph_speedup,
        kamino_max_parity_diff,
        ratchet_asym_ok,
        mpm_general_steps_per_sec,
        mpm_general_lin_err,
        mpm_general_ang_err,
        mpm_general_ok,
        unified_steps_per_sec,
        vbd_graph_steps_per_sec,
        all_ok,
    })
}

// ============================================================================
// Benchmark Report & Entry Point
// ============================================================================

/// Summary report returned by [`run_newton_gpu_benchmark`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NewtonGpuBenchReport {
    /// `true` when NVRTC and a CUDA device initialized successfully.
    pub gpu_available: bool,
    /// `true` when compiled in strict IEEE FP64 mode.
    pub fp64: bool,
    /// Number of MPM particles used in the throughput benchmark.
    pub mpm_particles: usize,
    /// Coupled MPM CUDA-Graph throughput (macro steps / s).
    pub mpm_steps_per_s: f64,
    /// Linear momentum conservation error for zero-G two-way rigid-sphere coupling.
    pub mpm_momentum_lin_err: f64,
    /// Angular momentum conservation error for zero-G two-way rigid-sphere coupling.
    pub mpm_momentum_ang_err: f64,
    /// MPM CUDA-Graph speedup over eager launch.
    pub mpm_graph_speedup: f64,
    /// Number of batched VBD cables benchmarked.
    pub vbd_cables: usize,
    /// Total VBD cable vertex count across the batch.
    pub vbd_verts: usize,
    /// VBD eager launch throughput (macro steps / s).
    pub vbd_eager_steps_per_s: f64,
    /// VBD CUDA-Graph throughput (macro steps / s).
    pub vbd_graph_steps_per_s: f64,
    /// VBD CUDA-Graph speedup over eager launch.
    pub vbd_graph_speedup: f64,
    /// Maximum position difference between eager and CUDA-Graph VBD after parity rollout.
    pub vbd_graph_max_diff: f64,
    /// `true` if all numerical conservation, parity, and finiteness checks passed.
    pub all_ok: bool,
    /// Compact diagnostic summary.
    pub note: String,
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

fn seed_mpm_block(
    origin: [f64; 3],
    dx: f64,
    base_cell: [usize; 3],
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
                            let px = origin[0] + (base_cell[0] + ix) as f64 * dx + ox * dx;
                            let py = origin[1] + (base_cell[1] + iy) as f64 * dx + oy * dx;
                            let pz = origin[2] + (base_cell[2] + iz) as f64 * dx + oz * dx;
                            pos.push(Vec3::new(px, py, pz));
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

/// Run the Pillar 8 GPU benchmark covering:
/// 1. Coupled two-way MPM + dynamic rigid sphere zero-G momentum conservation and graph speedup.
/// 2. Batched VBD cable eager vs. `CudaGraphExec` parity and speedup.
pub fn run_newton_gpu_benchmark(
    n_particles: usize,
    n_cables: usize,
    iters: usize,
    fp64: bool,
) -> Result<NewtonGpuBenchReport, String> {
    let rt = match NvrtcCudaRuntime::init(0, &[]) {
        Ok(r) => Arc::new(r),
        Err(_) => {
            return Ok(NewtonGpuBenchReport {
                gpu_available: false,
                fp64,
                mpm_particles: 0,
                mpm_steps_per_s: 0.0,
                mpm_momentum_lin_err: 0.0,
                mpm_momentum_ang_err: 0.0,
                mpm_graph_speedup: 0.0,
                vbd_cables: 0,
                vbd_verts: 0,
                vbd_eager_steps_per_s: 0.0,
                vbd_graph_steps_per_s: 0.0,
                vbd_graph_speedup: 0.0,
                vbd_graph_max_diff: 0.0,
                all_ok: true,
                note: "cuda unavailable".to_string(),
            });
        }
    };

    let iters_eff = iters.max(1);

    // (a) Zero-G two-way rigid-sphere coupling momentum conservation check.
    let dx_cons = 0.04;
    let origin_cons = [-0.4, -0.25, 0.15];
    let dims_cons = [18, 18, 18];
    let cells_cons = 4;
    let n_p_cons = cells_cons * cells_cons * cells_cons * 8;
    let p_cons = seed_mpm_block(
        origin_cons,
        dx_cons,
        [5, 5, 5],
        cells_cons,
        n_p_cons,
        Vec3::new(2.0, 0.4, -0.8),
        1000.0,
    );
    let b_pos0 = vec![Vec3::new(
        origin_cons[0] + 7.6 * dx_cons,
        origin_cons[1] + 7.9 * dx_cons,
        origin_cons[2] + 6.5 * dx_cons,
    )];
    let b_vel0 = vec![Vec3::new(-0.5, 0.25, 0.35)];
    let b_omg0 = vec![Vec3::new(0.4, -0.3, 0.6)];
    let b_mass = 0.5_f64;
    let b_rad = 0.13_f64;
    let b_i = 0.4 * b_mass * b_rad * b_rad;
    let b_inv_m = vec![1.0 / b_mass];
    let b_inv_i = vec![Vec3::new(1.0 / b_i, 1.0 / b_i, 1.0 / b_i)];
    let b_rad_v = vec![b_rad];

    let mut mpm_cons = RustNewtonGpuMpmCoupled::new(rt.clone(), fp64, n_p_cons, 1, dims_cons, dx_cons)?;
    mpm_cons.set_origin(origin_cons);
    mpm_cons.upload_particles(
        &p_cons.pos,
        &p_cons.vel,
        &p_cons.f,
        &p_cons.c,
        &p_cons.vc,
        &p_cons.mass,
        &p_cons.vol,
    )?;
    mpm_cons.upload_bodies(&b_pos0, &b_vel0, &b_omg0, &b_inv_m, &b_inv_i, &b_rad_v)?;

    let cfg_cons = ImplicitMpmConfig {
        dx: dx_cons,
        substeps: 1,
        newton_iters: 2,
        pcg_iters: 1,
        damping: 0.0,
        enforce_ground: false,
        ..ImplicitMpmConfig::default()
    };
    let mat_cons = MpmMaterialCfg::corotated(5.0e4, 0.25);
    let (lin0, ang0) = mpm_cons.total_momentum_host(
        &p_cons.pos,
        &p_cons.vel,
        &p_cons.c,
        &p_cons.mass,
        &b_pos0,
        &b_vel0,
        &b_omg0,
        &b_inv_m,
        &b_inv_i,
    );
    mpm_cons.step_eager(&cfg_cons, &mat_cons, Vec3::ZERO, 0.002, true)?;

    let mut p_pos1 = vec![Vec3::ZERO; n_p_cons];
    let mut p_vel1 = vec![Vec3::ZERO; n_p_cons];
    let mut p_f1 = vec![Mat3::IDENTITY; n_p_cons];
    let mut p_c1 = vec![Mat3::ZERO; n_p_cons];
    let mut p_vc1 = vec![0.0_f64; n_p_cons];
    let mut p_jp1 = vec![1.0_f64; n_p_cons];
    let mut b_pos1 = vec![Vec3::ZERO; 1];
    let mut b_vel1 = vec![Vec3::ZERO; 1];
    let mut b_omg1 = vec![Vec3::ZERO; 1];
    mpm_cons.download_particles(&mut p_pos1, &mut p_vel1, &mut p_f1, &mut p_c1, &mut p_vc1, &mut p_jp1)?;
    mpm_cons.download_bodies(&mut b_pos1, &mut b_vel1, &mut b_omg1)?;
    let (lin1, ang1) = mpm_cons.total_momentum_host(
        &p_pos1,
        &p_vel1,
        &p_c1,
        &p_cons.mass,
        &b_pos1,
        &b_vel1,
        &b_omg1,
        &b_inv_m,
        &b_inv_i,
    );
    let mpm_momentum_lin_err = (lin1 - lin0).norm();
    let mpm_momentum_ang_err = (ang1 - ang0).norm();

    // (b) Coupled MPM throughput & CUDA-Graph speedup benchmark.
    let n_p_bench = n_particles.max(64);
    let cells_bench = ((n_p_bench as f64 / 8.0).cbrt().ceil() as usize).max(3);
    let pad = 4usize;
    let g_dim = cells_bench + 2 * pad;
    let dx_bench = 0.025;
    let origin_bench = [-0.5, -0.5, 0.0];
    let bp = seed_mpm_block(
        origin_bench,
        dx_bench,
        [pad, pad, pad],
        cells_bench,
        n_p_bench,
        Vec3::new(0.0, 0.0, -0.2),
        1200.0,
    );
    let bb_pos = vec![Vec3::new(
        origin_bench[0] + (pad as f64 + 0.5 * cells_bench as f64) * dx_bench,
        origin_bench[1] + (pad as f64 + 0.5 * cells_bench as f64) * dx_bench,
        origin_bench[2] + (pad as f64 + 0.5 * cells_bench as f64) * dx_bench,
    )];
    let bb_vel = vec![Vec3::ZERO];
    let bb_omg = vec![Vec3::ZERO];
    let bb_m = 1.0_f64;
    let bb_r = (1.5 * dx_bench).max(0.03);
    let bb_i = 0.4 * bb_m * bb_r * bb_r;
    let bb_inv_m = vec![1.0 / bb_m];
    let bb_inv_i = vec![Vec3::new(1.0 / bb_i, 1.0 / bb_i, 1.0 / bb_i)];
    let bb_rad_v = vec![bb_r];

    let mut mpm_bench =
        RustNewtonGpuMpmCoupled::new(rt.clone(), fp64, n_p_bench, 1, [g_dim, g_dim, g_dim], dx_bench)?;
    mpm_bench.set_origin(origin_bench);
    let cfg_bench = ImplicitMpmConfig {
        dx: dx_bench,
        substeps: 1,
        newton_iters: 2,
        pcg_iters: 1,
        damping: 0.5,
        ground_z: origin_bench[2] + 2.0 * dx_bench,
        enforce_ground: true,
        ..ImplicitMpmConfig::default()
    };
    let mat_bench = MpmMaterialCfg::corotated(5.0e4, 0.25);
    let grav = Vec3::new(0.0, 0.0, -9.81);
    let dt_mpm = 0.001;

    mpm_bench.upload_particles(&bp.pos, &bp.vel, &bp.f, &bp.c, &bp.vc, &bp.mass, &bp.vol)?;
    mpm_bench.upload_bodies(&bb_pos, &bb_vel, &bb_omg, &bb_inv_m, &bb_inv_i, &bb_rad_v)?;
    for _ in 0..2 {
        mpm_bench.step_eager(&cfg_bench, &mat_bench, grav, dt_mpm, true)?;
    }
    let t0 = Instant::now();
    for _ in 0..iters_eff {
        mpm_bench.step_eager(&cfg_bench, &mat_bench, grav, dt_mpm, true)?;
    }
    let mpm_eager_sps = iters_eff as f64 / t0.elapsed().as_secs_f64().max(1e-12);

    mpm_bench.upload_particles(&bp.pos, &bp.vel, &bp.f, &bp.c, &bp.vc, &bp.mass, &bp.vol)?;
    mpm_bench.upload_bodies(&bb_pos, &bb_vel, &bb_omg, &bb_inv_m, &bb_inv_i, &bb_rad_v)?;
    mpm_bench.capture_graph(&cfg_bench, &mat_bench, grav, dt_mpm, true)?;
    for _ in 0..2 {
        mpm_bench.step_graph()?;
    }
    let t1 = Instant::now();
    for _ in 0..iters_eff {
        mpm_bench.step_graph()?;
    }
    let mpm_graph_sps = iters_eff as f64 / t1.elapsed().as_secs_f64().max(1e-12);
    let mpm_graph_speedup = mpm_graph_sps / mpm_eager_sps.max(1e-12);

    let mut chk_pos = vec![Vec3::ZERO; n_p_bench];
    let mut chk_vel = vec![Vec3::ZERO; n_p_bench];
    let mut chk_f = vec![Mat3::IDENTITY; n_p_bench];
    let mut chk_c = vec![Mat3::ZERO; n_p_bench];
    let mut chk_vc = vec![0.0_f64; n_p_bench];
    let mut chk_jp = vec![1.0_f64; n_p_bench];
    let mut chk_bp = vec![Vec3::ZERO; 1];
    let mut chk_bv = vec![Vec3::ZERO; 1];
    let mut chk_bw = vec![Vec3::ZERO; 1];
    mpm_bench.download_particles(&mut chk_pos, &mut chk_vel, &mut chk_f, &mut chk_c, &mut chk_vc, &mut chk_jp)?;
    mpm_bench.download_bodies(&mut chk_bp, &mut chk_bv, &mut chk_bw)?;
    let mpm_finite = chk_pos.iter().all(|&v| vec3_is_finite(v))
        && chk_vel.iter().all(|&v| vec3_is_finite(v))
        && vec3_is_finite(chk_bp[0])
        && vec3_is_finite(chk_bv[0])
        && vec3_is_finite(chk_bw[0]);

    // (c) Batched VBD cable eager vs. CUDA-Graph parity & speedup.
    let n_cables_eff = n_cables.max(1);
    let verts_per_cable = 16usize;
    let vbd_cfg = VbdCableConfig {
        substeps: 2,
        vbd_iters: 12,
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
    let dt_vbd = 1.0 / 120.0;
    let alpha_vbd = 0.2;

    let mut vbd_eager = RustNewtonGpuVbdGraph::new(rt.clone(), vbd_cfg.clone(), fp64)?;
    vbd_eager.upload_batched_cables(n_cables_eff, verts_per_cable, 0.05, 0.008, 1.0e6, 1200.0, 1.0)?;
    let (vbd_verts, _) = vbd_eager.topology_counts();

    let mut vbd_graph = RustNewtonGpuVbdGraph::new(rt, vbd_cfg, fp64)?;
    vbd_graph.upload_batched_cables(n_cables_eff, verts_per_cable, 0.05, 0.008, 1.0e6, 1200.0, 1.0)?;
    vbd_graph.capture_graph(grav, dt_vbd, alpha_vbd)?;

    let parity_steps = 20usize;
    for _ in 0..parity_steps {
        vbd_eager.step_eager(grav, dt_vbd, alpha_vbd)?;
        vbd_graph.step_graph()?;
    }
    let pos_eager = vbd_eager.download_positions()?;
    let pos_graph = vbd_graph.download_positions()?;
    let mut vbd_graph_max_diff = 0.0_f64;
    let mut vbd_finite = pos_eager.len() == pos_graph.len();
    for (&pe, &pg) in pos_eager.iter().zip(pos_graph.iter()) {
        if !vec3_is_finite(pe) || !vec3_is_finite(pg) {
            vbd_finite = false;
            continue;
        }
        let d = (pe - pg).norm();
        if d > vbd_graph_max_diff {
            vbd_graph_max_diff = d;
        }
    }

    let tv0 = Instant::now();
    for _ in 0..iters_eff {
        vbd_eager.step_eager(grav, dt_vbd, alpha_vbd)?;
    }
    let vbd_eager_steps_per_s = iters_eff as f64 / tv0.elapsed().as_secs_f64().max(1e-12);

    let tv1 = Instant::now();
    for _ in 0..iters_eff {
        vbd_graph.step_graph()?;
    }
    let vbd_graph_steps_per_s = iters_eff as f64 / tv1.elapsed().as_secs_f64().max(1e-12);
    let vbd_graph_speedup = vbd_graph_steps_per_s / vbd_eager_steps_per_s.max(1e-12);

    let mpm_tol = if fp64 { 1e-10 } else { 1e-3 };
    let vbd_tol = if fp64 { 1e-12 } else { 1e-5 };
    let all_ok = mpm_finite
        && vbd_finite
        && mpm_momentum_lin_err < mpm_tol
        && mpm_momentum_ang_err < mpm_tol
        && vbd_graph_max_diff < vbd_tol;

    Ok(NewtonGpuBenchReport {
        gpu_available: true,
        fp64,
        mpm_particles: n_p_bench,
        mpm_steps_per_s: mpm_graph_sps,
        mpm_momentum_lin_err,
        mpm_momentum_ang_err,
        mpm_graph_speedup,
        vbd_cables: n_cables_eff,
        vbd_verts,
        vbd_eager_steps_per_s,
        vbd_graph_steps_per_s,
        vbd_graph_speedup,
        vbd_graph_max_diff,
        all_ok,
        note: format!(
            "mpm_eager={mpm_eager_sps:.1}/s mpm_graph={mpm_graph_sps:.1}/s"
        ),
    })
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gpu_mpm_rigid_two_way_momentum_conservation() {
        let rt = match NvrtcCudaRuntime::init(0, &[]) {
            Ok(r) => Arc::new(r),
            Err(e) => {
                eprintln!("[newton_gpu_coupled] CUDA unavailable, skipping: {e}");
                return;
            }
        };

        let dx = 0.04;
        let origin = [-0.5, -0.3, 0.2];
        let dims = [18, 18, 18];
        let cells = 4usize;
        let n_p = cells * cells * cells * 8;
        let p0 = seed_mpm_block(
            origin,
            dx,
            [5, 5, 5],
            cells,
            n_p,
            Vec3::new(2.0, 0.5, -1.0),
            1000.0,
        );
        // Off-center dynamic sphere overlapping active grid nodes with friction for non-zero torque.
        let b_pos0 = vec![Vec3::new(
            origin[0] + 7.6 * dx,
            origin[1] + 8.0 * dx,
            origin[2] + 6.4 * dx,
        )];
        let b_vel0 = vec![Vec3::new(-0.4, 0.2, 0.3)];
        let b_omg0 = vec![Vec3::new(0.5, -0.3, 0.4)];
        let b_mass = 0.5_f64;
        let b_rad = 0.13_f64;
        let b_i = 0.4 * b_mass * b_rad * b_rad;
        let b_inv_m = vec![1.0 / b_mass];
        let b_inv_i = vec![Vec3::new(1.0 / b_i, 1.0 / b_i, 1.0 / b_i)];
        let b_rad_v = vec![b_rad];

        let mut runner = RustNewtonGpuMpmCoupled::new(rt, true, n_p, 1, dims, dx)
            .expect("create RustNewtonGpuMpmCoupled");
        runner.set_origin(origin);
        runner
            .upload_particles(&p0.pos, &p0.vel, &p0.f, &p0.c, &p0.vc, &p0.mass, &p0.vol)
            .expect("upload particles");
        runner
            .upload_bodies(&b_pos0, &b_vel0, &b_omg0, &b_inv_m, &b_inv_i, &b_rad_v)
            .expect("upload bodies");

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

        let (lin0, ang0) = runner.total_momentum_host(
            &p0.pos, &p0.vel, &p0.c, &p0.mass, &b_pos0, &b_vel0, &b_omg0, &b_inv_m, &b_inv_i,
        );

        runner
            .step_eager(&cfg, &mat, Vec3::ZERO, 0.002, true)
            .expect("coupled zero-G step");

        let (g_lin, g_ang) = runner
            .eval_grid_momentum_gpu()
            .expect("eval grid momentum on GPU");
        assert!(
            vec3_is_finite(g_lin) && vec3_is_finite(g_ang),
            "grid momentum must be finite"
        );

        let mut p_pos1 = vec![Vec3::ZERO; n_p];
        let mut p_vel1 = vec![Vec3::ZERO; n_p];
        let mut p_f1 = vec![Mat3::IDENTITY; n_p];
        let mut p_c1 = vec![Mat3::ZERO; n_p];
        let mut p_vc1 = vec![0.0_f64; n_p];
        let mut p_jp1 = vec![1.0_f64; n_p];
        let mut b_pos1 = vec![Vec3::ZERO; 1];
        let mut b_vel1 = vec![Vec3::ZERO; 1];
        let mut b_omg1 = vec![Vec3::ZERO; 1];
        runner
            .download_particles(&mut p_pos1, &mut p_vel1, &mut p_f1, &mut p_c1, &mut p_vc1, &mut p_jp1)
            .expect("download particles");
        runner
            .download_bodies(&mut b_pos1, &mut b_vel1, &mut b_omg1)
            .expect("download bodies");

        let (lin1, ang1) = runner.total_momentum_host(
            &p_pos1, &p_vel1, &p_c1, &p0.mass, &b_pos1, &b_vel1, &b_omg1, &b_inv_m, &b_inv_i,
        );
        let lin_err = (lin1 - lin0).norm();
        let ang_err = (ang1 - ang0).norm();
        let dv_body = (b_vel1[0] - b_vel0[0]).norm();
        let dw_body = (b_omg1[0] - b_omg0[0]).norm();

        // Verify non-trivial normal + frictional impulse actually acted on the sphere.
        assert!(dv_body > 1e-3, "expected non-trivial rigid velocity delta, got {dv_body}");
        assert!(dw_body > 1e-3, "expected non-trivial rigid spin delta, got {dw_body}");
        // Verify exact grid-to-particle APIC transfer matches GPU momentum reduction.
        let p_lin_only: Vec3 = (0..n_p).fold(Vec3::ZERO, |acc, i| acc + p_vel1[i] * p0.mass[i]);
        assert!(
            (p_lin_only - g_lin).norm() < 1e-10,
            "GPU grid P vs particle P mismatch: {:e}",
            (p_lin_only - g_lin).norm()
        );
        assert!(
            lin_err < 1e-10,
            "two-way MPM-rigid linear momentum error too large: {lin_err:e}"
        );
        assert!(
            ang_err < 1e-10,
            "two-way MPM-rigid angular momentum error too large: {ang_err:e}"
        );

        // Multi-step explicit APIC coupled conservation check (newton_iters = 0).
        let cfg_apic = ImplicitMpmConfig {
            newton_iters: 0,
            ..cfg
        };
        runner
            .upload_particles(&p0.pos, &p0.vel, &p0.f, &p0.c, &p0.vc, &p0.mass, &p0.vol)
            .expect("re-upload particles");
        runner
            .upload_bodies(&b_pos0, &b_vel0, &b_omg0, &b_inv_m, &b_inv_i, &b_rad_v)
            .expect("re-upload bodies");
        for _ in 0..5 {
            runner
                .step_eager(&cfg_apic, &mat, Vec3::ZERO, 0.002, true)
                .expect("multi-step APIC coupled step");
        }
        runner
            .download_particles(&mut p_pos1, &mut p_vel1, &mut p_f1, &mut p_c1, &mut p_vc1, &mut p_jp1)
            .expect("download particles multi-step");
        runner
            .download_bodies(&mut b_pos1, &mut b_vel1, &mut b_omg1)
            .expect("download bodies multi-step");
        let (lin_m, ang_m) = runner.total_momentum_host(
            &p_pos1, &p_vel1, &p_c1, &p0.mass, &b_pos1, &b_vel1, &b_omg1, &b_inv_m, &b_inv_i,
        );
        assert!(
            (lin_m - lin0).norm() < 1e-10,
            "multi-step APIC linear momentum error too large: {:e}",
            (lin_m - lin0).norm()
        );
        assert!(
            (ang_m - ang0).norm() < 1e-10,
            "multi-step APIC angular momentum error too large: {:e}",
            (ang_m - ang0).norm()
        );
    }

    #[test]
    fn test_gpu_vbd_cable_cuda_graph_parity_and_speed() {
        let rt = match NvrtcCudaRuntime::init(0, &[]) {
            Ok(r) => Arc::new(r),
            Err(e) => {
                eprintln!("[newton_gpu_coupled] CUDA unavailable, skipping: {e}");
                return;
            }
        };

        let cfg = VbdCableConfig {
            substeps: 2,
            vbd_iters: 12,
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
        let n_cables = 64usize;
        let verts_per_cable = 16usize;
        let grav = Vec3::new(0.0, 0.0, -9.81);
        let dt = 1.0 / 120.0;
        let alpha = 0.2;

        let mut eager = RustNewtonGpuVbdGraph::new(rt.clone(), cfg.clone(), true)
            .expect("create eager VBD runner");
        eager
            .upload_batched_cables(n_cables, verts_per_cable, 0.05, 0.008, 1.0e6, 1200.0, 1.0)
            .expect("upload eager cables");

        let mut graph =
            RustNewtonGpuVbdGraph::new(rt, cfg, true).expect("create graph VBD runner");
        graph
            .upload_batched_cables(n_cables, verts_per_cable, 0.05, 0.008, 1.0e6, 1200.0, 1.0)
            .expect("upload graph cables");
        graph
            .capture_graph(grav, dt, alpha)
            .expect("capture VBD CUDA graph");

        assert_eq!(eager.topology_counts(), (n_cables * verts_per_cable, n_cables * (verts_per_cable - 1)));
        assert_eq!(graph.topology_counts(), eager.topology_counts());

        let t_e = Instant::now();
        for _ in 0..20 {
            eager
                .step_eager(grav, dt, alpha)
                .expect("eager VBD step");
        }
        let eager_ms = t_e.elapsed().as_secs_f64() * 1e3;

        let t_g = Instant::now();
        for _ in 0..20 {
            graph.step_graph().expect("graph VBD step");
        }
        let graph_ms = t_g.elapsed().as_secs_f64() * 1e3;

        let pos_e = eager.download_positions().expect("download eager positions");
        let pos_g = graph.download_positions().expect("download graph positions");
        assert_eq!(pos_e.len(), pos_g.len());

        let mut max_pos_diff = 0.0_f64;
        for (&pe, &pg) in pos_e.iter().zip(pos_g.iter()) {
            assert!(vec3_is_finite(pe) && vec3_is_finite(pg), "non-finite VBD vertex");
            let d = (pe - pg).norm();
            if d > max_pos_diff {
                max_pos_diff = d;
            }
        }
        println!(
            "[VBD CUDA Graph] cables={n_cables} verts={} eager={eager_ms:.2}ms graph={graph_ms:.2}ms speedup={:.2}x max_diff={max_pos_diff:e}",
            pos_e.len(),
            eager_ms / graph_ms.max(1e-12)
        );
        assert!(
            max_pos_diff < 1e-12,
            "VBD eager vs CUDA graph position diff too large: {max_pos_diff:e}"
        );
    }

    #[test]
    fn test_gpu_mpm_general_cylinder_box_momentum_conservation() {
        let rt = match NvrtcCudaRuntime::init(0, &[]) {
            Ok(r) => Arc::new(r),
            Err(e) => {
                eprintln!("[newton_gpu_coupled] CUDA unavailable, skipping: {e}");
                return;
            }
        };
        let (lin_err, ang_err, all_fin, dv0, dw0, dv1, dw1) =
            check_mpm_general_conservation(rt, true).expect("general MPM conservation");
        assert!(all_fin, "general MPM produced non-finite state");
        assert!(
            dv0 > 1e-3 && dw0 > 1e-3,
            "expected non-trivial cylinder impulse (dv={dv0:e}, dw={dw0:e})"
        );
        assert!(
            dv1 > 1e-3 && dw1 > 1e-3,
            "expected non-trivial box impulse (dv={dv1:e}, dw={dw1:e})"
        );
        assert!(
            lin_err < 1e-11,
            "general MPM Cylinder+Box linear momentum error too large: {lin_err:e}"
        );
        assert!(
            ang_err < 1e-11,
            "general MPM Cylinder+Box angular momentum error too large: {ang_err:e}"
        );
    }

    #[test]
    fn test_gpu_kamino_batch_4096_worlds_ratchet_and_graph_speedup() {
        let rt = match NvrtcCudaRuntime::init(0, &[]) {
            Ok(r) => Arc::new(r),
            Err(e) => {
                eprintln!("[newton_gpu_coupled] CUDA unavailable, skipping: {e}");
                return;
            }
        };
        let ratchet_ok =
            verify_gpu_ratchet_asymmetry(rt.clone(), true).expect("GPU ratchet asymmetry");
        assert!(ratchet_ok, "rotated asymmetric ratchet friction check failed on GPU");

        let nw = 4096usize;
        let rad = 0.04_f64;
        let hh = 0.08_f64;
        let mass = 0.5_f64;
        let iz = 0.5 * mass * rad * rad;
        let ixy = mass * (3.0 * rad * rad + (2.0 * hh) * (2.0 * hh)) / 12.0;
        let link = GpuKaminoBodySpec {
            mass,
            i_body: Vec3::new(ixy, ixy, iz),
            linear_damping: 0.05,
            angular_damping: 0.05,
            is_static: false,
            collider: Some(GpuColliderShape::Cylinder {
                radius: rad,
                half_height: hh,
            }),
            friction_axis_local: Vec3::EZ,
            mu_fwd: 0.15,
            mu_bwd: 0.85,
            mu_lat: 0.6,
            restitution: 0.0,
        };
        let joint = GpuKaminoJointSpec {
            kind: GpuKaminoJointKind::Revolute,
            body_a: 0,
            body_b: Some(1),
            local_anchor_a: Vec3::new(0.0, 0.0, hh),
            local_anchor_b: Vec3::new(0.0, 0.0, -hh),
            local_axis_a: Vec3::EY,
            local_axis_b: Vec3::EY,
            local_rot_a: Quat::IDENTITY,
            local_rot_b: Quat::IDENTITY,
            erp: 0.25,
            cfm: 1e-8,
            kp: 8.0,
            kd: 0.8,
            max_force: 4.0,
            limit_lower: None,
            limit_upper: None,
        };
        let q_lay = Quat::from_axis_angle(Vec3::EY, 0.5 * PI);
        let mut pos0 = Vec::with_capacity(nw * 2);
        let mut quat0 = Vec::with_capacity(nw * 2);
        let vel0 = vec![Vec3::ZERO; nw * 2];
        let omg0 = vec![Vec3::ZERO; nw * 2];
        let mut tgt = Vec::with_capacity(nw);
        let wre = vec![Vec6::ZERO; nw * 2];
        for w in 0..nw {
            pos0.push(Vec3::new(0.0, 0.0, rad));
            pos0.push(Vec3::new(2.0 * hh, 0.0, rad));
            quat0.push(q_lay);
            quat0.push(q_lay);
            tgt.push(0.25 * (w as f64 * 0.013).sin());
        }
        let cfg = GpuKaminoStepConfig {
            substeps: 2,
            pgs_iters: 16,
            warm_scale: 0.8,
            erp: 0.25,
            cfm: 1e-8,
            spec_margin: 0.005,
            use_gyroscopic: true,
        };
        let grav = Vec3::new(0.0, 0.0, -9.81);
        let dt = 0.005;

        let eager = RustNewtonGpuKaminoBatch::new(
            rt.clone(),
            true,
            nw,
            GpuTerrainMode::FlatGround { ground_z: 0.0 },
            &[link, link],
            &[joint],
        )
        .expect("create eager Kamino batch");
        let mut graph = RustNewtonGpuKaminoBatch::new(
            rt,
            true,
            nw,
            GpuTerrainMode::FlatGround { ground_z: 0.0 },
            &[link, link],
            &[joint],
        )
        .expect("create graph Kamino batch");
        eager.upload_state(&pos0, &quat0, &vel0, &omg0).expect("upload eager state");
        eager.upload_controls(&tgt, &wre).expect("upload eager controls");
        eager.clear_warm_start().expect("clear eager warm start");
        graph.upload_state(&pos0, &quat0, &vel0, &omg0).expect("upload graph state");
        graph.upload_controls(&tgt, &wre).expect("upload graph controls");
        graph.clear_warm_start().expect("clear graph warm start");
        graph.capture_graph(&cfg, grav, dt).expect("capture Kamino CUDA graph");

        let t_e = Instant::now();
        for _ in 0..15 {
            eager.step_eager(&cfg, grav, dt).expect("eager Kamino step");
        }
        let eager_ms = t_e.elapsed().as_secs_f64() * 1e3;

        let t_g = Instant::now();
        for _ in 0..15 {
            graph.step_graph().expect("graph Kamino step");
        }
        let graph_ms = t_g.elapsed().as_secs_f64() * 1e3;

        let mut pe = vec![Vec3::ZERO; nw * 2];
        let mut qe = vec![Quat::IDENTITY; nw * 2];
        let mut ve = vec![Vec3::ZERO; nw * 2];
        let mut oe = vec![Vec3::ZERO; nw * 2];
        let mut pg = vec![Vec3::ZERO; nw * 2];
        let mut qg = vec![Quat::IDENTITY; nw * 2];
        let mut vg = vec![Vec3::ZERO; nw * 2];
        let mut og = vec![Vec3::ZERO; nw * 2];
        eager.download_poses_vels(&mut pe, &mut qe, &mut ve, &mut oe).expect("download eager");
        graph.download_poses_vels(&mut pg, &mut qg, &mut vg, &mut og).expect("download graph");

        let mut max_diff = 0.0_f64;
        for i in 0..(nw * 2) {
            assert!(
                vec3_is_finite(pe[i])
                    && vec3_is_finite(pg[i])
                    && quat_is_finite(qe[i])
                    && quat_is_finite(qg[i])
                    && vec3_is_finite(ve[i])
                    && vec3_is_finite(vg[i])
                    && vec3_is_finite(oe[i])
                    && vec3_is_finite(og[i]),
                "non-finite state in Kamino 4096-world batch at idx {i}"
            );
            max_diff = max_diff.max((pe[i] - pg[i]).norm());
        }
        println!(
            "[Kamino GPU Graph] worlds={nw} eager={eager_ms:.2}ms graph={graph_ms:.2}ms speedup={:.2}x max_diff={max_diff:e}",
            eager_ms / graph_ms.max(1e-12)
        );
        assert!(
            max_diff < 1e-11,
            "Kamino GPU eager vs graph parity diff too large: {max_diff:e}"
        );
    }

    #[test]
    fn test_wave5_gpu_vbd_scalar_rest_d0_so3_invariance_and_kamino_limits_bounce() {
        let rt = match NvrtcCudaRuntime::init(0, &[]) {
            Ok(r) => Arc::new(r),
            Err(e) => {
                eprintln!("[newton_gpu_coupled] CUDA unavailable, skipping: {e}");
                return;
            }
        };

        // 1. Pre-curved 3-vertex cable with scalar rest_d0 rotated by 90 deg around Z.
        let v0 = Vec3::new(0.0, 0.0, 1.0);
        let v1 = Vec3::new(0.1, 0.0, 1.0);
        let v2 = Vec3::new(0.1, 0.1, 1.0);
        let d0 = ((v2 - v1).normalized_or(Vec3::EX) - (v1 - v0).normalized_or(Vec3::EX)).norm();
        assert!((d0 - 2.0_f64.sqrt()).abs() < 1e-12);
        let q_rot = Quat::from_axis_angle(Vec3::EZ, 0.5 * PI);
        let verts_rot = vec![q_rot.rotate(v0), q_rot.rotate(v1), q_rot.rotate(v2)];
        let cfg = VbdCableConfig {
            substeps: 4,
            vbd_iters: 20,
            chebyshev_rho: 0.0,
            enforce_ground: false,
            enable_twist: false,
            ..VbdCableConfig::default()
        };
        let mut g_vbd = RustNewtonGpuVbdGraph::new(rt.clone(), cfg, true).expect("vbd gpu");
        g_vbd
            .upload_batched_cables(1, 3, 0.1, 0.004, 1.0e8, 1200.0, 1.0)
            .expect("upload batched cable");
        g_vbd
            .upload_cable_override(&verts_rot, &[Vec3::ZERO; 3], &[1, 0, 0], &verts_rot)
            .expect("override bent rotated cable");
        g_vbd.upload_triple_rest_d0(&[d0]).expect("upload scalar rest_d0");
        g_vbd.step_eager(Vec3::ZERO, 0.005, 0.0).expect("step bent cable");
        let x_after = g_vbd.download_positions().expect("download x");
        let drift = (x_after[2] - verts_rot[2]).norm();
        assert!(
            drift < 1e-10,
            "SO(3)-rotated pre-curved cable drifted under zero gravity: drift={drift:e}"
        );

        // 2. GPU Kamino sphere pre-gravity restitution bounce.
        let r = 0.05_f64;
        let sphere = GpuKaminoBodySpec {
            mass: 1.0,
            i_body: Vec3::new(0.4 * r * r, 0.4 * r * r, 0.4 * r * r),
            linear_damping: 0.0,
            angular_damping: 0.0,
            is_static: false,
            collider: Some(GpuColliderShape::Sphere { radius: r }),
            friction_axis_local: Vec3::EX,
            mu_fwd: 0.5,
            mu_bwd: 0.5,
            mu_lat: 0.5,
            restitution: 0.8,
        };
        let k_batch = RustNewtonGpuKaminoBatch::new(
            rt.clone(),
            true,
            1,
            GpuTerrainMode::FlatGround { ground_z: 0.0 },
            &[sphere],
            &[],
        )
        .expect("create sphere batch");
        k_batch
            .upload_state(
                &[Vec3::new(0.0, 0.0, r - 1e-4)],
                &[Quat::IDENTITY],
                &[Vec3::new(0.0, 0.0, -2.0)],
                &[Vec3::ZERO],
            )
            .expect("upload sphere");
        k_batch.upload_controls(&[], &[Vec6::ZERO]).expect("controls");
        k_batch.clear_warm_start().expect("clear warm");
        let k_cfg = GpuKaminoStepConfig {
            substeps: 1,
            pgs_iters: 20,
            warm_scale: 0.0,
            erp: 0.0,
            cfm: 1e-10,
            spec_margin: 0.0,
            use_gyroscopic: false,
        };
        k_batch
            .step_eager(&k_cfg, Vec3::new(0.0, 0.0, -9.81), 0.002)
            .expect("step bounce");
        let mut p = [Vec3::ZERO];
        let mut q = [Quat::IDENTITY];
        let mut v = [Vec3::ZERO];
        let mut o = [Vec3::ZERO];
        k_batch.download_poses_vels(&mut p, &mut q, &mut v, &mut o).expect("dl sphere");
        assert!(
            v[0].z() > 1.3,
            "expected restitution bounce vz > 1.3, got {}",
            v[0].z()
        );

        // 3. GPU Kamino revolute joint limit clamping.
        let base = GpuKaminoBodySpec {
            mass: 0.0,
            i_body: Vec3::ZERO,
            linear_damping: 0.0,
            angular_damping: 0.0,
            is_static: true,
            collider: None,
            friction_axis_local: Vec3::EX,
            mu_fwd: 0.0,
            mu_bwd: 0.0,
            mu_lat: 0.0,
            restitution: 0.0,
        };
        let arm = GpuKaminoBodySpec {
            mass: 1.0,
            i_body: Vec3::new(0.05, 0.05, 0.05),
            linear_damping: 0.05,
            angular_damping: 0.05,
            is_static: false,
            collider: None,
            friction_axis_local: Vec3::EX,
            mu_fwd: 0.0,
            mu_bwd: 0.0,
            mu_lat: 0.0,
            restitution: 0.0,
        };
        let j_lim = GpuKaminoJointSpec {
            kind: GpuKaminoJointKind::Revolute,
            body_a: 0,
            body_b: Some(1),
            local_anchor_a: Vec3::new(0.0, 0.0, 1.0),
            local_anchor_b: Vec3::new(-0.25, 0.0, 0.0),
            local_axis_a: Vec3::EZ,
            local_axis_b: Vec3::EZ,
            local_rot_a: Quat::IDENTITY,
            local_rot_b: Quat::IDENTITY,
            erp: 0.25,
            cfm: 1e-8,
            kp: 40.0,
            kd: 2.0,
            max_force: 40.0,
            limit_lower: Some(-0.2),
            limit_upper: Some(0.2),
        };
        let lim_batch = RustNewtonGpuKaminoBatch::new(
            rt,
            true,
            1,
            GpuTerrainMode::FlatGround { ground_z: -100.0 },
            &[base, arm],
            &[j_lim],
        )
        .expect("create limit batch");
        lim_batch
            .upload_state(
                &[Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.25, 0.0, 1.0)],
                &[Quat::IDENTITY, Quat::IDENTITY],
                &[Vec3::ZERO, Vec3::ZERO],
                &[Vec3::ZERO, Vec3::ZERO],
            )
            .expect("upload limit state");
        lim_batch
            .upload_controls(&[1.2], &[Vec6::ZERO, Vec6::ZERO])
            .expect("upload limit ctrl");
        lim_batch.clear_warm_start().expect("clear limit warm");
        let lim_cfg = GpuKaminoStepConfig {
            substeps: 4,
            pgs_iters: 24,
            warm_scale: 0.5,
            erp: 0.25,
            cfm: 1e-8,
            spec_margin: 0.0,
            use_gyroscopic: false,
        };
        for _ in 0..40 {
            lim_batch
                .step_eager(&lim_cfg, Vec3::ZERO, 0.005)
                .expect("step limit");
        }
        let mut lp = [Vec3::ZERO; 2];
        let mut lq = [Quat::IDENTITY; 2];
        let mut lv = [Vec3::ZERO; 2];
        let mut lo = [Vec3::ZERO; 2];
        lim_batch.download_poses_vels(&mut lp, &mut lq, &mut lv, &mut lo).expect("dl limit");
        let yaw = 2.0 * lq[1].0[2].atan2(lq[1].0[3]);
        assert!(
            yaw <= 0.30 && yaw >= 0.05,
            "joint limit failed to clamp target=1.2 rad within upper=0.2: yaw={yaw}"
        );
    }
}
