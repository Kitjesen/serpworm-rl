//! Pure-NVRTC CUDA neural kernels (`kernels/rl_nn.cu`) compiled dynamically via
//! `fg_solver::NvrtcCudaRuntime` — zero `nvcc` and zero libtorch dependency.

use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

use fg_solver::{CudaFunction, CudaModule, NvrtcCudaRuntime};
use serde::Serialize;

use crate::nn::{Activation, LayerNorm, Linear};

pub const RL_NN_CUDA_SRC: &str = include_str!("../kernels/rl_nn.cu");

/// Return type for [`GpuRlKernels::linear_bwd`]: `(dx, dw, db)`.
pub type LinearBwdOut = (Vec<f32>, Vec<f32>, Vec<f32>);

/// Return type for [`GpuRlKernels::layernorm_fwd_bwd`]: `(y, dx, dgamma, dbeta)`.
pub type LayerNormOut = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

#[derive(Clone, Debug, Serialize)]
pub struct GpuRlParityReport {
    pub gpu_name: String,
    pub arch_sm: String,
    pub linear_fwd_max_err: f32,
    pub linear_bwd_dx_max_err: f32,
    pub linear_bwd_dw_max_err: f32,
    pub linear_bwd_db_max_err: f32,
    pub silu_fwd_max_err: f32,
    pub silu_bwd_max_err: f32,
    pub layernorm_fwd_max_err: f32,
    pub layernorm_bwd_dx_max_err: f32,
    pub layernorm_bwd_dg_max_err: f32,
    pub layernorm_bwd_db_max_err: f32,
    pub adamw_max_err: f32,
    pub all_ok: bool,
}

/// GPU-resident neural operator suite compiled via NVRTC on demand.
pub struct GpuRlKernels {
    pub rt: Arc<NvrtcCudaRuntime>,
    _module: CudaModule,
    fn_lin_fwd: CudaFunction,
    fn_lin_bwd_dx: CudaFunction,
    fn_lin_bwd_dw: CudaFunction,
    fn_lin_bwd_db: CudaFunction,
    fn_silu_fwd: CudaFunction,
    fn_silu_bwd: CudaFunction,
    fn_ln_fwd: CudaFunction,
    fn_ln_bwd_dx: CudaFunction,
    fn_ln_bwd_dgdb: CudaFunction,
    fn_adamw: CudaFunction,
}

impl GpuRlKernels {
    pub fn init(device_ordinal: i32) -> Result<Self, String> {
        let rt = Arc::new(NvrtcCudaRuntime::init(device_ordinal, &[])?);
        let art = rt.compile_cached(RL_NN_CUDA_SRC, "fg_rl_nn", None, &[], None, true)?;
        let module = rt.load_module(&art.binary)?;
        let fn_lin_fwd = module.get_function("rl_linear_fwd_kernel")?;
        let fn_lin_bwd_dx = module.get_function("rl_linear_bwd_dx_kernel")?;
        let fn_lin_bwd_dw = module.get_function("rl_linear_bwd_dw_kernel")?;
        let fn_lin_bwd_db = module.get_function("rl_linear_bwd_db_kernel")?;
        let fn_silu_fwd = module.get_function("rl_silu_fwd_kernel")?;
        let fn_silu_bwd = module.get_function("rl_silu_bwd_kernel")?;
        let fn_ln_fwd = module.get_function("rl_layernorm_fwd_kernel")?;
        let fn_ln_bwd_dx = module.get_function("rl_layernorm_bwd_dx_kernel")?;
        let fn_ln_bwd_dgdb = module.get_function("rl_layernorm_bwd_dgdb_kernel")?;
        let fn_adamw = module.get_function("rl_adamw_step_kernel")?;
        Ok(Self {
            rt,
            _module: module,
            fn_lin_fwd,
            fn_lin_bwd_dx,
            fn_lin_bwd_dw,
            fn_lin_bwd_db,
            fn_silu_fwd,
            fn_silu_bwd,
            fn_ln_fwd,
            fn_ln_bwd_dx,
            fn_ln_bwd_dgdb,
            fn_adamw,
        })
    }

    pub fn linear_fwd(
        &self,
        x: &[f32],
        w: &[f32],
        b: &[f32],
        batch: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<Vec<f32>, String> {
        let d_x = self.rt.alloc_slice(x)?;
        let d_w = self.rt.alloc_slice(w)?;
        let d_b = self.rt.alloc_slice(b)?;
        let d_y = self.rt.alloc_zeros(batch * out_dim * 4)?;
        let mut p_x = d_x.device_ptr();
        let mut p_w = d_w.device_ptr();
        let mut p_b = d_b.device_ptr();
        let mut p_y = d_y.device_ptr();
        let mut bi = batch as i32;
        let mut ii = in_dim as i32;
        let mut oi = out_dim as i32;
        let grid = [
            (out_dim as u32).div_ceil(16),
            (batch as u32).div_ceil(16),
            1,
        ];
        unsafe {
            self.rt.launch_kernel(
                self.fn_lin_fwd,
                grid,
                [16, 16, 1],
                0,
                ptr::null_mut(),
                &mut [
                    (&mut p_x as *mut u64).cast::<c_void>(),
                    (&mut p_w as *mut u64).cast::<c_void>(),
                    (&mut p_b as *mut u64).cast::<c_void>(),
                    (&mut p_y as *mut u64).cast::<c_void>(),
                    (&mut bi as *mut i32).cast::<c_void>(),
                    (&mut ii as *mut i32).cast::<c_void>(),
                    (&mut oi as *mut i32).cast::<c_void>(),
                ],
            )?;
        }
        self.rt.synchronize()?;
        let mut out = vec![0.0_f32; batch * out_dim];
        d_y.copy_to_host(&mut out)?;
        Ok(out)
    }

    pub fn linear_bwd(
        &self,
        x: &[f32],
        w: &[f32],
        dy: &[f32],
        batch: usize,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<LinearBwdOut, String> {
        let d_x = self.rt.alloc_slice(x)?;
        let d_w = self.rt.alloc_slice(w)?;
        let d_dy = self.rt.alloc_slice(dy)?;
        let d_dx = self.rt.alloc_zeros(batch * in_dim * 4)?;
        let d_dw = self.rt.alloc_zeros(out_dim * in_dim * 4)?;
        let d_db = self.rt.alloc_zeros(out_dim * 4)?;
        let mut bi = batch as i32;
        let mut ii = in_dim as i32;
        let mut oi = out_dim as i32;

        let mut p_dy = d_dy.device_ptr();
        let mut p_w = d_w.device_ptr();
        let mut p_dx = d_dx.device_ptr();
        unsafe {
            self.rt.launch_kernel(
                self.fn_lin_bwd_dx,
                [(in_dim as u32).div_ceil(16), (batch as u32).div_ceil(16), 1],
                [16, 16, 1],
                0,
                ptr::null_mut(),
                &mut [
                    (&mut p_dy as *mut u64).cast::<c_void>(),
                    (&mut p_w as *mut u64).cast::<c_void>(),
                    (&mut p_dx as *mut u64).cast::<c_void>(),
                    (&mut bi as *mut i32).cast::<c_void>(),
                    (&mut ii as *mut i32).cast::<c_void>(),
                    (&mut oi as *mut i32).cast::<c_void>(),
                ],
            )?;
        }

        let mut p_x = d_x.device_ptr();
        let mut p_dw = d_dw.device_ptr();
        unsafe {
            self.rt.launch_kernel(
                self.fn_lin_bwd_dw,
                [
                    (in_dim as u32).div_ceil(16),
                    (out_dim as u32).div_ceil(16),
                    1,
                ],
                [16, 16, 1],
                0,
                ptr::null_mut(),
                &mut [
                    (&mut p_dy as *mut u64).cast::<c_void>(),
                    (&mut p_x as *mut u64).cast::<c_void>(),
                    (&mut p_dw as *mut u64).cast::<c_void>(),
                    (&mut bi as *mut i32).cast::<c_void>(),
                    (&mut ii as *mut i32).cast::<c_void>(),
                    (&mut oi as *mut i32).cast::<c_void>(),
                ],
            )?;
        }

        let mut p_db = d_db.device_ptr();
        unsafe {
            self.rt.launch_kernel(
                self.fn_lin_bwd_db,
                [(out_dim as u32).div_ceil(128), 1, 1],
                [128, 1, 1],
                0,
                ptr::null_mut(),
                &mut [
                    (&mut p_dy as *mut u64).cast::<c_void>(),
                    (&mut p_db as *mut u64).cast::<c_void>(),
                    (&mut bi as *mut i32).cast::<c_void>(),
                    (&mut oi as *mut i32).cast::<c_void>(),
                ],
            )?;
        }
        self.rt.synchronize()?;
        let mut dx = vec![0.0_f32; batch * in_dim];
        let mut dw = vec![0.0_f32; out_dim * in_dim];
        let mut db = vec![0.0_f32; out_dim];
        d_dx.copy_to_host(&mut dx)?;
        d_dw.copy_to_host(&mut dw)?;
        d_db.copy_to_host(&mut db)?;
        Ok((dx, dw, db))
    }

    pub fn silu_fwd_bwd(&self, x: &[f32], dy: &[f32]) -> Result<(Vec<f32>, Vec<f32>), String> {
        let n = x.len();
        let d_x = self.rt.alloc_slice(x)?;
        let d_dy = self.rt.alloc_slice(dy)?;
        let d_y = self.rt.alloc_zeros(n * 4)?;
        let d_dx = self.rt.alloc_zeros(n * 4)?;
        let mut p_x = d_x.device_ptr();
        let mut p_y = d_y.device_ptr();
        let mut p_dy = d_dy.device_ptr();
        let mut p_dx = d_dx.device_ptr();
        let mut ni = n as i32;
        let grid = [(n as u32).div_ceil(256), 1, 1];
        unsafe {
            self.rt.launch_kernel(
                self.fn_silu_fwd,
                grid,
                [256, 1, 1],
                0,
                ptr::null_mut(),
                &mut [
                    (&mut p_x as *mut u64).cast::<c_void>(),
                    (&mut p_y as *mut u64).cast::<c_void>(),
                    (&mut ni as *mut i32).cast::<c_void>(),
                ],
            )?;
            self.rt.launch_kernel(
                self.fn_silu_bwd,
                grid,
                [256, 1, 1],
                0,
                ptr::null_mut(),
                &mut [
                    (&mut p_x as *mut u64).cast::<c_void>(),
                    (&mut p_dy as *mut u64).cast::<c_void>(),
                    (&mut p_dx as *mut u64).cast::<c_void>(),
                    (&mut ni as *mut i32).cast::<c_void>(),
                ],
            )?;
        }
        self.rt.synchronize()?;
        let mut y = vec![0.0_f32; n];
        let mut dx = vec![0.0_f32; n];
        d_y.copy_to_host(&mut y)?;
        d_dx.copy_to_host(&mut dx)?;
        Ok((y, dx))
    }

    pub fn layernorm_fwd_bwd(
        &self,
        x: &[f32],
        gamma: &[f32],
        beta: &[f32],
        dy: &[f32],
        batch: usize,
        dim: usize,
    ) -> Result<LayerNormOut, String> {
        let d_x = self.rt.alloc_slice(x)?;
        let d_g = self.rt.alloc_slice(gamma)?;
        let d_b = self.rt.alloc_slice(beta)?;
        let d_dy = self.rt.alloc_slice(dy)?;
        let d_y = self.rt.alloc_zeros(batch * dim * 4)?;
        let d_xh = self.rt.alloc_zeros(batch * dim * 4)?;
        let d_rs = self.rt.alloc_zeros(batch * 4)?;
        let d_dx = self.rt.alloc_zeros(batch * dim * 4)?;
        let d_dg = self.rt.alloc_zeros(dim * 4)?;
        let d_db = self.rt.alloc_zeros(dim * 4)?;

        let mut p_x = d_x.device_ptr();
        let mut p_g = d_g.device_ptr();
        let mut p_b = d_b.device_ptr();
        let mut p_y = d_y.device_ptr();
        let mut p_xh = d_xh.device_ptr();
        let mut p_rs = d_rs.device_ptr();
        let mut p_dy = d_dy.device_ptr();
        let mut p_dx = d_dx.device_ptr();
        let mut p_dg = d_dg.device_ptr();
        let mut p_db = d_db.device_ptr();
        let mut bi = batch as i32;
        let mut di = dim as i32;
        let mut eps = 1e-5_f32;
        unsafe {
            self.rt.launch_kernel(
                self.fn_ln_fwd,
                [(batch as u32).div_ceil(128), 1, 1],
                [128, 1, 1],
                0,
                ptr::null_mut(),
                &mut [
                    (&mut p_x as *mut u64).cast::<c_void>(),
                    (&mut p_g as *mut u64).cast::<c_void>(),
                    (&mut p_b as *mut u64).cast::<c_void>(),
                    (&mut p_y as *mut u64).cast::<c_void>(),
                    (&mut p_xh as *mut u64).cast::<c_void>(),
                    (&mut p_rs as *mut u64).cast::<c_void>(),
                    (&mut bi as *mut i32).cast::<c_void>(),
                    (&mut di as *mut i32).cast::<c_void>(),
                    (&mut eps as *mut f32).cast::<c_void>(),
                ],
            )?;
            self.rt.launch_kernel(
                self.fn_ln_bwd_dx,
                [(batch as u32).div_ceil(128), 1, 1],
                [128, 1, 1],
                0,
                ptr::null_mut(),
                &mut [
                    (&mut p_dy as *mut u64).cast::<c_void>(),
                    (&mut p_xh as *mut u64).cast::<c_void>(),
                    (&mut p_rs as *mut u64).cast::<c_void>(),
                    (&mut p_g as *mut u64).cast::<c_void>(),
                    (&mut p_dx as *mut u64).cast::<c_void>(),
                    (&mut bi as *mut i32).cast::<c_void>(),
                    (&mut di as *mut i32).cast::<c_void>(),
                ],
            )?;
            self.rt.launch_kernel(
                self.fn_ln_bwd_dgdb,
                [(dim as u32).div_ceil(128), 1, 1],
                [128, 1, 1],
                0,
                ptr::null_mut(),
                &mut [
                    (&mut p_dy as *mut u64).cast::<c_void>(),
                    (&mut p_xh as *mut u64).cast::<c_void>(),
                    (&mut p_dg as *mut u64).cast::<c_void>(),
                    (&mut p_db as *mut u64).cast::<c_void>(),
                    (&mut bi as *mut i32).cast::<c_void>(),
                    (&mut di as *mut i32).cast::<c_void>(),
                ],
            )?;
        }
        self.rt.synchronize()?;
        let mut y = vec![0.0_f32; batch * dim];
        let mut dx = vec![0.0_f32; batch * dim];
        let mut dg = vec![0.0_f32; dim];
        let mut db = vec![0.0_f32; dim];
        d_y.copy_to_host(&mut y)?;
        d_dx.copy_to_host(&mut dx)?;
        d_dg.copy_to_host(&mut dg)?;
        d_db.copy_to_host(&mut db)?;
        Ok((y, dx, dg, db))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn adamw_step(
        &self,
        p: &mut [f32],
        g: &[f32],
        m: &mut [f32],
        v: &mut [f32],
        step: u64,
        lr: f32,
        weight_decay: f32,
        grad_scale: f32,
    ) -> Result<(), String> {
        let n = p.len();
        let d_p = self.rt.alloc_slice(p)?;
        let d_g = self.rt.alloc_slice(g)?;
        let d_m = self.rt.alloc_slice(m)?;
        let d_v = self.rt.alloc_slice(v)?;
        let mut p_p = d_p.device_ptr();
        let mut p_g = d_g.device_ptr();
        let mut p_m = d_m.device_ptr();
        let mut p_v = d_v.device_ptr();
        let mut ni = n as i32;
        let mut lrv = lr;
        let mut b1 = 0.9_f32;
        let mut b2 = 0.999_f32;
        let mut eps = 1e-8_f32;
        let mut wd = weight_decay;
        let mut gs = grad_scale;
        let t = step.max(1) as i32;
        let mut ib1 = 1.0 / (1.0 - b1.powi(t));
        let mut ib2 = 1.0 / (1.0 - b2.powi(t));
        unsafe {
            self.rt.launch_kernel(
                self.fn_adamw,
                [(n as u32).div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                ptr::null_mut(),
                &mut [
                    (&mut p_p as *mut u64).cast::<c_void>(),
                    (&mut p_g as *mut u64).cast::<c_void>(),
                    (&mut p_m as *mut u64).cast::<c_void>(),
                    (&mut p_v as *mut u64).cast::<c_void>(),
                    (&mut ni as *mut i32).cast::<c_void>(),
                    (&mut lrv as *mut f32).cast::<c_void>(),
                    (&mut b1 as *mut f32).cast::<c_void>(),
                    (&mut b2 as *mut f32).cast::<c_void>(),
                    (&mut eps as *mut f32).cast::<c_void>(),
                    (&mut wd as *mut f32).cast::<c_void>(),
                    (&mut gs as *mut f32).cast::<c_void>(),
                    (&mut ib1 as *mut f32).cast::<c_void>(),
                    (&mut ib2 as *mut f32).cast::<c_void>(),
                ],
            )?;
        }
        self.rt.synchronize()?;
        d_p.copy_to_host(p)?;
        d_m.copy_to_host(m)?;
        d_v.copy_to_host(v)?;
        Ok(())
    }

    /// Compare all NVRTC GPU kernels against exact CPU `nn.rs` reference (< 16 MB VRAM).
    pub fn verify_parity_vs_cpu(&self) -> Result<GpuRlParityReport, String> {
        let mut rng = crate::rng::Xoshiro256PlusPlus::from_seed(77);
        let batch = 37;
        let in_d = 43;
        let out_d = 29;
        let x: Vec<f32> = (0..batch * in_d).map(|_| rng.next_normal_f32()).collect();
        let dy: Vec<f32> = (0..batch * out_d).map(|_| rng.next_normal_f32()).collect();
        let mut lin = Linear::new(in_d, out_d, 1.0, &mut rng);
        lin.bias = (0..out_d).map(|_| rng.next_normal_f32() * 0.2).collect();

        let y_cpu = lin.forward(&x, batch);
        let dx_cpu = lin.backward(&x, &dy, batch);
        let y_gpu = self.linear_fwd(&x, &lin.weight, &lin.bias, batch, in_d, out_d)?;
        let (dx_gpu, dw_gpu, db_gpu) = self.linear_bwd(&x, &lin.weight, &dy, batch, in_d, out_d)?;

        let max_diff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(&u, &v)| (u - v).abs())
                .fold(0.0_f32, f32::max)
        };
        let lf = max_diff(&y_cpu, &y_gpu);
        let ldx = max_diff(&dx_cpu, &dx_gpu);
        let ldw = max_diff(&lin.grad_w, &dw_gpu);
        let ldb = max_diff(&lin.grad_b, &db_gpu);

        let silu_y_cpu = Activation::Silu.forward_vec(&x);
        let silu_dx_cpu = Activation::Silu.backward_vec(&x, &x);
        let (silu_y_gpu, silu_dx_gpu) = self.silu_fwd_bwd(&x, &x)?;
        let sf = max_diff(&silu_y_cpu, &silu_y_gpu);
        let sdx = max_diff(&silu_dx_cpu, &silu_dx_gpu);

        let mut ln = LayerNorm::new(in_d);
        ln.gamma = (0..in_d).map(|_| 0.8 + 0.4 * rng.next_f32_unit()).collect();
        ln.beta = (0..in_d).map(|_| rng.next_normal_f32() * 0.1).collect();
        let (ln_y_cpu, ln_cache) = ln.forward(&x, batch);
        let ln_dx_cpu = ln.backward(&x, &ln_cache, batch);
        let (ln_y_gpu, ln_dx_gpu, ln_dg_gpu, ln_db_gpu) =
            self.layernorm_fwd_bwd(&x, &ln.gamma, &ln.beta, &x, batch, in_d)?;
        let lnf = max_diff(&ln_y_cpu, &ln_y_gpu);
        let lndx = max_diff(&ln_dx_cpu, &ln_dx_gpu);
        let lndg = max_diff(&ln.grad_gamma, &ln_dg_gpu);
        let lndb = max_diff(&ln.grad_beta, &ln_db_gpu);

        let mut p_cpu: Vec<f32> = (0..256).map(|_| rng.next_normal_f32()).collect();
        let mut p_gpu = p_cpu.clone();
        let g: Vec<f32> = (0..256).map(|_| rng.next_normal_f32()).collect();
        let mut m_cpu = vec![0.0_f32; 256];
        let mut v_cpu = vec![0.0_f32; 256];
        let mut m_gpu = m_cpu.clone();
        let mut v_gpu = v_cpu.clone();
        crate::nn::adamw_step_slices(
            &mut [&mut p_cpu],
            &[&g],
            &mut m_cpu,
            &mut v_cpu,
            3,
            3e-4,
            0.9,
            0.999,
            1e-8,
            1e-4,
            0.0,
        );
        self.adamw_step(&mut p_gpu, &g, &mut m_gpu, &mut v_gpu, 3, 3e-4, 1e-4, 1.0)?;
        let ad = max_diff(&p_cpu, &p_gpu);

        let tol = 1e-4_f32;
        let all_ok = [lf, ldx, ldw, ldb, sf, sdx, lnf, lndx, lndg, lndb, ad]
            .iter()
            .all(|&e| e < tol && e.is_finite());

        let info = self.rt.info();
        Ok(GpuRlParityReport {
            gpu_name: info.device_name.clone(),
            arch_sm: info.arch_sm.clone(),
            linear_fwd_max_err: lf,
            linear_bwd_dx_max_err: ldx,
            linear_bwd_dw_max_err: ldw,
            linear_bwd_db_max_err: ldb,
            silu_fwd_max_err: sf,
            silu_bwd_max_err: sdx,
            layernorm_fwd_max_err: lnf,
            layernorm_bwd_dx_max_err: lndx,
            layernorm_bwd_dg_max_err: lndg,
            layernorm_bwd_db_max_err: lndb,
            adamw_max_err: ad,
            all_ok,
        })
    }
}
