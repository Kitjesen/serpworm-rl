//! Pure-Rust GPU wrapper for `terrain_telemetry.cu`.
//!
//! Eliminates per-frame D2H copies of 672,144 MPM particles and 24,000+ DEM stones during
//! `RustV2CoupledEngine` simulation while retaining `d_hf` / `d_hf_init` directly in VRAM for
//! zero-copy PBR terrain rendering.

use std::ffi::c_void;
use std::sync::Arc;

use crate::kernels::build_terrain_telemetry_source;
use crate::nvrtc_driver::{CudaDeviceBuf, CudaFunction, CudaModule, NvrtcCudaRuntime};

const BLOCK_THREADS: u32 = 256;
const HF_SENTINEL: f32 = -1.0e6_f32;

#[inline]
fn tt_float_to_ordered_int(f: f32) -> i32 {
    let i = f.to_bits() as i32;
    if i >= 0 {
        i
    } else {
        i ^ 0x7fff_ffff
    }
}

#[inline]
fn grid_1d(n: usize) -> [u32; 3] {
    [(n.max(1) as u32).div_ceil(BLOCK_THREADS), 1, 1]
}

pub struct TerrainTelemetryGpu {
    rt: Arc<NvrtcCudaRuntime>,
    _module: CudaModule,
    fn_clear_f32: CudaFunction,
    fn_clear_i32: CudaFunction,
    fn_coarse_max: CudaFunction,
    fn_coarse_med_cap: CudaFunction,
    fn_fine_splat: CudaFunction,
    fn_init_mask: CudaFunction,
    fn_fill_pass: CudaFunction,
    fn_med_clamp: CudaFunction,
    fn_smooth_med9: CudaFunction,
    fn_hf_clr: CudaFunction,
    fn_rut_depth: CudaFunction,
    fn_dem_clr: CudaFunction,
    fn_dem_motion: CudaFunction,

    pub nx: usize,
    pub ny: usize,
    pub nx_c: usize,
    pub ny_c: usize,
    pub hx0: f32,
    pub hx1: f32,
    pub hy0: f32,
    pub hy1: f32,

    // Persistent VRAM buffers (kept alive for zero-copy PBR renderer)
    pub d_hf_init: CudaDeviceBuf,
    pub d_hf: CudaDeviceBuf,
    pub d_hf_med: CudaDeviceBuf,
    d_hfc_i: CudaDeviceBuf,
    d_hfc_cap: CudaDeviceBuf,
    d_hf_i: CudaDeviceBuf,
    d_m_a: CudaDeviceBuf,
    d_v_a: CudaDeviceBuf,
    d_m_b: CudaDeviceBuf,
    d_v_b: CudaDeviceBuf,
    d_clr_out: CudaDeviceBuf,
    d_rut_out: CudaDeviceBuf,
    d_finite_flag: CudaDeviceBuf,
    d_dem_moved: CudaDeviceBuf,
    d_dem_rot_sum: CudaDeviceBuf,
}

impl TerrainTelemetryGpu {
    pub fn new(
        rt: Arc<NvrtcCudaRuntime>,
        nx: usize,
        ny: usize,
        x_range: (f64, f64),
        y_range: (f64, f64),
        mpm_dx: f64,
    ) -> Result<Self, String> {
        let art = rt.compile_cached(
            build_terrain_telemetry_source(),
            "fg_terrain_telemetry_f32",
            None,
            &["--std=c++17"],
            None,
            true,
        )?;
        let module = rt.load_module(&art.binary)?;
        let fn_clear_f32 = module.get_function("mpm_hf_clear_f32_kernel")?;
        let fn_clear_i32 = module.get_function("mpm_hf_clear_i32_kernel")?;
        let fn_coarse_max = module.get_function("mpm_hf_coarse_max_kernel")?;
        let fn_coarse_med_cap = module.get_function("mpm_hf_coarse_median_cap_kernel")?;
        let fn_fine_splat = module.get_function("mpm_hf_fine_splat_kernel")?;
        let fn_init_mask = module.get_function("mpm_hf_init_mask_kernel")?;
        let fn_fill_pass = module.get_function("mpm_hf_fill_pass_kernel")?;
        let fn_med_clamp = module.get_function("mpm_hf_median_clamp_kernel")?;
        let fn_smooth_med9 = module.get_function("mpm_hf_smooth_med9_kernel")?;
        let fn_hf_clr = module.get_function("hf_clearance_probe_kernel")?;
        let fn_rut_depth = module.get_function("mpm_rut_depth_kernel")?;
        let fn_dem_clr = module.get_function("dem_clearance_probe_kernel")?;
        let fn_dem_motion = module.get_function("dem_motion_stats_kernel")?;

        let (x0, x1) = x_range;
        let (y0, y1) = y_range;
        let dx_h = (x1 - x0) / (nx.max(1) as f64);
        let dy_h = (y1 - y0) / (ny.max(1) as f64);
        let nx_c = (((x1 - x0) / mpm_dx.max(1e-4)).round() as usize).clamp(4, nx.max(4));
        let ny_c = (((y1 - y0) / mpm_dx.max(1e-4)).round() as usize).clamp(4, ny.max(4));
        let n_fine = nx.max(1) * ny.max(1);
        let n_coarse = nx_c * ny_c;

        Ok(Self {
            _module: module,
            fn_clear_f32,
            fn_clear_i32,
            fn_coarse_max,
            fn_coarse_med_cap,
            fn_fine_splat,
            fn_init_mask,
            fn_fill_pass,
            fn_med_clamp,
            fn_smooth_med9,
            fn_hf_clr,
            fn_rut_depth,
            fn_dem_clr,
            fn_dem_motion,
            nx: nx.max(1),
            ny: ny.max(1),
            nx_c,
            ny_c,
            hx0: (x0 + 0.5 * dx_h) as f32,
            hx1: (x1 - 0.5 * dx_h) as f32,
            hy0: (y0 + 0.5 * dy_h) as f32,
            hy1: (y1 - 0.5 * dy_h) as f32,
            d_hf_init: rt.alloc_zeros(n_fine * 4)?,
            d_hf: rt.alloc_zeros(n_fine * 4)?,
            d_hf_med: rt.alloc_zeros(n_fine * 4)?,
            d_hfc_i: rt.alloc_zeros(n_coarse * 4)?,
            d_hfc_cap: rt.alloc_zeros(n_coarse * 4)?,
            d_hf_i: rt.alloc_zeros(n_fine * 4)?,
            d_m_a: rt.alloc_zeros(n_fine * 4)?,
            d_v_a: rt.alloc_zeros(n_fine * 4)?,
            d_m_b: rt.alloc_zeros(n_fine * 4)?,
            d_v_b: rt.alloc_zeros(n_fine * 4)?,
            d_clr_out: rt.alloc_zeros(2 * 4)?,
            d_rut_out: rt.alloc_zeros(4)?,
            d_finite_flag: rt.alloc_slice(&[1_i32])?,
            d_dem_moved: rt.alloc_zeros(4)?,
            d_dem_rot_sum: rt.alloc_zeros(8)?,
            rt,
        })
    }

    pub fn clear_f32(&self, buf_ptr: u64, n: usize, val: f32, stream: *mut c_void) -> Result<(), String> {
        let mut p = buf_ptr;
        let mut n_i = n as i32;
        let mut v = val;
        let mut args: [*mut c_void; 3] = [
            (&mut p as *mut u64).cast(),
            (&mut n_i as *mut i32).cast(),
            (&mut v as *mut f32).cast(),
        ];
        unsafe {
            self.rt.launch_kernel(self.fn_clear_f32, grid_1d(n), [BLOCK_THREADS, 1, 1], 0, stream, &mut args)
        }
    }

    fn clear_i32(&self, buf_ptr: u64, n: usize, val: i32, stream: *mut c_void) -> Result<(), String> {
        let mut p = buf_ptr;
        let mut n_i = n as i32;
        let mut v = val;
        let mut args: [*mut c_void; 3] = [
            (&mut p as *mut u64).cast(),
            (&mut n_i as *mut i32).cast(),
            (&mut v as *mut i32).cast(),
        ];
        unsafe {
            self.rt.launch_kernel(self.fn_clear_i32, grid_1d(n), [BLOCK_THREADS, 1, 1], 0, stream, &mut args)
        }
    }

    /// Reconstruct clean MPM heightfield (`d_hf`) and 3x3-median clearance map (`d_hf_med`) entirely on GPU.
    /// If `save_as_init` is true, also copies `d_hf` into `d_hf_init`.
    pub fn build_mpm_heightfield(
        &self,
        d_x_ptr: u64,
        d_v_ptr: u64,
        n_particles: usize,
        x_range: (f64, f64),
        y_range: (f64, f64),
        z_floor: f64,
        z_max_surface: f64,
        mpm_dx: f64,
        save_as_init: bool,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let n_fine = self.nx * self.ny;
        let n_coarse = self.nx_c * self.ny_c;
        let sent_i = tt_float_to_ordered_int(HF_SENTINEL);
        self.clear_i32(self.d_hfc_i.device_ptr(), n_coarse, sent_i, stream)?;
        self.clear_i32(self.d_hf_i.device_ptr(), n_fine, sent_i, stream)?;
        self.clear_i32(self.d_finite_flag.device_ptr(), 1, 1, stream)?;

        let (x0, x1) = x_range;
        let (y0, y1) = y_range;
        let dx_h = (x1 - x0) / (self.nx as f64);
        let dy_h = (y1 - y0) / (self.ny as f64);
        let r_grain = (0.68 * mpm_dx).max(1.15 * dx_h.max(dy_h));

        let mut np_i = n_particles as i32;
        let mut p_x = d_x_ptr;
        let mut p_v = d_v_ptr;
        let mut nxc_i = self.nx_c as i32;
        let mut nyc_i = self.ny_c as i32;
        let mut x0_f = x0 as f32;
        let mut x1_f = x1 as f32;
        let mut y0_f = y0 as f32;
        let mut y1_f = y1 as f32;
        let mut zmax_f = z_max_surface as f32;
        let mut p_hfci = self.d_hfc_i.device_ptr();
        let mut p_fin = self.d_finite_flag.device_ptr();
        let mut args1: [*mut c_void; 12] = [
            (&mut np_i as *mut i32).cast(),
            (&mut p_x as *mut u64).cast(),
            (&mut p_v as *mut u64).cast(),
            (&mut nxc_i as *mut i32).cast(),
            (&mut nyc_i as *mut i32).cast(),
            (&mut x0_f as *mut f32).cast(),
            (&mut x1_f as *mut f32).cast(),
            (&mut y0_f as *mut f32).cast(),
            (&mut y1_f as *mut f32).cast(),
            (&mut zmax_f as *mut f32).cast(),
            (&mut p_hfci as *mut u64).cast(),
            (&mut p_fin as *mut u64).cast(),
        ];
        unsafe {
            self.rt.launch_kernel(self.fn_coarse_max, grid_1d(n_particles), [BLOCK_THREADS, 1, 1], 0, stream, &mut args1)?;
        }

        let mut sent_f = HF_SENTINEL;
        let mut p_cap = self.d_hfc_cap.device_ptr();
        let mut args2: [*mut c_void; 5] = [
            (&mut p_hfci as *mut u64).cast(),
            (&mut nxc_i as *mut i32).cast(),
            (&mut nyc_i as *mut i32).cast(),
            (&mut sent_f as *mut f32).cast(),
            (&mut p_cap as *mut u64).cast(),
        ];
        unsafe {
            self.rt.launch_kernel(self.fn_coarse_med_cap, grid_1d(n_coarse), [BLOCK_THREADS, 1, 1], 0, stream, &mut args2)?;
        }

        let mut nx_i = self.nx as i32;
        let mut ny_i = self.ny as i32;
        let mut r2_f = (r_grain * r_grain) as f32;
        let mut p_hfi = self.d_hf_i.device_ptr();
        let mut args3: [*mut c_void; 15] = [
            (&mut np_i as *mut i32).cast(),
            (&mut p_x as *mut u64).cast(),
            (&mut p_v as *mut u64).cast(),
            (&mut nxc_i as *mut i32).cast(),
            (&mut nyc_i as *mut i32).cast(),
            (&mut p_cap as *mut u64).cast(),
            (&mut nx_i as *mut i32).cast(),
            (&mut ny_i as *mut i32).cast(),
            (&mut x0_f as *mut f32).cast(),
            (&mut x1_f as *mut f32).cast(),
            (&mut y0_f as *mut f32).cast(),
            (&mut y1_f as *mut f32).cast(),
            (&mut zmax_f as *mut f32).cast(),
            (&mut r2_f as *mut f32).cast(),
            (&mut p_hfi as *mut u64).cast(),
        ];
        unsafe {
            self.rt.launch_kernel(self.fn_fine_splat, grid_1d(n_particles), [BLOCK_THREADS, 1, 1], 0, stream, &mut args3)?;
        }

        let mut nf_i = n_fine as i32;
        let mut p_ma = self.d_m_a.device_ptr();
        let mut p_va = self.d_v_a.device_ptr();
        let mut args4: [*mut c_void; 5] = [
            (&mut p_hfi as *mut u64).cast(),
            (&mut nf_i as *mut i32).cast(),
            (&mut sent_f as *mut f32).cast(),
            (&mut p_ma as *mut u64).cast(),
            (&mut p_va as *mut u64).cast(),
        ];
        unsafe {
            self.rt.launch_kernel(self.fn_init_mask, grid_1d(n_fine), [BLOCK_THREADS, 1, 1], 0, stream, &mut args4)?;
        }

        // 5 ping-pong gap-fill passes
        let mut src_m = self.d_m_a.device_ptr();
        let mut src_v = self.d_v_a.device_ptr();
        let mut dst_m = self.d_m_b.device_ptr();
        let mut dst_v = self.d_v_b.device_ptr();
        for _ in 0..5 {
            let mut sm = src_m;
            let mut sv = src_v;
            let mut dm = dst_m;
            let mut dv = dst_v;
            let mut args_fill: [*mut c_void; 6] = [
                (&mut sm as *mut u64).cast(),
                (&mut sv as *mut u64).cast(),
                (&mut nx_i as *mut i32).cast(),
                (&mut ny_i as *mut i32).cast(),
                (&mut dm as *mut u64).cast(),
                (&mut dv as *mut u64).cast(),
            ];
            unsafe {
                self.rt.launch_kernel(self.fn_fill_pass, grid_1d(n_fine), [BLOCK_THREADS, 1, 1], 0, stream, &mut args_fill)?;
            }
            std::mem::swap(&mut src_m, &mut dst_m);
            std::mem::swap(&mut src_v, &mut dst_v);
        }

        let mut zf_f = z_floor as f32;
        let mut p_hf = self.d_hf.device_ptr();
        let mut args_mc: [*mut c_void; 6] = [
            (&mut src_m as *mut u64).cast(),
            (&mut src_v as *mut u64).cast(),
            (&mut nx_i as *mut i32).cast(),
            (&mut ny_i as *mut i32).cast(),
            (&mut zf_f as *mut f32).cast(),
            (&mut p_hf as *mut u64).cast(),
        ];
        unsafe {
            self.rt.launch_kernel(self.fn_med_clamp, grid_1d(n_fine), [BLOCK_THREADS, 1, 1], 0, stream, &mut args_mc)?;
        }

        let mut p_hfm = self.d_hf_med.device_ptr();
        let mut args_sm: [*mut c_void; 4] = [
            (&mut p_hf as *mut u64).cast(),
            (&mut nx_i as *mut i32).cast(),
            (&mut ny_i as *mut i32).cast(),
            (&mut p_hfm as *mut u64).cast(),
        ];
        unsafe {
            self.rt.launch_kernel(self.fn_smooth_med9, grid_1d(n_fine), [BLOCK_THREADS, 1, 1], 0, stream, &mut args_sm)?;
        }

        if save_as_init {
            unsafe {
                self.d_hf_init.copy_from_device_async(&self.d_hf, n_fine * 4, stream)?;
            }
        }
        Ok(())
    }

    pub fn read_finite_flag(&self, stream: *mut c_void) -> Result<bool, String> {
        unsafe {
            self.rt.synchronize_stream(stream)?;
        }
        let mut fl = [0_i32; 1];
        self.d_finite_flag.copy_to_host(&mut fl)?;
        Ok(fl[0] != 0)
    }

    pub fn probe_hf_clearances(
        &self,
        core_x_ptr: u64,
        head_pts_loc_ptr: u64,
        tail_pts_loc_ptr: u64,
        hf_surf_ptr: u64,
        nx: usize,
        ny: usize,
        hx_range: (f32, f32),
        hy_range: (f32, f32),
        stream: *mut c_void,
    ) -> Result<(f64, f64), String> {
        let mut p_cx = core_x_ptr;
        let mut p_hd = head_pts_loc_ptr;
        let mut p_tl = tail_pts_loc_ptr;
        let mut p_hf = hf_surf_ptr;
        let mut nx_i = nx as i32;
        let mut ny_i = ny as i32;
        let mut hx0 = hx_range.0;
        let mut hx1 = hx_range.1;
        let mut hy0 = hy_range.0;
        let mut hy1 = hy_range.1;
        let mut p_out = self.d_clr_out.device_ptr();
        let mut args: [*mut c_void; 11] = [
            (&mut p_cx as *mut u64).cast(),
            (&mut p_hd as *mut u64).cast(),
            (&mut p_tl as *mut u64).cast(),
            (&mut p_hf as *mut u64).cast(),
            (&mut nx_i as *mut i32).cast(),
            (&mut ny_i as *mut i32).cast(),
            (&mut hx0 as *mut f32).cast(),
            (&mut hx1 as *mut f32).cast(),
            (&mut hy0 as *mut f32).cast(),
            (&mut hy1 as *mut f32).cast(),
            (&mut p_out as *mut u64).cast(),
        ];
        unsafe {
            self.rt.launch_kernel(self.fn_hf_clr, [1, 1, 1], [1, 1, 1], 0, stream, &mut args)?;
            self.rt.synchronize_stream(stream)?;
        }
        let mut clr = [0.0_f32; 2];
        self.d_clr_out.copy_to_host(&mut clr)?;
        Ok((clr[0] as f64, clr[1] as f64))
    }

    pub fn compute_mpm_rut_depth_mm(
        &self,
        init_tail_x: f64,
        core_x_ptr: u64,
        stream: *mut c_void,
    ) -> Result<f64, String> {
        let mut p_cur = self.d_hf.device_ptr();
        let mut p_init = self.d_hf_init.device_ptr();
        let mut nx_i = self.nx as i32;
        let mut ny_i = self.ny as i32;
        let mut hx0 = self.hx0;
        let mut hx1 = self.hx1;
        let mut hy0 = self.hy0;
        let mut hy1 = self.hy1;
        let mut itx = init_tail_x;
        let mut p_cx = core_x_ptr;
        let mut p_out = self.d_rut_out.device_ptr();
        let mut args: [*mut c_void; 11] = [
            (&mut p_cur as *mut u64).cast(),
            (&mut p_init as *mut u64).cast(),
            (&mut nx_i as *mut i32).cast(),
            (&mut ny_i as *mut i32).cast(),
            (&mut hx0 as *mut f32).cast(),
            (&mut hx1 as *mut f32).cast(),
            (&mut hy0 as *mut f32).cast(),
            (&mut hy1 as *mut f32).cast(),
            (&mut itx as *mut f64).cast(),
            (&mut p_cx as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
        ];
        unsafe {
            self.rt.launch_kernel(self.fn_rut_depth, [1, 1, 1], [1, 1, 1], 0, stream, &mut args)?;
            self.rt.synchronize_stream(stream)?;
        }
        let mut r = [0.0_f32; 1];
        self.d_rut_out.copy_to_host(&mut r)?;
        Ok(r[0] as f64)
    }

    pub fn probe_dem_clearances(
        &self,
        n_stones: usize,
        stone_x_ptr: u64,
        stone_r_ptr: u64,
        core_x_ptr: u64,
        head_pts_loc_ptr: u64,
        tail_pts_loc_ptr: u64,
        top_default: f64,
        stream: *mut c_void,
    ) -> Result<(f64, f64), String> {
        let mut ns = n_stones as i32;
        let mut p_sx = stone_x_ptr;
        let mut p_sr = stone_r_ptr;
        let mut p_cx = core_x_ptr;
        let mut p_hd = head_pts_loc_ptr;
        let mut p_tl = tail_pts_loc_ptr;
        let mut td = top_default as f32;
        let mut p_out = self.d_clr_out.device_ptr();
        let mut args: [*mut c_void; 8] = [
            (&mut ns as *mut i32).cast(),
            (&mut p_sx as *mut u64).cast(),
            (&mut p_sr as *mut u64).cast(),
            (&mut p_cx as *mut u64).cast(),
            (&mut p_hd as *mut u64).cast(),
            (&mut p_tl as *mut u64).cast(),
            (&mut td as *mut f32).cast(),
            (&mut p_out as *mut u64).cast(),
        ];
        unsafe {
            self.rt.launch_kernel(self.fn_dem_clr, [1, 1, 1], [9, 1, 1], 0, stream, &mut args)?;
            self.rt.synchronize_stream(stream)?;
        }
        let mut clr = [0.0_f32; 2];
        self.d_clr_out.copy_to_host(&mut clr)?;
        Ok((clr[0] as f64, clr[1] as f64))
    }

    pub fn compute_dem_motion_stats(
        &self,
        n_stones: usize,
        stone_x_ptr: u64,
        stone_v_ptr: u64,
        stone_q_ptr: u64,
        init_x_ptr: u64,
        init_q_ptr: u64,
        stream: *mut c_void,
    ) -> Result<(usize, f64, bool), String> {
        self.clear_i32(self.d_dem_moved.device_ptr(), 1, 0, stream)?;
        unsafe {
            self.d_dem_rot_sum.zero_async(stream)?;
        }
        self.clear_i32(self.d_finite_flag.device_ptr(), 1, 1, stream)?;
        let mut ns = n_stones as i32;
        let mut p_sx = stone_x_ptr;
        let mut p_sv = stone_v_ptr;
        let mut p_sq = stone_q_ptr;
        let mut p_ix = init_x_ptr;
        let mut p_iq = init_q_ptr;
        let mut p_mv = self.d_dem_moved.device_ptr();
        let mut p_rs = self.d_dem_rot_sum.device_ptr();
        let mut p_fn = self.d_finite_flag.device_ptr();
        let mut args: [*mut c_void; 9] = [
            (&mut ns as *mut i32).cast(),
            (&mut p_sx as *mut u64).cast(),
            (&mut p_sv as *mut u64).cast(),
            (&mut p_sq as *mut u64).cast(),
            (&mut p_ix as *mut u64).cast(),
            (&mut p_iq as *mut u64).cast(),
            (&mut p_mv as *mut u64).cast(),
            (&mut p_rs as *mut u64).cast(),
            (&mut p_fn as *mut u64).cast(),
        ];
        unsafe {
            self.rt.launch_kernel(self.fn_dem_motion, grid_1d(n_stones), [BLOCK_THREADS, 1, 1], 0, stream, &mut args)?;
            self.rt.synchronize_stream(stream)?;
        }
        let mut mv = [0_i32; 1];
        let mut rs = [0.0_f64; 1];
        let mut fl = [0_i32; 1];
        self.d_dem_moved.copy_to_host(&mut mv)?;
        self.d_dem_rot_sum.copy_to_host(&mut rs)?;
        self.d_finite_flag.copy_to_host(&mut fl)?;
        let mean_deg = rs[0] / (n_stones.max(1) as f64);
        Ok((mv[0].max(0) as usize, mean_deg, fl[0] != 0))
    }
}
