//! Native Rust CUDA Graph Terrain Execution Engines (`FlexGraph-RS v3`).
//!
//! Moves CUDA stream/event synchronization, async memset, kernel dispatch, and executable CUDA
//! Graph capture/replay into Rust (`nvrtc_driver`), eliminating Python/`ctypes` per-substep launch
//! overhead across:
//! - [`RustGrassGpuEngine`]: 3D Cosserat grass canopy + Bekker-Wong root-mat soil (`grass_blades_fused_kernel`
//!   register-resident multi-frame loop + coupled graph replay).
//! - [`RustDemGpuEngine`]: 3D spatial-hash Hertz-Mindlin DEM gravel with Verlet delayed hash rebuild
//!   (`hash_interval >= 1`).
//! - [`RustMpmGpuEngine`]: 3D Drucker-Prager MLS-MPM sand/soil with ping-pong fused `mpm_g2p2g_kernel`
//!   CUDA Graphs and strict IEEE arithmetic (no `--use_fast_math`).

use crate::nvrtc_driver::{CudaEvent, CudaFunction, CudaGraphExec, CudaModule, CudaStream, NvrtcCudaRuntime};
use std::ffi::c_void;
use std::path::PathBuf;

const BLOCK_THREADS: u32 = 256;

#[inline]
fn grid_1d(n: usize) -> [u32; 3] {
    [((n.max(1)) as u32).div_ceil(BLOCK_THREADS), 1, 1]
}

#[inline]
fn real_u32_count(elems: usize, is_fp64: bool) -> usize {
    if is_fp64 {
        elems.saturating_mul(2)
    } else {
        elems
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
// 1. Grass Turf GPU Engine (Cosserat Blades + Root-Mat Soil)
// ============================================================================

/// C-ABI parameter block for [`RustGrassGpuEngine::step_many`].
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FgGrassGpuStepParams {
    pub batch: i32,
    pub n_blades: i32,
    pub nx_s: i32,
    pub ny_s: i32,
    pub n_sub: i32,
    pub include_rootmat: u32,
    pub has_ext_tip: u32,
    pub soil_flat: u32,
    pub _pad_g: u32,
    pub n_b: i32,
    pub n_c: i32,
    pub n_box: i32,
    pub has_aniso: i32,
    pub n_sc: i32,

    pub dt_sub: f64,
    pub dt_wrench: f64,
    pub ox_s: f64,
    pub oy_s: f64,
    pub dx_s: f64,
    pub dy_s: f64,
    pub inv_dx_s: f64,
    pub inv_dy_s: f64,
    pub soil_z0: f64,

    pub bw_k: f64,
    pub bw_n: f64,
    pub soil_damp: f64,
    pub soil_col_mass_per_m2: f64,
    pub mat_k_restore: f64,
    pub mat_damp: f64,
    pub plastic_yield_m: f64,
    pub plastic_ratio: f64,
    pub max_sink_m: f64,
    pub soil_mu: f64,
    pub strip_mu: f64,

    pub blade_radius: f64,
    pub blade_mass_kg: f64,
    pub hinge_damp_ratio: f64,
    pub k_contact: f64,
    pub c_contact: f64,
    pub mu_stem: f64,
    pub plastic_yield_rad: f64,
    pub plastic_gain: f64,
    pub plastic_max_frac: f64,
    pub max_tilt_rad: f64,

    // Device pointers (0 = nullptr)
    pub ext_tip_force: u64,
    pub root_xy: u64,
    pub blade_len: u64,
    pub blade_ei: u64,
    pub dpsi_nat: u64,
    pub soil_z: u64,
    pub soil_vz: u64,
    pub soil_pl: u64,
    pub dpsi: u64,
    pub dpsi_dot: u64,
    pub dpsi_pl: u64,
    pub body_x: u64,
    pub body_v: u64,
    pub body_r: u64,
    pub cap_a: u64,
    pub cap_b: u64,
    pub cap_r: u64,
    pub cap_owner: u64,
    pub box_p: u64,
    pub box_q: u64,
    pub box_h: u64,
    pub box_owner: u64,
    pub box_aniso_mu: u64,
    pub box_aabb: u64,
    pub sc_a: u64,
    pub sc_b: u64,
    pub sc_r: u64,
    pub sc_oa: u64,
    pub sc_ob: u64,
    pub sc_u0: u64,
    pub sc_u1: u64,
    pub strip_aabb: u64,
    pub body_wrench: u64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct GrassGraphKey {
    bits: [u64; 32],
    ptrs: [u64; 33],
    ints: [i32; 12],
}

impl GrassGraphKey {
    fn from_params(p: &FgGrassGpuStepParams) -> Self {
        Self {
            bits: [
                p.dt_sub.to_bits(),
                p.dt_wrench.to_bits(),
                p.ox_s.to_bits(),
                p.oy_s.to_bits(),
                p.dx_s.to_bits(),
                p.dy_s.to_bits(),
                p.inv_dx_s.to_bits(),
                p.inv_dy_s.to_bits(),
                p.soil_z0.to_bits(),
                p.bw_k.to_bits(),
                p.bw_n.to_bits(),
                p.soil_damp.to_bits(),
                p.soil_col_mass_per_m2.to_bits(),
                p.mat_k_restore.to_bits(),
                p.mat_damp.to_bits(),
                p.plastic_yield_m.to_bits(),
                p.plastic_ratio.to_bits(),
                p.max_sink_m.to_bits(),
                p.soil_mu.to_bits(),
                p.strip_mu.to_bits(),
                p.blade_radius.to_bits(),
                p.blade_mass_kg.to_bits(),
                p.hinge_damp_ratio.to_bits(),
                p.k_contact.to_bits(),
                p.c_contact.to_bits(),
                p.mu_stem.to_bits(),
                p.plastic_yield_rad.to_bits(),
                p.plastic_gain.to_bits(),
                p.plastic_max_frac.to_bits(),
                p.max_tilt_rad.to_bits(),
                0,
                0,
            ],
            ptrs: [
                p.ext_tip_force,
                p.root_xy,
                p.blade_len,
                p.blade_ei,
                p.dpsi_nat,
                p.soil_z,
                p.soil_vz,
                p.soil_pl,
                p.dpsi,
                p.dpsi_dot,
                p.dpsi_pl,
                p.body_x,
                p.body_v,
                p.body_r,
                p.cap_a,
                p.cap_b,
                p.cap_r,
                p.cap_owner,
                p.box_p,
                p.box_q,
                p.box_h,
                p.box_owner,
                p.box_aniso_mu,
                p.box_aabb,
                p.sc_a,
                p.sc_b,
                p.sc_r,
                p.sc_oa,
                p.sc_ob,
                p.sc_u0,
                p.sc_u1,
                p.strip_aabb,
                p.body_wrench,
            ],
            ints: [
                p.batch,
                p.n_blades,
                p.nx_s,
                p.ny_s,
                p.n_sub,
                p.include_rootmat as i32,
                p.has_ext_tip as i32,
                p.n_b,
                p.n_c,
                p.n_box,
                p.has_aniso,
                p.n_sc,
            ],
        }
    }
}

pub struct RustGrassGpuEngine {
    rt: NvrtcCudaRuntime,
    _module: CudaModule,
    fn_rootmat: CudaFunction,
    fn_blades: CudaFunction,
    fn_blades_fused: CudaFunction,
    stream: CudaStream,
    ev_in: CudaEvent,
    ev_out: CudaEvent,
    is_fp64: bool,
    cached_key: Option<GrassGraphKey>,
    cached_graph: Option<CudaGraphExec>,
}

impl RustGrassGpuEngine {
    pub fn new(
        source: &str,
        name: &str,
        is_fp64: bool,
        device_ordinal: i32,
        extra_search_dirs: &[PathBuf],
    ) -> Result<Self, String> {
        let rt = NvrtcCudaRuntime::init(device_ordinal, extra_search_dirs)?;
        // Strict IEEE arithmetic: no --use_fast_math on continuum kernels.
        let art = rt.compile_cached(source, name, None, &[], None, true)?;
        let module = rt.load_module(&art.binary)?;
        let fn_rootmat = module.get_function("grass_rootmat_soil_kernel")?;
        let fn_blades = module.get_function("grass_blades_kernel")?;
        let fn_blades_fused = module.get_function("grass_blades_fused_kernel")?;
        let stream = rt.create_stream()?;
        let ev_in = rt.create_event()?;
        let ev_out = rt.create_event()?;
        Ok(Self {
            rt,
            _module: module,
            fn_rootmat,
            fn_blades,
            fn_blades_fused,
            stream,
            ev_in,
            ev_out,
            is_fp64,
            cached_key: None,
            cached_graph: None,
        })
    }

    pub fn invalidate_graph(&mut self) {
        self.cached_graph = None;
        self.cached_key = None;
    }

    unsafe fn launch_rootmat(&self, p: &FgGrassGpuStepParams, stream: *mut c_void) -> Result<(), String> {
        let n_cells = (p.batch as usize) * (p.nx_s as usize) * (p.ny_s as usize);
        if n_cells == 0 {
            return Ok(());
        }
        let is64 = self.is_fp64;
        let mut b = p.batch;
        let mut nx = p.nx_s;
        let mut ny = p.ny_s;
        let mut ox = ScalarArg::from_f64(p.ox_s, is64);
        let mut oy = ScalarArg::from_f64(p.oy_s, is64);
        let mut dx = ScalarArg::from_f64(p.dx_s, is64);
        let mut dy = ScalarArg::from_f64(p.dy_s, is64);
        let mut z0 = ScalarArg::from_f64(p.soil_z0, is64);
        let mut dt_sub = ScalarArg::from_f64(p.dt_sub, is64);
        let mut dt_w = ScalarArg::from_f64(p.dt_wrench, is64);
        let mut bw_k = ScalarArg::from_f64(p.bw_k, is64);
        let mut bw_n = ScalarArg::from_f64(p.bw_n, is64);
        let mut s_damp = ScalarArg::from_f64(p.soil_damp, is64);
        let mut col_m = ScalarArg::from_f64(p.soil_col_mass_per_m2, is64);
        let mut mat_k = ScalarArg::from_f64(p.mat_k_restore, is64);
        let mut mat_d = ScalarArg::from_f64(p.mat_damp, is64);
        let mut pl_y = ScalarArg::from_f64(p.plastic_yield_m, is64);
        let mut pl_r = ScalarArg::from_f64(p.plastic_ratio, is64);
        let mut max_s = ScalarArg::from_f64(p.max_sink_m, is64);
        let mut n_b = p.n_b;
        let mut n_box = p.n_box;
        let mut has_aniso = p.has_aniso;
        let mut s_mu = ScalarArg::from_f64(p.soil_mu, is64);
        let mut n_sc = p.n_sc;
        let mut st_mu = ScalarArg::from_f64(p.strip_mu, is64);

        let mut bx = p.body_x;
        let mut bv = p.body_v;
        let mut bp = p.box_p;
        let mut bq = p.box_q;
        let mut bh = p.box_h;
        let mut bo = p.box_owner;
        let mut ba = p.box_aniso_mu;
        let mut bab = p.box_aabb;
        let mut sca = p.sc_a;
        let mut scb = p.sc_b;
        let mut scr = p.sc_r;
        let mut scoa = p.sc_oa;
        let mut scob = p.sc_ob;
        let mut scu0 = p.sc_u0;
        let mut scu1 = p.sc_u1;
        let mut stab = p.strip_aabb;
        let mut sz = p.soil_z;
        let mut svz = p.soil_vz;
        let mut spl = p.soil_pl;
        let mut bw = p.body_wrench;

        let mut args: [*mut c_void; 45] = [
            (&mut b as *mut i32).cast(),
            (&mut nx as *mut i32).cast(),
            (&mut ny as *mut i32).cast(),
            ox.as_mut_ptr(),
            oy.as_mut_ptr(),
            dx.as_mut_ptr(),
            dy.as_mut_ptr(),
            z0.as_mut_ptr(),
            dt_sub.as_mut_ptr(),
            dt_w.as_mut_ptr(),
            bw_k.as_mut_ptr(),
            bw_n.as_mut_ptr(),
            s_damp.as_mut_ptr(),
            col_m.as_mut_ptr(),
            mat_k.as_mut_ptr(),
            mat_d.as_mut_ptr(),
            pl_y.as_mut_ptr(),
            pl_r.as_mut_ptr(),
            max_s.as_mut_ptr(),
            (&mut n_b as *mut i32).cast(),
            (&mut n_box as *mut i32).cast(),
            (&mut has_aniso as *mut i32).cast(),
            s_mu.as_mut_ptr(),
            (&mut n_sc as *mut i32).cast(),
            st_mu.as_mut_ptr(),
            (&mut bx as *mut u64).cast(),
            (&mut bv as *mut u64).cast(),
            (&mut bp as *mut u64).cast(),
            (&mut bq as *mut u64).cast(),
            (&mut bh as *mut u64).cast(),
            (&mut bo as *mut u64).cast(),
            (&mut ba as *mut u64).cast(),
            (&mut bab as *mut u64).cast(),
            (&mut sca as *mut u64).cast(),
            (&mut scb as *mut u64).cast(),
            (&mut scr as *mut u64).cast(),
            (&mut scoa as *mut u64).cast(),
            (&mut scob as *mut u64).cast(),
            (&mut scu0 as *mut u64).cast(),
            (&mut scu1 as *mut u64).cast(),
            (&mut stab as *mut u64).cast(),
            (&mut sz as *mut u64).cast(),
            (&mut svz as *mut u64).cast(),
            (&mut spl as *mut u64).cast(),
            (&mut bw as *mut u64).cast(),
        ];
        self.rt
            .launch_kernel(self.fn_rootmat, grid_1d(n_cells), [BLOCK_THREADS, 1, 1], 0, stream, &mut args)
    }

    unsafe fn launch_blades(&self, p: &FgGrassGpuStepParams, stream: *mut c_void) -> Result<(), String> {
        let total = (p.batch as usize) * (p.n_blades as usize);
        if total == 0 {
            return Ok(());
        }
        let is64 = self.is_fp64;
        let mut b = p.batch;
        let mut n = p.n_blades;
        let mut dt_sub = ScalarArg::from_f64(p.dt_sub, is64);
        let mut dt_w = ScalarArg::from_f64(p.dt_wrench, is64);
        let mut nx = p.nx_s;
        let mut ny = p.ny_s;
        let mut ox = ScalarArg::from_f64(p.ox_s, is64);
        let mut oy = ScalarArg::from_f64(p.oy_s, is64);
        let mut idx = ScalarArg::from_f64(p.inv_dx_s, is64);
        let mut idy = ScalarArg::from_f64(p.inv_dy_s, is64);
        let mut z0 = ScalarArg::from_f64(p.soil_z0, is64);
        let mut br = ScalarArg::from_f64(p.blade_radius, is64);
        let mut bm = ScalarArg::from_f64(p.blade_mass_kg, is64);
        let mut hdr = ScalarArg::from_f64(p.hinge_damp_ratio, is64);
        let mut kc = ScalarArg::from_f64(p.k_contact, is64);
        let mut cc = ScalarArg::from_f64(p.c_contact, is64);
        let mut ms = ScalarArg::from_f64(p.mu_stem, is64);
        let mut py = ScalarArg::from_f64(p.plastic_yield_rad, is64);
        let mut pg = ScalarArg::from_f64(p.plastic_gain, is64);
        let mut pmf = ScalarArg::from_f64(p.plastic_max_frac, is64);
        let mut mt = ScalarArg::from_f64(p.max_tilt_rad, is64);
        let mut has_ext = p.has_ext_tip as i32;
        let mut ext = p.ext_tip_force;
        let mut rxy = p.root_xy;
        let mut bl = p.blade_len;
        let mut bei = p.blade_ei;
        let mut dnat = p.dpsi_nat;
        let mut sz = p.soil_z;
        let mut n_b = p.n_b;
        let mut n_c = p.n_c;
        let mut n_box = p.n_box;
        let mut n_sc = p.n_sc;
        let mut bx = p.body_x;
        let mut bv = p.body_v;
        let mut bod_r = p.body_r;
        let mut ca = p.cap_a;
        let mut cb = p.cap_b;
        let mut cr = p.cap_r;
        let mut co = p.cap_owner;
        let mut bp = p.box_p;
        let mut bq = p.box_q;
        let mut bh = p.box_h;
        let mut bo = p.box_owner;
        let mut bab = p.box_aabb;
        let mut sca = p.sc_a;
        let mut scb = p.sc_b;
        let mut scr = p.sc_r;
        let mut scoa = p.sc_oa;
        let mut scob = p.sc_ob;
        let mut scu0 = p.sc_u0;
        let mut scu1 = p.sc_u1;
        let mut stab = p.strip_aabb;
        let mut dpsi = p.dpsi;
        let mut ddot = p.dpsi_dot;
        let mut dpl = p.dpsi_pl;
        let mut bw = p.body_wrench;

        let mut args: [*mut c_void; 56] = [
            (&mut b as *mut i32).cast(),
            (&mut n as *mut i32).cast(),
            dt_sub.as_mut_ptr(),
            dt_w.as_mut_ptr(),
            (&mut nx as *mut i32).cast(),
            (&mut ny as *mut i32).cast(),
            ox.as_mut_ptr(),
            oy.as_mut_ptr(),
            idx.as_mut_ptr(),
            idy.as_mut_ptr(),
            z0.as_mut_ptr(),
            br.as_mut_ptr(),
            bm.as_mut_ptr(),
            hdr.as_mut_ptr(),
            kc.as_mut_ptr(),
            cc.as_mut_ptr(),
            ms.as_mut_ptr(),
            py.as_mut_ptr(),
            pg.as_mut_ptr(),
            pmf.as_mut_ptr(),
            mt.as_mut_ptr(),
            (&mut has_ext as *mut i32).cast(),
            (&mut ext as *mut u64).cast(),
            (&mut rxy as *mut u64).cast(),
            (&mut bl as *mut u64).cast(),
            (&mut bei as *mut u64).cast(),
            (&mut dnat as *mut u64).cast(),
            (&mut sz as *mut u64).cast(),
            (&mut n_b as *mut i32).cast(),
            (&mut n_c as *mut i32).cast(),
            (&mut n_box as *mut i32).cast(),
            (&mut n_sc as *mut i32).cast(),
            (&mut bx as *mut u64).cast(),
            (&mut bv as *mut u64).cast(),
            (&mut bod_r as *mut u64).cast(),
            (&mut ca as *mut u64).cast(),
            (&mut cb as *mut u64).cast(),
            (&mut cr as *mut u64).cast(),
            (&mut co as *mut u64).cast(),
            (&mut bp as *mut u64).cast(),
            (&mut bq as *mut u64).cast(),
            (&mut bh as *mut u64).cast(),
            (&mut bo as *mut u64).cast(),
            (&mut bab as *mut u64).cast(),
            (&mut sca as *mut u64).cast(),
            (&mut scb as *mut u64).cast(),
            (&mut scr as *mut u64).cast(),
            (&mut scoa as *mut u64).cast(),
            (&mut scob as *mut u64).cast(),
            (&mut scu0 as *mut u64).cast(),
            (&mut scu1 as *mut u64).cast(),
            (&mut stab as *mut u64).cast(),
            (&mut dpsi as *mut u64).cast(),
            (&mut ddot as *mut u64).cast(),
            (&mut dpl as *mut u64).cast(),
            (&mut bw as *mut u64).cast(),
        ];
        self.rt
            .launch_kernel(self.fn_blades, grid_1d(total), [BLOCK_THREADS, 1, 1], 0, stream, &mut args)
    }

    unsafe fn launch_blades_fused(
        &self,
        p: &FgGrassGpuStepParams,
        n_sub_inner: i32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let total = (p.batch as usize) * (p.n_blades as usize);
        if total == 0 || n_sub_inner <= 0 {
            return Ok(());
        }
        let is64 = self.is_fp64;
        let mut b = p.batch;
        let mut n = p.n_blades;
        let mut nsub = n_sub_inner;
        let mut dt_sub = ScalarArg::from_f64(p.dt_sub, is64);
        let mut nx = p.nx_s;
        let mut ny = p.ny_s;
        let mut ox = ScalarArg::from_f64(p.ox_s, is64);
        let mut oy = ScalarArg::from_f64(p.oy_s, is64);
        let mut idx = ScalarArg::from_f64(p.inv_dx_s, is64);
        let mut idy = ScalarArg::from_f64(p.inv_dy_s, is64);
        let mut z0 = ScalarArg::from_f64(p.soil_z0, is64);
        let mut bm = ScalarArg::from_f64(p.blade_mass_kg, is64);
        let mut hdr = ScalarArg::from_f64(p.hinge_damp_ratio, is64);
        let mut kc = ScalarArg::from_f64(p.k_contact, is64);
        let mut cc = ScalarArg::from_f64(p.c_contact, is64);
        let mut py = ScalarArg::from_f64(p.plastic_yield_rad, is64);
        let mut pg = ScalarArg::from_f64(p.plastic_gain, is64);
        let mut pmf = ScalarArg::from_f64(p.plastic_max_frac, is64);
        let mut mt = ScalarArg::from_f64(p.max_tilt_rad, is64);
        let mut has_ext = p.has_ext_tip as i32;
        let mut soil_flat = p.soil_flat as i32;
        let mut ext = p.ext_tip_force;
        let mut rxy = p.root_xy;
        let mut bl = p.blade_len;
        let mut bei = p.blade_ei;
        let mut dnat = p.dpsi_nat;
        let mut sz = p.soil_z;
        let mut dpsi = p.dpsi;
        let mut ddot = p.dpsi_dot;
        let mut dpl = p.dpsi_pl;

        let mut args: [*mut c_void; 30] = [
            (&mut b as *mut i32).cast(),
            (&mut n as *mut i32).cast(),
            (&mut nsub as *mut i32).cast(),
            dt_sub.as_mut_ptr(),
            (&mut nx as *mut i32).cast(),
            (&mut ny as *mut i32).cast(),
            ox.as_mut_ptr(),
            oy.as_mut_ptr(),
            idx.as_mut_ptr(),
            idy.as_mut_ptr(),
            z0.as_mut_ptr(),
            bm.as_mut_ptr(),
            hdr.as_mut_ptr(),
            kc.as_mut_ptr(),
            cc.as_mut_ptr(),
            py.as_mut_ptr(),
            pg.as_mut_ptr(),
            pmf.as_mut_ptr(),
            mt.as_mut_ptr(),
            (&mut has_ext as *mut i32).cast(),
            (&mut soil_flat as *mut i32).cast(),
            (&mut ext as *mut u64).cast(),
            (&mut rxy as *mut u64).cast(),
            (&mut bl as *mut u64).cast(),
            (&mut bei as *mut u64).cast(),
            (&mut dnat as *mut u64).cast(),
            (&mut sz as *mut u64).cast(),
            (&mut dpsi as *mut u64).cast(),
            (&mut ddot as *mut u64).cast(),
            (&mut dpl as *mut u64).cast(),
        ];
        const GRASS_FUSED_BLOCK: u32 = 64;
        let g_fused = [(total.max(1) as u32).div_ceil(GRASS_FUSED_BLOCK), 1, 1];
        self.rt.launch_kernel(
            self.fn_blades_fused,
            g_fused,
            [GRASS_FUSED_BLOCK, 1, 1],
            0,
            stream,
            &mut args,
        )
    }

    /// Advance `n_steps` frames on `caller_stream` with zero host synchronization.
    ///
    /// # Safety
    /// All nonzero device pointers in `p` must remain valid for the duration of the call, and
    /// `caller_stream` must be null or a valid `CUstream` in the active CUDA context.
    pub unsafe fn step_many(
        &mut self,
        p: &FgGrassGpuStepParams,
        n_steps: usize,
        caller_stream: *mut c_void,
    ) -> Result<(), String> {
        if n_steps == 0 || p.batch <= 0 {
            return Ok(());
        }
        let n_sub = p.n_sub.max(1);
        let fast_fused = p.include_rootmat == 0
            && p.body_wrench == 0
            && p.n_b == 0
            && p.n_box == 0
            && p.n_sc == 0;

        let handoff = StreamHandoff::begin(
            &self.rt,
            &self.stream,
            &self.ev_in,
            &self.ev_out,
            caller_stream,
        )?;

        if fast_fused {
            let total_sub_i64 = (n_sub as i64).saturating_mul(n_steps as i64);
            let mut rem = total_sub_i64;
            while rem > 0 {
                let chunk = rem.min(i32::MAX as i64) as i32;
                self.launch_blades_fused(p, chunk, self.stream.raw())?;
                rem -= chunk as i64;
            }
            return handoff.finish();
        }

        let wrench_elems = if p.body_wrench != 0 && p.n_b > 0 {
            real_u32_count((p.batch as usize) * (p.n_b as usize) * 6, self.is_fp64)
        } else {
            0
        };
        let key = GrassGraphKey::from_params(p);
        if self.cached_key != Some(key) || self.cached_graph.is_none() {
            let graph = self.rt.capture_graph(&self.stream, || {
                for _ in 0..n_sub {
                    if p.include_rootmat != 0 {
                        self.launch_rootmat(p, self.stream.raw())?;
                    }
                    self.launch_blades(p, self.stream.raw())?;
                }
                Ok(())
            })?;
            self.cached_graph = Some(graph);
            self.cached_key = Some(key);
        }

        if wrench_elems > 0 {
            self.rt.memset_d32_async(p.body_wrench, 0, wrench_elems, self.stream.raw())?;
        }
        let graph = self.cached_graph.as_ref().unwrap();
        for _ in 0..n_steps {
            self.rt.launch_graph(graph, self.stream.raw())?;
        }
        handoff.finish()
    }
}

// ============================================================================
// 2. DEM Granular GPU Engine (Spatial-Hash Hertz-Mindlin + Verlet Rebuild)
// ============================================================================

/// C-ABI parameter block for [`RustDemGpuEngine::step_many`].
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FgDemGpuStepParams {
    pub batch: i32,
    pub n_particles: i32,
    pub m_buckets: i32,
    pub n_sub: i32,
    pub hash_interval: i32,
    pub enable_sleep: i32,
    pub sleep_calm_ticks: i32,
    pub n_b: i32,
    pub n_c: i32,
    pub n_box: i32,
    pub has_aniso: i32,
    pub n_sc: i32,

    pub dt_sub: f64,
    pub dt_wrench: f64,
    pub inv_cell_size: f64,
    pub gx: f64,
    pub gy: f64,
    pub gz: f64,
    pub e_star: f64,
    pub g_star: f64,
    pub beta_e: f64,
    pub mu_pp: f64,
    pub mu_roll: f64,
    pub e_star_wall: f64,
    pub mu_wall: f64,
    pub sleep_wake_v: f64,
    pub linear_damp: f64,
    pub angular_damp: f64,
    pub max_speed: f64,
    pub sleep_v: f64,
    pub sleep_w: f64,
    pub sleep_a: f64,
    pub body_mu: f64,
    pub body_restitution: f64,
    pub body_k: f64,
    pub body_c: f64,
    pub strip_mu: f64,

    // Device pointers (0 = nullptr)
    pub radii: u64,
    pub mass: u64,
    pub x: u64,
    pub sleep_ref_x: u64,
    pub v: u64,
    pub omega: u64,
    pub q: u64,
    pub f_buf: u64,
    pub tau_buf: u64,
    pub cell_head: u64,
    pub cell_next: u64,
    pub cell_coord: u64,
    pub awake: u64,
    pub wake_next: u64,
    pub calm_steps: u64,
    pub sdf_buf: u64,
    pub body_x: u64,
    pub body_v: u64,
    pub body_r: u64,
    pub body_m: u64,
    pub cap_a: u64,
    pub cap_b: u64,
    pub cap_r: u64,
    pub cap_owner: u64,
    pub box_p: u64,
    pub box_q: u64,
    pub box_h: u64,
    pub box_owner: u64,
    pub box_aniso_mu: u64,
    pub sc_a: u64,
    pub sc_b: u64,
    pub sc_r: u64,
    pub sc_oa: u64,
    pub sc_ob: u64,
    pub sc_u0: u64,
    pub sc_u1: u64,
    pub strip_aabb: u64,
    pub body_wrench: u64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct DemGraphKey {
    ints: [i32; 12],
    bits: [u64; 25],
    ptrs: [u64; 38],
}

impl DemGraphKey {
    fn from_params(p: &FgDemGpuStepParams) -> Self {
        Self {
            ints: [
                p.batch,
                p.n_particles,
                p.m_buckets,
                p.n_sub,
                p.hash_interval.max(1),
                p.enable_sleep,
                p.sleep_calm_ticks,
                p.n_b,
                p.n_c,
                p.n_box,
                p.has_aniso,
                p.n_sc,
            ],
            bits: [
                p.dt_sub.to_bits(),
                p.dt_wrench.to_bits(),
                p.inv_cell_size.to_bits(),
                p.gx.to_bits(),
                p.gy.to_bits(),
                p.gz.to_bits(),
                p.e_star.to_bits(),
                p.g_star.to_bits(),
                p.beta_e.to_bits(),
                p.mu_pp.to_bits(),
                p.mu_roll.to_bits(),
                p.e_star_wall.to_bits(),
                p.mu_wall.to_bits(),
                p.sleep_wake_v.to_bits(),
                p.linear_damp.to_bits(),
                p.angular_damp.to_bits(),
                p.max_speed.to_bits(),
                p.sleep_v.to_bits(),
                p.sleep_w.to_bits(),
                p.sleep_a.to_bits(),
                p.body_mu.to_bits(),
                p.body_restitution.to_bits(),
                p.body_k.to_bits(),
                p.body_c.to_bits(),
                p.strip_mu.to_bits(),
            ],
            ptrs: [
                p.radii,
                p.mass,
                p.x,
                p.sleep_ref_x,
                p.v,
                p.omega,
                p.q,
                p.f_buf,
                p.tau_buf,
                p.cell_head,
                p.cell_next,
                p.cell_coord,
                p.awake,
                p.wake_next,
                p.calm_steps,
                p.sdf_buf,
                p.body_x,
                p.body_v,
                p.body_r,
                p.body_m,
                p.cap_a,
                p.cap_b,
                p.cap_r,
                p.cap_owner,
                p.box_p,
                p.box_q,
                p.box_h,
                p.box_owner,
                p.box_aniso_mu,
                p.sc_a,
                p.sc_b,
                p.sc_r,
                p.sc_oa,
                p.sc_ob,
                p.sc_u0,
                p.sc_u1,
                p.strip_aabb,
                p.body_wrench,
            ],
        }
    }
}

pub struct RustDemGpuEngine {
    rt: NvrtcCudaRuntime,
    _module: CudaModule,
    _fn_clear_hash: CudaFunction,
    fn_insert_hash: CudaFunction,
    fn_forces: CudaFunction,
    fn_integrate: CudaFunction,
    fn_couple: CudaFunction,
    fn_strip: CudaFunction,
    fn_smem_fused: CudaFunction,
    stream: CudaStream,
    ev_in: CudaEvent,
    ev_out: CudaEvent,
    is_fp64: bool,
    cached_key: Option<DemGraphKey>,
    cached_graph: Option<CudaGraphExec>,
}

impl RustDemGpuEngine {
    pub fn new(
        source: &str,
        name: &str,
        is_fp64: bool,
        device_ordinal: i32,
        extra_search_dirs: &[PathBuf],
    ) -> Result<Self, String> {
        let rt = NvrtcCudaRuntime::init(device_ordinal, extra_search_dirs)?;
        let art = rt.compile_cached(source, name, None, &[], None, true)?;
        let module = rt.load_module(&art.binary)?;
        let fn_clear_hash = module.get_function("dem_clear_hash_kernel")?;
        let fn_insert_hash = module.get_function("dem_insert_hash_kernel")?;
        let fn_forces = module.get_function("dem_forces_kernel")?;
        let fn_integrate = module.get_function("dem_integrate_kernel")?;
        let fn_couple = module.get_function("dem_couple_bodies_kernel")?;
        let fn_strip = module.get_function("dem_strip_capsule_contact_kernel")?;
        let fn_smem_fused = module.get_function("dem_smem_fused_kernel")?;
        let stream = rt.create_stream()?;
        let ev_in = rt.create_event()?;
        let ev_out = rt.create_event()?;
        Ok(Self {
            rt,
            _module: module,
            _fn_clear_hash: fn_clear_hash,
            fn_insert_hash,
            fn_forces,
            fn_integrate,
            fn_couple,
            fn_strip,
            fn_smem_fused,
            stream,
            ev_in,
            ev_out,
            is_fp64,
            cached_key: None,
            cached_graph: None,
        })
    }

    pub fn invalidate_graph(&mut self) {
        self.cached_graph = None;
        self.cached_key = None;
    }

    unsafe fn launch_substep_nodes(
        &self,
        p: &FgDemGpuStepParams,
        total_n: usize,
        total_b: usize,
        rebuild_hash: bool,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let is64 = self.is_fp64;
        let p_grid = grid_1d(total_n);

        if p.enable_sleep != 0 && p.wake_next != 0 {
            self.rt.memset_d8_async(p.wake_next, 0, total_n, stream)?;
        }

        if rebuild_hash {
            // Two's complement -1i32 == 0xFFFF_FFFFu32 matches dem_clear_hash_kernel identically.
            self.rt.memset_d32_async(p.cell_head, u32::MAX, total_b, stream)?;
            let mut b = p.batch;
            let mut n = p.n_particles;
            let mut mb = p.m_buckets;
            let mut inv_cs = ScalarArg::from_f64(p.inv_cell_size, is64);
            let mut xp = p.x;
            let mut ch = p.cell_head;
            let mut cn = p.cell_next;
            let mut cc = p.cell_coord;
            let mut args: [*mut c_void; 8] = [
                (&mut b as *mut i32).cast(),
                (&mut n as *mut i32).cast(),
                (&mut mb as *mut i32).cast(),
                inv_cs.as_mut_ptr(),
                (&mut xp as *mut u64).cast(),
                (&mut ch as *mut u64).cast(),
                (&mut cn as *mut u64).cast(),
                (&mut cc as *mut u64).cast(),
            ];
            self.rt.launch_kernel(
                self.fn_insert_hash,
                p_grid,
                [BLOCK_THREADS, 1, 1],
                0,
                stream,
                &mut args,
            )?;
        }

        // dem_forces_kernel
        {
            let mut b = p.batch;
            let mut n = p.n_particles;
            let mut mb = p.m_buckets;
            let mut dt_sub = ScalarArg::from_f64(p.dt_sub, is64);
            let mut gx = ScalarArg::from_f64(p.gx, is64);
            let mut gy = ScalarArg::from_f64(p.gy, is64);
            let mut gz = ScalarArg::from_f64(p.gz, is64);
            let mut es = ScalarArg::from_f64(p.e_star, is64);
            let mut gs = ScalarArg::from_f64(p.g_star, is64);
            let mut be = ScalarArg::from_f64(p.beta_e, is64);
            let mut mu = ScalarArg::from_f64(p.mu_pp, is64);
            let mut mur = ScalarArg::from_f64(p.mu_roll, is64);
            let mut esw = ScalarArg::from_f64(p.e_star_wall, is64);
            let mut muw = ScalarArg::from_f64(p.mu_wall, is64);
            let mut en_sl = p.enable_sleep;
            let mut wv = ScalarArg::from_f64(p.sleep_wake_v, is64);
            let mut aw = p.awake;
            let mut wn = p.wake_next;
            let mut rad = p.radii;
            let mut mass = p.mass;
            let mut xp = p.x;
            let mut srx = p.sleep_ref_x;
            let mut vp = p.v;
            let mut wp = p.omega;
            let mut ch = p.cell_head;
            let mut cn = p.cell_next;
            let mut cc = p.cell_coord;
            let mut sdf = p.sdf_buf;
            let mut fb = p.f_buf;
            let mut tb = p.tau_buf;

            let mut args: [*mut c_void; 30] = [
                (&mut b as *mut i32).cast(),
                (&mut n as *mut i32).cast(),
                (&mut mb as *mut i32).cast(),
                dt_sub.as_mut_ptr(),
                gx.as_mut_ptr(),
                gy.as_mut_ptr(),
                gz.as_mut_ptr(),
                es.as_mut_ptr(),
                gs.as_mut_ptr(),
                be.as_mut_ptr(),
                mu.as_mut_ptr(),
                mur.as_mut_ptr(),
                esw.as_mut_ptr(),
                muw.as_mut_ptr(),
                (&mut en_sl as *mut i32).cast(),
                wv.as_mut_ptr(),
                (&mut aw as *mut u64).cast(),
                (&mut wn as *mut u64).cast(),
                (&mut rad as *mut u64).cast(),
                (&mut mass as *mut u64).cast(),
                (&mut xp as *mut u64).cast(),
                (&mut srx as *mut u64).cast(),
                (&mut vp as *mut u64).cast(),
                (&mut wp as *mut u64).cast(),
                (&mut ch as *mut u64).cast(),
                (&mut cn as *mut u64).cast(),
                (&mut cc as *mut u64).cast(),
                (&mut sdf as *mut u64).cast(),
                (&mut fb as *mut u64).cast(),
                (&mut tb as *mut u64).cast(),
            ];
            self.rt
                .launch_kernel(self.fn_forces, p_grid, [BLOCK_THREADS, 1, 1], 0, stream, &mut args)?;
        }

        // dem_integrate_kernel
        {
            let mut b = p.batch;
            let mut n = p.n_particles;
            let mut dt_sub = ScalarArg::from_f64(p.dt_sub, is64);
            let mut ld = ScalarArg::from_f64(p.linear_damp, is64);
            let mut ad = ScalarArg::from_f64(p.angular_damp, is64);
            let mut ms = ScalarArg::from_f64(p.max_speed, is64);
            let mut sv = ScalarArg::from_f64(p.sleep_v, is64);
            let mut sw = ScalarArg::from_f64(p.sleep_w, is64);
            let mut sa = ScalarArg::from_f64(p.sleep_a, is64);
            let mut en_sl = p.enable_sleep;
            let mut calm = p.sleep_calm_ticks;
            let mut aw = p.awake;
            let mut wn = p.wake_next;
            let mut cs = p.calm_steps;
            let mut rad = p.radii;
            let mut mass = p.mass;
            let mut fb = p.f_buf;
            let mut tb = p.tau_buf;
            let mut xp = p.x;
            let mut vp = p.v;
            let mut wp = p.omega;
            let mut qp = p.q;

            let mut args: [*mut c_void; 22] = [
                (&mut b as *mut i32).cast(),
                (&mut n as *mut i32).cast(),
                dt_sub.as_mut_ptr(),
                ld.as_mut_ptr(),
                ad.as_mut_ptr(),
                ms.as_mut_ptr(),
                sv.as_mut_ptr(),
                sw.as_mut_ptr(),
                sa.as_mut_ptr(),
                (&mut en_sl as *mut i32).cast(),
                (&mut calm as *mut i32).cast(),
                (&mut aw as *mut u64).cast(),
                (&mut wn as *mut u64).cast(),
                (&mut cs as *mut u64).cast(),
                (&mut rad as *mut u64).cast(),
                (&mut mass as *mut u64).cast(),
                (&mut fb as *mut u64).cast(),
                (&mut tb as *mut u64).cast(),
                (&mut xp as *mut u64).cast(),
                (&mut vp as *mut u64).cast(),
                (&mut wp as *mut u64).cast(),
                (&mut qp as *mut u64).cast(),
            ];
            self.rt.launch_kernel(
                self.fn_integrate,
                p_grid,
                [BLOCK_THREADS, 1, 1],
                0,
                stream,
                &mut args,
            )?;
        }

        // dem_couple_bodies_kernel
        if p.body_wrench != 0 && (p.n_b > 0 || p.n_c > 0 || p.n_box > 0) {
            let mut b = p.batch;
            let mut n = p.n_particles;
            let mut n_b = p.n_b;
            let mut n_c = p.n_c;
            let mut n_box = p.n_box;
            let mut dt_sub = ScalarArg::from_f64(p.dt_sub, is64);
            let mut dt_w = ScalarArg::from_f64(p.dt_wrench, is64);
            let mut bmu = ScalarArg::from_f64(p.body_mu, is64);
            let mut brest = ScalarArg::from_f64(p.body_restitution, is64);
            let mut bk = ScalarArg::from_f64(p.body_k, is64);
            let mut bc = ScalarArg::from_f64(p.body_c, is64);
            let mut rad = p.radii;
            let mut mass = p.mass;
            let mut bx = p.body_x;
            let mut bv = p.body_v;
            let mut br = p.body_r;
            let mut bm = p.body_m;
            let mut ca = p.cap_a;
            let mut cb = p.cap_b;
            let mut cr = p.cap_r;
            let mut co = p.cap_owner;
            let mut bp = p.box_p;
            let mut bq = p.box_q;
            let mut bh = p.box_h;
            let mut bo = p.box_owner;
            let mut has_aniso = p.has_aniso;
            let mut ba = p.box_aniso_mu;
            let mut xp = p.x;
            let mut vp = p.v;
            let mut wp = p.omega;
            let mut bw = p.body_wrench;
            let mut aw = if p.enable_sleep != 0 { p.awake } else { 0 };

            let mut args: [*mut c_void; 32] = [
                (&mut b as *mut i32).cast(),
                (&mut n as *mut i32).cast(),
                (&mut n_b as *mut i32).cast(),
                (&mut n_c as *mut i32).cast(),
                (&mut n_box as *mut i32).cast(),
                dt_sub.as_mut_ptr(),
                dt_w.as_mut_ptr(),
                bmu.as_mut_ptr(),
                brest.as_mut_ptr(),
                bk.as_mut_ptr(),
                bc.as_mut_ptr(),
                (&mut rad as *mut u64).cast(),
                (&mut mass as *mut u64).cast(),
                (&mut bx as *mut u64).cast(),
                (&mut bv as *mut u64).cast(),
                (&mut br as *mut u64).cast(),
                (&mut bm as *mut u64).cast(),
                (&mut ca as *mut u64).cast(),
                (&mut cb as *mut u64).cast(),
                (&mut cr as *mut u64).cast(),
                (&mut co as *mut u64).cast(),
                (&mut bp as *mut u64).cast(),
                (&mut bq as *mut u64).cast(),
                (&mut bh as *mut u64).cast(),
                (&mut bo as *mut u64).cast(),
                (&mut has_aniso as *mut i32).cast(),
                (&mut ba as *mut u64).cast(),
                (&mut xp as *mut u64).cast(),
                (&mut vp as *mut u64).cast(),
                (&mut wp as *mut u64).cast(),
                (&mut bw as *mut u64).cast(),
                (&mut aw as *mut u64).cast(),
            ];
            self.rt
                .launch_kernel(self.fn_couple, p_grid, [BLOCK_THREADS, 1, 1], 0, stream, &mut args)?;
        }

        // dem_strip_capsule_contact_kernel
        if p.body_wrench != 0 && p.n_sc > 0 && p.sc_a != 0 && p.sc_b != 0 {
            let mut b = p.batch;
            let mut n = p.n_particles;
            let mut dt_sub = ScalarArg::from_f64(p.dt_sub, is64);
            let mut dt_w = ScalarArg::from_f64(p.dt_wrench, is64);
            let mut n_b = p.n_b;
            let mut n_sc = p.n_sc;
            let mut smu = ScalarArg::from_f64(p.strip_mu, is64);
            let mut rad = p.radii;
            let mut mass = p.mass;
            let mut bx = p.body_x;
            let mut bv = p.body_v;
            let mut bm = p.body_m;
            let mut sca = p.sc_a;
            let mut scb = p.sc_b;
            let mut scr = p.sc_r;
            let mut scoa = p.sc_oa;
            let mut scob = p.sc_ob;
            let mut scu0 = p.sc_u0;
            let mut scu1 = p.sc_u1;
            let mut stab = p.strip_aabb;
            let mut xp = p.x;
            let mut vp = p.v;
            let mut wp = p.omega;
            let mut bw = p.body_wrench;
            let mut aw = if p.enable_sleep != 0 { p.awake } else { 0 };

            let mut args: [*mut c_void; 25] = [
                (&mut b as *mut i32).cast(),
                (&mut n as *mut i32).cast(),
                dt_sub.as_mut_ptr(),
                dt_w.as_mut_ptr(),
                (&mut n_b as *mut i32).cast(),
                (&mut n_sc as *mut i32).cast(),
                smu.as_mut_ptr(),
                (&mut rad as *mut u64).cast(),
                (&mut mass as *mut u64).cast(),
                (&mut bx as *mut u64).cast(),
                (&mut bv as *mut u64).cast(),
                (&mut bm as *mut u64).cast(),
                (&mut sca as *mut u64).cast(),
                (&mut scb as *mut u64).cast(),
                (&mut scr as *mut u64).cast(),
                (&mut scoa as *mut u64).cast(),
                (&mut scob as *mut u64).cast(),
                (&mut scu0 as *mut u64).cast(),
                (&mut scu1 as *mut u64).cast(),
                (&mut stab as *mut u64).cast(),
                (&mut xp as *mut u64).cast(),
                (&mut vp as *mut u64).cast(),
                (&mut wp as *mut u64).cast(),
                (&mut bw as *mut u64).cast(),
                (&mut aw as *mut u64).cast(),
            ];
            self.rt
                .launch_kernel(self.fn_strip, p_grid, [BLOCK_THREADS, 1, 1], 0, stream, &mut args)?;
        }

        Ok(())
    }

    unsafe fn launch_smem_fused(
        &self,
        p: &FgDemGpuStepParams,
        n_sub_inner: i32,
        block_dim: u32,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let is64 = self.is_fp64;
        let mut b = p.batch;
        let mut n = p.n_particles;
        let mut nsub = n_sub_inner;
        let mut dt_sub = ScalarArg::from_f64(p.dt_sub, is64);
        let mut dt_w = ScalarArg::from_f64(p.dt_wrench, is64);
        let mut inv_cs = ScalarArg::from_f64(p.inv_cell_size, is64);
        let mut gx = ScalarArg::from_f64(p.gx, is64);
        let mut gy = ScalarArg::from_f64(p.gy, is64);
        let mut gz = ScalarArg::from_f64(p.gz, is64);
        let mut es = ScalarArg::from_f64(p.e_star, is64);
        let mut gs = ScalarArg::from_f64(p.g_star, is64);
        let mut be = ScalarArg::from_f64(p.beta_e, is64);
        let mut mu = ScalarArg::from_f64(p.mu_pp, is64);
        let mut mur = ScalarArg::from_f64(p.mu_roll, is64);
        let mut esw = ScalarArg::from_f64(p.e_star_wall, is64);
        let mut muw = ScalarArg::from_f64(p.mu_wall, is64);
        let mut ld = ScalarArg::from_f64(p.linear_damp, is64);
        let mut ad = ScalarArg::from_f64(p.angular_damp, is64);
        let mut ms = ScalarArg::from_f64(p.max_speed, is64);
        let mut sv = ScalarArg::from_f64(p.sleep_v, is64);
        let mut sw = ScalarArg::from_f64(p.sleep_w, is64);
        let mut sa = ScalarArg::from_f64(p.sleep_a, is64);
        let mut n_b = p.n_b;
        let mut n_c = p.n_c;
        let mut n_box = p.n_box;
        let mut has_aniso = p.has_aniso;
        let mut n_sc = p.n_sc;
        let mut bmu = ScalarArg::from_f64(p.body_mu, is64);
        let mut brest = ScalarArg::from_f64(p.body_restitution, is64);
        let mut bk = ScalarArg::from_f64(p.body_k, is64);
        let mut bc = ScalarArg::from_f64(p.body_c, is64);
        let mut smu = ScalarArg::from_f64(p.strip_mu, is64);

        let mut rad = p.radii;
        let mut mass = p.mass;
        let mut sdf = p.sdf_buf;
        let mut bx = p.body_x;
        let mut bv = p.body_v;
        let mut br = p.body_r;
        let mut bm = p.body_m;
        let mut ca = p.cap_a;
        let mut cb = p.cap_b;
        let mut cr = p.cap_r;
        let mut co = p.cap_owner;
        let mut bp = p.box_p;
        let mut bq = p.box_q;
        let mut bh = p.box_h;
        let mut bo = p.box_owner;
        let mut ba = p.box_aniso_mu;
        let mut sca = p.sc_a;
        let mut scb = p.sc_b;
        let mut scr = p.sc_r;
        let mut scoa = p.sc_oa;
        let mut scob = p.sc_ob;
        let mut scu0 = p.sc_u0;
        let mut scu1 = p.sc_u1;
        let mut stab = p.strip_aabb;
        let mut xp = p.x;
        let mut vp = p.v;
        let mut wp = p.omega;
        let mut qp = p.q;
        let mut bw = p.body_wrench;

        let mut args: [*mut c_void; 61] = [
            (&mut b as *mut i32).cast(),
            (&mut n as *mut i32).cast(),
            (&mut nsub as *mut i32).cast(),
            dt_sub.as_mut_ptr(),
            dt_w.as_mut_ptr(),
            inv_cs.as_mut_ptr(),
            gx.as_mut_ptr(),
            gy.as_mut_ptr(),
            gz.as_mut_ptr(),
            es.as_mut_ptr(),
            gs.as_mut_ptr(),
            be.as_mut_ptr(),
            mu.as_mut_ptr(),
            mur.as_mut_ptr(),
            esw.as_mut_ptr(),
            muw.as_mut_ptr(),
            ld.as_mut_ptr(),
            ad.as_mut_ptr(),
            ms.as_mut_ptr(),
            sv.as_mut_ptr(),
            sw.as_mut_ptr(),
            sa.as_mut_ptr(),
            (&mut n_b as *mut i32).cast(),
            (&mut n_c as *mut i32).cast(),
            (&mut n_box as *mut i32).cast(),
            (&mut has_aniso as *mut i32).cast(),
            (&mut n_sc as *mut i32).cast(),
            bmu.as_mut_ptr(),
            brest.as_mut_ptr(),
            bk.as_mut_ptr(),
            bc.as_mut_ptr(),
            smu.as_mut_ptr(),
            (&mut rad as *mut u64).cast(),
            (&mut mass as *mut u64).cast(),
            (&mut sdf as *mut u64).cast(),
            (&mut bx as *mut u64).cast(),
            (&mut bv as *mut u64).cast(),
            (&mut br as *mut u64).cast(),
            (&mut bm as *mut u64).cast(),
            (&mut ca as *mut u64).cast(),
            (&mut cb as *mut u64).cast(),
            (&mut cr as *mut u64).cast(),
            (&mut co as *mut u64).cast(),
            (&mut bp as *mut u64).cast(),
            (&mut bq as *mut u64).cast(),
            (&mut bh as *mut u64).cast(),
            (&mut bo as *mut u64).cast(),
            (&mut ba as *mut u64).cast(),
            (&mut sca as *mut u64).cast(),
            (&mut scb as *mut u64).cast(),
            (&mut scr as *mut u64).cast(),
            (&mut scoa as *mut u64).cast(),
            (&mut scob as *mut u64).cast(),
            (&mut scu0 as *mut u64).cast(),
            (&mut scu1 as *mut u64).cast(),
            (&mut stab as *mut u64).cast(),
            (&mut xp as *mut u64).cast(),
            (&mut vp as *mut u64).cast(),
            (&mut wp as *mut u64).cast(),
            (&mut qp as *mut u64).cast(),
            (&mut bw as *mut u64).cast(),
        ];
        self.rt.launch_kernel(
            self.fn_smem_fused,
            [p.batch as u32, 1, 1],
            [block_dim, 1, 1],
            0,
            stream,
            &mut args,
        )
    }

    pub unsafe fn step_many(
        &mut self,
        p: &FgDemGpuStepParams,
        n_steps: usize,
        caller_stream: *mut c_void,
    ) -> Result<(), String> {
        let total_n = (p.batch as usize) * (p.n_particles as usize);
        let total_b = (p.batch as usize) * (p.m_buckets as usize);
        if n_steps == 0 || total_n == 0 {
            return Ok(());
        }
        let n_sub = p.n_sub.max(1);
        let hash_interval = p.hash_interval.max(1);

        let max_n = if self.is_fp64 { 256 } else { 512 };
        let can_smem = p.enable_sleep == 0 && p.n_particles > 0 && p.n_particles <= max_n;
        let smem_block = (p.n_particles.max(1) as u32)
            .next_power_of_two()
            .clamp(32, max_n as u32);
        let is_uncoupled = p.body_wrench == 0
            && p.n_b == 0
            && p.n_c == 0
            && p.n_box == 0
            && p.n_sc == 0;

        // Fast path: persistent single-block SMEM kernel across all frames & substeps
        if can_smem && is_uncoupled {
            let handoff = StreamHandoff::begin(
                &self.rt,
                &self.stream,
                &self.ev_in,
                &self.ev_out,
                caller_stream,
            )?;
            let mut rem = (n_sub as i64).saturating_mul(n_steps as i64);
            while rem > 0 {
                let chunk = rem.min(i32::MAX as i64) as i32;
                self.launch_smem_fused(p, chunk, smem_block, self.stream.raw())?;
                rem -= chunk as i64;
            }
            return handoff.finish();
        }

        let wrench_elems = if p.body_wrench != 0 && p.n_b > 0 {
            real_u32_count((p.batch as usize) * (p.n_b as usize) * 6, self.is_fp64)
        } else {
            0
        };
        let key = DemGraphKey::from_params(p);
        if self.cached_key != Some(key) || self.cached_graph.is_none() {
            let graph = self.rt.capture_graph(&self.stream, || {
                if can_smem {
                    self.launch_smem_fused(p, n_sub, smem_block, self.stream.raw())?;
                } else {
                    for sub in 0..n_sub {
                        self.launch_substep_nodes(
                            p,
                            total_n,
                            total_b,
                            sub % hash_interval == 0,
                            self.stream.raw(),
                        )?;
                    }
                }
                Ok(())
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
        if wrench_elems > 0 {
            self.rt.memset_d32_async(p.body_wrench, 0, wrench_elems, self.stream.raw())?;
        }
        let graph = self.cached_graph.as_ref().unwrap();
        for _ in 0..n_steps {
            self.rt.launch_graph(graph, self.stream.raw())?;
        }
        handoff.finish()
    }
}

// ============================================================================
// 3. MLS-MPM Soil GPU Engine (Ping-Pong Fused G2P2G CUDA Graph)
// ============================================================================

/// C-ABI parameter block for [`RustMpmGpuEngine::step_many`].
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FgMpmGpuStepParams {
    pub batch: i32,
    pub n_particles: i32,
    pub nx: i32,
    pub ny: i32,
    pub nz: i32,
    pub n_sub: i32,
    pub enable_domain_walls: i32,
    pub use_g2p2g: i32,
    pub n_b: i32,
    pub n_c: i32,
    pub n_box: i32,
    pub has_aniso: i32,
    pub n_sc: i32,
    pub use_sparse: i32,

    pub ox: f64,
    pub oy: f64,
    pub oz: f64,
    pub dx: f64,
    pub inv_dx: f64,
    pub dt_sub: f64,
    pub dt_wrench: f64,
    pub p_mass: f64,
    pub p_vol0: f64,
    pub mu: f64,
    pub lam: f64,
    pub alpha_dp: f64,
    pub cohesion: f64,
    pub gx: f64,
    pub gy: f64,
    pub gz: f64,
    pub grid_damp: f64,
    pub sdf_mu: f64,
    pub sdf_margin: f64,
    pub body_mu: f64,
    pub body_restitution: f64,
    pub body_k: f64,
    pub body_c: f64,
    pub strip_mu: f64,

    // Device pointers (0 = nullptr)
    pub x: u64,
    pub v: u64,
    pub c_mat: u64,
    pub f_mat: u64,
    pub vc: u64,
    pub grid_m_a: u64,
    pub grid_v_a: u64,
    pub grid_m_b: u64,
    pub grid_v_b: u64,
    pub grid_mv_a: u64,
    pub grid_mv_b: u64,
    pub active_cells_a: u64,
    pub active_cells_b: u64,
    pub active_count_a: u64,
    pub active_count_b: u64,
    pub diag_counters: u64,
    pub sdf_buf: u64,
    pub body_x: u64,
    pub body_v: u64,
    pub body_r: u64,
    pub body_m: u64,
    pub cap_a: u64,
    pub cap_b: u64,
    pub cap_r: u64,
    pub cap_owner: u64,
    pub box_p: u64,
    pub box_q: u64,
    pub box_h: u64,
    pub box_owner: u64,
    pub box_aniso_mu: u64,
    pub box_aabb: u64,
    pub sc_a: u64,
    pub sc_b: u64,
    pub sc_r: u64,
    pub sc_oa: u64,
    pub sc_ob: u64,
    pub sc_u0: u64,
    pub sc_u1: u64,
    pub strip_aabb: u64,
    pub body_wrench: u64,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct MpmGraphKey {
    ints: [i32; 14],
    // Includes exact bit patterns of ox, oy, oz so shift_grid_origin invalidates graph cache.
    bits: [u64; 24],
    ptrs: [u64; 40],
}

impl MpmGraphKey {
    fn from_params(p: &FgMpmGpuStepParams) -> Self {
        Self {
            ints: [
                p.batch,
                p.n_particles,
                p.nx,
                p.ny,
                p.nz,
                p.n_sub,
                p.enable_domain_walls,
                p.use_g2p2g,
                p.n_b,
                p.n_c,
                p.n_box,
                p.has_aniso,
                p.n_sc,
                p.use_sparse,
            ],
            bits: [
                p.ox.to_bits(),
                p.oy.to_bits(),
                p.oz.to_bits(),
                p.dx.to_bits(),
                p.inv_dx.to_bits(),
                p.dt_sub.to_bits(),
                p.dt_wrench.to_bits(),
                p.p_mass.to_bits(),
                p.p_vol0.to_bits(),
                p.mu.to_bits(),
                p.lam.to_bits(),
                p.alpha_dp.to_bits(),
                p.cohesion.to_bits(),
                p.gx.to_bits(),
                p.gy.to_bits(),
                p.gz.to_bits(),
                p.grid_damp.to_bits(),
                p.sdf_mu.to_bits(),
                p.sdf_margin.to_bits(),
                p.body_mu.to_bits(),
                p.body_restitution.to_bits(),
                p.body_k.to_bits(),
                p.body_c.to_bits(),
                p.strip_mu.to_bits(),
            ],
            ptrs: [
                p.x,
                p.v,
                p.c_mat,
                p.f_mat,
                p.vc,
                p.grid_m_a,
                p.grid_v_a,
                p.grid_m_b,
                p.grid_v_b,
                p.grid_mv_a,
                p.grid_mv_b,
                p.active_cells_a,
                p.active_cells_b,
                p.active_count_a,
                p.active_count_b,
                p.diag_counters,
                p.sdf_buf,
                p.body_x,
                p.body_v,
                p.body_r,
                p.body_m,
                p.cap_a,
                p.cap_b,
                p.cap_r,
                p.cap_owner,
                p.box_p,
                p.box_q,
                p.box_h,
                p.box_owner,
                p.box_aniso_mu,
                p.box_aabb,
                p.sc_a,
                p.sc_b,
                p.sc_r,
                p.sc_oa,
                p.sc_ob,
                p.sc_u0,
                p.sc_u1,
                p.strip_aabb,
                p.body_wrench,
            ],
        }
    }
}

pub struct RustMpmGpuEngine {
    rt: NvrtcCudaRuntime,
    _module: CudaModule,
    _fn_clear_grid: CudaFunction,
    fn_p2g: CudaFunction,
    fn_grid_update: CudaFunction,
    fn_g2p: CudaFunction,
    fn_g2p2g: CudaFunction,
    fn_p2g_sparse: CudaFunction,
    fn_g2p2g_sparse: CudaFunction,
    fn_grid_upd_sparse: CudaFunction,
    fn_g2p_sparse: CudaFunction,
    fn_tall_wheel: CudaFunction,
    fn_strip: CudaFunction,
    stream: CudaStream,
    ev_in: CudaEvent,
    ev_out: CudaEvent,
    is_fp64: bool,
    cached_key: Option<MpmGraphKey>,
    cached_graph: Option<CudaGraphExec>,
}

impl RustMpmGpuEngine {
    pub fn new(
        source: &str,
        name: &str,
        is_fp64: bool,
        device_ordinal: i32,
        extra_search_dirs: &[PathBuf],
    ) -> Result<Self, String> {
        let rt = NvrtcCudaRuntime::init(device_ordinal, extra_search_dirs)?;
        // Strict IEEE arithmetic: no --use_fast_math on continuum kernels.
        let art = rt.compile_cached(source, name, None, &[], None, true)?;
        let module = rt.load_module(&art.binary)?;
        let fn_clear_grid = module.get_function("mpm_clear_grid_kernel")?;
        let fn_p2g = module.get_function("mpm_p2g_kernel")?;
        let fn_grid_update = module.get_function("mpm_grid_update_kernel")?;
        let fn_g2p = module.get_function("mpm_g2p_kernel")?;
        let fn_g2p2g = module.get_function("mpm_g2p2g_kernel")?;
        let fn_p2g_sparse = module.get_function("mpm_p2g_sparse_kernel")?;
        let fn_g2p2g_sparse = module.get_function("mpm_g2p2g_sparse_kernel")?;
        let fn_grid_upd_sparse = module.get_function("mpm_grid_update_and_clear_prev_kernel")?;
        let fn_g2p_sparse = module.get_function("mpm_g2p_sparse_kernel")?;
        let fn_tall_wheel = module.get_function("mpm_tall_wheel_contact_kernel")?;
        let fn_strip = module.get_function("mpm_strip_capsule_contact_kernel")?;
        let stream = rt.create_stream()?;
        let ev_in = rt.create_event()?;
        let ev_out = rt.create_event()?;
        Ok(Self {
            rt,
            _module: module,
            _fn_clear_grid: fn_clear_grid,
            fn_p2g,
            fn_grid_update,
            fn_g2p,
            fn_g2p2g,
            fn_p2g_sparse,
            fn_g2p2g_sparse,
            fn_grid_upd_sparse,
            fn_g2p_sparse,
            fn_tall_wheel,
            fn_strip,
            stream,
            ev_in,
            ev_out,
            is_fp64,
            cached_key: None,
            cached_graph: None,
        })
    }

    pub fn invalidate_graph(&mut self) {
        self.cached_graph = None;
        self.cached_key = None;
    }

    unsafe fn memset_grid(
        &self,
        grid_m: u64,
        grid_v: u64,
        total_g: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let gm_u32 = real_u32_count(total_g, self.is_fp64);
        let gv_u32 = real_u32_count(total_g.saturating_mul(3), self.is_fp64);
        self.rt.memset_d32_async(grid_m, 0, gm_u32, stream)?;
        self.rt.memset_d32_async(grid_v, 0, gv_u32, stream)?;
        Ok(())
    }

    unsafe fn launch_p2g(
        &self,
        p: &FgMpmGpuStepParams,
        grid_m: u64,
        grid_v: u64,
        p_grid: [u32; 3],
        stream: *mut c_void,
    ) -> Result<(), String> {
        let is64 = self.is_fp64;
        let mut b = p.batch;
        let mut n = p.n_particles;
        let mut nx = p.nx;
        let mut ny = p.ny;
        let mut nz = p.nz;
        let mut ox = ScalarArg::from_f64(p.ox, is64);
        let mut oy = ScalarArg::from_f64(p.oy, is64);
        let mut oz = ScalarArg::from_f64(p.oz, is64);
        let mut dx = ScalarArg::from_f64(p.dx, is64);
        let mut inv_dx = ScalarArg::from_f64(p.inv_dx, is64);
        let mut dt_sub = ScalarArg::from_f64(p.dt_sub, is64);
        let mut p_mass = ScalarArg::from_f64(p.p_mass, is64);
        let mut p_vol0 = ScalarArg::from_f64(p.p_vol0, is64);
        let mut mu = ScalarArg::from_f64(p.mu, is64);
        let mut lam = ScalarArg::from_f64(p.lam, is64);
        let mut alpha = ScalarArg::from_f64(p.alpha_dp, is64);
        let mut coh = ScalarArg::from_f64(p.cohesion, is64);
        let mut xp = p.x;
        let mut vp = p.v;
        let mut cp = p.c_mat;
        let mut fp = p.f_mat;
        let mut vcp = p.vc;
        let mut gm = grid_m;
        let mut gv = grid_v;
        let mut diag = p.diag_counters;

        let mut args: [*mut c_void; 25] = [
            (&mut b as *mut i32).cast(),
            (&mut n as *mut i32).cast(),
            (&mut nx as *mut i32).cast(),
            (&mut ny as *mut i32).cast(),
            (&mut nz as *mut i32).cast(),
            ox.as_mut_ptr(),
            oy.as_mut_ptr(),
            oz.as_mut_ptr(),
            dx.as_mut_ptr(),
            inv_dx.as_mut_ptr(),
            dt_sub.as_mut_ptr(),
            p_mass.as_mut_ptr(),
            p_vol0.as_mut_ptr(),
            mu.as_mut_ptr(),
            lam.as_mut_ptr(),
            alpha.as_mut_ptr(),
            coh.as_mut_ptr(),
            (&mut xp as *mut u64).cast(),
            (&mut vp as *mut u64).cast(),
            (&mut cp as *mut u64).cast(),
            (&mut fp as *mut u64).cast(),
            (&mut vcp as *mut u64).cast(),
            (&mut gm as *mut u64).cast(),
            (&mut gv as *mut u64).cast(),
            (&mut diag as *mut u64).cast(),
        ];
        self.rt
            .launch_kernel(self.fn_p2g, p_grid, [BLOCK_THREADS, 1, 1], 0, stream, &mut args)
    }

    unsafe fn launch_grid_update(
        &self,
        p: &FgMpmGpuStepParams,
        grid_m: u64,
        grid_v: u64,
        g_grid: [u32; 3],
        stream: *mut c_void,
    ) -> Result<(), String> {
        let is64 = self.is_fp64;
        let mut b = p.batch;
        let mut nx = p.nx;
        let mut ny = p.ny;
        let mut nz = p.nz;
        let mut ox = ScalarArg::from_f64(p.ox, is64);
        let mut oy = ScalarArg::from_f64(p.oy, is64);
        let mut oz = ScalarArg::from_f64(p.oz, is64);
        let mut dx = ScalarArg::from_f64(p.dx, is64);
        let mut dt_sub = ScalarArg::from_f64(p.dt_sub, is64);
        let mut dt_w = ScalarArg::from_f64(p.dt_wrench, is64);
        let mut p_mass = ScalarArg::from_f64(p.p_mass, is64);
        let mut gx = ScalarArg::from_f64(p.gx, is64);
        let mut gy = ScalarArg::from_f64(p.gy, is64);
        let mut gz = ScalarArg::from_f64(p.gz, is64);
        let mut damp = ScalarArg::from_f64(p.grid_damp, is64);
        let mut smu = ScalarArg::from_f64(p.sdf_mu, is64);
        let mut smarg = ScalarArg::from_f64(p.sdf_margin, is64);
        let mut walls = p.enable_domain_walls;
        let mut n_b = p.n_b;
        let mut n_c = p.n_c;
        let mut n_box = p.n_box;
        let mut bmu = ScalarArg::from_f64(p.body_mu, is64);
        let mut brest = ScalarArg::from_f64(p.body_restitution, is64);
        let mut bk = ScalarArg::from_f64(p.body_k, is64);
        let mut bc = ScalarArg::from_f64(p.body_c, is64);
        let mut sdf = p.sdf_buf;
        let mut bx = p.body_x;
        let mut bv = p.body_v;
        let mut br = p.body_r;
        let mut bm = p.body_m;
        let mut ca = p.cap_a;
        let mut cb = p.cap_b;
        let mut cr = p.cap_r;
        let mut co = p.cap_owner;
        let mut bp = p.box_p;
        let mut bq = p.box_q;
        let mut bh = p.box_h;
        let mut bo = p.box_owner;
        let mut has_aniso = p.has_aniso;
        let mut ba = p.box_aniso_mu;
        let mut gm = grid_m;
        let mut gv = grid_v;
        let mut bw = p.body_wrench;

        let mut args: [*mut c_void; 43] = [
            (&mut b as *mut i32).cast(),
            (&mut nx as *mut i32).cast(),
            (&mut ny as *mut i32).cast(),
            (&mut nz as *mut i32).cast(),
            ox.as_mut_ptr(),
            oy.as_mut_ptr(),
            oz.as_mut_ptr(),
            dx.as_mut_ptr(),
            dt_sub.as_mut_ptr(),
            dt_w.as_mut_ptr(),
            p_mass.as_mut_ptr(),
            gx.as_mut_ptr(),
            gy.as_mut_ptr(),
            gz.as_mut_ptr(),
            damp.as_mut_ptr(),
            smu.as_mut_ptr(),
            smarg.as_mut_ptr(),
            (&mut walls as *mut i32).cast(),
            (&mut n_b as *mut i32).cast(),
            (&mut n_c as *mut i32).cast(),
            (&mut n_box as *mut i32).cast(),
            bmu.as_mut_ptr(),
            brest.as_mut_ptr(),
            bk.as_mut_ptr(),
            bc.as_mut_ptr(),
            (&mut sdf as *mut u64).cast(),
            (&mut bx as *mut u64).cast(),
            (&mut bv as *mut u64).cast(),
            (&mut br as *mut u64).cast(),
            (&mut bm as *mut u64).cast(),
            (&mut ca as *mut u64).cast(),
            (&mut cb as *mut u64).cast(),
            (&mut cr as *mut u64).cast(),
            (&mut co as *mut u64).cast(),
            (&mut bp as *mut u64).cast(),
            (&mut bq as *mut u64).cast(),
            (&mut bh as *mut u64).cast(),
            (&mut bo as *mut u64).cast(),
            (&mut has_aniso as *mut i32).cast(),
            (&mut ba as *mut u64).cast(),
            (&mut gm as *mut u64).cast(),
            (&mut gv as *mut u64).cast(),
            (&mut bw as *mut u64).cast(),
        ];
        self.rt.launch_kernel(
            self.fn_grid_update,
            g_grid,
            [BLOCK_THREADS, 1, 1],
            0,
            stream,
            &mut args,
        )
    }

    unsafe fn launch_g2p(
        &self,
        p: &FgMpmGpuStepParams,
        grid_v: u64,
        p_grid: [u32; 3],
        stream: *mut c_void,
    ) -> Result<(), String> {
        let is64 = self.is_fp64;
        let mut b = p.batch;
        let mut n = p.n_particles;
        let mut nx = p.nx;
        let mut ny = p.ny;
        let mut nz = p.nz;
        let mut ox = ScalarArg::from_f64(p.ox, is64);
        let mut oy = ScalarArg::from_f64(p.oy, is64);
        let mut oz = ScalarArg::from_f64(p.oz, is64);
        let mut dx = ScalarArg::from_f64(p.dx, is64);
        let mut inv_dx = ScalarArg::from_f64(p.inv_dx, is64);
        let mut dt_sub = ScalarArg::from_f64(p.dt_sub, is64);
        let mut gv = grid_v;
        let mut xp = p.x;
        let mut vp = p.v;
        let mut cp = p.c_mat;

        let mut args: [*mut c_void; 15] = [
            (&mut b as *mut i32).cast(),
            (&mut n as *mut i32).cast(),
            (&mut nx as *mut i32).cast(),
            (&mut ny as *mut i32).cast(),
            (&mut nz as *mut i32).cast(),
            ox.as_mut_ptr(),
            oy.as_mut_ptr(),
            oz.as_mut_ptr(),
            dx.as_mut_ptr(),
            inv_dx.as_mut_ptr(),
            dt_sub.as_mut_ptr(),
            (&mut gv as *mut u64).cast(),
            (&mut xp as *mut u64).cast(),
            (&mut vp as *mut u64).cast(),
            (&mut cp as *mut u64).cast(),
        ];
        self.rt
            .launch_kernel(self.fn_g2p, p_grid, [BLOCK_THREADS, 1, 1], 0, stream, &mut args)
    }

    unsafe fn launch_g2p2g(
        &self,
        p: &FgMpmGpuStepParams,
        grid_v_src: u64,
        grid_m_dst: u64,
        grid_v_dst: u64,
        p_grid: [u32; 3],
        stream: *mut c_void,
    ) -> Result<(), String> {
        let is64 = self.is_fp64;
        let mut b = p.batch;
        let mut n = p.n_particles;
        let mut nx = p.nx;
        let mut ny = p.ny;
        let mut nz = p.nz;
        let mut ox = ScalarArg::from_f64(p.ox, is64);
        let mut oy = ScalarArg::from_f64(p.oy, is64);
        let mut oz = ScalarArg::from_f64(p.oz, is64);
        let mut dx = ScalarArg::from_f64(p.dx, is64);
        let mut inv_dx = ScalarArg::from_f64(p.inv_dx, is64);
        let mut dt_sub = ScalarArg::from_f64(p.dt_sub, is64);
        let mut p_mass = ScalarArg::from_f64(p.p_mass, is64);
        let mut p_vol0 = ScalarArg::from_f64(p.p_vol0, is64);
        let mut mu = ScalarArg::from_f64(p.mu, is64);
        let mut lam = ScalarArg::from_f64(p.lam, is64);
        let mut alpha = ScalarArg::from_f64(p.alpha_dp, is64);
        let mut coh = ScalarArg::from_f64(p.cohesion, is64);
        let mut gv_src = grid_v_src;
        let mut xp = p.x;
        let mut fp = p.f_mat;
        let mut vcp = p.vc;
        let mut gm_dst = grid_m_dst;
        let mut gv_dst = grid_v_dst;
        let mut diag = p.diag_counters;

        let mut args: [*mut c_void; 24] = [
            (&mut b as *mut i32).cast(),
            (&mut n as *mut i32).cast(),
            (&mut nx as *mut i32).cast(),
            (&mut ny as *mut i32).cast(),
            (&mut nz as *mut i32).cast(),
            ox.as_mut_ptr(),
            oy.as_mut_ptr(),
            oz.as_mut_ptr(),
            dx.as_mut_ptr(),
            inv_dx.as_mut_ptr(),
            dt_sub.as_mut_ptr(),
            p_mass.as_mut_ptr(),
            p_vol0.as_mut_ptr(),
            mu.as_mut_ptr(),
            lam.as_mut_ptr(),
            alpha.as_mut_ptr(),
            coh.as_mut_ptr(),
            (&mut gv_src as *mut u64).cast(),
            (&mut xp as *mut u64).cast(),
            (&mut fp as *mut u64).cast(),
            (&mut vcp as *mut u64).cast(),
            (&mut gm_dst as *mut u64).cast(),
            (&mut gv_dst as *mut u64).cast(),
            (&mut diag as *mut u64).cast(),
        ];
        self.rt
            .launch_kernel(self.fn_g2p2g, p_grid, [BLOCK_THREADS, 1, 1], 0, stream, &mut args)
    }

    unsafe fn launch_tall_wheel(
        &self,
        p: &FgMpmGpuStepParams,
        p_grid: [u32; 3],
        stream: *mut c_void,
    ) -> Result<(), String> {
        let is64 = self.is_fp64;
        let mut b = p.batch;
        let mut n = p.n_particles;
        let mut nx = p.nx;
        let mut ny = p.ny;
        let mut nz = p.nz;
        let mut ox = ScalarArg::from_f64(p.ox, is64);
        let mut oy = ScalarArg::from_f64(p.oy, is64);
        let mut oz = ScalarArg::from_f64(p.oz, is64);
        let mut dx = ScalarArg::from_f64(p.dx, is64);
        let mut dt_sub = ScalarArg::from_f64(p.dt_sub, is64);
        let mut dt_w = ScalarArg::from_f64(p.dt_wrench, is64);
        let mut p_mass = ScalarArg::from_f64(p.p_mass, is64);
        let mut n_b = p.n_b;
        let mut n_box = p.n_box;
        let mut bmu = ScalarArg::from_f64(p.body_mu, is64);
        let mut brest = ScalarArg::from_f64(p.body_restitution, is64);
        let mut bk = ScalarArg::from_f64(p.body_k, is64);
        let mut bc = ScalarArg::from_f64(p.body_c, is64);
        let mut bx = p.body_x;
        let mut bv = p.body_v;
        let mut bm = p.body_m;
        let mut bp = p.box_p;
        let mut bq = p.box_q;
        let mut bh = p.box_h;
        let mut bo = p.box_owner;
        let mut ba = p.box_aniso_mu;
        let mut bab = p.box_aabb;
        let mut xp = p.x;
        let mut vp = p.v;
        let mut bw = p.body_wrench;
        let mut diag = p.diag_counters;

        let mut args: [*mut c_void; 31] = [
            (&mut b as *mut i32).cast(),
            (&mut n as *mut i32).cast(),
            (&mut nx as *mut i32).cast(),
            (&mut ny as *mut i32).cast(),
            (&mut nz as *mut i32).cast(),
            ox.as_mut_ptr(),
            oy.as_mut_ptr(),
            oz.as_mut_ptr(),
            dx.as_mut_ptr(),
            dt_sub.as_mut_ptr(),
            dt_w.as_mut_ptr(),
            p_mass.as_mut_ptr(),
            (&mut n_b as *mut i32).cast(),
            (&mut n_box as *mut i32).cast(),
            bmu.as_mut_ptr(),
            brest.as_mut_ptr(),
            bk.as_mut_ptr(),
            bc.as_mut_ptr(),
            (&mut bx as *mut u64).cast(),
            (&mut bv as *mut u64).cast(),
            (&mut bm as *mut u64).cast(),
            (&mut bp as *mut u64).cast(),
            (&mut bq as *mut u64).cast(),
            (&mut bh as *mut u64).cast(),
            (&mut bo as *mut u64).cast(),
            (&mut ba as *mut u64).cast(),
            (&mut bab as *mut u64).cast(),
            (&mut xp as *mut u64).cast(),
            (&mut vp as *mut u64).cast(),
            (&mut bw as *mut u64).cast(),
            (&mut diag as *mut u64).cast(),
        ];
        self.rt.launch_kernel(
            self.fn_tall_wheel,
            p_grid,
            [BLOCK_THREADS, 1, 1],
            0,
            stream,
            &mut args,
        )
    }

    unsafe fn launch_strip(
        &self,
        p: &FgMpmGpuStepParams,
        p_grid: [u32; 3],
        stream: *mut c_void,
    ) -> Result<(), String> {
        let is64 = self.is_fp64;
        let mut b = p.batch;
        let mut n = p.n_particles;
        let mut dx = ScalarArg::from_f64(p.dx, is64);
        let mut dt_sub = ScalarArg::from_f64(p.dt_sub, is64);
        let mut dt_w = ScalarArg::from_f64(p.dt_wrench, is64);
        let mut p_mass = ScalarArg::from_f64(p.p_mass, is64);
        let mut n_b = p.n_b;
        let mut n_sc = p.n_sc;
        let mut smu = ScalarArg::from_f64(p.strip_mu, is64);
        let mut bx = p.body_x;
        let mut bv = p.body_v;
        let mut bm = p.body_m;
        let mut sca = p.sc_a;
        let mut scb = p.sc_b;
        let mut scr = p.sc_r;
        let mut scoa = p.sc_oa;
        let mut scob = p.sc_ob;
        let mut scu0 = p.sc_u0;
        let mut scu1 = p.sc_u1;
        let mut stab = p.strip_aabb;
        let mut xp = p.x;
        let mut vp = p.v;
        let mut bw = p.body_wrench;
        let mut diag = p.diag_counters;

        let mut args: [*mut c_void; 24] = [
            (&mut b as *mut i32).cast(),
            (&mut n as *mut i32).cast(),
            dx.as_mut_ptr(),
            dt_sub.as_mut_ptr(),
            dt_w.as_mut_ptr(),
            p_mass.as_mut_ptr(),
            (&mut n_b as *mut i32).cast(),
            (&mut n_sc as *mut i32).cast(),
            smu.as_mut_ptr(),
            (&mut bx as *mut u64).cast(),
            (&mut bv as *mut u64).cast(),
            (&mut bm as *mut u64).cast(),
            (&mut sca as *mut u64).cast(),
            (&mut scb as *mut u64).cast(),
            (&mut scr as *mut u64).cast(),
            (&mut scoa as *mut u64).cast(),
            (&mut scob as *mut u64).cast(),
            (&mut scu0 as *mut u64).cast(),
            (&mut scu1 as *mut u64).cast(),
            (&mut stab as *mut u64).cast(),
            (&mut xp as *mut u64).cast(),
            (&mut vp as *mut u64).cast(),
            (&mut bw as *mut u64).cast(),
            (&mut diag as *mut u64).cast(),
        ];
        self.rt
            .launch_kernel(self.fn_strip, p_grid, [BLOCK_THREADS, 1, 1], 0, stream, &mut args)
    }

    unsafe fn launch_p2g_sparse(
        &self,
        p: &FgMpmGpuStepParams,
        grid_mv_dst: u64,
        active_cells_dst: u64,
        active_count_dst: u64,
        p_grid_128: [u32; 3],
        stream: *mut c_void,
    ) -> Result<(), String> {
        let is64 = self.is_fp64;
        let mut b = p.batch;
        let mut n = p.n_particles;
        let mut nx = p.nx;
        let mut ny = p.ny;
        let mut nz = p.nz;
        let mut ox = ScalarArg::from_f64(p.ox, is64);
        let mut oy = ScalarArg::from_f64(p.oy, is64);
        let mut oz = ScalarArg::from_f64(p.oz, is64);
        let mut dx = ScalarArg::from_f64(p.dx, is64);
        let mut inv_dx = ScalarArg::from_f64(p.inv_dx, is64);
        let mut dt_sub = ScalarArg::from_f64(p.dt_sub, is64);
        let mut p_mass = ScalarArg::from_f64(p.p_mass, is64);
        let mut p_vol0 = ScalarArg::from_f64(p.p_vol0, is64);
        let mut mu = ScalarArg::from_f64(p.mu, is64);
        let mut lam = ScalarArg::from_f64(p.lam, is64);
        let mut alpha = ScalarArg::from_f64(p.alpha_dp, is64);
        let mut coh = ScalarArg::from_f64(p.cohesion, is64);
        let mut xp = p.x;
        let mut vp = p.v;
        let mut cp = p.c_mat;
        let mut fp = p.f_mat;
        let mut vcp = p.vc;
        let mut gmv = grid_mv_dst;
        let mut ac = active_cells_dst;
        let mut cnt = active_count_dst;
        let mut diag = p.diag_counters;

        let mut args: [*mut c_void; 26] = [
            (&mut b as *mut i32).cast(),
            (&mut n as *mut i32).cast(),
            (&mut nx as *mut i32).cast(),
            (&mut ny as *mut i32).cast(),
            (&mut nz as *mut i32).cast(),
            ox.as_mut_ptr(),
            oy.as_mut_ptr(),
            oz.as_mut_ptr(),
            dx.as_mut_ptr(),
            inv_dx.as_mut_ptr(),
            dt_sub.as_mut_ptr(),
            p_mass.as_mut_ptr(),
            p_vol0.as_mut_ptr(),
            mu.as_mut_ptr(),
            lam.as_mut_ptr(),
            alpha.as_mut_ptr(),
            coh.as_mut_ptr(),
            (&mut xp as *mut u64).cast(),
            (&mut vp as *mut u64).cast(),
            (&mut cp as *mut u64).cast(),
            (&mut fp as *mut u64).cast(),
            (&mut vcp as *mut u64).cast(),
            (&mut gmv as *mut u64).cast(),
            (&mut ac as *mut u64).cast(),
            (&mut cnt as *mut u64).cast(),
            (&mut diag as *mut u64).cast(),
        ];
        self.rt
            .launch_kernel(self.fn_p2g_sparse, p_grid_128, [128, 1, 1], 0, stream, &mut args)
    }

    unsafe fn launch_g2p2g_sparse(
        &self,
        p: &FgMpmGpuStepParams,
        grid_mv_src: u64,
        grid_mv_dst: u64,
        active_cells_dst: u64,
        active_count_dst: u64,
        p_grid_128: [u32; 3],
        stream: *mut c_void,
    ) -> Result<(), String> {
        let is64 = self.is_fp64;
        let mut b = p.batch;
        let mut n = p.n_particles;
        let mut nx = p.nx;
        let mut ny = p.ny;
        let mut nz = p.nz;
        let mut ox = ScalarArg::from_f64(p.ox, is64);
        let mut oy = ScalarArg::from_f64(p.oy, is64);
        let mut oz = ScalarArg::from_f64(p.oz, is64);
        let mut dx = ScalarArg::from_f64(p.dx, is64);
        let mut inv_dx = ScalarArg::from_f64(p.inv_dx, is64);
        let mut dt_sub = ScalarArg::from_f64(p.dt_sub, is64);
        let mut p_mass = ScalarArg::from_f64(p.p_mass, is64);
        let mut p_vol0 = ScalarArg::from_f64(p.p_vol0, is64);
        let mut mu = ScalarArg::from_f64(p.mu, is64);
        let mut lam = ScalarArg::from_f64(p.lam, is64);
        let mut alpha = ScalarArg::from_f64(p.alpha_dp, is64);
        let mut coh = ScalarArg::from_f64(p.cohesion, is64);
        let mut gsrc = grid_mv_src;
        let mut xp = p.x;
        let mut fp = p.f_mat;
        let mut vcp = p.vc;
        let mut gdst = grid_mv_dst;
        let mut ac = active_cells_dst;
        let mut cnt = active_count_dst;
        let mut diag = p.diag_counters;

        let mut args: [*mut c_void; 25] = [
            (&mut b as *mut i32).cast(),
            (&mut n as *mut i32).cast(),
            (&mut nx as *mut i32).cast(),
            (&mut ny as *mut i32).cast(),
            (&mut nz as *mut i32).cast(),
            ox.as_mut_ptr(),
            oy.as_mut_ptr(),
            oz.as_mut_ptr(),
            dx.as_mut_ptr(),
            inv_dx.as_mut_ptr(),
            dt_sub.as_mut_ptr(),
            p_mass.as_mut_ptr(),
            p_vol0.as_mut_ptr(),
            mu.as_mut_ptr(),
            lam.as_mut_ptr(),
            alpha.as_mut_ptr(),
            coh.as_mut_ptr(),
            (&mut gsrc as *mut u64).cast(),
            (&mut xp as *mut u64).cast(),
            (&mut fp as *mut u64).cast(),
            (&mut vcp as *mut u64).cast(),
            (&mut gdst as *mut u64).cast(),
            (&mut ac as *mut u64).cast(),
            (&mut cnt as *mut u64).cast(),
            (&mut diag as *mut u64).cast(),
        ];
        self.rt
            .launch_kernel(self.fn_g2p2g_sparse, p_grid_128, [128, 1, 1], 0, stream, &mut args)
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn launch_grid_upd_sparse(
        &self,
        p: &FgMpmGpuStepParams,
        grid_mv_prev: u64,
        active_cells_prev: u64,
        active_count_prev: u64,
        grid_mv_dst: u64,
        active_cells_dst: u64,
        active_count_dst: u64,
        g_sparse: [u32; 3],
        stream: *mut c_void,
    ) -> Result<(), String> {
        let is64 = self.is_fp64;
        let mut b = p.batch;
        let mut nx = p.nx;
        let mut ny = p.ny;
        let mut nz = p.nz;
        let mut ox = ScalarArg::from_f64(p.ox, is64);
        let mut oy = ScalarArg::from_f64(p.oy, is64);
        let mut oz = ScalarArg::from_f64(p.oz, is64);
        let mut dx = ScalarArg::from_f64(p.dx, is64);
        let mut dt_sub = ScalarArg::from_f64(p.dt_sub, is64);
        let mut dt_w = ScalarArg::from_f64(p.dt_wrench, is64);
        let mut p_mass = ScalarArg::from_f64(p.p_mass, is64);
        let mut gx = ScalarArg::from_f64(p.gx, is64);
        let mut gy = ScalarArg::from_f64(p.gy, is64);
        let mut gz = ScalarArg::from_f64(p.gz, is64);
        let mut damp = ScalarArg::from_f64(p.grid_damp, is64);
        let mut smu = ScalarArg::from_f64(p.sdf_mu, is64);
        let mut smarg = ScalarArg::from_f64(p.sdf_margin, is64);
        let mut walls = p.enable_domain_walls;
        let mut n_b = p.n_b;
        let mut n_c = p.n_c;
        let mut n_box = p.n_box;
        let mut bmu = ScalarArg::from_f64(p.body_mu, is64);
        let mut brest = ScalarArg::from_f64(p.body_restitution, is64);
        let mut bk = ScalarArg::from_f64(p.body_k, is64);
        let mut bc = ScalarArg::from_f64(p.body_c, is64);
        let mut sdf = p.sdf_buf;
        let mut bx = p.body_x;
        let mut bv = p.body_v;
        let mut br = p.body_r;
        let mut bm = p.body_m;
        let mut ca = p.cap_a;
        let mut cb = p.cap_b;
        let mut cr = p.cap_r;
        let mut co = p.cap_owner;
        let mut bp = p.box_p;
        let mut bq = p.box_q;
        let mut bh = p.box_h;
        let mut bo = p.box_owner;
        let mut has_aniso = p.has_aniso;
        let mut ba = p.box_aniso_mu;
        let mut gprev = grid_mv_prev;
        let mut acprev = active_cells_prev;
        let mut cntprev = active_count_prev;
        let mut gdst = grid_mv_dst;
        let mut acdst = active_cells_dst;
        let mut cntdst = active_count_dst;
        let mut bw = p.body_wrench;

        let mut args: [*mut c_void; 47] = [
            (&mut b as *mut i32).cast(),
            (&mut nx as *mut i32).cast(),
            (&mut ny as *mut i32).cast(),
            (&mut nz as *mut i32).cast(),
            ox.as_mut_ptr(),
            oy.as_mut_ptr(),
            oz.as_mut_ptr(),
            dx.as_mut_ptr(),
            dt_sub.as_mut_ptr(),
            dt_w.as_mut_ptr(),
            p_mass.as_mut_ptr(),
            gx.as_mut_ptr(),
            gy.as_mut_ptr(),
            gz.as_mut_ptr(),
            damp.as_mut_ptr(),
            smu.as_mut_ptr(),
            smarg.as_mut_ptr(),
            (&mut walls as *mut i32).cast(),
            (&mut n_b as *mut i32).cast(),
            (&mut n_c as *mut i32).cast(),
            (&mut n_box as *mut i32).cast(),
            bmu.as_mut_ptr(),
            brest.as_mut_ptr(),
            bk.as_mut_ptr(),
            bc.as_mut_ptr(),
            (&mut sdf as *mut u64).cast(),
            (&mut bx as *mut u64).cast(),
            (&mut bv as *mut u64).cast(),
            (&mut br as *mut u64).cast(),
            (&mut bm as *mut u64).cast(),
            (&mut ca as *mut u64).cast(),
            (&mut cb as *mut u64).cast(),
            (&mut cr as *mut u64).cast(),
            (&mut co as *mut u64).cast(),
            (&mut bp as *mut u64).cast(),
            (&mut bq as *mut u64).cast(),
            (&mut bh as *mut u64).cast(),
            (&mut bo as *mut u64).cast(),
            (&mut has_aniso as *mut i32).cast(),
            (&mut ba as *mut u64).cast(),
            (&mut gprev as *mut u64).cast(),
            (&mut acprev as *mut u64).cast(),
            (&mut cntprev as *mut u64).cast(),
            (&mut gdst as *mut u64).cast(),
            (&mut acdst as *mut u64).cast(),
            (&mut cntdst as *mut u64).cast(),
            (&mut bw as *mut u64).cast(),
        ];
        self.rt.launch_kernel(
            self.fn_grid_upd_sparse,
            g_sparse,
            [BLOCK_THREADS, 1, 1],
            0,
            stream,
            &mut args,
        )
    }

    unsafe fn launch_g2p_sparse(
        &self,
        p: &FgMpmGpuStepParams,
        grid_mv_src: u64,
        p_grid: [u32; 3],
        stream: *mut c_void,
    ) -> Result<(), String> {
        let is64 = self.is_fp64;
        let mut b = p.batch;
        let mut n = p.n_particles;
        let mut nx = p.nx;
        let mut ny = p.ny;
        let mut nz = p.nz;
        let mut ox = ScalarArg::from_f64(p.ox, is64);
        let mut oy = ScalarArg::from_f64(p.oy, is64);
        let mut oz = ScalarArg::from_f64(p.oz, is64);
        let mut dx = ScalarArg::from_f64(p.dx, is64);
        let mut inv_dx = ScalarArg::from_f64(p.inv_dx, is64);
        let mut dt_sub = ScalarArg::from_f64(p.dt_sub, is64);
        let mut gv = grid_mv_src;
        let mut xp = p.x;
        let mut vp = p.v;
        let mut cp = p.c_mat;

        let mut args: [*mut c_void; 15] = [
            (&mut b as *mut i32).cast(),
            (&mut n as *mut i32).cast(),
            (&mut nx as *mut i32).cast(),
            (&mut ny as *mut i32).cast(),
            (&mut nz as *mut i32).cast(),
            ox.as_mut_ptr(),
            oy.as_mut_ptr(),
            oz.as_mut_ptr(),
            dx.as_mut_ptr(),
            inv_dx.as_mut_ptr(),
            dt_sub.as_mut_ptr(),
            (&mut gv as *mut u64).cast(),
            (&mut xp as *mut u64).cast(),
            (&mut vp as *mut u64).cast(),
            (&mut cp as *mut u64).cast(),
        ];
        self.rt
            .launch_kernel(self.fn_g2p_sparse, p_grid, [BLOCK_THREADS, 1, 1], 0, stream, &mut args)
    }

    pub unsafe fn step_many(
        &mut self,
        p: &FgMpmGpuStepParams,
        n_steps: usize,
        caller_stream: *mut c_void,
    ) -> Result<(), String> {
        let total_n = (p.batch as usize) * (p.n_particles as usize);
        let g = (p.nx as usize) * (p.ny as usize) * (p.nz as usize);
        let total_g = (p.batch as usize) * g;
        if n_steps == 0 || total_n == 0 || total_g == 0 {
            return Ok(());
        }
        let n_sub = p.n_sub.max(1);
        let p_grid = grid_1d(total_n);
        let g_grid = grid_1d(total_g);
        let p_grid_128 = [(total_n.max(1) as u32).div_ceil(128), 1, 1];
        let blocks_per_env = ((g as u32).div_ceil(BLOCK_THREADS)).clamp(1, 64);
        let g_sparse = [blocks_per_env, p.batch as u32, 1];

        let uncoupled = p.n_b == 0 && p.n_c == 0 && p.n_box == 0 && p.n_sc == 0;
        let use_sparse = p.use_sparse != 0
            && p.grid_mv_a != 0
            && p.active_cells_a != 0
            && p.active_count_a != 0;
        let use_sparse_pp = use_sparse
            && p.use_g2p2g != 0
            && n_sub >= 2
            && uncoupled
            && p.grid_mv_b != 0
            && p.active_cells_b != 0
            && p.active_count_b != 0;
        let use_ping_pong = !use_sparse
            && p.use_g2p2g != 0
            && n_sub >= 2
            && uncoupled
            && p.grid_m_b != 0
            && p.grid_v_b != 0;

        let wrench_elems = if p.body_wrench != 0 && p.n_b > 0 {
            real_u32_count((p.batch as usize) * (p.n_b as usize) * 6, self.is_fp64)
        } else {
            0
        };
        let key = MpmGraphKey::from_params(p);
        if self.cached_key != Some(key) || self.cached_graph.is_none() {
            let graph = self.rt.capture_graph(&self.stream, || {
                if use_sparse_pp {
                    // Substep 0: p2g_sparse(A) -> sparse update(A)
                    self.launch_p2g_sparse(
                        p,
                        p.grid_mv_a,
                        p.active_cells_a,
                        p.active_count_a,
                        p_grid_128,
                        self.stream.raw(),
                    )?;
                    self.launch_grid_upd_sparse(
                        p,
                        0,
                        0,
                        0,
                        p.grid_mv_a,
                        p.active_cells_a,
                        p.active_count_a,
                        g_sparse,
                        self.stream.raw(),
                    )?;

                    // Substeps 1..n_sub-1: g2p2g_sparse(src -> dst) -> update(dst) + clear(src) -> zero count(src)
                    let mut src_mv = p.grid_mv_a;
                    let mut src_ac = p.active_cells_a;
                    let mut src_cnt = p.active_count_a;
                    let mut dst_mv = p.grid_mv_b;
                    let mut dst_ac = p.active_cells_b;
                    let mut dst_cnt = p.active_count_b;
                    for _ in 1..n_sub {
                        self.launch_g2p2g_sparse(
                            p,
                            src_mv,
                            dst_mv,
                            dst_ac,
                            dst_cnt,
                            p_grid_128,
                            self.stream.raw(),
                        )?;
                        self.launch_grid_upd_sparse(
                            p,
                            src_mv,
                            src_ac,
                            src_cnt,
                            dst_mv,
                            dst_ac,
                            dst_cnt,
                            g_sparse,
                            self.stream.raw(),
                        )?;
                        self.rt.memset_d32_async(src_cnt, 0, p.batch as usize, self.stream.raw())?;
                        std::mem::swap(&mut src_mv, &mut dst_mv);
                        std::mem::swap(&mut src_ac, &mut dst_ac);
                        std::mem::swap(&mut src_cnt, &mut dst_cnt);
                    }
                    // Final G2P + sparse clear leaves both grid buffers zeroed for next frame
                    self.launch_g2p_sparse(p, src_mv, p_grid, self.stream.raw())?;
                    self.launch_grid_upd_sparse(
                        p,
                        src_mv,
                        src_ac,
                        src_cnt,
                        0,
                        0,
                        0,
                        g_sparse,
                        self.stream.raw(),
                    )?;
                    self.rt.memset_d32_async(src_cnt, 0, p.batch as usize, self.stream.raw())?;
                } else if use_sparse {
                    for _ in 0..n_sub {
                        self.launch_p2g_sparse(
                            p,
                            p.grid_mv_a,
                            p.active_cells_a,
                            p.active_count_a,
                            p_grid_128,
                            self.stream.raw(),
                        )?;
                        self.launch_grid_upd_sparse(
                            p,
                            0,
                            0,
                            0,
                            p.grid_mv_a,
                            p.active_cells_a,
                            p.active_count_a,
                            g_sparse,
                            self.stream.raw(),
                        )?;
                        self.launch_g2p_sparse(p, p.grid_mv_a, p_grid, self.stream.raw())?;
                        self.launch_grid_upd_sparse(
                            p,
                            p.grid_mv_a,
                            p.active_cells_a,
                            p.active_count_a,
                            0,
                            0,
                            0,
                            g_sparse,
                            self.stream.raw(),
                        )?;
                        self.rt.memset_d32_async(
                            p.active_count_a,
                            0,
                            p.batch as usize,
                            self.stream.raw(),
                        )?;
                        if p.has_aniso != 0
                            && p.n_box > 0
                            && p.box_p != 0
                            && p.box_q != 0
                            && p.box_h != 0
                        {
                            self.launch_tall_wheel(p, p_grid, self.stream.raw())?;
                        }
                        if p.n_sc > 0 && p.sc_a != 0 && p.sc_b != 0 {
                            self.launch_strip(p, p_grid, self.stream.raw())?;
                        }
                    }
                } else if use_ping_pong {
                    // Substep 0: memset(A) -> p2g(A) -> grid_update(A)
                    self.memset_grid(p.grid_m_a, p.grid_v_a, total_g, self.stream.raw())?;
                    self.launch_p2g(p, p.grid_m_a, p.grid_v_a, p_grid, self.stream.raw())?;
                    self.launch_grid_update(p, p.grid_m_a, p.grid_v_a, g_grid, self.stream.raw())?;

                    // Substeps 1..n_sub-1: fused ping-pong g2p2g(src -> dst) -> grid_update(dst)
                    let mut src_v = p.grid_v_a;
                    let mut dst_m = p.grid_m_b;
                    let mut dst_v = p.grid_v_b;
                    let mut src_m_alt = p.grid_m_a;
                    for _ in 1..n_sub {
                        self.memset_grid(dst_m, dst_v, total_g, self.stream.raw())?;
                        self.launch_g2p2g(p, src_v, dst_m, dst_v, p_grid, self.stream.raw())?;
                        self.launch_grid_update(p, dst_m, dst_v, g_grid, self.stream.raw())?;
                        std::mem::swap(&mut src_v, &mut dst_v);
                        std::mem::swap(&mut src_m_alt, &mut dst_m);
                    }
                    let _ = src_m_alt;
                    // Final G2P writes x, v, C to DRAM
                    self.launch_g2p(p, src_v, p_grid, self.stream.raw())?;
                } else {
                    for _ in 0..n_sub {
                        self.memset_grid(p.grid_m_a, p.grid_v_a, total_g, self.stream.raw())?;
                        self.launch_p2g(p, p.grid_m_a, p.grid_v_a, p_grid, self.stream.raw())?;
                        self.launch_grid_update(p, p.grid_m_a, p.grid_v_a, g_grid, self.stream.raw())?;
                        self.launch_g2p(p, p.grid_v_a, p_grid, self.stream.raw())?;
                        if p.has_aniso != 0
                            && p.n_box > 0
                            && p.box_p != 0
                            && p.box_q != 0
                            && p.box_h != 0
                        {
                            self.launch_tall_wheel(p, p_grid, self.stream.raw())?;
                        }
                        if p.n_sc > 0 && p.sc_a != 0 && p.sc_b != 0 {
                            self.launch_strip(p, p_grid, self.stream.raw())?;
                        }
                    }
                }
                Ok(())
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
        if wrench_elems > 0 {
            self.rt.memset_d32_async(p.body_wrench, 0, wrench_elems, self.stream.raw())?;
        }
        let graph = self.cached_graph.as_ref().unwrap();
        for _ in 0..n_steps {
            self.rt.launch_graph(graph, self.stream.raw())?;
        }
        handoff.finish()
    }
}
