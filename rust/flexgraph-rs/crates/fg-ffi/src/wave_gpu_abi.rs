//! Zero-Python C-ABI exports for FlexGraph Wave 8, 13A, and 16 GPU Execution Engines
//! (`fg_wavegpu_{ccd,terramech,vbd,cosserat}_*`).
//!
//! Uses `fg_wavegpu_*` symbol names and `FgWaveGpu*Handle` types so there is zero symbol or
//! type collision with `wave_abi.rs`'s existing `fg_gpu_*_{create,invalidate_graph,free}` probes.
//!
//! Mirrors `terrain_gpu_abi.rs`: callers pass raw device pointers (`CUdeviceptr` as `u64`,
//! `0` = null for optional buffers) inside `#[repr(C)]` parameter blocks plus a caller CUDA
//! stream pointer (`CUstream` as `*mut c_void`, `null` = legacy default stream).
//!
//! # Parameter Struct Layouts (64-bit / LP64 / LLP64, `align == 8`, zero hidden padding)
//! - [`FgTerramechGpuStepParams`]: `440` bytes (`16*i32` + `30*f64` + `17*u64`)
//! - [`FgVbdTetGpuStepParams`]: `304` bytes (`10*i32` + `15*f64` + `18*u64`)
//! - [`FgCosseratRodGpuStepParams`]: `304` bytes (`10*i32` + `18*f64` + `15*u64`)
//! - [`FgWaveCcdSpherePairParams`]: `104` bytes (`2*i32` + `2*f64` + `10*u64`)
//! - [`FgWaveCcdSpherePlaneParams`]: `104` bytes (`2*i32` + `5*f64` + `7*u64`)
//! - [`FgWaveCcdSphereBoxParams`]: `144` bytes (`4*i32` + `4*f64` + `12*u64`)
//! - [`FgWaveCcdCapsulePlaneParams`]: `120` bytes (`2*i32` + `5*f64` + `9*u64`)
//! - [`FgWaveCcdCapsuleSphereParams`]: `120` bytes (`2*i32` + `2*f64` + `12*u64`)
//! - [`FgWaveCcdCapsuleBoxParams`]: `160` bytes (`4*i32` + `4*f64` + `14*u64`)
//! - [`FgWaveCcdSphereMeshParams`]: `88` bytes (`2*i32` + `1*f64` + `9*u64`)
//! - [`FgWaveCcdSphereSdfParams`]: `88` bytes (`2*i32` + `2*f64` + `8*u64`)

use super::{ffi_catch, ffi_catch_ptr};
use fg_solver::{
    FgCosseratRodGpuStepParams, FgTerramechGpuStepParams, FgVbdTetGpuStepParams, RustCcdGpu,
    RustCosseratRodGpu, RustDeformableTerrainGpu, RustVbdTetGpu,
};
use std::ffi::{c_char, c_int, c_void, CStr};
use std::mem::{align_of, size_of};
use std::path::PathBuf;

// ============================================================================
// Opaque Engine Handles (distinct from wave_abi.rs)
// ============================================================================

pub struct FgWaveGpuCcdHandle {
    engine: RustCcdGpu,
}

pub struct FgWaveGpuTerramechHandle {
    engine: RustDeformableTerrainGpu,
}

pub struct FgWaveGpuVbdHandle {
    engine: RustVbdTetGpu,
}

pub struct FgWaveGpuCosseratHandle {
    engine: RustCosseratRodGpu,
}

// ============================================================================
// #[repr(C)] CCD Parameter Blocks
// ============================================================================

/// C-ABI parameter block for [`fg_wavegpu_ccd_solve_sphere_pair`] (`104` bytes, align `8`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct FgWaveCcdSpherePairParams {
    pub n: i32,
    pub _pad: i32,
    pub ra_scalar: f64,
    pub rb_scalar: f64,
    pub a0: u64,
    pub a1: u64,
    /// Optional per-pair radius buffer (`0` = use `ra_scalar`).
    pub ra_buf: u64,
    pub b0: u64,
    pub b1: u64,
    /// Optional per-pair radius buffer (`0` = use `rb_scalar`).
    pub rb_buf: u64,
    pub out_hit: u64,
    pub out_toi: u64,
    pub out_pt: u64,
    pub out_n: u64,
}

/// C-ABI parameter block for [`fg_wavegpu_ccd_solve_sphere_plane`] (`104` bytes, align `8`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct FgWaveCcdSpherePlaneParams {
    pub n: i32,
    pub _pad: i32,
    pub r_scalar: f64,
    pub plane_normal: [f64; 3],
    pub plane_offset: f64,
    pub a0: u64,
    pub a1: u64,
    /// Optional per-query radius buffer (`0` = use `r_scalar`).
    pub r_buf: u64,
    pub out_hit: u64,
    pub out_toi: u64,
    pub out_pt: u64,
    pub out_n: u64,
}

/// C-ABI parameter block for [`fg_wavegpu_ccd_solve_sphere_box`] (`144` bytes, align `8`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct FgWaveCcdSphereBoxParams {
    pub n: i32,
    pub max_steps: i32,
    /// `0` = quaternion layout `xyzw`, nonzero = `wxyz`.
    pub q_wxyz: i32,
    pub _pad: i32,
    pub r_scalar: f64,
    pub h_scalar: [f64; 3],
    pub s0: u64,
    pub s1: u64,
    /// Optional per-query radius buffer (`0` = use `r_scalar`).
    pub r_buf: u64,
    pub bx0: u64,
    pub bq0: u64,
    pub bx1: u64,
    pub bq1: u64,
    /// Optional per-query box half-extent buffer (`0` = use `h_scalar`).
    pub h_buf: u64,
    pub out_hit: u64,
    pub out_toi: u64,
    pub out_pt: u64,
    pub out_n: u64,
}

/// C-ABI parameter block for [`fg_wavegpu_ccd_solve_capsule_plane`] (`120` bytes, align `8`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct FgWaveCcdCapsulePlaneParams {
    pub n: i32,
    pub _pad: i32,
    pub r_scalar: f64,
    pub plane_normal: [f64; 3],
    pub plane_offset: f64,
    pub a0: u64,
    pub b0: u64,
    pub a1: u64,
    pub b1: u64,
    /// Optional per-query radius buffer (`0` = use `r_scalar`).
    pub r_buf: u64,
    pub out_hit: u64,
    pub out_toi: u64,
    pub out_pt: u64,
    pub out_n: u64,
}

/// C-ABI parameter block for [`fg_wavegpu_ccd_solve_capsule_sphere`] (`120` bytes, align `8`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct FgWaveCcdCapsuleSphereParams {
    pub n: i32,
    pub max_steps: i32,
    pub rcap_scalar: f64,
    pub rsph_scalar: f64,
    pub a0: u64,
    pub b0: u64,
    pub a1: u64,
    pub b1: u64,
    /// Optional per-query capsule radius buffer (`0` = use `rcap_scalar`).
    pub rcap_buf: u64,
    pub s0: u64,
    pub s1: u64,
    /// Optional per-query sphere radius buffer (`0` = use `rsph_scalar`).
    pub rsph_buf: u64,
    pub out_hit: u64,
    pub out_toi: u64,
    pub out_pt: u64,
    pub out_n: u64,
}

/// C-ABI parameter block for [`fg_wavegpu_ccd_solve_capsule_box`] (`160` bytes, align `8`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct FgWaveCcdCapsuleBoxParams {
    pub n: i32,
    pub max_steps: i32,
    /// `0` = quaternion layout `xyzw`, nonzero = `wxyz`.
    pub q_wxyz: i32,
    pub _pad: i32,
    pub r_scalar: f64,
    pub h_scalar: [f64; 3],
    pub a0: u64,
    pub b0: u64,
    pub a1: u64,
    pub b1: u64,
    /// Optional per-query capsule radius buffer (`0` = use `r_scalar`).
    pub r_buf: u64,
    pub bx0: u64,
    pub bq0: u64,
    pub bx1: u64,
    pub bq1: u64,
    /// Optional per-query box half-extent buffer (`0` = use `h_scalar`).
    pub h_buf: u64,
    pub out_hit: u64,
    pub out_toi: u64,
    pub out_pt: u64,
    pub out_n: u64,
}

/// C-ABI parameter block for [`fg_wavegpu_ccd_solve_sphere_mesh`] (`88` bytes, align `8`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct FgWaveCcdSphereMeshParams {
    pub n: i32,
    pub _pad: i32,
    pub r_scalar: f64,
    pub x0: u64,
    pub x1: u64,
    /// Optional per-query radius buffer (`0` = use `r_scalar`).
    pub r_buf: u64,
    pub bvh_nodes: u64,
    pub bvh_tris: u64,
    pub out_hit: u64,
    pub out_toi: u64,
    pub out_pt: u64,
    pub out_n: u64,
}

/// C-ABI parameter block for [`fg_wavegpu_ccd_solve_sphere_sdf`] (`88` bytes, align `8`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct FgWaveCcdSphereSdfParams {
    pub n: i32,
    pub max_steps: i32,
    pub step_scale: f64,
    pub r_scalar: f64,
    pub x0: u64,
    pub x1: u64,
    /// Optional per-query radius buffer (`0` = use `r_scalar`).
    pub r_buf: u64,
    /// Optional runtime-tagged SDF world buffer (`0` = empty world).
    pub sdf_buf: u64,
    pub out_hit: u64,
    pub out_toi: u64,
    pub out_pt: u64,
    pub out_n: u64,
}

// Compile-time ABI layout verification (exact sizes, 8-byte alignment, zero implicit padding).
const _: () = {
    assert!(size_of::<FgTerramechGpuStepParams>() == 440);
    assert!(align_of::<FgTerramechGpuStepParams>() == 8);
    assert!(size_of::<FgVbdTetGpuStepParams>() == 304);
    assert!(align_of::<FgVbdTetGpuStepParams>() == 8);
    assert!(size_of::<FgCosseratRodGpuStepParams>() == 304);
    assert!(align_of::<FgCosseratRodGpuStepParams>() == 8);

    assert!(size_of::<FgWaveCcdSpherePairParams>() == 104);
    assert!(align_of::<FgWaveCcdSpherePairParams>() == 8);
    assert!(size_of::<FgWaveCcdSpherePlaneParams>() == 104);
    assert!(align_of::<FgWaveCcdSpherePlaneParams>() == 8);
    assert!(size_of::<FgWaveCcdSphereBoxParams>() == 144);
    assert!(align_of::<FgWaveCcdSphereBoxParams>() == 8);
    assert!(size_of::<FgWaveCcdCapsulePlaneParams>() == 120);
    assert!(align_of::<FgWaveCcdCapsulePlaneParams>() == 8);
    assert!(size_of::<FgWaveCcdCapsuleSphereParams>() == 120);
    assert!(align_of::<FgWaveCcdCapsuleSphereParams>() == 8);
    assert!(size_of::<FgWaveCcdCapsuleBoxParams>() == 160);
    assert!(align_of::<FgWaveCcdCapsuleBoxParams>() == 8);
    assert!(size_of::<FgWaveCcdSphereMeshParams>() == 88);
    assert!(align_of::<FgWaveCcdSphereMeshParams>() == 8);
    assert!(size_of::<FgWaveCcdSphereSdfParams>() == 88);
    assert!(align_of::<FgWaveCcdSphereSdfParams>() == 8);
};

// ============================================================================
// Internal Helpers
// ============================================================================

unsafe fn opt_cstr<'a>(ptr: *const c_char) -> Result<Option<&'a str>, String> {
    if ptr.is_null() {
        return Ok(None);
    }
    CStr::from_ptr(ptr)
        .to_str()
        .map(Some)
        .map_err(|e| format!("invalid UTF-8 string argument: {e}"))
}

fn parse_search_dirs(raw: Option<&str>) -> Result<Vec<PathBuf>, String> {
    match raw {
        Some(s) if !s.trim().is_empty() => {
            let items: Vec<String> = serde_json::from_str(s)
                .map_err(|e| format!("invalid extra_search_dirs_json: {e}"))?;
            Ok(items.into_iter().map(PathBuf::from).collect())
        }
        _ => Ok(Vec::new()),
    }
}

// ============================================================================
// 1. Wave 8: CCD / TOI GPU C-ABI (`wave_ccd_toi.cu`)
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_ccd_create(
    is_fp64: u32,
    device_ordinal: c_int,
    extra_search_dirs_json: *const c_char,
) -> *mut FgWaveGpuCcdHandle {
    ffi_catch_ptr("fg_wavegpu_ccd_create", || {
        let dirs = parse_search_dirs(opt_cstr(extra_search_dirs_json)?)?;
        let engine = RustCcdGpu::new(is_fp64 != 0, device_ordinal, &dirs)?;
        Ok(Box::into_raw(Box::new(FgWaveGpuCcdHandle { engine })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_ccd_solve_sphere_pair(
    handle: *mut FgWaveGpuCcdHandle,
    params: *const FgWaveCcdSpherePairParams,
    torch_stream_ptr: *mut c_void,
) -> c_int {
    ffi_catch("fg_wavegpu_ccd_solve_sphere_pair", || {
        if handle.is_null() {
            return Err("fg_wavegpu_ccd_solve_sphere_pair: null handle".into());
        }
        if params.is_null() {
            return Err("fg_wavegpu_ccd_solve_sphere_pair: null params".into());
        }
        let p = &*params;
        (*handle).engine.launch_sphere_pair(
            p.n,
            p.a0,
            p.a1,
            p.ra_buf,
            p.ra_scalar,
            p.b0,
            p.b1,
            p.rb_buf,
            p.rb_scalar,
            p.out_hit,
            p.out_toi,
            p.out_pt,
            p.out_n,
            torch_stream_ptr,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_ccd_solve_sphere_plane(
    handle: *mut FgWaveGpuCcdHandle,
    params: *const FgWaveCcdSpherePlaneParams,
    torch_stream_ptr: *mut c_void,
) -> c_int {
    ffi_catch("fg_wavegpu_ccd_solve_sphere_plane", || {
        if handle.is_null() {
            return Err("fg_wavegpu_ccd_solve_sphere_plane: null handle".into());
        }
        if params.is_null() {
            return Err("fg_wavegpu_ccd_solve_sphere_plane: null params".into());
        }
        let p = &*params;
        (*handle).engine.launch_sphere_plane(
            p.n,
            p.a0,
            p.a1,
            p.r_buf,
            p.r_scalar,
            p.plane_normal,
            p.plane_offset,
            p.out_hit,
            p.out_toi,
            p.out_pt,
            p.out_n,
            torch_stream_ptr,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_ccd_solve_sphere_box(
    handle: *mut FgWaveGpuCcdHandle,
    params: *const FgWaveCcdSphereBoxParams,
    torch_stream_ptr: *mut c_void,
) -> c_int {
    ffi_catch("fg_wavegpu_ccd_solve_sphere_box", || {
        if handle.is_null() {
            return Err("fg_wavegpu_ccd_solve_sphere_box: null handle".into());
        }
        if params.is_null() {
            return Err("fg_wavegpu_ccd_solve_sphere_box: null params".into());
        }
        let p = &*params;
        (*handle).engine.launch_sphere_box(
            p.n,
            p.max_steps,
            p.q_wxyz,
            p.s0,
            p.s1,
            p.r_buf,
            p.r_scalar,
            p.bx0,
            p.bq0,
            p.bx1,
            p.bq1,
            p.h_buf,
            p.h_scalar,
            p.out_hit,
            p.out_toi,
            p.out_pt,
            p.out_n,
            torch_stream_ptr,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_ccd_solve_capsule_plane(
    handle: *mut FgWaveGpuCcdHandle,
    params: *const FgWaveCcdCapsulePlaneParams,
    torch_stream_ptr: *mut c_void,
) -> c_int {
    ffi_catch("fg_wavegpu_ccd_solve_capsule_plane", || {
        if handle.is_null() {
            return Err("fg_wavegpu_ccd_solve_capsule_plane: null handle".into());
        }
        if params.is_null() {
            return Err("fg_wavegpu_ccd_solve_capsule_plane: null params".into());
        }
        let p = &*params;
        (*handle).engine.launch_capsule_plane(
            p.n,
            p.a0,
            p.b0,
            p.a1,
            p.b1,
            p.r_buf,
            p.r_scalar,
            p.plane_normal,
            p.plane_offset,
            p.out_hit,
            p.out_toi,
            p.out_pt,
            p.out_n,
            torch_stream_ptr,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_ccd_solve_capsule_sphere(
    handle: *mut FgWaveGpuCcdHandle,
    params: *const FgWaveCcdCapsuleSphereParams,
    torch_stream_ptr: *mut c_void,
) -> c_int {
    ffi_catch("fg_wavegpu_ccd_solve_capsule_sphere", || {
        if handle.is_null() {
            return Err("fg_wavegpu_ccd_solve_capsule_sphere: null handle".into());
        }
        if params.is_null() {
            return Err("fg_wavegpu_ccd_solve_capsule_sphere: null params".into());
        }
        let p = &*params;
        (*handle).engine.launch_capsule_sphere(
            p.n,
            p.max_steps,
            p.a0,
            p.b0,
            p.a1,
            p.b1,
            p.rcap_buf,
            p.rcap_scalar,
            p.s0,
            p.s1,
            p.rsph_buf,
            p.rsph_scalar,
            p.out_hit,
            p.out_toi,
            p.out_pt,
            p.out_n,
            torch_stream_ptr,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_ccd_solve_capsule_box(
    handle: *mut FgWaveGpuCcdHandle,
    params: *const FgWaveCcdCapsuleBoxParams,
    torch_stream_ptr: *mut c_void,
) -> c_int {
    ffi_catch("fg_wavegpu_ccd_solve_capsule_box", || {
        if handle.is_null() {
            return Err("fg_wavegpu_ccd_solve_capsule_box: null handle".into());
        }
        if params.is_null() {
            return Err("fg_wavegpu_ccd_solve_capsule_box: null params".into());
        }
        let p = &*params;
        (*handle).engine.launch_capsule_box(
            p.n,
            p.max_steps,
            p.q_wxyz,
            p.a0,
            p.b0,
            p.a1,
            p.b1,
            p.r_buf,
            p.r_scalar,
            p.bx0,
            p.bq0,
            p.bx1,
            p.bq1,
            p.h_buf,
            p.h_scalar,
            p.out_hit,
            p.out_toi,
            p.out_pt,
            p.out_n,
            torch_stream_ptr,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_ccd_solve_sphere_mesh(
    handle: *mut FgWaveGpuCcdHandle,
    params: *const FgWaveCcdSphereMeshParams,
    torch_stream_ptr: *mut c_void,
) -> c_int {
    ffi_catch("fg_wavegpu_ccd_solve_sphere_mesh", || {
        if handle.is_null() {
            return Err("fg_wavegpu_ccd_solve_sphere_mesh: null handle".into());
        }
        if params.is_null() {
            return Err("fg_wavegpu_ccd_solve_sphere_mesh: null params".into());
        }
        let p = &*params;
        (*handle).engine.launch_sphere_mesh(
            p.n,
            p.x0,
            p.x1,
            p.r_buf,
            p.r_scalar,
            p.bvh_nodes,
            p.bvh_tris,
            p.out_hit,
            p.out_toi,
            p.out_pt,
            p.out_n,
            torch_stream_ptr,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_ccd_solve_sphere_sdf(
    handle: *mut FgWaveGpuCcdHandle,
    params: *const FgWaveCcdSphereSdfParams,
    torch_stream_ptr: *mut c_void,
) -> c_int {
    ffi_catch("fg_wavegpu_ccd_solve_sphere_sdf", || {
        if handle.is_null() {
            return Err("fg_wavegpu_ccd_solve_sphere_sdf: null handle".into());
        }
        if params.is_null() {
            return Err("fg_wavegpu_ccd_solve_sphere_sdf: null params".into());
        }
        let p = &*params;
        (*handle).engine.launch_sphere_sdf(
            p.n,
            p.max_steps,
            p.step_scale,
            p.x0,
            p.x1,
            p.r_buf,
            p.r_scalar,
            p.sdf_buf,
            p.out_hit,
            p.out_toi,
            p.out_pt,
            p.out_n,
            torch_stream_ptr,
        )
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_ccd_free(handle: *mut FgWaveGpuCcdHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

// ============================================================================
// 2. Wave 16: Deformable Terramechanics Heightfield GPU C-ABI
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_terramech_create(
    is_fp64: u32,
    device_ordinal: c_int,
    extra_search_dirs_json: *const c_char,
) -> *mut FgWaveGpuTerramechHandle {
    ffi_catch_ptr("fg_wavegpu_terramech_create", || {
        let dirs = parse_search_dirs(opt_cstr(extra_search_dirs_json)?)?;
        let engine = RustDeformableTerrainGpu::new(is_fp64 != 0, device_ordinal, &dirs)?;
        Ok(Box::into_raw(Box::new(FgWaveGpuTerramechHandle { engine })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_terramech_step_many(
    handle: *mut FgWaveGpuTerramechHandle,
    params: *const FgTerramechGpuStepParams,
    n_steps: usize,
    torch_stream_ptr: *mut c_void,
) -> c_int {
    ffi_catch("fg_wavegpu_terramech_step_many", || {
        if handle.is_null() {
            return Err("fg_wavegpu_terramech_step_many: null handle".into());
        }
        if params.is_null() {
            return Err("fg_wavegpu_terramech_step_many: null params".into());
        }
        (*handle)
            .engine
            .step_many(&*params, n_steps, torch_stream_ptr)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_terramech_relax_avalanche(
    handle: *mut FgWaveGpuTerramechHandle,
    params: *const FgTerramechGpuStepParams,
    n_iters: c_int,
    torch_stream_ptr: *mut c_void,
) -> c_int {
    ffi_catch("fg_wavegpu_terramech_relax_avalanche", || {
        if handle.is_null() {
            return Err("fg_wavegpu_terramech_relax_avalanche: null handle".into());
        }
        if params.is_null() {
            return Err("fg_wavegpu_terramech_relax_avalanche: null params".into());
        }
        (*handle)
            .engine
            .relax_avalanche(&*params, n_iters, torch_stream_ptr)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_terramech_invalidate_graph(
    handle: *mut FgWaveGpuTerramechHandle,
) -> c_int {
    ffi_catch("fg_wavegpu_terramech_invalidate_graph", || {
        if handle.is_null() {
            return Err("fg_wavegpu_terramech_invalidate_graph: null handle".into());
        }
        (*handle).engine.invalidate_graph();
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_terramech_free(handle: *mut FgWaveGpuTerramechHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

// ============================================================================
// 3. Wave 13A: Stable Neo-Hookean Tet FEM VBD GPU C-ABI
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_vbd_create(
    is_fp64: u32,
    device_ordinal: c_int,
    extra_search_dirs_json: *const c_char,
) -> *mut FgWaveGpuVbdHandle {
    ffi_catch_ptr("fg_wavegpu_vbd_create", || {
        let dirs = parse_search_dirs(opt_cstr(extra_search_dirs_json)?)?;
        let engine = RustVbdTetGpu::new(is_fp64 != 0, device_ordinal, &dirs)?;
        Ok(Box::into_raw(Box::new(FgWaveGpuVbdHandle { engine })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_vbd_step_many(
    handle: *mut FgWaveGpuVbdHandle,
    params: *const FgVbdTetGpuStepParams,
    n_steps: usize,
    torch_stream_ptr: *mut c_void,
) -> c_int {
    ffi_catch("fg_wavegpu_vbd_step_many", || {
        if handle.is_null() {
            return Err("fg_wavegpu_vbd_step_many: null handle".into());
        }
        if params.is_null() {
            return Err("fg_wavegpu_vbd_step_many: null params".into());
        }
        (*handle)
            .engine
            .step_many(&*params, n_steps, torch_stream_ptr)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_vbd_step_many_sdf_len(
    handle: *mut FgWaveGpuVbdHandle,
    params: *const FgVbdTetGpuStepParams,
    n_steps: usize,
    sdf_buf_len: usize,
    torch_stream_ptr: *mut c_void,
) -> c_int {
    ffi_catch("fg_wavegpu_vbd_step_many_sdf_len", || {
        if handle.is_null() {
            return Err("fg_wavegpu_vbd_step_many_sdf_len: null handle".into());
        }
        if params.is_null() {
            return Err("fg_wavegpu_vbd_step_many_sdf_len: null params".into());
        }
        (*handle)
            .engine
            .step_many_with_sdf_len(&*params, n_steps, sdf_buf_len, torch_stream_ptr)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_vbd_step_multi_kernel(
    handle: *mut FgWaveGpuVbdHandle,
    params: *const FgVbdTetGpuStepParams,
    color_starts_ptr: *const i32,
    color_counts_ptr: *const i32,
    n_colors_len: usize,
    x_k_scratch: u64,
    torch_stream_ptr: *mut c_void,
) -> c_int {
    ffi_catch("fg_wavegpu_vbd_step_multi_kernel", || {
        if handle.is_null() {
            return Err("fg_wavegpu_vbd_step_multi_kernel: null handle".into());
        }
        if params.is_null() {
            return Err("fg_wavegpu_vbd_step_multi_kernel: null params".into());
        }
        let ranges: Vec<(i32, i32)> = if n_colors_len == 0 {
            Vec::new()
        } else {
            if color_starts_ptr.is_null() || color_counts_ptr.is_null() {
                return Err(
                    "fg_wavegpu_vbd_step_multi_kernel: null color_starts/color_counts".into(),
                );
            }
            let starts = std::slice::from_raw_parts(color_starts_ptr, n_colors_len);
            let counts = std::slice::from_raw_parts(color_counts_ptr, n_colors_len);
            starts
                .iter()
                .copied()
                .zip(counts.iter().copied())
                .collect()
        };
        (*handle)
            .engine
            .step_multi_kernel(&*params, &ranges, x_k_scratch, torch_stream_ptr)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_vbd_mega_smem_bytes(
    handle: *const FgWaveGpuVbdHandle,
    params: *const FgVbdTetGpuStepParams,
    out_bytes: *mut usize,
) -> c_int {
    ffi_catch("fg_wavegpu_vbd_mega_smem_bytes", || {
        if handle.is_null() {
            return Err("fg_wavegpu_vbd_mega_smem_bytes: null handle".into());
        }
        if params.is_null() || out_bytes.is_null() {
            return Err("fg_wavegpu_vbd_mega_smem_bytes: null params or out_bytes".into());
        }
        *out_bytes = (*handle).engine.mega_shared_mem_bytes(&*params);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_vbd_invalidate_graph(
    handle: *mut FgWaveGpuVbdHandle,
) -> c_int {
    ffi_catch("fg_wavegpu_vbd_invalidate_graph", || {
        if handle.is_null() {
            return Err("fg_wavegpu_vbd_invalidate_graph: null handle".into());
        }
        (*handle).engine.invalidate_graph();
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_vbd_free(handle: *mut FgWaveGpuVbdHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

// ============================================================================
// 4. Wave 13A: Cosserat Elastic Rod XPBD GPU C-ABI
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_cosserat_create(
    is_fp64: u32,
    device_ordinal: c_int,
    extra_search_dirs_json: *const c_char,
) -> *mut FgWaveGpuCosseratHandle {
    ffi_catch_ptr("fg_wavegpu_cosserat_create", || {
        let dirs = parse_search_dirs(opt_cstr(extra_search_dirs_json)?)?;
        let engine = RustCosseratRodGpu::new(is_fp64 != 0, device_ordinal, &dirs)?;
        Ok(Box::into_raw(Box::new(FgWaveGpuCosseratHandle { engine })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_cosserat_step_many(
    handle: *mut FgWaveGpuCosseratHandle,
    params: *const FgCosseratRodGpuStepParams,
    n_steps: usize,
    torch_stream_ptr: *mut c_void,
) -> c_int {
    ffi_catch("fg_wavegpu_cosserat_step_many", || {
        if handle.is_null() {
            return Err("fg_wavegpu_cosserat_step_many: null handle".into());
        }
        if params.is_null() {
            return Err("fg_wavegpu_cosserat_step_many: null params".into());
        }
        (*handle)
            .engine
            .step_many(&*params, n_steps, torch_stream_ptr)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_cosserat_step_many_sdf_len(
    handle: *mut FgWaveGpuCosseratHandle,
    params: *const FgCosseratRodGpuStepParams,
    n_steps: usize,
    sdf_buf_len: usize,
    torch_stream_ptr: *mut c_void,
) -> c_int {
    ffi_catch("fg_wavegpu_cosserat_step_many_sdf_len", || {
        if handle.is_null() {
            return Err("fg_wavegpu_cosserat_step_many_sdf_len: null handle".into());
        }
        if params.is_null() {
            return Err("fg_wavegpu_cosserat_step_many_sdf_len: null params".into());
        }
        (*handle)
            .engine
            .step_many_with_sdf_len(&*params, n_steps, sdf_buf_len, torch_stream_ptr)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_cosserat_mega_smem_bytes(
    handle: *const FgWaveGpuCosseratHandle,
    params: *const FgCosseratRodGpuStepParams,
    out_bytes: *mut usize,
) -> c_int {
    ffi_catch("fg_wavegpu_cosserat_mega_smem_bytes", || {
        if handle.is_null() {
            return Err("fg_wavegpu_cosserat_mega_smem_bytes: null handle".into());
        }
        if params.is_null() || out_bytes.is_null() {
            return Err("fg_wavegpu_cosserat_mega_smem_bytes: null params or out_bytes".into());
        }
        *out_bytes = (*handle).engine.mega_shared_mem_bytes(&*params);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_cosserat_invalidate_graph(
    handle: *mut FgWaveGpuCosseratHandle,
) -> c_int {
    ffi_catch("fg_wavegpu_cosserat_invalidate_graph", || {
        if handle.is_null() {
            return Err("fg_wavegpu_cosserat_invalidate_graph: null handle".into());
        }
        (*handle).engine.invalidate_graph();
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_wavegpu_cosserat_free(handle: *mut FgWaveGpuCosseratHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

// ============================================================================
// Tests (ABI layout + null-safety + live GPU round-trip when CUDA available)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use fg_solver::NvrtcCudaRuntime;
    use std::ptr;

    #[test]
    fn test_wavegpu_abi_null_guards() {
        unsafe {
            assert_eq!(
                fg_wavegpu_ccd_solve_sphere_plane(ptr::null_mut(), ptr::null(), ptr::null_mut()),
                -2
            );
            assert_eq!(
                fg_wavegpu_ccd_solve_sphere_pair(ptr::null_mut(), ptr::null(), ptr::null_mut()),
                -2
            );
            assert_eq!(
                fg_wavegpu_terramech_step_many(ptr::null_mut(), ptr::null(), 1, ptr::null_mut()),
                -2
            );
            assert_eq!(fg_wavegpu_terramech_invalidate_graph(ptr::null_mut()), -2);
            assert_eq!(
                fg_wavegpu_vbd_step_many(ptr::null_mut(), ptr::null(), 1, ptr::null_mut()),
                -2
            );
            assert_eq!(fg_wavegpu_vbd_invalidate_graph(ptr::null_mut()), -2);
            assert_eq!(
                fg_wavegpu_cosserat_step_many(ptr::null_mut(), ptr::null(), 1, ptr::null_mut()),
                -2
            );
            assert_eq!(fg_wavegpu_cosserat_invalidate_graph(ptr::null_mut()), -2);

            fg_wavegpu_ccd_free(ptr::null_mut());
            fg_wavegpu_terramech_free(ptr::null_mut());
            fg_wavegpu_vbd_free(ptr::null_mut());
            fg_wavegpu_cosserat_free(ptr::null_mut());
        }
    }

    #[test]
    fn test_wavegpu_abi_ccd_sphere_plane_roundtrip() {
        let rt = match NvrtcCudaRuntime::init(0, &[]) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[wave_gpu_abi] skip GPU test: {e}");
                return;
            }
        };
        unsafe {
            let h = fg_wavegpu_ccd_create(1, 0, ptr::null());
            assert!(!h.is_null(), "fg_wavegpu_ccd_create failed");
            let a0 = rt.alloc_slice(&[0.0_f64, 0.0, 1.0]).unwrap();
            let a1 = rt.alloc_slice(&[0.0_f64, 0.0, -1.0]).unwrap();
            let out_hit = rt.alloc_zeros(1).unwrap();
            let out_toi = rt.alloc_zeros(8).unwrap();
            let out_pt = rt.alloc_zeros(24).unwrap();
            let out_n = rt.alloc_zeros(24).unwrap();
            let params = FgWaveCcdSpherePlaneParams {
                n: 1,
                _pad: 0,
                r_scalar: 0.2,
                plane_normal: [0.0, 0.0, 1.0],
                plane_offset: 0.0,
                a0: a0.device_ptr(),
                a1: a1.device_ptr(),
                r_buf: 0,
                out_hit: out_hit.device_ptr(),
                out_toi: out_toi.device_ptr(),
                out_pt: out_pt.device_ptr(),
                out_n: out_n.device_ptr(),
            };
            let rc = fg_wavegpu_ccd_solve_sphere_plane(h, &params, ptr::null_mut());
            assert_eq!(rc, 0);
            rt.synchronize().unwrap();
            let mut hit = [0u8; 1];
            let mut toi = [0.0_f64; 1];
            out_hit.copy_to_host(&mut hit).unwrap();
            out_toi.copy_to_host(&mut toi).unwrap();
            assert_eq!(hit[0], 1);
            assert!((toi[0] - 0.4).abs() < 1.0e-12);
            fg_wavegpu_ccd_free(h);
        }
    }
}
