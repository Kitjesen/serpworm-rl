//! C-ABI exports for Rust Native CUDA Graph Terrain Engines (`fg_gpu_{grass,dem,mpm}_*`).

use super::{ffi_catch, ffi_catch_ptr};
use fg_solver::{
    FgDemGpuStepParams, FgGrassGpuStepParams, FgMpmGpuStepParams, RustDemGpuEngine,
    RustGrassGpuEngine, RustMpmGpuEngine,
};
use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::PathBuf;

pub struct FgGrassGpuHandle {
    engine: RustGrassGpuEngine,
}

pub struct FgDemGpuHandle {
    engine: RustDemGpuEngine,
}

pub struct FgMpmGpuHandle {
    engine: RustMpmGpuEngine,
}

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
// Grass GPU C-ABI
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn fg_gpu_grass_create(
    source_utf8: *const c_char,
    name_utf8: *const c_char,
    is_fp64: u32,
    device_ordinal: c_int,
    extra_search_dirs_json: *const c_char,
) -> *mut FgGrassGpuHandle {
    ffi_catch_ptr("fg_gpu_grass_create", || {
        let src = opt_cstr(source_utf8)?
            .ok_or_else(|| "source_utf8 pointer is null".to_string())?;
        let name = opt_cstr(name_utf8)?.unwrap_or("fg_grass_rs");
        let dirs = parse_search_dirs(opt_cstr(extra_search_dirs_json)?)?;
        let engine = RustGrassGpuEngine::new(src, name, is_fp64 != 0, device_ordinal, &dirs)?;
        Ok(Box::into_raw(Box::new(FgGrassGpuHandle { engine })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_gpu_grass_step_many(
    handle: *mut FgGrassGpuHandle,
    params: *const FgGrassGpuStepParams,
    n_steps: usize,
    torch_stream_ptr: *mut c_void,
) -> c_int {
    ffi_catch("fg_gpu_grass_step_many", || {
        if handle.is_null() {
            return Err("fg_gpu_grass_step_many: null handle".into());
        }
        if params.is_null() {
            return Err("fg_gpu_grass_step_many: null params".into());
        }
        (*handle).engine.step_many(&*params, n_steps, torch_stream_ptr)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_gpu_grass_invalidate_graph(handle: *mut FgGrassGpuHandle) -> c_int {
    ffi_catch("fg_gpu_grass_invalidate_graph", || {
        if handle.is_null() {
            return Err("fg_gpu_grass_invalidate_graph: null handle".into());
        }
        (*handle).engine.invalidate_graph();
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_gpu_grass_free(handle: *mut FgGrassGpuHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

// ============================================================================
// DEM GPU C-ABI
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn fg_gpu_dem_create(
    source_utf8: *const c_char,
    name_utf8: *const c_char,
    is_fp64: u32,
    device_ordinal: c_int,
    extra_search_dirs_json: *const c_char,
) -> *mut FgDemGpuHandle {
    ffi_catch_ptr("fg_gpu_dem_create", || {
        let src = opt_cstr(source_utf8)?
            .ok_or_else(|| "source_utf8 pointer is null".to_string())?;
        let name = opt_cstr(name_utf8)?.unwrap_or("fg_dem_rs");
        let dirs = parse_search_dirs(opt_cstr(extra_search_dirs_json)?)?;
        let engine = RustDemGpuEngine::new(src, name, is_fp64 != 0, device_ordinal, &dirs)?;
        Ok(Box::into_raw(Box::new(FgDemGpuHandle { engine })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_gpu_dem_step_many(
    handle: *mut FgDemGpuHandle,
    params: *const FgDemGpuStepParams,
    n_steps: usize,
    torch_stream_ptr: *mut c_void,
) -> c_int {
    ffi_catch("fg_gpu_dem_step_many", || {
        if handle.is_null() {
            return Err("fg_gpu_dem_step_many: null handle".into());
        }
        if params.is_null() {
            return Err("fg_gpu_dem_step_many: null params".into());
        }
        (*handle).engine.step_many(&*params, n_steps, torch_stream_ptr)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_gpu_dem_invalidate_graph(handle: *mut FgDemGpuHandle) -> c_int {
    ffi_catch("fg_gpu_dem_invalidate_graph", || {
        if handle.is_null() {
            return Err("fg_gpu_dem_invalidate_graph: null handle".into());
        }
        (*handle).engine.invalidate_graph();
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_gpu_dem_free(handle: *mut FgDemGpuHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

// ============================================================================
// MPM GPU C-ABI
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn fg_gpu_mpm_create(
    source_utf8: *const c_char,
    name_utf8: *const c_char,
    is_fp64: u32,
    device_ordinal: c_int,
    extra_search_dirs_json: *const c_char,
) -> *mut FgMpmGpuHandle {
    ffi_catch_ptr("fg_gpu_mpm_create", || {
        let src = opt_cstr(source_utf8)?
            .ok_or_else(|| "source_utf8 pointer is null".to_string())?;
        let name = opt_cstr(name_utf8)?.unwrap_or("fg_mpm_rs");
        let dirs = parse_search_dirs(opt_cstr(extra_search_dirs_json)?)?;
        let engine = RustMpmGpuEngine::new(src, name, is_fp64 != 0, device_ordinal, &dirs)?;
        Ok(Box::into_raw(Box::new(FgMpmGpuHandle { engine })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_gpu_mpm_step_many(
    handle: *mut FgMpmGpuHandle,
    params: *const FgMpmGpuStepParams,
    n_steps: usize,
    torch_stream_ptr: *mut c_void,
) -> c_int {
    ffi_catch("fg_gpu_mpm_step_many", || {
        if handle.is_null() {
            return Err("fg_gpu_mpm_step_many: null handle".into());
        }
        if params.is_null() {
            return Err("fg_gpu_mpm_step_many: null params".into());
        }
        (*handle).engine.step_many(&*params, n_steps, torch_stream_ptr)
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_gpu_mpm_invalidate_graph(handle: *mut FgMpmGpuHandle) -> c_int {
    ffi_catch("fg_gpu_mpm_invalidate_graph", || {
        if handle.is_null() {
            return Err("fg_gpu_mpm_invalidate_graph: null handle".into());
        }
        (*handle).engine.invalidate_graph();
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_gpu_mpm_free(handle: *mut FgMpmGpuHandle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}
