//! C-ABI exports for Native Rust PA12 v2 Fused Physics & 5-Terrain Coupled GPU Engine.

use super::{checked_f64_mut_slice, checked_f64_slice, ffi_catch, ffi_catch_ptr};
use fg_robots::SerpWormV2Topology;
use fg_solver::{
    NvrtcCudaRuntime, RustFusedGpuCore, RustV2CoupledEngine, V2PolicySource, V2TerrainConfig,
    V2TerrainKind,
};
use std::ffi::{c_char, c_int, CStr, CString};
use std::path::PathBuf;
use std::ptr;
use std::sync::Arc;

pub struct FgFusedV2Handle {
    core: RustFusedGpuCore,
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

#[no_mangle]
pub unsafe extern "C" fn fg_fused_v2_create(
    assets_dir_utf8: *const c_char,
    batch: usize,
    ground_contact: u32,
    dt: f64,
    device_ordinal: c_int,
    extra_search_dirs_json: *const c_char,
) -> *mut FgFusedV2Handle {
    ffi_catch_ptr("fg_fused_v2_create", || {
        let assets_opt = opt_cstr(assets_dir_utf8)?.filter(|s| !s.trim().is_empty());
        let assets_path = assets_opt.map(PathBuf::from);
        let dirs = parse_search_dirs(opt_cstr(extra_search_dirs_json)?)?;
        let rt = Arc::new(NvrtcCudaRuntime::init(device_ordinal, &dirs)?);
        let dt_eff = if dt > 0.0 { dt } else { 0.0005 };
        let topo = SerpWormV2Topology::load_or_default(assets_path.as_deref(), dt_eff)
            .map_err(|e| e.to_string())?;
        let core = RustFusedGpuCore::new(rt, topo, batch.max(1), ground_contact != 0)?;
        Ok(Box::into_raw(Box::new(FgFusedV2Handle { core })))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_fused_v2_step(handle: *mut FgFusedV2Handle, steps: usize) -> c_int {
    ffi_catch("fg_fused_v2_step", || {
        if handle.is_null() {
            return Err("fg_fused_v2_step: null handle".into());
        }
        let h = &mut *handle;
        h.core.step_captured_on_stream(steps, ptr::null_mut())?;
        h.core.rt.synchronize_stream(ptr::null_mut())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_fused_v2_set_targets(
    handle: *mut FgFusedV2Handle,
    target_ptr: *const f64,
    target_len: usize,
    yaw_ptr: *const f64,
    yaw_len: usize,
) -> c_int {
    ffi_catch("fg_fused_v2_set_targets", || {
        if handle.is_null() {
            return Err("fg_fused_v2_set_targets: null handle".into());
        }
        let h = &*handle;
        let t_slice = checked_f64_slice(target_ptr, target_len, "target")?;
        let y_slice = checked_f64_slice(yaw_ptr, yaw_len, "yaw")?;
        h.core.upload_targets_async(t_slice, y_slice, ptr::null_mut())?;
        h.core.rt.synchronize_stream(ptr::null_mut())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_fused_v2_get_x(
    handle: *mut FgFusedV2Handle,
    out_ptr: *mut f64,
    out_len: usize,
) -> c_int {
    ffi_catch("fg_fused_v2_get_x", || {
        if handle.is_null() {
            return Err("fg_fused_v2_get_x: null handle".into());
        }
        let h = &*handle;
        let x = h.core.download_full_x()?;
        let dst = checked_f64_mut_slice(out_ptr, out_len, "out_x")?;
        if dst.len() < x.len() {
            return Err(format!("out_len {} < {}", dst.len(), x.len()));
        }
        dst[..x.len()].copy_from_slice(&x);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_fused_v2_get_v(
    handle: *mut FgFusedV2Handle,
    out_ptr: *mut f64,
    out_len: usize,
) -> c_int {
    ffi_catch("fg_fused_v2_get_v", || {
        if handle.is_null() {
            return Err("fg_fused_v2_get_v: null handle".into());
        }
        let h = &*handle;
        let v = h.core.download_full_v()?;
        let dst = checked_f64_mut_slice(out_ptr, out_len, "out_v")?;
        if dst.len() < v.len() {
            return Err(format!("out_len {} < {}", dst.len(), v.len()));
        }
        dst[..v.len()].copy_from_slice(&v);
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_fused_v2_free(handle: *mut FgFusedV2Handle) {
    if !handle.is_null() {
        drop(Box::from_raw(handle));
    }
}

/// Run a complete native zero-Python PA12 v2 terrain episode and return heap-allocated UTF-8 JSON.
/// Caller must free the returned pointer via [`fg_v2_free_string`].
#[no_mangle]
pub unsafe extern "C" fn fg_v2_run_terrain_json(
    terrain_utf8: *const c_char,
    duration_s: f64,
    fps: f64,
    policy_swb_utf8: *const c_char,
    assets_dir_utf8: *const c_char,
    device_ordinal: c_int,
) -> *mut c_char {
    ffi_catch_ptr("fg_v2_run_terrain_json", || {
        let terrain_str = opt_cstr(terrain_utf8)?
            .ok_or_else(|| "terrain_utf8 pointer is null".to_string())?;
        let kind = V2TerrainKind::from_name(terrain_str)?;
        let cfg = V2TerrainConfig::preset(kind);
        let swb_opt = opt_cstr(policy_swb_utf8)?.filter(|s| !s.trim().is_empty());
        let policy_src = match swb_opt {
            Some(p) => V2PolicySource::SwbFile(PathBuf::from(p)),
            None => V2PolicySource::OpenLoop,
        };
        let assets_opt = opt_cstr(assets_dir_utf8)?.filter(|s| !s.trim().is_empty());
        let assets_path = assets_opt.map(PathBuf::from);
        let rt = Arc::new(NvrtcCudaRuntime::init(device_ordinal, &[])?);
        let dur = if duration_s > 0.0 { duration_s } else { 5.0 };
        let fps_eff = if fps > 0.0 { fps } else { 30.0 };
        let mut engine = RustV2CoupledEngine::new(rt, assets_path.as_deref(), cfg, &policy_src, dur + 0.5)?;
        let sum = engine.run_episode(dur, fps_eff, false)?;
        let json = serde_json::to_string_pretty(&sum).map_err(|e| e.to_string())?;
        CString::new(json)
            .map(CString::into_raw)
            .map_err(|e| format!("CString error: {e}"))
    })
}

#[no_mangle]
pub unsafe extern "C" fn fg_v2_free_string(s: *mut c_char) {
    if !s.is_null() {
        drop(CString::from_raw(s));
    }
}
