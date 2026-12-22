//! Pure-Rust Zero-`nvcc` Dynamic NVRTC + CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) Runtime.
//!
//! Dynamically loads the NVIDIA NVRTC JIT compiler (`nvrtc64_120_0.dll` / `libnvrtc.so*`) and
//! CUDA Driver API (`nvcuda.dll` / `libcuda.so.1`) using native OS dynamic linking (`LoadLibraryExW`
//! on Windows, `dlopen` on Unix) with **zero external crates** and **zero `nvcc` dependency**.
//!
//! Features:
//! - Automatic discovery of PyTorch-bundled `nvrtc64_*.dll` / `libnvrtc.so*` (plus `nvrtc-builtins`)
//!   across explicit search paths, `FLEXGRAPH_NVRTC_PATH`, `CONDA_PREFIX`, `CUDA_PATH`, and `PATH`.
//! - FIPS 180-4 SHA-256 content-addressed on-disk CUBIN/PTX cache with atomic temp-file writes.
//! - Native CUBIN compilation (`--gpu-architecture=sm_XX`, e.g. Blackwell `sm_120`) with automatic
//!   PTX fallback (`compute_XX`).
//! - Direct `cuModuleLoadData`, `cuModuleGetFunction`, `cuMemAlloc_v2`, `cuMemcpyHtoD_v2`,
//!   `cuMemcpyDtoH_v2`, and `cuLaunchKernel` execution from Rust (reusing PyTorch's active CUDA
//!   context when present, or retaining the device primary context standalone).

use serde::{Deserialize, Serialize};
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::OnceLock;
use std::time::Instant;

// ============================================================================
// Pure-Rust FIPS 180-4 SHA-256 (Zero External Crates)
// ============================================================================

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// Compute FIPS 180-4 SHA-256 digest of `data`.
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in msg.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for i in 0..8 {
        out[4 * i..4 * i + 4].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

/// Lowercase hexadecimal SHA-256 string.
pub fn sha256_hex(data: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = sha256_bytes(data);
    let mut s = String::with_capacity(64);
    for b in digest {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

// ============================================================================
// Pure-Rust OS Dynamic Library Loader (Windows kernel32 / Unix libdl)
// ============================================================================

struct DynLib {
    handle: *mut c_void,
    path: String,
}

unsafe impl Send for DynLib {}
unsafe impl Sync for DynLib {}

#[cfg(windows)]
mod os_dl {
    use super::*;
    use std::os::windows::ffi::OsStrExt;

    const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn LoadLibraryExW(
            lp_lib_file_name: *const u16,
            h_file: *mut c_void,
            dw_flags: u32,
        ) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
    }

    pub fn open_lib(path: &Path) -> Result<DynLib, String> {
        let wide: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0u16))
            .collect();
        let has_sep = path.components().count() > 1;
        let handle = unsafe {
            if has_sep {
                let h = LoadLibraryExW(wide.as_ptr(), ptr::null_mut(), LOAD_WITH_ALTERED_SEARCH_PATH);
                if h.is_null() {
                    LoadLibraryW(wide.as_ptr())
                } else {
                    h
                }
            } else {
                LoadLibraryW(wide.as_ptr())
            }
        };
        if handle.is_null() {
            Err(format!("LoadLibrary failed for '{}'", path.display()))
        } else {
            Ok(DynLib {
                handle,
                path: path.display().to_string(),
            })
        }
    }

    pub unsafe fn get_symbol(lib: &DynLib, name: &str) -> Result<*mut c_void, String> {
        let cname = CString::new(name).map_err(|_| format!("invalid symbol name '{name}'"))?;
        let ptr = GetProcAddress(lib.handle, cname.as_ptr());
        if ptr.is_null() {
            Err(format!("symbol '{name}' not found in '{}'", lib.path))
        } else {
            Ok(ptr)
        }
    }
}

#[cfg(unix)]
mod os_dl {
    use super::*;

    const RTLD_NOW: c_int = 2;
    const RTLD_GLOBAL: c_int = 0x100;

    extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    pub fn open_lib(path: &Path) -> Result<DynLib, String> {
        let s = path.to_string_lossy();
        let cname = CString::new(s.as_ref()).map_err(|_| format!("invalid path '{s}'"))?;
        let handle = unsafe { dlopen(cname.as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
        if handle.is_null() {
            Err(format!("dlopen failed for '{s}'"))
        } else {
            Ok(DynLib {
                handle,
                path: s.into_owned(),
            })
        }
    }

    pub unsafe fn get_symbol(lib: &DynLib, name: &str) -> Result<*mut c_void, String> {
        let cname = CString::new(name).map_err(|_| format!("invalid symbol name '{name}'"))?;
        let ptr = dlsym(lib.handle, cname.as_ptr());
        if ptr.is_null() {
            Err(format!("symbol '{name}' not found in '{}'", lib.path))
        } else {
            Ok(ptr)
        }
    }
}

impl DynLib {
    unsafe fn sym<F: Copy>(&self, name: &str) -> Result<F, String> {
        let p = os_dl::get_symbol(self, name)?;
        Ok(std::mem::transmute_copy(&p))
    }
}

// ============================================================================
// NVRTC & CUDA Driver Function Tables
// ============================================================================

type FnNvrtcVersion = unsafe extern "C" fn(*mut c_int, *mut c_int) -> c_int;
type FnNvrtcCreateProgram = unsafe extern "C" fn(
    *mut *mut c_void,
    *const c_char,
    *const c_char,
    c_int,
    *const *const c_char,
    *const *const c_char,
) -> c_int;
type FnNvrtcCompileProgram =
    unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int;
type FnNvrtcGetSize = unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int;
type FnNvrtcGetBuf = unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int;
type FnNvrtcDestroyProgram = unsafe extern "C" fn(*mut *mut c_void) -> c_int;

struct NvrtcApi {
    _lib: DynLib,
    _builtins: Vec<DynLib>,
    path: String,
    major: i32,
    minor: i32,
    create_program: FnNvrtcCreateProgram,
    compile_program: FnNvrtcCompileProgram,
    get_log_size: FnNvrtcGetSize,
    get_log: FnNvrtcGetBuf,
    get_ptx_size: FnNvrtcGetSize,
    get_ptx: FnNvrtcGetBuf,
    get_cubin_size: Option<FnNvrtcGetSize>,
    get_cubin: Option<FnNvrtcGetBuf>,
    destroy_program: FnNvrtcDestroyProgram,
}

type FnCuInit = unsafe extern "system" fn(c_uint) -> c_int;
type FnCuDriverGetVersion = unsafe extern "system" fn(*mut c_int) -> c_int;
type FnCuDeviceGetCount = unsafe extern "system" fn(*mut c_int) -> c_int;
type FnCuDeviceGet = unsafe extern "system" fn(*mut c_int, c_int) -> c_int;
type FnCuDeviceGetName = unsafe extern "system" fn(*mut c_char, c_int, c_int) -> c_int;
type FnCuDeviceGetAttribute = unsafe extern "system" fn(*mut c_int, c_int, c_int) -> c_int;
type FnCuCtxGetCurrent = unsafe extern "system" fn(*mut *mut c_void) -> c_int;
type FnCuCtxSetCurrent = unsafe extern "system" fn(*mut c_void) -> c_int;
type FnCuCtxGetDevice = unsafe extern "system" fn(*mut c_int) -> c_int;
type FnCuDevicePrimaryCtxRetain = unsafe extern "system" fn(*mut *mut c_void, c_int) -> c_int;
type FnCuModuleLoadData = unsafe extern "system" fn(*mut *mut c_void, *const c_void) -> c_int;
type FnCuModuleUnload = unsafe extern "system" fn(*mut c_void) -> c_int;
type FnCuModuleGetFunction =
    unsafe extern "system" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int;
type FnCuFuncGetAttribute = unsafe extern "system" fn(*mut c_int, c_int, *mut c_void) -> c_int;
type FnCuFuncSetAttribute = unsafe extern "system" fn(*mut c_void, c_int, c_int) -> c_int;
type FnCuMemAlloc = unsafe extern "system" fn(*mut u64, usize) -> c_int;
type FnCuMemFree = unsafe extern "system" fn(u64) -> c_int;
type FnCuMemcpyHtoD = unsafe extern "system" fn(u64, *const c_void, usize) -> c_int;
type FnCuMemcpyDtoH = unsafe extern "system" fn(*mut c_void, u64, usize) -> c_int;
type FnCuMemcpyHtoDAsync =
    unsafe extern "system" fn(u64, *const c_void, usize, *mut c_void) -> c_int;
type FnCuMemcpyDtoHAsync =
    unsafe extern "system" fn(*mut c_void, u64, usize, *mut c_void) -> c_int;
type FnCuMemcpyDtoD = unsafe extern "system" fn(u64, u64, usize) -> c_int;
type FnCuMemcpyDtoDAsync = unsafe extern "system" fn(u64, u64, usize, *mut c_void) -> c_int;
type FnCuLaunchKernel = unsafe extern "system" fn(
    *mut c_void,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> c_int;
type FnCuCtxSynchronize = unsafe extern "system" fn() -> c_int;
type FnCuStreamSynchronize = unsafe extern "system" fn(*mut c_void) -> c_int;
type FnCuStreamCreate = unsafe extern "system" fn(*mut *mut c_void, c_uint) -> c_int;
type FnCuStreamDestroy = unsafe extern "system" fn(*mut c_void) -> c_int;
type FnCuStreamBeginCapture = unsafe extern "system" fn(*mut c_void, c_int) -> c_int;
type FnCuStreamEndCapture = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> c_int;
type FnCuGraphInstantiateWithFlags =
    unsafe extern "system" fn(*mut *mut c_void, *mut c_void, u64) -> c_int;
type FnCuGraphLaunch = unsafe extern "system" fn(*mut c_void, *mut c_void) -> c_int;
type FnCuGraphExecDestroy = unsafe extern "system" fn(*mut c_void) -> c_int;
type FnCuGraphDestroy = unsafe extern "system" fn(*mut c_void) -> c_int;
type FnCuEventCreate = unsafe extern "system" fn(*mut *mut c_void, c_uint) -> c_int;
type FnCuEventDestroy = unsafe extern "system" fn(*mut c_void) -> c_int;
type FnCuEventRecord = unsafe extern "system" fn(*mut c_void, *mut c_void) -> c_int;
type FnCuStreamWaitEvent = unsafe extern "system" fn(*mut c_void, *mut c_void, c_uint) -> c_int;
type FnCuMemsetD32Async = unsafe extern "system" fn(u64, c_uint, usize, *mut c_void) -> c_int;
type FnCuMemsetD8Async = unsafe extern "system" fn(u64, u8, usize, *mut c_void) -> c_int;

const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK: c_int = 8;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;
/// CUDA Driver `CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES` (statically allocated shared mem per block).
pub const CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: c_int = 1;
/// CUDA Driver `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` (allows > 48 KB dynamic shared mem).
pub const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;
/// CUDA Driver `CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT`.
pub const CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT: c_int = 9;
const CUDA_ERROR_INVALID_VALUE: c_int = 1;
const CUDA_ERROR_NOT_SUPPORTED: c_int = 801;
const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_EVENT_DISABLE_TIMING: c_uint = 2;
const CU_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;

struct CudaDriverApi {
    _lib: DynLib,
    cu_init: FnCuInit,
    cu_driver_get_version: FnCuDriverGetVersion,
    cu_device_get_count: FnCuDeviceGetCount,
    cu_device_get: FnCuDeviceGet,
    cu_device_get_name: FnCuDeviceGetName,
    cu_device_get_attribute: FnCuDeviceGetAttribute,
    cu_ctx_get_current: FnCuCtxGetCurrent,
    cu_ctx_set_current: FnCuCtxSetCurrent,
    cu_ctx_get_device: FnCuCtxGetDevice,
    cu_device_primary_ctx_retain: FnCuDevicePrimaryCtxRetain,
    cu_module_load_data: FnCuModuleLoadData,
    cu_module_unload: FnCuModuleUnload,
    cu_module_get_function: FnCuModuleGetFunction,
    cu_func_get_attribute: FnCuFuncGetAttribute,
    cu_func_set_attribute: FnCuFuncSetAttribute,
    cu_mem_alloc: FnCuMemAlloc,
    cu_mem_free: FnCuMemFree,
    cu_memcpy_htod: FnCuMemcpyHtoD,
    cu_memcpy_dtoh: FnCuMemcpyDtoH,
    cu_memcpy_htod_async: FnCuMemcpyHtoDAsync,
    cu_memcpy_dtoh_async: FnCuMemcpyDtoHAsync,
    cu_memcpy_dtod: FnCuMemcpyDtoD,
    cu_memcpy_dtod_async: FnCuMemcpyDtoDAsync,
    cu_launch_kernel: FnCuLaunchKernel,
    cu_ctx_synchronize: FnCuCtxSynchronize,
    cu_stream_synchronize: FnCuStreamSynchronize,
    cu_stream_create: FnCuStreamCreate,
    cu_stream_destroy: FnCuStreamDestroy,
    cu_stream_begin_capture: FnCuStreamBeginCapture,
    cu_stream_end_capture: FnCuStreamEndCapture,
    cu_graph_instantiate_with_flags: FnCuGraphInstantiateWithFlags,
    cu_graph_launch: FnCuGraphLaunch,
    cu_graph_exec_destroy: FnCuGraphExecDestroy,
    cu_graph_destroy: FnCuGraphDestroy,
    cu_event_create: FnCuEventCreate,
    cu_event_destroy: FnCuEventDestroy,
    cu_event_record: FnCuEventRecord,
    cu_stream_wait_event: FnCuStreamWaitEvent,
    cu_memset_d32_async: FnCuMemsetD32Async,
    cu_memset_d8_async: FnCuMemsetD8Async,
}

static NVRTC_SINGLETON: OnceLock<Result<NvrtcApi, String>> = OnceLock::new();
static CUDA_SINGLETON: OnceLock<Result<CudaDriverApi, String>> = OnceLock::new();

fn collect_nvrtc_candidates(extra_dirs: &[PathBuf]) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut direct_files: Vec<PathBuf> = Vec::new();

    for d in extra_dirs {
        if d.is_file() {
            direct_files.push(d.clone());
        } else if d.is_dir() {
            dirs.push(d.clone());
        }
    }

    for env_key in ["FLEXGRAPH_NVRTC_PATH", "NVRTC_PATH"] {
        if let Ok(val) = std::env::var(env_key) {
            let p = PathBuf::from(val);
            if p.is_file() {
                direct_files.push(p);
            } else if p.is_dir() {
                dirs.push(p);
            }
        }
    }

    for env_key in ["CONDA_PREFIX", "VIRTUAL_ENV"] {
        if let Ok(base) = std::env::var(env_key) {
            let bp = PathBuf::from(base);
            dirs.push(bp.join("Lib").join("site-packages").join("torch").join("lib"));
            dirs.push(bp.join("Library").join("bin"));
            #[cfg(unix)]
            {
                if let Ok(rd) = fs::read_dir(bp.join("lib")) {
                    for ent in rd.flatten() {
                        let p = ent.path().join("site-packages").join("torch").join("lib");
                        if p.is_dir() {
                            dirs.push(p);
                        }
                    }
                }
            }
        }
    }

    if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
        let cp = PathBuf::from(cuda_path);
        dirs.push(cp.join("bin"));
        dirs.push(cp.join("lib64"));
    }

    // Standard home conda installations (enables standalone `cargo test` without Python env)
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        let hp = PathBuf::from(home);
        for conda_dir in ["miniconda3", "anaconda3", "miniforge3", "mambaforge"] {
            let tlib = hp
                .join(conda_dir)
                .join("Lib")
                .join("site-packages")
                .join("torch")
                .join("lib");
            if tlib.is_dir() {
                dirs.push(tlib);
            }
        }
    }

    let mut out: Vec<PathBuf> = direct_files;
    for d in dirs {
        if let Ok(rd) = fs::read_dir(&d) {
            let mut found: Vec<PathBuf> = Vec::new();
            for ent in rd.flatten() {
                let p = ent.path();
                if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
                    let fl = fname.to_ascii_lowercase();
                    #[cfg(windows)]
                    let matches = fl.starts_with("nvrtc64_")
                        && fl.ends_with(".dll")
                        && !fl.contains("builtins");
                    #[cfg(unix)]
                    let matches = fl.starts_with("libnvrtc.so") && !fl.contains("builtins");
                    if matches {
                        found.push(p);
                    }
                }
            }
            // Prefer primary nvrtc64_120_0.dll over .alt.dll
            found.sort_by(|a, b| {
                let fa = a
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let fb = b
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                (fa.contains(".alt."), fa).cmp(&(fb.contains(".alt."), fb))
            });
            out.extend(found);
        }
    }

    // System PATH fallbacks
    #[cfg(windows)]
    for name in [
        "nvrtc64_120_0.dll",
        "nvrtc64_128_0.dll",
        "nvrtc64_124_0.dll",
        "nvrtc64_112_0.dll",
    ] {
        out.push(PathBuf::from(name));
    }
    #[cfg(unix)]
    for name in ["libnvrtc.so", "libnvrtc.so.12"] {
        out.push(PathBuf::from(name));
    }

    out
}

fn preload_nvrtc_builtins(nvrtc_path: &Path) -> Vec<DynLib> {
    let mut loaded = Vec::new();
    let Some(parent) = nvrtc_path.parent() else {
        return loaded;
    };
    if let Ok(rd) = fs::read_dir(parent) {
        for ent in rd.flatten() {
            let p = ent.path();
            if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
                let fl = fname.to_ascii_lowercase();
                #[cfg(windows)]
                let is_builtin = fl.starts_with("nvrtc-builtins64_") && fl.ends_with(".dll");
                #[cfg(unix)]
                let is_builtin = fl.starts_with("libnvrtc-builtins.so");
                if is_builtin {
                    if let Ok(dl) = os_dl::open_lib(&p) {
                        loaded.push(dl);
                    }
                }
            }
        }
    }
    loaded
}

fn load_nvrtc_api(extra_dirs: &[PathBuf]) -> Result<NvrtcApi, String> {
    let cands = collect_nvrtc_candidates(extra_dirs);
    let mut last_err = String::from("no NVRTC candidate found");
    for cand in cands {
        let lib = match os_dl::open_lib(&cand) {
            Ok(l) => l,
            Err(e) => {
                last_err = e;
                continue;
            }
        };
        let load_res = unsafe {
            let ver_fn: FnNvrtcVersion = match lib.sym("nvrtcVersion") {
                Ok(f) => f,
                Err(e) => {
                    last_err = e;
                    continue;
                }
            };
            let mut maj: c_int = 0;
            let mut min: c_int = 0;
            if ver_fn(&mut maj, &mut min) != 0 {
                last_err = format!("nvrtcVersion failed for '{}'", cand.display());
                continue;
            }
            let create_program: FnNvrtcCreateProgram = lib.sym("nvrtcCreateProgram")?;
            let compile_program: FnNvrtcCompileProgram = lib.sym("nvrtcCompileProgram")?;
            let get_log_size: FnNvrtcGetSize = lib.sym("nvrtcGetProgramLogSize")?;
            let get_log: FnNvrtcGetBuf = lib.sym("nvrtcGetProgramLog")?;
            let get_ptx_size: FnNvrtcGetSize = lib.sym("nvrtcGetPTXSize")?;
            let get_ptx: FnNvrtcGetBuf = lib.sym("nvrtcGetPTX")?;
            let get_cubin_size: Option<FnNvrtcGetSize> = lib.sym("nvrtcGetCUBINSize").ok();
            let get_cubin: Option<FnNvrtcGetBuf> = lib.sym("nvrtcGetCUBIN").ok();
            let destroy_program: FnNvrtcDestroyProgram = lib.sym("nvrtcDestroyProgram")?;
            let builtins = preload_nvrtc_builtins(&cand);
            Ok::<NvrtcApi, String>(NvrtcApi {
                path: lib.path.clone(),
                _lib: lib,
                _builtins: builtins,
                major: maj,
                minor: min,
                create_program,
                compile_program,
                get_log_size,
                get_log,
                get_ptx_size,
                get_ptx,
                get_cubin_size,
                get_cubin,
                destroy_program,
            })
        };
        match load_res {
            Ok(api) => return Ok(api),
            Err(e) => last_err = e,
        }
    }
    Err(format!("failed to load NVRTC shared library: {last_err}"))
}

fn load_cuda_driver_api() -> Result<CudaDriverApi, String> {
    #[cfg(windows)]
    let lib_name = Path::new("nvcuda.dll");
    #[cfg(unix)]
    let lib_name = Path::new("libcuda.so.1");

    let lib = os_dl::open_lib(lib_name)?;
    unsafe {
        Ok(CudaDriverApi {
            cu_init: lib.sym("cuInit")?,
            cu_driver_get_version: lib.sym("cuDriverGetVersion")?,
            cu_device_get_count: lib.sym("cuDeviceGetCount")?,
            cu_device_get: lib.sym("cuDeviceGet")?,
            cu_device_get_name: lib.sym("cuDeviceGetName")?,
            cu_device_get_attribute: lib.sym("cuDeviceGetAttribute")?,
            cu_ctx_get_current: lib.sym("cuCtxGetCurrent")?,
            cu_ctx_set_current: lib.sym("cuCtxSetCurrent")?,
            cu_ctx_get_device: lib.sym("cuCtxGetDevice")?,
            cu_device_primary_ctx_retain: lib.sym("cuDevicePrimaryCtxRetain")?,
            cu_module_load_data: lib.sym("cuModuleLoadData")?,
            cu_module_unload: lib.sym("cuModuleUnload")?,
            cu_module_get_function: lib.sym("cuModuleGetFunction")?,
            cu_func_get_attribute: lib.sym("cuFuncGetAttribute")?,
            cu_func_set_attribute: lib.sym("cuFuncSetAttribute")?,
            cu_mem_alloc: lib.sym("cuMemAlloc_v2")?,
            cu_mem_free: lib.sym("cuMemFree_v2")?,
            cu_memcpy_htod: lib.sym("cuMemcpyHtoD_v2")?,
            cu_memcpy_dtoh: lib.sym("cuMemcpyDtoH_v2")?,
            cu_memcpy_htod_async: lib.sym("cuMemcpyHtoDAsync_v2")?,
            cu_memcpy_dtoh_async: lib.sym("cuMemcpyDtoHAsync_v2")?,
            cu_memcpy_dtod: lib.sym("cuMemcpyDtoD_v2")?,
            cu_memcpy_dtod_async: lib.sym("cuMemcpyDtoDAsync_v2")?,
            cu_launch_kernel: lib.sym("cuLaunchKernel")?,
            cu_ctx_synchronize: lib.sym("cuCtxSynchronize")?,
            cu_stream_synchronize: lib.sym("cuStreamSynchronize")?,
            cu_stream_create: lib.sym("cuStreamCreate")?,
            cu_stream_destroy: lib.sym("cuStreamDestroy_v2")?,
            cu_stream_begin_capture: lib.sym("cuStreamBeginCapture_v2")?,
            cu_stream_end_capture: lib.sym("cuStreamEndCapture")?,
            cu_graph_instantiate_with_flags: lib.sym("cuGraphInstantiateWithFlags")?,
            cu_graph_launch: lib.sym("cuGraphLaunch")?,
            cu_graph_exec_destroy: lib.sym("cuGraphExecDestroy")?,
            cu_graph_destroy: lib.sym("cuGraphDestroy")?,
            cu_event_create: lib.sym("cuEventCreate")?,
            cu_event_destroy: lib.sym("cuEventDestroy_v2")?,
            cu_event_record: lib.sym("cuEventRecord")?,
            cu_stream_wait_event: lib.sym("cuStreamWaitEvent")?,
            cu_memset_d32_async: lib.sym("cuMemsetD32Async")?,
            cu_memset_d8_async: lib.sym("cuMemsetD8Async")?,
            _lib: lib,
        })
    }
}

fn get_nvrtc_api(extra_dirs: &[PathBuf]) -> Result<&'static NvrtcApi, String> {
    NVRTC_SINGLETON
        .get_or_init(|| load_nvrtc_api(extra_dirs))
        .as_ref()
        .map_err(Clone::clone)
}

fn get_cuda_api() -> Result<&'static CudaDriverApi, String> {
    CUDA_SINGLETON
        .get_or_init(load_cuda_driver_api)
        .as_ref()
        .map_err(Clone::clone)
}

fn atomic_write_file(path: &Path, data: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create cache dir '{}': {e}", parent.display()))?;
    }
    let pid = std::process::id();
    let tid_hash = format!("{:?}", std::thread::current().id());
    let clean_tid: String = tid_hash
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    let tmp_name = format!(
        ".{}.{}.{}.tmp",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("bin"),
        pid,
        clean_tid
    );
    let tmp_path = path.with_file_name(tmp_name);
    fs::write(&tmp_path, data)
        .map_err(|e| format!("failed writing cache temp '{}': {e}", tmp_path.display()))?;
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    if let Err(e) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "failed renaming cache file to '{}': {e}",
            path.display()
        ));
    }
    Ok(())
}

/// Default on-disk NVRTC cache directory.
pub fn default_nvrtc_cache_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("FLEXGRAPH_CUDA_CACHE") {
        if !dir.is_empty() {
            return PathBuf::from(dir);
        }
    }
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        return PathBuf::from(home)
            .join(".cache")
            .join("flexgraph_rust_nvrtc");
    }
    std::env::temp_dir().join("flexgraph_rust_nvrtc")
}

// ============================================================================
// Public Runtime Types
// ============================================================================

/// GPU & NVRTC runtime capability metadata.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NvrtcDeviceInfo {
    pub available: bool,
    pub device_ordinal: i32,
    pub device_name: String,
    pub compute_major: i32,
    pub compute_minor: i32,
    pub arch_sm: String,
    pub cuda_driver_version: i32,
    pub nvrtc_major: i32,
    pub nvrtc_minor: i32,
    pub nvrtc_library_path: String,
}

/// Compiled CUBIN or PTX binary produced by NVRTC (with SHA-256 disk cache metadata).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompiledKernelArtifact {
    pub name: String,
    pub arch: String,
    pub is_cubin: bool,
    pub sha256_hex: String,
    pub cache_hit: bool,
    pub cache_path: Option<String>,
    pub compile_ms: f64,
    pub binary_bytes: usize,
    pub log: String,
    #[serde(skip)]
    pub binary: Vec<u8>,
}

/// Result of the built-in live CUDA kernel self-test (`fg_rust_saxpy_f64`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NvrtcSelfTestReport {
    pub device: NvrtcDeviceInfo,
    pub n_elements: usize,
    pub cold_compile_ms: f64,
    pub cached_compile_ms: f64,
    pub cold_cache_hit: bool,
    pub second_cache_hit: bool,
    pub is_cubin: bool,
    pub binary_bytes: usize,
    pub sha256_hex: String,
    pub kernel_exec_ms: f64,
    pub max_abs_err: f64,
}

/// Loaded CUDA Driver module (`CUmodule`) unloaded automatically on drop.
pub struct CudaModule {
    api: &'static CudaDriverApi,
    handle: *mut c_void,
}

unsafe impl Send for CudaModule {}
unsafe impl Sync for CudaModule {}

impl Drop for CudaModule {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = (self.api.cu_module_unload)(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}

/// Handle to a compiled CUDA kernel function (`CUfunction`) inside a [`CudaModule`].
#[derive(Copy, Clone)]
pub struct CudaFunction {
    pub handle: *mut c_void,
}

unsafe impl Send for CudaFunction {}
unsafe impl Sync for CudaFunction {}

impl CudaModule {
    /// Resolve a `__global__` kernel symbol by name.
    pub fn get_function(&self, fn_name: &str) -> Result<CudaFunction, String> {
        let cname = CString::new(fn_name).map_err(|_| format!("invalid fn name '{fn_name}'"))?;
        let mut func: *mut c_void = ptr::null_mut();
        let rc = unsafe { (self.api.cu_module_get_function)(&mut func, self.handle, cname.as_ptr()) };
        if rc != 0 || func.is_null() {
            Err(format!(
                "cuModuleGetFunction('{fn_name}') failed with CUDA error {rc}"
            ))
        } else {
            Ok(CudaFunction { handle: func })
        }
    }
}

/// RAII non-blocking CUDA stream (`CUstream`) destroyed automatically on drop.
pub struct CudaStream {
    api: &'static CudaDriverApi,
    handle: *mut c_void,
}

unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    #[inline]
    pub fn raw(&self) -> *mut c_void {
        self.handle
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = (self.api.cu_stream_destroy)(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}

/// RAII CUDA event (`CUevent`, timing disabled) destroyed automatically on drop.
pub struct CudaEvent {
    api: &'static CudaDriverApi,
    handle: *mut c_void,
}

unsafe impl Send for CudaEvent {}
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    #[inline]
    pub fn raw(&self) -> *mut c_void {
        self.handle
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = (self.api.cu_event_destroy)(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}

/// RAII instantiated executable CUDA graph (`CUgraphExec`) destroyed automatically on drop.
pub struct CudaGraphExec {
    api: &'static CudaDriverApi,
    handle: *mut c_void,
}

unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl CudaGraphExec {
    #[inline]
    pub fn raw(&self) -> *mut c_void {
        self.handle
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                let _ = (self.api.cu_graph_exec_destroy)(self.handle);
            }
            self.handle = ptr::null_mut();
        }
    }
}

/// RAII GPU device memory allocation (`CUdeviceptr`) freed automatically on drop.
pub struct CudaDeviceBuf {
    api: &'static CudaDriverApi,
    ptr: u64,
    bytes: usize,
}

impl CudaDeviceBuf {
    #[inline]
    pub fn device_ptr(&self) -> u64 {
        self.ptr
    }

    #[inline]
    pub fn size_bytes(&self) -> usize {
        self.bytes
    }

    /// Copy host slice to GPU device memory synchronously.
    pub fn copy_from_host<T: Copy>(&self, src: &[T]) -> Result<(), String> {
        let nbytes = std::mem::size_of_val(src);
        if nbytes > self.bytes {
            return Err(format!(
                "host copy size {nbytes} exceeds device buffer size {}",
                self.bytes
            ));
        }
        let rc = unsafe {
            (self.api.cu_memcpy_htod)(self.ptr, src.as_ptr().cast::<c_void>(), nbytes)
        };
        if rc != 0 {
            return Err(format!("cuMemcpyHtoD_v2 failed with CUDA error {rc}"));
        }
        let sync_rc = unsafe { (self.api.cu_stream_synchronize)(ptr::null_mut()) };
        if sync_rc != 0 {
            Err(format!(
                "cuStreamSynchronize failed after cuMemcpyHtoD_v2 with CUDA error {sync_rc}"
            ))
        } else {
            Ok(())
        }
    }

    /// Copy GPU device memory to host slice synchronously.
    pub fn copy_to_host<T: Copy>(&self, dst: &mut [T]) -> Result<(), String> {
        let nbytes = std::mem::size_of_val(dst);
        if nbytes > self.bytes {
            return Err(format!(
                "device copy size {nbytes} exceeds buffer size {}",
                self.bytes
            ));
        }
        let rc = unsafe {
            (self.api.cu_memcpy_dtoh)(dst.as_mut_ptr().cast::<c_void>(), self.ptr, nbytes)
        };
        if rc != 0 {
            Err(format!("cuMemcpyDtoH_v2 failed with CUDA error {rc}"))
        } else {
            Ok(())
        }
    }

    /// Asynchronously copy host slice to GPU device memory on `stream`.
    ///
    /// # Safety
    /// Host memory `src` must remain valid until the async transfer on `stream` completes.
    pub unsafe fn copy_from_host_async<T: Copy>(
        &self,
        src: &[T],
        stream: *mut c_void,
    ) -> Result<(), String> {
        let nbytes = std::mem::size_of_val(src);
        if nbytes == 0 {
            return Ok(());
        }
        if nbytes > self.bytes {
            return Err(format!(
                "async host copy size {nbytes} exceeds device buffer size {}",
                self.bytes
            ));
        }
        let rc =
            (self.api.cu_memcpy_htod_async)(self.ptr, src.as_ptr().cast::<c_void>(), nbytes, stream);
        if rc != 0 {
            Err(format!("cuMemcpyHtoDAsync_v2 failed with CUDA error {rc}"))
        } else {
            Ok(())
        }
    }

    /// Asynchronously copy GPU device memory to host slice on `stream`.
    ///
    /// # Safety
    /// Host memory `dst` must remain valid and not be read until `stream` synchronizes.
    pub unsafe fn copy_to_host_async<T: Copy>(
        &self,
        dst: &mut [T],
        stream: *mut c_void,
    ) -> Result<(), String> {
        let nbytes = std::mem::size_of_val(dst);
        if nbytes == 0 {
            return Ok(());
        }
        if nbytes > self.bytes {
            return Err(format!(
                "async device copy size {nbytes} exceeds buffer size {}",
                self.bytes
            ));
        }
        let rc = (self.api.cu_memcpy_dtoh_async)(
            dst.as_mut_ptr().cast::<c_void>(),
            self.ptr,
            nbytes,
            stream,
        );
        if rc != 0 {
            Err(format!("cuMemcpyDtoHAsync_v2 failed with CUDA error {rc}"))
        } else {
            Ok(())
        }
    }

    /// Copy `bytes` from another GPU device buffer synchronously.
    pub fn copy_from_device(&self, src: &CudaDeviceBuf, bytes: usize) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        if bytes > self.bytes || bytes > src.bytes {
            return Err(format!(
                "device-to-device copy size {bytes} out of bounds (dst={}, src={})",
                self.bytes, src.bytes
            ));
        }
        let rc = unsafe { (self.api.cu_memcpy_dtod)(self.ptr, src.ptr, bytes) };
        if rc != 0 {
            return Err(format!("cuMemcpyDtoD_v2 failed with CUDA error {rc}"));
        }
        let sync_rc = unsafe { (self.api.cu_stream_synchronize)(ptr::null_mut()) };
        if sync_rc != 0 {
            Err(format!(
                "cuStreamSynchronize failed after cuMemcpyDtoD_v2 with CUDA error {sync_rc}"
            ))
        } else {
            Ok(())
        }
    }

    /// Asynchronously copy `bytes` from another GPU device buffer on `stream`.
    ///
    /// # Safety
    /// `stream` must be null or a valid `CUstream` in the active CUDA context.
    pub unsafe fn copy_from_device_async(
        &self,
        src: &CudaDeviceBuf,
        bytes: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        if bytes > self.bytes || bytes > src.bytes {
            return Err(format!(
                "async device-to-device copy size {bytes} out of bounds (dst={}, src={})",
                self.bytes, src.bytes
            ));
        }
        let rc = (self.api.cu_memcpy_dtod_async)(self.ptr, src.ptr, bytes, stream);
        if rc != 0 {
            Err(format!("cuMemcpyDtoDAsync_v2 failed with CUDA error {rc}"))
        } else {
            Ok(())
        }
    }

    /// Asynchronously zero the entire buffer on `stream`.
    ///
    /// # Safety
    /// `stream` must be null or a valid `CUstream` in the active CUDA context.
    pub unsafe fn zero_async(&self, stream: *mut c_void) -> Result<(), String> {
        if self.bytes == 0 {
            return Ok(());
        }
        let rc = (self.api.cu_memset_d8_async)(self.ptr, 0, self.bytes, stream);
        if rc != 0 {
            Err(format!("cuMemsetD8Async failed with CUDA error {rc}"))
        } else {
            Ok(())
        }
    }
}

impl Drop for CudaDeviceBuf {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                let _ = (self.api.cu_mem_free)(self.ptr);
            }
            self.ptr = 0;
        }
    }
}

/// Pure-Rust NVRTC + CUDA Driver runtime bound to an active CUDA context.
pub struct NvrtcCudaRuntime {
    nvrtc: &'static NvrtcApi,
    cuda: &'static CudaDriverApi,
    device: c_int,
    info: NvrtcDeviceInfo,
}

impl NvrtcCudaRuntime {
    /// Probe and initialize NVRTC + CUDA Driver on `device_ordinal`.
    /// Preserves any existing current CUDA context (e.g. PyTorch's context) or retains the
    /// primary context when running standalone in Rust.
    pub fn init(device_ordinal: i32, extra_search_dirs: &[PathBuf]) -> Result<Self, String> {
        let nvrtc = get_nvrtc_api(extra_search_dirs)?;
        let cuda = get_cuda_api()?;

        let rc = unsafe { (cuda.cu_init)(0) };
        if rc != 0 {
            return Err(format!("cuInit(0) failed with CUDA error {rc}"));
        }

        let mut dev_count: c_int = 0;
        let rc = unsafe { (cuda.cu_device_get_count)(&mut dev_count) };
        if rc != 0 || dev_count <= 0 {
            return Err(format!(
                "no CUDA devices available (rc={rc}, count={dev_count})"
            ));
        }
        if device_ordinal < 0 || device_ordinal >= dev_count {
            return Err(format!(
                "device_ordinal {device_ordinal} out of range (0..{dev_count})"
            ));
        }

        let mut dev: c_int = 0;
        let rc = unsafe { (cuda.cu_device_get)(&mut dev, device_ordinal) };
        if rc != 0 {
            return Err(format!("cuDeviceGet({device_ordinal}) failed ({rc})"));
        }

        // Preserve an active current context only if it already targets `dev`; otherwise retain
        // and bind `dev`'s primary context so all modules/attributes operate on `device_ordinal`.
        let mut cur_ctx: *mut c_void = ptr::null_mut();
        let rc = unsafe { (cuda.cu_ctx_get_current)(&mut cur_ctx) };
        let mut need_bind = rc != 0 || cur_ctx.is_null();
        if !need_bind {
            let mut cur_dev: c_int = -1;
            let rc_cd = unsafe { (cuda.cu_ctx_get_device)(&mut cur_dev) };
            if rc_cd != 0 || cur_dev != dev {
                need_bind = true;
            }
        }
        if need_bind {
            let mut primary: *mut c_void = ptr::null_mut();
            let rc_ret = unsafe { (cuda.cu_device_primary_ctx_retain)(&mut primary, dev) };
            if rc_ret != 0 || primary.is_null() {
                return Err(format!("cuDevicePrimaryCtxRetain({device_ordinal}) failed ({rc_ret})"));
            }
            let rc_set = unsafe { (cuda.cu_ctx_set_current)(primary) };
            if rc_set != 0 {
                return Err(format!("cuCtxSetCurrent({device_ordinal}) failed ({rc_set})"));
            }
            let mut bound_dev: c_int = -1;
            let rc_chk = unsafe { (cuda.cu_ctx_get_device)(&mut bound_dev) };
            if rc_chk != 0 || bound_dev != dev {
                return Err(format!(
                    "cuCtxGetDevice mismatch after bind: expected device {dev}, got {bound_dev} (rc={rc_chk})"
                ));
            }
        }

        let mut name_buf = [0 as c_char; 256];
        let _ = unsafe { (cuda.cu_device_get_name)(name_buf.as_mut_ptr(), 256, dev) };
        let device_name = unsafe {
            CStr::from_ptr(name_buf.as_ptr())
                .to_string_lossy()
                .trim()
                .to_string()
        };

        let mut driver_ver: c_int = 0;
        let _ = unsafe { (cuda.cu_driver_get_version)(&mut driver_ver) };

        let mut cc_maj: c_int = 0;
        let mut cc_min: c_int = 0;
        let rc1 = unsafe {
            (cuda.cu_device_get_attribute)(
                &mut cc_maj,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                dev,
            )
        };
        let rc2 = unsafe {
            (cuda.cu_device_get_attribute)(
                &mut cc_min,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                dev,
            )
        };
        if rc1 != 0 || rc2 != 0 {
            return Err(format!(
                "cuDeviceGetAttribute(COMPUTE_CAPABILITY) failed ({rc1}, {rc2})"
            ));
        }

        let info = NvrtcDeviceInfo {
            available: true,
            device_ordinal,
            device_name,
            compute_major: cc_maj,
            compute_minor: cc_min,
            arch_sm: format!("sm_{cc_maj}{cc_min}"),
            cuda_driver_version: driver_ver,
            nvrtc_major: nvrtc.major,
            nvrtc_minor: nvrtc.minor,
            nvrtc_library_path: nvrtc.path.clone(),
        };

        Ok(Self {
            nvrtc,
            cuda,
            device: dev,
            info,
        })
    }

    /// Verify the thread-current CUDA context matches `self.info.device_ordinal`, binding the
    /// device primary context if none is current or returning an error if bound to another device.
    pub fn ensure_current_device(&self) -> Result<(), String> {
        let mut cur_ctx: *mut c_void = ptr::null_mut();
        let rc = unsafe { (self.cuda.cu_ctx_get_current)(&mut cur_ctx) };
        if rc != 0 {
            return Err(format!("cuCtxGetCurrent failed with CUDA error {rc}"));
        }
        if cur_ctx.is_null() {
            let mut primary: *mut c_void = ptr::null_mut();
            let rc_ret = unsafe { (self.cuda.cu_device_primary_ctx_retain)(&mut primary, self.device) };
            if rc_ret != 0 || primary.is_null() {
                return Err(format!(
                    "cuDevicePrimaryCtxRetain({}) failed with CUDA error {rc_ret}",
                    self.info.device_ordinal
                ));
            }
            let rc_set = unsafe { (self.cuda.cu_ctx_set_current)(primary) };
            if rc_set != 0 {
                return Err(format!(
                    "cuCtxSetCurrent({}) failed with CUDA error {rc_set}",
                    self.info.device_ordinal
                ));
            }
        }
        let mut cur_dev: c_int = -1;
        let rc_dev = unsafe { (self.cuda.cu_ctx_get_device)(&mut cur_dev) };
        if rc_dev != 0 {
            return Err(format!("cuCtxGetDevice failed with CUDA error {rc_dev}"));
        }
        if cur_dev != self.device {
            return Err(format!(
                "current CUDA context device {cur_dev} does not match runtime device {} ({})",
                self.info.device_ordinal, self.device
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn info(&self) -> &NvrtcDeviceInfo {
        &self.info
    }

    /// Compile CUDA C++ source to native CUBIN (or PTX fallback) with SHA-256 disk caching.
    pub fn compile_cached(
        &self,
        source: &str,
        name: &str,
        arch_override: Option<&str>,
        extra_flags: &[&str],
        cache_dir: Option<&Path>,
        use_cache: bool,
    ) -> Result<CompiledKernelArtifact, String> {
        let t0 = Instant::now();
        let arch_primary = arch_override
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| self.info.arch_sm.clone());
        let arch_fallback = format!(
            "compute_{}{}",
            self.info.compute_major, self.info.compute_minor
        );

        let mut key_payload = Vec::with_capacity(source.len() + 128);
        key_payload.extend_from_slice(source.as_bytes());
        key_payload.push(0);
        key_payload.extend_from_slice(arch_primary.as_bytes());
        key_payload.push(0);
        for f in extra_flags {
            key_payload.extend_from_slice(f.as_bytes());
            key_payload.push(b' ');
        }
        key_payload.extend_from_slice(
            format!("nvrtc_{}.{}", self.nvrtc.major, self.nvrtc.minor).as_bytes(),
        );
        let digest = sha256_hex(&key_payload);
        let short_hash = &digest[..16];
        let safe_name: String = name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();

        let cdir = cache_dir
            .map(PathBuf::from)
            .unwrap_or_else(default_nvrtc_cache_dir);
        let cubin_path = cdir.join(format!("{safe_name}_{arch_primary}_{short_hash}.cubin"));
        let ptx_path = cdir.join(format!("{safe_name}_{arch_primary}_{short_hash}.ptx"));

        if use_cache {
            if cubin_path.is_file() {
                if let Ok(raw) = fs::read(&cubin_path) {
                    if !raw.is_empty() {
                        return Ok(CompiledKernelArtifact {
                            name: name.to_string(),
                            arch: arch_primary,
                            is_cubin: true,
                            sha256_hex: digest,
                            cache_hit: true,
                            cache_path: Some(cubin_path.display().to_string()),
                            compile_ms: t0.elapsed().as_secs_f64() * 1e3,
                            binary_bytes: raw.len(),
                            log: String::new(),
                            binary: raw,
                        });
                    }
                }
            }
            if ptx_path.is_file() {
                if let Ok(raw) = fs::read(&ptx_path) {
                    if !raw.is_empty() {
                        return Ok(CompiledKernelArtifact {
                            name: name.to_string(),
                            arch: arch_fallback,
                            is_cubin: false,
                            sha256_hex: digest,
                            cache_hit: true,
                            cache_path: Some(ptx_path.display().to_string()),
                            compile_ms: t0.elapsed().as_secs_f64() * 1e3,
                            binary_bytes: raw.len(),
                            log: String::new(),
                            binary: raw,
                        });
                    }
                }
            }
        }

        let (binary, is_cubin, used_arch, log) =
            self.compile_raw(source, name, &arch_primary, &arch_fallback, extra_flags)?;
        let out_path = if is_cubin { cubin_path } else { ptx_path };
        let saved_path = if use_cache {
            if atomic_write_file(&out_path, &binary).is_ok() {
                Some(out_path.display().to_string())
            } else {
                None
            }
        } else {
            None
        };

        Ok(CompiledKernelArtifact {
            name: name.to_string(),
            arch: used_arch,
            is_cubin,
            sha256_hex: digest,
            cache_hit: false,
            cache_path: saved_path,
            compile_ms: t0.elapsed().as_secs_f64() * 1e3,
            binary_bytes: binary.len(),
            log,
            binary,
        })
    }

    fn compile_raw(
        &self,
        source: &str,
        name: &str,
        arch_primary: &str,
        arch_fallback: &str,
        extra_flags: &[&str],
    ) -> Result<(Vec<u8>, bool, String, String), String> {
        let src_c = CString::new(source).map_err(|_| "CUDA source contains NUL byte".to_string())?;
        let name_c = CString::new(format!("{name}.cu"))
            .map_err(|_| "kernel name contains NUL byte".to_string())?;

        let arches: Vec<&str> = if arch_primary == arch_fallback {
            vec![arch_primary]
        } else {
            vec![arch_primary, arch_fallback]
        };

        let mut last_log = String::new();
        for arch in arches {
            let mut prog: *mut c_void = ptr::null_mut();
            let rc_create = unsafe {
                (self.nvrtc.create_program)(
                    &mut prog,
                    src_c.as_ptr(),
                    name_c.as_ptr(),
                    0,
                    ptr::null(),
                    ptr::null(),
                )
            };
            if rc_create != 0 || prog.is_null() {
                return Err(format!("nvrtcCreateProgram failed ({rc_create})"));
            }

            let mut opt_cstrings: Vec<CString> = Vec::with_capacity(extra_flags.len() + 1);
            opt_cstrings.push(
                CString::new(format!("--gpu-architecture={arch}"))
                    .map_err(|_| "invalid arch flag".to_string())?,
            );
            for &fl in extra_flags {
                opt_cstrings.push(
                    CString::new(fl).map_err(|_| format!("invalid compile flag '{fl}'"))?,
                );
            }
            let opt_ptrs: Vec<*const c_char> = opt_cstrings.iter().map(|s| s.as_ptr()).collect();

            let rc_comp = unsafe {
                (self.nvrtc.compile_program)(prog, opt_ptrs.len() as c_int, opt_ptrs.as_ptr())
            };

            let mut log_sz: usize = 0;
            unsafe {
                let _ = (self.nvrtc.get_log_size)(prog, &mut log_sz);
            }
            if log_sz > 1 {
                let mut lbuf = vec![0u8; log_sz];
                unsafe {
                    let _ = (self.nvrtc.get_log)(prog, lbuf.as_mut_ptr().cast::<c_char>());
                }
                if let Some(zpos) = lbuf.iter().position(|&b| b == 0) {
                    lbuf.truncate(zpos);
                }
                last_log = String::from_utf8_lossy(&lbuf).into_owned();
            }

            if rc_comp != 0 {
                unsafe {
                    let _ = (self.nvrtc.destroy_program)(&mut prog);
                }
                continue;
            }

            // Try CUBIN when targeting sm_XX
            if arch.starts_with("sm_") {
                if let (Some(get_sz), Some(get_bin)) =
                    (self.nvrtc.get_cubin_size, self.nvrtc.get_cubin)
                {
                    let mut csz: usize = 0;
                    if unsafe { get_sz(prog, &mut csz) } == 0 && csz > 0 {
                        let mut cbuf = vec![0u8; csz];
                        if unsafe { get_bin(prog, cbuf.as_mut_ptr().cast::<c_char>()) } == 0 {
                            unsafe {
                                let _ = (self.nvrtc.destroy_program)(&mut prog);
                            }
                            return Ok((cbuf, true, arch.to_string(), last_log));
                        }
                    }
                }
            }

            // Extract PTX
            let mut psz: usize = 0;
            let rc_ps = unsafe { (self.nvrtc.get_ptx_size)(prog, &mut psz) };
            if rc_ps != 0 || psz == 0 {
                unsafe {
                    let _ = (self.nvrtc.destroy_program)(&mut prog);
                }
                return Err(format!("nvrtcGetPTXSize failed ({rc_ps})"));
            }
            let mut pbuf = vec![0u8; psz];
            let rc_p = unsafe { (self.nvrtc.get_ptx)(prog, pbuf.as_mut_ptr().cast::<c_char>()) };
            unsafe {
                let _ = (self.nvrtc.destroy_program)(&mut prog);
            }
            if rc_p != 0 {
                return Err(format!("nvrtcGetPTX failed ({rc_p})"));
            }
            return Ok((pbuf, false, arch.to_string(), last_log));
        }

        Err(format!("NVRTC compilation failed for '{name}':\n{last_log}"))
    }

    /// Load a compiled CUBIN or NUL-terminated PTX image into the current CUDA context.
    pub fn load_module(&self, binary: &[u8]) -> Result<CudaModule, String> {
        if binary.is_empty() {
            return Err("cannot load empty CUBIN/PTX binary".into());
        }
        self.ensure_current_device()?;
        let mut mod_handle: *mut c_void = ptr::null_mut();
        let rc = unsafe {
            (self.cuda.cu_module_load_data)(&mut mod_handle, binary.as_ptr().cast::<c_void>())
        };
        if rc != 0 || mod_handle.is_null() {
            Err(format!("cuModuleLoadData failed with CUDA error {rc}"))
        } else {
            Ok(CudaModule {
                api: self.cuda,
                handle: mod_handle,
            })
        }
    }

    /// Allocate `bytes` of GPU device memory.
    pub fn alloc_bytes(&self, bytes: usize) -> Result<CudaDeviceBuf, String> {
        let mut dptr: u64 = 0;
        let rc = unsafe { (self.cuda.cu_mem_alloc)(&mut dptr, bytes.max(1)) };
        if rc != 0 || dptr == 0 {
            Err(format!("cuMemAlloc_v2({bytes}) failed with CUDA error {rc}"))
        } else {
            Ok(CudaDeviceBuf {
                api: self.cuda,
                ptr: dptr,
                bytes,
            })
        }
    }

    /// Allocate `bytes` of zero-initialized GPU device memory.
    pub fn alloc_zeros(&self, bytes: usize) -> Result<CudaDeviceBuf, String> {
        let buf = self.alloc_bytes(bytes)?;
        if bytes > 0 {
            unsafe {
                buf.zero_async(ptr::null_mut())?;
            }
            let sync_rc = unsafe { (self.cuda.cu_stream_synchronize)(ptr::null_mut()) };
            if sync_rc != 0 {
                return Err(format!(
                    "cuStreamSynchronize failed after alloc_zeros with CUDA error {sync_rc}"
                ));
            }
        }
        Ok(buf)
    }

    /// Allocate GPU device memory sized to `src` and copy `src` onto the GPU synchronously.
    pub fn alloc_slice<T: Copy>(&self, src: &[T]) -> Result<CudaDeviceBuf, String> {
        let bytes = std::mem::size_of_val(src);
        let buf = self.alloc_bytes(bytes)?;
        if bytes > 0 {
            buf.copy_from_host(src)?;
        }
        Ok(buf)
    }

    /// Query `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN` for the active runtime device.
    /// Falls back to base `MAX_SHARED_MEMORY_PER_BLOCK` only when the opt-in attribute is
    /// unsupported or returns zero; propagates all other CUDA errors directly.
    pub fn max_shared_mem_per_block_optin(&self) -> Result<i32, String> {
        self.ensure_current_device()?;
        let mut val: c_int = 0;
        let rc = unsafe {
            (self.cuda.cu_device_get_attribute)(
                &mut val,
                CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
                self.device,
            )
        };
        if rc == 0 && val > 0 {
            return Ok(val);
        }
        if rc != 0 && rc != CUDA_ERROR_INVALID_VALUE && rc != CUDA_ERROR_NOT_SUPPORTED {
            return Err(format!(
                "cuDeviceGetAttribute(MAX_SHARED_MEMORY_PER_BLOCK_OPTIN) failed with CUDA error {rc}"
            ));
        }
        let rc_base = unsafe {
            (self.cuda.cu_device_get_attribute)(
                &mut val,
                CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
                self.device,
            )
        };
        if rc_base != 0 || val <= 0 {
            return Err(format!(
                "cuDeviceGetAttribute(MAX_SHARED_MEMORY_PER_BLOCK) failed (optin_rc={rc}, base_rc={rc_base}, val={val})"
            ));
        }
        Ok(val)
    }

    /// Query a CUDA kernel function attribute (`cuFuncGetAttribute`) with strict error reporting.
    pub fn get_func_attribute(&self, func: CudaFunction, attrib: c_int) -> Result<i32, String> {
        if func.handle.is_null() {
            return Err("cuFuncGetAttribute called with null CUfunction handle".into());
        }
        self.ensure_current_device()?;
        let mut val: c_int = 0;
        let rc = unsafe { (self.cuda.cu_func_get_attribute)(&mut val, attrib, func.handle) };
        if rc != 0 {
            Err(format!(
                "cuFuncGetAttribute(attrib={attrib}) failed with CUDA error {rc}"
            ))
        } else {
            Ok(val)
        }
    }

    /// Query statically allocated shared memory per block (`CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES`).
    pub fn func_static_shared_size(&self, func: CudaFunction) -> Result<i32, String> {
        self.get_func_attribute(func, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)
    }

    /// Set a CUDA kernel function attribute (`cuFuncSetAttribute`) with strict error reporting.
    pub fn set_func_attribute(
        &self,
        func: CudaFunction,
        attrib: c_int,
        value: i32,
    ) -> Result<(), String> {
        if func.handle.is_null() {
            return Err("cuFuncSetAttribute called with null CUfunction handle".into());
        }
        self.ensure_current_device()?;
        let rc = unsafe { (self.cuda.cu_func_set_attribute)(func.handle, attrib, value) };
        if rc != 0 {
            Err(format!(
                "cuFuncSetAttribute(attrib={attrib}, value={value}) failed with CUDA error {rc}"
            ))
        } else {
            Ok(())
        }
    }

    /// Opt a kernel into dynamic shared memory beyond the default 46,080 B / 48 KB cap via
    /// `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`, subtracting the kernel's static shared
    /// memory (`CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES`) from the device opt-in capacity.
    pub fn set_func_max_dynamic_shared_size(
        &self,
        func: CudaFunction,
        bytes: usize,
    ) -> Result<(), String> {
        let req_i32 = i32::try_from(bytes).map_err(|_| {
            format!("requested dynamic shared memory size {bytes} exceeds i32::MAX")
        })?;
        let max_optin = self.max_shared_mem_per_block_optin()?;
        let static_smem = self.func_static_shared_size(func)?;
        if static_smem < 0 {
            return Err(format!(
                "invalid negative static shared memory size {static_smem} reported by cuFuncGetAttribute"
            ));
        }
        let avail = max_optin.saturating_sub(static_smem).max(0);
        if req_i32 > avail {
            return Err(format!(
                "requested dynamic shared memory {bytes} B exceeds device {} available opt-in limit {avail} B (opt-in={max_optin} B, static={static_smem} B)",
                self.info.device_name
            ));
        }
        self.set_func_attribute(
            func,
            CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            req_i32,
        )
        .map_err(|e| {
            format!(
                "failed to set max dynamic shared memory to {bytes} B (opt-in={max_optin} B, static={static_smem} B, avail={avail} B): {e}"
            )
        })
    }

    /// Launch a compiled CUDA kernel on `stream` (pass `ptr::null_mut()` for default stream).
    ///
    /// # Safety
    /// Caller must ensure `kernel_params` points to valid argument values matching the kernel signature.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_kernel(
        &self,
        func: CudaFunction,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem_bytes: u32,
        stream: *mut c_void,
        kernel_params: &mut [*mut c_void],
    ) -> Result<(), String> {
        let rc = (self.cuda.cu_launch_kernel)(
            func.handle,
            grid[0],
            grid[1],
            grid[2],
            block[0],
            block[1],
            block[2],
            shared_mem_bytes,
            stream,
            kernel_params.as_mut_ptr(),
            ptr::null_mut(),
        );
        if rc != 0 {
            Err(format!("cuLaunchKernel failed with CUDA error {rc}"))
        } else {
            Ok(())
        }
    }

    /// Synchronize the active CUDA context.
    pub fn synchronize(&self) -> Result<(), String> {
        let rc = unsafe { (self.cuda.cu_ctx_synchronize)() };
        if rc != 0 {
            Err(format!("cuCtxSynchronize failed with CUDA error {rc}"))
        } else {
            Ok(())
        }
    }

    /// Synchronize a specific CUDA stream.
    ///
    /// # Safety
    /// `stream` must be either null (default stream) or a valid `CUstream` handle.
    pub unsafe fn synchronize_stream(&self, stream: *mut c_void) -> Result<(), String> {
        let rc = (self.cuda.cu_stream_synchronize)(stream);
        if rc != 0 {
            Err(format!("cuStreamSynchronize failed with CUDA error {rc}"))
        } else {
            Ok(())
        }
    }

    /// Create a non-blocking CUDA stream (`CU_STREAM_NON_BLOCKING`).
    pub fn create_stream(&self) -> Result<CudaStream, String> {
        let mut handle: *mut c_void = ptr::null_mut();
        let rc = unsafe { (self.cuda.cu_stream_create)(&mut handle, CU_STREAM_NON_BLOCKING) };
        if rc != 0 || handle.is_null() {
            Err(format!("cuStreamCreate failed with CUDA error {rc}"))
        } else {
            Ok(CudaStream {
                api: self.cuda,
                handle,
            })
        }
    }

    /// Create a lightweight CUDA event with timing disabled (`CU_EVENT_DISABLE_TIMING`).
    pub fn create_event(&self) -> Result<CudaEvent, String> {
        let mut handle: *mut c_void = ptr::null_mut();
        let rc = unsafe { (self.cuda.cu_event_create)(&mut handle, CU_EVENT_DISABLE_TIMING) };
        if rc != 0 || handle.is_null() {
            Err(format!("cuEventCreate failed with CUDA error {rc}"))
        } else {
            Ok(CudaEvent {
                api: self.cuda,
                handle,
            })
        }
    }

    /// Record `event` on `stream` (pass null for default stream).
    ///
    /// # Safety
    /// `stream` must be null or a valid `CUstream` in the active context.
    pub unsafe fn record_event(&self, event: &CudaEvent, stream: *mut c_void) -> Result<(), String> {
        let rc = (self.cuda.cu_event_record)(event.handle, stream);
        if rc != 0 {
            Err(format!("cuEventRecord failed with CUDA error {rc}"))
        } else {
            Ok(())
        }
    }

    /// Make `stream` wait until `event` completes without blocking the host CPU.
    ///
    /// # Safety
    /// `stream` must be null or a valid `CUstream` in the active context.
    pub unsafe fn stream_wait_event(
        &self,
        stream: *mut c_void,
        event: &CudaEvent,
    ) -> Result<(), String> {
        let rc = (self.cuda.cu_stream_wait_event)(stream, event.handle, 0);
        if rc != 0 {
            Err(format!("cuStreamWaitEvent failed with CUDA error {rc}"))
        } else {
            Ok(())
        }
    }

    /// Asynchronously fill `count_u32` 32-bit elements starting at `dptr` with `value` on `stream`.
    /// Note: `count_u32` is the element count (each 4 bytes), not byte length.
    ///
    /// # Safety
    /// `dptr` must reference at least `count_u32 * 4` valid aligned bytes on device, and `stream`
    /// must be null or a valid `CUstream`.
    pub unsafe fn memset_d32_async(
        &self,
        dptr: u64,
        value: u32,
        count_u32: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if count_u32 == 0 {
            return Ok(());
        }
        let rc = (self.cuda.cu_memset_d32_async)(dptr, value, count_u32, stream);
        if rc != 0 {
            Err(format!("cuMemsetD32Async failed with CUDA error {rc}"))
        } else {
            Ok(())
        }
    }

    /// Asynchronously fill `count_bytes` bytes starting at `dptr` with `value` on `stream`.
    ///
    /// # Safety
    /// `dptr` must reference at least `count_bytes` valid bytes on device, and `stream` must be
    /// null or a valid `CUstream`.
    pub unsafe fn memset_d8_async(
        &self,
        dptr: u64,
        value: u8,
        count_bytes: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        if count_bytes == 0 {
            return Ok(());
        }
        let rc = (self.cuda.cu_memset_d8_async)(dptr, value, count_bytes, stream);
        if rc != 0 {
            Err(format!("cuMemsetD8Async failed with CUDA error {rc}"))
        } else {
            Ok(())
        }
    }

    /// Capture work enqueued on `stream` by `f` into an executable CUDA graph.
    /// Always calls `cuStreamEndCapture` on error paths so `stream` does not stay in capture mode,
    /// and always destroys the temporary `CUgraph`.
    ///
    /// # Safety
    /// Calls inside `f` must only enqueue graph-capturable operations onto `stream.raw()`.
    pub unsafe fn capture_graph<F>(
        &self,
        stream: &CudaStream,
        f: F,
    ) -> Result<CudaGraphExec, String>
    where
        F: FnOnce() -> Result<(), String>,
    {
        let rc_begin = (self.cuda.cu_stream_begin_capture)(stream.raw(), CU_STREAM_CAPTURE_MODE_RELAXED);
        if rc_begin != 0 {
            return Err(format!("cuStreamBeginCapture_v2 failed with CUDA error {rc_begin}"));
        }

        let body_res = f();
        let mut graph: *mut c_void = ptr::null_mut();
        let rc_end = (self.cuda.cu_stream_end_capture)(stream.raw(), &mut graph);

        if let Err(err) = body_res {
            if !graph.is_null() {
                let _ = (self.cuda.cu_graph_destroy)(graph);
            }
            return Err(err);
        }
        if rc_end != 0 || graph.is_null() {
            if !graph.is_null() {
                let _ = (self.cuda.cu_graph_destroy)(graph);
            }
            return Err(format!("cuStreamEndCapture failed with CUDA error {rc_end}"));
        }

        let mut graph_exec: *mut c_void = ptr::null_mut();
        let rc_inst = (self.cuda.cu_graph_instantiate_with_flags)(&mut graph_exec, graph, 0);
        let _ = (self.cuda.cu_graph_destroy)(graph);
        if rc_inst != 0 || graph_exec.is_null() {
            return Err(format!(
                "cuGraphInstantiateWithFlags failed with CUDA error {rc_inst}"
            ));
        }

        Ok(CudaGraphExec {
            api: self.cuda,
            handle: graph_exec,
        })
    }

    /// Replay a captured CUDA graph on `stream`.
    ///
    /// # Safety
    /// All device buffers referenced by the captured graph must remain valid and allocated.
    pub unsafe fn launch_graph(
        &self,
        graph_exec: &CudaGraphExec,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let rc = (self.cuda.cu_graph_launch)(graph_exec.handle, stream);
        if rc != 0 {
            Err(format!("cuGraphLaunch failed with CUDA error {rc}"))
        } else {
            Ok(())
        }
    }

    /// End-to-end live GPU self-test: compile `fg_rust_saxpy_f64` via NVRTC, verify SHA-256 disk
    /// cache hit, allocate GPU buffers, launch kernel via `cuLaunchKernel`, and check FP64 accuracy.
    pub fn run_saxpy_selftest(
        &self,
        n: usize,
        cache_dir: Option<&Path>,
    ) -> Result<NvrtcSelfTestReport, String> {
        let n_eff = n.max(1);
        const SAXPY_SRC: &str = r#"
extern "C" __global__ void fg_rust_saxpy_f64(
    const double* __restrict__ x,
    const double* __restrict__ y,
    double* __restrict__ out,
    double alpha,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = alpha * x[i] + y[i];
    }
}
"#;
        // 1. First compile (fresh or existing cache)
        let art1 = self.compile_cached(
            SAXPY_SRC,
            "fg_rust_saxpy_f64",
            None,
            &[],
            cache_dir,
            true,
        )?;
        // 2. Second compile MUST be a SHA-256 disk cache hit
        let art2 = self.compile_cached(
            SAXPY_SRC,
            "fg_rust_saxpy_f64",
            None,
            &[],
            cache_dir,
            true,
        )?;

        let module = self.load_module(&art2.binary)?;
        let func = module.get_function("fg_rust_saxpy_f64")?;

        let host_x: Vec<f64> = (0..n_eff).map(|i| ((i as f64) * 0.013).sin()).collect();
        let host_y: Vec<f64> = (0..n_eff).map(|i| ((i as f64) * 0.029).cos()).collect();
        let mut host_out = vec![0.0_f64; n_eff];
        let alpha: f64 = 2.75;
        let n_i32: i32 = n_eff as i32;

        let nbytes = n_eff * std::mem::size_of::<f64>();
        let d_x = self.alloc_bytes(nbytes)?;
        let d_y = self.alloc_bytes(nbytes)?;
        let d_out = self.alloc_bytes(nbytes)?;
        d_x.copy_from_host(&host_x)?;
        d_y.copy_from_host(&host_y)?;

        let mut p_x = d_x.device_ptr();
        let mut p_y = d_y.device_ptr();
        let mut p_out = d_out.device_ptr();
        let mut a_val = alpha;
        let mut n_val = n_i32;

        let mut params: [*mut c_void; 5] = [
            (&mut p_x as *mut u64).cast::<c_void>(),
            (&mut p_y as *mut u64).cast::<c_void>(),
            (&mut p_out as *mut u64).cast::<c_void>(),
            (&mut a_val as *mut f64).cast::<c_void>(),
            (&mut n_val as *mut i32).cast::<c_void>(),
        ];

        let threads = 256u32;
        let blocks = (n_eff as u32).div_ceil(threads);
        let t_k = Instant::now();
        unsafe {
            self.launch_kernel(
                func,
                [blocks, 1, 1],
                [threads, 1, 1],
                0,
                ptr::null_mut(),
                &mut params,
            )?;
        }
        self.synchronize()?;
        let kernel_exec_ms = t_k.elapsed().as_secs_f64() * 1e3;

        d_out.copy_to_host(&mut host_out)?;

        let mut max_err = 0.0_f64;
        for i in 0..n_eff {
            let expected = alpha * host_x[i] + host_y[i];
            max_err = max_err.max((host_out[i] - expected).abs());
        }

        Ok(NvrtcSelfTestReport {
            device: self.info.clone(),
            n_elements: n_eff,
            cold_compile_ms: art1.compile_ms,
            cached_compile_ms: art2.compile_ms,
            cold_cache_hit: art1.cache_hit,
            second_cache_hit: art2.cache_hit,
            is_cubin: art2.is_cubin,
            binary_bytes: art2.binary_bytes,
            sha256_hex: art2.sha256_hex,
            kernel_exec_ms,
            max_abs_err: max_err,
        })
    }
}

/// Quick check whether NVRTC + CUDA Driver are available on this machine.
pub fn probe_nvrtc_cuda(extra_search_dirs: &[PathBuf]) -> Result<NvrtcDeviceInfo, String> {
    let rt = NvrtcCudaRuntime::init(0, extra_search_dirs)?;
    Ok(rt.info().clone())
}

// ============================================================================
// Pure-Rust Unit Tests (SHA-256 NIST Vector + Live NVRTC & CUDA Kernel Launch)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sha256_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn test_live_rust_nvrtc_compile_cache_and_cuda_kernel_launch() {
        let rt = match NvrtcCudaRuntime::init(0, &[]) {
            Ok(r) => r,
            Err(e) => {
                // Only allow skipping when genuinely no CUDA GPU/driver exists; print reason.
                eprintln!("[nvrtc_driver] CUDA/NVRTC unavailable on host: {e}");
                return;
            }
        };

        let tmp_cache = std::env::temp_dir().join(format!(
            "fg_rust_nvrtc_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_cache);

        let report = rt
            .run_saxpy_selftest(16384, Some(&tmp_cache))
            .expect("live Rust NVRTC saxpy kernel must compile & execute");
        let _ = fs::remove_dir_all(&tmp_cache);

        println!(
            "[Rust NVRTC] GPU={} ({}), NVRTC={}.{}, cubin={}, bytes={}, cold={:.2}ms, cached={:.3}ms, exec={:.3}ms, err={:.2e}",
            report.device.device_name,
            report.device.arch_sm,
            report.device.nvrtc_major,
            report.device.nvrtc_minor,
            report.is_cubin,
            report.binary_bytes,
            report.cold_compile_ms,
            report.cached_compile_ms,
            report.kernel_exec_ms,
            report.max_abs_err
        );
        assert!(!report.cold_cache_hit, "first compile in fresh dir must be a miss");
        assert!(report.second_cache_hit, "second compile must be a SHA-256 disk cache hit");
        assert!(report.binary_bytes > 64);
        assert!(
            report.max_abs_err < 1e-12,
            "SAXPY max_abs_err too high: {:e}",
            report.max_abs_err
        );
    }

    #[test]
    fn test_nvrtc_cuda_graph_replay() {
        let rt = match NvrtcCudaRuntime::init(0, &[]) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[nvrtc_driver] CUDA/NVRTC unavailable on host: {e}");
                return;
            }
        };

        const GRAPH_SRC: &str = r#"
extern "C" __global__ void fg_graph_accum_f64(double* __restrict__ acc, double inc, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        acc[i] = acc[i] + inc;
    }
}
"#;
        let art = rt
            .compile_cached(GRAPH_SRC, "fg_graph_accum_f64", None, &[], None, true)
            .expect("compile graph test kernel");
        let module = rt.load_module(&art.binary).expect("load module");
        let func = module.get_function("fg_graph_accum_f64").expect("get func");

        let n: usize = 4096;
        let d_acc = rt.alloc_bytes(n * std::mem::size_of::<f64>()).expect("alloc");
        let stream = rt.create_stream().expect("create stream");
        let ev_in = rt.create_event().expect("create ev_in");
        let ev_out = rt.create_event().expect("create ev_out");

        let mut p_acc = d_acc.device_ptr();
        let mut inc: f64 = 1.25;
        let mut n_i32: i32 = n as i32;
        let mut params: [*mut c_void; 3] = [
            (&mut p_acc as *mut u64).cast::<c_void>(),
            (&mut inc as *mut f64).cast::<c_void>(),
            (&mut n_i32 as *mut i32).cast::<c_void>(),
        ];
        let blocks = (n as u32).div_ceil(256);

        let graph = unsafe {
            rt.capture_graph(&stream, || {
                rt.memset_d32_async(p_acc, 0, n * 2, stream.raw())?;
                for _ in 0..4 {
                    rt.launch_kernel(func, [blocks, 1, 1], [256, 1, 1], 0, stream.raw(), &mut params)?;
                }
                Ok(())
            })
        }
        .expect("capture graph");

        // Test event handoff + launch
        unsafe {
            rt.record_event(&ev_in, ptr::null_mut()).expect("record ev_in");
            rt.stream_wait_event(stream.raw(), &ev_in).expect("wait ev_in");
            rt.launch_graph(&graph, stream.raw()).expect("launch graph");
            rt.record_event(&ev_out, stream.raw()).expect("record ev_out");
            rt.stream_wait_event(ptr::null_mut(), &ev_out).expect("wait ev_out");
            rt.synchronize_stream(ptr::null_mut()).expect("sync default");
        }

        let mut host = vec![0.0_f64; n];
        d_acc.copy_to_host(&mut host).expect("copy to host");
        let max_err = host.iter().map(|&v| (v - 5.0).abs()).fold(0.0_f64, f64::max);
        assert!(max_err < 1e-12, "graph replay max_err={max_err:e}");
    }

    #[test]
    fn test_nvrtc_set_func_max_dynamic_shared_size() {
        let rt = match NvrtcCudaRuntime::init(0, &[]) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[nvrtc_driver] CUDA/NVRTC unavailable on host: {e}");
                return;
            }
        };
        rt.ensure_current_device()
            .expect("current CUDA context must match runtime device");
        const SMEM_SRC: &str = r#"
extern "C" __global__ void fg_dyn_smem_test(double* __restrict__ out, int n_d) {
    __shared__ double s_static[2048];
    extern __shared__ double buf[];
    int i = threadIdx.x;
    if (i < n_d) {
        s_static[i] = (double)i;
        buf[i] = s_static[i];
    }
    __syncthreads();
    if (i == 0) {
        double s = 0.0;
        for (int k = 0; k < n_d; ++k) s += buf[k];
        out[0] = s;
    }
}
"#;
        let max_optin = rt.max_shared_mem_per_block_optin().expect("query opt-in smem");
        assert!(max_optin >= 48 * 1024, "unexpected opt-in smem limit {max_optin}");

        let art = rt
            .compile_cached(SMEM_SRC, "fg_dyn_smem_test_static", None, &[], None, true)
            .expect("compile smem test kernel");
        let module = rt.load_module(&art.binary).expect("load module");
        let func = module.get_function("fg_dyn_smem_test").expect("get func");

        let static_smem = rt.func_static_shared_size(func).expect("query static smem");
        assert!(
            static_smem >= 2048 * 8,
            "expected >= 16384 B static shared memory, got {static_smem}"
        );
        let avail = (max_optin - static_smem).max(0) as usize;

        // Request > 46,080 B if supported after subtracting static smem; cap cleanly to avail.
        let req_bytes = (64 * 1024usize).min(avail);
        rt.set_func_max_dynamic_shared_size(func, req_bytes)
            .expect("set max dynamic shared size");

        // Requesting > (max_optin - static_smem) must fail even when <= max_optin!
        assert!(rt
            .set_func_max_dynamic_shared_size(func, avail + 1024)
            .is_err());

        let d_out = rt.alloc_zeros(std::mem::size_of::<f64>()).expect("alloc out");
        let mut p_out = d_out.device_ptr();
        let mut n_d: i32 = 256;
        let mut params: [*mut c_void; 2] = [
            (&mut p_out as *mut u64).cast::<c_void>(),
            (&mut n_d as *mut i32).cast::<c_void>(),
        ];
        unsafe {
            rt.launch_kernel(
                func,
                [1, 1, 1],
                [256, 1, 1],
                req_bytes as u32,
                ptr::null_mut(),
                &mut params,
            )
            .expect("launch kernel with extended dynamic shared memory");
        }
        rt.synchronize().expect("sync");
        let mut host = [0.0_f64; 1];
        d_out.copy_to_host(&mut host).expect("copy out");
        assert!((host[0] - 32640.0).abs() < 1e-12, "unexpected smem sum {}", host[0]);
    }
}
