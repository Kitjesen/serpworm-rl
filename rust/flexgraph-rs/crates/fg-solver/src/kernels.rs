//! Embedded CUDA / NVRTC kernel sources and SDF code generation for zero-Python execution.

pub const FUSED_PHYSICS_NVRTC_SRC: &str = include_str!("../kernels/fused_physics_nvrtc.cu");
pub const FLEXGRAPH_COMMON_CUH: &str = include_str!("../kernels/flexgraph_common.cuh");
pub const CONTINUUM_CONTACT_CUH: &str = include_str!("../kernels/continuum_contact.cuh");
pub const GRANULAR_DEM_BODY_CU: &str = include_str!("../kernels/granular_dem_body.cu");
pub const GRANULAR_MPM_BODY_CU: &str = include_str!("../kernels/granular_mpm_body.cu");
pub const GRASS_TURF_BODY_CU: &str = include_str!("../kernels/grass_turf_body.cu");
pub const V2_COUPLING_SRC: &str = include_str!("../kernels/v2_coupling.cu");
pub const TERRAIN_TELEMETRY_SRC: &str = include_str!("../kernels/terrain_telemetry.cu");
pub const POLICY_INFER_GPU_SRC: &str = include_str!("../kernels/policy_infer_gpu.cu");
pub const V2_PBR_RENDER_SRC: &str = include_str!("../kernels/v2_pbr_render.cu");
pub const NEWTON_IMPLICIT_MPM_SRC: &str = include_str!("../kernels/newton_implicit_mpm.cu");
pub const NEWTON_VBD_CABLE_SRC: &str = include_str!("../kernels/newton_vbd_cable.cu");

/// Full NVRTC CUDA C++ source for `fused_physics.cu` (`external_kernel_v3` + `segment_solve_kernel_v3_*`).
pub fn build_fused_physics_source() -> &'static str {
    FUSED_PHYSICS_NVRTC_SRC
}

/// NVRTC CUDA C source for PA12 v2 GPU-resident coupling kernels (`v2_coupling.cu`).
pub fn build_v2_coupling_source() -> &'static str {
    V2_COUPLING_SRC
}

/// NVRTC CUDA C source for GPU-resident terrain telemetry & heightfield reconstruction.
pub fn build_terrain_telemetry_source() -> &'static str {
    TERRAIN_TELEMETRY_SRC
}

/// NVRTC CUDA C source for GPU-resident EstNet+PPO policy inference & actuator stepping.
pub fn build_policy_infer_gpu_source() -> &'static str {
    POLICY_INFER_GPU_SRC
}

/// NVRTC CUDA C source for pure-Rust CUDA visibility-buffer PBR rendering.
pub fn build_v2_pbr_render_source() -> &'static str {
    V2_PBR_RENDER_SRC
}

/// NVRTC CUDA C++ source for Newton v5 implicit large-step MLS-MPM (`newton_implicit_mpm.cu`).
pub fn build_newton_implicit_mpm_source() -> &'static str {
    NEWTON_IMPLICIT_MPM_SRC
}

/// NVRTC CUDA C++ source for Newton v5 colored VBD cable solver (`newton_vbd_cable.cu`).
pub fn build_newton_vbd_cable_source() -> &'static str {
    NEWTON_VBD_CABLE_SRC
}

/// Empty SDF evaluator (`sdf_empty`) used by GrassTurf and empty-world tests.
pub fn build_empty_sdf() -> (String, Vec<f64>) {
    let code = String::from(
        "__device__ __forceinline__ SdfHit sdf_world_query(real_t px, real_t py, real_t pz, const real_t* __restrict__ sb) {\n    return sdf_empty(px, py, pz);\n}",
    );
    (code, Vec::new())
}

/// Walled granular/soil container SDF matching `flexgraph.engine.integrated_head_v2._make_walled_bed_sdf`.
pub fn build_walled_bed_sdf(
    x_range: (f64, f64),
    y_range: (f64, f64),
    z_bottom: f64,
    z_top: f64,
) -> (String, Vec<f64>) {
    let (x0_s, x1_s) = x_range;
    let (y0_s, y1_s) = y_range;
    let t_wall = 0.08_f64;
    let z_wall_mid = 0.5 * (z_bottom + z_top + 0.14);
    let hz_wall = 0.5 * (z_top - z_bottom + 0.24);

    let params = vec![
        // HeightFieldSDF (analytic flat plane z = z_bottom, sb[0..6])
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        z_bottom,
        // BoxObstacleSDF x0 wall (sb[6..12], mat_id=1)
        x0_s - 0.5 * t_wall,
        0.5 * (y0_s + y1_s),
        z_wall_mid,
        0.5 * t_wall,
        0.5 * (y1_s - y0_s) + t_wall,
        hz_wall,
        // BoxObstacleSDF x1 wall (sb[12..18], mat_id=1)
        x1_s + 0.5 * t_wall,
        0.5 * (y0_s + y1_s),
        z_wall_mid,
        0.5 * t_wall,
        0.5 * (y1_s - y0_s) + t_wall,
        hz_wall,
        // BoxObstacleSDF y0 wall (sb[18..24], mat_id=1)
        0.5 * (x0_s + x1_s),
        y0_s - 0.5 * t_wall,
        z_wall_mid,
        0.5 * (x1_s - x0_s) + t_wall,
        0.5 * t_wall,
        hz_wall,
        // BoxObstacleSDF y1 wall (sb[24..30], mat_id=1)
        0.5 * (x0_s + x1_s),
        y1_s + 0.5 * t_wall,
        z_wall_mid,
        0.5 * (x1_s - x0_s) + t_wall,
        0.5 * t_wall,
        hz_wall,
    ];

    let code = String::from(
        "__device__ __forceinline__ SdfHit sdf_world_query(real_t px, real_t py, real_t pz, const real_t* __restrict__ sb) {\n\
    SdfHit sdf_h1 = sdf_heightfield(px, py, pz, sb[0], sb[1], sb[2], sb[3], sb[4], sb[5], 0);\n\
    SdfHit sdf_h2 = sdf_box(px, py, pz, sb[6], sb[7], sb[8], sb[9], sb[10], sb[11], 1);\n\
    sdf_h1 = sdf_union(sdf_h1, sdf_h2);\n\
    SdfHit sdf_h3 = sdf_box(px, py, pz, sb[12], sb[13], sb[14], sb[15], sb[16], sb[17], 1);\n\
    sdf_h1 = sdf_union(sdf_h1, sdf_h3);\n\
    SdfHit sdf_h4 = sdf_box(px, py, pz, sb[18], sb[19], sb[20], sb[21], sb[22], sb[23], 1);\n\
    sdf_h1 = sdf_union(sdf_h1, sdf_h4);\n\
    SdfHit sdf_h5 = sdf_box(px, py, pz, sb[24], sb[25], sb[26], sb[27], sb[28], sb[29], 1);\n\
    sdf_h1 = sdf_union(sdf_h1, sdf_h5);\n\
    return sdf_h1;\n}",
    );

    (code, params)
}

/// Build continuum preamble (`flexgraph_common.cuh` + `continuum_contact.cuh`) with SDF query injected.
pub fn build_continuum_preamble(sdf_query_code: &str, is_fp64: bool) -> String {
    let flag = if is_fp64 { 1 } else { 0 };
    let contact = CONTINUUM_CONTACT_CUH.replace("//@@FG_SDF_WORLD_QUERY@@", sdf_query_code);
    let mut out = String::with_capacity(
        FLEXGRAPH_COMMON_CUH.len() + contact.len() + 32,
    );
    out.push_str(&format!("\n#define FG_USE_FP64 {flag}\n"));
    out.push_str(FLEXGRAPH_COMMON_CUH);
    out.push_str(&contact);
    out
}

/// Assemble full NVRTC CUDA source for `GranularDemGpuSolver` (`RustDemGpuEngine`).
pub fn build_dem_source(sdf_query_code: &str, is_fp64: bool) -> String {
    let pre = build_continuum_preamble(sdf_query_code, is_fp64);
    let mut out = String::with_capacity(pre.len() + GRANULAR_DEM_BODY_CU.len());
    out.push_str(&pre);
    out.push_str(GRANULAR_DEM_BODY_CU);
    out
}

/// Assemble full NVRTC CUDA source for `MlsMpmSoilGpuSolver` (`RustMpmGpuEngine`).
pub fn build_mpm_source(sdf_query_code: &str, is_fp64: bool) -> String {
    let pre = build_continuum_preamble(sdf_query_code, is_fp64);
    let mut out = String::with_capacity(pre.len() + GRANULAR_MPM_BODY_CU.len());
    out.push_str(&pre);
    out.push_str(GRANULAR_MPM_BODY_CU);
    out
}

/// Assemble full NVRTC CUDA source for `GrassTurfGpuSolver` (`RustGrassGpuEngine`).
pub fn build_grass_source(num_segments: usize, is_fp64: bool) -> String {
    let (sdf_empty, _) = build_empty_sdf();
    let pre = build_continuum_preamble(&sdf_empty, is_fp64);
    let m = num_segments.clamp(1, 12);
    let body = GRASS_TURF_BODY_CU.replace("#define GRASS_M __FG_GRASS_M__", &format!("#define GRASS_M {m}"));
    let mut out = String::with_capacity(pre.len() + body.len());
    out.push_str(&pre);
    out.push_str(&body);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nvrtc_driver::NvrtcCudaRuntime;

    #[test]
    fn test_kernel_bundle_and_nvrtc_v2_coupling_compile() {
        assert!(build_fused_physics_source().contains("external_kernel_v3"));
        assert!(build_fused_physics_source().contains("segment_solve_kernel_v3_e8"));
        let (sdf_code, sdf_params) = build_walled_bed_sdf((-2.55, 0.30), (-0.42, 0.42), -0.068, 0.002);
        assert_eq!(sdf_params.len(), 30);
        assert!(build_mpm_source(&sdf_code, false).contains("mpm_p2g_sparse_kernel"));
        assert!(build_dem_source(&sdf_code, false).contains("dem_smem_fused_kernel"));
        assert!(build_grass_source(4, false).contains("#define GRASS_M 4"));

        let rt = match NvrtcCudaRuntime::init(0, &[]) {
            Ok(r) => r,
            Err(_) => return,
        };
        let art = rt
            .compile_cached(build_v2_coupling_source(), "v2_coupling_test", None, &[], None, true)
            .expect("v2_coupling.cu must compile cleanly with NVRTC");
        let module = rt.load_module(&art.binary).expect("load v2_coupling module");
        for sym in [
            "v2_build_wheels_and_boxes_kernel",
            "v2_build_strip_capsules_kernel",
            "v2_build_grass_hull_capsules_kernel",
            "v2_transfer_and_apply_wrench_kernel",
            "v2_accumulate_work_kernel",
            "v2_gait_heading_kernel",
            "v2_translate_nodes_kernel",
        ] {
            module.get_function(sym).expect("missing v2_coupling kernel");
        }
    }
}
