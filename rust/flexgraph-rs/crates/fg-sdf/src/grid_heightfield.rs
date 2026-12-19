//! Discrete 2D heightfield SDF (`GridHeightFieldSdf`) with bilinear and $C^1$-smooth
//! Catmull-Rom bicubic interpolation, exact analytical height gradients/normals, optional
//! per-cell material IDs, and procedural terrain constructors matching
//! `flexgraph.sdf_world.GridHeightFieldSDF`.

use crate::{SdfField, SdfQuery};
use fg_math::Vec3;
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

/// Spatial interpolation scheme for [`GridHeightFieldSdf`].
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HeightFieldInterp {
    /// Piecewise bilinear interpolation with exact analytical tangent-plane normals.
    #[default]
    Bilinear,
    /// $C^1$-smooth uniform Catmull-Rom bicubic interpolation with exact analytical derivatives.
    Bicubic,
}

/// Deterministic SplitMix64 PRNG for dependency-free procedural terrain generation.
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform sample in `[0, 1)` with full 53-bit mantissa precision.
    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Uniform Catmull-Rom 1D interpolation weights and derivatives for `t in [0, 1]`.
#[inline]
fn catmull_rom_weights(t: f64) -> ([f64; 4], [f64; 4]) {
    let t2 = t * t;
    let t3 = t2 * t;
    let w = [
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    ];
    let dw = [
        -0.5 + 2.0 * t - 1.5 * t2,
        -5.0 * t + 4.5 * t2,
        0.5 + 4.0 * t - 4.5 * t2,
        -t + 1.5 * t2,
    ];
    (w, dw)
}

/// Discrete 2D heightfield `z = z_offset + H(x, y)` with analytical surface normals.
///
/// Heights are stored in `(nx, ny)` layout indexed as `heights[ix * ny + iy]`, matching
/// `flexgraph.sdf_world.GridHeightFieldSDF` tensor indexing `H[ix, iy]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GridHeightFieldSdf {
    pub nx: usize,
    pub ny: usize,
    pub x_range: [f64; 2],
    pub y_range: [f64; 2],
    pub z_offset: f64,
    pub interp: HeightFieldInterp,
    /// Flat elevation array of length `nx * ny` indexed as `ix * ny + iy`.
    pub heights: Vec<f64>,
    pub default_mat_id: usize,
    /// Optional per-grid-node material IDs (length `nx * ny`, same indexing as `heights`).
    #[serde(default)]
    pub mat_ids: Option<Vec<usize>>,
}

impl GridHeightFieldSdf {
    /// Construct a `GridHeightFieldSdf` from precomputed heights in `(ix, iy)` layout (`ix * ny + iy`).
    #[allow(clippy::too_many_arguments)]
    pub fn from_grid(
        heights: Vec<f64>,
        nx: usize,
        ny: usize,
        x_range: [f64; 2],
        y_range: [f64; 2],
        z_offset: f64,
        interp: HeightFieldInterp,
        default_mat_id: usize,
        mat_ids: Option<Vec<usize>>,
    ) -> Self {
        assert!(
            nx >= 2 && ny >= 2,
            "GridHeightFieldSdf requires nx >= 2 && ny >= 2 (got {nx}x{ny})"
        );
        assert!(
            x_range[1] > x_range[0] && y_range[1] > y_range[0],
            "Invalid heightfield bounds x={x_range:?}, y={y_range:?}"
        );
        let expected = nx * ny;
        assert_eq!(
            heights.len(),
            expected,
            "heights length {} != nx * ny ({expected})",
            heights.len()
        );
        if let Some(ref m) = mat_ids {
            assert_eq!(
                m.len(),
                expected,
                "mat_ids length {} != nx * ny ({expected})",
                m.len()
            );
        }
        Self {
            nx,
            ny,
            x_range,
            y_range,
            z_offset,
            interp,
            heights,
            default_mat_id,
            mat_ids,
        }
    }

    /// Construct a `GridHeightFieldSdf` by sampling `f(x, y)` on a uniform `(nx, ny)` lattice.
    #[allow(clippy::too_many_arguments)]
    pub fn from_fn<F>(
        nx: usize,
        ny: usize,
        x_range: [f64; 2],
        y_range: [f64; 2],
        z_offset: f64,
        interp: HeightFieldInterp,
        default_mat_id: usize,
        mut f: F,
    ) -> Self
    where
        F: FnMut(f64, f64) -> f64,
    {
        assert!(
            nx >= 2 && ny >= 2,
            "GridHeightFieldSdf requires nx >= 2 && ny >= 2 (got {nx}x{ny})"
        );
        assert!(
            x_range[1] > x_range[0] && y_range[1] > y_range[0],
            "Invalid heightfield bounds x={x_range:?}, y={y_range:?}"
        );
        let dx = (x_range[1] - x_range[0]) / (nx - 1) as f64;
        let dy = (y_range[1] - y_range[0]) / (ny - 1) as f64;
        let mut heights = Vec::with_capacity(nx * ny);
        for ix in 0..nx {
            let x = if ix + 1 == nx {
                x_range[1]
            } else {
                x_range[0] + ix as f64 * dx
            };
            for iy in 0..ny {
                let y = if iy + 1 == ny {
                    y_range[1]
                } else {
                    y_range[0] + iy as f64 * dy
                };
                heights.push(f(x, y));
            }
        }
        Self::from_grid(
            heights,
            nx,
            ny,
            x_range,
            y_range,
            z_offset,
            interp,
            default_mat_id,
            None,
        )
    }

    /// Attach per-node material IDs (length `nx * ny`, indexed as `ix * ny + iy`).
    pub fn with_mat_ids(mut self, mat_ids: Vec<usize>) -> Self {
        assert_eq!(
            mat_ids.len(),
            self.nx * self.ny,
            "mat_ids length {} != nx * ny ({})",
            mat_ids.len(),
            self.nx * self.ny
        );
        self.mat_ids = Some(mat_ids);
        self
    }

    /// Procedural ascending or descending staircase terrain matching `GridHeightFieldSDF.from_stairs`.
    #[allow(clippy::too_many_arguments)]
    pub fn procedural_stairs(
        nx: usize,
        ny: usize,
        x_range: [f64; 2],
        y_range: [f64; 2],
        step_width: f64,
        step_height: f64,
        flat_start_x: f64,
        ascending: bool,
        mat_id: usize,
    ) -> Self {
        assert!(
            nx >= 2 && ny >= 2,
            "procedural_stairs requires nx >= 2 && ny >= 2"
        );
        assert!(
            x_range[1] > x_range[0] && y_range[1] > y_range[0],
            "Invalid heightfield bounds x={x_range:?}, y={y_range:?}"
        );
        let sw = step_width.max(1e-6);
        let dx = (x_range[1] - x_range[0]) / (nx - 1) as f64;
        let mut heights = Vec::with_capacity(nx * ny);
        for ix in 0..nx {
            let x = if ix + 1 == nx {
                x_range[1]
            } else {
                x_range[0] + ix as f64 * dx
            };
            let k = ((x - flat_start_x) / sw).floor().max(0.0);
            let z = if ascending {
                k * step_height
            } else {
                -k * step_height
            };
            for _ in 0..ny {
                heights.push(z);
            }
        }
        Self::from_grid(
            heights,
            nx,
            ny,
            x_range,
            y_range,
            0.0,
            HeightFieldInterp::Bilinear,
            mat_id,
            None,
        )
    }

    /// Procedural multi-octave pseudo-Perlin rough terrain matching `GridHeightFieldSDF.from_rough_perlin`.
    ///
    /// Uses a deterministic seeded SplitMix64 generator with 4 random directional Fourier modes
    /// per octave, normalized by `amplitude / (0.65 * amp_sum)`.
    #[allow(clippy::too_many_arguments)]
    pub fn procedural_perlin_terrain(
        nx: usize,
        ny: usize,
        x_range: [f64; 2],
        y_range: [f64; 2],
        amplitude: f64,
        octaves: usize,
        freq: f64,
        seed: u64,
        interp: HeightFieldInterp,
        mat_id: usize,
    ) -> Self {
        assert!(
            nx >= 2 && ny >= 2,
            "procedural_perlin_terrain requires nx >= 2 && ny >= 2"
        );
        assert!(
            x_range[1] > x_range[0] && y_range[1] > y_range[0],
            "Invalid heightfield bounds x={x_range:?}, y={y_range:?}"
        );
        let n_oct = octaves.max(1);
        let n_modes = 4usize;
        let mut rng = SplitMix64::new(seed);
        let mut modes = Vec::with_capacity(n_oct * n_modes);
        let mut amp_sum = 0.0_f64;
        let mut cur_f = 2.0 * PI * freq;
        let mut cur_a = 1.0_f64;
        for _ in 0..n_oct {
            for _ in 0..n_modes {
                let ang = rng.next_f64() * 2.0 * PI;
                let ph = rng.next_f64() * 2.0 * PI;
                modes.push((cur_a, cur_f * ang.cos(), cur_f * ang.sin(), ph));
                amp_sum += cur_a;
            }
            cur_f *= 2.0;
            cur_a *= 0.5;
        }
        let scale = if amp_sum > 0.0 {
            amplitude / (0.65 * amp_sum)
        } else {
            0.0
        };
        let dx = (x_range[1] - x_range[0]) / (nx - 1) as f64;
        let dy = (y_range[1] - y_range[0]) / (ny - 1) as f64;
        let mut heights = Vec::with_capacity(nx * ny);
        for ix in 0..nx {
            let x = if ix + 1 == nx {
                x_range[1]
            } else {
                x_range[0] + ix as f64 * dx
            };
            for iy in 0..ny {
                let y = if iy + 1 == ny {
                    y_range[1]
                } else {
                    y_range[0] + iy as f64 * dy
                };
                let mut z = 0.0_f64;
                for &(a, kx, ky, ph) in &modes {
                    z += a * (kx * x + ky * y + ph).sin();
                }
                heights.push(z * scale);
            }
        }
        Self::from_grid(
            heights,
            nx,
            ny,
            x_range,
            y_range,
            0.0,
            interp,
            mat_id,
            None,
        )
    }

    /// Procedural stepping-stones terrain with recessed pits and hashed per-stone height jitter,
    /// matching `GridHeightFieldSDF.from_stepping_stones`.
    #[allow(clippy::too_many_arguments)]
    pub fn procedural_stepping_stones(
        nx: usize,
        ny: usize,
        x_range: [f64; 2],
        y_range: [f64; 2],
        stone_size: f64,
        gap_width: f64,
        pit_depth: f64,
        height_jitter: f64,
        seed: u64,
        mat_id: usize,
    ) -> Self {
        assert!(
            nx >= 2 && ny >= 2,
            "procedural_stepping_stones requires nx >= 2 && ny >= 2"
        );
        assert!(
            x_range[1] > x_range[0] && y_range[1] > y_range[0],
            "Invalid heightfield bounds x={x_range:?}, y={y_range:?}"
        );
        let pitch = (stone_size + gap_width).max(1e-6);
        let pit_z = -pit_depth.abs();
        let dx = (x_range[1] - x_range[0]) / (nx - 1) as f64;
        let dy = (y_range[1] - y_range[0]) / (ny - 1) as f64;
        let seed_i = seed as i64;
        let mut heights = Vec::with_capacity(nx * ny);
        for ix in 0..nx {
            let x = if ix + 1 == nx {
                x_range[1]
            } else {
                x_range[0] + ix as f64 * dx
            };
            let cell_x_f = (x / pitch).floor();
            let cell_x = cell_x_f as i64;
            let lx = x - cell_x_f * pitch;
            let in_x = lx <= stone_size;
            for iy in 0..ny {
                let y = if iy + 1 == ny {
                    y_range[1]
                } else {
                    y_range[0] + iy as f64 * dy
                };
                let cell_y_f = (y / pitch).floor();
                let cell_y = cell_y_f as i64;
                let ly = y - cell_y_f * pitch;
                if in_x && ly <= stone_size {
                    let hash = (cell_x.wrapping_mul(73_856_093)
                        ^ cell_y.wrapping_mul(19_349_663)
                        ^ seed_i.wrapping_mul(83_492_791))
                        & 0xFFFF;
                    let h = (hash as f64) / 65_535.0;
                    heights.push((2.0 * h - 1.0) * height_jitter);
                } else {
                    heights.push(pit_z);
                }
            }
        }
        Self::from_grid(
            heights,
            nx,
            ny,
            x_range,
            y_range,
            0.0,
            HeightFieldInterp::Bilinear,
            mat_id,
            None,
        )
    }

    /// Construct from MuJoCo `<hfield>` normalized elevations in `[0, 1]` and `size = [rx, ry, z_top, z_base]`.
    ///
    /// When `flip_rows` is `true` (MuJoCo XML `elevation` strings / PNG images), row `0` maps to `+y`
    /// and row `nrow - 1` maps to `-y` (matching `importers.py`: `arr[::-1, :].T`).
    /// When `flip_rows` is `false` (binary `.hfield` already ordered `-y` to `+y`), rows are transposed directly.
    #[allow(clippy::too_many_arguments)]
    pub fn from_mjcf_hfield(
        heights_norm: &[f64],
        nrow: usize,
        ncol: usize,
        size_4: [f64; 4],
        pos: Vec3,
        flip_rows: bool,
        interp: HeightFieldInterp,
        mat_id: usize,
    ) -> Self {
        assert!(
            nrow >= 2 && ncol >= 2,
            "from_mjcf_hfield requires nrow >= 2 && ncol >= 2 (got {nrow}x{ncol})"
        );
        let need = nrow * ncol;
        assert!(
            heights_norm.len() >= need,
            "heights_norm length {} < nrow * ncol ({need})",
            heights_norm.len()
        );
        let [rx, ry, z_top, _z_base] = size_4;
        assert!(
            rx > 0.0 && ry > 0.0,
            "MJCF hfield half-extents must be positive (got rx={rx}, ry={ry})"
        );
        let nx = ncol;
        let ny = nrow;
        let mut heights = vec![0.0_f64; need];
        for ix in 0..nx {
            for iy in 0..ny {
                let src_row = if flip_rows { nrow - 1 - iy } else { iy };
                heights[ix * ny + iy] = heights_norm[src_row * ncol + ix] * z_top;
            }
        }
        Self::from_grid(
            heights,
            nx,
            ny,
            [pos.x() - rx, pos.x() + rx],
            [pos.y() - ry, pos.y() + ry],
            pos.z(),
            interp,
            mat_id,
            None,
        )
    }

    /// Grid cell spacing along X.
    #[inline]
    pub fn dx(&self) -> f64 {
        (self.x_range[1] - self.x_range[0]).max(1e-12) / (self.nx - 1) as f64
    }

    /// Grid cell spacing along Y.
    #[inline]
    pub fn dy(&self) -> f64 {
        (self.y_range[1] - self.y_range[0]).max(1e-12) / (self.ny - 1) as f64
    }

    #[inline]
    fn idx(&self, ix: usize, iy: usize) -> usize {
        ix * self.ny + iy
    }

    #[inline]
    fn sample_clamped(&self, ix: isize, iy: isize) -> f64 {
        let cx = ix.clamp(0, (self.nx - 1) as isize) as usize;
        let cy = iy.clamp(0, (self.ny - 1) as isize) as usize;
        self.heights[self.idx(cx, cy)]
    }

    /// Evaluate interpolated relative height `zh`, analytical partial derivatives `(dh/dx, dh/dy)`,
    /// and nearest-node material ID at planar coordinates `(x, y)`.
    fn eval_height_grad_and_mat(&self, x: f64, y: f64) -> (f64, f64, f64, usize) {
        let [x0, x1] = self.x_range;
        let [y0, y1] = self.y_range;
        let span_x = (x1 - x0).max(1e-12);
        let span_y = (y1 - y0).max(1e-12);
        let dx = span_x / (self.nx - 1) as f64;
        let dy = span_y / (self.ny - 1) as f64;
        let in_x = x >= x0 && x <= x1;
        let in_y = y >= y0 && y <= y1;

        let fx = ((x - x0) / span_x).clamp(0.0, 1.0) * (self.nx - 1) as f64;
        let fy = ((y - y0) / span_y).clamp(0.0, 1.0) * (self.ny - 1) as f64;
        let ix = (fx.floor() as isize).clamp(0, (self.nx - 2) as isize) as usize;
        let iy = (fy.floor() as isize).clamp(0, (self.ny - 2) as isize) as usize;
        let tx = fx - ix as f64;
        let ty = fy - iy as f64;

        let (zh, hx_raw, hy_raw) = match self.interp {
            HeightFieldInterp::Bilinear => {
                let h00 = self.heights[self.idx(ix, iy)];
                let h10 = self.heights[self.idx(ix + 1, iy)];
                let h01 = self.heights[self.idx(ix, iy + 1)];
                let h11 = self.heights[self.idx(ix + 1, iy + 1)];
                let zh = (1.0 - tx) * (1.0 - ty) * h00
                    + tx * (1.0 - ty) * h10
                    + (1.0 - tx) * ty * h01
                    + tx * ty * h11;
                let hx = ((1.0 - ty) * (h10 - h00) + ty * (h11 - h01)) / dx;
                let hy = ((1.0 - tx) * (h01 - h00) + tx * (h11 - h10)) / dy;
                (zh, hx, hy)
            }
            HeightFieldInterp::Bicubic => {
                let (wx, dwx) = catmull_rom_weights(tx);
                let (wy, dwy) = catmull_rom_weights(ty);
                let ix_i = ix as isize;
                let iy_i = iy as isize;
                let mut zh = 0.0_f64;
                let mut hx_sum = 0.0_f64;
                let mut hy_sum = 0.0_f64;
                for a in 0..4 {
                    let ox = ix_i + a as isize - 1;
                    let wxa = wx[a];
                    let dwxa = dwx[a];
                    for b in 0..4 {
                        let oy = iy_i + b as isize - 1;
                        let hab = self.sample_clamped(ox, oy);
                        zh += (wxa * wy[b]) * hab;
                        hx_sum += (dwxa * wy[b]) * hab;
                        hy_sum += (wxa * dwy[b]) * hab;
                    }
                }
                (zh, hx_sum / dx, hy_sum / dy)
            }
        };

        let hx = if in_x { hx_raw } else { 0.0 };
        let hy = if in_y { hy_raw } else { 0.0 };
        let mat_id = match &self.mat_ids {
            Some(m) => {
                let jmx = ((fx + 0.5).floor() as isize).clamp(0, (self.nx - 1) as isize) as usize;
                let jmy = ((fy + 0.5).floor() as isize).clamp(0, (self.ny - 1) as isize) as usize;
                m[self.idx(jmx, jmy)]
            }
            None => self.default_mat_id,
        };
        (zh, hx, hy, mat_id)
    }

    /// Resolve nearest-node surface material ID at planar coordinates `(x, y)`.
    #[inline]
    pub fn material_at(&self, x: f64, y: f64) -> usize {
        match &self.mat_ids {
            Some(m) => {
                let span_x = (self.x_range[1] - self.x_range[0]).max(1e-12);
                let span_y = (self.y_range[1] - self.y_range[0]).max(1e-12);
                let fx = ((x - self.x_range[0]) / span_x).clamp(0.0, 1.0) * (self.nx - 1) as f64;
                let fy = ((y - self.y_range[0]) / span_y).clamp(0.0, 1.0) * (self.ny - 1) as f64;
                let jmx = ((fx + 0.5).floor() as isize).clamp(0, (self.nx - 1) as isize) as usize;
                let jmy = ((fy + 0.5).floor() as isize).clamp(0, (self.ny - 1) as isize) as usize;
                m[self.idx(jmx, jmy)]
            }
            None => self.default_mat_id,
        }
    }

    /// Sample exact world-space terrain elevation `z_offset + H(x, y)` and unit outward normal.
    #[inline]
    pub fn sample_height_and_normal(&self, x: f64, y: f64) -> (f64, Vec3) {
        let (zh, hx, hy, _mat) = self.eval_height_grad_and_mat(x, y);
        let inv_n = 1.0 / (1.0 + hx * hx + hy * hy).sqrt();
        let normal = Vec3::new(-hx * inv_n, -hy * inv_n, inv_n);
        (self.z_offset + zh, normal)
    }
}

impl SdfField for GridHeightFieldSdf {
    #[inline]
    fn query(&self, pos: Vec3) -> SdfQuery {
        let (zh, hx, hy, mat_id) = self.eval_height_grad_and_mat(pos.x(), pos.y());
        let inv_n = 1.0 / (1.0 + hx * hx + hy * hy).sqrt();
        let phi = (pos.z() - (self.z_offset + zh)) * inv_n;
        let normal = Vec3::new(-hx * inv_n, -hy * inv_n, inv_n);
        let inv_tx = 1.0 / (1.0 + hx * hx).sqrt();
        let tangent = Vec3::new(inv_tx, 0.0, hx * inv_tx);
        SdfQuery {
            phi,
            normal,
            arc_s: pos.x(),
            tangent,
            mat_id,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{finite_diff_gradient, MAT_BEKKER_SOFT_SOIL, MAT_CARPET, MAT_GRAVEL, MAT_HARD_FLOOR};

    #[test]
    fn test_bilinear_and_bicubic_normal_vs_finite_diff() {
        let terrain_fn = |x: f64, y: f64| {
            0.08 * (1.7 * x).sin() * (1.3 * y).cos() + 0.05 * x - 0.03 * y + 0.02 * (x * y)
        };
        let pts = [
            (-0.73, 0.41),
            (0.12, -0.58),
            (0.64, 0.37),
            (-0.22, -0.19),
            (0.88, -0.77),
        ];

        for interp in [HeightFieldInterp::Bilinear, HeightFieldInterp::Bicubic] {
            let hf = GridHeightFieldSdf::from_fn(
                17,
                15,
                [-1.5, 1.5],
                [-1.2, 1.2],
                0.05,
                interp,
                MAT_HARD_FLOOR,
                terrain_fn,
            );
            for &(x, y) in &pts {
                let (z_surf, n_surf) = hf.sample_height_and_normal(x, y);
                assert!((n_surf.norm() - 1.0).abs() < 1e-13);

                // On the surface z = z_surf, curvature correction vanishes so grad(phi) == normal to ~1e-9.
                let p_surf = Vec3::new(x, y, z_surf);
                let q = hf.query(p_surf);
                assert!(q.phi.abs() < 1e-14);
                assert!((q.normal - n_surf).norm() < 1e-14);
                assert!((q.tangent.norm() - 1.0).abs() < 1e-13);
                assert!(q.tangent.dot(q.normal).abs() < 1e-13);
                let fd = finite_diff_gradient(&hf, p_surf, 1e-6);
                let err = (q.normal - fd).norm();
                assert!(
                    err < 1e-6,
                    "{interp:?} normal vs FD mismatch at ({x}, {y}): err={err:.3e}, analytic={:?}, fd={:?}",
                    q.normal,
                    fd
                );
                assert!(
                    (q.normal - fd.normalized()).norm() < 1e-6,
                    "{interp:?} normalized FD mismatch at ({x}, {y})"
                );

                // Also verify exact height partial derivatives against central FD of height alone.
                let eps = 1e-6;
                let hx_fd = (hf.sample_height_and_normal(x + eps, y).0
                    - hf.sample_height_and_normal(x - eps, y).0)
                    / (2.0 * eps);
                let hy_fd = (hf.sample_height_and_normal(x, y + eps).0
                    - hf.sample_height_and_normal(x, y - eps).0)
                    / (2.0 * eps);
                let n_fd = Vec3::new(-hx_fd, -hy_fd, 1.0).normalized();
                assert!(
                    (n_surf - n_fd).norm() < 1e-6,
                    "{interp:?} height-slope FD mismatch at ({x}, {y})"
                );
            }
        }

        // Pure planar ramp: off-surface 3D finite_diff_gradient matches analytic normal everywhere.
        for interp in [HeightFieldInterp::Bilinear, HeightFieldInterp::Bicubic] {
            let ramp = GridHeightFieldSdf::from_fn(
                9,
                9,
                [-2.0, 2.0],
                [-2.0, 2.0],
                -0.1,
                interp,
                MAT_CARPET,
                |x, y| 0.25 * x - 0.15 * y,
            );
            let p_off = Vec3::new(0.37, -0.44, 0.85);
            let qr = ramp.query(p_off);
            let fdr = finite_diff_gradient(&ramp, p_off, 1e-6);
            assert!(
                (qr.normal - fdr).norm() < 1e-7,
                "{interp:?} ramp off-surface FD mismatch: {:?} vs {:?}",
                qr.normal,
                fdr
            );
            let expected_n = Vec3::new(-0.25, 0.15, 1.0).normalized();
            assert!((qr.normal - expected_n).norm() < 1e-12);
        }
    }

    #[test]
    fn test_bicubic_c1_continuity_and_per_cell_materials() {
        let mut hf = GridHeightFieldSdf::from_fn(
            11,
            11,
            [0.0, 2.0],
            [0.0, 2.0],
            0.0,
            HeightFieldInterp::Bicubic,
            MAT_HARD_FLOOR,
            |x, y| 0.1 * (2.5 * x).sin() + 0.07 * (3.1 * y).cos() + 0.03 * x * y,
        );
        // Check C1 continuity across internal grid lines x = 0.6 (ix = 3), y = 1.0 (iy = 5)
        let eps = 1e-7;
        let (zl, nl) = hf.sample_height_and_normal(0.6 - eps, 1.05);
        let (zr, nr) = hf.sample_height_and_normal(0.6 + eps, 1.05);
        assert!((zl - zr).abs() < 1e-6);
        assert!((nl - nr).norm() < 1e-5);

        let (zb, nb) = hf.sample_height_and_normal(0.75, 1.0 - eps);
        let (zt, nt) = hf.sample_height_and_normal(0.75, 1.0 + eps);
        assert!((zb - zt).abs() < 1e-6);
        assert!((nb - nt).norm() < 1e-5);

        // Exact clamping outside bounds yields zero derivative along clamped axis
        let q_out = hf.query(Vec3::new(3.5, 1.0, 0.5));
        assert!(q_out.normal.x().abs() < 1e-14);
        assert!(q_out.phi.is_finite());

        // Per-node material IDs
        let mut mats = vec![MAT_HARD_FLOOR; 11 * 11];
        mats[2 * 11 + 4] = MAT_GRAVEL;
        hf = hf.with_mat_ids(mats);
        assert_eq!(hf.material_at(0.4, 0.8), MAT_GRAVEL);
        assert_eq!(hf.query(Vec3::new(0.4, 0.8, 0.2)).mat_id, MAT_GRAVEL);
        assert_eq!(hf.material_at(1.6, 1.6), MAT_HARD_FLOOR);
    }

    #[test]
    fn test_procedural_stairs_perlin_and_stepping_stones() {
        // Ascending stairs
        let stairs = GridHeightFieldSdf::procedural_stairs(
            61,
            5,
            [0.0, 3.0],
            [-0.5, 0.5],
            0.5,
            0.08,
            1.0,
            true,
            MAT_HARD_FLOOR,
        );
        let (z_flat, _) = stairs.sample_height_and_normal(0.4, 0.0);
        let (z_step1, _) = stairs.sample_height_and_normal(1.6, 0.0);
        let (z_step2, _) = stairs.sample_height_and_normal(2.2, 0.0);
        assert!(z_flat.abs() < 1e-12);
        assert!((z_step1 - 0.08).abs() < 1e-12);
        assert!((z_step2 - 0.16).abs() < 1e-12);

        // Descending stairs
        let stairs_down = GridHeightFieldSdf::procedural_stairs(
            61,
            5,
            [0.0, 3.0],
            [-0.5, 0.5],
            0.5,
            0.08,
            1.0,
            false,
            MAT_HARD_FLOOR,
        );
        assert!((stairs_down.sample_height_and_normal(2.2, 0.0).0 + 0.16).abs() < 1e-12);

        // Rough Perlin terrain: deterministic, bounded, non-flat, C1 bicubic
        let amp = 0.06;
        let perlin_a = GridHeightFieldSdf::procedural_perlin_terrain(
            25,
            25,
            [-2.0, 2.0],
            [-2.0, 2.0],
            amp,
            4,
            0.8,
            42,
            HeightFieldInterp::Bicubic,
            MAT_BEKKER_SOFT_SOIL,
        );
        let perlin_b = GridHeightFieldSdf::procedural_perlin_terrain(
            25,
            25,
            [-2.0, 2.0],
            [-2.0, 2.0],
            amp,
            4,
            0.8,
            42,
            HeightFieldInterp::Bicubic,
            MAT_BEKKER_SOFT_SOIL,
        );
        assert_eq!(perlin_a.heights, perlin_b.heights);
        let h_max = perlin_a.heights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let h_min = perlin_a.heights.iter().copied().fold(f64::INFINITY, f64::min);
        assert!(h_max - h_min > 1e-3, "perlin terrain must be non-flat");
        assert!(h_max <= amp / 0.65 + 1e-12 && h_min >= -amp / 0.65 - 1e-12);
        let (zp, np) = perlin_a.sample_height_and_normal(0.33, -0.47);
        let fdp = finite_diff_gradient(&perlin_a, Vec3::new(0.33, -0.47, zp), 1e-6);
        assert!((np - fdp).norm() < 1e-6);

        // Stepping stones: stone tops within [-jitter, +jitter], gaps at -pit_depth
        let jitter = 0.03;
        let pit_depth = 0.25;
        let stones = GridHeightFieldSdf::procedural_stepping_stones(
            101,
            101,
            [0.0, 2.0],
            [0.0, 2.0],
            0.25,
            0.15,
            pit_depth,
            jitter,
            7,
            MAT_HARD_FLOOR,
        );
        for &h in &stones.heights {
            let in_stone_band = h >= -jitter - 1e-12 && h <= jitter + 1e-12;
            let in_pit = (h + pit_depth).abs() < 1e-12;
            assert!(in_stone_band || in_pit, "unexpected stepping-stone height {h}");
        }
        // (0.10, 0.10) is inside the first stone; (0.32, 0.32) is inside the gap pit
        let z_stone = stones.sample_height_and_normal(0.10, 0.10).0;
        let z_pit = stones.sample_height_and_normal(0.32, 0.32).0;
        assert!(z_stone >= -jitter - 1e-12 && z_stone <= jitter + 1e-12);
        assert!((z_pit + pit_depth).abs() < 1e-12);
    }

    #[test]
    fn test_from_mjcf_hfield_orientation_and_scale() {
        // XML rows run top-to-bottom (+y to -y): row 0 (+y) = [0.0, 0.5, 1.0], row 1 (-y) = [0.0, 0.0, 0.0]
        let elev_norm = [0.0, 0.5, 1.0, 0.0, 0.0, 0.0];
        let hf = GridHeightFieldSdf::from_mjcf_hfield(
            &elev_norm,
            2,
            3,
            [2.0, 1.0, 0.8, 0.1],
            Vec3::new(1.0, -0.5, 0.2),
            true,
            HeightFieldInterp::Bilinear,
            MAT_GRAVEL,
        );
        assert_eq!(hf.nx, 3);
        assert_eq!(hf.ny, 2);
        assert_eq!(hf.x_range, [-1.0, 3.0]);
        assert_eq!(hf.y_range, [-1.5, 0.5]);
        assert!((hf.sample_height_and_normal(3.0, 0.5).0 - 1.0).abs() < 1e-12); // +x, +y -> 0.2 + 1.0 * 0.8
        assert!((hf.sample_height_and_normal(3.0, -1.5).0 - 0.2).abs() < 1e-12); // +x, -y -> 0.2 + 0.0
        assert!((hf.sample_height_and_normal(1.0, 0.5).0 - 0.6).abs() < 1e-12); //  0, +y -> 0.2 + 0.5 * 0.8
    }
}
