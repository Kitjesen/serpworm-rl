//! Pure-Pursuit + Stanley + curvature-feedforward path tracker (zero dependencies).
//!
//! Matches `serpworm.control.path_tracker` formulas and sign conventions:
//! - Robot facing `-X` (`psi = pi`) has plate 11 as head and plate 0 as tail.
//! - Right-handed `+Z` yaw rate `wz > 0` turns counter-clockwise (from `-X` toward `-Y`).

use std::f64::consts::PI;

#[inline]
pub fn wrap_pi(angle: f64) -> f64 {
    let mut a = (angle + PI) % (2.0 * PI);
    if a < 0.0 {
        a += 2.0 * PI;
    }
    a - PI
}

/// Uniformly arc-length-parameterized 2D reference trajectory.
#[derive(Clone, Debug)]
pub struct PresetPath {
    pub name: String,
    pub waypoints: Vec<[f64; 2]>,
    pub arc_s: Vec<f64>,
    pub tangents: Vec<[f64; 2]>,
    pub curvature: Vec<f64>,
    pub closed: bool,
    pub ds: f64,
}

impl PresetPath {
    #[inline]
    pub fn total_length_m(&self) -> f64 {
        self.arc_s.last().copied().unwrap_or(0.0)
    }
}

fn resample_polyline(points: &[[f64; 2]], ds: f64, closed: bool) -> Result<Vec<[f64; 2]>, String> {
    if points.len() < 2 {
        return Err("Expected at least 2 waypoints".to_string());
    }
    let mut raw: Vec<[f64; 2]> = Vec::with_capacity(points.len() + 1);
    raw.push(points[0]);
    for p in &points[1..] {
        let prev = raw.last().unwrap();
        let d = ((p[0] - prev[0]).powi(2) + (p[1] - prev[1]).powi(2)).sqrt();
        if d > 1e-7 {
            raw.push(*p);
        }
    }
    if closed {
        let d_close = ((raw[0][0] - raw.last().unwrap()[0]).powi(2)
            + (raw[0][1] - raw.last().unwrap()[1]).powi(2))
        .sqrt();
        if d_close > 1e-6 {
            raw.push(raw[0]);
        }
    }
    if raw.len() < 2 {
        return Err("Waypoints collapsed to fewer than 2 distinct points".to_string());
    }

    let mut s_raw = Vec::with_capacity(raw.len());
    s_raw.push(0.0_f64);
    for i in 1..raw.len() {
        let d = ((raw[i][0] - raw[i - 1][0]).powi(2) + (raw[i][1] - raw[i - 1][1]).powi(2)).sqrt();
        s_raw.push(s_raw[i - 1] + d);
    }
    let total_len = *s_raw.last().unwrap();
    let mut n_samples = ((total_len / ds.max(1e-3)).round() as usize + 1).max(2);
    if closed && n_samples > 2 {
        n_samples -= 1;
    }

    let denom = if closed {
        n_samples as f64
    } else {
        (n_samples - 1) as f64
    };
    let mut out = Vec::with_capacity(n_samples);
    let mut seg = 0usize;
    for k in 0..n_samples {
        let s = if !closed && k == n_samples - 1 {
            total_len
        } else {
            total_len * (k as f64) / denom
        };
        while seg + 2 < s_raw.len() && s_raw[seg + 1] < s {
            seg += 1;
        }
        let s0 = s_raw[seg];
        let s1 = s_raw[seg + 1];
        let t = if s1 > s0 + 1e-12 {
            ((s - s0) / (s1 - s0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        out.push([
            raw[seg][0] + t * (raw[seg + 1][0] - raw[seg][0]),
            raw[seg][1] + t * (raw[seg + 1][1] - raw[seg][1]),
        ]);
    }
    Ok(out)
}

pub fn round_polyline_corners(
    points: &[[f64; 2]],
    corner_radius: f64,
    arc_pts: usize,
) -> Vec<[f64; 2]> {
    if corner_radius <= 1e-4 || points.len() < 3 {
        return points.to_vec();
    }
    let mut out = Vec::with_capacity(points.len() * arc_pts.max(4));
    out.push(points[0]);
    for i in 1..(points.len() - 1) {
        let p_prev = points[i - 1];
        let p_cur = points[i];
        let p_next = points[i + 1];
        let v_in = [p_cur[0] - p_prev[0], p_cur[1] - p_prev[1]];
        let v_out = [p_next[0] - p_cur[0], p_next[1] - p_cur[1]];
        let l_in = (v_in[0] * v_in[0] + v_in[1] * v_in[1]).sqrt();
        let l_out = (v_out[0] * v_out[0] + v_out[1] * v_out[1]).sqrt();
        if l_in < 1e-6 || l_out < 1e-6 {
            out.push(p_cur);
            continue;
        }
        let u_in = [v_in[0] / l_in, v_in[1] / l_in];
        let u_out = [v_out[0] / l_out, v_out[1] / l_out];
        let cos_turn = (u_in[0] * u_out[0] + u_in[1] * u_out[1]).clamp(-1.0, 1.0);
        let turn = cos_turn.acos();
        if turn < 0.08 || turn > PI - 0.08 {
            out.push(p_cur);
            continue;
        }
        let half_tan = (0.5 * turn).tan();
        let trim = (corner_radius * half_tan).min(0.45 * l_in.min(l_out));
        let r_eff = trim / half_tan.max(1e-6);
        let p_start = [p_cur[0] - u_in[0] * trim, p_cur[1] - u_in[1] * trim];
        let p_end = [p_cur[0] + u_out[0] * trim, p_cur[1] + u_out[1] * trim];
        let cross_z = u_in[0] * u_out[1] - u_in[1] * u_out[0];
        let sgn = if cross_z >= 0.0 { 1.0 } else { -1.0 };
        let n_in = [-sgn * u_in[1], sgn * u_in[0]];
        let center = [p_start[0] + n_in[0] * r_eff, p_start[1] + n_in[1] * r_eff];
        let a0 = (p_start[1] - center[1]).atan2(p_start[0] - center[0]);
        let a1 = (p_end[1] - center[1]).atan2(p_end[0] - center[0]);
        let da = wrap_pi(a1 - a0);
        let n_arc = arc_pts.max(4);
        for k in 0..n_arc {
            let frac = (k as f64) / ((n_arc - 1) as f64);
            let a = a0 + frac * da;
            out.push([center[0] + r_eff * a.cos(), center[1] + r_eff * a.sin()]);
        }
    }
    out.push(points[points.len() - 1]);
    out
}

pub fn path_from_waypoints_rounded(
    points: &[[f64; 2]],
    name: &str,
    ds: f64,
    closed: bool,
    corner_radius: f64,
    smooth_kappa_window: usize,
) -> Result<PresetPath, String> {
    if corner_radius > 0.0 && !closed {
        let rounded = round_polyline_corners(points, corner_radius, 12);
        path_from_waypoints(&rounded, name, ds, closed, smooth_kappa_window)
    } else {
        path_from_waypoints(points, name, ds, closed, smooth_kappa_window)
    }
}

pub fn path_from_waypoints(
    points: &[[f64; 2]],
    name: &str,
    ds: f64,
    closed: bool,
    smooth_kappa_window: usize,
) -> Result<PresetPath, String> {
    let wp = resample_polyline(points, ds, closed)?;
    let m = wp.len();
    let mut arc_s = vec![0.0_f64; m];
    let mut t_raw = vec![[0.0_f64; 2]; m];

    if closed {
        for i in 0..m {
            let ip = (i + 1) % m;
            let im = (i + m - 1) % m;
            let dn = [wp[ip][0] - wp[i][0], wp[ip][1] - wp[i][1]];
            if i + 1 < m {
                arc_s[i + 1] = arc_s[i] + (dn[0] * dn[0] + dn[1] * dn[1]).sqrt();
            }
            t_raw[i] = [wp[ip][0] - wp[im][0], wp[ip][1] - wp[im][1]];
        }
    } else {
        for i in 1..m {
            let dx = wp[i][0] - wp[i - 1][0];
            let dy = wp[i][1] - wp[i - 1][1];
            arc_s[i] = arc_s[i - 1] + (dx * dx + dy * dy).sqrt();
        }
        t_raw[0] = [wp[1][0] - wp[0][0], wp[1][1] - wp[0][1]];
        for i in 1..(m - 1) {
            t_raw[i] = [wp[i + 1][0] - wp[i - 1][0], wp[i + 1][1] - wp[i - 1][1]];
        }
        t_raw[m - 1] = [wp[m - 1][0] - wp[m - 2][0], wp[m - 1][1] - wp[m - 2][1]];
    }

    let mut tangents = Vec::with_capacity(m);
    let mut psi = Vec::with_capacity(m);
    for t in &t_raw {
        let nrm = (t[0] * t[0] + t[1] * t[1]).sqrt().max(1e-9);
        let u = [t[0] / nrm, t[1] / nrm];
        tangents.push(u);
        psi.push(u[1].atan2(u[0]));
    }
    for i in 1..m {
        let d = wrap_pi(psi[i] - psi[i - 1]);
        psi[i] = psi[i - 1] + d;
    }

    let mut dpsi = vec![0.0_f64; m];
    if closed {
        let d2 = (2.0 * ds).max(1e-6);
        for i in 0..m {
            let ip = (i + 1) % m;
            let im = (i + m - 1) % m;
            dpsi[i] = wrap_pi(psi[ip] - psi[im]) / d2;
        }
    } else if m >= 2 {
        dpsi[0] = (psi[1] - psi[0]) / (arc_s[1] - arc_s[0]).max(1e-6);
        for i in 1..(m - 1) {
            dpsi[i] = (psi[i + 1] - psi[i - 1]) / (arc_s[i + 1] - arc_s[i - 1]).max(1e-6);
        }
        dpsi[m - 1] = (psi[m - 1] - psi[m - 2]) / (arc_s[m - 1] - arc_s[m - 2]).max(1e-6);
    }

    let curvature = if smooth_kappa_window > 1 && m >= smooth_kappa_window {
        let k = smooth_kappa_window | 1;
        let pad = (k / 2) as isize;
        let mut sm = vec![0.0_f64; m];
        for i in 0..m {
            let mut sum = 0.0_f64;
            for j in -pad..=pad {
                let idx = if closed {
                    ((i as isize + j).rem_euclid(m as isize)) as usize
                } else {
                    (i as isize + j).clamp(0, (m - 1) as isize) as usize
                };
                sum += dpsi[idx];
            }
            sm[i] = sum / (k as f64);
        }
        sm
    } else {
        dpsi
    };

    Ok(PresetPath {
        name: name.to_string(),
        waypoints: wp,
        arc_s,
        tangents,
        curvature,
        closed,
        ds,
    })
}

pub fn make_straight_path(
    length_m: f64,
    start_x: f64,
    start_y: f64,
    ds: f64,
) -> Result<PresetPath, String> {
    let pts = [[start_x, start_y], [start_x - length_m, start_y]];
    path_from_waypoints(&pts, "straight", ds, false, 9)
}

pub fn make_scurve_path(
    length_m: f64,
    amplitude_m: f64,
    cycles: f64,
    start_x: f64,
    start_y: f64,
    ds: f64,
) -> Result<PresetPath, String> {
    let n = 240usize;
    let mut pts = Vec::with_capacity(n);
    for i in 0..n {
        let u = (i as f64) / ((n - 1) as f64);
        let x = start_x - u * length_m;
        let ease = 0.5 * (1.0 - (PI * (u / 0.20).min(1.0)).cos());
        let y = start_y + amplitude_m * (2.0 * PI * cycles * u).sin() * ease;
        pts.push([x, y]);
    }
    path_from_waypoints(&pts, "scurve", ds, false, 9)
}

pub fn make_uturn_path(
    straight_m: f64,
    radius_m: f64,
    turn_sgn: f64,
    start_x: f64,
    start_y: f64,
    ds: f64,
) -> Result<PresetPath, String> {
    let sgn = if turn_sgn >= 0.0 { 1.0 } else { -1.0 };
    let xb = start_x - straight_m;
    let cy = start_y + sgn * radius_m;
    let mut pts = vec![[start_x, start_y], [xb, start_y]];
    for i in 1..=71 {
        let a = PI * (i as f64) / 71.0;
        pts.push([xb - radius_m * a.sin(), cy - sgn * radius_m * a.cos()]);
    }
    pts.push([start_x, start_y + 2.0 * sgn * radius_m]);
    path_from_waypoints(&pts, "uturn", ds, false, 9)
}

pub fn make_circle_path(
    radius_m: f64,
    turn_sgn: f64,
    start_x: f64,
    start_y: f64,
    ds: f64,
) -> Result<PresetPath, String> {
    let sgn = if turn_sgn >= 0.0 { 1.0 } else { -1.0 };
    let cy = start_y + sgn * radius_m;
    let mut pts = Vec::with_capacity(360);
    for i in 0..360 {
        let a = 2.0 * PI * (i as f64) / 360.0;
        pts.push([start_x - radius_m * a.sin(), cy - sgn * radius_m * a.cos()]);
    }
    path_from_waypoints(&pts, "circle", ds, true, 9)
}

pub fn make_figure8_path(
    radius_m: f64,
    start_x: f64,
    start_y: f64,
    ds: f64,
) -> Result<PresetPath, String> {
    let mut pts = Vec::with_capacity(360);
    for i in 0..180 {
        let a = 2.0 * PI * (i as f64) / 180.0;
        pts.push([start_x - radius_m * a.sin(), start_y + radius_m * (1.0 - a.cos())]);
    }
    for i in 0..180 {
        let a = 2.0 * PI * (i as f64) / 180.0;
        pts.push([start_x - radius_m * a.sin(), start_y - radius_m * (1.0 - a.cos())]);
    }
    path_from_waypoints(&pts, "figure8", ds, true, 9)
}

pub fn make_z_path(
    arm_in_m: f64,
    mid_m: f64,
    arm_out_m: f64,
    turn_sgn: f64,
    corner_radius: f64,
    start_x: f64,
    start_y: f64,
    ds: f64,
) -> Result<PresetPath, String> {
    let sgn = if turn_sgn >= 0.0 { 1.0 } else { -1.0 };
    let xc = start_x - arm_in_m;
    let pts = [
        [start_x, start_y],
        [xc, start_y],
        [xc, start_y + sgn * mid_m],
        [xc - arm_out_m, start_y + sgn * mid_m],
    ];
    path_from_waypoints_rounded(&pts, "z_path", ds, false, corner_radius, 9)
}

/// Front-weighted 2D pose `(pos_xy, heading_psi)` from 12 plate transforms `[f64; 7]`.
pub fn robot_pose_2d_12_ex(
    plate_x: &[[f64; 7]; 12],
    head_weight: f64,
    front_heading_weight: f64,
) -> ([f64; 2], f64) {
    let p_head = [plate_x[11][0], plate_x[11][1]];
    let mut p_mid = [0.0_f64; 2];
    for p in plate_x.iter() {
        p_mid[0] += p[0];
        p_mid[1] += p[1];
    }
    p_mid[0] /= 12.0;
    p_mid[1] /= 12.0;
    let pos = [
        head_weight * p_head[0] + (1.0 - head_weight) * p_mid[0],
        head_weight * p_head[1] + (1.0 - head_weight) * p_mid[1],
    ];
    let ff = [p_head[0] - plate_x[8][0], p_head[1] - plate_x[8][1]];
    let fb = [p_head[0] - plate_x[0][0], p_head[1] - plate_x[0][1]];
    let nf = (ff[0] * ff[0] + ff[1] * ff[1]).sqrt().max(1e-9);
    let nb = (fb[0] * fb[0] + fb[1] * fb[1]).sqrt().max(1e-9);
    let fw = front_heading_weight.clamp(0.0, 1.0);
    let fwd = [
        fw * (ff[0] / nf) + (1.0 - fw) * (fb[0] / nb),
        fw * (ff[1] / nf) + (1.0 - fw) * (fb[1] / nb),
    ];
    let psi = fwd[1].atan2(fwd[0]);
    (pos, psi)
}

/// Front-weighted 2D pose `(pos_xy, heading_psi)` from 12 plate transforms `[f64; 7]`.
pub fn robot_pose_2d_12(plate_x: &[[f64; 7]; 12], head_weight: f64) -> ([f64; 2], f64) {
    robot_pose_2d_12_ex(plate_x, head_weight, 0.55)
}

#[derive(Clone, Debug)]
pub struct PathTrackerConfig {
    pub vx_nom_m_s: f64,
    pub vx_min_m_s: f64,
    pub wz_max_rad_s: f64,
    pub lookahead_m: f64,
    pub k_psi: f64,
    pub k_cte: f64,
    pub k_ff: f64,
    pub k_curv_slow: f64,
    pub search_back_m: f64,
    pub search_fwd_m: f64,
    pub goal_tol_m: f64,
    pub stop_at_goal: bool,
    pub head_weight: f64,
    pub front_heading_weight: f64,
    pub heading_filter_tau_s: f64,
    pub cmd_filter_tau_s: f64,
}

impl Default for PathTrackerConfig {
    fn default() -> Self {
        Self::v2_default()
    }
}

impl PathTrackerConfig {
    pub fn v2_default() -> Self {
        Self {
            vx_nom_m_s: 0.16,
            vx_min_m_s: 0.10,
            wz_max_rad_s: 0.30,
            lookahead_m: 0.28,
            k_psi: 0.80,
            k_cte: 0.95,
            k_ff: 0.95,
            k_curv_slow: 0.12,
            search_back_m: 0.15,
            search_fwd_m: 0.85,
            goal_tol_m: 0.10,
            stop_at_goal: true,
            head_weight: 0.0,
            front_heading_weight: 0.0,
            heading_filter_tau_s: 0.25,
            cmd_filter_tau_s: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PathDiag {
    pub cte_m: f64,
    pub heading_err_rad: f64,
    pub lookahead_heading_err_rad: f64,
    pub arc_s_m: f64,
    pub progress_pct: f64,
    pub arrived: bool,
    pub lookahead_x: f64,
    pub lookahead_y: f64,
}

pub struct PathTracker {
    pub path: PresetPath,
    pub cfg: PathTrackerConfig,
    idx: usize,
    initialized: bool,
    laps: usize,
    pub arrived: bool,
    filt_fwd: Option<[f64; 2]>,
    filt_cmd: Option<[f64; 2]>,
}

impl PathTracker {
    pub fn new(path: PresetPath, cfg: PathTrackerConfig) -> Self {
        Self {
            path,
            cfg,
            idx: 0,
            initialized: false,
            laps: 0,
            arrived: false,
            filt_fwd: None,
            filt_cmd: None,
        }
    }

    pub fn reset(&mut self) {
        self.idx = 0;
        self.initialized = false;
        self.laps = 0;
        self.arrived = false;
        self.filt_fwd = None;
        self.filt_cmd = None;
    }

    fn find_nearest_index(&mut self, xy: [f64; 2]) -> usize {
        let wp = &self.path.waypoints;
        let m = wp.len();
        if !self.initialized {
            let mut best_i = 0usize;
            let mut best_d2 = f64::INFINITY;
            for (i, p) in wp.iter().enumerate() {
                let d2 = (p[0] - xy[0]).powi(2) + (p[1] - xy[1]).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_i = i;
                }
            }
            self.idx = best_i;
            self.initialized = true;
            return best_i;
        }

        let ds = self.path.ds.max(1e-4);
        let n_back = ((self.cfg.search_back_m / ds).round() as isize).max(2);
        let n_fwd = ((self.cfg.search_fwd_m / ds).round() as isize).max(4);
        if self.path.closed {
            let mut best_i = self.idx;
            let mut best_d2 = f64::INFINITY;
            for off in -n_back..=n_fwd {
                let cand = ((self.idx as isize + off).rem_euclid(m as isize)) as usize;
                let p = wp[cand];
                let d2 = (p[0] - xy[0]).powi(2) + (p[1] - xy[1]).powi(2);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_i = cand;
                }
            }
            if self.idx > (m * 3) / 4 && best_i < m / 4 {
                self.laps += 1;
            } else if self.idx < m / 4 && best_i > (m * 3) / 4 {
                self.laps = self.laps.saturating_sub(1);
            }
            self.idx = best_i;
            return best_i;
        }

        let lo = (self.idx as isize - n_back).max(0) as usize;
        let hi = (self.idx as isize + n_fwd + 1).min(m as isize) as usize;
        let mut best_i = lo;
        let mut best_d2 = f64::INFINITY;
        for cand in lo..hi {
            let p = wp[cand];
            let d2 = (p[0] - xy[0]).powi(2) + (p[1] - xy[1]).powi(2);
            if d2 < best_d2 {
                best_d2 = d2;
                best_i = cand;
            }
        }
        self.idx = best_i;
        best_i
    }

    pub fn step_dt(&mut self, xy: [f64; 2], psi_raw: f64, dt_s: f64) -> ([f64; 3], PathDiag) {
        if !(xy[0].is_finite() && xy[1].is_finite() && psi_raw.is_finite() && dt_s.is_finite()) {
            let safe_idx = self.idx.min(self.path.waypoints.len().saturating_sub(1));
            let lx = self.path.waypoints.get(safe_idx).map(|p| p[0]).unwrap_or(0.0);
            let ly = self.path.waypoints.get(safe_idx).map(|p| p[1]).unwrap_or(0.0);
            let arc_s = self.path.arc_s.get(safe_idx).copied().unwrap_or(0.0);
            return (
                [0.0, 0.0, 1.0],
                PathDiag {
                    cte_m: 0.0,
                    heading_err_rad: 0.0,
                    lookahead_heading_err_rad: 0.0,
                    arc_s_m: arc_s,
                    progress_pct: 0.0,
                    arrived: self.arrived,
                    lookahead_x: lx,
                    lookahead_y: ly,
                },
            );
        }
        let psi = if self.cfg.heading_filter_tau_s > 1e-6 {
            let v_raw = [psi_raw.cos(), psi_raw.sin()];
            let mut filt = match self.filt_fwd {
                Some(prev) => {
                    let a_h = 1.0 - (-dt_s.max(1e-4) / self.cfg.heading_filter_tau_s).exp();
                    [
                        (1.0 - a_h) * prev[0] + a_h * v_raw[0],
                        (1.0 - a_h) * prev[1] + a_h * v_raw[1],
                    ]
                }
                None => v_raw,
            };
            let fn_norm = (filt[0] * filt[0] + filt[1] * filt[1]).sqrt();
            if fn_norm < 1e-6 {
                filt = v_raw;
            } else {
                filt[0] /= fn_norm;
                filt[1] /= fn_norm;
            }
            self.filt_fwd = Some(filt);
            filt[1].atan2(filt[0])
        } else {
            psi_raw
        };
        let m = self.path.waypoints.len();
        let idx = self.find_nearest_index(xy);
        let mut near_xy = self.path.waypoints[idx];
        let t_near = self.path.tangents[idx];
        let mut s_now = self.path.arc_s[idx];
        let mut past_end = 0.0_f64;
        if !self.path.closed && idx == m - 1 {
            let proj = (xy[0] - near_xy[0]) * t_near[0] + (xy[1] - near_xy[1]) * t_near[1];
            if proj > 0.0 {
                past_end = proj;
                near_xy = [near_xy[0] + proj * t_near[0], near_xy[1] + proj * t_near[1]];
                s_now = self.path.total_length_m() + proj;
            }
        }
        let dx_n = xy[0] - near_xy[0];
        let dy_n = xy[1] - near_xy[1];
        let cte = t_near[0] * dy_n - t_near[1] * dx_n;

        let total_len = self.path.total_length_m();
        let s_rem = (total_len - s_now).max(0.0);
        let goal_xy = self.path.waypoints[m - 1];
        let dist_goal = ((xy[0] - goal_xy[0]).powi(2) + (xy[1] - goal_xy[1]).powi(2)).sqrt();
        let tail_points = ((0.20 / self.path.ds.max(1e-4)).round() as usize).max(8);
        let near_end_idx = m.saturating_sub(tail_points);
        if !self.path.closed
            && self.cfg.stop_at_goal
            && dist_goal <= self.cfg.goal_tol_m
            && s_rem <= self.cfg.goal_tol_m.max(0.08)
            && cte.abs() <= self.cfg.goal_tol_m.max(0.15)
            && idx >= near_end_idx
        {
            self.arrived = true;
        }
        if self.arrived {
            return (
                [0.0, 0.0, 1.0],
                PathDiag {
                    cte_m: cte,
                    heading_err_rad: 0.0,
                    lookahead_heading_err_rad: 0.0,
                    arc_s_m: s_now,
                    progress_pct: 100.0,
                    arrived: true,
                    lookahead_x: goal_xy[0],
                    lookahead_y: goal_xy[1],
                },
            );
        }

        let step_look = ((self.cfg.lookahead_m / self.path.ds.max(1e-4)).round() as usize).max(1);
        let (look_xy, t_look, kappa_peak, kappa_look) = if self.path.closed {
            let idx_look = (idx + step_look) % m;
            let mut k_pk = 0.0_f64;
            for k in 0..=step_look {
                k_pk = k_pk.max(self.path.curvature[(idx + k) % m].abs());
            }
            (
                self.path.waypoints[idx_look],
                self.path.tangents[idx_look],
                k_pk,
                self.path.curvature[idx_look],
            )
        } else if past_end > 0.0 {
            let t_end = self.path.tangents[m - 1];
            (
                [
                    near_xy[0] + self.cfg.lookahead_m * t_end[0],
                    near_xy[1] + self.cfg.lookahead_m * t_end[1],
                ],
                t_end,
                0.0,
                0.0,
            )
        } else if idx + step_look >= m {
            let extra = (self.cfg.lookahead_m - s_rem).max(0.0);
            let t_end = self.path.tangents[m - 1];
            let mut k_pk = 0.0_f64;
            for k in idx..m {
                k_pk = k_pk.max(self.path.curvature[k].abs());
            }
            (
                [goal_xy[0] + extra * t_end[0], goal_xy[1] + extra * t_end[1]],
                t_end,
                k_pk,
                0.0,
            )
        } else {
            let idx_look = idx + step_look;
            let mut k_pk = 0.0_f64;
            for k in idx..=idx_look {
                k_pk = k_pk.max(self.path.curvature[k].abs());
            }
            (
                self.path.waypoints[idx_look],
                self.path.tangents[idx_look],
                k_pk,
                self.path.curvature[idx_look],
            )
        };

        let psi_pp = (look_xy[1] - xy[1]).atan2(look_xy[0] - xy[0]);
        let e_psi_pp = wrap_pi(psi_pp - psi);
        let psi_t = t_near[1].atan2(t_near[0]);
        let e_psi_tan = wrap_pi(psi_t - psi);
        let psi_l = t_look[1].atan2(t_look[0]);
        let e_psi_look = wrap_pi(psi_l - psi);
        let stanley_term = (-self.cfg.k_cte * cte).atan2(self.cfg.vx_nom_m_s.max(0.05));

        let kappa_near = if past_end > 0.0 {
            0.0
        } else {
            self.path.curvature[idx]
        };
        let kappa_ff = 0.55 * kappa_near + 0.45 * kappa_look;

        let cos_slow = e_psi_tan.abs().min(1.35).cos().max(0.55);
        let vx_curv = if kappa_peak > 1e-3 {
            0.90 * self.cfg.wz_max_rad_s / kappa_peak
        } else {
            self.cfg.vx_nom_m_s
        };
        let mut vx_cmd =
            self.cfg.vx_nom_m_s.min(vx_curv) * cos_slow / (1.0 + self.cfg.k_curv_slow * kappa_peak);
        if !self.path.closed && self.cfg.stop_at_goal && s_rem < 0.25 {
            vx_cmd = vx_cmd.min((self.cfg.vx_nom_m_s * (s_rem / 0.25)).max(self.cfg.vx_min_m_s));
        }
        vx_cmd = vx_cmd.clamp(self.cfg.vx_min_m_s, self.cfg.vx_nom_m_s);

        let wz_raw = self.cfg.k_psi * (0.35 * e_psi_pp + 0.65 * (e_psi_tan + stanley_term))
            + self.cfg.k_ff * vx_cmd * kappa_ff;
        let mut wz_cmd = wz_raw.clamp(-self.cfg.wz_max_rad_s, self.cfg.wz_max_rad_s);
        if self.cfg.cmd_filter_tau_s > 1e-6 {
            let filt = match self.filt_cmd {
                Some(prev) => {
                    let a_c = 1.0 - (-dt_s.max(1e-4) / self.cfg.cmd_filter_tau_s).exp();
                    [
                        (1.0 - a_c) * prev[0] + a_c * vx_cmd,
                        (1.0 - a_c) * prev[1] + a_c * wz_cmd,
                    ]
                }
                None => [vx_cmd, wz_cmd],
            };
            self.filt_cmd = Some(filt);
            vx_cmd = filt[0].clamp(self.cfg.vx_min_m_s, self.cfg.vx_nom_m_s);
            wz_cmd = filt[1].clamp(-self.cfg.wz_max_rad_s, self.cfg.wz_max_rad_s);
        }

        let prog = 100.0 * ((self.laps as f64) * total_len + s_now) / total_len.max(1e-6);
        (
            [vx_cmd, wz_cmd, 0.0],
            PathDiag {
                cte_m: cte,
                heading_err_rad: e_psi_tan,
                lookahead_heading_err_rad: e_psi_look,
                arc_s_m: s_now,
                progress_pct: prog,
                arrived: false,
                lookahead_x: look_xy[0],
                lookahead_y: look_xy[1],
            },
        )
    }

    pub fn step(&mut self, xy: [f64; 2], psi: f64) -> ([f64; 3], PathDiag) {
        self.step_dt(xy, psi, 0.06)
    }

    pub fn step_from_plates_12_dt(&mut self, plate_x: &[[f64; 7]; 12], dt_s: f64) -> ([f64; 3], PathDiag) {
        let (pos, psi) = robot_pose_2d_12_ex(plate_x, self.cfg.head_weight, self.cfg.front_heading_weight);
        self.step_dt(pos, psi, dt_s)
    }

    pub fn step_from_plates_12(&mut self, plate_x: &[[f64; 7]; 12]) -> ([f64; 3], PathDiag) {
        self.step_from_plates_12_dt(plate_x, 0.06)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rust_path_tracker_pose_and_stanley_sign() {
        let mut px = [[0.0_f64; 7]; 12];
        for i in 0..12 {
            // Tail (0) at x=0, Head (11) at x=-0.90 facing -X, shifted left to y=-0.08
            px[i][0] = -(i as f64) * (0.90 / 11.0);
            px[i][1] = -0.08;
            px[i][6] = 1.0;
        }
        let (pos, psi) = robot_pose_2d_12(&px, 0.35);
        assert!((pos[1] - (-0.08)).abs() < 1e-9);
        assert!(wrap_pi(psi - PI).abs() < 1e-9);

        let path = make_straight_path(2.0, -0.45, 0.0, 0.01).unwrap();
        let mut tr = PathTracker::new(path, PathTrackerConfig::v2_default());
        let (cmd, diag) = tr.step_from_plates_12(&px);
        assert!(diag.cte_m > 0.07, "left of -X path gives cte > 0, got {}", diag.cte_m);
        assert!(cmd[0] > 0.05 && cmd[2] == 0.0);
        assert!(cmd[1] < -0.05, "left of path must steer clockwise wz < 0, got {}", cmd[1]);
    }

    #[test]
    fn test_path_tracker_nan_guard_reverse_wrap_arrival_and_z_path() {
        // 1. Non-finite pose must leave tracker state unchanged
        let path_s = make_straight_path(2.0, 0.0, 0.0, 0.01).unwrap();
        let mut tr_s = PathTracker::new(path_s, PathTrackerConfig::v2_default());
        let (_, diag_ok) = tr_s.step_dt([-0.5, 0.02], PI, 0.02);
        let idx_before = tr_s.idx;
        let filt_before = tr_s.filt_fwd;
        let (cmd_nan, diag_nan) = tr_s.step_dt([f64::NAN, 0.0], PI, 0.02);
        assert_eq!(cmd_nan, [0.0, 0.0, 1.0]);
        assert!(!diag_nan.arrived);
        assert_eq!(tr_s.idx, idx_before);
        assert_eq!(tr_s.filt_fwd, filt_before);
        assert!(diag_ok.arc_s_m > 0.0);

        // 2. Strict open-path arrival latch must NOT fire far from goal even on a short path
        let path_short = make_straight_path(1.5, 0.0, 0.0, 0.01).unwrap();
        let mut tr_arr = PathTracker::new(path_short, PathTrackerConfig::v2_default());
        let (_, d_mid) = tr_arr.step_dt([-0.8, 0.0], PI, 0.02);
        assert!(!d_mid.arrived);
        let (_, d_far_y) = tr_arr.step_dt([-1.49, 0.35], PI, 0.02);
        assert!(!d_far_y.arrived);
        let (cmd_goal, d_goal) = tr_arr.step_dt([-1.48, 0.01], PI, 0.02);
        assert!(d_goal.arrived);
        assert_eq!(cmd_goal, [0.0, 0.0, 1.0]);

        // 3. Reverse wrap decrements lap count on closed circle
        let circ = make_circle_path(0.50, -1.0, 0.0, 0.0, 0.01).unwrap();
        let m = circ.waypoints.len();
        let mut tr_c = PathTracker::new(circ, PathTrackerConfig::v2_default());
        tr_c.initialized = true;
        tr_c.laps = 2;
        tr_c.idx = 1;
        let near_end = tr_c.path.waypoints[m - 2];
        let _ = tr_c.step_dt(near_end, PI, 0.02);
        assert_eq!(tr_c.laps, 1);

        // 4. make_z_path respects start_y offset and has smooth bounded curvature
        let zp = make_z_path(0.55, 0.55, 0.65, 1.0, 0.22, -0.2, 0.15, 0.01).unwrap();
        assert!((zp.waypoints[0][0] - (-0.2)).abs() < 1e-6);
        assert!((zp.waypoints[0][1] - 0.15).abs() < 1e-6);
        assert!(zp.waypoints.last().unwrap()[1] > 0.65);
        assert!(zp.curvature.iter().all(|v| v.is_finite() && v.abs() < 12.0));
    }
}
