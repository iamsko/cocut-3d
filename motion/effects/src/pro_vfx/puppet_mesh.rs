//! 4. Puppet Mesh Animation Rig.
//!
//! Regular/adaptive triangular cage mesh with handle pins (`PuppetPin`, `PuppetDriver`:
//! `Wave`, `Breathe`, `SquashStretch`, `Pendulum`) and smooth thin-plate-spline (biharmonic)
//! + inverse-distance vertex deformation and triangle texture warp.

use effectcraft_raster::{Image, Px};
use serde::{Deserialize, Serialize};

use super::{clamp_stride, resize_bilinear, solve_linear_system};

/// Procedural animation driver attached to a [`PuppetPin`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum PuppetDriver {
    #[default]
    Static,
    Wave {
        amplitude: f64,
        frequency: f64,
        phase: f64,
        angle_deg: f64,
    },
    Breathe {
        scale_amp: f64,
        frequency: f64,
        phase: f64,
    },
    SquashStretch {
        amount: f64,
        frequency: f64,
        phase: f64,
    },
    Pendulum {
        swing_deg: f64,
        frequency: f64,
        pivot: [f64; 2],
    },
}

/// Control handle pin on a [`PuppetMesh`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PuppetPin {
    pub id: u32,
    pub name: String,
    pub rest_pos: [f64; 2],
    pub target_pos: [f64; 2],
    pub radius: f64,
    pub stiffness: f64,
    pub rotation_deg: f64,
    pub driver: PuppetDriver,
}

impl PuppetPin {
    pub fn new(id: u32, name: impl Into<String>, rest_pos: [f64; 2]) -> Self {
        Self {
            id,
            name: name.into(),
            rest_pos,
            target_pos: rest_pos,
            radius: 120.0,
            stiffness: 1.0,
            rotation_deg: 0.0,
            driver: PuppetDriver::Static,
        }
    }
}

/// Mesh generation settings for [`PuppetMesh`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PuppetMeshConfig {
    pub cols: u32,
    pub rows: u32,
    pub alpha_threshold: f32,
    pub preview_stride: u32,
}

impl Default for PuppetMeshConfig {
    fn default() -> Self {
        Self { cols: 14, rows: 14, alpha_threshold: 0.02, preview_stride: 1 }
    }
}

/// Triangular deformation cage for 2D puppet warping.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PuppetMesh {
    pub width: u32,
    pub height: u32,
    pub rest_verts: Vec<[f64; 2]>,
    pub deformed_verts: Vec<[f64; 2]>,
    pub uvs: Vec<[f64; 2]>,
    pub triangles: Vec<[usize; 3]>,
}

/// Evaluate all pin drivers at `time_sec`, returning effective target positions and rotations.
pub fn evaluate_pins(pins: &[PuppetPin], time_sec: f64) -> Vec<PuppetPin> {
    let center = if pins.is_empty() {
        [0.0, 0.0]
    } else {
        let n = pins.len() as f64;
        [pins.iter().map(|p| p.rest_pos[0]).sum::<f64>() / n, pins.iter().map(|p| p.rest_pos[1]).sum::<f64>() / n]
    };
    pins.iter()
        .map(|pin| {
            let mut out = pin.clone();
            let base = pin.target_pos;
            match pin.driver {
                PuppetDriver::Static => {}
                PuppetDriver::Wave { amplitude, frequency, phase, angle_deg } => {
                    let s = (time_sec * frequency * std::f64::consts::TAU + phase).sin() * amplitude;
                    let (sa, ca) = angle_deg.to_radians().sin_cos();
                    out.target_pos = [base[0] + ca * s, base[1] + sa * s];
                }
                PuppetDriver::Breathe { scale_amp, frequency, phase } => {
                    let k = 1.0 + (time_sec * frequency * std::f64::consts::TAU + phase).sin() * scale_amp;
                    out.target_pos = [center[0] + (base[0] - center[0]) * k, center[1] + (base[1] - center[1]) * k];
                }
                PuppetDriver::SquashStretch { amount, frequency, phase } => {
                    let s = (time_sec * frequency * std::f64::consts::TAU + phase).sin() * amount;
                    let sx = (1.0 + s).max(0.25);
                    let sy = (1.0 / sx).clamp(0.25, 4.0);
                    out.target_pos = [center[0] + (base[0] - center[0]) * sx, center[1] + (base[1] - center[1]) * sy];
                }
                PuppetDriver::Pendulum { swing_deg, frequency, pivot } => {
                    let ang = (time_sec * frequency * std::f64::consts::TAU).sin() * swing_deg;
                    let (sa, ca) = ang.to_radians().sin_cos();
                    let dx = base[0] - pivot[0];
                    let dy = base[1] - pivot[1];
                    out.target_pos = [pivot[0] + dx * ca - dy * sa, pivot[1] + dx * sa + dy * ca];
                    out.rotation_deg += ang;
                }
            }
            out
        })
        .collect()
}

/// Biharmonic thin-plate spline radial kernel `r^2 ln(r)`.
#[inline]
fn tps_kernel(r2: f64) -> f64 {
    if r2 <= 1e-12 { 0.0 } else { 0.5 * r2 * r2.ln() }
}

struct TpsWeights {
    centers: Vec<[f64; 2]>,
    wx: Vec<f64>,
    wy: Vec<f64>,
}

impl TpsWeights {
    fn fit(pins: &[PuppetPin]) -> Option<Self> {
        let k = pins.len();
        if k < 3 || k > 48 {
            return None;
        }
        let dim = k + 3;
        let mut mat = vec![vec![0.0f64; dim]; dim];
        let mut bx = vec![0.0f64; dim];
        let mut by = vec![0.0f64; dim];

        for i in 0..k {
            let pi = pins[i].rest_pos;
            let disp_x = pins[i].target_pos[0] - pi[0];
            let disp_y = pins[i].target_pos[1] - pi[1];
            bx[i] = disp_x;
            by[i] = disp_y;
            let reg = (1.0 / pins[i].stiffness.clamp(0.1, 10.0)) * 2.5;
            mat[i][i] = reg;
            for j in (i + 1)..k {
                let pj = pins[j].rest_pos;
                let r2 = (pi[0] - pj[0]).powi(2) + (pi[1] - pj[1]).powi(2);
                let u = tps_kernel(r2);
                mat[i][j] = u;
                mat[j][i] = u;
            }
            mat[i][k] = 1.0;
            mat[i][k + 1] = pi[0];
            mat[i][k + 2] = pi[1];
            mat[k][i] = 1.0;
            mat[k + 1][i] = pi[0];
            mat[k + 2][i] = pi[1];
        }
        // Small diagonal stabilization on affine block for collinear pins.
        mat[k][k] = 1e-6;
        mat[k + 1][k + 1] = 1e-6;
        mat[k + 2][k + 2] = 1e-6;

        let mut mat_y = mat.clone();
        let wx = solve_linear_system(&mut mat, &mut bx)?;
        let wy = solve_linear_system(&mut mat_y, &mut by)?;
        Some(Self { centers: pins.iter().map(|p| p.rest_pos).collect(), wx, wy })
    }

    fn eval_disp(&self, p: [f64; 2]) -> [f64; 2] {
        let k = self.centers.len();
        let mut dx = self.wx[k] + self.wx[k + 1] * p[0] + self.wx[k + 2] * p[1];
        let mut dy = self.wy[k] + self.wy[k + 1] * p[0] + self.wy[k + 2] * p[1];
        for i in 0..k {
            let c = self.centers[i];
            let u = tps_kernel((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2));
            dx += self.wx[i] * u;
            dy += self.wy[i] * u;
        }
        [dx, dy]
    }
}

/// Inverse-distance weighted deformation (supports local pin rotations and 1..N pins smoothly).
fn eval_idw(p: [f64; 2], pins: &[PuppetPin]) -> [f64; 2] {
    if pins.is_empty() {
        return p;
    }
    let mut sum_w = 0.0;
    let mut acc = [0.0, 0.0];
    for pin in pins {
        let dx = p[0] - pin.rest_pos[0];
        let dy = p[1] - pin.rest_pos[1];
        let d2 = dx * dx + dy * dy;
        let rad = pin.radius.max(8.0);
        let w = pin.stiffness.max(0.05) / (d2 / (rad * rad) + 0.02).powf(1.25);
        let (sr, cr) = pin.rotation_deg.to_radians().sin_cos();
        let rx = dx * cr - dy * sr;
        let ry = dx * sr + dy * cr;
        let mapped = [pin.target_pos[0] + rx, pin.target_pos[1] + ry];
        acc[0] += mapped[0] * w;
        acc[1] += mapped[1] * w;
        sum_w += w;
    }
    if sum_w > 1e-12 { [acc[0] / sum_w, acc[1] / sum_w] } else { p }
}

fn cell_has_alpha(img: &Image, x0: u32, y0: u32, x1: u32, y1: u32, thresh: f32) -> bool {
    for y in y0..y1 {
        for x in x0..x1 {
            if img.get(i64::from(x), i64::from(y))[3] > thresh {
                return true;
            }
        }
    }
    false
}

fn dilate_cell_mask(active: &[bool], cols: usize, rows: usize) -> Vec<bool> {
    let mut keep = active.to_vec();
    for iy in 0..rows {
        for ix in 0..cols {
            if !active[iy * cols + ix] {
                continue;
            }
            let x_lo = ix.saturating_sub(1);
            let x_hi = (ix + 1).min(cols - 1);
            let y_lo = iy.saturating_sub(1);
            let y_hi = (iy + 1).min(rows - 1);
            for ny in y_lo..=y_hi {
                for nx in x_lo..=x_hi {
                    keep[ny * cols + nx] = true;
                }
            }
        }
    }
    keep
}

fn triangles_from_mask(keep: &[bool], cols: usize, rows: usize) -> Vec<[usize; 3]> {
    let vx = cols + 1;
    let mut tris = Vec::new();
    for iy in 0..rows {
        for ix in 0..cols {
            if !keep[iy * cols + ix] {
                continue;
            }
            let i00 = iy * vx + ix;
            let i10 = i00 + 1;
            let i01 = i00 + vx;
            let i11 = i01 + 1;
            tris.push([i00, i10, i11]);
            tris.push([i00, i11, i01]);
        }
    }
    tris
}

impl PuppetMesh {
    /// Build a uniform triangular cage mesh covering `width x height`.
    pub fn build_grid(width: u32, height: u32, cfg: &PuppetMeshConfig) -> Self {
        let cols = cfg.cols.clamp(2, 64) as usize;
        let rows = cfg.rows.clamp(2, 64) as usize;
        let vx = cols + 1;
        let vy = rows + 1;
        let mut rest_verts = Vec::with_capacity(vx * vy);
        let mut uvs = Vec::with_capacity(vx * vy);
        for iy in 0..vy {
            let v = iy as f64 / rows as f64;
            for ix in 0..vx {
                let u = ix as f64 / cols as f64;
                let x = u * f64::from(width);
                let y = v * f64::from(height);
                rest_verts.push([x, y]);
                uvs.push([x, y]);
            }
        }
        let all = vec![true; cols * rows];
        let triangles = triangles_from_mask(&all, cols, rows);
        Self { width, height, deformed_verts: rest_verts.clone(), rest_verts, uvs, triangles }
    }

    /// Build an adaptive triangular cage mesh that skips completely empty transparent cells.
    pub fn build_adaptive(img: &Image, cfg: &PuppetMeshConfig) -> Self {
        let mut mesh = Self::build_grid(img.width, img.height, cfg);
        if img.is_empty() {
            return mesh;
        }
        let cols = cfg.cols.clamp(2, 64) as usize;
        let rows = cfg.rows.clamp(2, 64) as usize;
        let thresh = cfg.alpha_threshold.clamp(0.0, 1.0);
        let cell_w = f64::from(img.width) / cols as f64;
        let cell_h = f64::from(img.height) / rows as f64;

        let mut active = vec![false; cols * rows];
        for iy in 0..rows {
            let y0 = (iy as f64 * cell_h).floor() as u32;
            let y1 = (((iy + 1) as f64 * cell_h).ceil() as u32).min(img.height);
            for ix in 0..cols {
                let x0 = (ix as f64 * cell_w).floor() as u32;
                let x1 = (((ix + 1) as f64 * cell_w).ceil() as u32).min(img.width);
                active[iy * cols + ix] = cell_has_alpha(img, x0, y0, x1, y1, thresh);
            }
        }
        let keep = dilate_cell_mask(&active, cols, rows);
        if keep.iter().any(|&b| b) {
            mesh.triangles = triangles_from_mask(&keep, cols, rows);
        }
        mesh
    }

    /// Deform cage vertices from handle pins evaluated at `time_sec`.
    pub fn deform(&mut self, pins: &[PuppetPin], time_sec: f64) {
        let eval = evaluate_pins(pins, time_sec);
        let has_rot = eval.iter().any(|p| p.rotation_deg.abs() > 1e-4);
        let tps = if !has_rot { TpsWeights::fit(&eval) } else { None };
        self.deformed_verts.resize(self.rest_verts.len(), [0.0, 0.0]);
        for (dst, &rest) in self.deformed_verts.iter_mut().zip(self.rest_verts.iter()) {
            *dst = match &tps {
                Some(solver) => {
                    let d = solver.eval_disp(rest);
                    [rest[0] + d[0], rest[1] + d[1]]
                }
                None => eval_idw(rest, &eval),
            };
        }
    }

    /// Rasterize `src` warped by the deformed triangular mesh.
    pub fn render_warped(&self, src: &Image, preview_stride: u32) -> Image {
        if src.is_empty() || self.triangles.is_empty() {
            return Image::new(src.width, src.height);
        }
        let stride = clamp_stride(preview_stride);
        let rw = (src.width / stride).max(1);
        let rh = (src.height / stride).max(1);
        let inv_s = 1.0 / f64::from(stride);
        let mut out = Image::new(rw, rh);

        for &[i0, i1, i2] in &self.triangles {
            let (Some(&a), Some(&b), Some(&c)) =
                (self.deformed_verts.get(i0), self.deformed_verts.get(i1), self.deformed_verts.get(i2))
            else {
                continue;
            };
            let (Some(&ua), Some(&ub), Some(&uc)) = (self.uvs.get(i0), self.uvs.get(i1), self.uvs.get(i2)) else {
                continue;
            };
            let pa = [a[0] * inv_s, a[1] * inv_s];
            let pb = [b[0] * inv_s, b[1] * inv_s];
            let pc = [c[0] * inv_s, c[1] * inv_s];
            rasterize_warped_tri(&mut out, src, [pa, pb, pc], [ua, ub, uc]);
        }

        if stride > 1 {
            resize_bilinear(&out, src.width, src.height)
        } else {
            out
        }
    }
}

#[inline]
fn tri_edge(a: [f64; 2], b: [f64; 2], x: f64, y: f64) -> f64 {
    (x - a[0]) * (b[1] - a[1]) - (y - a[1]) * (b[0] - a[0])
}

fn rasterize_warped_tri(dst: &mut Image, src: &Image, p: [[f64; 2]; 3], uv: [[f64; 2]; 3]) {
    let area = tri_edge(p[0], p[1], p[2][0], p[2][1]);
    if area.abs() < 1e-6 {
        return;
    }
    let inv_area = 1.0 / area;
    let w = dst.width as i32;
    let h = dst.height as i32;
    let min_x = p[0][0].min(p[1][0]).min(p[2][0]).floor().max(0.0) as i32;
    let max_x = p[0][0].max(p[1][0]).max(p[2][0]).ceil().min(f64::from(w - 1)) as i32;
    let min_y = p[0][1].min(p[1][1]).min(p[2][1]).floor().max(0.0) as i32;
    let max_y = p[0][1].max(p[1][1]).max(p[2][1]).ceil().min(f64::from(h - 1)) as i32;
    if min_x > max_x || min_y > max_y {
        return;
    }
    for y in min_y..=max_y {
        let py = f64::from(y) + 0.5;
        for x in min_x..=max_x {
            let px = f64::from(x) + 0.5;
            let w0 = tri_edge(p[1], p[2], px, py) * inv_area;
            let w1 = tri_edge(p[2], p[0], px, py) * inv_area;
            let w2 = tri_edge(p[0], p[1], px, py) * inv_area;
            if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                continue;
            }
            let sx = w0 * uv[0][0] + w1 * uv[1][0] + w2 * uv[2][0];
            let sy = w0 * uv[0][1] + w1 * uv[1][1] + w2 * uv[2][1];
            let sample: Px = src.sample_bilinear(sx, sy);
            if sample[3] > 1e-5 {
                dst.set(x as u32, y as u32, sample);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use effectcraft_raster::Image;

    use super::{PuppetDriver, PuppetMesh, PuppetMeshConfig, PuppetPin};

    #[test]
    fn puppet_mesh_deforms_with_wave_and_tps_drivers() {
        let mut img = Image::new(128, 128);
        for y in 24..104u32 {
            for x in 40..88u32 {
                img.set(x, y, [0.9, 0.4, 0.2, 1.0]);
            }
        }
        let mut mesh = PuppetMesh::build_adaptive(&img, &PuppetMeshConfig { cols: 10, rows: 10, ..PuppetMeshConfig::default() });
        assert!(!mesh.triangles.is_empty());

        let mut head = PuppetPin::new(1, "Head", [64.0, 32.0]);
        head.driver = PuppetDriver::Wave { amplitude: 14.0, frequency: 1.0, phase: 0.0, angle_deg: 0.0 };
        let hip = PuppetPin::new(2, "Hip", [64.0, 64.0]);
        let foot = PuppetPin::new(3, "Foot", [64.0, 96.0]);

        mesh.deform(&[head, hip, foot], 0.25);
        let warped = mesh.render_warped(&img, 1);
        assert_eq!((warped.width, warped.height), (128, 128));
        // Head moved right by ~14px at t=0.25s, so pixel around (92, 34) should now be lit.
        assert!(warped.get(92, 34)[3] > 0.4);
    }
}
