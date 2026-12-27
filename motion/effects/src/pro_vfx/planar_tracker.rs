//! 3. 2D/Planar Corner-Pin Motion Tracker.
//!
//! Multi-scale pyramidal Lucas-Kanade feature tracker + Hartley-normalized DLT 3x3 homography
//! solver (`track_planar_quad`, `solve_homography_dlt`, `warp_corner_pin_rgba`) to pin logos,
//! photos, or comps onto moving screens and planar surfaces.

use effectcraft_raster::Image;
use serde::{Deserialize, Serialize};

use super::{alpha_over, clamp_stride, luma709, resize_bilinear, solve_linear_system, unpremul};

/// Four corner coordinates in clockwise order: `[top_left, top_right, bottom_right, bottom_left]`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanarQuad {
    pub corners: [[f64; 2]; 4],
}

impl PlanarQuad {
    pub fn from_rect(x0: f64, y0: f64, x1: f64, y1: f64) -> Self {
        Self { corners: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]] }
    }
}

/// 3x3 projective homography matrix mapping source 2D points to destination 2D points.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Homography3x3 {
    pub m: [[f64; 3]; 3],
}

impl Default for Homography3x3 {
    fn default() -> Self {
        Self::identity()
    }
}

impl Homography3x3 {
    pub const fn identity() -> Self {
        Self { m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] }
    }

    pub fn apply(&self, p: [f64; 2]) -> [f64; 2] {
        let m = &self.m;
        let x = m[0][0] * p[0] + m[0][1] * p[1] + m[0][2];
        let y = m[1][0] * p[0] + m[1][1] * p[1] + m[1][2];
        let w = m[2][0] * p[0] + m[2][1] * p[1] + m[2][2];
        if w.abs() > 1e-12 { [x / w, y / w] } else { [x, y] }
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        let mut out = [[0.0; 3]; 3];
        for r in 0..3 {
            for c in 0..3 {
                out[r][c] = self.m[r][0] * rhs.m[0][c] + self.m[r][1] * rhs.m[1][c] + self.m[r][2] * rhs.m[2][c];
            }
        }
        Self { m: out }
    }

    pub fn invert(&self) -> Option<Self> {
        let m = &self.m;
        let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
        let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
        let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
        let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
        if det.abs() < 1e-14 || !det.is_finite() {
            return None;
        }
        let inv_det = 1.0 / det;
        let inv = [
            [
                c00 * inv_det,
                -(m[0][1] * m[2][2] - m[0][2] * m[2][1]) * inv_det,
                (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_det,
            ],
            [
                c01 * inv_det,
                (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_det,
                -(m[0][0] * m[1][2] - m[0][2] * m[1][0]) * inv_det,
            ],
            [
                c02 * inv_det,
                -(m[0][0] * m[2][1] - m[0][1] * m[2][0]) * inv_det,
                (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_det,
            ],
        ];
        Some(Self { m: inv })
    }
}

/// Configuration for pyramidal Lucas-Kanade planar tracking.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanarTrackConfig {
    pub pyramid_levels: usize,
    pub window_radius: i32,
    pub max_iterations: usize,
    pub epsilon: f64,
    pub min_eigenvalue: f64,
    pub grid_samples: usize,
}

impl Default for PlanarTrackConfig {
    fn default() -> Self {
        Self { pyramid_levels: 3, window_radius: 5, max_iterations: 12, epsilon: 0.02, min_eigenvalue: 1e-4, grid_samples: 4 }
    }
}

/// Output of tracking a [`PlanarQuad`] from frame A to frame B.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanarTrackResult {
    pub quad: PlanarQuad,
    pub homography: Homography3x3,
    pub confidence: f64,
    pub tracked_points: usize,
    pub mean_residual: f64,
}

#[derive(Clone)]
struct LumaLevel {
    w: usize,
    h: usize,
    data: Vec<f32>,
}

impl LumaLevel {
    fn from_image(img: &Image) -> Self {
        let data = img
            .data
            .iter()
            .map(|&p| {
                let (rgb, a) = unpremul(p);
                luma709(rgb[0], rgb[1], rgb[2]) * a
            })
            .collect();
        Self { w: img.width as usize, h: img.height as usize, data }
    }

    fn downsample(&self) -> Self {
        let nw = (self.w / 2).max(1);
        let nh = (self.h / 2).max(1);
        let mut out = vec![0.0f32; nw * nh];
        for y in 0..nh {
            let sy = (y * 2).min(self.h.saturating_sub(1));
            let sy1 = (sy + 1).min(self.h.saturating_sub(1));
            for x in 0..nw {
                let sx = (x * 2).min(self.w.saturating_sub(1));
                let sx1 = (sx + 1).min(self.w.saturating_sub(1));
                let v = 0.25
                    * (self.get_usize(sx, sy) + self.get_usize(sx1, sy) + self.get_usize(sx, sy1) + self.get_usize(sx1, sy1));
                if let Some(slot) = out.get_mut(y * nw + x) {
                    *slot = v;
                }
            }
        }
        Self { w: nw, h: nh, data: out }
    }

    #[inline]
    fn get_usize(&self, x: usize, y: usize) -> f32 {
        self.data.get(y * self.w + x).copied().unwrap_or(0.0)
    }

    fn sample(&self, x: f64, y: f64) -> f64 {
        if self.w == 0 || self.h == 0 {
            return 0.0;
        }
        let cx = x.clamp(0.0, (self.w - 1) as f64);
        let cy = y.clamp(0.0, (self.h - 1) as f64);
        let x0 = cx.floor() as usize;
        let y0 = cy.floor() as usize;
        let x1 = (x0 + 1).min(self.w - 1);
        let y1 = (y0 + 1).min(self.h - 1);
        let tx = cx - x0 as f64;
        let ty = cy - y0 as f64;
        let a = f64::from(self.get_usize(x0, y0));
        let b = f64::from(self.get_usize(x1, y0));
        let c = f64::from(self.get_usize(x0, y1));
        let d = f64::from(self.get_usize(x1, y1));
        (a + (b - a) * tx) + ((c + (d - c) * tx) - (a + (b - a) * tx)) * ty
    }
}

fn build_pyramid(img: &Image, levels: usize) -> Vec<LumaLevel> {
    let count = levels.clamp(1, 5);
    let mut pyr = Vec::with_capacity(count);
    pyr.push(LumaLevel::from_image(img));
    for _ in 1..count {
        if let Some(prev) = pyr.last() {
            if prev.w <= 8 || prev.h <= 8 {
                break;
            }
            pyr.push(prev.downsample());
        }
    }
    pyr
}

#[derive(Clone, Copy)]
struct StructureTensor {
    gxx: f64,
    gxy: f64,
    gyy: f64,
    inv_det: f64,
}

fn compute_structure_tensor(a: &LumaLevel, px: f64, py: f64, r: i32, min_eig: f64) -> Option<StructureTensor> {
    let mut gxx = 0.0;
    let mut gxy = 0.0;
    let mut gyy = 0.0;
    for dy in -r..=r {
        for dx in -r..=r {
            let x = px + f64::from(dx);
            let y = py + f64::from(dy);
            let ix = 0.5 * (a.sample(x + 1.0, y) - a.sample(x - 1.0, y));
            let iy = 0.5 * (a.sample(x, y + 1.0) - a.sample(x, y - 1.0));
            gxx += ix * ix;
            gxy += ix * iy;
            gyy += iy * iy;
        }
    }
    let det = gxx * gyy - gxy * gxy;
    let trace = gxx + gyy;
    let min_e = 0.5 * (trace - ((gxx - gyy).powi(2) + 4.0 * gxy * gxy).sqrt());
    if det.abs() < 1e-10 || min_e < min_eig {
        return None;
    }
    Some(StructureTensor { gxx, gxy, gyy, inv_det: 1.0 / det })
}

fn lk_mismatch_vec(a: &LumaLevel, b: &LumaLevel, pt: [f64; 2], guess: [f64; 2], r: i32) -> [f64; 2] {
    let mut bx = 0.0;
    let mut by = 0.0;
    for dy in -r..=r {
        for dx in -r..=r {
            let x = pt[0] + f64::from(dx);
            let y = pt[1] + f64::from(dy);
            let ix = 0.5 * (a.sample(x + 1.0, y) - a.sample(x - 1.0, y));
            let iy = 0.5 * (a.sample(x, y + 1.0) - a.sample(x, y - 1.0));
            let it = a.sample(x, y) - b.sample(guess[0] + f64::from(dx), guess[1] + f64::from(dy));
            bx += ix * it;
            by += iy * it;
        }
    }
    [bx, by]
}

fn refine_lk_level(a: &LumaLevel, b: &LumaLevel, pt: [f64; 2], mut guess: [f64; 2], cfg: &PlanarTrackConfig) -> Option<[f64; 2]> {
    let r = cfg.window_radius.clamp(2, 12);
    let tensor = compute_structure_tensor(a, pt[0], pt[1], r, cfg.min_eigenvalue)?;
    for _ in 0..cfg.max_iterations.clamp(1, 32) {
        let [bx, by] = lk_mismatch_vec(a, b, pt, guess, r);
        let step_x = (tensor.gyy * bx - tensor.gxy * by) * tensor.inv_det;
        let step_y = (-tensor.gxy * bx + tensor.gxx * by) * tensor.inv_det;
        if !step_x.is_finite() || !step_y.is_finite() {
            return None;
        }
        guess[0] += step_x;
        guess[1] += step_y;
        if step_x.hypot(step_y) < cfg.epsilon {
            break;
        }
    }
    Some(guess)
}

/// Track one 2D point from `prev_pyr` to `next_pyr` via coarse-to-fine Lucas-Kanade optical flow.
fn track_point_lk(prev_pyr: &[LumaLevel], next_pyr: &[LumaLevel], pt: [f64; 2], cfg: &PlanarTrackConfig) -> Option<[f64; 2]> {
    let levels = prev_pyr.len().min(next_pyr.len());
    if levels == 0 {
        return None;
    }
    let scale_top = 1.0 / f64::from(1u32 << (levels - 1));
    let mut guess = [pt[0] * scale_top, pt[1] * scale_top];
    for lvl in (0..levels).rev() {
        let a = prev_pyr.get(lvl)?;
        let b = next_pyr.get(lvl)?;
        let s = 1.0 / f64::from(1u32 << lvl);
        guess = refine_lk_level(a, b, [pt[0] * s, pt[1] * s], guess, cfg)?;
        if lvl > 0 {
            guess[0] *= 2.0;
            guess[1] *= 2.0;
        }
    }
    Some(guess)
}

/// Hartley isotropic normalization transform for numerical conditioning of DLT.
fn hartley_normalize(pts: &[[f64; 2]]) -> (Homography3x3, Vec<[f64; 2]>) {
    let n = pts.len().max(1) as f64;
    let cx = pts.iter().map(|p| p[0]).sum::<f64>() / n;
    let cy = pts.iter().map(|p| p[1]).sum::<f64>() / n;
    let mean_dist = pts.iter().map(|p| (p[0] - cx).hypot(p[1] - cy)).sum::<f64>() / n;
    let scale = if mean_dist > 1e-9 { std::f64::consts::SQRT_2 / mean_dist } else { 1.0 };
    let t = Homography3x3 { m: [[scale, 0.0, -scale * cx], [0.0, scale, -scale * cy], [0.0, 0.0, 1.0]] };
    let norm = pts.iter().map(|&p| t.apply(p)).collect();
    (t, norm)
}

/// Solve 3x3 projective homography `H` such that `H * src[i] ≈ dst[i]` via normalized DLT least squares.
pub fn solve_homography_dlt(src: &[[f64; 2]], dst: &[[f64; 2]]) -> Option<Homography3x3> {
    if src.len() < 4 || src.len() != dst.len() {
        return None;
    }
    let (ts, ns) = hartley_normalize(src);
    let (td, nd) = hartley_normalize(dst);

    // Normal equations (A^T A) * h = A^T b where h = [h00, h01, h02, h10, h11, h12, h20, h21], h22 = 1.
    let mut ata = vec![vec![0.0f64; 8]; 8];
    let mut atb = vec![0.0f64; 8];

    for (s, d) in ns.iter().zip(nd.iter()) {
        let (x, y) = (s[0], s[1]);
        let (u, v) = (d[0], d[1]);
        let row1 = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y];
        let row2 = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y];
        for r in 0..8 {
            atb[r] += row1[r] * u + row2[r] * v;
            for c in 0..8 {
                ata[r][c] += row1[r] * row1[c] + row2[r] * row2[c];
            }
        }
    }
    // Small Tikhonov regularization prevents singular collapse on near-degenerate quads.
    for i in 0..8 {
        ata[i][i] += 1e-11;
    }
    let h = solve_linear_system(&mut ata, &mut atb)?;
    let h_norm = Homography3x3 {
        m: [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]],
    };
    let td_inv = td.invert()?;
    let mut full = td_inv.mul(&h_norm).mul(&ts);
    let s = full.m[2][2];
    if s.abs() > 1e-12 {
        for r in 0..3 {
            for c in 0..3 {
                full.m[r][c] /= s;
            }
        }
    }
    Some(full)
}

fn quad_bilinear(q: PlanarQuad, u: f64, v: f64) -> [f64; 2] {
    let c = q.corners;
    let top = [c[0][0] + (c[1][0] - c[0][0]) * u, c[0][1] + (c[1][1] - c[0][1]) * u];
    let bot = [c[3][0] + (c[2][0] - c[3][0]) * u, c[3][1] + (c[2][1] - c[3][1]) * u];
    [top[0] + (bot[0] - top[0]) * v, top[1] + (bot[1] - top[1]) * v]
}

/// Track a planar quad from `prev` frame to `next` frame using multi-scale Lucas-Kanade + DLT.
pub fn track_planar_quad(prev: &Image, next: &Image, quad: PlanarQuad, cfg: &PlanarTrackConfig) -> PlanarTrackResult {
    let prev_pyr = build_pyramid(prev, cfg.pyramid_levels);
    let next_pyr = build_pyramid(next, cfg.pyramid_levels);
    let grid = cfg.grid_samples.clamp(2, 8);

    let mut src_pts = Vec::with_capacity(grid * grid);
    let mut dst_pts = Vec::with_capacity(grid * grid);
    for iy in 0..grid {
        let v = (iy as f64 + 0.5) / (grid as f64);
        for ix in 0..grid {
            let u = (ix as f64 + 0.5) / (grid as f64);
            let p = quad_bilinear(quad, u, v);
            if let Some(q) = track_point_lk(&prev_pyr, &next_pyr, p, cfg) {
                src_pts.push(p);
                dst_pts.push(q);
            }
        }
    }

    let Some(mut hom) = solve_homography_dlt(&src_pts, &dst_pts) else {
        return PlanarTrackResult { quad, homography: Homography3x3::identity(), confidence: 0.0, tracked_points: src_pts.len(), mean_residual: 0.0 };
    };

    // One robust IRLS inlier refinement pass: drop high-residual points if enough remain.
    if src_pts.len() >= 6 {
        let residuals: Vec<f64> = src_pts
            .iter()
            .zip(dst_pts.iter())
            .map(|(&s, &d)| {
                let p = hom.apply(s);
                (p[0] - d[0]).hypot(p[1] - d[1])
            })
            .collect();
        let mut sorted = residuals.clone();
        sorted.sort_by(f64::total_cmp);
        let med = sorted.get(sorted.len() / 2).copied().unwrap_or(1.0);
        let cutoff = (med * 2.5).max(1.5);
        let mut in_s = Vec::new();
        let mut in_d = Vec::new();
        for ((&s, &d), &r) in src_pts.iter().zip(dst_pts.iter()).zip(residuals.iter()) {
            if r <= cutoff {
                in_s.push(s);
                in_d.push(d);
            }
        }
        if in_s.len() >= 4 {
            if let Some(refined) = solve_homography_dlt(&in_s, &in_d) {
                hom = refined;
                src_pts = in_s;
                dst_pts = in_d;
            }
        }
    }

    let mean_res = if src_pts.is_empty() {
        0.0
    } else {
        src_pts
            .iter()
            .zip(dst_pts.iter())
            .map(|(&s, &d)| {
                let p = hom.apply(s);
                (p[0] - d[0]).hypot(p[1] - d[1])
            })
            .sum::<f64>()
            / src_pts.len() as f64
    };

    let new_quad = PlanarQuad {
        corners: [
            hom.apply(quad.corners[0]),
            hom.apply(quad.corners[1]),
            hom.apply(quad.corners[2]),
            hom.apply(quad.corners[3]),
        ],
    };
    let cov = src_pts.len() as f64 / (grid * grid) as f64;
    let conf = (cov * (-mean_res * 0.25).exp()).clamp(0.0, 1.0);
    PlanarTrackResult { quad: new_quad, homography: hom, confidence: conf, tracked_points: src_pts.len(), mean_residual: mean_res }
}

/// Warp `overlay` into `quad` via inverse homography and composite onto `background`.
pub fn warp_corner_pin_rgba(overlay: &Image, background: &Image, quad: PlanarQuad, preview_stride: u32) -> Image {
    if background.is_empty() || overlay.is_empty() {
        return background.clone();
    }
    let stride = clamp_stride(preview_stride);
    let src_corners = [
        [0.0, 0.0],
        [f64::from(overlay.width), 0.0],
        [f64::from(overlay.width), f64::from(overlay.height)],
        [0.0, f64::from(overlay.height)],
    ];
    let Some(dst_to_src) = solve_homography_dlt(&quad.corners, &src_corners) else {
        return background.clone();
    };

    let rw = (background.width / stride).max(1);
    let rh = (background.height / stride).max(1);
    let mut out = if stride > 1 { resize_bilinear(background, rw, rh) } else { background.clone() };
    let ow = f64::from(overlay.width);
    let oh = f64::from(overlay.height);
    let sx = f64::from(background.width) / f64::from(rw);
    let sy = f64::from(background.height) / f64::from(rh);
    let min_qx = quad.corners.iter().map(|c| c[0]).fold(f64::INFINITY, f64::min);
    let max_qx = quad.corners.iter().map(|c| c[0]).fold(f64::NEG_INFINITY, f64::max);
    let min_qy = quad.corners.iter().map(|c| c[1]).fold(f64::INFINITY, f64::min);
    let max_qy = quad.corners.iter().map(|c| c[1]).fold(f64::NEG_INFINITY, f64::max);
    let x0 = ((min_qx / sx).floor() - 1.0).max(0.0) as u32;
    let x1 = ((max_qx / sx).ceil() + 1.0).min(f64::from(rw)) as u32;
    let y0 = ((min_qy / sy).floor() - 1.0).max(0.0) as u32;
    let y1 = ((max_qy / sy).ceil() + 1.0).min(f64::from(rh)) as u32;

    for y in y0..y1 {
        let by = (f64::from(y) + 0.5) * sy;
        for x in x0..x1 {
            let bx = (f64::from(x) + 0.5) * sx;
            let sp = dst_to_src.apply([bx, by]);
            if sp[0] < 0.0 || sp[1] < 0.0 || sp[0] > ow || sp[1] > oh {
                continue;
            }
            let edge_x = sp[0].min(ow - sp[0]).clamp(0.0, 1.0);
            let edge_y = sp[1].min(oh - sp[1]).clamp(0.0, 1.0);
            let aa = (edge_x.min(edge_y)) as f32;
            let mut fg = overlay.sample_bilinear(sp[0], sp[1]);
            for c in &mut fg {
                *c *= aa;
            }
            let idx = (y as usize) * (rw as usize) + (x as usize);
            if let Some(dst) = out.data.get_mut(idx) {
                *dst = alpha_over(*dst, fg);
            }
        }
    }

    if stride > 1 {
        resize_bilinear(&out, background.width, background.height)
    } else {
        out
    }
}

#[cfg(test)]
mod tests {
    use effectcraft_raster::Image;

    use super::{PlanarQuad, PlanarTrackConfig, track_planar_quad};

    fn textured_plate(w: u32, h: u32, shift_x: f64, shift_y: f64) -> Image {
        let mut img = Image::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let fx = f64::from(x) - shift_x;
                let fy = f64::from(y) - shift_y;
                let v = (0.5 + 0.25 * (fx * 0.22).sin() * (fy * 0.22).cos() + 0.25 * ((fx + fy) * 0.13).sin()) as f32;
                img.set(x, y, [v, v, v, 1.0]);
            }
        }
        img
    }

    #[test]
    fn planar_tracker_recovers_translation_subpixel() {
        let a = textured_plate(160, 120, 0.0, 0.0);
        let b = textured_plate(160, 120, 5.5, -3.25);
        let quad = PlanarQuad::from_rect(40.0, 30.0, 110.0, 85.0);
        let res = track_planar_quad(&a, &b, quad, &PlanarTrackConfig::default());
        assert!(res.confidence > 0.5, "confidence={}", res.confidence);
        for (old_c, new_c) in quad.corners.iter().zip(res.quad.corners.iter()) {
            let dx = new_c[0] - old_c[0];
            let dy = new_c[1] - old_c[1];
            assert!((dx - 5.5).abs() < 0.6 && (dy - (-3.25)).abs() < 0.6, "tracked ({dx}, {dy})");
        }
    }
}
