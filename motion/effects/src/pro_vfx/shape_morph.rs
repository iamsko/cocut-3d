//! 11. Smart Shape-to-Shape Path Morphing.
//!
//! Automatic closed/open path arc-length resampling, winding normalization, optimal cyclic
//! start-vertex correspondence alignment (minimizing squared displacement / twist), and
//! spring-eased Bezier/polyline interpolation between arbitrary shapes.

use effectcraft_raster::Image;
use serde::{Deserialize, Serialize};

use super::{alpha_over, premul};

/// Easing profile for shape morph transitions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum MorphEase {
    Linear,
    SmoothStep,
    #[default]
    EaseInOutCubic,
    Spring {
        stiffness: f64,
        damping: f64,
    },
}

/// Evaluate morph easing at `t in 0..=1` (Spring may gently overshoot and settle at 1.0).
pub fn eval_morph_ease(ease: MorphEase, t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    if t <= 0.0 {
        return 0.0;
    }
    if t >= 1.0 {
        return 1.0;
    }
    match ease {
        MorphEase::Linear => t,
        MorphEase::SmoothStep => t * t * (3.0 - 2.0 * t),
        MorphEase::EaseInOutCubic => {
            if t < 0.5 { 4.0 * t * t * t } else { 1.0 - (-2.0 * t + 2.0).powi(3) * 0.5 }
        }
        MorphEase::Spring { stiffness, damping } => {
            let omega = stiffness.clamp(1.0, 400.0).sqrt();
            let zeta = (damping.clamp(0.1, 40.0) / (2.0 * omega)).clamp(0.15, 0.99);
            let wd = omega * (1.0 - zeta * zeta).sqrt();
            let env = (-zeta * omega * t).exp();
            let raw = 1.0 - env * ((wd * t).cos() + (zeta * omega / wd) * (wd * t).sin());
            let end_env = (-zeta * omega).exp();
            let end_val = 1.0 - end_env * (wd.cos() + (zeta * omega / wd) * wd.sin());
            if end_val.abs() > 1e-6 { raw / end_val } else { raw }
        }
    }
}

/// Arbitrary 2D shape polyline.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MorphShape {
    pub points: Vec<[f64; 2]>,
    pub closed: bool,
}

impl MorphShape {
    pub fn regular_polygon(center: [f64; 2], radius: f64, sides: usize, rotation_rad: f64) -> Self {
        let n = sides.max(3);
        let points = (0..n)
            .map(|i| {
                let a = rotation_rad + std::f64::consts::TAU * i as f64 / n as f64;
                [center[0] + a.cos() * radius, center[1] + a.sin() * radius]
            })
            .collect();
        Self { points, closed: true }
    }

    pub fn star(center: [f64; 2], outer_r: f64, inner_r: f64, spikes: usize) -> Self {
        let n = spikes.max(3);
        let points = (0..n * 2)
            .map(|i| {
                let a = std::f64::consts::PI * i as f64 / n as f64 - std::f64::consts::FRAC_PI_2;
                let r = if i % 2 == 0 { outer_r } else { inner_r };
                [center[0] + a.cos() * r, center[1] + a.sin() * r]
            })
            .collect();
        Self { points, closed: true }
    }
}

/// Configuration for [`morph_shapes`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShapeMorphConfig {
    pub sample_count: usize,
    pub ease: MorphEase,
    pub align_winding: bool,
    pub minimize_twist: bool,
    pub bezier_smoothness: f64,
}

impl Default for ShapeMorphConfig {
    fn default() -> Self {
        Self {
            sample_count: 64,
            ease: MorphEase::Spring { stiffness: 140.0, damping: 14.0 },
            align_winding: true,
            minimize_twist: true,
            bezier_smoothness: 0.25,
        }
    }
}

/// Smooth cubic Bezier segment `(p0, c1, c2, p1)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CubicSegment {
    pub p0: [f64; 2],
    pub c1: [f64; 2],
    pub c2: [f64; 2],
    pub p1: [f64; 2],
}

/// Result of smart morphing between two shapes.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MorphedShape {
    pub points: Vec<[f64; 2]>,
    pub cubic_segments: Vec<CubicSegment>,
    pub best_cyclic_shift: usize,
    pub twist_cost: f64,
    pub closed: bool,
}

fn signed_area(pts: &[[f64; 2]]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    sum * 0.5
}

/// Uniformly resample an open or closed polyline by arc length to `count` vertices.
pub fn resample_path(pts: &[[f64; 2]], count: usize, closed: bool) -> Vec<[f64; 2]> {
    let n = count.clamp(3, 1024);
    if pts.is_empty() {
        return vec![[0.0, 0.0]; n];
    }
    if pts.len() == 1 {
        return vec![pts[0]; n];
    }
    let seg_count = if closed { pts.len() } else { pts.len() - 1 };
    let mut cum = Vec::with_capacity(seg_count + 1);
    cum.push(0.0);
    for i in 0..seg_count {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        let len = (b[0] - a[0]).hypot(b[1] - a[1]);
        let prev = cum.last().copied().unwrap_or(0.0);
        cum.push(prev + len);
    }
    let total = cum.last().copied().unwrap_or(0.0);
    if total <= 1e-12 {
        return vec![pts[0]; n];
    }

    let mut out = Vec::with_capacity(n);
    let mut seg = 0usize;
    let denom = if closed { n as f64 } else { (n - 1) as f64 };
    for i in 0..n {
        let target = total * (i as f64 / denom);
        while seg + 1 < seg_count && cum[seg + 1] < target {
            seg += 1;
        }
        let d0 = cum[seg];
        let d1 = cum[seg + 1];
        let f = if d1 > d0 + 1e-12 { ((target - d0) / (d1 - d0)).clamp(0.0, 1.0) } else { 0.0 };
        let a = pts[seg];
        let b = pts[(seg + 1) % pts.len()];
        out.push([a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f]);
    }
    out
}

/// Find the cyclic shift `k in 0..N` of `b` that minimizes squared travel distance from `a`.
pub fn align_cyclic_correspondence(a: &[[f64; 2]], b: &[[f64; 2]]) -> (usize, f64) {
    let n = a.len().min(b.len());
    if n == 0 {
        return (0, 0.0);
    }
    let mut best_k = 0usize;
    let mut best_cost = f64::INFINITY;
    for k in 0..n {
        let mut cost = 0.0;
        for i in 0..n {
            let pa = a[i];
            let pb = b[(i + k) % n];
            let dx = pa[0] - pb[0];
            let dy = pa[1] - pb[1];
            cost += dx * dx + dy * dy;
            if cost >= best_cost {
                break;
            }
        }
        if cost < best_cost {
            best_cost = cost;
            best_k = k;
        }
    }
    (best_k, best_cost / n as f64)
}

/// Convert a smooth polyline into cubic Bezier segments via Catmull-Rom tangents.
pub fn polyline_to_cubics(pts: &[[f64; 2]], closed: bool, smoothness: f64) -> Vec<CubicSegment> {
    let n = pts.len();
    if n < 2 {
        return Vec::new();
    }
    let k = smoothness.clamp(0.0, 0.5) / 1.5;
    let seg_count = if closed { n } else { n - 1 };
    let mut out = Vec::with_capacity(seg_count);
    for i in 0..seg_count {
        let p0 = if closed { pts[(i + n - 1) % n] } else { pts[i.saturating_sub(1)] };
        let p1 = pts[i];
        let p2 = pts[(i + 1) % n];
        let p3 = if closed { pts[(i + 2) % n] } else { pts[(i + 2).min(n - 1)] };
        let c1 = [p1[0] + (p2[0] - p0[0]) * k, p1[1] + (p2[1] - p0[1]) * k];
        let c2 = [p2[0] - (p3[0] - p1[0]) * k, p2[1] - (p3[1] - p1[1]) * k];
        out.push(CubicSegment { p0: p1, c1, c2, p1: p2 });
    }
    out
}

/// Smartly morph between two arbitrary shapes `from` and `to` at progress `t in 0..=1`.
pub fn morph_shapes(from: &MorphShape, to: &MorphShape, t: f64, cfg: &ShapeMorphConfig) -> MorphedShape {
    let closed = from.closed && to.closed;
    let n = cfg.sample_count.clamp(4, 1024);
    let mut a = resample_path(&from.points, n, closed);
    let mut b = resample_path(&to.points, n, closed);

    if closed && cfg.align_winding && signed_area(&a) * signed_area(&b) < 0.0 {
        b.reverse();
    }
    let (shift, twist_cost) = if closed && cfg.minimize_twist {
        align_cyclic_correspondence(&a, &b)
    } else {
        let mut cost = 0.0;
        for i in 0..n {
            cost += (a[i][0] - b[i][0]).powi(2) + (a[i][1] - b[i][1]).powi(2);
        }
        (0, cost / n as f64)
    };

    if shift > 0 {
        b.rotate_left(shift);
    }
    // If open path is flipped end-to-end and reversing reduces travel, align direction.
    if !closed && cfg.minimize_twist && n >= 2 {
        let fwd = (a[0][0] - b[0][0]).hypot(a[0][1] - b[0][1]) + (a[n - 1][0] - b[n - 1][0]).hypot(a[n - 1][1] - b[n - 1][1]);
        let rev = (a[0][0] - b[n - 1][0]).hypot(a[0][1] - b[n - 1][1]) + (a[n - 1][0] - b[0][0]).hypot(a[n - 1][1] - b[0][1]);
        if rev < fwd {
            b.reverse();
        }
    }

    let u = eval_morph_ease(cfg.ease, t);
    let points: Vec<[f64; 2]> = a
        .iter_mut()
        .zip(b.iter())
        .map(|(pa, pb)| [pa[0] + (pb[0] - pa[0]) * u, pa[1] + (pb[1] - pa[1]) * u])
        .collect();
    let cubic_segments = polyline_to_cubics(&points, closed, cfg.bezier_smoothness);
    MorphedShape { points, cubic_segments, best_cyclic_shift: shift, twist_cost, closed }
}

/// Rasterize a closed [`MorphedShape`] into an RGBA image via scanline even-odd fill.
pub fn render_morphed_shape(shape: &MorphedShape, color: [f32; 4], width: u32, height: u32) -> Image {
    let mut img = Image::new(width, height);
    let pts = &shape.points;
    let n = pts.len();
    if width == 0 || height == 0 || n < 3 {
        return img;
    }
    let mut xs = Vec::with_capacity(n);
    for y in 0..height {
        let py = f64::from(y) + 0.5;
        xs.clear();
        for i in 0..n {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            if (a[1] <= py && b[1] > py) || (b[1] <= py && a[1] > py) {
                let x = a[0] + (py - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
                xs.push(x);
            }
        }
        xs.sort_by(f64::total_cmp);
        for span in xs.chunks_exact(2) {
            let x0 = span[0].floor().max(0.0) as u32;
            let x1 = span[1].ceil().min(f64::from(width)) as u32;
            for x in x0..x1 {
                let idx = img.idx(x, y);
                if let Some(d) = img.data.get_mut(idx) {
                    *d = alpha_over(*d, premul([color[0], color[1], color[2]], color[3]));
                }
            }
        }
    }
    img
}

#[cfg(test)]
mod tests {
    use super::{MorphEase, MorphShape, ShapeMorphConfig, morph_shapes, render_morphed_shape};

    #[test]
    fn cyclic_alignment_eliminates_twist_on_rotated_shape() {
        let a = MorphShape::regular_polygon([120.0, 120.0], 70.0, 4, 0.0);
        let mut b = MorphShape::regular_polygon([120.0, 120.0], 70.0, 4, 0.0);
        b.points.rotate_left(2); // shifted 180 deg in vertex indexing!
        let cfg = ShapeMorphConfig { sample_count: 40, ease: MorphEase::Linear, ..ShapeMorphConfig::default() };
        let res = morph_shapes(&a, &b, 0.5, &cfg);
        assert!(res.twist_cost < 1.0, "aligned identical shapes should have ~0 twist cost, got {}", res.twist_cost);
        assert!(res.best_cyclic_shift > 0);
        let img = render_morphed_shape(&res, [0.2, 0.8, 1.0, 1.0], 240, 240);
        let lit = img.data.iter().filter(|p| p[3] > 0.5).count();
        assert!(lit > 5000, "expected filled morphed polygon, got {lit}");
    }

    #[test]
    fn shape_morph_endpoints_round_trip_topology() {
        let circle = MorphShape::regular_polygon([100.0, 100.0], 60.0, 32, 0.0);
        let star = MorphShape::star([100.0, 100.0], 80.0, 35.0, 5);
        let cfg = ShapeMorphConfig { sample_count: 60, ..ShapeMorphConfig::default() };
        let m0 = morph_shapes(&circle, &star, 0.0, &cfg);
        let m1 = morph_shapes(&circle, &star, 1.0, &cfg);
        assert_eq!(m0.points.len(), 60);
        assert_eq!(m0.cubic_segments.len(), 60);
        assert_eq!(m1.points.len(), 60);
        // At t=0 every vertex lies ~60 px from center (circle).
        for p in &m0.points {
            let r = (p[0] - 100.0).hypot(p[1] - 100.0);
            assert!((r - 60.0).abs() < 2.0, "r={r}");
        }
    }
}
