//! Studio-level Motion (3D / VFX) Power Tools — pure Rust, cache-friendly, weak-laptop optimized.
//!
//! All 11 modules avoid `unsafe`, `unwrap`/`expect`/`panic`, and support `preview_stride` /
//! `PreviewBudget` scaling so weak laptops get smooth interactive feedback while full-res renders
//! deliver broadcast quality.

pub mod audio_reactive;
pub mod chroma_key;
pub mod data_templates;
pub mod extrude_3d;
pub mod motion_sketch;
pub mod optical_glow;
pub mod particles;
pub mod planar_tracker;
pub mod puppet_mesh;
pub mod shape_morph;
pub mod stylize_pack;

use effectcraft_raster::{Image, Px};
use serde::{Deserialize, Serialize};

/// Performance budget for interactive weak-laptop previews vs full-resolution final renders.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PreviewBudget {
    /// Pixel evaluation stride (`1` = full res, `2` = half res, `4` = quarter res).
    pub stride: u32,
    /// Particle count budget multiplier in `0.1..=1.0`.
    pub particle_scale: f32,
    /// Maximum bloom/halation pyramid octaves (`1..=5`).
    pub max_octaves: usize,
}

impl Default for PreviewBudget {
    fn default() -> Self {
        Self::full()
    }
}

impl PreviewBudget {
    pub const fn full() -> Self {
        Self { stride: 1, particle_scale: 1.0, max_octaves: 5 }
    }

    pub const fn low_spec() -> Self {
        Self { stride: 2, particle_scale: 0.35, max_octaves: 3 }
    }

    pub const fn ultra_low_spec() -> Self {
        Self { stride: 4, particle_scale: 0.2, max_octaves: 2 }
    }
}

#[inline]
pub(crate) fn clamp_stride(stride: u32) -> u32 {
    stride.clamp(1, 8)
}

/// Fast deterministic SplitMix64-seeded PRNG.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FastRng {
    state: u64,
}

impl FastRng {
    pub(crate) fn new(seed: u64) -> Self {
        let s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (s ^ (s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let state = z ^ (z >> 31);
        Self { state: if state == 0 { 0xdead_beef_cafe_babe } else { state } }
    }

    #[inline]
    pub(crate) fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    #[inline]
    pub(crate) fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }

    #[inline]
    pub(crate) fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
}

#[inline]
pub(crate) fn unpremul(p: Px) -> ([f32; 3], f32) {
    let a = p[3];
    if a > 1e-6 {
        let inv = 1.0 / a;
        ([p[0] * inv, p[1] * inv, p[2] * inv], a)
    } else {
        ([0.0; 3], 0.0)
    }
}

#[inline]
pub(crate) fn premul(rgb: [f32; 3], a: f32) -> Px {
    let a = a.clamp(0.0, 1.0);
    [rgb[0] * a, rgb[1] * a, rgb[2] * a, a]
}

#[inline]
pub(crate) fn luma709(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

#[inline]
pub(crate) fn alpha_over(dst: Px, src: Px) -> Px {
    let inv = (1.0 - src[3].clamp(0.0, 1.0)).max(0.0);
    [
        src[0] + dst[0] * inv,
        src[1] + dst[1] * inv,
        src[2] + dst[2] * inv,
        (src[3] + dst[3] * inv).clamp(0.0, 1.0),
    ]
}

/// Sliding-window 1D horizontal box blur on a single-channel plane.
fn box_blur_h_plane(src: &[f32], dst: &mut [f32], w: usize, h: usize, radius: usize) {
    if w == 0 || h == 0 {
        return;
    }
    let r = radius.min(w.saturating_sub(1));
    let inv = 1.0 / (2 * r + 1) as f32;
    for y in 0..h {
        let row = y * w;
        let Some(srow) = src.get(row..row + w) else { continue };
        let Some(drow) = dst.get_mut(row..row + w) else { continue };
        let first = srow.first().copied().unwrap_or(0.0);
        let last = srow.last().copied().unwrap_or(0.0);
        let mut acc = first * (r + 1) as f32;
        for i in 1..=r {
            acc += srow.get(i).copied().unwrap_or(last);
        }
        for x in 0..w {
            if let Some(slot) = drow.get_mut(x) {
                *slot = acc * inv;
            }
            let out_idx = x.saturating_sub(r);
            let out_v = if x < r { first } else { srow.get(out_idx).copied().unwrap_or(first) };
            let in_idx = x + r + 1;
            let in_v = if in_idx < w { srow.get(in_idx).copied().unwrap_or(last) } else { last };
            acc += in_v - out_v;
        }
    }
}

/// Row-major sliding-window 1D vertical box blur on a single-channel plane (L1-cache friendly).
fn box_blur_v_plane(src: &[f32], dst: &mut [f32], w: usize, h: usize, radius: usize) {
    if w == 0 || h == 0 || src.len() < w * h || dst.len() < w * h {
        return;
    }
    let r = radius.min(h.saturating_sub(1));
    let inv = 1.0 / (2 * r + 1) as f32;
    let first_scale = (r + 1) as f32;
    let mut acc = vec![0.0f32; w];
    for x in 0..w {
        acc[x] = src[x] * first_scale;
    }
    for k in 1..=r {
        let srow = &src[k * w..(k + 1) * w];
        for x in 0..w {
            acc[x] += srow[x];
        }
    }
    for y in 0..h {
        let drow = &mut dst[y * w..(y + 1) * w];
        for x in 0..w {
            drow[x] = acc[x] * inv;
        }
        let out_y = if y < r { 0 } else { y - r };
        let in_y = (y + r + 1).min(h - 1);
        let out_row = &src[out_y * w..(out_y + 1) * w];
        let in_row = &src[in_y * w..(in_y + 1) * w];
        for x in 0..w {
            acc[x] += in_row[x] - out_row[x];
        }
    }
}

/// Multi-pass O(N) separable box blur (3 passes closely approximate Gaussian).
pub(crate) fn separable_box_blur_plane(src: &[f32], w: usize, h: usize, radius: usize, passes: usize) -> Vec<f32> {
    if w == 0 || h == 0 || radius == 0 || passes == 0 || src.len() < w * h {
        return src.to_vec();
    }
    let mut a = src[..w * h].to_vec();
    let mut b = vec![0.0f32; w * h];
    for _ in 0..passes {
        box_blur_h_plane(&a, &mut b, w, h, radius);
        box_blur_v_plane(&b, &mut a, w, h, radius);
    }
    a
}

/// Horizontal 1D sliding box blur writing into `dst` (ping-pong buffer reuse).
fn box_blur_h_rgba_into(src: &Image, dst: &mut Image, radius: usize) {
    let (w, h) = (src.width as usize, src.height as usize);
    if w == 0 || h == 0 || dst.data.len() < w * h || src.data.len() < w * h {
        return;
    }
    let r = radius.min(w.saturating_sub(1));
    let inv = 1.0 / (2 * r + 1) as f32;
    let first_scale = (r + 1) as f32;
    for y in 0..h {
        let row = y * w;
        let srow = &src.data[row..row + w];
        let drow = &mut dst.data[row..row + w];
        let first = srow[0];
        let last = srow[w - 1];
        let mut acc = [first[0] * first_scale, first[1] * first_scale, first[2] * first_scale, first[3] * first_scale];
        for i in 1..=r {
            let p = srow[i];
            for c in 0..4 {
                acc[c] += p[c];
            }
        }
        for x in 0..w {
            drow[x] = [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv];
            let out_p = if x < r { first } else { srow[x - r] };
            let in_idx = x + r + 1;
            let in_p = if in_idx < w { srow[in_idx] } else { last };
            for c in 0..4 {
                acc[c] += in_p[c] - out_p[c];
            }
        }
    }
}

/// Row-major vertical 1D sliding box blur writing into `dst` (L1-cache friendly).
fn box_blur_v_rgba_into(src: &Image, dst: &mut Image, radius: usize) {
    let (w, h) = (src.width as usize, src.height as usize);
    if w == 0 || h == 0 || dst.data.len() < w * h || src.data.len() < w * h {
        return;
    }
    let r = radius.min(h.saturating_sub(1));
    let inv = 1.0 / (2 * r + 1) as f32;
    let first_scale = (r + 1) as f32;
    let mut acc = vec![[0.0f32; 4]; w];
    for x in 0..w {
        let p = src.data[x];
        acc[x] = [p[0] * first_scale, p[1] * first_scale, p[2] * first_scale, p[3] * first_scale];
    }
    for k in 1..=r {
        let srow = &src.data[k * w..(k + 1) * w];
        for x in 0..w {
            for c in 0..4 {
                acc[x][c] += srow[x][c];
            }
        }
    }
    for y in 0..h {
        let drow = &mut dst.data[y * w..(y + 1) * w];
        for x in 0..w {
            drow[x] = [acc[x][0] * inv, acc[x][1] * inv, acc[x][2] * inv, acc[x][3] * inv];
        }
        let out_y = if y < r { 0 } else { y - r };
        let in_y = (y + r + 1).min(h - 1);
        let out_row = &src.data[out_y * w..(out_y + 1) * w];
        let in_row = &src.data[in_y * w..(in_y + 1) * w];
        for x in 0..w {
            for c in 0..4 {
                acc[x][c] += in_row[x][c] - out_row[x][c];
            }
        }
    }
}

/// Horizontal 1D sliding box blur on RGBA image.
pub(crate) fn box_blur_h_rgba(src: &Image, radius: usize) -> Image {
    if src.is_empty() || radius == 0 {
        return src.clone();
    }
    let mut dst = Image::new(src.width, src.height);
    box_blur_h_rgba_into(src, &mut dst, radius);
    dst
}

/// Multi-pass O(N) separable RGBA box blur using 2 ping-pong buffers and row-major vertical passes.
pub(crate) fn separable_box_blur_rgba(img: &Image, radius: usize, passes: usize) -> Image {
    if img.is_empty() || radius == 0 || passes == 0 {
        return img.clone();
    }
    let mut a = img.clone();
    let mut b = Image::new(img.width, img.height);
    for _ in 0..passes {
        box_blur_h_rgba_into(&a, &mut b, radius);
        box_blur_v_rgba_into(&b, &mut a, radius);
    }
    a
}

/// Fast 2x box downsample for multi-octave pyramids and weak-laptop preview passes.
pub(crate) fn downsample_half(img: &Image) -> Image {
    let nw = (img.width / 2).max(1);
    let nh = (img.height / 2).max(1);
    let mut out = Image::new(nw, nh);
    for y in 0..nh {
        let sy = (y * 2) as i64;
        for x in 0..nw {
            let sx = (x * 2) as i64;
            let a = img.get_clamped(sx, sy);
            let b = img.get_clamped(sx + 1, sy);
            let c = img.get_clamped(sx, sy + 1);
            let d = img.get_clamped(sx + 1, sy + 1);
            let p = [
                0.25 * (a[0] + b[0] + c[0] + d[0]),
                0.25 * (a[1] + b[1] + c[1] + d[1]),
                0.25 * (a[2] + b[2] + c[2] + d[2]),
                0.25 * (a[3] + b[3] + c[3] + d[3]),
            ];
            out.set(x, y, p);
        }
    }
    out
}

/// Bilinear resize to `(dst_w, dst_h)` for pyramid upsampling and stride preview reconstruction.
pub(crate) fn resize_bilinear(img: &Image, dst_w: u32, dst_h: u32) -> Image {
    if img.is_empty() || dst_w == 0 || dst_h == 0 {
        return Image::new(dst_w, dst_h);
    }
    if img.width == dst_w && img.height == dst_h {
        return img.clone();
    }
    let mut out = Image::new(dst_w, dst_h);
    let sx = f64::from(img.width) / f64::from(dst_w);
    let sy = f64::from(img.height) / f64::from(dst_h);
    for y in 0..dst_h {
        let fy = (f64::from(y) + 0.5) * sy;
        for x in 0..dst_w {
            let fx = (f64::from(x) + 0.5) * sx;
            out.set(x, y, img.sample_bilinear_clamped(fx, fy));
        }
    }
    out
}

fn find_pivot_row(a: &[Vec<f64>], col: usize) -> Option<usize> {
    let mut piv = col;
    let mut best = a.get(col).and_then(|r| r.get(col)).copied().unwrap_or(0.0).abs();
    for (row, rvec) in a.iter().enumerate().skip(col + 1) {
        let val = rvec.get(col).copied().unwrap_or(0.0).abs();
        if val > best {
            best = val;
            piv = row;
        }
    }
    if best >= 1e-12 && best.is_finite() { Some(piv) } else { None }
}

fn eliminate_column(a: &mut [Vec<f64>], b: &mut [f64], col: usize) {
    let n = b.len();
    let diag = a.get(col).and_then(|r| r.get(col)).copied().unwrap_or(0.0);
    let bpiv = b.get(col).copied().unwrap_or(0.0);
    for row in (col + 1)..n {
        let factor = a.get(row).and_then(|r| r.get(col)).copied().unwrap_or(0.0) / diag;
        if factor.abs() < 1e-18 {
            continue;
        }
        for k in col..n {
            let pval = a.get(col).and_then(|r| r.get(k)).copied().unwrap_or(0.0);
            if let Some(cell) = a.get_mut(row).and_then(|r| r.get_mut(k)) {
                *cell -= factor * pval;
            }
        }
        if let Some(brow) = b.get_mut(row) {
            *brow -= factor * bpiv;
        }
    }
}

fn back_substitute(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    let mut x = vec![0.0f64; n];
    for row in (0..n).rev() {
        let mut sum = b.get(row).copied().unwrap_or(0.0);
        for col in (row + 1)..n {
            let aval = a.get(row).and_then(|r| r.get(col)).copied().unwrap_or(0.0);
            sum -= aval * x.get(col).copied().unwrap_or(0.0);
        }
        let diag = a.get(row).and_then(|r| r.get(row)).copied().unwrap_or(0.0);
        if diag.abs() < 1e-12 || !diag.is_finite() {
            return None;
        }
        let val = sum / diag;
        if !val.is_finite() {
            return None;
        }
        if let Some(slot) = x.get_mut(row) {
            *slot = val;
        }
    }
    Some(x)
}

/// Gaussian elimination with partial pivoting for small dense systems `A * x = b`.
pub(crate) fn solve_linear_system(a: &mut [Vec<f64>], b: &mut [f64]) -> Option<Vec<f64>> {
    let n = b.len();
    if n == 0 || a.len() != n || a.iter().any(|row| row.len() != n) {
        return None;
    }
    for col in 0..n {
        let piv = find_pivot_row(a, col)?;
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        eliminate_column(a, b, col);
    }
    back_substitute(a, b)
}

#[cfg(test)]
mod stress_tests {
    use std::time::Instant;

    use effectcraft_raster::Image;

    use super::chroma_key::{ChromaKeyConfig, KeyMode, apply_chroma_key};
    use super::optical_glow::{OpticalGlowConfig, apply_optical_glow};
    use super::particles::{ParticleConfig, ParticlePreset, ParticleSystem};
    use super::planar_tracker::{PlanarQuad, solve_homography_dlt, warp_corner_pin_rgba};
    use super::shape_morph::{MorphShape, ShapeMorphConfig, morph_shapes};
    use super::stylize_pack::{StylizeConfig, StylizeEffectKind, apply_stylize};

    #[test]
    fn stress_5000_particles_step_budget() {
        let cfg = ParticleConfig {
            preset: ParticlePreset::Sparks,
            birth_rate: 5000.0,
            max_particles: 5000,
            budget_scale: 1.0,
            lifetime_sec: 2.0,
            ..ParticleConfig::from_preset(ParticlePreset::Sparks)
        };
        let mut sys = ParticleSystem::new(cfg);
        let t0 = Instant::now();
        for _ in 0..30 {
            sys.step(1.0 / 30.0);
        }
        let elapsed = t0.elapsed();
        assert!(sys.active_count() > 2000, "active count {}", sys.active_count());
        assert!(elapsed.as_secs_f64() < 5.0, "5000-particle step budget too slow: {elapsed:?}");

        let low_cfg = ParticleConfig {
            max_particles: 5000,
            budget_scale: 0.25,
            birth_rate: 5000.0,
            ..ParticleConfig::from_preset(ParticlePreset::Sparks)
        };
        let mut low_sys = ParticleSystem::new(low_cfg);
        low_sys.simulate_to(1.0, 30.0);
        assert!(low_sys.active_count() <= 1250, "budget_scale must cap active particles: {}", low_sys.active_count());
    }

    #[test]
    fn stress_1080p_halation_chroma_key_and_glitch() {
        let mut img = Image::new(1920, 1080);
        for y in 0..1080u32 {
            for x in 0..1920u32 {
                let px = if (700..1220).contains(&x) && (300..780).contains(&y) {
                    [0.95, 0.92, 0.85, 1.0]
                } else {
                    [0.05, 0.88, 0.12, 1.0]
                };
                img.set(x, y, px);
            }
        }

        // 1080p Chroma key + despill with weak-laptop stride=2 and full-res stride=1.
        let key_cfg = ChromaKeyConfig {
            mode: KeyMode::ChromaGreen,
            similarity: 0.35,
            smoothness: 0.12,
            spill_suppression: 0.75,
            preview_stride: 2,
            ..ChromaKeyConfig::default()
        };
        let keyed = apply_chroma_key(&img, None, &key_cfg);
        assert_eq!((keyed.width, keyed.height), (1920, 1080));
        assert!(keyed.get(20, 20)[3] < 0.05, "green screen background must key out");
        assert!(keyed.get(960, 540)[3] > 0.9, "bright subject must remain opaque");

        // 1080p Optical 35mm Halation + Anamorphic glow (preview_stride=2).
        let glow_cfg = OpticalGlowConfig {
            threshold: 0.75,
            halation_intensity: 0.8,
            anamorphic_intensity: 0.5,
            preview_stride: 2,
            ..OpticalGlowConfig::default()
        };
        let halo = apply_optical_glow(&img, &glow_cfg);
        assert_eq!((halo.width, halo.height), (1920, 1080));
        assert!(halo.get(690, 540)[0] > img.get(690, 540)[0], "halation should bleed red outside bright edge");

        // 1080p Glitch + CRT stylize (preview_stride=2).
        let glitch_cfg = StylizeConfig {
            kind: StylizeEffectKind::Glitch,
            intensity: 0.7,
            preview_stride: 2,
            ..StylizeConfig::default()
        };
        let glitched = apply_stylize(&img, None, &glitch_cfg);
        assert_eq!((glitched.width, glitched.height), (1920, 1080));
        assert!(glitched.data.iter().all(|p| p.iter().all(|c| c.is_finite())));
    }

    #[test]
    fn stress_planar_homography_and_shape_morph_invariants() {
        let src = [[0.0, 0.0], [200.0, 0.0], [200.0, 100.0], [0.0, 100.0]];
        let dst = [[24.0, 18.0], [218.0, 32.0], [195.0, 148.0], [12.0, 122.0]];
        let h_opt = solve_homography_dlt(&src, &dst);
        assert!(h_opt.is_some());
        if let Some(h) = h_opt {
            for (s, d) in src.iter().zip(dst.iter()) {
                let p = h.apply(*s);
                let err = (p[0] - d[0]).hypot(p[1] - d[1]);
                assert!(err < 1e-5, "homography reprojection error {err}");
            }
        }
        let fg = Image::filled(64, 64, [0.9, 0.2, 0.1, 1.0]);
        let bg = Image::filled(256, 200, [0.1, 0.1, 0.15, 1.0]);
        let comp = warp_corner_pin_rgba(&fg, &bg, PlanarQuad { corners: dst }, 1);
        assert_eq!((comp.width, comp.height), (256, 200));
        assert!(comp.get(110, 80)[0] > 0.7);

        let sq = MorphShape::regular_polygon([0.0, 0.0], 100.0, 4, 0.0);
        let tri = MorphShape::regular_polygon([0.0, 0.0], 100.0, 3, 1.2);
        let cfg = ShapeMorphConfig { sample_count: 64, ..ShapeMorphConfig::default() };
        let m0 = morph_shapes(&sq, &tri, 0.0, &cfg);
        let m1 = morph_shapes(&sq, &tri, 1.0, &cfg);
        let m_mid = morph_shapes(&sq, &tri, 0.5, &cfg);
        assert_eq!(m0.points.len(), 64);
        assert_eq!(m1.points.len(), 64);
        assert_eq!(m_mid.points.len(), 64);
        assert!(m_mid.twist_cost.is_finite());
    }
}
