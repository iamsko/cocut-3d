//! 10. Procedural Glitch, CRT, VHS, Pixel-Sort, Halftone & Luma-Displacement Pack.
//!
//! Real-time weak-laptop-optimized stylization suite with scanlines, phosphor bloom, RGB
//! chromatic split, threshold pixel-sorting, VHS tracking jitter, rotated halftone screens,
//! and luma-map pixel displacement.

use effectcraft_raster::{Image, Px};
use serde::{Deserialize, Serialize};

use super::{box_blur_h_rgba, clamp_stride, luma709, premul, resize_bilinear, separable_box_blur_rgba, unpremul};

/// Stylize effect variant.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum StylizeEffectKind {
    #[default]
    Glitch,
    Crt,
    Vhs,
    PixelSort,
    Halftone,
    LumaDisplace,
}

/// Configuration for the procedural stylize pack.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StylizeConfig {
    pub kind: StylizeEffectKind,
    pub intensity: f32,
    pub time_sec: f64,
    pub seed: u32,
    pub scanline_density: f32,
    pub phosphor_bloom: f32,
    pub rgb_split_px: f32,
    pub sort_threshold_lo: f32,
    pub sort_threshold_hi: f32,
    pub sort_vertical: bool,
    pub vhs_tracking_jitter: f32,
    pub halftone_cell_px: f32,
    pub displace_x_px: f32,
    pub displace_y_px: f32,
    pub preview_stride: u32,
}

impl Default for StylizeConfig {
    fn default() -> Self {
        Self {
            kind: StylizeEffectKind::Glitch,
            intensity: 0.75,
            time_sec: 0.0,
            seed: 42,
            scanline_density: 0.45,
            phosphor_bloom: 0.35,
            rgb_split_px: 5.0,
            sort_threshold_lo: 0.25,
            sort_threshold_hi: 0.82,
            sort_vertical: false,
            vhs_tracking_jitter: 6.0,
            halftone_cell_px: 6.0,
            displace_x_px: 18.0,
            displace_y_px: 12.0,
            preview_stride: 1,
        }
    }
}

#[inline]
fn hash_u32(v: u32) -> f32 {
    let mut x = v.wrapping_mul(0x9e37_79b1);
    x ^= x >> 16;
    x = x.wrapping_mul(0x85eb_ca77);
    x ^= x >> 13;
    (x & 0x00ff_ffff) as f32 / 16_777_216.0
}

fn apply_glitch(src: &Image, cfg: &StylizeConfig) -> Image {
    let mut out = Image::new(src.width, src.height);
    let time_bucket = (cfg.time_sec * 18.0).floor() as u32;
    let split = (cfg.rgb_split_px * cfg.intensity).round() as i64;
    let slice_h = ((src.height / 18).max(4)) as u32;

    for y in 0..src.height {
        let band = y / slice_h;
        let h = hash_u32(band ^ (time_bucket.wrapping_mul(193)) ^ cfg.seed);
        let shift = if h > 0.68 {
            ((h - 0.68) * 3.1 * 28.0 * cfg.intensity * if band % 2 == 0 { 1.0 } else { -1.0 }).round() as i64
        } else {
            0
        };
        let dropout = hash_u32(y.wrapping_mul(17) ^ time_bucket ^ cfg.seed) > (0.985 - 0.04 * cfg.intensity);
        for x in 0..src.width {
            let bx = i64::from(x) + shift;
            let yi = i64::from(y);
            let r = src.get_clamped(bx + split, yi)[0];
            let g = src.get_clamped(bx, yi)[1];
            let b = src.get_clamped(bx - split, yi)[2];
            let a = src.get_clamped(bx, yi)[3];
            let px = if dropout { [r * 0.35 + 0.12 * a, g * 0.35 + 0.12 * a, b * 0.35 + 0.12 * a, a] } else { [r, g, b, a] };
            out.set(x, y, px);
        }
    }
    out
}

fn apply_crt(src: &Image, cfg: &StylizeConfig) -> Image {
    let mut out = Image::new(src.width, src.height);
    let w = src.width as f64;
    let h = src.height as f64;
    let curv = 0.14 * f64::from(cfg.intensity.clamp(0.0, 1.5));
    let scan_strength = cfg.scanline_density.clamp(0.0, 0.9) * cfg.intensity.clamp(0.0, 1.0);
    let split = f64::from(cfg.rgb_split_px * 0.35 * cfg.intensity);

    for y in 0..src.height {
        let ny = (f64::from(y) + 0.5) / h * 2.0 - 1.0;
        let scan = 1.0 - scan_strength * (0.5 + 0.5 * (y as f32 * std::f32::consts::PI).cos());
        for x in 0..src.width {
            let nx = (f64::from(x) + 0.5) / w * 2.0 - 1.0;
            let r2 = nx * nx + ny * ny;
            let sx = ((nx * (1.0 + curv * r2)) * 0.5 + 0.5) * w;
            let sy = ((ny * (1.0 + curv * r2)) * 0.5 + 0.5) * h;
            if sx < 0.0 || sy < 0.0 || sx >= w || sy >= h {
                out.set(x, y, [0.0, 0.0, 0.0, 1.0]);
                continue;
            }
            let r = src.sample_bilinear(sx - split, sy)[0];
            let g = src.sample_bilinear(sx, sy)[1];
            let b = src.sample_bilinear(sx + split, sy)[2];
            let a = src.sample_bilinear(sx, sy)[3];
            // Aperture-grille RGB phosphor triad boost.
            let mask = match x % 3 {
                0 => [1.08, 0.94, 0.94],
                1 => [0.94, 1.08, 0.94],
                _ => [0.94, 0.94, 1.08],
            };
            let vig = (1.0 - 0.24 * r2 as f32).clamp(0.2, 1.0);
            let k = scan * vig;
            out.set(x, y, [r * mask[0] * k, g * mask[1] * k, b * mask[2] * k, a]);
        }
    }

    if cfg.phosphor_bloom > 1e-3 {
        let bloom = separable_box_blur_rgba(&out, 3, 2);
        let b_amt = cfg.phosphor_bloom.clamp(0.0, 1.0) * 0.65;
        for (dst, bl) in out.data.iter_mut().zip(bloom.data.iter()) {
            dst[0] = (dst[0] + bl[0] * b_amt).min(1.5);
            dst[1] = (dst[1] + bl[1] * b_amt).min(1.5);
            dst[2] = (dst[2] + bl[2] * b_amt).min(1.5);
        }
    }
    out
}

fn apply_vhs(src: &Image, cfg: &StylizeConfig) -> Image {
    let chroma_soft = box_blur_h_rgba(src, 3);
    let mut out = Image::new(src.width, src.height);
    let t = cfg.time_sec as f32;
    let jitter = cfg.vhs_tracking_jitter * cfg.intensity;
    let head_band_start = (src.height as f32 * 0.90) as u32;

    for y in 0..src.height {
        let wave = (y as f32 * 0.08 + t * 9.0).sin() * jitter * 0.45;
        let line_rng = hash_u32(y ^ ((t * 30.0) as u32).wrapping_mul(31) ^ cfg.seed) - 0.5;
        let head_shift = if y >= head_band_start { line_rng * jitter * 4.5 } else { line_rng * jitter * 0.4 };
        let dx = (wave + head_shift).round() as i64;
        let chroma_delay = (3.0 * cfg.intensity).round() as i64;

        for x in 0..src.width {
            let xi = i64::from(x) + dx;
            let yi = i64::from(y);
            let sharp = src.get_clamped(xi, yi);
            let soft = chroma_soft.get_clamped(xi + chroma_delay, yi);
            let (s_rgb, a) = unpremul(sharp);
            let (c_rgb, _) = unpremul(soft);
            let y_luma = luma709(s_rgb[0], s_rgb[1], s_rgb[2]);
            let c_luma = luma709(c_rgb[0], c_rgb[1], c_rgb[2]);
            let grain = (hash_u32(x.wrapping_mul(73) ^ y.wrapping_mul(151) ^ cfg.seed) - 0.5) * 0.07 * cfg.intensity;
            let rgb = [
                (y_luma + (c_rgb[0] - c_luma) + grain).clamp(0.0, 1.2),
                (y_luma + (c_rgb[1] - c_luma) + grain).clamp(0.0, 1.2),
                (y_luma + (c_rgb[2] - c_luma) + grain).clamp(0.0, 1.2),
            ];
            out.set(x, y, premul(rgb, a));
        }
    }
    out
}

fn sort_pixel_line(line: &mut [Px], lo: f32, hi: f32) {
    let mut i = 0usize;
    let n = line.len();
    while i < n {
        let lum = |p: Px| {
            let (rgb, _) = unpremul(p);
            luma709(rgb[0], rgb[1], rgb[2])
        };
        if !(lo..=hi).contains(&lum(line[i])) {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && (lo..=hi).contains(&lum(line[i])) {
            i += 1;
        }
        if i > start + 1 {
            line[start..i].sort_by(|&a, &b| lum(a).total_cmp(&lum(b)));
        }
    }
}

fn apply_pixel_sort(src: &Image, cfg: &StylizeConfig) -> Image {
    let mut out = src.clone();
    let lo = cfg.sort_threshold_lo.clamp(0.0, 0.97);
    let hi = cfg.sort_threshold_hi.clamp(lo + 0.02, 1.0);
    let w = src.width as usize;
    let h = src.height as usize;

    if !cfg.sort_vertical {
        for y in 0..h {
            if let Some(row) = out.data.get_mut(y * w..(y + 1) * w) {
                sort_pixel_line(row, lo, hi);
            }
        }
    } else {
        let mut col = vec![[0.0f32; 4]; h];
        for x in 0..w {
            for y in 0..h {
                col[y] = out.data.get(y * w + x).copied().unwrap_or([0.0; 4]);
            }
            sort_pixel_line(&mut col, lo, hi);
            for y in 0..h {
                if let Some(slot) = out.data.get_mut(y * w + x) {
                    *slot = col[y];
                }
            }
        }
    }
    out
}

fn apply_halftone(src: &Image, cfg: &StylizeConfig) -> Image {
    let mut out = Image::new(src.width, src.height);
    let cell = cfg.halftone_cell_px.clamp(3.0, 32.0);
    let angle = (0.42 + cfg.time_sec as f32 * 0.15).sin_cos();
    let (sa, ca) = angle;

    for y in 0..src.height {
        let fy = y as f32 + 0.5;
        for x in 0..src.width {
            let fx = x as f32 + 0.5;
            let px = src.get(i64::from(x), i64::from(y));
            let (rgb, a) = unpremul(px);
            let lum = luma709(rgb[0], rgb[1], rgb[2]).clamp(0.0, 1.0);
            let rx = (fx * ca - fy * sa) / cell;
            let ry = (fx * sa + fy * ca) / cell;
            let cx = rx - rx.floor() - 0.5;
            let cy = ry - ry.floor() - 0.5;
            let dist = cx.hypot(cy);
            let dot_r = (0.52 * lum.sqrt()).clamp(0.02, 0.52);
            let cov = ((dot_r - dist) * cell + 0.5).clamp(0.0, 1.0);
            let blend = cfg.intensity.clamp(0.0, 1.0);
            let dot_col = [rgb[0] * cov, rgb[1] * cov, rgb[2] * cov];
            let mixed = [
                rgb[0] + (dot_col[0] - rgb[0]) * blend,
                rgb[1] + (dot_col[1] - rgb[1]) * blend,
                rgb[2] + (dot_col[2] - rgb[2]) * blend,
            ];
            out.set(x, y, premul(mixed, a));
        }
    }
    out
}

fn apply_luma_displace(src: &Image, map: Option<&Image>, cfg: &StylizeConfig) -> Image {
    let mut out = Image::new(src.width, src.height);
    let disp_src = map.unwrap_or(src);
    let dx_max = f64::from(cfg.displace_x_px * cfg.intensity);
    let dy_max = f64::from(cfg.displace_y_px * cfg.intensity);

    for y in 0..src.height {
        for x in 0..src.width {
            let mp = disp_src.get_clamped(i64::from(x), i64::from(y));
            let (mrgb, _) = unpremul(mp);
            let shift = f64::from(luma709(mrgb[0], mrgb[1], mrgb[2]) - 0.5) * 2.0;
            let sx = f64::from(x) + 0.5 + shift * dx_max;
            let sy = f64::from(y) + 0.5 + shift * dy_max;
            out.set(x, y, src.sample_bilinear_clamped(sx, sy));
        }
    }
    out
}

/// Apply the selected procedural stylize pass (`Glitch`, `Crt`, `Vhs`, `PixelSort`, `Halftone`, `LumaDisplace`).
pub fn apply_stylize(src: &Image, displacement_map: Option<&Image>, cfg: &StylizeConfig) -> Image {
    if src.is_empty() {
        return src.clone();
    }
    let stride = clamp_stride(cfg.preview_stride);
    let rw = (src.width / stride).max(1);
    let rh = (src.height / stride).max(1);
    let resized_src;
    let work: &Image = if stride > 1 {
        resized_src = resize_bilinear(src, rw, rh);
        &resized_src
    } else {
        src
    };
    let resized_map;
    let work_map: Option<&Image> = match displacement_map {
        Some(m) if stride > 1 => {
            resized_map = resize_bilinear(m, rw, rh);
            Some(&resized_map)
        }
        other => other,
    };

    let styled = match cfg.kind {
        StylizeEffectKind::Glitch => apply_glitch(work, cfg),
        StylizeEffectKind::Crt => apply_crt(work, cfg),
        StylizeEffectKind::Vhs => apply_vhs(work, cfg),
        StylizeEffectKind::PixelSort => apply_pixel_sort(work, cfg),
        StylizeEffectKind::Halftone => apply_halftone(work, cfg),
        StylizeEffectKind::LumaDisplace => apply_luma_displace(work, work_map, cfg),
    };

    if stride > 1 {
        resize_bilinear(&styled, src.width, src.height)
    } else {
        styled
    }
}

#[cfg(test)]
mod tests {
    use effectcraft_raster::Image;

    use super::{StylizeConfig, StylizeEffectKind, apply_stylize};

    #[test]
    fn all_six_stylize_modes_run_cleanly_and_modify_pixels() {
        let mut src = Image::new(128, 96);
        for y in 0..96u32 {
            for x in 0..128u32 {
                let r = x as f32 / 128.0;
                let g = y as f32 / 96.0;
                let b = ((x ^ y) as f32 / 128.0).clamp(0.0, 1.0);
                src.set(x, y, [r, g, b, 1.0]);
            }
        }
        let kinds = [
            StylizeEffectKind::Glitch,
            StylizeEffectKind::Crt,
            StylizeEffectKind::Vhs,
            StylizeEffectKind::PixelSort,
            StylizeEffectKind::Halftone,
            StylizeEffectKind::LumaDisplace,
        ];
        for kind in kinds {
            let out = apply_stylize(&src, None, &StylizeConfig { kind, intensity: 0.8, ..StylizeConfig::default() });
            assert_eq!((out.width, out.height), (128, 96));
            assert!(out.data.iter().all(|p| p.iter().all(|c| c.is_finite())));
            assert_ne!(out.data, src.data, "{kind:?} should visibly transform pixels");
        }
    }
}
