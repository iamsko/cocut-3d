//! 5. Optical Lens Flares, 35mm Halation & Anamorphic Glow.
//!
//! Physically-inspired soft-knee threshold extraction, separable multi-octave bloom pyramid,
//! warm red 35mm film halation bleed around bright highlights, horizontal anamorphic streaks
//! with chromatic dispersion, and procedural polygonal iris lens flares.

use effectcraft_raster::Image;
use serde::{Deserialize, Serialize};

use super::{box_blur_h_rgba, clamp_stride, downsample_half, luma709, resize_bilinear, separable_box_blur_rgba, unpremul};

/// Configuration for optical bloom, 35mm film halation, anamorphic streaks, and iris lens flares.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OpticalGlowConfig {
    pub threshold: f32,
    pub knee: f32,
    pub bloom_intensity: f32,
    pub bloom_radius: usize,
    pub octaves: usize,
    pub halation_intensity: f32,
    pub halation_radius: usize,
    pub halation_tint: [f32; 3],
    pub anamorphic_intensity: f32,
    pub anamorphic_length: usize,
    pub anamorphic_tint: [f32; 3],
    pub chromatic_dispersion: f32,
    pub flare_intensity: f32,
    /// Normalized light-source origin `(0..1, 0..1)` for procedural iris flare ghosts.
    pub flare_origin: [f32; 2],
    pub iris_blades: u32,
    pub preview_stride: u32,
}

impl Default for OpticalGlowConfig {
    fn default() -> Self {
        Self {
            threshold: 0.72,
            knee: 0.25,
            bloom_intensity: 0.65,
            bloom_radius: 4,
            octaves: 4,
            halation_intensity: 0.55,
            halation_radius: 7,
            halation_tint: [1.0, 0.22, 0.06],
            anamorphic_intensity: 0.45,
            anamorphic_length: 36,
            anamorphic_tint: [0.32, 0.68, 1.0],
            chromatic_dispersion: 2.5,
            flare_intensity: 0.35,
            flare_origin: [0.28, 0.30],
            iris_blades: 6,
            preview_stride: 1,
        }
    }
}

/// Extract bright pixels above `threshold` with a smooth quadratic soft knee.
fn extract_highlights(img: &Image, threshold: f32, knee: f32) -> Image {
    let mut out = Image::new(img.width, img.height);
    let thr = threshold.max(0.0);
    let k = knee.max(1e-4);
    for (dst, &px) in out.data.iter_mut().zip(img.data.iter()) {
        let (rgb, a) = unpremul(px);
        if a <= 1e-5 {
            continue;
        }
        let lum = luma709(rgb[0], rgb[1], rgb[2]).max(rgb[0].max(rgb[1]).max(rgb[2]));
        let soft = (lum - thr + k).clamp(0.0, 2.0 * k);
        let contrib = (lum - thr).max(0.0) + (soft * soft) / (4.0 * k);
        let weight = if lum > 1e-5 { (contrib / lum).min(4.0) } else { 0.0 };
        *dst = [px[0] * weight, px[1] * weight, px[2] * weight, (px[3] * weight).min(1.0)];
    }
    out
}

/// Multi-octave progressive pyramid bloom (downsample -> blur -> coarsest-to-finest upsample,
/// avoiding redundant full-res temporary allocations on weak laptops).
fn compute_multioctave_bloom(highlights: &Image, octaves: usize, radius: usize) -> Image {
    let levels = octaves.clamp(1, 5);
    let r = radius.clamp(1, 16);
    let mut mip_blurred: Vec<(Image, f32)> = Vec::with_capacity(levels);
    let mut weight_sum = 0.0f32;

    let first = separable_box_blur_rgba(highlights, r, 2);
    mip_blurred.push((first, 1.0));
    weight_sum += 1.0;

    for oct in 1..levels {
        let Some((prev, _)) = mip_blurred.last() else { break };
        if prev.width <= 4 || prev.height <= 4 {
            break;
        }
        let down = downsample_half(prev);
        let blurred = separable_box_blur_rgba(&down, r, 2);
        let w = 1.0 / (1.0 + oct as f32 * 0.45);
        weight_sum += w;
        mip_blurred.push((blurred, w));
    }

    // Progressive coarsest-to-finest accumulation (total memory <= ~1.33x single frame).
    let Some((mut acc, last_w)) = mip_blurred.pop() else {
        return Image::new(highlights.width, highlights.height);
    };
    for p in &mut acc.data {
        p[0] *= last_w;
        p[1] *= last_w;
        p[2] *= last_w;
        p[3] = (p[3] * last_w).min(1.0);
    }
    while let Some((mut fine, w)) = mip_blurred.pop() {
        let up = resize_bilinear(&acc, fine.width, fine.height);
        for (dst, src) in fine.data.iter_mut().zip(up.data.iter()) {
            dst[0] = dst[0] * w + src[0];
            dst[1] = dst[1] * w + src[1];
            dst[2] = dst[2] * w + src[2];
            dst[3] = (dst[3] * w + src[3]).min(1.0);
        }
        acc = fine;
    }

    if weight_sum > 1e-5 {
        let inv = 1.0 / weight_sum;
        for p in &mut acc.data {
            p[0] *= inv;
            p[1] *= inv;
            p[2] *= inv;
        }
    }
    acc
}

/// 35mm film halation: red-emulsion scatter halo bleeding around strong highlight borders.
fn compute_film_halation(highlights: &Image, radius: usize, tint: [f32; 3]) -> Image {
    let half = downsample_half(highlights);
    let r = (radius / 2).clamp(1, 24);
    let blurred = separable_box_blur_rgba(&half, r, 3);
    let mut up = resize_bilinear(&blurred, highlights.width, highlights.height);
    for p in &mut up.data {
        let energy = luma709(p[0], p[1], p[2]);
        p[0] = (p[0] * 0.6 + energy * 0.8) * tint[0];
        p[1] = (p[1] * 0.4 + energy * 0.5) * tint[1];
        p[2] = (p[2] * 0.25 + energy * 0.3) * tint[2];
    }
    up
}

/// Wide horizontal anamorphic streak with subtle chromatic dispersion (R/B horizontal shift).
fn compute_anamorphic_streak(highlights: &Image, length: usize, tint: [f32; 3], dispersion: f32) -> Image {
    let half = downsample_half(highlights);
    let len = (length / 2).clamp(2, 96);
    let pass1 = box_blur_h_rgba(&half, len);
    let pass2 = box_blur_h_rgba(&pass1, len / 2 + 1);
    let streak = resize_bilinear(&pass2, highlights.width, highlights.height);
    let shift = dispersion.round() as i64;
    let mut out = Image::new(highlights.width, highlights.height);
    for y in 0..highlights.height {
        for x in 0..highlights.width {
            let xi = i64::from(x);
            let yi = i64::from(y);
            let r = streak.get_clamped(xi - shift, yi)[0] * tint[0];
            let g = streak.get_clamped(xi, yi)[1] * tint[1];
            let b = streak.get_clamped(xi + shift, yi)[2] * tint[2];
            out.set(x, y, [r, g, b, (r.max(g).max(b)).min(1.0)]);
        }
    }
    out
}

/// Polygonal aperture distance function (`blades` in 5..=8).
#[inline]
fn polygon_sdf(dx: f32, dy: f32, radius: f32, blades: u32) -> f32 {
    let n = blades.clamp(5, 8) as f32;
    let ang = dy.atan2(dx);
    let sector = std::f32::consts::TAU / n;
    let local = ((ang % sector) + sector) % sector - sector * 0.5;
    let r = dx.hypot(dy);
    let poly_r = radius * (sector * 0.5).cos() / local.cos().max(0.2);
    r - poly_r
}

fn splat_iris_ghost(dst: &mut Image, center: [f32; 2], rad: f32, tint: [f32; 3], scale: f32, blades: u32) {
    let w = dst.width as f32;
    let h = dst.height as f32;
    let pad = rad * 1.45;
    let x0 = (center[0] - pad).floor().max(0.0) as u32;
    let x1 = (center[0] + pad).ceil().min(w - 1.0) as u32;
    let y0 = (center[1] - pad).floor().max(0.0) as u32;
    let y1 = (center[1] + pad).ceil().min(h - 1.0) as u32;

    for y in y0..=y1 {
        let dy = y as f32 + 0.5 - center[1];
        for x in x0..=x1 {
            let dx = x as f32 + 0.5 - center[0];
            let sd = polygon_sdf(dx, dy, rad, blades);
            if sd > rad * 0.35 {
                continue;
            }
            let rim = (-((sd / (rad * 0.18)).powi(2))).exp();
            let core = if sd < 0.0 { 0.35 * (1.0 + sd / rad).clamp(0.0, 1.0) } else { 0.0 };
            let g = (rim * 0.75 + core) * scale;
            let idx = (y as usize) * (dst.width as usize) + (x as usize);
            if let Some(px) = dst.data.get_mut(idx) {
                px[0] += tint[0] * g;
                px[1] += tint[1] * g;
                px[2] += tint[2] * g;
                px[3] = px[3].max((g * 0.5).min(1.0));
            }
        }
    }
}

/// Add procedural polygonal iris ghosts along the optical axis through frame center.
fn add_iris_flares(dst: &mut Image, cfg: &OpticalGlowConfig) {
    if cfg.flare_intensity <= 1e-4 || dst.is_empty() {
        return;
    }
    let w = dst.width as f32;
    let h = dst.height as f32;
    let ox = cfg.flare_origin[0].clamp(-0.2, 1.2) * w;
    let oy = cfg.flare_origin[1].clamp(-0.2, 1.2) * h;
    let vx = w * 0.5 - ox;
    let vy = h * 0.5 - oy;
    let min_dim = w.min(h);

    let ghosts: [(f32, f32, [f32; 3], f32); 5] = [
        (0.0, 0.055, [1.0, 0.94, 0.85], 0.95),
        (0.55, 0.042, [0.45, 0.82, 1.0], 0.40),
        (1.15, 0.075, [1.0, 0.55, 0.28], 0.32),
        (1.65, 0.050, [0.55, 1.0, 0.78], 0.36),
        (2.15, 0.095, [0.82, 0.45, 1.0], 0.28),
    ];
    for (t, r_frac, tint, strength) in ghosts {
        let rad = (min_dim * r_frac).max(4.0);
        splat_iris_ghost(dst, [ox + vx * t, oy + vy * t], rad, tint, cfg.flare_intensity * strength, cfg.iris_blades);
    }
}

/// Apply physically-inspired optical bloom, 35mm halation, anamorphic streaks, and iris lens flares.
pub fn apply_optical_glow(src: &Image, cfg: &OpticalGlowConfig) -> Image {
    if src.is_empty() {
        return src.clone();
    }
    let stride = clamp_stride(cfg.preview_stride);
    let work_w = (src.width / stride).max(1);
    let work_h = (src.height / stride).max(1);
    let resized;
    let work: &Image = if stride > 1 {
        resized = resize_bilinear(src, work_w, work_h);
        &resized
    } else {
        src
    };

    let highlights = extract_highlights(work, cfg.threshold, cfg.knee);
    let mut glow_acc = Image::new(work_w, work_h);

    if cfg.bloom_intensity > 1e-4 {
        let bloom = compute_multioctave_bloom(&highlights, cfg.octaves, cfg.bloom_radius);
        for (dst, s) in glow_acc.data.iter_mut().zip(bloom.data.iter()) {
            dst[0] += s[0] * cfg.bloom_intensity;
            dst[1] += s[1] * cfg.bloom_intensity;
            dst[2] += s[2] * cfg.bloom_intensity;
        }
    }
    if cfg.halation_intensity > 1e-4 {
        let halo = compute_film_halation(&highlights, cfg.halation_radius, cfg.halation_tint);
        for (dst, s) in glow_acc.data.iter_mut().zip(halo.data.iter()) {
            dst[0] += s[0] * cfg.halation_intensity;
            dst[1] += s[1] * cfg.halation_intensity;
            dst[2] += s[2] * cfg.halation_intensity;
        }
    }
    if cfg.anamorphic_intensity > 1e-4 {
        let anam = compute_anamorphic_streak(&highlights, cfg.anamorphic_length, cfg.anamorphic_tint, cfg.chromatic_dispersion);
        for (dst, s) in glow_acc.data.iter_mut().zip(anam.data.iter()) {
            dst[0] += s[0] * cfg.anamorphic_intensity;
            dst[1] += s[1] * cfg.anamorphic_intensity;
            dst[2] += s[2] * cfg.anamorphic_intensity;
        }
    }
    add_iris_flares(&mut glow_acc, cfg);

    let full_glow = if stride > 1 { resize_bilinear(&glow_acc, src.width, src.height) } else { glow_acc };
    let mut out = src.clone();
    for (dst, g) in out.data.iter_mut().zip(full_glow.data.iter()) {
        // Screen-like highlight-preserving blend that avoids harsh clipping.
        for c in 0..3 {
            let add = g[c].max(0.0);
            dst[c] = dst[c] + add * (1.0 - 0.25 * dst[c].clamp(0.0, 1.0));
        }
        let g_lum = luma709(g[0], g[1], g[2]).clamp(0.0, 1.0);
        dst[3] = (dst[3] + g_lum * (1.0 - dst[3])).clamp(0.0, 1.0);
    }
    out
}

#[cfg(test)]
mod tests {
    use effectcraft_raster::Image;

    use super::{OpticalGlowConfig, apply_optical_glow};

    #[test]
    fn halation_bleeds_warm_red_and_anamorphic_streaks_horizontally() {
        let mut src = Image::filled(160, 100, [0.02, 0.02, 0.02, 1.0]);
        for y in 42..58u32 {
            for x in 72..88u32 {
                src.set(x, y, [1.0, 1.0, 1.0, 1.0]);
            }
        }
        let cfg = OpticalGlowConfig {
            threshold: 0.6,
            bloom_intensity: 0.4,
            halation_intensity: 0.9,
            anamorphic_intensity: 0.8,
            flare_intensity: 0.25,
            ..OpticalGlowConfig::default()
        };
        let out = apply_optical_glow(&src, &cfg);
        let beside = out.get(64, 50);
        assert!(beside[0] > 0.08, "expected strong red halation beside bright block, got {beside:?}");
        let far_h = out.get(35, 50);
        let far_v = out.get(80, 12);
        assert!(far_h[2] > far_v[2], "anamorphic blue streak should extend farther horizontally");
    }
}
