//! 8. Broadcast Chroma / Luma / Difference Keyer + Despill.
//!
//! High-precision green/blue/custom color keying in perceptual YCbCr chroma space with
//! luminance-preserving spill suppression, O(N) morphological edge choke/grow, separable
//! matte feathering, and rectangular/polygonal garbage-matte masks.

use effectcraft_raster::Image;
use serde::{Deserialize, Serialize};

use super::{clamp_stride, luma709, premul, resize_bilinear, separable_box_blur_plane, unpremul};

/// Keying algorithm mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum KeyMode {
    #[default]
    ChromaGreen,
    ChromaBlue,
    ChromaCustom([f32; 3]),
    LumaKey,
    DifferenceKey,
}

/// Garbage matte region restricting or excluding areas from the matte.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum GarbageMatte {
    Rect { x0: f64, y0: f64, x1: f64, y1: f64, invert: bool },
    Polygon { points: Vec<[f64; 2]>, invert: bool },
}

impl GarbageMatte {
    /// Returns `true` if pixel `(x, y)` is kept by the garbage matte.
    pub fn keeps(&self, x: f64, y: f64) -> bool {
        let inside = match self {
            Self::Rect { x0, y0, x1, y1, .. } => x >= *x0 && x <= *x1 && y >= *y0 && y <= *y1,
            Self::Polygon { points, .. } => point_in_polygon([x, y], points),
        };
        let invert = match self {
            Self::Rect { invert, .. } | Self::Polygon { invert, .. } => *invert,
        };
        if invert { !inside } else { inside }
    }
}

fn point_in_polygon(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let pi = poly[i];
        let pj = poly[j];
        let crosses = (pi[1] > p[1]) != (pj[1] > p[1]);
        let dy = pj[1] - pi[1];
        if crosses && dy.abs() > 1e-12 {
            let x_int = (pj[0] - pi[0]) * (p[1] - pi[1]) / dy + pi[0];
            if p[0] < x_int {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

/// Complete broadcast keyer configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChromaKeyConfig {
    pub mode: KeyMode,
    /// Distance threshold below which pixels are fully keyed out (`0.0..=1.0`).
    pub similarity: f32,
    /// Soft roll-off width above `similarity` (`0.0..=1.0`).
    pub smoothness: f32,
    /// Despill strength (`0.0..=1.0`).
    pub spill_suppression: f32,
    /// Negative shrinks (chokes) matte edges; positive grows matte edges (`-20..=20` px).
    pub edge_choke: f32,
    /// Soft matte edge blur radius in pixels (`0..=30`).
    pub matte_feather: f32,
    /// Luma key clip bounds (`0.0..=1.0`).
    pub luma_low: f32,
    pub luma_high: f32,
    pub invert_matte: bool,
    pub garbage_matte: Option<GarbageMatte>,
    pub view_matte_only: bool,
    pub preview_stride: u32,
}

impl Default for ChromaKeyConfig {
    fn default() -> Self {
        Self {
            mode: KeyMode::ChromaGreen,
            similarity: 0.34,
            smoothness: 0.14,
            spill_suppression: 0.72,
            edge_choke: 0.0,
            matte_feather: 1.0,
            luma_low: 0.15,
            luma_high: 0.35,
            invert_matte: false,
            garbage_matte: None,
            view_matte_only: false,
            preview_stride: 1,
        }
    }
}

#[inline]
fn rgb_to_cbcr(rgb: [f32; 3]) -> [f32; 2] {
    let cb = -0.168736 * rgb[0] - 0.331264 * rgb[1] + 0.5 * rgb[2];
    let cr = 0.5 * rgb[0] - 0.418688 * rgb[1] - 0.081312 * rgb[2];
    [cb, cr]
}

fn key_rgb(mode: KeyMode) -> [f32; 3] {
    match mode {
        KeyMode::ChromaGreen => [0.06, 0.85, 0.12],
        KeyMode::ChromaBlue => [0.08, 0.22, 0.88],
        KeyMode::ChromaCustom(c) => c,
        KeyMode::LumaKey | KeyMode::DifferenceKey => [0.0, 0.0, 0.0],
    }
}

/// O(1)-per-pixel 1D sliding-window min/max via monotonic deque.
fn morph_1d_line(src: &[f32], dst: &mut [f32], radius: usize, dilate: bool, deque: &mut std::collections::VecDeque<(usize, f32)>) {
    let n = src.len().min(dst.len());
    if n == 0 {
        return;
    }
    deque.clear();
    let push_sample = |dq: &mut std::collections::VecDeque<(usize, f32)>, idx: usize, v: f32| {
        while let Some(&(_, back)) = dq.back() {
            let pop = if dilate { back <= v } else { back >= v };
            if pop {
                dq.pop_back();
            } else {
                break;
            }
        }
        dq.push_back((idx, v));
    };
    for i in 0..radius.min(n) {
        push_sample(deque, i, src[i]);
    }
    for i in 0..n {
        let in_idx = i + radius;
        if in_idx < n {
            push_sample(deque, in_idx, src[in_idx]);
        }
        let min_idx = i.saturating_sub(radius);
        while let Some(&(front_idx, _)) = deque.front() {
            if front_idx < min_idx {
                deque.pop_front();
            } else {
                break;
            }
        }
        dst[i] = deque.front().map_or(src[i], |&(_, v)| v);
    }
}

/// Fast O(W*H) separable 1D morphological erode (min) or dilate (max) via monotonic deque.
fn morph_plane(src: &[f32], w: usize, h: usize, radius: usize, dilate: bool) -> Vec<f32> {
    if w == 0 || h == 0 || radius == 0 || src.len() < w * h {
        return src.to_vec();
    }
    let r = radius.min(20);
    let mut tmp = vec![0.0f32; w * h];
    let mut deque = std::collections::VecDeque::with_capacity(2 * r + 2);
    for y in 0..h {
        let row = y * w;
        morph_1d_line(&src[row..row + w], &mut tmp[row..row + w], r, dilate, &mut deque);
    }
    let mut out = vec![0.0f32; w * h];
    let mut col_in = vec![0.0f32; h];
    let mut col_out = vec![0.0f32; h];
    for x in 0..w {
        for y in 0..h {
            col_in[y] = tmp[y * w + x];
        }
        morph_1d_line(&col_in, &mut col_out, r, dilate, &mut deque);
        for y in 0..h {
            out[y * w + x] = col_out[y];
        }
    }
    out
}

/// Suppress green/blue/custom color spill while preserving perceptual luminance.
fn despill_rgb(rgb: [f32; 3], mode: KeyMode, strength: f32) -> [f32; 3] {
    let s = strength.clamp(0.0, 1.0);
    if s <= 1e-4 {
        return rgb;
    }
    match mode {
        KeyMode::ChromaGreen => {
            let limit = 0.5 * (rgb[0] + rgb[2]);
            let excess = (rgb[1] - limit).max(0.0);
            let ng = rgb[1] - excess * s;
            let l_comp = excess * s * 0.25;
            [(rgb[0] + l_comp).min(1.5), ng.max(0.0), (rgb[2] + l_comp).min(1.5)]
        }
        KeyMode::ChromaBlue => {
            let limit = 0.5 * (rgb[0] + rgb[1]);
            let excess = (rgb[2] - limit).max(0.0);
            let nb = rgb[2] - excess * s;
            let l_comp = excess * s * 0.15;
            [(rgb[0] + l_comp).min(1.5), (rgb[1] + l_comp).min(1.5), nb.max(0.0)]
        }
        KeyMode::ChromaCustom(kc) => {
            let kl = luma709(kc[0], kc[1], kc[2]).max(1e-4);
            let pl = luma709(rgb[0], rgb[1], rgb[2]);
            let [kcb, kcr] = rgb_to_cbcr(kc);
            let [pcb, pcr] = rgb_to_cbcr(rgb);
            let dot = pcb * kcb + pcr * kcr;
            let klen2 = (kcb * kcb + kcr * kcr).max(1e-5);
            let proj = (dot / klen2).clamp(0.0, 1.0) * s;
            let blend = (proj * (pl / kl).clamp(0.0, 1.0)).clamp(0.0, 1.0);
            [
                rgb[0] + (pl - rgb[0]) * blend,
                rgb[1] + (pl - rgb[1]) * blend,
                rgb[2] + (pl - rgb[2]) * blend,
            ]
        }
        KeyMode::LumaKey | KeyMode::DifferenceKey => rgb,
    }
}

/// Extract refined alpha matte in `0.0..=1.0` for `src` (and optional clean `reference_plate`).
pub fn extract_matte(src: &Image, reference_plate: Option<&Image>, cfg: &ChromaKeyConfig) -> Vec<f32> {
    let (w, h) = (src.width as usize, src.height as usize);
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let sim = cfg.similarity.clamp(0.001, 1.0);
    let smooth = cfg.smoothness.clamp(0.001, 1.0);
    let k_cbcr = rgb_to_cbcr(key_rgb(cfg.mode));
    let mut matte = vec![0.0f32; w * h];

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let px = src.data.get(idx).copied().unwrap_or([0.0; 4]);
            let (rgb, src_a) = unpremul(px);
            let raw = match cfg.mode {
                KeyMode::ChromaGreen | KeyMode::ChromaBlue | KeyMode::ChromaCustom(_) => {
                    let cbcr = rgb_to_cbcr(rgb);
                    // Scale Cb/Cr from [-0.5, 0.5] to normalized [-1, 1] so neutral whites/grays
                    // sit at ~0.81 distance from green screen and stay 100% opaque at default similarity.
                    let dist = (cbcr[0] - k_cbcr[0]).hypot(cbcr[1] - k_cbcr[1]) * 2.0;
                    ((dist - sim) / smooth).clamp(0.0, 1.0)
                }
                KeyMode::LumaKey => {
                    let lum = luma709(rgb[0], rgb[1], rgb[2]);
                    let lo = cfg.luma_low.clamp(0.0, 0.999);
                    let hi = cfg.luma_high.clamp(lo + 1e-4, 1.0);
                    ((lum - lo) / (hi - lo)).clamp(0.0, 1.0)
                }
                KeyMode::DifferenceKey => {
                    let ref_px = reference_plate.map_or([0.0; 4], |rp| rp.get_clamped(x as i64, y as i64));
                    let (ref_rgb, _) = unpremul(ref_px);
                    let dist = ((rgb[0] - ref_rgb[0]).powi(2) + (rgb[1] - ref_rgb[1]).powi(2) + (rgb[2] - ref_rgb[2]).powi(2)).sqrt() * 0.57735;
                    ((dist - sim) / smooth).clamp(0.0, 1.0)
                }
            };
            let mut a = if cfg.invert_matte { 1.0 - raw } else { raw } * src_a;
            if let Some(gm) = &cfg.garbage_matte {
                if !gm.keeps(x as f64 + 0.5, y as f64 + 0.5) {
                    a = 0.0;
                }
            }
            matte[idx] = a.clamp(0.0, 1.0);
        }
    }

    let choke_r = cfg.edge_choke.abs().round() as usize;
    if choke_r > 0 {
        matte = morph_plane(&matte, w, h, choke_r, cfg.edge_choke > 0.0);
    }
    let feather_r = cfg.matte_feather.round().clamp(0.0, 30.0) as usize;
    if feather_r > 0 {
        matte = separable_box_blur_plane(&matte, w, h, feather_r, 2);
    }
    matte
}

/// Apply broadcast chroma/luma/difference keying and despill to `src`.
pub fn apply_chroma_key(src: &Image, reference_plate: Option<&Image>, cfg: &ChromaKeyConfig) -> Image {
    if src.is_empty() {
        return src.clone();
    }
    let stride = clamp_stride(cfg.preview_stride);
    let rw = (src.width / stride).max(1);
    let rh = (src.height / stride).max(1);
    let resized_src;
    let work_src: &Image = if stride > 1 {
        resized_src = resize_bilinear(src, rw, rh);
        &resized_src
    } else {
        src
    };
    let resized_ref;
    let work_ref: Option<&Image> = match reference_plate {
        Some(r) if stride > 1 => {
            resized_ref = resize_bilinear(r, rw, rh);
            Some(&resized_ref)
        }
        other => other,
    };

    let matte = extract_matte(work_src, work_ref, cfg);
    let mut out = Image::new(rw, rh);
    for (idx, (&px, &m)) in work_src.data.iter().zip(matte.iter()).enumerate() {
        let res = if cfg.view_matte_only {
            [m, m, m, 1.0]
        } else {
            let (rgb, _) = unpremul(px);
            let clean = despill_rgb(rgb, cfg.mode, cfg.spill_suppression);
            premul(clean, m)
        };
        if let Some(slot) = out.data.get_mut(idx) {
            *slot = res;
        }
    }

    if stride > 1 {
        resize_bilinear(&out, src.width, src.height)
    } else {
        out
    }
}

#[cfg(test)]
mod tests {
    use effectcraft_raster::Image;

    use super::{ChromaKeyConfig, GarbageMatte, KeyMode, apply_chroma_key};

    #[test]
    fn green_screen_keyer_despills_and_applies_garbage_matte() {
        let mut img = Image::filled(96, 64, [0.05, 0.86, 0.10, 1.0]);
        for y in 16..48u32 {
            for x in 24..72u32 {
                // Subject with slight green spill on edges.
                img.set(x, y, [0.78, 0.62, 0.54, 1.0]);
            }
        }
        let cfg = ChromaKeyConfig {
            mode: KeyMode::ChromaGreen,
            similarity: 0.34,
            smoothness: 0.12,
            spill_suppression: 0.85,
            edge_choke: -1.0,
            matte_feather: 1.0,
            garbage_matte: Some(GarbageMatte::Rect { x0: 10.0, y0: 10.0, x1: 86.0, y1: 54.0, invert: false }),
            ..ChromaKeyConfig::default()
        };
        let out = apply_chroma_key(&img, None, &cfg);
        assert!(out.get(2, 2)[3] < 0.01, "outside garbage matte must be transparent");
        assert!(out.get(14, 14)[3] < 0.05, "green screen background must key out");
        assert!(out.get(48, 32)[3] > 0.9, "subject center must remain opaque");
    }

    #[test]
    fn difference_keyer_isolates_moving_foreground() {
        let bg = Image::filled(64, 64, [0.25, 0.30, 0.35, 1.0]);
        let mut fg = bg.clone();
        for y in 20..44u32 {
            for x in 20..44u32 {
                fg.set(x, y, [0.92, 0.22, 0.18, 1.0]);
            }
        }
        let cfg = ChromaKeyConfig { mode: KeyMode::DifferenceKey, similarity: 0.12, smoothness: 0.1, matte_feather: 0.0, ..ChromaKeyConfig::default() };
        let out = apply_chroma_key(&fg, Some(&bg), &cfg);
        assert!(out.get(5, 5)[3] < 0.05);
        assert!(out.get(32, 32)[3] > 0.95);
    }
}
