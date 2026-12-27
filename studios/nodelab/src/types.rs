//! Core strongly-typed sockets, buffers, coercion rules, and evaluation context for CoCut NodeLab.

use std::sync::Arc;

use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSliceMut};
use serde::{Deserialize, Serialize};

/// Maximum side dimension allowed for CPU evaluation to protect weak laptops from OOM.
pub const MAX_EVAL_SIDE: u32 = 2048;

/// Sanitize a floating-point value, replacing `NaN` / `±Inf` with `fallback`.
#[inline]
pub fn sanitize_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

/// Sanitize and clamp a floating-point value into `[min, max]`.
#[inline]
pub fn clamp_finite(v: f32, min: f32, max: f32) -> f32 {
    sanitize_f32(v, min).clamp(min, max)
}

/// Convert a normalized `0.0..=1.0` float channel to `u8`.
#[inline]
pub fn f32_to_u8(v: f32) -> u8 {
    (clamp_finite(v, 0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Compute Rec.709 perceptual luminance of an RGBA color.
#[inline]
pub fn rgba_luma(c: [f32; 4]) -> f32 {
    clamp_finite(c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722, 0.0, 1.0)
}

/// Strongly typed data socket kinds carried across NodeLab wires.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SocketType {
    Scalar,
    Vec2,
    Color,
    Image,
    Mask,
    Sdf,
    AudioFft,
}

impl SocketType {
    /// Human-readable short label for UI tooltips and command output.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Scalar => "Scalar",
            Self::Vec2 => "Vec2",
            Self::Color => "Color",
            Self::Image => "Image",
            Self::Mask => "Mask",
            Self::Sdf => "SDF",
            Self::AudioFft => "Audio FFT",
        }
    }

    /// Crisp Dark Studio semantic socket RGB color.
    pub const fn rgb(self) -> [u8; 3] {
        match self {
            Self::Scalar => [164, 171, 184],
            Self::Vec2 => [91, 155, 213],
            Self::Color => [226, 178, 76],
            Self::Image => [98, 178, 134],
            Self::Mask => [220, 224, 232],
            Self::Sdf => [167, 123, 202],
            Self::AudioFft => [216, 108, 117],
        }
    }

    /// Returns `true` when `from` can safely coerce into `to` without runtime failure.
    pub const fn can_coerce(from: Self, to: Self) -> bool {
        if matches!((from, to), (Self::Scalar, Self::Scalar) | (Self::Vec2, Self::Vec2) | (Self::Color, Self::Color) | (Self::Image, Self::Image) | (Self::Mask, Self::Mask) | (Self::Sdf, Self::Sdf) | (Self::AudioFft, Self::AudioFft)) {
            return true;
        }
        matches!(
            (from, to),
            (Self::Scalar, Self::Vec2 | Self::Color | Self::Image | Self::Mask | Self::Sdf)
                | (Self::Vec2, Self::Scalar | Self::Color | Self::Image)
                | (Self::Color, Self::Scalar | Self::Image | Self::Mask)
                | (Self::Image, Self::Scalar | Self::Color | Self::Mask | Self::Sdf)
                | (Self::Mask, Self::Scalar | Self::Color | Self::Image | Self::Sdf)
                | (Self::Sdf, Self::Scalar | Self::Color | Self::Image | Self::Mask)
                | (Self::AudioFft, Self::Scalar | Self::Color | Self::Image | Self::Mask)
        )
    }
}

/// Fast contiguous RGBA `f32` image buffer with safe bilinear sampling and parallel generation.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageBuffer {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<[f32; 4]>,
}

impl ImageBuffer {
    /// Create a filled buffer, safely clamping `0` sides to `1` and capping at [`MAX_EVAL_SIDE`].
    pub fn new_filled(width: u32, height: u32, color: [f32; 4]) -> Self {
        let w = width.clamp(1, MAX_EVAL_SIDE);
        let h = height.clamp(1, MAX_EVAL_SIDE);
        let safe = [
            sanitize_f32(color[0], 0.0),
            sanitize_f32(color[1], 0.0),
            sanitize_f32(color[2], 0.0),
            clamp_finite(color[3], 0.0, 1.0),
        ];
        let count = (w as usize).saturating_mul(h as usize);
        Self { width: w, height: h, pixels: vec![safe; count] }
    }

    /// Generate an image buffer in parallel across rows with zero per-pixel heap allocation.
    pub fn from_fn_parallel<F>(width: u32, height: u32, f: F) -> Self
    where
        F: Fn(u32, u32, f32, f32) -> [f32; 4] + Sync,
    {
        let w = width.clamp(1, MAX_EVAL_SIDE);
        let h = height.clamp(1, MAX_EVAL_SIDE);
        let wu = w as usize;
        let hu = h as usize;
        let inv_w = 1.0 / (w as f32);
        let inv_h = 1.0 / (h as f32);
        let mut pixels = vec![[0.0f32; 4]; wu.saturating_mul(hu)];
        if wu.saturating_mul(hu) >= 4096 {
            pixels.par_chunks_mut(wu).enumerate().for_each(|(y, row)| {
                let v = (y as f32 + 0.5) * inv_h;
                for (x, dst) in row.iter_mut().enumerate() {
                    let u = (x as f32 + 0.5) * inv_w;
                    let c = f(x as u32, y as u32, u, v);
                    *dst = [
                        sanitize_f32(c[0], 0.0),
                        sanitize_f32(c[1], 0.0),
                        sanitize_f32(c[2], 0.0),
                        clamp_finite(c[3], 0.0, 1.0),
                    ];
                }
            });
        } else {
            for y in 0..hu {
                let v = (y as f32 + 0.5) * inv_h;
                let row_off = y * wu;
                for x in 0..wu {
                    let u = (x as f32 + 0.5) * inv_w;
                    let c = f(x as u32, y as u32, u, v);
                    if let Some(dst) = pixels.get_mut(row_off + x) {
                        *dst = [
                            sanitize_f32(c[0], 0.0),
                            sanitize_f32(c[1], 0.0),
                            sanitize_f32(c[2], 0.0),
                            clamp_finite(c[3], 0.0, 1.0),
                        ];
                    }
                }
            }
        }
        Self { width: w, height: h, pixels }
    }

    /// Safe integer pixel read with edge clamping.
    #[inline]
    pub fn get_clamped(&self, x: i32, y: i32) -> [f32; 4] {
        if self.width == 0 || self.height == 0 || self.pixels.is_empty() {
            return [0.0, 0.0, 0.0, 1.0];
        }
        let cx = x.clamp(0, self.width as i32 - 1) as usize;
        let cy = y.clamp(0, self.height as i32 - 1) as usize;
        self.pixels
            .get(cy.saturating_mul(self.width as usize).saturating_add(cx))
            .copied()
            .unwrap_or([0.0, 0.0, 0.0, 1.0])
    }

    /// Smooth bilinear UV sampling with wrap or clamp.
    pub fn sample_bilinear(&self, u: f32, v: f32, wrap: bool) -> [f32; 4] {
        if self.width == 0 || self.height == 0 || self.pixels.is_empty() {
            return [0.0, 0.0, 0.0, 1.0];
        }
        let su = if wrap { sanitize_f32(u, 0.0).rem_euclid(1.0) } else { clamp_finite(u, 0.0, 1.0) };
        let sv = if wrap { sanitize_f32(v, 0.0).rem_euclid(1.0) } else { clamp_finite(v, 0.0, 1.0) };
        let fx = su * (self.width as f32) - 0.5;
        let fy = sv * (self.height as f32) - 0.5;
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let tx = fx - (x0 as f32);
        let ty = fy - (y0 as f32);

        let coord = |c: i32, dim: u32| -> i32 {
            if wrap { c.rem_euclid(dim as i32) } else { c.clamp(0, dim as i32 - 1) }
        };
        let x0c = coord(x0, self.width);
        let x1c = coord(x0 + 1, self.width);
        let y0c = coord(y0, self.height);
        let y1c = coord(y0 + 1, self.height);

        let c00 = self.get_clamped(x0c, y0c);
        let c10 = self.get_clamped(x1c, y0c);
        let c01 = self.get_clamped(x0c, y1c);
        let c11 = self.get_clamped(x1c, y1c);

        let mut out = [0.0f32; 4];
        for i in 0..4 {
            let top = c00[i] + (c10[i] - c00[i]) * tx;
            let bot = c01[i] + (c11[i] - c01[i]) * tx;
            out[i] = top + (bot - top) * ty;
        }
        out
    }

    /// Average color across the image (used when coercing `Image -> Color`).
    pub fn average_color(&self) -> [f32; 4] {
        if self.pixels.is_empty() {
            return [0.0, 0.0, 0.0, 1.0];
        }
        let mut sum = [0.0f64; 4];
        for p in &self.pixels {
            sum[0] += p[0] as f64;
            sum[1] += p[1] as f64;
            sum[2] += p[2] as f64;
            sum[3] += p[3] as f64;
        }
        let inv = 1.0 / (self.pixels.len() as f64);
        [(sum[0] * inv) as f32, (sum[1] * inv) as f32, (sum[2] * inv) as f32, (sum[3] * inv) as f32]
    }

    /// Encode to tightly packed straight-alpha RGBA8 bytes.
    pub fn to_rgba8(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.pixels.len().saturating_mul(4));
        for p in &self.pixels {
            out.push(f32_to_u8(p[0]));
            out.push(f32_to_u8(p[1]));
            out.push(f32_to_u8(p[2]));
            out.push(f32_to_u8(p[3]));
        }
        out
    }

    /// Downscale into a crisp square RGBA8 thumbnail (e.g. `64x64`) for inline node previews.
    pub fn downscale_thumbnail(&self, side: u32) -> (u32, u32, Vec<u8>) {
        let s = side.clamp(4, 256);
        let mut out = Vec::with_capacity((s as usize).saturating_mul(s as usize).saturating_mul(4));
        let inv = 1.0 / (s as f32);
        for y in 0..s {
            let v = (y as f32 + 0.5) * inv;
            for x in 0..s {
                let u = (x as f32 + 0.5) * inv;
                let c = self.sample_bilinear(u, v, false);
                out.push(f32_to_u8(c[0]));
                out.push(f32_to_u8(c[1]));
                out.push(f32_to_u8(c[2]));
                out.push(f32_to_u8(c[3]));
            }
        }
        (s, s, out)
    }

    /// Convert image luminance into a single-channel [`MaskBuffer`].
    pub fn to_mask(&self) -> MaskBuffer {
        let values = self.pixels.iter().map(|c| rgba_luma(*c)).collect();
        MaskBuffer { width: self.width, height: self.height, values }
    }
}

/// Fast single-channel scalar/height/SDF buffer.
#[derive(Clone, Debug, PartialEq)]
pub struct MaskBuffer {
    pub width: u32,
    pub height: u32,
    pub values: Vec<f32>,
}

impl MaskBuffer {
    /// Create a constant-filled mask buffer.
    pub fn new_filled(width: u32, height: u32, value: f32) -> Self {
        let w = width.clamp(1, MAX_EVAL_SIDE);
        let h = height.clamp(1, MAX_EVAL_SIDE);
        let count = (w as usize).saturating_mul(h as usize);
        Self { width: w, height: h, values: vec![sanitize_f32(value, 0.0); count] }
    }

    /// Generate a mask or SDF buffer in parallel across rows.
    pub fn from_fn_parallel<F>(width: u32, height: u32, f: F) -> Self
    where
        F: Fn(u32, u32, f32, f32) -> f32 + Sync,
    {
        let w = width.clamp(1, MAX_EVAL_SIDE);
        let h = height.clamp(1, MAX_EVAL_SIDE);
        let wu = w as usize;
        let hu = h as usize;
        let inv_w = 1.0 / (w as f32);
        let inv_h = 1.0 / (h as f32);
        let mut values = vec![0.0f32; wu.saturating_mul(hu)];
        if wu.saturating_mul(hu) >= 4096 {
            values.par_chunks_mut(wu).enumerate().for_each(|(y, row)| {
                let v = (y as f32 + 0.5) * inv_h;
                for (x, dst) in row.iter_mut().enumerate() {
                    let u = (x as f32 + 0.5) * inv_w;
                    *dst = sanitize_f32(f(x as u32, y as u32, u, v), 0.0);
                }
            });
        } else {
            for y in 0..hu {
                let v = (y as f32 + 0.5) * inv_h;
                let row_off = y * wu;
                for x in 0..wu {
                    let u = (x as f32 + 0.5) * inv_w;
                    if let Some(dst) = values.get_mut(row_off + x) {
                        *dst = sanitize_f32(f(x as u32, y as u32, u, v), 0.0);
                    }
                }
            }
        }
        Self { width: w, height: h, values }
    }

    /// Safe clamped integer read.
    #[inline]
    pub fn get_clamped(&self, x: i32, y: i32) -> f32 {
        if self.width == 0 || self.height == 0 || self.values.is_empty() {
            return 0.0;
        }
        let cx = x.clamp(0, self.width as i32 - 1) as usize;
        let cy = y.clamp(0, self.height as i32 - 1) as usize;
        self.values
            .get(cy.saturating_mul(self.width as usize).saturating_add(cx))
            .copied()
            .unwrap_or(0.0)
    }

    /// Bilinear UV sampling.
    pub fn sample_bilinear(&self, u: f32, v: f32, wrap: bool) -> f32 {
        if self.width == 0 || self.height == 0 || self.values.is_empty() {
            return 0.0;
        }
        let su = if wrap { sanitize_f32(u, 0.0).rem_euclid(1.0) } else { clamp_finite(u, 0.0, 1.0) };
        let sv = if wrap { sanitize_f32(v, 0.0).rem_euclid(1.0) } else { clamp_finite(v, 0.0, 1.0) };
        let fx = su * (self.width as f32) - 0.5;
        let fy = sv * (self.height as f32) - 0.5;
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let tx = fx - (x0 as f32);
        let ty = fy - (y0 as f32);
        let coord = |c: i32, dim: u32| -> i32 {
            if wrap { c.rem_euclid(dim as i32) } else { c.clamp(0, dim as i32 - 1) }
        };
        let x0c = coord(x0, self.width);
        let x1c = coord(x0 + 1, self.width);
        let y0c = coord(y0, self.height);
        let y1c = coord(y0 + 1, self.height);

        let a = self.get_clamped(x0c, y0c);
        let b = self.get_clamped(x1c, y0c);
        let c = self.get_clamped(x0c, y1c);
        let d = self.get_clamped(x1c, y1c);
        let top = a + (b - a) * tx;
        let bot = c + (d - c) * tx;
        top + (bot - top) * ty
    }

    /// Mean value across the buffer.
    pub fn average_value(&self) -> f32 {
        if self.values.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.values.iter().map(|v| *v as f64).sum();
        (sum / (self.values.len() as f64)) as f32
    }

    /// Convert a `0..=1` mask into a grayscale RGBA [`ImageBuffer`].
    pub fn to_image(&self) -> ImageBuffer {
        let pixels = self
            .values
            .iter()
            .map(|&v| {
                let c = clamp_finite(v, 0.0, 1.0);
                [c, c, c, 1.0]
            })
            .collect();
        ImageBuffer { width: self.width, height: self.height, pixels }
    }

    /// Convert a signed distance field (`d <= 0` inside) into a crisp antialiased `0..=1` mask.
    pub fn sdf_to_mask(&self, feather: f32) -> Self {
        let f = feather.max(0.002);
        let values = self
            .values
            .iter()
            .map(|&d| {
                let t = clamp_finite((-d + f * 0.5) / f, 0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            })
            .collect();
        Self { width: self.width, height: self.height, values }
    }

    /// Encode to grayscale RGBA8 bytes.
    pub fn to_rgba8(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.values.len().saturating_mul(4));
        for &v in &self.values {
            let b = f32_to_u8(v);
            out.extend_from_slice(&[b, b, b, 255]);
        }
        out
    }
}

/// Real-time 6-band + energy/beat audio FFT state driving audio-reactive nodes.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioFftBands {
    pub sub_bass: f32,
    pub bass: f32,
    pub low_mid: f32,
    pub mid: f32,
    pub high_mid: f32,
    pub treble: f32,
    pub energy: f32,
    pub beat_pulse: f32,
}

impl Default for AudioFftBands {
    fn default() -> Self {
        Self {
            sub_bass: 0.65,
            bass: 0.72,
            low_mid: 0.48,
            mid: 0.54,
            high_mid: 0.36,
            treble: 0.28,
            energy: 0.55,
            beat_pulse: 0.40,
        }
    }
}

impl AudioFftBands {
    /// Sample a named or indexed FFT band (`0=SubBass..5=Treble, 6=Energy, 7=Beat`).
    pub fn band_value(&self, band: &str) -> f32 {
        match band {
            "sub_bass" => clamp_finite(self.sub_bass, 0.0, 2.0),
            "bass" => clamp_finite(self.bass, 0.0, 2.0),
            "low_mid" => clamp_finite(self.low_mid, 0.0, 2.0),
            "mid" => clamp_finite(self.mid, 0.0, 2.0),
            "high_mid" => clamp_finite(self.high_mid, 0.0, 2.0),
            "treble" => clamp_finite(self.treble, 0.0, 2.0),
            "beat" => clamp_finite(self.beat_pulse, 0.0, 2.0),
            _ => clamp_finite(self.energy, 0.0, 2.0),
        }
    }

    /// Generate synthetic pulsing FFT bands at `time_sec` for live preview animation.
    pub fn animated_at(time_sec: f32) -> Self {
        let t = sanitize_f32(time_sec, 0.0);
        let beat = ((t * 2.1).fract()).powf(3.0);
        Self {
            sub_bass: 0.35 + 0.55 * (t * 2.1 * std::f32::consts::TAU).sin().abs(),
            bass: 0.30 + 0.60 * (t * 4.2 + 0.4).sin().abs(),
            low_mid: 0.25 + 0.45 * (t * 3.1 + 1.1).sin().abs(),
            mid: 0.25 + 0.50 * (t * 5.7 + 2.0).sin().abs(),
            high_mid: 0.20 + 0.40 * (t * 7.3 + 0.8).sin().abs(),
            treble: 0.15 + 0.35 * (t * 11.1 + 1.6).sin().abs(),
            energy: 0.35 + 0.45 * beat,
            beat_pulse: beat,
        }
    }
}

/// Runtime value passed between connected NodeLab sockets.
#[derive(Clone, Debug, PartialEq)]
pub enum SocketValue {
    Scalar(f32),
    Vec2([f32; 2]),
    Color([f32; 4]),
    Image(Arc<ImageBuffer>),
    Mask(Arc<MaskBuffer>),
    Sdf(Arc<MaskBuffer>),
    AudioFft(AudioFftBands),
}

impl SocketValue {
    /// Return the runtime [`SocketType`] of this value.
    pub const fn socket_type(&self) -> SocketType {
        match self {
            Self::Scalar(_) => SocketType::Scalar,
            Self::Vec2(_) => SocketType::Vec2,
            Self::Color(_) => SocketType::Color,
            Self::Image(_) => SocketType::Image,
            Self::Mask(_) => SocketType::Mask,
            Self::Sdf(_) => SocketType::Sdf,
            Self::AudioFft(_) => SocketType::AudioFft,
        }
    }

    /// Coerce any value safely to a single scalar `f32`.
    pub fn as_scalar(&self) -> f32 {
        match self {
            Self::Scalar(v) => sanitize_f32(*v, 0.0),
            Self::Vec2(v) => sanitize_f32((v[0] * v[0] + v[1] * v[1]).sqrt(), 0.0),
            Self::Color(c) => rgba_luma(*c),
            Self::Image(img) => rgba_luma(img.average_color()),
            Self::Mask(m) => m.average_value(),
            Self::Sdf(s) => s.sdf_to_mask(0.01).average_value(),
            Self::AudioFft(a) => clamp_finite(a.energy, 0.0, 2.0),
        }
    }

    /// Coerce any value safely to a 2D vector.
    pub fn as_vec2(&self) -> [f32; 2] {
        match self {
            Self::Vec2(v) => [sanitize_f32(v[0], 0.0), sanitize_f32(v[1], 0.0)],
            Self::Scalar(s) => {
                let v = sanitize_f32(*s, 0.0);
                [v, v]
            }
            Self::Color(c) => [sanitize_f32(c[0], 0.0), sanitize_f32(c[1], 0.0)],
            Self::AudioFft(a) => [clamp_finite(a.bass, 0.0, 2.0), clamp_finite(a.treble, 0.0, 2.0)],
            other => {
                let s = other.as_scalar();
                [s, s]
            }
        }
    }

    /// Coerce any value safely to an RGBA color.
    pub fn as_color(&self) -> [f32; 4] {
        match self {
            Self::Color(c) => *c,
            Self::Scalar(v) => {
                let s = clamp_finite(*v, 0.0, 1.0);
                [s, s, s, 1.0]
            }
            Self::Vec2(v) => [clamp_finite(v[0], 0.0, 1.0), clamp_finite(v[1], 0.0, 1.0), 0.0, 1.0],
            Self::Image(img) => img.average_color(),
            Self::Mask(m) => {
                let s = clamp_finite(m.average_value(), 0.0, 1.0);
                [s, s, s, 1.0]
            }
            Self::Sdf(s) => {
                let v = clamp_finite(s.sdf_to_mask(0.01).average_value(), 0.0, 1.0);
                [v, v, v, 1.0]
            }
            Self::AudioFft(a) => [
                clamp_finite(a.bass, 0.0, 1.0),
                clamp_finite(a.mid, 0.0, 1.0),
                clamp_finite(a.treble, 0.0, 1.0),
                1.0,
            ],
        }
    }

    /// Coerce any value safely to an [`ImageBuffer`] at `width x height`.
    pub fn as_image(&self, width: u32, height: u32) -> Arc<ImageBuffer> {
        match self {
            Self::Image(img) if img.width == width && img.height == height => Arc::clone(img),
            Self::Image(img) => Arc::new(ImageBuffer::from_fn_parallel(width, height, |_, _, u, v| {
                img.sample_bilinear(u, v, false)
            })),
            Self::Mask(m) => {
                if m.width == width && m.height == height {
                    Arc::new(m.to_image())
                } else {
                    Arc::new(ImageBuffer::from_fn_parallel(width, height, |_, _, u, v| {
                        let s = clamp_finite(m.sample_bilinear(u, v, false), 0.0, 1.0);
                        [s, s, s, 1.0]
                    }))
                }
            }
            Self::Sdf(s) => {
                let mask = s.sdf_to_mask(1.5 / (width.max(height).max(1) as f32));
                if mask.width == width && mask.height == height {
                    Arc::new(mask.to_image())
                } else {
                    Arc::new(ImageBuffer::from_fn_parallel(width, height, |_, _, u, v| {
                        let m = clamp_finite(mask.sample_bilinear(u, v, false), 0.0, 1.0);
                        [m, m, m, 1.0]
                    }))
                }
            }
            Self::Color(c) => Arc::new(ImageBuffer::new_filled(width, height, *c)),
            Self::Scalar(v) => {
                let s = clamp_finite(*v, 0.0, 1.0);
                Arc::new(ImageBuffer::new_filled(width, height, [s, s, s, 1.0]))
            }
            Self::Vec2(v) => Arc::new(ImageBuffer::new_filled(
                width,
                height,
                [clamp_finite(v[0], 0.0, 1.0), clamp_finite(v[1], 0.0, 1.0), 0.0, 1.0],
            )),
            Self::AudioFft(a) => Arc::new(ImageBuffer::new_filled(
                width,
                height,
                [
                    clamp_finite(a.bass, 0.0, 1.0),
                    clamp_finite(a.mid, 0.0, 1.0),
                    clamp_finite(a.treble, 0.0, 1.0),
                    1.0,
                ],
            )),
        }
    }

    /// Coerce any value safely to a `0..=1` [`MaskBuffer`].
    pub fn as_mask(&self, width: u32, height: u32) -> Arc<MaskBuffer> {
        match self {
            Self::Mask(m) if m.width == width && m.height == height => Arc::clone(m),
            Self::Mask(m) => Arc::new(MaskBuffer::from_fn_parallel(width, height, |_, _, u, v| {
                m.sample_bilinear(u, v, false)
            })),
            Self::Sdf(s) => {
                let feather = 1.5 / (width.max(height).max(1) as f32);
                let converted = s.sdf_to_mask(feather);
                if converted.width == width && converted.height == height {
                    Arc::new(converted)
                } else {
                    Arc::new(MaskBuffer::from_fn_parallel(width, height, |_, _, u, v| {
                        converted.sample_bilinear(u, v, false)
                    }))
                }
            }
            Self::Image(img) => {
                if img.width == width && img.height == height {
                    Arc::new(img.to_mask())
                } else {
                    Arc::new(MaskBuffer::from_fn_parallel(width, height, |_, _, u, v| {
                        rgba_luma(img.sample_bilinear(u, v, false))
                    }))
                }
            }
            other => Arc::new(MaskBuffer::new_filled(width, height, clamp_finite(other.as_scalar(), 0.0, 1.0))),
        }
    }

    /// Coerce any value safely to a signed distance field [`MaskBuffer`].
    pub fn as_sdf(&self, width: u32, height: u32) -> Arc<MaskBuffer> {
        match self {
            Self::Sdf(s) if s.width == width && s.height == height => Arc::clone(s),
            Self::Sdf(s) => Arc::new(MaskBuffer::from_fn_parallel(width, height, |_, _, u, v| {
                s.sample_bilinear(u, v, false)
            })),
            Self::Mask(m) => Arc::new(MaskBuffer::from_fn_parallel(width, height, |_, _, u, v| {
                0.5 - m.sample_bilinear(u, v, false)
            })),
            Self::Image(img) => Arc::new(MaskBuffer::from_fn_parallel(width, height, |_, _, u, v| {
                0.5 - rgba_luma(img.sample_bilinear(u, v, false))
            })),
            other => Arc::new(MaskBuffer::new_filled(width, height, 0.5 - other.as_scalar())),
        }
    }

    /// Explicit coercion into `target` socket type.
    pub fn coerce_to(&self, target: SocketType, width: u32, height: u32) -> Self {
        match target {
            SocketType::Scalar => Self::Scalar(self.as_scalar()),
            SocketType::Vec2 => Self::Vec2(self.as_vec2()),
            SocketType::Color => Self::Color(self.as_color()),
            SocketType::Image => Self::Image(self.as_image(width, height)),
            SocketType::Mask => Self::Mask(self.as_mask(width, height)),
            SocketType::Sdf => Self::Sdf(self.as_sdf(width, height)),
            SocketType::AudioFft => match self {
                Self::AudioFft(a) => Self::AudioFft(*a),
                _ => {
                    let e = clamp_finite(self.as_scalar(), 0.0, 2.0);
                    Self::AudioFft(AudioFftBands {
                        sub_bass: e,
                        bass: e,
                        low_mid: e,
                        mid: e,
                        high_mid: e,
                        treble: e,
                        energy: e,
                        beat_pulse: e,
                    })
                }
            },
        }
    }
}

/// One color stop inside a [`ParamValue::Ramp`] gradient.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ColorStop {
    pub pos: f32,
    pub color: [f32; 4],
}

impl ColorStop {
    pub const fn new(pos: f32, color: [f32; 4]) -> Self {
        Self { pos, color }
    }
}

/// Typed editable node parameter value serialized cleanly to/from JSON.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", content = "value", rename_all = "snake_case")]
pub enum ParamValue {
    Float(f32),
    Int(i32),
    Bool(bool),
    Vec2([f32; 2]),
    Color([f32; 4]),
    Choice(String),
    Ramp(Vec<ColorStop>),
}

impl ParamValue {
    /// Update a parameter from an untyped JSON value while preserving its expected variant.
    pub fn from_json_like(&self, raw: &serde_json::Value) -> Option<Self> {
        match self {
            Self::Float(_) => raw.as_f64().map(|v| Self::Float(sanitize_f32(v as f32, 0.0))),
            Self::Int(_) => raw.as_i64().map(|v| Self::Int(v.clamp(i32::MIN as i64, i32::MAX as i64) as i32)),
            Self::Bool(_) => raw.as_bool().map(Self::Bool),
            Self::Vec2(_) => {
                let arr = raw.as_array()?;
                let x = arr.first()?.as_f64()? as f32;
                let y = arr.get(1)?.as_f64()? as f32;
                Some(Self::Vec2([sanitize_f32(x, 0.0), sanitize_f32(y, 0.0)]))
            }
            Self::Color(_) => {
                let arr = raw.as_array()?;
                let r = arr.first()?.as_f64()? as f32;
                let g = arr.get(1)?.as_f64()? as f32;
                let b = arr.get(2)?.as_f64()? as f32;
                let a = arr.get(3).and_then(serde_json::Value::as_f64).unwrap_or(1.0) as f32;
                Some(Self::Color([
                    clamp_finite(r, 0.0, 1.0),
                    clamp_finite(g, 0.0, 1.0),
                    clamp_finite(b, 0.0, 1.0),
                    clamp_finite(a, 0.0, 1.0),
                ]))
            }
            Self::Choice(_) => raw.as_str().map(|s| Self::Choice(s.to_string())),
            Self::Ramp(_) => serde_json::from_value::<Vec<ColorStop>>(raw.clone()).ok().map(Self::Ramp),
        }
    }

    /// Hash this parameter value into an FNV-1a 64-bit accumulator for cache invalidation.
    pub fn hash_into(&self, h: &mut u64) {
        let mix = |acc: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *acc ^= b as u64;
                *acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        match self {
            Self::Float(v) => {
                mix(h, &[1]);
                mix(h, &sanitize_f32(*v, 0.0).to_bits().to_le_bytes());
            }
            Self::Int(v) => {
                mix(h, &[2]);
                mix(h, &v.to_le_bytes());
            }
            Self::Bool(v) => {
                mix(h, &[3, u8::from(*v)]);
            }
            Self::Vec2(v) => {
                mix(h, &[4]);
                mix(h, &sanitize_f32(v[0], 0.0).to_bits().to_le_bytes());
                mix(h, &sanitize_f32(v[1], 0.0).to_bits().to_le_bytes());
            }
            Self::Color(c) => {
                mix(h, &[5]);
                for ch in c {
                    mix(h, &sanitize_f32(*ch, 0.0).to_bits().to_le_bytes());
                }
            }
            Self::Choice(s) => {
                mix(h, &[6]);
                mix(h, s.as_bytes());
            }
            Self::Ramp(stops) => {
                mix(h, &[7]);
                for stop in stops {
                    mix(h, &sanitize_f32(stop.pos, 0.0).to_bits().to_le_bytes());
                    for ch in &stop.color {
                        mix(h, &sanitize_f32(*ch, 0.0).to_bits().to_le_bytes());
                    }
                }
            }
        }
    }
}

/// Complete 4-map PBR texture bundle exported from a `PbrMaterialOutput` node.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PbrMaterialMaps {
    pub width: u32,
    pub height: u32,
    pub albedo_rgba8: Vec<u8>,
    pub normal_rgba8: Vec<u8>,
    pub roughness_rgba8: Vec<u8>,
    pub height_rgba8: Vec<u8>,
}

/// Adaptive preview resolution tiers optimized for smooth interaction on weak laptops.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreviewQuality {
    /// Automatic: 128px (low-spec) or 256px while dragging -> 512px/1024px crisp settle.
    #[default]
    AutoAdaptive,
    Draft128,
    Interactive256,
    Standard512,
    Crisp1024,
}

impl PreviewQuality {
    /// Resolve the concrete square preview resolution for the current interaction state.
    pub const fn resolve_side(self, is_dragging: bool, low_spec: bool) -> u32 {
        match self {
            Self::AutoAdaptive => {
                if is_dragging {
                    if low_spec { 128 } else { 256 }
                } else if low_spec {
                    512
                } else {
                    1024
                }
            }
            Self::Draft128 => 128,
            Self::Interactive256 => 256,
            Self::Standard512 => 512,
            Self::Crisp1024 => 1024,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::AutoAdaptive => "Auto (Adaptive)",
            Self::Draft128 => "128 px (Draft)",
            Self::Interactive256 => "256 px (Fast)",
            Self::Standard512 => "512 px (HD)",
            Self::Crisp1024 => "1024 px (Crisp)",
        }
    }
}

/// Evaluation parameters passed down during a DAG pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvalContext {
    pub width: u32,
    pub height: u32,
    pub time_sec: f32,
    pub audio_fft: AudioFftBands,
    pub seed_offset: u32,
}

impl Default for EvalContext {
    fn default() -> Self {
        Self {
            width: 256,
            height: 256,
            time_sec: 0.0,
            audio_fft: AudioFftBands::default(),
            seed_offset: 0,
        }
    }
}

impl EvalContext {
    pub fn with_size(width: u32, height: u32) -> Self {
        Self {
            width: width.clamp(1, MAX_EVAL_SIDE),
            height: height.clamp(1, MAX_EVAL_SIDE),
            ..Self::default()
        }
    }
}
