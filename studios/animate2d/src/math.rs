//! Core 2D geometry, finite-safe scalar math, angular utilities, and RGBA8 compositing.

use std::f32::consts::{PI, TAU};

use serde::{Deserialize, Serialize};

/// 2D point or vector in studio canvas space (pixels, +X right, +Y down).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0 };

    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn from_angle(angle_rad: f32) -> Self {
        let a = sanitize_f32(angle_rad, 0.0);
        Self { x: a.cos(), y: a.sin() }
    }

    #[inline]
    pub fn sanitize(self) -> Self {
        Self { x: sanitize_f32(self.x, 0.0), y: sanitize_f32(self.y, 0.0) }
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }

    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        Self { x: self.x + rhs.x, y: self.y + rhs.y }
    }

    #[inline]
    pub fn sub(self, rhs: Self) -> Self {
        Self { x: self.x - rhs.x, y: self.y - rhs.y }
    }

    #[inline]
    pub fn scale(self, s: f32) -> Self {
        Self { x: self.x * s, y: self.y * s }
    }

    #[inline]
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y
    }

    #[inline]
    pub fn perp_dot(self, rhs: Self) -> f32 {
        self.x * rhs.y - self.y * rhs.x
    }

    #[inline]
    pub fn length_sq(self) -> f32 {
        self.dot(self)
    }

    #[inline]
    pub fn length(self) -> f32 {
        self.length_sq().max(0.0).sqrt()
    }

    #[inline]
    pub fn distance(self, other: Self) -> f32 {
        self.sub(other).length()
    }

    #[inline]
    pub fn normalized_or(self, fallback: Self) -> Self {
        let len = self.length();
        if len > 1e-6 && len.is_finite() {
            self.scale(1.0 / len)
        } else {
            fallback
        }
    }

    #[inline]
    pub fn lerp(self, other: Self, t: f32) -> Self {
        let s = sanitize_f32(t, 0.0).clamp(0.0, 1.0);
        Self { x: self.x + (other.x - self.x) * s, y: self.y + (other.y - self.y) * s }
    }

    #[inline]
    pub fn rotate(self, angle_rad: f32) -> Self {
        let a = sanitize_f32(angle_rad, 0.0);
        let (s, c) = a.sin_cos();
        Self { x: self.x * c - self.y * s, y: self.x * s + self.y * c }
    }

    #[inline]
    pub fn angle(self) -> f32 {
        self.y.atan2(self.x)
    }
}

/// Straight-alpha 8-bit RGBA color.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rgba8 {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Default for Rgba8 {
    fn default() -> Self {
        Self::WHITE
    }
}

impl Rgba8 {
    pub const TRANSPARENT: Self = Self { r: 0, g: 0, b: 0, a: 0 };
    pub const WHITE: Self = Self { r: 242, g: 244, b: 248, a: 255 };
    pub const INK_DARK: Self = Self { r: 26, g: 28, b: 34, a: 255 };
    pub const STUDIO_BG: Self = Self { r: 24, g: 26, b: 32, a: 255 };
    pub const ONION_PREV: Self = Self { r: 232, g: 68, b: 74, a: 255 };
    pub const ONION_NEXT: Self = Self { r: 64, g: 146, b: 242, a: 255 };

    #[inline]
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }

    #[inline]
    pub const fn to_array(self) -> [u8; 4] {
        [self.r, self.g, self.b, self.a]
    }

    #[inline]
    pub const fn from_array(px: [u8; 4]) -> Self {
        Self { r: px[0], g: px[1], b: px[2], a: px[3] }
    }

    /// Replace RGB with `tint` while scaling alpha by `alpha_scale`.
    #[inline]
    pub fn tinted(self, tint: Self, alpha_scale: f32) -> Self {
        let scale = sanitize_f32(alpha_scale, 1.0).clamp(0.0, 1.0);
        let a = f32_to_u8(f32::from(self.a) * (f32::from(tint.a) / 255.0) * scale);
        Self { r: tint.r, g: tint.g, b: tint.b, a }
    }

    /// Scale opacity while keeping RGB unchanged.
    #[inline]
    pub fn with_opacity(self, opacity: f32) -> Self {
        let op = sanitize_f32(opacity, 1.0).clamp(0.0, 1.0);
        Self { r: self.r, g: self.g, b: self.b, a: f32_to_u8(f32::from(self.a) * op) }
    }
}

/// Replace `NaN` / `±Inf` with `fallback`.
#[inline]
pub fn sanitize_f32(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

/// Clamp and round a `0.0..=255.0` float safely to `u8`.
#[inline]
pub fn f32_to_u8(v: f32) -> u8 {
    sanitize_f32(v, 0.0).clamp(0.0, 255.0).round() as u8
}

/// Wrap an angle in radians into `(-PI, PI]`.
#[inline]
pub fn wrap_angle_rad(angle: f32) -> f32 {
    let mut a = sanitize_f32(angle, 0.0) % TAU;
    if a > PI {
        a -= TAU;
    } else if a <= -PI {
        a += TAU;
    }
    a
}

/// Shortest-arc linear interpolation between two angles in radians.
#[inline]
pub fn lerp_angle_rad(a: f32, b: f32, t: f32) -> f32 {
    let s = sanitize_f32(t, 0.0).clamp(0.0, 1.0);
    let delta = wrap_angle_rad(b - a);
    wrap_angle_rad(a + delta * s)
}

/// Smoothstep cubic Hermite curve `3t^2 - 2t^3` on `[0, 1]`.
#[inline]
pub fn smoothstep01(t: f32) -> f32 {
    let x = sanitize_f32(t, 0.0).clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Porter-Duff straight-alpha `src` over `dst` in place on a 4-byte pixel slice.
#[inline]
pub fn blend_over_pixel(dst: &mut [u8], src: Rgba8) {
    if dst.len() < 4 || src.a == 0 {
        return;
    }
    if src.a == 255 {
        dst[0] = src.r;
        dst[1] = src.g;
        dst[2] = src.b;
        dst[3] = 255;
        return;
    }
    let sa = f32::from(src.a) / 255.0;
    let da = f32::from(dst[3]) / 255.0;
    let out_a = sa + da * (1.0 - sa);
    if out_a <= 1e-6 {
        dst[0] = 0;
        dst[1] = 0;
        dst[2] = 0;
        dst[3] = 0;
        return;
    }
    let inv_out = 1.0 / out_a;
    let inv_sa = 1.0 - sa;
    dst[0] = f32_to_u8((f32::from(src.r) * sa + f32::from(dst[0]) * da * inv_sa) * inv_out);
    dst[1] = f32_to_u8((f32::from(src.g) * sa + f32::from(dst[1]) * da * inv_sa) * inv_out);
    dst[2] = f32_to_u8((f32::from(src.b) * sa + f32::from(dst[2]) * da * inv_sa) * inv_out);
    dst[3] = f32_to_u8(out_a * 255.0);
}

/// Minimum squared distance from point `p` to line segment `a..b`.
#[inline]
pub fn point_segment_distance_sq(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b.sub(a);
    let len_sq = ab.length_sq();
    if len_sq <= 1e-8 {
        return p.sub(a).length_sq();
    }
    let t = (p.sub(a).dot(ab) / len_sq).clamp(0.0, 1.0);
    let proj = a.add(ab.scale(t));
    p.sub(proj).length_sq()
}
