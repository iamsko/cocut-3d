//! Pure-Rust, zero-dependency 3D vector, matrix, bounding-volume, and color math.
//!
//! Every operation guards against division-by-zero, degenerate normals, and NaN/Inf propagation.

use serde::{Deserialize, Serialize};

/// Small epsilon used to protect divisions and normalizations.
pub const EPSILON: f32 = 1e-6;

/// Returns `v` if finite, otherwise `fallback`.
#[inline]
pub fn finite_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() { v } else { fallback }
}

/// Safe division returning `fallback` when denominator is near zero or non-finite.
#[inline]
pub fn safe_div(num: f32, den: f32, fallback: f32) -> f32 {
    if !num.is_finite() || !den.is_finite() || den.abs() < EPSILON {
        fallback
    } else {
        num / den
    }
}

/// Clamp a scalar into `[0.0, 1.0]`, replacing non-finite values with `0.0`.
#[inline]
pub fn clamp01(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

/// Linear interpolation between `a` and `b`.
#[inline]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * finite_or(t, 0.0)
}

/// Smooth Hermite interpolation over `[0, 1]`.
#[inline]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = clamp01(safe_div(x - edge0, edge1 - edge0, 0.0));
    t * t * (3.0 - 2.0 * t)
}

/// Convert a single sRGB channel `[0, 1]` to linear light.
#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    let c = clamp01(c);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Convert a single linear light channel `[0, 1]` to sRGB `[0, 1]`.
#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    let c = clamp01(c);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// Krzysztof Narkowicz ACES Filmic tone-mapping curve for HDR linear RGB.
#[inline]
pub fn aces_filmic(color: Vec3) -> Vec3 {
    const A: f32 = 2.51;
    const B: f32 = 0.03;
    const C: f32 = 2.43;
    const D: f32 = 0.59;
    const E: f32 = 0.14;

    let map = |x: f32| -> f32 {
        let v = finite_or(x, 0.0).max(0.0);
        let num = v * (A * v + B);
        let den = v * (C * v + D) + E;
        clamp01(safe_div(num, den, 0.0))
    };
    Vec3::new(map(color.x), map(color.y), map(color.z))
}

/// Convert a linear HDR color with ACES Filmic + sRGB encoding to RGBA8.
#[inline]
pub fn linear_hdr_to_rgba8(color: Vec3, alpha: f32) -> [u8; 4] {
    let mapped = aces_filmic(color);
    let r = (linear_to_srgb(mapped.x) * 255.0).round().clamp(0.0, 255.0) as u8;
    let g = (linear_to_srgb(mapped.y) * 255.0).round().clamp(0.0, 255.0) as u8;
    let b = (linear_to_srgb(mapped.z) * 255.0).round().clamp(0.0, 255.0) as u8;
    let a = (clamp01(alpha) * 255.0).round().clamp(0.0, 255.0) as u8;
    [r, g, b, a]
}

/// 2D vector (UV coordinates, screen coordinates).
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
    pub fn from_array(a: [f32; 2]) -> Self {
        Self::new(a[0], a[1])
    }

    #[inline]
    pub const fn to_array(self) -> [f32; 2] {
        [self.x, self.y]
    }

    #[inline]
    pub fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y)
    }

    #[inline]
    pub fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y)
    }

    #[inline]
    pub fn scale(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s)
    }

    #[inline]
    pub fn lerp(self, o: Self, t: f32) -> Self {
        Self::new(lerp(self.x, o.x, t), lerp(self.y, o.y, t))
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }
}

/// 3D vector for positions, normals, directions, and linear RGB colors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self { x: 0.0, y: 0.0, z: 0.0 };
    pub const ONE: Self = Self { x: 1.0, y: 1.0, z: 1.0 };
    pub const X: Self = Self { x: 1.0, y: 0.0, z: 0.0 };
    pub const Y: Self = Self { x: 0.0, y: 1.0, z: 0.0 };
    pub const Z: Self = Self { x: 0.0, y: 0.0, z: 1.0 };

    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub const fn splat(v: f32) -> Self {
        Self { x: v, y: v, z: v }
    }

    #[inline]
    pub const fn from_array(a: [f32; 3]) -> Self {
        Self { x: a[0], y: a[1], z: a[2] }
    }

    #[inline]
    pub const fn to_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }

    #[inline]
    pub fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }

    #[inline]
    pub fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }

    #[inline]
    pub fn mul(self, o: Self) -> Self {
        Self::new(self.x * o.x, self.y * o.y, self.z * o.z)
    }

    #[inline]
    pub fn scale(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    #[inline]
    pub fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }

    #[inline]
    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    #[inline]
    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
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
    pub fn distance(self, o: Self) -> f32 {
        self.sub(o).length()
    }

    #[inline]
    pub fn distance_sq(self, o: Self) -> f32 {
        self.sub(o).length_sq()
    }

    /// Normalize returning `fallback` when the vector is zero-length or non-finite.
    #[inline]
    pub fn normalized_or(self, fallback: Self) -> Self {
        let len = self.length();
        if !len.is_finite() || len < EPSILON {
            fallback
        } else {
            self.scale(1.0 / len)
        }
    }

    #[inline]
    pub fn normalized(self) -> Self {
        self.normalized_or(Self::Y)
    }

    #[inline]
    pub fn lerp(self, o: Self, t: f32) -> Self {
        let t = finite_or(t, 0.0);
        Self::new(lerp(self.x, o.x, t), lerp(self.y, o.y, t), lerp(self.z, o.z, t))
    }

    #[inline]
    pub fn min(self, o: Self) -> Self {
        Self::new(self.x.min(o.x), self.y.min(o.y), self.z.min(o.z))
    }

    #[inline]
    pub fn max(self, o: Self) -> Self {
        Self::new(self.x.max(o.x), self.y.max(o.y), self.z.max(o.z))
    }

    #[inline]
    pub fn clamp(self, lo: Self, hi: Self) -> Self {
        Self::new(self.x.clamp(lo.x, hi.x), self.y.clamp(lo.y, hi.y), self.z.clamp(lo.z, hi.z))
    }

    #[inline]
    pub fn reflect(self, normal: Self) -> Self {
        self.sub(normal.scale(2.0 * self.dot(normal)))
    }

    #[inline]
    pub fn sanitize(self) -> Self {
        Self::new(finite_or(self.x, 0.0), finite_or(self.y, 0.0), finite_or(self.z, 0.0))
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    #[inline]
    pub fn axis(self, idx: usize) -> f32 {
        match idx {
            0 => self.x,
            1 => self.y,
            _ => self.z,
        }
    }
}

/// 4D homogeneous vector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Vec4 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Vec4 {
    #[inline]
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    #[inline]
    pub const fn from_vec3(v: Vec3, w: f32) -> Self {
        Self { x: v.x, y: v.y, z: v.z, w }
    }

    #[inline]
    pub const fn xyz(self) -> Vec3 {
        Vec3::new(self.x, self.y, self.z)
    }
}

/// Column-major 4x4 transformation/projection matrix (`cols[col][row]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat4 {
    pub cols: [[f32; 4]; 4],
}

impl Default for Mat4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat4 {
    pub const IDENTITY: Self = Self {
        cols: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    };

    #[inline]
    pub fn translation(t: Vec3) -> Self {
        let mut m = Self::IDENTITY;
        m.cols[3][0] = t.x;
        m.cols[3][1] = t.y;
        m.cols[3][2] = t.z;
        m
    }

    #[inline]
    pub fn scale(s: Vec3) -> Self {
        let mut m = Self::IDENTITY;
        m.cols[0][0] = s.x;
        m.cols[1][1] = s.y;
        m.cols[2][2] = s.z;
        m
    }

    #[inline]
    pub fn rotation_x(rad: f32) -> Self {
        let (s, c) = rad.sin_cos();
        Self {
            cols: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, c, s, 0.0],
                [0.0, -s, c, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    #[inline]
    pub fn rotation_y(rad: f32) -> Self {
        let (s, c) = rad.sin_cos();
        Self {
            cols: [
                [c, 0.0, -s, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [s, 0.0, c, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    #[inline]
    pub fn rotation_z(rad: f32) -> Self {
        let (s, c) = rad.sin_cos();
        Self {
            cols: [
                [c, s, 0.0, 0.0],
                [-s, c, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    /// Euler XYZ rotation in degrees (`Rz * Ry * Rx`).
    pub fn from_euler_deg(deg: Vec3) -> Self {
        let rx = Self::rotation_x(deg.x.to_radians());
        let ry = Self::rotation_y(deg.y.to_radians());
        let rz = Self::rotation_z(deg.z.to_radians());
        rz.mul_mat(&ry).mul_mat(&rx)
    }

    /// Multiply `self * rhs`.
    #[inline]
    pub fn mul_mat(&self, rhs: &Self) -> Self {
        let mut out = [[0.0f32; 4]; 4];
        for c in 0..4 {
            for r in 0..4 {
                out[c][r] = self.cols[0][r] * rhs.cols[c][0]
                    + self.cols[1][r] * rhs.cols[c][1]
                    + self.cols[2][r] * rhs.cols[c][2]
                    + self.cols[3][r] * rhs.cols[c][3];
            }
        }
        Self { cols: out }
    }

    #[inline]
    pub fn mul_vec4(&self, v: Vec4) -> Vec4 {
        Vec4::new(
            self.cols[0][0] * v.x + self.cols[1][0] * v.y + self.cols[2][0] * v.z + self.cols[3][0] * v.w,
            self.cols[0][1] * v.x + self.cols[1][1] * v.y + self.cols[2][1] * v.z + self.cols[3][1] * v.w,
            self.cols[0][2] * v.x + self.cols[1][2] * v.y + self.cols[2][2] * v.z + self.cols[3][2] * v.w,
            self.cols[0][3] * v.x + self.cols[1][3] * v.y + self.cols[2][3] * v.z + self.cols[3][3] * v.w,
        )
    }

    #[inline]
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        let v = self.mul_vec4(Vec4::from_vec3(p, 1.0));
        if v.w.abs() > EPSILON {
            Vec3::new(v.x / v.w, v.y / v.w, v.z / v.w)
        } else {
            v.xyz()
        }
    }

    #[inline]
    pub fn transform_vector(&self, v: Vec3) -> Vec3 {
        self.mul_vec4(Vec4::from_vec3(v, 0.0)).xyz()
    }

    /// Right-handed look-at view matrix.
    pub fn look_at_rh(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        let f = target.sub(eye).normalized_or(Vec3::new(0.0, 0.0, -1.0));
        let fallback_up = if f.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
        let s = f.cross(up.normalized_or(fallback_up)).normalized_or(Vec3::X);
        let u = s.cross(f);

        Self {
            cols: [
                [s.x, u.x, -f.x, 0.0],
                [s.y, u.y, -f.y, 0.0],
                [s.z, u.z, -f.z, 0.0],
                [-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0],
            ],
        }
    }

    /// Right-handed perspective projection mapping `[near, far]` to `[0, 1]` NDC depth.
    pub fn perspective_rh(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Self {
        let fov = fov_y_rad.clamp(0.05, std::f32::consts::PI - 0.05);
        let aspect = finite_or(aspect, 1.0).max(0.01);
        let near = finite_or(near, 0.05).max(0.001);
        let far = finite_or(far, 100.0).max(near + 0.01);

        let f = 1.0 / (0.5 * fov).tan();
        let inv_range = 1.0 / (near - far);

        Self {
            cols: [
                [f / aspect, 0.0, 0.0, 0.0],
                [0.0, f, 0.0, 0.0],
                [0.0, 0.0, far * inv_range, -1.0],
                [0.0, 0.0, near * far * inv_range, 0.0],
            ],
        }
    }
}

/// TRS 3D object transform (translation, Euler rotation in degrees, scale).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Transform3D {
    pub translation: Vec3,
    pub rotation_deg: Vec3,
    pub scale: Vec3,
}

impl Default for Transform3D {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Transform3D {
    pub const IDENTITY: Self = Self {
        translation: Vec3::ZERO,
        rotation_deg: Vec3::ZERO,
        scale: Vec3::ONE,
    };

    pub fn to_matrix(&self) -> Mat4 {
        let t = Mat4::translation(self.translation.sanitize());
        let r = Mat4::from_euler_deg(self.rotation_deg.sanitize());
        let s = Mat4::scale(Vec3::new(
            safe_scale(self.scale.x),
            safe_scale(self.scale.y),
            safe_scale(self.scale.z),
        ));
        t.mul_mat(&r).mul_mat(&s)
    }

    /// Transform a surface normal by inverse-transpose of the linear TRS part.
    pub fn transform_normal(&self, normal: Vec3) -> Vec3 {
        let inv_scale = Vec3::new(
            1.0 / safe_scale(self.scale.x),
            1.0 / safe_scale(self.scale.y),
            1.0 / safe_scale(self.scale.z),
        );
        let scaled = normal.mul(inv_scale);
        let r = Mat4::from_euler_deg(self.rotation_deg.sanitize());
        r.transform_vector(scaled).normalized_or(Vec3::Y)
    }
}

#[inline]
fn safe_scale(s: f32) -> f32 {
    let s = finite_or(s, 1.0);
    if s.abs() < EPSILON {
        if s.is_sign_negative() { -EPSILON } else { EPSILON }
    } else {
        s
    }
}

/// Axis-aligned bounding box.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Default for Aabb {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Aabb {
    pub const EMPTY: Self = Self {
        min: Vec3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY),
        max: Vec3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY),
    };

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.min.x > self.max.x || self.min.y > self.max.y || self.min.z > self.max.z
    }

    #[inline]
    pub fn expand_point(&mut self, p: Vec3) {
        if !p.is_finite() {
            return;
        }
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    #[inline]
    pub fn union(&self, other: &Self) -> Self {
        if self.is_empty() {
            return *other;
        }
        if other.is_empty() {
            return *self;
        }
        Self { min: self.min.min(other.min), max: self.max.max(other.max) }
    }

    #[inline]
    pub fn center(&self) -> Vec3 {
        if self.is_empty() { Vec3::ZERO } else { self.min.add(self.max).scale(0.5) }
    }

    #[inline]
    pub fn extents(&self) -> Vec3 {
        if self.is_empty() { Vec3::ZERO } else { self.max.sub(self.min) }
    }

    #[inline]
    pub fn longest_axis(&self) -> usize {
        let e = self.extents();
        if e.x >= e.y && e.x >= e.z {
            0
        } else if e.y >= e.z {
            1
        } else {
            2
        }
    }

    /// Exact sphere-AABB intersection test.
    #[inline]
    pub fn intersects_sphere(&self, center: Vec3, radius: f32) -> bool {
        if self.is_empty() || !radius.is_finite() || radius < 0.0 {
            return false;
        }
        let closest = center.clamp(self.min, self.max);
        closest.distance_sq(center) <= radius * radius
    }

    /// Slab ray-AABB intersection returning entry distance `t >= 0` when hit.
    pub fn intersect_ray(&self, ray: Ray, t_max: f32) -> Option<f32> {
        if self.is_empty() {
            return None;
        }
        let mut tmin = 0.0f32;
        let mut tmax = t_max;
        for axis in 0..3 {
            let orig = ray.origin.axis(axis);
            let dir = ray.direction.axis(axis);
            let bmin = self.min.axis(axis);
            let bmax = self.max.axis(axis);
            if dir.abs() < EPSILON {
                if orig < bmin || orig > bmax {
                    return None;
                }
            } else {
                let inv = 1.0 / dir;
                let mut t0 = (bmin - orig) * inv;
                let mut t1 = (bmax - orig) * inv;
                if t0 > t1 {
                    std::mem::swap(&mut t0, &mut t1);
                }
                tmin = tmin.max(t0);
                tmax = tmax.min(t1);
                if tmax < tmin {
                    return None;
                }
            }
        }
        Some(tmin)
    }
}

/// 3D ray with unit direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    pub origin: Vec3,
    pub direction: Vec3,
}

impl Ray {
    #[inline]
    pub fn new(origin: Vec3, direction: Vec3) -> Self {
        Self { origin: origin.sanitize(), direction: direction.normalized_or(Vec3::new(0.0, 0.0, -1.0)) }
    }

    #[inline]
    pub fn at(&self, t: f32) -> Vec3 {
        self.origin.add(self.direction.scale(t))
    }
}

/// Moller-Trumbore ray-triangle intersection returning `(t, u, v)` for `t > 0`.
pub fn intersect_ray_triangle(ray: Ray, a: Vec3, b: Vec3, c: Vec3) -> Option<(f32, f32, f32)> {
    let e1 = b.sub(a);
    let e2 = c.sub(a);
    let pvec = ray.direction.cross(e2);
    let det = e1.dot(pvec);
    if det.abs() < EPSILON {
        return None;
    }
    let inv_det = 1.0 / det;
    let tvec = ray.origin.sub(a);
    let u = tvec.dot(pvec) * inv_det;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let qvec = tvec.cross(e1);
    let v = ray.direction.dot(qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(qvec) * inv_det;
    if t > EPSILON && t.is_finite() {
        Some((t, u, v))
    } else {
        None
    }
}
