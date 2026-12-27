//! 2. Deterministic Particle & Physics Simulator.
//!
//! Instanced CPU particle engine (`Sparks`, `Smoke`, `Embers`, `Confetti`, `Rain`, `Snow`)
//! emitting from points, masks, circles, or polylines with gravity, divergence-free curl-noise
//! wind turbulence, floor bounce planes, velocity motion-blur streaks, and weak-laptop
//! `budget_scale` capping.

use effectcraft_raster::Image;
use serde::{Deserialize, Serialize};

use super::{FastRng, alpha_over, clamp_stride, resize_bilinear};

/// Built-in studio particle presets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParticlePreset {
    #[default]
    Sparks,
    Smoke,
    Embers,
    Confetti,
    Rain,
    Snow,
}

/// Geometry from which particles spawn.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum EmitterShape {
    Point([f32; 2]),
    Line([f32; 2], [f32; 2]),
    Polyline(Vec<[f32; 2]>),
    Circle { center: [f32; 2], radius: f32 },
    MaskAlpha,
}

impl Default for EmitterShape {
    fn default() -> Self {
        Self::Point([320.0, 180.0])
    }
}

/// Complete simulation & rendering settings for [`ParticleSystem`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParticleConfig {
    pub preset: ParticlePreset,
    pub emitter: EmitterShape,
    pub birth_rate: f32,
    pub max_particles: usize,
    /// Weak-laptop scaling multiplier (`0.1..=1.0`). Scales active cap & birth rate.
    pub budget_scale: f32,
    pub gravity: [f32; 2],
    pub wind: [f32; 2],
    pub curl_strength: f32,
    pub curl_scale: f32,
    pub drag: f32,
    pub floor_y: Option<f32>,
    pub bounce_restitution: f32,
    pub floor_friction: f32,
    pub speed_min: f32,
    pub speed_max: f32,
    pub lifetime_sec: f32,
    pub size_px: f32,
    pub motion_blur_stretch: f32,
    pub additive: bool,
    pub base_color: [f32; 3],
    pub seed: u64,
}

impl Default for ParticleConfig {
    fn default() -> Self {
        Self::from_preset(ParticlePreset::Sparks)
    }
}

impl ParticleConfig {
    pub fn from_preset(preset: ParticlePreset) -> Self {
        match preset {
            ParticlePreset::Sparks => Self {
                preset,
                emitter: EmitterShape::Point([320.0, 180.0]),
                birth_rate: 420.0,
                max_particles: 2000,
                budget_scale: 1.0,
                gravity: [0.0, 480.0],
                wind: [20.0, 0.0],
                curl_strength: 65.0,
                curl_scale: 0.015,
                drag: 0.35,
                floor_y: Some(340.0),
                bounce_restitution: 0.62,
                floor_friction: 0.78,
                speed_min: 140.0,
                speed_max: 360.0,
                lifetime_sec: 1.2,
                size_px: 2.5,
                motion_blur_stretch: 1.6,
                additive: true,
                base_color: [1.0, 0.72, 0.24],
                seed: 1337,
            },
            ParticlePreset::Smoke => Self {
                preset,
                emitter: EmitterShape::Circle { center: [320.0, 300.0], radius: 22.0 },
                birth_rate: 90.0,
                max_particles: 600,
                budget_scale: 1.0,
                gravity: [0.0, -55.0],
                wind: [18.0, 0.0],
                curl_strength: 52.0,
                curl_scale: 0.009,
                drag: 0.85,
                floor_y: None,
                bounce_restitution: 0.0,
                floor_friction: 1.0,
                speed_min: 15.0,
                speed_max: 45.0,
                lifetime_sec: 3.4,
                size_px: 16.0,
                motion_blur_stretch: 0.1,
                additive: false,
                base_color: [0.72, 0.74, 0.78],
                seed: 2048,
            },
            ParticlePreset::Embers => Self {
                preset,
                emitter: EmitterShape::Line([120.0, 340.0], [520.0, 340.0]),
                birth_rate: 160.0,
                max_particles: 1200,
                budget_scale: 1.0,
                gravity: [0.0, -75.0],
                wind: [28.0, -10.0],
                curl_strength: 95.0,
                curl_scale: 0.012,
                drag: 0.45,
                floor_y: None,
                bounce_restitution: 0.2,
                floor_friction: 0.9,
                speed_min: 20.0,
                speed_max: 80.0,
                lifetime_sec: 2.6,
                size_px: 3.2,
                motion_blur_stretch: 0.65,
                additive: true,
                base_color: [1.0, 0.36, 0.08],
                seed: 4096,
            },
            ParticlePreset::Confetti => Self {
                preset,
                emitter: EmitterShape::Line([60.0, 20.0], [580.0, 20.0]),
                birth_rate: 180.0,
                max_particles: 1500,
                budget_scale: 1.0,
                gravity: [0.0, 160.0],
                wind: [15.0, 0.0],
                curl_strength: 110.0,
                curl_scale: 0.014,
                drag: 1.35,
                floor_y: Some(350.0),
                bounce_restitution: 0.25,
                floor_friction: 0.65,
                speed_min: 30.0,
                speed_max: 110.0,
                lifetime_sec: 4.0,
                size_px: 4.5,
                motion_blur_stretch: 0.2,
                additive: false,
                base_color: [0.95, 0.32, 0.65],
                seed: 7777,
            },
            ParticlePreset::Rain => Self {
                preset,
                emitter: EmitterShape::Line([0.0, -10.0], [640.0, -10.0]),
                birth_rate: 700.0,
                max_particles: 2500,
                budget_scale: 1.0,
                gravity: [0.0, 920.0],
                wind: [-110.0, 0.0],
                curl_strength: 12.0,
                curl_scale: 0.008,
                drag: 0.05,
                floor_y: Some(358.0),
                bounce_restitution: 0.18,
                floor_friction: 0.5,
                speed_min: 260.0,
                speed_max: 420.0,
                lifetime_sec: 1.1,
                size_px: 1.4,
                motion_blur_stretch: 2.2,
                additive: true,
                base_color: [0.70, 0.85, 1.0],
                seed: 9001,
            },
            ParticlePreset::Snow => Self {
                preset,
                emitter: EmitterShape::Line([0.0, -10.0], [640.0, -10.0]),
                birth_rate: 220.0,
                max_particles: 1600,
                budget_scale: 1.0,
                gravity: [0.0, 48.0],
                wind: [22.0, 0.0],
                curl_strength: 62.0,
                curl_scale: 0.011,
                drag: 0.9,
                floor_y: None,
                bounce_restitution: 0.0,
                floor_friction: 0.8,
                speed_min: 10.0,
                speed_max: 35.0,
                lifetime_sec: 6.0,
                size_px: 3.4,
                motion_blur_stretch: 0.05,
                additive: false,
                base_color: [0.96, 0.98, 1.0],
                seed: 1225,
            },
        }
    }
}

/// One simulated particle instance.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Particle {
    pub pos: [f32; 2],
    pub prev_pos: [f32; 2],
    pub vel: [f32; 2],
    pub age: f32,
    pub lifetime: f32,
    pub size: f32,
    pub color: [f32; 3],
    pub rotation: f32,
    pub spin: f32,
}

/// Deterministic CPU particle simulator.
#[derive(Clone, Debug)]
pub struct ParticleSystem {
    pub config: ParticleConfig,
    pub particles: Vec<Particle>,
    pub time_sec: f32,
    spawn_carry: f32,
    rng: FastRng,
}

#[inline]
fn hash2d(ix: i32, iy: i32, seed: u32) -> f32 {
    let mut h = (ix as u32).wrapping_mul(0x9e37_79b1) ^ (iy as u32).wrapping_mul(0x85eb_ca77) ^ seed.wrapping_mul(0xc2b2_ae3d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b_3c6d);
    h ^= h >> 12;
    (h & 0x00ff_ffff) as f32 / 16_777_216.0
}

fn value_noise_2d(x: f32, y: f32, seed: u32) -> f32 {
    let fx = x.floor();
    let fy = y.floor();
    let ix = fx as i32;
    let iy = fy as i32;
    let tx = x - fx;
    let ty = y - fy;
    let ux = tx * tx * (3.0 - 2.0 * tx);
    let uy = ty * ty * (3.0 - 2.0 * ty);
    let a = hash2d(ix, iy, seed);
    let b = hash2d(ix + 1, iy, seed);
    let c = hash2d(ix, iy + 1, seed);
    let d = hash2d(ix + 1, iy + 1, seed);
    (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uy
}

/// Divergence-free 2D curl-noise velocity field for swirling smoke/embers/confetti.
#[inline]
fn curl_noise_2d(x: f32, y: f32, t: f32, scale: f32, seed: u32) -> [f32; 2] {
    let eps = 0.04;
    let sx = x * scale + t * 0.35;
    let sy = y * scale - t * 0.25;
    let dn_dy = (value_noise_2d(sx, sy + eps, seed) - value_noise_2d(sx, sy - eps, seed)) / (2.0 * eps);
    let dn_dx = (value_noise_2d(sx + eps, sy, seed) - value_noise_2d(sx - eps, sy, seed)) / (2.0 * eps);
    [dn_dy, -dn_dx]
}

fn sample_polyline(pts: &[[f32; 2]], t: f32) -> [f32; 2] {
    if pts.is_empty() {
        return [0.0, 0.0];
    }
    if pts.len() == 1 {
        return pts[0];
    }
    let scaled = t.clamp(0.0, 0.99999) * (pts.len() - 1) as f32;
    let idx = (scaled.floor() as usize).min(pts.len() - 2);
    let frac = scaled - idx as f32;
    let a = pts[idx];
    let b = pts[idx + 1];
    [a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac]
}

fn sample_mask_pos(mask: &Image, rng: &mut FastRng) -> Option<[f32; 2]> {
    if mask.is_empty() {
        return None;
    }
    for _ in 0..16 {
        let x = (rng.next_f32() * mask.width as f32).floor() as i64;
        let y = (rng.next_f32() * mask.height as f32).floor() as i64;
        if mask.get(x, y)[3] > 0.2 {
            return Some([x as f32 + 0.5, y as f32 + 0.5]);
        }
    }
    None
}

fn confetti_palette(rng: &mut FastRng) -> [f32; 3] {
    const PALETTE: [[f32; 3]; 6] = [
        [0.98, 0.28, 0.44],
        [1.00, 0.78, 0.16],
        [0.24, 0.85, 0.55],
        [0.20, 0.64, 1.00],
        [0.74, 0.36, 0.98],
        [1.00, 0.48, 0.22],
    ];
    let idx = (rng.next_u64() as usize) % PALETTE.len();
    PALETTE[idx]
}

impl ParticleSystem {
    pub fn new(config: ParticleConfig) -> Self {
        let cap = Self::effective_cap(&config);
        let rng = FastRng::new(config.seed);
        Self { config, particles: Vec::with_capacity(cap.min(4096)), time_sec: 0.0, spawn_carry: 0.0, rng }
    }

    pub fn from_preset(preset: ParticlePreset, seed: u64) -> Self {
        let mut cfg = ParticleConfig::from_preset(preset);
        cfg.seed = seed;
        Self::new(cfg)
    }

    fn effective_cap(cfg: &ParticleConfig) -> usize {
        let scale = cfg.budget_scale.clamp(0.1, 1.0);
        ((cfg.max_particles as f32) * scale).round().max(1.0) as usize
    }

    pub fn active_count(&self) -> usize {
        self.particles.len()
    }

    fn spawn_one(&mut self, mask: Option<&Image>) {
        let pos = match &self.config.emitter {
            EmitterShape::Point(p) => *p,
            EmitterShape::Line(a, b) => {
                let t = self.rng.next_f32();
                [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
            }
            EmitterShape::Polyline(pts) => {
                let t = self.rng.next_f32();
                sample_polyline(pts, t)
            }
            EmitterShape::Circle { center, radius } => {
                let ang = self.rng.range_f32(0.0, std::f32::consts::TAU);
                let r = self.rng.next_f32().sqrt() * radius.max(0.0);
                [center[0] + ang.cos() * r, center[1] + ang.sin() * r]
            }
            EmitterShape::MaskAlpha => mask.and_then(|m| sample_mask_pos(m, &mut self.rng)).unwrap_or([0.0, 0.0]),
        };

        let ang = match self.config.preset {
            ParticlePreset::Rain => std::f32::consts::FRAC_PI_2 + self.rng.range_f32(-0.18, 0.05),
            ParticlePreset::Snow => std::f32::consts::FRAC_PI_2 + self.rng.range_f32(-0.6, 0.6),
            ParticlePreset::Smoke | ParticlePreset::Embers => -std::f32::consts::FRAC_PI_2 + self.rng.range_f32(-0.75, 0.75),
            ParticlePreset::Sparks | ParticlePreset::Confetti => self.rng.range_f32(0.0, std::f32::consts::TAU),
        };
        let speed = self.rng.range_f32(self.config.speed_min, self.config.speed_max.max(self.config.speed_min));
        let vel = [ang.cos() * speed, ang.sin() * speed];
        let life = (self.config.lifetime_sec * self.rng.range_f32(0.7, 1.3)).max(0.05);
        let size = (self.config.size_px * self.rng.range_f32(0.7, 1.35)).max(0.5);
        let color = if matches!(self.config.preset, ParticlePreset::Confetti) {
            confetti_palette(&mut self.rng)
        } else {
            let jitter = self.rng.range_f32(0.88, 1.12);
            [
                (self.config.base_color[0] * jitter).clamp(0.0, 1.0),
                (self.config.base_color[1] * jitter).clamp(0.0, 1.0),
                (self.config.base_color[2] * jitter).clamp(0.0, 1.0),
            ]
        };

        self.particles.push(Particle {
            pos,
            prev_pos: pos,
            vel,
            age: 0.0,
            lifetime: life,
            size,
            color,
            rotation: self.rng.range_f32(0.0, std::f32::consts::TAU),
            spin: self.rng.range_f32(-4.0, 4.0),
        });
    }

    /// Advance the particle simulation by `dt` seconds.
    pub fn step(&mut self, dt: f32) {
        self.step_with_mask(dt, None);
    }

    /// Advance the particle simulation by `dt` seconds with an optional emission mask.
    pub fn step_with_mask(&mut self, dt: f32, mask: Option<&Image>) {
        if dt <= 0.0 || !dt.is_finite() {
            return;
        }
        let dt = dt.min(0.1);
        self.time_sec += dt;

        let scale = self.config.budget_scale.clamp(0.1, 1.0);
        let cap = Self::effective_cap(&self.config);
        self.spawn_carry += self.config.birth_rate.max(0.0) * scale * dt;
        let to_spawn = (self.spawn_carry.floor() as usize).min(cap.saturating_sub(self.particles.len()));
        self.spawn_carry -= to_spawn as f32;
        for _ in 0..to_spawn {
            self.spawn_one(mask);
        }

        let drag_factor = (-self.config.drag.max(0.0) * dt).exp();
        let gx = self.config.gravity[0];
        let gy = self.config.gravity[1];
        let wx = self.config.wind[0];
        let wy = self.config.wind[1];
        let curl_str = self.config.curl_strength;
        let curl_scale = self.config.curl_scale;
        let seed = self.config.seed as u32;
        let t = self.time_sec;
        let floor_y = self.config.floor_y;
        let rest = self.config.bounce_restitution.clamp(0.0, 0.98);
        let fric = self.config.floor_friction.clamp(0.0, 1.0);

        self.particles.retain_mut(|p| {
            p.age += dt;
            if p.age >= p.lifetime {
                return false;
            }
            p.prev_pos = p.pos;
            let curl = if curl_str.abs() > 1e-4 {
                curl_noise_2d(p.pos[0], p.pos[1], t, curl_scale, seed)
            } else {
                [0.0, 0.0]
            };
            p.vel[0] = (p.vel[0] + (gx + wx + curl[0] * curl_str) * dt) * drag_factor;
            p.vel[1] = (p.vel[1] + (gy + wy + curl[1] * curl_str) * dt) * drag_factor;
            p.pos[0] += p.vel[0] * dt;
            p.pos[1] += p.vel[1] * dt;
            p.rotation += p.spin * dt;
            if let Some(fy) = floor_y {
                if p.pos[1] > fy && p.vel[1] > 0.0 {
                    p.pos[1] = fy;
                    p.vel[1] = -p.vel[1] * rest;
                    p.vel[0] *= fric;
                }
            }
            true
        });
    }

    /// Deterministically step from current time up to `target_time` at `fps`.
    pub fn simulate_to(&mut self, target_time: f32, fps: f32) {
        let dt = (1.0 / fps.clamp(10.0, 240.0)).max(1e-3);
        let max_steps = 1800usize;
        let mut steps = 0;
        while self.time_sec + 1e-5 < target_time && steps < max_steps {
            let step_dt = dt.min(target_time - self.time_sec);
            self.step(step_dt);
            steps += 1;
        }
    }

    /// Rasterize all live particles with radial falloff and velocity motion-blur streaks.
    pub fn render(&self, width: u32, height: u32, preview_stride: u32) -> Image {
        if width == 0 || height == 0 {
            return Image::new(width, height);
        }
        let stride = clamp_stride(preview_stride);
        let rw = (width / stride).max(1);
        let rh = (height / stride).max(1);
        let inv_s = 1.0 / stride as f32;
        let mut out = Image::new(rw, rh);
        let additive = self.config.additive;
        let stretch = self.config.motion_blur_stretch.clamp(0.0, 6.0);

        for p in &self.particles {
            let life_t = (p.age / p.lifetime.max(1e-4)).clamp(0.0, 1.0);
            let alpha = (life_t * 6.0).min(1.0) * (1.0 - life_t).powf(1.35);
            if alpha <= 1e-3 {
                continue;
            }
            let x1 = p.pos[0] * inv_s;
            let y1 = p.pos[1] * inv_s;
            let dx = (p.pos[0] - p.prev_pos[0]) * stretch * inv_s;
            let dy = (p.pos[1] - p.prev_pos[1]) * stretch * inv_s;
            let x0 = x1 - dx;
            let y0 = y1 - dy;
            let rad = (p.size * inv_s * if matches!(self.config.preset, ParticlePreset::Smoke) { 1.0 + life_t * 1.4 } else { 1.0 }).max(0.8);
            splat_capsule(&mut out, [x0, y0], [x1, y1], CapsuleStyle { radius: rad, color: p.color, alpha, additive });
        }

        if stride > 1 {
            resize_bilinear(&out, width, height)
        } else {
            out
        }
    }
}

#[derive(Clone, Copy)]
struct CapsuleStyle {
    radius: f32,
    color: [f32; 3],
    alpha: f32,
    additive: bool,
}

fn splat_capsule(img: &mut Image, a: [f32; 2], b: [f32; 2], style: CapsuleStyle) {
    let radius = style.radius;
    let color = style.color;
    let alpha = style.alpha;
    let additive = style.additive;
    let w = img.width as i32;
    let h = img.height as i32;
    let min_x = (a[0].min(b[0]) - radius - 1.0).floor().max(0.0) as i32;
    let max_x = (a[0].max(b[0]) + radius + 1.0).ceil().min((w - 1) as f32) as i32;
    let min_y = (a[1].min(b[1]) - radius - 1.0).floor().max(0.0) as i32;
    let max_y = (a[1].max(b[1]) + radius + 1.0).ceil().min((h - 1) as f32) as i32;
    if min_x > max_x || min_y > max_y {
        return;
    }
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let ab_len2 = abx * abx + aby * aby;
    let inv_r2 = 1.0 / (radius * radius).max(1e-4);

    for y in min_y..=max_y {
        let py = y as f32 + 0.5;
        for x in min_x..=max_x {
            let px = x as f32 + 0.5;
            let t = if ab_len2 > 1e-5 { ((px - a[0]) * abx + (py - a[1]) * aby) / ab_len2 } else { 0.0 }.clamp(0.0, 1.0);
            let cx = a[0] + abx * t;
            let cy = a[1] + aby * t;
            let d2 = (px - cx) * (px - cx) + (py - cy) * (py - cy);
            if d2 >= radius * radius {
                continue;
            }
            let falloff = (1.0 - d2 * inv_r2).powi(2);
            let sa = (alpha * falloff).clamp(0.0, 1.0);
            let src = [color[0] * sa, color[1] * sa, color[2] * sa, sa];
            let idx = (y as usize) * (img.width as usize) + (x as usize);
            if let Some(dst) = img.data.get_mut(idx) {
                if additive {
                    dst[0] = (dst[0] + src[0]).min(2.0);
                    dst[1] = (dst[1] + src[1]).min(2.0);
                    dst[2] = (dst[2] + src[2]).min(2.0);
                    dst[3] = (dst[3] + src[3]).min(1.0);
                } else {
                    *dst = alpha_over(*dst, src);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ParticlePreset, ParticleSystem};

    #[test]
    fn particle_simulation_is_deterministic_and_bounces_on_floor() {
        let mut a = ParticleSystem::from_preset(ParticlePreset::Sparks, 42);
        let mut b = ParticleSystem::from_preset(ParticlePreset::Sparks, 42);
        a.simulate_to(0.8, 30.0);
        b.simulate_to(0.8, 30.0);
        assert_eq!(a.particles, b.particles);
        assert!(a.active_count() > 20);
        if let Some(floor_y) = a.config.floor_y {
            assert!(a.particles.iter().all(|p| p.pos[1] <= floor_y + 1e-2));
        }
        let frame = a.render(320, 180, 2);
        assert_eq!((frame.width, frame.height), (320, 180));
        assert!(frame.data.iter().any(|px| px[3] > 0.05));
    }
}
