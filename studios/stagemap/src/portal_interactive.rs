//! Interactive StageMap engines:
//! - Head-tracked off-axis asymmetric frustum 3D portal window
//! - Frame-differencing hand/shadow silhouette collider driving 2,000 particles
//! - `chrono`-driven clock-synced "Fake Window to Anywhere" with continuous
//!   dawn / day / dusk / night sky lighting

use std::time::{SystemTime, UNIX_EPOCH};

use chrono::{DateTime, FixedOffset, Timelike};
use serde::{Deserialize, Serialize};

/// Exact particle count driven by the shadow silhouette collider.
pub const PARTICLE_COUNT: usize = 2000;

/// Off-axis webcam head pose (normalized screen-centered coordinates, `z > 0.2`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HeadPose {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Default for HeadPose {
    fn default() -> Self {
        Self { x: 0.0, y: 0.0, z: 1.0 }
    }
}

impl HeadPose {
    /// Update head pose with finite bounds clamping.
    pub fn update_head_pose(&mut self, x: f32, y: f32, z: f32) {
        self.x = if x.is_finite() { x.clamp(-1.5, 1.5) } else { 0.0 };
        self.y = if y.is_finite() { y.clamp(-1.5, 1.5) } else { 0.0 };
        self.z = if z.is_finite() { z.clamp(0.25, 4.0) } else { 1.0 };
    }

    /// Asymmetric off-axis frustum planes `(left, right, bottom, top)` at near plane.
    pub fn asymmetric_frustum(&self, half_w: f32, half_h: f32, near: f32) -> [f32; 4] {
        let z = self.z.max(0.25);
        let scale = near / z;
        let left = (-half_w - self.x) * scale;
        let right = (half_w - self.x) * scale;
        let bottom = (-half_h - self.y) * scale;
        let top = (half_h - self.y) * scale;
        [left, right, bottom, top]
    }
}

/// One particle in the 2,000-particle interactive physics wall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WallParticle {
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub home_x: f32,
    pub home_y: f32,
    pub energy: f32,
}

/// Frame-differencing shadow/hand silhouette collider driving 2,000 particles.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShadowParticleWall {
    pub grid_w: u32,
    pub grid_h: u32,
    pub diff_threshold: f32,
    pub repulsion_strength: f32,
    pub spring_stiffness: f32,
    pub sim_time_s: f32,
    pub last_collisions: usize,
    #[serde(skip)]
    pub particles: Vec<WallParticle>,
    #[serde(skip)]
    pub prev_luma: Vec<u8>,
}

impl Default for ShadowParticleWall {
    fn default() -> Self {
        let mut wall = Self {
            grid_w: 32,
            grid_h: 18,
            diff_threshold: 0.14,
            repulsion_strength: 1.8,
            spring_stiffness: 6.5,
            sim_time_s: 0.0,
            last_collisions: 0,
            particles: Vec::new(),
            prev_luma: Vec::new(),
        };
        wall.ensure_particles();
        wall
    }
}

impl ShadowParticleWall {
    /// Ensure all `PARTICLE_COUNT` (2,000) particles exist in deterministic lattice positions.
    pub fn ensure_particles(&mut self) {
        if self.particles.len() == PARTICLE_COUNT {
            return;
        }
        self.particles = Vec::with_capacity(PARTICLE_COUNT);
        let cols = 50usize;
        let rows = PARTICLE_COUNT / cols;
        for i in 0..PARTICLE_COUNT {
            let cx = i % cols;
            let cy = i / cols;
            let hx = (cx as f32 + 0.5) / (cols as f32);
            let hy = (cy as f32 + 0.5) / (rows as f32);
            self.particles.push(WallParticle {
                x: hx,
                y: hy,
                vx: 0.0,
                vy: 0.0,
                home_x: hx,
                home_y: hy,
                energy: 0.0,
            });
        }
    }

    /// Release transient frame-diff history buffer while keeping simulation parameters.
    pub fn trim_caches(&mut self) {
        self.prev_luma.clear();
        self.prev_luma.shrink_to_fit();
        self.particles.clear();
        self.particles.shrink_to_fit();
    }

    /// Step physics with an optional grayscale silhouette/webcam frame difference.
    pub fn step_with_silhouette(&mut self, frame_luma: &[u8], dt_s: f32) -> usize {
        self.ensure_particles();
        let dt = if dt_s.is_finite() { dt_s.clamp(0.001, 0.05) } else { 1.0 / 60.0 };
        self.sim_time_s += dt;

        let expected = (self.grid_w as usize).saturating_mul(self.grid_h as usize);
        let mut active_cells = Vec::new();
        if !frame_luma.is_empty() && frame_luma.len() == expected {
            let thresh = (self.diff_threshold.clamp(0.02, 0.9) * 255.0) as u8;
            if self.prev_luma.len() == expected {
                for y in 0..self.grid_h {
                    for x in 0..self.grid_w {
                        let idx = (y as usize) * (self.grid_w as usize) + (x as usize);
                        let diff = frame_luma[idx].abs_diff(self.prev_luma[idx]);
                        if diff >= thresh {
                            active_cells.push((
                                (x as f32 + 0.5) / (self.grid_w as f32),
                                (y as f32 + 0.5) / (self.grid_h as f32),
                                f32::from(diff) / 255.0,
                            ));
                        }
                    }
                }
            } else {
                // First frame: treat bright silhouette mask pixels as direct colliders.
                for y in 0..self.grid_h {
                    for x in 0..self.grid_w {
                        let idx = (y as usize) * (self.grid_w as usize) + (x as usize);
                        if frame_luma[idx] >= thresh {
                            active_cells.push((
                                (x as f32 + 0.5) / (self.grid_w as f32),
                                (y as f32 + 0.5) / (self.grid_h as f32),
                                f32::from(frame_luma[idx]) / 255.0,
                            ));
                        }
                    }
                }
            }
            self.prev_luma = frame_luma.to_vec();
        }

        let mut collisions = 0usize;
        let repulse = self.repulsion_strength.clamp(0.1, 8.0);
        let spring = self.spring_stiffness.clamp(0.5, 20.0);
        let damp = (-4.5 * dt).exp();
        let radius = 0.085_f32;
        let radius2 = radius * radius;

        for p in &mut self.particles {
            let mut ax = (p.home_x - p.x) * spring;
            let mut ay = (p.home_y - p.y) * spring;

            let mut hit = false;
            for &(cx, cy, strength) in &active_cells {
                let dx = p.x - cx;
                let dy = p.y - cy;
                let d2 = dx * dx + dy * dy;
                if d2 < radius2 {
                    let dist = d2.sqrt().max(0.004);
                    let falloff = 1.0 - dist / radius;
                    let push = repulse * falloff * (0.4 + strength * 0.6);
                    ax += (dx / dist) * push;
                    ay += (dy / dist) * push;
                    p.energy = (p.energy + falloff * 0.7).min(1.0);
                    hit = true;
                }
            }
            if hit {
                collisions += 1;
            }
            p.vx = (p.vx + ax * dt) * damp;
            p.vy = (p.vy + ay * dt) * damp;
            p.x = (p.x + p.vx * dt).clamp(0.0, 1.0);
            p.y = (p.y + p.vy * dt).clamp(0.0, 1.0);
            p.energy = (p.energy * (-2.2 * dt).exp()).clamp(0.0, 1.0);
        }

        self.last_collisions = collisions;
        collisions
    }
}

/// Scenes available in the clock-synced "Fake Window to Anywhere".
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FakeWindowScene {
    #[default]
    TokyoNeonRain,
    AlpineSunrise,
    OrbitalCupola,
    BioluminescentReef,
}

impl FakeWindowScene {
    pub const ALL: [Self; 4] = [
        Self::TokyoNeonRain,
        Self::AlpineSunrise,
        Self::OrbitalCupola,
        Self::BioluminescentReef,
    ];

    pub const fn slug(self) -> &'static str {
        match self {
            Self::TokyoNeonRain => "tokyo_neon_rain",
            Self::AlpineSunrise => "alpine_sunrise",
            Self::OrbitalCupola => "orbital_cupola",
            Self::BioluminescentReef => "bioluminescent_reef",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::TokyoNeonRain => "Tokyo Neon Rain",
            Self::AlpineSunrise => "Alpine Sunrise",
            Self::OrbitalCupola => "Orbital Cupola",
            Self::BioluminescentReef => "Bioluminescent Reef",
        }
    }
}

/// Continuous lighting state derived from local clock hour (`0.0..24.0`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WindowLighting {
    pub hour_f32: f32,
    pub phase_name: String,
    pub sky_top_rgb: [u8; 3],
    pub sky_horizon_rgb: [u8; 3],
    pub sun_elevation: f32,
}

/// Clock-synced fake window state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FakeWindowState {
    pub scene: FakeWindowScene,
    pub hour_f32: f32,
    pub utc_offset_minutes: i32,
    pub last_iso_time: String,
    pub window_mullions: bool,
}

impl Default for FakeWindowState {
    fn default() -> Self {
        Self {
            scene: FakeWindowScene::TokyoNeonRain,
            hour_f32: 20.5,
            utc_offset_minutes: 0,
            last_iso_time: "2026-01-01T20:30:00+00:00".into(),
            window_mullions: true,
        }
    }
}

impl FakeWindowState {
    /// Sync the window sky lighting to either an explicit override hour or the
    /// current system clock converted through `chrono::DateTime` + `FixedOffset`.
    pub fn sync_local_clock(&mut self, utc_offset_minutes: i32, override_hour: Option<f32>) -> WindowLighting {
        self.utc_offset_minutes = utc_offset_minutes.clamp(-720, 840);
        let Some(offset) = FixedOffset::east_opt(self.utc_offset_minutes * 60)
            .or_else(|| FixedOffset::east_opt(0))
        else {
            if let Some(hr) = override_hour
                && hr.is_finite()
            {
                self.hour_f32 = hr.rem_euclid(24.0);
            }
            return compute_lighting_from_time(self.hour_f32);
        };

        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| (d.as_secs() as i64, d.subsec_nanos()))
            .unwrap_or((1_767_225_600, 0));
        if let Some(utc) = DateTime::from_timestamp(now_secs.0, now_secs.1) {
            let local = utc.with_timezone(&offset);
            self.last_iso_time = local.to_rfc3339();
            if override_hour.is_none() {
                self.hour_f32 = local.hour() as f32
                    + local.minute() as f32 / 60.0
                    + local.second() as f32 / 3600.0;
            }
        }
        if let Some(hr) = override_hour
            && hr.is_finite()
        {
            self.hour_f32 = hr.rem_euclid(24.0);
        }
        compute_lighting_from_time(self.hour_f32)
    }
}

/// Compute continuous dawn/day/dusk/night sky lighting for `hour_f32 in 0..24`.
pub fn compute_lighting_from_time(hour_f32: f32) -> WindowLighting {
    let h = if hour_f32.is_finite() { hour_f32.rem_euclid(24.0) } else { 12.0 };
    let angle = (h - 6.0) / 24.0 * std::f32::consts::TAU;
    let sun_elev = angle.sin().clamp(-1.0, 1.0);

    let (phase_name, top, horiz) = if (5.0..7.5).contains(&h) {
        let t = (h - 5.0) / 2.5;
        ("dawn", lerp_rgb([18, 24, 52], [68, 128, 206], t), lerp_rgb([140, 82, 92], [244, 178, 118], t))
    } else if (7.5..17.5).contains(&h) {
        let day_t = ((h - 7.5) / 10.0 * std::f32::consts::PI).sin();
        ("day", lerp_rgb([56, 112, 198], [32, 96, 208], day_t), lerp_rgb([186, 214, 242], [218, 232, 248], day_t))
    } else if (17.5..20.5).contains(&h) {
        let t = (h - 17.5) / 3.0;
        ("dusk", lerp_rgb([64, 96, 178], [16, 20, 44], t), lerp_rgb([242, 138, 86], [88, 44, 78], t))
    } else {
        ("night", [8, 11, 24], [18, 26, 48])
    };

    WindowLighting {
        hour_f32: h,
        phase_name: phase_name.to_string(),
        sky_top_rgb: top,
        sky_horizon_rgb: horiz,
        sun_elevation: sun_elev,
    }
}

/// Render the webcam head-tracked off-axis 3D portal window.
pub fn render_head_tracked_portal(width: u32, height: u32, pose: &HeadPose) -> Vec<u8> {
    let w = width.max(1);
    let h = height.max(1);
    let mut out = vec![0u8; (w as usize) * (h as usize) * 4];
    let z = pose.z.clamp(0.25, 4.0);
    let [fl, fr, fb, ft] = pose.asymmetric_frustum(0.8, 0.45, 0.5);
    let shift_x = ((fl + fr) * 0.5) * 2.2;
    let shift_y = ((fb + ft) * 0.5) * 2.2;

    for y in 0..h {
        let ny = (y as f32) / ((h - 1).max(1) as f32) - 0.5;
        for x in 0..w {
            let nx = (x as f32) / ((w - 1).max(1) as f32) - 0.5;
            let off = ((y as usize) * (w as usize) + (x as usize)) * 4;

            // Sample 5 receding parallax tunnel frames driven by off-axis shift.
            let mut r = 8.0_f32;
            let mut g = 10.0_f32;
            let mut b = 16.0_f32;
            for layer in 0..5 {
                let d = 0.25 + (layer as f32) * 0.35;
                let lx = nx + shift_x * d;
                let ly = ny + shift_y * d;
                let half = (0.46 / (1.0 + d * 0.9 * z.sqrt())).clamp(0.06, 0.48);
                let ex = (lx.abs() - half).abs();
                let ey = (ly.abs() - half).abs();
                let on_frame = (lx.abs() <= half + 0.01 && ey < 0.008)
                    || (ly.abs() <= half + 0.01 && ex < 0.008);
                if on_frame {
                    let fade = 1.0 - (layer as f32) * 0.16;
                    r += 59.0 * fade;
                    g += (130.0 + layer as f32 * 14.0) * fade;
                    b += 246.0 * fade;
                }
            }
            // Inner glowing target sphere showing strong head-parallax offset.
            let sx = nx + shift_x * 1.45;
            let sy = ny + shift_y * 1.45;
            let sd = (sx * sx + sy * sy).sqrt();
            if sd < 0.095 {
                let t = 1.0 - sd / 0.095;
                r += 40.0 + 180.0 * t;
                g += 120.0 + 120.0 * t;
                b += 255.0 * t;
            }
            out[off] = r.round().clamp(0.0, 255.0) as u8;
            out[off + 1] = g.round().clamp(0.0, 255.0) as u8;
            out[off + 2] = b.round().clamp(0.0, 255.0) as u8;
            out[off + 3] = 255;
        }
    }
    out
}

/// Render the 2,000-particle interactive shadow wall.
pub fn render_shadow_particle_wall(width: u32, height: u32, wall: &ShadowParticleWall) -> Vec<u8> {
    let w = width.max(1);
    let h = height.max(1);
    let mut out = vec![0u8; (w as usize) * (h as usize) * 4];
    for px in out.chunks_exact_mut(4) {
        px[0] = 9;
        px[1] = 11;
        px[2] = 16;
        px[3] = 255;
    }

    let local_particles;
    let particles = if wall.particles.len() == PARTICLE_COUNT {
        &wall.particles
    } else {
        let mut clone = wall.clone();
        clone.ensure_particles();
        local_particles = clone.particles;
        &local_particles
    };

    for p in particles {
        let px = (p.x * (w - 1) as f32).round() as i32;
        let py = (p.y * (h - 1) as f32).round() as i32;
        let e = p.energy.clamp(0.0, 1.0);
        let r = (78.0 + e * 170.0).clamp(0.0, 255.0) as u8;
        let g = (142.0 + e * 105.0).clamp(0.0, 255.0) as u8;
        let b = (246.0 - e * 40.0).clamp(0.0, 255.0) as u8;

        for dy in -1..=1 {
            for dx in -1..=1 {
                let x = px + dx;
                let y = py + dy;
                if x >= 0 && y >= 0 && (x as u32) < w && (y as u32) < h {
                    let off = ((y as usize) * (w as usize) + (x as usize)) * 4;
                    let gain = if dx == 0 && dy == 0 { 1.0_f32 } else { 0.45_f32 };
                    out[off] = out[off].saturating_add((f32::from(r) * gain) as u8);
                    out[off + 1] = out[off + 1].saturating_add((f32::from(g) * gain) as u8);
                    out[off + 2] = out[off + 2].saturating_add((f32::from(b) * gain) as u8);
                }
            }
        }
    }
    out
}

/// Render the clock-synced animated "Fake Window to Anywhere".
pub fn render_fake_window(width: u32, height: u32, state: &FakeWindowState) -> Vec<u8> {
    let w = width.max(1);
    let h = height.max(1);
    let mut out = vec![0u8; (w as usize) * (h as usize) * 4];
    let light = compute_lighting_from_time(state.hour_f32);

    for y in 0..h {
        let ny = (y as f32) / ((h - 1).max(1) as f32);
        for x in 0..w {
            let nx = (x as f32) / ((w - 1).max(1) as f32);
            let off = ((y as usize) * (w as usize) + (x as usize)) * 4;

            let mut rgb = lerp_rgb(light.sky_top_rgb, light.sky_horizon_rgb, ny.powf(0.85));
            match state.scene {
                FakeWindowScene::TokyoNeonRain => {
                    if ny > 0.62 {
                        let tower = ((nx * 18.0).floor() as u32).wrapping_mul(2654435761);
                        let height_line = 0.45 + ((tower & 0xFF) as f32 / 255.0) * 0.35;
                        if ny > height_line {
                            rgb = [14, 18, 30];
                            if ((x / 5) + (y / 7) + tower) % 11 == 0 {
                                rgb = if tower % 2 == 0 { [236, 72, 153] } else { [56, 189, 248] };
                            }
                        }
                    }
                    if (x + y * 3) % 47 == 0 {
                        rgb = lerp_rgb(rgb, [148, 210, 255], 0.35);
                    }
                }
                FakeWindowScene::AlpineSunrise => {
                    let ridge = 0.56 + 0.14 * (nx * 6.2).sin().abs() + 0.05 * (nx * 19.0).cos();
                    if ny > ridge {
                        rgb = lerp_rgb([28, 38, 56], [220, 230, 245], ((ridge + 0.05 - ny) * 8.0 + 1.0).clamp(0.0, 1.0));
                    }
                }
                FakeWindowScene::OrbitalCupola => {
                    let dx = nx - 0.5;
                    let dy = ny - 1.15;
                    let d = (dx * dx + dy * dy).sqrt();
                    rgb = if d < 0.85 {
                        lerp_rgb([12, 68, 178], [100, 185, 255], (1.0 - (0.85 - d) * 6.0).clamp(0.0, 1.0))
                    } else if d < 0.90 {
                        lerp_rgb([64, 162, 255], [4, 6, 14], (d - 0.85) / 0.05)
                    } else {
                        [4, 6, 14]
                    };
                }
                FakeWindowScene::BioluminescentReef => {
                    let wave = 0.5 + 0.5 * ((nx * 12.0 + ny * 6.0).sin());
                    rgb = lerp_rgb([6, 26, 48], [16, 185, 168], wave * 0.6 * ny);
                }
            }

            if state.window_mullions {
                let border = x < 6 || y < 6 || x + 6 >= w || y + 6 >= h;
                let cross = x.abs_diff(w / 2) < 4 || y.abs_diff(h / 2) < 4;
                if border || cross {
                    rgb = [18, 22, 30];
                }
            }

            out[off] = rgb[0];
            out[off + 1] = rgb[1];
            out[off + 2] = rgb[2];
            out[off + 3] = 255;
        }
    }
    out
}

fn lerp_rgb(a: [u8; 3], b: [u8; 3], t: f32) -> [u8; 3] {
    let k = t.clamp(0.0, 1.0);
    [
        (f32::from(a[0]) * (1.0 - k) + f32::from(b[0]) * k).round().clamp(0.0, 255.0) as u8,
        (f32::from(a[1]) * (1.0 - k) + f32::from(b[1]) * k).round().clamp(0.0, 255.0) as u8,
        (f32::from(a[2]) * (1.0 - k) + f32::from(b[2]) * k).round().clamp(0.0, 255.0) as u8,
    ]
}
