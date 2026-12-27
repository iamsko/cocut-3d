//! 3D Camera Rig (Orbit/Fly/Dolly, 18-135mm focal length), cubic-bezier keyframe animation
//! tracks, 360-degree turntable generator, and Cross-Studio Live Bridge handoff packets.

use std::f32::consts::TAU;

use cocut_mods::encode_base64;
use serde::{Deserialize, Serialize};

use crate::math::{EPSILON, Mat4, Ray, Transform3D, Vec2, Vec3, clamp01, finite_or, lerp};

/// Full-frame 35mm cinema sensor height in millimeters (used for focal-length -> FOV math).
const SENSOR_HEIGHT_MM: f32 = 24.0;
/// Minimum supported lens focal length (ultra-wide 18mm).
pub const MIN_FOCAL_MM: f32 = 18.0;
/// Maximum supported lens focal length (telephoto 135mm).
pub const MAX_FOCAL_MM: f32 = 135.0;

/// Interactive camera navigation mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CameraMode {
    #[default]
    Orbit,
    Fly,
    Dolly,
}

/// Curated one-click studio camera framing presets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CameraPreset {
    HeroThreeQuarter,
    Front,
    Side,
    Top,
    DramaticLow,
    CloseUpMacro,
}

impl CameraPreset {
    pub const ALL: [Self; 6] = [
        Self::HeroThreeQuarter,
        Self::Front,
        Self::Side,
        Self::Top,
        Self::DramaticLow,
        Self::CloseUpMacro,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::HeroThreeQuarter => "Hero",
            Self::Front => "Front",
            Self::Side => "Side",
            Self::Top => "Top",
            Self::DramaticLow => "Low",
            Self::CloseUpMacro => "Macro",
        }
    }
}

/// 3D studio camera rig supporting Orbit, Fly, and Dolly navigation with 18–135mm optics.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraRig {
    pub mode: CameraMode,
    pub target: Vec3,
    /// Horizontal orbit azimuth in radians.
    pub yaw: f32,
    /// Vertical elevation angle in radians (clamped to avoid gimbal lock).
    pub pitch: f32,
    /// Orbit distance from `target`.
    pub distance: f32,
    /// Lens focal length in millimeters (`18.0..=135.0`).
    pub focal_length_mm: f32,
    pub near: f32,
    pub far: f32,
    /// Optional explicit position override used in `CameraMode::Fly`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fly_position: Option<Vec3>,
}

impl Default for CameraRig {
    fn default() -> Self {
        Self::from_preset(CameraPreset::HeroThreeQuarter)
    }
}

impl CameraRig {
    /// Construct a camera rig from a studio framing preset.
    pub fn from_preset(preset: CameraPreset) -> Self {
        match preset {
            CameraPreset::HeroThreeQuarter => Self {
                mode: CameraMode::Orbit,
                target: Vec3::new(0.0, 0.1, 0.0),
                yaw: 0.62,
                pitch: 0.32,
                distance: 4.4,
                focal_length_mm: 50.0,
                near: 0.05,
                far: 120.0,
                fly_position: None,
            },
            CameraPreset::Front => Self {
                mode: CameraMode::Orbit,
                target: Vec3::ZERO,
                yaw: 0.0,
                pitch: 0.06,
                distance: 4.2,
                focal_length_mm: 55.0,
                near: 0.05,
                far: 120.0,
                fly_position: None,
            },
            CameraPreset::Side => Self {
                mode: CameraMode::Orbit,
                target: Vec3::ZERO,
                yaw: std::f32::consts::FRAC_PI_2,
                pitch: 0.06,
                distance: 4.2,
                focal_length_mm: 55.0,
                near: 0.05,
                far: 120.0,
                fly_position: None,
            },
            CameraPreset::Top => Self {
                mode: CameraMode::Orbit,
                target: Vec3::ZERO,
                yaw: 0.0,
                pitch: 1.42,
                distance: 4.8,
                focal_length_mm: 45.0,
                near: 0.05,
                far: 120.0,
                fly_position: None,
            },
            CameraPreset::DramaticLow => Self {
                mode: CameraMode::Orbit,
                target: Vec3::new(0.0, 0.25, 0.0),
                yaw: -0.52,
                pitch: -0.18,
                distance: 3.6,
                focal_length_mm: 32.0,
                near: 0.05,
                far: 120.0,
                fly_position: None,
            },
            CameraPreset::CloseUpMacro => Self {
                mode: CameraMode::Orbit,
                target: Vec3::new(0.0, 0.15, 0.0),
                yaw: 0.45,
                pitch: 0.18,
                distance: 2.3,
                focal_length_mm: 95.0,
                near: 0.05,
                far: 120.0,
                fly_position: None,
            },
        }
    }

    /// Apply a preset in-place.
    pub fn apply_preset(&mut self, preset: CameraPreset) {
        *self = Self::from_preset(preset);
    }

    /// World-space eye position derived from orbit/fly state.
    pub fn position(&self) -> Vec3 {
        if self.mode == CameraMode::Fly
            && let Some(p) = self.fly_position
        {
            return p.sanitize();
        }
        let pitch = finite_or(self.pitch, 0.3).clamp(-1.48, 1.48);
        let yaw = finite_or(self.yaw, 0.6);
        let dist = finite_or(self.distance, 4.4).clamp(0.35, 80.0);
        let (sp, cp) = pitch.sin_cos();
        let (sy, cy) = yaw.sin_cos();
        let offset = Vec3::new(dist * cp * sy, dist * sp, dist * cp * cy);
        self.target.sanitize().add(offset)
    }

    /// Unit forward, right, and up basis vectors of the camera.
    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let eye = self.position();
        let forward = self.target.sanitize().sub(eye).normalized_or(Vec3::new(0.0, 0.0, -1.0));
        let world_up = if forward.y.abs() > 0.98 { Vec3::Z } else { Vec3::Y };
        let right = forward.cross(world_up).normalized_or(Vec3::X);
        let up = right.cross(forward).normalized_or(Vec3::Y);
        (forward, right, up)
    }

    /// Vertical field of view in radians derived from 35mm full-frame focal length.
    pub fn fov_y_rad(&self) -> f32 {
        let fl = finite_or(self.focal_length_mm, 50.0).clamp(MIN_FOCAL_MM, MAX_FOCAL_MM);
        2.0 * (SENSOR_HEIGHT_MM / (2.0 * fl)).atan()
    }

    /// Vertical field of view in degrees.
    pub fn fov_y_deg(&self) -> f32 {
        self.fov_y_rad().to_degrees()
    }

    pub fn set_focal_length_mm(&mut self, mm: f32) {
        self.focal_length_mm = finite_or(mm, 50.0).clamp(MIN_FOCAL_MM, MAX_FOCAL_MM);
    }

    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.position(), self.target.sanitize(), Vec3::Y)
    }

    pub fn projection_matrix(&self, aspect: f32) -> Mat4 {
        Mat4::perspective_rh(self.fov_y_rad(), aspect, self.near, self.far)
    }

    pub fn view_projection(&self, aspect: f32) -> Mat4 {
        self.projection_matrix(aspect).mul_mat(&self.view_matrix())
    }

    /// Orbit camera around `target` by `(delta_yaw, delta_pitch)` radians.
    pub fn orbit(&mut self, delta_yaw: f32, delta_pitch: f32) {
        self.mode = CameraMode::Orbit;
        self.fly_position = None;
        self.yaw = finite_or(self.yaw + delta_yaw, 0.0);
        self.pitch = finite_or(self.pitch + delta_pitch, 0.0).clamp(-1.48, 1.48);
    }

    /// Pan target along the camera's local right/up plane.
    pub fn pan(&mut self, delta_right: f32, delta_up: f32) {
        let (_, right, up) = self.basis();
        let scale = self.distance.max(0.5) * 0.0022;
        let shift = right.scale(-delta_right * scale).add(up.scale(delta_up * scale));
        self.target = self.target.add(shift).sanitize();
        if let Some(p) = &mut self.fly_position {
            *p = p.add(shift).sanitize();
        }
    }

    /// Dolly camera closer/farther along the viewing axis.
    pub fn dolly(&mut self, delta: f32) {
        let factor = (1.0 - finite_or(delta, 0.0) * 0.12).clamp(0.5, 1.8);
        self.distance = (self.distance * factor).clamp(0.45, 60.0);
        if self.mode == CameraMode::Fly {
            let (fwd, _, _) = self.basis();
            let pos = self.position().add(fwd.scale(finite_or(delta, 0.0) * 0.25));
            self.fly_position = Some(pos);
            self.target = pos.add(fwd.scale(self.distance));
        }
    }

    /// Fly camera forward/strafe/vertical in world units.
    pub fn fly_move(&mut self, forward_amt: f32, right_amt: f32, up_amt: f32) {
        let (fwd, right, up) = self.basis();
        let delta = fwd
            .scale(finite_or(forward_amt, 0.0))
            .add(right.scale(finite_or(right_amt, 0.0)))
            .add(up.scale(finite_or(up_amt, 0.0)));
        let pos = self.position().add(delta);
        self.mode = CameraMode::Fly;
        self.fly_position = Some(pos);
        self.target = self.target.add(delta);
    }

    /// Project a world-space point into normalized viewport coordinates `([0..w], [0..h], ndc_z)`.
    pub fn project_point(&self, world: Vec3, width: f32, height: f32) -> Option<(Vec2, f32)> {
        if width <= 1.0 || height <= 1.0 {
            return None;
        }
        let vp = self.view_projection(width / height);
        let clip = vp.mul_vec4(crate::math::Vec4::from_vec3(world, 1.0));
        if clip.w <= 0.001 || !clip.w.is_finite() {
            return None;
        }
        let inv_w = 1.0 / clip.w;
        let ndc_x = clip.x * inv_w;
        let ndc_y = clip.y * inv_w;
        let ndc_z = clip.z * inv_w;
        let sx = (ndc_x * 0.5 + 0.5) * width;
        let sy = (0.5 - ndc_y * 0.5) * height;
        Some((Vec2::new(sx, sy), ndc_z))
    }

    /// Unproject a normalized viewport coordinate `u, v in [0, 1]` into a world-space [`Ray`].
    pub fn ray_from_uv(&self, u: f32, v: f32, aspect: f32) -> Ray {
        let (fwd, right, up) = self.basis();
        let half_h = (0.5 * self.fov_y_rad()).tan();
        let half_w = half_h * finite_or(aspect, 1.0).max(0.01);
        let ndc_x = u * 2.0 - 1.0;
        let ndc_y = 1.0 - v * 2.0;
        let dir = fwd.add(right.scale(ndc_x * half_w)).add(up.scale(ndc_y * half_h));
        Ray::new(self.position(), dir)
    }
}

// ============================================================================
// Cubic-Bezier Keyframe Animation
// ============================================================================

/// Cubic-Bezier easing handle (`(p1x, p1y, p2x, p2y)` in `[0, 1]`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BezierEasing {
    pub p1x: f32,
    pub p1y: f32,
    pub p2x: f32,
    pub p2y: f32,
}

impl Default for BezierEasing {
    fn default() -> Self {
        Self::EASE_IN_OUT
    }
}

impl BezierEasing {
    pub const LINEAR: Self = Self { p1x: 0.33, p1y: 0.33, p2x: 0.67, p2y: 0.67 };
    pub const EASE_IN_OUT: Self = Self { p1x: 0.42, p1y: 0.0, p2x: 0.58, p2y: 1.0 };
    pub const EASE_OUT: Self = Self { p1x: 0.16, p1y: 1.0, p2x: 0.3, p2y: 1.0 };

    /// Evaluate eased progress `y(x)` for `x in [0, 1]` using bounded Newton/bisection solve.
    pub fn sample(&self, x: f32) -> f32 {
        let x = clamp01(x);
        if x <= 0.0 {
            return 0.0;
        }
        if x >= 1.0 {
            return 1.0;
        }
        let p1x = clamp01(self.p1x);
        let p2x = clamp01(self.p2x);
        let mut lo = 0.0f32;
        let mut hi = 1.0f32;
        let mut t = x;
        for _ in 0..10 {
            let bx = cubic_1d(t, p1x, p2x);
            let err = bx - x;
            if err.abs() < 1e-4 {
                break;
            }
            if err < 0.0 {
                lo = t;
            } else {
                hi = t;
            }
            let deriv = cubic_1d_deriv(t, p1x, p2x);
            if deriv.abs() > 1e-4 {
                let next = t - err / deriv;
                t = if next > lo && next < hi { next } else { 0.5 * (lo + hi) };
            } else {
                t = 0.5 * (lo + hi);
            }
        }
        cubic_1d(t, finite_or(self.p1y, 0.0), finite_or(self.p2y, 1.0))
    }
}

#[inline]
fn cubic_1d(t: f32, p1: f32, p2: f32) -> f32 {
    let inv = 1.0 - t;
    3.0 * inv * inv * t * p1 + 3.0 * inv * t * t * p2 + t * t * t
}

#[inline]
fn cubic_1d_deriv(t: f32, p1: f32, p2: f32) -> f32 {
    let inv = 1.0 - t;
    3.0 * inv * inv * p1 + 6.0 * inv * t * (p2 - p1) + 3.0 * t * t * (1.0 - p2)
}

/// Camera pose keyframe at `time_sec`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CameraKeyframe {
    pub time_sec: f32,
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub focal_length_mm: f32,
    #[serde(default)]
    pub easing: BezierEasing,
}

/// Scene object transform keyframe at `time_sec`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ObjectKeyframe {
    pub time_sec: f32,
    pub transform: Transform3D,
    #[serde(default)]
    pub easing: BezierEasing,
}

/// Keyframe track targeting a specific scene object by `object_id`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ObjectAnimationTrack {
    pub object_id: u64,
    pub keyframes: Vec<ObjectKeyframe>,
}

/// Scene animation timeline managing camera and per-object keyframe tracks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnimationTimeline {
    pub fps: f32,
    pub duration_sec: f32,
    pub current_time_sec: f32,
    pub looping: bool,
    pub camera_keyframes: Vec<CameraKeyframe>,
    pub object_tracks: Vec<ObjectAnimationTrack>,
}

impl Default for AnimationTimeline {
    fn default() -> Self {
        Self {
            fps: 24.0,
            duration_sec: 4.0,
            current_time_sec: 0.0,
            looping: true,
            camera_keyframes: Vec::new(),
            object_tracks: Vec::new(),
        }
    }
}

impl AnimationTimeline {
    /// Insert or replace a camera keyframe at `kf.time_sec`, keeping keyframes time-sorted.
    pub fn set_camera_keyframe(&mut self, kf: CameraKeyframe) {
        if let Some(slot) = self.camera_keyframes.iter_mut().find(|k| (k.time_sec - kf.time_sec).abs() < 1e-3) {
            *slot = kf;
        } else {
            self.camera_keyframes.push(kf);
            self.camera_keyframes.sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));
        }
    }

    /// Insert or replace an object transform keyframe.
    pub fn set_object_keyframe(&mut self, object_id: u64, kf: ObjectKeyframe) {
        let track = if let Some(existing) = self.object_tracks.iter_mut().find(|t| t.object_id == object_id) {
            existing
        } else {
            self.object_tracks.push(ObjectAnimationTrack { object_id, keyframes: Vec::new() });
            // Safe because we just pushed an element.
            let last_idx = self.object_tracks.len() - 1;
            &mut self.object_tracks[last_idx]
        };
        if let Some(slot) = track.keyframes.iter_mut().find(|k| (k.time_sec - kf.time_sec).abs() < 1e-3) {
            *slot = kf;
        } else {
            track.keyframes.push(kf);
            track.keyframes.sort_by(|a, b| a.time_sec.total_cmp(&b.time_sec));
        }
    }

    /// Evaluate the animated camera rig at `time_sec`, returning `None` if no camera keyframes exist.
    pub fn sample_camera(&self, time_sec: f32, base: &CameraRig) -> Option<CameraRig> {
        let first = self.camera_keyframes.first()?;
        let t = finite_or(time_sec, 0.0);
        if self.camera_keyframes.len() == 1 || t <= first.time_sec {
            return Some(apply_cam_kf(base, first));
        }
        if let Some(last) = self.camera_keyframes.last()
            && t >= last.time_sec
        {
            return Some(apply_cam_kf(base, last));
        }
        for pair in self.camera_keyframes.windows(2) {
            let (a, b) = (&pair[0], &pair[1]);
            if t >= a.time_sec && t <= b.time_sec {
                let span = (b.time_sec - a.time_sec).max(EPSILON);
                let raw = clamp01((t - a.time_sec) / span);
                let eased = a.easing.sample(raw);
                let mut rig = base.clone();
                rig.mode = CameraMode::Orbit;
                rig.fly_position = None;
                rig.target = a.target.lerp(b.target, eased);
                rig.yaw = lerp(a.yaw, b.yaw, eased);
                rig.pitch = lerp(a.pitch, b.pitch, eased).clamp(-1.48, 1.48);
                rig.distance = lerp(a.distance, b.distance, eased).clamp(0.35, 80.0);
                rig.set_focal_length_mm(lerp(a.focal_length_mm, b.focal_length_mm, eased));
                return Some(rig);
            }
        }
        None
    }

    /// Evaluate an animated object transform at `time_sec`.
    pub fn sample_object_transform(&self, object_id: u64, time_sec: f32) -> Option<Transform3D> {
        let track = self.object_tracks.iter().find(|tr| tr.object_id == object_id)?;
        let first = track.keyframes.first()?;
        let t = finite_or(time_sec, 0.0);
        if track.keyframes.len() == 1 || t <= first.time_sec {
            return Some(first.transform);
        }
        if let Some(last) = track.keyframes.last()
            && t >= last.time_sec
        {
            return Some(last.transform);
        }
        for pair in track.keyframes.windows(2) {
            let (a, b) = (&pair[0], &pair[1]);
            if t >= a.time_sec && t <= b.time_sec {
                let span = (b.time_sec - a.time_sec).max(EPSILON);
                let eased = a.easing.sample(clamp01((t - a.time_sec) / span));
                return Some(Transform3D {
                    translation: a.transform.translation.lerp(b.transform.translation, eased),
                    rotation_deg: a.transform.rotation_deg.lerp(b.transform.rotation_deg, eased),
                    scale: a.transform.scale.lerp(b.transform.scale, eased),
                });
            }
        }
        None
    }

    /// Populate a clean 360-degree camera turntable animation onto this timeline.
    pub fn generate_turntable(&mut self, cfg: &TurntableConfig, base_cam: &CameraRig) -> Vec<CameraRig> {
        let frames = cfg.frame_count.clamp(2, 240);
        let duration = finite_or(cfg.duration_sec, 4.0).clamp(0.25, 60.0);
        let turns = finite_or(cfg.revolutions, 1.0).clamp(0.1, 10.0);
        let start_yaw = base_cam.yaw;
        let end_yaw = start_yaw + TAU * turns;

        self.duration_sec = duration;
        self.fps = (frames as f32 / duration).clamp(1.0, 120.0);
        self.looping = true;
        self.camera_keyframes.clear();

        let easing = if cfg.ease_in_out { BezierEasing::EASE_IN_OUT } else { BezierEasing::LINEAR };
        self.set_camera_keyframe(CameraKeyframe {
            time_sec: 0.0,
            target: base_cam.target,
            yaw: start_yaw,
            pitch: finite_or(cfg.elevation_rad, base_cam.pitch).clamp(-1.45, 1.45),
            distance: finite_or(cfg.distance, base_cam.distance).clamp(0.5, 60.0),
            focal_length_mm: base_cam.focal_length_mm,
            easing,
        });
        self.set_camera_keyframe(CameraKeyframe {
            time_sec: duration,
            target: base_cam.target,
            yaw: end_yaw,
            pitch: finite_or(cfg.elevation_rad, base_cam.pitch).clamp(-1.45, 1.45),
            distance: finite_or(cfg.distance, base_cam.distance).clamp(0.5, 60.0),
            focal_length_mm: base_cam.focal_length_mm,
            easing,
        });

        let mut cameras = Vec::with_capacity(frames as usize);
        for i in 0..frames {
            let t = duration * (i as f32 / frames as f32);
            if let Some(cam) = self.sample_camera(t, base_cam) {
                cameras.push(cam);
            }
        }
        cameras
    }
}

fn apply_cam_kf(base: &CameraRig, kf: &CameraKeyframe) -> CameraRig {
    let mut rig = base.clone();
    rig.mode = CameraMode::Orbit;
    rig.fly_position = None;
    rig.target = kf.target;
    rig.yaw = kf.yaw;
    rig.pitch = kf.pitch.clamp(-1.48, 1.48);
    rig.distance = kf.distance.clamp(0.35, 80.0);
    rig.set_focal_length_mm(kf.focal_length_mm);
    rig
}

/// Configuration for automatic 360-degree studio turntable animation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TurntableConfig {
    pub frame_count: u32,
    pub duration_sec: f32,
    pub revolutions: f32,
    pub distance: f32,
    pub elevation_rad: f32,
    pub ease_in_out: bool,
}

impl Default for TurntableConfig {
    fn default() -> Self {
        Self {
            frame_count: 36,
            duration_sec: 3.0,
            revolutions: 1.0,
            distance: 4.4,
            elevation_rad: 0.30,
            ease_in_out: false,
        }
    }
}

// ============================================================================
// Cross-Studio Live Bridge (Edit / Motion / Photo)
// ============================================================================

/// Destination CoCut studio for live multi-pass 3D handoff.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CrossStudioTarget {
    EditVideo,
    Motion,
    Photo,
}

impl CrossStudioTarget {
    pub const fn slug(self) -> &'static str {
        match self {
            Self::EditVideo => "edit",
            Self::Motion => "motion",
            Self::Photo => "photo",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::EditVideo => "Edit (Video)",
            Self::Motion => "Motion",
            Self::Photo => "Photo",
        }
    }

    pub fn from_slug(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "edit" | "video" | "editvideo" => Some(Self::EditVideo),
            "motion" | "vfx" => Some(Self::Motion),
            "photo" | "image" => Some(Self::Photo),
            _ => None,
        }
    }
}

/// Serializable live-bridge packet delivering RGBA Beauty, Linear Depth, and World Normal
/// buffers alongside camera metadata directly into CoCut Edit, Motion, or Photo.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrossStudioBridgePacket {
    pub target: CrossStudioTarget,
    pub scene_name: String,
    pub width: u32,
    pub height: u32,
    pub focal_length_mm: f32,
    pub fov_y_deg: f32,
    pub camera_position: [f32; 3],
    pub camera_target: [f32; 3],
    pub beauty_rgba_base64: String,
    pub depth_preview_rgba_base64: String,
    pub world_normal_rgba_base64: String,
    pub depth_min: f32,
    pub depth_max: f32,
}

/// Borrowed rendered pass buffers passed to [`CrossStudioBridgePacket::from_buffers`].
pub struct BridgePassSlices<'a> {
    pub width: u32,
    pub height: u32,
    pub beauty_rgba: &'a [u8],
    pub depth_rgba: &'a [u8],
    pub normal_rgba: &'a [u8],
}

impl CrossStudioBridgePacket {
    /// Encode rendered Beauty, Depth, and Normal passes into a ready-to-dispatch bridge packet.
    pub fn from_buffers(
        target: CrossStudioTarget,
        scene_name: &str,
        camera: &CameraRig,
        passes: &BridgePassSlices<'_>,
    ) -> Self {
        Self {
            target,
            scene_name: scene_name.to_string(),
            width: passes.width,
            height: passes.height,
            focal_length_mm: camera.focal_length_mm,
            fov_y_deg: camera.fov_y_deg(),
            camera_position: camera.position().to_array(),
            camera_target: camera.target.to_array(),
            beauty_rgba_base64: encode_base64(passes.beauty_rgba),
            depth_preview_rgba_base64: encode_base64(passes.depth_rgba),
            world_normal_rgba_base64: encode_base64(passes.normal_rgba),
            depth_min: camera.near,
            depth_max: camera.far,
        }
    }
}
