//! Ultra-fast pure-Rust tile-based software PBR rasterizer with z-buffer, Cook-Torrance GGX,
//! Clearcoat, Subsurface tint, 4 procedural Studio HDRI skyboxes, Key/Fill/Rim/Spot/Area lights,
//! Volumetric Depth Fog, Depth-of-Field bokeh, ACES Filmic tone mapping, and low-spec adaptive
//! interactive preview stride.

use std::f32::consts::PI;
use std::sync::OnceLock;
use std::time::Instant;

use rayon::prelude::{IntoParallelIterator, ParallelIterator};
use serde::{Deserialize, Serialize};

use crate::animation::CameraRig;
use crate::io_3d::GlbMaterialInfo;
use crate::math::{EPSILON, Mat4, Transform3D, Vec3, Vec4, aces_filmic, clamp01, finite_or, lerp, linear_to_srgb, smoothstep};
use crate::mesh::PolyMesh;

const TILE_SIZE: usize = 32;
const SRGB_LUT_LEN: usize = 4096;

/// L1-resident `[u8; 4096]` linear-to-sRGB lookup table eliminating per-pixel `powf`.
fn srgb_lut() -> &'static [u8; SRGB_LUT_LEN] {
    static LUT: OnceLock<[u8; SRGB_LUT_LEN]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0u8; SRGB_LUT_LEN];
        let max_idx = (SRGB_LUT_LEN - 1) as f32;
        for (i, slot) in table.iter_mut().enumerate() {
            let lin = i as f32 / max_idx;
            *slot = (linear_to_srgb(lin) * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        table
    })
}

#[inline]
fn linear_to_srgb_u8_fast(lut: &[u8; SRGB_LUT_LEN], c: f32) -> u8 {
    let idx = (clamp01(c) * (SRGB_LUT_LEN - 1) as f32).round() as usize;
    lut[idx.min(SRGB_LUT_LEN - 1)]
}

#[inline]
fn hdr_to_rgba8_fast(lut: &[u8; SRGB_LUT_LEN], hdr: Vec3, alpha: f32) -> [u8; 4] {
    let mapped = aces_filmic(hdr);
    [
        linear_to_srgb_u8_fast(lut, mapped.x),
        linear_to_srgb_u8_fast(lut, mapped.y),
        linear_to_srgb_u8_fast(lut, mapped.z),
        (clamp01(alpha) * 255.0).round() as u8,
    ]
}

/// Physically based material supporting metallic-roughness, emissive, clearcoat, and subsurface tint.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PbrMaterial {
    pub name: String,
    pub albedo: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub emissive: [f32; 3],
    pub emissive_strength: f32,
    pub clearcoat: f32,
    pub clearcoat_roughness: f32,
    pub subsurface_tint: [f32; 3],
    pub subsurface_strength: f32,
    pub opacity: f32,
}

impl Default for PbrMaterial {
    fn default() -> Self {
        Self::studio_clay()
    }
}

impl PbrMaterial {
    pub fn studio_clay() -> Self {
        Self {
            name: "Studio Clay".to_string(),
            albedo: [0.76, 0.70, 0.64],
            metallic: 0.04,
            roughness: 0.48,
            emissive: [0.0, 0.0, 0.0],
            emissive_strength: 0.0,
            clearcoat: 0.12,
            clearcoat_roughness: 0.22,
            subsurface_tint: [0.85, 0.42, 0.30],
            subsurface_strength: 0.18,
            opacity: 1.0,
        }
    }

    pub fn brushed_gold() -> Self {
        Self {
            name: "Brushed Gold".to_string(),
            albedo: [0.95, 0.76, 0.36],
            metallic: 0.96,
            roughness: 0.24,
            emissive: [0.0, 0.0, 0.0],
            emissive_strength: 0.0,
            clearcoat: 0.25,
            clearcoat_roughness: 0.12,
            subsurface_tint: [0.0, 0.0, 0.0],
            subsurface_strength: 0.0,
            opacity: 1.0,
        }
    }

    pub fn anodized_cobalt() -> Self {
        Self {
            name: "Anodized Cobalt".to_string(),
            albedo: [0.22, 0.44, 0.78],
            metallic: 0.85,
            roughness: 0.30,
            emissive: [0.0, 0.0, 0.0],
            emissive_strength: 0.0,
            clearcoat: 0.55,
            clearcoat_roughness: 0.10,
            subsurface_tint: [0.0, 0.0, 0.0],
            subsurface_strength: 0.0,
            opacity: 1.0,
        }
    }

    pub fn subsurface_jade() -> Self {
        Self {
            name: "Subsurface Jade".to_string(),
            albedo: [0.24, 0.62, 0.50],
            metallic: 0.0,
            roughness: 0.22,
            emissive: [0.0, 0.0, 0.0],
            emissive_strength: 0.0,
            clearcoat: 0.65,
            clearcoat_roughness: 0.08,
            subsurface_tint: [0.32, 0.92, 0.64],
            subsurface_strength: 0.55,
            opacity: 1.0,
        }
    }

    pub fn matte_obsidian() -> Self {
        Self {
            name: "Matte Obsidian".to_string(),
            albedo: [0.12, 0.13, 0.16],
            metallic: 0.15,
            roughness: 0.62,
            emissive: [0.0, 0.0, 0.0],
            emissive_strength: 0.0,
            clearcoat: 0.20,
            clearcoat_roughness: 0.18,
            subsurface_tint: [0.0, 0.0, 0.0],
            subsurface_strength: 0.0,
            opacity: 1.0,
        }
    }

    pub fn neon_emissive() -> Self {
        Self {
            name: "Emissive Accent".to_string(),
            albedo: [0.15, 0.22, 0.30],
            metallic: 0.10,
            roughness: 0.35,
            emissive: [0.35, 0.72, 1.0],
            emissive_strength: 1.6,
            clearcoat: 0.40,
            clearcoat_roughness: 0.12,
            subsurface_tint: [0.0, 0.0, 0.0],
            subsurface_strength: 0.0,
            opacity: 1.0,
        }
    }

    pub fn to_glb_info(&self) -> GlbMaterialInfo {
        GlbMaterialInfo {
            name: self.name.clone(),
            albedo: self.albedo,
            metallic: self.metallic,
            roughness: self.roughness,
            emissive: [
                self.emissive[0] * self.emissive_strength,
                self.emissive[1] * self.emissive_strength,
                self.emissive[2] * self.emissive_strength,
            ],
        }
    }

    pub fn from_glb_info(info: &GlbMaterialInfo) -> Self {
        Self {
            name: info.name.clone(),
            albedo: info.albedo,
            metallic: info.metallic,
            roughness: info.roughness,
            emissive: info.emissive,
            emissive_strength: if info.emissive.iter().any(|&v| v > 0.001) { 1.0 } else { 0.0 },
            ..Self::studio_clay()
        }
    }
}

/// Studio light roles and emitter geometries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum LightKind {
    Key,
    Fill,
    Rim,
    Spot,
    Area,
}

/// Single light source in the studio lighting rig.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SceneLight {
    pub name: String,
    pub kind: LightKind,
    pub position: Vec3,
    pub target: Vec3,
    pub color: [f32; 3],
    pub intensity: f32,
    pub spot_cone_deg: f32,
    pub area_size: f32,
    pub enabled: bool,
}

/// Procedural studio HDRI skybox environment presets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum StudioSkybox {
    #[default]
    StudioSoftbox,
    SunsetDrama,
    NeonNoir,
    Overcast,
}

impl StudioSkybox {
    pub const ALL: [Self; 4] = [Self::StudioSoftbox, Self::SunsetDrama, Self::NeonNoir, Self::Overcast];

    pub const fn label(self) -> &'static str {
        match self {
            Self::StudioSoftbox => "Studio Softbox",
            Self::SunsetDrama => "Sunset Drama",
            Self::NeonNoir => "Neon Noir",
            Self::Overcast => "Overcast",
        }
    }

    pub fn from_slug(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "studiosoftbox" | "studio_softbox" | "softbox" | "studio" => Some(Self::StudioSoftbox),
            "sunsetdrama" | "sunset_drama" | "sunset" => Some(Self::SunsetDrama),
            "neonnoir" | "neon_noir" | "noir" => Some(Self::NeonNoir),
            "overcast" => Some(Self::Overcast),
            _ => None,
        }
    }

    /// Evaluate procedural HDRI environment radiance along a unit direction vector.
    #[inline]
    pub fn sample(self, dir: Vec3, is_background: bool) -> Vec3 {
        let d = dir.normalized_or(Vec3::Y);
        let up = clamp01(d.y * 0.5 + 0.5);
        match self {
            Self::StudioSoftbox => {
                if is_background {
                    let top = Vec3::new(0.055, 0.062, 0.078);
                    let mid = Vec3::new(0.032, 0.036, 0.044);
                    let bot = Vec3::new(0.018, 0.020, 0.024);
                    if d.y >= 0.0 { mid.lerp(top, d.y.sqrt()) } else { mid.lerp(bot, (-d.y).sqrt()) }
                } else {
                    let base = Vec3::new(0.14, 0.16, 0.20).lerp(Vec3::new(0.32, 0.36, 0.42), up);
                    // Overhead + warm-key + cool-rim softboxes for crisp studio reflections.
                    let overhead = smoothstep(0.68, 0.94, d.y) * 1.45;
                    let key_box = smoothstep(0.72, 0.92, d.dot(Vec3::new(0.62, 0.54, 0.57))) * 1.85;
                    let rim_box = smoothstep(0.75, 0.95, d.dot(Vec3::new(-0.74, 0.32, -0.59))) * 1.35;
                    base.add(Vec3::splat(overhead))
                        .add(Vec3::new(1.0, 0.94, 0.86).scale(key_box))
                        .add(Vec3::new(0.74, 0.88, 1.0).scale(rim_box))
                }
            }
            Self::SunsetDrama => {
                let horizon = Vec3::new(1.15, 0.42, 0.16);
                let zenith = Vec3::new(0.08, 0.09, 0.24);
                let ground = Vec3::new(0.05, 0.03, 0.04);
                let band = (-d.y.abs() * 4.5).exp();
                let sun = smoothstep(0.86, 0.995, d.dot(Vec3::new(0.75, 0.22, -0.62))) * 3.5;
                let sky = if d.y >= 0.0 {
                    horizon.lerp(zenith, d.y.powf(0.55))
                } else {
                    horizon.scale(0.45).lerp(ground, (-d.y).sqrt())
                };
                let scale = if is_background { 0.42 } else { 0.85 };
                sky.add(horizon.scale(band * 0.45)).add(Vec3::new(1.0, 0.72, 0.40).scale(sun)).scale(scale)
            }
            Self::NeonNoir => {
                let dark = Vec3::new(0.015, 0.018, 0.028);
                let cyan = Vec3::new(0.08, 0.82, 0.95);
                let magenta = Vec3::new(0.92, 0.16, 0.56);
                let left_strip = smoothstep(0.60, 0.92, d.dot(Vec3::new(-0.85, 0.25, 0.46)));
                let right_strip = smoothstep(0.60, 0.92, d.dot(Vec3::new(0.85, 0.30, -0.42)));
                let mult = if is_background { 0.28 } else { 1.35 };
                dark.add(cyan.scale(left_strip * mult)).add(magenta.scale(right_strip * mult))
            }
            Self::Overcast => {
                let low = Vec3::new(0.18, 0.20, 0.23);
                let high = Vec3::new(0.62, 0.66, 0.72);
                let mult = if is_background { 0.35 } else { 0.95 };
                low.lerp(high, up).scale(mult)
            }
        }
    }
}

/// Volumetric exponential depth + height fog with forward light scattering.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VolumetricFog {
    pub enabled: bool,
    pub density: f32,
    pub height_falloff: f32,
    pub color: [f32; 3],
    pub scattering: f32,
}

impl Default for VolumetricFog {
    fn default() -> Self {
        Self {
            enabled: true,
            density: 0.045,
            height_falloff: 0.25,
            color: [0.06, 0.08, 0.12],
            scattering: 0.45,
        }
    }
}

/// Depth-of-field bokeh post-process parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DepthOfField {
    pub enabled: bool,
    pub focus_distance: f32,
    pub aperture: f32,
    pub max_blur_radius: u32,
}

impl Default for DepthOfField {
    fn default() -> Self {
        Self {
            enabled: false,
            focus_distance: 4.4,
            aperture: 0.25,
            max_blur_radius: 3,
        }
    }
}

/// Complete studio lighting rig (skybox, lights, fog, DoF, exposure).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LightingRig {
    pub skybox: StudioSkybox,
    pub lights: Vec<SceneLight>,
    pub fog: VolumetricFog,
    pub dof: DepthOfField,
    pub exposure: f32,
    pub ambient_strength: f32,
}

impl Default for LightingRig {
    fn default() -> Self {
        Self::dramatic_three_point()
    }
}

impl LightingRig {
    /// Classic cinematic 3-point Key + Fill + Rim studio setup with subtle volumetric haze.
    pub fn dramatic_three_point() -> Self {
        Self {
            skybox: StudioSkybox::StudioSoftbox,
            lights: vec![
                SceneLight {
                    name: "Key Softbox".to_string(),
                    kind: LightKind::Key,
                    position: Vec3::new(3.6, 4.2, 3.2),
                    target: Vec3::ZERO,
                    color: [1.0, 0.94, 0.86],
                    intensity: 4.2,
                    spot_cone_deg: 55.0,
                    area_size: 1.5,
                    enabled: true,
                },
                SceneLight {
                    name: "Cool Fill".to_string(),
                    kind: LightKind::Fill,
                    position: Vec3::new(-4.0, 2.2, 2.8),
                    target: Vec3::ZERO,
                    color: [0.68, 0.82, 1.0],
                    intensity: 1.55,
                    spot_cone_deg: 70.0,
                    area_size: 2.2,
                    enabled: true,
                },
                SceneLight {
                    name: "Dramatic Rim".to_string(),
                    kind: LightKind::Rim,
                    position: Vec3::new(-2.4, 3.4, -3.8),
                    target: Vec3::ZERO,
                    color: [0.78, 0.90, 1.0],
                    intensity: 3.6,
                    spot_cone_deg: 48.0,
                    area_size: 1.0,
                    enabled: true,
                },
            ],
            fog: VolumetricFog::default(),
            dof: DepthOfField::default(),
            exposure: 1.05,
            ambient_strength: 0.42,
        }
    }
}

/// Interactive preview quality and low-spec stride settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderQuality {
    /// Pixel stride (`1` = full crisp, `2` = half-res interactive, `4` = ultra-low-spec).
    pub stride: u32,
    pub low_spec: bool,
    pub backface_culling: bool,
}

impl Default for RenderQuality {
    fn default() -> Self {
        Self { stride: 1, low_spec: false, backface_culling: true }
    }
}

impl RenderQuality {
    pub fn interactive(low_spec: bool) -> Self {
        Self { stride: if low_spec { 3 } else { 2 }, low_spec, backface_culling: true }
    }

    pub fn effective_stride(self) -> u32 {
        let base = self.stride.clamp(1, 4);
        if self.low_spec { base.max(2) } else { base }
    }
}

/// Lightweight borrowed renderable item submitted to the tile rasterizer.
pub struct RenderItem<'a> {
    pub mesh: &'a PolyMesh,
    pub transform: Transform3D,
    pub material: &'a PbrMaterial,
}

/// Multi-pass output buffers from [`render_scene_passes`].
#[derive(Clone, Debug)]
pub struct RenderPasses {
    pub width: u32,
    pub height: u32,
    pub beauty_rgba: Vec<u8>,
    pub linear_depth: Vec<f32>,
    pub world_normal: Vec<[f32; 3]>,
    pub render_ms: f64,
    pub triangles_drawn: usize,
    pub effective_stride: u32,
}

impl RenderPasses {
    /// Empty safe output for degenerate `0x0` requests.
    pub fn empty() -> Self {
        Self {
            width: 0,
            height: 0,
            beauty_rgba: Vec::new(),
            linear_depth: Vec::new(),
            world_normal: Vec::new(),
            render_ms: 0.0,
            triangles_drawn: 0,
            effective_stride: 1,
        }
    }

    /// Encode the linear depth pass as a smooth high-contrast RGBA8 visualization buffer.
    pub fn depth_preview_rgba(&self, near: f32, far: f32) -> Vec<u8> {
        let n = finite_or(near, 0.05).max(0.001);
        let span = (finite_or(far, 20.0).min(24.0) - n).max(0.1);
        let mut out = Vec::with_capacity(self.linear_depth.len() * 4);
        for &d in &self.linear_depth {
            let v = if !d.is_finite() {
                0u8
            } else {
                let norm = 1.0 - clamp01((d - n) / span);
                (norm.powf(0.75) * 255.0).round() as u8
            };
            out.extend_from_slice(&[v, v, v, 255]);
        }
        out
    }

    /// Encode the world-space normal pass into standard `[0..255]` RGB normal-map visualization.
    pub fn normal_preview_rgba(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.world_normal.len() * 4);
        for &n in &self.world_normal {
            if n[0] == 0.0 && n[1] == 0.0 && n[2] == 0.0 {
                out.extend_from_slice(&[18, 20, 24, 255]);
            } else {
                let r = (clamp01(n[0] * 0.5 + 0.5) * 255.0).round() as u8;
                let g = (clamp01(n[1] * 0.5 + 0.5) * 255.0).round() as u8;
                let b = (clamp01(n[2] * 0.5 + 0.5) * 255.0).round() as u8;
                out.extend_from_slice(&[r, g, b, 255]);
            }
        }
        out
    }
}

#[derive(Clone, Copy)]
struct PrecomputedLight {
    kind: LightKind,
    position: Vec3,
    direction: Vec3, // unit direction FROM light toward target (for spot/directional)
    color_energy: Vec3,
    cos_outer: f32,
    cos_inner: f32,
    area_size_sq: f32,
}

#[derive(Clone, Copy)]
struct PrecomputedMaterial {
    albedo: Vec3,
    metallic: f32,
    roughness: f32,
    alpha_sq: f32,
    f0: Vec3,
    emissive: Vec3,
    clearcoat: f32,
    cc_alpha_sq: f32,
    subsurface_tint: Vec3,
    subsurface_strength: f32,
}

#[derive(Clone, Copy)]
struct ClipVert {
    clip: Vec4,
    world: Vec3,
    normal: Vec3,
}

#[derive(Clone, Copy)]
struct ScreenTriangle {
    sx: [f32; 3],
    sy: [f32; 3],
    inv_w: [f32; 3],
    view_z: [f32; 3],
    world: [Vec3; 3],
    normal: [Vec3; 3],
    inv_area: f32,
    min_x: usize,
    max_x: usize,
    min_y: usize,
    max_y: usize,
    mat_idx: usize,
}

struct FrameLightingCache {
    skybox: StudioSkybox,
    lights: Vec<PrecomputedLight>,
    fog: VolumetricFog,
    exposure: f32,
    ambient_strength: f32,
    eye: Vec3,
    cam_fwd: Vec3,
    cam_right: Vec3,
    cam_up: Vec3,
    half_w: f32,
    half_h: f32,
}

/// Render all visible scene items into Beauty RGBA, Linear Depth, and World Normal passes.
pub fn render_scene_passes(
    items: &[RenderItem<'_>],
    camera: &CameraRig,
    lighting: &LightingRig,
    width: u32,
    height: u32,
    quality: RenderQuality,
) -> RenderPasses {
    let start = Instant::now();
    if width == 0 || height == 0 {
        return RenderPasses::empty();
    }

    let stride = quality.effective_stride();
    let rw = (width / stride).max(1) as usize;
    let rh = (height / stride).max(1) as usize;
    let aspect = width as f32 / height as f32;

    let vp = camera.view_projection(aspect);
    let view = camera.view_matrix();
    let materials: Vec<PrecomputedMaterial> = items.iter().map(|it| precompute_material(it.material)).collect();
    let rvp = RasterViewport { rw, rh, fw: rw as f32, fh: rh as f32, backface_culling: quality.backface_culling };
    let triangles = prepare_screen_triangles(items, &vp, &view, rvp);
    let triangles_drawn = triangles.len();

    let tiles_x = rw.div_ceil(TILE_SIZE);
    let tiles_y = rh.div_ceil(TILE_SIZE);
    let tile_bins = bin_triangles_into_tiles(&triangles, tiles_x, tiles_y);
    let light_cache = build_lighting_cache(camera, lighting, aspect);
    let lut = srgb_lut();
    let scene_ctx = TileSceneCtx { rw, rh, tris: &triangles, materials: &materials, lights: &light_cache, lut };

    let tile_outputs: Vec<TileBuffer> = (0..(tiles_x * tiles_y))
        .into_par_iter()
        .map(|tile_idx| {
            let tx = tile_idx % tiles_x;
            let ty = tile_idx / tiles_x;
            rasterize_tile(tx, ty, &tile_bins[tile_idx], &scene_ctx)
        })
        .collect();

    let pixel_count = rw * rh;
    let mut low_rgba = vec![0u8; pixel_count * 4];
    let mut low_depth = vec![f32::INFINITY; pixel_count];
    let mut low_norm = vec![[0.0f32; 3]; pixel_count];

    for tile in tile_outputs {
        for ly in 0..tile.h {
            let gy = tile.y0 + ly;
            let row_off = gy * rw + tile.x0;
            let src_off = ly * tile.w;
            let dst_rgba = &mut low_rgba[row_off * 4..(row_off + tile.w) * 4];
            dst_rgba.copy_from_slice(&tile.rgba[src_off * 4..(src_off + tile.w) * 4]);
            low_depth[row_off..row_off + tile.w].copy_from_slice(&tile.depth[src_off..src_off + tile.w]);
            low_norm[row_off..row_off + tile.w].copy_from_slice(&tile.normal[src_off..src_off + tile.w]);
        }
    }

    if lighting.dof.enabled && !quality.low_spec && lighting.dof.aperture > 0.02 && rw >= 8 && rh >= 8 {
        low_rgba = apply_depth_of_field(&low_rgba, &low_depth, rw, rh, &lighting.dof);
    }

    let (beauty_rgba, linear_depth, world_normal) = if rw == width as usize && rh == height as usize {
        (low_rgba, low_depth, low_norm)
    } else {
        upscale_passes(&low_rgba, &low_depth, &low_norm, rw, rh, width as usize, height as usize)
    };

    RenderPasses {
        width,
        height,
        beauty_rgba,
        linear_depth,
        world_normal,
        render_ms: start.elapsed().as_secs_f64() * 1000.0,
        triangles_drawn,
        effective_stride: stride,
    }
}

fn precompute_material(m: &PbrMaterial) -> PrecomputedMaterial {
    let albedo = Vec3::new(clamp01(m.albedo[0]), clamp01(m.albedo[1]), clamp01(m.albedo[2]));
    let metallic = clamp01(m.metallic);
    let roughness = clamp01(m.roughness).clamp(0.05, 1.0);
    let alpha = roughness * roughness;
    let f0 = Vec3::splat(0.04).lerp(albedo, metallic);
    let emissive = Vec3::new(
        finite_or(m.emissive[0], 0.0).max(0.0),
        finite_or(m.emissive[1], 0.0).max(0.0),
        finite_or(m.emissive[2], 0.0).max(0.0),
    )
    .scale(finite_or(m.emissive_strength, 0.0).max(0.0));
    let cc_rough = clamp01(m.clearcoat_roughness).clamp(0.05, 1.0);
    let cc_alpha = cc_rough * cc_rough;
    PrecomputedMaterial {
        albedo,
        metallic,
        roughness,
        alpha_sq: (alpha * alpha).max(1e-5),
        f0,
        emissive,
        clearcoat: clamp01(m.clearcoat),
        cc_alpha_sq: (cc_alpha * cc_alpha).max(1e-5),
        subsurface_tint: Vec3::new(
            clamp01(m.subsurface_tint[0]),
            clamp01(m.subsurface_tint[1]),
            clamp01(m.subsurface_tint[2]),
        ),
        subsurface_strength: clamp01(m.subsurface_strength),
    }
}

fn build_lighting_cache(camera: &CameraRig, lighting: &LightingRig, aspect: f32) -> FrameLightingCache {
    let mut lights = Vec::with_capacity(lighting.lights.len());
    for l in &lighting.lights {
        if !l.enabled || l.intensity <= 0.001 {
            continue;
        }
        let cone_rad = finite_or(l.spot_cone_deg, 50.0).clamp(5.0, 170.0).to_radians() * 0.5;
        let area = finite_or(l.area_size, 1.0).clamp(0.1, 10.0);
        lights.push(PrecomputedLight {
            kind: l.kind,
            position: l.position.sanitize(),
            direction: l.target.sub(l.position).normalized_or(Vec3::new(0.0, -1.0, 0.0)),
            color_energy: Vec3::new(
                finite_or(l.color[0], 1.0).max(0.0),
                finite_or(l.color[1], 1.0).max(0.0),
                finite_or(l.color[2], 1.0).max(0.0),
            )
            .scale(finite_or(l.intensity, 1.0).max(0.0)),
            cos_outer: cone_rad.cos(),
            cos_inner: (cone_rad * 0.72).cos(),
            area_size_sq: area * area,
        });
    }
    let (cam_fwd, cam_right, cam_up) = camera.basis();
    let half_h = (0.5 * camera.fov_y_rad()).tan();
    let half_w = half_h * finite_or(aspect, 1.0).max(0.01);
    FrameLightingCache {
        skybox: lighting.skybox,
        lights,
        fog: lighting.fog.clone(),
        exposure: finite_or(lighting.exposure, 1.0).clamp(0.1, 8.0),
        ambient_strength: finite_or(lighting.ambient_strength, 0.4).clamp(0.0, 3.0),
        eye: camera.position(),
        cam_fwd,
        cam_right,
        cam_up,
        half_w,
        half_h,
    }
}

#[derive(Clone, Copy)]
struct RasterViewport {
    rw: usize,
    rh: usize,
    fw: f32,
    fh: f32,
    backface_culling: bool,
}

struct TileSceneCtx<'a> {
    rw: usize,
    rh: usize,
    tris: &'a [ScreenTriangle],
    materials: &'a [PrecomputedMaterial],
    lights: &'a FrameLightingCache,
    lut: &'a [u8; SRGB_LUT_LEN],
}

fn prepare_screen_triangles(
    items: &[RenderItem<'_>],
    vp: &Mat4,
    view: &Mat4,
    rvp: RasterViewport,
) -> Vec<ScreenTriangle> {
    let est: usize = items.iter().map(|it| it.mesh.triangle_count()).sum();
    let mut out = Vec::with_capacity(est);

    for (mat_idx, item) in items.iter().enumerate() {
        let model = item.transform.to_matrix();
        let mvp = vp.mul_mat(&model);
        let mv = view.mul_mat(&model);

        let verts: Vec<(ClipVert, f32)> = item
            .mesh
            .vertices
            .iter()
            .map(|v| {
                let world = model.transform_point(v.position);
                let normal = item.transform.transform_normal(v.normal);
                let clip = mvp.mul_vec4(Vec4::from_vec3(v.position, 1.0));
                let vz = -mv.transform_point(v.position).z;
                (ClipVert { clip, world, normal }, vz)
            })
            .collect();

        for face in &item.mesh.faces {
            if face.len() < 3 {
                continue;
            }
            let Some(&(a, za)) = verts.get(face[0] as usize) else { continue };
            for i in 1..(face.len() - 1) {
                let (Some(&(b, zb)), Some(&(c, zc))) = (verts.get(face[i] as usize), verts.get(face[i + 1] as usize))
                else {
                    continue;
                };
                emit_clipped_triangle([a, b, c], [za, zb, zc], mat_idx, rvp, &mut out);
            }
        }
    }
    out
}

fn emit_clipped_triangle(
    tri: [ClipVert; 3],
    vz: [f32; 3],
    mat_idx: usize,
    rvp: RasterViewport,
    out: &mut Vec<ScreenTriangle>,
) {
    const W_NEAR: f32 = 0.05;
    let inside = [tri[0].clip.w >= W_NEAR, tri[1].clip.w >= W_NEAR, tri[2].clip.w >= W_NEAR];
    let in_count = usize::from(inside[0]) + usize::from(inside[1]) + usize::from(inside[2]);
    if in_count == 0 {
        return;
    }

    if in_count == 3 {
        if let Some(st) = build_screen_triangle(tri, vz, mat_idx, rvp) {
            out.push(st);
        }
        return;
    }

    // Clip polygon against `clip.w >= W_NEAR` using a tiny stack array (max 4 vertices).
    let mut poly_v = [tri[0]; 4];
    let mut poly_z = [0.0f32; 4];
    let mut poly_len = 0usize;

    for i in 0..3 {
        let j = (i + 1) % 3;
        let a_in = inside[i];
        let b_in = inside[j];
        if a_in && poly_len < 4 {
            poly_v[poly_len] = tri[i];
            poly_z[poly_len] = vz[i];
            poly_len += 1;
        }
        if a_in != b_in && poly_len < 4 {
            let denom = tri[j].clip.w - tri[i].clip.w;
            let t = if denom.abs() > EPSILON { ((W_NEAR - tri[i].clip.w) / denom).clamp(0.0, 1.0) } else { 0.0 };
            poly_v[poly_len] = lerp_clip_vert(tri[i], tri[j], t);
            poly_z[poly_len] = lerp(vz[i], vz[j], t);
            poly_len += 1;
        }
    }

    for k in 1..poly_len.saturating_sub(1) {
        if let Some(st) = build_screen_triangle(
            [poly_v[0], poly_v[k], poly_v[k + 1]],
            [poly_z[0], poly_z[k], poly_z[k + 1]],
            mat_idx,
            rvp,
        ) {
            out.push(st);
        }
    }
}

fn lerp_clip_vert(a: ClipVert, b: ClipVert, t: f32) -> ClipVert {
    ClipVert {
        clip: Vec4::new(
            lerp(a.clip.x, b.clip.x, t),
            lerp(a.clip.y, b.clip.y, t),
            lerp(a.clip.z, b.clip.z, t),
            lerp(a.clip.w, b.clip.w, t),
        ),
        world: a.world.lerp(b.world, t),
        normal: a.normal.lerp(b.normal, t).normalized_or(Vec3::Y),
    }
}

fn build_screen_triangle(
    tri: [ClipVert; 3],
    vz: [f32; 3],
    mat_idx: usize,
    rvp: RasterViewport,
) -> Option<ScreenTriangle> {
    let mut sx = [0.0f32; 3];
    let mut sy = [0.0f32; 3];
    let mut inv_w = [0.0f32; 3];

    for i in 0..3 {
        let iw = 1.0 / tri[i].clip.w;
        if !iw.is_finite() {
            return None;
        }
        let ndc_x = tri[i].clip.x * iw;
        let ndc_y = tri[i].clip.y * iw;
        sx[i] = (ndc_x * 0.5 + 0.5) * rvp.fw;
        sy[i] = (0.5 - ndc_y * 0.5) * rvp.fh;
        inv_w[i] = iw;
    }

    let area = edge_fn(sx[0], sy[0], sx[1], sy[1], sx[2], sy[2]);
    if !area.is_finite() || area.abs() < 1e-4 {
        return None;
    }
    if rvp.backface_culling && area < 0.0 {
        return None;
    }

    let min_xf = sx[0].min(sx[1]).min(sx[2]);
    let max_xf = sx[0].max(sx[1]).max(sx[2]);
    let min_yf = sy[0].min(sy[1]).min(sy[2]);
    let max_yf = sy[0].max(sy[1]).max(sy[2]);
    if max_xf < 0.0 || max_yf < 0.0 || min_xf >= rvp.fw || min_yf >= rvp.fh {
        return None;
    }

    let min_x = (min_xf.floor().max(0.0) as usize).min(rvp.rw - 1);
    let max_x = (max_xf.ceil().max(0.0) as usize).min(rvp.rw - 1);
    let min_y = (min_yf.floor().max(0.0) as usize).min(rvp.rh - 1);
    let max_y = (max_yf.ceil().max(0.0) as usize).min(rvp.rh - 1);

    let (sx, sy, inv_w, view_z, world, normal, inv_area) = if area < 0.0 {
        (
            [sx[0], sx[2], sx[1]],
            [sy[0], sy[2], sy[1]],
            [inv_w[0], inv_w[2], inv_w[1]],
            [vz[0], vz[2], vz[1]],
            [tri[0].world, tri[2].world, tri[1].world],
            [tri[0].normal.neg(), tri[2].normal.neg(), tri[1].normal.neg()],
            -1.0 / area,
        )
    } else {
        (
            sx,
            sy,
            inv_w,
            vz,
            [tri[0].world, tri[1].world, tri[2].world],
            [tri[0].normal, tri[1].normal, tri[2].normal],
            1.0 / area,
        )
    };

    Some(ScreenTriangle {
        sx,
        sy,
        inv_w,
        view_z,
        world,
        normal,
        inv_area,
        min_x,
        max_x,
        min_y,
        max_y,
        mat_idx,
    })
}

#[inline]
fn edge_fn(ax: f32, ay: f32, bx: f32, by: f32, px: f32, py: f32) -> f32 {
    (px - ax) * (by - ay) - (py - ay) * (bx - ax)
}

fn bin_triangles_into_tiles(tris: &[ScreenTriangle], tiles_x: usize, tiles_y: usize) -> Vec<Vec<u32>> {
    let mut bins = vec![Vec::new(); tiles_x * tiles_y];
    for (ti, tri) in tris.iter().enumerate() {
        let tx0 = tri.min_x / TILE_SIZE;
        let tx1 = (tri.max_x / TILE_SIZE).min(tiles_x.saturating_sub(1));
        let ty0 = tri.min_y / TILE_SIZE;
        let ty1 = (tri.max_y / TILE_SIZE).min(tiles_y.saturating_sub(1));
        for ty in ty0..=ty1 {
            let row = ty * tiles_x;
            for tx in tx0..=tx1 {
                bins[row + tx].push(ti as u32);
            }
        }
    }
    bins
}

struct TileBuffer {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    rgba: Vec<u8>,
    depth: Vec<f32>,
    normal: Vec<[f32; 3]>,
}

fn rasterize_tile(tx: usize, ty: usize, bin: &[u32], ctx: &TileSceneCtx<'_>) -> TileBuffer {
    let x0 = tx * TILE_SIZE;
    let y0 = ty * TILE_SIZE;
    let x1 = (x0 + TILE_SIZE).min(ctx.rw);
    let y1 = (y0 + TILE_SIZE).min(ctx.rh);
    let tw = x1 - x0;
    let th = y1 - y0;
    let count = tw * th;

    let mut rgba = vec![0u8; count * 4];
    let mut depth = vec![f32::INFINITY; count];
    let mut normal = vec![[0.0f32; 3]; count];

    let inv_w = 1.0 / ctx.rw as f32;
    let inv_h = 1.0 / ctx.rh as f32;
    let lights = ctx.lights;

    // Paint procedural HDRI skybox background across the tile first.
    for ly in 0..th {
        let gy = y0 + ly;
        let ndc_y = 1.0 - ((gy as f32 + 0.5) * inv_h) * 2.0;
        let row_dir = lights.cam_fwd.add(lights.cam_up.scale(ndc_y * lights.half_h));
        for lx in 0..tw {
            let gx = x0 + lx;
            let ndc_x = ((gx as f32 + 0.5) * inv_w) * 2.0 - 1.0;
            let dir = row_dir.add(lights.cam_right.scale(ndc_x * lights.half_w));
            let bg = lights.skybox.sample(dir, true).scale(lights.exposure);
            let px = hdr_to_rgba8_fast(ctx.lut, bg, 1.0);
            let idx = (ly * tw + lx) * 4;
            rgba[idx..idx + 4].copy_from_slice(&px);
        }
    }

    // Rasterize all triangles overlapping this tile.
    for &tri_idx in bin {
        let tri = &ctx.tris[tri_idx as usize];
        let mat = &ctx.materials[tri.mat_idx];
        let rx0 = tri.min_x.max(x0);
        let rx1 = tri.max_x.min(x1 - 1);
        let ry0 = tri.min_y.max(y0);
        let ry1 = tri.max_y.min(y1 - 1);

        for gy in ry0..=ry1 {
            let py = gy as f32 + 0.5;
            let ly = gy - y0;
            for gx in rx0..=rx1 {
                let px = gx as f32 + 0.5;
                let e0 = edge_fn(tri.sx[1], tri.sy[1], tri.sx[2], tri.sy[2], px, py);
                if e0 < 0.0 {
                    continue;
                }
                let e1 = edge_fn(tri.sx[2], tri.sy[2], tri.sx[0], tri.sy[0], px, py);
                if e1 < 0.0 {
                    continue;
                }
                let e2 = edge_fn(tri.sx[0], tri.sy[0], tri.sx[1], tri.sy[1], px, py);
                if e2 < 0.0 {
                    continue;
                }

                let b0 = e0 * tri.inv_area;
                let b1 = e1 * tri.inv_area;
                let b2 = e2 * tri.inv_area;

                let w0 = b0 * tri.inv_w[0];
                let w1 = b1 * tri.inv_w[1];
                let w2 = b2 * tri.inv_w[2];
                let w_sum = w0 + w1 + w2;
                if w_sum <= EPSILON {
                    continue;
                }
                let inv_sum = 1.0 / w_sum;
                let p0 = w0 * inv_sum;
                let p1 = w1 * inv_sum;
                let p2 = w2 * inv_sum;

                let z = p0 * tri.view_z[0] + p1 * tri.view_z[1] + p2 * tri.view_z[2];
                let local_idx = ly * tw + (gx - x0);
                if z <= 0.0 || z >= depth[local_idx] {
                    continue;
                }
                depth[local_idx] = z;

                let world_p = tri.world[0]
                    .scale(p0)
                    .add(tri.world[1].scale(p1))
                    .add(tri.world[2].scale(p2));
                let world_n = tri.normal[0]
                    .scale(p0)
                    .add(tri.normal[1].scale(p1))
                    .add(tri.normal[2].scale(p2))
                    .normalized_or(Vec3::Y);
                normal[local_idx] = world_n.to_array();

                let hdr = shade_pbr_fragment(world_p, world_n, z, mat, lights);
                let out_px = hdr_to_rgba8_fast(ctx.lut, hdr, 1.0);
                let c_idx = local_idx * 4;
                rgba[c_idx..c_idx + 4].copy_from_slice(&out_px);
            }
        }
    }

    TileBuffer { x0, y0, w: tw, h: th, rgba, depth, normal }
}

/// Evaluate Cook-Torrance GGX PBR + Clearcoat + Subsurface + Procedural IBL + Volumetric Fog.
fn shade_pbr_fragment(
    world_p: Vec3,
    normal: Vec3,
    view_depth: f32,
    mat: &PrecomputedMaterial,
    lights: &FrameLightingCache,
) -> Vec3 {
    let v = lights.eye.sub(world_p).normalized_or(Vec3::Z);
    let n = if normal.dot(v) < 0.0 { normal.neg() } else { normal };
    let n_dot_v = n.dot(v).clamp(0.001, 1.0);

    let mut direct = Vec3::ZERO;
    for light in &lights.lights {
        let to_light = light.position.sub(world_p);
        let dist_sq = to_light.length_sq().max(0.25);
        let dist = dist_sq.sqrt();
        let l = to_light.scale(1.0 / dist);

        let atten = compute_light_attenuation(light, l, dist_sq);
        if atten <= 1e-4 {
            continue;
        }
        let radiance = light.color_energy.scale(atten);

        let raw_ndl = n.dot(l);
        if raw_ndl > 0.0 {
            let n_dot_l = raw_ndl.min(1.0);
            let h = v.add(l).normalized_or(n);
            let n_dot_h = n.dot(h).clamp(0.0, 1.0);
            let h_dot_v = h.dot(v).clamp(0.0, 1.0);

            // Base Cook-Torrance GGX specular + Lambert diffuse
            let d = ggx_ndf(n_dot_h, mat.alpha_sq);
            let g = smith_geometry(n_dot_v, n_dot_l, mat.roughness);
            let f = fresnel_schlick(h_dot_v, mat.f0);
            let spec = f.scale((d * g) / (4.0 * n_dot_v * n_dot_l + 1e-4));

            let kd = Vec3::ONE.sub(f).scale(1.0 - mat.metallic);
            let diff = kd.mul(mat.albedo).scale(1.0 / PI);
            let mut lobe = diff.add(spec);

            // Optional clearcoat GGX top coat
            if mat.clearcoat > 0.001 {
                let d_cc = ggx_ndf(n_dot_h, mat.cc_alpha_sq);
                let f_cc = 0.04 + 0.96 * (1.0 - h_dot_v).powi(5);
                let cc_spec = (d_cc * f_cc * mat.clearcoat) / (4.0 * n_dot_v * n_dot_l + 0.05);
                lobe = lobe.add(Vec3::splat(cc_spec));
            }

            direct = direct.add(lobe.mul(radiance).scale(n_dot_l));
        }

        // Subsurface wrap lighting & backlit transmission tint
        if mat.subsurface_strength > 0.001 {
            let wrap = clamp01((raw_ndl + 0.45) / 1.45);
            let back = clamp01((-l.dot(v)) * 0.5 + 0.5).powi(2) * 0.35;
            let sss = mat.subsurface_tint.mul(radiance).scale((wrap * 0.35 + back) * mat.subsurface_strength);
            direct = direct.add(sss);
        }
    }

    // Procedural HDRI Image-Based Lighting (diffuse irradiance + reflection specular)
    let refl = v.neg().reflect(n);
    let env_diff = lights.skybox.sample(n, false);
    let env_spec = lights.skybox.sample(refl, false);
    let f_env = fresnel_schlick_roughness(n_dot_v, mat.f0, mat.roughness);
    let kd_env = Vec3::ONE.sub(f_env).scale(1.0 - mat.metallic);
    let ibl = kd_env
        .mul(mat.albedo)
        .mul(env_diff)
        .add(f_env.mul(env_spec).scale(1.0 - mat.roughness * 0.65))
        .scale(lights.ambient_strength);

    let mut color = direct.add(ibl).add(mat.emissive);

    // Volumetric exponential depth + height fog with forward key scattering
    if lights.fog.enabled && lights.fog.density > 1e-4 {
        let height_factor = (-world_p.y.max(-2.0) * lights.fog.height_falloff.max(0.0)).exp().clamp(0.2, 2.0);
        let fog_amount = (1.0 - (-view_depth * lights.fog.density * height_factor).exp()).clamp(0.0, 0.92);
        let mut fog_col = Vec3::from_array(lights.fog.color);
        if let Some(key) = lights.lights.first() {
            let key_dir = key.position.sub(world_p).normalized_or(Vec3::Y);
            let phase = clamp01(v.neg().dot(key_dir) * 0.5 + 0.5).powi(3);
            fog_col = fog_col.add(key.color_energy.scale(phase * lights.fog.scattering * 0.14));
        }
        color = color.lerp(fog_col, fog_amount);
    }

    color.scale(lights.exposure)
}

#[inline]
fn compute_light_attenuation(light: &PrecomputedLight, l: Vec3, dist_sq: f32) -> f32 {
    match light.kind {
        LightKind::Key | LightKind::Fill | LightKind::Rim => 14.0 / (dist_sq + 4.0),
        LightKind::Spot => {
            let cos_theta = l.neg().dot(light.direction);
            let cone = smoothstep(light.cos_outer, light.cos_inner, cos_theta);
            cone * (18.0 / (dist_sq + 3.0))
        }
        LightKind::Area => 16.0 / (dist_sq + light.area_size_sq + 2.5),
    }
}

#[inline]
fn ggx_ndf(n_dot_h: f32, alpha_sq: f32) -> f32 {
    let denom = n_dot_h * n_dot_h * (alpha_sq - 1.0) + 1.0;
    alpha_sq / (PI * denom * denom + 1e-5)
}

#[inline]
fn smith_geometry(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) * 0.125;
    let gv = n_dot_v / (n_dot_v * (1.0 - k) + k);
    let gl = n_dot_l / (n_dot_l * (1.0 - k) + k);
    gv * gl
}

#[inline]
fn fresnel_schlick(cos_theta: f32, f0: Vec3) -> Vec3 {
    let m = (1.0 - cos_theta).clamp(0.0, 1.0);
    let pow5 = m * m * m * m * m;
    f0.add(Vec3::ONE.sub(f0).scale(pow5))
}

#[inline]
fn fresnel_schlick_roughness(cos_theta: f32, f0: Vec3, roughness: f32) -> Vec3 {
    let m = (1.0 - cos_theta).clamp(0.0, 1.0);
    let pow5 = m * m * m * m * m;
    let max_r = Vec3::splat(1.0 - roughness).max(f0);
    f0.add(max_r.sub(f0).scale(pow5))
}

/// Depth-aware bokeh blur using a compact 9-tap disc kernel scaled by Circle of Confusion.
fn apply_depth_of_field(src: &[u8], depth: &[f32], w: usize, h: usize, dof: &DepthOfField) -> Vec<u8> {
    const DISC: [(f32, f32); 8] = [
        (1.0, 0.0),
        (-1.0, 0.0),
        (0.0, 1.0),
        (0.0, -1.0),
        (0.707, 0.707),
        (-0.707, 0.707),
        (0.707, -0.707),
        (-0.707, -0.707),
    ];
    let focus = finite_or(dof.focus_distance, 4.4).max(0.2);
    let aperture = finite_or(dof.aperture, 0.25).clamp(0.0, 2.0);
    let max_r = dof.max_blur_radius.clamp(1, 4) as f32;

    let mut out = vec![0u8; src.len()];
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            let d = depth[idx];
            let coc = if d.is_finite() {
                ((d - focus).abs() / focus * aperture * max_r).min(max_r)
            } else {
                max_r * 0.65 * aperture.min(1.0)
            };
            if coc < 0.35 {
                out[idx * 4..idx * 4 + 4].copy_from_slice(&src[idx * 4..idx * 4 + 4]);
                continue;
            }
            let mut r_sum = f32::from(src[idx * 4]);
            let mut g_sum = f32::from(src[idx * 4 + 1]);
            let mut b_sum = f32::from(src[idx * 4 + 2]);
            let mut weight = 1.0f32;
            for &(dx, dy) in &DISC {
                let sx = (x as f32 + dx * coc).round().clamp(0.0, (w - 1) as f32) as usize;
                let sy = (y as f32 + dy * coc).round().clamp(0.0, (h - 1) as f32) as usize;
                let s_idx = (sy * w + sx) * 4;
                r_sum += f32::from(src[s_idx]);
                g_sum += f32::from(src[s_idx + 1]);
                b_sum += f32::from(src[s_idx + 2]);
                weight += 1.0;
            }
            let inv = 1.0 / weight;
            out[idx * 4] = (r_sum * inv).round().clamp(0.0, 255.0) as u8;
            out[idx * 4 + 1] = (g_sum * inv).round().clamp(0.0, 255.0) as u8;
            out[idx * 4 + 2] = (b_sum * inv).round().clamp(0.0, 255.0) as u8;
            out[idx * 4 + 3] = 255;
        }
    }
    out
}

fn upscale_passes(
    low_rgba: &[u8],
    low_depth: &[f32],
    low_norm: &[[f32; 3]],
    rw: usize,
    rh: usize,
    tw: usize,
    th: usize,
) -> (Vec<u8>, Vec<f32>, Vec<[f32; 3]>) {
    let total = tw * th;
    let mut out_rgba = vec![0u8; total * 4];
    let mut out_depth = vec![f32::INFINITY; total];
    let mut out_norm = vec![[0.0f32; 3]; total];

    let sx_scale = rw as f32 / tw as f32;
    let sy_scale = rh as f32 / th as f32;
    for y in 0..th {
        let sy = ((y as f32 * sy_scale) as usize).min(rh - 1);
        let src_row = sy * rw;
        let dst_row = y * tw;
        for x in 0..tw {
            let sx = ((x as f32 * sx_scale) as usize).min(rw - 1);
            let si = src_row + sx;
            let di = dst_row + x;
            out_rgba[di * 4..di * 4 + 4].copy_from_slice(&low_rgba[si * 4..si * 4 + 4]);
            out_depth[di] = low_depth[si];
            out_norm[di] = low_norm[si];
        }
    }
    (out_rgba, out_depth, out_norm)
}
