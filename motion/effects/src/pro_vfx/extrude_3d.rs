//! 1. True 3D Extruded Text & Vector Logos.
//!
//! Builds a beveled 3D triangle mesh from 2D contours/glyph outlines (ear-clipping caps +
//! multi-step beveled side walls) and renders it with a fast pure-Rust CPU software-PBR
//! metallic/glass/matte shader, 3-point studio lighting, specular highlights, and depth-buffered
//! rasterization.

use effectcraft_geom::{Mat4, Vec3, vec3};
use effectcraft_raster::{Image, Px};
use serde::{Deserialize, Serialize};

use super::{clamp_stride, resize_bilinear};

/// Physically-inspired surface material presets for extruded 3D typography and logos.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum MaterialPreset {
    #[default]
    Metallic,
    BrushedChrome,
    Glass,
    MattePlastic,
    NeonEmissive,
    StudioGold,
}

/// Front/back edge bevel profile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum BevelProfile {
    Flat,
    #[default]
    Chamfer,
    Round,
    Cove,
}

/// Directional studio light source.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Light3d {
    pub direction: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
}

/// Classic 3-point studio lighting rig (Key, Fill, Rim).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StudioLightRig {
    pub key: Light3d,
    pub fill: Light3d,
    pub rim: Light3d,
    pub ambient: [f32; 3],
}

impl Default for StudioLightRig {
    fn default() -> Self {
        Self {
            key: Light3d { direction: [-0.55, -0.65, -0.52], color: [1.0, 0.97, 0.92], intensity: 1.35 },
            fill: Light3d { direction: [0.72, -0.20, -0.66], color: [0.68, 0.80, 1.0], intensity: 0.55 },
            rim: Light3d { direction: [0.15, -0.50, 0.85], color: [0.95, 0.98, 1.0], intensity: 0.90 },
            ambient: [0.09, 0.10, 0.12],
        }
    }
}

/// Configuration for 3D contour extrusion and software-PBR rasterization.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Extrude3dConfig {
    pub depth: f32,
    pub bevel_size: f32,
    pub bevel_steps: u32,
    pub bevel_profile: BevelProfile,
    pub material: MaterialPreset,
    pub base_color: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub opacity: f32,
    pub rotation_deg: [f64; 3],
    pub camera_distance: f64,
    pub fov_deg: f64,
    pub lights: StudioLightRig,
    pub preview_stride: u32,
}

impl Default for Extrude3dConfig {
    fn default() -> Self {
        Self {
            depth: 28.0,
            bevel_size: 4.5,
            bevel_steps: 3,
            bevel_profile: BevelProfile::Chamfer,
            material: MaterialPreset::Metallic,
            base_color: [0.84, 0.87, 0.92],
            metallic: 0.88,
            roughness: 0.22,
            opacity: 1.0,
            rotation_deg: [-14.0, 22.0, 0.0],
            camera_distance: 420.0,
            fov_deg: 42.0,
            lights: StudioLightRig::default(),
            preview_stride: 1,
        }
    }
}

impl Extrude3dConfig {
    /// Applies material preset defaults onto base color, metallic, roughness, and opacity.
    pub fn with_preset(preset: MaterialPreset) -> Self {
        let mut cfg = Self { material: preset, ..Self::default() };
        match preset {
            MaterialPreset::Metallic => {
                cfg.base_color = [0.82, 0.85, 0.90];
                cfg.metallic = 0.90;
                cfg.roughness = 0.24;
            }
            MaterialPreset::BrushedChrome => {
                cfg.base_color = [0.92, 0.94, 0.97];
                cfg.metallic = 0.98;
                cfg.roughness = 0.14;
            }
            MaterialPreset::Glass => {
                cfg.base_color = [0.76, 0.92, 1.0];
                cfg.metallic = 0.05;
                cfg.roughness = 0.08;
                cfg.opacity = 0.55;
            }
            MaterialPreset::MattePlastic => {
                cfg.base_color = [0.22, 0.58, 0.96];
                cfg.metallic = 0.04;
                cfg.roughness = 0.62;
            }
            MaterialPreset::NeonEmissive => {
                cfg.base_color = [0.18, 0.95, 0.88];
                cfg.metallic = 0.10;
                cfg.roughness = 0.30;
            }
            MaterialPreset::StudioGold => {
                cfg.base_color = [0.98, 0.78, 0.32];
                cfg.metallic = 0.95;
                cfg.roughness = 0.20;
            }
        }
        cfg
    }
}

/// 3D vertex with position, surface normal, and UV coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MeshVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

/// Triangle mesh produced by [`build_extruded_mesh`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ExtrudedMesh {
    pub vertices: Vec<MeshVertex>,
    pub indices: Vec<[u32; 3]>,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

impl ExtrudedMesh {
    pub fn triangle_count(&self) -> usize {
        self.indices.len()
    }
}

#[inline]
fn norm3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1e-7 { [v[0] / l, v[1] / l, v[2] / l] } else { [0.0, 0.0, -1.0] }
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn signed_area_2d(pts: &[[f64; 2]]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    sum * 0.5
}

fn sanitize_contour(raw: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(raw.len());
    for &p in raw {
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        if let Some(&prev) = pts.last() {
            if (p[0] - prev[0]).hypot(p[1] - prev[1]) < 1e-5 {
                continue;
            }
        }
        pts.push(p);
    }
    if pts.len() >= 2 {
        if let (Some(&first), Some(&last)) = (pts.first(), pts.last()) {
            if (first[0] - last[0]).hypot(first[1] - last[1]) < 1e-5 {
                pts.pop();
            }
        }
    }
    // Enforce positive signed area (consistent winding in y-down screen coordinates).
    if signed_area_2d(&pts) < 0.0 {
        pts.reverse();
    }
    pts
}

fn point_in_tri_2d(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    let c1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
    let c2 = (c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0]);
    let c3 = (a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0]);
    c1 >= -1e-9 && c2 >= -1e-9 && c3 >= -1e-9
}

/// Robust ear-clipping triangulation for a simple polygon with positive signed area.
pub fn triangulate_polygon(pts: &[[f64; 2]]) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    let mut active: Vec<usize> = (0..n).collect();
    let mut tris = Vec::with_capacity(n.saturating_sub(2));
    let mut guard = n * n + 16;

    while active.len() > 3 && guard > 0 {
        guard -= 1;
        let len = active.len();
        let mut clipped = false;
        for i in 0..len {
            let i0 = active[(i + len - 1) % len];
            let i1 = active[i];
            let i2 = active[(i + 1) % len];
            let (a, b, c) = (pts[i0], pts[i1], pts[i2]);
            let cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            if cross <= 1e-9 {
                continue;
            }
            let has_inside = active.iter().any(|&k| k != i0 && k != i1 && k != i2 && point_in_tri_2d(pts[k], a, b, c));
            if !has_inside {
                tris.push([i0, i1, i2]);
                active.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Degenerate/self-touching fallback: clip the sharpest convex-ish triple.
            tris.push([active[0], active[1], active[2]]);
            active.remove(1);
        }
    }
    if active.len() == 3 {
        tris.push([active[0], active[1], active[2]]);
    }
    tris
}

/// Compute smooth inward bevel offset points for a contour.
fn inset_contour(pts: &[[f64; 2]], inset: f64) -> Vec<[f64; 2]> {
    let n = pts.len();
    if n < 3 || inset.abs() < 1e-6 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let prev = pts[(i + n - 1) % n];
        let curr = pts[i];
        let next = pts[(i + 1) % n];
        let e0 = [curr[0] - prev[0], curr[1] - prev[1]];
        let e1 = [next[0] - curr[0], next[1] - curr[1]];
        let l0 = e0[0].hypot(e0[1]).max(1e-9);
        let l1 = e1[0].hypot(e1[1]).max(1e-9);
        // For positive signed area (CW in y-down), inward normal is (-dy, dx).
        let n0 = [-e0[1] / l0, e0[0] / l0];
        let n1 = [-e1[1] / l1, e1[0] / l1];
        let miter = [n0[0] + n1[0], n0[1] + n1[1]];
        let ml = miter[0].hypot(miter[1]);
        let (dx, dy) = if ml > 1e-5 {
            let ux = miter[0] / ml;
            let uy = miter[1] / ml;
            let denom = (ux * n0[0] + uy * n0[1]).max(0.35);
            let scale = (inset / denom).clamp(-inset * 2.2, inset * 2.2);
            (ux * scale, uy * scale)
        } else {
            (n0[0] * inset, n0[1] * inset)
        };
        out.push([curr[0] + dx, curr[1] + dy]);
    }
    out
}

/// Generate bevel ring profile `(z_offset, inset_fraction)` from front face to back face.
fn bevel_rings(cfg: &Extrude3dConfig) -> Vec<(f32, f32)> {
    let half_d = cfg.depth.max(0.5) * 0.5;
    let b = cfg.bevel_size.clamp(0.0, half_d * 0.85);
    let steps = cfg.bevel_steps.clamp(1, 8) as usize;
    if b <= 1e-4 || matches!(cfg.bevel_profile, BevelProfile::Flat) {
        return vec![(-half_d, 0.0), (half_d, 0.0)];
    }
    let mut rings = Vec::with_capacity(steps * 2 + 2);
    for s in 0..=steps {
        let t = s as f32 / steps as f32;
        let (zf, inf) = match cfg.bevel_profile {
            BevelProfile::Flat => (t, 1.0 - t),
            BevelProfile::Chamfer => (t, 1.0 - t),
            BevelProfile::Round => {
                let ang = t * std::f32::consts::FRAC_PI_2;
                (1.0 - ang.cos(), 1.0 - ang.sin())
            }
            BevelProfile::Cove => {
                let ang = t * std::f32::consts::FRAC_PI_2;
                (ang.sin(), ang.cos())
            }
        };
        rings.push((-half_d + b * zf, b * inf));
    }
    for s in 0..=steps {
        let t = s as f32 / steps as f32;
        let (zf, inf) = match cfg.bevel_profile {
            BevelProfile::Flat => (t, t),
            BevelProfile::Chamfer => (t, t),
            BevelProfile::Round => {
                let ang = t * std::f32::consts::FRAC_PI_2;
                (ang.sin(), 1.0 - ang.cos())
            }
            BevelProfile::Cove => {
                let ang = t * std::f32::consts::FRAC_PI_2;
                (1.0 - ang.cos(), ang.sin())
            }
        };
        rings.push((half_d - b + b * zf, b * inf));
    }
    rings
}

fn push_tri(mesh: &mut ExtrudedMesh, a: [f32; 3], b: [f32; 3], c: [f32; 3], normal: [f32; 3]) {
    let base = mesh.vertices.len() as u32;
    let n = norm3(normal);
    mesh.vertices.push(MeshVertex { pos: a, normal: n, uv: [a[0] * 0.01, a[1] * 0.01] });
    mesh.vertices.push(MeshVertex { pos: b, normal: n, uv: [b[0] * 0.01, b[1] * 0.01] });
    mesh.vertices.push(MeshVertex { pos: c, normal: n, uv: [c[0] * 0.01, c[1] * 0.01] });
    mesh.indices.push([base, base + 1, base + 2]);
}

/// Build a beveled 3D triangle mesh from one or more 2D closed contours.
pub fn build_extruded_mesh(contours: &[Vec<[f64; 2]>], cfg: &Extrude3dConfig) -> ExtrudedMesh {
    let mut mesh = ExtrudedMesh { bounds_min: [f32::INFINITY; 3], bounds_max: [f32::NEG_INFINITY; 3], ..ExtrudedMesh::default() };
    let rings = bevel_rings(cfg);

    for raw in contours {
        let pts = sanitize_contour(raw);
        if pts.len() < 3 {
            continue;
        }
        let ring_contours: Vec<(f32, Vec<[f64; 2]>)> = rings.iter().map(|&(z, inset)| (z, inset_contour(&pts, f64::from(inset)))).collect();
        if let (Some((z_front, front_pts)), Some((z_back, back_pts))) = (ring_contours.first(), ring_contours.last()) {
            let cap_tris = triangulate_polygon(front_pts);
            for [i0, i1, i2] in &cap_tris {
                let a = [front_pts[*i0][0] as f32, front_pts[*i0][1] as f32, *z_front];
                let b = [front_pts[*i1][0] as f32, front_pts[*i1][1] as f32, *z_front];
                let c = [front_pts[*i2][0] as f32, front_pts[*i2][1] as f32, *z_front];
                push_tri(&mut mesh, a, b, c, [0.0, 0.0, -1.0]);
            }
            let back_tris = triangulate_polygon(back_pts);
            for [i0, i1, i2] in &back_tris {
                let a = [back_pts[*i0][0] as f32, back_pts[*i0][1] as f32, *z_back];
                let b = [back_pts[*i2][0] as f32, back_pts[*i2][1] as f32, *z_back];
                let c = [back_pts[*i1][0] as f32, back_pts[*i1][1] as f32, *z_back];
                push_tri(&mut mesh, a, b, c, [0.0, 0.0, 1.0]);
            }
        }

        let n = pts.len();
        for pair in ring_contours.windows(2) {
            let (z0, r0) = &pair[0];
            let (z1, r1) = &pair[1];
            for i in 0..n {
                let j = (i + 1) % n;
                let p00 = [r0[i][0] as f32, r0[i][1] as f32, *z0];
                let p10 = [r0[j][0] as f32, r0[j][1] as f32, *z0];
                let p11 = [r1[j][0] as f32, r1[j][1] as f32, *z1];
                let p01 = [r1[i][0] as f32, r1[i][1] as f32, *z1];
                let face_n = norm3(cross3(sub3(p10, p00), sub3(p01, p00)));
                push_tri(&mut mesh, p00, p10, p11, face_n);
                push_tri(&mut mesh, p00, p11, p01, face_n);
            }
        }
    }

    for v in &mesh.vertices {
        for axis in 0..3 {
            mesh.bounds_min[axis] = mesh.bounds_min[axis].min(v.pos[axis]);
            mesh.bounds_max[axis] = mesh.bounds_max[axis].max(v.pos[axis]);
        }
    }
    if mesh.vertices.is_empty() {
        mesh.bounds_min = [0.0; 3];
        mesh.bounds_max = [0.0; 3];
    }
    mesh
}

/// Generate a crisp 2D star logo contour centered at `(0, 0)`.
pub fn star_contour(outer_r: f64, inner_r: f64, points: usize) -> Vec<[f64; 2]> {
    let k = points.max(3);
    let mut out = Vec::with_capacity(k * 2);
    for i in 0..(k * 2) {
        let ang = (i as f64) * std::f64::consts::PI / (k as f64) - std::f64::consts::FRAC_PI_2;
        let r = if i % 2 == 0 { outer_r } else { inner_r };
        out.push([ang.cos() * r, ang.sin() * r]);
    }
    out
}

/// Generate a geometric block-letter contour outline for a character (for self-contained 3D text extrusion).
fn glyph_contour(ch: char, ox: f64, h: f64) -> Vec<[f64; 2]> {
    let w = h * 0.62;
    let t = h * 0.20;
    let y0 = -h * 0.5;
    let y1 = h * 0.5;
    match ch.to_ascii_uppercase() {
        'I' | '1' => vec![[ox + w * 0.35, y0], [ox + w * 0.65, y0], [ox + w * 0.65, y1], [ox + w * 0.35, y1]],
        'L' => vec![[ox, y0], [ox + t, y0], [ox + t, y1 - t], [ox + w, y1 - t], [ox + w, y1], [ox, y1]],
        'T' => vec![
            [ox, y0],
            [ox + w, y0],
            [ox + w, y0 + t],
            [ox + w * 0.5 + t * 0.5, y0 + t],
            [ox + w * 0.5 + t * 0.5, y1],
            [ox + w * 0.5 - t * 0.5, y1],
            [ox + w * 0.5 - t * 0.5, y0 + t],
            [ox, y0 + t],
        ],
        'C' => vec![
            [ox, y0],
            [ox + w, y0],
            [ox + w, y0 + t],
            [ox + t, y0 + t],
            [ox + t, y1 - t],
            [ox + w, y1 - t],
            [ox + w, y1],
            [ox, y1],
        ],
        'U' => vec![
            [ox, y0],
            [ox + t, y0],
            [ox + t, y1 - t],
            [ox + w - t, y1 - t],
            [ox + w - t, y0],
            [ox + w, y0],
            [ox + w, y1],
            [ox, y1],
        ],
        'V' => vec![
            [ox, y0],
            [ox + t, y0],
            [ox + w * 0.5, y1 - t * 1.1],
            [ox + w - t, y0],
            [ox + w, y0],
            [ox + w * 0.5 + t * 0.45, y1],
            [ox + w * 0.5 - t * 0.45, y1],
        ],
        _ => {
            // Chamfered bold geometric glyph block for all other alphanumerics.
            let c = t * 0.45;
            vec![
                [ox + c, y0],
                [ox + w - c, y0],
                [ox + w, y0 + c],
                [ox + w, y1 - c],
                [ox + w - c, y1],
                [ox + c, y1],
                [ox, y1 - c],
                [ox, y0 + c],
            ]
        }
    }
}

/// Convert a string into centered 2D block-letter contours ready for [`build_extruded_mesh`].
pub fn text_to_contours(text: &str, font_size: f64) -> Vec<Vec<[f64; 2]>> {
    let h = font_size.clamp(8.0, 500.0);
    let advance = h * 0.78;
    let visible: Vec<char> = text.chars().collect();
    let total_w = (visible.len() as f64) * advance;
    let start_x = -total_w * 0.5;
    let mut contours = Vec::new();
    for (i, ch) in visible.into_iter().enumerate() {
        if ch.is_whitespace() {
            continue;
        }
        contours.push(glyph_contour(ch, start_x + (i as f64) * advance, h));
    }
    contours
}

/// Fast CPU software-PBR surface shading (GGX-inspired specular + Schlick Fresnel + 3-point lights).
fn shade_pbr(normal: [f32; 3], view_dir: [f32; 3], cfg: &Extrude3dConfig) -> Px {
    let n = norm3(normal);
    let v = norm3(view_dir);
    let metallic = cfg.metallic.clamp(0.0, 1.0);
    let roughness = cfg.roughness.clamp(0.05, 1.0);
    let spec_pow = (2.0 / (roughness * roughness) - 2.0).clamp(4.0, 180.0);
    let ndotv = dot3(n, v).clamp(0.0, 1.0);
    let fresnel_term = (1.0 - ndotv).powi(5);

    let f0 = [
        0.04 * (1.0 - metallic) + cfg.base_color[0] * metallic,
        0.04 * (1.0 - metallic) + cfg.base_color[1] * metallic,
        0.04 * (1.0 - metallic) + cfg.base_color[2] * metallic,
    ];
    let mut accum = [
        cfg.base_color[0] * cfg.lights.ambient[0],
        cfg.base_color[1] * cfg.lights.ambient[1],
        cfg.base_color[2] * cfg.lights.ambient[2],
    ];
    let lights = [cfg.lights.key, cfg.lights.fill, cfg.lights.rim];
    for light in lights {
        let l = norm3([-light.direction[0], -light.direction[1], -light.direction[2]]);
        let ndotl = dot3(n, l).max(0.0);
        let h = norm3([l[0] + v[0], l[1] + v[1], l[2] + v[2]]);
        let ndoth = dot3(n, h).max(0.0);
        let spec = ndoth.powf(spec_pow) * (spec_pow + 8.0) / 25.1327;
        for c in 0..3 {
            let f = f0[c] + (1.0 - f0[c]) * fresnel_term;
            let diffuse = cfg.base_color[c] * (1.0 - metallic) * 0.3183 * ndotl;
            let specular = f * spec * ndotl.sqrt();
            accum[c] += (diffuse + specular) * light.color[c] * light.intensity;
        }
    }

    if matches!(cfg.material, MaterialPreset::NeonEmissive) {
        for c in 0..3 {
            accum[c] += cfg.base_color[c] * (0.45 + 0.55 * fresnel_term);
        }
    }
    let alpha = if matches!(cfg.material, MaterialPreset::Glass) {
        (cfg.opacity + 0.45 * fresnel_term).clamp(0.15, 1.0)
    } else {
        cfg.opacity.clamp(0.0, 1.0)
    };
    let tone = |x: f32| (x / (1.0 + x * 0.35)).clamp(0.0, 1.0);
    [tone(accum[0]) * alpha, tone(accum[1]) * alpha, tone(accum[2]) * alpha, alpha]
}

#[derive(Clone, Copy)]
struct ProjectedTri {
    p: [[f32; 3]; 3],
    n: [[f32; 3]; 3],
    vpos: [[f32; 3]; 3],
}

#[derive(Clone, Copy)]
struct CameraProj {
    half_w: f64,
    half_h: f64,
    focal: f64,
    cam_dist: f64,
}

fn project_mesh_vertex(v: MeshVertex, rot: &Mat4, center: Vec3, cam: CameraProj) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let p_local = vec3(f64::from(v.pos[0]) - center.x, f64::from(v.pos[1]) - center.y, f64::from(v.pos[2]) - center.z);
    let pr = rot.apply(p_local);
    let nr = rot.apply_vec(vec3(f64::from(v.normal[0]), f64::from(v.normal[1]), f64::from(v.normal[2]))).normalize();
    let z_cam = (pr.z + cam.cam_dist).max(1.0);
    let sx = (pr.x * cam.focal / z_cam + cam.half_w) as f32;
    let sy = (pr.y * cam.focal / z_cam + cam.half_h) as f32;
    ([sx, sy, z_cam as f32], [nr.x as f32, nr.y as f32, nr.z as f32], [pr.x as f32, pr.y as f32, z_cam as f32])
}

#[inline]
fn edge_fn(a: [f32; 3], b: [f32; 3], px: f32, py: f32) -> f32 {
    (px - a[0]) * (b[1] - a[1]) - (py - a[1]) * (b[0] - a[0])
}

fn rasterize_triangle(tri: ProjectedTri, img: &mut Image, zbuf: &mut [f32], cfg: &Extrude3dConfig) {
    let [a, b, c] = tri.p;
    let area = edge_fn(a, b, c[0], c[1]);
    if area.abs() < 1e-4 {
        return;
    }
    let inv_area = 1.0 / area;
    let w = img.width as i32;
    let h = img.height as i32;
    let min_x = a[0].min(b[0]).min(c[0]).floor().max(0.0) as i32;
    let max_x = a[0].max(b[0]).max(c[0]).ceil().min((w - 1) as f32) as i32;
    let min_y = a[1].min(b[1]).min(c[1]).floor().max(0.0) as i32;
    let max_y = a[1].max(b[1]).max(c[1]).ceil().min((h - 1) as f32) as i32;
    if min_x > max_x || min_y > max_y {
        return;
    }

    for y in min_y..=max_y {
        let py = y as f32 + 0.5;
        for x in min_x..=max_x {
            let px = x as f32 + 0.5;
            let w0 = edge_fn(b, c, px, py) * inv_area;
            let w1 = edge_fn(c, a, px, py) * inv_area;
            let w2 = edge_fn(a, b, px, py) * inv_area;
            if w0 < -1e-4 || w1 < -1e-4 || w2 < -1e-4 {
                continue;
            }
            let depth = w0 * a[2] + w1 * b[2] + w2 * c[2];
            let idx = (y as usize) * (img.width as usize) + (x as usize);
            let cur_z = zbuf.get(idx).copied().unwrap_or(f32::INFINITY);
            if depth >= cur_z {
                continue;
            }
            let n = [
                w0 * tri.n[0][0] + w1 * tri.n[1][0] + w2 * tri.n[2][0],
                w0 * tri.n[0][1] + w1 * tri.n[1][1] + w2 * tri.n[2][1],
                w0 * tri.n[0][2] + w1 * tri.n[1][2] + w2 * tri.n[2][2],
            ];
            let vp = [
                w0 * tri.vpos[0][0] + w1 * tri.vpos[1][0] + w2 * tri.vpos[2][0],
                w0 * tri.vpos[0][1] + w1 * tri.vpos[1][1] + w2 * tri.vpos[2][1],
                w0 * tri.vpos[0][2] + w1 * tri.vpos[1][2] + w2 * tri.vpos[2][2],
            ];
            let view_dir = [-vp[0], -vp[1], -vp[2]];
            let shaded = shade_pbr(n, view_dir, cfg);
            if let Some(zslot) = zbuf.get_mut(idx) {
                *zslot = depth;
            }
            if let Some(pslot) = img.data.get_mut(idx) {
                *pslot = shaded;
            }
        }
    }
}

/// Depth-buffered software-PBR rasterizer for an [`ExtrudedMesh`].
pub fn rasterize_extruded_mesh(mesh: &ExtrudedMesh, cfg: &Extrude3dConfig, width: u32, height: u32) -> Image {
    if width == 0 || height == 0 || mesh.indices.is_empty() {
        return Image::new(width, height);
    }
    let stride = clamp_stride(cfg.preview_stride);
    let rw = (width / stride).max(1);
    let rh = (height / stride).max(1);
    let mut img = Image::new(rw, rh);
    let mut zbuf = vec![f32::INFINITY; (rw as usize) * (rh as usize)];

    let center = vec3(
        f64::from(mesh.bounds_min[0] + mesh.bounds_max[0]) * 0.5,
        f64::from(mesh.bounds_min[1] + mesh.bounds_max[1]) * 0.5,
        f64::from(mesh.bounds_min[2] + mesh.bounds_max[2]) * 0.5,
    );
    let rot = Mat4::rotation_xyz(cfg.rotation_deg[0], cfg.rotation_deg[1], cfg.rotation_deg[2]);
    let fov_rad = cfg.fov_deg.clamp(12.0, 120.0).to_radians();
    let focal = (f64::from(rh) * 0.5) / (fov_rad * 0.5).tan().max(1e-4);
    let cam_dist = cfg.camera_distance.max(40.0);
    let half_w = f64::from(rw) * 0.5;
    let half_h = f64::from(rh) * 0.5;

    let cam = CameraProj { half_w, half_h, focal, cam_dist };
    for &[i0, i1, i2] in &mesh.indices {
        let (Some(&v0), Some(&v1), Some(&v2)) = (mesh.vertices.get(i0 as usize), mesh.vertices.get(i1 as usize), mesh.vertices.get(i2 as usize)) else {
            continue;
        };
        let (p0, n0, vp0) = project_mesh_vertex(v0, &rot, center, cam);
        let (p1, n1, vp1) = project_mesh_vertex(v1, &rot, center, cam);
        let (p2, n2, vp2) = project_mesh_vertex(v2, &rot, center, cam);
        rasterize_triangle(ProjectedTri { p: [p0, p1, p2], n: [n0, n1, n2], vpos: [vp0, vp1, vp2] }, &mut img, &mut zbuf, cfg);
    }

    if stride > 1 {
        resize_bilinear(&img, width, height)
    } else {
        img
    }
}

/// Convenience helper: extrude and rasterize a 3D headline directly.
pub fn render_extruded_text(text: &str, font_size: f64, cfg: &Extrude3dConfig, width: u32, height: u32) -> Image {
    let contours = text_to_contours(text, font_size);
    let mesh = build_extruded_mesh(&contours, cfg);
    rasterize_extruded_mesh(&mesh, cfg, width, height)
}

#[cfg(test)]
mod tests {
    use super::{BevelProfile, Extrude3dConfig, MaterialPreset, build_extruded_mesh, rasterize_extruded_mesh, render_extruded_text, star_contour};

    #[test]
    fn star_logo_extrusion_builds_valid_beveled_mesh_and_renders() {
        let contour = star_contour(70.0, 32.0, 5);
        let cfg = Extrude3dConfig {
            bevel_profile: BevelProfile::Round,
            bevel_steps: 3,
            ..Extrude3dConfig::with_preset(MaterialPreset::StudioGold)
        };
        let mesh = build_extruded_mesh(&[contour], &cfg);
        assert!(mesh.triangle_count() > 80, "expected beveled triangles, got {}", mesh.triangle_count());
        let img = rasterize_extruded_mesh(&mesh, &cfg, 256, 256);
        let lit = img.data.iter().filter(|p| p[3] > 0.5).count();
        assert!(lit > 1000, "expected visible extruded star pixels, got {lit}");
    }

    #[test]
    fn extruded_text_supports_glass_and_preview_stride() {
        let mut cfg = Extrude3dConfig::with_preset(MaterialPreset::Glass);
        cfg.preview_stride = 2;
        let img = render_extruded_text("COCUT", 60.0, &cfg, 320, 160);
        assert_eq!((img.width, img.height), (320, 160));
        let lit = img.data.iter().filter(|p| p[3] > 0.1).count();
        assert!(lit > 500, "expected extruded text pixels, got {lit}");
    }
}
