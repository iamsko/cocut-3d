//! StageMap illusion renderers:
//! - 3D anamorphic wall-corner pop-out depth room
//! - Multi-polygon physical object surface mask & outline mapper (zero bleed)
//! - 16-band beat-reactive ceiling aurora/starfield audio visualizer
//! - Anamorphic bokeh filming backdrop

use serde::{Deserialize, Serialize};

/// Configuration for the 3D anamorphic wall-corner depth illusion.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CornerRoomConfig {
    pub depth: f32,
    pub corner_split_x: f32,
    pub grid_divisions: u32,
    pub accent_rgb: [u8; 3],
    pub phase_s: f32,
    pub pop_out_amount: f32,
}

impl Default for CornerRoomConfig {
    fn default() -> Self {
        Self {
            depth: 1.4,
            corner_split_x: 0.5,
            grid_divisions: 8,
            accent_rgb: [59, 130, 246],
            phase_s: 0.0,
            pop_out_amount: 0.35,
        }
    }
}

/// Physical object polygon mask in normalized `[0.0..=1.0]` screen coordinates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SurfacePolygon {
    pub name: String,
    pub vertices: Vec<[f32; 2]>,
    pub fill_rgb: [u8; 3],
    pub outline_rgb: [u8; 3],
    pub glow_strength: f32,
}

/// 16-band beat-reactive ceiling aurora/starfield visualizer state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CeilingAudioState {
    pub bands: [f32; 16],
    pub beat_energy: f32,
    pub time_s: f32,
    pub star_density: f32,
    pub primary_rgb: [u8; 3],
    pub secondary_rgb: [u8; 3],
}

impl Default for CeilingAudioState {
    fn default() -> Self {
        let mut bands = [0.0_f32; 16];
        for (i, b) in bands.iter_mut().enumerate() {
            *b = 0.25 + 0.5 * ((i as f32) * 0.55).sin().abs();
        }
        Self {
            bands,
            beat_energy: 0.4,
            time_s: 0.0,
            star_density: 0.6,
            primary_rgb: [59, 130, 246],
            secondary_rgb: [16, 185, 129],
        }
    }
}

impl CeilingAudioState {
    /// Advance the 16-band audio ceiling using incoming spectrum energy.
    pub fn step(&mut self, incoming: &[f32], beat_pulse: f32, dt_s: f32) {
        let dt = if dt_s.is_finite() { dt_s.clamp(0.0, 0.5) } else { 1.0 / 60.0 };
        self.time_s += dt;
        let pulse = if beat_pulse.is_finite() {
            beat_pulse.clamp(0.0, 1.0)
        } else {
            0.0
        };
        for (i, band) in self.bands.iter_mut().enumerate() {
            let target = incoming
                .get(i)
                .copied()
                .filter(|v| v.is_finite())
                .map(|v| v.clamp(0.0, 1.0))
                .unwrap_or_else(|| (0.2 + 0.5 * (self.time_s * 2.2 + i as f32 * 0.4).sin().abs()).clamp(0.0, 1.0));
            *band = (*band * 0.6 + target * 0.4).clamp(0.0, 1.0);
        }
        self.beat_energy = (self.beat_energy * 0.72 + pulse * 0.28).max(pulse * 0.85).clamp(0.0, 1.0);
    }
}

/// Anamorphic bokeh filming backdrop parameters.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FilmingBackdropConfig {
    pub enabled: bool,
    pub base_rgb: [u8; 3],
    pub bokeh_rgb: [u8; 3],
    pub bokeh_count: u32,
    pub anamorphic_stretch: f32,
    pub warmth: f32,
}

impl Default for FilmingBackdropConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            base_rgb: [11, 13, 18],
            bokeh_rgb: [96, 165, 250],
            bokeh_count: 14,
            anamorphic_stretch: 2.0,
            warmth: 0.25,
        }
    }
}

/// Even-odd ray-casting point-in-polygon test in normalized 2D coordinates.
pub fn point_in_polygon(pt: [f32; 2], vertices: &[[f32; 2]]) -> bool {
    if vertices.len() < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = vertices.len() - 1;
    for i in 0..vertices.len() {
        let xi = vertices[i][0];
        let yi = vertices[i][1];
        let xj = vertices[j][0];
        let yj = vertices[j][1];
        let crosses_y = (yi > pt[1]) != (yj > pt[1]);
        if crosses_y {
            let denom = yj - yi;
            if denom.abs() > 1e-8 {
                let x_int = (xj - xi) * (pt[1] - yi) / denom + xi;
                if pt[0] < x_int {
                    inside = !inside;
                }
            }
        }
        j = i;
    }
    inside
}

/// Render the 3D anamorphic wall-corner pop-out depth room.
pub fn render_corner_illusion(width: u32, height: u32, cfg: &CornerRoomConfig) -> Vec<u8> {
    let w = width.max(1);
    let h = height.max(1);
    let mut out = vec![0u8; (w as usize) * (h as usize) * 4];
    let split = cfg.corner_split_x.clamp(0.2, 0.8);
    let divs = cfg.grid_divisions.clamp(2, 24) as f32;
    let depth = cfg.depth.clamp(0.4, 3.0);
    let pop = cfg.pop_out_amount.clamp(0.0, 1.0);
    let pulse = 0.5 + 0.5 * (cfg.phase_s * 1.8).sin();

    for y in 0..h {
        let ny = (y as f32) / ((h - 1).max(1) as f32);
        for x in 0..w {
            let nx = (x as f32) / ((w - 1).max(1) as f32);
            let off = ((y as usize) * (w as usize) + (x as usize)) * 4;

            let dx = (nx - split).abs();
            let persp_u = (dx / split.max(0.01)).clamp(0.0, 1.0);
            let z = 1.0 + persp_u * depth;
            let gx = (persp_u * divs).fract();
            let gy = (((ny - 0.5) * z + 0.5) * divs).rem_euclid(1.0);
            let on_grid = gx < 0.05 || gy < 0.05;
            let on_corner = dx < 0.008;

            let shade = (1.0 - persp_u * 0.65).clamp(0.15, 1.0);
            let mut r = 14.0 * shade;
            let mut g = 18.0 * shade;
            let mut b = 26.0 * shade;

            if on_grid {
                r += f32::from(cfg.accent_rgb[0]) * 0.45 * shade;
                g += f32::from(cfg.accent_rgb[1]) * 0.45 * shade;
                b += f32::from(cfg.accent_rgb[2]) * 0.45 * shade;
            }
            if on_corner {
                r += 85.0;
                g += 110.0;
                b += 145.0;
            }

            // Floating pop-out cube halo centered on the corner crease.
            let cdist = ((nx - split) * 1.45).powi(2) + (ny - (0.5 - 0.06 * pulse)).powi(2);
            let cube_r = 0.045 + pop * 0.045;
            if cdist < cube_r * cube_r {
                let glow = 1.0 - cdist.sqrt() / cube_r;
                r += f32::from(cfg.accent_rgb[0]) * glow * 0.9;
                g += f32::from(cfg.accent_rgb[1]) * glow * 0.9;
                b += f32::from(cfg.accent_rgb[2]) * glow * 0.9;
            }

            out[off] = r.round().clamp(0.0, 255.0) as u8;
            out[off + 1] = g.round().clamp(0.0, 255.0) as u8;
            out[off + 2] = b.round().clamp(0.0, 255.0) as u8;
            out[off + 3] = 255;
        }
    }
    out
}

/// Render multi-polygon surface projection masks with STRICT zero bleed outside polygons.
pub fn render_object_surface_map(width: u32, height: u32, polygons: &[SurfacePolygon]) -> Vec<u8> {
    let w = width.max(1);
    let h = height.max(1);
    let mut out = vec![0u8; (w as usize) * (h as usize) * 4];
    for px in out.chunks_exact_mut(4) {
        px[3] = 255; // Pure black [0, 0, 0, 255] outside all polygons (zero bleed!).
    }
    let edge_thresh = 2.0 / (w.min(h).max(1) as f32);

    for y in 0..h {
        let ny = ((y as f32) + 0.5) / (h as f32);
        for x in 0..w {
            let nx = ((x as f32) + 0.5) / (w as f32);
            let pt = [nx, ny];
            let off = ((y as usize) * (w as usize) + (x as usize)) * 4;
            for poly in polygons {
                if !point_in_polygon(pt, &poly.vertices) {
                    continue;
                }
                let dist = min_edge_distance(pt, &poly.vertices);
                let is_outline = dist <= edge_thresh;
                let rgb = if is_outline {
                    poly.outline_rgb
                } else {
                    let g = (0.65 + poly.glow_strength.clamp(0.0, 1.0) * 0.35).clamp(0.0, 1.0);
                    [
                        (f32::from(poly.fill_rgb[0]) * g).round() as u8,
                        (f32::from(poly.fill_rgb[1]) * g).round() as u8,
                        (f32::from(poly.fill_rgb[2]) * g).round() as u8,
                    ]
                };
                out[off] = rgb[0];
                out[off + 1] = rgb[1];
                out[off + 2] = rgb[2];
                out[off + 3] = 255;
            }
        }
    }
    out
}

/// Render the 16-band beat-reactive ceiling aurora and starfield visualizer.
pub fn render_ceiling_audio_viz(width: u32, height: u32, state: &CeilingAudioState) -> Vec<u8> {
    let w = width.max(1);
    let h = height.max(1);
    let mut out = vec![0u8; (w as usize) * (h as usize) * 4];
    let beat = state.beat_energy.clamp(0.0, 1.0);

    for y in 0..h {
        let ny = (y as f32) / ((h - 1).max(1) as f32);
        for x in 0..w {
            let nx = (x as f32) / ((w - 1).max(1) as f32);
            let off = ((y as usize) * (w as usize) + (x as usize)) * 4;

            let band_idx = ((nx * 16.0).floor() as usize).min(15);
            let energy = state.bands[band_idx].clamp(0.0, 1.0);
            let wave_y = 0.52 + 0.16 * (nx * 9.0 + state.time_s * 1.4).sin() * (0.5 + energy);
            let dist = (ny - wave_y).abs();
            let aurora = ((-dist * (6.5 - beat * 2.5)).exp() * (0.45 + energy * 0.75)).clamp(0.0, 1.0);

            let mut r = 7.0 + aurora * (f32::from(state.primary_rgb[0]) * (1.0 - nx) + f32::from(state.secondary_rgb[0]) * nx);
            let mut g = 9.0 + aurora * (f32::from(state.primary_rgb[1]) * (1.0 - nx) + f32::from(state.secondary_rgb[1]) * nx);
            let mut b = 15.0 + aurora * (f32::from(state.primary_rgb[2]) * (1.0 - nx) + f32::from(state.secondary_rgb[2]) * nx);

            // Subtle spectrum pillar along bottom edge.
            if ny > 1.0 - energy * 0.24 {
                r += 28.0 + beat * 40.0;
                g += 48.0 + beat * 40.0;
                b += 92.0 + beat * 50.0;
            }

            // Deterministic twinkling starfield.
            let star_hash = hash2d(x, y);
            let star_cutoff = 1.0 - state.star_density.clamp(0.0, 1.0) * 0.008;
            if star_hash > star_cutoff {
                let twinkle = 0.55 + 0.45 * (state.time_s * 3.1 + star_hash * 80.0).sin();
                let s = (160.0 + 95.0 * beat) * twinkle;
                r += s;
                g += s;
                b += s;
            }

            out[off] = r.round().clamp(0.0, 255.0) as u8;
            out[off + 1] = g.round().clamp(0.0, 255.0) as u8;
            out[off + 2] = b.round().clamp(0.0, 255.0) as u8;
            out[off + 3] = 255;
        }
    }
    out
}

/// Composite an anamorphic oval bokeh filming backdrop behind or over a scene buffer.
pub fn render_filming_backdrop(width: u32, height: u32, cfg: &FilmingBackdropConfig) -> Vec<u8> {
    let w = width.max(1);
    let h = height.max(1);
    let mut out = vec![0u8; (w as usize) * (h as usize) * 4];
    let count = cfg.bokeh_count.clamp(1, 32);
    let stretch = cfg.anamorphic_stretch.clamp(1.0, 3.5);
    let warmth = cfg.warmth.clamp(0.0, 1.0);

    let mut orbs = Vec::with_capacity(count as usize);
    for i in 0..count {
        let hx = hash2d(i * 13 + 3, 7);
        let hy = hash2d(i * 29 + 11, 19);
        let hr = 0.04 + hash2d(i * 7 + 5, 31) * 0.08;
        orbs.push((hx, hy, hr));
    }

    for y in 0..h {
        let ny = (y as f32) / ((h - 1).max(1) as f32);
        for x in 0..w {
            let nx = (x as f32) / ((w - 1).max(1) as f32);
            let off = ((y as usize) * (w as usize) + (x as usize)) * 4;
            let mut r = f32::from(cfg.base_rgb[0]) + ny * warmth * 18.0;
            let mut g = f32::from(cfg.base_rgb[1]) + ny * warmth * 8.0;
            let mut b = f32::from(cfg.base_rgb[2]) + (1.0 - ny) * 10.0;

            for &(ox, oy, orad) in &orbs {
                let dx = (nx - ox) * stretch;
                let dy = ny - oy;
                let d = (dx * dx + dy * dy).sqrt();
                if d < orad {
                    let t = 1.0 - d / orad;
                    let wgt = t * t * 0.35;
                    r += f32::from(cfg.bokeh_rgb[0]) * wgt;
                    g += f32::from(cfg.bokeh_rgb[1]) * wgt;
                    b += f32::from(cfg.bokeh_rgb[2]) * wgt;
                }
            }
            out[off] = r.round().clamp(0.0, 255.0) as u8;
            out[off + 1] = g.round().clamp(0.0, 255.0) as u8;
            out[off + 2] = b.round().clamp(0.0, 255.0) as u8;
            out[off + 3] = 255;
        }
    }
    out
}

fn min_edge_distance(pt: [f32; 2], verts: &[[f32; 2]]) -> f32 {
    let mut best = f32::MAX;
    for i in 0..verts.len() {
        let a = verts[i];
        let b = verts[(i + 1) % verts.len()];
        let d = point_to_segment_dist(pt, a, b);
        if d < best {
            best = d;
        }
    }
    best
}

fn point_to_segment_dist(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len2 = abx * abx + aby * aby;
    if len2 < 1e-10 {
        return ((p[0] - a[0]).powi(2) + (p[1] - a[1]).powi(2)).sqrt();
    }
    let t = (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len2).clamp(0.0, 1.0);
    let qx = a[0] + abx * t;
    let qy = a[1] + aby * t;
    ((p[0] - qx).powi(2) + (p[1] - qy).powi(2)).sqrt()
}

fn hash2d(x: u32, y: u32) -> f32 {
    let mut v = x.wrapping_mul(374_761_393).wrapping_add(y.wrapping_mul(668_265_263));
    v = (v ^ (v >> 13)).wrapping_mul(1_274_126_177);
    v ^= v >> 16;
    (v as f32) / (u32::MAX as f32)
}
