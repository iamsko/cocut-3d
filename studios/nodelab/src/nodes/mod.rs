//! High-speed procedural node evaluators and deterministic 2D noise/color primitives.

pub mod filters;
pub mod generators;
pub mod sdf;
pub mod transforms;

pub use filters::height_to_normal_map;

use crate::graph::{NodeData, NodeKind};
use crate::types::{ColorStop, EvalContext, ParamValue, SocketValue, clamp_finite, sanitize_f32};

/// Dispatch evaluation for any of the 39 built-in NodeLab [`NodeKind`]s.
pub fn evaluate_node(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    match node.kind {
        NodeKind::SimplexNoise
        | NodeKind::FbmNoise
        | NodeKind::WorleyVoronoi
        | NodeKind::RidgedMultifractal
        | NodeKind::Gradient
        | NodeKind::Checker
        | NodeKind::BrickTile
        | NodeKind::TruchetTiles
        | NodeKind::ReactionDiffusion
        | NodeKind::CurlFluidAdvect
        | NodeKind::AudioFftBand
        | NodeKind::TimeDrive
        | NodeKind::RadialWave => generators::eval_generator(node, inputs, ctx),

        NodeKind::SdfCircle
        | NodeKind::SdfBox
        | NodeKind::SdfStar
        | NodeKind::SdfRing
        | NodeKind::SdfBoolean => sdf::eval_sdf(node, inputs, ctx),

        NodeKind::ColorRamp
        | NodeKind::Levels
        | NodeKind::HsvAdjust
        | NodeKind::Blend
        | NodeKind::MathOp
        | NodeKind::NormalFromHeight
        | NodeKind::AmbientOcclusionFromHeight
        | NodeKind::EdgeDetectSobel
        | NodeKind::SeparableBlur => filters::eval_filter(node, inputs, ctx),

        NodeKind::DomainWarp
        | NodeKind::Displace
        | NodeKind::KaleidoscopeMirror
        | NodeKind::TileRepeat
        | NodeKind::Pixelate
        | NodeKind::ChromaticSplit
        | NodeKind::HalftonePattern
        | NodeKind::FeedbackTrail
        | NodeKind::Reroute
        | NodeKind::ImageOutput
        | NodeKind::PbrMaterialOutput
        | NodeKind::WgslShaderOutput => transforms::eval_transform_or_output(node, inputs, ctx),
    }
}

/// Extract a sanitized float parameter with fallback.
#[inline]
pub fn param_f32(node: &NodeData, key: &str, default: f32) -> f32 {
    match node.params.get(key) {
        Some(ParamValue::Float(v)) => sanitize_f32(*v, default),
        Some(ParamValue::Int(v)) => *v as f32,
        _ => default,
    }
}

/// Extract an integer parameter with fallback.
#[inline]
pub fn param_i32(node: &NodeData, key: &str, default: i32) -> i32 {
    match node.params.get(key) {
        Some(ParamValue::Int(v)) => *v,
        Some(ParamValue::Float(v)) => sanitize_f32(*v, default as f32).round() as i32,
        _ => default,
    }
}

/// Extract a boolean parameter with fallback.
#[inline]
pub fn param_bool(node: &NodeData, key: &str, default: bool) -> bool {
    match node.params.get(key) {
        Some(ParamValue::Bool(v)) => *v,
        _ => default,
    }
}

/// Extract an RGBA color parameter with fallback.
#[inline]
pub fn param_color(node: &NodeData, key: &str, default: [f32; 4]) -> [f32; 4] {
    match node.params.get(key) {
        Some(ParamValue::Color(c)) => *c,
        _ => default,
    }
}

/// Extract a string choice parameter with fallback.
#[inline]
pub fn param_choice<'a>(node: &'a NodeData, key: &str, default: &'a str) -> &'a str {
    match node.params.get(key) {
        Some(ParamValue::Choice(s)) => s.as_str(),
        _ => default,
    }
}

/// Extract a color-ramp stop list with fallback.
pub fn param_ramp(node: &NodeData, key: &str) -> Vec<ColorStop> {
    if let Some(ParamValue::Ramp(stops)) = node.params.get(key)
        && !stops.is_empty()
    {
        return stops.clone();
    }
    vec![
        ColorStop::new(0.0, [0.05, 0.06, 0.09, 1.0]),
        ColorStop::new(0.5, [0.24, 0.56, 0.78, 1.0]),
        ColorStop::new(1.0, [0.95, 0.96, 0.98, 1.0]),
    ]
}

/// Extract optional scalar input at `slot` with default.
#[inline]
pub fn input_scalar(inputs: &[Option<SocketValue>], slot: usize, default: f32) -> f32 {
    inputs
        .get(slot)
        .and_then(Option::as_ref)
        .map_or(default, SocketValue::as_scalar)
}

/// Deterministic integer hash returning two uniform floats in `[0.0, 1.0)`.
#[inline]
pub fn hash2(ix: i32, iy: i32, seed: u32) -> [f32; 2] {
    let mut h = (ix as u32).wrapping_mul(0x27d4_eb2d)
        ^ (iy as u32).wrapping_mul(0x1656_67b1)
        ^ seed.wrapping_mul(0x9e37_79b9);
    h = (h ^ (h >> 15)).wrapping_mul(0x85eb_ca6b);
    let a = (h ^ (h >> 13)).wrapping_mul(0xc2b2_ae35);
    let b = a.wrapping_mul(0x27d4_eb2d) ^ 0x1656_67b1;
    let fx = ((a >> 8) as f32) * (1.0 / 16_777_216.0);
    let fy = ((b >> 8) as f32) * (1.0 / 16_777_216.0);
    [fx, fy]
}

/// Fast 2D simplex gradient noise returning normalized values in `0.0..=1.0`.
pub fn simplex2d(x: f32, y: f32, seed: u32) -> f32 {
    const F2: f32 = 0.366_025_4; // (sqrt(3) - 1) / 2
    const G2: f32 = 0.211_324_87; // (3 - sqrt(3)) / 6

    let s = (x + y) * F2;
    let i = (x + s).floor() as i32;
    let j = (y + s).floor() as i32;
    let t = ((i + j) as f32) * G2;
    let x0 = x - (i as f32 - t);
    let y0 = y - (j as f32 - t);

    let (i1, j1) = if x0 > y0 { (1, 0) } else { (0, 1) };
    let x1 = x0 - (i1 as f32) + G2;
    let y1 = y0 - (j1 as f32) + G2;
    let x2 = x0 - 1.0 + 2.0 * G2;
    let y2 = y0 - 1.0 + 2.0 * G2;

    let n0 = simplex_corner(i, j, x0, y0, seed);
    let n1 = simplex_corner(i + i1, j + j1, x1, y1, seed);
    let n2 = simplex_corner(i + 1, j + 1, x2, y2, seed);

    let raw = 70.0 * (n0 + n1 + n2);
    clamp_finite(raw * 0.5 + 0.5, 0.0, 1.0)
}

const GRAD2: [[f32; 2]; 16] = [
    [1.0, 0.0],
    [0.923_879_5, 0.382_683_43],
    [0.707_106_77, 0.707_106_77],
    [0.382_683_43, 0.923_879_5],
    [0.0, 1.0],
    [-0.382_683_43, 0.923_879_5],
    [-0.707_106_77, 0.707_106_77],
    [-0.923_879_5, 0.382_683_43],
    [-1.0, 0.0],
    [-0.923_879_5, -0.382_683_43],
    [-0.707_106_77, -0.707_106_77],
    [-0.382_683_43, -0.923_879_5],
    [0.0, -1.0],
    [0.382_683_43, -0.923_879_5],
    [0.707_106_77, -0.707_106_77],
    [0.923_879_5, -0.382_683_43],
];

#[inline]
fn simplex_corner(gi: i32, gj: i32, dx: f32, dy: f32, seed: u32) -> f32 {
    let t = 0.5 - dx * dx - dy * dy;
    if t <= 0.0 {
        return 0.0;
    }
    let mut h = (gi as u32).wrapping_mul(0x27d4_eb2d)
        ^ (gj as u32).wrapping_mul(0x1656_67b1)
        ^ seed.wrapping_mul(0x9e37_79b9);
    h = (h ^ (h >> 15)).wrapping_mul(0x85eb_ca6b);
    let [gx, gy] = GRAD2[((h >> 24) & 15) as usize];
    let t2 = t * t;
    t2 * t2 * (gx * dx + gy * dy)
}

/// Multi-octave Fractal Brownian Motion noise in `0.0..=1.0`.
pub fn fbm2d(x: f32, y: f32, octaves: i32, lacunarity: f32, gain: f32, seed: u32) -> f32 {
    let octs = octaves.clamp(1, 8);
    let lac = clamp_finite(lacunarity, 1.05, 4.0);
    let g = clamp_finite(gain, 0.05, 0.95);
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut sum = 0.0;
    let mut norm = 0.0;
    for o in 0..octs {
        let n = simplex2d(x * freq, y * freq, seed.wrapping_add((o as u32).wrapping_mul(31)));
        sum += n * amp;
        norm += amp;
        freq *= lac;
        amp *= g;
    }
    clamp_finite(sum / norm.max(1e-6), 0.0, 1.0)
}

/// Cellular Worley / Voronoi noise (`f1`, `edge`, `smooth_f1`) in `0.0..=1.0`.
pub fn worley2d(x: f32, y: f32, jitter: f32, mode: &str, seed: u32) -> f32 {
    let ix = x.floor() as i32;
    let iy = y.floor() as i32;
    let fx = x - (ix as f32);
    let fy = y - (iy as f32);
    let jit = clamp_finite(jitter, 0.0, 1.0);
    let is_smooth = mode == "smooth_f1";
    let is_edge = mode == "edge";

    let mut f1_sq = 64.0f32;
    let mut f2_sq = 64.0f32;
    let mut smooth_acc = 0.0f32;

    for dy in -1..=1 {
        for dx in -1..=1 {
            let rnd = hash2(ix + dx, iy + dy, seed);
            let px = (dx as f32) + 0.5 + (rnd[0] - 0.5) * jit - fx;
            let py = (dy as f32) + 0.5 + (rnd[1] - 0.5) * jit - fy;
            let d_sq = px * px + py * py;
            if d_sq < f1_sq {
                f2_sq = f1_sq;
                f1_sq = d_sq;
            } else if d_sq < f2_sq {
                f2_sq = d_sq;
            }
            if is_smooth {
                smooth_acc += (-14.0 * d_sq.sqrt()).exp();
            }
        }
    }

    if is_edge {
        clamp_finite((f2_sq.sqrt() - f1_sq.sqrt()) * 1.35, 0.0, 1.0)
    } else if is_smooth {
        clamp_finite(-(smooth_acc.max(1e-6).ln()) / 14.0, 0.0, 1.0)
    } else {
        clamp_finite(f1_sq.sqrt(), 0.0, 1.0)
    }
}

/// Ridged multifractal noise with sharp creases in `0.0..=1.0`.
pub fn ridged2d(x: f32, y: f32, octaves: i32, sharpness: f32, seed: u32) -> f32 {
    let octs = octaves.clamp(1, 8);
    let sharp = clamp_finite(sharpness, 0.5, 6.0);
    let mut amp = 0.55;
    let mut freq = 1.0;
    let mut sum = 0.0;
    let mut norm = 0.0;
    let mut weight = 1.0;
    for o in 0..octs {
        let n = simplex2d(x * freq, y * freq, seed.wrapping_add((o as u32).wrapping_mul(47)));
        let ridge = (1.0 - (n * 2.0 - 1.0).abs()).clamp(0.0, 1.0).powf(sharp);
        let signal = ridge * weight;
        weight = (signal * 1.8).clamp(0.15, 1.0);
        sum += signal * amp;
        norm += amp;
        freq *= 2.07;
        amp *= 0.5;
    }
    clamp_finite(sum / norm.max(1e-6), 0.0, 1.0)
}

/// Evaluate a sorted or unsorted multi-stop color ramp at `t` in `0.0..=1.0`.
pub fn eval_color_ramp(stops: &[ColorStop], t: f32) -> [f32; 4] {
    if stops.is_empty() {
        let c = clamp_finite(t, 0.0, 1.0);
        return [c, c, c, 1.0];
    }
    let x = clamp_finite(t, 0.0, 1.0);
    let mut left = &stops[0];
    let mut right = &stops[stops.len() - 1];

    for stop in stops {
        if stop.pos <= x && stop.pos >= left.pos {
            left = stop;
        }
        if stop.pos >= x && (stop.pos <= right.pos || right.pos < x) {
            right = stop;
        }
    }

    if x <= left.pos || (right.pos - left.pos).abs() < 1e-6 {
        return left.color;
    }
    if x >= right.pos {
        return right.color;
    }
    let f = clamp_finite((x - left.pos) / (right.pos - left.pos), 0.0, 1.0);
    [
        left.color[0] + (right.color[0] - left.color[0]) * f,
        left.color[1] + (right.color[1] - left.color[1]) * f,
        left.color[2] + (right.color[2] - left.color[2]) * f,
        left.color[3] + (right.color[3] - left.color[3]) * f,
    ]
}
