//! Procedural color, math, PBR height-to-normal/AO, Sobel edge, and separable blur nodes.

use std::sync::Arc;

use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSliceMut};

use crate::graph::{NodeData, NodeKind};
use crate::nodes::{
    eval_color_ramp, input_scalar, param_bool, param_choice, param_f32, param_i32, param_ramp,
};
use crate::types::{EvalContext, ImageBuffer, MaskBuffer, SocketValue, clamp_finite, rgba_luma, sanitize_f32};

pub fn eval_filter(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    match node.kind {
        NodeKind::ColorRamp => eval_color_ramp_node(node, inputs, ctx),
        NodeKind::Levels => eval_levels(node, inputs, ctx),
        NodeKind::HsvAdjust => eval_hsv_adjust(node, inputs, ctx),
        NodeKind::Blend => eval_blend(node, inputs, ctx),
        NodeKind::MathOp => eval_math_op(node, inputs),
        NodeKind::NormalFromHeight => eval_normal_from_height(node, inputs, ctx),
        NodeKind::AmbientOcclusionFromHeight => eval_ao_from_height(node, inputs, ctx),
        NodeKind::EdgeDetectSobel => eval_edge_sobel(node, inputs, ctx),
        _ => eval_separable_blur(node, inputs, ctx),
    }
}

fn input_image_or_gray(inputs: &[Option<SocketValue>], slot: usize, ctx: EvalContext, val: f32) -> Arc<ImageBuffer> {
    inputs
        .get(slot)
        .and_then(Option::as_ref)
        .map(|v| v.as_image(ctx.width, ctx.height))
        .unwrap_or_else(|| Arc::new(ImageBuffer::new_filled(ctx.width, ctx.height, [val, val, val, 1.0])))
}

fn input_mask_or_fill(inputs: &[Option<SocketValue>], slot: usize, ctx: EvalContext, val: f32) -> Arc<MaskBuffer> {
    inputs
        .get(slot)
        .and_then(Option::as_ref)
        .map(|v| v.as_mask(ctx.width, ctx.height))
        .unwrap_or_else(|| Arc::new(MaskBuffer::new_filled(ctx.width, ctx.height, val)))
}

fn eval_color_ramp_node(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let stops = param_ramp(node, "stops");
    let mask = input_mask_or_fill(inputs, 0, ctx, 0.5);
    let img = ImageBuffer::from_fn_parallel(ctx.width, ctx.height, |x, y, _, _| {
        let t = mask.get_clamped(x as i32, y as i32);
        eval_color_ramp(&stops, t)
    });
    vec![SocketValue::Image(Arc::new(img))]
}

fn eval_levels(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let in_black = param_f32(node, "in_black", 0.05).clamp(0.0, 0.98);
    let in_white = param_f32(node, "in_white", 0.95).clamp(in_black + 0.01, 1.0);
    let gamma = param_f32(node, "gamma", 1.0).clamp(0.1, 6.0);
    let inv_gamma = 1.0 / gamma;
    let inv_range = 1.0 / (in_white - in_black).max(1e-4);
    let src = input_image_or_gray(inputs, 0, ctx, 0.5);

    let img = ImageBuffer::from_fn_parallel(ctx.width, ctx.height, |x, y, _, _| {
        let c = src.get_clamped(x as i32, y as i32);
        let map = |ch: f32| clamp_finite((ch - in_black) * inv_range, 0.0, 1.0).powf(inv_gamma);
        [map(c[0]), map(c[1]), map(c[2]), c[3]]
    });
    let mask = Arc::new(img.to_mask());
    vec![SocketValue::Image(Arc::new(img)), SocketValue::Mask(mask)]
}

fn eval_hsv_adjust(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let hue_shift = param_f32(node, "hue_shift", 0.0) + input_scalar(inputs, 1, 0.0) * 0.25;
    let sat_mul = param_f32(node, "saturation", 1.15).clamp(0.0, 4.0);
    let val_mul = param_f32(node, "value", 1.0).clamp(0.0, 4.0);
    let src = input_image_or_gray(inputs, 0, ctx, 0.5);

    let img = ImageBuffer::from_fn_parallel(ctx.width, ctx.height, |x, y, _, _| {
        let c = src.get_clamped(x as i32, y as i32);
        let [h, s, v] = rgb_to_hsv(c[0], c[1], c[2]);
        let nh = (h + hue_shift).rem_euclid(1.0);
        let ns = clamp_finite(s * sat_mul, 0.0, 1.0);
        let nv = clamp_finite(v * val_mul, 0.0, 1.0);
        let [r, g, b] = hsv_to_rgb(nh, ns, nv);
        [r, g, b, c[3]]
    });
    vec![SocketValue::Image(Arc::new(img))]
}

#[derive(Clone, Copy)]
enum BlendMode {
    Normal,
    Add,
    Multiply,
    Screen,
    Overlay,
    SoftLight,
    Difference,
}

impl BlendMode {
    fn from_str(raw: &str) -> Self {
        match raw {
            "add" => Self::Add,
            "multiply" => Self::Multiply,
            "screen" => Self::Screen,
            "overlay" => Self::Overlay,
            "soft_light" => Self::SoftLight,
            "difference" => Self::Difference,
            _ => Self::Normal,
        }
    }
}

fn eval_blend(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let mode = BlendMode::from_str(param_choice(node, "mode", "overlay"));
    let opacity = param_f32(node, "opacity", 0.75).clamp(0.0, 1.0);
    let base = input_image_or_gray(inputs, 0, ctx, 0.2);
    let top = input_image_or_gray(inputs, 1, ctx, 0.8);
    let mask = input_mask_or_fill(inputs, 2, ctx, 1.0);

    let img = ImageBuffer::from_fn_parallel(ctx.width, ctx.height, |x, y, _, _| {
        let a = base.get_clamped(x as i32, y as i32);
        let b = top.get_clamped(x as i32, y as i32);
        let m = clamp_finite(mask.get_clamped(x as i32, y as i32) * opacity, 0.0, 1.0);
        let mut out = [0.0f32; 4];
        for i in 0..3 {
            let blended = blend_channel(mode, a[i], b[i]);
            out[i] = clamp_finite(a[i] + (blended - a[i]) * m, 0.0, 1.0);
        }
        out[3] = clamp_finite(a[3].max(b[3] * m), 0.0, 1.0);
        out
    });
    vec![SocketValue::Image(Arc::new(img))]
}

#[inline]
fn blend_channel(mode: BlendMode, a: f32, b: f32) -> f32 {
    match mode {
        BlendMode::Add => (a + b).clamp(0.0, 1.0),
        BlendMode::Multiply => a * b,
        BlendMode::Screen => 1.0 - (1.0 - a) * (1.0 - b),
        BlendMode::Overlay => {
            if a < 0.5 { 2.0 * a * b } else { 1.0 - 2.0 * (1.0 - a) * (1.0 - b) }
        }
        BlendMode::SoftLight => (1.0 - 2.0 * b) * a * a + 2.0 * b * a,
        BlendMode::Difference => (a - b).abs(),
        BlendMode::Normal => b,
    }
}

fn eval_math_op(node: &NodeData, inputs: &[Option<SocketValue>]) -> Vec<SocketValue> {
    let op = param_choice(node, "op", "mul");
    let a = input_scalar(inputs, 0, 0.5);
    let b_def = param_f32(node, "b_default", 1.0);
    let b = input_scalar(inputs, 1, b_def);
    let res = match op {
        "add" => a + b,
        "sub" => a - b,
        "div" => {
            if b.abs() < 1e-6 { 0.0 } else { a / b }
        }
        "pow" => a.max(0.0).powf(clamp_finite(b, -8.0, 8.0)),
        "sin" => (a * b).sin(),
        "cos" => (a * b).cos(),
        "abs" => a.abs(),
        "fract" => a.fract(),
        "smoothstep" => {
            let t = clamp_finite(a / b.abs().max(1e-4), 0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        }
        _ => a * b,
    };
    vec![SocketValue::Scalar(sanitize_f32(res, 0.0))]
}

/// Convert a height [`MaskBuffer`] into a unit-length tangent-space PBR normal map.
pub fn height_to_normal_map(height: &MaskBuffer, strength: f32, invert_y: bool) -> ImageBuffer {
    let s = clamp_finite(strength, 0.05, 32.0);
    let y_sign = if invert_y { -1.0 } else { 1.0 };
    ImageBuffer::from_fn_parallel(height.width, height.height, |x, y, _, _| {
        let ix = x as i32;
        let iy = y as i32;
        let tl = height.get_clamped(ix - 1, iy - 1);
        let t = height.get_clamped(ix, iy - 1);
        let tr = height.get_clamped(ix + 1, iy - 1);
        let l = height.get_clamped(ix - 1, iy);
        let r = height.get_clamped(ix + 1, iy);
        let bl = height.get_clamped(ix - 1, iy + 1);
        let b = height.get_clamped(ix, iy + 1);
        let br = height.get_clamped(ix + 1, iy + 1);

        let dx = (tr + 2.0 * r + br) - (tl + 2.0 * l + bl);
        let dy = (bl + 2.0 * b + br) - (tl + 2.0 * t + tr);
        let nx = -dx * s;
        let ny = -dy * s * y_sign;
        let nz = 1.0f32;
        let inv_len = 1.0 / (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
        [
            clamp_finite(nx * inv_len * 0.5 + 0.5, 0.0, 1.0),
            clamp_finite(ny * inv_len * 0.5 + 0.5, 0.0, 1.0),
            clamp_finite(nz * inv_len * 0.5 + 0.5, 0.0, 1.0),
            1.0,
        ]
    })
}

fn eval_normal_from_height(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let strength = param_f32(node, "strength", 3.0);
    let invert_y = param_bool(node, "invert_y", false);
    let height = input_mask_or_fill(inputs, 0, ctx, 0.5);
    let normal = height_to_normal_map(&height, strength, invert_y);
    vec![SocketValue::Image(Arc::new(normal))]
}

fn eval_ao_from_height(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let radius = param_f32(node, "radius", 6.0).clamp(1.0, 24.0);
    let intensity = param_f32(node, "intensity", 1.4).clamp(0.1, 6.0);
    let height = input_mask_or_fill(inputs, 0, ctx, 0.5);
    const DIRS: [(f32, f32); 8] = [
        (1.0, 0.0),
        (0.707_106_8, 0.707_106_8),
        (0.0, 1.0),
        (-0.707_106_8, 0.707_106_8),
        (-1.0, 0.0),
        (-0.707_106_8, -0.707_106_8),
        (0.0, -1.0),
        (0.707_106_8, -0.707_106_8),
    ];

    let mask = MaskBuffer::from_fn_parallel(ctx.width, ctx.height, |x, y, _, _| {
        let center = height.get_clamped(x as i32, y as i32);
        let mut occ = 0.0f32;
        for &(dx, dy) in &DIRS {
            let s1 = height.get_clamped(x as i32 + (dx * radius * 0.5).round() as i32, y as i32 + (dy * radius * 0.5).round() as i32);
            let s2 = height.get_clamped(x as i32 + (dx * radius).round() as i32, y as i32 + (dy * radius).round() as i32);
            occ += (s1 - center).max(0.0) * 0.65 + (s2 - center).max(0.0) * 0.35;
        }
        clamp_finite(1.0 - (occ * 0.25 * intensity), 0.0, 1.0)
    });
    let img = Arc::new(mask.to_image());
    vec![SocketValue::Mask(Arc::new(mask)), SocketValue::Image(img)]
}

fn eval_edge_sobel(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let gain = param_f32(node, "gain", 2.2).clamp(0.1, 16.0);
    let threshold = param_f32(node, "threshold", 0.08).clamp(0.0, 0.99);
    let src = input_image_or_gray(inputs, 0, ctx, 0.5);

    let mask = MaskBuffer::from_fn_parallel(ctx.width, ctx.height, |x, y, _, _| {
        let ix = x as i32;
        let iy = y as i32;
        let lum = |ox: i32, oy: i32| rgba_luma(src.get_clamped(ix + ox, iy + oy));
        let gx = -lum(-1, -1) + lum(1, -1) - 2.0 * lum(-1, 0) + 2.0 * lum(1, 0) - lum(-1, 1) + lum(1, 1);
        let gy = -lum(-1, -1) - 2.0 * lum(0, -1) - lum(1, -1) + lum(-1, 1) + 2.0 * lum(0, 1) + lum(1, 1);
        let mag = (gx * gx + gy * gy).sqrt() * gain;
        clamp_finite((mag - threshold) / (1.0 - threshold).max(1e-4), 0.0, 1.0)
    });
    let img = Arc::new(mask.to_image());
    vec![SocketValue::Mask(Arc::new(mask)), SocketValue::Image(img)]
}

fn eval_separable_blur(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let radius = param_i32(node, "radius", 4).clamp(0, 32);
    let src = input_image_or_gray(inputs, 0, ctx, 0.5);
    if radius == 0 {
        return vec![SocketValue::Image(src)];
    }

    let sigma = (radius as f32 * 0.45).max(0.6);
    let inv_two_sq = 1.0 / (2.0 * sigma * sigma);
    let mut weights = Vec::with_capacity((radius * 2 + 1) as usize);
    let mut w_sum = 0.0f32;
    for i in -radius..=radius {
        let w = (-((i * i) as f32) * inv_two_sq).exp();
        weights.push(w);
        w_sum += w;
    }
    let inv_sum = 1.0 / w_sum.max(1e-6);
    for w in &mut weights {
        *w *= inv_sum;
    }

    // Pass 1: Horizontal
    let horiz = ImageBuffer::from_fn_parallel(ctx.width, ctx.height, |x, y, _, _| {
        let mut acc = [0.0f32; 4];
        for (idx, &w) in weights.iter().enumerate() {
            let ox = idx as i32 - radius;
            let c = src.get_clamped(x as i32 + ox, y as i32);
            for ch in 0..4 {
                acc[ch] += c[ch] * w;
            }
        }
        acc
    });

    // Pass 2: Vertical (row-major outer `oy` sweep per output row for sequential L1 cache access)
    let w = horiz.width as usize;
    let h = horiz.height as usize;
    let h_max = (horiz.height as i32) - 1;
    let mut out_pixels = vec![[0.0f32; 4]; w.saturating_mul(h)];
    out_pixels.par_chunks_mut(w).enumerate().for_each(|(y, dst_row)| {
        let yi = y as i32;
        for (idx, &wt) in weights.iter().enumerate() {
            let sy = (yi + idx as i32 - radius).clamp(0, h_max) as usize;
            let src_off = sy * w;
            if let Some(src_row) = horiz.pixels.get(src_off..src_off + w) {
                for (dst, src_px) in dst_row.iter_mut().zip(src_row.iter()) {
                    dst[0] += src_px[0] * wt;
                    dst[1] += src_px[1] * wt;
                    dst[2] += src_px[2] * wt;
                    dst[3] += src_px[3] * wt;
                }
            }
        }
    });
    let blurred = ImageBuffer { width: horiz.width, height: horiz.height, pixels: out_pixels };
    vec![SocketValue::Image(Arc::new(blurred))]
}

fn rgb_to_hsv(r: f32, g: f32, b: f32) -> [f32; 3] {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let d = max - min;
    let h = if d < 1e-6 {
        0.0
    } else if (max - r).abs() < 1e-6 {
        ((g - b) / d).rem_euclid(6.0) / 6.0
    } else if (max - g).abs() < 1e-6 {
        ((b - r) / d + 2.0) / 6.0
    } else {
        ((r - g) / d + 4.0) / 6.0
    };
    let s = if max < 1e-6 { 0.0 } else { d / max };
    [h, s, max]
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let h6 = h.rem_euclid(1.0) * 6.0;
    let i = h6.floor() as i32;
    let f = h6 - (i as f32);
    let p = v * (1.0 - s);
    let q = v * (1.0 - f * s);
    let t = v * (1.0 - (1.0 - f) * s);
    match i.rem_euclid(6) {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}
