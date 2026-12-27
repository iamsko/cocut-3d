//! Spatial UV transforms, stylization filters, reroute, and final output nodes.

use std::sync::Arc;

use crate::graph::{NodeData, NodeKind};
use crate::nodes::{fbm2d, input_scalar, param_bool, param_color, param_f32, param_i32};
use crate::types::{EvalContext, ImageBuffer, MaskBuffer, SocketValue, clamp_finite, rgba_luma};

pub fn eval_transform_or_output(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    match node.kind {
        NodeKind::DomainWarp => eval_domain_warp(node, inputs, ctx),
        NodeKind::Displace => eval_displace(node, inputs, ctx),
        NodeKind::KaleidoscopeMirror => eval_kaleidoscope(node, inputs, ctx),
        NodeKind::TileRepeat => eval_tile_repeat(node, inputs, ctx),
        NodeKind::Pixelate => eval_pixelate(node, inputs, ctx),
        NodeKind::ChromaticSplit => eval_chromatic_split(node, inputs, ctx),
        NodeKind::HalftonePattern => eval_halftone(node, inputs, ctx),
        NodeKind::FeedbackTrail => eval_feedback_trail(node, inputs, ctx),
        NodeKind::Reroute => eval_reroute(inputs, ctx),
        NodeKind::ImageOutput => eval_image_output(node, inputs, ctx),
        NodeKind::PbrMaterialOutput => eval_pbr_output(inputs, ctx),
        _ => eval_wgsl_output(inputs, ctx),
    }
}

fn input_image(inputs: &[Option<SocketValue>], slot: usize, ctx: EvalContext) -> Arc<ImageBuffer> {
    inputs
        .get(slot)
        .and_then(Option::as_ref)
        .map(|v| v.as_image(ctx.width, ctx.height))
        .unwrap_or_else(|| Arc::new(ImageBuffer::new_filled(ctx.width, ctx.height, [0.15, 0.17, 0.22, 1.0])))
}

fn eval_domain_warp(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let strength = param_f32(node, "strength", 0.14).clamp(0.0, 1.0);
    let freq = param_f32(node, "frequency", 3.5).clamp(0.2, 32.0);
    let phase = input_scalar(inputs, 2, 0.0);
    let src = input_image(inputs, 0, ctx);
    let warp_mask = inputs
        .get(1)
        .and_then(Option::as_ref)
        .map(|v| v.as_mask(ctx.width, ctx.height));
    let seed = 73u32.wrapping_add(ctx.seed_offset);

    let img = ImageBuffer::from_fn_parallel(ctx.width, ctx.height, |_, _, u, v| {
        let (wx, wy) = if let Some(ref field) = warp_mask {
            let a = field.sample_bilinear(u, v, true) - 0.5;
            let b = field.sample_bilinear(u + 0.19, v + 0.31, true) - 0.5;
            (a, b)
        } else {
            let a = fbm2d(u * freq + phase * 0.4, v * freq, 4, 2.0, 0.5, seed) - 0.5;
            let b = fbm2d(u * freq + 5.2, v * freq + 1.3 - phase * 0.35, 4, 2.0, 0.5, seed + 17) - 0.5;
            (a, b)
        };
        src.sample_bilinear(u + wx * strength, v + wy * strength, true)
    });
    vec![SocketValue::Image(Arc::new(img))]
}

fn eval_displace(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let ax = param_f32(node, "amount_x", 0.08).clamp(-1.0, 1.0);
    let ay = param_f32(node, "amount_y", 0.03).clamp(-1.0, 1.0);
    let src = input_image(inputs, 0, ctx);
    let height = inputs
        .get(1)
        .and_then(Option::as_ref)
        .map(|v| v.as_mask(ctx.width, ctx.height));

    let img = ImageBuffer::from_fn_parallel(ctx.width, ctx.height, |x, y, u, v| {
        let h = height.as_ref().map_or(0.0, |m| m.get_clamped(x as i32, y as i32) - 0.5);
        src.sample_bilinear(u + h * ax, v + h * ay, true)
    });
    vec![SocketValue::Image(Arc::new(img))]
}

fn eval_kaleidoscope(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let segments = param_i32(node, "segments", 8).clamp(2, 32) as f32;
    let rot = param_f32(node, "rotation", 0.0) + input_scalar(inputs, 1, 0.0) * 0.5;
    let zoom = param_f32(node, "zoom", 1.0).clamp(0.15, 6.0);
    let src = input_image(inputs, 0, ctx);
    let sector = std::f32::consts::TAU / segments;

    let img = ImageBuffer::from_fn_parallel(ctx.width, ctx.height, |_, _, u, v| {
        let dx = (u - 0.5) / zoom;
        let dy = (v - 0.5) / zoom;
        let r = (dx * dx + dy * dy).sqrt();
        let mut a = (dy.atan2(dx) + rot).rem_euclid(sector);
        if a > sector * 0.5 {
            a = sector - a;
        }
        let su = 0.5 + r * a.cos();
        let sv = 0.5 + r * a.sin();
        src.sample_bilinear(su, sv, true)
    });
    vec![SocketValue::Image(Arc::new(img))]
}

fn eval_tile_repeat(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let rx = param_f32(node, "repeat_x", 3.0).clamp(0.5, 32.0);
    let ry = param_f32(node, "repeat_y", 3.0).clamp(0.5, 32.0);
    let mirror = param_bool(node, "mirror", false);
    let src = input_image(inputs, 0, ctx);

    let img = ImageBuffer::from_fn_parallel(ctx.width, ctx.height, |_, _, u, v| {
        let tx = u * rx;
        let ty = v * ry;
        let su = if mirror && (tx.floor() as i32).rem_euclid(2) != 0 { 1.0 - tx.fract() } else { tx.fract() };
        let sv = if mirror && (ty.floor() as i32).rem_euclid(2) != 0 { 1.0 - ty.fract() } else { ty.fract() };
        src.sample_bilinear(su, sv, true)
    });
    vec![SocketValue::Image(Arc::new(img))]
}

fn eval_pixelate(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let cells = param_f32(node, "cells", 40.0).clamp(2.0, 512.0);
    let src = input_image(inputs, 0, ctx);
    let inv = 1.0 / cells;

    let img = ImageBuffer::from_fn_parallel(ctx.width, ctx.height, |_, _, u, v| {
        let su = ((u * cells).floor() + 0.5) * inv;
        let sv = ((v * cells).floor() + 0.5) * inv;
        src.sample_bilinear(su, sv, false)
    });
    vec![SocketValue::Image(Arc::new(img))]
}

fn eval_chromatic_split(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let base_amt = param_f32(node, "amount", 0.015).clamp(0.0, 0.25);
    let mod_amt = input_scalar(inputs, 1, 0.0);
    let amt = (base_amt + mod_amt * 0.02).clamp(0.0, 0.25);
    let angle = param_f32(node, "angle", 0.0).to_radians();
    let (sin_a, cos_a) = angle.sin_cos();
    let src = input_image(inputs, 0, ctx);

    let img = ImageBuffer::from_fn_parallel(ctx.width, ctx.height, |_, _, u, v| {
        let dx = cos_a * amt;
        let dy = sin_a * amt;
        let cr = src.sample_bilinear(u + dx, v + dy, true);
        let cg = src.sample_bilinear(u, v, true);
        let cb = src.sample_bilinear(u - dx, v - dy, true);
        [cr[0], cg[1], cb[2], cg[3]]
    });
    vec![SocketValue::Image(Arc::new(img))]
}

fn eval_halftone(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let freq = param_f32(node, "frequency", 36.0).clamp(4.0, 200.0);
    let angle = param_f32(node, "angle", 30.0).to_radians();
    let ink = param_color(node, "ink", [0.06, 0.07, 0.10, 1.0]);
    let paper = param_color(node, "paper", [0.95, 0.92, 0.84, 1.0]);
    let (sin_a, cos_a) = angle.sin_cos();
    let src = input_image(inputs, 0, ctx);

    let mask = MaskBuffer::from_fn_parallel(ctx.width, ctx.height, |x, y, u, v| {
        let luma = rgba_luma(src.get_clamped(x as i32, y as i32));
        let rx = (u * cos_a - v * sin_a) * freq;
        let ry = (u * sin_a + v * cos_a) * freq;
        let fx = rx.fract() - 0.5;
        let fy = ry.fract() - 0.5;
        let dist = (fx * fx + fy * fy).sqrt();
        let dot_r = (1.0 - luma).clamp(0.0, 1.0).sqrt() * 0.52;
        let t = clamp_finite((dot_r - dist) * 14.0 + 0.5, 0.0, 1.0);
        t
    });
    let img = ImageBuffer::from_fn_parallel(ctx.width, ctx.height, |x, y, _, _| {
        let dot = mask.get_clamped(x as i32, y as i32);
        [
            paper[0] + (ink[0] - paper[0]) * dot,
            paper[1] + (ink[1] - paper[1]) * dot,
            paper[2] + (ink[2] - paper[2]) * dot,
            1.0,
        ]
    });
    vec![SocketValue::Image(Arc::new(img)), SocketValue::Mask(Arc::new(mask))]
}

fn eval_feedback_trail(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let decay = param_f32(node, "decay", 0.72).clamp(0.05, 0.98);
    let step_zoom = param_f32(node, "zoom", 1.04).clamp(0.85, 1.25);
    let echoes = param_i32(node, "echoes", 5).clamp(1, 10) as usize;
    let pulse = input_scalar(inputs, 1, 0.0);
    let src = input_image(inputs, 0, ctx);
    let rot_step = 0.04 + pulse * 0.06;

    // Precompute per-echo rotation, inverse scale, and weight once outside the pixel loop.
    let mut echo_lut = [(0.0f32, 1.0f32, 1.0f32, 0.0f32); 10];
    let mut weight = 1.0f32;
    let mut w_sum = 0.0f32;
    let mut scale = 1.0f32;
    for (step, slot) in echo_lut.iter_mut().enumerate().take(echoes) {
        let (s, c) = ((step as f32) * rot_step).sin_cos();
        *slot = (s, c, 1.0 / scale.max(1e-4), weight);
        w_sum += weight;
        weight *= decay;
        scale *= step_zoom;
    }
    let inv_w_sum = 1.0 / w_sum.max(1e-6);

    let img = ImageBuffer::from_fn_parallel(ctx.width, ctx.height, |_, _, u, v| {
        let mut acc = [0.0f32; 4];
        let du = u - 0.5;
        let dv = v - 0.5;
        for &(s, c, inv_scale, w) in echo_lut.iter().take(echoes) {
            let dx = du * inv_scale;
            let dy = dv * inv_scale;
            let su = 0.5 + dx * c - dy * s;
            let sv = 0.5 + dx * s + dy * c;
            let sample = src.sample_bilinear(su, sv, true);
            for ch in 0..4 {
                acc[ch] += sample[ch] * w;
            }
        }
        [
            clamp_finite(acc[0] * inv_w_sum, 0.0, 1.0),
            clamp_finite(acc[1] * inv_w_sum, 0.0, 1.0),
            clamp_finite(acc[2] * inv_w_sum, 0.0, 1.0),
            clamp_finite(acc[3] * inv_w_sum, 0.0, 1.0),
        ]
    });
    vec![SocketValue::Image(Arc::new(img))]
}

fn eval_reroute(inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    if let Some(Some(val)) = inputs.first() {
        vec![val.clone()]
    } else {
        vec![SocketValue::Image(Arc::new(ImageBuffer::new_filled(ctx.width, ctx.height, [0.0, 0.0, 0.0, 1.0])))]
    }
}

fn eval_image_output(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let exposure = param_f32(node, "exposure", 1.0).clamp(0.05, 8.0);
    let src = input_image(inputs, 0, ctx);
    let alpha = inputs.get(1).and_then(Option::as_ref).map(|v| v.as_mask(ctx.width, ctx.height));
    if (exposure - 1.0).abs() < 1e-4 && alpha.is_none() {
        return vec![SocketValue::Image(src)];
    }
    let img = ImageBuffer::from_fn_parallel(ctx.width, ctx.height, |x, y, _, _| {
        let c = src.get_clamped(x as i32, y as i32);
        let a = alpha.as_ref().map_or(c[3], |m| clamp_finite(m.get_clamped(x as i32, y as i32), 0.0, 1.0));
        [
            clamp_finite(c[0] * exposure, 0.0, 1.0),
            clamp_finite(c[1] * exposure, 0.0, 1.0),
            clamp_finite(c[2] * exposure, 0.0, 1.0),
            a,
        ]
    });
    vec![SocketValue::Image(Arc::new(img))]
}

fn eval_pbr_output(inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let albedo = input_image(inputs, 0, ctx);
    vec![SocketValue::Image(albedo)]
}

fn eval_wgsl_output(inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let src = input_image(inputs, 0, ctx);
    vec![SocketValue::Image(src)]
}
