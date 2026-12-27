//! Procedural generator nodes (noise, Voronoi, ridged, gradients, tiles, reaction-diffusion,
//! curl fluid advection, audio FFT, time drive, radial waves).

use std::sync::Arc;

use crate::graph::{NodeData, NodeKind};
use crate::nodes::{
    fbm2d, hash2, input_scalar, param_choice, param_color, param_f32, param_i32, ridged2d, simplex2d, worley2d,
};
use crate::types::{EvalContext, ImageBuffer, MaskBuffer, SocketValue, clamp_finite};

pub fn eval_generator(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    match node.kind {
        NodeKind::SimplexNoise => eval_simplex(node, inputs, ctx),
        NodeKind::FbmNoise => eval_fbm(node, inputs, ctx),
        NodeKind::WorleyVoronoi => eval_worley(node, inputs, ctx),
        NodeKind::RidgedMultifractal => eval_ridged(node, inputs, ctx),
        NodeKind::Gradient => eval_gradient(node, ctx),
        NodeKind::Checker => eval_checker(node, ctx),
        NodeKind::BrickTile => eval_brick_tile(node, ctx),
        NodeKind::TruchetTiles => eval_truchet(node, inputs, ctx),
        NodeKind::ReactionDiffusion => eval_reaction_diffusion(node, inputs, ctx),
        NodeKind::CurlFluidAdvect => eval_curl_fluid(node, inputs, ctx),
        NodeKind::AudioFftBand => eval_audio_fft(node, ctx),
        NodeKind::TimeDrive => eval_time_drive(node, ctx),
        _ => eval_radial_wave(node, inputs, ctx),
    }
}

fn mask_and_image_outputs(mask: MaskBuffer) -> Vec<SocketValue> {
    let img = Arc::new(mask.to_image());
    vec![SocketValue::Mask(Arc::new(mask)), SocketValue::Image(img)]
}

fn eval_simplex(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let scale = param_f32(node, "scale", 6.0).clamp(0.1, 128.0);
    let seed = (param_f32(node, "seed", 1.0).max(0.0) as u32).wrapping_add(ctx.seed_offset);
    let contrast = param_f32(node, "contrast", 1.0).clamp(0.1, 6.0);
    let phase = input_scalar(inputs, 0, 0.0);

    let mask = MaskBuffer::from_fn_parallel(ctx.width, ctx.height, |_, _, u, v| {
        let n = simplex2d(u * scale + phase * 0.7, v * scale + phase * 0.4, seed);
        clamp_finite((n - 0.5) * contrast + 0.5, 0.0, 1.0)
    });
    mask_and_image_outputs(mask)
}

fn eval_fbm(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let scale = param_f32(node, "scale", 4.5).clamp(0.1, 128.0);
    let octaves = param_i32(node, "octaves", 5).clamp(1, 8);
    let lac = param_f32(node, "lacunarity", 2.05);
    let gain = param_f32(node, "gain", 0.5);
    let seed = (param_f32(node, "seed", 7.0).max(0.0) as u32).wrapping_add(ctx.seed_offset);
    let phase = input_scalar(inputs, 0, 0.0);

    let mask = MaskBuffer::from_fn_parallel(ctx.width, ctx.height, |_, _, u, v| {
        fbm2d(u * scale + phase * 0.5, v * scale + phase * 0.35, octaves, lac, gain, seed)
    });
    mask_and_image_outputs(mask)
}

fn eval_worley(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let scale = param_f32(node, "scale", 6.0).clamp(0.25, 96.0);
    let jitter = param_f32(node, "jitter", 0.9);
    let metric = param_choice(node, "metric", "f1").to_string();
    let seed = (param_f32(node, "seed", 13.0).max(0.0) as u32).wrapping_add(ctx.seed_offset);
    let phase = input_scalar(inputs, 0, 0.0);

    let mask = MaskBuffer::from_fn_parallel(ctx.width, ctx.height, |_, _, u, v| {
        worley2d(u * scale + phase * 0.6, v * scale + phase * 0.45, jitter, &metric, seed)
    });
    mask_and_image_outputs(mask)
}

fn eval_ridged(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let scale = param_f32(node, "scale", 4.0).clamp(0.1, 64.0);
    let octaves = param_i32(node, "octaves", 5).clamp(1, 8);
    let sharpness = param_f32(node, "sharpness", 2.0);
    let seed = (param_f32(node, "seed", 21.0).max(0.0) as u32).wrapping_add(ctx.seed_offset);
    let phase = input_scalar(inputs, 0, 0.0);

    let mask = MaskBuffer::from_fn_parallel(ctx.width, ctx.height, |_, _, u, v| {
        ridged2d(u * scale + phase * 0.4, v * scale - phase * 0.3, octaves, sharpness, seed)
    });
    mask_and_image_outputs(mask)
}

fn eval_gradient(node: &NodeData, ctx: EvalContext) -> Vec<SocketValue> {
    let mode = param_choice(node, "mode", "linear").to_string();
    let angle = param_f32(node, "angle", 0.0).to_radians();
    let ca = param_color(node, "color_a", [0.06, 0.08, 0.14, 1.0]);
    let cb = param_color(node, "color_b", [0.85, 0.90, 0.96, 1.0]);
    let (sin_a, cos_a) = angle.sin_cos();

    let mask = MaskBuffer::from_fn_parallel(ctx.width, ctx.height, |_, _, u, v| {
        let dx = u - 0.5;
        let dy = v - 0.5;
        let t = match mode.as_str() {
            "radial" => 1.0 - (dx * dx + dy * dy).sqrt() * 1.414_213_5,
            "angular" => (dy.atan2(dx) + std::f32::consts::PI) / std::f32::consts::TAU,
            "diamond" => 1.0 - (dx.abs() + dy.abs()) * 1.4,
            _ => dx * cos_a + dy * sin_a + 0.5,
        };
        clamp_finite(t, 0.0, 1.0)
    });
    let img = ImageBuffer::from_fn_parallel(ctx.width, ctx.height, |x, y, _, _| {
        let t = mask.get_clamped(x as i32, y as i32);
        [
            ca[0] + (cb[0] - ca[0]) * t,
            ca[1] + (cb[1] - ca[1]) * t,
            ca[2] + (cb[2] - ca[2]) * t,
            ca[3] + (cb[3] - ca[3]) * t,
        ]
    });
    vec![SocketValue::Mask(Arc::new(mask)), SocketValue::Image(Arc::new(img))]
}

fn eval_checker(node: &NodeData, ctx: EvalContext) -> Vec<SocketValue> {
    let scale = param_f32(node, "scale", 8.0).clamp(1.0, 128.0);
    let ca = param_color(node, "color_a", [0.10, 0.11, 0.14, 1.0]);
    let cb = param_color(node, "color_b", [0.88, 0.90, 0.94, 1.0]);

    let mask = MaskBuffer::from_fn_parallel(ctx.width, ctx.height, |_, _, u, v| {
        let cx = (u * scale).floor() as i32;
        let cy = (v * scale).floor() as i32;
        if (cx + cy).rem_euclid(2) == 0 { 0.0 } else { 1.0 }
    });
    let img = ImageBuffer::from_fn_parallel(ctx.width, ctx.height, |x, y, _, _| {
        if mask.get_clamped(x as i32, y as i32) > 0.5 { cb } else { ca }
    });
    vec![SocketValue::Mask(Arc::new(mask)), SocketValue::Image(Arc::new(img))]
}

fn eval_brick_tile(node: &NodeData, ctx: EvalContext) -> Vec<SocketValue> {
    let rows = param_f32(node, "rows", 6.0).clamp(1.0, 64.0);
    let cols = param_f32(node, "cols", 3.0).clamp(1.0, 64.0);
    let mortar = param_f32(node, "mortar", 0.06).clamp(0.002, 0.4);
    let stagger = param_f32(node, "stagger", 0.5).clamp(0.0, 1.0);

    let mask = MaskBuffer::from_fn_parallel(ctx.width, ctx.height, |_, _, u, v| {
        let fy = v * rows;
        let row = fy.floor() as i32;
        let shift = if row.rem_euclid(2) != 0 { stagger } else { 0.0 };
        let fx = u * cols + shift;
        let bx = fx.fract();
        let by = fy.fract();
        let mx = (bx.min(1.0 - bx) / mortar).clamp(0.0, 1.0);
        let my = (by.min(1.0 - by) / mortar).clamp(0.0, 1.0);
        let brick_id = hash2(fx.floor() as i32, row, 19);
        let variation = 0.78 + brick_id[0] * 0.22;
        clamp_finite(mx.min(my) * variation, 0.0, 1.0)
    });
    mask_and_image_outputs(mask)
}

fn eval_truchet(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let scale = param_f32(node, "scale", 6.0).clamp(1.0, 64.0);
    let thickness = param_f32(node, "thickness", 0.18).clamp(0.01, 0.48);
    let seed = (param_f32(node, "seed", 5.0).max(0.0) as u32).wrapping_add(ctx.seed_offset);
    let phase = input_scalar(inputs, 0, 0.0);

    let mask = MaskBuffer::from_fn_parallel(ctx.width, ctx.height, |_, _, u, v| {
        let gx = u * scale + phase * 0.25;
        let gy = v * scale + phase * 0.15;
        let ix = gx.floor() as i32;
        let iy = gy.floor() as i32;
        let mut fx = gx - (ix as f32);
        let fy = gy - (iy as f32);
        if hash2(ix, iy, seed)[0] > 0.5 {
            fx = 1.0 - fx;
        }
        let d1 = ((fx * fx + fy * fy).sqrt() - 0.5).abs();
        let dx = fx - 1.0;
        let dy = fy - 1.0;
        let d2 = ((dx * dx + dy * dy).sqrt() - 0.5).abs();
        let d = d1.min(d2);
        let t = clamp_finite((thickness - d) / (thickness * 0.35).max(0.01), 0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    });
    mask_and_image_outputs(mask)
}

fn eval_reaction_diffusion(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let feed = param_f32(node, "feed", 0.037).clamp(0.008, 0.095);
    let kill = param_f32(node, "kill", 0.060).clamp(0.03, 0.078);
    let steps = param_i32(node, "steps", 48).clamp(4, 160) as usize;
    let seed = (param_f32(node, "seed", 3.0).max(0.0) as u32).wrapping_add(ctx.seed_offset);

    // Keep Gray-Scott simulation bounded to <= 96x96 for sub-5ms weak-laptop speed, then upsample smoothly.
    let sim_w = ctx.width.clamp(24, 96) as usize;
    let sim_h = ctx.height.clamp(24, 96) as usize;
    let len = sim_w * sim_h;
    let mut a = vec![1.0f32; len];
    let mut b = vec![0.0f32; len];
    let mut next_a = vec![1.0f32; len];
    let mut next_b = vec![0.0f32; len];

    let seed_mask = inputs
        .first()
        .and_then(Option::as_ref)
        .map(|v| v.as_mask(sim_w as u32, sim_h as u32));

    for y in 0..sim_h {
        for x in 0..sim_w {
            let idx = y * sim_w + x;
            let seeded = if let Some(ref m) = seed_mask {
                m.get_clamped(x as i32, y as i32) > 0.55
            } else {
                let u = (x as f32) / (sim_w as f32);
                let v = (y as f32) / (sim_h as f32);
                let n = simplex2d(u * 9.0, v * 9.0, seed);
                n > 0.72
            };
            if seeded {
                b[idx] = 0.85;
                a[idx] = 0.25;
            }
        }
    }

    let step_cfg = GrayScottParams { w: sim_w, h: sim_h, feed, kill };
    for _ in 0..steps {
        gray_scott_step(step_cfg, &a, &b, &mut next_a, &mut next_b);
        std::mem::swap(&mut a, &mut next_a);
        std::mem::swap(&mut b, &mut next_b);
    }

    let sim_mask = MaskBuffer {
        width: sim_w as u32,
        height: sim_h as u32,
        values: b.into_iter().map(|v| clamp_finite(v * 2.4, 0.0, 1.0)).collect(),
    };
    let final_mask = if sim_mask.width == ctx.width && sim_mask.height == ctx.height {
        sim_mask
    } else {
        MaskBuffer::from_fn_parallel(ctx.width, ctx.height, |_, _, u, v| {
            sim_mask.sample_bilinear(u, v, true)
        })
    };
    mask_and_image_outputs(final_mask)
}

#[derive(Clone, Copy)]
struct GrayScottParams {
    w: usize,
    h: usize,
    feed: f32,
    kill: f32,
}

fn gray_scott_step(cfg: GrayScottParams, a: &[f32], b: &[f32], out_a: &mut [f32], out_b: &mut [f32]) {
    const DA: f32 = 1.0;
    const DB: f32 = 0.5;
    let w = cfg.w;
    let h = cfg.h;
    for y in 0..h {
        let ym = if y == 0 { h - 1 } else { y - 1 };
        let yp = if y + 1 == h { 0 } else { y + 1 };
        let row = y * w;
        let row_m = ym * w;
        let row_p = yp * w;
        for x in 0..w {
            let xm = if x == 0 { w - 1 } else { x - 1 };
            let xp = if x + 1 == w { 0 } else { x + 1 };
            let i = row + x;
            let ca = a[i];
            let cb = b[i];
            let lap_a = (a[row + xm] + a[row + xp] + a[row_m + x] + a[row_p + x]) * 0.2
                + (a[row_m + xm] + a[row_m + xp] + a[row_p + xm] + a[row_p + xp]) * 0.05
                - ca;
            let lap_b = (b[row + xm] + b[row + xp] + b[row_m + x] + b[row_p + x]) * 0.2
                + (b[row_m + xm] + b[row_m + xp] + b[row_p + xm] + b[row_p + xp]) * 0.05
                - cb;
            let react = ca * cb * cb;
            out_a[i] = (ca + (DA * lap_a - react + cfg.feed * (1.0 - ca))).clamp(0.0, 1.0);
            out_b[i] = (cb + (DB * lap_b + react - (cfg.kill + cfg.feed) * cb)).clamp(0.0, 1.0);
        }
    }
}

fn eval_curl_fluid(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let scale = param_f32(node, "scale", 3.5).clamp(0.25, 32.0);
    let strength = param_f32(node, "strength", 0.16).clamp(0.0, 1.0);
    let steps = param_i32(node, "steps", 3).clamp(1, 8);
    let phase = input_scalar(inputs, 1, 0.0);
    let seed = 41u32.wrapping_add(ctx.seed_offset);

    let src = inputs
        .first()
        .and_then(Option::as_ref)
        .map(|v| v.as_image(ctx.width, ctx.height));

    let dt = strength / (steps as f32);
    let eps = 0.02f32;
    let img = ImageBuffer::from_fn_parallel(ctx.width, ctx.height, |_, _, u, v| {
        let mut cu = u;
        let mut cv = v;
        for _ in 0..steps {
            let sx = cu * scale + phase * 0.3;
            let sy = cv * scale - phase * 0.2;
            let ny_p = simplex2d(sx, sy + eps, seed);
            let ny_m = simplex2d(sx, sy - eps, seed);
            let nx_p = simplex2d(sx + eps, sy, seed);
            let nx_m = simplex2d(sx - eps, sy, seed);
            let vx = (ny_p - ny_m) / (2.0 * eps);
            let vy = -(nx_p - nx_m) / (2.0 * eps);
            cu += vx * dt * 0.06;
            cv += vy * dt * 0.06;
        }
        if let Some(ref s) = src {
            s.sample_bilinear(cu, cv, true)
        } else {
            let f = fbm2d(cu * scale, cv * scale, 4, 2.0, 0.5, seed);
            [f, f * 0.9, (f * 1.1).clamp(0.0, 1.0), 1.0]
        }
    });
    let flow = Arc::new(img.to_mask());
    vec![SocketValue::Image(Arc::new(img)), SocketValue::Mask(flow)]
}

fn eval_audio_fft(node: &NodeData, ctx: EvalContext) -> Vec<SocketValue> {
    let band = param_choice(node, "band", "bass");
    let gain = param_f32(node, "gain", 1.25).clamp(0.0, 8.0);
    let bias = param_f32(node, "bias", 0.0).clamp(-2.0, 2.0);
    let raw = ctx.audio_fft.band_value(band);
    let level = clamp_finite(raw * gain + bias, 0.0, 4.0);
    vec![SocketValue::Scalar(level), SocketValue::AudioFft(ctx.audio_fft)]
}

fn eval_time_drive(node: &NodeData, ctx: EvalContext) -> Vec<SocketValue> {
    let speed = param_f32(node, "speed", 1.0);
    let offset = param_f32(node, "offset", 0.0);
    let phase = ctx.time_sec * speed + offset;
    let wave = 0.5 + 0.5 * (phase * std::f32::consts::TAU * 0.25).sin();
    vec![SocketValue::Scalar(phase), SocketValue::Scalar(wave)]
}

fn eval_radial_wave(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let freq = param_f32(node, "frequency", 12.0).clamp(0.5, 128.0);
    let decay = param_f32(node, "decay", 0.6).clamp(0.0, 6.0);
    let cx = param_f32(node, "center_x", 0.5);
    let cy = param_f32(node, "center_y", 0.5);
    let phase = input_scalar(inputs, 0, 0.0);

    let mask = MaskBuffer::from_fn_parallel(ctx.width, ctx.height, |_, _, u, v| {
        let dx = u - cx;
        let dy = v - cy;
        let r = (dx * dx + dy * dy).sqrt();
        let w = 0.5 + 0.5 * (r * freq * std::f32::consts::TAU - phase * 4.0).sin();
        clamp_finite(w * (-r * decay).exp(), 0.0, 1.0)
    });
    mask_and_image_outputs(mask)
}
