//! Exact 2D Signed Distance Field (SDF) primitive and smooth boolean nodes.

use std::sync::Arc;

use crate::graph::{NodeData, NodeKind};
use crate::nodes::{input_scalar, param_choice, param_f32, param_i32};
use crate::types::{EvalContext, MaskBuffer, SocketValue, clamp_finite};

pub fn eval_sdf(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> Vec<SocketValue> {
    let sdf = match node.kind {
        NodeKind::SdfCircle => eval_sdf_circle(node, inputs, ctx),
        NodeKind::SdfBox => eval_sdf_box(node, ctx),
        NodeKind::SdfStar => eval_sdf_star(node, inputs, ctx),
        NodeKind::SdfRing => eval_sdf_ring(node, inputs, ctx),
        _ => eval_sdf_boolean(node, inputs, ctx),
    };
    let feather = 1.6 / (ctx.width.max(ctx.height).max(1) as f32);
    let mask = Arc::new(sdf.sdf_to_mask(feather));
    vec![SocketValue::Sdf(Arc::new(sdf)), SocketValue::Mask(mask)]
}

fn eval_sdf_circle(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> MaskBuffer {
    let r_mod = input_scalar(inputs, 0, 0.0);
    let radius = (param_f32(node, "radius", 0.30) + r_mod * 0.12).clamp(0.01, 0.95);
    let cx = param_f32(node, "center_x", 0.5);
    let cy = param_f32(node, "center_y", 0.5);
    MaskBuffer::from_fn_parallel(ctx.width, ctx.height, |_, _, u, v| {
        let dx = u - cx;
        let dy = v - cy;
        (dx * dx + dy * dy).sqrt() - radius
    })
}

fn eval_sdf_box(node: &NodeData, ctx: EvalContext) -> MaskBuffer {
    let hw = param_f32(node, "width", 0.45).clamp(0.01, 1.0) * 0.5;
    let hh = param_f32(node, "height", 0.35).clamp(0.01, 1.0) * 0.5;
    let corner = param_f32(node, "corner", 0.04).clamp(0.0, hw.min(hh));
    let cx = param_f32(node, "center_x", 0.5);
    let cy = param_f32(node, "center_y", 0.5);
    let bx = (hw - corner).max(0.0);
    let by = (hh - corner).max(0.0);
    MaskBuffer::from_fn_parallel(ctx.width, ctx.height, |_, _, u, v| {
        let qx = (u - cx).abs() - bx;
        let qy = (v - cy).abs() - by;
        let ox = qx.max(0.0);
        let oy = qy.max(0.0);
        (ox * ox + oy * oy).sqrt() + qx.max(qy).min(0.0) - corner
    })
}

fn eval_sdf_star(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> MaskBuffer {
    let points = param_i32(node, "points", 5).clamp(3, 16) as f32;
    let outer_r = param_f32(node, "outer_radius", 0.34).clamp(0.02, 0.9);
    let inner_ratio = param_f32(node, "inner_ratio", 0.46).clamp(0.15, 0.95);
    let cx = param_f32(node, "center_x", 0.5);
    let cy = param_f32(node, "center_y", 0.5);
    let angle_off = input_scalar(inputs, 0, 0.0);
    let sector = std::f32::consts::TAU / points;
    let half_sector = sector * 0.5;

    MaskBuffer::from_fn_parallel(ctx.width, ctx.height, |_, _, u, v| {
        let dx = u - cx;
        let dy = v - cy;
        let r = (dx * dx + dy * dy).sqrt();
        let a = (dy.atan2(dx) + angle_off).rem_euclid(sector);
        let fold = (a - half_sector).abs() / half_sector; // 0 at valley, 1 at tip
        let target_r = outer_r * (inner_ratio + (1.0 - inner_ratio) * fold);
        r - target_r
    })
}

fn eval_sdf_ring(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> MaskBuffer {
    let r_mod = input_scalar(inputs, 0, 0.0);
    let radius = (param_f32(node, "radius", 0.32) + r_mod * 0.1).clamp(0.02, 0.9);
    let half_thick = param_f32(node, "thickness", 0.05).clamp(0.002, 0.3) * 0.5;
    let cx = param_f32(node, "center_x", 0.5);
    let cy = param_f32(node, "center_y", 0.5);

    MaskBuffer::from_fn_parallel(ctx.width, ctx.height, |_, _, u, v| {
        let dx = u - cx;
        let dy = v - cy;
        ((dx * dx + dy * dy).sqrt() - radius).abs() - half_thick
    })
}

fn eval_sdf_boolean(node: &NodeData, inputs: &[Option<SocketValue>], ctx: EvalContext) -> MaskBuffer {
    let op = param_choice(node, "op", "smooth_min").to_string();
    let k = param_f32(node, "smoothness", 0.06).clamp(0.001, 0.5);

    let sdf_a = inputs
        .first()
        .and_then(Option::as_ref)
        .map(|v| v.as_sdf(ctx.width, ctx.height))
        .unwrap_or_else(|| Arc::new(MaskBuffer::new_filled(ctx.width, ctx.height, 0.2)));
    let sdf_b = inputs
        .get(1)
        .and_then(Option::as_ref)
        .map(|v| v.as_sdf(ctx.width, ctx.height))
        .unwrap_or_else(|| Arc::new(MaskBuffer::new_filled(ctx.width, ctx.height, 0.2)));

    MaskBuffer::from_fn_parallel(ctx.width, ctx.height, |x, y, _, _| {
        let a = sdf_a.get_clamped(x as i32, y as i32);
        let b = sdf_b.get_clamped(x as i32, y as i32);
        match op.as_str() {
            "union" => a.min(b),
            "subtract" => a.max(-b),
            "intersect" => a.max(b),
            _ => {
                let h = clamp_finite(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
                (b + (a - b) * h) - k * h * (1.0 - h)
            }
        }
    })
}
