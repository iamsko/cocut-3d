//! Energy Beam (`ec.generate.energybeam`): procedural neon, electric, fire, plasma, and laser
//! beams with optical multi-scale glow and animated fBm turbulence. Traces a Start→End beam,
//! the layer's masks, or the alpha contour of any Text / Alpha Layer.

use std::f64::consts::PI;

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;
use effectcraft_raster::{Image, Px};
use rayon::prelude::*;

use crate::generate::value_noise;
use crate::generate3::{Seg, all_masks_px, contours, poly_segs, raster_segs, trim_poly};
use crate::util::{Plane, gauss_plane, hash1, poly_length, smoothstep};
use crate::{Buf, EffectCtx, EffectSpec, col, num, p, pct, popup, pt, slider};

pub const PRESETS: [&str; 12] = [
    "Default",
    "Neon",
    "Electric",
    "Fire",
    "Plasma",
    "Laser",
    "Portal",
    "Ghost",
    "Solar",
    "Pulse",
    "Arc",
    "Custom",
];

pub const CORE_TYPES: [&str; 3] = ["Beam", "Layer Masks", "Text / Alpha Layer"];
pub const COMPOSITE_MODES: [&str; 3] = ["Black", "Transparent", "Add Over Original"];

struct PresetMod {
    color_override: Option<[f32; 3]>,
    intensity_mul: f32,
    spread_mul: f64,
    core_mul: f64,
    distort_mul: f64,
    scale_mul: f64,
    flicker_mul: f64,
    upward_drift: f64,
    core_white: f32,
}

fn preset_mod(preset: u32) -> PresetMod {
    let base = PresetMod {
        color_override: None,
        intensity_mul: 1.0,
        spread_mul: 1.0,
        core_mul: 1.0,
        distort_mul: 1.0,
        scale_mul: 1.0,
        flicker_mul: 1.0,
        upward_drift: 0.0,
        core_white: 0.85,
    };
    match preset {
        // Neon: crisp clean outline, wide lush optical bloom, almost no noise
        1 => PresetMod { intensity_mul: 1.2, spread_mul: 1.25, core_mul: 0.9, distort_mul: 0.1, flicker_mul: 0.15, core_white: 0.92, ..base },
        // Electric: sharp jagged high-frequency arcs + snappy flicker
        2 => PresetMod {
            intensity_mul: 1.15,
            spread_mul: 0.95,
            core_mul: 0.75,
            distort_mul: 2.2,
            scale_mul: 0.45,
            flicker_mul: 2.4,
            core_white: 0.95,
            ..base
        },
        // Fire: warm upward drifting flames
        3 => PresetMod {
            color_override: Some([1.0, 0.36, 0.05]),
            intensity_mul: 1.25,
            spread_mul: 1.4,
            core_mul: 1.2,
            distort_mul: 2.0,
            scale_mul: 0.7,
            flicker_mul: 1.6,
            upward_drift: 1.4,
            core_white: 0.7,
        },
        // Plasma: thick boiling turbulence
        4 => PresetMod {
            intensity_mul: 1.3,
            spread_mul: 1.5,
            core_mul: 1.35,
            distort_mul: 1.8,
            scale_mul: 1.25,
            flicker_mul: 1.1,
            core_white: 0.75,
            ..base
        },
        // Laser: razor-sharp blinding core with tight halo
        5 => PresetMod { intensity_mul: 1.35, spread_mul: 0.55, core_mul: 0.5, distort_mul: 0.05, flicker_mul: 0.1, core_white: 1.0, ..base },
        // Portal: sparky swirling contour
        6 => PresetMod {
            color_override: Some([1.0, 0.55, 0.1]),
            intensity_mul: 1.2,
            spread_mul: 1.15,
            core_mul: 0.85,
            distort_mul: 2.4,
            scale_mul: 0.5,
            flicker_mul: 2.0,
            upward_drift: 0.4,
            core_white: 0.85,
        },
        // Ghost: soft misty ethereal glow
        7 => PresetMod {
            intensity_mul: 0.85,
            spread_mul: 1.9,
            core_mul: 1.6,
            distort_mul: 1.4,
            scale_mul: 1.6,
            flicker_mul: 0.6,
            upward_drift: 0.6,
            core_white: 0.35,
            ..base
        },
        // Solar: intense corona
        8 => PresetMod {
            color_override: Some([1.0, 0.62, 0.12]),
            intensity_mul: 1.5,
            spread_mul: 1.65,
            core_mul: 1.15,
            distort_mul: 1.5,
            scale_mul: 1.1,
            flicker_mul: 0.9,
            upward_drift: 0.3,
            core_white: 0.9,
        },
        // Pulse: energetic clean beam with pulsing intensity
        9 => PresetMod { intensity_mul: 1.25, spread_mul: 1.1, core_mul: 1.0, distort_mul: 0.5, flicker_mul: 1.5, core_white: 0.9, ..base },
        // Arc: intense electric cyan-white core
        10 => PresetMod {
            color_override: Some([0.12, 0.72, 1.0]),
            intensity_mul: 1.4,
            spread_mul: 1.1,
            core_mul: 0.8,
            distort_mul: 1.7,
            scale_mul: 0.55,
            flicker_mul: 1.8,
            upward_drift: 0.0,
            core_white: 0.98,
        },
        // Default / Custom
        _ => base,
    }
}

/// Rotate a closed polyline so arc-length offset `shift` becomes its starting point.
fn rotate_closed_poly(pts: &[[f64; 2]], shift: f64) -> Vec<[f64; 2]> {
    let n = pts.len();
    if n < 2 {
        return pts.to_vec();
    }
    let len = poly_length(pts, true);
    if len <= 1e-6 {
        return pts.to_vec();
    }
    let s = shift.rem_euclid(len);
    if s <= 1e-6 {
        return pts.to_vec();
    }
    let mut acc = 0.0;
    let mut start_idx = 0usize;
    let mut start_pt = pts[0];
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let seg = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
        if acc + seg >= s {
            let t = if seg > 1e-9 { (s - acc) / seg } else { 0.0 };
            start_pt = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
            start_idx = (i + 1) % n;
            break;
        }
        acc += seg;
    }
    let mut out = Vec::with_capacity(n + 1);
    out.push(start_pt);
    for k in 0..n {
        out.push(pts[(start_idx + k) % n]);
    }
    out
}

/// Subdivide long polyline segments and displace vertices organically when distortion is active.
fn displace_poly(pts: &[[f64; 2]], closed: bool, amp: f64, scale: f64, t: f64, drift: f64, seed: u32) -> Vec<[f64; 2]> {
    if pts.len() < 2 {
        return pts.to_vec();
    }
    let step = (scale * 0.25).clamp(4.0, 24.0);
    let mut dense = Vec::with_capacity(pts.len() * 2);
    let seg_count = if closed { pts.len() } else { pts.len() - 1 };
    for i in 0..seg_count {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        let d = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
        let subs = ((d / step).ceil() as usize).clamp(1, 64);
        for k in 0..subs {
            let u = k as f64 / subs as f64;
            dense.push([a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u]);
        }
    }
    if !closed {
        if let Some(&last) = pts.last() {
            dense.push(last);
        }
    }
    if amp <= 1e-4 {
        return dense;
    }
    let inv_s = 1.0 / scale.max(2.0);
    let len = dense.len();
    for (i, q) in dense.iter_mut().enumerate() {
        // Keep beam endpoints anchored slightly when open
        let pin = if !closed && len > 2 {
            let u = i as f64 / (len - 1) as f64;
            (u * PI).sin().powf(0.35)
        } else {
            1.0
        };
        let ux = (q[0] * inv_s) as f32;
        let uy = (q[1] * inv_s + t * drift) as f32;
        let uz = (t * 0.7) as f32;
        let nx = (value_noise(ux, uy, uz, seed) as f64 - 0.5) * 2.0
            + (value_noise(ux * 2.3 + 11.7, uy * 2.3 - 5.3, uz * 1.4, seed.wrapping_add(17)) as f64 - 0.5);
        let ny = (value_noise(ux + 31.1, uy - 17.4, uz, seed.wrapping_add(31)) as f64 - 0.5) * 2.0
            + (value_noise(ux * 2.3 - 7.9, uy * 2.3 + 19.2, uz * 1.4, seed.wrapping_add(47)) as f64 - 0.5);
        q[0] += nx * amp * pin;
        q[1] += (ny - drift * 0.25) * amp * pin;
    }
    dense
}

/// Add segments along `pts` with radius linearly tapered from `r0` to `r1`.
fn push_tapered_segs(pts: &[[f64; 2]], closed: bool, r0: f64, r1: f64, segs: &mut Vec<Seg>) {
    if pts.len() < 2 {
        return;
    }
    if (r0 - r1).abs() < 1e-4 {
        poly_segs(pts, closed, r0.max(0.25), 1.0, segs);
        return;
    }
    let total = poly_length(pts, closed).max(1e-6);
    let seg_count = if closed { pts.len() } else { pts.len() - 1 };
    let mut acc = 0.0;
    for i in 0..seg_count {
        if segs.len() >= 250_000 {
            break;
        }
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        let d = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
        let u = ((acc + d * 0.5) / total).clamp(0.0, 1.0);
        let r = (r0 + (r1 - r0) * u).max(0.25);
        segs.push(Seg { a, b, r, v: 1.0 });
        acc += d;
    }
}

/// Extract alpha-boundary contours from the referenced layer (or current buffer) into `b`'s pixel space.
fn alpha_contours(ctx: &EffectCtx, b: &Buf) -> Vec<(Vec<[f64; 2]>, bool)> {
    let (src_img, src_off, src_scale) = match ctx.layer_param("textLayer", true) {
        Some(lp) if !lp.buf.img.is_empty() => (lp.buf.img, lp.buf.offset, lp.buf.scale.max(1e-6)),
        _ => (b.img.clone(), b.offset, b.scale.max(1e-6)),
    };
    let alpha = Plane::alpha(&src_img);
    let raw = contours(&alpha, 0.5);
    raw.into_iter()
        .map(|(mut pts, closed)| {
            for pt in &mut pts {
                // Convert src pixel -> layer space -> dst pixel
                let lx = (pt[0] - src_off[0]) / src_scale;
                let ly = (pt[1] - src_off[1]) / src_scale;
                pt[0] = lx * b.scale + b.offset[0];
                pt[1] = ly * b.scale + b.offset[1];
            }
            (pts, closed)
        })
        .collect()
}

/// Fast 2-octave 3D fBm value noise in `[0, 1]`.
#[inline]
fn fbm2(x: f32, y: f32, z: f32, seed: u32) -> f32 {
    let n1 = value_noise(x, y, z, seed);
    let n2 = value_noise(x * 2.07 + 13.4, y * 2.07 - 7.1, z * 1.35, seed.wrapping_add(53));
    n1 * 0.65 + n2 * 0.35
}

fn energy_beam(ctx: &EffectCtx, mut b: Buf) -> Buf {
    let pr = ctx.params;
    let w = b.img.width as usize;
    let h = b.img.height as usize;
    if w == 0 || h == 0 {
        return b;
    }

    let pm = preset_mod(pr.e("preset"));
    let core_type = pr.e("coreType");
    let comp_mode = pr.e("compositeMode");
    let raw_col = pr.color("glowColor");
    let glow_rgb = pm.color_override.unwrap_or([raw_col[0], raw_col[1], raw_col[2]]);

    let intensity = (pr.f("glowIntensity") as f32 / 100.0).max(0.0) * pm.intensity_mul;
    let spread = (pr.f("glowSpread") * pm.spread_mul).clamp(0.05, 3.0);
    let bias = pr.f("glowBias").clamp(0.05, 2.0) as f32;
    let core_px = (pr.f("coreSize") * pm.core_mul * b.scale).clamp(0.25, 200.0);
    let core_soft = pr.f("coreSoftness").clamp(0.0, 10.0);
    let start_off = pr.f("startOffset").clamp(0.0, 100.0) / 100.0;
    let end_off = pr.f("endOffset").clamp(0.0, 100.0) / 100.0;
    let evo = pr.f("maskEvolution");
    let start_size = (pr.f("startSize") / 100.0).clamp(0.0, 4.0);
    let end_size = (pr.f("endSize") / 100.0).clamp(0.0, 4.0);

    let distort_amt = (pr.f("distortionAmount") * pm.distort_mul).clamp(0.0, 250.0);
    let distort_scale = (pr.f("distortionScale") * pm.scale_mul * b.scale).clamp(4.0, 600.0);
    let distort_speed = pr.f("distortionSpeed").clamp(0.0, 20.0);
    let flicker_int = ((pr.f("flickerIntensity") / 100.0) * pm.flicker_mul).clamp(0.0, 1.0);
    let flicker_spd = pr.f("flickerSpeed").clamp(0.0, 60.0);

    let t = ctx.time;
    let anim_t = t * distort_speed;

    // Smooth deterministic flicker multiplier
    let flicker = if flicker_int > 1e-4 && flicker_spd > 1e-4 {
        let phase = t * flicker_spd;
        let idx = phase.floor() as i64;
        let frac = (phase - idx as f64) as f32;
        let f0 = hash1(idx as u32, ctx.seed, 0xBEEF);
        let f1 = hash1((idx + 1) as u32, ctx.seed, 0xBEEF);
        let smooth = frac * frac * (3.0 - 2.0 * frac);
        let v = f0 + (f1 - f0) * smooth;
        // Pulse preset adds rhythmic modulation on top
        let pulse = if pr.e("preset") == 9 { 0.8 + 0.2 * (t * 6.0).sin() as f32 } else { 1.0 };
        ((1.0 - flicker_int as f32 * 0.55) + flicker_int as f32 * 0.55 * v) * pulse
    } else if pr.e("preset") == 9 {
        0.8 + 0.2 * (t * 6.0).sin() as f32
    } else {
        1.0
    };

    // 1. Collect target polylines in buffer pixel coordinates
    let polys: Vec<(Vec<[f64; 2]>, bool)> = match core_type {
        0 => {
            let a = b.to_px(pr.v2("startPoint"));
            let c = b.to_px(pr.v2("endPoint"));
            vec![(vec![[a.0, a.1], [c.0, c.1]], false)]
        }
        1 => all_masks_px(ctx, &b).into_iter().map(|(pts, closed, _)| (pts, closed)).collect(),
        _ => alpha_contours(ctx, &b),
    };

    // 2. Trim, evolve, displace, and convert to tapered round-capped segments
    let (lo_frac, hi_frac) = if start_off <= end_off { (start_off, end_off) } else { (end_off, start_off) };
    let r0 = core_px * 0.5 * start_size;
    let r1 = core_px * 0.5 * end_size;
    let poly_disp_amp = (distort_amt * 0.14 * b.scale).min(core_px * 3.0 + 18.0 * b.scale);

    let mut segs: Vec<Seg> = Vec::new();
    for (pts, closed) in &polys {
        if pts.len() < 2 || hi_frac <= lo_frac + 1e-6 {
            continue;
        }
        let len = poly_length(pts, *closed);
        if len <= 1e-4 {
            continue;
        }
        let evolved = if *closed && evo.abs() > 1e-6 {
            let shift = (evo / 360.0) * len;
            rotate_closed_poly(pts, shift)
        } else {
            pts.clone()
        };
        let full_loop = *closed && lo_frac <= 1e-4 && hi_frac >= 0.9999;
        let trimmed = if full_loop { evolved } else { trim_poly(&evolved, *closed, len * lo_frac, len * hi_frac) };
        let warped = displace_poly(&trimmed, full_loop, poly_disp_amp, distort_scale, anim_t, pm.upward_drift, ctx.seed);
        push_tapered_segs(&warped, full_loop, r0, r1, &mut segs);
    }

    // Empty beam fast-path
    if segs.is_empty() {
        match comp_mode {
            0 => b.img = Image::filled(b.img.width, b.img.height, [0.0, 0.0, 0.0, 1.0]),
            1 => b.img = Image::new(b.img.width, b.img.height),
            _ => {}
        }
        return b;
    }

    // 3. Rasterize core plane and build 3-tier optical inverse-square glow planes
    let hardness = (1.0 - (core_soft / 12.0)).clamp(0.15, 0.98);
    let core_raw = raster_segs(w, h, &segs, hardness);
    let core_plane = if core_soft > 0.25 {
        let s = core_soft * 0.4 * b.scale;
        gauss_plane(&core_raw, s, s)
    } else {
        core_raw
    };

    let base_r = (core_px.max(2.0) * 1.8 + 10.0 * b.scale) * spread;
    let g_tight = gauss_plane(&core_plane, (base_r * 0.35).max(0.8), (base_r * 0.35).max(0.8));
    let g_mid = gauss_plane(&core_plane, (base_r * 1.15).max(1.5), (base_r * 1.15).max(1.5));
    let g_wide = gauss_plane(&core_plane, (base_r * 2.8).max(3.0), (base_r * 2.8).max(3.0));

    let inv_noise_scale = 1.0 / distort_scale.max(4.0);
    let noise_mix = ((distort_amt / 100.0) as f32).clamp(0.0, 1.0);
    let seed = ctx.seed.wrapping_add(0x5ABE);
    let drift_y = anim_t * pm.upward_drift * 0.9;
    let drift_x = anim_t * 0.45;
    let orig = if comp_mode == 2 { Some(b.img.data.clone()) } else { None };

    // 4. Combine core + multi-scale optical halo + volumetric fBm turbulence per pixel
    b.img.data.par_iter_mut().enumerate().for_each(|(idx, px)| {
        let x = idx % w;
        let y = idx / w;

        let c = core_plane.data[idx].clamp(0.0, 1.0);
        let gt = g_tight.data[idx];
        let gm = g_mid.data[idx];
        let gw = g_wide.data[idx];

        // Optical inverse-square halo falloff
        let halo_raw = gt * 1.15 + gm * (0.85 * bias) + gw * (0.55 * bias * bias);

        let turb = if noise_mix > 1e-3 && halo_raw > 1e-4 {
            let nx = (x as f64 * inv_noise_scale + drift_x) as f32;
            let ny = (y as f64 * inv_noise_scale + drift_y) as f32;
            let nz = (anim_t * 0.65) as f32;
            let n = fbm2(nx, ny, nz, seed);
            // Turbulent wisps lick around the halo while preserving bright core energy
            1.0 - noise_mix * 0.65 + noise_mix * 1.25 * n
        } else {
            1.0
        };

        let halo = (halo_raw * turb * intensity * flicker).max(0.0);
        let core_energy = (c * (0.9 + 0.55 * intensity) * flicker).max(0.0);

        // Hot white-core tint transitioning into rich glowColor in the halo
        let hot = smoothstep(0.25, 0.95, c) * pm.core_white;
        let cr = glow_rgb[0] * (1.0 - hot) + hot;
        let cg = glow_rgb[1] * (1.0 - hot) + hot;
        let cb = glow_rgb[2] * (1.0 - hot) + hot;

        let r = cr * core_energy + glow_rgb[0] * halo;
        let g = cg * core_energy + glow_rgb[1] * halo;
        let bl = cb * core_energy + glow_rgb[2] * halo;

        *px = match comp_mode {
            // On Black (opaque black background, HDR light)
            0 => [r, g, bl, 1.0],
            // Transparent (unmult: clean additive premultiplied alpha so bloom composites cleanly)
            1 => {
                let peak = r.max(g).max(bl);
                let a = (1.0 - (-peak * 1.45).exp()).clamp(0.0, 1.0);
                [r, g, bl, a]
            }
            // Add Over Original
            _ => {
                let base_px: Px = orig.as_ref().map_or([0.0; 4], |o| o[idx]);
                let peak = r.max(g).max(bl);
                let la = (1.0 - (-peak * 1.45).exp()).clamp(0.0, 1.0);
                [base_px[0] + r, base_px[1] + g, base_px[2] + bl, (base_px[3] + la * (1.0 - base_px[3])).clamp(0.0, 1.0)]
            }
        };
    });

    b
}

pub fn specs() -> Vec<EffectSpec> {
    vec![EffectSpec {
        id: "ec.generate.energybeam",
        name: "Energy Beam",
        category: "Generate",
        params: vec![
            p("preset", "Preset", Value::Enum(0), popup(&PRESETS)),
            p("coreType", "Core Type", Value::Enum(0), popup(&CORE_TYPES)),
            p("textLayer", "Text / Alpha Layer", Value::Layer(None), ParamUi::Layer),
            p("startPoint", "Start Point", pt(0.2, 0.5), ParamUi::Point),
            p("endPoint", "End Point", pt(0.8, 0.5), ParamUi::Point),
            p("glowColor", "Glow Color", col(0.15, 0.55, 1.0), ParamUi::Color),
            p("glowIntensity", "Glow Intensity", num(75.0), slider(0.0, 300.0, 0.0, 200.0, 1)),
            p("glowSpread", "Glow Spread", num(0.35), slider(0.05, 2.0, 0.05, 1.5, 2)),
            p("glowBias", "Glow Bias", num(0.5), slider(0.05, 2.0, 0.05, 1.5, 2)),
            p("coreSize", "Core Size", num(4.0), slider(0.2, 50.0, 0.5, 20.0, 1)),
            p("coreSoftness", "Core Softness", num(1.5), slider(0.0, 10.0, 0.0, 10.0, 2)),
            p("startOffset", "Start Offset", num(0.0), pct()),
            p("endOffset", "End Offset", num(100.0), pct()),
            p("maskEvolution", "Mask Evolution", num(0.0), ParamUi::Angle),
            p("startSize", "Start Size", num(100.0), slider(0.0, 200.0, 0.0, 200.0, 1)),
            p("endSize", "End Size", num(100.0), slider(0.0, 200.0, 0.0, 200.0, 1)),
            p("distortionAmount", "Distortion Amount", num(20.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
            p("distortionScale", "Distortion Scale", num(45.0), slider(5.0, 300.0, 10.0, 150.0, 1)),
            p("distortionSpeed", "Distortion Speed", num(1.5), slider(0.0, 10.0, 0.0, 5.0, 2)),
            p("flickerIntensity", "Flicker Intensity", num(10.0), pct()),
            p("flickerSpeed", "Flicker Speed", num(12.0), slider(0.0, 60.0, 0.0, 30.0, 1)),
            p("compositeMode", "Composite Mode", Value::Enum(1), popup(&COMPOSITE_MODES)),
        ],
        render: energy_beam,
        gpu: false,
        float: true,
    }]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EffectEnv, EffectHost, LayerPixels, MaskShape, run_fx};

    struct StaticHost(Image);
    impl EffectHost for StaticHost {
        fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
            let sz = [self.0.width as f64, self.0.height as f64];
            Some(LayerPixels { buf: Buf { img: self.0.clone(), offset: [0.0, 0.0], scale: 1.0 }, size: sz })
        }
        fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
            None
        }
    }

    #[test]
    fn energy_beam_renders_glowing_beam_and_respects_offsets() {
        let img = Image::new(96, 48);
        let full = run_fx("ec.generate.energybeam", &[("compositeMode", Value::Enum(1))], img.clone(), 0.25, EffectEnv::default());
        let mid = full.img.get(48, 24);
        assert!(mid[2] > 0.5 && mid[3] > 0.5, "center of beam should glow brightly: {mid:?}");
        // Transparent corners stay clean
        assert!(full.img.get(0, 0)[3] < 0.05);

        // Trim to second half only: left half of beam should fade out
        let half = run_fx(
            "ec.generate.energybeam",
            &[("startOffset", num(60.0)), ("endOffset", num(100.0)), ("distortionAmount", num(0.0))],
            img,
            0.25,
            EffectEnv::default(),
        );
        assert!(half.img.get(25, 24)[2] < half.img.get(70, 24)[2] * 0.25);
    }

    #[test]
    fn energy_beam_traces_layer_masks_and_text_alpha_layer() {
        let img = Image::new(64, 64);
        let mask = MaskShape {
            name: "Box".into(),
            points: vec![[16.0, 16.0], [48.0, 16.0], [48.0, 48.0], [16.0, 48.0]],
            closed: true,
            inverted: false,
        };
        let masks = [mask];
        let env = EffectEnv { masks: &masks, ..Default::default() };
        let masked = run_fx("ec.generate.energybeam", &[("coreType", Value::Enum(1)), ("preset", Value::Enum(1))], img.clone(), 0.0, env);
        assert!(masked.img.get(32, 16)[2] > 0.4, "mask top edge should glow");
        assert!(masked.img.get(32, 32)[2] < masked.img.get(32, 16)[2], "interior should be dimmer than neon outline");

        // Text / Alpha Layer contour tracing
        let mut text = Image::new(64, 64);
        for y in 20..44 {
            for x in 20..44 {
                text.set(x, y, [1.0, 1.0, 1.0, 1.0]);
            }
        }
        let host = StaticHost(text);
        let env = EffectEnv { host: Some(&host), ..Default::default() };
        let traced = run_fx(
            "ec.generate.energybeam",
            &[("coreType", Value::Enum(2)), ("textLayer", Value::Layer(Some(42))), ("preset", Value::Enum(1))],
            img,
            0.0,
            env,
        );
        assert!(traced.img.get(20, 32)[2] > 0.35, "traced alpha outline should glow");
    }
}
