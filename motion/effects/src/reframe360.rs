//! Reframe 360 (`ec.vr.reframe360`): virtual camera reframing for 360° equirectangular footage
//! with keyframeable Pan, Tilt, Rotate, Zoom (FOV), Lens Curve (rectilinear ↔ stereographic
//! fisheye / tiny-planet), whip-pan directional motion blur, and edge chromatic aberration.

use std::f64::consts::PI;

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;
use effectcraft_raster::{Image, Px};
use rayon::prelude::*;

use crate::vr::{FRAME_LAYOUTS, eyes as vr_eyes};
use crate::{Buf, EffectCtx, EffectSpec, num, p, popup, slider};

/// Rotate a 3D direction vector by Roll (Z), Tilt (X), then Pan (Y).
#[inline]
fn rotate_dir(mut d: [f64; 3], pan_rad: f64, tilt_rad: f64, roll_rad: f64) -> [f64; 3] {
    // 1. Roll around Z
    if roll_rad.abs() > 1e-9 {
        let (sr, cr) = roll_rad.sin_cos();
        let x = d[0] * cr - d[1] * sr;
        let y = d[0] * sr + d[1] * cr;
        d[0] = x;
        d[1] = y;
    }
    // 2. Tilt (pitch) around X
    if tilt_rad.abs() > 1e-9 {
        let (st, ct) = tilt_rad.sin_cos();
        let y = d[1] * ct - d[2] * st;
        let z = d[1] * st + d[2] * ct;
        d[1] = y;
        d[2] = z;
    }
    // 3. Pan (yaw) around Y
    if pan_rad.abs() > 1e-9 {
        let (sp, cp) = pan_rad.sin_cos();
        let x = d[0] * cp + d[2] * sp;
        let z = -d[0] * sp + d[2] * cp;
        d[0] = x;
        d[2] = z;
    }
    d
}

/// Project normalized screen coordinates `(nx, ny)` (where `nx` spans `[-aspect, aspect]`, `ny`
/// spans `[-1, 1]`) onto a unit sphere direction using FOV (`zoom_deg`) and `lens_curve` (`-1..1`).
///
/// - `lens_curve == 0`: exact rectilinear perspective projection.
/// - `lens_curve > 0`: blends smoothly into stereographic projection (wide fisheye / tiny-planet).
/// - `lens_curve < 0`: pincushion / telephoto compression.
#[inline]
fn screen_to_dir(nx: f64, ny: f64, half_fov_rad: f64, lens_curve: f64) -> [f64; 3] {
    let tan_half = half_fov_rad.clamp(0.02, 1.52).tan();
    let r2 = nx * nx + ny * ny;
    let r = r2.sqrt();

    let (x, y, z) = if lens_curve >= 0.0 {
        // Rectilinear ray: (nx * tan_half, ny * tan_half, 1) normalized
        let rx = nx * tan_half;
        let ry = ny * tan_half;
        let rlen = (rx * rx + ry * ry + 1.0).sqrt();
        let rect = [rx / rlen, ry / rlen, 1.0 / rlen];

        if lens_curve <= 1e-6 {
            (rect[0], rect[1], rect[2])
        } else {
            // Stereographic projection: maps entire sphere smoothly into 2D plane (tiny planet at high FOV)
            let k = (half_fov_rad * 0.5).tan() * (1.0 + lens_curve * 0.85);
            let sx = nx * k;
            let sy = ny * k;
            let s2 = sx * sx + sy * sy;
            let denom = 1.0 + s2;
            let stereo = [2.0 * sx / denom, 2.0 * sy / denom, (1.0 - s2) / denom];

            let t = lens_curve.clamp(0.0, 1.0);
            let bx = rect[0] * (1.0 - t) + stereo[0] * t;
            let by = rect[1] * (1.0 - t) + stereo[1] * t;
            let bz = rect[2] * (1.0 - t) + stereo[2] * t;
            let bl = (bx * bx + by * by + bz * bz).sqrt().max(1e-12);
            (bx / bl, by / bl, bz / bl)
        }
    } else {
        // Negative lens curve: subtle pincushion radial pull
        let factor = 1.0 + (-lens_curve) * 0.35 * r;
        let rx = nx * tan_half * factor;
        let ry = ny * tan_half * factor;
        let rlen = (rx * rx + ry * ry + 1.0).sqrt();
        (rx / rlen, ry / rlen, 1.0 / rlen)
    };

    [x, y, z]
}

/// Bilinear seam-aware equirectangular lookup from `src` for unit direction `d`.
#[inline]
fn sample_equi(src: &Image, d: [f64; 3]) -> Px {
    let w = src.width as f64;
    let h = src.height as f64;
    if w <= 0.0 || h <= 0.0 {
        return [0.0; 4];
    }
    let lon = d[0].atan2(d[2]); // -PI..PI (+Z is center)
    let lat = d[1].clamp(-1.0, 1.0).asin(); // -PI/2..PI/2 (Y down)
    let u = (lon / (2.0 * PI) + 0.5).rem_euclid(1.0) * w - 0.5;
    let v = (lat / PI + 0.5).clamp(0.0, 1.0) * h - 0.5;

    let x0 = u.floor() as i64;
    let y0 = v.floor() as i64;
    let fx = (u - x0 as f64) as f32;
    let fy = (v - y0 as f64) as f32;

    let wi = src.width as i64;
    let hi = src.height as i64;
    let wrap_x = |x: i64| x.rem_euclid(wi) as u32;
    let clamp_y = |y: i64| y.clamp(0, hi - 1) as u32;

    let p00 = src.data[(clamp_y(y0) * src.width + wrap_x(x0)) as usize];
    let p10 = src.data[(clamp_y(y0) * src.width + wrap_x(x0 + 1)) as usize];
    let p01 = src.data[(clamp_y(y0 + 1) * src.width + wrap_x(x0)) as usize];
    let p11 = src.data[(clamp_y(y0 + 1) * src.width + wrap_x(x0 + 1)) as usize];

    let mut out = [0.0f32; 4];
    for c in 0..4 {
        let top = p00[c] + (p10[c] - p00[c]) * fx;
        let bot = p01[c] + (p11[c] - p01[c]) * fx;
        out[c] = top + (bot - top) * fy;
    }
    out
}

fn render_eye(src: &Image, pan_rad: f64, tilt_rad: f64, roll_rad: f64, half_fov_rad: f64, lens_curve: f64, blur_amt: f64, blur_angle: f64, ca: f64) -> Image {
    let w = src.width as usize;
    let h = src.height as usize;
    if w == 0 || h == 0 {
        return src.clone();
    }
    let aspect = w as f64 / h as f64;
    let mut out = Image::new(src.width, src.height);

    let blur_steps: usize = if blur_amt > 0.25 { 7 } else { 1 };
    let blur_step_px = (blur_amt / 100.0) * 0.14;
    let (bsin, bcos) = blur_angle.sin_cos();
    let ca_scale = (ca / 100.0) * 0.045;

    out.data.par_iter_mut().enumerate().for_each(|(idx, dst)| {
        let x = idx % w;
        let y = idx / w;
        let nx0 = ((x as f64 + 0.5) / w as f64 * 2.0 - 1.0) * aspect;
        let ny0 = (y as f64 + 0.5) / h as f64 * 2.0 - 1.0;

        let sample_at = |nx: f64, ny: f64| -> Px {
            if ca_scale > 1e-5 {
                let r2 = (nx * nx + ny * ny).min(4.0);
                let shift = ca_scale * r2;
                let dr = rotate_dir(screen_to_dir(nx * (1.0 + shift), ny * (1.0 + shift), half_fov_rad, lens_curve), pan_rad, tilt_rad, roll_rad);
                let dg = rotate_dir(screen_to_dir(nx, ny, half_fov_rad, lens_curve), pan_rad, tilt_rad, roll_rad);
                let db = rotate_dir(screen_to_dir(nx * (1.0 - shift), ny * (1.0 - shift), half_fov_rad, lens_curve), pan_rad, tilt_rad, roll_rad);
                let pr = sample_equi(src, dr);
                let pg = sample_equi(src, dg);
                let pb = sample_equi(src, db);
                [pr[0], pg[1], pb[2], pg[3]]
            } else {
                let d = rotate_dir(screen_to_dir(nx, ny, half_fov_rad, lens_curve), pan_rad, tilt_rad, roll_rad);
                sample_equi(src, d)
            }
        };

        if blur_steps == 1 {
            *dst = sample_at(nx0, ny0);
        } else {
            let mut acc = [0.0f32; 4];
            let half = (blur_steps - 1) as f64 * 0.5;
            for k in 0..blur_steps {
                let off = (k as f64 - half) / half.max(1.0) * blur_step_px;
                let px = sample_at(nx0 + bcos * off * aspect, ny0 + bsin * off);
                for c in 0..4 {
                    acc[c] += px[c];
                }
            }
            let inv = 1.0 / blur_steps as f32;
            *dst = [acc[0] * inv, acc[1] * inv, acc[2] * inv, (acc[3] * inv).clamp(0.0, 1.0)];
        }
    });

    out
}

fn reframe360(ctx: &EffectCtx, mut b: Buf) -> Buf {
    let pr = ctx.params;
    let pan = pr.f("pan").to_radians();
    let tilt = pr.f("tilt").to_radians();
    let roll = pr.f("rotate").to_radians();
    let fov_deg = pr.f("zoom").clamp(5.0, 175.0);
    let half_fov = (fov_deg * 0.5).to_radians();
    let lens_curve = (pr.f("lensCurve") / 100.0).clamp(-1.0, 1.0);
    let blur_amt = pr.f("motionBlur").clamp(0.0, 100.0);
    let blur_angle = pr.f("motionBlurAngle").to_radians();
    let ca = pr.f("chromaticAberration").clamp(0.0, 50.0);
    let layout = pr.e("frameLayout");

    let eye_rects = vr_eyes(b.img.width, b.img.height, layout);
    if eye_rects.len() == 1 {
        b.img = render_eye(&b.img, pan, tilt, roll, half_fov, lens_curve, blur_amt, blur_angle, ca);
    } else {
        let mut res = Image::new(b.img.width, b.img.height);
        for &(x, y, w, h) in &eye_rects {
            let cropped = b.img.crop(x as i64, y as i64, w, h);
            let out = render_eye(&cropped, pan, tilt, roll, half_fov, lens_curve, blur_amt, blur_angle, ca);
            for (yy, row) in out.data.chunks(w.max(1) as usize).enumerate() {
                let start = res.idx(x, y + yy as u32);
                res.data[start..start + row.len()].copy_from_slice(row);
            }
        }
        b.img = res;
    }
    b
}

pub fn specs() -> Vec<EffectSpec> {
    vec![EffectSpec {
        id: "ec.vr.reframe360",
        name: "Reframe 360",
        category: "Immersive Video",
        params: vec![
            p("pan", "Pan", num(0.0), ParamUi::Angle),
            p("tilt", "Tilt", num(0.0), ParamUi::Angle),
            p("rotate", "Rotate", num(0.0), ParamUi::Angle),
            p("zoom", "Zoom (FOV)", num(90.0), slider(5.0, 175.0, 20.0, 150.0, 1)),
            p("lensCurve", "Lens Curve", num(0.0), slider(-100.0, 100.0, -100.0, 100.0, 1)),
            p("motionBlur", "Whip Motion Blur", num(0.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
            p("motionBlurAngle", "Motion Blur Angle", num(0.0), ParamUi::Angle),
            p("chromaticAberration", "Chromatic Aberration", num(0.0), slider(0.0, 50.0, 0.0, 30.0, 1)),
            p("frameLayout", "Frame Layout", Value::Enum(0), popup(&FRAME_LAYOUTS)),
        ],
        render: reframe360,
        gpu: false,
        float: true,
    }]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EffectEnv, run_fx};

    fn test_equi() -> Image {
        let mut img = Image::new(64, 32);
        for y in 0..32 {
            for x in 0..64 {
                // Distinct color per quadrant: front (+Z, x around 32) = blue, right (+X, x around 48) = red
                let r = if (40..56).contains(&x) { 1.0 } else { 0.1 };
                let b = if (24..40).contains(&x) { 1.0 } else { 0.1 };
                img.set(x, y, [r, y as f32 / 32.0, b, 1.0]);
            }
        }
        img
    }

    #[test]
    fn reframe360_pans_from_front_to_right_hemisphere() {
        let src = test_equi();
        let front = run_fx("ec.vr.reframe360", &[("pan", num(0.0))], src.clone(), 0.0, EffectEnv::default());
        let right = run_fx("ec.vr.reframe360", &[("pan", num(90.0))], src, 0.0, EffectEnv::default());
        let cf = front.img.get(32, 16);
        let cr = right.img.get(32, 16);
        assert!(cf[2] > cf[0], "pan=0 faces blue front: {cf:?}");
        assert!(cr[0] > cr[2], "pan=90 faces red right hemisphere: {cr:?}");
    }

    #[test]
    fn reframe360_lens_curve_and_blur_stay_finite() {
        let src = test_equi();
        let out = run_fx(
            "ec.vr.reframe360",
            &[("zoom", num(145.0)), ("lensCurve", num(100.0)), ("motionBlur", num(60.0)), ("chromaticAberration", num(20.0))],
            src,
            0.0,
            EffectEnv::default(),
        );
        assert!(out.img.data.iter().all(|px| px.iter().all(|c| c.is_finite()) && (0.0..=1.0001).contains(&px[3])));
    }
}
