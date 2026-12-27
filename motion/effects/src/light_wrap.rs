//! Light Wrap (`ec.keying.lightwrap`): bleeds blurred light from a background layer inward over
//! the edges of a keyed or rotoscoped foreground subject so subjects sit naturally in front of
//! bright backgrounds, text, or 3D elements.

use effectcraft_color::luminance;
use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;
use rayon::prelude::*;

use crate::util::{Plane, gauss_plane, unpremul};
use crate::{Buf, EffectCtx, EffectSpec, num, p, pct, popup, slider};

pub const BLEND_MODES: [&str; 4] = ["Screen", "Add", "Normal", "Light Wrap Only"];

fn light_wrap(ctx: &EffectCtx, mut b: Buf) -> Buf {
    let pr = ctx.params;
    let w = b.img.width as usize;
    let h = b.img.height as usize;
    if w == 0 || h == 0 {
        return b;
    }

    let intensity = (pr.f("intensity") / 100.0).clamp(0.0, 3.0) as f32;
    let width_px = (pr.f("width") * b.scale).clamp(0.0, 300.0);
    let pre_blur = (pr.f("preBlur") * b.scale).clamp(0.0, 200.0);
    let luma_thr = (pr.f("lumaThreshold") / 100.0).clamp(0.0, 1.0) as f32;
    let boost = (pr.f("highlightBoost") / 100.0).clamp(0.0, 3.0) as f32;
    let mode = pr.e("blendMode");

    let Some(bg_lp) = ctx.layer_param("backgroundLayer", true) else {
        if mode == 3 {
            b.img = effectcraft_raster::Image::new(b.img.width, b.img.height);
        }
        return b;
    };
    if bg_lp.buf.img.is_empty() || (intensity <= 1e-5 && mode != 3) || width_px <= 1e-4 {
        if mode == 3 {
            b.img = effectcraft_raster::Image::new(b.img.width, b.img.height);
        }
        return b;
    }

    // 1. Build inward edge mask: blur(1 - fg_alpha) * fg_alpha
    let inv_alpha = Plane::from_image(&b.img, |px| (1.0 - px[3]).clamp(0.0, 1.0));
    let sigma_edge = (width_px * 0.45).max(0.5);
    let edge_blur = gauss_plane(&inv_alpha, sigma_edge, sigma_edge);

    // 2. Map background layer pixels into foreground buffer space & apply luma threshold + highlight boost
    let bg_img = &bg_lp.buf.img;
    let bg_off = bg_lp.buf.offset;
    let bg_scale = bg_lp.buf.scale.max(1e-6);
    let inv_fg_scale = 1.0 / b.scale.max(1e-6);

    let mut bg_r = Plane::new(w, h);
    let mut bg_g = Plane::new(w, h);
    let mut bg_bl = Plane::new(w, h);

    // Parallel fill of R, G, B planes from background layer
    let rgb_rows: Vec<(f32, f32, f32)> = (0..w * h)
        .into_par_iter()
        .map(|idx| {
            let x = (idx % w) as f64 + 0.5;
            let y = (idx / w) as f64 + 0.5;
            let lx = (x - b.offset[0]) * inv_fg_scale;
            let ly = (y - b.offset[1]) * inv_fg_scale;
            let bx = (lx * bg_scale + bg_off[0]).floor() as i64;
            let by = (ly * bg_scale + bg_off[1]).floor() as i64;
            let px = bg_img.get(bx.clamp(0, bg_img.width as i64 - 1), by.clamp(0, bg_img.height as i64 - 1));
            let (c, a) = unpremul(px);
            let lum = luminance(c[0], c[1], c[2]);
            let keep = if luma_thr > 1e-4 {
                ((lum - luma_thr) / (1.0 - luma_thr).max(1e-4)).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let gain = a * keep * (1.0 + boost * lum);
            (c[0] * gain, c[1] * gain, c[2] * gain)
        })
        .collect();

    for (i, (r, g, bl)) in rgb_rows.into_iter().enumerate() {
        bg_r.data[i] = r;
        bg_g.data[i] = g;
        bg_bl.data[i] = bl;
    }

    // 3. Soften background light before wrapping
    let sigma_bg = ((width_px * 0.55) + (pre_blur * 0.5)).max(0.5);
    let wrap_r = gauss_plane(&bg_r, sigma_bg, sigma_bg);
    let wrap_g = gauss_plane(&bg_g, sigma_bg, sigma_bg);
    let wrap_bl = gauss_plane(&bg_bl, sigma_bg, sigma_bg);

    // 4. Composite wrapped light onto foreground edges
    b.img.data.par_iter_mut().enumerate().for_each(|(idx, px)| {
        let a = px[3].clamp(0.0, 1.0);
        if a <= 1e-5 {
            if mode == 3 {
                *px = [0.0; 4];
            }
            return;
        }
        let edge = (edge_blur.data[idx] * a * intensity).clamp(0.0, 2.0);
        let lr = wrap_r.data[idx] * edge;
        let lg = wrap_g.data[idx] * edge;
        let lb = wrap_bl.data[idx] * edge;

        let (fg, _) = unpremul(*px);
        *px = match mode {
            // Screen (natural optical spill without blowing out)
            0 => {
                let sr = 1.0 - (1.0 - fg[0].clamp(0.0, 1.0)) * (1.0 - lr.clamp(0.0, 1.0));
                let sg = 1.0 - (1.0 - fg[1].clamp(0.0, 1.0)) * (1.0 - lg.clamp(0.0, 1.0));
                let sb = 1.0 - (1.0 - fg[2].clamp(0.0, 1.0)) * (1.0 - lb.clamp(0.0, 1.0));
                // Preserve HDR overbrights if either exceeds 1.0
                [sr.max(fg[0]) * a, sg.max(fg[1]) * a, sb.max(fg[2]) * a, a]
            }
            // Add (physically linear light wrap)
            1 => [(fg[0] + lr) * a, (fg[1] + lg) * a, (fg[2] + lb) * a, a],
            // Normal (lerp towards wrapped light color)
            2 => {
                let k = edge.clamp(0.0, 1.0);
                [
                    (fg[0] * (1.0 - k) + wrap_r.data[idx] * k) * a,
                    (fg[1] * (1.0 - k) + wrap_g.data[idx] * k) * a,
                    (fg[2] * (1.0 - k) + wrap_bl.data[idx] * k) * a,
                    a,
                ]
            }
            // Light Wrap Only (isolated wrap pass)
            _ => {
                let peak = lr.max(lg).max(lb).clamp(0.0, 1.0);
                [lr * a, lg * a, lb * a, (peak * a).clamp(0.0, 1.0)]
            }
        };
    });

    b
}

pub fn specs() -> Vec<EffectSpec> {
    vec![EffectSpec {
        id: "ec.keying.lightwrap",
        name: "Light Wrap",
        category: "Keying",
        params: vec![
            p("backgroundLayer", "Background Layer", Value::Layer(None), ParamUi::Layer),
            p("intensity", "Intensity", num(50.0), slider(0.0, 200.0, 0.0, 150.0, 1)),
            p("width", "Wrap Width", num(20.0), slider(0.0, 200.0, 0.0, 100.0, 1)),
            p("preBlur", "Background Blur", num(10.0), slider(0.0, 100.0, 0.0, 50.0, 1)),
            p("lumaThreshold", "Luma Threshold", num(0.0), pct()),
            p("highlightBoost", "Highlight Boost", num(25.0), slider(0.0, 200.0, 0.0, 100.0, 1)),
            p("blendMode", "Blend Mode", Value::Enum(0), popup(&BLEND_MODES)),
        ],
        render: light_wrap,
        gpu: false,
        float: true,
    }]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EffectEnv, EffectHost, LayerPixels, run_fx};
    use effectcraft_raster::Image;

    struct BgHost(Image);
    impl EffectHost for BgHost {
        fn layer(&self, _: u64, _: bool) -> Option<LayerPixels> {
            let sz = [self.0.width as f64, self.0.height as f64];
            Some(LayerPixels { buf: Buf { img: self.0.clone(), offset: [0.0, 0.0], scale: 1.0 }, size: sz })
        }
        fn audio(&self, _: u64, _: f64, _: usize, _: u32) -> Option<Vec<f32>> {
            None
        }
    }

    #[test]
    fn light_wrap_bleeds_bright_background_onto_foreground_edge() {
        // Dark opaque subject in center of 64x64 frame
        let mut fg = Image::new(64, 64);
        for y in 16..48 {
            for x in 16..48 {
                fg.set(x, y, [0.05, 0.05, 0.05, 1.0]);
            }
        }
        // Bright warm background
        let bg = Image::filled(64, 64, [1.0, 0.7, 0.2, 1.0]);
        let host = BgHost(bg);
        let env = EffectEnv { host: Some(&host), ..Default::default() };
        let out = run_fx(
            "ec.keying.lightwrap",
            &[("backgroundLayer", Value::Layer(Some(2))), ("intensity", num(100.0)), ("width", num(12.0))],
            fg,
            0.0,
            env,
        );
        let edge_px = out.img.get(16, 32);
        let center_px = out.img.get(32, 32);
        let outside_px = out.img.get(4, 32);
        assert!(edge_px[0] > 0.3, "edge should pick up bright red/warm wrap: {edge_px:?}");
        assert!(edge_px[0] > center_px[0] * 2.0, "center stays dark while edge wraps: edge={edge_px:?} center={center_px:?}");
        assert_eq!(outside_px[3], 0.0, "transparent outside stays transparent");
    }
}
