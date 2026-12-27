//! 6. Data-Driven Motion Templates.
//!
//! Parameterized animated stat counters (with easing & formatting), animated bar/line/area charts,
//! arc-length map route trim-path animator, and auto-sizing pinned callout pointers.

use effectcraft_raster::Image;
use serde::{Deserialize, Serialize};

use super::{alpha_over, premul};

/// Easing curves for data-driven motion graphics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum EaseKind {
    Linear,
    #[default]
    EaseOutCubic,
    EaseInOutCubic,
    EaseOutExpo,
    Spring,
}

/// Evaluate easing function at normalized progress `t in 0..=1`.
pub fn eval_ease(kind: EaseKind, t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    match kind {
        EaseKind::Linear => t,
        EaseKind::EaseOutCubic => 1.0 - (1.0 - t).powi(3),
        EaseKind::EaseInOutCubic => {
            if t < 0.5 { 4.0 * t * t * t } else { 1.0 - (-2.0 * t + 2.0).powi(3) * 0.5 }
        }
        EaseKind::EaseOutExpo => {
            if t >= 1.0 { 1.0 } else { 1.0 - (2.0_f64).powf(-10.0 * t) }
        }
        EaseKind::Spring => {
            if t >= 1.0 {
                1.0
            } else {
                1.0 - (-6.0 * t).exp() * (t * 14.0).cos()
            }
        }
    }
}

/// Animated numeric stat counter template.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StatCounterConfig {
    pub start_val: f64,
    pub end_val: f64,
    pub prefix: String,
    pub suffix: String,
    pub decimals: usize,
    pub thousands_sep: bool,
    pub ease: EaseKind,
    pub text_color: [f32; 3],
    pub bg_color: [f32; 4],
}

impl Default for StatCounterConfig {
    fn default() -> Self {
        Self {
            start_val: 0.0,
            end_val: 12500.0,
            prefix: "$".into(),
            suffix: "+".into(),
            decimals: 0,
            thousands_sep: true,
            ease: EaseKind::EaseOutCubic,
            text_color: [0.96, 0.98, 1.0],
            bg_color: [0.09, 0.11, 0.15, 0.92],
        }
    }
}

/// Format an animated stat counter value at normalized progress `t in 0..=1`.
pub fn format_stat_counter(cfg: &StatCounterConfig, progress: f64) -> String {
    let e = eval_ease(cfg.ease, progress);
    let val = cfg.start_val + (cfg.end_val - cfg.start_val) * e;
    let neg = val < 0.0;
    let abs_val = val.abs();
    let dec = cfg.decimals.min(6);
    let raw = format!("{abs_val:.dec$}");
    let (int_part, frac_part) = match raw.split_once('.') {
        Some((i, f)) => (i, Some(f)),
        None => (raw.as_str(), None),
    };
    let grouped = if cfg.thousands_sep && int_part.len() > 3 {
        let bytes = int_part.as_bytes();
        let mut s = String::with_capacity(bytes.len() + bytes.len() / 3);
        for (idx, &b) in bytes.iter().enumerate() {
            if idx > 0 && (bytes.len() - idx) % 3 == 0 {
                s.push(',');
            }
            s.push(b as char);
        }
        s
    } else {
        int_part.to_string()
    };
    let sign = if neg { "-" } else { "" };
    match frac_part {
        Some(f) => format!("{sign}{}{grouped}.{f}{}", cfg.prefix, cfg.suffix),
        None => format!("{sign}{}{grouped}{}", cfg.prefix, cfg.suffix),
    }
}

/// Compact 5x7 crisp bitmap glyph rows for self-contained CPU motion graphics templates.
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        '$' => [0b00100, 0b01111, 0b10100, 0b01110, 0b00101, 0b11110, 0b00100],
        '%' => [0b11001, 0b11010, 0b00010, 0b00100, 0b01000, 0b01011, 0b10011],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        ',' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00110, 0b00100, 0b01000],
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        ' ' => [0; 7],
        _ => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
    }
}

fn draw_rect(img: &mut Image, rect: [f32; 4], radius: f32, color: [f32; 4]) {
    let [x0, y0, x1, y1] = rect;
    let r = radius.min((x1 - x0).max(0.0) * 0.5).min((y1 - y0).max(0.0) * 0.5).max(0.0);
    let ix0 = x0.floor().max(0.0) as u32;
    let iy0 = y0.floor().max(0.0) as u32;
    let ix1 = x1.ceil().min(img.width as f32) as u32;
    let iy1 = y1.ceil().min(img.height as f32) as u32;
    let cx = (x0 + x1) * 0.5;
    let cy = (y0 + y1) * 0.5;
    let hx = ((x1 - x0) * 0.5 - r).max(0.0);
    let hy = ((y1 - y0) * 0.5 - r).max(0.0);

    for y in iy0..iy1 {
        let py = y as f32 + 0.5;
        for x in ix0..ix1 {
            let px = x as f32 + 0.5;
            let qx = (px - cx).abs() - hx;
            let qy = (py - cy).abs() - hy;
            let sd = qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0) - r;
            let cov = (0.5 - sd).clamp(0.0, 1.0);
            if cov > 0.0 {
                let src = premul([color[0], color[1], color[2]], color[3] * cov);
                let idx = img.idx(x, y);
                if let Some(d) = img.data.get_mut(idx) {
                    *d = alpha_over(*d, src);
                }
            }
        }
    }
}

fn fill_pixel_block(img: &mut Image, px0: i32, py0: i32, size: i32, color: [f32; 3], alpha: f32) {
    let src = premul(color, alpha);
    for dy in 0..size {
        let y = py0 + dy;
        if y < 0 || (y as u32) >= img.height {
            continue;
        }
        for dx in 0..size {
            let x = px0 + dx;
            if x >= 0 && (x as u32) < img.width {
                let idx = img.idx(x as u32, y as u32);
                if let Some(d) = img.data.get_mut(idx) {
                    *d = alpha_over(*d, src);
                }
            }
        }
    }
}

fn draw_text(img: &mut Image, text: &str, origin: [f32; 2], scale: u32, color: [f32; 3], alpha: f32) {
    let s = scale.max(1) as i32;
    let adv = s * 6;
    for (ci, ch) in text.chars().enumerate() {
        let rows = glyph_5x7(ch);
        let ox = origin[0].round() as i32 + ci as i32 * adv;
        let oy = origin[1].round() as i32;
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (bits & (1 << (4 - rx))) != 0 {
                    fill_pixel_block(img, ox + rx * s, oy + ry as i32 * s, s, color, alpha);
                }
            }
        }
    }
}

fn draw_segment(img: &mut Image, a: [f32; 2], b: [f32; 2], radius: f32, color: [f32; 4]) {
    let r = radius.max(0.75);
    let x0 = (a[0].min(b[0]) - r - 1.5).floor().max(0.0) as u32;
    let y0 = (a[1].min(b[1]) - r - 1.5).floor().max(0.0) as u32;
    let x1 = (a[0].max(b[0]) + r + 1.5).ceil().min(img.width as f32) as u32;
    let y1 = (a[1].max(b[1]) + r + 1.5).ceil().min(img.height as f32) as u32;
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len2 = abx * abx + aby * aby;
    for y in y0..y1 {
        let py = y as f32 + 0.5;
        for x in x0..x1 {
            let px = x as f32 + 0.5;
            let t = if len2 > 1e-5 { ((px - a[0]) * abx + (py - a[1]) * aby) / len2 } else { 0.0 }.clamp(0.0, 1.0);
            let d = (px - (a[0] + abx * t)).hypot(py - (a[1] + aby * t));
            let cov = (r + 0.5 - d).clamp(0.0, 1.0);
            if cov > 0.0 {
                let idx = img.idx(x, y);
                if let Some(slot) = img.data.get_mut(idx) {
                    *slot = alpha_over(*slot, premul([color[0], color[1], color[2]], color[3] * cov));
                }
            }
        }
    }
}

/// Render an animated stat counter card.
pub fn render_stat_counter(cfg: &StatCounterConfig, progress: f64, width: u32, height: u32) -> Image {
    let mut img = Image::new(width, height);
    if width == 0 || height == 0 {
        return img;
    }
    let label = format_stat_counter(cfg, progress);
    let pad = (width.min(height) as f32 * 0.08).max(6.0);
    draw_rect(&mut img, [pad, pad, width as f32 - pad, height as f32 - pad], 12.0, cfg.bg_color);
    let chars = label.chars().count().max(1) as f32;
    let scale = (((width as f32 - pad * 3.0) / (chars * 6.0)).min((height as f32 - pad * 3.0) / 7.0)).floor().max(1.0) as u32;
    let text_w = chars * (scale * 6) as f32;
    let text_h = (scale * 7) as f32;
    draw_text(&mut img, &label, [(width as f32 - text_w) * 0.5, (height as f32 - text_h) * 0.5], scale, cfg.text_color, 1.0);
    img
}

/// Chart visual style.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChartKind {
    #[default]
    Bar,
    Line,
    Area,
}

/// Parameterized animated bar / line / area chart configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DataChartConfig {
    pub kind: ChartKind,
    pub values: Vec<f64>,
    pub colors: Vec<[f32; 3]>,
    pub ease: EaseKind,
    pub grid_lines: usize,
    pub padding_px: f32,
}

impl Default for DataChartConfig {
    fn default() -> Self {
        Self {
            kind: ChartKind::Bar,
            values: vec![24.0, 58.0, 42.0, 88.0, 71.0, 96.0],
            colors: vec![[0.24, 0.64, 1.0], [0.30, 0.85, 0.68], [0.98, 0.62, 0.24]],
            ease: EaseKind::EaseOutCubic,
            grid_lines: 4,
            padding_px: 24.0,
        }
    }
}

/// Render an animated bar, line, or area chart at `progress in 0..=1`.
pub fn render_data_chart(cfg: &DataChartConfig, progress: f64, width: u32, height: u32) -> Image {
    let mut img = Image::new(width, height);
    if width == 0 || height == 0 || cfg.values.is_empty() {
        return img;
    }
    let max_pad = ((width.min(height) as f32) * 0.35).max(1.0);
    let pad = cfg.padding_px.clamp(1.0, max_pad);
    let left = pad;
    let right = (width as f32 - pad).max(left + 4.0);
    let top = pad;
    let bottom = (height as f32 - pad).max(top + 4.0);
    let plot_w = right - left;
    let plot_h = bottom - top;

    for g in 0..=cfg.grid_lines.min(10) {
        let frac = g as f32 / cfg.grid_lines.max(1) as f32;
        let y = top + plot_h * frac;
        draw_segment(&mut img, [left, y], [right, y], 0.75, [0.4, 0.45, 0.55, 0.35]);
    }

    let max_val = cfg.values.iter().copied().fold(1e-6_f64, f64::max);
    let n = cfg.values.len();
    match cfg.kind {
        ChartKind::Bar => {
            let slot_w = plot_w / n as f32;
            let bar_w = (slot_w * 0.65).max(2.0);
            for (i, &val) in cfg.values.iter().enumerate() {
                let stagger = (i as f64 / n.max(1) as f64) * 0.35;
                let local_t = ((progress - stagger) / (1.0 - stagger).max(0.05)).clamp(0.0, 1.0);
                let h = ((val.max(0.0) / max_val) * eval_ease(cfg.ease, local_t)) as f32 * plot_h;
                let bx0 = left + i as f32 * slot_w + (slot_w - bar_w) * 0.5;
                let col = cfg.colors.get(i % cfg.colors.len().max(1)).copied().unwrap_or([0.3, 0.7, 1.0]);
                draw_rect(&mut img, [bx0, bottom - h, bx0 + bar_w, bottom], (bar_w * 0.18).min(6.0), [col[0], col[1], col[2], 0.96]);
            }
        }
        ChartKind::Line | ChartKind::Area => {
            let pts: Vec<[f64; 2]> = cfg
                .values
                .iter()
                .enumerate()
                .map(|(i, &val)| {
                    let u = if n > 1 { i as f64 / (n - 1) as f64 } else { 0.5 };
                    let x = f64::from(left) + u * f64::from(plot_w);
                    let y = f64::from(bottom) - (val.max(0.0) / max_val) * f64::from(plot_h);
                    [x, y]
                })
                .collect();
            let trimmed = trim_polyline(&pts, 0.0, eval_ease(cfg.ease, progress));
            let col = cfg.colors.first().copied().unwrap_or([0.28, 0.76, 1.0]);
            if matches!(cfg.kind, ChartKind::Area) && trimmed.len() >= 2 {
                for seg in trimmed.windows(2) {
                    let x0 = seg[0][0].min(seg[1][0]).floor().max(0.0) as u32;
                    let x1 = seg[0][0].max(seg[1][0]).ceil().min(f64::from(width)) as u32;
                    let dx = (seg[1][0] - seg[0][0]).abs().max(1e-5);
                    for x in x0..x1 {
                        let frac = ((f64::from(x) - seg[0][0]) / dx).clamp(0.0, 1.0);
                        let y_top = (seg[0][1] + (seg[1][1] - seg[0][1]) * frac) as f32;
                        draw_rect(&mut img, [x as f32, y_top, x as f32 + 1.0, bottom], 0.0, [col[0], col[1], col[2], 0.22]);
                    }
                }
            }
            for seg in trimmed.windows(2) {
                draw_segment(&mut img, [seg[0][0] as f32, seg[0][1] as f32], [seg[1][0] as f32, seg[1][1] as f32], 2.2, [col[0], col[1], col[2], 1.0]);
            }
            if let Some(&head) = trimmed.last() {
                draw_segment(&mut img, [head[0] as f32, head[1] as f32], [head[0] as f32, head[1] as f32], 4.5, [1.0, 1.0, 1.0, 1.0]);
            }
        }
    }
    img
}

/// Arc-length trim-path extractor for map routes and animated lines.
pub fn trim_polyline(pts: &[[f64; 2]], trim_start: f64, trim_end: f64) -> Vec<[f64; 2]> {
    if pts.len() < 2 {
        return pts.to_vec();
    }
    let a = trim_start.clamp(0.0, 1.0);
    let b = trim_end.clamp(0.0, 1.0);
    if b <= a + 1e-6 {
        return Vec::new();
    }
    let mut cum = Vec::with_capacity(pts.len());
    cum.push(0.0);
    for w in pts.windows(2) {
        let len = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
        let prev = cum.last().copied().unwrap_or(0.0);
        cum.push(prev + len);
    }
    let total = cum.last().copied().unwrap_or(0.0);
    if total <= 1e-9 {
        return vec![pts[0]];
    }
    let s0 = a * total;
    let s1 = b * total;
    let mut out = Vec::new();
    for i in 0..(pts.len() - 1) {
        let d0 = cum[i];
        let d1 = cum[i + 1];
        if d1 < s0 || d0 > s1 || d1 <= d0 + 1e-12 {
            continue;
        }
        let seg_len = d1 - d0;
        let t0 = ((s0 - d0) / seg_len).clamp(0.0, 1.0);
        let t1 = ((s1 - d0) / seg_len).clamp(0.0, 1.0);
        let p0 = [pts[i][0] + (pts[i + 1][0] - pts[i][0]) * t0, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * t0];
        let p1 = [pts[i][0] + (pts[i + 1][0] - pts[i][0]) * t1, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * t1];
        if out.is_empty() {
            out.push(p0);
        }
        out.push(p1);
    }
    out
}

/// Animated map route configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MapRouteConfig {
    pub waypoints: Vec<[f64; 2]>,
    pub trim_start: f64,
    pub trim_end: f64,
    pub stroke_width: f32,
    pub route_color: [f32; 3],
    pub head_dot_radius: f32,
}

impl Default for MapRouteConfig {
    fn default() -> Self {
        Self {
            waypoints: vec![[40.0, 140.0], [120.0, 95.0], [210.0, 110.0], [290.0, 48.0]],
            trim_start: 0.0,
            trim_end: 0.75,
            stroke_width: 4.0,
            route_color: [1.0, 0.36, 0.22],
            head_dot_radius: 6.5,
        }
    }
}

/// Render an animated map route with trimmed path and glowing head marker.
pub fn render_map_route(cfg: &MapRouteConfig, width: u32, height: u32) -> Image {
    let mut img = Image::new(width, height);
    let trimmed = trim_polyline(&cfg.waypoints, cfg.trim_start, cfg.trim_end);
    let r = (cfg.stroke_width * 0.5).max(1.0);
    for seg in trimmed.windows(2) {
        draw_segment(&mut img, [seg[0][0] as f32, seg[0][1] as f32], [seg[1][0] as f32, seg[1][1] as f32], r, [cfg.route_color[0], cfg.route_color[1], cfg.route_color[2], 1.0]);
    }
    if let Some(&head) = trimmed.last() {
        let p = [head[0] as f32, head[1] as f32];
        draw_segment(&mut img, p, p, cfg.head_dot_radius * 1.4, [cfg.route_color[0], cfg.route_color[1], cfg.route_color[2], 0.35]);
        draw_segment(&mut img, p, p, cfg.head_dot_radius, [1.0, 1.0, 1.0, 1.0]);
    }
    img
}

/// Auto-sizing pinned callout pointer configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalloutConfig {
    pub anchor: [f64; 2],
    pub label_offset: [f64; 2],
    pub title: String,
    pub subtitle: String,
    pub accent_color: [f32; 3],
    pub reveal_progress: f64,
}

impl Default for CalloutConfig {
    fn default() -> Self {
        Self {
            anchor: [110.0, 130.0],
            label_offset: [95.0, -58.0],
            title: "PEAK SPEED".into(),
            subtitle: "142 KM/H".into(),
            accent_color: [0.22, 0.78, 1.0],
            reveal_progress: 1.0,
        }
    }
}

/// Computed auto-sized callout geometry (for UI overlay or engine inspection).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CalloutLayout {
    pub anchor: [f64; 2],
    pub elbow: [f64; 2],
    pub box_rect: [f64; 4],
}

/// Compute auto-sizing bounding rectangle and elbow leader line for a [`CalloutConfig`].
pub fn compute_callout_layout(cfg: &CalloutConfig) -> CalloutLayout {
    let max_chars = cfg.title.chars().count().max(cfg.subtitle.chars().count()).max(4) as f64;
    let box_w = (max_chars * 12.0 + 24.0).clamp(90.0, 420.0);
    let box_h = if cfg.subtitle.is_empty() { 34.0 } else { 54.0 };
    let elbow = [cfg.anchor[0] + cfg.label_offset[0] * 0.55, cfg.anchor[1] + cfg.label_offset[1]];
    let box_x0 = if cfg.label_offset[0] >= 0.0 {
        cfg.anchor[0] + cfg.label_offset[0]
    } else {
        cfg.anchor[0] + cfg.label_offset[0] - box_w
    };
    let box_y0 = elbow[1] - box_h * 0.5;
    CalloutLayout { anchor: cfg.anchor, elbow, box_rect: [box_x0, box_y0, box_x0 + box_w, box_y0 + box_h] }
}

/// Render an auto-sizing animated pinned callout pointer.
pub fn render_callout(cfg: &CalloutConfig, width: u32, height: u32) -> Image {
    let mut img = Image::new(width, height);
    let layout = compute_callout_layout(cfg);
    let p = cfg.reveal_progress.clamp(0.0, 1.0);
    let connect_x = if cfg.label_offset[0] >= 0.0 { layout.box_rect[0] } else { layout.box_rect[2] };
    let leader = trim_polyline(&[layout.anchor, layout.elbow, [connect_x, layout.elbow[1]]], 0.0, (p * 1.6).min(1.0));
    let acc = cfg.accent_color;
    draw_segment(&mut img, [layout.anchor[0] as f32, layout.anchor[1] as f32], [layout.anchor[0] as f32, layout.anchor[1] as f32], 5.0, [acc[0], acc[1], acc[2], 1.0]);
    for seg in leader.windows(2) {
        draw_segment(&mut img, [seg[0][0] as f32, seg[0][1] as f32], [seg[1][0] as f32, seg[1][1] as f32], 1.6, [acc[0], acc[1], acc[2], 0.95]);
    }
    let box_t = ((p - 0.35) / 0.65).clamp(0.0, 1.0) as f32;
    if box_t > 0.01 {
        let r = [layout.box_rect[0] as f32, layout.box_rect[1] as f32, layout.box_rect[2] as f32, layout.box_rect[3] as f32];
        draw_rect(&mut img, r, 6.0, [0.08, 0.10, 0.14, 0.92 * box_t]);
        draw_rect(&mut img, [r[0], r[1], r[0] + 4.0, r[3]], 2.0, [acc[0], acc[1], acc[2], box_t]);
        draw_text(&mut img, &cfg.title, [r[0] + 12.0, r[1] + 9.0], 2, [0.96, 0.98, 1.0], box_t);
        if !cfg.subtitle.is_empty() {
            draw_text(&mut img, &cfg.subtitle, [r[0] + 12.0, r[1] + 30.0], 2, acc, box_t);
        }
    }
    img
}

#[cfg(test)]
mod tests {
    use super::{
        CalloutConfig, DataChartConfig, MapRouteConfig, StatCounterConfig, compute_callout_layout, format_stat_counter, render_callout,
        render_data_chart, render_map_route, render_stat_counter, trim_polyline,
    };

    #[test]
    fn stat_counter_formats_and_renders() {
        let cfg = StatCounterConfig { start_val: 0.0, end_val: 12345.67, prefix: "$".into(), suffix: "".into(), decimals: 2, ..StatCounterConfig::default() };
        assert_eq!(format_stat_counter(&cfg, 1.0), "$12,345.67");
        assert_eq!(format_stat_counter(&cfg, 0.0), "$0.00");
        let img = render_stat_counter(&cfg, 0.75, 240, 80);
        assert!(img.data.iter().any(|p| p[3] > 0.8));
    }

    #[test]
    fn chart_route_and_callout_produce_valid_geometry_and_pixels() {
        let chart = render_data_chart(&DataChartConfig::default(), 0.8, 256, 160);
        assert!(chart.data.iter().any(|p| p[3] > 0.8));

        let trimmed = trim_polyline(&[[0.0, 0.0], [100.0, 0.0], [100.0, 100.0]], 0.25, 0.75);
        assert!(trimmed.len() >= 3);
        let route = render_map_route(&MapRouteConfig::default(), 320, 180);
        assert!(route.data.iter().any(|p| p[3] > 0.8));

        let callout_cfg = CalloutConfig::default();
        let layout = compute_callout_layout(&callout_cfg);
        assert!(layout.box_rect[2] > layout.box_rect[0] + 80.0);
        let callout = render_callout(&callout_cfg, 320, 180);
        assert!(callout.data.iter().any(|p| p[3] > 0.8));
    }
}
