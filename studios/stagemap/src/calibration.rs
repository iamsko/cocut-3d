//! 3x3 DLT projective homography solver, inverse bilinear keystone warp,
//! output connection config, and alignment test-pattern renderer.

use serde::{Deserialize, Serialize};

/// Projector output transport mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputConnectionMode {
    #[default]
    HdmiDirect,
    WifiScreenCast,
    UsbCDisplayPort,
    VirtualPreview,
}

impl OutputConnectionMode {
    pub const fn slug(self) -> &'static str {
        match self {
            Self::HdmiDirect => "hdmi_direct",
            Self::WifiScreenCast => "wifi_screen_cast",
            Self::UsbCDisplayPort => "usb_c_display_port",
            Self::VirtualPreview => "virtual_preview",
        }
    }
}

/// Four-corner keystone calibration state and cached homography matrices.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KeystoneCalibration {
    pub enabled: bool,
    pub show_test_pattern: bool,
    /// Normalized `[x, y]` corners in TL, TR, BR, BL order inside destination output.
    pub dst_corners: [[f32; 2]; 4],
    /// Forward 3x3 homography mapping normalized source quad -> destination quad.
    pub homography: [[f32; 3]; 3],
    pub output_mode: OutputConnectionMode,
    pub output_label: String,
    pub brightness: f32,
}

impl Default for KeystoneCalibration {
    fn default() -> Self {
        Self {
            enabled: false,
            show_test_pattern: false,
            dst_corners: [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            homography: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            output_mode: OutputConnectionMode::HdmiDirect,
            output_label: "Main Projector".into(),
            brightness: 1.0,
        }
    }
}

impl KeystoneCalibration {
    /// Recompute the exact 3x3 homography from unit square -> `dst_corners`.
    pub fn recompute(&mut self) -> Option<[[f32; 3]; 3]> {
        let src = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let h = solve_homography_4pt(src, self.dst_corners)?;
        self.homography = h;
        Some(h)
    }
}

/// Exact 4-point DLT projective homography solver via Gaussian elimination with
/// partial pivoting. Returns `None` for degenerate, non-finite, or collinear quads.
pub fn solve_homography_4pt(src: [[f32; 2]; 4], dst: [[f32; 2]; 4]) -> Option<[[f32; 3]; 3]> {
    for pt in src.iter().chain(dst.iter()) {
        if !pt[0].is_finite() || !pt[1].is_finite() {
            return None;
        }
    }
    if has_collinear_triple(src) || has_collinear_triple(dst) {
        return None;
    }

    // Build 8x9 augmented system A * h = b where h = [h00, h01, h02, h10, h11, h12, h20, h21], h22 = 1.
    let mut mat = [[0.0_f64; 9]; 8];
    for i in 0..4 {
        let x = f64::from(src[i][0]);
        let y = f64::from(src[i][1]);
        let u = f64::from(dst[i][0]);
        let v = f64::from(dst[i][1]);

        let r0 = i * 2;
        mat[r0][0] = x;
        mat[r0][1] = y;
        mat[r0][2] = 1.0;
        mat[r0][6] = -u * x;
        mat[r0][7] = -u * y;
        mat[r0][8] = u;

        let r1 = r0 + 1;
        mat[r1][3] = x;
        mat[r1][4] = y;
        mat[r1][5] = 1.0;
        mat[r1][6] = -v * x;
        mat[r1][7] = -v * y;
        mat[r1][8] = v;
    }

    let h = solve_linear_8x8(&mut mat)?;
    if h.iter().any(|v| !v.is_finite()) {
        return None;
    }
    Some([
        [h[0] as f32, h[1] as f32, h[2] as f32],
        [h[3] as f32, h[4] as f32, h[5] as f32],
        [h[6] as f32, h[7] as f32, 1.0],
    ])
}

/// Apply a 3x3 homography matrix to a 2D point, returning `None` near horizon (`w ≈ 0`).
pub fn project_point(h: [[f32; 3]; 3], pt: [f32; 2]) -> Option<[f32; 2]> {
    let x = f64::from(pt[0]);
    let y = f64::from(pt[1]);
    let u = f64::from(h[0][0]) * x + f64::from(h[0][1]) * y + f64::from(h[0][2]);
    let v = f64::from(h[1][0]) * x + f64::from(h[1][1]) * y + f64::from(h[1][2]);
    let w = f64::from(h[2][0]) * x + f64::from(h[2][1]) * y + f64::from(h[2][2]);
    if !w.is_finite() || w.abs() < 1e-8 {
        return None;
    }
    Some([(u / w) as f32, (v / w) as f32])
}

/// Invert a 3x3 matrix using exact cofactor expansion. Returns `None` if singular.
pub fn invert_3x3(m: [[f32; 3]; 3]) -> Option<[[f32; 3]; 3]> {
    let a = f64::from(m[0][0]);
    let b = f64::from(m[0][1]);
    let c = f64::from(m[0][2]);
    let d = f64::from(m[1][0]);
    let e = f64::from(m[1][1]);
    let f = f64::from(m[1][2]);
    let g = f64::from(m[2][0]);
    let h = f64::from(m[2][1]);
    let i = f64::from(m[2][2]);

    let c00 = e * i - f * h;
    let c01 = -(d * i - f * g);
    let c02 = d * h - e * g;
    let det = a * c00 + b * c01 + c * c02;
    if !det.is_finite() || det.abs() < 1e-12 {
        return None;
    }
    let inv = 1.0 / det;
    Some([
        [
            (c00 * inv) as f32,
            (-(b * i - c * h) * inv) as f32,
            ((b * f - c * e) * inv) as f32,
        ],
        [
            (c01 * inv) as f32,
            ((a * i - c * g) * inv) as f32,
            (-(a * f - c * d) * inv) as f32,
        ],
        [
            (c02 * inv) as f32,
            (-(a * h - b * g) * inv) as f32,
            ((a * e - b * d) * inv) as f32,
        ],
    ])
}

/// Apply inverse bilinear perspective keystone warp onto an RGBA frame.
pub fn apply_keystone_warp(
    src_rgba: &[u8],
    width: u32,
    height: u32,
    homography: [[f32; 3]; 3],
) -> Vec<u8> {
    let expected = (width as usize).saturating_mul(height as usize).saturating_mul(4);
    if width == 0 || height == 0 || src_rgba.len() != expected {
        return src_rgba.to_vec();
    }
    let Some(inv_h) = invert_3x3(homography) else {
        return src_rgba.to_vec();
    };
    let mut out = vec![0u8; expected];
    let fw = (width as f32 - 1.0).max(1.0);
    let fh = (height as f32 - 1.0).max(1.0);

    for y in 0..height {
        let ny = (y as f32) / fh;
        for x in 0..width {
            let nx = (x as f32) / fw;
            let dst_off = ((y as usize) * (width as usize) + (x as usize)) * 4;
            if let Some([su, sv]) = project_point(inv_h, [nx, ny])
                && (0.0..=1.0).contains(&su)
                && (0.0..=1.0).contains(&sv)
            {
                let px = sample_bilinear_rgba(src_rgba, width, height, su * fw, sv * fh);
                out[dst_off..dst_off + 4].copy_from_slice(&px);
            } else {
                out[dst_off..dst_off + 4].copy_from_slice(&[6, 8, 12, 255]);
            }
        }
    }
    out
}

/// Render an alignment crosshair and checkerboard calibration test grid.
pub fn render_test_pattern(width: u32, height: u32) -> Vec<u8> {
    let w = width.max(1);
    let h = height.max(1);
    let mut out = vec![0u8; (w as usize) * (h as usize) * 4];
    let cell = (w.min(h) / 10).max(4);
    let cx = w / 2;
    let cy = h / 2;
    let max_r = (w.min(h) as f32) * 0.42;

    for y in 0..h {
        for x in 0..w {
            let off = ((y as usize) * (w as usize) + (x as usize)) * 4;
            let checker = ((x / cell) + (y / cell)) % 2 == 0;
            let mut rgba = if checker {
                [26u8, 31, 42, 255]
            } else {
                [14u8, 17, 24, 255]
            };

            if x % cell == 0 || y % cell == 0 {
                rgba = [56, 68, 92, 255];
            }
            let border = x < 3 || y < 3 || x + 3 >= w || y + 3 >= h;
            if border {
                rgba = [59, 130, 246, 255];
            }
            let dx = x as f32 - cx as f32;
            let dy = y as f32 - cy as f32;
            let dist = (dx * dx + dy * dy).sqrt();
            if (dist - max_r).abs() < 1.5 || (dist - max_r * 0.5).abs() < 1.2 {
                rgba = [236, 239, 244, 255];
            }
            if x.abs_diff(cx) <= 1 || y.abs_diff(cy) <= 1 {
                rgba = [16, 185, 129, 255];
            }
            out[off..off + 4].copy_from_slice(&rgba);
        }
    }
    out
}

fn has_collinear_triple(pts: [[f32; 2]; 4]) -> bool {
    let triples = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)];
    for (i, j, k) in triples {
        let ax = f64::from(pts[j][0] - pts[i][0]);
        let ay = f64::from(pts[j][1] - pts[i][1]);
        let bx = f64::from(pts[k][0] - pts[i][0]);
        let by = f64::from(pts[k][1] - pts[i][1]);
        let cross = (ax * by - ay * bx).abs();
        if cross < 1e-5 {
            return true;
        }
    }
    false
}

fn solve_linear_8x8(mat: &mut [[f64; 9]; 8]) -> Option<[f64; 8]> {
    for col in 0..8 {
        let mut pivot_row = col;
        let mut pivot_abs = mat[col][col].abs();
        for row in (col + 1)..8 {
            let v = mat[row][col].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = row;
            }
        }
        if pivot_abs < 1e-10 {
            return None;
        }
        if pivot_row != col {
            mat.swap(col, pivot_row);
        }
        let pivot = mat[col][col];
        for entry in &mut mat[col][col..9] {
            *entry /= pivot;
        }
        for row in 0..8 {
            if row == col {
                continue;
            }
            let factor = mat[row][col];
            if factor.abs() < 1e-14 {
                continue;
            }
            for c in col..9 {
                mat[row][c] -= factor * mat[col][c];
            }
        }
    }
    let mut x = [0.0_f64; 8];
    for r in 0..8 {
        x[r] = mat[r][8];
    }
    Some(x)
}

fn sample_bilinear_rgba(buf: &[u8], w: u32, h: u32, x: f32, y: f32) -> [u8; 4] {
    let x0 = x.floor().clamp(0.0, (w - 1) as f32) as u32;
    let y0 = y.floor().clamp(0.0, (h - 1) as f32) as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;

    let read = |px: u32, py: u32| -> [f32; 4] {
        let off = ((py as usize) * (w as usize) + (px as usize)) * 4;
        [
            f32::from(buf[off]),
            f32::from(buf[off + 1]),
            f32::from(buf[off + 2]),
            f32::from(buf[off + 3]),
        ]
    };
    let p00 = read(x0, y0);
    let p10 = read(x1, y0);
    let p01 = read(x0, y1);
    let p11 = read(x1, y1);
    let mut out = [0u8; 4];
    for c in 0..4 {
        let top = p00[c] * (1.0 - fx) + p10[c] * fx;
        let bot = p01[c] * (1.0 - fx) + p11[c] * fx;
        out[c] = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0) as u8;
    }
    out
}
