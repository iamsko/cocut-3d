//! Multi-layer 2D cel animation exposure sheet, pressure-interpolated strokes,
//! configurable previous-red / next-blue onion-skinning, and light-table rotation.

use serde::{Deserialize, Serialize};

use crate::math::{Rgba8, Vec2, blend_over_pixel, f32_to_u8, point_segment_distance_sq, sanitize_f32};

/// Traditional hand-drawn animation frame role on the exposure sheet.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameTag {
    #[default]
    Key,
    Breakdown,
    Inbetween,
}

impl FrameTag {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Key => "Key",
            Self::Breakdown => "Breakdown",
            Self::Inbetween => "Inbetween",
        }
    }

    pub const fn short_code(self) -> &'static str {
        match self {
            Self::Key => "K",
            Self::Breakdown => "B",
            Self::Inbetween => "I",
        }
    }
}

/// Vector brush feel for cel drawing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BrushStyle {
    #[default]
    Ink,
    Pencil,
    Marker,
    Eraser,
}

/// Single stylus / pointer sample along a cel stroke.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct StrokePoint {
    pub pos: Vec2,
    /// Normalized pen pressure in `0.0..=1.0`.
    pub pressure: f32,
}

impl StrokePoint {
    #[inline]
    pub fn new(x: f32, y: f32, pressure: f32) -> Self {
        Self {
            pos: Vec2::new(x, y).sanitize(),
            pressure: sanitize_f32(pressure, 0.5).clamp(0.05, 1.0),
        }
    }
}

/// A variable-pressure vector cel stroke.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CelStroke {
    pub id: u64,
    pub points: Vec<StrokePoint>,
    pub color: Rgba8,
    pub base_width: f32,
    pub style: BrushStyle,
}

impl CelStroke {
    /// Subdivide control points with Catmull-Rom position and smooth pressure interpolation.
    pub fn sample_interpolated(&self, max_step_px: f32) -> Vec<StrokePoint> {
        let n = self.points.len();
        if n == 0 {
            return Vec::new();
        }
        if n == 1 {
            return vec![self.points[0]];
        }
        let step = sanitize_f32(max_step_px, 2.0).clamp(0.5, 32.0);
        let mut out = Vec::with_capacity(n * 4);
        for i in 0..(n - 1) {
            let p0 = self.points[i.saturating_sub(1)];
            let p1 = self.points[i];
            let p2 = self.points[i + 1];
            let p3 = self.points[(i + 2).min(n - 1)];
            let seg_len = p1.pos.distance(p2.pos);
            let substeps = ((seg_len / step).ceil() as usize).clamp(1, 64);
            for s in 0..substeps {
                let t = (s as f32) / (substeps as f32);
                out.push(catmull_rom_stroke_point(p0, p1, p2, p3, t));
            }
        }
        if let Some(&last) = self.points.last() {
            out.push(last);
        }
        out
    }
}

fn catmull_rom_stroke_point(
    p0: StrokePoint,
    p1: StrokePoint,
    p2: StrokePoint,
    p3: StrokePoint,
    t: f32,
) -> StrokePoint {
    let t2 = t * t;
    let t3 = t2 * t;
    let interp = |a: f32, b: f32, c: f32, d: f32| -> f32 {
        0.5 * ((2.0 * b)
            + (-a + c) * t
            + (2.0 * a - 5.0 * b + 4.0 * c - d) * t2
            + (-a + 3.0 * b - 3.0 * c + d) * t3)
    };
    let x = interp(p0.pos.x, p1.pos.x, p2.pos.x, p3.pos.x);
    let y = interp(p0.pos.y, p1.pos.y, p2.pos.y, p3.pos.y);
    let p = interp(p0.pressure, p1.pressure, p2.pressure, p3.pressure);
    StrokePoint::new(x, y, p)
}

/// Optional raster RGBA cel bitmap attached to a cel frame.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RasterCel {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl RasterCel {
    pub fn blank(width: u32, height: u32) -> Self {
        let len = (width as usize).saturating_mul(height as usize).saturating_mul(4);
        Self { width, height, pixels: vec![0; len] }
    }
}

/// Single exposed cel on a layer's exposure sheet.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CelFrame {
    pub frame_index: u32,
    pub tag: FrameTag,
    /// Exposure hold in frames (`1` = 1s, `2` = 2s, `3` = 3s, etc.).
    pub hold: u32,
    pub strokes: Vec<CelStroke>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raster: Option<RasterCel>,
    #[serde(default)]
    pub label: String,
}

impl CelFrame {
    pub fn new(frame_index: u32, tag: FrameTag, hold: u32) -> Self {
        Self {
            frame_index,
            tag,
            hold: hold.clamp(1, 240),
            strokes: Vec::new(),
            raster: None,
            label: String::new(),
        }
    }

    #[inline]
    pub fn end_exclusive(&self) -> u32 {
        self.frame_index.saturating_add(self.hold.max(1))
    }
}

/// One cel layer in the exposure sheet.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CelLayer {
    pub id: u64,
    pub name: String,
    pub visible: bool,
    pub locked: bool,
    pub opacity: f32,
    pub frames: Vec<CelFrame>,
}

impl CelLayer {
    pub fn new(id: u64, name: impl Into<String>) -> Self {
        Self {
            id,
            name: name.into(),
            visible: true,
            locked: false,
            opacity: 1.0,
            frames: vec![CelFrame::new(0, FrameTag::Key, 2)],
        }
    }

    /// Resolve the cel exposed at `frame_index`, respecting 1s/2s/3s hold spans.
    pub fn exposed_cel_at(&self, frame_index: u32) -> Option<&CelFrame> {
        let mut candidate: Option<&CelFrame> = None;
        for cel in &self.frames {
            if cel.frame_index <= frame_index && frame_index < cel.end_exclusive() {
                candidate = Some(cel);
            }
        }
        candidate
    }

    /// Mutable lookup or creation of a cel anchored exactly at `frame_index`.
    pub fn ensure_cel_mut(&mut self, frame_index: u32, tag: FrameTag, hold: u32) -> &mut CelFrame {
        if let Some(pos) = self.frames.iter().position(|f| f.frame_index == frame_index) {
            return &mut self.frames[pos];
        }
        let cel = CelFrame::new(frame_index, tag, hold);
        let insert_at = self.frames.partition_point(|f| f.frame_index < frame_index);
        self.frames.insert(insert_at, cel);
        &mut self.frames[insert_at]
    }
}

/// Onion-skinning overlay settings (classic previous-red / next-blue light table).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OnionSkinConfig {
    pub enabled: bool,
    pub prev_frames: u32,
    pub next_frames: u32,
    pub prev_tint: Rgba8,
    pub next_tint: Rgba8,
    pub base_opacity: f32,
    pub falloff: f32,
    pub keys_only: bool,
}

impl Default for OnionSkinConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            prev_frames: 2,
            next_frames: 2,
            prev_tint: Rgba8::ONION_PREV,
            next_tint: Rgba8::ONION_NEXT,
            base_opacity: 0.42,
            falloff: 0.58,
            keys_only: false,
        }
    }
}

impl OnionSkinConfig {
    pub fn sanitized(&self) -> Self {
        Self {
            enabled: self.enabled,
            prev_frames: self.prev_frames.min(8),
            next_frames: self.next_frames.min(8),
            prev_tint: self.prev_tint,
            next_tint: self.next_tint,
            base_opacity: sanitize_f32(self.base_opacity, 0.42).clamp(0.0, 1.0),
            falloff: sanitize_f32(self.falloff, 0.58).clamp(0.1, 1.0),
            keys_only: self.keys_only,
        }
    }

    /// Opacity multiplier for an onion ghost at frame distance `step >= 1`.
    pub fn ghost_opacity(&self, step: u32) -> f32 {
        if step == 0 {
            return 0.0;
        }
        let base = sanitize_f32(self.base_opacity, 0.42).clamp(0.0, 1.0);
        let falloff = sanitize_f32(self.falloff, 0.58).clamp(0.1, 1.0);
        (base * falloff.powi(step.saturating_sub(1) as i32)).clamp(0.0, 1.0)
    }
}

/// Non-destructive animator's pegbar / light-table canvas rotation & flip.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LightTableConfig {
    pub rotation_deg: f32,
    pub flip_x: bool,
    pub flip_y: bool,
    pub paper_color: Rgba8,
}

impl Default for LightTableConfig {
    fn default() -> Self {
        Self {
            rotation_deg: 0.0,
            flip_x: false,
            flip_y: false,
            paper_color: Rgba8::STUDIO_BG,
        }
    }
}

impl LightTableConfig {
    /// Transform a point from canvas pixel coordinates into light-table viewport space.
    pub fn canvas_to_view(&self, pt: Vec2, width: f32, height: f32) -> Vec2 {
        let center = Vec2::new(width * 0.5, height * 0.5);
        let mut rel = pt.sanitize().sub(center);
        if self.flip_x {
            rel.x = -rel.x;
        }
        if self.flip_y {
            rel.y = -rel.y;
        }
        let rad = sanitize_f32(self.rotation_deg, 0.0).to_radians();
        rel.rotate(rad).add(center)
    }

    /// Exact inverse: transform a point from light-table viewport space back to canvas pixels.
    pub fn view_to_canvas(&self, pt: Vec2, width: f32, height: f32) -> Vec2 {
        let center = Vec2::new(width * 0.5, height * 0.5);
        let rad = sanitize_f32(self.rotation_deg, 0.0).to_radians();
        let mut rel = pt.sanitize().sub(center).rotate(-rad);
        if self.flip_x {
            rel.x = -rel.x;
        }
        if self.flip_y {
            rel.y = -rel.y;
        }
        rel.add(center)
    }

    pub fn rotate_by_deg(&mut self, delta_deg: f32) {
        let next = (sanitize_f32(self.rotation_deg, 0.0) + sanitize_f32(delta_deg, 0.0)) % 360.0;
        self.rotation_deg = next;
    }

    pub fn reset_rotation(&mut self) {
        self.rotation_deg = 0.0;
    }
}

/// Complete multi-layer cel flipbook timeline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CelTimeline {
    pub width: u32,
    pub height: u32,
    pub fps: f32,
    pub total_frames: u32,
    pub current_frame: u32,
    pub layers: Vec<CelLayer>,
    pub onion_skin: OnionSkinConfig,
    pub light_table: LightTableConfig,
    next_id: u64,
}

impl CelTimeline {
    pub fn new(width: u32, height: u32, fps: f32, total_frames: u32) -> Self {
        let w = width.clamp(1, 8192);
        let h = height.clamp(1, 8192);
        let clean_fps = sanitize_f32(fps, 24.0).clamp(1.0, 120.0);
        let frames = total_frames.clamp(1, 14_400);
        Self {
            width: w,
            height: h,
            fps: clean_fps,
            total_frames: frames,
            current_frame: 0,
            layers: vec![CelLayer::new(1, "Ink Lineart")],
            onion_skin: OnionSkinConfig::default(),
            light_table: LightTableConfig::default(),
            next_id: 2,
        }
    }

    pub fn alloc_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        id
    }

    pub fn add_layer(&mut self, name: impl Into<String>) -> u64 {
        let id = self.alloc_id();
        self.layers.push(CelLayer::new(id, name));
        id
    }

    pub fn set_frame_exposure(
        &mut self,
        layer_id: u64,
        frame_index: u32,
        tag: FrameTag,
        hold: u32,
    ) -> Result<(), String> {
        let clamped_frame = frame_index.min(self.total_frames.saturating_sub(1));
        let Some(layer) = self.layers.iter_mut().find(|l| l.id == layer_id) else {
            return Err(format!("cel layer {layer_id} not found"));
        };
        let cel = layer.ensure_cel_mut(clamped_frame, tag, hold);
        cel.tag = tag;
        cel.hold = hold.clamp(1, 240);
        Ok(())
    }

    pub fn add_stroke(
        &mut self,
        layer_id: u64,
        frame_index: u32,
        points: Vec<StrokePoint>,
        color: Rgba8,
        base_width: f32,
        style: BrushStyle,
    ) -> Result<u64, String> {
        if points.is_empty() {
            return Err("cel stroke must contain at least one point".into());
        }
        let clamped_frame = frame_index.min(self.total_frames.saturating_sub(1));
        let stroke_id = self.alloc_id();
        let Some(layer) = self.layers.iter_mut().find(|l| l.id == layer_id) else {
            return Err(format!("cel layer {layer_id} not found"));
        };
        if layer.locked {
            return Err(format!("cel layer `{}` is locked", layer.name));
        }
        let cel = layer.ensure_cel_mut(clamped_frame, FrameTag::Key, 2);
        cel.strokes.push(CelStroke {
            id: stroke_id,
            points,
            color,
            base_width: sanitize_f32(base_width, 4.0).clamp(0.5, 256.0),
            style,
        });
        Ok(stroke_id)
    }

    /// Composite the active cel frame (plus optional previous-red / next-blue onion-skin ghosts)
    /// into a straight-alpha RGBA8 buffer of size `width * height * 4`.
    pub fn composite_frame_rgba(
        &self,
        frame_index: u32,
        include_onion_skin: bool,
        transparent_bg: bool,
    ) -> Vec<u8> {
        let pixel_count = (self.width as usize).saturating_mul(self.height as usize);
        let mut buf = vec![0u8; pixel_count.saturating_mul(4)];
        if !transparent_bg {
            let bg = self.light_table.paper_color;
            for px in buf.chunks_exact_mut(4) {
                px[0] = bg.r;
                px[1] = bg.g;
                px[2] = bg.b;
                px[3] = bg.a;
            }
        }
        self.composite_into(&mut buf, self.width, self.height, frame_index, include_onion_skin);
        buf
    }

    /// Composite onion-skin and active cel layers into an existing RGBA8 buffer.
    pub fn composite_into(
        &self,
        buf: &mut [u8],
        width: u32,
        height: u32,
        frame_index: u32,
        include_onion_skin: bool,
    ) {
        if width == 0 || height == 0 {
            return;
        }
        let expected = (width as usize).saturating_mul(height as usize).saturating_mul(4);
        if buf.len() < expected {
            return;
        }
        let scale_x = (width as f32) / (self.width.max(1) as f32);
        let scale_y = (height as f32) / (self.height.max(1) as f32);
        let target = RasterTarget { width, height, scale_x, scale_y };

        if include_onion_skin && self.onion_skin.enabled {
            self.draw_onion_pass(buf, target, frame_index);
        }
        for layer in &self.layers {
            if !layer.visible || layer.opacity <= 0.0 {
                continue;
            }
            if let Some(cel) = layer.exposed_cel_at(frame_index) {
                rasterize_cel_frame(buf, target, cel, layer.opacity, None);
            }
        }
    }

    fn draw_onion_pass(&self, buf: &mut [u8], target: RasterTarget, frame_index: u32) {
        let cfg = self.onion_skin.sanitized();
        for layer in &self.layers {
            if !layer.visible || layer.opacity <= 0.0 {
                continue;
            }
            let current_anchor = layer.exposed_cel_at(frame_index).map(|c| c.frame_index);
            // Previous ghosts (red) drawn farthest-first.
            for step in (1..=cfg.prev_frames).rev() {
                if let Some(prev_f) = frame_index.checked_sub(step) {
                    if let Some(cel) = layer.exposed_cel_at(prev_f) {
                        if should_draw_onion_cel(cel, current_anchor, cfg.keys_only) {
                            let op = cfg.ghost_opacity(step) * layer.opacity;
                            rasterize_cel_frame(buf, target, cel, op, Some(cfg.prev_tint));
                        }
                    }
                }
            }
            // Next ghosts (blue) drawn farthest-first.
            for step in (1..=cfg.next_frames).rev() {
                let next_f = frame_index.saturating_add(step);
                if next_f < self.total_frames {
                    if let Some(cel) = layer.exposed_cel_at(next_f) {
                        if should_draw_onion_cel(cel, current_anchor, cfg.keys_only) {
                            let op = cfg.ghost_opacity(step) * layer.opacity;
                            rasterize_cel_frame(buf, target, cel, op, Some(cfg.next_tint));
                        }
                    }
                }
            }
        }
    }
}

fn should_draw_onion_cel(cel: &CelFrame, current_anchor: Option<u32>, keys_only: bool) -> bool {
    if Some(cel.frame_index) == current_anchor {
        return false;
    }
    !keys_only || cel.tag == FrameTag::Key
}

#[derive(Clone, Copy)]
struct RasterTarget {
    width: u32,
    height: u32,
    scale_x: f32,
    scale_y: f32,
}

fn rasterize_cel_frame(
    buf: &mut [u8],
    target: RasterTarget,
    cel: &CelFrame,
    opacity: f32,
    tint_override: Option<Rgba8>,
) {
    let op = sanitize_f32(opacity, 1.0).clamp(0.0, 1.0);
    if op <= 1e-4 {
        return;
    }
    if let Some(raster) = &cel.raster {
        blit_raster_cel(buf, target, raster, op, tint_override);
    }
    for stroke in &cel.strokes {
        rasterize_stroke(buf, target, stroke, op, tint_override);
    }
}

fn blit_raster_cel(
    buf: &mut [u8],
    target: RasterTarget,
    raster: &RasterCel,
    opacity: f32,
    tint_override: Option<Rgba8>,
) {
    if raster.width == 0 || raster.height == 0 {
        return;
    }
    let expected = (raster.width as usize).saturating_mul(raster.height as usize).saturating_mul(4);
    if raster.pixels.len() < expected {
        return;
    }
    for y in 0..target.height {
        let sy = ((y as f32) / target.scale_y.max(1e-4)).floor() as u32;
        if sy >= raster.height {
            continue;
        }
        for x in 0..target.width {
            let sx = ((x as f32) / target.scale_x.max(1e-4)).floor() as u32;
            if sx >= raster.width {
                continue;
            }
            let si = ((sy as usize) * (raster.width as usize) + (sx as usize)) * 4;
            let raw = Rgba8::new(raster.pixels[si], raster.pixels[si + 1], raster.pixels[si + 2], raster.pixels[si + 3]);
            if raw.a == 0 {
                continue;
            }
            let src = match tint_override {
                Some(tint) => raw.tinted(tint, opacity),
                None => raw.with_opacity(opacity),
            };
            let di = ((y as usize) * (target.width as usize) + (x as usize)) * 4;
            blend_over_pixel(&mut buf[di..di + 4], src);
        }
    }
}

fn rasterize_stroke(
    buf: &mut [u8],
    target: RasterTarget,
    stroke: &CelStroke,
    opacity: f32,
    tint_override: Option<Rgba8>,
) {
    if stroke.style == BrushStyle::Eraser && tint_override.is_some() {
        return;
    }
    let sampled = stroke.sample_interpolated(3.0);
    if sampled.is_empty() {
        return;
    }
    let scale_avg = 0.5 * (target.scale_x + target.scale_y);
    let base_r = (sanitize_f32(stroke.base_width, 4.0) * 0.5 * scale_avg).max(0.5);
    let style_alpha = match stroke.style {
        BrushStyle::Ink => 1.0,
        BrushStyle::Pencil => 0.78,
        BrushStyle::Marker => 0.55,
        BrushStyle::Eraser => 1.0,
    };
    let effective_color = match tint_override {
        Some(tint) => stroke.color.tinted(tint, opacity * style_alpha),
        None => stroke.color.with_opacity(opacity * style_alpha),
    };
    let is_eraser = stroke.style == BrushStyle::Eraser;

    if sampled.len() == 1 {
        let p = sampled[0];
        let c = Vec2::new(p.pos.x * target.scale_x, p.pos.y * target.scale_y);
        let r = (base_r * p.pressure).max(0.5);
        stamp_capsule(buf, target, c, c, r, effective_color, is_eraser);
        return;
    }

    for pair in sampled.windows(2) {
        let a = Vec2::new(pair[0].pos.x * target.scale_x, pair[0].pos.y * target.scale_y);
        let b = Vec2::new(pair[1].pos.x * target.scale_x, pair[1].pos.y * target.scale_y);
        let avg_p = 0.5 * (pair[0].pressure + pair[1].pressure);
        let r = (base_r * avg_p).max(0.5);
        stamp_capsule(buf, target, a, b, r, effective_color, is_eraser);
    }
}

fn stamp_capsule(
    buf: &mut [u8],
    target: RasterTarget,
    a: Vec2,
    b: Vec2,
    radius: f32,
    color: Rgba8,
    is_eraser: bool,
) {
    let pad = radius + 1.25;
    let min_x = (a.x.min(b.x) - pad).floor().max(0.0) as u32;
    let max_x = (a.x.max(b.x) + pad).ceil().min((target.width.saturating_sub(1)) as f32) as u32;
    let min_y = (a.y.min(b.y) - pad).floor().max(0.0) as u32;
    let max_y = (a.y.max(b.y) + pad).ceil().min((target.height.saturating_sub(1)) as f32) as u32;
    if min_x > max_x || min_y > max_y {
        return;
    }
    let outer_sq = (radius + 1.0) * (radius + 1.0);
    for y in min_y..=max_y {
        let py = y as f32 + 0.5;
        let row_offset = (y as usize) * (target.width as usize);
        for x in min_x..=max_x {
            let px = x as f32 + 0.5;
            let dist_sq = point_segment_distance_sq(Vec2::new(px, py), a, b);
            if dist_sq > outer_sq {
                continue;
            }
            let dist = dist_sq.sqrt();
            let cov = (radius + 0.75 - dist).clamp(0.0, 1.0);
            if cov <= 0.0 {
                continue;
            }
            let idx = (row_offset + x as usize) * 4;
            if is_eraser {
                let keep = 1.0 - cov;
                buf[idx + 3] = f32_to_u8(f32::from(buf[idx + 3]) * keep);
            } else {
                let src = Rgba8::new(color.r, color.g, color.b, f32_to_u8(f32::from(color.a) * cov));
                blend_over_pixel(&mut buf[idx..idx + 4], src);
            }
        }
    }
}
