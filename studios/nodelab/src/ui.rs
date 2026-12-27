//! Studio-grade Dark Studio `egui` node-graph interface for CoCut NodeLab.
//!
//! Designed around understated, ultra-clean visual clarity: deep charcoal canvas with scaled
//! dot grid, semantic color-coded sockets, crisp cubic Bézier noodles, drag-to-connect &
//! `Alt+Drag` wire knife, live inline node thumbnails, collapsible cards, Backdrop Group Frames,
//! floating minimap, `Tab`/`Space` fuzzy Node Finder, split 2D/PBR-3D/WGSL live preview, and
//! 1-click "Publish as Live Mod".

use std::collections::BTreeMap;
use std::path::PathBuf;

use egui::{
    Align2, Area, Color32, ColorImage, CornerRadius, FontId, Frame, Id, Key, Margin, Order, PointerButton, Pos2, Rect, RichText,
    ScrollArea, Sense, Shape, Slider, Stroke, StrokeKind, TextEdit, TextureHandle, TextureOptions, Ui, Vec2, pos2, vec2,
};

use crate::graph::{AdaptiveResolution, BackdropId, GraphEvaluator, NodeCategory, NodeGraph, NodeId, NodeKind};
use crate::presets::{PRESET_CATALOG, build_preset};
use crate::types::{
    AudioFftBands, EvalContext, PbrMaterialMaps, PreviewQuality, SocketType, clamp_finite, f32_to_u8,
};
use crate::wgsl_export::{publish_to_custom_fx_dir, transpile_graph_to_wgsl};

const CANVAS_BG: Color32 = Color32::from_rgb(20, 21, 24);
const DOT_MINOR: Color32 = Color32::from_rgb(35, 37, 43);
const DOT_MAJOR: Color32 = Color32::from_rgb(52, 56, 66);
const PANEL_BG: Color32 = Color32::from_rgb(24, 26, 31);
const TOOLBAR_BG: Color32 = Color32::from_rgb(28, 30, 36);
const NODE_BG: Color32 = Color32::from_rgb(32, 34, 40);
const NODE_HEADER_BG: Color32 = Color32::from_rgb(41, 44, 52);
const NODE_BORDER: Color32 = Color32::from_rgb(56, 60, 72);
const NODE_SELECTED: Color32 = Color32::from_rgb(232, 157, 70);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(235, 238, 244);
const TEXT_MUTED: Color32 = Color32::from_rgb(148, 155, 168);
const ACCENT_PRIMARY: Color32 = Color32::from_rgb(76, 130, 201);
const ACCENT_PUBLISH: Color32 = Color32::from_rgb(62, 155, 143);

const NODE_WIDTH: f32 = 186.0;
const NODE_HEADER_H: f32 = 26.0;
const SOCKET_ROW_H: f32 = 20.0;
const THUMB_BOX_H: f32 = 72.0;

/// Active preview viewport tab on the right split panel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PreviewTab {
    #[default]
    Output2D,
    PbrSphere,
    PbrPlane,
    WgslCode,
}

impl PreviewTab {
    const fn label(self) -> &'static str {
        match self {
            Self::Output2D => "2D Output",
            Self::PbrSphere => "PBR Sphere",
            Self::PbrPlane => "PBR Plane",
            Self::WgslCode => "WGSL",
        }
    }
    const fn tooltip(self) -> &'static str {
        match self {
            Self::Output2D => "Flat 2D RGBA texture output preview",
            Self::PbrSphere => "Real-time lit 3D sphere using Albedo, Normal, Roughness, and Height maps",
            Self::PbrPlane => "Real-time lit 3D material plane preview",
            Self::WgslCode => "Inspect live transpiled WGSL fragment shader code",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct PendingWire {
    node: NodeId,
    socket: usize,
    from_output: bool,
    socket_type: SocketType,
}

#[derive(Clone, Copy, Debug)]
enum CanvasDrag {
    None,
    Pan,
    Node(NodeId),
    Backdrop(BackdropId),
    Wire(PendingWire),
    Knife { start: Pos2, current: Pos2 },
}

/// Complete stateful Dark Studio UI controller for CoCut NodeLab.
pub struct NodeLabUiState {
    pub graph: NodeGraph,
    pub evaluator: GraphEvaluator,
    pub adaptive: AdaptiveResolution,
    pub active_preset: String,
    pub custom_fx_dir: PathBuf,
    pub pan: Vec2,
    pub zoom: f32,
    pub selected_node: Option<NodeId>,
    pub preview_tab: PreviewTab,
    pub light_azimuth: f32,
    pub time_sec: f32,
    pub animate_preview: bool,
    pub mod_publish_name: String,
    pub status_banner: Option<(String, bool)>,
    pub finder_open: bool,
    finder_just_opened: bool,
    pub finder_query: String,
    pub finder_category: Option<NodeCategory>,
    pub finder_cursor: usize,
    pub finder_spawn_pos: [f32; 2],
    drag: CanvasDrag,
    last_eval_revision: u64,
    last_eval_side: u32,
    last_pbr_azimuth_bucket: i32,
    output_texture: Option<TextureHandle>,
    pbr_texture: Option<TextureHandle>,
    cached_pbr: Option<PbrMaterialMaps>,
    cached_wgsl: String,
    node_textures: BTreeMap<NodeId, (u64, TextureHandle)>,
}

impl Default for NodeLabUiState {
    fn default() -> Self {
        let graph = build_preset("liquid_chrome").unwrap_or_else(|| NodeGraph::new("NodeLab"));
        let selected = graph.primary_output_node();
        let mod_publish_name = graph.name.clone();
        Self {
            graph,
            evaluator: GraphEvaluator::new(),
            adaptive: AdaptiveResolution::default(),
            active_preset: "liquid_chrome".to_string(),
            custom_fx_dir: PathBuf::from("mods").join("custom-fx"),
            pan: vec2(24.0, 24.0),
            zoom: 0.92,
            selected_node: selected,
            preview_tab: PreviewTab::Output2D,
            light_azimuth: 0.65,
            time_sec: 0.0,
            animate_preview: false,
            mod_publish_name,
            status_banner: None,
            finder_open: false,
            finder_just_opened: false,
            finder_query: String::new(),
            finder_category: None,
            finder_cursor: 0,
            finder_spawn_pos: [320.0, 180.0],
            drag: CanvasDrag::None,
            last_eval_revision: 0,
            last_eval_side: 0,
            last_pbr_azimuth_bucket: -999,
            output_texture: None,
            pbr_texture: None,
            cached_pbr: None,
            cached_wgsl: String::new(),
            node_textures: BTreeMap::new(),
        }
    }
}

impl NodeLabUiState {
    /// Load one of the 10 built-in pro presets and center the camera smoothly.
    pub fn load_preset(&mut self, id: &str) {
        if let Some(g) = build_preset(id) {
            self.mod_publish_name = g.name.clone();
            self.selected_node = g.primary_output_node();
            self.graph = g;
            self.active_preset = id.to_string();
            self.evaluator.clear_cache();
            self.node_textures.clear();
            self.last_eval_revision = 0;
            self.status_banner = Some((format!("Loaded preset: {}", self.graph.name), false));
        }
    }

    /// Render the complete CoCut NodeLab Dark Studio workspace into `ui`.
    pub fn show(&mut self, ui: &mut Ui) {
        if self.animate_preview {
            self.time_sec += ui.input(|i| i.stable_dt).clamp(0.0, 0.05);
            ui.ctx().request_repaint();
        }
        self.handle_global_shortcuts(ui);
        self.sync_evaluation(ui.ctx());

        let full_rect = ui.available_rect_before_wrap();
        ui.painter().rect_filled(full_rect, 0.0, CANVAS_BG);

        let toolbar_h = 38.0;
        let inspector_w = (full_rect.width() * 0.27).clamp(270.0, 360.0);
        let toolbar_rect = Rect::from_min_size(full_rect.min, vec2(full_rect.width(), toolbar_h));
        let body_top = full_rect.min.y + toolbar_h;
        let body_h = (full_rect.height() - toolbar_h).max(120.0);
        let canvas_w = (full_rect.width() - inspector_w).max(240.0);
        let canvas_rect = Rect::from_min_size(pos2(full_rect.min.x, body_top), vec2(canvas_w, body_h));
        let right_rect = Rect::from_min_size(pos2(full_rect.min.x + canvas_w, body_top), vec2(inspector_w, body_h));

        self.show_top_toolbar(ui, toolbar_rect, canvas_rect.size());
        self.show_node_canvas(ui, canvas_rect);
        self.show_right_panel(ui, right_rect);

        if self.finder_open {
            self.show_fuzzy_finder(ui, canvas_rect);
        }
    }

    fn handle_global_shortcuts(&mut self, ui: &Ui) {
        let wants_kb = ui.ctx().egui_wants_keyboard_input();
        if !wants_kb && ui.input(|i| i.key_pressed(Key::Tab) || i.key_pressed(Key::Space)) {
            self.finder_open = true;
            self.finder_just_opened = true;
            self.finder_query.clear();
            self.finder_cursor = 0;
        }
        if self.finder_open && ui.input(|i| i.key_pressed(Key::Escape)) {
            self.finder_open = false;
        }
        if !wants_kb && ui.input(|i| i.key_pressed(Key::Delete)) {
            if let Some(id) = self.selected_node {
                if self.graph.remove_node(id) {
                    self.selected_node = None;
                    self.node_textures.remove(&id);
                }
            }
        }
    }

    fn sync_evaluation(&mut self, ctx: &egui::Context) {
        let side = self.adaptive.current_side();
        let needs_eval = self.last_eval_revision != self.graph.revision
            || self.last_eval_side != side
            || self.animate_preview;
        if needs_eval {
            let eval_ctx = EvalContext {
                width: side,
                height: side,
                time_sec: self.time_sec,
                audio_fft: AudioFftBands::animated_at(self.time_sec),
                seed_offset: 0,
            };
            if let Ok(out) = self.evaluator.evaluate(&self.graph, eval_ctx) {
                let rgba = out.image.to_rgba8();
                let ci = ColorImage::from_rgba_unmultiplied([out.image.width as usize, out.image.height as usize], &rgba);
                self.output_texture = Some(ctx.load_texture("nodelab.output", ci, TextureOptions::LINEAR));
                self.cached_pbr = out.pbr;
                self.last_eval_revision = self.graph.revision;
                self.last_eval_side = side;
                self.last_pbr_azimuth_bucket = -999;
                self.refresh_node_thumbnails(ctx);
                if let Ok(bundle) = transpile_graph_to_wgsl(&self.graph, &self.mod_publish_name) {
                    self.cached_wgsl = bundle.wgsl_source;
                }
            }
        }
        self.sync_pbr_3d_preview(ctx);
    }

    fn refresh_node_thumbnails(&mut self, ctx: &egui::Context) {
        let rev = self.graph.revision;
        let ids: Vec<NodeId> = self.graph.nodes.keys().copied().collect();
        for id in ids {
            let show_thumb = self.graph.nodes.get(&id).is_some_and(|n| n.preview_enabled && !n.collapsed);
            if !show_thumb {
                continue;
            }
            if let Some((w, h, rgba)) = self.evaluator.node_thumbnail(id, 64) {
                let ci = ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba);
                let name = format!("nodelab.thumb.{}", id.0);
                let tex = ctx.load_texture(name, ci, TextureOptions::LINEAR);
                self.node_textures.insert(id, (rev, tex));
            }
        }
    }

    fn sync_pbr_3d_preview(&mut self, ctx: &egui::Context) {
        if !matches!(self.preview_tab, PreviewTab::PbrSphere | PreviewTab::PbrPlane) {
            return;
        }
        let bucket = (self.light_azimuth * 100.0).round() as i32
            + if self.preview_tab == PreviewTab::PbrPlane { 100_000 } else { 0 };
        if self.last_pbr_azimuth_bucket == bucket && self.pbr_texture.is_some() {
            return;
        }
        let maps = match &self.cached_pbr {
            Some(m) => m.clone(),
            None => {
                let eval_ctx = EvalContext::with_size(128, 128);
                match self.evaluator.evaluate_pbr_maps(&self.graph, eval_ctx) {
                    Ok((m, _)) => m,
                    Err(_) => return,
                }
            }
        };
        let is_sphere = self.preview_tab == PreviewTab::PbrSphere;
        let (pw, ph, rgba) = render_pbr_preview_rgba(&maps, is_sphere, self.light_azimuth);
        let ci = ColorImage::from_rgba_unmultiplied([pw as usize, ph as usize], &rgba);
        self.pbr_texture = Some(ctx.load_texture("nodelab.pbr3d", ci, TextureOptions::LINEAR));
        self.last_pbr_azimuth_bucket = bucket;
    }

    fn show_top_toolbar(&mut self, ui: &mut Ui, rect: Rect, canvas_size: Vec2) {
        ui.painter().rect_filled(rect, 0.0, TOOLBAR_BG);
        ui.painter().line_segment(
            [pos2(rect.min.x, rect.max.y), pos2(rect.max.x, rect.max.y)],
            Stroke::new(1.0, NODE_BORDER),
        );

        let inner = rect.shrink2(vec2(10.0, 5.0));
        let mut bar_ui = ui.new_child(egui::UiBuilder::new().max_rect(inner));
        bar_ui.set_clip_rect(rect.intersect(ui.clip_rect()));
        bar_ui.horizontal_centered(|ui| {
            ui.label(RichText::new("NODELAB").strong().size(12.5).color(TEXT_PRIMARY));
            ui.separator();

            if ui
                .button(RichText::new("+ Node (Tab)").size(11.5).color(TEXT_PRIMARY))
                .on_hover_text("Open fuzzy Node Finder popup (Tab / Space)")
                .clicked()
            {
                self.finder_open = true;
                self.finder_just_opened = true;
                self.finder_query.clear();
                self.finder_cursor = 0;
            }

            let cur_preset_name = PRESET_CATALOG
                .iter()
                .find(|p| p.id == self.active_preset)
                .map_or("Custom Graph", |p| p.name);
            egui::ComboBox::from_id_salt("nodelab.preset_picker")
                .selected_text(RichText::new(cur_preset_name).size(11.5))
                .width(165.0)
                .show_ui(ui, |ui| {
                    for p in &PRESET_CATALOG {
                        let resp = ui.selectable_label(self.active_preset == p.id, format!("{} · {}", p.name, p.category));
                        if resp.on_hover_text(p.description).clicked() {
                            self.load_preset(p.id);
                        }
                    }
                });

            egui::ComboBox::from_id_salt("nodelab.quality_picker")
                .selected_text(RichText::new(self.adaptive.quality.label()).size(11.5))
                .width(126.0)
                .show_ui(ui, |ui| {
                    for q in [
                        PreviewQuality::AutoAdaptive,
                        PreviewQuality::Draft128,
                        PreviewQuality::Interactive256,
                        PreviewQuality::Standard512,
                        PreviewQuality::Crisp1024,
                    ] {
                        if ui.selectable_label(self.adaptive.quality == q, q.label()).clicked() {
                            self.adaptive.quality = q;
                        }
                    }
                });

            if ui
                .selectable_label(self.animate_preview, RichText::new(if self.animate_preview { "Pause" } else { "Play" }).size(11.5))
                .on_hover_text("Animate TimeDrive and AudioFftBand nodes live")
                .clicked()
            {
                self.animate_preview = !self.animate_preview;
            }

            if ui
                .button(RichText::new("Fit").size(11.5))
                .on_hover_text("Fit all nodes cleanly into canvas view")
                .clicked()
            {
                self.fit_view_to_nodes(canvas_size);
            }

            let stats = self.evaluator.last_stats();
            ui.label(
                RichText::new(format!(
                    "{}px · {}/{} cached · {:.1}ms",
                    stats.width, stats.cache_hits, stats.total_nodes, stats.elapsed_ms
                ))
                .size(10.5)
                .color(TEXT_MUTED),
            );

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let publish_btn = egui::Button::new(RichText::new("Publish as Live Mod").strong().size(11.5).color(Color32::WHITE))
                    .fill(ACCENT_PUBLISH)
                    .corner_radius(CornerRadius::same(5));
                if ui
                    .add(publish_btn)
                    .on_hover_text("Compile DAG to WGSL + JSON manifest inside mods/custom-fx/ for 0-second hot-reload")
                    .clicked()
                {
                    self.publish_live_mod();
                }
            });
        });
    }

    fn publish_live_mod(&mut self) {
        match publish_to_custom_fx_dir(&self.graph, &self.mod_publish_name, &self.custom_fx_dir) {
            Ok(report) => {
                self.status_banner = Some((
                    format!(
                        "Published `{}` ({} params) -> {}",
                        report.mod_id,
                        report.exposed_param_count,
                        report.wgsl_path.display()
                    ),
                    false,
                ));
            }
            Err(err) => {
                self.status_banner = Some((format!("Publish failed: {err}"), true));
            }
        }
    }

    fn fit_view_to_nodes(&mut self, viewport: Vec2) {
        let Some((min_x, min_y, max_x, max_y)) = graph_bounds(&self.graph) else {
            self.pan = vec2(24.0, 24.0);
            self.zoom = 1.0;
            return;
        };
        let gw = (max_x - min_x + 120.0).max(200.0);
        let gh = (max_y - min_y + 120.0).max(200.0);
        self.zoom = ((viewport.x * 0.72) / gw).min((viewport.y * 0.85) / gh).clamp(0.4, 1.35);
        self.pan = vec2(-min_x * self.zoom + 48.0, -min_y * self.zoom + 48.0);
    }

    fn canvas_to_screen(&self, canvas_rect: Rect, p: [f32; 2]) -> Pos2 {
        pos2(
            canvas_rect.min.x + self.pan.x + p[0] * self.zoom,
            canvas_rect.min.y + self.pan.y + p[1] * self.zoom,
        )
    }

    fn screen_to_canvas(&self, canvas_rect: Rect, p: Pos2) -> [f32; 2] {
        [
            (p.x - canvas_rect.min.x - self.pan.x) / self.zoom.max(0.1),
            (p.y - canvas_rect.min.y - self.pan.y) / self.zoom.max(0.1),
        ]
    }

    fn show_node_canvas(&mut self, ui: &mut Ui, canvas_rect: Rect) {
        let response = ui.allocate_rect(canvas_rect, Sense::click_and_drag());
        let painter = ui.painter().with_clip_rect(canvas_rect);

        self.draw_dot_grid(&painter, canvas_rect);
        self.handle_canvas_zoom_and_gestures(ui, canvas_rect, &response);
        self.draw_backdrops(&painter, canvas_rect);
        self.draw_wires(&painter, canvas_rect);
        self.draw_nodes(&painter, canvas_rect);
        self.draw_active_drag_overlay(&painter, canvas_rect);
        self.draw_minimap(&painter, canvas_rect, ui);
        self.draw_status_toast(&painter, canvas_rect);
    }

    fn draw_dot_grid(&self, painter: &egui::Painter, rect: Rect) {
        let step = (24.0 * self.zoom).clamp(12.0, 64.0);
        let ox = (self.pan.x).rem_euclid(step);
        let oy = (self.pan.y).rem_euclid(step);
        let major_step = step * 5.0;
        let mox = (self.pan.x).rem_euclid(major_step);
        let moy = (self.pan.y).rem_euclid(major_step);

        let mut x = rect.min.x + ox;
        while x < rect.max.x {
            let mut y = rect.min.y + oy;
            while y < rect.max.y {
                painter.circle_filled(pos2(x, y), 1.0, DOT_MINOR);
                y += step;
            }
            x += step;
        }
        let mut mx = rect.min.x + mox;
        while mx < rect.max.x {
            let mut my = rect.min.y + moy;
            while my < rect.max.y {
                painter.circle_filled(pos2(mx, my), 1.6, DOT_MAJOR);
                my += major_step;
            }
            mx += major_step;
        }
    }

    fn handle_canvas_zoom_and_gestures(&mut self, ui: &Ui, canvas_rect: Rect, resp: &egui::Response) {
        let hovered = resp.hovered();
        if hovered {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.1 {
                let factor = (1.0 + scroll * 0.0018).clamp(0.85, 1.18);
                let next_zoom = (self.zoom * factor).clamp(0.35, 2.2);
                if let Some(ptr) = ui.input(|i| i.pointer.hover_pos()) {
                    let before = self.screen_to_canvas(canvas_rect, ptr);
                    self.zoom = next_zoom;
                    let after_screen = self.canvas_to_screen(canvas_rect, before);
                    self.pan += ptr - after_screen;
                } else {
                    self.zoom = next_zoom;
                }
            }
        }

        let ptr_pos = ui.input(|i| i.pointer.interact_pos());
        let alt_down = ui.input(|i| i.modifiers.alt);
        let middle_down = ui.input(|i| i.pointer.button_down(PointerButton::Middle));
        let primary_pressed = ui.input(|i| i.pointer.primary_pressed());
        let primary_released = ui.input(|i| i.pointer.primary_released());
        let delta = ui.input(|i| i.pointer.delta());

        if hovered && primary_pressed {
            if let Some(pos) = ptr_pos {
                let over_minimap = minimap_rect(canvas_rect).is_some_and(|m| m.contains(pos));
                if !over_minimap {
                    self.handle_pointer_press(canvas_rect, pos, alt_down);
                }
            }
        } else if hovered && middle_down {
            self.pan += delta;
        }

        self.apply_active_drag(delta, ptr_pos);

        if primary_released {
            if let Some(pos) = ptr_pos {
                match self.drag {
                    CanvasDrag::Wire(pending) => self.finish_wire_drop(canvas_rect, pending, pos),
                    CanvasDrag::Knife { start, current } => self.cut_wires_along_segment(canvas_rect, start, current),
                    _ => {}
                }
            }
            self.drag = CanvasDrag::None;
        }
    }

    fn handle_pointer_press(&mut self, canvas_rect: Rect, pos: Pos2, alt_down: bool) {
        self.finder_spawn_pos = self.screen_to_canvas(canvas_rect, pos);
        if alt_down {
            self.drag = CanvasDrag::Knife { start: pos, current: pos };
            return;
        }
        if let Some(hit_wire) = self.hit_test_socket(canvas_rect, pos) {
            self.drag = CanvasDrag::Wire(hit_wire);
            return;
        }
        if let Some((nid, is_collapse)) = self.hit_test_node(canvas_rect, pos) {
            self.selected_node = Some(nid);
            if is_collapse {
                if let Some(n) = self.graph.nodes.get_mut(&nid) {
                    n.collapsed = !n.collapsed;
                }
            } else {
                self.drag = CanvasDrag::Node(nid);
            }
            return;
        }
        if let Some(bid) = self.hit_test_backdrop_header(canvas_rect, pos) {
            self.drag = CanvasDrag::Backdrop(bid);
        } else {
            self.drag = CanvasDrag::Pan;
        }
    }

    fn apply_active_drag(&mut self, delta: Vec2, ptr_pos: Option<Pos2>) {
        match self.drag {
            CanvasDrag::Pan => self.pan += delta,
            CanvasDrag::Node(nid) => {
                if let Some(node) = self.graph.nodes.get_mut(&nid) {
                    node.position[0] += delta.x / self.zoom.max(0.1);
                    node.position[1] += delta.y / self.zoom.max(0.1);
                }
            }
            CanvasDrag::Backdrop(bid) => {
                if let Some(bd) = self.graph.backdrops.iter_mut().find(|b| b.id == bid) {
                    bd.pos[0] += delta.x / self.zoom.max(0.1);
                    bd.pos[1] += delta.y / self.zoom.max(0.1);
                }
            }
            CanvasDrag::Knife { start, .. } => {
                if let Some(pos) = ptr_pos {
                    self.drag = CanvasDrag::Knife { start, current: pos };
                }
            }
            CanvasDrag::Wire(_) | CanvasDrag::None => {}
        }
    }

    fn finish_wire_drop(&mut self, canvas_rect: Rect, pending: PendingWire, drop_pos: Pos2) {
        let Some(target) = self.hit_test_socket(canvas_rect, drop_pos) else {
            return;
        };
        if pending.from_output == target.from_output {
            return;
        }
        let (from_node, from_sock, to_node, to_sock) = if pending.from_output {
            (pending.node, pending.socket, target.node, target.socket)
        } else {
            (target.node, target.socket, pending.node, pending.socket)
        };
        match self.graph.connect(from_node, from_sock, to_node, to_sock) {
            Ok(()) => {
                self.evaluator.mark_dirty_from(&self.graph, to_node);
                self.status_banner = None;
            }
            Err(err) => {
                self.status_banner = Some((err.to_string(), true));
            }
        }
    }

    fn cut_wires_along_segment(&mut self, canvas_rect: Rect, a: Pos2, b: Pos2) {
        let mut to_remove = Vec::new();
        for (idx, conn) in self.graph.connections.iter().enumerate() {
            let Some(p0) = self.socket_screen_pos(canvas_rect, conn.from_node, conn.from_socket, true) else {
                continue;
            };
            let Some(p3) = self.socket_screen_pos(canvas_rect, conn.to_node, conn.to_socket, false) else {
                continue;
            };
            let pts = sample_cubic_bezier(p0, p3);
            let crossed = pts.windows(2).any(|w| segments_intersect(a, b, w[0], w[1]));
            if crossed {
                to_remove.push(idx);
            }
        }
        for idx in to_remove.into_iter().rev() {
            if let Some(conn) = self.graph.connections.get(idx).copied() {
                self.graph.disconnect_index(idx);
                self.evaluator.mark_dirty_from(&self.graph, conn.to_node);
            }
        }
    }

    fn draw_backdrops(&self, painter: &egui::Painter, canvas_rect: Rect) {
        for bd in &self.graph.backdrops {
            let min = self.canvas_to_screen(canvas_rect, bd.pos);
            let size = vec2(bd.size[0] * self.zoom, bd.size[1] * self.zoom);
            let rect = Rect::from_min_size(min, size);
            let fill = Color32::from_rgba_unmultiplied(bd.color[0], bd.color[1], bd.color[2], bd.color[3].min(52));
            let stroke = Color32::from_rgba_unmultiplied(
                bd.color[0].saturating_add(45),
                bd.color[1].saturating_add(45),
                bd.color[2].saturating_add(45),
                120,
            );
            painter.rect_filled(rect, CornerRadius::same(8), fill);
            painter.rect_stroke(rect, CornerRadius::same(8), Stroke::new(1.0, stroke), StrokeKind::Inside);
            painter.text(
                pos2(rect.min.x + 10.0, rect.min.y + 8.0),
                Align2::LEFT_TOP,
                &bd.title,
                FontId::proportional((11.0 * self.zoom).clamp(8.5, 14.0)),
                Color32::from_rgb(198, 204, 218),
            );
        }
    }

    fn draw_wires(&self, painter: &egui::Painter, canvas_rect: Rect) {
        for conn in &self.graph.connections {
            let Some(p0) = self.socket_screen_pos(canvas_rect, conn.from_node, conn.from_socket, true) else {
                continue;
            };
            let Some(p3) = self.socket_screen_pos(canvas_rect, conn.to_node, conn.to_socket, false) else {
                continue;
            };
            let col = self
                .graph
                .nodes
                .get(&conn.from_node)
                .and_then(|n| n.kind.spec().outputs.get(conn.from_socket).copied())
                .map_or(TEXT_MUTED, |s| socket_color(s.kind));
            let pts = sample_cubic_bezier(p0, p3);
            painter.add(Shape::line(pts.clone(), Stroke::new((3.4 * self.zoom).clamp(2.0, 5.0), Color32::from_rgba_unmultiplied(10, 12, 16, 170))));
            painter.add(Shape::line(pts, Stroke::new((1.9 * self.zoom).clamp(1.2, 3.0), col)));
        }
    }

    fn draw_nodes(&self, painter: &egui::Painter, canvas_rect: Rect) {
        let pending_wire = match self.drag {
            CanvasDrag::Wire(w) => Some(w),
            _ => None,
        };
        for node in self.graph.nodes.values() {
            let rect = self.node_screen_rect(canvas_rect, node.id);
            if !rect.intersects(canvas_rect.expand(40.0)) {
                continue;
            }
            let spec = node.kind.spec();
            let [ar, ag, ab] = spec.category.accent_rgb();
            let accent = Color32::from_rgb(ar, ag, ab);
            let is_selected = self.selected_node == Some(node.id);
            let border = if is_selected { NODE_SELECTED } else { NODE_BORDER };

            // Subtle drop shadow + card body
            painter.rect_filled(rect.translate(vec2(0.0, 3.0)), CornerRadius::same(7), Color32::from_rgba_unmultiplied(0, 0, 0, 75));
            painter.rect_filled(rect, CornerRadius::same(7), NODE_BG);

            let header_h = NODE_HEADER_H * self.zoom;
            let header_rect = Rect::from_min_size(rect.min, vec2(rect.width(), header_h));
            painter.rect_filled(
                header_rect,
                CornerRadius { nw: 7, ne: 7, sw: if node.collapsed { 7 } else { 0 }, se: if node.collapsed { 7 } else { 0 } },
                NODE_HEADER_BG,
            );
            // Clean 3px top accent strip
            painter.rect_filled(
                Rect::from_min_size(rect.min, vec2(rect.width(), (3.0 * self.zoom).max(2.0))),
                CornerRadius { nw: 7, ne: 7, sw: 0, se: 0 },
                accent,
            );

            let chevron = if node.collapsed { "▸" } else { "▾" };
            let title_font = FontId::proportional((11.5 * self.zoom).clamp(8.5, 14.0));
            let header_painter = painter.with_clip_rect(header_rect.intersect(painter.clip_rect()));
            header_painter.text(
                pos2(header_rect.min.x + 8.0 * self.zoom, header_rect.center().y),
                Align2::LEFT_CENTER,
                format!("{chevron} {}", node.title),
                title_font,
                TEXT_PRIMARY,
            );

            painter.rect_stroke(
                rect,
                CornerRadius::same(7),
                Stroke::new(if is_selected { 1.8 } else { 1.0 }, border),
                StrokeKind::Inside,
            );

            if !node.collapsed {
                self.draw_node_sockets(painter, canvas_rect, node.id, &spec.inputs, &spec.outputs, pending_wire);
                if node.preview_enabled {
                    self.draw_node_inline_thumbnail(painter, rect, node.id);
                }
            }
        }
    }

    fn draw_node_sockets(
        &self,
        painter: &egui::Painter,
        canvas_rect: Rect,
        node_id: NodeId,
        inputs: &[crate::graph::SocketDesc],
        outputs: &[crate::graph::SocketDesc],
        pending: Option<PendingWire>,
    ) {
        let sock_r = (4.6 * self.zoom).clamp(3.2, 6.5);
        let label_font = FontId::proportional((10.0 * self.zoom).clamp(7.5, 12.0));

        for (idx, sock) in inputs.iter().enumerate() {
            if let Some(center) = self.socket_screen_pos(canvas_rect, node_id, idx, false) {
                let compatible = pending.is_some_and(|w| w.from_output && w.node != node_id && SocketType::can_coerce(w.socket_type, sock.kind));
                let col = socket_color(sock.kind);
                painter.circle_filled(center, if compatible { sock_r + 1.5 } else { sock_r }, col);
                painter.circle_stroke(center, sock_r, Stroke::new(1.2, CANVAS_BG));
                painter.text(pos2(center.x + 9.0 * self.zoom, center.y), Align2::LEFT_CENTER, sock.name, label_font.clone(), TEXT_MUTED);
            }
        }
        for (idx, sock) in outputs.iter().enumerate() {
            if let Some(center) = self.socket_screen_pos(canvas_rect, node_id, idx, true) {
                let compatible = pending.is_some_and(|w| !w.from_output && w.node != node_id && SocketType::can_coerce(sock.kind, w.socket_type));
                let col = socket_color(sock.kind);
                painter.circle_filled(center, if compatible { sock_r + 1.5 } else { sock_r }, col);
                painter.circle_stroke(center, sock_r, Stroke::new(1.2, CANVAS_BG));
                painter.text(pos2(center.x - 9.0 * self.zoom, center.y), Align2::RIGHT_CENTER, sock.name, label_font.clone(), TEXT_MUTED);
            }
        }
    }

    fn draw_node_inline_thumbnail(&self, painter: &egui::Painter, node_rect: Rect, node_id: NodeId) {
        let Some((_, tex)) = self.node_textures.get(&node_id) else {
            return;
        };
        let pad = 8.0 * self.zoom;
        let thumb_s = (THUMB_BOX_H - 10.0) * self.zoom;
        let thumb_rect = Rect::from_center_size(
            pos2(node_rect.center().x, node_rect.max.y - pad - thumb_s * 0.5),
            vec2(node_rect.width() - pad * 2.0, thumb_s),
        );
        painter.rect_filled(thumb_rect, CornerRadius::same(4), CANVAS_BG);
        painter.image(
            tex.id(),
            thumb_rect,
            Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
            Color32::WHITE,
        );
        painter.rect_stroke(thumb_rect, CornerRadius::same(4), Stroke::new(1.0, NODE_BORDER), StrokeKind::Inside);
    }

    fn draw_active_drag_overlay(&self, painter: &egui::Painter, canvas_rect: Rect) {
        match self.drag {
            CanvasDrag::Wire(pending) => {
                if let Some(start) = self.socket_screen_pos(canvas_rect, pending.node, pending.socket, pending.from_output)
                    && let Some(end) = painter.ctx().input(|i| i.pointer.hover_pos())
                {
                    let (a, b) = if pending.from_output { (start, end) } else { (end, start) };
                    let pts = sample_cubic_bezier(a, b);
                    painter.add(Shape::line(pts, Stroke::new(2.2, socket_color(pending.socket_type))));
                }
            }
            CanvasDrag::Knife { start, current } => {
                painter.line_segment([start, current], Stroke::new(2.0, Color32::from_rgb(232, 84, 92)));
            }
            _ => {}
        }
    }

    fn draw_minimap(&mut self, painter: &egui::Painter, canvas_rect: Rect, ui: &Ui) {
        let Some(map_rect) = minimap_rect(canvas_rect) else {
            return;
        };
        painter.rect_filled(map_rect, CornerRadius::same(6), Color32::from_rgba_unmultiplied(18, 20, 25, 220));
        painter.rect_stroke(map_rect, CornerRadius::same(6), Stroke::new(1.0, NODE_BORDER), StrokeKind::Inside);

        let Some((min_x, min_y, max_x, max_y)) = graph_bounds(&self.graph) else {
            return;
        };
        let pad = 160.0;
        let bmin_x = min_x - pad;
        let bmin_y = min_y - pad;
        let span_x = (max_x - min_x + pad * 2.0).max(400.0);
        let span_y = (max_y - min_y + pad * 2.0).max(300.0);
        let to_map = |gx: f32, gy: f32| -> Pos2 {
            pos2(
                map_rect.min.x + ((gx - bmin_x) / span_x) * map_rect.width(),
                map_rect.min.y + ((gy - bmin_y) / span_y) * map_rect.height(),
            )
        };

        for node in self.graph.nodes.values() {
            let p = to_map(node.position[0], node.position[1]);
            let [r, g, b] = node.kind.spec().category.accent_rgb();
            let nr = Rect::from_min_size(p, vec2((NODE_WIDTH / span_x) * map_rect.width(), 6.0));
            painter.rect_filled(nr, CornerRadius::same(2), Color32::from_rgb(r, g, b));
        }

        // Current viewport frustum
        let v0 = self.screen_to_canvas(canvas_rect, canvas_rect.min);
        let v1 = self.screen_to_canvas(canvas_rect, canvas_rect.max);
        let vp_rect = Rect::from_min_max(to_map(v0[0], v0[1]), to_map(v1[0], v1[1])).intersect(map_rect);
        painter.rect_stroke(vp_rect, CornerRadius::same(2), Stroke::new(1.2, NODE_SELECTED), StrokeKind::Inside);

        // Click or drag inside minimap to scrub camera smoothly without fighting canvas pan
        if ui.input(|i| i.pointer.primary_down())
            && matches!(self.drag, CanvasDrag::None)
            && let Some(pos) = ui.input(|i| i.pointer.interact_pos())
            && map_rect.contains(pos)
        {
            let target_x = bmin_x + ((pos.x - map_rect.min.x) / map_rect.width()) * span_x;
            let target_y = bmin_y + ((pos.y - map_rect.min.y) / map_rect.height()) * span_y;
            self.pan = vec2(
                canvas_rect.width() * 0.5 - target_x * self.zoom,
                canvas_rect.height() * 0.5 - target_y * self.zoom,
            );
        }
    }

    fn draw_status_toast(&self, painter: &egui::Painter, canvas_rect: Rect) {
        let Some((msg, is_err)) = &self.status_banner else {
            return;
        };
        let bg = if *is_err {
            Color32::from_rgba_unmultiplied(110, 36, 42, 230)
        } else {
            Color32::from_rgba_unmultiplied(32, 68, 64, 230)
        };
        let toast_rect = Rect::from_min_size(
            pos2(canvas_rect.min.x + 14.0, canvas_rect.max.y - 36.0),
            vec2((canvas_rect.width() - 190.0).clamp(180.0, 520.0), 24.0),
        );
        painter.rect_filled(toast_rect, CornerRadius::same(5), bg);
        let display_msg = if msg.chars().count() > 74 {
            let truncated: String = msg.chars().take(71).collect();
            format!("{truncated}...")
        } else {
            msg.clone()
        };
        let toast_painter = painter.with_clip_rect(toast_rect.intersect(painter.clip_rect()));
        toast_painter.text(
            pos2(toast_rect.min.x + 10.0, toast_rect.center().y),
            Align2::LEFT_CENTER,
            display_msg,
            FontId::proportional(11.0),
            TEXT_PRIMARY,
        );
    }

    fn node_screen_rect(&self, canvas_rect: Rect, node_id: NodeId) -> Rect {
        let Some(node) = self.graph.nodes.get(&node_id) else {
            return Rect::NOTHING;
        };
        let min = self.canvas_to_screen(canvas_rect, node.position);
        let spec = node.kind.spec();
        let rows = spec.inputs.len().max(spec.outputs.len()).max(1) as f32;
        let h = if node.collapsed {
            NODE_HEADER_H
        } else {
            let thumb = if node.preview_enabled { THUMB_BOX_H } else { 8.0 };
            NODE_HEADER_H + 8.0 + rows * SOCKET_ROW_H + thumb
        };
        Rect::from_min_size(min, vec2(NODE_WIDTH * self.zoom, h * self.zoom))
    }

    fn socket_screen_pos(&self, canvas_rect: Rect, node_id: NodeId, socket: usize, is_output: bool) -> Option<Pos2> {
        let node = self.graph.nodes.get(&node_id)?;
        let rect = self.node_screen_rect(canvas_rect, node_id);
        let y = if node.collapsed {
            rect.center().y
        } else {
            rect.min.y + (NODE_HEADER_H + 14.0 + (socket as f32) * SOCKET_ROW_H) * self.zoom
        };
        let x = if is_output { rect.max.x } else { rect.min.x };
        Some(pos2(x, y))
    }

    fn hit_test_socket(&self, canvas_rect: Rect, pos: Pos2) -> Option<PendingWire> {
        let hit_r = (11.0 * self.zoom).clamp(8.0, 15.0);
        for node in self.graph.nodes.values() {
            let spec = node.kind.spec();
            for (idx, sock) in spec.outputs.iter().enumerate() {
                if let Some(c) = self.socket_screen_pos(canvas_rect, node.id, idx, true)
                    && c.distance(pos) <= hit_r
                {
                    return Some(PendingWire { node: node.id, socket: idx, from_output: true, socket_type: sock.kind });
                }
            }
            for (idx, sock) in spec.inputs.iter().enumerate() {
                if let Some(c) = self.socket_screen_pos(canvas_rect, node.id, idx, false)
                    && c.distance(pos) <= hit_r
                {
                    return Some(PendingWire { node: node.id, socket: idx, from_output: false, socket_type: sock.kind });
                }
            }
        }
        None
    }

    fn hit_test_node(&self, canvas_rect: Rect, pos: Pos2) -> Option<(NodeId, bool)> {
        for node in self.graph.nodes.values().rev() {
            let rect = self.node_screen_rect(canvas_rect, node.id);
            if rect.contains(pos) {
                let chevron_rect = Rect::from_min_size(rect.min, vec2(26.0 * self.zoom, NODE_HEADER_H * self.zoom));
                return Some((node.id, chevron_rect.contains(pos)));
            }
        }
        None
    }

    fn hit_test_backdrop_header(&self, canvas_rect: Rect, pos: Pos2) -> Option<BackdropId> {
        for bd in self.graph.backdrops.iter().rev() {
            let min = self.canvas_to_screen(canvas_rect, bd.pos);
            let header = Rect::from_min_size(min, vec2(bd.size[0] * self.zoom, 24.0 * self.zoom));
            if header.contains(pos) {
                return Some(bd.id);
            }
        }
        None
    }

    fn show_fuzzy_finder(&mut self, ui: &Ui, canvas_rect: Rect) {
        let matches = filter_node_kinds(&self.finder_query, self.finder_category);
        if self.finder_cursor >= matches.len() {
            self.finder_cursor = 0;
        }
        let mut nav_moved = false;
        if ui.input(|i| i.key_pressed(Key::ArrowDown)) && !matches.is_empty() {
            self.finder_cursor = (self.finder_cursor + 1) % matches.len();
            nav_moved = true;
        }
        if ui.input(|i| i.key_pressed(Key::ArrowUp)) && !matches.is_empty() {
            self.finder_cursor = if self.finder_cursor == 0 { matches.len() - 1 } else { self.finder_cursor - 1 };
            nav_moved = true;
        }
        let enter_pick = ui.input(|i| i.key_pressed(Key::Enter));

        let popup_w = (canvas_rect.width() - 24.0).clamp(240.0, 350.0);
        let px = (canvas_rect.center().x - popup_w * 0.5).clamp(canvas_rect.min.x + 8.0, (canvas_rect.max.x - popup_w - 8.0).max(canvas_rect.min.x + 8.0));
        let py = (canvas_rect.min.y + 42.0).clamp(canvas_rect.min.y + 8.0, (canvas_rect.max.y - 260.0).max(canvas_rect.min.y + 8.0));
        let popup_pos = pos2(px, py);
        let mut chosen: Option<NodeKind> = None;
        if enter_pick {
            chosen = matches.get(self.finder_cursor).copied();
        }

        let opened_this_frame = self.finder_just_opened;
        let area_resp = Area::new(Id::new("nodelab.fuzzy_finder"))
            .order(Order::Foreground)
            .fixed_pos(popup_pos)
            .show(ui.ctx(), |ui| {
                Frame::new()
                    .fill(PANEL_BG)
                    .stroke(Stroke::new(1.0, NODE_BORDER))
                    .corner_radius(CornerRadius::same(8))
                    .inner_margin(Margin::same(10))
                    .show(ui, |ui| {
                        ui.set_width(popup_w);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Add Node").strong().color(TEXT_PRIMARY));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if ui.small_button("×").clicked() {
                                    self.finder_open = false;
                                }
                            });
                        });
                        let edit = ui.add(
                            TextEdit::singleline(&mut self.finder_query)
                                .hint_text("Search 39 procedural nodes…")
                                .desired_width((popup_w - 20.0).max(160.0)),
                        );
                        if self.finder_just_opened {
                            edit.request_focus();
                            self.finder_just_opened = false;
                        }

                        ui.horizontal_wrapped(|ui| {
                            if ui.selectable_label(self.finder_category.is_none(), "All").clicked() {
                                self.finder_category = None;
                            }
                            for cat in [
                                NodeCategory::Generator,
                                NodeCategory::Sdf,
                                NodeCategory::Filter,
                                NodeCategory::Transform,
                                NodeCategory::MathColor,
                                NodeCategory::Output,
                            ] {
                                if ui.selectable_label(self.finder_category == Some(cat), cat.label()).clicked() {
                                    self.finder_category = Some(cat);
                                }
                            }
                        });
                        ui.separator();

                        ScrollArea::vertical().max_height(240.0).show(ui, |ui| {
                            for (idx, &kind) in matches.iter().enumerate() {
                                let spec = kind.spec();
                                let [r, g, b] = spec.category.accent_rgb();
                                let selected = idx == self.finder_cursor;
                                let row_text = RichText::new(format!("● {}  [{}]", spec.title, spec.category.label()))
                                    .color(if selected { Color32::WHITE } else { Color32::from_rgb(r, g, b) });
                                let resp = ui.selectable_label(selected, row_text).on_hover_text(spec.description);
                                if selected && nav_moved {
                                    ui.scroll_to_rect(resp.rect, Some(egui::Align::Center));
                                }
                                if resp.clicked() {
                                    chosen = Some(kind);
                                }
                            }
                        });
                    });
            });

        // Close finder when user clicks outside its popup bounds
        if ui.input(|i| i.pointer.primary_pressed())
            && !opened_this_frame
            && let Some(pos) = ui.input(|i| i.pointer.interact_pos())
            && !area_resp.response.rect.contains(pos)
        {
            self.finder_open = false;
        }

        if let Some(kind) = chosen {
            let nid = self.graph.add_node(kind, self.finder_spawn_pos);
            self.selected_node = Some(nid);
            self.finder_open = false;
        }
    }

    fn show_right_panel(&mut self, ui: &mut Ui, right_rect: Rect) {
        ui.painter().rect_filled(right_rect, 0.0, PANEL_BG);
        ui.painter().line_segment(
            [right_rect.min, pos2(right_rect.min.x, right_rect.max.y)],
            Stroke::new(1.0, NODE_BORDER),
        );

        let inner = right_rect.shrink2(vec2(10.0, 8.0));
        let mut panel_ui = ui.new_child(egui::UiBuilder::new().max_rect(inner));
        panel_ui.set_clip_rect(right_rect.intersect(ui.clip_rect()));

        // Preview mode selector
        panel_ui.horizontal(|ui| {
            for tab in [PreviewTab::Output2D, PreviewTab::PbrSphere, PreviewTab::PbrPlane, PreviewTab::WgslCode] {
                if ui
                    .selectable_label(self.preview_tab == tab, RichText::new(tab.label()).size(11.0))
                    .on_hover_text(tab.tooltip())
                    .clicked()
                {
                    self.preview_tab = tab;
                }
            }
        });
        panel_ui.add_space(4.0);

        let preview_side = inner.width().min(right_rect.height() * 0.36).clamp(150.0, 240.0);
        let light_dragging = self.show_preview_viewport(&mut panel_ui, preview_side);
        panel_ui.add_space(6.0);
        panel_ui.separator();
        panel_ui.add_space(4.0);

        // Publish Mod Name row
        panel_ui.horizontal(|ui| {
            ui.label(RichText::new("Mod Name").size(11.0).color(TEXT_MUTED));
            ui.add(TextEdit::singleline(&mut self.mod_publish_name).desired_width((inner.width() - 78.0).max(80.0)));
        });
        panel_ui.add_space(4.0);
        panel_ui.separator();

        // Selected node parameter inspector
        let mut param_dragging = false;
        ScrollArea::vertical().auto_shrink([false, false]).show(&mut panel_ui, |ui| {
            param_dragging = self.show_selected_node_inspector(ui);
        });
        self.adaptive.is_dragging = light_dragging || param_dragging;
    }

    fn show_preview_viewport(&mut self, ui: &mut Ui, side: f32) -> bool {
        match self.preview_tab {
            PreviewTab::Output2D => {
                let (rect, _) = ui.allocate_exact_size(vec2(side, side), Sense::hover());
                ui.painter().rect_filled(rect, CornerRadius::same(6), CANVAS_BG);
                if let Some(ref tex) = self.output_texture {
                    ui.painter().image(tex.id(), rect, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
                }
                ui.painter().rect_stroke(rect, CornerRadius::same(6), Stroke::new(1.0, NODE_BORDER), StrokeKind::Inside);
                false
            }
            PreviewTab::PbrSphere | PreviewTab::PbrPlane => {
                let (rect, _) = ui.allocate_exact_size(vec2(side, side), Sense::hover());
                ui.painter().rect_filled(rect, CornerRadius::same(6), CANVAS_BG);
                if let Some(ref tex) = self.pbr_texture {
                    ui.painter().image(tex.id(), rect, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
                }
                ui.painter().rect_stroke(rect, CornerRadius::same(6), Stroke::new(1.0, NODE_BORDER), StrokeKind::Inside);
                let slider_resp = ui.add(Slider::new(&mut self.light_azimuth, -3.14..=3.14).text("Key Light"));
                slider_resp.dragged()
            }
            PreviewTab::WgslCode => {
                ScrollArea::vertical().max_height(side).show(ui, |ui| {
                    ui.label(RichText::new(&self.cached_wgsl).monospace().size(9.5).color(TEXT_PRIMARY));
                });
                false
            }
        }
    }

    fn show_selected_node_inspector(&mut self, ui: &mut Ui) -> bool {
        let Some(nid) = self.selected_node else {
            ui.label(RichText::new("Select any node to edit parameters.\nShortcuts: Tab/Space add · Alt+Drag slice wire · Del delete.").size(11.0).color(TEXT_MUTED));
            return false;
        };
        let Some(node_snapshot) = self.graph.nodes.get(&nid).cloned() else {
            return false;
        };
        let spec = node_snapshot.kind.spec();

        ui.horizontal(|ui| {
            ui.label(RichText::new(&node_snapshot.title).strong().size(13.0).color(TEXT_PRIMARY));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Delete").on_hover_text("Remove selected node (Del)").clicked() {
                    self.graph.remove_node(nid);
                    self.selected_node = None;
                }
            });
        });
        if self.selected_node.is_none() {
            return false;
        }
        ui.label(RichText::new(spec.description).size(10.5).color(TEXT_MUTED));
        ui.add_space(6.0);

        let mut any_dragging = false;
        let mut changed_param: Option<(String, crate::types::ParamValue)> = None;

        for pspec in &spec.params {
            let Some(current) = node_snapshot.params.get(pspec.key).cloned() else {
                continue;
            };
            let (updated, dragging) = show_param_widget(ui, nid, pspec, current);
            any_dragging |= dragging;
            if let Some(val) = updated {
                changed_param = Some((pspec.key.to_string(), val));
            }
        }

        if let Some((key, val)) = changed_param {
            if self.graph.set_param(nid, &key, val).unwrap_or(false) {
                self.evaluator.mark_dirty_from(&self.graph, nid);
            }
        }

        // Clean socket legend at bottom of inspector
        ui.add_space(8.0);
        ui.separator();
        ui.label(RichText::new("Sockets").size(10.5).color(ACCENT_PRIMARY));
        for sock in &spec.inputs {
            ui.label(RichText::new(format!("→ {} ({})", sock.name, sock.kind.label())).size(10.5).color(socket_color(sock.kind)));
        }
        for sock in &spec.outputs {
            ui.label(RichText::new(format!("← {} ({})", sock.name, sock.kind.label())).size(10.5).color(socket_color(sock.kind)));
        }
        any_dragging
    }
}

fn show_param_widget(
    ui: &mut Ui,
    nid: NodeId,
    pspec: &crate::graph::ParamSpec,
    current: crate::types::ParamValue,
) -> (Option<crate::types::ParamValue>, bool) {
    match current {
        crate::types::ParamValue::Float(mut v) => {
            let resp = ui.add(Slider::new(&mut v, pspec.min..=pspec.max).text(pspec.label));
            let val = resp.changed().then_some(crate::types::ParamValue::Float(v));
            (val, resp.dragged())
        }
        crate::types::ParamValue::Int(mut v) => {
            let resp = ui.add(Slider::new(&mut v, (pspec.min as i32)..=(pspec.max as i32)).text(pspec.label));
            let val = resp.changed().then_some(crate::types::ParamValue::Int(v));
            (val, resp.dragged())
        }
        crate::types::ParamValue::Bool(mut b) => {
            let val = ui.checkbox(&mut b, pspec.label).changed().then_some(crate::types::ParamValue::Bool(b));
            (val, false)
        }
        crate::types::ParamValue::Choice(cur) => {
            let mut next = None;
            ui.horizontal(|ui| {
                ui.label(RichText::new(pspec.label).size(11.0).color(TEXT_MUTED));
                egui::ComboBox::from_id_salt(("nodelab.choice", nid.0, pspec.key))
                    .selected_text(&cur)
                    .show_ui(ui, |ui| {
                        for &opt in pspec.choices {
                            if ui.selectable_label(cur == opt, opt).clicked() {
                                next = Some(crate::types::ParamValue::Choice(opt.to_string()));
                            }
                        }
                    });
            });
            (next, false)
        }
        crate::types::ParamValue::Color(mut rgba) => {
            let mut next = None;
            ui.horizontal(|ui| {
                ui.label(RichText::new(pspec.label).size(11.0).color(TEXT_MUTED));
                let mut rgb = [rgba[0], rgba[1], rgba[2]];
                if ui.color_edit_button_rgb(&mut rgb).changed() {
                    rgba[0] = rgb[0];
                    rgba[1] = rgb[1];
                    rgba[2] = rgb[2];
                    next = Some(crate::types::ParamValue::Color(rgba));
                }
            });
            (next, false)
        }
        crate::types::ParamValue::Ramp(stops) => {
            ui.label(RichText::new(format!("{} ({} stops)", pspec.label, stops.len())).size(11.0).color(TEXT_MUTED));
            let (bar, _) = ui.allocate_exact_size(vec2(ui.available_width().max(80.0), 14.0), Sense::hover());
            draw_ramp_preview_bar(ui.painter(), bar, &stops);
            (None, false)
        }
        crate::types::ParamValue::Vec2(_) => (None, false),
    }
}

fn minimap_rect(canvas_rect: Rect) -> Option<Rect> {
    if canvas_rect.width() < 420.0 || canvas_rect.height() < 260.0 {
        return None;
    }
    let map_size = vec2(156.0, 102.0);
    Some(Rect::from_min_size(
        pos2(canvas_rect.max.x - map_size.x - 14.0, canvas_rect.max.y - map_size.y - 14.0),
        map_size,
    ))
}

fn socket_color(kind: SocketType) -> Color32 {
    let [r, g, b] = kind.rgb();
    Color32::from_rgb(r, g, b)
}

fn sample_cubic_bezier(p0: Pos2, p3: Pos2) -> Vec<Pos2> {
    let span = ((p3.x - p0.x).abs() * 0.55).clamp(36.0, 180.0);
    let p1 = pos2(p0.x + span, p0.y);
    let p2 = pos2(p3.x - span, p3.y);
    const STEPS: usize = 24;
    let mut pts = Vec::with_capacity(STEPS + 1);
    for i in 0..=STEPS {
        let t = (i as f32) / (STEPS as f32);
        let u = 1.0 - t;
        let x = u * u * u * p0.x + 3.0 * u * u * t * p1.x + 3.0 * u * t * t * p2.x + t * t * t * p3.x;
        let y = u * u * u * p0.y + 3.0 * u * u * t * p1.y + 3.0 * u * t * t * p2.y + t * t * t * p3.y;
        pts.push(pos2(x, y));
    }
    pts
}

fn segments_intersect(a: Pos2, b: Pos2, c: Pos2, d: Pos2) -> bool {
    let orient = |p: Pos2, q: Pos2, r: Pos2| (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x);
    let o1 = orient(a, b, c);
    let o2 = orient(a, b, d);
    let o3 = orient(c, d, a);
    let o4 = orient(c, d, b);
    (o1 * o2 < 0.0) && (o3 * o4 < 0.0)
}

fn graph_bounds(graph: &NodeGraph) -> Option<(f32, f32, f32, f32)> {
    let mut iter = graph.nodes.values();
    let first = iter.next()?;
    let mut min_x = first.position[0];
    let mut min_y = first.position[1];
    let mut max_x = first.position[0] + NODE_WIDTH;
    let mut max_y = first.position[1] + 150.0;
    for n in iter {
        min_x = min_x.min(n.position[0]);
        min_y = min_y.min(n.position[1]);
        max_x = max_x.max(n.position[0] + NODE_WIDTH);
        max_y = max_y.max(n.position[1] + 150.0);
    }
    Some((min_x, min_y, max_x, max_y))
}

fn filter_node_kinds(query: &str, category: Option<NodeCategory>) -> Vec<NodeKind> {
    let q = query.trim().to_ascii_lowercase();
    NodeKind::ALL
        .iter()
        .copied()
        .filter(|kind| {
            let spec = kind.spec();
            if category.is_some_and(|c| spec.category != c) {
                return false;
            }
            if q.is_empty() {
                return true;
            }
            spec.title.to_ascii_lowercase().contains(&q)
                || kind.slug().contains(&q)
                || spec.description.to_ascii_lowercase().contains(&q)
        })
        .collect()
}

fn draw_ramp_preview_bar(painter: &egui::Painter, rect: Rect, stops: &[crate::types::ColorStop]) {
    const BINS: usize = 24;
    let step_w = rect.width() / (BINS as f32);
    for i in 0..BINS {
        let t = (i as f32 + 0.5) / (BINS as f32);
        let c = crate::nodes::eval_color_ramp(stops, t);
        let cell = Rect::from_min_size(pos2(rect.min.x + (i as f32) * step_w, rect.min.y), vec2(step_w + 0.5, rect.height()));
        painter.rect_filled(cell, 0.0, Color32::from_rgb(f32_to_u8(c[0]), f32_to_u8(c[1]), f32_to_u8(c[2])));
    }
    painter.rect_stroke(rect, CornerRadius::same(3), Stroke::new(1.0, NODE_BORDER), StrokeKind::Inside);
}

/// Fast software Blinn-Phong / GGX PBR sphere or tilted plane preview rendered from 4 PBR maps.
pub fn render_pbr_preview_rgba(maps: &PbrMaterialMaps, sphere: bool, azimuth: f32) -> (u32, u32, Vec<u8>) {
    let side = 160u32;
    let mut out = vec![0u8; (side as usize) * (side as usize) * 4];
    let (ls, lc) = azimuth.sin_cos();
    let lx = lc * 0.72;
    let ly = -0.48f32;
    let lz = (ls * 0.55 + 0.65).clamp(0.25, 1.0);
    let l_inv = 1.0 / (lx * lx + ly * ly + lz * lz).sqrt().max(1e-6);
    let light = [lx * l_inv, ly * l_inv, lz * l_inv];
    let hx_raw = light[0];
    let hy_raw = light[1];
    let hz_raw = light[2] + 1.0;
    let h_inv = 1.0 / (hx_raw * hx_raw + hy_raw * hy_raw + hz_raw * hz_raw).sqrt().max(1e-6);
    let half_vec = [hx_raw * h_inv, hy_raw * h_inv, hz_raw * h_inv];

    for y in 0..side {
        let ny = ((y as f32 + 0.5) / (side as f32)) * 2.0 - 1.0;
        for x in 0..side {
            let nx = ((x as f32 + 0.5) / (side as f32)) * 2.0 - 1.0;
            let idx = ((y * side + x) as usize) * 4;
            let (u, v, base_n) = if sphere {
                let r2 = nx * nx + ny * ny;
                if r2 > 0.86 {
                    out[idx] = 20;
                    out[idx + 1] = 21;
                    out[idx + 2] = 24;
                    out[idx + 3] = 255;
                    continue;
                }
                let r_norm = r2 / 0.86;
                let nz = (1.0 - r_norm).max(0.0).sqrt();
                let u = (nx.atan2(nz) / std::f32::consts::TAU) + 0.5;
                let v = (ny.clamp(-1.0, 1.0).asin() / std::f32::consts::PI) + 0.5;
                (u, v, [nx, ny, nz])
            } else {
                let u = nx * 0.5 + 0.5;
                let v = ny * 0.5 + 0.5;
                (u, v, [0.0, -0.25, 0.968])
            };

            let albedo = sample_rgba8_uv(&maps.albedo_rgba8, maps.width, maps.height, u, v);
            let n_map = sample_rgba8_uv(&maps.normal_rgba8, maps.width, maps.height, u, v);
            let rough = sample_rgba8_uv(&maps.roughness_rgba8, maps.width, maps.height, u, v)[0].clamp(0.06, 1.0);

            let tx = (n_map[0] * 2.0 - 1.0) * 0.65;
            let ty = (n_map[1] * 2.0 - 1.0) * 0.65;
            let wx = base_n[0] + tx;
            let wy = base_n[1] + ty;
            let wz = base_n[2] + (n_map[2] * 2.0 - 1.0) * 0.35;
            let n_inv = 1.0 / (wx * wx + wy * wy + wz * wz).sqrt().max(1e-6);
            let n = [wx * n_inv, wy * n_inv, wz * n_inv];

            let ndotl = (n[0] * light[0] + n[1] * light[1] + n[2] * light[2]).max(0.0);
            let ndoth = (n[0] * half_vec[0] + n[1] * half_vec[1] + n[2] * half_vec[2]).max(0.0);
            let shininess = 4.0 + (1.0 - rough) * (1.0 - rough) * 96.0;
            let spec = ndoth.powf(shininess) * (1.1 - rough * 0.85);
            let ambient = 0.22;

            out[idx] = f32_to_u8(clamp_finite(albedo[0] * (ambient + ndotl * 0.9) + spec * 0.55, 0.0, 1.0));
            out[idx + 1] = f32_to_u8(clamp_finite(albedo[1] * (ambient + ndotl * 0.9) + spec * 0.55, 0.0, 1.0));
            out[idx + 2] = f32_to_u8(clamp_finite(albedo[2] * (ambient + ndotl * 0.9) + spec * 0.55, 0.0, 1.0));
            out[idx + 3] = 255;
        }
    }
    (side, side, out)
}

fn sample_rgba8_uv(buf: &[u8], w: u32, h: u32, u: f32, v: f32) -> [f32; 4] {
    if w == 0 || h == 0 || buf.len() < 4 {
        return [0.5, 0.5, 0.5, 1.0];
    }
    let x = ((u.rem_euclid(1.0) * (w as f32)) as u32).min(w - 1) as usize;
    let y = ((v.rem_euclid(1.0) * (h as f32)) as u32).min(h - 1) as usize;
    let idx = (y * (w as usize) + x) * 4;
    if idx + 3 >= buf.len() {
        return [0.5, 0.5, 0.5, 1.0];
    }
    [
        buf[idx] as f32 / 255.0,
        buf[idx + 1] as f32 / 255.0,
        buf[idx + 2] as f32 / 255.0,
        buf[idx + 3] as f32 / 255.0,
    ]
}
