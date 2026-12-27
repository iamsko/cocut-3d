//! Quiet-Luxury Obsidian host shell for CoCut 3D.
//!
//! Unifies Motion & Comp (`EffectcraftApp`), the interactive `cocut-hollywood` 3D VFX Lab,
//! `cocut-sculpt3d`, `cocut-nodelab`, `cocut-animate2d`, and `cocut-stagemap` under one
//! 42 px top tab bar with zero neon glows and zero emojis as UI icons.

use std::collections::BTreeMap;

use cocut_animate2d::{Animate2DProject, Animate2DUiState, show_animate2d_studio};
use cocut_hollywood::keyframe_graph::{ExprContext, eval_bezier_ease, eval_expression, eval_spring_progress};
use cocut_hollywood::scene_3d_graph::{
    Camera3D, invert_homography_3x3, project_homography, solve_homography_dlt,
};
use cocut_hollywood::{HollywoodFrame, HollywoodPowerSpec, catalog, execute_power};
use cocut_nodelab::NodeLabUiState;
use cocut_sculpt3d::Studio3DUi;
use cocut_stagemap::{StageMapSession, show_stagemap_studio};
use effectcraft_ui_egui::EffectcraftApp;
use egui::{
    Align, Color32, ColorImage, CornerRadius, FontId, Layout, Margin, Painter, Pos2, Rect,
    RichText, ScrollArea, Sense, Slider, Stroke, StrokeKind, TextureHandle, TextureOptions, Ui,
    Visuals, pos2, vec2,
};
use serde_json::{Map, Value, json};

// Quiet-Luxury Obsidian palette.
const OBS_BAR_BG: Color32 = Color32::from_rgb(0x0E, 0x10, 0x14);
const OBS_CANVAS_BG: Color32 = Color32::from_rgb(0x11, 0x13, 0x18);
const OBS_PANEL_BG: Color32 = Color32::from_rgb(0x15, 0x18, 0x20);
const OBS_ELEVATED_BG: Color32 = Color32::from_rgb(0x1C, 0x20, 0x2A);
const OBS_BORDER: Color32 = Color32::from_rgb(0x20, 0x24, 0x2E);
const OBS_TEXT: Color32 = Color32::from_rgb(0xE8, 0xEC, 0xF2);
const OBS_MUTED: Color32 = Color32::from_rgb(0x8E, 0x97, 0xA8);
const COBALT: Color32 = Color32::from_rgb(0x3B, 0x82, 0xF6);
const EMERALD_OK: Color32 = Color32::from_rgb(0x22, 0xC5, 0x5E);
const AMBER_WARN: Color32 = Color32::from_rgb(0xD9, 0x9B, 0x26);
const CRIMSON_ERR: Color32 = Color32::from_rgb(0xDC, 0x4C, 0x4C);

// Light palette.
const LT_BAR_BG: Color32 = Color32::from_rgb(0xF6, 0xF7, 0xFA);
const LT_CANVAS_BG: Color32 = Color32::from_rgb(0xEE, 0xF0, 0xF5);
const LT_PANEL_BG: Color32 = Color32::from_rgb(0xFF, 0xFF, 0xFF);
const LT_ELEVATED_BG: Color32 = Color32::from_rgb(0xE8, 0xEC, 0xF3);
const LT_BORDER: Color32 = Color32::from_rgb(0xD3, 0xD8, 0xE2);
const LT_TEXT: Color32 = Color32::from_rgb(0x16, 0x19, 0x21);
const LT_MUTED: Color32 = Color32::from_rgb(0x5B, 0x64, 0x74);
const LT_COBALT: Color32 = Color32::from_rgb(0x25, 0x63, 0xEB);

#[derive(Clone, Copy)]
struct Palette {
    bar_bg: Color32,
    canvas_bg: Color32,
    panel_bg: Color32,
    elevated_bg: Color32,
    border: Color32,
    text: Color32,
    muted: Color32,
    accent: Color32,
}

fn palette(dark: bool) -> Palette {
    if dark {
        Palette {
            bar_bg: OBS_BAR_BG,
            canvas_bg: OBS_CANVAS_BG,
            panel_bg: OBS_PANEL_BG,
            elevated_bg: OBS_ELEVATED_BG,
            border: OBS_BORDER,
            text: OBS_TEXT,
            muted: OBS_MUTED,
            accent: COBALT,
        }
    } else {
        Palette {
            bar_bg: LT_BAR_BG,
            canvas_bg: LT_CANVAS_BG,
            panel_bg: LT_PANEL_BG,
            elevated_bg: LT_ELEVATED_BG,
            border: LT_BORDER,
            text: LT_TEXT,
            muted: LT_MUTED,
            accent: LT_COBALT,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StudioTab {
    Motion,
    VfxLab,
    Sculpt3D,
    NodeLab,
    Animate2D,
    StageMap,
}

impl StudioTab {
    const ALL: [Self; 6] = [
        Self::Motion,
        Self::VfxLab,
        Self::Sculpt3D,
        Self::NodeLab,
        Self::Animate2D,
        Self::StageMap,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::Motion => "Motion & Comp",
            Self::VfxLab => "3D VFX Lab",
            Self::Sculpt3D => "3D Sculpt",
            Self::NodeLab => "NodeLab",
            Self::Animate2D => "Animate 2D",
            Self::StageMap => "StageMap 3D",
        }
    }
}

struct VfxLabState {
    powers: Vec<HollywoodPowerSpec>,
    selected_idx: usize,
    category_filter: String,
    search: String,
    params_by_id: BTreeMap<String, Map<String, Value>>,
    last_report: String,
    last_error: Option<String>,
    base_frame: HollywoodFrame,
    preview_tex: Option<TextureHandle>,
    // Curve & Spring sandbox
    bezier: [f64; 4],
    spring_k: f64,
    spring_c: f64,
    spring_m: f64,
    // Expression sandbox
    expr_text: String,
    expr_t: f64,
    expr_fps: f64,
    expr_value: f64,
    expr_bass: f64,
    expr_beat: f64,
    expr_energy: f64,
    // 3D Camera & DLT Corner-Pin sandbox
    camera: Camera3D,
    pin_dst: [[f64; 2]; 4],
}

impl VfxLabState {
    fn new() -> Self {
        let powers = catalog();
        let mut params_by_id = BTreeMap::new();
        for spec in &powers {
            let mut defaults = Map::new();
            if let Some(props) = spec
                .params_schema
                .get("properties")
                .and_then(Value::as_object)
            {
                for (key, prop) in props {
                    if let Some(def) = prop.get("default") {
                        defaults.insert(key.clone(), def.clone());
                    }
                }
            }
            params_by_id.insert(spec.id.to_owned(), defaults);
        }

        let base_frame = build_lab_frame(160, 90);
        Self {
            powers,
            selected_idx: 0,
            category_filter: "all".to_owned(),
            search: String::new(),
            params_by_id,
            last_report: "Select a power and run it on the preview frame.".to_owned(),
            last_error: None,
            base_frame,
            preview_tex: None,
            bezier: [0.42, 0.0, 0.58, 1.0],
            spring_k: 180.0,
            spring_c: 14.0,
            spring_m: 1.0,
            expr_text: "value + sin(t * tau) * 0.35 + bass * 0.4".to_owned(),
            expr_t: 0.25,
            expr_fps: 24.0,
            expr_value: 0.5,
            expr_bass: 0.6,
            expr_beat: 1.0,
            expr_energy: 0.7,
            camera: Camera3D::default(),
            pin_dst: [[0.08, 0.04], [0.94, 0.10], [0.98, 0.94], [0.02, 0.90]],
        }
    }

    fn selected_spec(&self) -> Option<&HollywoodPowerSpec> {
        self.powers.get(self.selected_idx)
    }

    fn ensure_preview_texture(&mut self, ctx: &egui::Context) {
        if self.preview_tex.is_some() {
            return;
        }
        let img = ColorImage::from_rgba_unmultiplied(
            [self.base_frame.width as usize, self.base_frame.height as usize],
            &self.base_frame.to_rgba8(),
        );
        self.preview_tex = Some(ctx.load_texture("vfx_lab_preview", img, TextureOptions::LINEAR));
    }

    fn run_selected(&mut self, ctx: &egui::Context) {
        let Some(spec) = self.selected_spec() else {
            return;
        };
        let id = spec.id;
        let params_obj = self
            .params_by_id
            .get(id)
            .cloned()
            .unwrap_or_default();
        let params_val = Value::Object(params_obj);
        let mut frame = self.base_frame.clone();
        match execute_power(id, &params_val, &mut frame, None) {
            Ok(report) => {
                let img = ColorImage::from_rgba_unmultiplied(
                    [frame.width as usize, frame.height as usize],
                    &frame.to_rgba8(),
                );
                self.preview_tex =
                    Some(ctx.load_texture("vfx_lab_preview", img, TextureOptions::LINEAR));
                self.last_report = serde_json::to_string_pretty(&report)
                    .unwrap_or_else(|_| report.summary.clone());
                self.last_error = None;
            }
            Err(err) => {
                self.last_error = Some(err);
            }
        }
    }
}

fn build_lab_frame(width: u32, height: u32) -> HollywoodFrame {
    let mut frame = HollywoodFrame::new_filled(width, height, [0.09, 0.11, 0.16, 1.0]);
    let w_f = width.max(1) as f32;
    let h_f = height.max(1) as f32;
    for y in 0..height {
        for x in 0..width {
            let u = x as f32 / w_f;
            let v = y as f32 / h_f;
            let dx = u - 0.48;
            let dy = v - 0.46;
            let key = (-(dx * dx + dy * dy) * 16.0).exp();
            let rim = (-(u - 0.85).powi(2) * 32.0).exp() * (1.0 - v * 0.5);
            let floor = if v > 0.72 { (v - 0.72) * 0.65 } else { 0.0 };
            frame.set_pixel(
                x,
                y,
                [
                    (0.08 + 0.10 * u + 0.75 * key + 0.12 * rim + floor * 0.3).clamp(0.0, 1.0),
                    (0.10 + 0.14 * (1.0 - v) + 0.52 * key + 0.24 * rim + floor * 0.35)
                        .clamp(0.0, 1.0),
                    (0.15 + 0.24 * v + 0.38 * key + 0.46 * rim + floor * 0.42).clamp(0.0, 1.0),
                    1.0,
                ],
            );
        }
    }
    frame
}

pub struct CoCut3DApp {
    active_tab: StudioTab,
    dark_theme: bool,
    status_note: String,
    framework_installed: bool,
    motion: EffectcraftApp,
    vfx_lab: VfxLabState,
    sculpt_ui: Option<Studio3DUi>,
    nodelab_ui: Option<NodeLabUiState>,
    animate2d_project: Option<Animate2DProject>,
    animate2d_ui: Animate2DUiState,
    stagemap: Option<StageMapSession>,
}

impl CoCut3DApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let framework_installed = match effectcraft_ui_egui::framework::install(&cc.egui_ctx) {
            Ok(()) => true,
            Err(err) => {
                log::warn!("craft-ui runtime install warning: {err}");
                false
            }
        };
        EffectcraftApp::install_ime_reset_hooks(&cc.egui_ctx);

        let dark_theme = true;
        apply_host_visuals(&cc.egui_ctx, dark_theme);

        let mut motion = EffectcraftApp::new(effectcraft_host::session()).with_embedded(true);
        motion.sync_host_theme(dark_theme);

        Self {
            active_tab: StudioTab::Motion,
            dark_theme,
            status_note: "Ready".to_owned(),
            framework_installed,
            motion,
            vfx_lab: VfxLabState::new(),
            sculpt_ui: None,
            nodelab_ui: None,
            animate2d_project: None,
            animate2d_ui: Animate2DUiState::default(),
            stagemap: None,
        }
    }

    fn toggle_theme(&mut self, ctx: &egui::Context) {
        self.dark_theme = !self.dark_theme;
        apply_host_visuals(ctx, self.dark_theme);
        self.motion.sync_host_theme(self.dark_theme);
    }

    fn ensure_active_studio(&mut self) {
        match self.active_tab {
            StudioTab::Sculpt3D => {
                if self.sculpt_ui.is_none() {
                    self.sculpt_ui = Some(Studio3DUi::default());
                }
            }
            StudioTab::NodeLab => {
                if self.nodelab_ui.is_none() {
                    self.nodelab_ui = Some(NodeLabUiState::default());
                }
            }
            StudioTab::Animate2D => {
                if self.animate2d_project.is_none() {
                    self.animate2d_project = Some(Animate2DProject::default());
                }
            }
            StudioTab::StageMap => {
                if self.stagemap.is_none() {
                    self.stagemap = Some(StageMapSession::default());
                }
            }
            StudioTab::Motion | StudioTab::VfxLab => {}
        }
    }

    fn draw_top_bar(&mut self, ui: &mut Ui) {
        let pal = palette(self.dark_theme);
        let bar_rect = ui.available_rect_before_wrap();
        ui.painter().rect_filled(bar_rect, CornerRadius::ZERO, pal.bar_bg);
        ui.painter().line_segment(
            [
                pos2(bar_rect.left(), bar_rect.bottom() - 0.5),
                pos2(bar_rect.right(), bar_rect.bottom() - 0.5),
            ],
            Stroke::new(1.0, pal.border),
        );

        ui.horizontal_centered(|ui| {
            ui.add_space(12.0);
            // Left: Brand mark
            let (mark_rect, _) = ui.allocate_exact_size(vec2(8.0, 18.0), Sense::hover());
            ui.painter()
                .rect_filled(mark_rect, CornerRadius::same(2), pal.accent);
            ui.add_space(6.0);
            ui.label(
                RichText::new("CoCut 3D")
                    .font(FontId::proportional(14.5))
                    .strong()
                    .color(pal.text),
            );
            ui.add_space(18.0);

            // Center: Live tab bar with crisp cobalt active underline
            for tab in StudioTab::ALL {
                let active = self.active_tab == tab;
                let text_col = if active { pal.text } else { pal.muted };
                let btn = egui::Button::new(
                    RichText::new(tab.label())
                        .font(FontId::proportional(12.5))
                        .color(text_col),
                )
                .fill(Color32::TRANSPARENT)
                .stroke(Stroke::NONE)
                .min_size(vec2(0.0, 34.0));
                let resp = ui.add(btn);
                if active {
                    let r = resp.rect;
                    ui.painter().line_segment(
                        [
                            pos2(r.left() + 4.0, bar_rect.bottom() - 1.5),
                            pos2(r.right() - 4.0, bar_rect.bottom() - 1.5),
                        ],
                        Stroke::new(2.0, pal.accent),
                    );
                } else if resp.hovered() {
                    let r = resp.rect;
                    ui.painter().line_segment(
                        [
                            pos2(r.left() + 4.0, bar_rect.bottom() - 1.5),
                            pos2(r.right() - 4.0, bar_rect.bottom() - 1.5),
                        ],
                        Stroke::new(1.0, pal.border),
                    );
                }
                if resp.clicked() {
                    self.active_tab = tab;
                    self.status_note = tab.label().to_owned();
                }
                ui.add_space(6.0);
            }

            // Right: Theme toggle + status indicator
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.add_space(12.0);
                let (dot_rect, _) = ui.allocate_exact_size(vec2(8.0, 8.0), Sense::hover());
                ui.painter()
                    .circle_filled(dot_rect.center(), 3.5, EMERALD_OK);
                ui.add_space(6.0);
                ui.label(
                    RichText::new(&self.status_note)
                        .font(FontId::proportional(11.5))
                        .color(pal.muted),
                );
                ui.add_space(12.0);
                let theme_label = if self.dark_theme { "Light" } else { "Dark" };
                let toggle = egui::Button::new(
                    RichText::new(theme_label)
                        .font(FontId::proportional(11.5))
                        .color(pal.text),
                )
                .fill(pal.elevated_bg)
                .stroke(Stroke::new(1.0, pal.border))
                .corner_radius(CornerRadius::same(4))
                .min_size(vec2(52.0, 24.0));
                if ui.add(toggle).clicked() {
                    let ctx = ui.ctx().clone();
                    self.toggle_theme(&ctx);
                }
            });
        });
    }

    fn draw_vfx_lab(&mut self, ui: &mut Ui) {
        let pal = palette(self.dark_theme);
        let ctx = ui.ctx().clone();
        self.vfx_lab.ensure_preview_texture(&ctx);

        let rect = ui.available_rect_before_wrap();
        ui.painter().rect_filled(rect, CornerRadius::ZERO, pal.canvas_bg);

        let left_w = (rect.width() * 0.21).clamp(210.0, 290.0);
        let right_w = (rect.width() * 0.30).clamp(280.0, 390.0);
        let mid_w = (rect.width() - left_w - right_w).max(260.0);

        let left_rect = Rect::from_min_size(rect.min, vec2(left_w, rect.height()));
        let mid_rect = Rect::from_min_size(pos2(left_rect.right(), rect.top()), vec2(mid_w, rect.height()));
        let right_rect = Rect::from_min_size(pos2(mid_rect.right(), rect.top()), vec2(right_w, rect.height()));

        let mut left_ui = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(left_rect)
                .id_salt("vfx_catalog"),
        );
        draw_vfx_catalog(&mut left_ui, &mut self.vfx_lab, pal);

        let mut mid_ui = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(mid_rect)
                .id_salt("vfx_sandboxes"),
        );
        draw_vfx_sandboxes(&mut mid_ui, &mut self.vfx_lab, pal);

        let mut right_ui = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(right_rect)
                .id_salt("vfx_inspector"),
        );
        draw_vfx_inspector(&mut right_ui, &mut self.vfx_lab, pal);
    }
}

impl eframe::App for CoCut3DApp {
    fn on_exit(&mut self) {
        eframe::App::on_exit(&mut self.motion);
        effectcraft_host::stop_helpers();
    }

    fn raw_input_hook(&mut self, ctx: &egui::Context, raw_input: &mut egui::RawInput) {
        if self.framework_installed {
            self.motion.before_input(ctx);
        }
        if self.active_tab == StudioTab::Motion {
            self.motion.raw_input_embedded(ctx, raw_input);
        }
    }

    fn logic(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        self.motion.logic_embedded(ctx, frame);
        if self.motion.take_close_request() {
            self.active_tab = StudioTab::VfxLab;
            self.status_note = "Motion session returned to lab".to_owned();
        }
    }

    fn ui(&mut self, ui: &mut Ui, frame: &mut eframe::Frame) {
        #[cfg(not(target_arch = "wasm32"))]
        if self.framework_installed {
            effectcraft_ui_egui::framework::before_ui(ui.ctx(), &*frame);
        }

        let pal = palette(self.dark_theme);
        let full = ui.available_rect_before_wrap();
        let bar_rect = Rect::from_min_size(full.min, vec2(full.width(), 42.0));
        let body_rect = Rect::from_min_max(pos2(full.min.x, bar_rect.max.y), full.max);

        let mut bar_ui = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(bar_rect)
                .id_salt("cocut3d_topbar"),
        );
        self.draw_top_bar(&mut bar_ui);

        self.ensure_active_studio();

        let mut body_ui = ui.new_child(
            egui::UiBuilder::new()
                .max_rect(body_rect)
                .id_salt("cocut3d_body"),
        );
        body_ui
            .painter()
            .rect_filled(body_rect, CornerRadius::ZERO, pal.canvas_bg);
        match self.active_tab {
            StudioTab::Motion => {
                self.motion.draw_embedded(&mut body_ui, frame);
            }
            StudioTab::VfxLab => {
                self.draw_vfx_lab(&mut body_ui);
            }
            StudioTab::Sculpt3D => {
                if let Some(sculpt) = self.sculpt_ui.as_mut() {
                    sculpt.show(&mut body_ui);
                }
                apply_host_visuals(body_ui.ctx(), self.dark_theme);
            }
            StudioTab::NodeLab => {
                if let Some(nodelab) = self.nodelab_ui.as_mut() {
                    nodelab.show(&mut body_ui);
                }
            }
            StudioTab::Animate2D => {
                if let Some(proj) = self.animate2d_project.as_mut() {
                    let rect = body_ui.available_rect_before_wrap();
                    let _ = show_animate2d_studio(&mut body_ui, rect, proj, &mut self.animate2d_ui);
                }
            }
            StudioTab::StageMap => {
                if let Some(stagemap) = self.stagemap.as_mut() {
                    show_stagemap_studio(&mut body_ui, stagemap);
                }
            }
        }
    }
}

fn apply_host_visuals(ctx: &egui::Context, dark: bool) {
    let pal = palette(dark);
    let mut visuals = if dark {
        Visuals::dark()
    } else {
        Visuals::light()
    };
    visuals.panel_fill = pal.canvas_bg;
    visuals.window_fill = pal.panel_bg;
    visuals.extreme_bg_color = pal.bar_bg;
    visuals.faint_bg_color = pal.elevated_bg;
    visuals.override_text_color = Some(pal.text);
    visuals.selection.bg_fill = pal.accent.gamma_multiply(0.28);
    visuals.selection.stroke = Stroke::new(1.0, pal.accent);
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, pal.border);
    visuals.widgets.inactive.bg_fill = pal.elevated_bg;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, pal.border);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, pal.accent);
    ctx.set_visuals(visuals);
}

fn panel_frame(pal: Palette) -> egui::Frame {
    egui::Frame::NONE
        .fill(pal.panel_bg)
        .stroke(Stroke::new(1.0, pal.border))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::same(10))
}

fn draw_vfx_catalog(ui: &mut Ui, lab: &mut VfxLabState, pal: Palette) {
    egui::Frame::NONE
        .fill(pal.panel_bg)
        .stroke(Stroke::new(1.0, pal.border))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ui.label(
                RichText::new("HOLLYWOOD 3D / VFX POWERS")
                    .font(FontId::proportional(11.0))
                    .strong()
                    .color(pal.muted),
            );
            ui.add_space(6.0);
            ui.add(
                egui::TextEdit::singleline(&mut lab.search)
                    .hint_text("Search powers...")
                    .desired_width(f32::INFINITY),
            );
            ui.add_space(6.0);
            ui.horizontal_wrapped(|ui| {
                for cat in ["all", "vfx", "optical", "style", "ai_director", "audio"] {
                    let active = lab.category_filter == cat;
                    if ui.selectable_label(active, cat).clicked() {
                        lab.category_filter = cat.to_owned();
                    }
                }
            });
            ui.add_space(6.0);
            let query = lab.search.to_ascii_lowercase();
            ScrollArea::vertical().show(ui, |ui| {
                for (idx, spec) in lab.powers.iter().enumerate() {
                    if lab.category_filter != "all" && spec.category != lab.category_filter {
                        continue;
                    }
                    if !query.is_empty()
                        && !spec.name.to_ascii_lowercase().contains(&query)
                        && !spec.id.to_ascii_lowercase().contains(&query)
                    {
                        continue;
                    }
                    let selected = idx == lab.selected_idx;
                    let fill = if selected {
                        pal.accent.gamma_multiply(0.18)
                    } else {
                        pal.elevated_bg
                    };
                    let stroke = if selected {
                        Stroke::new(1.0, pal.accent)
                    } else {
                        Stroke::new(1.0, pal.border)
                    };
                    let resp = egui::Frame::NONE
                        .fill(fill)
                        .stroke(stroke)
                        .corner_radius(CornerRadius::same(4))
                        .inner_margin(Margin::symmetric(8, 6))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.label(
                                RichText::new(format!("{:02}  {}", spec.number, spec.name))
                                    .font(FontId::proportional(12.0))
                                    .color(pal.text),
                            );
                            ui.label(
                                RichText::new(spec.category)
                                    .font(FontId::proportional(10.5))
                                    .color(pal.muted),
                            );
                        })
                        .response
                        .interact(Sense::click());
                    if resp.clicked() {
                        lab.selected_idx = idx;
                    }
                    ui.add_space(4.0);
                }
            });
        });
}

fn draw_vfx_sandboxes(ui: &mut Ui, lab: &mut VfxLabState, pal: Palette) {
    ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            egui::Frame::NONE
                .fill(pal.canvas_bg)
                .inner_margin(Margin::same(10))
                .show(ui, |ui| {
                    draw_curve_sandbox(ui, lab, pal);
                    ui.add_space(10.0);
                    draw_expression_sandbox(ui, lab, pal);
                    ui.add_space(10.0);
                    draw_camera_dlt_sandbox(ui, lab, pal);
                });
        });
}

fn draw_curve_sandbox(ui: &mut Ui, lab: &mut VfxLabState, pal: Palette) {
    panel_frame(pal).show(ui, |ui| {
        ui.label(
            RichText::new("BEZIER & DAMPED SPRING CURVES")
                .font(FontId::proportional(11.0))
                .strong()
                .color(pal.muted),
        );
        ui.add_space(6.0);
        let (canvas, _) =
            ui.allocate_exact_size(vec2(ui.available_width(), 120.0), Sense::hover());
        let p = ui.painter_at(canvas);
        draw_curve_plot(&p, canvas, lab, pal);

        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            ui.add(Slider::new(&mut lab.bezier[0], 0.0..=1.0).text("x1"));
            ui.add(Slider::new(&mut lab.bezier[1], -0.4..=1.4).text("y1"));
            ui.add(Slider::new(&mut lab.bezier[2], 0.0..=1.0).text("x2"));
            ui.add(Slider::new(&mut lab.bezier[3], -0.4..=1.4).text("y2"));
        });
        ui.horizontal_wrapped(|ui| {
            ui.add(Slider::new(&mut lab.spring_k, 10.0..=450.0).text("stiffness"));
            ui.add(Slider::new(&mut lab.spring_c, 1.0..=60.0).text("damping"));
            ui.add(Slider::new(&mut lab.spring_m, 0.2..=4.0).text("mass"));
        });
    });
}

fn draw_curve_plot(p: &Painter, rect: Rect, lab: &VfxLabState, pal: Palette) {
    p.rect_filled(rect, CornerRadius::same(4), pal.bar_bg);
    p.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, pal.border),
        StrokeKind::Inside,
    );
    let inner = rect.shrink2(vec2(10.0, 14.0));
    let y0 = inner.bottom() - inner.height() * 0.15;
    let y1 = inner.top() + inner.height() * 0.2;
    let map_pt = |u: f64, y: f64| -> Pos2 {
        pos2(
            inner.left() + inner.width() * u as f32,
            y0 + (y1 - y0) * y as f32,
        )
    };
    p.line_segment(
        [map_pt(0.0, 0.0), map_pt(1.0, 0.0)],
        Stroke::new(1.0, pal.border),
    );
    p.line_segment(
        [map_pt(0.0, 1.0), map_pt(1.0, 1.0)],
        Stroke::new(1.0, pal.border),
    );

    let mut bez_pts = Vec::with_capacity(65);
    let mut spr_pts = Vec::with_capacity(65);
    for i in 0..=64 {
        let u = i as f64 / 64.0;
        let yb = eval_bezier_ease(u, lab.bezier[0], lab.bezier[1], lab.bezier[2], lab.bezier[3]);
        let ys = eval_spring_progress(u, lab.spring_k, lab.spring_c, lab.spring_m);
        bez_pts.push(map_pt(u, yb));
        spr_pts.push(map_pt(u, ys));
    }
    p.add(egui::Shape::line(bez_pts, Stroke::new(2.0, pal.accent)));
    p.add(egui::Shape::line(spr_pts, Stroke::new(1.5, AMBER_WARN)));
}

fn draw_expression_sandbox(ui: &mut Ui, lab: &mut VfxLabState, pal: Palette) {
    panel_frame(pal).show(ui, |ui| {
        ui.label(
            RichText::new("MATH EXPRESSION EVALUATOR")
                .font(FontId::proportional(11.0))
                .strong()
                .color(pal.muted),
        );
        ui.add_space(6.0);
        ui.add(
            egui::TextEdit::singleline(&mut lab.expr_text)
                .font(FontId::monospace(12.0))
                .desired_width(f32::INFINITY),
        );
        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            ui.add(Slider::new(&mut lab.expr_t, 0.0..=4.0).text("t"));
            ui.add(Slider::new(&mut lab.expr_value, -2.0..=2.0).text("value"));
            ui.add(Slider::new(&mut lab.expr_bass, 0.0..=1.0).text("bass"));
            ui.add(Slider::new(&mut lab.expr_beat, 0.0..=1.0).text("beat"));
            ui.add(Slider::new(&mut lab.expr_energy, 0.0..=1.0).text("energy"));
        });

        let mut ctx = ExprContext::new(lab.expr_t, lab.expr_fps, 4.0, lab.expr_value);
        ctx.bass = lab.expr_bass;
        ctx.beat = lab.expr_beat;
        ctx.energy = lab.expr_energy;

        match eval_expression(&lab.expr_text, &ctx) {
            Ok(val) => {
                ui.label(
                    RichText::new(format!("Output @ t={:.2}s:  {val:.6}", lab.expr_t))
                        .font(FontId::monospace(12.0))
                        .color(EMERALD_OK),
                );
                draw_expression_sparkline(ui, &lab.expr_text, &ctx, pal);
            }
            Err(err) => {
                ui.label(
                    RichText::new(format!("Expression error: {err}"))
                        .font(FontId::monospace(11.5))
                        .color(CRIMSON_ERR),
                );
            }
        }
    });
}

fn draw_expression_sparkline(ui: &mut Ui, expr: &str, base_ctx: &ExprContext, pal: Palette) {
    let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 54.0), Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, CornerRadius::same(4), pal.bar_bg);
    p.rect_stroke(
        rect,
        CornerRadius::same(4),
        Stroke::new(1.0, pal.border),
        StrokeKind::Inside,
    );

    let mut samples = Vec::with_capacity(65);
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for i in 0..=64 {
        let mut c = base_ctx.clone();
        c.t = (i as f64 / 64.0) * 2.0;
        c.time = c.t;
        c.frame = c.t * c.fps;
        if let Ok(v) = eval_expression(expr, &c) {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
            samples.push(v);
        }
    }
    if samples.len() < 2 || !min_v.is_finite() || !max_v.is_finite() {
        return;
    }
    let span = (max_v - min_v).max(1e-6);
    let inner = rect.shrink2(vec2(6.0, 6.0));
    let pts: Vec<Pos2> = samples
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let u = i as f32 / (samples.len() - 1) as f32;
            let ny = ((*v - min_v) / span) as f32;
            pos2(
                inner.left() + inner.width() * u,
                inner.bottom() - inner.height() * ny,
            )
        })
        .collect();
    p.add(egui::Shape::line(pts, Stroke::new(1.5, pal.accent)));
}

fn draw_camera_dlt_sandbox(ui: &mut Ui, lab: &mut VfxLabState, pal: Palette) {
    panel_frame(pal).show(ui, |ui| {
        ui.label(
            RichText::new("3D CAMERA & 8x8 DLT CORNER-PIN SOLVER")
                .font(FontId::proportional(11.0))
                .strong()
                .color(pal.muted),
        );
        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            ui.add(Slider::new(&mut lab.camera.fov_deg, 18.0..=110.0).text("FOV"));
            ui.add(Slider::new(&mut lab.camera.yaw_deg, -90.0..=90.0).text("Yaw"));
            ui.add(Slider::new(&mut lab.camera.pitch_deg, -60.0..=60.0).text("Pitch"));
            ui.add(Slider::new(&mut lab.camera.dof_strength, 0.0..=2.0).text("DoF"));
        });
        ui.add_space(4.0);
        let corner_names = ["TL", "TR", "BR", "BL"];
        for (i, label) in corner_names.iter().enumerate() {
            ui.horizontal(|ui| {
                ui.label(RichText::new(*label).font(FontId::monospace(11.0)).color(pal.muted));
                ui.add(Slider::new(&mut lab.pin_dst[i][0], -0.25..=1.25).text("x"));
                ui.add(Slider::new(&mut lab.pin_dst[i][1], -0.25..=1.25).text("y"));
            });
        }
        let unit_src = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        match solve_homography_dlt(unit_src, lab.pin_dst) {
            Ok(h) => {
                let inv_ok = invert_homography_3x3(h).is_ok();
                let center = project_homography(h, 0.5, 0.5);
                ui.label(
                    RichText::new(format!(
                        "H = [{:.3}, {:.3}, {:.3} | {:.3}, {:.3}, {:.3} | {:.3}, {:.3}, {:.3}]",
                        h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], h[8]
                    ))
                    .font(FontId::monospace(10.5))
                    .color(pal.text),
                );
                let center_txt = match center {
                    Some((cx, cy)) => format!("Center -> ({cx:.3}, {cy:.3})  |  inv_ok={inv_ok}"),
                    None => format!("Center behind camera  |  inv_ok={inv_ok}"),
                };
                ui.label(
                    RichText::new(center_txt)
                        .font(FontId::monospace(10.5))
                        .color(pal.muted),
                );
            }
            Err(err) => {
                ui.label(
                    RichText::new(format!("DLT error: {err}"))
                        .font(FontId::monospace(11.0))
                        .color(CRIMSON_ERR),
                );
            }
        }
    });
}

fn draw_vfx_inspector(ui: &mut Ui, lab: &mut VfxLabState, pal: Palette) {
    let ctx = ui.ctx().clone();
    egui::Frame::NONE
        .fill(pal.panel_bg)
        .stroke(Stroke::new(1.0, pal.border))
        .inner_margin(Margin::same(10))
        .show(ui, |ui| {
            ScrollArea::vertical().show(ui, |ui| {
                if let Some(tex) = &lab.preview_tex {
                    let w = ui.available_width();
                    ui.image((tex.id(), vec2(w, w * 9.0 / 16.0)));
                    ui.add_space(8.0);
                }

                let Some(spec) = lab.selected_spec().cloned() else {
                    return;
                };
                ui.label(
                    RichText::new(spec.name)
                        .font(FontId::proportional(14.0))
                        .strong()
                        .color(pal.text),
                );
                ui.label(
                    RichText::new(format!("{}  |  {}", spec.id, spec.pro_equivalent))
                        .font(FontId::proportional(10.5))
                        .color(pal.muted),
                );
                ui.add_space(4.0);
                ui.label(RichText::new(spec.summary).font(FontId::proportional(11.5)).color(pal.text));
                ui.add_space(8.0);

                let params_map = lab.params_by_id.entry(spec.id.to_owned()).or_default();
                draw_schema_controls(ui, &spec.params_schema, params_map, pal);
                ui.add_space(8.0);

                let run_btn = egui::Button::new(
                    RichText::new("Run on Preview Frame")
                        .font(FontId::proportional(12.0))
                        .color(Color32::WHITE),
                )
                .fill(pal.accent)
                .corner_radius(CornerRadius::same(4))
                .min_size(vec2(ui.available_width(), 28.0));
                if ui.add(run_btn).clicked() {
                    lab.run_selected(&ctx);
                }

                if let Some(err) = &lab.last_error {
                    ui.add_space(6.0);
                    ui.label(RichText::new(err).font(FontId::monospace(11.0)).color(CRIMSON_ERR));
                }

                ui.add_space(8.0);
                ui.label(
                    RichText::new("EXECUTION REPORT")
                        .font(FontId::proportional(10.5))
                        .strong()
                        .color(pal.muted),
                );
                ui.add(
                    egui::TextEdit::multiline(&mut lab.last_report)
                        .font(FontId::monospace(10.5))
                        .desired_rows(7)
                        .desired_width(f32::INFINITY)
                        .interactive(false),
                );
            });
        });
}

fn draw_schema_controls(ui: &mut Ui, schema: &Value, values: &mut Map<String, Value>, pal: Palette) {
    let Some(props) = schema.get("properties").and_then(Value::as_object) else {
        return;
    };
    for (key, prop) in props {
        let ptype = prop.get("type").and_then(Value::as_str).unwrap_or("number");
        match ptype {
            "boolean" => {
                let mut v = values
                    .get(key)
                    .and_then(Value::as_bool)
                    .or_else(|| prop.get("default").and_then(Value::as_bool))
                    .unwrap_or(false);
                if ui.checkbox(&mut v, key).changed() {
                    values.insert(key.clone(), Value::Bool(v));
                }
            }
            "integer" => {
                let min = prop.get("minimum").and_then(Value::as_i64).unwrap_or(0);
                let max = prop.get("maximum").and_then(Value::as_i64).unwrap_or(100);
                let mut v = values
                    .get(key)
                    .and_then(Value::as_i64)
                    .or_else(|| prop.get("default").and_then(Value::as_i64))
                    .unwrap_or(min);
                if ui.add(Slider::new(&mut v, min..=max).text(key)).changed() {
                    values.insert(key.clone(), json!(v));
                }
            }
            "string" => {
                let mut v = values
                    .get(key)
                    .and_then(Value::as_str)
                    .or_else(|| prop.get("default").and_then(Value::as_str))
                    .unwrap_or_default()
                    .to_owned();
                ui.horizontal(|ui| {
                    ui.label(RichText::new(key).color(pal.muted));
                    if ui.text_edit_singleline(&mut v).changed() {
                        values.insert(key.clone(), Value::String(v));
                    }
                });
            }
            _ => {
                let min = prop.get("minimum").and_then(Value::as_f64).unwrap_or(0.0);
                let max = prop.get("maximum").and_then(Value::as_f64).unwrap_or(1.0);
                let mut v = values
                    .get(key)
                    .and_then(Value::as_f64)
                    .or_else(|| prop.get("default").and_then(Value::as_f64))
                    .unwrap_or(min);
                if ui.add(Slider::new(&mut v, min..=max).text(key)).changed() {
                    values.insert(key.clone(), json!(v));
                }
            }
        }
    }
}
