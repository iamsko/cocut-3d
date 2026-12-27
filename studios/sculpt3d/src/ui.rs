//! Pro minimalist Dark Studio `egui` viewport for CoCut Studio 3D.
//!
//! Features a live PBR viewport with 3D perspective floor grid, XYZ orientation gizmo,
//! selected-object axis gizmo, Outliner hierarchy, Modeling/Sculpting/Lighting/Animation tabs,
//! camera presets, adaptive low-spec preview stride while dragging, and 1-click Cross-Studio
//! handoff buttons ("Send to Edit / Photo / Motion").

use egui::{
    Align, Align2, Button, Color32, ColorImage, CornerRadius, DragValue, FontId, Key, Layout, PointerButton, Pos2,
    Rect, RichText, ScrollArea, Sense, Slider, Stroke, TextureHandle, TextureOptions, Ui, UiBuilder,
    Vec2 as EguiVec2, pos2, vec2,
};

use crate::animation::{CameraPreset, CrossStudioBridgePacket, CrossStudioTarget, TurntableConfig};
use crate::math::Vec3;
use crate::mesh::{MeshAdjacency, ModelingOp, PrimitiveKind};
use crate::renderer::{PbrMaterial, RenderPasses, RenderQuality, StudioSkybox};
use crate::scene::Studio3DScene;
use crate::sculpt::{SculptBrushKind, SculptBvh, SculptHistory, SculptStrokeDab, apply_sculpt_dab, raycast_mesh};

// CoCut Dark Studio palette (obsidian surfaces, hairline borders, muted slate-cobalt accent).
const BG_VIEWPORT: Color32 = Color32::from_rgb(0x12, 0x13, 0x16);
const BG_PANEL: Color32 = Color32::from_rgb(0x19, 0x1B, 0x1F);
const BG_ELEVATED: Color32 = Color32::from_rgb(0x22, 0x25, 0x2B);
const BG_ACTIVE: Color32 = Color32::from_rgb(0x2B, 0x3C, 0x54);
const BORDER: Color32 = Color32::from_rgb(0x2E, 0x33, 0x3D);
const ACCENT: Color32 = Color32::from_rgb(0x4C, 0x82, 0xC9);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xE6, 0xE9, 0xEF);
const TEXT_MUTED: Color32 = Color32::from_rgb(0x98, 0xA1, 0xB0);
const AXIS_X: Color32 = Color32::from_rgb(0xD9, 0x5B, 0x5B);
const AXIS_Y: Color32 = Color32::from_rgb(0x5F, 0xB8, 0x78);
const AXIS_Z: Color32 = Color32::from_rgb(0x5A, 0x90, 0xD6);

/// Active workflow tab in the Studio 3D workspace.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Studio3DTab {
    #[default]
    Modeling,
    Sculpting,
    Lighting,
    Animation,
}

impl Studio3DTab {
    pub const ALL: [Self; 4] = [Self::Modeling, Self::Sculpting, Self::Lighting, Self::Animation];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Modeling => "Modeling",
            Self::Sculpting => "Sculpting",
            Self::Lighting => "Lighting",
            Self::Animation => "Animation",
        }
    }

    pub const fn shortcut(self) -> &'static str {
        match self {
            Self::Modeling => "1",
            Self::Sculpting => "2",
            Self::Lighting => "3",
            Self::Animation => "4",
        }
    }

    pub const fn tooltip(self) -> &'static str {
        match self {
            Self::Modeling => "Modeling (1) — Create primitives, extrude, inset, bevel, loop cut & Catmull-Clark Sub-D",
            Self::Sculpting => "Sculpting (2) — BVH clay brushes with X/Y/Z symmetry and stroke undo",
            Self::Lighting => "Lighting (3) — PBR materials, Key/Fill/Rim/Spot/Area lights, HDRI skybox, fog & DoF",
            Self::Animation => "Animation (4) — Camera optics (18-135mm), keyframes, 360 turntable & studio bridge",
        }
    }
}

/// Active viewport shading visualization pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ViewportPass {
    #[default]
    Beauty,
    Depth,
    Normals,
}

impl ViewportPass {
    pub const ALL: [Self; 3] = [Self::Beauty, Self::Depth, Self::Normals];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Beauty => "Beauty",
            Self::Depth => "Depth",
            Self::Normals => "Normals",
        }
    }
}

/// Stateful Studio 3D `egui` panel host.
pub struct Studio3DUi {
    pub scene: Studio3DScene,
    pub history: SculptHistory,
    pub active_tab: Studio3DTab,
    pub pass: ViewportPass,
    pub show_grid: bool,
    pub show_gizmos: bool,
    pub playing_animation: bool,
    pub turntable_cfg: TurntableConfig,
    pub text3d_draft: String,
    pub pending_bridge_packets: Vec<CrossStudioBridgePacket>,
    status_notice: String,
    viewport_tex: Option<TextureHandle>,
    last_passes: Option<RenderPasses>,
    last_render_size: (u32, u32),
    dirty: bool,
    interacting: bool,
    cached_sculpt_id: Option<u64>,
    cached_sculpt_verts: usize,
    cached_bvh: SculptBvh,
    cached_adj: MeshAdjacency,
}

impl Default for Studio3DUi {
    fn default() -> Self {
        Self::new(Studio3DScene::default_studio_scene())
    }
}

impl Studio3DUi {
    pub fn new(scene: Studio3DScene) -> Self {
        Self {
            scene,
            history: SculptHistory::default(),
            active_tab: Studio3DTab::Modeling,
            pass: ViewportPass::Beauty,
            show_grid: true,
            show_gizmos: true,
            playing_animation: false,
            turntable_cfg: TurntableConfig::default(),
            text3d_draft: "COCUT".to_string(),
            pending_bridge_packets: Vec::new(),
            status_notice: "Ready — LMB drag orbits, Shift+Drag pans, Scroll dollies".to_string(),
            viewport_tex: None,
            last_passes: None,
            last_render_size: (0, 0),
            dirty: true,
            interacting: false,
            cached_sculpt_id: None,
            cached_sculpt_verts: 0,
            cached_bvh: SculptBvh::default(),
            cached_adj: MeshAdjacency::default(),
        }
    }

    /// Mark the viewport framebuffer dirty so it re-renders on the next frame.
    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    /// Drain any queued Cross-Studio Live Bridge packets sent by the user.
    pub fn drain_bridge_packets(&mut self) -> Vec<CrossStudioBridgePacket> {
        std::mem::take(&mut self.pending_bridge_packets)
    }

    /// Show Studio 3D inside an `egui::CentralPanel` host container.
    pub fn show_window(&mut self, ui: &mut Ui) {
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(BG_VIEWPORT))
            .show_inside(ui, |ui| self.show(ui));
    }

    /// Render Studio 3D inside any parent `egui::Ui` rect (embed-safe at 1280x720+).
    pub fn show(&mut self, ui: &mut Ui) {
        self.handle_shortcuts(ui);
        self.step_animation(ui);

        let total_rect = ui.available_rect_before_wrap();
        ui.painter().rect_filled(total_rect, CornerRadius::ZERO, BG_VIEWPORT);

        // Enforce CoCut Dark Studio widget contrast even when embedded standalone.
        let visuals = ui.visuals_mut();
        visuals.dark_mode = true;
        visuals.override_text_color = Some(TEXT_PRIMARY);
        visuals.extreme_bg_color = BG_VIEWPORT;
        visuals.faint_bg_color = BG_ELEVATED;
        visuals.widgets.noninteractive.bg_fill = BG_PANEL;
        visuals.widgets.inactive.bg_fill = BG_ELEVATED;
        visuals.widgets.hovered.bg_fill = BG_ACTIVE;
        visuals.widgets.active.bg_fill = BG_ACTIVE;

        let top_h = 34.0;
        let bot_h = 28.0;
        let left_w = (total_rect.width() * 0.17).clamp(180.0, 224.0);
        let right_w = (total_rect.width() * 0.19).clamp(200.0, 250.0);

        let top_rect = Rect::from_min_max(total_rect.min, pos2(total_rect.max.x, (total_rect.min.y + top_h).min(total_rect.max.y)));
        let bot_rect = Rect::from_min_max(pos2(total_rect.min.x, (total_rect.max.y - bot_h).max(top_rect.max.y)), total_rect.max);
        let mid_top = top_rect.max.y;
        let mid_bot = bot_rect.min.y;

        let left_rect = Rect::from_min_max(pos2(total_rect.min.x, mid_top), pos2((total_rect.min.x + left_w).min(total_rect.max.x), mid_bot));
        let right_rect = Rect::from_min_max(pos2((total_rect.max.x - right_w).max(left_rect.max.x), mid_top), pos2(total_rect.max.x, mid_bot));
        let vp_rect = Rect::from_min_max(pos2(left_rect.max.x, mid_top), pos2(right_rect.min.x, mid_bot));

        self.draw_top_bar(ui, top_rect);
        self.draw_left_panel(ui, left_rect);
        self.draw_center_viewport(ui, vp_rect);
        self.draw_right_inspector(ui, right_rect);
        self.draw_status_bar(ui, bot_rect);
    }

    fn handle_shortcuts(&mut self, ui: &Ui) {
        if ui.ctx().egui_wants_keyboard_input() {
            return;
        }
        ui.ctx().input(|i| {
            if i.key_pressed(Key::Num1) {
                self.active_tab = Studio3DTab::Modeling;
            } else if i.key_pressed(Key::Num2) {
                self.active_tab = Studio3DTab::Sculpting;
            } else if i.key_pressed(Key::Num3) {
                self.active_tab = Studio3DTab::Lighting;
            } else if i.key_pressed(Key::Num4) {
                self.active_tab = Studio3DTab::Animation;
            } else if i.key_pressed(Key::F) {
                self.scene.camera.apply_preset(CameraPreset::HeroThreeQuarter);
                self.dirty = true;
            } else if i.key_pressed(Key::Space) {
                self.playing_animation = !self.playing_animation;
            } else if i.modifiers.command && i.key_pressed(Key::Z) {
                self.trigger_undo();
            } else if i.modifiers.command && i.key_pressed(Key::Y) {
                self.trigger_redo();
            }

            if self.active_tab == Studio3DTab::Sculpting {
                self.handle_sculpt_brush_shortcuts(i);
            }
        });
    }

    fn handle_sculpt_brush_shortcuts(&mut self, i: &egui::InputState) {
        let next = if i.key_pressed(Key::G) {
            Some(SculptBrushKind::Grab)
        } else if i.key_pressed(Key::I) {
            Some(SculptBrushKind::Inflate)
        } else if i.key_pressed(Key::B) {
            Some(SculptBrushKind::ClayStrips)
        } else if i.key_pressed(Key::S) {
            Some(SculptBrushKind::Smooth)
        } else if i.key_pressed(Key::C) {
            Some(SculptBrushKind::Crease)
        } else if i.key_pressed(Key::P) {
            Some(SculptBrushKind::Pinch)
        } else if i.key_pressed(Key::T) {
            Some(SculptBrushKind::Flatten)
        } else {
            None
        };
        if let Some(brush) = next {
            self.scene.sculpt.brush = brush;
            self.status_notice = format!("Brush: {} ({})", brush.label(), brush.shortcut());
        }
    }

    fn step_animation(&mut self, ui: &Ui) {
        if !self.playing_animation {
            return;
        }
        let dt = ui.ctx().input(|i| i.stable_dt).clamp(0.0, 0.1);
        let dur = self.scene.animation.duration_sec.max(0.25);
        self.scene.animation.current_time_sec += dt;
        if self.scene.animation.current_time_sec > dur {
            if self.scene.animation.looping {
                self.scene.animation.current_time_sec %= dur;
            } else {
                self.scene.animation.current_time_sec = dur;
                self.playing_animation = false;
            }
        }
        self.dirty = true;
        ui.ctx().request_repaint();
    }

    fn draw_top_bar(&mut self, ui: &mut Ui, rect: Rect) {
        ui.painter().rect_filled(rect, CornerRadius::ZERO, BG_PANEL);
        ui.painter().line_segment([pos2(rect.min.x, rect.max.y), rect.max], Stroke::new(1.0, BORDER));

        let inner = rect.shrink2(vec2(8.0, 4.0));
        let mut child = ui.new_child(UiBuilder::new().max_rect(inner).layout(Layout::left_to_right(Align::Center)));
        child.set_clip_rect(rect.intersect(ui.clip_rect()));
        child.spacing_mut().item_spacing = vec2(5.0, 0.0);

        for tab in Studio3DTab::ALL {
            let active = self.active_tab == tab;
            let btn = styled_chip_button(tab.label(), active);
            if child.add(btn).on_hover_text(tab.tooltip()).clicked() {
                self.active_tab = tab;
            }
        }

        child.separator();
        for pass in ViewportPass::ALL {
            let active = self.pass == pass;
            let tip = format!("Viewport Pass: {} — inspect rendered 3D buffer", pass.label());
            if child.add(styled_chip_button(pass.label(), active)).on_hover_text(tip).clicked() {
                self.pass = pass;
                self.dirty = true;
            }
        }

        child.separator();
        egui::ComboBox::from_id_salt("s3d-cam-preset")
            .selected_text("Cam")
            .width(64.0)
            .show_ui(&mut child, |ui| {
                for preset in CameraPreset::ALL {
                    let tip = format!("Camera Preset: {} (F resets Hero)", preset.label());
                    if ui.selectable_label(false, preset.label()).on_hover_text(tip).clicked() {
                        self.scene.camera.apply_preset(preset);
                        self.dirty = true;
                    }
                }
            });

        let compact = rect.width() < 1180.0;
        child.with_layout(Layout::right_to_left(Align::Center), |ui| {
            self.draw_bridge_button(ui, CrossStudioTarget::Motion, if compact { "-> Motion" } else { "Send to Motion" });
            self.draw_bridge_button(ui, CrossStudioTarget::Photo, if compact { "-> Photo" } else { "Send to Photo" });
            self.draw_bridge_button(ui, CrossStudioTarget::EditVideo, if compact { "-> Edit" } else { "Send to Video" });

            let low_btn = styled_chip_button(
                if self.scene.low_spec { "Low-Spec: ON" } else { "Low-Spec" },
                self.scene.low_spec,
            );
            if ui
                .add(low_btn)
                .on_hover_text("Low-Spec Adaptive Preview — halves render stride & disables bokeh for weak laptops")
                .clicked()
            {
                self.scene.low_spec = !self.scene.low_spec;
                self.dirty = true;
            }
        });
    }

    fn draw_bridge_button(&mut self, ui: &mut Ui, target: CrossStudioTarget, label: &str) {
        let btn = Button::new(RichText::new(label).size(11.5).color(TEXT_PRIMARY))
            .fill(BG_ACTIVE)
            .stroke(Stroke::new(1.0, ACCENT))
            .corner_radius(CornerRadius::same(4));
        let tip = format!(
            "Send Beauty RGBA + Linear Depth + World Normal passes live to CoCut {}",
            target.label()
        );
        if ui.add(btn).on_hover_text(tip).clicked() {
            let packet = self.scene.build_bridge_packet(target, 640, 360, RenderQuality::default());
            self.pending_bridge_packets.push(packet);
            self.status_notice = format!("Sent Beauty + Depth + Normal passes to {}", target.label());
        }
    }

    fn draw_left_panel(&mut self, ui: &mut Ui, rect: Rect) {
        ui.painter().rect_filled(rect, CornerRadius::ZERO, BG_PANEL);
        ui.painter().line_segment([pos2(rect.max.x, rect.min.y), rect.max], Stroke::new(1.0, BORDER));

        let inner = rect.shrink2(vec2(8.0, 8.0));
        let mut child = ui.new_child(UiBuilder::new().max_rect(inner).id_salt("s3d-left"));
        child.set_clip_rect(rect.intersect(ui.clip_rect()));

        ScrollArea::vertical().auto_shrink([false, false]).show(&mut child, |ui| {
            ui.label(RichText::new("OUTLINER").size(10.5).color(TEXT_MUTED).strong());
            ui.add_space(4.0);
            self.draw_outliner_list(ui);

            ui.add_space(10.0);
            ui.separator();
            ui.add_space(6.0);

            match self.active_tab {
                Studio3DTab::Modeling => self.draw_modeling_shelf(ui),
                Studio3DTab::Sculpting => self.draw_sculpt_shelf(ui),
                Studio3DTab::Lighting => self.draw_lighting_shelf(ui),
                Studio3DTab::Animation => self.draw_animation_shelf(ui),
            }
        });
    }

    fn draw_outliner_list(&mut self, ui: &mut Ui) {
        let selected = self.scene.selected_id;
        let mut new_sel = selected;
        let mut vis_toggle: Option<u64> = None;

        for obj in &self.scene.objects {
            let is_sel = selected == Some(obj.id);
            ui.horizontal(|ui| {
                let eye = if obj.visible { "●" } else { "○" };
                if ui
                    .add(styled_chip_button(eye, obj.visible))
                    .on_hover_text("Toggle object visibility in viewport and render passes")
                    .clicked()
                {
                    vis_toggle = Some(obj.id);
                }
                let row_btn = Button::new(RichText::new(&obj.name).size(12.0).color(if is_sel { TEXT_PRIMARY } else { TEXT_MUTED }))
                    .fill(if is_sel { BG_ACTIVE } else { BG_ELEVATED })
                    .stroke(Stroke::new(1.0, if is_sel { ACCENT } else { BORDER }))
                    .corner_radius(CornerRadius::same(4));
                if ui.add_sized(vec2(ui.available_width(), 22.0), row_btn).clicked() {
                    new_sel = Some(obj.id);
                }
            });
        }

        if let Some(id) = vis_toggle
            && let Some(obj) = self.scene.get_object_mut(id)
        {
            obj.visible = !obj.visible;
            self.dirty = true;
        }
        if new_sel != selected {
            self.scene.selected_id = new_sel;
        }
    }

    fn draw_modeling_shelf(&mut self, ui: &mut Ui) {
        ui.label(RichText::new("CREATE PRIMITIVE").size(10.5).color(TEXT_MUTED).strong());
        ui.add_space(4.0);
        let primitives: [(&str, &str); 7] = [
            ("Box", "box"),
            ("Icosphere", "icosphere"),
            ("UV Sphere", "uvsphere"),
            ("Cylinder", "cylinder"),
            ("Torus", "torus"),
            ("Plane", "plane"),
            ("Cone", "cone"),
        ];
        ui.horizontal_wrapped(|ui| {
            for (label, slug) in primitives {
                let tip = format!("Add {label} — Spawn procedural {label} primitive at origin");
                if ui.add(styled_chip_button(label, false)).on_hover_text(tip).clicked()
                    && let Some(kind) = PrimitiveKind::from_slug(slug)
                {
                    let title = format!("{} {}", kind.display_name(), self.scene.next_id);
                    self.scene.add_primitive(title, kind, crate::math::Transform3D::IDENTITY, PbrMaterial::studio_clay());
                    self.dirty = true;
                    self.status_notice = format!("Created {label}");
                }
            }
        });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.add(egui::TextEdit::singleline(&mut self.text3d_draft).desired_width(96.0));
            if ui
                .add(styled_chip_button("+ 3D Text", false))
                .on_hover_text("Extruded Text 3D — Generate solid beveled 3D typography mesh")
                .clicked()
            {
                let kind = PrimitiveKind::ExtrudedText3D {
                    text: self.text3d_draft.clone(),
                    depth: 0.35,
                    size: 1.0,
                };
                self.scene.add_primitive(
                    format!("Text3D {}", self.text3d_draft),
                    kind,
                    crate::math::Transform3D::IDENTITY,
                    PbrMaterial::brushed_gold(),
                );
                self.dirty = true;
            }
        });

        ui.add_space(10.0);
        ui.label(RichText::new("MODELING OPS").size(10.5).color(TEXT_MUTED).strong());
        ui.add_space(4.0);
        let ops: [(&str, &str, ModelingOp); 6] = [
            ("Catmull-Clark Sub-D", "Smoothly refine topology into quads via Catmull-Clark subdivision", ModelingOp::CatmullClarkSubdivide { iterations: 1 }),
            ("Extrude", "Extrude primary face outward along face normal", ModelingOp::Extrude { face_indices: Vec::new(), distance: 0.28 }),
            ("Inset", "Inset faces toward centroids with connecting bevel rings", ModelingOp::Inset { face_indices: Vec::new(), amount: 0.24, depth: 0.0 }),
            ("Bevel Edges", "Chamfer hard edges into light-catching studio bevels", ModelingOp::Bevel { amount: 0.14, segments: 1 }),
            ("Loop Cut (Y)", "Insert a horizontal edge loop across the mesh", ModelingOp::LoopCut { axis: 1, position: 0.0 }),
            ("Smooth Normals", "Recompute area-weighted smooth vertex normals", ModelingOp::SmoothNormals),
        ];
        for (label, tip, op) in ops {
            if ui.add_sized(vec2(ui.available_width(), 24.0), styled_chip_button(label, false)).on_hover_text(tip).clicked() {
                self.apply_selected_modeling_op(&op, label);
            }
        }
    }

    fn apply_selected_modeling_op(&mut self, op: &ModelingOp, label: &str) {
        let Some(id) = self.scene.resolve_target_id(None) else { return };
        if let Some(obj) = self.scene.get_object_mut(id) {
            match obj.mesh.apply_op(op) {
                Ok(()) => {
                    self.cached_sculpt_id = None;
                    self.dirty = true;
                    self.status_notice = format!("Applied {label} ({} tris)", obj.mesh.triangle_count());
                }
                Err(err) => {
                    self.status_notice = format!("{label} skipped: {err}");
                }
            }
        }
    }

    fn draw_sculpt_shelf(&mut self, ui: &mut Ui) {
        ui.label(RichText::new("CLAY BRUSHES").size(10.5).color(TEXT_MUTED).strong());
        ui.add_space(4.0);
        for brush in SculptBrushKind::ALL {
            let active = self.scene.sculpt.brush == brush;
            let text = format!("{}  [{}]", brush.label(), brush.shortcut());
            let tip = format!("{} ({}) — {}", brush.label(), brush.shortcut(), brush.tooltip());
            if ui.add_sized(vec2(ui.available_width(), 24.0), styled_chip_button(&text, active)).on_hover_text(tip).clicked() {
                self.scene.sculpt.brush = brush;
            }
        }

        ui.add_space(8.0);
        ui.label(RichText::new("SYMMETRY").size(10.5).color(TEXT_MUTED).strong());
        ui.horizontal(|ui| {
            if ui.add(styled_chip_button("X", self.scene.sculpt.symmetry.x)).on_hover_text("Mirror sculpt strokes across X axis").clicked() {
                self.scene.sculpt.symmetry.x = !self.scene.sculpt.symmetry.x;
            }
            if ui.add(styled_chip_button("Y", self.scene.sculpt.symmetry.y)).on_hover_text("Mirror sculpt strokes across Y axis").clicked() {
                self.scene.sculpt.symmetry.y = !self.scene.sculpt.symmetry.y;
            }
            if ui.add(styled_chip_button("Z", self.scene.sculpt.symmetry.z)).on_hover_text("Mirror sculpt strokes across Z axis").clicked() {
                self.scene.sculpt.symmetry.z = !self.scene.sculpt.symmetry.z;
            }
        });

        ui.add_space(8.0);
        ui.horizontal(|ui| {
            if ui.add_enabled(self.history.can_undo(), styled_chip_button("Undo", false)).on_hover_text("Undo sculpt stroke (Ctrl+Z)").clicked() {
                self.trigger_undo();
            }
            if ui.add_enabled(self.history.can_redo(), styled_chip_button("Redo", false)).on_hover_text("Redo sculpt stroke (Ctrl+Y)").clicked() {
                self.trigger_redo();
            }
        });
    }

    fn draw_lighting_shelf(&mut self, ui: &mut Ui) {
        ui.label(RichText::new("HDRI SKYBOX").size(10.5).color(TEXT_MUTED).strong());
        ui.add_space(4.0);
        for sb in StudioSkybox::ALL {
            let active = self.scene.lighting.skybox == sb;
            let tip = format!("Procedural HDRI Environment: {}", sb.label());
            if ui.add_sized(vec2(ui.available_width(), 24.0), styled_chip_button(sb.label(), active)).on_hover_text(tip).clicked() {
                self.scene.lighting.skybox = sb;
                self.dirty = true;
            }
        }

        ui.add_space(10.0);
        ui.label(RichText::new("MATERIAL PRESETS").size(10.5).color(TEXT_MUTED).strong());
        ui.add_space(4.0);
        let mats = [
            ("Studio Clay", PbrMaterial::studio_clay()),
            ("Brushed Gold", PbrMaterial::brushed_gold()),
            ("Anodized Cobalt", PbrMaterial::anodized_cobalt()),
            ("Subsurface Jade", PbrMaterial::subsurface_jade()),
            ("Matte Obsidian", PbrMaterial::matte_obsidian()),
            ("Emissive Accent", PbrMaterial::neon_emissive()),
        ];
        for (name, mat) in mats {
            if ui.add_sized(vec2(ui.available_width(), 23.0), styled_chip_button(name, false)).on_hover_text(format!("Apply {name} PBR shader to selected object")).clicked()
                && let Some(id) = self.scene.resolve_target_id(None)
                && let Some(obj) = self.scene.get_object_mut(id)
            {
                obj.material = mat;
                self.dirty = true;
            }
        }
    }

    fn draw_animation_shelf(&mut self, ui: &mut Ui) {
        ui.label(RichText::new("TURNTABLE & PLAYBACK").size(10.5).color(TEXT_MUTED).strong());
        ui.add_space(4.0);
        let play_lbl = if self.playing_animation { "Pause (Space)" } else { "Play (Space)" };
        if ui.add_sized(vec2(ui.available_width(), 26.0), styled_chip_button(play_lbl, self.playing_animation)).on_hover_text("Play or pause camera/object keyframe animation (Space)").clicked() {
            self.playing_animation = !self.playing_animation;
        }
        ui.add_space(4.0);
        if ui.add_sized(vec2(ui.available_width(), 26.0), styled_chip_button("Generate 360 Turntable", false)).on_hover_text("Create smooth 360-degree studio orbit camera keyframes").clicked() {
            self.turntable_cfg.distance = self.scene.camera.distance;
            self.turntable_cfg.elevation_rad = self.scene.camera.pitch;
            self.scene.animation.generate_turntable(&self.turntable_cfg, &self.scene.camera);
            self.playing_animation = true;
            self.dirty = true;
            self.status_notice = format!("Generated {}-frame 360 turntable", self.turntable_cfg.frame_count);
        }
    }

    fn draw_center_viewport(&mut self, ui: &mut Ui, rect: Rect) {
        if rect.width() < 16.0 || rect.height() < 16.0 {
            return;
        }
        let resp = ui.interact(rect, ui.id().with("s3d-viewport"), Sense::click_and_drag());
        self.handle_viewport_pointer(ui, rect, &resp);

        let target_w = (rect.width().round() as u32).clamp(64, 1280);
        let target_h = (rect.height().round() as u32).clamp(64, 720);
        if self.dirty || self.last_render_size != (target_w, target_h) {
            self.refresh_viewport_texture(ui.ctx(), target_w, target_h);
        }

        let painter = ui.painter_at(rect);
        if let Some(tex) = &self.viewport_tex {
            painter.image(tex.id(), rect, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)), Color32::WHITE);
        }
        if self.show_grid {
            draw_perspective_grid(&painter, rect, &self.scene.camera);
        }
        if self.show_gizmos {
            self.draw_viewport_gizmos(&painter, rect);
        }
        if self.active_tab == Studio3DTab::Sculpting
            && let Some(hover) = resp.hover_pos()
        {
            let ring_r = (self.scene.sculpt.radius * 75.0).clamp(10.0, 120.0);
            painter.circle_stroke(hover, ring_r, Stroke::new(1.25, ACCENT));
        }
    }

    fn handle_viewport_pointer(&mut self, ui: &Ui, rect: Rect, resp: &egui::Response) {
        let shift = ui.ctx().input(|i| i.modifiers.shift);
        let scroll_y = if resp.hovered() { ui.ctx().input(|i| i.smooth_scroll_delta.y) } else { 0.0 };
        if scroll_y.abs() > 0.1 {
            self.scene.camera.dolly(scroll_y * 0.025);
            self.dirty = true;
        }

        let mut active_drag = false;
        if resp.dragged_by(PointerButton::Secondary) || (resp.dragged_by(PointerButton::Primary) && shift) {
            let d = resp.drag_delta();
            self.scene.camera.pan(d.x, d.y);
            active_drag = true;
            self.dirty = true;
        } else if resp.dragged_by(PointerButton::Middle)
            || (resp.dragged_by(PointerButton::Primary) && self.active_tab != Studio3DTab::Sculpting)
        {
            let d = resp.drag_delta();
            self.scene.camera.orbit(-d.x * 0.008, d.y * 0.008);
            active_drag = true;
            self.dirty = true;
        } else if resp.dragged_by(PointerButton::Primary) && self.active_tab == Studio3DTab::Sculpting {
            if let Some(pos) = resp.interact_pointer_pos() {
                self.apply_viewport_sculpt_drag(rect, pos, resp.drag_delta());
                active_drag = true;
            }
        }

        if self.interacting && !active_drag {
            self.interacting = false;
            self.dirty = true; // Settle to crisp full resolution once drag ends.
        } else {
            self.interacting = active_drag;
        }
    }

    fn apply_viewport_sculpt_drag(&mut self, rect: Rect, pointer: Pos2, drag_delta: EguiVec2) {
        let Some(id) = self.scene.resolve_target_id(None) else { return };
        let u = ((pointer.x - rect.min.x) / rect.width().max(1.0)).clamp(0.0, 1.0);
        let v = ((pointer.y - rect.min.y) / rect.height().max(1.0)).clamp(0.0, 1.0);
        let ray = self.scene.camera.ray_from_uv(u, v, rect.width() / rect.height().max(1.0));

        self.ensure_sculpt_cache(id);
        let Some(obj) = self.scene.get_object(id) else { return };
        let local_ray = crate::math::Ray::new(ray.origin.sub(obj.transform.translation), ray.direction);
        let Some(hit) = raycast_mesh(&obj.mesh, local_ray) else { return };

        let (_, right, up) = self.scene.camera.basis();
        let world_delta = right.scale(drag_delta.x * 0.006).add(up.scale(-drag_delta.y * 0.006));
        let dab = SculptStrokeDab { center: hit.position, normal: hit.normal, delta: world_delta };

        let settings = self.scene.sculpt.clone();
        if let Some(obj) = self.scene.get_object_mut(id)
            && !obj.locked
        {
            let snap = apply_sculpt_dab(id, &mut obj.mesh, &mut self.cached_bvh, &self.cached_adj, &settings, &dab);
            if !snap.entries.is_empty() {
                self.history.push(snap);
            }
        }
        self.dirty = true;
    }

    fn ensure_sculpt_cache(&mut self, id: u64) {
        let Some(obj) = self.scene.get_object(id) else { return };
        let v_len = obj.mesh.vertices.len();
        if self.cached_sculpt_id == Some(id) && self.cached_sculpt_verts == v_len {
            return;
        }
        self.cached_bvh = SculptBvh::build(&obj.mesh);
        self.cached_adj = obj.mesh.build_adjacency();
        self.cached_sculpt_id = Some(id);
        self.cached_sculpt_verts = v_len;
    }

    fn refresh_viewport_texture(&mut self, ctx: &egui::Context, w: u32, h: u32) {
        let quality = if self.interacting {
            RenderQuality::interactive(self.scene.low_spec)
        } else {
            RenderQuality { stride: 1, low_spec: self.scene.low_spec, backface_culling: true }
        };
        let passes = self.scene.render_passes(w, h, quality);
        let rgba: Vec<u8> = match self.pass {
            ViewportPass::Beauty => passes.beauty_rgba.clone(),
            ViewportPass::Depth => passes.depth_preview_rgba(self.scene.camera.near, self.scene.camera.far),
            ViewportPass::Normals => passes.normal_preview_rgba(),
        };
        let img = ColorImage::from_rgba_unmultiplied([passes.width as usize, passes.height as usize], &rgba);
        match &mut self.viewport_tex {
            Some(tex) => tex.set(img, TextureOptions::LINEAR),
            None => self.viewport_tex = Some(ctx.load_texture("studio3d-viewport", img, TextureOptions::LINEAR)),
        }
        self.last_passes = Some(passes);
        self.last_render_size = (w, h);
        self.dirty = false;
    }

    fn draw_viewport_gizmos(&self, painter: &egui::Painter, rect: Rect) {
        // 1. Selected object 3-axis transform gizmo.
        if let Some(id) = self.scene.selected_id
            && let Some(obj) = self.scene.get_object(id)
        {
            let origin = obj.transform.translation;
            if let Some((o2, _)) = self.scene.camera.project_point(origin, rect.width(), rect.height()) {
                let p0 = pos2(rect.min.x + o2.x, rect.min.y + o2.y);
                let axes = [(Vec3::X, AXIS_X), (Vec3::Y, AXIS_Y), (Vec3::Z, AXIS_Z)];
                for (axis, col) in axes {
                    if let Some((e2, _)) = self.scene.camera.project_point(origin.add(axis.scale(0.8)), rect.width(), rect.height()) {
                        let p1 = pos2(rect.min.x + e2.x, rect.min.y + e2.y);
                        painter.line_segment([p0, p1], Stroke::new(1.8, col));
                        painter.circle_filled(p1, 3.0, col);
                    }
                }
            }
        }

        // 2. Top-right corner XYZ orientation compass gizmo.
        let compass = pos2(rect.max.x - 36.0, rect.min.y + 36.0);
        painter.circle_filled(compass, 24.0, Color32::from_rgba_unmultiplied(18, 20, 24, 190));
        painter.circle_stroke(compass, 24.0, Stroke::new(1.0, BORDER));
        let (_, right, up) = self.scene.camera.basis();
        for (axis, label, col) in [(Vec3::X, "X", AXIS_X), (Vec3::Y, "Y", AXIS_Y), (Vec3::Z, "Z", AXIS_Z)] {
            let sx = axis.dot(right) * 16.0;
            let sy = -axis.dot(up) * 16.0;
            let tip = pos2(compass.x + sx, compass.y + sy);
            painter.line_segment([compass, tip], Stroke::new(1.6, col));
            painter.text(tip, Align2::CENTER_CENTER, label, FontId::proportional(9.5), col);
        }
    }

    fn draw_right_inspector(&mut self, ui: &mut Ui, rect: Rect) {
        ui.painter().rect_filled(rect, CornerRadius::ZERO, BG_PANEL);
        ui.painter().line_segment([rect.min, pos2(rect.min.x, rect.max.y)], Stroke::new(1.0, BORDER));

        let inner = rect.shrink2(vec2(8.0, 8.0));
        let mut child = ui.new_child(UiBuilder::new().max_rect(inner).id_salt("s3d-right"));
        child.set_clip_rect(rect.intersect(ui.clip_rect()));

        ScrollArea::vertical().auto_shrink([false, false]).show(&mut child, |ui| match self.active_tab {
            Studio3DTab::Modeling => self.draw_transform_inspector(ui),
            Studio3DTab::Sculpting => self.draw_sculpt_inspector(ui),
            Studio3DTab::Lighting => self.draw_lighting_inspector(ui),
            Studio3DTab::Animation => self.draw_animation_inspector(ui),
        });
    }

    fn draw_transform_inspector(&mut self, ui: &mut Ui) {
        ui.label(RichText::new("OBJECT TRANSFORM").size(10.5).color(TEXT_MUTED).strong());
        ui.add_space(6.0);
        let Some(id) = self.scene.resolve_target_id(None) else {
            ui.label(RichText::new("No object selected").color(TEXT_MUTED));
            return;
        };
        let mut changed = false;
        if let Some(obj) = self.scene.get_object_mut(id) {
            ui.label(RichText::new(&obj.name).size(12.5).color(TEXT_PRIMARY).strong());
            ui.add_space(4.0);
            changed |= drag_vec3_row(ui, "Pos", &mut obj.transform.translation, 0.02);
            changed |= drag_vec3_row(ui, "Rot", &mut obj.transform.rotation_deg, 1.0);
            changed |= drag_vec3_row(ui, "Scale", &mut obj.transform.scale, 0.02);
        }
        ui.add_space(8.0);
        ui.checkbox(&mut self.show_grid, "Show 3D Floor Grid");
        ui.checkbox(&mut self.show_gizmos, "Show Axis Gizmos");
        if changed {
            self.dirty = true;
        }
    }

    fn draw_sculpt_inspector(&mut self, ui: &mut Ui) {
        ui.label(RichText::new("BRUSH PROPERTIES").size(10.5).color(TEXT_MUTED).strong());
        ui.add_space(6.0);
        ui.add(Slider::new(&mut self.scene.sculpt.radius, 0.05..=1.8).text("Radius"));
        ui.add(Slider::new(&mut self.scene.sculpt.strength, 0.02..=1.2).text("Strength"));
        ui.checkbox(&mut self.scene.sculpt.invert, "Invert Brush (Carve / Push)");
        ui.add_space(8.0);
        ui.label(RichText::new(self.scene.sculpt.brush.tooltip()).size(11.0).color(TEXT_MUTED));
    }

    fn draw_lighting_inspector(&mut self, ui: &mut Ui) {
        ui.label(RichText::new("PBR MATERIAL").size(10.5).color(TEXT_MUTED).strong());
        let mut changed = false;
        if let Some(id) = self.scene.resolve_target_id(None)
            && let Some(obj) = self.scene.get_object_mut(id)
        {
            changed |= ui.add(Slider::new(&mut obj.material.metallic, 0.0..=1.0).text("Metallic")).changed();
            changed |= ui.add(Slider::new(&mut obj.material.roughness, 0.05..=1.0).text("Roughness")).changed();
            changed |= ui.add(Slider::new(&mut obj.material.clearcoat, 0.0..=1.0).text("Clearcoat")).changed();
            changed |= ui.add(Slider::new(&mut obj.material.subsurface_strength, 0.0..=1.0).text("Subsurface")).changed();
            changed |= ui.add(Slider::new(&mut obj.material.emissive_strength, 0.0..=5.0).text("Emissive")).changed();
        }

        ui.add_space(10.0);
        ui.separator();
        ui.label(RichText::new("STUDIO ATMOSPHERE").size(10.5).color(TEXT_MUTED).strong());
        changed |= ui.add(Slider::new(&mut self.scene.lighting.exposure, 0.3..=2.5).text("Exposure")).changed();
        changed |= ui.add(Slider::new(&mut self.scene.lighting.ambient_strength, 0.0..=1.5).text("HDRI IBL")).changed();
        changed |= ui.checkbox(&mut self.scene.lighting.fog.enabled, "Volumetric Depth Fog").changed();
        if self.scene.lighting.fog.enabled {
            changed |= ui.add(Slider::new(&mut self.scene.lighting.fog.density, 0.0..=0.25).text("Fog Density")).changed();
        }
        changed |= ui.checkbox(&mut self.scene.lighting.dof.enabled, "Depth-of-Field Bokeh").changed();
        if self.scene.lighting.dof.enabled {
            changed |= ui.add(Slider::new(&mut self.scene.lighting.dof.focus_distance, 0.5..=16.0).text("Focus Dist")).changed();
            changed |= ui.add(Slider::new(&mut self.scene.lighting.dof.aperture, 0.0..=1.0).text("Aperture")).changed();
        }
        if changed {
            self.dirty = true;
        }
    }

    fn draw_animation_inspector(&mut self, ui: &mut Ui) {
        ui.label(RichText::new("CAMERA OPTICS").size(10.5).color(TEXT_MUTED).strong());
        let mut changed = false;
        let mut fl = self.scene.camera.focal_length_mm;
        if ui.add(Slider::new(&mut fl, 18.0..=135.0).suffix(" mm").text("Focal")).changed() {
            self.scene.camera.set_focal_length_mm(fl);
            changed = true;
        }
        ui.label(RichText::new(format!("Vertical FOV: {:.1}°", self.scene.camera.fov_y_deg())).size(11.0).color(TEXT_MUTED));

        ui.add_space(10.0);
        ui.separator();
        ui.label(RichText::new("TIMELINE").size(10.5).color(TEXT_MUTED).strong());
        let dur = self.scene.animation.duration_sec.max(0.25);
        changed |= ui
            .add(Slider::new(&mut self.scene.animation.current_time_sec, 0.0..=dur).suffix(" s").text("Time"))
            .changed();
        ui.add(Slider::new(&mut self.turntable_cfg.frame_count, 12..=120).text("Frames"));
        ui.add(Slider::new(&mut self.turntable_cfg.duration_sec, 1.0..=12.0).suffix(" s").text("Duration"));
        if changed {
            self.dirty = true;
        }
    }

    fn draw_status_bar(&self, ui: &mut Ui, rect: Rect) {
        ui.painter().rect_filled(rect, CornerRadius::ZERO, BG_PANEL);
        ui.painter().line_segment([rect.min, pos2(rect.max.x, rect.min.y)], Stroke::new(1.0, BORDER));

        let (ms, stride) = self
            .last_passes
            .as_ref()
            .map(|p| (p.render_ms, p.effective_stride))
            .unwrap_or((0.0, 1));
        let metrics = format!(
            "Tris: {}  |  Verts: {}  |  {}  |  {:.1} ms  |  Stride {}x  |  {:.0}mm",
            self.scene.total_triangles(),
            self.scene.total_vertices(),
            self.pass.label(),
            ms,
            stride,
            self.scene.camera.focal_length_mm
        );
        let inner = rect.shrink2(vec2(8.0, 4.0));
        let mut child = ui.new_child(UiBuilder::new().max_rect(inner).layout(Layout::left_to_right(Align::Center)));
        child.set_clip_rect(rect.intersect(ui.clip_rect()));
        child.add(egui::Label::new(RichText::new(&self.status_notice).size(11.0).color(TEXT_MUTED)).truncate());
        child.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.add(egui::Label::new(RichText::new(metrics).size(11.0).color(TEXT_PRIMARY)).truncate());
        });
    }

    fn trigger_undo(&mut self) {
        if let Some(id) = self.scene.resolve_target_id(None)
            && let Some(obj) = self.scene.get_object_mut(id)
            && self.history.undo(id, &mut obj.mesh)
        {
            self.cached_sculpt_id = None;
            self.dirty = true;
            self.status_notice = "Undid sculpt stroke".to_string();
        }
    }

    fn trigger_redo(&mut self) {
        if let Some(id) = self.scene.resolve_target_id(None)
            && let Some(obj) = self.scene.get_object_mut(id)
            && self.history.redo(id, &mut obj.mesh)
        {
            self.cached_sculpt_id = None;
            self.dirty = true;
            self.status_notice = "Redid sculpt stroke".to_string();
        }
    }
}

fn styled_chip_button(label: &str, active: bool) -> Button<'static> {
    Button::new(RichText::new(label.to_string()).size(11.5).color(if active { TEXT_PRIMARY } else { TEXT_MUTED }))
        .fill(if active { BG_ACTIVE } else { BG_ELEVATED })
        .stroke(Stroke::new(1.0, if active { ACCENT } else { BORDER }))
        .corner_radius(CornerRadius::same(4))
}

fn drag_vec3_row(ui: &mut Ui, label: &str, v: &mut Vec3, speed: f64) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).size(11.0).color(TEXT_MUTED));
        changed |= ui.add(DragValue::new(&mut v.x).speed(speed).prefix("X ")).changed();
        changed |= ui.add(DragValue::new(&mut v.y).speed(speed).prefix("Y ")).changed();
        changed |= ui.add(DragValue::new(&mut v.z).speed(speed).prefix("Z ")).changed();
    });
    changed
}

fn draw_perspective_grid(painter: &egui::Painter, rect: Rect, camera: &crate::animation::CameraRig) {
    let half = 5i32;
    let y = -1.08f32;
    let minor_stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(120, 130, 148, 34));

    for i in -half..=half {
        let f = i as f32;
        let sx = if i == 0 { Stroke::new(1.2, Color32::from_rgba_unmultiplied(217, 91, 91, 90)) } else { minor_stroke };
        let sz = if i == 0 { Stroke::new(1.2, Color32::from_rgba_unmultiplied(90, 144, 214, 90)) } else { minor_stroke };
        draw_world_line(painter, rect, camera, Vec3::new(-half as f32, y, f), Vec3::new(half as f32, y, f), sx);
        draw_world_line(painter, rect, camera, Vec3::new(f, y, -half as f32), Vec3::new(f, y, half as f32), sz);
    }
}

fn draw_world_line(
    painter: &egui::Painter,
    rect: Rect,
    camera: &crate::animation::CameraRig,
    a: Vec3,
    b: Vec3,
    stroke: Stroke,
) {
    let w = rect.width();
    let h = rect.height();
    if let (Some((pa, za)), Some((pb, zb))) = (camera.project_point(a, w, h), camera.project_point(b, w, h))
        && (0.0..=1.0).contains(&za)
        && (0.0..=1.0).contains(&zb)
    {
        painter.line_segment(
            [pos2(rect.min.x + pa.x, rect.min.y + pa.y), pos2(rect.min.x + pb.x, rect.min.y + pb.y)],
            stroke,
        );
    }
}
