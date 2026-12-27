//! Pro minimalist Dark Studio `egui` interface for CoCut Animate 2D.
//!
//! Designed for 1280x720+ laptop displays with zero clipped bars, clear tooltips & shortcuts,
//! interactive cel drawing with onion-skinning, draggable 2-Bone/FABRIK IK gizmos,
//! Exposure Sheet / Dope Sheet timeline, Auto Lip-Sync panel, and State Machine triggers.

use std::f32::consts::TAU;

use egui::{
    Align, Align2, Color32, CornerRadius, FontId, Key, Layout, Margin, Pos2, Rect, RichText,
    Sense, Stroke, StrokeKind, Ui, UiBuilder, pos2, vec2,
};

use crate::cel_timeline::{BrushStyle, FrameTag, StrokePoint};
use crate::lip_sync::{LipSyncConfig, Viseme, analyze_voiceover_pcm};
use crate::math::{Rgba8, Vec2 as AnimVec2};
use crate::project::Animate2DProject;
use crate::rig_ik::{IkSolverKind, SkinnedMesh, bind_mesh_to_skeleton, deform_skinned_mesh};
use crate::state_machine::apply_pose_to_skeleton;

// CoCut Dark Studio palette (matches `crates/ui-egui/src/panels/asset_shelf.rs`).
const BG_WELL: Color32 = Color32::from_rgb(0x14, 0x16, 0x1b);
const BG_PANEL: Color32 = Color32::from_rgb(0x1a, 0x1c, 0x21);
const BG_HEADER: Color32 = Color32::from_rgb(0x20, 0x23, 0x29);
const BG_CARD: Color32 = Color32::from_rgb(0x23, 0x26, 0x2e);
const BORDER: Color32 = Color32::from_rgb(0x32, 0x36, 0x40);
const INK: Color32 = Color32::from_rgb(0xe8, 0xeb, 0xf0);
const MUTED: Color32 = Color32::from_rgb(0x95, 0x9d, 0xab);
const ACCENT: Color32 = Color32::from_rgb(0x4c, 0x82, 0xc9);
const ACCENT_SOFT: Color32 = Color32::from_rgb(0x29, 0x3b, 0x54);
const ONION_PREV_COL: Color32 = Color32::from_rgb(0xe8, 0x44, 0x4a);
const ONION_NEXT_COL: Color32 = Color32::from_rgb(0x40, 0x92, 0xf2);
const GOLD_KEY: Color32 = Color32::from_rgb(0xd4, 0x9b, 0x4b);
const SAGE_OK: Color32 = Color32::from_rgb(0x58, 0x94, 0x7b);

/// Active interactive tool on the Animate 2D canvas.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Animate2DTool {
    #[default]
    Brush,
    Eraser,
    IkDrag,
    RigSelect,
}

impl Animate2DTool {
    const ALL: [Self; 4] = [Self::Brush, Self::Eraser, Self::IkDrag, Self::RigSelect];

    const fn label(self) -> &'static str {
        match self {
            Self::Brush => "Brush",
            Self::Eraser => "Eraser",
            Self::IkDrag => "IK Drag",
            Self::RigSelect => "Rig",
        }
    }

    const fn tooltip(self) -> &'static str {
        match self {
            Self::Brush => "Brush (B) — Draw pressure-interpolated cel ink strokes on the active frame",
            Self::Eraser => "Eraser (E) — Erase ink strokes on the active cel frame",
            Self::IkDrag => "IK Drag (K) — Drag end-effector handles to solve 2-Bone / FABRIK IK live",
            Self::RigSelect => "Rig Select (R) — Select bones to edit joint limits and spring follow-through",
        }
    }
}

/// Active right-hand inspector tab.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InspectorTab {
    #[default]
    CelOnion,
    RigWeights,
    LipSync,
    States,
}

impl InspectorTab {
    const ALL: [Self; 4] = [Self::CelOnion, Self::RigWeights, Self::LipSync, Self::States];

    const fn label(self) -> &'static str {
        match self {
            Self::CelOnion => "Cel",
            Self::RigWeights => "Rig",
            Self::LipSync => "Lip-Sync",
            Self::States => "States",
        }
    }

    const fn tooltip(self) -> &'static str {
        match self {
            Self::CelOnion => "Cel Brush, 1s/2s/3s Exposure Holds, Onion Skin & Light Table",
            Self::RigWeights => "2D Skeletal Rig, 2-Bone/FABRIK IK, Mesh Skinning & Spring Physics",
            Self::LipSync => "Auto Voiceover Lip-Sync Formant Analyzer & Preston Blair 9-Viseme Overrides",
            Self::States => "Interactive Animation State Machine Triggers & Cross-Fade Dope Sheet",
        }
    }
}

/// Host-level action emitted by the Animate 2D UI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Animate2DUiAction {
    None,
    ExportSequenceToHost { start_frame: u32, frame_count: u32, transparent_bg: bool },
}

/// Interactive UI view state paired with an [`Animate2DProject`].
#[derive(Clone, Debug)]
pub struct Animate2DUiState {
    pub tool: Animate2DTool,
    pub inspector_tab: InspectorTab,
    pub brush_width: f32,
    pub brush_style: BrushStyle,
    pub brush_color: Rgba8,
    pub active_layer_id: u64,
    pub selected_bone_id: Option<u32>,
    pub dragging_ik_chain: Option<u32>,
    pub show_bones: bool,
    pub show_weight_heatmap: bool,
    pub playing: bool,
    pub playback_accum_sec: f32,
    pub active_stroke: Vec<StrokePoint>,
    pub lip_sync_threshold_db: f32,
    pub lip_sync_coarticulation: u32,
    pub status_line: String,
}

impl Default for Animate2DUiState {
    fn default() -> Self {
        Self {
            tool: Animate2DTool::Brush,
            inspector_tab: InspectorTab::CelOnion,
            brush_width: 5.0,
            brush_style: BrushStyle::Ink,
            brush_color: Rgba8::WHITE,
            active_layer_id: 1,
            selected_bone_id: Some(3),
            dragging_ik_chain: None,
            show_bones: true,
            show_weight_heatmap: false,
            playing: false,
            playback_accum_sec: 0.0,
            active_stroke: Vec::new(),
            lip_sync_threshold_db: -42.0,
            lip_sync_coarticulation: 1,
            status_line: "Ready — Press B to ink, K to drag IK, O for onion skin, Space to play".into(),
        }
    }
}

/// Draw the full CoCut Animate 2D Dark Studio workspace inside `rect`.
pub fn show_animate2d_studio(
    ui: &mut Ui,
    rect: Rect,
    project: &mut Animate2DProject,
    state: &mut Animate2DUiState,
) -> Animate2DUiAction {
    if rect.width() < 120.0 || rect.height() < 120.0 {
        return Animate2DUiAction::None;
    }

    handle_shortcuts(ui, project, state);
    step_playback_if_playing(ui, project, state);

    ui.painter().rect_filled(rect, 0.0, BG_WELL);

    let toolbar_h = 36.0;
    let timeline_h = (rect.height() * 0.25).clamp(146.0, 196.0).min((rect.height() - 180.0).max(96.0));
    let inspector_w = (rect.width() * 0.24).clamp(248.0, 296.0).min((rect.width() - 260.0).max(160.0));

    let toolbar_rect = Rect::from_min_max(rect.min, pos2(rect.right(), rect.top() + toolbar_h));
    let timeline_rect = Rect::from_min_max(pos2(rect.left(), rect.bottom() - timeline_h), rect.max);
    let mid_top = toolbar_rect.bottom();
    let mid_bot = timeline_rect.top();
    let inspector_rect = Rect::from_min_max(pos2(rect.right() - inspector_w, mid_top), pos2(rect.right(), mid_bot));
    let canvas_rect = Rect::from_min_max(pos2(rect.left(), mid_top), pos2(inspector_rect.left(), mid_bot));

    let mut action = show_toolbar(ui, toolbar_rect, project, state);
    show_canvas(ui, canvas_rect, project, state);
    show_inspector(ui, inspector_rect, project, state);
    let tl_action = show_timeline(ui, timeline_rect, project, state);
    if tl_action != Animate2DUiAction::None {
        action = tl_action;
    }
    action
}

fn handle_shortcuts(ui: &Ui, project: &mut Animate2DProject, state: &mut Animate2DUiState) {
    if ui.ctx().egui_wants_keyboard_input() {
        return;
    }
    ui.input(|i| {
        if i.key_pressed(Key::B) {
            state.tool = Animate2DTool::Brush;
        }
        if i.key_pressed(Key::E) {
            state.tool = Animate2DTool::Eraser;
        }
        if i.key_pressed(Key::K) {
            state.tool = Animate2DTool::IkDrag;
        }
        if i.key_pressed(Key::R) {
            state.tool = Animate2DTool::RigSelect;
        }
        if i.key_pressed(Key::O) {
            project.timeline.onion_skin.enabled = !project.timeline.onion_skin.enabled;
        }
        if i.key_pressed(Key::Space) {
            state.playing = !state.playing;
        }
        if i.key_pressed(Key::Q) {
            project.timeline.light_table.rotate_by_deg(-15.0);
        }
        if i.key_pressed(Key::W) {
            project.timeline.light_table.rotate_by_deg(15.0);
        }
        if i.key_pressed(Key::Num0) {
            project.timeline.light_table.reset_rotation();
        }
        if i.key_pressed(Key::Comma) {
            project.timeline.current_frame = project.timeline.current_frame.saturating_sub(1);
        }
        if i.key_pressed(Key::Period) {
            let max_f = project.timeline.total_frames.saturating_sub(1);
            project.timeline.current_frame = (project.timeline.current_frame + 1).min(max_f);
        }
    });
}

fn step_playback_if_playing(ui: &Ui, project: &mut Animate2DProject, state: &mut Animate2DUiState) {
    if !state.playing {
        return;
    }
    let dt = ui.input(|i| i.stable_dt).clamp(0.0, 0.05);
    if dt <= 0.0 {
        return;
    }
    project.state_machine.advance(dt);
    let pose = project.state_machine.evaluate_pose();
    apply_pose_to_skeleton(&mut project.skeleton, &pose);
    project.skeleton.step_spring_physics(dt);

    let frame_dur = 1.0 / project.timeline.fps.max(1.0);
    state.playback_accum_sec += dt;
    while state.playback_accum_sec >= frame_dur {
        state.playback_accum_sec -= frame_dur;
        project.timeline.current_frame =
            (project.timeline.current_frame + 1) % project.timeline.total_frames.max(1);
    }
    ui.ctx().request_repaint();
}

fn show_toolbar(
    ui: &mut Ui,
    rect: Rect,
    project: &mut Animate2DProject,
    state: &mut Animate2DUiState,
) -> Animate2DUiAction {
    ui.painter().rect_filled(rect, 0.0, BG_HEADER);
    ui.painter().hline(rect.x_range(), rect.bottom(), Stroke::new(1.0, BORDER));

    let mut bar = ui.new_child(UiBuilder::new().max_rect(rect).id_salt("anim2d.toolbar"));
    bar.set_clip_rect(rect.intersect(ui.clip_rect()));
    let mut action = Animate2DUiAction::None;

    egui::Frame::new().inner_margin(Margin::symmetric(10, 5)).show(&mut bar, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Animate 2D").strong().color(INK).size(12.5));
            ui.separator();

            for tool in Animate2DTool::ALL {
                let active = state.tool == tool;
                if pill_button(ui, tool.label(), active, tool.tooltip()) {
                    state.tool = tool;
                }
            }

            ui.separator();
            let onion_on = project.timeline.onion_skin.enabled;
            if pill_button(ui, "Onion", onion_on, "Toggle Previous-Red / Next-Blue Onion Skin (O)") {
                project.timeline.onion_skin.enabled = !onion_on;
            }
            if pill_button(ui, "Bones", state.show_bones, "Toggle 2D Skeletal Rig & IK Gizmos") {
                state.show_bones = !state.show_bones;
            }
            if ui
                .small_button(format!("{:.0}°", project.timeline.light_table.rotation_deg))
                .on_hover_text("Reset Light-Table Rotation to 0° (Shortcuts: Q -15°, W +15°, 0 Reset)")
                .clicked()
            {
                project.timeline.light_table.reset_rotation();
            }

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if pill_button(
                    ui,
                    "Send to Edit / Motion",
                    false,
                    "Render RGBA8 frame sequence for direct drop into CoCut Edit or Motion",
                ) {
                    state.status_line = format!(
                        "Queued {} RGBA frames ({}x{}) for Edit/Motion",
                        project.timeline.total_frames,
                        project.timeline.width,
                        project.timeline.height
                    );
                    action = Animate2DUiAction::ExportSequenceToHost {
                        start_frame: 0,
                        frame_count: project.timeline.total_frames,
                        transparent_bg: project.transparent_export,
                    };
                }
                ui.add(egui::Label::new(RichText::new(&state.status_line).color(MUTED).size(10.5)).truncate());
            });
        });
    });
    action
}

fn show_canvas(
    ui: &mut Ui,
    rect: Rect,
    project: &mut Animate2DProject,
    state: &mut Animate2DUiState,
) {
    ui.painter().rect_filled(rect, 0.0, BG_WELL);
    let mut canvas_ui = ui.new_child(UiBuilder::new().max_rect(rect).id_salt("anim2d.canvas"));
    canvas_ui.set_clip_rect(rect);

    let pad = 18.0;
    let avail_w = (rect.width() - pad * 2.0).max(32.0);
    let avail_h = (rect.height() - pad * 2.0).max(32.0);
    let doc_w = project.timeline.width.max(1) as f32;
    let doc_h = project.timeline.height.max(1) as f32;
    let zoom = (avail_w / doc_w).min(avail_h / doc_h).clamp(0.05, 4.0);
    let stage_size = vec2(doc_w * zoom, doc_h * zoom);
    let stage_rect = Rect::from_center_size(rect.center(), stage_size);

    let response = canvas_ui.allocate_rect(rect, Sense::click_and_drag());
    let mapper = CanvasMapper { stage_rect, doc_w, doc_h, zoom };

    handle_canvas_interaction(&response, mapper, project, state);

    let painter = canvas_ui.painter_at(rect);
    let paper = project.timeline.light_table.paper_color;
    painter.rect_filled(
        stage_rect,
        CornerRadius::same(4),
        Color32::from_rgba_unmultiplied(paper.r, paper.g, paper.b, paper.a),
    );
    painter.rect_stroke(stage_rect, CornerRadius::same(4), Stroke::new(1.0, BORDER), StrokeKind::Inside);

    paint_skinned_meshes(&painter, mapper, project, state.show_weight_heatmap);
    paint_cel_and_onion_strokes(&painter, mapper, project, state);
    paint_mouth_preview(&painter, mapper, project);
    if state.show_bones {
        paint_skeleton_and_ik(&painter, mapper, project, state);
    }
}

#[derive(Clone, Copy)]
struct CanvasMapper {
    stage_rect: Rect,
    doc_w: f32,
    doc_h: f32,
    zoom: f32,
}

impl CanvasMapper {
    fn canvas_to_screen(self, pt: AnimVec2, project: &Animate2DProject) -> Pos2 {
        let view = project.timeline.light_table.canvas_to_view(pt, self.doc_w, self.doc_h);
        pos2(self.stage_rect.left() + view.x * self.zoom, self.stage_rect.top() + view.y * self.zoom)
    }

    fn screen_to_canvas(self, pt: Pos2, project: &Animate2DProject) -> AnimVec2 {
        let vx = (pt.x - self.stage_rect.left()) / self.zoom.max(1e-4);
        let vy = (pt.y - self.stage_rect.top()) / self.zoom.max(1e-4);
        project.timeline.light_table.view_to_canvas(AnimVec2::new(vx, vy), self.doc_w, self.doc_h)
    }
}

fn handle_canvas_interaction(
    response: &egui::Response,
    mapper: CanvasMapper,
    project: &mut Animate2DProject,
    state: &mut Animate2DUiState,
) {
    match state.tool {
        Animate2DTool::Brush | Animate2DTool::Eraser => {
            if let Some(pos) = response.interact_pointer_pos() {
                if response.drag_started() || response.dragged() {
                    let c = mapper.screen_to_canvas(pos, project);
                    state.active_stroke.push(StrokePoint::new(c.x, c.y, 0.85));
                }
            }
            if response.drag_stopped() && !state.active_stroke.is_empty() {
                let pts = std::mem::take(&mut state.active_stroke);
                let style = if state.tool == Animate2DTool::Eraser { BrushStyle::Eraser } else { state.brush_style };
                let frame = project.timeline.current_frame;
                if project.timeline.add_stroke(state.active_layer_id, frame, pts, state.brush_color, state.brush_width, style).is_ok() {
                    project.bump_revision();
                    state.status_line = format!("Added cel stroke on frame {}", frame + 1);
                }
            }
        }
        Animate2DTool::IkDrag => handle_ik_drag(response, mapper, project, state),
        Animate2DTool::RigSelect => {
            if response.clicked() {
                if let Some(pos) = response.interact_pointer_pos() {
                    let c = mapper.screen_to_canvas(pos, project);
                    state.selected_bone_id = pick_nearest_bone(&project.skeleton, c, 28.0);
                }
            }
        }
    }
}

fn handle_ik_drag(
    response: &egui::Response,
    mapper: CanvasMapper,
    project: &mut Animate2DProject,
    state: &mut Animate2DUiState,
) {
    let Some(pos) = response.interact_pointer_pos() else {
        if response.drag_stopped() {
            state.dragging_ik_chain = None;
        }
        return;
    };
    let canvas_pt = mapper.screen_to_canvas(pos, project);
    if response.drag_started() {
        let mut best_id = None;
        let mut best_dist = 36.0 / mapper.zoom.max(0.2);
        for chain in &project.skeleton.ik_chains {
            let d = chain.target.distance(canvas_pt);
            if d < best_dist {
                best_dist = d;
                best_id = Some(chain.id);
            }
        }
        state.dragging_ik_chain = best_id;
    }
    if response.dragged() {
        if let Some(cid) = state.dragging_ik_chain {
            if let Some(chain) = project.skeleton.ik_chains.iter_mut().find(|c| c.id == cid) {
                chain.target = canvas_pt;
            }
            if let Ok(res) = project.skeleton.solve_ik_chain(cid) {
                project.skeleton.step_spring_physics(1.0 / 60.0);
                project.bump_revision();
                state.status_line = format!("IK Chain #{cid}: err {:.2}px ({} iters)", res.final_error, res.iterations);
            }
        }
    }
    if response.drag_stopped() {
        state.dragging_ik_chain = None;
    }
}

fn pick_nearest_bone(skeleton: &crate::rig_ik::Skeleton, pt: AnimVec2, max_dist: f32) -> Option<u32> {
    let world = skeleton.compute_world_transforms();
    let mut best_id = None;
    let mut best_d = max_dist;
    for tr in &world {
        let mid = tr.head.lerp(tr.tail, 0.5);
        let d = mid.distance(pt);
        if d < best_d {
            best_d = d;
            best_id = Some(tr.bone_id);
        }
    }
    best_id
}

fn paint_skinned_meshes(
    painter: &egui::Painter,
    mapper: CanvasMapper,
    project: &Animate2DProject,
    show_heatmap: bool,
) {
    let mut deformed = Vec::new();
    for mesh in &project.meshes {
        deform_skinned_mesh(mesh, &project.skeleton, &mut deformed);
        let base_col = Color32::from_rgba_unmultiplied(
            mesh.fill_color.r,
            mesh.fill_color.g,
            mesh.fill_color.b,
            if show_heatmap { 170 } else { 110 },
        );
        for &[i0, i1, i2] in &mesh.indices {
            let (Some(&p0), Some(&p1), Some(&p2)) =
                (deformed.get(i0 as usize), deformed.get(i1 as usize), deformed.get(i2 as usize))
            else {
                continue;
            };
            let s0 = mapper.canvas_to_screen(p0, project);
            let s1 = mapper.canvas_to_screen(p1, project);
            let s2 = mapper.canvas_to_screen(p2, project);
            let edge_col = if show_heatmap {
                let w = mesh.skin_weights.get(i0 as usize).map_or(0.0, |sw| sw.influences[0].weight).clamp(0.0, 1.0);
                Color32::from_rgb((80.0 + 165.0 * w) as u8, (190.0 * (1.0 - w * 0.5)) as u8, 120)
            } else {
                base_col
            };
            let stroke = Stroke::new(1.0, edge_col);
            painter.line_segment([s0, s1], stroke);
            painter.line_segment([s1, s2], stroke);
            painter.line_segment([s2, s0], stroke);
        }
    }
}

fn paint_cel_and_onion_strokes(
    painter: &egui::Painter,
    mapper: CanvasMapper,
    project: &Animate2DProject,
    state: &Animate2DUiState,
) {
    let cur = project.timeline.current_frame;
    let cfg = project.timeline.onion_skin.sanitized();

    for layer in &project.timeline.layers {
        if !layer.visible {
            continue;
        }
        let cur_anchor = layer.exposed_cel_at(cur).map(|c| c.frame_index);
        if cfg.enabled {
            paint_onion_ghost_pass(painter, mapper, project, layer, cur_anchor, &cfg);
        }
        if let Some(cel) = layer.exposed_cel_at(cur) {
            paint_cel_strokes(painter, mapper, project, &cel.strokes, None);
        }
    }

    if state.active_stroke.len() >= 2 {
        let col = Color32::from_rgba_unmultiplied(
            state.brush_color.r,
            state.brush_color.g,
            state.brush_color.b,
            state.brush_color.a,
        );
        for pair in state.active_stroke.windows(2) {
            let a = mapper.canvas_to_screen(pair[0].pos, project);
            let b = mapper.canvas_to_screen(pair[1].pos, project);
            let w = (state.brush_width * pair[0].pressure * mapper.zoom).max(1.0);
            painter.line_segment([a, b], Stroke::new(w, col));
        }
    }
}

fn paint_onion_ghost_pass(
    painter: &egui::Painter,
    mapper: CanvasMapper,
    project: &Animate2DProject,
    layer: &crate::cel_timeline::CelLayer,
    cur_anchor: Option<u32>,
    cfg: &crate::cel_timeline::OnionSkinConfig,
) {
    let cur = project.timeline.current_frame;
    for step in (1..=cfg.prev_frames).rev() {
        let Some(pf) = cur.checked_sub(step) else { continue };
        let Some(cel) = layer.exposed_cel_at(pf) else { continue };
        if Some(cel.frame_index) == cur_anchor || (cfg.keys_only && cel.tag != FrameTag::Key) {
            continue;
        }
        let alpha = (cfg.ghost_opacity(step) * 255.0) as u8;
        let col = Color32::from_rgba_unmultiplied(
            ONION_PREV_COL.r(),
            ONION_PREV_COL.g(),
            ONION_PREV_COL.b(),
            alpha,
        );
        paint_cel_strokes(painter, mapper, project, &cel.strokes, Some(col));
    }
    for step in (1..=cfg.next_frames).rev() {
        let nf = cur.saturating_add(step);
        if nf >= project.timeline.total_frames {
            continue;
        }
        let Some(cel) = layer.exposed_cel_at(nf) else { continue };
        if Some(cel.frame_index) == cur_anchor || (cfg.keys_only && cel.tag != FrameTag::Key) {
            continue;
        }
        let alpha = (cfg.ghost_opacity(step) * 255.0) as u8;
        let col = Color32::from_rgba_unmultiplied(
            ONION_NEXT_COL.r(),
            ONION_NEXT_COL.g(),
            ONION_NEXT_COL.b(),
            alpha,
        );
        paint_cel_strokes(painter, mapper, project, &cel.strokes, Some(col));
    }
}

fn paint_cel_strokes(
    painter: &egui::Painter,
    mapper: CanvasMapper,
    project: &Animate2DProject,
    strokes: &[crate::cel_timeline::CelStroke],
    override_col: Option<Color32>,
) {
    for stroke in strokes {
        if stroke.style == BrushStyle::Eraser {
            continue;
        }
        let col = override_col.unwrap_or_else(|| {
            Color32::from_rgba_unmultiplied(stroke.color.r, stroke.color.g, stroke.color.b, stroke.color.a)
        });
        let pts = stroke.sample_interpolated(5.0);
        for pair in pts.windows(2) {
            let a = mapper.canvas_to_screen(pair[0].pos, project);
            let b = mapper.canvas_to_screen(pair[1].pos, project);
            let w = (stroke.base_width * 0.5 * (pair[0].pressure + pair[1].pressure) * mapper.zoom).max(1.0);
            painter.line_segment([a, b], Stroke::new(w, col));
        }
    }
}

fn paint_mouth_preview(painter: &egui::Painter, mapper: CanvasMapper, project: &Animate2DProject) {
    let Some(head_id) = project.mouth_bone_id else { return };
    let world = project.skeleton.compute_world_transforms();
    let Some(head) = world.iter().find(|t| t.bone_id == head_id) else { return };
    let anchor = mapper.canvas_to_screen(head.head.lerp(head.tail, 0.42), project);
    let viseme = project.active_viseme_at(project.timeline.current_frame);
    let (ws, hs) = viseme.mouth_proportions();
    let rx = (head.length * 0.24 * ws * mapper.zoom).clamp(4.0, 48.0);
    let ry = (head.length * 0.24 * hs * mapper.zoom).clamp(2.0, 36.0);
    let mouth_rect = Rect::from_center_size(anchor, vec2(rx * 2.0, ry * 2.0));
    painter.rect_filled(mouth_rect, CornerRadius::same(ry.round().max(2.0) as u8), Color32::from_rgb(0x3a, 0x1c, 0x24));
    painter.rect_stroke(
        mouth_rect,
        CornerRadius::same(ry.round().max(2.0) as u8),
        Stroke::new(1.5, Color32::from_rgb(0xe0, 0x62, 0x70)),
        StrokeKind::Outside,
    );
}

fn paint_skeleton_and_ik(
    painter: &egui::Painter,
    mapper: CanvasMapper,
    project: &Animate2DProject,
    state: &Animate2DUiState,
) {
    let world = project.skeleton.compute_world_transforms();
    for (idx, tr) in world.iter().enumerate() {
        let a = mapper.canvas_to_screen(tr.head, project);
        let b = mapper.canvas_to_screen(tr.tail, project);
        let selected = state.selected_bone_id == Some(tr.bone_id);
        let is_spring = project.skeleton.bones.get(idx).is_some_and(|b| b.spring.is_some());
        let col = if selected {
            GOLD_KEY
        } else if is_spring {
            SAGE_OK
        } else {
            Color32::from_rgb(0xc4, 0xcf, 0xdf)
        };
        painter.line_segment([a, b], Stroke::new(if selected { 3.0 } else { 2.0 }, col));
        painter.circle_filled(a, 4.0, BG_PANEL);
        painter.circle_stroke(a, 4.0, Stroke::new(1.5, col));
        painter.circle_filled(b, 2.5, col);
    }

    for chain in &project.skeleton.ik_chains {
        let p = mapper.canvas_to_screen(chain.target, project);
        let active = state.dragging_ik_chain == Some(chain.id);
        let col = if active { GOLD_KEY } else { ACCENT };
        painter.circle_stroke(p, 8.0, Stroke::new(1.8, col));
        painter.line_segment([pos2(p.x - 10.0, p.y), pos2(p.x + 10.0, p.y)], Stroke::new(1.2, col));
        painter.line_segment([pos2(p.x, p.y - 10.0), pos2(p.x, p.y + 10.0)], Stroke::new(1.2, col));
    }
}

fn show_inspector(
    ui: &mut Ui,
    rect: Rect,
    project: &mut Animate2DProject,
    state: &mut Animate2DUiState,
) {
    ui.painter().rect_filled(rect, 0.0, BG_PANEL);
    ui.painter().vline(rect.left(), rect.y_range(), Stroke::new(1.0, BORDER));

    let mut panel = ui.new_child(UiBuilder::new().max_rect(rect).id_salt("anim2d.inspector"));
    egui::Frame::new().fill(BG_HEADER).inner_margin(Margin::symmetric(8, 6)).show(&mut panel, |ui| {
        ui.set_width((rect.width() - 16.0).max(100.0));
        ui.horizontal(|ui| {
            for tab in InspectorTab::ALL {
                if pill_button(ui, tab.label(), state.inspector_tab == tab, tab.tooltip()) {
                    state.inspector_tab = tab;
                }
            }
        });
    });

    let body_rect = panel.available_rect_before_wrap().shrink2(vec2(10.0, 8.0));
    let mut body = panel.new_child(UiBuilder::new().max_rect(body_rect));
    egui::ScrollArea::vertical().auto_shrink([false, false]).show(&mut body, |ui| match state.inspector_tab {
        InspectorTab::CelOnion => show_cel_inspector(ui, project, state),
        InspectorTab::RigWeights => show_rig_inspector(ui, project, state),
        InspectorTab::LipSync => show_lip_sync_inspector(ui, project, state),
        InspectorTab::States => show_state_machine_inspector(ui, project, state),
    });
}

fn show_cel_inspector(ui: &mut Ui, project: &mut Animate2DProject, state: &mut Animate2DUiState) {
    ui.label(RichText::new("Cel Brush & Exposure").strong().color(INK).size(11.5));
    ui.add(egui::Slider::new(&mut state.brush_width, 1.0..=32.0).text("Width"));

    ui.horizontal(|ui| {
        ui.label(RichText::new("Hold:").color(MUTED).size(11.0));
        let frame = project.timeline.current_frame;
        for (lbl, hold) in [("1s", 1u32), ("2s", 2u32), ("3s", 3u32)] {
            if ui.small_button(lbl).on_hover_text("Set cel exposure hold on current frame").clicked() {
                let _ = project.timeline.set_frame_exposure(state.active_layer_id, frame, FrameTag::Key, hold);
                project.bump_revision();
            }
        }
    });

    ui.horizontal(|ui| {
        ui.label(RichText::new("Tag:").color(MUTED).size(11.0));
        let frame = project.timeline.current_frame;
        for tag in [FrameTag::Key, FrameTag::Breakdown, FrameTag::Inbetween] {
            if ui.small_button(tag.label()).clicked() {
                let _ = project.timeline.set_frame_exposure(state.active_layer_id, frame, tag, 2);
                project.bump_revision();
            }
        }
    });

    ui.separator();
    ui.label(RichText::new("Onion Skinning").strong().color(INK).size(11.5));
    let os = &mut project.timeline.onion_skin;
    ui.checkbox(&mut os.enabled, "Enable Prev-Red / Next-Blue");
    ui.checkbox(&mut os.keys_only, "Keyframes Only");
    ui.add(egui::Slider::new(&mut os.prev_frames, 0..=6).text("Prev Frames"));
    ui.add(egui::Slider::new(&mut os.next_frames, 0..=6).text("Next Frames"));
    ui.add(egui::Slider::new(&mut os.base_opacity, 0.05..=0.95).text("Opacity"));

    ui.separator();
    ui.label(RichText::new("Light Table").strong().color(INK).size(11.5));
    ui.add(egui::Slider::new(&mut project.timeline.light_table.rotation_deg, -180.0..=180.0).text("Angle°"));
    ui.horizontal(|ui| {
        ui.checkbox(&mut project.timeline.light_table.flip_x, "Flip X");
        ui.checkbox(&mut project.timeline.light_table.flip_y, "Flip Y");
    });
    ui.checkbox(&mut project.transparent_export, "Transparent Alpha Export");
}

fn show_rig_inspector(ui: &mut Ui, project: &mut Animate2DProject, state: &mut Animate2DUiState) {
    ui.label(RichText::new("2D Skeletal Rig & Mesh Skinning").strong().color(INK).size(11.5));
    ui.horizontal(|ui| {
        if ui.button("Bind Cutout Mesh").on_hover_text("Automatically bind character mesh vertices by bone distance").clicked() {
            let cx = (project.timeline.width as f32) * 0.5;
            let cy = (project.timeline.height as f32) * 0.5;
            let mut mesh = SkinnedMesh::from_grid(
                format!("Cutout {}", project.meshes.len() + 1),
                AnimVec2::new(cx - 50.0, cy - 120.0),
                AnimVec2::new(100.0, 200.0),
                6,
                10,
                Rgba8::new(84, 138, 206, 220),
            );
            bind_mesh_to_skeleton(&mut mesh, &project.skeleton, 2.0);
            project.meshes.push(mesh);
            project.bump_revision();
            state.status_line = format!("Bound mesh ({} meshes total)", project.meshes.len());
        }
        if ui.button("Reset Pose").clicked() {
            project.skeleton.reset_to_rest_pose();
            project.bump_revision();
        }
    });
    ui.checkbox(&mut state.show_weight_heatmap, "Show Skin Weight Heatmap");

    ui.separator();
    ui.label(RichText::new("IK Chains").strong().color(INK).size(11.0));
    for chain in &mut project.skeleton.ik_chains {
        ui.horizontal(|ui| {
            ui.label(RichText::new(&chain.name).color(INK).size(11.0));
            let is_fabrik = chain.solver == IkSolverKind::Fabrik;
            if ui.small_button(if is_fabrik { "FABRIK" } else { "2-Bone" }).clicked() {
                chain.solver = if is_fabrik { IkSolverKind::TwoBoneAnalytic } else { IkSolverKind::Fabrik };
            }
            ui.checkbox(&mut chain.pole_flip, "Flip");
        });
    }

    ui.separator();
    ui.label(RichText::new("Bones & Spring Physics").strong().color(INK).size(11.0));
    for bone in &mut project.skeleton.bones {
        let selected = state.selected_bone_id == Some(bone.id);
        let tag = if bone.spring.is_some() { " [Spring]" } else { "" };
        if ui.selectable_label(selected, format!("{}{tag}", bone.name)).clicked() {
            state.selected_bone_id = Some(bone.id);
        }
        if selected {
            if let Some(spring) = &mut bone.spring {
                ui.checkbox(&mut spring.enabled, "Spring Follow-Through");
                ui.add(egui::Slider::new(&mut spring.stiffness, 10.0..=300.0).text("Stiff"));
                ui.add(egui::Slider::new(&mut spring.damping, 1.0..=40.0).text("Damp"));
            }
        }
    }
}

fn show_lip_sync_inspector(ui: &mut Ui, project: &mut Animate2DProject, state: &mut Animate2DUiState) {
    ui.label(RichText::new("Auto Voiceover Lip-Sync").strong().color(INK).size(11.5));
    ui.label(RichText::new("Preston Blair 9-Viseme Formant Analyzer").color(MUTED).size(10.5));
    ui.add(egui::Slider::new(&mut state.lip_sync_threshold_db, -60.0..=-18.0).text("Silence dB"));
    ui.add(egui::Slider::new(&mut state.lip_sync_coarticulation, 0..=3).text("Smooth"));

    if ui
        .button("Analyze Demo Voiceover")
        .on_hover_text("Run pure-Rust formant analysis on a synthesized sample phrase")
        .clicked()
    {
        let samples = synth_demo_phrase_pcm(48_000);
        let cfg = LipSyncConfig {
            sample_rate: 48_000,
            channels: 1,
            fps: project.timeline.fps,
            silence_threshold_db: state.lip_sync_threshold_db,
            coarticulation_frames: state.lip_sync_coarticulation,
            min_hold_frames: 2,
        };
        project.lip_sync = analyze_voiceover_pcm(&samples, &cfg);
        project.bump_revision();
        state.status_line = format!("Auto Lip-Sync generated {} viseme keyframes", project.lip_sync.keyframes.len());
    }

    ui.separator();
    let frame = project.timeline.current_frame;
    let active = project.active_viseme_at(frame);
    ui.label(RichText::new(format!("Frame {} Mouth: {} ({})", frame + 1, active.code(), active.phoneme_hint())).color(INK).size(11.0));

    egui::Grid::new("anim2d.viseme_grid").num_columns(3).spacing(vec2(4.0, 4.0)).show(ui, |ui| {
        for (i, viseme) in Viseme::ALL.iter().enumerate() {
            let is_cur = active == *viseme;
            if pill_button(ui, viseme.code(), is_cur, viseme.phoneme_hint()) {
                project.lip_sync.set_manual_keyframe(frame, *viseme);
                project.bump_revision();
            }
            if (i + 1) % 3 == 0 {
                ui.end_row();
            }
        }
    });
}

fn show_state_machine_inspector(ui: &mut Ui, project: &mut Animate2DProject, state: &mut Animate2DUiState) {
    ui.label(RichText::new("Interactive State Machine").strong().color(INK).size(11.5));
    ui.label(
        RichText::new(format!(
            "Active: {} (Blend {:.0}%)",
            project.state_machine.active_state,
            project.state_machine.blend_progress() * 100.0
        ))
        .color(MUTED)
        .size(10.5),
    );

    let names = project.state_machine.state_names();
    ui.horizontal_wrapped(|ui| {
        for name in &names {
            let active = project.state_machine.active_state == *name;
            if pill_button(ui, name, active, "Trigger smooth cross-fade into this animation state") {
                project.state_machine.fire_trigger(name);
                project.state_machine.advance(0.05);
                let pose = project.state_machine.evaluate_pose();
                apply_pose_to_skeleton(&mut project.skeleton, &pose);
                project.skeleton.step_spring_physics(0.05);
                project.bump_revision();
                state.status_line = format!("Triggered state `{name}`");
            }
        }
    });

    ui.separator();
    ui.label(RichText::new("Dope Sheet Tracks").strong().color(INK).size(11.0));
    for row in project.dope_sheet_rows() {
        ui.label(
            RichText::new(format!("{} [{}] — {} keys", row.track_name, row.kind, row.key_frames.len()))
                .color(MUTED)
                .size(10.5),
        );
    }
}

fn show_timeline(
    ui: &mut Ui,
    rect: Rect,
    project: &mut Animate2DProject,
    state: &mut Animate2DUiState,
) -> Animate2DUiAction {
    ui.painter().rect_filled(rect, 0.0, BG_PANEL);
    ui.painter().hline(rect.x_range(), rect.top(), Stroke::new(1.0, BORDER));

    let mut tl = ui.new_child(UiBuilder::new().max_rect(rect).id_salt("anim2d.timeline"));
    egui::Frame::new().fill(BG_HEADER).inner_margin(Margin::symmetric(10, 5)).show(&mut tl, |ui| {
        ui.set_width((rect.width() - 20.0).max(120.0));
        ui.horizontal(|ui| {
            let play_lbl = if state.playing { "Pause" } else { "Play" };
            if pill_button(ui, play_lbl, state.playing, "Play / Pause Animation (Space)") {
                state.playing = !state.playing;
            }
            if ui.small_button("<").on_hover_text("Previous Frame (,)").clicked() {
                project.timeline.current_frame = project.timeline.current_frame.saturating_sub(1);
            }
            if ui.small_button(">").on_hover_text("Next Frame (.)").clicked() {
                let max_f = project.timeline.total_frames.saturating_sub(1);
                project.timeline.current_frame = (project.timeline.current_frame + 1).min(max_f);
            }
            ui.label(
                RichText::new(format!(
                    "Frame {} / {}  •  {:.0} fps  •  Mouth: {}",
                    project.timeline.current_frame + 1,
                    project.timeline.total_frames,
                    project.timeline.fps,
                    project.active_viseme_at(project.timeline.current_frame).code(),
                ))
                .color(INK)
                .size(11.0),
            );
        });
    });

    let sheet_rect = tl.available_rect_before_wrap().shrink2(vec2(8.0, 4.0));
    let mut sheet = tl.new_child(UiBuilder::new().max_rect(sheet_rect));
    egui::ScrollArea::both().auto_shrink([false, false]).show(&mut sheet, |ui| {
        paint_exposure_sheet(ui, project, state);
    });
    Animate2DUiAction::None
}

fn paint_exposure_sheet(ui: &mut Ui, project: &mut Animate2DProject, state: &mut Animate2DUiState) {
    let cell_w = 24.0;
    let label_w = 110.0;
    let total = project.timeline.total_frames.min(120);
    let row_h = 22.0;
    let rows = project.timeline.layers.len() + 2; // ruler + cel layers + lip-sync
    let total_w = label_w + (total as f32) * cell_w;
    let total_h = (rows as f32) * row_h;

    let (rect, response) = ui.allocate_exact_size(vec2(total_w, total_h), Sense::click_and_drag());
    if response.clicked() || response.dragged() {
        if let Some(pos) = response.interact_pointer_pos() {
            if pos.x >= rect.left() + label_w {
                let f = ((pos.x - rect.left() - label_w) / cell_w).floor().max(0.0) as u32;
                project.timeline.current_frame = f.min(project.timeline.total_frames.saturating_sub(1));
            }
        }
    }

    let p = ui.painter();
    p.rect_filled(rect, CornerRadius::same(4), BG_CARD);

    // Frame ruler row
    p.text(pos2(rect.left() + 8.0, rect.top() + row_h * 0.5), Align2::LEFT_CENTER, "X-Sheet", FontId::proportional(10.5), MUTED);
    for f in 0..total {
        let cx = rect.left() + label_w + (f as f32) * cell_w;
        let is_cur = f == project.timeline.current_frame;
        if is_cur {
            p.rect_filled(Rect::from_min_size(pos2(cx, rect.top()), vec2(cell_w, total_h)), 0.0, ACCENT_SOFT);
        }
        if f % 4 == 0 || is_cur {
            p.text(
                pos2(cx + cell_w * 0.5, rect.top() + row_h * 0.5),
                Align2::CENTER_CENTER,
                format!("{}", f + 1),
                FontId::monospace(9.5),
                if is_cur { INK } else { MUTED },
            );
        }
    }

    // Cel layers & Lip-Sync rows
    paint_cel_layer_rows(p, rect, project, state.active_layer_id, total);
    paint_lip_sync_row(p, rect, project, total);
}

fn paint_cel_layer_rows(
    p: &egui::Painter,
    rect: Rect,
    project: &Animate2DProject,
    active_layer_id: u64,
    total: u32,
) {
    let cell_w = 24.0;
    let label_w = 110.0;
    let row_h = 22.0;
    for (li, layer) in project.timeline.layers.iter().enumerate() {
        let y = rect.top() + ((li + 1) as f32) * row_h;
        p.hline(rect.x_range(), y, Stroke::new(1.0, BORDER));
        let lbl_col = if layer.id == active_layer_id { INK } else { MUTED };
        let lbl_clip = Rect::from_min_size(pos2(rect.left() + 6.0, y), vec2(label_w - 12.0, row_h));
        p.with_clip_rect(lbl_clip.intersect(p.clip_rect())).text(
            pos2(rect.left() + 8.0, y + row_h * 0.5),
            Align2::LEFT_CENTER,
            &layer.name,
            FontId::proportional(10.5),
            lbl_col,
        );
        for cel in &layer.frames {
            if cel.frame_index >= total {
                continue;
            }
            let x = rect.left() + label_w + (cel.frame_index as f32) * cell_w + 1.0;
            let span = (cel.hold.min(total - cel.frame_index) as f32) * cell_w - 2.0;
            let cell_r = Rect::from_min_size(pos2(x, y + 3.0), vec2(span.max(10.0), row_h - 6.0));
            let badge_col = match cel.tag {
                FrameTag::Key => GOLD_KEY,
                FrameTag::Breakdown => ACCENT,
                FrameTag::Inbetween => SAGE_OK,
            };
            p.rect_filled(cell_r, CornerRadius::same(3), badge_col);
            p.text(cell_r.center(), Align2::CENTER_CENTER, cel.tag.short_code(), FontId::monospace(9.5), BG_WELL);
        }
    }
}

fn paint_lip_sync_row(p: &egui::Painter, rect: Rect, project: &Animate2DProject, total: u32) {
    let cell_w = 24.0;
    let label_w = 110.0;
    let row_h = 22.0;
    let ly = rect.top() + ((project.timeline.layers.len() + 1) as f32) * row_h;
    p.hline(rect.x_range(), ly, Stroke::new(1.0, BORDER));
    p.text(pos2(rect.left() + 8.0, ly + row_h * 0.5), Align2::LEFT_CENTER, "Lip-Sync", FontId::proportional(10.5), MUTED);
    for kf in &project.lip_sync.keyframes {
        if kf.frame >= total {
            continue;
        }
        let x = rect.left() + label_w + (kf.frame as f32) * cell_w + 1.0;
        let pill = Rect::from_min_size(pos2(x, ly + 3.0), vec2(cell_w - 2.0, row_h - 6.0));
        let bg = if kf.viseme == Viseme::Rest { BORDER } else { ACCENT };
        p.rect_filled(pill, CornerRadius::same(3), bg);
        p.text(pill.center(), Align2::CENTER_CENTER, kf.viseme.code(), FontId::monospace(8.5), INK);
    }
}

fn pill_button(ui: &mut Ui, label: &str, active: bool, tooltip: &str) -> bool {
    let fill = if active { ACCENT } else { BG_CARD };
    let border = if active { ACCENT } else { BORDER };
    let galley = ui.painter().layout_no_wrap(label.to_owned(), FontId::proportional(11.0), INK);
    let (rect, mut resp) = ui.allocate_exact_size(vec2(galley.size().x + 14.0, 22.0), Sense::click());
    ui.painter().rect_filled(rect, CornerRadius::same(5), fill);
    ui.painter().rect_stroke(rect, CornerRadius::same(5), Stroke::new(1.0, border), StrokeKind::Inside);
    ui.painter().galley(
        pos2(rect.center().x - galley.size().x * 0.5, rect.center().y - galley.size().y * 0.5),
        galley,
        INK,
    );
    if !tooltip.is_empty() {
        resp = resp.on_hover_text(tooltip);
    }
    resp.clicked()
}

/// Generate a 2.5-second synthetic multi-phoneme voiceover phrase for instant UI auditioning.
fn synth_demo_phrase_pcm(sample_rate: u32) -> Vec<f32> {
    let total = (sample_rate as usize * 5) / 2;
    let mut out = vec![0.0f32; total];
    let sr = sample_rate as f32;
    let seg = total / 5;
    for i in 0..total {
        let t = (i as f32) / sr;
        let slot = i / seg.max(1);
        out[i] = match slot {
            0 => 0.35 * (TAU * 800.0 * t).sin() + 0.25 * (TAU * 1250.0 * t).sin(), // A
            1 => 0.35 * (TAU * 320.0 * t).sin() + 0.28 * (TAU * 2500.0 * t).sin(), // I
            2 => 0.35 * (TAU * 520.0 * t).sin() + 0.25 * (TAU * 900.0 * t).sin(),  // O
            3 => 0.32 * (TAU * 310.0 * t).sin() + 0.20 * (TAU * 720.0 * t).sin(),  // U
            _ => 0.0,                                                               // Rest
        };
    }
    out
}
