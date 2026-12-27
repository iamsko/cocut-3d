//! Motion Tools panel (Window ▸ Motion Tools): one-click motion design tools. Every button runs
//! one engine command on the selected layers or keyframes, so each is one undo step and agents
//! get the same result from the command:
//!
//! - **Anchor Point**: a 3×3 grid, `layer.quickSetAnchor {point}`.
//! - **Rig**: `layer.parentToNull`, `camera.createRig`, and `layer.spreadZ {depth}` with its
//!   depth field ([`crate::state::AnimToolsState::spread_depth`]).
//! - **Keys**: `layer.quickOffset` (two frames between layers), `keys.timeReverse`, and
//!   `keys.duplicate` one frame later.
//! - **Drivers**: `rig.addSpringDriver` and `prop.addDriver` (overshoot, bounce, wiggle) on
//!   Position.
//! - **Ease**: `keys.copyEase` / `keys.pasteEase` / `keys.copyValue` / `keys.pasteValue` and one
//!   button per `keys.easePreset`.
//!
//! A button whose selection is missing is dimmed; clicking it says what to select.

use egui::{Align2, Color32, Rect, Sense, pos2, vec2};
use serde_json::{Value, json};

use crate::i18n::{tr, tr_args};
use crate::theme::Tokens;
use crate::{EffectcraftApp, widgets};

/// The panel's left and right margin.
const PAD: f32 = 12.0;
/// The height of a button.
const BTN: f32 = 22.0;
/// The space between two buttons.
const GAP: f32 = 6.0;
/// The space below a section.
const SECTION: f32 = 10.0;
/// The side of one anchor grid cell.
const CELL: f32 = 22.0;

/// The anchor grid, row by row: `layer.quickSetAnchor`'s point and its name.
const ANCHORS: [(&str, &str); 9] = [
    ("topLeft", "Top Left"),
    ("top", "Top"),
    ("topRight", "Top Right"),
    ("left", "Left"),
    ("center", "Center"),
    ("right", "Right"),
    ("bottomLeft", "Bottom Left"),
    ("bottom", "Bottom"),
    ("bottomRight", "Bottom Right"),
];

/// The ease preset buttons: automation id, name and `keys.easePreset`'s preset.
const EASE_PRESETS: [(&str, &str, &str); 5] = [
    ("easePreset.smooth", "Smooth", "smooth"),
    ("easePreset.snappyOut", "Snappy Out", "snappyOut"),
    ("easePreset.expoOut", "Expo Out", "expoOut"),
    ("easePreset.quartInOut", "Quart In-Out", "quartInOut"),
    ("easePreset.backOvershoot", "Back Overshoot", "backOvershoot"),
];

/// What a button needs before its command can run.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Need {
    /// An open composition.
    Comp,
    /// One or more selected layers.
    Layer,
    /// Two or more selected layers.
    TwoLayers,
    /// One or more selected keyframes.
    Keys,
}

/// One button: its automation id (after `motionTools.`), its English name, and the command it runs.
struct Tool {
    id: &'static str,
    label: &'static str,
    cmd: &'static str,
    params: Value,
    need: Need,
}

fn tool(id: &'static str, label: &'static str, cmd: &'static str, params: Value, need: Need) -> Tool {
    Tool { id, label, cmd, params, need }
}

/// Whether the selection gives the command what it needs.
fn ready(app: &EffectcraftApp, need: Need) -> bool {
    let st = &app.session.state;
    match need {
        Need::Comp => app.session.active_comp().is_some(),
        Need::Layer => !st.selected_layers.is_empty(),
        Need::TwoLayers => st.selected_layers.len() >= 2,
        Need::Keys => !st.selected_keys.is_empty(),
    }
}

/// What to do first, for a button that is not ready.
fn hint(need: Need) -> &'static str {
    match need {
        Need::Comp => tr("Open a composition first"),
        Need::Layer => tr("Select a layer first"),
        Need::TwoLayers => tr("Select two or more layers"),
        Need::Keys => tr("Select keyframes first"),
    }
}

/// One frame of the active composition in seconds (half a second without one).
fn frame_seconds(app: &EffectcraftApp) -> f64 {
    let fps = app.session.active_comp().map_or(0.0, |c| c.frame_rate.as_f64());
    if fps.is_finite() && fps > 0.0 { 1.0 / fps } else { 0.5 }
}

/// Run `cmd` and show the result in the status bar: the tool's name, or the engine's error.
fn run(app: &mut EffectcraftApp, label: &str, cmd: &str, params: Value) {
    app.ui.status = match app.session.execute(cmd, params) {
        Ok(_) => tr(label).to_string(),
        Err(e) => e.to_string(),
    };
}

/// The width of a button showing `text`.
fn button_width(ui: &egui::Ui, text: &str) -> f32 {
    ui.painter().layout_no_wrap(text.to_owned(), Tokens::medium(12.0), Color32::WHITE).size().x + 20.0
}

/// A section heading at `y`; returns the y below it.
fn heading(ui: &egui::Ui, rect: Rect, y: f32, text: &str, t: &Tokens) -> f32 {
    ui.painter().with_clip_rect(rect).text(pos2(rect.min.x + PAD, y + 7.0), Align2::LEFT_CENTER, text, Tokens::ui(11.0), t.text_dim);
    y + 18.0
}

/// Draw `tool`'s button at `r` and run its command when it is clicked. A button that is not
/// ready is dimmed and says what to select instead.
fn button(app: &mut EffectcraftApp, ui: &mut egui::Ui, r: Rect, tool: &Tool) {
    let t = app.tokens;
    let enabled = ready(app, tool.need);
    let text = tr(tool.label);
    let resp = widgets::text_button(ui, r, text, false, &t, egui::Id::unique(("motion-tools", tool.id)));
    crate::a11y::button(&resp, text, enabled);
    if !enabled {
        ui.painter().rect_filled(r, r.height() / 2.0, t.panel_bg.gamma_multiply(0.6));
    }
    if resp.clicked() {
        if enabled {
            run(app, tool.label, tool.cmd, tool.params.clone());
        } else {
            app.ui.status = hint(tool.need).to_string();
        }
    }
    app.auto.add(&format!("motionTools.{}", tool.id), r, tool.label);
}

/// Lay `tools` out left to right from `y`, wrapping at the panel's right edge; returns the y
/// below the last line.
fn flow(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: Rect, y: f32, tools: &[Tool]) -> f32 {
    let (x0, x1) = (rect.min.x + PAD, rect.max.x - PAD);
    let (mut x, mut y) = (x0, y);
    for tool in tools {
        let w = button_width(ui, tr(tool.label));
        if x > x0 && x + w > x1 {
            x = x0;
            y += BTN + GAP;
        }
        button(app, ui, Rect::from_min_size(pos2(x, y), vec2(w, BTN)), tool);
        x += w + GAP;
    }
    y + BTN
}

/// The 3×3 anchor grid: each cell moves the Anchor Point of the selected layers to that point of
/// their content. Returns the y below it.
fn anchor_grid(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: Rect, y: f32) -> f32 {
    let t = app.tokens;
    let enabled = ready(app, Need::Layer);
    let p = ui.painter().with_clip_rect(rect);
    let step = CELL + 2.0;
    for (i, (point, name)) in ANCHORS.iter().enumerate() {
        let (col, row) = ((i % 3) as f32, (i / 3) as f32);
        let r = Rect::from_min_size(pos2(rect.min.x + PAD + col * step, y + row * step), vec2(CELL, CELL));
        let resp = ui.interact(r, egui::Id::unique(("motion-tools-anchor", *point)), Sense::click());
        crate::a11y::button(&resp, tr(name), enabled);
        p.rect_filled(r, 3.0, if enabled && resp.hovered() { t.pressed } else { t.hover });
        // The dot sits where the anchor goes: a corner, an edge midpoint or the centre.
        let dot = pos2(r.min.x + 5.0 + col * (CELL - 10.0) / 2.0, r.min.y + 5.0 + row * (CELL - 10.0) / 2.0);
        p.circle_filled(dot, 2.5, if enabled { t.text } else { t.text_faint });
        if resp.clicked() {
            if enabled {
                run(app, name, "layer.quickSetAnchor", json!({"point": *point}));
            } else {
                app.ui.status = hint(Need::Layer).to_string();
            }
        }
        app.auto.add(&format!("motionTools.anchor.{point}"), r, name);
    }
    y + 3.0 * step
}

/// Spread in Z with its depth field (the total Z distance in pixels). Returns the y below it.
fn spread_row(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: Rect, y: f32) -> f32 {
    let t = app.tokens;
    let depth = app.ui.anim_tools.spread_depth;
    let spread = tool("spreadZ", "Spread in Z", "layer.spreadZ", json!({"depth": depth}), Need::TwoLayers);
    let b = Rect::from_min_size(pos2(rect.min.x + PAD, y), vec2(button_width(ui, tr(spread.label)), BTN));
    button(app, ui, b, &spread);
    let name = tr("Depth");
    let label = ui.painter().with_clip_rect(rect).text(pos2(b.max.x + 10.0, b.center().y), Align2::LEFT_CENTER, name, Tokens::ui(12.0), t.text_dim);
    let id = egui::Id::unique("motion-tools-depth");
    let spec = widgets::HotSpec { speed: 5.0, range: (0.0, 100_000.0), decimals: 0, suffix: " px" };
    let (r, changed, _) = widgets::hot_number_at(ui, pos2(label.max.x + 6.0, y + 3.0), id, depth, &spec, &t);
    // Hot text is painted by hand: say what it is and what it holds.
    ui.ctx().accesskit_node_builder(id, |n| {
        n.set_role(egui::accesskit::Role::SpinButton);
        n.set_label(name);
        n.set_numeric_value(depth);
        n.set_bounds(egui::accesskit::Rect { x0: r.min.x.into(), y0: r.min.y.into(), x1: r.max.x.into(), y1: r.max.y.into() });
    });
    app.auto.add("motionTools.depth", r, &format!("{depth}"));
    if let Some(v) = changed {
        app.ui.anim_tools.spread_depth = v;
    }
    y + BTN
}

fn rig_tools() -> [Tool; 2] {
    [
        tool("parentToNull", "Parent to Null", "layer.parentToNull", json!({}), Need::Layer),
        tool("cameraRig", "Camera Rig", "camera.createRig", json!({}), Need::Comp),
    ]
}

/// Sequence staggers the selected layers two frames apart, in the order they were selected;
/// Clone Keys copies the selected keyframes one frame later.
fn key_tools(app: &EffectcraftApp) -> [Tool; 3] {
    let frame = frame_seconds(app);
    let steps = app.session.state.selected_layers.len().saturating_sub(1) as f64;
    [
        tool("sequence", "Sequence", "layer.quickOffset", json!({"delta": steps * 2.0 * frame}), Need::TwoLayers),
        tool("reverseKeys", "Reverse Keys", "keys.timeReverse", json!({}), Need::Keys),
        tool("cloneKeys", "Clone Keys", "keys.duplicate", json!({"offset": frame}), Need::Keys),
    ]
}

/// The drivers go on Position of the selected layers.
fn driver_tools() -> [Tool; 4] {
    let driver = |kind: &str| json!({"path": "transform/position", "kind": kind});
    [
        tool("spring", "Spring", "rig.addSpringDriver", json!({"style": "gentle"}), Need::Layer),
        tool("elastic", "Elastic", "prop.addDriver", driver("overshoot"), Need::Layer),
        tool("bounce", "Bounce", "prop.addDriver", driver("bounce"), Need::Layer),
        tool("excite", "Excite", "prop.addDriver", driver("wiggle"), Need::Layer),
    ]
}

fn ease_tools() -> Vec<Tool> {
    let mut out = vec![
        tool("copyEase", "Copy Ease", "keys.copyEase", json!({}), Need::Keys),
        tool("pasteEase", "Paste Ease", "keys.pasteEase", json!({}), Need::Keys),
        tool("copyValue", "Copy Value", "keys.copyValue", json!({}), Need::Keys),
        tool("pasteValue", "Paste Value", "keys.pasteValue", json!({}), Need::Keys),
    ];
    out.extend(EASE_PRESETS.iter().map(|(id, label, preset)| tool(*id, *label, "keys.easePreset", json!({"preset": *preset}), Need::Keys)));
    out
}

/// The Motion Tools panel.
pub fn show(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let t = app.tokens;
    let mut y = rect.min.y + 8.0;
    y = heading(ui, rect, y, tr("Anchor Point"), &t);
    y = anchor_grid(app, ui, rect, y) + SECTION;
    y = heading(ui, rect, y, tr("Rig"), &t);
    y = flow(app, ui, rect, y, &rig_tools()) + GAP;
    y = spread_row(app, ui, rect, y) + SECTION;
    y = heading(ui, rect, y, tr("Keys"), &t);
    let keys = key_tools(app);
    y = flow(app, ui, rect, y, &keys) + SECTION;
    y = heading(ui, rect, y, tr("Drivers"), &t);
    y = flow(app, ui, rect, y, &driver_tools()) + SECTION;
    y = heading(ui, rect, y, tr("Ease"), &t);
    y = flow(app, ui, rect, y, &ease_tools()) + SECTION;
    let st = &app.session.state;
    let msg = tr_args("{} layers, {} keyframes selected", &[&st.selected_layers.len(), &st.selected_keys.len()]);
    ui.painter().with_clip_rect(rect).text(pos2(rect.min.x + PAD, y + 8.0), Align2::LEFT_CENTER, msg, Tokens::ui(11.0), t.text_faint);
}
