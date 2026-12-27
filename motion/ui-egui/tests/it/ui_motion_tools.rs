//! Headless checks for the Motion Tools panel: it opens from its Window-menu row as a real panel
//! and registers every control; the anchor grid moves the selected layer's Anchor Point (one undo
//! step per click); a button without its selection changes nothing; a driver button adds its
//! driver to the selected layer.

use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::{PanelKind, WorkspaceExt as _};
use egui::{Event, Pos2, pos2};
use egui_kittest::Harness;
use serde_json::json;

/// A 320×180 comp with one solid, selected.
fn harness() -> Harness<'static, EffectcraftApp> {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Tools", "width": 320, "height": 180, "duration": 4})).unwrap();
    s.execute("layer.newSolid", json!({"name": "Plate", "color": "#406080"})).unwrap();
    let layer = s.active_comp().unwrap().layers[0].id.0;
    s.execute("layer.select", json!({"layers": [layer]})).unwrap();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1600.0, 1000.0))
        .with_context_setup(effectcraft_ui_egui::framework::install_headless)
        .build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(3);
    h
}

fn invoke(h: &mut Harness<'_, EffectcraftApp>, id: &str, params: serde_json::Value) {
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, id, params).unwrap();
    h.run_steps(3);
}

fn click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    let p: Pos2 = pos2(e.rect[0] + e.rect[2] / 2.0, e.rect[1] + e.rect[3] / 2.0);
    h.input_mut().events.push(Event::PointerMoved(p));
    h.input_mut().events.push(Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() });
    h.step();
    h.input_mut().events.push(Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() });
    h.run_steps(2);
}

/// The first layer's Anchor Point, x and y.
fn anchor(h: &Harness<'_, EffectcraftApp>) -> [f64; 2] {
    let comp = h.state().session.active_comp().unwrap();
    let v = comp.layers[0].props.prop("transform/anchor").unwrap().value.components();
    [v[0], v[1]]
}

fn undo_steps(h: &Harness<'_, EffectcraftApp>) -> usize {
    h.state().session.history.undo.len()
}

/// Window ▸ Motion Tools has its own row; running it opens the panel with all its controls.
#[test]
fn window_menu_opens_motion_tools_with_its_controls() {
    let mut h = harness();
    let menus = effectcraft_engine::menus::entries();
    let (_, row) = menus
        .iter()
        .find(|(path, e)| path.first().is_some_and(|m| m == "Window") && e.command == "window.panel" && e.params["panel"] == "motionTools")
        .expect("a Window menu row for Motion Tools");
    assert_eq!(row.label, "Motion Tools");
    assert!(!h.state().ui.dock.is_open(PanelKind::MotionTools), "closed in the Default workspace");
    invoke(&mut h, &row.command, row.params.clone());
    assert!(h.state().ui.dock.is_open(PanelKind::MotionTools));
    let points = ["topLeft", "top", "topRight", "left", "center", "right", "bottomLeft", "bottom", "bottomRight"];
    for point in points {
        assert!(h.state().auto.find(&format!("motionTools.anchor.{point}")).is_some(), "anchor {point}");
    }
    for id in [
        "parentToNull",
        "cameraRig",
        "spreadZ",
        "depth",
        "sequence",
        "reverseKeys",
        "cloneKeys",
        "spring",
        "elastic",
        "bounce",
        "excite",
        "copyEase",
        "pasteEase",
        "copyValue",
        "pasteValue",
        "easePreset.smooth",
        "easePreset.snappyOut",
        "easePreset.expoOut",
        "easePreset.quartInOut",
        "easePreset.backOvershoot",
    ] {
        assert!(h.state().auto.find(&format!("motionTools.{id}")).is_some(), "motionTools.{id}");
    }
}

/// The anchor grid moves the selected layer's Anchor Point: a corner, then back to the centre,
/// each click one undo step.
#[test]
fn anchor_grid_moves_the_anchor_point() {
    let mut h = harness();
    invoke(&mut h, "window.panel", json!({"panel": "motionTools"}));
    let centre = anchor(&h);
    let steps = undo_steps(&h);
    click(&mut h, "motionTools.anchor.topLeft");
    let corner = anchor(&h);
    assert!(corner[0] < centre[0] - 1.0 && corner[1] < centre[1] - 1.0, "the anchor moved to the top left: {centre:?} -> {corner:?}");
    assert_eq!(undo_steps(&h), steps + 1, "one undo step");
    click(&mut h, "motionTools.anchor.center");
    let back = anchor(&h);
    assert!((back[0] - centre[0]).abs() < 1e-6 && (back[1] - centre[1]).abs() < 1e-6, "the anchor moved to the centre: {corner:?} -> {back:?}");
    assert_eq!(undo_steps(&h), steps + 2);
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    assert_eq!(anchor(&h), corner, "undo puts the corner anchor back");
}

/// With nothing selected the anchor buttons change nothing.
#[test]
fn anchor_grid_needs_a_selected_layer() {
    let mut h = harness();
    invoke(&mut h, "window.panel", json!({"panel": "motionTools"}));
    h.state_mut().session.state.selected_layers.clear();
    h.run_steps(2);
    let (before, steps) = (anchor(&h), undo_steps(&h));
    click(&mut h, "motionTools.anchor.topLeft");
    assert_eq!(anchor(&h), before);
    assert_eq!(undo_steps(&h), steps);
}

/// Spring adds a spring driver to Position of the selected layer. (The Animation workspace docks
/// the panel, so it can be maximized and every row is in view.)
#[test]
fn spring_button_adds_a_driver_to_position() {
    let mut h = harness();
    invoke(&mut h, "window.workspace", json!({"name": "Animation"}));
    invoke(&mut h, "window.panel", json!({"panel": "motionTools"}));
    h.state_mut().toggle_maximize(PanelKind::MotionTools);
    h.run_steps(3);
    let drivers = |h: &Harness<'_, EffectcraftApp>| h.state().session.active_comp().unwrap().layers[0].props.prop("transform/position").unwrap().drivers.len();
    assert_eq!(drivers(&h), 0);
    click(&mut h, "motionTools.spring");
    assert_eq!(drivers(&h), 1, "{}", h.state().ui.status);
}
