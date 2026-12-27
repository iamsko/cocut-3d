//! Headless checks for the Graph Editor's handle gestures and the Timeline footer's Quick Ease
//! sliders as a person uses them: Shift keeps a handle drag to the influence, the drag shows its
//! speed and influence beside the pointer, and a Quick Ease slider drag eases the selected keys
//! in one undo step.

use effectcraft_engine::Session;
use effectcraft_engine::project::LayerId;
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, PointerButton, Pos2, pos2};
use egui_kittest::Harness;
use serde_json::json;

/// A 4 s, 30 fps comp with a Box layer whose Opacity has keys at 0 s, 1 s and 2 s, revealed in
/// the Timeline; returns the harness, the layer and the property uid.
fn harness() -> (Harness<'static, EffectcraftApp>, LayerId, u64) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Keys", "width": 320, "height": 180, "frameRate": 30, "duration": 4})).unwrap();
    s.execute("layer.newSolid", json!({"name": "Box", "color": "#e04020", "width": 80, "height": 80})).unwrap();
    let id = s.active_comp().unwrap().layers[0].id;
    for (t, v) in [(0.0, 0.0), (1.0, 100.0), (2.0, 0.0)] {
        s.execute("prop.addKey", json!({"layer": id.0, "path": "transform/opacity", "time": t, "value": v})).unwrap();
    }
    let uid = s.active_comp().unwrap().layer(id).unwrap().props.prop("transform/opacity").unwrap().uid;
    s.execute("layer.select", json!({"layers": [id.0]})).unwrap();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1600.0, 1000.0))
        .with_context_setup(effectcraft_ui_egui::framework::install_headless)
        .build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(3);
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "timeline.reveal.opacity", json!({})).unwrap();
    h.run_steps(4);
    (h, id, uid)
}

/// Centre of the automation element `id`.
fn center(h: &Harness<'_, EffectcraftApp>, id: &str) -> Pos2 {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    pos2(e.rect[0] + e.rect[2] / 2.0, e.rect[1] + e.rect[3] / 2.0)
}

/// Press at `from` and move to `to` over many frames, the button still down.
fn press_and_move(h: &mut Harness<'_, EffectcraftApp>, from: Pos2, to: Pos2, modifiers: Modifiers) {
    h.input_mut().events.push(Event::PointerMoved(from));
    h.step();
    h.input_mut().events.push(Event::ModifiersChanged(modifiers));
    h.input_mut().events.push(Event::PointerButton { pos: from, button: PointerButton::Primary, pressed: true, modifiers });
    h.step();
    for i in 1..=24 {
        h.input_mut().events.push(Event::PointerMoved(from + (to - from) * (i as f32 / 24.0)));
        h.step();
    }
}

/// Let the button go at `at`.
fn release(h: &mut Harness<'_, EffectcraftApp>, at: Pos2, modifiers: Modifiers) {
    h.input_mut().events.push(Event::PointerButton { pos: at, button: PointerButton::Primary, pressed: false, modifiers });
    h.step();
    h.input_mut().events.push(Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(2);
}

/// (speed, influence 0..1) of the in and the out side of each Opacity key.
fn eases(h: &Harness<'_, EffectcraftApp>, id: LayerId) -> Vec<[(f64, f64); 2]> {
    let l = h.state().session.active_comp().unwrap().layer(id).unwrap().clone();
    let keys = l.props.prop("transform/opacity").unwrap().keys.clone();
    let side = |e: Option<&effectcraft_engine::keyframe::Ease>| e.map_or((0.0, 0.0), |e| (e.speed, e.influence));
    keys.iter().map(|k| [side(k.in_ease.first()), side(k.out_ease.first())]).collect()
}

/// Shift while dragging a handle changes its influence only: however far the pointer strays up
/// or down, the speed stays what it was. The drag shows its speed and influence beside the
/// pointer, moves the same handle of every selected key and is one undo step.
#[test]
fn shift_dragging_a_graph_handle_changes_the_influence_and_keeps_the_speed() {
    let (mut h, id, uid) = harness();
    let s = &mut h.state_mut().session;
    s.execute("prop.select", json!({"layer": id.0, "prop": uid})).unwrap();
    s.execute("keys.selectAll", json!({})).unwrap();
    s.execute("keys.easyEase", json!({})).unwrap();
    // A speed to keep: the middle key leaves at 50 %/s with 30 % influence.
    s.execute("keys.setEase", json!({"layer": id.0, "prop": uid, "time": 1.0, "side": "out", "speed": 50.0, "influence": 30.0})).unwrap();
    h.state_mut().ui.timeline.graph_editor = true;
    h.state_mut().ui.timeline.graph_mode = "value".into();
    h.run_steps(4);
    let before = eases(&h, id);
    assert!((before[1][1].0 - 50.0).abs() < 1e-9 && (before[1][1].1 - 0.3).abs() < 1e-9, "{:?}", before[1][1]);
    let px_per_s = {
        let at = |i: usize| h.state().auto.find(&format!("timeline.graph.key.{uid}.0.{i}")).unwrap().rect[0];
        at(1) - at(0)
    };
    let handle = center(&h, &format!("timeline.graph.handle.{uid}.0.1.out"));
    let undo = h.state().session.history.undo.len();
    assert!(h.state().auto.find("timeline.graph.handleReadout").is_none(), "no readout before a drag");
    let shift = Modifiers { shift: true, ..Default::default() };
    // 0.2 s further out (the keys are 1 s apart) and well off the handle's height.
    let to = handle + egui::vec2(px_per_s * 0.2, -40.0);
    press_and_move(&mut h, handle, to, shift);
    let readout = h.state().auto.find("timeline.graph.handleReadout").expect("the drag shows its readout").label.clone();
    assert!(readout.contains("50.00") && readout.contains('%'), "speed and influence: {readout}");
    release(&mut h, to, shift);
    let after = eases(&h, id);
    for i in [0, 1] {
        assert!((after[i][1].0 - before[i][1].0).abs() < 1e-6, "key {i}: Shift kept the speed: {:?} → {:?}", before[i][1], after[i][1]);
        assert!((after[i][1].1 - before[i][1].1 - 0.2).abs() < 0.01, "key {i}: influence {:?} → {:?}", before[i][1], after[i][1]);
    }
    assert_eq!((after[1][0], after[2][0]), (before[1][0], before[2][0]), "the in handles stay");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step");
    h.run_steps(2);
    assert!(h.state().auto.find("timeline.graph.handleReadout").is_none(), "the readout goes with the drag");
    // Without Shift the same drag changes the speed too.
    let handle = center(&h, &format!("timeline.graph.handle.{uid}.0.1.out"));
    let to = handle + egui::vec2(0.0, -40.0);
    press_and_move(&mut h, handle, to, Modifiers::NONE);
    release(&mut h, to, Modifiers::NONE);
    assert!(eases(&h, id)[1][1].0 > after[1][1].0 + 1.0, "a free drag upward raises the speed");
}

/// The Quick Ease sliders in the Timeline footer work on the selected keyframes: they are there
/// once a key is selected, and dragging Out sets the outgoing influence of the selected key in
/// one undo step, leaving its incoming side alone.
#[test]
fn a_quick_ease_slider_drag_eases_the_selected_key_in_one_undo_step() {
    let (mut h, id, uid) = harness();
    for slider in ["timeline.quickEaseIn", "timeline.quickEaseOut"] {
        assert!(h.state().auto.find(slider).is_none(), "{slider} is not usable without selected keys");
    }
    h.state_mut().session.execute("keys.select", json!({"keys": [{"layer": id.0, "prop": uid, "time": 1.0}]})).unwrap();
    h.run_steps(3);
    assert_eq!(h.state().session.state.selected_keys.len(), 1);
    for slider in ["timeline.quickEaseIn", "timeline.quickEaseOut"] {
        assert!(h.state().auto.find(slider).is_some(), "{slider} shows for the selected key");
    }
    let before = eases(&h, id);
    let undo = h.state().session.history.undo.len();
    let track = h.state().auto.find("timeline.quickEaseOut").unwrap().rect;
    let at = |f: f32| pos2(track[0] + track[2] * f, track[1] + track[3] / 2.0);
    press_and_move(&mut h, at(0.1), at(0.75), Modifiers::NONE);
    release(&mut h, at(0.75), Modifiers::NONE);
    let after = eases(&h, id);
    assert!((after[1][1].1 * 100.0 - 75.0).abs() < 3.0, "the outgoing influence follows the slider: {:?}", after[1][1]);
    assert_eq!(after[1][1].0, 0.0, "Quick Ease eases to a stop");
    assert_eq!(after[1][0], before[1][0], "the incoming side stays");
    assert_eq!((after[0], after[2]), (before[0], before[2]), "the keys that are not selected stay");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step per drag");
    assert!(h.state_mut().session.undo());
    assert_eq!(eases(&h, id), before, "undo restores the key");
}
