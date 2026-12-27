//! Property drivers (spring, bounce, wiggle…): the commands that add, change, list and remove
//! them, and that they are one undo step each.

use effectcraft_keyframe::driver::DriverKind;
use effectcraft_keyframe::{Keyframe, Value};
use effectcraft_time::Tick;
use serde_json::json;

use crate::Session;

fn sec(x: f64) -> Tick {
    Tick::from_seconds_f64(x)
}

/// A 160×90 comp with one solid whose Position runs 0 → 400 px in half a second.
fn session() -> (Session, u64) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "T", "width": 160, "height": 90, "frameRate": 30, "duration": 5})).unwrap();
    let solid = s.execute("layer.newSolid", json!({"name": "S", "color": "#ffffff"})).unwrap()["layer"].as_u64().unwrap();
    s.edit("keys", None, |proj, st| {
        let cid = st.active_comp.unwrap();
        let l = &mut proj.comp_mut(cid).unwrap().layers[0];
        l.props.prop_mut("transform/position").unwrap().keys =
            vec![Keyframe::new(sec(0.0), Value::Vec3([0.0, 45.0, 0.0])), Keyframe::new(sec(0.5), Value::Vec3([400.0, 45.0, 0.0]))];
        Ok(())
    })
    .unwrap();
    (s, solid)
}

fn prop<'a>(s: &'a Session, path: &str) -> &'a effectcraft_project::Property {
    s.active_comp().unwrap().layers.last().unwrap().props.prop(path).unwrap()
}

#[test]
fn rig_add_spring_driver_overshoots_and_is_one_undo_step() {
    let (mut s, solid) = session();
    let r = s.execute("rig.addSpringDriver", json!({"layers": [solid], "frequency": 3, "damping": 0.3})).unwrap();
    let uid = r["drivers"][0]["driver"].as_u64().unwrap();
    assert_eq!(r["drivers"][0]["layer"], json!(solid));
    let pos = prop(&s, "transform/position");
    assert_eq!(pos.drivers.len(), 1);
    assert_eq!(pos.drivers[0].uid, uid);
    assert!(matches!(&pos.drivers[0].kind, DriverKind::Spring(sp) if sp.frequency == 3.0 && sp.damping == 0.3 && sp.amount == 1.0));
    assert!(pos.value_at(sec(0.56)).as_vec3()[0] > 410.0, "overshoots the last key");
    assert_eq!(pos.keys.len(), 2, "the keyframes are untouched");
    assert!(s.project.next_id > uid, "the id is taken from the project");
    s.execute("edit.undo", json!({})).unwrap();
    assert!(prop(&s, "transform/position").drivers.is_empty());
    s.execute("edit.redo", json!({})).unwrap();
    assert_eq!(prop(&s, "transform/position").drivers.len(), 1);
    // Without `path` the spring goes on Position; another path is taken as given.
    s.execute("rig.addSpringDriver", json!({"layers": [solid], "path": "transform/scale", "style": "bouncy"})).unwrap();
    assert!(matches!(&prop(&s, "transform/scale").drivers[0].kind, DriverKind::Spring(sp) if sp.damping < 0.3));
    assert!(s.execute("rig.addSpringDriver", json!({"layers": [solid], "style": "nope"})).is_err());
}

#[test]
fn every_driver_kind_adds_with_defaults_and_settings() {
    let (mut s, solid) = session();
    let other = s.execute("layer.newSolid", json!({"name": "Target", "color": "#ff0000"})).unwrap()["layer"].as_u64().unwrap();
    let kinds = s.execute("prop.driverKinds", json!({})).unwrap();
    let kinds = kinds.as_array().unwrap().clone();
    assert!(kinds.len() >= 10, "{}", kinds.len());
    for k in &kinds {
        let kind = k["kind"].as_str().unwrap();
        assert!(k["description"].as_str().is_some_and(|d| !d.is_empty()) && k["settings"].is_object(), "{kind}");
        let path = match kind {
            "lookAt" => "transform/rotation",
            "squashStretch" => "transform/scale",
            _ => "transform/position",
        };
        let mut p = json!({"layer": solid, "path": path, "kind": kind});
        if kind == "lookAt" {
            p["target"] = json!("Target");
        }
        let r = s.execute("prop.addDriver", p).unwrap_or_else(|e| panic!("{kind}: {e}"));
        let added = prop_of(&s, solid, path).drivers.last().unwrap().clone();
        assert_eq!(json!(added.uid), r["drivers"][0]["driver"], "{kind}");
        assert_ne!(added.kind, DriverKind::Unknown, "{kind}");
        assert_eq!(r["drivers"][0]["kind"], json!(added.kind.tag()), "{kind}");
        if let DriverKind::LookAt(l) = &added.kind {
            assert_eq!(l.target, Some(other), "a layer name resolves to its id");
        }
    }
    // The aliases are springs with their own damping.
    let pos = prop_of(&s, solid, "transform/position").drivers.clone();
    let damping = |alias: &str| {
        let i = kinds.iter().filter(|k| !["lookAt", "squashStretch"].contains(&k["kind"].as_str().unwrap())).position(|k| k["kind"] == alias).unwrap();
        match &pos[i].kind {
            DriverKind::Spring(sp) => sp.damping,
            k => panic!("{alias} is {k:?}"),
        }
    };
    assert!(damping("overshoot") < 0.3 && damping("inertia") == 1.0);
    let mut uids: Vec<u64> = pos.iter().map(|d| d.uid).collect();
    uids.sort_unstable();
    uids.dedup();
    assert_eq!(uids.len(), pos.len(), "every driver has its own id");
    // Settings are read; wrong input is an error, never a panic or a silent default.
    let r = s.execute("prop.addDriver", json!({"layer": solid, "path": "transform/opacity", "kind": "wiggle", "frequency": 5, "amplitude": 12, "axes": [1, 0, 0]})).unwrap();
    assert!(matches!(&prop_of(&s, solid, "transform/opacity").drivers[0].kind, DriverKind::Wiggle(w) if w.frequency == 5.0 && w.amplitude == 12.0 && w.axes == [1.0, 0.0, 0.0]), "{r}");
    for bad in [
        json!({"layer": solid, "path": "transform/position", "kind": "teleport"}),
        json!({"layer": solid, "path": "transform/position"}),
        json!({"layer": solid, "path": "transform/position", "kind": "spring", "frequency": "fast"}),
        json!({"layer": solid, "path": "transform/nope", "kind": "spring"}),
        json!({"layer": solid, "path": "transform/position", "kind": "lookAt", "target": "Target"}),
        json!({"layer": solid, "path": "transform/rotation", "kind": "lookAt", "target": "Nobody"}),
        json!({"layer": solid, "path": "transform/rotation", "kind": "lookAt"}),
        json!({"layer": solid, "path": "transform/rotation", "kind": "lookAt", "target": solid}),
        json!({"layer": solid, "path": "transform/opacity", "kind": "squashStretch"}),
    ] {
        assert!(s.execute("prop.addDriver", bad.clone()).is_err(), "{bad}");
    }
}

fn prop_of<'a>(s: &'a Session, layer: u64, path: &str) -> &'a effectcraft_project::Property {
    s.active_comp().unwrap().layers.iter().find(|l| l.id.0 == layer).unwrap().props.prop(path).unwrap()
}

#[test]
fn drivers_are_listed_changed_and_removed() {
    let (mut s, solid) = session();
    let at = json!({"layer": solid, "path": "transform/position"});
    let with = |extra: serde_json::Value| {
        let mut p = at.clone();
        p.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        p
    };
    let a = s.execute("prop.addDriver", with(json!({"kind": "spring"}))).unwrap()["drivers"][0]["driver"].as_u64().unwrap();
    let b = s.execute("prop.addDriver", with(json!({"kind": "wiggle", "amplitude": 8}))).unwrap()["drivers"][0]["driver"].as_u64().unwrap();
    let list = s.execute("prop.drivers", at.clone()).unwrap();
    assert_eq!(list.as_array().unwrap().len(), 2);
    assert_eq!(list[0], json!({"uid": a, "kind": "spring", "enabled": true, "frequency": 3.0, "damping": 0.35, "amount": 1.0}));
    assert_eq!((list[1]["uid"].as_u64(), list[1]["amplitude"].as_f64()), (Some(b), Some(8.0)));
    // prop.get reports the stack too.
    assert_eq!(s.execute("prop.get", at.clone()).unwrap()["drivers"], list);
    // One setting changes; the others stay. Disabling keeps the driver in the stack.
    s.execute("prop.setDriver", with(json!({"driver": a, "damping": 0.8, "enabled": false}))).unwrap();
    let d = prop(&s, "transform/position").drivers[0].clone();
    assert!(!d.enabled && matches!(&d.kind, DriverKind::Spring(sp) if sp.damping == 0.8 && sp.frequency == 3.0));
    s.execute("edit.undo", json!({})).unwrap();
    assert!(prop(&s, "transform/position").drivers[0].enabled);
    assert!(s.execute("prop.setDriver", with(json!({"driver": 1, "damping": 0.8}))).is_err(), "unknown driver");
    assert!(s.execute("prop.setDriver", with(json!({"driver": a, "damping": "x"}))).is_err());
    assert!(s.execute("prop.setDriver", with(json!({"driver": a}))).is_err(), "nothing to change");
    // Remove one by id, then the rest.
    assert_eq!(s.execute("prop.removeDriver", with(json!({"driver": a}))).unwrap()["removed"], json!(1));
    assert_eq!(prop(&s, "transform/position").drivers.iter().map(|d| d.uid).collect::<Vec<_>>(), [b]);
    assert!(s.execute("prop.removeDriver", with(json!({"driver": a}))).is_err(), "already gone");
    assert_eq!(s.execute("prop.removeDriver", at.clone()).unwrap()["removed"], json!(1));
    assert!(prop(&s, "transform/position").drivers.is_empty());
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(prop(&s, "transform/position").drivers.len(), 1);
}

/// The registry describes the driver commands, and the checked entry point (what scripts and
/// agents use) accepts every documented setting.
#[test]
fn driver_commands_are_discoverable_and_pass_the_parameter_check() {
    let (mut s, solid) = session();
    for id in ["prop.addDriver", "prop.setDriver", "prop.removeDriver", "prop.drivers", "prop.driverKinds", "rig.addSpringDriver"] {
        let spec = crate::find_command(id).unwrap_or_else(|| panic!("{id} is not registered"));
        assert!(!spec.label.is_empty() && spec.params.starts_with('{'), "{id}");
    }
    let kinds = s.execute("prop.driverKinds", json!({})).unwrap();
    for k in kinds.as_array().unwrap() {
        let mut p = json!({"layer": solid, "path": "transform/rotation", "kind": k["kind"]});
        if k["kind"] == "squashStretch" {
            p["path"] = json!("transform/scale");
        }
        for (name, v) in k["settings"].as_object().unwrap() {
            p[name] = v["default"].clone();
        }
        if k["kind"] == "lookAt" {
            let t = s.execute("layer.newNull", json!({})).unwrap()["layer"].clone();
            p["target"] = t;
        }
        s.execute_checked("prop.addDriver", p.clone()).unwrap_or_else(|e| panic!("{p}: {e}"));
    }
}

/// The one key of `after` at a time `before` has no key at.
fn new_key(before: &effectcraft_project::Property, after: &effectcraft_project::Property) -> Keyframe {
    let added: Vec<&Keyframe> = after.keys.iter().filter(|k| before.keys.iter().all(|b| b.time != k.time)).collect();
    assert_eq!(added.len(), 1, "one key is added");
    added[0].clone()
}

/// A key added without a value stores what the keyframes say there: the driver's offset stays
/// the driver's, or it would be added twice.
#[test]
fn keys_added_on_a_driven_property_store_the_keyed_value() {
    let (mut s, solid) = session();
    let at = json!({"layer": solid, "path": "transform/position"});
    let mut wiggle = at.clone();
    wiggle["kind"] = json!("wiggle");
    wiggle["amplitude"] = json!(30);
    s.execute("prop.addDriver", wiggle).unwrap();
    // prop.addKey at a time past the last key.
    let before = prop(&s, "transform/position").clone();
    let mut add = at.clone();
    add["time"] = json!(0.7);
    s.execute("prop.addKey", add).unwrap();
    let k = new_key(&before, prop(&s, "transform/position"));
    assert_ne!(before.value_at(k.time), before.keyed_at(k.time), "the wiggle moves the value there");
    assert_eq!(k.value, before.keyed_at(k.time));
    assert_eq!(prop(&s, "transform/position").drivers, before.drivers, "the driver stays");
    // prop.toggleKey at the current time.
    s.execute("time.set", json!({"time": 0.9})).unwrap();
    let before = prop(&s, "transform/position").clone();
    assert_eq!(s.execute("prop.toggleKey", at.clone()).unwrap(), json!(true));
    let k = new_key(&before, prop(&s, "transform/position"));
    assert_ne!(before.value_at(k.time), before.keyed_at(k.time), "the wiggle moves the value there");
    assert_eq!(k.value, before.keyed_at(k.time));
}

/// Moving a driven layer moves its stored Position by the move alone.
#[test]
fn nudge_and_align_move_the_stored_position_of_a_driven_layer_by_their_own_offset() {
    let (mut s, solid) = session();
    s.execute("prop.addDriver", json!({"layer": solid, "path": "transform/position", "kind": "orbit"})).unwrap();
    s.execute("time.set", json!({"time": 0.7})).unwrap();
    let before = prop(&s, "transform/position").clone();
    s.execute("layer.nudge", json!({"layers": [solid], "x": 10.0})).unwrap();
    let k = new_key(&before, prop(&s, "transform/position"));
    let (keyed, driven) = (before.keyed_at(k.time).as_vec3(), before.value_at(k.time).as_vec3());
    assert!((driven[0] - keyed[0]).abs() > 1.0 && (driven[1] - keyed[1]).abs() > 1.0, "the orbit moves the layer there: {keyed:?} {driven:?}");
    let stored = k.value.as_vec3();
    assert!((stored[0] - (keyed[0] + 10.0)).abs() < 1e-9 && (stored[1] - keyed[1]).abs() < 1e-9 && stored[2] == keyed[2], "{stored:?} from {keyed:?}");
    let shown = prop(&s, "transform/position").value_at(k.time).as_vec3();
    assert!((shown[0] - (driven[0] + 10.0)).abs() < 1e-9 && (shown[1] - driven[1]).abs() < 1e-9, "the picture moves 10 px: {shown:?} from {driven:?}");
    // Align measures the picture (the orbit included) and moves the stored value by what is
    // missing: the other axis keeps its stored value, and a second align has nothing left to move.
    let moved = s.execute("layer.align", json!({"edge": "left", "layers": [solid]})).unwrap();
    assert_eq!(moved["moved"], json!([solid]));
    let aligned = prop(&s, "transform/position").keyed_at(k.time).as_vec3();
    assert!((aligned[1] - keyed[1]).abs() < 1e-9, "{aligned:?}");
    let again = s.execute("layer.align", json!({"edge": "left", "layers": [solid]})).unwrap();
    assert_eq!(again["moved"], json!([]), "already aligned: the first align did not put the orbit's offset in the key");
}

/// The converted keys hold what the drivers added, so the drivers go with the expression.
#[test]
fn convert_expression_to_keyframes_removes_the_drivers() {
    let (mut s, solid) = session();
    let at = json!({"layer": solid, "path": "transform/rotation"});
    let mut wiggle = at.clone();
    wiggle["kind"] = json!("wiggle");
    s.execute("prop.addDriver", wiggle).unwrap();
    let mut expression = at.clone();
    expression["expression"] = json!("value");
    s.execute("prop.setExpression", expression).unwrap();
    let before = prop(&s, "transform/rotation").clone();
    assert_eq!(before.drivers.len(), 1);
    s.execute("prop.convertExpressionToKeyframes", at.clone()).unwrap();
    let after = prop(&s, "transform/rotation").clone();
    assert!(after.drivers.is_empty(), "the drivers are baked into the keys");
    assert!(after.keys.len() > 1);
    // (no expression host here: the keys are the keyframed value with the wiggle)
    assert!(after.keys.iter().all(|k| (k.value.as_f64() - before.value_at(k.time).as_f64()).abs() < 1e-9), "the picture is unchanged");
    assert!(after.keys.iter().any(|k| k.value.as_f64() != before.keyed_at(k.time).as_f64()), "the wiggle is in the keys");
    assert!(after.keys.iter().all(|k| after.value_at(k.time) == k.value), "and is not added again");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(prop(&s, "transform/rotation").drivers, before.drivers);
    assert!(prop(&s, "transform/rotation").keys.is_empty());
}

/// Separating or merging Position would drop or strand its drivers: refused, nothing changes.
#[test]
fn separate_dimensions_refuses_a_driven_position() {
    let (mut s, solid) = session();
    let separated = |s: &Session| s.active_comp().unwrap().layers.last().unwrap().props.prop("transform/positionX").is_some();
    let driver = s.execute("prop.addDriver", json!({"layer": solid, "path": "transform/position", "kind": "wiggle"})).unwrap()["drivers"][0]["driver"].clone();
    let before = prop(&s, "transform/position").clone();
    let undo = s.history.undo.len();
    for p in [json!({"layer": solid, "value": true}), json!({"layer": solid})] {
        let e = s.execute("prop.separateDimensions", p).unwrap_err().to_string();
        assert!(e.contains("drivers"), "{e}");
    }
    assert!(!separated(&s));
    assert_eq!(s.history.undo.len(), undo, "no undo step");
    let now = prop(&s, "transform/position");
    assert_eq!((&now.keys, &now.drivers, &now.value), (&before.keys, &before.drivers, &before.value));
    // Asking for the state it is already in changes nothing, so it is not refused.
    assert_eq!(s.execute("prop.separateDimensions", json!({"layer": solid, "value": false})).unwrap(), json!(false));
    // Without the driver it separates; a driver on X Position then blocks merging.
    s.execute("prop.removeDriver", json!({"layer": solid, "path": "transform/position", "driver": driver})).unwrap();
    assert_eq!(s.execute("prop.separateDimensions", json!({"layer": solid, "value": true})).unwrap(), json!(true));
    s.execute("prop.addDriver", json!({"layer": solid, "path": "transform/positionX", "kind": "wiggle"})).unwrap();
    let undo = s.history.undo.len();
    assert!(s.execute("prop.separateDimensions", json!({"layer": solid, "value": false})).is_err());
    assert!(separated(&s) && prop(&s, "transform/positionX").drivers.len() == 1);
    assert_eq!(s.history.undo.len(), undo);
}
