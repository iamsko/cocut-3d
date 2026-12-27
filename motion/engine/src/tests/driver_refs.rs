//! A Look At driver points at another layer: the reference follows copies, lets go of a layer
//! that is removed, and counts as a read for what a change reaches.

use effectcraft_keyframe::driver::{Driver, DriverKind, Spring};
use effectcraft_keyframe::{Keyframe, Value};
use effectcraft_project::{Comp, ItemId, Layer, LayerId};
use effectcraft_render::EvalCtx;
use effectcraft_time::Tick;
use serde_json::json;

use crate::Session;

/// A comp with a solid "Looker" whose Rotation looks at the solid "Target", straight below it
/// (so it turns 90°). Returns (session, comp, looker, target).
fn session() -> (Session, ItemId, u64, u64) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "T", "width": 160, "height": 90, "frameRate": 30, "duration": 5})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let mut solid = |name: &str, at: [f64; 3]| {
        let id = s.execute("layer.newSolid", json!({"name": name, "color": "#ffffff", "width": 10, "height": 10})).unwrap()["layer"].as_u64().unwrap();
        s.execute("prop.set", json!({"layer": id, "path": "transform/position", "value": at})).unwrap();
        id
    };
    let (looker, target) = (solid("Looker", [20.0, 20.0, 0.0]), solid("Target", [20.0, 70.0, 0.0]));
    s.execute("prop.addDriver", json!({"layer": looker, "path": "transform/rotation", "kind": "lookAt", "target": target})).unwrap();
    (s, cid, looker, target)
}

/// What the Look At driver on the Rotation of `layer` looks at.
fn target_of(comp: &Comp, layer: u64) -> Option<u64> {
    let l = comp.layer(LayerId(layer)).unwrap_or_else(|| panic!("no layer {layer}"));
    match &l.props.prop("transform/rotation").unwrap().drivers[0].kind {
        DriverKind::LookAt(k) => k.target,
        k => panic!("not a Look At driver: {k:?}"),
    }
}

/// The layer of `comp` with a driver on its Rotation, other than `not`.
fn looker_in(comp: &Comp, not: Option<u64>) -> &Layer {
    let has = |l: &&Layer| Some(l.id.0) != not && l.props.prop("transform/rotation").is_some_and(|p| !p.drivers.is_empty());
    comp.layers.iter().find(has).expect("a layer with a driver on Rotation")
}

fn named<'a>(comp: &'a Comp, name: &str) -> &'a Layer {
    comp.layers.iter().find(|l| l.name == name).unwrap_or_else(|| panic!("no layer {name}"))
}

/// Rotation of `layer` in the active comp at time 0, as the renderer evaluates it.
fn angle(s: &Session, layer: u64) -> f64 {
    let cid = s.active_comp_id().unwrap();
    let comp = s.project.comp(cid).unwrap();
    let l = comp.layer(LayerId(layer)).unwrap();
    EvalCtx::new(&s.project, cid, comp, Tick::ZERO).value(l, l.props.prop("transform/rotation").unwrap()).as_f64()
}

fn ids(v: &serde_json::Value) -> Vec<u64> {
    v.as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect()
}

#[test]
fn duplicating_looker_and_target_together_relinks_the_copy() {
    let (mut s, cid, looker, target) = session();
    let copies = ids(&s.execute("edit.duplicate", json!({"layers": [looker, target]})).unwrap());
    assert_eq!(copies.len(), 2);
    let comp = s.project.comp(cid).unwrap();
    let copy = looker_in(comp, Some(looker)).id.0;
    assert!(copies.contains(&copy));
    let copied_target = *copies.iter().find(|c| **c != copy).unwrap();
    assert_ne!(copied_target, target);
    assert_eq!(target_of(comp, copy), Some(copied_target), "the copy looks at the copied target");
    assert_eq!(target_of(comp, looker), Some(target), "the original is untouched");
    assert!((angle(&s, copy) - 90.0).abs() < 1e-9, "{}", angle(&s, copy));
}

#[test]
fn duplicating_only_the_looker_keeps_the_original_target() {
    let (mut s, cid, looker, target) = session();
    let copies = ids(&s.execute("edit.duplicate", json!({"layers": [looker]})).unwrap());
    let comp = s.project.comp(cid).unwrap();
    assert_eq!(target_of(comp, copies[0]), Some(target));
    assert_eq!(target_of(comp, looker), Some(target));
    assert!((angle(&s, copies[0]) - 90.0).abs() < 1e-9);
}

/// Pasted layers follow the rule of their parent: the target when it is in the comp, else none.
#[test]
fn pasting_the_looker_keeps_a_target_of_the_same_comp_only() {
    let (mut s, cid, looker, target) = session();
    s.execute("edit.copy", json!({"layers": [looker]})).unwrap();
    let pasted = ids(&s.execute("edit.paste", json!({})).unwrap());
    assert_eq!(target_of(s.project.comp(cid).unwrap(), pasted[0]), Some(target));
    s.execute("comp.new", json!({"name": "Other", "width": 160, "height": 90, "frameRate": 30, "duration": 5})).unwrap();
    let other = s.active_comp_id().unwrap();
    assert_ne!(other, cid);
    let pasted = ids(&s.execute("edit.paste", json!({})).unwrap());
    let comp = s.project.comp(other).unwrap();
    assert_eq!(target_of(comp, pasted[0]), None, "the target is not in this comp");
    assert!(comp.layer(LayerId(pasted[0])).unwrap().referenced_layers().is_empty());
    assert_eq!(angle(&s, pasted[0]), 0.0, "the keyframed rotation");
}

#[test]
fn deleting_the_target_clears_the_reference_and_the_looker_still_evaluates() {
    let (mut s, cid, looker, target) = session();
    assert!((angle(&s, looker) - 90.0).abs() < 1e-9, "{}", angle(&s, looker));
    s.execute("edit.clear", json!({"layers": [target]})).unwrap();
    let comp = s.project.comp(cid).unwrap();
    assert!(comp.layer(LayerId(target)).is_none());
    assert_eq!(target_of(comp, looker), None);
    assert_eq!(comp.layer(LayerId(looker)).unwrap().props.prop("transform/rotation").unwrap().drivers.len(), 1, "the driver stays in the stack");
    assert!(comp.layer(LayerId(looker)).unwrap().referenced_layers().is_empty());
    assert_eq!(angle(&s, looker), 0.0, "the keyframed rotation");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(target_of(s.project.comp(cid).unwrap(), looker), Some(target));
    assert!((angle(&s, looker) - 90.0).abs() < 1e-9);
}

#[test]
fn precomposing_the_pair_keeps_it_and_splitting_it_clears_the_target() {
    // Both move into the new comp: the pair stays linked there.
    let (mut s, cid, looker, target) = session();
    assert_eq!(target_of(s.project.comp(cid).unwrap(), looker), Some(target));
    let pre = s.execute("layer.precompose", json!({"layers": [looker, target]})).unwrap();
    let inner = s.project.comp(ItemId(pre["comp"].as_u64().unwrap())).unwrap();
    let l = looker_in(inner, None);
    let aimed = target_of(inner, l.id.0);
    assert_eq!(aimed, Some(named(inner, "Target").id.0));
    assert!(l.referenced_layers().contains(&LayerId(aimed.unwrap())));
    // Expanded again, the copies (with ids of their own) look at each other.
    let pre_layer = pre["layer"].as_u64().unwrap();
    let made = ids(&s.execute("layer.unprecompose", json!({"layers": [pre_layer], "force": true})).unwrap()["layers"]);
    let comp = s.project.comp(cid).unwrap();
    let l = looker_in(comp, None);
    let t = target_of(comp, l.id.0).expect("the copy keeps a target");
    assert!(made.contains(&l.id.0) && made.contains(&t) && t != l.id.0 && t != target, "{made:?} {t}");
    assert!(comp.layer(LayerId(t)).is_some());

    // Only the target moves: the looker left behind lets go of it.
    let (mut s, cid, looker, target) = session();
    s.execute("layer.precompose", json!({"layers": [target]})).unwrap();
    let comp = s.project.comp(cid).unwrap();
    assert_eq!(target_of(comp, looker), None);
    assert!(comp.layers.iter().all(|l| l.referenced_layers().iter().all(|r| comp.layer(*r).is_some())));

    // Only the looker moves: inside, its target is not there.
    let (mut s, _, looker, _) = session();
    let pre = s.execute("layer.precompose", json!({"layers": [looker]})).unwrap();
    let inner = s.project.comp(ItemId(pre["comp"].as_u64().unwrap())).unwrap();
    assert_eq!(target_of(inner, looker_in(inner, None).id.0), None);
}

/// A pre-comp layer that is looked at: expanding it removes it, and the looker lets go.
#[test]
fn unprecomposing_a_looked_at_layer_clears_the_target() {
    let (mut s, cid, looker, target) = session();
    let pre = s.execute("layer.precompose", json!({"layers": [target]})).unwrap()["layer"].as_u64().unwrap();
    let driver = s.project.comp(cid).unwrap().layer(LayerId(looker)).unwrap().props.prop("transform/rotation").unwrap().drivers[0].uid;
    s.execute("prop.setDriver", json!({"layer": looker, "path": "transform/rotation", "driver": driver, "target": pre})).unwrap();
    assert_eq!(target_of(s.project.comp(cid).unwrap(), looker), Some(pre));
    let dry = s.execute("layer.unprecompose", json!({"layers": [pre], "dryRun": true})).unwrap();
    assert!(dry["warnings"].as_array().is_some_and(|w| !w.is_empty()), "the cleared reference is announced: {dry}");
    s.execute("layer.unprecompose", json!({"layers": [pre], "force": true})).unwrap();
    let comp = s.project.comp(cid).unwrap();
    assert!(comp.layer(LayerId(pre)).is_none());
    assert_eq!(target_of(comp, looker), None);
}

#[test]
fn duplicating_the_comp_keeps_the_pair_inside_the_copy() {
    let (mut s, cid, looker, target) = session();
    let copy = ItemId(s.execute("project.duplicate", json!({"items": [cid.0]})).unwrap()["items"][0].as_u64().unwrap());
    let comp = s.project.comp(copy).unwrap();
    let copied_target = named(comp, "Target").id.0;
    assert_ne!(copied_target, target);
    let copied_looker = named(comp, "Looker");
    assert_eq!(target_of(comp, copied_looker.id.0), Some(copied_target));
    assert_eq!(copied_looker.referenced_layers(), [LayerId(copied_target)]);
    assert_eq!(target_of(s.project.comp(cid).unwrap(), looker), Some(target), "the original comp is untouched");
}

/// The target of an enabled Look At driver is a layer the looker reads, after its parent and
/// before nothing else; it is not a layer picked in an effect (whose audio would be drawn).
#[test]
fn referenced_layers_contain_the_target_of_an_enabled_look_at() {
    let (mut s, cid, looker, target) = session();
    let parent = s.execute("layer.newNull", json!({"name": "Parent"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.setParent", json!({"layers": [looker], "parent": parent})).unwrap();
    let layer = |s: &Session| s.project.comp(cid).unwrap().layer(LayerId(looker)).unwrap().clone();
    assert_eq!(layer(&s).referenced_layers(), [LayerId(parent), LayerId(target)]);
    assert!(layer(&s).picked_layers().is_empty());
    assert!(layer(&s).props.prop("transform/rotation").unwrap().is_driven());
    let driver = layer(&s).props.prop("transform/rotation").unwrap().drivers[0].uid;
    s.execute("prop.setDriver", json!({"layer": looker, "path": "transform/rotation", "driver": driver, "enabled": false})).unwrap();
    assert_eq!(layer(&s).referenced_layers(), [LayerId(parent)], "a disabled driver reads nothing");
    assert_eq!(target_of(s.project.comp(cid).unwrap(), looker), Some(target), "but keeps its target");
}

/// A hidden target still moves the layer that looks at it: it is not a layer that can't change
/// the picture.
#[test]
fn a_hidden_look_at_target_is_not_silent() {
    let (mut s, cid, looker, target) = session();
    s.edit("hide", None, |proj, _| {
        proj.comp_mut(cid).unwrap().layer_mut(LayerId(target)).unwrap().switches.video = false;
        Ok(())
    })
    .unwrap();
    let silent = |s: &Session| s.project.silent_layers(cid, s.project.comp(cid).unwrap(), &s.project.heard_layers());
    assert!(!silent(&s).contains(&LayerId(target)));
    s.execute("prop.removeDriver", json!({"layer": looker, "path": "transform/rotation"})).unwrap();
    assert!(silent(&s).contains(&LayerId(target)), "nothing reads it any more");
}

/// A key edit on a layer with an enabled driver reaches the layer's whole span: a spring rings
/// long after the keys around the edit.
#[test]
fn a_key_edit_on_a_driven_layer_is_not_narrowed_to_the_keys_around_it() {
    let (s, cid, looker, _) = session();
    let sec = Tick::from_seconds_f64;
    let mut a = s.project.comp(cid).unwrap().layer(LayerId(looker)).unwrap().clone();
    a.props.prop_mut("transform/rotation").unwrap().drivers.clear();
    a.props.prop_mut("transform/position").unwrap().keys = vec![
        Keyframe::new(sec(0.0), Value::Vec3([0.0, 45.0, 0.0])),
        Keyframe::new(sec(1.0), Value::Vec3([100.0, 45.0, 0.0])),
        Keyframe::new(sec(2.0), Value::Vec3([0.0, 45.0, 0.0])),
    ];
    let edited = |l: &Layer| {
        let mut b = l.clone();
        b.props.prop_mut("transform/position").unwrap().keys[1].value = Value::Vec3([120.0, 45.0, 0.0]);
        b
    };
    assert!(edited(&a).keyframe_spans(&a, true, false).is_some(), "without drivers the edit is narrowed");
    a.props.prop_mut("transform/opacity").unwrap().drivers.push(Driver::new(u64::MAX, DriverKind::Spring(Spring::default())));
    assert_eq!(edited(&a).keyframe_spans(&a, true, false), None);
    assert_eq!(a.keyframe_spans(&edited(&a), true, false), None);
    a.props.prop_mut("transform/opacity").unwrap().drivers[0].enabled = false;
    assert!(edited(&a).keyframe_spans(&a, true, false).is_some(), "a disabled driver does nothing");
}
