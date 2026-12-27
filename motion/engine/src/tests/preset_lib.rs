//! The preset library as one catalogue (`presets.list` / `presets.apply` /
//! `presets.saveCustom`): parameters, in/out reversal, stagger, relative keys, drivers in
//! presets, and every library preset applying cleanly across its parameter ranges.

use effectcraft_keyframe::Value as KV;
use effectcraft_keyframe::driver::DriverKind;
use effectcraft_project::{Layer, LayerId};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use crate::Session;

fn session() -> (Session, u64) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "T", "width": 320, "height": 180, "frameRate": 30, "duration": 10})).unwrap();
    let solid = new_solid(&mut s, "S");
    (s, solid)
}

fn new_solid(s: &mut Session, name: &str) -> u64 {
    s.execute("layer.newSolid", json!({"name": name, "color": "#ffffff"})).unwrap()["layer"].as_u64().unwrap()
}

fn layer(s: &Session, id: u64) -> &Layer {
    s.active_comp().unwrap().layer(LayerId(id)).unwrap()
}

fn key_times(s: &Session, id: u64, path: &str) -> Vec<f64> {
    layer(s, id).props.prop(path).unwrap().keys.iter().map(|k| (k.time.seconds() * 1000.0).round() / 1000.0).collect()
}

fn key_values(s: &Session, id: u64, path: &str) -> Vec<Vec<f64>> {
    layer(s, id).props.prop(path).unwrap().keys.iter().map(|k| k.value.components()).collect()
}

/// A preset used inline, so these tests don't depend on what the library ships.
fn slide() -> Value {
    json!({
        "id": "testSlide", "name": "Test Slide", "category": "Motion Graphics", "direction": "in",
        "params": {
            "duration": {"default": 0.5, "min": 0.1, "max": 4},
            "distance": {"default": 100, "min": 0, "max": 1000},
            "direction": {"default": "left", "options": ["left", "right", "up", "down"]},
            "springBounce": {"default": 0.5, "min": 0, "max": 1},
        },
        "layer": {
            "relative": true,
            "keys": {"transform/position": [[0, ["=-dx * distance", "=-dy * distance", 0]], ["=duration", [0, 0, 0]]]},
            "drivers": {"transform/position": [{"kind": "spring", "frequency": 3, "damping": "=1 - springBounce * 0.8"}]},
        },
    })
}

#[test]
fn parameters_shape_the_animation_and_defaults_apply_without_them() {
    let (mut s, solid) = session();
    let home = layer(&s, solid).props.prop("transform/position").unwrap().value.components();
    let r = s.execute("presets.apply", json!({"layers": [solid], "preset": slide()})).unwrap();
    assert_eq!(r["skipped"], json!([]));
    assert_eq!(r["params"], json!({"duration": 0.5, "distance": 100.0, "direction": "left", "springBounce": 0.5}));
    assert_eq!(key_times(&s, solid, "transform/position"), [0.0, 0.5]);
    // Relative keys: it comes in from the right of where the layer sits and lands on it.
    assert_eq!(key_values(&s, solid, "transform/position"), [vec![home[0] + 100.0, home[1], home[2]], home.clone()]);
    let d = &layer(&s, solid).props.prop("transform/position").unwrap().drivers;
    assert!(matches!(&d[0].kind, DriverKind::Spring(sp) if (sp.damping - 0.6).abs() < 1e-9 && sp.frequency == 3.0), "{d:?}");
    assert_eq!(r["drivers"], json!([d[0].uid]));
    // One undo step takes keys and driver away together.
    s.execute("edit.undo", json!({})).unwrap();
    let pos = layer(&s, solid).props.prop("transform/position").unwrap();
    assert!(pos.keys.is_empty() && pos.drivers.is_empty());

    let params = json!({"duration": 2, "distance": 40, "direction": "down", "springBounce": 1});
    let r = s.execute("presets.apply", json!({"layers": [solid], "preset": slide(), "params": params})).unwrap();
    assert_eq!(r["params"]["duration"], json!(2.0));
    assert_eq!(key_times(&s, solid, "transform/position"), [0.0, 2.0]);
    assert_eq!(key_values(&s, solid, "transform/position")[0], vec![home[0], home[1] - 40.0, home[2]]);
    assert!(matches!(&layer(&s, solid).props.prop("transform/position").unwrap().drivers[0].kind, DriverKind::Spring(sp) if (sp.damping - 0.2).abs() < 1e-9));
}

#[test]
fn wrong_parameters_are_errors_that_change_nothing() {
    let (mut s, solid) = session();
    let before = s.project.clone();
    for (params, says) in [
        (json!({"speed": 3}), "no parameter `speed`"),
        (json!({"direction": "sideways"}), "left, right, up, down"),
        (json!({"duration": "slow"}), "must be a number"),
    ] {
        let e = s.execute("presets.apply", json!({"layers": [solid], "preset": slide(), "params": params})).unwrap_err().to_string();
        assert!(e.contains(says), "{e}");
    }
    assert!(s.execute("presets.apply", json!({"layers": [solid], "preset": "noSuchPreset"})).is_err());
    assert!(s.execute("presets.apply", json!({"layers": [solid]})).is_err());
    assert!(s.execute("presets.apply", json!({"layers": [solid], "preset": slide(), "inOrOut": "sideways"})).is_err());
    let mut broken = slide();
    broken["layer"]["keys"]["transform/position"][1][0] = json!("=duration *");
    assert!(s.execute("presets.apply", json!({"layers": [solid], "preset": broken})).is_err());
    assert_eq!(*s.project, *before);
}

#[test]
fn in_or_out_plays_the_preset_backwards() {
    let (mut s, solid) = session();
    let home = layer(&s, solid).props.prop("transform/position").unwrap().value.components();
    s.execute("time.set", json!({"time": 1.0})).unwrap();
    s.execute("presets.apply", json!({"layers": [solid], "preset": slide(), "inOrOut": "out"})).unwrap();
    assert_eq!(key_times(&s, solid, "transform/position"), [1.0, 1.5], "keys start at the current time");
    assert_eq!(key_values(&s, solid, "transform/position"), [home.clone(), vec![home[0] + 100.0, home[1], home[2]]], "it leaves instead of arriving");
    // Asking for the direction the preset already has changes nothing.
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("presets.apply", json!({"layers": [solid], "preset": slide(), "inOrOut": "in"})).unwrap();
    assert_eq!(key_values(&s, solid, "transform/position")[1], home);
}

#[test]
fn delay_and_stagger_offset_each_layer() {
    let (mut s, a) = session();
    let (b, c) = (new_solid(&mut s, "B"), new_solid(&mut s, "C"));
    s.execute("presets.apply", json!({"layers": [a, b, c], "preset": slide(), "delay": 1, "stagger": 0.25})).unwrap();
    assert_eq!(key_times(&s, a, "transform/position"), [1.0, 1.5]);
    assert_eq!(key_times(&s, b, "transform/position"), [1.25, 1.75]);
    assert_eq!(key_times(&s, c, "transform/position"), [1.5, 2.0]);
    s.execute("edit.undo", json!({})).unwrap();
    assert!([a, b, c].iter().all(|l| key_times(&s, *l, "transform/position").is_empty()), "one undo step for all layers");
}

#[test]
fn relative_scale_multiplies_the_current_value() {
    let (mut s, solid) = session();
    s.execute("prop.set", json!({"layer": solid, "path": "transform/scale", "value": [50, 80, 100]})).unwrap();
    s.execute("prop.set", json!({"layer": solid, "path": "transform/opacity", "value": 60})).unwrap();
    let pop = json!({
        "id": "testPop", "name": "Test Pop", "category": "Motion Graphics",
        "layer": {"relative": "scale", "keys": {"transform/scale": [[0, [0, 0, 100]], [0.3, [100, 100, 100]]], "transform/opacity": [[0, 0], [0.3, 100]]}},
    });
    let r = s.execute("presets.apply", json!({"layers": [solid], "preset": pop})).unwrap();
    assert_eq!(r["skipped"], json!([]));
    assert_eq!(key_values(&s, solid, "transform/scale"), [vec![0.0, 0.0, 100.0], vec![50.0, 80.0, 100.0]]);
    assert_eq!(key_values(&s, solid, "transform/opacity"), [vec![0.0], vec![60.0]]);
}

#[test]
fn presets_that_need_a_kind_of_layer_say_so() {
    let (mut s, solid) = session();
    let text = s.execute("layer.newText", json!({"text": "Hello world", "size": 40})).unwrap()["layer"].as_u64().unwrap();
    let typed = json!({
        "id": "testType", "name": "Test Type", "category": "Kinetic Text", "requires": "text",
        "params": {"duration": {"default": 1, "min": 0.1, "max": 10}},
        "animators": [{"name": "Type", "properties": {"opacity": 0}, "selectors": [{"kind": "range", "keys": {"start": [[0, 0], ["=duration", 100]]}}]}],
        "layer": {"drivers": {"transform/scale": [{"kind": "pump", "bpm": 90}]}},
    });
    let e = s.execute("presets.apply", json!({"layers": [solid], "preset": typed.clone()})).unwrap_err().to_string();
    assert!(e.contains("text layer"), "{e}");
    let r = s.execute("presets.apply", json!({"layers": [text], "preset": typed, "params": {"duration": 3}})).unwrap();
    assert_eq!((r["animators"].as_array().unwrap().len(), r["drivers"].as_array().unwrap().len()), (1, 1), "{r}");
    let anim = layer(&s, text).props.group("text/animators").unwrap().groups().next().unwrap().clone();
    let start = anim.sub("selectors").unwrap().groups().next().unwrap().prop("start").unwrap().clone();
    assert_eq!(start.keys.iter().map(|k| k.time).collect::<Vec<_>>(), [Tick::ZERO, Tick::from_seconds_f64(3.0)]);
    // Animator, driver: one step.
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(layer(&s, text).props.group("text/animators").unwrap().groups().count(), 0);
    assert!(layer(&s, text).props.prop("transform/scale").unwrap().drivers.is_empty());
    let cam = json!({"id": "testCam", "name": "Test Cam", "category": "Camera", "requires": "camera", "layer": {"set": {"cameraOptions/zoom": 500}}});
    let e = s.execute("presets.apply", json!({"layers": [solid], "preset": cam})).unwrap_err().to_string();
    assert!(e.contains("camera"), "{e}");
}

#[test]
fn the_catalogue_lists_every_library_with_its_parameters() {
    let (mut s, _) = session();
    let all = s.execute("presets.list", json!({})).unwrap();
    let all = all.as_array().unwrap().clone();
    let count = |cat: &str| all.iter().filter(|p| p["category"] == cat).count();
    for (cat, at_least) in [("Transitions", 10), ("Backgrounds", 5), ("Behaviors", 5), ("Text", 5), ("Kinetic Text", 4), ("Camera", 4), ("Motion Graphics", 8), ("Looks", 4)] {
        assert!(count(cat) >= at_least, "{cat}: {} presets, want at least {at_least}", count(cat));
    }
    let (mut ids, mut names) = (std::collections::HashSet::new(), std::collections::HashSet::new());
    for p in &all {
        let id = p["id"].as_str().unwrap();
        assert!(ids.insert(id.to_lowercase()), "duplicate id {id}");
        assert!(names.insert(p["name"].as_str().unwrap().to_lowercase()), "duplicate name {}", p["name"]);
        assert!(p["description"].as_str().is_some_and(|d| d.len() > 10), "{id}: description");
        assert!(p["tags"].is_array() && p["params"].is_object() && p["source"].is_string(), "{id}");
        for (name, spec) in p["params"].as_object().unwrap() {
            assert!(!spec["default"].is_null(), "{id}: parameter {name} has no default");
            assert!(spec["options"].is_array() || (spec["min"].is_number() && spec["max"].is_number()), "{id}: parameter {name} needs min and max, or options");
            assert!(spec["description"].as_str().is_some_and(|d| !d.is_empty()), "{id}: parameter {name} needs a description");
        }
    }
    // The newer libraries are tweakable: each preset there takes parameters and has tags.
    for p in all.iter().filter(|p| ["Kinetic Text", "Camera", "Motion Graphics", "Looks"].contains(&p["category"].as_str().unwrap())) {
        assert!(!p["params"].as_object().unwrap().is_empty(), "{}: no parameters", p["id"]);
        assert!(!p["tags"].as_array().unwrap().is_empty(), "{}: no tags", p["id"]);
    }
    let filtered = |q: Value| s_list(&q);
    assert_eq!(filtered(json!({"category": "camera"})).len(), count("Camera"), "category matches without case");
    assert!(filtered(json!({"tag": "spring"})).iter().all(|p| p["tags"].as_array().unwrap().contains(&json!("spring"))));
    assert!(!filtered(json!({"tag": "spring"})).is_empty());
    assert!(filtered(json!({"search": "typewriter"})).iter().any(|p| p["id"].as_str().is_some_and(|s| s.to_lowercase().contains("typewriter"))));
    assert!(filtered(json!({"search": "zzzznothing"})).is_empty());
}

fn s_list(q: &Value) -> Vec<Value> {
    let mut s = Session::default();
    s.execute("presets.list", q.clone()).unwrap().as_array().unwrap().clone()
}

/// A layer the preset can go on: text, camera, or a solid.
fn fitting_layer(s: &mut Session, requires: Option<&str>) -> u64 {
    match requires {
        Some("text") => s.execute("layer.newText", json!({"text": "Make it move now", "size": 40})).unwrap()["layer"].as_u64().unwrap(),
        Some("camera") => s.execute("layer.newCamera", json!({})).unwrap()["layer"].as_u64().unwrap(),
        _ => new_solid(s, "Target"),
    }
}

/// Every preset of the library applies with nothing skipped: at its defaults, at each end of
/// every numeric parameter, with every choice, and backwards. The frame after it still
/// renders, and undo takes all of it away.
#[test]
fn every_library_preset_applies_across_its_parameter_ranges() {
    let (mut s, _) = session();
    let all = s.execute("presets.list", json!({})).unwrap();
    for p in all.as_array().unwrap() {
        let id = p["id"].as_str().unwrap();
        let target = fitting_layer(&mut s, p["requires"].as_str());
        let before = s.project.clone();
        let mut variants = vec![json!({})];
        for (name, spec) in p["params"].as_object().unwrap() {
            match spec["options"].as_array() {
                Some(options) => variants.extend(options.iter().map(|o| json!({name: o}))),
                None => variants.extend([json!({name: spec["min"]}), json!({name: spec["max"]})]),
            }
        }
        for (i, params) in variants.iter().enumerate() {
            let mut req = json!({"layers": [target], "preset": id, "params": params});
            if i == 0 && p["direction"].is_string() {
                req["inOrOut"] = json!(if p["direction"] == "in" { "out" } else { "in" });
            }
            let r = s.execute("presets.apply", req.clone()).unwrap_or_else(|e| panic!("{id} {params}: {e}"));
            assert_eq!(r["skipped"], json!([]), "{id} {params}: every path, value and driver applies");
            let cid = s.active_comp_id().unwrap();
            let img = s.render(cid, Tick::from_seconds_f64(0.2), crate::render::RenderOpts { scale: 0.25, ..Default::default() });
            assert!(img.data.iter().all(|px| px.iter().all(|c| c.is_finite())), "{id} {params}: renders finite pixels");
            s.execute("edit.undo", json!({})).unwrap();
            assert_eq!(*s.project, *before, "{id} {params}: one undo step restores the project");
        }
        s.execute("edit.clear", json!({"layers": [target]})).unwrap();
    }
}

#[test]
fn custom_presets_live_in_the_project_and_apply_like_the_rest() {
    let (mut s, solid) = session();
    assert!(!serde_json::to_string(&*s.project).unwrap().contains("custom_presets"));
    assert!(s.execute("presets.saveCustom", json!({"layer": solid, "name": "Nothing"})).is_err(), "nothing animated to save");
    s.execute("time.set", json!({"time": 2.0})).unwrap();
    s.execute("presets.apply", json!({"layers": [solid], "preset": slide()})).unwrap();
    s.execute("presets.apply", json!({"layers": [solid], "preset": "wipeInFromLeft"})).unwrap();
    let saved = s.execute("presets.saveCustom", json!({"layer": solid, "name": "My Slide", "tags": ["mine"], "description": "Slide with a wipe"})).unwrap();
    let id = saved["id"].as_str().unwrap().to_string();
    assert!(s.execute("presets.saveCustom", json!({"layer": solid, "name": "my slide"})).is_err(), "names are unique");
    assert!(s.execute("presets.saveCustom", json!({"layer": solid, "name": "Typewriter"})).is_err(), "and don't shadow the library");
    let listed = s.execute("presets.list", json!({"category": "Custom"})).unwrap();
    assert_eq!(listed.as_array().unwrap().len(), 1);
    assert_eq!((&listed[0]["id"], &listed[0]["name"], &listed[0]["source"], &listed[0]["tags"]), (&json!(id), &json!("My Slide"), &json!("custom"), &json!(["mine"])));
    assert!(serde_json::to_string(&*s.project).unwrap().contains("custom_presets"), "it travels with the project");

    let other = new_solid(&mut s, "Other");
    s.execute("time.set", json!({"time": 5.0})).unwrap();
    for by in [json!(id), json!("My Slide")] {
        s.execute("presets.apply", json!({"layers": [other], "preset": by})).unwrap();
        assert_eq!(key_times(&s, other, "transform/position"), [5.0, 5.5], "keys land at the current time");
        let (src, dst) = (layer(&s, solid), layer(&s, other));
        let (sd, dd) = (&src.props.prop("transform/position").unwrap().drivers, &dst.props.prop("transform/position").unwrap().drivers);
        assert_eq!(dd.len(), 1);
        assert_eq!(dd[0].kind, sd[0].kind);
        assert_ne!(dd[0].uid, sd[0].uid, "the copy has its own driver id");
        assert_eq!(dst.effects().unwrap().groups().count(), 1, "the effect comes along");
        s.execute("edit.undo", json!({})).unwrap();
        assert!(key_times(&s, other, "transform/position").is_empty());
    }
    assert!(matches!(layer(&s, other).props.prop("transform/position").unwrap().value, KV::Vec3(_)));
    s.execute("presets.deleteCustom", json!({"preset": id})).unwrap();
    assert!(s.execute("presets.list", json!({"category": "Custom"})).unwrap().as_array().unwrap().is_empty());
    assert!(s.execute("presets.deleteCustom", json!({"preset": id})).is_err());
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(s.execute("presets.list", json!({"category": "Custom"})).unwrap().as_array().unwrap().len(), 1, "deleting is undoable");
}

#[test]
fn pro_workflows_behind_subject_energy_beam_reframe_and_trails() {
    let (mut s, bg) = session();
    let txt = s.execute("layer.newText", json!({"text": "HELLO", "size": 60})).unwrap()["layer"].as_u64().unwrap();

    // 1. Place text behind subject (duplicates foreground on top with Object Matte + Light Wrap)
    let placed = s.execute("mask.placeBehindSubject", json!({"foreground": bg, "element": txt, "lightWrap": true})).unwrap();
    let subj = placed["subjectLayer"].as_u64().unwrap();
    assert!(placed["matteEffect"].as_u64().is_some());
    assert!(placed["lightWrapEffect"].as_u64().is_some());
    let order: Vec<u64> = s.active_comp().unwrap().layers.iter().map(|l| l.id.0).collect();
    assert_eq!(order, vec![subj, txt, bg], "stack order: Subject Matte > Text > Background");

    // 2. Auto-wired Energy Beam overlay tracing the text layer
    let beam = s.execute("effect.addEnergyBeam", json!({"textLayer": txt, "preset": "neon", "glowColor": "#00e5ff"})).unwrap();
    let beam_layer = beam["layer"].as_u64().unwrap();
    assert_ne!(beam_layer, txt, "creates dedicated overlay solid above textLayer");
    assert!(beam["effect"].as_u64().is_some());

    // 3. Reframe 360 virtual camera on background
    let rf = s.execute("effect.addReframe360", json!({"layer": bg, "pan": 45.0, "zoom": 110.0, "lensCurve": 35.0})).unwrap();
    assert!(rf["effect"].as_u64().is_some());

    // 4. Motion ribbon trail + followLeader
    let ribbon = s.execute("trail.addMotionRibbon", json!({"layer": txt, "count": 3, "delayStep": 0.05})).unwrap();
    assert_eq!(ribbon["trails"].as_array().unwrap().len(), 3);
    let f1 = new_solid(&mut s, "Follower");
    let fl = s.execute("rig.followLeader", json!({"leader": txt, "followers": [f1], "delay": 0.1, "spring": true})).unwrap();
    assert_eq!(fl["followers"], json!([f1]));
}
