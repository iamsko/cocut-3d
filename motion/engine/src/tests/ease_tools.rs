//! Ease and value tools: copy / paste easing and values between keys, named ease curves, the
//! quick influence slider, and continuous keys through `keys.setEase`.

use effectcraft_keyframe::{Interp, Value as KV, evaluate};
use effectcraft_project::{LayerId, Property};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use crate::Session;

const OPACITY: &str = "transform/opacity";
const ROTATION: &str = "transform/rotation";
const POSITION: &str = "transform/position";
const SCALE: &str = "transform/scale";

/// A 400×300 comp at 30 fps with one solid.
fn setup() -> (Session, u64) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "T", "width": 400, "height": 300, "frameRate": 30, "duration": 4})).unwrap();
    let r = s.execute("layer.newSolid", json!({"color": "#ffffff", "width": 100, "height": 100})).unwrap();
    (s, r["layer"].as_u64().unwrap())
}

fn prop(s: &Session, layer: u64, path: &str) -> Property {
    s.active_comp().unwrap().layer(LayerId(layer)).unwrap().props.prop(path).unwrap().clone()
}

/// Key `path` at the given (time, value) pairs.
fn animate(s: &mut Session, layer: u64, path: &str, keys: &[(f64, Value)]) {
    for (t, v) in keys {
        s.execute("prop.addKey", json!({"layer": layer, "path": path, "time": t, "value": v})).unwrap();
    }
}

/// The explicit `keys` list for keys of one property at `times`.
fn keys_of(layer: u64, path: &str, times: &[f64]) -> Value {
    json!(times.iter().map(|t| json!({"layer": layer, "path": path, "time": t})).collect::<Vec<_>>())
}

/// Progress of dimension 0 through segment `i` → `i + 1` at fraction `f` of its duration: 0 at
/// the first key's value, 1 at the second's.
fn progress(pr: &Property, i: usize, f: f64) -> f64 {
    let (a, b) = (&pr.keys[i], &pr.keys[i + 1]);
    let t = Tick(a.time.0 + ((b.time.0 - a.time.0) as f64 * f).round() as i64);
    let v = evaluate(&pr.keys, t, pr.spatial).unwrap().components()[0];
    let (va, vb) = (a.value.components()[0], b.value.components()[0]);
    (v - va) / (vb - va)
}

/// `y` at `x` of the cubic Bezier from (0, 0) to (1, 1) with inner control points `[x1, y1, x2, y2]`.
fn bezier_y(c: [f64; 4], x: f64) -> f64 {
    let b = |p1: f64, p2: f64, u: f64| 3.0 * (1.0 - u).powi(2) * u * p1 + 3.0 * (1.0 - u) * u * u * p2 + u.powi(3);
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..80 {
        let mid = (lo + hi) / 2.0;
        if b(c[0], c[2], mid) < x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    b(c[1], c[3], (lo + hi) / 2.0)
}

const CURVES: [(&str, Option<[f64; 4]>); 6] = [
    ("linear", None),
    ("smooth", Some([0.33, 0.0, 0.67, 1.0])),
    ("snappyOut", Some([0.2, 0.9, 0.3, 1.0])),
    ("expoOut", Some([0.16, 1.0, 0.3, 1.0])),
    ("quartInOut", Some([0.76, 0.0, 0.24, 1.0])),
    ("backOvershoot", Some([0.34, 1.56, 0.64, 1.0])),
];

#[test]
fn pasted_ease_keeps_values_and_matches_the_copied_curve_shape() {
    let (mut s, l) = setup();
    animate(&mut s, l, OPACITY, &[(0.0, json!(0)), (1.0, json!(100))]);
    animate(&mut s, l, ROTATION, &[(0.0, json!(30)), (2.0, json!(-60))]);
    animate(&mut s, l, POSITION, &[(0.0, json!([0, 150])), (1.0, json!([300, 150]))]);
    s.execute("keys.setEase", json!({"layer": l, "path": OPACITY, "time": 0.0, "side": "out", "speed": 20, "influence": 70})).unwrap();
    s.execute("keys.setEase", json!({"layer": l, "path": OPACITY, "time": 1.0, "side": "in", "speed": 250, "influence": 40})).unwrap();
    let source = prop(&s, l, OPACITY);

    let r = s.execute("keys.copyEase", json!({"keys": keys_of(l, OPACITY, &[0.0, 1.0])})).unwrap();
    assert_eq!(r["keys"], json!(2));
    let clip = s.state.ease_clipboard.clone();
    assert_eq!(clip.len(), 2);
    // 20 %/s over a 100 % change in one second is a fifth of the average speed.
    assert!((clip[0].out_ease[0].speed - 0.2).abs() < 1e-9 && (clip[0].out_ease[0].influence - 0.7).abs() < 1e-9, "{:?}", clip[0]);
    assert!((clip[1].in_ease[0].speed - 2.5).abs() < 1e-9 && (clip[1].in_ease[0].influence - 0.4).abs() < 1e-9, "{:?}", clip[1]);
    assert_eq!(prop(&s, l, OPACITY).keys, source.keys, "copying changes nothing");

    let before = prop(&s, l, ROTATION);
    let undo = s.history.undo.len();
    let r = s.execute("keys.pasteEase", json!({"keys": keys_of(l, ROTATION, &[0.0, 2.0])})).unwrap();
    assert_eq!(r["keys"], json!(2));
    assert_eq!(s.history.undo.len(), undo + 1, "one undo step");
    let after = prop(&s, l, ROTATION);
    for (a, b) in after.keys.iter().zip(&before.keys) {
        assert_eq!((a.time, &a.value), (b.time, &b.value), "values and times are untouched");
    }
    assert_eq!((after.keys[0].out_interp, after.keys[1].in_interp), (Interp::Bezier, Interp::Bezier));
    // A fifth of −90° in two seconds.
    assert!((after.keys[0].out_ease[0].speed + 9.0).abs() < 1e-9, "{:?}", after.keys[0].out_ease);
    for f in [0.1, 0.25, 0.5, 0.75, 0.9] {
        let (want, got) = (progress(&source, 0, f), progress(&after, 0, f));
        assert!((want - got).abs() < 1e-4, "at {f}: {want} vs {got}");
    }
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(prop(&s, l, ROTATION).keys, before.keys);

    // Onto a motion path: the speeds are along the path.
    let before = prop(&s, l, POSITION);
    s.execute("keys.pasteEase", json!({"keys": keys_of(l, POSITION, &[0.0, 1.0])})).unwrap();
    let after = prop(&s, l, POSITION);
    assert_eq!(after.keys.iter().map(|k| k.value.clone()).collect::<Vec<_>>(), before.keys.iter().map(|k| k.value.clone()).collect::<Vec<_>>());
    assert_eq!(after.keys[0].out_ease.len(), 1, "a spatial property has one ease entry");
    for f in [0.25, 0.5, 0.75] {
        let (want, got) = (progress(&source, 0, f), progress(&after, 0, f));
        assert!((want - got).abs() < 1e-3, "at {f}: {want} vs {got}");
    }
}

#[test]
fn a_single_copied_ease_repeats_over_all_target_keys() {
    let (mut s, l) = setup();
    animate(&mut s, l, OPACITY, &[(0.0, json!(0)), (1.0, json!(100))]);
    animate(&mut s, l, ROTATION, &[(0.0, json!(0)), (1.0, json!(45)), (2.0, json!(90))]);
    s.execute("keys.quickEase", json!({"in": 60, "out": 60, "keys": keys_of(l, OPACITY, &[0.0])})).unwrap();
    s.execute("keys.select", json!({"keys": keys_of(l, OPACITY, &[0.0])})).unwrap();
    s.execute("keys.copyEase", json!({})).unwrap();
    assert_eq!(s.state.ease_clipboard.len(), 1);
    s.execute("keys.select", json!({"keys": keys_of(l, ROTATION, &[0.0, 1.0, 2.0])})).unwrap();
    assert_eq!(s.execute("keys.pasteEase", json!({})).unwrap()["keys"], json!(3));
    for k in &prop(&s, l, ROTATION).keys {
        assert_eq!((k.in_interp, k.out_interp), (Interp::Bezier, Interp::Bezier));
        assert!((k.in_ease[0].influence - 0.6).abs() < 1e-9 && (k.out_ease[0].influence - 0.6).abs() < 1e-9);
        assert_eq!((k.in_ease[0].speed, k.out_ease[0].speed), (0.0, 0.0));
    }
}

#[test]
fn paste_commands_need_a_clipboard_and_keys() {
    let (mut s, l) = setup();
    animate(&mut s, l, ROTATION, &[(0.0, json!(0)), (1.0, json!(45))]);
    let before = prop(&s, l, ROTATION);
    let undo = s.history.undo.len();
    for cmd in ["keys.pasteEase", "keys.pasteValue"] {
        let e = s.execute(cmd, json!({"keys": keys_of(l, ROTATION, &[0.0])})).unwrap_err();
        assert!(e.to_string().contains("copied"), "{cmd}: {e}");
    }
    s.execute("keys.select", json!({"keys": []})).unwrap();
    for cmd in ["keys.copyEase", "keys.copyValue", "keys.pasteEase", "keys.pasteValue", "keys.easePreset", "keys.quickEase"] {
        assert!(s.execute(cmd, json!({"preset": "smooth", "in": 50})).is_err(), "{cmd} without keys");
    }
    assert_eq!(prop(&s, l, ROTATION).keys, before.keys);
    assert_eq!(s.history.undo.len(), undo);
}

#[test]
fn pasted_values_keep_the_easing_and_skip_other_kinds() {
    let (mut s, l) = setup();
    animate(&mut s, l, OPACITY, &[(0.0, json!(25)), (1.0, json!(75))]);
    animate(&mut s, l, ROTATION, &[(0.0, json!(10)), (1.0, json!(20)), (2.0, json!(30))]);
    animate(&mut s, l, SCALE, &[(0.0, json!([100, 100])), (1.0, json!([50, 50]))]);
    s.execute("keys.quickEase", json!({"in": 80, "out": 45, "keys": keys_of(l, ROTATION, &[0.0, 1.0, 2.0])})).unwrap();
    let before = prop(&s, l, ROTATION);

    assert_eq!(s.execute("keys.copyValue", json!({"keys": keys_of(l, OPACITY, &[0.0, 1.0])})).unwrap()["keys"], json!(2));
    s.execute("keys.select", json!({"keys": keys_of(l, ROTATION, &[0.0, 1.0, 2.0])})).unwrap();
    let undo = s.history.undo.len();
    let r = s.execute("keys.pasteValue", json!({})).unwrap();
    assert_eq!((r["keys"].clone(), r["skipped"].clone()), (json!(3), json!(0)));
    assert_eq!(s.history.undo.len(), undo + 1, "one undo step");
    let after = prop(&s, l, ROTATION);
    // The last copied value repeats.
    assert_eq!(after.keys.iter().map(|k| k.value.clone()).collect::<Vec<_>>(), vec![KV::Scalar(25.0), KV::Scalar(75.0), KV::Scalar(75.0)]);
    for (a, b) in after.keys.iter().zip(&before.keys) {
        assert_eq!((a.time, a.in_interp, a.out_interp, &a.in_ease, &a.out_ease), (b.time, b.in_interp, b.out_interp, &b.in_ease, &b.out_ease));
    }
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(prop(&s, l, ROTATION).keys, before.keys);

    // A number doesn't fit a 2D value: nothing to paste is an error that changes nothing.
    let scale = prop(&s, l, SCALE);
    let undo = s.history.undo.len();
    assert!(s.execute("keys.pasteValue", json!({"keys": keys_of(l, SCALE, &[0.0, 1.0])})).is_err());
    assert_eq!(prop(&s, l, SCALE).keys, scale.keys);
    assert_eq!(s.history.undo.len(), undo);
    // Mixed targets: the fitting key is pasted, the other counted.
    let mut mixed = keys_of(l, ROTATION, &[0.0]);
    mixed.as_array_mut().unwrap().extend(keys_of(l, SCALE, &[0.0]).as_array().unwrap().clone());
    let r = s.execute("keys.pasteValue", json!({"keys": mixed})).unwrap();
    assert_eq!((r["keys"].clone(), r["skipped"].clone()), (json!(1), json!(1)));
    assert_eq!(prop(&s, l, ROTATION).keys[0].value, KV::Scalar(25.0));
    assert_eq!(prop(&s, l, SCALE).keys, scale.keys);
}

#[test]
fn each_ease_preset_gives_its_curve_between_the_keys() {
    let (mut s, l) = setup();
    animate(&mut s, l, ROTATION, &[(0.0, json!(0)), (1.0, json!(90))]);
    let listed = s.execute("keys.easePresets", json!({})).unwrap();
    let listed = listed.as_array().unwrap().clone();
    assert_eq!(listed.len(), CURVES.len());
    for (id, curve) in CURVES {
        let entry = listed.iter().find(|x| x["id"] == id).unwrap_or_else(|| panic!("{id} is not listed"));
        assert!(entry["name"].as_str().is_some_and(|n| !n.is_empty()) && entry["description"].as_str().is_some_and(|d| !d.is_empty()), "{id}");
        let undo = s.history.undo.len();
        let r = s.execute("keys.easePreset", json!({"preset": id, "keys": keys_of(l, ROTATION, &[0.0, 1.0])})).unwrap_or_else(|e| panic!("{id}: {e}"));
        assert_eq!(r["segments"], json!(1), "{id}");
        assert!(s.history.undo.len() <= undo + 1, "{id}: at most one undo step");
        let pr = prop(&s, l, ROTATION);
        assert_eq!((pr.keys[0].value.clone(), pr.keys[1].value.clone()), (KV::Scalar(0.0), KV::Scalar(90.0)), "{id}");
        for f in [0.25, 0.5, 0.75] {
            let want = curve.map_or(f, |c| bezier_y(c, f));
            let got = progress(&pr, 0, f);
            assert!((want - got).abs() < 1e-3, "{id} at {f}: expected {want}, got {got}");
        }
    }
    assert!(s.execute("keys.easePreset", json!({"preset": "nope", "keys": keys_of(l, ROTATION, &[0.0, 1.0])})).is_err());
    // One key has no segment.
    assert!(s.execute("keys.easePreset", json!({"preset": "smooth", "keys": keys_of(l, ROTATION, &[0.0])})).is_err());
}

#[test]
fn back_overshoot_passes_the_target_and_is_one_undo_step() {
    let (mut s, l) = setup();
    animate(&mut s, l, ROTATION, &[(0.0, json!(0)), (1.0, json!(90)), (2.0, json!(0))]);
    let before = prop(&s, l, ROTATION);
    s.execute("keys.select", json!({"keys": keys_of(l, ROTATION, &[0.0, 1.0, 2.0])})).unwrap();
    let undo = s.history.undo.len();
    let r = s.execute("keys.easePreset", json!({"preset": "backOvershoot"})).unwrap();
    assert_eq!(r["segments"], json!(2));
    assert_eq!(s.history.undo.len(), undo + 1);
    let pr = prop(&s, l, ROTATION);
    let peak = (1..20).map(|i| progress(&pr, 0, f64::from(i) / 20.0)).fold(f64::MIN, f64::max);
    assert!(peak > 1.02, "the value passes the target: {peak}");
    let dip = (1..20).map(|i| progress(&pr, 1, f64::from(i) / 20.0)).fold(f64::MIN, f64::max);
    assert!(dip > 1.02, "so does the way back: {dip}");
    // Only the sides between the keys are shaped.
    assert_eq!((pr.keys[0].in_interp, pr.keys[2].out_interp), (before.keys[0].in_interp, before.keys[2].out_interp));
    assert_eq!((&pr.keys[0].in_ease, &pr.keys[2].out_ease), (&before.keys[0].in_ease, &before.keys[2].out_ease));
    for (a, b) in pr.keys.iter().zip(&before.keys) {
        assert_eq!((a.time, &a.value), (b.time, &b.value));
    }
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(prop(&s, l, ROTATION).keys, before.keys);
}

#[test]
fn quick_ease_sets_the_influence_in_one_undo_step() {
    let (mut s, l) = setup();
    animate(&mut s, l, SCALE, &[(0.0, json!([100, 100])), (1.0, json!([150, 120]))]);
    let before = prop(&s, l, SCALE);
    s.execute("keys.select", json!({"keys": keys_of(l, SCALE, &[0.0, 1.0])})).unwrap();
    let undo = s.history.undo.len();
    assert_eq!(s.execute("keys.quickEase", json!({"in": 80, "out": 20})).unwrap()["keys"], json!(2));
    assert_eq!(s.history.undo.len(), undo + 1);
    for k in &prop(&s, l, SCALE).keys {
        assert_eq!((k.in_interp, k.out_interp), (Interp::Bezier, Interp::Bezier));
        assert_eq!(k.in_ease.len(), k.value.dims(), "one entry per dimension");
        assert!(k.in_ease.iter().all(|e| e.speed == 0.0 && (e.influence - 0.8).abs() < 1e-9), "{:?}", k.in_ease);
        assert!(k.out_ease.iter().all(|e| e.speed == 0.0 && (e.influence - 0.2).abs() < 1e-9), "{:?}", k.out_ease);
    }
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(prop(&s, l, SCALE).keys, before.keys);

    // A slider drag: steps with one merge key are one undo step, and only the given side changes.
    let undo = s.history.undo.len();
    for out in [10, 40, 0] {
        s.execute("keys.quickEase", json!({"out": out, "merge": "drag"})).unwrap();
    }
    assert_eq!(s.history.undo.len(), undo + 1);
    let k = prop(&s, l, SCALE).keys[0].clone();
    assert!((k.out_ease[0].influence - 0.001).abs() < 1e-12, "clamped to 0.1 %: {:?}", k.out_ease);
    assert_eq!((k.in_interp, &k.in_ease), (before.keys[0].in_interp, &before.keys[0].in_ease));
    assert!(s.execute("keys.quickEase", json!({})).is_err(), "needs `in` or `out`");
}

#[test]
fn set_ease_makes_a_key_continuous_or_breaks_it() {
    let (mut s, l) = setup();
    animate(&mut s, l, OPACITY, &[(0.0, json!(0)), (1.0, json!(50)), (2.0, json!(0))]);
    s.execute("keys.setEase", json!({"layer": l, "path": OPACITY, "time": 1.0, "side": "out", "speed": 40, "influence": 50, "continuous": true})).unwrap();
    let k = prop(&s, l, OPACITY).keys[1].clone();
    assert!(k.continuous);
    assert_eq!((k.in_interp, k.out_interp), (Interp::Bezier, Interp::Bezier));
    assert_eq!((k.in_ease[0].speed, k.out_ease[0].speed), (40.0, 40.0), "both sides share the speed");
    // Without the flag the key stays as it is: the other side follows.
    s.execute("keys.setEase", json!({"layer": l, "path": OPACITY, "time": 1.0, "side": "in", "speed": 25})).unwrap();
    let k = prop(&s, l, OPACITY).keys[1].clone();
    assert!(k.continuous);
    assert_eq!((k.in_ease[0].speed, k.out_ease[0].speed), (25.0, 25.0));
    // Broken: the sides are independent again.
    s.execute("keys.setEase", json!({"layer": l, "path": OPACITY, "time": 1.0, "side": "out", "speed": 10, "continuous": false})).unwrap();
    let k = prop(&s, l, OPACITY).keys[1].clone();
    assert!(!k.continuous);
    assert_eq!((k.in_ease[0].speed, k.out_ease[0].speed), (25.0, 10.0));
}
