//! Property drivers through the renderer: the ones that need other properties or layers (Look
//! At, Squash and Stretch) and the cache seeing a driven property as changing over time.

use effectcraft_keyframe::driver::{Driver, DriverKind, LookAt, Orbit, SquashStretch};
use effectcraft_keyframe::{Keyframe, Value};
use effectcraft_time::Tick;

use super::{setup, solid};
use crate::eval::EvalCtx;
use crate::{NoFootage, RenderOpts, Renderer};

fn s(x: f64) -> Tick {
    Tick::from_seconds_f64(x)
}

#[test]
fn look_at_turns_rotation_towards_the_target_layer() {
    let (mut p, cid, comp) = setup();
    let mut a = solid(&mut p, &comp, [1.0, 0.0, 0.0], 20, 20);
    let mut b = solid(&mut p, &comp, [0.0, 1.0, 0.0], 20, 20);
    a.props.prop_mut("transform/position").unwrap().value = Value::Vec3([50.0, 50.0, 0.0]);
    let bp = b.props.prop_mut("transform/position").unwrap();
    bp.keys = vec![Keyframe::new(s(0.0), Value::Vec3([150.0, 50.0, 0.0])), Keyframe::new(s(1.0), Value::Vec3([50.0, 150.0, 0.0]))];
    let rot = a.props.prop_mut("transform/rotation").unwrap();
    rot.value = Value::Scalar(5.0);
    rot.drivers.push(Driver::new(9001, DriverKind::LookAt(LookAt { target: Some(b.id.0), offset: 10.0 })));
    let (aid, missing) = (a.id, b.id.0 + 999);
    let c = p.comp_mut(cid).unwrap();
    c.layers.push(a);
    c.layers.push(b);
    let angle = |p: &effectcraft_project::Project, t: f64| {
        let comp = p.comp(cid).unwrap();
        let l = comp.layer(aid).unwrap();
        EvalCtx::new(p, cid, comp, s(t)).value(l, l.props.prop("transform/rotation").unwrap()).as_f64()
    };
    assert!((angle(&p, 0.0) - 15.0).abs() < 1e-9, "target to the right: {}", angle(&p, 0.0));
    assert!((angle(&p, 1.0) - 105.0).abs() < 1e-9, "target below: {}", angle(&p, 1.0));
    // A target that is gone leaves the keyframed rotation.
    let l = p.comp_mut(cid).unwrap().layer_mut(aid).unwrap();
    l.props.prop_mut("transform/rotation").unwrap().drivers[0].kind = DriverKind::LookAt(LookAt { target: Some(missing), offset: 10.0 });
    assert_eq!(angle(&p, 0.5), 5.0);
}

#[test]
fn squash_and_stretch_follows_the_layer_speed_and_keeps_the_area() {
    let (mut p, cid, comp) = setup();
    let mut l = solid(&mut p, &comp, [1.0, 1.0, 1.0], 20, 20);
    l.props.prop_mut("transform/position").unwrap().keys =
        vec![Keyframe::new(s(0.0), Value::Vec3([0.0, 50.0, 0.0])), Keyframe::new(s(0.5), Value::Vec3([200.0, 50.0, 0.0]))];
    l.props.prop_mut("transform/scale").unwrap().drivers.push(Driver::new(9002, DriverKind::SquashStretch(SquashStretch { amount: 0.5, max: 0.4 })));
    let id = l.id;
    p.comp_mut(cid).unwrap().layers.push(l);
    let scale = |t: f64| {
        let comp = p.comp(cid).unwrap();
        let l = comp.layer(id).unwrap();
        EvalCtx::new(&p, cid, comp, s(t)).value(l, l.props.prop("transform/scale").unwrap()).as_vec3()
    };
    // 400 px/s along X: 0.5 per 1000 px/s is a 20 % stretch.
    let moving = scale(0.25);
    assert!((moving[0] - 120.0).abs() < 0.01 && (moving[1] - 100.0 / 1.2).abs() < 0.01, "{moving:?}");
    assert!((moving[0] * moving[1] - 10_000.0).abs() < 1.0, "the area is kept");
    assert_eq!(scale(1.5), [100.0, 100.0, 100.0], "at rest nothing stretches");
}

/// A property with no keyframes and no expression still changes over time when a driver moves
/// it: the renderer's caches must not serve the first frame again.
#[test]
fn a_driven_layer_without_keys_moves_between_cached_frames() {
    let (mut p, cid, comp) = setup();
    let mut l = solid(&mut p, &comp, [1.0, 1.0, 1.0], 20, 20);
    let pos = l.props.prop_mut("transform/position").unwrap();
    pos.value = Value::Vec3([100.0, 50.0, 0.0]);
    pos.drivers.push(Driver::new(9003, DriverKind::Orbit(Orbit { radius: 40.0, rate: 1.0, ..Orbit::default() })));
    p.comp_mut(cid).unwrap().layers.push(l);
    let r = Renderer::new(&p, &NoFootage, RenderOpts::default());
    let (a, b) = (r.comp_frame(cid, s(0.0)), r.comp_frame(cid, s(0.5)));
    assert!(a.get(140, 50)[3] > 0.99 && a.get(60, 50)[3] < 0.01, "starts on the right of the centre");
    assert!(b.get(60, 50)[3] > 0.99 && b.get(140, 50)[3] < 0.01, "half a turn later it is on the left");
}

/// An Essential Property override of a collapsed precomp replaces a property's value and keys, not
/// its drivers: the overridden value is driven as the property's own would be.
#[test]
fn an_essential_property_override_keeps_the_target_drivers() {
    let (mut p, cid, comp) = setup();
    let mut l = solid(&mut p, &comp, [1.0, 1.0, 1.0], 20, 20);
    let pos = l.props.prop_mut("transform/position").unwrap();
    pos.value = Value::Vec3([100.0, 50.0, 0.0]);
    pos.drivers.push(Driver::new(9004, DriverKind::Orbit(Orbit { radius: 40.0, rate: 1.0, ..Orbit::default() })));
    let id = l.id;
    p.comp_mut(cid).unwrap().layers.push(l);
    let comp = p.comp(cid).unwrap();
    let l = comp.layer(id).unwrap();
    let pos = l.props.prop("transform/position").unwrap();
    let keys = vec![Keyframe::new(s(0.0), Value::Vec3([20.0, 30.0, 0.0])), Keyframe::new(s(1.0), Value::Vec3([60.0, 30.0, 0.0]))];
    for keys in [vec![], keys] {
        let over = [crate::PropertyOverride { layer: id, prop: pos.uid, value: Value::Vec3([20.0, 30.0, 0.0]), keys: keys.clone(), font: false }];
        // The same property with the override's value and keys as its own.
        let mut same = pos.clone();
        same.value = Value::Vec3([20.0, 30.0, 0.0]);
        same.keys = keys;
        for t in [0.0, 0.3, 0.5] {
            let ctx = EvalCtx { property_overrides: &over, ..EvalCtx::new(&p, cid, comp, s(t)) };
            let got = ctx.value(l, pos);
            assert_eq!(got, same.value_at(s(t)), "t={t}");
            assert_ne!(got, same.keyed_at(s(t)), "t={t}: the Orbit driver moves the overridden value");
            assert_eq!(over[0].value_at_layer_time(pos, s(t)), got, "t={t}");
        }
    }
}

/// Auto-Orient Along Path follows a Position that only a driver moves: on an Orbit the layer
/// turns with its circle.
#[test]
fn orient_along_path_follows_a_driven_position_without_keys() {
    let (mut p, cid, comp) = setup();
    let mut l = solid(&mut p, &comp, [1.0, 1.0, 1.0], 20, 20);
    l.auto_orient = effectcraft_project::AutoOrient::AlongPath;
    let pos = l.props.prop_mut("transform/position").unwrap();
    pos.value = Value::Vec3([100.0, 50.0, 0.0]);
    pos.drivers.push(Driver::new(9005, DriverKind::Orbit(Orbit { radius: 40.0, rate: 1.0, ..Orbit::default() })));
    let id = l.id;
    p.comp_mut(cid).unwrap().layers.push(l);
    let comp = p.comp(cid).unwrap();
    let l = comp.layer(id).unwrap();
    // The layer's x axis in the comp, and the direction its position travels in.
    let heading = |t: f64| {
        let x = EvalCtx::new(&p, cid, comp, s(t)).world_matrix(l).apply_vec(effectcraft_geom::vec3(1.0, 0.0, 0.0));
        [x.x, x.y]
    };
    let travel = |t: f64| {
        let at = |t: f64| EvalCtx::new(&p, cid, comp, s(t)).value(l, l.props.prop("transform/position").unwrap()).as_vec3();
        let (a, b) = (at(t - 0.005), at(t + 0.005));
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let len = dx.hypot(dy);
        [dx / len, dy / len]
    };
    for t in [0.1, 0.25, 0.5, 0.8] {
        let (h, d) = (heading(t), travel(t));
        assert!((h[0] - d[0]).abs() < 1e-3 && (h[1] - d[1]).abs() < 1e-3, "t={t}: heading {h:?}, travelling {d:?}");
    }
    // Half a turn later the layer heads the opposite way.
    let (a, b) = (heading(0.25), heading(0.75));
    assert!((a[0] + b[0]).abs() < 1e-3 && (a[1] + b[1]).abs() < 1e-3, "{a:?} vs {b:?}");
}
