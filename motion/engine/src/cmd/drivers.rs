//! Property drivers: procedural motion that stacks on a property's keyframes without baking
//! anything (spring, bounce, wiggle, pendulum, orbit, pump, squash and stretch, look at).
//!
//! A driver is data on the property (`Property::drivers`), evaluated in closed form at render
//! time, so it follows later edits to the keyframes, reads the same at every frame rate and
//! is removed without a trace.

use effectcraft_keyframe::Value as KV;
use effectcraft_keyframe::driver::{Driver, DriverKind};
use effectcraft_project::build::Ids;
use effectcraft_project::{Comp, ItemId, LayerId, Project, Property, Uid};
use serde_json::{Map, Value, json};

use super::prop::prop_ref;
use super::{CommandSpec, bad, has_comp, has_layers, layer_mut, layers_p, resolve_effect_path, resolve_layer, str_p};
use crate::{EngineError, Result, Session, cmd, query};

/// A setting of a driver kind: name, default, what it means.
type Setting = (&'static str, fn() -> Value, &'static str);

/// A kind as the commands name it: `kind`, the stored kind, the settings an alias starts from,
/// what it does.
struct Kind {
    name: &'static str,
    stored: &'static str,
    preset: &'static [(&'static str, f64)],
    about: &'static str,
    settings: &'static [Setting],
}

const SPRING: &[Setting] = &[
    ("frequency", || json!(3.0), "oscillations per second"),
    ("damping", || json!(0.35), "0.02 (rings long) to 1 (no overshoot)"),
    ("amount", || json!(1.0), "strength of the reaction; negative reverses it"),
];
const AXES: Setting = ("axes", || json!([1.0, 1.0, 1.0]), "share of the motion each dimension gets, [x, y, z]");

const KINDS: &[Kind] = &[
    Kind { name: "spring", stored: "spring", preset: &[], about: "Carries the momentum of the keyframed motion: overshoots where the keys stop, lags where they start.", settings: SPRING },
    Kind {
        name: "overshoot",
        stored: "spring",
        preset: &[("damping", 0.2), ("frequency", 2.5)],
        about: "A lively spring that swings well past the last keyframe before settling.",
        settings: SPRING,
    },
    Kind {
        name: "inertia",
        stored: "spring",
        preset: &[("damping", 1.0), ("frequency", 1.5)],
        about: "A fully damped spring: the value glides past the keyframe and eases back, with no ringing.",
        settings: SPRING,
    },
    Kind {
        name: "bounce",
        stored: "bounce",
        preset: &[],
        about: "Bounces back off the keyframe it arrives at, like a ball on a floor.",
        settings: &[
            ("elasticity", || json!(0.55), "share of the speed each bounce keeps, 0.05 to 0.95"),
            ("period", || json!(0.35), "seconds the first bounce lasts"),
            ("amount", || json!(1.0), "height of the bounces"),
        ],
    },
    Kind {
        name: "wiggle",
        stored: "wiggle",
        preset: &[],
        about: "Smooth random motion around the keyframed value.",
        settings: &[
            ("frequency", || json!(2.0), "wiggles per second"),
            ("amplitude", || json!(20.0), "largest distance from the keyframed value"),
            ("octaves", || json!(1), "layers of finer detail, 1 to 4"),
            ("seed", || json!(0), "another seed, another motion"),
            AXES,
        ],
    },
    Kind {
        name: "pendulum",
        stored: "pendulum",
        preset: &[],
        about: "A swing that dies out.",
        settings: &[
            ("amplitude", || json!(20.0), "size of the swing"),
            ("frequency", || json!(1.0), "swings per second"),
            ("decay", || json!(0.0), "how fast it dies out, per second; 0 swings forever"),
            ("phase", || json!(0.0), "degrees"),
            ("start", || json!(0.0), "layer time the swing starts at, seconds"),
            ("axes", || json!([1.0, 0.0, 0.0]), "share of the swing each dimension gets, [x, y, z]"),
        ],
    },
    Kind {
        name: "orbit",
        stored: "orbit",
        preset: &[],
        about: "Circles around the keyframed point.",
        settings: &[
            ("radius", || json!(50.0), "radius of the circle"),
            ("rate", || json!(0.25), "turns per second; negative turns the other way"),
            ("phase", || json!(0.0), "degrees"),
            ("plane", || json!("xy"), "xy, xz or yz"),
        ],
    },
    Kind {
        name: "pump",
        stored: "pump",
        preset: &[],
        about: "A beat: the value is multiplied up on every beat and falls back before the next.",
        settings: &[
            ("bpm", || json!(120.0), "beats per minute"),
            ("amount", || json!(0.1), "share added on the beat (0.1 is +10 %)"),
            ("decay", || json!(6.0), "how fast it falls back, per second"),
            ("offset", || json!(0.0), "layer time of the first beat, seconds"),
        ],
    },
    Kind {
        name: "squashStretch",
        stored: "squashStretch",
        preset: &[],
        about: "On Scale: stretches along the layer's motion and squashes across it, by its speed.",
        settings: &[("amount", || json!(0.3), "stretch per 1000 units/second of speed"), ("max", || json!(0.5), "largest stretch (0.5 is +50 %)")],
    },
    Kind {
        name: "lookAt",
        stored: "lookAt",
        preset: &[],
        about: "On Rotation: turns towards another layer.",
        settings: &[("target", || Value::Null, "the layer to look at: id, \"#n\" or name (required)"), ("offset", || json!(0.0), "degrees added to the angle")],
    },
];

fn kind_named(name: &str) -> Option<&'static Kind> {
    KINDS.iter().find(|k| k.name.eq_ignore_ascii_case(name))
}

/// The settings of `kind` that `p` gives, as they are stored. `target` is resolved to a layer id.
fn settings(kind: &Kind, p: &Value, comp: &Comp, cmd: &str) -> Result<Map<String, Value>> {
    let mut out = Map::new();
    for (name, _, _) in kind.settings {
        let Some(v) = p.get(*name).filter(|v| !v.is_null()) else { continue };
        let v = match *name {
            "target" => json!(resolve_layer(comp, v).ok_or_else(|| bad(cmd, format!("no layer {v} to look at")))?.0),
            _ => v.clone(),
        };
        out.insert((*name).to_string(), v);
    }
    Ok(out)
}

/// Build a validated [`Driver`] from a preset JSON object `{kind, ...settings}` using `uid`.
pub(super) fn from_spec(spec: &Value, uid: Uid, comp: &Comp, cmd: &str) -> Result<Driver> {
    let name = spec.get("kind").and_then(Value::as_str).ok_or_else(|| bad(cmd, "driver spec requires `kind`"))?;
    let kind = kind_named(name).ok_or_else(|| bad(cmd, format!("unknown driver kind `{name}`")))?;
    let fields = settings(kind, spec, comp, cmd)?;
    build(kind, uid, &fields, cmd)
}

/// A driver of `kind` with `fields` over its defaults.
fn build(kind: &Kind, uid: Uid, fields: &Map<String, Value>, cmd: &str) -> Result<Driver> {
    let mut obj = Map::new();
    obj.insert("uid".into(), json!(uid));
    obj.insert("kind".into(), json!(kind.stored));
    for (k, v) in kind.preset {
        obj.insert((*k).to_string(), json!(v));
    }
    obj.extend(fields.clone());
    let d: Driver = serde_json::from_value(Value::Object(obj)).map_err(|e| bad(cmd, format!("{} driver: {e}", kind.name)))?;
    check(&d, cmd)?;
    Ok(d)
}

/// Numbers that can be saved, and a target for Look At.
fn check(d: &Driver, cmd: &str) -> Result<()> {
    let j = serde_json::to_value(d).unwrap_or_default();
    let finite = |v: &Value| v.as_f64().is_none_or(f64::is_finite) && v.as_array().is_none_or(|a| a.iter().all(|x| x.as_f64().is_some_and(f64::is_finite)));
    if !j.as_object().is_some_and(|o| o.values().all(finite)) {
        return Err(bad(cmd, "driver settings must be finite numbers"));
    }
    match &d.kind {
        DriverKind::LookAt(l) if l.target.is_none() => Err(bad(cmd, "a lookAt driver needs a `target` layer")),
        DriverKind::Unknown => Err(bad(cmd, "unknown driver kind")),
        _ => Ok(()),
    }
}

/// Can `pr` take a driver of this kind?
fn fits(pr: &Property, d: &Driver, cmd: &str) -> Result<()> {
    let numeric = matches!(pr.value, KV::Scalar(_) | KV::Vec2(_) | KV::Vec3(_)) && !pr.static_only && !pr.hold_only;
    let ok = match &d.kind {
        DriverKind::LookAt(_) => numeric && matches!(pr.value, KV::Scalar(_)),
        DriverKind::SquashStretch(_) => numeric && !matches!(pr.value, KV::Scalar(_)),
        _ => numeric,
    };
    if ok {
        return Ok(());
    }
    Err(bad(
        cmd,
        match &d.kind {
            DriverKind::LookAt(_) => format!("a lookAt driver goes on a rotation (one number); {} is not", pr.name),
            DriverKind::SquashStretch(_) => format!("a squashStretch driver goes on a scale; {} is not", pr.name),
            _ => format!("{} can't be driven: drivers move numbers, points and 3D points that can be keyframed", pr.name),
        },
    ))
}

/// The properties a command addresses: `prop` (uid) or `path` on `layer`, or `path` on each of
/// `layers` / the selected layers.
fn targets(s: &Session, p: &Value, cmd: &str, default_path: Option<&str>) -> Result<(ItemId, Vec<(LayerId, Uid)>)> {
    if p.get("prop").is_some() {
        let (cid, lid, uid) = prop_ref(s, p, cmd)?;
        return Ok((cid, vec![(lid, uid)]));
    }
    let path = str_p(p, "path").or(default_path).ok_or_else(|| bad(cmd, "missing `path` (e.g. transform/position) or `prop` uid"))?;
    let (cid, lids) = layers_p(s, p)?;
    if lids.is_empty() {
        return Err(bad(cmd, "select a layer"));
    }
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let mut out = Vec::new();
    for lid in lids {
        let l = comp.layer(lid).ok_or(EngineError::NoComp)?;
        let pr = l.props.prop(&resolve_effect_path(l, path)).ok_or_else(|| bad(cmd, format!("layer {} has no property `{path}`", l.name)))?;
        out.push((lid, pr.uid));
    }
    Ok((cid, out))
}

fn prop_mut<'a>(proj: &'a mut Project, cid: ItemId, lid: LayerId, uid: Uid, cmd: &str) -> Result<&'a mut Property> {
    layer_mut(proj, cid, lid)?.props.find_mut(uid).ok_or_else(|| bad(cmd, "property vanished"))
}

/// Add a driver of `kind` with `fields` to every target, as one undo step.
fn add_to(s: &mut Session, cid: ItemId, at: &[(LayerId, Uid)], kind: &'static Kind, fields: &Map<String, Value>, cmd: &'static str) -> Result<Value> {
    let label = format!("Add {} Driver", title(kind.name));
    let added = s.edit(&label, None, |proj, _| {
        let mut next = proj.next_id;
        let mut added = Vec::new();
        for (lid, uid) in at {
            let d = build(kind, Ids(&mut next).alloc(), fields, cmd)?;
            if let DriverKind::LookAt(l) = &d.kind
                && l.target == Some(lid.0)
            {
                return Err(bad(cmd, "a layer can't look at itself"));
            }
            let pr = prop_mut(proj, cid, *lid, *uid, cmd)?;
            fits(pr, &d, cmd)?;
            added.push(json!({"layer": lid.0, "prop": uid, "driver": d.uid, "kind": d.kind.tag()}));
            pr.drivers.push(d);
        }
        proj.next_id = next;
        Ok(added)
    })?;
    Ok(json!({"drivers": added}))
}

fn title(kind: &str) -> String {
    let mut out = String::new();
    for (i, c) in kind.chars().enumerate() {
        if i == 0 {
            out.extend(c.to_uppercase());
        } else {
            if c.is_uppercase() {
                out.push(' ');
            }
            out.push(c);
        }
    }
    out
}

/// `prop.addDriver`: stack a driver on a property.
fn add(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "prop.addDriver";
    let name = str_p(p, "kind").ok_or_else(|| bad(C, "missing `kind` (see prop.driverKinds)"))?;
    let kind = kind_named(name).ok_or_else(|| bad(C, format!("no driver kind `{name}` (see prop.driverKinds)")))?;
    let (cid, at) = targets(s, p, C, None)?;
    let fields = settings(kind, p, s.project.comp(cid).ok_or(EngineError::NoComp)?, C)?;
    add_to(s, cid, &at, kind, &fields, C)
}

/// `rig.addSpringDriver`: a spring on Position (or `path`) of the layers, by style or numbers.
fn add_spring(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "rig.addSpringDriver";
    let style: &[(&str, f64)] = match str_p(p, "style") {
        None => &[],
        Some("gentle") => &[("frequency", 1.6), ("damping", 0.6)],
        Some("bouncy") => &[("frequency", 3.0), ("damping", 0.18)],
        Some("snappy") => &[("frequency", 5.0), ("damping", 0.45)],
        Some("heavy") => &[("frequency", 1.2), ("damping", 0.85)],
        Some(other) => return Err(bad(C, format!("no spring style `{other}`: gentle, bouncy, snappy or heavy"))),
    };
    let kind = &KINDS[0];
    let (cid, at) = targets(s, p, C, Some("transform/position"))?;
    let mut fields: Map<String, Value> = style.iter().map(|(k, v)| ((*k).to_string(), json!(v))).collect();
    fields.extend(settings(kind, p, s.project.comp(cid).ok_or(EngineError::NoComp)?, C)?);
    add_to(s, cid, &at, kind, &fields, C)
}

fn driver_json(d: &Driver) -> Value {
    let mut j = serde_json::to_value(d).unwrap_or_default();
    j["enabled"] = json!(d.enabled);
    j
}

/// The driver stack of a property, as `prop.drivers` and `prop.get` report it.
pub(super) fn stack_json(pr: &Property) -> Value {
    Value::Array(pr.drivers.iter().map(driver_json).collect())
}

/// `prop.drivers`: the stack of one property.
fn list(s: &mut Session, p: &Value) -> Result<Value> {
    let (cid, lid, uid) = prop_ref(s, p, "prop.drivers")?;
    let pr = s.project.comp(cid).and_then(|c| c.layer(lid)).and_then(|l| l.props.find(uid)).ok_or(EngineError::NoComp)?;
    Ok(stack_json(pr))
}

/// `prop.setDriver`: change settings of one driver, or turn it on or off.
fn set(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "prop.setDriver";
    let (cid, lid, uid) = prop_ref(s, p, C)?;
    let want = p.get("driver").and_then(Value::as_u64).ok_or_else(|| bad(C, "missing `driver` id (see prop.drivers)"))?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let old = comp.layer(lid).and_then(|l| l.props.find(uid)).and_then(|pr| pr.drivers.iter().find(|d| d.uid == want)).ok_or_else(|| bad(C, format!("no driver {want} on this property")))?;
    let kind = kind_named(old.kind.tag()).ok_or_else(|| bad(C, "this driver was made by a newer version and can't be changed here"))?;
    let fields = settings(kind, p, comp, C)?;
    let enabled = p.get("enabled").and_then(Value::as_bool);
    if fields.is_empty() && enabled.is_none() {
        return Err(bad(C, "give a setting to change, or `enabled`"));
    }
    let mut obj = serde_json::to_value(old).unwrap_or_default();
    if let Some(o) = obj.as_object_mut() {
        o.extend(fields);
    }
    let mut new: Driver = serde_json::from_value(obj).map_err(|e| bad(C, format!("{} driver: {e}", kind.name)))?;
    new.enabled = enabled.unwrap_or(old.enabled);
    check(&new, C)?;
    if matches!(&new.kind, DriverKind::LookAt(l) if l.target == Some(lid.0)) {
        return Err(bad(C, "a layer can't look at itself"));
    }
    let out = driver_json(&new);
    s.edit("Change Driver", None, |proj, _| {
        let pr = prop_mut(proj, cid, lid, uid, C)?;
        let slot = pr.drivers.iter_mut().find(|d| d.uid == want).ok_or_else(|| bad(C, "driver vanished"))?;
        *slot = new;
        Ok(())
    })?;
    Ok(out)
}

/// `prop.removeDriver`: remove one driver, or every driver of the property.
fn remove(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "prop.removeDriver";
    let (cid, at) = targets(s, p, C, None)?;
    let want = p.get("driver").and_then(Value::as_u64);
    let removed = s.edit("Remove Driver", None, |proj, _| {
        let mut n = 0;
        for (lid, uid) in &at {
            let pr = prop_mut(proj, cid, *lid, *uid, C)?;
            let before = pr.drivers.len();
            pr.drivers.retain(|d| want.is_some_and(|w| d.uid != w));
            n += before - pr.drivers.len();
        }
        if n == 0 {
            return Err(bad(C, want.map_or("no drivers to remove".to_string(), |w| format!("no driver {w} on this property"))));
        }
        Ok(n)
    })?;
    Ok(json!({"removed": removed}))
}

/// `prop.driverKinds`: what can be added, with each setting's default.
fn kinds(_: &mut Session, _: &Value) -> Result<Value> {
    Ok(Value::Array(
        KINDS
            .iter()
            .map(|k| {
                let settings: Map<String, Value> = k
                    .settings
                    .iter()
                    .map(|(name, default, about)| {
                        let default = k.preset.iter().find(|(n, _)| n == name).map_or_else(default, |(_, v)| json!(v));
                        ((*name).to_string(), json!({"default": default, "description": about}))
                    })
                    .collect();
                json!({"kind": k.name, "description": k.about, "settings": settings})
            })
            .collect(),
    ))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "prop.addDriver",
            "Add Driver",
            [],
            None,
            "{layer?, layers?, path|prop, kind: spring|overshoot|inertia|bounce|wiggle|pendulum|orbit|pump|squashStretch|lookAt (see prop.driverKinds), frequency?, damping?, amount?, elasticity?, period?, amplitude?, octaves?, seed?, axes?, decay?, phase?, start?, radius?, rate?, plane?, bpm?, offset?, max?, target?}",
            has_comp,
            add
        ),
        cmd!(
            "prop.setDriver",
            "Change Driver",
            [],
            None,
            "{layer?, path|prop, driver: id (see prop.drivers), enabled?, frequency?, damping?, amount?, elasticity?, period?, amplitude?, octaves?, seed?, axes?, decay?, phase?, start?, radius?, rate?, plane?, bpm?, offset?, max?, target?}",
            has_comp,
            set
        ),
        cmd!("prop.removeDriver", "Remove Driver", [], None, "{layer?, layers?, path|prop, driver?: id (all drivers of the property when omitted)}", has_comp, remove),
        query!("prop.drivers", "Property Drivers", "{layer?, path|prop}", list),
        query!("prop.driverKinds", "Driver Kinds", "{}", kinds),
        cmd!(
            "rig.addSpringDriver",
            "Add Spring",
            [],
            None,
            "{layers?, layer?, path? (default transform/position), style?: gentle|bouncy|snappy|heavy, frequency?, damping?, amount?}",
            has_layers,
            add_spring
        ),
    ]
}
