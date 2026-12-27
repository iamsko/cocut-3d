//! Animation preset library (`presets.list`, `presets.apply`, `presets.saveCustom`,
//! `presets.deleteCustom`, plus legacy aliases `anim.builtinPresets` and
//! `anim.applyBuiltinPreset`).
//!
//! Combines built-in presets (Transitions, Backgrounds, Behaviors, Text, Kinetic Text, Camera,
//! Motion Graphics, Looks) with project-saved custom presets (`project.custom_presets`).
//! Supports formula parameters (`preset_params`), `inOrOut` reversal, `delay` & multi-layer
//! `stagger`, relative keyframes (`relative: true | "scale"`), non-destructive property drivers,
//! and text animators — all in one undo step.

use effectcraft_keyframe::Keyframe;
use effectcraft_project::build::Ids;
use effectcraft_project::{Comp, Expression, LayerSource, Node, ParamUi, PropGroup, Property, Value as KV};
use effectcraft_time::Tick;
use serde_json::{Map, Value, json};

use super::text_anim::json_value;
use super::{CommandSpec, bad, f_p, has_comp, has_layers, layer_mut, layer_p, layers_p, preset_params, str_p};
use crate::{EngineError, Result, Session, cmd, query};

/// Transition presets (`presets/transitions.json`).
pub const TRANSITIONS_JSON: &str = include_str!("../../presets/transitions.json");

/// Background presets (`presets/backgrounds.json`).
pub const BACKGROUNDS_JSON: &str = include_str!("../../presets/backgrounds.json");

/// Behavior presets (`presets/behaviors.json`).
pub const BEHAVIORS_JSON: &str = include_str!("../../presets/behaviors.json");

/// Parameterized pro motion presets (`presets/pro_motion.json`).
pub const PRO_MOTION_JSON: &str = include_str!("../../presets/pro_motion.json");

/// Keys per animated property, so a hostile inline preset can't allocate without bound.
const MAX_KEYS: usize = 256;
/// Longest expression text an inline preset may carry.
const MAX_EXPR: usize = 4096;

fn builtin_presets() -> Vec<Value> {
    let mut out: Vec<Value> = [TRANSITIONS_JSON, BACKGROUNDS_JSON, BEHAVIORS_JSON, PRO_MOTION_JSON]
        .iter()
        .flat_map(|src| serde_json::from_str::<Value>(src).ok().and_then(|v| v.get("presets").and_then(Value::as_array).cloned()).unwrap_or_default())
        .collect();
    for tp in super::text_anim::raw_presets() {
        let mut p = tp.clone();
        if let Some(o) = p.as_object_mut() {
            o.entry("category").or_insert_with(|| json!("Text"));
            o.entry("requires").or_insert_with(|| json!("text"));
        }
        out.push(p);
    }
    out
}

fn text<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

/// (id, name, category) of every built-in animation preset, in library order.
pub fn preset_names() -> Vec<(String, String, String)> {
    builtin_presets()
        .iter()
        .filter_map(|p| Some((text(p, "id")?.to_string(), text(p, "name")?.to_string(), text(p, "category").unwrap_or("Transitions").to_string())))
        .collect()
}

fn find_preset(s: &Session, want: &str) -> Option<Value> {
    s.project
        .custom_presets
        .iter()
        .find(|x| text(x, "id") == Some(want) || text(x, "name").is_some_and(|n| n.eq_ignore_ascii_case(want)))
        .cloned()
        .or_else(|| {
            builtin_presets()
                .into_iter()
                .find(|x| text(x, "id") == Some(want) || text(x, "name").is_some_and(|n| n.eq_ignore_ascii_case(want)))
        })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Relative {
    None,
    Offset,
    Scale,
}

fn apply_relative(val: KV, base: &KV, rel: Relative) -> KV {
    match rel {
        Relative::None => val,
        Relative::Offset => {
            let bc = base.components();
            let vc = val.components();
            if bc.len() == vc.len() && !bc.is_empty() {
                let sum: Vec<f64> = bc.iter().zip(&vc).map(|(a, b)| a + b).collect();
                base.with_components(&sum)
            } else {
                val
            }
        }
        Relative::Scale => {
            let bc = base.components();
            let vc = val.components();
            if bc.len() == vc.len() && !bc.is_empty() {
                let scaled: Vec<f64> = bc.iter().zip(&vc).map(|(a, b)| a * (b / 100.0)).collect();
                base.with_components(&scaled)
            } else {
                val
            }
        }
    }
}

/// Set `pr` to `v` (when given) and replace its keys with `keys` (`[[seconds, value], …]`,
/// seconds from `at`). Returns false when nothing in the request fits the property.
fn set_prop(pr: &mut Property, v: Option<&Value>, keys: Option<&Value>, at: Tick, ease: bool, size: [f64; 2], rel: Relative) -> bool {
    let base = pr.value.clone();
    // Point parameters are written as fractions of the layer size.
    let scale_pt = |val: KV| match val {
        KV::Vec2(f) if matches!(pr.ui, ParamUi::Point) => KV::Vec2([f[0] * size[0], f[1] * size[1]]),
        other => other,
    };
    let mut ok = true;
    if let Some(v) = v {
        match json_value(v, &pr.value) {
            Some(val) => pr.value = apply_relative(scale_pt(val), &base, rel),
            None => ok = false,
        }
    }
    let Some(list) = keys else { return ok };
    let Some(list) = list.as_array() else { return false };
    let mut ks: Vec<Keyframe> = Vec::new();
    for k in list.iter().take(MAX_KEYS) {
        let t = k.get(0).and_then(Value::as_f64).filter(|t| t.is_finite() && t.abs() <= 86_400.0);
        let (Some(t), Some(val)) = (t, k.get(1).and_then(|x| json_value(x, &pr.value))) else { return false };
        let val = apply_relative(scale_pt(val), &base, rel);
        let mut key = Keyframe::new(at + Tick::from_seconds_f64(t), val);
        if pr.hold_only {
            key = key.hold();
        } else if ease {
            key = key.eased();
        }
        ks.push(key);
    }
    ks.sort_by_key(|k| k.time);
    ks.dedup_by_key(|k| k.time);
    let Some(first) = ks.first() else { return false };
    pr.value = first.value.clone();
    pr.keys = ks;
    ok
}

/// Apply `set` / `keys` / `expr` / `drivers` maps to properties under `root`.
fn apply_maps(
    root: &mut PropGroup,
    spec: &Value,
    at: Tick,
    size: [f64; 2],
    comp: &Comp,
    next_id: &mut u64,
    added_drivers: &mut Vec<u64>,
    cmd: &str,
) -> Result<Vec<String>> {
    let ease = spec.get("ease").and_then(Value::as_bool).unwrap_or(false);
    let rel = match spec.get("relative") {
        Some(Value::Bool(true)) => Relative::Offset,
        Some(Value::String(s)) if s.eq_ignore_ascii_case("scale") => Relative::Scale,
        Some(Value::String(s)) if s.eq_ignore_ascii_case("offset") => Relative::Offset,
        _ => Relative::None,
    };
    let empty = Map::new();
    let set = spec.get("set").and_then(Value::as_object).unwrap_or(&empty);
    let keys = spec.get("keys").and_then(Value::as_object).unwrap_or(&empty);
    let exprs = spec.get("expr").and_then(Value::as_object).unwrap_or(&empty);
    let drivers = spec.get("drivers").and_then(Value::as_object).unwrap_or(&empty);
    let mut skipped = Vec::new();
    for (path, v) in set {
        if !root.prop_mut(path).is_some_and(|pr| set_prop(pr, Some(v), None, at, false, size, rel)) {
            skipped.push(path.clone());
        }
    }
    for (path, list) in keys {
        if !root.prop_mut(path).is_some_and(|pr| !pr.static_only && set_prop(pr, None, Some(list), at, ease, size, rel)) {
            skipped.push(path.clone());
        }
    }
    for (path, text) in exprs {
        let body = text.as_str().filter(|t| !t.trim().is_empty() && t.len() <= MAX_EXPR);
        match (root.prop_mut(path), body) {
            (Some(pr), Some(body)) if !pr.static_only => pr.expr = Some(Expression { text: body.to_string(), enabled: true }),
            _ => skipped.push(path.clone()),
        }
    }
    for (path, list) in drivers {
        let Some(arr) = list.as_array() else {
            skipped.push(path.clone());
            continue;
        };
        let Some(pr) = root.prop_mut(path) else {
            skipped.push(path.clone());
            continue;
        };
        if pr.static_only {
            skipped.push(path.clone());
            continue;
        }
        for spec_d in arr {
            let uid = *next_id;
            *next_id += 1;
            let d = super::drivers::from_spec(spec_d, uid, comp, cmd)?;
            pr.drivers.push(d);
            added_drivers.push(uid);
        }
    }
    Ok(skipped)
}

fn check_requires(comp: &Comp, ids: &[effectcraft_project::LayerId], req: Option<&str>, cmd: &str) -> Result<()> {
    let Some(req) = req else { return Ok(()) };
    for id in ids {
        let Some(l) = comp.layer(*id) else { continue };
        match req {
            "text" if !matches!(l.source, LayerSource::Text) => return Err(bad(cmd, "this preset requires a text layer")),
            "camera" if !matches!(l.source, LayerSource::Camera) => return Err(bad(cmd, "this preset requires a camera layer")),
            _ => {}
        }
    }
    Ok(())
}

/// `presets.apply` / `anim.applyBuiltinPreset`: apply a built-in, custom, or inline preset with
/// formula parameters, `inOrOut` reversal, `delay`, and multi-layer `stagger`.
fn apply(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "presets.apply";
    let raw_preset = match p.get("preset") {
        Some(Value::String(want)) => find_preset(s, want).ok_or_else(|| bad(C, format!("no animation preset `{want}`")))?,
        Some(obj @ Value::Object(_)) => obj.clone(),
        _ => return Err(bad(C, "`preset` id, name, or inline object required")),
    };

    let (cid, ids) = layers_p(s, p)?;
    if ids.is_empty() {
        return Err(bad(C, "select a layer"));
    }

    let (comp_size, comp_snap, sizes) = {
        let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
        check_requires(comp, &ids, text(&raw_preset, "requires"), C)?;
        let sz = [comp.width as f64, comp.height as f64];
        let sizes: Vec<_> = ids
            .iter()
            .filter_map(|id| comp.layer(*id))
            .map(|l| (l.id, effectcraft_render::effect_bounds(&s.project, comp, l).0))
            .collect();
        (sz, comp.clone(), sizes)
    };

    let (env, resolved_params) = preset_params::environment(raw_preset.get("params"), p.get("params"), comp_size).map_err(|e| bad(C, e))?;
    let mut preset = preset_params::resolve(&raw_preset, &env).map_err(|e| bad(C, e))?;

    if let Some(dir) = str_p(p, "inOrOut") {
        if !matches!(dir, "in" | "out") {
            return Err(bad(C, "`inOrOut` must be `in` or `out`"));
        }
        let native = text(&preset, "direction").unwrap_or("in");
        if dir != native {
            preset_params::reverse_keys(&mut preset);
        }
    }

    let delay = f_p(p, "delay").unwrap_or(0.0).clamp(0.0, 3600.0);
    let stagger = f_p(p, "stagger").unwrap_or(0.0).clamp(-3600.0, 3600.0);
    let name = text(&preset, "name").unwrap_or("Preset").to_string();

    let effects: Vec<(&'static effectcraft_effects::EffectSpec, Value)> = preset
        .get("effects")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|e| {
            let id = text(e, "effect").unwrap_or_default();
            effectcraft_effects::lookup(id).map(|spec| (spec, e.clone())).ok_or_else(|| bad(C, format!("preset `{name}` uses unknown effect `{id}`")))
        })
        .collect::<Result<_>>()?;
    let layer_spec = preset.get("layer").cloned();
    let animators_spec = preset.get("animators").and_then(Value::as_array).cloned().unwrap_or_default();

    let now = s.time();
    let (added_fx, added_drivers, added_anims, skipped) = s.edit(&format!("Apply Animation Preset {name}"), None, |proj, _| {
        let mut added_fx: Vec<u64> = Vec::new();
        let mut added_drivers: Vec<u64> = Vec::new();
        let mut added_anims: Vec<u64> = Vec::new();
        let mut skipped: Vec<String> = Vec::new();
        for (idx, (lid, size)) in sizes.iter().enumerate() {
            let mut next = proj.next_id;
            let l = layer_mut(proj, cid, *lid)?;
            let offset_s = delay + stagger * idx as f64;
            let at = l.layer_time(now) + Tick::from_seconds_f64(offset_s);
            if !effects.is_empty() {
                let fx = l.props.sub_mut("effects").ok_or_else(|| bad(C, "this layer type has no effects"))?;
                for (spec, ej) in &effects {
                    let same = fx.groups().filter(|g| g.match_id == spec.id).count();
                    let inst = if same == 0 { spec.name.to_string() } else { format!("{} {}", spec.name, same.saturating_add(1)) };
                    let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), &inst, *size);
                    let sk = apply_maps(&mut g, ej, at, *size, &comp_snap, &mut next, &mut added_drivers, C)?;
                    skipped.extend(sk.into_iter().map(|path| format!("{}/{path}", spec.id)));
                    added_fx.push(g.uid);
                    fx.children.push(Node::Group(g));
                }
            }
            if !animators_spec.is_empty() {
                let uids = super::text_anim::apply_animators(&mut Ids(&mut next), l, &animators_spec, at, C)?;
                added_anims.extend(uids);
            }
            if let Some(ls) = &layer_spec {
                let sk = apply_maps(&mut l.props, ls, at, *size, &comp_snap, &mut next, &mut added_drivers, C)?;
                skipped.extend(sk);
            }
            proj.next_id = next;
        }
        Ok((added_fx, added_drivers, added_anims, skipped))
    })?;

    Ok(json!({
        "preset": text(&preset, "id"),
        "params": resolved_params,
        "effects": added_fx,
        "drivers": added_drivers,
        "animators": added_anims,
        "skipped": skipped,
    }))
}

fn format_list_entry(x: &Value, source: &str) -> Value {
    let tags = x.get("tags").and_then(Value::as_array).cloned().unwrap_or_default();
    let params = x.get("params").and_then(Value::as_object).cloned().unwrap_or_default();
    json!({
        "id": x.get("id"),
        "name": x.get("name"),
        "category": x.get("category").and_then(Value::as_str).unwrap_or("Transitions"),
        "direction": x.get("direction"),
        "requires": x.get("requires"),
        "description": x.get("description").and_then(Value::as_str).unwrap_or("Animation preset"),
        "tags": tags,
        "params": params,
        "source": source,
    })
}

/// `presets.list` / `anim.builtinPresets`: list built-in and custom presets with optional filters.
fn list(s: &mut Session, p: &Value) -> Result<Value> {
    let cat = str_p(p, "category");
    let tag = str_p(p, "tag");
    let search = str_p(p, "search").map(str::to_ascii_lowercase);

    let mut all: Vec<Value> = builtin_presets().iter().map(|x| format_list_entry(x, "builtin")).collect();
    all.extend(s.project.custom_presets.iter().map(|x| format_list_entry(x, "custom")));

    let filtered: Vec<Value> = all
        .into_iter()
        .filter(|x| {
            if let Some(c) = cat
                && !text(x, "category").is_some_and(|k| k.eq_ignore_ascii_case(c))
            {
                return false;
            }
            if let Some(t) = tag
                && !x.get("tags").and_then(Value::as_array).is_some_and(|arr| arr.iter().any(|v| v.as_str().is_some_and(|s| s.eq_ignore_ascii_case(t))))
            {
                return false;
            }
            if let Some(q) = &search {
                let hay = format!(
                    "{} {} {} {}",
                    text(x, "id").unwrap_or(""),
                    text(x, "name").unwrap_or(""),
                    text(x, "description").unwrap_or(""),
                    text(x, "category").unwrap_or("")
                )
                .to_ascii_lowercase();
                if !hay.contains(q) {
                    return false;
                }
            }
            true
        })
        .collect();
    Ok(Value::Array(filtered))
}

fn kv_to_json(v: &KV) -> Value {
    match v {
        KV::Scalar(x) => json!(x),
        KV::Vec2(a) => json!(a),
        KV::Vec3(a) => json!(a),
        KV::Color(c) => json!(c),
        KV::Bool(b) => json!(b),
        KV::Enum(e) => json!(e),
        _ => Value::Null,
    }
}

/// `presets.saveCustom`: save a layer's transform keyframes, drivers, expressions, and effects as
/// a reusable preset stored inside `project.custom_presets`.
fn save_custom(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "presets.saveCustom";
    let (cid, lid) = layer_p(s, p, C)?;
    let name = str_p(p, "name").map(str::trim).filter(|n| !n.is_empty()).ok_or_else(|| bad(C, "`name` is required"))?.to_string();

    if find_preset(s, &name).is_some() {
        return Err(bad(C, format!("a preset named `{name}` already exists")));
    }

    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let layer = comp.layer(lid).ok_or(EngineError::NoComp)?;

    // Collect earliest keyframe time so saved keys are zero-based relative to start
    let mut earliest: Option<f64> = None;
    let mut keys_map = Map::new();
    let mut expr_map = Map::new();
    let mut drivers_map = Map::new();

    if let Some(tr) = layer.props.sub("transform") {
        for pr in tr.props() {
            let path = format!("transform/{}", pr.match_id);
            for k in &pr.keys {
                let t = k.time.seconds();
                earliest = Some(earliest.map_or(t, |e| e.min(t)));
            }
            if let Some(e) = &pr.expr
                && e.enabled
            {
                expr_map.insert(path.clone(), json!(e.text));
            }
            if !pr.drivers.is_empty() {
                let ds: Vec<Value> = pr.drivers.iter().filter_map(|d| serde_json::to_value(d).ok()).collect();
                if !ds.is_empty() {
                    drivers_map.insert(path.clone(), Value::Array(ds));
                }
            }
        }
        let origin = earliest.unwrap_or(0.0);
        for pr in tr.props() {
            if !pr.keys.is_empty() {
                let path = format!("transform/{}", pr.match_id);
                let arr: Vec<Value> = pr.keys.iter().map(|k| json!([(k.time.seconds() - origin).max(0.0), kv_to_json(&k.value)])).collect();
                keys_map.insert(path, Value::Array(arr));
            }
        }
    }

    let mut fx_list = Vec::new();
    if let Some(fx) = layer.props.sub("effects") {
        for g in fx.groups() {
            let mut set_m = Map::new();
            let mut k_m = Map::new();
            let mut e_m = Map::new();
            let origin = earliest.unwrap_or(0.0);
            for pr in g.props() {
                if !pr.keys.is_empty() {
                    let arr: Vec<Value> = pr.keys.iter().map(|k| json!([(k.time.seconds() - origin).max(0.0), kv_to_json(&k.value)])).collect();
                    k_m.insert(pr.match_id.clone(), Value::Array(arr));
                } else {
                    let v = kv_to_json(&pr.value);
                    if !v.is_null() {
                        set_m.insert(pr.match_id.clone(), v);
                    }
                }
                if let Some(ex) = &pr.expr
                    && ex.enabled
                {
                    e_m.insert(pr.match_id.clone(), json!(ex.text));
                }
            }
            fx_list.push(json!({"effect": g.match_id, "set": set_m, "keys": k_m, "expr": e_m}));
        }
    }

    if keys_map.is_empty() && expr_map.is_empty() && drivers_map.is_empty() && fx_list.is_empty() {
        return Err(bad(C, "layer has no keyframes, expressions, drivers, or effects to save"));
    }

    let slug: String = name.chars().filter(char::is_ascii_alphanumeric).collect::<String>().to_ascii_lowercase();
    let id = format!("custom_{}_{}", slug, s.project.next_id);
    let desc = str_p(p, "description").unwrap_or("Custom project preset").to_string();
    let tags = p.get("tags").and_then(Value::as_array).cloned().unwrap_or_default();

    let entry = json!({
        "id": id,
        "name": name,
        "category": "Custom",
        "description": desc,
        "tags": tags,
        "params": {},
        "effects": fx_list,
        "layer": {
            "keys": keys_map,
            "expr": expr_map,
            "drivers": drivers_map,
        }
    });

    s.edit(&format!("Save Custom Preset {name}"), None, |proj, _| {
        proj.next_id += 1;
        proj.custom_presets.push(entry.clone());
        Ok(())
    })?;

    Ok(json!({"id": id, "name": name}))
}

/// `presets.deleteCustom`: delete a project-saved custom preset by id or name.
fn delete_custom(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "presets.deleteCustom";
    let want = str_p(p, "preset").ok_or_else(|| bad(C, "`preset` id or name required"))?.to_string();
    let idx = s
        .project
        .custom_presets
        .iter()
        .position(|x| text(x, "id") == Some(&want) || text(x, "name").is_some_and(|n| n.eq_ignore_ascii_case(&want)))
        .ok_or_else(|| bad(C, format!("no custom preset `{want}`")))?;

    s.edit("Delete Custom Preset", None, |proj, _| {
        proj.custom_presets.remove(idx);
        Ok(())
    })?;
    Ok(json!({"deleted": want}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "presets.apply",
            "Apply Animation Preset",
            [],
            None,
            "{preset: id|name|object, layers?, params?, inOrOut?: in|out, delay?, stagger?}",
            has_layers,
            apply
        ),
        query!("presets.list", "List Animation Presets", "{category?, tag?, search?}", list),
        cmd!("presets.saveCustom", "Save Custom Animation Preset", [], None, "{layer?, name, description?, tags?}", has_layers, save_custom),
        cmd!("presets.deleteCustom", "Delete Custom Animation Preset", [], None, "{preset: id|name}", has_comp, delete_custom),
        // Legacy aliases kept for backwards compatibility
        cmd!(
            "anim.applyBuiltinPreset",
            "Apply Built-in Animation Preset",
            [],
            None,
            "{preset: id|name (see presets.list), layers?, params?, inOrOut?, delay?, stagger?}",
            has_layers,
            apply
        ),
        query!("anim.builtinPresets", "Built-in Animation Presets", "{category?, tag?, search?}", list),
    ]
}
