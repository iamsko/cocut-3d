//! Ease and value tools for keyframes: copy and paste the easing of keys without their values (or
//! the values without their easing), named ease curves, and a quick influence slider.
//!
//! * `keys.copyEase` / `keys.pasteEase` carry the curve shape between keys. The clipboard holds
//!   influences and *normalised* speeds (speed × segment duration ÷ value change), so an ease
//!   copied from a 0 → 100 fade lands with the same shape on a 30° → −60° turn of another length.
//! * `keys.copyValue` / `keys.pasteValue` carry only the values.
//! * `keys.easePreset` shapes every segment between neighbouring target keys with a named curve,
//!   given as the control points of a cubic Bezier in (time, value) space, both 0..1.
//! * `keys.quickEase` sets the influence of the incoming and / or outgoing side with speed 0.
//!
//! All of them take the explicit `keys` list `keys.select` reads, or act on the selected keys;
//! each edit is one undo step and never moves a key in time.

use effectcraft_keyframe::{Ease, Interp, Keyframe, Value as KValue, key_at, side_ease, spatial_segment_length};
use effectcraft_project::{Comp, ItemId, LayerId, Property, Uid};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use super::prop::{KeyTimeBase, editable_keys, key_time};
use super::{CommandSpec, bad, has_comp, has_keys, merge_p, str_p};
use crate::doc_state::EaseClip;
use crate::{EngineError, KeyRef, Result, Session, cmd, query};

// ---------------------------------------------------------------- targets

/// The keys of one property a command works on, in time order.
struct Group {
    layer: LayerId,
    prop: Uid,
    times: Vec<Tick>,
}

/// The explicit `keys` list: `[{layer, prop: uid | path, time}]` (or `path`), as `keys.select`
/// reads it. Each entry snaps to the nearest stored key of its property.
fn explicit_keys(comp: &Comp, list: &[Value], base: KeyTimeBase, cmd: &str) -> Result<Vec<KeyRef>> {
    let mut out = vec![];
    for k in list {
        let lv = k.get("layer").ok_or_else(|| bad(cmd, format!("{k}: missing `layer`")))?;
        let l = super::resolve_layer(comp, lv).ok_or_else(|| bad(cmd, format!("no layer {lv}")))?;
        let ly = comp.layer(l).ok_or(EngineError::NoComp)?;
        let pr = match (k.get("prop"), k.get("path").and_then(Value::as_str)) {
            (Some(Value::Number(n)), _) => n.as_u64().and_then(|u| ly.props.find(u)),
            (Some(Value::String(path)), _) => ly.props.prop(path),
            (None, Some(path)) => ly.props.prop(path),
            _ => return Err(bad(cmd, format!("{k}: give `prop` (uid) or `path`"))),
        }
        .ok_or_else(|| bad(cmd, format!("{k}: no such property on layer {lv}")))?;
        let t = key_time(ly, comp.frame_rate, k, "time", base, cmd, false)?.ok_or_else(|| bad(cmd, format!("{k}: missing `time`")))?;
        let kt = pr.keys.iter().map(|key| key.time).min_by_key(|kt| (kt.0 - t.0).abs()).ok_or_else(|| bad(cmd, format!("`{}` has no keyframes", pr.name)))?;
        out.push(KeyRef { layer: l, prop: pr.uid, time: kt });
    }
    Ok(out)
}

/// The keys a command acts on (the `keys` list, else the selection), grouped per property in the
/// order the properties first appear, each with its key times ascending. `editing` leaves out
/// keys of locked layers. An empty result is an error.
fn targets(s: &Session, p: &Value, cmd: &str, editing: bool) -> Result<(ItemId, Vec<Group>)> {
    let cid = s.active_comp_id().ok_or(EngineError::NoComp)?;
    let comp = s.active_comp().ok_or(EngineError::NoComp)?;
    let refs = match p.get("keys") {
        None | Some(Value::Null) => s.state.selected_keys.clone(),
        Some(Value::Array(list)) => explicit_keys(comp, list, KeyTimeBase::from_params(p, cmd)?, cmd)?,
        Some(_) => return Err(bad(cmd, "`keys` must be a list of {layer, prop|path, time}")),
    };
    if refs.is_empty() {
        return Err(bad(cmd, "no keyframes: select keyframes or pass `keys`"));
    }
    let refs = if editing { editable_keys(comp, &refs) } else { refs };
    if refs.is_empty() {
        return Err(bad(cmd, "the keyframes are on locked layers"));
    }
    let mut groups: Vec<Group> = vec![];
    for r in refs {
        match groups.iter_mut().find(|g| g.layer == r.layer && g.prop == r.prop) {
            Some(g) => g.times.push(r.time),
            None => groups.push(Group { layer: r.layer, prop: r.prop, times: vec![r.time] }),
        }
    }
    for g in &mut groups {
        g.times.sort();
        g.times.dedup();
    }
    Ok((cid, groups))
}

/// Indices of the stored keys at `times`, ascending.
fn indices(keys: &[Keyframe], times: &[Tick]) -> Vec<usize> {
    let mut idx: Vec<usize> = times.iter().filter_map(|t| key_at(keys, *t)).collect();
    idx.sort_unstable();
    idx.dedup();
    idx
}

/// The property of a group in the active comp, for reading.
fn group_prop<'a>(comp: &'a Comp, g: &Group) -> Option<&'a Property> {
    comp.layer(g.layer)?.props.find(g.prop)
}

// ---------------------------------------------------------------- segments

/// Ease entries a key of this property carries per side: one for a spatial 2D/3D value (a speed
/// along the motion path), else one per dimension, as `keys.setEase` writes them.
fn ease_count(pr: &Property, k: &Keyframe) -> usize {
    if pr.spatial && matches!(k.value, KValue::Vec2(_) | KValue::Vec3(_)) { 1 } else { k.value.dims().max(1) }
}

/// The segment between two neighbouring keys as its eases measure it: duration in seconds and,
/// per ease entry, the change the speed is a rate of.
struct Segment {
    dur: f64,
    amounts: Vec<f64>,
}

/// Segment `i` → `i + 1` of the property. The change is the motion-path length for spatial
/// values, the arc in degrees for 3D Orientation, the difference per dimension for other numeric
/// values and 1 (overall progress) for paths and gradients, as the evaluation reads the speeds.
fn segment(pr: &Property, i: usize) -> Option<Segment> {
    let (a, b) = (pr.keys.get(i)?, pr.keys.get(i.checked_add(1)?)?);
    let dur = (b.time.seconds() - a.time.seconds()).max(1e-12);
    let n = ease_count(pr, a);
    let amounts = if pr.spatial && matches!(a.value, KValue::Vec2(_) | KValue::Vec3(_)) {
        vec![spatial_segment_length(&pr.keys, i)]
    } else if let (true, KValue::Vec3(va), KValue::Vec3(vb)) = (pr.match_id == "orientation", &a.value, &b.value) {
        vec![effectcraft_geom::orientation_arc_deg((*va).into(), (*vb).into()); n]
    } else {
        let (ca, cb) = (a.value.components(), b.value.components());
        if ca.is_empty() || ca.len() != cb.len() { vec![1.0; n] } else { ca.iter().zip(&cb).map(|(x, y)| y - x).collect() }
    };
    Some(Segment { dur, amounts })
}

/// The segment leaving key `i` (`out`) or entering it.
fn side_segment(pr: &Property, i: usize, out: bool) -> Option<Segment> {
    if out { segment(pr, i) } else { segment(pr, i.checked_sub(1)?) }
}

impl Segment {
    fn amount(&self, d: usize) -> f64 {
        self.amounts.get(d).or(self.amounts.first()).copied().unwrap_or(0.0)
    }
    /// Speed as a multiple of the segment's average speed; 0 when nothing changes.
    fn normalise(&self, speed: f64, d: usize) -> f64 {
        let amount = self.amount(d);
        let n = if amount.abs() < 1e-9 { 0.0 } else { speed * self.dur / amount };
        if n.is_finite() { n } else { 0.0 }
    }
    /// The speed (units per second) that is `n` times the segment's average speed.
    fn denormalise(&self, n: f64, d: usize) -> f64 {
        let speed = n * self.amount(d) / self.dur;
        if speed.is_finite() { speed } else { 0.0 }
    }
}

// ---------------------------------------------------------------- copy / paste ease

/// One side of key `i` for the clipboard: what the side presents (stored Bezier eases, the slope
/// of an auto-Bezier key, the equivalent of a linear side), with normalised speeds.
fn copy_side(pr: &Property, i: usize, out: bool) -> Vec<Ease> {
    let Some(k) = pr.keys.get(i) else { return vec![] };
    let seg = side_segment(pr, i, out);
    let stored = if out { &k.out_ease } else { &k.in_ease };
    (0..ease_count(pr, k))
        .map(|d| {
            let e = side_ease(&pr.keys, i, d, pr.spatial, out).or_else(|| stored.get(d).or(stored.first()).copied()).unwrap_or_default();
            Ease { speed: seg.as_ref().map_or(0.0, |sg| sg.normalise(e.speed, d)), influence: e.influence }
        })
        .collect()
}

/// The eases a copied side gives key `i` of this property: the copied influences, with the
/// speeds scaled to the key's own neighbouring segment (0 without a neighbour).
fn paste_side(pr: &Property, i: usize, out: bool, src: &[Ease]) -> Vec<Ease> {
    let Some(k) = pr.keys.get(i) else { return vec![] };
    let seg = side_segment(pr, i, out);
    (0..ease_count(pr, k))
        .map(|d| {
            let e = src.get(d).or(src.first()).copied().unwrap_or_default();
            Ease { speed: seg.as_ref().map_or(0.0, |sg| sg.denormalise(e.speed, d)), influence: e.influence.clamp(0.001, 1.0) }
        })
        .collect()
}

fn has_ease_clip(s: &Session) -> std::result::Result<(), String> {
    has_comp(s)?;
    if s.state.ease_clipboard.is_empty() { Err("no easing has been copied".into()) } else { Ok(()) }
}

fn has_value_clip(s: &Session) -> std::result::Result<(), String> {
    has_comp(s)?;
    if s.state.key_value_clipboard.is_empty() { Err("no keyframe values have been copied".into()) } else { Ok(()) }
}

/// Copy the easing of the target keys (not their values or times), in time order per property.
fn copy_ease(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "keys.copyEase";
    let (_, groups) = targets(s, p, CMD, false)?;
    let comp = s.active_comp().ok_or(EngineError::NoComp)?;
    let mut clip = vec![];
    for g in &groups {
        let Some(pr) = group_prop(comp, g) else { continue };
        for i in indices(&pr.keys, &g.times) {
            let Some(k) = pr.keys.get(i) else { continue };
            clip.push(EaseClip {
                in_interp: k.in_interp,
                out_interp: k.out_interp,
                in_ease: copy_side(pr, i, false),
                out_ease: copy_side(pr, i, true),
                continuous: k.continuous,
                auto_bezier: k.auto_bezier,
            });
        }
    }
    if clip.is_empty() {
        return Err(bad(CMD, "the keyframes no longer exist"));
    }
    let n = clip.len();
    s.state.ease_clipboard = clip;
    Ok(json!({"keys": n}))
}

/// Give the target keys of one property the copied easing: entry `n` goes to the `n`-th key in
/// time order, the last entry repeating. Returns the number of keys changed.
fn paste_ease_into(pr: &mut Property, times: &[Tick], clip: &[EaseClip]) -> usize {
    let mut done = 0;
    for (n, i) in indices(&pr.keys, times).into_iter().enumerate() {
        let Some(c) = clip.get(n.min(clip.len().saturating_sub(1))) else { continue };
        let (ease_in, ease_out) = (paste_side(pr, i, false, &c.in_ease), paste_side(pr, i, true, &c.out_ease));
        let Some(k) = pr.keys.get_mut(i) else { continue };
        k.in_interp = c.in_interp;
        k.out_interp = c.out_interp;
        k.in_ease = ease_in;
        k.out_ease = ease_out;
        k.continuous = c.continuous;
        k.auto_bezier = c.auto_bezier;
        done += 1;
    }
    done
}

/// Paste the copied easing onto the target keys. Values and times stay as they are.
fn paste_ease(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "keys.pasteEase";
    let clip = s.state.ease_clipboard.clone();
    if clip.is_empty() {
        return Err(bad(CMD, "no easing has been copied (use keys.copyEase first)"));
    }
    let (cid, groups) = targets(s, p, CMD, true)?;
    s.edit("Paste Ease", None, |proj, _| {
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        let (mut done, mut skipped) = (0, 0);
        for g in &groups {
            let Some(pr) = comp.layer_mut(g.layer).and_then(|l| l.props.find_mut(g.prop)) else { continue };
            // Properties that only hold (Source Text, checkboxes, popups) have no easing.
            if pr.hold_only {
                skipped += g.times.len();
                continue;
            }
            done += paste_ease_into(pr, &g.times, &clip);
        }
        if done == 0 {
            return Err(bad(CMD, "none of the keyframes can be eased"));
        }
        Ok(json!({"keys": done, "skipped": skipped}))
    })
}

// ---------------------------------------------------------------- copy / paste value

/// Copy the values of the target keys (not their easing or times), in time order per property.
fn copy_value(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "keys.copyValue";
    let (_, groups) = targets(s, p, CMD, false)?;
    let comp = s.active_comp().ok_or(EngineError::NoComp)?;
    let mut clip = vec![];
    for g in &groups {
        let Some(pr) = group_prop(comp, g) else { continue };
        clip.extend(indices(&pr.keys, &g.times).into_iter().filter_map(|i| pr.keys.get(i).map(|k| k.value.clone())));
    }
    if clip.is_empty() {
        return Err(bad(CMD, "the keyframes no longer exist"));
    }
    let n = clip.len();
    s.state.key_value_clipboard = clip;
    Ok(json!({"keys": n}))
}

/// Write the copied values into the target keys of one property: value `n` goes to the `n`-th
/// key in time order, the last value repeating. A value of another kind than the key's (scalar
/// into a 2D value, colour into a number…) is left out. Returns (pasted, skipped).
fn paste_value_into(pr: &mut Property, times: &[Tick], clip: &[KValue]) -> (usize, usize) {
    let (mut done, mut skipped) = (0, 0);
    for (n, i) in indices(&pr.keys, times).into_iter().enumerate() {
        let (Some(v), Some(k)) = (clip.get(n.min(clip.len().saturating_sub(1))), pr.keys.get_mut(i)) else { continue };
        if std::mem::discriminant(v) == std::mem::discriminant(&k.value) && v.dims() == k.value.dims() {
            k.value = v.clone();
            done += 1;
        } else {
            skipped += 1;
        }
    }
    (done, skipped)
}

/// Paste the copied values into the target keys. Easing and times stay as they are.
fn paste_value(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "keys.pasteValue";
    let clip = s.state.key_value_clipboard.clone();
    if clip.is_empty() {
        return Err(bad(CMD, "no keyframe values have been copied (use keys.copyValue first)"));
    }
    let (cid, groups) = targets(s, p, CMD, true)?;
    s.edit("Paste Keyframe Values", None, |proj, _| {
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        let (mut done, mut skipped) = (0, 0);
        for g in &groups {
            let Some(pr) = comp.layer_mut(g.layer).and_then(|l| l.props.find_mut(g.prop)) else { continue };
            let (d, sk) = paste_value_into(pr, &g.times, &clip);
            done += d;
            skipped += sk;
        }
        if done == 0 {
            return Err(bad(CMD, "the copied values are of another kind than the target keyframes"));
        }
        Ok(json!({"keys": done, "skipped": skipped}))
    })
}

// ---------------------------------------------------------------- ease presets

/// A named ease curve: the two inner control points `[x1, y1, x2, y2]` of a cubic Bezier from
/// (0, 0) to (1, 1) in (time, value) space, or `None` for a straight line. A `y` above 1 passes
/// the target value before settling on it.
struct Preset {
    id: &'static str,
    name: &'static str,
    description: &'static str,
    curve: Option<[f64; 4]>,
}

static PRESETS: [Preset; 6] = [
    Preset { id: "snappyOut", name: "Snappy Out", description: "Leaves at full speed and settles quickly: crisp interface moves.", curve: Some([0.2, 0.9, 0.3, 1.0]) },
    Preset { id: "expoOut", name: "Expo Out", description: "A very fast start with a long, soft landing.", curve: Some([0.16, 1.0, 0.3, 1.0]) },
    Preset { id: "quartInOut", name: "Quart In Out", description: "A slow start and end with a fast middle: weighty, deliberate moves.", curve: Some([0.76, 0.0, 0.24, 1.0]) },
    Preset { id: "backOvershoot", name: "Back Overshoot", description: "Passes the target value and settles back onto it.", curve: Some([0.34, 1.56, 0.64, 1.0]) },
    Preset { id: "smooth", name: "Smooth", description: "A gentle ease in and out.", curve: Some([0.33, 0.0, 0.67, 1.0]) },
    Preset { id: "linear", name: "Linear", description: "Constant speed, no ease.", curve: None },
];

/// The eases of one side of a segment for `count` entries: `slope` times the segment's average
/// speed, at `influence`.
fn curve_side(seg: &Segment, count: usize, slope: f64, influence: f64) -> Vec<Ease> {
    (0..count).map(|d| Ease { speed: seg.denormalise(slope, d), influence }).collect()
}

/// Shape segment `i` → `i + 1` with `curve`: the out side of key `i` and the in side of key
/// `i + 1`. The other sides of both keys, their values and times are untouched.
fn apply_curve(pr: &mut Property, i: usize, curve: Option<[f64; 4]>) -> bool {
    let Some(seg) = segment(pr, i) else { return false };
    let (Some(ka), Some(kb)) = (pr.keys.get(i), pr.keys.get(i + 1)) else { return false };
    let (na, nb) = (ease_count(pr, ka), ease_count(pr, kb));
    let sides = curve.map(|[x1, y1, x2, y2]| {
        let (out_inf, in_inf) = (x1.clamp(0.001, 1.0), (1.0 - x2).clamp(0.001, 1.0));
        (curve_side(&seg, na, y1 / out_inf, out_inf), curve_side(&seg, nb, (1.0 - y2) / in_inf, in_inf))
    });
    let interp = if sides.is_some() { Interp::Bezier } else { Interp::Linear };
    let (ease_out, ease_in) = match sides {
        Some((o, n)) => (Some(o), Some(n)),
        None => (None, None),
    };
    if let Some(a) = pr.keys.get_mut(i) {
        a.out_interp = interp;
        if let Some(e) = ease_out {
            a.out_ease = e;
        }
        a.auto_bezier = false;
        a.continuous = false;
    }
    if let Some(b) = pr.keys.get_mut(i + 1) {
        b.in_interp = interp;
        if let Some(e) = ease_in {
            b.in_ease = e;
        }
        b.auto_bezier = false;
        b.continuous = false;
    }
    true
}

/// Apply a named curve to every segment between neighbouring target keys of each property.
fn ease_preset(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "keys.easePreset";
    let id = str_p(p, "preset").ok_or_else(|| bad(CMD, "missing `preset` (see keys.easePresets)"))?;
    let preset = PRESETS.iter().find(|x| x.id.eq_ignore_ascii_case(id)).ok_or_else(|| {
        let ids: Vec<&str> = PRESETS.iter().map(|x| x.id).collect();
        bad(CMD, format!("unknown preset `{id}`: use one of {}", ids.join(", ")))
    })?;
    let curve = preset.curve;
    let (cid, groups) = targets(s, p, CMD, true)?;
    s.edit("Ease Preset", None, |proj, _| {
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        let mut segments = 0;
        for g in &groups {
            let Some(pr) = comp.layer_mut(g.layer).and_then(|l| l.props.find_mut(g.prop)) else { continue };
            if pr.hold_only {
                continue;
            }
            for w in indices(&pr.keys, &g.times).windows(2) {
                let (Some(&a), Some(&b)) = (w.first(), w.get(1)) else { continue };
                if b == a + 1 && apply_curve(pr, a, curve) {
                    segments += 1;
                }
            }
        }
        if segments == 0 {
            return Err(bad(CMD, "no segment to ease: target at least two neighbouring keyframes of a property"));
        }
        Ok(json!({"preset": preset.id, "segments": segments}))
    })
}

fn ease_presets(_: &mut Session, _: &Value) -> Result<Value> {
    let list: Vec<Value> = PRESETS
        .iter()
        .map(|x| {
            let curve = x.curve.map_or(Value::Null, |c| json!(c));
            json!({"id": x.id, "name": x.name, "description": x.description, "curve": curve})
        })
        .collect();
    Ok(json!(list))
}

// ---------------------------------------------------------------- quick ease

/// An influence percentage parameter as a fraction (0.1 %..100 %); `None` when it isn't given.
fn influence_p(p: &Value, key: &str, cmd: &str) -> Result<Option<f64>> {
    match p.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let pct = v.as_f64().filter(|x| x.is_finite()).ok_or_else(|| bad(cmd, format!("`{key}` must be an influence percentage, 0..100")))?;
            Ok(Some(pct.clamp(0.1, 100.0) / 100.0))
        }
    }
}

/// Set the influence of the incoming (`in`) and / or outgoing (`out`) side of the target keys,
/// with speed 0 and Bezier interpolation on those sides (the slider of an ease panel).
fn quick_ease(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "keys.quickEase";
    let (inf_in, inf_out) = (influence_p(p, "in", CMD)?, influence_p(p, "out", CMD)?);
    if inf_in.is_none() && inf_out.is_none() {
        return Err(bad(CMD, "give `in` and / or `out` (influence percent, 0..100)"));
    }
    let (cid, groups) = targets(s, p, CMD, true)?;
    s.edit("Quick Ease", merge_p(p), |proj, _| {
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        let mut done = 0;
        for g in &groups {
            let Some(pr) = comp.layer_mut(g.layer).and_then(|l| l.props.find_mut(g.prop)) else { continue };
            if pr.hold_only {
                continue;
            }
            for i in indices(&pr.keys, &g.times) {
                let Some(n) = pr.keys.get(i).map(|k| ease_count(pr, k)) else { continue };
                let Some(k) = pr.keys.get_mut(i) else { continue };
                if let Some(influence) = inf_in {
                    k.in_interp = Interp::Bezier;
                    k.in_ease = vec![Ease { speed: 0.0, influence }; n];
                }
                if let Some(influence) = inf_out {
                    k.out_interp = Interp::Bezier;
                    k.out_ease = vec![Ease { speed: 0.0, influence }; n];
                }
                k.auto_bezier = false;
                done += 1;
            }
        }
        if done == 0 {
            return Err(bad(CMD, "none of the keyframes can be eased"));
        }
        Ok(json!({"keys": done}))
    })
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "keys.copyEase",
            "Copy Ease",
            [],
            None,
            "{keys?: [{layer, prop|path, time}] (the selected keyframes when omitted), timeBase?: layer|comp}",
            has_keys,
            copy_ease
        ),
        cmd!(
            "keys.pasteEase",
            "Paste Ease",
            [],
            None,
            "{keys?: [{layer, prop|path, time}] (the selected keyframes when omitted), timeBase?: layer|comp}",
            has_ease_clip,
            paste_ease
        ),
        cmd!(
            "keys.copyValue",
            "Copy Keyframe Values",
            [],
            None,
            "{keys?: [{layer, prop|path, time}] (the selected keyframes when omitted), timeBase?: layer|comp}",
            has_keys,
            copy_value
        ),
        cmd!(
            "keys.pasteValue",
            "Paste Keyframe Values",
            [],
            None,
            "{keys?: [{layer, prop|path, time}] (the selected keyframes when omitted), timeBase?: layer|comp}",
            has_value_clip,
            paste_value
        ),
        cmd!(
            "keys.easePreset",
            "Ease Preset",
            [],
            None,
            "{preset: snappyOut|expoOut|quartInOut|backOvershoot|smooth|linear, keys?: [{layer, prop|path, time}] (the selected keyframes when omitted), timeBase?: layer|comp}",
            has_keys,
            ease_preset
        ),
        query!("keys.easePresets", "Ease Presets", "{}", ease_presets),
        cmd!(
            "keys.quickEase",
            "Quick Ease",
            [],
            None,
            "{in?: 0..100 (influence % of the incoming side), out?: 0..100 (influence % of the outgoing side), keys?: [{layer, prop|path, time}] (the selected keyframes when omitted), timeBase?: layer|comp, merge?}",
            has_keys,
            quick_ease
        ),
    ]
}
