//! Motion designer workflow tools: Parent to Null, Create Camera Rig, Spread Layers in Z and
//! Duplicate Keyframes. Each is one undo step and leaves the project as it was on an error.

use std::sync::Arc;

use effectcraft_geom::{Vec3, vec3};
use effectcraft_keyframe::{Keyframe, Value as KV};
use effectcraft_project::build;
use effectcraft_project::{Comp, ItemId, Layer, LayerId, LayerSource, Project, PropGroup, Uid};
use effectcraft_render::EvalCtx;
use effectcraft_render::three_d::camera;
use effectcraft_time::Tick;
use serde_json::{Value, json};

use super::layer::{offset_position, parent_fixes};
use super::{CommandSpec, b_p, bad, comp_id, f_p, has_comp, has_keys, has_layers, layer_mut, layers_p, resolve_layer, str_p, unlocked};
use crate::{EngineError, KeyRef, Result, Session, cmd};

fn arr(v: Vec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

/// What evaluation needs from the session (cloned so an edit can evaluate its own project).
struct Env {
    time: Tick,
    expr: Option<Arc<dyn effectcraft_render::ExprHost>>,
    footage: Arc<dyn effectcraft_render::FootageSource>,
}

impl Env {
    fn of(s: &Session, time: Tick) -> Env {
        Env { time, expr: s.expr.clone(), footage: s.footage.clone() }
    }
    /// The evaluation context of `comp` in `proj` at the environment's time.
    fn ctx<'a>(&'a self, proj: &'a Project, cid: ItemId, comp: &'a Comp) -> EvalCtx<'a> {
        EvalCtx {
            project: proj,
            comp_id: cid,
            comp,
            time: self.time,
            expr: self.expr.as_deref(),
            footage: Some(self.footage.as_ref()),
            property_overrides: &[],
            media_overrides: &[],
            reads: None,
        }
    }
}

/// Run `f` with `staged` standing in for the session's project, then put the real one back.
/// The parent compensation of `layer.setParent` reads the session's project, and here the new
/// parent only exists in the project the edit is about to make: `staged` is that project.
fn with_project<T>(s: &mut Session, staged: Project, f: impl FnOnce(&Session) -> T) -> T {
    let saved = std::mem::replace(&mut s.project, Arc::new(staged));
    let out = f(s);
    s.project = saved;
    out
}

/// The layers of `ids` once each, in their first order.
fn unique(ids: Vec<LayerId>) -> Vec<LayerId> {
    let mut seen = std::collections::HashSet::new();
    ids.into_iter().filter(|id| seen.insert(*id)).collect()
}

/// Where a layer's Anchor Point is in comp space.
fn world_anchor(ctx: &EvalCtx, l: &Layer) -> Vec3 {
    let a = l.transform().map(|tr| ctx.v3(l, tr, "anchor", [0.0; 3])).unwrap_or([0.0; 3]);
    ctx.world_matrix(l).apply(vec3(a[0], a[1], if l.is_3d() { a[2] } else { 0.0 }))
}

/// Whether one of the transform members `names` of `l` has an expression.
fn has_expression(l: &Layer, names: &[&str]) -> bool {
    l.transform().is_some_and(|tr| names.iter().any(|m| tr.get(m).is_some_and(|p| p.has_expression())))
}

// nulls

/// A null a command adds: its name (made unique in the comp), place in the stack (0 = top),
/// Position in its parent's space and parent.
struct NullSpec<'a> {
    name: &'a str,
    three_d: bool,
    position: [f64; 3],
    parent: Option<LayerId>,
    at: usize,
}

/// Add the null to the comp. Returns its id and its Anchor Point (the point of its layer space
/// that sits at its Position, which is where a child goes to sit on it).
fn add_null(proj: &mut Project, cid: ItemId, spec: &NullSpec) -> Result<(LayerId, [f64; 3])> {
    let comp = proj.comp(cid).cloned().ok_or(EngineError::NoComp)?;
    let name = comp.unique_layer_name(spec.name);
    let mut null = build::layer(proj, &comp, &name, LayerSource::Null, (comp.width, comp.height), None);
    null.switches.three_d = spec.three_d;
    null.parent = spec.parent;
    let anchor = null.props.prop("transform/anchor").map(|a| a.value.as_vec3()).unwrap_or([0.0; 3]);
    if let Some(pr) = null.props.prop_mut("transform/position") {
        pr.value = KV::Vec3(spec.position);
    }
    let id = null.id;
    let c = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
    let at = spec.at.min(c.layers.len());
    c.layers.insert(at, null);
    Ok((id, anchor))
}

/// `layer.parentToNull {layers?, name?}`: one new null at the average of the layers' anchor
/// points (comp space), above the topmost of them, becomes their parent; nothing moves on screen.
/// The null is 3D when one of the layers is. A layer whose parent is among the chosen layers
/// keeps that parent (it follows the null through it). Locked layers are left alone.
fn parent_to_null(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "layer.parentToNull";
    let (cid, ids) = layers_p(s, p)?;
    if ids.is_empty() {
        return Err(bad(c, "choose the layers to parent (`layers`, or select them)"));
    }
    let ids = unique(unlocked(s, cid, ids, c)?);
    let base = str_p(p, "name").map(str::trim).filter(|n| !n.is_empty()).unwrap_or("Null").to_string();
    // The time `layer.setParent` compensates at.
    let env = Env::of(s, s.time());
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let chosen: Vec<&Layer> = ids.iter().filter_map(|id| comp.layer(*id)).collect();
    let roots: Vec<LayerId> = chosen.iter().filter(|l| !l.parent.is_some_and(|parent| ids.contains(&parent))).map(|l| l.id).collect();
    if chosen.is_empty() || roots.is_empty() {
        return Err(bad(c, "none of the layers can be parented (their parents form a loop)"));
    }
    let three_d = chosen.iter().any(|l| l.is_3d());
    let ctx = env.ctx(&s.project, cid, comp);
    let sum = chosen.iter().fold(Vec3::ZERO, |sum, l| sum + world_anchor(&ctx, l));
    let centre = sum / chosen.len() as f64;
    if !(centre.x.is_finite() && centre.y.is_finite() && centre.z.is_finite()) {
        return Err(bad(c, "the layers' positions are not finite"));
    }
    let position = [centre.x, centre.y, if three_d { centre.z } else { 0.0 }];
    let at = comp.layers.iter().position(|l| ids.contains(&l.id)).unwrap_or(0);
    let spec = NullSpec { name: &base, three_d, position, parent: None, at };
    // The compensation is worked out against the project that already holds the null.
    let mut staged = (*s.project).clone();
    let (staged_null, anchor) = add_null(&mut staged, cid, &spec)?;
    let fixes = with_project(s, staged, |s| parent_fixes(s, cid, &roots, Some(staged_null)));
    // A 2D layer under a 3D null is placed by the null's matrix projected to the comp's plane:
    // an unrotated, unscaled null moves it by its Position less its Anchor Point.
    let slide = [anchor[0] - position[0], anchor[1] - position[1], 0.0];
    let null = s.edit("Parent to Null", None, |proj, st| {
        let (null, _) = add_null(proj, cid, &spec)?;
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        for l in comp.layers.iter_mut_where(|l| roots.contains(&l.id)) {
            l.parent = Some(null);
            if let Some(fix) = fixes.iter().find(|fix| fix.layer == l.id) {
                fix.apply(l);
            }
            if three_d
                && !l.is_3d()
                && let Some(tr) = l.transform_mut()
            {
                offset_position(tr, slide);
            }
        }
        st.selected_layers = vec![null];
        st.selected_props.clear();
        st.selected_keys.clear();
        Ok(null)
    })?;
    Ok(json!({"null": (null.0), "layers": roots.iter().map(|l| l.0).collect::<Vec<_>>()}))
}

// camera rig

/// The layers of a camera rig, and the point (comp space) the rig sits at.
struct Rig {
    camera: LayerId,
    pan: LayerId,
    dolly: LayerId,
    orbit: LayerId,
    target: Vec3,
}

/// What a camera looks at: its point of interest (two-node), else the point its zoom distance
/// ahead of it.
fn look_target(ctx: &EvalCtx, cam: &Layer) -> Vec3 {
    let (eye, fwd, _) = camera::layer_frame(ctx, cam);
    let distance = match cam.transform().filter(|_| camera::is_two_node(cam)) {
        Some(tr) => {
            let poi = camera::parent_world(ctx, cam).apply(Vec3::from(ctx.v3(cam, tr, "poi", [0.0; 3])));
            (poi - eye).length().max(1.0)
        }
        None => camera::layer_camera(ctx, cam).zoom,
    };
    eye + fwd * distance
}

/// A camera a rig can take: unparented, unlocked, and placed by values (not expressions).
fn check_rig_camera(l: &Layer, c: &str) -> Result<()> {
    if !l.is_camera() {
        return Err(bad(c, format!("`{}` is not a camera", l.name)));
    }
    if l.parent.is_some() {
        return Err(bad(c, format!("`{}` already has a parent", l.name)));
    }
    if l.switches.locked {
        return Err(bad(c, format!("`{}` is locked", l.name)));
    }
    if has_expression(l, &["position", "positionX", "positionY", "positionZ", "poi"]) {
        return Err(bad(c, format!("`{}` has an expression on Position or Point of Interest, which the rig can't keep in place", l.name)));
    }
    Ok(())
}

/// Add the rig's nulls (and a camera when there is none) to the comp: three unrotated 3D nulls
/// chained Pan → Dolly → Orbit, each with its Anchor Point on the camera's target, directly above
/// the camera. The camera itself is not parented here.
fn build_rig(proj: &mut Project, cid: ItemId, camera: Option<LayerId>, prefix: &str, env: &Env) -> Result<Rig> {
    let cam_id = match camera {
        Some(id) => id,
        None => {
            let comp = proj.comp(cid).cloned().ok_or(EngineError::NoComp)?;
            let name = comp.unique_layer_name("Camera 1");
            let cam = build::layer(proj, &comp, &name, LayerSource::Camera, (comp.width, comp.height), None);
            let id = cam.id;
            // The top camera is the active one.
            proj.comp_mut(cid).ok_or(EngineError::NoComp)?.layers.insert(0, cam);
            id
        }
    };
    let comp = proj.comp(cid).cloned().ok_or(EngineError::NoComp)?;
    let cam = comp.layer(cam_id).ok_or(EngineError::NoComp)?;
    let target = look_target(&env.ctx(proj, cid, &comp), cam);
    if !(target.x.is_finite() && target.y.is_finite() && target.z.is_finite()) {
        return Err(bad("camera.createRig", "the camera's position is not finite"));
    }
    let at = comp.layers.iter().position(|l| l.id == cam_id).unwrap_or(0);
    let mut ids = [cam_id; 3];
    let mut parent = None;
    let mut position = arr(target);
    for (i, part) in ["Pan", "Dolly", "Orbit"].into_iter().enumerate() {
        let name = format!("{prefix} {part}");
        let (id, anchor) = add_null(proj, cid, &NullSpec { name: &name, three_d: true, position, parent, at: at + i })?;
        ids[i] = id;
        parent = Some(id);
        // The next null sits on this one's Anchor Point, which is on the target.
        position = anchor;
    }
    let [pan, dolly, orbit] = ids;
    Ok(Rig { camera: cam_id, pan, dolly, orbit, target })
}

/// `camera.createRig {comp?, camera?, name?}`: three chained 3D nulls drive the camera, all at
/// what it looks at: moving Pan moves the whole rig, Dolly's Z Position pushes it in along the
/// comp's depth, and turning Orbit swings the camera around its target. The picture is the same
/// before and after. The camera is the given one, else the comp's active camera, else a new one.
fn create_rig(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "camera.createRig";
    let cid = comp_id(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let camera = match p.get("camera").filter(|v| !v.is_null()) {
        Some(v) => Some(resolve_layer(comp, v).ok_or_else(|| bad(c, format!("no layer {v}")))?),
        None => comp.active_camera(s.time_of(cid)).map(|l| l.id),
    };
    if let Some(l) = camera.and_then(|id| comp.layer(id)) {
        check_rig_camera(l, c)?;
    }
    let prefix = str_p(p, "name").map(str::trim).filter(|n| !n.is_empty()).unwrap_or("Camera Rig").to_string();
    // The time `layer.setParent` compensates at.
    let env = Env::of(s, s.time());
    // The compensation is worked out against the project that already holds the rig's nulls.
    let mut staged = (*s.project).clone();
    let rig = build_rig(&mut staged, cid, camera, &prefix, &env)?;
    let fixes = with_project(s, staged, |s| parent_fixes(s, cid, &[rig.camera], Some(rig.orbit)));
    if !fixes.iter().any(|fix| fix.layer == rig.camera) {
        return Err(bad(c, "the camera's view can't be kept under a rig"));
    }
    let rig = s.edit("Create Camera Rig", None, |proj, st| {
        let rig = build_rig(proj, cid, camera, &prefix, &env)?;
        let cam = layer_mut(proj, cid, rig.camera)?;
        cam.parent = Some(rig.orbit);
        if let Some(fix) = fixes.iter().find(|fix| fix.layer == rig.camera) {
            fix.apply(cam);
        }
        st.selected_layers = vec![rig.pan];
        st.selected_props.clear();
        st.selected_keys.clear();
        Ok(rig)
    })?;
    Ok(json!({"camera": rig.camera.0, "pan": rig.pan.0, "dolly": rig.dolly.0, "orbit": rig.orbit.0, "target": arr(rig.target)}))
}

// spread in Z

fn scale_speeds(key: &mut Keyframe, k: f64) {
    for ease in key.in_ease.iter_mut().chain(&mut key.out_ease) {
        ease.speed *= k;
    }
}

/// Scale a layer by `k` about the point `eye` of its parent's space: Position (every key, with
/// its spatial handles and speeds; X/Y/Z Position too when separated) moves along its line from
/// `eye`, and Scale is multiplied. Seen from `eye` the layer looks the same at every time.
fn scale_about(tr: &mut PropGroup, eye: [f64; 3], k: f64) {
    for (name, e) in ["positionX", "positionY", "positionZ"].into_iter().zip(eye) {
        let Some(pr) = tr.get_mut(name) else { continue };
        pr.value = KV::Scalar(e + (pr.value.as_f64() - e) * k);
        for key in &mut pr.keys {
            key.value = KV::Scalar(e + (key.value.as_f64() - e) * k);
            scale_speeds(key, k);
        }
    }
    if let Some(pr) = tr.get_mut("position") {
        let about = |v: &KV| {
            let q = v.as_vec3();
            KV::Vec3([eye[0] + (q[0] - eye[0]) * k, eye[1] + (q[1] - eye[1]) * k, eye[2] + (q[2] - eye[2]) * k])
        };
        pr.value = about(&pr.value);
        for key in &mut pr.keys {
            key.value = about(&key.value);
            key.spatial_in = key.spatial_in.map(|x| x * k);
            key.spatial_out = key.spatial_out.map(|x| x * k);
            scale_speeds(key, k);
        }
    }
    if let Some(pr) = tr.get_mut("scale") {
        let by = |v: &KV| KV::Vec3(v.as_vec3().map(|x| x * k));
        pr.value = by(&pr.value);
        for key in &mut pr.keys {
            key.value = by(&key.value);
            scale_speeds(key, k);
        }
    }
}

/// A layer Spread in Z can move: an unparented layer (not a camera or light) whose Position (and
/// Scale, when it is compensated) is set by values, with a Z Position to move.
fn check_spread(l: &Layer, compensate: bool, c: &str) -> Result<()> {
    if l.is_camera() || l.is_light() {
        return Err(bad(c, format!("`{}` is a camera or light", l.name)));
    }
    if l.parent.is_some() {
        return Err(bad(c, format!("`{}` has a parent: spread its parent, or unparent it first", l.name)));
    }
    let Some(tr) = l.transform() else { return Err(bad(c, format!("`{}` has no transform", l.name))) };
    if tr.get("positionX").is_some() && tr.get("positionZ").is_none() {
        return Err(bad(c, format!("`{}` has separated Position dimensions without a Z Position", l.name)));
    }
    if has_expression(l, &["position", "positionX", "positionY", "positionZ"]) {
        return Err(bad(c, format!("`{}` has an expression on Position", l.name)));
    }
    if compensate && has_expression(l, &["scale"]) {
        return Err(bad(c, format!("`{}` has an expression on Scale (use compensate: false)", l.name)));
    }
    Ok(())
}

/// How much a layer grows when it is pushed `z` further from the camera and has to cover the same
/// part of the picture: `(distance + z) / distance`, the distance measured from the eye along
/// the camera's view axis.
fn spread_factor(ctx: &EvalCtx, l: &Layer, eye: Vec3, fwd: Vec3, z: f64, c: &str) -> Result<f64> {
    let Some(tr) = l.transform() else { return Err(bad(c, format!("`{}` has no transform", l.name))) };
    let distance = (Vec3::from(ctx.position(l, tr)) - eye).dot(fwd);
    let k = (distance + z) / distance;
    if !distance.is_finite() || distance < camera::NEAR || !k.is_finite() {
        return Err(bad(c, format!("`{}` is at or behind the camera (use compensate: false)", l.name)));
    }
    Ok(k)
}

/// `layer.spreadZ {layers?, depth, compensate?}`: make the layers 3D and push them apart in depth,
/// the first staying where it is and the last going `depth` pixels back. With `compensate` (the
/// default) each layer is scaled about the active camera's eye, so the camera frames it as before
/// (at the current time when the camera moves): its Position, and every Position key, moves along
/// the line from the eye, and Scale grows by the same factor. Without it only Z Position moves.
/// Explicit `layers` are taken in the order given, selected layers from the top of the stack down.
fn spread_z(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "layer.spreadZ";
    let depth = f_p(p, "depth").filter(|d| d.is_finite() && *d > 0.0).ok_or_else(|| bad(c, "depth: the total Z distance in pixels (above 0)"))?;
    let compensate = b_p(p, "compensate").unwrap_or(true);
    let explicit = p.get("layers").is_some_and(Value::is_array);
    let (cid, ids) = layers_p(s, p)?;
    if ids.is_empty() {
        return Err(bad(c, "choose two or more layers (`layers`, or select them)"));
    }
    let mut ids = unique(unlocked(s, cid, ids, c)?);
    let env = Env::of(s, s.time_of(cid));
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    if !explicit {
        ids.sort_by_key(|id| comp.layers.iter().position(|l| l.id == *id));
    }
    if ids.len() < 2 {
        return Err(bad(c, "choose two or more unlocked layers"));
    }
    let ctx = env.ctx(&s.project, cid, comp);
    let cam = camera::active_camera(&ctx);
    let (eye, fwd) = (cam.eye, cam.forward());
    let last = (ids.len() - 1) as f64;
    // (layer, how far back, scale about the eye)
    let mut plan: Vec<(LayerId, f64, f64)> = vec![];
    for (i, id) in ids.iter().enumerate() {
        let l = comp.layer(*id).ok_or(EngineError::NoComp)?;
        check_spread(l, compensate, c)?;
        let z = depth * i as f64 / last;
        let k = if compensate && i > 0 { spread_factor(&ctx, l, eye, fwd, z, c)? } else { 1.0 };
        plan.push((*id, z, k));
    }
    let eye = arr(eye);
    s.edit("Spread Layers in Z", None, |proj, _| {
        for (id, z, k) in &plan {
            let l = layer_mut(proj, cid, *id)?;
            l.switches.three_d = true;
            let Some(tr) = l.transform_mut() else { continue };
            if !compensate {
                offset_position(tr, [0.0, 0.0, *z]);
            } else if *k != 1.0 {
                scale_about(tr, eye, *k);
            }
        }
        Ok(())
    })?;
    Ok(json!({"layers": ids.iter().map(|l| l.0).collect::<Vec<_>>(), "depth": depth, "compensate": compensate}))
}

// keyframes

/// `keys.duplicate {offset}`: copy the selected keyframes `offset` seconds later (earlier when
/// negative) on their own properties, with their interpolation. A copy that lands on a key
/// replaces its value. The copies become the selection. Keys of locked layers are left alone.
fn duplicate_keys(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "keys.duplicate";
    let offset = f_p(p, "offset").filter(|o| o.is_finite()).ok_or_else(|| bad(c, "offset: seconds to copy the keyframes by (not 0)"))?;
    let d = Tick::from_seconds_f64(offset);
    if d == Tick::ZERO {
        return Err(bad(c, "offset: seconds to copy the keyframes by (not 0)"));
    }
    let cid = s.active_comp_id().ok_or(EngineError::NoComp)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let sel = super::prop::editable_keys(comp, &s.state.selected_keys);
    if sel.is_empty() {
        return Err(bad(c, "select keyframes first (keys of locked layers can't be copied)"));
    }
    let made = s.edit("Duplicate Keyframes", None, |proj, st| {
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        let mut groups: std::collections::BTreeMap<(LayerId, Uid), Vec<Tick>> = Default::default();
        for k in &sel {
            groups.entry((k.layer, k.prop)).or_default().push(k.time);
        }
        let mut made: Vec<KeyRef> = vec![];
        for ((lid, uid), times) in groups {
            let Some(pr) = comp.layer_mut(lid).and_then(|l| l.props.find_mut(uid)) else { continue };
            // Every copy is taken before any is written, so a copy never copies a copy.
            let copies: Vec<Keyframe> = pr.keys.iter().filter(|k| times.contains(&k.time)).map(|k| Keyframe { time: k.time + d, ..k.clone() }).collect();
            for copy in copies {
                made.push(KeyRef { layer: lid, prop: uid, time: copy.time });
                effectcraft_keyframe::set_key(&mut pr.keys, copy);
            }
        }
        if made.is_empty() {
            return Err(bad(c, "the selected keyframes no longer exist"));
        }
        st.selected_keys = made.clone();
        Ok(made)
    })?;
    Ok(json!({"keys": made.len(), "offset": offset}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "layer.parentToNull",
            "Parent to New Null",
            [],
            None,
            "{comp?, layers? (default selected), name? (default Null)} → {null, layers}: adds one null (3D when a layer is) at the average of the layers' anchor points, above the topmost of them, and parents the layers to it without moving them; a layer whose parent is among them keeps it",
            has_layers,
            parent_to_null
        ),
        cmd!(
            "camera.createRig",
            "Create Camera Rig",
            [],
            None,
            "{comp?, camera? (layer; default the active camera; a new camera when the comp has none), name? (prefix of the null names; default Camera Rig)} → {camera, pan, dolly, orbit, target}: three chained 3D nulls Pan → Dolly → Orbit → camera at what the camera looks at; the picture stays the same",
            has_comp,
            create_rig
        ),
        cmd!(
            "layer.spreadZ",
            "Spread Layers in Z",
            [],
            None,
            "{comp?, layers? (in order; first stays nearest; default the selected layers from the top down), depth (total Z distance in px; above 0), compensate?: bool (default true; scales and moves each layer so the active camera frames it as before)} → {layers, depth, compensate}: makes the layers 3D; parented layers are refused",
            has_layers,
            spread_z
        ),
        cmd!(
            "keys.duplicate",
            "Duplicate Keyframes",
            [],
            None,
            "{offset (seconds; not 0)} → {keys, offset}: copies the selected keyframes offset in time on their own properties and selects the copies",
            has_keys,
            duplicate_keys
        ),
    ]
}
