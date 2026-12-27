//! High-level studio motion-graphics workflows (one undo step each):
//! - `mask.placeBehindSubject`: isolates a subject on top (Object Matte + optional Light Wrap) so
//!   text, 3D models, or graphics sit naturally behind a person.
//! - `effect.addEnergyBeam`: attaches & configures Energy Beam (Beam, Layer Masks, or auto-wired
//!   Text / Alpha Layer neon outline on a fresh solid).
//! - `effect.addReframe360`: attaches & configures Reframe 360 virtual camera reframing.
//! - `rig.followLeader`: chains follower layers to trail behind a leader with smooth time delay.
//! - `trail.addMotionRibbon`: creates staggered echo copies behind a layer with fade & scale decay.

use effectcraft_color::Label;
use effectcraft_keyframe::Value as KV;
use effectcraft_keyframe::driver::{Driver, DriverKind, Spring};
use effectcraft_project::build::{self, Ids};
use effectcraft_project::{Expression, ItemKind, LayerId, LayerSource, Node, Solid};
use serde_json::{Value, json};

use super::{CommandSpec, b_p, bad, comp_id, f_p, has_comp, has_layers, layer_mut, layer_p, resolve_layer};
use crate::{EngineError, Result, Session, cmd};

fn hex_color(s: &str) -> Option<[f64; 4]> {
    let h = s.trim().trim_start_matches('#');
    if h.len() != 6 && h.len() != 8 {
        return None;
    }
    let byte = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).ok().map(|v| f64::from(v) / 255.0);
    Some([byte(0)?, byte(2)?, byte(4)?, if h.len() == 8 { byte(6)? } else { 1.0 }])
}

fn color_p(p: &Value, key: &str) -> Option<[f64; 4]> {
    match p.get(key)? {
        Value::String(s) => hex_color(s),
        Value::Array(a) if a.len() >= 3 => {
            let r = a[0].as_f64()?;
            let g = a[1].as_f64()?;
            let b = a[2].as_f64()?;
            let al = a.get(3).and_then(Value::as_f64).unwrap_or(1.0);
            Some([r, g, b, al])
        }
        _ => None,
    }
}

fn enum_from_str(opts: &[&str], v: &Value) -> Option<u32> {
    if let Some(n) = v.as_u64() {
        return (n < opts.len() as u64).then_some(n as u32);
    }
    let s = v.as_str()?;
    opts.iter().position(|o| o.eq_ignore_ascii_case(s)).map(|i| i as u32)
}

/// `mask.placeBehindSubject`: place an element (text/3D/shape) behind a foreground subject by
/// duplicating the foreground layer above the element, adding Object Matte to isolate the subject,
/// and optionally adding Light Wrap so bright elements bleed naturally around the subject's edges.
fn place_behind_subject(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "mask.placeBehindSubject";
    let cid = comp_id(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;

    let fg_id = match p.get("foreground") {
        Some(v) => resolve_layer(comp, v).ok_or_else(|| bad(C, "unknown `foreground` layer"))?,
        None => s.state.selected_layers.first().copied().ok_or_else(|| bad(C, "pass `foreground` layer id or select a layer"))?,
    };
    let elem_id = match p.get("element") {
        Some(v) => Some(resolve_layer(comp, v).ok_or_else(|| bad(C, "unknown `element` layer"))?),
        None => s.state.selected_layers.get(1).copied(),
    };
    if elem_id == Some(fg_id) {
        return Err(bad(C, "`foreground` and `element` must be different layers"));
    }

    let feather = f_p(p, "feather").unwrap_or(2.0).clamp(0.0, 100.0);
    let add_wrap = b_p(p, "lightWrap").unwrap_or(true);
    let wrap_width = f_p(p, "wrapWidth").unwrap_or(18.0).clamp(0.0, 200.0);
    let wrap_intensity = f_p(p, "wrapIntensity").unwrap_or(45.0).clamp(0.0, 200.0);

    let matte_spec = effectcraft_effects::lookup("ec.matte.objectmatte").ok_or_else(|| bad(C, "Object Matte effect not found"))?;
    let wrap_spec = effectcraft_effects::lookup("ec.keying.lightwrap").ok_or_else(|| bad(C, "Light Wrap effect not found"))?;

    let fg_layer = comp.layer(fg_id).ok_or_else(|| bad(C, "foreground layer not found"))?;
    let fg_size = effectcraft_render::effect_bounds(&s.project, comp, fg_layer).0;
    let obj_pt = match p.get("objectPoint").and_then(Value::as_array) {
        Some(a) if a.len() >= 2 => [a[0].as_f64().unwrap_or(fg_size[0] * 0.5), a[1].as_f64().unwrap_or(fg_size[1] * 0.5)],
        _ => [fg_size[0] * 0.5, fg_size[1] * 0.5],
    };

    let (top_id, matte_uid, wrap_uid) = s.edit("Place Behind Subject", None, |proj, st| {
        let mut next = proj.next_id;
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        let fg_idx = comp.layers.iter().position(|l| l.id == fg_id).ok_or_else(|| bad(C, "foreground layer missing"))?;
        let mut dup = comp.layers[fg_idx].clone();
        dup.id = LayerId(next);
        next += 1;
        dup.name = format!("{} (Subject Matte)", dup.name);
        dup.props.reassign_uids(&mut next);

        let fx = dup.props.sub_mut("effects").ok_or_else(|| bad(C, "foreground layer cannot hold effects"))?;
        let mut matte = effectcraft_effects::instantiate(matte_spec, &mut Ids(&mut next), "Object Matte", fg_size);
        if let Some(pt) = matte.prop_mut("objectPoint") {
            pt.value = KV::Vec2(obj_pt);
        }
        if let Some(f) = matte.prop_mut("objectMatte/feather") {
            f.value = KV::Scalar(feather);
        }
        let matte_uid = matte.uid;
        fx.children.push(Node::Group(matte));

        let mut wrap_uid = None;
        if add_wrap {
            let mut lw = effectcraft_effects::instantiate(wrap_spec, &mut Ids(&mut next), "Light Wrap", fg_size);
            if let Some(bg) = lw.prop_mut("backgroundLayer") {
                bg.value = KV::Layer(elem_id.or(Some(fg_id)).map(|id| id.0));
            }
            if let Some(w) = lw.prop_mut("width") {
                w.value = KV::Scalar(wrap_width);
            }
            if let Some(int) = lw.prop_mut("intensity") {
                int.value = KV::Scalar(wrap_intensity);
            }
            wrap_uid = Some(lw.uid);
            fx.children.push(Node::Group(lw));
        }

        // Stack order (index 0 = top): [Subject Matte, Element, Background/Foreground original]
        let top_id = dup.id;
        if let Some(eid) = elem_id {
            let e_idx = comp.layers.iter().position(|l| l.id == eid);
            if let Some(e_idx) = e_idx {
                // Ensure element sits directly above original foreground layer
                let elem = comp.layers.remove(e_idx);
                let new_fg_idx = comp.layers.iter().position(|l| l.id == fg_id).unwrap_or(0);
                comp.layers.insert(new_fg_idx, elem);
                comp.layers.insert(new_fg_idx, dup);
            } else {
                comp.layers.insert(fg_idx, dup);
            }
        } else {
            comp.layers.insert(fg_idx, dup);
        }

        proj.next_id = next;
        st.selected_layers = vec![top_id];
        Ok((top_id, matte_uid, wrap_uid))
    })?;

    Ok(json!({
        "subjectLayer": top_id.0,
        "foregroundLayer": fg_id.0,
        "elementLayer": elem_id.map(|id| id.0),
        "matteEffect": matte_uid,
        "lightWrapEffect": wrap_uid,
    }))
}

/// `effect.addEnergyBeam`: add and configure Energy Beam on a layer, or auto-create a transparent
/// Energy Beam solid tracing a `textLayer` when `textLayer` is specified without `layer`.
fn add_energy_beam(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "effect.addEnergyBeam";
    let cid = comp_id(s, p)?;
    let spec = effectcraft_effects::lookup("ec.generate.energybeam").ok_or_else(|| bad(C, "Energy Beam effect not registered"))?;

    let (comp_w, comp_h, comp_par, text_lid) = {
        let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
        let tl = match p.get("textLayer") {
            Some(v) => Some(resolve_layer(comp, v).ok_or_else(|| bad(C, "unknown `textLayer`"))?),
            None => None,
        };
        (comp.width, comp.height, comp.pixel_aspect, tl)
    };

    let explicit_layer = p.get("layer").is_some();
    let create_overlay = !explicit_layer && text_lid.is_some();

    let preset_idx = p.get("preset").and_then(|v| enum_from_str(&effectcraft_effects::energy_beam::PRESETS, v));
    let core_idx = p
        .get("coreType")
        .and_then(|v| enum_from_str(&effectcraft_effects::energy_beam::CORE_TYPES, v))
        .or_else(|| text_lid.map(|_| 2));
    let comp_mode_idx = p.get("compositeMode").and_then(|v| enum_from_str(&effectcraft_effects::energy_beam::COMPOSITE_MODES, v));
    let glow_col = color_p(p, "glowColor");
    let intensity = f_p(p, "glowIntensity");
    let spread = f_p(p, "glowSpread");
    let core_size = f_p(p, "coreSize");
    let start_off = f_p(p, "startOffset");
    let end_off = f_p(p, "endOffset");
    let evo = f_p(p, "maskEvolution");

    let target_lid = if create_overlay {
        None
    } else {
        Some(layer_p(s, p, C)?.1)
    };

    let (lid, fx_uid) = s.edit("Add Energy Beam", None, |proj, st| {
        let mut next = proj.next_id;
        let lid = if let Some(lid) = target_lid {
            lid
        } else {
            let folder = proj.folder_named("Solids").unwrap_or_else(|| proj.add_item("Solids", Label::Yellow, None, ItemKind::Folder));
            let name = "Energy Beam".to_string();
            let sid = proj.add_item(
                &name,
                Label::Cyan,
                Some(folder),
                ItemKind::Solid(Solid { color: [0.0, 0.0, 0.0], width: comp_w.max(1), height: comp_h.max(1), pixel_aspect: comp_par }),
            );
            let comp_snap = proj.comp(cid).ok_or(EngineError::NoComp)?.clone();
            let mut l = build::layer(proj, &comp_snap, &name, LayerSource::Solid { item: sid }, (comp_w.max(1), comp_h.max(1)), None);
            next = proj.next_id;
            let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
            let insert_at = text_lid.and_then(|tid| comp.layers.iter().position(|x| x.id == tid)).unwrap_or(0);
            let id = l.id;
            l.blend_mode = effectcraft_color::BlendMode::Screen;
            comp.layers.insert(insert_at, l);
            id
        };

        let size = {
            let comp = proj.comp(cid).ok_or(EngineError::NoComp)?;
            let l = comp.layer(lid).ok_or_else(|| bad(C, "target layer missing"))?;
            effectcraft_render::effect_bounds(proj, comp, l).0
        };

        let l = layer_mut(proj, cid, lid)?;
        let fx = l.props.sub_mut("effects").ok_or_else(|| bad(C, "this layer type cannot hold effects"))?;
        let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), "Energy Beam", size);
        if let Some(i) = preset_idx
            && let Some(pr) = g.prop_mut("preset")
        {
            pr.value = KV::Enum(i);
        }
        if let Some(i) = core_idx
            && let Some(pr) = g.prop_mut("coreType")
        {
            pr.value = KV::Enum(i);
        }
        if let Some(tl) = text_lid
            && let Some(pr) = g.prop_mut("textLayer")
        {
            pr.value = KV::Layer(Some(tl.0));
        }
        if let Some(c) = glow_col
            && let Some(pr) = g.prop_mut("glowColor")
        {
            pr.value = KV::Color(c);
        }
        if let Some(v) = intensity
            && let Some(pr) = g.prop_mut("glowIntensity")
        {
            pr.value = KV::Scalar(v);
        }
        if let Some(v) = spread
            && let Some(pr) = g.prop_mut("glowSpread")
        {
            pr.value = KV::Scalar(v);
        }
        if let Some(v) = core_size
            && let Some(pr) = g.prop_mut("coreSize")
        {
            pr.value = KV::Scalar(v);
        }
        if let Some(v) = start_off
            && let Some(pr) = g.prop_mut("startOffset")
        {
            pr.value = KV::Scalar(v);
        }
        if let Some(v) = end_off
            && let Some(pr) = g.prop_mut("endOffset")
        {
            pr.value = KV::Scalar(v);
        }
        if let Some(v) = evo
            && let Some(pr) = g.prop_mut("maskEvolution")
        {
            pr.value = KV::Scalar(v);
        }
        if let Some(i) = comp_mode_idx
            && let Some(pr) = g.prop_mut("compositeMode")
        {
            pr.value = KV::Enum(i);
        }
        let uid = g.uid;
        fx.children.push(Node::Group(g));
        proj.next_id = next;
        st.selected_layers = vec![lid];
        Ok((lid, uid))
    })?;

    Ok(json!({"layer": lid.0, "effect": fx_uid}))
}

/// `effect.addReframe360`: attach and configure Reframe 360 virtual 360° camera on a layer.
fn add_reframe360(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "effect.addReframe360";
    let (cid, lid) = layer_p(s, p, C)?;
    let spec = effectcraft_effects::lookup("ec.vr.reframe360").ok_or_else(|| bad(C, "Reframe 360 effect not registered"))?;
    let size = {
        let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
        let l = comp.layer(lid).ok_or_else(|| bad(C, "layer missing"))?;
        effectcraft_render::effect_bounds(&s.project, comp, l).0
    };

    let uid = s.edit("Add Reframe 360", None, |proj, _| {
        let mut next = proj.next_id;
        let l = layer_mut(proj, cid, lid)?;
        let fx = l.props.sub_mut("effects").ok_or_else(|| bad(C, "this layer type cannot hold effects"))?;
        let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), "Reframe 360", size);
        for (json_k, prop_k) in [
            ("pan", "pan"),
            ("tilt", "tilt"),
            ("rotate", "rotate"),
            ("zoom", "zoom"),
            ("lensCurve", "lensCurve"),
            ("motionBlur", "motionBlur"),
            ("motionBlurAngle", "motionBlurAngle"),
            ("chromaticAberration", "chromaticAberration"),
        ] {
            if let Some(v) = f_p(p, json_k)
                && let Some(pr) = g.prop_mut(prop_k)
            {
                pr.value = KV::Scalar(v);
            }
        }
        let uid = g.uid;
        fx.children.push(Node::Group(g));
        proj.next_id = next;
        Ok(uid)
    })?;

    Ok(json!({"layer": lid.0, "effect": uid}))
}

/// `rig.followLeader`: wire follower layers to smoothly trail a leader layer with staggered
/// time delay (`valueAtTime(time - delay * n)`), optional scale/opacity decay, and optional spring.
fn follow_leader(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "rig.followLeader";
    let cid = comp_id(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;

    let leader_id = match p.get("leader") {
        Some(v) => resolve_layer(comp, v).ok_or_else(|| bad(C, "unknown `leader` layer"))?,
        None => s.state.selected_layers.first().copied().ok_or_else(|| bad(C, "pass `leader` layer id"))?,
    };
    let leader_name = comp.layer(leader_id).ok_or_else(|| bad(C, "leader missing"))?.name.clone();

    let followers: Vec<LayerId> = match p.get("followers").and_then(Value::as_array) {
        Some(a) => a
            .iter()
            .filter_map(|v| resolve_layer(comp, v))
            .filter(|id| *id != leader_id)
            .collect(),
        None => s.state.selected_layers.iter().copied().filter(|id| *id != leader_id).collect(),
    };
    if followers.is_empty() {
        return Err(bad(C, "select or pass at least one follower layer besides `leader`"));
    }

    let delay = f_p(p, "delay").unwrap_or(0.08).clamp(0.0, 10.0);
    let follow_rot = b_p(p, "followRotation").unwrap_or(true);
    let scale_decay = f_p(p, "scaleDecay").unwrap_or(0.0).clamp(0.0, 0.5);
    let opacity_decay = f_p(p, "opacityDecay").unwrap_or(0.0).clamp(0.0, 0.5);
    let add_spring = b_p(p, "spring").unwrap_or(false);
    let escaped_leader = leader_name.replace('\\', "\\\\").replace('"', "\\\"");

    s.edit("Follow Leader", None, |proj, _| {
        let mut next = proj.next_id;
        for (i, &fid) in followers.iter().enumerate() {
            let step = (i + 1) as f64;
            let d = delay * step;
            let l = layer_mut(proj, cid, fid)?;
            if let Some(pos) = l.props.prop_mut("transform/position") {
                pos.expr = Some(Expression {
                    text: format!(r#"thisComp.layer("{escaped_leader}").transform.position.valueAtTime(time - {d:.4})"#),
                    enabled: true,
                });
                if add_spring {
                    pos.drivers.push(Driver::new(next, DriverKind::Spring(Spring { frequency: 4.0, damping: 0.45, amount: 1.0 })));
                    next += 1;
                }
            }
            if follow_rot
                && let Some(rot) = l.props.prop_mut("transform/rotation")
            {
                rot.expr = Some(Expression {
                    text: format!(r#"thisComp.layer("{escaped_leader}").transform.rotation.valueAtTime(time - {d:.4})"#),
                    enabled: true,
                });
            }
            if scale_decay > 1e-4
                && let Some(sc) = l.props.prop_mut("transform/scale")
            {
                let factor = (1.0 - scale_decay * step).max(0.05);
                sc.expr = Some(Expression {
                    text: format!(r#"thisComp.layer("{escaped_leader}").transform.scale.valueAtTime(time - {d:.4}) * {factor:.4}"#),
                    enabled: true,
                });
            }
            if opacity_decay > 1e-4
                && let Some(op) = l.props.prop_mut("transform/opacity")
            {
                let factor = (1.0 - opacity_decay * step).max(0.05);
                op.expr = Some(Expression {
                    text: format!(r#"thisComp.layer("{escaped_leader}").transform.opacity.valueAtTime(time - {d:.4}) * {factor:.4}"#),
                    enabled: true,
                });
            }
        }
        proj.next_id = next;
        Ok(())
    })?;

    Ok(json!({
        "leader": leader_id.0,
        "followers": followers.iter().map(|id| id.0).collect::<Vec<_>>(),
        "delay": delay,
    }))
}

/// `trail.addMotionRibbon`: duplicate a layer `count` times behind it with staggered delay,
/// progressive opacity fade, and subtle scale decay for instant kinetic motion trails.
fn add_motion_ribbon(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "trail.addMotionRibbon";
    let (cid, lid) = layer_p(s, p, C)?;
    let count = p.get("count").and_then(Value::as_u64).unwrap_or(5).clamp(1, 20) as usize;
    let delay_step = f_p(p, "delayStep").unwrap_or(0.04).clamp(0.005, 2.0);
    let opacity_falloff = f_p(p, "opacityFalloff").unwrap_or(0.16).clamp(0.0, 0.9);
    let scale_falloff = f_p(p, "scaleFalloff").unwrap_or(0.04).clamp(0.0, 0.5);

    let created = s.edit("Add Motion Ribbon Trail", None, |proj, _| {
        let mut next = proj.next_id;
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        let idx = comp.layers.iter().position(|l| l.id == lid).ok_or_else(|| bad(C, "layer missing"))?;
        let base = comp.layers[idx].clone();
        let escaped = base.name.replace('\\', "\\\\").replace('"', "\\\"");
        let mut ids = Vec::with_capacity(count);

        for i in 1..=count {
            let mut copy = base.clone();
            copy.id = LayerId(next);
            next += 1;
            copy.name = format!("{} Trail {i}", base.name);
            copy.props.reassign_uids(&mut next);
            let d = delay_step * i as f64;
            if let Some(pos) = copy.props.prop_mut("transform/position") {
                pos.expr = Some(Expression {
                    text: format!(r#"thisComp.layer("{escaped}").transform.position.valueAtTime(time - {d:.4})"#),
                    enabled: true,
                });
            }
            if let Some(rot) = copy.props.prop_mut("transform/rotation") {
                rot.expr = Some(Expression {
                    text: format!(r#"thisComp.layer("{escaped}").transform.rotation.valueAtTime(time - {d:.4})"#),
                    enabled: true,
                });
            }
            if let Some(sc) = copy.props.prop_mut("transform/scale") {
                let factor = (1.0 - scale_falloff * i as f64).max(0.1);
                sc.expr = Some(Expression {
                    text: format!(r#"thisComp.layer("{escaped}").transform.scale.valueAtTime(time - {d:.4}) * {factor:.4}"#),
                    enabled: true,
                });
            }
            if let Some(op) = copy.props.prop_mut("transform/opacity") {
                let factor = (1.0 - opacity_falloff * i as f64).max(0.05);
                op.expr = Some(Expression {
                    text: format!(r#"thisComp.layer("{escaped}").transform.opacity.valueAtTime(time - {d:.4}) * {factor:.4}"#),
                    enabled: true,
                });
            }
            ids.push(copy.id);
            // Insert directly below the leader (larger index = behind in stack)
            comp.layers.insert(idx + i, copy);
        }
        proj.next_id = next;
        Ok(ids)
    })?;

    Ok(json!({
        "leader": lid.0,
        "trails": created.iter().map(|id| id.0).collect::<Vec<_>>(),
        "delayStep": delay_step,
    }))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "mask.placeBehindSubject",
            "Place Behind Subject…",
            ["Layer", "Mask"],
            None,
            "{foreground?: layer, element?: layer, objectPoint?: [x,y], feather?: px, lightWrap?: bool, wrapWidth?: px, wrapIntensity?: pct}",
            has_comp,
            place_behind_subject
        ),
        cmd!(
            "effect.addEnergyBeam",
            "Add Energy Beam…",
            ["Effect", "Generate"],
            None,
            "{layer?, textLayer?, preset?: default|neon|electric|fire|plasma|laser|portal|ghost|solar|pulse|arc|custom, coreType?: beam|layerMasks|textLayer, glowColor?: hex|[r,g,b], glowIntensity?, glowSpread?, coreSize?, startOffset?, endOffset?, maskEvolution?, compositeMode?}",
            has_comp,
            add_energy_beam
        ),
        cmd!(
            "effect.addReframe360",
            "Add Reframe 360…",
            ["Effect", "Immersive Video"],
            None,
            "{layer?, pan?: deg, tilt?: deg, rotate?: deg, zoom?: deg, lensCurve?: -100..100, motionBlur?: 0..100, motionBlurAngle?: deg, chromaticAberration?: 0..50}",
            has_layers,
            add_reframe360
        ),
        cmd!(
            "rig.followLeader",
            "Follow Leader…",
            ["Layer", "Rig"],
            None,
            "{leader?: layer, followers?: [layer], delay?: sec, followRotation?: bool, scaleDecay?: 0..0.5, opacityDecay?: 0..0.5, spring?: bool}",
            has_comp,
            follow_leader
        ),
        cmd!(
            "trail.addMotionRibbon",
            "Add Motion Ribbon Trail…",
            ["Layer", "Rig"],
            None,
            "{layer?, count?: 1..20, delayStep?: sec, opacityFalloff?: 0..0.9, scaleFalloff?: 0..0.5}",
            has_layers,
            add_motion_ribbon
        ),
    ]
}
