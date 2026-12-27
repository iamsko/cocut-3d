//! JSON Command API for CoCut Animate 2D (`anim2d.*`), shared by in-process studio hosts
//! and the standalone `cocut-mod-anim2d` IPC sidecar binary.

use serde_json::{Value, json};

use crate::cel_timeline::{BrushStyle, FrameTag, StrokePoint};
use crate::lip_sync::{LipSyncConfig, analyze_voiceover_pcm};
use crate::math::{Rgba8, Vec2, sanitize_f32};
use crate::project::Animate2DProject;
use crate::rig_ik::{
    Bone, IkChain, IkSolverKind, JointLimit, Skeleton, SkinnedMesh, SpringBoneConfig,
    bind_mesh_to_skeleton, deform_skinned_mesh,
};
use crate::state_machine::apply_pose_to_skeleton;

/// All canonical Animate 2D command IDs.
pub const COMMAND_IDS: &[&str] = &[
    "anim2d.newProject",
    "anim2d.addCelStroke",
    "anim2d.setOnionSkin",
    "anim2d.createSkeleton",
    "anim2d.solveIk",
    "anim2d.bindMesh",
    "anim2d.autoLipSync",
    "anim2d.setStateTrigger",
    "anim2d.renderFrameRgba",
];

/// Return canonical JSON command descriptors compatible with `cocut_mods::filter_command_list_json`.
pub fn list_commands() -> Value {
    json!({
        "commands": [
            cmd_desc("anim2d.newProject", "New Animate 2D Project", "{ name?, width?, height?, fps?, totalFrames?, starterRig? }", true),
            cmd_desc("anim2d.addCelStroke", "Add Cel Stroke", "{ layerId?, frame?, points: [{x,y,pressure?}], color?: [r,g,b,a], width?, style?, tag?, hold? }", true),
            cmd_desc("anim2d.setOnionSkin", "Configure Onion Skin & Light Table", "{ enabled?, prevFrames?, nextFrames?, baseOpacity?, falloff?, keysOnly?, prevTint?, nextTint?, lightTableRotationDeg? }", true),
            cmd_desc("anim2d.createSkeleton", "Create 2D Skeleton", "{ preset?: 'humanoid', bones?: [...], ikChains?: [...] }", true),
            cmd_desc("anim2d.solveIk", "Solve 2-Bone / FABRIK IK", "{ chainId?, boneIds?, target: [x,y], solver?, poleFlip?, maxIterations?, tolerance?, weight?, dtSec? }", true),
            cmd_desc("anim2d.bindMesh", "Bind Mesh to Skeleton", "{ name?, origin?: [x,y], size?: [w,h], cols?, rows?, fillColor?, falloffPower? }", true),
            cmd_desc("anim2d.autoLipSync", "Auto Voiceover Lip-Sync", "{ samples: [f32], sampleRate?, channels?, fps?, silenceThresholdDb?, coarticulationFrames?, minHoldFrames? }", true),
            cmd_desc("anim2d.setStateTrigger", "Fire State Machine Trigger", "{ trigger: 'Idle'|'Talk'|'Walk'|'Wave'|'React'|string, dtSec? }", true),
            cmd_desc("anim2d.renderFrameRgba", "Render RGBA Frame / Sequence", "{ frame?, frameCount?, includeOnionSkin?, transparentBg?, maxWidth?, maxHeight?, includePixels? }", false),
        ]
    })
}

fn cmd_desc(id: &str, label: &str, params: &str, journal: bool) -> Value {
    json!({ "id": id, "label": label, "params": params, "journal": journal })
}

/// Dispatch a JSON command against `project`, returning a JSON result payload.
pub fn execute_command(
    project: &mut Animate2DProject,
    command: &str,
    params: Value,
) -> Result<Value, String> {
    match command {
        "anim2d.newProject" => cmd_new_project(project, &params),
        "anim2d.addCelStroke" => cmd_add_cel_stroke(project, &params),
        "anim2d.setOnionSkin" => cmd_set_onion_skin(project, &params),
        "anim2d.createSkeleton" => cmd_create_skeleton(project, &params),
        "anim2d.solveIk" => cmd_solve_ik(project, &params),
        "anim2d.bindMesh" => cmd_bind_mesh(project, &params),
        "anim2d.autoLipSync" => cmd_auto_lip_sync(project, &params),
        "anim2d.setStateTrigger" => cmd_set_state_trigger(project, &params),
        "anim2d.renderFrameRgba" => cmd_render_frame_rgba(project, &params),
        other => Err(format!("unknown Animate 2D command `{other}`")),
    }
}

fn cmd_new_project(project: &mut Animate2DProject, params: &Value) -> Result<Value, String> {
    let name = params.get("name").and_then(Value::as_str).unwrap_or("Untitled Animate 2D");
    let width = get_u32(params, "width", 1280);
    let height = get_u32(params, "height", 720);
    let fps = get_f32(params, "fps", 24.0);
    let total_frames = get_u32(params, "totalFrames", 72);
    let starter_rig = params.get("starterRig").and_then(Value::as_bool).unwrap_or(true);

    *project = Animate2DProject::new(name, width, height, fps, total_frames, starter_rig);
    Ok(json!({
        "name": project.name,
        "width": project.timeline.width,
        "height": project.timeline.height,
        "fps": project.timeline.fps,
        "totalFrames": project.timeline.total_frames,
        "boneCount": project.skeleton.bones.len(),
        "meshCount": project.meshes.len(),
    }))
}

fn cmd_add_cel_stroke(project: &mut Animate2DProject, params: &Value) -> Result<Value, String> {
    let default_layer = project.timeline.layers.first().map_or(1, |l| l.id);
    let layer_id = params.get("layerId").and_then(Value::as_u64).unwrap_or(default_layer);
    let frame = get_u32(params, "frame", project.timeline.current_frame);
    let width = get_f32(params, "width", 5.0);
    let color = parse_rgba(params.get("color")).unwrap_or(Rgba8::WHITE);
    let style = parse_brush_style(params.get("style").and_then(Value::as_str));

    if let (Some(tag_str), Some(hold)) = (
        params.get("tag").and_then(Value::as_str),
        params.get("hold").and_then(Value::as_u64),
    ) {
        let tag = parse_frame_tag(tag_str);
        let safe_hold = u32::try_from(hold).unwrap_or(u32::MAX);
        project.timeline.set_frame_exposure(layer_id, frame, tag, safe_hold)?;
    }

    let points = parse_stroke_points(params.get("points"))?;
    let stroke_id = project.timeline.add_stroke(layer_id, frame, points, color, width, style)?;
    project.bump_revision();
    Ok(json!({
        "strokeId": stroke_id,
        "layerId": layer_id,
        "frame": frame,
    }))
}

fn cmd_set_onion_skin(project: &mut Animate2DProject, params: &Value) -> Result<Value, String> {
    let os = &mut project.timeline.onion_skin;
    if let Some(enabled) = params.get("enabled").and_then(Value::as_bool) {
        os.enabled = enabled;
    }
    if let Some(prev) = params.get("prevFrames").and_then(Value::as_u64) {
        os.prev_frames = u32::try_from(prev).unwrap_or(8).min(8);
    }
    if let Some(next) = params.get("nextFrames").and_then(Value::as_u64) {
        os.next_frames = u32::try_from(next).unwrap_or(8).min(8);
    }
    if let Some(op) = params.get("baseOpacity").and_then(Value::as_f64) {
        os.base_opacity = sanitize_f32(op as f32, 0.42).clamp(0.0, 1.0);
    }
    if let Some(falloff) = params.get("falloff").and_then(Value::as_f64) {
        os.falloff = sanitize_f32(falloff as f32, 0.58).clamp(0.1, 1.0);
    }
    if let Some(ko) = params.get("keysOnly").and_then(Value::as_bool) {
        os.keys_only = ko;
    }
    if let Some(c) = parse_rgba(params.get("prevTint")) {
        os.prev_tint = c;
    }
    if let Some(c) = parse_rgba(params.get("nextTint")) {
        os.next_tint = c;
    }
    if let Some(rot) = params.get("lightTableRotationDeg").and_then(Value::as_f64) {
        project.timeline.light_table.rotation_deg = sanitize_f32(rot as f32, 0.0) % 360.0;
    }
    project.bump_revision();
    Ok(json!({
        "enabled": project.timeline.onion_skin.enabled,
        "prevFrames": project.timeline.onion_skin.prev_frames,
        "nextFrames": project.timeline.onion_skin.next_frames,
        "baseOpacity": project.timeline.onion_skin.base_opacity,
        "lightTableRotationDeg": project.timeline.light_table.rotation_deg,
    }))
}

fn cmd_create_skeleton(project: &mut Animate2DProject, params: &Value) -> Result<Value, String> {
    if params.get("preset").and_then(Value::as_str) == Some("humanoid") {
        project.install_humanoid_starter_rig();
        project.bump_revision();
        return Ok(json!({
            "preset": "humanoid",
            "boneCount": project.skeleton.bones.len(),
            "ikChainCount": project.skeleton.ik_chains.len(),
        }));
    }
    let Some(bone_arr) = params.get("bones").and_then(Value::as_array) else {
        return Err("createSkeleton requires `preset: \"humanoid\"` or a `bones` array".into());
    };
    let mut skel = Skeleton::new();
    for (idx, item) in bone_arr.iter().enumerate() {
        let id = get_u32(item, "id", (idx + 1) as u32);
        let name = item.get("name").and_then(Value::as_str).unwrap_or("Bone");
        let parent = item.get("parent").and_then(Value::as_u64).and_then(|v| u32::try_from(v).ok());
        let pos = parse_vec2(item.get("localPos")).unwrap_or(Vec2::ZERO);
        let rot = get_f32(item, "localRotationRad", get_f32(item, "localRotationDeg", 0.0).to_radians());
        let length = get_f32(item, "length", 48.0);
        let mut bone = Bone::new(id, name, parent, pos, rot, length);
        if let (Some(min_d), Some(max_d)) = (
            item.get("minAngleDeg").and_then(Value::as_f64),
            item.get("maxAngleDeg").and_then(Value::as_f64),
        ) {
            bone.limit = Some(JointLimit::new(min_d as f32, max_d as f32));
        }
        if item.get("spring").and_then(Value::as_bool).unwrap_or(false) {
            bone.spring = Some(SpringBoneConfig::default());
        }
        skel.add_bone(bone);
    }
    if let Some(chains) = params.get("ikChains").and_then(Value::as_array) {
        for (idx, c) in chains.iter().enumerate() {
            let bone_ids: Vec<u32> = c
                .get("boneIds")
                .and_then(Value::as_array)
                .map(|arr| arr.iter().filter_map(Value::as_u64).filter_map(|v| u32::try_from(v).ok()).collect())
                .unwrap_or_default();
            if bone_ids.is_empty() {
                continue;
            }
            skel.ik_chains.push(IkChain {
                id: get_u32(c, "id", (idx + 1) as u32),
                name: c.get("name").and_then(Value::as_str).unwrap_or("IK Chain").into(),
                bone_ids,
                target: parse_vec2(c.get("target")).unwrap_or(Vec2::ZERO),
                pole_flip: c.get("poleFlip").and_then(Value::as_bool).unwrap_or(false),
                solver: parse_ik_solver(c.get("solver").and_then(Value::as_str)),
                tolerance: get_f32(c, "tolerance", 0.5),
                max_iterations: get_u32(c, "maxIterations", 24),
                weight: get_f32(c, "weight", 1.0),
            });
        }
    }
    project.skeleton = skel;
    project.bump_revision();
    Ok(json!({
        "boneCount": project.skeleton.bones.len(),
        "ikChainCount": project.skeleton.ik_chains.len(),
    }))
}

fn cmd_solve_ik(project: &mut Animate2DProject, params: &Value) -> Result<Value, String> {
    let target = parse_vec2(params.get("target"))
        .ok_or_else(|| "solveIk requires `target: [x, y]`".to_string())?;

    let result = if let Some(chain_id) = params.get("chainId").and_then(Value::as_u64) {
        let cid = u32::try_from(chain_id).unwrap_or(u32::MAX);
        if let Some(chain) = project.skeleton.ik_chains.iter_mut().find(|c| c.id == cid) {
            chain.target = target;
            if let Some(pf) = params.get("poleFlip").and_then(Value::as_bool) {
                chain.pole_flip = pf;
            }
            if let Some(s) = params.get("solver").and_then(Value::as_str) {
                chain.solver = parse_ik_solver(Some(s));
            }
        }
        project.skeleton.solve_ik_chain(cid)?
    } else {
        let bone_ids: Vec<u32> = params
            .get("boneIds")
            .and_then(Value::as_array)
            .map(|arr| arr.iter().filter_map(Value::as_u64).filter_map(|v| u32::try_from(v).ok()).collect())
            .unwrap_or_default();
        let chain = IkChain {
            id: 0,
            name: "AdHoc".into(),
            bone_ids,
            target,
            pole_flip: params.get("poleFlip").and_then(Value::as_bool).unwrap_or(false),
            solver: parse_ik_solver(params.get("solver").and_then(Value::as_str)),
            tolerance: get_f32(params, "tolerance", 0.25),
            max_iterations: get_u32(params, "maxIterations", 32),
            weight: get_f32(params, "weight", 1.0),
        };
        project.skeleton.solve_chain_spec(&chain)?
    };

    if let Some(dt) = params.get("dtSec").and_then(Value::as_f64) {
        project.skeleton.step_spring_physics(dt as f32);
    }
    project.bump_revision();
    Ok(json!({
        "iterations": result.iterations,
        "finalError": result.final_error,
        "converged": result.converged,
        "effectorPos": [result.effector_pos.x, result.effector_pos.y],
    }))
}

fn cmd_bind_mesh(project: &mut Animate2DProject, params: &Value) -> Result<Value, String> {
    let name = params.get("name").and_then(Value::as_str).unwrap_or("Rigged Cutout");
    let origin = parse_vec2(params.get("origin")).unwrap_or_else(|| {
        Vec2::new((project.timeline.width as f32) * 0.4, (project.timeline.height as f32) * 0.3)
    });
    let size = parse_vec2(params.get("size")).unwrap_or(Vec2::new(160.0, 220.0));
    let cols = get_u32(params, "cols", 8);
    let rows = get_u32(params, "rows", 10);
    let color = parse_rgba(params.get("fillColor")).unwrap_or(Rgba8::new(82, 134, 206, 230));
    let falloff = get_f32(params, "falloffPower", 2.0);

    let mut mesh = SkinnedMesh::from_grid(name, origin, size, cols, rows, color);
    bind_mesh_to_skeleton(&mut mesh, &project.skeleton, falloff);
    let mut deformed = Vec::new();
    deform_skinned_mesh(&mesh, &project.skeleton, &mut deformed);
    let v_count = mesh.rest_vertices.len();
    let t_count = mesh.indices.len();
    project.meshes.push(mesh);
    project.bump_revision();

    Ok(json!({
        "meshIndex": project.meshes.len().saturating_sub(1),
        "vertexCount": v_count,
        "triangleCount": t_count,
        "deformedCount": deformed.len(),
    }))
}

fn cmd_auto_lip_sync(project: &mut Animate2DProject, params: &Value) -> Result<Value, String> {
    let Some(sample_arr) = params.get("samples").and_then(Value::as_array) else {
        return Err("autoLipSync requires a `samples` array of f32 PCM values".into());
    };
    let mut samples = Vec::with_capacity(sample_arr.len());
    for v in sample_arr {
        samples.push(v.as_f64().unwrap_or(0.0) as f32);
    }
    let cfg = LipSyncConfig {
        sample_rate: get_u32(params, "sampleRate", 48_000),
        channels: get_u32(params, "channels", 1).clamp(1, 8) as u16,
        fps: get_f32(params, "fps", project.timeline.fps),
        silence_threshold_db: get_f32(params, "silenceThresholdDb", -42.0),
        coarticulation_frames: get_u32(params, "coarticulationFrames", 1),
        min_hold_frames: get_u32(params, "minHoldFrames", 2),
    };
    let track = analyze_voiceover_pcm(&samples, &cfg);
    let key_count = track.keyframes.len();
    let total_frames = track.total_frames;
    let preview: Vec<Value> = track
        .keyframes
        .iter()
        .take(32)
        .map(|k| json!({ "frame": k.frame, "viseme": k.viseme.code(), "confidence": k.confidence }))
        .collect();
    project.lip_sync = track;
    project.bump_revision();
    Ok(json!({
        "totalFrames": total_frames,
        "keyframeCount": key_count,
        "preview": preview,
    }))
}

fn cmd_set_state_trigger(project: &mut Animate2DProject, params: &Value) -> Result<Value, String> {
    let Some(trigger) = params.get("trigger").and_then(Value::as_str) else {
        return Err("setStateTrigger requires `trigger` string".into());
    };
    if !project.state_machine.fire_trigger(trigger) {
        return Err(format!("unknown state machine trigger `{trigger}`"));
    }
    let dt = get_f32(params, "dtSec", 0.0);
    if dt > 0.0 {
        project.state_machine.advance(dt);
    }
    let pose = project.state_machine.evaluate_pose();
    apply_pose_to_skeleton(&mut project.skeleton, &pose);
    if dt > 0.0 {
        project.skeleton.step_spring_physics(dt);
    }
    project.bump_revision();
    Ok(json!({
        "activeState": project.state_machine.active_state,
        "blendProgress": project.state_machine.blend_progress(),
        "posedBones": pose.bone_deltas.len(),
    }))
}

fn cmd_render_frame_rgba(project: &Animate2DProject, params: &Value) -> Result<Value, String> {
    let frame = get_u32(params, "frame", project.timeline.current_frame);
    let frame_count = get_u32(params, "frameCount", 1).clamp(1, 120);
    let include_onion = params.get("includeOnionSkin").and_then(Value::as_bool).unwrap_or(true);
    let transparent_bg = params
        .get("transparentBg")
        .and_then(Value::as_bool)
        .unwrap_or(project.transparent_export);
    let max_w = get_u32(params, "maxWidth", 0);
    let max_h = get_u32(params, "maxHeight", 0);

    if frame_count == 1 {
        let rendered = project.render_frame_rgba(frame, include_onion, transparent_bg, max_w, max_h);
        let non_zero_alpha = rendered.pixels.chunks_exact(4).filter(|p| p[3] > 0).count();
        Ok(json!({
            "frame": rendered.frame_index,
            "width": rendered.width,
            "height": rendered.height,
            "byteLength": rendered.pixels.len(),
            "visiblePixels": non_zero_alpha,
        }))
    } else {
        let seq = project.render_frame_sequence_rgba(frame, frame_count, transparent_bg, max_w, max_h);
        let first_w = seq.first().map_or(0, |f| f.width);
        let first_h = seq.first().map_or(0, |f| f.height);
        Ok(json!({
            "startFrame": frame,
            "renderedFrames": seq.len(),
            "width": first_w,
            "height": first_h,
        }))
    }
}

fn get_u32(v: &Value, key: &str, default: u32) -> u32 {
    v.get(key).and_then(Value::as_u64).map_or(default, |n| n.min(u64::from(u32::MAX)) as u32)
}

fn get_f32(v: &Value, key: &str, default: f32) -> f32 {
    v.get(key).and_then(Value::as_f64).map_or(default, |n| sanitize_f32(n as f32, default))
}

fn parse_vec2(val: Option<&Value>) -> Option<Vec2> {
    let v = val?;
    if let Some(arr) = v.as_array() {
        if arr.len() >= 2 {
            let x = arr[0].as_f64()? as f32;
            let y = arr[1].as_f64()? as f32;
            return Some(Vec2::new(x, y).sanitize());
        }
    }
    if let (Some(x), Some(y)) = (v.get("x").and_then(Value::as_f64), v.get("y").and_then(Value::as_f64)) {
        return Some(Vec2::new(x as f32, y as f32).sanitize());
    }
    None
}

fn parse_rgba(val: Option<&Value>) -> Option<Rgba8> {
    let arr = val?.as_array()?;
    if arr.len() < 3 {
        return None;
    }
    let r = arr[0].as_u64()?.min(255) as u8;
    let g = arr[1].as_u64()?.min(255) as u8;
    let b = arr[2].as_u64()?.min(255) as u8;
    let a = arr.get(3).and_then(Value::as_u64).map_or(255, |x| x.min(255) as u8);
    Some(Rgba8::new(r, g, b, a))
}

fn parse_stroke_points(val: Option<&Value>) -> Result<Vec<StrokePoint>, String> {
    let Some(arr) = val.and_then(Value::as_array) else {
        return Err("addCelStroke requires a `points` array".into());
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let Some(pos) = parse_vec2(Some(item)) else {
            return Err("each stroke point must have {x, y} or [x, y]".into());
        };
        let pressure = item
            .get("pressure")
            .and_then(Value::as_f64)
            .or_else(|| item.as_array().and_then(|a| a.get(2)).and_then(Value::as_f64))
            .unwrap_or(0.85) as f32;
        out.push(StrokePoint::new(pos.x, pos.y, pressure));
    }
    if out.is_empty() {
        return Err("addCelStroke `points` array must not be empty".into());
    }
    Ok(out)
}

fn parse_brush_style(raw: Option<&str>) -> BrushStyle {
    match raw.unwrap_or("ink") {
        "pencil" => BrushStyle::Pencil,
        "marker" => BrushStyle::Marker,
        "eraser" => BrushStyle::Eraser,
        _ => BrushStyle::Ink,
    }
}

fn parse_frame_tag(raw: &str) -> FrameTag {
    match raw {
        "breakdown" | "B" => FrameTag::Breakdown,
        "inbetween" | "I" => FrameTag::Inbetween,
        _ => FrameTag::Key,
    }
}

fn parse_ik_solver(raw: Option<&str>) -> IkSolverKind {
    match raw.unwrap_or("fabrik") {
        "two_bone" | "two_bone_analytic" | "analytic" => IkSolverKind::TwoBoneAnalytic,
        _ => IkSolverKind::Fabrik,
    }
}
