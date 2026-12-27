//! JSON command API and studio command registry for CoCut Studio 3D (`studio3d.*`).

use cocut_mods::{command_descriptor_json, encode_base64};
use serde_json::{Value, json};

use crate::animation::{CameraMode, CameraPreset, CrossStudioTarget, TurntableConfig};
use crate::io_3d::{export_glb, export_obj};
use crate::math::{Transform3D, Vec3, clamp01, finite_or};
use crate::mesh::{ModelingOp, PrimitiveKind};
use crate::renderer::{LightKind, PbrMaterial, RenderQuality, SceneLight, StudioSkybox};
use crate::scene::Studio3DScene;
use crate::sculpt::{SculptBrushKind, SculptBvh, SculptHistory, SculptStrokeDab, SymmetryAxes, apply_sculpt_dab};

/// Result returned from executing a Studio 3D JSON command.
#[derive(Clone, Debug)]
pub struct CommandOutcome {
    pub result: Value,
    pub changed: bool,
}

/// Return the complete JSON command list for CoCut's IPC `ListCommands` and `Ctrl+K` palette.
pub fn list_commands() -> Value {
    json!({
        "commands": [
            command_descriptor_json(
                "studio3d.createPrimitive",
                "Create 3D Primitive",
                "{ kind: Box|Icosphere|UvSphere|Cylinder|Torus|Plane|Cone|ExtrudedText3D, name?, position?, text? }",
                true
            ),
            command_descriptor_json(
                "studio3d.subdivide",
                "Catmull-Clark Subdivide",
                "{ objectId?, iterations: 1..5 }",
                true
            ),
            command_descriptor_json(
                "studio3d.modelingOp",
                "Apply Modeling Operation",
                "{ objectId?, op: extrude|inset|bevel|loopCut|smoothNormals|triangulate|transform, ... }",
                true
            ),
            command_descriptor_json(
                "studio3d.sculptStroke",
                "Apply BVH Clay Sculpt Stroke",
                "{ objectId?, brush, center: [x,y,z], normal?, delta?, radius?, strength?, invert?, symmetry? }",
                true
            ),
            command_descriptor_json(
                "studio3d.setMaterial",
                "Set PBR Material",
                "{ objectId?, preset?, albedo?, metallic?, roughness?, emissive?, emissiveStrength?, clearcoat?, subsurfaceStrength? }",
                true
            ),
            command_descriptor_json(
                "studio3d.setLighting",
                "Set Studio Lighting & HDRI",
                "{ skybox?, exposure?, ambientStrength?, fogEnabled?, fogDensity?, dofEnabled?, focusDistance?, lights? }",
                true
            ),
            command_descriptor_json(
                "studio3d.setCamera",
                "Set 3D Camera Rig",
                "{ preset?, mode?, target?, yaw?, pitch?, distance?, focalLengthMm? }",
                true
            ),
            command_descriptor_json(
                "studio3d.renderPasses",
                "Render Beauty, Depth & Normal Passes",
                "{ width?, height?, stride?, lowSpec?, includeBase64? }",
                false
            ),
            command_descriptor_json(
                "studio3d.exportObj",
                "Export Wavefront OBJ",
                "{ objectId? }",
                false
            ),
            command_descriptor_json(
                "studio3d.exportGlb",
                "Export glTF 2.0 Binary (GLB)",
                "{ objectId? }",
                false
            ),
            command_descriptor_json(
                "studio3d.animateTurntable",
                "Generate 360 Turntable Animation",
                "{ frameCount?, durationSec?, revolutions?, distance?, elevationRad?, easeInOut?, renderPreview? }",
                true
            ),
            command_descriptor_json(
                "studio3d.sendToStudio",
                "Send 3D Passes to Edit / Motion / Photo",
                "{ target: edit|motion|photo, width?, height? }",
                false
            )
        ]
    })
}

/// Dispatch a Studio 3D JSON command against `scene`.
pub fn execute_command(
    scene: &mut Studio3DScene,
    history: &mut SculptHistory,
    command: &str,
    params: &Value,
) -> Result<CommandOutcome, String> {
    match command {
        "studio3d.createPrimitive" => cmd_create_primitive(scene, params),
        "studio3d.subdivide" => cmd_subdivide(scene, params),
        "studio3d.modelingOp" => cmd_modeling_op(scene, params),
        "studio3d.sculptStroke" => cmd_sculpt_stroke(scene, history, params),
        "studio3d.setMaterial" => cmd_set_material(scene, params),
        "studio3d.setLighting" => cmd_set_lighting(scene, params),
        "studio3d.setCamera" => cmd_set_camera(scene, params),
        "studio3d.renderPasses" => cmd_render_passes(scene, params),
        "studio3d.exportObj" => cmd_export_obj(scene, params),
        "studio3d.exportGlb" => cmd_export_glb(scene, params),
        "studio3d.animateTurntable" => cmd_animate_turntable(scene, params),
        "studio3d.sendToStudio" => cmd_send_to_studio(scene, params),
        other => Err(format!("unknown studio3d command `{other}`")),
    }
}

fn cmd_create_primitive(scene: &mut Studio3DScene, params: &Value) -> Result<CommandOutcome, String> {
    let kind = parse_primitive_kind(params)?;
    let name = params
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(ToString::to_string)
        .unwrap_or_else(|| format!("{} {}", kind.display_name(), scene.next_id));
    let mut transform = Transform3D::IDENTITY;
    if let Some(pos) = parse_vec3_field(params, "position") {
        transform.translation = pos;
    }
    if let Some(rot) = parse_vec3_field(params, "rotationDeg") {
        transform.rotation_deg = rot;
    }
    if let Some(scl) = parse_vec3_field(params, "scale") {
        transform.scale = scl;
    }

    let id = scene.add_primitive(name.clone(), kind, transform, PbrMaterial::studio_clay());
    let (verts, tris) = scene
        .get_object(id)
        .map(|o| (o.mesh.vertices.len(), o.mesh.triangle_count()))
        .unwrap_or((0, 0));

    Ok(CommandOutcome {
        result: json!({
            "objectId": id,
            "name": name,
            "vertices": verts,
            "triangles": tris
        }),
        changed: true,
    })
}

fn parse_primitive_kind(params: &Value) -> Result<PrimitiveKind, String> {
    if let Ok(full) = serde_json::from_value::<PrimitiveKind>(params.clone()) {
        return Ok(full);
    }
    let slug = params
        .get("kind")
        .or_else(|| params.get("primitive"))
        .and_then(Value::as_str)
        .unwrap_or("box");
    let mut kind = PrimitiveKind::from_slug(slug)
        .ok_or_else(|| format!("unsupported primitive kind `{slug}`"))?;

    if let PrimitiveKind::Box { size } = &mut kind
        && let Some(sz) = parse_vec3_field(params, "size")
    {
        *size = sz.to_array();
    }
    if let PrimitiveKind::ExtrudedText3D { text, depth, size } = &mut kind {
        if let Some(t) = params.get("text").and_then(Value::as_str) {
            *text = t.to_string();
        }
        if let Some(d) = params.get("depth").and_then(Value::as_f64) {
            *depth = d as f32;
        }
        if let Some(s) = params.get("size").and_then(Value::as_f64) {
            *size = s as f32;
        }
    }
    if let PrimitiveKind::Icosphere { radius, subdivisions } = &mut kind {
        if let Some(r) = params.get("radius").and_then(Value::as_f64) {
            *radius = r as f32;
        }
        if let Some(sub) = params.get("subdivisions").and_then(Value::as_u64) {
            *subdivisions = sub as u32;
        }
    }
    Ok(kind)
}

fn cmd_subdivide(scene: &mut Studio3DScene, params: &Value) -> Result<CommandOutcome, String> {
    let target_id = scene
        .resolve_target_id(params.get("objectId").and_then(Value::as_u64))
        .ok_or_else(|| "no 3D object available to subdivide".to_string())?;
    let iterations = params.get("iterations").and_then(Value::as_u64).unwrap_or(1).clamp(1, 5) as u32;
    let obj = scene
        .get_object_mut(target_id)
        .ok_or_else(|| format!("object {target_id} not found"))?;
    obj.mesh.catmull_clark_subdivide(iterations)?;

    Ok(CommandOutcome {
        result: json!({
            "objectId": target_id,
            "iterations": iterations,
            "vertices": obj.mesh.vertices.len(),
            "faces": obj.mesh.faces.len(),
            "quads": obj.mesh.quad_count(),
            "triangles": obj.mesh.triangle_count(),
            "eulerCharacteristic": obj.mesh.euler_characteristic()
        }),
        changed: true,
    })
}

fn cmd_modeling_op(scene: &mut Studio3DScene, params: &Value) -> Result<CommandOutcome, String> {
    let target_id = scene
        .resolve_target_id(params.get("objectId").and_then(Value::as_u64))
        .ok_or_else(|| "no 3D object available".to_string())?;
    let op: ModelingOp = serde_json::from_value(params.clone())
        .map_err(|e| format!("invalid modelingOp payload: {e}"))?;
    let obj = scene
        .get_object_mut(target_id)
        .ok_or_else(|| format!("object {target_id} not found"))?;
    obj.mesh.apply_op(&op)?;

    Ok(CommandOutcome {
        result: json!({
            "objectId": target_id,
            "vertices": obj.mesh.vertices.len(),
            "faces": obj.mesh.faces.len(),
            "triangles": obj.mesh.triangle_count()
        }),
        changed: true,
    })
}

fn cmd_sculpt_stroke(
    scene: &mut Studio3DScene,
    history: &mut SculptHistory,
    params: &Value,
) -> Result<CommandOutcome, String> {
    let target_id = scene
        .resolve_target_id(params.get("objectId").and_then(Value::as_u64))
        .ok_or_else(|| "no 3D object available to sculpt".to_string())?;

    if let Some(brush_str) = params.get("brush").and_then(Value::as_str) {
        scene.sculpt.brush = SculptBrushKind::from_slug(brush_str)
            .ok_or_else(|| format!("unknown sculpt brush `{brush_str}`"))?;
    }
    if let Some(r) = params.get("radius").and_then(Value::as_f64) {
        scene.sculpt.radius = finite_or(r as f32, 0.4).clamp(0.02, 5.0);
    }
    if let Some(s) = params.get("strength").and_then(Value::as_f64) {
        scene.sculpt.strength = finite_or(s as f32, 0.35).clamp(0.01, 2.0);
    }
    if let Some(inv) = params.get("invert").and_then(Value::as_bool) {
        scene.sculpt.invert = inv;
    }
    if let Some(sym) = params.get("symmetry") {
        scene.sculpt.symmetry = SymmetryAxes {
            x: sym.get("x").and_then(Value::as_bool).unwrap_or(scene.sculpt.symmetry.x),
            y: sym.get("y").and_then(Value::as_bool).unwrap_or(scene.sculpt.symmetry.y),
            z: sym.get("z").and_then(Value::as_bool).unwrap_or(scene.sculpt.symmetry.z),
        };
    }

    let center = parse_vec3_field(params, "center").unwrap_or(Vec3::new(0.0, 0.0, 1.0));
    let normal = parse_vec3_field(params, "normal").unwrap_or(center.normalized_or(Vec3::Y));
    let delta = parse_vec3_field(params, "delta").unwrap_or(normal.scale(0.15));
    let dab = SculptStrokeDab { center, normal, delta };

    let settings = scene.sculpt.clone();
    let obj = scene
        .get_object_mut(target_id)
        .ok_or_else(|| format!("object {target_id} not found"))?;
    let mut bvh = SculptBvh::build(&obj.mesh);
    let adj = obj.mesh.build_adjacency();
    let snap = apply_sculpt_dab(target_id, &mut obj.mesh, &mut bvh, &adj, &settings, &dab);
    let affected = snap.entries.len();
    if affected > 0 {
        history.push(snap);
    }

    Ok(CommandOutcome {
        result: json!({
            "objectId": target_id,
            "brush": settings.brush.label(),
            "affectedVertices": affected,
            "bvhNodes": bvh.node_count(),
            "undoDepth": history.undo_count()
        }),
        changed: affected > 0,
    })
}

fn cmd_set_material(scene: &mut Studio3DScene, params: &Value) -> Result<CommandOutcome, String> {
    let target_id = scene
        .resolve_target_id(params.get("objectId").and_then(Value::as_u64))
        .ok_or_else(|| "no 3D object available".to_string())?;
    let obj = scene
        .get_object_mut(target_id)
        .ok_or_else(|| format!("object {target_id} not found"))?;

    if let Some(preset) = params.get("preset").and_then(Value::as_str) {
        obj.material = match preset.trim().to_ascii_lowercase().as_str() {
            "clay" | "studioclay" => PbrMaterial::studio_clay(),
            "gold" | "brushedgold" => PbrMaterial::brushed_gold(),
            "cobalt" | "anodizedcobalt" => PbrMaterial::anodized_cobalt(),
            "jade" | "subsurfacejade" => PbrMaterial::subsurface_jade(),
            "obsidian" | "matteobsidian" => PbrMaterial::matte_obsidian(),
            "neon" | "emissive" => PbrMaterial::neon_emissive(),
            _ => obj.material.clone(),
        };
    }
    if let Some(name) = params.get("name").and_then(Value::as_str) {
        obj.material.name = name.to_string();
    }
    if let Some(c) = parse_rgb_field(params, "albedo") {
        obj.material.albedo = c;
    }
    if let Some(v) = params.get("metallic").and_then(Value::as_f64) {
        obj.material.metallic = clamp01(v as f32);
    }
    if let Some(v) = params.get("roughness").and_then(Value::as_f64) {
        obj.material.roughness = clamp01(v as f32);
    }
    if let Some(c) = parse_rgb_field(params, "emissive") {
        obj.material.emissive = c;
    }
    if let Some(v) = params.get("emissiveStrength").and_then(Value::as_f64) {
        obj.material.emissive_strength = finite_or(v as f32, 0.0).clamp(0.0, 20.0);
    }
    if let Some(v) = params.get("clearcoat").and_then(Value::as_f64) {
        obj.material.clearcoat = clamp01(v as f32);
    }
    if let Some(v) = params.get("clearcoatRoughness").and_then(Value::as_f64) {
        obj.material.clearcoat_roughness = clamp01(v as f32);
    }
    if let Some(c) = parse_rgb_field(params, "subsurfaceTint") {
        obj.material.subsurface_tint = c;
    }
    if let Some(v) = params.get("subsurfaceStrength").and_then(Value::as_f64) {
        obj.material.subsurface_strength = clamp01(v as f32);
    }

    Ok(CommandOutcome {
        result: json!({
            "objectId": target_id,
            "material": obj.material
        }),
        changed: true,
    })
}

fn cmd_set_lighting(scene: &mut Studio3DScene, params: &Value) -> Result<CommandOutcome, String> {
    if let Some(sb) = params.get("skybox").and_then(Value::as_str) {
        scene.lighting.skybox = StudioSkybox::from_slug(sb)
            .ok_or_else(|| format!("unknown skybox `{sb}`"))?;
    }
    if let Some(v) = params.get("exposure").and_then(Value::as_f64) {
        scene.lighting.exposure = finite_or(v as f32, 1.0).clamp(0.1, 8.0);
    }
    if let Some(v) = params.get("ambientStrength").and_then(Value::as_f64) {
        scene.lighting.ambient_strength = finite_or(v as f32, 0.4).clamp(0.0, 3.0);
    }
    if let Some(v) = params.get("fogEnabled").and_then(Value::as_bool) {
        scene.lighting.fog.enabled = v;
    }
    if let Some(v) = params.get("fogDensity").and_then(Value::as_f64) {
        scene.lighting.fog.density = finite_or(v as f32, 0.04).clamp(0.0, 1.0);
    }
    if let Some(c) = parse_rgb_field(params, "fogColor") {
        scene.lighting.fog.color = c;
    }
    if let Some(v) = params.get("dofEnabled").and_then(Value::as_bool) {
        scene.lighting.dof.enabled = v;
    }
    if let Some(v) = params.get("focusDistance").and_then(Value::as_f64) {
        scene.lighting.dof.focus_distance = finite_or(v as f32, 4.4).clamp(0.2, 60.0);
    }
    if let Some(v) = params.get("aperture").and_then(Value::as_f64) {
        scene.lighting.dof.aperture = finite_or(v as f32, 0.25).clamp(0.0, 2.0);
    }
    if let Some(arr) = params.get("lights").and_then(Value::as_array) {
        let mut parsed = Vec::with_capacity(arr.len());
        for entry in arr {
            if let Ok(light) = serde_json::from_value::<SceneLight>(entry.clone()) {
                parsed.push(light);
            }
        }
        if !parsed.is_empty() {
            scene.lighting.lights = parsed;
        }
    } else if let Some(add_kind) = params.get("addLightKind").and_then(Value::as_str) {
        let kind = match add_kind.trim().to_ascii_lowercase().as_str() {
            "key" => LightKind::Key,
            "fill" => LightKind::Fill,
            "rim" => LightKind::Rim,
            "spot" => LightKind::Spot,
            "area" => LightKind::Area,
            other => return Err(format!("unknown light kind `{other}`")),
        };
        scene.lighting.lights.push(SceneLight {
            name: format!("{add_kind} Light"),
            kind,
            position: parse_vec3_field(params, "position").unwrap_or(Vec3::new(2.5, 3.5, 2.5)),
            target: Vec3::ZERO,
            color: parse_rgb_field(params, "color").unwrap_or([1.0, 0.96, 0.90]),
            intensity: params.get("intensity").and_then(Value::as_f64).unwrap_or(2.8) as f32,
            spot_cone_deg: 45.0,
            area_size: 1.5,
            enabled: true,
        });
    }

    Ok(CommandOutcome {
        result: json!({
            "skybox": scene.lighting.skybox.label(),
            "lightCount": scene.lighting.lights.len(),
            "exposure": scene.lighting.exposure,
            "fogEnabled": scene.lighting.fog.enabled,
            "dofEnabled": scene.lighting.dof.enabled
        }),
        changed: true,
    })
}

fn cmd_set_camera(scene: &mut Studio3DScene, params: &Value) -> Result<CommandOutcome, String> {
    if let Some(preset_str) = params.get("preset").and_then(Value::as_str) {
        let preset = match preset_str.trim().to_ascii_lowercase().as_str() {
            "hero" | "herothreequarter" => CameraPreset::HeroThreeQuarter,
            "front" => CameraPreset::Front,
            "side" => CameraPreset::Side,
            "top" => CameraPreset::Top,
            "low" | "dramaticlow" => CameraPreset::DramaticLow,
            "macro" | "closeupmacro" => CameraPreset::CloseUpMacro,
            other => return Err(format!("unknown camera preset `{other}`")),
        };
        scene.camera.apply_preset(preset);
    }
    if let Some(mode_str) = params.get("mode").and_then(Value::as_str) {
        scene.camera.mode = match mode_str.trim().to_ascii_lowercase().as_str() {
            "orbit" => CameraMode::Orbit,
            "fly" => CameraMode::Fly,
            "dolly" => CameraMode::Dolly,
            other => return Err(format!("unknown camera mode `{other}`")),
        };
    }
    if let Some(t) = parse_vec3_field(params, "target") {
        scene.camera.target = t;
    }
    if let Some(v) = params.get("yaw").and_then(Value::as_f64) {
        scene.camera.yaw = finite_or(v as f32, scene.camera.yaw);
    }
    if let Some(v) = params.get("pitch").and_then(Value::as_f64) {
        scene.camera.pitch = finite_or(v as f32, scene.camera.pitch).clamp(-1.48, 1.48);
    }
    if let Some(v) = params.get("distance").and_then(Value::as_f64) {
        scene.camera.distance = finite_or(v as f32, scene.camera.distance).clamp(0.4, 60.0);
    }
    if let Some(fl) = params.get("focalLengthMm").and_then(Value::as_f64) {
        scene.camera.set_focal_length_mm(fl as f32);
    }

    Ok(CommandOutcome {
        result: json!({
            "position": scene.camera.position().to_array(),
            "target": scene.camera.target.to_array(),
            "focalLengthMm": scene.camera.focal_length_mm,
            "fovYDeg": scene.camera.fov_y_deg()
        }),
        changed: true,
    })
}

fn cmd_render_passes(scene: &Studio3DScene, params: &Value) -> Result<CommandOutcome, String> {
    let width = params.get("width").and_then(Value::as_u64).unwrap_or(320).clamp(16, 1920) as u32;
    let height = params.get("height").and_then(Value::as_u64).unwrap_or(180).clamp(16, 1080) as u32;
    let stride = params.get("stride").and_then(Value::as_u64).unwrap_or(1).clamp(1, 4) as u32;
    let low_spec = params.get("lowSpec").and_then(Value::as_bool).unwrap_or(scene.low_spec);
    let include_b64 = params.get("includeBase64").and_then(Value::as_bool).unwrap_or(true);

    let quality = RenderQuality { stride, low_spec, backface_culling: true };
    let passes = scene.render_passes(width, height, quality);

    let mut payload = json!({
        "width": passes.width,
        "height": passes.height,
        "trianglesDrawn": passes.triangles_drawn,
        "effectiveStride": passes.effective_stride,
        "renderMs": passes.render_ms
    });

    if include_b64 && let Some(map) = payload.as_object_mut() {
        let depth_rgba = passes.depth_preview_rgba(scene.camera.near, scene.camera.far);
        let normal_rgba = passes.normal_preview_rgba();
        map.insert("beautyRgbaBase64".into(), Value::String(encode_base64(&passes.beauty_rgba)));
        map.insert("depthRgbaBase64".into(), Value::String(encode_base64(&depth_rgba)));
        map.insert("normalRgbaBase64".into(), Value::String(encode_base64(&normal_rgba)));
    }

    Ok(CommandOutcome { result: payload, changed: false })
}

fn cmd_export_obj(scene: &Studio3DScene, params: &Value) -> Result<CommandOutcome, String> {
    let target_id = scene
        .resolve_target_id(params.get("objectId").and_then(Value::as_u64))
        .ok_or_else(|| "no 3D object available to export".to_string())?;
    let obj = scene
        .get_object(target_id)
        .ok_or_else(|| format!("object {target_id} not found"))?;
    let text = export_obj(&obj.mesh, &obj.name);
    Ok(CommandOutcome {
        result: json!({
            "objectId": target_id,
            "name": obj.name,
            "byteLength": text.len(),
            "obj": text
        }),
        changed: false,
    })
}

fn cmd_export_glb(scene: &Studio3DScene, params: &Value) -> Result<CommandOutcome, String> {
    let target_id = scene
        .resolve_target_id(params.get("objectId").and_then(Value::as_u64))
        .ok_or_else(|| "no 3D object available to export".to_string())?;
    let obj = scene
        .get_object(target_id)
        .ok_or_else(|| format!("object {target_id} not found"))?;
    let bytes = export_glb(&obj.mesh, &obj.name, &obj.material.to_glb_info())?;
    Ok(CommandOutcome {
        result: json!({
            "objectId": target_id,
            "name": obj.name,
            "byteLength": bytes.len(),
            "glbBase64": encode_base64(&bytes)
        }),
        changed: false,
    })
}

fn cmd_animate_turntable(scene: &mut Studio3DScene, params: &Value) -> Result<CommandOutcome, String> {
    let cfg = TurntableConfig {
        frame_count: params.get("frameCount").and_then(Value::as_u64).unwrap_or(24).clamp(2, 240) as u32,
        duration_sec: params.get("durationSec").and_then(Value::as_f64).unwrap_or(3.0) as f32,
        revolutions: params.get("revolutions").and_then(Value::as_f64).unwrap_or(1.0) as f32,
        distance: params.get("distance").and_then(Value::as_f64).unwrap_or(f64::from(scene.camera.distance)) as f32,
        elevation_rad: params
            .get("elevationRad")
            .and_then(Value::as_f64)
            .unwrap_or(f64::from(scene.camera.pitch)) as f32,
        ease_in_out: params.get("easeInOut").and_then(Value::as_bool).unwrap_or(false),
    };

    let frames = scene.animation.generate_turntable(&cfg, &scene.camera);
    let sample_positions: Vec<[f32; 3]> = frames.iter().map(|c| c.position().to_array()).collect();

    Ok(CommandOutcome {
        result: json!({
            "frameCount": frames.len(),
            "durationSec": scene.animation.duration_sec,
            "fps": scene.animation.fps,
            "cameraKeyframes": scene.animation.camera_keyframes.len(),
            "cameraPositions": sample_positions
        }),
        changed: true,
    })
}

fn cmd_send_to_studio(scene: &Studio3DScene, params: &Value) -> Result<CommandOutcome, String> {
    let slug = params.get("target").and_then(Value::as_str).unwrap_or("edit");
    let target = CrossStudioTarget::from_slug(slug)
        .ok_or_else(|| format!("unknown cross-studio target `{slug}`"))?;
    let width = params.get("width").and_then(Value::as_u64).unwrap_or(320).clamp(16, 1920) as u32;
    let height = params.get("height").and_then(Value::as_u64).unwrap_or(180).clamp(16, 1080) as u32;
    let packet = scene.build_bridge_packet(target, width, height, RenderQuality::default());
    let val = serde_json::to_value(&packet).map_err(|e| format!("failed to serialize bridge packet: {e}"))?;
    Ok(CommandOutcome { result: val, changed: false })
}

fn parse_vec3_field(params: &Value, key: &str) -> Option<Vec3> {
    let arr = params.get(key)?.as_array()?;
    if arr.len() < 3 {
        return None;
    }
    Some(Vec3::new(
        arr[0].as_f64()? as f32,
        arr[1].as_f64()? as f32,
        arr[2].as_f64()? as f32,
    ).sanitize())
}

fn parse_rgb_field(params: &Value, key: &str) -> Option<[f32; 3]> {
    let v = parse_vec3_field(params, key)?;
    Some([clamp01(v.x), clamp01(v.y), clamp01(v.z)])
}
