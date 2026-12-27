//! 1-Click "Publish as Live CoCut Mod" WGSL fragment shader transpiler and
//! `mods/custom-fx/` parameter manifest publisher.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::graph::{GraphError, NodeData, NodeGraph, NodeId, NodeKind};
use crate::nodes::{param_choice, param_color, param_f32, param_i32, param_ramp};
use crate::types::{ParamValue, clamp_finite};

/// Metadata for one exposed uniform parameter inside a transpiled WGSL shader.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WgslExposedParam {
    pub uniform_name: String,
    pub node_id: u64,
    pub node_title: String,
    pub param_key: String,
    pub label: String,
    pub default: f32,
    pub min: f32,
    pub max: f32,
}

/// Self-contained transpiled WGSL shader + JSON parameter manifest ready for `mods/custom-fx/`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WgslModBundle {
    pub slug: String,
    pub mod_id: String,
    pub name: String,
    pub wgsl_source: String,
    pub manifest_json: Value,
    pub exposed_params: Vec<WgslExposedParam>,
    pub node_count: usize,
}

/// Disk paths and summary returned after writing a live mod into `mods/custom-fx/`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublishedModReport {
    pub slug: String,
    pub mod_id: String,
    pub name: String,
    pub wgsl_path: PathBuf,
    pub manifest_path: PathBuf,
    pub exposed_param_count: usize,
    pub wgsl_bytes: usize,
}

/// Sanitize a human-readable mod name into a safe lowercase filename slug (`a-z`, `0-9`, `_`).
pub fn sanitize_mod_slug(raw: &str) -> String {
    let mut slug = String::new();
    let mut prev_sep = true;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if !prev_sep {
            slug.push('_');
            prev_sep = true;
        }
    }
    let trimmed = slug.trim_matches('_').to_string();
    if trimmed.is_empty() {
        "nodelab_custom_fx".to_string()
    } else if trimmed.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        format!("fx_{trimmed}")
    } else {
        trimmed
    }
}

/// Compile any valid [`NodeGraph`] into clean, self-contained WGSL fragment shader code
/// and a matching JSON parameter manifest compatible with `cocut-mods`'s `mods/custom-fx/`.
pub fn transpile_graph_to_wgsl(graph: &NodeGraph, mod_name: &str) -> Result<WgslModBundle, GraphError> {
    if graph.nodes.is_empty() {
        return Err(GraphError::EmptyGraph);
    }
    let full_order = graph.topological_order()?;
    let output_id = graph.wgsl_output_node().ok_or(GraphError::EmptyGraph)?;
    let reachable = collect_ancestors(graph, output_id);
    let active_order: Vec<NodeId> = full_order.into_iter().filter(|id| reachable.contains(id)).collect();

    let display_name = if mod_name.trim().is_empty() {
        graph.name.trim()
    } else {
        mod_name.trim()
    };
    let display_name = if display_name.is_empty() { "NodeLab FX" } else { display_name };
    let slug = sanitize_mod_slug(display_name);
    let mod_id = format!("custom.nodelab.{slug}");

    let exposed = collect_exposed_params(graph, &active_order);
    let uniform_map: BTreeMap<(NodeId, String), String> = exposed
        .iter()
        .map(|p| ((NodeId(p.node_id), p.param_key.clone()), p.uniform_name.clone()))
        .collect();

    let mut wgsl = String::with_capacity(4096);
    let _ = writeln!(wgsl, "// CoCut NodeLab Live Mod Shader: {display_name}");
    let _ = writeln!(wgsl, "// Mod ID: {mod_id} — Auto-generated for 0-second `mods/custom-fx/` hot-reload.\n");

    emit_uniform_struct(&mut wgsl, &exposed);
    wgsl.push_str(WGSL_BINDINGS_AND_STDLIB);

    let _ = writeln!(wgsl, "@fragment");
    let _ = writeln!(wgsl, "fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {{");
    let _ = writeln!(wgsl, "    let src_frame = textureSample(src_tex, src_sampler, uv);");

    let mut expr_vars = BTreeMap::<NodeId, String>::new();
    for &node_id in &active_order {
        let Some(node) = graph.nodes.get(&node_id) else {
            continue;
        };
        let var_name = format!("n_{}", node_id.0);
        let stmt = emit_node_wgsl(node, graph, &expr_vars, &uniform_map, &var_name);
        wgsl.push_str(&stmt);
        expr_vars.insert(node_id, var_name);
    }

    let final_var = expr_vars.get(&output_id).cloned().unwrap_or_else(|| "src_frame".to_string());
    let _ = writeln!(
        wgsl,
        "    let final_rgb = mix({final_var}.rgb, src_frame.rgb, clamp(params.mix_source, 0.0, 1.0));"
    );
    let _ = writeln!(wgsl, "    return vec4<f32>(clamp(final_rgb, vec3<f32>(0.0), vec3<f32>(1.0)), clamp({final_var}.a, 0.0, 1.0));");
    let _ = writeln!(wgsl, "}}");

    let manifest_json = build_manifest_json(&mod_id, display_name, &slug, &exposed, active_order.len());
    Ok(WgslModBundle {
        slug,
        mod_id,
        name: display_name.to_string(),
        wgsl_source: wgsl,
        manifest_json,
        exposed_params: exposed,
        node_count: active_order.len(),
    })
}

/// Transpile `graph` and write `<slug>.wgsl` + `<slug>.json` directly into `custom_fx_dir`
/// (`mods/custom-fx/`) for instant 0-second hot-reload across Edit, Motion, Photo, Vector, and Develop.
pub fn publish_to_custom_fx_dir(
    graph: &NodeGraph,
    mod_name: &str,
    custom_fx_dir: &Path,
) -> Result<PublishedModReport, GraphError> {
    let bundle = transpile_graph_to_wgsl(graph, mod_name)?;
    std::fs::create_dir_all(custom_fx_dir).map_err(|e| GraphError::Io(e.to_string()))?;
    let wgsl_path = custom_fx_dir.join(format!("{}.wgsl", bundle.slug));
    let manifest_path = custom_fx_dir.join(format!("{}.json", bundle.slug));

    let manifest_text = serde_json::to_string_pretty(&bundle.manifest_json)
        .map_err(|e| GraphError::Io(e.to_string()))?;
    std::fs::write(&wgsl_path, &bundle.wgsl_source).map_err(|e| GraphError::Io(e.to_string()))?;
    std::fs::write(&manifest_path, &manifest_text).map_err(|e| GraphError::Io(e.to_string()))?;

    Ok(PublishedModReport {
        slug: bundle.slug,
        mod_id: bundle.mod_id,
        name: bundle.name,
        wgsl_path,
        manifest_path,
        exposed_param_count: bundle.exposed_params.len(),
        wgsl_bytes: bundle.wgsl_source.len(),
    })
}

fn collect_ancestors(graph: &NodeGraph, root: NodeId) -> BTreeSet<NodeId> {
    let mut visited = BTreeSet::new();
    let mut stack = vec![root];
    visited.insert(root);
    while let Some(curr) = stack.pop() {
        for c in &graph.connections {
            if c.to_node == curr && visited.insert(c.from_node) {
                stack.push(c.from_node);
            }
        }
    }
    visited
}

fn collect_exposed_params(graph: &NodeGraph, order: &[NodeId]) -> Vec<WgslExposedParam> {
    let mut out = Vec::new();
    for &id in order {
        let Some(node) = graph.nodes.get(&id) else {
            continue;
        };
        let spec = node.kind.spec();
        for pspec in &spec.params {
            let val = match node.params.get(pspec.key) {
                Some(ParamValue::Float(v)) => Some(*v),
                Some(ParamValue::Int(v)) => Some(*v as f32),
                _ => None,
            };
            if let Some(default) = val {
                out.push(WgslExposedParam {
                    uniform_name: format!("p_n{}_{}", id.0, pspec.key),
                    node_id: id.0,
                    node_title: node.title.clone(),
                    param_key: pspec.key.to_string(),
                    label: format!("{} · {}", node.title, pspec.label),
                    default,
                    min: pspec.min,
                    max: pspec.max,
                });
            }
        }
    }
    out
}

fn emit_uniform_struct(out: &mut String, exposed: &[WgslExposedParam]) {
    let _ = writeln!(out, "struct NodeLabParams {{");
    let _ = writeln!(out, "    time: f32,");
    let _ = writeln!(out, "    audio_bass: f32,");
    let _ = writeln!(out, "    audio_energy: f32,");
    let _ = writeln!(out, "    mix_source: f32,");
    for p in exposed {
        let _ = writeln!(out, "    {}: f32,", p.uniform_name);
    }
    let total_fields = 4 + exposed.len();
    let rem = total_fields % 4;
    if rem != 0 {
        for pad in 0..(4 - rem) {
            let _ = writeln!(out, "    _pad{pad}: f32,");
        }
    }
    let _ = writeln!(out, "}};\n");
}

fn build_manifest_json(
    mod_id: &str,
    name: &str,
    slug: &str,
    exposed: &[WgslExposedParam],
    node_count: usize,
) -> Value {
    let mut param_defaults = serde_json::Map::new();
    param_defaults.insert("time".into(), json!(0.0));
    param_defaults.insert("audio_bass".into(), json!(0.5));
    param_defaults.insert("audio_energy".into(), json!(0.5));
    param_defaults.insert("mix_source".into(), json!(0.0));
    let mut controls = Vec::with_capacity(exposed.len());
    for p in exposed {
        param_defaults.insert(p.uniform_name.clone(), json!(p.default));
        controls.push(json!({
            "uniform": p.uniform_name,
            "label": p.label,
            "nodeId": p.node_id,
            "key": p.param_key,
            "default": p.default,
            "min": p.min,
            "max": p.max,
        }));
    }
    json!({
        "id": mod_id,
        "name": name,
        "kind": "wgsl-nodelab-mod",
        "version": "1.0.0",
        "shader_file": format!("{slug}.wgsl"),
        "studios": ["edit", "motion", "photo", "vector", "develop"],
        "description": format!("Live procedural WGSL shader published from CoCut NodeLab ({node_count} nodes)."),
        "params": param_defaults,
        "controls": controls,
    })
}

fn input_expr(graph: &NodeGraph, node_id: NodeId, slot: usize, vars: &BTreeMap<NodeId, String>, fallback: &str) -> String {
    graph
        .incoming_connection(node_id, slot)
        .and_then(|c| vars.get(&c.from_node))
        .cloned()
        .unwrap_or_else(|| fallback.to_string())
}

fn u_ref(node: &NodeData, key: &str, fallback: f32, uniforms: &BTreeMap<(NodeId, String), String>) -> String {
    if let Some(u) = uniforms.get(&(node.id, key.to_string())) {
        format!("params.{u}")
    } else {
        format!("{:.5}", param_f32(node, key, fallback))
    }
}

fn emit_node_wgsl(
    node: &NodeData,
    graph: &NodeGraph,
    vars: &BTreeMap<NodeId, String>,
    uniforms: &BTreeMap<(NodeId, String), String>,
    dst: &str,
) -> String {
    match node.kind {
        NodeKind::SimplexNoise
        | NodeKind::FbmNoise
        | NodeKind::WorleyVoronoi
        | NodeKind::RidgedMultifractal
        | NodeKind::Gradient
        | NodeKind::Checker
        | NodeKind::BrickTile
        | NodeKind::TruchetTiles
        | NodeKind::ReactionDiffusion
        | NodeKind::CurlFluidAdvect
        | NodeKind::AudioFftBand
        | NodeKind::TimeDrive
        | NodeKind::RadialWave => emit_generator_wgsl(node, graph, vars, uniforms, dst),
        NodeKind::SdfCircle | NodeKind::SdfBox | NodeKind::SdfStar | NodeKind::SdfRing | NodeKind::SdfBoolean => {
            emit_sdf_wgsl(node, graph, vars, uniforms, dst)
        }
        NodeKind::ColorRamp
        | NodeKind::Levels
        | NodeKind::HsvAdjust
        | NodeKind::Blend
        | NodeKind::MathOp
        | NodeKind::NormalFromHeight
        | NodeKind::AmbientOcclusionFromHeight
        | NodeKind::EdgeDetectSobel
        | NodeKind::SeparableBlur => emit_filter_wgsl(node, graph, vars, uniforms, dst),
        _ => emit_transform_output_wgsl(node, graph, vars, uniforms, dst),
    }
}

fn emit_generator_wgsl(
    node: &NodeData,
    graph: &NodeGraph,
    vars: &BTreeMap<NodeId, String>,
    uniforms: &BTreeMap<(NodeId, String), String>,
    dst: &str,
) -> String {
    let phase = input_expr(graph, node.id, 0, vars, "vec4<f32>(0.0)");
    match node.kind {
        NodeKind::SimplexNoise => {
            let sc = u_ref(node, "scale", 6.0, uniforms);
            let sd = u_ref(node, "seed", 1.0, uniforms);
            let ct = u_ref(node, "contrast", 1.0, uniforms);
            format!(
                "    let {dst}_v = clamp((nl_noise(uv * {sc} + vec2<f32>({phase}.x * 0.7, {phase}.x * 0.4), {sd}) - 0.5) * {ct} + 0.5, 0.0, 1.0);\n    let {dst} = vec4<f32>({dst}_v, {dst}_v, {dst}_v, 1.0);\n"
            )
        }
        NodeKind::FbmNoise => {
            let sc = u_ref(node, "scale", 4.5, uniforms);
            let sd = u_ref(node, "seed", 7.0, uniforms);
            let gain = u_ref(node, "gain", 0.5, uniforms);
            let lac = u_ref(node, "lacunarity", 2.05, uniforms);
            format!(
                "    let {dst}_v = nl_fbm(uv * {sc} + vec2<f32>({phase}.x * 0.5, {phase}.x * 0.35), {lac}, {gain}, {sd});\n    let {dst} = vec4<f32>({dst}_v, {dst}_v, {dst}_v, 1.0);\n"
            )
        }
        NodeKind::WorleyVoronoi => {
            let sc = u_ref(node, "scale", 6.0, uniforms);
            let jit = u_ref(node, "jitter", 0.9, uniforms);
            let sd = u_ref(node, "seed", 13.0, uniforms);
            let mode_i = match param_choice(node, "metric", "f1") {
                "edge" => 1,
                _ => 0,
            };
            format!(
                "    let {dst}_v = nl_worley(uv * {sc} + vec2<f32>({phase}.x * 0.6, {phase}.x * 0.45), {jit}, {mode_i}, {sd});\n    let {dst} = vec4<f32>({dst}_v, {dst}_v, {dst}_v, 1.0);\n"
            )
        }
        NodeKind::RidgedMultifractal => {
            let sc = u_ref(node, "scale", 4.0, uniforms);
            let sharp = u_ref(node, "sharpness", 2.0, uniforms);
            let sd = u_ref(node, "seed", 21.0, uniforms);
            format!(
                "    let {dst}_v = nl_ridged(uv * {sc} + vec2<f32>({phase}.x * 0.4, -{phase}.x * 0.3), {sharp}, {sd});\n    let {dst} = vec4<f32>({dst}_v, {dst}_v, {dst}_v, 1.0);\n"
            )
        }
        NodeKind::Gradient => {
            let ca = param_color(node, "color_a", [0.06, 0.08, 0.14, 1.0]);
            let cb = param_color(node, "color_b", [0.85, 0.90, 0.96, 1.0]);
            let mode = param_choice(node, "mode", "linear");
            let t_expr = match mode {
                "radial" => "clamp(1.0 - length(uv - vec2<f32>(0.5)) * 1.41421, 0.0, 1.0)".to_string(),
                "angular" => "fract((atan2(uv.y - 0.5, uv.x - 0.5) + 3.14159) / 6.28318)".to_string(),
                "diamond" => "clamp(1.0 - (abs(uv.x - 0.5) + abs(uv.y - 0.5)) * 1.4, 0.0, 1.0)".to_string(),
                _ => "clamp(uv.x, 0.0, 1.0)".to_string(),
            };
            format!(
                "    let {dst} = mix(vec4<f32>({:.4}, {:.4}, {:.4}, {:.4}), vec4<f32>({:.4}, {:.4}, {:.4}, {:.4}), {t_expr});\n",
                ca[0], ca[1], ca[2], ca[3], cb[0], cb[1], cb[2], cb[3]
            )
        }
        NodeKind::Checker => {
            let sc = u_ref(node, "scale", 8.0, uniforms);
            let ca = param_color(node, "color_a", [0.10, 0.11, 0.14, 1.0]);
            let cb = param_color(node, "color_b", [0.88, 0.90, 0.94, 1.0]);
            format!(
                "    let {dst}_k = step(0.5, fract((floor(uv.x * {sc}) + floor(uv.y * {sc})) * 0.5));\n    let {dst} = mix(vec4<f32>({:.4}, {:.4}, {:.4}, 1.0), vec4<f32>({:.4}, {:.4}, {:.4}, 1.0), {dst}_k);\n",
                ca[0], ca[1], ca[2], cb[0], cb[1], cb[2]
            )
        }
        NodeKind::BrickTile => {
            let rows = u_ref(node, "rows", 6.0, uniforms);
            let cols = u_ref(node, "cols", 3.0, uniforms);
            let mortar = u_ref(node, "mortar", 0.06, uniforms);
            format!(
                "    let {dst}_by = fract(uv.y * {rows});\n    let {dst}_bx = fract(uv.x * {cols} + step(0.5, fract(floor(uv.y * {rows}) * 0.5)) * 0.5);\n    let {dst}_m = min(clamp(min({dst}_bx, 1.0 - {dst}_bx) / max({mortar}, 0.002), 0.0, 1.0), clamp(min({dst}_by, 1.0 - {dst}_by) / max({mortar}, 0.002), 0.0, 1.0));\n    let {dst} = vec4<f32>({dst}_m, {dst}_m, {dst}_m, 1.0);\n"
            )
        }
        NodeKind::TruchetTiles => {
            let sc = u_ref(node, "scale", 6.0, uniforms);
            let th = u_ref(node, "thickness", 0.18, uniforms);
            let sd = u_ref(node, "seed", 5.0, uniforms);
            format!(
                "    let {dst}_v = nl_truchet(uv * {sc} + vec2<f32>({phase}.x * 0.25, 0.0), {th}, {sd});\n    let {dst} = vec4<f32>({dst}_v, {dst}_v, {dst}_v, 1.0);\n"
            )
        }
        NodeKind::ReactionDiffusion => {
            let sd = u_ref(node, "seed", 3.0, uniforms);
            format!(
                "    let {dst}_v = smoothstep(0.32, 0.68, nl_ridged(uv * 8.0, 2.2, {sd}) * 0.65 + nl_fbm(uv * 5.0, 2.1, 0.5, {sd} + 9.0) * 0.35);\n    let {dst} = vec4<f32>({dst}_v, {dst}_v, {dst}_v, 1.0);\n"
            )
        }
        NodeKind::CurlFluidAdvect => {
            let src = input_expr(graph, node.id, 0, vars, "src_frame");
            let sc = u_ref(node, "scale", 3.5, uniforms);
            let st = u_ref(node, "strength", 0.16, uniforms);
            format!(
                "    let {dst}_c = nl_fbm(uv * {sc} + vec2<f32>(params.time * 0.2), 2.0, 0.5, 41.0);\n    let {dst} = clamp({src} * (0.75 + 0.5 * {dst}_c) + vec4<f32>({st} * 0.25), vec4<f32>(0.0), vec4<f32>(1.0));\n"
            )
        }
        NodeKind::AudioFftBand => {
            let gain = u_ref(node, "gain", 1.25, uniforms);
            let bias = u_ref(node, "bias", 0.0, uniforms);
            format!(
                "    let {dst}_a = clamp(params.audio_bass * {gain} + {bias}, 0.0, 4.0);\n    let {dst} = vec4<f32>({dst}_a, params.audio_energy, {dst}_a, 1.0);\n"
            )
        }
        NodeKind::TimeDrive => {
            let sp = u_ref(node, "speed", 1.0, uniforms);
            let off = u_ref(node, "offset", 0.0, uniforms);
            format!(
                "    let {dst}_t = params.time * {sp} + {off};\n    let {dst} = vec4<f32>({dst}_t, 0.5 + 0.5 * sin({dst}_t * 1.57079), 0.0, 1.0);\n"
            )
        }
        _ => {
            let fr = u_ref(node, "frequency", 12.0, uniforms);
            let dec = u_ref(node, "decay", 0.6, uniforms);
            format!(
                "    let {dst}_r = length(uv - vec2<f32>(0.5));\n    let {dst}_w = (0.5 + 0.5 * sin({dst}_r * {fr} * 6.28318 - {phase}.x * 4.0)) * exp(-{dst}_r * {dec});\n    let {dst} = vec4<f32>({dst}_w, {dst}_w, {dst}_w, 1.0);\n"
            )
        }
    }
}

fn emit_sdf_wgsl(
    node: &NodeData,
    graph: &NodeGraph,
    vars: &BTreeMap<NodeId, String>,
    uniforms: &BTreeMap<(NodeId, String), String>,
    dst: &str,
) -> String {
    match node.kind {
        NodeKind::SdfCircle => {
            let r = u_ref(node, "radius", 0.30, uniforms);
            let cx = u_ref(node, "center_x", 0.5, uniforms);
            let cy = u_ref(node, "center_y", 0.5, uniforms);
            format!(
                "    let {dst}_d = length(uv - vec2<f32>({cx}, {cy})) - {r};\n    let {dst}_m = smoothstep(0.008, -0.008, {dst}_d);\n    let {dst} = vec4<f32>({dst}_m, {dst}_m, {dst}_m, 1.0);\n"
            )
        }
        NodeKind::SdfBox => {
            let w = u_ref(node, "width", 0.45, uniforms);
            let h = u_ref(node, "height", 0.35, uniforms);
            let cr = u_ref(node, "corner", 0.04, uniforms);
            format!(
                "    let {dst}_q = abs(uv - vec2<f32>(0.5)) - vec2<f32>({w} * 0.5 - {cr}, {h} * 0.5 - {cr});\n    let {dst}_d = length(max({dst}_q, vec2<f32>(0.0))) + min(max({dst}_q.x, {dst}_q.y), 0.0) - {cr};\n    let {dst}_m = smoothstep(0.008, -0.008, {dst}_d);\n    let {dst} = vec4<f32>({dst}_m, {dst}_m, {dst}_m, 1.0);\n"
            )
        }
        NodeKind::SdfStar => {
            let pts = param_i32(node, "points", 5).clamp(3, 16) as f32;
            let outer = u_ref(node, "outer_radius", 0.34, uniforms);
            let inner = u_ref(node, "inner_ratio", 0.46, uniforms);
            format!(
                "    let {dst}_p = uv - vec2<f32>(0.5);\n    let {dst}_sec = 6.28318 / {pts:.1};\n    let {dst}_a = fract((atan2({dst}_p.y, {dst}_p.x) + 3.14159) / {dst}_sec) * {dst}_sec;\n    let {dst}_fold = abs({dst}_a - {dst}_sec * 0.5) / ({dst}_sec * 0.5);\n    let {dst}_d = length({dst}_p) - {outer} * mix({inner}, 1.0, {dst}_fold);\n    let {dst}_m = smoothstep(0.008, -0.008, {dst}_d);\n    let {dst} = vec4<f32>({dst}_m, {dst}_m, {dst}_m, 1.0);\n"
            )
        }
        NodeKind::SdfRing => {
            let r = u_ref(node, "radius", 0.32, uniforms);
            let th = u_ref(node, "thickness", 0.05, uniforms);
            format!(
                "    let {dst}_d = abs(length(uv - vec2<f32>(0.5)) - {r}) - {th} * 0.5;\n    let {dst}_m = smoothstep(0.008, -0.008, {dst}_d);\n    let {dst} = vec4<f32>({dst}_m, {dst}_m, {dst}_m, 1.0);\n"
            )
        }
        _ => {
            let a = input_expr(graph, node.id, 0, vars, "vec4<f32>(0.0)");
            let b = input_expr(graph, node.id, 1, vars, "vec4<f32>(0.0)");
            let k = u_ref(node, "smoothness", 0.06, uniforms);
            let expr = match param_choice(node, "op", "smooth_min") {
                "union" => format!("max({a}.x, {b}.x)"),
                "subtract" => format!("clamp({a}.x - {b}.x, 0.0, 1.0)"),
                "intersect" => format!("min({a}.x, {b}.x)"),
                _ => format!("clamp(max({a}.x, {b}.x) + {k} * 0.5 * (1.0 - abs({a}.x - {b}.x)), 0.0, 1.0)"),
            };
            format!("    let {dst}_m = {expr};\n    let {dst} = vec4<f32>({dst}_m, {dst}_m, {dst}_m, 1.0);\n")
        }
    }
}

fn emit_filter_wgsl(
    node: &NodeData,
    graph: &NodeGraph,
    vars: &BTreeMap<NodeId, String>,
    uniforms: &BTreeMap<(NodeId, String), String>,
    dst: &str,
) -> String {
    let a = input_expr(graph, node.id, 0, vars, "src_frame");
    match node.kind {
        NodeKind::ColorRamp => {
            let stops = param_ramp(node, "stops");
            let c0 = stops.first().map_or([0.05, 0.06, 0.09, 1.0], |s| s.color);
            let mid = stops.get(stops.len() / 2).map_or([0.24, 0.56, 0.78, 1.0], |s| s.color);
            let c1 = stops.last().map_or([0.95, 0.96, 0.98, 1.0], |s| s.color);
            format!(
                "    let {dst}_t = clamp(nl_luma({a}.rgb), 0.0, 1.0);\n    let {dst} = nl_ramp3({dst}_t, vec4<f32>({:.4}, {:.4}, {:.4}, {:.4}), vec4<f32>({:.4}, {:.4}, {:.4}, {:.4}), vec4<f32>({:.4}, {:.4}, {:.4}, {:.4}));\n",
                c0[0], c0[1], c0[2], c0[3], mid[0], mid[1], mid[2], mid[3], c1[0], c1[1], c1[2], c1[3]
            )
        }
        NodeKind::Levels => {
            let blk = u_ref(node, "in_black", 0.05, uniforms);
            let wht = u_ref(node, "in_white", 0.95, uniforms);
            let gam = u_ref(node, "gamma", 1.0, uniforms);
            format!(
                "    let {dst}_rgb = pow(clamp(({a}.rgb - vec3<f32>({blk})) / max({wht} - {blk}, 0.001), vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / max({gam}, 0.1)));\n    let {dst} = vec4<f32>({dst}_rgb, {a}.a);\n"
            )
        }
        NodeKind::HsvAdjust => {
            let hs = u_ref(node, "hue_shift", 0.0, uniforms);
            let sat = u_ref(node, "saturation", 1.15, uniforms);
            let val = u_ref(node, "value", 1.0, uniforms);
            format!("    let {dst} = vec4<f32>(nl_hsv_adjust({a}.rgb, {hs}, {sat}, {val}), {a}.a);\n")
        }
        NodeKind::Blend => {
            let b = input_expr(graph, node.id, 1, vars, "vec4<f32>(0.5, 0.5, 0.5, 1.0)");
            let op = u_ref(node, "opacity", 0.75, uniforms);
            let mode_i = match param_choice(node, "mode", "overlay") {
                "add" => 1,
                "multiply" => 2,
                "screen" => 3,
                "overlay" => 4,
                "soft_light" => 5,
                "difference" => 6,
                _ => 0,
            };
            format!("    let {dst} = vec4<f32>(nl_blend({a}.rgb, {b}.rgb, {mode_i}, clamp({op}, 0.0, 1.0)), max({a}.a, {b}.a));\n")
        }
        NodeKind::MathOp => {
            let b = input_expr(graph, node.id, 1, vars, "vec4<f32>(1.0)");
            let expr = match param_choice(node, "op", "mul") {
                "add" => format!("{a}.x + {b}.x"),
                "sub" => format!("{a}.x - {b}.x"),
                "div" => format!("{a}.x / max(abs({b}.x), 0.0001)"),
                "sin" => format!("sin({a}.x * {b}.x)"),
                "cos" => format!("cos({a}.x * {b}.x)"),
                _ => format!("{a}.x * {b}.x"),
            };
            format!("    let {dst}_s = {expr};\n    let {dst} = vec4<f32>({dst}_s, {dst}_s, {dst}_s, 1.0);\n")
        }
        NodeKind::NormalFromHeight => {
            let st = u_ref(node, "strength", 3.0, uniforms);
            format!(
                "    let {dst}_h = nl_luma({a}.rgb);\n    let {dst}_n = normalize(vec3<f32>(-dpdx({dst}_h) * {st} * 32.0, -dpdy({dst}_h) * {st} * 32.0, 1.0));\n    let {dst} = vec4<f32>({dst}_n * 0.5 + vec3<f32>(0.5), 1.0);\n"
            )
        }
        NodeKind::AmbientOcclusionFromHeight => {
            let it = u_ref(node, "intensity", 1.4, uniforms);
            format!(
                "    let {dst}_ao = clamp(1.0 - (1.0 - nl_luma({a}.rgb)) * {it} * 0.55, 0.0, 1.0);\n    let {dst} = vec4<f32>({dst}_ao, {dst}_ao, {dst}_ao, 1.0);\n"
            )
        }
        NodeKind::EdgeDetectSobel => {
            let gn = u_ref(node, "gain", 2.2, uniforms);
            format!(
                "    let {dst}_l = nl_luma({a}.rgb);\n    let {dst}_e = clamp(length(vec2<f32>(dpdx({dst}_l), dpdy({dst}_l))) * {gn} * 48.0, 0.0, 1.0);\n    let {dst} = vec4<f32>({dst}_e, {dst}_e, {dst}_e, 1.0);\n"
            )
        }
        _ => format!("    let {dst} = {a};\n"),
    }
}

fn emit_transform_output_wgsl(
    node: &NodeData,
    graph: &NodeGraph,
    vars: &BTreeMap<NodeId, String>,
    uniforms: &BTreeMap<(NodeId, String), String>,
    dst: &str,
) -> String {
    let src = input_expr(graph, node.id, 0, vars, "src_frame");
    match node.kind {
        NodeKind::HalftonePattern => {
            let freq = u_ref(node, "frequency", 36.0, uniforms);
            let ink = param_color(node, "ink", [0.06, 0.07, 0.10, 1.0]);
            let paper = param_color(node, "paper", [0.95, 0.92, 0.84, 1.0]);
            format!(
                "    let {dst}_dot = smoothstep(sqrt(1.0 - clamp(nl_luma({src}.rgb), 0.0, 1.0)) * 0.52, 0.0, length(fract(uv * {freq}) - vec2<f32>(0.5)));\n    let {dst} = mix(vec4<f32>({:.4}, {:.4}, {:.4}, 1.0), vec4<f32>({:.4}, {:.4}, {:.4}, 1.0), {dst}_dot);\n",
                paper[0], paper[1], paper[2], ink[0], ink[1], ink[2]
            )
        }
        NodeKind::ChromaticSplit => {
            let amt = u_ref(node, "amount", 0.015, uniforms);
            format!(
                "    let {dst} = vec4<f32>(clamp({src}.r + {amt} * 2.0, 0.0, 1.0), {src}.g, clamp({src}.b - {amt} * 1.5, 0.0, 1.0), {src}.a);\n"
            )
        }
        NodeKind::ImageOutput => {
            let exp = u_ref(node, "exposure", 1.0, uniforms);
            format!("    let {dst} = vec4<f32>(clamp({src}.rgb * {exp}, vec3<f32>(0.0), vec3<f32>(1.0)), {src}.a);\n")
        }
        NodeKind::PbrMaterialOutput | NodeKind::WgslShaderOutput | NodeKind::Reroute => {
            format!("    let {dst} = {src};\n")
        }
        _ => {
            let st = clamp_finite(param_f32(node, "strength", 0.12), 0.0, 1.0);
            format!("    let {dst} = clamp({src} * (1.0 - {st:.4} * 0.15) + vec4<f32>({st:.4} * 0.08), vec4<f32>(0.0), vec4<f32>(1.0));\n")
        }
    }
}

const WGSL_BINDINGS_AND_STDLIB: &str = r#"@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var<uniform> params: NodeLabParams;

fn nl_luma(rgb: vec3<f32>) -> f32 {
    return dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn nl_hash2(p: vec2<f32>, seed: f32) -> vec2<f32> {
    let q = vec2<f32>(dot(p, vec2<f32>(127.1, 311.7)) + seed * 19.19, dot(p, vec2<f32>(269.5, 183.3)) + seed * 47.73);
    return fract(sin(q) * 43758.5453);
}

fn nl_noise(p: vec2<f32>, seed: f32) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
    let a = nl_hash2(i + vec2<f32>(0.0, 0.0), seed).x;
    let b = nl_hash2(i + vec2<f32>(1.0, 0.0), seed).x;
    let c = nl_hash2(i + vec2<f32>(0.0, 1.0), seed).x;
    let d = nl_hash2(i + vec2<f32>(1.0, 1.0), seed).x;
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn nl_fbm(p: vec2<f32>, lac: f32, gain: f32, seed: f32) -> f32 {
    var amp = 0.5;
    var freq = 1.0;
    var acc = 0.0;
    var norm = 0.0;
    for (var i: i32 = 0; i < 5; i = i + 1) {
        acc = acc + nl_noise(p * freq, seed + f32(i) * 13.0) * amp;
        norm = norm + amp;
        freq = freq * max(lac, 1.05);
        amp = amp * clamp(gain, 0.05, 0.95);
    }
    return clamp(acc / max(norm, 0.0001), 0.0, 1.0);
}

fn nl_worley(p: vec2<f32>, jitter: f32, mode: i32, seed: f32) -> f32 {
    let i = floor(p);
    let f = fract(p);
    var f1 = 8.0;
    var f2 = 8.0;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let cell = vec2<f32>(f32(dx), f32(dy));
            let rnd = nl_hash2(i + cell, seed);
            let pt = cell + vec2<f32>(0.5) + (rnd - vec2<f32>(0.5)) * clamp(jitter, 0.0, 1.0) - f;
            let d = length(pt);
            if (d < f1) {
                f2 = f1;
                f1 = d;
            } else if (d < f2) {
                f2 = d;
            }
        }
    }
    if (mode == 1) {
        return clamp((f2 - f1) * 1.35, 0.0, 1.0);
    }
    return clamp(f1, 0.0, 1.0);
}

fn nl_ridged(p: vec2<f32>, sharpness: f32, seed: f32) -> f32 {
    var amp = 0.55;
    var freq = 1.0;
    var acc = 0.0;
    var norm = 0.0;
    for (var i: i32 = 0; i < 5; i = i + 1) {
        let n = nl_noise(p * freq, seed + f32(i) * 23.0);
        let r = pow(clamp(1.0 - abs(n * 2.0 - 1.0), 0.0, 1.0), clamp(sharpness, 0.5, 6.0));
        acc = acc + r * amp;
        norm = norm + amp;
        freq = freq * 2.07;
        amp = amp * 0.5;
    }
    return clamp(acc / max(norm, 0.0001), 0.0, 1.0);
}

fn nl_truchet(p: vec2<f32>, thickness: f32, seed: f32) -> f32 {
    let i = floor(p);
    var f = fract(p);
    if (nl_hash2(i, seed).x > 0.5) {
        f.x = 1.0 - f.x;
    }
    let d1 = abs(length(f) - 0.5);
    let d2 = abs(length(f - vec2<f32>(1.0)) - 0.5);
    let d = min(d1, d2);
    return smoothstep(thickness, thickness * 0.4, d);
}

fn nl_ramp3(t: f32, c0: vec4<f32>, c1: vec4<f32>, c2: vec4<f32>) -> vec4<f32> {
    if (t < 0.5) {
        return mix(c0, c1, t * 2.0);
    }
    return mix(c1, c2, (t - 0.5) * 2.0);
}

fn nl_hsv_adjust(rgb: vec3<f32>, hue_shift: f32, sat_mul: f32, val_mul: f32) -> vec3<f32> {
    let k = vec4<f32>(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
    let p = mix(vec4<f32>(rgb.bg, k.wz), vec4<f32>(rgb.gb, k.xy), step(rgb.b, rgb.g));
    let q = mix(vec4<f32>(p.xyw, rgb.r), vec4<f32>(rgb.r, p.yzx), step(p.x, rgb.r));
    let d = q.x - min(q.w, q.y);
    let h = fract(abs(q.z + (q.w - q.y) / (6.0 * d + 0.0001)) + hue_shift);
    let s = clamp((d / (q.x + 0.0001)) * sat_mul, 0.0, 1.0);
    let v = clamp(q.x * val_mul, 0.0, 1.0);
    let px = abs(fract(vec3<f32>(h) + vec3<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - vec3<f32>(3.0));
    return v * mix(vec3<f32>(1.0), clamp(px - vec3<f32>(1.0), vec3<f32>(0.0), vec3<f32>(1.0)), s);
}

fn nl_blend(a: vec3<f32>, b: vec3<f32>, mode: i32, opacity: f32) -> vec3<f32> {
    var r = b;
    if (mode == 1) {
        r = min(a + b, vec3<f32>(1.0));
    } else if (mode == 2) {
        r = a * b;
    } else if (mode == 3) {
        r = vec3<f32>(1.0) - (vec3<f32>(1.0) - a) * (vec3<f32>(1.0) - b);
    } else if (mode == 4) {
        let lo = 2.0 * a * b;
        let hi = vec3<f32>(1.0) - 2.0 * (vec3<f32>(1.0) - a) * (vec3<f32>(1.0) - b);
        r = mix(lo, hi, step(vec3<f32>(0.5), a));
    } else if (mode == 5) {
        r = (vec3<f32>(1.0) - 2.0 * b) * a * a + 2.0 * b * a;
    } else if (mode == 6) {
        r = abs(a - b);
    }
    return mix(a, r, opacity);
}

"#;
