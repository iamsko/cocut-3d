//! JSON Command API and stateful [`NodeLabSession`] powering both in-process hosts
//! and the standalone `cocut-mod-nodelab` sidecar worker.

use std::path::{Path, PathBuf};

use cocut_mods::{command_descriptor_json, encode_base64};
use serde_json::{Value, json};

use crate::graph::{AdaptiveResolution, GraphEvaluator, NodeGraph, NodeId, NodeKind};
use crate::presets::{PRESET_CATALOG, build_preset};
use crate::types::{AudioFftBands, EvalContext, MAX_EVAL_SIDE, sanitize_f32};
use crate::wgsl_export::{publish_to_custom_fx_dir, transpile_graph_to_wgsl};

/// Stateful NodeLab studio session encapsulating graph, dirty cache, low-spec mode, and custom-fx dir.
#[derive(Clone, Debug)]
pub struct NodeLabSession {
    pub graph: NodeGraph,
    pub evaluator: GraphEvaluator,
    pub adaptive: AdaptiveResolution,
    pub custom_fx_dir: PathBuf,
    pub time_sec: f32,
    pub audio_fft: AudioFftBands,
}

impl Default for NodeLabSession {
    fn default() -> Self {
        Self::new(None)
    }
}

impl NodeLabSession {
    /// Create a fresh session preloaded with the `liquid_chrome` starter preset.
    pub fn new(studio_dir: Option<&Path>) -> Self {
        let custom_fx_dir = studio_dir
            .map(|d| d.join("custom-fx"))
            .unwrap_or_else(|| PathBuf::from("mods").join("custom-fx"));
        let graph = build_preset("liquid_chrome").unwrap_or_else(|| NodeGraph::new("Untitled NodeLab"));
        Self {
            graph,
            evaluator: GraphEvaluator::new(),
            adaptive: AdaptiveResolution::default(),
            custom_fx_dir,
            time_sec: 0.0,
            audio_fft: AudioFftBands::default(),
        }
    }

    /// Serialize the current graph document to JSON.
    pub fn export_graph_json(&self) -> Value {
        serde_json::to_value(&self.graph).unwrap_or(Value::Null)
    }

    /// Replace the active graph from a JSON document.
    pub fn import_graph_json(&mut self, doc: &Value) -> Result<(), String> {
        let parsed: NodeGraph = serde_json::from_value(doc.clone()).map_err(|e| format!("invalid NodeLab graph JSON: {e}"))?;
        let _ = parsed.topological_order().map_err(|e| e.to_string())?;
        self.graph = parsed;
        self.evaluator.clear_cache();
        Ok(())
    }

    /// Render the active graph to RGBA8 bytes within optional `(max_width, max_height)` bounds.
    pub fn render_rgba(&mut self, max_width: u32, max_height: u32) -> Result<(u32, u32, Vec<u8>), String> {
        let default_side = if self.adaptive.low_spec { 256 } else { 512 };
        let cap = if self.adaptive.low_spec { 512 } else { MAX_EVAL_SIDE };
        let w = if max_width == 0 { default_side } else { max_width.clamp(1, cap) };
        let h = if max_height == 0 { default_side } else { max_height.clamp(1, cap) };
        let ctx = EvalContext {
            width: w,
            height: h,
            time_sec: self.time_sec,
            audio_fft: self.audio_fft,
            seed_offset: 0,
        };
        let out = self.evaluator.evaluate(&self.graph, ctx).map_err(|e| e.to_string())?;
        Ok((out.image.width, out.image.height, out.image.to_rgba8()))
    }
}

/// Complete list of registered NodeLab JSON commands for `--ipc-stdio` `ListCommands` and `Ctrl+K`.
pub fn list_commands_json() -> Value {
    json!({
        "commands": [
            command_descriptor_json("nodelab.newGraph", "New NodeLab Graph", "name?: string", true),
            command_descriptor_json("nodelab.loadPreset", "Load NodeLab Preset", "preset: string", true),
            command_descriptor_json("nodelab.addNode", "Add Procedural Node", "kind: string, x?: number, y?: number", true),
            command_descriptor_json("nodelab.connect", "Connect Node Sockets", "fromNode: u64, fromSocket?: usize, toNode: u64, toSocket?: usize", true),
            command_descriptor_json("nodelab.disconnect", "Disconnect Input Socket", "toNode: u64, toSocket?: usize", true),
            command_descriptor_json("nodelab.setParam", "Set Node Parameter", "nodeId: u64, key: string, value: any", true),
            command_descriptor_json("nodelab.evaluateRgba", "Evaluate Graph to RGBA", "width?: u32, height?: u32, timeSec?: f32", false),
            command_descriptor_json("nodelab.evaluatePbrMaps", "Evaluate 4 PBR Maps", "width?: u32, height?: u32, timeSec?: f32", false),
            command_descriptor_json("nodelab.publishAsCustomFxMod", "Publish Graph as Live CoCut Mod", "name?: string, customFxDir?: string", false),
            command_descriptor_json("nodelab.exportWgsl", "Transpile Graph to WGSL", "name?: string", false),
            command_descriptor_json("nodelab.listPresets", "List Built-In Presets", "", false),
            command_descriptor_json("nodelab.listNodeTypes", "List 39 Procedural Node Kinds", "", false),
        ]
    })
}

/// Execute one JSON command against `session`, returning `(result_json, graph_changed)`.
pub fn execute_command(session: &mut NodeLabSession, command: &str, params: Value) -> Result<(Value, bool), String> {
    match command {
        "nodelab.newGraph" => cmd_new_graph(session, &params),
        "nodelab.loadPreset" => cmd_load_preset(session, &params),
        "nodelab.addNode" => cmd_add_node(session, &params),
        "nodelab.connect" => cmd_connect(session, &params),
        "nodelab.disconnect" => cmd_disconnect(session, &params),
        "nodelab.setParam" => cmd_set_param(session, &params),
        "nodelab.evaluateRgba" => cmd_evaluate_rgba(session, &params),
        "nodelab.evaluatePbrMaps" => cmd_evaluate_pbr_maps(session, &params),
        "nodelab.publishAsCustomFxMod" => cmd_publish_mod(session, &params),
        "nodelab.exportWgsl" => cmd_export_wgsl(session, &params),
        "nodelab.listPresets" => Ok((json!({ "presets": PRESET_CATALOG }), false)),
        "nodelab.listNodeTypes" => Ok((cmd_list_node_types(), false)),
        other => Err(format!("unknown NodeLab command `{other}`")),
    }
}

fn cmd_new_graph(session: &mut NodeLabSession, params: &Value) -> Result<(Value, bool), String> {
    let name = params
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("Untitled NodeLab");
    let mut g = NodeGraph::new(name);
    let out_id = g.add_node(NodeKind::ImageOutput, [520.0, 140.0]);
    session.graph = g;
    session.evaluator.clear_cache();
    Ok((json!({ "name": session.graph.name, "outputNodeId": out_id.0 }), true))
}

fn cmd_load_preset(session: &mut NodeLabSession, params: &Value) -> Result<(Value, bool), String> {
    let preset_id = params
        .get("preset")
        .or_else(|| params.get("id"))
        .and_then(Value::as_str)
        .ok_or_else(|| "missing `preset` string parameter".to_string())?;
    let graph = build_preset(preset_id).ok_or_else(|| format!("unknown preset `{preset_id}`"))?;
    let node_count = graph.nodes.len();
    let conn_count = graph.connections.len();
    let name = graph.name.clone();
    session.graph = graph;
    session.evaluator.clear_cache();
    Ok((
        json!({
            "preset": preset_id,
            "name": name,
            "nodeCount": node_count,
            "connectionCount": conn_count,
        }),
        true,
    ))
}

fn cmd_add_node(session: &mut NodeLabSession, params: &Value) -> Result<(Value, bool), String> {
    let raw_kind = params
        .get("kind")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing `kind` string parameter".to_string())?;
    let kind = NodeKind::from_name(raw_kind).ok_or_else(|| format!("unknown node kind `{raw_kind}`"))?;
    let x = params.get("x").and_then(Value::as_f64).unwrap_or(160.0) as f32;
    let y = params.get("y").and_then(Value::as_f64).unwrap_or(140.0) as f32;
    let id = session.graph.add_node(kind, [sanitize_f32(x, 160.0), sanitize_f32(y, 140.0)]);
    let spec = kind.spec();
    Ok((
        json!({
            "nodeId": id.0,
            "kind": kind.slug(),
            "title": spec.title,
            "inputCount": spec.inputs.len(),
            "outputCount": spec.outputs.len(),
        }),
        true,
    ))
}

fn cmd_connect(session: &mut NodeLabSession, params: &Value) -> Result<(Value, bool), String> {
    let from_node = params
        .get("fromNode")
        .or_else(|| params.get("from_node"))
        .and_then(Value::as_u64)
        .ok_or_else(|| "missing `fromNode` u64".to_string())?;
    let to_node = params
        .get("toNode")
        .or_else(|| params.get("to_node"))
        .and_then(Value::as_u64)
        .ok_or_else(|| "missing `toNode` u64".to_string())?;
    let from_socket = params
        .get("fromSocket")
        .or_else(|| params.get("from_socket"))
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let to_socket = params
        .get("toSocket")
        .or_else(|| params.get("to_socket"))
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;

    session
        .graph
        .connect(NodeId(from_node), from_socket, NodeId(to_node), to_socket)
        .map_err(|e| e.to_string())?;
    session.evaluator.mark_dirty_from(&session.graph, NodeId(to_node));
    Ok((
        json!({
            "connected": true,
            "fromNode": from_node,
            "fromSocket": from_socket,
            "toNode": to_node,
            "toSocket": to_socket,
        }),
        true,
    ))
}

fn cmd_disconnect(session: &mut NodeLabSession, params: &Value) -> Result<(Value, bool), String> {
    let to_node = params
        .get("toNode")
        .or_else(|| params.get("to_node"))
        .and_then(Value::as_u64)
        .ok_or_else(|| "missing `toNode` u64".to_string())?;
    let to_socket = params
        .get("toSocket")
        .or_else(|| params.get("to_socket"))
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let removed = session.graph.disconnect_input(NodeId(to_node), to_socket);
    if removed {
        session.evaluator.mark_dirty_from(&session.graph, NodeId(to_node));
    }
    Ok((json!({ "disconnected": removed }), removed))
}

fn cmd_set_param(session: &mut NodeLabSession, params: &Value) -> Result<(Value, bool), String> {
    let node_id = params
        .get("nodeId")
        .or_else(|| params.get("node_id"))
        .and_then(Value::as_u64)
        .ok_or_else(|| "missing `nodeId` u64".to_string())?;
    let key = params
        .get("key")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing `key` string".to_string())?;
    let raw_val = params
        .get("value")
        .ok_or_else(|| "missing `value` field".to_string())?;

    let changed = session
        .graph
        .set_param_json(NodeId(node_id), key, raw_val)
        .map_err(|e| e.to_string())?;
    if changed {
        session.evaluator.mark_dirty_from(&session.graph, NodeId(node_id));
    }
    Ok((json!({ "nodeId": node_id, "key": key, "changed": changed }), changed))
}

fn parse_eval_ctx(session: &NodeLabSession, params: &Value) -> EvalContext {
    let default_side = if session.adaptive.low_spec { 128 } else { 256 };
    let width = params
        .get("width")
        .and_then(Value::as_u64)
        .map_or(default_side, |v| (v as u32).clamp(1, MAX_EVAL_SIDE));
    let height = params
        .get("height")
        .and_then(Value::as_u64)
        .map_or(width, |v| (v as u32).clamp(1, MAX_EVAL_SIDE));
    let time_sec = params
        .get("timeSec")
        .or_else(|| params.get("time_sec"))
        .and_then(Value::as_f64)
        .map_or(session.time_sec, |v| sanitize_f32(v as f32, 0.0));
    EvalContext {
        width,
        height,
        time_sec,
        audio_fft: session.audio_fft,
        seed_offset: 0,
    }
}

fn cmd_evaluate_rgba(session: &mut NodeLabSession, params: &Value) -> Result<(Value, bool), String> {
    let ctx = parse_eval_ctx(session, params);
    let out = session.evaluator.evaluate(&session.graph, ctx).map_err(|e| e.to_string())?;
    let rgba = out.image.to_rgba8();
    Ok((
        json!({
            "width": out.image.width,
            "height": out.image.height,
            "rgbaBase64": encode_base64(&rgba),
            "byteLen": rgba.len(),
            "stats": out.stats,
        }),
        false,
    ))
}

fn cmd_evaluate_pbr_maps(session: &mut NodeLabSession, params: &Value) -> Result<(Value, bool), String> {
    let ctx = parse_eval_ctx(session, params);
    let (maps, stats) = session
        .evaluator
        .evaluate_pbr_maps(&session.graph, ctx)
        .map_err(|e| e.to_string())?;
    Ok((
        json!({
            "width": maps.width,
            "height": maps.height,
            "albedoRgbaBase64": encode_base64(&maps.albedo_rgba8),
            "normalRgbaBase64": encode_base64(&maps.normal_rgba8),
            "roughnessRgbaBase64": encode_base64(&maps.roughness_rgba8),
            "heightRgbaBase64": encode_base64(&maps.height_rgba8),
            "stats": stats,
        }),
        false,
    ))
}

fn cmd_publish_mod(session: &NodeLabSession, params: &Value) -> Result<(Value, bool), String> {
    let mod_name = params
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(session.graph.name.as_str());
    let target_dir = params
        .get("customFxDir")
        .or_else(|| params.get("custom_fx_dir"))
        .and_then(Value::as_str)
        .map(PathBuf::from)
        .unwrap_or_else(|| session.custom_fx_dir.clone());
    let report = publish_to_custom_fx_dir(&session.graph, mod_name, &target_dir).map_err(|e| e.to_string())?;
    Ok((serde_json::to_value(report).map_err(|e| e.to_string())?, false))
}

fn cmd_export_wgsl(session: &NodeLabSession, params: &Value) -> Result<(Value, bool), String> {
    let mod_name = params
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(session.graph.name.as_str());
    let bundle = transpile_graph_to_wgsl(&session.graph, mod_name).map_err(|e| e.to_string())?;
    Ok((serde_json::to_value(bundle).map_err(|e| e.to_string())?, false))
}

fn cmd_list_node_types() -> Value {
    let items: Vec<Value> = NodeKind::ALL
        .iter()
        .map(|k| {
            let s = k.spec();
            json!({
                "kind": k.slug(),
                "title": s.title,
                "category": s.category.label(),
                "description": s.description,
                "inputs": s.inputs.iter().map(|i| json!({"name": i.name, "type": i.kind.label()})).collect::<Vec<_>>(),
                "outputs": s.outputs.iter().map(|o| json!({"name": o.name, "type": o.kind.label()})).collect::<Vec<_>>(),
            })
        })
        .collect();
    json!({ "count": items.len(), "nodes": items })
}
