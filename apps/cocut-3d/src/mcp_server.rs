//! Dependency-free JSON-RPC 2.0 over stdio MCP server for CoCut 3D.
//!
//! Exposes Motion & Comp engine commands (with automatic property-group expansion on `prop.get`),
//! built-in `effectcraft-automation` tools, `cocut-hollywood` 3D/VFX/expression/homography APIs,
//! and stateful JSON dispatch into `cocut-sculpt3d`, `cocut-nodelab`, `cocut-animate2d`, and
//! `cocut-stagemap`.

use std::io::{self, BufRead, Write};

use cocut_animate2d::Animate2DProject;
use cocut_hollywood::keyframe_graph::{ExprContext, eval_expression};
use cocut_hollywood::scene_3d_graph::{
    invert_homography_3x3, project_homography, solve_homography_dlt,
};
use cocut_hollywood::{HollywoodFrame, catalog, execute_power};
use cocut_nodelab::NodeLabSession;
use cocut_sculpt3d::{SculptHistory, Studio3DScene};
use cocut_stagemap::StageMapSession;
use effectcraft_automation::Backend;
use effectcraft_automation::tools::{self as motion_tools, Reply};
use serde_json::{Map, Value, json};

const PARSE_ERROR: i64 = -32700;
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;
const INTERNAL_ERROR: i64 = -32603;

const PROTOCOL_VERSION: &str = "2025-03-26";

struct McpState {
    motion: Backend,
    sculpt_scene: Studio3DScene,
    sculpt_history: SculptHistory,
    nodelab: NodeLabSession,
    animate2d: Animate2DProject,
    stagemap: StageMapSession,
}

impl McpState {
    fn new() -> Self {
        let session = effectcraft_host::headless_session();
        Self {
            motion: Backend::headless(session),
            sculpt_scene: Studio3DScene::default_studio_scene(),
            sculpt_history: SculptHistory::default(),
            nodelab: NodeLabSession::new(None),
            animate2d: Animate2DProject::default(),
            stagemap: StageMapSession::default(),
        }
    }
}

/// Serve JSON-RPC 2.0 MCP requests line-by-line on stdin/stdout until EOF.
pub fn run_stdio() -> io::Result<()> {
    let mut state = McpState::new();
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line_res in stdin.lock().lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let reply = match serde_json::from_str::<Value>(trimmed) {
            Ok(msg) => handle_message(&mut state, &msg),
            Err(err) => Some(rpc_error(Value::Null, PARSE_ERROR, &format!("parse error: {err}"))),
        };
        if let Some(resp) = reply {
            writeln!(out, "{resp}")?;
            out.flush()?;
        }
    }

    effectcraft_host::stop_helpers();
    Ok(())
}

fn handle_message(state: &mut McpState, msg: &Value) -> Option<Value> {
    let method = msg.get("method").and_then(Value::as_str)?;
    let id = msg.get("id").cloned();
    // Notifications have no `id` and expect no response.
    let id_val = id?;
    let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));

    let result = match method {
        "initialize" => Ok(handle_initialize(&params)),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": tool_definitions() })),
        "tools/call" => handle_tool_call(state, &params),
        "resources/list" => Ok(json!({ "resources": [] })),
        other => Err((METHOD_NOT_FOUND, format!("method not found: {other}"))),
    };

    Some(match result {
        Ok(value) => json!({ "jsonrpc": "2.0", "id": id_val, "result": value }),
        Err((code, message)) => rpc_error(id_val, code, &message),
    })
}

fn rpc_error(id: Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": message }
    })
}

fn handle_initialize(params: &Value) -> Value {
    let client_ver = params
        .get("protocolVersion")
        .and_then(Value::as_str)
        .unwrap_or(PROTOCOL_VERSION);
    let version = if matches!(client_ver, "2025-06-18" | "2025-03-26" | "2024-11-05") {
        client_ver
    } else {
        PROTOCOL_VERSION
    };
    json!({
        "protocolVersion": version,
        "capabilities": {
            "tools": { "listChanged": false },
            "resources": { "listChanged": false }
        },
        "serverInfo": {
            "name": "cocut-3d",
            "version": env!("CARGO_PKG_VERSION")
        },
        "instructions": "CoCut 3D MCP server exposes Motion & Comp commands (prop.get auto-expands property groups), 20 Hollywood/VFX powers, math expression evaluation, 8x8 DLT homography solving, and stateful 3D Sculpt, NodeLab, Animate 2D, and StageMap 3D studio commands."
    })
}

fn handle_tool_call(state: &mut McpState, params: &Value) -> Result<Value, (i64, String)> {
    let name = params
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| (INVALID_PARAMS, "missing tool `name`".to_owned()))?;
    let args = params
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));

    let outcome = dispatch_tool(state, name, &args);
    match outcome {
        Ok(payload) => {
            let text = serde_json::to_string_pretty(&payload)
                .map_err(|e| (INTERNAL_ERROR, format!("json encode failed: {e}")))?;
            Ok(json!({
                "content": [{ "type": "text", "text": text }],
                "isError": false
            }))
        }
        Err(msg) => Ok(json!({
            "content": [{ "type": "text", "text": msg }],
            "isError": true
        })),
    }
}

fn dispatch_tool(state: &mut McpState, name: &str, args: &Value) -> Result<Value, String> {
    match name {
        "cocut3d_status" => Ok(tool_status()),
        "motion_command_list" => Ok(tool_motion_command_list(args)),
        "motion_command_run" => tool_motion_command_run(&mut state.motion, args),
        "motion_mcp_tool" => tool_motion_mcp_tool(&mut state.motion, args),
        "hollywood_catalog" => Ok(json!({ "powers": catalog() })),
        "hollywood_execute" => tool_hollywood_execute(args),
        "hollywood_eval_expression" => tool_hollywood_eval_expression(args),
        "hollywood_solve_homography" => tool_hollywood_solve_homography(args),
        "studio_3d_list_commands" => tool_studio_list_commands(args),
        "studio_3d_run" => tool_studio_run(state, args),
        other => Err(format!("unknown tool `{other}`")),
    }
}

fn tool_status() -> Value {
    let motion_count = effectcraft_engine::command_specs().len();
    let motion_tools_count = motion_tools::available(false).count();
    let hollywood_count = catalog().len();
    json!({
        "app": "CoCut 3D",
        "version": env!("CARGO_PKG_VERSION"),
        "studios": ["motion", "vfx_lab", "sculpt3d", "nodelab", "animate2d", "stagemap"],
        "counts": {
            "motion_commands": motion_count,
            "motion_automation_tools": motion_tools_count,
            "hollywood_powers": hollywood_count
        }
    })
}

fn tool_motion_command_list(args: &Value) -> Value {
    let filter = args
        .get("filter")
        .and_then(Value::as_str)
        .map(str::to_ascii_lowercase);
    let commands: Vec<Value> = effectcraft_engine::command_specs()
        .iter()
        .filter(|spec| match &filter {
            Some(q) => {
                spec.id.to_ascii_lowercase().contains(q)
                    || spec.label.to_ascii_lowercase().contains(q)
            }
            None => true,
        })
        .map(|spec| {
            json!({
                "id": spec.id,
                "label": spec.label,
                "params": spec.params,
                "journal": spec.journal
            })
        })
        .collect();
    json!({ "count": commands.len(), "commands": commands })
}

fn tool_motion_command_run(backend: &mut Backend, args: &Value) -> Result<Value, String> {
    let id = args
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing required string field `id`".to_owned())?;
    let params = args.get("params").cloned().unwrap_or_else(|| json!({}));

    let mut result = backend
        .exec(id, params.clone())
        .map_err(|e| e.to_string())?;

    if id == "prop.get" {
        expand_prop_group_if_needed(backend, &params, &mut result);
    }

    Ok(result)
}

fn expand_prop_group_if_needed(backend: &mut Backend, params: &Value, result: &mut Value) {
    let prop_type = result
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_ascii_lowercase();
    let is_group = prop_type.contains("group") || result.get("value").is_some_and(Value::is_null);
    if !is_group {
        return;
    }

    let mut tree_params = Map::new();
    if let Some(layer) = params.get("layer") {
        tree_params.insert("layer".to_owned(), layer.clone());
    }
    if let Some(comp) = params.get("comp") {
        tree_params.insert("comp".to_owned(), comp.clone());
    }
    if let Some(time) = params.get("time") {
        tree_params.insert("time".to_owned(), time.clone());
    }
    tree_params.insert("depth".to_owned(), json!(4));

    let Ok(tree) = backend.exec("layer.tree", Value::Object(tree_params)) else {
        return;
    };

    let target_path = params.get("path").and_then(Value::as_str);
    let target_uid = result.get("uid").and_then(Value::as_u64);
    let Some(root) = tree.get("properties") else {
        return;
    };

    if let Some(node) = find_tree_node(root, target_path, target_uid)
        && let Some(children) = node.get("children")
        && let Some(obj) = result.as_object_mut()
    {
        obj.insert("expandedGroup".to_owned(), json!(true));
        obj.insert("children".to_owned(), children.clone());
    }
}

fn find_tree_node<'a>(node: &'a Value, path: Option<&str>, uid: Option<u64>) -> Option<&'a Value> {
    if let Some(wanted_uid) = uid
        && node.get("uid").and_then(Value::as_u64) == Some(wanted_uid)
    {
        return Some(node);
    }
    if let Some(wanted_path) = path
        && node.get("path").and_then(Value::as_str) == Some(wanted_path)
    {
        return Some(node);
    }
    let children = node.get("children")?.as_array()?;
    for child in children {
        if let Some(found) = find_tree_node(child, path, uid) {
            return Some(found);
        }
    }
    None
}

fn tool_motion_mcp_tool(backend: &mut Backend, args: &Value) -> Result<Value, String> {
    let tool = args
        .get("tool")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing required string field `tool`".to_owned())?;
    let tool_args = args
        .get("arguments")
        .cloned()
        .unwrap_or_else(|| json!({}));
    let reply = motion_tools::run(backend, tool, &tool_args).map_err(|e| e.to_string())?;
    match reply {
        Reply::Json(val) => Ok(val),
        Reply::Image { png, info } => Ok(json!({
            "info": info,
            "pngBytes": png.len(),
            "pngBase64": effectcraft_automation::base64::encode(&png)
        })),
    }
}

fn tool_hollywood_execute(args: &Value) -> Result<Value, String> {
    let id = args
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing required string field `id`".to_owned())?;
    let params = args.get("params").cloned().unwrap_or_else(|| json!({}));
    let width = args
        .get("width")
        .and_then(Value::as_u64)
        .unwrap_or(64)
        .clamp(4, 512) as u32;
    let height = args
        .get("height")
        .and_then(Value::as_u64)
        .unwrap_or(36)
        .clamp(4, 512) as u32;

    let mut frame = build_test_frame(width, height);
    let report = execute_power(id, &params, &mut frame, None)?;
    serde_json::to_value(report).map_err(|e| e.to_string())
}

fn build_test_frame(width: u32, height: u32) -> HollywoodFrame {
    let mut frame = HollywoodFrame::new_filled(width, height, [0.12, 0.14, 0.2, 1.0]);
    let w_f = width.max(1) as f32;
    let h_f = height.max(1) as f32;
    for y in 0..height {
        for x in 0..width {
            let u = x as f32 / w_f;
            let v = y as f32 / h_f;
            let dx = u - 0.5;
            let dy = v - 0.45;
            let spot = (-(dx * dx + dy * dy) * 14.0).exp();
            frame.set_pixel(
                x,
                y,
                [
                    (0.10 + 0.18 * u + 0.72 * spot).clamp(0.0, 1.0),
                    (0.12 + 0.20 * (1.0 - v) + 0.52 * spot).clamp(0.0, 1.0),
                    (0.18 + 0.30 * v + 0.35 * spot).clamp(0.0, 1.0),
                    1.0,
                ],
            );
        }
    }
    frame
}

fn tool_hollywood_eval_expression(args: &Value) -> Result<Value, String> {
    let expr = args
        .get("expression")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing required string field `expression`".to_owned())?;
    let t = args.get("t").and_then(Value::as_f64).unwrap_or(0.0);
    let fps = args.get("fps").and_then(Value::as_f64).unwrap_or(24.0);
    let duration = args.get("duration").and_then(Value::as_f64).unwrap_or(10.0);
    let value = args.get("value").and_then(Value::as_f64).unwrap_or(0.0);

    let mut ctx = ExprContext::new(t, fps, duration, value);
    ctx.beat = args.get("beat").and_then(Value::as_f64).unwrap_or(0.0);
    ctx.vocal = args.get("vocal").and_then(Value::as_f64).unwrap_or(0.0);
    ctx.bass = args.get("bass").and_then(Value::as_f64).unwrap_or(0.0);
    ctx.drums = args.get("drums").and_then(Value::as_f64).unwrap_or(0.0);
    ctx.other = args.get("other").and_then(Value::as_f64).unwrap_or(0.0);
    ctx.energy = args.get("energy").and_then(Value::as_f64).unwrap_or(0.0);

    if let Some(custom) = args.get("custom").and_then(Value::as_object) {
        for (k, v) in custom {
            if let Some(num) = v.as_f64() {
                ctx.custom.insert(k.clone(), num);
            }
        }
    }

    let result = eval_expression(expr, &ctx)?;
    Ok(json!({ "expression": expr, "t": ctx.t, "result": result }))
}

fn tool_hollywood_solve_homography(args: &Value) -> Result<Value, String> {
    let src = parse_quad(args.get("src"), "src")?;
    let dst = parse_quad(args.get("dst"), "dst")?;
    let h = solve_homography_dlt(src, dst)?;
    let h_inv = invert_homography_3x3(h)?;

    let mut projected = Vec::new();
    if let Some(points) = args.get("points").and_then(Value::as_array) {
        for pt in points {
            if let (Some(x), Some(y)) = (
                pt.get(0).and_then(Value::as_f64),
                pt.get(1).and_then(Value::as_f64),
            ) {
                projected.push(project_homography(h, x, y).map(|(px, py)| json!([px, py])));
            }
        }
    }

    Ok(json!({
        "homography": h,
        "inverse": h_inv,
        "projected": projected
    }))
}

fn parse_quad(val: Option<&Value>, name: &str) -> Result<[[f64; 2]; 4], String> {
    let arr = val
        .and_then(Value::as_array)
        .ok_or_else(|| format!("missing required quad array `{name}`"))?;
    if arr.len() != 4 {
        return Err(format!("`{name}` must contain exactly 4 [x, y] points"));
    }
    let mut quad = [[0.0_f64; 2]; 4];
    for (i, slot) in quad.iter_mut().enumerate() {
        let pt = arr
            .get(i)
            .and_then(Value::as_array)
            .ok_or_else(|| format!("`{name}[{i}]` must be [x, y]"))?;
        let x = pt
            .first()
            .and_then(Value::as_f64)
            .ok_or_else(|| format!("`{name}[{i}][0]` must be a number"))?;
        let y = pt
            .get(1)
            .and_then(Value::as_f64)
            .ok_or_else(|| format!("`{name}[{i}][1]` must be a number"))?;
        *slot = [x, y];
    }
    Ok(quad)
}

fn tool_studio_list_commands(args: &Value) -> Result<Value, String> {
    match args.get("studio").and_then(Value::as_str) {
        Some("sculpt3d") => Ok(cocut_sculpt3d::list_commands()),
        Some("nodelab") => Ok(cocut_nodelab::list_commands_json()),
        Some("animate2d") => Ok(cocut_animate2d::list_commands()),
        Some("stagemap") => Ok(cocut_stagemap::list_studio_commands()),
        None => Ok(json!({
            "sculpt3d": cocut_sculpt3d::list_commands(),
            "nodelab": cocut_nodelab::list_commands_json(),
            "animate2d": cocut_animate2d::list_commands(),
            "stagemap": cocut_stagemap::list_studio_commands()
        })),
        Some(other) => Err(format!(
            "unknown studio `{other}` (expected sculpt3d, nodelab, animate2d, or stagemap)"
        )),
    }
}

fn tool_studio_run(state: &mut McpState, args: &Value) -> Result<Value, String> {
    let studio = args
        .get("studio")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing required string field `studio`".to_owned())?;
    let command = args
        .get("command")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing required string field `command`".to_owned())?;
    let params = args.get("params").cloned().unwrap_or_else(|| json!({}));

    match studio {
        "sculpt3d" => {
            let outcome = cocut_sculpt3d::execute_command(
                &mut state.sculpt_scene,
                &mut state.sculpt_history,
                command,
                &params,
            )?;
            Ok(json!({ "studio": "sculpt3d", "changed": outcome.changed, "result": outcome.result }))
        }
        "nodelab" => {
            let (result, changed) =
                cocut_nodelab::execute_command(&mut state.nodelab, command, params)?;
            Ok(json!({ "studio": "nodelab", "changed": changed, "result": result }))
        }
        "animate2d" => {
            let result = cocut_animate2d::execute_command(&mut state.animate2d, command, params)?;
            Ok(json!({ "studio": "animate2d", "result": result }))
        }
        "stagemap" => {
            let result =
                cocut_stagemap::execute_studio_command(&mut state.stagemap, command, params)?;
            Ok(json!({ "studio": "stagemap", "result": result }))
        }
        other => Err(format!(
            "unknown studio `{other}` (expected sculpt3d, nodelab, animate2d, or stagemap)"
        )),
    }
}

fn tool_definitions() -> Value {
    json!([
        {
            "name": "cocut3d_status",
            "description": "Return CoCut 3D version, active studios, and command counts.",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "motion_command_list",
            "description": "List available Motion & Comp engine commands (optionally filtered).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "filter": { "type": "string", "description": "Case-insensitive substring filter." }
                }
            }
        },
        {
            "name": "motion_command_run",
            "description": "Execute any Motion & Comp engine command on the headless session. Automatically expands property groups on prop.get via layer.tree.",
            "inputSchema": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": { "type": "string" },
                    "params": { "type": "object" }
                }
            }
        },
        {
            "name": "motion_mcp_tool",
            "description": "Run a built-in effectcraft-automation tool (get_project, get_comp, get_layer, render_frame, etc.).",
            "inputSchema": {
                "type": "object",
                "required": ["tool"],
                "properties": {
                    "tool": { "type": "string" },
                    "arguments": { "type": "object" }
                }
            }
        },
        {
            "name": "hollywood_catalog",
            "description": "Return all 20 Hollywood/VFX powers and their parameter schemas.",
            "inputSchema": { "type": "object", "properties": {} }
        },
        {
            "name": "hollywood_execute",
            "description": "Execute a Hollywood/VFX power on a procedural test frame and return its report and metrics.",
            "inputSchema": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": { "type": "string" },
                    "params": { "type": "object" },
                    "width": { "type": "integer", "minimum": 4, "maximum": 512 },
                    "height": { "type": "integer", "minimum": 4, "maximum": 512 }
                }
            }
        },
        {
            "name": "hollywood_eval_expression",
            "description": "Evaluate a math/animation expression against ExprContext (supports sin, cos, clamp, lerp, smoothstep, wiggle, pulse, bass, beat, energy).",
            "inputSchema": {
                "type": "object",
                "required": ["expression"],
                "properties": {
                    "expression": { "type": "string" },
                    "t": { "type": "number" },
                    "fps": { "type": "number" },
                    "duration": { "type": "number" },
                    "value": { "type": "number" },
                    "beat": { "type": "number" },
                    "vocal": { "type": "number" },
                    "bass": { "type": "number" },
                    "drums": { "type": "number" },
                    "other": { "type": "number" },
                    "energy": { "type": "number" },
                    "custom": { "type": "object" }
                }
            }
        },
        {
            "name": "hollywood_solve_homography",
            "description": "Solve the exact 8x8 DLT projective homography mapping 4 source points to 4 destination points, plus inverse and optional point projections.",
            "inputSchema": {
                "type": "object",
                "required": ["src", "dst"],
                "properties": {
                    "src": { "type": "array", "minItems": 4, "maxItems": 4 },
                    "dst": { "type": "array", "minItems": 4, "maxItems": 4 },
                    "points": { "type": "array" }
                }
            }
        },
        {
            "name": "studio_3d_list_commands",
            "description": "List JSON commands for sculpt3d, nodelab, animate2d, and stagemap (or one selected studio).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "studio": { "type": "string", "enum": ["sculpt3d", "nodelab", "animate2d", "stagemap"] }
                }
            }
        },
        {
            "name": "studio_3d_run",
            "description": "Dispatch a JSON command into a stateful studio session (sculpt3d, nodelab, animate2d, or stagemap).",
            "inputSchema": {
                "type": "object",
                "required": ["studio", "command"],
                "properties": {
                    "studio": { "type": "string", "enum": ["sculpt3d", "nodelab", "animate2d", "stagemap"] },
                    "command": { "type": "string" },
                    "params": { "type": "object" }
                }
            }
        }
    ])
}
