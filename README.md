# CoCut 3D

Standalone pure-Rust **3D, Motion Compositing, Procedural Shaders, 2D Animation & VFX Lab** desktop application and MCP AI server.

Part of the modular **CoCut** creative suite:

- **CoCut 3D** *(this repository)* — Motion & Comp, 3D VFX Lab, 3D Sculpt, NodeLab Shaders, Animate 2D, StageMap 3D
- **CoCut Video** (`cocut-video`) — NLE Timeline, 20 Hollywood Powers, Broadcast Scopes, `.cube` LUTs, DocuForge & Storyboard
- **CoCut Canvas** (`cocut-canvas`) — Photo, Illustration / Vector, RAW Develop & still-image studios

## Workspaces & Tabs

| Tab | Engine Crate | Capabilities |
| :--- | :--- | :--- |
| **Motion & Comp** | `effectcraft-ui-egui` + `effectcraft-host` | Full layer compositor, timeline, keyframes, expressions, effects, masks, tracking, 3D camera/lights, render queue |
| **3D VFX Lab** | `cocut-hollywood` | Interactive catalog of all 20 Hollywood/VFX powers with schema-driven sliders, live Bézier & damped-spring curve canvas, live math expression evaluator with sparkline, and 8×8 DLT corner-pin homography solver |
| **3D Sculpt** | `cocut-sculpt3d` | Pure-Rust 3D modeling, Catmull-Clark subdivision, BVH clay sculpting with symmetry, PBR studio lighting, OBJ/GLB I/O |
| **NodeLab** | `cocut-nodelab` | Procedural node graph, 10 built-in presets, dirty-cached evaluation, 2D/PBR-sphere/PBR-plane preview, live WGSL transpilation & mod publishing |
| **Animate 2D** | `cocut-animate2d` | Cel animation timeline, onion skinning, 2-Bone/FABRIK IK rigging, mesh skinning, auto voiceover lip-sync, animation state machine |
| **StageMap 3D** | `cocut-stagemap` | Projection mapping calibration, DLT keystone warp, 3D corner pop-out illusions, object surface masking, ceiling audio viz, head-tracked portal, shadow particle wall, clock-synced fake window |

## Building

```bash
cargo build --release --package cocut-3d
```

For size-optimized builds while keeping hot pixel/compositor crates at `-O3`:

```bash
cargo build --profile featherweight --package cocut-3d
```

Binary output: `CoCut-3D` (`CoCut-3D.exe` on Windows).

## MCP AI Server

Launch CoCut 3D as a newline-delimited JSON-RPC 2.0 Model Context Protocol server over stdio:

```bash
CoCut-3D --mcp
```

Example MCP client configuration:

```json
{
  "mcpServers": {
    "cocut-3d": {
      "command": "CoCut-3D",
      "args": ["--mcp"]
    }
  }
}
```

### Exposed MCP Tools

- `cocut3d_status` — Version, active studios, and command counts
- `motion_command_list` — Discover all Motion & Comp engine commands
- `motion_command_run` — Execute any Motion command on a live headless `Session` (automatically expands `prop.get` property groups via `layer.tree`)
- `motion_mcp_tool` — Invoke built-in `effectcraft-automation` tools (`get_project`, `get_comp`, `get_layer`, `render_frame`, etc.)
- `hollywood_catalog` — List all 20 Hollywood/VFX powers and parameter schemas
- `hollywood_execute` — Run a Hollywood/VFX power on a test frame and return metrics
- `hollywood_eval_expression` — Evaluate curve/motion math expressions (`wiggle`, `pulse`, `smoothstep`, audio stems)
- `hollywood_solve_homography` — Solve exact 8×8 DLT projective homography and its inverse
- `studio_3d_list_commands` — List JSON commands for `sculpt3d`, `nodelab`, `animate2d`, and `stagemap`
- `studio_3d_run` — Dispatch commands into stateful `sculpt3d`, `nodelab`, `animate2d`, or `stagemap` sessions

## Architecture & Quality

- Pure Rust with `#![forbid(unsafe_code)]`
- Zero non-test `unwrap`/`expect`/`panic`/`todo`/`unimplemented`/`unreachable` in `apps/cocut-3d`
- Quiet-Luxury Obsidian UI (`#0E1014` surface, `#20242E` hairlines, `#3B82F6` cobalt underline) with live Dark / Light theme switching

## Legal & Security

- Licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option
- Third-party attributions: [NOTICE](NOTICE) and [ATTRIBUTION.md](ATTRIBUTION.md)
- Disclaimer & warranty notice: [DISCLAIMER.md](DISCLAIMER.md)
- Vulnerability reporting: [SECURITY.md](SECURITY.md)
