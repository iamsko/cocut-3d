# CoCut NodeLab — Procedural Visual Node Graph, Texture & Live WGSL Shader Workshop

CoCut NodeLab is a pure-Rust, zero-unsafe, incremental procedural visual node graph, PBR material authoring engine, and live WGSL shader compiler designed for CoCut's modular creative suite.

## UI & Open-Source Architectural Research Findings

Before building NodeLab, we surveyed industry-standard node graph editors and permissive MIT/Apache-2.0 Rust procedural graphics engines to combine effortless workflow clarity with weak-laptop performance:

### 1. Pro Node-Graph UI/UX Study
- **Blender Shader & Geometry Nodes:**
  - Deep low-saturation dark canvas (`#141518`–`#181818`) with subtle multi-scale dot grid so typed wires pop without eye fatigue.
  - Strict color-coded typed sockets (Scalar gray, Vector blue, Color warm gold, Image emerald, Mask ivory, SDF violet, Audio rose) for immediate dataflow legibility without reading labels.
  - Non-blocking `Shift+A` / `Tab` / `Space` fuzzy Node Finder popup anchored near the cursor, collapsible node bodies, and `Alt+Drag` knife wire-slicing gesture.
  - Reroute nodes and translucent labeled Backdrop Group Frames to keep large 50+ node graphs readable.
- **Substance Designer:**
  - **Live inline node thumbnails** directly inside image/height/SDF cards so artists inspect every intermediate stage at a glance without constantly rewiring the output node.
  - **First-class PBR 4-map output** (Albedo, Tangent-Space Normal, Roughness, Height) plus split-pane 2D texture + 3D lit sphere/plane preview.
  - Height-to-Normal and Height-to-Ambient-Occlusion conversion nodes as core procedural building blocks.
- **TouchDesigner:**
  - Real-time time (`TimeDrive`) and audio spectrum (`AudioFftBand`) operators feeding directly into domain warps, feedback trails, and shader uniforms.
  - Interactive live parameter tweaking with zero modal dialogs and immediate visual response.
- **`egui-snarl` (MIT/Apache-2.0 Rust `egui` node-graph architecture):**
  - Strict separation between immutable graph evaluation/caching and immediate-mode `egui::Painter` presentation.
  - Viewport culling, cached GPU textures for inline thumbnails (only uploaded on revision change), forgiving socket hit radii, and tangent-scaled cubic Bézier wires.

### 2. MIT / Apache-2.0 Rust Procedural & WGSL Engine Patterns
- **DAG Incremental Dirty-Caching (inspired by `petgraph` + build-system invalidation):**
  - Explicit topological ordering with cycle rejection (`GraphError::CycleDetected`).
  - Per-node parameter + upstream input hash memoization: tweaking one downstream slider invalidates only that node and its topological descendants, guaranteeing `O(downstream)` re-evaluation instead of re-running upstream generators.
- **Weak-Laptop Adaptive Preview Resolution:**
  - Automatically renders at `128px` / `256px` while dragging sliders or orbiting preview lights, then settles to crisp `512px` / `1024px` when idle.
  - Parallel row evaluation via `rayon` with zero per-pixel heap allocations and finite-number sanitization (`NaN`/`Inf`-free).
- **WGSL Shader Transpiler (`wgpu` / `naga`-compatible WGSL):**
  - Topological IR lowering emits clean, standalone WGSL fragment shaders (`@group(0) @binding(0..2)` matching `cocut-mods`'s `mods/custom-fx/` contract) with a 16-byte-aligned uniform struct and JSON parameter manifest for **0-second live hot-reload** across Edit, Motion, Photo, Vector, and Develop.

## Crate Architecture

- `src/types.rs` — Strongly typed sockets (`Scalar`, `Vec2`, `Color`, `Image`, `Mask`, `Sdf`, `AudioFft`), safe coercion rules, `ImageBuffer`, `MaskBuffer`, `PbrMaterialMaps`, `PreviewQuality`, `EvalContext`.
- `src/graph.rs` — Serializable DAG (`NodeGraph`), 39 node kinds (`NodeKind`), backdrops, cycle detection, topological sort, `GraphEvaluator` dirty-caching engine, adaptive preview resolution state.
- `src/nodes/` — 39 high-speed procedural nodes split cleanly across `generators.rs`, `sdf.rs`, `filters.rs`, and `transforms.rs`.
- `src/wgsl_export.rs` — 1-Click **"Publish as Live CoCut Mod"** WGSL transpiler + JSON parameter manifest writer targeting `mods/custom-fx/`.
- `src/presets.rs` — 10 handcrafted multi-node pro starter presets (Liquid Chrome, Cyber Hologram, Procedural Wood/Stone PBR, Audio-Reactive Plasma, Voronoi Caustics, Halftone Comic, Volumetric Clouds, Kaleidoscope Tunnel, CRT Glitch, Reaction-Diffusion Coral).
- `src/ui.rs` — Studio-grade Dark Studio `egui` node canvas with dot grid, color-coded sockets, cubic Bézier noodles, drag-to-connect, `Alt+Drag` wire knife, inline node thumbnails, collapsible bodies, backdrops, minimap, `Tab`/`Space` fuzzy Add-Node popup, split 2D/PBR-3D/WGSL preview, and 1-click Publish button.
- `src/commands.rs` — JSON Command API (`nodelab.newGraph`, `nodelab.loadPreset`, `nodelab.addNode`, `nodelab.connect`, `nodelab.setParam`, `nodelab.evaluateRgba`, `nodelab.evaluatePbrMaps`, `nodelab.publishAsCustomFxMod`, plus list/export helpers).
