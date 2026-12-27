# CoCut Studio 3D (`cocut-sculpt3d`)

Ultra-lightweight pure-Rust 3D modeling, BVH clay sculpting, dramatic PBR studio lighting, and keyframe animation studio built for CoCut. Designed from the ground up to stay silky-smooth on modest laptops with zero GPU driver lock-in and zero heavy native C/C++ dependencies.

## Open-Source Architectural Inspirations (MIT / Apache-2.0)

CoCut Studio 3D is implemented from scratch in safe Rust (`#![forbid(unsafe_code)]`), drawing architectural design principles from well-known permissive-licensed Rust and graphics ecosystems:

- **`three-d` (MIT):** Clean separation between scene graph objects, camera projection models (focal-length perspective + orbit/fly controls), PBR metallic-roughness materials, and studio IBL/environment lighting.
- **`rend3` (MIT / Apache-2.0):** Modular render-pass architecture cleanly separating scene submission, lighting evaluation, and output buffers (Beauty, Linear Depth, World Normals) for downstream compositing.
- **`truck` (Apache-2.0):** Explicit, safe index-and-adjacency topology structures in Rust rather than pointer-heavy half-edge graphs, enabling robust boundary-aware modeling ops and Catmull-Clark subdivision without `unsafe`.
- **BVH-Accelerated Sculpting (`bvh` / `three-mesh-bvh` patterns):** Lightweight AABB bounding volume hierarchies with incremental refitting so localized clay brushes query only affected vertices in microseconds per dab.
- **glTF 2.0 / GLB Binary Specification & Wavefront OBJ:** Self-contained pure-Rust geometry serialization with 4-byte-aligned GLB v2 JSON + BIN chunks and metallic-roughness PBR factors.
- **Cook-Torrance GGX PBR + ACES Filmic Tone Mapping:** Physically based Trowbridge-Reitz GGX microfacet specular, Smith Schlick-GGX geometry masking, Fresnel-Schlick, clearcoat lobe, wrap subsurface scattering, procedural studio HDRI skyboxes, volumetric depth fog, and Krzysztof Narkowicz ACES Filmic tone mapping.

## Module Layout

| File | Responsibility |
| --- | --- |
| `src/math.rs` | Pure-Rust `Vec2`, `Vec3`, `Vec4`, `Mat4`, `Aabb`, `Ray`, `Transform3D`, safe division/normalization, ACES Filmic & sRGB curves |
| `src/mesh.rs` | Indexed polygonal `PolyMesh`, `MeshAdjacency`, 8 primitives (`Box`, `Icosphere`, `UvSphere`, `Cylinder`, `Torus`, `Plane`, `Cone`, `ExtrudedText3D`), modeling ops (`Extrude`, `Inset`, `Bevel`, `LoopCut`, `CatmullClarkSubdivide`, `SmoothNormals`, `Triangulate`, `Transform`) |
| `src/io_3d.rs` | Pure-Rust Wavefront OBJ and Khronos glTF 2.0 / GLB binary importer & exporter |
| `src/sculpt.rs` | AABB `SculptBvh`, 7 clay brushes (`Grab`, `Inflate`, `ClayStrips`, `Smooth`, `Crease`, `Pinch`, `Flatten`), live X/Y/Z symmetry, compact delta-snapshot Undo/Redo |
| `src/renderer.rs` | Rayon tile-based software PBR rasterizer with z-buffer, 4 procedural HDRI skyboxes, 5 light types, volumetric depth fog, DoF bokeh, adaptive interactive preview stride, and Beauty + Depth + Normal output passes |
| `src/animation.rs` | 18–135mm Orbit/Fly/Dolly `CameraRig`, cubic-bezier camera & object keyframe tracks, 360° turntable generator, and Cross-Studio Live Bridge for Edit, Motion, and Photo |
| `src/scene.rs` | Unified `Studio3DScene` document model with default dramatic studio starter scene |
| `src/commands.rs` | JSON command dispatcher and descriptors (`studio3d.*`) |
| `src/ui.rs` | Minimalist Dark Studio `egui` viewport with 3D grid floor, orientation & object gizmos, Outliner, Modeling/Sculpting/Lighting/Animation tabs, camera presets, and 1-click cross-studio send buttons |

## Registered JSON Commands

- `studio3d.createPrimitive`
- `studio3d.subdivide`
- `studio3d.modelingOp`
- `studio3d.sculptStroke`
- `studio3d.setMaterial`
- `studio3d.setLighting`
- `studio3d.setCamera`
- `studio3d.renderPasses`
- `studio3d.exportObj`
- `studio3d.exportGlb`
- `studio3d.animateTurntable`
- `studio3d.sendToStudio`
