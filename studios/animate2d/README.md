# CoCut Animate 2D (`cocut-animate2d`)

Ultra-lightweight pure-Rust **2D Cel Animation, Skeletal IK Character Rigging & Auto Lip-Sync Studio** for the CoCut Creative Suite.

## Open-Source Architectural Inspirations (MIT / Apache-2.0 & Open Standards)

During architectural design, we surveyed open-source 2D animation, inverse kinematics, state-machine, and phoneme lip-sync ecosystems and synthesized clean, pure-Rust implementations with zero heavy runtime dependencies:

1. **Traditional Cel Exposure Sheets & Light-Table Workflows** (*Pencil2D*, *OpenToonz*, *Friction*):
   - Multi-layer vector + raster cel exposure sheets (`1s` / `2s` / `3s` holds) with explicit `Key`, `Breakdown`, and `Inbetween` cel tags.
   - Configurable previous-red / next-blue onion-skinning with geometric distance falloff and keys-only filtering.
   - Non-destructive light-table canvas rotation & horizontal/vertical flip with exact canvas↔viewport coordinate round-trips.
2. **Skeletal Rigging, 2-Bone Analytic IK & FABRIK** (*FABRIK — Aristidou & Lasenby*, open skeletal rigs such as *OpenBone* / *Rigby2D*):
   - Closed-form law-of-cosines 2-bone analytic IK with pole-flip bend control and angular joint limits.
   - Multi-bone iterative **FABRIK** (*Forward And Backward Reaching Inverse Kinematics*) with per-joint angular constraints and root pinning, scaling cleanly to 100+ bone chains without matrix inversions.
   - Automatic bone-distance **Linear Blend Skinning (LBS)** (`bind_mesh_to_skeleton`, `deform_skinned_mesh`) with fixed stack-allocated top-4 bone weights per vertex (zero inner-loop heap allocations) and optional `rayon` parallel binding for large meshes.
   - Symplectic Euler **secondary spring physics** for automatic hair, cape, scarf, and ear follow-through.
3. **Automatic Voiceover Lip-Sync** (*Rhubarb Lip Sync* [MIT] & *Preston Blair* 9-mouth cartoon viseme taxonomy):
   - Pure-Rust radix-2 Cooley-Tukey FFT acoustic formant-ratio & band-energy analyzer converting mono or stereo PCM voiceovers into Preston Blair's 9 visemes (`Rest`, `A`, `E`, `I`, `O`, `U`, `MBP`, `FV`, `L`).
   - Temporal co-articulation smoothing and editable timeline keyframes with manual animator override locks.
4. **Interactive State Machine & Pose Blending** (*Rive* interactive state-machine workflow):
   - Trigger-driven state machine (`Idle`, `Talk`, `Walk`, `Wave`, `React`, plus custom states) with smoothstep cross-fade pose blending using shortest-arc angular interpolation.
   - Unified RGBA8 frame and frame-sequence renderer with transparent alpha support for direct drop into CoCut **Edit** and **Motion**.

## Crate Modules

- `src/math.rs` — Finite-safe 2D vectors, angular wrapping/interpolation, and Porter-Duff RGBA8 compositing.
- `src/cel_timeline.rs` — Multi-layer cel exposure sheet, pressure-interpolated strokes, raster cel layers, onion-skinning, and light-table transforms.
- `src/rig_ik.rs` — Hierarchical 2D skeleton, 2-Bone Analytic IK, FABRIK multi-bone IK with joint limits, secondary spring physics, bone-distance mesh skinning, and barycentric software triangle rasterizer.
- `src/lip_sync.rs` — Pure-Rust FFT formant-ratio & band-energy Preston Blair viseme analyzer, co-articulation filter, and procedural mouth preview renderer.
- `src/state_machine.rs` — Interactive animation state machine, cross-fade pose blending, dope-sheet summary, and RGBA frame-sequence renderer.
- `src/project.rs` — Unified `Animate2DProject` document & starter humanoid rig factory.
- `src/commands.rs` — JSON Command API (`anim2d.*`) for in-process and standalone sidecar IPC execution.
- `src/ui.rs` — Pro minimalist Dark Studio `egui` UI with interactive canvas, bone/IK gizmos, exposure sheet/dope sheet, rig inspector, auto lip-sync panel, and state machine triggers.

## Registered JSON Commands

- `anim2d.newProject`
- `anim2d.addCelStroke`
- `anim2d.setOnionSkin`
- `anim2d.createSkeleton`
- `anim2d.solveIk`
- `anim2d.bindMesh`
- `anim2d.autoLipSync`
- `anim2d.setStateTrigger`
- `anim2d.renderFrameRgba`

## Safety & Weak-Laptop Guarantees

- `#![forbid(unsafe_code)]`
- Zero `unwrap()`, `expect()`, `panic!()`, `todo!()`, `unimplemented!()`, or wildcard imports in non-test code.
- Strict `NaN`/`Inf` sanitization, zero-dimension buffer guards, and bounded loop iteration caps.
- Zero per-vertex / per-pixel heap allocations in mesh skinning, stroke rasterization, and FFT lip-sync hot loops.
