//! CoCut Studio 3D (`cocut-sculpt3d`) — Ultra-lightweight pure-Rust 3D modeling,
//! BVH clay sculpting, dramatic PBR studio lighting, and keyframe animation studio.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::unimplemented,
        clippy::todo,
        clippy::unreachable
    )
)]

pub mod animation;
pub mod commands;
pub mod io_3d;
pub mod math;
pub mod mesh;
pub mod renderer;
pub mod scene;
pub mod sculpt;
pub mod ui;

pub use animation::{
    AnimationTimeline, BezierEasing, BridgePassSlices, CameraKeyframe, CameraMode, CameraPreset, CameraRig,
    CrossStudioBridgePacket, CrossStudioTarget, ObjectAnimationTrack, ObjectKeyframe, TurntableConfig,
};
pub use commands::{CommandOutcome, execute_command, list_commands};
pub use io_3d::{GlbMaterialInfo, export_glb, export_obj, import_glb, import_obj};
pub use math::{Aabb, Mat4, Ray, Transform3D, Vec2, Vec3, Vec4, aces_filmic};
pub use mesh::{MeshAdjacency, ModelingOp, PolyMesh, PrimitiveKind, Vertex};
pub use renderer::{
    DepthOfField, LightKind, LightingRig, PbrMaterial, RenderItem, RenderPasses, RenderQuality, SceneLight,
    StudioSkybox, VolumetricFog, render_scene_passes,
};
pub use scene::{SceneObject, Studio3DScene};
pub use sculpt::{
    BrushFalloff, SculptBrushKind, SculptBvh, SculptDeltaSnapshot, SculptHistory, SculptHit, SculptSettings,
    SculptStrokeDab, SymmetryAxes, apply_sculpt_dab, raycast_mesh,
};
pub use ui::{Studio3DTab, Studio3DUi, ViewportPass};
