//! CoCut Animate 2D — Ultra-Lightweight 2D Cel Animation, Skeletal IK Character Rigging,
//! Automatic Voiceover Lip-Sync & Interactive State Machine Studio.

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

pub mod cel_timeline;
pub mod commands;
pub mod lip_sync;
pub mod math;
pub mod project;
pub mod rig_ik;
pub mod state_machine;
pub mod ui;

pub use cel_timeline::{
    BrushStyle, CelFrame, CelLayer, CelStroke, CelTimeline, FrameTag, LightTableConfig,
    OnionSkinConfig, RasterCel, StrokePoint,
};
pub use commands::{COMMAND_IDS, execute_command, list_commands};
pub use lip_sync::{
    LipSyncConfig, LipSyncKeyframe, LipSyncTrack, Viseme, analyze_voiceover_pcm,
    rasterize_viseme_mouth_rgba,
};
pub use math::{Rgba8, Vec2};
pub use project::{Animate2DProject, compute_fit_dimensions};
pub use rig_ik::{
    Bone, BoneWeight, BoneWorldTransform, IkChain, IkSolveResult, IkSolverKind, JointLimit,
    MeshTexture, MeshVertex, Skeleton, SkinnedMesh, SpringBoneConfig, SpringState,
    VertexSkinWeights, bind_mesh_to_skeleton, deform_skinned_mesh, rasterize_skinned_mesh_rgba,
};
pub use state_machine::{
    ActiveBlend, AnimClip, AnimState, BonePoseDelta, DopeSheetRow, EvaluatedPose, PoseKeyframe,
    RenderedFrameRgba, StateMachine, TransitionRule, apply_pose_to_skeleton, blend_poses,
};
pub use ui::{
    Animate2DTool, Animate2DUiAction, Animate2DUiState, InspectorTab, show_animate2d_studio,
};
