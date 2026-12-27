//! CoCut StageMap — projection mapping, keystone homography calibration,
//! 3D anamorphic corner illusions, object surface masking, ceiling audio
//! visualizers, head-tracked off-axis portals, shadow particle walls, and
//! clock-synced fake windows.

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

pub mod calibration;
pub mod commands;
pub mod illusions;
pub mod portal_interactive;
pub mod ui;
pub mod wifi_companion;

pub use calibration::{
    KeystoneCalibration, OutputConnectionMode, apply_keystone_warp, invert_3x3,
    project_point, render_test_pattern, solve_homography_4pt,
};
pub use commands::{
    StageMapMode, StageMapSession, execute_studio_command, list_studio_commands,
    render_preview_rgba,
};
pub use illusions::{
    CeilingAudioState, CornerRoomConfig, FilmingBackdropConfig, SurfacePolygon,
    point_in_polygon, render_ceiling_audio_viz, render_corner_illusion,
    render_filming_backdrop, render_object_surface_map,
};
pub use portal_interactive::{
    FakeWindowScene, FakeWindowState, HeadPose, PARTICLE_COUNT, ShadowParticleWall,
    compute_lighting_from_time, render_fake_window, render_head_tracked_portal,
    render_shadow_particle_wall,
};
pub use ui::show_stagemap_studio;
pub use wifi_companion::{
    CompanionServerConfig, CompanionSessionInfo, DEFAULT_COMPANION_PORT, build_companion_html,
    encode_mjpeg_frame_part,
};
