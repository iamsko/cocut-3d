//! Locked JSON Command API and IPC preview renderer for CoCut StageMap.
//!
//! Exports all 15 `stagemap.*` commands and applies keystone homography warp
//! during preview rendering when calibration is enabled.

use cocut_mods::{command_descriptor_json, encode_base64};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::calibration::{
    KeystoneCalibration, OutputConnectionMode, apply_keystone_warp, render_test_pattern,
    solve_homography_4pt,
};
use crate::illusions::{
    CeilingAudioState, CornerRoomConfig, FilmingBackdropConfig, SurfacePolygon,
    render_ceiling_audio_viz, render_corner_illusion, render_filming_backdrop,
    render_object_surface_map,
};
use crate::portal_interactive::{
    FakeWindowScene, FakeWindowState, HeadPose, PARTICLE_COUNT, ShadowParticleWall,
    compute_lighting_from_time, render_fake_window, render_head_tracked_portal,
    render_shadow_particle_wall,
};
use crate::wifi_companion::{CompanionServerConfig, build_companion_html};

/// Active projection mode inside CoCut StageMap.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StageMapMode {
    #[default]
    CornerIllusion3d,
    ObjectSurfaceMap,
    CeilingAudioViz,
    HeadTrackedPortal,
    ShadowParticleWall,
    FakeWindowClock,
}

impl StageMapMode {
    pub const ALL: [Self; 6] = [
        Self::CornerIllusion3d,
        Self::ObjectSurfaceMap,
        Self::CeilingAudioViz,
        Self::HeadTrackedPortal,
        Self::ShadowParticleWall,
        Self::FakeWindowClock,
    ];

    pub const fn slug(self) -> &'static str {
        match self {
            Self::CornerIllusion3d => "corner_illusion_3d",
            Self::ObjectSurfaceMap => "object_surface_map",
            Self::CeilingAudioViz => "ceiling_audio_viz",
            Self::HeadTrackedPortal => "head_tracked_portal",
            Self::ShadowParticleWall => "shadow_particle_wall",
            Self::FakeWindowClock => "fake_window_clock",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::CornerIllusion3d => "3D Corner Illusion",
            Self::ObjectSurfaceMap => "Object Surface Map",
            Self::CeilingAudioViz => "Ceiling Audio Viz",
            Self::HeadTrackedPortal => "Head-Tracked Portal",
            Self::ShadowParticleWall => "Shadow Particle Wall",
            Self::FakeWindowClock => "Fake Window Clock",
        }
    }
}

/// Complete persistent StageMap studio session state.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct StageMapSession {
    pub mode: StageMapMode,
    pub calibration: KeystoneCalibration,
    pub corner_room: CornerRoomConfig,
    pub surface_polygons: Vec<SurfacePolygon>,
    pub audio_ceiling: CeilingAudioState,
    pub backdrop: FilmingBackdropConfig,
    pub head_pose: HeadPose,
    pub particle_wall: ShadowParticleWall,
    pub fake_window: FakeWindowState,
    #[serde(default)]
    pub companion: CompanionServerConfig,
    #[serde(skip)]
    pub cached_frame: Vec<u8>,
}

impl StageMapSession {
    /// Release cached rendered RGBA buffers and transient particle/diff buffers.
    pub fn trim_caches(&mut self) {
        self.cached_frame.clear();
        self.cached_frame.shrink_to_fit();
        self.particle_wall.trim_caches();
    }
}

/// Return the JSON descriptor catalog for all 15 StageMap studio commands.
pub fn list_studio_commands() -> Value {
    json!({
        "commands": [
            command_descriptor_json("stagemap.setMode", "Switch StageMap Mode", "mode", true),
            command_descriptor_json("stagemap.calibrate.setKeystoneCorners", "Set Keystone Output Quad Corners", "corners (4x [x,y]), enable?", true),
            command_descriptor_json("stagemap.calibrate.solveHomography", "Solve 3x3 DLT Homography", "src (4x [x,y]), dst (4x [x,y])", false),
            command_descriptor_json("stagemap.calibrate.testPattern", "Toggle Calibration Test Grid", "enabled", true),
            command_descriptor_json("stagemap.illusion.configureCornerRoom", "Configure 3D Corner Illusion Room", "depth?, corner_split_x?, grid_divisions?, pop_out_amount?, phase_s?", true),
            command_descriptor_json("stagemap.illusion.addSurfacePolygon", "Add Object Surface Mask Polygon", "name?, vertices ([[x,y],...]), fill_rgb?, outline_rgb?, glow_strength?", true),
            command_descriptor_json("stagemap.illusion.stepAudioCeiling", "Step 16-Band Beat-Reactive Ceiling", "bands?, beat_pulse?, dt_s?", true),
            command_descriptor_json("stagemap.illusion.setFilmingBackdrop", "Configure Anamorphic Bokeh Backdrop", "enabled?, bokeh_count?, anamorphic_stretch?, warmth?", true),
            command_descriptor_json("stagemap.portal.updateHeadPose", "Update Head-Tracked Portal Frustum", "x, y, z", true),
            command_descriptor_json("stagemap.portal.stepShadowParticles", "Step 2,000-Particle Shadow Wall", "frame_luma?, dt_s?", true),
            command_descriptor_json("stagemap.window.syncLocalClock", "Sync Fake Window to Local Clock", "scene?, utc_offset_minutes?, override_hour?, mullions?", true),
            command_descriptor_json("stagemap.output.setConnection", "Set Projector Output Connection", "mode, label?, brightness?", true),
            command_descriptor_json("stagemap.renderFrame", "Render StageMap Preview RGBA Frame", "width?, height?", false),
            command_descriptor_json("stagemap.companion.startSpec", "Configure WiFi Browser Companion Spec", "host?, port?, fps?, fullscreen?, title?", true),
            command_descriptor_json("stagemap.companion.renderHtml", "Render Fullscreen WiFi Companion HTML5 Viewer", "port?, fps?, fullscreen?, title?", false),
        ]
    })
}

/// Dispatch one of the 15 `stagemap.*` commands against `session`.
pub fn execute_studio_command(
    session: &mut StageMapSession,
    command: &str,
    params: Value,
) -> Result<Value, String> {
    match command {
        "stagemap.setMode" => cmd_set_mode(session, &params),
        "stagemap.calibrate.setKeystoneCorners" => cmd_set_keystone_corners(session, &params),
        "stagemap.calibrate.solveHomography" => cmd_solve_homography(&params),
        "stagemap.calibrate.testPattern" => cmd_test_pattern(session, &params),
        "stagemap.illusion.configureCornerRoom" => cmd_configure_corner_room(session, &params),
        "stagemap.illusion.addSurfacePolygon" => cmd_add_surface_polygon(session, &params),
        "stagemap.illusion.stepAudioCeiling" => cmd_step_audio_ceiling(session, &params),
        "stagemap.illusion.setFilmingBackdrop" => cmd_set_filming_backdrop(session, &params),
        "stagemap.portal.updateHeadPose" => cmd_update_head_pose(session, &params),
        "stagemap.portal.stepShadowParticles" => cmd_step_shadow_particles(session, &params),
        "stagemap.window.syncLocalClock" => cmd_sync_local_clock(session, &params),
        "stagemap.output.setConnection" => cmd_set_connection(session, &params),
        "stagemap.renderFrame" => Ok(cmd_render_frame(session, &params)),
        "stagemap.companion.startSpec" => Ok(cmd_companion_start_spec(session, &params)),
        "stagemap.companion.renderHtml" => Ok(cmd_companion_render_html(session, &params)),
        other => Err(format!("unknown stagemap command: `{other}`")),
    }
}

/// Render the current StageMap scene clamped to `(max_width, max_height)`,
/// applying the keystone perspective homography warp when calibration is enabled.
pub fn render_preview_rgba(
    session: &StageMapSession,
    max_width: u32,
    max_height: u32,
) -> (u32, u32, Vec<u8>) {
    let w = if max_width == 0 { 480 } else { max_width.clamp(16, 1920) };
    let h = if max_height == 0 { 270 } else { max_height.clamp(16, 1080) };

    let mut frame = if session.calibration.show_test_pattern {
        render_test_pattern(w, h)
    } else if session.backdrop.enabled && session.mode == StageMapMode::CornerIllusion3d {
        let fg = render_corner_illusion(w, h, &session.corner_room);
        let bg = render_filming_backdrop(w, h, &session.backdrop);
        blend_screen(&bg, &fg, 0.72)
    } else {
        match session.mode {
            StageMapMode::CornerIllusion3d => render_corner_illusion(w, h, &session.corner_room),
            StageMapMode::ObjectSurfaceMap => {
                render_object_surface_map(w, h, &session.surface_polygons)
            }
            StageMapMode::CeilingAudioViz => {
                render_ceiling_audio_viz(w, h, &session.audio_ceiling)
            }
            StageMapMode::HeadTrackedPortal => {
                render_head_tracked_portal(w, h, &session.head_pose)
            }
            StageMapMode::ShadowParticleWall => {
                render_shadow_particle_wall(w, h, &session.particle_wall)
            }
            StageMapMode::FakeWindowClock => render_fake_window(w, h, &session.fake_window),
        }
    };

    if session.calibration.enabled {
        frame = apply_keystone_warp(&frame, w, h, session.calibration.homography);
    }

    let bright = session.calibration.brightness;
    if (bright - 1.0).abs() > 0.01 && bright.is_finite() {
        let gain = bright.clamp(0.1, 2.0);
        for px in frame.chunks_exact_mut(4) {
            px[0] = (f32::from(px[0]) * gain).round().clamp(0.0, 255.0) as u8;
            px[1] = (f32::from(px[1]) * gain).round().clamp(0.0, 255.0) as u8;
            px[2] = (f32::from(px[2]) * gain).round().clamp(0.0, 255.0) as u8;
        }
    }

    (w, h, frame)
}

fn cmd_set_mode(session: &mut StageMapSession, params: &Value) -> Result<Value, String> {
    let raw = params
        .get("mode")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing string param `mode`".to_string())?;
    let mode = parse_mode(raw)?;
    session.mode = mode;
    Ok(json!({ "mode": mode.slug(), "label": mode.label() }))
}

fn cmd_set_keystone_corners(session: &mut StageMapSession, params: &Value) -> Result<Value, String> {
    let corners = parse_quad(params.get("corners"))?;
    let unit = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let h = solve_homography_4pt(unit, corners)
        .ok_or_else(|| "degenerate or collinear keystone corners".to_string())?;
    session.calibration.dst_corners = corners;
    session.calibration.homography = h;
    if let Some(enable) = params.get("enable").and_then(Value::as_bool) {
        session.calibration.enabled = enable;
    } else {
        session.calibration.enabled = true;
    }
    Ok(json!({
        "enabled": session.calibration.enabled,
        "corners": corners,
        "homography": h,
    }))
}

fn cmd_solve_homography(params: &Value) -> Result<Value, String> {
    let src = parse_quad(params.get("src"))?;
    let dst = parse_quad(params.get("dst"))?;
    let h = solve_homography_4pt(src, dst)
        .ok_or_else(|| "failed to solve homography: degenerate or collinear quad".to_string())?;
    Ok(json!({ "homography": h }))
}

fn cmd_test_pattern(session: &mut StageMapSession, params: &Value) -> Result<Value, String> {
    let enabled = params
        .get("enabled")
        .and_then(Value::as_bool)
        .unwrap_or(!session.calibration.show_test_pattern);
    session.calibration.show_test_pattern = enabled;
    Ok(json!({ "show_test_pattern": enabled }))
}

fn cmd_configure_corner_room(
    session: &mut StageMapSession,
    params: &Value,
) -> Result<Value, String> {
    if let Some(v) = params.get("depth").and_then(Value::as_f64) {
        session.corner_room.depth = (v as f32).clamp(0.4, 3.0);
    }
    if let Some(v) = params.get("corner_split_x").and_then(Value::as_f64) {
        session.corner_room.corner_split_x = (v as f32).clamp(0.2, 0.8);
    }
    if let Some(v) = params.get("grid_divisions").and_then(Value::as_u64) {
        session.corner_room.grid_divisions = (v as u32).clamp(2, 24);
    }
    if let Some(v) = params.get("pop_out_amount").and_then(Value::as_f64) {
        session.corner_room.pop_out_amount = (v as f32).clamp(0.0, 1.0);
    }
    if let Some(v) = params.get("phase_s").and_then(Value::as_f64) {
        session.corner_room.phase_s = v as f32;
    }
    session.mode = StageMapMode::CornerIllusion3d;
    Ok(json!({ "corner_room": session.corner_room }))
}

fn cmd_add_surface_polygon(
    session: &mut StageMapSession,
    params: &Value,
) -> Result<Value, String> {
    let name = params
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("Surface")
        .to_string();
    let verts_val = params
        .get("vertices")
        .and_then(Value::as_array)
        .ok_or_else(|| "missing array param `vertices`".to_string())?;
    let mut vertices = Vec::with_capacity(verts_val.len());
    for item in verts_val {
        vertices.push(parse_pt(item)?);
    }
    if vertices.len() < 3 {
        return Err("surface polygon requires at least 3 vertices".into());
    }
    let fill_rgb = parse_rgb(params.get("fill_rgb")).unwrap_or([32, 92, 196]);
    let outline_rgb = parse_rgb(params.get("outline_rgb")).unwrap_or([125, 211, 252]);
    let glow_strength = params
        .get("glow_strength")
        .and_then(Value::as_f64)
        .map(|v| (v as f32).clamp(0.0, 1.0))
        .unwrap_or(0.6);
    session.surface_polygons.push(SurfacePolygon {
        name,
        vertices,
        fill_rgb,
        outline_rgb,
        glow_strength,
    });
    session.mode = StageMapMode::ObjectSurfaceMap;
    Ok(json!({ "polygon_count": session.surface_polygons.len() }))
}

fn cmd_step_audio_ceiling(
    session: &mut StageMapSession,
    params: &Value,
) -> Result<Value, String> {
    let incoming: Vec<f32> = params
        .get("bands")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_f64)
                .map(|v| v as f32)
                .collect()
        })
        .unwrap_or_default();
    let beat_pulse = params
        .get("beat_pulse")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(0.0);
    let dt_s = params
        .get("dt_s")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(1.0 / 60.0);
    session.audio_ceiling.step(&incoming, beat_pulse, dt_s);
    session.mode = StageMapMode::CeilingAudioViz;
    Ok(json!({
        "beat_energy": session.audio_ceiling.beat_energy,
        "bands": session.audio_ceiling.bands,
        "time_s": session.audio_ceiling.time_s,
    }))
}

fn cmd_set_filming_backdrop(
    session: &mut StageMapSession,
    params: &Value,
) -> Result<Value, String> {
    if let Some(v) = params.get("enabled").and_then(Value::as_bool) {
        session.backdrop.enabled = v;
    }
    if let Some(v) = params.get("bokeh_count").and_then(Value::as_u64) {
        session.backdrop.bokeh_count = (v as u32).clamp(1, 32);
    }
    if let Some(v) = params.get("anamorphic_stretch").and_then(Value::as_f64) {
        session.backdrop.anamorphic_stretch = (v as f32).clamp(1.0, 3.5);
    }
    if let Some(v) = params.get("warmth").and_then(Value::as_f64) {
        session.backdrop.warmth = (v as f32).clamp(0.0, 1.0);
    }
    Ok(json!({ "backdrop": session.backdrop }))
}

fn cmd_update_head_pose(session: &mut StageMapSession, params: &Value) -> Result<Value, String> {
    let x = params.get("x").and_then(Value::as_f64).unwrap_or(0.0) as f32;
    let y = params.get("y").and_then(Value::as_f64).unwrap_or(0.0) as f32;
    let z = params.get("z").and_then(Value::as_f64).unwrap_or(1.0) as f32;
    session.head_pose.update_head_pose(x, y, z);
    session.mode = StageMapMode::HeadTrackedPortal;
    let frustum = session.head_pose.asymmetric_frustum(0.8, 0.45, 0.5);
    Ok(json!({ "head_pose": session.head_pose, "frustum": frustum }))
}

fn cmd_step_shadow_particles(
    session: &mut StageMapSession,
    params: &Value,
) -> Result<Value, String> {
    let luma: Vec<u8> = params
        .get("frame_luma")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_u64)
                .map(|v| v.min(255) as u8)
                .collect()
        })
        .unwrap_or_default();
    let dt_s = params
        .get("dt_s")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(1.0 / 60.0);
    let collisions = session.particle_wall.step_with_silhouette(&luma, dt_s);
    session.mode = StageMapMode::ShadowParticleWall;
    Ok(json!({
        "particle_count": PARTICLE_COUNT,
        "collisions": collisions,
        "sim_time_s": session.particle_wall.sim_time_s,
    }))
}

fn cmd_sync_local_clock(session: &mut StageMapSession, params: &Value) -> Result<Value, String> {
    if let Some(scene_raw) = params.get("scene").and_then(Value::as_str) {
        session.fake_window.scene = parse_window_scene(scene_raw)?;
    }
    if let Some(m) = params.get("mullions").and_then(Value::as_bool) {
        session.fake_window.window_mullions = m;
    }
    let offset = params
        .get("utc_offset_minutes")
        .and_then(Value::as_i64)
        .map(|v| v as i32)
        .unwrap_or(session.fake_window.utc_offset_minutes);
    let override_hour = params.get("override_hour").and_then(Value::as_f64).map(|v| v as f32);
    let lighting = session.fake_window.sync_local_clock(offset, override_hour);
    session.mode = StageMapMode::FakeWindowClock;
    Ok(json!({
        "scene": session.fake_window.scene.slug(),
        "lighting": lighting,
        "iso_time": session.fake_window.last_iso_time,
    }))
}

fn cmd_set_connection(session: &mut StageMapSession, params: &Value) -> Result<Value, String> {
    if let Some(raw) = params.get("mode").and_then(Value::as_str) {
        session.calibration.output_mode = match raw.to_ascii_lowercase().as_str() {
            "hdmi" | "hdmi_direct" | "hdmidirect" => OutputConnectionMode::HdmiDirect,
            "wifi" | "wifi_screen_cast" | "wifiscreencast" | "cast" => {
                OutputConnectionMode::WifiScreenCast
            }
            "usb_c" | "usb_c_display_port" | "displayport" => OutputConnectionMode::UsbCDisplayPort,
            "virtual" | "virtual_preview" | "preview" => OutputConnectionMode::VirtualPreview,
            other => return Err(format!("unknown output connection mode: `{other}`")),
        };
    }
    if let Some(label) = params.get("label").and_then(Value::as_str) {
        session.calibration.output_label = label.to_string();
    }
    if let Some(bright) = params.get("brightness").and_then(Value::as_f64) {
        session.calibration.brightness = (bright as f32).clamp(0.1, 2.0);
    }
    Ok(json!({
        "output_mode": session.calibration.output_mode.slug(),
        "output_label": session.calibration.output_label,
        "brightness": session.calibration.brightness,
    }))
}

fn cmd_render_frame(session: &mut StageMapSession, params: &Value) -> Value {
    let mw = params.get("width").and_then(Value::as_u64).unwrap_or(320) as u32;
    let mh = params.get("height").and_then(Value::as_u64).unwrap_or(180) as u32;
    let (w, h, rgba) = render_preview_rgba(session, mw, mh);
    let b64 = encode_base64(&rgba);
    session.cached_frame = rgba;
    let light = compute_lighting_from_time(session.fake_window.hour_f32);
    json!({
        "width": w,
        "height": h,
        "mode": session.mode.slug(),
        "keystone_enabled": session.calibration.enabled,
        "lighting_phase": light.phase_name,
        "rgba_base64": b64,
    })
}

fn apply_companion_overrides(cfg: &mut CompanionServerConfig, params: &Value) {
    if let Some(port) = params.get("port").and_then(Value::as_u64) {
        cfg.port = port.min(u16::MAX as u64) as u16;
    }
    if let Some(fps) = params.get("fps").and_then(Value::as_u64) {
        cfg.fps = fps as u32;
    }
    if let Some(fs) = params.get("fullscreen").and_then(Value::as_bool) {
        cfg.fullscreen = fs;
    }
    if let Some(title) = params.get("title").and_then(Value::as_str) {
        cfg.title = title.to_string();
    }
    *cfg = cfg.sanitized();
}

fn cmd_companion_start_spec(session: &mut StageMapSession, params: &Value) -> Value {
    apply_companion_overrides(&mut session.companion, params);
    let host = params.get("host").and_then(Value::as_str).unwrap_or("127.0.0.1");
    let info = session.companion.session_info(host);
    session.calibration.output_mode = OutputConnectionMode::WifiScreenCast;
    json!({
        "config": session.companion,
        "session": info,
    })
}

fn cmd_companion_render_html(session: &mut StageMapSession, params: &Value) -> Value {
    let mut cfg = session.companion.clone();
    apply_companion_overrides(&mut cfg, params);
    let html = build_companion_html(&cfg);
    json!({
        "content_type": "text/html; charset=utf-8",
        "bytes": html.len(),
        "html": html,
    })
}

fn parse_mode(raw: &str) -> Result<StageMapMode, String> {
    match raw.to_ascii_lowercase().as_str() {
        "corner_illusion_3d" | "cornerillusion3d" | "corner" => Ok(StageMapMode::CornerIllusion3d),
        "object_surface_map" | "objectsurfacemap" | "surface" => Ok(StageMapMode::ObjectSurfaceMap),
        "ceiling_audio_viz" | "ceilingaudioviz" | "ceiling" => Ok(StageMapMode::CeilingAudioViz),
        "head_tracked_portal" | "headtrackedportal" | "portal" => Ok(StageMapMode::HeadTrackedPortal),
        "shadow_particle_wall" | "shadowparticlewall" | "particles" => {
            Ok(StageMapMode::ShadowParticleWall)
        }
        "fake_window_clock" | "fakewindowclock" | "window" => Ok(StageMapMode::FakeWindowClock),
        other => Err(format!("unknown stagemap mode: `{other}`")),
    }
}

fn parse_window_scene(raw: &str) -> Result<FakeWindowScene, String> {
    match raw.to_ascii_lowercase().as_str() {
        "tokyo_neon_rain" | "tokyoneonrain" | "tokyo" => Ok(FakeWindowScene::TokyoNeonRain),
        "alpine_sunrise" | "alpinesunrise" | "alpine" => Ok(FakeWindowScene::AlpineSunrise),
        "orbital_cupola" | "orbitalcupola" | "orbital" => Ok(FakeWindowScene::OrbitalCupola),
        "bioluminescent_reef" | "bioluminescentreef" | "reef" => {
            Ok(FakeWindowScene::BioluminescentReef)
        }
        other => Err(format!("unknown fake window scene: `{other}`")),
    }
}

fn parse_quad(val: Option<&Value>) -> Result<[[f32; 2]; 4], String> {
    let arr = val
        .and_then(Value::as_array)
        .ok_or_else(|| "missing 4-point array param".to_string())?;
    if arr.len() != 4 {
        return Err("expected exactly 4 corner points".into());
    }
    Ok([
        parse_pt(&arr[0])?,
        parse_pt(&arr[1])?,
        parse_pt(&arr[2])?,
        parse_pt(&arr[3])?,
    ])
}

fn parse_pt(val: &Value) -> Result<[f32; 2], String> {
    let pair = val
        .as_array()
        .ok_or_else(|| "point must be a 2-element array [x, y]".to_string())?;
    if pair.len() != 2 {
        return Err("point must contain exactly 2 numbers".into());
    }
    let x = pair[0]
        .as_f64()
        .ok_or_else(|| "point x must be numeric".to_string())? as f32;
    let y = pair[1]
        .as_f64()
        .ok_or_else(|| "point y must be numeric".to_string())? as f32;
    Ok([x, y])
}

fn parse_rgb(val: Option<&Value>) -> Option<[u8; 3]> {
    let arr = val?.as_array()?;
    if arr.len() != 3 {
        return None;
    }
    Some([
        arr[0].as_u64()?.min(255) as u8,
        arr[1].as_u64()?.min(255) as u8,
        arr[2].as_u64()?.min(255) as u8,
    ])
}

fn blend_screen(bg: &[u8], fg: &[u8], fg_mix: f32) -> Vec<u8> {
    let mut out = vec![0u8; bg.len().min(fg.len())];
    let k = fg_mix.clamp(0.0, 1.0);
    for i in (0..out.len()).step_by(4) {
        for c in 0..3 {
            let b = f32::from(bg[i + c]) / 255.0;
            let f = f32::from(fg[i + c]) / 255.0;
            let scr = 1.0 - (1.0 - b) * (1.0 - f * k);
            out[i + c] = (scr * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        out[i + 3] = 255;
    }
    out
}
