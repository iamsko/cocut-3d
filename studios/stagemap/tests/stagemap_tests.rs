use cocut_stagemap::calibration::{
    apply_keystone_warp, project_point, render_test_pattern, solve_homography_4pt,
};
use cocut_stagemap::commands::{
    StageMapMode, StageMapSession, execute_studio_command, list_studio_commands,
    render_preview_rgba,
};
use cocut_stagemap::illusions::{SurfacePolygon, render_object_surface_map};
use cocut_stagemap::portal_interactive::{
    FakeWindowScene, FakeWindowState, PARTICLE_COUNT, ShadowParticleWall,
    compute_lighting_from_time,
};
use serde_json::json;

#[test]
fn homography_solves_perspective_quad_accurately_and_rejects_collinear() {
    let src = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let dst = [[0.10, 0.08], [0.92, 0.14], [0.84, 0.94], [0.06, 0.88]];
    let h = solve_homography_4pt(src, dst).expect("valid quad");
    for (s, d) in src.iter().zip(dst.iter()) {
        let p = project_point(h, *s).expect("projected");
        assert!((p[0] - d[0]).abs() < 1e-4, "x mismatch: {p:?} vs {d:?}");
        assert!((p[1] - d[1]).abs() < 1e-4, "y mismatch: {p:?} vs {d:?}");
    }

    let collinear = [[0.0, 0.0], [0.5, 0.0], [1.0, 0.0], [0.0, 1.0]];
    assert!(solve_homography_4pt(src, collinear).is_none());
    assert!(solve_homography_4pt(collinear, dst).is_none());

    let pattern = render_test_pattern(64, 36);
    let warped = apply_keystone_warp(&pattern, 64, 36, h);
    assert_eq!(warped.len(), pattern.len());
    assert_ne!(warped, pattern);
}

#[test]
fn surface_polygon_mask_has_strict_zero_bleed_outside() {
    let poly = SurfacePolygon {
        name: "Box".into(),
        vertices: vec![[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]],
        fill_rgb: [40, 120, 220],
        outline_rgb: [255, 255, 255],
        glow_strength: 0.8,
    };
    let rgba = render_object_surface_map(64, 64, &[poly]);
    // Outside pixel (4, 4) must remain strictly [0, 0, 0, 255].
    let out_idx = (4 * 64 + 4) * 4;
    assert_eq!(&rgba[out_idx..out_idx + 4], &[0, 0, 0, 255]);
    // Inside center pixel (32, 32) must be lit.
    let in_idx = (32 * 64 + 32) * 4;
    assert!(rgba[in_idx + 2] > 100);
}

#[test]
fn shadow_particle_wall_drives_2000_particles_on_silhouette_diff() {
    let mut wall = ShadowParticleWall::default();
    assert_eq!(wall.particles.len(), PARTICLE_COUNT);
    assert_eq!(PARTICLE_COUNT, 2000);

    let cells = (wall.grid_w * wall.grid_h) as usize;
    let base = vec![10u8; cells];
    let _ = wall.step_with_silhouette(&base, 1.0 / 60.0);

    let mut hand = base;
    for y in 6..12 {
        for x in 12..20 {
            hand[y * (wall.grid_w as usize) + x] = 240;
        }
    }
    let hits = wall.step_with_silhouette(&hand, 1.0 / 60.0);
    assert!(hits > 20, "expected silhouette collisions, got {hits}");
    let displaced = wall
        .particles
        .iter()
        .filter(|p| (p.x - p.home_x).abs() > 1e-4 || (p.y - p.home_y).abs() > 1e-4)
        .count();
    assert!(displaced > 10);
}

#[test]
fn fake_window_clock_lighting_transitions_across_day_cycle() {
    let dawn = compute_lighting_from_time(6.0);
    let day = compute_lighting_from_time(12.5);
    let dusk = compute_lighting_from_time(18.5);
    let night = compute_lighting_from_time(23.0);
    assert_eq!(dawn.phase_name, "dawn");
    assert_eq!(day.phase_name, "day");
    assert_eq!(dusk.phase_name, "dusk");
    assert_eq!(night.phase_name, "night");
    assert!(day.sun_elevation > night.sun_elevation);

    let mut win = FakeWindowState {
        scene: FakeWindowScene::AlpineSunrise,
        ..FakeWindowState::default()
    };
    let synced = win.sync_local_clock(-300, Some(12.0));
    assert_eq!(synced.phase_name, "day");
    assert!(!win.last_iso_time.is_empty());
}

#[test]
fn all_15_commands_and_trim_caches_succeed() {
    let list = list_studio_commands();
    let cmds = list.get("commands").and_then(|v| v.as_array()).expect("commands array");
    assert_eq!(cmds.len(), 15);

    let mut session = StageMapSession::default();
    assert_eq!(StageMapMode::ALL.len(), 6);

    let calls = [
        ("stagemap.setMode", json!({ "mode": "corner_illusion_3d" })),
        (
            "stagemap.calibrate.setKeystoneCorners",
            json!({ "corners": [[0.05, 0.05], [0.95, 0.08], [0.92, 0.96], [0.04, 0.92]], "enable": true }),
        ),
        (
            "stagemap.calibrate.solveHomography",
            json!({
                "src": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
                "dst": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
            }),
        ),
        ("stagemap.calibrate.testPattern", json!({ "enabled": true })),
        ("stagemap.illusion.configureCornerRoom", json!({ "depth": 1.8, "pop_out_amount": 0.6 })),
        (
            "stagemap.illusion.addSurfacePolygon",
            json!({ "name": "Wall", "vertices": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9]] }),
        ),
        ("stagemap.illusion.stepAudioCeiling", json!({ "bands": [0.8, 0.6, 0.9], "beat_pulse": 0.95 })),
        ("stagemap.illusion.setFilmingBackdrop", json!({ "enabled": true, "bokeh_count": 10 })),
        ("stagemap.portal.updateHeadPose", json!({ "x": 0.35, "y": -0.15, "z": 1.2 })),
        ("stagemap.portal.stepShadowParticles", json!({ "dt_s": 0.016 })),
        (
            "stagemap.window.syncLocalClock",
            json!({ "scene": "tokyo_neon_rain", "utc_offset_minutes": 540, "override_hour": 22.0 }),
        ),
        (
            "stagemap.output.setConnection",
            json!({ "mode": "wifi_screen_cast", "label": "Living Room Cast", "brightness": 1.1 }),
        ),
        ("stagemap.renderFrame", json!({ "width": 80, "height": 45 })),
        (
            "stagemap.companion.startSpec",
            json!({ "host": "192.168.1.25", "port": 18775, "fps": 30, "fullscreen": true }),
        ),
        (
            "stagemap.companion.renderHtml",
            json!({ "title": "Studio Projector" }),
        ),
    ];

    for (cmd, params) in calls {
        let res = execute_studio_command(&mut session, cmd, params);
        assert!(res.is_ok(), "command `{cmd}` failed: {res:?}");
    }

    let (w, h, rgba) = render_preview_rgba(&session, 64, 36);
    assert_eq!((w, h), (64, 36));
    assert_eq!(rgba.len(), 64 * 36 * 4);

    assert!(!session.cached_frame.is_empty());
    session.trim_caches();
    assert!(session.cached_frame.is_empty());
    assert!(session.particle_wall.particles.is_empty());
}
