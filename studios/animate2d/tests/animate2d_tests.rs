//! Comprehensive unit tests and weak-laptop stress tests for CoCut Animate 2D.

use std::f32::consts::TAU;
use std::time::{Duration, Instant};

use cocut_animate2d::{
    Animate2DProject, Bone, BrushStyle, COMMAND_IDS, CelTimeline, FrameTag, IkChain, IkSolverKind,
    JointLimit, LightTableConfig, LipSyncConfig, Rgba8, Skeleton, SkinnedMesh, SpringBoneConfig,
    StateMachine, StrokePoint, Vec2, Viseme, analyze_voiceover_pcm, apply_pose_to_skeleton,
    bind_mesh_to_skeleton, deform_skinned_mesh, execute_command, list_commands,
};
use serde_json::json;

#[test]
fn cel_exposure_holds_and_onion_skin_blend_accuracy() {
    let mut tl = CelTimeline::new(128, 128, 24.0, 24);
    tl.light_table.paper_color = Rgba8::new(16, 18, 22, 255);
    tl.onion_skin.enabled = true;
    tl.onion_skin.prev_frames = 2;
    tl.onion_skin.next_frames = 2;
    tl.onion_skin.base_opacity = 0.65;

    // Frame 0 (held on 2s -> frames 0, 1): stroke at left (x=32, y=64)
    assert!(tl.set_frame_exposure(1, 0, FrameTag::Key, 2).is_ok());
    assert!(
        tl.add_stroke(
            1,
            0,
            vec![StrokePoint::new(26.0, 64.0, 1.0), StrokePoint::new(38.0, 64.0, 1.0)],
            Rgba8::WHITE,
            10.0,
            BrushStyle::Ink,
        )
        .is_ok()
    );

    // Frame 2 (held on 2s -> frames 2, 3): stroke at center (x=64, y=64)
    assert!(tl.set_frame_exposure(1, 2, FrameTag::Breakdown, 2).is_ok());
    assert!(
        tl.add_stroke(
            1,
            2,
            vec![StrokePoint::new(58.0, 64.0, 1.0), StrokePoint::new(70.0, 64.0, 1.0)],
            Rgba8::WHITE,
            10.0,
            BrushStyle::Ink,
        )
        .is_ok()
    );

    // Frame 4 (held on 3s -> frames 4, 5, 6): stroke at right (x=96, y=64)
    assert!(tl.set_frame_exposure(1, 4, FrameTag::Key, 3).is_ok());
    assert!(
        tl.add_stroke(
            1,
            4,
            vec![StrokePoint::new(90.0, 64.0, 1.0), StrokePoint::new(102.0, 64.0, 1.0)],
            Rgba8::WHITE,
            10.0,
            BrushStyle::Ink,
        )
        .is_ok()
    );

    // Verify 2s / 3s exposure resolution.
    assert_eq!(tl.layers[0].exposed_cel_at(1).map(|c| c.frame_index), Some(0));
    assert_eq!(tl.layers[0].exposed_cel_at(3).map(|c| c.frame_index), Some(2));
    assert_eq!(tl.layers[0].exposed_cel_at(6).map(|c| c.frame_index), Some(4));

    // Composite frame 2 with onion-skinning:
    // - x=32 (prev frame 0/1) must be strongly red-dominant
    // - x=64 (current frame 2) must be bright neutral white
    // - x=96 (next frame 4) must be strongly blue-dominant
    let buf = tl.composite_frame_rgba(2, true, false);
    let px_at = |x: usize, y: usize| -> [u8; 4] {
        let i = (y * 128 + x) * 4;
        [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
    };

    let prev_px = px_at(32, 64);
    let curr_px = px_at(64, 64);
    let next_px = px_at(96, 64);

    assert!(prev_px[0] > prev_px[2].saturating_add(50), "prev onion ghost must be red-tinted: {prev_px:?}");
    assert!(curr_px[0] > 210 && curr_px[1] > 210 && curr_px[2] > 210, "current cel must be bright ink: {curr_px:?}");
    assert!(next_px[2] > next_px[0].saturating_add(45), "next onion ghost must be blue-tinted: {next_px:?}");
}

#[test]
fn light_table_rotation_and_pressure_interpolation_round_trip() {
    let lt = LightTableConfig {
        rotation_deg: 37.5,
        flip_x: true,
        flip_y: false,
        paper_color: Rgba8::STUDIO_BG,
    };
    let original = Vec2::new(412.25, 298.75);
    let view = lt.canvas_to_view(original, 1280.0, 720.0);
    let back = lt.view_to_canvas(view, 1280.0, 720.0);
    assert!(original.distance(back) < 1e-3, "light-table round-trip drifted: {original:?} vs {back:?}");
}

#[test]
fn two_bone_analytic_ik_hits_target_and_respects_pole_flip() {
    let mut skel = Skeleton::new();
    skel.add_bone(Bone::new(1, "Upper", None, Vec2::new(100.0, 100.0), 0.0, 80.0));
    skel.add_bone(Bone::new(2, "Lower", Some(1), Vec2::ZERO, 0.2, 60.0));

    let target = Vec2::new(190.0, 145.0);
    let chain_a = IkChain {
        id: 1,
        name: "ArmA".into(),
        bone_ids: vec![1, 2],
        target,
        pole_flip: false,
        solver: IkSolverKind::TwoBoneAnalytic,
        tolerance: 0.1,
        max_iterations: 1,
        weight: 1.0,
    };
    let res_a = skel.solve_two_bone_ik(&chain_a);
    assert!(res_a.is_ok());
    let Ok(r_a) = res_a else { return };
    assert!(r_a.converged && r_a.final_error < 1e-2, "2-bone IK error too large: {}", r_a.final_error);
    let elbow_a = skel.compute_world_transforms()[0].tail;

    let mut chain_b = chain_a;
    chain_b.pole_flip = true;
    let res_b = skel.solve_two_bone_ik(&chain_b);
    assert!(res_b.is_ok());
    let Ok(r_b) = res_b else { return };
    assert!(r_b.converged && r_b.final_error < 1e-2);
    let elbow_b = skel.compute_world_transforms()[0].tail;
    assert!(elbow_a.distance(elbow_b) > 10.0, "pole flip should mirror elbow position");
}

#[test]
fn stress_100_bone_fabrik_convergence_and_budget() {
    let mut skel = Skeleton::new();
    let mut ids = Vec::with_capacity(100);
    for i in 0..100u32 {
        let id = i + 1;
        let parent = if i == 0 { None } else { Some(i) };
        let pos = if i == 0 { Vec2::new(0.0, 0.0) } else { Vec2::ZERO };
        let mut bone = Bone::new(id, format!("Seg_{id}"), parent, pos, 0.0, 10.0);
        bone.limit = Some(JointLimit::new(-65.0, 65.0));
        skel.add_bone(bone);
        ids.push(id);
    }

    let targets = [
        Vec2::new(520.0, 310.0),
        Vec2::new(-380.0, 440.0),
        Vec2::new(610.0, -290.0),
    ];

    let start = Instant::now();
    for target in targets {
        let chain = IkChain {
            id: 1,
            name: "Tentacle100".into(),
            bone_ids: ids.clone(),
            target,
            pole_flip: false,
            solver: IkSolverKind::Fabrik,
            tolerance: 0.5,
            max_iterations: 48,
            weight: 1.0,
        };
        let res = skel.solve_fabrik_ik(&chain);
        assert!(res.is_ok());
        let Ok(solved) = res else { return };
        assert!(
            solved.converged && solved.final_error <= 0.5,
            "100-bone FABRIK failed to converge for {target:?}: err={}, iters={}",
            solved.final_error,
            solved.iterations
        );
        assert!(solved.effector_pos.is_finite());
    }
    let elapsed = start.elapsed();
    assert!(elapsed < Duration::from_secs(2), "100-bone FABRIK exceeded weak-laptop budget: {elapsed:?}");
}

#[test]
fn secondary_spring_physics_follows_and_stays_finite() {
    let mut skel = Skeleton::new();
    skel.add_bone(Bone::new(1, "Head", None, Vec2::new(200.0, 200.0), -1.57, 50.0));
    let mut hair = Bone::new(2, "Hair", Some(1), Vec2::ZERO, 2.2, 60.0);
    hair.spring = Some(SpringBoneConfig::default());
    skel.add_bone(hair);

    // Move head horizontally and step spring simulation for 60 frames.
    let initial_rot = skel.bones[1].local_rotation;
    skel.bones[0].local_pos.x += 90.0;
    for _ in 0..60 {
        skel.step_spring_physics(1.0 / 60.0);
    }
    let final_rot = skel.bones[1].local_rotation;
    assert!(final_rot.is_finite());
    assert!((final_rot - initial_rot).abs() > 1e-3, "spring bone should respond to gravity/motion");
}

#[test]
fn stress_5000_vertex_mesh_skinning_budget_and_weights() {
    let mut project = Animate2DProject::new("SkinStress", 1280, 720, 24.0, 24, true);
    // 70 x 71 grid = 71 * 72 = 5,112 vertices (> 5,000 vertices).
    let mut mesh = SkinnedMesh::from_grid(
        "DenseCutout",
        Vec2::new(480.0, 140.0),
        Vec2::new(320.0, 440.0),
        70,
        71,
        Rgba8::new(120, 160, 220, 255),
    );
    assert!(mesh.rest_vertices.len() >= 5_000);

    let start_bind = Instant::now();
    bind_mesh_to_skeleton(&mut mesh, &project.skeleton, 2.0);
    let bind_elapsed = start_bind.elapsed();

    // Verify all 5,000+ vertices have normalized weights summing to 1.0.
    for sw in &mesh.skin_weights {
        let sum: f32 = sw.influences.iter().map(|inf| inf.weight).sum();
        assert!((sum - 1.0).abs() < 1e-3, "skin weight sum drifted from 1.0: {sum}");
    }

    // Pose skeleton and deform 5,000+ vertices 10 times.
    project.state_machine.fire_trigger("Wave");
    project.state_machine.advance(0.25);
    let pose = project.state_machine.evaluate_pose();
    apply_pose_to_skeleton(&mut project.skeleton, &pose);

    let mut deformed = Vec::new();
    let start_deform = Instant::now();
    for _ in 0..10 {
        deform_skinned_mesh(&mesh, &project.skeleton, &mut deformed);
    }
    let deform_elapsed = start_deform.elapsed();

    assert_eq!(deformed.len(), mesh.rest_vertices.len());
    assert!(deformed.iter().all(|p| p.is_finite()));
    let moved = deformed
        .iter()
        .zip(mesh.rest_vertices.iter())
        .any(|(d, r)| d.distance(r.pos) > 1.0);
    assert!(moved, "posed skeleton should deform bound mesh vertices");
    assert!(bind_elapsed < Duration::from_secs(2), "5000-vertex bind too slow: {bind_elapsed:?}");
    assert!(deform_elapsed < Duration::from_secs(2), "10x 5000-vertex deform too slow: {deform_elapsed:?}");
}

#[test]
fn stress_30s_voiceover_lip_sync_classification() {
    let sr = 48_000u32;
    let total_sec = 30usize;
    let total_mono = (sr as usize) * total_sec;
    // Stereo interleaved buffer (30s * 48kHz * 2ch = 2.88M samples).
    let mut stereo = vec![0.0f32; total_mono * 2];
    let sr_f = sr as f32;

    // 6 distinct 5-second acoustic segments covering Silence, A, I, O, U, and FV fricative.
    let seg_len = total_mono / 6;
    let mut lfsr = 0x1234_5678u32;
    for i in 0..total_mono {
        let t = (i as f32) / sr_f;
        let seg = i / seg_len;
        let s = match seg {
            0 => 0.0, // Rest
            1 => 0.36 * (TAU * 820.0 * t).sin() + 0.24 * (TAU * 1240.0 * t).sin(), // A
            2 => 0.36 * (TAU * 310.0 * t).sin() + 0.28 * (TAU * 2550.0 * t).sin(), // I
            3 => 0.36 * (TAU * 520.0 * t).sin() + 0.24 * (TAU * 880.0 * t).sin(),  // O
            4 => 0.34 * (TAU * 300.0 * t).sin() + 0.20 * (TAU * 700.0 * t).sin(),  // U
            _ => {
                // High-frequency fricative burst (> 4 kHz) via deterministic LCG difference noise.
                lfsr = lfsr.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let n = (((lfsr >> 16) as f32) / 32768.0) - 1.0;
                0.28 * n * (TAU * 4800.0 * t).sin()
            }
        };
        stereo[i * 2] = s;
        stereo[i * 2 + 1] = s;
    }

    let cfg = LipSyncConfig {
        sample_rate: sr,
        channels: 2,
        fps: 24.0,
        silence_threshold_db: -42.0,
        coarticulation_frames: 1,
        min_hold_frames: 2,
    };

    let start = Instant::now();
    let track = analyze_voiceover_pcm(&stereo, &cfg);
    let elapsed = start.elapsed();

    assert_eq!(track.total_frames, 720);
    assert!(!track.keyframes.is_empty());
    // Sample midpoints of each 5-second (120-frame) segment.
    assert_eq!(track.viseme_at(60), Viseme::Rest);
    assert_eq!(track.viseme_at(180), Viseme::A);
    assert_eq!(track.viseme_at(300), Viseme::I);
    assert_eq!(track.viseme_at(420), Viseme::O);
    assert_eq!(track.viseme_at(540), Viseme::U);
    assert_eq!(track.viseme_at(660), Viseme::Fv);

    // Editable manual keyframe override.
    let mut editable = track;
    editable.set_manual_keyframe(180, Viseme::Mbp);
    assert_eq!(editable.viseme_at(180), Viseme::Mbp);

    assert!(elapsed < Duration::from_secs(3), "30s stereo lip-sync took too long: {elapsed:?}");
}

#[test]
fn state_machine_cross_fade_and_all_commands_round_trip() {
    let mut sm = StateMachine::starter_character();
    assert_eq!(sm.active_state, "Idle");
    assert!(sm.fire_trigger("Wave"));
    assert_eq!(sm.active_state, "Wave");
    sm.advance(0.10);
    let mid_progress = sm.blend_progress();
    assert!(mid_progress > 0.1 && mid_progress < 0.99, "expected active cross-fade, got {mid_progress}");
    sm.advance(0.50);
    assert!((sm.blend_progress() - 1.0).abs() < 1e-4);

    // Verify all 9 JSON commands execute cleanly.
    let listed = list_commands();
    let arr_len = listed.get("commands").and_then(serde_json::Value::as_array).map_or(0, Vec::len);
    assert_eq!(arr_len, COMMAND_IDS.len());

    let mut project = Animate2DProject::default();
    assert!(execute_command(&mut project, "anim2d.newProject", json!({"name": "Hero", "width": 320, "height": 240, "fps": 24.0})).is_ok());
    assert!(execute_command(&mut project, "anim2d.addCelStroke", json!({"frame": 0, "tag": "key", "hold": 2, "points": [{"x": 40.0, "y": 40.0, "pressure": 0.9}, {"x": 120.0, "y": 90.0, "pressure": 0.6}]})).is_ok());
    assert!(execute_command(&mut project, "anim2d.setOnionSkin", json!({"enabled": true, "prevFrames": 2, "nextFrames": 2, "lightTableRotationDeg": 15.0})).is_ok());
    assert!(execute_command(&mut project, "anim2d.createSkeleton", json!({"preset": "humanoid"})).is_ok());
    assert!(execute_command(&mut project, "anim2d.solveIk", json!({"chainId": 1, "target": [120.0, 110.0], "dtSec": 0.016})).is_ok());
    assert!(execute_command(&mut project, "anim2d.bindMesh", json!({"name": "Cape", "origin": [100.0, 60.0], "size": [120.0, 120.0], "cols": 6, "rows": 6})).is_ok());
    let tone: Vec<f32> = (0..4096).map(|i| 0.35 * (TAU * 800.0 * (i as f32) / 48_000.0).sin() + 0.25 * (TAU * 1250.0 * (i as f32) / 48_000.0).sin()).collect();
    assert!(execute_command(&mut project, "anim2d.autoLipSync", json!({"samples": tone, "sampleRate": 48_000, "channels": 1, "fps": 24.0})).is_ok());
    assert!(execute_command(&mut project, "anim2d.setStateTrigger", json!({"trigger": "Talk", "dtSec": 0.1})).is_ok());
    let rendered = execute_command(&mut project, "anim2d.renderFrameRgba", json!({"frame": 0, "includeOnionSkin": true, "maxWidth": 320, "maxHeight": 240}));
    assert!(rendered.is_ok());
    if let Ok(val) = rendered {
        assert_eq!(val.get("width").and_then(serde_json::Value::as_u64), Some(320));
        assert_eq!(val.get("height").and_then(serde_json::Value::as_u64), Some(240));
    }
}
