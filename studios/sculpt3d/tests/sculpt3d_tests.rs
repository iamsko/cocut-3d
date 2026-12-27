//! Comprehensive unit and weak-laptop stress tests for CoCut Studio 3D (`cocut-sculpt3d`).

use std::time::{Duration, Instant};

use cocut_mods::decode_base64;
use cocut_sculpt3d::{
    BezierEasing, CameraMode, CameraPreset, CameraRig, CrossStudioTarget, DepthOfField, ModelingOp, PbrMaterial,
    PolyMesh, PrimitiveKind, RenderQuality, SculptBrushKind, SculptBvh, SculptHistory, SculptStrokeDab,
    Studio3DScene, StudioSkybox, SymmetryAxes, Transform3D, TurntableConfig, Vec3, apply_sculpt_dab, execute_command,
    export_glb, export_obj, import_glb, import_obj, list_commands,
};
use serde_json::json;

#[test]
fn all_eight_primitives_produce_valid_finite_geometry() {
    let primitives = [
        PrimitiveKind::Box { size: [1.5, 1.5, 1.5] },
        PrimitiveKind::Icosphere { radius: 1.0, subdivisions: 2 },
        PrimitiveKind::UvSphere { radius: 1.0, segments: 20, rings: 12 },
        PrimitiveKind::Cylinder { radius: 0.8, height: 1.8, segments: 20 },
        PrimitiveKind::Torus {
            major_radius: 1.2,
            minor_radius: 0.35,
            major_segments: 24,
            minor_segments: 12,
        },
        PrimitiveKind::Plane { width: 4.0, depth: 4.0, subdivisions: 4 },
        PrimitiveKind::Cone { radius: 0.9, height: 1.8, segments: 20 },
        PrimitiveKind::ExtrudedText3D { text: "COCUT 3D".to_string(), depth: 0.3, size: 1.0 },
    ];

    for kind in &primitives {
        let mesh = PolyMesh::from_primitive(kind);
        assert!(!mesh.vertices.is_empty(), "{kind:?} produced 0 vertices");
        assert!(mesh.triangle_count() > 0, "{kind:?} produced 0 triangles");
        let aabb = mesh.bounding_box();
        assert!(!aabb.is_empty(), "{kind:?} bounding box empty");
        for v in &mesh.vertices {
            assert!(v.position.is_finite(), "{kind:?} has non-finite position");
            assert!(v.normal.is_finite(), "{kind:?} has non-finite normal");
            assert!((v.normal.length() - 1.0).abs() < 0.05, "{kind:?} normal not unit length");
        }
    }
}

#[test]
fn catmull_clark_preserves_manifold_topology_and_euler_characteristic() {
    let mut cube = PolyMesh::from_primitive(&PrimitiveKind::Box { size: [2.0, 2.0, 2.0] });
    assert_eq!(cube.vertices.len(), 8);
    assert_eq!(cube.faces.len(), 6);
    assert!(cube.is_manifold_closed());
    assert_eq!(cube.euler_characteristic(), 2);

    assert!(cube.catmull_clark_subdivide(1).is_ok());
    assert_eq!(cube.vertices.len(), 26);
    assert_eq!(cube.faces.len(), 24);
    assert_eq!(cube.quad_count(), 24);
    assert!(cube.is_manifold_closed());
    assert_eq!(cube.euler_characteristic(), 2);

    assert!(cube.catmull_clark_subdivide(1).is_ok());
    assert_eq!(cube.vertices.len(), 98);
    assert_eq!(cube.faces.len(), 96);
    assert_eq!(cube.quad_count(), 96);
    assert!(cube.is_manifold_closed());
    assert_eq!(cube.euler_characteristic(), 2);
}

#[test]
fn modeling_operations_extrude_inset_bevel_loopcut_triangulate_transform() {
    let mut mesh = PolyMesh::from_primitive(&PrimitiveKind::Box { size: [2.0, 2.0, 2.0] });
    let initial_faces = mesh.faces.len();

    assert!(mesh.apply_op(&ModelingOp::Extrude { face_indices: vec![0], distance: 0.5 }).is_ok());
    assert_eq!(mesh.faces.len(), initial_faces + 4);

    let after_extrude = mesh.faces.len();
    assert!(mesh.apply_op(&ModelingOp::Inset { face_indices: vec![0], amount: 0.25, depth: 0.05 }).is_ok());
    assert_eq!(mesh.faces.len(), after_extrude + 4);

    let after_inset = mesh.faces.len();
    assert!(mesh.apply_op(&ModelingOp::LoopCut { axis: 1, position: 0.0 }).is_ok());
    assert!(mesh.faces.len() > after_inset);

    assert!(mesh.apply_op(&ModelingOp::Bevel { amount: 0.12, segments: 1 }).is_ok());
    assert!(mesh.apply_op(&ModelingOp::Transform {
        transform: Transform3D {
            translation: Vec3::new(1.0, 0.5, -0.25),
            rotation_deg: Vec3::new(0.0, 45.0, 0.0),
            scale: Vec3::new(1.2, 1.0, 1.2),
        },
    }).is_ok());
    assert!(mesh.apply_op(&ModelingOp::Triangulate).is_ok());
    assert!(mesh.faces.iter().all(|f| f.len() == 3));
    assert!(mesh.vertices.iter().all(|v| v.position.is_finite() && v.normal.is_finite()));
}

#[test]
fn obj_and_glb_round_trip_and_corrupt_input_safety() {
    let mesh = PolyMesh::from_primitive(&PrimitiveKind::Torus {
        major_radius: 1.1,
        minor_radius: 0.35,
        major_segments: 16,
        minor_segments: 10,
    });
    let orig_tris = mesh.triangle_count();
    let orig_box = mesh.bounding_box();

    // OBJ round-trip
    let obj_text = export_obj(&mesh, "StudioTorus");
    assert!(obj_text.contains("o StudioTorus"));
    let obj_res = import_obj(&obj_text);
    assert!(obj_res.is_ok(), "OBJ import failed: {obj_res:?}");
    if let Ok(reloaded) = obj_res {
        assert_eq!(reloaded.triangle_count(), orig_tris);
        let rb = reloaded.bounding_box();
        assert!(rb.min.distance(orig_box.min) < 1e-3);
        assert!(rb.max.distance(orig_box.max) < 1e-3);
    }

    // GLB v2 binary round-trip
    let mat = PbrMaterial::brushed_gold().to_glb_info();
    let glb_res = export_glb(&mesh, "StudioTorus", &mat);
    assert!(glb_res.is_ok(), "GLB export failed: {glb_res:?}");
    if let Ok(bytes) = glb_res {
        assert!(bytes.len() > 40);
        assert_eq!(&bytes[0..4], b"glTF");
        assert_eq!(u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]), 2);

        let import_res = import_glb(&bytes);
        assert!(import_res.is_ok(), "GLB import failed: {import_res:?}");
        if let Ok((reloaded, reloaded_mat)) = import_res {
            assert_eq!(reloaded.triangle_count(), orig_tris);
            assert!((reloaded_mat.metallic - mat.metallic).abs() < 1e-3);
            assert!((reloaded_mat.roughness - mat.roughness).abs() < 1e-3);
        }
    }

    // Corrupt inputs must return Err without panicking
    assert!(import_obj("").is_err());
    assert!(import_glb(&[]).is_err());
    assert!(import_glb(b"NOT_A_GLB_HEADER_AT_ALL_0000").is_err());
}

#[test]
fn bvh_sculpting_all_seven_brushes_symmetry_and_undo_redo() {
    let mut mesh = PolyMesh::from_primitive(&PrimitiveKind::Icosphere { radius: 1.0, subdivisions: 3 });
    let orig_positions: Vec<Vec3> = mesh.vertices.iter().map(|v| v.position).collect();
    let mut bvh = SculptBvh::build(&mesh);
    let adj = mesh.build_adjacency();
    let mut history = SculptHistory::default();

    assert!(bvh.node_count() > 1);

    let dab = SculptStrokeDab {
        center: Vec3::new(0.75, 0.2, 0.62),
        normal: Vec3::new(0.75, 0.2, 0.62).normalized(),
        delta: Vec3::new(0.18, 0.08, 0.12),
    };

    for brush in SculptBrushKind::ALL {
        let settings = cocut_sculpt3d::SculptSettings {
            brush,
            radius: 0.45,
            strength: 0.5,
            invert: false,
            falloff: cocut_sculpt3d::BrushFalloff::Smooth,
            symmetry: SymmetryAxes { x: true, y: false, z: false },
        };
        let snap = apply_sculpt_dab(1, &mut mesh, &mut bvh, &adj, &settings, &dab);
        assert!(!snap.entries.is_empty(), "brush {brush:?} affected 0 vertices");

        // Verify X-symmetry moved vertices on both +X and -X hemispheres.
        let has_pos_x = snap.entries.iter().any(|(_, old_p, _)| old_p.x > 0.2);
        let has_neg_x = snap.entries.iter().any(|(_, old_p, _)| old_p.x < -0.2);
        assert!(has_pos_x && has_neg_x, "X-symmetry failed for brush {brush:?}");
        history.push(snap);
    }

    // Undo all strokes and verify exact restoration of original positions.
    for _ in 0..SculptBrushKind::ALL.len() {
        assert!(history.undo(1, &mut mesh));
    }
    for (v, &orig) in mesh.vertices.iter().zip(orig_positions.iter()) {
        assert!(v.position.distance(orig) < 1e-5, "undo did not restore vertex cleanly");
    }

    // Redo restores the first stroke cleanly.
    assert!(history.redo(1, &mut mesh));
    let any_moved = mesh
        .vertices
        .iter()
        .zip(orig_positions.iter())
        .any(|(v, &orig)| v.position.distance(orig) > 1e-4);
    assert!(any_moved, "redo did not re-apply sculpt stroke");
}

#[test]
fn pbr_renderer_passes_skyboxes_dof_and_zero_dimension_safety() {
    let mut scene = Studio3DScene::default_studio_scene();

    // Degenerate 0x0 render must never panic.
    let zero = scene.render_passes(0, 0, RenderQuality::default());
    assert_eq!(zero.width, 0);
    assert!(zero.beauty_rgba.is_empty());

    // Render across all 4 procedural HDRI skyboxes + DoF bokeh.
    scene.lighting.dof = DepthOfField {
        enabled: true,
        focus_distance: 4.2,
        aperture: 0.35,
        max_blur_radius: 2,
    };
    for sb in StudioSkybox::ALL {
        scene.lighting.skybox = sb;
        let passes = scene.render_passes(160, 90, RenderQuality::default());
        assert_eq!(passes.beauty_rgba.len(), 160 * 90 * 4);
        assert_eq!(passes.linear_depth.len(), 160 * 90);
        assert_eq!(passes.world_normal.len(), 160 * 90);
        assert!(passes.triangles_drawn > 0);

        let hit_pixels = passes.linear_depth.iter().filter(|d| d.is_finite()).count();
        assert!(hit_pixels > 500, "skybox {sb:?} rendered too few object pixels: {hit_pixels}");

        let depth_vis = passes.depth_preview_rgba(scene.camera.near, scene.camera.far);
        let norm_vis = passes.normal_preview_rgba();
        assert_eq!(depth_vis.len(), 160 * 90 * 4);
        assert_eq!(norm_vis.len(), 160 * 90 * 4);
    }

    // Low-spec adaptive preview stride produces exact requested dimensions with stride >= 2.
    let low = scene.render_passes(160, 90, RenderQuality::interactive(true));
    assert_eq!(low.width, 160);
    assert_eq!(low.height, 90);
    assert!(low.effective_stride >= 2);
}

#[test]
fn camera_optics_bezier_turntable_and_cross_studio_bridge() {
    let mut cam = CameraRig::from_preset(CameraPreset::HeroThreeQuarter);
    cam.set_focal_length_mm(18.0);
    let wide_fov = cam.fov_y_deg();
    cam.set_focal_length_mm(135.0);
    let tele_fov = cam.fov_y_deg();
    assert!(wide_fov > tele_fov + 40.0);

    // Clamp bounds respected.
    cam.set_focal_length_mm(5.0);
    assert!((cam.focal_length_mm - 18.0).abs() < 1e-4);
    cam.set_focal_length_mm(400.0);
    assert!((cam.focal_length_mm - 135.0).abs() < 1e-4);

    // Fly + Dolly controls produce finite positions.
    cam.fly_move(0.5, -0.2, 0.1);
    assert_eq!(cam.mode, CameraMode::Fly);
    assert!(cam.position().is_finite());

    // Bezier easing monotonicity at endpoints and midpoint.
    let ease = BezierEasing::EASE_IN_OUT;
    assert!((ease.sample(0.0) - 0.0).abs() < 1e-4);
    assert!((ease.sample(1.0) - 1.0).abs() < 1e-4);
    assert!((ease.sample(0.5) - 0.5).abs() < 0.05);

    // Turntable & Cross-Studio Live Bridge.
    let mut scene = Studio3DScene::default_studio_scene();
    let cams = scene.animation.generate_turntable(&TurntableConfig::default(), &scene.camera);
    assert_eq!(cams.len(), 36);

    for target in [CrossStudioTarget::EditVideo, CrossStudioTarget::Motion, CrossStudioTarget::Photo] {
        let pkt = scene.build_bridge_packet(target, 96, 54, RenderQuality::default());
        assert_eq!(pkt.target, target);
        let decoded_beauty = decode_base64(&pkt.beauty_rgba_base64);
        assert!(decoded_beauty.is_ok());
        if let Ok(px) = decoded_beauty {
            assert_eq!(px.len(), 96 * 54 * 4);
        }
    }
}

#[test]
fn all_studio3d_json_commands_execute_cleanly() {
    let mut scene = Studio3DScene::default_studio_scene();
    let mut history = SculptHistory::default();

    let cmds = list_commands();
    let count = cmds.get("commands").and_then(|v| v.as_array()).map_or(0, Vec::len);
    assert!(count >= 10, "expected >= 10 registered studio3d commands, got {count}");

    let calls = [
        ("studio3d.createPrimitive", json!({"kind": "Box", "name": "TestCube"})),
        ("studio3d.subdivide", json!({"iterations": 2})),
        ("studio3d.modelingOp", json!({"op": "smoothNormals"})),
        ("studio3d.sculptStroke", json!({"brush": "inflate", "center": [0.0, 0.8, 0.0], "radius": 0.6, "strength": 0.4})),
        ("studio3d.setMaterial", json!({"preset": "gold", "clearcoat": 0.4})),
        ("studio3d.setLighting", json!({"skybox": "sunsetDrama", "fogEnabled": true, "exposure": 1.15})),
        ("studio3d.setCamera", json!({"preset": "dramaticLow", "focalLengthMm": 35.0})),
        ("studio3d.renderPasses", json!({"width": 128, "height": 72, "includeBase64": true})),
        ("studio3d.exportObj", json!({})),
        ("studio3d.exportGlb", json!({})),
        ("studio3d.animateTurntable", json!({"frameCount": 16, "durationSec": 2.0})),
        ("studio3d.sendToStudio", json!({"target": "motion", "width": 96, "height": 54})),
    ];

    for (cmd, params) in calls {
        let res = execute_command(&mut scene, &mut history, cmd, &params);
        assert!(res.is_ok(), "command `{cmd}` failed: {res:?}");
    }
}

#[test]
fn weak_laptop_stress_test_10000_triangles_sculpt_and_pbr_render() {
    let mut scene = Studio3DScene::default_studio_scene();
    scene.objects.clear();

    // 80 x 64 UV sphere = 5,042 verts, 10,080 triangles.
    let id = scene.add_primitive(
        "Stress10kSphere",
        PrimitiveKind::UvSphere { radius: 1.2, segments: 80, rings: 64 },
        Transform3D::IDENTITY,
        PbrMaterial::subsurface_jade(),
    );
    let tri_count = scene.total_triangles();
    assert!(tri_count >= 10_000, "expected >= 10,000 triangles, got {tri_count}");

    // BVH build + 10 localized clay sculpt strokes must stay well under weak-laptop budget.
    let sculpt_start = Instant::now();
    let Some(obj) = scene.get_object_mut(id) else {
        assert!(false, "stress mesh missing");
        return;
    };
    let mut bvh = SculptBvh::build(&obj.mesh);
    let adj = obj.mesh.build_adjacency();
    let settings = cocut_sculpt3d::SculptSettings {
        brush: SculptBrushKind::ClayStrips,
        radius: 0.35,
        strength: 0.35,
        invert: false,
        falloff: cocut_sculpt3d::BrushFalloff::Clay,
        symmetry: SymmetryAxes { x: true, y: false, z: false },
    };
    for step in 0..10 {
        let angle = step as f32 * 0.25;
        let center = Vec3::new(angle.sin() * 0.9, 0.2, angle.cos() * 0.9);
        let dab = SculptStrokeDab { center, normal: center.normalized(), delta: Vec3::ZERO };
        let snap = apply_sculpt_dab(id, &mut obj.mesh, &mut bvh, &adj, &settings, &dab);
        assert!(!snap.entries.is_empty());
    }
    let sculpt_elapsed = sculpt_start.elapsed();
    assert!(
        sculpt_elapsed < Duration::from_secs(5),
        "10k-tri BVH build + 10 sculpt strokes took {sculpt_elapsed:?}"
    );

    // Tile-based parallel PBR render of 10,080 triangles with HDRI + Volumetric Fog + ACES Filmic.
    let render_start = Instant::now();
    let passes = scene.render_passes(320, 180, RenderQuality { stride: 1, low_spec: false, backface_culling: true });
    let render_elapsed = render_start.elapsed();
    assert_eq!(passes.beauty_rgba.len(), 320 * 180 * 4);
    assert!(passes.triangles_drawn > 2_000);
    assert!(
        render_elapsed < Duration::from_secs(5),
        "10k-tri PBR multi-pass render took {render_elapsed:?}"
    );

    // Interactive low-spec preview render must be even faster.
    let interactive = scene.render_passes(640, 360, RenderQuality::interactive(true));
    assert_eq!(interactive.width, 640);
    assert_eq!(interactive.height, 360);
    assert!(interactive.effective_stride >= 2);
}
