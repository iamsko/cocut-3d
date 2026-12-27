//! CoCut NodeLab — Procedural Visual Node Graph, Texture, PBR Material & Live WGSL Shader Workshop.

#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)
)]

pub mod commands;
pub mod graph;
pub mod nodes;
pub mod presets;
pub mod types;
pub mod ui;
pub mod wgsl_export;

pub use commands::{NodeLabSession, execute_command, list_commands_json};
pub use graph::{
    AdaptiveResolution, BackdropFrame, BackdropId, Connection, EvalOutput, EvalStats, GraphError, GraphEvaluator, NodeCategory,
    NodeData, NodeGraph, NodeId, NodeKind, NodeSpec, ParamSpec, SocketDesc,
};
pub use presets::{PRESET_CATALOG, PresetMeta, build_preset};
pub use types::{
    AudioFftBands, ColorStop, EvalContext, ImageBuffer, MAX_EVAL_SIDE, MaskBuffer, ParamValue, PbrMaterialMaps, PreviewQuality,
    SocketType, SocketValue,
};
pub use ui::{NodeLabUiState, PreviewTab, render_pbr_preview_rgba};
pub use wgsl_export::{
    PublishedModReport, WgslExposedParam, WgslModBundle, publish_to_custom_fx_dir, sanitize_mod_slug, transpile_graph_to_wgsl,
};

#[cfg(test)]
mod tests {
    use cocut_mods::{CustomFxKind, ModRegistry};
    use serde_json::json;
    use tempfile::TempDir;

    use super::{
        EvalContext, GraphError, GraphEvaluator, NodeGraph, NodeKind, NodeLabSession, PRESET_CATALOG, ParamValue, PreviewQuality,
        SocketType, SocketValue, build_preset, execute_command, list_commands_json, publish_to_custom_fx_dir,
        render_pbr_preview_rgba, transpile_graph_to_wgsl,
    };

    #[test]
    fn all_39_node_kinds_evaluate_cleanly_without_nan_or_inf() {
        assert!(NodeKind::ALL.len() >= 38);
        let ctx = EvalContext::with_size(32, 32);

        for kind in NodeKind::ALL {
            let mut g = NodeGraph::new("smoke");
            let gen_a = g.add_node(NodeKind::FbmNoise, [0.0, 0.0]);
            let gen_b = g.add_node(NodeKind::SdfCircle, [0.0, 120.0]);
            let target = g.add_node(kind, [240.0, 60.0]);
            let spec = kind.spec();

            for (slot, sock) in spec.inputs.iter().enumerate() {
                let src = if sock.kind == SocketType::Sdf { gen_b } else { gen_a };
                let src_sock = if sock.kind == SocketType::Sdf { 0 } else { 0 };
                if SocketType::can_coerce(g.nodes[&src].kind.spec().outputs[src_sock].kind, sock.kind) {
                    g.connect(src, src_sock, target, slot).unwrap();
                }
            }

            let out_node = if matches!(kind, NodeKind::ImageOutput | NodeKind::PbrMaterialOutput | NodeKind::WgslShaderOutput) {
                target
            } else {
                let o = g.add_node(NodeKind::ImageOutput, [480.0, 60.0]);
                let _ = g.connect(target, 0, o, 0);
                o
            };
            assert!(g.nodes.contains_key(&out_node));

            let mut eval = GraphEvaluator::new();
            let result = eval.evaluate(&g, ctx).unwrap();
            assert_eq!(result.image.width, 32);
            assert_eq!(result.image.height, 32);
            for p in &result.image.pixels {
                assert!(p.iter().all(|c| c.is_finite()), "non-finite pixel from node {:?}", kind);
            }
        }
    }

    #[test]
    fn cycle_detection_rejects_self_direct_and_indirect_cycles() {
        let mut g = NodeGraph::new("cycles");
        let a = g.add_node(NodeKind::Levels, [0.0, 0.0]);
        let b = g.add_node(NodeKind::HsvAdjust, [200.0, 0.0]);
        let c = g.add_node(NodeKind::Pixelate, [400.0, 0.0]);
        let d = g.add_node(NodeKind::ChromaticSplit, [600.0, 0.0]);

        // Self-loop rejected
        assert!(matches!(g.connect(a, 0, a, 0), Err(GraphError::CycleDetected)));

        // Chain a -> b -> c -> d
        g.connect(a, 0, b, 0).unwrap();
        g.connect(b, 0, c, 0).unwrap();
        g.connect(c, 0, d, 0).unwrap();

        // Direct 2-node cycle b -> a rejected
        assert!(matches!(g.connect(b, 0, a, 0), Err(GraphError::CycleDetected)));
        // 4-node indirect cycle d -> a rejected
        assert!(matches!(g.connect(d, 0, a, 0), Err(GraphError::CycleDetected)));
        assert_eq!(g.topological_order().unwrap().len(), 4);
    }

    #[test]
    fn socket_type_coercion_handles_scalar_sdf_mask_color_image_and_audio() {
        assert!(SocketType::can_coerce(SocketType::Scalar, SocketType::Color));
        assert!(SocketType::can_coerce(SocketType::Sdf, SocketType::Mask));
        assert!(SocketType::can_coerce(SocketType::AudioFft, SocketType::Scalar));
        assert!(SocketType::can_coerce(SocketType::Mask, SocketType::Image));

        let s = SocketValue::Scalar(0.5);
        let col = s.coerce_to(SocketType::Color, 16, 16).as_color();
        assert!((col[0] - 0.5).abs() < 1e-4 && (col[3] - 1.0).abs() < 1e-4);

        let img = s.coerce_to(SocketType::Image, 16, 16).as_image(16, 16);
        assert_eq!(img.width, 16);
        assert_eq!(img.pixels.len(), 256);

        assert_eq!(PreviewQuality::AutoAdaptive.resolve_side(true, true), 128);
        assert_eq!(PreviewQuality::AutoAdaptive.resolve_side(true, false), 256);
        assert_eq!(PreviewQuality::AutoAdaptive.resolve_side(false, true), 512);
        assert_eq!(PreviewQuality::AutoAdaptive.resolve_side(false, false), 1024);
    }

    #[test]
    fn stress_50_node_dag_evaluation_and_dirty_cache_speedup() {
        let mut g = NodeGraph::new("50-node stress");
        // Build 48 upstream procedural nodes feeding 2 downstream nodes (50 total).
        let base = g.add_node(NodeKind::FbmNoise, [0.0, 0.0]);
        let mut prev = base;
        for i in 1..48u32 {
            let kind = match i % 4 {
                0 => NodeKind::Levels,
                1 => NodeKind::HsvAdjust,
                2 => NodeKind::ChromaticSplit,
                _ => NodeKind::TileRepeat,
            };
            let nid = g.add_node(kind, [(i as f32) * 180.0, 0.0]);
            let from_sock = if i == 1 { 1 } else { 0 };
            g.connect(prev, from_sock, nid, 0).unwrap();
            prev = nid;
        }
        let downstream_levels = g.add_node(NodeKind::Levels, [8640.0, 0.0]);
        let output = g.add_node(NodeKind::ImageOutput, [8820.0, 0.0]);
        g.connect(prev, 0, downstream_levels, 0).unwrap();
        g.connect(downstream_levels, 0, output, 0).unwrap();
        assert_eq!(g.nodes.len(), 50);

        let ctx = EvalContext::with_size(64, 64);
        let mut eval = GraphEvaluator::new();

        // Cold pass evaluates all 50 nodes.
        let cold = eval.evaluate(&g, ctx).unwrap();
        assert_eq!(cold.stats.total_nodes, 50);
        assert_eq!(cold.stats.nodes_evaluated, 50);
        assert_eq!(cold.stats.cache_hits, 0);

        // Tweak ONE downstream slider: ONLY downstream_levels + output (2 nodes) must re-evaluate!
        g.set_param(downstream_levels, "gamma", ParamValue::Float(1.45)).unwrap();
        eval.mark_dirty_from(&g, downstream_levels);

        let warm = eval.evaluate(&g, ctx).unwrap();
        assert_eq!(warm.stats.total_nodes, 50);
        assert_eq!(warm.stats.nodes_evaluated, 2);
        assert_eq!(warm.stats.cache_hits, 48);
        assert!(
            warm.stats.elapsed_ms < cold.stats.elapsed_ms || warm.stats.elapsed_ms < 5.0,
            "dirty-cache warm eval ({:.2}ms) should beat cold eval ({:.2}ms)",
            warm.stats.elapsed_ms,
            cold.stats.elapsed_ms
        );
    }

    #[test]
    fn all_10_presets_evaluate_render_pbr_and_transpile_to_valid_wgsl() {
        assert_eq!(PRESET_CATALOG.len(), 10);
        let ctx = EvalContext::with_size(48, 48);

        for meta in &PRESET_CATALOG {
            let g = build_preset(meta.id).unwrap();
            assert!(!g.nodes.is_empty(), "preset {} should have nodes", meta.id);
            let mut eval = GraphEvaluator::new();
            let out = eval.evaluate(&g, ctx).unwrap();
            assert_eq!(out.image.width, 48);

            let (pbr, _) = eval.evaluate_pbr_maps(&g, ctx).unwrap();
            assert_eq!(pbr.albedo_rgba8.len(), 48 * 48 * 4);
            assert_eq!(pbr.normal_rgba8.len(), 48 * 48 * 4);
            assert_eq!(pbr.roughness_rgba8.len(), 48 * 48 * 4);
            assert_eq!(pbr.height_rgba8.len(), 48 * 48 * 4);

            // Verify tangent-space normal map Z channel stays positive (> 127)
            let avg_nz: f64 = pbr.normal_rgba8.chunks_exact(4).map(|px| px[2] as f64).sum::<f64>() / (48.0 * 48.0);
            assert!(avg_nz > 130.0, "preset {} normal Z average too low: {avg_nz}", meta.id);

            // Software PBR 3D sphere preview renders cleanly
            let (pw, ph, preview) = render_pbr_preview_rgba(&pbr, true, 0.5);
            assert_eq!(preview.len(), (pw * ph * 4) as usize);

            // Transpile to WGSL
            let bundle = transpile_graph_to_wgsl(&g, meta.name).unwrap();
            assert!(bundle.wgsl_source.contains("@fragment"));
            assert!(bundle.wgsl_source.contains("fn fs_main("));
            assert!(bundle.wgsl_source.contains("struct NodeLabParams"));
            assert!(bundle.wgsl_source.contains("@group(0) @binding(2) var<uniform> params: NodeLabParams;"));
            assert_eq!(bundle.manifest_json["kind"], "wgsl-nodelab-mod");
        }
    }

    #[test]
    fn publish_as_live_mod_hot_reloads_cleanly_in_cocut_mods_registry() {
        let tmp = TempDir::new().unwrap();
        let fx_dir = tmp.path().join("custom-fx");
        let graph = build_preset("cyber_hologram").unwrap();

        let report = publish_to_custom_fx_dir(&graph, "Cyber Hologram Live", &fx_dir).unwrap();
        assert!(report.wgsl_path.is_file());
        assert!(report.manifest_path.is_file());
        assert!(report.exposed_param_count > 0);

        let reg = ModRegistry::with_roots(vec![tmp.path().to_path_buf()], []);
        let wgsl_asset = reg.find_custom_fx(&report.slug).unwrap();
        assert_eq!(wgsl_asset.kind, CustomFxKind::WgslShader);
        assert!(wgsl_asset.warning.is_none(), "WGSL warning: {:?}", wgsl_asset.warning);

        let json_asset = reg.find_custom_fx(&report.mod_id).unwrap();
        assert_eq!(json_asset.kind, CustomFxKind::JsonRecipe);
        assert!(json_asset.warning.is_none(), "JSON warning: {:?}", json_asset.warning);
        assert!(json_asset.recipe.is_some());
    }

    #[test]
    fn json_command_api_executes_full_nodelab_workflow() {
        let tmp = TempDir::new().unwrap();
        let mut session = NodeLabSession::new(Some(tmp.path()));

        let list = list_commands_json();
        assert!(list["commands"].as_array().unwrap().len() >= 10);

        let (res, changed) = execute_command(&mut session, "nodelab.newGraph", json!({"name": "CLI Graph"})).unwrap();
        assert!(changed);
        let out_id = res["outputNodeId"].as_u64().unwrap();

        let (n1, _) = execute_command(&mut session, "nodelab.addNode", json!({"kind": "worley_voronoi", "x": 60.0, "y": 80.0})).unwrap();
        let n1_id = n1["nodeId"].as_u64().unwrap();
        let (n2, _) = execute_command(&mut session, "nodelab.addNode", json!({"kind": "color_ramp", "x": 280.0, "y": 80.0})).unwrap();
        let n2_id = n2["nodeId"].as_u64().unwrap();

        execute_command(&mut session, "nodelab.connect", json!({"fromNode": n1_id, "fromSocket": 0, "toNode": n2_id, "toSocket": 0})).unwrap();
        execute_command(&mut session, "nodelab.connect", json!({"fromNode": n2_id, "fromSocket": 0, "toNode": out_id, "toSocket": 0})).unwrap();
        execute_command(&mut session, "nodelab.setParam", json!({"nodeId": n1_id, "key": "scale", "value": 9.5})).unwrap();

        let (rgba, _) = execute_command(&mut session, "nodelab.evaluateRgba", json!({"width": 32, "height": 32})).unwrap();
        assert_eq!(rgba["width"], 32);
        assert_eq!(rgba["byteLen"], 32 * 32 * 4);

        let (pbr, _) = execute_command(&mut session, "nodelab.evaluatePbrMaps", json!({"width": 32, "height": 32})).unwrap();
        assert_eq!(pbr["width"], 32);
        assert!(pbr["normalRgbaBase64"].as_str().unwrap().len() > 100);

        let (pub_res, _) = execute_command(
            &mut session,
            "nodelab.publishAsCustomFxMod",
            json!({"name": "CLI Caustic Mod"}),
        )
        .unwrap();
        assert_eq!(pub_res["slug"], "cli_caustic_mod");

        let (preset_res, changed) = execute_command(&mut session, "nodelab.loadPreset", json!({"preset": "procedural_stone_pbr"})).unwrap();
        assert!(changed);
        assert_eq!(preset_res["preset"], "procedural_stone_pbr");
    }
}
