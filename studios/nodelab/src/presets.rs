//! 10 handcrafted pro starter NodeLab graph presets spanning liquid chrome, PBR materials,
//! audio-reactive shaders, caustics, comic halftone, clouds, kaleidoscope, glitch, and coral.

use serde::{Deserialize, Serialize};

use crate::graph::{NodeGraph, NodeKind};
use crate::types::{ColorStop, ParamValue};

/// Metadata descriptor for one built-in NodeLab starter preset.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PresetMeta {
    pub id: &'static str,
    pub name: &'static str,
    pub category: &'static str,
    pub description: &'static str,
}

/// Complete catalog of all 10 built-in pro starter presets.
pub const PRESET_CATALOG: [PresetMeta; 10] = [
    PresetMeta {
        id: "liquid_chrome",
        name: "Liquid Chrome",
        category: "Materials",
        description: "Domain-warped molten chrome with mirror reflections and PBR normal/roughness maps.",
    },
    PresetMeta {
        id: "cyber_hologram",
        name: "Cyber Hologram",
        category: "Shaders",
        description: "Animated iridescent scan ripples with chromatic dispersion ready for 1-click WGSL mod publish.",
    },
    PresetMeta {
        id: "procedural_stone_pbr",
        name: "Procedural Wood/Stone PBR",
        category: "PBR",
        description: "Layered Voronoi + FBM + Ridged veins generating complete Albedo, Normal, Roughness, and Height maps.",
    },
    PresetMeta {
        id: "audio_plasma",
        name: "Audio-Reactive Plasma",
        category: "Audio-Reactive",
        description: "Bass FFT-driven fluid curl advection with luminous plasma ramp and echo feedback trails.",
    },
    PresetMeta {
        id: "voronoi_caustics",
        name: "Voronoi Caustics",
        category: "Nature",
        description: "Dual-layer animated underwater Worley interference caustics with crisp highlight levels.",
    },
    PresetMeta {
        id: "halftone_comic",
        name: "Halftone Comic",
        category: "Stylized",
        description: "Smooth-blended SDF star & circle graphic with rotated print halftone dots and Sobel ink contours.",
    },
    PresetMeta {
        id: "volumetric_clouds",
        name: "Volumetric Clouds",
        category: "Nature",
        description: "Domain-warped multi-octave FBM cloud deck softened with separable blur and sunset gradient.",
    },
    PresetMeta {
        id: "kaleidoscope_tunnel",
        name: "Kaleidoscope Tunnel",
        category: "Motion",
        description: "Animated Truchet geometric weave folded through an 8-segment polar kaleidoscope with RGB split.",
    },
    PresetMeta {
        id: "crt_glitch",
        name: "CRT Glitch",
        category: "Stylized",
        description: "Scan-displaced brick matrix quantized through mosaic pixelation and horizontal RGB aberration.",
    },
    PresetMeta {
        id: "reaction_diffusion_coral",
        name: "Reaction-Diffusion Coral",
        category: "Organic PBR",
        description: "Gray-Scott Turing coral colonies mapped to warm reef tones with height-derived PBR normals and AO.",
    },
];

/// Build one of the 10 built-in pro starter presets by `id` (falls back to `None` if unknown).
pub fn build_preset(id: &str) -> Option<NodeGraph> {
    let key = id.trim().to_ascii_lowercase();
    match key.as_str() {
        "liquid_chrome" => Some(preset_liquid_chrome()),
        "cyber_hologram" => Some(preset_cyber_hologram()),
        "procedural_stone_pbr" => Some(preset_procedural_stone_pbr()),
        "audio_plasma" => Some(preset_audio_plasma()),
        "voronoi_caustics" => Some(preset_voronoi_caustics()),
        "halftone_comic" => Some(preset_halftone_comic()),
        "volumetric_clouds" => Some(preset_volumetric_clouds()),
        "kaleidoscope_tunnel" => Some(preset_kaleidoscope_tunnel()),
        "crt_glitch" => Some(preset_crt_glitch()),
        "reaction_diffusion_coral" => Some(preset_reaction_diffusion_coral()),
        _ => None,
    }
}

fn preset_liquid_chrome() -> NodeGraph {
    let mut g = NodeGraph::new("Liquid Chrome");
    g.add_backdrop("Liquid Generators", [30.0, 35.0], [520.0, 330.0], [38, 72, 82, 42]);
    g.add_backdrop("Chrome Shading & PBR", [590.0, 35.0], [600.0, 360.0], [78, 62, 42, 42]);

    let time = g.add_node(NodeKind::TimeDrive, [60.0, 75.0]);
    let fbm = g.add_node(NodeKind::FbmNoise, [280.0, 75.0]);
    let ridged = g.add_node(NodeKind::RidgedMultifractal, [280.0, 230.0]);
    let warp = g.add_node(NodeKind::DomainWarp, [610.0, 80.0]);
    let ramp = g.add_node(NodeKind::ColorRamp, [840.0, 75.0]);
    let norm = g.add_node(NodeKind::NormalFromHeight, [840.0, 235.0]);
    let pbr = g.add_node(NodeKind::PbrMaterialOutput, [1060.0, 120.0]);

    let _ = g.set_param(fbm, "scale", ParamValue::Float(3.6));
    let _ = g.set_param(warp, "strength", ParamValue::Float(0.22));
    let _ = g.set_param(norm, "strength", ParamValue::Float(5.5));
    let _ = g.set_param(pbr, "metallic", ParamValue::Float(0.95));
    let _ = g.set_param(pbr, "default_roughness", ParamValue::Float(0.12));
    let _ = g.set_param(
        ramp,
        "stops",
        ParamValue::Ramp(vec![
            ColorStop::new(0.0, [0.05, 0.06, 0.09, 1.0]),
            ColorStop::new(0.32, [0.22, 0.27, 0.36, 1.0]),
            ColorStop::new(0.55, [0.92, 0.95, 0.99, 1.0]),
            ColorStop::new(0.75, [0.30, 0.36, 0.45, 1.0]),
            ColorStop::new(1.0, [0.98, 0.99, 1.0, 1.0]),
        ]),
    );

    let _ = g.connect(time, 0, fbm, 0);
    let _ = g.connect(fbm, 1, warp, 0);
    let _ = g.connect(ridged, 0, warp, 1);
    let _ = g.connect(warp, 0, ramp, 0);
    let _ = g.connect(warp, 0, norm, 0);
    let _ = g.connect(ramp, 0, pbr, 0);
    let _ = g.connect(norm, 0, pbr, 1);
    let _ = g.connect(warp, 0, pbr, 3);
    g
}

fn preset_cyber_hologram() -> NodeGraph {
    let mut g = NodeGraph::new("Cyber Hologram");
    g.add_backdrop("Wave & Noise Source", [30.0, 35.0], [500.0, 320.0], [42, 68, 92, 42]);
    g.add_backdrop("Iridescent Shader FX", [570.0, 35.0], [640.0, 320.0], [82, 46, 88, 42]);

    let time = g.add_node(NodeKind::TimeDrive, [60.0, 95.0]);
    let wave = g.add_node(NodeKind::RadialWave, [290.0, 70.0]);
    let simplex = g.add_node(NodeKind::SimplexNoise, [290.0, 220.0]);
    let blend = g.add_node(NodeKind::Blend, [595.0, 95.0]);
    let ramp = g.add_node(NodeKind::ColorRamp, [810.0, 95.0]);
    let split = g.add_node(NodeKind::ChromaticSplit, [1010.0, 95.0]);
    let out = g.add_node(NodeKind::WgslShaderOutput, [1220.0, 95.0]);

    let _ = g.set_param(wave, "frequency", ParamValue::Float(14.0));
    let _ = g.set_param(blend, "mode", ParamValue::Choice("screen".into()));
    let _ = g.set_param(blend, "opacity", ParamValue::Float(0.65));
    let _ = g.set_param(split, "amount", ParamValue::Float(0.022));
    let _ = g.set_param(
        ramp,
        "stops",
        ParamValue::Ramp(vec![
            ColorStop::new(0.0, [0.04, 0.06, 0.14, 1.0]),
            ColorStop::new(0.45, [0.12, 0.68, 0.92, 1.0]),
            ColorStop::new(0.80, [0.85, 0.25, 0.78, 1.0]),
            ColorStop::new(1.0, [0.96, 0.98, 1.0, 1.0]),
        ]),
    );

    let _ = g.connect(time, 0, wave, 0);
    let _ = g.connect(time, 0, simplex, 0);
    let _ = g.connect(wave, 1, blend, 0);
    let _ = g.connect(simplex, 1, blend, 1);
    let _ = g.connect(blend, 0, ramp, 0);
    let _ = g.connect(ramp, 0, split, 0);
    let _ = g.connect(split, 0, out, 0);
    g
}

fn preset_procedural_stone_pbr() -> NodeGraph {
    let mut g = NodeGraph::new("Procedural Wood/Stone PBR");
    g.add_backdrop("Mineral Strata", [30.0, 35.0], [500.0, 380.0], [66, 60, 48, 42]);
    g.add_backdrop("PBR Map Synthesis", [570.0, 35.0], [680.0, 380.0], [52, 74, 62, 42]);

    let voronoi = g.add_node(NodeKind::WorleyVoronoi, [60.0, 65.0]);
    let fbm = g.add_node(NodeKind::FbmNoise, [60.0, 235.0]);
    let blend = g.add_node(NodeKind::Blend, [310.0, 130.0]);
    let levels = g.add_node(NodeKind::Levels, [595.0, 75.0]);
    let ramp = g.add_node(NodeKind::ColorRamp, [820.0, 60.0]);
    let normal = g.add_node(NodeKind::NormalFromHeight, [820.0, 190.0]);
    let ao = g.add_node(NodeKind::AmbientOcclusionFromHeight, [820.0, 315.0]);
    let pbr = g.add_node(NodeKind::PbrMaterialOutput, [1065.0, 145.0]);

    let _ = g.set_param(voronoi, "metric", ParamValue::Choice("edge".into()));
    let _ = g.set_param(voronoi, "scale", ParamValue::Float(5.5));
    let _ = g.set_param(fbm, "scale", ParamValue::Float(7.5));
    let _ = g.set_param(blend, "mode", ParamValue::Choice("multiply".into()));
    let _ = g.set_param(blend, "opacity", ParamValue::Float(0.62));
    let _ = g.set_param(normal, "strength", ParamValue::Float(4.5));
    let _ = g.set_param(
        ramp,
        "stops",
        ParamValue::Ramp(vec![
            ColorStop::new(0.0, [0.16, 0.14, 0.12, 1.0]),
            ColorStop::new(0.45, [0.40, 0.36, 0.32, 1.0]),
            ColorStop::new(0.85, [0.68, 0.63, 0.56, 1.0]),
            ColorStop::new(1.0, [0.82, 0.78, 0.72, 1.0]),
        ]),
    );

    let _ = g.connect(voronoi, 1, blend, 0);
    let _ = g.connect(fbm, 1, blend, 1);
    let _ = g.connect(blend, 0, levels, 0);
    let _ = g.connect(levels, 1, ramp, 0);
    let _ = g.connect(levels, 1, normal, 0);
    let _ = g.connect(levels, 1, ao, 0);
    let _ = g.connect(ramp, 0, pbr, 0);
    let _ = g.connect(normal, 0, pbr, 1);
    let _ = g.connect(ao, 0, pbr, 2);
    let _ = g.connect(levels, 1, pbr, 3);
    g
}

fn preset_audio_plasma() -> NodeGraph {
    let mut g = NodeGraph::new("Audio-Reactive Plasma");
    g.add_backdrop("Audio & Clock Drivers", [30.0, 35.0], [260.0, 330.0], [92, 48, 56, 42]);
    g.add_backdrop("Fluid Plasma Chain", [330.0, 35.0], [880.0, 330.0], [64, 48, 86, 42]);

    let fft = g.add_node(NodeKind::AudioFftBand, [60.0, 70.0]);
    let time = g.add_node(NodeKind::TimeDrive, [60.0, 225.0]);
    let noise = g.add_node(NodeKind::SimplexNoise, [355.0, 90.0]);
    let fluid = g.add_node(NodeKind::CurlFluidAdvect, [575.0, 90.0]);
    let ramp = g.add_node(NodeKind::ColorRamp, [790.0, 90.0]);
    let trail = g.add_node(NodeKind::FeedbackTrail, [995.0, 90.0]);
    let out = g.add_node(NodeKind::ImageOutput, [1205.0, 90.0]);

    let _ = g.set_param(noise, "scale", ParamValue::Float(5.0));
    let _ = g.set_param(fluid, "strength", ParamValue::Float(0.26));
    let _ = g.set_param(
        ramp,
        "stops",
        ParamValue::Ramp(vec![
            ColorStop::new(0.0, [0.05, 0.02, 0.10, 1.0]),
            ColorStop::new(0.4, [0.56, 0.14, 0.62, 1.0]),
            ColorStop::new(0.75, [0.95, 0.42, 0.24, 1.0]),
            ColorStop::new(1.0, [1.0, 0.94, 0.65, 1.0]),
        ]),
    );

    let _ = g.connect(time, 0, noise, 0);
    let _ = g.connect(noise, 1, fluid, 0);
    let _ = g.connect(fft, 0, fluid, 1);
    let _ = g.connect(fluid, 0, ramp, 0);
    let _ = g.connect(ramp, 0, trail, 0);
    let _ = g.connect(fft, 0, trail, 1);
    let _ = g.connect(trail, 0, out, 0);
    g
}

fn preset_voronoi_caustics() -> NodeGraph {
    let mut g = NodeGraph::new("Voronoi Caustics");
    g.add_backdrop("Dual Cellular Interference", [30.0, 35.0], [510.0, 340.0], [34, 72, 88, 42]);

    let time = g.add_node(NodeKind::TimeDrive, [60.0, 140.0]);
    let v1 = g.add_node(NodeKind::WorleyVoronoi, [295.0, 65.0]);
    let v2 = g.add_node(NodeKind::WorleyVoronoi, [295.0, 225.0]);
    let blend = g.add_node(NodeKind::Blend, [565.0, 125.0]);
    let levels = g.add_node(NodeKind::Levels, [780.0, 125.0]);
    let ramp = g.add_node(NodeKind::ColorRamp, [995.0, 125.0]);
    let out = g.add_node(NodeKind::ImageOutput, [1205.0, 125.0]);

    let _ = g.set_param(v1, "scale", ParamValue::Float(7.0));
    let _ = g.set_param(v2, "scale", ParamValue::Float(9.5));
    let _ = g.set_param(v2, "seed", ParamValue::Float(42.0));
    let _ = g.set_param(blend, "mode", ParamValue::Choice("add".into()));
    let _ = g.set_param(levels, "in_black", ParamValue::Float(0.28));
    let _ = g.set_param(levels, "gamma", ParamValue::Float(1.65));
    let _ = g.set_param(
        ramp,
        "stops",
        ParamValue::Ramp(vec![
            ColorStop::new(0.0, [0.02, 0.10, 0.18, 1.0]),
            ColorStop::new(0.55, [0.08, 0.50, 0.68, 1.0]),
            ColorStop::new(0.90, [0.68, 0.96, 1.0, 1.0]),
            ColorStop::new(1.0, [1.0, 1.0, 1.0, 1.0]),
        ]),
    );

    let _ = g.connect(time, 0, v1, 0);
    let _ = g.connect(time, 1, v2, 0);
    let _ = g.connect(v1, 1, blend, 0);
    let _ = g.connect(v2, 1, blend, 1);
    let _ = g.connect(blend, 0, levels, 0);
    let _ = g.connect(levels, 1, ramp, 0);
    let _ = g.connect(ramp, 0, out, 0);
    g
}

fn preset_halftone_comic() -> NodeGraph {
    let mut g = NodeGraph::new("Halftone Comic");
    g.add_backdrop("SDF Graphic Emblem", [30.0, 35.0], [500.0, 340.0], [74, 52, 86, 42]);

    let star = g.add_node(NodeKind::SdfStar, [60.0, 65.0]);
    let ring = g.add_node(NodeKind::SdfRing, [60.0, 230.0]);
    let sdf_op = g.add_node(NodeKind::SdfBoolean, [300.0, 130.0]);
    let halftone = g.add_node(NodeKind::HalftonePattern, [560.0, 80.0]);
    let edges = g.add_node(NodeKind::EdgeDetectSobel, [560.0, 240.0]);
    let blend = g.add_node(NodeKind::Blend, [800.0, 135.0]);
    let out = g.add_node(NodeKind::ImageOutput, [1025.0, 135.0]);

    let _ = g.set_param(sdf_op, "op", ParamValue::Choice("smooth_min".into()));
    let _ = g.set_param(halftone, "frequency", ParamValue::Float(34.0));
    let _ = g.set_param(blend, "mode", ParamValue::Choice("multiply".into()));
    let _ = g.set_param(blend, "opacity", ParamValue::Float(0.5));

    let _ = g.connect(star, 0, sdf_op, 0);
    let _ = g.connect(ring, 0, sdf_op, 1);
    let _ = g.connect(sdf_op, 1, halftone, 0);
    let _ = g.connect(sdf_op, 1, edges, 0);
    let _ = g.connect(halftone, 0, blend, 0);
    let _ = g.connect(edges, 1, blend, 1);
    let _ = g.connect(blend, 0, out, 0);
    g
}

fn preset_volumetric_clouds() -> NodeGraph {
    let mut g = NodeGraph::new("Volumetric Clouds");
    g.add_backdrop("Cloud Density Field", [30.0, 35.0], [740.0, 310.0], [46, 62, 86, 42]);

    let fbm = g.add_node(NodeKind::FbmNoise, [60.0, 110.0]);
    let warp = g.add_node(NodeKind::DomainWarp, [290.0, 110.0]);
    let blur = g.add_node(NodeKind::SeparableBlur, [520.0, 110.0]);
    let levels = g.add_node(NodeKind::Levels, [790.0, 110.0]);
    let ramp = g.add_node(NodeKind::ColorRamp, [1005.0, 110.0]);
    let out = g.add_node(NodeKind::ImageOutput, [1215.0, 110.0]);

    let _ = g.set_param(fbm, "scale", ParamValue::Float(3.4));
    let _ = g.set_param(fbm, "octaves", ParamValue::Int(6));
    let _ = g.set_param(warp, "strength", ParamValue::Float(0.18));
    let _ = g.set_param(blur, "radius", ParamValue::Int(3));
    let _ = g.set_param(levels, "in_black", ParamValue::Float(0.24));
    let _ = g.set_param(
        ramp,
        "stops",
        ParamValue::Ramp(vec![
            ColorStop::new(0.0, [0.10, 0.16, 0.28, 1.0]),
            ColorStop::new(0.45, [0.36, 0.48, 0.66, 1.0]),
            ColorStop::new(0.75, [0.95, 0.78, 0.68, 1.0]),
            ColorStop::new(1.0, [1.0, 0.96, 0.92, 1.0]),
        ]),
    );

    let _ = g.connect(fbm, 1, warp, 0);
    let _ = g.connect(warp, 0, blur, 0);
    let _ = g.connect(blur, 0, levels, 0);
    let _ = g.connect(levels, 1, ramp, 0);
    let _ = g.connect(ramp, 0, out, 0);
    g
}

fn preset_kaleidoscope_tunnel() -> NodeGraph {
    let mut g = NodeGraph::new("Kaleidoscope Tunnel");
    g.add_backdrop("Symmetric Tunnel", [30.0, 35.0], [1000.0, 300.0], [64, 52, 88, 42]);

    let time = g.add_node(NodeKind::TimeDrive, [60.0, 110.0]);
    let truchet = g.add_node(NodeKind::TruchetTiles, [285.0, 110.0]);
    let ramp = g.add_node(NodeKind::ColorRamp, [510.0, 110.0]);
    let kaleid = g.add_node(NodeKind::KaleidoscopeMirror, [735.0, 110.0]);
    let split = g.add_node(NodeKind::ChromaticSplit, [960.0, 110.0]);
    let hsv = g.add_node(NodeKind::HsvAdjust, [1175.0, 110.0]);
    let out = g.add_node(NodeKind::ImageOutput, [1385.0, 110.0]);

    let _ = g.set_param(kaleid, "segments", ParamValue::Int(10));
    let _ = g.set_param(split, "amount", ParamValue::Float(0.018));
    let _ = g.set_param(hsv, "saturation", ParamValue::Float(1.35));

    let _ = g.connect(time, 0, truchet, 0);
    let _ = g.connect(truchet, 0, ramp, 0);
    let _ = g.connect(ramp, 0, kaleid, 0);
    let _ = g.connect(time, 0, kaleid, 1);
    let _ = g.connect(kaleid, 0, split, 0);
    let _ = g.connect(split, 0, hsv, 0);
    let _ = g.connect(hsv, 0, out, 0);
    g
}

fn preset_crt_glitch() -> NodeGraph {
    let mut g = NodeGraph::new("CRT Glitch");
    g.add_backdrop("Signal Distortion", [30.0, 35.0], [980.0, 340.0], [82, 46, 52, 42]);

    let brick = g.add_node(NodeKind::BrickTile, [60.0, 75.0]);
    let noise = g.add_node(NodeKind::SimplexNoise, [60.0, 230.0]);
    let disp = g.add_node(NodeKind::Displace, [310.0, 125.0]);
    let pix = g.add_node(NodeKind::Pixelate, [535.0, 125.0]);
    let ramp = g.add_node(NodeKind::ColorRamp, [755.0, 125.0]);
    let split = g.add_node(NodeKind::ChromaticSplit, [975.0, 125.0]);
    let out = g.add_node(NodeKind::ImageOutput, [1190.0, 125.0]);

    let _ = g.set_param(brick, "rows", ParamValue::Float(14.0));
    let _ = g.set_param(brick, "cols", ParamValue::Float(4.0));
    let _ = g.set_param(disp, "amount_x", ParamValue::Float(0.14));
    let _ = g.set_param(pix, "cells", ParamValue::Float(56.0));
    let _ = g.set_param(split, "amount", ParamValue::Float(0.025));
    let _ = g.set_param(
        ramp,
        "stops",
        ParamValue::Ramp(vec![
            ColorStop::new(0.0, [0.04, 0.05, 0.08, 1.0]),
            ColorStop::new(0.5, [0.14, 0.85, 0.72, 1.0]),
            ColorStop::new(1.0, [0.96, 0.24, 0.58, 1.0]),
        ]),
    );

    let _ = g.connect(brick, 1, disp, 0);
    let _ = g.connect(noise, 0, disp, 1);
    let _ = g.connect(disp, 0, pix, 0);
    let _ = g.connect(pix, 0, ramp, 0);
    let _ = g.connect(ramp, 0, split, 0);
    let _ = g.connect(split, 0, out, 0);
    g
}

fn preset_reaction_diffusion_coral() -> NodeGraph {
    let mut g = NodeGraph::new("Reaction-Diffusion Coral");
    g.add_backdrop("Gray-Scott Growth", [30.0, 35.0], [320.0, 260.0], [88, 52, 48, 42]);
    g.add_backdrop("Coral Reef PBR", [390.0, 35.0], [660.0, 350.0], [42, 74, 78, 42]);

    let rd = g.add_node(NodeKind::ReactionDiffusion, [65.0, 120.0]);
    let ramp = g.add_node(NodeKind::ColorRamp, [420.0, 65.0]);
    let norm = g.add_node(NodeKind::NormalFromHeight, [420.0, 190.0]);
    let ao = g.add_node(NodeKind::AmbientOcclusionFromHeight, [420.0, 305.0]);
    let pbr = g.add_node(NodeKind::PbrMaterialOutput, [760.0, 145.0]);

    let _ = g.set_param(rd, "feed", ParamValue::Float(0.037));
    let _ = g.set_param(rd, "kill", ParamValue::Float(0.060));
    let _ = g.set_param(rd, "steps", ParamValue::Int(48));
    let _ = g.set_param(norm, "strength", ParamValue::Float(5.0));
    let _ = g.set_param(
        ramp,
        "stops",
        ParamValue::Ramp(vec![
            ColorStop::new(0.0, [0.06, 0.14, 0.20, 1.0]),
            ColorStop::new(0.45, [0.85, 0.34, 0.30, 1.0]),
            ColorStop::new(0.85, [0.98, 0.68, 0.54, 1.0]),
            ColorStop::new(1.0, [1.0, 0.92, 0.84, 1.0]),
        ]),
    );

    let _ = g.connect(rd, 0, ramp, 0);
    let _ = g.connect(rd, 0, norm, 0);
    let _ = g.connect(rd, 0, ao, 0);
    let _ = g.connect(ramp, 0, pbr, 0);
    let _ = g.connect(norm, 0, pbr, 1);
    let _ = g.connect(ao, 0, pbr, 2);
    let _ = g.connect(rd, 0, pbr, 3);
    g
}
