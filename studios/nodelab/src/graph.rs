//! Serializable DAG node graph, 39 procedural node specs, cycle detection, and
//! incremental dirty-caching evaluator for CoCut NodeLab.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::nodes::evaluate_node;
use crate::types::{
    ColorStop, EvalContext, ImageBuffer, MaskBuffer, ParamValue, PbrMaterialMaps, PreviewQuality, SocketType, SocketValue, clamp_finite,
    sanitize_f32,
};

/// Stable unique node identifier within a [`NodeGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NodeId(pub u64);

/// Stable unique backdrop frame identifier within a [`NodeGraph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct BackdropId(pub u64);

/// High-level node category used for Dark Studio color coding and fuzzy search filters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeCategory {
    Generator,
    Sdf,
    Filter,
    Transform,
    MathColor,
    Output,
}

impl NodeCategory {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Generator => "Generator",
            Self::Sdf => "SDF",
            Self::Filter => "Filter",
            Self::Transform => "Transform",
            Self::MathColor => "Math & Color",
            Self::Output => "Output",
        }
    }

    /// Understated Dark Studio category header accent RGB.
    pub const fn accent_rgb(self) -> [u8; 3] {
        match self {
            Self::Generator => [62, 155, 143],
            Self::Sdf => [138, 111, 184],
            Self::Filter => [201, 143, 66],
            Self::Transform => [82, 130, 184],
            Self::MathColor => [132, 144, 166],
            Self::Output => [201, 91, 91],
        }
    }
}

/// All 39 procedural node types built into CoCut NodeLab.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeKind {
    // Generators (18)
    SimplexNoise,
    FbmNoise,
    WorleyVoronoi,
    RidgedMultifractal,
    Gradient,
    Checker,
    BrickTile,
    TruchetTiles,
    SdfCircle,
    SdfBox,
    SdfStar,
    SdfRing,
    SdfBoolean,
    ReactionDiffusion,
    CurlFluidAdvect,
    AudioFftBand,
    TimeDrive,
    RadialWave,
    // Filters & Transforms (18)
    ColorRamp,
    Levels,
    HsvAdjust,
    Blend,
    MathOp,
    NormalFromHeight,
    AmbientOcclusionFromHeight,
    EdgeDetectSobel,
    SeparableBlur,
    DomainWarp,
    Displace,
    KaleidoscopeMirror,
    TileRepeat,
    Pixelate,
    ChromaticSplit,
    HalftonePattern,
    FeedbackTrail,
    Reroute,
    // Outputs (3)
    ImageOutput,
    PbrMaterialOutput,
    WgslShaderOutput,
}

impl NodeKind {
    /// Complete ordered catalog of all 39 NodeLab node kinds.
    pub const ALL: [Self; 39] = [
        Self::SimplexNoise,
        Self::FbmNoise,
        Self::WorleyVoronoi,
        Self::RidgedMultifractal,
        Self::Gradient,
        Self::Checker,
        Self::BrickTile,
        Self::TruchetTiles,
        Self::SdfCircle,
        Self::SdfBox,
        Self::SdfStar,
        Self::SdfRing,
        Self::SdfBoolean,
        Self::ReactionDiffusion,
        Self::CurlFluidAdvect,
        Self::AudioFftBand,
        Self::TimeDrive,
        Self::RadialWave,
        Self::ColorRamp,
        Self::Levels,
        Self::HsvAdjust,
        Self::Blend,
        Self::MathOp,
        Self::NormalFromHeight,
        Self::AmbientOcclusionFromHeight,
        Self::EdgeDetectSobel,
        Self::SeparableBlur,
        Self::DomainWarp,
        Self::Displace,
        Self::KaleidoscopeMirror,
        Self::TileRepeat,
        Self::Pixelate,
        Self::ChromaticSplit,
        Self::HalftonePattern,
        Self::FeedbackTrail,
        Self::Reroute,
        Self::ImageOutput,
        Self::PbrMaterialOutput,
        Self::WgslShaderOutput,
    ];

    /// Parse a node kind from snake_case or CamelCase string (used by JSON commands & fuzzy search).
    pub fn from_name(raw: &str) -> Option<Self> {
        let normalized: String = raw
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .map(|c| c.to_ascii_lowercase())
            .collect();
        for kind in Self::ALL {
            let key: String = kind
                .slug()
                .chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .map(|c| c.to_ascii_lowercase())
                .collect();
            if key == normalized {
                return Some(kind);
            }
        }
        None
    }

    /// Canonical snake_case identifier.
    pub const fn slug(self) -> &'static str {
        match self {
            Self::SimplexNoise => "simplex_noise",
            Self::FbmNoise => "fbm_noise",
            Self::WorleyVoronoi => "worley_voronoi",
            Self::RidgedMultifractal => "ridged_multifractal",
            Self::Gradient => "gradient",
            Self::Checker => "checker",
            Self::BrickTile => "brick_tile",
            Self::TruchetTiles => "truchet_tiles",
            Self::SdfCircle => "sdf_circle",
            Self::SdfBox => "sdf_box",
            Self::SdfStar => "sdf_star",
            Self::SdfRing => "sdf_ring",
            Self::SdfBoolean => "sdf_boolean",
            Self::ReactionDiffusion => "reaction_diffusion",
            Self::CurlFluidAdvect => "curl_fluid_advect",
            Self::AudioFftBand => "audio_fft_band",
            Self::TimeDrive => "time_drive",
            Self::RadialWave => "radial_wave",
            Self::ColorRamp => "color_ramp",
            Self::Levels => "levels",
            Self::HsvAdjust => "hsv_adjust",
            Self::Blend => "blend",
            Self::MathOp => "math_op",
            Self::NormalFromHeight => "normal_from_height",
            Self::AmbientOcclusionFromHeight => "ambient_occlusion_from_height",
            Self::EdgeDetectSobel => "edge_detect_sobel",
            Self::SeparableBlur => "separable_blur",
            Self::DomainWarp => "domain_warp",
            Self::Displace => "displace",
            Self::KaleidoscopeMirror => "kaleidoscope_mirror",
            Self::TileRepeat => "tile_repeat",
            Self::Pixelate => "pixelate",
            Self::ChromaticSplit => "chromatic_split",
            Self::HalftonePattern => "halftone_pattern",
            Self::FeedbackTrail => "feedback_trail",
            Self::Reroute => "reroute",
            Self::ImageOutput => "image_output",
            Self::PbrMaterialOutput => "pbr_material_output",
            Self::WgslShaderOutput => "wgsl_shader_output",
        }
    }

    /// Whether this node directly depends on `EvalContext::time_sec` or `audio_fft`.
    pub const fn is_time_or_audio_dependent(self) -> bool {
        matches!(self, Self::TimeDrive | Self::AudioFftBand | Self::FeedbackTrail)
    }

    /// Whether this node benefits from an inline 64×64 thumbnail preview inside the node card.
    pub const fn supports_inline_preview(self) -> bool {
        !matches!(self, Self::TimeDrive | Self::AudioFftBand | Self::MathOp | Self::Reroute)
    }

    /// Full metadata descriptor (sockets, default parameters, UI description).
    pub fn spec(self) -> NodeSpec {
        match self {
            Self::SimplexNoise
            | Self::FbmNoise
            | Self::WorleyVoronoi
            | Self::RidgedMultifractal
            | Self::Gradient
            | Self::Checker
            | Self::BrickTile
            | Self::TruchetTiles
            | Self::ReactionDiffusion
            | Self::CurlFluidAdvect
            | Self::AudioFftBand
            | Self::TimeDrive
            | Self::RadialWave => generator_spec(self),
            Self::SdfCircle | Self::SdfBox | Self::SdfStar | Self::SdfRing | Self::SdfBoolean => sdf_spec(self),
            Self::ColorRamp
            | Self::Levels
            | Self::HsvAdjust
            | Self::Blend
            | Self::MathOp
            | Self::NormalFromHeight
            | Self::AmbientOcclusionFromHeight
            | Self::EdgeDetectSobel
            | Self::SeparableBlur => filter_spec(self),
            Self::DomainWarp
            | Self::Displace
            | Self::KaleidoscopeMirror
            | Self::TileRepeat
            | Self::Pixelate
            | Self::ChromaticSplit
            | Self::HalftonePattern
            | Self::FeedbackTrail
            | Self::Reroute => transform_spec(self),
            Self::ImageOutput | Self::PbrMaterialOutput | Self::WgslShaderOutput => output_spec(self),
        }
    }
}

/// Static socket definition on a node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SocketDesc {
    pub name: &'static str,
    pub kind: SocketType,
}

impl SocketDesc {
    pub const fn new(name: &'static str, kind: SocketType) -> Self {
        Self { name, kind }
    }
}

/// Editable parameter metadata used by the inspector, presets, and WGSL exporter.
#[derive(Clone, Debug)]
pub struct ParamSpec {
    pub key: &'static str,
    pub label: &'static str,
    pub default: ParamValue,
    pub min: f32,
    pub max: f32,
    pub choices: &'static [&'static str],
}

impl ParamSpec {
    pub fn float(key: &'static str, label: &'static str, default: f32, min: f32, max: f32) -> Self {
        Self { key, label, default: ParamValue::Float(default), min, max, choices: &[] }
    }

    pub fn int(key: &'static str, label: &'static str, default: i32, min: i32, max: i32) -> Self {
        Self { key, label, default: ParamValue::Int(default), min: min as f32, max: max as f32, choices: &[] }
    }

    pub fn bool_param(key: &'static str, label: &'static str, default: bool) -> Self {
        Self { key, label, default: ParamValue::Bool(default), min: 0.0, max: 1.0, choices: &[] }
    }

    pub fn color(key: &'static str, label: &'static str, rgba: [f32; 4]) -> Self {
        Self { key, label, default: ParamValue::Color(rgba), min: 0.0, max: 1.0, choices: &[] }
    }

    pub fn choice(key: &'static str, label: &'static str, default: &'static str, choices: &'static [&'static str]) -> Self {
        Self { key, label, default: ParamValue::Choice(default.to_string()), min: 0.0, max: 1.0, choices }
    }

    pub fn ramp(key: &'static str, label: &'static str, stops: Vec<ColorStop>) -> Self {
        Self { key, label, default: ParamValue::Ramp(stops), min: 0.0, max: 1.0, choices: &[] }
    }
}

/// Complete static specification for a [`NodeKind`].
#[derive(Clone, Debug)]
pub struct NodeSpec {
    pub kind: NodeKind,
    pub title: &'static str,
    pub category: NodeCategory,
    pub description: &'static str,
    pub inputs: Vec<SocketDesc>,
    pub outputs: Vec<SocketDesc>,
    pub params: Vec<ParamSpec>,
}

fn default_ramp_stops() -> Vec<ColorStop> {
    vec![
        ColorStop::new(0.0, [0.05, 0.06, 0.09, 1.0]),
        ColorStop::new(0.5, [0.24, 0.56, 0.78, 1.0]),
        ColorStop::new(1.0, [0.95, 0.96, 0.98, 1.0]),
    ]
}

fn generator_spec(kind: NodeKind) -> NodeSpec {
    match kind {
        NodeKind::SimplexNoise => NodeSpec {
            kind,
            title: "Simplex Noise",
            category: NodeCategory::Generator,
            description: "Smooth coherent 2D simplex noise field with seed & offset.",
            inputs: vec![SocketDesc::new("Phase", SocketType::Scalar)],
            outputs: vec![SocketDesc::new("Height", SocketType::Mask), SocketDesc::new("Image", SocketType::Image)],
            params: vec![
                ParamSpec::float("scale", "Scale", 6.0, 0.25, 64.0),
                ParamSpec::float("seed", "Seed", 1.0, 0.0, 999.0),
                ParamSpec::float("contrast", "Contrast", 1.0, 0.1, 4.0),
            ],
        },
        NodeKind::FbmNoise => NodeSpec {
            kind,
            title: "FBM Noise",
            category: NodeCategory::Generator,
            description: "Multi-octave Fractal Brownian Motion noise for clouds, rock, and surfaces.",
            inputs: vec![SocketDesc::new("Phase", SocketType::Scalar)],
            outputs: vec![SocketDesc::new("Height", SocketType::Mask), SocketDesc::new("Image", SocketType::Image)],
            params: vec![
                ParamSpec::float("scale", "Scale", 4.5, 0.25, 48.0),
                ParamSpec::int("octaves", "Octaves", 5, 1, 8),
                ParamSpec::float("lacunarity", "Lacunarity", 2.05, 1.1, 4.0),
                ParamSpec::float("gain", "Gain", 0.5, 0.1, 0.9),
                ParamSpec::float("seed", "Seed", 7.0, 0.0, 999.0),
            ],
        },
        NodeKind::WorleyVoronoi => NodeSpec {
            kind,
            title: "Worley Voronoi",
            category: NodeCategory::Generator,
            description: "Cellular Voronoi distance field (F1, F2-F1 cracks, caustics).",
            inputs: vec![SocketDesc::new("Phase", SocketType::Scalar)],
            outputs: vec![SocketDesc::new("Cells", SocketType::Mask), SocketDesc::new("Image", SocketType::Image)],
            params: vec![
                ParamSpec::float("scale", "Scale", 6.0, 0.5, 48.0),
                ParamSpec::float("jitter", "Jitter", 0.9, 0.0, 1.0),
                ParamSpec::choice("metric", "Mode", "f1", &["f1", "edge", "smooth_f1"]),
                ParamSpec::float("seed", "Seed", 13.0, 0.0, 999.0),
            ],
        },
        NodeKind::RidgedMultifractal => NodeSpec {
            kind,
            title: "Ridged Multifractal",
            category: NodeCategory::Generator,
            description: "Sharp mountain ridges, veins, and lightning-like fractal creases.",
            inputs: vec![SocketDesc::new("Phase", SocketType::Scalar)],
            outputs: vec![SocketDesc::new("Height", SocketType::Mask), SocketDesc::new("Image", SocketType::Image)],
            params: vec![
                ParamSpec::float("scale", "Scale", 4.0, 0.25, 32.0),
                ParamSpec::int("octaves", "Octaves", 5, 1, 8),
                ParamSpec::float("sharpness", "Sharpness", 2.0, 0.5, 6.0),
                ParamSpec::float("seed", "Seed", 21.0, 0.0, 999.0),
            ],
        },
        NodeKind::Gradient => NodeSpec {
            kind,
            title: "Gradient",
            category: NodeCategory::Generator,
            description: "Linear, radial, angular, or diamond procedural gradient.",
            inputs: vec![],
            outputs: vec![SocketDesc::new("Mask", SocketType::Mask), SocketDesc::new("Image", SocketType::Image)],
            params: vec![
                ParamSpec::choice("mode", "Type", "linear", &["linear", "radial", "angular", "diamond"]),
                ParamSpec::float("angle", "Angle (deg)", 0.0, -180.0, 180.0),
                ParamSpec::color("color_a", "Start Color", [0.06, 0.08, 0.14, 1.0]),
                ParamSpec::color("color_b", "End Color", [0.85, 0.90, 0.96, 1.0]),
            ],
        },
        NodeKind::Checker => NodeSpec {
            kind,
            title: "Checker",
            category: NodeCategory::Generator,
            description: "Crisp repeating checkerboard pattern with soft-edge control.",
            inputs: vec![],
            outputs: vec![SocketDesc::new("Mask", SocketType::Mask), SocketDesc::new("Image", SocketType::Image)],
            params: vec![
                ParamSpec::float("scale", "Tiles", 8.0, 1.0, 64.0),
                ParamSpec::color("color_a", "Color A", [0.10, 0.11, 0.14, 1.0]),
                ParamSpec::color("color_b", "Color B", [0.88, 0.90, 0.94, 1.0]),
            ],
        },
        NodeKind::BrickTile => NodeSpec {
            kind,
            title: "Brick Tile",
            category: NodeCategory::Generator,
            description: "Staggered masonry/tile layout with mortar gap and bevel.",
            inputs: vec![],
            outputs: vec![SocketDesc::new("Height", SocketType::Mask), SocketDesc::new("Image", SocketType::Image)],
            params: vec![
                ParamSpec::float("rows", "Rows", 6.0, 1.0, 32.0),
                ParamSpec::float("cols", "Columns", 3.0, 1.0, 32.0),
                ParamSpec::float("mortar", "Mortar", 0.06, 0.005, 0.3),
                ParamSpec::float("stagger", "Row Shift", 0.5, 0.0, 1.0),
            ],
        },
        NodeKind::TruchetTiles => NodeSpec {
            kind,
            title: "Truchet Tiles",
            category: NodeCategory::Generator,
            description: "Interlocking quarter-arc Truchet maze tiles.",
            inputs: vec![SocketDesc::new("Phase", SocketType::Scalar)],
            outputs: vec![SocketDesc::new("Pattern", SocketType::Mask), SocketDesc::new("Image", SocketType::Image)],
            params: vec![
                ParamSpec::float("scale", "Scale", 6.0, 1.0, 32.0),
                ParamSpec::float("thickness", "Line Width", 0.18, 0.02, 0.45),
                ParamSpec::float("seed", "Seed", 5.0, 0.0, 999.0),
            ],
        },
        NodeKind::ReactionDiffusion => NodeSpec {
            kind,
            title: "Reaction Diffusion",
            category: NodeCategory::Generator,
            description: "Gray-Scott organic coral, labyrinth, and mitosis Turing patterns.",
            inputs: vec![SocketDesc::new("Seed Mask", SocketType::Mask)],
            outputs: vec![SocketDesc::new("Pattern", SocketType::Mask), SocketDesc::new("Image", SocketType::Image)],
            params: vec![
                ParamSpec::float("feed", "Feed Rate", 0.037, 0.01, 0.09),
                ParamSpec::float("kill", "Kill Rate", 0.060, 0.03, 0.075),
                ParamSpec::int("steps", "Iterations", 48, 8, 160),
                ParamSpec::float("seed", "Seed", 3.0, 0.0, 999.0),
            ],
        },
        NodeKind::CurlFluidAdvect => NodeSpec {
            kind,
            title: "Curl Fluid Advect",
            category: NodeCategory::Generator,
            description: "Divergence-free 2D curl-noise fluid advection of an image or noise.",
            inputs: vec![SocketDesc::new("Source", SocketType::Image), SocketDesc::new("Phase", SocketType::Scalar)],
            outputs: vec![SocketDesc::new("Image", SocketType::Image), SocketDesc::new("Flow", SocketType::Mask)],
            params: vec![
                ParamSpec::float("scale", "Curl Scale", 3.5, 0.5, 24.0),
                ParamSpec::float("strength", "Advect", 0.16, 0.0, 1.0),
                ParamSpec::int("steps", "Substeps", 3, 1, 8),
            ],
        },
        NodeKind::AudioFftBand => NodeSpec {
            kind,
            title: "Audio FFT Band",
            category: NodeCategory::Generator,
            description: "Extracts live sub-bass, bass, mid, treble, or beat pulse into scalars.",
            inputs: vec![],
            outputs: vec![SocketDesc::new("Level", SocketType::Scalar), SocketDesc::new("Spectrum", SocketType::AudioFft)],
            params: vec![
                ParamSpec::choice("band", "Band", "bass", &["sub_bass", "bass", "low_mid", "mid", "high_mid", "treble", "energy", "beat"]),
                ParamSpec::float("gain", "Gain", 1.25, 0.0, 4.0),
                ParamSpec::float("bias", "Bias", 0.0, -1.0, 1.0),
            ],
        },
        NodeKind::TimeDrive => NodeSpec {
            kind,
            title: "Time Drive",
            category: NodeCategory::Generator,
            description: "Animated timeline clock outputting linear phase and oscillating wave.",
            inputs: vec![],
            outputs: vec![SocketDesc::new("Phase", SocketType::Scalar), SocketDesc::new("Wave", SocketType::Scalar)],
            params: vec![
                ParamSpec::float("speed", "Speed", 1.0, -8.0, 8.0),
                ParamSpec::float("offset", "Offset", 0.0, -10.0, 10.0),
            ],
        },
        _ => NodeSpec {
            kind: NodeKind::RadialWave,
            title: "Radial Wave",
            category: NodeCategory::Generator,
            description: "Concentric harmonic ripples and holographic scan rings.",
            inputs: vec![SocketDesc::new("Phase", SocketType::Scalar)],
            outputs: vec![SocketDesc::new("Wave", SocketType::Mask), SocketDesc::new("Image", SocketType::Image)],
            params: vec![
                ParamSpec::float("frequency", "Frequency", 12.0, 1.0, 64.0),
                ParamSpec::float("decay", "Falloff", 0.6, 0.0, 4.0),
                ParamSpec::float("center_x", "Center X", 0.5, 0.0, 1.0),
                ParamSpec::float("center_y", "Center Y", 0.5, 0.0, 1.0),
            ],
        },
    }
}

fn sdf_spec(kind: NodeKind) -> NodeSpec {
    match kind {
        NodeKind::SdfCircle => NodeSpec {
            kind,
            title: "SDF Circle",
            category: NodeCategory::Sdf,
            description: "Exact 2D signed distance field for a circle.",
            inputs: vec![SocketDesc::new("Radius Mod", SocketType::Scalar)],
            outputs: vec![SocketDesc::new("SDF", SocketType::Sdf), SocketDesc::new("Mask", SocketType::Mask)],
            params: vec![
                ParamSpec::float("radius", "Radius", 0.30, 0.02, 0.8),
                ParamSpec::float("center_x", "Center X", 0.5, 0.0, 1.0),
                ParamSpec::float("center_y", "Center Y", 0.5, 0.0, 1.0),
            ],
        },
        NodeKind::SdfBox => NodeSpec {
            kind,
            title: "SDF Box",
            category: NodeCategory::Sdf,
            description: "Exact 2D rounded rectangle signed distance field.",
            inputs: vec![],
            outputs: vec![SocketDesc::new("SDF", SocketType::Sdf), SocketDesc::new("Mask", SocketType::Mask)],
            params: vec![
                ParamSpec::float("width", "Width", 0.45, 0.02, 1.0),
                ParamSpec::float("height", "Height", 0.35, 0.02, 1.0),
                ParamSpec::float("corner", "Corner Radius", 0.04, 0.0, 0.3),
                ParamSpec::float("center_x", "Center X", 0.5, 0.0, 1.0),
                ParamSpec::float("center_y", "Center Y", 0.5, 0.0, 1.0),
            ],
        },
        NodeKind::SdfStar => NodeSpec {
            kind,
            title: "SDF Star",
            category: NodeCategory::Sdf,
            description: "Parametric N-pointed star signed distance field.",
            inputs: vec![SocketDesc::new("Angle", SocketType::Scalar)],
            outputs: vec![SocketDesc::new("SDF", SocketType::Sdf), SocketDesc::new("Mask", SocketType::Mask)],
            params: vec![
                ParamSpec::int("points", "Points", 5, 3, 16),
                ParamSpec::float("outer_radius", "Outer R", 0.34, 0.05, 0.8),
                ParamSpec::float("inner_ratio", "Inner Ratio", 0.46, 0.15, 0.95),
                ParamSpec::float("center_x", "Center X", 0.5, 0.0, 1.0),
                ParamSpec::float("center_y", "Center Y", 0.5, 0.0, 1.0),
            ],
        },
        NodeKind::SdfRing => NodeSpec {
            kind,
            title: "SDF Ring",
            category: NodeCategory::Sdf,
            description: "Hollow circular ring / annulus signed distance field.",
            inputs: vec![SocketDesc::new("Radius Mod", SocketType::Scalar)],
            outputs: vec![SocketDesc::new("SDF", SocketType::Sdf), SocketDesc::new("Mask", SocketType::Mask)],
            params: vec![
                ParamSpec::float("radius", "Radius", 0.32, 0.05, 0.8),
                ParamSpec::float("thickness", "Thickness", 0.05, 0.005, 0.25),
                ParamSpec::float("center_x", "Center X", 0.5, 0.0, 1.0),
                ParamSpec::float("center_y", "Center Y", 0.5, 0.0, 1.0),
            ],
        },
        _ => NodeSpec {
            kind: NodeKind::SdfBoolean,
            title: "SDF Boolean",
            category: NodeCategory::Sdf,
            description: "Combines two SDFs via Union, Subtract, Intersect, or SmoothMin.",
            inputs: vec![SocketDesc::new("A", SocketType::Sdf), SocketDesc::new("B", SocketType::Sdf)],
            outputs: vec![SocketDesc::new("SDF", SocketType::Sdf), SocketDesc::new("Mask", SocketType::Mask)],
            params: vec![
                ParamSpec::choice("op", "Operation", "smooth_min", &["union", "subtract", "intersect", "smooth_min"]),
                ParamSpec::float("smoothness", "Smooth K", 0.06, 0.001, 0.4),
            ],
        },
    }
}

fn filter_spec(kind: NodeKind) -> NodeSpec {
    match kind {
        NodeKind::ColorRamp => NodeSpec {
            kind,
            title: "Color Ramp",
            category: NodeCategory::MathColor,
            description: "Maps grayscale height/mask luminance through a multi-stop color gradient.",
            inputs: vec![SocketDesc::new("Factor", SocketType::Mask)],
            outputs: vec![SocketDesc::new("Image", SocketType::Image)],
            params: vec![ParamSpec::ramp("stops", "Gradient Stops", default_ramp_stops())],
        },
        NodeKind::Levels => NodeSpec {
            kind,
            title: "Levels",
            category: NodeCategory::MathColor,
            description: "Remaps black point, white point, and midtone gamma.",
            inputs: vec![SocketDesc::new("Input", SocketType::Image)],
            outputs: vec![SocketDesc::new("Image", SocketType::Image), SocketDesc::new("Mask", SocketType::Mask)],
            params: vec![
                ParamSpec::float("in_black", "In Black", 0.05, 0.0, 0.95),
                ParamSpec::float("in_white", "In White", 0.95, 0.05, 1.0),
                ParamSpec::float("gamma", "Gamma", 1.0, 0.15, 4.0),
            ],
        },
        NodeKind::HsvAdjust => NodeSpec {
            kind,
            title: "HSV Adjust",
            category: NodeCategory::MathColor,
            description: "Rotates hue and scales saturation and value brightness.",
            inputs: vec![SocketDesc::new("Image", SocketType::Image), SocketDesc::new("Hue Mod", SocketType::Scalar)],
            outputs: vec![SocketDesc::new("Image", SocketType::Image)],
            params: vec![
                ParamSpec::float("hue_shift", "Hue Shift", 0.0, -1.0, 1.0),
                ParamSpec::float("saturation", "Saturation", 1.15, 0.0, 3.0),
                ParamSpec::float("value", "Value", 1.0, 0.0, 3.0),
            ],
        },
        NodeKind::Blend => NodeSpec {
            kind,
            title: "Blend",
            category: NodeCategory::Filter,
            description: "Composites Base + Top with Normal/Add/Multiply/Screen/Overlay/SoftLight/Difference.",
            inputs: vec![
                SocketDesc::new("Base", SocketType::Image),
                SocketDesc::new("Top", SocketType::Image),
                SocketDesc::new("Mask", SocketType::Mask),
            ],
            outputs: vec![SocketDesc::new("Image", SocketType::Image)],
            params: vec![
                ParamSpec::choice("mode", "Mode", "overlay", &["normal", "add", "multiply", "screen", "overlay", "soft_light", "difference"]),
                ParamSpec::float("opacity", "Opacity", 0.75, 0.0, 1.0),
            ],
        },
        NodeKind::MathOp => NodeSpec {
            kind,
            title: "Math Op",
            category: NodeCategory::MathColor,
            description: "Scalar or mask arithmetic & wave math (Add, Mul, Pow, Sin, Smoothstep).",
            inputs: vec![SocketDesc::new("A", SocketType::Scalar), SocketDesc::new("B", SocketType::Scalar)],
            outputs: vec![SocketDesc::new("Result", SocketType::Scalar)],
            params: vec![
                ParamSpec::choice("op", "Op", "mul", &["add", "sub", "mul", "div", "pow", "sin", "cos", "abs", "fract", "smoothstep"]),
                ParamSpec::float("b_default", "B Value", 1.0, -16.0, 16.0),
            ],
        },
        NodeKind::NormalFromHeight => NodeSpec {
            kind,
            title: "Normal From Height",
            category: NodeCategory::Filter,
            description: "Sobel-gradient tangent-space PBR Normal map from any height field.",
            inputs: vec![SocketDesc::new("Height", SocketType::Mask)],
            outputs: vec![SocketDesc::new("Normal", SocketType::Image)],
            params: vec![
                ParamSpec::float("strength", "Strength", 3.0, 0.1, 20.0),
                ParamSpec::bool_param("invert_y", "Flip Y (DX)", false),
            ],
        },
        NodeKind::AmbientOcclusionFromHeight => NodeSpec {
            kind,
            title: "AO From Height",
            category: NodeCategory::Filter,
            description: "Multi-angle horizon-based Ambient Occlusion cavity map from height.",
            inputs: vec![SocketDesc::new("Height", SocketType::Mask)],
            outputs: vec![SocketDesc::new("AO", SocketType::Mask), SocketDesc::new("Image", SocketType::Image)],
            params: vec![
                ParamSpec::float("radius", "Radius (px)", 6.0, 1.0, 24.0),
                ParamSpec::float("intensity", "Intensity", 1.4, 0.1, 4.0),
            ],
        },
        NodeKind::EdgeDetectSobel => NodeSpec {
            kind,
            title: "Edge Detect Sobel",
            category: NodeCategory::Filter,
            description: "Crisp Sobel gradient magnitude contour detector.",
            inputs: vec![SocketDesc::new("Image", SocketType::Image)],
            outputs: vec![SocketDesc::new("Edges", SocketType::Mask), SocketDesc::new("Image", SocketType::Image)],
            params: vec![
                ParamSpec::float("gain", "Gain", 2.2, 0.1, 10.0),
                ParamSpec::float("threshold", "Threshold", 0.08, 0.0, 0.9),
            ],
        },
        _ => NodeSpec {
            kind: NodeKind::SeparableBlur,
            title: "Separable Blur",
            category: NodeCategory::Filter,
            description: "Fast O(N) horizontal+vertical Gaussian-weighted separable blur.",
            inputs: vec![SocketDesc::new("Image", SocketType::Image)],
            outputs: vec![SocketDesc::new("Image", SocketType::Image)],
            params: vec![ParamSpec::int("radius", "Radius (px)", 4, 0, 32)],
        },
    }
}

fn transform_spec(kind: NodeKind) -> NodeSpec {
    match kind {
        NodeKind::DomainWarp => NodeSpec {
            kind,
            title: "Domain Warp",
            category: NodeCategory::Transform,
            description: "Warps UVs using an input field or internal FBM noise for liquid turbulence.",
            inputs: vec![
                SocketDesc::new("Image", SocketType::Image),
                SocketDesc::new("Warp Field", SocketType::Mask),
                SocketDesc::new("Phase", SocketType::Scalar),
            ],
            outputs: vec![SocketDesc::new("Image", SocketType::Image)],
            params: vec![
                ParamSpec::float("strength", "Strength", 0.14, 0.0, 1.0),
                ParamSpec::float("frequency", "Warp Freq", 3.5, 0.25, 24.0),
            ],
        },
        NodeKind::Displace => NodeSpec {
            kind,
            title: "Displace",
            category: NodeCategory::Transform,
            description: "Directional X/Y UV displacement driven by a height/mask map.",
            inputs: vec![SocketDesc::new("Image", SocketType::Image), SocketDesc::new("Height", SocketType::Mask)],
            outputs: vec![SocketDesc::new("Image", SocketType::Image)],
            params: vec![
                ParamSpec::float("amount_x", "Offset X", 0.08, -0.5, 0.5),
                ParamSpec::float("amount_y", "Offset Y", 0.03, -0.5, 0.5),
            ],
        },
        NodeKind::KaleidoscopeMirror => NodeSpec {
            kind,
            title: "Kaleidoscope Mirror",
            category: NodeCategory::Transform,
            description: "Polar N-fold mirror symmetry with animated rotation.",
            inputs: vec![SocketDesc::new("Image", SocketType::Image), SocketDesc::new("Angle", SocketType::Scalar)],
            outputs: vec![SocketDesc::new("Image", SocketType::Image)],
            params: vec![
                ParamSpec::int("segments", "Segments", 8, 2, 24),
                ParamSpec::float("rotation", "Rotation", 0.0, -3.14, 3.14),
                ParamSpec::float("zoom", "Zoom", 1.0, 0.2, 4.0),
            ],
        },
        NodeKind::TileRepeat => NodeSpec {
            kind,
            title: "Tile Repeat",
            category: NodeCategory::Transform,
            description: "Seamless UV tiling with optional alternating mirror flip.",
            inputs: vec![SocketDesc::new("Image", SocketType::Image)],
            outputs: vec![SocketDesc::new("Image", SocketType::Image)],
            params: vec![
                ParamSpec::float("repeat_x", "Repeat X", 3.0, 1.0, 16.0),
                ParamSpec::float("repeat_y", "Repeat Y", 3.0, 1.0, 16.0),
                ParamSpec::bool_param("mirror", "Mirror Seam", false),
            ],
        },
        NodeKind::Pixelate => NodeSpec {
            kind,
            title: "Pixelate",
            category: NodeCategory::Transform,
            description: "Retro quantized mosaic grid sampling.",
            inputs: vec![SocketDesc::new("Image", SocketType::Image)],
            outputs: vec![SocketDesc::new("Image", SocketType::Image)],
            params: vec![ParamSpec::float("cells", "Grid Cells", 40.0, 4.0, 256.0)],
        },
        NodeKind::ChromaticSplit => NodeSpec {
            kind,
            title: "Chromatic Split",
            category: NodeCategory::Transform,
            description: "Radial/directional RGB channel aberration dispersion.",
            inputs: vec![SocketDesc::new("Image", SocketType::Image), SocketDesc::new("Amount Mod", SocketType::Scalar)],
            outputs: vec![SocketDesc::new("Image", SocketType::Image)],
            params: vec![
                ParamSpec::float("amount", "Dispersion", 0.015, 0.0, 0.12),
                ParamSpec::float("angle", "Angle (deg)", 0.0, -180.0, 180.0),
            ],
        },
        NodeKind::HalftonePattern => NodeSpec {
            kind,
            title: "Halftone Pattern",
            category: NodeCategory::Transform,
            description: "Comic/print rotated screen dot halftone rasterizer.",
            inputs: vec![SocketDesc::new("Image", SocketType::Image)],
            outputs: vec![SocketDesc::new("Image", SocketType::Image), SocketDesc::new("Mask", SocketType::Mask)],
            params: vec![
                ParamSpec::float("frequency", "Dot Density", 36.0, 6.0, 128.0),
                ParamSpec::float("angle", "Screen Angle", 30.0, -90.0, 90.0),
                ParamSpec::color("ink", "Ink Color", [0.06, 0.07, 0.10, 1.0]),
                ParamSpec::color("paper", "Paper Color", [0.95, 0.92, 0.84, 1.0]),
            ],
        },
        NodeKind::FeedbackTrail => NodeSpec {
            kind,
            title: "Feedback Trail",
            category: NodeCategory::Transform,
            description: "Recursive zoomed/rotated echo echo-trail glow.",
            inputs: vec![SocketDesc::new("Image", SocketType::Image), SocketDesc::new("Pulse", SocketType::Scalar)],
            outputs: vec![SocketDesc::new("Image", SocketType::Image)],
            params: vec![
                ParamSpec::float("decay", "Decay", 0.72, 0.1, 0.96),
                ParamSpec::float("zoom", "Step Zoom", 1.04, 0.9, 1.2),
                ParamSpec::int("echoes", "Echoes", 5, 1, 10),
            ],
        },
        _ => NodeSpec {
            kind: NodeKind::Reroute,
            title: "Reroute",
            category: NodeCategory::Transform,
            description: "Clean pass-through wire junction dot for tidy graphs.",
            inputs: vec![SocketDesc::new("In", SocketType::Image)],
            outputs: vec![SocketDesc::new("Out", SocketType::Image)],
            params: vec![],
        },
    }
}

fn output_spec(kind: NodeKind) -> NodeSpec {
    match kind {
        NodeKind::ImageOutput => NodeSpec {
            kind,
            title: "Image Output",
            category: NodeCategory::Output,
            description: "Final 2D RGBA texture output for viewport, export, and studio bridge.",
            inputs: vec![SocketDesc::new("Color", SocketType::Image), SocketDesc::new("Alpha", SocketType::Mask)],
            outputs: vec![SocketDesc::new("Final", SocketType::Image)],
            params: vec![ParamSpec::float("exposure", "Exposure", 1.0, 0.1, 4.0)],
        },
        NodeKind::PbrMaterialOutput => NodeSpec {
            kind,
            title: "PBR Material Output",
            category: NodeCategory::Output,
            description: "Exports 4 synchronized PBR maps: Albedo, Normal, Roughness, and Height.",
            inputs: vec![
                SocketDesc::new("Albedo", SocketType::Image),
                SocketDesc::new("Normal", SocketType::Image),
                SocketDesc::new("Roughness", SocketType::Mask),
                SocketDesc::new("Height", SocketType::Mask),
            ],
            outputs: vec![SocketDesc::new("Preview", SocketType::Image)],
            params: vec![
                ParamSpec::float("metallic", "Metallic", 0.15, 0.0, 1.0),
                ParamSpec::float("default_roughness", "Base Roughness", 0.45, 0.02, 1.0),
            ],
        },
        _ => NodeSpec {
            kind: NodeKind::WgslShaderOutput,
            title: "WGSL Shader Output",
            category: NodeCategory::Output,
            description: "Compiles the upstream DAG directly into a live hot-reloading CoCut WGSL Mod.",
            inputs: vec![SocketDesc::new("Color", SocketType::Image)],
            outputs: vec![SocketDesc::new("Shader Preview", SocketType::Image)],
            params: vec![ParamSpec::float("mix_source", "Mix Source Frame", 0.0, 0.0, 1.0)],
        },
    }
}

/// One node instance stored in [`NodeGraph`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeData {
    pub id: NodeId,
    pub kind: NodeKind,
    pub title: String,
    pub position: [f32; 2],
    #[serde(default)]
    pub collapsed: bool,
    #[serde(default = "default_true")]
    pub preview_enabled: bool,
    #[serde(default)]
    pub params: BTreeMap<String, ParamValue>,
}

const fn default_true() -> bool {
    true
}

impl NodeData {
    /// Construct a new node populated with all default parameter values from its [`NodeSpec`].
    pub fn new(id: NodeId, kind: NodeKind, position: [f32; 2]) -> Self {
        let spec = kind.spec();
        let mut params = BTreeMap::new();
        for p in spec.params {
            params.insert(p.key.to_string(), p.default);
        }
        Self {
            id,
            kind,
            title: spec.title.to_string(),
            position,
            collapsed: false,
            preview_enabled: kind.supports_inline_preview(),
            params,
        }
    }

    /// Deterministic hash of this node's kind and all parameter values.
    pub fn param_hash(&self) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for b in self.kind.slug().as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        for (k, v) in &self.params {
            for b in k.as_bytes() {
                h ^= *b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            v.hash_into(&mut h);
        }
        h
    }
}

/// Directed typed connection between an upstream output socket and a downstream input socket.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Connection {
    pub from_node: NodeId,
    pub from_socket: usize,
    pub to_node: NodeId,
    pub to_socket: usize,
}

/// Visual Backdrop Group Frame organizing related nodes on the canvas.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BackdropFrame {
    pub id: BackdropId,
    pub title: String,
    pub pos: [f32; 2],
    pub size: [f32; 2],
    pub color: [u8; 4],
}

/// Errors returned by graph topology, connection, or evaluation operations.
#[derive(Debug, Error)]
pub enum GraphError {
    #[error("node {0} not found in graph")]
    NodeNotFound(u64),
    #[error("socket index {socket} out of range on node {node}")]
    InvalidSocket { node: u64, socket: usize },
    #[error("incompatible socket coercion: {from} -> {to}")]
    IncompatibleSocket { from: &'static str, to: &'static str },
    #[error("connection rejected: would introduce a cycle in the DAG")]
    CycleDetected,
    #[error("parameter `{key}` not found or wrong type on node {node}")]
    InvalidParam { node: u64, key: String },
    #[error("graph contains no evaluatable nodes")]
    EmptyGraph,
    #[error("I/O error while exporting: {0}")]
    Io(String),
}

/// Complete serializable procedural DAG document.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NodeGraph {
    pub name: String,
    pub nodes: BTreeMap<NodeId, NodeData>,
    pub connections: Vec<Connection>,
    #[serde(default)]
    pub backdrops: Vec<BackdropFrame>,
    next_node_id: u64,
    next_backdrop_id: u64,
    #[serde(default)]
    pub revision: u64,
}

impl Default for NodeGraph {
    fn default() -> Self {
        Self::new("Untitled NodeLab")
    }
}

impl NodeGraph {
    /// Create a fresh empty graph.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            nodes: BTreeMap::new(),
            connections: Vec::new(),
            backdrops: Vec::new(),
            next_node_id: 1,
            next_backdrop_id: 1,
            revision: 1,
        }
    }

    /// Add a node at canvas coordinates `position` and return its [`NodeId`].
    pub fn add_node(&mut self, kind: NodeKind, position: [f32; 2]) -> NodeId {
        let id = NodeId(self.next_node_id);
        self.next_node_id = self.next_node_id.saturating_add(1);
        self.nodes.insert(id, NodeData::new(id, kind, position));
        self.revision = self.revision.saturating_add(1);
        id
    }

    /// Remove a node and all incident wires.
    pub fn remove_node(&mut self, id: NodeId) -> bool {
        if self.nodes.remove(&id).is_none() {
            return false;
        }
        self.connections.retain(|c| c.from_node != id && c.to_node != id);
        self.revision = self.revision.saturating_add(1);
        true
    }

    /// Add a labeled backdrop group frame behind related nodes.
    pub fn add_backdrop(&mut self, title: impl Into<String>, pos: [f32; 2], size: [f32; 2], color: [u8; 4]) -> BackdropId {
        let id = BackdropId(self.next_backdrop_id);
        self.next_backdrop_id = self.next_backdrop_id.saturating_add(1);
        self.backdrops.push(BackdropFrame { id, title: title.into(), pos, size, color });
        self.revision = self.revision.saturating_add(1);
        id
    }

    /// Connect an output socket to an input socket with type coercion & cycle rejection.
    pub fn connect(
        &mut self,
        from_node: NodeId,
        from_socket: usize,
        to_node: NodeId,
        to_socket: usize,
    ) -> Result<(), GraphError> {
        if from_node == to_node {
            return Err(GraphError::CycleDetected);
        }
        let src = self.nodes.get(&from_node).ok_or(GraphError::NodeNotFound(from_node.0))?;
        let dst = self.nodes.get(&to_node).ok_or(GraphError::NodeNotFound(to_node.0))?;
        let src_spec = src.kind.spec();
        let dst_spec = dst.kind.spec();
        let src_sock = src_spec
            .outputs
            .get(from_socket)
            .ok_or(GraphError::InvalidSocket { node: from_node.0, socket: from_socket })?;
        let dst_sock = dst_spec
            .inputs
            .get(to_socket)
            .ok_or(GraphError::InvalidSocket { node: to_node.0, socket: to_socket })?;
        if !SocketType::can_coerce(src_sock.kind, dst_sock.kind) {
            return Err(GraphError::IncompatibleSocket { from: src_sock.kind.label(), to: dst_sock.kind.label() });
        }

        // Check whether adding edge `from_node -> to_node` creates a cycle (i.e. `from_node` is reachable from `to_node`).
        if self.is_reachable(to_node, from_node) {
            return Err(GraphError::CycleDetected);
        }

        // Single-wire per input socket: replace any existing connection on `(to_node, to_socket)`.
        self.connections.retain(|c| !(c.to_node == to_node && c.to_socket == to_socket));
        self.connections.push(Connection { from_node, from_socket, to_node, to_socket });
        self.revision = self.revision.saturating_add(1);
        Ok(())
    }

    /// Disconnect whatever wire feeds `(to_node, to_socket)`.
    pub fn disconnect_input(&mut self, to_node: NodeId, to_socket: usize) -> bool {
        let before = self.connections.len();
        self.connections.retain(|c| !(c.to_node == to_node && c.to_socket == to_socket));
        let changed = self.connections.len() != before;
        if changed {
            self.revision = self.revision.saturating_add(1);
        }
        changed
    }

    /// Disconnect a wire by index.
    pub fn disconnect_index(&mut self, index: usize) -> bool {
        if index < self.connections.len() {
            self.connections.remove(index);
            self.revision = self.revision.saturating_add(1);
            true
        } else {
            false
        }
    }

    /// Update a typed parameter on `node_id`. Returns `true` if the value changed.
    pub fn set_param(&mut self, node_id: NodeId, key: &str, value: ParamValue) -> Result<bool, GraphError> {
        let node = self.nodes.get_mut(&node_id).ok_or(GraphError::NodeNotFound(node_id.0))?;
        let changed = node.params.get(key) != Some(&value);
        node.params.insert(key.to_string(), value);
        if changed {
            self.revision = self.revision.saturating_add(1);
        }
        Ok(changed)
    }

    /// Update a parameter from untyped JSON matching the node's declared [`ParamSpec`].
    pub fn set_param_json(&mut self, node_id: NodeId, key: &str, raw: &serde_json::Value) -> Result<bool, GraphError> {
        let node = self.nodes.get(&node_id).ok_or(GraphError::NodeNotFound(node_id.0))?;
        let existing = node
            .params
            .get(key)
            .cloned()
            .ok_or_else(|| GraphError::InvalidParam { node: node_id.0, key: key.to_string() })?;
        let coerced = existing
            .from_json_like(raw)
            .ok_or_else(|| GraphError::InvalidParam { node: node_id.0, key: key.to_string() })?;
        self.set_param(node_id, key, coerced)
    }

    /// Check reachability `start ->* target` via BFS for cycle prevention.
    pub fn is_reachable(&self, start: NodeId, target: NodeId) -> bool {
        let mut visited = BTreeSet::new();
        let mut queue = VecDeque::new();
        visited.insert(start);
        queue.push_back(start);
        while let Some(curr) = queue.pop_front() {
            if curr == target {
                return true;
            }
            for c in &self.connections {
                if c.from_node == curr && visited.insert(c.to_node) {
                    queue.push_back(c.to_node);
                }
            }
        }
        false
    }

    /// Collect `start` and all topological downstream descendants for minimal dirty invalidation.
    pub fn downstream_nodes(&self, start: NodeId) -> BTreeSet<NodeId> {
        let mut out = BTreeSet::new();
        let mut queue = VecDeque::new();
        out.insert(start);
        queue.push_back(start);
        while let Some(curr) = queue.pop_front() {
            for c in &self.connections {
                if c.from_node == curr && out.insert(c.to_node) {
                    queue.push_back(c.to_node);
                }
            }
        }
        out
    }

    /// Compute a deterministic Kahn topological order across all nodes in the DAG.
    pub fn topological_order(&self) -> Result<Vec<NodeId>, GraphError> {
        let mut indegree: BTreeMap<NodeId, usize> = self.nodes.keys().map(|&id| (id, 0)).collect();
        let mut outgoing: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
        for c in &self.connections {
            if indegree.contains_key(&c.from_node) && indegree.contains_key(&c.to_node) {
                outgoing.entry(c.from_node).or_default().push(c.to_node);
                if let Some(deg) = indegree.get_mut(&c.to_node) {
                    *deg = deg.saturating_add(1);
                }
            }
        }

        let mut ready: BTreeSet<NodeId> = indegree
            .iter()
            .filter_map(|(&id, &deg)| (deg == 0).then_some(id))
            .collect();
        let mut order = Vec::with_capacity(self.nodes.len());

        while let Some(id) = ready.pop_first() {
            order.push(id);
            if let Some(children) = outgoing.get(&id) {
                for &child in children {
                    if let Some(deg) = indegree.get_mut(&child) {
                        *deg = deg.saturating_sub(1);
                        if *deg == 0 {
                            ready.insert(child);
                        }
                    }
                }
            }
        }

        if order.len() != self.nodes.len() {
            return Err(GraphError::CycleDetected);
        }
        Ok(order)
    }

    /// Find the primary output node (`ImageOutput` -> `PbrMaterialOutput` -> `WgslShaderOutput` -> last node).
    pub fn primary_output_node(&self) -> Option<NodeId> {
        self.find_kind(NodeKind::ImageOutput)
            .or_else(|| self.find_kind(NodeKind::PbrMaterialOutput))
            .or_else(|| self.find_kind(NodeKind::WgslShaderOutput))
            .or_else(|| self.nodes.keys().next_back().copied())
    }

    /// Find the first `PbrMaterialOutput` node if present.
    pub fn pbr_output_node(&self) -> Option<NodeId> {
        self.find_kind(NodeKind::PbrMaterialOutput)
    }

    /// Find the preferred shader output node (`WgslShaderOutput` -> primary output).
    pub fn wgsl_output_node(&self) -> Option<NodeId> {
        self.find_kind(NodeKind::WgslShaderOutput).or_else(|| self.primary_output_node())
    }

    /// Return the connection feeding `(node_id, input_socket)`, if any.
    pub fn incoming_connection(&self, node_id: NodeId, input_socket: usize) -> Option<Connection> {
        self.connections
            .iter()
            .copied()
            .find(|c| c.to_node == node_id && c.to_socket == input_socket)
    }

    fn find_kind(&self, kind: NodeKind) -> Option<NodeId> {
        self.nodes.values().find(|n| n.kind == kind).map(|n| n.id)
    }
}

/// Statistics returned by each incremental DAG evaluation pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EvalStats {
    pub total_nodes: usize,
    pub nodes_evaluated: usize,
    pub cache_hits: usize,
    pub width: u32,
    pub height: u32,
    pub elapsed_ms: f64,
}

/// Result of evaluating a [`NodeGraph`].
#[derive(Clone, Debug)]
pub struct EvalOutput {
    pub image: Arc<ImageBuffer>,
    pub pbr: Option<PbrMaterialMaps>,
    pub stats: EvalStats,
}

#[derive(Clone, Debug)]
struct CachedNode {
    signature: u64,
    outputs: Vec<SocketValue>,
    thumbnail: Option<(u32, u32, Vec<u8>)>,
}

/// Adaptive resolution controller: drops to 128/256px while dragging and settles to 512/1024px.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveResolution {
    pub quality: PreviewQuality,
    pub low_spec: bool,
    pub is_dragging: bool,
}

impl Default for AdaptiveResolution {
    fn default() -> Self {
        Self { quality: PreviewQuality::AutoAdaptive, low_spec: true, is_dragging: false }
    }
}

impl AdaptiveResolution {
    pub const fn current_side(&self) -> u32 {
        self.quality.resolve_side(self.is_dragging, self.low_spec)
    }
}

/// Dirty-caching incremental evaluator for [`NodeGraph`].
#[derive(Clone, Debug, Default)]
pub struct GraphEvaluator {
    cache: BTreeMap<NodeId, CachedNode>,
    explicitly_dirty: BTreeSet<NodeId>,
    last_stats: EvalStats,
}

impl GraphEvaluator {
    pub fn new() -> Self {
        Self::default()
    }

    /// Mark `node_id` and all its topological downstream nodes dirty so upstream nodes stay cached.
    pub fn mark_dirty_from(&mut self, graph: &NodeGraph, node_id: NodeId) {
        for id in graph.downstream_nodes(node_id) {
            self.explicitly_dirty.insert(id);
        }
    }

    /// Clear all cached buffers (called on `TrimCaches` or graph swap).
    pub fn clear_cache(&mut self) {
        self.cache.clear();
        self.explicitly_dirty.clear();
    }

    /// Evict oldest cache entries beyond `max_entries` to bound RAM on weak laptops.
    pub fn trim_cache(&mut self, max_entries: usize) {
        while self.cache.len() > max_entries {
            if let Some(&first_key) = self.cache.keys().next() {
                self.cache.remove(&first_key);
            } else {
                break;
            }
        }
    }

    /// Statistics from the most recent evaluation pass.
    pub const fn last_stats(&self) -> EvalStats {
        self.last_stats
    }

    /// Fetch or lazily build a 64×64 RGBA8 inline thumbnail for `node_id` from the cache.
    pub fn node_thumbnail(&mut self, node_id: NodeId, side: u32) -> Option<(u32, u32, Vec<u8>)> {
        let entry = self.cache.get_mut(&node_id)?;
        if let Some((w, h, ref bytes)) = entry.thumbnail
            && w == side
            && h == side
        {
            return Some((w, h, bytes.clone()));
        }
        let first = entry.outputs.first()?;
        let thumb = match first {
            SocketValue::Image(img) => img.downscale_thumbnail(side),
            SocketValue::Mask(mask) => mask.to_image().downscale_thumbnail(side),
            SocketValue::Sdf(sdf) => sdf.sdf_to_mask(0.015).to_image().downscale_thumbnail(side),
            SocketValue::Color(c) => ImageBuffer::new_filled(side, side, *c).downscale_thumbnail(side),
            _ => return None,
        };
        entry.thumbnail = Some(thumb.clone());
        Some(thumb)
    }

    /// Incrementally evaluate the entire DAG, skipping every clean upstream node whose
    /// parameter + upstream signature has not changed.
    pub fn evaluate(&mut self, graph: &NodeGraph, ctx: EvalContext) -> Result<EvalOutput, GraphError> {
        let start = Instant::now();
        if graph.nodes.is_empty() {
            return Err(GraphError::EmptyGraph);
        }
        let order = graph.topological_order()?;
        // Prune cache entries for deleted nodes.
        self.cache.retain(|id, _| graph.nodes.contains_key(id));

        let mut evaluated_count = 0usize;
        let mut cache_hits = 0usize;
        let mut node_signatures = BTreeMap::<NodeId, u64>::new();

        for node_id in &order {
            let Some(node) = graph.nodes.get(node_id) else {
                continue;
            };
            let spec = node.kind.spec();
            let sig = compute_node_signature(node, graph, &node_signatures, ctx);
            node_signatures.insert(*node_id, sig);

            let is_clean = !self.explicitly_dirty.contains(node_id)
                && self.cache.get(node_id).is_some_and(|c| c.signature == sig);

            if is_clean {
                cache_hits += 1;
                continue;
            }

            let mut inputs = vec![None; spec.inputs.len()];
            for (slot, dst_sock) in spec.inputs.iter().enumerate() {
                if let Some(conn) = graph.incoming_connection(*node_id, slot)
                    && let Some(upstream) = self.cache.get(&conn.from_node)
                    && let Some(val) = upstream.outputs.get(conn.from_socket)
                {
                    inputs[slot] = Some(val.coerce_to(dst_sock.kind, ctx.width, ctx.height));
                }
            }

            let outputs = evaluate_node(node, &inputs, ctx);
            self.cache.insert(*node_id, CachedNode { signature: sig, outputs, thumbnail: None });
            self.explicitly_dirty.remove(node_id);
            evaluated_count += 1;
        }

        let primary_id = graph.primary_output_node().ok_or(GraphError::EmptyGraph)?;
        let image = self
            .cache
            .get(&primary_id)
            .and_then(|c| c.outputs.first())
            .map(|v| v.as_image(ctx.width, ctx.height))
            .unwrap_or_else(|| Arc::new(ImageBuffer::new_filled(ctx.width, ctx.height, [0.0, 0.0, 0.0, 1.0])));

        let pbr = self.extract_pbr_maps(graph, ctx);
        let stats = EvalStats {
            total_nodes: order.len(),
            nodes_evaluated: evaluated_count,
            cache_hits,
            width: ctx.width,
            height: ctx.height,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        };
        self.last_stats = stats;
        Ok(EvalOutput { image, pbr, stats })
    }

    /// Evaluate and extract the 4 PBR maps (`Albedo`, `Normal`, `Roughness`, `Height`),
    /// synthesizing sensible defaults from the primary output if no `PbrMaterialOutput` exists.
    pub fn evaluate_pbr_maps(&mut self, graph: &NodeGraph, ctx: EvalContext) -> Result<(PbrMaterialMaps, EvalStats), GraphError> {
        let out = self.evaluate(graph, ctx)?;
        if let Some(pbr) = out.pbr {
            return Ok((pbr, out.stats));
        }
        let albedo = out.image;
        let height = Arc::new(albedo.to_mask());
        let normal = crate::nodes::height_to_normal_map(&height, 3.0, false);
        let roughness = MaskBuffer::from_fn_parallel(ctx.width, ctx.height, |x, y, _, _| {
            clamp_finite(0.65 - height.get_clamped(x as i32, y as i32) * 0.35, 0.05, 0.98)
        });
        let maps = PbrMaterialMaps {
            width: ctx.width,
            height: ctx.height,
            albedo_rgba8: albedo.to_rgba8(),
            normal_rgba8: normal.to_rgba8(),
            roughness_rgba8: roughness.to_rgba8(),
            height_rgba8: height.to_rgba8(),
        };
        Ok((maps, out.stats))
    }

    fn extract_pbr_maps(&self, graph: &NodeGraph, ctx: EvalContext) -> Option<PbrMaterialMaps> {
        let pbr_id = graph.pbr_output_node()?;
        let node = graph.nodes.get(&pbr_id)?;
        let base_rough = match node.params.get("default_roughness") {
            Some(ParamValue::Float(v)) => clamp_finite(*v, 0.02, 1.0),
            _ => 0.45,
        };
        let input_val = |slot: usize| -> Option<&SocketValue> {
            let conn = graph.incoming_connection(pbr_id, slot)?;
            self.cache.get(&conn.from_node)?.outputs.get(conn.from_socket)
        };
        let albedo = input_val(0)
            .map(|v| v.as_image(ctx.width, ctx.height))
            .unwrap_or_else(|| Arc::new(ImageBuffer::new_filled(ctx.width, ctx.height, [0.65, 0.65, 0.68, 1.0])));
        let height = input_val(3)
            .map(|v| v.as_mask(ctx.width, ctx.height))
            .unwrap_or_else(|| Arc::new(albedo.to_mask()));
        let normal = input_val(1)
            .map(|v| v.as_image(ctx.width, ctx.height))
            .unwrap_or_else(|| Arc::new(crate::nodes::height_to_normal_map(&height, 3.0, false)));
        let roughness = input_val(2)
            .map(|v| v.as_mask(ctx.width, ctx.height))
            .unwrap_or_else(|| Arc::new(MaskBuffer::new_filled(ctx.width, ctx.height, base_rough)));
        Some(PbrMaterialMaps {
            width: ctx.width,
            height: ctx.height,
            albedo_rgba8: albedo.to_rgba8(),
            normal_rgba8: normal.to_rgba8(),
            roughness_rgba8: roughness.to_rgba8(),
            height_rgba8: height.to_rgba8(),
        })
    }
}

fn compute_node_signature(
    node: &NodeData,
    graph: &NodeGraph,
    upstream_sigs: &BTreeMap<NodeId, u64>,
    ctx: EvalContext,
) -> u64 {
    let mut h = node.param_hash();
    let mix_u64 = |acc: &mut u64, val: u64| {
        for b in val.to_le_bytes() {
            *acc ^= b as u64;
            *acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    mix_u64(&mut h, ((ctx.width as u64) << 32) | (ctx.height as u64));
    mix_u64(&mut h, ctx.seed_offset as u64);

    if node.kind.is_time_or_audio_dependent() {
        let t_bits = sanitize_f32(ctx.time_sec, 0.0).to_bits() as u64;
        mix_u64(&mut h, t_bits);
        mix_u64(&mut h, sanitize_f32(ctx.audio_fft.bass, 0.0).to_bits() as u64);
        mix_u64(&mut h, sanitize_f32(ctx.audio_fft.mid, 0.0).to_bits() as u64);
        mix_u64(&mut h, sanitize_f32(ctx.audio_fft.treble, 0.0).to_bits() as u64);
        mix_u64(&mut h, sanitize_f32(ctx.audio_fft.beat_pulse, 0.0).to_bits() as u64);
    }

    let input_count = node.kind.spec().inputs.len();
    for slot in 0..input_count {
        if let Some(conn) = graph.incoming_connection(node.id, slot) {
            mix_u64(&mut h, (slot as u64).wrapping_add(1));
            mix_u64(&mut h, conn.from_socket as u64);
            mix_u64(&mut h, upstream_sigs.get(&conn.from_node).copied().unwrap_or(0));
        } else {
            mix_u64(&mut h, 0x9e37_79b9_7f4a_7c15 ^ (slot as u64));
        }
    }
    h
}
