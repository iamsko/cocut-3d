//! Studio-level Motion (3D / VFX) engine commands for UI, CLI, control channel, and MCP agents.
//!
//! Registers all 11 pro VFX tools into Motion's command registry:
//! `vfx.extrude3d`, `vfx.particles`, `track.planarCornerPin`, `rig.puppetMesh`,
//! `vfx.opticalHalation`, `template.dataMotion`, `audio.reactiveDriver`, `key.chromaDespill`,
//! `motion.sketchPath`, `vfx.glitchCrt`, and `shape.smartMorph`.

use effectcraft_effects::pro_vfx::audio_reactive::{
    AudioBand, AudioReactiveConfig, VisualizerConfig, VisualizerKind, analyze_audio_reactive, render_audio_visualizer, sample_driver_value,
};
use effectcraft_effects::pro_vfx::chroma_key::{ChromaKeyConfig, GarbageMatte, KeyMode, apply_chroma_key};
use effectcraft_effects::pro_vfx::data_templates::{
    CalloutConfig, ChartKind, DataChartConfig, MapRouteConfig, StatCounterConfig, compute_callout_layout, format_stat_counter, render_callout,
    render_data_chart, render_map_route, render_stat_counter, trim_polyline,
};
use effectcraft_effects::pro_vfx::extrude_3d::{
    BevelProfile, Extrude3dConfig, MaterialPreset, build_extruded_mesh, rasterize_extruded_mesh, star_contour, text_to_contours,
};
use effectcraft_effects::pro_vfx::motion_sketch::{MotionSketchConfig, SketchSample, record_motion_sketch};
use effectcraft_effects::pro_vfx::optical_glow::{OpticalGlowConfig, apply_optical_glow};
use effectcraft_effects::pro_vfx::particles::{ParticleConfig, ParticlePreset, ParticleSystem};
use effectcraft_effects::pro_vfx::planar_tracker::{
    PlanarQuad, PlanarTrackConfig, solve_homography_dlt, track_planar_quad, warp_corner_pin_rgba,
};
use effectcraft_effects::pro_vfx::puppet_mesh::{PuppetDriver, PuppetMesh, PuppetMeshConfig, PuppetPin, evaluate_pins};
use effectcraft_effects::pro_vfx::shape_morph::{MorphEase, MorphShape, ShapeMorphConfig, morph_shapes, render_morphed_shape};
use effectcraft_effects::pro_vfx::stylize_pack::{StylizeConfig, StylizeEffectKind, apply_stylize};
use effectcraft_keyframe::{Keyframe, Value as KV, set_key};
use effectcraft_raster::Image;
use effectcraft_time::Tick;
use serde_json::{Value, json};

use crate::commands::{CommandSpec, always, b_p, bad, f_p, layer_mut, layer_p, str_p};
use crate::{Result, Session, cmd};

fn u32_p(p: &Value, key: &str, default: u32, lo: u32, hi: u32) -> u32 {
    p.get(key).and_then(Value::as_u64).map_or(default, |v| u32::try_from(v).unwrap_or(u32::MAX).clamp(lo, hi))
}

fn vec2_p(p: &Value, key: &str) -> Option<[f64; 2]> {
    let a = p.get(key)?.as_array()?;
    if a.len() < 2 {
        return None;
    }
    Some([a[0].as_f64()?, a[1].as_f64()?])
}

fn vec3_p(p: &Value, key: &str) -> Option<[f64; 3]> {
    let a = p.get(key)?.as_array()?;
    if a.len() < 3 {
        return None;
    }
    Some([a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?])
}

fn points_p(p: &Value, key: &str) -> Option<Vec<[f64; 2]>> {
    let arr = p.get(key)?.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let pair = item.as_array()?;
        if pair.len() < 2 {
            return None;
        }
        out.push([pair[0].as_f64()?, pair[1].as_f64()?]);
    }
    Some(out)
}

fn parse_material(s: Option<&str>) -> MaterialPreset {
    match s.unwrap_or("metallic").to_ascii_lowercase().as_str() {
        "chrome" | "brushedchrome" => MaterialPreset::BrushedChrome,
        "glass" => MaterialPreset::Glass,
        "matte" | "matteplastic" => MaterialPreset::MattePlastic,
        "neon" | "neonemissive" => MaterialPreset::NeonEmissive,
        "gold" | "studiogold" => MaterialPreset::StudioGold,
        _ => MaterialPreset::Metallic,
    }
}

fn parse_bevel(s: Option<&str>) -> BevelProfile {
    match s.unwrap_or("chamfer").to_ascii_lowercase().as_str() {
        "flat" => BevelProfile::Flat,
        "round" => BevelProfile::Round,
        "cove" => BevelProfile::Cove,
        _ => BevelProfile::Chamfer,
    }
}

fn cmd_extrude3d(_s: &mut Session, p: &Value) -> Result<Value> {
    let material = parse_material(str_p(p, "material"));
    let mut cfg = Extrude3dConfig::with_preset(material);
    cfg.depth = f_p(p, "depth").unwrap_or(f64::from(cfg.depth)).clamp(1.0, 200.0) as f32;
    cfg.bevel_size = f_p(p, "bevelSize").unwrap_or(f64::from(cfg.bevel_size)).clamp(0.0, 40.0) as f32;
    cfg.bevel_steps = u32_p(p, "bevelSteps", cfg.bevel_steps, 1, 8);
    cfg.bevel_profile = parse_bevel(str_p(p, "bevelProfile"));
    if let Some(rot) = vec3_p(p, "rotation") {
        cfg.rotation_deg = rot;
    }
    cfg.preview_stride = u32_p(p, "previewStride", 1, 1, 8);

    let contours = if let Some(pts) = points_p(p, "contour") {
        vec![pts]
    } else if let Some(text) = str_p(p, "text") {
        let size = f_p(p, "fontSize").unwrap_or(64.0);
        text_to_contours(text, size)
    } else {
        vec![star_contour(72.0, 34.0, 5)]
    };

    let width = u32_p(p, "width", 320, 16, 4096);
    let height = u32_p(p, "height", 180, 16, 4096);
    let mesh = build_extruded_mesh(&contours, &cfg);
    let img = rasterize_extruded_mesh(&mesh, &cfg, width, height);
    let lit = img.data.iter().filter(|px| px[3] > 0.05).count();

    Ok(json!({
        "triangles": mesh.triangle_count(),
        "vertices": mesh.vertices.len(),
        "boundsMin": mesh.bounds_min,
        "boundsMax": mesh.bounds_max,
        "litPixels": lit,
        "width": width,
        "height": height,
        "previewStride": cfg.preview_stride,
    }))
}

fn parse_particle_preset(s: Option<&str>) -> ParticlePreset {
    match s.unwrap_or("sparks").to_ascii_lowercase().as_str() {
        "smoke" => ParticlePreset::Smoke,
        "embers" => ParticlePreset::Embers,
        "confetti" => ParticlePreset::Confetti,
        "rain" => ParticlePreset::Rain,
        "snow" => ParticlePreset::Snow,
        _ => ParticlePreset::Sparks,
    }
}

fn cmd_particles(_s: &mut Session, p: &Value) -> Result<Value> {
    let preset = parse_particle_preset(str_p(p, "preset"));
    let mut cfg = ParticleConfig::from_preset(preset);
    if let Some(br) = f_p(p, "birthRate") {
        cfg.birth_rate = br.clamp(0.0, 20_000.0) as f32;
    }
    if let Some(mp) = p.get("maxParticles").and_then(Value::as_u64) {
        cfg.max_particles = (mp as usize).clamp(1, 20_000);
    }
    if let Some(bs) = f_p(p, "budgetScale") {
        cfg.budget_scale = bs.clamp(0.1, 1.0) as f32;
    }
    if let Some(g) = vec2_p(p, "gravity") {
        cfg.gravity = [g[0] as f32, g[1] as f32];
    }
    if let Some(w) = vec2_p(p, "wind") {
        cfg.wind = [w[0] as f32, w[1] as f32];
    }
    if let Some(cs) = f_p(p, "curlStrength") {
        cfg.curl_strength = cs.clamp(0.0, 1000.0) as f32;
    }
    if let Some(fy) = f_p(p, "floorY") {
        cfg.floor_y = Some(fy as f32);
    }
    if let Some(seed) = p.get("seed").and_then(Value::as_u64) {
        cfg.seed = seed;
    }

    let time_sec = f_p(p, "timeSec").unwrap_or(0.6).clamp(0.0, 30.0) as f32;
    let fps = f_p(p, "fps").unwrap_or(30.0).clamp(10.0, 120.0) as f32;
    let width = u32_p(p, "width", 320, 16, 4096);
    let height = u32_p(p, "height", 180, 16, 4096);
    let stride = u32_p(p, "previewStride", 1, 1, 8);

    let mut sys = ParticleSystem::new(cfg);
    sys.simulate_to(time_sec, fps);
    let img = sys.render(width, height, stride);
    let lit = img.data.iter().filter(|px| px[3] > 0.02).count();

    Ok(json!({
        "preset": format!("{preset:?}"),
        "activeParticles": sys.active_count(),
        "timeSec": sys.time_sec,
        "litPixels": lit,
        "width": width,
        "height": height,
        "previewStride": stride,
    }))
}

fn synthetic_plate(w: u32, h: u32, dx: f64, dy: f64) -> Image {
    let mut img = Image::new(w, h);
    for y in 0..h {
        for x in 0..w {
            let fx = f64::from(x) - dx;
            let fy = f64::from(y) - dy;
            let v = (0.5 + 0.25 * (fx * 0.2).sin() * (fy * 0.2).cos() + 0.2 * ((fx + fy) * 0.14).sin()) as f32;
            img.set(x, y, [v, v, v, 1.0]);
        }
    }
    img
}

fn cmd_planar_corner_pin(_s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "track.planarCornerPin";
    let width = u32_p(p, "width", 160, 32, 4096);
    let height = u32_p(p, "height", 120, 32, 4096);
    let stride = u32_p(p, "previewStride", 1, 1, 8);

    if let (Some(src), Some(dst)) = (points_p(p, "srcCorners"), points_p(p, "dstCorners")) {
        if src.len() != 4 || dst.len() != 4 {
            return Err(bad(C, "`srcCorners` and `dstCorners` must each contain 4 [x, y] points"));
        }
        let hom = solve_homography_dlt(&src, &dst).ok_or_else(|| bad(C, "degenerate corner-pin quad"))?;
        let quad = PlanarQuad { corners: [dst[0], dst[1], dst[2], dst[3]] };
        let fg = Image::filled(64, 64, [0.9, 0.3, 0.2, 1.0]);
        let bg = Image::filled(width, height, [0.08, 0.08, 0.1, 1.0]);
        let warped = warp_corner_pin_rgba(&fg, &bg, quad, stride);
        let lit = warped.data.iter().filter(|px| px[0] > 0.5).count();
        return Ok(json!({
            "corners": quad.corners,
            "homography": hom.m,
            "confidence": 1.0,
            "trackedPoints": 4,
            "meanResidual": 0.0,
            "warpedPixels": lit,
        }));
    }

    let shift = vec2_p(p, "shift").unwrap_or([4.0, -2.5]);
    let quad_pts = points_p(p, "quad");
    let quad = match quad_pts {
        Some(q) if q.len() == 4 => PlanarQuad { corners: [q[0], q[1], q[2], q[3]] },
        _ => PlanarQuad::from_rect(f64::from(width) * 0.25, f64::from(height) * 0.25, f64::from(width) * 0.75, f64::from(height) * 0.75),
    };
    let a = synthetic_plate(width, height, 0.0, 0.0);
    let b = synthetic_plate(width, height, shift[0], shift[1]);
    let res = track_planar_quad(&a, &b, quad, &PlanarTrackConfig::default());

    Ok(json!({
        "corners": res.quad.corners,
        "homography": res.homography.m,
        "confidence": res.confidence,
        "trackedPoints": res.tracked_points,
        "meanResidual": res.mean_residual,
    }))
}

fn parse_puppet_pins(p: &Value, width: u32, height: u32) -> Vec<PuppetPin> {
    let Some(arr) = p.get("pins").and_then(Value::as_array) else {
        let cx = f64::from(width) * 0.5;
        let mut top = PuppetPin::new(1, "Head", [cx, f64::from(height) * 0.25]);
        top.driver = PuppetDriver::Wave { amplitude: 12.0, frequency: 1.0, phase: 0.0, angle_deg: 0.0 };
        let mid = PuppetPin::new(2, "Torso", [cx, f64::from(height) * 0.5]);
        let bot = PuppetPin::new(3, "Base", [cx, f64::from(height) * 0.75]);
        return vec![top, mid, bot];
    };
    let mut pins = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let rest = vec2_p(item, "rest").unwrap_or([f64::from(width) * 0.5, f64::from(height) * 0.5]);
        let mut pin = PuppetPin::new((idx + 1) as u32, str_p(item, "name").unwrap_or("Pin"), rest);
        pin.target_pos = vec2_p(item, "target").unwrap_or(rest);
        pin.radius = f_p(item, "radius").unwrap_or(120.0);
        pin.rotation_deg = f_p(item, "rotationDeg").unwrap_or(0.0);
        let amp = f_p(item, "amplitude").unwrap_or(10.0);
        let freq = f_p(item, "frequency").unwrap_or(1.0);
        pin.driver = match str_p(item, "driver").unwrap_or("static").to_ascii_lowercase().as_str() {
            "wave" => PuppetDriver::Wave { amplitude: amp, frequency: freq, phase: 0.0, angle_deg: 0.0 },
            "breathe" => PuppetDriver::Breathe { scale_amp: (amp * 0.01).clamp(-0.5, 0.5), frequency: freq, phase: 0.0 },
            "squash" | "squashstretch" => PuppetDriver::SquashStretch { amount: (amp * 0.01).clamp(-0.5, 0.5), frequency: freq, phase: 0.0 },
            "pendulum" => PuppetDriver::Pendulum { swing_deg: amp, frequency: freq, pivot: [rest[0], rest[1] - 40.0] },
            _ => PuppetDriver::Static,
        };
        pins.push(pin);
    }
    pins
}

fn cmd_puppet_mesh(_s: &mut Session, p: &Value) -> Result<Value> {
    let width = u32_p(p, "width", 160, 16, 4096);
    let height = u32_p(p, "height", 160, 16, 4096);
    let cols = u32_p(p, "cols", 12, 2, 64);
    let rows = u32_p(p, "rows", 12, 2, 64);
    let stride = u32_p(p, "previewStride", 1, 1, 8);
    let time_sec = f_p(p, "timeSec").unwrap_or(0.25);

    let mut src = Image::new(width, height);
    for y in (height / 6)..(height * 5 / 6) {
        for x in (width / 4)..(width * 3 / 4) {
            src.set(x, y, [0.85, 0.45, 0.25, 1.0]);
        }
    }
    let cfg = PuppetMeshConfig { cols, rows, preview_stride: stride, ..PuppetMeshConfig::default() };
    let mut mesh = PuppetMesh::build_adaptive(&src, &cfg);
    let pins = parse_puppet_pins(p, width, height);
    let evaluated = evaluate_pins(&pins, time_sec);
    mesh.deform(&pins, time_sec);
    let warped = mesh.render_warped(&src, stride);
    let lit = warped.data.iter().filter(|px| px[3] > 0.1).count();

    Ok(json!({
        "vertices": mesh.rest_verts.len(),
        "triangles": mesh.triangles.len(),
        "evaluatedPins": evaluated.iter().map(|pin| json!({"id": pin.id, "name": pin.name, "pos": pin.target_pos, "rotationDeg": pin.rotation_deg})).collect::<Vec<_>>(),
        "litPixels": lit,
        "width": width,
        "height": height,
    }))
}

fn cmd_optical_halation(_s: &mut Session, p: &Value) -> Result<Value> {
    let width = u32_p(p, "width", 320, 16, 4096);
    let height = u32_p(p, "height", 180, 16, 4096);
    let mut cfg = OpticalGlowConfig::default();
    if let Some(v) = f_p(p, "threshold") {
        cfg.threshold = v.clamp(0.0, 2.0) as f32;
    }
    if let Some(v) = f_p(p, "bloomIntensity") {
        cfg.bloom_intensity = v.clamp(0.0, 4.0) as f32;
    }
    if let Some(v) = f_p(p, "halationIntensity") {
        cfg.halation_intensity = v.clamp(0.0, 4.0) as f32;
    }
    if let Some(v) = f_p(p, "anamorphicIntensity") {
        cfg.anamorphic_intensity = v.clamp(0.0, 4.0) as f32;
    }
    if let Some(v) = f_p(p, "flareIntensity") {
        cfg.flare_intensity = v.clamp(0.0, 4.0) as f32;
    }
    if let Some(orig) = vec2_p(p, "flareOrigin") {
        cfg.flare_origin = [orig[0] as f32, orig[1] as f32];
    }
    cfg.iris_blades = u32_p(p, "irisBlades", cfg.iris_blades, 5, 8);
    cfg.preview_stride = u32_p(p, "previewStride", 1, 1, 8);

    let mut plate = Image::filled(width, height, [0.04, 0.04, 0.06, 1.0]);
    let cx = width / 2;
    let cy = height / 2;
    let rx = (width / 12).max(2);
    let ry = (height / 12).max(2);
    for y in cy.saturating_sub(ry)..(cy + ry).min(height) {
        for x in cx.saturating_sub(rx)..(cx + rx).min(width) {
            plate.set(x, y, [1.0, 0.98, 0.95, 1.0]);
        }
    }

    let out = apply_optical_glow(&plate, &cfg);
    let peak_red = out.data.iter().map(|px| px[0]).fold(0.0f32, f32::max);
    let mean_luma = out.data.iter().map(|px| 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]).sum::<f32>() / out.data.len().max(1) as f32;

    Ok(json!({
        "width": width,
        "height": height,
        "peakRed": peak_red,
        "meanLuminance": mean_luma,
        "previewStride": cfg.preview_stride,
    }))
}

fn cmd_data_motion(_s: &mut Session, p: &Value) -> Result<Value> {
    let kind = str_p(p, "kind").unwrap_or("statCounter").to_ascii_lowercase();
    let progress = f_p(p, "progress").unwrap_or(1.0).clamp(0.0, 1.0);
    let width = u32_p(p, "width", 320, 32, 4096);
    let height = u32_p(p, "height", 180, 32, 4096);

    match kind.as_str() {
        "barchart" | "linechart" | "areachart" => {
            let ck = match kind.as_str() {
                "linechart" => ChartKind::Line,
                "areachart" => ChartKind::Area,
                _ => ChartKind::Bar,
            };
            let values: Vec<f64> = p
                .get("values")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_f64).collect())
                .filter(|v: &Vec<f64>| !v.is_empty())
                .unwrap_or_else(|| vec![24.0, 58.0, 42.0, 88.0, 71.0, 96.0]);
            let cfg = DataChartConfig { kind: ck, values: values.clone(), ..DataChartConfig::default() };
            let img = render_data_chart(&cfg, progress, width, height);
            let lit = img.data.iter().filter(|px| px[3] > 0.1).count();
            Ok(json!({"kind": kind, "seriesLen": values.len(), "litPixels": lit, "width": width, "height": height}))
        }
        "maproute" => {
            let waypoints = points_p(p, "waypoints").unwrap_or_else(|| MapRouteConfig::default().waypoints);
            let cfg = MapRouteConfig { waypoints, trim_end: progress, ..MapRouteConfig::default() };
            let trimmed = trim_polyline(&cfg.waypoints, cfg.trim_start, cfg.trim_end);
            let img = render_map_route(&cfg, width, height);
            let lit = img.data.iter().filter(|px| px[3] > 0.1).count();
            Ok(json!({"kind": "mapRoute", "routePoints": trimmed, "litPixels": lit, "width": width, "height": height}))
        }
        "callout" => {
            let mut cfg = CalloutConfig { reveal_progress: progress, ..CalloutConfig::default() };
            if let Some(t) = str_p(p, "title") {
                cfg.title = t.to_string();
            }
            if let Some(sub) = str_p(p, "subtitle") {
                cfg.subtitle = sub.to_string();
            }
            if let Some(a) = vec2_p(p, "anchor") {
                cfg.anchor = a;
            }
            if let Some(o) = vec2_p(p, "labelOffset") {
                cfg.label_offset = o;
            }
            let layout = compute_callout_layout(&cfg);
            let img = render_callout(&cfg, width, height);
            let lit = img.data.iter().filter(|px| px[3] > 0.1).count();
            Ok(json!({
                "kind": "callout",
                "anchor": layout.anchor,
                "elbow": layout.elbow,
                "calloutBox": layout.box_rect,
                "litPixels": lit,
                "width": width,
                "height": height,
            }))
        }
        _ => {
            let mut cfg = StatCounterConfig::default();
            if let Some(v) = f_p(p, "startVal") {
                cfg.start_val = v;
            }
            if let Some(v) = f_p(p, "endVal") {
                cfg.end_val = v;
            }
            if let Some(pre) = str_p(p, "prefix") {
                cfg.prefix = pre.to_string();
            }
            if let Some(suf) = str_p(p, "suffix") {
                cfg.suffix = suf.to_string();
            }
            if let Some(dec) = p.get("decimals").and_then(Value::as_u64) {
                cfg.decimals = (dec as usize).min(6);
            }
            let text = format_stat_counter(&cfg, progress);
            let img = render_stat_counter(&cfg, progress, width, height);
            let lit = img.data.iter().filter(|px| px[3] > 0.1).count();
            Ok(json!({"kind": "statCounter", "formattedText": text, "litPixels": lit, "width": width, "height": height}))
        }
    }
}

fn parse_audio_band(s: Option<&str>) -> AudioBand {
    match s.unwrap_or("bass").to_ascii_lowercase().as_str() {
        "subbass" => AudioBand::SubBass,
        "mid" => AudioBand::Mid,
        "treble" => AudioBand::Treble,
        "full" => AudioBand::Full,
        _ => AudioBand::Bass,
    }
}

fn apply_audio_keyframes(
    s: &mut Session,
    p: &Value,
    curve: &effectcraft_effects::pro_vfx::audio_reactive::AudioDriveCurve,
    band: AudioBand,
) -> Result<usize> {
    const C: &str = "audio.reactiveDriver";
    if p.get("layer").is_none() || str_p(p, "path").is_none() {
        return Ok(0);
    }
    let path = str_p(p, "path").unwrap_or("transform/opacity").to_string();
    let min_out = f_p(p, "minOut").unwrap_or(80.0);
    let max_out = f_p(p, "maxOut").unwrap_or(140.0);
    let (cid, lid) = layer_p(s, p, C)?;
    let count = s.edit("Apply Audio-Reactive Keyframes", None, |proj, _| {
        let l = layer_mut(proj, cid, lid)?;
        let pr = l.props.prop_mut(&path).ok_or_else(|| bad(C, format!("no property `{path}`")))?;
        let mut written = 0usize;
        for fi in 0..curve.frames.len() {
            let t = fi as f64 / curve.frame_rate;
            let val = sample_driver_value(curve, band, t, min_out, max_out);
            let kv = match &pr.value {
                KV::Vec3(_) => KV::Vec3([val, val, 100.0]),
                KV::Vec2(_) => KV::Vec2([val, val]),
                _ => KV::Scalar(val),
            };
            set_key(&mut pr.keys, Keyframe::new(Tick::from_seconds_f64(t), kv));
            written += 1;
        }
        Ok(written)
    })?;
    Ok(count)
}

fn cmd_audio_reactive(s: &mut Session, p: &Value) -> Result<Value> {
    let sr = u32_p(p, "sampleRate", 16_000, 8_000, 96_000);
    let fps = f_p(p, "fps").unwrap_or(30.0).clamp(1.0, 120.0);
    let band = parse_audio_band(str_p(p, "band"));
    let pcm: Vec<f32> = p
        .get("samples")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|v| v.as_f64().map(|x| x as f32)).collect())
        .filter(|v: &Vec<f32>| !v.is_empty())
        .unwrap_or_else(|| {
            (0..sr as usize)
                .map(|i| {
                    let t = i as f32 / sr as f32;
                    let pulse = if (t * 2.0).fract() < 0.25 { 1.0 } else { 0.08 };
                    (std::f32::consts::TAU * 110.0 * t).sin() * pulse
                })
                .collect()
        });

    let cfg = AudioReactiveConfig {
        sample_rate: sr,
        fft_size: 512,
        attack_ms: f_p(p, "attackMs").unwrap_or(15.0) as f32,
        release_ms: f_p(p, "releaseMs").unwrap_or(140.0) as f32,
        gain: f_p(p, "gain").unwrap_or(1.5) as f32,
        beat_threshold: f_p(p, "beatThreshold").unwrap_or(0.2) as f32,
    };
    let curve = analyze_audio_reactive(&pcm, &cfg, fps);
    let applied = apply_audio_keyframes(s, p, &curve, band)?;

    let vis_kind = match str_p(p, "visualizer").unwrap_or("bars").to_ascii_lowercase().as_str() {
        "waveform" => VisualizerKind::Waveform,
        "radial" | "radialspectrum" => VisualizerKind::RadialSpectrum,
        _ => VisualizerKind::Bars,
    };
    let slice_len = pcm.len().min(512);
    let vis = render_audio_visualizer(&pcm[..slice_len], &VisualizerConfig { kind: vis_kind, ..VisualizerConfig::default() }, 160, 120);
    let vis_lit = vis.data.iter().filter(|px| px[3] > 0.1).count();
    let peak = curve.frames.iter().map(|f| f.bass.max(f.mid).max(f.treble)).fold(0.0f32, f32::max);

    Ok(json!({
        "frames": curve.frames.len(),
        "beatTimes": curve.beat_times,
        "peakEnergy": peak,
        "appliedKeyframes": applied,
        "visualizerLitPixels": vis_lit,
    }))
}

fn cmd_chroma_despill(_s: &mut Session, p: &Value) -> Result<Value> {
    let width = u32_p(p, "width", 160, 16, 4096);
    let height = u32_p(p, "height", 120, 16, 4096);
    let mode = match str_p(p, "mode").unwrap_or("green").to_ascii_lowercase().as_str() {
        "blue" => KeyMode::ChromaBlue,
        "luma" => KeyMode::LumaKey,
        "difference" => KeyMode::DifferenceKey,
        "custom" => {
            let kc = vec3_p(p, "keyColor").unwrap_or([0.06, 0.85, 0.12]);
            KeyMode::ChromaCustom([kc[0] as f32, kc[1] as f32, kc[2] as f32])
        }
        _ => KeyMode::ChromaGreen,
    };
    let garbage_matte = p.get("garbageRect").and_then(Value::as_array).and_then(|a| {
        if a.len() >= 4 {
            Some(GarbageMatte::Rect { x0: a[0].as_f64()?, y0: a[1].as_f64()?, x1: a[2].as_f64()?, y1: a[3].as_f64()?, invert: false })
        } else {
            None
        }
    });
    let cfg = ChromaKeyConfig {
        mode,
        similarity: f_p(p, "similarity").unwrap_or(0.34) as f32,
        smoothness: f_p(p, "smoothness").unwrap_or(0.14) as f32,
        spill_suppression: f_p(p, "spillSuppression").unwrap_or(0.75) as f32,
        edge_choke: f_p(p, "edgeChoke").unwrap_or(0.0) as f32,
        matte_feather: f_p(p, "matteFeather").unwrap_or(1.0) as f32,
        invert_matte: b_p(p, "invertMatte").unwrap_or(false),
        garbage_matte,
        preview_stride: u32_p(p, "previewStride", 1, 1, 8),
        ..ChromaKeyConfig::default()
    };

    let bg_col = match mode {
        KeyMode::ChromaBlue => [0.08, 0.22, 0.88, 1.0],
        KeyMode::LumaKey => [0.02, 0.02, 0.02, 1.0],
        _ => [0.06, 0.86, 0.11, 1.0],
    };
    let mut plate = Image::filled(width, height, bg_col);
    for y in (height / 4)..(height * 3 / 4) {
        for x in (width / 4)..(width * 3 / 4) {
            plate.set(x, y, [0.82, 0.56, 0.44, 1.0]);
        }
    }
    let clean = Image::filled(width, height, bg_col);
    let out = apply_chroma_key(&plate, Some(&clean), &cfg);
    let opaque = out.data.iter().filter(|px| px[3] > 0.5).count();
    let transparent = out.data.iter().filter(|px| px[3] < 0.1).count();
    let coverage = opaque as f64 * 100.0 / out.data.len().max(1) as f64;

    Ok(json!({
        "mode": format!("{mode:?}"),
        "opaquePixels": opaque,
        "transparentPixels": transparent,
        "coveragePct": coverage,
        "width": width,
        "height": height,
    }))
}

fn parse_sketch_samples(p: &Value) -> Vec<SketchSample> {
    if let Some(arr) = p.get("samples").and_then(Value::as_array) {
        let parsed: Vec<SketchSample> = arr
            .iter()
            .filter_map(|item| {
                let time = item.get("time")?.as_f64()?;
                let pos = vec2_p(item, "pos")?;
                Some(SketchSample { time, pos })
            })
            .collect();
        if !parsed.is_empty() {
            return parsed;
        }
    }
    (0..=20)
        .map(|i| {
            let t = i as f64 * 0.05;
            SketchSample { time: t, pos: [100.0 + t * 240.0, 180.0 + (t * 4.0).sin() * 60.0] }
        })
        .collect()
}

fn cmd_motion_sketch(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "motion.sketchPath";
    let raw = parse_sketch_samples(p);
    let cfg = MotionSketchConfig {
        rdp_epsilon: f_p(p, "rdpEpsilon").unwrap_or(3.0),
        sample_rate_fps: f_p(p, "fps").unwrap_or(30.0),
        auto_orient: b_p(p, "autoOrient").unwrap_or(true),
        orient_offset_deg: f_p(p, "orientOffsetDeg").unwrap_or(0.0),
        tension: f_p(p, "tension").unwrap_or(0.0),
    };
    let path = record_motion_sketch(&raw, &cfg);

    let mut applied = false;
    if b_p(p, "applyToLayer").unwrap_or(false) || p.get("layer").is_some() {
        let (cid, lid) = layer_p(s, p, C)?;
        s.edit("Apply Motion Sketch Path", None, |proj, _| {
            let l = layer_mut(proj, cid, lid)?;
            if let Some(pos_pr) = l.props.prop_mut("transform/position") {
                for kf in &path.keyframes {
                    set_key(&mut pos_pr.keys, Keyframe::new(Tick::from_seconds_f64(kf.time), KV::Vec3([kf.pos[0], kf.pos[1], 0.0])));
                }
            }
            if cfg.auto_orient {
                if let Some(rot_pr) = l.props.prop_mut("transform/rotation") {
                    for kf in &path.keyframes {
                        set_key(&mut rot_pr.keys, Keyframe::new(Tick::from_seconds_f64(kf.time), KV::Scalar(kf.rotation_deg)));
                    }
                }
            }
            Ok(())
        })?;
        applied = true;
    }

    Ok(json!({
        "simplifiedCount": path.simplified.len(),
        "keyframeCount": path.keyframes.len(),
        "totalLength": path.total_length,
        "duration": path.duration,
        "appliedToLayer": applied,
        "keyframes": path.keyframes,
    }))
}

fn cmd_glitch_crt(_s: &mut Session, p: &Value) -> Result<Value> {
    let width = u32_p(p, "width", 160, 16, 4096);
    let height = u32_p(p, "height", 120, 16, 4096);
    let kind = match str_p(p, "kind").unwrap_or("glitch").to_ascii_lowercase().as_str() {
        "crt" => StylizeEffectKind::Crt,
        "vhs" => StylizeEffectKind::Vhs,
        "pixelsort" => StylizeEffectKind::PixelSort,
        "halftone" => StylizeEffectKind::Halftone,
        "lumadisplace" => StylizeEffectKind::LumaDisplace,
        _ => StylizeEffectKind::Glitch,
    };
    let cfg = StylizeConfig {
        kind,
        intensity: f_p(p, "intensity").unwrap_or(0.75) as f32,
        time_sec: f_p(p, "timeSec").unwrap_or(0.0),
        seed: u32_p(p, "seed", 42, 0, u32::MAX),
        rgb_split_px: f_p(p, "rgbSplitPx").unwrap_or(5.0) as f32,
        scanline_density: f_p(p, "scanlineDensity").unwrap_or(0.45) as f32,
        phosphor_bloom: f_p(p, "phosphorBloom").unwrap_or(0.35) as f32,
        sort_vertical: b_p(p, "sortVertical").unwrap_or(false),
        halftone_cell_px: f_p(p, "halftoneCellPx").unwrap_or(6.0) as f32,
        preview_stride: u32_p(p, "previewStride", 1, 1, 8),
        ..StylizeConfig::default()
    };

    let mut src = Image::new(width, height);
    for y in 0..height {
        for x in 0..width {
            src.set(x, y, [x as f32 / width as f32, y as f32 / height as f32, 0.5, 1.0]);
        }
    }
    let out = apply_stylize(&src, None, &cfg);
    let mean_luma = out.data.iter().map(|px| 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]).sum::<f32>() / out.data.len().max(1) as f32;

    Ok(json!({
        "kind": format!("{kind:?}"),
        "width": width,
        "height": height,
        "meanLuminance": mean_luma,
        "previewStride": cfg.preview_stride,
    }))
}

fn cmd_shape_morph(_s: &mut Session, p: &Value) -> Result<Value> {
    let width = u32_p(p, "width", 240, 16, 4096);
    let height = u32_p(p, "height", 240, 16, 4096);
    let cx = f64::from(width) * 0.5;
    let cy = f64::from(height) * 0.5;
    let closed = b_p(p, "closed").unwrap_or(true);

    let from = match points_p(p, "fromPoints") {
        Some(pts) => MorphShape { points: pts, closed },
        None => MorphShape::regular_polygon([cx, cy], f64::from(width.min(height)) * 0.3, u32_p(p, "fromSides", 4, 3, 64) as usize, 0.0),
    };
    let to = match points_p(p, "toPoints") {
        Some(pts) => MorphShape { points: pts, closed },
        None => MorphShape::star([cx, cy], f64::from(width.min(height)) * 0.34, f64::from(width.min(height)) * 0.16, u32_p(p, "toSides", 5, 3, 32) as usize),
    };
    let ease = match str_p(p, "ease").unwrap_or("spring").to_ascii_lowercase().as_str() {
        "linear" => MorphEase::Linear,
        "smoothstep" => MorphEase::SmoothStep,
        "cubic" => MorphEase::EaseInOutCubic,
        _ => MorphEase::Spring {
            stiffness: f_p(p, "stiffness").unwrap_or(140.0),
            damping: f_p(p, "damping").unwrap_or(14.0),
        },
    };
    let cfg = ShapeMorphConfig {
        sample_count: u32_p(p, "sampleCount", 64, 4, 512) as usize,
        ease,
        ..ShapeMorphConfig::default()
    };
    let progress = f_p(p, "progress").unwrap_or(0.5).clamp(0.0, 1.0);
    let morphed = morph_shapes(&from, &to, progress, &cfg);
    let img = render_morphed_shape(&morphed, [0.25, 0.82, 1.0, 1.0], width, height);
    let lit = img.data.iter().filter(|px| px[3] > 0.1).count();

    Ok(json!({
        "pointCount": morphed.points.len(),
        "cubicCount": morphed.cubic_segments.len(),
        "bestCyclicShift": morphed.best_cyclic_shift,
        "twistCost": morphed.twist_cost,
        "litPixels": lit,
        "points": morphed.points,
    }))
}

/// Register all 11 studio-level Motion (3D / VFX) commands.
pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "vfx.extrude3d",
            "3D Extruded Text & Logo",
            [],
            None,
            "{text?, fontSize?, contour?: [[x,y]], depth?, bevelSize?, bevelSteps?, bevelProfile?: flat|chamfer|round|cove, material?: metallic|chrome|glass|matte|neon|gold, rotation?: [rx,ry,rz], width?, height?, previewStride?}",
            always,
            cmd_extrude3d
        ),
        cmd!(
            "vfx.particles",
            "Particle & Physics Simulator",
            [],
            None,
            "{preset?: sparks|smoke|embers|confetti|rain|snow, birthRate?, maxParticles?, budgetScale?, gravity?: [x,y], wind?: [x,y], curlStrength?, floorY?, seed?, timeSec?, fps?, width?, height?, previewStride?}",
            always,
            cmd_particles
        ),
        cmd!(
            "track.planarCornerPin",
            "Planar Corner-Pin Motion Tracker",
            [],
            None,
            "{srcCorners?: [[x,y]], dstCorners?: [[x,y]], quad?: [[x,y]], shift?: [dx,dy], width?, height?, previewStride?}",
            always,
            cmd_planar_corner_pin
        ),
        cmd!(
            "rig.puppetMesh",
            "Puppet Mesh Animation Rig",
            [],
            None,
            "{pins?: [{name?, rest, target?, driver?: static|wave|breathe|squash|pendulum, amplitude?, frequency?, radius?, rotationDeg?}], timeSec?, cols?, rows?, width?, height?, previewStride?}",
            always,
            cmd_puppet_mesh
        ),
        cmd!(
            "vfx.opticalHalation",
            "Optical Lens Flares, 35mm Halation & Anamorphic Glow",
            [],
            None,
            "{threshold?, bloomIntensity?, halationIntensity?, anamorphicIntensity?, flareIntensity?, flareOrigin?: [u,v], irisBlades?, width?, height?, previewStride?}",
            always,
            cmd_optical_halation
        ),
        cmd!(
            "template.dataMotion",
            "Data-Driven Motion Templates",
            [],
            None,
            "{kind?: statCounter|barChart|lineChart|areaChart|mapRoute|callout, progress?, startVal?, endVal?, prefix?, suffix?, decimals?, values?: [num], waypoints?: [[x,y]], title?, subtitle?, anchor?: [x,y], labelOffset?: [x,y], width?, height?}",
            always,
            cmd_data_motion
        ),
        cmd!(
            "audio.reactiveDriver",
            "Audio-Reactive Spectrum & Beat Driver",
            [],
            None,
            "{samples?: [num], sampleRate?, fps?, band?: subBass|bass|mid|treble|full, attackMs?, releaseMs?, gain?, beatThreshold?, visualizer?: bars|waveform|radial, layer?, path?, minOut?, maxOut?}",
            always,
            cmd_audio_reactive
        ),
        cmd!(
            "key.chromaDespill",
            "Broadcast Chroma / Luma / Difference Keyer + Despill",
            [],
            None,
            "{mode?: green|blue|custom|luma|difference, keyColor?: [r,g,b], similarity?, smoothness?, spillSuppression?, edgeChoke?, matteFeather?, invertMatte?, garbageRect?: [x0,y0,x1,y1], width?, height?, previewStride?}",
            always,
            cmd_chroma_despill
        ),
        cmd!(
            "motion.sketchPath",
            "Motion Sketch Path Recorder",
            [],
            None,
            "{samples?: [{time, pos}], rdpEpsilon?, fps?, autoOrient?, orientOffsetDeg?, tension?, layer?, applyToLayer?}",
            always,
            cmd_motion_sketch
        ),
        cmd!(
            "vfx.glitchCrt",
            "Procedural Glitch, CRT, VHS, Pixel-Sort & Luma Displace",
            [],
            None,
            "{kind?: glitch|crt|vhs|pixelSort|halftone|lumaDisplace, intensity?, timeSec?, seed?, rgbSplitPx?, scanlineDensity?, phosphorBloom?, sortVertical?, halftoneCellPx?, width?, height?, previewStride?}",
            always,
            cmd_glitch_crt
        ),
        cmd!(
            "shape.smartMorph",
            "Smart Shape-to-Shape Path Morphing",
            [],
            None,
            "{fromPoints?: [[x,y]], toPoints?: [[x,y]], fromSides?, toSides?, progress?, sampleCount?, ease?: linear|smoothStep|cubic|spring, stiffness?, damping?, closed?, width?, height?}",
            always,
            cmd_shape_morph
        ),
    ]
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::Session;

    const ALL_11_IDS: [&str; 11] = [
        "vfx.extrude3d",
        "vfx.particles",
        "track.planarCornerPin",
        "rig.puppetMesh",
        "vfx.opticalHalation",
        "template.dataMotion",
        "audio.reactiveDriver",
        "key.chromaDespill",
        "motion.sketchPath",
        "vfx.glitchCrt",
        "shape.smartMorph",
    ];

    #[test]
    fn all_11_pro_motion_commands_are_registered_and_executable() {
        let mut s = Session::default();
        for id in ALL_11_IDS {
            assert!(crate::find_command(id).is_some(), "missing command {id}");
            let res = s.execute_checked(id, json!({}));
            assert!(res.is_ok(), "command {id} failed: {:?}", res.err());
        }
    }

    #[test]
    fn motion_sketch_and_audio_reactive_write_undoable_layer_keyframes() {
        let mut s = Session::default();
        assert!(s.execute_checked("comp.new", json!({"name": "Pro", "width": 640, "height": 360, "frameRate": 30, "duration": 4})).is_ok());
        let layer_res = s.execute_checked("layer.newSolid", json!({"name": "Hero", "color": "#ffffff", "width": 80, "height": 80}));
        assert!(layer_res.is_ok());
        let lid = layer_res.ok().and_then(|v| v["layer"].as_u64()).unwrap_or(0);
        assert!(lid > 0);

        let sketch = s.execute_checked(
            "motion.sketchPath",
            json!({
                "layer": lid,
                "applyToLayer": true,
                "autoOrient": true,
                "fps": 15.0,
                "samples": [
                    {"time": 0.0, "pos": [100.0, 100.0]},
                    {"time": 0.5, "pos": [260.0, 140.0]},
                    {"time": 1.0, "pos": [420.0, 220.0]}
                ]
            }),
        );
        assert!(sketch.is_ok(), "{:?}", sketch.err());
        if let Ok(val) = sketch {
            assert_eq!(val["appliedToLayer"], json!(true));
        }

        let audio = s.execute_checked(
            "audio.reactiveDriver",
            json!({
                "layer": lid,
                "path": "transform/opacity",
                "band": "bass",
                "fps": 10.0,
                "minOut": 40.0,
                "maxOut": 100.0
            }),
        );
        assert!(audio.is_ok(), "{:?}", audio.err());
        if let Ok(val) = audio {
            assert!(val["appliedKeyframes"].as_u64().unwrap_or(0) >= 5);
        }
        assert!(s.undo());
    }
}
