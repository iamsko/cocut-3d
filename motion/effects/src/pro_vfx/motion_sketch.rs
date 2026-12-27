//! 9. Motion Sketch Path Recorder.
//!
//! Captures live pointer samples -> Ramer-Douglas-Peucker simplification -> centripetal
//! Catmull-Rom smooth spline keyframes with velocity-matched continuous auto-orient tangent
//! rotation (angle-unwrapped so layers never flip across ±180°).

use serde::{Deserialize, Serialize};

/// Single live pointer recording sample `(time_sec, [x, y])`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SketchSample {
    pub time: f64,
    pub pos: [f64; 2],
}

/// Recording & smoothing configuration for Motion Sketch.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MotionSketchConfig {
    /// Ramer-Douglas-Peucker simplification tolerance in pixels.
    pub rdp_epsilon: f64,
    /// Output spline sampling rate (keyframes per second).
    pub sample_rate_fps: f64,
    /// Compute velocity-matched tangent rotation angle.
    pub auto_orient: bool,
    /// Constant angle offset added to auto-orient heading (degrees).
    pub orient_offset_deg: f64,
    /// Catmull-Rom tension (`0.0` = standard centripetal, `0.5` = tighter).
    pub tension: f64,
}

impl Default for MotionSketchConfig {
    fn default() -> Self {
        Self { rdp_epsilon: 3.0, sample_rate_fps: 30.0, auto_orient: true, orient_offset_deg: 0.0, tension: 0.0 }
    }
}

/// Generated smooth motion keyframe with velocity-matched auto-orient rotation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SketchKeyframe {
    pub time: f64,
    pub pos: [f64; 2],
    pub tangent: [f64; 2],
    pub rotation_deg: f64,
    pub speed: f64,
}

/// Complete processed Motion Sketch path.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RecordedMotionPath {
    pub simplified: Vec<SketchSample>,
    pub keyframes: Vec<SketchKeyframe>,
    pub total_length: f64,
    pub duration: f64,
}

fn perp_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len = dx.hypot(dy);
    if len <= 1e-12 {
        (p[0] - a[0]).hypot(p[1] - a[1])
    } else {
        ((p[0] - a[0]) * dy - (p[1] - a[1]) * dx).abs() / len
    }
}

fn rdp_iterative(pts: &[SketchSample], eps: f64) -> Vec<SketchSample> {
    let n = pts.len();
    if n <= 2 {
        return pts.to_vec();
    }
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(64);
    stack.push((0, n - 1));

    while let Some((start, end)) = stack.pop() {
        if end <= start + 1 {
            continue;
        }
        let first = pts[start].pos;
        let last = pts[end].pos;
        let mut best_idx = start;
        let mut best_dist = -1.0f64;
        for (i, s) in pts.iter().enumerate().take(end).skip(start + 1) {
            let d = perp_dist(s.pos, first, last);
            if d > best_dist {
                best_dist = d;
                best_idx = i;
            }
        }
        if best_dist > eps && best_idx > start {
            keep[best_idx] = true;
            stack.push((best_idx, end));
            stack.push((start, best_idx));
        }
    }

    pts.iter().zip(keep.iter()).filter_map(|(&s, &k)| k.then_some(s)).collect()
}

/// Simplify raw motion sketch samples via iterative Ramer-Douglas-Peucker while preserving timestamps.
pub fn simplify_rdp(samples: &[SketchSample], epsilon: f64) -> Vec<SketchSample> {
    if samples.len() <= 2 {
        return samples.to_vec();
    }
    let mut cleaned: Vec<SketchSample> = samples.iter().copied().filter(|s| s.time.is_finite() && s.pos[0].is_finite() && s.pos[1].is_finite()).collect();
    cleaned.sort_by(|a, b| a.time.total_cmp(&b.time));
    cleaned.dedup_by(|a, b| (a.time - b.time).abs() < 1e-6);
    if cleaned.len() <= 2 {
        return cleaned;
    }
    rdp_iterative(&cleaned, epsilon.max(0.0))
}

/// Evaluate Catmull-Rom position and derivative on segment `(p0, p1, p2, p3)` at `u in 0..=1`.
fn catmull_rom_pos_vel(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2], p3: [f64; 2], u: f64, tension: f64) -> ([f64; 2], [f64; 2]) {
    let s = 0.5 * (1.0 - tension.clamp(0.0, 0.95));
    let u2 = u * u;
    let u3 = u2 * u;

    let eval_axis = |v0: f64, v1: f64, v2: f64, v3: f64| -> (f64, f64) {
        let m1 = s * (v2 - v0);
        let m2 = s * (v3 - v1);
        let pos = (2.0 * u3 - 3.0 * u2 + 1.0) * v1 + (u3 - 2.0 * u2 + u) * m1 + (-2.0 * u3 + 3.0 * u2) * v2 + (u3 - u2) * m2;
        let vel = (6.0 * u2 - 6.0 * u) * v1 + (3.0 * u2 - 4.0 * u + 1.0) * m1 + (-6.0 * u2 + 6.0 * u) * v2 + (3.0 * u2 - 2.0 * u) * m2;
        (pos, vel)
    };
    let (px, vx) = eval_axis(p0[0], p1[0], p2[0], p3[0]);
    let (py, vy) = eval_axis(p0[1], p1[1], p2[1], p3[1]);
    ([px, py], [vx, vy])
}

fn unwrap_angle_deg(prev: f64, raw: f64) -> f64 {
    let mut delta = (raw - prev) % 360.0;
    if delta > 180.0 {
        delta -= 360.0;
    } else if delta < -180.0 {
        delta += 360.0;
    }
    prev + delta
}

/// Process raw pointer samples into RDP-simplified Catmull-Rom smooth keyframes with auto-orient.
pub fn record_motion_sketch(raw_samples: &[SketchSample], cfg: &MotionSketchConfig) -> RecordedMotionPath {
    let simplified = simplify_rdp(raw_samples, cfg.rdp_epsilon);
    if simplified.is_empty() {
        return RecordedMotionPath::default();
    }
    if simplified.len() == 1 {
        let s = simplified[0];
        let kf = SketchKeyframe { time: s.time, pos: s.pos, tangent: [1.0, 0.0], rotation_deg: cfg.orient_offset_deg, speed: 0.0 };
        return RecordedMotionPath { simplified, keyframes: vec![kf], total_length: 0.0, duration: 0.0 };
    }

    let t_start = simplified[0].time;
    let t_end = simplified[simplified.len() - 1].time;
    let duration = (t_end - t_start).max(0.0);
    let fps = cfg.sample_rate_fps.clamp(1.0, 120.0);
    let steps = ((duration * fps).round() as usize).clamp(1, 3600);

    let mut keyframes = Vec::with_capacity(steps + 1);
    let mut total_length = 0.0;
    let mut prev_angle: Option<f64> = None;

    for i in 0..=steps {
        let t = if steps > 0 { t_start + duration * (i as f64 / steps as f64) } else { t_start };
        let seg = simplified
            .windows(2)
            .position(|w| t <= w[1].time)
            .unwrap_or_else(|| simplified.len().saturating_sub(2));
        let p0 = simplified[seg.saturating_sub(1)].pos;
        let p1 = simplified[seg].pos;
        let p2 = simplified[(seg + 1).min(simplified.len() - 1)].pos;
        let p3 = simplified[(seg + 2).min(simplified.len() - 1)].pos;
        let seg_dt = (simplified[seg + 1].time - simplified[seg].time).max(1e-6);
        let u = ((t - simplified[seg].time) / seg_dt).clamp(0.0, 1.0);

        let (pos, vel_u) = catmull_rom_pos_vel(p0, p1, p2, p3, u, cfg.tension);
        let vel = [vel_u[0] / seg_dt, vel_u[1] / seg_dt];
        let speed = vel[0].hypot(vel[1]);
        let tangent = if speed > 1e-5 { [vel[0] / speed, vel[1] / speed] } else { [1.0, 0.0] };

        let rot = if cfg.auto_orient {
            if speed > 1e-4 {
                let raw = vel[1].atan2(vel[0]).to_degrees() + cfg.orient_offset_deg;
                let unwrapped = match prev_angle {
                    Some(prev) => unwrap_angle_deg(prev, raw),
                    None => raw,
                };
                prev_angle = Some(unwrapped);
                unwrapped
            } else {
                prev_angle.unwrap_or(cfg.orient_offset_deg)
            }
        } else {
            cfg.orient_offset_deg
        };

        if let Some(prev) = keyframes.last() {
            let p: &SketchKeyframe = prev;
            total_length += (pos[0] - p.pos[0]).hypot(pos[1] - p.pos[1]);
        }
        keyframes.push(SketchKeyframe { time: t, pos, tangent, rotation_deg: rot, speed });
    }

    RecordedMotionPath { simplified, keyframes, total_length, duration }
}

/// Interpolate a [`RecordedMotionPath`] at arbitrary `time_sec`.
pub fn sample_recorded_path(path: &RecordedMotionPath, time_sec: f64) -> SketchKeyframe {
    if path.keyframes.is_empty() {
        return SketchKeyframe { time: time_sec, pos: [0.0, 0.0], tangent: [1.0, 0.0], rotation_deg: 0.0, speed: 0.0 };
    }
    if time_sec <= path.keyframes[0].time {
        return path.keyframes[0];
    }
    if let Some(&last) = path.keyframes.last() {
        if time_sec >= last.time {
            return last;
        }
    }
    for w in path.keyframes.windows(2) {
        if time_sec >= w[0].time && time_sec <= w[1].time {
            let dt = (w[1].time - w[0].time).max(1e-9);
            let f = ((time_sec - w[0].time) / dt).clamp(0.0, 1.0);
            return SketchKeyframe {
                time: time_sec,
                pos: [w[0].pos[0] + (w[1].pos[0] - w[0].pos[0]) * f, w[0].pos[1] + (w[1].pos[1] - w[0].pos[1]) * f],
                tangent: [
                    w[0].tangent[0] + (w[1].tangent[0] - w[0].tangent[0]) * f,
                    w[0].tangent[1] + (w[1].tangent[1] - w[0].tangent[1]) * f,
                ],
                rotation_deg: w[0].rotation_deg + (w[1].rotation_deg - w[0].rotation_deg) * f,
                speed: w[0].speed + (w[1].speed - w[0].speed) * f,
            };
        }
    }
    path.keyframes[0]
}

#[cfg(test)]
mod tests {
    use super::{MotionSketchConfig, SketchSample, record_motion_sketch, sample_recorded_path, simplify_rdp};

    #[test]
    fn rdp_simplifies_noisy_line_and_auto_orients_smoothly() {
        let mut raw = Vec::new();
        for i in 0..=40 {
            let t = i as f64 * 0.05;
            let ang = t * 1.5;
            raw.push(SketchSample { time: t, pos: [200.0 + ang.cos() * 100.0, 200.0 + ang.sin() * 100.0] });
        }
        let simple = simplify_rdp(&raw, 4.0);
        assert!(simple.len() < raw.len(), "RDP should reduce sample count: {} vs {}", simple.len(), raw.len());

        let recorded = record_motion_sketch(&raw, &MotionSketchConfig { rdp_epsilon: 2.5, sample_rate_fps: 30.0, auto_orient: true, ..MotionSketchConfig::default() });
        assert!(recorded.keyframes.len() >= 30);
        assert!(recorded.total_length > 250.0);
        // Verify continuous unwrapped rotation (no sudden 360-degree jumps).
        for w in recorded.keyframes.windows(2) {
            assert!((w[1].rotation_deg - w[0].rotation_deg).abs() < 45.0);
        }
        let mid = sample_recorded_path(&recorded, 1.0);
        assert!(mid.speed > 50.0);
    }
}
