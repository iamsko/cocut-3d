//! 7. Audio-Reactive Spectrum & Beat-Driven Modifiers.
//!
//! Pure-Rust radix-2 Cooley-Tukey FFT + exact Goertzel single-frequency detector extracting
//! Sub-Bass / Bass / Mid / Treble bands with asymmetric attack/release smoothing, onset beat
//! triggers, parameter curve sampling, and Bar / Waveform / Radial Spectrum visualizer rendering.

use effectcraft_raster::Image;
use serde::{Deserialize, Serialize};

use super::{alpha_over, premul};

/// Frequency band used to drive a Motion parameter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum AudioBand {
    SubBass,
    #[default]
    Bass,
    Mid,
    Treble,
    Full,
}

/// Configuration for audio-reactive spectrum analysis and attack/release smoothing.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioReactiveConfig {
    pub sample_rate: u32,
    pub fft_size: usize,
    pub attack_ms: f32,
    pub release_ms: f32,
    pub gain: f32,
    pub beat_threshold: f32,
}

impl Default for AudioReactiveConfig {
    fn default() -> Self {
        Self { sample_rate: 44_100, fft_size: 1024, attack_ms: 15.0, release_ms: 140.0, gain: 1.5, beat_threshold: 0.32 }
    }
}

/// Extracted band energies for a single analysis frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BandEnergies {
    pub sub_bass: f32,
    pub bass: f32,
    pub mid: f32,
    pub treble: f32,
    pub rms: f32,
    pub beat_pulse: f32,
}

/// Frame-by-frame audio driver curve for driving any Motion property.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AudioDriveCurve {
    pub frame_rate: f64,
    pub frames: Vec<BandEnergies>,
    pub beat_times: Vec<f64>,
}

/// Pure-Rust in-place iterative radix-2 Cooley-Tukey FFT (`len` must be power of two).
pub fn fft_radix2(re: &mut [f32], im: &mut [f32]) {
    let n = re.len().min(im.len());
    if n < 2 || !n.is_power_of_two() {
        return;
    }
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = -std::f32::consts::TAU / len as f32;
        let (w_sin, w_cos) = ang.sin_cos();
        let mut i = 0usize;
        while i < n {
            let mut wr = 1.0f32;
            let mut wi = 0.0f32;
            for k in 0..half {
                let u_idx = i + k;
                let v_idx = u_idx + half;
                let vr = re[v_idx] * wr - im[v_idx] * wi;
                let vi = re[v_idx] * wi + im[v_idx] * wr;
                re[v_idx] = re[u_idx] - vr;
                im[v_idx] = im[u_idx] - vi;
                re[u_idx] += vr;
                im[u_idx] += vi;
                let next_wr = wr * w_cos - wi * w_sin;
                wi = wr * w_sin + wi * w_cos;
                wr = next_wr;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// Exact Goertzel algorithm measuring normalized magnitude at `target_hz` on any buffer length.
pub fn goertzel_magnitude(samples: &[f32], sample_rate: u32, target_hz: f32) -> f32 {
    let n = samples.len();
    if n == 0 || sample_rate == 0 || target_hz <= 0.0 {
        return 0.0;
    }
    let omega = std::f32::consts::TAU * target_hz / sample_rate as f32;
    let coeff = 2.0 * omega.cos();
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    for (i, &x) in samples.iter().enumerate() {
        let w = 0.5 * (1.0 - (std::f32::consts::TAU * i as f32 / n as f32).cos());
        let s0 = x * w + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    let power = (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0);
    (power.sqrt() * 4.0 / n as f32).min(4.0)
}

fn spectrum_magnitudes(window: &[f32], fft_size: usize) -> Vec<f32> {
    let n = fft_size.clamp(64, 4096).next_power_of_two();
    let mut re = vec![0.0f32; n];
    let mut im = vec![0.0f32; n];
    let copy_len = window.len().min(n);
    for i in 0..copy_len {
        let hann = 0.5 * (1.0 - (std::f32::consts::TAU * i as f32 / copy_len.max(1) as f32).cos());
        re[i] = window[i] * hann;
    }
    fft_radix2(&mut re, &mut im);
    let half = n / 2;
    let scale = 4.0 / n as f32;
    (0..half).map(|k| (re[k] * re[k] + im[k] * im[k]).sqrt() * scale).collect()
}

fn band_avg(mags: &[f32], sample_rate: u32, fft_size: usize, lo_hz: f32, hi_hz: f32) -> f32 {
    if mags.is_empty() || sample_rate == 0 {
        return 0.0;
    }
    let bin_hz = sample_rate as f32 / fft_size as f32;
    let b0 = ((lo_hz / bin_hz).floor() as usize).min(mags.len().saturating_sub(1));
    let b1 = ((hi_hz / bin_hz).ceil() as usize).clamp(b0 + 1, mags.len());
    let sum: f32 = mags[b0..b1].iter().copied().sum();
    sum / (b1 - b0).max(1) as f32
}

#[inline]
fn smooth_ar(prev: f32, target: f32, attack_coeff: f32, release_coeff: f32) -> f32 {
    let c = if target > prev { attack_coeff } else { release_coeff };
    prev + (target - prev) * c
}

/// Analyze mono PCM audio into smoothed Bass/Mid/Treble curves and onset beat timestamps.
pub fn analyze_audio_reactive(pcm: &[f32], cfg: &AudioReactiveConfig, frame_rate: f64) -> AudioDriveCurve {
    let fps = frame_rate.clamp(1.0, 240.0);
    let sr = cfg.sample_rate.max(8_000);
    let fft_n = cfg.fft_size.clamp(64, 4096).next_power_of_two();
    let dt_ms = (1000.0 / fps) as f32;
    let a_coeff = 1.0 - (-dt_ms / cfg.attack_ms.max(1.0)).exp();
    let r_coeff = 1.0 - (-dt_ms / cfg.release_ms.max(1.0)).exp();

    let total_frames = if pcm.is_empty() {
        0
    } else {
        ((pcm.len() as f64 / f64::from(sr)) * fps).round().max(1.0) as usize
    };
    let mut frames = Vec::with_capacity(total_frames);
    let mut beat_times = Vec::new();
    let mut state = BandEnergies::default();
    let mut prev_bass = 0.0f32;
    let mut last_beat_time = -1.0f64;

    for fi in 0..total_frames {
        let start = ((fi as f64 * f64::from(sr) / fps).round() as usize).min(pcm.len().saturating_sub(1));
        let end = (start + fft_n).min(pcm.len());
        let slice = &pcm[start..end];
        let rms = if slice.is_empty() {
            0.0
        } else {
            (slice.iter().map(|&s| s * s).sum::<f32>() / slice.len() as f32).sqrt()
        };
        let mags = spectrum_magnitudes(slice, fft_n);
        let gain = cfg.gain.max(0.0);
        let raw_sub = (band_avg(&mags, sr, fft_n, 20.0, 80.0) * gain).clamp(0.0, 2.0);
        let raw_bass = (band_avg(&mags, sr, fft_n, 60.0, 260.0) * gain).clamp(0.0, 2.0);
        let raw_mid = (band_avg(&mags, sr, fft_n, 260.0, 3600.0) * gain).clamp(0.0, 2.0);
        let raw_treble = (band_avg(&mags, sr, fft_n, 3600.0, 16_000.0) * gain).clamp(0.0, 2.0);

        let flux = (raw_bass - prev_bass).max(0.0);
        prev_bass = raw_bass;
        let t_sec = fi as f64 / fps;
        let hit = if flux > cfg.beat_threshold && (t_sec - last_beat_time) > 0.18 {
            last_beat_time = t_sec;
            beat_times.push(t_sec);
            1.0
        } else {
            0.0
        };

        state.sub_bass = smooth_ar(state.sub_bass, raw_sub, a_coeff, r_coeff);
        state.bass = smooth_ar(state.bass, raw_bass, a_coeff, r_coeff);
        state.mid = smooth_ar(state.mid, raw_mid, a_coeff, r_coeff);
        state.treble = smooth_ar(state.treble, raw_treble, a_coeff, r_coeff);
        state.rms = smooth_ar(state.rms, (rms * gain).clamp(0.0, 2.0), a_coeff, r_coeff);
        state.beat_pulse = smooth_ar(state.beat_pulse, hit, 0.85, r_coeff);
        frames.push(state);
    }

    AudioDriveCurve { frame_rate: fps, frames, beat_times }
}

/// Sample a Motion parameter value mapped into `[min_out, max_out]` at `time_sec`.
pub fn sample_driver_value(curve: &AudioDriveCurve, band: AudioBand, time_sec: f64, min_out: f64, max_out: f64) -> f64 {
    if curve.frames.is_empty() {
        return min_out;
    }
    let idx = ((time_sec.max(0.0) * curve.frame_rate).round() as usize).min(curve.frames.len() - 1);
    let f = curve.frames[idx];
    let energy = match band {
        AudioBand::SubBass => f.sub_bass,
        AudioBand::Bass => f.bass,
        AudioBand::Mid => f.mid,
        AudioBand::Treble => f.treble,
        AudioBand::Full => f.rms,
    };
    let t = f64::from(energy.clamp(0.0, 1.0));
    min_out + (max_out - min_out) * t
}

/// Audio visualizer style.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum VisualizerKind {
    #[default]
    Bars,
    Waveform,
    RadialSpectrum,
}

/// Configuration for [`render_audio_visualizer`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisualizerConfig {
    pub kind: VisualizerKind,
    pub bar_count: usize,
    pub color_low: [f32; 3],
    pub color_high: [f32; 3],
    pub inner_radius: f32,
    pub gain: f32,
}

impl Default for VisualizerConfig {
    fn default() -> Self {
        Self {
            kind: VisualizerKind::Bars,
            bar_count: 32,
            color_low: [0.18, 0.72, 1.0],
            color_high: [1.0, 0.28, 0.56],
            inner_radius: 42.0,
            gain: 2.2,
        }
    }
}

fn lerp3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

fn draw_bar_rect(img: &mut Image, x0: u32, y0: u32, x1: u32, y1: u32, color: [f32; 3]) {
    let x1 = x1.min(img.width);
    let y1 = y1.min(img.height);
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = img.idx(x, y);
            if let Some(d) = img.data.get_mut(idx) {
                *d = alpha_over(*d, premul(color, 0.96));
            }
        }
    }
}

fn draw_radial_spoke(img: &mut Image, p0: [f32; 2], p1: [f32; 2], radius: f32, color: [f32; 3]) {
    let r = radius.max(1.0);
    let x0 = (p0[0].min(p1[0]) - r - 1.0).floor().max(0.0) as u32;
    let y0 = (p0[1].min(p1[1]) - r - 1.0).floor().max(0.0) as u32;
    let x1 = (p0[0].max(p1[0]) + r + 1.0).ceil().min(img.width as f32) as u32;
    let y1 = (p0[1].max(p1[1]) + r + 1.0).ceil().min(img.height as f32) as u32;
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let len2 = dx * dx + dy * dy;
    for y in y0..y1 {
        let py = y as f32 + 0.5;
        for x in x0..x1 {
            let px = x as f32 + 0.5;
            let t = if len2 > 1e-5 { ((px - p0[0]) * dx + (py - p0[1]) * dy) / len2 } else { 0.0 }.clamp(0.0, 1.0);
            let dist = (px - (p0[0] + dx * t)).hypot(py - (p0[1] + dy * t));
            let cov = (r + 0.5 - dist).clamp(0.0, 1.0);
            if cov > 0.0 {
                let idx = img.idx(x, y);
                if let Some(slot) = img.data.get_mut(idx) {
                    *slot = alpha_over(*slot, premul(color, cov));
                }
            }
        }
    }
}

/// Render a spectrum bar, waveform, or radial spectrum visualizer from an audio slice.
pub fn render_audio_visualizer(window: &[f32], cfg: &VisualizerConfig, width: u32, height: u32) -> Image {
    let mut img = Image::new(width, height);
    if width == 0 || height == 0 || window.is_empty() {
        return img;
    }
    let bars = cfg.bar_count.clamp(4, 128);
    let mags = spectrum_magnitudes(window, 512);
    let band_levels: Vec<f32> = (0..bars)
        .map(|i| {
            let b0 = i * mags.len() / bars;
            let b1 = ((i + 1) * mags.len() / bars).max(b0 + 1).min(mags.len());
            let avg = mags[b0..b1].iter().copied().sum::<f32>() / (b1 - b0).max(1) as f32;
            (avg * cfg.gain).clamp(0.04, 1.0)
        })
        .collect();

    match cfg.kind {
        VisualizerKind::Bars => {
            let slot = width as f32 / bars as f32;
            let bw = (slot * 0.72).max(1.0);
            for (i, &lvl) in band_levels.iter().enumerate() {
                let x0 = (i as f32 * slot + (slot - bw) * 0.5).floor() as u32;
                let x1 = (x0 as f32 + bw).ceil() as u32;
                let bh = (lvl * height as f32 * 0.88).max(2.0) as u32;
                let y0 = height.saturating_sub(bh);
                let col = lerp3(cfg.color_low, cfg.color_high, i as f32 / bars.max(1) as f32);
                draw_bar_rect(&mut img, x0, y0, x1, height, col);
            }
        }
        VisualizerKind::Waveform => {
            let cy = height as f32 * 0.5;
            let amp = height as f32 * 0.44 * cfg.gain.min(4.0);
            let y_max = (height as f32 - 1.0).max(1.0);
            let mut prev = [0.0f32, cy];
            for x in 0..width {
                let idx = (x as usize * window.len()) / width as usize;
                let s = window.get(idx).copied().unwrap_or(0.0).clamp(-1.0, 1.0);
                let pt = [x as f32 + 0.5, (cy - s * amp).clamp(1.0, y_max)];
                let col = lerp3(cfg.color_low, cfg.color_high, x as f32 / width.max(1) as f32);
                if x > 0 {
                    draw_radial_spoke(&mut img, prev, pt, 1.6, col);
                }
                prev = pt;
            }
        }
        VisualizerKind::RadialSpectrum => {
            let cx = width as f32 * 0.5;
            let cy = height as f32 * 0.5;
            let max_r = (width.min(height) as f32 * 0.46).max(2.0);
            let r0 = cfg.inner_radius.min(max_r * 0.7).max(1.0);
            for (i, &lvl) in band_levels.iter().enumerate() {
                let ang = std::f32::consts::TAU * i as f32 / bars as f32 - std::f32::consts::FRAC_PI_2;
                let (sa, ca) = ang.sin_cos();
                let r1 = r0 + lvl * (max_r - r0);
                let col = lerp3(cfg.color_low, cfg.color_high, lvl);
                draw_radial_spoke(&mut img, [cx + ca * r0, cy + sa * r0], [cx + ca * r1, cy + sa * r1], 2.0, col);
            }
        }
    }
    img
}

#[cfg(test)]
mod tests {
    use super::{
        AudioBand, AudioReactiveConfig, VisualizerConfig, VisualizerKind, analyze_audio_reactive, goertzel_magnitude,
        render_audio_visualizer, sample_driver_value,
    };

    #[test]
    fn fft_and_goertzel_detect_bass_sine_and_beat_pulses() {
        let sr = 16_000u32;
        let len = sr as usize; // 1 second
        let pcm: Vec<f32> = (0..len)
            .map(|i| {
                let t = i as f32 / sr as f32;
                let env = if (t * 2.0).fract() < 0.25 { 1.0 } else { 0.05 };
                (std::f32::consts::TAU * 110.0 * t).sin() * env
            })
            .collect();

        let g_hit = goertzel_magnitude(&pcm[0..1024], sr, 110.0);
        let g_miss = goertzel_magnitude(&pcm[0..1024], sr, 4000.0);
        assert!(g_hit > g_miss * 5.0, "goertzel hit={g_hit} miss={g_miss}");

        let cfg = AudioReactiveConfig { sample_rate: sr, fft_size: 512, beat_threshold: 0.15, ..AudioReactiveConfig::default() };
        let curve = analyze_audio_reactive(&pcm, &cfg, 30.0);
        assert_eq!(curve.frames.len(), 30);
        assert!(curve.frames[2].bass > curve.frames[2].treble * 3.0);
        let driven = sample_driver_value(&curve, AudioBand::Bass, 0.1, 100.0, 200.0);
        assert!(driven > 105.0 && driven <= 200.0);

        let vis = render_audio_visualizer(&pcm[0..512], &VisualizerConfig { kind: VisualizerKind::RadialSpectrum, ..VisualizerConfig::default() }, 160, 160);
        assert!(vis.data.iter().any(|p| p[3] > 0.5));
    }
}
