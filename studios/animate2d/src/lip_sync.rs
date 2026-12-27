//! Pure-Rust automatic voiceover lip-sync engine: radix-2 FFT formant-ratio and
//! band-energy phoneme analyzer mapping mono/stereo PCM buffers into Preston Blair
//! 9-mouth visemes (`Rest`, `A`, `E`, `I`, `O`, `U`, `MBP`, `FV`, `L`) with
//! co-articulation smoothing and editable timeline keyframes.

use std::f32::consts::TAU;

use serde::{Deserialize, Serialize};

use crate::math::{Rgba8, Vec2, blend_over_pixel, f32_to_u8, sanitize_f32};

/// Classic Preston Blair 9-mouth cartoon viseme taxonomy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Viseme {
    #[default]
    Rest,
    A,
    E,
    I,
    O,
    U,
    Mbp,
    Fv,
    L,
}

impl Viseme {
    pub const ALL: [Self; 9] = [
        Self::Rest,
        Self::A,
        Self::E,
        Self::I,
        Self::O,
        Self::U,
        Self::Mbp,
        Self::Fv,
        Self::L,
    ];

    pub const fn code(self) -> &'static str {
        match self {
            Self::Rest => "Rest",
            Self::A => "A",
            Self::E => "E",
            Self::I => "I",
            Self::O => "O",
            Self::U => "U",
            Self::Mbp => "MBP",
            Self::Fv => "FV",
            Self::L => "L",
        }
    }

    pub const fn phoneme_hint(self) -> &'static str {
        match self {
            Self::Rest => "Silence / Closed",
            Self::A => "ah / father",
            Self::E => "eh / bed",
            Self::I => "ee / see",
            Self::O => "oh / go",
            Self::U => "oo / boot",
            Self::Mbp => "M / B / P",
            Self::Fv => "F / V",
            Self::L => "L / D / T / N",
        }
    }

    /// Normalized `(width_scale, height_open)` mouth shape proportions for preview & rigging.
    pub const fn mouth_proportions(self) -> (f32, f32) {
        match self {
            Self::Rest => (0.65, 0.08),
            Self::A => (0.85, 0.95),
            Self::E => (0.95, 0.52),
            Self::I => (1.00, 0.30),
            Self::O => (0.58, 0.78),
            Self::U => (0.38, 0.42),
            Self::Mbp => (0.72, 0.04),
            Self::Fv => (0.78, 0.24),
            Self::L => (0.76, 0.46),
        }
    }
}

/// Configuration for voiceover PCM acoustic lip-sync analysis.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LipSyncConfig {
    pub sample_rate: u32,
    pub channels: u16,
    pub fps: f32,
    pub silence_threshold_db: f32,
    /// Temporal neighbor consensus radius (`0..=3` frames) for co-articulation smoothing.
    pub coarticulation_frames: u32,
    /// Minimum consecutive frame hold for non-rest visemes to avoid chatter.
    pub min_hold_frames: u32,
}

impl Default for LipSyncConfig {
    fn default() -> Self {
        Self {
            sample_rate: 48_000,
            channels: 1,
            fps: 24.0,
            silence_threshold_db: -42.0,
            coarticulation_frames: 1,
            min_hold_frames: 2,
        }
    }
}

/// Editable timeline keyframe on a character's lip-sync track.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LipSyncKeyframe {
    pub frame: u32,
    pub viseme: Viseme,
    pub confidence: f32,
    pub mouth_open: f32,
    pub f1_hz: f32,
    pub f2_hz: f32,
    #[serde(default)]
    pub locked: bool,
}

/// Complete lip-sync track generated from voiceover PCM or edited by hand.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LipSyncTrack {
    pub fps: f32,
    pub total_frames: u32,
    pub keyframes: Vec<LipSyncKeyframe>,
}

impl LipSyncTrack {
    /// Sample the active viseme at `frame` via binary search on sorted keyframes.
    pub fn viseme_at(&self, frame: u32) -> Viseme {
        if self.keyframes.is_empty() {
            return Viseme::Rest;
        }
        let pos = self.keyframes.partition_point(|k| k.frame <= frame);
        if pos == 0 {
            Viseme::Rest
        } else {
            self.keyframes[pos - 1].viseme
        }
    }

    /// Insert or replace a manual keyframe (marked `locked = true`).
    pub fn set_manual_keyframe(&mut self, frame: u32, viseme: Viseme) {
        let (_, open) = viseme.mouth_proportions();
        let entry = LipSyncKeyframe {
            frame,
            viseme,
            confidence: 1.0,
            mouth_open: open,
            f1_hz: 0.0,
            f2_hz: 0.0,
            locked: true,
        };
        if let Some(existing) = self.keyframes.iter_mut().find(|k| k.frame == frame) {
            *existing = entry;
        } else {
            let at = self.keyframes.partition_point(|k| k.frame < frame);
            self.keyframes.insert(at, entry);
        }
        if frame >= self.total_frames {
            self.total_frames = frame.saturating_add(1);
        }
    }

    pub fn remove_keyframe(&mut self, frame: u32) -> bool {
        if let Some(pos) = self.keyframes.iter().position(|k| k.frame == frame) {
            self.keyframes.remove(pos);
            true
        } else {
            false
        }
    }
}

/// Per-frame acoustic snapshot extracted before smoothing and run-length compression.
#[derive(Clone, Copy)]
struct FrameFeatures {
    viseme: Viseme,
    confidence: f32,
    energy: f32,
    f1_hz: f32,
    f2_hz: f32,
}

/// Convert any mono or stereo interleaved f32 PCM voiceover buffer into Preston Blair
/// 9-mouth viseme keyframes with co-articulation smoothing.
pub fn analyze_voiceover_pcm(samples: &[f32], cfg: &LipSyncConfig) -> LipSyncTrack {
    let sr = cfg.sample_rate.clamp(8_000, 192_000);
    let ch = usize::from(cfg.channels.clamp(1, 8));
    let fps = sanitize_f32(cfg.fps, 24.0).clamp(1.0, 120.0);
    let total_mono_samples = samples.len() / ch;
    if total_mono_samples == 0 {
        return LipSyncTrack { fps, total_frames: 0, keyframes: Vec::new() };
    }

    let hop = ((sr as f32) / fps).round().max(1.0) as usize;
    let frame_count = (total_mono_samples / hop).max(1);
    let fft_len = choose_fft_size(sr);
    let hann = build_hann_window(fft_len);
    let silence_rms = db_to_linear(sanitize_f32(cfg.silence_threshold_db, -42.0).clamp(-96.0, -6.0));

    // Reused scratch buffers — zero heap allocations inside the per-frame loop.
    let mut re = vec![0.0f32; fft_len];
    let mut im = vec![0.0f32; fft_len];
    let mut mag = vec![0.0f32; fft_len / 2];
    let mut raw_frames = Vec::with_capacity(frame_count);

    for f in 0..frame_count {
        let center_mono = f.saturating_mul(hop).saturating_add(hop / 2);
        let start_mono = center_mono.saturating_sub(fft_len / 2);
        let (rms, zcr) = fill_window_mono(samples, ch, start_mono, &hann, &mut re, &mut im);
        if rms < silence_rms {
            raw_frames.push(FrameFeatures {
                viseme: Viseme::Rest,
                confidence: 0.95,
                energy: 0.0,
                f1_hz: 0.0,
                f2_hz: 0.0,
            });
            continue;
        }
        fft_radix2_in_place(&mut re, &mut im);
        for k in 0..mag.len() {
            mag[k] = (re[k] * re[k] + im[k] * im[k]).sqrt();
        }
        raw_frames.push(classify_spectrum(&mag, sr as f32, fft_len as f32, rms, zcr));
    }

    let smoothed = apply_coarticulation_smoothing(
        &raw_frames,
        cfg.coarticulation_frames.min(3) as usize,
        cfg.min_hold_frames.clamp(1, 6) as usize,
    );
    let keyframes = compress_to_keyframes(&smoothed);

    LipSyncTrack { fps, total_frames: frame_count as u32, keyframes }
}

fn choose_fft_size(sample_rate: u32) -> usize {
    if sample_rate <= 16_000 {
        512
    } else if sample_rate <= 64_000 {
        1024
    } else {
        2048
    }
}

fn build_hann_window(n: usize) -> Vec<f32> {
    let denom = (n.saturating_sub(1)).max(1) as f32;
    (0..n).map(|i| 0.5 * (1.0 - (TAU * (i as f32) / denom).cos())).collect()
}

fn db_to_linear(db: f32) -> f32 {
    10.0f32.powf(db / 20.0)
}

fn fill_window_mono(
    samples: &[f32],
    channels: usize,
    start_mono: usize,
    hann: &[f32],
    re: &mut [f32],
    im: &mut [f32],
) -> (f32, f32) {
    let n = hann.len();
    let total_mono = samples.len() / channels;
    let inv_ch = 1.0 / (channels as f32);
    let mut sum_sq = 0.0f32;
    let mut zcr_hits = 0u32;
    let mut prev_s = 0.0f32;

    for i in 0..n {
        let idx_mono = start_mono + i;
        let s = if idx_mono < total_mono {
            let base = idx_mono * channels;
            let mut acc = 0.0f32;
            for c in 0..channels {
                acc += sanitize_f32(samples[base + c], 0.0);
            }
            acc * inv_ch
        } else {
            0.0
        };
        sum_sq += s * s;
        if i > 0 && ((s >= 0.0 && prev_s < 0.0) || (s < 0.0 && prev_s >= 0.0)) {
            zcr_hits += 1;
        }
        prev_s = s;
        re[i] = s * hann[i];
        im[i] = 0.0;
    }
    let rms = (sum_sq / (n.max(1) as f32)).sqrt();
    let zcr = (zcr_hits as f32) / (n.saturating_sub(1).max(1) as f32);
    (rms, zcr)
}

/// Pure-Rust in-place iterative Cooley-Tukey radix-2 FFT (`re.len() == im.len()`, power of 2).
fn fft_radix2_in_place(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    if n < 2 || !n.is_power_of_two() || im.len() != n {
        return;
    }
    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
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
        let step = -TAU / (len as f32);
        let (w_step_i, w_step_r) = step.sin_cos();
        let mut start = 0usize;
        while start < n {
            let mut wr = 1.0f32;
            let mut wi = 0.0f32;
            for k in 0..half {
                let u = start + k;
                let v = u + half;
                let tr = re[v] * wr - im[v] * wi;
                let ti = re[v] * wi + im[v] * wr;
                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] += tr;
                im[u] += ti;
                let next_wr = wr * w_step_r - wi * w_step_i;
                wi = wr * w_step_i + wi * w_step_r;
                wr = next_wr;
            }
            start += len;
        }
        len <<= 1;
    }
}

fn band_energy(mag: &[f32], bin_hz: f32, lo_hz: f32, hi_hz: f32) -> f32 {
    if mag.len() < 2 || bin_hz <= 0.0 {
        return 0.0;
    }
    let lo = ((lo_hz / bin_hz).floor() as usize).clamp(1, mag.len().saturating_sub(1));
    let hi = ((hi_hz / bin_hz).ceil() as usize).clamp(lo, mag.len().saturating_sub(1));
    let mut e = 0.0f32;
    for k in lo..=hi {
        e += mag[k] * mag[k];
    }
    e
}

fn peak_centroid_hz(mag: &[f32], bin_hz: f32, lo_hz: f32, hi_hz: f32) -> (f32, f32) {
    if mag.len() < 2 || bin_hz <= 0.0 {
        return (0.0, 0.0);
    }
    let lo = ((lo_hz / bin_hz).floor() as usize).clamp(1, mag.len().saturating_sub(1));
    let hi = ((hi_hz / bin_hz).ceil() as usize).clamp(lo, mag.len().saturating_sub(1));
    let mut best_k = lo;
    let mut best_m = -1.0f32;
    for k in lo..=hi {
        if mag[k] > best_m {
            best_m = mag[k];
            best_k = k;
        }
    }
    if best_m <= 1e-8 {
        return (0.0, 0.0);
    }
    let w_lo = best_k.saturating_sub(2).max(lo);
    let w_hi = (best_k + 2).min(hi);
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for k in w_lo..=w_hi {
        let w = mag[k] * mag[k];
        num += (k as f32) * bin_hz * w;
        den += w;
    }
    if den > 1e-12 { (num / den, best_m) } else { ((best_k as f32) * bin_hz, best_m) }
}

fn classify_spectrum(mag: &[f32], sample_rate: f32, fft_len: f32, rms: f32, zcr: f32) -> FrameFeatures {
    let bin_hz = sample_rate / fft_len.max(1.0);
    let e_nasal = band_energy(mag, bin_hz, 70.0, 265.0);
    let e_formant = band_energy(mag, bin_hz, 270.0, 3400.0);
    let e_fric = band_energy(mag, bin_hz, 3200.0, 7800.0);
    let e_total = (e_nasal + e_formant + e_fric).max(1e-12);

    let fric_ratio = e_fric / e_total;
    let nasal_ratio = e_nasal / e_total;
    let norm_energy = (rms * 4.0).clamp(0.0, 1.0);

    // 1. Labiodental / unvoiced fricative ("F", "V", "S"-like burst).
    if fric_ratio > 0.36 && zcr > 0.13 {
        return FrameFeatures {
            viseme: Viseme::Fv,
            confidence: fric_ratio.clamp(0.55, 0.98),
            energy: norm_energy,
            f1_hz: 0.0,
            f2_hz: 4500.0,
        };
    }

    // 2. Bilabial closure / nasal murmur ("M", "B", "P" — energy concentrated below 265 Hz).
    if nasal_ratio > 0.72 && (e_formant / e_total) < 0.24 {
        return FrameFeatures {
            viseme: Viseme::Mbp,
            confidence: nasal_ratio.clamp(0.55, 0.96),
            energy: norm_energy,
            f1_hz: 180.0,
            f2_hz: 0.0,
        };
    }

    // 3. Extract primary vocal-tract formants F1 and F2.
    let (f1_hz, _) = peak_centroid_hz(mag, bin_hz, 210.0, 1080.0);
    let f2_search_lo = (f1_hz + 240.0).max(620.0);
    let (f2_hz, f2_peak) = peak_centroid_hz(mag, bin_hz, f2_search_lo, 3300.0);

    let viseme = classify_formant_pair(f1_hz, f2_hz, f2_peak, mag, bin_hz);
    FrameFeatures {
        viseme,
        confidence: (0.65 + 0.30 * norm_energy).clamp(0.5, 0.96),
        energy: norm_energy,
        f1_hz,
        f2_hz,
    }
}

fn classify_formant_pair(f1_hz: f32, f2_hz: f32, f2_peak: f32, mag: &[f32], bin_hz: f32) -> Viseme {
    if f1_hz >= 630.0 {
        // High F1: open jaw -> "A" ("ah") unless F2 is very high -> "E" ("ae/eh").
        if f2_hz >= 1720.0 && f2_peak > 1e-4 {
            Viseme::E
        } else {
            Viseme::A
        }
    } else if f1_hz < 425.0 {
        // Low F1: narrow jaw -> distinguish "I" (high F2), "L" (mid F2), "U" (low F2).
        if f2_hz >= 2100.0 && f2_peak > 1e-4 {
            Viseme::I
        } else if f2_hz >= 1150.0 && f2_peak > 1e-4 {
            Viseme::L
        } else {
            Viseme::U
        }
    } else {
        // Mid F1 (425..630 Hz): distinguish "E" (high F2), "L" (mid F2), "O" (low F2).
        let e_mid_hi = band_energy(mag, bin_hz, 1650.0, 2900.0);
        let e_mid_lo = band_energy(mag, bin_hz, 650.0, 1250.0);
        if f2_hz >= 1700.0 && e_mid_hi > e_mid_lo * 0.35 {
            Viseme::E
        } else if f2_hz >= 1250.0 && f2_hz < 1700.0 {
            Viseme::L
        } else {
            Viseme::O
        }
    }
}

fn apply_coarticulation_smoothing(
    raw: &[FrameFeatures],
    radius: usize,
    min_hold: usize,
) -> Vec<FrameFeatures> {
    if raw.is_empty() {
        return Vec::new();
    }
    let mut out = raw.to_vec();

    // Pass 1: temporal majority consensus within ±radius to remove single-frame spikes.
    if radius > 0 && raw.len() >= 3 {
        for i in 0..raw.len() {
            let lo = i.saturating_sub(radius);
            let hi = (i + radius).min(raw.len() - 1);
            let mut counts = [0u32; 9];
            for item in &raw[lo..=hi] {
                counts[viseme_index(item.viseme)] += 1;
            }
            let cur_idx = viseme_index(raw[i].viseme);
            let mut best_idx = cur_idx;
            let mut best_count = counts[cur_idx];
            for (vi, &cnt) in counts.iter().enumerate() {
                if cnt > best_count {
                    best_count = cnt;
                    best_idx = vi;
                }
            }
            out[i].viseme = Viseme::ALL[best_idx];
        }
    }

    // Pass 2: enforce minimum hold duration on short transient islands.
    if min_hold > 1 && out.len() > min_hold {
        let mut i = 0usize;
        while i < out.len() {
            let v = out[i].viseme;
            let mut j = i + 1;
            while j < out.len() && out[j].viseme == v {
                j += 1;
            }
            let run_len = j - i;
            if run_len < min_hold && i > 0 {
                let prev_v = out[i - 1].viseme;
                for item in &mut out[i..j] {
                    item.viseme = prev_v;
                }
            }
            i = j;
        }
    }
    out
}

fn viseme_index(v: Viseme) -> usize {
    match v {
        Viseme::Rest => 0,
        Viseme::A => 1,
        Viseme::E => 2,
        Viseme::I => 3,
        Viseme::O => 4,
        Viseme::U => 5,
        Viseme::Mbp => 6,
        Viseme::Fv => 7,
        Viseme::L => 8,
    }
}

fn compress_to_keyframes(frames: &[FrameFeatures]) -> Vec<LipSyncKeyframe> {
    let mut out = Vec::new();
    let mut last_v: Option<Viseme> = None;
    for (idx, feat) in frames.iter().enumerate() {
        if last_v != Some(feat.viseme) {
            let (_, open) = feat.viseme.mouth_proportions();
            out.push(LipSyncKeyframe {
                frame: idx as u32,
                viseme: feat.viseme,
                confidence: feat.confidence,
                mouth_open: (open * (0.5 + 0.5 * feat.energy)).clamp(0.0, 1.0),
                f1_hz: feat.f1_hz,
                f2_hz: feat.f2_hz,
                locked: false,
            });
            last_v = Some(feat.viseme);
        }
    }
    out
}

/// Rasterize a clean Preston Blair mouth shape centered at `anchor` into an RGBA8 buffer.
pub fn rasterize_viseme_mouth_rgba(
    buf: &mut [u8],
    width: u32,
    height: u32,
    anchor: Vec2,
    radius_px: f32,
    viseme: Viseme,
) {
    if width == 0 || height == 0 {
        return;
    }
    let expected = (width as usize).saturating_mul(height as usize).saturating_mul(4);
    if buf.len() < expected {
        return;
    }
    let (ws, hs) = viseme.mouth_proportions();
    let rx = (sanitize_f32(radius_px, 18.0) * ws).clamp(3.0, 256.0);
    let ry = (sanitize_f32(radius_px, 18.0) * hs).clamp(1.5, 256.0);
    let pad = 2.0f32;

    let min_x = (anchor.x - rx - pad).floor().max(0.0) as u32;
    let max_x = (anchor.x + rx + pad).ceil().min((width.saturating_sub(1)) as f32) as u32;
    let min_y = (anchor.y - ry - pad).floor().max(0.0) as u32;
    let max_y = (anchor.y + ry + pad).ceil().min((height.saturating_sub(1)) as f32) as u32;
    if min_x > max_x || min_y > max_y {
        return;
    }

    let lip_col = Rgba8::new(224, 98, 112, 255);
    let interior_col = Rgba8::new(42, 22, 30, 255);
    let teeth_col = Rgba8::new(244, 242, 236, 255);
    let show_teeth = matches!(viseme, Viseme::E | Viseme::I | Viseme::Fv | Viseme::L);

    for y in min_y..=max_y {
        let dy = (y as f32 + 0.5 - anchor.y) / ry;
        let row = (y as usize) * (width as usize);
        for x in min_x..=max_x {
            let dx = (x as f32 + 0.5 - anchor.x) / rx;
            let r2 = dx * dx + dy * dy;
            if r2 > 1.25 {
                continue;
            }
            let r = r2.sqrt();
            let cov = ((1.08 - r) * 6.0).clamp(0.0, 1.0);
            if cov <= 0.0 {
                continue;
            }
            let base = if r > 0.78 {
                lip_col
            } else if show_teeth && dy < -0.15 {
                teeth_col
            } else {
                interior_col
            };
            let src = Rgba8::new(base.r, base.g, base.b, f32_to_u8(f32::from(base.a) * cov));
            let idx = (row + x as usize) * 4;
            blend_over_pixel(&mut buf[idx..idx + 4], src);
        }
    }
}
