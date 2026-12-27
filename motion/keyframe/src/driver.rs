//! Procedural property drivers: non-destructive modifiers that stack on top of a property's
//! keyframes (springs, bounces, wiggle, pendulum, orbit, pump).
//!
//! Every driver is a closed-form function of time, so the result is the same at any frame rate,
//! when scrubbing backwards, and on every collaborator's machine. Nothing is simulated step by
//! step and nothing is baked into keyframes: removing the driver gives the keyframes back.
//!
//! Spring and bounce react to *kinks* in the keyframed motion: the points where the velocity
//! changes abruptly (a layer that stops dead on its last key, or starts from rest). The change
//! of velocity at a kink is the impulse the spring answers with.

use effectcraft_time::{TICKS_PER_SECOND, Tick};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value as Json};

use crate::{Interp, Keyframe, Value, evaluate, evaluate_orientation};

fn yes() -> bool {
    true
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_true(b: &bool) -> bool {
    *b
}

/// One entry of a property's driver stack.
#[derive(Clone, Debug, PartialEq)]
pub struct Driver {
    /// Unique in the project (allocated like property uids), so collaborators' edits to
    /// different drivers of one property merge.
    pub uid: u64,
    pub enabled: bool,
    pub kind: DriverKind,
    /// The stored form of a driver whose kind this version does not know
    /// ([`DriverKind::Unknown`]): written back as it was read, so opening and saving a newer
    /// project, or syncing it to collaborators, loses nothing.
    pub raw: Option<Box<Map<String, Json>>>,
}

impl Driver {
    pub fn new(uid: u64, kind: DriverKind) -> Driver {
        Driver { uid, enabled: true, kind, raw: None }
    }
}

/// The file form of a driver of a known kind.
#[derive(Serialize)]
struct Stored<'a> {
    uid: u64,
    #[serde(skip_serializing_if = "is_true")]
    enabled: bool,
    #[serde(flatten)]
    kind: &'a DriverKind,
}

#[derive(Deserialize)]
struct Read {
    uid: u64,
    #[serde(default = "yes")]
    enabled: bool,
    #[serde(flatten)]
    kind: DriverKind,
}

impl Serialize for Driver {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match (&self.kind, &self.raw) {
            (DriverKind::Unknown, raw) => {
                let mut m = raw.as_deref().cloned().unwrap_or_default();
                m.insert("uid".into(), Json::from(self.uid));
                if self.enabled {
                    m.remove("enabled");
                } else {
                    m.insert("enabled".into(), Json::Bool(false));
                }
                m.entry("kind").or_insert_with(|| Json::from("unknown"));
                m.serialize(s)
            }
            (kind, _) => Stored { uid: self.uid, enabled: self.enabled, kind }.serialize(s),
        }
    }
}

impl<'de> Deserialize<'de> for Driver {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Driver, D::Error> {
        use serde::de::Error;
        let m = Map::<String, Json>::deserialize(d)?;
        let known = m.get("kind").and_then(Json::as_str).is_some_and(|k| KNOWN_KINDS.contains(&k));
        if known {
            let r: Read = serde_json::from_value(Json::Object(m)).map_err(D::Error::custom)?;
            return Ok(Driver { uid: r.uid, enabled: r.enabled, kind: r.kind, raw: None });
        }
        let uid = m.get("uid").and_then(Json::as_u64).ok_or_else(|| D::Error::missing_field("uid"))?;
        let enabled = m.get("enabled").and_then(Json::as_bool).unwrap_or(true);
        Ok(Driver { uid, enabled, kind: DriverKind::Unknown, raw: Some(Box::new(m)) })
    }
}

/// The `kind` tags this version reads.
const KNOWN_KINDS: [&str; 8] = ["spring", "bounce", "wiggle", "pendulum", "orbit", "pump", "squashStretch", "lookAt"];

/// What a driver does. Tagged by `kind` in the project file.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum DriverKind {
    Spring(Spring),
    Bounce(Bounce),
    Wiggle(Wiggle),
    Pendulum(Pendulum),
    Orbit(Orbit),
    Pump(Pump),
    /// Scale stretches along the layer's motion. Needs the layer's Position, so the renderer
    /// evaluates it; [`apply`] leaves the value alone.
    SquashStretch(SquashStretch),
    /// Rotation turns towards another layer. Needs the other layer, so the renderer evaluates
    /// it; [`apply`] leaves the value alone.
    LookAt(LookAt),
    /// A driver written by a newer version: kept in the stack as it was read
    /// ([`Driver::raw`]), does nothing.
    #[serde(skip)]
    Unknown,
}

impl DriverKind {
    /// The `kind` tag of this driver, as written in the project file.
    pub fn tag(&self) -> &'static str {
        match self {
            DriverKind::Spring(_) => "spring",
            DriverKind::Bounce(_) => "bounce",
            DriverKind::Wiggle(_) => "wiggle",
            DriverKind::Pendulum(_) => "pendulum",
            DriverKind::Orbit(_) => "orbit",
            DriverKind::Pump(_) => "pump",
            DriverKind::SquashStretch(_) => "squashStretch",
            DriverKind::LookAt(_) => "lookAt",
            DriverKind::Unknown => "unknown",
        }
    }
}

/// A damped spring that carries the momentum of the keyframed motion: the value overshoots
/// where the keyframes stop and lags where they start. `damping` 1 glides to rest without
/// ringing (inertia): it still coasts a little past the key, then eases back; lower values ring.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Spring {
    /// Oscillations per second.
    pub frequency: f64,
    /// Damping ratio: 0.02 (rings for a long time) to 1 (coasts and eases back, no ringing).
    pub damping: f64,
    /// Strength of the reaction; 0 turns it off, negative reverses it.
    pub amount: f64,
}

impl Default for Spring {
    fn default() -> Spring {
        Spring { frequency: 3.0, damping: 0.35, amount: 1.0 }
    }
}

/// The value bounces back off the keyframe it arrives at, like a ball on a floor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Bounce {
    /// Share of the speed kept by each bounce (0.05 to 0.95).
    pub elasticity: f64,
    /// Seconds the first bounce lasts.
    pub period: f64,
    pub amount: f64,
}

impl Default for Bounce {
    fn default() -> Bounce {
        Bounce { elasticity: 0.55, period: 0.35, amount: 1.0 }
    }
}

/// Smooth random motion around the keyframed value.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Wiggle {
    /// Wiggles per second.
    pub frequency: f64,
    /// Largest distance from the keyframed value, in the property's units.
    pub amplitude: f64,
    /// Layers of finer detail (1 to 4).
    pub octaves: u8,
    pub seed: u32,
    /// Share of the amplitude each dimension gets.
    pub axes: [f64; 3],
}

impl Default for Wiggle {
    fn default() -> Wiggle {
        Wiggle { frequency: 2.0, amplitude: 20.0, octaves: 1, seed: 0, axes: [1.0; 3] }
    }
}

/// A swing that dies out.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Pendulum {
    pub amplitude: f64,
    /// Swings per second.
    pub frequency: f64,
    /// How fast the swing dies out (per second); 0 swings forever.
    pub decay: f64,
    /// Degrees.
    pub phase: f64,
    /// Layer time the swing starts at, in seconds.
    pub start: f64,
    pub axes: [f64; 3],
}

impl Default for Pendulum {
    fn default() -> Pendulum {
        Pendulum { amplitude: 20.0, frequency: 1.0, decay: 0.0, phase: 0.0, start: 0.0, axes: [1.0, 0.0, 0.0] }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Plane {
    #[default]
    Xy,
    Xz,
    Yz,
}

/// The value circles around the keyframed point.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Orbit {
    pub radius: f64,
    /// Turns per second; negative turns the other way.
    pub rate: f64,
    /// Degrees.
    pub phase: f64,
    pub plane: Plane,
}

impl Default for Orbit {
    fn default() -> Orbit {
        Orbit { radius: 50.0, rate: 0.25, phase: 0.0, plane: Plane::Xy }
    }
}

/// A beat: the value is multiplied up on every beat and falls back before the next one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Pump {
    /// Beats per minute.
    pub bpm: f64,
    /// Share added on the beat (0.1 is +10 %).
    pub amount: f64,
    /// How fast the value falls back (per second).
    pub decay: f64,
    /// Layer time of the first beat, in seconds.
    pub offset: f64,
}

impl Default for Pump {
    fn default() -> Pump {
        Pump { bpm: 120.0, amount: 0.1, decay: 6.0, offset: 0.0 }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SquashStretch {
    /// Stretch per 1000 units/second of speed.
    pub amount: f64,
    /// Largest stretch (0.5 is +50 %).
    pub max: f64,
}

impl Default for SquashStretch {
    fn default() -> SquashStretch {
        SquashStretch { amount: 0.3, max: 0.5 }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LookAt {
    /// Layer id of the target.
    pub target: Option<u64>,
    /// Degrees added to the angle.
    pub offset: f64,
}

/// Most kinks one evaluation reads: the cost stays bounded on a property with a key on every
/// frame. Kinks are also dropped once their reaction has died out ([`Spring::horizon`]).
const MAX_KINKS: usize = 64;

fn comp3(v: &Value) -> [f64; 3] {
    match v {
        Value::Scalar(x) => [*x, 0.0, 0.0],
        Value::Vec2(x) => [x[0], x[1], 0.0],
        Value::Vec3(x) => *x,
        _ => [0.0; 3],
    }
}

/// The keyframed curve the drivers of a property react to.
#[derive(Clone, Copy)]
pub struct Curve<'a> {
    pub keys: &'a [Keyframe],
    /// The property moves along a motion path (Position, Anchor Point).
    pub spatial: bool,
    /// The property is a 3D Orientation, which turns along the shortest arc between its keys.
    pub orientation: bool,
}

impl Curve<'_> {
    fn at(&self, t: Tick) -> Option<[f64; 3]> {
        let v = if self.orientation { evaluate_orientation(self.keys, t) } else { evaluate(self.keys, t, self.spatial) };
        v.as_ref().map(comp3)
    }
}

/// `base` (the keyframed value of a property at layer time `t`) with the enabled `drivers`
/// applied in order. Only numeric values of one to three dimensions are driven. A driver
/// whose result is not a finite number is skipped; the others still apply.
pub fn apply(drivers: &[Driver], curve: Curve, base: Value, t: Tick) -> Value {
    if drivers.is_empty() || !matches!(base, Value::Scalar(_) | Value::Vec2(_) | Value::Vec3(_)) {
        return base;
    }
    let n = base.dims().min(3);
    let mut c = comp3(&base);
    for d in drivers.iter().filter(|d| d.enabled) {
        let mut next = c;
        d.kind.drive(&mut next, n, curve, t, d.uid);
        if next.iter().all(|x| x.is_finite()) {
            c = next;
        }
    }
    base.with_components(&c[..n])
}

/// A point where the keyframed velocity changes abruptly.
struct Kink {
    /// Seconds since the kink.
    tau: f64,
    /// Velocity before the key minus velocity after it, per dimension (units/second).
    dv: [f64; 3],
    /// The motion stops or nearly stops here (it arrives), rather than setting off or
    /// passing through.
    arriving: bool,
}

/// The kinks at the keys at or before `t` that are at most `horizon` seconds old, newest first.
///
/// A jump in the value is not a velocity: a Hold key, or two keys closer than the sampling
/// step, contribute no speed on that side.
fn kinks(curve: Curve<'_>, t: Tick, horizon: f64) -> impl Iterator<Item = Kink> + '_ {
    let keys = curve.keys;
    let h = Tick(TICKS_PER_SECOND / 1000);
    let hs = h.seconds();
    let count = keys.partition_point(|k| k.time <= t);
    (0..count)
        .rev()
        .map_while(move |i| {
            let tau = t.0.saturating_sub(keys[i].time.0) as f64 / TICKS_PER_SECOND as f64;
            (tau <= horizon).then_some((i, tau))
        })
        .filter_map(move |(i, tau)| {
            let k = &keys[i];
            let apart = |a: &Keyframe, b: &Keyframe| b.time.0.saturating_sub(a.time.0) >= h.0;
            let moves_in = i.checked_sub(1).and_then(|j| keys.get(j)).is_some_and(|prev| prev.out_interp != Interp::Hold && apart(prev, k));
            let moves_out = k.out_interp != Interp::Hold && keys.get(i + 1).is_some_and(|next| apart(k, next));
            if !moves_in && !moves_out {
                return None;
            }
            let here = curve.at(k.time)?;
            let before = if moves_in { curve.at(Tick(k.time.0.saturating_sub(h.0)))? } else { here };
            let after = if moves_out { curve.at(Tick(k.time.0.saturating_add(h.0)))? } else { here };
            let (mut dv, mut vin, mut vout) = ([0.0; 3], 0.0, 0.0);
            for d in 0..3 {
                let (a, b) = ((here[d] - before[d]) / hs, (after[d] - here[d]) / hs);
                dv[d] = a - b;
                vin += a * a;
                vout += b * b;
            }
            let mag = dv.iter().map(|x| x * x).sum::<f64>();
            // Arriving: what is left of the speed is a quarter of it or less.
            (mag.is_finite() && mag > 1e-12).then_some(Kink { tau, dv, arriving: vout <= vin * 0.0625 })
        })
        .take(MAX_KINKS)
}

/// Clamp that also turns NaN into `lo`.
fn lim(x: f64, lo: f64, hi: f64) -> f64 {
    if x.is_nan() { lo } else { x.clamp(lo, hi) }
}

/// Largest magnitude accepted for a strength or size, so sums stay finite.
const BIG: f64 = 1e9;

impl Spring {
    fn rate(&self) -> (f64, f64) {
        (std::f64::consts::TAU * lim(self.frequency, 0.01, 60.0), lim(self.damping, 0.02, 1.0))
    }
    /// Displacement `tau` seconds after a unit change of velocity.
    fn impulse(&self, tau: f64) -> f64 {
        let (w, z) = self.rate();
        if z < 0.999 {
            let wd = w * (1.0 - z * z).sqrt();
            (-z * w * tau).exp() * (wd * tau).sin() / wd
        } else {
            tau * (-w * tau).exp()
        }
    }
    /// Seconds after which a kink's reaction is below a millionth of its size.
    fn horizon(&self) -> f64 {
        let (w, z) = self.rate();
        14.0 / (z * w)
    }
}

/// Most bounces of one arrival.
const MAX_BOUNCES: usize = 64;

impl Bounce {
    fn shape(&self) -> (f64, f64) {
        (lim(self.elasticity, 0.05, 0.95), lim(self.period, 0.02, 10.0))
    }
    /// Height `tau` seconds after arriving at `speed`, back towards where the motion came from.
    fn height(&self, tau: f64, speed: f64) -> f64 {
        let (e, first) = self.shape();
        let gravity = 2.0 * speed * e / first;
        let (mut left, mut up, mut len) = (tau, speed * e, first);
        for _ in 0..MAX_BOUNCES {
            if left < len {
                return up * left - 0.5 * gravity * left * left;
            }
            left -= len;
            up *= e;
            len *= e;
        }
        0.0
    }
    /// Seconds all the bounces of one arrival take.
    fn horizon(&self) -> f64 {
        let (e, first) = self.shape();
        first / (1.0 - e)
    }
}

/// A pseudo-random number in -1..1 for a lattice point (SplitMix64 finalizer).
fn lattice(seed: u64, i: i64) -> f64 {
    let mut z = seed ^ (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

/// Smooth noise in -1..1 with one lattice point per unit of `x`.
fn noise(seed: u64, x: f64) -> f64 {
    let i = x.floor();
    let f = x - i;
    let i = i as i64;
    let (a, b) = (lattice(seed, i), lattice(seed, i.wrapping_add(1)));
    a + (b - a) * f * f * (3.0 - 2.0 * f)
}

impl Wiggle {
    fn offset(&self, secs: f64, dim: usize, uid: u64) -> f64 {
        let octaves = self.octaves.clamp(1, 4);
        let freq = lim(self.frequency, 0.0, 120.0);
        let (mut sum, mut total, mut weight, mut f) = (0.0, 0.0, 1.0, freq);
        for o in 0..octaves {
            let seed = uid.wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ (u64::from(self.seed) << 32) ^ ((dim as u64) << 8) ^ u64::from(o);
            sum += weight * noise(seed, secs * f);
            total += weight;
            weight *= 0.5;
            f *= 2.0;
        }
        lim(self.amplitude, -BIG, BIG) * lim(self.axes[dim], -BIG, BIG) * sum / total
    }
}

impl Pump {
    /// The factor at layer time `t`. The beat is counted in ticks, so a frame that falls on a
    /// beat gets the full kick at every tempo.
    fn gain(&self, t: Tick) -> f64 {
        let beat = ((60.0 / lim(self.bpm, 1.0, 1000.0)) * TICKS_PER_SECOND as f64).round().max(1.0) as i64;
        let first = Tick::from_seconds_f64(lim(self.offset, -1e6, 1e6)).0;
        let tau = t.0.saturating_sub(first).rem_euclid(beat) as f64 / TICKS_PER_SECOND as f64;
        1.0 + lim(self.amount, -BIG, BIG) * (-lim(self.decay, 0.0, 1e3) * tau).exp()
    }
}

impl DriverKind {
    fn drive(&self, c: &mut [f64; 3], n: usize, curve: Curve, t: Tick, uid: u64) {
        let secs = t.seconds();
        match self {
            DriverKind::Spring(s) => {
                let amount = lim(s.amount, -BIG, BIG);
                for k in kinks(curve, t, s.horizon()) {
                    let r = amount * s.impulse(k.tau);
                    c.iter_mut().zip(k.dv).for_each(|(x, dv)| *x += dv * r);
                }
            }
            DriverKind::Bounce(b) => {
                let amount = lim(b.amount, -BIG, BIG);
                for k in kinks(curve, t, b.horizon()).filter(|k| k.arriving) {
                    let speed = k.dv.iter().map(|x| x * x).sum::<f64>().sqrt();
                    let r = amount * b.height(k.tau, speed) / speed;
                    c.iter_mut().zip(k.dv).for_each(|(x, dv)| *x -= dv * r);
                }
            }
            DriverKind::Wiggle(w) => (0..n).for_each(|i| c[i] += w.offset(secs, i, uid)),
            DriverKind::Pendulum(p) => {
                let tau = (secs - lim(p.start, -BIG, BIG)).max(0.0);
                let swing = (-lim(p.decay, 0.0, 1e3) * tau).exp() * (std::f64::consts::TAU * lim(p.frequency, 0.0, 120.0) * tau + lim(p.phase, -BIG, BIG).to_radians()).sin();
                (0..n).for_each(|i| c[i] += lim(p.amplitude, -BIG, BIG) * lim(p.axes[i], -BIG, BIG) * swing);
            }
            DriverKind::Orbit(o) => {
                let (a, b) = match o.plane {
                    Plane::Xy => (0, 1),
                    Plane::Xz => (0, 2),
                    Plane::Yz => (1, 2),
                };
                let angle = std::f64::consts::TAU * lim(o.rate, -120.0, 120.0) * secs + lim(o.phase, -BIG, BIG).to_radians();
                let r = lim(o.radius, -BIG, BIG);
                if a < n {
                    c[a] += r * angle.cos();
                }
                if b < n {
                    c[b] += r * angle.sin();
                }
            }
            DriverKind::Pump(p) => {
                let gain = p.gain(t);
                (0..n).for_each(|i| c[i] *= gain);
            }
            DriverKind::SquashStretch(_) | DriverKind::LookAt(_) | DriverKind::Unknown => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(x: f64) -> Tick {
        Tick::from_seconds_f64(x)
    }

    /// 0 → 100 in half a second, linear: stops dead at 0.5 s.
    fn ramp() -> Vec<Keyframe> {
        vec![Keyframe::new(s(0.0), Value::Scalar(0.0)), Keyframe::new(s(0.5), Value::Scalar(100.0))]
    }

    fn one(kind: DriverKind) -> Vec<Driver> {
        vec![Driver::new(7, kind)]
    }

    fn curve(keys: &[Keyframe]) -> Curve<'_> {
        Curve { keys, spatial: false, orientation: false }
    }

    fn driven(d: &[Driver], keys: &[Keyframe], t: f64) -> f64 {
        let base = evaluate(keys, s(t), false).unwrap_or(Value::Scalar(0.0));
        apply(d, curve(keys), base, s(t)).as_f64()
    }

    #[test]
    fn spring_overshoots_where_the_keys_stop_and_settles() {
        let d = one(DriverKind::Spring(Spring { frequency: 3.0, damping: 0.3, amount: 1.0 }));
        let keys = ramp();
        assert_eq!(driven(&d, &keys, -1.0), 0.0, "nothing happens before the first key");
        let peak = (0..200).map(|i| driven(&d, &keys, 0.5 + i as f64 * 0.002)).fold(f64::MIN, f64::max);
        assert!(peak > 104.0 && peak < 125.0, "overshoot peak {peak}");
        assert!((driven(&d, &keys, 6.0) - 100.0).abs() < 1e-3, "settles on the last key");
    }

    /// Full damping (inertia): the value coasts a little past the key and eases straight back.
    /// It never comes back short of the key, and never rings.
    #[test]
    fn spring_with_full_damping_coasts_and_returns_without_ringing() {
        let d = one(DriverKind::Spring(Spring { frequency: 3.0, damping: 1.0, amount: 1.0 }));
        let keys = ramp();
        let (mut hi, mut prev) = (f64::MIN, f64::MAX);
        for i in 0..2000 {
            let v = driven(&d, &keys, 0.5 + i as f64 * 0.002);
            hi = hi.max(v);
            assert!(v >= 100.0 - 0.05, "never swings back short of the key (bar the fading lag from the start): {v}");
            if i > 300 {
                assert!(v <= prev + 1e-9, "glides back monotonically");
            }
            prev = v;
        }
        assert!(hi > 100.5, "still carries momentum past the key: {hi}");
        assert!((driven(&d, &keys, 6.0) - 100.0).abs() < 1e-3);
    }

    /// The driven curve has no jumps, also across a key in the middle of the animation.
    #[test]
    fn spring_and_bounce_are_continuous_across_keys() {
        let keys = vec![
            Keyframe::new(s(0.0), Value::Scalar(0.0)),
            Keyframe::new(s(0.5), Value::Scalar(100.0)),
            Keyframe::new(s(0.8), Value::Scalar(100.0)),
            Keyframe::new(s(1.0), Value::Scalar(-40.0)),
        ];
        for d in [one(DriverKind::Spring(Spring::default())), one(DriverKind::Bounce(Bounce::default()))] {
            let mut prev = driven(&d, &keys, -0.1);
            for i in 1..=3000 {
                let v = driven(&d, &keys, -0.1 + i as f64 * 0.001);
                assert!((v - prev).abs() < 2.5, "{:?}: jump of {} at {}", d[0].kind.tag(), v - prev, -0.1 + i as f64 * 0.001);
                prev = v;
            }
        }
    }

    #[test]
    fn bounce_stays_on_the_arriving_side_and_settles() {
        let d = one(DriverKind::Bounce(Bounce { elasticity: 0.5, period: 0.3, amount: 1.0 }));
        let keys = ramp();
        let mut low = f64::MAX;
        for i in 0..1500 {
            let v = driven(&d, &keys, 0.5 + i as f64 * 0.002);
            assert!(v <= 100.0 + 1e-9, "never passes the key: {v}");
            low = low.min(v);
        }
        assert!(low < 97.0, "bounces back off the key: {low}");
        assert!((driven(&d, &keys, 5.0) - 100.0).abs() < 1e-6);
        // Leaving a key from rest is not an arrival: nothing bounces there.
        assert!((driven(&d, &keys, 0.1) - 20.0).abs() < 1e-9);
    }

    #[test]
    fn wiggle_is_bounded_deterministic_and_seeded() {
        let w = |seed| one(DriverKind::Wiggle(Wiggle { frequency: 4.0, amplitude: 10.0, octaves: 3, seed, axes: [1.0; 3] }));
        let keys = [];
        let sample = |d: &[Driver], t: f64| apply(d, curve(&keys), Value::Vec2([50.0, 50.0]), s(t)).as_vec2();
        let (mut moved, mut differs, mut prev) = (0.0_f64, false, sample(&w(1), 0.0));
        for i in 0..2000 {
            let t = i as f64 * 0.005;
            let v = sample(&w(1), t);
            assert_eq!(v, sample(&w(1), t), "same time, same value");
            for (a, p) in v.iter().zip(prev) {
                assert!((a - 50.0).abs() <= 10.0 + 1e-9, "stays within the amplitude: {a}");
                assert!((a - p).abs() < 2.0, "smooth: step {}", a - p);
            }
            moved = moved.max((v[0] - 50.0).abs());
            differs |= (v[0] - v[1]).abs() > 1e-6 && v != sample(&w(2), t);
            prev = v;
        }
        assert!(moved > 3.0, "it moves: {moved}");
        assert!(differs, "dimensions and seeds wiggle differently");
    }

    #[test]
    fn wiggle_axes_limit_the_dimensions() {
        let d = one(DriverKind::Wiggle(Wiggle { axes: [0.0, 1.0, 0.0], ..Wiggle::default() }));
        let v = apply(&d, curve(&[]), Value::Vec3([1.0, 2.0, 3.0]), s(0.37)).as_vec3();
        assert_eq!((v[0], v[2]), (1.0, 3.0));
        assert_ne!(v[1], 2.0);
    }

    #[test]
    fn pendulum_swings_and_dies_out() {
        let d = one(DriverKind::Pendulum(Pendulum { amplitude: 30.0, frequency: 1.0, decay: 2.0, ..Pendulum::default() }));
        let at = |t| apply(&d, curve(&[]), Value::Scalar(0.0), s(t)).as_f64();
        assert!(at(0.0).abs() < 1e-9);
        assert!((at(0.25) - 30.0 * (-0.5_f64).exp()).abs() < 1e-6, "{}", at(0.25));
        assert!(at(0.75) < -5.0);
        assert!(at(10.0).abs() < 1e-6);
    }

    #[test]
    fn orbit_circles_the_keyed_point() {
        let d = one(DriverKind::Orbit(Orbit { radius: 40.0, rate: 0.5, phase: 0.0, plane: Plane::Xz }));
        for i in 0..40 {
            let v = apply(&d, curve(&[]), Value::Vec3([10.0, 20.0, 30.0]), s(i as f64 * 0.1)).as_vec3();
            assert_eq!(v[1], 20.0, "the plane's normal axis is untouched");
            assert!(((v[0] - 10.0).hypot(v[2] - 30.0) - 40.0).abs() < 1e-9);
        }
        let v = apply(&d, curve(&[]), Value::Vec3([10.0, 20.0, 30.0]), s(1.0)).as_vec3();
        assert!((v[0] - -30.0).abs() < 1e-6, "half a turn after one second: {v:?}");
    }

    #[test]
    fn pump_kicks_on_the_beat() {
        let d = one(DriverKind::Pump(Pump { bpm: 60.0, amount: 0.2, decay: 8.0, offset: 0.0 }));
        let at = |t| apply(&d, curve(&[]), Value::Vec2([100.0, 50.0]), s(t)).as_vec2();
        assert_eq!(at(0.0), [120.0, 60.0]);
        assert_eq!(at(3.0), [120.0, 60.0]);
        assert!(at(0.9)[0] < 100.1 && at(0.9)[0] >= 100.0);
    }

    #[test]
    fn disabled_contextual_and_non_numeric_leave_the_value_alone() {
        let keys = ramp();
        let mut d = one(DriverKind::Spring(Spring::default()));
        d[0].enabled = false;
        assert_eq!(driven(&d, &keys, 0.6), 100.0);
        for kind in [DriverKind::LookAt(LookAt::default()), DriverKind::SquashStretch(SquashStretch::default()), DriverKind::Unknown] {
            assert_eq!(driven(&one(kind), &keys, 0.6), 100.0);
        }
        let w = one(DriverKind::Wiggle(Wiggle::default()));
        assert_eq!(apply(&w, curve(&[]), Value::Bool(true), s(0.3)), Value::Bool(true));
        assert_eq!(apply(&w, curve(&[]), Value::Color([0.1, 0.2, 0.3, 1.0]), s(0.3)), Value::Color([0.1, 0.2, 0.3, 1.0]));
    }

    /// Hostile numbers in a project file can't produce NaN or infinity: every driver's own
    /// result is finite, whatever its settings.
    #[test]
    fn extreme_parameters_stay_finite() {
        let keys = ramp();
        for x in [0.0, -1.0, 1e300, -1e300, f64::MIN_POSITIVE, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let all = [
                DriverKind::Spring(Spring { frequency: x, damping: x, amount: x }),
                DriverKind::Bounce(Bounce { elasticity: x, period: x, amount: x }),
                DriverKind::Wiggle(Wiggle { frequency: x, amplitude: x, octaves: 255, seed: 1, axes: [x; 3] }),
                DriverKind::Pendulum(Pendulum { amplitude: x, frequency: x, decay: x, phase: x, start: x, axes: [x; 3] }),
                DriverKind::Orbit(Orbit { radius: x, rate: x, phase: x, plane: Plane::Yz }),
                DriverKind::Pump(Pump { bpm: x, amount: x, decay: x, offset: x }),
            ];
            for kind in all {
                for t in [-5.0, 0.0, 0.5, 0.500_001, 0.7, 50.0] {
                    let mut c = [1.0, 2.0, 3.0];
                    kind.drive(&mut c, 3, curve(&keys), s(t), 7);
                    assert!(c.iter().all(|v| v.is_finite()), "{kind:?} at {t}: {c:?}");
                }
            }
        }
    }

    /// One driver that can't give a number is skipped; the rest of the stack still applies.
    #[test]
    fn a_driver_without_a_finite_result_is_skipped_alone() {
        let stack = vec![
            Driver::new(1, DriverKind::Orbit(Orbit { radius: 10.0, rate: 0.0, ..Orbit::default() })),
            Driver::new(2, DriverKind::Pump(Pump { amount: 1e9, ..Pump::default() })),
            Driver::new(3, DriverKind::Pump(Pump { amount: 1e9, ..Pump::default() })),
        ];
        let v = apply(&stack, curve(&[]), Value::Vec2([1e300, 0.0]), s(0.0)).as_vec2();
        assert_eq!(v, [1e300 + 10.0, 0.0], "the orbit applied, the pumps that overflow did not");
    }

    /// A stepped key jumps: that is not a speed, and nothing springs or bounces off it.
    #[test]
    fn hold_keys_and_coincident_keys_are_not_velocity() {
        let step = vec![Keyframe::new(s(0.0), Value::Scalar(100.0)).hold(), Keyframe::new(s(1.0), Value::Scalar(500.0))];
        let close = vec![
            Keyframe::new(s(0.0), Value::Scalar(100.0)),
            Keyframe::new(s(1.0), Value::Scalar(100.0)),
            Keyframe::new(Tick(s(1.0).0 + 1000), Value::Scalar(500.0)),
        ];
        for d in [one(DriverKind::Spring(Spring::default())), one(DriverKind::Bounce(Bounce::default()))] {
            for i in 0..400 {
                let t = 0.9 + i as f64 * 0.005;
                for keys in [&step, &close] {
                    let base = evaluate(keys, s(t), false).map_or(0.0, |v| v.as_f64());
                    assert_eq!(driven(&d, keys, t), base, "{} at {t}", d[0].kind.tag());
                }
            }
        }
        // A hold into a moving segment still reacts to the motion that follows it.
        let then_moves = vec![
            Keyframe::new(s(0.0), Value::Scalar(0.0)).hold(),
            Keyframe::new(s(1.0), Value::Scalar(50.0)),
            Keyframe::new(s(1.5), Value::Scalar(150.0)),
        ];
        let spring = one(DriverKind::Spring(Spring::default()));
        assert!(driven(&spring, &then_moves, 1.1) < 70.0 - 1.0, "lags when it sets off: {}", driven(&spring, &then_moves, 1.1));
        assert!(driven(&spring, &then_moves, 1.1) > 40.0);
    }

    /// With a key on every frame (baked or tracked motion) the reaction of old kinks fades out;
    /// it is never cut while still visible.
    #[test]
    fn a_key_on_every_frame_does_not_pop() {
        let mut keys: Vec<Keyframe> = (0..=30).map(|f| Keyframe::new(s(f as f64 / 30.0), Value::Scalar(f as f64 * 10.0))).collect();
        keys.extend((31..=240).map(|f| Keyframe::new(s(f as f64 / 30.0), Value::Scalar(300.0))));
        let d = one(DriverKind::Spring(Spring { frequency: 1.0, damping: 0.1, amount: 1.0 }));
        let mut prev = driven(&d, &keys, 1.0);
        let mut ringing = 0.0_f64;
        for i in 1..=7000 {
            let t = 1.0 + i as f64 * 0.001;
            let v = driven(&d, &keys, t);
            assert!((v - prev).abs() < 0.5, "pop of {} at {t}", v - prev);
            if t > 3.0 {
                ringing = ringing.max((v - 300.0).abs());
            }
            prev = v;
        }
        assert!(ringing > 1.0, "still ringing two seconds after the stop: {ringing}");
    }

    /// A ping-pong passes through its turning key at full speed: not an arrival, no bounce.
    /// Slowing down a little is not one either.
    #[test]
    fn bounce_needs_a_real_arrival() {
        let d = one(DriverKind::Bounce(Bounce::default()));
        let ping_pong = vec![Keyframe::new(s(0.0), Value::Scalar(0.0)), Keyframe::new(s(0.5), Value::Scalar(100.0)), Keyframe::new(s(1.0), Value::Scalar(0.0))];
        let slows = vec![Keyframe::new(s(0.0), Value::Scalar(0.0)), Keyframe::new(s(0.5), Value::Scalar(100.0)), Keyframe::new(s(1.0), Value::Scalar(175.0))];
        for keys in [&ping_pong, &slows] {
            for i in 0..45 {
                let t = 0.5 + i as f64 * 0.01;
                let base = evaluate(keys, s(t), false).map_or(0.0, |v| v.as_f64());
                assert!((driven(&d, keys, t) - base).abs() < 1e-9, "at {t}");
            }
        }
    }

    /// A bouncy ball keeps bouncing lower and lower instead of sticking to the floor mid-way.
    #[test]
    fn bounces_fade_out_at_high_elasticity() {
        let d = one(DriverKind::Bounce(Bounce { elasticity: 0.95, period: 0.35, amount: 1.0 }));
        let keys = ramp();
        let peak = |from: f64, to: f64| (0..2000).map(|i| 100.0 - driven(&d, &keys, 0.5 + from + (to - from) * i as f64 / 2000.0)).fold(0.0, f64::max);
        let (early, late, last) = (peak(0.0, 0.4), peak(3.3, 3.8), peak(6.5, 6.99));
        assert!(early > 10.0 && late > 0.5 && late < early, "{early} then {late}");
        assert!(last < 0.2, "nearly at rest when the last bounce ends: {last}");
    }

    /// Orientation turns along the shortest arc (350° → 10° is +20°): the spring follows that
    /// turn, not the long way round.
    #[test]
    fn orientation_kinks_follow_the_shortest_arc() {
        let keys = vec![Keyframe::new(s(0.0), Value::Vec3([0.0, 0.0, 350.0])), Keyframe::new(s(1.0), Value::Vec3([0.0, 0.0, 10.0]))];
        let d = one(DriverKind::Spring(Spring::default()));
        let c = Curve { keys: &keys, spatial: false, orientation: true };
        let base = evaluate_orientation(&keys, s(1.07)).map_or([0.0; 3], |v| v.as_vec3());
        let v = apply(&d, c, Value::Vec3(base), s(1.07)).as_vec3();
        let over = v[2] - base[2];
        assert!(over > 0.2 && over < 2.0, "a 20°/s turn overshoots forwards by a fraction of a degree: {over}");
    }

    /// The beat lands on its frame at tempos whose beat length is not a round number of seconds.
    #[test]
    fn pump_hits_every_beat_at_any_tempo() {
        for bpm in [150.0, 100.0, 90.0, 125.0, 174.0] {
            let d = one(DriverKind::Pump(Pump { bpm, amount: 0.1, decay: 6.0, offset: 0.0 }));
            let beat = Tick(((60.0 / bpm) * TICKS_PER_SECOND as f64).round() as i64);
            for n in 0..200 {
                let v = apply(&d, curve(&[]), Value::Scalar(100.0), Tick(beat.0 * n)).as_f64();
                assert!((v - 110.0).abs() < 1e-9, "{bpm} bpm, beat {n}: {v}");
            }
        }
        let late = one(DriverKind::Pump(Pump { bpm: 150.0, amount: 0.1, decay: 6.0, offset: 0.25 }));
        assert!((apply(&late, curve(&[]), Value::Scalar(100.0), s(0.25)).as_f64() - 110.0).abs() < 1e-9, "the first beat is at the offset");
    }

    #[test]
    fn drivers_round_trip_and_tolerate_missing_and_unknown_fields() {
        let d = Driver::new(9, DriverKind::Spring(Spring { frequency: 4.0, damping: 0.5, amount: 2.0 }));
        let j = serde_json::to_value(&d).unwrap_or_default();
        assert_eq!(j, serde_json::json!({"uid": 9, "kind": "spring", "frequency": 4.0, "damping": 0.5, "amount": 2.0}));
        assert_eq!(serde_json::from_value::<Driver>(j).ok(), Some(d));
        let short: Driver = serde_json::from_value(serde_json::json!({"uid": 3, "kind": "orbit", "plane": "xz"})).unwrap_or(Driver::new(0, DriverKind::Unknown));
        assert_eq!(short, Driver::new(3, DriverKind::Orbit(Orbit { plane: Plane::Xz, ..Orbit::default() })));
        let newer: Driver =
            serde_json::from_value(serde_json::json!({"uid": 4, "enabled": false, "kind": "fromTheFuture", "x": 1})).unwrap_or(Driver::new(0, DriverKind::Spring(Spring::default())));
        assert_eq!((newer.uid, newer.enabled, &newer.kind), (4, false, &DriverKind::Unknown));
        // A driver this version does not know is written back as it was read.
        assert_eq!(serde_json::to_value(&newer).unwrap_or_default(), serde_json::json!({"uid": 4, "enabled": false, "kind": "fromTheFuture", "x": 1}));
        let on: Driver = serde_json::from_value(serde_json::json!({"uid": 6, "kind": "later", "deep": {"a": [1, 2]}})).unwrap_or(Driver::new(0, DriverKind::Unknown));
        assert!(on.enabled);
        assert_eq!(serde_json::to_value(&on).unwrap_or_default(), serde_json::json!({"uid": 6, "kind": "later", "deep": {"a": [1, 2]}}));
        // A known kind with a broken setting, or no id, is an error rather than a guess.
        assert!(serde_json::from_value::<Driver>(serde_json::json!({"uid": 1, "kind": "spring", "frequency": "fast"})).is_err());
        assert!(serde_json::from_value::<Driver>(serde_json::json!({"kind": "later"})).is_err());
        let look = Driver::new(5, DriverKind::LookAt(LookAt { target: Some(12), offset: 90.0 }));
        assert_eq!(serde_json::from_value::<Driver>(serde_json::to_value(&look).unwrap_or_default()).ok(), Some(look));
    }
}
