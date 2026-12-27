//! Interactive animation state machine (`Idle`, `Talk`, `Walk`, `Wave`, `React`)
//! with smooth cross-fade pose blending, unified Dope Sheet track inspection, and
//! RGBA8 frame / frame-sequence rendering for direct handoff to CoCut Edit & Motion.

use serde::{Deserialize, Serialize};

use crate::lip_sync::Viseme;
use crate::math::{Vec2, lerp_angle_rad, sanitize_f32, smoothstep01, wrap_angle_rad};
use crate::rig_ik::Skeleton;

/// Offset applied to a single bone relative to its rest pose.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BonePoseDelta {
    pub bone_id: u32,
    pub rotation_offset: f32,
    pub pos_offset: Vec2,
}

/// Keyframed pose at a normalized or absolute clip timestamp (seconds).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PoseKeyframe {
    pub time_sec: f32,
    pub bone_deltas: Vec<BonePoseDelta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mouth_override: Option<Viseme>,
}

/// Reusable pose animation clip driving one state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnimClip {
    pub name: String,
    pub duration_sec: f32,
    pub looping: bool,
    pub keyframes: Vec<PoseKeyframe>,
}

impl AnimClip {
    pub fn sample(&self, time_sec: f32) -> EvaluatedPose {
        if self.keyframes.is_empty() {
            return EvaluatedPose::default();
        }
        let dur = sanitize_f32(self.duration_sec, 1.0).max(1e-4);
        let t = if self.looping {
            sanitize_f32(time_sec, 0.0).rem_euclid(dur)
        } else {
            sanitize_f32(time_sec, 0.0).clamp(0.0, dur)
        };

        if self.keyframes.len() == 1 {
            return EvaluatedPose {
                bone_deltas: self.keyframes[0].bone_deltas.clone(),
                mouth_override: self.keyframes[0].mouth_override,
            };
        }

        // Find surrounding keyframes (sorted by time_sec).
        let mut prev_idx = 0usize;
        let mut next_idx = 0usize;
        for i in 0..self.keyframes.len() {
            if self.keyframes[i].time_sec <= t {
                prev_idx = i;
                next_idx = (i + 1).min(self.keyframes.len() - 1);
            }
        }
        let k0 = &self.keyframes[prev_idx];
        let k1 = &self.keyframes[next_idx];
        let span = (k1.time_sec - k0.time_sec).abs();
        let alpha = if span > 1e-5 { smoothstep01((t - k0.time_sec) / span) } else { 0.0 };

        let p0 = EvaluatedPose {
            bone_deltas: k0.bone_deltas.clone(),
            mouth_override: k0.mouth_override,
        };
        let p1 = EvaluatedPose {
            bone_deltas: k1.bone_deltas.clone(),
            mouth_override: k1.mouth_override,
        };
        blend_poses(&p0, &p1, alpha)
    }
}

/// Evaluated pose result ready to apply to a [`Skeleton`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EvaluatedPose {
    pub bone_deltas: Vec<BonePoseDelta>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mouth_override: Option<Viseme>,
}

/// Cross-fade two evaluated poses using shortest-arc angular blending.
pub fn blend_poses(from: &EvaluatedPose, to: &EvaluatedPose, factor: f32) -> EvaluatedPose {
    let t = smoothstep01(factor);
    let mut bone_deltas = Vec::with_capacity(from.bone_deltas.len().max(to.bone_deltas.len()));

    for &fd in &from.bone_deltas {
        let target = to
            .bone_deltas
            .iter()
            .find(|td| td.bone_id == fd.bone_id)
            .copied()
            .unwrap_or(BonePoseDelta { bone_id: fd.bone_id, rotation_offset: 0.0, pos_offset: Vec2::ZERO });
        bone_deltas.push(BonePoseDelta {
            bone_id: fd.bone_id,
            rotation_offset: lerp_angle_rad(fd.rotation_offset, target.rotation_offset, t),
            pos_offset: fd.pos_offset.lerp(target.pos_offset, t),
        });
    }
    for &td in &to.bone_deltas {
        if !bone_deltas.iter().any(|d| d.bone_id == td.bone_id) {
            bone_deltas.push(BonePoseDelta {
                bone_id: td.bone_id,
                rotation_offset: lerp_angle_rad(0.0, td.rotation_offset, t),
                pos_offset: Vec2::ZERO.lerp(td.pos_offset, t),
            });
        }
    }
    let mouth_override = if t >= 0.5 { to.mouth_override } else { from.mouth_override };
    EvaluatedPose { bone_deltas, mouth_override }
}

/// Apply an [`EvaluatedPose`] on top of a skeleton's rest pose (respecting joint limits).
pub fn apply_pose_to_skeleton(skeleton: &mut Skeleton, pose: &EvaluatedPose) {
    for bone in &mut skeleton.bones {
        bone.local_pos = bone.rest_local_pos;
        bone.local_rotation = bone.rest_local_rotation;
        if let Some(delta) = pose.bone_deltas.iter().find(|d| d.bone_id == bone.id) {
            let mut rot = wrap_angle_rad(bone.rest_local_rotation + delta.rotation_offset);
            if let Some(lim) = bone.limit {
                rot = lim.clamp(rot);
            }
            bone.local_rotation = rot;
            bone.local_pos = bone.rest_local_pos.add(delta.pos_offset.sanitize());
        }
    }
}

/// One named state inside the interactive state machine.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AnimState {
    pub name: String,
    pub clip: AnimClip,
    pub speed: f32,
}

/// Trigger-driven cross-fade transition rule (`from_state == "*"` matches any source state).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TransitionRule {
    pub from_state: String,
    pub trigger: String,
    pub to_state: String,
    pub blend_duration_sec: f32,
}

/// In-flight cross-fade state between outgoing and incoming clips.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ActiveBlend {
    pub from_state: String,
    pub from_time_sec: f32,
    pub elapsed_sec: f32,
    pub duration_sec: f32,
}

/// Interactive state machine (`Idle`, `Talk`, `Walk`, `Wave`, `React`, etc.).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StateMachine {
    pub states: Vec<AnimState>,
    pub transitions: Vec<TransitionRule>,
    pub active_state: String,
    pub state_time_sec: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blending_from: Option<ActiveBlend>,
}

impl Default for StateMachine {
    fn default() -> Self {
        Self::starter_character()
    }
}

impl StateMachine {
    /// Create a ready-to-play 5-state interactive character machine (`Idle`, `Talk`, `Walk`, `Wave`, `React`).
    pub fn starter_character() -> Self {
        let states = vec![
            build_idle_state(),
            build_talk_state(),
            build_walk_state(),
            build_wave_state(),
            build_react_state(),
        ];
        let transitions = vec![
            TransitionRule { from_state: "*".into(), trigger: "Idle".into(), to_state: "Idle".into(), blend_duration_sec: 0.25 },
            TransitionRule { from_state: "*".into(), trigger: "Talk".into(), to_state: "Talk".into(), blend_duration_sec: 0.18 },
            TransitionRule { from_state: "*".into(), trigger: "Walk".into(), to_state: "Walk".into(), blend_duration_sec: 0.22 },
            TransitionRule { from_state: "*".into(), trigger: "Wave".into(), to_state: "Wave".into(), blend_duration_sec: 0.20 },
            TransitionRule { from_state: "*".into(), trigger: "React".into(), to_state: "React".into(), blend_duration_sec: 0.14 },
        ];
        Self {
            states,
            transitions,
            active_state: "Idle".into(),
            state_time_sec: 0.0,
            blending_from: None,
        }
    }

    /// Fire a named trigger (case-insensitive) to start a smooth cross-fade transition.
    pub fn fire_trigger(&mut self, trigger: &str) -> bool {
        let rule = self
            .transitions
            .iter()
            .find(|r| {
                r.trigger.eq_ignore_ascii_case(trigger)
                    && (r.from_state == "*" || r.from_state.eq_ignore_ascii_case(&self.active_state))
            })
            .cloned();

        let target_state = if let Some(r) = rule {
            (r.to_state, sanitize_f32(r.blend_duration_sec, 0.2).clamp(0.01, 2.0))
        } else if let Some(st) = self.states.iter().find(|s| s.name.eq_ignore_ascii_case(trigger)) {
            (st.name.clone(), 0.2)
        } else {
            return false;
        };

        if target_state.0.eq_ignore_ascii_case(&self.active_state) {
            return true;
        }
        self.blending_from = Some(ActiveBlend {
            from_state: self.active_state.clone(),
            from_time_sec: self.state_time_sec,
            elapsed_sec: 0.0,
            duration_sec: target_state.1,
        });
        self.active_state = target_state.0;
        self.state_time_sec = 0.0;
        true
    }

    /// Advance state machine clocks and cross-fade timer by `dt_sec`.
    pub fn advance(&mut self, dt_sec: f32) {
        let dt = sanitize_f32(dt_sec, 0.0).clamp(0.0, 1.0);
        if dt <= 0.0 {
            return;
        }
        let speed = self
            .states
            .iter()
            .find(|s| s.name == self.active_state)
            .map_or(1.0, |s| sanitize_f32(s.speed, 1.0).clamp(0.1, 4.0));
        self.state_time_sec += dt * speed;

        if let Some(blend) = &mut self.blending_from {
            blend.from_time_sec += dt;
            blend.elapsed_sec += dt;
            if blend.elapsed_sec >= blend.duration_sec {
                self.blending_from = None;
            }
        }
    }

    /// Current cross-fade blend progress in `0.0..=1.0` (`1.0` when settled).
    pub fn blend_progress(&self) -> f32 {
        match &self.blending_from {
            Some(b) => (b.elapsed_sec / b.duration_sec.max(1e-4)).clamp(0.0, 1.0),
            None => 1.0,
        }
    }

    /// Evaluate the active (or cross-faded) skeleton pose.
    pub fn evaluate_pose(&self) -> EvaluatedPose {
        let active_pose = self.sample_state(&self.active_state, self.state_time_sec);
        let Some(blend) = &self.blending_from else {
            return active_pose;
        };
        let from_pose = self.sample_state(&blend.from_state, blend.from_time_sec);
        let factor = (blend.elapsed_sec / blend.duration_sec.max(1e-4)).clamp(0.0, 1.0);
        blend_poses(&from_pose, &active_pose, factor)
    }

    pub fn state_names(&self) -> Vec<String> {
        self.states.iter().map(|s| s.name.clone()).collect()
    }

    fn sample_state(&self, name: &str, time_sec: f32) -> EvaluatedPose {
        self.states
            .iter()
            .find(|s| s.name == name)
            .map_or_else(EvaluatedPose::default, |s| s.clip.sample(time_sec))
    }
}

/// Dope-sheet keyframe summary item spanning cel, skeleton, and lip-sync tracks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DopeSheetRow {
    pub track_name: String,
    pub kind: String,
    pub key_frames: Vec<u32>,
}

/// Rendered straight-alpha RGBA8 frame ready for CoCut Edit / Motion timeline drop.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderedFrameRgba {
    pub frame_index: u32,
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

fn delta(bone_id: u32, deg: f32, dx: f32, dy: f32) -> BonePoseDelta {
    BonePoseDelta {
        bone_id,
        rotation_offset: deg.to_radians(),
        pos_offset: Vec2::new(dx, dy),
    }
}

fn build_idle_state() -> AnimState {
    AnimState {
        name: "Idle".into(),
        speed: 1.0,
        clip: AnimClip {
            name: "Idle".into(),
            duration_sec: 1.6,
            looping: true,
            keyframes: vec![
                PoseKeyframe { time_sec: 0.0, bone_deltas: vec![delta(1, 0.0, 0.0, 0.0), delta(2, 0.0, 0.0, 0.0), delta(3, 0.0, 0.0, 0.0)], mouth_override: None },
                PoseKeyframe { time_sec: 0.8, bone_deltas: vec![delta(1, 0.0, 0.0, -4.0), delta(2, 3.0, 0.0, 0.0), delta(3, -4.0, 0.0, 0.0)], mouth_override: None },
                PoseKeyframe { time_sec: 1.6, bone_deltas: vec![delta(1, 0.0, 0.0, 0.0), delta(2, 0.0, 0.0, 0.0), delta(3, 0.0, 0.0, 0.0)], mouth_override: None },
            ],
        },
    }
}

fn build_talk_state() -> AnimState {
    AnimState {
        name: "Talk".into(),
        speed: 1.0,
        clip: AnimClip {
            name: "Talk".into(),
            duration_sec: 0.8,
            looping: true,
            keyframes: vec![
                PoseKeyframe { time_sec: 0.0, bone_deltas: vec![delta(2, 2.0, 0.0, -2.0), delta(3, -6.0, 0.0, 0.0), delta(6, -12.0, 0.0, 0.0)], mouth_override: Some(Viseme::A) },
                PoseKeyframe { time_sec: 0.4, bone_deltas: vec![delta(2, -3.0, 0.0, 1.0), delta(3, 7.0, 0.0, 0.0), delta(6, 10.0, 0.0, 0.0)], mouth_override: Some(Viseme::O) },
                PoseKeyframe { time_sec: 0.8, bone_deltas: vec![delta(2, 2.0, 0.0, -2.0), delta(3, -6.0, 0.0, 0.0), delta(6, -12.0, 0.0, 0.0)], mouth_override: Some(Viseme::E) },
            ],
        },
    }
}

fn build_walk_state() -> AnimState {
    AnimState {
        name: "Walk".into(),
        speed: 1.0,
        clip: AnimClip {
            name: "Walk".into(),
            duration_sec: 0.9,
            looping: true,
            keyframes: vec![
                PoseKeyframe {
                    time_sec: 0.0,
                    bone_deltas: vec![
                        delta(1, 4.0, 0.0, -5.0),
                        delta(4, -22.0, 0.0, 0.0),
                        delta(6, 22.0, 0.0, 0.0),
                        delta(8, 26.0, 0.0, 0.0),
                        delta(10, -24.0, 0.0, 0.0),
                    ],
                    mouth_override: None,
                },
                PoseKeyframe {
                    time_sec: 0.45,
                    bone_deltas: vec![
                        delta(1, -4.0, 0.0, 4.0),
                        delta(4, 24.0, 0.0, 0.0),
                        delta(6, -24.0, 0.0, 0.0),
                        delta(8, -26.0, 0.0, 0.0),
                        delta(10, 26.0, 0.0, 0.0),
                    ],
                    mouth_override: None,
                },
                PoseKeyframe {
                    time_sec: 0.9,
                    bone_deltas: vec![
                        delta(1, 4.0, 0.0, -5.0),
                        delta(4, -22.0, 0.0, 0.0),
                        delta(6, 22.0, 0.0, 0.0),
                        delta(8, 26.0, 0.0, 0.0),
                        delta(10, -24.0, 0.0, 0.0),
                    ],
                    mouth_override: None,
                },
            ],
        },
    }
}

fn build_wave_state() -> AnimState {
    AnimState {
        name: "Wave".into(),
        speed: 1.0,
        clip: AnimClip {
            name: "Wave".into(),
            duration_sec: 0.7,
            looping: true,
            keyframes: vec![
                PoseKeyframe {
                    time_sec: 0.0,
                    bone_deltas: vec![delta(3, 5.0, 0.0, 0.0), delta(6, -95.0, 0.0, 0.0), delta(7, -38.0, 0.0, 0.0)],
                    mouth_override: Some(Viseme::E),
                },
                PoseKeyframe {
                    time_sec: 0.35,
                    bone_deltas: vec![delta(3, -5.0, 0.0, 0.0), delta(6, -80.0, 0.0, 0.0), delta(7, 24.0, 0.0, 0.0)],
                    mouth_override: Some(Viseme::I),
                },
                PoseKeyframe {
                    time_sec: 0.7,
                    bone_deltas: vec![delta(3, 5.0, 0.0, 0.0), delta(6, -95.0, 0.0, 0.0), delta(7, -38.0, 0.0, 0.0)],
                    mouth_override: Some(Viseme::E),
                },
            ],
        },
    }
}

fn build_react_state() -> AnimState {
    AnimState {
        name: "React".into(),
        speed: 1.0,
        clip: AnimClip {
            name: "React".into(),
            duration_sec: 0.65,
            looping: false,
            keyframes: vec![
                PoseKeyframe {
                    time_sec: 0.0,
                    bone_deltas: vec![delta(1, 0.0, 0.0, 12.0), delta(4, -55.0, 0.0, 0.0), delta(6, 55.0, 0.0, 0.0)],
                    mouth_override: Some(Viseme::O),
                },
                PoseKeyframe {
                    time_sec: 0.25,
                    bone_deltas: vec![delta(1, 0.0, 0.0, -24.0), delta(3, -12.0, 0.0, 0.0), delta(4, -120.0, 0.0, 0.0), delta(6, -120.0, 0.0, 0.0)],
                    mouth_override: Some(Viseme::A),
                },
                PoseKeyframe {
                    time_sec: 0.65,
                    bone_deltas: vec![delta(1, 0.0, 0.0, 0.0), delta(3, 0.0, 0.0, 0.0), delta(4, 0.0, 0.0, 0.0), delta(6, 0.0, 0.0, 0.0)],
                    mouth_override: Some(Viseme::Rest),
                },
            ],
        },
    }
}
