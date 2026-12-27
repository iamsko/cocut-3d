//! Unified `Animate2DProject` container combining cel timeline, 2D skeletal IK rig,
//! skinned character meshes, automatic lip-sync track, and interactive state machine.

use std::f32::consts::FRAC_PI_2;

use serde::{Deserialize, Serialize};

use crate::cel_timeline::CelTimeline;
use crate::lip_sync::{LipSyncTrack, Viseme, rasterize_viseme_mouth_rgba};
use crate::math::{Rgba8, Vec2, sanitize_f32};
use crate::rig_ik::{
    Bone, IkChain, IkSolverKind, JointLimit, Skeleton, SkinnedMesh, SpringBoneConfig,
    bind_mesh_to_skeleton, deform_skinned_mesh, rasterize_skinned_mesh_rgba,
};
use crate::state_machine::{
    DopeSheetRow, RenderedFrameRgba, StateMachine, apply_pose_to_skeleton,
};

/// Top-level CoCut Animate 2D project document.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Animate2DProject {
    pub name: String,
    pub timeline: CelTimeline,
    pub skeleton: Skeleton,
    pub meshes: Vec<SkinnedMesh>,
    pub lip_sync: LipSyncTrack,
    /// Optional head bone ID anchoring the procedural lip-sync mouth shape.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mouth_bone_id: Option<u32>,
    pub state_machine: StateMachine,
    pub transparent_export: bool,
    pub revision: u64,
}

impl Default for Animate2DProject {
    fn default() -> Self {
        Self::new("Untitled Animate 2D", 1280, 720, 24.0, 72, true)
    }
}

impl Animate2DProject {
    pub fn new(
        name: impl Into<String>,
        width: u32,
        height: u32,
        fps: f32,
        total_frames: u32,
        with_starter_rig: bool,
    ) -> Self {
        let clean_w = width.clamp(16, 8192);
        let clean_h = height.clamp(16, 8192);
        let clean_fps = sanitize_f32(fps, 24.0).clamp(1.0, 120.0);
        let timeline = CelTimeline::new(clean_w, clean_h, clean_fps, total_frames);
        let mut project = Self {
            name: name.into(),
            timeline,
            skeleton: Skeleton::new(),
            meshes: Vec::new(),
            lip_sync: LipSyncTrack { fps: clean_fps, total_frames, keyframes: Vec::new() },
            mouth_bone_id: None,
            state_machine: StateMachine::starter_character(),
            transparent_export: false,
            revision: 1,
        };
        if with_starter_rig {
            project.install_humanoid_starter_rig();
        }
        project
    }

    pub fn bump_revision(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    /// Build a clean 12-bone 2D humanoid rig centered on the canvas with 2-Bone arm/leg IK,
    /// secondary spring hair/cape bones, and a bound torso cutout mesh.
    pub fn install_humanoid_starter_rig(&mut self) {
        let cx = (self.timeline.width as f32) * 0.5;
        let cy = (self.timeline.height as f32) * 0.56;
        let scale = ((self.timeline.height as f32) / 720.0).clamp(0.35, 3.0);
        let mut skel = Skeleton::new();

        // 1: Root / Pelvis (points upward -PI/2)
        skel.add_bone(Bone::new(1, "Pelvis", None, Vec2::new(cx, cy), -FRAC_PI_2, 36.0 * scale));
        // 2: Spine / Torso
        let mut spine = Bone::new(2, "Spine", Some(1), Vec2::ZERO, 0.0, 92.0 * scale);
        spine.limit = Some(JointLimit::new(-35.0, 35.0));
        skel.add_bone(spine);
        // 3: Head
        let mut head = Bone::new(3, "Head", Some(2), Vec2::ZERO, 0.0, 68.0 * scale);
        head.limit = Some(JointLimit::new(-45.0, 45.0));
        skel.add_bone(head);

        // 4-5: Left Arm
        let mut l_arm = Bone::new(4, "L_UpperArm", Some(2), Vec2::new(-18.0 * scale, -14.0 * scale), -2.2, 76.0 * scale);
        l_arm.limit = Some(JointLimit::new(-160.0, 160.0));
        skel.add_bone(l_arm);
        let mut l_fore = Bone::new(5, "L_Forearm", Some(4), Vec2::ZERO, -0.35, 68.0 * scale);
        l_fore.limit = Some(JointLimit::new(-145.0, 145.0));
        skel.add_bone(l_fore);

        // 6-7: Right Arm
        let mut r_arm = Bone::new(6, "R_UpperArm", Some(2), Vec2::new(-18.0 * scale, 14.0 * scale), 2.2, 76.0 * scale);
        r_arm.limit = Some(JointLimit::new(-160.0, 160.0));
        skel.add_bone(r_arm);
        let mut r_fore = Bone::new(7, "R_Forearm", Some(6), Vec2::ZERO, 0.35, 68.0 * scale);
        r_fore.limit = Some(JointLimit::new(-145.0, 145.0));
        skel.add_bone(r_fore);

        // 8-9: Left Leg
        let mut l_thigh = Bone::new(8, "L_Thigh", Some(1), Vec2::new(-30.0 * scale, -18.0 * scale), 2.95, 86.0 * scale);
        l_thigh.limit = Some(JointLimit::new(-120.0, 120.0));
        skel.add_bone(l_thigh);
        let mut l_shin = Bone::new(9, "L_Shin", Some(8), Vec2::ZERO, 0.15, 82.0 * scale);
        l_shin.limit = Some(JointLimit::new(-135.0, 135.0));
        skel.add_bone(l_shin);

        // 10-11: Right Leg
        let mut r_thigh = Bone::new(10, "R_Thigh", Some(1), Vec2::new(-30.0 * scale, 18.0 * scale), -2.95, 86.0 * scale);
        r_thigh.limit = Some(JointLimit::new(-120.0, 120.0));
        skel.add_bone(r_thigh);
        let mut r_shin = Bone::new(11, "R_Shin", Some(10), Vec2::ZERO, -0.15, 82.0 * scale);
        r_shin.limit = Some(JointLimit::new(-135.0, 135.0));
        skel.add_bone(r_shin);

        // 12: Hair / Scarf secondary spring bone
        let mut hair = Bone::new(12, "Hair_Spring", Some(3), Vec2::new(-12.0 * scale, 0.0), 2.35, 64.0 * scale);
        hair.limit = Some(JointLimit::new(-150.0, 150.0));
        hair.spring = Some(SpringBoneConfig {
            enabled: true,
            stiffness: 95.0,
            damping: 10.5,
            gravity: Vec2::new(0.0, 180.0 * scale),
            max_displacement: 52.0 * scale,
        });
        skel.add_bone(hair);

        let world = skel.compute_world_transforms();
        let hand_l = world.get(4).map_or(Vec2::new(cx - 110.0 * scale, cy), |t| t.tail);
        let hand_r = world.get(6).map_or(Vec2::new(cx + 110.0 * scale, cy), |t| t.tail);

        skel.ik_chains = vec![
            IkChain {
                id: 1,
                name: "Left Hand IK".into(),
                bone_ids: vec![4, 5],
                target: hand_l,
                pole_flip: false,
                solver: IkSolverKind::TwoBoneAnalytic,
                tolerance: 0.5,
                max_iterations: 16,
                weight: 1.0,
            },
            IkChain {
                id: 2,
                name: "Right Hand IK".into(),
                bone_ids: vec![6, 7],
                target: hand_r,
                pole_flip: true,
                solver: IkSolverKind::TwoBoneAnalytic,
                tolerance: 0.5,
                max_iterations: 16,
                weight: 1.0,
            },
        ];

        let mut torso_mesh = SkinnedMesh::from_grid(
            "Character Silhouette",
            Vec2::new(cx - 46.0 * scale, cy - 170.0 * scale),
            Vec2::new(92.0 * scale, 210.0 * scale),
            6,
            10,
            Rgba8::new(76, 128, 198, 220),
        );
        bind_mesh_to_skeleton(&mut torso_mesh, &skel, 2.2);

        self.skeleton = skel;
        self.meshes = vec![torso_mesh];
        self.mouth_bone_id = Some(3);
    }

    /// Evaluate the active mouth viseme at `frame_index` (lip-sync track takes priority over state machine).
    pub fn active_viseme_at(&self, frame_index: u32) -> Viseme {
        if !self.lip_sync.keyframes.is_empty() {
            return self.lip_sync.viseme_at(frame_index);
        }
        self.state_machine
            .evaluate_pose()
            .mouth_override
            .unwrap_or(Viseme::Rest)
    }

    /// Summarize all Cel, Skeleton, and Lip-Sync tracks for the Dope Sheet view.
    pub fn dope_sheet_rows(&self) -> Vec<DopeSheetRow> {
        let mut rows = Vec::with_capacity(self.timeline.layers.len() + 2);
        for layer in &self.timeline.layers {
            rows.push(DopeSheetRow {
                track_name: layer.name.clone(),
                kind: "cel".into(),
                key_frames: layer.frames.iter().map(|f| f.frame_index).collect(),
            });
        }
        if !self.skeleton.bones.is_empty() {
            rows.push(DopeSheetRow {
                track_name: format!("Rig ({})", self.state_machine.active_state),
                kind: "rig".into(),
                key_frames: vec![0, self.timeline.current_frame],
            });
        }
        rows.push(DopeSheetRow {
            track_name: "Lip-Sync Visemes".into(),
            kind: "lip_sync".into(),
            key_frames: self.lip_sync.keyframes.iter().map(|k| k.frame).collect(),
        });
        rows
    }

    /// Render a single frame to straight-alpha RGBA8 pixels (optionally bounded to `max_w x max_h`
    /// for low-spec previews or Edit/Motion timeline thumbnails).
    pub fn render_frame_rgba(
        &self,
        frame_index: u32,
        include_onion_skin: bool,
        transparent_bg: bool,
        max_w: u32,
        max_h: u32,
    ) -> RenderedFrameRgba {
        let (out_w, out_h) = compute_fit_dimensions(
            self.timeline.width,
            self.timeline.height,
            max_w,
            max_h,
        );
        let pixel_count = (out_w as usize).saturating_mul(out_h as usize);
        let mut buf = vec![0u8; pixel_count.saturating_mul(4)];
        if !transparent_bg {
            let bg = self.timeline.light_table.paper_color;
            for px in buf.chunks_exact_mut(4) {
                px[0] = bg.r;
                px[1] = bg.g;
                px[2] = bg.b;
                px[3] = bg.a;
            }
        }

        let scale = Vec2::new(
            (out_w as f32) / (self.timeline.width.max(1) as f32),
            (out_h as f32) / (self.timeline.height.max(1) as f32),
        );

        // 1. Deform and rasterize rigged character meshes.
        let mut deformed = Vec::new();
        for mesh in &self.meshes {
            deform_skinned_mesh(mesh, &self.skeleton, &mut deformed);
            rasterize_skinned_mesh_rgba(&mut buf, out_w, out_h, scale, mesh, &deformed);
        }

        // 2. Rasterize active Preston Blair mouth shape on the anchored head bone.
        if let Some(head_id) = self.mouth_bone_id {
            let world = self.skeleton.compute_world_transforms();
            if let Some(head_tr) = world.iter().find(|t| t.bone_id == head_id) {
                let anchor = head_tr.head.lerp(head_tr.tail, 0.42);
                let scaled_anchor = Vec2::new(anchor.x * scale.x, anchor.y * scale.y);
                let radius = (head_tr.length * 0.28 * 0.5 * (scale.x + scale.y)).clamp(4.0, 96.0);
                let viseme = self.active_viseme_at(frame_index);
                rasterize_viseme_mouth_rgba(&mut buf, out_w, out_h, scaled_anchor, radius, viseme);
            }
        }

        // 3. Composite onion-skin ghosts + active cel layers on top.
        self.timeline.composite_into(&mut buf, out_w, out_h, frame_index, include_onion_skin);

        RenderedFrameRgba { frame_index, width: out_w, height: out_h, pixels: buf }
    }

    /// Render a contiguous RGBA8 frame sequence advancing the state machine and spring physics
    /// per frame — ready for direct clip import into CoCut **Edit** or **Motion**.
    pub fn render_frame_sequence_rgba(
        &self,
        start_frame: u32,
        frame_count: u32,
        transparent_bg: bool,
        max_w: u32,
        max_h: u32,
    ) -> Vec<RenderedFrameRgba> {
        let count = frame_count.min(300) as usize;
        let mut sim = self.clone();
        let dt = 1.0 / sim.timeline.fps.max(1.0);
        let mut out = Vec::with_capacity(count);
        for offset in 0..count {
            let f = start_frame.saturating_add(offset as u32);
            if offset > 0 {
                sim.state_machine.advance(dt);
                let pose = sim.state_machine.evaluate_pose();
                apply_pose_to_skeleton(&mut sim.skeleton, &pose);
                sim.skeleton.step_spring_physics(dt);
            }
            out.push(sim.render_frame_rgba(f, false, transparent_bg, max_w, max_h));
        }
        out
    }
}

pub fn compute_fit_dimensions(src_w: u32, src_h: u32, max_w: u32, max_h: u32) -> (u32, u32) {
    let sw = src_w.max(1);
    let sh = src_h.max(1);
    if max_w == 0 && max_h == 0 {
        return (sw, sh);
    }
    let scale_x = if max_w > 0 && sw > max_w { (max_w as f32) / (sw as f32) } else { 1.0 };
    let scale_y = if max_h > 0 && sh > max_h { (max_h as f32) / (sh as f32) } else { 1.0 };
    let scale = scale_x.min(scale_y);
    let out_w = ((sw as f32) * scale).round().max(1.0) as u32;
    let out_h = ((sh as f32) * scale).round().max(1.0) as u32;
    (out_w, out_h)
}
